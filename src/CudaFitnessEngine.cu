#include "CudaFitnessEngine.hpp"
#include "CudaDeviceBuffer.cuh"
#include "CudaLayerFit.cuh"
#include "CudaTriangles.cuh"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include "GlobalConfig.hpp"
#include "PoorProfiler.hpp"
#include "TileFitness.hpp"

GA_NAMESPACE_BEGIN

namespace {

constexpr i32 tileSide = TileGrid::side;
constexpr i32 blockThreads = tileSide * tileSide;
constexpr i32 warpSizeInThreads = 32;
constexpr i32 warpsPerBlock = blockThreads / warpSizeInThreads;

struct IndividualInfo {
    i32 offset;
    i32 size;
    i32 firstSpan = 0;
    i32 endSpan = 0;
};

struct LayerSpan {
    // Nonnegative source offsets refer to resident layers. Complemented offsets refer to edits.
    i32 source;
    i32 end;
};

struct BatchInput {
    TriangleInput const* edits;
    IndividualInfo const* drawings;
    LayerSpan const* spans;
    TileJob const* jobs;
};

class BatchUpload {
public:
    void clear() { bytes.clear(); }

    template <typename T>
    std::size_t append(std::vector<T> const& values) {
        auto offset = (bytes.size() + alignof(T) - 1) & ~(alignof(T) - 1);
        auto size = values.size() * sizeof(T);
        bytes.resize(offset + size);
        if (size)
            std::memcpy(bytes.data() + offset, values.data(), size);
        return offset;
    }

    void upload() {
        device.reserve(bytes.size());
        device.upload(bytes.data(), bytes.size());
    }

    template <typename T>
    T const* at(std::size_t offset) const { return reinterpret_cast<T const*>(device.get() + offset); }

private:
    std::vector<unsigned char> bytes;
    DeviceBuffer<unsigned char> device;
};

template <typename I>
__global__ void prepareTriangles(TriangleInput const* input, i32 count, int4* bounds, TileTriangle<I>* prepared) {
    i32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count)
        prepareTriangle(input[idx], bounds[idx], prepared[idx]);
}

__global__ void assembleCandidates(IndividualInfo const* individuals, LayerSpan const* spans,
                                   TriangleInput const* edits, int4 const* referenceBounds,
                                   TileTriangle<i32> const* reference, int4* bounds,
                                   TileTriangle<i32>* prepared) {
    auto drawing = individuals[blockIdx.x];
    for (i32 layer = threadIdx.x; layer < drawing.size; layer += blockDim.x) {
        i32 start = 0;
        for (i32 i = drawing.firstSpan; i < drawing.endSpan; ++i) {
            auto span = spans[i];
            if (layer < span.end) {
                i32 output = drawing.offset + layer;
                i32 relative = layer - start;
                if (span.source >= 0) {
                    bounds[output] = referenceBounds[span.source + relative];
                    prepared[output] = reference[span.source + relative];
                } else {
                    prepareTriangle(edits[~span.source + relative], bounds[output], prepared[output]);
                }
                break;
            }
            start = span.end;
        }
    }
}

bool sameTriangle(Triangle const& a, Triangle const& b) {
    return a.a.x == b.a.x && a.a.y == b.a.y && a.b.x == b.b.x && a.b.y == b.b.y &&
           a.c.x == b.c.x && a.c.y == b.c.y && a.color.toRGBA() == b.color.toRGBA();
}

template <typename T>
__device__ T warpSum(T value) {
    for (i32 delta = warpSizeInThreads / 2; delta > 0; delta /= 2)
        value += __shfl_down_sync(0xffffffffu, value, delta);
    return value;
}

template <typename T>
__device__ T blockSum(T value, T* warpSums) {
    i32 lane = threadIdx.x % warpSizeInThreads;
    i32 warp = threadIdx.x / warpSizeInThreads;
    value = warpSum(value);
    if (lane == 0)
        warpSums[warp] = value;
    __syncthreads();
    if (warp == 0)
        return warpSum(lane < warpsPerBlock ? warpSums[lane] : T(0));
    return 0;
}

template <typename I, bool sparse>
__global__ void rasterizeTiles(
    int4 const* bounds, TileTriangle<I> const* triangles, IndividualInfo const* individuals,
    float4 const* target, i32 width, i32 height, i32 tilesWide, i32 tileCount,
    TileJob const* changed, f32* tileErrors
) {
    i32 tile = blockIdx.x;
    i32 drawing = blockIdx.y;
    if constexpr (sparse) {
        auto job = changed[blockIdx.x];
        tile = job.tile;
        drawing = job.drawing;
    }
    i32 left = (tile % tilesWide) * tileSide;
    i32 top = (tile / tilesWide) * tileSide;
    i32 right = min(left + tileSide, width) - 1;
    i32 bottom = min(top + tileSide, height) - 1;
    i32 x = left + threadIdx.x % tileSide;
    i32 y = top + threadIdx.x / tileSide;
    bool validPixel = x <= right && y <= bottom;

    i32 lane = threadIdx.x % warpSizeInThreads;
    i32 warp = threadIdx.x / warpSizeInThreads;
    auto entry = individuals[drawing];
    i32 base = entry.offset;
    i32 count = entry.size;

    __shared__ TileTriangle<I> sharedTriangles[blockThreads];
    __shared__ bool fullyCovered[blockThreads];
    __shared__ i32 keptByWarp[warpsPerBlock];
    __shared__ f32 warpErrors[warpsPerBlock];

    float3 pixel = make_float3(0, 0, 0);
    for (i32 processed = 0; processed < count; processed += blockThreads) {
        i32 offset = processed + threadIdx.x;
        bool keep = false;
        if (offset < count) {
            auto box = bounds[base + offset];
            if (box.x <= right && box.y <= bottom && box.z >= left && box.w >= top) {
                auto const& t = triangles[base + offset];
                keep = t.a.maximum(left, top, right, bottom) >= 0 &&
                       t.b.maximum(left, top, right, bottom) >= 0 &&
                       t.c.maximum(left, top, right, bottom) >= 0;
            }
        }
        // Ballots and prefix counts compact in triangle order, preserving alpha compositing.
        u32 mask = __ballot_sync(0xffffffffu, keep);
        if (lane == 0)
            keptByWarp[warp] = __popc(mask);
        __syncthreads();

        i32 total = 0;
        i32 before = 0;
        #pragma unroll
        for (i32 w = 0; w < warpsPerBlock; ++w) {
            i32 kept = keptByWarp[w];
            total += kept;
            before += w < warp ? kept : 0;
        }
        if (keep) {
            i32 dest = before + __popc(mask & ((1u << lane) - 1));
            auto t = triangles[base + offset];
            sharedTriangles[dest] = t;
            fullyCovered[dest] = t.a.minimum(left, top, right, bottom) >= 0 &&
                                 t.b.minimum(left, top, right, bottom) >= 0 &&
                                 t.c.minimum(left, top, right, bottom) >= 0;
        }
        __syncthreads();

        if (validPixel) {
            for (i32 i = 0; i < total; ++i) {
                auto const& t = sharedTriangles[i];
                if (fullyCovered[i] ||
                    (t.a.value(x, y) >= 0 && t.b.value(x, y) >= 0 && t.c.value(x, y) >= 0)) {
                    auto blend = t.blend;
                    pixel.x = fmaf(pixel.x, blend.w, blend.x);
                    pixel.y = fmaf(pixel.y, blend.w, blend.y);
                    pixel.z = fmaf(pixel.z, blend.w, blend.z);
                }
            }
        }
        if (processed + blockThreads < count)
            __syncthreads();
    }

    f32 error = 0;
    if (validPixel) {
        auto expected = target[y * width + x];
        f32 r = expected.x - pixel.x;
        f32 g = expected.y - pixel.y;
        f32 b = expected.z - pixel.z;
        error = (r * r + g * g + b * b) * expected.w;
    }
    error = blockSum(error, warpErrors);
    if (threadIdx.x == 0)
        tileErrors[std::size_t(drawing) * tileCount + tile] = error;
}

__global__ void copyReferenceErrors(f32 const* reference, f32* errors, i32 tileCount) {
    i32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < tileCount)
        errors[std::size_t(blockIdx.y) * tileCount + i] = reference[i];
}

__global__ void reduceTileErrors(f32 const* tileErrors, i32 count, f64* fitness) {
    __shared__ f64 warpErrors[warpsPerBlock];
    auto errors = tileErrors + std::size_t(blockIdx.x) * count;
    f64 sum = 0;
    for (i32 i = threadIdx.x; i < count; i += blockThreads)
        sum += errors[i];
    sum = blockSum(sum, warpErrors);
    if (threadIdx.x == 0)
        fitness[blockIdx.x] = sum;
}

} // namespace

class CudaFitnessEngine::Engine {
public:
    Engine();
    void evaluate(std::vector<Individual>& individuals, TileBatch const* changes = nullptr);
    void keep(std::size_t candidate, Individual const& drawing);
    bool prepareAdditions(std::size_t proposals, u8 minimumOpacity);
    void submitAdditions(Triangle const* shapes, std::size_t count) { layerFit->submit(shapes, count); }
    void collectAdditions(std::vector<RgbaFit>& output);

private:
    template <typename I>
    void rasterize(DeviceBuffer<TileTriangle<I>>& prepared, i32 triangleCount, i32 populationSize,
                   std::vector<TileJob> const* changed, BatchInput input);
    void packEdits(Individual const& candidate, IndividualInfo& drawing, bool& narrow);
    TriangleInput pack(Triangle const& triangle, bool& narrow) const;

    std::vector<TriangleInput> triangles;
    std::vector<IndividualInfo> info;
    std::vector<LayerSpan> spans;
    std::vector<f64> fitness;
    Individual referenceDrawing;
    i32 referenceOffset = 0;
    bool referenceNarrow = false;
    bool lastNarrow = false;
    std::unique_ptr<CudaLayerFit> layerFit;
    DeviceBuffer<TriangleInput> deviceTriangles;
    DeviceBuffer<IndividualInfo> deviceInfo;
    BatchUpload packedUpload;
    DeviceBuffer<int4> bounds;
    DeviceBuffer<int4> referenceBounds;
    DeviceBuffer<TileTriangle<i32>> prepared32;
    DeviceBuffer<TileTriangle<i32>> referenceTriangles;
    DeviceBuffer<TileTriangle<i64>> prepared64;
    DeviceBuffer<float4> target;
    DeviceBuffer<f32> tileErrors;
    DeviceBuffer<f32> referenceErrors;
    DeviceBuffer<f64> deviceFitness;

    i32 width = globalCfg.targetImage.getWidth();
    i32 height = globalCfg.targetImage.getHeight();
    i32 tilesWide = (width + tileSide - 1) / tileSide;
    i32 tilesHigh = (height + tileSide - 1) / tileSide;
    i32 tileCount = tilesWide * tilesHigh;
};

CudaFitnessEngine::Engine::Engine() {
    auto const& image = globalCfg.targetImage;
    std::vector<float4> pixels(std::size_t(width) * height);
    for (std::size_t i = 0; i < pixels.size(); ++i) {
        auto p = image.getData() + 4 * i;
        f32 alpha = p[3] / 255.0f;
        pixels[i] = make_float4(alpha * p[0], alpha * p[1], alpha * p[2], 1.0 + image.getWeights()[i]);
    }
    target.reserve(pixels.size());
    target.upload(pixels.data(), pixels.size());
}

template <typename I>
void CudaFitnessEngine::Engine::rasterize(
    DeviceBuffer<TileTriangle<I>>& prepared, i32 triangleCount, i32 populationSize,
    std::vector<TileJob> const* changed, BatchInput input
) {
    if (triangleCount > 0) {
        i32 blocks = (triangleCount - 1) / blockThreads + 1;
        prepareTriangles<<<blocks, blockThreads>>>(input.edits, triangleCount, bounds.get(), prepared.get());
        CUDA_CHECK(cudaGetLastError());
    }

    if (changed) {
        dim3 grid((tileCount - 1) / blockThreads + 1, populationSize);
        copyReferenceErrors<<<grid, blockThreads>>>(referenceErrors.get(), tileErrors.get(), tileCount);
        CUDA_CHECK(cudaGetLastError());
        if (changed->empty())
            return;
        rasterizeTiles<I, true><<<changed->size(), blockThreads>>>(bounds.get(), prepared.get(), input.drawings,
            target.get(), width, height, tilesWide, tileCount, input.jobs, tileErrors.get());
    } else {
        dim3 grid(tileCount, populationSize);
        rasterizeTiles<I, false><<<grid, blockThreads>>>(bounds.get(), prepared.get(), input.drawings,
            target.get(), width, height, tilesWide, tileCount, nullptr, tileErrors.get());
    }
    CUDA_CHECK(cudaGetLastError());
}

TriangleInput CudaFitnessEngine::Engine::pack(Triangle const& triangle, bool& narrow) const {
    // Products and sums of edge coefficients fit in i32 within this coordinate range.
    constexpr i32 limit = 16'383;
    auto point = [&](Point<i32> p) {
        narrow = narrow && p.x >= -limit && p.x <= limit && p.y >= -limit && p.y <= limit;
        return make_int2(p.x, p.y);
    };
    return {point(triangle.a), point(triangle.b), point(triangle.c), triangle.color};
}

void CudaFitnessEngine::Engine::packEdits(Individual const& candidate, IndividualInfo& drawing, bool& narrow) {
    drawing.firstSpan = static_cast<i32>(spans.size());
    i32 referenceIndex = 0;
    i32 previousSource = 0;
    for (i32 i = 0; i < candidate.size(); ++i) {
        i32 match = referenceIndex;
        // Greedy candidates remove at most three layers. A short lookahead recovers the shared suffix.
        auto end = std::min(referenceIndex + 4, referenceDrawing.size());
        while (match < end && !sameTriangle(referenceDrawing[match], candidate[i]))
            ++match;

        i32 source;
        if (match < end) {
            source = match;
            referenceIndex = match + 1;
        } else {
            source = ~static_cast<i32>(triangles.size());
            triangles.push_back(pack(candidate[i], narrow));
            if (referenceIndex < referenceDrawing.size())
                ++referenceIndex;
        }
        bool continues = i > 0 && ((source >= 0 && previousSource >= 0 && source == previousSource + 1) ||
                                   (source < 0 && previousSource < 0 && source == previousSource - 1));
        if (continues)
            spans.back().end = i + 1;
        else
            spans.push_back({source, i + 1});
        previousSource = source;
    }
    drawing.endSpan = static_cast<i32>(spans.size());
}

void CudaFitnessEngine::Engine::evaluate(std::vector<Individual>& individuals, TileBatch const* changes) {
    if (individuals.empty())
        return;
    if (individuals.size() > 65535)
        throw std::runtime_error("CUDA supports at most 65535 individuals per batch");

    auto populationSize = static_cast<i32>(individuals.size());
    std::size_t fullTileCount = std::size_t(tileCount) * populationSize;
    auto changed = changes ? &changes->allJobs() : nullptr;
    if (changed && (changed->size() >= fullTileCount * 3 / 4 ||
                    changed->size() > std::numeric_limits<i32>::max()))
        changed = nullptr;
    bool narrow = width <= 16'384 && height <= 16'384;
    bool reuseLayers = changes && referenceNarrow;
    i32 triangleCount = 0;
    {
        ProfilerGuard guard("cudaFitness:prepare", "Prepare");
        info.resize(populationSize);
        fitness.resize(populationSize);
        triangles.clear();
        spans.clear();
        for (i32 i = 0; i < populationSize; ++i) {
            auto const& individual = individuals[i];
            if (individual.size() > std::numeric_limits<i32>::max() - triangleCount)
                throw std::runtime_error("CUDA triangle count exceeds the supported range");
            info[i] = {triangleCount, individual.size()};
            triangleCount += individual.size();
            if (reuseLayers)
                packEdits(individual, info[i], narrow);
        }
        if (!reuseLayers || !narrow || triangles.size() > std::size_t(triangleCount) / 2) {
            reuseLayers = false;
            triangles.clear();
            for (auto const& drawing : individuals)
                for (auto const& triangle : drawing)
                    triangles.push_back(pack(triangle, narrow));
        }
    }
    lastNarrow = narrow;

    BatchInput input{};
    {
        ProfilerGuard guard("cudaFitness:upload", "Upload");
        bounds.reserve(triangleCount);
        tileErrors.reserve(fullTileCount);
        deviceFitness.reserve(populationSize);
        if (narrow)
            prepared32.reserve(triangleCount);
        else
            prepared64.reserve(triangleCount);
        if (changes) {
            packedUpload.clear();
            auto triangleOffset = packedUpload.append(triangles);
            auto drawingOffset = packedUpload.append(info);
            auto spanOffset = reuseLayers ? packedUpload.append(spans) : 0;
            auto tileOffset = changed ? packedUpload.append(*changed) : 0;
            packedUpload.upload();
            input = {packedUpload.at<TriangleInput>(triangleOffset), packedUpload.at<IndividualInfo>(drawingOffset),
                     reuseLayers ? packedUpload.at<LayerSpan>(spanOffset) : nullptr,
                     changed ? packedUpload.at<TileJob>(tileOffset) : nullptr};
        } else {
            deviceTriangles.reserve(triangles.size());
            deviceInfo.reserve(populationSize);
            deviceTriangles.upload(triangles.data(), triangles.size());
            deviceInfo.upload(info.data(), info.size());
            input = {deviceTriangles.get(), deviceInfo.get(), nullptr, nullptr};
        }
    }

    {
        ProfilerGuard guard("cudaFitness:kernels", "Kernels and download");
        if (reuseLayers && triangleCount) {
            auto residentBounds = referenceDrawing.size() ? referenceBounds.get() + referenceOffset : nullptr;
            auto residentLayers = referenceDrawing.size() ? referenceTriangles.get() + referenceOffset : nullptr;
            assembleCandidates<<<populationSize, 128>>>(input.drawings, input.spans, input.edits,
                residentBounds, residentLayers, bounds.get(), prepared32.get());
            CUDA_CHECK(cudaGetLastError());
        }
        if (narrow)
            rasterize(prepared32, reuseLayers ? 0 : triangleCount, populationSize, changed, input);
        else
            rasterize(prepared64, triangleCount, populationSize, changed, input);
        reduceTileErrors<<<populationSize, blockThreads>>>(tileErrors.get(), tileCount, deviceFitness.get());
        CUDA_CHECK(cudaGetLastError());
        deviceFitness.download(fitness.data(), fitness.size());
    }

    for (i32 i = 0; i < populationSize; ++i)
        individuals[i].setFitness(std::pow(fitness[i], 0.7));
}

void CudaFitnessEngine::Engine::keep(std::size_t candidate, Individual const& drawing) {
    referenceErrors.retain(tileErrors.get() + candidate * tileCount, tileCount);
    referenceNarrow = lastNarrow;
    if (referenceNarrow) {
        referenceDrawing = drawing;
        referenceOffset = info[candidate].offset;
        std::swap(referenceTriangles, prepared32);
        std::swap(referenceBounds, bounds);
    }
}

bool CudaFitnessEngine::Engine::prepareAdditions(std::size_t proposals, u8 minimumOpacity) {
    if (!referenceNarrow || proposals < 192)
        return false;
    if (!layerFit)
        layerFit = std::make_unique<CudaLayerFit>(globalCfg.targetImage);
    i32 count = referenceDrawing.size();
    auto residentBounds = count ? referenceBounds.get() + referenceOffset : nullptr;
    auto residentLayers = count ? referenceTriangles.get() + referenceOffset : nullptr;
    layerFit->prepare(count, residentBounds, residentLayers, target.get(), proposals, minimumOpacity);
    return true;
}

void CudaFitnessEngine::Engine::collectAdditions(std::vector<RgbaFit>& output) {
    ProfilerGuard guard("cuda:layer-additions", "Collect GPU addition fits");
    layerFit->collect(output);
}

CudaFitnessEngine::CudaFitnessEngine() : impl(std::make_unique<Engine>()) {}
CudaFitnessEngine::~CudaFitnessEngine() = default;

void CudaFitnessEngine::evaluate_impl(std::vector<Individual>& individuals) {
    impl->evaluate(individuals);
}

void CudaFitnessEngine::evaluateTilesImpl(std::vector<Individual>& individuals, TileBatch const* changes) {
    impl->evaluate(individuals, changes);
}

void CudaFitnessEngine::keepTilesImpl(std::size_t candidate, Individual const& drawing) {
    impl->keep(candidate, drawing);
}

bool CudaFitnessEngine::prepareLayerAdditions(std::size_t count, u8 minimumOpacity) {
    return impl->prepareAdditions(count, minimumOpacity);
}

void CudaFitnessEngine::submitLayerAdditions(Triangle const* shapes, std::size_t count) {
    impl->submitAdditions(shapes, count);
}

void CudaFitnessEngine::collectLayerAdditions(std::vector<RgbaFit>& output) {
    impl->collectAdditions(output);
}

GA_NAMESPACE_END
