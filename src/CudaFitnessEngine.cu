#include "CudaFitnessEngine.hpp"

#include <algorithm>
#include <cmath>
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

void cudaCheck(cudaError_t error, const char* operation) {
    if (error != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(error));
}

#define CUDA_CHECK(expr) cudaCheck(expr, #expr)

template <typename T>
class DeviceBuffer {
    struct Deleter {
        void operator()(T* ptr) const { cudaFree(ptr); }
    };

public:
    void reserve(std::size_t count) {
        if (count <= capacity)
            return;
        auto next = std::max(count, capacity + capacity / 2);
        T* ptr = nullptr;
        CUDA_CHECK(cudaMalloc(&ptr, next * sizeof(T)));
        data.reset(ptr);
        capacity = next;
    }

    T* get() const { return data.get(); }

    void upload(T const* host, std::size_t count) {
        if (count > 0)
            CUDA_CHECK(cudaMemcpy(get(), host, count * sizeof(T), cudaMemcpyHostToDevice));
    }

    void download(T* host, std::size_t count) const {
        CUDA_CHECK(cudaMemcpy(host, get(), count * sizeof(T), cudaMemcpyDeviceToHost));
    }

private:
    std::unique_ptr<T, Deleter> data;
    std::size_t capacity = 0;
};

struct TriangleInput {
    int2 a, b, c;
    Color color;
};

struct IndividualInfo {
    i32 offset;
    i32 size;
};

template <typename I>
struct Edge {
    i32 x, y;
    I constant;

    __device__ I value(i32 px, i32 py) const {
        return I(x) * px + I(y) * py + constant;
    }

    __device__ I maximum(i32 left, i32 top, i32 right, i32 bottom) const {
        return value(x > 0 ? right : left, y > 0 ? bottom : top);
    }

    __device__ I minimum(i32 left, i32 top, i32 right, i32 bottom) const {
        return value(x > 0 ? left : right, y > 0 ? top : bottom);
    }
};

template <typename I>
struct TileTriangle {
    Edge<I> a, b, c;
    float4 blend;
};

template <typename I>
__device__ Edge<I> makeEdge(int2 a, int2 b) {
    return {a.y - b.y, b.x - a.x, I(a.x) * b.y - I(a.y) * b.x};
}

template <typename I>
__global__ void prepareTriangles(TriangleInput const* input, i32 count, int4* bounds, TileTriangle<I>* prepared) {
    i32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count)
        return;
    auto [a, b, c, color] = input[idx];
    auto ab = makeEdge<I>(a, b);
    auto area = ab.value(c.x, c.y);
    if (area == 0 || color.a == 0) {
        bounds[idx] = make_int4(0, 0, -1, -1);
        return;
    }
    if (area < 0) {
        auto tmp = b;
        b = c;
        c = tmp;
        ab = makeEdge<I>(a, b);
    }

    f32 alpha = color.a / 255.0f;
    bounds[idx] = make_int4(min(a.x, min(b.x, c.x)), min(a.y, min(b.y, c.y)),
                            max(a.x, max(b.x, c.x)), max(a.y, max(b.y, c.y)));
    prepared[idx] = {ab, makeEdge<I>(b, c), makeEdge<I>(c, a),
                     make_float4(alpha * color.r, alpha * color.g, alpha * color.b, 1.0f - alpha)};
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
    auto [base, count] = individuals[drawing];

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
    void keep(std::size_t candidate);

private:
    template <typename I>
    void rasterize(DeviceBuffer<TileTriangle<I>>& prepared, i32 triangleCount, i32 populationSize,
                   std::vector<TileJob> const* changed);

    std::vector<TriangleInput> triangles;
    std::vector<IndividualInfo> info;
    std::vector<f64> fitness;
    DeviceBuffer<TriangleInput> deviceTriangles;
    DeviceBuffer<IndividualInfo> deviceInfo;
    DeviceBuffer<int4> bounds;
    DeviceBuffer<TileTriangle<i32>> prepared32;
    DeviceBuffer<TileTriangle<i64>> prepared64;
    DeviceBuffer<float4> target;
    DeviceBuffer<f32> tileErrors;
    DeviceBuffer<f32> referenceErrors;
    DeviceBuffer<TileJob> deviceJobs;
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
    std::vector<TileJob> const* changed
) {
    if (triangleCount > 0) {
        i32 blocks = (triangleCount - 1) / blockThreads + 1;
        prepareTriangles<<<blocks, blockThreads>>>(deviceTriangles.get(), triangleCount, bounds.get(), prepared.get());
        CUDA_CHECK(cudaGetLastError());
    }

    if (changed) {
        dim3 grid((tileCount - 1) / blockThreads + 1, populationSize);
        copyReferenceErrors<<<grid, blockThreads>>>(referenceErrors.get(), tileErrors.get(), tileCount);
        CUDA_CHECK(cudaGetLastError());
        if (changed->empty())
            return;
        rasterizeTiles<I, true><<<changed->size(), blockThreads>>>(bounds.get(), prepared.get(), deviceInfo.get(),
            target.get(), width, height, tilesWide, tileCount, deviceJobs.get(), tileErrors.get());
    } else {
        dim3 grid(tileCount, populationSize);
        rasterizeTiles<I, false><<<grid, blockThreads>>>(bounds.get(), prepared.get(), deviceInfo.get(),
            target.get(), width, height, tilesWide, tileCount, nullptr, tileErrors.get());
    }
    CUDA_CHECK(cudaGetLastError());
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
    // Products and sums of edge coefficients fit in i32 within this coordinate range.
    constexpr i32 narrowLimit = 16383;
    bool narrow = width <= narrowLimit + 1 && height <= narrowLimit + 1;
    {
        ProfilerGuard guard("cudaFitness:prepare", "Prepare");
        info.resize(populationSize);
        fitness.resize(populationSize);
        triangles.clear();
        auto pack = [&](Point<i32> p) {
            narrow = narrow && p.x >= -narrowLimit && p.x <= narrowLimit &&
                               p.y >= -narrowLimit && p.y <= narrowLimit;
            return make_int2(p.x, p.y);
        };
        for (i32 i = 0; i < populationSize; ++i) {
            auto const& individual = individuals[i];
            if (triangles.size() + individual.size() > std::numeric_limits<i32>::max())
                throw std::runtime_error("CUDA triangle count exceeds the supported range");
            info[i] = {static_cast<i32>(triangles.size()), individual.size()};
            for (auto const& t : individual)
                triangles.push_back({pack(t.a), pack(t.b), pack(t.c), t.color});
        }
    }

    {
        ProfilerGuard guard("cudaFitness:upload", "Upload");
        deviceTriangles.reserve(triangles.size());
        bounds.reserve(triangles.size());
        deviceInfo.reserve(populationSize);
        tileErrors.reserve(fullTileCount);
        deviceFitness.reserve(populationSize);
        if (narrow)
            prepared32.reserve(triangles.size());
        else
            prepared64.reserve(triangles.size());
        deviceTriangles.upload(triangles.data(), triangles.size());
        deviceInfo.upload(info.data(), info.size());
        if (changed) {
            deviceJobs.reserve(changed->size());
            deviceJobs.upload(changed->data(), changed->size());
        }
    }

    {
        ProfilerGuard guard("cudaFitness:kernels", "Kernels and download");
        if (narrow)
            rasterize(prepared32, triangles.size(), populationSize, changed);
        else
            rasterize(prepared64, triangles.size(), populationSize, changed);
        reduceTileErrors<<<populationSize, blockThreads>>>(tileErrors.get(), tileCount, deviceFitness.get());
        CUDA_CHECK(cudaGetLastError());
        deviceFitness.download(fitness.data(), fitness.size());
    }

    for (i32 i = 0; i < populationSize; ++i)
        individuals[i].setFitness(std::pow(fitness[i], 0.7));
}

void CudaFitnessEngine::Engine::keep(std::size_t candidate) {
    referenceErrors.reserve(tileCount);
    auto source = tileErrors.get() + candidate * tileCount;
    CUDA_CHECK(cudaMemcpyAsync(referenceErrors.get(), source, std::size_t(tileCount) * sizeof(f32),
                               cudaMemcpyDeviceToDevice));
}

CudaFitnessEngine::CudaFitnessEngine() : impl(std::make_unique<Engine>()) {}
CudaFitnessEngine::~CudaFitnessEngine() = default;

void CudaFitnessEngine::evaluate_impl(std::vector<Individual>& individuals) {
    impl->evaluate(individuals);
}

void CudaFitnessEngine::evaluateTilesImpl(std::vector<Individual>& individuals, TileBatch const* changes) {
    impl->evaluate(individuals, changes);
}

void CudaFitnessEngine::keepTilesImpl(std::size_t candidate) {
    impl->keep(candidate);
}

GA_NAMESPACE_END
