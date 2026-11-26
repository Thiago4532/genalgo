#include "CudaLayerFit.cuh"

#include "Image.hpp"
#include <cstring>

GA_NAMESPACE_BEGIN
namespace {

constexpr i32 tileSide = 16;
constexpr i32 tileThreads = tileSide * tileSide;
constexpr i32 warpSize = 32;
constexpr i32 scoreThreads = 128;

__device__ bool overlaps(TileTriangle<i32> const& shape, int4 box, PixelBounds tile) {
    return box.x <= tile.right && box.y <= tile.bottom && box.z >= tile.left && box.w >= tile.top &&
        shape.a.maximum(tile.left, tile.top, tile.right, tile.bottom) >= 0 &&
        shape.b.maximum(tile.left, tile.top, tile.right, tile.bottom) >= 0 &&
        shape.c.maximum(tile.left, tile.top, tile.right, tile.bottom) >= 0;
}

__device__ bool contains(TileTriangle<i32> const& shape, i32 x, i32 y) {
    return shape.a.value(x, y) >= 0 && shape.b.value(x, y) >= 0 && shape.c.value(x, y) >= 0;
}

__device__ void add(LayerMoments& sum, LayerMoments const& value) {
    sum.squareTransmission += value.squareTransmission;
    sum.squareLower += value.squareLower;
    sum.mixed += value.mixed;
    #pragma unroll
    for (i32 c = 0; c < 3; ++c) {
        sum.lower[c] += value.lower[c];
        sum.residual[c] += value.residual[c];
    }
}

__global__ void sampleAdditionMoments(i32 layerCount, int4 const* bounds, TileTriangle<i32> const* layers,
                                      float4 const* target, f64 const* weights, i32 width, i32 stride,
                                      i32 columns, i32 rows, LayerMoments* samples) {
    i32 firstCol = blockIdx.x * tileSide;
    i32 firstRow = blockIdx.y * tileSide;
    i32 col = firstCol + threadIdx.x % tileSide;
    i32 row = firstRow + threadIdx.x / tileSide;
    i32 x = col * stride;
    i32 y = row * stride;
    bool valid = col < columns && row < rows;
    PixelBounds tile{firstCol * stride, firstRow * stride,
                     min(columns - 1, firstCol + tileSide - 1) * stride,
                     min(rows - 1, firstRow + tileSide - 1) * stride};

    __shared__ i32 visibleLayers[tileThreads];
    __shared__ i32 warpCounts[tileThreads / warpSize];
    i32 lane = threadIdx.x % warpSize;
    i32 warp = threadIdx.x / warpSize;
    float3 full = make_float3(0, 0, 0);
    for (i32 base = 0; base < layerCount; base += tileThreads) {
        i32 index = base + threadIdx.x;
        bool keep = index < layerCount && overlaps(layers[index], bounds[index], tile);
        u32 bits = __ballot_sync(0xffffffffu, keep);
        if (lane == 0)
            warpCounts[warp] = __popc(bits);
        __syncthreads();
        i32 preceding = 0;
        i32 total = 0;
        #pragma unroll
        for (i32 i = 0; i < tileThreads / warpSize; ++i) {
            total += warpCounts[i];
            preceding += i < warp ? warpCounts[i] : 0;
        }
        if (keep)
            visibleLayers[preceding + __popc(bits & ((1u << lane) - 1))] = index;
        __syncthreads();

        if (valid) {
            for (i32 i = 0; i < total; ++i) {
                auto const& shape = layers[visibleLayers[i]];
                if (contains(shape, x, y)) {
                    auto blend = shape.blend;
                    full = make_float3(full.x * blend.w + blend.x, full.y * blend.w + blend.y,
                                       full.z * blend.w + blend.z);
                }
            }
        }
        if (base + tileThreads < layerCount)
            __syncthreads();
    }

    if (valid) {
        i32 pixel = y * width + x;
        auto expected = target[pixel];
        f64 weight = 1 + weights[row * columns + col];
        f64 lower[]{full.x, full.y, full.z};
        f64 residual[]{expected.x - full.x, expected.y - full.y, expected.z - full.z};
        LayerMoments sample{};
        sample.squareTransmission = weight;
        for (i32 c = 0; c < 3; ++c) {
            sample.lower[c] = weight * lower[c];
            sample.residual[c] = weight * residual[c];
            sample.squareLower += weight * lower[c] * lower[c];
            sample.mixed += weight * lower[c] * residual[c];
        }
        samples[row * columns + col] = sample;
    }
}

__device__ LayerMoments sumWarp(LayerMoments total) {
    for (i32 offset = warpSize / 2; offset > 0; offset /= 2) {
        total.squareTransmission += __shfl_down_sync(0xffffffffu, total.squareTransmission, offset);
        total.squareLower += __shfl_down_sync(0xffffffffu, total.squareLower, offset);
        total.mixed += __shfl_down_sync(0xffffffffu, total.mixed, offset);
        #pragma unroll
        for (i32 c = 0; c < 3; ++c) {
            total.lower[c] += __shfl_down_sync(0xffffffffu, total.lower[c], offset);
            total.residual[c] += __shfl_down_sync(0xffffffffu, total.residual[c], offset);
        }
    }
    return total;
}

__global__ void scoreAdditionShapes(Triangle const* input, LayerMoments const* samples, i32 stride,
                                    i32 columns, i32 rows, u8 minimumOpacity, RgbaFit* output) {
    auto candidate = input[blockIdx.x];
    auto point = [](Point<i32> p) { return make_int2(p.x, p.y); };
    int4 bounds;
    TileTriangle<i32> shape;
    prepareTriangle({point(candidate.a), point(candidate.b), point(candidate.c), {0, 0, 0, 255}}, bounds, shape);
    i32 left = (max(0, bounds.x) + stride - 1) / stride;
    i32 top = (max(0, bounds.y) + stride - 1) / stride;
    i32 right = min(columns - 1, bounds.z / stride);
    i32 bottom = min(rows - 1, bounds.w / stride);
    if (bounds.z < 0 || bounds.w < 0 || left > right || top > bottom) {
        if (threadIdx.x == 0)
            output[blockIdx.x] = {};
        return;
    }

    i32 span = right - left + 1;
    i32 count = span * (bottom - top + 1);
    LayerMoments total{};
    for (i32 i = threadIdx.x; i < count; i += scoreThreads) {
        i32 row = top + i / span;
        i32 col = left + i % span;
        if (contains(shape, col * stride, row * stride))
            add(total, samples[row * columns + col]);
    }

    __shared__ LayerMoments byWarp[scoreThreads / warpSize];
    total = sumWarp(total);
    if (threadIdx.x % warpSize == 0)
        byWarp[threadIdx.x / warpSize] = total;
    __syncthreads();
    if (threadIdx.x == 0) {
        LayerMoments result{};
        for (auto const& warp : byWarp)
            add(result, warp);
        output[blockIdx.x] = result.fit(minimumOpacity);
    }
}

} // namespace

CudaLayerFit::CudaLayerFit(Image const& image)
    : width(image.getWidth()), stride(layerFitSampleStride({0, 0, width - 1, image.getHeight() - 1})),
      columns((width - 1) / stride + 1), rows((image.getHeight() - 1) / stride + 1) {
    auto size = std::size_t(columns) * rows;
    std::vector<f64> sampled;
    sampled.reserve(size);
    for (i32 y = 0; y < rows; ++y)
        for (i32 x = 0; x < columns; ++x)
            sampled.push_back(image.getWeights()[(y * width + x) * stride]);
    weights.reserve(size);
    weights.upload(sampled.data(), size);
    moments.reserve(size);
}

void CudaLayerFit::prepare(i32 layerCount, int4 const* bounds, TileTriangle<i32> const* layers,
                           float4 const* target, std::size_t count, u8 minimumOpacity) {
    if (count > capacity) {
        Triangle* host = nullptr;
        CUDA_CHECK(cudaMallocHost(&host, count * sizeof(Triangle)));
        pinnedShapes.reset(host);
        capacity = count;
    }
    additionShapes.reserve(count);
    additionFits.reserve(count);
    submitted = 0;
    this->minimumOpacity = minimumOpacity;
    dim3 tiles((columns + tileSide - 1) / tileSide, (rows + tileSide - 1) / tileSide);
    sampleAdditionMoments<<<tiles, tileThreads>>>(layerCount, bounds, layers, target, weights.get(),
        width, stride, columns, rows, moments.get());
    CUDA_CHECK(cudaGetLastError());
}

void CudaLayerFit::submit(Triangle const* shapes, std::size_t count) {
    if (count == 0)
        return;
    if (count > capacity - submitted)
        throw std::logic_error("CUDA addition batch exceeds its prepared capacity");
    auto* host = pinnedShapes.get() + submitted;
    auto* device = additionShapes.get() + submitted;
    auto bytes = count * sizeof(Triangle);
    std::memcpy(host, shapes, bytes);
    CUDA_CHECK(cudaMemcpyAsync(device, host, bytes, cudaMemcpyHostToDevice));
    scoreAdditionShapes<<<count, scoreThreads>>>(device, moments.get(), stride,
        columns, rows, minimumOpacity, additionFits.get() + submitted);
    CUDA_CHECK(cudaGetLastError());
    submitted += count;
}

void CudaLayerFit::collect(std::vector<RgbaFit>& output) {
    output.resize(submitted);
    additionFits.download(output.data(), output.size());
}

GA_NAMESPACE_END
