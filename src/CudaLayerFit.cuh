#ifndef GENALGO_CUDA_LAYER_FIT_CUH
#define GENALGO_CUDA_LAYER_FIT_CUH

#include "CudaDeviceBuffer.cuh"
#include "CudaTriangles.cuh"
#include "LayerFitMath.hpp"
#include <vector>

GA_NAMESPACE_BEGIN

class Image;

// Scores each addition against the same resident drawing on a shared sampling grid.
class CudaLayerFit {
public:
    explicit CudaLayerFit(Image const& image);

    void prepare(i32 layerCount, int4 const* bounds, TileTriangle<i32> const* layers, float4 const* target,
                 std::size_t count, u8 minimumOpacity);
    void submit(Triangle const* shapes, std::size_t count);
    void collect(std::vector<RgbaFit>& output);

private:
    i32 width, stride, columns, rows;
    struct PinnedDeleter { void operator()(Triangle* ptr) const { cudaFreeHost(ptr); } };
    std::unique_ptr<Triangle, PinnedDeleter> pinnedShapes;
    DeviceBuffer<f64> weights;
    DeviceBuffer<LayerMoments> moments;
    DeviceBuffer<Triangle> additionShapes;
    DeviceBuffer<RgbaFit> additionFits;
    std::size_t capacity = 0;
    std::size_t submitted = 0;
    u8 minimumOpacity = 1;
};

GA_NAMESPACE_END

#endif
