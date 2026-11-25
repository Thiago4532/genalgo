#ifndef GENALGO_CUDA_TRIANGLES_CUH
#define GENALGO_CUDA_TRIANGLES_CUH

#include "Color.hpp"
#include <cuda_runtime.h>

GA_NAMESPACE_BEGIN

struct TriangleInput {
    int2 a, b, c;
    Color color;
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
__device__ void prepareTriangle(TriangleInput input, int4& bounds, TileTriangle<I>& prepared) {
    auto [a, b, c, color] = input;
    auto ab = makeEdge<I>(a, b);
    auto area = ab.value(c.x, c.y);
    if (area == 0 || color.a == 0) {
        bounds = make_int4(0, 0, -1, -1);
        prepared = {};
        return;
    }
    if (area < 0) {
        auto tmp = b;
        b = c;
        c = tmp;
        ab = makeEdge<I>(a, b);
    }

    f32 alpha = color.a / 255.0f;
    bounds = make_int4(min(a.x, min(b.x, c.x)), min(a.y, min(b.y, c.y)),
                       max(a.x, max(b.x, c.x)), max(a.y, max(b.y, c.y)));
    prepared = {ab, makeEdge<I>(b, c), makeEdge<I>(c, a),
                make_float4(alpha * color.r, alpha * color.g, alpha * color.b, 1.0f - alpha)};
}

GA_NAMESPACE_END

#endif
