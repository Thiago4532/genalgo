#ifndef GENALGO_TRIANGLE_RASTERIZER_HPP
#define GENALGO_TRIANGLE_RASTERIZER_HPP

#include "Triangle.hpp"
#include "Vec.hpp"
#include <algorithm>

GA_NAMESPACE_BEGIN

struct PixelBounds {
    i32 left, top, right, bottom;

    bool empty() const { return left > right || top > bottom; }

    PixelBounds intersect(PixelBounds other) const {
        return {std::max(left, other.left), std::max(top, other.top),
                std::min(right, other.right), std::min(bottom, other.bottom)};
    }

    PixelBounds unite(PixelBounds other) const {
        if (empty()) return other;
        if (other.empty()) return *this;
        return {std::min(left, other.left), std::min(top, other.top),
                std::max(right, other.right), std::max(bottom, other.bottom)};
    }
};

class TriangleCoverage {
    struct Edge {
        i64 dx, dy, offset;

        Edge(Point<i32> a, Point<i32> b)
            : dx(i64(a.y) - b.y), dy(i64(b.x) - a.x),
              offset(i64(a.x) * b.y - i64(a.y) * b.x) {}

        i64 at(i32 x, i32 y) const { return dx * x + dy * y + offset; }

        void reverse() { dx = -dx; dy = -dy; offset = -offset; }
    };

    Edge ab, bc, ca;

public:
    explicit TriangleCoverage(Triangle const& t)
        : ab(t.a, t.b), bc(t.b, t.c), ca(t.c, t.a),
          bounds{std::min({t.a.x, t.b.x, t.c.x}), std::min({t.a.y, t.b.y, t.c.y}),
                 std::max({t.a.x, t.b.x, t.c.x}), std::max({t.a.y, t.b.y, t.c.y})} {
        auto area = ab.at(t.c.x, t.c.y);
        if (area == 0)
            bounds = {0, 0, -1, -1};
        if (area < 0) {
            ab.reverse();
            bc.reverse();
            ca.reverse();
        }
    }

    bool contains(i32 x, i32 y) const {
        return ab.at(x, y) >= 0 && bc.at(x, y) >= 0 && ca.at(x, y) >= 0;
    }

    // Clip an inclusive pixel span against the three half-planes of the triangle.
    bool clipRow(i32 y, i32& left, i32& right) const {
        for (auto const* edge : {&ab, &bc, &ca}) {
            auto start = edge->at(left, y);
            auto end = edge->at(right, y);
            if (start < 0 && end < 0)
                return false;
            if (start < 0)
                left += static_cast<i32>(1 + (-start - 1) / edge->dx);
            else if (end < 0)
                right -= static_cast<i32>(1 + (-end - 1) / -edge->dx);
        }
        return true;
    }

    PixelBounds bounds;
};

template <typename T>
void rasterizeTriangle(Vec3<T>* canvas, TriangleCoverage const& coverage, Color color, i32 stride,
                       PixelBounds clip, Point<i32> origin) {
    auto [left, top, right, bottom] = coverage.bounds.intersect(clip);
    if (left > right || top > bottom || color.a == 0)
        return;

    T alpha = color.a / T(255);
    T inverse = T(1) - alpha;
    T red = color.r * alpha;
    T green = color.g * alpha;
    T blue = color.b * alpha;
    for (i32 y = top; y <= bottom; ++y) {
        for (i32 x = left; x <= right; ++x) {
            if (!coverage.contains(x, y))
                continue;
            auto& pixel = canvas[(y - origin.y) * stride + x - origin.x];
            pixel.x = pixel.x * inverse + red;
            pixel.y = pixel.y * inverse + green;
            pixel.z = pixel.z * inverse + blue;
        }
    }
}

template <typename T>
void rasterizeTriangle(Vec3<T>* canvas, Triangle const& triangle, i32 width, PixelBounds clip) {
    rasterizeTriangle(canvas, TriangleCoverage(triangle), triangle.color, width, clip, {0, 0});
}

GA_NAMESPACE_END

#endif
