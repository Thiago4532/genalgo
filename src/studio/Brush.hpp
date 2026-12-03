#pragma once

#include "Drawing.hpp"
#include "TriangleRasterizer.hpp"
#include <cmath>

namespace genalgo::studio {

inline constexpr int brushMaskWidth = 96;
inline constexpr int brushMaskHeight = 48;
inline constexpr auto brushTipCount = static_cast<std::size_t>(BrushTip::count);

using BrushMask = std::array<u8, brushMaskWidth * brushMaskHeight>;
std::array<BrushMask, brushTipCount> const& brushMasks();

// The first two points are the ends of the stamp. The third sets its half width.
struct BrushGeometry {
    explicit BrushGeometry(std::array<Point<f32>, 3> const& points, BrushTip tip = BrushTip::flat)
        : start(points[0]), end(points[1]), axis(end - start), tip(tip) {
        auto length = std::hypot(axis.x, axis.y);
        if (length <= .000001f)
            return;
        normal = {-axis.y / length, axis.x / length};
        auto handle = points[2] - (start + end) / 2.f;
        radius = std::abs(handle.x * normal.x + handle.y * normal.y);
        inverseLengthSquared = 1.f / (length * length);
    }

    bool valid() const { return radius > .000001f; }

    std::array<Point<f32>, 4> corners() const {
        auto edge = normal * radius;
        return {start - edge, end - edge, end + edge, start + edge};
    }

    PixelBounds bounds(PixelBounds clip) const;
    f32 coverage(Point<f32> pixel) const;

    Point<f32> start, end, axis;
    Point<f32> normal{0.f, 0.f};
    f32 radius = 0;
    f32 inverseLengthSquared = 0;
    BrushTip tip;
};

} // namespace genalgo::studio
