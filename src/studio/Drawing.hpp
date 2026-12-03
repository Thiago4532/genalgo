#pragma once

#include "Point.hpp"
#include <algorithm>
#include <array>
#include <vector>

namespace genalgo::studio {

enum class BrushTip : u8 { flat, dab, liner, dry, count };

struct Pose {
    std::array<Point<f32>, 3> vertices{};
    std::array<f32, 4> rgba{};
    u32 id = 0;
    BrushTip tip = BrushTip::flat;
    u8 variant = 0;
};

using Drawing = std::vector<Pose>;

struct PaintEdit {
    std::size_t from, to;
    Pose stroke;
};

// Scene coordinates are centered on the canvas and use its height as the unit on both axes.
struct ImageFrame {
    f32 width = 0;
    f32 height = 0;

    static ImageFrame fit(f32 canvasAspect, f32 imageAspect) {
        return {std::min(canvasAspect, imageAspect), std::min(1.f, canvasAspect / imageAspect)};
    }

    Point<f32> toScene(Point<f32> p) const {
        return {(p.x - .5f) * width, (p.y - .5f) * height};
    }

    Point<f32> toImage(Point<f32> p) const {
        return {p.x / width + .5f, p.y / height + .5f};
    }

    bool overlaps(Pose const& pose) const {
        auto const& v = pose.vertices;
        auto [left, right] = std::minmax({v[0].x, v[1].x, v[2].x});
        auto [top, bottom] = std::minmax({v[0].y, v[1].y, v[2].y});
        return right > -width / 2 && left < width / 2 && bottom > -height / 2 && top < height / 2;
    }
};

} // namespace genalgo::studio
