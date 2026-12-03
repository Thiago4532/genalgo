#pragma once

#include "Brush.hpp"
#include "Image.hpp"
#include "Vec.hpp"
#include <random>
#include <span>

namespace genalgo::studio {

class BrushSearch {
public:
    BrushSearch(Image const& image, Drawing const& seed, ImageFrame frame, i32 limit,
                u8 minimumOpacity, u32& nextId, u32 randomSeed);

    bool canStep(bool reuse) const;
    bool step(bool reuse);
    Drawing drawing() const;

private:
    struct Stroke {
        Pose pose;
        BrushGeometry geometry;
        PixelBounds area;

        Stroke(Pose pose, PixelBounds frame) : pose(pose), geometry(pose.vertices), area(geometry.bounds(frame)) {}
    };

    void paint(Stroke const& stroke, PixelBounds area, std::span<Vec3f> destination) const;
    void updateErrors(PixelBounds area);
    Pose propose(i32 tile, i32 trial, bool replacing);
    f64 fit(Stroke& stroke, PixelBounds patch, std::span<Vec3f const> under, i32 stride) const;
    f32 randomBetween(f32 low, f32 high);

    const Image& image;
    const i32 width, height, limit;
    const f32 minimumOpacity;
    const PixelBounds frame;
    static constexpr i32 tileSize = 20;
    const i32 columns;
    u32& nextId;
    std::mt19937 random;
    std::vector<Stroke> strokes;
    std::vector<Vec3f> target, canvas, under;
    std::vector<f64> errors;
};

} // namespace genalgo::studio
