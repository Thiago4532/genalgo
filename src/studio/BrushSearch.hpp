#pragma once

#include "Brush.hpp"
#include "Image.hpp"
#include "Vec.hpp"
#include <optional>
#include <random>
#include <span>

namespace genalgo::studio {

struct PaintSurface;

class BrushSearch {
public:
    BrushSearch(Image const& image, Drawing const& seed, ImageFrame frame, i32 limit,
                u8 minimumOpacity, u32& nextId, u32 randomSeed,
                bool appendOnly = false, PaintSurface const* backdrop = nullptr,
                std::optional<std::size_t> archived = {});

    bool canStep(bool reuse) const;
    bool step(bool reuse);
    Drawing drawing() const;
    std::optional<PaintEdit> retouch();
    std::size_t firstStroke() const { return archived.value_or(0); }
    void archive(std::size_t through);

private:
    struct Stroke {
        Pose pose;
        BrushGeometry geometry;
        PixelBounds area;
        std::vector<BrushSample> samples;

        Stroke(Pose pose, PixelBounds frame)
            : pose(pose), geometry(pose.vertices, pose.tip, pose.variant), area(geometry.bounds(frame)) {}
        BrushSample sample(i32 x, i32 y, BrushTexture const& mask) const;
        void cacheMask();
    };

    void paint(Stroke const& stroke, PixelBounds area, std::span<Vec3f> destination,
               std::span<f32> transmission = {}) const;
    void updateErrors(PixelBounds area);
    Pose propose(i32 tile, i32 trial, std::optional<std::size_t> replace);
    f64 preparePatch(PixelBounds area, std::size_t omitted, bool sameDepth);
    void restorePatch();
    f64 fit(Stroke& stroke, i32 stride, bool sameDepth) const;
    bool place(std::optional<std::size_t> replace);
    bool refine(std::size_t index);
    Pose toImage(Pose pose) const;
    f32 randomBetween(f32 low, f32 high);

    const i32 width, height, limit;
    const f32 minimumOpacity;
    const bool appendOnly;
    const PixelBounds frame;
    static constexpr i32 tileSize = 20;
    const i32 columns;
    u32& nextId;
    std::mt19937 random;
    std::vector<Stroke> strokes;
    std::vector<Vec3f> target, canvas, backing, without, below;
    std::vector<f32> transmission, weights;
    std::vector<f64> errors;
    PixelBounds patch{0, 0, -1, -1};
    std::size_t refinement = 0;
    std::size_t failedPlacements = 0;
    std::optional<std::size_t> archived;
};

} // namespace genalgo::studio
