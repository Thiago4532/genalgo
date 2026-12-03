#pragma once

#include "Drawing.hpp"
#include "TriangleRasterizer.hpp"
#include "Vec.hpp"
#include <cmath>

namespace genalgo::studio {

inline constexpr int brushMaskWidth = 96;
inline constexpr int brushMaskHeight = 48;
inline constexpr auto brushTipCount = static_cast<std::size_t>(BrushTip::count);
inline constexpr int brushVariants = 4;
inline constexpr auto brushTextureCount = brushTipCount * brushVariants;

constexpr u8 brushTextureIndex(BrushTip tip, u8 variant) { return static_cast<u8>(tip) * brushVariants + variant; }

struct BrushSample {
    f32 alpha, tone;

    f32 pigmentMix() const { return std::abs(tone - .5f) * .48f; }
    Vec3f tint() const { return tone < .5f ? Vec3f(.055f, .074f, .115f) : Vec3f(1.f, .88f, .66f); }
    Vec3f pigment(Vec3f color) const { return color + (tint() - color) * pigmentMix(); }
};

using BrushTexture = std::array<u8, brushMaskWidth * brushMaskHeight * 2>;
std::array<BrushTexture, brushTextureCount> const& brushTextures();

// The first two points are the ends of the stamp. The third sets its half width.
struct BrushGeometry {
    explicit BrushGeometry(std::array<Point<f32>, 3> const& points, BrushTip tip = BrushTip::flat, u8 variant = 0)
        : start(points[0]), end(points[1]), axis(end - start), texture(brushTextureIndex(tip, variant)) {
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
    BrushTexture const& mask() const { return brushTextures()[texture]; }
    BrushSample sample(Point<f32> pixel) const;
    BrushSample sample(Point<f32> pixel, BrushTexture const& stamp) const;
    f32 coverage(Point<f32> pixel) const { return sample(pixel).alpha; }

    Point<f32> start, end, axis;
    Point<f32> normal{0.f, 0.f};
    f32 radius = 0;
    f32 inverseLengthSquared = 0;
    u8 texture;
};

inline BrushSample BrushGeometry::sample(Point<f32> pixel, BrushTexture const& stamp) const {
    if (!valid())
        return {0.f, .5f};
    auto d = pixel - start;
    auto u = (d.x * axis.x + d.y * axis.y) * inverseLengthSquared;
    auto v = (d.x * normal.x + d.y * normal.y) / (2.f * radius) + .5f;
    if (u <= 0.f || u >= 1.f || v <= 0.f || v >= 1.f)
        return {0.f, .5f};
    auto x = std::clamp(u * brushMaskWidth - .5f, 0.f, f32(brushMaskWidth - 1));
    auto y = std::clamp(v * brushMaskHeight - .5f, 0.f, f32(brushMaskHeight - 1));
    auto ix = i32(x), iy = i32(y);
    auto right = std::min(ix + 1, brushMaskWidth - 1);
    auto below = std::min(iy + 1, brushMaskHeight - 1);
    auto fx = x - ix, fy = y - iy;
    auto interpolate = [&](i32 channel) {
        auto texel = [&](i32 col, i32 row) { return f32(stamp[2 * (row * brushMaskWidth + col) + channel]); };
        auto leftTop = texel(ix, iy), leftBottom = texel(ix, below);
        auto top = leftTop + (texel(right, iy) - leftTop) * fx;
        auto bottom = leftBottom + (texel(right, below) - leftBottom) * fx;
        return (top + (bottom - top) * fy) * (1.f / 255.f);
    };
    auto alpha = interpolate(0);
    return {alpha, alpha > 0.f ? interpolate(1) : .5f};
}

inline f32 maxBrushAspect(BrushTip tip) {
    switch (tip) {
    case BrushTip::dab: return 2.65f;
    case BrushTip::liner: return 4.5f;
    default: return 3.6f;
    }
}

inline void limitBrushAspect(Pose& pose) {
    BrushGeometry shape(pose.vertices, pose.tip, pose.variant);
    auto span = std::hypot(shape.axis.x, shape.axis.y);
    auto allowed = 2.f * shape.radius * maxBrushAspect(pose.tip);
    if (span <= allowed)
        return;
    auto middle = (shape.start + shape.end) / 2.f;
    auto half = shape.axis * (allowed / (2.f * span));
    pose.vertices[0] = middle - half;
    pose.vertices[1] = middle + half;
}

} // namespace genalgo::studio
