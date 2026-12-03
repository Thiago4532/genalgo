#include "Brush.hpp"

#include <algorithm>
#include <numbers>

namespace genalgo::studio {
namespace {

f32 smooth(f32 x) {
    x = std::clamp(x, 0.f, 1.f);
    return x * x * (3.f - 2.f * x);
}

} // namespace

std::array<BrushMask, brushTipCount> const& brushMasks() {
    static const auto masks = [] {
        std::array<BrushMask, brushTipCount> result{};
        constexpr auto turn = 2.f * std::numbers::pi_v<f32>;
        for (int y = 0; y < brushMaskHeight; ++y) {
            auto v = (y + .5f) / brushMaskHeight;
            auto t = 2.f * v - 1.f;
            auto fibre = .5f + .5f * std::sin(turn * (v * 10.4f + .15f * std::sin(v * 32.f)));
            for (int x = 0; x < brushMaskWidth; ++x) {
                auto u = (x + .5f) / brushMaskWidth;
                auto d = 2.f * u - 1.f;
                auto put = [&](BrushTip tip, f32 alpha) {
                    result[static_cast<std::size_t>(tip)][y * brushMaskWidth + x] =
                        u8(std::lround(255 * std::clamp(alpha, 0.f, 1.f)));
                };
                auto flat = smooth((.87f + .041f * std::sin(u * 16.f) - std::abs(t + .045f * d)) / .16f);
                flat *= smooth((u - .03f - .044f * t * t) / .105f) *
                        smooth((.97f - u - .12f * t * t - .023f * fibre) / .17f);
                put(BrushTip::flat, flat * (.9f + .09f * fibre));

                auto oval = (d * d) * (.99f + .09f * t) + (t - .09f * d) * (t - .09f * d);
                put(BrushTip::round, smooth((.91f - oval + .024f * std::sin(u * 37.f + v * 26.f)) / .29f) *
                                     (.91f + .07f * fibre));

                auto arc = .37f * (1.f - d * d) - .12f * d;
                auto waist = .12f + .60f * std::sin(std::numbers::pi_v<f32> * u) * (1.f - .72f * u);
                auto liner = smooth((waist - std::abs(t - arc)) / .16f);
                put(BrushTip::liner, liner * smooth(u / .105f) * smooth((1.f - u) / .14f) * (.9f + .1f * fibre));

                auto grain = std::sin(u * 57.f + v * 13.f + std::sin(v * 41.f)) *
                             std::cos(v * 126.f + std::sin(u * 24.f));
                auto ragged = .8f - d * d - t * t + .14f * std::cos(u * 26.f + v * 24.f);
                auto dry = smooth(ragged / .20f) * (.52f + .45f * smooth((grain + .15f) / .5f));
                put(BrushTip::dry, dry);
            }
        }
        return result;
    }();
    return masks;
}

PixelBounds BrushGeometry::bounds(PixelBounds clip) const {
    if (!valid())
        return {0, 0, -1, -1};
    auto edge = normal * radius;
    auto dx = std::abs(edge.x);
    auto dy = std::abs(edge.y);
    return {std::max(clip.left, i32(std::floor(std::min(start.x, end.x) - dx))),
            std::max(clip.top, i32(std::floor(std::min(start.y, end.y) - dy))),
            std::min(clip.right, i32(std::ceil(std::max(start.x, end.x) + dx))),
            std::min(clip.bottom, i32(std::ceil(std::max(start.y, end.y) + dy)))};
}

f32 BrushGeometry::coverage(Point<f32> pixel) const {
    auto d = pixel - start;
    auto u = (d.x * axis.x + d.y * axis.y) * inverseLengthSquared;
    auto v = (d.x * normal.x + d.y * normal.y) / (2.f * radius) + .5f;
    if (u <= 0.f || u >= 1.f || v <= 0.f || v >= 1.f)
        return 0.f;
    auto x = std::clamp(u * brushMaskWidth - .5f, 0.f, f32(brushMaskWidth - 1));
    auto y = std::clamp(v * brushMaskHeight - .5f, 0.f, f32(brushMaskHeight - 1));
    auto ix = i32(x);
    auto iy = i32(y);
    auto right = std::min(ix + 1, brushMaskWidth - 1);
    auto below = std::min(iy + 1, brushMaskHeight - 1);
    auto const& mask = brushMasks()[static_cast<std::size_t>(tip)];
    auto topValue = std::lerp(f32(mask[iy * brushMaskWidth + ix]), f32(mask[iy * brushMaskWidth + right]), x - ix);
    auto bottomValue = std::lerp(f32(mask[below * brushMaskWidth + ix]), f32(mask[below * brushMaskWidth + right]), x - ix);
    return std::lerp(topValue, bottomValue, y - iy) / 255.f;
}

} // namespace genalgo::studio
