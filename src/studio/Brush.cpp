#include "Brush.hpp"

#include <algorithm>
#include <numbers>

namespace genalgo::studio {
namespace {

f32 smooth(f32 x) {
    x = std::clamp(x, 0.f, 1.f);
    return x * x * (3.f - 2.f * x);
}

f32 grain(i32 x, i32 y, u32 seed) {
    u32 n = static_cast<u32>(x) * 0x9e3779b1u ^ static_cast<u32>(y) * 0x85ebca77u ^ seed;
    n ^= n >> 16;
    n *= 0x7feb352du;
    n ^= n >> 15;
    n *= 0x846ca68bu;
    n ^= n >> 16;
    return f32(n & 65535u) / 65535.f;
}

f32 noise(f32 x, f32 y, u32 seed) {
    auto ix = i32(std::floor(x)), iy = i32(std::floor(y));
    auto u = smooth(x - ix), v = smooth(y - iy);
    return std::lerp(std::lerp(grain(ix, iy, seed), grain(ix + 1, iy, seed), u),
                     std::lerp(grain(ix, iy + 1, seed), grain(ix + 1, iy + 1, seed), u), v);
}

} // namespace

std::array<BrushTexture, brushTextureCount> const& brushTextures() {
    static const auto textures = [] {
        std::array<BrushTexture, brushTextureCount> result{};
        constexpr auto pi = std::numbers::pi_v<f32>;
        for (std::size_t index = 0; index < result.size(); ++index) {
            auto tip = static_cast<BrushTip>(index / brushVariants);
            auto seed = u32(index + 1) * 37199u;
            auto phase = grain(2, 3, seed) * 5.f;
            auto turn = (grain(10, 2, seed) < .5f ? -1.f : 1.f);
            auto bend = turn * std::lerp(.06f, .29f, grain(8, 1, seed));
            auto pressurePoint = std::lerp(.23f, .43f, grain(2, 8, seed));
            for (i32 x = 0; x < brushMaskWidth; ++x) {
                auto u = (x + .5f) / brushMaskWidth;
                auto lift = smooth((1.f - u) / .27f);
                auto pressure = smooth(u / pressurePoint) * (.69f + .31f * lift);
                auto center = bend * std::sin(pi * u) + .047f * std::sin(9.f * u + phase);
                for (i32 y = 0; y < brushMaskHeight; ++y) {
                    auto v = (y + .5f) / brushMaskHeight;
                    auto t = (2.f * v - 1.f) - center;
                    auto strands = noise(2.3f * u, 75.f * (v - center * .5f), seed ^ 27u);
                    auto tooth = noise(u * 27.f, v * 24.f, seed ^ 77u);
                    auto deposit = noise(u * 8.f, v * 7.f, seed ^ 147u);
                    auto unevenEdge = .13f * (tooth - .5f) + .075f * (strands - .5f);
                    f32 width = .43f + .43f * pressure, alpha;
                    switch (tip) {
                    case BrushTip::flat: {
                        auto touch = .025f + .055f * strands + .053f * t;
                        auto drag = .965f - .14f * strands - .1f * t;
                        auto edge = smooth((width - std::abs(t) + unevenEdge) / .19f);
                        alpha = edge * smooth((u - touch) / .115f) * smooth((drag - u) / .15f);
                        alpha *= .82f + .17f * deposit + .07f * strands;
                        break;
                    }
                    case BrushTip::dab: {
                        width = .29f + .57f * smooth(u / .25f) * smooth((1.07f - u) / .69f);
                        auto broken = .064f * tooth + .1f * (t + .38f) * (t + .38f);
                        auto end = .98f - .29f * smooth((t + .14f) / 1.1f) - .12f * strands;
                        alpha = smooth((width - std::abs(t + .16f * u) + unevenEdge) / .17f) *
                                smooth((u - broken) / .10f) * smooth((end - u) / .17f);
                        alpha *= .82f + .18f * deposit;
                        break;
                    }
                    case BrushTip::liner: {
                        width = .31f + .40f * smooth(u / .24f) * smooth((1.06f - u) / .7f);
                        alpha = smooth((width - std::abs(t) + .55f * unevenEdge) / .15f) *
                                smooth((u - .025f) / .18f) * smooth((.97f - u - strands * .04f) / .22f);
                        alpha *= .87f + .13f * deposit;
                        break;
                    }
                    default: {
                        width = .38f + .52f * pressure;
                        auto edge = smooth((width - std::abs(t + .09f * u) + 1.5f * unevenEdge) / .16f);
                        auto drag = .98f - .24f * strands;
                        auto split = .64f + .34f * smooth((tooth + .6f * strands - .36f) / .53f);
                        alpha = edge * smooth((u - .12f * tooth) / .15f) * smooth((drag - u) / .14f) * split;
                        break;
                    }
                    }
                    auto cloth = grain(x, y, seed ^ 123u);
                    alpha *= smooth(v / .047f) * smooth((1.f - v) / .047f);
                    auto tone = .5f + .56f * (deposit - .5f) + .33f * (tooth - .5f) +
                                .2f * (strands - .5f) + .15f * (cloth - .5f);
                    auto encode = [](f32 value) { return u8(std::lround(std::clamp(value, 0.f, 1.f) * 255.f)); };
                    auto at = 2 * (y * brushMaskWidth + x);
                    result[index][at] = encode(alpha);
                    result[index][at + 1] = encode(tone);
                }
            }
        }
        return result;
    }();
    return textures;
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

BrushSample BrushGeometry::sample(Point<f32> pixel) const {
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
    auto const& stamp = brushTextures()[texture];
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

} // namespace genalgo::studio
