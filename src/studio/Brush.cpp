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

BrushMask const& brushMask() {
    static const auto mask = [] {
        BrushMask result{};
        constexpr auto turn = 2.f * std::numbers::pi_v<f32>;
        for (int y = 0; y < brushMaskHeight; ++y) {
            auto v = (y + .5f) / brushMaskHeight;
            auto fibre = .5f + .5f * std::sin(turn * (v * 10.4f + .15f * std::sin(v * 32.f)));
            auto fine = .5f + .5f * std::sin(turn * (v * 22.7f + .12f * std::cos(v * 53.f)));
            for (int x = 0; x < brushMaskWidth; ++x) {
                auto u = (x + .5f) / brushMaskWidth;
                auto edge = .83f + .06f * std::sin(u * 11.f) + .04f * std::cos(u * 26.f);
                auto across = (2.f * v - 1.f) + .055f * std::sin(u * 4.f);
                auto side = smooth((edge - std::abs(across)) / .16f);
                auto round = across * across;
                auto start = smooth((u - .034f - .062f * round - .026f * fine) / .094f);
                auto end = smooth((.974f - u - .118f * round - .065f * fibre) / .19f);
                auto paint = .71f + .19f * fibre + .09f * fine * (.6f + .4f * std::cos(u * 18.f));
                result[y * brushMaskWidth + x] = u8(std::lround(255 * side * start * end * paint));
            }
        }
        return result;
    }();
    return mask;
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
    auto const& mask = brushMask();
    auto topValue = std::lerp(f32(mask[iy * brushMaskWidth + ix]), f32(mask[iy * brushMaskWidth + right]), x - ix);
    auto bottomValue = std::lerp(f32(mask[below * brushMaskWidth + ix]), f32(mask[below * brushMaskWidth + right]), x - ix);
    return std::lerp(topValue, bottomValue, y - iy) / 255.f;
}

} // namespace genalgo::studio
