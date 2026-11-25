#include "ColorRefit.hpp"

#include "Image.hpp"
#include "Individual.hpp"
#include "TriangleRasterizer.hpp"
#include <algorithm>
#include <array>
#include <cmath>

GA_NAMESPACE_BEGIN

namespace {
using Channels = std::array<f64, 3>;
constexpr i32 tileSide = 16;

struct Layer {
    TriangleCoverage coverage;
    f64 alpha;
};

struct Contribution {
    i32 layer;
    f64 weight;
};
} // namespace

bool refitLayerColors(Individual& drawing, Image const& image) {
    auto count = drawing.size();
    if (count == 0)
        return false;

    i32 width = image.getWidth();
    i32 height = image.getHeight();
    std::vector<Layer> layers;
    std::vector<Channels> colors;
    layers.reserve(count);
    colors.reserve(count);
    for (auto const& triangle : drawing) {
        auto c = triangle.color;
        layers.push_back({TriangleCoverage(triangle), c.a / 255.0});
        colors.push_back({f64(c.r), f64(c.g), f64(c.b)});
    }

    // For fixed geometry and alpha, every pixel is a linear combination of RGB
    // values. Assemble the weighted least-squares normal equations.
    std::vector<f64> gram(std::size_t(count) * count);
    std::vector<Channels> rhs(count);
    std::vector<i32> nearby;
    std::vector<Contribution> visible;
    nearby.reserve(count);
    visible.reserve(count);
    i32 stride = std::max(1, static_cast<i32>(std::ceil(std::sqrt(f64(width) * height / 180'000))));
    for (i32 top = 0; top < height; top += tileSide) {
        for (i32 left = 0; left < width; left += tileSide) {
            PixelBounds tile{left, top, std::min(left + tileSide, width) - 1,
                             std::min(top + tileSide, height) - 1};
            nearby.clear();
            for (i32 i = count - 1; i >= 0; --i) {
                if (layers[i].alpha > 0 && !layers[i].coverage.bounds.intersect(tile).empty())
                    nearby.push_back(i);
            }
            if (nearby.empty())
                continue;
            for (i32 y = top + (stride - top % stride) % stride; y <= tile.bottom; y += stride) {
                for (i32 x = left + (stride - left % stride) % stride; x <= tile.right; x += stride) {
                    f64 transmission = 1;
                    visible.clear();
                    for (auto i : nearby) {
                        auto const& layer = layers[i];
                        if (!layer.coverage.contains(x, y))
                            continue;
                        visible.push_back({i, transmission * layer.alpha});
                        transmission *= 1 - layer.alpha;
                        if (transmission == 0)
                            break;
                    }
                    if (visible.empty())
                        continue;

                    i32 p = y * width + x;
                    auto target = image.getData() + 4 * p;
                    f64 weight = 1 + image.getWeights()[p];
                    f64 targetAlpha = target[3] / 255.0;
                    for (auto a : visible) {
                        f64 scale = weight * a.weight;
                        auto row = gram.data() + std::size_t(a.layer) * count;
                        for (auto b : visible)
                            row[b.layer] += scale * b.weight;
                        for (i32 c = 0; c < 3; ++c)
                            rhs[a.layer][c] += scale * targetAlpha * target[c];
                    }
                }
            }
        }
    }

    for (i32 sweep = 0; sweep < 8; ++sweep) {
        bool changed = false;
        for (i32 i = 0; i < count; ++i) {
            auto const* row = gram.data() + std::size_t(i) * count;
            if (row[i] == 0)
                continue;
            Channels residual = rhs[i];
            for (i32 j = 0; j < count; ++j)
                for (i32 c = 0; c < 3; ++c)
                    residual[c] -= row[j] * colors[j][c];
            for (i32 c = 0; c < 3; ++c) {
                auto& current = colors[i][c];
                f64 next = std::round(std::clamp(current + residual[c] / row[i], 0.0, 255.0));
                changed |= next != current;
                current = next;
            }
        }
        if (!changed)
            break;
    }

    bool changed = false;
    for (i32 i = 0; i < count; ++i) {
        auto& c = drawing[i].color;
        auto [r, g, b] = colors[i];
        changed |= c.r != r || c.g != g || c.b != b;
        c.r = static_cast<u8>(r);
        c.g = static_cast<u8>(g);
        c.b = static_cast<u8>(b);
    }
    return changed;
}

GA_NAMESPACE_END
