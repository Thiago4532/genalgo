#include "LayerFit.hpp"

#include "Image.hpp"
#include "Individual.hpp"
#include <cmath>
#include <memory>

GA_NAMESPACE_BEGIN

namespace {

template <typename Visit>
void visitSampledPixels(TriangleCoverage const& coverage, PixelBounds region, i32 stride, Visit visit) {
    auto bounds = coverage.bounds.intersect(region);
    if (bounds.empty())
        return;

    i32 firstRow = (bounds.top - region.top + stride - 1) / stride;
    for (i32 row = firstRow, y = region.top + row * stride; y <= bounds.bottom; ++row, y += stride) {
        i32 left = bounds.left;
        i32 right = bounds.right;
        if (coverage.clipRow(y, left, right)) {
            i32 first = (left - region.left + stride - 1) / stride;
            i32 last = (right - region.left) / stride;
            if (first <= last)
                visit(row, first, last);
        }
    }
}

} // namespace

LayerFit::LayerFit(Image const& image, std::span<Vec3f const> target, std::span<Vec3f const> canvas,
                   Individual const& drawing, i32 index, PixelBounds region, u8 minimumOpacity)
    : region(region), stride(layerFitSampleStride(region)),
      columns((region.right - region.left) / stride + 1), rows((region.bottom - region.top) / stride + 1),
      minimumOpacity(minimumOpacity),
      prefixes(std::make_unique_for_overwrite<LayerMoments[]>(std::size_t(rows) * (columns + 1))) {
    bool append = index == drawing.size();
    std::vector<Vec3f> background;
    std::vector<f32> transmission;
    if (!append) {
        background.resize(std::size_t(columns) * rows, Vec3f(0, 0, 0));
        transmission.resize(background.size(), 1);

        for (i32 i = 0; i < drawing.size(); ++i) {
            auto const& layer = drawing[i];
            if (i == index || layer.color.a == 0)
                continue;
            f32 alpha = layer.color.a / 255.0f;
            f32 keep = 1 - alpha;
            if (i < index) {
                Vec3f color(layer.color.r * alpha, layer.color.g * alpha, layer.color.b * alpha);
                visitSampledPixels(TriangleCoverage(layer), region, stride, [&](i32 row, i32 first, i32 last) {
                    auto pixels = background.data() + row * columns;
                    for (i32 x = first; x <= last; ++x) {
                        auto& p = pixels[x];
                        p = Vec3f(p.x * keep + color.x, p.y * keep + color.y, p.z * keep + color.z);
                    }
                });
            } else {
                visitSampledPixels(TriangleCoverage(layer), region, stride, [&](i32 row, i32 first, i32 last) {
                    auto visibility = transmission.data() + row * columns;
                    for (i32 x = first; x <= last; ++x)
                        visibility[x] *= keep;
                });
            }
        }
    }

    // With lower-layer color L and upper-layer transmission T, adding a pixel
    // of the candidate changes the canvas by T * (premultiplied RGB - alpha * L).
    // Row prefixes store the weighted terms of the resulting squared error.
    auto const& original = append ? Triangle{} : drawing[index];
    auto coverage = TriangleCoverage(original);
    f64 opacity = original.color.a / 255.0;
    std::array<f64, 3> originalRGB{f64(original.color.r), f64(original.color.g), f64(original.color.b)};
    i32 width = image.getWidth();

    for (i32 row = 0; row < rows; ++row) {
        i32 y = region.top + row * stride;
        i32 start = region.left;
        i32 end = region.right;
        bool hasOriginal = !coverage.bounds.empty() && y >= coverage.bounds.top && y <= coverage.bounds.bottom
            && coverage.clipRow(y, start, end);
        auto rowPrefix = prefixes.get() + std::size_t(row) * (columns + 1);
        LayerMoments accum{};
        rowPrefix[0] = accum;
        for (i32 col = 0; col < columns; ++col) {
            i32 x = region.left + col * stride;
            i32 p = y * width + x;
            i32 local = row * columns + col;
            f64 t = append ? 1 : transmission[local];
            if (t > 0) {
                auto lower = append ? canvas[p] : background[local];
                std::array<f64, 3> under{lower.x, lower.y, lower.z};
                std::array<f64, 3> residual{target[p].x - canvas[p].x, target[p].y - canvas[p].y,
                                            target[p].z - canvas[p].z};
                f64 opacityHere = hasOriginal && x >= start && x <= end ? opacity : 0;
                f64 wt = (1 + image.getWeights()[p]) * t;
                f64 wt2 = wt * t;
                accum.squareTransmission += wt2;
                for (i32 c = 0; c < 3; ++c) {
                    residual[c] += (originalRGB[c] - under[c]) * opacityHere * t;
                    accum.lower[c] += wt2 * under[c];
                    accum.residual[c] += wt * residual[c];
                    accum.squareLower += wt2 * under[c] * under[c];
                    accum.mixed += wt * under[c] * residual[c];
                }
            }
            rowPrefix[col + 1] = accum;
        }
    }
}

LayerMoments LayerFit::sum(Triangle const& triangle) const {
    LayerMoments result{};
    visitSampledPixels(TriangleCoverage(triangle), region, stride, [&](i32 row, i32 first, i32 last) {
        auto prefix = prefixes.get() + std::size_t(row) * (columns + 1);
        auto const& a = prefix[first];
        auto const& b = prefix[last + 1];
        result.squareTransmission += b.squareTransmission - a.squareTransmission;
        result.squareLower += b.squareLower - a.squareLower;
        result.mixed += b.mixed - a.mixed;
        for (i32 c = 0; c < 3; ++c) {
            result.lower[c] += b.lower[c] - a.lower[c];
            result.residual[c] += b.residual[c] - a.residual[c];
        }
    });
    return result;
}

LayerFit::Result LayerFit::fit(Triangle const& triangle) const {
    return sum(triangle).fit(minimumOpacity);
}

f64 LayerFit::errorDelta(Triangle const& triangle) const {
    return sum(triangle).errorDelta(triangle.color);
}

template <bool TrackVisibility = false, typename Residual>
static std::vector<f64> removalDeltas(Image const& image, Individual const& drawing, Residual residualAt,
                                     std::span<LayerVisibility> visibility = {}) {
    constexpr i32 tileSide = 8;
    constexpr i32 tilePixels = tileSide * tileSide;
    i32 width = image.getWidth();
    i32 height = image.getHeight();
    i32 stride = layerFitSampleStride({0, 0, width - 1, height - 1}, 25'000);
    // Move the sample grid between deletions so thin layers can still be ranked.
    i32 offsetX = std::min(width - 1, drawing.size() % stride);
    i32 offsetY = std::min(height - 1, (drawing.size() / stride) % stride);

    struct Layer {
        TriangleCoverage coverage;
        Vec3f premultiplied;
        f32 alpha;
    };
    struct Span { i32 row, first, last; };
    struct TileLayer {
        i32 index;
        i32 spanCount = 0;
        std::array<Span, tileSide> spans;
    };
    std::vector<Layer> layers;
    layers.reserve(drawing.size());
    for (auto const& triangle : drawing) {
        auto c = triangle.color;
        f32 a = c.a / 255.0f;
        layers.push_back({TriangleCoverage(triangle), Vec3f(c.r * a, c.g * a, c.b * a), a});
    }
    std::vector<f64> deltas(drawing.size());
    std::vector<TileLayer> stack;
    stack.reserve(drawing.size());
    auto under = std::make_unique_for_overwrite<Vec3f[]>(std::size_t(drawing.size()) * tilePixels);

    for (i32 y = offsetY; y < height; y += tileSide * stride) {
        for (i32 x = offsetX; x < width; x += tileSide * stride) {
            PixelBounds tile{x, y, std::min(width - 1, x + (tileSide - 1) * stride),
                             std::min(height - 1, y + (tileSide - 1) * stride)};
            stack.clear();
            std::array<Vec3f, tilePixels> prefix{};
            for (i32 index = 0; index < drawing.size(); ++index) {
                auto const& layer = layers[index];
                if (layer.alpha == 0 || layer.coverage.bounds.intersect(tile).empty())
                    continue;
                TileLayer hit{index, 0, {}};
                auto below = under.get() + stack.size() * tilePixels;
                visitSampledPixels(layer.coverage, tile, stride, [&](i32 row, i32 first, i32 last) {
                    hit.spans[hit.spanCount++] = {row, first, last};
                    for (i32 col = first; col <= last; ++col) {
                        i32 p = row * tileSide + col;
                        auto old = prefix[p];
                        below[p] = old;
                        f32 keep = 1 - layer.alpha;
                        prefix[p] = {old.x * keep + layer.premultiplied.x,
                                     old.y * keep + layer.premultiplied.y,
                                     old.z * keep + layer.premultiplied.z};
                    }
                });
                if (hit.spanCount)
                    stack.push_back(hit);
            }
            if (stack.empty())
                continue;

            // Read each layer's color underneath from the forward pass. Later
            // layers only affect a deletion by their combined transmission.
            std::array<f32, tilePixels> transmission;
            transmission.fill(1);
            for (i32 i = static_cast<i32>(stack.size()) - 1; i >= 0; --i) {
                auto const& hit = stack[i];
                auto const& layer = layers[hit.index];
                auto below = under.get() + std::size_t(i) * tilePixels;
                f64 error = 0;
                LayerVisibility seen;
                for (i32 s = 0; s < hit.spanCount; ++s) {
                    auto [row, first, last] = hit.spans[s];
                    i32 imageRow = (y + row * stride) * width;
                    for (i32 col = first; col <= last; ++col) {
                        i32 p = row * tileSide + col;
                        f32 visible = transmission[p];
                        if constexpr (TrackVisibility) {
                            seen.transmission += visible;
                            ++seen.samples;
                        }
                        if (visible == 0)
                            continue;
                        i32 src = imageRow + x + col * stride;
                        auto old = below[p];
                        auto residual = residualAt(src, prefix[p]);
                        f64 dx = visible * (layer.alpha * old.x - layer.premultiplied.x);
                        f64 dy = visible * (layer.alpha * old.y - layer.premultiplied.y);
                        f64 dz = visible * (layer.alpha * old.z - layer.premultiplied.z);
                        error += (1 + image.getWeights()[src]) * (dx * (dx + 2 * residual.x) +
                                  dy * (dy + 2 * residual.y) + dz * (dz + 2 * residual.z));
                        transmission[p] = visible * (1 - layer.alpha);
                    }
                }
                deltas[hit.index] += error;
                if constexpr (TrackVisibility) {
                    visibility[hit.index].transmission += seen.transmission;
                    visibility[hit.index].samples += seen.samples;
                }
            }
        }
    }
    return deltas;
}

std::vector<f64> layerRemovalDeltas(Image const& image, std::span<Vec3f const> target,
                                   std::span<Vec3f const> canvas, Individual const& drawing) {
    return removalDeltas(image, drawing, [&](i32 pixel, Vec3f) { return canvas[pixel] - target[pixel]; });
}

std::vector<f64> layerRemovalDeltas(Image const& image, std::span<Vec3f const> target,
                                   std::span<Vec3f const> canvas, Individual const& drawing,
                                   std::span<LayerVisibility> visibility) {
    return removalDeltas<true>(image, drawing, [&](i32 pixel, Vec3f) { return canvas[pixel] - target[pixel]; },
                               visibility);
}

std::vector<f64> layerRemovalDeltas(Image const& image, Individual const& drawing) {
    return removalDeltas(image, drawing, [&](i32 pixel, Vec3f current) {
        auto target = image.getData() + 4 * pixel;
        auto alpha = target[3] / 255.f;
        return current - Vec3f(target[0] * alpha, target[1] * alpha, target[2] * alpha);
    });
}

GA_NAMESPACE_END
