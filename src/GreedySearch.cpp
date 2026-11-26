#include "GreedySearch.hpp"

#include "ColorRefit.hpp"
#include "FitnessEngine.hpp"
#include "Image.hpp"
#include "LayerFit.hpp"
#include "PoorProfiler.hpp"
#include "SoftTriangle.hpp"
#include "defer.hpp"
#include "globalRNG.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>
#include <numeric>
#include <optional>
#include <omp.h>
#include <span>

GA_NAMESPACE_BEGIN

namespace {

constexpr i32 tileSide = 16;
constexpr PixelBounds emptyBounds{0, 0, -1, -1};

template <typename T>
class PixelPatch {
public:
    PixelPatch(PixelBounds area, T value)
        : bounds(area), width(area.empty() ? 0 : area.right - area.left + 1),
          pixels(width ? width * (area.bottom - area.top + 1) : 0, value) {}

    T& at(i32 x, i32 y) { return pixels[(y - bounds.top) * width + x - bounds.left]; }

    bool contains(i32 x, i32 y) const {
        return x >= bounds.left && x <= bounds.right && y >= bounds.top && y <= bounds.bottom;
    }

    template <typename F>
    void visit(TriangleCoverage const& coverage, F process) {
        auto region = coverage.bounds.intersect(bounds);
        if (region.empty())
            return;
        for (i32 y = region.top; y <= region.bottom; ++y)
            for (i32 x = region.left; x <= region.right; ++x)
                if (coverage.contains(x, y))
                    process(at(x, y));
    }

private:
    PixelBounds bounds;
    i32 width;
    std::vector<T> pixels;
};

Vec3f blend(Vec3f pixel, Color color) {
    f32 alpha = color.a / 255.0f;
    f32 keep = 1 - alpha;
    return {pixel.x * keep + color.r * alpha, pixel.y * keep + color.g * alpha,
            pixel.z * keep + color.b * alpha};
}

PixelPatch<f32> layerVisibility(Individual const& drawing, i32 index, PixelBounds dirty) {
    PixelPatch<f32> visibility(dirty, drawing[index].color.a / 255.0f);
    for (i32 later = index + 1; later < drawing.size(); ++later) {
        auto const& layer = drawing[later];
        if (layer.color.a == 0)
            continue;
        f32 keep = 1 - layer.color.a / 255.0f;
        visibility.visit(TriangleCoverage(layer), [keep](f32& value) { value *= keep; });
    }
    return visibility;
}

struct ColorFit {
    struct Channel {
        f64 canvas = 0;
        f64 target = 0;
        f64 canvasSquared = 0;
        f64 mixed = 0;

        void add(f64 old, f64 expected, f64 weight) {
            canvas += weight * old;
            target += weight * expected;
            canvasSquared += weight * old * old;
            mixed += weight * old * expected;
        }
    };

    f64 totalWeight = 0;
    std::array<Channel, 3> channels;

    void add(Vec3f old, Vec3f expected, f64 weight) {
        totalWeight += weight;
        channels[0].add(old.x, expected.x, weight);
        channels[1].add(old.y, expected.y, weight);
        channels[2].add(old.z, expected.z, weight);
    }

    Color best(u8 minimumOpacity) const {
        Color result{};
        if (totalWeight == 0)
            return result;

        // At fixed alpha, the weighted least-squares source color is the mean
        // target minus the portion contributed by the canvas, divided by alpha.
        f64 bestError = std::numeric_limits<f64>::infinity();
        u8 previous = 0;
        for (u8 preset : {255, 192, 128, 64}) {
            auto opacity = std::max(preset, minimumOpacity);
            if (opacity == previous)
                continue;
            previous = opacity;
            f64 alpha = opacity / 255.0;
            f64 remaining = 1 - alpha;
            f64 error = 0;
            std::array<u8, 3> rgb;
            for (std::size_t i = 0; i < rgb.size(); ++i) {
                auto const& c = channels[i];
                auto mean = (c.target - remaining * c.canvas) / (alpha * totalWeight);
                rgb[i] = std::lround(std::clamp(mean, 0.0, 255.0));
                auto contribution = rgb[i] * alpha;
                // The squared-target term is the same for all these opacities.
                error += remaining * remaining * c.canvasSquared - 2 * remaining * c.mixed +
                         contribution * (contribution * totalWeight + 2 * (remaining * c.canvas - c.target));
            }
            if (error < bestError) {
                bestError = error;
                result = {rgb[0], rgb[1], rgb[2], opacity};
            }
        }
        return result;
    }
};

bool better(Individual const& lhs, Individual const& rhs) {
    if (lhs.getWeightedFitness() == rhs.getWeightedFitness())
        return lhs.size() < rhs.size();
    return lhs.getWeightedFitness() < rhs.getWeightedFitness();
}

f64 fractionInside(Triangle const& triangle, PixelBounds frame) {
    auto bounds = TriangleCoverage(triangle).bounds;
    if (bounds.intersect(frame).empty())
        return 0;
    if (bounds.left >= frame.left && bounds.right <= frame.right &&
        bounds.top >= frame.top && bounds.bottom <= frame.bottom)
        return 1;

    using Vertex = Point<f64>;
    std::array<Vertex, 8> polygon{Vertex(triangle.a.x, triangle.a.y), Vertex(triangle.b.x, triangle.b.y),
                                  Vertex(triangle.c.x, triangle.c.y)};
    std::size_t count = 3;
    auto clip = [&](f64 Vertex::*axis, f64 boundary, f64 direction) {
        if (count == 0)
            return;
        std::array<Vertex, 8> next;
        std::size_t size = 0;
        auto from = polygon[count - 1];
        for (std::size_t i = 0; i < count; ++i) {
            auto to = polygon[i];
            auto a = (from.*axis - boundary) * direction;
            auto b = (to.*axis - boundary) * direction;
            if ((a < 0 && b > 0) || (a > 0 && b < 0))
                next[size++] = from + (to - from) * (a / (a - b));
            if (b >= 0)
                next[size++] = to;
            from = to;
        }
        std::copy_n(next.begin(), size, polygon.begin());
        count = size;
    };
    clip(&Vertex::x, frame.left - .5, 1);
    clip(&Vertex::x, frame.right + .5, -1);
    clip(&Vertex::y, frame.top - .5, 1);
    clip(&Vertex::y, frame.bottom + .5, -1);

    f64 twiceArea = 0;
    for (std::size_t i = 2; i < count; ++i) {
        auto a = polygon[i - 1] - polygon[0];
        auto b = polygon[i] - polygon[0];
        twiceArea += a.x * b.y - a.y * b.x;
    }
    return std::clamp(std::abs(twiceArea) / f64(triangle.area()), 0.0, 1.0);
}

struct RemovedLayers {
    Individual drawing;
    PixelChanges dirty;
};

struct FittedLayer {
    Triangle triangle{};
    f64 error = 0;
};

PixelBounds layerNeighborhood(Triangle const& triangle, PixelBounds frame, i32 padding) {
    auto bounds = TriangleCoverage(triangle).bounds;
    return PixelBounds{bounds.left - padding, bounds.top - padding, bounds.right + padding,
                       bounds.bottom + padding}.intersect(frame);
}

FittedLayer fitLayerGeometry(LayerFit const& fit, FittedLayer best, PixelBounds region, i32 jump) {
    for (i32 step = jump; step > 0; step /= 2) {
        for (i32 pass = 0; pass < 2; ++pass) {
            auto start = best;
            auto tryMove = [&](u32 verticesToMove, Point<i32> direction) {
                auto shape = start.triangle;
                std::array vertices{&shape.a, &shape.b, &shape.c};
                bool moved = false;
                for (i32 i = 0; i < 3; ++i) {
                    if (verticesToMove & (1u << i)) {
                        auto& p = *vertices[i];
                        i32 x = std::clamp(p.x + direction.x, region.left, region.right);
                        i32 y = std::clamp(p.y + direction.y, region.top, region.bottom);
                        moved |= x != p.x || y != p.y;
                        p = {x, y};
                    }
                }
                if (!moved)
                    return;
                auto result = fit.fit(shape);
                if (result.errorDelta < best.error) {
                    shape.color = result.color;
                    best = {shape, result.errorDelta};
                }
            };
            for (auto direction : {Point<i32>(-step, 0), Point<i32>(step, 0),
                                   Point<i32>(0, -step), Point<i32>(0, step)})
                for (u32 vertices : {1u, 2u, 4u, 7u})
                    tryMove(vertices, direction);

            // Moving both endpoints together lets an edge slide without rotating.
            auto vertices = std::array{start.triangle.a, start.triangle.b, start.triangle.c};
            for (i32 i = 0; i < 3; ++i) {
                i32 next = (i + 1) % 3;
                auto edge = vertices[next] - vertices[i];
                i32 longest = std::max(std::abs(edge.x), std::abs(edge.y));
                if (!longest)
                    continue;
                i32 dx = std::lround(f64(step) * edge.y / longest);
                i32 dy = std::lround(-f64(step) * edge.x / longest);
                u32 mask = (1u << i) | (1u << next);
                tryMove(mask, {dx, dy});
                tryMove(mask, {-dx, -dy});
            }
            if (start.error == best.error)
                break;
        }
    }
    return best;
}

RemovedLayers withoutLayers(Individual const& current, std::span<i32 const> removed) {
    RemovedLayers result;
    result.drawing.reserve(current.size() - removed.size());
    for (i32 i = 0; i < current.size(); ++i) {
        auto const& triangle = current[i];
        if (std::find(removed.begin(), removed.end(), i) == removed.end())
            result.drawing.push_back(triangle);
        else
            result.dirty.add(TriangleCoverage(triangle).bounds);
    }
    return result;
}

} // namespace

GreedySearch::GreedySearch(Image const& image, Individual const& initial, u32 batchSize, u32 triangleLimit,
                           bool useGradient, bool allowPruning, bool cacheFitness, u32* nextLayerId, u8 minimumOpacity)
    : image(image), width(image.getWidth()), height(image.getHeight()), tilesWide((width + tileSide - 1) / tileSide),
      frame{0, 0, width - 1, height - 1}, batchSize(batchSize), triangleLimit(triangleLimit),
      useGradient(useGradient), allowPruning(allowPruning), nextLayerId(nextLayerId), minimumOpacity(minimumOpacity),
      target(width * height), canvas(target.size()), tileErrors(tilesWide * ((height + tileSide - 1) / tileSide)),
      residualDirty(frame) {
    proposals.getIndividuals().reserve(batchSize);
    changes.reserve(batchSize);
    if (cacheFitness)
        tileBatch.emplace(width, height);
    for (std::size_t i = 0; i < target.size(); ++i) {
        auto pixel = image.getData() + 4 * i;
        f32 alpha = pixel[3] / 255.0f;
        target[i] = {alpha * pixel[0], alpha * pixel[1], alpha * pixel[2]};
    }
    resetCanvas(initial);
}

void GreedySearch::resetCanvas(Individual const& current) {
    referenceValid = false;
    updateCanvas(current, frame);
    residualDirty = frame;
    proposals.getIndividuals().clear();
    changes.clear();
}

void GreedySearch::updateCanvas(Individual const& current, PixelBounds dirty) {
    dirty = dirty.intersect(frame);
    if (dirty.empty())
        return;
    for (i32 y = dirty.top; y <= dirty.bottom; ++y)
        std::fill(canvas.begin() + y * width + dirty.left,
                  canvas.begin() + y * width + dirty.right + 1, Vec3f(0, 0, 0));
    for (auto const& triangle : current)
        rasterizeTriangle(canvas.data(), triangle, width, dirty);
}

void GreedySearch::computeResiduals() {
    if (residualDirty.empty())
        return;
    i32 firstX = residualDirty.left / tileSide;
    i32 lastX = residualDirty.right / tileSide;
    i32 firstY = residualDirty.top / tileSide;
    i32 lastY = residualDirty.bottom / tileSide;
    for (i32 row = firstY; row <= lastY; ++row) {
        auto offset = tileErrors.begin() + row * tilesWide;
        std::fill(offset + firstX, offset + lastX + 1, 0);
    }
    i32 endY = std::min(height, (lastY + 1) * tileSide);
    i32 endX = std::min(width, (lastX + 1) * tileSide);
    for (i32 y = firstY * tileSide; y < endY; ++y) {
        i32 tileRow = (y / tileSide) * tilesWide;
        for (i32 x = firstX * tileSide; x < endX; ++x) {
            i32 i = y * width + x;
            f32 r = target[i].x - canvas[i].x;
            f32 g = target[i].y - canvas[i].y;
            f32 b = target[i].z - canvas[i].z;
            tileErrors[tileRow + x / tileSide] += (r * r + g * g + b * b) * (1 + image.getWeights()[i]);
        }
    }
    residualDirty = emptyBounds;
}

std::discrete_distribution<i32> GreedySearch::pickResidualTiles() {
    computeResiduals();
    if (std::accumulate(tileErrors.begin(), tileErrors.end(), 0.0) > 0)
        return std::discrete_distribution<i32>(tileErrors.begin(), tileErrors.end());
    return {};
}

Triangle GreedySearch::proposeTriangle(i32 tile, i32 triangleCount, bool elongated) const {
    i32 left = (tile % tilesWide) * tileSide;
    i32 top = (tile / tilesWide) * tileSide;
    i32 x = randomI32(left, std::min(left + tileSide - 1, frame.right));
    i32 y = randomI32(top, std::min(top + tileSide - 1, frame.bottom));

    f64 maximum = 1 / std::sqrt(1.0 + 0.12 * triangleCount);
    f64 radius = maximum * std::exp(randomF64(-2.5, 0));
    f64 angle = randomF64(0, 2 * std::numbers::pi);
    f64 stretch = elongated ? std::exp2(randomF64(0.5, 2)) : 1;
    auto vertex = [&](i32 i) {
        f64 theta = angle + i * (2 * std::numbers::pi / 3) + randomF64(-0.5, 0.5);
        f64 length = radius * randomF64(0.65, 1.35);
        f64 dx = std::cos(theta);
        f64 dy = std::sin(theta);
        if (elongated) {
            f64 major = std::cos(theta - angle) * stretch;
            f64 minor = std::sin(theta - angle) / stretch;
            dx = major * std::cos(angle) - minor * std::sin(angle);
            dy = major * std::sin(angle) + minor * std::cos(angle);
        }
        auto px = std::lround(x + dx * std::max(2.0, width * length));
        auto py = std::lround(y + dy * std::max(2.0, height * length));
        return Point<i32>(std::clamp<long>(px, 0, frame.right), std::clamp<long>(py, 0, frame.bottom));
    };
    return {vertex(0), vertex(1), vertex(2), {}};
}

Triangle GreedySearch::proposeFromResidual(i32 tile, i32 triangleCount) const {
    i32 left = (tile % tilesWide) * tileSide;
    i32 top = (tile / tilesWide) * tileSide;
    i32 x = randomI32(left, std::min(left + tileSide - 1, frame.right));
    i32 y = randomI32(top, std::min(top + tileSide - 1, frame.bottom));
    auto residual = [&](i32 x, i32 y) { return target[y * width + x] - canvas[y * width + x]; };
    auto direction = residual(x, y);
    f64 scale = std::exp(randomF64(-2.4, -0.15)) / std::sqrt(1.0 + 0.09 * triangleCount);
    i32 spacing = std::max(1, static_cast<i32>(std::min(width, height) * scale / 4));

    // Estimate the shape of the nearby error that has the same sign and color direction.
    f64 sum = 0, sumX = 0, sumY = 0, sumXX = 0, sumXY = 0, sumYY = 0;
    for (i32 dy = -4; dy <= 4; ++dy) {
        for (i32 dx = -4; dx <= 4; ++dx) {
            i32 px = x + dx * spacing;
            i32 py = y + dy * spacing;
            if (px < 0 || px >= width || py < 0 || py >= height)
                continue;
            auto color = residual(px, py);
            f64 dot = std::max(0.0f, color.x * direction.x + color.y * direction.y + color.z * direction.z);
            f64 weight = dot * dot * (1 + image.getWeights()[py * width + px]) / (4 + dx * dx + dy * dy);
            sum += weight;
            sumX += weight * dx;
            sumY += weight * dy;
            sumXX += weight * dx * dx;
            sumXY += weight * dx * dy;
            sumYY += weight * dy * dy;
        }
    }
    if (sum == 0)
        return proposeTriangle(tile, triangleCount);

    auto meanX = sumX / sum;
    auto meanY = sumY / sum;
    f64 xx = sumXX / sum - meanX * meanX;
    f64 xy = sumXY / sum - meanX * meanY;
    f64 yy = sumYY / sum - meanY * meanY;
    f64 spread = std::hypot(xx - yy, 2 * xy);
    f64 angle = 0.5 * std::atan2(2 * xy, xx - yy);
    f64 major = std::max(2.0, 2.4 * spacing * std::sqrt(std::max(0.0, (xx + yy + spread) / 2)));
    f64 minor = std::max(2.0, 2.4 * spacing * std::sqrt(std::max(0.0, (xx + yy - spread) / 2)));
    f64 rotation = randomF64(0, 2 * std::numbers::pi);
    auto vertex = [&](i32 i) {
        f64 a = rotation + i * (2 * std::numbers::pi / 3);
        f64 along = std::cos(a) * major;
        f64 across = std::sin(a) * minor;
        auto px = std::lround(x + meanX * spacing + along * std::cos(angle) - across * std::sin(angle));
        auto py = std::lround(y + meanY * spacing + along * std::sin(angle) + across * std::cos(angle));
        return Point<i32>(std::clamp<long>(px, 0, frame.right), std::clamp<long>(py, 0, frame.bottom));
    };
    return {vertex(0), vertex(1), vertex(2), {}};
}

template <typename Sample>
void GreedySearch::fitColor(Triangle& triangle, Sample sample) const {
    TriangleCoverage shape(triangle);
    auto bounds = shape.bounds.intersect(frame);
    if (bounds.empty())
        return;
    i32 area = (bounds.right - bounds.left + 1) * (bounds.bottom - bounds.top + 1);
    i32 stride = std::max(1, static_cast<i32>(std::sqrt(area / 192.0)));
    ColorFit fit;
    for (i32 y = bounds.top; y <= bounds.bottom; y += stride) {
        for (i32 x = bounds.left; x <= bounds.right; x += stride) {
            if (shape.contains(x, y)) {
                i32 p = y * width + x;
                fit.add(sample(x, y), target[p], 1 + image.getWeights()[p]);
            }
        }
    }
    if (fit.totalWeight == 0) {
        if (triangle.a.x < 0 || triangle.a.x > frame.right || triangle.a.y < 0 || triangle.a.y > frame.bottom)
            return;
        auto p = triangle.a.y * width + triangle.a.x;
        fit.add(sample(triangle.a.x, triangle.a.y), target[p], 1);
    }
    triangle.color = fit.best(minimumOpacity);
}

void GreedySearch::addCandidate(Individual candidate, PixelChanges dirty, bool appended) {
    proposals.getIndividuals().push_back(std::move(candidate));
    changes.push_back({dirty, appended});
}

void GreedySearch::proposeAddition(Individual const& current, std::discrete_distribution<i32>& picker, i32 trial) {
    auto const corners = std::array{
        Point<i32>(0, 0), Point<i32>(frame.right, 0),
        Point<i32>(frame.right, frame.bottom), Point<i32>(0, frame.bottom)
    };
    Triangle triangle = batchSize >= 5 && current.size() < 4 && trial < 4
        ? Triangle{corners[trial], corners[(trial + 1) % 4], corners[(trial + 2) % 4], {}}
        : proposeTriangle(picker(globalRNG), current.size());
    fitColor(triangle, [&](i32 x, i32 y) { return canvas[y * width + x]; });
    if (triangle.color.a == 0)
        return;
    auto candidate = current;
    candidate.push_back(triangle);
    addCandidate(std::move(candidate), TriangleCoverage(triangle).bounds, true);
}

void GreedySearch::proposeColorRefits(Individual const& current, i32 count) {
    for (i32 trial = 0; trial < count; ++trial) {
        i32 index = randomI32(0, current.size() - 1);
        auto const& layer = current[index];
        TriangleCoverage coverage(layer);
        auto bounds = coverage.bounds.intersect(frame);
        if (layer.color.a == 0 || bounds.empty())
            continue;

        auto visibility = layerVisibility(current, index, bounds);
        f64 curvature = 0;
        Vec3d residual(0, 0, 0);
        for (i32 y = bounds.top; y <= bounds.bottom; ++y) {
            for (i32 x = bounds.left; x <= bounds.right; ++x) {
                auto visible = visibility.at(x, y);
                if (visible == 0 || !coverage.contains(x, y))
                    continue;
                i32 p = y * width + x;
                f64 weight = visible * (1 + image.getWeights()[p]);
                curvature += weight * visible;
                residual.x += weight * (target[p].x - canvas[p].x);
                residual.y += weight * (target[p].y - canvas[p].y);
                residual.z += weight * (target[p].z - canvas[p].z);
            }
        }
        if (curvature == 0)
            continue;
        // C(new RGB) = C(old RGB) + visibility * (new RGB - old RGB).
        auto adjust = [curvature](u8 channel, f64 error) -> u8 {
            return std::lround(std::clamp(channel + error / curvature, 0.0, 255.0));
        };
        auto const color = layer.color;
        Color fitted{adjust(color.r, residual.x), adjust(color.g, residual.y),
                     adjust(color.b, residual.z), color.a};
        if (fitted.r == color.r && fitted.g == color.g && fitted.b == color.b)
            continue;
        auto candidate = current;
        candidate[index].color = fitted;
        addCandidate(std::move(candidate), bounds);
    }
}

void GreedySearch::proposePrunes(Individual const& current, i32 count) {
    std::vector<i32> order(current.size());
    std::iota(order.begin(), order.end(), 0);
    std::shuffle(order.begin(), order.end(), globalRNG);

    // Include one spatial group as well as individual layers. The exact
    // renderer scores every removal, including layers hidden by later ones.
    if (count >= 3 && current.size() > 1) {
        std::array<i32, 3> group{order.front()};
        i32 size = 1;
        auto area = TriangleCoverage(current[group.front()]).bounds.intersect(frame);
        for (auto i : std::span(order).subspan(1)) {
            if (!area.intersect(TriangleCoverage(current[i]).bounds).empty()) {
                group[size++] = i;
                if (size == static_cast<i32>(group.size()))
                    break;
            }
        }
        if (size > 1) {
            auto [candidate, dirty] = withoutLayers(current, std::span(group).first(size));
            addCandidate(std::move(candidate), dirty);
            --count;
        }
    }

    auto singles = std::span(order).first(std::min(count, current.size()));
    for (auto& index : singles) {
        auto [candidate, dirty] = withoutLayers(current, std::span(&index, 1));
        addCandidate(std::move(candidate), dirty);
    }
}

i32 GreedySearch::pickLayerToReuse(Individual const& current) const {
    ProfilerGuard stage("adaptive:reuse-rank", "Find underused layers");
    std::vector<LayerVisibility> visibility(current.size());
    auto priorities = layerRemovalDeltas(image, target, canvas, current, visibility);
    // A full layer's waste costs the current mean error of two sampled pixels.
    // The exact fitness evaluates any removal or reuse proposed from this ranking.
    auto penalty = 2 * std::accumulate(tileErrors.begin(), tileErrors.end(), 0.0) / (f64(width) * height);
    for (i32 i = 0; i < current.size(); ++i) {
        auto const& seen = visibility[i];
        auto transmission = seen.samples ? seen.transmission / seen.samples : 1.0;
        auto visible = current[i].color.a ? fractionInside(current[i], frame) * transmission : 0.0;
        priorities[i] -= penalty * (1 - visible);
    }
    // Vary the pick so an underused layer that is hard to relocate cannot block the others.
    std::vector<i32> order(current.size());
    std::iota(order.begin(), order.end(), 0);
    auto end = order.begin() + std::min(4, current.size());
    std::partial_sort(order.begin(), end, order.end(), [&](i32 a, i32 b) { return priorities[a] < priorities[b]; });
    auto comparable = std::find_if(order.begin() + 1, end, [&](i32 index) {
        return priorities[index] > priorities[order.front()] + penalty;
    });
    if (comparable == order.begin() + 1 || std::bernoulli_distribution(.65)(globalRNG))
        return order.front();
    return order[randomI32(0, comparable - order.begin() - 1)];
}

void GreedySearch::proposeRebuilds(Individual const& current, std::discrete_distribution<i32>& picker,
                                   i32 count, bool regional, std::optional<i32> reuse) {
    i32 tile = picker(globalRNG);
    i32 left = (tile % tilesWide) * tileSide;
    i32 top = (tile / tilesWide) * tileSide;
    PixelBounds region{left - tileSide, top - tileSide, left + 2 * tileSide - 1, top + 2 * tileSide - 1};
    std::vector<i32> nearby;
    if (regional) {
        for (i32 i = 0; i < current.size(); ++i)
            if (!TriangleCoverage(current[i]).bounds.intersect(region).empty())
                nearby.push_back(i);
    }
    if (!reuse && nearby.empty()) {
        nearby.resize(current.size());
        std::iota(nearby.begin(), nearby.end(), 0);
    }

    i32 removeCount = regional && !reuse ? randomI32(1, std::min<i32>(3, nearby.size())) : 1;
    std::array<i32, 3> removed;
    auto area = [&](i32 index) { return f64(current[index].area()) * current[index].color.a; };
    if (reuse)
        removed[0] = *reuse;
    for (i32 i = 0; !reuse && i < removeCount; ++i) {
        i32 chosen = randomI32(i, nearby.size() - 1);
        i32 sampleCount = regional ? 2 : 8;
        for (i32 sample = 1; sample < sampleCount; ++sample) {
            i32 other = randomI32(i, nearby.size() - 1);
            if (area(nearby[other]) < area(nearby[chosen]))
                chosen = other;
        }
        std::swap(nearby[i], nearby[chosen]);
        removed[i] = nearby[i];
    }
    auto [kept, removedPixels] = withoutLayers(current, std::span(removed).first(removeCount));
    if (reuse && count > 1) {
        addCandidate(kept, removedPixels);
        --count;
    }
    auto dirty = removedPixels.extent().intersect(frame);

    // Rendering the removed layers' rectangle once is enough for this whole batch.
    PixelPatch<Vec3f> background(dirty, Vec3f(0, 0, 0));
    for (auto const& triangle : kept) {
        if (triangle.color.a)
            background.visit(TriangleCoverage(triangle), [&](Vec3f& pixel) { pixel = blend(pixel, triangle.color); });
    }

    for (i32 trial = 0; trial < count; ++trial) {
        auto candidate = kept;
        auto changed = removedPixels;
        std::vector<TriangleCoverage> added;
        added.reserve(removeCount);
        i32 focus = regional ? tile : picker(globalRNG);
        for (i32 i = 0; i < removeCount; ++i) {
            // Try the missing geometry as well as different shapes aimed at the error.
            Triangle triangle = count > 1 && (trial + i) % 5 == 0 ? current[removed[i]] :
                reuse && trial % 3 == 0 ? proposeFromResidual(focus, current.size()) :
                proposeTriangle(focus, current.size(), reuse && trial % 3 == 1);
            triangle.color = {};
            // Old checkpoint vertices can extend outside the frame.
            auto pixels = [&](i32 x, i32 y) {
                auto pixel = background.contains(x, y) ? background.at(x, y) : canvas[y * width + x];
                for (i32 j = 0; j < static_cast<i32>(added.size()); ++j)
                    if (added[j].contains(x, y))
                        pixel = blend(pixel, candidate[kept.size() + j].color);
                return pixel;
            };
            fitColor(triangle, pixels);
            if (triangle.color.a) {
                if (reuse)
                    triangle.layerId = current[*reuse].layerId;
                added.emplace_back(triangle);
                changed.add(added.back().bounds);
                candidate.push_back(triangle);
            }
        }
        addCandidate(std::move(candidate), changed);
    }
}

void GreedySearch::proposeGradientSteps(Individual const& current, i32 count) {
    if (count == 0)
        return;
    i32 index = randomI32(0, current.size() - 1);
    auto const& triangle = current[index];
    TriangleCoverage hard(triangle);
    if (triangle.color.a == 0 || hard.bounds.empty())
        return;

    constexpr f64 edgeBand = 1.5;
    constexpr i32 padding = 2;
    auto bounds = hard.bounds;
    PixelBounds padded{bounds.left - padding, bounds.top - padding,
                       bounds.right + padding, bounds.bottom + padding};
    padded = padded.intersect(frame);
    if (padded.empty())
        return;

    auto visibility = layerVisibility(current, index, padded);
    PixelPatch<Vec3f> underneath(padded, Vec3f(0, 0, 0));
    for (i32 i = 0; i < index; ++i) {
        auto const& layer = current[i];
        if (layer.color.a)
            underneath.visit(TriangleCoverage(layer), [&](Vec3f& pixel) { pixel = blend(pixel, layer.color); });
    }

    SoftTriangle soft({triangle.a, triangle.b, triangle.c}, edgeBand);
    SoftTriangle::Vertices gradient{};
    for (i32 y = padded.top; y <= padded.bottom; ++y) {
        for (i32 x = padded.left; x <= padded.right; ++x) {
            f64 visible = visibility.at(x, y);
            if (visible == 0)
                continue;
            auto sample = soft.sample(x, y);
            if (sample.coverage == 0 || sample.coverage == 1)
                continue;
            i32 p = y * width + x;
            auto const& base = underneath.at(x, y);
            f64 r = visible * (triangle.color.r - base.x);
            f64 g = visible * (triangle.color.g - base.y);
            f64 b = visible * (triangle.color.b - base.z);
            // Replace just this layer's hard mask by its soft coverage.
            f64 delta = sample.coverage - hard.contains(x, y);
            f64 errorR = canvas[p].x + delta * r - target[p].x;
            f64 errorG = canvas[p].y + delta * g - target[p].y;
            f64 errorB = canvas[p].z + delta * b - target[p].z;
            f64 scale = 2 * (1 + image.getWeights()[p]) * (errorR * r + errorG * g + errorB * b);
            for (i32 i = 0; i < 3; ++i) {
                gradient[i].x += scale * sample.gradient[i].x;
                gradient[i].y += scale * sample.gradient[i].y;
            }
        }
    }

    f64 largest = 0;
    auto vertices = std::array{triangle.a, triangle.b, triangle.c};
    for (i32 i = 0; i < 3; ++i) {
        auto p = vertices[i];
        auto& v = gradient[i];
        if ((p.x <= 0 && v.x > 0) || (p.x >= frame.right && v.x < 0))
            v.x = 0;
        if ((p.y <= 0 && v.y > 0) || (p.y >= frame.bottom && v.y < 0))
            v.y = 0;
        largest = std::max({largest, std::abs(v.x), std::abs(v.y)});
    }
    if (largest == 0)
        return;

    // Snap trial steps to the actual integer coordinates and let fitness decide.
    for (i32 trial = 0; trial < count; ++trial) {
        f64 step = f64(1 << trial) / largest;
        auto candidate = current;
        auto& moved = candidate[index];
        std::array vertices{&moved.a, &moved.b, &moved.c};
        for (i32 i = 0; i < 3; ++i) {
            auto& p = *vertices[i];
            p.x = std::clamp<long>(std::lround(p.x - step * gradient[i].x), 0, frame.right);
            p.y = std::clamp<long>(std::lround(p.y - step * gradient[i].y), 0, frame.bottom);
        }
        auto movedBounds = TriangleCoverage(moved).bounds;
        if (!movedBounds.empty()) {
            PixelChanges dirty(bounds);
            dirty.add(movedBounds);
            addCandidate(std::move(candidate), dirty);
        }
    }
}

void GreedySearch::refineTriangle(Triangle& triangle, bool atLimit) const {
    if (randomI32(0, 2) == 0) {
        auto adjust = [](u8 value) { return std::clamp(value + randomI32(-18, 18), 0, 255); };
        auto& color = triangle.color;
        color.r = adjust(color.r);
        color.g = adjust(color.g);
        color.b = adjust(color.b);
        color.a = std::max(minimumOpacity, u8(adjust(color.a)));
        return;
    }

    auto bounds = TriangleCoverage(triangle).bounds.intersect(frame);
    i32 divisor = atLimit && randomI32(0, 1) ? 18 : 6;
    i32 dx = std::max(1, (bounds.right - bounds.left) / divisor);
    i32 dy = std::max(1, (bounds.bottom - bounds.top) / divisor);
    i32 shiftX = randomI32(-dx, dx);
    i32 shiftY = randomI32(-dy, dy);
    auto shift = [&](Point<i32>& p) {
        p.x = std::clamp(p.x + shiftX, 0, frame.right);
        p.y = std::clamp(p.y + shiftY, 0, frame.bottom);
    };
    std::array vertices{&triangle.a, &triangle.b, &triangle.c};
    if (randomI32(0, 3) == 0) {
        for (auto* vertex : vertices)
            shift(*vertex);
    } else {
        shift(*vertices[randomI32(0, 2)]);
    }
}

void GreedySearch::prepare(Individual& current, FitnessEngine& engine) {
    auto& candidates = proposals.getIndividuals();
    candidates.clear();
    changes.clear();
    if ((tileBatch && !referenceValid) || !std::isfinite(current.getWeightedFitness())) {
        candidates.push_back(current);
        if (tileBatch) {
            engine.evaluateTiled(candidates);
            engine.keepTiles(0, current);
            referenceValid = true;
        } else {
            engine.evaluate(candidates);
        }
        current = candidates.front();
        candidates.clear();
    }
}

void GreedySearch::evaluateCandidates(FitnessEngine& engine) {
    auto& candidates = proposals.getIndividuals();
    if (tileBatch) {
        tileBatch->clear();
        for (auto const& edit : changes)
            tileBatch->add(edit.dirty);
        engine.evaluateTiled(candidates, &*tileBatch);
    } else {
        engine.evaluate(candidates);
    }
}

void GreedySearch::accept(Individual& current, Individual const& candidate, Change const& change) {
    ProfilerGuard guard("greedy:canvas", "Update search canvas");
    auto dirty = change.dirty.extent().intersect(frame);
    residualDirty = residualDirty.unite(dirty);
    if (change.appended)
        rasterizeTriangle(canvas.data(), candidate[current.size()], width, frame);
    else
        updateCanvas(candidate, dirty);
    current = candidate;
    if (nextLayerId) {
        i32 firstNew = change.appended ? current.size() - 1 : 0;
        for (i32 i = firstNew; i < current.size(); ++i)
            if (!current[i].layerId)
                current[i].layerId = (*nextLayerId)++;
    }
    referenceValid = false;
}

void GreedySearch::acceptScored(Individual& current, FitnessEngine& engine, std::size_t index) {
    accept(current, proposals.getIndividuals()[index], changes[index]);
    if (tileBatch) {
        engine.keepTiles(index, current);
        referenceValid = true;
    }
}

void GreedySearch::grow(Individual& current, FitnessEngine& engine) {
    prepare(current, engine);
    if (current.getFitness() == 0 || width < 2 || height < 2)
        return;
    {
        ProfilerGuard guard("buffered:grow", "Propose extra layers");
        auto picker = pickResidualTiles();
        for (i32 i = 0; i < batchSize; ++i)
            proposeAddition(current, picker, i);
    }
    acceptBestAddition(current, engine);
}

void GreedySearch::acceptBestAddition(Individual& current, FitnessEngine& engine) {
    auto& candidates = proposals.getIndividuals();
    if (candidates.empty())
        return;
    evaluateCandidates(engine);
    auto best = std::min_element(candidates.begin(), candidates.end(), [](auto const& a, auto const& b) {
        return a.getFitness() < b.getFitness();
    });
    if (best->getFitness() < current.getFitness())
        acceptScored(current, engine, best - candidates.begin());
}

void GreedySearch::growFitted(Individual& current, FitnessEngine& engine) {
    prepare(current, engine);
    if (current.getFitness() == 0 || width < 2 || height < 2)
        return;

    {
        ProfilerGuard guard("adaptive:grow", "Search new layer geometry");
        struct Trial { Triangle shape; f64 error; };
        std::vector<Trial> trials;
        trials.reserve(3 * batchSize);
        // Sampling the resident canvas can overlap the host's proposal generation.
        bool gpuAdditions = tileBatch && engine.prepareLayerAdditions(3 * batchSize, minimumOpacity);
        auto picker = pickResidualTiles();
        auto corners = std::array{Point<i32>(0, 0), Point<i32>(frame.right, 0),
                                  Point<i32>(frame.right, frame.bottom), Point<i32>(0, frame.bottom)};
        auto proposeShape = [&](i32 i) {
            if (batchSize >= 5 && current.size() < 4 && i < 4)
                return Triangle{corners[i], corners[(i + 1) % 4], corners[(i + 2) % 4], {}};
            i32 tile = picker(globalRNG);
            return i % 3 == 0 ? proposeFromResidual(tile, current.size())
                              : proposeTriangle(tile, current.size(), i % 3 == 1);
        };
        if (gpuAdditions) {
            std::vector<Triangle> shapes;
            shapes.reserve(3 * batchSize);
            constexpr i32 chunk = 64;
            for (i32 start = 0; start < batchSize * 3; start += chunk) {
                i32 end = std::min(start + chunk, batchSize * 3);
                for (i32 i = start; i < end; ++i)
                    shapes.push_back(proposeShape(i));
                engine.submitLayerAdditions(shapes.data() + start, end - start);
            }
            std::vector<RgbaFit> fits;
            engine.collectLayerAdditions(fits);
            for (std::size_t i = 0; i < shapes.size(); ++i)
                if (fits[i].color.a)
                    trials.push_back({shapes[i], fits[i].errorDelta});
        } else {
            LayerFit coarse(image, target, canvas, current, current.size(), frame, minimumOpacity);
            for (i32 i = 0; i < batchSize * 3; ++i) {
                auto shape = proposeShape(i);
                auto fit = coarse.fit(shape);
                if (fit.color.a)
                    trials.push_back({shape, fit.errorDelta});
            }
        }

        constexpr i32 maxFinalists = 8;
        i32 finalistCount = std::min<i32>(std::min(maxFinalists, batchSize), trials.size());
        std::partial_sort(trials.begin(), trials.begin() + finalistCount, trials.end(),
                          [](auto const& a, auto const& b) { return a.error < b.error; });
        std::array<Triangle, maxFinalists> fitted{};
        #pragma omp parallel for if(finalistCount >= 4) num_threads(std::min(4, omp_get_max_threads()))
        for (i32 i = 0; i < finalistCount; ++i) {
            auto shape = trials[i].shape;
            auto bounds = TriangleCoverage(shape).bounds;
            i32 jump = std::clamp(std::max(bounds.right - bounds.left, bounds.bottom - bounds.top) / 8, 1, 32);
            auto region = layerNeighborhood(shape, frame, 2 * jump + 1);
            LayerFit local(image, target, canvas, current, current.size(), region, minimumOpacity);
            auto start = local.fit(shape);
            shape.color = start.color;
            auto result = i < 4 ? fitLayerGeometry(local, {shape, start.errorDelta}, region, jump)
                                : FittedLayer{shape, start.errorDelta};
            fitted[i] = result.triangle;
        }
        for (i32 i = 0; i < finalistCount; ++i) {
            if (fitted[i].color.a) {
                auto candidate = current;
                candidate.push_back(fitted[i]);
                addCandidate(std::move(candidate), TriangleCoverage(fitted[i]).bounds, true);
            }
        }
    }
    acceptBestAddition(current, engine);
}

void GreedySearch::polishLayers(Individual& current, FitnessEngine& engine) {
    prepare(current, engine);
    if (current.size() == 0 || current.getFitness() == 0)
        return;

    struct Trial { Triangle triangle; PixelChanges dirty; };
    auto fitOne = [&](i32 index) -> std::optional<Trial> {
        auto const& original = current[index];
        auto oldBounds = TriangleCoverage(original).bounds.intersect(frame);
        if (oldBounds.empty() || original.color.a == 0)
            return {};
        i32 jump = std::clamp(std::max(oldBounds.right - oldBounds.left, oldBounds.bottom - oldBounds.top) / 8,
                              1, 32);
        auto region = layerNeighborhood(original, frame, 3 * jump + 1);
        LayerFit fit(image, target, canvas, current, index, region, minimumOpacity);
        f64 initial = fit.errorDelta(original);
        auto adjusted = fit.fit(original);
        auto shape = original;
        shape.color = adjusted.color;
        auto start = adjusted.errorDelta < initial ? FittedLayer{shape, adjusted.errorDelta}
                                                   : FittedLayer{original, initial};
        auto result = fitLayerGeometry(fit, start, region, jump);
        if (result.error + 1e-5 >= initial)
            return {};
        PixelChanges dirty(oldBounds);
        dirty.add(TriangleCoverage(result.triangle).bounds);
        return Trial{result.triangle, dirty};
    };

    constexpr i32 maxTrials = 4;
    i32 count = std::min({maxTrials, std::max(1, batchSize - 1), current.size()});
    std::array<i32, maxTrials> indices;
    std::array<std::optional<Trial>, maxTrials> trials;
    {
        ProfilerGuard guard("adaptive:polish", "Refine layer geometry and RGBA");
        for (i32 i = 0; i < count; ++i) {
            i32 index;
            do {
                index = randomI32(0, current.size() - 1);
            } while (std::find(indices.begin(), indices.begin() + i, index) != indices.begin() + i);
            indices[i] = index;
        }
        #pragma omp parallel for if(count >= 3) num_threads(std::min(count, omp_get_max_threads()))
        for (i32 i = 0; i < count; ++i)
            trials[i] = fitOne(indices[i]);
    }

    auto combined = current;
    PixelChanges dirty;
    i32 changedCount = 0;
    for (i32 i = 0; i < count; ++i) {
        if (!trials[i])
            continue;
        auto const& trial = *trials[i];
        auto candidate = current;
        candidate[indices[i]] = trial.triangle;
        addCandidate(std::move(candidate), trial.dirty);
        combined[indices[i]] = trial.triangle;
        dirty.add(trial.dirty);
        ++changedCount;
    }
    if (changedCount > 1)
        addCandidate(std::move(combined), dirty);
    auto& candidates = proposals.getIndividuals();
    if (candidates.empty())
        return;
    evaluateCandidates(engine);
    auto best = std::min_element(candidates.begin(), candidates.end(), better);
    if (better(*best, current))
        acceptScored(current, engine, best - candidates.begin());
}

void GreedySearch::openRegion(Individual& current) {
    if (current.size() < 8 || width < 2 || height < 2)
        return;

    auto picker = pickResidualTiles();
    i32 tile = picker(globalRNG);
    i32 x = (tile % tilesWide) * tileSide + tileSide / 2;
    i32 y = (tile / tilesWide) * tileSide + tileSide / 2;
    i32 radius = std::max(tileSide, std::min(width, height) / randomI32(5, 13));
    PixelBounds region{x - radius, y - radius, x + radius, y + radius};
    auto area = [](PixelBounds bounds) {
        return f64(bounds.right - bounds.left + 1) * (bounds.bottom - bounds.top + 1);
    };

    std::vector<std::pair<f64, i32>> nearby;
    for (i32 i = 0; i < current.size(); ++i) {
        auto bounds = TriangleCoverage(current[i]).bounds.intersect(frame);
        auto overlap = bounds.intersect(region);
        if (overlap.empty())
            continue;
        f64 shared = area(overlap);
        f64 proportion = shared / area(bounds);
        if (proportion >= 0.35)
            nearby.emplace_back(-proportion * std::sqrt(shared) * randomF64(0.5, 1.5), i);
    }
    i32 count = std::min<i32>(nearby.size(), randomI32(2, std::clamp(current.size() / 8, 2, 10)));
    if (count == 0)
        return;
    std::partial_sort(nearby.begin(), nearby.begin() + count, nearby.end());
    std::vector<i32> removed;
    for (i32 i = 0; i < count; ++i)
        removed.push_back(nearby[i].second);
    auto [draft, dirty] = withoutLayers(current, removed);
    accept(current, draft, {dirty, false});
}

void GreedySearch::removeBestLayer(Individual& current, FitnessEngine& engine, RemovalSearch mode) {
    prepare(current, engine);
    if (current.size() == 0)
        return;
    auto& candidates = proposals.getIndividuals();
    Individual best;
    Change bestChange{};
    std::optional<std::size_t> bestInBatch;
    std::vector<i32> layers(current.size());
    std::iota(layers.begin(), layers.end(), 0);
    i32 shortlist = std::min(16, batchSize);
    if (mode == RemovalSearch::ranked && current.size() > shortlist) {
        ProfilerGuard guard("adaptive:rank", "Rank layer removals");
        auto deltas = layerRemovalDeltas(image, target, canvas, current);
        std::partial_sort(layers.begin(), layers.begin() + shortlist, layers.end(), [&](i32 a, i32 b) {
            return deltas[a] == deltas[b] ? a < b : deltas[a] < deltas[b];
        });
        layers.resize(shortlist);
    } else if (mode == RemovalSearch::random && current.size() > batchSize) {
        std::shuffle(layers.begin(), layers.end(), globalRNG);
        layers.resize(batchSize);
    }
    i32 count = layers.size();
    for (i32 start = 0; start < count; start += batchSize) {
        candidates.clear();
        changes.clear();
        {
            ProfilerGuard guard("buffered:trim", "Propose layer removals");
            for (i32 i = start; i < std::min(start + batchSize, count); ++i) {
                auto [candidate, dirty] = withoutLayers(current, std::span(&layers[i], 1));
                addCandidate(std::move(candidate), dirty);
            }
        }
        evaluateCandidates(engine);
        bestInBatch.reset();
        auto pick = std::min_element(candidates.begin(), candidates.end(), better);
        if (better(*pick, best)) {
            bestInBatch = pick - candidates.begin();
            bestChange = changes[*bestInBatch];
            best = *pick;
        }
    }
    if (bestInBatch)
        acceptScored(current, engine, *bestInBatch);
    else
        accept(current, best, bestChange);
}

void GreedySearch::refitAllColors(Individual& current, FitnessEngine& engine) {
    prepare(current, engine);
    auto candidate = current;
    {
        ProfilerGuard guard("buffered:color", "Fit all layer colors");
        if (!refitLayerColors(candidate, image))
            return;
    }
    addCandidate(std::move(candidate), frame);
    auto& candidates = proposals.getIndividuals();
    evaluateCandidates(engine);
    if (better(candidates.front(), current))
        acceptScored(current, engine, 0);
}

void GreedySearch::step(Individual& current, FitnessEngine& engine, i64 round, bool reuseLayers) {
    prepare(current, engine);
    auto& candidates = proposals.getIndividuals();
    bool canPrune = allowPruning && current.size() > 0;
    bool canDraw = width >= 2 && height >= 2;
    if (current.getWeightedFitness() == 0 || (!canDraw && !canPrune))
        return;

    bool atLimit = current.size() >= triangleLimit;
    // Near the limit, spend a smaller batch on each refinement round.
    i32 roundBatch = atLimit ? batchSize - batchSize / 2 : batchSize;
    {
        ProfilerGuard guard("greedy:proposals", "Propose and fit triangles");
        if (canPrune && (roundBatch > 1 || round % 2 == 0 || !canDraw)) {
            ProfilerGuard stage("greedy:prune", "Remove layers");
            proposePrunes(current, (roundBatch + 3) / 4);
        }
        auto slotsLeft = [&] { return roundBatch - static_cast<i32>(candidates.size()); };
        auto picker = !canDraw || atLimit ? std::discrete_distribution<i32>{} : pickResidualTiles();
        if (canDraw && (atLimit || canPrune)) {
            if (round % 3 == 0 && slotsLeft() > 0) {
                ProfilerGuard stage("greedy:rebuild", "Replace triangles");
                auto focus = pickResidualTiles();
                proposeRebuilds(current, focus, std::min(slotsLeft(), (roundBatch + 3) / 4), round % 6 == 0);
            }
            if (round % 2 == 0) {
                ProfilerGuard stage("greedy:refit", "Fit visible RGB");
                proposeColorRefits(current, std::min(slotsLeft(), std::max(1, roundBatch / 16)));
            }
            if (useGradient && round % 2 == 1) {
                ProfilerGuard gradient("greedy:gradient", "Vertex gradient");
                proposeGradientSteps(current, std::min(slotsLeft(), 4));
            }
        }
        for (i32 i = candidates.size(); canDraw && i < roundBatch; ++i) {
            bool add = current.size() == 0 || (current.size() < triangleLimit && i % 4 != 3);
            if (add) {
                proposeAddition(current, picker, i);
            } else {
                auto candidate = current;
                auto index = randomI32(0, current.size() - 1);
                refineTriangle(candidate[index], atLimit);
                PixelChanges dirty(TriangleCoverage(current[index]).bounds);
                dirty.add(TriangleCoverage(candidate[index]).bounds);
                addCandidate(std::move(candidate), dirty);
            }
        }
        if (reuseLayers && atLimit && canDraw && current.size() > 1 && batchSize > roundBatch &&
            round % 3 == 0 && (round / 3) % 3 != 0) {
            ProfilerGuard stage("adaptive:reuse", "Retarget underused layers");
            // Keep the regular proposal stream intact when none of these alternatives wins.
            auto savedRng = globalRNG;
            defer { globalRNG = savedRng; };
            auto focus = pickResidualTiles();
            auto count = std::min({16, batchSize - roundBatch, std::max(2, batchSize / 4)});
            proposeRebuilds(current, focus, count, false, pickLayerToReuse(current));
        }
    }

    if (candidates.empty())
        return;
    evaluateCandidates(engine);
    auto best = std::min_element(candidates.begin(), candidates.end(), better);
    if (!better(*best, current))
        return;

    acceptScored(current, engine, best - candidates.begin());
}

GA_NAMESPACE_END
