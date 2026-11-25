#include "GreedySearch.hpp"

#include "ColorRefit.hpp"
#include "FitnessEngine.hpp"
#include "Image.hpp"
#include "PoorProfiler.hpp"
#include "SoftTriangle.hpp"
#include "globalRNG.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>
#include <numeric>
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

    Color best() const {
        Color result{};
        if (totalWeight == 0)
            return result;

        // At fixed alpha, the weighted least-squares source color is the mean
        // target minus the portion contributed by the canvas, divided by alpha.
        f64 bestError = std::numeric_limits<f64>::infinity();
        for (u8 opacity : {255, 192, 128, 64}) {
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

struct RemovedLayers {
    Individual drawing;
    PixelBounds dirty = emptyBounds;
};

RemovedLayers withoutLayers(Individual const& current, std::span<i32 const> removed) {
    RemovedLayers result;
    result.drawing.reserve(current.size() - removed.size());
    for (i32 i = 0; i < current.size(); ++i) {
        auto const& triangle = current[i];
        if (std::find(removed.begin(), removed.end(), i) == removed.end())
            result.drawing.push_back(triangle);
        else
            result.dirty = result.dirty.unite(TriangleCoverage(triangle).bounds);
    }
    return result;
}

} // namespace

GreedySearch::GreedySearch(Image const& image, Individual const& initial, u32 batchSize, u32 triangleLimit,
                           bool useGradient, bool allowPruning)
    : image(image), width(image.getWidth()), height(image.getHeight()), tilesWide((width + tileSide - 1) / tileSide),
      frame{0, 0, width - 1, height - 1}, batchSize(batchSize), triangleLimit(triangleLimit),
      useGradient(useGradient), allowPruning(allowPruning),
      target(width * height), canvas(target.size()), tileErrors(tilesWide * ((height + tileSide - 1) / tileSide)),
      residualDirty(frame) {
    proposals.getIndividuals().reserve(batchSize);
    changes.reserve(batchSize);
    for (std::size_t i = 0; i < target.size(); ++i) {
        auto pixel = image.getData() + 4 * i;
        f32 alpha = pixel[3] / 255.0f;
        target[i] = {alpha * pixel[0], alpha * pixel[1], alpha * pixel[2]};
    }
    resetCanvas(initial);
}

void GreedySearch::resetCanvas(Individual const& current) {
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

Triangle GreedySearch::proposeTriangle(i32 tile, i32 triangleCount) const {
    i32 left = (tile % tilesWide) * tileSide;
    i32 top = (tile / tilesWide) * tileSide;
    i32 x = randomI32(left, std::min(left + tileSide - 1, frame.right));
    i32 y = randomI32(top, std::min(top + tileSide - 1, frame.bottom));

    f64 maximum = 1 / std::sqrt(1.0 + 0.12 * triangleCount);
    f64 radius = maximum * std::exp(randomF64(-2.5, 0));
    f64 angle = randomF64(0, 2 * std::numbers::pi);
    auto vertex = [&](i32 i) {
        f64 theta = angle + i * (2 * std::numbers::pi / 3) + randomF64(-0.5, 0.5);
        f64 length = radius * randomF64(0.65, 1.35);
        auto px = std::lround(x + std::cos(theta) * std::max(2.0, width * length));
        auto py = std::lround(y + std::sin(theta) * std::max(2.0, height * length));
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
    triangle.color = fit.best();
}

void GreedySearch::addCandidate(Individual candidate, PixelBounds dirty, bool appended) {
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

void GreedySearch::proposeRebuilds(Individual const& current, std::discrete_distribution<i32>& picker,
                                   i32 count, bool regional) {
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
    if (nearby.empty()) {
        nearby.resize(current.size());
        std::iota(nearby.begin(), nearby.end(), 0);
    }

    i32 removeCount = regional ? randomI32(1, std::min<i32>(3, nearby.size())) : 1;
    std::array<i32, 3> removed;
    auto area = [&](i32 index) { return f64(current[index].area()) * current[index].color.a; };
    for (i32 i = 0; i < removeCount; ++i) {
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
    auto [kept, dirty] = withoutLayers(current, std::span(removed).first(removeCount));
    dirty = dirty.intersect(frame);

    // Rendering the removed layers' rectangle once is enough for this whole batch.
    PixelPatch<Vec3f> background(dirty, Vec3f(0, 0, 0));
    for (auto const& triangle : kept) {
        if (triangle.color.a)
            background.visit(TriangleCoverage(triangle), [&](Vec3f& pixel) { pixel = blend(pixel, triangle.color); });
    }

    for (i32 trial = 0; trial < count; ++trial) {
        auto candidate = kept;
        auto changed = dirty;
        std::vector<TriangleCoverage> added;
        added.reserve(removeCount);
        i32 focus = regional ? tile : picker(globalRNG);
        for (i32 i = 0; i < removeCount; ++i) {
            // Try the missing geometry as well as different shapes aimed at the error.
            Triangle triangle = count > 1 && (trial + i) % 5 == 0
                ? current[removed[i]] : proposeTriangle(focus, current.size());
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
                added.emplace_back(triangle);
                changed = changed.unite(added.back().bounds);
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
        if (!movedBounds.empty())
            addCandidate(std::move(candidate), bounds.unite(movedBounds));
    }
}

void GreedySearch::refineTriangle(Triangle& triangle, bool atLimit) const {
    if (randomI32(0, 2) == 0) {
        auto adjust = [](u8 value) { return std::clamp(value + randomI32(-18, 18), 0, 255); };
        auto& color = triangle.color;
        color.r = adjust(color.r);
        color.g = adjust(color.g);
        color.b = adjust(color.b);
        color.a = adjust(color.a);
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
    if (!std::isfinite(current.getWeightedFitness())) {
        candidates.push_back(current);
        engine.evaluate(candidates);
        current = candidates.front();
        candidates.clear();
    }
}

void GreedySearch::accept(Individual& current, Individual const& candidate, Change const& change) {
    ProfilerGuard guard("greedy:canvas", "Update search canvas");
    residualDirty = residualDirty.unite(change.dirty.intersect(frame));
    if (change.appended)
        rasterizeTriangle(canvas.data(), candidate[current.size()], width, frame);
    else
        updateCanvas(candidate, change.dirty);
    current = candidate;
}

void GreedySearch::grow(Individual& current, FitnessEngine& engine) {
    prepare(current, engine);
    if (current.getFitness() == 0 || width < 2 || height < 2)
        return;
    auto& candidates = proposals.getIndividuals();
    {
        ProfilerGuard guard("buffered:grow", "Propose extra layers");
        auto picker = pickResidualTiles();
        for (i32 i = 0; i < batchSize; ++i)
            proposeAddition(current, picker, i);
    }
    if (candidates.empty())
        return;
    engine.evaluate(candidates);
    auto best = std::min_element(candidates.begin(), candidates.end(), [](auto const& a, auto const& b) {
        return a.getFitness() < b.getFitness();
    });
    if (best->getFitness() < current.getFitness())
        accept(current, *best, changes[best - candidates.begin()]);
}

void GreedySearch::removeBestLayer(Individual& current, FitnessEngine& engine, bool exhaustive) {
    prepare(current, engine);
    if (current.size() == 0)
        return;
    auto& candidates = proposals.getIndividuals();
    Individual best;
    Change bestChange{};
    std::vector<i32> layers(current.size());
    std::iota(layers.begin(), layers.end(), 0);
    if (!exhaustive && current.size() > batchSize) {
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
        engine.evaluate(candidates);
        auto pick = std::min_element(candidates.begin(), candidates.end(), better);
        if (better(*pick, best)) {
            bestChange = changes[pick - candidates.begin()];
            best = *pick;
        }
    }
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
    engine.evaluate(candidates);
    if (better(candidates.front(), current))
        accept(current, candidates.front(), changes.front());
}

void GreedySearch::step(Individual& current, FitnessEngine& engine, i64 round) {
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
                auto dirty = TriangleCoverage(current[index]).bounds.unite(TriangleCoverage(candidate[index]).bounds);
                addCandidate(std::move(candidate), dirty);
            }
        }
    }

    if (candidates.empty())
        return;
    engine.evaluate(candidates);
    auto best = std::min_element(candidates.begin(), candidates.end(), better);
    if (!better(*best, current))
        return;

    accept(current, *best, changes[best - candidates.begin()]);
}

GA_NAMESPACE_END
