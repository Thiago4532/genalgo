#include "GreedySearch.hpp"

#include "FitnessEngine.hpp"
#include "Image.hpp"
#include "PoorProfiler.hpp"
#include "globalRNG.hpp"
#include <array>
#include <cmath>
#include <numbers>
#include <numeric>

GA_NAMESPACE_BEGIN

namespace {

constexpr i32 tileSide = 16;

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

} // namespace

GreedySearch::GreedySearch(Image const& image, Individual const& initial, u32 batchSize, u32 triangleLimit)
    : image(image), width(image.getWidth()), height(image.getHeight()), tilesWide((width + tileSide - 1) / tileSide),
      frame{0, 0, width - 1, height - 1}, batchSize(batchSize), triangleLimit(triangleLimit),
      target(width * height), canvas(target.size()), tileErrors(tilesWide * ((height + tileSide - 1) / tileSide)),
      editedIndices(batchSize) {
    proposals.getIndividuals().reserve(batchSize);
    for (std::size_t i = 0; i < target.size(); ++i) {
        auto pixel = image.getData() + 4 * i;
        f32 alpha = pixel[3] / 255.0f;
        target[i] = {alpha * pixel[0], alpha * pixel[1], alpha * pixel[2]};
    }
    updateCanvas(initial, frame);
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
    std::fill(tileErrors.begin(), tileErrors.end(), 0);
    for (i32 y = 0; y < height; ++y) {
        i32 tileRow = (y / tileSide) * tilesWide;
        for (i32 x = 0; x < width; ++x) {
            i32 i = y * width + x;
            f32 r = target[i].x - canvas[i].x;
            f32 g = target[i].y - canvas[i].y;
            f32 b = target[i].z - canvas[i].z;
            tileErrors[tileRow + x / tileSide] += (r * r + g * g + b * b) * (1 + image.getWeights()[i]);
        }
    }
}

Triangle GreedySearch::proposeTriangle(std::discrete_distribution<i32>& tilePicker, i32 triangleCount) const {
    auto tile = tilePicker(globalRNG);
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

void GreedySearch::fitColor(Triangle& triangle) const {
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
                fit.add(canvas[p], target[p], 1 + image.getWeights()[p]);
            }
        }
    }
    if (fit.totalWeight == 0) {
        auto p = triangle.a.y * width + triangle.a.x;
        fit.add(canvas[p], target[p], 1);
    }
    triangle.color = fit.best();
}

void GreedySearch::refineTriangle(Triangle& triangle) const {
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
    i32 dx = std::max(1, (bounds.right - bounds.left) / 6);
    i32 dy = std::max(1, (bounds.bottom - bounds.top) / 6);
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

void GreedySearch::step(Individual& current, FitnessEngine& engine) {
    auto& candidates = proposals.getIndividuals();
    candidates.clear();
    if (!std::isfinite(current.getWeightedFitness())) {
        candidates.push_back(current);
        engine.evaluate(candidates);
        current = candidates.front();
        candidates.clear();
    }
    if (current.getWeightedFitness() == 0 || width < 2 || height < 2)
        return;

    {
        ProfilerGuard guard("greedy:proposals", "Propose and fit triangles");
        std::discrete_distribution<i32> picker;
        if (current.size() < triangleLimit) {
            computeResiduals();
            if (std::accumulate(tileErrors.begin(), tileErrors.end(), 0.0) > 0)
                picker = std::discrete_distribution<i32>(tileErrors.begin(), tileErrors.end());
        }
        auto const corners = std::array{
            Point<i32>(0, 0), Point<i32>(frame.right, 0),
            Point<i32>(frame.right, frame.bottom), Point<i32>(0, frame.bottom)
        };
        for (i32 i = 0; i < batchSize; ++i) {
            auto candidate = current;
            bool add = current.size() == 0 || (current.size() < triangleLimit && i % 4 != 3);
            if (add) {
                Triangle triangle = batchSize >= 5 && current.size() < 4 && i < 4
                    ? Triangle{corners[i], corners[(i + 1) % 4], corners[(i + 2) % 4], {}}
                    : proposeTriangle(picker, current.size());
                fitColor(triangle);
                if (triangle.color.a == 0)
                    continue;
                candidate.push_back(triangle);
                editedIndices[candidates.size()] = current.size();
            } else {
                auto index = randomI32(0, current.size() - 1);
                refineTriangle(candidate[index]);
                editedIndices[candidates.size()] = index;
            }
            candidates.push_back(std::move(candidate));
        }
    }

    if (candidates.empty())
        return;
    engine.evaluate(candidates);
    auto best = std::min_element(candidates.begin(), candidates.end(), better);
    if (!better(*best, current))
        return;

    ProfilerGuard guard("greedy:canvas", "Update search canvas");
    auto index = editedIndices[best - candidates.begin()];
    if (index == current.size()) {
        rasterizeTriangle(canvas.data(), (*best)[index], width, frame);
    } else {
        auto dirty = TriangleCoverage(current[index]).bounds.unite(TriangleCoverage((*best)[index]).bounds);
        updateCanvas(*best, dirty);
    }
    current = *best;
}

GA_NAMESPACE_END
