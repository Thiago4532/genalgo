#include "BrushSearch.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>

namespace genalgo::studio {
namespace {

f32 dot(Vec3f a, Vec3f b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
Vec3f rgb(Pose const& pose) { return {pose.rgba[0], pose.rgba[1], pose.rgba[2]}; }
i32 areaWidth(PixelBounds area) { return area.right - area.left + 1; }

template<class Visit>
void pixels(PixelBounds area, i32 stride, Visit visit) {
    for (i32 y = area.top; y <= area.bottom; y += stride)
        for (i32 x = area.left; x <= area.right; x += stride)
            visit(x, y);
}

} // namespace

BrushSearch::BrushSearch(Image const& image, Drawing const& seed, ImageFrame placement, i32 limit,
                         u8 opacity, u32& nextId, u32 randomSeed)
    : image(image), width(image.getWidth()), height(image.getHeight()), limit(limit),
      minimumOpacity(opacity / 255.f), frame{0, 0, width - 1, height - 1},
      columns((width + tileSize - 1) / tileSize), nextId(nextId), random(randomSeed),
      target(std::size_t(width) * height), canvas(target.size(), Vec3f(0, 0, 0)),
      errors(std::size_t(columns) * ((height + tileSize - 1) / tileSize)) {
    for (std::size_t i = 0; i < target.size(); ++i) {
        auto pixel = image.getData() + i * 4;
        f32 alpha = pixel[3] / (255.f * 255.f);
        target[i] = {pixel[0] * alpha, pixel[1] * alpha, pixel[2] * alpha};
    }

    for (auto pose : seed) {
        for (auto& p : pose.vertices) {
            auto uv = placement.toImage(p);
            p = {uv.x * width - .5f, uv.y * height - .5f};
        }
        if (pose.rgba[3] <= 0.f)
            continue;
        if (pose.rgba[3] < minimumOpacity) {
            for (i32 c = 0; c < 3; ++c)
                pose.rgba[c] *= pose.rgba[3] / minimumOpacity;
            pose.rgba[3] = minimumOpacity;
        }
        Stroke stroke(pose, frame);
        if (!stroke.area.empty())
            strokes.push_back(stroke);
    }

    if (strokes.size() > std::size_t(limit)) {
        // Keep the broad underpainting and the most recent detail in their original order.
        auto keptBase = std::min<std::size_t>(strokes.size() / 3, (limit + 1) / 2);
        strokes.erase(strokes.begin() + keptBase, strokes.end() - (limit - keptBase));
    }
    for (auto const& stroke : strokes)
        paint(stroke, frame, canvas);
    updateErrors(frame);
}

bool BrushSearch::canStep(bool reuse) const {
    return (strokes.size() < std::size_t(limit) || reuse) &&
           std::ranges::any_of(errors, [](f64 error) { return error > 1e-8; });
}

Drawing BrushSearch::drawing() const {
    Drawing result;
    result.reserve(strokes.size());
    for (auto const& stroke : strokes) {
        auto pose = stroke.pose;
        for (auto& p : pose.vertices)
            p = {(p.x + .5f) / width, (p.y + .5f) / height};
        result.push_back(pose);
    }
    return result;
}

void BrushSearch::paint(Stroke const& stroke, PixelBounds area, std::span<Vec3f> destination) const {
    auto covered = stroke.area.intersect(area);
    if (covered.empty())
        return;
    auto color = rgb(stroke.pose);
    auto row = areaWidth(area);
    pixels(covered, 1, [&](i32 x, i32 y) {
        auto a = stroke.geometry.coverage({f32(x), f32(y)}) * stroke.pose.rgba[3];
        auto& old = destination[(y - area.top) * row + x - area.left];
        old = old + (color - old) * a;
    });
}

void BrushSearch::updateErrors(PixelBounds area) {
    for (auto ty = area.top / tileSize; ty <= area.bottom / tileSize; ++ty) {
        for (auto tx = area.left / tileSize; tx <= area.right / tileSize; ++tx) {
            PixelBounds tile{tx * tileSize, ty * tileSize, (tx + 1) * tileSize - 1, (ty + 1) * tileSize - 1};
            f64 sum = 0;
            pixels(tile.intersect(frame), 1, [&](i32 x, i32 y) {
                auto i = y * width + x;
                auto diff = target[i] - canvas[i];
                sum += dot(diff, diff) * (1 + image.getWeights()[i]);
            });
            errors[ty * columns + tx] = sum;
        }
    }
}

f32 BrushSearch::randomBetween(f32 low, f32 high) {
    return std::uniform_real_distribution<f32>(low, high)(random);
}

Pose BrushSearch::propose(i32 tile, i32 trial, bool replacing) {
    constexpr auto pi = std::numbers::pi_v<f32>;
    auto left = (tile % columns) * tileSize;
    auto top = (tile / columns) * tileSize;
    Point center{randomBetween(left, std::min(left + tileSize, width) - .01f),
                 randomBetween(top, std::min(top + tileSize, height) - .01f)};
    auto progress = std::min(1.f, f32(strokes.size()) / std::min(limit, 550));
    auto length = std::max(3.5f, std::min(width, height) *
        (.31f * std::exp(-4.6f * progress) + .019f) * randomBetween(.56f, 1.68f));
    if (replacing && trial % 6 == 0)
        length *= 2.4f;

    auto angle = randomBetween(-.5f * pi, .5f * pi);
    if (trial % 3 != 0) {
        auto sample = [&](i32 x, i32 y) {
            auto color = target[std::clamp(y, 0, height - 1) * width + std::clamp(x, 0, width - 1)];
            return color.x * .21f + color.y * .72f + color.z * .07f;
        };
        i32 x = i32(center.x), y = i32(center.y);
        i32 delta = std::max(1, i32(length / 10));
        auto dx = sample(x + delta, y) - sample(x - delta, y);
        auto dy = sample(x, y + delta) - sample(x, y - delta);
        if (std::abs(dx) + std::abs(dy) > .008f)
            angle = std::remainder(std::atan2(dy, dx) + .5f * pi + randomBetween(-.5f, .5f), pi);
    }
    Point axis{std::cos(angle), std::sin(angle)};
    Point normal{-axis.y, axis.x};
    auto radius = std::max(1.1f, length * randomBetween(.14f, .39f));
    return {{{center - axis * (.5f * length), center + axis * (.5f * length), center + normal * radius}},
            {0, 0, 0, std::max(minimumOpacity, randomBetween(.76f, 1.f))}, 0};
}

f64 BrushSearch::fit(Stroke& stroke, PixelBounds patch, std::span<Vec3f const> oldPatch, i32 stride) const {
    if (stroke.area.empty())
        return 0;
    Vec3f sum(0, 0, 0);
    f64 sumA = 0, difference = 0;
    auto const opacity = stroke.pose.rgba[3];
    pixels(stroke.area, stride, [&](i32 x, i32 y) {
        auto a = stroke.geometry.coverage({f32(x), f32(y)}) * opacity;
        if (a <= 0)
            return;
        auto i = y * width + x;
        auto inPatch = y >= patch.top && y <= patch.bottom && x >= patch.left && x <= patch.right;
        auto base = inPatch ? oldPatch[(y - patch.top) * areaWidth(patch) + x - patch.left] : canvas[i];
        auto weight = f32(1 + image.getWeights()[i]);
        auto residual = target[i] - base;
        auto adjusted = residual + base * a;
        sum = sum + adjusted * (weight * a);
        sumA += weight * a * a;
        difference += weight * (dot(residual, residual) - dot(adjusted, adjusted));
    });
    if (sumA <= 0)
        return 0;
    auto color = sum * f32(1 / sumA);
    auto quantize = [](f32 value) { return std::round(std::clamp(value, 0.f, 1.f) * 255.f) / 255.f; };
    color = {quantize(color.x), quantize(color.y), quantize(color.z)};
    stroke.pose.rgba = {color.x, color.y, color.z, opacity};
    return (difference + 2 * dot(color, sum) - sumA * dot(color, color)) * stride * stride;
}

bool BrushSearch::step(bool reuse) {
    bool replacing = strokes.size() == std::size_t(limit);
    PixelBounds patch{0, 0, -1, -1};
    f64 removalCost = 0;
    std::size_t remove = 0;
    if (replacing) {
        if (!reuse)
            return false;
        auto last = strokes.size() - 1;
        auto pick = std::uniform_int_distribution<std::size_t>(0, last);
        remove = pick(random);
        // Fine strokes are cheaper to move. Occasionally try a different part of the underpainting.
        if (randomBetween(0, 1) < .72f)
            remove = std::max(remove, pick(random));
        patch = strokes[remove].area;
        under.assign(std::size_t(areaWidth(patch)) * (patch.bottom - patch.top + 1), Vec3f(0, 0, 0));
        for (std::size_t i = 0; i < strokes.size(); ++i)
            if (i != remove)
                paint(strokes[i], patch, under);
        pixels(patch, 1, [&](i32 x, i32 y) {
            auto at = y * width + x;
            auto previous = target[at] - canvas[at];
            auto without = target[at] - under[(y - patch.top) * areaWidth(patch) + x - patch.left];
            removalCost += (dot(without, without) - dot(previous, previous)) * (1 + image.getWeights()[at]);
        });
    }

    std::discrete_distribution<i32> problem(errors.begin(), errors.end());
    constexpr i32 trials = 20, finalists = 4;
    struct Candidate { Stroke stroke; f64 gain; };
    std::vector<Candidate> candidates;
    candidates.reserve(trials);
    for (i32 trial = 0; trial < trials; ++trial) {
        auto anchor = replacing && trial % 5 == 0
            ? (patch.top / tileSize) * columns + patch.left / tileSize : problem(random);
        Stroke stroke(propose(anchor, trial, replacing), frame);
        if (stroke.area.empty())
            continue;
        auto samples = f32(areaWidth(stroke.area)) * (stroke.area.bottom - stroke.area.top + 1);
        auto stride = std::max(1, i32(std::sqrt(samples / 900.f)));
        auto gain = fit(stroke, patch, under, stride);
        candidates.push_back({stroke, gain});
    }

    auto end = candidates.begin() + std::min<std::size_t>(finalists, candidates.size());
    std::partial_sort(candidates.begin(), end, candidates.end(),
        [](auto const& a, auto const& b) { return a.gain > b.gain; });
    auto best = end;
    f64 gain = std::max(0., removalCost) + 1e-6;
    for (auto it = candidates.begin(); it != end; ++it) {
        auto exact = fit(it->stroke, patch, under, 1);
        if (exact > gain) {
            best = it;
            gain = exact;
        }
    }
    if (best == end)
        return false;

    if (replacing) {
        best->stroke.pose.id = strokes[remove].pose.id;
        strokes.erase(strokes.begin() + remove);
        pixels(patch, 1, [&](i32 x, i32 y) {
            canvas[y * width + x] = under[(y - patch.top) * areaWidth(patch) + x - patch.left];
        });
        updateErrors(patch);
    } else {
        best->stroke.pose.id = nextId++;
    }
    paint(best->stroke, frame, canvas);
    updateErrors(best->stroke.area);
    strokes.push_back(best->stroke);
    return true;
}

} // namespace genalgo::studio
