#include "BrushSearch.hpp"
#include "PaintPlayback.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>

namespace genalgo::studio {
namespace {

f32 dot(Vec3f a, Vec3f b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
Vec3f rgb(Pose const& pose) { return {pose.rgba[0], pose.rgba[1], pose.rgba[2]}; }
i32 areaWidth(PixelBounds area) { return area.right - area.left + 1; }
std::size_t areaSize(PixelBounds area) { return std::size_t(areaWidth(area)) * (area.bottom - area.top + 1); }
i32 offset(PixelBounds area, i32 x, i32 y) { return (y - area.top) * areaWidth(area) + x - area.left; }

Pose brushPose(Point<f32> middle, f32 angle, f32 length, f32 radius, f32 opacity, BrushTip tip) {
    Point axis{std::cos(angle), std::sin(angle)};
    Point normal{-axis.y, axis.x};
    auto half = axis * (.5f * length);
    Pose pose{{{middle - half, middle + half, middle + normal * radius}}, {0, 0, 0, opacity}, 0, tip};
    limitBrushAspect(pose);
    return pose;
}

template<class Visit>
void pixels(PixelBounds area, i32 stride, Visit visit) {
    for (i32 y = area.top; y <= area.bottom; y += stride)
        for (i32 x = area.left; x <= area.right; x += stride)
            visit(x, y);
}

} // namespace

BrushSearch::BrushSearch(Image const& image, Drawing const& seed, ImageFrame placement, i32 limit,
                         u8 opacity, u32& nextId, u32 randomSeed, bool appendOnly, PaintSurface const* backdrop,
                         std::optional<std::size_t> archived)
    : width(image.getWidth()), height(image.getHeight()), limit(limit),
      minimumOpacity(opacity / 255.f), appendOnly(appendOnly), frame{0, 0, width - 1, height - 1},
      columns((width + tileSize - 1) / tileSize), nextId(nextId), random(randomSeed),
      target(std::size_t(width) * height), canvas(target.size(), Vec3f(0, 0, 0)), weights(target.size()),
      errors(std::size_t(columns) * ((height + tileSize - 1) / tileSize)), archived(archived) {
    for (std::size_t i = 0; i < target.size(); ++i) {
        auto pixel = image.getData() + i * 4;
        f32 alpha = pixel[3] / (255.f * 255.f);
        target[i] = {pixel[0] * alpha, pixel[1] * alpha, pixel[2] * alpha};
        // Image weights approach one in flat areas. Boost changes around contours.
        weights[i] = std::lerp(2.8f, 1.45f, f32(image.getWeights()[i]));
    }

    if (backdrop) {
        pixels(frame, 1, [&](i32 x, i32 y) {
            canvas[y * width + x] = backdrop->sample(placement.toScene({(x + .5f) / width, (y + .5f) / height}));
        });
        if (!archived)
            backing = canvas;
    }

    for (auto pose : seed) {
        for (auto& p : pose.vertices) {
            auto uv = placement.toImage(p);
            p = {uv.x * width - .5f, uv.y * height - .5f};
        }
        if (pose.rgba[3] <= 0.f)
            continue;
        limitBrushAspect(pose);
        if (!appendOnly && pose.rgba[3] < minimumOpacity) {
            for (i32 c = 0; c < 3; ++c)
                pose.rgba[c] *= pose.rgba[3] / minimumOpacity;
            pose.rgba[3] = minimumOpacity;
        }
        Stroke stroke(pose, frame);
        if (appendOnly || !stroke.area.empty())
            strokes.push_back(std::move(stroke));
    }

    if (!appendOnly && strokes.size() > std::size_t(limit)) {
        // Keep the broad underpainting and the most recent detail in their original order.
        auto keptBase = std::min<std::size_t>(strokes.size() / 3, (limit + 1) / 2);
        strokes.erase(strokes.begin() + keptBase, strokes.end() - (limit - keptBase));
    }
    for (auto& stroke : strokes) {
        if (!archived)
            stroke.cacheMask();
        paint(stroke, frame, canvas);
    }
    updateErrors(frame);
}

bool BrushSearch::canStep(bool reuse) const {
    return (strokes.size() < std::size_t(limit) || (reuse && !appendOnly)) &&
           std::ranges::any_of(errors, [](f64 error) { return error > 1e-8; });
}

Drawing BrushSearch::drawing() const {
    Drawing result;
    result.reserve(strokes.size());
    for (auto const& stroke : strokes)
        result.push_back(toImage(stroke.pose));
    return result;
}

void BrushSearch::archive(std::size_t through) {
    if (!archived || through <= *archived)
        return;
    auto count = std::min(through - *archived, strokes.size());
    // The accepted strokes are already in the scored raster.
    strokes.erase(strokes.begin(), strokes.begin() + count);
    *archived += count;
}

Pose BrushSearch::toImage(Pose pose) const {
    for (auto& p : pose.vertices)
        p = {(p.x + .5f) / width, (p.y + .5f) / height};
    return pose;
}

BrushSample BrushSearch::Stroke::sample(i32 x, i32 y, BrushTexture const& mask) const {
    return samples.empty() ? geometry.sample({f32(x), f32(y)}, mask) : samples[offset(area, x, y)];
}

void BrushSearch::Stroke::cacheMask() {
    if (area.empty() || areaSize(area) > 16'384)
        return;
    samples.resize(areaSize(area));
    auto const& mask = geometry.mask();
    pixels(area, 1, [&](i32 x, i32 y) { samples[offset(area, x, y)] = geometry.sample({f32(x), f32(y)}, mask); });
}

void BrushSearch::paint(Stroke const& stroke, PixelBounds area, std::span<Vec3f> destination,
                        std::span<f32> through) const {
    auto covered = stroke.area.intersect(area);
    if (covered.empty())
        return;
    auto color = rgb(stroke.pose);
    auto const& mask = stroke.geometry.mask();
    pixels(covered, 1, [&](i32 x, i32 y) {
        auto sample = stroke.sample(x, y, mask);
        auto a = sample.alpha * stroke.pose.rgba[3];
        if (a <= 0.f)
            return;
        auto i = offset(area, x, y);
        auto& old = destination[i];
        old = old + (sample.pigment(color) - old) * a;
        if (!through.empty())
            through[i] *= 1.f - a;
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
                sum += dot(diff, diff) * weights[i];
            });
            errors[ty * columns + tx] = sum;
        }
    }
}

f32 BrushSearch::randomBetween(f32 low, f32 high) {
    return std::uniform_real_distribution<f32>(low, high)(random);
}

Pose BrushSearch::propose(i32 tile, i32 trial, std::optional<std::size_t> replace) {
    constexpr auto pi = std::numbers::pi_v<f32>;
    constexpr std::array tips{BrushTip::flat, BrushTip::dab, BrushTip::liner, BrushTip::flat,
                              BrushTip::dry, BrushTip::liner, BrushTip::dab, BrushTip::flat, BrushTip::liner};
    auto placed = firstStroke() + strokes.size();
    auto coarsePhase = archived ? 240 : std::min(limit, 550);
    BrushTip tip;
    if (replace) {
        tip = strokes[*replace].pose.tip;
    } else if (placed < std::size_t(std::clamp(coarsePhase / 9, 4, 24))) {
        tip = trial % 5 < 3 ? BrushTip::flat : BrushTip::dab;
    } else {
        tip = tips[(placed + failedPlacements / 3) % tips.size()];
    }
    auto left = (tile % columns) * tileSize;
    auto top = (tile / columns) * tileSize;
    Point center{0.f, 0.f};
    f32 strongest = -1.f;
    for (i32 sample = 0; sample < (replace || tip == BrushTip::liner ? 4 : 2); ++sample) {
        Point point{randomBetween(left, std::min(left + tileSize, width) - .01f),
                    randomBetween(top, std::min(top + tileSize, height) - .01f)};
        auto i = i32(point.y) * width + i32(point.x);
        auto residual = target[i] - canvas[i];
        auto strength = dot(residual, residual) * weights[i];
        if (strength > strongest) {
            strongest = strength;
            center = point;
        }
    }
    auto progress = std::min(1.f, f32(placed) / coarsePhase);
    constexpr std::array scales{.55f, .8f, 1.f, 1.25f, 1.85f, 2.6f};
    auto shortSide = f32(std::min(width, height));
    auto extent = .26f * std::exp(-4.1f * progress) + .019f;
    if (archived && trial % 5 == 0)
        extent = trial % 2 == 0 ? extent * .44f : std::max(extent, .09f);
    auto length = std::clamp(shortSide * extent * scales[trial % scales.size()] * randomBetween(.83f, 1.17f),
                             3.f, std::max(3.f, .41f * shortSide));
    if (tip == BrushTip::liner)
        length = std::min(length, std::max(5.f, .15f * shortSide));
    if (tip == BrushTip::dab)
        length *= .78f;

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
    if (appendOnly && !strokes.empty() && trial % 6 == 1) {
        auto axis = strokes.back().geometry.axis;
        angle = std::atan2(axis.y, axis.x) + randomBetween(-.28f, .28f);
    }
    auto radius = tip == BrushTip::liner
        ? std::clamp(length * randomBetween(.047f, .115f), .86f, std::max(1.45f, .009f * shortSide))
        : std::max(1.f, length * randomBetween(.12f, .41f));
    auto opacity = appendOnly && trial % 5 == 2 ? randomBetween(.48f, .82f) : randomBetween(.78f, 1.f);
    auto pose = brushPose(center, angle, length, radius, std::max(minimumOpacity, opacity), tip);
    pose.variant = replace ? strokes[*replace].pose.variant : std::uniform_int_distribution<int>(0, brushVariants - 1)(random);
    return pose;
}

f64 BrushSearch::fit(Stroke& stroke, i32 stride, bool sameDepth) const {
    if (stroke.area.empty())
        return 0;
    Vec3f sum(0, 0, 0);
    f64 sumA = 0, difference = 0;
    auto const opacity = stroke.pose.rgba[3];
    auto const& mask = stroke.geometry.mask();
    pixels(stroke.area, stride, [&](i32 x, i32 y) {
        auto sample = stroke.geometry.sample({f32(x), f32(y)}, mask);
        auto a = sample.alpha * opacity;
        if (a <= 0)
            return;
        auto i = y * width + x;
        auto inPatch = y >= patch.top && y <= patch.bottom && x >= patch.left && x <= patch.right;
        auto local = inPatch ? offset(patch, x, y) : 0;
        auto base = inPatch ? without[local] : canvas[i];
        auto ground = sameDepth ? below[local] : base;
        if (sameDepth)
            a *= transmission[local];
        auto weight = weights[i];
        auto residual = target[i] - base;
        auto shading = sample.pigmentMix();
        auto adjustment = (ground - sample.tint() * shading) * a;
        auto adjusted = residual + adjustment;
        auto coefficient = a * (1.f - shading);
        sum = sum + adjusted * (weight * coefficient);
        sumA += weight * coefficient * coefficient;
        difference -= weight * dot(adjustment, residual + adjusted);
    });
    if (sumA <= 0)
        return 0;
    auto color = sum * f32(1 / sumA);
    auto quantize = [](f32 value) { return std::round(std::clamp(value, 0.f, 1.f) * 255.f) / 255.f; };
    color = {quantize(color.x), quantize(color.y), quantize(color.z)};
    stroke.pose.rgba = {color.x, color.y, color.z, opacity};
    return (difference + 2 * dot(color, sum) - sumA * dot(color, color)) * stride * stride;
}

f64 BrushSearch::preparePatch(PixelBounds area, std::size_t omitted, bool sameDepth) {
    patch = area;
    without.assign(areaSize(area), Vec3f(0, 0, 0));
    if (!backing.empty())
        pixels(area, 1, [&](i32 x, i32 y) { without[offset(area, x, y)] = backing[y * width + x]; });
    for (std::size_t i = 0; i < omitted; ++i)
        paint(strokes[i], area, without);
    if (sameDepth) {
        below = without;
        transmission.assign(without.size(), 1.f);
    }
    auto through = sameDepth ? std::span(transmission) : std::span<f32>{};
    for (std::size_t i = omitted + 1; i < strokes.size(); ++i)
        paint(strokes[i], area, without, through);

    f64 cost = 0;
    pixels(area, 1, [&](i32 x, i32 y) {
        auto i = y * width + x;
        auto previous = target[i] - canvas[i];
        auto removed = target[i] - without[offset(area, x, y)];
        cost += dot(removed - previous, removed + previous) * weights[i];
    });
    return cost;
}

void BrushSearch::restorePatch() {
    pixels(patch, 1, [&](i32 x, i32 y) {
        canvas[y * width + x] = without[offset(patch, x, y)];
    });
}

bool BrushSearch::place(std::optional<std::size_t> replace) {
    patch = {0, 0, -1, -1};
    auto removalCost = replace ? preparePatch(strokes[*replace].area, *replace, false) : 0.;
    std::discrete_distribution<i32> problem(errors.begin(), errors.end());
    constexpr i32 trials = 20, finalists = 4;
    struct Candidate {
        Stroke stroke;
        f64 gain;
        bool exact;
    };
    std::vector<Candidate> candidates;
    candidates.reserve(trials);
    for (i32 trial = 0; trial < trials; ++trial) {
        auto anchor = replace && trial % 5 == 0
            ? (patch.top / tileSize) * columns + patch.left / tileSize : problem(random);
        if (appendOnly && !strokes.empty() && trial % 3 == 1) {
            auto const& last = strokes.back().geometry;
            auto middle = (last.start + last.end) / 2.f;
            auto tx = std::clamp(i32(middle.x / tileSize) + i32(randomBetween(-2.9f, 2.9f)), 0, columns - 1);
            auto ty = std::clamp(i32(middle.y / tileSize) + i32(randomBetween(-2.9f, 2.9f)), 0, (height - 1) / tileSize);
            anchor = ty * columns + tx;
        }
        Stroke stroke(propose(anchor, trial, replace), frame);
        if (stroke.area.empty())
            continue;
        auto stride = std::max(1, i32(std::sqrt(f32(areaSize(stroke.area)) / 900.f)));
        auto gain = fit(stroke, stride, false);
        candidates.push_back({std::move(stroke), gain, stride == 1});
    }

    auto end = candidates.begin() + std::min<std::size_t>(finalists, candidates.size());
    std::partial_sort(candidates.begin(), end, candidates.end(),
        [](auto const& a, auto const& b) { return a.gain > b.gain; });
    auto best = end;
    f64 gain = std::max(0., removalCost) + 1e-6;
    for (auto it = candidates.begin(); it != end; ++it) {
        auto exact = it->exact ? it->gain : fit(it->stroke, 1, false);
        if (exact > gain) {
            best = it;
            gain = exact;
        }
    }
    if (best == end) {
        if (!replace)
            ++failedPlacements;
        return false;
    }

    auto& stroke = best->stroke;
    if (replace) {
        stroke.pose.id = strokes[*replace].pose.id;
        strokes.erase(strokes.begin() + *replace);
        restorePatch();
    } else {
        failedPlacements = 0;
        stroke.pose.id = nextId++;
    }
    if (!archived)
        stroke.cacheMask();
    paint(stroke, frame, canvas);
    if (replace)
        updateErrors(patch);
    updateErrors(stroke.area);
    strokes.push_back(std::move(stroke));
    return true;
}

bool BrushSearch::refine(std::size_t index) {
    auto const& original = strokes[index];
    auto const& shape = original.geometry;
    auto center = (shape.start + shape.end) / 2.f;
    auto length = std::hypot(shape.axis.x, shape.axis.y);
    auto angle = std::atan2(shape.axis.y, shape.axis.x);
    auto opacity = original.pose.rgba[3];
    // Alternate between short adjustments and wider movement through the same set of marks.
    constexpr std::array scales{1.f, .45f, 1.75f, .7f};
    auto scale = scales[(refinement / strokes.size()) % scales.size()];
    auto shift = std::max(.75f, length * .10f * scale);
    auto turn = .19f * scale;
    auto resize = .23f * scale;

    constexpr std::size_t maxCandidates = 13;
    std::vector<Stroke> candidates;
    candidates.reserve(maxCandidates);
    auto bounds = original.area;
    auto add = [&](Point<f32> at, f32 direction, f32 span, f32 radius, f32 alpha) {
        if (original.pose.tip == BrushTip::liner) {
            auto maximum = std::max(1.45f, .009f * std::min(width, height));
            radius = std::min(radius, maximum);
        }
        auto maximumLength = std::max(3.f, .41f * std::min(width, height));
        auto pose = brushPose(at, direction, std::clamp(span, 2.5f, maximumLength), std::max(.7f, radius),
                              std::clamp(alpha, minimumOpacity, 1.f), original.pose.tip);
        pose.variant = original.pose.variant;
        Stroke stroke(pose, frame);
        if (stroke.area.empty())
            return;
        bounds = bounds.unite(stroke.area);
        candidates.push_back(std::move(stroke));
    };
    candidates.emplace_back(original.pose, frame);
    if (opacity > minimumOpacity + .01f)
        add(center, angle, length, shape.radius, opacity - .22f);
    if (opacity < .99f)
        add(center, angle, length, shape.radius, opacity + .22f);
    for (f32 direction : {-1.f, 1.f}) {
        auto sign = direction * shift;
        add(center + Point(sign, 0.f), angle, length, shape.radius, opacity);
        add(center + Point(0.f, sign), angle, length, shape.radius, opacity);
        add(center, angle + direction * turn, length, shape.radius, opacity);
        add(center, angle, length * (1.f + direction * resize), shape.radius, opacity);
        add(center, angle, length, shape.radius * (1.f + direction * resize), opacity);
    }

    auto removalCost = preparePatch(bounds, index, true);
    auto best = candidates.end();
    auto gain = removalCost + 1e-6;
    auto consider = [&](auto candidate) {
        auto improvement = fit(*candidate, 1, true);
        if (improvement > gain) {
            gain = improvement;
            best = candidate;
        }
    };
    auto stride = std::max(1, i32(std::sqrt(f32(areaSize(bounds)) / 580.f)));
    if (stride == 1) {
        for (auto candidate = candidates.begin(); candidate != candidates.end(); ++candidate)
            consider(candidate);
    } else {
        // Sample larger shapes before fitting the best changes with all pixels.
        std::array<std::pair<f64, std::size_t>, maxCandidates - 1> ranked;
        for (std::size_t i = 1; i < candidates.size(); ++i)
            ranked[i - 1] = {-fit(candidates[i], stride, true), i};
        auto shortlist = std::min<std::size_t>(5, candidates.size() - 1);
        std::partial_sort(ranked.begin(), ranked.begin() + shortlist, ranked.begin() + candidates.size() - 1);
        consider(candidates.begin());
        for (std::size_t i = 0; i < shortlist; ++i)
            consider(candidates.begin() + ranked[i].second);
    }
    if (best == candidates.end())
        return false;

    best->pose.id = original.pose.id;
    best->cacheMask();
    restorePatch();
    auto color = rgb(best->pose);
    auto const& mask = best->geometry.mask();
    pixels(best->area, 1, [&](i32 x, i32 y) {
        auto local = offset(patch, x, y);
        auto sample = best->sample(x, y, mask);
        auto weight = sample.alpha * best->pose.rgba[3] * transmission[local];
        auto& value = canvas[y * width + x];
        value = value + (sample.pigment(color) - below[local]) * weight;
    });
    strokes[index] = std::move(*best);
    updateErrors(bounds);
    return true;
}

bool BrushSearch::step(bool reuse) {
    if (strokes.size() < std::size_t(limit))
        return place({});
    if (!reuse || appendOnly)
        return false;
    return retouch().has_value();
}

std::optional<PaintEdit> BrushSearch::retouch() {
    if (archived || strokes.empty())
        return {};
    auto turn = refinement++;
    if (turn % 5 != 4) {
        // One sweep covers the broad underpainting as well as recent detail.
        auto index = (turn - turn / 5) % strokes.size();
        if (!strokes[index].area.empty() && refine(index))
            return PaintEdit{index, index, toImage(strokes[index].pose)};
        return {};
    }
    auto pick = std::uniform_int_distribution<std::size_t>(0, strokes.size() - 1);
    auto index = pick(random);
    if (randomBetween(0, 1) < .65f)
        index = std::max(index, pick(random));
    if (!strokes[index].area.empty() && place(index))
        return PaintEdit{index, strokes.size() - 1, toImage(strokes.back().pose)};
    return {};
}

} // namespace genalgo::studio
