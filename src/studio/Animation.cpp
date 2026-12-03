#include "Animation.hpp"
#include "Brush.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>
#include <unordered_map>
#include <unordered_set>

namespace genalgo::studio {
namespace {

constexpr f32 visibleAlpha = .5f / 255.f;
// From rest, a critically damped spring has travelled about 74% at this phase.
constexpr f32 sequenceHandoff = 2.65f;
constexpr f32 dissolveLifetime = 1.f;
constexpr std::size_t maxPixels = 12'000;

f32 squaredDistance(Point<f32> a, Point<f32> b) {
    auto d = a - b;
    return d.x * d.x + d.y * d.y;
}

Point<f32> center(Pose const& pose) {
    return (pose.vertices[0] + pose.vertices[1] + pose.vertices[2]) / 3.f;
}

struct Shape {
    Point<f32> center;
    f32 radius;
};

Shape describe(Pose const& pose) {
    auto middle = center(pose);
    auto radius = std::sqrt((squaredDistance(middle, pose.vertices[0]) +
                             squaredDistance(middle, pose.vertices[1]) +
                             squaredDistance(middle, pose.vertices[2])) / 3.f);
    return {middle, radius};
}

f32 cross(Point<f32> a, Point<f32> b) {
    return a.x * b.y - a.y * b.x;
}

f32 orientation(Pose const& pose) {
    return cross(pose.vertices[1] - pose.vertices[0], pose.vertices[2] - pose.vertices[0]);
}

struct Alignment {
    std::array<std::size_t, 3> order{};
    f32 cost = std::numeric_limits<f32>::infinity();
};

Alignment align(Pose const& from, Pose const& to, bool brush) {
    constexpr std::array<std::array<std::size_t, 3>, 6> permutations{{
        {0, 1, 2}, {1, 2, 0}, {2, 0, 1}, {0, 2, 1}, {2, 1, 0}, {1, 0, 2}
    }};
    auto winding = orientation(from) * orientation(to);
    std::size_t first = !brush && winding < 0 ? 3 : 0;
    auto last = brush ? 1 : (winding == 0 ? permutations.size() : first + 3);
    Alignment best;
    for (auto i = first; i < last; ++i) {
        auto order = permutations[i];
        f32 cost = 0;
        for (std::size_t j = 0; j < order.size(); ++j)
            cost += squaredDistance(from.vertices[j], to.vertices[order[j]]);
        if (cost < best.cost)
            best = {order, cost};
    }
    return best;
}

void spring(f32& value, f32& velocity, f32 goal, f32 seconds, f32 frequency, f32 decay) {
    auto displacement = value - goal;
    auto slope = velocity + frequency * displacement;
    value = goal + (displacement + slope * seconds) * decay;
    velocity = (velocity - frequency * slope * seconds) * decay;
    if (std::abs(value - goal) < .00005f && std::abs(velocity) < .00005f) {
        value = goal;
        velocity = 0;
    }
}

} // namespace

f32 motionFrequency(f32 slider) {
    constexpr f32 slow = .65f;
    constexpr f32 fast = 38.5f;
    return slow * std::pow(fast / slow, slider);
}

void Animation::reset(Drawing const& visible) {
    tracks.clear();
    waiting.clear();
    dissolving.clear();
    for (auto const& pose : visible) {
        auto order = f32(tracks.size());
        tracks.push_back({pose, pose, {}, order, order});
    }
    motionPhase = sequenceHandoff;
}

void Animation::setLimit(std::size_t newLimit, Drawing const& best, ImageFrame canvas, f32 pixelSize) {
    if (!brush && newLimit < limit) {
        std::unordered_set<u32> kept;
        for (auto const& pose : best)
            kept.insert(pose.id);
        auto removed = [&](Track const& track) { return !kept.contains(track.shown.id); };
        auto count = std::ranges::count_if(tracks, removed);
        if (count) {
            auto inFlight = std::accumulate(dissolving.begin(), dissolving.end(), std::size_t(0),
                [](std::size_t total, DissolvingLayer const& layer) { return total + layer.pixels.size(); });
            auto budget = std::min<std::size_t>(800, (maxPixels - inFlight) / count);
            for (auto const& track : tracks)
                if (removed(track) && track.shown.rgba[3] >= visibleAlpha && canvas.overlaps(track.shown))
                    evaporate(track, canvas, pixelSize, budget);
            std::erase_if(tracks, removed);
            std::stable_sort(dissolving.begin(), dissolving.end(), [](auto const& a, auto const& b) {
                return a.depth < b.depth;
            });
        }
    }
    limit = newLimit;
    aim(best);
}

void Animation::evaporate(Track const& track, ImageFrame canvas, f32 pixelSize, std::size_t budget) {
    auto const& pose = track.shown;
    DissolvingLayer layer{pose, track.depth};
    auto const& [a, b, c] = pose.vertices;
    f32 left = std::max(-canvas.width / 2, std::min({a.x, b.x, c.x}));
    f32 right = std::min(canvas.width / 2, std::max({a.x, b.x, c.x}));
    f32 top = std::max(-canvas.height / 2, std::min({a.y, b.y, c.y}));
    f32 bottom = std::min(canvas.height / 2, std::max({a.y, b.y, c.y}));
    auto winding = orientation(pose);
    if (budget && winding != 0 && left < right && top < bottom) {
        auto grid = std::max(4.f * pixelSize, std::sqrt((right - left) * (bottom - top) / budget));
        auto columns = std::clamp<int>((right - left) / grid, 1, budget);
        auto rows = std::clamp<int>((bottom - top) / grid, 1, budget / columns);
        auto dx = (right - left) / columns;
        auto dy = (bottom - top) / rows;
        auto size = std::clamp(.85f * std::min(dx, dy), 1.25f * pixelSize, 9.f * pixelSize);
        auto middle = center(pose);
        std::minstd_rand random(pose.id);
        std::uniform_real_distribution<f32> jitter(-1.f, 1.f);
        auto spawn = [&](Point<f32> p) {
            auto outward = p - middle;
            Point velocity{outward.x * .31f + .055f * jitter(random),
                           outward.y * .21f - .075f + .045f * jitter(random)};
            layer.pixels.push_back({p, velocity, size * (.85f + .15f * jitter(random)),
                                    .8f + .19f * jitter(random)});
        };

        for (int y = 0; y < rows; ++y) {
            for (int x = 0; x < columns; ++x) {
                Point p{left + (x + .5f + .22f * jitter(random)) * dx,
                        top + (y + .5f + .22f * jitter(random)) * dy};
                if (cross(b - a, p - a) * winding >= 0 && cross(c - b, p - b) * winding >= 0 &&
                    cross(a - c, p - c) * winding >= 0)
                    spawn(p);
            }
        }
        if (layer.pixels.empty() && middle.x >= left && middle.x <= right && middle.y >= top && middle.y <= bottom)
            spawn(middle);
    }
    dissolving.push_back(std::move(layer));
}

void Animation::aim(Drawing const& best, bool restartMotion) {
    if (restartMotion)
        motionPhase = 0;
    std::unordered_map<u32, std::size_t> identities;
    for (std::size_t i = 0; i < tracks.size(); ++i)
        if (tracks[i].shown.id)
            identities.emplace(tracks[i].shown.id, i);

    std::vector<bool> matchedTrack(tracks.size());
    std::vector<bool> matchedGoal(best.size());
    auto match = [&](std::size_t i, std::size_t j, Alignment alignment) {
        auto& track = tracks[i];
        track.shown.id = best[j].id;
        track.goal = best[j];
        for (std::size_t v = 0; v < alignment.order.size(); ++v)
            track.goal.vertices[v] = best[j].vertices[alignment.order[v]];
        track.goalDepth = f32(j);
        track.leaving = false;
        matchedTrack[i] = matchedGoal[j] = true;
    };

    for (std::size_t j = 0; j < best.size(); ++j) {
        auto found = identities.find(best[j].id);
        if (found != identities.end())
            match(found->second, j, align(tracks[found->second].shown, best[j], brush));
    }

    struct Pair {
        std::size_t track, goal;
        Alignment alignment;
        f32 cost;
    };
    std::vector<Pair> pairs;
    std::vector<std::size_t> remaining;
    std::vector<Shape> shapes(tracks.size());
    for (std::size_t i = 0; i < tracks.size(); ++i) {
        if (!matchedTrack[i]) {
            remaining.push_back(i);
            shapes[i] = describe(tracks[i].shown);
        }
    }
    constexpr std::size_t neighborCount = 6;
    constexpr f32 maxCost = .065f;
    for (std::size_t j = 0; j < best.size(); ++j) {
        if (matchedGoal[j])
            continue;
        auto goal = describe(best[j]);
        std::array<Pair, neighborCount> nearest{};
        for (auto& pair : nearest)
            pair.cost = maxCost;
        for (auto i : remaining) {
            auto radiusDelta = goal.radius - shapes[i].radius;
            // Center and spread bound the travel under any correspondence of vertices.
            auto lowerBound = squaredDistance(goal.center, shapes[i].center) + radiusDelta * radiusDelta;
            if (lowerBound >= nearest.back().cost)
                continue;
            auto const& from = tracks[i].shown;
            if (brush && (from.tip != best[j].tip || from.variant != best[j].variant))
                continue;
            f32 color = 0;
            for (std::size_t k = 0; k < from.rgba.size(); ++k) {
                auto delta = from.rgba[k] - best[j].rgba[k];
                color += delta * delta;
            }
            color *= .012f;
            if (lowerBound + color >= nearest.back().cost)
                continue;
            auto alignment = align(from, best[j], brush);
            auto cost = alignment.cost / 3.f + color;
            if (cost >= nearest.back().cost)
                continue;
            auto position = std::upper_bound(nearest.begin(), nearest.end(), cost,
                [](f32 value, Pair const& pair) { return value < pair.cost; });
            std::move_backward(position, nearest.end() - 1, nearest.end());
            *position = {i, j, alignment, cost};
        }
        for (auto const& pair : nearest)
            if (pair.cost < maxCost)
                pairs.push_back(pair);
    }
    std::stable_sort(pairs.begin(), pairs.end(), [](Pair const& a, Pair const& b) { return a.cost < b.cost; });
    for (auto const& pair : pairs)
        if (!matchedTrack[pair.track] && !matchedGoal[pair.goal])
            match(pair.track, pair.goal, pair.alignment);

    for (std::size_t i = 0; i < tracks.size(); ++i) {
        if (!matchedTrack[i] && !tracks[i].leaving) {
            auto& track = tracks[i];
            track.goal = track.shown;
            track.goal.rgba[3] = 0;
            track.goalDepth = track.depth;
            track.leaving = true;
        }
    }
    std::erase_if(tracks, [](Track const& track) { return track.leaving && track.shown.rgba[3] < visibleAlpha; });
    waiting.clear();
    for (std::size_t j = 0; j < best.size(); ++j) {
        if (matchedGoal[j])
            continue;
        auto initial = best[j];
        initial.vertices.fill(brush ? (initial.vertices[0] + initial.vertices[1]) / 2.f : center(initial));
        initial.rgba[3] = 0;
        waiting.push_back({initial, best[j], {}, f32(j), f32(j)});
    }
    admitLayers();
}

void Animation::admitLayers() {
    if (tracks.size() >= limit)
        return;
    auto take = std::min(limit - tracks.size(), waiting.size());
    tracks.insert(tracks.end(), waiting.begin(), waiting.begin() + take);
    waiting.erase(waiting.begin(), waiting.begin() + take);
}

void Animation::advance(f32 seconds, f32 frequency, bool sequence) {
    motionPhase = std::min(sequenceHandoff, motionPhase + frequency * seconds);
    for (auto& layer : dissolving)
        layer.age += seconds;
    std::erase_if(dissolving, [](DissolvingLayer const& layer) { return layer.age >= dissolveLifetime; });
    auto decay = std::exp(-frequency * seconds);
    constexpr f32 colorDurationScale = 2.5f;
    auto colorFrequency = frequency / colorDurationScale;
    auto colorDecay = std::exp(-colorFrequency * seconds);
    // A departing layer frees its slot even while the surviving layers move slowly.
    auto exitFrequency = std::max(3.5f, sequence ? frequency * 3.5f : frequency);
    auto exitDecay = std::exp(-exitFrequency * seconds);
    auto move = [=](f32& value, f32& velocity, f32 goal) {
        spring(value, velocity, goal, seconds, frequency, decay);
    };
    for (auto& track : tracks) {
        for (std::size_t i = 0; i < track.shown.vertices.size(); ++i) {
            move(track.shown.vertices[i].x, track.velocity.vertices[i].x, track.goal.vertices[i].x);
            move(track.shown.vertices[i].y, track.velocity.vertices[i].y, track.goal.vertices[i].y);
        }
        for (std::size_t i = 0; i < 3; ++i)
            spring(track.shown.rgba[i], track.velocity.rgba[i], track.goal.rgba[i], seconds, colorFrequency, colorDecay);
        if (track.leaving)
            spring(track.shown.rgba[3], track.velocity.rgba[3], 0, seconds, exitFrequency, exitDecay);
        else
            move(track.shown.rgba[3], track.velocity.rgba[3], track.goal.rgba[3]);
        move(track.depth, track.depthVelocity, track.goalDepth);
    }
    std::erase_if(tracks, [](Track const& track) { return track.leaving && track.shown.rgba[3] < visibleAlpha; });
    auto waitingBefore = waiting.size();
    admitLayers();
    if (waiting.size() < waitingBefore)
        motionPhase = std::min(motionPhase, sequenceHandoff - .8f);
    auto below = [](Track const& a, Track const& b) { return a.depth < b.depth; };
    if (!std::is_sorted(tracks.begin(), tracks.end(), below))
        std::stable_sort(tracks.begin(), tracks.end(), below);
}

bool Animation::readyForNext(f32 pixelSize) const {
    if (!waiting.empty())
        return false;
    if (motionPhase >= sequenceHandoff)
        return true;
    return std::ranges::all_of(tracks, [&](Track const& track) {
        if (track.leaving)
            return true;
        for (std::size_t i = 0; i < track.shown.vertices.size(); ++i)
            if (squaredDistance(track.shown.vertices[i], track.goal.vertices[i]) > pixelSize * pixelSize)
                return false;
        return true;
    });
}

void Animation::hold() {
    motionPhase = sequenceHandoff;
    waiting.clear();
    std::erase_if(tracks, [](Track const& track) { return track.shown.rgba[3] < visibleAlpha; });
    for (auto& track : tracks) {
        track.goal = track.shown;
        track.velocity = {};
        track.goalDepth = track.depth;
        track.depthVelocity = 0;
        track.leaving = false;
    }
}

void Animation::capture(Drawing& visible) const {
    visible.clear();
    for (auto const& track : tracks) {
        if (track.shown.rgba[3] >= visibleAlpha) {
            visible.push_back(track.shown);
            if (brush)
                limitBrushAspect(visible.back());
        }
    }
}

void Animation::captureVertices(std::vector<CanvasVertex>& vertices) const {
    vertices.clear();
    auto appendMark = [&](Pose pose, f32 opacity) {
        auto color = pose.rgba;
        color[3] *= opacity;
        if (color[3] >= visibleAlpha) {
            if (brush)
                limitBrushAspect(pose);
            for (auto p : pose.vertices)
                vertices.push_back({p, color, pose.tip, pose.variant});
        }
    };
    auto appendPixels = [&](DissolvingLayer const& layer) {
        auto blend = std::min(1.f, layer.age / .14f);
        blend *= blend * (3 - 2 * blend);
        appendMark(layer.pose, 1 - blend);
        for (auto const& pixel : layer.pixels) {
            auto t = layer.age / pixel.lifetime;
            if (t >= 1)
                continue;
            auto color = layer.pose.rgba;
            color[3] *= blend * (1 - t) * (1 - t);
            if (color[3] < visibleAlpha)
                continue;
            auto p = pixel.position + pixel.velocity * layer.age;
            p.y -= .04f * layer.age * layer.age;
            auto half = pixel.size * (.5f - .21f * t);
            Point a{p.x - half, p.y - half}, b{p.x + half, p.y - half};
            Point c{p.x + half, p.y + half}, d{p.x - half, p.y + half};
            for (auto corner : {a, b, c, a, c, d})
                vertices.push_back({corner, color});
        }
    };

    auto track = tracks.begin();
    for (auto const& layer : dissolving) {
        while (track != tracks.end() && track->depth < layer.depth) {
            appendMark(track->shown, 1);
            ++track;
        }
        appendPixels(layer);
    }
    for (; track != tracks.end(); ++track)
        appendMark(track->shown, 1);
}

} // namespace genalgo::studio
