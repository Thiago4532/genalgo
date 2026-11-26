#include "Animation.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <unordered_map>

namespace genalgo::studio {
namespace {

constexpr f32 visibleAlpha = .5f / 255.f;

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

f32 orientation(Pose const& pose) {
    auto a = pose.vertices[1] - pose.vertices[0];
    auto b = pose.vertices[2] - pose.vertices[0];
    return a.x * b.y - a.y * b.x;
}

struct Alignment {
    std::array<std::size_t, 3> order{};
    f32 cost = std::numeric_limits<f32>::infinity();
};

Alignment align(Pose const& from, Pose const& to) {
    constexpr std::array<std::array<std::size_t, 3>, 6> permutations{{
        {0, 1, 2}, {1, 2, 0}, {2, 0, 1}, {0, 2, 1}, {2, 1, 0}, {1, 0, 2}
    }};
    auto winding = orientation(from) * orientation(to);
    std::size_t first = winding < 0 ? 3 : 0;
    auto last = winding == 0 ? permutations.size() : first + 3;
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

void Animation::setFrame(ImageFrame frame) {
    if (shownFrame.empty())
        shownFrame = frame;
    goalFrame = frame;
}

void Animation::aim(Drawing const& best) {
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
            match(found->second, j, align(tracks[found->second].shown, best[j]));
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
            f32 color = 0;
            for (std::size_t k = 0; k < from.rgba.size(); ++k) {
                auto delta = from.rgba[k] - best[j].rgba[k];
                color += delta * delta;
            }
            color *= .012f;
            if (lowerBound + color >= nearest.back().cost)
                continue;
            auto alignment = align(from, best[j]);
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
        initial.vertices.fill(center(initial));
        initial.rgba[3] = 0;
        waiting.push_back({initial, best[j], {}, f32(j), f32(j)});
    }
    admitLayers();
}

void Animation::admitLayers() {
    auto take = std::min(limit - tracks.size(), waiting.size());
    tracks.insert(tracks.end(), waiting.begin(), waiting.begin() + take);
    waiting.erase(waiting.begin(), waiting.begin() + take);
}

void Animation::advance(f32 seconds, f32 frequency) {
    auto decay = std::exp(-frequency * seconds);
    constexpr f32 colorDurationScale = 1.5f;
    auto colorFrequency = frequency / colorDurationScale;
    auto colorDecay = std::exp(-colorFrequency * seconds);
    // A departing layer frees its slot even while the surviving layers move slowly.
    auto exitFrequency = std::max(3.5f, frequency);
    auto exitDecay = std::exp(-exitFrequency * seconds);
    auto move = [=](f32& value, f32& velocity, f32 goal) {
        spring(value, velocity, goal, seconds, frequency, decay);
    };
    move(shownFrame.width, frameVelocity.width, goalFrame.width);
    move(shownFrame.height, frameVelocity.height, goalFrame.height);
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
    admitLayers();
    auto below = [](Track const& a, Track const& b) { return a.depth < b.depth; };
    if (!std::is_sorted(tracks.begin(), tracks.end(), below))
        std::stable_sort(tracks.begin(), tracks.end(), below);
}

void Animation::hold() {
    waiting.clear();
    goalFrame = shownFrame;
    frameVelocity = {};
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
    for (auto const& track : tracks)
        if (track.shown.rgba[3] >= visibleAlpha)
            visible.push_back(track.shown);
}

} // namespace genalgo::studio
