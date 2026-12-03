#include "PaintPlayback.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace genalgo::studio {
namespace {

f32 distance(Point<f32> a, Point<f32> b) {
    auto d = b - a;
    return std::hypot(d.x, d.y);
}

f32 ease(f32 t) {
    t = std::clamp(t, 0.f, 1.f);
    return t * t * (3.f - 2.f * t);
}

f32 standardMotionRate(f32 motion) {
    if (motion <= .55f)
        return std::exp2(5.f * (motion - .55f));
    if (motion <= .75f)
        return 1.f + (motion - .55f) / .20f;
    if (motion <= .84f)
        return 2.f + (motion - .75f) / .09f;
    return 3.f + (motion - .84f) / .08f;
}

void stamp(PaintSurface& surface, PaintMark mark) {
    auto pose = *mark.stroke;
    for (auto& p : pose.vertices) {
        auto uv = PaintSurface::frame.toImage(p);
        p = {uv.x * PaintSurface::width - .5f, uv.y * PaintSurface::height - .5f};
    }
    BrushGeometry shape(pose.vertices, pose.tip, pose.variant);
    auto bounds = shape.bounds({0, 0, PaintSurface::width - 1, PaintSurface::height - 1});
    Vec3f color(pose.rgba[0], pose.rgba[1], pose.rgba[2]);
    auto const& mask = shape.mask();
    for (i32 y = bounds.top; y <= bounds.bottom; ++y) {
        for (i32 x = bounds.left; x <= bounds.right; ++x) {
            Point p{f32(x), f32(y)};
            auto sample = shape.sample(p, mask);
            if (sample.alpha <= 0.f)
                continue;
            auto d = p - shape.start;
            auto u = (d.x * shape.axis.x + d.y * shape.axis.y) * shape.inverseLengthSquared;
            auto along = mark.backwards ? 1.f - u : u;
            auto edge = mark.visible >= 1.f ? 1.f : ease((mark.visible - along + .025f) / .05f);
            auto alpha = pose.rgba[3] * sample.alpha * edge;
            auto& pixel = surface.pixels[y * PaintSurface::width + x];
            pixel = pixel + (sample.pigment(color) - pixel) * alpha;
        }
    }
}

std::shared_ptr<PaintSurface> copySurface(std::shared_ptr<PaintSurface const> const& previous) {
    auto surface = std::make_shared<PaintSurface>();
    if (previous)
        surface->pixels = previous->pixels;
    else
        surface->pixels.assign(PaintSurface::width * PaintSurface::height, Vec3f(0.f, 0.f, 0.f));
    return surface;
}

} // namespace

Vec3f PaintSurface::sample(Point<f32> scene) const {
    auto uv = frame.toImage(scene);
    if (uv.x < 0.f || uv.x >= 1.f || uv.y < 0.f || uv.y >= 1.f)
        return {0.f, 0.f, 0.f};
    auto x = std::clamp(uv.x * width - .5f, 0.f, f32(width - 1));
    auto y = std::clamp(uv.y * height - .5f, 0.f, f32(height - 1));
    auto ix = i32(x), iy = i32(y);
    auto nx = std::min(ix + 1, width - 1), ny = std::min(iy + 1, height - 1);
    auto blend = [](Vec3f first, Vec3f second, f32 factor) { return first + (second - first) * factor; };
    return blend(blend(pixels[iy * width + ix], pixels[iy * width + nx], x - ix),
                 blend(pixels[ny * width + ix], pixels[ny * width + nx], x - ix), y - iy);
}

void PaintSurface::erase(std::span<Point<f32> const> path, f32 radius) {
    if (path.empty())
        return;
    auto toPixel = [](Point<f32> p) {
        return Point(p.x * width - .5f, p.y * height - .5f);
    };
    radius *= height;
    auto a = toPixel(path.front());
    for (auto point : path) {
        auto b = toPixel(point);
        auto axis = b - a;
        auto lengthSquared = axis.x * axis.x + axis.y * axis.y;
        auto left = std::max(0, i32(std::floor(std::min(a.x, b.x) - radius)));
        auto right = std::min(width - 1, i32(std::ceil(std::max(a.x, b.x) + radius)));
        auto top = std::max(0, i32(std::floor(std::min(a.y, b.y) - radius)));
        auto bottom = std::min(height - 1, i32(std::ceil(std::max(a.y, b.y) + radius)));
        for (i32 y = top; y <= bottom; ++y) {
            for (i32 x = left; x <= right; ++x) {
                auto delta = Point(f32(x), f32(y)) - a;
                auto t = lengthSquared > 0.f ? std::clamp((delta.x * axis.x + delta.y * axis.y) / lengthSquared, 0.f, 1.f) : 0.f;
                auto offset = delta - axis * t;
                auto distanceSquared = offset.x * offset.x + offset.y * offset.y;
                if (distanceSquared >= (radius + .5f) * (radius + .5f))
                    continue;
                auto keep = std::clamp(std::sqrt(distanceSquared) - radius + .5f, 0.f, 1.f);
                auto& pixel = pixels[y * width + x];
                pixel = pixel * keep;
            }
        }
        a = b;
    }
}

void PaintPlayback::reset(Drawing ready) {
    plan = std::move(ready);
    painted = plan.size();
    elapsed = 0.f;
    last.reset();
    edit.reset();
    erasing = false;
    if (!plan.empty())
        remember(plan.back());
}

void PaintPlayback::aim(Drawing next) {
    if (edit || next.size() < painted)
        return;
    // Finished ink belongs to the playback, even when a new search publishes the same prefix.
    std::copy_n(plan.begin(), painted, next.begin());
    if (painted < plan.size() && (painted == next.size() || plan[painted].id != next[painted].id))
        elapsed = 0.f;
    plan = std::move(next);
}

bool PaintPlayback::beginRetouch(PaintEdit next) {
    if (painting() || next.from >= painted || next.to >= painted || plan[next.from].id != next.stroke.id)
        return false;
    edit = std::move(next);
    erasing = true;
    elapsed = 0.f;
    return true;
}

void PaintPlayback::remember(Pose const& pose) {
    last = BrushTravel{pose.vertices[1], pose.vertices[1] - pose.vertices[0]};
}

Pose const* PaintPlayback::painting() const {
    if (edit)
        return erasing ? &plan[edit->from] : &edit->stroke;
    return painted < plan.size() ? &plan[painted] : nullptr;
}

Point<f32> PaintPlayback::origin() const {
    return last ? last->end : painting()->vertices[0] - Point(.025f, .025f);
}

f32 PaintPlayback::travelTime() const {
    auto path = distance(origin(), painting()->vertices[0]);
    return edit ? std::clamp(path * .19f, .115f, .23f) : std::clamp(path * .14f, .028f, .115f);
}

f32 PaintPlayback::strokeTime() const {
    auto const& pose = *painting();
    auto length = distance(pose.vertices[0], pose.vertices[1]);
    if (edit)
        return std::clamp((erasing ? .29f : .25f) + .90f * length, .25f, .57f);
    return pose.tip == BrushTip::dab ? .053f + .34f * length : std::clamp(.062f + .83f * length, .065f, .27f);
}

void PaintPlayback::advance(f32 seconds, f32 motion, bool fast) {
    if (!painting())
        return;
    auto rate = standardMotionRate(motion) * (fast ? 7.f : 1.f);
    elapsed += seconds * (edit && fast ? std::min(rate, 5.5f) : rate);
    if (edit) {
        if (elapsed < travelTime() + strokeTime())
            return;
        remember(*painting());
        elapsed = 0.f;
        if (erasing) {
            erasing = false;
        } else {
            plan.erase(plan.begin() + edit->from);
            plan.insert(plan.begin() + edit->to, std::move(edit->stroke));
            edit.reset();
        }
        return;
    }
    while (painting()) {
        auto duration = travelTime() + strokeTime();
        if (elapsed < duration)
            return;
        elapsed -= duration;
        remember(*painting());
        ++painted;
    }
    elapsed = 0.f;
}

f32 PaintPlayback::reveal() const {
    if (!painting())
        return 0.f;
    return ease((elapsed - travelTime()) / strokeTime());
}

std::optional<PaintCursor> PaintPlayback::cursor() const {
    auto pose = painting();
    if (!pose)
        return {};
    BrushGeometry shape(pose->vertices, pose->tip, pose->variant);
    auto travel = travelTime();
    auto lifted = elapsed < travel;
    auto progress = ease(elapsed / travel);
    constexpr auto pi = std::numbers::pi_v<f32>;
    auto position = lifted ? origin() + (shape.start - origin()) * progress :
        shape.start + shape.axis * reveal() + shape.normal * (.22f * shape.radius * std::sin(pi * reveal()));
    auto direction = shape.axis;
    if (lifted && last) {
        auto from = std::atan2(last->direction.y, last->direction.x), to = std::atan2(direction.y, direction.x);
        auto angle = from + std::remainder(to - from, 2.f * pi) * progress;
        direction = {std::cos(angle), std::sin(angle)};
    }
    return PaintCursor{position, direction, pose->rgba, shape.radius, lifted, erasing};
}

void PaintPlayback::marks(std::vector<PaintMark>& visible) const {
    visible.clear();
    auto revealed = reveal();
    if (!edit) {
        for (auto const& pose : finished())
            visible.push_back({&pose, 1.f});
        if (revealed > 0.f)
            visible.push_back({painting(), revealed});
    } else if (erasing) {
        for (std::size_t i = 0; i < painted; ++i) {
            if (i != edit->from)
                visible.push_back({&plan[i], 1.f});
            else if (revealed < 1.f)
                visible.push_back({&plan[i], 1.f - revealed, true});
        }
    } else {
        auto source = std::size_t(0);
        for (std::size_t i = 0; i < painted; ++i) {
            if (i == edit->to) {
                if (revealed > 0.f)
                    visible.push_back({&edit->stroke, revealed});
            } else {
                if (source == edit->from)
                    ++source;
                visible.push_back({&plan[source++], 1.f});
            }
        }
    }
}

std::shared_ptr<PaintSurface const> PaintPlayback::freeze(std::shared_ptr<PaintSurface const> const& previous) const {
    std::vector<PaintMark> visible;
    marks(visible);
    if (visible.empty())
        return previous;
    auto surface = copySurface(previous);
    for (auto mark : visible)
        stamp(*surface, mark);
    return surface;
}

std::shared_ptr<PaintSurface const> PaintPlayback::freezeCompleted(std::shared_ptr<PaintSurface const> const& previous,
                                                                  std::size_t count) const {
    auto surface = copySurface(previous);
    for (auto const& pose : finished().first(count))
        stamp(*surface, {&pose, 1.f});
    return surface;
}

void PaintPlayback::retire(std::size_t count) {
    plan.erase(plan.begin(), plan.begin() + count);
    painted -= count;
}

} // namespace genalgo::studio
