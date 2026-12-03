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

void stamp(PaintSurface& surface, Pose pose, f32 reveal) {
    for (auto& p : pose.vertices) {
        auto uv = PaintSurface::frame.toImage(p);
        p = {uv.x * PaintSurface::width - .5f, uv.y * PaintSurface::height - .5f};
    }
    BrushGeometry shape(pose.vertices, pose.tip, pose.variant);
    auto bounds = shape.bounds({0, 0, PaintSurface::width - 1, PaintSurface::height - 1});
    Vec3f color(pose.rgba[0], pose.rgba[1], pose.rgba[2]);
    for (i32 y = bounds.top; y <= bounds.bottom; ++y) {
        for (i32 x = bounds.left; x <= bounds.right; ++x) {
            Point p{f32(x), f32(y)};
            auto mark = shape.sample(p);
            if (mark.alpha <= 0.f)
                continue;
            auto d = p - shape.start;
            auto u = (d.x * shape.axis.x + d.y * shape.axis.y) * shape.inverseLengthSquared;
            auto edge = reveal >= 1.f ? 1.f : ease((reveal - u + .025f) / .05f);
            auto alpha = pose.rgba[3] * mark.alpha * edge;
            auto& pixel = surface.pixels[y * PaintSurface::width + x];
            pixel = pixel + (mark.pigment(color) - pixel) * alpha;
        }
    }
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

void PaintPlayback::reset(Drawing ready) {
    plan = std::move(ready);
    painted = plan.size();
    elapsed = 0.f;
}

void PaintPlayback::aim(Drawing next) {
    if (next.size() < painted)
        return;
    // Finished ink belongs to the playback, even when a new search publishes the same prefix.
    std::copy_n(plan.begin(), painted, next.begin());
    if (painted < plan.size() && (painted == next.size() || plan[painted].id != next[painted].id))
        elapsed = 0.f;
    plan = std::move(next);
}

Pose const* PaintPlayback::painting() const {
    return painted < plan.size() ? &plan[painted] : nullptr;
}

Point<f32> PaintPlayback::origin() const {
    return painted ? plan[painted - 1].vertices[1] : painting()->vertices[0] - Point(.025f, .025f);
}

f32 PaintPlayback::travelTime() const {
    return std::clamp(distance(origin(), painting()->vertices[0]) * .14f, .028f, .115f);
}

f32 PaintPlayback::strokeTime() const {
    auto const& pose = *painting();
    auto length = distance(pose.vertices[0], pose.vertices[1]);
    return pose.tip == BrushTip::dab ? .053f + .34f * length : std::clamp(.062f + .83f * length, .065f, .27f);
}

void PaintPlayback::advance(f32 seconds, f32 motion) {
    if (!painting())
        return;
    elapsed += seconds * std::exp2(5.f * (motion - .55f));
    while (painting()) {
        auto duration = travelTime() + strokeTime();
        if (elapsed < duration)
            return;
        elapsed -= duration;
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
    if (lifted && painted) {
        auto previous = plan[painted - 1].vertices[1] - plan[painted - 1].vertices[0];
        auto from = std::atan2(previous.y, previous.x), to = std::atan2(direction.y, direction.x);
        auto angle = from + std::remainder(to - from, 2.f * pi) * progress;
        direction = {std::cos(angle), std::sin(angle)};
    }
    return PaintCursor{position, direction, pose->rgba, shape.radius, lifted};
}

std::shared_ptr<PaintSurface const> PaintPlayback::freeze(std::shared_ptr<PaintSurface const> const& previous) const {
    auto activeReveal = reveal();
    if (!painted && activeReveal <= 0.f)
        return previous;
    auto surface = std::make_shared<PaintSurface>();
    if (previous)
        surface->pixels = previous->pixels;
    else
        surface->pixels.assign(PaintSurface::width * PaintSurface::height, Vec3f(0.f, 0.f, 0.f));
    for (auto const& pose : finished())
        stamp(*surface, pose, 1.f);
    if (activeReveal > 0.f)
        stamp(*surface, *painting(), activeReveal);
    return surface;
}

} // namespace genalgo::studio
