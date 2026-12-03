#pragma once

#include "Brush.hpp"
#include <memory>
#include <optional>
#include <span>

namespace genalgo::studio {

struct PaintSurface {
    static constexpr i32 width = 768, height = 576;
    static constexpr ImageFrame frame{4.f / 3.f, 1.f};

    std::vector<Vec3f> pixels;
    Vec3f sample(Point<f32> scene) const;
};

struct PaintCursor {
    Point<f32> position, direction;
    std::array<f32, 4> rgba;
    f32 radius;
    bool lifted;
};

class PaintPlayback {
public:
    void reset(Drawing painted = {});
    void aim(Drawing next);
    void advance(f32 seconds, f32 motion);

    std::span<Pose const> finished() const { return std::span(plan).first(painted); }
    Drawing committed() const { return {finished().begin(), finished().end()}; }
    std::size_t count() const { return painted; }
    Pose const* painting() const;
    f32 reveal() const;
    std::optional<PaintCursor> cursor() const;
    std::shared_ptr<PaintSurface const> freeze(std::shared_ptr<PaintSurface const> const& previous) const;

private:
    Point<f32> origin() const;
    f32 travelTime() const;
    f32 strokeTime() const;

    Drawing plan;
    std::size_t painted = 0;
    f32 elapsed = 0.f;
};

} // namespace genalgo::studio
