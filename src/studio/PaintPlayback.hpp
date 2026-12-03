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
    void erase(std::span<Point<f32> const> path, f32 radius);
};

struct PaintCursor {
    Point<f32> position, direction;
    std::array<f32, 4> rgba;
    f32 radius;
    bool lifted;
    bool eraser;
};

struct PaintMark {
    Pose const* stroke;
    f32 visible;
    bool backwards = false;
};

class PaintPlayback {
public:
    void reset(Drawing painted = {});
    void aim(Drawing next);
    bool beginRetouch(PaintEdit edit);
    void advance(f32 seconds, f32 motion, bool fast = false);
    void marks(std::vector<PaintMark>& visible) const;
    bool retouching() const { return edit.has_value(); }

    std::span<Pose const> finished() const { return std::span(plan).first(painted); }
    Drawing committed() const { return {finished().begin(), finished().end()}; }
    std::size_t count() const { return painted; }
    Pose const* painting() const;
    f32 reveal() const;
    std::optional<PaintCursor> cursor() const;
    std::shared_ptr<PaintSurface const> freeze(std::shared_ptr<PaintSurface const> const& previous) const;
    std::shared_ptr<PaintSurface const> freezeCompleted(std::shared_ptr<PaintSurface const> const& previous,
                                                        std::size_t count) const;
    void retire(std::size_t count);

private:
    Point<f32> origin() const;
    f32 travelTime() const;
    f32 strokeTime() const;
    void remember(Pose const& pose);

    struct BrushTravel {
        Point<f32> end, direction;
    };

    Drawing plan;
    std::size_t painted = 0;
    f32 elapsed = 0.f;
    std::optional<BrushTravel> last;
    std::optional<PaintEdit> edit;
    bool erasing = false;
};

} // namespace genalgo::studio
