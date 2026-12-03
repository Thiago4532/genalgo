#pragma once

#include "Drawing.hpp"
#include <cstddef>

namespace genalgo::studio {

f32 motionFrequency(f32 slider);

struct CanvasVertex {
    Point<f32> position;
    std::array<f32, 4> rgba;
    BrushTip tip = BrushTip::flat;
    u8 variant = 0;
};

class Animation {
public:
    explicit Animation(std::size_t limit, bool brush = false) : limit(limit), brush(brush) {}

    std::size_t capacity() const { return limit; }
    void reset(Drawing const& visible = {});
    void setLimit(std::size_t newLimit, Drawing const& best, ImageFrame canvas, f32 pixelSize);
    void aim(Drawing const& best, bool restartMotion = true);
    void advance(f32 seconds, f32 frequency, bool sequence = false);
    bool readyForNext(f32 pixelSize) const;
    void hold();
    void capture(Drawing& visible) const;
    void captureVertices(std::vector<CanvasVertex>& vertices) const;

private:
    struct Track {
        Pose shown;
        Pose goal;
        Pose velocity;
        f32 depth;
        f32 goalDepth;
        f32 depthVelocity = 0;
        bool leaving = false;
    };

    struct Pixel {
        Point<f32> position, velocity;
        f32 size, lifetime;
    };

    struct DissolvingLayer {
        Pose pose;
        f32 depth;
        f32 age = 0;
        std::vector<Pixel> pixels;
    };

    void admitLayers();
    void evaporate(Track const& track, ImageFrame canvas, f32 pixelSize, std::size_t budget);

    std::size_t limit;
    const bool brush;
    f32 motionPhase = 0;
    std::vector<Track> tracks;
    std::vector<Track> waiting;
    std::vector<DissolvingLayer> dissolving;
};

} // namespace genalgo::studio
