#pragma once

#include "Drawing.hpp"
#include <cstddef>

namespace genalgo::studio {

f32 motionFrequency(f32 slider);

class Animation {
public:
    explicit Animation(std::size_t limit) : limit(limit) {}

    void setFrame(ImageFrame frame);
    ImageFrame frame() const { return shownFrame; }
    void aim(Drawing const& best);
    void advance(f32 seconds, f32 frequency);
    void hold();
    void capture(Drawing& visible) const;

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

    void admitLayers();

    std::size_t limit;
    std::vector<Track> tracks;
    std::vector<Track> waiting;
    ImageFrame shownFrame, goalFrame;
    ImageFrame frameVelocity;
};

} // namespace genalgo::studio
