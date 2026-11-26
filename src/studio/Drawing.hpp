#pragma once

#include "Point.hpp"
#include <array>
#include <vector>

namespace genalgo::studio {

struct Pose {
    std::array<Point<f32>, 3> vertices{}; // Relative to the image, including out-of-frame vertices.
    std::array<f32, 4> rgba{};
    u32 id = 0;
};

using Drawing = std::vector<Pose>;

} // namespace genalgo::studio
