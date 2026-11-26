#include "studio/Animation.hpp"

#include <cmath>
#include <iostream>

using namespace genalgo;
using namespace genalgo::studio;

namespace {

Pose triangle(u32 id, f32 x, f32 y = .35f) {
    return {{Point{x, y}, Point{x + .13f, y + .01f}, Point{x + .034f, y + .12f}},
            {.62f, .31f, .45f, .9f}, id};
}

Drawing capture(Animation const& animation) {
    Drawing drawing;
    animation.capture(drawing);
    return drawing;
}

void settle(Animation& animation) {
    for (int frame = 0; frame < 240; ++frame)
        animation.advance(1.f / 60, 15);
}

bool samePose(Pose const& a, Pose const& b) {
    if (a.rgba != b.rgba)
        return false;
    for (std::size_t i = 0; i < a.vertices.size(); ++i)
        if (a.vertices[i].x != b.vertices[i].x || a.vertices[i].y != b.vertices[i].y)
            return false;
    return true;
}

bool retargetWhileMoving() {
    Animation animation(1);
    auto left = triangle(1, .1f);
    animation.aim({left});
    settle(animation);
    animation.aim({triangle(1, .65f)});
    animation.advance(.06f, 15);
    auto before = capture(animation).at(0);
    animation.aim({left});
    if (!samePose(before, capture(animation).at(0)))
        return false;

    // Even when the new goal is behind the triangle, the next frame carries its velocity.
    animation.advance(.001f, 15);
    auto visible = capture(animation).at(0);
    if (visible.vertices.front().x <= before.vertices.front().x)
        return false;
    animation.hold();
    settle(animation);
    auto held = capture(animation).at(0);
    return held.id == visible.id && samePose(held, visible);
}

bool pairByGeometryAndKeepOrder() {
    Animation animation(2);
    auto left = triangle(1, .12f);
    auto right = triangle(2, .7f);
    animation.aim({left, right});
    settle(animation);

    auto otherRight = triangle(3, .69f);
    auto otherLeft = triangle(4, .13f);
    std::swap(otherLeft.vertices[0], otherLeft.vertices[2]);
    animation.aim({otherRight, otherLeft});
    auto paired = capture(animation);
    if (paired.size() != 2 || paired[0].id != 4 || paired[1].id != 3 ||
        !samePose(left, paired[0]) || !samePose(right, paired[1]))
        return false;

    settle(animation);
    auto final = capture(animation);
    return final.size() == 2 && final[0].id == 3 && final[1].id == 4 &&
           std::abs(final[1].vertices[0].x - otherLeft.vertices[2].x) < .0001f;
}

bool leaveRoomForNewLayers() {
    Animation animation(1);
    animation.aim({triangle(1, .1f, .05f)});
    settle(animation);
    animation.aim({triangle(2, .8f, .82f)});
    auto original = capture(animation);
    if (original.size() != 1 || original.front().id != 1)
        return false;
    for (int frame = 0; frame < 120; ++frame) {
        animation.advance(1.f / 60, 15);
        if (capture(animation).size() > 1)
            return false;
    }
    auto drawing = capture(animation);
    return drawing.size() == 1 && drawing.front().id == 2;
}

} // namespace

int main() {
    if (!retargetWhileMoving()) {
        std::cerr << "Retargeting or holding a visible pose broke motion continuity\n";
        return 1;
    }
    if (!pairByGeometryAndKeepOrder()) {
        std::cerr << "Geometric matches did not settle in the best drawing's paint order\n";
        return 1;
    }
    if (!leaveRoomForNewLayers()) {
        std::cerr << "An unmatched transition lost its new layer or exceeded the triangle limit\n";
        return 1;
    }
}
