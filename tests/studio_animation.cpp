#include "studio/Animation.hpp"
#include "studio/Brush.hpp"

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
    auto right = triangle(1, .65f);
    right.rgba[0] = .15f;
    animation.aim({left});
    settle(animation);
    animation.aim({right});
    animation.advance(.06f, 15);
    auto before = capture(animation).at(0);
    animation.aim({left});
    if (!samePose(before, capture(animation).at(0)))
        return false;

    // Reversing a goal preserves the movement already on screen.
    animation.advance(.001f, 15);
    auto visible = capture(animation).at(0);
    if (visible.vertices.front().x <= before.vertices.front().x || visible.rgba[0] >= before.rgba[0])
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
    for (int frame = 0; frame < 180; ++frame) {
        animation.advance(1.f / 60, motionFrequency(0));
        if (capture(animation).size() > 1)
            return false;
    }
    auto drawing = capture(animation);
    return drawing.size() == 1 && drawing.front().id == 2;
}

bool movingBetweenImagesKeepsSignedGeometry() {
    Animation animation(1);
    auto portrait = ImageFrame::fit(1.4f, .67f);
    auto landscape = ImageFrame::fit(1.4f, 1.8f);
    auto start = triangle(1, .225f);
    for (auto& vertex : start.vertices)
        vertex = landscape.toScene(vertex);
    if (!portrait.overlaps(start) || portrait.toImage(start.vertices[0]).x >= 0)
        return false;

    // Reprojection preserves positions even when a vertex lies beyond the target image.
    for (auto vertex : start.vertices) {
        auto reprojected = portrait.toScene(portrait.toImage(vertex));
        if (std::abs(reprojected.x - vertex.x) > .00001f || std::abs(reprojected.y - vertex.y) > .00001f)
            return false;
    }

    animation.aim({start});
    settle(animation);
    auto goal = start;
    for (auto& vertex : goal.vertices)
        vertex.x += .29f;
    animation.aim({goal});
    if (!samePose(start, capture(animation).at(0)))
        return false;

    animation.advance(.1f, motionFrequency(.5f));
    auto moving = capture(animation).at(0).vertices[0];
    if (moving.x <= start.vertices[0].x || portrait.toImage(moving).x >= 0)
        return false;
    settle(animation);
    return samePose(goal, capture(animation).at(0));
}

bool slowMotionStaysVisible() {
    Animation animation(1);
    auto left = triangle(1, .1f);
    auto right = triangle(1, .65f);
    right.rgba[0] = .15f;
    animation.aim({left});
    settle(animation);

    for (int frame = 0; frame < 60; ++frame) {
        animation.aim({right});
        animation.advance(1.f / 60, motionFrequency(0));
    }
    auto moving = capture(animation).at(0);
    auto distance = moving.vertices[0].x - left.vertices[0].x;
    if (distance <= .05f || distance >= .15f || moving.rgba[0] <= .5f || moving.rgba[0] >= left.rgba[0])
        return false;

    animation.advance(.2f, motionFrequency(1));
    auto arrived = capture(animation).at(0);
    if (std::abs(arrived.vertices[0].x - right.vertices[0].x) >= .005f || arrived.rgba[0] - right.rgba[0] <= .005f)
        return false;
    animation.advance(.3f, motionFrequency(1));
    return std::abs(capture(animation).at(0).rgba[0] - right.rgba[0]) < .005f;
}

bool colorTakesLongerThanGeometry() {
    Animation animation(1);
    auto start = triangle(1, .1f);
    auto goal = triangle(1, .65f);
    goal.rgba[0] = .15f;
    goal.rgba[3] = .4f;
    animation.aim({start});
    settle(animation);
    animation.aim({goal});

    auto progress = [](f32 value, f32 from, f32 to) { return (value - from) / (to - from); };
    auto frequency = motionFrequency(.5f);
    animation.advance(.4f, frequency);
    auto moving = capture(animation).at(0);
    auto position = progress(moving.vertices[0].x, start.vertices[0].x, goal.vertices[0].x);
    auto color = progress(moving.rgba[0], start.rgba[0], goal.rgba[0]);
    auto opacity = progress(moving.rgba[3], start.rgba[3], goal.rgba[3]);
    if (color <= 0 || color >= position || std::abs(opacity - position) > .001f)
        return false;

    animation.advance(.6f, frequency);
    color = progress(capture(animation).at(0).rgba[0], start.rgba[0], goal.rgba[0]);
    return std::abs(color - position) < .001f;
}

bool sequenceHandoffKeepsMotionAndLetsColorFollow() {
    constexpr f32 pixelSize = 1.f / 800;
    Animation animation(1);
    auto start = triangle(1, .1f);
    auto middle = triangle(1, .65f);
    middle.rgba[0] = .15f;
    animation.aim({start});
    settle(animation);

    animation.aim({middle});
    animation.advance(.1f, 15);
    if (animation.readyForNext(pixelSize))
        return false;
    middle.rgba[0] = .2f;
    animation.aim({middle}, /*restartMotion=*/false);
    animation.advance(.09f, 15);
    if (!animation.readyForNext(pixelSize))
        return false;

    auto before = capture(animation).at(0);
    if (before.vertices[0].x >= middle.vertices[0].x - .05f || before.rgba[0] <= middle.rgba[0] + .1f)
        return false;
    auto next = triangle(1, .85f);
    animation.aim({next});
    if (!samePose(before, capture(animation).at(0)))
        return false;
    animation.advance(.001f, 15);
    auto after = capture(animation).at(0);
    if (after.vertices[0].x - before.vertices[0].x <= .0004f)
        return false;

    auto appearance = next;
    appearance.rgba[0] = .15f;
    settle(animation);
    animation.aim({appearance});
    return animation.readyForNext(pixelSize);
}

bool sequenceMakesTimeForIncomingGeometry() {
    constexpr f32 frequency = 15;
    constexpr f32 pixelSize = 1.f / 800;
    Animation animation(1);
    animation.aim({triangle(1, .1f, .05f)});
    settle(animation);
    animation.aim({triangle(2, .8f, .82f)});
    animation.advance(3.f / frequency, frequency, true);
    if (animation.readyForNext(pixelSize))
        return false;
    animation.advance(1.f / frequency, frequency, true);
    auto visible = capture(animation);
    return visible.size() == 1 && visible.front().id == 2 && animation.readyForNext(pixelSize);
}

bool loweringLimitEvaporatesRemovedLayers() {
    constexpr f32 pixelSize = 1.f / 800;
    constexpr ImageFrame canvas{1.8f, 1.f};
    Animation animation(2);
    auto kept = triangle(1, .1f);
    auto removed = triangle(2, .53f);
    removed.rgba = {.15f, .5f, .3f, .9f};
    animation.aim({kept, removed});
    settle(animation);

    animation.setLimit(1, {kept}, canvas, pixelSize);
    auto visible = capture(animation);
    if (animation.capacity() != 1 || visible.size() != 1 || visible.front().id != kept.id)
        return false;

    std::vector<CanvasVertex> mesh;
    animation.captureVertices(mesh);
    if (mesh.size() != 6 || mesh.back().rgba != removed.rgba)
        return false;
    animation.advance(.24f, 15);
    animation.captureVertices(mesh);
    if (mesh.size() < 9 || (mesh.size() - 3) % 6 != 0 || mesh.back().rgba[3] >= removed.rgba[3])
        return false;

    animation.hold();
    animation.advance(.8f, 15);
    animation.captureVertices(mesh);
    if (mesh.size() != 3 || !animation.readyForNext(pixelSize))
        return false;
    animation.setLimit(2, {kept, removed}, canvas, pixelSize);
    settle(animation);
    return capture(animation).size() == 2;
}

bool brushShapesStayBoundedDuringMotion() {
    Animation animation(1, true);
    Pose pose{{Point{-.29f, 0.f}, Point{.29f, 0.f}, Point{0.f, .08f}}, {.6f, .2f, .1f, .9f}, 1, BrushTip::liner, 3};
    animation.aim({pose});
    settle(animation);

    pose.vertices = {Point{-.25f, -.18f}, Point{.25f, .18f}, Point{0.f, -.005f}};
    animation.aim({pose});
    std::vector<CanvasVertex> mesh;
    for (int i = 0; i < 75; ++i) {
        animation.advance(1.f / 60, 8.f);
        animation.captureVertices(mesh);
        if (mesh.size() != 3 || mesh.front().tip != BrushTip::liner || mesh.front().variant != 3)
            return false;
        BrushGeometry shape({mesh[0].position, mesh[1].position, mesh[2].position}, BrushTip::liner, 3);
        if (std::hypot(shape.axis.x, shape.axis.y) > 2.f * shape.radius * maxBrushAspect(BrushTip::liner) + .00001f)
            return false;
    }
    return true;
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
    if (!movingBetweenImagesKeepsSignedGeometry()) {
        std::cerr << "Switching image placement distorted the moving triangle or clamped its coordinates\n";
        return 1;
    }
    if (!slowMotionStaysVisible()) {
        std::cerr << "The motion speed slider did not pace a stream of updates\n";
        return 1;
    }
    if (!colorTakesLongerThanGeometry()) {
        std::cerr << "Color did not take 2.5 times as long as geometry while opacity kept pace\n";
        return 1;
    }
    if (!sequenceHandoffKeepsMotionAndLetsColorFollow()) {
        std::cerr << "Sequence did not hand off a moving triangle or delayed its path for color\n";
        return 1;
    }
    if (!sequenceMakesTimeForIncomingGeometry()) {
        std::cerr << "Sequence skipped motion when a replacement layer needed space\n";
        return 1;
    }
    if (!loweringLimitEvaporatesRemovedLayers()) {
        std::cerr << "Lowering the triangle limit did not dissolve the removed layers into fading pixels\n";
        return 1;
    }
    if (!brushShapesStayBoundedDuringMotion()) {
        std::cerr << "The animated stroke turned into a spike\n";
        return 1;
    }
}
