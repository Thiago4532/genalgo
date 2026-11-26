#include "Image.hpp"
#include "Individual.hpp"
#include "LayerFit.hpp"
#include <cmath>
#include <cstdio>

using namespace genalgo;

namespace {

constexpr i32 width = 17;
constexpr i32 height = 15;
constexpr PixelBounds frame{0, 0, width - 1, height - 1};

std::vector<Vec3f> render(Individual const& drawing, i32 omit = -1) {
    std::vector<Vec3f> pixels(width * height, Vec3f(0, 0, 0));
    for (i32 i = 0; i < drawing.size(); ++i) {
        if (i != omit)
            rasterizeTriangle(pixels.data(), drawing[i], width, frame);
    }
    return pixels;
}

f64 squaredError(Image const& image, std::span<Vec3f const> pixels, std::span<Vec3f const> target) {
    f64 result = 0;
    for (i32 i = 0; i < width * height; ++i) {
        f64 r = f64(pixels[i].x) - target[i].x;
        f64 g = f64(pixels[i].y) - target[i].y;
        f64 b = f64(pixels[i].z) - target[i].z;
        result += (1 + image.getWeights()[i]) * (r * r + g * g + b * b);
    }
    return result;
}

bool near(f64 expected, f64 actual) {
    if (std::abs(expected - actual) < 0.015 + 4e-6 * std::abs(expected))
        return true;
    std::fprintf(stderr, "Expected error delta %.9f, got %.9f\n", expected, actual);
    return false;
}

} // namespace

int main() {
    Image image(width, height);
    for (i32 i = 0; i < width * height; ++i)
        image.getWeights()[i] = (i % 11) / 10.0;

    Individual drawing;
    drawing.push_back({{-5, -4}, {19, 1}, {-3, 18}, {41, 73, 155, 255}});
    drawing.push_back({{4, 2}, {7, 12}, {19, 6}, {22, 57, 98, 178}});
    drawing.push_back({{4, -3}, {15, 11}, {17, 2}, {31, 133, 53, 110}});
    drawing.push_back({{8, 3}, {10, 12}, {16, 9}, {170, 44, 12, 255}});
    drawing.push_back({{0, 0}, {7, 0}, {9, 0}, {91, 33, 44, 255}});
    drawing.push_back({{0, 0}, {8, 1}, {7, 9}, {91, 33, 44, 0}});

    for (auto const& triangle : drawing) {
        TriangleCoverage coverage(triangle);
        if (coverage.bounds.empty())
            continue;
        for (i32 y = 0; y < height; ++y) {
            i32 left = 0;
            i32 right = width - 1;
            bool visible = coverage.clipRow(y, left, right);
            for (i32 x = 0; x < width; ++x) {
                if (coverage.contains(x, y) != (visible && x >= left && x <= right)) {
                    std::fprintf(stderr, "Incorrect scanline at (%d, %d)\n", x, y);
                    return 1;
                }
            }
        }
    }

    constexpr i32 index = 1;
    auto expected = drawing;
    expected[index].color = {221, 24, 117, 109};
    auto target = render(expected);
    auto canvas = render(drawing);
    f64 oldError = squaredError(image, canvas, target);
    f64 missingError = squaredError(image, render(drawing, index), target);
    LayerFit fit(image, target, canvas, drawing, index, frame);
    if (!near(oldError - missingError, fit.errorDelta(drawing[index])))
        return 1;
    auto shifted = drawing;
    shifted[index].a = {3, -2};
    shifted[index].color = {255, 0, 200, 186};
    if (!near(squaredError(image, render(shifted), target) - missingError, fit.errorDelta(shifted[index])))
        return 1;

    auto result = fit.fit(drawing[index]);
    if (result.color.toRGBA() != expected[index].color.toRGBA()) {
        std::fprintf(stderr, "RGBA fit expected %08x, got %08x\n", expected[index].color.toRGBA(),
                     result.color.toRGBA());
        return 1;
    }
    LayerFit constrained(image, target, canvas, drawing, index, frame, 180);
    if (constrained.fit(drawing[index]).color.a != 180) {
        std::fprintf(stderr, "RGBA fit ignored its opacity floor\n");
        return 1;
    }
    std::vector<LayerVisibility> visibility(drawing.size());
    auto deltas = layerRemovalDeltas(image, target, canvas, drawing, visibility);
    for (i32 i = 0; i < drawing.size(); ++i) {
        auto without = squaredError(image, render(drawing, i), target);
        if (!near(without - oldError, deltas[i]))
            return 1;
    }

    Individual stack;
    auto covered = Triangle{{0, 0}, {8, 0}, {0, 8}, {255, 0, 0, 255}};
    auto cover = covered;
    cover.color = {0, 255, 0, 255};
    stack.push_back(covered);
    stack.push_back(cover);
    stack.push_back({{-20, -12}, {-14, -18}, {-17, -1}, {255, 0, 0, 255}});
    stack.push_back({{-4, 7}, {3, 9}, {-1, 15}, {0, 80, 255, 128}});
    auto final = render(stack);
    visibility.assign(stack.size(), {});
    deltas = layerRemovalDeltas(image, target, final, stack, visibility);
    if (visibility[0].samples == 0 || visibility[0].transmission != 0 || deltas[0] != 0 ||
        visibility[1].transmission == 0 || visibility[2].samples != 0 || deltas[2] != 0 ||
        visibility[3].transmission == 0) {
        std::fprintf(stderr, "Layer visibility did not distinguish covered layers and clipped geometry\n");
        return 1;
    }
}
