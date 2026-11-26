#ifndef GENALGO_LAYER_FIT_MATH_HPP
#define GENALGO_LAYER_FIT_MATH_HPP

#include "TriangleRasterizer.hpp"
#include <algorithm>
#include <cmath>

GA_NAMESPACE_BEGIN

template <typename T>
GA_CUDA T clampFit(T value, T low, T high) {
    return value < low ? low : (value > high ? high : value);
}

struct RgbaFit {
    Color color;
    f64 errorDelta;
};

struct LayerMoments {
    f64 lower[3], residual[3];
    f64 squareTransmission, squareLower, mixed;

    GA_CUDA f64 errorDelta(Color color) const {
        f64 alpha = color.a / 255.0;
        f64 premultiplied[]{color.r * alpha, color.g * alpha, color.b * alpha};
        f64 error = alpha * (alpha * squareLower + 2 * mixed);
        for (i32 c = 0; c < 3; ++c) {
            f64 value = premultiplied[c];
            error += value * (value * squareTransmission - 2 * (residual[c] + alpha * lower[c]));
        }
        return error;
    }

    GA_CUDA f64 opacityDerivative(f64 alpha) const {
        f64 derivative = alpha * squareLower + mixed;
        for (i32 c = 0; c < 3; ++c) {
            f64 raw = (residual[c] + alpha * lower[c]) / squareTransmission;
            f64 bound = 255 * alpha;
            derivative -= clampFit(raw, 0.0, bound) * lower[c];
            if (raw > bound)
                derivative += 255 * (bound - raw) * squareTransmission;
        }
        return derivative;
    }

    GA_CUDA RgbaFit fit(i32 minimumOpacity = 1) const {
        if (squareTransmission < 1e-12)
            return {};

        f64 curvature = squareLower;
        f64 slope = mixed;
        for (i32 c = 0; c < 3; ++c) {
            curvature -= lower[c] * lower[c] / squareTransmission;
            slope -= lower[c] * residual[c] / squareTransmission;
        }
        f64 alpha = curvature > 1e-8 ? clampFit(-slope / curvature, 0.0, 1.0) : 1;
        // Clipping a color channel can move the minimum onto a different quadratic piece.
        if (alpha < 1 && opacityDerivative(alpha) < -1e-7) {
            f64 low = alpha;
            f64 high = 1;
            for (i32 i = 0; i < 9; ++i) {
                f64 mid = (low + high) / 2;
                if (opacityDerivative(mid) < 0)
                    low = mid;
                else
                    high = mid;
            }
            alpha = (low + high) / 2;
        }

        RgbaFit best{};
        i32 byte = ::lround(255 * alpha);
        i32 floor = clampFit(minimumOpacity, 1, 255);
        i32 first = clampFit(byte - 2, floor, 255);
        i32 last = clampFit(byte + 2, floor, 255);
        for (i32 opacity = first; opacity <= last; ++opacity) {
            f64 a = opacity / 255.0;
            u8 rgb[3];
            for (i32 c = 0; c < 3; ++c) {
                f64 channel = (residual[c] / a + lower[c]) / squareTransmission;
                rgb[c] = ::lround(clampFit(channel, 0.0, 255.0));
            }
            Color color{rgb[0], rgb[1], rgb[2], static_cast<u8>(opacity)};
            f64 error = errorDelta(color);
            if (error < best.errorDelta)
                best = {color, error};
        }
        return best;
    }
};

inline i32 layerFitSampleStride(PixelBounds region, i32 sampleBudget = 12'000) {
    i32 width = region.right - region.left + 1;
    i32 height = region.bottom - region.top + 1;
    return std::max({1, (std::max(width, height) - 1) / sampleBudget + 1,
                     static_cast<i32>(std::ceil(std::sqrt(f64(width) * height / sampleBudget)))});
}

GA_NAMESPACE_END

#endif
