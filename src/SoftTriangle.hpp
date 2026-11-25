#ifndef GENALGO_SOFT_TRIANGLE_HPP
#define GENALGO_SOFT_TRIANGLE_HPP

#include "Point.hpp"
#include <algorithm>
#include <array>
#include <cmath>

GA_NAMESPACE_BEGIN

// Smooth pixel coverage and its derivatives with respect to the three vertices.
class SoftTriangle {
public:
    using Vertices = std::array<Point<f64>, 3>;
    struct Sample {
        f64 coverage;
        Vertices gradient;
    };

    SoftTriangle(Vertices vertices, f64 band) : band(band) {
        auto [a, b, c] = vertices;
        f64 area = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
        if (area == 0 || band <= 0)
            return;
        winding = area > 0 ? 1 : -1;
        for (i32 i = 0; i < 3; ++i) {
            auto start = vertices[i];
            auto end = vertices[(i + 1) % 3];
            f64 dx = end.x - start.x;
            f64 dy = end.y - start.y;
            f64 inverseLength = 1 / std::hypot(dx, dy);
            edges[i] = {start, end, dx * inverseLength, dy * inverseLength, inverseLength};
        }
    }

    Sample sample(f64 x, f64 y) const {
        if (winding == 0)
            return {};

        std::array<f64, 3> distances, coverage, derivative;
        for (i32 i = 0; i < 3; ++i) {
            auto const& edge = edges[i];
            f64 distance = winding * (edge.ux * (y - edge.start.y) - edge.uy * (x - edge.start.x));
            if (distance <= -band)
                return {};
            f64 t = std::min(1.0, (distance + band) / (2 * band));
            distances[i] = distance;
            coverage[i] = t * t * (3 - 2 * t);
            derivative[i] = 3 * t * (1 - t) / band;
        }

        Sample result{coverage[0] * coverage[1] * coverage[2], {}};
        for (i32 i = 0; i < 3; ++i) {
            if (derivative[i] == 0)
                continue;
            auto const& edge = edges[i];
            i32 j = (i + 1) % 3;
            f64 scale = derivative[i] * coverage[j] * coverage[(i + 2) % 3] * edge.inverseLength;
            // Differentiate the signed edge distance, including the edge length.
            f64 distance = distances[i];
            result.gradient[i].x += scale * (winding * (edge.end.y - y) + distance * edge.ux);
            result.gradient[i].y += scale * (winding * (x - edge.end.x) + distance * edge.uy);
            result.gradient[j].x += scale * (winding * (y - edge.start.y) - distance * edge.ux);
            result.gradient[j].y += scale * (winding * (edge.start.x - x) - distance * edge.uy);
        }
        return result;
    }

private:
    struct Edge {
        Point<f64> start, end;
        f64 ux, uy, inverseLength;
    };

    f64 band;
    f64 winding = 0;
    std::array<Edge, 3> edges;
};

GA_NAMESPACE_END

#endif
