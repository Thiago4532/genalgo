#include "SoftTriangle.hpp"
#include <cmath>
#include <cstdio>

using namespace genalgo;

int main() {
    constexpr f64 eps = 1e-4;
    constexpr f64 band = 1.5;
    for (auto vertices : {SoftTriangle::Vertices{{{1.2, 1.1}, {7.4, 2.3}, {2.6, 8.2}}},
                          SoftTriangle::Vertices{{{1.2, 1.1}, {2.6, 8.2}, {7.4, 2.3}}}}) {
        SoftTriangle shape(vertices, band);
        for (Point<f64> point : {Point<f64>(4.1, 1.6), {2.5, 7}, {1.1, 2.3}, {4, 10.1}, {4, 4}}) {
            auto actual = shape.sample(point.x, point.y);
            for (i32 vertex = 0; vertex < 3; ++vertex) {
                for (auto component : {&Point<f64>::x, &Point<f64>::y}) {
                    auto perturbed = vertices;
                    perturbed[vertex].*component += eps;
                    auto plus = SoftTriangle(perturbed, band).sample(point.x, point.y).coverage;
                    perturbed[vertex].*component -= 2 * eps;
                    auto minus = SoftTriangle(perturbed, band).sample(point.x, point.y).coverage;
                    auto numerical = (plus - minus) / (2 * eps);
                    auto analytical = actual.gradient[vertex].*component;
                    if (std::abs(numerical - analytical) > 1e-6) {
                        std::fprintf(stderr, "Coverage derivative: expected %.9f, got %.9f\n", numerical, analytical);
                        return 1;
                    }
                }
            }
        }
    }
    return 0;
}
