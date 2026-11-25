#include "STFitnessEngine.hpp"

#include "GlobalConfig.hpp"
#include <algorithm>
#include <cmath>

GA_NAMESPACE_BEGIN

static i64 edge(Point<i32> a, Point<i32> b, Point<i32> p) {
    return (i64(b.x) - a.x) * (i64(p.y) - a.y) -
           (i64(b.y) - a.y) * (i64(p.x) - a.x);
}

static void rasterize(Vec3d* canvas, Triangle const& triangle, i32 width, i32 height) {
    auto [a, b, c, color] = triangle;
    auto area = edge(a, b, c);
    if (area == 0)
        return;
    if (area < 0)
        std::swap(b, c);

    auto minX = std::max(0, std::min({a.x, b.x, c.x}));
    auto minY = std::max(0, std::min({a.y, b.y, c.y}));
    auto maxX = std::min(width - 1, std::max({a.x, b.x, c.x}));
    auto maxY = std::min(height - 1, std::max({a.y, b.y, c.y}));
    f64 alpha = color.a / 255.0;

    for (i32 y = minY; y <= maxY; ++y) {
        for (i32 x = minX; x <= maxX; ++x) {
            Point p(x, y);
            if (edge(a, b, p) < 0 || edge(b, c, p) < 0 || edge(c, a, p) < 0)
                continue;
            auto& pixel = canvas[y * width + x];
            pixel.x = pixel.x * (1.0 - alpha) + color.r * alpha;
            pixel.y = pixel.y * (1.0 - alpha) + color.g * alpha;
            pixel.z = pixel.z * (1.0 - alpha) + color.b * alpha;
        }
    }
}

void evaluateOnCPU(std::vector<Individual>& individuals, bool parallel) {
    auto const& image = globalCfg.targetImage;
    i32 width = image.getWidth();
    i32 height = image.getHeight();
    i32 size = width * height;
    std::vector<Vec3d> target(size);

    for (i32 i = 0; i < size; ++i) {
        auto p = image.getData() + 4 * i;
        f64 alpha = p[3] / 255.0;
        target[i] = Vec3d(p[0] * alpha, p[1] * alpha, p[2] * alpha);
    }

    #pragma omp parallel if(parallel)
    {
        std::vector<Vec3d> canvas(size);

        #pragma omp for
        for (std::size_t i = 0; i < individuals.size(); ++i) {
            auto& individual = individuals[i];
            std::fill(canvas.begin(), canvas.end(), Vec3d(0, 0, 0));
            for (auto const& triangle : individual)
                rasterize(canvas.data(), triangle, width, height);

            f64 error = 0;
            for (i32 p = 0; p < size; ++p) {
                f64 r = canvas[p].x - target[p].x;
                f64 g = canvas[p].y - target[p].y;
                f64 b = canvas[p].z - target[p].z;
                error += (r * r + g * g + b * b) * (1.0 + image.getWeights()[p]);
            }
            individual.setFitness(std::pow(error, 0.7));
        }
    }
}

void STFitnessEngine::evaluate_impl(std::vector<Individual>& individuals) {
    evaluateOnCPU(individuals, false);
}

GA_NAMESPACE_END
