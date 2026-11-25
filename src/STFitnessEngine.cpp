#include "STFitnessEngine.hpp"

#include "GlobalConfig.hpp"
#include "TriangleRasterizer.hpp"
#include <algorithm>
#include <cmath>

GA_NAMESPACE_BEGIN

void evaluateOnCPU(std::vector<Individual>& individuals, bool parallel) {
    auto const& image = globalCfg.targetImage;
    i32 width = image.getWidth();
    i32 height = image.getHeight();
    i32 size = width * height;
    PixelBounds frame{0, 0, width - 1, height - 1};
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
                rasterizeTriangle(canvas.data(), triangle, width, frame);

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
