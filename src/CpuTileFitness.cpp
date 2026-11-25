#include "CpuFitnessEngine.hpp"

#include "GlobalConfig.hpp"
#include "TileFitness.hpp"
#include <array>
#include <cmath>
#include <numeric>
#include <omp.h>

GA_NAMESPACE_BEGIN

class CpuTileFitness {
public:
    explicit CpuTileFitness(Image const& image);

    void evaluate(std::vector<Individual>& drawings, TileBatch const* changes, bool parallel);
    void keep(std::size_t candidate);

private:
    struct Layer {
        TriangleCoverage coverage;
        Color color;
    };

    f64 scoreTile(Vec3d const* canvas, i32 stride, PixelBounds tile) const;

    i32 width, height;
    TileGrid grid;
    std::vector<Vec3d> target;
    f64 const* weights;
    std::vector<f64> reference;
    std::vector<f64> errors;
};

CpuTileFitness::CpuTileFitness(Image const& image)
    : width(image.getWidth()), height(image.getHeight()), grid(width, height),
      target(std::size_t(width) * height), weights(image.getWeights()) {
    for (std::size_t i = 0; i < target.size(); ++i) {
        auto pixel = image.getData() + 4 * i;
        f64 alpha = pixel[3] / 255.0;
        target[i] = {pixel[0] * alpha, pixel[1] * alpha, pixel[2] * alpha};
    }
}

f64 CpuTileFitness::scoreTile(Vec3d const* canvas, i32 stride, PixelBounds tile) const {
    f64 error = 0;
    for (i32 y = tile.top; y <= tile.bottom; ++y) {
        for (i32 x = tile.left; x <= tile.right; ++x) {
            i32 i = y * width + x;
            auto actual = canvas[(y - tile.top) * stride + x - tile.left];
            auto expected = target[i];
            f64 r = actual.x - expected.x;
            f64 g = actual.y - expected.y;
            f64 b = actual.z - expected.z;
            error += (r * r + g * g + b * b) * (1.0 + weights[i]);
        }
    }
    return error;
}

void CpuTileFitness::evaluate(std::vector<Individual>& drawings, TileBatch const* changes, bool parallel) {
    i32 tileCount = grid.size();
    i32 count = static_cast<i32>(drawings.size());
    errors.resize(std::size_t(tileCount) * count);
    i32 workers = parallel ? std::min(count, omp_get_max_threads()) : 1;
    Vec3d const black(0, 0, 0);
    PixelBounds const frame{0, 0, width - 1, height - 1};

    #pragma omp parallel if(workers > 1) num_threads(std::max(1, workers))
    {
        std::vector<Vec3d> frameCanvas;
        std::vector<Layer> layers;

        #pragma omp for
        for (i32 i = 0; i < count; ++i) {
            auto& drawing = drawings[i];
            auto* result = errors.data() + std::size_t(i) * tileCount;
            if (!changes || 3 * (changes->end(i) - changes->begin(i)) >= tileCount) {
                // Large changes are cheaper to rasterize in one pass over the layers.
                frameCanvas.assign(target.size(), black);
                for (auto const& triangle : drawing)
                    rasterizeTriangle(frameCanvas.data(), triangle, width, frame);
                for (i32 tile = 0; tile < tileCount; ++tile) {
                    auto box = grid.bounds(tile);
                    result[tile] = scoreTile(frameCanvas.data() + box.top * width + box.left, width, box);
                }
            } else {
                std::copy(reference.begin(), reference.end(), result);
                layers.clear();
                for (auto const& triangle : drawing)
                    if (triangle.color.a)
                        layers.push_back({TriangleCoverage(triangle), triangle.color});

                constexpr i32 side = TileGrid::side;
                std::array<Vec3d, side * side> tileCanvas;
                for (auto job = changes->begin(i); job != changes->end(i); ++job) {
                    auto box = grid.bounds(job->tile);
                    tileCanvas.fill(black);
                    for (auto const& layer : layers)
                        rasterizeTriangle(tileCanvas.data(), layer.coverage, layer.color, side, box, {box.left, box.top});
                    result[job->tile] = scoreTile(tileCanvas.data(), side, box);
                }
            }

            // Reduce the same tile array in the same order on both paths.
            drawing.setFitness(std::pow(std::accumulate(result, result + tileCount, 0.0), 0.7));
        }
    }
}

void CpuTileFitness::keep(std::size_t candidate) {
    auto first = errors.begin() + candidate * grid.size();
    reference.assign(first, first + grid.size());
}

CpuFitnessEngine::CpuFitnessEngine(bool parallel) : parallel(parallel) {}
CpuFitnessEngine::~CpuFitnessEngine() = default;

void CpuFitnessEngine::evaluateTilesImpl(std::vector<Individual>& individuals, TileBatch const* changes) {
    if (!tiled)
        tiled = std::make_unique<CpuTileFitness>(globalCfg.targetImage);
    tiled->evaluate(individuals, changes, parallel);
}

void CpuFitnessEngine::keepTilesImpl(std::size_t candidate, Individual const&) {
    tiled->keep(candidate);
}

GA_NAMESPACE_END
