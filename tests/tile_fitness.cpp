#include "CudaFitnessEngine.hpp"
#include "GlobalConfig.hpp"
#include "MTFitnessEngine.hpp"
#include "STFitnessEngine.hpp"
#include "TileFitness.hpp"
#include <cmath>
#include <cstdio>

using namespace genalgo;

namespace {

PixelBounds box(Triangle const& triangle) {
    return TriangleCoverage(triangle).bounds;
}

bool sameScores(std::vector<Individual> const& partial, std::vector<Individual> const& full) {
    for (std::size_t i = 0; i < partial.size(); ++i) {
        if (partial[i].getFitness() != full[i].getFitness() ||
            partial[i].getWeightedFitness() != full[i].getWeightedFitness()) {
            std::fprintf(stderr, "Candidate %zu: cached %.17g, full %.17g\n", i,
                         partial[i].getFitness(), full[i].getFitness());
            return false;
        }
    }
    return true;
}

} // namespace

int main(int argc, char* argv[]) {
    if (argc != 3 || !globalCfg.targetImage.load(argv[2]))
        return 1;
    std::string_view mode(argv[1]);
    std::unique_ptr<FitnessEngine> engine;
    if (mode == "ST")
        engine = std::make_unique<STFitnessEngine>();
    else if (mode == "MT")
        engine = std::make_unique<MTFitnessEngine>();
    else if (mode == "CUDA")
        engine = std::make_unique<CudaFitnessEngine>();
    else
        return 1;

    globalCfg.pruneCost = 50;
    i32 width = globalCfg.targetImage.getWidth();
    i32 height = globalCfg.targetImage.getHeight();
    TileBatch edits(width, height);
    Individual base;
    base.push_back({{0, 0}, {width - 1, 0}, {width - 1, height - 1}, {130, 70, 40, 255}});
    base.push_back({{-7, 3}, {12, 3}, {2, 14}, {255, 124, 68, 110}});
    base.push_back({{5, 0}, {20, 0}, {5, 21}, {15, 56, 70, 190}});
    base.push_back({{-100'000, -100'000}, {-90'000, -100'000}, {-95'000, -90'000}, {1, 2, 3, 120}});

    std::vector<Individual> reference{base};
    engine->evaluateTiled(reference);
    engine->keepTiles(0);

    // Moving a layer between two corners must leave the tiles between them untouched.
    auto moved = base;
    moved[1].a = {width - 12, height - 10};
    moved[1].b = {width + 5, height - 8};
    moved[1].c = {width - 6, height + 2};
    PixelChanges movedPixels(box(base[1]));
    movedPixels.add(box(moved[1]));
    movedPixels.add(box(base[1]));
    edits.add(movedPixels);
    if (edits.allJobs().size() != 2)
        return 1;

    Individual removed;
    removed.push_back(base[0]);
    removed.push_back(base[2]);
    removed.push_back(base[3]);
    edits.add(box(base[1]));

    auto recolored = base;
    recolored[2].color = {200, 44, 78, 255};
    edits.add(box(base[2]));

    auto transparent = base;
    transparent[3].color.a = 0;
    edits.add(box(base[3]));

    auto global = base;
    global[0].color = {70, 44, 78, 200};
    edits.add(PixelBounds{0, 0, width - 1, height - 1});

    std::vector<Individual> partial{moved, removed, recolored, transparent, global};
    auto full = partial;
    engine->evaluateTiled(partial, &edits);
    engine->keepTiles(0);
    engine->evaluateTiled(full);
    if (!sameScores(partial, full))
        return 1;

    // A full evaluation for a different drawing must leave the kept tile scores intact.
    Individual added = moved;
    added.push_back({{145, 270}, {164, 278}, {164, 300}, {3, 124, 255, 103}});
    edits.clear();
    edits.add(box(added[added.size() - 1]));
    partial = {added};
    full = partial;
    engine->evaluateTiled(partial, &edits);
    engine->evaluateTiled(full);
    if (!sameScores(partial, full))
        return 1;

    engine->evaluate(full);
    if (std::abs(partial[0].getFitness() - full[0].getFitness()) > 1e-11 * full[0].getFitness())
        return 1;
}
