#include "CudaFitnessEngine.hpp"
#include "GlobalConfig.hpp"
#include "LayerFit.hpp"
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

bool sameAdditionFits(FitnessEngine& engine, Individual const& reference, u8 minimumOpacity) {
    auto const& image = globalCfg.targetImage;
    i32 width = image.getWidth();
    i32 height = image.getHeight();
    PixelBounds frame{0, 0, width - 1, height - 1};
    std::vector<Vec3f> canvas(width * height, Vec3f(0, 0, 0));
    std::vector<Vec3f> target(canvas.size());
    for (auto const& triangle : reference)
        rasterizeTriangle(canvas.data(), triangle, width, frame);
    for (std::size_t i = 0; i < target.size(); ++i) {
        auto pixel = image.getData() + 4 * i;
        f32 alpha = pixel[3] / 255.0f;
        target[i] = {alpha * pixel[0], alpha * pixel[1], alpha * pixel[2]};
    }

    std::vector<Triangle> shapes;
    for (i32 i = 0; i < 768; ++i) {
        i32 x = (i * 37) % width;
        i32 y = (i * 19) % height;
        shapes.push_back({{x - 32, y}, {x + 16, y - 21}, {x + 4, y + 34}, {}});
    }
    shapes[0] = {{0, 0}, {0, 0}, {0, 0}, {}};
    if (!engine.prepareLayerAdditions(shapes.size(), minimumOpacity))
        return false;
    LayerFit host(image, target, canvas, reference, reference.size(), frame, minimumOpacity);
    std::vector<RgbaFit> fits;
    engine.submitLayerAdditions(shapes.data(), 256);
    engine.submitLayerAdditions(shapes.data() + 256, shapes.size() - 256);
    engine.collectLayerAdditions(fits);
    if (fits.size() != shapes.size())
        return false;
    for (std::size_t i = 0; i < shapes.size(); ++i) {
        auto expected = host.fit(shapes[i]);
        if (fits[i].color.a && fits[i].color.a < minimumOpacity) {
            std::fprintf(stderr, "Addition %zu: CUDA fit below the opacity floor\n", i);
            return false;
        }
        if (std::abs(fits[i].errorDelta - expected.errorDelta) > 1e-8 * std::max(1.0, std::abs(expected.errorDelta))) {
            std::fprintf(stderr, "Addition %zu: CUDA %.17g, CPU %.17g\n", i, fits[i].errorDelta, expected.errorDelta);
            return false;
        }
    }
    return true;
}

bool testTileEdits(FitnessEngine& engine, bool wide, bool testAdditions) {
    i32 width = globalCfg.targetImage.getWidth();
    i32 height = globalCfg.targetImage.getHeight();
    TileBatch edits(width, height);
    Individual base;
    base.push_back({{0, 0}, {width - 1, 0}, {width - 1, height - 1}, {130, 70, 40, 255}});
    base.push_back({{-7, 3}, {12, 3}, {2, 14}, {255, 124, 68, 110}});
    base.push_back({{5, 0}, {20, 0}, {5, 21}, {15, 56, 70, 190}});
    i32 far = wide ? -100'000 : -1'000;
    base.push_back({{far, far}, {far + 12, far}, {far + 3, far + 9}, {1, 2, 3, 120}});

    std::vector<Individual> reference{base};
    engine.evaluateTiled(reference);
    engine.keepTiles(0, base);
    if (testAdditions && (!sameAdditionFits(engine, base, 1) || !sameAdditionFits(engine, base, 210)))
        return false;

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
        return false;

    Individual removed;
    removed.push_back(base[0]);
    removed.push_back(base[3]);
    PixelChanges removedPixels(box(base[1]));
    removedPixels.add(box(base[2]));
    edits.add(removedPixels);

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
    engine.evaluateTiled(partial, &edits);
    engine.keepTiles(0, moved);
    engine.evaluateTiled(full);
    if (!sameScores(partial, full))
        return false;

    // A full evaluation for a different drawing must leave the kept tile scores intact.
    Individual added = moved;
    added.push_back({{145, 270}, {164, 278}, {164, 300}, {3, 124, 255, 103}});
    edits.clear();
    edits.add(box(added[added.size() - 1]));
    partial = {added};
    full = partial;
    engine.evaluateTiled(partial, &edits);
    engine.evaluateTiled(full);
    if (!sameScores(partial, full))
        return false;

    engine.evaluate(full);
    return std::abs(partial[0].getFitness() - full[0].getFitness()) <= 1e-11 * full[0].getFitness();
}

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
    return testTileEdits(*engine, false, mode == "CUDA") && testTileEdits(*engine, true, false) ? 0 : 1;
}
