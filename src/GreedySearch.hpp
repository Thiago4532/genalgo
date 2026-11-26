#ifndef GENALGO_GREEDY_SEARCH_HPP
#define GENALGO_GREEDY_SEARCH_HPP

#include "Population.hpp"
#include "TileFitness.hpp"
#include <optional>
#include <random>

GA_NAMESPACE_BEGIN

class Image;

class GreedySearch {
public:
    enum class RemovalSearch { all, random, ranked };

    GreedySearch(Image const& image, Individual const& initial, u32 batchSize, u32 triangleLimit,
                 bool useGradient, bool allowPruning, bool cacheFitness = false, u32* nextLayerId = nullptr,
                 u8 minimumOpacity = 0);

    void step(Individual& current, FitnessEngine& engine, i64 round, bool reuseLayers = false);
    void grow(Individual& current, FitnessEngine& engine);
    void growFitted(Individual& current, FitnessEngine& engine);
    void polishLayers(Individual& current, FitnessEngine& engine);
    void openRegion(Individual& current);
    void removeBestLayer(Individual& current, FitnessEngine& engine, RemovalSearch mode);
    void refitAllColors(Individual& current, FitnessEngine& engine);
    void resetCanvas(Individual const& current);
    Population const& getCandidates() const { return proposals; }

private:
    void updateCanvas(Individual const& current, PixelBounds dirty);
    void computeResiduals();
    std::discrete_distribution<i32> pickResidualTiles();
    Triangle proposeTriangle(i32 tile, i32 triangleCount, bool elongated = false) const;
    Triangle proposeFromResidual(i32 tile, i32 triangleCount) const;
    template <typename Sample>
    void fitColor(Triangle& triangle, Sample sample) const;
    void proposeAddition(Individual const& current, std::discrete_distribution<i32>& picker, i32 trial);
    void proposeColorRefits(Individual const& current, i32 count);
    void proposePrunes(Individual const& current, i32 count);
    i32 pickLayerToReuse(Individual const& current) const;
    void proposeRebuilds(Individual const& current, std::discrete_distribution<i32>& picker,
                         i32 count, bool regional, std::optional<i32> reuse = {});
    void proposeGradientSteps(Individual const& current, i32 count);
    void refineTriangle(Triangle& triangle, bool atLimit) const;
    void addCandidate(Individual candidate, PixelChanges dirty, bool appended = false);
    void prepare(Individual& current, FitnessEngine& engine);
    void evaluateCandidates(FitnessEngine& engine);
    void acceptBestAddition(Individual& current, FitnessEngine& engine);
    void acceptScored(Individual& current, FitnessEngine& engine, std::size_t index);

    struct Change {
        PixelChanges dirty;
        bool appended;
    };
    void accept(Individual& current, Individual const& candidate, Change const& change);

    Image const& image;
    i32 width;
    i32 height;
    i32 tilesWide;
    PixelBounds frame;
    i32 batchSize;
    i32 triangleLimit;
    bool useGradient;
    bool allowPruning;
    u32* nextLayerId;
    u8 minimumOpacity;
    std::vector<Vec3f> target;
    std::vector<Vec3f> canvas;
    std::vector<f64> tileErrors;
    PixelBounds residualDirty;
    Population proposals;
    std::vector<Change> changes;
    std::optional<TileBatch> tileBatch;
    bool referenceValid = false;
};

GA_NAMESPACE_END

#endif
