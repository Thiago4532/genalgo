#ifndef GENALGO_GREEDY_SEARCH_HPP
#define GENALGO_GREEDY_SEARCH_HPP

#include "Population.hpp"
#include "TriangleRasterizer.hpp"
#include <random>

GA_NAMESPACE_BEGIN

class Image;

class GreedySearch {
public:
    GreedySearch(Image const& image, Individual const& initial, u32 batchSize, u32 triangleLimit,
                 bool useGradient, bool allowPruning);

    void step(Individual& current, FitnessEngine& engine, i64 round);
    Population const& getCandidates() const { return proposals; }

private:
    void updateCanvas(Individual const& current, PixelBounds dirty);
    void computeResiduals();
    std::discrete_distribution<i32> pickResidualTiles();
    Triangle proposeTriangle(i32 tile, i32 triangleCount) const;
    template <typename Sample>
    void fitColor(Triangle& triangle, Sample sample) const;
    void proposeColorRefits(Individual const& current, i32 count);
    void proposePrunes(Individual const& current, i32 count);
    void proposeRebuilds(Individual const& current, std::discrete_distribution<i32>& picker,
                         i32 count, bool regional);
    void proposeGradientSteps(Individual const& current, i32 count);
    void refineTriangle(Triangle& triangle, bool atLimit) const;
    void addCandidate(Individual candidate, PixelBounds dirty, bool appended = false);

    struct Change {
        PixelBounds dirty;
        bool appended;
    };

    Image const& image;
    i32 width;
    i32 height;
    i32 tilesWide;
    PixelBounds frame;
    i32 batchSize;
    i32 triangleLimit;
    bool useGradient;
    bool allowPruning;
    std::vector<Vec3f> target;
    std::vector<Vec3f> canvas;
    std::vector<f64> tileErrors;
    PixelBounds residualDirty;
    Population proposals;
    std::vector<Change> changes;
};

GA_NAMESPACE_END

#endif
