#ifndef GENALGO_GREEDY_SEARCH_HPP
#define GENALGO_GREEDY_SEARCH_HPP

#include "Population.hpp"
#include "TriangleRasterizer.hpp"
#include <random>

GA_NAMESPACE_BEGIN

class Image;

class GreedySearch {
public:
    GreedySearch(Image const& image, Individual const& initial, u32 batchSize, u32 triangleLimit);

    void step(Individual& current, FitnessEngine& engine);
    Population const& getCandidates() const { return proposals; }

private:
    void updateCanvas(Individual const& current, PixelBounds dirty);
    void computeResiduals();
    Triangle proposeTriangle(std::discrete_distribution<i32>& tilePicker, i32 triangleCount) const;
    void fitColor(Triangle& triangle) const;
    void refineTriangle(Triangle& triangle) const;

    Image const& image;
    i32 width;
    i32 height;
    i32 tilesWide;
    PixelBounds frame;
    i32 batchSize;
    i32 triangleLimit;
    std::vector<Vec3f> target;
    std::vector<Vec3f> canvas;
    std::vector<f64> tileErrors;
    Population proposals;
    std::vector<i32> editedIndices;
};

GA_NAMESPACE_END

#endif
