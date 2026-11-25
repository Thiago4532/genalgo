#ifndef GENALGO_LAYER_FIT_HPP
#define GENALGO_LAYER_FIT_HPP

#include "TriangleRasterizer.hpp"
#include <array>
#include <memory>
#include <span>
#include <vector>

GA_NAMESPACE_BEGIN

class Image;
class Individual;

// The other layers stay fixed while we search for one triangle's geometry and RGBA.
class LayerFit {
public:
    struct Result {
        Color color;
        f64 errorDelta;
    };

    LayerFit(Image const& image, std::span<Vec3f const> target, std::span<Vec3f const> canvas,
             Individual const& drawing, i32 index, PixelBounds region);

    Result fit(Triangle const& triangle) const;
    f64 errorDelta(Triangle const& triangle) const;

private:
    struct Moments {
        std::array<f64, 3> lower, residual;
        f64 squareTransmission;
        f64 squareLower;
        f64 mixed;

        f64 errorDelta(Color color) const;
        f64 opacityDerivative(f64 alpha) const;
        Result fit() const;
    };

    Moments sum(Triangle const& triangle) const;

    PixelBounds region;
    i32 stride;
    i32 columns;
    i32 rows;
    std::unique_ptr<Moments[]> prefixes;
};

std::vector<f64> layerRemovalDeltas(Image const& image, std::span<Vec3f const> target,
                                    std::span<Vec3f const> canvas, Individual const& drawing);

GA_NAMESPACE_END

#endif
