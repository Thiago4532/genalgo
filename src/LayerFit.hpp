#ifndef GENALGO_LAYER_FIT_HPP
#define GENALGO_LAYER_FIT_HPP

#include "LayerFitMath.hpp"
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
    using Result = RgbaFit;

    LayerFit(Image const& image, std::span<Vec3f const> target, std::span<Vec3f const> canvas,
             Individual const& drawing, i32 index, PixelBounds region, u8 minimumOpacity = 1);

    Result fit(Triangle const& triangle) const;
    f64 errorDelta(Triangle const& triangle) const;

private:
    LayerMoments sum(Triangle const& triangle) const;

    PixelBounds region;
    i32 stride;
    i32 columns;
    i32 rows;
    u8 minimumOpacity;
    std::unique_ptr<LayerMoments[]> prefixes;
};

std::vector<f64> layerRemovalDeltas(Image const& image, std::span<Vec3f const> target,
                                    std::span<Vec3f const> canvas, Individual const& drawing);
std::vector<f64> layerRemovalDeltas(Image const& image, Individual const& drawing);

struct LayerVisibility {
    f64 transmission = 0;
    i32 samples = 0;
};

std::vector<f64> layerRemovalDeltas(Image const& image, std::span<Vec3f const> target,
                                    std::span<Vec3f const> canvas, Individual const& drawing,
                                    std::span<LayerVisibility> visibility);

GA_NAMESPACE_END

#endif
