#ifndef GENALGO_COLOR_REFIT_HPP
#define GENALGO_COLOR_REFIT_HPP

#include "base.hpp"

GA_NAMESPACE_BEGIN

class Image;
class Individual;

bool refitLayerColors(Individual& drawing, Image const& image);

GA_NAMESPACE_END

#endif
