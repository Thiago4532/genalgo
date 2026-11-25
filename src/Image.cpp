#include "Image.hpp"

#include <SFML/Graphics.hpp>
#include <cstring>
#include <limits>
#include <stdexcept>

GA_NAMESPACE_BEGIN

static bool validSize(u32 width, u32 height) {
    return width && height && static_cast<u64>(width) * height <=
        std::numeric_limits<i32>::max() / 4;
}

Image::Image(u32 width, u32 height) {
    if (!validSize(width, height))
        throw std::invalid_argument("Unsupported image dimensions");
    this->width = width;
    this->height = height;
    data = std::make_unique<u8[]>(width * height * 4);
    weights = std::make_unique<f64[]>(width * height);
}

// Neighbor-difference-squared
void Image::computeWeights() {
    const i32 RADIUS = 5;

    auto sums = std::make_unique<f64[]>(width * height);
    f64 maxSum = 0.0;
    for (i32 y = 0; y < height; ++y) {
        for (i32 x = 0; x < width; ++x) {
            i64 total = 0;
            i32 numNeighbours = 0;
            for (i32 dy = -RADIUS; dy <= RADIUS; ++dy) {
                for (i32 dx = -RADIUS; dx <= RADIUS; ++dx) {
                    if (dx == 0 && dy == 0) continue;
                    auto [xN, yN] = std::make_pair(x + dx, y + dy);
                    if (xN < 0 || xN >= width || yN < 0 || yN >= height) continue;

                    ++numNeighbours;
                    i32 idxN = (yN * width + xN) * 4;
                    i32 idx = (y * width + x) * 4;
                    for (i32 i = 0; i < 4; ++i) {
                        i64 diff = data[idxN + i] - data[idx + i];
                        total += diff * diff;
                    }
                }
            }

            if (numNeighbours > 0) {
                f64 sum = 1.0 * total / (255 * 255 * numNeighbours);
                sums[y * width + x] = sum;
                if (sum > maxSum) {
                    maxSum = sum;
                }
            } else {
                sums[y * width + x] = 0.0;
            }
        }
    }

    // Uniform images use the unweighted error.
    for (i32 i = 0; i < width * height; ++i)
        weights[i] = maxSum > 0 ? 1.0 - sums[i] / maxSum : 0.0;
}

bool Image::load(std::string const& filename) {
    sf::Image image;
    if (!image.loadFromFile(filename))
        return false;

    auto size = image.getSize();
    if (!validSize(size.x, size.y))
        return false;

    auto pixels = std::make_unique<u8[]>(size.x * size.y * 4);
    auto newWeights = std::make_unique<f64[]>(size.x * size.y);
    std::memcpy(pixels.get(), image.getPixelsPtr(), size.x * size.y * 4);

    width = size.x;
    height = size.y;
    data = std::move(pixels);
    weights = std::move(newWeights);
    computeWeights();
    return true;
}

GA_NAMESPACE_END
