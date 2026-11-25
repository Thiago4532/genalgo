#ifndef GENALGO_IMAGE_HPP
#define GENALGO_IMAGE_HPP

#include "base.hpp"
#include <memory>
#include <string>

GA_NAMESPACE_BEGIN

// Image RGBA
class Image {
public:
    Image() noexcept = default;
    
    // TODO: Implement a copy/move constructor
    Image(const Image& other) = delete;
    Image(Image&& other) = delete;
    Image& operator=(const Image& other) = delete;
    Image& operator=(Image&& other) = delete;

    Image(u32 width, u32 height);
    bool load(std::string const& filename);

    void computeWeights();

    i32 getWidth() const noexcept { return width; }
    i32 getHeight() const noexcept { return height; }

    u8* getData() noexcept { return data.get(); }
    u8 const* getData() const noexcept { return data.get(); }
    f64* getWeights() noexcept { return weights.get(); }
    f64 const* getWeights() const noexcept { return weights.get(); }
private:
    std::unique_ptr<u8[]> data;
    std::unique_ptr<f64[]> weights;

    i32 width = 0;
    i32 height = 0;
};

GA_NAMESPACE_END

#endif // GENALGO_IMAGE_HPP
