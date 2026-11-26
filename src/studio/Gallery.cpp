#include "Gallery.hpp"

#include <SFML/Graphics/Image.hpp>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace genalgo::studio {
namespace {

namespace fs = std::filesystem;

fs::path dataDirectory() {
    if (auto data = std::getenv("XDG_DATA_HOME"); data && *data)
        return fs::path(data) / "genalgo/gallery";
    if (auto home = std::getenv("HOME"); home && *home)
        return fs::path(home) / ".local/share/genalgo/gallery";
    throw std::runtime_error("Set HOME or XDG_DATA_HOME to store the image gallery");
}

std::optional<GalleryImage> readEntry(fs::path const& directory) {
    auto preview = directory / "preview.png";
    auto source = directory / "original";
    if (!fs::is_regular_file(preview) || !fs::is_directory(source))
        return {};
    for (auto const& file : fs::directory_iterator(source))
        if (file.is_regular_file())
            return GalleryImage{file.path(), preview};
    return {};
}

sf::Image downsample(sf::Image const& source) {
    constexpr unsigned maxEdge = 512;
    auto size = source.getSize();
    auto longest = std::max(size.x, size.y);
    if (longest <= maxEdge)
        return source;

    auto scale = [&](unsigned length) { return std::max(1L, std::lround(double(length) * maxEdge / longest)); };
    unsigned width = scale(size.x), height = scale(size.y);
    double stepX = double(size.x) / width, stepY = double(size.y) / height;
    sf::Image small;
    small.create(width, height);
    auto pixels = source.getPixelsPtr();
    auto byte = [](double value) { return sf::Uint8(std::clamp(std::lround(value), 0L, 255L)); };
    for (unsigned y = 0; y < height; ++y) {
        double top = y * stepY, bottom = std::min((y + 1) * stepY, double(size.y));
        for (unsigned x = 0; x < width; ++x) {
            double left = x * stepX, right = std::min((x + 1) * stepX, double(size.x));
            double r = 0, g = 0, b = 0, alpha = 0;
            for (unsigned sy = unsigned(top); sy < unsigned(std::ceil(bottom)); ++sy) {
                double wy = std::min(bottom, sy + 1.) - std::max(top, double(sy));
                for (unsigned sx = unsigned(left); sx < unsigned(std::ceil(right)); ++sx) {
                    double wx = std::min(right, sx + 1.) - std::max(left, double(sx));
                    auto pixel = pixels + 4 * (std::size_t(sy) * size.x + sx);
                    double weight = pixel[3] * wx * wy;
                    r += pixel[0] * weight;
                    g += pixel[1] * weight;
                    b += pixel[2] * weight;
                    alpha += weight;
                }
            }
            auto color = alpha > 0 ? sf::Color(byte(r / alpha), byte(g / alpha), byte(b / alpha),
                                              byte(alpha / ((right - left) * (bottom - top))))
                                   : sf::Color::Transparent;
            small.setPixel(x, y, color);
        }
    }
    return small;
}

GalleryImage importImage(fs::path const& root, fs::path const& source) {
    if (!fs::is_regular_file(source))
        throw std::runtime_error("Image file not found");
    std::ifstream file(source, std::ios::binary | std::ios::ate);
    auto length = file.tellg();
    if (length <= 0)
        throw std::runtime_error("Image file is empty or unreadable");
    std::vector<char> bytes(static_cast<std::size_t>(length));
    file.seekg(0);
    if (!file.read(bytes.data(), length))
        throw std::runtime_error("Could not read image");

    // A stable content key keeps repeated imports of the same file in one gallery entry.
    std::uint64_t hash = 14695981039346656037ULL;
    for (unsigned char byte : bytes)
        hash = (hash ^ byte) * 1099511628211ULL;
    std::ostringstream key;
    key << std::hex << hash << '-' << bytes.size();
    auto entry = root / key.str();
    if (auto existing = readEntry(entry))
        return std::move(*existing);

    sf::Image image;
    if (!image.loadFromMemory(bytes.data(), bytes.size()) || !image.getSize().x || !image.getSize().y)
        throw std::runtime_error("Unsupported or damaged image");

    fs::create_directories(root);
    fs::path staging;
    do {
        staging = root / (".import-" + std::to_string(std::random_device{}()));
    } while (!fs::create_directory(staging));

    try {
        fs::create_directory(staging / "original");
        auto name = source.filename();
        std::ofstream original(staging / "original" / name, std::ios::binary);
        original.write(bytes.data(), length);
        original.close();
        if (!original || !downsample(image).saveToFile((staging / "preview.png").string()))
            throw std::runtime_error("Could not save image to the gallery");

        std::error_code error;
        fs::rename(staging, entry, error);
        if (!error)
            return {entry / "original" / name, entry / "preview.png"};
        if (auto existing = readEntry(entry)) {
            fs::remove_all(staging, error);
            return std::move(*existing);
        }
        throw fs::filesystem_error("Could not save gallery entry", entry, error);
    } catch (...) {
        std::error_code ignored;
        fs::remove_all(staging, ignored);
        throw;
    }
}

} // namespace

Gallery::Gallery() : root(dataDirectory()), worker([this](std::stop_token stop) { work(stop); }) {}

std::vector<GalleryImage> Gallery::saved() const {
    std::vector<GalleryImage> images;
    if (!fs::is_directory(root))
        return images;
    for (auto const& directory : fs::directory_iterator(root)) {
        if (directory.path().filename().string().starts_with('.') || !directory.is_directory())
            continue;
        if (auto image = readEntry(directory.path()))
            images.push_back(std::move(*image));
    }
    std::ranges::sort(images, {}, [](GalleryImage const& image) { return image.original.filename(); });
    return images;
}

void Gallery::add(std::vector<fs::path> files) {
    if (files.empty())
        return;
    {
        std::lock_guard lock(mutex);
        for (auto& file : files)
            queued.push_back(std::move(file));
    }
    wake.notify_one();
}

std::vector<Gallery::Import> Gallery::takeImports() {
    std::lock_guard lock(mutex);
    return std::exchange(imports, {});
}

void Gallery::work(std::stop_token stop) {
    while (!stop.stop_requested()) {
        std::vector<fs::path> files;
        {
            std::unique_lock lock(mutex);
            if (!wake.wait(lock, stop, [this] { return !queued.empty(); }))
                return;
            files.swap(queued);
        }
        for (auto& file : files) {
            if (stop.stop_requested())
                return;
            std::optional<GalleryImage> result;
            try {
                result = importImage(root, file);
            } catch (std::exception const& error) {
                std::cerr << "genalgo: " << file << ": " << error.what() << '\n';
            }
            std::lock_guard lock(mutex);
            imports.push_back({std::move(result), std::move(file)});
        }
    }
}

} // namespace genalgo::studio
