#pragma once

#include <condition_variable>
#include <filesystem>
#include <mutex>
#include <optional>
#include <thread>
#include <vector>

namespace genalgo::studio {

struct GalleryImage {
    std::filesystem::path original;
    std::filesystem::path preview;
};

class Gallery {
public:
    struct Import {
        std::optional<GalleryImage> image;
        std::filesystem::path source;
    };

    Gallery();

    std::vector<GalleryImage> saved() const;
    void add(std::vector<std::filesystem::path> files);
    std::vector<Import> takeImports();

private:
    void work(std::stop_token stop);

    std::filesystem::path root;
    std::mutex mutex;
    std::condition_variable_any wake;
    std::vector<std::filesystem::path> queued;
    std::vector<Import> imports;
    std::jthread worker;
};

} // namespace genalgo::studio
