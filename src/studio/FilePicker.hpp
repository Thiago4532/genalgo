#pragma once

#include <filesystem>
#include <optional>
#include <string>
#include <sys/types.h>
#include <vector>

namespace genalgo::studio {

class FilePicker {
public:
    struct Selection {
        std::vector<std::filesystem::path> files;
        bool failed = false;
    };

    FilePicker() = default;
    FilePicker(FilePicker const&) = delete;
    FilePicker& operator=(FilePicker const&) = delete;
    ~FilePicker();
    bool open();
    std::optional<Selection> poll();

private:
    void readPaths();

    pid_t child = -1;
    int reader = -1;
    std::string paths;
};

} // namespace genalgo::studio
