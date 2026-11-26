#pragma once

#include "Drawing.hpp"
#include "Studio.hpp"
#include <condition_variable>
#include <filesystem>
#include <mutex>
#include <optional>
#include <thread>

namespace genalgo::studio {

class SearchSession {
public:
    struct Update {
        u64 revision;
        std::optional<Drawing> best; // Vertices relative to the target image.
        f32 aspect = 0;
        bool failed = false;
    };

    explicit SearchSession(EngineFactory createEngine);
    ~SearchSession();

    void open(u64 revision, std::filesystem::path image, Drawing visible, f32 canvasAspect);
    void pace(bool pause, unsigned maxRoundsPerSecond);
    std::optional<Update> takeUpdate();

private:
    struct Target {
        u64 revision;
        std::filesystem::path image;
        Drawing visible;
        f32 canvasAspect;
    };

    void work(EngineFactory createEngine);
    void publish(Update update);

    std::mutex mutex;
    std::condition_variable wake;
    std::optional<Target> pending;
    std::optional<Update> latest;
    u64 requested = 0;
    bool stop = false;
    bool paused = false;
    unsigned speed = 0;
    std::thread worker;
};

} // namespace genalgo::studio
