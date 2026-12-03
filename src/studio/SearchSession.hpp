#pragma once

#include "Drawing.hpp"
#include "Studio.hpp"
#include <atomic>
#include <condition_variable>
#include <deque>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>

namespace genalgo::studio {

struct PaintSurface;

class SearchSession {
public:
    struct DrawingLimits {
        i32 count;
        u8 minimumOpacity = 1;
        bool appendOnly = false;
        std::optional<std::size_t> firstStroke;
    };

    struct Update {
        u64 revision;
        std::optional<Drawing> best; // Vertices relative to the target image.
        f32 aspect = 0;
        bool failed = false;
        bool reconfigured = false;
        bool appearanceOnly = false;
        std::optional<PaintEdit> edit;
        bool retouchComplete = false;
        std::size_t firstStroke = 0;
    };

    explicit SearchSession(EngineFactory createEngine, bool reuse = false, bool brush = false);
    ~SearchSession();

    void open(u64 revision, std::filesystem::path image, Drawing visible, f32 canvasAspect,
              DrawingLimits limits, bool reconfigured = false, std::shared_ptr<PaintSurface const> backdrop = {});
    void pace(bool pause, unsigned maxRoundsPerSecond, bool sequence);
    void setLayerReuse(bool reuse);
    void requestRetouch(u64 revision);
    void archive(u64 revision, std::size_t through);
    std::optional<Update> takeUpdate(bool readyForNext);

private:
    struct Target {
        u64 revision;
        std::filesystem::path image;
        Drawing visible;
        f32 canvasAspect;
        DrawingLimits limits;
        bool reconfigured;
        std::shared_ptr<PaintSurface const> backdrop;
    };

    void work(EngineFactory createEngine);
    void queueUpdate(Update update);

    std::mutex mutex;
    std::condition_variable wake;
    std::optional<Target> pending;
    std::optional<Update> urgent;
    std::deque<Update> updates;
    u64 requested = 0;
    bool stop = false;
    bool paused = false;
    unsigned speed = 0;
    bool sequence = false;
    bool retouchRequested = false;
    std::size_t archiveThrough = 0;
    const bool brush;
    std::atomic<bool> reuseLayers;
    std::thread worker;
};

} // namespace genalgo::studio
