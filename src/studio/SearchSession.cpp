#include "SearchSession.hpp"

#include "BufferedSearch.hpp"
#include "FitnessEngine.hpp"
#include "GlobalConfig.hpp"
#include "LayerFit.hpp"
#include "globalRNG.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace genalgo::studio {
namespace {

using Clock = std::chrono::steady_clock;

Individual makeSeed(Drawing const& visible, ImageFrame frame, Image const& image, u32& nextId, u8 minimumOpacity) {
    Individual result;
    result.reserve(visible.size());
    const auto width = image.getWidth();
    const auto height = image.getHeight();
    const auto coordinate = [](f32 normalized, i32 extent) {
        constexpr double limit = std::numeric_limits<i32>::max() / 4;
        return i32(std::lround(std::clamp(double(normalized) * extent - .5, -limit, limit)));
    };
    const auto vertex = [&](Point<f32> p) {
        auto relative = frame.toImage(p);
        return Point<i32>{coordinate(relative.x, width), coordinate(relative.y, height)};
    };
    const auto byte = [](f32 channel) { return u8(std::lround(std::clamp(channel, 0.f, 1.f) * 255)); };
    for (auto const& pose : visible) {
        if (!frame.overlaps(pose))
            continue;
        auto const& v = pose.vertices;
        auto const& c = pose.rgba;
        Color color{byte(c[0]), byte(c[1]), byte(c[2]), byte(c[3])};
        if (!color.a)
            continue;
        if (color.a < minimumOpacity) {
            // Start with the same premultiplied color when a visible layer gains opacity.
            auto promote = [&](u8 channel) { return u8(std::lround(f32(channel) * color.a / minimumOpacity)); };
            color = {promote(color.r), promote(color.g), promote(color.b), minimumOpacity};
        }
        result.push_back(Triangle{vertex(v[0]), vertex(v[1]), vertex(v[2]), color,
                                  pose.id ? pose.id : nextId++});
    }
    return result;
}

Individual fitBudget(Individual drawing, Image const& image, i32 limit) {
    if (drawing.size() <= limit)
        return drawing;

    auto deltas = layerRemovalDeltas(image, drawing);
    std::vector<i32> order(drawing.size());
    std::iota(order.begin(), order.end(), 0);
    // Keep the layers with the greatest estimated contribution, in their original paint order.
    auto firstKept = order.end() - limit;
    std::nth_element(order.begin(), firstKept, order.end(), [&](i32 a, i32 b) {
        return deltas[a] == deltas[b] ? a < b : deltas[a] < deltas[b];
    });
    std::sort(firstKept, order.end());
    Individual reduced;
    reduced.reserve(limit);
    for (auto kept = firstKept; kept != order.end(); ++kept)
        reduced.push_back(drawing[*kept]);
    return reduced;
}

Drawing present(Individual const& best, Image const& image) {
    Drawing drawing;
    drawing.reserve(best.size());
    const auto vertex = [&](Point<i32> p) {
        return Point<f32>{(p.x + .5f) / image.getWidth(), (p.y + .5f) / image.getHeight()};
    };
    for (auto const& triangle : best) {
        const auto c = triangle.color;
        drawing.push_back({{vertex(triangle.a), vertex(triangle.b), vertex(triangle.c)},
                           {c.r / 255.f, c.g / 255.f, c.b / 255.f, c.a / 255.f}, triangle.layerId});
    }
    return drawing;
}

f32 imageAspect() {
    auto const& image = globalCfg.targetImage;
    return f32(image.getWidth()) / image.getHeight();
}

struct Run {
    Individual best;
    BufferedState state;
    BufferedSearch search;
    i64 round = 0;
    unsigned stepsInBatch = 0;
    bool changed = false;
    Clock::time_point lastUpdate{};

    Run(Individual seed, SearchSession::DrawingLimits limits, u32& nextId, FitnessEngine& engine)
        : best(std::move(seed)),
          state(BufferedSearch::start(best, limits.triangles, true, /*refineFirst=*/true)),
          search(globalCfg.targetImage, state, globalCfg.greedyBatch.value_or(GlobalConfig::defaultGreedyBatch),
                 limits.triangles, globalCfg.pruneCost.value_or(0) != 0, SearchMode::greedyAdaptiveCached, &nextId,
                 limits.minimumOpacity) {
        // Score the visible seed against the new target before accepting an improvement.
        std::vector<Individual> candidates{best};
        engine.evaluateTiled(candidates);
        best = std::move(candidates.front());
    }

    bool canStep() const { return round == 0 || best.getWeightedFitness() != 0; }

    void step(FitnessEngine& engine) {
        auto previous = best.getWeightedFitness();
        auto count = best.size();
        ++round;
        if (previous != 0)
            search.step(best, engine, round);
        // Publish the evaluated seed even if it already matches the new target.
        changed |= round == 1 || previous != best.getWeightedFitness() || count != best.size();
    }
};

} // namespace

SearchSession::SearchSession(EngineFactory createEngine) : worker(&SearchSession::work, this, createEngine) {}

SearchSession::~SearchSession() {
    {
        std::lock_guard lock(mutex);
        stop = true;
    }
    wake.notify_one();
    worker.join();
}

void SearchSession::open(u64 revision, std::filesystem::path image, Drawing visible, f32 canvasAspect,
                         DrawingLimits limits, bool reconfigured) {
    {
        std::lock_guard lock(mutex);
        requested = revision;
        pending = Target{revision, std::move(image), std::move(visible), canvasAspect, limits, reconfigured};
        latest.reset();
    }
    wake.notify_one();
}

void SearchSession::pace(bool pause, unsigned maxRoundsPerSecond, unsigned batchSize) {
    {
        std::lock_guard lock(mutex);
        paused = pause;
        speed = maxRoundsPerSecond;
        stepsPerUpdate = batchSize;
    }
    wake.notify_one();
}

std::optional<SearchSession::Update> SearchSession::takeUpdate(bool animationFinished) {
    std::unique_lock lock(mutex);
    if (!latest || (stepsPerUpdate && !latest->failed && !latest->reconfigured && (paused || !animationFinished)))
        return {};
    auto result = std::exchange(latest, std::nullopt);
    bool wakeSearch = stepsPerUpdate || result->reconfigured;
    lock.unlock();
    if (wakeSearch)
        wake.notify_one();
    return result;
}

void SearchSession::work(EngineFactory createEngine) {
    using namespace std::chrono_literals;
    constexpr auto publishPeriod = 20ms;
    constexpr auto never = Clock::time_point::max();
    std::unique_ptr<Run> run;
    std::unique_ptr<FitnessEngine> engine;
    std::filesystem::path loadedImage;
    u32 nextId = 1;
    u64 revision = 0;
    Clock::time_point lastRound{};
    globalRNG.seed(globalCfg.seed);

    for (;;) {
        try {
            std::optional<Target> next;
            {
                std::unique_lock lock(mutex);
                if (stop)
                    return;
                if (pending) {
                    next = std::exchange(pending, std::nullopt);
                } else {
                    const auto now = Clock::now();
                    const bool buffered = stepsPerUpdate != 0;
                    auto nextUpdate = never;
                    auto nextRound = never;
                    if (run && (!latest || (!buffered && !latest->reconfigured))) {
                        if (buffered) {
                            if (run->stepsInBatch >= stepsPerUpdate || (!run->canStep() && run->changed))
                                nextUpdate = now;
                        } else {
                            run->stepsInBatch = 0;
                            if (run->changed)
                                nextUpdate = paused ? now : run->lastUpdate + publishPeriod;
                        }
                        if (!paused && run->canStep())
                            nextRound = speed ? lastRound + 1'000'000'000ns / speed : now;
                    }
                    if (now >= nextUpdate) {
                        // Even a batch with no improvement occupies the buffer until playback catches up.
                        std::optional<Drawing> best;
                        if (run->changed)
                            best = present(run->best, globalCfg.targetImage);
                        latest = Update{revision, std::move(best), imageAspect()};
                        run->lastUpdate = now;
                        run->changed = false;
                        run->stepsInBatch = 0;
                        continue;
                    }
                    if (now < nextRound) {
                        auto deadline = std::min(nextRound, nextUpdate);
                        if (deadline == never)
                            wake.wait(lock);
                        else
                            wake.wait_until(lock, deadline);
                        continue;
                    }
                    lastRound = now;
                    if (buffered)
                        ++run->stepsInBatch;
                }
            }

            if (next) {
                run.reset();
                revision = next->revision;
                const auto cancelled = [this, revision] {
                    std::lock_guard lock(mutex);
                    return stop || requested != revision;
                };
                if (next->image != loadedImage) {
                    Image image;
                    auto loaded = image.load(next->image.string(), cancelled);
                    if (cancelled())
                        continue;
                    if (!loaded)
                        throw std::runtime_error("Could not open " + next->image.string());
                    engine.reset();
                    globalCfg.targetImage.swap(image);
                    loadedImage = next->image;
                } else if (!next->reconfigured) {
                    engine.reset();
                }

                auto const& image = globalCfg.targetImage;
                auto aspect = imageAspect();
                auto frame = ImageFrame::fit(next->canvasAspect, aspect);
                auto seed = makeSeed(next->visible, frame, image, nextId, next->limits.minimumOpacity);
                seed = fitBudget(std::move(seed), image, next->limits.triangles);
                if (cancelled())
                    continue;
                if (!engine)
                    engine = createEngine();
                run = std::make_unique<Run>(std::move(seed), next->limits, nextId, *engine);
                lastRound = {};
                if (next->reconfigured) {
                    auto resized = present(run->best, image);
                    std::lock_guard lock(mutex);
                    if (revision == requested)
                        latest = Update{.revision = revision, .best = std::move(resized), .aspect = aspect,
                                        .reconfigured = true};
                }
            } else {
                run->step(*engine);
            }
        } catch (std::exception const& error) {
            std::cerr << "genalgo: " << error.what() << '\n';
            run.reset();
            engine.reset();
            std::lock_guard lock(mutex);
            if (revision == requested)
                latest = Update{.revision = revision, .best = std::nullopt, .failed = true};
        }
    }
}

} // namespace genalgo::studio
