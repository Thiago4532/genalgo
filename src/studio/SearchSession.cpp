#include "SearchSession.hpp"

#include "BufferedSearch.hpp"
#include "BrushSearch.hpp"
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
#include <unordered_map>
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

bool geometryChanged(Drawing const& from, Drawing const& to, ImageFrame frame) {
    constexpr f32 movement = .0035f;
    constexpr f32 minimumArea = .00001f;
    auto visible = [&](Pose const& pose) {
        auto const& [a, b, c] = pose.vertices;
        auto twiceArea = std::abs((b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x));
        return .5f * twiceArea * frame.width * frame.height * pose.rgba[3] >= minimumArea;
    };
    auto moved = [&](Pose const& a, Pose const& b) {
        return std::ranges::any_of(a.vertices, [&](auto p) {
            return std::ranges::none_of(b.vertices, [&](auto q) {
                auto dx = (p.x - q.x) * frame.width;
                auto dy = (p.y - q.y) * frame.height;
                return dx * dx + dy * dy < movement * movement;
            });
        });
    };

    std::unordered_map<u32, Pose const*> previous;
    previous.reserve(from.size());
    for (auto const& pose : from)
        previous.emplace(pose.id, &pose);
    for (auto const& pose : to) {
        auto found = previous.find(pose.id);
        if (found == previous.end()) {
            if (visible(pose))
                return true;
        } else {
            auto const& old = *found->second;
            if ((visible(old) || visible(pose)) && (moved(old, pose) || moved(pose, old)))
                return true;
            previous.erase(found);
        }
    }
    return std::ranges::any_of(previous, [&](auto const& entry) { return visible(*entry.second); });
}

struct Run {
    explicit Run(ImageFrame frame) : frame(frame) {}
    virtual ~Run() = default;
    virtual Drawing drawing() const = 0;
    virtual bool canStep(bool reuse) const = 0;
    virtual void step(bool reuse) = 0;
    virtual std::optional<PaintEdit> retouch() { return {}; }
    virtual std::size_t firstStroke() const { return 0; }
    virtual void archive(std::size_t) {}

    ImageFrame frame;
    std::optional<Drawing> waypoint;
    bool changed = false;
    Clock::time_point lastUpdate{};
    Clock::time_point lastCheck{};
};

struct TriangleRun final : Run {
    Individual best;
    BufferedState state;
    BufferedSearch search;
    FitnessEngine& engine;
    i64 round = 0;

    TriangleRun(Individual seed, ImageFrame frame, SearchSession::DrawingLimits limits, u32& nextId, FitnessEngine& engine)
        : Run(frame), best(std::move(seed)),
          state(BufferedSearch::start(best, limits.count, true, /*refineFirst=*/true)),
          search(globalCfg.targetImage, state, globalCfg.greedyBatch.value_or(GlobalConfig::defaultGreedyBatch),
                 limits.count, globalCfg.pruneCost.value_or(0) != 0, SearchMode::greedyAdaptiveCached, &nextId,
                 limits.minimumOpacity), engine(engine) {
        // Score the visible seed against the new target before accepting an improvement.
        std::vector<Individual> candidates{best};
        engine.evaluateTiled(candidates);
        best = std::move(candidates.front());
    }

    Drawing drawing() const override { return present(best, globalCfg.targetImage); }
    bool canStep(bool) const override { return round == 0 || best.getWeightedFitness() != 0; }

    void step(bool reuseLayers) override {
        auto previous = best.getWeightedFitness();
        auto count = best.size();
        ++round;
        if (previous != 0)
            search.step(best, engine, round, reuseLayers);
        // Publish a fresh seed even if it already matches, unless reconfiguration sent it.
        changed |= (round == 1 && !waypoint) || previous != best.getWeightedFitness() || count != best.size();
    }
};

struct BrushRun final : Run {
    BrushRun(Drawing const& seed, ImageFrame frame, SearchSession::DrawingLimits limits, u32& nextId,
             u32 seedValue, PaintSurface const* backdrop)
        : Run(frame), search(globalCfg.targetImage, seed, frame, limits.count, limits.minimumOpacity, nextId,
                             seedValue, limits.appendOnly, backdrop, limits.firstStroke) {}

    Drawing drawing() const override { return search.drawing(); }
    bool canStep(bool reuse) const override { return first || search.canStep(reuse); }
    std::optional<PaintEdit> retouch() override { return search.retouch(); }
    std::size_t firstStroke() const override { return search.firstStroke(); }
    void archive(std::size_t through) override { search.archive(through); }

    void step(bool reuse) override {
        changed |= search.canStep(reuse) && search.step(reuse);
        changed |= first && !waypoint;
        first = false;
    }

    BrushSearch search;
    bool first = true;
};

} // namespace

SearchSession::SearchSession(EngineFactory createEngine, bool reuse, bool brush)
    : brush(brush), reuseLayers(reuse), worker(&SearchSession::work, this, createEngine) {}

SearchSession::~SearchSession() {
    {
        std::lock_guard lock(mutex);
        stop = true;
    }
    wake.notify_one();
    worker.join();
}

void SearchSession::open(u64 revision, std::filesystem::path image, Drawing visible, f32 canvasAspect,
                         DrawingLimits limits, bool reconfigured, std::shared_ptr<PaintSurface const> backdrop) {
    {
        std::lock_guard lock(mutex);
        requested = revision;
        pending = Target{revision, std::move(image), std::move(visible), canvasAspect, limits, reconfigured, std::move(backdrop)};
        urgent.reset();
        updates.clear();
        retouchRequested = false;
        archiveThrough = 0;
    }
    wake.notify_one();
}

void SearchSession::pace(bool pause, unsigned maxRoundsPerSecond, bool useSequence) {
    {
        std::lock_guard lock(mutex);
        paused = pause;
        speed = maxRoundsPerSecond;
        sequence = useSequence;
        while (!sequence && updates.size() > 1)
            updates.pop_front();
    }
    wake.notify_one();
}

void SearchSession::setLayerReuse(bool reuse) {
    {
        std::lock_guard lock(mutex);
        reuseLayers.store(reuse, std::memory_order_relaxed);
    }
    wake.notify_one();
}

void SearchSession::requestRetouch(u64 revision) {
    {
        std::lock_guard lock(mutex);
        if (requested != revision)
            return;
        retouchRequested = true;
    }
    wake.notify_one();
}

void SearchSession::archive(u64 revision, std::size_t through) {
    {
        std::lock_guard lock(mutex);
        if (requested != revision)
            return;
        archiveThrough = std::max(archiveThrough, through);
    }
    wake.notify_one();
}

std::optional<SearchSession::Update> SearchSession::takeUpdate(bool readyForNext) {
    std::lock_guard lock(mutex);
    if (urgent)
        return std::exchange(urgent, std::nullopt);
    if (updates.empty() || (sequence && (paused || (!readyForNext && !updates.front().appearanceOnly))))
        return {};
    auto result = std::move(updates.front());
    updates.pop_front();
    return result;
}

void SearchSession::queueUpdate(Update update) {
    constexpr std::size_t sequenceLookahead = 32;
    if (!sequence) {
        updates.clear();
    } else if (!updates.empty()) {
        if (update.appearanceOnly || updates.back().appearanceOnly) {
            // Keep color updates with the pose they belong to.
            update.appearanceOnly = update.appearanceOnly && updates.back().appearanceOnly;
            updates.back() = std::move(update);
            return;
        }
        if (updates.size() == sequenceLookahead) {
            // Preserve the next pose and keep recent improvements as the search runs ahead.
            updates.erase(updates.begin() + 1);
        }
    }
    updates.push_back(std::move(update));
}

void SearchSession::work(EngineFactory createEngine) {
    using namespace std::chrono_literals;
    constexpr auto publishPeriod = 20ms;
    constexpr auto appearanceUpdatePeriod = 150ms;
    constexpr auto never = Clock::time_point::max();
    constexpr unsigned maxRetouchAttempts = 128;
    std::unique_ptr<Run> run;
    std::unique_ptr<FitnessEngine> engine;
    std::filesystem::path loadedImage;
    u32 nextId = 1;
    u64 revision = 0;
    Clock::time_point lastRound{};
    unsigned retouchAttempts = 0;
    globalRNG.seed(globalCfg.seed);

    for (;;) {
        try {
            std::optional<Target> next;
            bool doRetouch = false;
            {
                std::unique_lock lock(mutex);
                if (stop)
                    return;
                if (pending) {
                    next = std::exchange(pending, std::nullopt);
                } else {
                    if (run && archiveThrough) {
                        run->archive(archiveThrough);
                        archiveThrough = 0;
                    }
                    const auto now = Clock::now();
                    auto nextUpdate = never;
                    auto nextRound = never;
                    const bool canStep = run && (retouchRequested || run->canStep(reuseLayers.load(std::memory_order_relaxed)));
                    if (run) {
                        if (run->changed)
                            nextUpdate = paused || !canStep ? now :
                                std::max(run->lastUpdate, run->lastCheck) + publishPeriod;
                        if (!paused && canStep)
                            nextRound = speed ? lastRound + 1'000'000'000ns / speed : now;
                    }
                    if (now >= nextUpdate) {
                        auto best = run->drawing();
                        run->lastCheck = now;
                        // Fall back to a timed update so changes to color and small details still reach the canvas.
                        bool appearanceOnly = sequence && run->waypoint &&
                            !geometryChanged(*run->waypoint, best, run->frame);
                        if (appearanceOnly && !paused && canStep && now - run->lastUpdate < appearanceUpdatePeriod)
                            continue;
                        if (sequence && !appearanceOnly)
                            run->waypoint = best;
                        else if (!sequence)
                            run->waypoint.reset();
                        queueUpdate(Update{.revision = revision, .best = std::move(best), .aspect = imageAspect(),
                                           .appearanceOnly = appearanceOnly, .firstStroke = run->firstStroke()});
                        run->lastUpdate = now;
                        run->changed = false;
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
                    doRetouch = retouchRequested;
                }
            }

            if (next) {
                run.reset();
                retouchAttempts = 0;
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
                if (brush) {
                    run = std::make_unique<BrushRun>(next->visible, frame, next->limits, nextId,
                                                     globalCfg.seed + u32(revision), next->backdrop.get());
                } else {
                    auto seed = makeSeed(next->visible, frame, image, nextId, next->limits.minimumOpacity);
                    seed = fitBudget(std::move(seed), image, next->limits.count);
                    if (cancelled())
                        continue;
                    if (!engine)
                        engine = createEngine();
                    run = std::make_unique<TriangleRun>(std::move(seed), frame, next->limits, nextId, *engine);
                }
                lastRound = {};
                if (next->reconfigured) {
                    auto resized = run->drawing();
                    run->waypoint = resized;
                    run->lastUpdate = Clock::now();
                    std::lock_guard lock(mutex);
                    if (revision == requested)
                        urgent = Update{.revision = revision, .best = std::move(resized), .aspect = aspect,
                                        .reconfigured = true, .firstStroke = run->firstStroke()};
                }
            } else if (doRetouch) {
                auto edit = run->retouch();
                if (edit || ++retouchAttempts >= maxRetouchAttempts) {
                    retouchAttempts = 0;
                    std::lock_guard lock(mutex);
                    if (revision == requested && retouchRequested) {
                        retouchRequested = false;
                        urgent = Update{.revision = revision, .aspect = imageAspect(),
                                        .edit = std::move(edit), .retouchComplete = true};
                    }
                }
            } else {
                run->step(reuseLayers.load(std::memory_order_relaxed));
            }
        } catch (std::exception const& error) {
            std::cerr << "genalgo: " << error.what() << '\n';
            run.reset();
            engine.reset();
            std::lock_guard lock(mutex);
            if (revision == requested) {
                retouchRequested = false;
                updates.clear();
                urgent = Update{.revision = revision, .best = std::nullopt, .failed = true};
            }
        }
    }
}

} // namespace genalgo::studio
