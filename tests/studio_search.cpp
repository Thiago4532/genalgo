#include "FitnessEngine.hpp"
#include "GlobalConfig.hpp"
#include "studio/SearchSession.hpp"
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <filesystem>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

using namespace genalgo;
using namespace genalgo::studio;
using namespace std::chrono_literals;

namespace {

struct Probe {
    std::mutex mutex;
    std::condition_variable updated;
    unsigned rounds = 0;
    std::vector<std::vector<Triangle>> seeds;
} probe;

class RecordingEngine final : public FitnessEngine {
public:
    const char* getEngineName() const noexcept override { return "RecordingEngine"; }

    bool prepareLayerAdditions(std::size_t, u8) override {
        std::lock_guard lock(probe.mutex);
        ++probe.rounds;
        probe.updated.notify_all();
        return false;
    }

private:
    bool firstEvaluation = true;

    void evaluate_impl(std::vector<Individual>& drawings) override {
        // A flat fitness lets the second batch exercise the no-improvement path.
        for (auto& drawing : drawings)
            drawing.setFitness(100);
    }

    void evaluateTilesImpl(std::vector<Individual>& drawings, TileBatch const*) override {
        if (firstEvaluation) {
            std::lock_guard lock(probe.mutex);
            auto const& seed = drawings.front();
            probe.seeds.emplace_back(seed.begin(), seed.end());
            firstEvaluation = false;
            probe.updated.notify_all();
        }
        evaluate_impl(drawings);
    }

    void keepTilesImpl(std::size_t, Individual const&) override {}
};

std::unique_ptr<FitnessEngine> makeEngine() { return std::make_unique<RecordingEngine>(); }

void require(bool condition, char const* message) {
    if (!condition)
        throw std::runtime_error(message);
}

void expectStoppedAfter(unsigned rounds) {
    std::unique_lock lock(probe.mutex);
    require(probe.updated.wait_for(lock, 4s, [&] { return probe.rounds >= rounds; }), "Search never filled the buffer");
    require(probe.rounds == rounds && !probe.updated.wait_for(lock, 80ms, [&] { return probe.rounds != rounds; }),
            "Search ran past a full buffer");
}

void expectContinuedThrough(unsigned rounds) {
    std::unique_lock lock(probe.mutex);
    require(probe.updated.wait_for(lock, 4s, [&] { return probe.rounds >= rounds; }),
            "Search stopped even though there was no new pose to play");
}

SearchSession::Update receive(SearchSession& session, u64 revision, bool animationFinished) {
    auto deadline = std::chrono::steady_clock::now() + 4s;
    while (std::chrono::steady_clock::now() < deadline) {
        if (auto update = session.takeUpdate(animationFinished)) {
            require(!update->failed && update->revision == revision, "Received a stale or failed search update");
            return std::move(*update);
        }
        std::this_thread::sleep_for(1ms);
    }
    throw std::runtime_error("Search did not deliver an update");
}

void exercise(std::filesystem::path const& image) {
    globalCfg.studio = true;
    globalCfg.seed = 173;
    globalCfg.greedyBatch = 1;
    globalCfg.loadConstants();

    SearchSession session(makeEngine);
    session.pace(false, 0, true);
    session.open(1, image, {}, 1.4f, {100});
    expectStoppedAfter(1);
    require(!session.takeUpdate(false), "The next pose interrupted the current motion");
    session.pace(true, 0, true);
    require(!session.takeUpdate(true), "A paused session consumed the next pose");
    session.pace(false, 0, true);
    require(receive(session, 1, true).best.has_value(), "The sequence did not receive its first drawing");
    expectContinuedThrough(8);
    require(!session.takeUpdate(true), "An unchanged drawing occupied the sequence buffer");

    session.pace(true, 0, true);
    Pose visible{{Point{-.2f, -.3f}, Point{.2f, -.25f}, Point{-.15f, .25f}}, {.8f, .2f, .1f, .8f}, 41};
    session.open(2, image, {visible}, 1.4f, {100});
    {
        std::unique_lock lock(probe.mutex);
        require(probe.updated.wait_for(lock, 4s, [] { return probe.seeds.size() == 2; }),
                "A full buffer blocked switching to the new target");
        auto const& seed = probe.seeds.back();
        require(seed.size() == 1 && seed.front().layerId == visible.id && seed.front().color.r == 204 &&
                    seed.front().a.x < seed.front().b.x && seed.front().a.y < seed.front().c.y,
                "The new target did not start from the visible drawing");
    }
    session.pace(false, 0, false);
    auto live = receive(session, 2, false);
    require(live.best && live.best->size() == 1 && live.best->front().id == visible.id,
            "Live mode did not publish the new target during an animation");

    session.pace(true, 0, true);
    auto other = visible;
    other.id = 42;
    other.rgba[0] = .1f;
    session.open(3, image, {visible, other}, 1.4f, {1}, true);
    auto reduced = receive(session, 3, false);
    require(reduced.reconfigured && reduced.best && reduced.best->size() == 1,
            "Lowering the budget did not publish a reduced drawing while paused");
    session.open(4, image, {visible}, 1.4f, {140}, true);
    auto raised = receive(session, 4, false);
    require(raised.reconfigured && raised.best && raised.best->size() == 1 && raised.best->front().id == visible.id,
            "Raising the budget lost the current drawing");
    session.open(5, image, {visible}, 1.4f, {140, 230}, true);
    auto opaque = receive(session, 5, false);
    require(opaque.reconfigured && opaque.best && opaque.best->size() == 1 &&
                std::abs(opaque.best->front().rgba[3] - 230 / 255.f) < .0001f,
            "Raising the opacity floor did not refit the visible drawing while paused");
    std::lock_guard lock(probe.mutex);
    require(probe.seeds.size() == 2, "Changing the drawing limits rebuilt the engine for the same image");
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 2)
        return 1;
    try {
        exercise(argv[1]);
    } catch (std::exception const& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
