#include "FitnessEngine.hpp"
#include "GlobalConfig.hpp"
#include "studio/Brush.hpp"
#include "studio/BrushSearch.hpp"
#include "studio/PaintPlayback.hpp"
#include "studio/SearchSession.hpp"
#include <algorithm>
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
    bool complete = false;
    std::vector<std::vector<Triangle>> seeds;
} probe;

class RecordingEngine final : public FitnessEngine {
public:
    explicit RecordingEngine(i32 solutionSize = 0) : solutionSize(solutionSize) {}

    const char* getEngineName() const noexcept override { return "RecordingEngine"; }

    bool prepareLayerAdditions(std::size_t, u8) override {
        std::lock_guard lock(probe.mutex);
        ++probe.rounds;
        probe.updated.notify_all();
        return false;
    }

private:
    bool firstEvaluation = true;
    i32 solutionSize;

    void evaluate_impl(std::vector<Individual>& drawings) override {
        bool complete = false;
        for (auto& drawing : drawings) {
            auto score = solutionSize ? std::max(0, solutionSize - drawing.size()) : 100;
            drawing.setFitness(score);
            complete |= score == 0;
        }
        if (complete) {
            std::lock_guard lock(probe.mutex);
            probe.complete = true;
            probe.updated.notify_all();
        }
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
constexpr i32 solutionSize = 48;
std::unique_ptr<FitnessEngine> makeGrowingEngine() { return std::make_unique<RecordingEngine>(solutionSize); }

void require(bool condition, char const* message) {
    if (!condition)
        throw std::runtime_error(message);
}

void expectContinuedThrough(unsigned rounds) {
    std::unique_lock lock(probe.mutex);
    require(probe.updated.wait_for(lock, 4s, [&] { return probe.rounds >= rounds; }),
            "Search stopped while playback was waiting");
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
    expectContinuedThrough(8);
    require(!session.takeUpdate(false), "The next pose interrupted the current motion");
    session.pace(true, 0, true);
    require(!session.takeUpdate(true), "A paused session consumed the next pose");
    session.pace(false, 0, true);
    require(receive(session, 1, true).best.has_value(), "The sequence did not receive its first drawing");
    expectContinuedThrough(16);
    require(!session.takeUpdate(true), "An unchanged drawing occupied the sequence buffer");

    session.pace(true, 0, true);
    Pose visible{{Point{-.2f, -.3f}, Point{.2f, -.25f}, Point{-.15f, .25f}}, {.8f, .2f, .1f, .8f}, 41};
    session.open(2, image, {visible}, 1.4f, {100});
    {
        std::unique_lock lock(probe.mutex);
        require(probe.updated.wait_for(lock, 4s, [] { return probe.seeds.size() == 2; }),
                "Switching to the new target did not start a search");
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

void exerciseLookahead(std::filesystem::path const& image) {
    globalCfg.greedyBatch = 4;
    probe.rounds = 0;
    probe.complete = false;
    SearchSession session(makeGrowingEngine);
    session.pace(false, 32, true);
    session.open(1, image, {}, 1.4f, {100});
    unsigned previousRounds;
    {
        std::unique_lock lock(probe.mutex);
        require(probe.updated.wait_for(lock, 6s, [] { return probe.complete; }),
                "The search stopped before it could find the final drawing behind the queue");
        previousRounds = probe.rounds;
    }
    require(!session.takeUpdate(false), "A queued pose interrupted the current motion");
    auto first = receive(session, 1, true);
    require(first.best && first.best->size() <= 1, "The queue discarded the pose it was about to play");
    auto count = first.best->size();
    unsigned delivered = 1;
    while (count < solutionSize) {
        require(delivered < 33, "The queue grew beyond its limit and one in-flight publication");
        auto update = receive(session, 1, true);
        require(update.best && update.best->size() > count, "Queued improvements were out of order");
        count = update.best->size();
        ++delivered;
    }
    require(delivered >= 24, "The sequence kept too few poses to play ahead");

    session.open(2, image, {}, 1.4f, {100});
    expectContinuedThrough(previousRounds + 8);
    Pose visible{{Point{-.2f, -.3f}, Point{.2f, -.25f}, Point{-.15f, .25f}}, {.8f, .2f, .1f, .8f}, 420};
    session.open(3, image, {visible}, 1.4f, {100});
    auto next = receive(session, 3, true);
    require(next.best && std::ranges::find(*next.best, visible.id, &Pose::id) != next.best->end(),
            "Switching targets did not seed the new sequence from the visible drawing");
}

void exerciseBrush(std::filesystem::path const& image) {
    SearchSession session(nullptr, false, true);
    constexpr i32 limit = 18;
    constexpr f32 canvasAspect = 1.4f;
    session.open(1, image, {}, canvasAspect, {limit});
    auto update = receive(session, 1, true);
    auto count = update.best->size();
    while (count < limit) {
        update = receive(session, 1, true);
        require(update.best && update.best->size() > count, "The brush search did not grow the painting");
        count = update.best->size();
    }
    require(count == limit, "The brush search exceeded the stroke budget");
    auto frame = ImageFrame::fit(canvasAspect, update.aspect);
    std::array<bool, brushTipCount> tips{};
    std::array<bool, brushTextureCount> textures{};
    f32 widest = 0.f, thinnest = 1.f;
    for (auto& mark : *update.best) {
        for (auto& p : mark.vertices)
            p = frame.toScene(p);
        BrushGeometry geometry(mark.vertices, mark.tip, mark.variant);
        tips[static_cast<std::size_t>(mark.tip)] = true;
        textures[brushTextureIndex(mark.tip, mark.variant)] = true;
        widest = std::max(widest, geometry.radius);
        thinnest = std::min(thinnest, geometry.radius);
        require(geometry.valid(),
                "The painting contained an invalid brush stroke");
    }
    require(std::ranges::all_of(tips, [](bool found) { return found; }) && widest > thinnest * 4.f,
            "The painting did not mix large strokes with thin, distinct brush tips");
    require(std::ranges::count(textures, true) > brushTipCount, "The painting did not vary brush textures");

    session.pace(true, 0, true);
    auto visible = std::move(*update.best);
    session.open(2, image, visible, canvasAspect, {9}, true);
    auto resized = receive(session, 2, false);
    require(resized.reconfigured && resized.best && resized.best->size() == 9,
            "The brush budget did not resize the visible painting while paused");
    require(std::ranges::all_of(*resized.best, [&](Pose const& mark) {
        return std::ranges::find(visible, mark.id, &Pose::id) != visible.end();
    }), "Resizing the painting replaced visible stroke identities");
}

void exerciseBrushLayers() {
    constexpr i32 side = 48;
    Image image(side, side);
    Pose under{{Point{6.f, 22.f}, Point{40.f, 22.f}, Point{23.f, 30.f}}, {.8f, .2f, .1f, .7f}, 11};
    Pose over{{Point{24.f, 6.f}, Point{24.f, 42.f}, Point{17.f, 24.f}}, {.1f, .4f, .9f, .85f}, 12, BrushTip::dab};
    BrushGeometry first(under.vertices, under.tip), second(over.vertices, over.tip);
    for (i32 y = 0; y < side; ++y) {
        for (i32 x = 0; x < side; ++x) {
            auto p = Point{f32(x), f32(y)};
            auto lower = first.sample(p), upper = second.sample(p);
            auto a = lower.alpha * under.rgba[3];
            auto b = upper.alpha * over.rgba[3];
            auto c = lower.pigment({under.rgba[0], under.rgba[1], under.rgba[2]});
            auto d = upper.pigment({over.rgba[0], over.rgba[1], over.rgba[2]});
            auto ink = c * a * (1.f - b) + d * b;
            auto pixel = image.getData() + 4 * (y * side + x);
            pixel[0] = u8(std::lround(255 * ink.x));
            pixel[1] = u8(std::lround(255 * ink.y));
            pixel[2] = u8(std::lround(255 * ink.z));
            pixel[3] = 255;
        }
    }
    auto pigment = under.rgba;
    under.rgba = {.1f, .7f, .6f, pigment[3]};
    Drawing seed{under, over};
    auto frame = ImageFrame::fit(1.f, 1.f);
    for (auto& mark : seed)
        for (auto& p : mark.vertices)
            p = frame.toScene({(p.x + .5f) / side, (p.y + .5f) / side});
    u32 nextId = 13;
    BrushSearch search(image, seed, frame, 2, 51, nextId, 173);
    require(search.step(true), "The covered stroke could not be refined");
    auto result = search.drawing();
    require(result.size() == 2 && result[0].id == under.id && result[1].id == over.id,
            "Refining a brush stroke reordered the paint layers");
    for (i32 channel = 0; channel < 3; ++channel) {
        auto value = result[0].rgba[channel] * result[0].rgba[3];
        require(std::abs(value - pigment[channel] * pigment[3]) < .025f,
                "Refining a brush stroke ignored the coverage of the upper layer");
    }
}

void expectMotionPresets(PaintPlayback const& initial, f32 seconds) {
    constexpr std::array presets{std::pair{.60f, 1.25f}, std::pair{.65f, 1.5f}, std::pair{.75f, 2.f},
                                 std::pair{.84f, 3.f}, std::pair{.92f, 4.f}, std::pair{1.f, 5.f}};
    auto expected = initial;
    expected.advance(seconds, .55f);
    for (auto [motion, rate] : presets) {
        auto actual = initial;
        actual.advance(seconds / rate, motion);
        require(expected.reveal() > 0.f && expected.reveal() < 1.f &&
                    std::abs(actual.reveal() - expected.reveal()) < 1e-5f,
                "The standard motion preset did not match its playback rate");
    }
}

void exercisePaintPlayback() {
    Pose first{{Point{-.32f, 0.f}, Point{.22f, 0.f}, Point{-.05f, .075f}}, {.9f, .2f, .2f, 1.f}, 1};
    Pose second = first;
    second.id = 2;
    second.rgba = {.15f, .25f, .9f, 1.f};
    for (auto& point : second.vertices)
        point.y += .25f;

    PaintPlayback paint;
    paint.aim({first});
    require(paint.cursor() && paint.cursor()->lifted && paint.reveal() == 0.f,
            "The brush placed paint before reaching its first stroke");
    expectMotionPresets(paint, .09f);
    paint.advance(.15f, .55f);
    auto reveal = paint.reveal();
    require(reveal > 0.f && reveal < 1.f && !paint.cursor()->lifted, "The brush skipped the visible sweep");
    paint.aim({first, second});
    require(paint.reveal() == reveal, "A search update restarted a stroke in progress");
    auto partial = paint.freeze({});
    require(partial && partial->sample({-.18f, 0.f}).x > .1f && partial->sample({.09f, 0.f}).x < .01f,
            "The frozen canvas did not preserve exactly the revealed portion of the stroke");

    paint.advance(1.f, .55f);
    first.vertices[0].x += .2f;
    paint.aim({first, second});
    require(paint.count() == 2 && paint.finished()[0].vertices[0].x == -.32f && !paint.cursor(),
            "A painted stroke changed after its brush lifted");
    auto finished = paint.freeze({});
    paint.reset();
    require(paint.count() == 0 && paint.freeze(finished) == finished && !paint.freeze({}),
            "Restarting the paint playback did not preserve the chosen canvas policy");

    Image target(16, 16);
    u32 nextId = 3;
    BrushSearch appendOnly(target, {first, second}, PaintSurface::frame, 2, 255, nextId, 173, true, finished.get());
    auto original = appendOnly.drawing();
    require(original.size() == 2 && !appendOnly.canStep(true) && !appendOnly.step(true),
            "An append-only painting tried to reuse a completed stroke at its limit");
    auto edit = appendOnly.retouch();
    require(edit && edit->from == 0 && edit->to == 0 && edit->stroke.id == first.id && appendOnly.drawing().size() == 2,
            "An explicit retouch did not improve the capped painting");
}

void exerciseRetouchPlayback() {
    Pose first{{Point{-.30f, 0.f}, Point{.26f, 0.f}, Point{-.02f, .08f}}, {.9f, .2f, .15f, 1.f}, 1};
    Pose second = first;
    second.id = 2;
    for (auto& point : second.vertices)
        point.y += .24f;
    Pose improved = first;
    improved.rgba = {.15f, .25f, .9f, 1.f};
    PaintPlayback paint;
    paint.reset({first, second});
    require(paint.beginRetouch({0, 1, improved}), "The retouch was not accepted by playback");
    require(paint.cursor()->lifted && paint.cursor()->eraser, "The eraser did not travel to the old stroke");
    expectMotionPresets(paint, .22f);
    paint.advance(.34f, .55f);
    std::vector<PaintMark> marks;
    paint.marks(marks);
    require(marks.size() == 2 && marks[0].backwards && marks[0].visible > 0.f && marks[0].visible < 1.f &&
                !paint.cursor()->lifted && paint.cursor()->eraser,
            "The original mark did not erase progressively");
    auto partial = paint.freeze({});
    require(partial && partial->sample({-.18f, 0.f}).x < .01f && partial->sample({.09f, 0.f}).x > .1f,
            "Freezing the canvas retained the wrong side of a partially erased mark");
    paint.advance(1.f, 1.f);
    paint.marks(marks);
    require(marks.size() == 1 && marks[0].stroke->id == second.id && paint.cursor()->lifted && !paint.cursor()->eraser,
            "The new stroke started before the erase finished");
    paint.advance(.25f, .55f);
    paint.marks(marks);
    require(marks.size() == 2 && marks.back().stroke->id == first.id && !marks.back().backwards && marks.back().visible < 1.f,
            "The new stroke did not repaint the selected layer progressively");
    paint.advance(1.f, 1.f);
    require(!paint.retouching() && paint.count() == 2 && paint.finished()[0].id == second.id &&
                paint.finished()[1].rgba == improved.rgba,
            "After retouching, the finished painting did not match the accepted edit");
}

void exerciseContinuousPaint(std::filesystem::path const& image) {
    constexpr std::size_t buffer = 12;
    SearchSession session(nullptr, false, true);
    session.open(1, image, {}, PaintSurface::frame.width, {buffer, 51, true, 0});
    auto waitForFullBuffer = [&](std::size_t offset) {
        for (;;) {
            auto update = receive(session, 1, true);
            if (update.firstStroke == offset && update.best && update.best->size() == buffer)
                return update;
        }
    };
    auto update = waitForFullBuffer(0);
    auto id = update.best->at(5).id;
    auto last = update.best->back().id;
    session.archive(1, 5);
    auto continued = waitForFullBuffer(5);
    require(continued.best->front().id == id && continued.best->back().id > last,
            "Continuous search lost queued strokes or stopped when it reached its buffer size");

    auto placement = ImageFrame::fit(PaintSurface::frame.width, update.aspect);
    for (auto& mark : *update.best)
        for (auto& point : mark.vertices)
            point = placement.toScene(point);
    PaintPlayback paint;
    paint.reset(*update.best);
    auto before = paint.freeze({});
    auto baked = paint.freezeCompleted({}, 5);
    require(paint.count() == buffer, "Preparing a canvas snapshot retired strokes before the snapshot was available");
    paint.retire(5);
    require(paint.count() == buffer - 5 && paint.finished().front().id == id && paint.freeze(baked)->pixels == before->pixels,
            "Archiving the first marks changed the drawing");

    PaintPlayback standard, fast;
    standard.aim(*update.best);
    fast.aim(std::move(*update.best));
    standard.advance(.35f, .55f);
    fast.advance(.35f, .55f, true);
    require(fast.count() > standard.count(), "Fast mode did not speed up the brush");
}

void exerciseEraser() {
    PaintSurface surface;
    surface.pixels.assign(PaintSurface::width * PaintSurface::height, Vec3f(1.f, 1.f, 1.f));
    std::array path{Point(.15f, .3f), Point(.6f, .3f), Point(.6f, .6f)};
    surface.erase(path, .04f);
    std::array dot{Point(.8f, .8f)};
    surface.erase(dot, .025f);
    auto sample = [&](Point<f32> uv) { return surface.sample(PaintSurface::frame.toScene(uv)).x; };
    require(sample({.2f, .3f}) == 0.f && sample({.6f, .5f}) == 0.f && sample({.8f, .8f}) == 0.f,
            "The eraser missed part of the path or a subsequent tap");
    require(sample({.35f, .45f}) == 1.f && sample({.75f, .3f}) == 1.f,
            "The eraser changed paint outside its path");
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 2)
        return 1;
    try {
        exercise(argv[1]);
        exerciseLookahead(argv[1]);
        exerciseBrush(argv[1]);
        exerciseBrushLayers();
        exercisePaintPlayback();
        exerciseRetouchPlayback();
        exerciseContinuousPaint(argv[1]);
        exerciseEraser();
    } catch (std::exception const& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
