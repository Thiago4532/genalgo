#include "Studio.hpp"
#include <stdexcept>

#if defined(__unix__)

#include "Animation.hpp"
#include "Brush.hpp"
#include "Gallery.hpp"
#include "GlobalConfig.hpp"
#include "JSONDeserializer.hpp"
#include "JSONSerializer.hpp"
#include "PaintPlayback.hpp"
#include "SearchSession.hpp"
#include "SignalHandler.hpp"
#include <SFML/Graphics/Image.hpp>
#include <algorithm>
#include <bit>
#include <charconv>
#include <chrono>
#include <cmath>
#include <future>
#include <iostream>
#include <poll.h>
#include <sstream>
#include <unordered_set>
#include <unistd.h>

namespace genalgo::studio {
namespace {

using Clock = std::chrono::steady_clock;
namespace fs = std::filesystem;

constexpr f32 canvasAspect = 4.f / 3.f;
constexpr ImageFrame canvas{canvasAspect, 1.f};
constexpr f32 pixelSize = 1.f / 720.f;
constexpr std::size_t archiveSize = 24;
constexpr i32 continuousBuffer = 64;
enum class Playback { live, sequence, paint };

u8 colorByte(f32 value) {
    return static_cast<u8>(std::lround(255 * std::clamp(value, 0.f, 1.f)));
}

std::vector<u8> encodeBackdrop(PaintSurface const& surface) {
    std::vector<u8> rgba;
    rgba.reserve(surface.pixels.size() * 4);
    for (auto rgb : surface.pixels)
        rgba.insert(rgba.end(), {colorByte(rgb.x), colorByte(rgb.y), colorByte(rgb.z), 255});
    sf::Image image;
    image.create(PaintSurface::width, PaintSurface::height, rgba.data());
    std::vector<u8> png;
    if (!image.saveToMemory(png, "png"))
        throw std::runtime_error("Could not preserve the painted canvas");
    return png;
}

void writeMark(std::string& frame, std::array<Point<f32>, 3> const& points,
               std::array<f32, 4> const& rgba, u8 style, u8 progress, bool backwards = false) {
    for (auto p : points) {
        frame.append(reinterpret_cast<char const*>(&p.x), sizeof(p.x));
        frame.append(reinterpret_cast<char const*>(&p.y), sizeof(p.y));
    }
    for (auto channel : rgba)
        frame.push_back(static_cast<char>(colorByte(channel)));
    frame.push_back(static_cast<char>(style));
    frame.push_back(static_cast<char>(progress));
    frame.push_back(static_cast<char>(backwards));
    frame.push_back('\0');
}

struct Command {
    std::string name, value;

    friend void deserialize(JSONDeserializerState& json, Command& command) {
        json.consume_object("name", command.name, "value", command.value);
    }

    int number(int minimum, int maximum) const {
        int result;
        auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), result);
        if (error != std::errc{} || end != value.data() + value.size() ||
            result < minimum || result > maximum)
            throw std::runtime_error("Invalid studio control value");
        return result;
    }

    std::pair<f32, std::vector<Point<f32>>> erasePath() const {
        std::string_view remaining(value);
        auto readNumber = [&](int minimum, int maximum) {
            auto comma = remaining.find(',');
            auto field = remaining.substr(0, comma);
            int number;
            auto [end, error] = std::from_chars(field.data(), field.data() + field.size(), number);
            if (error != std::errc{} || end != field.end() || number < minimum || number > maximum)
                throw std::runtime_error("Invalid eraser path");
            remaining.remove_prefix(comma == std::string_view::npos ? remaining.size() : comma + 1);
            return number / 1000.f;
        };
        auto radius = readNumber(8, 120);
        std::vector<Point<f32>> path;
        while (!remaining.empty() && path.size() < 180) {
            auto x = readNumber(0, 1000);
            auto y = readNumber(0, 1000);
            path.push_back({x, y});
        }
        if (path.empty() || !remaining.empty())
            throw std::runtime_error("Invalid eraser path");
        return {radius, std::move(path)};
    }
};

void sendPacket(char type, std::string_view bytes) {
    static_assert(std::endian::native == std::endian::little);
    auto length = static_cast<u32>(bytes.size());
    std::cout.write(reinterpret_cast<char const*>(&length), sizeof(length));
    std::cout.put(type);
    std::cout.write(bytes.data(), bytes.size());
    std::cout.flush();
}

class Worker {
public:
    Worker(char const* initialImage, EngineFactory createEngine)
        : animation(globalCfg.maxTriangles, true), session(createEngine, true, true), images(gallery.saved()) {
        std::string texture{char(brushMaskWidth), char(brushMaskHeight), char(brushTextureCount), char(2)};
        for (auto const& stamp : brushTextures())
            texture.append(reinterpret_cast<char const*>(stamp.data()), stamp.size());
        sendPacket('M', texture);
        if (initialImage)
            gallery.add({fs::path(initialImage)});
        else if (!images.empty())
            select(0);
        publishState();
    }

    int run() {
        using namespace std::chrono_literals;
        constexpr auto interval = 16667us;
        auto previous = Clock::now();
        while (!SignalHandler::interrupted() && std::cout && readCommands()) {
            collect();
            auto now = Clock::now();
            auto seconds = std::min(.05f, std::chrono::duration<f32>(now - previous).count());
            previous = now;
            if (playback == Playback::paint) {
                advancePaint(seconds);
            } else {
                animation.advance(seconds, motionFrequency(motion / 100.f), playback == Playback::sequence);
            }
            publishFrame();
            std::this_thread::sleep_until(now + interval);
        }
        return 0;
    }

private:
    struct Archive {
        u64 revision;
        std::shared_ptr<PaintSurface const> surface;
        std::future<std::vector<u8>> png;
    };

    bool finishArchive() {
        using namespace std::chrono_literals;
        if (!archive || archive->png.wait_for(0s) != std::future_status::ready)
            return false;
        auto ready = std::move(*archive);
        archive.reset();
        if (ready.revision != revision || eraser)
            return false;
        // Keep drawing these marks until the raster is ready to replace them in the same frame.
        publishBackdrop(std::move(ready.surface), ready.png.get());
        paint.retire(archiveSize);
        archived += archiveSize;
        session.archive(revision, archived);
        return true;
    }

    void advancePaint(f32 seconds) {
        auto wasRetouching = retouchPending || paint.retouching();
        auto changedBackdrop = finishArchive();
        if (!paused && !eraser) {
            paint.advance(seconds, motion / 100.f, fast);
            if (continuous && !archive && paint.count() >= archiveSize) {
                auto surface = paint.freezeCompleted(backdrop, archiveSize);
                archive.emplace(Archive{revision, surface, std::async(std::launch::async, [surface] {
                    return encodeBackdrop(*surface);
                })});
            }
            if (!continuous && !paint.painting() && !retouchPending && !retouchSettled && retouch && status == "running" &&
                paint.count() >= std::size_t(strokeLimit)) {
                retouchPending = true;
                session.requestRetouch(revision);
            }
        }
        auto count = archived + paint.count();
        if (changedBackdrop || (!continuous && acceptedCount != count) ||
            wasRetouching != (retouchPending || paint.retouching())) {
            acceptedCount = count;
            publishState();
        }
    }

    void select(std::size_t index) {
        setEraser(false);
        if (playback == Playback::paint)
            beginPaint(keepCanvas);
        else
            animation.hold();
        active = index;
        status = "loading";
        notice.clear();
        reopen();
    }

    void setBackdrop(std::shared_ptr<PaintSurface const> next) {
        if (next == backdrop)
            return;
        auto png = next ? encodeBackdrop(*next) : std::vector<u8>{};
        publishBackdrop(std::move(next), png);
    }

    void publishBackdrop(std::shared_ptr<PaintSurface const> next, std::span<u8 const> png) {
        backdrop = std::move(next);
        backdropId = backdrop ? ++backdropSerial : 0;
        std::string packet(reinterpret_cast<char const*>(&backdropId), sizeof(backdropId));
        if (!png.empty())
            packet.append(reinterpret_cast<char const*>(png.data()), png.size());
        sendPacket('C', packet);
    }

    void beginPaint(bool keep) {
        if (keep) {
            if (playback != Playback::paint) {
                Drawing visible;
                animation.capture(visible);
                paint.reset(std::move(visible));
            }
            setBackdrop(paint.freeze(backdrop));
        } else {
            setBackdrop({});
        }
        paint.reset();
        animation.reset();
        archived = acceptedCount = 0;
    }

    void setPace() { session.pace(paused || eraser, searchSpeed, playback == Playback::sequence); }

    void setEraser(bool next) {
        eraser = next;
        setPace();
    }

    void setContinuous(bool next) {
        if (continuous == next)
            return;
        continuous = next;
        if (playback == Playback::paint) {
            setEraser(false);
            beginPaint(true);
            status = "loading";
            reopen();
        }
    }

    void erase(Command const& cmd) {
        if (!eraser || !active || playback != Playback::paint)
            return;
        auto [radius, path] = cmd.erasePath();
        auto visible = paint.freeze(backdrop);
        auto edited = std::make_shared<PaintSurface>();
        if (visible)
            edited->pixels = visible->pixels;
        else
            edited->pixels.assign(PaintSurface::width * PaintSurface::height, Vec3f(0.f, 0.f, 0.f));
        edited->erase(path, radius);
        setBackdrop(std::move(edited));
        ++eraseEdits;
        archived = continuous ? archived + paint.count() : 0;
        paint.reset();
        acceptedCount = archived;
        reopen(true);
    }

    void setPlayback(Playback next) {
        if (playback == next)
            return;
        auto enteringPaint = next == Playback::paint;
        auto leavingPaint = playback == Playback::paint;
        if (enteringPaint) {
            beginPaint(keepCanvas);
        } else if (leavingPaint) {
            setEraser(false);
            if (continuous || paint.retouching()) {
                beginPaint(true);
            } else {
                auto visible = paint.committed();
                if (paint.reveal() > 0.f)
                    visible.push_back(*paint.painting());
                acceptedCount = visible.size();
                animation.reset(visible);
                paint.reset();
            }
        }
        playback = next;
        setPace();
        if (active && (enteringPaint || leavingPaint)) {
            status = "loading";
            reopen(true);
        }
    }

    void reopen(bool reconfigured = false) {
        if (!active)
            return;
        retouchPending = retouchSettled = false;
        Drawing visible;
        auto painting = playback == Playback::paint;
        if (painting) {
            visible = paint.committed();
            paint.reset(visible);
        } else {
            animation.capture(visible);
        }
        auto const& image = images[*active];
        auto minimum = static_cast<u8>(std::max(1, (opacity * 255 + 99) / 100));
        const auto streaming = painting && continuous;
        session.open(++revision, full ? image.original : image.preview, std::move(visible), canvasAspect,
                     {streaming ? continuousBuffer : strokeLimit, minimum, painting,
                      streaming ? std::optional(archived) : std::nullopt}, reconfigured, backdrop);
    }

    void command(Command const& cmd) {
        if (cmd.name == "upload") {
            fs::path file(cmd.value);
            uploads.insert(file);
            gallery.add({std::move(file)});
            return;
        }
        if (cmd.name == "select" && !images.empty()) {
            select(cmd.number(0, static_cast<int>(images.size() - 1)));
        } else if (cmd.name == "strokes") {
            auto next = cmd.number(1, sliderMax);
            if (strokeLimit != next) {
                strokeLimit = next;
                if (playback != Playback::paint || !continuous)
                    reopen(true);
            }
        } else if (cmd.name == "opacity") {
            auto next = cmd.number(0, 100);
            if (opacity != next) {
                opacity = next;
                reopen(true);
            }
        } else if (cmd.name == "full") {
            auto next = cmd.number(0, 1) != 0;
            if (full != next) {
                full = next;
                reopen(true);
            }
        } else if (cmd.name == "playback") {
            setPlayback(static_cast<Playback>(cmd.number(0, 2)));
        } else if (cmd.name == "sequence") {
            setPlayback(cmd.number(0, 1) ? Playback::sequence : Playback::live);
        } else if (cmd.name == "keepCanvas") {
            keepCanvas = cmd.number(0, 1);
        } else if (cmd.name == "retouch") {
            retouch = cmd.number(0, 1);
            retouchSettled = false;
            if (retouch)
                setContinuous(false);
            if (!retouch && retouchPending)
                reopen(true);
        } else if (cmd.name == "continuous") {
            setContinuous(cmd.number(0, 1));
        } else if (cmd.name == "fast") {
            fast = cmd.number(0, 1);
        } else if (cmd.name == "eraser" && active && playback == Playback::paint) {
            setEraser(cmd.number(0, 1));
        } else if (cmd.name == "erase") {
            erase(cmd);
        } else if (cmd.name == "restart" && active && playback == Playback::paint) {
            setEraser(false);
            beginPaint(false);
            paused = false;
            status = "loading";
            setPace();
            reopen();
        } else if (cmd.name == "pause" || cmd.name == "search") {
            if (cmd.name == "pause")
                paused = cmd.number(0, 1);
            if (cmd.name == "search")
                searchSpeed = cmd.number(0, 1024);
            setPace();
        } else if (cmd.name == "motion") {
            motion = cmd.number(0, 100);
        } else if (cmd.name == "reuse") {
            reuse = cmd.number(0, 1);
            session.setLayerReuse(reuse);
        }
        publishState();
    }

    bool readCommands() {
        pollfd input{STDIN_FILENO, POLLIN, 0};
        if (poll(&input, 1, 0) <= 0)
            return true;
        char bytes[4096];
        auto size = read(STDIN_FILENO, bytes, sizeof(bytes));
        if (size <= 0)
            return false;
        commands.append(bytes, size);
        std::size_t start = 0;
        for (auto end = commands.find('\n'); end != std::string::npos; end = commands.find('\n', start)) {
            try {
                std::istringstream line(commands.substr(start, end - start));
                Command next;
                json::deserialize(line, next);
                command(next);
            } catch (std::exception const& error) {
                std::cerr << "genalgo: " << error.what() << '\n';
            }
            start = end + 1;
        }
        commands.erase(0, start);
        return true;
    }

    void collect() {
        bool stateChanged = false;
        for (auto& imported : gallery.takeImports()) {
            if (uploads.erase(imported.source)) {
                std::error_code ignored;
                fs::remove(imported.source, ignored);
                fs::remove(imported.source.parent_path(), ignored);
            }
            if (imported.image) {
                auto found = std::ranges::find(images, imported.image->preview, &GalleryImage::preview);
                auto index = std::size_t(found - images.begin());
                if (found == images.end())
                    images.push_back(std::move(*imported.image));
                if (!active)
                    select(index);
            } else {
                notice = "Could not import " + imported.source.filename().string();
            }
            stateChanged = true;
        }

        auto update = session.takeUpdate(playback != Playback::sequence || animation.readyForNext(pixelSize));
        if (update && update->revision == revision) {
            if (update->failed) {
                status = "failed";
                notice = "Could not start the search";
                retouchPending = false;
                stateChanged = true;
            } else if (update->retouchComplete && playback == Playback::paint) {
                retouchPending = false;
                retouchSettled = !update->edit;
                if (update->edit) {
                    auto placement = ImageFrame::fit(canvasAspect, update->aspect);
                    for (auto& p : update->edit->stroke.vertices)
                        p = placement.toScene(p);
                    if (!paint.beginRetouch(std::move(*update->edit))) {
                        reopen(true);
                        retouchSettled = true;
                    }
                }
                stateChanged = true;
            } else if (update->best) {
                if (playback == Playback::paint && continuous) {
                    if (update->firstStroke > archived || archived - update->firstStroke > update->best->size())
                        return;
                    auto stale = archived - update->firstStroke;
                    update->best->erase(update->best->begin(), update->best->begin() + stale);
                }
                auto placement = ImageFrame::fit(canvasAspect, update->aspect);
                for (auto& pose : *update->best)
                    for (auto& vertex : pose.vertices)
                        vertex = placement.toScene(vertex);
                auto count = update->best->size();
                if (playback == Playback::paint) {
                    paint.aim(std::move(*update->best));
                    count = archived + paint.count();
                } else if (animation.capacity() != std::size_t(strokeLimit)) {
                    animation.setLimit(strokeLimit, *update->best, canvas, pixelSize);
                } else {
                    animation.aim(*update->best, !update->appearanceOnly);
                }
                stateChanged = stateChanged || status != "running" || count != acceptedCount;
                status = "running";
                acceptedCount = count;
            }
        }
        if (stateChanged)
            publishState();
    }

    void publishState() const {
        std::ostringstream stream;
        json::serialize(stream, [&](JSONSerializerState& json) {
            auto state = json.serialize_object();
            state.add("status", status).add("notice", std::string_view(notice))
                .add("active", active ? static_cast<i32>(*active) : -1).add("count", static_cast<u32>(acceptedCount))
                .add("strokes", strokeLimit).add("maxStrokes", sliderMax)
                .add("motion", motion).add("opacity", opacity).add("search", searchSpeed)
                .add("paused", int(paused)).add("sequence", int(playback == Playback::sequence)).add("full", int(full))
                .add("playback", static_cast<i32>(playback)).add("keepCanvas", int(keepCanvas)).add("backdrop", backdropId)
                .add("retouch", int(retouch)).add("retouching", int(retouchPending || paint.retouching()))
                .add("continuous", int(continuous)).add("fast", int(fast)).add("eraser", int(eraser))
                .add("eraseEdits", eraseEdits).add("canvasFrames", 1)
                .add("reuse", int(reuse))
                .add("images", [&](JSONSerializerState& json) {
                    auto list = json.serialize_array();
                    for (auto const& image : images) {
                        list.add([&](JSONSerializerState& json) {
                            auto name = image.original.filename().string();
                            auto path = image.preview.string();
                            json.serialize_object().add("name", std::string_view(name)).add("path", std::string_view(path));
                        });
                    }
                });
        });
        sendPacket('S', stream.str());
    }

    void publishFrame() {
        frame.assign(reinterpret_cast<char const*>(&backdropId), sizeof(backdropId));
        if (playback == Playback::paint) {
            paint.marks(marks);
            for (auto mark : marks) {
                auto const& pose = *mark.stroke;
                writeMark(frame, pose.vertices, pose.rgba, brushTextureIndex(pose.tip, pose.variant),
                          colorByte(1.f - mark.visible), mark.backwards);
            }
            if (auto cursor = eraser ? std::nullopt : paint.cursor()) {
                // The final record carries the brush tip and pen-up state instead of paint.
                writeMark(frame, {cursor->position, cursor->position + cursor->direction, Point(cursor->radius, 0.f)},
                          cursor->rgba, 255, static_cast<u8>(cursor->lifted), cursor->eraser);
            }
        } else {
            animation.captureVertices(vertices);
            for (std::size_t i = 0; i < vertices.size(); i += 3) {
                auto const& first = vertices[i];
                writeMark(frame, {first.position, vertices[i + 1].position, vertices[i + 2].position},
                          first.rgba, brushTextureIndex(first.tip, first.variant), 0);
            }
        }
        if (frame != sentFrame) {
            sendPacket('P', frame);
            frame.swap(sentFrame);
        }
    }

    Gallery gallery;
    Animation animation;
    PaintPlayback paint;
    SearchSession session;
    std::vector<GalleryImage> images;
    std::unordered_set<fs::path> uploads;
    std::optional<std::size_t> active;
    std::string_view status = "empty";
    std::string notice, commands, frame, sentFrame;
    std::vector<CanvasVertex> vertices;
    std::vector<PaintMark> marks;
    u64 revision = 0;
    std::shared_ptr<PaintSurface const> backdrop;
    std::optional<Archive> archive;
    u32 backdropSerial = 0, backdropId = 0;
    u32 eraseEdits = 0;
    std::size_t acceptedCount = 0, archived = 0;
    i32 strokeLimit = globalCfg.maxTriangles;
    i32 sliderMax = std::max(1000, strokeLimit);
    int motion = 55, opacity = 20;
    unsigned searchSpeed = 0;
    Playback playback = Playback::live;
    bool paused = false, full = false, keepCanvas = true;
    bool reuse = true;
    bool retouch = true, retouchPending = false, retouchSettled = false;
    bool continuous = false, fast = false, eraser = false;
};

} // namespace
} // namespace genalgo::studio

#endif

int genalgo::studio::runWebWorker(char const* initialImage, EngineFactory createEngine) {
#if defined(__unix__)
    return Worker(initialImage, createEngine).run();
#else
    throw std::runtime_error("The web studio worker requires a Unix host");
#endif
}
