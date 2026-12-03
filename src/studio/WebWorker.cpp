#include "Studio.hpp"
#include <stdexcept>

#if defined(__unix__)

#include "Animation.hpp"
#include "Brush.hpp"
#include "Gallery.hpp"
#include "GlobalConfig.hpp"
#include "JSONDeserializer.hpp"
#include "JSONSerializer.hpp"
#include "SearchSession.hpp"
#include "SignalHandler.hpp"
#include <algorithm>
#include <bit>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstring>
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
            animation.advance(seconds, motionFrequency(motion / 100.f), sequence);
            publishFrame();
            std::this_thread::sleep_until(now + interval);
        }
        return 0;
    }

private:
    void select(std::size_t index) {
        active = index;
        animation.hold();
        status = "loading";
        notice.clear();
        reopen();
    }

    void reopen(bool reconfigured = false) {
        if (!active)
            return;
        Drawing visible;
        animation.capture(visible);
        auto const& image = images[*active];
        auto minimum = static_cast<u8>(std::max(1, (opacity * 255 + 99) / 100));
        session.open(++revision, full ? image.original : image.preview, std::move(visible), canvasAspect,
                     {strokeLimit, minimum}, reconfigured);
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
                if (active)
                    select(*active);
            }
        } else if (cmd.name == "pause" || cmd.name == "sequence" || cmd.name == "search") {
            if (cmd.name == "pause")
                paused = cmd.number(0, 1);
            if (cmd.name == "sequence")
                sequence = cmd.number(0, 1);
            if (cmd.name == "search")
                searchSpeed = cmd.number(0, 1024);
            session.pace(paused, searchSpeed, sequence);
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

        auto update = session.takeUpdate(!sequence || animation.readyForNext(pixelSize));
        if (update && update->revision == revision) {
            if (update->failed) {
                status = "failed";
                notice = "Could not start the search";
                stateChanged = true;
            } else if (update->best) {
                auto placement = ImageFrame::fit(canvasAspect, update->aspect);
                for (auto& pose : *update->best)
                    for (auto& vertex : pose.vertices)
                        vertex = placement.toScene(vertex);
                if (animation.capacity() != std::size_t(strokeLimit))
                    animation.setLimit(strokeLimit, *update->best, canvas, pixelSize);
                else
                    animation.aim(*update->best, !update->appearanceOnly);
                auto count = update->best->size();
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
                .add("paused", int(paused)).add("sequence", int(sequence)).add("full", int(full))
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
        animation.captureVertices(vertices);
        // Each stroke has six float coordinates, RGBA, and a padded brush-tip index.
        constexpr auto strokeBytes = 6 * sizeof(f32) + 8;
        frame.resize(vertices.size() / 3 * strokeBytes);
        auto output = frame.data();
        for (std::size_t i = 0; i < vertices.size(); i += 3) {
            for (std::size_t j = i; j < i + 3; ++j) {
                auto p = vertices[j].position;
                std::memcpy(output, &p.x, sizeof(p.x));
                output += sizeof(p.x);
                std::memcpy(output, &p.y, sizeof(p.y));
                output += sizeof(p.y);
            }
            for (f32 channel : vertices[i].rgba)
                *output++ = static_cast<char>(std::lround(255 * std::clamp(channel, 0.f, 1.f)));
            *output++ = static_cast<char>(brushTextureIndex(vertices[i].tip, vertices[i].variant));
            std::fill_n(output, 3, '\0');
            output += 3;
        }
        if (frame != sentFrame) {
            sendPacket('F', frame);
            frame.swap(sentFrame);
        }
    }

    Gallery gallery;
    Animation animation;
    SearchSession session;
    std::vector<GalleryImage> images;
    std::unordered_set<fs::path> uploads;
    std::optional<std::size_t> active;
    std::string_view status = "empty";
    std::string notice, commands, frame, sentFrame;
    std::vector<CanvasVertex> vertices;
    u64 revision = 0;
    std::size_t acceptedCount = 0;
    i32 strokeLimit = globalCfg.maxTriangles;
    i32 sliderMax = std::max(1000, strokeLimit);
    int motion = 55, opacity = 20;
    unsigned searchSpeed = 0;
    bool paused = false, sequence = false, full = false;
    bool reuse = true;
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
