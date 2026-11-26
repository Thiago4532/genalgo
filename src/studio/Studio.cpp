#include "Studio.hpp"

#include "Animation.hpp"
#include "FilePicker.hpp"
#include "Gallery.hpp"
#include "GlobalConfig.hpp"
#include "SearchSession.hpp"
#include "SignalHandler.hpp"
#include <SFML/Graphics.hpp>
#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <utility>

namespace genalgo::studio {
namespace {

using Rect = sf::FloatRect;
using XY = sf::Vector2f;

const sf::Color background(23, 25, 29);
const sf::Color sidebar(28, 31, 35);
const sf::Color stage(17, 19, 22);
const sf::Color button(36, 40, 45);
const sf::Color hovered(47, 53, 57);
const sf::Color line(54, 59, 63);
const sf::Color text(235, 239, 234);
const sf::Color muted(155, 166, 164);
const sf::Color accent(183, 225, 181);
const sf::Color accentText(23, 44, 29);
const sf::Color errorTone(252, 187, 156);

constexpr unsigned minWidth = 760, minHeight = 520;
constexpr unsigned defaultRoundsPerUpdate = 32;
constexpr i32 defaultTriangleSliderMax = 1000;
constexpr i32 defaultOpacityPercent = 20;
static_assert(defaultTriangleSliderMax <= GlobalConfig::maxSupportedTriangles);
constexpr std::size_t maxRoundDigits = std::numeric_limits<unsigned>::digits10 + 1;
constexpr f32 gap = 10;

struct Layout {
    f32 width, height;
    f32 side;
    Rect canvas, gallery, import, emptyImport, play, liveMode, sequenceMode;
    Rect roundsInput, fewerRounds, moreRounds;
    Rect full, search, unlimited, motion, triangles, opacity;

    explicit Layout(sf::Vector2u size) : width(size.x), height(size.y), side(std::clamp(width * .245f, 214.f, 316.f)) {
        f32 main = width - side;
        f32 edge = main < 650 ? 18.f : 26.f;
        canvas = {edge, 68, main - edge * 2, height - 170};
        play = {main - edge - 100, 15, 100, 36};
        liveMode = {play.left - 159, play.top, 59, play.height};
        sequenceMode = {liveMode.left + liveMode.width, play.top, 88, play.height};
        roundsInput = {liveMode.left - 119, 23, 82, 29};
        fewerRounds = {roundsInput.left - 25, roundsInput.top, 25, roundsInput.height};
        moreRounds = {roundsInput.left + roundsInput.width, roundsInput.top, 25, roundsInput.height};
        import = {main + 18, 63, side - 36, 38};
        emptyImport = {canvas.left + (canvas.width - 168) / 2, canvas.top + (canvas.height - 42) / 2, 168, 42};
        gallery = {main + 18, 120, side - 40, height - 275};

        f32 controls = height - 83;
        f32 sliderWidth = std::min(232.f, (main - 2 * edge - 183) / 2);
        search = {edge, controls, sliderWidth, 62};
        unlimited = {search.left + search.width - 78, controls - 2, 78, 24};
        motion = {edge + sliderWidth + 26, controls, sliderWidth, 62};
        full = {main - edge - 128, controls + 15, 128, 38};
        triangles = {main + 18, controls, side - 36, 62};
        opacity = {triangles.left, controls - 62, triangles.width, triangles.height};
    }

    f32 cardWidth() const { return (gallery.width - gap) / 2; }
    f32 cardHeight() const { return cardWidth() * .88f + 31; }
    Rect card(std::size_t index, f32 scroll) const {
        return {gallery.left + (index % 2) * (cardWidth() + gap),
                gallery.top + (index / 2) * (cardHeight() + gap) - scroll, cardWidth(), cardHeight()};
    }
    f32 maxScroll(std::size_t count) const {
        return std::max(0.f, ((count + 1) / 2) * (cardHeight() + gap) - gap - gallery.height);
    }
};

Rect inset(Rect r, f32 amount) {
    return {r.left + amount, r.top + amount, r.width - 2 * amount, r.height - 2 * amount};
}

Rect artworkArea(Layout const& layout) {
    return inset(layout.canvas, 23);
}

ImageFrame canvasFrame(Layout const& layout) {
    const auto scale = artworkArea(layout).height;
    return {layout.canvas.width / scale, layout.canvas.height / scale};
}

Rect fit(Rect rect, f32 aspect) {
    auto width = std::min(rect.width, rect.height * aspect);
    auto height = width / aspect;
    return {rect.left + (rect.width - width) / 2, rect.top + (rect.height - height) / 2, width, height};
}

void loadFont(sf::Font& font, bool bold) {
    constexpr char const* regular[] = {
        "/usr/share/fonts/noto/NotoSans-Regular.ttf",
        "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
        "/usr/share/fonts/TTF/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf"
    };
    constexpr char const* strong[] = {
        "/usr/share/fonts/noto/NotoSans-Bold.ttf",
        "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
        "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf"
    };
    for (auto path : bold ? strong : regular)
        if (std::filesystem::is_regular_file(path) && font.loadFromFile(path))
            return;
    if (bold) {
        loadFont(font, false);
        return;
    }
    throw std::runtime_error("GenAlgo Studio needs a system font such as Noto Sans or DejaVu Sans");
}

struct Card {
    GalleryImage image;
    std::unique_ptr<sf::Texture> texture;

    sf::Texture const& thumbnail() {
        if (!texture) {
            texture = std::make_unique<sf::Texture>();
            if (texture->loadFromFile(image.preview.string()))
                texture->setSmooth(true);
        }
        return *texture;
    }
};

class Window {
public:
    Window(char const* initialImage, EngineFactory createEngine);
    int loop();

private:
    enum class Slider { none, search, motion, triangles, opacity };

    void pump(Layout const& layout);
    void click(Layout const& layout, XY mouse);
    void dragSlider(Layout const& layout, f32 x);
    void applyDrawingDrag();
    void finishDrag();
    void setTriangleLimit(i32 value);
    void setMinOpacity(i32 percent);
    void finishRoundEdit(bool apply);
    void setRoundsPerUpdate(unsigned value);
    void setPace();
    void import();
    void collect();
    void select(std::size_t index, bool freezeDrawing = true);
    void placeDrawing(bool limitChanged = false);
    void notify(sf::String message);

    void paint(Layout const& layout);
    void paintCanvas(Layout const& layout);
    void paintGallery(Layout const& layout);
    void paintControls(Layout const& layout);
    void block(Rect r, sf::Color fill);
    void rounded(Rect r, f32 radius, sf::Color fill);
    void label(sf::String value, XY at, unsigned size, sf::Color color, bool bold = false);
    void centered(sf::String value, Rect r, unsigned size, sf::Color color, bool bold = false);
    void cardTitle(std::filesystem::path const& path, Rect r, sf::Color color);
    void importButton(Rect r);
    sf::View viewport(Rect pixels, Rect world) const;

    sf::RenderWindow window;
    sf::Font regular, heading;
    Gallery gallery;
    FilePicker picker;
    SearchSession session;
    Animation animation;
    std::vector<CanvasVertex> frame;
    sf::VertexArray mesh{sf::Triangles};
    std::vector<Card> cards;
    std::optional<std::filesystem::path> initial;
    std::optional<std::size_t> active;
    std::optional<Drawing> targetDrawing;
    u64 revision = 0;
    unsigned roundsPerUpdate = defaultRoundsPerUpdate;
    const i32 triangleSliderMax = std::max(defaultTriangleSliderMax, globalCfg.maxTriangles);
    i32 triangleLimit = globalCfg.maxTriangles, triangleSliderValue = triangleLimit;
    i32 opacityPercent = defaultOpacityPercent, opacitySliderValue = opacityPercent;
    i32 appliedOpacityPercent = opacityPercent;
    f32 targetAspect = 0, viewAspect = 1, scroll = 0;
    f32 searchSpeed = .56f, motionSpeed = .55f;
    bool fullImage = false, unlimited = true, paused = false, failed = false;
    bool buffered = false, animationFinished = true, editingRounds = false;
    bool triangleSliderFocused = false;
    std::string roundDraft;
    Slider dragging = Slider::none;
    sf::String notification;
    sf::Clock notificationAge;
    sf::Clock drawingUpdateAge;
};

Window::Window(char const* initialImage, EngineFactory createEngine)
    : session(createEngine), animation(globalCfg.maxTriangles) {
    loadFont(regular, false);
    loadFont(heading, true);
    auto desktop = sf::VideoMode::getDesktopMode();
    auto size = sf::VideoMode(std::clamp(desktop.width * 9 / 10, minWidth, 1280u),
                              std::clamp(desktop.height * 8 / 9, minHeight, 860u));
    window.create(size, "GenAlgo Studio", sf::Style::Default, sf::ContextSettings(0, 0, 4));
    window.setFramerateLimit(60);
    window.setKeyRepeatEnabled(false);
    try {
        for (auto& entry : gallery.saved())
            cards.push_back({std::move(entry), {}});
    } catch (std::exception const& error) {
        std::cerr << "genalgo: " << error.what() << '\n';
        notify("Could not open the gallery");
    }
    if (initialImage) {
        initial = initialImage;
        gallery.add({*initial});
    } else if (!cards.empty()) {
        select(0);
    }
}

int Window::loop() {
    sf::Clock tick;
    while (window.isOpen() && !SignalHandler::interrupted()) {
        pump(Layout(window.getSize()));
        if (!window.isOpen())
            break;
        Layout layout(window.getSize());
        auto area = artworkArea(layout);
        auto aspect = area.width / area.height;
        if (viewAspect != aspect) {
            viewAspect = aspect;
            placeDrawing();
        }
        collect();
        applyDrawingDrag();
        auto dt = std::min(.05f, tick.restart().asSeconds());
        animation.advance(dt, motionFrequency(motionSpeed));
        // Paint the completed drawing before collect can take the next one.
        if (buffered && !animationFinished)
            animationFinished = animation.finishIfSettled(1.f / area.height);
        paint(layout);
    }
    return 0;
}

void Window::pump(Layout const& layout) {
    sf::Event event;
    while (window.pollEvent(event)) {
        switch (event.type) {
        case sf::Event::Closed:
            window.close();
            return;
        case sf::Event::Resized: {
            sf::Vector2u size{std::max(minWidth, event.size.width), std::max(minHeight, event.size.height)};
            if (size.x != event.size.width || size.y != event.size.height)
                window.setSize(size);
            break;
        }
        case sf::Event::LostFocus:
            finishRoundEdit(true);
            finishDrag();
            triangleSliderFocused = false;
            break;
        case sf::Event::MouseButtonReleased:
            if (event.mouseButton.button == sf::Mouse::Left) {
                if (dragging == Slider::triangles || dragging == Slider::opacity)
                    dragSlider(layout, event.mouseButton.x);
                finishDrag();
            }
            break;
        case sf::Event::MouseButtonPressed:
            if (event.mouseButton.button == sf::Mouse::Left)
                click(layout, {f32(event.mouseButton.x), f32(event.mouseButton.y)});
            break;
        case sf::Event::MouseMoved:
            if (dragging != Slider::none)
                dragSlider(layout, event.mouseMove.x);
            break;
        case sf::Event::MouseWheelScrolled:
            if (event.mouseWheelScroll.wheel == sf::Mouse::VerticalWheel &&
                layout.gallery.contains(f32(event.mouseWheelScroll.x), f32(event.mouseWheelScroll.y)))
                scroll = std::clamp(scroll - event.mouseWheelScroll.delta * 68, 0.f, layout.maxScroll(cards.size()));
            break;
        case sf::Event::TextEntered:
            if (editingRounds && roundDraft.size() < maxRoundDigits &&
                event.text.unicode >= '0' && event.text.unicode <= '9')
                roundDraft.push_back(static_cast<char>(event.text.unicode));
            break;
        case sf::Event::KeyPressed:
            if (editingRounds) {
                if (event.key.code == sf::Keyboard::Enter || event.key.code == sf::Keyboard::Escape)
                    finishRoundEdit(event.key.code == sf::Keyboard::Enter);
                else if (event.key.code == sf::Keyboard::Backspace && !roundDraft.empty())
                    roundDraft.pop_back();
                else if (event.key.code == sf::Keyboard::A && event.key.control)
                    roundDraft.clear();
                break;
            }
            if (triangleSliderFocused && (event.key.code == sf::Keyboard::Left || event.key.code == sf::Keyboard::Right)) {
                setTriangleLimit(triangleSliderValue + (event.key.code == sf::Keyboard::Left ? -1 : 1));
                break;
            }
            if (event.key.code == sf::Keyboard::O && event.key.control)
                import();
            if (event.key.code == sf::Keyboard::Space && active) {
                paused = !paused;
                setPace();
            }
            break;
        default:
            break;
        }
    }
}

void Window::click(Layout const& layout, XY mouse) {
    triangleSliderFocused = active && layout.triangles.contains(mouse);
    if (triangleSliderFocused || (active && layout.opacity.contains(mouse))) {
        finishRoundEdit(true);
        dragging = triangleSliderFocused ? Slider::triangles : Slider::opacity;
        dragSlider(layout, mouse.x);
        return;
    }
    if (active && buffered && layout.roundsInput.contains(mouse)) {
        if (!editingRounds)
            roundDraft.clear();
        editingRounds = true;
        return;
    }
    finishRoundEdit(true);
    auto importRect = active || !cards.empty() ? layout.import : layout.emptyImport;
    if (importRect.contains(mouse)) {
        import();
    } else if (layout.gallery.contains(mouse)) {
        auto row = std::size_t((mouse.y - layout.gallery.top + scroll) / (layout.cardHeight() + gap));
        auto column = mouse.x >= layout.gallery.left + layout.cardWidth() + gap ? 1 : 0;
        auto index = row * 2 + column;
        if (index < cards.size() && layout.card(index, scroll).contains(mouse) && (active != index || failed))
            select(index);
    } else if (active) {
        if (layout.play.contains(mouse)) {
            paused = !paused;
            setPace();
        } else if (layout.liveMode.contains(mouse) || layout.sequenceMode.contains(mouse)) {
            buffered = layout.sequenceMode.contains(mouse);
            setPace();
        } else if (buffered && layout.fewerRounds.contains(mouse) && roundsPerUpdate > 1) {
            setRoundsPerUpdate(roundsPerUpdate - 1);
        } else if (buffered && layout.moreRounds.contains(mouse) &&
                   roundsPerUpdate < std::numeric_limits<unsigned>::max()) {
            setRoundsPerUpdate(roundsPerUpdate + 1);
        } else if (layout.full.contains(mouse)) {
            fullImage = !fullImage;
            select(*active);
        } else if (layout.unlimited.contains(mouse)) {
            unlimited = !unlimited;
            setPace();
        } else if (layout.search.contains(mouse) && mouse.y > layout.search.top + 25) {
            dragging = Slider::search;
            dragSlider(layout, mouse.x);
        } else if (layout.motion.contains(mouse) && mouse.y > layout.motion.top + 25) {
            dragging = Slider::motion;
            dragSlider(layout, mouse.x);
        }
    }
}

void Window::dragSlider(Layout const& layout, f32 x) {
    auto rect = layout.motion;
    switch (dragging) {
    case Slider::triangles: rect = layout.triangles; break;
    case Slider::opacity: rect = layout.opacity; break;
    case Slider::search: rect = layout.search; break;
    case Slider::motion: break;
    case Slider::none: return;
    }
    auto value = std::clamp((x - rect.left) / rect.width, 0.f, 1.f);
    if (dragging == Slider::triangles) {
        triangleSliderValue = 1 + i32(std::lround(value * (triangleSliderMax - 1)));
    } else if (dragging == Slider::opacity) {
        opacitySliderValue = i32(std::lround(100 * value));
    } else if (dragging == Slider::search) {
        searchSpeed = value;
        unlimited = false;
        setPace();
    } else {
        motionSpeed = value;
    }
}

void Window::applyDrawingDrag() {
    if (dragging != Slider::triangles && dragging != Slider::opacity)
        return;
    // Keep one change in flight while dragging so new pointer events cannot starve it.
    bool waiting = !failed &&
        (appliedOpacityPercent != opacityPercent || animation.capacity() != std::size_t(triangleLimit));
    if (waiting || drawingUpdateAge.getElapsedTime() < sf::milliseconds(60))
        return;
    if (dragging == Slider::triangles)
        setTriangleLimit(triangleSliderValue);
    else
        setMinOpacity(opacitySliderValue);
}

void Window::finishDrag() {
    auto slider = std::exchange(dragging, Slider::none);
    if (slider == Slider::triangles)
        setTriangleLimit(triangleSliderValue);
    else if (slider == Slider::opacity)
        setMinOpacity(opacitySliderValue);
}

void Window::setTriangleLimit(i32 value) {
    triangleSliderValue = std::clamp(value, 1, triangleSliderMax);
    if (triangleLimit != triangleSliderValue && active) {
        triangleLimit = triangleSliderValue;
        drawingUpdateAge.restart();
        select(*active, /*freezeDrawing=*/false);
    }
}

void Window::setMinOpacity(i32 percent) {
    opacitySliderValue = std::clamp(percent, 0, 100);
    if (opacityPercent != opacitySliderValue && active) {
        opacityPercent = opacitySliderValue;
        drawingUpdateAge.restart();
        select(*active, /*freezeDrawing=*/false);
    }
}

void Window::finishRoundEdit(bool apply) {
    if (!editingRounds)
        return;
    editingRounds = false;
    if (!apply || roundDraft.empty())
        return;
    unsigned value = 0;
    auto end = roundDraft.data() + roundDraft.size();
    auto parsed = std::from_chars(roundDraft.data(), end, value);
    if (parsed.ec == std::errc{} && parsed.ptr == end)
        setRoundsPerUpdate(std::max(value, 1u));
}

void Window::setRoundsPerUpdate(unsigned value) {
    if (roundsPerUpdate != value) {
        roundsPerUpdate = value;
        setPace();
    }
}

void Window::setPace() {
    auto roundsPerSecond = unlimited ? 0u : unsigned(std::lround(std::exp2(10.f * searchSpeed)));
    session.pace(paused, roundsPerSecond, buffered ? roundsPerUpdate : 0u);
}

void Window::import() {
    if (!picker.open())
        notify("File picker unavailable");
}

void Window::collect() {
    if (auto selected = picker.poll()) {
        if (selected->failed)
            notify("Could not open the file picker");
        gallery.add(std::move(selected->files));
    }
    for (auto& added : gallery.takeImports()) {
        auto first = initial == added.source;
        if (first)
            initial.reset();
        if (added.image) {
            auto exists = std::ranges::find(cards, added.image->preview, [](Card const& card) { return card.image.preview; });
            auto index = std::size_t(exists - cards.begin());
            if (exists == cards.end())
                cards.push_back({std::move(*added.image), {}});
            if (!active || first)
                select(index);
        } else {
            notify("Could not import image");
            if (first && !active && !cards.empty())
                select(0);
        }
    }
    if (auto update = session.takeUpdate(animationFinished); update && update->revision == revision) {
        failed = update->failed;
        if (failed) {
            notify("Could not start search for this image");
        } else if (update->best) {
            targetAspect = update->aspect;
            targetDrawing = std::move(update->best);
            if (update->reconfigured)
                appliedOpacityPercent = opacityPercent;
            placeDrawing(update->reconfigured && animation.capacity() != std::size_t(triangleLimit));
        }
    }
}

void Window::select(std::size_t index, bool freezeDrawing) {
    active = index;
    failed = false;
    targetDrawing.reset();
    if (freezeDrawing) {
        animation.hold();
        animationFinished = true;
    }
    Drawing visible;
    animation.capture(visible);

    Layout layout(window.getSize());
    auto canvas = canvasFrame(layout);
    std::erase_if(visible, [&](Pose const& pose) { return !canvas.overlaps(pose); });
    auto area = artworkArea(layout);
    viewAspect = area.width / area.height;
    auto const& card = cards[index];
    bool reconfigured = animation.capacity() != std::size_t(triangleLimit) || appliedOpacityPercent != opacityPercent;
    u8 minimumOpacity = std::max(1, (opacityPercent * 255 + 99) / 100);
    session.open(++revision, fullImage ? card.image.original : card.image.preview, std::move(visible), viewAspect,
                 {triangleLimit, minimumOpacity}, reconfigured);
}

void Window::placeDrawing(bool limitChanged) {
    if (!targetDrawing)
        return;
    auto placement = ImageFrame::fit(viewAspect, targetAspect);
    auto placed = *targetDrawing;
    for (auto& pose : placed)
        for (auto& vertex : pose.vertices)
            vertex = placement.toScene(vertex);
    if (limitChanged) {
        Layout layout(window.getSize());
        animation.setLimit(triangleLimit, placed, canvasFrame(layout), 1.f / artworkArea(layout).height);
    } else {
        animation.aim(placed);
    }
    animationFinished = false;
}

void Window::notify(sf::String message) {
    notification = std::move(message);
    notificationAge.restart();
}

void Window::block(Rect r, sf::Color fill) {
    sf::RectangleShape box({r.width, r.height});
    box.setPosition(r.left, r.top);
    box.setFillColor(fill);
    window.draw(box);
}

void Window::rounded(Rect r, f32 radius, sf::Color fill) {
    sf::ConvexShape shape(20);
    XY corners[] = {{r.left + r.width - radius, r.top + radius},
                    {r.left + r.width - radius, r.top + r.height - radius},
                    {r.left + radius, r.top + r.height - radius},
                    {r.left + radius, r.top + radius}};
    for (unsigned corner = 0; corner < 4; ++corner) {
        for (unsigned point = 0; point < 5; ++point) {
            auto angle = (f32(corner) - 1 + point / 4.f) * 1.57079633f;
            shape.setPoint(5 * corner + point, corners[corner] + radius * XY{std::cos(angle), std::sin(angle)});
        }
    }
    shape.setFillColor(fill);
    window.draw(shape);
}

void Window::label(sf::String value, XY at, unsigned size, sf::Color color, bool bold) {
    sf::Text glyphs(value, bold ? heading : regular, size);
    auto bounds = glyphs.getLocalBounds();
    glyphs.setPosition(std::round(at.x), std::round(at.y - bounds.top));
    glyphs.setFillColor(color);
    window.draw(glyphs);
}

void Window::centered(sf::String value, Rect r, unsigned size, sf::Color color, bool bold) {
    sf::Text glyphs(value, bold ? heading : regular, size);
    auto bounds = glyphs.getLocalBounds();
    glyphs.setPosition(std::round(r.left + (r.width - bounds.width) / 2 - bounds.left),
                       std::round(r.top + (r.height - bounds.height) / 2 - bounds.top));
    glyphs.setFillColor(color);
    window.draw(glyphs);
}

void Window::cardTitle(std::filesystem::path const& path, Rect r, sf::Color color) {
    auto filename = path.stem().string();
    auto name = sf::String::fromUtf8(filename.begin(), filename.end());
    sf::Text measure(name, regular, 12);
    if (measure.getLocalBounds().width > r.width - 16) {
        auto ellipsis = sf::String(static_cast<sf::Uint32>(0x2026));
        std::size_t length = name.getSize();
        do {
            name = name.substring(0, --length) + ellipsis;
            measure.setString(name);
        } while (length && measure.getLocalBounds().width > r.width - 16);
    }
    label(name, {r.left + 8, r.top + r.height - 19}, 12, color);
}

void Window::importButton(Rect r) {
    auto hot = r.contains(XY(sf::Mouse::getPosition(window)));
    rounded(r, 8, hot ? sf::Color(203, 239, 200) : accent);
    Rect words{r.left + 15, r.top, r.width, r.height};
    centered("Import images", words, 13, accentText, true);
    f32 crossX = r.left + r.width / 2 - 52, crossY = r.top + r.height / 2;
    block({crossX - 5, crossY - 1, 10, 2}, accentText);
    block({crossX - 1, crossY - 5, 2, 10}, accentText);
}

sf::View Window::viewport(Rect pixels, Rect world) const {
    auto size = window.getSize();
    sf::View view(world);
    view.setViewport({pixels.left / size.x, pixels.top / size.y, pixels.width / size.x, pixels.height / size.y});
    return view;
}

void Window::paintCanvas(Layout const& layout) {
    block(layout.canvas, sf::Color::Black);
    if (!active) {
        if (cards.empty())
            importButton(layout.emptyImport);
        return;
    }
    auto canvas = canvasFrame(layout);
    auto previous = window.getView();
    window.setView(viewport(layout.canvas, {-canvas.width / 2, -canvas.height / 2, canvas.width, canvas.height}));
    animation.captureVertices(frame);
    mesh.resize(frame.size());
    auto byte = [](f32 value) { return sf::Uint8(std::lround(255 * std::clamp(value, 0.f, 1.f))); };
    for (std::size_t i = 0; i < frame.size(); ++i) {
        auto const& [p, c] = frame[i];
        auto color = sf::Color(byte(c[0]), byte(c[1]), byte(c[2]), byte(c[3]));
        mesh[i] = sf::Vertex({p.x, p.y}, color);
    }
    window.draw(mesh);
    window.setView(previous);
}

void Window::paintGallery(Layout const& layout) {
    f32 left = layout.width - layout.side;
    block({left, 0, layout.side, layout.height}, sidebar);
    block({left, 0, 1, layout.height}, line);
    label("Gallery", {left + 18, 24}, 18, text, true);
    if (active || !cards.empty())
        importButton(layout.import);

    auto previous = window.getView();
    window.setView(viewport(layout.gallery, layout.gallery));
    auto mouse = XY(sf::Mouse::getPosition(window));
    auto maxScroll = layout.maxScroll(cards.size());
    scroll = std::min(scroll, maxScroll);
    auto first = 2 * std::size_t(scroll / (layout.cardHeight() + gap));
    for (auto i = first; i < cards.size(); ++i) {
        auto r = layout.card(i, scroll);
        if (r.top >= layout.gallery.top + layout.gallery.height)
            break;
        bool chosen = active == i;
        auto fill = r.contains(mouse) && layout.gallery.contains(mouse) ? hovered : button;
        rounded(r, 8, chosen ? accent : fill);
        if (chosen)
            rounded(inset(r, 1.5f), 7, sf::Color(38, 49, 44));
        Rect thumb{r.left + 4, r.top + 4, r.width - 8, r.height - 33};
        rounded(thumb, 4, stage);
        auto& texture = cards[i].thumbnail();
        if (auto size = texture.getSize(); size.x && size.y) {
            auto bounds = fit(inset(thumb, 2), f32(size.x) / size.y);
            sf::Sprite sprite(texture);
            sprite.setPosition(bounds.left, bounds.top);
            sprite.setScale(bounds.width / size.x, bounds.height / size.y);
            window.draw(sprite);
        }
        cardTitle(cards[i].image.original, r, chosen ? accent : text);
    }
    window.setView(previous);
    if (maxScroll > 0) {
        f32 length = std::max(22.f, layout.gallery.height * layout.gallery.height / (layout.gallery.height + maxScroll));
        rounded({layout.width - 9, layout.gallery.top + scroll / maxScroll * (layout.gallery.height - length), 3, length},
                1.5f, muted);
    }
}

void Window::paintControls(Layout const& layout) {
    if (!active)
        return;
    auto mouse = XY(sf::Mouse::getPosition(window));
    auto modes = layout.liveMode;
    modes.width += layout.sequenceMode.width;
    rounded(modes, 8, button);
    auto drawMode = [&](Rect r, char const* name, bool selected) {
        if (selected || r.contains(mouse))
            rounded(inset(r, 3), 6, selected ? accent : hovered);
        centered(name, r, 13, selected ? accentText : text, true);
    };
    drawMode(layout.liveMode, "Live", !buffered);
    drawMode(layout.sequenceMode, "Sequence", buffered);

    if (buffered) {
        auto input = layout.roundsInput;
        Rect stepper{layout.fewerRounds.left, input.top,
                     layout.fewerRounds.width + input.width + layout.moreRounds.width, input.height};
        centered("Rounds per update", {stepper.left, 5, stepper.width, 14}, 11, muted, true);
        rounded(stepper, 7, button);
        auto drawButton = [&](Rect r, char const* symbol, bool enabled) {
            if (enabled && r.contains(mouse))
                rounded(inset(r, 2), 5, hovered);
            centered(symbol, r, 14, enabled ? text : muted, true);
        };
        drawButton(layout.fewerRounds, "-", roundsPerUpdate > 1);
        drawButton(layout.moreRounds, "+", roundsPerUpdate < std::numeric_limits<unsigned>::max());
        auto field = inset(input, 2);
        rounded(field, 5, editingRounds ? accent : input.contains(mouse) ? hovered : background);
        if (editingRounds)
            rounded(inset(field, 1), 4, background);
        auto value = editingRounds && !roundDraft.empty() ? roundDraft : std::to_string(roundsPerUpdate);
        centered(value, input, 13, editingRounds && roundDraft.empty() ? muted : text, true);
    }

    auto play = layout.play;
    rounded(play, 8, play.contains(mouse) ? hovered : button);
    centered(paused ? "Resume" : "Pause", {play.left + 13, play.top, play.width, play.height}, 13, text, true);
    const f32 iconX = play.left + 13, iconY = play.top + 12;
    if (paused) {
        sf::Vertex symbol[] = {{{iconX, iconY}, accent}, {{iconX + 8, iconY + 6}, accent}, {{iconX, iconY + 12}, accent}};
        window.draw(symbol, 3, sf::Triangles);
    } else {
        block({iconX, iconY, 2.5f, 12}, accent);
        block({iconX + 5, iconY, 2.5f, 12}, accent);
    }

    auto slider = [&](Rect r, char const* name, f32 value, bool enabled) {
        label(name, {r.left, r.top + 6}, 13, text, true);
        f32 y = r.top + 40;
        rounded({r.left, y - 2, r.width, 4}, 2, line);
        if (enabled && value * r.width > 4)
            rounded({r.left, y - 2, value * r.width, 4}, 2, accent);
        sf::CircleShape handle(5, 24);
        handle.setPosition(r.left + r.width * value - 5, y - 5);
        handle.setFillColor(enabled ? accent : muted);
        window.draw(handle);
    };
    slider(layout.search, "Search speed", unlimited ? 1.f : searchSpeed, !unlimited);
    slider(layout.motion, "Motion speed", motionSpeed, true);
    auto opacity = layout.opacity;
    slider(opacity, "Min opacity", opacitySliderValue / 100.f, true);
    centered(std::to_string(opacitySliderValue) + "%", {opacity.left + opacity.width - 46, opacity.top, 46, 25},
             13, text, true);
    slider(layout.triangles, "Triangles", f32(triangleSliderValue - 1) / (triangleSliderMax - 1), true);
    auto r = layout.triangles;
    centered(std::to_string(triangleSliderValue), {r.left + r.width - 46, r.top, 46, 25}, 13,
             triangleSliderFocused ? accent : text, true);
    rounded(layout.unlimited, 6, unlimited ? accent : layout.unlimited.contains(mouse) ? hovered : button);
    centered("Unlimited", layout.unlimited, 11, unlimited ? accentText : muted, true);

    auto full = layout.full;
    rounded(full, 7, full.contains(mouse) ? hovered : button);
    label("Full image", {full.left + 10, full.top + 13}, 12, text);
    Rect toggle{full.left + full.width - 43, full.top + 11, 32, 16};
    rounded(toggle, 8, fullImage ? accent : line);
    sf::CircleShape dot(5, 24);
    dot.setPosition(toggle.left + (fullImage ? 19 : 3), toggle.top + 3);
    dot.setFillColor(fullImage ? accentText : muted);
    window.draw(dot);
}

void Window::paint(Layout const& layout) {
    window.setView(sf::View({0, 0, layout.width, layout.height}));
    window.clear(background);
    label("GenAlgo", {layout.canvas.left, 24}, 20, text, true);
    paintCanvas(layout);
    paintGallery(layout);
    paintControls(layout);
    if (!notification.isEmpty() && notificationAge.getElapsedTime().asSeconds() < 5) {
        sf::Text message(notification, regular, 13);
        auto width = message.getLocalBounds().width + 30;
        Rect r{layout.canvas.left + 14, layout.canvas.top + layout.canvas.height - 52, width, 38};
        rounded(r, 7, button);
        centered(notification, r, 13, errorTone);
    }
    window.display();
}

} // namespace

int run(char const* initialImage, EngineFactory createEngine) {
    if (auto display = std::getenv("DISPLAY"); !display || !*display)
        throw std::runtime_error("No X11 display is available for GenAlgo Studio");
    return Window(initialImage, createEngine).loop();
}

} // namespace genalgo::studio
