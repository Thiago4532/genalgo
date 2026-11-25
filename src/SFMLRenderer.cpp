#include "SFMLRenderer.hpp"
#include "GlobalConfig.hpp"

#include <algorithm>
#include <iostream>
#include <thread>
#include <SFML/Graphics.hpp>

GA_NAMESPACE_BEGIN

class SFMLRenderer::RendererImpl {
public:
    explicit RendererImpl(SFMLRenderer& self);
    ~RendererImpl();
private:
    void renderLoop();
    void drawIndividual(sf::RenderTexture& texture, float scale) const;
    bool takeSnapshot();

    SFMLRenderer& self;
    std::atomic<bool> flagExit{false};
    Snapshot current;
    i32 index = -1;
    std::thread renderThread;
};

SFMLRenderer::RendererImpl::RendererImpl(SFMLRenderer& self)
    : self(self), renderThread(&RendererImpl::renderLoop, this) {}

SFMLRenderer::RendererImpl::~RendererImpl() {
    flagExit.store(true, std::memory_order_relaxed);
    renderThread.join();
}

void SFMLRenderer::RendererImpl::renderLoop() {
    auto const& target = globalCfg.targetImage;
    auto width = target.getWidth();
    auto height = target.getHeight();
    sf::RenderWindow window(sf::VideoMode(width, height), "Genetic Algorithm - Best Individual",
                            sf::Style::Default & ~sf::Style::Resize);
    window.setVerticalSyncEnabled(true);
    sf::RenderTexture texture;
    sf::Image targetImage;
    targetImage.create(width, height, target.getData());
    sf::Texture targetTexture;
    if (!texture.create(width, height) || !targetTexture.loadFromImage(targetImage)) {
        std::cerr << "genalgo: Unable to create preview textures\n";
        self.renderExited.store(true, std::memory_order_relaxed);
        return;
    }

    sf::Sprite sprite(texture.getTexture());
    sf::Sprite targetSprite(targetTexture);
    i32 zoom = 1;
    float scale = 1;
    bool showOriginal = false;

    auto resize = [&]() {
        auto size = texture.getSize();
        window.setSize({size.x * (showOriginal ? 2u : 1u), size.y});
        window.setView(sf::View(sf::FloatRect(0, 0, window.getSize().x, window.getSize().y)));
        targetSprite.setPosition(size.x, 0);
        targetSprite.setScale(scale, scale);
    };

    auto updateZoom = [&](i32 requested) {
        float next = requested > 0 ? requested : 1.0f / (2.0f - requested);
        auto size = sf::Vector2u(std::max(1.0f, width * next), std::max(1.0f, height * next));
        auto limit = sf::Texture::getMaximumSize();
        if (size.x > limit || size.y > limit || !texture.create(size.x, size.y))
            return;
        zoom = requested;
        scale = next;
        sprite = sf::Sprite(texture.getTexture());
        resize();
    };

    drawIndividual(texture, scale);
    while (!flagExit.load(std::memory_order_relaxed) && window.isOpen()) {
        bool redraw = takeSnapshot();
        sf::Event event;
        while (window.pollEvent(event)) {
            if (event.type == sf::Event::Closed) {
                window.close();
                break;
            }
            if (event.type == sf::Event::Resized && event.size.width && event.size.height)
                window.setView(sf::View(sf::FloatRect(0, 0, event.size.width, event.size.height)));
            if (event.type != sf::Event::KeyPressed)
                continue;
            auto count = static_cast<i32>(current.population.getIndividuals().size());
            switch (event.key.code) {
            case sf::Keyboard::S:
                showOriginal = !showOriginal;
                resize();
                break;
            case sf::Keyboard::R:
                index = -1;
                window.setTitle("Genetic Algorithm - Best Individual");
                redraw = true;
                break;
            case sf::Keyboard::N:
            case sf::Keyboard::P:
                if (count > 0) {
                    if (event.key.code == sf::Keyboard::N)
                        index = (index + 1) % count;
                    else
                        index = index <= 0 ? count - 1 : index - 1;
                    window.setTitle("Genetic Algorithm - Individual #" + std::to_string(index));
                    redraw = true;
                }
                break;
            case sf::Keyboard::Up:
            case sf::Keyboard::Down:
                updateZoom(std::clamp(zoom + (event.key.code == sf::Keyboard::Up ? 1 : -1),
                                      std::min(0, 2 - std::max(width, height)), static_cast<i32>(sf::Texture::getMaximumSize())));
                redraw = true;
                break;
            default:
                break;
            }
        }
        if (!window.isOpen())
            break;
        if (redraw)
            drawIndividual(texture, scale);
        window.clear(sf::Color::Black);
        window.draw(sprite);
        if (showOriginal)
            window.draw(targetSprite);
        window.display();
    }
    self.renderExited.store(true, std::memory_order_relaxed);
}

bool SFMLRenderer::RendererImpl::takeSnapshot() {
    std::lock_guard lock(self.snapshotMutex);
    if (!self.pending)
        return false;
    current = std::move(*self.pending);
    self.pending.reset();
    if (index >= static_cast<i32>(current.population.getIndividuals().size()))
        index = -1;
    return true;
}

void SFMLRenderer::RendererImpl::drawIndividual(sf::RenderTexture& texture, float scale) const {
    auto const& individual = index == -1 ? current.best : current.population.getIndividuals()[index];
    sf::VertexArray vertices(sf::Triangles, individual.size() * 3);
    std::size_t vertex = 0;
    for (auto const& triangle : individual) {
        auto const& c = triangle.color;
        sf::Color color(c.r, c.g, c.b, c.a);
        for (auto position : {triangle.a, triangle.b, triangle.c}) {
            auto pixel = sf::Vector2f(position.x, position.y);
            vertices[vertex++] = sf::Vertex(scale * pixel, color);
        }
    }
    texture.clear(sf::Color::Black);
    texture.draw(vertices);
    texture.display();
}

SFMLRenderer::SFMLRenderer() : impl(std::make_unique<RendererImpl>(*this)) {}
SFMLRenderer::~SFMLRenderer() = default;

GA_NAMESPACE_END
