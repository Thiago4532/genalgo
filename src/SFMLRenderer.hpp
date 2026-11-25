#ifndef GENALGO_SFMLRENDERER_HPP
#define GENALGO_SFMLRENDERER_HPP

#include "base.hpp"
#include "Population.hpp"
#include <atomic>
#include <memory>
#include <mutex>
#include <optional>

GA_NAMESPACE_BEGIN

class SFMLRenderer {
public:
    SFMLRenderer();
    ~SFMLRenderer(); 

    bool requestRender(Individual const& best, Population const& pop) {
        std::lock_guard lock(snapshotMutex);
        if (pending)
            return false;
        pending.emplace(Snapshot{best, pop});
        return true;
    }

    bool exited() const {
        return renderExited.load(std::memory_order_relaxed);
    }
private:
    struct Snapshot {
        Individual best;
        Population population;
    };

    std::atomic<bool> renderExited{false};
    std::mutex snapshotMutex;
    std::optional<Snapshot> pending;

    class RendererImpl;
    std::unique_ptr<RendererImpl> impl;
};

GA_NAMESPACE_END

#endif // GENALGO_SFMLRENDERER_HPP
