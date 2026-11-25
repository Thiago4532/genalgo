#ifndef GENALGO_TILE_FITNESS_HPP
#define GENALGO_TILE_FITNESS_HPP

#include "TriangleRasterizer.hpp"
#include <algorithm>
#include <array>
#include <vector>

GA_NAMESPACE_BEGIN

class PixelChanges {
public:
    PixelChanges() = default;
    PixelChanges(PixelBounds bounds) { add(bounds); }

    void add(PixelBounds bounds) {
        if (bounds.empty())
            return;
        if (count == regions.size()) {
            // The enclosing rectangle is a safe fallback for larger edits.
            regions[0] = extent().unite(bounds);
            count = 1;
        } else {
            regions[count++] = bounds;
        }
    }

    void add(PixelChanges const& changes) {
        for (auto bounds : changes)
            add(bounds);
    }

    PixelBounds extent() const {
        PixelBounds result{0, 0, -1, -1};
        for (auto bounds : *this)
            result = result.unite(bounds);
        return result;
    }

    PixelBounds const* begin() const { return regions.data(); }
    PixelBounds const* end() const { return begin() + count; }

private:
    std::array<PixelBounds, 8> regions{};
    std::size_t count = 0;
};

class TileGrid {
public:
    static constexpr i32 side = 16;

    TileGrid(i32 width, i32 height)
        : frame{0, 0, width - 1, height - 1}, columns((width + side - 1) / side),
          rows((height + side - 1) / side) {}

    i32 size() const { return columns * rows; }
    PixelBounds bounds(i32 tile) const {
        i32 left = (tile % columns) * side;
        i32 top = (tile / columns) * side;
        return frame.intersect({left, top, left + side - 1, top + side - 1});
    }

    template <typename Visitor>
    void visit(PixelBounds box, Visitor visitTile) const {
        box = frame.intersect(box);
        if (box.empty())
            return;
        for (i32 y = box.top / side; y <= box.bottom / side; ++y)
            for (i32 x = box.left / side; x <= box.right / side; ++x)
                visitTile(y * columns + x);
    }

private:
    PixelBounds frame;
    i32 columns, rows;
};

struct TileJob {
    i32 drawing, tile;
};

class TileBatch {
public:
    TileBatch(i32 width, i32 height) : grid(width, height), lastDrawing(grid.size(), -1) {}

    void clear() {
        jobs.clear();
        offsets.resize(1);
        std::fill(lastDrawing.begin(), lastDrawing.end(), -1);
    }

    void add(PixelChanges const& changes) {
        i32 drawing = static_cast<i32>(offsets.size() - 1);
        for (auto region : changes) {
            grid.visit(region, [&](i32 tile) {
                if (lastDrawing[tile] != drawing) {
                    jobs.push_back({drawing, tile});
                    lastDrawing[tile] = drawing;
                }
            });
        }
        offsets.push_back(jobs.size());
    }

    std::vector<TileJob> const& allJobs() const { return jobs; }
    auto begin(i32 drawing) const { return jobs.begin() + offsets[drawing]; }
    auto end(i32 drawing) const { return jobs.begin() + offsets[drawing + 1]; }

private:
    TileGrid grid;
    std::vector<i32> lastDrawing;
    std::vector<TileJob> jobs;
    std::vector<std::size_t> offsets{0};
};

GA_NAMESPACE_END

#endif
