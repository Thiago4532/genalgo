#ifndef GENALGO_BUFFERED_SEARCH_HPP
#define GENALGO_BUFFERED_SEARCH_HPP

#include "GreedySearch.hpp"

GA_NAMESPACE_BEGIN

enum class SearchMode;

struct BufferedState {
    enum class Phase : u32 { initialGrowth, growth, compression, refinement };

    Individual draft;
    Phase phase = Phase::initialGrowth;
    u32 remaining = 0;

    friend void serialize(JSONSerializerState& state, BufferedState const& value);
    friend void deserialize(JSONDeserializerState& state, BufferedState& value);
};

class BufferedSearch {
public:
    BufferedSearch(Image const& image, BufferedState& state, u32 batchSize, i32 limit, bool allowPruning,
                   SearchMode mode, u32* nextLayerId = nullptr, u8 minimumOpacity = 0);

    static i32 peakLimit(i32 limit);
    static BufferedState start(Individual& best, i32 limit, bool adaptive, bool refineFirst = false);
    static void validate(BufferedState const& state, i32 limit, bool adaptive);

    void step(Individual& best, FitnessEngine& engine, i64 round, bool reuseLayers = false);
    Population const& getCandidates() const { return search.getCandidates(); }
    char const* phaseName() const;

private:
    BufferedState& state;
    i32 limit;
    bool adaptive;
    bool cached;
    GreedySearch search;
};

GA_NAMESPACE_END

#endif
