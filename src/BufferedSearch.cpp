#include "BufferedSearch.hpp"

#include "FitnessEngine.hpp"
#include "GlobalConfig.hpp"
#include "JSONDeserializer.hpp"
#include "JSONSerializer.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

GA_NAMESPACE_BEGIN

namespace {
using Phase = BufferedState::Phase;

constexpr u32 refinementRounds = 160;

i32 workingLimit(i32 limit, Phase phase) {
    if (phase == Phase::initialGrowth)
        return BufferedSearch::peakLimit(limit);
    if (phase == Phase::compression)
        return std::max(BufferedSearch::peakLimit(limit), i32(GlobalConfig::maxSupportedTriangles));
    if (phase == Phase::growth)
        return limit + std::clamp(limit / 5, 2, 50);
    return limit;
}
} // namespace

BufferedSearch::BufferedSearch(Image const& image, BufferedState& state, u32 batchSize,
                               i32 limit, bool allowPruning)
    : state(state), limit(limit), search(image, state.draft, batchSize, limit, true, allowPruning) {}

i32 BufferedSearch::peakLimit(i32 limit) {
    return limit + std::clamp(limit, 2, 100);
}

BufferedState BufferedSearch::start(Individual& best, i32 limit) {
    if (best.size() > limit) {
        BufferedState imported{best, Phase::compression, 0};
        best.resize(limit);
        return imported;
    }
    return {best, Phase::initialGrowth, static_cast<u32>(2 * (peakLimit(limit) - best.size()))};
}

void BufferedSearch::validate(BufferedState const& state, i32 limit) {
    if (state.draft.size() > workingLimit(limit, state.phase))
        throw std::runtime_error("Buffered draft exceeds its triangle limit");
    if (state.phase == Phase::compression) {
        if (state.draft.size() <= limit || state.remaining != 0)
            throw std::runtime_error("Invalid compression phase in checkpoint");
    } else {
        u32 maxRounds = state.phase == Phase::refinement
            ? refinementRounds : static_cast<u32>(2 * peakLimit(limit));
        if (state.remaining == 0 || state.remaining > maxRounds)
            throw std::runtime_error("Invalid number of buffered rounds in checkpoint");
    }
}

char const* BufferedSearch::phaseName() const {
    switch (state.phase) {
    case Phase::initialGrowth:
    case Phase::growth: return "grow";
    case Phase::compression: return "compress";
    case Phase::refinement: return "refine";
    }
    return "?";
}

void BufferedSearch::step(Individual& best, FitnessEngine& engine, i64 round) {
    // The exported drawing can be different from the one being compressed.
    if (!std::isfinite(best.getWeightedFitness())) {
        std::vector<Individual> candidates{best};
        engine.evaluate(candidates);
        best = std::move(candidates.front());
    }

    switch (state.phase) {
    case Phase::initialGrowth:
    case Phase::growth: {
        i32 ceiling = workingLimit(limit, state.phase);
        if (state.draft.size() < ceiling)
            search.grow(state.draft, engine);
        if (--state.remaining == 0 || state.draft.size() == ceiling) {
            if (state.draft.size() > limit) {
                state.phase = Phase::compression;
                state.remaining = 0;
            } else {
                state.phase = Phase::refinement;
                state.remaining = refinementRounds;
            }
        }
        break;
    }
    case Phase::compression:
        search.removeBestLayer(state.draft, engine, state.draft.size() <= peakLimit(limit));
        if (state.draft.size() <= limit) {
            state.phase = Phase::refinement;
            state.remaining = refinementRounds;
        } else if (state.draft.size() == (peakLimit(limit) + limit) / 2) {
            // Rebalance the remaining layers before choosing which ones go next.
            search.refitAllColors(state.draft, engine);
        }
        break;
    case Phase::refinement:
        if (state.remaining == refinementRounds)
            search.refitAllColors(state.draft, engine);
        else
            search.step(state.draft, engine, round);
        --state.remaining;
        break;
    }

    if (state.draft.size() <= limit &&
        (state.draft.getWeightedFitness() < best.getWeightedFitness() ||
         (state.draft.getWeightedFitness() == best.getWeightedFitness() && state.draft.size() < best.size())))
        best = state.draft;

    if (state.phase == Phase::refinement && state.remaining == 0) {
        state.phase = Phase::growth;
        state.remaining = 2 * (workingLimit(limit, state.phase) - best.size());
        state.draft = best;
        search.resetCanvas(state.draft);
    }
}

void serialize(JSONSerializerState& state, BufferedState const& value) {
    state.serialize_object()
        .add("draft", value.draft)
        .add("phase", static_cast<u32>(value.phase))
        .add("remaining", value.remaining);
}

void deserialize(JSONDeserializerState& state, BufferedState& value) {
    u32 phase = 0;
    state.consume_object("draft", value.draft, "phase", phase, "remaining", value.remaining);
    if (phase > static_cast<u32>(Phase::refinement))
        throw json_deserialize_exception("Unknown buffered search phase");
    value.phase = static_cast<Phase>(phase);
}

GA_NAMESPACE_END
