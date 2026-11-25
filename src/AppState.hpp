#ifndef GENALGO_APPSTATE_HPP
#define GENALGO_APPSTATE_HPP

#include "base.hpp"
#include "BufferedSearch.hpp"
#include "GlobalConfig.hpp"
#include "Population.hpp"

GA_NAMESPACE_BEGIN

// A struct that holds the references to states that need to be saved/loaded.
struct AppState {
    Population& population;
    i64& generation;
    u32& seed;
    Point<i32> size{};
    std::string rng;
    std::string search;
    u32 greedyBatch = 0;
    u32 maxTriangles = 0;
    u32 pruneCost = 0;
    std::optional<BufferedState> buffered;
    
    friend void serialize(JSONSerializerState& state, AppState const& self) {
        JSONObjectBuilder obj = state.serialize_object();
        obj.add("seed", self.seed);
        obj.add("generation", self.generation);
        obj.add("size", self.size);
        obj.add("population", self.population);
        obj.add("maxTriangles", self.maxTriangles);
        if (!self.rng.empty())
            obj.add("rng", self.rng);
        if (self.greedyBatch) {
            obj.add("search", self.search);
            obj.add("greedyBatch", self.greedyBatch);
            if (self.pruneCost)
                obj.add("pruneCost", self.pruneCost);
            if (self.buffered)
                obj.add("buffered", *self.buffered);
        }
    }

    friend void deserialize(JSONDeserializerState& state, AppState& self) {
        bool hasSeed = false, hasGeneration = false, hasPopulation = false;
        bool hasSize = false, hasRng = false;
        bool hasSearch = false, hasBatch = false, hasTriangles = false, hasPruneCost = false;
        state.consume_object_with([&](auto const& consume, std::string const& key) {
            auto field = [&](auto& value, bool& seen) {
                if (seen)
                    throw json_deserialize_exception("Duplicate checkpoint key: " + key);
                consume(value);
                seen = true;
                return true;
            };
            if (key == "seed") return field(self.seed, hasSeed);
            if (key == "generation") return field(self.generation, hasGeneration);
            if (key == "population") return field(self.population, hasPopulation);
            if (key == "size") return field(self.size, hasSize);
            if (key == "rng") return field(self.rng, hasRng);
            if (key == "search") return field(self.search, hasSearch);
            if (key == "greedyBatch") return field(self.greedyBatch, hasBatch);
            if (key == "pruneCost") return field(self.pruneCost, hasPruneCost);
            if (key == "buffered") {
                if (self.buffered)
                    throw json_deserialize_exception("Duplicate checkpoint key: buffered");
                consume(self.buffered.emplace());
                return true;
            }
            if (key == "maxTriangles" || key == "greedyTriangles")
                return field(self.maxTriangles, hasTriangles);
            return false;
        });

        if (!hasSeed || !hasGeneration || !hasPopulation)
            throw json_deserialize_exception("Checkpoint is missing seed, generation, or population");
        if (hasRng && self.rng.empty())
            throw json_deserialize_exception("Checkpoint RNG state is empty");
        auto mode = parseSearchMode(self.search);
        if (hasSearch && !mode)
            throw json_deserialize_exception("Unknown checkpoint search mode");
        bool greedy = isGreedy(mode.value_or(SearchMode::genetic));
        if (hasTriangles && (self.maxTriangles == 0 || self.maxTriangles > GlobalConfig::maxSupportedTriangles))
            throw json_deserialize_exception("Checkpoint triangle limit is out of range");
        if (greedy && (!self.greedyBatch || !hasTriangles))
            throw json_deserialize_exception("Greedy checkpoint is missing search settings");
        if (self.pruneCost > GlobalConfig::pruneCostScale)
            throw json_deserialize_exception("Checkpoint pruning cost is out of range");
        if (!greedy && (hasBatch || hasPruneCost))
            throw json_deserialize_exception("Greedy settings require a greedy checkpoint");
        if (self.buffered && !usesBufferedSearch(mode.value_or(SearchMode::genetic)))
            throw json_deserialize_exception("Buffered state requires a buffered search mode");
    }
};

GA_NAMESPACE_END

#endif // GENALGO_APPSTATE_HPP
