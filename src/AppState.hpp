#ifndef GENALGO_APPSTATE_HPP
#define GENALGO_APPSTATE_HPP

#include "base.hpp"
#include "Population.hpp"

GA_NAMESPACE_BEGIN

// A struct that holds the references to states that need to be saved/loaded.
struct AppState {
    Population& population;
    i64& generation;
    u32& seed;
    Point<i32> size{};
    std::string rng;
    
    friend void serialize(JSONSerializerState& state, AppState const& self) {
        JSONObjectBuilder obj = state.serialize_object();
        obj.add("seed", self.seed);
        obj.add("generation", self.generation);
        obj.add("size", self.size);
        obj.add("population", self.population);
        if (!self.rng.empty())
            obj.add("rng", self.rng);
    }

    friend void deserialize(JSONDeserializerState& state, AppState& self) {
        bool hasSeed = false, hasGeneration = false, hasPopulation = false;
        bool hasSize = false, hasRng = false;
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
            return false;
        });

        if (!hasSeed || !hasGeneration || !hasPopulation)
            throw json_deserialize_exception("Checkpoint is missing seed, generation, or population");
        if (hasRng && self.rng.empty())
            throw json_deserialize_exception("Checkpoint RNG state is empty");
    }
};

GA_NAMESPACE_END

#endif // GENALGO_APPSTATE_HPP
