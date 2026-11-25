#ifndef GENALGO_FITNESSENGINE_HPP
#define GENALGO_FITNESSENGINE_HPP

#include "base.hpp"
#include "Individual.hpp"
#include <optional>
#include <vector>

GA_NAMESPACE_BEGIN

class TileBatch;

class FitnessEngine {
public:
    FitnessEngine() noexcept = default;
    virtual ~FitnessEngine() = default;

    virtual const char* getEngineName() const noexcept = 0;

    void evaluate(std::vector<Individual>& individuals);
    // A null batch renders all tiles. A sparse batch reuses the last kept drawing.
    void evaluateTiled(std::vector<Individual>& individuals, TileBatch const* changes = nullptr);
    void keepTiles(std::size_t candidate) { keepTilesImpl(candidate); }
protected:
    struct penalty_tag {
        static constexpr struct none_t {} none {};
        static constexpr struct linear_t {} linear {};
    };

    virtual void evaluate_impl(std::vector<Individual>& individuals) = 0;
    virtual void evaluateTilesImpl(std::vector<Individual>& individuals, TileBatch const* changes) = 0;
    virtual void keepTilesImpl(std::size_t candidate) = 0;

    // Since weighted fitness is basically the same for all engines, we can implement
    // some helper functions to avoid code duplication.
    static void computeWeightedFitness(std::vector<Individual>& individuals, penalty_tag::none_t) noexcept;
    static void computeWeightedFitness(std::vector<Individual>& individuals, penalty_tag::linear_t) noexcept;

private:
    void preparePenalty();
    void applyPenalty(std::vector<Individual>& individuals) const;
    std::optional<f64> pruningPenalty;
};

GA_NAMESPACE_END

#endif // GENALGO_FITNESSENGINE_HPP
