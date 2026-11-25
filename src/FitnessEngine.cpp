#include "FitnessEngine.hpp"
#include "GlobalConfig.hpp"

GA_NAMESPACE_BEGIN

void FitnessEngine::computeWeightedFitness(std::vector<Individual>& individuals, penalty_tag::none_t) noexcept {
    for (Individual& i : individuals) {
        i.setWeightedFitness(i.getFitness());
    }
}

void FitnessEngine::computeWeightedFitness(std::vector<Individual>& individuals, penalty_tag::linear_t) noexcept {

    for (Individual& i : individuals) {
        auto fitness = i.getFitness();
        fitness *= (1.0 + i.size() * globalCfg.penalty);
        i.setWeightedFitness(fitness);
    }
}

void FitnessEngine::preparePenalty() {
    auto cost = globalCfg.pruneCost.value_or(0);
    if (cost && !pruningPenalty) {
        std::vector<Individual> blank(1);
        evaluate_impl(blank);
        auto reference = blank.front().getFitness();
        // One triangle costs a fixed fraction of the fitness of a blank canvas.
        pruningPenalty = (reference > 0 ? reference : 1.0) * (f64(cost) / GlobalConfig::pruneCostScale);
    }
}

void FitnessEngine::applyPenalty(std::vector<Individual>& individuals) const {
    if (globalCfg.pruneCost.value_or(0)) {
        for (auto& i : individuals)
            i.setWeightedFitness(i.getFitness() + *pruningPenalty * i.size());
    } else {
        computeWeightedFitness(individuals, penalty_tag::linear);
    }
}

void FitnessEngine::evaluate(std::vector<Individual>& individuals) {
    preparePenalty();
    evaluate_impl(individuals);
    applyPenalty(individuals);
}

void FitnessEngine::evaluateTiled(std::vector<Individual>& individuals, TileBatch const* changes) {
    preparePenalty();
    evaluateTilesImpl(individuals, changes);
    applyPenalty(individuals);
}

GA_NAMESPACE_END
