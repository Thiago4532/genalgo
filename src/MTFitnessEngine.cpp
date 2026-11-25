#include "MTFitnessEngine.hpp"
#include "STFitnessEngine.hpp"

GA_NAMESPACE_BEGIN

void MTFitnessEngine::evaluate_impl(std::vector<Individual>& individuals) {
    evaluateOnCPU(individuals, true);
}

GA_NAMESPACE_END
