#ifndef GENALGO_CPU_FITNESS_ENGINE_HPP
#define GENALGO_CPU_FITNESS_ENGINE_HPP

#include "FitnessEngine.hpp"
#include <memory>

GA_NAMESPACE_BEGIN

class CpuTileFitness;

class CpuFitnessEngine : public FitnessEngine {
protected:
    explicit CpuFitnessEngine(bool parallel);
    ~CpuFitnessEngine() override;

    void evaluate_impl(std::vector<Individual>& individuals) override;
    void evaluateTilesImpl(std::vector<Individual>& individuals, TileBatch const* changes) override;
    void keepTilesImpl(std::size_t candidate, Individual const&) override;

private:
    bool parallel;
    std::unique_ptr<CpuTileFitness> tiled;
};

GA_NAMESPACE_END

#endif
