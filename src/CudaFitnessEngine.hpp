#ifndef GENALGO_CUDAFITNESSENGINE_HPP
#define GENALGO_CUDAFITNESSENGINE_HPP

#include "FitnessEngine.hpp"
#include "Population.hpp"
#include <memory>

GA_NAMESPACE_BEGIN

class CudaFitnessEngine final : public FitnessEngine {
public:
    CudaFitnessEngine();
    ~CudaFitnessEngine();

    virtual const char* getEngineName() const noexcept override {
        return "CudaFitnessEngine";
    }

    void evaluate_impl(std::vector<Individual>& individuals) override;
    bool prepareLayerAdditions(std::size_t count, u8 minimumOpacity = 1) override;
    void submitLayerAdditions(Triangle const* shapes, std::size_t count) override;
    void collectLayerAdditions(std::vector<RgbaFit>& output) override;
private:
    void evaluateTilesImpl(std::vector<Individual>& individuals, TileBatch const* changes) override;
    void keepTilesImpl(std::size_t candidate, Individual const& drawing) override;

    class Engine;
    std::unique_ptr<Engine> impl;
};

GA_NAMESPACE_END

#endif // GENALGO_CUDAFITNESSENGINE_HPP
