#ifndef GENALGO_MTFITNESSENGINE_HPP
#define GENALGO_MTFITNESSENGINE_HPP

#include "FitnessEngine.hpp"


GA_NAMESPACE_BEGIN

class MTFitnessEngine final : public FitnessEngine {
public:

    virtual const char* getEngineName() const noexcept override {
        return "MTFitnessEngine";
    }

    void evaluate_impl(std::vector<Individual>& individuals) override;
};

GA_NAMESPACE_END

#endif // GENALGO_STFITNESSENGINE_HPP
