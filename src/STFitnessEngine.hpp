#ifndef GENALGO_STFITNESSENGINE_HPP
#define GENALGO_STFITNESSENGINE_HPP

#include "CpuFitnessEngine.hpp"

GA_NAMESPACE_BEGIN

class STFitnessEngine final : public CpuFitnessEngine {
public:
    STFitnessEngine();

    virtual const char* getEngineName() const noexcept override {
        return "STFitnessEngine";
    }
};

GA_NAMESPACE_END

#endif // GENALGO_STFITNESSENGINE_HPP
