#ifndef GENALGO_MTFITNESSENGINE_HPP
#define GENALGO_MTFITNESSENGINE_HPP

#include "CpuFitnessEngine.hpp"

GA_NAMESPACE_BEGIN

class MTFitnessEngine final : public CpuFitnessEngine {
public:
    MTFitnessEngine();

    virtual const char* getEngineName() const noexcept override {
        return "MTFitnessEngine";
    }
};

GA_NAMESPACE_END

#endif // GENALGO_MTFITNESSENGINE_HPP
