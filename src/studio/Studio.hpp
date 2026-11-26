#pragma once

#include <memory>

namespace genalgo {
class FitnessEngine;

namespace studio {
using EngineFactory = std::unique_ptr<FitnessEngine> (*)();
int run(char const* initialImage, EngineFactory createEngine);
int runWebWorker(char const* initialImage, EngineFactory createEngine);
} // namespace studio
} // namespace genalgo
