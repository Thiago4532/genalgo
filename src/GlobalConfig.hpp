#ifndef GENALGO_GLOBAL_CONFIG_HPP
#define GENALGO_GLOBAL_CONFIG_HPP

#include "Image.hpp"
#include "base.hpp"
#include <optional>
#include <string_view>

GA_NAMESPACE_BEGIN

enum class ConfigResult { ready, help, error };
enum class SearchMode { genetic, greedy, greedyGradient, greedyBuffered, greedyAdaptive, greedyAdaptiveCached };
std::optional<SearchMode> parseSearchMode(std::string_view name);
const char* searchModeName(SearchMode mode);
constexpr bool isGreedy(SearchMode mode) { return mode != SearchMode::genetic; }
constexpr bool usesAdaptiveSearch(SearchMode mode) {
    return mode == SearchMode::greedyAdaptive || mode == SearchMode::greedyAdaptiveCached;
}
constexpr bool usesBufferedSearch(SearchMode mode) {
    return mode == SearchMode::greedyBuffered || usesAdaptiveSearch(mode);
}

// TODO: Possible encapsulation of configuration data
struct GlobalConfig {
    // Target image 
    Image targetImage;

    // File to continue from
    const char* inputFilename;

    // File to output the population
    const char* outputFilename;

    // File to output the best individual
    const char* outputSVG;
    i32 svgScale;

    // Number of individuals in the population
    i32 populationSize;

    // Number of triangles in each individual
    i32 numTriangles;
    i32 maxTriangles; 

    // Number of elite individuals
    i32 eliteSize;
    i32 breedPoolSize;

    // Fitness engine
    const char* fitnessEngine;

    bool breedDisabled;
    bool reuseLayers = false;
    std::optional<SearchMode> searchMode;
    std::optional<u32> greedyBatch;
    std::optional<u32> pruneCost;
    std::optional<u32> requestedMaxTriangles;
    static constexpr u32 defaultGreedyBatch = 64;
    static constexpr u32 defaultMaxTriangles = 500;
    static constexpr u32 maxGreedyBatch = 1024;
    static constexpr u32 maxSupportedTriangles = 1100;
    static constexpr u32 pruneCostScale = 1'000'000;

    // Mutation parameters
    //   * Probabilities are mutually exclusive, they must sum to <= 1
    f64 mutationChanceAdd;
    f64 mutationChanceRemove;
    f64 mutationChanceReplace;
    f64 mutationChanceSwap;
    f64 mutationChanceMerge;
    f64 mutationChanceSplit;
    f64 mutationChanceShape;

    // Shape-specific mutation parameters 
    //   * Probabilities are mutually exclusive, they must sum to <= 1
    f64 mutationShapeFineColorChance;
    f64 mutationShapeFineMoveXChance;
    f64 mutationShapeFineMoveYChance;
    f64 mutationShapeFineScaleChance;
    f64 mutationShapeFineRotateChance;

    // Penalty for each triangle in the individual
    f64 penalty;

    // Renderer parameters
    bool studio;
    bool studioWorker;
    const char* studioInput;
    bool renderDisabled;
    i32 renderScale;
    u32 renderPeriod; // Number of generations between renders
    
    // Number of generations between logging
    u32 logPeriod;

    // Seed for the random number generator
    u32 seed; 
    bool seedExplicit;
    u32 generationLimit;

    ConfigResult setup(int argc, char* argv[]);
    void loadConstants();
};

extern GlobalConfig globalCfg;

GA_NAMESPACE_END

#endif // GENALGO_GLOBAL_CONFIG_HPP
