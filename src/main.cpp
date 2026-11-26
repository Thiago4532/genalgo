#include <SFML/Graphics/Image.hpp>
#include <atomic>
#include <cctype>
#include <csignal>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <optional>
#include <fstream>
#include <stack>
#include <sstream>
#include <stdexcept>
#include <unistd.h>
#include "AppState.hpp"
#include "BufferedSearch.hpp"
#include "CudaFitnessEngine.hpp"
#include "FitnessEngine.hpp"
#include "Individual.hpp"
#include "JSONDeserializer.hpp"
#include "JSONSerializer.hpp"
#include "MTFitnessEngine.hpp"
#include "PoorProfiler.hpp"
#include "Population.hpp"
#include "SFMLRenderer.hpp"
#include "STFitnessEngine.hpp"
#include "SignalHandler.hpp"
#include "Vec.hpp"
#include "defer.hpp"
#include "GlobalConfig.hpp"
#include "GreedySearch.hpp"
#include "Image.hpp"
#include "Point.hpp"
#include "globalRNG.hpp"
#include "studio/Studio.hpp"

GA_NAMESPACE_BEGIN

static bool readState(Population& pop, i64& nGen, std::optional<BufferedState>& buffer) {
    if (!globalCfg.inputFilename)
        return false;

    std::ifstream input(globalCfg.inputFilename);
    if (!input) {
        if (globalCfg.outputFilename && std::strcmp(globalCfg.inputFilename, globalCfg.outputFilename) == 0 &&
            !std::filesystem::exists(globalCfg.inputFilename)) {
            std::cerr << "genalgo: Warning: Input file does not exist, but continuing anyway..." << std::endl;
            return false;
        }
        throw std::runtime_error(std::string("Failed to open checkpoint: ") + globalCfg.inputFilename);
    }

    u32 checkpointSeed{};
    auto const& image = globalCfg.targetImage;
    AppState state {
        .population = pop,
        .generation = nGen,
        .seed = checkpointSeed,
        .size = {image.getWidth(), image.getHeight()}
    };

    json::deserialize(input, state);
    if (state.size.x != image.getWidth() || state.size.y != image.getHeight())
        throw std::runtime_error("Checkpoint and target image sizes differ");
    if (nGen < 0 || nGen == std::numeric_limits<i64>::max())
        throw std::runtime_error("Checkpoint generation is out of range");

    auto const& individuals = pop.getIndividuals();
    if (individuals.empty() || individuals.size() > 65535)
        throw std::runtime_error("Checkpoint population must contain 1 to 65535 individuals");
    auto savedMode = parseSearchMode(state.search).value_or(SearchMode::genetic);
    if (globalCfg.searchMode && isGreedy(*globalCfg.searchMode) != isGreedy(savedMode))
        throw std::runtime_error("Checkpoint search mode differs from --search");
    if (!globalCfg.searchMode)
        globalCfg.searchMode = savedMode;
    // Genetic checkpoints from before the limit was saved used a ceiling of 1100.
    constexpr u32 legacyGeneticLimit = 1100;
    globalCfg.maxTriangles = globalCfg.requestedMaxTriangles.value_or(
        state.maxTriangles ? state.maxTriangles : legacyGeneticLimit);
    if (isGreedy(savedMode)) {
        if (individuals.size() != 1)
            throw std::runtime_error("Greedy checkpoint must contain exactly one drawing");
        if (!globalCfg.greedyBatch)
            globalCfg.greedyBatch = state.greedyBatch;
        if (!globalCfg.pruneCost && state.pruneCost)
            globalCfg.pruneCost = state.pruneCost;
    }
    globalCfg.populationSize = individuals.size();
    // Older checkpoints intentionally contain triangles that extend beyond the image.
    auto validVertex = [](Point<i32> p) {
        constexpr i64 limit = std::numeric_limits<i32>::max() / 4;
        return std::abs(i64(p.x)) <= limit && std::abs(i64(p.y)) <= limit;
    };
    auto validateDrawing = [&](Individual const& individual, i32 limit) {
        if (individual.size() > limit)
            throw std::runtime_error("Checkpoint drawing exceeds --max-triangles (" +
                                     std::to_string(globalCfg.maxTriangles) + ")");
        for (auto const& triangle : individual) {
            if (!validVertex(triangle.a) || !validVertex(triangle.b) || !validVertex(triangle.c))
                throw std::runtime_error("Checkpoint vertex exceeds the supported coordinate range");
        }
    };
    auto mode = globalCfg.searchMode.value_or(savedMode);
    bool bufferedMode = usesBufferedSearch(mode);
    bool compatibleDraft = savedMode == mode || (usesAdaptiveSearch(savedMode) && usesAdaptiveSearch(mode));
    bool resumeDraft = bufferedMode && compatibleDraft && state.buffered
        && state.maxTriangles == u32(globalCfg.maxTriangles);
    auto importLimit = bufferedMode && !resumeDraft && !globalCfg.breedDisabled
        ? i32(GlobalConfig::maxSupportedTriangles) : globalCfg.maxTriangles;
    for (auto const& individual : individuals)
        validateDrawing(individual, importLimit);
    if (resumeDraft) {
        bool adaptive = usesAdaptiveSearch(savedMode);
        BufferedSearch::validate(*state.buffered, globalCfg.maxTriangles, adaptive);
        validateDrawing(state.buffered->draft,
                        std::max(BufferedSearch::peakLimit(globalCfg.maxTriangles),
                                 i32(GlobalConfig::maxSupportedTriangles)));
        buffer = std::move(state.buffered);
    }

    if (!globalCfg.seedExplicit) {
        globalCfg.seed = checkpointSeed;
        globalRNG.seed(checkpointSeed);
        if (!state.rng.empty()) {
            std::istringstream rng(state.rng);
            if (!(rng >> globalRNG) || (rng >> std::ws).peek() != std::char_traits<char>::eof())
                throw std::runtime_error("Invalid checkpoint RNG state");
        }
    }
    return true;
}

static void saveState(Population& pop, i64 nGen, std::optional<BufferedState> const& buffer) {
    std::string temporary = std::string(globalCfg.outputFilename) + ".tmp.XXXXXX";
    int fd = mkstemp(temporary.data());
    if (fd < 0)
        throw std::runtime_error(std::string("Failed to create checkpoint next to ") + globalCfg.outputFilename);
    close(fd);
    defer {
        std::error_code error;
        std::filesystem::remove(temporary, error);
    };

    std::ofstream output(temporary);
    std::ostringstream rng;
    rng << globalRNG;
    json::serialize(output, AppState {
        .population = pop,
        .generation = nGen,
        .seed = globalCfg.seed,
        .size = {globalCfg.targetImage.getWidth(), globalCfg.targetImage.getHeight()},
        .rng = rng.str(),
        .search = searchModeName(globalCfg.searchMode.value_or(SearchMode::genetic)),
        .greedyBatch = globalCfg.greedyBatch.value_or(0),
        .maxTriangles = static_cast<u32>(globalCfg.maxTriangles),
        .pruneCost = globalCfg.pruneCost.value_or(0),
        .buffered = buffer
    });
    output.close();
    if (!output)
        throw std::runtime_error(std::string("Failed to write checkpoint: ") + globalCfg.outputFilename);
    std::filesystem::rename(temporary, globalCfg.outputFilename);
}

static std::unique_ptr<FitnessEngine> makeFitnessEngine() {
    std::string name = globalCfg.fitnessEngine;
    for (char& c : name)
        c = std::toupper(static_cast<unsigned char>(c));

    if (name == "CUDA")
        return std::make_unique<CudaFitnessEngine>();
    if (name == "MT")
        return std::make_unique<MTFitnessEngine>();
    if (name == "ST")
        return std::make_unique<STFitnessEngine>();
    throw std::runtime_error("Unknown fitness engine: " + std::string(globalCfg.fitnessEngine));
}

int main() {
    if (globalCfg.studioWorker)
        return studio::runWebWorker(globalCfg.studioInput, makeFitnessEngine);
    if (globalCfg.studio)
        return studio::run(globalCfg.studioInput, makeFitnessEngine);

    Population pop;
    i64 nGen = 1;
    globalRNG.seed(globalCfg.seed);
    std::optional<BufferedState> buffer;
    bool resumed = readState(pop, nGen, buffer);
    auto searchMode = globalCfg.searchMode.value_or(SearchMode::genetic);
    bool greedyMode = isGreedy(searchMode);
    if (!greedyMode && globalCfg.greedyBatch)
        throw std::runtime_error("--greedy-batch requires a greedy search mode");
    if (!greedyMode && globalCfg.pruneCost)
        throw std::runtime_error("--prune-cost requires a greedy search mode");
    if (globalCfg.reuseLayers && !usesAdaptiveSearch(searchMode))
        throw std::runtime_error("--reuse-layers requires an adaptive search mode");

    u32 pruneCost = globalCfg.pruneCost.value_or(0);
    std::optional<GreedySearch> greedy;
    std::optional<BufferedSearch> buffered;
    if (greedyMode) {
        globalCfg.greedyBatch = globalCfg.greedyBatch.value_or(GlobalConfig::defaultGreedyBatch);
        if (*globalCfg.greedyBatch > GlobalConfig::maxGreedyBatch)
            throw std::runtime_error("Greedy batch size exceeds 1024");
        auto& drawings = pop.getIndividuals();
        if (!resumed)
            drawings.emplace_back();
        if (!globalCfg.breedDisabled) {
            if (usesBufferedSearch(searchMode)) {
                bool adaptive = usesAdaptiveSearch(searchMode);
                if (!buffer)
                    buffer = BufferedSearch::start(drawings.front(), globalCfg.maxTriangles, adaptive);
                buffered.emplace(globalCfg.targetImage, *buffer, *globalCfg.greedyBatch,
                                 globalCfg.maxTriangles, pruneCost > 0, searchMode);
            } else {
                greedy.emplace(globalCfg.targetImage, drawings.front(), *globalCfg.greedyBatch, globalCfg.maxTriangles,
                               searchMode == SearchMode::greedyGradient, pruneCost > 0);
            }
        }
    } else if (!resumed) {
        pop.populate();
    }

    auto engine = makeFitnessEngine();
    
    // Display the name of the engine
    const char* engineName = engine->getEngineName();

    // Renderer must always be done in other thread, since
    // the main thread may use the GPU for computation.
    std::unique_ptr<SFMLRenderer> renderer;
    if (!globalCfg.renderDisabled) {
#ifdef __linux__
        const char* display = std::getenv("DISPLAY");
        if (!display || !*display)
            throw std::runtime_error("No X11 display is available. Use --no-render.");
#endif
        renderer = std::make_unique<SFMLRenderer>();
    }

    Individual bestIndividual;
    std::optional<f64> oldBestFitness;
    auto shouldStop = [&]() {
        return SignalHandler::interrupted()
            || (renderer ? renderer->exited() : false);
    };

    u32 renderPeriod = globalCfg.renderPeriod;
    u32 logPeriod = globalCfg.logPeriod;

    if (greedyMode && logPeriod)
        std::cout << searchModeName(searchMode) << " search with up to " << *globalCfg.greedyBatch << " proposals per batch and a "
                  << globalCfg.maxTriangles << "-triangle limit\n";
    if (pruneCost && logPeriod)
        std::cout << "Pruning cost: " << pruneCost << " ppm per triangle\n";
    std::cout << std::fixed << std::setprecision(2);
    for (i64 cGen = 1; !shouldStop() && nGen < std::numeric_limits<i64>::max() &&
         (!globalCfg.generationLimit || cGen <= globalCfg.generationLimit); ++cGen, ++nGen) {
        profiler.start("loop");

        profiler.start("evaluation", engineName);
        if (buffered)
            buffered->step(pop.getIndividuals().front(), *engine, nGen, globalCfg.reuseLayers);
        else if (greedy)
            greedy->step(pop.getIndividuals().front(), *engine, nGen);
        else
            pop.evaluate(*engine);
        profiler.stop("evaluation");

        for (Individual const& i : pop.getIndividuals()) {
            if (i.getWeightedFitness() < bestIndividual.getWeightedFitness()) {
                bestIndividual = i;
            } else if (i.getWeightedFitness() == bestIndividual.getWeightedFitness()) {
                if (i.size() < bestIndividual.size()) {
                    bestIndividual = i;
                }
            }
        }

        profiler.start("render", "Render");
        if (renderPeriod && cGen % renderPeriod == 0) {
            if (renderer) {
                auto const& candidates = buffered ? buffered->getCandidates() : greedy ? greedy->getCandidates() : pop;
                renderer->requestRender(bestIndividual, candidates.getIndividuals().empty() ? pop : candidates);
            }
        }
        profiler.stop("render");

        if (!greedyMode && !globalCfg.breedDisabled) {
            profiler.start("breed", "Breed");
            pop = pop.breed();
            profiler.stop("breed");
        }

        profiler.stop("loop");
        if (logPeriod && cGen % logPeriod == 0) {
            std::cout << "Generation " << nGen << '\n';
            std::cout << "Seed " << globalCfg.seed << '\n';
            
            f64 decrease = oldBestFitness && *oldBestFitness > 0
                ? (*oldBestFitness - bestIndividual.getFitness()) / *oldBestFitness
                : 0;
            oldBestFitness = bestIndividual.getFitness();

            // Print normal fitness instead of weighted fitness
            // Doing this helps to compare individuals with different weights.
            std::cout << "Best individual: " << bestIndividual.size() << " " <<
                bestIndividual.getFitness() << " (improvement = " << 100.0 * decrease << "%)\n";
            if (pruneCost)
                std::cout << "Objective: " << bestIndividual.getWeightedFitness() << '\n';
            if (buffered)
                std::cout << "Draft: " << buffer->draft.size() << " triangles (" << buffered->phaseName() << ")\n";

            ProfilerStopwatch& sLoop = profiler.getStopwatch("loop");
            auto printTime = [&](std::string_view name, i32 level, double time, bool printPercent = true) {
                if (level > 0) {
                    for (i32 i = 0; i < level; ++i)
                        std::cout << "  ";
                    std::cout << "- ";
                }

                std::cout << name << ": " << 1000 * time / globalCfg.logPeriod << "ms";
                if (printPercent) {
                    std::cout << " (" << 100 * time / sLoop.elapsed() << "%)";
                }
                std::cout << '\n';
            };

            std::stack<ProfilerStopwatch const*> stopwatchStack;
            auto& stopwatches = profiler.getStopwatches();
            for (i32 i = 1; i < stopwatches.size(); ++i) {
                ProfilerStopwatch const& sw = stopwatches[i];

                while (!stopwatchStack.empty() && !sw.parentIs(stopwatchStack.top()))
                    stopwatchStack.pop();

                printTime(sw.name(), stopwatchStack.size(), sw.elapsed());
                stopwatchStack.push(&sw);
            }
            printTime("Total", 0, sLoop.elapsed(), false);

            for (ProfilerStopwatch& sw : stopwatches) {
                sw.reset();
            }

            std::cout.flush();
        }
    }

    if (globalCfg.outputFilename)
        saveState(pop, nGen, buffer);

    if (globalCfg.outputSVG) {
        std::ofstream stream(globalCfg.outputSVG);
        bestIndividual.toSVG(stream);
        stream.close();
        if (!stream)
            throw std::runtime_error(std::string("Failed to write SVG: ") + globalCfg.outputSVG);
    }
    return 0;
}

GA_NAMESPACE_END

// Entry point
int main(int argc, char* argv[]) {
    genalgo::SignalHandler::setup();
    try {
        switch (genalgo::globalCfg.setup(argc, argv)) {
        case genalgo::ConfigResult::ready:
            return genalgo::main();
        case genalgo::ConfigResult::help:
            return 0;
        case genalgo::ConfigResult::error:
            return 1;
        }
    } catch (std::exception const& e) {
        std::cerr << "genalgo: " << e.what() << '\n';
        return 1;
    }
    return 1;
}
