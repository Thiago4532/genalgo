#include "GlobalConfig.hpp"
#include <charconv>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <random>

GA_NAMESPACE_BEGIN
GlobalConfig globalCfg;

std::optional<SearchMode> parseSearchMode(std::string_view name) {
    if (name == "genetic") return SearchMode::genetic;
    if (name == "greedy") return SearchMode::greedy;
    if (name == "greedy-gradient") return SearchMode::greedyGradient;
    if (name == "greedy-buffered") return SearchMode::greedyBuffered;
    if (name == "greedy-adaptive") return SearchMode::greedyAdaptive;
    if (name == "greedy-adaptive-cached") return SearchMode::greedyAdaptiveCached;
    return {};
}

const char* searchModeName(SearchMode mode) {
    switch (mode) {
    case SearchMode::greedy: return "greedy";
    case SearchMode::greedyGradient: return "greedy-gradient";
    case SearchMode::greedyBuffered: return "greedy-buffered";
    case SearchMode::greedyAdaptive: return "greedy-adaptive";
    case SearchMode::greedyAdaptiveCached: return "greedy-adaptive-cached";
    case SearchMode::genetic: return "genetic";
    }
    return "genetic";
}

static ConfigResult print_usage(bool in_help = false) {
    FILE* out = in_help ? stdout : stderr;
    std::fprintf(out, "Usage: genalgo -i <image> [options]\n");
    std::fprintf(out, "       genalgo --studio [-i <image>] [--max-triangles <n>] [-e <engine>]\n");
    std::fprintf(out, "Options:\n");
    std::fprintf(out, "  -i, --input <image>      Input image file\n");
    std::fprintf(out, "  -o, --output <svg>       Output SVG file\n");
    std::fprintf(out, "  -gi, --gen-input <file>  Input file to continue from\n");
    std::fprintf(out, "  -go, --gen-output <file> Output file to save the generation\n");
    std::fprintf(out, "  -g, --gen-file <file>    Read and write the same checkpoint\n");
    std::fprintf(out, "  -s, --seed <seed>        Seed for the random number generator (default = <platform-specific-random>)\n");
    std::fprintf(out, "  -e, --engine <engine>    Fitness engine to use (default = CUDA)\n");
    std::fprintf(out, "  --search <mode>          genetic (default), greedy, greedy-gradient, greedy-buffered,\n"
                      "                           greedy-adaptive, or greedy-adaptive-cached\n");
    std::fprintf(out, "  --greedy-batch <n>       Maximum proposals per greedy batch (default = %u)\n", GlobalConfig::defaultGreedyBatch);
    std::fprintf(out, "  --prune-cost <ppm>      Cost per triangle relative to blank-image error (greedy only, 0 = off)\n");
    std::fprintf(out, "  --reuse-layers          Retarget low-contribution triangles (adaptive search)\n");
    std::fprintf(out, "  --max-triangles <n>      Triangle limit per drawing (default = %u)\n",
                 GlobalConfig::defaultMaxTriangles);
    std::fprintf(out, "  --period <n>             Number of generations between renders/logging (default = 50)\n");
    std::fprintf(out, "  --generations <n>        Stop after n generations (0 = run until interrupted)\n");
    std::fprintf(out, "  --no-render              Disable rendering\n");
    std::fprintf(out, "  --studio                 Open the interactive studio (default = 100 triangles)\n");
    std::fprintf(out, "  --no-breed               Evaluate the current drawing or population without changing it\n");
    if (!in_help) return ConfigResult::error;
    std::fprintf(out, "Renderer keybindings:\n");
    std::fprintf(out, "  S                        Toggle showing the original image\n");
    std::fprintf(out, "  R                        Reset to the best individual and update the display\n");
    std::fprintf(out, "  N                        Show the next individual in the population\n");
    std::fprintf(out, "  P                        Show the previous individual in the population\n");
    std::fprintf(out, "  Up Arrow                 Increase render scale\n");
    std::fprintf(out, "  Down Arrow               Decrease render scale\n");
    std::fflush(out);
    return ConfigResult::help;
}

static bool is_lopt(const char* name, const char *lopt) {
    if (*(name++) != '-') return false;
    if (*(name++) != '-') return false;
    return std::strcmp(name, lopt) == 0;
}

static bool is_opt(const char* name, const char *sopt, const char *lopt) {
    if (*name != '-') return false;
    name++;
    if (*name != '-')
        return std::strcmp(name, sopt) == 0;
    name++;
    return std::strcmp(name, lopt) == 0;
}

static bool to_u32(const char* str, u32* out) {
    auto end = str + std::strlen(str);
    auto result = std::from_chars(str, end, *out);
    return result.ec == std::errc{} && result.ptr == end;
}

static bool sameFile(const char* a, const char* b) {
    if (!a || !b)
        return false;
    std::error_code error;
    if (std::filesystem::equivalent(a, b, error))
        return true;
    return std::filesystem::weakly_canonical(a) == std::filesystem::weakly_canonical(b);
}

ConfigResult GlobalConfig::setup(int argc, char* argv[]) {
    inputFilename = nullptr;
    outputFilename = nullptr;
    outputSVG = nullptr;
    fitnessEngine = "CUDA";
    searchMode.reset();
    greedyBatch.reset();
    pruneCost.reset();
    requestedMaxTriangles.reset();
    breedDisabled = false;
    reuseLayers = false;
    studio = false;
    studioWorker = false;
    studioInput = nullptr;
    renderDisabled = false;
    generationLimit = 0;
    seedExplicit = false;

    const char* imageFilename = nullptr;

    u32 period = 50;

    for (i32 i = 1; i < argc; i++) {
        const char* arg = argv[i];

        if (is_opt(arg, "i", "input")) {
            if (i + 1 >= argc) {
                fprintf(stderr, "genalgo: Missing filename after -i/--input\n");
                return print_usage();
            }
            imageFilename = argv[++i];
        } else if (is_opt(arg, "o", "output")) {
            if (i + 1 >= argc) {
                fprintf(stderr, "genalgo: Missing filename after -o/--output\n");
                return print_usage();
            }
            outputSVG = argv[++i];
        } else if (is_opt(arg, "gi", "gen-input")) {
            if (i + 1 >= argc) {
                fprintf(stderr, "genalgo: Missing filename after -gi/--gen-input\n");
                return print_usage();
            }
            inputFilename = argv[++i];
        } else if (is_opt(arg, "go", "gen-output")) {
            if (i + 1 >= argc) {
                fprintf(stderr, "genalgo: Missing filename after -go/--gen-output\n");
                return print_usage();
            }
            outputFilename = argv[++i];
        } else if (is_opt(arg, "g", "gen-file")) {
            if (i + 1 >= argc) {
                fprintf(stderr, "genalgo: Missing filename after -g/--gen-file\n");
                return print_usage();
            }
            inputFilename = argv[++i];
            outputFilename = argv[i];
        } else if (is_opt(arg, "s", "seed")) {
            if (i + 1 >= argc) {
                fprintf(stderr, "genalgo: Missing seed after -s/--seed\n");
                return print_usage();
            }
            if (!to_u32(argv[++i], &seed)) {
                fprintf(stderr, "genalgo: Invalid seed, must be a u32 number\n");
                return print_usage();
            }
            seedExplicit = true;
        } else if (is_opt(arg, "e", "engine")) {
            if (i + 1 >= argc) {
                fprintf(stderr, "genalgo: Missing engine after -e/--engine\n");
                return print_usage();
            }
            fitnessEngine = argv[++i];
        } else if (is_lopt(arg, "search")) {
            searchMode = ++i < argc ? parseSearchMode(argv[i]) : std::nullopt;
            if (!searchMode) {
                std::fprintf(stderr, "genalgo: --search requires a supported search mode\n");
                return print_usage();
            }
        } else if (is_lopt(arg, "max-triangles") || is_lopt(arg, "greedy-triangles")) {
            u32 value;
            if (++i >= argc || !to_u32(argv[i], &value) || value == 0 || value > maxSupportedTriangles) {
                std::fprintf(stderr, "genalgo: %s requires a triangle limit between 1 and %u\n",
                             arg, maxSupportedTriangles);
                return print_usage();
            }
            requestedMaxTriangles = value;
        } else if (is_lopt(arg, "prune-cost")) {
            u32 value;
            if (++i >= argc || !to_u32(argv[i], &value) || value > pruneCostScale) {
                std::fprintf(stderr, "genalgo: --prune-cost requires an integer from 0 to %u\n", pruneCostScale);
                return print_usage();
            }
            pruneCost = value;
        } else if (is_lopt(arg, "greedy-batch")) {
            u32 value;
            if (++i >= argc || !to_u32(argv[i], &value) || value == 0) {
                std::fprintf(stderr, "genalgo: %s requires a positive integer\n", arg);
                return print_usage();
            }
            greedyBatch = value;
        } else if (is_lopt(arg, "period")) {
            if (i + 1 >= argc) {
                fprintf(stderr, "genalgo: Missing period after --period\n");
                return print_usage();
            }
            if (!to_u32(argv[++i], &period)) {
                fprintf(stderr, "genalgo: Invalid period, must be a u32 number\n");
                return print_usage();
            }
        } else if (is_lopt(arg, "generations")) {
            if (++i >= argc || !to_u32(argv[i], &generationLimit)) {
                std::fprintf(stderr, "genalgo: --generations requires a u32 number\n");
                return print_usage();
            }
        } else if (is_lopt(arg, "no-render")) {
            renderDisabled = true;
        } else if (is_lopt(arg, "studio")) {
            studio = true;
        } else if (is_lopt(arg, "studio-worker")) {
            studio = studioWorker = true;
        } else if (is_lopt(arg, "reuse-layers")) {
            reuseLayers = true;
        } else if (is_lopt(arg, "no-breed")) {
            breedDisabled = true;
        } else if (is_opt(arg, "h", "help")) {
            return print_usage(true);
        } else {
            fprintf(stderr, "genalgo: Unknown option: %s\n", arg);
            return print_usage();
        }
    }

    if (studio) {
        if (inputFilename || outputFilename || outputSVG || renderDisabled || breedDisabled ||
            generationLimit || (searchMode && *searchMode != SearchMode::greedyAdaptiveCached)) {
            std::fprintf(stderr, "genalgo: Incompatible option for --studio\n");
            return ConfigResult::error;
        }
        if (greedyBatch.value_or(defaultGreedyBatch) > maxGreedyBatch) {
            std::fprintf(stderr, "genalgo: Greedy batch size exceeds %u\n", maxGreedyBatch);
            return ConfigResult::error;
        }
        studioInput = imageFilename;
    } else {
        if (imageFilename == nullptr) {
            fprintf(stderr, "genalgo: An image file must be provided\n");
            return print_usage();
        }
        if (sameFile(imageFilename, outputFilename) || sameFile(imageFilename, outputSVG) ||
            sameFile(outputSVG, inputFilename) || sameFile(outputSVG, outputFilename)) {
            std::fprintf(stderr, "genalgo: Output files must be separate from the image and other file types\n");
            return ConfigResult::error;
        }
        if (!targetImage.load(imageFilename)) {
            std::fprintf(stderr, "genalgo: Failed to load image: %s\n", imageFilename);
            return ConfigResult::error;
        }
    }

    if (!seedExplicit)
        seed = std::random_device{}();

    logPeriod = period;
    renderPeriod = period;

    // TODO: No configuration should be hardcoded, maybe load those from a file
    // or from the command line itself.
    loadConstants();
    return ConfigResult::ready;
}

void GlobalConfig::loadConstants() {
    svgScale = 16;

    // Number of individuals in the population
    populationSize = 200;

    // Number of triangles in each individual
    numTriangles = 100;
    maxTriangles = requestedMaxTriangles.value_or(studio ? numTriangles : defaultMaxTriangles);

    // Number of elite individuals
    eliteSize = 2;
    breedPoolSize = 20;

    // Mutation parameters
    //   * Probabilities are mutually exclusive, they must sum to <= 1
    mutationChanceAdd = 0.05;
    mutationChanceRemove = 0.05;
    mutationChanceReplace = 0.20;
    mutationChanceSwap = 0.05;
    mutationChanceMerge = 0.15;
    mutationChanceSplit = 0.05;
    mutationChanceShape = 0.30;

    // Shape-specific mutation parameters 
    //   * Probabilities are mutually exclusive, they must sum to <= 1
    mutationShapeFineColorChance = 0.20;
    mutationShapeFineMoveXChance = 0.20;
    mutationShapeFineMoveYChance = 0.20;
    mutationShapeFineScaleChance = 0.20;
    mutationShapeFineRotateChance = 0.20;

    // Penalty for each triangle in the individual
    penalty = 0.000005;

    // Renderer parameters
    renderScale = 1;
}

GA_NAMESPACE_END
