# GenAlgo

GenAlgo is a genetic algorithm-based image approximation project. This project utilizes semi-transparent triangles to approximate a target image and leverages GPU acceleration with CUDA for efficient computation of the fitness function.

<p align="center">
  <img alt="Monalisa" src="/examples/monalisa/monalisa_triangles.png">
</p>

## Dependencies

- SFML 2.6
- CUDA 12.5

<details>
<summary>Installing Dependencies</summary>

### Ubuntu

```
sudo apt update
sudo apt install libsfml-dev build-essential g++ nvidia-cuda-toolkit
```

### Arch Linux

```
sudo pacman -Syu
sudo pacman -S cmake g++ gcc cuda sfml
```

</details>

## Tested Hardware

- NVIDIA RTX 3060 Mobile
- NVIDIA GTX 1650 Mobile
- NVIDIA RTX 3060

## Compiler

- GCC 14.1.1

## Usage

To run GenAlgo, use the following command:

```
genalgo -i <image> [options]
```

### Options

- `-i, --input <image>`: Input image file.
- `-o, --output <svg>`: Output SVG file.
- `-gi, --gen-input <file>`: Input file to continue from.
- `-go, --gen-output <file>`: Output file to save the generation.
- `-g, --gen-file <file>`: Load and save the same checkpoint.
- `-s, --seed <seed>`: Seed for the random number generator (default = platform-specific random).
- `-e, --engine <engine>`: Select `CUDA`, `MT` (OpenMP), or `ST` (single-threaded CPU).
- `--search <mode>`: Select `genetic` or `greedy`. A fresh run defaults to `genetic`.
- `--greedy-batch <n>`: Number of proposals per greedy round (default = 64).
- `--greedy-triangles <n>`: Maximum triangles in a greedy drawing (default = 100).
- `--period <n>`: Number of generations between renders/logging (default = 50).
- `--generations <n>`: Run for at most `n` generations in this invocation. Zero runs until interrupted.
- `--no-render`: Disable rendering.
- `--no-breed`: Evaluate the current drawing or population without changing it.

### Renderer Keybindings

- `S`: Toggle showing the original image.
- `R`: Reset to the best individual and update the display.
- `N`: Show the next individual in the population.
- `P`: Show the previous individual in the population.
- `Up Arrow`: Increase render scale.
- `Down Arrow`: Decrease render scale.

## Building

To build GenAlgo, make sure you have all the dependencies installed and run the following commands:

```
mkdir build
cd build
cmake ..
make
```

## Running

After building, you can run GenAlgo with the desired input image and options:

```
./genalgo -i input_image.png --period 100 --output result.svg
```

Checkpoints save the random number generator state and resume with that state by default. An explicit
`--seed` starts a new random sequence from the saved population. For older checkpoints that contain
only a seed, resuming initializes the generator from that seed.

## Greedy search

```sh
./build/genalgo -i examples/monalisa/monalisa.png -e CUDA --search greedy \
  --generations 1000 --period 10 -g build/monalisa-greedy.json \
  -o build/monalisa-greedy.svg
```

The greedy mode starts with a blank canvas. It samples candidate triangles around regions with
large weighted errors and fits their color and opacity from the pixels they would cover.
A batch contains additions and edits to existing triangles. The selected fitness engine scores
the drawings, and the search keeps the best improvement it found. Once the triangle limit is
reached, the search continues by editing existing triangles.

Greedy checkpoints contain one drawing and save the search mode, batch size, and triangle limit.
When resuming, the checkpoint supplies the mode and any omitted settings. Use a separate file
for each search mode.

On the 320×477 Mona Lisa with CUDA on an RTX 3060 Laptop GPU, the greedy search reached an
unpenalized fitness of 1,200,000 or lower in **0.224 s**, compared with **1.517 s** for genetic
search. These are medians across seeds 173, 42, and 2025, timed from process launch and sampled
every 10 rounds. The greedy drawings used 39 to 49 triangles at that point. After 1,000 rounds,
median fitness was 552,642.30 for greedy (100 triangles) and 940,427.49 for genetic
(89 to 98 triangles). These measurements use each mode's default settings.

## Testing

```sh
cmake -S . -B build -DGENALGO_TEST_CUDA=ON
cmake --build build
ctest --test-dir build --output-on-failure
```

The regression tests use Python 3. The CUDA test is opt-in and requires a CUDA-capable device.

## CUDA performance

The rasterizer uses 16×16 tiles with one thread per pixel. Precomputed edge equations reject
triangles outside each tile, and warp ballots maintain draw order while compacting the triangles
that remain. Triangles that cover the entire tile skip the per-pixel edge tests. Each block reduces
its pixel errors immediately, and a second reduction combines tile scores for each individual.

Measured on an RTX 3060 Laptop GPU (6 GiB) with CUDA 13.3 and Nsight Systems 2026.1. The baseline
uses the corrected CUDA engine at `7cccd8c`. Each trace ran 120 evaluations of a fixed population
and uses the median GPU kernel time per generation after excluding the first 20.

| Workload | Baseline | Tiled and fused | Speedup | Peak device allocations |
| --- | ---: | ---: | ---: | ---: |
| Mona Lisa, 320×477, 200 × 100 triangles | 9.51 ms | 3.21 ms | 2.96× | 352.84 → 4.93 MiB |
| Synthetic image, 333×481, 200 × 100 triangles | 10.20 ms | 3.64 ms | 2.81× | 370.22 → 5.08 MiB |
| Mona Lisa, 100 individuals from an evolved checkpoint | 24.40 ms | 9.92 ms | 2.46× | 180.24 → 13.11 MiB |

On the 200-individual Mona Lisa run, the original draw kernel used an average of 43.35% of peak
DRAM write bandwidth and the separate fitness kernel used 38.05% of peak DRAM read bandwidth.
The fused kernel used about 1% in each direction. The final reduction took about 9.5 µs per
generation. The rasterizer used 40 registers per thread, down from 48, while shared memory
increased from 11,408 to 16,704 bytes per block.

Over 1,000 generations with breeding enabled and seed 173, process wall time decreased from
9.073 s to 3.240 s (medians of three runs, without the profiler). Both engines produced the same
89-triangle SVG and checkpoint. The final unpenalized fitness was 902,598.50.

The command below profiles a fixed starting population. The 333×481 case used RGB values
`((3*x+y)%256, (x+2*y)%256, (2*x-y)%256)` for each pixel. The dense case used a local Mona Lisa
checkpoint with 100 individuals and up to 990 triangles per individual.

```sh
nsys profile --trace=cuda --sample=none --cpuctxsw=none \
  --gpu-metrics-devices=0 --cuda-memory-usage=true -o genalgo-tiles \
  ./build/genalgo -i examples/monalisa/monalisa.png --no-render \
  --no-breed --generations 120 --period 30 -s 173
nsys stats --report cuda_gpu_kern_sum genalgo-tiles.nsys-rep
```

## License

This project is licensed under the MIT License.
