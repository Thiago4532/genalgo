# GenAlgo

I started GenAlgo as my first GPU project. It redraws an image using translucent triangles. There are two ways to search for a drawing now, genetic and greedy. Both use the same fitness function.

![Mona Lisa drawn with triangles](examples/monalisa/monalisa_triangles.png)

## Build

You need CMake 3.22 or later, a C++20 compiler with OpenMP, SFML 2.6, and the CUDA Toolkit.

```sh
cmake -S . -B build
cmake --build build -j
```

If CMake can't find SFML 2.6, set `-DSFML_DIR=/path/to/lib/cmake/SFML` when configuring.

Tested with GCC 14.1.1 and CUDA 12.5, and with GCC 15.3 and CUDA 13.3. GPUs tested include the desktop RTX 3060, RTX 3060 Laptop, and GTX 1650 Mobile.

## Run

```sh
./build/genalgo -i examples/monalisa/monalisa.png -o build/monalisa.svg -g build/monalisa.json
```

Fresh runs use genetic search on CUDA by default. Press **S** in the window to see the original alongside the drawing. Close the window or hit **Ctrl+C** to save the SVG and checkpoint, then run the same command to pick up where you left off.

- `--search genetic|greedy` chooses how to search.
- `-e, --engine CUDA|MT|ST` chooses where to evaluate fitness. `MT` uses OpenMP and `ST` runs on one CPU thread.
- `-g, --gen-file <file>` reads and writes the same checkpoint. Use `-gi, --gen-input` and `-go, --gen-output` for separate files.
- `-s, --seed <seed>` sets the random seed. A checkpoint normally restores the RNG state. Passing a seed starts a new random sequence from the saved drawing or population.
- `--period <n>` sets the interval between previews and logs (default 50).
- `--generations <n>` limits this run to `n` rounds. Zero runs until interrupted.
- `--no-render` runs without a window. `--no-breed` scores the saved or starting drawings without changing them.

In the preview, **N** and **P** cycle through the candidates, **R** returns to the best drawing, and **↑** and **↓** change the zoom. Run `./build/genalgo --help` for the full option list.

## Greedy search

```sh
./build/genalgo -i examples/monalisa/monalisa.png --search greedy \
  --generations 1000 --period 10 -g build/monalisa-greedy.json \
  -o build/monalisa-greedy.svg
```

Greedy search starts with a blank canvas and tries new triangles where the drawing has the most error. It estimates the color and opacity from the pixels each triangle would cover, scores the batch, and keeps the best improvement. Once it hits the triangle limit, it keeps editing the existing triangles.

Use `--greedy-batch` to change the number of proposals per round (default 64) and `--greedy-triangles` to set the triangle limit (default 100). The checkpoint saves those settings and the search mode. Keep a separate checkpoint for each mode.

![Best fitness over time on the Mona Lisa for genetic and greedy search](examples/monalisa/search-convergence.svg)

On the 320×477 Mona Lisa, greedy got below 1.2 million in **0.224 s**, versus **1.517 s** for genetic. After 1,000 rounds, the median fitness was 552,642 for greedy (100 triangles) and 940,427 for genetic (89–98 triangles).

Both modes ran with their default settings on an RTX 3060 Laptop GPU. The graph shows median fitness on a log scale, sampled every 10 rounds across seeds 173, 42, and 2025. Time is measured from process launch.

## Tests

```sh
cmake -S . -B build -DGENALGO_TEST_CUDA=ON
cmake --build build
ctest --test-dir build --output-on-failure
```

The regression tests use Python 3. Enable `GENALGO_TEST_CUDA` to run the GPU tests on a CUDA-capable device.

## CUDA profiling

The GPU rasterizer draws 16×16 tiles. Each block discards triangles outside its tile, keeps draw order, and skips the per-pixel edge tests for triangles covering the whole tile. It sums the pixel errors in the block. A second kernel sums the tile scores for each drawing.

| Workload | Baseline | Current | Speedup | Peak CUDA allocations |
| --- | ---: | ---: | ---: | ---: |
| Mona Lisa, 320×477, 200 drawings with 100 triangles each | 9.51 ms | 3.21 ms | 2.96× | 352.84 → 4.93 MiB |
| Synthetic image, 333×481, same population size | 10.20 ms | 3.64 ms | 2.81× | 370.22 → 5.08 MiB |
| Mona Lisa, 100 drawings from an evolved checkpoint | 24.40 ms | 9.92 ms | 2.46× | 180.24 → 13.11 MiB |

These are median GPU kernel times per round on an RTX 3060 Laptop GPU (6 GiB), with CUDA 13.3 and Nsight Systems 2026.1. The baseline is the corrected engine at `7cccd8c`. Each trace evaluated a fixed population 120 times, with the first 20 left out of the median.

On the first case, the old draw kernel used 43% of peak DRAM write bandwidth and the old fitness kernel used 38% of peak read bandwidth. The fused kernel uses about 1% in each direction, and the final reduction takes about 9.5 µs. Register use went from 48 to 40 per thread, while shared memory increased from 11,408 to 16,704 bytes per block.

With genetic search enabled, 1,000 rounds at seed 173 took **9.07 s before and 3.24 s after** (median of three runs without the profiler). Both CUDA implementations produced the same 89-triangle SVG and checkpoint, with fitness 902,598.50.

This profiles the fixed starting population.

```sh
nsys profile --trace=cuda --sample=none --cpuctxsw=none \
  --gpu-metrics-devices=0 --cuda-memory-usage=true -o genalgo-tiles \
  ./build/genalgo -i examples/monalisa/monalisa.png --no-render \
  --no-breed --generations 120 --period 30 -s 173
nsys stats --report cuda_gpu_kern_sum genalgo-tiles.nsys-rep
```

The 333×481 case used `((3*x+y)%256, (x+2*y)%256, (2*x-y)%256)` as its RGB values. The evolved checkpoint had up to 990 triangles per drawing.

## License

[MIT](LICENSE)
