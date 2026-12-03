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

## Studio

```sh
./build/genalgo --studio -i examples/monalisa/monalisa.png
```

The studio paints with 450 textured strokes by default. Broad marks lay down the base. Uneven dabs, dry marks, and tapered strokes add broken color and follow fine contours. Each tip varies pressure and pigment across the stroke, and the search gives extra weight to contours. When you switch images, the strokes on screen become the starting drawing for the new image. Pause the search with **Space**, or set **Search speed** and **Motion speed** independently. **Full image** uses the original file for the search.

**Live** follows improvements as they arrive. **Sequence** plays up to 32 queued poses at the pace set by **Motion speed**, while the search keeps running. When the queue fills, it keeps the next pose and makes room for newer improvements. Switching images clears the queue. Colors blend on their own schedule.

The drawing responds as you drag **Brush strokes**. The slider goes up to 1,000 or the starting `--max-strokes` value if it is higher.

**Min opacity** sets the search's opacity floor. The studio starts at 20%.

Use **Import images** or **Ctrl+O** to add several images to the gallery. The Linux file picker uses Zenity. The gallery keeps a copy of each original, so you can reopen it with `./build/genalgo --studio` and switch between images without importing them again.

### Studio in the browser

Build the project, then run this on the machine doing the search (Node.js 22 or newer):

```sh
npm ci --prefix web
npm start --prefix web -- --host 192.168.1.10 --port 8080 --dev --image examples/monalisa/monalisa.png
```

Replace `192.168.1.10` with the machine's local IP and open that address on port 8080. All browsers share the same drawing and controls. **Watch view** opens the drawing without controls. The web gallery is stored in `build/web-studio`, or in the directory passed to `--data`.

`--dev` reloads browser files as they change and keeps the search running. The brush search runs on the CPU. WebGL renders the painting in the browser using the same coverage and pigment textures as the search and desktop Studio.

**Paint** shows the brush moving across the canvas and laying down one stroke at a time. Turn on **Keep canvas** to paint over the current image when you switch targets. **Start over** clears the current canvas and paints the selected image again. **Motion speed** sets the pace of the brush, and **Search speed** sets how quickly it plans the next marks.

**Retouch** starts on. After the last stroke, Paint tries to improve one mark at a time and shows the eraser and brush for each accepted change. Turning it off lets the current gesture finish.

**Continuous** keeps adding paint as long as it can improve the image. Older marks become part of the canvas so there is no stroke limit. **Fast** speeds up the brush animation in either paint mode.

**Motion speed** goes up to 5× for painting and retouching. Choosing a preset turns Fast off. Use the slider to set a speed between presets.

To edit the painting yourself, turn on **Eraser** and drag across any areas you want to clear. You can make several passes and change the eraser size. Turn it off or press **Esc** to let the brush paint again.

**Reuse strokes** keeps looking for improvements after the painting reaches its stroke limit. The search refits the color, size, angle and position of existing marks in their own layer. It also tries moving some marks to new areas. In adaptive triangle CLI runs, `--reuse-layers` enables the corresponding layer search.

## Run

```sh
./build/genalgo -i examples/monalisa/monalisa.png -o build/monalisa.svg -g build/monalisa.json
```

Fresh runs use genetic search on CUDA by default. Press **S** in the window to see the original alongside the drawing. Close the window or hit **Ctrl+C** to save the SVG and checkpoint, then run the same command to pick up where you left off.

- `--search` chooses between `genetic`, `greedy`, `greedy-gradient`, `greedy-buffered`, `greedy-adaptive`, and `greedy-adaptive-cached`.
- `--max-triangles <n>` caps the triangles in the saved drawing. New runs default to 500.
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

Greedy search starts with a blank canvas and tries new triangles where the drawing has the most error. Once it hits the limit, it uses smaller batches to refine the drawing. It fits existing RGB values by weighted least squares, accounting for the layers above each triangle. It also tries replacing up to three nearby triangles together or moving a small layer to an area with more error. The best change still has to improve the regular fitness.

Use `--search greedy-gradient` to add vertex moves suggested by a gradient. It softens the edges of one triangle to compute a direction, then tries integer steps and scores them with the usual rasterizer. You can switch between greedy modes on the same checkpoint.

Use `--greedy-batch` to set the maximum proposals per batch (default 64). The checkpoint saves the search settings and the triangle limit. You can raise the limit when resuming with `--max-triangles`. The old `--greedy-triangles` flag still works as an alias.

![Best fitness over time on the Mona Lisa for genetic search and the original greedy mode](examples/monalisa/search-convergence.svg)

In the original comparison on the 320×477 Mona Lisa, the first greedy version got below 1.2 million in **0.224 s**, versus **1.517 s** for genetic. After 1,000 rounds, the median fitness was 552,642 for greedy (100 triangles) and 940,427 for genetic (89–98 triangles).

Both modes ran with their default settings on an RTX 3060 Laptop GPU. The graph shows median fitness on a log scale, sampled every 10 rounds across seeds 173, 42, and 2025. Time is measured from process launch.

I reran the Mona Lisa test with the original greedy mode, the new greedy mode, and the gradient option. The runs used CUDA on the same GPU, a 100-triangle limit, and six seeds (173, 42, 2025, 7, 123, 987). I sampled fitness every 20 rounds and timed from process launch.

| Search | Median time to 550,000 | Median fitness after 2,000 rounds |
| --- | ---: | ---: |
| Original greedy (`0a0ea43`) | 1.059 s | 508,727 |
| Greedy with color fitting and replacements | 0.960 s | 516,225 |
| Greedy with vertex gradients | 0.927 s | 509,089 |

Both variants reached 550,000 sooner on most seeds. With seed 173, the original was quicker.

### Buffered search

`greedy-buffered` lets a working copy grow past the triangle limit, then compresses it by scoring removals and keeping the one that hurts fitness least. It refits the visible colors together and refines the compressed drawing. Later passes use smaller expansions to search for better layer combinations.

```sh
./build/genalgo -i examples/monalisa/monalisa.png --search greedy-buffered \
  --max-triangles 100 -g build/monalisa-buffered-100.json \
  -o build/monalisa-buffered-100.svg
```

With a limit of 100, the draft can reach 200 on the first pass and 120 on later passes. Compression can score several batches in one round. The SVG and the checkpoint's best drawing stay within the requested limit, even when the checkpoint also contains a larger draft to resume. You can import a bigger drawing from a greedy checkpoint with `-gi`. Use a separate `-go` file to keep the original.

On the Mona Lisa, after six seconds on the RTX 3060 Laptop GPU with the same three seeds as the graph, the median fitness at 100 triangles was 482,174 for `greedy`, 480,963 for `greedy-gradient`, and 471,843 for `greedy-buffered`. The buffered mode won on two of the three seeds.

I also resumed each of those three 100-triangle gradient checkpoints for four seconds with each mode. The median was 475,870 when continuing with gradients and 472,120 when switching to buffered search.

### Adaptive search

`greedy-adaptive` fits RGB and opacity together for each geometry it tries. It accounts for the canvas underneath the triangle and the layers above it. Row sums make it cheap to compare vertex moves and edge shifts. The regular fitness engine scores the finalists.

```sh
./build/genalgo -i examples/monalisa/monalisa.png --search greedy-adaptive \
  --max-triangles 100 -g build/monalisa-adaptive-100.json \
  -o build/monalisa-adaptive-100.svg
```

At 100 triangles, the draft can grow to 200 from scratch and 110 on local rebuilds. The search can replace several layers in a region or start a new draft from a blank canvas. It keeps the best drawing within the limit. When switching from another greedy mode with a full 100-triangle checkpoint, it starts by refining that drawing.

![Mona Lisa fitness over time with a 100-triangle budget](examples/monalisa/adaptive-convergence.svg)

On the Mona Lisa, the median time to reach a fitness of 500,000 was 0.46 s for adaptive search and 2.09 s for buffered search. After ten seconds the medians were 433,358 and 468,058, with 100 triangles in every result. These runs used CUDA on an RTX 3060 Laptop GPU and seeds 173, 42, 2025, 7, and 987. The clock starts at process launch.

I also ran each mode for eight seconds from the same three 100-triangle gradient checkpoints. Adaptive search finished at a median of 452,122, compared with 469,119 for buffered search.

In a separate Nsight Systems run, both modes compressed the same draft from 200 to 100 triangles. Ranking removals before rendering reduced time in `rasterizeTiles` from 196.7 ms to 21.3 ms. The full compression loop averaged 3.36 ms per deletion in buffered search and 1.21 ms in adaptive search.

### Cached adaptive search

`greedy-adaptive-cached` saves the current drawing's error for each 16×16 tile. Candidate evaluations redraw the tiles covered by the old and new positions of edited triangles and reuse the other scores. Large edits can use a full redraw. The selected engine still scores the whole image by summing the tile errors.

```sh
./build/genalgo -i examples/monalisa/monalisa.png --search greedy-adaptive-cached \
  --max-triangles 100 -e CUDA -g build/monalisa-adaptive-cached-100.json \
  -o build/monalisa-adaptive-cached-100.svg
```

The cache works with `CUDA`, `MT`, and `ST`. The two adaptive modes can resume each other's checkpoints, including the current draft. The tile scores are rebuilt when the checkpoint is loaded.

On the Mona Lisa at 100 triangles, with seeds 173, 42, and 2025, the median time per round went from 0.80 to 0.67 ms on an RTX 3060 Laptop and from 14.23 to 1.80 ms on a Ryzen 7 6800H with eight OpenMP threads. Each run started with a blank drawing and ran for 550 rounds. The SVGs and search checkpoints matched for each pair, apart from the checkpoint's mode name.

For 150 refinement rounds from the same 100-triangle draft, Nsight Systems recorded 128,220 rasterized blocks with the cache and 996,600 with a full render. Time in `rasterizeTiles` went from 20.84 to 3.26 ms.

With CUDA, the cached search also keeps the accepted layers and their prepared edges on the device. A local evaluation uploads edited triangles and ranges of unchanged layers in one transfer. For batches of at least 192 proposed additions, CUDA samples the resident drawing and fits RGB and opacity while the CPU generates the remaining proposals. Finalists still go through the regular fitness engine. Vertex refinement stays on the CPU, where it was faster on the RTX 3060 Laptop.

In 150 refinement rounds on the RTX 3060 Laptop, uploads to CUDA dropped from 6.34 MB to 1.15 MB after initialization. The default batch had the same median time per round across three seeds. At `--greedy-batch 256`, the refinement median went from 0.46 to 0.42 ms. The paired SVGs and checkpoints matched in both configurations.

### Pruning

The greedy modes can remove triangles with `--prune-cost`. The search minimizes this score:

```text
visual fitness + (prune cost / 1,000,000) × blank-canvas fitness × triangle count
```

The cost is in parts per million. At 50, a triangle costs 0.005% of the error of a blank canvas. The search tries removing individual triangles and groups of overlapping triangles. It can also add a triangle back if that improves the score. A higher cost favors smaller drawings.

```sh
./build/genalgo -i examples/monalisa/monalisa.png --search greedy-gradient \
  -gi build/monalisa-greedy.json -go build/monalisa-compact.json \
  --prune-cost 50 -o build/monalisa-compact.svg
```

The checkpoint remembers the cost. Pass `--prune-cost 0` to disable it.

On the Mona Lisa, I resumed three 500-triangle checkpoints for four seconds each. A cost of 50 ended at a median of 417 triangles, with about 6% more visual error than four more seconds of search with pruning disabled.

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
