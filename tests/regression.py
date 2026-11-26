"""Exercise the command line with deterministic images and checkpoint fixtures."""

import json
import math
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from xml.etree import ElementTree


def run(image, *options, engine="ST", status=0):
    args = [EXE, "-i", str(image), "--no-render", "-e", engine, *map(str, options)]
    result = subprocess.run(args, capture_output=True, text=True, timeout=40)
    assert result.returncode == status, (args, result.returncode, result.stderr)
    return result.stdout, result.stderr


def image_file(path, width, height, pixels):
    data = bytes(component for pixel in pixels for component in pixel)
    path.write_bytes(f"P6\n{width} {height}\n255\n".encode() + data)
    return path


def point(x, y):
    return {"x": x, "y": y}


def triangle(a, b, c, color):
    return dict(
        a=point(*a), b=point(*b), c=point(*c),
        color=dict(zip("rgba", color))
    )


def checkpoint(path, population, width, height):
    path.write_text(json.dumps({
        "seed": 173, "generation": 1, "size": point(width, height),
        "population": population,
    }))
    return path


def expected_fitness(pixels, width, height, triangles):
    def edge(a, b, x, y):
        return (b["x"] - a["x"]) * (y - a["y"]) - (b["y"] - a["y"]) * (x - a["x"])

    def pixel_error(x, y):
        result = [0.0, 0.0, 0.0]
        for t in triangles:
            a, b, c = (t[key] for key in "abc")
            if edge(a, b, c["x"], c["y"]) == 0:
                continue
            edges = [edge(a, b, x, y), edge(b, c, x, y), edge(c, a, x, y)]
            if min(edges) >= 0 or max(edges) <= 0:
                alpha = t["color"]["a"] / 255
                result = [v * (1 - alpha) + t["color"][ch] * alpha for v, ch in zip(result, "rgb")]
        return sum((a - b) ** 2 for a, b in zip(result, pixels[y * width + x]))

    def neighbor_difference(x, y):
        pixel = pixels[y * width + x]
        neighbors = [
            pixels[ny * width + nx]
            for ny in range(max(0, y - 5), min(height, y + 6))
            for nx in range(max(0, x - 5), min(width, x + 6))
            if (nx, ny) != (x, y)
        ]
        return sum(sum((a - b) ** 2 for a, b in zip(n, pixel)) for n in neighbors) / max(1, len(neighbors))

    differences = [neighbor_difference(x, y) for y in range(height) for x in range(width)]
    largest = max(differences)
    error = sum(
        pixel_error(x, y) * (2 - differences[y * width + x] / largest if largest else 1)
        for y in range(height) for x in range(width)
    )
    return error ** 0.7


def check_score(root, width, height, pixels, triangles):
    image = image_file(root / "target.ppm", width, height, pixels)
    state = checkpoint(root / "state.json", [triangles], width, height)
    expected = expected_fitness(pixels, width, height, triangles)
    for engine in ENGINES:
        out, _ = run(image, "-gi", state, "--no-breed", "--generations", 1, "--period", 1, engine=engine)
        match = re.search(r"Best individual: \d+ ([\d.]+)", out)
        assert match and math.isclose(float(match[1]), expected, rel_tol=4e-7, abs_tol=0.006), (engine, out, expected)


def fitness_tests(root):
    for width, height in [(16, 16), (17, 16), (16, 17), (17, 17), (31, 9), (1, 1)]:
        pixels = [((x * 17 + y) % 256, (y * 13 + x) % 256, 110)
                  for y in range(height) for x in range(width)]
        check_score(root, width, height, pixels, [])
    check_score(root, 1, 1, [(0, 0, 0)], [])

    width, height = 17, 17
    pixels = [(89, 12, 255)] * (width * height)
    red = triangle((-1, 0), (16, 3), (0, 15), (255, 0, 10, 170))
    blue = triangle((1, 1), (7, 16), (16, 0), (0, 10, 240, 120))
    point_triangle = triangle((1, 1), (1, 1), (1, 1), (255, 255, 255, 255))
    large = triangle((-100000, -100000), (100000, 0), (0, 100000), (0, 120, 90, 60))
    check_score(root, width, height, pixels, [red, blue, point_triangle])
    check_score(root, width, height, pixels, [blue, red] * 155 + [large])
    check_score(root, width, height, pixels, [red, blue] * 155)


def evolution_tests(root):
    exe_help = subprocess.run([EXE, "--help"], capture_output=True, text=True)
    assert exe_help.returncode == 0
    width, height = 17, 17
    image = image_file(root / "target.ppm", width, height, [(10, 90, 170)] * (width * height))
    short = [triangle((1, 0), (12, 2), (0, 9), (10, 90, 170, 170))]
    long = [triangle((0, 1), (11, 6), (1, 8), (19, 130, 140, 0))] * 100
    population = [[], short, long, [], short]
    old = checkpoint(root / "original.json", population, width, height)
    data = json.loads(old.read_text())
    del data["size"]
    old.write_text(json.dumps(data).replace('"seed":', '"seed" :'))

    first = root / "first.json"
    resumed = root / "resumed.json"
    continuous = root / "continuous.json"
    output, _ = run(image, "-gi", old, "-go", first, "--generations", 9, "--period", 1)
    assert "Seed 173" in output
    run(image, "-gi", first, "-go", resumed, "--generations", 11)
    run(image, "-gi", old, "-go", continuous, "--generations", 20)
    assert json.loads(resumed.read_text()) == json.loads(continuous.read_text())
    assert json.loads(continuous.read_text())["maxTriangles"] == 1100
    output, _ = run(image, "-gi", first, "--seed", 42, "--generations", 1, "--period", 1)
    assert "Seed 42" in output

    _, err = run(image, "--period", 4294967296, status=1)
    assert "Invalid period" in err
    previous = old.read_bytes()
    _, err = run(image, "-gi", old, "-o", old, status=1)
    assert "Output files must be separate" in err and old.read_bytes() == previous
    existing = root / "existing"
    existing.mkdir()
    run(image, "-gi", old, "-go", existing, "--generations", 1, status=1)
    assert existing.is_dir() and not list(root.glob("existing.tmp.*"))
    old.write_text('{"seed":-}')
    _, err = run(image, "-gi", old, status=1)
    assert "Expected number" in err

    checkpoint(old, population, width, height)
    frozen = root / "frozen.json"
    svg = root / "result.svg"
    run(image, "-gi", old, "-go", frozen, "-o", svg, "--no-breed", "--generations", 10001, "--period", 0)
    assert json.loads(frozen.read_text())["population"] == population
    background = ElementTree.parse(svg).getroot()[0]
    assert background.tag.endswith("}rect") and background.get("fill") == "#000"


def greedy_tests(root, engine, mode):
    width, height = 19, 17
    image = image_file(root / "greedy.ppm", width, height, [
        (20 + 9 * x, 25 + 10 * y, 50 + 5 * x) for y in range(height) for x in range(width)
    ])
    prefix = root / "greedy-prefix.json"
    resumed = root / "greedy-resumed.json"
    continuous = root / "greedy-continuous.json"
    options = ["--search", mode, "--greedy-batch", 12, "--max-triangles", 8, "--seed", 42, "--period", 1]

    run(image, *options, "--generations", 9, "-go", prefix, engine=engine)
    run(image, "-gi", prefix, "--generations", 11, "-go", resumed, engine=engine)
    output, _ = run(image, *options, "--generations", 20, "-go", continuous, engine=engine)
    scores = [float(score) for score in re.findall(r"Best individual: \d+ ([\d.]+)", output)]
    assert len(scores) == 20 and scores[-1] < scores[0]
    assert scores == sorted(scores, reverse=True)
    data = json.loads(continuous.read_text())
    assert json.loads(resumed.read_text()) == data
    assert data["search"] == mode and data["greedyBatch"] == 12 and data["maxTriangles"] == 8
    assert len(data["population"]) == 1 and 0 < len(data["population"][0]) <= 8

    _, err = run(image, "--search", "genetic", "-gi", prefix, "--generations", 1, status=1, engine=engine)
    assert "Checkpoint search mode differs" in err

    if mode == "greedy-gradient":
        assert "Vertex gradient" in output
    alternate = "greedy" if mode == "greedy-gradient" else "greedy-gradient"
    run(image, "--search", alternate, "-gi", prefix, "--generations", 1, "-go", continuous, engine=engine)
    assert json.loads(continuous.read_text())["search"] == alternate

    if mode == "greedy" and engine == "ST":
        run(image, "--search", "greedy", "--greedy-batch", 1, "--greedy-triangles", 4,
            "--seed", 42, "--generations", 80, "-go", continuous, engine=engine)
        data = json.loads(continuous.read_text())
        assert len(data["population"][0]) == 4


def greedy_color_refit_test(root, engine):
    width, height = 9, 7
    target = (90, 160, 50)
    image = image_file(root / "color-refit.ppm", width, height, [
        target if x * (height - 1) + y * (width - 1) <= (width - 1) * (height - 1) else (0, 0, 0)
        for y in range(height) for x in range(width)
    ])
    wrong = triangle((0, 0), (width - 1, 0), (0, height - 1), (0, 0, 0, 255))
    start = checkpoint(root / "color-start.json", [[wrong]], width, height)
    state = json.loads(start.read_text())
    state.update(generation=2, search="greedy", greedyBatch=1, greedyTriangles=1)
    start.write_text(json.dumps(state))
    end = root / "color-end.json"
    output, _ = run(image, "-gi", start, "--generations", 1, "--period", 1, "-go", end, engine=engine)
    assert "Best individual: 1 0.00" in output
    fitted = json.loads(end.read_text())["population"][0][0]
    assert fitted["color"] == dict(zip("rgba", (*target, 255)))


def greedy_vertex_gradient_test(root, engine):
    width, height = 20, 18
    color = (170, 80, 60)
    image = image_file(root / "gradient-shape.ppm", width, height, [
        color if x >= 3 and y >= 2 and x + y <= 15 else (0, 0, 0)
        for y in range(height) for x in range(width)
    ])
    original = triangle((2, 2), (12, 2), (2, 12), (*color, 255))
    start = checkpoint(root / "gradient-start.json", [[original]], width, height)
    state = json.loads(start.read_text())
    state.update(generation=5, search="greedy-gradient", greedyBatch=1, greedyTriangles=1)
    start.write_text(json.dumps(state))
    end = root / "gradient-end.json"
    options = ["-gi", start, "--generations", 1, "--period", 1]
    before, _ = run(image, *options, "--no-breed", engine=engine)
    after, _ = run(image, *options, "-go", end, engine=engine)
    score = r"Best individual: 1 ([\d.]+)"
    assert float(re.search(score, after)[1]) < float(re.search(score, before)[1])
    moved = json.loads(end.read_text())["population"][0][0]
    assert moved != original and moved["color"] == original["color"]


def genetic_triangle_limit_test(root, engine):
    width, height = 19, 17
    image = image_file(root / "limit.ppm", width, height, [(75, 105, 170)] * (width * height))
    first = root / "genetic-limit.json"
    resumed = root / "genetic-limit-resumed.json"
    run(image, "--search", "genetic", "--max-triangles", 5, "--seed", 42,
        "--generations", 8, "-go", first, engine=engine)
    data = json.loads(first.read_text())
    assert data["maxTriangles"] == 5 and max(map(len, data["population"])) == 5
    run(image, "-gi", first, "--generations", 8, "-go", resumed, engine=engine)
    data = json.loads(resumed.read_text())
    assert data["maxTriangles"] == 5 and max(map(len, data["population"])) == 5
    _, err = run(image, "-gi", resumed, "--max-triangles", 4, "--generations", 1, status=1, engine=engine)
    assert "Checkpoint drawing exceeds --max-triangles" in err
    run(image, "-gi", resumed, "--max-triangles", 500, "--generations", 1, "-go", first, engine=engine)
    assert json.loads(first.read_text())["maxTriangles"] == 500


def default_triangle_limit_test(root):
    image = image_file(root / "default-limit.ppm", 9, 7, [(75, 105, 170)] * (9 * 7))
    saved = root / "default-limit.json"
    for mode in ("genetic", "greedy", "greedy-gradient"):
        run(image, "--search", mode, "--no-breed", "--generations", 1, "-go", saved)
        assert json.loads(saved.read_text())["maxTriangles"] == 500


def greedy_pruning_test(root, engine):
    width, height = 9, 7
    target = (90, 160, 50)
    image = image_file(root / "prune.ppm", width, height, [
        target if x * (height - 1) + y * (width - 1) <= (width - 1) * (height - 1) else (0, 0, 0)
        for y in range(height) for x in range(width)
    ])
    a, b, c = (0, 0), (width - 1, 0), (0, height - 1)
    covered = triangle(a, b, c, (120, 90, 20, 255))
    visible = triangle(a, b, c, (*target, 255))
    start = checkpoint(root / "prune-start.json", [[covered, visible]], width, height)
    state = json.loads(start.read_text())
    state.update(generation=2, search="greedy", greedyBatch=8, maxTriangles=2)
    start.write_text(json.dumps(state))
    first = root / "prune-first.json"
    once = root / "prune-once.json"
    resumed = root / "prune-resumed.json"
    opts = ["--prune-cost", 50, "-gi", start, "--seed", 42]

    run(image, *opts, "--generations", 6, "-go", first, engine=engine)
    run(image, "-gi", first, "--generations", 6, "-go", resumed, engine=engine)
    output, _ = run(image, *opts, "--generations", 12, "--period", 1, "-go", once, engine=engine)
    data = json.loads(once.read_text())
    assert data == json.loads(resumed.read_text())
    assert data["pruneCost"] == 50 and data["population"] == [[visible]]
    assert "Best individual: 1 0.00" in output and "Objective: " in output

    run(image, "-gi", once, "--prune-cost", 0, "--generations", 1, "-go", resumed, engine=engine)
    assert "pruneCost" not in json.loads(resumed.read_text())
    run(image, "-gi", once, "--prune-cost", 1_000_000, "--generations", 4, "-go", resumed, engine=engine)
    assert json.loads(resumed.read_text())["population"] == [[]]


def buffered_search_test(root, engine, mode):
    root = root / mode
    root.mkdir()
    width, height = 31, 23
    image = image_file(root / "buffered.ppm", width, height, [
        (24 + 7 * x, 28 + 8 * y, 20 + 3 * x + 4 * y) for y in range(height) for x in range(width)
    ])
    first = root / "buffered-first.json"
    svg = root / "buffered-first.svg"
    resumed = root / "buffered-resumed.json"
    continuous = root / "buffered-continuous.json"
    limit = 12
    options = ["--search", mode, "--max-triangles", limit, "--greedy-batch", 12,
               "--seed", 42, "--period", 1]
    run(image, *options, "--generations", 16, "-go", first, "-o", svg, engine=engine)
    checkpoint_data = json.loads(first.read_text())
    assert len(checkpoint_data["buffered"]["draft"]) > limit
    assert len(checkpoint_data["population"][0]) <= limit
    assert sum(e.tag.endswith("}polygon") for e in ElementTree.parse(svg).getroot()) <= limit
    run(image, "-gi", first, "--generations", 29, "-go", resumed, engine=engine)
    out, _ = run(image, *options, "--generations", 45, "-go", continuous, engine=engine)
    data = json.loads(continuous.read_text())
    assert data == json.loads(resumed.read_text())
    assert len(data["population"][0]) == limit
    assert "triangles (compress)" in out and "triangles (refine)" in out
    assert all(int(count) <= limit for count in re.findall(r"Best individual: (\d+)", out))

    if mode == "greedy-adaptive-cached":
        run(image, "-gi", first, "--search", "greedy-adaptive", "--generations", 29,
            "-go", resumed, engine=engine)
        switched = json.loads(resumed.read_text())
        assert switched == {**data, "search": "greedy-adaptive"}

    run(image, "-gi", first, "--search", "greedy-gradient", "--generations", 1,
        "-go", resumed, engine=engine)
    assert "buffered" not in json.loads(resumed.read_text())
    run(image, "-gi", resumed, "--search", mode, "--max-triangles", 4,
        "--generations", 1, "-go", continuous, engine=engine)
    imported = json.loads(continuous.read_text())
    assert len(imported["population"][0]) <= 4 < len(imported["buffered"]["draft"])

    if mode in ("greedy-adaptive", "greedy-adaptive-cached"):
        run(image, "-gi", resumed, "--search", mode, "--generations", 1, "-go", continuous, engine=engine)
        warm_start = json.loads(continuous.read_text())["buffered"]
        assert warm_start["phase"] == 3 and len(warm_start["draft"]) == limit


def buffered_color_refit_test(root, engine):
    width = height = 9
    under, over = (30, 180, 90), (210, 40, 140)
    image = image_file(root / "buffered-fit.ppm", width, height, [
        over if x + y <= 3 else under if x + y <= 8 else (0, 0, 0)
        for y in range(height) for x in range(width)
    ])
    drawing = [
        triangle((0, 0), (8, 0), (0, 8), (20, 40, 60, 255)),
        triangle((0, 0), (3, 0), (0, 3), (80, 70, 60, 255))
    ]
    saved = checkpoint(root / "buffered-fit.json", [drawing], width, height)
    data = json.loads(saved.read_text())
    data.update(search="greedy-buffered", maxTriangles=2, greedyBatch=8,
                buffered=dict(draft=drawing, phase=3, remaining=160))
    saved.write_text(json.dumps(data))
    out, _ = run(image, "-gi", saved, "--generations", 1, "--period", 1, engine=engine)
    assert "Best individual: 2 0.00" in out


def adaptive_layer_reuse_test(root, engine):
    width = height = 32
    color = (30, 180, 90)
    image = image_file(root / "reuse.ppm", width, height, [
        color if x + y <= 31 else (210, 40, 140)
        for y in range(height) for x in range(width)
    ])
    visible = triangle((0, 0), (31, 0), (0, 31), (*color, 255))
    covered = {**visible, "color": dict(zip("rgba", (255, 0, 0, 255)))}
    outside = triangle((-42, -3), (-10, 32), (-8, -14), (255, 0, 0, 255))

    for unused in (covered, outside):
        drawing = [unused, visible]
        saved = checkpoint(root / "reuse.json", [drawing], width, height)
        data = json.loads(saved.read_text())
        data.update(generation=3, search="greedy-adaptive-cached", maxTriangles=2, greedyBatch=64,
                    buffered=dict(draft=drawing, phase=3, remaining=156))
        saved.write_text(json.dumps(data))
        result = root / "reused.json"
        run(image, "-gi", saved, "--seed", 173, "--reuse-layers", "--generations", 1, "-go", result, engine=engine)
        best = json.loads(result.read_text())["population"][0]
        assert len(best) <= 2 and visible in best and unused not in best, (engine, unused, best)


EXE = str(Path(sys.argv[1]).resolve())
ENGINES = ["CUDA"] if "--cuda" in sys.argv[2:] else ["ST", "MT"]
with TemporaryDirectory(prefix="genalgo-test-") as temp:
    root = Path(temp)
    fitness_tests(root)
    if "ST" in ENGINES:
        evolution_tests(root)
        default_triangle_limit_test(root)
    for mode in ("greedy", "greedy-gradient"):
        greedy_tests(root, ENGINES[0], mode)
    greedy_color_refit_test(root, ENGINES[0])
    greedy_vertex_gradient_test(root, ENGINES[0])
    genetic_triangle_limit_test(root, ENGINES[0])
    greedy_pruning_test(root, ENGINES[0])
    for mode in ("greedy-buffered", "greedy-adaptive", "greedy-adaptive-cached"):
        buffered_search_test(root, ENGINES[0], mode)
    buffered_color_refit_test(root, ENGINES[0])
    adaptive_layer_reuse_test(root, ENGINES[0])
