"""Print the team conv2 stack test tables from the confirm JSON files.

Usage: summarise_conv2_stack.py <dir> (holds conv2_{mnist,fashion}_{spike,analog}.json)
"""

import json
import statistics
import sys
from pathlib import Path

ROWS = [
    ("learned_concat", "spike"), ("learned_layer2_only", "spike"),
    ("sampled_concat", "spike"), ("sampled_layer2_only", "spike"),
    ("random_concat", "spike"), ("random_layer2_only", "spike"),
    ("layer1_only", "spike"), ("shuffled_labels_concat", "spike"),
    ("learned_concat", "analog"), ("learned_layer2_only", "analog"),
    ("layer1_only", "analog"),
]


def per_seed(data, key):
    return [100 * r[key]["acc"] for r in data["seed_results"]]


def fmt(values):
    sd = statistics.stdev(values) if len(values) > 1 else 0.0
    return f"{statistics.mean(values):.2f} ± {sd:.2f}"


def main():
    root = Path(sys.argv[1])
    data = {(s, p): json.loads((root / f"conv2_{s}_{p}.json").read_text())
            for s in ("mnist", "fashion") for p in ("spike", "analog")
            if (root / f"conv2_{s}_{p}.json").exists()}
    print("| row | MNIST | Fashion | MNIST per seed | Fashion per seed |")
    for key, part in ROWS:
        cells = []
        seeds = []
        for s in ("mnist", "fashion"):
            if (s, part) not in data:
                cells.append("—")
                seeds.append("—")
                continue
            v = per_seed(data[(s, part)], key)
            cells.append(fmt(v))
            seeds.append(", ".join(f"{x:.2f}" for x in v))
        print(f"| {part} {key} | {cells[0]} | {cells[1]} | {seeds[0]} | {seeds[1]} |")
    print("\nPaired differences (per seed, then mean):")
    pairs = [
        ("learned_concat", "sampled_concat", "spike", "spike"),
        ("learned_layer2_only", "sampled_layer2_only", "spike", "spike"),
        ("learned_concat", "random_concat", "spike", "spike"),
        ("learned_concat", "layer1_only", "spike", "spike"),
        ("learned_concat", "learned_concat", "analog", "spike"),
        ("layer1_only", "layer1_only", "analog", "spike"),
    ]
    for a, b, pa, pb in pairs:
        for s in ("mnist", "fashion"):
            if (s, pa) in data and (s, pb) in data:
                left, right = per_seed(data[(s, pa)], a), per_seed(data[(s, pb)], b)
                d = [x - y for x, y in zip(left, right, strict=True)]
                print(f"{s:8s} {pa} {a} − {pb} {b}: "
                      f"{', '.join(f'{x:+.2f}' for x in d)}; mean {statistics.mean(d):+.2f}")
    print("\nDiagnostics (seed 0):")
    for (s, p), d in data.items():
        r = d["seed_results"][0]
        a = r["activity"]
        l2 = {k: v for k, v in a.items() if isinstance(v, dict)}
        print(s, p, {k: round(v, 3) for k, v in a.items() if not isinstance(v, dict)})
        for k, v in l2.items():
            print("   ", k, {kk: (round(vv, 4) if isinstance(vv, float) else vv)
                             for kk, vv in v.items() if kk != "usage_sorted"},
                  "usage min/median/max",
                  min(v["usage_sorted"]), sorted(v["usage_sorted"])[len(v["usage_sorted"]) // 2],
                  max(v["usage_sorted"]))
        for seed_row in d["seed_results"]:
            l2d = seed_row["layer2_dictionary"]
            hist = l2d["win_histogram"]
            l1_never = seed_row["layer1_dictionary"]["never_won"]
            print("    seed", seed_row["seed"], "l1 never_won", l1_never,
                  "l2 never_won", l2d["never_won"], "max_win_share", round(l2d["max_win_share"], 4),
                  "wins min/med/max", min(hist), sorted(hist)[len(hist) // 2], max(hist),
                  "encode_s", round(seed_row["encode_seconds"]),
                  "l2_learn_s", round(l2d["seconds"]))


if __name__ == "__main__":
    main()
