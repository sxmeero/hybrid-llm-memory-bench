"""Paired multi-seed analysis for the capability gate (local, no Modal).

Reads ``experiments/results/*_capability_*.json`` for the four locked-recipe configs
(baseline, hybrid bf16, hybrid NF4, hybrid AWQ) at MMLU-Pro n=1000 / GSM8K n=300,
pairs identical items within each seed (same seed => same sampled rows), and reports
per-seed and pooled paired differences with McNemar normal-approximation CIs and p-values.

Run: python experiments/analyze_capability_multiseed.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS = REPO_ROOT / "experiments" / "results"

CONFIGS: dict[str, tuple[str, str]] = {
    "baseline": ("Qwen_Qwen3-4B-Instruct-2507", "none"),
    "bf16": ("Qwen_Qwen3p5-4B", "none"),
    "nf4": ("Qwen_Qwen3p5-4B", "nf4"),
    "awq": ("cyankiwi_Qwen3p5-4B-AWQ-4bit", "awq"),
}

PAIRS = [
    ("bf16", "baseline"),
    ("nf4", "baseline"),
    ("awq", "baseline"),
    ("nf4", "bf16"),
    ("awq", "bf16"),
]


def _normal_two_sided_p(z: float) -> float:
    return math.erfc(abs(z) / math.sqrt(2.0))


def _mcnemar_stats(b: int, c: int, n: int) -> dict[str, Any]:
    diff = (b - c) / n if n else 0.0
    discordant = b + c
    var = (discordant - (b - c) ** 2 / n) / (n**2) if n else 0.0
    se = math.sqrt(max(var, 0.0))
    z = (b - c) / math.sqrt(discordant) if discordant > 0 else 0.0
    return {
        "n": n,
        "b_cand_only": b,
        "c_ref_only": c,
        "diff": diff,
        "ci95_half": 1.96 * se,
        "ci95_low": diff - 1.96 * se,
        "ci95_high": diff + 1.96 * se,
        "p_value": _normal_two_sided_p(z) if discordant > 0 else 1.0,
    }


def _item_map(task: str, items: list[dict[str, Any]]) -> dict[str, bool]:
    out: dict[str, bool] = {}
    for item in items:
        if task == "mmlu_pro":
            key = str(item["id"])
        else:
            key = str(item["question"])
        if key in out:
            raise ValueError(f"duplicate {task} item key {key!r}")
        out[key] = bool(item["correct"])
    return out


def _load() -> dict[str, dict[int, dict[str, Any]]]:
    grouped: dict[str, dict[int, dict[str, Any]]] = {name: {} for name in CONFIGS}
    # One result per (slug, quant, seed): prefer the higher GSM8K max_new when old
    # 512-token-cap and fixed 1024-token-cap runs coexist.
    best: dict[tuple[str, str, int], tuple[int, Path, dict[str, Any]]] = {}
    for path in sorted(RESULTS.glob("*_capability_*.json")):
        if "_vllm_capability_" in path.name:
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        cfg = payload.get("config", {})
        if cfg.get("mmlu_n") != 1000 or cfg.get("gsm8k_n") != 300:
            continue
        quant = payload.get("quantize_weights")
        if quant is None:
            continue
        slug = payload["model_id"].replace("/", "_").replace(".", "p")
        seed = int(payload["seed"])
        max_new = int(cfg.get("gsm8k_max_new", 0))
        key = (slug, quant, seed)
        prev = best.get(key)
        if prev is None or max_new > prev[0]:
            best[key] = (max_new, path, payload)
    for (slug, quant, seed), (_max_new, path, payload) in sorted(best.items()):
        for name, (want_slug, want_quant) in CONFIGS.items():
            if slug == want_slug and quant == want_quant:
                payload["_path"] = path.name
                grouped[name][seed] = payload
    return grouped


def main() -> None:
    grouped = _load()
    summary: dict[str, Any] = {
        "configs": {},
        "seeds_available": {name: sorted(seeds) for name, seeds in grouped.items()},
        "accuracy": {},
        "paired": {},
    }
    for name in CONFIGS:
        seeds = sorted(grouped[name])
        summary["configs"][name] = {
            "model_id": CONFIGS[name][0],
            "quantize_weights": CONFIGS[name][1],
            "files": {str(s): grouped[name][s]["_path"] for s in seeds},
        }
        entry: dict[str, Any] = {}
        for task in ("mmlu_pro", "gsm8k"):
            per_seed = {}
            for s in seeds:
                res = grouped[name][s]["results"][task]
                per_seed[str(s)] = {
                    "accuracy": float(res["accuracy"]),
                    "n": int(res["n"]),
                    "n_truncated": res.get("n_truncated"),
                    "accuracy_non_truncated": res.get("accuracy_non_truncated"),
                }
            accs = [v["accuracy"] for v in per_seed.values()]
            mean = sum(accs) / len(accs) if accs else 0.0
            std = (
                math.sqrt(sum((a - mean) ** 2 for a in accs) / (len(accs) - 1))
                if len(accs) > 1
                else 0.0
            )
            entry[task] = {"per_seed": per_seed, "mean": mean, "std": std}
        summary["accuracy"][name] = entry

    for cand, ref in PAIRS:
        pair_entry: dict[str, Any] = {}
        common_seeds = sorted(set(grouped[cand]) & set(grouped[ref]))
        for task in ("mmlu_pro", "gsm8k"):
            per_seed = {}
            pooled_b = pooled_c = pooled_n = 0
            seen_keys: set[str] = set()
            overlap_items = 0
            for s in common_seeds:
                cand_items = _item_map(task, grouped[cand][s]["results"][task]["items"])
                ref_items = _item_map(task, grouped[ref][s]["results"][task]["items"])
                keys = sorted(set(cand_items) & set(ref_items))
                if len(keys) != len(cand_items) or len(keys) != len(ref_items):
                    raise ValueError(
                        f"unpaired items {cand} vs {ref} seed {s} task {task}: "
                        f"{len(cand_items)}/{len(ref_items)}/{len(keys)}"
                    )
                b = sum(1 for k in keys if cand_items[k] and not ref_items[k])
                c = sum(1 for k in keys if not cand_items[k] and ref_items[k])
                per_seed[str(s)] = _mcnemar_stats(b, c, len(keys))
                pooled_b += b
                pooled_c += c
                pooled_n += len(keys)
                overlap_items += sum(1 for k in keys if k in seen_keys)
                seen_keys.update(keys)
            pair_entry[task] = {
                "per_seed": per_seed,
                "pooled": _mcnemar_stats(pooled_b, pooled_c, pooled_n),
                "pooled_distinct_items": len(seen_keys),
                "pooled_repeated_item_occurrences": overlap_items,
            }
        summary["paired"][f"{cand}_minus_{ref}"] = pair_entry

    out_path = RESULTS / "capability_multiseed_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=== accuracy (mean +/- std over seeds) ===")
    for name in CONFIGS:
        m = summary["accuracy"][name]
        print(
            f"{name:8s} MMLU {m['mmlu_pro']['mean']:.4f} +/- {m['mmlu_pro']['std']:.4f}  "
            f"GSM8K {m['gsm8k']['mean']:.4f} +/- {m['gsm8k']['std']:.4f}  "
            f"seeds={summary['seeds_available'][name]}"
        )
    print("=== paired diffs (candidate minus reference) ===")
    for pair_key, entry in summary["paired"].items():
        for task in ("mmlu_pro", "gsm8k"):
            pooled = entry[task]["pooled"]
            per_seed = entry[task]["per_seed"]
            seeds_txt = " ".join(
                f"s{s}={v['diff']:+.4f}(p={v['p_value']:.3f})"
                for s, v in sorted(per_seed.items())
            )
            print(
                f"{pair_key:22s} {task:8s} pooled {pooled['diff']:+.4f} "
                f"+/-{pooled['ci95_half']:.4f} p={pooled['p_value']:.4f} "
                f"[{pooled['b_cand_only']}/{pooled['c_ref_only']} n={pooled['n']}] {seeds_txt}"
            )
    print("WROTE", out_path)


if __name__ == "__main__":
    main()
