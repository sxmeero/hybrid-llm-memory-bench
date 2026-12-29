"""Paired multi-seed analysis for the Granite 4.0 cross-family pair.

Reads ``experiments/results/*_capability_ibm-granite_*.json`` for the four configs:
dense bf16 (baseline), dense NF4, hybrid bf16, hybrid NF4 (MMLU-Pro n=1000, GSM8K n=300,
seeds 0/1/2). Pairs identical items within each seed and reports per-seed and pooled paired
differences with McNemar normal-approximation CIs and p-values, plus IF / chat-retention /
long-context recall summaries.

Run: python experiments/analyze_granite_multiseed.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from analyze_capability_multiseed import _item_map, _mcnemar_stats

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS = REPO_ROOT / "experiments" / "results"

CONFIGS: dict[str, tuple[str, str]] = {
    "dense_bf16": ("ibm-granite_granite-4p0-micro", "none"),
    "dense_nf4": ("ibm-granite_granite-4p0-micro", "nf4"),
    "hybrid_bf16": ("ibm-granite_granite-4p0-h-micro", "none"),
    "hybrid_nf4": ("ibm-granite_granite-4p0-h-micro", "nf4"),
}

PAIRS = [
    ("hybrid_bf16", "dense_bf16"),
    ("hybrid_nf4", "dense_bf16"),
    ("hybrid_nf4", "hybrid_bf16"),
    ("dense_nf4", "dense_bf16"),
]


def _load() -> dict[str, dict[int, dict[str, Any]]]:
    grouped: dict[str, dict[int, dict[str, Any]]] = {name: {} for name in CONFIGS}
    for path in sorted(RESULTS.glob("*_capability_ibm-granite_*.json")):
        if "_vllm_capability_" in path.name:
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        if "instruction_following" not in payload.get("results", {}):
            continue
        if payload.get("config", {}).get("mmlu_n") != 1000:
            continue
        if payload.get("config", {}).get("gsm8k_n") != 300:
            continue
        slug = payload["model_id"].replace("/", "_").replace(".", "p")
        quant = payload["quantize_weights"]
        for name, (want_slug, want_quant) in CONFIGS.items():
            if slug == want_slug and quant == want_quant:
                seed = int(payload["seed"])
                if seed in grouped[name]:
                    raise ValueError(f"duplicate seed {seed} for {name}: {path.name}")
                payload["_path"] = path.name
                grouped[name][seed] = payload
    return grouped


def _mean_std(values: list[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    mean = sum(values) / len(values)
    std = math.sqrt(sum((v - mean) ** 2 for v in values) / (len(values) - 1)) if len(values) > 1 else 0.0
    return mean, std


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
            mean, std = _mean_std([v["accuracy"] for v in per_seed.values()])
            entry[task] = {"per_seed": per_seed, "mean": mean, "std": std}
        for task, getter in (
            ("instruction_following", lambda r: float(r["instruction_following"]["accuracy"])),
            ("chat_retention_static", lambda r: float(r["chat_retention_static"]["forced_choice_acc"])),
            ("long_ctx_4k", lambda r: float(r["long_context_recall"]["4096"]["forced_choice_acc"])),
            ("long_ctx_16k", lambda r: float(r["long_context_recall"]["16384"]["forced_choice_acc"])),
        ):
            per_seed = {str(s): getter(grouped[name][s]["results"]) for s in seeds}
            mean, std = _mean_std(list(per_seed.values()))
            entry[task] = {"per_seed": per_seed, "mean": mean, "std": std}
        summary["accuracy"][name] = entry

    for cand, ref in PAIRS:
        pair_entry: dict[str, Any] = {}
        common_seeds = sorted(set(grouped[cand]) & set(grouped[ref]))
        for task in ("mmlu_pro", "gsm8k"):
            per_seed = {}
            pooled_b = pooled_c = pooled_n = 0
            for s in common_seeds:
                cand_items = _item_map(task, grouped[cand][s]["results"][task]["items"])
                ref_items = _item_map(task, grouped[ref][s]["results"][task]["items"])
                keys = sorted(set(cand_items) & set(ref_items))
                if len(keys) != len(cand_items) or len(keys) != len(ref_items):
                    raise ValueError(f"item key mismatch {cand} vs {ref} seed {s} task {task}")
                b = sum(1 for k in keys if cand_items[k] and not ref_items[k])
                c = sum(1 for k in keys if ref_items[k] and not cand_items[k])
                per_seed[str(s)] = _mcnemar_stats(b, c, len(keys))
                pooled_b += b
                pooled_c += c
                pooled_n += len(keys)
            pair_entry[task] = {
                "per_seed": per_seed,
                "pooled": _mcnemar_stats(pooled_b, pooled_c, pooled_n),
            }
        # IF paired by prompt name
        if grouped[cand][common_seeds[0]]["results"]["instruction_following"]["items"]:
            per_seed_if = {}
            pb = pc = pn = 0
            for s in common_seeds:
                c_map = {it["name"]: bool(it["passed"]) for it in grouped[cand][s]["results"]["instruction_following"]["items"]}
                r_map = {it["name"]: bool(it["passed"]) for it in grouped[ref][s]["results"]["instruction_following"]["items"]}
                keys = sorted(set(c_map) & set(r_map))
                b = sum(1 for k in keys if c_map[k] and not r_map[k])
                c = sum(1 for k in keys if r_map[k] and not c_map[k])
                per_seed_if[str(s)] = _mcnemar_stats(b, c, len(keys))
                pb += b
                pc += c
                pn += len(keys)
            pair_entry["instruction_following"] = {
                "per_seed": per_seed_if,
                "pooled": _mcnemar_stats(pb, pc, pn),
            }
        summary["paired"][f"{cand}_minus_{ref}"] = pair_entry

    out_path = RESULTS / "granite_multiseed_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("=== accuracy (mean +/- std over seeds) ===")
    for name in CONFIGS:
        a = summary["accuracy"][name]
        print(
            f"{name:12s} MMLU {a['mmlu_pro']['mean']:.4f} +/- {a['mmlu_pro']['std']:.4f}  "
            f"GSM8K {a['gsm8k']['mean']:.4f} +/- {a['gsm8k']['std']:.4f}  "
            f"IF {a['instruction_following']['mean']:.4f}  "
            f"chat {a['chat_retention_static']['mean']:.4f}  "
            f"recall4k {a['long_ctx_4k']['mean']:.4f}  recall16k {a['long_ctx_16k']['mean']:.4f}  "
            f"seeds={summary['seeds_available'][name]}"
        )
    print("=== paired diffs (candidate minus reference) ===")
    for cand, ref in PAIRS:
        pe = summary["paired"][f"{cand}_minus_{ref}"]
        for task in ("mmlu_pro", "gsm8k", "instruction_following"):
            if task not in pe:
                continue
            p = pe[task]["pooled"]
            print(
                f"{cand}_minus_{ref:11s} {task:20s} pooled {p['diff']*100:+.2f}% +/-{p['ci95_half']*100:.2f}% "
                f"p={p['p_value']:.4f} [{p['b_cand_only']}/{p['c_ref_only']} n={p['n']}]"
            )
    print("WROTE", out_path)


if __name__ == "__main__":
    main()
