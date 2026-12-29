"""Summarize the cross-family Granite run and the Qwen3.5 shrink fixes.

Reads result JSONs only (no Modal):
- vLLM serving-path capability eval (`*_vllm_capability_*.json`): MMLU-Pro n=1000,
  GSM8K n=300 (max_new_tokens=1024), IF n=20;
- HF capability eval for Granite (`*_capability_ibm-granite_*.json`);
- vLLM speed extras (`*_vllm_speed_*.json`) and Granite vLLM bench (`*_vllm_ibm-granite_*.json`);
- official retention gentle SuRe (`official_retention_hybrid_sure_gentle.json`) and original;
- HF quantized-cache probe (`*_hf_quant_cache_bench.json`).

Writes `experiments/results/fix_summary.json` and prints compact tables.
Run: python experiments/analyze_fix_summary.py
"""

from __future__ import annotations

import glob
import json
import math
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS = REPO_ROOT / "experiments" / "results"


def _mean(vals: list[float]) -> float:
    return sum(vals) / len(vals) if vals else float("nan")


def _std(vals: list[float]) -> float:
    if len(vals) < 2:
        return 0.0
    m = _mean(vals)
    return math.sqrt(sum((v - m) ** 2 for v in vals) / (len(vals) - 1))


def _load_vllm_cap() -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for path in sorted(glob.glob(str(RESULTS / "*_vllm_capability_*.json"))):
        p = json.loads(Path(path).read_text(encoding="utf-8"))
        cfg = p.get("config", {})
        if cfg.get("mmlu_n") != 1000 or cfg.get("gsm8k_n") != 300:
            continue
        key = f"{p['model_id']}|kv={p['kv_cache_dtype']}|q={p['quantization']}"
        entry = out.setdefault(key, {"model_id": p["model_id"], "kv": p["kv_cache_dtype"], "quant": p["quantization"], "seeds": {}})
        s = int(p["seed"])
        r = p["results"]
        entry["seeds"][s] = {
            "mmlu": float(r["mmlu_pro"]["accuracy"]),
            "gsm8k": float(r["gsm8k"]["accuracy"]),
            "gsm8k_trunc": int(r["gsm8k"].get("n_truncated", 0)),
            "gsm8k_non_trunc": r["gsm8k"].get("accuracy_non_truncated"),
            "if": float(r["instruction_following"]["accuracy"]) if "instruction_following" in r else None,
            "path": Path(path).name,
        }
    return out


def _load_hf_cap(pattern: str) -> dict[str, dict[int, dict[str, Any]]]:
    out: dict[str, dict[int, dict[str, Any]]] = {}
    for path in sorted(glob.glob(str(RESULTS / pattern))):
        if "_vllm_capability_" in Path(path).name:
            continue
        p = json.loads(Path(path).read_text(encoding="utf-8"))
        if "instruction_following" not in p.get("results", {}):
            continue
        if p.get("config", {}).get("mmlu_n") != 1000 or p.get("config", {}).get("gsm8k_n") != 300:
            continue
        key = f"{p['model_id']}|{p['quantize_weights']}"
        r = p["results"]
        out.setdefault(key, {})[int(p["seed"])] = {
            "mmlu": float(r["mmlu_pro"]["accuracy"]),
            "gsm8k": float(r["gsm8k"]["accuracy"]),
            "gsm8k_trunc": int(r["gsm8k"].get("n_truncated", 0)),
            "if": float(r["instruction_following"]["accuracy"]),
            "chat": float(r["chat_retention_static"]["forced_choice_acc"]),
            "recall4k": float(r["long_context_recall"]["4096"]["forced_choice_acc"]),
            "recall16k": float(r["long_context_recall"]["16384"]["forced_choice_acc"]),
            "path": Path(path).name,
        }
    return out


def _agg(seeds: dict[int, dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {"seeds": sorted(seeds)}
    for metric in ("mmlu", "gsm8k", "if", "chat", "recall4k", "recall16k"):
        vals = [v[metric] for v in seeds.values() if v.get(metric) is not None]
        out[metric] = {"mean": _mean(vals), "std": _std(vals), "n": len(vals)}
    return out


def _mcnemar(b: int, c: int, n: int) -> dict[str, float]:
    diff = (b - c) / n if n else 0.0
    disc = b + c
    var = (disc - (b - c) ** 2 / n) / (n**2) if n else 0.0
    se = math.sqrt(max(var, 0.0))
    z = (b - c) / math.sqrt(disc) if disc else 0.0
    return {"diff": diff, "ci95_half": 1.96 * se, "p_value": math.erfc(abs(z) / math.sqrt(2.0)), "b": b, "c": c, "n": n}


def _item_maps(payload: dict[str, Any], task: str) -> dict[str, bool]:
    out: dict[str, bool] = {}
    for item in payload["results"][task]["items"]:
        key = str(item["id"]) if task == "mmlu_pro" else str(item["question"])
        out[key] = bool(item["correct"])
    return out


def _paired_vllm(cand: dict[int, dict[str, Any]], ref: dict[int, dict[str, Any]]) -> dict[str, Any]:
    common = sorted(set(cand) & set(ref))
    out: dict[str, Any] = {"seeds": common}
    for task in ("mmlu_pro", "gsm8k"):
        pb = pc = pn = 0
        for s in common:
            a = _item_maps(cand[s], task)
            b = _item_maps(ref[s], task)
            keys = sorted(set(a) & set(b))
            pb += sum(1 for k in keys if a[k] and not b[k])
            pc += sum(1 for k in keys if b[k] and not a[k])
            pn += len(keys)
        out[task] = _mcnemar(pb, pc, pn)
    return out


def main() -> None:
    vcap = _load_vllm_cap()
    hf = _load_hf_cap("*_capability_*.json")
    # Raw vLLM payloads for paired item comparisons
    vraw: dict[tuple[str, str, str], dict[int, dict[str, Any]]] = {}
    for path in sorted(glob.glob(str(RESULTS / "*_vllm_capability_*.json"))):
        p = json.loads(Path(path).read_text(encoding="utf-8"))
        cfg = p.get("config", {})
        if cfg.get("mmlu_n") != 1000 or cfg.get("gsm8k_n") != 300:
            continue
        key = (p["model_id"], p["kv_cache_dtype"], p["quantization"])
        vraw.setdefault(key, {})[int(p["seed"])] = p

    summary: dict[str, Any] = {"vllm_capability": {}, "hf_capability": {}, "speed": {}, "retention": {}, "hf_quant_cache": {}}
    print("=== vLLM serving-path capability (MMLU-Pro n=1000, GSM8K n=300 max_new=1024, IF n=20) ===")
    for key, entry in sorted(vcap.items()):
        agg = _agg(entry["seeds"])
        summary["vllm_capability"][key] = agg
        print(
            f"{key:60s} seeds={agg['seeds']} MMLU {agg['mmlu']['mean']:.4f}  "
            f"GSM8K {agg['gsm8k']['mean']:.4f}  IF {agg['if']['mean']:.4f}"
        )

    print("=== HF capability (Granite pair; MMLU 1000, GSM8K 300 max_new=1024, IF 20) ===")
    for key, seeds in sorted(hf.items()):
        if "ibm-granite" not in key:
            continue
        agg = _agg(seeds)
        summary["hf_capability"][key] = agg
        print(
            f"{key:55s} MMLU {agg['mmlu']['mean']:.4f}+/-{agg['mmlu']['std']:.4f}  "
            f"GSM8K {agg['gsm8k']['mean']:.4f}+/-{agg['gsm8k']['std']:.4f}  "
            f"IF {agg['if']['mean']:.4f}  chat {agg['chat']['mean']:.4f}  "
            f"recall4k {agg['recall4k']['mean']:.4f}  recall16k {agg['recall16k']['mean']:.4f}"
        )

    print("=== vLLM speed extras (Qwen3.5-4B AWQ + fp8 KV + bf16 state) ===")
    for path in sorted(glob.glob(str(RESULTS / "*_vllm_speed_*.json"))):
        p = json.loads(Path(path).read_text(encoding="utf-8"))
        row = {
            "variant": p["variant"],
            "model_id": p["model_id"],
            "contexts": [
                {"L": c["context_length"], "prefill": c["prefill_tokens_per_sec"], "decode": c["decode_tokens_per_sec"]}
                for c in p["contexts"]
            ],
            "throughput": p.get("throughput", []),
            "file": Path(path).name,
        }
        summary["speed"][f"{p['variant']}::{Path(path).stem}"] = row
        print(
            f"{p['variant']:18s} "
            + " ".join(f"L{c['L']}:{c['prefill']:.0f}/{c['decode']:.1f}" for c in row["contexts"])
            + (
                "  throughput="
                + ",".join(f"L{t['context_length']}:{t['output_tokens_per_sec']:.1f}" for t in row["throughput"])
                if row["throughput"]
                else ""
            )
        )

    print("=== SuRe replay schedule comparison (Qwen3.5-4B official slice) ===")
    for name, fname in (
        ("aggressive_30steps_lr5e-4", "official_retention_hybrid.json"),
        ("gentle_5steps_lr1e-4", "official_retention_hybrid_sure_gentle.json"),
    ):
        path = RESULTS / fname
        if not path.exists():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        entry = payload.get("Qwen/Qwen3.5-4B")
        if not entry:
            continue
        row = {
            "locomo_static": entry["locomo"]["summary"]["static"],
            "locomo_sure": entry["locomo"]["summary"]["sure_replay"],
            "mab_static": entry["memory_agent_bench"]["summary"]["static"],
            "mab_sure": entry["memory_agent_bench"]["summary"]["sure_replay"],
        }
        summary["retention"][name] = row
        print(
            f"{name:28s} LoCoMo static {row['locomo_static']['mean_score']:.4f} -> sure {row['locomo_sure']['mean_score']:.4f} "
            f"(noctx {row['locomo_static']['mean_noctx_score']:.4f} -> {row['locomo_sure']['mean_noctx_score']:.4f}); "
            f"MAB static {row['mab_static']['full_substring_exact_match']:.2f} -> sure {row['mab_sure']['full_substring_exact_match']:.2f}"
        )

    print("=== HF custom hybrid cache probe (Qwen3.5-4B) ===")
    probes = sorted(glob.glob(str(RESULTS / "*_hf_quant_cache_bench.json")), key=lambda p: Path(p).stat().st_mtime)
    if probes:
        latest = json.loads(Path(probes[-1]).read_text(encoding="utf-8"))
        for variant, r in latest["results"].items():
            summary["hf_quant_cache"][variant] = {
                "nll": r["continuation_mean_nll"],
                "greedy_match": r.get("greedy_match_vs_default"),
                "bytes_1k": r["cache_bytes_at_prompt"].get("total_bytes"),
                "bytes_4k": r["cache_bytes_at_long_prompt"].get("total_bytes"),
            }
            print(
                f"{variant:26s} NLL {r['continuation_mean_nll']:.4f}  greedy_match {r.get('greedy_match_vs_default')}  "
                f"bytes@1k {r['cache_bytes_at_prompt'].get('total_bytes')}  bytes@4k {r['cache_bytes_at_long_prompt'].get('total_bytes')}"
            )

    print("=== paired vLLM capability diffs (candidate minus reference, same seeds) ===")
    paired_specs = [
        ("Qwen3.5 bf16 - baseline", ("Qwen/Qwen3.5-4B", "auto", "auto"), ("Qwen/Qwen3-4B-Instruct-2507", "auto", "auto")),
        ("QuantTrio AWQ - bf16", ("QuantTrio/Qwen3.5-4B-AWQ", "fp8", "auto"), ("Qwen/Qwen3.5-4B", "auto", "auto")),
        ("Hob-forge FP8 - bf16", ("Hob-forge/Qwen3.5-4B-FP8", "auto", "auto"), ("Qwen/Qwen3.5-4B", "auto", "auto")),
        ("fp8 KV - bf16", ("Qwen/Qwen3.5-4B", "fp8", "auto"), ("Qwen/Qwen3.5-4B", "auto", "auto")),
        ("int8 KV - bf16", ("Qwen/Qwen3.5-4B", "int8_per_token_head", "auto"), ("Qwen/Qwen3.5-4B", "auto", "auto")),
        ("int4 KV - bf16", ("Qwen/Qwen3.5-4B", "int4_per_token_head", "auto"), ("Qwen/Qwen3.5-4B", "auto", "auto")),
        ("Granite hybrid FP8 - bf16", ("ibm-granite/granite-4.0-h-micro", "auto", "fp8"), ("ibm-granite/granite-4.0-h-micro", "auto", "auto")),
        ("Granite dense FP8 - bf16", ("ibm-granite/granite-4.0-micro", "auto", "fp8"), ("ibm-granite/granite-4.0-micro", "auto", "auto")),
        ("Granite hybrid int8 KV - bf16", ("ibm-granite/granite-4.0-h-micro", "int8_per_token_head", "auto"), ("ibm-granite/granite-4.0-h-micro", "auto", "auto")),
        ("Granite hybrid int4 KV - bf16", ("ibm-granite/granite-4.0-h-micro", "int4_per_token_head", "auto"), ("ibm-granite/granite-4.0-h-micro", "auto", "auto")),
    ]
    summary["paired_vllm"] = {}
    for label, cand_key, ref_key in paired_specs:
        if cand_key not in vraw or ref_key not in vraw:
            continue
        res = _paired_vllm(vraw[cand_key], vraw[ref_key])
        summary["paired_vllm"][label] = res
        print(
            f"{label:28s} seeds={res['seeds']} "
            f"MMLU {res['mmlu_pro']['diff']*100:+.2f}% +/-{res['mmlu_pro']['ci95_half']*100:.2f} p={res['mmlu_pro']['p_value']:.4f}  "
            f"GSM8K {res['gsm8k']['diff']*100:+.2f}% +/-{res['gsm8k']['ci95_half']*100:.2f} p={res['gsm8k']['p_value']:.4f}"
        )

    out = RESULTS / "fix_summary.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("WROTE", out)


if __name__ == "__main__":
    main()
