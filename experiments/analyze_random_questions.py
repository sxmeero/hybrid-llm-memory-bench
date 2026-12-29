"""Summarize ``*_random_<model_key>_s<seed>.json`` results into tables/markdown."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

RESULTS = Path(__file__).resolve().parent / "results"

ORDER = [
    "qwen35_bf16",
    "nemotron3_nano_4b_bf16",
    "qwen35_nf4",
    "qwen35_quanttrio_awq",
    "qwen35_hobforge_fp8",
    "granite_h_micro_fp8",
]


def load_latest(seed: int = 20261228) -> dict[str, dict[str, Any]]:
    found: dict[str, dict[str, Any]] = {}
    for path in sorted(RESULTS.glob(f"*_random_*_s{seed}.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        key = payload.get("model_key")
        if not key:
            continue
        found[key] = payload
    return found


def main() -> None:
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 20261228
    data = load_latest(seed)
    if not data:
        raise SystemExit(f"no random eval results found for seed {seed}")
    keys = [k for k in ORDER if k in data] + [k for k in data if k not in ORDER]
    print("MODEL RESULTS")
    header = ["model", "size", "backend", "passed/n", "accuracy"]
    print(" | ".join(header))
    print(" | ".join(["---"] * len(header)))
    for key in keys:
        d = data[key]
        r = d["results"]
        print(
            " | ".join(
                [
                    str(d["label"]),
                    str(d.get("size", "")),
                    str(d.get("backend", "")),
                    f"{r['passed']}/{r['n']}",
                    f"{r['accuracy']:.1%}",
                ]
            )
        )

    print("\nBY CATEGORY (correct/n)")
    cats = sorted({c for d in data.values() for c in d["results"]["by_category"]})
    print("category | " + " | ".join(keys))
    print("--- | " + " | ".join(["---"] * len(keys)))
    for cat in cats:
        row = []
        for key in keys:
            c = data[key]["results"]["by_category"].get(cat)
            row.append(f"{c['correct']}/{c['n']}" if c else "-")
        print(f"{cat} | " + " | ".join(row))

    qids: list[str] = []
    for key in keys:
        for item in data[key]["results"]["items"]:
            if item["id"] not in qids:
                qids.append(item["id"])
    by_id = {key: {it["id"]: it for it in data[key]["results"]["items"]} for key in keys}
    print("\nPER QUESTION (P=pass, .=fail)")
    print("question | category | " + " | ".join(keys))
    print("--- | --- | " + " | ".join(["---"] * len(keys)))
    for qid in qids:
        cat = next((by_id[k][qid]["category"] for k in keys if qid in by_id[k]), "")
        row = []
        for key in keys:
            item = by_id[key].get(qid)
            row.append("P" if item and item["passed"] else ".")
        print(f"{qid} | {cat} | " + " | ".join(row))

    print("\nFAILURES")
    for key in keys:
        fails = [it for it in data[key]["results"]["items"] if not it["passed"]]
        print(f"\n[{data[key]['label']}] {len(fails)} failures")
        for it in fails:
            gen = str(it.get("generation", "")).replace("\n", "\\n")[:160]
            print(f"  {it['id']}: {it['detail']} | gen={gen!r}")

    summary = {
        "seed": seed,
        "models": {
            key: {
                "label": data[key]["label"],
                "model_id": data[key]["model_id"],
                "quantization": data[key].get("quantization"),
                "kv_cache_dtype": data[key].get("kv_cache_dtype"),
                "size": data[key].get("size"),
                "backend": data[key].get("backend"),
                "passed": data[key]["results"]["passed"],
                "n": data[key]["results"]["n"],
                "accuracy": data[key]["results"]["accuracy"],
                "by_category": data[key]["results"]["by_category"],
                "wall_seconds": data[key].get("wall_seconds"),
            }
            for key in keys
        },
    }
    out = RESULTS / f"random_questions_summary_s{seed}.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nWROTE", out)


if __name__ == "__main__":
    main()
