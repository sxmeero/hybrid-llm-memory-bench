"""Probe vLLM 0.36 for supported KV-cache dtype options (esp. int8 / per-token-head).

Runs on CPU in the vLLM benchmark image (no GPU needed): introspects the installed
``vllm`` package for accepted ``kv_cache_dtype`` values and any int8/per-token-head
KV-cache support. Writes ``experiments/results/vllm_kv_dtype_probe.json``.

Run: modal run experiments/vllm_probe.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.0-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .uv_pip_install("vllm==0.36.0", "huggingface-hub", "hf-transfer")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_dir(str(REPO_ROOT / "src" / "plastic_core"), "/root/plastic_core")
)

app = modal.App("plastic-core-vllm-probe")


@app.function(image=image, timeout=15 * 60)
def probe_kv_dtypes() -> dict:
    import vllm

    pkg = Path(vllm.__file__).resolve().parent
    patterns = [
        "int8_per_token_head",
        "fp8_per_token_head",
        "kv_cache_dtype",
        "int8",
    ]
    matches: dict[str, list[str]] = {p: [] for p in patterns}
    files_scanned = 0
    for path in pkg.rglob("*.py"):
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        files_scanned += 1
        rel = str(path.relative_to(pkg))
        for i, line in enumerate(text.splitlines(), start=1):
            stripped = line.strip()
            for pat in patterns:
                if pat in stripped:
                    if pat == "int8" and "kv" not in stripped.lower() and "cache" not in stripped.lower():
                        continue
                    if len(matches[pat]) < 120:
                        matches[pat].append(f"{rel}:{i}: {stripped[:220]}")

    # CacheConfig surface
    cache_config_info: dict = {}
    try:
        from vllm.config import CacheConfig

        annotations = getattr(CacheConfig, "__annotations__", {})
        cache_config_info["annotations"] = {k: str(v) for k, v in annotations.items()}
        try:
            import inspect

            src = inspect.getsource(CacheConfig)
            cache_config_info["source_lines"] = [
                line
                for line in src.splitlines()
                if any(
                    key in line
                    for key in ("kv_cache_dtype", "int8", "fp8", "per_token", "allowed", "choices")
                )
            ][:80]
        except Exception as exc:
            cache_config_info["source_error"] = f"{type(exc).__name__}: {exc}"
    except Exception as exc:
        cache_config_info["import_error"] = f"{type(exc).__name__}: {exc}"

    # Search for enum / literal validation of kv cache dtype.
    validation_lines: list[str] = []
    rx = re.compile(r"kv_cache_dtype.*(int8|fp8|choices|allowed|in \(|not in)", re.IGNORECASE)
    for path in pkg.rglob("*.py"):
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        rel = str(path.relative_to(pkg))
        for i, line in enumerate(text.splitlines(), start=1):
            if rx.search(line):
                if len(validation_lines) < 100:
                    validation_lines.append(f"{rel}:{i}: {line.strip()[:240]}")

    return {
        "vllm_version": vllm.__version__,
        "vllm_package_path": str(pkg),
        "files_scanned": files_scanned,
        "matches": matches,
        "cache_config": cache_config_info,
        "validation_lines": validation_lines,
    }


@app.local_entrypoint()
def main() -> None:
    payload = probe_kv_dtypes.remote()
    out_dir = REPO_ROOT / "experiments" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "vllm_kv_dtype_probe.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("VLLM_VERSION", payload["vllm_version"])
    for pat in ("int8_per_token_head", "fp8_per_token_head"):
        print(pat, "matches:", len(payload["matches"][pat]))
        for line in payload["matches"][pat][:10]:
            print("  ", line)
    print("KV_CACHE_DTYPE matches (first 30):")
    for line in payload["matches"]["kv_cache_dtype"][:30]:
        print("  ", line)
    print("VALIDATION lines (first 30):")
    for line in payload["validation_lines"][:30]:
        print("  ", line)
    print("WROTE", out_path)


if __name__ == "__main__":
    app.run()
