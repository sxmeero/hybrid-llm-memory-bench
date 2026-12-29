"""One-off GPU speed check for Ternary-Bonsai-2.5-27B PTQ1_0 on Modal L4.

Uses PrismML's prebuilt linux-cuda-12.8 binaries (pinned prism-b12397-30256a2) and
downloads the 5.99 GB GGUF into ephemeral disk. No Modal volume copy, no server left running.

Run:
    modal run experiments/bonsai_gpu_bench.py
"""
from __future__ import annotations

import glob
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_URL = (
    "https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF/resolve/main/"
    "Ternary-Bonsai-2.5-27B-PTQ1_0.gguf"
)
MODEL_SIZE = 5_993_834_848
BIN_URL = (
    "https://github.com/PrismML-Eng/llama.cpp/releases/download/"
    "prism-b12397-30256a2/llama-prism-b12397-30256a2-bin-linux-cuda-12.8-x64.tar.gz"
)

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.0-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .apt_install("curl", "ca-certificates", "tar", "libgomp1")
    .run_commands(
        "mkdir -p /opt/prism && "
        f"curl -fsSL --retry 3 {BIN_URL} -o /tmp/prism.tar.gz && "
        "tar -xzf /tmp/prism.tar.gz -C /opt/prism && rm -f /tmp/prism.tar.gz",
        "find /opt/prism -maxdepth 4 -type f \\( -name 'llama-bench' -o -name 'llama-cli' \\) | sort",
    )
)

app = modal.App("plastic-core-bonsai-gpu-bench")


@app.function(image=image, gpu="L40S", timeout=600)
def run_bench() -> dict[str, Any]:
    started = time.time()
    model_path = Path("/root/models/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf")
    model_path.parent.mkdir(parents=True, exist_ok=True)

    if not (model_path.exists() and model_path.stat().st_size == MODEL_SIZE):
        print("BONSAI_DOWNLOAD_START", flush=True)
        subprocess.run(
            ["curl", "-fsSL", "--retry", "3", "--retry-delay", "2", "-o", str(model_path), MODEL_URL],
            check=True,
            timeout=240,
        )
        print("BONSAI_DOWNLOAD_DONE", model_path.stat().st_size, flush=True)
    download_seconds = time.time() - started
    if model_path.stat().st_size != MODEL_SIZE:
        raise RuntimeError(f"unexpected model size {model_path.stat().st_size}")

    benches = [p for p in glob.glob("/opt/prism/**/llama-bench", recursive=True) if os.access(p, os.X_OK)]
    clis = [p for p in glob.glob("/opt/prism/**/llama-cli", recursive=True) if os.access(p, os.X_OK)]
    if not benches:
        raise RuntimeError("llama-bench not found under /opt/prism")
    bench_bin = benches[0]
    cli_bin = clis[0] if clis else None

    lib_dirs = sorted({os.path.dirname(p) for p in glob.glob("/opt/prism/**/*.so*", recursive=True)})
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = ":".join(lib_dirs + [env.get("LD_LIBRARY_PATH", "")])

    gpu_info = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        env=env,
    ).stdout.strip()
    print("BONSAI_GPU", gpu_info, flush=True)
    if "L40S" not in gpu_info.upper() and "L4" not in gpu_info.upper():
        raise RuntimeError(f"expected L4/L40S GPU, got: {gpu_info}")

    bench_cmd = [
        bench_bin,
        "-m", str(model_path),
        "-ngl", "99",
        "-fa", "on",
        "-t", "4",
        "-p", "512",
        "-n", "128",
        "-r", "2",
        "-o", "json",
    ]
    print("BONSAI_BENCH_START", " ".join(bench_cmd[:4]), flush=True)
    tb = time.time()
    bench_proc = subprocess.run(bench_cmd, capture_output=True, text=True, timeout=180, env=env)
    bench_seconds = time.time() - tb
    print("BONSAI_BENCH_DONE", bench_proc.returncode, bench_seconds, flush=True)
    if bench_proc.returncode != 0:
        raise RuntimeError(f"llama-bench failed rc={bench_proc.returncode}: {bench_proc.stderr[-2000:]}")
    bench_json = json.loads(bench_proc.stdout)

    summary = [
        {
            "n_prompt": row.get("n_prompt"),
            "n_gen": row.get("n_gen"),
            "avg_ts": row.get("avg_ts"),
            "avg_ns": row.get("avg_ns"),
        }
        for row in bench_json
    ]

    cli_check: dict[str, Any] = {"ran": False}
    if cli_bin:
        cli_cmd = [
            cli_bin,
            "-m", str(model_path),
            "-ngl", "99",
            "-fa", "on",
            "-t", "4",
            "--temp", "0",
            "--top-k", "1",
            "--top-p", "1",
            "--min-p", "0",
            "--seed", "1",
            "-n", "16",
            "-st",
            "--jinja",
            "--no-display-prompt",
            "--simple-io",
            "--log-disable",
            "-p", "The quick brown fox jumps over the lazy dog.",
        ]
        outs = []
        for i in range(2):
            p = subprocess.run(cli_cmd, capture_output=True, text=True, timeout=120, env=env)
            print("BONSAI_CLI_DONE", i, p.returncode, len(p.stdout), flush=True)
            if p.returncode != 0:
                cli_check = {"ran": False, "error": p.stderr[-1000:]}
                break
            cleaned = "\n".join(
                line for line in p.stdout.splitlines() if not line.strip().startswith("[ Prompt:")
            )
            outs.append(cleaned)
        else:
            cli_check = {
                "ran": True,
                "identical": outs[0] == outs[1],
                "output": outs[0][-500:],
            }

    return {
        "gpu": gpu_info,
        "bin": bench_bin,
        "cli": cli_bin,
        "model_size": MODEL_SIZE,
        "download_seconds": round(download_seconds, 2),
        "bench_seconds": round(bench_seconds, 2),
        "bench": summary,
        "deterministic": cli_check,
        "wall_seconds": round(time.time() - started, 2),
    }


@app.local_entrypoint()
def main() -> None:
    payload = run_bench.remote()
    out_dir = REPO_ROOT / "experiments" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "bonsai_gpu_bench.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("BONSAI_GPU_RESULT", json.dumps(payload, indent=2))
    print("WROTE", out_path)


if __name__ == "__main__":
    app.run()
