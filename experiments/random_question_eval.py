"""Run the fixed randomized local-question set on cloud GPU (vLLM, Modal L40S).

Models (2 full-weight baselines + our 4 shrunk builds):
  qwen35_bf16             Qwen/Qwen3.5-4B (bf16 baseline)
  nemotron3_nano_4b_bf16  nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16 (NVIDIA baseline)
  qwen35_nf4              Qwen/Qwen3.5-4B + bitsandbytes NF4 (ours)
  qwen35_quanttrio_awq    QuantTrio/Qwen3.5-4B-AWQ + fp8 KV (ours)
  qwen35_hobforge_fp8     Hob-forge/Qwen3.5-4B-FP8 + fp8 KV (ours)
  granite_h_micro_fp8     ibm-granite/granite-4.0-h-micro + dynamic FP8 + fp8 KV (ours)

The same 20-question stratified set (seed 20261228) is sent to every model, one
greedy generation per question, no checkers/expected values in the prompt. Grading
is deterministic in ``question_bank_grader.py`` (code tasks run isolated with hidden
tests and AST filtering).

Run:
    modal run experiments/random_question_eval.py --model-key qwen35_bf16
"""

from __future__ import annotations

import json
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.0-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .uv_pip_install(
        "vllm==0.36.0",
        "huggingface-hub",
        "hf-transfer",
        "datasets",
        "bitsandbytes",
    )
    .env(
        {
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    .add_local_file(str(REPO_ROOT / "experiments" / "local_question_bank.py"), "/root/local_question_bank.py")
    .add_local_file(str(REPO_ROOT / "experiments" / "question_bank_grader.py"), "/root/question_bank_grader.py")
)

hf_image = (
    modal.Image.from_registry("nvidia/cuda:12.8.0-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .uv_pip_install(
        "torch",
        "transformers==5.27.1",
        "huggingface-hub",
        "hf-transfer",
        "accelerate",
        "bitsandbytes",
        "compressed-tensors",
        "datasets",
    )
    .env(
        {
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "USE_HUB_KERNELS": "NO",
        }
    )
    .add_local_file(str(REPO_ROOT / "experiments" / "local_question_bank.py"), "/root/local_question_bank.py")
    .add_local_file(str(REPO_ROOT / "experiments" / "question_bank_grader.py"), "/root/question_bank_grader.py")
)

hf_cache_vol = modal.Volume.from_name("hf-cache", create_if_missing=True)
app = modal.App("plastic-core-random-questions")

MODELS: dict[str, dict[str, Any]] = {
    "qwen35_bf16": {
        "label": "Qwen3.5-4B bf16 (baseline)",
        "model_id": "Qwen/Qwen3.5-4B",
        "quantization": "",
        "kv_cache_dtype": "auto",
        "language_model_only": True,
        "trust_remote_code": False,
        "size": "full weight (~8.5 GB)",
    },
    "nemotron3_nano_4b_bf16": {
        "label": "NVIDIA Nemotron 3 Nano 4B BF16 (baseline)",
        "model_id": "nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16",
        "quantization": "",
        "kv_cache_dtype": "auto",
        "language_model_only": False,
        "trust_remote_code": True,
        "size": "full weight (~8 GB)",
    },
    "qwen35_nf4": {
        "label": "Qwen3.5-4B NF4 (ours)",
        "model_id": "Qwen/Qwen3.5-4B",
        "quantization": "bitsandbytes",
        "kv_cache_dtype": "auto",
        "language_model_only": True,
        "trust_remote_code": False,
        "size": "~3.3 GB resident",
    },
    "qwen35_quanttrio_awq": {
        "label": "Qwen3.5-4B QuantTrio AWQ + fp8 KV (ours)",
        "model_id": "QuantTrio/Qwen3.5-4B-AWQ",
        "quantization": "",
        "kv_cache_dtype": "fp8",
        "language_model_only": True,
        "trust_remote_code": False,
        "size": "~3.3 GB resident",
    },
    "qwen35_hobforge_fp8": {
        "label": "Qwen3.5-4B Hob-forge FP8 + fp8 KV (ours)",
        "model_id": "Hob-forge/Qwen3.5-4B-FP8",
        "quantization": "",
        "kv_cache_dtype": "fp8",
        "language_model_only": True,
        "trust_remote_code": False,
        "size": "5.65 GB on disk",
    },
    "granite_h_micro_fp8": {
        "label": "Granite 4.0-h-micro FP8 + fp8 KV (ours)",
        "model_id": "ibm-granite/granite-4.0-h-micro",
        "quantization": "fp8",
        "kv_cache_dtype": "fp8",
        "language_model_only": False,
        "trust_remote_code": False,
        "size": "~3.2 GB resident",
    },
}


def _chat_prompt(tokenizer: Any, messages: list[dict[str, str]]) -> str:
    template = getattr(tokenizer, "chat_template", None)
    kwargs: dict[str, Any] = {}
    if template is not None and "enable_thinking" in str(template):
        kwargs["enable_thinking"] = False
    rendered = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        **kwargs,
    )
    if not isinstance(rendered, str) or not rendered:
        raise RuntimeError("chat template produced no prompt text")
    return rendered


@app.function(
    image=image,
    gpu="L40S",
    timeout=35 * 60,
    volumes={"/root/.cache/huggingface": hf_cache_vol},
)
def random_question_eval(
    model_key: str,
    seed: int = 20261228,
    max_tokens: int = 512,
    max_model_len: int = 8192,
) -> dict[str, Any]:
    if "/root" not in sys.path:
        sys.path.insert(0, "/root")
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    os.environ.setdefault("VLLM_CACHE_ROOT", "/root/.cache/huggingface/vllm_cache")
    import torch
    from local_question_bank import sample_questions
    from question_bank_grader import grade_item

    if model_key not in MODELS:
        raise ValueError(f"unknown model key: {model_key}; choose from {sorted(MODELS)}")
    spec = MODELS[model_key]
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available in Modal container")
    run_id = uuid.uuid4().hex[:12]
    started = time.time()
    questions = sample_questions(seed=seed, n=20)
    print(
        "QUESTION_SET",
        json.dumps(
            {
                "seed": seed,
                "n": len(questions),
                "ids": [q["id"] for q in questions],
                "categories": [q["category"] for q in questions],
            }
        ),
        flush=True,
    )

    import vllm
    from vllm import LLM, SamplingParams

    llm_kwargs: dict[str, Any] = {
        "model": spec["model_id"],
        "dtype": "bfloat16",
        "max_model_len": int(max_model_len),
        "gpu_memory_utilization": 0.80,
        "kv_cache_dtype": spec["kv_cache_dtype"],
        "enable_prefix_caching": False,
        "enable_extensible_kv_cache": False,
        "max_num_seqs": 4,
        "max_num_batched_tokens": int(max_model_len),
        "trust_remote_code": bool(spec["trust_remote_code"]),
    }
    if spec["language_model_only"]:
        llm_kwargs["language_model_only"] = True
    if spec["quantization"]:
        llm_kwargs["quantization"] = spec["quantization"]
    print("VLLM_INIT", vllm.__version__, model_key, json.dumps({k: str(v) for k, v in llm_kwargs.items()}), flush=True)
    llm = LLM(**llm_kwargs)
    print("VLLM_READY", round(time.time() - started, 1), flush=True)
    tokenizer = llm.get_tokenizer()
    prompts = [_chat_prompt(tokenizer, [{"role": "user", "content": q["prompt"]}]) for q in questions]
    print("PROMPTS_READY", len(prompts), flush=True)

    t0 = time.perf_counter()
    outputs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=int(max_tokens)))
    gen_seconds = time.perf_counter() - t0

    items: list[dict[str, Any]] = []
    passed = 0
    by_category: dict[str, dict[str, int]] = {}
    for question, prompt, output in zip(questions, prompts, outputs):
        text = ""
        finish_reason = ""
        n_tokens = 0
        prompt_tokens = 0
        if getattr(output, "outputs", None):
            choice = output.outputs[0]
            text = str(choice.text or "")
            finish_reason = str(getattr(choice, "finish_reason", "") or "")
            n_tokens = len(getattr(choice, "token_ids", []) or [])
        if getattr(output, "prompt_token_ids", None):
            prompt_tokens = len(output.prompt_token_ids)
        graded = grade_item(question, text)
        ok = bool(graded["passed"])
        passed += int(ok)
        cat = question["category"]
        entry = by_category.setdefault(cat, {"n": 0, "correct": 0})
        entry["n"] += 1
        entry["correct"] += int(ok)
        items.append(
            {
                "id": question["id"],
                "category": cat,
                "prompt": question["prompt"],
                "prompt_tokens": prompt_tokens,
                "generation": text,
                "generated_tokens": n_tokens,
                "finish_reason": finish_reason,
                "passed": ok,
                "detail": graded["detail"],
            }
        )
        print(
            "ITEM",
            question["id"],
            "PASS" if ok else "FAIL",
            json.dumps({"detail": graded["detail"], "generation": text[:180]}),
            flush=True,
        )

    result = {
        "run_id": run_id,
        "model_key": model_key,
        "label": spec["label"],
        "model_id": spec["model_id"],
        "quantization": spec["quantization"] or "none",
        "kv_cache_dtype": spec["kv_cache_dtype"],
        "size": spec["size"],
        "backend": "vllm",
        "vllm_version": vllm.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "question_seed": seed,
        "question_ids": [q["id"] for q in questions],
        "config": {
            "n": len(questions),
            "max_tokens": int(max_tokens),
            "max_model_len": int(max_model_len),
            "temperature": 0.0,
            "max_num_seqs": 4,
            "enable_thinking": False,
        },
        "results": {
            "n": len(questions),
            "accuracy": passed / len(questions),
            "passed": passed,
            "by_category": {
                k: {"n": v["n"], "correct": v["correct"], "accuracy": v["correct"] / v["n"]}
                for k, v in sorted(by_category.items())
            },
            "items": items,
        },
        "generation_seconds": gen_seconds,
        "wall_seconds": time.time() - started,
    }
    print(
        "RANDOM_EVAL_OK",
        json.dumps(
            {
                "model_key": model_key,
                "label": spec["label"],
                "passed": passed,
                "n": len(questions),
                "accuracy": passed / len(questions),
                "wall_seconds": round(time.time() - started, 1),
            }
        ),
        flush=True,
    )
    return result


@app.function(
    image=hf_image,
    gpu="L40S",
    timeout=35 * 60,
    volumes={"/root/.cache/huggingface": hf_cache_vol},
)
def random_question_eval_hf(
    model_key: str,
    seed: int = 20261228,
    max_tokens: int = 512,
) -> dict[str, Any]:
    if "/root" not in sys.path:
        sys.path.insert(0, "/root")
    import torch
    import transformers
    from local_question_bank import sample_questions
    from question_bank_grader import grade_item
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    if model_key not in MODELS:
        raise ValueError(f"unknown model key: {model_key}")
    spec = MODELS[model_key]
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available in Modal container")
    run_id = uuid.uuid4().hex[:12]
    started = time.time()
    questions = sample_questions(seed=seed, n=20)
    print(
        "QUESTION_SET",
        json.dumps(
            {
                "seed": seed,
                "n": len(questions),
                "ids": [q["id"] for q in questions],
                "categories": [q["category"] for q in questions],
            }
        ),
        flush=True,
    )
    trust = bool(spec["trust_remote_code"])
    tokenizer = AutoTokenizer.from_pretrained(spec["model_id"], trust_remote_code=trust)
    if spec["quantization"] == "bitsandbytes":
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=False,
        )
        model = AutoModelForCausalLM.from_pretrained(
            spec["model_id"],
            quantization_config=bnb_config,
            dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=trust,
            use_kernels=False,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            spec["model_id"],
            dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=trust,
            use_kernels=False,
        )
    model.eval()
    print("HF_READY", type(model).__name__, round(time.time() - started, 1), flush=True)
    prompts = [_chat_prompt(tokenizer, [{"role": "user", "content": q["prompt"]}]) for q in questions]
    device = next(model.parameters()).device
    items: list[dict[str, Any]] = []
    passed = 0
    by_category: dict[str, dict[str, int]] = {}
    t0 = time.perf_counter()
    for question, prompt in zip(questions, prompts):
        encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        input_ids = encoded["input_ids"].to(device)
        attention_mask = encoded.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(device)
        with torch.inference_mode():
            out = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=int(max_tokens),
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        new_ids = out[0, input_ids.shape[1] :].tolist()
        text = tokenizer.decode(new_ids, skip_special_tokens=True)
        graded = grade_item(question, text)
        ok = bool(graded["passed"])
        passed += int(ok)
        cat = question["category"]
        entry = by_category.setdefault(cat, {"n": 0, "correct": 0})
        entry["n"] += 1
        entry["correct"] += int(ok)
        items.append(
            {
                "id": question["id"],
                "category": cat,
                "prompt": question["prompt"],
                "prompt_tokens": int(input_ids.shape[1]),
                "generation": text,
                "generated_tokens": len(new_ids),
                "finish_reason": "",
                "passed": ok,
                "detail": graded["detail"],
            }
        )
        print(
            "ITEM",
            question["id"],
            "PASS" if ok else "FAIL",
            json.dumps({"detail": graded["detail"], "generation": text[:180]}),
            flush=True,
        )
    gen_seconds = time.perf_counter() - t0
    result = {
        "run_id": run_id,
        "model_key": model_key,
        "label": spec["label"],
        "model_id": spec["model_id"],
        "quantization": spec["quantization"] or "none",
        "kv_cache_dtype": "auto",
        "size": spec["size"],
        "backend": "hf_transformers",
        "transformers_version": transformers.__version__,
        "torch_version": torch.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "question_seed": seed,
        "question_ids": [q["id"] for q in questions],
        "config": {
            "n": len(questions),
            "max_tokens": int(max_tokens),
            "temperature": 0.0,
            "enable_thinking": False,
        },
        "results": {
            "n": len(questions),
            "accuracy": passed / len(questions),
            "passed": passed,
            "by_category": {
                k: {"n": v["n"], "correct": v["correct"], "accuracy": v["correct"] / v["n"]}
                for k, v in sorted(by_category.items())
            },
            "items": items,
        },
        "generation_seconds": gen_seconds,
        "wall_seconds": time.time() - started,
    }
    print(
        "RANDOM_EVAL_OK",
        json.dumps(
            {
                "model_key": model_key,
                "label": spec["label"],
                "passed": passed,
                "n": len(questions),
                "accuracy": passed / len(questions),
                "wall_seconds": round(time.time() - started, 1),
            }
        ),
        flush=True,
    )
    return result


@app.local_entrypoint()
def main(model_key: str = "qwen35_bf16", seed: int = 20261228, max_tokens: int = 512) -> None:
    if MODELS.get(model_key, {}).get("quantization") == "bitsandbytes":
        payload = random_question_eval_hf.remote(model_key, seed, max_tokens)
    else:
        payload = random_question_eval.remote(model_key, seed, max_tokens)
    out_dir = REPO_ROOT / "experiments" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{payload['run_id']}_random_{model_key}_s{seed}.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("WROTE", out_path)
    print(
        "SUMMARY",
        json.dumps(
            {
                "model_key": model_key,
                "label": payload["label"],
                "passed": payload["results"]["passed"],
                "n": payload["results"]["n"],
                "accuracy": round(payload["results"]["accuracy"], 4),
                "wall_seconds": round(payload["wall_seconds"], 1),
            }
        ),
    )


if __name__ == "__main__":
    app.run()
