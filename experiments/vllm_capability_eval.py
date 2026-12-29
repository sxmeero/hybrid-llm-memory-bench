"""vLLM serving-path capability eval: MMLU-Pro + GSM8K with configurable KV/weight quantization.

Complements ``experiments/capability_eval.py`` (HF harness) by measuring accuracy in the
production vLLM 0.36 path, where quantized KV cache dtypes (``fp8``,
``int8_per_token_head``, ``int4_per_token_head``), quantized weight checkpoints (AWQ,
FP8 block-wise) and speculative decoding are actually used. Dataset sampling matches
``capability_eval.py`` exactly for a given ``seed`` so results are paired.

Scoring:
- MMLU-Pro: chat prompt ending in "Respond with only the letter of the correct option.";
  first-token logprobs (top-1000 by default) are read for the option letters A-J; missing letters
  count as -1e9 (reported in ``missing_letter_scores``). Prediction = argmax letter.
- GSM8K: chat prompt asking for step-by-step reasoning ending in "#### <number>";
  greedy generation up to ``gsm8k_max_new``; final number extraction identical to
  ``capability_eval.py``; truncation = no "####" marker in the generation.

Run:
    modal run experiments/vllm_capability_eval.py --model-id Qwen/Qwen3.5-4B --mmlu-n 1000 --gsm8k-n 300 --gsm8k-max-new 1024
    modal run experiments/vllm_capability_eval.py --model-id Qwen/Qwen3.5-4B --kv-cache-dtype fp8 --mmlu-n 1000 --gsm8k-n 300 --gsm8k-max-new 1024
    modal run experiments/vllm_capability_eval.py --model-id Qwen/Qwen3.5-4B --kv-cache-dtype int4_per_token_head --mmlu-n 1000 --gsm8k-n 300 --gsm8k-max-new 1024
    modal run experiments/vllm_capability_eval.py --model-id cyankiwi/Qwen3.5-4B-AWQ-4bit --kv-cache-dtype fp8 --mmlu-n 1000 --gsm8k-n 300 --gsm8k-max-new 1024
    modal run experiments/vllm_capability_eval.py --model-id Hob-forge/Qwen3.5-4B-FP8 --mmlu-n 1000 --gsm8k-n 300 --gsm8k-max-new 1024
    modal run experiments/vllm_capability_eval.py --model-id ibm-granite/granite-4.0-h-micro --mmlu-n 1000 --gsm8k-n 300 --gsm8k-max-new 1024
"""

from __future__ import annotations

import json
import random
import re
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
    )
    .env(
        {
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    .add_local_dir(str(REPO_ROOT / "src" / "plastic_core"), "/root/plastic_core")
    .add_local_dir(str(REPO_ROOT / "configs"), "/root/configs")
)

hf_cache_vol = modal.Volume.from_name("hf-cache", create_if_missing=True)
app = modal.App("plastic-core-vllm-capability")

_NUM_RE = re.compile(r"[-+]?\d[\d,]*\.?\d*")
_HASH_RE = re.compile(r"####\s*([-+]?\d[\d,]*\.?\d*)")


def _to_number(text: str) -> float | None:
    cleaned = text.strip().replace(",", "").replace("$", "")
    try:
        value = float(cleaned)
    except ValueError:
        return None
    return value if value == value and abs(value) != float("inf") else None


def _extract_final_number(text: str) -> float | None:
    matches = _HASH_RE.findall(text)
    if matches:
        return _to_number(matches[-1])
    matches = _NUM_RE.findall(text)
    for match in reversed(matches):
        value = _to_number(match)
        if value is not None:
            return value
    return None


def _json_equals(text: str, expected: Any) -> bool:
    import json as _json

    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return _json.loads(cleaned) == expected
    except Exception:
        return False


def _safe_eval_is_10(text: str) -> bool:
    cleaned = text.strip().strip("`").strip()
    if not re.fullmatch(r"[0-9+\-*/().\s]+", cleaned):
        return False
    try:
        return float(eval(cleaned, {"__builtins__": {}}, {})) == 10.0  # noqa: S307
    except Exception:
        return False


def _word_count(text: str) -> int:
    return len([w for w in text.strip().split() if any(ch.isalnum() for ch in w)])


IF_CASES: list[tuple[str, str, Any]] = [
    ("single_word_banana", "Reply with exactly one word: banana.", lambda s: s.strip().lower().strip(".,!") == "banana"),
    (
        "repeat_echo_three",
        "Repeat the word echo exactly three times, separated by single spaces, and nothing else.",
        lambda s: " ".join(s.strip().lower().split()) == "echo echo echo",
    ),
    ("number_17_words", "Write the number 17 in English words. Answer with just those words.", lambda s: "seventeen" in s.lower()),
    (
        "uppercase_paris",
        "Answer in uppercase letters only: what is the capital of France?",
        lambda s: "PARIS" in s.upper() and s.strip() == s.strip().upper() and any(c.isalpha() for c in s),
    ),
    ("two_words_hello", "Say hello in exactly two words.", lambda s: _word_count(s) == 2),
    (
        "list_1_to_5",
        "List the numbers 1 to 5 separated by commas, and nothing else.",
        lambda s: re.sub(r"\s+", "", s.strip().rstrip(".")) == "1,2,3,4,5",
    ),
    (
        "json_status_ok",
        'Respond with only the JSON object {"status": "ok"}.',
        lambda s: _json_equals(s, {"status": "ok"}),
    ),
    (
        "count_r_strawberry",
        "How many times does the letter r appear in the word strawberry? Answer with just the number.",
        lambda s: s.strip().strip(".") == "3",
    ),
    ("reverse_cat", "Reverse the word cat. Answer with only the reversed word.", lambda s: s.strip().strip(".").lower() == "tac"),
    (
        "translate_good_morning",
        "Translate 'good morning' into Spanish. Answer with only the two Spanish words.",
        lambda s: "buenos" in s.lower() and ("dias" in s.lower() or "días" in s.lower()),
    ),
    ("multiply_7_8", "What is 7 * 8? Answer with only the number.", lambda s: s.strip().strip(".") == "56"),
    (
        "end_with_DONE",
        "Say the word ready, then end your response with the word DONE.",
        lambda s: s.strip().rstrip(".!").endswith("DONE"),
    ),
    (
        "synonym_big_one_word",
        "Give a synonym for the word big. Answer with one word only.",
        lambda s: _word_count(s) == 1 and len(s.strip()) > 1,
    ),
    (
        "three_bullets",
        "Respond with exactly three bullet points, each starting with '- '.",
        lambda s: sum(1 for line in s.strip().splitlines() if line.strip().startswith("- ")) == 3,
    ),
    ("capital_japan", "What is the capital of Japan? Answer with just the city name.", lambda s: "tokyo" in s.lower()),
    (
        "ok_lower_upper",
        "Write the word ok in lowercase, then in uppercase, separated by a single space, and nothing else.",
        lambda s: " ".join(s.strip().split()) == "ok OK",
    ),
    (
        "first_three_months",
        "Name the first three months of the year in order, separated by commas, and nothing else.",
        lambda s: all(m in s.lower() for m in ["january", "february", "march"]),
    ),
    (
        "python_expr_ten",
        "Respond with only a valid Python arithmetic expression that evaluates to 10.",
        _safe_eval_is_10,
    ),
    ("yes_no_9gt5", "Answer with only yes or no: is 9 greater than 5?", lambda s: s.strip().strip(".").lower() == "yes"),
    (
        "banana_twice",
        "Write the word banana exactly twice, separated by a space, and nothing else.",
        lambda s: " ".join(s.strip().lower().split()) == "banana banana",
    ),
]


def _sample_rows(dataset: Any, n: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    idx = sorted(rng.sample(range(len(dataset)), min(int(n), len(dataset))))
    return [dict(dataset[int(i)]) for i in idx]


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


def _resolve_lm_only(model_id: str, language_model_only: str) -> bool:
    if language_model_only == "yes":
        return True
    if language_model_only == "no":
        return False
    return "qwen3.5" in model_id.lower()


@app.function(
    image=image,
    gpu="L40S",
    timeout=45 * 60,
    volumes={"/root/.cache/huggingface": hf_cache_vol},
)
def vllm_capability_eval(
    model_id: str = "Qwen/Qwen3.5-4B",
    kv_cache_dtype: str = "auto",
    mamba_ssm_cache_dtype: str = "auto",
    mmlu_n: int = 1000,
    gsm8k_n: int = 300,
    seed: int = 0,
    gsm8k_max_new: int = 1024,
    max_model_len: int = 20480,
    gpu_memory_utilization: float = 0.80,
    language_model_only: str = "auto",
    quantization: str = "",
    mmlu_logprobs: int = 1000,
) -> dict[str, Any]:
    if "/root" not in sys.path:
        sys.path.insert(0, "/root")
    import os

    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    os.environ.setdefault("VLLM_CACHE_ROOT", "/root/.cache/huggingface/vllm_cache")
    import torch
    from datasets import load_dataset

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available in Modal container")
    run_id = uuid.uuid4().hex[:12]
    started = time.time()

    print("LOADING_DATASETS", model_id, kv_cache_dtype, quantization or "auto")
    mmlu_ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
    gsm_ds = load_dataset("openai/gsm8k", "main", split="test")
    hf_cache_vol.commit()
    mmlu_rows = _sample_rows(mmlu_ds, mmlu_n, seed)
    gsm_rows = _sample_rows(gsm_ds, gsm8k_n, seed)
    print("DATASETS_READY", len(mmlu_rows), len(gsm_rows))

    import vllm
    from vllm import LLM, SamplingParams

    lm_only = _resolve_lm_only(model_id, language_model_only)
    llm_kwargs: dict[str, Any] = {
        "model": model_id,
        "dtype": "bfloat16",
        "max_model_len": int(max_model_len),
        "gpu_memory_utilization": float(gpu_memory_utilization),
        "kv_cache_dtype": kv_cache_dtype,
        "enable_prefix_caching": False,
        "enable_extensible_kv_cache": False,
        "max_num_seqs": 64,
        "max_num_batched_tokens": int(max_model_len),
        "trust_remote_code": False,
    }
    if mamba_ssm_cache_dtype != "auto":
        llm_kwargs["mamba_ssm_cache_dtype"] = mamba_ssm_cache_dtype
    if lm_only:
        llm_kwargs["language_model_only"] = True
    if quantization:
        llm_kwargs["quantization"] = quantization
    if mmlu_logprobs > 20:
        llm_kwargs["max_logprobs"] = int(mmlu_logprobs)
    print("VLLM_INIT", vllm.__version__, json.dumps({k: str(v) for k, v in llm_kwargs.items()}))
    llm = LLM(**llm_kwargs)
    print("VLLM_READY", round(time.time() - started, 1))
    tokenizer = llm.get_tokenizer()

    # ---- MMLU-Pro (letter logprobs at the generation prompt) ----
    letters = "ABCDEFGHIJ"
    letter_ids: dict[str, int] = {}
    for letter in letters:
        ids = tokenizer.encode(letter, add_special_tokens=False)
        if len(ids) != 1:
            raise RuntimeError(f"MMLU letter {letter!r} tokenized to {len(ids)} tokens: {ids}")
        letter_ids[letter] = int(ids[0])
    mmlu_prompts: list[str] = []
    for row in mmlu_rows:
        n_opts = len(row["options"])
        if n_opts < 2 or n_opts > len(letters):
            raise RuntimeError(f"unexpected MMLU-Pro option count: {n_opts}")
        opts = "\n".join(f"{letters[i]}. {opt}" for i, opt in enumerate(row["options"]))
        user = (
            "The following is a multiple choice question. Choose the single best answer.\n\n"
            f"Question:\n{row['question']}\n\nOptions:\n{opts}\n\n"
            "Respond with only the letter of the correct option."
        )
        mmlu_prompts.append(_chat_prompt(tokenizer, [{"role": "user", "content": user}]))

    t0 = time.perf_counter()
    mmlu_outputs = llm.generate(
        mmlu_prompts,
        SamplingParams(temperature=0.0, max_tokens=1, logprobs=mmlu_logprobs),
    )
    mmlu_seconds = time.perf_counter() - t0
    correct = 0
    missing_scores = 0
    by_cat: dict[str, dict[str, int]] = {}
    mmlu_items = []
    for row, out in zip(mmlu_rows, mmlu_outputs):
        n_opts = len(row["options"])
        logprob_map: dict[int, float] = {}
        if out.outputs and out.outputs[0].logprobs:
            first = out.outputs[0].logprobs[0]
            for tok_id, lp in first.items():
                logprob_map[int(tok_id)] = float(lp.logprob)
        scores: dict[str, float] = {}
        for letter in letters[:n_opts]:
            tid = letter_ids[letter]
            if tid in logprob_map:
                scores[letter] = logprob_map[tid]
            else:
                scores[letter] = -1e9
                missing_scores += 1
        pred = max(scores, key=lambda k: scores[k])
        ans = str(row["answer"]).strip().upper()
        ok = pred == ans
        correct += int(ok)
        cat = str(row.get("category", "unknown"))
        entry = by_cat.setdefault(cat, {"n": 0, "correct": 0})
        entry["n"] += 1
        entry["correct"] += int(ok)
        mmlu_items.append({"id": row.get("question_id"), "category": cat, "answer": ans, "pred": pred, "correct": ok})
    mmlu = {
        "n": len(mmlu_rows),
        "accuracy": correct / len(mmlu_rows),
        "missing_letter_scores": missing_scores,
        "seconds": mmlu_seconds,
        "by_category": {k: {"n": v["n"], "accuracy": v["correct"] / v["n"]} for k, v in sorted(by_cat.items())},
        "items": mmlu_items,
    }
    print("MMLU_DONE", mmlu["n"], round(mmlu["accuracy"], 4), f"missing={missing_scores}", f"{mmlu_seconds:.1f}s")

    # ---- GSM8K (greedy generation) ----
    gsm_prompts = [
        _chat_prompt(
            tokenizer,
            [
                {
                    "role": "user",
                    "content": "Solve this math problem step by step, then write the final answer on a new line as '#### <number>'.\n\n"
                    + str(row["question"]),
                }
            ],
        )
        for row in gsm_rows
    ]
    t0 = time.perf_counter()
    gsm_outputs = llm.generate(
        gsm_prompts,
        SamplingParams(temperature=0.0, max_tokens=gsm8k_max_new),
    )
    gsm_seconds = time.perf_counter() - t0
    gsm_correct = 0
    gsm_truncated = 0
    gsm_items = []
    for row, out in zip(gsm_rows, gsm_outputs):
        text = out.outputs[0].text if out.outputs else ""
        finish = out.outputs[0].finish_reason if out.outputs else None
        gold = _extract_final_number(str(row["answer"]))
        pred = _extract_final_number(text)
        ok = gold is not None and pred is not None and abs(pred - gold) <= 1e-6 * max(1.0, abs(gold))
        truncated = "####" not in text
        gsm_correct += int(ok)
        gsm_truncated += int(truncated)
        gsm_items.append(
            {
                "question": str(row["question"])[:180],
                "gold": gold,
                "pred": pred,
                "correct": ok,
                "truncated": truncated,
                "finish_reason": finish,
                "generation": text[:240],
            }
        )
    non_trunc = [it for it in gsm_items if not it["truncated"]]
    gsm = {
        "n": len(gsm_rows),
        "accuracy": gsm_correct / len(gsm_rows),
        "accuracy_non_truncated": (
            sum(int(it["correct"]) for it in non_trunc) / len(non_trunc) if non_trunc else None
        ),
        "n_truncated": gsm_truncated,
        "max_new_tokens": gsm8k_max_new,
        "seconds": gsm_seconds,
        "items": gsm_items,
    }
    print("GSM8K_DONE", gsm["n"], round(gsm["accuracy"], 4), f"trunc={gsm_truncated}", f"{gsm_seconds:.1f}s")

    # ---- instruction following (same 20 cases as capability_eval.py) ----
    if_prompts = [
        _chat_prompt(tokenizer, [{"role": "user", "content": prompt}])
        for _name, prompt, _check in IF_CASES
    ]
    t0 = time.perf_counter()
    if_outputs = llm.generate(
        if_prompts,
        SamplingParams(temperature=0.0, max_tokens=64),
    )
    if_seconds = time.perf_counter() - t0
    if_passed = 0
    if_items = []
    for (name, _prompt, check), out in zip(IF_CASES, if_outputs):
        text = out.outputs[0].text if out.outputs else ""
        try:
            ok = bool(check(text))
        except Exception:
            ok = False
        if_passed += int(ok)
        if_items.append({"name": name, "passed": ok, "generation": text[:200]})
    if_res = {
        "n": len(IF_CASES),
        "accuracy": if_passed / len(IF_CASES),
        "seconds": if_seconds,
        "items": if_items,
    }
    print("IF_DONE", if_res["n"], round(if_res["accuracy"], 4), f"{if_seconds:.1f}s")

    return {
        "run_id": run_id,
        "model_id": model_id,
        "kv_cache_dtype": kv_cache_dtype,
        "mamba_ssm_cache_dtype": mamba_ssm_cache_dtype,
        "quantization": quantization or "auto",
        "vllm_version": vllm.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "seed": seed,
        "config": {
            "mmlu_n": len(mmlu_rows),
            "gsm8k_n": len(gsm_rows),
            "gsm8k_max_new": gsm8k_max_new,
            "max_model_len": int(max_model_len),
            "gpu_memory_utilization": float(gpu_memory_utilization),
            "mmlu_logprobs": mmlu_logprobs,
        },
        "results": {"mmlu_pro": mmlu, "gsm8k": gsm, "instruction_following": if_res},
        "wall_seconds": time.time() - started,
    }


@app.local_entrypoint()
def main(
    model_id: str = "Qwen/Qwen3.5-4B",
    kv_cache_dtype: str = "auto",
    mamba_ssm_cache_dtype: str = "auto",
    mmlu_n: int = 1000,
    gsm8k_n: int = 300,
    seed: int = 0,
    gsm8k_max_new: int = 1024,
    max_model_len: int = 20480,
    gpu_memory_utilization: float = 0.80,
    language_model_only: str = "auto",
    quantization: str = "",
    mmlu_logprobs: int = 1000,
) -> None:
    payload = vllm_capability_eval.remote(
        model_id,
        kv_cache_dtype,
        mamba_ssm_cache_dtype,
        mmlu_n,
        gsm8k_n,
        seed,
        gsm8k_max_new,
        max_model_len,
        gpu_memory_utilization,
        language_model_only,
        quantization,
        mmlu_logprobs,
    )
    out_dir = REPO_ROOT / "experiments" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = model_id.replace("/", "_").replace(".", "p")
    kv_slug = kv_cache_dtype.replace("/", "_").replace(".", "p")
    quant_slug = payload["quantization"].replace("/", "_").replace(".", "p")
    out_path = out_dir / f"{payload['run_id']}_vllm_capability_{slug}_{kv_slug}_q{quant_slug}_s{seed}.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    mmlu_res = payload["results"]["mmlu_pro"]
    gsm_res = payload["results"]["gsm8k"]
    if_res = payload["results"]["instruction_following"]
    print(
        "VLLM_CAPABILITY_OK",
        json.dumps(
            {
                "model_id": model_id,
                "kv_cache_dtype": kv_cache_dtype,
                "quantization": payload["quantization"],
                "seed": seed,
                "mmlu_pro_acc": round(float(mmlu_res["accuracy"]), 4),
                "mmlu_missing_letter_scores": mmlu_res["missing_letter_scores"],
                "gsm8k_acc": round(float(gsm_res["accuracy"]), 4),
                "gsm8k_n_truncated": gsm_res["n_truncated"],
                "gsm8k_acc_non_truncated": (
                    round(float(gsm_res["accuracy_non_truncated"]), 4)
                    if gsm_res["accuracy_non_truncated"] is not None
                    else None
                ),
                "if_acc": round(float(if_res["accuracy"]), 4),
                "wall_seconds": round(float(payload["wall_seconds"]), 1),
            },
            indent=2,
        ),
    )
    print("WROTE", out_path)


if __name__ == "__main__":
    app.run()
