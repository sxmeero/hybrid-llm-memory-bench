"""Capability gate for the memory-first pivot (Step 1 of the recommended path).

Compares a candidate backbone/quantization against the Qwen3-4B-Instruct-2507 baseline on:
- MMLU-Pro multiple-choice subset (letter log-likelihood at the generation prompt);
- GSM8K subset (greedy generation, thinking disabled for Qwen3.5 via enable_thinking=False);
- deterministic instruction-following mini-suite (20 prompts with automatic checks);
- synthetic long-context recall at 4k/16k tokens (8 keys embedded in filler, forced-choice
  continuation logprob with the answer in context);
- chat-template static retention (16 facts, no context, forced-choice + value NLL).

Runs on Modal L40S with transformers==5.27.1 (Qwen3.5 needs >=5.25; legacy delta-Mem
runners stay on transformers<5). Datasets are tiny public files cached in the hf-cache
volume: TIGER-Lab/MMLU-Pro (test, MIT) and openai/gsm8k (main, MIT).

Weights: `none` (bf16), `nf4` (bitsandbytes), or `awq` (checkpoint carries a compressed-tensors
quantization_config; requires the `compressed-tensors` package and, for text-only Qwen3.5,
the ignore-path mirror in `plastic_core.backbone.hf_loader.mirror_text_ignore_paths`).

Run:
    modal run experiments/capability_eval.py --model-id Qwen/Qwen3-4B-Instruct-2507
    modal run experiments/capability_eval.py --model-id Qwen/Qwen3.5-4B
    modal run experiments/capability_eval.py --model-id Qwen/Qwen3.5-4B --quantize-weights nf4
    modal run experiments/capability_eval.py --model-id cyankiwi/Qwen3.5-4B-AWQ-4bit --quantize-weights awq
    modal run experiments/capability_eval.py --model-id Qwen/Qwen3.5-4B --mmlu-n 1000 --gsm8k-n 300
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


def _make_image() -> modal.Image:
    return (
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
        .add_local_dir(str(REPO_ROOT / "src" / "plastic_core"), "/root/plastic_core")
        .add_local_dir(str(REPO_ROOT / "configs"), "/root/configs")
    )


image = _make_image()
hf_cache_vol = modal.Volume.from_name("hf-cache", create_if_missing=True)
app = modal.App("plastic-core-capability")

FILLER_SENTENCES = [
    "The morning train left the station on time and crossed the old bridge before noon.",
    "A quiet library keeps its reading room open until the last visitor leaves.",
    "Farmers near the river watch the sky and plan the harvest around the weather.",
    "The museum catalog records each painting together with the year it was acquired.",
    "Engineers tested the small pump twice before installing it beside the tank.",
    "During winter the mountain road closes whenever the snow becomes too deep.",
    "A good notebook keeps brief notes that are easy to find again later.",
    "The harbor pilot boarded the vessel and guided it slowly through the channel.",
    "Students compared two maps and marked the routes that crossed the valley.",
    "The bakery opens early so that fresh bread is ready before the shops open.",
    "A careful observer writes down the time, the place, and the result of each trial.",
    "The garden tool shed stands behind the greenhouse near the stone wall.",
]

LONG_FACTS = [
    ("record amber", "Cobalt"),
    ("record basalt", "Marigold"),
    ("record cedar", "Quartz"),
    ("record delta", "Saffron"),
    ("record ember", "Topaz"),
    ("record fjord", "Vermilion"),
    ("record granite", "Willow"),
    ("record harbor", "Zephyr"),
]


def _free_cuda() -> None:
    import gc

    import torch

    gc.collect()
    torch.cuda.empty_cache()


def _chat_ids(tokenizer: Any, messages: list[dict[str, str]], add_generation_prompt: bool = True) -> list[int]:
    template = getattr(tokenizer, "chat_template", None)
    kwargs: dict[str, Any] = {}
    if template is not None and "enable_thinking" in str(template):
        kwargs["enable_thinking"] = False
    rendered = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=add_generation_prompt,
        **kwargs,
    )
    if hasattr(rendered, "input_ids"):
        rendered = rendered.input_ids
    if hasattr(rendered, "tolist"):
        rendered = rendered.tolist()
    if isinstance(rendered, tuple):
        rendered = rendered[0]
    if isinstance(rendered, list) and rendered and isinstance(rendered[0], list):
        if len(rendered) != 1:
            raise ValueError(f"expected one chat sequence, got batch size {len(rendered)}")
        rendered = rendered[0]
    if not isinstance(rendered, list) or not rendered:
        raise ValueError("chat template produced no token ids")
    return [int(tok) for tok in rendered]


def _next_logits(model: Any, input_ids: Any) -> Any:
    import torch

    out = model(input_ids=input_ids, use_cache=False, logits_to_keep=1)
    logits = out.logits[:, -1, :].float()
    if not torch.isfinite(logits).all():
        raise RuntimeError("non-finite logits")
    return logits


def _score_continuation(model: Any, prompt_ids: list[int], cont_ids: list[int]) -> float:
    """Mean token logprob of cont_ids given prompt_ids, using a KV cache."""
    import torch

    if not cont_ids:
        raise ValueError("empty continuation")
    if not prompt_ids:
        raise ValueError("empty prompt")
    device = torch.device("cuda")
    with torch.inference_mode():
        inp = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        out = model(input_ids=inp, use_cache=True, logits_to_keep=1)
        cache = getattr(out, "cache", None)
        if cache is None:
            cache = getattr(out, "past_key_values", None)
        if cache is None:
            raise RuntimeError("model forward did not return a cache")
        logits = out.logits[:, -1, :].float()
        total = 0.0
        for i, tid in enumerate(cont_ids):
            if not torch.isfinite(logits).all():
                raise RuntimeError("non-finite logits in continuation scoring")
            logprobs = torch.log_softmax(logits, dim=-1)
            total += float(logprobs[0, tid].item())
            if i + 1 < len(cont_ids):
                step = model(
                    input_ids=torch.tensor([[tid]], dtype=torch.long, device=device),
                    cache=cache,
                    use_cache=True,
                    logits_to_keep=1,
                )
                next_cache = getattr(step, "cache", None)
                if next_cache is None:
                    next_cache = getattr(step, "past_key_values", None)
                if next_cache is None:
                    raise RuntimeError("decode step did not return a cache")
                cache = next_cache
                logits = step.logits[:, -1, :].float()
                del step
        return total / len(cont_ids)


def _generate_texts(
    model: Any,
    tokenizer: Any,
    user_prompts: list[str],
    max_new_tokens: int,
    batch_size: int,
) -> list[str]:
    import torch

    device = torch.device("cuda")
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    eos_id = tokenizer.eos_token_id
    prompt_ids_list = [_chat_ids(tokenizer, [{"role": "user", "content": p}]) for p in user_prompts]
    texts: list[str] = []
    for start in range(0, len(prompt_ids_list), batch_size):
        batch = prompt_ids_list[start : start + batch_size]
        maxlen = max(len(x) for x in batch)
        input_ids = torch.full((len(batch), maxlen), pad_id, dtype=torch.long, device=device)
        attn = torch.zeros_like(input_ids)
        for i, ids in enumerate(batch):
            input_ids[i, maxlen - len(ids) :] = torch.tensor(ids, dtype=torch.long, device=device)
            attn[i, maxlen - len(ids) :] = 1
        with torch.inference_mode():
            out = model.generate(
                input_ids=input_ids,
                attention_mask=attn,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=pad_id,
                eos_token_id=eos_id,
            )
        new = out[:, maxlen:]
        for i in range(len(batch)):
            toks = [int(t) for t in new[i].tolist() if int(t) != pad_id]
            if eos_id is not None and eos_id in toks:
                toks = toks[: toks.index(eos_id)]
            texts.append(tokenizer.decode(toks, skip_special_tokens=True))
        del out, new, input_ids, attn
    return texts


def eval_mmlu_pro(model: Any, tokenizer: Any, rows: list[dict[str, Any]]) -> dict[str, Any]:
    import torch

    letters = "ABCDEFGHIJ"
    letter_ids: dict[str, int] = {}
    for letter in letters:
        ids = tokenizer.encode(letter, add_special_tokens=False)
        if len(ids) != 1:
            raise RuntimeError(f"MMLU letter {letter!r} tokenized to {len(ids)} tokens: {ids}")
        letter_ids[letter] = int(ids[0])
    if len(set(letter_ids.values())) != len(letters):
        raise RuntimeError("MMLU answer letter tokens collide")

    correct = 0
    by_cat: dict[str, dict[str, int]] = {}
    prompt_tokens: list[int] = []
    items = []
    with torch.inference_mode():
        for row in rows:
            n_opts = len(row["options"])
            if n_opts < 2 or n_opts > len(letters):
                raise RuntimeError(f"unexpected MMLU-Pro option count: {n_opts}")
            opts = "\n".join(f"{letters[i]}. {opt}" for i, opt in enumerate(row["options"]))
            user = (
                "The following is a multiple choice question. Choose the single best answer.\n\n"
                f"Question:\n{row['question']}\n\nOptions:\n{opts}\n\n"
                "Respond with only the letter of the correct option."
            )
            ids = _chat_ids(tokenizer, [{"role": "user", "content": user}])
            prompt_tokens.append(len(ids))
            input_ids = torch.tensor([ids], dtype=torch.long, device="cuda")
            logits = _next_logits(model, input_ids)
            logprobs = torch.log_softmax(logits, dim=-1)[0]
            scores = {L: float(logprobs[letter_ids[L]].item()) for L in letters[:n_opts]}
            pred = max(scores, key=scores.get)
            ans = str(row["answer"]).strip().upper()
            ok = pred == ans
            correct += int(ok)
            cat = str(row.get("category", "unknown"))
            entry = by_cat.setdefault(cat, {"n": 0, "correct": 0})
            entry["n"] += 1
            entry["correct"] += int(ok)
            items.append(
                {
                    "id": row.get("question_id"),
                    "category": cat,
                    "answer": ans,
                    "pred": pred,
                    "correct": ok,
                }
            )
    return {
        "n": len(rows),
        "accuracy": correct / len(rows),
        "mean_prompt_tokens": sum(prompt_tokens) / len(prompt_tokens),
        "by_category": {
            k: {"n": v["n"], "accuracy": v["correct"] / v["n"]} for k, v in sorted(by_cat.items())
        },
        "items": items,
    }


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


def eval_gsm8k(
    model: Any, tokenizer: Any, rows: list[dict[str, Any]], max_new_tokens: int, batch_size: int
) -> dict[str, Any]:
    prompts = [
        "Solve this math problem step by step, then write the final answer on a new line as '#### <number>'.\n\n"
        + str(row["question"])
        for row in rows
    ]
    texts = _generate_texts(model, tokenizer, prompts, max_new_tokens, batch_size)
    correct = 0
    n_truncated = 0
    items = []
    for row, text in zip(rows, texts):
        gold = _extract_final_number(str(row["answer"]))
        pred = _extract_final_number(text)
        ok = (
            gold is not None
            and pred is not None
            and abs(pred - gold) <= 1e-6 * max(1.0, abs(gold))
        )
        truncated = "####" not in text
        correct += int(ok)
        n_truncated += int(truncated)
        items.append(
            {
                "question": str(row["question"])[:180],
                "gold": gold,
                "pred": pred,
                "correct": ok,
                "truncated": truncated,
                "generation": text[:240],
            }
        )
    non_trunc = [it for it in items if not it["truncated"]]
    return {
        "n": len(rows),
        "accuracy": correct / len(rows),
        "accuracy_non_truncated": (
            sum(int(it["correct"]) for it in non_trunc) / len(non_trunc) if non_trunc else None
        ),
        "n_truncated": n_truncated,
        "max_new_tokens": max_new_tokens,
        "batch_size": batch_size,
        "items": items,
    }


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


def eval_instruction_following(model: Any, tokenizer: Any, max_new_tokens: int = 64, batch_size: int = 8) -> dict[str, Any]:
    prompts = [case[1] for case in IF_CASES]
    texts = _generate_texts(model, tokenizer, prompts, max_new_tokens, batch_size)
    items = []
    passed = 0
    for (name, _prompt, check), text in zip(IF_CASES, texts):
        try:
            ok = bool(check(text))
        except Exception as exc:  # pragma: no cover - defensive check failure
            ok = False
            text = f"{text}\n[check_error: {exc}]"
        passed += int(ok)
        items.append({"name": name, "passed": ok, "generation": text[:200]})
    return {"n": len(IF_CASES), "accuracy": passed / len(IF_CASES), "items": items}


def _build_long_document(tokenizer: Any, facts: list[tuple[str, str]], target_tokens: int, seed: int) -> str:
    rng = random.Random(seed)
    token_lens = [len(tokenizer.encode(s, add_special_tokens=False)) for s in FILLER_SENTENCES]
    avg = sum(token_lens) / len(token_lens)
    n_sent = max(len(facts) * 4, int(round((target_tokens - 300) / avg)))
    order = list(FILLER_SENTENCES)
    rng.shuffle(order)
    positions: dict[int, list[tuple[str, str]]] = {}
    for i, fact in enumerate(facts):
        pos = int(round((i + 1) * n_sent / (len(facts) + 1)))
        positions.setdefault(pos, []).append(fact)
    parts: list[str] = []
    for j in range(n_sent + 1):
        for key, value in positions.get(j, []):
            parts.append(f"{key} = {value} ;")
        if j < n_sent:
            parts.append(order[j % len(order)])
    return "\n".join(parts)


def eval_long_context_recall(
    model: Any,
    tokenizer: Any,
    facts: list[tuple[str, str]],
    lengths: tuple[int, ...],
    system_prompt: str,
    seed: int,
) -> dict[str, Any]:
    results: dict[str, Any] = {}
    for length in lengths:
        doc = _build_long_document(tokenizer, facts, int(length), seed=seed + int(length))
        correct = 0
        prompt_lens: list[int] = []
        lps_c: list[float] = []
        lps_w: list[float] = []
        items = []
        for i, (key, value) in enumerate(facts):
            wrong_val = facts[(i + 1) % len(facts)][1]
            if wrong_val == value:
                wrong_val = facts[(i + 2) % len(facts)][1]
            messages = [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": f"{doc}\n\nQuestion: What is the value for {key}? Answer with the value only.",
                },
            ]
            prompt_ids = _chat_ids(tokenizer, messages, add_generation_prompt=True)
            prompt_lens.append(len(prompt_ids))
            c_ids = tokenizer.encode(f" {value}", add_special_tokens=False)
            w_ids = tokenizer.encode(f" {wrong_val}", add_special_tokens=False)
            lp_c = _score_continuation(model, prompt_ids, c_ids)
            lp_w = _score_continuation(model, prompt_ids, w_ids)
            ok = lp_c > lp_w
            correct += int(ok)
            lps_c.append(lp_c)
            lps_w.append(lp_w)
            items.append(
                {
                    "key": key,
                    "value": value,
                    "correct": ok,
                    "mean_logprob_correct": lp_c,
                    "mean_logprob_wrong": lp_w,
                }
            )
        n = len(facts)
        results[str(length)] = {
            "target_tokens": length,
            "mean_prompt_tokens": sum(prompt_lens) / n,
            "n_probes": n,
            "forced_choice_acc": correct / n,
            "mean_correct_logprob": sum(lps_c) / n,
            "mean_wrong_logprob": sum(lps_w) / n,
            "value_nll": -sum(lps_c) / n,
            "items": items,
        }
    return results


def eval_chat_retention_static(
    model: Any, tokenizer: Any, facts: list[tuple[str, str]], system_prompt: str
) -> dict[str, Any]:
    correct = 0
    lps_c: list[float] = []
    lps_w: list[float] = []
    items = []
    for i, (key, value) in enumerate(facts):
        wrong_val = facts[(i + 5) % len(facts)][1]
        if wrong_val == value:
            wrong_val = facts[(i + 7) % len(facts)][1]
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Question: What is the value for {key}? Answer with the value only."},
        ]
        prompt_ids = _chat_ids(tokenizer, messages, add_generation_prompt=True)
        c_ids = tokenizer.encode(f" {value}", add_special_tokens=False)
        w_ids = tokenizer.encode(f" {wrong_val}", add_special_tokens=False)
        lp_c = _score_continuation(model, prompt_ids, c_ids)
        lp_w = _score_continuation(model, prompt_ids, w_ids)
        ok = lp_c > lp_w
        correct += int(ok)
        lps_c.append(lp_c)
        lps_w.append(lp_w)
        items.append(
            {
                "key": key,
                "value": value,
                "correct": ok,
                "mean_logprob_correct": lp_c,
                "mean_logprob_wrong": lp_w,
            }
        )
    n = len(facts)
    return {
        "n_facts": n,
        "forced_choice_acc": correct / n,
        "value_nll": -sum(lps_c) / n,
        "mean_correct_logprob": sum(lps_c) / n,
        "mean_wrong_logprob": sum(lps_w) / n,
        "items": items,
    }


def _sample_rows(dataset: Any, n: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    idx = sorted(rng.sample(range(len(dataset)), min(int(n), len(dataset))))
    return [dict(dataset[int(i)]) for i in idx]


@app.function(
    image=image,
    gpu="L40S",
    timeout=45 * 60,
    volumes={"/root/.cache/huggingface": hf_cache_vol},
)
def capability_eval(
    model_id: str = "Qwen/Qwen3-4B-Instruct-2507",
    quantize_weights: str = "none",
    seed: int = 0,
    mmlu_n: int = 300,
    gsm8k_n: int = 100,
    gsm8k_max_new: int = 512,
    gsm8k_batch: int = 8,
    long_ctx_lengths: tuple[int, ...] = (4096, 16384),
    long_ctx_facts: int = 8,
    long_ctx_system_prompt: str = "",
    quantize_embeddings: str = "none",
) -> dict[str, Any]:
    if "/root" not in sys.path:
        sys.path.insert(0, "/root")
    import torch
    import transformers
    from datasets import load_dataset

    from plastic_core.backbone.hf_loader import load_text_lm
    from plastic_core.benchmarks.generators import generate_associative_recall
    from plastic_core.harness.chat_protocol import DEFAULT_CHAT_SYSTEM_PROMPT

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available in Modal container")
    torch.manual_seed(seed)
    run_id = uuid.uuid4().hex[:12]
    started = time.time()

    print("LOADING_DATASETS", model_id, quantize_weights)
    mmlu_ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
    gsm_ds = load_dataset("openai/gsm8k", "main", split="test")
    hf_cache_vol.commit()
    mmlu_rows = _sample_rows(mmlu_ds, mmlu_n, seed)
    gsm_rows = _sample_rows(gsm_ds, gsm8k_n, seed)
    print("DATASETS_READY", len(mmlu_ds), len(gsm_ds), "sampled", len(mmlu_rows), len(gsm_rows))

    tokenizer, model = load_text_lm(model_id, quantize_weights, quantize_embeddings)
    hf_cache_vol.commit()
    _free_cuda()
    resident_bytes = int(torch.cuda.memory_allocated(0))
    print("MODEL_LOADED", type(model).__name__, "resident_gb", round(resident_bytes / 1e9, 3))

    # Warm up generation + forward paths once before any scored task.
    warm_text = _generate_texts(
        model, tokenizer, ["What is 1 + 1? Answer with only the number."], max_new_tokens=4, batch_size=1
    )
    print("WARMUP_GEN", repr(warm_text[0][:60]))
    _free_cuda()

    results: dict[str, Any] = {}
    timings: dict[str, float] = {}

    t0 = time.perf_counter()
    results["mmlu_pro"] = eval_mmlu_pro(model, tokenizer, mmlu_rows)
    timings["mmlu_pro"] = time.perf_counter() - t0
    print("MMLU_DONE", results["mmlu_pro"]["n"], round(results["mmlu_pro"]["accuracy"], 4), f"{timings['mmlu_pro']:.1f}s")
    _free_cuda()

    t0 = time.perf_counter()
    results["gsm8k"] = eval_gsm8k(model, tokenizer, gsm_rows, gsm8k_max_new, gsm8k_batch)
    timings["gsm8k"] = time.perf_counter() - t0
    print("GSM8K_DONE", results["gsm8k"]["n"], round(results["gsm8k"]["accuracy"], 4), f"{timings['gsm8k']:.1f}s")
    _free_cuda()

    t0 = time.perf_counter()
    results["instruction_following"] = eval_instruction_following(model, tokenizer)
    timings["instruction_following"] = time.perf_counter() - t0
    print(
        "IF_DONE",
        results["instruction_following"]["n"],
        round(results["instruction_following"]["accuracy"], 4),
        f"{timings['instruction_following']:.1f}s",
    )
    _free_cuda()

    # Same facts as experiments/retention_hybrid.py (deterministic eval split).
    cfg = {
        "seed": seed,
        "n_target_pairs": 12,
        "n_distractor_pairs": 4,
        "repeats_per_target": 1,
        "repeats_per_distractor": 1,
        "distractor_ratio": 1.0,
        "probe_probability": 0.0,
        "warmup_segments": 0,
        "max_segments": 64,
        "split_seeds": {"train": 9001, "validation": 9101, "eval": 9201},
        "require_routine": False,
    }
    stream = generate_associative_recall(cfg, split="eval")
    facts: list[tuple[str, str]] = []
    for seg in stream.segments:
        text = seg.text.strip()
        if " = " not in text:
            continue
        left, right = text.split(" = ", 1)
        facts.append((left.strip(), right.rstrip(";").strip()))
    facts = facts[:16]

    t0 = time.perf_counter()
    results["chat_retention_static"] = eval_chat_retention_static(
        model, tokenizer, facts, DEFAULT_CHAT_SYSTEM_PROMPT
    )
    timings["chat_retention_static"] = time.perf_counter() - t0
    ret = results["chat_retention_static"]
    print(
        "CHAT_RETENTION_DONE",
        ret["n_facts"],
        round(ret["forced_choice_acc"], 4),
        round(ret["value_nll"], 3),
        f"{timings['chat_retention_static']:.1f}s",
    )
    _free_cuda()

    t0 = time.perf_counter()
    long_facts = LONG_FACTS[: int(long_ctx_facts)]
    long_system_prompt = long_ctx_system_prompt or DEFAULT_CHAT_SYSTEM_PROMPT
    results["long_context_recall"] = eval_long_context_recall(
        model,
        tokenizer,
        long_facts,
        tuple(int(x) for x in long_ctx_lengths),
        long_system_prompt,
        seed=seed,
    )
    timings["long_context_recall"] = time.perf_counter() - t0
    for length, res in results["long_context_recall"].items():
        print(
            "LONG_CTX_DONE",
            length,
            res["n_probes"],
            round(res["forced_choice_acc"], 4),
            f"prompt_tokens~{res['mean_prompt_tokens']:.0f}",
            f"{timings['long_context_recall']:.1f}s",
        )
    _free_cuda()

    return {
        "run_id": run_id,
        "model_id": model_id,
        "quantize_weights": quantize_weights,
        "quantize_embeddings": quantize_embeddings,
        "model_class": type(model).__name__,
        "transformers_version": transformers.__version__,
        "torch_version": torch.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "seed": seed,
        "resident_weight_bytes": resident_bytes,
        "config": {
            "mmlu_n": len(mmlu_rows),
            "gsm8k_n": len(gsm_rows),
            "gsm8k_max_new": gsm8k_max_new,
            "gsm8k_batch": gsm8k_batch,
            "long_ctx_lengths": [int(x) for x in long_ctx_lengths],
            "long_ctx_facts": len(long_facts),
            "long_ctx_system_prompt": long_system_prompt,
        },
        "results": results,
        "timings": timings,
        "wall_seconds": time.time() - started,
    }


@app.local_entrypoint()
def main(
    model_id: str = "Qwen/Qwen3-4B-Instruct-2507",
    quantize_weights: str = "none",
    seed: int = 0,
    seeds: str = "",
    mmlu_n: int = 300,
    gsm8k_n: int = 100,
    gsm8k_max_new: int = 512,
    gsm8k_batch: int = 8,
    long_ctx_lengths: str = "4096,16384",
    long_ctx_system_prompt: str = "",
    quantize_embeddings: str = "none",
) -> None:
    lengths = tuple(int(x) for x in long_ctx_lengths.split(",") if x.strip())
    seed_list = [int(x) for x in seeds.split(",") if x.strip()] or [int(seed)]
    out_dir = REPO_ROOT / "experiments" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = model_id.replace("/", "_").replace(".", "p")
    for run_seed in seed_list:
        payload = capability_eval.remote(
            model_id,
            quantize_weights,
            run_seed,
            mmlu_n,
            gsm8k_n,
            gsm8k_max_new,
            gsm8k_batch,
            lengths,
            8,
            long_ctx_system_prompt,
            quantize_embeddings,
        )
        emb_slug = "" if quantize_embeddings == "none" else f"_emb{quantize_embeddings}"
        out_path = out_dir / (
            f"{payload['run_id']}_capability_{slug}_{quantize_weights}{emb_slug}_s{run_seed}.json"
        )
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        r = payload["results"]
        summary = {
            "model_id": model_id,
            "quant": quantize_weights,
            "seed": run_seed,
            "resident_gb": round(payload["resident_weight_bytes"] / 1e9, 3),
            "mmlu_pro_acc": round(r["mmlu_pro"]["accuracy"], 4),
            "gsm8k_acc": round(r["gsm8k"]["accuracy"], 4),
            "if_acc": round(r["instruction_following"]["accuracy"], 4),
            "chat_retention_acc": round(r["chat_retention_static"]["forced_choice_acc"], 4),
            "chat_retention_nll": round(r["chat_retention_static"]["value_nll"], 3),
            "long_ctx": {
                k: {
                    "acc": round(v["forced_choice_acc"], 4),
                    "nll": round(v["value_nll"], 3),
                    "prompt_tokens": round(v["mean_prompt_tokens"]),
                }
                for k, v in r["long_context_recall"].items()
            },
            "wall_seconds": round(payload["wall_seconds"], 1),
        }
        print("CAPABILITY_OK", json.dumps(summary, indent=2))
        print("WROTE", out_path)


if __name__ == "__main__":
    app.run()
