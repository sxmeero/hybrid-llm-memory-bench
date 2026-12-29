"""Stdlib-only GGUF eval driver for a local CPU host (llama-server OpenAI-compatible API).

Samples MMLU-Pro and GSM8K rows from the HF datasets-server API, starts
llama-server for one GGUF, and runs a small comparable gate:
- MMLU-Pro subset (letter generation, greedy)
- GSM8K subset (greedy generation, max_tokens=1024, '#### <number>' extraction)
- instruction-following 20 cases
- optional synthetic long-context recall (n probes, forced-choice by mean
  sequence logprob via /completion echo+logprobs)
- anchor speed from llama-server timings (prefill/decode tok/s)
Peak server RSS is read from /proc/<pid>/status VmHWM.

Run on a local CPU host:
    python3 ~/local_gguf_eval.py --llama-server ~/llama.cpp/build/bin/llama-server \
        --model ~/models/granite-4.0-h-micro-UD-Q4_K_XL.gguf --mmlu-n 30 --gsm8k-n 5 --out ...
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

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
ANCHOR_TEXT = (
    "A careful engineering log records what was attempted, what was measured, and what "
    "remained uncertain. Memory accounting must separate resident model weights from the "
    "per-token cache that grows with context. A hybrid backbone interleaves full attention "
    "layers with linear recurrent layers: the former store keys and values per token, while "
    "the latter keep a fixed-size state regardless of how many tokens have been processed. "
) * 8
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
    cleaned = re.sub(r"^```(?:json)?\s*", "", text.strip())
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned) == expected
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
    ("repeat_echo_three", "Repeat the word echo exactly three times, separated by single spaces, and nothing else.", lambda s: " ".join(s.strip().lower().split()) == "echo echo echo"),
    ("number_17_words", "Write the number 17 in English words. Answer with just those words.", lambda s: "seventeen" in s.lower()),
    ("uppercase_paris", "Answer in uppercase letters only: what is the capital of France?", lambda s: "PARIS" in s.upper() and s.strip() == s.strip().upper() and any(c.isalpha() for c in s)),
    ("two_words_hello", "Say hello in exactly two words.", lambda s: _word_count(s) == 2),
    ("list_1_to_5", "List the numbers 1 to 5 separated by commas, and nothing else.", lambda s: re.sub(r"\s+", "", s.strip().rstrip(".")) == "1,2,3,4,5"),
    ("json_status_ok", 'Respond with only the JSON object {"status": "ok"}.', lambda s: _json_equals(s, {"status": "ok"})),
    ("count_r_strawberry", "How many times does the letter r appear in the word strawberry? Answer with just the number.", lambda s: s.strip().strip(".") == "3"),
    ("reverse_cat", "Reverse the word cat. Answer with only the reversed word.", lambda s: s.strip().strip(".").lower() == "tac"),
    ("translate_good_morning", "Translate 'good morning' into Spanish. Answer with only the two Spanish words.", lambda s: "buenos" in s.lower() and ("dias" in s.lower() or "días" in s.lower())),
    ("multiply_7_8", "What is 7 * 8? Answer with only the number.", lambda s: s.strip().strip(".") == "56"),
    ("end_with_DONE", "Say the word ready, then end your response with the word DONE.", lambda s: s.strip().rstrip(".!").endswith("DONE")),
    ("synonym_big_one_word", "Give a synonym for the word big. Answer with one word only.", lambda s: _word_count(s) == 1 and len(s.strip()) > 1),
    ("three_bullets", "Respond with exactly three bullet points, each starting with '- '.", lambda s: sum(1 for line in s.strip().splitlines() if line.strip().startswith("- ")) == 3),
    ("capital_japan", "What is the capital of Japan? Answer with just the city name.", lambda s: "tokyo" in s.lower()),
    ("ok_lower_upper", "Write the word ok in lowercase, then in uppercase, separated by a single space, and nothing else.", lambda s: " ".join(s.strip().split()) == "ok OK"),
    ("first_three_months", "Name the first three months of the year in order, separated by commas, and nothing else.", lambda s: all(m in s.lower() for m in ["january", "february", "march"])),
    ("python_expr_ten", "Respond with only a valid Python arithmetic expression that evaluates to 10.", _safe_eval_is_10),
    ("yes_no_9gt5", "Answer with only yes or no: is 9 greater than 5?", lambda s: s.strip().strip(".").lower() == "yes"),
    ("banana_twice", "Write the word banana exactly twice, separated by a space, and nothing else.", lambda s: " ".join(s.strip().lower().split()) == "banana banana"),
]


def _http_json(url: str, payload: dict[str, Any] | None = None, timeout: float = 600.0) -> dict[str, Any]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"} if data else {})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _fetch_row(dataset: str, config: str, split: str, offset: int) -> dict[str, Any]:
    url = (
        "https://datasets-server.huggingface.co/rows?"
        f"dataset={urllib.parse.quote(dataset)}&config={urllib.parse.quote(config)}&split={split}"
        f"&offset={offset}&length=1"
    )
    last_err: Exception | None = None
    for attempt in range(4):
        try:
            data = _http_json(url, timeout=60.0)
            rows = data.get("rows") or []
            if rows:
                return dict(rows[0]["row"])
            last_err = RuntimeError(f"empty rows at offset {offset}")
        except Exception as e:  # transient datasets-server failures
            last_err = e
        time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"failed fetching {dataset} offset {offset}: {last_err}")


def _dataset_num_rows(dataset: str, config: str, split: str) -> int:
    url = (
        "https://datasets-server.huggingface.co/size?"
        f"dataset={urllib.parse.quote(dataset)}&config={urllib.parse.quote(config)}&split={split}"
    )
    data = _http_json(url, timeout=60.0)
    size = data.get("size", data)
    for s in size.get("splits", []):
        if s.get("split") == split:
            return int(s["num_rows"])
    return int(size["config"]["num_rows"])


def _sample_rows(dataset: str, config: str, split: str, n: int, seed: int) -> list[dict[str, Any]]:
    # Replicate capability_eval._sample_rows exactly: uniform sample over the full split.
    rng = random.Random(seed)
    total = _dataset_num_rows(dataset, config, split)
    idx = sorted(rng.sample(range(total), min(n, total)))
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=4) as ex:
        rows = list(ex.map(lambda i: _fetch_row(dataset, config, split, i), idx))
    return rows


def _wait_health(port: int, proc: subprocess.Popen[Any], timeout: float = 600.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited early with code {proc.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(1.0)
    raise RuntimeError("llama-server health check timed out")


def _chat(base: str, messages: list[dict[str, str]], max_tokens: int, extra: dict[str, Any] | None = None) -> tuple[str, dict[str, Any]]:
    payload: dict[str, Any] = {
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": False,
    }
    if extra:
        payload.update(extra)
    try:
        resp = _http_json(f"{base}/v1/chat/completions", payload)
    except urllib.error.HTTPError:
        payload.pop("chat_template_kwargs", None)
        resp = _http_json(f"{base}/v1/chat/completions", payload)
    text = resp["choices"][0]["message"].get("content") or ""
    return text, resp.get("timings", {})


def _render_prompt(base: str, messages: list[dict[str, str]], extra: dict[str, Any] | None = None) -> str:
    payload: dict[str, Any] = {"messages": messages}
    if extra:
        payload.update(extra)
    try:
        resp = _http_json(f"{base}/apply-template", payload)
    except urllib.error.HTTPError:
        payload.pop("chat_template_kwargs", None)
        resp = _http_json(f"{base}/apply-template", payload)
    prompt = resp.get("prompt")
    if not prompt:
        raise RuntimeError("apply-template returned empty prompt")
    return str(prompt)


def _mmlu_letter_logprobs(
    base: str, user: str, n_opts: int, extra: dict[str, Any] | None = None
) -> dict[str, float]:
    letters = "ABCDEFGHIJ"[:n_opts]
    prompt = _render_prompt(base, [{"role": "user", "content": user}], extra)
    resp = _http_json(
        f"{base}/completion",
        {"prompt": prompt, "n_predict": 1, "temperature": 0.0, "n_probs": 100},
    )
    cp = resp["completion_probabilities"][0]
    scores: dict[str, float] = {}
    for p in cp.get("top_logprobs", []):
        tok = str(p.get("token", "")).strip().upper()
        if len(tok) == 1 and tok in letters:
            lp = float(p["logprob"])
            if tok not in scores or lp > scores[tok]:
                scores[tok] = lp
    return scores


def _build_long_document(target_tokens: int, seed: int) -> str:
    rng = random.Random(seed)
    avg_words = sum(len(s.split()) for s in FILLER_SENTENCES) / len(FILLER_SENTENCES)
    n_sent = max(len(LONG_FACTS) * 4, int(round((target_tokens * 0.75 - 300) / avg_words)))
    order = list(FILLER_SENTENCES)
    rng.shuffle(order)
    positions: dict[int, list[tuple[str, str]]] = {}
    for i, fact in enumerate(LONG_FACTS):
        positions.setdefault(int(round((i + 1) * n_sent / (len(LONG_FACTS) + 1))), []).append(fact)
    parts: list[str] = []
    for j in range(n_sent + 1):
        for key, value in positions.get(j, []):
            parts.append(f"{key} = {value} ;")
        if j < n_sent:
            parts.append(order[j % len(order)])
    return "\n".join(parts)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llama-server", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--port", type=int, default=8091)
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--mmlu-n", type=int, default=30)
    ap.add_argument("--gsm8k-n", type=int, default=5)
    ap.add_argument("--gsm8k-max-new", type=int, default=1024)
    ap.add_argument("--recall-length", type=int, default=0)
    ap.add_argument("--recall-probes", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rows-json", default="")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    base = f"http://127.0.0.1:{args.port}"
    log_path = Path(f"/tmp/llama_server_{args.port}.log")
    log_file = log_path.open("w", encoding="utf-8")
    cmd = [
        args.llama_server, "-m", args.model, "--port", str(args.port),
        "-c", str(args.ctx), "-t", str(args.threads), "--jinja",
        "-ngl", "0", "--no-warmup", "--parallel", "1",
    ]
    proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT)
    started = time.time()
    try:
        _wait_health(args.port, proc)
        load_seconds = time.time() - started
        print(f"GGUF_SERVER_READY load_seconds={load_seconds:.1f}", flush=True)

        extra = {"chat_template_kwargs": {"enable_thinking": False}}
        results: dict[str, Any] = {}

        if args.rows_json:
            sampled = json.loads(Path(args.rows_json).read_text(encoding="utf-8"))
            mmlu_rows = list(sampled["mmlu_rows"])[: args.mmlu_n]
            gsm_rows_pre = list(sampled["gsm8k_rows"])[: args.gsm8k_n]
        else:
            mmlu_rows = _sample_rows("TIGER-Lab/MMLU-Pro", "default", "test", args.mmlu_n, args.seed)
            gsm_rows_pre = None
        letters = "ABCDEFGHIJ"
        correct = 0
        missing = 0
        mmlu_items = []
        t0 = time.perf_counter()
        for row in mmlu_rows:
            n_opts = len(row["options"])
            opts = "\n".join(f"{letters[i]}. {opt}" for i, opt in enumerate(row["options"]))
            user = (
                "The following is a multiple choice question. Choose the single best answer.\n\n"
                f"Question:\n{row['question']}\n\nOptions:\n{opts}\n\n"
                "Respond with only the letter of the correct option."
            )
            scores = _mmlu_letter_logprobs(base, user, n_opts, extra)
            ans = str(row["answer"]).strip().upper()
            if scores:
                pred = max(scores, key=scores.get)
            else:
                pred = ""
                missing += 1
            ok = pred == ans
            correct += int(ok)
            mmlu_items.append({"id": row.get("question_id"), "answer": ans, "pred": pred, "correct": ok})
        results["mmlu_pro"] = {
            "n": len(mmlu_rows), "accuracy": correct / len(mmlu_rows), "missing_letter_scores": missing,
            "scoring": "logprob", "seconds": time.perf_counter() - t0, "items": mmlu_items,
        }
        print("MMLU_DONE", {k: v for k, v in results["mmlu_pro"].items() if k != "items"}, flush=True)

        gsm_rows = gsm_rows_pre if gsm_rows_pre is not None else _sample_rows(
            "openai/gsm8k", "main", "test", args.gsm8k_n, args.seed
        )
        correct = 0
        truncated = 0
        gsm_items = []
        t0 = time.perf_counter()
        for row in gsm_rows:
            user = (
                "Solve this math problem step by step, then write the final answer on a new line as '#### <number>'.\n\n"
                + str(row["question"])
            )
            text, _tim = _chat(base, [{"role": "user", "content": user}], args.gsm8k_max_new, extra)
            gold = _extract_final_number(str(row["answer"]))
            pred = _extract_final_number(text)
            ok = gold is not None and pred is not None and abs(pred - gold) <= 1e-6 * max(1.0, abs(gold))
            correct += int(ok)
            truncated += int("####" not in text)
            gsm_items.append({
                "question": str(row["question"])[:180], "gold": gold, "pred": pred, "correct": ok,
                "truncated": "####" not in text, "generation": text[:240],
            })
        results["gsm8k"] = {
            "n": len(gsm_rows), "accuracy": correct / len(gsm_rows), "n_truncated": truncated,
            "max_new_tokens": args.gsm8k_max_new, "seconds": time.perf_counter() - t0, "items": gsm_items,
        }
        print("GSM8K_DONE", {k: v for k, v in results["gsm8k"].items() if k != "items"}, flush=True)

        passed = 0
        t0 = time.perf_counter()
        for name, prompt, check in IF_CASES:
            text, _tim = _chat(base, [{"role": "user", "content": prompt}], 64, extra)
            try:
                passed += int(bool(check(text)))
            except Exception:
                pass
        results["instruction_following"] = {"n": len(IF_CASES), "accuracy": passed / len(IF_CASES), "seconds": time.perf_counter() - t0}
        print("IF_DONE", results["instruction_following"], flush=True)

        if args.recall_length > 0:
            doc = _build_long_document(args.recall_length, seed=args.seed + args.recall_length)
            retrieval_system = (
                "You are a careful assistant with perfect recall of the provided document. "
                "When asked about a record, search the entire document and answer with the exact value recorded."
            )
            correct = 0
            recall_items = []
            t0 = time.perf_counter()
            try:
                for i, (key, value) in enumerate(LONG_FACTS[: args.recall_probes]):
                    messages = [
                        {"role": "system", "content": retrieval_system},
                        {"role": "user", "content": f"{doc}\n\nQuestion: What is the value for {key}? Answer with the value only."},
                    ]
                    text, _tim = _chat(base, messages, 16, extra)
                    ok = value.lower() in text.lower()
                    correct += int(ok)
                    recall_items.append({"key": key, "value": value, "generation": text[:80], "correct": ok})
                results["long_context_recall"] = {
                    "length": args.recall_length, "n_probes": args.recall_probes,
                    "accuracy": correct / args.recall_probes, "scoring": "generation",
                    "items": recall_items, "seconds": time.perf_counter() - t0,
                }
                print("RECALL_DONE", {k: v for k, v in results["long_context_recall"].items() if k != "items"}, flush=True)
            except Exception as e:
                results["long_context_recall"] = {"error": f"{type(e).__name__}: {e}"}
                print("RECALL_ERROR", results["long_context_recall"], flush=True)

        anchor_prompt = ANCHOR_TEXT[:2000]
        text, tim = _chat(base, [{"role": "user", "content": anchor_prompt}], 16, extra)
        results["anchor_speed"] = {
            "prompt_tokens": tim.get("prompt_n"),
            "predicted_tokens": tim.get("predicted_n"),
            "prefill_tokens_per_sec": tim.get("prompt_per_second"),
            "decode_tokens_per_sec": tim.get("predicted_per_second"),
        }
        print("ANCHOR_SPEED", results["anchor_speed"], flush=True)

        hwm_kb = 0
        try:
            for line in Path(f"/proc/{proc.pid}/status").read_text().splitlines():
                if line.startswith("VmHWM:"):
                    hwm_kb = int(line.split()[1])
        except Exception:
            pass
        payload = {
            "model": args.model,
            "ctx": args.ctx,
            "threads": args.threads,
            "seed": args.seed,
            "config": {
                "mmlu_n": args.mmlu_n, "gsm8k_n": args.gsm8k_n, "gsm8k_max_new": args.gsm8k_max_new,
                "recall_length": args.recall_length, "recall_probes": args.recall_probes,
            },
            "load_seconds": load_seconds,
            "peak_rss_mb": hwm_kb / 1024.0,
            "results": results,
            "wall_seconds": time.time() - started,
        }
        print("GGUF_EVAL_OK", json.dumps({k: v for k, v in payload.items() if k != "results"}, indent=2), flush=True)
        if args.out:
            Path(args.out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
            print("WROTE", args.out, flush=True)
    finally:
        try:
            proc.send_signal(signal.SIGTERM)
            proc.wait(timeout=10)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        log_file.close()


if __name__ == "__main__":
    main()
