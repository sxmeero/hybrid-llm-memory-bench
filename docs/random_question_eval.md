# Randomized 20-question eval (4B / 9GB class) — 2026-12-28

Runner: `experiments/random_question_eval.py` (Modal L40S, vLLM 0.36; NF4 via HF
transformers 5.27.1 because vLLM 0.36 has no bitsandbytes quantization). Questions:
`experiments/local_question_bank.py`, fixed seed **20261228**, 20 stratified tasks.
Grader: `experiments/question_bank_grader.py` (deterministic; no LLM judge).
Summary artifacts: `experiments/results/random_questions_summary_s20261228.json` / `.txt`
(plus CPU comparison `experiments/results/bonsai_cpu_random20_s20261228.json`).

## Results

| model | role | build | backend | passed | accuracy |
|---|---|---|---:|---:|---:|
| Qwen3.5-4B bf16 | baseline | full weight (~8.5 GB) | vLLM | 15/20 | 75% |
| NVIDIA Nemotron 3 Nano 4B BF16 | baseline | full weight (~8 GB) | vLLM | 15/20 | 75% |
| Qwen3.5-4B NF4 | ours | ~3.3 GB resident (on-the-fly NF4) | HF transformers | 14/20 | 70% |
| Qwen3.5-4B QuantTrio AWQ + fp8 KV | ours | ~3.3 GB resident | vLLM | 14/20 | 70% |
| Qwen3.5-4B Hob-forge FP8 + fp8 KV | ours | 5.65 GB on disk | vLLM | 15/20 | 75% |
| Granite 4.0-h-micro FP8 + fp8 KV | ours | ~3.2 GB resident | vLLM | 12/20 | 60% |

One grader false-negative was corrected after inspecting generations: Granite answered
`The Pacific Ocean.` and the `know_pacific` checker only listed `pacific` / `pacific
ocean`; adding `the pacific ocean` changed Granite from 11/20 to 12/20. All other grades
were unchanged.

## By category (correct/n)

| category | Qwen3.5 bf16 | Nemotron 3 Nano | Qwen3.5 NF4 | QuantTrio AWQ | Hob-forge FP8 | Granite hybrid FP8 |
|---|---:|---:|---:|---:|---:|---:|
| knowledge | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |
| math | 2/3 | 2/3 | 1/3 | 2/3 | 2/3 | 0/3 |
| logic | 1/2 | 1/2 | 1/2 | 1/2 | 1/2 | 1/2 |
| code | 1/3 | 1/3 | 1/3 | 1/3 | 1/3 | 1/3 |
| instruction_following | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 |
| structured_output | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 |
| long_context | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 | 2/2 |
| honesty | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 |
| multilingual | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 | 1/1 |
| summarization | 1/2 | 1/2 | 1/2 | 0/2 | 1/2 | 0/2 |

## Per-question matrix (P=pass, .=fail)

| question | category | Qwen3.5 bf16 | Nemotron | NF4 | AWQ | Hob-forge FP8 | Granite FP8 |
|---|---|---:|---:|---:|---:|---:|---:|
| know_pacific | knowledge | P | P | P | P | P | P |
| know_shakespeare | knowledge | P | P | P | P | P | P |
| know_mitochondria | knowledge | P | P | P | P | P | P |
| math_pens_change_1 | math | P | . | . | P | P | . |
| math_machines_0 | math | P | P | P | P | P | . |
| math_speed_time | math | . | P | . | . | . | . |
| logic_day_3 | logic | . | . | . | . | . | . |
| logic_syllogism | logic | P | P | P | P | P | P |
| code_trace_list_1 | code | . | . | . | . | . | . |
| code_trace_string | code | . | . | . | . | . | . |
| code_palindrome | code | P | P | P | P | P | P |
| instr_bullets_1 | instruction_following | P | P | P | P | P | P |
| instr_spanish_library | instruction_following | P | P | P | P | P | P |
| json_event | structured_output | P | P | P | P | P | P |
| longctx_lookup_0 | long_context | P | P | P | P | P | P |
| longctx_lookup_1 | long_context | P | P | P | P | P | P |
| honesty_imaginary_2 | honesty | P | P | P | P | P | P |
| fr_capital | multilingual | P | P | P | P | P | P |
| summary_teacher | summarization | P | P | P | . | P | . |
| summary_chef | summarization | . | . | . | . | . | . |

## What failed (all six unless noted)

- `logic_day_3`: 200 days from Thursday is Monday; models answered Wednesday or Thursday.
- `code_trace_list_1`: expected `3 3 4 True False`; answers differed on z length/identity.
- `code_trace_string`: expected `ehe acehea 6`; all models mis-sliced/reversed `aeheca`.
- `summary_chef`: exact 10-word constraint; answers were 8-9 words.
- `math_speed_time`: 36 km at 18 km/h = 120 minutes; Qwen variants answered `2` (hours).
- `math_pens_change_1`: change is $8.00; Nemotron/NF4/Granite answered $0.00.
- `summary_teacher`: AWQ and Granite gave 9/8 words instead of 10.
- `math_machines_0`: Granite answered 4 minutes instead of 8.

## Fairness / anti-cheat audit

- Same seed (20261228), same 20 IDs and prompts for all six models (verified by comparing
  `question_ids` and prompt text across JSONs); no system prompt, tools, retrieval, or
  few-shot examples; no checker/expected values/tests in the prompt.
- Greedy decoding (`temperature=0`), one generation per question, max 512 tokens, no
  retries/best-of-N. Thinking disabled where the chat template supports `enable_thinking`.
- Code tasks: only the function prompt is sent; hidden tests stay in the grader. Generated
  code is AST-checked (no imports, no dunder access, no open/exec/eval/getattr) and run in
  an isolated subprocess with a 5-second timeout.
- Long-context questions legitimately contain the answer inside their own document.
- Caveat: NF4 uses HF transformers while the other five use vLLM (vLLM 0.36 removed
  bitsandbytes). Same prompts/greedy settings/grader; engine differs only for NF4.
- `math_pens_change_1` uses a regex that accepts the correct dollar amount anywhere in
  the response; Qwen variants gave reasoning ending in `$8.00` and passed. The other
  instruction-following/summarization checks are stricter (exact bullet lines, exact word
  counts, exact JSON).
- n=20 is a smoke/diagnostic set, not a statistically precise benchmark; full MMLU-Pro/
  GSM8K numbers remain in `docs/memory_efficiency_report.md` §12.3/§12.10.
