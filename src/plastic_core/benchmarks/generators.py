"""Deterministic procedural streams with token-level routine/novel labels.

Deterministic synthetic stream generators:
- associative_recall: synthetic key/value pairs; first presentation = novel, repeats/probes = routine.
- compositional_rule: finite-alphabet rules; first demonstrations = novel, repeats/probes = routine.

Only stdlib random.Random(seed) is used; output is byte-identical for a fixed config.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Literal, Mapping, Sequence

Label = Literal["routine", "novel", "warmup"]
VALID_LABELS = ("routine", "novel", "warmup")


@dataclass(frozen=True)
class Segment:
    text: str
    label: Label


@dataclass(frozen=True)
class Stream:
    kind: str
    seed: int
    split: str
    segments: tuple[Segment, ...]
    pool_keys: tuple[str, ...] = field(default_factory=tuple)

    def dump_jsonl(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="\n") as f:
            for i, seg in enumerate(self.segments):
                f.write(
                    json.dumps(
                        {
                            "kind": self.kind,
                            "seed": self.seed,
                            "split": self.split,
                            "segment_index": i,
                            "label": seg.label,
                            "text": seg.text,
                        },
                        sort_keys=True,
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        return path


def _check_label(label: str) -> Label:
    if label not in VALID_LABELS:
        raise ValueError(f"invalid label: {label!r}")
    return label  # type: ignore[return-value]


def expand_segment_labels(
    segments: Sequence[Segment],
    tokenize: Callable[[str], Sequence[int]],
) -> tuple[list[int], list[Label]]:
    """Tokenize each segment and expand its label over the emitted tokens."""
    token_ids: list[int] = []
    labels: list[Label] = []
    for seg in segments:
        ids = list(tokenize(seg.text))
        if not ids:
            continue
        lbl: Label = _check_label(seg.label)
        token_ids.extend(ids)
        labels.extend([lbl] * len(ids))
    if not token_ids:
        raise ValueError("stream produced zero tokens")
    return token_ids, labels


def _split_seed(config: Mapping[str, Any], split: str) -> int:
    split_seeds = config.get("split_seeds")
    if isinstance(split_seeds, Mapping) and split in split_seeds:
        value = split_seeds[split]
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"split seed for {split!r} must be an int, got {value!r}")
        return value
    if split == "train":
        value = config.get("seed", 0)
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"seed must be an int, got {value!r}")
        return value
    raise KeyError(f"no split seed configured for split={split!r}")


# --------------------------------------------------------------------------- #
# Associative recall
# --------------------------------------------------------------------------- #

_NL_FIRST_NAMES = (
    "Alice", "Bruno", "Carla", "Dennis", "Elena", "Farid", "Greta", "Hugo",
    "Iris", "Jonas", "Kira", "Liam", "Mona", "Nolan", "Olga", "Priam",
    "Quinn", "Rosa", "Simon", "Tessa", "Umberto", "Vera", "Wesley", "Xenia",
    "Yusuf", "Zara", "Amara", "Benedikt", "Celine", "Darius", "Esme", "Felix",
)
_NL_LAST_NAMES = (
    "Adams", "Baker", "Carter", "Diaz", "Evans", "Fischer", "Gomez", "Hughes",
    "Ivanov", "Jensen", "Khan", "Lopez", "Miller", "Novak", "Ortiz", "Patel",
    "Quintero", "Rossi", "Silva", "Tanaka", "Ueda", "Vargas", "Weber", "Xu",
    "Yilmaz", "Zimmermann", "Andersen", "Bianchi", "Costa", "Dubois", "Engel", "Ferreira",
)
_NL_PLACES = (
    "Paris", "Tokyo", "Cairo", "Lima", "Oslo", "Rome", "Delhi", "Accra",
    "Quito", "Riga", "Bern", "Doha", "Kyiv", "Minsk", "Tunis", "Vienna",
    "Athens", "Bogota", "Cebu", "Dakar", "Edinburgh", "Fargo", "Ghent", "Hanoi",
    "Ibiza", "Jaipur", "Kigali", "Lisbon", "Madrid", "Naples", "Odesa", "Prague",
)
_NL_COLORS = (
    "Amber", "Blue", "Coral", "Dusk", "Emerald", "Frost", "Gold", "Hazel",
    "Indigo", "Jade", "Khaki", "Lilac", "Moss", "Onyx", "Pearl", "Ruby",
    "Slate", "Teal", "Umber", "Violet", "White", "Xanadu", "Yellow", "Zinc",
    "Apricot", "Burgundy", "Cobalt", "Denim", "Ebony", "Flint", "Garnet", "Honey",
)

def _natural_key_pool(split: str, count: int, rng: random.Random) -> list[str]:
    if count > min(len(_NL_FIRST_NAMES), len(_NL_LAST_NAMES)):
        raise ValueError(f"n_total={count} exceeds natural key pool capacity")
    firsts = list(_NL_FIRST_NAMES)
    lasts = list(_NL_LAST_NAMES)
    rng.shuffle(firsts)
    rng.shuffle(lasts)
    return [f"{split} {firsts[i]} {lasts[i]}" for i in range(count)]


def _natural_value_pool(split: str, count: int, rng: random.Random) -> list[str]:
    if count > min(len(_NL_PLACES), len(_NL_COLORS)):
        raise ValueError(f"n_total={count} exceeds natural value pool capacity")
    places = list(_NL_PLACES)
    colors = list(_NL_COLORS)
    rng.shuffle(places)
    rng.shuffle(colors)
    return [f"{split} {places[i]} {colors[i]}" for i in range(count)]


def generate_associative_recall(
    config: Mapping[str, Any],
    split: str = "eval",
) -> Stream:
    seed = _split_seed(config, split)
    rng = random.Random(seed)

    n_target = int(config["n_target_pairs"])
    n_distractor = int(config["n_distractor_pairs"])
    repeats_target = int(config["repeats_per_target"])
    repeats_distractor = int(config["repeats_per_distractor"])
    distractor_ratio = float(config.get("distractor_ratio", 0.5))
    probe_p = float(config["probe_probability"])
    warmup_segments = int(config.get("warmup_segments", 2))
    max_segments = int(config.get("max_segments", 512))

    if n_target <= 0 or n_distractor < 0:
        raise ValueError("n_target_pairs must be > 0 and n_distractor_pairs >= 0")
    if repeats_target <= 0:
        raise ValueError("repeats_per_target must be > 0")
    if not (0.0 <= probe_p <= 1.0):
        raise ValueError("probe_probability must be in [0, 1]")
    if max_segments <= warmup_segments:
        raise ValueError("max_segments must exceed warmup_segments")

    # Split-scoped natural-language pools guarantee disjoint pools across splits.
    n_total = n_target + n_distractor
    keys = _natural_key_pool(split, n_total, rng)
    values = _natural_value_pool(split, n_total, rng)
    pairs = list(zip(keys, values))
    target_pairs = pairs[:n_target]
    distractor_pairs = pairs[n_target:]

    # Build presentation event list: each pair id repeated.
    target_events = [(pid, pair) for pid, pair in enumerate(target_pairs)] * repeats_target
    target_total = len(target_events)
    distractor_total = max(
        repeats_distractor * len(distractor_pairs),
        int(round(distractor_ratio * target_total)),
    )
    distractor_events: list[tuple[int, tuple[str, str]]] = []
    if distractor_pairs and distractor_total > 0:
        for i in range(distractor_total):
            pair = distractor_pairs[i % len(distractor_pairs)]
            distractor_events.append((n_target + (i % len(distractor_pairs)), pair))
    events = target_events + distractor_events
    rng.shuffle(events)

    segments: list[Segment] = []
    for _ in range(warmup_segments):
        segments.append(Segment("The following notes contain memory items.\n", "warmup"))

    seen: set[int] = set()
    for pid, (key, value) in events:
        if len(segments) >= max_segments:
            break
        label: Label = "routine" if pid in seen else "novel"
        segments.append(Segment(f"{key} = {value} ;\n", label))
        seen.add(pid)
        if len(segments) < max_segments and rng.random() < probe_p:
            # Probes always follow a presented pair -> routine recall.
            segments.append(Segment(f"{key} = ", "routine"))

    if bool(config.get("require_routine", True)) and not any(
        s.label == "routine" for s in segments
    ):
        raise ValueError("associative_recall stream has no routine tokens; increase repeats")

    return Stream(
        kind="associative_recall",
        seed=seed,
        split=split,
        segments=tuple(segments),
        pool_keys=tuple(keys),
    )


# --------------------------------------------------------------------------- #
# Compositional rule
# --------------------------------------------------------------------------- #


def _compose_rules(rng: random.Random, alphabet_size: int, depth: int) -> list[int]:
    mapping = list(range(alphabet_size))
    for _ in range(depth):
        perm = list(range(alphabet_size))
        rng.shuffle(perm)
        shift = rng.randrange(alphabet_size)
        mapping = [
            perm[(mapping[i] + shift) % alphabet_size] for i in range(alphabet_size)
        ]
    return mapping


def _symbols(alphabet_size: int) -> list[str]:
    return [str(i) for i in range(alphabet_size)]


def generate_compositional_rule(
    config: Mapping[str, Any],
    split: str = "eval",
) -> Stream:
    seed = _split_seed(config, split)
    rng = random.Random(seed)

    alphabet_size = int(config["alphabet_size"])
    rule_depth = int(config["rule_depth"])
    n_examples = int(config["n_examples"])
    shift_after = int(config["shift_after_segments"])
    probe_p = float(config["probe_probability"])
    warmup_segments = int(config.get("warmup_segments", 2))
    max_segments = int(config.get("max_segments", 512))

    if alphabet_size < 2:
        raise ValueError("alphabet_size must be >= 2")
    if rule_depth < 1:
        raise ValueError("rule_depth must be >= 1")
    if n_examples <= 0:
        raise ValueError("n_examples must be > 0")
    if shift_after <= 0:
        raise ValueError("shift_after_segments must be > 0")
    if not (0.0 <= probe_p <= 1.0):
        raise ValueError("probe_probability must be in [0, 1]")
    if max_segments <= warmup_segments:
        raise ValueError("max_segments must exceed warmup_segments")

    syms = _symbols(alphabet_size)
    segments: list[Segment] = []
    for _ in range(warmup_segments):
        segments.append(Segment("Apply the demonstrated transformation.\n", "warmup"))

    demonstrated = False
    since_shift = 0
    mapping = _compose_rules(rng, alphabet_size, rule_depth)
    x_cursor = 0
    while len(segments) < max_segments:
        if not demonstrated:
            for j in range(n_examples):
                if len(segments) >= max_segments:
                    break
                x = (x_cursor + j) % alphabet_size
                y = mapping[x]
                segments.append(Segment(f"{syms[x]} -> {syms[y]} ;\n", "novel"))
            x_cursor += n_examples
            demonstrated = True
            continue
        if since_shift >= shift_after:
            mapping = _compose_rules(rng, alphabet_size, rule_depth)
            demonstrated = False
            since_shift = 0
            continue
        x = rng.randrange(alphabet_size)
        y = mapping[x]
        if rng.random() < probe_p:
            segments.append(Segment(f"{syms[x]} -> ", "routine"))
            if len(segments) < max_segments:
                segments.append(Segment(f"{syms[y]} ;\n", "routine"))
        else:
            segments.append(Segment(f"{syms[x]} -> {syms[y]} ;\n", "routine"))
        since_shift += 1

    if not any(s.label == "novel" for s in segments):
        raise ValueError("compositional_rule stream has no novel tokens")
    if not any(s.label == "routine" for s in segments):
        raise ValueError("compositional_rule stream has no routine tokens")

    pool_keys = tuple(f"{split}_{s}" for s in syms)
    return Stream(
        kind="compositional_rule",
        seed=seed,
        split=split,
        segments=tuple(segments),
        pool_keys=pool_keys,
    )


# --------------------------------------------------------------------------- #
# Splits
# --------------------------------------------------------------------------- #


def generate_all_splits(
    kind: str,
    config: Mapping[str, Any],
    splits: Iterable[str] = ("train", "validation", "eval"),
) -> dict[str, Stream]:
    """Generate streams for all configured splits and assert pool disjointness."""
    generator = {
        "associative_recall": generate_associative_recall,
        "compositional_rule": generate_compositional_rule,
    }.get(kind)
    if generator is None:
        raise ValueError(f"unknown stream kind: {kind!r}")

    streams: dict[str, Stream] = {}
    seen_pools: dict[str, str] = {}
    for split in splits:
        stream = generator(config, split=split)
        for key in stream.pool_keys:
            if key in seen_pools:
                raise ValueError(
                    f"pool key {key!r} overlaps between splits {seen_pools[key]!r} and {split!r}"
                )
            seen_pools[key] = split
        streams[split] = stream
    return streams
