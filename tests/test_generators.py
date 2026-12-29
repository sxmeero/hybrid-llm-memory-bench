import json
import tempfile
import unittest
from pathlib import Path

from plastic_core.benchmarks.generators import (
    Segment,
    expand_segment_labels,
    generate_all_splits,
    generate_associative_recall,
    generate_compositional_rule,
)

AR_CONFIG = json.loads((Path(__file__).parents[1] / "configs" / "benchmarks_default.json").read_text())[
    "associative_recall"
]
CR_CONFIG = json.loads((Path(__file__).parents[1] / "configs" / "benchmarks_default.json").read_text())[
    "compositional_rule"
]


class TestAssociativeRecall(unittest.TestCase):
    def test_deterministic(self):
        a = generate_associative_recall(AR_CONFIG, "eval")
        b = generate_associative_recall(AR_CONFIG, "eval")
        self.assertEqual(a.segments, b.segments)
        self.assertEqual(a.seed, AR_CONFIG["split_seeds"]["eval"])

    def test_labels_and_warmup(self):
        s = generate_associative_recall(AR_CONFIG, "eval")
        labels = [seg.label for seg in s.segments]
        self.assertEqual(labels[: AR_CONFIG["warmup_segments"]], ["warmup"] * AR_CONFIG["warmup_segments"])
        self.assertIn("novel", labels)
        self.assertIn("routine", labels)
        # First presentation of every key must be novel; repeats routine.
        seen = set()
        for seg in s.segments:
            if seg.label == "warmup":
                continue
            key = seg.text.split(" = ")[0]
            if key not in seen:
                self.assertEqual(seg.label, "novel", msg=seg)
                seen.add(key)
            else:
                self.assertEqual(seg.label, "routine", msg=seg)

    def test_max_segments(self):
        cfg = dict(AR_CONFIG, max_segments=20)
        s = generate_associative_recall(cfg, "eval")
        self.assertLessEqual(len(s.segments), 20)

    def test_split_pools_disjoint(self):
        streams = generate_all_splits("associative_recall", AR_CONFIG)
        pools = [set(s.pool_keys) for s in streams.values()]
        for i in range(len(pools)):
            for j in range(i + 1, len(pools)):
                self.assertFalse(pools[i] & pools[j])
        self.assertEqual(len(pools), 3)

    def test_dump_jsonl_roundtrip(self):
        s = generate_associative_recall(AR_CONFIG, "eval")
        with tempfile.TemporaryDirectory() as d:
            p = s.dump_jsonl(Path(d) / "stream.jsonl")
            rows = [json.loads(line) for line in p.read_text().splitlines()]
        self.assertEqual(len(rows), len(s.segments))
        self.assertEqual(rows[0]["label"], "warmup")
        self.assertEqual(rows[0]["kind"], "associative_recall")


class TestCompositionalRule(unittest.TestCase):
    def test_deterministic_and_labels(self):
        a = generate_compositional_rule(CR_CONFIG, "eval")
        b = generate_compositional_rule(CR_CONFIG, "eval")
        self.assertEqual(a.segments, b.segments)
        labels = [seg.label for seg in a.segments]
        self.assertIn("novel", labels)
        self.assertIn("routine", labels)

    def test_rule_shift_reintroduces_novel(self):
        cfg = dict(CR_CONFIG, max_segments=400, shift_after_segments=40)
        s = generate_compositional_rule(cfg, "eval")
        self.assertGreaterEqual(len(s.segments), 200)
        # Find novel runs; at least two distinct novel blocks (initial + shift).
        runs = 0
        prev = None
        for seg in s.segments:
            if seg.label == "novel" and prev != "novel":
                runs += 1
            prev = seg.label
        self.assertGreaterEqual(runs, 2)

    def test_split_pools_disjoint(self):
        streams = generate_all_splits("compositional_rule", CR_CONFIG)
        pools = [set(s.pool_keys) for s in streams.values()]
        for i in range(len(pools)):
            for j in range(i + 1, len(pools)):
                self.assertFalse(pools[i] & pools[j])

    def test_max_segments(self):
        cfg = dict(CR_CONFIG, max_segments=30)
        s = generate_compositional_rule(cfg, "eval")
        self.assertLessEqual(len(s.segments), 30)


class TestExpandLabels(unittest.TestCase):
    def test_whitespace_tokenizer(self):
        segs = [Segment("a b", "warmup"), Segment("c d e", "novel"), Segment("f", "routine")]
        ids, labels = expand_segment_labels(segs, lambda t: [hash(w) % 100 for w in t.split()])
        self.assertEqual(len(ids), 6)
        self.assertEqual(labels, ["warmup", "warmup", "novel", "novel", "novel", "routine"])

    def test_empty_raises(self):
        with self.assertRaises(ValueError):
            expand_segment_labels([Segment("", "routine")], lambda t: [])


if __name__ == "__main__":
    unittest.main()
