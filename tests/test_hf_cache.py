import os
import tempfile
import time
import unittest
from pathlib import Path

from plastic_core.backbone.hf_cache import (
    HFCacheError,
    repo_cache_dir_name,
    resolve_hf_file,
    resolve_hf_snapshot,
)


def _write(path: Path, text: str = "x") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


class TestHFCache(unittest.TestCase):
    def test_repo_folder_name_preserves_hyphens_and_underscores(self):
        self.assertEqual(
            repo_cache_dir_name("declare-lab/delta-mem_qwen3_4b-instruct"),
            "models--declare-lab--delta-mem_qwen3_4b-instruct",
        )
        self.assertEqual(
            repo_cache_dir_name("ai-hyz/MemoryAgentBench", repo_type="dataset"),
            "datasets--ai-hyz--MemoryAgentBench",
        )
        with self.assertRaises(ValueError):
            repo_cache_dir_name("not-a-repo")
        with self.assertRaises(ValueError):
            repo_cache_dir_name("a/b", repo_type="bogus")

    def test_prefers_refs_main_and_validates_required_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = root / "models--org--name"
            _write(repo / "refs" / "main", "rev-main\n")
            _write(repo / "snapshots" / "rev-old" / "config.json")
            _write(repo / "snapshots" / "rev-main" / "config.json")
            _write(repo / "snapshots" / "rev-main" / "weights.bin", "1234")
            snap = resolve_hf_snapshot(
                "org/name",
                required_files=("config.json", "weights.bin"),
                cache_dir=root,
            )
            self.assertEqual(snap.name, "rev-main")

    def test_skips_incomplete_snapshot_even_if_newer(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = root / "models--org--name"
            old = repo / "snapshots" / "rev-old"
            new = repo / "snapshots" / "rev-new"
            _write(old / "config.json")
            _write(old / "weights.bin", "1234")
            _write(new / "config.json")
            now = time.time()
            os.utime(old, (now - 10, now - 10))
            os.utime(new, (now, now))
            snap = resolve_hf_snapshot(
                "org/name",
                required_files=("config.json", "weights.bin"),
                cache_dir=root,
            )
            self.assertEqual(snap.name, "rev-old")

    def test_falls_back_to_newest_valid_snapshot_without_refs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = root / "models--org--name"
            older = repo / "snapshots" / "aaa"
            newer = repo / "snapshots" / "zzz"
            _write(older / "config.json")
            _write(newer / "config.json")
            now = time.time()
            os.utime(older, (now - 10, now - 10))
            os.utime(newer, (now, now))
            snap = resolve_hf_snapshot(
                "org/name", required_files=("config.json",), cache_dir=root
            )
            self.assertEqual(snap.name, "zzz")

    def test_missing_reports_folder_and_required_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = root / "models--org--name"
            _write(repo / "snapshots" / "rev1" / "config.json")
            with self.assertRaises(HFCacheError) as ctx:
                resolve_hf_snapshot(
                    "org/name",
                    required_files=("config.json", "adapter.pt"),
                    cache_dir=root,
                )
            msg = str(ctx.exception)
            self.assertIn("models--org--name", msg)
            self.assertIn("adapter.pt", msg)

    def test_dataset_file_resolution(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = root / "datasets--ai-hyz--MemoryAgentBench"
            parquet = repo / "snapshots" / "rev1" / "data" / "Conflict_Resolution-00000-of-00001.parquet"
            _write(parquet, "parquet")
            resolved = resolve_hf_file(
                "ai-hyz/MemoryAgentBench",
                "data/Conflict_Resolution-00000-of-00001.parquet",
                repo_type="dataset",
                cache_dir=root,
            )
            self.assertEqual(resolved, parquet)

    def test_local_directory_repo_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            snap = Path(tmp) / "local-snapshot"
            _write(snap / "config.json")
            resolved = resolve_hf_snapshot(
                str(snap), required_files=("config.json",), cache_dir=Path(tmp) / "empty"
            )
            self.assertEqual(resolved, snap)


if __name__ == "__main__":
    unittest.main()
