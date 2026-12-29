"""Resolve Hugging Face cache snapshots without guessing the latest glob.

HF hub cache layout::

    <hub>/models--<org>--<name>/refs/main            -> revision hash
    <hub>/models--<org>--<name>/snapshots/<revision>/<files>

The repo-id-to-folder conversion preserves hyphens and underscores
(``declare-lab/delta-mem_qwen3_4b-instruct`` ->
``models--declare-lab--delta-mem_qwen3_4b-instruct``).  Snapshot loading must
follow ``refs/main`` when present and verify required files, because a
snapshot directory can exist while files are missing or incomplete.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Sequence
from pathlib import Path


class HFCacheError(FileNotFoundError):
    """Raised when a requested HF cache snapshot/file cannot be resolved."""


def default_hub_cache_dirs() -> list[Path]:
    """Candidate HF hub cache roots in priority order (deduplicated)."""
    candidates: list[Path] = []
    for env_name in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        value = os.environ.get(env_name)
        if value:
            candidates.append(Path(value))
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        candidates.append(Path(hf_home) / "hub")
    candidates.append(Path.home() / ".cache" / "huggingface" / "hub")

    seen: set[Path] = set()
    unique: list[Path] = []
    for path in candidates:
        key = path.expanduser()
        if key in seen:
            continue
        seen.add(key)
        unique.append(key)
    return unique


def _normalize_repo_type(repo_type: str) -> str:
    if repo_type not in {"model", "dataset"}:
        raise ValueError(f"repo_type must be 'model' or 'dataset', got {repo_type!r}")
    return repo_type


def repo_cache_dir_name(repo_id: str, repo_type: str = "model") -> str:
    """Return the HF cache folder name for ``repo_id``."""
    _normalize_repo_type(repo_type)
    if not repo_id.strip():
        raise ValueError(f"repo_id must be a non-empty string, got {repo_id!r}")
    repo_id = repo_id.strip()
    if "/" not in repo_id or repo_id.startswith("/") or repo_id.endswith("/"):
        raise ValueError(f"repo_id must look like '<org>/<name>', got {repo_id!r}")
    prefix = "datasets--" if repo_type == "dataset" else "models--"
    return prefix + repo_id.replace("/", "--")


def _file_ok(path: Path) -> bool:
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def _missing_required(snapshot_dir: Path, required_files: Sequence[str]) -> list[str]:
    missing: list[str] = []
    for rel in required_files:
        if not _file_ok(snapshot_dir / rel):
            missing.append(rel)
    return missing


def _candidate_roots(cache_dir: str | Path | None, cache_dirs: Iterable[str | Path] | None) -> list[Path]:
    if cache_dirs is not None:
        roots = [Path(p) for p in cache_dirs]
    elif cache_dir is not None:
        roots = [Path(cache_dir)]
    else:
        roots = default_hub_cache_dirs()
    # Preserve order, drop duplicates.
    seen: set[Path] = set()
    unique: list[Path] = []
    for root in roots:
        root = root.expanduser()
        if root in seen:
            continue
        seen.add(root)
        unique.append(root)
    if not unique:
        raise ValueError("no HF cache roots configured")
    return unique


def resolve_hf_snapshot(
    repo_id: str,
    *,
    repo_type: str = "model",
    required_files: Sequence[str] = (),
    cache_dir: str | Path | None = None,
    cache_dirs: Iterable[str | Path] | None = None,
) -> Path:
    """Resolve a local HF cache snapshot directory and verify required files.

    Resolution order:
    1. If ``repo_id`` is already a local directory containing all required
       files, return it directly.
    2. For each cache root: follow ``refs/main`` if its snapshot is valid.
    3. Otherwise scan ``snapshots/*`` directories and return the newest valid
       snapshot (by mtime, then revision name).
    """
    required = tuple(str(rel) for rel in required_files)
    local_path = Path(repo_id).expanduser()
    if local_path.is_dir() and not _missing_required(local_path, required):
        return local_path

    folder = repo_cache_dir_name(repo_id, repo_type)
    roots = _candidate_roots(cache_dir, cache_dirs)
    errors: list[str] = []

    for root in roots:
        repo_dir = root / folder
        snapshot_root = repo_dir / "snapshots"
        if not snapshot_root.is_dir():
            errors.append(f"{root}: missing {folder}/snapshots")
            continue

        refs_main = repo_dir / "refs" / "main"
        if refs_main.is_file():
            try:
                revision = refs_main.read_text(encoding="utf-8").strip()
            except OSError as exc:
                errors.append(f"{refs_main}: unreadable ({exc})")
                revision = ""
            if revision:
                candidate = snapshot_root / revision
                if candidate.is_dir():
                    missing = _missing_required(candidate, required)
                    if not missing:
                        return candidate
                    errors.append(f"{candidate}: missing required files {missing}")
                else:
                    errors.append(f"{refs_main}: revision {revision!r} has no snapshot dir")

        candidates: list[tuple[int, str, Path]] = []
        for candidate in snapshot_root.iterdir():
            if not candidate.is_dir():
                continue
            missing = _missing_required(candidate, required)
            if missing:
                errors.append(f"{candidate}: missing required files {missing}")
                continue
            try:
                mtime = candidate.stat().st_mtime_ns
            except OSError:
                mtime = 0
            candidates.append((mtime, candidate.name, candidate))
        if candidates:
            candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
            return candidates[0][2]

    detail = "; ".join(errors) if errors else "no matching cache directory"
    raise HFCacheError(
        f"could not resolve {repo_type} snapshot {repo_id!r} "
        f"(folder {folder!r}, required files {list(required)}) in {[str(r) for r in roots]}: {detail}"
    )


def resolve_hf_file(
    repo_id: str,
    filename: str,
    *,
    repo_type: str = "model",
    cache_dir: str | Path | None = None,
    cache_dirs: Iterable[str | Path] | None = None,
) -> Path:
    """Resolve one file inside a cached HF snapshot."""
    if not filename.strip():
        raise ValueError(f"filename must be a non-empty string, got {filename!r}")
    snapshot = resolve_hf_snapshot(
        repo_id,
        repo_type=repo_type,
        required_files=(filename,),
        cache_dir=cache_dir,
        cache_dirs=cache_dirs,
    )
    return snapshot / filename


def ensure_hf_snapshot(
    repo_id: str,
    *,
    repo_type: str = "model",
    required_files: Sequence[str] = (),
    allow_patterns: Sequence[str] | None = None,
    cache_dir: str | Path | None = None,
    cache_dirs: Iterable[str | Path] | None = None,
    allow_download: bool = True,
) -> Path:
    """Resolve a snapshot locally; optionally download it if absent.

    ``required_files`` are validated after any download.  ``allow_patterns``
    is only forwarded to ``snapshot_download`` when explicitly provided.
    """
    try:
        return resolve_hf_snapshot(
            repo_id,
            repo_type=repo_type,
            required_files=required_files,
            cache_dir=cache_dir,
            cache_dirs=cache_dirs,
        )
    except HFCacheError as original:
        if not allow_download:
            raise
        try:
            from huggingface_hub import snapshot_download
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise original from exc
        roots = _candidate_roots(cache_dir, cache_dirs)
        try:
            snapshot_download(
                repo_id=repo_id,
                repo_type=repo_type,
                cache_dir=str(roots[0]),
                allow_patterns=list(allow_patterns) if allow_patterns is not None else None,
            )
        except Exception as exc:
            raise HFCacheError(f"{original} (download failed: {exc})") from exc
        return resolve_hf_snapshot(
            repo_id,
            repo_type=repo_type,
            required_files=required_files,
            cache_dir=cache_dir,
            cache_dirs=cache_dirs,
        )
