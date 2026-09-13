"""Reproducibility metadata for checkpoints and experiment artifacts."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional


PROVENANCE_SCHEMA_VERSION = 1
DEPENDENCIES = (
    "gymnasium", "minigrid", "numpy", "scipy", "torch", "matplotlib",
    "seaborn", "pandas",
)


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Return the SHA-256 digest of *path* without loading it all into RAM."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def checkpoint_identity(path: Optional[str | Path]) -> Optional[dict[str, Any]]:
    """Stable identity for a model file, or ``None`` when not configured."""
    if path is None:
        return None
    resolved = Path(path).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {resolved}")
    stat = resolved.stat()
    return {
        "path": str(resolved),
        "sha256": sha256_file(resolved),
        "size_bytes": int(stat.st_size),
    }


def _git_identity(repo_root: Path) -> dict[str, Any]:
    def run(*args: str) -> Optional[str]:
        try:
            result = subprocess.run(
                ["git", *args], cwd=repo_root, check=True,
                capture_output=True, text=True,
            )
        except (OSError, subprocess.CalledProcessError):
            return None
        return result.stdout.strip()

    commit = run("rev-parse", "HEAD")
    status = run("status", "--porcelain", "--untracked-files=no")
    return {
        "commit": commit,
        "tracked_worktree_dirty": None if status is None else bool(status),
    }


def _versions() -> dict[str, Optional[str]]:
    versions: dict[str, Optional[str]] = {}
    for name in DEPENDENCIES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def build_run_provenance(
    *,
    repo_root: str | Path,
    config: Mapping[str, Any],
    checkpoints: Mapping[str, Optional[str | Path]],
    device: str,
    argv: Optional[list[str]] = None,
) -> dict[str, Any]:
    """Build a JSON-safe, self-contained identity for an experiment run."""
    # Round-trip through JSON to fail early if the allegedly complete config
    # contains an object whose meaning cannot be reconstructed later.
    frozen_config = json.loads(json.dumps(dict(config), sort_keys=True))
    return {
        "schema_version": PROVENANCE_SCHEMA_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "command": list(sys.argv if argv is None else argv),
        "config": frozen_config,
        "git": _git_identity(Path(repo_root).resolve()),
        "runtime": {
            "python": sys.version,
            "executable": sys.executable,
            "platform": platform.platform(),
            "device": device,
            "dependencies": _versions(),
        },
        "checkpoints": {
            name: checkpoint_identity(path) for name, path in checkpoints.items()
        },
    }
