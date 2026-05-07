"""Prune stale local-vision worker temp directories.

Default mode is a dry run. Pass --delete after reviewing the candidate list.
Active worker directories are protected by .active/.lock sentinel files.
"""

from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TARGET = ROOT / "tmp" / "local-vision-worker"


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def prune_local_vision_temp(target: Path, *, older_than_hours: float, delete: bool) -> dict[str, object]:
    target = target.resolve()
    root = DEFAULT_TARGET.resolve()
    if not target.exists():
        return {"target": str(target), "deleted": [], "skipped": [], "bytes": 0}
    if not target.is_dir():
        raise ValueError(f"Target is not a directory: {target}")
    if not _is_relative_to(target, root) and target != root:
        raise ValueError(f"Refusing to prune outside {root}: {target}")

    cutoff = time.time() - max(1.0, older_than_hours * 3600.0)
    deleted: list[str] = []
    skipped: list[dict[str, str]] = []
    reclaimed_bytes = 0

    for child in sorted(target.iterdir(), key=lambda path: path.stat().st_mtime):
        if not child.is_dir():
            continue
        resolved = child.resolve()
        if not _is_relative_to(resolved, target):
            skipped.append({"path": str(child), "reason": "outside_target"})
            continue
        if (child / ".active").exists() or (child / ".lock").exists():
            skipped.append({"path": str(child), "reason": "active_marker"})
            continue
        if child.stat().st_mtime > cutoff:
            skipped.append({"path": str(child), "reason": "too_recent"})
            continue

        size = sum(file.stat().st_size for file in child.rglob("*") if file.is_file())
        reclaimed_bytes += size
        deleted.append(str(child))
        if delete:
            shutil.rmtree(child)

    return {
        "target": str(target),
        "deleted": deleted,
        "skipped": skipped,
        "bytes": reclaimed_bytes,
        "dry_run": not delete,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Prune stale local-vision temp folders.")
    parser.add_argument("--target", type=Path, default=DEFAULT_TARGET)
    parser.add_argument("--older-than-hours", type=float, default=48.0)
    parser.add_argument("--delete", action="store_true", help="Actually delete candidates.")
    args = parser.parse_args()

    result = prune_local_vision_temp(
        args.target,
        older_than_hours=args.older_than_hours,
        delete=bool(args.delete),
    )
    action = "deleted" if args.delete else "would_delete"
    print(f"target={result['target']}")
    print(f"{action}={len(result['deleted'])} bytes={result['bytes']}")
    for path in result["deleted"]:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
