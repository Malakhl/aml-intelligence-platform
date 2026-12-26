"""Create a consistent, verified copy of the operational SQLite database.

Usage: python scripts/backup_database.py [--dest DIR] [--keep N]

The source is opened read-only and SQLite's online backup API is used, so the API may stay up.
`--keep N` deletes older copies made by this script in DIR after the new copy is verified.
"""

from __future__ import annotations

import argparse
import shutil
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "backend" / "src"))

from core.config import get_settings  # noqa: E402

CHECKED_TABLES = ("investigations", "agent_execution_traces", "audit_logs", "scored_records")


def _counts(conn: sqlite3.Connection) -> dict[str, int]:
    present = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table';")}
    return {
        table: int(conn.execute(f"SELECT COUNT(*) FROM {table};").fetchone()[0])
        for table in CHECKED_TABLES
        if table in present
    }


def backup_database(source: Path, dest_dir: Path, *, keep: int | None = None) -> Path:
    """Copy `source` into `dest_dir`, verify the copy, and return its path."""
    if not source.is_file():
        raise FileNotFoundError(f"Database not found: {source}")
    if keep is not None and keep < 1:
        raise ValueError("keep must be at least 1.")
    dest_dir.mkdir(parents=True, exist_ok=True)
    wal = source.with_name(source.name + "-wal")
    needed = source.stat().st_size + (wal.stat().st_size if wal.exists() else 0)
    if shutil.disk_usage(dest_dir).free < needed * 1.1:
        raise OSError(f"Not enough free disk space in {dest_dir}.")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    target = dest_dir / f"{source.stem}_{stamp}.db"
    partial = target.with_suffix(".partial")
    src = sqlite3.connect(f"{source.resolve().as_uri()}?mode=ro", uri=True, timeout=30.0)
    dst = sqlite3.connect(str(partial))
    try:
        src.backup(dst, pages=4096)
        verdict = dst.execute("PRAGMA quick_check;").fetchone()[0]
        copied = _counts(dst)
        if verdict != "ok" or not copied:
            raise RuntimeError(f"Backup verification failed: {verdict}")
    except BaseException:
        dst.close()
        partial.unlink(missing_ok=True)
        raise
    finally:
        dst.close()
        src.close()
    partial.replace(target)
    if keep is not None:
        for old in sorted(dest_dir.glob(f"{source.stem}_*T*Z.db"))[:-keep]:
            old.unlink()
    print(f"Backup verified: {target} {copied}")
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=PROJECT_ROOT / "data" / "db" / "backups")
    parser.add_argument("--keep", type=int, default=None)
    args = parser.parse_args()
    settings = get_settings()
    backup_database(settings.resolve_path(settings.sqlite_db_path), args.dest, keep=args.keep)


if __name__ == "__main__":
    main()
