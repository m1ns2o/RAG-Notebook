#!/usr/bin/env python3
"""
RAG-Notebook Daily Google Drive Backup via rclone (Linux & Windows compatible).

Why this script exists:
  Live SQLite WAL databases (study.db / study.db-wal / study.db-shm) must NEVER
  be synced directly while the server is running. This script first creates an
  atomic hot snapshot using Python's sqlite3.Connection.backup(), verifies DB
  integrity (PRAGMA integrity_check), and then incrementally syncs the snapshot
  plus data/pdfs, data/crops, and data/merged to Google Drive via `rclone`.

Usage:
  python3 deploy/backup_to_gdrive.py
  python3 deploy/backup_to_gdrive.py --remote gdrive:RAG-Notebook-Backup --retention-days 14
  python3 deploy/backup_to_gdrive.py --local-only   # Snapshot & integrity check only (no rclone upload)
"""
from __future__ import annotations

import argparse
from contextlib import closing
import datetime as dt
import os
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def load_dotenv_minimal(env_path: Path) -> dict[str, str]:
    vals: dict[str, str] = {}
    if not env_path.exists():
        return vals
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        vals[k.strip()] = v.strip().strip('"').strip("'")
    return vals


def snapshot_sqlite(src_db: Path, dst_db: Path) -> None:
    """Create an atomic, WAL-safe hot snapshot and run PRAGMA integrity_check."""
    dst_db.parent.mkdir(parents=True, exist_ok=True)
    tmp_db = dst_db.with_suffix(".db.tmp")
    if tmp_db.exists():
        tmp_db.unlink()

    with closing(sqlite3.connect(str(src_db), timeout=30.0)) as src_conn:
        with closing(sqlite3.connect(str(tmp_db))) as dst_conn:
            src_conn.backup(dst_conn)
            dst_conn.commit()

    # Verify snapshot integrity before replacing target
    with closing(sqlite3.connect(str(tmp_db))) as check_conn:
        row = check_conn.execute("PRAGMA integrity_check;").fetchone()
        if not row or str(row[0]).lower() != "ok":
            tmp_db.unlink(missing_ok=True)
            raise RuntimeError(f"SQLite 백업 무결성 검증 실패: {row}")

    os.replace(tmp_db, dst_db)


def prune_old_local_snapshots(daily_dir: Path, retention_days: int) -> int:
    if not daily_dir.exists() or retention_days <= 0:
        return 0
    cutoff = dt.datetime.now() - dt.timedelta(days=retention_days)
    removed = 0
    for f in daily_dir.glob("study_*.db"):
        mtime = dt.datetime.fromtimestamp(f.stat().st_mtime)
        if mtime < cutoff:
            f.unlink(missing_ok=True)
            removed += 1
    return removed


def run_rclone(args: list[str], dry_run: bool = False) -> None:
    cmd = ["rclone", *args]
    if dry_run:
        cmd.append("--dry-run")
    print(f"[backup] $ {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"rclone 실패 (exit={res.returncode}): {' '.join(cmd)}")


def main() -> None:
    env = load_dotenv_minimal(REPO_ROOT / ".env")
    default_data_dir = env.get("DATA_DIR", "./data")
    default_remote = env.get("GDRIVE_RCLONE_REMOTE", "gdrive:RAG-Notebook-Backup")
    default_retention = int(env.get("BACKUP_RETENTION_DAYS", "14"))

    parser = argparse.ArgumentParser(description="RAG-Notebook Google Drive 매일 자동 백업 (rclone)")
    parser.add_argument("--data-dir", default=default_data_dir, help="DATA_DIR 경로 (기본: ./data)")
    parser.add_argument(
        "--remote",
        default=default_remote,
        help="rclone 원격 경로 (기본: gdrive:RAG-Notebook-Backup)",
    )
    parser.add_argument(
        "--staging-dir",
        default=str(REPO_ROOT / "backups" / "staging"),
        help="로컬 임시 스냅샷 폴더",
    )
    parser.add_argument(
        "--retention-days",
        type=int,
        default=default_retention,
        help="일자별 DB 스냅샷 보관 일수 (기본: 14일)",
    )
    parser.add_argument("--local-only", action="store_true", help="rclone 업로드 없이 로컬 스냅샷만 생성/검증")
    parser.add_argument("--dry-run", action="store_true", help="rclone --dry-run 모드로 시뮬레이션")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    if not data_dir.is_absolute():
        data_dir = (REPO_ROOT / data_dir).resolve()

    src_db = data_dir / "study.db"
    if not src_db.exists():
        raise SystemExit(f"[backup] DB 파일을 찾을 수 없습니다: {src_db}")

    staging = Path(args.staging_dir).resolve()
    today = dt.date.today().isoformat()
    latest_db = staging / "latest" / "study.db"
    daily_db = staging / "daily" / f"study_{today}.db"

    print(f"[backup] SQLite 핫 스냅샷 생성 중: {src_db} -> {latest_db}", flush=True)
    snapshot_sqlite(src_db, latest_db)
    daily_db.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(latest_db, daily_db)
    pruned = prune_old_local_snapshots(staging / "daily", args.retention_days)
    size_kb = round(latest_db.stat().st_size / 1024, 1)
    print(
        f"[backup] 스냅샷 무결성 OK ({size_kb} KB) · daily/{daily_db.name} 저장 · 오래된 로컬 스냅샷 {pruned}건 정리",
        flush=True,
    )

    if args.local_only:
        print("[backup] --local-only 모드 완료.", flush=True)
        return

    if shutil.which("rclone") is None:
        raise SystemExit(
            "[backup] rclone이 설치되어 있지 않습니다. Linux: `sudo apt install rclone` 후 `rclone config`로 gdrive를 연결하세요."
        )

    remote = args.remote.rstrip("/")

    # 1. Upload latest DB + dated daily snapshot
    run_rclone(["copyto", str(latest_db), f"{remote}/latest/study.db"], dry_run=args.dry_run)
    run_rclone(["copyto", str(daily_db), f"{remote}/daily/{daily_db.name}"], dry_run=args.dry_run)

    # 2. Prune remote daily DB snapshots older than retention_days
    if args.retention_days > 0:
        run_rclone(
            ["delete", f"{remote}/daily", "--min-age", f"{args.retention_days}d"],
            dry_run=args.dry_run,
        )

    # 3. Incrementally sync binary assets (only new/changed files uploaded)
    for sub in ("pdfs", "crops", "merged"):
        local_sub = data_dir / sub
        if local_sub.exists():
            run_rclone(
                ["sync", str(local_sub), f"{remote}/{sub}", "--transfers", "4", "--fast-list"],
                dry_run=args.dry_run,
            )

    print(f"[backup] Google Drive 백업 완료 -> {remote} ({today})", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[backup] ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
