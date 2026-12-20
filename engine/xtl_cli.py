#!/usr/bin/env python3
"""
xtl — Thin Local CLI Wrapper for xau-trading-lab engine scripts.

Inspired by QuantDinger's thin CLI pattern: gives both humans and AI agents
one deterministic entrypoint to run Python engine checks without mental math.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
ENGINE_DIR = BASE_DIR / "engine"

SCRIPT_MAP = {
    "discipline": ENGINE_DIR / "discipline_audit.py",
    "heat": ENGINE_DIR / "portfolio_heat.py",
    "macro": ENGINE_DIR / "daily_macro_check.py",
    "sniper": ENGINE_DIR / "sniper_session_check.py",
    "audit": ENGINE_DIR / "pretrade_audit.py",
}


def run_health() -> int:
    data_files = sorted(p.name for p in (BASE_DIR / "data").glob("*.csv")) if (BASE_DIR / "data").exists() else []
    payload = {
        "repo_root": str(BASE_DIR),
        "python": sys.version.split()[0],
        "scripts": {name: path.exists() for name, path in SCRIPT_MAP.items()},
        "journal_exists": (BASE_DIR / "logs" / "trade_journal.csv").exists(),
        "pretrade_audit_exists": (BASE_DIR / "logs" / "pretrade_audit.jsonl").exists(),
        "data_csv_count": len(data_files),
    }
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


def run_script(name: str, extra_args: list[str]) -> int:
    script = SCRIPT_MAP[name]
    if not script.exists():
        print(json.dumps({"error": f"Missing script: {script}"}, ensure_ascii=False))
        return 1
    proc = subprocess.run([sys.executable, str(script), *extra_args], cwd=str(BASE_DIR))
    return proc.returncode


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="xtl",
        description="Local CLI wrapper for xau-trading-lab engine tools.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("health", help="Check local engine scripts, data, and logs.")
    sub.add_parser("discipline", help="Run discipline_audit.py (JSON).")
    sub.add_parser("heat", help="Run portfolio_heat.py (JSON).")
    sub.add_parser("macro", help="Run daily_macro_check.py.")
    sub.add_parser("sniper", help="Run sniper_session_check.py.")
    p_audit = sub.add_parser("audit", help="Delegate to pretrade_audit.py.")
    p_audit.add_argument("audit_args", nargs=argparse.REMAINDER)

    args = parser.parse_args(argv)
    if args.cmd == "health":
        return run_health()
    if args.cmd == "audit":
        return run_script("audit", list(args.audit_args))
    return run_script(args.cmd, [])


if __name__ == "__main__":
    raise SystemExit(main())
