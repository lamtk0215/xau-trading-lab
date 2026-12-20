#!/usr/bin/env python3
"""
Pre-Trade Decision Filter & Append-Only Audit Log.

Design inspired by QuantDinger's pre-trade filter safety model:
- Deterministic risk gates remain authoritative over AI/Scout verdicts.
- Exits, SL, TP, and emergency reductions always bypass the AI filter so
  nothing can block position reduction.
- All records are stored locally in logs/pretrade_audit.jsonl (paper_only=True
  by default).
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


BASE_DIR = Path(__file__).resolve().parent.parent
AUDIT_LOG_PATH = BASE_DIR / "logs" / "pretrade_audit.jsonl"

BYPASS_ACTIONS = {"EXIT", "SL", "TP", "EMERGENCY_REDUCE"}
VALID_ACTIONS = {"ENTRY", *BYPASS_ACTIONS}
VALID_PLAYBOOKS = {"V2.4", "V1.1"}
VALID_VERDICTS = {"ALLOW", "BLOCK", "REDUCE"}


def evaluate_deterministic_gates(
    *,
    action: str,
    playbook: str,
    risk_pct: float,
    sniper_solo: bool = False,
    in_blackout: bool = False,
    elder_used_pct: float | None = None,
    ai_verdict: str = "ALLOW",
) -> tuple[str, list[str]]:
    """Return (final_verdict, triggered_gates). Deterministic gates win."""
    if action in BYPASS_ACTIONS:
        return "BYPASS_EXIT", [f"BYPASS_AI_FILTER:{action}"]

    gates: list[str] = []
    if playbook == "V1.1" and sniper_solo:
        gates.append("BLOCK:V1.1_SOLO_SNIPER_PROHIBITED")
    if in_blackout:
        gates.append("BLOCK:NEWS_BLACKOUT_WINDOW_30M")
    if risk_pct > 1.5:
        gates.append(f"BLOCK:THEME_RISK_CAP_EXCEEDED({risk_pct:.3f}%>1.5%)")
    if elder_used_pct is not None and (elder_used_pct + risk_pct) > 6.0:
        gates.append(
            f"BLOCK:ELDER_6PCT_CAP_EXCEEDED({elder_used_pct:.3f}%+{risk_pct:.3f}%>6.0%)"
        )

    if gates:
        return "BLOCK", gates

    if ai_verdict in {"BLOCK", "REDUCE", "ALLOW"}:
        return ai_verdict, []
    return "BLOCK", [f"BLOCK:INVALID_AI_VERDICT({ai_verdict})"]


def record_decision(
    *,
    symbol: str,
    action: str,
    playbook: str,
    risk_pct: float,
    theme: str = "",
    ai_verdict: str = "ALLOW",
    reason: str = "",
    sniper_solo: bool = False,
    in_blackout: bool = False,
    elder_used_pct: float | None = None,
    paper_only: bool = True,
    log_path: Path = AUDIT_LOG_PATH,
) -> dict[str, Any]:
    action_u = action.upper()
    playbook_u = playbook.upper()
    ai_u = ai_verdict.upper()

    final_verdict, gates = evaluate_deterministic_gates(
        action=action_u,
        playbook=playbook_u,
        risk_pct=risk_pct,
        sniper_solo=sniper_solo,
        in_blackout=in_blackout,
        elder_used_pct=elder_used_pct,
        ai_verdict=ai_u,
    )

    entry = {
        "ts_utc": datetime.now(timezone.utc).isoformat(),
        "symbol": symbol.upper(),
        "action": action_u,
        "playbook": playbook_u,
        "theme": theme or symbol.upper(),
        "risk_pct": round(float(risk_pct), 4),
        "paper_only": bool(paper_only),
        "ai_verdict": ai_u,
        "deterministic_gates": gates,
        "final_verdict": final_verdict,
        "reason": reason,
    }

    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return entry


def load_entries(log_path: Path = AUDIT_LOG_PATH) -> list[dict[str, Any]]:
    if not log_path.exists():
        return []
    entries: list[dict[str, Any]] = []
    for line in log_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            entries.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return entries


def summarize(entries: list[dict[str, Any]]) -> dict[str, Any]:
    verdicts = Counter(e.get("final_verdict", "UNKNOWN") for e in entries)
    playbooks = Counter(e.get("playbook", "UNKNOWN") for e in entries)
    gates = Counter(g for e in entries for g in e.get("deterministic_gates", []))
    return {
        "total_records": len(entries),
        "by_final_verdict": dict(verdicts),
        "by_playbook": dict(playbooks),
        "deterministic_gate_hits": dict(gates),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Structured pre-trade decision filter & append-only audit log."
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_rec = sub.add_parser("record", help="Evaluate & append a pre-trade decision.")
    p_rec.add_argument("--symbol", required=True, help="e.g. XAUUSD or GC=F")
    p_rec.add_argument(
        "--action",
        default="ENTRY",
        choices=sorted(VALID_ACTIONS),
        help="EXIT/SL/TP/EMERGENCY_REDUCE bypass the AI filter.",
    )
    p_rec.add_argument("--playbook", default="V2.4", choices=sorted(VALID_PLAYBOOKS))
    p_rec.add_argument("--risk-pct", type=float, default=0.5)
    p_rec.add_argument("--theme", default="")
    p_rec.add_argument("--ai-verdict", default="ALLOW", choices=sorted(VALID_VERDICTS))
    p_rec.add_argument("--reason", default="")
    p_rec.add_argument("--sniper-solo", action="store_true")
    p_rec.add_argument("--in-blackout", action="store_true")
    p_rec.add_argument("--elder-used-pct", type=float, default=None)
    p_rec.add_argument("--live", action="store_true", help="Mark paper_only=False")

    p_list = sub.add_parser("list", help="List recent audit log entries as JSON.")
    p_list.add_argument("--limit", type=int, default=20)

    sub.add_parser("summary", help="Print JSON summary of audit log.")

    args = parser.parse_args(argv)
    if args.cmd == "record":
        entry = record_decision(
            symbol=args.symbol,
            action=args.action,
            playbook=args.playbook,
            risk_pct=args.risk_pct,
            theme=args.theme,
            ai_verdict=args.ai_verdict,
            reason=args.reason,
            sniper_solo=args.sniper_solo,
            in_blackout=args.in_blackout,
            elder_used_pct=args.elder_used_pct,
            paper_only=not args.live,
        )
        print(json.dumps(entry, indent=2, ensure_ascii=False))
    elif args.cmd == "list":
        entries = load_entries()[-max(0, args.limit) :]
        print(json.dumps(entries, indent=2, ensure_ascii=False))
    elif args.cmd == "summary":
        print(json.dumps(summarize(load_entries()), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
