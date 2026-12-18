#!/usr/bin/env python3
"""
Weekly & Monthly Discipline Audit Calculator (Engine-Only Computation per AGENTS.md)
Reads logs/trade_journal.csv and outputs objective compliance, Elder 6%,
losing streak, and violation R-impact metrics as JSON.
"""

import json
from pathlib import Path
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent
JOURNAL_PATH = BASE_DIR / "logs" / "trade_journal.csv"


def main():
    if not JOURNAL_PATH.exists():
        print(json.dumps({"error": "trade_journal.csv not found"}, ensure_ascii=False))
        return

    df = pd.read_csv(JOURNAL_PATH)
    if df.empty:
        print(
            json.dumps(
                {
                    "total_trades": 0,
                    "compliance_rate_pct": 100.0,
                    "elder_6pct_used_pct": 0.0,
                    "current_loss_streak": 0,
                    "halving_triggered": False,
                    "violation_total_r": 0.0,
                    "violations_by_code": {},
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return

    df["result_r"] = pd.to_numeric(df["result_r"], errors="coerce").fillna(0.0)
    df["risk_pct"] = pd.to_numeric(df["risk_pct"], errors="coerce").fillna(0.0)
    viol_mask = df["rule_violation_code"].notna() & (df["rule_violation_code"].astype(str).str.strip() != "")
    compliance_rate = round(float((~viol_mask).mean() * 100.0), 2)

    # Current losing streak
    streak = 0
    for r in reversed(df["result_r"].tolist()):
        if r < 0:
            streak += 1
        else:
            break

    # Elder 6% realized loss + open risk (simplified: sum of negative R * risk_pct)
    realized_loss_pct = float((df.loc[df["result_r"] < 0, "result_r"].abs() * df.loc[df["result_r"] < 0, "risk_pct"]).sum())

    viol_df = df[viol_mask]
    viol_total_r = round(float(viol_df["result_r"].sum()), 4)
    by_code = viol_df.groupby("rule_violation_code")["result_r"].sum().round(4).to_dict()

    print(
        json.dumps(
            {
                "total_trades": int(len(df)),
                "compliance_rate_pct": compliance_rate,
                "elder_6pct_used_pct": round(realized_loss_pct, 3),
                "current_loss_streak": streak,
                "halving_triggered": streak >= 6,
                "violation_total_r": viol_total_r,
                "violations_by_code": by_code,
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
