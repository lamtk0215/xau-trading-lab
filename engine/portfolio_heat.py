#!/usr/bin/env python3
"""
Portfolio Heat & 60-Day Rolling Correlation Engine (Module 2)
- Computes 60-day & 20-day rolling correlation matrix from data/ daily returns.
- Clusters pairs with |r| >= 0.70 into a single risk theme (<= 1.0%-1.5% cap).
- Integrates with Elder 6% monthly risk gate.
"""

import json
from pathlib import Path
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"


def compute_portfolio_heat() -> dict:
    # Load any *_1D.csv in data/
    series_map = {}
    for csv_file in sorted(DATA_DIR.glob("*_1D.csv")):
        sym = csv_file.stem.replace("_1D", "")
        df = pd.read_csv(csv_file, index_col=0, parse_dates=True)
        if not df.empty and "Close" in df.columns:
            series_map[sym] = df["Close"].pct_change().dropna()

    if len(series_map) < 2:
        # Return single-asset or empty state gracefully
        return {
            "assets": list(series_map.keys()),
            "corr_60d": {},
            "corr_20d": {},
            "high_corr_clusters": [],
            "note": "Need >= 2 *_1D.csv files in data/ for cross-asset correlation.",
        }

    ret_df = pd.DataFrame(series_map).dropna()
    corr_60 = ret_df.tail(60).corr().round(3)
    corr_20 = ret_df.tail(20).corr().round(3)

    clusters = []
    cols = list(corr_60.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            r_val = float(corr_60.iloc[i, j])
            if abs(r_val) >= 0.70:
                clusters.append(
                    {
                        "pair": f"{cols[i]} <-> {cols[j]}",
                        "corr_60d": r_val,
                        "rule": "同一風險主題（Cluster），合併共用 <= 1.0%–1.5% 總風險上限，禁止各開滿倉",
                    }
                )

    return {
        "assets": cols,
        "corr_60d": corr_60.to_dict(),
        "corr_20d": corr_20.to_dict(),
        "high_corr_clusters": clusters,
    }


if __name__ == "__main__":
    print(json.dumps(compute_portfolio_heat(), indent=2, ensure_ascii=False))
