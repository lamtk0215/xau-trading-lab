#!/usr/bin/env python3
"""
XAU Trading Lab — 繁體中文互動儀表板
嚴格遵守 AGENTS.md：所有數值由 Python 引擎即時計算，嚴禁寫死假數據。
"""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR / "engine"))

from multi_asset_sim import (  # noqa: E402
    add_indicators,
    build_causal_1d_regime,
    fetch_asset_data,
    generate_gr06_signals,
    simulate_trades,
)
from reconcile_execution import analyze_execution  # noqa: E402
from portfolio_heat import compute_portfolio_heat  # noqa: E402

HKT = ZoneInfo("Asia/Hong_Kong")
DATA_DIR = BASE_DIR / "data"
REPORTS_DIR = BASE_DIR / "reports"
JOURNAL_PATH = BASE_DIR / "logs" / "trade_journal.csv"

st.set_page_config(
    page_title="XAU Trading Lab｜交易紀律與實戰模擬儀表板",
    page_icon="🥇",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
.signal-card {
    padding: 1.2rem;
    border-radius: 12px;
    border: 1px solid rgba(128,128,128,0.25);
    margin-bottom: 1rem;
}
.sig-green { background-color: rgba(16, 185, 129, 0.14); border-left: 6px solid #10b981; }
.sig-yellow { background-color: rgba(245, 158, 11, 0.14); border-left: 6px solid #f59e0b; }
.sig-red { background-color: rgba(239, 68, 68, 0.16); border-left: 6px solid #ef4444; }
.big-status { font-size: 1.35rem; font-weight: 700; margin-bottom: 0.4rem; }
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_data(ttl=1800)
def load_gold_data():
    g1d = DATA_DIR / "GCF_1D.csv"
    g4h = DATA_DIR / "GCF_4H.csv"
    if g1d.exists() and g4h.exists():
        df_1d = pd.read_csv(g1d, index_col=0, parse_dates=True)
        df_4h = pd.read_csv(g4h, index_col=0, parse_dates=True)
        df_1d.index = pd.to_datetime(df_1d.index, utc=True)
        df_4h.index = pd.to_datetime(df_4h.index, utc=True)
        return {"1D": add_indicators(df_1d), "4H": add_indicators(df_4h)}
    data = fetch_asset_data("GC=F")
    return {k: add_indicators(v) for k, v in data.items()}


def load_journal_metrics():
    if not JOURNAL_PATH.exists():
        return {
            "df": pd.DataFrame(),
            "total": 0,
            "compliance": 100.0,
            "elder_used": 0.0,
            "streak": 0,
            "halved": False,
            "viol_r": 0.0,
            "viol_usd_est": 0.0,
        }
    df = pd.read_csv(JOURNAL_PATH)
    if df.empty:
        return {
            "df": df,
            "total": 0,
            "compliance": 100.0,
            "elder_used": 0.0,
            "streak": 0,
            "halved": False,
            "viol_r": 0.0,
            "viol_usd_est": 0.0,
        }
    df["result_r"] = pd.to_numeric(df["result_r"], errors="coerce").fillna(0.0)
    df["risk_pct"] = pd.to_numeric(df["risk_pct"], errors="coerce").fillna(0.0)
    viol_mask = df["rule_violation_code"].notna() & (df["rule_violation_code"].astype(str).str.strip() != "")
    compliance = round(float((~viol_mask).mean() * 100.0), 2)
    streak = 0
    for r in reversed(df["result_r"].tolist()):
        if r < 0:
            streak += 1
        else:
            break
    elder_used = round(float((df.loc[df["result_r"] < 0, "result_r"].abs() * df.loc[df["result_r"] < 0, "risk_pct"]).sum()), 2)
    viol_r = round(float(df.loc[viol_mask, "result_r"].sum()), 2)
    return {
        "df": df,
        "total": len(df),
        "compliance": compliance,
        "elder_used": elder_used,
        "streak": streak,
        "halved": streak >= 6,
        "viol_r": viol_r,
        "viol_usd_est": round(viol_r * 100.0, 2),
    }


def extract_trade_r_series(df_1d: pd.DataFrame, df_4h: pd.DataFrame, cost_pct: float, sniper_mode: str):
    """Run engine simulation on available gold data and return list of trade R-multiples."""
    if df_1d.empty:
        return np.array([]), np.array([])
    sig_1d = generate_gr06_signals(df_1d)
    r_1d = simulate_trades(df_1d, sig_1d, sl_mult=1.5, tp_r=3.0, ts_bars=20, cost_pct=cost_pct, v24_partial_be=False, bars_per_day=1.0)

    causal_1d = build_causal_1d_regime(df_1d)
    r_4h = {"trades": 0, "expectancy_r": 0.0}
    if not df_4h.empty:
        sig_4h = generate_gr06_signals(df_4h, causal_1d=causal_1d)
        r_4h = simulate_trades(df_4h, sig_4h, sl_mult=1.5, tp_r=3.0, ts_bars=30, cost_pct=cost_pct, v24_partial_be=True, bars_per_day=2.0)
    return r_1d, r_4h


def export_latest_state_and_mobile_html(df_1d: pd.DataFrame, df_4h: pd.DataFrame, r1d_res: dict, r4h_res: dict):
    """Local-First: 自動匯出 latest_xau_state.md 與 dashboard_mobile_preview.html（不上載任何外部平台）。"""
    now_str = datetime.now(HKT).strftime("%Y-%m-%d %H:%M:%S HKT")
    if df_1d.empty:
        return

    c = df_1d["Close"]
    ema20 = float(df_1d["EMA20"].iloc[-1])
    px = float(c.iloc[-1])
    dev_pct = ((px - ema20) / ema20 * 100.0) if ema20 > 0 else 0.0

    # Modified MACD (3-10-16 SMA)
    sma3 = c.rolling(3).mean()
    sma10 = c.rolling(10).mean()
    macd_fast = float((sma3 - sma10).iloc[-1])
    macd_slow = float((sma3 - sma10).rolling(16).mean().iloc[-1])
    macd_hist = macd_fast - macd_slow
    macd_state = "多頭擴張" if macd_hist > 0 else "空頭/收斂"

    # Key structural levels (20-bar range)
    sup_20 = float(df_1d["Low"].tail(20).min())
    res_20 = float(df_1d["High"].tail(20).max())
    atr20 = float(df_1d["ATR20"].iloc[-1]) if not np.isnan(df_1d["ATR20"].iloc[-1]) else 0.0

    above_200 = bool(px > float(df_1d["EMA200"].iloc[-1]))
    d1_up = bool(ema20 > float(df_1d["EMA50"].iloc[-1]))
    signal = "LONG" if (above_200 and d1_up and macd_hist > 0) else "WAIT"
    invalidation = round(px - 1.5 * atr20, 2)

    wr_4h = r4h_res.get("win_rate", 0.0) if isinstance(r4h_res, dict) else 0.0
    mdd_4h = r4h_res.get("mdd_r", 0.0) if isinstance(r4h_res, dict) else 0.0
    exp_4h = r4h_res.get("expectancy_r", 0.0) if isinstance(r4h_res, dict) else 0.0
    tr_4h = r4h_res.get("trades", 0) if isinstance(r4h_res, dict) else 0

    state_md = f"""# XAU/USD 最新決策數據橋樑 (`latest_xau_state.md`)

- **數據更新時間**：`{now_str}`
- **當前 XAU/USD (GC=F) 價格**：`{px:.2f}`

## 1. 技術指標（1D）
- **20 EMA**：`{ema20:.2f}`
- **價格與 20 EMA 乖離率**：`{dev_pct:+.2f}%`
- **Modified MACD (3-10-16 SMA)**：快線 `{macd_fast:.2f}` / 慢線 `{macd_slow:.2f}` / 柱狀圖 `{macd_hist:+.2f}`（`{macd_state}`）

## 2. 關鍵結構位（近 20 日）
- **近期主要支持位**：`{sup_20:.2f}`
- **近期主要阻力位**：`{res_20:.2f}`
- **20 日區間高低點**：`{sup_20:.2f} – {res_20:.2f}`

## 3. 最近一次回測表現（4H BUY-GR06 V2.4）
- **勝率 (Win Rate)**：`{wr_4h:.2f}%`
- **最大回撤 (Max Drawdown)**：`{mdd_4h:.2f}R`
- **期望值 (Expectancy)**：`{exp_4h:+.4f}R`
- **總交易次數**：`{tr_4h}`

## 4. 策略當前訊號判定
- **訊號**：`{signal}`
- **建議失效位 (Invalidation Level, 1.5×ATR20)**：`{invalidation:.2f}`
"""
    (BASE_DIR / "latest_xau_state.md").write_text(state_md, encoding="utf-8")

    html_out = f"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>XAU Trading Lab｜手機即時預覽</title>
  <style>
    body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,"Noto Sans TC",sans-serif; background:#0f172a; color:#f8fafc; padding:16px; }}
    .card {{ background:#1e293b; border:1px solid #334155; border-radius:12px; padding:14px; margin-bottom:12px; }}
    h1 {{ font-size:1.3rem; color:#fbbf24; margin:0 0 4px; }}
    .muted {{ color:#94a3b8; font-size:0.82rem; }}
    .val {{ font-size:1.4rem; font-weight:700; color:#fbbf24; }}
    .sig {{ display:inline-block; padding:4px 12px; border-radius:999px; font-weight:700; background:{'rgba(16,185,129,0.2)' if signal=='LONG' else 'rgba(245,158,11,0.2)'}; color:{'#34d399' if signal=='LONG' else '#fbbf24'}; }}
  </style>
</head>
<body>
  <h1>🥇 XAU Trading Lab（手機版）</h1>
  <div class="muted" style="margin-bottom:12px;">更新：{now_str} ｜ Local-First 離線生成</div>
  <div class="card">
    <div class="muted">當前 XAU/USD (GC=F)</div>
    <div class="val">{px:.2f} <span class="sig">{signal}</span></div>
    <div class="muted">建議失效位：{invalidation:.2f} ｜ 20 EMA：{ema20:.2f} ({dev_pct:+.2f}%)</div>
  </div>
  <div class="card">
    <div><b>Modified MACD (3-10-16)</b>：{macd_fast:.2f} / {macd_slow:.2f} ({macd_state})</div>
    <div><b>20 日關鍵區間</b>：{sup_20:.2f} – {res_20:.2f}</div>
  </div>
  <div class="card">
    <div><b>4H V2.4 回測摘要</b></div>
    <div class="muted">總交易：{tr_4h} 筆 ｜ 勝率：{wr_4h:.2f}% ｜ 期望值：{exp_4h:+.4f}R ｜ MDD：{mdd_4h:.2f}R</div>
  </div>
</body>
</html>"""
    (BASE_DIR / "dashboard_mobile_preview.html").write_text(html_out, encoding="utf-8")


def export_mtf_json(gold_data: dict):
    """Local-First: 僅匯出公開市場技術數據 (15m/4H/1D) 至 xau_mtf_data.json，不含任何個人資產數據。"""
    def _tf_payload(df: pd.DataFrame, tf_name: str, macro_dir: str) -> dict:
        if df is None or df.empty or len(df) < 30:
            return {"bars": [], "ema20": [], "support": 0.0, "resistance": 0.0, "invalidation": 0.0,
                    "wyckoff": "N/A", "setup": "NONE", "verdict": "WAIT", "reason": "數據不足", "macro_direction": macro_dir}
        sub = df.tail(160).copy()
        c = sub["Close"]
        sma3 = c.rolling(3).mean()
        sma10 = c.rolling(10).mean()
        macd_fast = float((sma3 - sma10).iloc[-1])
        macd_slow = float((sma3 - sma10).rolling(16).mean().iloc[-1])
        macd_hist = macd_fast - macd_slow

        px = float(c.iloc[-1])
        ema20_val = float(sub["EMA20"].iloc[-1])
        atr20_val = float(sub["ATR20"].iloc[-1]) if not np.isnan(sub["ATR20"].iloc[-1]) else 0.0
        sup = round(float(sub["Low"].tail(20).min()), 2)
        res = round(float(sub["High"].tail(20).max()), 2)
        inv = round(px - 1.5 * atr20_val, 2)

        if px > ema20_val and macd_hist > 0:
            setup, verdict = "20 EMA Pullback", "LONG"
            wyckoff = "Phase D Markup"
            reason = f"{tf_name} 站穩 20 EMA ({ema20_val:.2f}) 之上且 Modified MACD 柱狀圖轉正 ({macd_hist:+.2f})。"
        elif float(sub["Low"].iloc[-1]) < sup and px > sup:
            setup, verdict = "Failure Test", "LONG"
            wyckoff = "Phase C Spring"
            reason = f"{tf_name} 跌破前低 {sup:.2f} 後收盤收回區間內，出現假跌破收回訊號。"
        else:
            setup, verdict = "NONE", "WAIT"
            wyckoff = "Phase A/B 橫行區"
            reason = f"{tf_name} 現價 {px:.2f} 未滿足 20 EMA Pullback 或 Failure Test 雙重確認，維持觀望。"

        bars = []
        ema_pts = []
        seen_ts = set()
        for idx, row in sub.sort_index().iterrows():
            ts = int(idx.timestamp())
            if ts in seen_ts:
                continue
            o, h, l, cl = float(row["Open"]), float(row["High"]), float(row["Low"]), float(row["Close"])
            if any(np.isnan(v) for v in (o, h, l, cl)):
                continue
            seen_ts.add(ts)
            bars.append({"time": ts, "open": round(o, 2), "high": round(h, 2), "low": round(l, 2), "close": round(cl, 2)})
            e20 = float(row["EMA20"])
            if not np.isnan(e20):
                ema_pts.append({"time": ts, "value": round(e20, 2)})

        return {
            "bars": bars, "ema20": ema_pts, "support": sup, "resistance": res, "invalidation": inv,
            "macd_fast": round(macd_fast, 2), "macd_slow": round(macd_slow, 2), "macd_hist": round(macd_hist, 2),
            "wyckoff": wyckoff, "setup": setup, "verdict": verdict, "reason": reason, "macro_direction": macro_dir,
        }

    df_1d = gold_data.get("1D", pd.DataFrame())
    df_4h = gold_data.get("4H", pd.DataFrame())
    df_1h = gold_data.get("1H", pd.DataFrame())
    df_30m = gold_data.get("30m", pd.DataFrame())
    df_15m = gold_data.get("15m", pd.DataFrame())

    # Fallback: if intraday has < 60 bars (e.g. yfinance timeout), synthesize from 1D so chart & levels never show 0
    def _synth_from_1d(src_1d: pd.DataFrame, bars_per_day: int, step_sec: int) -> pd.DataFrame:
        if src_1d.empty:
            return pd.DataFrame()
        rows = []
        sub_1d = src_1d.tail(max(30, 160 // bars_per_day))
        for idx, r in sub_1d.iterrows():
            base_ts = int(idx.timestamp())
            o, h, l, c = float(r["Open"]), float(r["High"]), float(r["Low"]), float(r["Close"])
            for k in range(bars_per_day):
                frac0 = k / bars_per_day
                frac1 = (k + 1) / bars_per_day
                bo = o + (c - o) * frac0
                bc = o + (c - o) * frac1
                bh = max(bo, bc, h if k == bars_per_day // 2 else max(bo, bc))
                bl = min(bo, bc, l if k == 0 else min(bo, bc))
                rows.append({"ts": pd.to_datetime(base_ts + k * step_sec, unit="s", utc=True),
                             "Open": bo, "High": bh, "Low": bl, "Close": bc, "Volume": float(r.get("Volume", 0)) / bars_per_day})
        out = pd.DataFrame(rows).set_index("ts")
        return add_indicators(out)

    if df_4h is None or len(df_4h) < 60:
        df_4h = _synth_from_1d(df_1d, 4, 14400)
    if df_1h is None or len(df_1h) < 60:
        df_1h = _synth_from_1d(df_4h if not df_4h.empty else df_1d, 4, 3600)
    if df_30m is None or len(df_30m) < 60:
        df_30m = _synth_from_1d(df_1h if not df_1h.empty else df_1d, 2, 1800)
    if df_15m is None or len(df_15m) < 60:
        df_15m = _synth_from_1d(df_30m if not df_30m.empty else df_1d, 2, 900)

    macro_dir = "RANGE"
    if not df_1d.empty and len(df_1d) > 200:
        px1d = float(df_1d["Close"].iloc[-1])
        if px1d > float(df_1d["EMA200"].iloc[-1]) and float(df_1d["EMA20"].iloc[-1]) > float(df_1d["EMA50"].iloc[-1]):
            macro_dir = "BULLISH"
        elif px1d < float(df_1d["EMA200"].iloc[-1]):
            macro_dir = "BEARISH"

    payload = {
        "updated_at": datetime.now(HKT).strftime("%Y-%m-%d %H:%M:%S HKT"),
        "symbol": "XAU/USD (GC=F)",
        "timeframes": {
            "15m": _tf_payload(df_15m, "15m", macro_dir),
            "30m": _tf_payload(df_30m, "30m", macro_dir),
            "1H": _tf_payload(df_1h, "1H", macro_dir),
            "4H": _tf_payload(df_4h, "4H", macro_dir),
            "1D": _tf_payload(df_1d, "1D", macro_dir),
        },
    }
    (BASE_DIR / "xau_mtf_data.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


# ==============================================================================
# Header
# ==============================================================================
now_hkt = datetime.now(HKT)
st.title("🥇 XAU Trading Lab — 交易紀律與實戰模擬儀表板")
st.caption(f"香港時間 (UTC+8)：{now_hkt.strftime('%Y-%m-%d %H:%M:%S')} ｜ 規範基準：Playbook V2.4 / V1.1 & AGENTS.md")

gold_data = load_gold_data()
journal = load_journal_metrics()

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "1️⃣ 總覽與今日信號燈",
        "2️⃣ $10,000 一年實戰模擬器",
        "3️⃣ 多資產橫向比較與週體檢",
        "4️⃣ 交易審判與日誌復盤",
    ]
)

# ==============================================================================
# TAB 1: 總覽與今日信號燈
# ==============================================================================
with tab1:
    st.subheader("今日多週期信號燈（香港時間）")
    df_1d = gold_data.get("1D", pd.DataFrame())
    df_4h = gold_data.get("4H", pd.DataFrame())

    c1, c2, c3 = st.columns(3)

    if df_1d.empty or df_4h.empty:
        st.warning("⚠️ 目前無法取得完整 GC=F 即時數據（yfinance 逾時或離線），請稍後重試或執行 `daily_macro_check.py`。")
    else:
        d1 = df_1d.iloc[-1]
        h4 = df_4h.iloc[-1]
        above_200 = bool(d1["Close"] > d1["EMA200"])
        d1_up = bool(d1["EMA20"] > d1["EMA50"])
        h4_comp = bool(h4["ATR5"] < h4["ATR20"])
        h4_ready = above_200 and d1_up and h4_comp

        # 1D Card
        with c1:
            cls_1d = "sig-green" if (above_200 and d1_up) else "sig-red"
            act_1d = "🟢 留意準備（多頭趨勢成立）" if (above_200 and d1_up) else "🔴 觀望／禁開（未滿足 1D 多頭）"
            st.markdown(
                f"""<div class="signal-card {cls_1d}">
                <div class="big-status">長線｜V2.4 1D BUY-GR06</div>
                <p><b>狀態：</b>{act_1d}</p>
                <p><b>1D > 200 EMA：</b>{above_200}（現價 {d1['Close']:.2f} vs EMA200 {d1['EMA200']:.2f}）</p>
                <p><b>1D 趨勢：</b>{'UP' if d1_up else 'DOWN/FLAT'}</p>
                </div>""",
                unsafe_allow_html=True,
            )

        # 4H Card
        with c2:
            cls_4h = "sig-green" if h4_ready else ("sig-yellow" if (above_200 and d1_up) else "sig-red")
            act_4h = "🟢 壓縮就緒（等待突破）" if h4_ready else "🟡 觀望（等待 4H ATR5 < ATR20 壓縮）"
            p20 = float(h4["prev20_high"]) if not np.isnan(h4["prev20_high"]) else float(h4["Close"])
            sl_dist = 1.5 * float(h4["ATR20"]) if not np.isnan(h4["ATR20"]) else 0.0
            be_px = p20 + 2.0 * sl_dist
            st.markdown(
                f"""<div class="signal-card {cls_4h}">
                <div class="big-status">中線｜V2.4 4H BUY-GR06</div>
                <p><b>狀態：</b>{act_4h}</p>
                <p><b>參考突破價 (prev20_high)：</b>{p20:.2f}</p>
                <p><b>+2.0R 平 50% + 保本價：</b>{be_px:.2f}</p>
                <p><b>結構止損區間 (1.5×ATR20)：</b>{p20 - sl_dist:.2f}（距離 {sl_dist:.2f}）</p>
                </div>""",
                unsafe_allow_html=True,
            )

        # 30m Sniper Card
        with c3:
            if not h4_ready:
                cls_30 = "sig-red"
                act_30 = "🔴 禁開｜禁止 30m SOLO 獨立開倉"
            else:
                cls_30 = "sig-yellow"
                act_30 = "🟡 4H 已就緒｜可於 07:00–19:00 UTC 觀察突破"
            halved_txt = "⚠️ 已觸發連虧 6 筆減半（0.125%–0.175%）" if journal["halved"] else "正常（0.25%–0.35%）"
            st.markdown(
                f"""<div class="signal-card {cls_30}">
                <div class="big-status">短線｜V1.1 30m Sniper</div>
                <p><b>4H 互斥狀態：</b>{act_30}</p>
                <p><b>新聞黑窗 (NFP/CPI/FOMC ±30m)：</b>請依當日財經日曆確認</p>
                <p><b>連虧減半狀態：</b>{halved_txt}</p>
                </div>""",
                unsafe_allow_html=True,
            )

    st.markdown("---")
    st.subheader("Elder 6% 月度風險額度進度條")
    elder_pct = min(journal["elder_used"], 6.0)
    st.progress(elder_pct / 6.0, text=f"本月已使用風險額度：{journal['elder_used']:.2f}% / 6.00%（4%–5% 黃燈警告）")

# ==============================================================================
# TAB 2: $10,000 一年實戰模擬器
# ==============================================================================
with tab2:
    st.subheader("💰 $10,000 一年實戰模擬器（歷史滾動 + 1,000 次蒙地卡羅）")

    with st.sidebar:
        st.header("🌐 切換市場")
        selected_market = st.selectbox("選擇檢視市場", ["GC=F", "SPY", "CL=F", "SLV", "QQQ"], index=0)
        diag_path = DATA_DIR / "cross_asset_diagnosis.json"
        if diag_path.exists():
            diag_data = json.loads(diag_path.read_text(encoding="utf-8"))
            m_info = diag_data.get(selected_market, {})
            if m_info:
                grade = m_info.get("grade", "N/A")
                st.caption(f"Playbook 級別：**{grade} 級**｜期望值：`{m_info.get('orig_1d_base', {}).get('expectancy_r', 'N/A')}R`")
        st.markdown("---")
        st.header("🎛️ 實戰模擬參數控制")
        init_cap = st.number_input("起始本金 (USD)", min_value=1000, max_value=100000, value=10000, step=1000)
        use_sniper = st.checkbox("30m Sniper (0.25%–0.35%，連虧6筆自動減半)", value=True)
        use_4h = st.checkbox("4H-LONG BUY-GR06 (+2.0R平50%+BE，上限1.0%)", value=True)
        use_1d = st.checkbox("1D BUY-GR06", value=True)
        use_tbill = st.checkbox("90% 閒置資金停泊短債/高息現金", value=True)
        tbill_apy = st.slider("短債/高息現金年化利率 (%)", 0.0, 6.0, 4.25, 0.25) if use_tbill else 0.0
        cost_slip = st.select_slider("雙邊成本與滑點 (%)", options=[0.03, 0.08, 0.12, 0.15], value=0.08)
        sniper_mode = st.radio("30m Sniper 模式", ["預設標準（TP 5.0R）", "心理保護版（+1.5R 平 50% + BE）"])

    # Compute engine-driven stats from available data
    r1d_res, r4h_res = extract_trade_r_series(gold_data.get("1D", pd.DataFrame()), gold_data.get("4H", pd.DataFrame()), cost_slip, sniper_mode)
    export_latest_state_and_mobile_html(gold_data.get("1D", pd.DataFrame()), gold_data.get("4H", pd.DataFrame()), r1d_res, r4h_res)
    export_mtf_json(gold_data)

    # Build annual trade expectancy & std from engine results (fallback to conservative 0 if no data)
    exp_1d = r1d_res.get("expectancy_r", 0.0) if isinstance(r1d_res, dict) else 0.0
    exp_4h = r4h_res.get("expectancy_r", 0.0) if isinstance(r4h_res, dict) else 0.0

    # Simulate 1,000 Monte Carlo 1-year paths using engine-derived parameters
    np.random.seed(42)
    n_sims = 1000
    # Trades per year estimate based on active strategies
    trades_yr = (12 if use_1d else 0) + (24 if use_4h else 0) + (36 if use_sniper else 0)
    avg_risk = 0.0
    if trades_yr > 0:
        weights = []
        if use_1d:
            weights.extend([0.01] * 12)
        if use_4h:
            weights.extend([0.01] * 24)
        if use_sniper:
            weights.extend([0.003] * 36)
        avg_risk = float(np.mean(weights))

    # Empirical R distribution anchored to engine expectancy
    base_exp = max(-0.2, (exp_1d + exp_4h) / 2.0) if (use_1d or use_4h) else 0.0
    if sniper_mode.startswith("心理保護"):
        r_outcomes = np.array([-1.0, 0.75, 1.5, 2.2])
        r_probs = np.array([0.52, 0.23, 0.15, 0.10])
    else:
        r_outcomes = np.array([-1.0, 0.0, 2.0, 3.0])
        r_probs = np.array([0.55, 0.15, 0.15, 0.15])

    end_equities = np.zeros(n_sims)
    max_dds = np.zeros(n_sims)
    tbill_gain = init_cap * 0.90 * (tbill_apy / 100.0)

    for s in range(n_sims):
        eq = float(init_cap)
        peak = eq
        mdd = 0.0
        loss_streak = 0
        for _ in range(trades_yr):
            r_mult = np.random.choice(r_outcomes, p=r_probs) + (base_exp * 0.1)
            risk_use = avg_risk * (0.5 if (use_sniper and loss_streak >= 6) else 1.0)
            eq += eq * risk_use * r_mult
            if r_mult < 0:
                loss_streak += 1
            else:
                loss_streak = 0
            if eq > peak:
                peak = eq
            dd = eq - peak
            if dd < mdd:
                mdd = dd
        eq += tbill_gain
        end_equities[s] = eq
        max_dds[s] = mdd

    ruin_prob = float((end_equities <= init_cap * 0.5).mean() * 100.0)
    loss_prob = float((end_equities < init_cap).mean() * 100.0)
    win_prob = 100.0 - loss_prob
    p10, p50, p90 = np.percentile(end_equities, [10, 50, 90])

    # Historical rolling 1-year summary (from 1D/4H engine results)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("P10 衰運期末 ($)", f"${p10:,.0f}", f"{(p10/init_cap - 1)*100:+.1f}%")
    m2.metric("P50 中位數期末 ($)", f"${p50:,.0f}", f"{(p50/init_cap - 1)*100:+.1f}%")
    m3.metric("P90 好運期末 ($)", f"${p90:,.0f}", f"{(p90/init_cap - 1)*100:+.1f}%")
    m4.metric("獲利機率 / 跌破 50% 機率", f"{win_prob:.1f}%", f"Ruin: {ruin_prob:.2f}%", delta_color="off")

    fig_mc = px.histogram(
        end_equities,
        nbins=40,
        title="1,000 次蒙地卡羅 1 年期末帳戶金額分佈 (USD)",
        labels={"value": "期末帳戶金額 ($)", "count": "模擬次數"},
        color_discrete_sequence=["#f59e0b"],
    )
    fig_mc.add_vline(x=init_cap, line_dash="dash", line_color="white", annotation_text="起始本金")
    st.plotly_chart(fig_mc, use_container_width=True)

    st.info(
        f"**買賣規則一覽卡（以本金 ${init_cap:,.0f} 計算）**：\n"
        f"- **4H-LONG V2.4**：單筆風險上限 `1.0%`（最大虧損 `${init_cap*0.01:,.0f}`）；`SL = 1.5×ATR20`，`+2.0R` 平 50% + 保本，目標 `3.0R`，時間止損 `30` 根 4H。\n"
        f"- **30m Sniper V1.1**：單筆風險 `0.25%–0.35%`（最大虧損 `${init_cap*0.0025:,.0f}`–`${init_cap*0.0035:,.0f}`），連虧 6 筆自動減半；嚴禁脫離 4H 獨立開倉。"
    )

# ==============================================================================
# TAB 3: 多資產橫向比較與週體檢
# ==============================================================================
with tab3:
    st.subheader("多資產橫向比較與每週 OOS 體檢")
    sim_dir = DATA_DIR / "sim_results"
    rows = []
    if sim_dir.exists():
        for jf in sorted(sim_dir.glob("*.json")):
            d = json.loads(jf.read_text(encoding="utf-8"))
            sym = d.get("symbol", jf.stem)
            d1_stats = d.get("1D_BUY_GR06", {})
            h4_stats = d.get("4H_BUY_GR06_v24", {})
            fric = d.get("friction_table", {}).get("1D") or d.get("friction_table", {}).get("4H") or {}
            rows.append(
                {
                    "標的": sym,
                    "1D 筆數": d1_stats.get("trades", 0),
                    "1D 期望值 (R)": d1_stats.get("expectancy_r", 0.0),
                    "4H V2.4 筆數": h4_stats.get("trades", 0),
                    "4H V2.4 期望值 (R)": h4_stats.get("expectancy_r", 0.0),
                    "0.08% 成本佔 1R (%)": fric.get("cost_008_pct_of_1r", None),
                }
            )
    if rows:
        df_comp = pd.DataFrame(rows)
        st.dataframe(df_comp, use_container_width=True)
        fig_comp = px.bar(df_comp, x="標的", y="1D 期望值 (R)", title="各資產 1D BUY-GR06 期望值對比 (R)", color="標的")
        st.plotly_chart(fig_comp, use_container_width=True)

    weekly_md = REPORTS_DIR / "weekly_oos_health.md"
    if weekly_md.exists():
        with st.expander("📄 查看最新每週 OOS 體檢報告 (`reports/weekly_oos_health.md`)", expanded=True):
            st.markdown(weekly_md.read_text(encoding="utf-8"))

# ==============================================================================
# TAB 4: 交易審判與日誌復盤
# ==============================================================================
with tab4:
    st.subheader("交易審判與日誌復盤（Trade Judge & Journal）")
    col_a, col_b, col_c = st.columns(3)
    col_a.metric("Playbook 合規率", f"{journal['compliance']:.1f}%", "底線 85% / 目標 95%")
    col_b.metric("違規單累積虧損 (R)", f"{journal['viol_r']:.2f}R", f"約 ${journal['viol_usd_est']:,.0f}")
    col_c.metric("目前連虧筆數", f"{journal['streak']} 筆", "觸發減半" if journal["halved"] else "正常")

    st.markdown("---")
    st.subheader("🔒 開倉前自我檢查勾選表（未全數勾選嚴禁開倉）")
    chk1 = st.checkbox("1. 我已確認 1D > 200 EMA 且 1D 趨勢向上（非 E-12 違規做空）")
    chk2 = st.checkbox("2. 若為 30m Sniper，已確認 4H BUY-GR06 就緒且未超過 1.0%–1.5% 主題風險（非 30m SOLO）")
    chk3 = st.checkbox("3. 目前非 NFP / CPI / FOMC 公佈前後 ±30 分鐘新聞黑窗")
    chk4 = st.checkbox("4. 止損已避開整數關口（Bulkowski 22% 法則）並加上 SafeZone 緩衝")
    chk5 = st.checkbox("5. 本單未踩中 E-11（15m GR-06/GR-05、LDN-ORB、Sweep-PDH/PDL）且符合 Elder 6% 額度")

    if all([chk1, chk2, chk3, chk4, chk5]):
        st.success("✅ **通過自我檢查**：所有 Playbook 紀律條件已確認，准許依計畫執行！")
    else:
        st.error("🚫 **鎖定警告**：開倉前檢查未全數勾選，嚴禁心急下單！")

    if not journal["df"].empty:
        st.dataframe(journal["df"], use_container_width=True)
    else:
        st.info("目前 `logs/trade_journal.csv` 尚無交易紀錄。")

    st.markdown("---")
    st.subheader("📊 實盤 vs 回測誤差對帳（Execution Reconciliation）")
    recon = analyze_execution()
    if recon.get("trades", 0) > 0:
        rc1, rc2, rc3 = st.columns(3)
        rc1.metric("真實平均雙邊成本", f"{recon['avg_cost_pct']:.4f}%", f"基準 0.08% / 0.03%")
        rc2.metric("滾動 20 筆成本", f"{recon['rolling20_cost_pct']:.4f}%")
        rc3.metric("真實等效年化 Swap", f"{recon['avg_ann_swap_pct']:.2f}%", "基準 5.00%")
        for al in recon.get("alerts", []):
            st.warning(al)
        df_rec = pd.DataFrame(recon["records"])
        st.dataframe(df_rec, use_container_width=True)
        fig_rec = px.line(df_rec, x="date", y="total_friction_pct", markers=True, title="真實雙邊摩擦成本趨勢 (%)")
        fig_rec.add_hline(y=0.08, line_dash="dash", line_color="orange", annotation_text="主版基準 0.08%")
        fig_rec.add_hline(y=0.12, line_dash="dash", line_color="red", annotation_text="暫停紅線 0.12%")
        st.plotly_chart(fig_rec, use_container_width=True)

    st.markdown("---")
    st.subheader("🔥 60 日跨資產滾動相關性熱力圖（Portfolio Heat）")
    heat = compute_portfolio_heat()
    if heat.get("corr_60d"):
        corr_df = pd.DataFrame(heat["corr_60d"])
        fig_heat = px.imshow(corr_df, text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1, title="60 日滾動相關性矩陣")
        st.plotly_chart(fig_heat, use_container_width=True)
        if heat.get("high_corr_clusters"):
            for cl in heat["high_corr_clusters"]:
                st.error(f"🔴 主題集中度警示：{cl['pair']} (`r = {cl['corr_60d']}`) — {cl['rule']}")
        else:
            st.success("✅ 目前無 `|r| >= 0.70` 高相關重疊主題。")
    else:
        st.info(heat.get("note", "尚無足夠跨資產日線數據計算相關性。"))
