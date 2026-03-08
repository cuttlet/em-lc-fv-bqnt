#!/usr/bin/env python3
"""
Streamlit dashboard for the EM LC Bond Fair Value model.

Usage:
    streamlit run dashboard.py
"""

from __future__ import annotations

import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from src.config import (
    COUNTRIES,
    EXPECTED_SIGNS,
    PLOTLY_DARK_THEME,
    REGION_COLOURS,
    REGRESSOR_NAMES,
    RESULTS_DIR,
)

st.set_page_config(page_title="EM LC Bond Fair Value", page_icon="📊", layout="wide")


@st.cache_data(show_spinner="Loading model results…")
def load_results() -> dict | None:
    path = RESULTS_DIR / "model_results.pkl"
    if not path.exists():
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


def render_sidebar(results: dict | None) -> None:
    st.sidebar.title("EM LC Bond FV")
    st.sidebar.caption("JPM Quant Series: Fair Value in Local Currency Bonds")

    if st.sidebar.button("Re-run Model", use_container_width=True):
        with st.spinner("Running model…"):
            result = subprocess.run(
                [sys.executable, str(ROOT / "run_model.py")],
                capture_output=True, text=True,
            )
        if result.returncode == 0:
            st.cache_data.clear()
            st.success("Model updated.")
            st.rerun()
        else:
            st.error(f"Failed:\n{result.stderr[-500:]}")

    if results:
        rp = results.get("run_params", {})
        st.sidebar.markdown(f"**Last run:** {rp.get('run_time', '?')[:19]}")
        st.sidebar.markdown(f"**Model type:** {rp.get('model_type', '?')}")


# ── Tab: Current Valuations (Figures 1, 3, 14) ──────────────────────────────


def tab_valuations(results: dict) -> None:
    st.header("Current Valuations")

    ci = results["ci_results"]
    if not ci:
        st.warning("No CI results available.")
        return

    # Build summary table
    rows = []
    for ccy in sorted(ci.keys()):
        v = ci[ccy]
        rows.append({
            "Currency": ccy,
            "Country": COUNTRIES.get(ccy, {}).get("name", ccy),
            "Region": COUNTRIES.get(ccy, {}).get("region", ""),
            "Actual (%)": v["actual"],
            "Fair Value (%)": v["fair_value"],
            "Dev (bp)": v["dev_bp"],
            "Z-Score": v["z_score"],
            "95% CI Low": v["ci_lower_95"],
            "95% CI High": v["ci_upper_95"],
        })

    df = pd.DataFrame(rows).set_index("Currency")

    # Z-Score bar chart (Figure 14)
    df_sorted = df.sort_values("Z-Score", ascending=False)

    fig = go.Figure()
    colours = [
        "#2ca02c" if z > 1.96 else "#d62728" if z < -1.96 else "#7f7f7f"
        for z in df_sorted["Z-Score"]
    ]
    fig.add_trace(go.Bar(
        x=df_sorted.index.tolist(),
        y=df_sorted["Z-Score"].values,
        marker_color=colours,
        text=[f"{int(bp):+d}bp" for bp in df_sorted["Dev (bp)"]],
        textposition="outside",
    ))
    fig.add_hline(y=1.96, line_dash="dash", line_color="grey", opacity=0.5)
    fig.add_hline(y=-1.96, line_dash="dash", line_color="grey", opacity=0.5)
    fig.add_hline(y=0, line_color="white", line_width=0.5)
    fig.update_layout(
        title="Z-Score of 10y Yields vs Fair Value",
        yaxis_title="Z-Score",
        **PLOTLY_DARK_THEME, height=450,
    )
    st.plotly_chart(fig, use_container_width=True)

    # Yield vs CI chart (Figure 13)
    st.subheader("Yields vs Confidence Intervals")
    df_yield_sorted = df.sort_values("Actual (%)", ascending=False)

    fig2 = go.Figure()
    ccys = df_yield_sorted.index.tolist()
    fig2.add_trace(go.Bar(
        x=ccys, y=df_yield_sorted["Actual (%)"].values,
        name="Latest 10y Yield", marker_color="lightgrey",
    ))
    fig2.add_trace(go.Scatter(
        x=ccys, y=df_yield_sorted["Fair Value (%)"].values,
        mode="markers", name="Model Fair Value",
        marker=dict(color="steelblue", size=10),
    ))
    fig2.add_trace(go.Scatter(
        x=ccys, y=df_yield_sorted["95% CI Low"].values,
        mode="markers", name="95% CI", marker=dict(symbol="line-ew", color="black", size=12),
    ))
    fig2.add_trace(go.Scatter(
        x=ccys, y=df_yield_sorted["95% CI High"].values,
        mode="markers", name="", marker=dict(symbol="line-ew", color="black", size=12),
        showlegend=False,
    ))
    fig2.update_layout(
        yaxis_title="Yield (%)", **PLOTLY_DARK_THEME, height=450,
    )
    st.plotly_chart(fig2, use_container_width=True)

    # Data table
    st.subheader("Summary Table")
    st.dataframe(
        df.style.format({
            "Actual (%)": "{:.2f}", "Fair Value (%)": "{:.2f}",
            "Dev (bp)": "{:+.0f}", "Z-Score": "{:.2f}",
            "95% CI Low": "{:.2f}", "95% CI High": "{:.2f}",
        }).background_gradient(subset=["Z-Score"], cmap="RdYlGn"),
        use_container_width=True,
    )


# ── Tab: Historical Fit ──────────────────────────────────────────────────────


def tab_historical(results: dict) -> None:
    st.header("Historical Fit")

    fitted = results.get("fitted_data", {})
    if not fitted:
        st.warning("No fitted data available.")
        return

    ccy = st.selectbox(
        "Country",
        sorted(fitted.keys()),
        format_func=lambda c: f"{c} — {COUNTRIES.get(c, {}).get('name', c)}",
    )

    df = fitted[ccy]
    ci = results["ci_results"].get(ccy, {})

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["date"], y=df["yield_10y"],
        mode="lines", name="Actual 10y Yield",
        line=dict(color="steelblue"),
    ))
    fig.add_trace(go.Scatter(
        x=df["date"], y=df["fitted"],
        mode="lines", name="Bayesian Fair Value",
        line=dict(color="grey"),
    ))
    fig.update_layout(
        title=f"{COUNTRIES.get(ccy, {}).get('name', ccy)} — 10y Yield vs Fair Value",
        yaxis_title="Yield (%)",
        **PLOTLY_DARK_THEME, height=450,
    )
    st.plotly_chart(fig, use_container_width=True)

    # Model info
    bay = results["bayesian_results"].get(ccy, {})
    if bay:
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("R²", f"{bay.get('r_squared', 'N/A')}")
        with col2:
            st.metric("Prior Weight", f"{bay.get('weight_prior', 'N/A')}")
        with col3:
            if ci:
                st.metric("Current Z-Score", f"{ci['z_score']:.2f}")


# ── Tab: Coefficients (Figure 12) ────────────────────────────────────────────


def tab_coefficients(results: dict) -> None:
    st.header("Bayesian Coefficient Estimates")
    st.markdown(
        "Country-specific coefficients from the Bayesian framework "
        "(panel FE prior + country OLS likelihood). "
        "Red = wrong sign or p > 0.05."
    )

    coeff = results.get("coeff_table")
    if coeff is None:
        st.warning("No coefficient table available.")
        return

    st.dataframe(coeff, use_container_width=True)

    # Panel FE summary
    fe = results.get("panel_fe", {})
    if fe:
        st.subheader("Panel Fixed Effects Estimates")
        summary = pd.DataFrame({
            "β": fe["beta"],
            "SE": fe["se"],
            "t-stat": fe["t_stats"],
            "p-value": fe["p_values"],
        })
        st.dataframe(
            summary.style.format("{:.4f}"),
            use_container_width=True,
        )
        st.metric("Panel R²", f"{fe['r_squared']:.3f}")


# ── Tab: Backtest (Figures 16, 17) ───────────────────────────────────────────


def tab_backtest(results: dict) -> None:
    st.header("Backtest Results")

    bt = results.get("backtest_results")
    if bt is None:
        st.warning("Backtest not available. Run without --skip-backtest.")
        return

    # Cumulative return chart (Figure 16)
    cum = bt["cum_index"]
    if not cum.empty:
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=cum.index, y=cum.values,
            mode="lines", name="Strategy",
            line=dict(color="steelblue", width=2),
        ))
        m = bt["strategy_metrics"]
        fig.update_layout(
            title=f"Cumulative Strategy Return (Sharpe: {m.get('sharpe', 'N/A')})",
            yaxis_title="Return Index",
            **PLOTLY_DARK_THEME, height=400,
        )
        st.plotly_chart(fig, use_container_width=True)

    # Strategy metrics
    m = bt.get("strategy_metrics", {})
    if m:
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Sharpe", f"{m.get('sharpe', 'N/A')}")
        with col2:
            st.metric("Avg Monthly Return", f"{m.get('avg_monthly_return_bp', 0):.1f}bp")
        with col3:
            st.metric("Total Trades", f"{m.get('total_trades', 0)}")
        with col4:
            st.metric("Months Active", f"{m.get('total_months_active', 0)}")

    # Per-country table (Figure 17)
    pc = bt.get("per_country", {})
    if pc:
        st.subheader("Per-Country Performance")
        pc_df = pd.DataFrame(pc).T
        st.dataframe(
            pc_df.style.format({
                "avg_return_bp": "{:.2f}",
                "volatility_bp": "{:.2f}",
                "sharpe": "{:.2f}",
            }).background_gradient(subset=["sharpe"], cmap="RdYlGn"),
            use_container_width=True,
        )

    # Trade log
    tl = bt.get("trade_log")
    if tl is not None and not tl.empty:
        with st.expander("Trade Log"):
            st.dataframe(tl, use_container_width=True)


# ── Tab: Scenario Analysis (Figures 5, 15) ───────────────────────────────────


def tab_scenario(results: dict) -> None:
    st.header("Scenario Analysis")
    st.markdown(
        "Override fundamentals forecasts to see how fair values change. "
        "Useful for comparing Bloomberg consensus vs house views."
    )

    ci = results["ci_results"]
    bay = results["bayesian_results"]
    panel = results["data"]["panel"]

    if not ci or not bay:
        st.warning("Model results not available.")
        return

    # Build editable table of current forecasts
    current: list[dict] = []
    for ccy in sorted(ci.keys()):
        df_ccy = panel[panel["ccy"] == ccy]
        if df_ccy.empty:
            continue
        latest = df_ccy.iloc[-1]
        row = {"Currency": ccy}
        for reg in REGRESSOR_NAMES:
            row[reg] = round(latest.get(reg, 0), 2) if reg in latest.index else 0
        current.append(row)

    if not current:
        return

    current_df = pd.DataFrame(current).set_index("Currency")
    edited = st.data_editor(current_df, use_container_width=True, num_rows="fixed")

    if st.button("Run Scenario"):
        overrides: dict[str, dict[str, float]] = {}
        for ccy in edited.index:
            orig = current_df.loc[ccy]
            changes = {}
            for reg in REGRESSOR_NAMES:
                if edited.loc[ccy, reg] != orig[reg]:
                    changes[reg] = edited.loc[ccy, reg]
            if changes:
                overrides[ccy] = changes

        if not overrides:
            st.info("No changes detected — showing base case.")
            return

        from src.scenario import run_scenario
        scenario = run_scenario(bay, panel, overrides)

        rows = []
        for ccy, s in sorted(scenario.items()):
            rows.append({
                "Currency": ccy,
                "Actual": s["actual"],
                "FV (Base)": s["fair_value_base"],
                "FV (Scenario)": s["fair_value_scenario"],
                "Dev Base (bp)": s["dev_bp_base"],
                "Dev Scenario (bp)": s["dev_bp_scenario"],
                "Z-Score (Scenario)": s["z_score_scenario"],
            })

        sdf = pd.DataFrame(rows).set_index("Currency")
        st.dataframe(
            sdf.style.format({
                "Actual": "{:.2f}", "FV (Base)": "{:.2f}",
                "FV (Scenario)": "{:.2f}",
                "Dev Base (bp)": "{:+.0f}", "Dev Scenario (bp)": "{:+.0f}",
                "Z-Score (Scenario)": "{:.2f}",
            }),
            use_container_width=True,
        )


# ── Tab: GBI-EM (Section 5) ─────────────────────────────────────────────────


def tab_gbiem(results: dict) -> None:
    st.header("GBI-EM Extension")

    gbiem = results.get("gbiem_results")
    if gbiem is None:
        st.warning("GBI-EM results not available. Run without --skip-gbiem.")
        return

    agg = gbiem.get("aggregate", {})
    if agg:
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("GBI-EM Fair Value", f"{agg['index_fair_value']:.2f}%")
        with col2:
            st.metric("GBI-EM Actual", f"{agg['index_actual']:.2f}%")
        with col3:
            st.metric("Deviation", f"{agg['index_dev_bp']:+.0f}bp")

    # Country contributions
    contribs = agg.get("country_contributions", {})
    if contribs:
        cdf = pd.DataFrame(contribs).T
        st.subheader("Country Contributions")
        st.dataframe(
            cdf.style.format({
                "weight": "{:.1%}", "fair_value": "{:.2f}",
                "actual": "{:.2f}", "dev_bp": "{:+.0f}", "z_score": "{:.2f}",
            }),
            use_container_width=True,
        )

    # Country-level CI chart (Figure 18)
    gci = gbiem.get("ci", {})
    if gci:
        st.subheader("GBI-EM Yields vs Fair Value")
        ccys = sorted(gci.keys())
        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=ccys,
            y=[gci[c]["actual"] for c in ccys],
            name="Latest GBI-EM Yield",
            marker_color="lightgrey",
        ))
        fig.add_trace(go.Scatter(
            x=ccys,
            y=[gci[c]["fair_value"] for c in ccys],
            mode="markers", name="Model Fair Value",
            marker=dict(color="steelblue", size=10),
        ))
        fig.update_layout(
            yaxis_title="Yield (%)", **PLOTLY_DARK_THEME, height=400,
        )
        st.plotly_chart(fig, use_container_width=True)


# ── Main ─────────────────────────────────────────────────────────────────────


def main() -> None:
    results = load_results()
    render_sidebar(results)

    if results is None:
        st.title("EM LC Bond Fair Value")
        st.info("No results found. Run `python run_model.py` first.")
        return

    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "Current Valuations",
        "Historical Fit",
        "Coefficients",
        "Backtest",
        "Scenario Analysis",
        "GBI-EM",
    ])

    with tab1:
        tab_valuations(results)
    with tab2:
        tab_historical(results)
    with tab3:
        tab_coefficients(results)
    with tab4:
        tab_backtest(results)
    with tab5:
        tab_scenario(results)
    with tab6:
        tab_gbiem(results)


if __name__ == "__main__":
    main()
