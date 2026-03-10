"""
ipywidgets dashboard for the EM LC Bond Fair Value model (BQNT).

Replaces the Streamlit dashboard with Jupyter-compatible widgets.
All 6 tabs are preserved: Valuations, Historical Fit, Coefficients,
Backtest, Scenario Analysis, GBI-EM.

Usage (from notebook):
    from src.dashboard import Dashboard
    dash = Dashboard(results)
    dash.show()
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import ipywidgets as widgets
from IPython.display import display, HTML

from src.config import (
    COUNTRIES,
    EXPECTED_SIGNS,
    REGRESSOR_NAMES,
    REGIONS,
)

logger = logging.getLogger(__name__)

# ── Chart defaults ────────────────────────────────────────────────────

PLOTLY_TEMPLATE = "plotly_white"
CHART_HEIGHT = 430
REGION_COLOURS = {
    "LATAM": "#1f77b4",
    "EMEA": "#ff7f0e",
    "CEE": "#2ca02c",
    "ASIA": "#d62728",
}


def _styled_fig(**kwargs) -> go.FigureWidget:
    """Create a FigureWidget with default styling."""
    fig = go.FigureWidget()
    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        height=kwargs.pop("height", CHART_HEIGHT),
        margin=dict(l=50, r=30, t=50, b=40),
        **kwargs,
    )
    return fig


# ══════════════════════════════════════════════════════════════════════
# Dashboard
# ══════════════════════════════════════════════════════════════════════


class Dashboard:
    """Interactive ipywidgets dashboard for model results.

    Parameters
    ----------
    results : dict
        Output of the model pipeline (same structure as run_model output).
    """

    def __init__(self, results: dict) -> None:
        self.results = results
        self._tabs = None

    def show(self) -> None:
        """Display the dashboard."""
        tabs = widgets.Tab()
        tab_builders = [
            ("Valuations", self._build_valuations),
            ("Historical Fit", self._build_historical),
            ("Coefficients", self._build_coefficients),
            ("Backtest", self._build_backtest),
            ("Scenario", self._build_scenario),
            ("GBI-EM", self._build_gbiem),
        ]

        children = []
        for title, builder in tab_builders:
            try:
                child = builder()
            except Exception as exc:
                out = widgets.Output()
                with out:
                    print(f"Error building {title} tab: {exc}")
                child = out
            children.append(child)

        tabs.children = children
        for i, (title, _) in enumerate(tab_builders):
            tabs.set_title(i, title)

        self._tabs = tabs
        display(tabs)

    # ── Tab 1: Current Valuations ─────────────────────────────────────

    def _build_valuations(self) -> widgets.Widget:
        ci = self.results.get("ci_results", {})
        if not ci:
            return self._placeholder("No CI results available.")

        # Build summary DataFrame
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

        # ── Z-Score bar chart (Figure 14) ──
        df_sorted = df.sort_values("Z-Score", ascending=False)
        colours = [
            "#2ca02c" if z > 1.96 else "#d62728" if z < -1.96 else "#7f7f7f"
            for z in df_sorted["Z-Score"]
        ]

        fig1 = _styled_fig(title="Z-Score of 10y Yields vs Fair Value",
                           yaxis_title="Z-Score")
        fig1.add_trace(go.Bar(
            x=df_sorted.index.tolist(),
            y=df_sorted["Z-Score"].values,
            marker_color=colours,
            text=[f"{int(bp):+d}bp" for bp in df_sorted["Dev (bp)"]],
            textposition="outside",
        ))
        fig1.add_hline(y=1.96, line_dash="dash", line_color="grey", opacity=0.5)
        fig1.add_hline(y=-1.96, line_dash="dash", line_color="grey", opacity=0.5)
        fig1.add_hline(y=0, line_color="grey", line_width=0.5)

        # ── Yields vs CI chart (Figure 13) ──
        df_yield = df.sort_values("Actual (%)", ascending=False)
        ccys = df_yield.index.tolist()

        fig2 = _styled_fig(title="Yields vs Confidence Intervals",
                           yaxis_title="Yield (%)")
        fig2.add_trace(go.Bar(
            x=ccys, y=df_yield["Actual (%)"].values,
            name="Latest 10y Yield", marker_color="lightgrey",
        ))
        fig2.add_trace(go.Scatter(
            x=ccys, y=df_yield["Fair Value (%)"].values,
            mode="markers", name="Model Fair Value",
            marker=dict(color="steelblue", size=10),
        ))
        fig2.add_trace(go.Scatter(
            x=ccys, y=df_yield["95% CI Low"].values,
            mode="markers", name="95% CI",
            marker=dict(symbol="line-ew", color="black", size=12),
        ))
        fig2.add_trace(go.Scatter(
            x=ccys, y=df_yield["95% CI High"].values,
            mode="markers", name="",
            marker=dict(symbol="line-ew", color="black", size=12),
            showlegend=False,
        ))

        # ── Summary table ──
        table_output = widgets.Output()
        with table_output:
            display(
                df.style.format({
                    "Actual (%)": "{:.2f}", "Fair Value (%)": "{:.2f}",
                    "Dev (bp)": "{:+.0f}", "Z-Score": "{:.2f}",
                    "95% CI Low": "{:.2f}", "95% CI High": "{:.2f}",
                }).background_gradient(subset=["Z-Score"], cmap="RdYlGn")
            )

        return widgets.VBox([
            fig1,
            fig2,
            widgets.HTML("<h3>Summary Table</h3>"),
            table_output,
        ])

    # ── Tab 2: Historical Fit ─────────────────────────────────────────

    def _build_historical(self) -> widgets.Widget:
        fitted = self.results.get("fitted_data", {})
        if not fitted:
            return self._placeholder("No fitted data available.")

        ccys = sorted(fitted.keys())
        options = [
            (f"{c} — {COUNTRIES.get(c, {}).get('name', c)}", c)
            for c in ccys
        ]

        dropdown = widgets.Dropdown(
            options=options,
            description="Country:",
            style={"description_width": "70px"},
        )

        fig = _styled_fig(yaxis_title="Yield (%)", height=450)
        fig.add_trace(go.Scatter(x=[], y=[], mode="lines",
                                 name="Actual 10y Yield",
                                 line=dict(color="steelblue")))
        fig.add_trace(go.Scatter(x=[], y=[], mode="lines",
                                 name="Bayesian Fair Value",
                                 line=dict(color="grey")))

        metrics_out = widgets.Output()

        def update(change):
            ccy = change["new"]
            df = fitted[ccy]
            ci_ccy = self.results.get("ci_results", {}).get(ccy, {})
            bay_ccy = self.results.get("bayesian_results", {}).get(ccy, {})

            with fig.batch_update():
                fig.data[0].x = df["date"]
                fig.data[0].y = df["yield_10y"]
                fig.data[1].x = df["date"]
                fig.data[1].y = df["fitted"]
                name = COUNTRIES.get(ccy, {}).get("name", ccy)
                fig.update_layout(
                    title=f"{name} — 10y Yield vs Fair Value"
                )

            metrics_out.clear_output(wait=True)
            with metrics_out:
                parts = []
                if bay_ccy:
                    r2 = bay_ccy.get("r_squared", "N/A")
                    wp = bay_ccy.get("weight_prior", "N/A")
                    parts.append(f"<b>R\u00b2:</b> {r2}")
                    parts.append(f"<b>Prior Weight:</b> {wp}")
                if ci_ccy:
                    parts.append(f"<b>Z-Score:</b> {ci_ccy['z_score']:.2f}")
                    parts.append(
                        f"<b>Dev:</b> {ci_ccy['dev_bp']:+.0f}bp"
                    )
                display(HTML("&emsp;|&emsp;".join(parts)))

        dropdown.observe(update, names="value")

        # Trigger initial render
        if ccys:
            update({"new": ccys[0]})

        return widgets.VBox([dropdown, fig, metrics_out])

    # ── Tab 3: Coefficients ───────────────────────────────────────────

    def _build_coefficients(self) -> widgets.Widget:
        coeff = self.results.get("coeff_table")
        fe = self.results.get("panel_fe", {})

        parts: list[widgets.Widget] = []

        if coeff is not None:
            out = widgets.Output()
            with out:
                display(HTML("<h3>Bayesian Coefficient Estimates</h3>"))
                display(HTML(
                    "<p>Country-specific coefficients from the Bayesian "
                    "framework (panel FE prior + country OLS likelihood). "
                    "Red = wrong sign or p &gt; 0.05.</p>"
                ))
                display(coeff)
            parts.append(out)

        if fe:
            out2 = widgets.Output()
            with out2:
                display(HTML("<h3>Panel Fixed Effects Estimates</h3>"))
                summary = pd.DataFrame({
                    "\u03b2": fe["beta"],
                    "SE": fe["se"],
                    "t-stat": fe["t_stats"],
                    "p-value": fe["p_values"],
                })
                display(summary.style.format("{:.4f}"))
                display(HTML(
                    f"<p><b>Panel R\u00b2:</b> {fe['r_squared']:.3f} &emsp; "
                    f"<b>N obs:</b> {fe['n_obs']} &emsp; "
                    f"<b>N countries:</b> {fe['n_countries']}</p>"
                ))
            parts.append(out2)

        if not parts:
            return self._placeholder("No coefficient data available.")

        return widgets.VBox(parts)

    # ── Tab 4: Backtest ───────────────────────────────────────────────

    def _build_backtest(self) -> widgets.Widget:
        bt = self.results.get("backtest_results")
        if bt is None:
            return self._placeholder(
                "Backtest not available. Run with backtest enabled."
            )

        parts: list[widgets.Widget] = []

        # Cumulative return chart (Figure 16)
        cum = bt.get("cum_index")
        m = bt.get("strategy_metrics", {})

        if cum is not None and not cum.empty:
            fig = _styled_fig(
                title=f"Cumulative Strategy Return (Sharpe: {m.get('sharpe', 'N/A')})",
                yaxis_title="Return Index",
            )
            fig.add_trace(go.Scatter(
                x=cum.index, y=cum.values,
                mode="lines", name="Strategy",
                line=dict(color="steelblue", width=2),
            ))
            parts.append(fig)

        # Strategy metrics
        if m:
            metrics_html = (
                f"<b>Sharpe:</b> {m.get('sharpe', 'N/A')} &emsp; "
                f"<b>Avg Monthly Return:</b> {m.get('avg_monthly_return_bp', 0):.1f}bp &emsp; "
                f"<b>Total Trades:</b> {m.get('total_trades', 0)} &emsp; "
                f"<b>Months Active:</b> {m.get('total_months_active', 0)}"
            )
            parts.append(widgets.HTML(metrics_html))

        # Per-country table (Figure 17)
        pc = bt.get("per_country", {})
        if pc:
            out = widgets.Output()
            with out:
                display(HTML("<h3>Per-Country Performance</h3>"))
                pc_df = pd.DataFrame(pc).T
                fmt = {}
                for col in pc_df.columns:
                    if "sharpe" in col:
                        fmt[col] = "{:.2f}"
                    elif "bp" in col or "return" in col or "volatility" in col:
                        fmt[col] = "{:.2f}"
                display(pc_df.style.format(fmt, na_rep="—"))
            parts.append(out)

        # Trade log (collapsible)
        tl = bt.get("trade_log")
        if tl is not None and not tl.empty:
            acc = widgets.Accordion(children=[widgets.Output()])
            acc.set_title(0, f"Trade Log ({len(tl)} entries)")
            acc.selected_index = None  # collapsed by default
            with acc.children[0]:
                display(tl)
            parts.append(acc)

        return widgets.VBox(parts) if parts else self._placeholder("No backtest data.")

    # ── Tab 5: Scenario Analysis ──────────────────────────────────────

    def _build_scenario(self) -> widgets.Widget:
        ci = self.results.get("ci_results", {})
        bay = self.results.get("bayesian_results", {})
        panel = self.results.get("data", {}).get("panel")

        if not ci or not bay or panel is None:
            return self._placeholder("Model results not available for scenario analysis.")

        ccys = sorted(ci.keys())
        regressors = REGRESSOR_NAMES

        # Country selector
        ccy_dropdown = widgets.Dropdown(
            options=[(f"{c} — {COUNTRIES.get(c, {}).get('name', c)}", c) for c in ccys],
            description="Country:",
            style={"description_width": "70px"},
        )

        # Float inputs for each regressor
        inputs: dict[str, widgets.FloatText] = {}
        input_rows: list[widgets.Widget] = []
        for reg in regressors:
            ft = widgets.FloatText(
                description=reg + ":",
                style={"description_width": "160px"},
                layout=widgets.Layout(width="300px"),
                step=0.01,
            )
            inputs[reg] = ft
            input_rows.append(ft)

        current_label = widgets.HTML("")
        result_output = widgets.Output()

        def on_country_change(change):
            ccy = change["new"]
            df_ccy = panel[panel["ccy"] == ccy]
            if df_ccy.empty:
                return
            latest = df_ccy.iloc[-1]
            parts = []
            for reg in regressors:
                val = latest.get(reg, 0) if reg in latest.index else 0
                inputs[reg].value = round(float(val), 2) if pd.notna(val) else 0.0
                parts.append(f"{reg}: {inputs[reg].value:.2f}")
            current_label.value = (
                f"<i>Current values for {ccy}. "
                f"Edit below and click Run Scenario.</i>"
            )

        ccy_dropdown.observe(on_country_change, names="value")

        def run_scenario(_):
            ccy = ccy_dropdown.value
            df_ccy = panel[panel["ccy"] == ccy]
            if df_ccy.empty:
                return
            latest = df_ccy.iloc[-1]

            overrides = {}
            for reg in regressors:
                current_val = latest.get(reg, 0) if reg in latest.index else 0
                new_val = inputs[reg].value
                if pd.notna(current_val) and abs(new_val - float(current_val)) > 1e-6:
                    overrides[reg] = new_val

            result_output.clear_output(wait=True)
            with result_output:
                if not overrides:
                    display(HTML("<i>No changes detected — showing base case.</i>"))
                    return

                from src.scenario import run_scenario as _run_scenario
                scenario = _run_scenario(bay, panel, {ccy: overrides})

                if ccy in scenario:
                    s = scenario[ccy]
                    sdf = pd.DataFrame([{
                        "Actual": s["actual"],
                        "FV (Base)": s["fair_value_base"],
                        "FV (Scenario)": s["fair_value_scenario"],
                        "Dev Base (bp)": s["dev_bp_base"],
                        "Dev Scenario (bp)": s["dev_bp_scenario"],
                        "Z-Score (Scenario)": s["z_score_scenario"],
                    }], index=[ccy])
                    display(sdf.style.format({
                        "Actual": "{:.2f}", "FV (Base)": "{:.2f}",
                        "FV (Scenario)": "{:.2f}",
                        "Dev Base (bp)": "{:+.0f}",
                        "Dev Scenario (bp)": "{:+.0f}",
                        "Z-Score (Scenario)": "{:.2f}",
                    }))
                    display(HTML(
                        f"<p><b>Overrides applied:</b> "
                        f"{', '.join(f'{k}={v:.2f}' for k, v in overrides.items())}</p>"
                    ))

        run_btn = widgets.Button(
            description="Run Scenario",
            button_style="primary",
            layout=widgets.Layout(width="150px"),
        )
        run_btn.on_click(run_scenario)

        # Initial trigger
        if ccys:
            on_country_change({"new": ccys[0]})

        return widgets.VBox([
            widgets.HTML(
                "<h3>Scenario Analysis</h3>"
                "<p>Override fundamentals forecasts to see how fair values change. "
                "Select a country, edit values, and click Run Scenario.</p>"
            ),
            ccy_dropdown,
            current_label,
            widgets.VBox(input_rows),
            run_btn,
            result_output,
        ])

    # ── Tab 6: GBI-EM ────────────────────────────────────────────────

    def _build_gbiem(self) -> widgets.Widget:
        gbiem = self.results.get("gbiem_results")
        if gbiem is None:
            return self._placeholder(
                "GBI-EM results not available. Run with GBI-EM extension enabled."
            )

        parts: list[widgets.Widget] = []
        agg = gbiem.get("aggregate", {})

        # Index-level metrics
        if agg:
            metrics_html = (
                f"<h3>GBI-EM Index</h3>"
                f"<b>Fair Value:</b> {agg['index_fair_value']:.2f}% &emsp; "
                f"<b>Actual:</b> {agg['index_actual']:.2f}% &emsp; "
                f"<b>Deviation:</b> {agg['index_dev_bp']:+.0f}bp"
            )
            parts.append(widgets.HTML(metrics_html))

        # Country contributions table
        contribs = agg.get("country_contributions", {})
        if contribs:
            out = widgets.Output()
            with out:
                display(HTML("<h3>Country Contributions</h3>"))
                cdf = pd.DataFrame(contribs).T
                display(cdf.style.format({
                    "weight": "{:.1%}", "fair_value": "{:.2f}",
                    "actual": "{:.2f}", "dev_bp": "{:+.0f}",
                    "z_score": "{:.2f}",
                }))
            parts.append(out)

        # Country-level chart (Figure 18)
        gci = gbiem.get("ci", {})
        if gci:
            ccys = sorted(gci.keys())
            fig = _styled_fig(
                title="GBI-EM Yields vs Fair Value",
                yaxis_title="Yield (%)",
            )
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
            parts.append(fig)

        return widgets.VBox(parts) if parts else self._placeholder("No GBI-EM data.")

    # ── Helpers ───────────────────────────────────────────────────────

    @staticmethod
    def _placeholder(msg: str) -> widgets.Widget:
        return widgets.HTML(f"<p style='color: #888; padding: 20px;'>{msg}</p>")
