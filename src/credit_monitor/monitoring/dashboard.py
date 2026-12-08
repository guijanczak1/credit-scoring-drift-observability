"""Painel HTML de observabilidade, gerado a partir dos artefatos do monitor.

Lê ``monitoring_summary.json``, ``pipeline_runs.jsonl``, ``alerts.jsonl``,
``causal_analysis.json`` e ``fairness_age.csv`` e monta um único HTML com
Plotly: saúde do pipeline, volume, latência, drift, desempenho, alertas, causa e viés.
"""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from credit_monitor.config import FEATURES, SCORE_COLUMN, Thresholds

PLOTLY_CDN = "https://cdn.plot.ly/plotly-2.35.2.min.js"
OK, WARN, BAD, INK, MUTED = "#1a7f37", "#bf8700", "#cf222e", "#1f2328", "#59636e"
STATUS_COLOR = {"success": OK, "failed": BAD}


def _read_jsonl(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    lines = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    return pd.DataFrame(lines)


def _fig_html(fig: go.Figure) -> str:
    fig.update_layout(
        template="plotly_white",
        margin={"l": 50, "r": 20, "t": 50, "b": 40},
        font={"family": "system-ui, sans-serif", "color": INK},
        legend={"orientation": "h", "y": -0.2},
    )
    return str(fig.to_html(full_html=False, include_plotlyjs=False))


def fig_volume(summary: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_bar(x=summary["batch"], y=summary["rows_valid"], name="aprovadas", marker_color=OK)
    fig.add_bar(
        x=summary["batch"], y=summary["rows_quarantined"], name="quarentena", marker_color=BAD
    )
    fig.update_layout(barmode="stack", title="Volume processado por lote (linhas)")
    return fig


def fig_latency(runs: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for task, g in runs.groupby("task", sort=False):
        fig.add_bar(x=g["batch"], y=g["duration_ms"], name=str(task))
    fig.update_layout(barmode="stack", title="Latência por etapa do pipeline (ms)")
    return fig


def fig_infra(runs: pd.DataFrame, summary: pd.DataFrame, t: Thresholds) -> go.Figure:
    infra = pd.DataFrame(list(summary["infra"])).assign(batch=summary["batch"])
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Memória do pipeline (MB)", "Tempo de CPU por etapa (ms)"),
    )
    fig.add_bar(
        x=infra["batch"], y=infra["peak_rss_mb"], name="pico de RSS", marker_color=INK, row=1, col=1
    )
    fig.add_scatter(
        x=infra["batch"],
        y=[t.peak_memory_mb_alert] * len(infra),
        name="limite de alerta",
        line={"dash": "dash", "color": BAD},
        row=1,
        col=1,
    )
    for task, g in runs.groupby("task", sort=False):
        fig.add_bar(x=g["batch"], y=g["cpu_time_ms"], name=f"CPU {task}", row=1, col=2)
    fig.update_layout(title="Estabilidade da infraestrutura", height=420, barmode="stack")
    return fig


def fig_psi(summary: pd.DataFrame, t: Thresholds) -> go.Figure:
    processed = summary[summary["status"] == "processed"]
    cols = [*FEATURES, SCORE_COLUMN]
    z = [[row["psi"].get(c, 0.0) for row in processed.to_dict("records")] for c in cols]
    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=processed["batch"],
            y=cols,
            colorscale=[[0, "#f6f8fa"], [t.psi_warning / 1.0, "#fff1c2"], [1, BAD]],
            zmin=0,
            zmax=1.0,
            text=[[f"{v:.2f}" for v in row] for row in z],
            texttemplate="%{text}",
            colorbar={"title": "PSI"},
        )
    )
    fig.update_layout(
        title=f"PSI por variável e lote (atenção ≥ {t.psi_warning}, crítico ≥ {t.psi_critical})",
        height=460,
    )
    return fig


def fig_performance(summary: pd.DataFrame, reference: dict[str, float], t: Thresholds) -> go.Figure:
    processed = summary[summary["status"] == "processed"]
    m = pd.DataFrame(list(processed["metrics"]))
    fig = make_subplots(
        rows=1, cols=2, subplot_titles=("Qualidade do modelo", "Decisão × realidade")
    )
    for key, color in (("roc_auc", INK), ("recall", "#0969da"), ("ks", "#8250df")):
        fig.add_scatter(
            x=processed["batch"], y=m[key], name=key, line={"color": color}, row=1, col=1
        )
    fig.add_scatter(
        x=processed["batch"],
        y=[reference["roc_auc"] - t.auc_drop_alert] * len(processed),
        name="limite de alerta (AUC)",
        line={"dash": "dash", "color": BAD},
        row=1,
        col=1,
    )
    fig.add_scatter(
        x=processed["batch"], y=1 - m["approval_rate"], name="taxa de negação", row=1, col=2
    )
    fig.add_scatter(
        x=processed["batch"], y=m["default_rate"], name="inadimplência observada", row=1, col=2
    )
    fig.add_scatter(x=processed["batch"], y=m["mean_score"], name="score médio", row=1, col=2)
    fig.update_layout(title="Desempenho e decisões ao longo do tempo", height=420)
    return fig


def fig_causal(causal: dict[str, Any]) -> go.Figure:
    attr = pd.DataFrame(causal["attribution"]).sort_values("score_psi_explained")
    fig = go.Figure(
        go.Bar(
            x=attr["score_psi_explained"],
            y=attr["feature"],
            orientation="h",
            marker_color=[BAD if v > 0.02 else MUTED for v in attr["score_psi_explained"]],
        )
    )
    fig.update_layout(
        title=f"Quanto do drift do score cada variável causa (lote {causal['batch']})",
        xaxis_title="redução do PSI do score ao reverter a variável",
        height=420,
    )
    return fig


def fig_fairness(fair: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for ds, g in fair.groupby("dataset", sort=False):
        fig.add_bar(x=g["age_band"], y=g["approval_rate"], name=f"aprovação — {ds}")
    fig.update_layout(barmode="group", title="Taxa de aprovação por faixa etária")
    return fig


def _alerts_table(alerts: pd.DataFrame) -> str:
    if alerts.empty:
        return "<p>Nenhum alerta.</p>"
    rows = "".join(
        f"<tr><td>{html.escape(str(a.batch))}</td>"
        f"<td><span class='pill {a.severity}'>{a.severity}</span></td>"
        f"<td>{a.type}</td><td>{html.escape(str(a.message))}</td></tr>"
        for a in alerts.itertuples()
    )
    return (
        "<table><tr><th>Lote</th><th>Severidade</th><th>Tipo</th><th>Mensagem</th></tr>"
        f"{rows}</table>"
    )


def _host_html(host: dict[str, float]) -> str:
    if not host:
        return ""
    return (
        f"<p>Máquina: {host['cpu_count']:.0f} núcleos · {host['memory_total_mb']:,.0f} MB de "
        f"memória ({host['memory_available_mb']:,.0f} MB livres no início) · "
        f"{host['disk_free_percent']:.0f}% de disco livre</p>"
    )


def _status_color(value: object) -> str:
    return STATUS_COLOR.get(str(value), "#d0d7de")


def _tasks_table(runs: pd.DataFrame) -> str:
    pivot = runs.pivot_table(
        index="batch", columns="task", values="status", aggfunc="first", sort=False
    )
    head = "".join(f"<th>{c}</th>" for c in pivot.columns)
    body = ""
    for batch, row in pivot.iterrows():
        cells = "".join(
            f"<td><span class='dot' style='background:{_status_color(v)}'></span>"
            f"{'' if pd.isna(v) else v}</td>"
            for v in row
        )
        body += f"<tr><td>{batch}</td>{cells}</tr>"
    return f"<table><tr><th>Lote</th>{head}</tr>{body}</table>"


def build_dashboard(reports_dir: Path, thresholds: Thresholds | None = None) -> Path:
    """Gera ``reports/dashboard.html``."""
    t = thresholds or Thresholds()
    payload = json.loads((reports_dir / "monitoring_summary.json").read_text(encoding="utf-8"))
    summary = pd.DataFrame(payload["batches"])
    reference = payload["reference_metrics"]
    runs = _read_jsonl(reports_dir / "pipeline_runs.jsonl")
    alerts = _read_jsonl(reports_dir / "alerts.jsonl")
    causal_path = reports_dir / "causal_analysis.json"
    fairness_path = reports_dir / "fairness_age.csv"

    processed = summary[summary["status"] == "processed"]
    last = processed.iloc[-1] if not processed.empty else None
    critical = int((alerts["severity"] == "critical").sum()) if not alerts.empty else 0
    failed_tasks = int((runs["status"] == "failed").sum()) if not runs.empty else 0
    kpis = [
        ("lotes recebidos", f"{len(summary)}", INK),
        ("lotes bloqueados", f"{int((summary['status'] == 'blocked').sum())}", BAD),
        ("tarefas com falha", f"{failed_tasks}", BAD if failed_tasks else OK),
        ("linhas processadas", f"{int(summary['rows_valid'].sum()):,}", INK),
        ("alertas críticos", f"{critical}", BAD if critical else OK),
        ("AUC referência", f"{reference['roc_auc']:.3f}", INK),
        ("AUC último lote", f"{last['metrics']['roc_auc']:.3f}" if last is not None else "-", BAD),
        ("pico de memória", f"{runs['peak_rss_mb'].max():.0f} MB", INK),
    ]
    kpi_html = "".join(
        f"<div class='kpi'><b style='color:{c}'>{v}</b><span>{k}</span></div>" for k, v, c in kpis
    )
    sections = [
        (
            "Saúde do pipeline",
            _tasks_table(runs) + _fig_html(fig_volume(summary)) + _fig_html(fig_latency(runs)),
        ),
        (
            "Infraestrutura",
            _host_html(payload.get("host", {})) + _fig_html(fig_infra(runs, summary, t)),
        ),
        ("Data drift", _fig_html(fig_psi(summary, t))),
        ("Modelo", _fig_html(fig_performance(summary, reference, t))),
        ("Alertas", _alerts_table(alerts)),
    ]
    if causal_path.exists():
        causal = json.loads(causal_path.read_text(encoding="utf-8"))
        sections.append(("Causa provável", _fig_html(fig_causal(causal))))
    if fairness_path.exists():
        sections.append(("Viés por idade", _fig_html(fig_fairness(pd.read_csv(fairness_path)))))
    body = "".join(f"<section><h2>{h}</h2>{c}</section>" for h, c in sections)
    out = reports_dir / "dashboard.html"
    out.write_text(
        f"""<!DOCTYPE html><html lang="pt-BR"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Credit scoring — observabilidade</title><script src="{PLOTLY_CDN}"></script>
<style>body{{font-family:system-ui,sans-serif;margin:0;background:#f6f8fa;color:{INK}}}
header{{background:{INK};color:#fff;padding:1.2rem 2rem}} header p{{margin:.2rem 0 0;color:#d0d7de}}
main{{max-width:1200px;margin:auto;padding:1rem 2rem}}
.kpis{{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));
gap:.8rem;margin:1rem 0}}
.kpi{{background:#fff;border:1px solid #d0d7de;border-radius:8px;padding:.8rem}}
.kpi b{{font-size:1.5rem;display:block}} .kpi span{{color:{MUTED};font-size:.8rem}}
section{{background:#fff;border:1px solid #d0d7de;border-radius:8px;padding:1rem;margin:1rem 0}}
table{{border-collapse:collapse;width:100%;font-size:.85rem}}
td,th{{border-bottom:1px solid #eaeef2;padding:.35rem;text-align:left}}
.dot{{display:inline-block;width:.6rem;height:.6rem;border-radius:50%;margin-right:.3rem}}
.pill{{padding:.1rem .5rem;border-radius:10px;color:#fff;font-size:.75rem}}
.pill.critical{{background:{BAD}}} .pill.warning{{background:{WARN}}}</style></head><body>
<header><h1>Credit scoring — observabilidade do pipeline e do modelo</h1>
<p>Execução {payload['run_id']} · limiar de decisão {payload['threshold']:.3f}</p></header>
<main><div class="kpis">{kpi_html}</div>{body}</main></body></html>""",
        encoding="utf-8",
    )
    return out
