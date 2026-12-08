"""Figuras estáticas (PNG) para o README: o GitHub não renderiza HTML do repositório."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from credit_monitor.config import FEATURES, SCORE_COLUMN, Thresholds  # noqa: E402

INK, BAD, MUTED = "#1f2328", "#cf222e", "#8c959f"


def _processed(reports_dir: Path) -> tuple[pd.DataFrame, dict[str, float]]:
    payload = json.loads((reports_dir / "monitoring_summary.json").read_text(encoding="utf-8"))
    summary = pd.DataFrame(payload["batches"])
    return summary[summary["status"] == "processed"], payload["reference_metrics"]


def psi_heatmap(reports_dir: Path, out: Path, t: Thresholds) -> Path:
    processed, _ = _processed(reports_dir)
    cols = [*FEATURES, SCORE_COLUMN]
    z = np.array([[row["psi"].get(c, 0.0) for row in processed.to_dict("records")] for c in cols])
    fig, ax = plt.subplots(figsize=(9, 5))
    im = ax.imshow(z, cmap="OrRd", vmin=0, vmax=0.6, aspect="auto")
    ax.set_xticks(range(len(processed)), list(processed["batch"]))
    ax.set_yticks(range(len(cols)), cols)
    for i in range(z.shape[0]):
        for j in range(z.shape[1]):
            weight = "bold" if z[i, j] >= t.psi_warning else "normal"
            ax.text(j, i, f"{z[i, j]:.2f}", ha="center", va="center", fontsize=8, weight=weight)
    fig.colorbar(im, label="PSI")
    ax.set_title(f"PSI por variável e mês (atenção ≥ {t.psi_warning}, crítico ≥ {t.psi_critical})")
    return _save(fig, out)


def performance(reports_dir: Path, out: Path, t: Thresholds) -> Path:
    processed, ref = _processed(reports_dir)
    m = pd.DataFrame(list(processed["metrics"]))
    x = list(processed["batch"])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    a1.plot(x, m["roc_auc"], "o-", color=INK, label="ROC-AUC")
    a1.plot(x, m["recall"], "o-", color="#0969da", label="recall (inadimplentes)")
    a1.axhline(ref["roc_auc"], color=MUTED, ls=":", label="AUC na referência")
    a1.axhline(ref["roc_auc"] - t.auc_drop_alert, color=BAD, ls="--", label="limite de alerta")
    a1.set_title("Qualidade do modelo")
    a1.legend(fontsize=8)
    a2.plot(x, m["default_rate"], "o-", color=BAD, label="inadimplência observada")
    a2.plot(x, m["mean_score"], "o-", color=INK, label="risco previsto (score médio)")
    a2.plot(x, 1 - m["approval_rate"], "o-", color="#bf8700", label="taxa de negação")
    a2.set_title("Realidade × previsão")
    a2.legend(fontsize=8)
    for ax in (a1, a2):
        ax.tick_params(axis="x", rotation=30)
        ax.grid(alpha=0.3)
    return _save(fig, out)


def causal(reports_dir: Path, out: Path) -> Path:
    payload = json.loads((reports_dir / "causal_analysis.json").read_text(encoding="utf-8"))
    attr = pd.DataFrame(payload["attribution"]).sort_values("score_psi_explained")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    colors = [BAD if v > 0.02 else MUTED for v in attr["score_psi_explained"]]
    ax.barh(attr["feature"], attr["score_psi_explained"], color=colors)
    ax.set_xlabel("redução do PSI do score ao reverter a variável (efeito causal no modelo)")
    ax.set_title(f"O que move as decisões do modelo — lote {payload['batch']}")
    ax.grid(axis="x", alpha=0.3)
    return _save(fig, out)


def infrastructure(reports_dir: Path, out: Path, t: Thresholds) -> Path:
    lines = (reports_dir / "pipeline_runs.jsonl").read_text(encoding="utf-8").splitlines()
    runs = pd.DataFrame([json.loads(x) for x in lines if x.strip()])
    batches = list(dict.fromkeys(runs["batch"]))
    peak = runs.groupby("batch", sort=False)["peak_rss_mb"].max().reindex(batches)
    cpu = runs.pivot_table(index="batch", columns="task", values="cpu_time_ms", sort=False)
    cpu = cpu.reindex(batches).fillna(0.0)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    a1.bar(batches, peak, color=INK)
    a1.axhline(t.peak_memory_mb_alert, color=BAD, ls="--", label="limite de alerta")
    a1.set_title("Pico de memória do pipeline por lote (MB)")
    a1.legend(fontsize=8)
    bottom = np.zeros(len(batches))
    for task in cpu.columns:
        a2.bar(batches, cpu[task], bottom=bottom, label=str(task))
        bottom += cpu[task].to_numpy()
    a2.set_title("Tempo de CPU por etapa (ms)")
    a2.legend(fontsize=7, ncol=2)
    for ax in (a1, a2):
        ax.tick_params(axis="x", rotation=30)
        ax.grid(alpha=0.3)
    return _save(fig, out)


def _save(fig: plt.Figure, out: Path) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out


def build_figures(reports_dir: Path, thresholds: Thresholds | None = None) -> list[Path]:
    """Gera as figuras em ``reports/figures``."""
    t = thresholds or Thresholds()
    figs = reports_dir / "figures"
    paths = [
        psi_heatmap(reports_dir, figs / "psi_heatmap.png", t),
        performance(reports_dir, figs / "performance.png", t),
        infrastructure(reports_dir, figs / "infrastructure.png", t),
    ]
    if (reports_dir / "causal_analysis.json").exists():
        paths.append(causal(reports_dir, figs / "causal_attribution.png"))
    return paths
