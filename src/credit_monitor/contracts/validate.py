"""Execução do data contract: valida, bloqueia ou filtra, coloca em quarentena e relata."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

import pandas as pd
import pandera.pandas as pa
from pandera.errors import SchemaError, SchemaErrors

from credit_monitor.contracts.schema import RULES_DOC
from credit_monitor.logging_conf import get_logger

log = get_logger("contracts")


class Mode(StrEnum):
    """``block`` reprova o lote inteiro (produção); ``filter`` separa as linhas ruins
    (curadoria do histórico de referência)."""

    BLOCK = "block"
    FILTER = "filter"


class ContractViolation(RuntimeError):
    """Lote reprovado no contrato: a ingestão é interrompida."""

    def __init__(self, result: ValidationResult) -> None:
        super().__init__(
            f"lote '{result.batch_name}' reprovado no contrato: "
            f"{result.n_failures} falhas em {result.n_invalid_rows} linhas"
        )
        self.result = result


@dataclass
class ValidationResult:
    """Resultado de uma validação, pronto para log, métrica e relatório."""

    batch_name: str
    mode: Mode
    n_rows: int
    valid: pd.DataFrame
    invalid: pd.DataFrame
    failure_cases: pd.DataFrame
    validated_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

    @property
    def passed(self) -> bool:
        return self.failure_cases.empty

    @property
    def n_failures(self) -> int:
        return len(self.failure_cases)

    @property
    def n_invalid_rows(self) -> int:
        return len(self.invalid)

    @property
    def n_valid_rows(self) -> int:
        return len(self.valid)

    def summary_by_rule(self) -> pd.DataFrame:
        """Falhas agregadas por coluna e regra."""
        if self.failure_cases.empty:
            return pd.DataFrame(columns=["column", "check", "failures", "examples"])
        fc = self.failure_cases.copy()
        fc["column"] = fc["column"].fillna("<dataframe>")
        grouped = fc.groupby(["column", "check"], dropna=False)
        out = grouped.agg(
            failures=("failure_case", "size"),
            examples=("failure_case", lambda s: ", ".join(map(str, s.drop_duplicates()[:5]))),
        )
        return out.reset_index().sort_values("failures", ascending=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch": self.batch_name,
            "mode": str(self.mode),
            "validated_at": self.validated_at,
            "passed": self.passed,
            "rows": self.n_rows,
            "valid_rows": self.n_valid_rows,
            "invalid_rows": self.n_invalid_rows,
            "failures": self.n_failures,
            "by_rule": self.summary_by_rule().to_dict(orient="records"),
        }


def validate_batch(
    df: pd.DataFrame, schema: pa.DataFrameSchema, batch_name: str, mode: Mode = Mode.BLOCK
) -> ValidationResult:
    """Aplica o contrato com ``lazy=True`` (coleta todas as falhas de uma vez)."""
    try:
        validated = schema.validate(df, lazy=True)
        result = ValidationResult(
            batch_name, mode, len(df), validated, df.iloc[0:0], _empty_failures()
        )
    except SchemaErrors as err:
        failures = err.failure_cases.copy()
        result = _split(df, schema, batch_name, mode, failures)
    log.info(
        "contrato avaliado",
        extra={
            "batch": batch_name,
            "mode": str(mode),
            "passed": result.passed,
            "rows": result.n_rows,
            "invalid_rows": result.n_invalid_rows,
            "failures": result.n_failures,
        },
    )
    return result


def _empty_failures() -> pd.DataFrame:
    return pd.DataFrame(columns=["schema_context", "column", "check", "failure_case", "index"])


def _split(
    df: pd.DataFrame,
    schema: pa.DataFrameSchema,
    batch_name: str,
    mode: Mode,
    failures: pd.DataFrame,
) -> ValidationResult:
    row_level = failures["index"].notna()
    bad_index = pd.Index(failures.loc[row_level, "index"].unique())
    structural = bool((~row_level).any())
    if mode is Mode.BLOCK or structural:
        return ValidationResult(batch_name, mode, len(df), df.iloc[0:0], df, failures)
    invalid = df.loc[df.index.isin(bad_index)]
    remaining = df.loc[~df.index.isin(bad_index)]
    try:
        valid = schema.validate(remaining, lazy=True)
    except (SchemaErrors, SchemaError):  # pragma: no cover - salvaguarda
        valid = remaining.iloc[0:0]
        invalid = df
    return ValidationResult(batch_name, mode, len(df), valid, invalid, failures)


def enforce(result: ValidationResult) -> pd.DataFrame:
    """Gate de ingestão: devolve os dados válidos ou interrompe com ``ContractViolation``."""
    if result.mode is Mode.BLOCK and not result.passed:
        log.error("ingestao bloqueada pelo contrato", extra=result.to_dict() | {"by_rule": None})
        raise ContractViolation(result)
    return result.valid


def write_quarantine(result: ValidationResult, quarantine_dir: Path) -> Path | None:
    """Guarda as linhas reprovadas (já pseudonimizadas) para análise da engenharia de dados."""
    if result.invalid.empty:
        return None
    quarantine_dir.mkdir(parents=True, exist_ok=True)
    path = quarantine_dir / f"{result.batch_name}.csv"
    result.invalid.to_csv(path, index=True)
    return path


def write_report(result: ValidationResult, out_dir: Path) -> tuple[Path, Path]:
    """Relatório do contrato em JSON (máquina) e HTML (pessoas)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"contract_{result.batch_name}.json"
    html_path = out_dir / f"contract_{result.batch_name}.html"
    json_path.write_text(
        json.dumps(result.to_dict(), ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    html_path.write_text(_render_html(result), encoding="utf-8")
    return json_path, html_path


def _render_html(result: ValidationResult) -> str:
    status = "APROVADO" if result.passed else "REPROVADO"
    color = "#1a7f37" if result.passed else "#cf222e"
    action = {
        (True, Mode.BLOCK): "Lote liberado para o modelo.",
        (False, Mode.BLOCK): "Ingestão bloqueada: o lote inteiro foi para a quarentena.",
        (True, Mode.FILTER): "Todas as linhas aprovadas.",
        (False, Mode.FILTER): "Linhas reprovadas separadas em quarentena; as demais seguem.",
    }[(result.passed, result.mode)]
    rules = "".join(f"<tr><td>{r}</td><td>{d}</td></tr>" for r, d in RULES_DOC)
    by_rule = result.summary_by_rule()
    failures_html = (
        by_rule.to_html(index=False, classes="t", border=0)
        if not by_rule.empty
        else "<p>Nenhuma falha.</p>"
    )
    return f"""<!DOCTYPE html><html lang="pt-BR"><head><meta charset="utf-8">
<title>Contrato de dados — {result.batch_name}</title>
<style>body{{font-family:system-ui,sans-serif;max-width:1000px;margin:2rem auto;color:#1f2328}}
.badge{{display:inline-block;padding:.3rem .8rem;border-radius:6px;color:#fff;background:{color};
font-weight:600}} table{{border-collapse:collapse;width:100%;margin:1rem 0}}
td,th{{border-bottom:1px solid #d0d7de;padding:.4rem;text-align:left;font-size:.9rem}}
.kpi{{display:flex;gap:2rem}} .kpi div{{font-size:1.4rem;font-weight:600}}
.kpi span{{display:block;font-size:.8rem;color:#59636e;font-weight:400}}</style></head><body>
<h1>Contrato de dados — <code>{result.batch_name}</code></h1>
<p><span class="badge">{status}</span> &nbsp; modo <b>{result.mode}</b> · {result.validated_at}</p>
<p>{action}</p>
<div class="kpi"><div>{result.n_rows:,}<span>linhas recebidas</span></div>
<div>{result.n_valid_rows:,}<span>linhas aprovadas</span></div>
<div>{result.n_invalid_rows:,}<span>linhas reprovadas</span></div>
<div>{result.n_failures:,}<span>violações</span></div></div>
<h2>Violações por regra</h2>{failures_html}
<h2>Regras do contrato</h2><table><tr><th>Regra</th><th>Definição</th></tr>{rules}</table>
</body></html>"""
