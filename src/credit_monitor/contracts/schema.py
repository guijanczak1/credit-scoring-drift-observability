"""Data contract (Pandera) do modelo de crédito.

Regras rígidas — qualquer violação reprova o lote de produção inteiro:

1. Sem nulos em nenhuma coluna (renda incluída).
2. Idade entre 18 e 100 anos.
3. Renda mensal entre 100 e 250.000.
4. Utilização do rotativo entre 0 e 10; endividamento entre 0 e 50.
5. Contagens de atraso entre 0 e 20 (os códigos 96/98 do sistema de origem são erro).
6. Dependentes, linhas de crédito e imóveis dentro de faixas plausíveis.
7. ``client_id`` é um token pseudonimizado (16 hex) e único: nenhum CPF passa.
8. Sem linhas duplicadas e sem colunas fora do contrato (``strict``).
9. Alvo binário {0, 1} quando o lote é rotulado.
"""

from __future__ import annotations

import pandas as pd
import pandera.pandas as pa

from credit_monitor.config import FEATURES, ID_COLUMN, TARGET

AGE_MIN, AGE_MAX = 18, 100
INCOME_MIN, INCOME_MAX = 100.0, 250_000.0
UTILIZATION_MAX = 10.0
DEBT_RATIO_MAX = 50.0
LATE_MAX = 20


def in_range(lower: float, upper: float) -> pa.Check:
    """Faixa numérica que também avalia colunas com texto misturado.

    O ``Check.in_range`` nativo quebra quando a coluna tem texto (ex.: "nao_informado"
    na idade) e deixa de apontar as demais linhas fora da faixa. Aqui o texto vira
    NaN só para a comparação e é reprovado junto com os valores fora da faixa.
    """

    def _check(series: pd.Series) -> pd.Series:
        return pd.to_numeric(series, errors="coerce").between(lower, upper)

    return pa.Check(_check, name=f"in_range({lower}, {upper})")


def _count(name: str, upper: int) -> pa.Column:
    return pa.Column(int, in_range(0, upper), nullable=False, coerce=True, title=name)


def build_schema(labeled: bool = True) -> pa.DataFrameSchema:
    """Monta o contrato; ``labeled`` inclui a coluna-alvo (dados de treino/rotulados)."""
    columns: dict[str, pa.Column] = {
        ID_COLUMN: pa.Column(
            str,
            [pa.Check.str_matches(r"^[0-9a-f]{16}$")],
            nullable=False,
            unique=True,
            title="token pseudonimizado do cliente",
        ),
        "revolving_utilization": pa.Column(
            float, in_range(0.0, UTILIZATION_MAX), nullable=False, coerce=True
        ),
        "age": pa.Column(int, in_range(AGE_MIN, AGE_MAX), nullable=False, coerce=True),
        "late_30_59": _count("late_30_59", LATE_MAX),
        "debt_ratio": pa.Column(
            float, in_range(0.0, DEBT_RATIO_MAX), nullable=False, coerce=True
        ),
        "monthly_income": pa.Column(
            float, in_range(INCOME_MIN, INCOME_MAX), nullable=False, coerce=True
        ),
        "open_credit_lines": _count("open_credit_lines", 100),
        "late_90": _count("late_90", LATE_MAX),
        "real_estate_loans": _count("real_estate_loans", 60),
        "late_60_89": _count("late_60_89", LATE_MAX),
        "dependents": _count("dependents", 20),
    }
    if labeled:
        columns[TARGET] = pa.Column(int, pa.Check.isin([0, 1]), nullable=False, coerce=True)
    return pa.DataFrameSchema(
        columns,
        strict=True,
        ordered=False,
        unique=FEATURES,  # mesma combinação de atributos duas vezes = duplicata
        report_duplicates="all",
        name="credit_scoring_contract",
    )


RULES_DOC: list[tuple[str, str]] = [
    ("sem nulos", "nenhuma coluna aceita valor ausente (renda incluída)"),
    ("idade", f"{AGE_MIN} ≤ age ≤ {AGE_MAX}"),
    ("renda", f"{INCOME_MIN:,.0f} ≤ monthly_income ≤ {INCOME_MAX:,.0f}"),
    ("rotativo", f"0 ≤ revolving_utilization ≤ {UTILIZATION_MAX}"),
    ("endividamento", f"0 ≤ debt_ratio ≤ {DEBT_RATIO_MAX}"),
    ("atrasos", f"0 ≤ late_* ≤ {LATE_MAX} (códigos 96/98 são erro de origem)"),
    ("pseudonimização", "client_id = token hex de 16 caracteres, único"),
    ("duplicatas", "a mesma combinação de atributos não pode repetir"),
    ("estrutura", "strict: nenhuma coluna fora do contrato, nenhuma faltando"),
    ("alvo", "default_2y ∈ {0, 1} nos lotes rotulados"),
]
