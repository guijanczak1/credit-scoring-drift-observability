"""Privacy by design: pseudonimização e minimização na porta de entrada do pipeline.

- O CPF (identificador direto) vira um token HMAC-SHA256 com segredo guardado fora
  do código. Sem o segredo, o token não volta ao CPF.
- Minimização por padrão: só seguem as colunas que o modelo usa, o token e o alvo.
  Qualquer outra coluna (nome, e-mail, campo novo do sistema de origem) é descartada
  e registrada em log, sem o conteúdo.
"""

from __future__ import annotations

import hashlib
import hmac
from collections.abc import Iterable

import numpy as np
import pandas as pd

from credit_monitor.config import DIRECT_IDENTIFIERS, FEATURES, ID_COLUMN, TARGET
from credit_monitor.logging_conf import get_logger

log = get_logger("privacy")

TOKEN_LENGTH = 16


def pseudonymize_value(value: str, salt: str) -> str:
    """Token determinístico (mesmo CPF → mesmo token) e não reversível sem o segredo."""
    digits = "".join(ch for ch in str(value) if ch.isdigit())
    digest = hmac.new(salt.encode(), digits.encode(), hashlib.sha256).hexdigest()
    return digest[:TOKEN_LENGTH]


def synthetic_cpfs(n: int, seed: int) -> list[str]:
    """CPFs sintéticos com dígito verificador propositalmente inválido.

    O dataset público não tem identificador; para demonstrar a pseudonimização,
    geramos CPFs que nunca correspondem a uma pessoa real (o DV é corrompido).
    """
    rng = np.random.default_rng(seed)
    cpfs: list[str] = []
    for base in rng.integers(0, 10, size=(n, 9)):
        digits = [int(d) for d in base]
        for weight_start in (10, 11):
            total = sum(d * w for d, w in zip(digits, range(weight_start, 1, -1), strict=False))
            check = (total * 10) % 11
            digits.append(0 if check == 10 else check)
        digits[-1] = (digits[-1] + 1) % 10  # invalida o DV de propósito
        s = "".join(map(str, digits))
        cpfs.append(f"{s[:3]}.{s[3:6]}.{s[6:9]}-{s[9:]}")
    return cpfs


def is_valid_cpf(cpf: str) -> bool:
    """Confere os dígitos verificadores de um CPF."""
    digits = [int(ch) for ch in cpf if ch.isdigit()]
    if len(digits) != 11 or len(set(digits)) == 1:
        return False
    for size in (9, 10):
        total = sum(d * w for d, w in zip(digits[:size], range(size + 1, 1, -1), strict=True))
        check = (total * 10) % 11
        if (0 if check == 10 else check) != digits[size]:
            return False
    return True


def minimize(
    df: pd.DataFrame, salt: str, keep: Iterable[str] | None = None
) -> tuple[pd.DataFrame, list[str]]:
    """Pseudonimiza o CPF e descarta toda coluna fora da lista permitida.

    Returns:
        O DataFrame minimizado e a lista de colunas descartadas (só os nomes).
    """
    allowed = list(keep) if keep is not None else [ID_COLUMN, *FEATURES, TARGET]
    out = df.copy()
    if "cpf" in out.columns:
        out[ID_COLUMN] = out["cpf"].astype(str).map(lambda v: pseudonymize_value(v, salt))
    dropped = [c for c in out.columns if c not in allowed]
    direct = [c for c in dropped if c in DIRECT_IDENTIFIERS]
    if dropped:
        log.info(
            "minimizacao aplicada",
            extra={"dropped_columns": dropped, "direct_identifiers_removed": direct},
        )
    return out[[c for c in allowed if c in out.columns]], dropped
