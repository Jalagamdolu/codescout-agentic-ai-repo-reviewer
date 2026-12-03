"""SYNTHETIC TEST DATA ONLY: planted static-analysis findings for CodeScout tests."""

from __future__ import annotations

import hashlib
import os  # Deliberately unused import (Ruff F401)


def complex_classifier(value: int, flag_a: bool, flag_b: bool) -> str:
    """Deliberately high cyclomatic complexity function (Radon rank >= C)."""
    score = 0
    if value < 0:
        score -= 10
    elif value == 0:
        score += 1
    elif value < 10:
        score += 2
    elif value < 20:
        score += 3
    elif value < 50:
        score += 4
    else:
        score += 5

    if flag_a and flag_b:
        score += 2
    elif flag_a or flag_b:
        score += 1

    for idx in range(3):
        if (value + idx) % 2 == 0:
            score += 1
        elif (value + idx) % 3 == 0:
            score += 2

    if score > 10:
        return "high"
    if score > 5:
        return "medium"
    return "low"


def insecure_digest_and_eval(user_expr: str) -> tuple[str, object]:
    """Deliberately insecure patterns for Bandit static detection (never executed)."""
    digest = hashlib.md5(user_expr.encode("utf-8")).hexdigest()  # Bandit B324
    evaluated = eval(user_expr)  # Bandit B307
    return digest, evaluated

