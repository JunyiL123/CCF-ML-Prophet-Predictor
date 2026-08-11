"""Markowitz mean-variance optimiser with equal-weight and min-variance baselines."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .settings import (
    COV_LOOKBACK_DAYS,
    MAXIMUM_ALLOCATION,
    MINIMUM_ALLOCATION,
    RISK_AVERSION,
)

logger = logging.getLogger(__name__)


def historical_covariance(
    portfolio_data: dict[str, pd.DataFrame],
    lookback_days: int = COV_LOOKBACK_DAYS,
) -> pd.DataFrame:
    returns = pd.DataFrame(
        {p: df["Returns"].tail(lookback_days) for p, df in portfolio_data.items()}
    )
    return returns.cov()


def _solve_mean_variance(
    mu: np.ndarray,
    cov: np.ndarray,
    products: list[str],
    minimum_allocation: float,
    maximum_allocation: float,
    risk_aversion: float,
) -> dict[str, float]:
    n = len(products)

    def objective(weights: np.ndarray) -> float:
        port_return = float(np.dot(weights, mu))
        port_var = float(weights @ cov @ weights)
        return -(port_return - 0.5 * risk_aversion * port_var)

    def jac(weights: np.ndarray) -> np.ndarray:
        return -mu + risk_aversion * (cov @ weights)

    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    bounds = tuple((minimum_allocation, maximum_allocation) for _ in range(n))

    if minimum_allocation * n > 1.0 + 1e-12:
        raise ValueError(f"MINIMUM_ALLOCATION={minimum_allocation} infeasible for n={n}")

    try:
        inv = np.linalg.pinv(cov)
        raw = inv @ (np.ones(n) / max(risk_aversion, 1e-8) + mu)
        if float(np.sum(raw)) <= 0:
            raw = np.ones(n)
        x0 = raw / raw.sum()
    except np.linalg.LinAlgError:
        x0 = np.full(n, 1.0 / n)
    x0 = np.clip(x0, minimum_allocation, maximum_allocation)
    x0 = x0 / x0.sum()

    result = minimize(
        objective,
        x0,
        method="SLSQP",
        jac=jac,
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-12, "maxiter": 500},
    )
    if not result.success:
        raise ValueError(f"Optimisation failed: {result.message}")
    return {p: float(w) for p, w in zip(products, result.x, strict=True)}


def optimize_prophet_markowitz(
    portfolio_data: dict[str, pd.DataFrame],
    predicted_returns: dict[str, float],
    minimum_allocation: float = MINIMUM_ALLOCATION,
    maximum_allocation: float = MAXIMUM_ALLOCATION,
    risk_aversion: float = RISK_AVERSION,
) -> dict[str, float]:
    """Use Prophet predicted returns as mu and historical Sigma."""
    products = list(portfolio_data.keys())
    mu = np.array([predicted_returns[p] for p in products], dtype=float)
    cov = historical_covariance(portfolio_data).reindex(index=products, columns=products).to_numpy()
    cov = cov + np.eye(len(products)) * 1e-10
    return _solve_mean_variance(
        mu, cov, products, minimum_allocation, maximum_allocation, risk_aversion
    )


def equal_weight(products: list[str]) -> dict[str, float]:
    w = 1.0 / len(products)
    return {p: w for p in products}


def min_variance_weights(
    portfolio_data: dict[str, pd.DataFrame],
    minimum_allocation: float = MINIMUM_ALLOCATION,
    maximum_allocation: float = MAXIMUM_ALLOCATION,
) -> dict[str, float]:
    """Minimise portfolio variance subject to long-only / sum-to-one."""
    products = list(portfolio_data.keys())
    cov = historical_covariance(portfolio_data).reindex(index=products, columns=products).to_numpy()
    cov = cov + np.eye(len(products)) * 1e-10
    n = len(products)

    def objective(weights: np.ndarray) -> float:
        return float(weights @ cov @ weights)

    def jac(weights: np.ndarray) -> np.ndarray:
        return 2.0 * (cov @ weights)

    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    bounds = tuple((minimum_allocation, maximum_allocation) for _ in range(n))

    try:
        inv = np.linalg.pinv(cov)
        raw = inv @ np.ones(n)
        x0 = np.clip(raw / raw.sum(), minimum_allocation, maximum_allocation)
        x0 = x0 / x0.sum()
    except np.linalg.LinAlgError:
        x0 = np.full(n, 1.0 / n)

    result = minimize(
        objective,
        x0,
        method="SLSQP",
        jac=jac,
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-12, "maxiter": 500},
    )
    if not result.success:
        raise ValueError(f"Min-variance optimisation failed: {result.message}")
    return {p: float(w) for p, w in zip(products, result.x, strict=True)}
