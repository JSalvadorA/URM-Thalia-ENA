from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import log_ndtr
from scipy.stats import chi2, norm

from .utilidades import fmt_float, to_number


def normal_p_value(t_stat: float) -> float:
    if math.isnan(t_stat):
        return float("nan")
    return math.erfc(abs(t_stat) / math.sqrt(2.0))


def ols_design(frame: pd.DataFrame, x_column: str) -> tuple[np.ndarray, np.ndarray, list[str]]:
    y = to_number(frame["ln_y"]).to_numpy(dtype=float)
    x = to_number(frame[x_column]).to_numpy(dtype=float)
    anio = to_number(frame["anio"]).to_numpy(dtype=float)
    x_matrix = np.column_stack(
        [
            np.ones(len(frame)),
            x,
            (anio == 2023).astype(float),
            (anio == 2024).astype(float),
        ]
    )
    return y, x_matrix, ["constante", x_column, "anio_2023", "anio_2024"]


def estimate_ols(frame: pd.DataFrame, model_id: str, x_column: str, x_label: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    y, x_matrix, terms = ols_design(frame, x_column)
    n, k = x_matrix.shape
    xtx_inv = np.linalg.pinv(x_matrix.T @ x_matrix)
    beta = xtx_inv @ x_matrix.T @ y
    fitted = x_matrix @ beta
    residuals = y - fitted
    sse = float(residuals.T @ residuals)
    centered = y - y.mean()
    tss = float(centered.T @ centered)
    r2 = float(1.0 - (sse / tss)) if tss > 0 else float("nan")
    df_resid = n - k
    rmse = math.sqrt(sse / df_resid) if df_resid > 0 else float("nan")
    meat = x_matrix.T @ ((residuals**2)[:, None] * x_matrix)
    scale = n / df_resid if df_resid > 0 else 1.0
    vcov_hc1 = scale * xtx_inv @ meat @ xtx_inv
    se = np.sqrt(np.maximum(np.diag(vcov_hc1), 0.0))
    t_stats = beta / se
    coefs = []
    for term, estimate, robust_se, t_stat in zip(terms, beta, se, t_stats):
        coefs.append(
            {
                "model_id": model_id,
                "term": term,
                "estimate": fmt_float(estimate),
                "robust_se_hc1": fmt_float(robust_se),
                "t_stat": fmt_float(t_stat),
                "p_norm_approx": fmt_float(normal_p_value(float(t_stat))),
            }
        )
    summary = pd.DataFrame(
        [
            {
                "model_id": model_id,
                "y": "ln_y",
                "x": x_label,
                "year_controls": "anio_2023;anio_2024",
                "rows": n,
                "k_parameters": k,
                "df_resid": df_resid,
                "r2": fmt_float(r2),
                "rmse": fmt_float(rmse),
                "sse": fmt_float(sse),
                "cusco_rows": int(to_number(frame["ambito_cusco"]).eq(1).sum()),
                "outlier_p99_rows": int(to_number(frame["outlier_p99_marca"]).fillna(0).eq(1).sum()),
                "status": "diagnostico_ols_reproducido",
            }
        ]
    )
    return pd.DataFrame(coefs), summary


def estimate_ols_suite(matrices: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    specs = [
        ("ols_main_x_pecuario", "model_matrix_main.csv", "ln_x_principal", "ln costo pecuario"),
        ("ols_x_total", "model_matrix_x_total_sensitivity.csv", "ln_x_total", "ln costo total"),
        ("ols_cusco_x_pecuario", "model_matrix_cusco_filter.csv", "ln_x_principal", "ln costo pecuario Cusco"),
        ("ols_without_p99", "model_matrix_main_without_p99_outlier.csv", "ln_x_principal", "ln costo pecuario sin extremos p99"),
    ]
    coefs: list[pd.DataFrame] = []
    summaries: list[pd.DataFrame] = []
    for model_id, matrix_name, x_column, x_label in specs:
        coef, summary = estimate_ols(matrices[matrix_name], model_id, x_column, x_label)
        coefs.append(coef)
        summaries.append(summary)
    return pd.concat(coefs, ignore_index=True), pd.concat(summaries, ignore_index=True)


@dataclass(frozen=True)
class SfaSpec:
    model_id: str
    table_name: str
    x_column: str
    functional_form: str
    z_columns: tuple[str, ...]


SFA_SPECS = [
    SfaSpec(
        "spec_a_cd_trunc_uZ_inst",
        "model_matrix_main.csv",
        "ln_x_principal",
        "cobb_douglas",
        ("recibio_capacitacion", "recibio_asistencia_tecnica", "pertenece_asociacion", "solicito_credito"),
    ),
    SfaSpec(
        "spec_a3_cd_trunc_uZ_inst_x_total",
        "model_matrix_x_total_sensitivity.csv",
        "ln_x_total",
        "cobb_douglas",
        ("recibio_capacitacion", "recibio_asistencia_tecnica", "pertenece_asociacion", "solicito_credito"),
    ),
    SfaSpec(
        "spec_b2_tl_trunc_uZ_inst",
        "model_matrix_main.csv",
        "ln_x_principal",
        "translog_one_input",
        ("recibio_capacitacion", "recibio_asistencia_tecnica", "pertenece_asociacion", "solicito_credito"),
    ),
]


def control_vector(frame: pd.DataFrame, column: str) -> np.ndarray:
    vector = to_number(frame[column]).to_numpy(dtype=float)
    if not np.all(np.isfinite(vector)):
        raise ValueError(f"variable no finita en SFA: {column}")
    return vector


def frontier_design(frame: pd.DataFrame, spec: SfaSpec) -> tuple[np.ndarray, np.ndarray, list[str]]:
    y = to_number(frame["ln_y"]).to_numpy(dtype=float)
    x = to_number(frame[spec.x_column]).to_numpy(dtype=float)
    anio = to_number(frame["anio"]).to_numpy(dtype=float)
    columns = [np.ones(len(frame)), x]
    terms = ["constante", spec.x_column]
    if spec.functional_form == "translog_one_input":
        columns.append(0.5 * x * x)
        terms.append(f"0.5_{spec.x_column}_squared")
    columns.extend([(anio == 2023).astype(float), (anio == 2024).astype(float)])
    terms.extend(["anio_2023", "anio_2024"])
    x_matrix = np.column_stack(columns)
    if not np.all(np.isfinite(y)) or not np.all(np.isfinite(x_matrix)):
        raise ValueError(f"valores no finitos en diseno de frontera: {spec.model_id}")
    return y, x_matrix, terms


def inefficiency_design(frame: pd.DataFrame, spec: SfaSpec) -> tuple[np.ndarray, list[str]]:
    columns = [np.ones(len(frame))]
    terms = ["mu_constante"]
    for column in spec.z_columns:
        columns.append(control_vector(frame, column))
        terms.append(f"mu_{column}")
    z_matrix = np.column_stack(columns)
    if not np.all(np.isfinite(z_matrix)):
        raise ValueError(f"valores no finitos en diseno de ineficiencia: {spec.model_id}")
    return z_matrix, terms


def ols_restricted(y: np.ndarray, x_matrix: np.ndarray) -> dict[str, object]:
    beta = np.linalg.pinv(x_matrix.T @ x_matrix) @ x_matrix.T @ y
    residuals = y - x_matrix @ beta
    sse = float(residuals.T @ residuals)
    sigma = math.sqrt(max(sse / len(y), np.finfo(float).tiny))
    loglik = float(np.sum(norm.logpdf(residuals / sigma) - math.log(sigma)))
    return {"beta": beta, "residuals": residuals, "sigma": sigma, "sse": sse, "loglik": loglik}


def truncnorm_uZ_loglike(params: np.ndarray, y: np.ndarray, x_matrix: np.ndarray, z_matrix: np.ndarray) -> float:
    k = x_matrix.shape[1]
    q = z_matrix.shape[1]
    beta = np.asarray(params[:k], dtype=float)
    sigma_v = math.exp(float(params[k]))
    sigma_u = math.exp(float(params[k + 1]))
    delta = np.asarray(params[k + 2 : k + 2 + q], dtype=float)
    epsilon = y - x_matrix @ beta
    mu = z_matrix @ delta
    sigma = math.sqrt(sigma_v**2 + sigma_u**2)
    density_core = -math.log(sigma) + norm.logpdf((epsilon + mu) / sigma)
    numerator_arg = (mu * sigma_v / sigma_u - epsilon * sigma_u / sigma_v) / sigma
    denominator_arg = mu / sigma_u
    log_density = density_core + log_ndtr(numerator_arg) - log_ndtr(denominator_arg)
    if not np.all(np.isfinite(log_density)):
        return -np.inf
    return float(np.sum(log_density))


def formal_starts(y: np.ndarray, x_matrix: np.ndarray, z_matrix: np.ndarray) -> list[tuple[str, np.ndarray]]:
    restricted = ols_restricted(y, x_matrix)
    beta0 = np.asarray(restricted["beta"], dtype=float)
    sigma0 = float(restricted["sigma"])
    starts: list[tuple[str, np.ndarray]] = []
    q = z_matrix.shape[1]
    for ratio in [0.02, 0.05, 0.10, 0.25, 0.50, 1.00, 1.50]:
        sigma_u0 = max(sigma0 * ratio, 1e-5)
        sigma_v0 = max(math.sqrt(max(sigma0**2 - min(sigma_u0**2, sigma0**2 * 0.95), 1e-8)), 1e-5)
        for mu0 in [-1.00, -0.75, -0.25, 0.00, 0.25, 0.75, 1.00]:
            delta0 = np.zeros(q)
            delta0[0] = mu0
            starts.append((f"ratio_{ratio:g}_mu_{mu0:g}", np.r_[beta0, math.log(sigma_v0), math.log(sigma_u0), delta0]))
    return starts


def fit_stats(params: np.ndarray, restricted: dict[str, object], y: np.ndarray, x_matrix: np.ndarray, z_matrix: np.ndarray) -> dict[str, float]:
    loglik = truncnorm_uZ_loglike(params, y, x_matrix, z_matrix)
    loglik_ols = float(restricted["loglik"])
    delta_ll = loglik - loglik_ols
    lr_stat = max(0.0, 2.0 * delta_ll)
    k_beta = x_matrix.shape[1]
    sigma_v = math.exp(float(params[k_beta]))
    sigma_u = math.exp(float(params[k_beta + 1]))
    sigma2 = sigma_v**2 + sigma_u**2
    return {
        "loglik": loglik,
        "loglik_ols": loglik_ols,
        "delta_ll": delta_ll,
        "lr_stat": lr_stat,
        "p_boundary": 1.0 if lr_stat <= 1e-10 else 0.5 * float(chi2.sf(lr_stat, df=1)),
        "sigma_v": sigma_v,
        "sigma_u": sigma_u,
        "sigma_u_over_sigma_v": sigma_u / sigma_v,
        "gamma": sigma_u**2 / sigma2 if sigma2 > 0 else float("nan"),
    }


def estimate_sfa_spec(frame: pd.DataFrame, spec: SfaSpec) -> tuple[dict[str, object], pd.DataFrame]:
    y, x_matrix, frontier_terms = frontier_design(frame, spec)
    z_matrix, z_terms = inefficiency_design(frame, spec)
    restricted = ols_restricted(y, x_matrix)
    k = x_matrix.shape[1]
    q = z_matrix.shape[1]
    bounds = [(None, None)] * k + [(-12.0, 12.0), (-12.0, 12.0)] + [(-8.0, 8.0)] * q

    def objective(params: np.ndarray) -> float:
        value = truncnorm_uZ_loglike(params, y, x_matrix, z_matrix)
        if not math.isfinite(value):
            return float("inf")
        return -value

    rows: list[dict[str, object]] = []
    best = None
    for index, (start_id, start) in enumerate(formal_starts(y, x_matrix, z_matrix), start=1):
        result = minimize(
            objective,
            start,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 50000, "ftol": 1e-11, "gtol": 1e-7},
        )
        if best is None or float(result.fun) < float(best.fun):
            best = result
        stats = fit_stats(np.asarray(result.x, dtype=float), restricted, y, x_matrix, z_matrix)
        rows.append(
            {
                "model_id": spec.model_id,
                "start_index": index,
                "start_id": start_id,
                "converged": str(bool(result.success)).lower(),
                "loglik": fmt_float(stats["loglik"]),
                "gamma": fmt_float(stats["gamma"]),
                "sigma_u": fmt_float(stats["sigma_u"]),
                "optimizer_status": int(result.status),
            }
        )
    if best is None:
        raise RuntimeError("no se ejecuto el optimizador SFA")
    best_params = np.asarray(best.x, dtype=float)
    best_stats = fit_stats(best_params, restricted, y, x_matrix, z_matrix)
    best_loglik = float(best_stats["loglik"])
    start_table = pd.DataFrame(rows)
    start_table["delta_from_best_loglik"] = pd.to_numeric(start_table["loglik"], errors="coerce").map(lambda value: fmt_float(best_loglik - value))
    stable = (
        start_table["converged"].eq("true")
        & (pd.to_numeric(start_table["loglik"], errors="coerce") - best_loglik).abs().le(1e-4)
    )
    start_table["stable_near_best"] = stable.astype(str).str.lower()
    stable_count = int(stable.sum())
    decision = "TE_blocked_multistart_not_stable"
    if stable_count >= 3 and best_stats["gamma"] >= 0.01 and best_stats["sigma_u_over_sigma_v"] >= 0.10:
        decision = "requires_non_author_audit_before_any_TE"
    summary = {
        "model_id": spec.model_id,
        "rows": len(frame),
        "functional_form": spec.functional_form,
        "x_column": spec.x_column,
        "z_columns": ";".join(spec.z_columns),
        "frontier_terms": ";".join(frontier_terms),
        "inefficiency_terms": ";".join(z_terms),
        "loglik": fmt_float(best_stats["loglik"]),
        "loglik_ols": fmt_float(best_stats["loglik_ols"]),
        "delta_loglik_vs_ols": fmt_float(best_stats["delta_ll"]),
        "lr_stat": fmt_float(best_stats["lr_stat"]),
        "p_boundary": fmt_float(best_stats["p_boundary"]),
        "sigma_v": fmt_float(best_stats["sigma_v"]),
        "sigma_u": fmt_float(best_stats["sigma_u"]),
        "sigma_u_over_sigma_v": fmt_float(best_stats["sigma_u_over_sigma_v"]),
        "gamma": fmt_float(best_stats["gamma"]),
        "stable_start_count": stable_count,
        "technical_efficiency_decision": decision,
        "caveat": "diagnostico SFA reproducible; no escribe puntajes individuales ni rankings",
    }
    return summary, start_table


def estimate_sfa_suite(matrices: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    summaries: list[dict[str, object]] = []
    starts: list[pd.DataFrame] = []
    for spec in SFA_SPECS:
        summary, start_table = estimate_sfa_spec(matrices[spec.table_name], spec)
        summaries.append(summary)
        starts.append(start_table)
    return pd.DataFrame(summaries), pd.concat(starts, ignore_index=True)
