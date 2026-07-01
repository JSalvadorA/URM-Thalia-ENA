from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from talia_ena_repro.estimacion import estimate_ols_suite, estimate_sfa_suite
from talia_ena_repro.utilidades import (
    escribir_frame,
    escribir_json,
    listar_archivos_salida,
    resolver_raiz_salida,
    validar_id_corrida,
)


MATRIX_FILES = [
    "model_matrix_main.csv",
    "model_matrix_x_total_sensitivity.csv",
    "model_matrix_cusco_filter.csv",
    "model_matrix_cusco_x_total_filter.csv",
    "model_matrix_main_without_p99_outlier.csv",
]


def main() -> int:
    parser = argparse.ArgumentParser(description="Ejecuta OLS diagnostico y diagnosticos SFA reproducibles.")
    parser.add_argument("--id-corrida", required=True)
    parser.add_argument("--raiz-salida", default="")
    parser.add_argument("--omitir-sfa", action="store_true")
    args = parser.parse_args()

    run_id = validar_id_corrida(args.id_corrida)
    run_root = resolver_raiz_salida(args.raiz_salida, run_id)
    matrix_root = run_root / "02_matrices_estimacion"
    matrices = {}
    for name in MATRIX_FILES:
        path = matrix_root / name
        if not path.is_file():
            raise SystemExit(f"falta matriz requerida: {path}")
        matrices[name] = pd.read_csv(path, dtype=str, keep_default_na=False)

    out = run_root / "03_estimaciones"
    out.mkdir(parents=True, exist_ok=True)
    ols_coefficients, ols_summary = estimate_ols_suite(matrices)
    escribir_frame(out / "ols_coefficients.csv", ols_coefficients)
    escribir_frame(out / "ols_model_summary.csv", ols_summary)

    if args.omitir_sfa:
        sfa_summary = pd.DataFrame(
            [{"model_id": "not_run", "technical_efficiency_decision": "not_evaluated_in_this_run"}]
        )
        sfa_starts = pd.DataFrame()
    else:
        sfa_summary, sfa_starts = estimate_sfa_suite(matrices)
    escribir_frame(out / "sfa_diagnostic_summary.csv", sfa_summary)
    escribir_frame(out / "sfa_start_diagnostics.csv", sfa_starts)

    te_status = "not_run"
    if not args.omitir_sfa:
        blocked = sfa_summary["technical_efficiency_decision"].astype(str).str.startswith("TE_blocked").all()
        te_status = "blocked" if blocked else "requires_audit"
    escribir_json(
        out / "manifest.json",
        {
            "run_id": run_id,
            "stage": "03_ejecutar_estimaciones",
            "status": "PASS",
            "ols_models": len(ols_summary),
            "sfa_models": 0 if args.omitir_sfa else len(sfa_summary),
            "technical_efficiency_status": te_status,
            "no_individual_efficiency_scores": True,
            "output_files": listar_archivos_salida(out, ROOT),
        },
    )
    print(f"PASS 03_ejecutar_estimaciones ols={len(ols_summary)} sfa={0 if args.omitir_sfa else len(sfa_summary)} TE={te_status}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
