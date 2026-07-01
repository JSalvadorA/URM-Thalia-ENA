from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from talia_ena_repro.datos import build_model_matrices, validate_clean_and_matrices
from talia_ena_repro.utilidades import (
    escribir_frame,
    escribir_json,
    listar_archivos_salida,
    resolver_raiz_salida,
    validar_id_corrida,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepara matrices de estimacion desde la base limpia reproducida.")
    parser.add_argument("--id-corrida", required=True)
    parser.add_argument("--raiz-salida", default="")
    args = parser.parse_args()

    run_id = validar_id_corrida(args.id_corrida)
    run_root = resolver_raiz_salida(args.raiz_salida, run_id)
    source = run_root / "01_datos_limpios" / "gold_estimation_national_rows.csv"
    if not source.is_file():
        raise SystemExit(f"falta ejecutar 01_construir_datos_limpios: {source}")
    clean = pd.read_csv(source, dtype=str, keep_default_na=False)

    out = run_root / "02_matrices_estimacion"
    out.mkdir(parents=True, exist_ok=True)
    matrices = build_model_matrices(clean)
    errors = validate_clean_and_matrices(clean, matrices)
    if errors:
        raise SystemExit("fallo validacion de matrices: " + "; ".join(errors))
    for name, frame in matrices.items():
        escribir_frame(out / name, frame)

    matrix_rows = {
        "main": len(matrices["model_matrix_main.csv"]),
        "x_total": len(matrices["model_matrix_x_total_sensitivity.csv"]),
        "cusco": len(matrices["model_matrix_cusco_filter.csv"]),
        "cusco_x_total": len(matrices["model_matrix_cusco_x_total_filter.csv"]),
        "without_p99": len(matrices["model_matrix_main_without_p99_outlier.csv"]),
    }
    escribir_json(
        out / "manifest.json",
        {
            "run_id": run_id,
            "stage": "02_preparar_matrices_estimacion",
            "status": "PASS",
            "matrix_rows": matrix_rows,
            "output_files": listar_archivos_salida(out, ROOT),
        },
    )
    print(f"PASS 02_preparar_matrices_estimacion {matrix_rows}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
