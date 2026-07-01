from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from talia_ena_repro.utilidades import (
    escribir_csv,
    escribir_frame,
    escribir_json,
    fmt_float,
    listar_archivos_salida,
    resolver_raiz_salida,
    sha256_archivo,
    to_number,
    validar_id_corrida,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Construye tablas reproducibles de resultados para el Capitulo IV.")
    parser.add_argument("--id-corrida", required=True)
    parser.add_argument("--raiz-salida", default="")
    args = parser.parse_args()

    run_id = validar_id_corrida(args.id_corrida)
    run_root = resolver_raiz_salida(args.raiz_salida, run_id)
    clean_path = run_root / "01_datos_limpios" / "gold_estimation_national_rows.csv"
    sample_path = run_root / "02_matrices_estimacion" / "sample_audit.csv"
    ols_path = run_root / "03_estimaciones" / "ols_model_summary.csv"
    sfa_path = run_root / "03_estimaciones" / "sfa_diagnostic_summary.csv"
    for path in [clean_path, sample_path, ols_path, sfa_path]:
        if not path.is_file():
            raise SystemExit(f"falta salida previa: {path}")

    gold = pd.read_csv(clean_path, dtype=str, keep_default_na=False)
    sample = pd.read_csv(sample_path, dtype=str, keep_default_na=False)
    ols = pd.read_csv(ols_path, dtype=str, keep_default_na=False)
    sfa = pd.read_csv(sfa_path, dtype=str, keep_default_na=False)

    out = run_root / "04_tablas_resultados"
    tables_dir = out / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    gold["anio_num"] = to_number(gold["anio"])
    gold["y"] = to_number(gold["produccion_miel_kg"])
    gold["x_principal"] = to_number(gold["costo_pecuario_total_soles"])
    gold["x_total"] = to_number(gold["costo_total_agropecuario_soles"])

    table_1 = []
    for year, group in gold.groupby("anio_num", sort=True):
        table_1.append(
            {
                "anio": int(year),
                "n": len(group),
                "produccion_total_kg": fmt_float(group["y"].sum(), 2),
                "media_kg": fmt_float(group["y"].mean(), 2),
                "mediana_kg": fmt_float(group["y"].median(), 2),
                "cusco_n": int(to_number(group["ambito_cusco"]).eq(1).sum()),
            }
        )
    escribir_csv(tables_dir / "tabla_4_1_muestra_produccion_reproducible.csv", table_1, ["anio", "n", "produccion_total_kg", "media_kg", "mediana_kg", "cusco_n"])

    continuous = []
    for variable, label in [
        ("y", "produccion_miel_kg"),
        ("x_principal", "costo_pecuario_total_soles"),
        ("x_total", "costo_total_agropecuario_soles"),
    ]:
        values = gold[variable].dropna()
        continuous.append(
            {
                "variable": label,
                "n": int(values.count()),
                "media": fmt_float(values.mean(), 2),
                "mediana": fmt_float(values.median(), 2),
                "p95": fmt_float(values.quantile(0.95), 2),
                "maximo": fmt_float(values.max(), 2),
            }
        )
    escribir_csv(tables_dir / "tabla_4_2_descriptivos_continuos_reproducible.csv", continuous, ["variable", "n", "media", "mediana", "p95", "maximo"])
    escribir_frame(tables_dir / "tabla_4_4_ols_diagnostico_reproducible.csv", ols)
    escribir_frame(tables_dir / "tabla_4_5_sfa_diagnostico_reproducible.csv", sfa)
    escribir_frame(tables_dir / "tabla_muestra_modelos_reproducible.csv", sample)

    asset_rows = []
    for path in sorted(tables_dir.glob("*.csv")):
        asset_rows.append(
            {
                "asset_id": path.stem.upper(),
                "asset_type": "table_csv_reproducible",
                "filename": path.name,
                "sha256": sha256_archivo(path),
                "allowed_use": "revision_y_trazabilidad_del_Capitulo_IV",
            }
        )
    escribir_csv(out / "cap4_assets_manifest_reproducible.csv", asset_rows, ["asset_id", "asset_type", "filename", "sha256", "allowed_use"])
    escribir_json(
        out / "manifest.json",
        {
            "run_id": run_id,
            "stage": "04_construir_tablas_resultados",
            "status": "PASS",
            "asset_count": len(asset_rows),
            "output_files": listar_archivos_salida(out, ROOT),
        },
    )
    print(f"PASS 04_construir_tablas_resultados assets={len(asset_rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
