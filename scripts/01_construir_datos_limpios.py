from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from talia_ena_repro.datos import build_clean_data, clean_data_tables
from talia_ena_repro.utilidades import (
    DtaCatalog,
    escribir_csv,
    escribir_frame,
    escribir_json,
    listar_archivos_salida,
    resolver_raiz_datos,
    resolver_raiz_salida,
    temp_cache,
    validar_id_corrida,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Construye la base limpia desde los datos originales de encuesta.")
    parser.add_argument("--raiz-datos", required=True, help="Carpeta local con ZIP originales o DTA extraidos.")
    parser.add_argument("--id-corrida", required=True)
    parser.add_argument("--raiz-salida", default="")
    args = parser.parse_args()

    run_id = validar_id_corrida(args.id_corrida)
    data_root = resolver_raiz_datos(args.raiz_datos)
    run_root = resolver_raiz_salida(args.raiz_salida, run_id)
    out = run_root / "01_datos_limpios"
    out.mkdir(parents=True, exist_ok=True)

    catalog = DtaCatalog(data_root, temp_cache(run_root))
    manifest_rows = catalog.manifest_rows()
    escribir_csv(
        out / "source_manifest_rebuilt.csv",
        manifest_rows,
        ["source_path", "extension", "size_bytes", "sha256"],
    )

    clean, availability, y_view = build_clean_data(catalog)
    tables = clean_data_tables(clean, availability, y_view)
    for name, frame in tables.items():
        escribir_frame(out / name, frame)

    summary = {
        "source_files": len(manifest_rows),
        "clean_rows": len(clean),
        "cusco_rows": int(clean["ambito_cusco"].astype(int).sum()),
        "years": sorted(int(year) for year in clean["anio"].unique()),
    }
    escribir_json(
        out / "manifest.json",
        {
            "run_id": run_id,
            "stage": "01_construir_datos_limpios",
            "status": "PASS",
            "summary": summary,
            "input_policy": "datos originales fuera de Git; ZIP o DTA extraidos",
            "output_files": listar_archivos_salida(out, ROOT),
        },
    )
    print(f"PASS 01_construir_datos_limpios rows={len(clean)} cusco={summary['cusco_rows']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
