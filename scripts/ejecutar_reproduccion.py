from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SCRIPT_ORDER = [
    "01_construir_datos_limpios.py",
    "02_preparar_matrices_estimacion.py",
    "03_ejecutar_estimaciones.py",
    "04_construir_tablas_resultados.py",
]


def run_step(script_name: str, run_id: str, data_root: str, output_root: str, skip_sfa: bool) -> dict[str, object]:
    command = [sys.executable, str(ROOT / "scripts" / script_name), "--id-corrida", run_id]
    if script_name == "01_construir_datos_limpios.py":
        command += ["--raiz-datos", data_root]
    if output_root:
        command += ["--raiz-salida", output_root]
    if script_name == "03_ejecutar_estimaciones.py" and skip_sfa:
        command.append("--omitir-sfa")
    start = time.perf_counter()
    proc = subprocess.run(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
    return {
        "script": script_name,
        "status": "PASS" if proc.returncode == 0 else "FAIL",
        "exit_code": proc.returncode,
        "duration_seconds": round(time.perf_counter() - start, 3),
        "stdout_tail": " | ".join(proc.stdout.splitlines()[-3:])[:800],
        "stderr_tail": " | ".join(proc.stderr.splitlines()[-3:])[:800],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Ejecuta de punta a punta la reproduccion de datos y estimaciones.")
    parser.add_argument("--raiz-datos", required=True, help="Carpeta local con ZIP originales o DTA extraidos.")
    parser.add_argument("--id-corrida", required=True)
    parser.add_argument("--raiz-salida", default="")
    parser.add_argument("--omitir-sfa", action="store_true")
    args = parser.parse_args()

    rows = []
    for script_name in SCRIPT_ORDER:
        row = run_step(script_name, args.id_corrida, args.raiz_datos, args.raiz_salida, args.omitir_sfa)
        rows.append(row)
        print(f"{row['status']} {script_name}")
        if row["status"] != "PASS":
            print(row["stderr_tail"])
            break

    output_base = Path(args.raiz_salida) if args.raiz_salida else ROOT / "outputs"
    if not output_base.is_absolute():
        output_base = ROOT / output_base
    run_root = output_base / args.id_corrida
    run_root.mkdir(parents=True, exist_ok=True)
    status = "PASS" if len(rows) == len(SCRIPT_ORDER) and all(row["status"] == "PASS" for row in rows) else "FAIL"
    (run_root / "manifest.json").write_text(
        json.dumps(
            {
                "run_id": args.id_corrida,
                "status": status,
                "scripts": rows,
                "skip_sfa": bool(args.omitir_sfa),
                "no_data_write": True,
                "no_word": True,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"{status} ejecutar_reproduccion")
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
