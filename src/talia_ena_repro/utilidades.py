from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import shutil
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import pandas as pd
import pyreadstat


RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]+$")


def raiz_proyecto() -> Path:
    return Path(__file__).resolve().parents[2]


def validar_id_corrida(run_id: str) -> str:
    value = run_id.strip()
    if not RUN_ID_PATTERN.fullmatch(value):
        raise SystemExit("id-corrida invalido: use solo letras, numeros, guion o guion bajo")
    return value


def resolver_raiz_datos(path_arg: str) -> Path:
    path = Path(path_arg)
    if not path.is_absolute():
        path = raiz_proyecto() / path
    path = path.resolve()
    if not path.is_dir():
        raise SystemExit(f"no se encontro la carpeta de datos: {path}")
    return path


def resolver_raiz_salida(path_arg: str | None, run_id: str) -> Path:
    if path_arg:
        base = Path(path_arg)
        if not base.is_absolute():
            base = raiz_proyecto() / base
    else:
        base = raiz_proyecto() / "outputs"
    out = (base / validar_id_corrida(run_id)).resolve()
    out.mkdir(parents=True, exist_ok=True)
    return out


def ruta_relativa(path: Path, base: Path | None = None) -> str:
    base = (base or raiz_proyecto()).resolve()
    try:
        return path.resolve().relative_to(base).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def sha256_archivo(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def escribir_csv(path: Path, rows: Iterable[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def escribir_frame(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8", lineterminator="\n", quoting=csv.QUOTE_MINIMAL)


def escribir_json(path: Path, payload: dict[str, object]) -> None:
    payload = dict(payload)
    payload.setdefault(
        "created_at_utc",
        datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def listar_archivos_salida(path: Path, base: Path | None = None) -> list[dict[str, object]]:
    root = base or raiz_proyecto()
    rows: list[dict[str, object]] = []
    for item in sorted(p for p in path.rglob("*") if p.is_file()):
        rows.append(
            {
                "path": ruta_relativa(item, root),
                "size_bytes": item.stat().st_size,
                "sha256": sha256_archivo(item),
            }
        )
    return rows


def to_number(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def clean_key(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    text = str(value).strip()
    if text.lower() in {"", "nan", "none", "."}:
        return ""
    try:
        numeric = float(text)
    except ValueError:
        return text
    if math.isnan(numeric):
        return ""
    if numeric.is_integer():
        return str(int(numeric))
    return text


def key_frame(df: pd.DataFrame, keys: tuple[str, ...]) -> pd.DataFrame:
    out = df.copy()
    key_cols = []
    for key in keys:
        col = f"__key_{key}"
        out[col] = out[key].map(clean_key)
        key_cols.append(col)
    out["__merge_key"] = out[key_cols].agg("|".join, axis=1)
    out["__key_missing"] = out[key_cols].eq("").any(axis=1)
    return out


def is_code(series: pd.Series, code: float) -> pd.Series:
    return to_number(series).eq(code)


def is_cusco(value: object) -> bool:
    text = clean_key(value)
    if not text:
        return False
    try:
        return int(float(text)) == 8
    except ValueError:
        return text.upper() == "CUSCO"


def yes_no_dummy(value: object) -> object:
    numeric = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    if pd.isna(numeric):
        return ""
    if int(numeric) == 1:
        return 1
    if int(numeric) == 2:
        return 0
    return ""


def quantile(series: pd.Series, q: float) -> float:
    clean = to_number(series).dropna()
    if clean.empty:
        return float("nan")
    return float(clean.quantile(q))


def fmt_float(value: object, digits: int = 8) -> str:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return ""
    if math.isnan(numeric) or math.isinf(numeric):
        return ""
    if numeric != 0 and abs(numeric) < 10 ** (-digits):
        return f"{numeric:.6g}"
    return f"{numeric:.{digits}f}".rstrip("0").rstrip(".") or "0"


@dataclass(frozen=True)
class DtaSource:
    path: Path
    member: str = ""
    display_path: str = ""

    @property
    def label(self) -> str:
        visible_path = self.display_path or self.path.as_posix()
        if self.member:
            return f"{visible_path}::{self.member}"
        return visible_path


class DtaCatalog:
    def __init__(self, data_root: Path, cache_root: Path):
        self.data_root = data_root.resolve()
        self.cache_root = cache_root.resolve()
        self.cache_root.mkdir(parents=True, exist_ok=True)
        self._dta_files = sorted(self.data_root.rglob("*.dta"))
        self._zip_files = sorted(self.data_root.rglob("*.zip"))
        self._zip_index: list[tuple[Path, str]] | None = None

    def manifest_rows(self) -> list[dict[str, object]]:
        rows: list[dict[str, object]] = []
        for path in sorted(p for p in self.data_root.rglob("*") if p.is_file()):
            rows.append(
                {
                    "source_path": ruta_relativa(path, self.data_root),
                    "extension": path.suffix.lower(),
                    "size_bytes": path.stat().st_size,
                    "sha256": sha256_archivo(path),
                }
            )
        return rows

    def _build_zip_index(self) -> list[tuple[Path, str]]:
        if self._zip_index is not None:
            return self._zip_index
        rows: list[tuple[Path, str]] = []
        for zip_path in self._zip_files:
            try:
                with zipfile.ZipFile(zip_path, "r") as zf:
                    for member in zf.namelist():
                        if member.lower().endswith(".dta"):
                            rows.append((zip_path, member))
            except zipfile.BadZipFile:
                continue
        self._zip_index = rows
        return rows

    def find(self, year: int, basenames: Iterable[str]) -> DtaSource:
        names = {name.lower() for name in basenames}
        year_token = str(year)

        zip_hits = [
            (zip_path, member)
            for zip_path, member in self._build_zip_index()
            if Path(member).name.lower() in names and year_token in zip_path.relative_to(self.data_root).as_posix()
        ]
        if zip_hits:
            zip_path, member = sorted(zip_hits, key=lambda pair: len(pair[1]))[0]
            return DtaSource(
                zip_path,
                member,
                zip_path.relative_to(self.data_root).as_posix(),
            )

        direct = [
            path
            for path in self._dta_files
            if path.name.lower() in names and year_token in path.relative_to(self.data_root).as_posix()
        ]
        if direct:
            path = sorted(direct, key=lambda p: len(p.as_posix()))[0]
            return DtaSource(path, display_path=path.relative_to(self.data_root).as_posix())

        any_zip = [
            (zip_path, member)
            for zip_path, member in self._build_zip_index()
            if Path(member).name.lower() in names
        ]
        if len(any_zip) == 1:
            zip_path, member = any_zip[0]
            return DtaSource(
                zip_path,
                member,
                zip_path.relative_to(self.data_root).as_posix(),
            )

        any_direct = [path for path in self._dta_files if path.name.lower() in names]
        if len(any_direct) == 1:
            path = any_direct[0]
            return DtaSource(path, display_path=path.relative_to(self.data_root).as_posix())

        raise FileNotFoundError(f"no se encontro DTA para {year}: {', '.join(sorted(names))}")

    def _extract_member(self, source: DtaSource) -> Path:
        target = self.cache_root / source.path.stem / Path(source.member).name
        if target.is_file():
            return target
        target.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(source.path, "r") as zf, zf.open(source.member) as src, target.open("wb") as dst:
            shutil.copyfileobj(src, dst)
        return target

    def read_dta(self, source: DtaSource, columns: Iterable[str] | None = None) -> pd.DataFrame:
        actual_path = self._extract_member(source) if source.member else source.path
        if columns is None:
            frame, _meta = pyreadstat.read_dta(str(actual_path), apply_value_formats=False)
            return frame
        _empty, meta = pyreadstat.read_dta(str(actual_path), metadataonly=True)
        present = [column for column in columns if column in meta.column_names]
        missing = [column for column in columns if column not in meta.column_names]
        if missing:
            raise ValueError(f"{source.label} no contiene columnas: {', '.join(missing)}")
        frame, _meta = pyreadstat.read_dta(str(actual_path), usecols=present, apply_value_formats=False)
        return frame


def temp_cache(base: Path) -> Path:
    cache = base / "_dta_cache"
    cache.mkdir(parents=True, exist_ok=True)
    return cache
