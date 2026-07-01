from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .utilidades import (
    DtaCatalog,
    clean_key,
    fmt_float,
    is_code,
    is_cusco,
    key_frame,
    quantile,
    to_number,
    yes_no_dummy,
)


YEARS = (2022, 2023, 2024)


@dataclass(frozen=True)
class YearConfig:
    year: int
    y_files: tuple[str, ...]
    master_files: tuple[str, ...]
    keys: tuple[str, ...]
    weight: str


YEAR_CONFIGS = {
    2022: YearConfig(
        2022,
        ("10_Cap400b.dta", "10_CAP400B.dta"),
        ("01_Cap100_1.dta", "01_CAP100_1.dta"),
        ("ANIO", "CCDD", "CCPP", "CCDI", "CONGLOMERADO", "NSELUA", "UA", "CODIGO"),
        "FACTOR",
    ),
    2023: YearConfig(
        2023,
        ("11_CAP400B.dta", "11_Cap400b.dta"),
        ("01_CARATULA.dta", "CARATULA.dta"),
        ("ANIO", "CCDD", "CCPP", "CCDI", "NSEGM", "ID_PROD", "UA", "CODIGO"),
        "FACTOR_PRODUCTOR",
    ),
    2024: YearConfig(
        2024,
        ("11_CAP400B.dta", "11_Cap400b.dta"),
        ("CARATULA.dta", "01_CARATULA.dta"),
        ("ANIO", "CCDD", "CCPP", "CCDI", "NSEGM", "ID_PROD", "UA", "CODIGO"),
        "FACTOR_PRODUCTOR",
    ),
}


@dataclass(frozen=True)
class FieldRule:
    source_field: str
    output_name: str
    module_files: dict[int, tuple[str, ...]]
    role: str
    transform: str
    producer_only: bool = False


FIELD_RULES = [
    FieldRule(
        "P1002B_TOTAL",
        "costo_pecuario_total_soles",
        {2022: ("17_Cap1000.dta",), 2023: ("18_CAP1000.dta",), 2024: ("18_CAP1000.dta",)},
        "X_principal",
        "numeric",
    ),
    FieldRule(
        "P1000_TOTAL",
        "costo_total_agropecuario_soles",
        {2022: ("17_Cap1000.dta",), 2023: ("18_CAP1000.dta",), 2024: ("18_CAP1000.dta",)},
        "X_sensibilidad",
        "numeric",
    ),
    FieldRule(
        "P701",
        "recibio_capacitacion",
        {2022: ("14_Cap700.dta",), 2023: ("15_CAP700.dta",), 2024: ("15_CAP700.dta",)},
        "Z_C",
        "dummy",
    ),
    FieldRule(
        "P704",
        "recibio_asistencia_tecnica",
        {2022: ("14_Cap700.dta",), 2023: ("15_CAP700.dta",), 2024: ("15_CAP700.dta",)},
        "Z_C",
        "dummy",
    ),
    FieldRule(
        "P801",
        "pertenece_asociacion",
        {2022: ("15_Cap800.dta",), 2023: ("16_CAP800.dta",), 2024: ("16_CAP800.dta",)},
        "Z_C",
        "dummy",
    ),
    FieldRule(
        "P901",
        "solicito_credito",
        {2022: ("16_Cap900.dta",), 2023: ("17_CAP900.dta",), 2024: ("17_CAP900.dta",)},
        "Z_C",
        "dummy",
    ),
    FieldRule(
        "P902",
        "obtuvo_credito",
        {2022: ("16_Cap900.dta",), 2023: ("17_CAP900.dta",), 2024: ("17_CAP900.dta",)},
        "Z_C_sensibilidad",
        "dummy",
    ),
    FieldRule(
        "P1103",
        "sexo_productor",
        {2022: ("18_Cap1100.dta",), 2023: ("19_CAP1100.dta",), 2024: ("19_CAP1100.dta",)},
        "perfil",
        "category",
        producer_only=True,
    ),
    FieldRule(
        "P1104_A",
        "edad_productor_anios",
        {2022: ("18_Cap1100.dta",), 2023: ("19_CAP1100.dta",), 2024: ("19_CAP1100.dta",)},
        "perfil",
        "numeric",
        producer_only=True,
    ),
    FieldRule(
        "P1105",
        "educacion_productor",
        {2022: ("18_Cap1100.dta",), 2023: ("19_CAP1100.dta",), 2024: ("19_CAP1100.dta",)},
        "perfil",
        "category",
        producer_only=True,
    ),
]


def cantidad_miel_kg(frame: pd.DataFrame) -> pd.Series:
    cant1 = to_number(frame["P412B_CANT_1"])
    cant2 = to_number(frame["P412B_CANT_2"])
    equi = to_number(frame["P412B_EQUI_KG"])
    cantidad = cant1 + cant2.fillna(0) / 100.0
    return cantidad * equi


def build_y_view(catalog: DtaCatalog) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    for year, config in YEAR_CONFIGS.items():
        y_source = catalog.find(year, config.y_files)
        master_source = catalog.find(year, config.master_files)
        y_cols = [*config.keys, "P411B", "P412B_CANT_1", "P412B_CANT_2", "P412B_EQUI_KG", "P412B_UM", "P412B_UMCOD"]
        master_cols = [*config.keys, config.weight, "RESFIN", "NOMBREDD"]
        # CCDD, CCPP and CCDI are already in the key list. NOMBREDD is not always
        # present, so read it only when available.
        y_raw = catalog.read_dta(y_source, y_cols)
        master_wanted = list(dict.fromkeys(master_cols))
        try:
            master_raw = catalog.read_dta(master_source, master_wanted)
        except ValueError:
            master_raw = catalog.read_dta(master_source, [col for col in master_wanted if col != "NOMBREDD"])
            master_raw["NOMBREDD"] = ""

        honey = y_raw.loc[is_code(y_raw["P411B"], 7)].copy()
        honey["produccion_miel_kg"] = cantidad_miel_kg(honey)
        honey["anio"] = year

        y_keyed = key_frame(honey, config.keys)
        master_keyed = key_frame(master_raw, config.keys)
        master_lookup = master_keyed.drop_duplicates("__merge_key").set_index("__merge_key")
        view = pd.DataFrame(
            {
                "anio": year,
                "id_unidad_candidata": y_keyed["__merge_key"],
                "ccdd": y_keyed["__merge_key"].map(master_lookup["CCDD"]) if "CCDD" in master_lookup.columns else y_keyed["CCDD"],
                "ccpp": y_keyed["__merge_key"].map(master_lookup["CCPP"]) if "CCPP" in master_lookup.columns else y_keyed["CCPP"],
                "ccdi": y_keyed["__merge_key"].map(master_lookup["CCDI"]) if "CCDI" in master_lookup.columns else y_keyed["CCDI"],
                "departamento": y_keyed["__merge_key"].map(master_lookup["NOMBREDD"]) if "NOMBREDD" in master_lookup.columns else "",
                "resfin": y_keyed["__merge_key"].map(master_lookup["RESFIN"]),
                "peso_nombre": config.weight,
                "peso": y_keyed["__merge_key"].map(master_lookup[config.weight]),
                "produccion_miel_kg": honey["produccion_miel_kg"],
                "source_y": y_source.label,
                "source_master": master_source.label,
            }
        )
        geo_cols = ["ccdd", "ccpp", "ccdi"]
        view["geo_missing"] = view[geo_cols].apply(lambda row: any(clean_key(value) == "" for value in row), axis=1)
        view["ambito_cusco"] = view["ccdd"].map(is_cusco).astype(int)
        rows.append(view)
    return pd.concat(rows, ignore_index=True)


def unique_lookup(catalog: DtaCatalog, year: int, rule: FieldRule, keys: tuple[str, ...]) -> pd.DataFrame:
    source = catalog.find(year, rule.module_files[year])
    wanted = [*keys, rule.source_field]
    if rule.producer_only:
        wanted.append("P1102")
    raw = catalog.read_dta(source, list(dict.fromkeys(wanted)))
    keyed = key_frame(raw, keys)
    keyed = keyed.loc[~keyed["__key_missing"]].copy()
    if rule.producer_only:
        keyed = keyed.loc[to_number(keyed["P1102"]).eq(1)].copy()
    duplicated = keyed["__merge_key"].duplicated(keep=False)
    if duplicated.any():
        duplicated_keys = int(duplicated.sum())
        raise ValueError(f"llave duplicada en {source.label} para {rule.source_field}: {duplicated_keys}")
    lookup = keyed.set_index("__merge_key")
    lookup["__source_label"] = source.label
    return lookup


def add_xzc(catalog: DtaCatalog, base: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    output = base.copy()
    availability_rows: list[dict[str, object]] = []
    for year, config in YEAR_CONFIGS.items():
        year_mask = output["anio"].eq(year)
        keys = output.loc[year_mask, "id_unidad_candidata"]
        for rule in FIELD_RULES:
            lookup = unique_lookup(catalog, year, rule, config.keys)
            values = keys.map(lookup[rule.source_field])
            if rule.transform == "numeric":
                output.loc[year_mask, rule.output_name] = to_number(values).to_numpy()
            elif rule.transform == "dummy":
                output.loc[year_mask, rule.output_name] = values.map(yes_no_dummy).to_numpy()
            else:
                output.loc[year_mask, rule.output_name] = values.to_numpy()
            nonmissing = values.astype("string").str.strip().replace({"": pd.NA, ".": pd.NA}).notna()
            availability_rows.append(
                {
                    "anio": year,
                    "variable": rule.output_name,
                    "campo_fuente": rule.source_field,
                    "rol": rule.role,
                    "n_muestra": int(year_mask.sum()),
                    "n_no_missing": int(nonmissing.sum()),
                    "n_missing": int(year_mask.sum() - nonmissing.sum()),
                    "source": lookup["__source_label"].iloc[0] if len(lookup) else "",
                }
            )

    output["outlier_p99_marca"] = 0
    for year, group in output.groupby("anio", sort=True):
        p99 = quantile(group["produccion_miel_kg"], 0.99)
        output.loc[group.index, "outlier_p99_marca"] = to_number(group["produccion_miel_kg"]).gt(p99).astype(int)
    return output, pd.DataFrame(availability_rows)


def build_clean_data(catalog: DtaCatalog) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    y_view = build_y_view(catalog)
    mask = (
        y_view["anio"].isin(YEARS)
        & to_number(y_view["produccion_miel_kg"]).gt(0)
        & to_number(y_view["peso"]).gt(0)
        & to_number(y_view["resfin"]).eq(1)
        & ~y_view["geo_missing"].astype(bool)
    )
    base = y_view.loc[mask].copy().reset_index(drop=True)
    base["log_produccion_miel_kg"] = np.log(to_number(base["produccion_miel_kg"]))
    base["ambito_nacional"] = 1
    base["estado"] = "base_limpia_reproducida"
    clean, availability = add_xzc(catalog, base)
    clean = clean.sort_values(["anio", "produccion_miel_kg"], ascending=[True, False]).reset_index(drop=True)
    return clean, availability, y_view


def clean_data_tables(clean: pd.DataFrame, availability: pd.DataFrame, y_view: pd.DataFrame) -> dict[str, pd.DataFrame]:
    summary = []
    for year, group in clean.groupby("anio", sort=True):
        summary.append(
            {
                "anio": int(year),
                "n": len(group),
                "n_cusco": int(to_number(group["ambito_cusco"]).eq(1).sum()),
                "produccion_total_kg": fmt_float(to_number(group["produccion_miel_kg"]).sum(), 2),
                "media_kg": fmt_float(to_number(group["produccion_miel_kg"]).mean(), 2),
                "mediana_kg": fmt_float(to_number(group["produccion_miel_kg"]).median(), 2),
            }
        )
    sample_flow = []
    for year, group in y_view.groupby("anio", sort=True):
        positive = to_number(group["produccion_miel_kg"]).gt(0)
        sample_flow.append(
            {
                "anio": int(year),
                "miel_p411b_7": len(group),
                "y_kg_positiva": int(positive.sum()),
                "geo_missing_y_positiva": int((positive & group["geo_missing"].astype(bool)).sum()),
                "filas_base_limpia": int((clean["anio"] == year).sum()),
            }
        )
    return {
        "gold_estimation_national_rows.csv": clean,
        "gold_availability_audit.csv": availability,
        "clean_data_summary.csv": pd.DataFrame(summary),
        "sample_flow.csv": pd.DataFrame(sample_flow),
    }


def add_model_fields(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    y = to_number(out["produccion_miel_kg"])
    x_principal = to_number(out["costo_pecuario_total_soles"])
    x_total = to_number(out["costo_total_agropecuario_soles"])
    out["ln_y"] = np.nan
    out.loc[y.gt(0), "ln_y"] = np.log(y.loc[y.gt(0)])
    out["ln_x_principal"] = np.nan
    out.loc[x_principal.gt(0), "ln_x_principal"] = np.log(x_principal.loc[x_principal.gt(0)])
    out["ln_x_total"] = np.nan
    out.loc[x_total.gt(0), "ln_x_total"] = np.log(x_total.loc[x_total.gt(0)])
    out["model_status"] = "matriz_modelo_reproducida"
    return out


MODEL_COLUMNS = [
    "anio",
    "id_unidad_candidata",
    "departamento",
    "ccdd",
    "ccpp",
    "ccdi",
    "ambito_cusco",
    "resfin",
    "peso_nombre",
    "peso",
    "produccion_miel_kg",
    "ln_y",
    "costo_pecuario_total_soles",
    "ln_x_principal",
    "costo_total_agropecuario_soles",
    "ln_x_total",
    "recibio_capacitacion",
    "recibio_asistencia_tecnica",
    "pertenece_asociacion",
    "solicito_credito",
    "obtuvo_credito",
    "sexo_productor",
    "edad_productor_anios",
    "educacion_productor",
    "outlier_p99_marca",
    "model_sample",
    "model_status",
]


def select_model_columns(frame: pd.DataFrame, sample_name: str) -> pd.DataFrame:
    out = frame.copy()
    out["model_sample"] = sample_name
    for column in MODEL_COLUMNS:
        if column not in out.columns:
            out[column] = ""
    return out[MODEL_COLUMNS].copy()


def year_counts(frame: pd.DataFrame) -> str:
    if frame.empty:
        return ""
    counts = to_number(frame["anio"]).astype("Int64").value_counts().sort_index()
    return ";".join(f"{int(year)}={int(count)}" for year, count in counts.items())


def build_model_matrices(clean: pd.DataFrame) -> dict[str, pd.DataFrame]:
    enriched = add_model_fields(clean)
    y_positive = to_number(enriched["produccion_miel_kg"]).gt(0)
    x_principal_positive = to_number(enriched["costo_pecuario_total_soles"]).gt(0)
    x_total_positive = to_number(enriched["costo_total_agropecuario_soles"]).gt(0)
    cusco = to_number(enriched["ambito_cusco"]).eq(1)
    not_outlier = ~to_number(enriched["outlier_p99_marca"]).fillna(0).eq(1)

    main = select_model_columns(enriched.loc[y_positive & x_principal_positive], "principal_nacional_x_pecuario")
    x_total = select_model_columns(enriched.loc[y_positive & x_total_positive], "sensibilidad_nacional_x_total")
    cusco_main = select_model_columns(enriched.loc[y_positive & x_principal_positive & cusco], "filtro_cusco_x_pecuario")
    cusco_total = select_model_columns(enriched.loc[y_positive & x_total_positive & cusco], "filtro_cusco_x_total")
    no_outlier = select_model_columns(enriched.loc[y_positive & x_principal_positive & not_outlier], "sensibilidad_sin_extremos_p99")

    sample_audit = pd.DataFrame(
        [
            sample_row("gold_national_all", enriched, "contexto"),
            sample_row("principal_nacional_x_pecuario", main, "principal"),
            sample_row("sensibilidad_nacional_x_total", x_total, "sensibilidad"),
            sample_row("filtro_cusco_x_pecuario", cusco_main, "filtro"),
            sample_row("filtro_cusco_x_total", cusco_total, "filtro"),
            sample_row("sensibilidad_sin_extremos_p99", no_outlier, "sensibilidad"),
        ]
    )
    variable_roles = pd.DataFrame(
        [
            ("ln_y", "Y", "principal"),
            ("ln_x_principal", "X", "principal"),
            ("ln_x_total", "X", "sensibilidad"),
            ("anio", "control_temporal", "principal"),
            ("peso", "ponderador", "descriptivo"),
            ("ambito_cusco", "filtro", "submuestra"),
            ("outlier_p99_marca", "diagnostico", "sensibilidad"),
            ("recibio_capacitacion", "Z_C", "condicion observable"),
            ("recibio_asistencia_tecnica", "Z_C", "condicion observable"),
            ("pertenece_asociacion", "Z_C", "condicion observable"),
            ("solicito_credito", "Z_C", "condicion observable"),
        ],
        columns=["variable", "rol", "uso"],
    )
    return {
        "model_matrix_main.csv": main,
        "model_matrix_x_total_sensitivity.csv": x_total,
        "model_matrix_cusco_filter.csv": cusco_main,
        "model_matrix_cusco_x_total_filter.csv": cusco_total,
        "model_matrix_main_without_p99_outlier.csv": no_outlier,
        "sample_audit.csv": sample_audit,
        "variable_roles.csv": variable_roles,
    }


def sample_row(name: str, frame: pd.DataFrame, status: str) -> dict[str, object]:
    return {
        "sample_id": name,
        "rows": len(frame),
        "year_counts": year_counts(frame),
        "cusco_rows": int(to_number(frame.get("ambito_cusco", pd.Series(dtype=str))).eq(1).sum()) if len(frame) else 0,
        "outlier_p99_rows": int(to_number(frame.get("outlier_p99_marca", pd.Series(dtype=str))).fillna(0).eq(1).sum()) if len(frame) else 0,
        "status": status,
    }


def validate_clean_and_matrices(clean: pd.DataFrame, matrices: dict[str, pd.DataFrame]) -> list[str]:
    errors: list[str] = []
    expected_years = {2022: 121, 2023: 189, 2024: 205}
    observed_years = {int(k): int(v) for k, v in clean.groupby("anio").size().to_dict().items()}
    if observed_years != expected_years:
        errors.append(f"conteos por anio esperados={expected_years}, observados={observed_years}")
    if len(clean) != 515:
        errors.append(f"base limpia debe tener 515 filas, observadas={len(clean)}")
    if int(to_number(clean["ambito_cusco"]).eq(1).sum()) != 85:
        errors.append("Cusco debe tener 85 filas en la base limpia")
    expected_matrices = {
        "model_matrix_main.csv": 493,
        "model_matrix_x_total_sensitivity.csv": 513,
        "model_matrix_cusco_filter.csv": 84,
        "model_matrix_cusco_x_total_filter.csv": 85,
        "model_matrix_main_without_p99_outlier.csv": 487,
    }
    for name, expected in expected_matrices.items():
        observed = len(matrices[name])
        if observed != expected:
            errors.append(f"{name}: filas esperadas={expected}, observadas={observed}")
    return errors
