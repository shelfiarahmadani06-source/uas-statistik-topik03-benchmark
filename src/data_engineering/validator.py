"""Modul validasi integritas struktur data benchmark (Tugas Anggota 1)."""

from typing import Dict, List

import pandas as pd

from src.config import ProjectConfig, ScaleConfig
from src.models.results import ValidationReport


class DataValidator:
    """Memverifikasi kelengkapan kolom, jumlah pengulangan (n=30), null, duplikasi, dan tipe numerik."""

    def __init__(self, config: ProjectConfig) -> None:
        self.config = config

    def validate(self, df: pd.DataFrame, scale: ScaleConfig) -> ValidationReport:
        """Menjalankan seluruh aturan validasi data pada satu skala."""
        required_cols = ["Run", *self.config.method_columns]
        columns_present = list(df.columns)
        notes: List[str] = []

        missing_cols = [c for c in required_cols if c not in columns_present]
        if missing_cols:
            notes.append(f"Kolom wajib hilang: {missing_cols}")

        row_count = int(len(df))
        if row_count < self.config.expected_runs:
            notes.append(
                f"Jumlah pengulangan ({row_count}) kurang dari standar minimal ({self.config.expected_runs})."
            )

        missing_values = {col: int(df[col].isna().sum()) for col in required_cols if col in df.columns}
        total_nulls = sum(missing_values.values())
        if total_nulls > 0:
            notes.append(f"Ditemukan {total_nulls} missing value pada dataset.")

        duplicate_runs = int(df["Run"].duplicated().sum()) if "Run" in df.columns else 0
        if duplicate_runs > 0:
            notes.append(f"Ditemukan {duplicate_runs} nomor Run duplikat.")

        numeric_dtypes_valid = all(
            pd.api.types.is_numeric_dtype(df[col])
            for col in required_cols
            if col in df.columns
        )
        if not numeric_dtypes_valid:
            notes.append("Terdapat kolom non-numerik pada data waktu eksekusi.")

        non_positive_values: Dict[str, int] = {}
        for col in self.config.method_columns:
            if col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
                non_positive_values[col] = int((df[col] <= 0).sum())
                if non_positive_values[col] > 0:
                    notes.append(f"Kolom {col} mengandung nilai <= 0 ms.")

        is_valid = (
            not missing_cols
            and row_count >= self.config.expected_runs
            and total_nulls == 0
            and duplicate_runs == 0
            and numeric_dtypes_valid
            and sum(non_positive_values.values()) == 0
        )

        if is_valid:
            notes.append(
                f"Validasi lulus penuh: {row_count} pengulangan unik, 0 missing value, seluruh nilai > 0 ms."
            )

        return ValidationReport(
            scale_key=scale.key,
            scale_label=scale.label,
            row_count=row_count,
            expected_rows=self.config.expected_runs,
            columns_present=columns_present,
            missing_values=missing_values,
            duplicate_runs=duplicate_runs,
            non_positive_values=non_positive_values,
            numeric_dtypes_valid=numeric_dtypes_valid,
            is_valid=is_valid,
            notes=notes,
        )
