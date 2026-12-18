"""Modul pemuatan dataset Excel (2 skala) dan ekspor CSV bersih."""

from pathlib import Path
from typing import Dict, List

import pandas as pd

from src.config import ProjectConfig, ScaleConfig


class DatasetLoader:
    """Bertanggung jawab membaca sheet Excel mentah dan mengekspor salinan CSV bersih."""

    def __init__(self, config: ProjectConfig) -> None:
        self.config = config

    def load_scale(self, scale: ScaleConfig) -> pd.DataFrame:
        """Membaca satu sheet skala dari workbook Excel mentah."""
        if not self.config.raw_excel_path.exists():
            raise FileNotFoundError(
                f"File Excel mentah tidak ditemukan di: {self.config.raw_excel_path}"
            )
        df = pd.read_excel(self.config.raw_excel_path, sheet_name=scale.sheet_name)
        return df

    def load_all_scales(self) -> Dict[str, pd.DataFrame]:
        """Memuat seluruh sheet skala yang terdaftar di konfigurasi."""
        datasets: Dict[str, pd.DataFrame] = {}
        for scale in self.config.scales:
            datasets[scale.key] = self.load_scale(scale)
        return datasets

    def to_long_format(self, datasets: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        """Mengubah dataset wide-format (2 skala) menjadi long-format terpadu untuk EDA & visualisasi."""
        frames: List[pd.DataFrame] = []
        for scale in self.config.scales:
            df = datasets[scale.key]
            melted = df.melt(
                id_vars=["Run"],
                value_vars=list(self.config.method_columns),
                var_name="Method_Column",
                value_name="Execution_Time_ms",
            )
            melted["Scale_Key"] = scale.key
            melted["Scale_Label"] = scale.label
            melted["Scale_Short"] = scale.short_label
            melted["N_Elements"] = scale.n_elements
            melted["Method_Label"] = melted["Method_Column"].map(self.config.method_labels)
            melted["Method_Short"] = melted["Method_Column"].map(self.config.method_short_labels)
            frames.append(melted)
        return pd.concat(frames, ignore_index=True)

    def export_clean_csvs(self, datasets: Dict[str, pd.DataFrame]) -> List[Path]:
        """Mengekspor tiap dataset skala dan versi long-format ke folder data/processed/."""
        self.config.ensure_directories()
        exported_paths: List[Path] = []

        for scale in self.config.scales:
            out_path = self.config.processed_dir / scale.clean_csv_name
            datasets[scale.key].to_csv(out_path, index=False)
            exported_paths.append(out_path)

        long_df = self.to_long_format(datasets)
        long_path = self.config.processed_dir / "combined_long_clean.csv"
        long_df.to_csv(long_path, index=False)
        exported_paths.append(long_path)

        return exported_paths
