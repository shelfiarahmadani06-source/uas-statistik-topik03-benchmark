"""Konfigurasi terpusat untuk Proyek UAS Statistik — Topik 03 (2 Skala Input)."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class TeamMember:
    """Representasi identitas dan peran anggota kelompok."""
    nomor: int
    nama: str
    nim: str
    peran: str
    fokus_tugas: str

    @property
    def label_excel(self) -> str:
        return f"{self.nama} - {self.nim}"


@dataclass(frozen=True)
class ScaleConfig:
    """Konfigurasi tiap skenario ukuran input (skala benchmark)."""
    key: str
    label: str
    short_label: str
    sheet_name: str
    n_elements: int
    clean_csv_name: str


@dataclass(frozen=True)
class ProjectConfig:
    """Konfigurasi utama jalur file, parameter statistik, dan metadata proyek."""
    base_dir: Path = field(default_factory=lambda: Path(__file__).resolve().parent.parent)
    raw_excel_filename: str = "Topik03_Numerik_Python_2Skala_Mahasiswa.xlsx"
    filled_excel_filename: str = "Topik03_Numerik_Python_2Skala_TERISI.xlsx"
    worksheet_name: str = "Lembar_Kerja_4_Orang"

    alpha: float = 0.05
    confidence_level: float = 0.95
    expected_runs: int = 30
    random_seed: int = 42
    warmup_runs: int = 3

    method_columns: Tuple[str, ...] = (
        "For_Loop_ms",
        "List_Comprehension_ms",
        "NumPy_Vectorized_ms",
    )
    method_labels: Dict[str, str] = field(
        default_factory=lambda: {
            "For_Loop_ms": "For-Loop Native",
            "List_Comprehension_ms": "List Comprehension",
            "NumPy_Vectorized_ms": "NumPy Vectorized",
        }
    )
    method_short_labels: Dict[str, str] = field(
        default_factory=lambda: {
            "For_Loop_ms": "For-Loop",
            "List_Comprehension_ms": "List Comp",
            "NumPy_Vectorized_ms": "NumPy",
        }
    )

    scales: Tuple[ScaleConfig, ...] = (
        ScaleConfig(
            key="skala1_100k",
            label="Skala 1 (N = 100.000)",
            short_label="N = 100.000",
            sheet_name="Data_Skala1_100k",
            n_elements=100_000,
            clean_csv_name="skala1_100k_clean.csv",
        ),
        ScaleConfig(
            key="skala2_1m",
            label="Skala 2 (N = 1.000.000)",
            short_label="N = 1.000.000",
            sheet_name="Data_Skala2_1M",
            n_elements=1_000_000,
            clean_csv_name="skala2_1m_clean.csv",
        ),
    )

    team_members: Tuple[TeamMember, ...] = (
        TeamMember(
            nomor=1,
            nama="Shelfia Rahmadani",
            nim="12550120335",
            peran="Benchmark & Data Engineer",
            fokus_tugas="Validasi protokol benchmark & struktur data",
        ),
        TeamMember(
            nomor=2,
            nama="Dian Fajar",
            nim="12550111178",
            peran="Statistical Analyst",
            fokus_tugas="Uji asumsi (Shapiro-Wilk/Levene) & ANOVA/Kruskal-Wallis/Pairwise",
        ),
        TeamMember(
            nomor=3,
            nama="M. Musthofa Masyhur",
            nim="12550111055",
            peran="Technical Writer & Interpreter",
            fokus_tugas="Interpretasi praktis, effect size, & penyusunan laporan ilmiah",
        ),
        TeamMember(
            nomor=4,
            nama="M. Hasnul Abdy Irman",
            nim="12550111175",
            peran="EDA, Viz & Reproducibility",
            fokus_tugas="Statistik deskriptif, outlier/boxplot, 95% CI, & uji konsistensi 2 skala",
        ),
    )

    @property
    def raw_excel_path(self) -> Path:
        return self.base_dir / "data" / "raw" / self.raw_excel_filename

    @property
    def processed_dir(self) -> Path:
        return self.base_dir / "data" / "processed"

    @property
    def figures_dir(self) -> Path:
        return self.base_dir / "outputs" / "figures"

    @property
    def reports_dir(self) -> Path:
        return self.base_dir / "outputs" / "reports"

    @property
    def filled_excel_path(self) -> Path:
        return self.reports_dir / self.filled_excel_filename

    def ensure_directories(self) -> None:
        """Memastikan seluruh direktori keluaran tersedia sebelum pipeline berjalan."""
        for directory in (self.processed_dir, self.figures_dir, self.reports_dir):
            directory.mkdir(parents=True, exist_ok=True)
