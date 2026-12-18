"""Modul pengisian otomatis salinan Excel Lembar_Kerja_4_Orang dengan rumus & hasil akurat."""

from pathlib import Path
from typing import Dict

import openpyxl
from openpyxl.styles import Alignment, Font

from src.config import ProjectConfig
from src.models.results import ScalabilityReport, ScaleAnalysisBundle


class ExcelWorksheetFiller:
    """Mengisi salinan file Excel dosen secara otomatis tanpa merusak struktur dan dropdown asli."""

    def __init__(self, config: ProjectConfig) -> None:
        self.config = config

    @staticmethod
    def _fmt_p(p: float) -> str:
        return f"{p:.4f}".replace(".", ",") if p >= 0.0001 else f"{p:.2e}".replace(".", ",")

    @staticmethod
    def _fmt_num(val: float, decimals: int = 4) -> str:
        return f"{val:.{decimals}f}".replace(".", ",")

    def fill_and_save(
        self,
        bundles: Dict[str, ScaleAnalysisBundle],
        scalability: ScalabilityReport,
    ) -> Path:
        """Membuat salinan file Excel resmi dengan Identitas, Bagian 2 (rumus Excel), dan Bagian 3 terisi penuh."""
        self.config.ensure_directories()
        wb = openpyxl.load_workbook(self.config.raw_excel_path)
        ws = wb[self.config.worksheet_name]

        # 1. Isi Identitas Tim (Baris 5-8, kolom B)
        for idx, member in enumerate(self.config.team_members, start=5):
            cell = ws[f"B{idx}"]
            cell.value = member.label_excel
            cell.font = Font(name="Calibri", size=10, bold=True, color="1F2937")
            cell.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)

        # 2. Isi Bagian 2: Statistik Deskriptif & 95% CI menggunakan RUMUS EXCEL DINAMIS (Baris 18-28)
        column_mapping = [
            ("B", "Data_Skala1_100k", "B", "0.000"),
            ("C", "Data_Skala1_100k", "C", "0.000"),
            ("D", "Data_Skala1_100k", "D", "0.0000"),
            ("E", "Data_Skala2_1M", "B", "0.000"),
            ("F", "Data_Skala2_1M", "C", "0.000"),
            ("G", "Data_Skala2_1M", "D", "0.000"),
        ]

        for target_col, src_sheet, src_col, num_fmt in column_mapping:
            rng = f"'{src_sheet}'!{src_col}2:{src_col}31"
            formulas = {
                18: (f"=COUNT({rng})", "0"),
                19: (f"=AVERAGE({rng})", num_fmt),
                20: (f"=MEDIAN({rng})", num_fmt),
                21: (f"=STDEV({rng})", num_fmt),
                22: (f"=MIN({rng})", num_fmt),
                23: (f"=QUARTILE({rng},1)", num_fmt),
                24: (f"=QUARTILE({rng},3)", num_fmt),
                25: (f"=MAX({rng})", num_fmt),
                26: (f"=SKEW({rng})", "0.000"),
                27: (
                    f"={target_col}19-TINV(0.05,{target_col}18-1)*({target_col}21/SQRT({target_col}18))",
                    num_fmt,
                ),
                28: (
                    f"={target_col}19+TINV(0.05,{target_col}18-1)*({target_col}21/SQRT({target_col}18))",
                    num_fmt,
                ),
            }
            for row_num, (formula, fmt) in formulas.items():
                cell = ws[f"{target_col}{row_num}"]
                cell.value = formula
                cell.number_format = fmt
                cell.alignment = Alignment(horizontal="right", vertical="center")

        # 3. Isi Bagian 3: Uji Hipotesis & Konsistensi Lintas Skala (Baris 32-40)
        scale_col_pairs = [
            ("skala1_100k", "B"),
            ("skala2_1m", "E"),
        ]

        for scale_key, col_letter in scale_col_pairs:
            bundle = bundles[scale_key]
            inf = bundle.inferential
            imp = bundle.practical_impact

            # Baris 32: Hipotesis Utama (H0 & H1)
            ws[f"{col_letter}32"].value = f"{inf.h0_statement}\n{inf.h1_statement}"

            # Baris 33: Uji Asumsi (Shapiro-Wilk & Levene)
            norm_parts = []
            for nr in inf.normality_results:
                short_name = self.config.method_short_labels[nr.method_col]
                status = "Normal" if nr.is_normal else "Tidak Normal"
                norm_parts.append(f"{short_name} p={self._fmt_p(nr.p_value)} ({status})")
            lev = inf.homogeneity_result
            lev_status = "Homogen" if lev.is_homogeneous else "Tidak Homogen"
            ws[f"{col_letter}33"].value = (
                "Shapiro-Wilk: " + "; ".join(norm_parts) + "\n"
                f"Levene: Stat={self._fmt_num(lev.statistic, 4)}, p={self._fmt_p(lev.p_value)} ({lev_status})"
            )

            # Baris 34: Metode Uji Utama (cocok persis dropdown: One-Way ANOVA / Kruskal-Wallis)
            ws[f"{col_letter}34"].value = inf.selected_method

            # Baris 35: Statistik Uji Utama & p-value
            pt = inf.primary_test
            ws[f"{col_letter}35"].value = (
                f"{pt.statistic_name} = {self._fmt_num(pt.statistic_value, 4)}; "
                f"df = {pt.df_label}; p = {self._fmt_p(pt.p_value)} "
                f"(Kritis = {self._fmt_num(pt.critical_value, 4)})"
            )

            # Baris 36: Keputusan Uji Utama (cocok persis dropdown: Tolak H0 / Gagal Tolak H0)
            ws[f"{col_letter}36"].value = pt.decision

            # Baris 37: Uji Lanjut Pairwise (Comp vs. Loop)
            w_two = inf.comp_vs_loop_wilcoxon_two_sided
            pt_ref = inf.comp_vs_loop_paired_t
            ws[f"{col_letter}37"].value = (
                f"Wilcoxon: W = {self._fmt_num(w_two.statistic_value, 2)}, p = {self._fmt_p(w_two.p_value)} ({w_two.decision})\n"
                f"Ref. Paired t: t = {self._fmt_num(pt_ref.statistic_value, 4)}, df = {pt_ref.df}, p = {self._fmt_p(pt_ref.p_value)}"
            )

            # Baris 38: Penghematan Waktu (NumPy vs. Loop)
            ws[f"{col_letter}38"].value = (
                f"{self._fmt_num(imp.savings_numpy_vs_loop_pct, 2)}% "
                f"(Comp vs. Loop hemat {self._fmt_num(imp.savings_comp_vs_loop_pct, 2)}%)"
            )

            # Baris 39: Faktor Speedup (NumPy vs. Loop)
            ws[f"{col_letter}39"].value = (
                f"{self._fmt_num(imp.speedup_numpy_vs_loop, 2)}× lebih cepat "
                f"(vs. Comp: {self._fmt_num(imp.speedup_numpy_vs_comp, 2)}×; Cohen's d = {self._fmt_num(imp.cohens_d_loop_vs_numpy_pooled, 2)})"
            )

        # Baris 40: Sintesis Konsistensi Lintas Skala (Wajib 4 Orang)
        ws["B40"].value = scalability.synthesis_narrative

        # 4. Rapikan alignment, wrap_text, dan tinggi baris agar tidak ada teks yang terpotong
        row_heights = {
            32: 52,
            33: 50,
            34: 24,
            35: 34,
            36: 24,
            37: 42,
            38: 26,
            39: 28,
            40: 96,
        }
        for r, h in row_heights.items():
            ws.row_dimensions[r].height = h
            for col_letter in ("B", "E"):
                if r == 40 and col_letter == "E":
                    continue
                cell = ws[f"{col_letter}{r}"]
                horiz = "center" if r in (34, 36) else "left"
                cell.alignment = Alignment(horizontal=horiz, vertical="center", wrap_text=True)
                if r in (34, 36):
                    cell.font = Font(name="Calibri", size=10, bold=True, color="1E8449")
                else:
                    cell.font = Font(name="Calibri", size=9.5, color="111827")

        out_path = self.config.filled_excel_path
        wb.save(out_path)
        return out_path
