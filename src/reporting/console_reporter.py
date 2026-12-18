"""Modul pencetak ringkasan hasil terstruktur ke terminal."""

from pathlib import Path
from typing import List

from src.config import ProjectConfig
from src.data_engineering.benchmark_runner import SystemEnvironmentInfo
from src.models.results import ScalabilityReport, ScaleAnalysisBundle


class ConsoleReporter:
    """Menampilkan laporan eksekusi pipeline secara rapi dan mudah dibaca di terminal."""

    def __init__(self, config: ProjectConfig) -> None:
        self.config = config

    @staticmethod
    def _line(char: str = "=", width: int = 86) -> str:
        return char * width

    @staticmethod
    def _fmt_p(p: float) -> str:
        return f"{p:.4f}" if p >= 0.0001 else f"{p:.2e}"

    def print_header(self, env_info: SystemEnvironmentInfo) -> None:
        print(self._line("="))
        print("PROYEK UAS STATISTIK (PIF251314) — TOPIK 03: KOMPUTASI NUMERIK DI PYTHON (2 SKALA)")
        print("Program Studi Teknik Informatika • Fakultas Sains dan Teknologi • UIN Suska Riau")
        print(self._line("="))
        print("TIM KELOMPOK (4 ORANG):")
        for m in self.config.team_members:
            print(f"  Anggota {m.nomor}: {m.nama:<22s} ({m.nim}) | {m.peran}")
        print(self._line("-"))
        print(
            f"Lingkungan Eksekusi: Python {env_info.python_version} | "
            f"NumPy {env_info.numpy_version} | Pandas {env_info.pandas_version} | "
            f"SciPy {env_info.scipy_version} | OS {env_info.os_name} ({env_info.architecture})"
        )

    def print_scale_bundle(self, bundle: ScaleAnalysisBundle) -> None:
        print("\n" + self._line("="))
        print(f"RINGKASAN ANALISIS — {bundle.scale_label.upper()}")
        print(self._line("="))

        val = bundle.validation
        status_v = "LULUS" if val.is_valid else "PERLU PERIKSA"
        print(f"[1. Validasi Data] Status: {status_v} | Baris: {val.row_count} | Duplikat Run: {val.duplicate_runs}")
        for note in val.notes:
            print(f"    -> {note}")

        print("\n[2. Statistik Deskriptif & 95% CI]")
        print(
            f"  {'Metode':<20s} {'Mean':>9s} {'Median':>9s} {'SD':>8s} "
            f"{'IQR':>8s} {'Skew':>7s} {'CV%':>7s} {'95% CI (ms)':>22s} {'Out':>4s}"
        )
        print("  " + "-" * 98)
        for d in bundle.descriptives:
            ci_str = f"[{d.ci_lower:.3f}, {d.ci_upper:.3f}]"
            print(
                f"  {d.method_label:<20s} {d.mean:9.4f} {d.median:9.4f} {d.sd:8.4f} "
                f"{d.iqr:8.4f} {d.skewness:7.3f} {d.cv_percent:6.2f}% {ci_str:>22s} {d.outlier_count:4d}"
            )
            for out in d.outliers:
                print(
                    f"      * Outlier ({out.direction}): Run {out.run_number} = {out.value_ms:.3f} ms "
                    f"(batas normal [{out.lower_fence:.3f}, {out.upper_fence:.3f}])"
                )

        inf = bundle.inferential
        print("\n[3. Uji Asumsi & Uji Hipotesis (α = 0.05)]")
        for nr in inf.normality_results:
            st = "Normal" if nr.is_normal else "Tidak Normal"
            print(f"  - Shapiro-Wilk {nr.method_label:<18s}: W = {nr.statistic_w:.4f}, p = {self._fmt_p(nr.p_value)} -> {st}")
        lev = inf.homogeneity_result
        print(
            f"  - Levene's Test Varians        : Stat = {lev.statistic:.4f}, p = {self._fmt_p(lev.p_value)} -> "
            f"{'Homogen' if lev.is_homogeneous else 'Tidak Homogen'}"
        )
        pt = inf.primary_test
        print(f"  - Metode Utama Dipilih         : {inf.selected_method}")
        print(
            f"  - Hasil Uji Utama              : {pt.statistic_name} = {pt.statistic_value:.4f}, "
            f"df = {pt.df_label}, Kritis = {pt.critical_value:.4f}, p = {self._fmt_p(pt.p_value)} -> {pt.decision}"
        )
        ref_a = inf.reference_anova
        print(
            f"  - Pembanding One-Way ANOVA     : F = {ref_a.statistic_value:.4f}, "
            f"df = {ref_a.df_label}, p = {self._fmt_p(ref_a.p_value)} -> {ref_a.decision}"
        )
        w2 = inf.comp_vs_loop_wilcoxon_two_sided
        w1 = inf.comp_vs_loop_wilcoxon_one_sided
        pt_cl = inf.comp_vs_loop_paired_t
        print(
            f"  - Pairwise (Comp vs. Loop)     : Wilcoxon 2-arah W = {w2.statistic_value:.1f} (p = {self._fmt_p(w2.p_value)}), "
            f"1-arah p = {self._fmt_p(w1.p_value)} | Paired t = {pt_cl.statistic_value:.4f} (df={pt_cl.df}, p = {self._fmt_p(pt_cl.p_value)})"
        )
        sens = inf.sensitivity_check
        print(
            f"  - Cek Sensitivitas Tanpa Outlier (Run {sens.removed_outlier_runs}): "
            f"H = {sens.kruskal_h_without_outliers:.4f}, p = {self._fmt_p(sens.kruskal_p_without_outliers)} "
            f"-> Konsisten: {'YA' if sens.decision_consistent else 'TIDAK'}"
        )

        imp = bundle.practical_impact
        print("\n[4. Dampak Praktis & Effect Size]")
        print(
            f"  - NumPy vs. For-Loop  : Speedup = {imp.speedup_numpy_vs_loop:.2f}× | "
            f"Hemat Waktu = {imp.savings_numpy_vs_loop_pct:.2f}% | Cohen's d = {imp.cohens_d_loop_vs_numpy_pooled:.2f}"
        )
        print(
            f"  - NumPy vs. List Comp : Speedup = {imp.speedup_numpy_vs_comp:.2f}× | "
            f"Hemat Waktu = {imp.savings_numpy_vs_comp_pct:.2f}% | Cohen's d = {imp.cohens_d_comp_vs_numpy_pooled:.2f}"
        )
        print(
            f"  - List Comp vs. Loop  : Speedup = {imp.speedup_comp_vs_loop:.2f}× | "
            f"Hemat Waktu = {imp.savings_comp_vs_loop_pct:.2f}% | Cohen's d = {imp.cohens_d_loop_vs_comp_pooled:.2f} "
            f"(paired dz = {imp.cohens_dz_loop_vs_comp_paired:.2f})"
        )
        print(
            f"  - Effect Size Omnibus : Epsilon^2 (Kruskal-Wallis) = {imp.epsilon_squared_kruskal:.4f} | "
            f"Eta^2 (ANOVA) = {imp.eta_squared_anova:.4f}"
        )

    def print_scalability(self, scalability: ScalabilityReport) -> None:
        print("\n" + self._line("="))
        print("SINTESIS KONSISTENSI LINTAS SKALA (WAJIB KELOMPOK 4 ORANG)")
        print(self._line("="))
        print(
            f"  - Konsistensi Keputusan Utama    : {'KONSISTEN' if scalability.decisions_consistent else 'BERBEDA'} "
            f"({scalability.decision_skala1} vs. {scalability.decision_skala2})"
        )
        print(
            f"  - Konsistensi Pairwise Comp/Loop : {'KONSISTEN' if scalability.pairwise_decisions_consistent else 'BERBEDA'}"
        )
        print(
            f"  - Tren Speedup NumPy vs. Loop    : {scalability.speedup_numpy_vs_loop_skala1:.2f}× (100k) -> "
            f"{scalability.speedup_numpy_vs_loop_skala2:.2f}× (1M) [+{scalability.speedup_gain_pct:.2f}%]"
        )
        print("  - Pertumbuhan Waktu (Input Naik 10×):")
        for t in scalability.method_trends:
            print(
                f"      * {t.method_label:<18s}: {t.mean_skala1_ms:7.3f} ms -> {t.mean_skala2_ms:7.3f} ms "
                f"(naik {t.growth_factor:.2f}×) | CV: {t.cv_skala1_pct:.2f}% -> {t.cv_skala2_pct:.2f}%"
            )

    def print_artifacts(
        self,
        csv_clean_paths: List[Path],
        report_paths: List[Path],
        figure_paths: List[Path],
        filled_excel_path: Path,
    ) -> None:
        print("\n" + self._line("="))
        print("SELESAI! DAFTAR LUARAN YANG BERHASIL DIBUAT:")
        print(self._line("="))
        print("  Dataset Bersih (.csv):")
        for p in csv_clean_paths:
            print(f"    - {p.relative_to(self.config.base_dir)}")
        print("  Tabel & Ringkasan Laporan:")
        for p in report_paths:
            print(f"    - {p.relative_to(self.config.base_dir)}")
        print(f"    - {filled_excel_path.relative_to(self.config.base_dir)}  <-- Excel Lembar Kerja Terisi Otomatis")
        print("  Grafik Visualisasi (300 DPI):")
        for p in figure_paths:
            print(f"    - {p.relative_to(self.config.base_dir)}")
        print(self._line("="))
