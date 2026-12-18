"""Modul visualisasi data publikasi (300 DPI) untuk Bab 4 Laporan (Tugas Anggota 4)."""

from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from src.config import ProjectConfig
from src.models.results import ScalabilityReport, ScaleAnalysisBundle


class BenchmarkVisualizer:
    """Menghasilkan seluruh grafik EDA, normalitas (Q-Q), boxplot, 95% CI, dan tren skalabilitas."""

    PALETTE: Dict[str, str] = {
        "For_Loop_ms": "#2B5B84",          # Deep Python Blue
        "List_Comprehension_ms": "#E67E22", # Warm Amber
        "NumPy_Vectorized_ms": "#1E8449",   # Emerald Green
    }

    def __init__(self, config: ProjectConfig) -> None:
        self.config = config
        self._apply_theme()

    @staticmethod
    def _apply_theme() -> None:
        plt.rcParams.update(
            {
                "figure.facecolor": "white",
                "axes.facecolor": "#FAFBFD",
                "axes.edgecolor": "#CCCCCC",
                "axes.grid": True,
                "grid.alpha": 0.35,
                "grid.linestyle": "--",
                "font.size": 10,
                "axes.titlesize": 11.5,
                "axes.titleweight": "bold",
                "axes.labelsize": 10,
                "legend.frameon": True,
                "legend.facecolor": "white",
                "legend.edgecolor": "#DDDDDD",
            }
        )

    def generate_all_figures(
        self,
        datasets: Dict[str, pd.DataFrame],
        bundles: Dict[str, ScaleAnalysisBundle],
        scalability: ScalabilityReport,
    ) -> List[Path]:
        """Menghasilkan 6 set grafik siap tempel ke laporan (300 DPI)."""
        self.config.ensure_directories()
        generated: List[Path] = [
            self.plot_histograms(datasets, bundles),
            self.plot_qq_normality(datasets, bundles),
            self.plot_boxplots_normal_and_log(datasets, bundles),
            self.plot_mean_with_95ci(bundles),
            self.plot_scalability_and_speedup(scalability),
            self.plot_variability_cv(scalability),
        ]
        return generated

    def plot_histograms(
        self,
        datasets: Dict[str, pd.DataFrame],
        bundles: Dict[str, ScaleAnalysisBundle],
    ) -> Path:
        """Fig 01: Histogram + KDE distribusi waktu eksekusi (2 skala x 3 metode)."""
        fig, axes = plt.subplots(2, 3, figsize=(15, 8.2))
        fig.suptitle(
            "Distribusi Waktu Eksekusi (Histogram & Kurva KDE) — Skala 1 vs. Skala 2 (n = 30)",
            fontsize=13.5,
            fontweight="bold",
            y=0.98,
        )

        for row_idx, scale in enumerate(self.config.scales):
            df = datasets[scale.key]
            desc_map = {d.method_col: d for d in bundles[scale.key].descriptives}

            for col_idx, method_col in enumerate(self.config.method_columns):
                ax = axes[row_idx, col_idx]
                vals = df[method_col].astype(float)
                desc = desc_map[method_col]
                color = self.PALETTE[method_col]

                ax.hist(vals, bins=10, density=True, color=color, alpha=0.38, edgecolor=color, linewidth=1.1)
                x_grid = np.linspace(vals.min() - desc.sd * 0.6, vals.max() + desc.sd * 0.6, 200)
                kde = stats.gaussian_kde(vals)
                ax.plot(x_grid, kde(x_grid), color=color, linewidth=2.2, label="KDE")

                ax.axvline(desc.mean, color="#C0392B", linestyle="--", linewidth=1.6, label=f"Mean: {desc.mean:.2f}")
                ax.axvline(desc.median, color="#1F2937", linestyle=":", linewidth=1.6, label=f"Median: {desc.median:.2f}")

                ax.set_title(f"{scale.short_label} — {desc.method_label}")
                ax.set_xlabel("Waktu Eksekusi (ms)")
                ax.set_ylabel("Densitas")
                y_lo, y_hi = ax.get_ylim()
                ax.set_ylim(y_lo, y_hi * 1.24)
                ax.legend(fontsize=8, loc="upper right")

                info_box = f"SD = {desc.sd:.3f} ms\nSkew = {desc.skewness:.2f}\nOutlier = {desc.outlier_count}"
                ax.text(
                    0.03,
                    0.95,
                    info_box,
                    transform=ax.transAxes,
                    va="top",
                    ha="left",
                    fontsize=8,
                    bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "alpha": 0.88, "edgecolor": "#CCCCCC"},
                )

        plt.tight_layout(rect=[0, 0, 1, 0.94])
        out_path = self.config.figures_dir / "fig01_histogram_kde_2skala.png"
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        return out_path

    def plot_qq_normality(
        self,
        datasets: Dict[str, pd.DataFrame],
        bundles: Dict[str, ScaleAnalysisBundle],
    ) -> Path:
        """Fig 02: Q-Q Plot untuk inspeksi visual asumsi normalitas + p-value Shapiro-Wilk."""
        fig, axes = plt.subplots(2, 3, figsize=(15, 8.2))
        fig.suptitle(
            "Inspeksi Visual Normalitas (Q-Q Plot) & Nilai p Shapiro-Wilk — Skala 1 vs. Skala 2",
            fontsize=13.5,
            fontweight="bold",
            y=0.98,
        )

        for row_idx, scale in enumerate(self.config.scales):
            df = datasets[scale.key]
            norm_map = {n.method_col: n for n in bundles[scale.key].inferential.normality_results}

            for col_idx, method_col in enumerate(self.config.method_columns):
                ax = axes[row_idx, col_idx]
                vals = df[method_col].astype(float)
                norm = norm_map[method_col]
                color = self.PALETTE[method_col]

                (osm, osr), (slope, intercept, _) = stats.probplot(vals, dist="norm")
                ax.scatter(osm, osr, color=color, alpha=0.8, s=34, edgecolor="white", linewidth=0.5, label="Data Observasi")
                ax.plot(osm, slope * osm + intercept, color="#C0392B", linewidth=1.8, linestyle="--", label="Garis Normal Teoretis")

                p_txt = f"{norm.p_value:.4f}" if norm.p_value >= 0.0001 else f"{norm.p_value:.2e}"
                status_txt = "Normal" if norm.is_normal else "Tidak Normal"
                badge_color = "#D5F5E3" if norm.is_normal else "#FADBD8"
                badge_edge = "#1E8449" if norm.is_normal else "#C0392B"

                ax.set_title(f"{scale.short_label} — {norm.method_label}")
                ax.set_xlabel("Kuantil Teoretis Normal")
                ax.set_ylabel("Nilai Observasi (ms)")
                ax.text(
                    0.04,
                    0.93,
                    f"Shapiro-Wilk\nW = {norm.statistic_w:.4f}\np = {p_txt}\n({status_txt})",
                    transform=ax.transAxes,
                    va="top",
                    fontsize=8.3,
                    bbox={"boxstyle": "round,pad=0.35", "facecolor": badge_color, "edgecolor": badge_edge, "alpha": 0.9},
                )
                ax.legend(fontsize=8, loc="lower right")

        plt.tight_layout(rect=[0, 0, 1, 0.94])
        out_path = self.config.figures_dir / "fig02_qqplot_normalitas_2skala.png"
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        return out_path

    def plot_boxplots_normal_and_log(
        self,
        datasets: Dict[str, pd.DataFrame],
        bundles: Dict[str, ScaleAnalysisBundle],
    ) -> Path:
        """Fig 03: Boxplot berdampingan (Baris 1: Skala Linear, Baris 2: Skala Logaritmik)."""
        fig, axes = plt.subplots(2, 2, figsize=(14, 9))
        fig.suptitle(
            "Perbandingan Sebaran & Outlier (Boxplot) — Skala Linear vs. Skala Logaritmik",
            fontsize=13.5,
            fontweight="bold",
            y=0.98,
        )

        labels = [self.config.method_short_labels[c] for c in self.config.method_columns]
        colors = [self.PALETTE[c] for c in self.config.method_columns]

        for col_idx, scale in enumerate(self.config.scales):
            df = datasets[scale.key]
            data_list = [df[c].astype(float).to_numpy() for c in self.config.method_columns]

            for row_idx, use_log in enumerate([False, True]):
                ax = axes[row_idx, col_idx]
                bp = ax.boxplot(
                    data_list,
                    tick_labels=labels,
                    patch_artist=True,
                    widths=0.52,
                    flierprops={"marker": "o", "markerfacecolor": "#C0392B", "markersize": 6.5, "alpha": 0.85},
                    medianprops={"color": "#111111", "linewidth": 2.0},
                )
                for patch, c in zip(bp["boxes"], colors):
                    patch.set_facecolor(c)
                    patch.set_alpha(0.65)
                    patch.set_edgecolor("#222222")

                if use_log:
                    ax.set_yscale("log")
                    ax.set_ylim(bottom=min(data_list[-1]) * 0.6, top=max(data_list[0]) * 2.2)
                    scale_desc = "Skala Logaritmik (Log10)"
                else:
                    ax.set_ylim(bottom=-max(data_list[0]) * 0.05, top=max(data_list[0]) * 1.18)
                    scale_desc = "Skala Linear"

                ax.set_title(f"{scale.label} — {scale_desc}")
                ax.set_ylabel("Waktu Eksekusi (ms)")

                for i, arr in enumerate(data_list, start=1):
                    med = float(np.median(arr))
                    top_val = float(np.max(arr))
                    y_pos = top_val * 1.15 if use_log else top_val + (max(data_list[0]) * 0.03)
                    ax.text(
                        i,
                        y_pos,
                        f"Med: {med:.2f} ms" if med >= 1 else f"Med: {med:.3f} ms",
                        ha="center",
                        va="bottom",
                        fontsize=8.5,
                        fontweight="bold",
                        color="#222222",
                    )

        plt.tight_layout(rect=[0, 0, 1, 0.94])
        out_path = self.config.figures_dir / "fig03_boxplot_perbandingan_2skala.png"
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        return out_path

    def plot_mean_with_95ci(self, bundles: Dict[str, ScaleAnalysisBundle]) -> Path:
        """Fig 04: Grafik perbandingan rata-rata dilengkapi Error Bars 95% Confidence Interval."""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5.8))
        fig.suptitle(
            "Perbandingan Rata-Rata Waktu Eksekusi dengan 95% Confidence Interval (Error Bars)",
            fontsize=13.5,
            fontweight="bold",
            y=0.98,
        )

        x_pos = np.arange(len(self.config.method_columns))
        labels = [self.config.method_labels[c] for c in self.config.method_columns]
        colors = [self.PALETTE[c] for c in self.config.method_columns]

        for idx, scale in enumerate(self.config.scales):
            ax = axes[idx]
            descs = bundles[scale.key].descriptives
            means = [d.mean for d in descs]
            moes = [d.margin_of_error for d in descs]

            bars = ax.bar(
                x_pos,
                means,
                yerr=moes,
                capsize=7,
                color=colors,
                alpha=0.82,
                edgecolor="#222222",
                linewidth=1.0,
                error_kw={"ecolor": "#111111", "elinewidth": 1.8, "capthick": 1.8},
            )
            ax.set_yscale("log")
            ax.set_xticks(x_pos)
            ax.set_xticklabels(labels, fontsize=9.5)
            ax.set_ylabel("Rata-Rata Waktu Eksekusi (ms, Skala Log)")
            ax.set_title(f"{scale.label} (n = 30)")

            ax.set_ylim(bottom=min(means) * 0.4, top=max(means) * 3.8)

            for bar, d in zip(bars, descs):
                fmt_m = f"{d.mean:.2f}" if d.mean >= 1 else f"{d.mean:.3f}"
                fmt_ci = f"[{d.ci_lower:.2f}, {d.ci_upper:.2f}]" if d.mean >= 1 else f"[{d.ci_lower:.3f}, {d.ci_upper:.3f}]"
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    (d.mean + d.margin_of_error) * 1.18,
                    f"{fmt_m} ms\n95% CI:\n{fmt_ci}",
                    ha="center",
                    va="bottom",
                    fontsize=8.3,
                    fontweight="bold",
                    color="#1F2937",
                )

            sp = bundles[scale.key].practical_impact.speedup_numpy_vs_loop
            sav = bundles[scale.key].practical_impact.savings_numpy_vs_loop_pct
            ax.text(
                0.97,
                0.94,
                f"NumPy vs For-Loop:\nSpeedup = {sp:.2f}×\nHemat = {sav:.2f}%",
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=8.8,
                bbox={"boxstyle": "round,pad=0.4", "facecolor": "#E8F8F5", "edgecolor": "#1E8449"},
            )

        plt.tight_layout(rect=[0, 0, 1, 0.93])
        out_path = self.config.figures_dir / "fig04_mean_95ci_errorbars_2skala.png"
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        return out_path

    def plot_scalability_and_speedup(self, scalability: ScalabilityReport) -> Path:
        """Fig 05: Analisis Skalabilitas 10x (Rasio Pertumbuhan Waktu & Tren Speedup NumPy)."""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4))
        fig.suptitle(
            "Analisis Skalabilitas Lintas Skala (Input Naik 10×: N = 100.000 → N = 1.000.000)",
            fontsize=13.5,
            fontweight="bold",
            y=0.98,
        )

        methods = [t.method_label for t in scalability.method_trends]
        growths = [t.growth_factor for t in scalability.method_trends]
        colors = [self.PALETTE[t.method_col] for t in scalability.method_trends]

        bars1 = ax1.bar(methods, growths, color=colors, alpha=0.85, edgecolor="#222222", width=0.52)
        ax1.axhline(10.0, color="#C0392B", linestyle="--", linewidth=1.8, label="Batas Linear Ideal (10,00×)")
        ax1.set_ylabel("Faktor Kenaikan Waktu (Mean 1M / Mean 100k)")
        ax1.set_title("Rasio Kenaikan Waktu Saat Data Naik 10×")
        ax1.set_ylim(0, max(growths) * 1.25)
        ax1.legend(loc="upper right", fontsize=8.8)

        for bar, g in zip(bars1, growths):
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                g + 0.25,
                f"{g:.2f}×",
                ha="center",
                va="bottom",
                fontsize=10,
                fontweight="bold",
            )

        scale_labels = ["Skala 1\n(N = 100.000)", "Skala 2\n(N = 1.000.000)"]
        speedups = [
            scalability.speedup_numpy_vs_loop_skala1,
            scalability.speedup_numpy_vs_loop_skala2,
        ]
        bars2 = ax2.bar(
            scale_labels,
            speedups,
            color=["#2E86C1", "#1E8449"],
            alpha=0.85,
            edgecolor="#222222",
            width=0.45,
        )
        ax2.plot([0, 1], speedups, color="#1F2937", marker="o", linewidth=2.0, markersize=7)
        ax2.set_ylabel("Faktor Percepatan / Speedup (× kali lebih cepat)")
        ax2.set_title("Tren Speedup NumPy terhadap For-Loop")
        ax2.set_ylim(0, max(speedups) * 1.28)

        for bar, sp, sav in zip(
            bars2,
            speedups,
            [scalability.savings_skala1_pct, scalability.savings_skala2_pct],
        ):
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                sp + 1.0,
                f"{sp:.2f}×\n(Hemat {sav:.2f}%)",
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="bold",
            )

        ax2.text(
            0.5,
            0.12,
            f"Kenaikan Speedup: +{scalability.speedup_gain_pct:.2f}%",
            transform=ax2.transAxes,
            ha="center",
            fontsize=9.5,
            fontweight="bold",
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "#FEF9E7", "edgecolor": "#D4AC0D"},
        )

        plt.tight_layout(rect=[0, 0, 1, 0.93])
        out_path = self.config.figures_dir / "fig05_scalability_speedup_trend.png"
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        return out_path

    def plot_variability_cv(self, scalability: ScalabilityReport) -> Path:
        """Fig 06: Perbandingan Variabilitas Relatif (Coefficient of Variation / CV%) Lintas Skala."""
        fig, ax = plt.subplots(figsize=(9.5, 5.2))
        methods = [t.method_label for t in scalability.method_trends]
        cv1 = [t.cv_skala1_pct for t in scalability.method_trends]
        cv2 = [t.cv_skala2_pct for t in scalability.method_trends]

        x = np.arange(len(methods))
        width = 0.34

        b1 = ax.bar(x - width / 2, cv1, width, label="Skala 1 (N = 100.000)", color="#5DADE2", edgecolor="#222222")
        b2 = ax.bar(x + width / 2, cv2, width, label="Skala 2 (N = 1.000.000)", color="#1F618D", edgecolor="#222222")

        ax.set_title("Perbandingan Konsistensi Variabilitas Relatif (CV = SD / Mean × 100%) Lintas Skala")
        ax.set_xticks(x)
        ax.set_xticklabels(methods, fontsize=10)
        ax.set_ylabel("Coefficient of Variation — CV (%)")
        ax.set_ylim(0, max(cv1 + cv2) * 1.25)
        ax.legend(loc="upper left")

        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    h + 0.25,
                    f"{h:.2f}%",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                    fontweight="bold",
                )

        plt.tight_layout()
        out_path = self.config.figures_dir / "fig06_variabilitas_cv_perbandingan.png"
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        return out_path
