"""Modul uji asumsi, uji hipotesis utama (>2 kelompok), dan uji lanjut pairwise (Tugas Anggota 2)."""

from typing import List, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from src.config import ProjectConfig, ScaleConfig
from src.models.results import (
    DescriptiveMetrics,
    HomogeneityResult,
    InferentialReport,
    NormalityResult,
    OmnibusTestResult,
    PairwiseTestResult,
    SensitivityCheckResult,
)


class InferentialAnalyzer:
    """Melakukan pemeriksaan asumsi (Shapiro-Wilk & Levene), Kruskal-Wallis/ANOVA, dan post-hoc."""

    def __init__(self, config: ProjectConfig) -> None:
        self.config = config

    def analyze_scale(
        self,
        df: pd.DataFrame,
        scale: ScaleConfig,
        descriptives: List[DescriptiveMetrics],
    ) -> InferentialReport:
        alpha = self.config.alpha
        loop = df["For_Loop_ms"].astype(float)
        comp = df["List_Comprehension_ms"].astype(float)
        nump = df["NumPy_Vectorized_ms"].astype(float)

        h0_statement = (
            "H0: μ_loop = μ_comp = μ_numpy "
            "(tidak terdapat perbedaan signifikan rata-rata waktu komputasi di antara ketiga metode)."
        )
        h1_statement = (
            "H1: Minimal terdapat satu metode dengan rata-rata waktu komputasi yang berbeda signifikan."
        )

        # 1. Uji Normalitas Shapiro-Wilk per metode
        normality_results: List[NormalityResult] = []
        for col in self.config.method_columns:
            w_stat, p_val = stats.shapiro(df[col].astype(float))
            normality_results.append(
                NormalityResult(
                    method_col=col,
                    method_label=self.config.method_labels[col],
                    statistic_w=float(w_stat),
                    p_value=float(p_val),
                    is_normal=bool(p_val >= alpha),
                )
            )
        all_normal = all(r.is_normal for r in normality_results)

        # 2. Uji Homogenitas Varians Levene's Test
        lev_stat, lev_p = stats.levene(loop, comp, nump)
        homogeneity_result = HomogeneityResult(
            statistic=float(lev_stat),
            p_value=float(lev_p),
            is_homogeneous=bool(lev_p >= alpha),
        )

        # 3. Uji Utama (>2 Kelompok): Kruskal-Wallis & One-Way ANOVA
        k_groups = len(self.config.method_columns)
        n_total = len(loop) + len(comp) + len(nump)

        kw_h, kw_p = stats.kruskal(loop, comp, nump)
        df_kw = k_groups - 1
        crit_chi2 = float(stats.chi2.ppf(1.0 - alpha, df=df_kw))
        kruskal_result = OmnibusTestResult(
            test_name="Kruskal-Wallis",
            statistic_name="H",
            statistic_value=float(kw_h),
            df_label=str(df_kw),
            critical_value=crit_chi2,
            p_value=float(kw_p),
            alpha=alpha,
            decision="Tolak H0" if kw_p < alpha else "Gagal Tolak H0",
        )

        f_stat, anova_p = stats.f_oneway(loop, comp, nump)
        df_between = k_groups - 1
        df_within = n_total - k_groups
        crit_f = float(stats.f.ppf(1.0 - alpha, df_between, df_within))
        anova_result = OmnibusTestResult(
            test_name="One-Way ANOVA",
            statistic_name="F",
            statistic_value=float(f_stat),
            df_label=f"({df_between}, {df_within})",
            critical_value=crit_f,
            p_value=float(anova_p),
            alpha=alpha,
            decision="Tolak H0" if anova_p < alpha else "Gagal Tolak H0",
        )

        if all_normal and homogeneity_result.is_homogeneous:
            selected_method = "One-Way ANOVA"
            primary_test = anova_result
            selection_rationale = (
                "Seluruh kelompok berdistribusi normal (Shapiro-Wilk p >= 0,05) dan "
                "varians homogen (Levene p >= 0,05), sehingga uji parametrik One-Way ANOVA tepat digunakan."
            )
        else:
            selected_method = "Kruskal-Wallis"
            primary_test = kruskal_result
            failed_assumptions: List[str] = []
            if not all_normal:
                failed_names = [r.method_label for r in normality_results if not r.is_normal]
                failed_assumptions.append(f"normalitas dilanggar pada {', '.join(failed_names)}")
            if not homogeneity_result.is_homogeneous:
                failed_assumptions.append(
                    f"homogenitas varians tidak terpenuhi (Levene p = {homogeneity_result.p_value:.2e})"
                )
            selection_rationale = (
                "Asumsi One-Way ANOVA tidak terpenuhi karena "
                + " dan ".join(failed_assumptions)
                + ", sehingga dipilih uji non-parametrik Kruskal-Wallis."
            )

        # 4. Uji Lanjut Pairwise Khusus: List Comprehension vs. For-Loop
        diff_comp_loop = comp - loop
        _, diff_sw_p = stats.shapiro(diff_comp_loop)

        w_two, p_w_two = stats.wilcoxon(comp, loop, alternative="two-sided")
        wilcoxon_two = PairwiseTestResult(
            comparison_label="List Comprehension vs. For-Loop",
            test_name="Wilcoxon Signed-Rank",
            alternative="two-sided (μ_comp != μ_loop)",
            statistic_name="W",
            statistic_value=float(w_two),
            df=None,
            critical_value=None,
            p_value=float(p_w_two),
            p_adjusted=None,
            decision="Tolak H0" if p_w_two < alpha else "Gagal Tolak H0",
        )

        w_less, p_w_less = stats.wilcoxon(comp, loop, alternative="less")
        wilcoxon_one = PairwiseTestResult(
            comparison_label="List Comprehension vs. For-Loop",
            test_name="Wilcoxon Signed-Rank",
            alternative="one-sided (μ_comp < μ_loop)",
            statistic_name="W",
            statistic_value=float(w_less),
            df=None,
            critical_value=None,
            p_value=float(p_w_less),
            p_adjusted=None,
            decision="Tolak H0" if p_w_less < alpha else "Gagal Tolak H0",
        )

        t_rel, p_t_two = stats.ttest_rel(comp, loop)
        df_t = len(comp) - 1
        crit_t = float(stats.t.ppf(1.0 - alpha / 2.0, df=df_t))
        paired_t = PairwiseTestResult(
            comparison_label="List Comprehension vs. For-Loop",
            test_name="Paired t-test",
            alternative="two-sided (μ_comp != μ_loop)",
            statistic_name="t",
            statistic_value=float(t_rel),
            df=df_t,
            critical_value=crit_t,
            p_value=float(p_t_two),
            p_adjusted=None,
            decision="Tolak H0" if p_t_two < alpha else "Gagal Tolak H0",
        )

        # 5. Post-Hoc Lengkap 3 Pasangan: Pairwise Wilcoxon + Koreksi Bonferroni & Tukey HSD
        pairs: List[Tuple[str, pd.Series, pd.Series]] = [
            ("For-Loop vs. List Comprehension", loop, comp),
            ("For-Loop vs. NumPy Vectorized", loop, nump),
            ("List Comprehension vs. NumPy Vectorized", comp, nump),
        ]
        n_comparisons = len(pairs)
        posthoc_bonferroni: List[PairwiseTestResult] = []
        for label, s1, s2 in pairs:
            w_pair, p_pair = stats.wilcoxon(s1, s2, alternative="two-sided")
            p_adj = min(float(p_pair) * n_comparisons, 1.0)
            posthoc_bonferroni.append(
                PairwiseTestResult(
                    comparison_label=label,
                    test_name="Wilcoxon Signed-Rank (Bonferroni)",
                    alternative="two-sided",
                    statistic_name="W",
                    statistic_value=float(w_pair),
                    df=None,
                    critical_value=None,
                    p_value=float(p_pair),
                    p_adjusted=p_adj,
                    decision="Tolak H0" if p_adj < alpha else "Gagal Tolak H0",
                )
            )

        tukey_res = stats.tukey_hsd(loop, comp, nump)
        idx_pairs = [
            (0, 1, "For-Loop vs. List Comprehension"),
            (0, 2, "For-Loop vs. NumPy Vectorized"),
            (1, 2, "List Comprehension vs. NumPy Vectorized"),
        ]
        posthoc_tukey: List[PairwiseTestResult] = []
        for i, j, label in idx_pairs:
            mean_diff = float(tukey_res.statistic[i, j])
            p_tukey = float(tukey_res.pvalue[i, j])
            posthoc_tukey.append(
                PairwiseTestResult(
                    comparison_label=label,
                    test_name="Tukey HSD (Pembanding Parametrik)",
                    alternative="two-sided",
                    statistic_name="Mean Diff (ms)",
                    statistic_value=mean_diff,
                    df=df_within,
                    critical_value=None,
                    p_value=p_tukey,
                    p_adjusted=p_tukey,
                    decision="Tolak H0" if p_tukey < alpha else "Gagal Tolak H0",
                )
            )

        # 6. Uji Sensitivitas (dengan vs. tanpa outlier IQR)
        outlier_runs = sorted(
            {o.run_number for desc in descriptives for o in desc.outliers}
        )
        df_no_out = df[~df["Run"].isin(outlier_runs)]
        kw_h_clean, kw_p_clean = stats.kruskal(
            df_no_out["For_Loop_ms"],
            df_no_out["List_Comprehension_ms"],
            df_no_out["NumPy_Vectorized_ms"],
        )
        decision_clean = "Tolak H0" if kw_p_clean < alpha else "Gagal Tolak H0"
        sensitivity_check = SensitivityCheckResult(
            removed_outlier_runs=outlier_runs,
            kruskal_h_without_outliers=float(kw_h_clean),
            kruskal_p_without_outliers=float(kw_p_clean),
            decision_consistent=(decision_clean == primary_test.decision),
        )

        return InferentialReport(
            scale_key=scale.key,
            scale_label=scale.label,
            alpha=alpha,
            h0_statement=h0_statement,
            h1_statement=h1_statement,
            normality_results=normality_results,
            all_normal=all_normal,
            homogeneity_result=homogeneity_result,
            selected_method=selected_method,
            selection_rationale=selection_rationale,
            primary_test=primary_test,
            reference_anova=anova_result,
            reference_kruskal=kruskal_result,
            comp_vs_loop_diff_shapiro_p=float(diff_sw_p),
            comp_vs_loop_wilcoxon_two_sided=wilcoxon_two,
            comp_vs_loop_wilcoxon_one_sided=wilcoxon_one,
            comp_vs_loop_paired_t=paired_t,
            posthoc_bonferroni=posthoc_bonferroni,
            posthoc_tukey=posthoc_tukey,
            sensitivity_check=sensitivity_check,
        )
