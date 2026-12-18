"""Modul perhitungan dampak praktis, faktor speedup, dan effect size (Tugas Anggota 3)."""

import numpy as np
import pandas as pd

from src.config import ProjectConfig, ScaleConfig
from src.models.results import InferentialReport, PracticalImpactResult


class PracticalImpactAnalyzer:
    """Menghitung signifikansi praktis: % penghematan waktu, speedup, Cohen's d, Eta^2, dan Epsilon^2."""

    def __init__(self, config: ProjectConfig) -> None:
        self.config = config

    @staticmethod
    def _cohens_d_pooled(s1: pd.Series, s2: pd.Series) -> float:
        """Menghitung Cohen's d menggunakan pooled standard deviation."""
        sd1 = float(s1.std(ddof=1))
        sd2 = float(s2.std(ddof=1))
        pooled_sd = float(np.sqrt(((sd1 ** 2) + (sd2 ** 2)) / 2.0))
        return float((s1.mean() - s2.mean()) / pooled_sd) if pooled_sd > 0 else 0.0

    @staticmethod
    def _cohens_dz_paired(s1: pd.Series, s2: pd.Series) -> float:
        """Menghitung Cohen's dz untuk sampel berpasangan (mean selisih / SD selisih)."""
        diff = s1 - s2
        sd_diff = float(diff.std(ddof=1))
        return float(diff.mean() / sd_diff) if sd_diff > 0 else 0.0

    def analyze_scale(
        self,
        df: pd.DataFrame,
        scale: ScaleConfig,
        inferential: InferentialReport,
    ) -> PracticalImpactResult:
        loop = df["For_Loop_ms"].astype(float)
        comp = df["List_Comprehension_ms"].astype(float)
        nump = df["NumPy_Vectorized_ms"].astype(float)

        m_loop = float(loop.mean())
        m_comp = float(comp.mean())
        m_nump = float(nump.mean())

        savings_np_loop = ((m_loop - m_nump) / m_loop) * 100.0
        savings_np_comp = ((m_comp - m_nump) / m_comp) * 100.0
        savings_comp_loop = ((m_loop - m_comp) / m_loop) * 100.0

        speedup_np_loop = m_loop / m_nump
        speedup_np_comp = m_comp / m_nump
        speedup_comp_loop = m_loop / m_comp

        # Effect size omnibus untuk One-Way ANOVA (Eta-squared = SS_between / SS_total)
        all_vals = np.concatenate([loop.to_numpy(), comp.to_numpy(), nump.to_numpy()])
        grand_mean = float(np.mean(all_vals))
        ss_between = (
            len(loop) * (m_loop - grand_mean) ** 2
            + len(comp) * (m_comp - grand_mean) ** 2
            + len(nump) * (m_nump - grand_mean) ** 2
        )
        ss_total = float(np.sum((all_vals - grand_mean) ** 2))
        eta_squared = float(ss_between / ss_total) if ss_total > 0 else 0.0

        # Effect size omnibus untuk Kruskal-Wallis (Epsilon-squared = (H - k + 1) / (N - k))
        n_total = len(all_vals)
        k_groups = 3
        h_val = inferential.reference_kruskal.statistic_value
        epsilon_squared = float((h_val - k_groups + 1.0) / (n_total - k_groups))

        return PracticalImpactResult(
            scale_key=scale.key,
            scale_label=scale.label,
            savings_numpy_vs_loop_pct=savings_np_loop,
            savings_numpy_vs_comp_pct=savings_np_comp,
            savings_comp_vs_loop_pct=savings_comp_loop,
            speedup_numpy_vs_loop=speedup_np_loop,
            speedup_numpy_vs_comp=speedup_np_comp,
            speedup_comp_vs_loop=speedup_comp_loop,
            cohens_d_loop_vs_comp_pooled=self._cohens_d_pooled(loop, comp),
            cohens_dz_loop_vs_comp_paired=self._cohens_dz_paired(loop, comp),
            cohens_d_loop_vs_numpy_pooled=self._cohens_d_pooled(loop, nump),
            cohens_d_comp_vs_numpy_pooled=self._cohens_d_pooled(comp, nump),
            eta_squared_anova=eta_squared,
            epsilon_squared_kruskal=epsilon_squared,
        )
