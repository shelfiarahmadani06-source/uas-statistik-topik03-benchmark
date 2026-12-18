"""Modul statistik deskriptif, 95% CI, CV%, dan deteksi outlier IQR (Tugas Anggota 4)."""

from typing import List

import numpy as np
import pandas as pd
from scipy import stats

from src.config import ProjectConfig, ScaleConfig
from src.models.results import DescriptiveMetrics, OutlierDetail


class DescriptiveAnalyzer:
    """Menghitung seluruh metrik statistik deskriptif wajib untuk Bab 4 & Excel Bagian 2."""

    def __init__(self, config: ProjectConfig) -> None:
        self.config = config

    def analyze_scale(self, df: pd.DataFrame, scale: ScaleConfig) -> List[DescriptiveMetrics]:
        """Menghitung statistik deskriptif lengkap untuk ketiga metode pada satu skala."""
        results: List[DescriptiveMetrics] = []
        for col in self.config.method_columns:
            results.append(self._analyze_column(df, col, scale))
        return results

    def _analyze_column(
        self, df: pd.DataFrame, method_col: str, scale: ScaleConfig
    ) -> DescriptiveMetrics:
        series = df[method_col].astype(float)
        n = int(series.count())
        mean = float(series.mean())
        median = float(series.median())
        sd = float(series.std(ddof=1))
        variance = float(series.var(ddof=1))
        minimum = float(series.min())
        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        maximum = float(series.max())
        iqr = q3 - q1
        skewness = float(series.skew())

        # 95% Confidence Interval menggunakan distribusi t-Student (df = n - 1)
        se = sd / np.sqrt(n)
        alpha_ci = 1.0 - self.config.confidence_level
        t_crit = float(stats.t.ppf(1.0 - alpha_ci / 2.0, df=n - 1))
        margin_of_error = t_crit * se
        ci_lower = mean - margin_of_error
        ci_upper = mean + margin_of_error

        # Coefficient of Variation (%) untuk komparasi variabilitas relatif lintas skala
        cv_percent = (sd / mean) * 100.0 if mean != 0 else 0.0

        # Deteksi outlier berbasis metode Tukey IQR (1.5 * IQR)
        lower_fence = q1 - 1.5 * iqr
        upper_fence = q3 + 1.5 * iqr
        outlier_mask = (series < lower_fence) | (series > upper_fence)
        outlier_rows = df.loc[outlier_mask, ["Run", method_col]]

        outliers: List[OutlierDetail] = []
        for _, row in outlier_rows.iterrows():
            val = float(row[method_col])
            direction = "Lower" if val < lower_fence else "Upper"
            outliers.append(
                OutlierDetail(
                    scale_key=scale.key,
                    method_col=method_col,
                    method_label=self.config.method_labels[method_col],
                    run_number=int(row["Run"]),
                    value_ms=val,
                    lower_fence=lower_fence,
                    upper_fence=upper_fence,
                    direction=direction,
                )
            )

        return DescriptiveMetrics(
            scale_key=scale.key,
            scale_label=scale.label,
            method_col=method_col,
            method_label=self.config.method_labels[method_col],
            n=n,
            mean=mean,
            median=median,
            sd=sd,
            variance=variance,
            minimum=minimum,
            q1=q1,
            q3=q3,
            maximum=maximum,
            iqr=iqr,
            skewness=skewness,
            ci_lower=ci_lower,
            ci_upper=ci_upper,
            margin_of_error=margin_of_error,
            cv_percent=cv_percent,
            lower_fence=lower_fence,
            upper_fence=upper_fence,
            outlier_count=len(outliers),
            outliers=outliers,
        )
