"""Modul ekspor ringkasan tabel hasil analisis ke format CSV dan JSON terstruktur."""

import json
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from src.config import ProjectConfig
from src.data_engineering.benchmark_runner import SystemEnvironmentInfo
from src.models.results import ScalabilityReport, ScaleAnalysisBundle


class ResultExporter:
    """Mengekspor seluruh output kuantitatif proyek ke outputs/reports/."""

    def __init__(self, config: ProjectConfig) -> None:
        self.config = config

    def export_all(
        self,
        bundles: Dict[str, ScaleAnalysisBundle],
        scalability: ScalabilityReport,
        env_info: SystemEnvironmentInfo,
    ) -> List[Path]:
        self.config.ensure_directories()
        paths: List[Path] = []

        # 1. Tabel Statistik Deskriptif Lengkap (CSV)
        desc_rows = [
            d.to_flat_dict()
            for scale in self.config.scales
            for d in bundles[scale.key].descriptives
        ]
        desc_path = self.config.reports_dir / "01_statistik_deskriptif_2skala.csv"
        pd.DataFrame(desc_rows).to_csv(desc_path, index=False)
        paths.append(desc_path)

        # 2. Daftar Outlier Terdeteksi (CSV)
        outlier_rows = [
            o.to_dict()
            for scale in self.config.scales
            for d in bundles[scale.key].descriptives
            for o in d.outliers
        ]
        outlier_path = self.config.reports_dir / "02_daftar_outlier_iqr.csv"
        pd.DataFrame(outlier_rows).to_csv(outlier_path, index=False)
        paths.append(outlier_path)

        # 3. Ringkasan Uji Hipotesis & Uji Asumsi (CSV)
        inf_rows: List[Dict[str, Any]] = []
        for scale in self.config.scales:
            inf = bundles[scale.key].inferential
            norm_map = {n.method_col: n for n in inf.normality_results}
            inf_rows.append(
                {
                    "Scale": inf.scale_label,
                    "Shapiro_ForLoop_p": norm_map["For_Loop_ms"].p_value,
                    "Shapiro_ListComp_p": norm_map["List_Comprehension_ms"].p_value,
                    "Shapiro_NumPy_p": norm_map["NumPy_Vectorized_ms"].p_value,
                    "All_Normal": inf.all_normal,
                    "Levene_Stat": inf.homogeneity_result.statistic,
                    "Levene_p": inf.homogeneity_result.p_value,
                    "Homogeneous": inf.homogeneity_result.is_homogeneous,
                    "Selected_Method": inf.selected_method,
                    "Primary_Stat_Name": inf.primary_test.statistic_name,
                    "Primary_Stat": inf.primary_test.statistic_value,
                    "Primary_df": inf.primary_test.df_label,
                    "Primary_Critical": inf.primary_test.critical_value,
                    "Primary_p": inf.primary_test.p_value,
                    "Primary_Decision": inf.primary_test.decision,
                    "Ref_ANOVA_F": inf.reference_anova.statistic_value,
                    "Ref_ANOVA_p": inf.reference_anova.p_value,
                    "Comp_vs_Loop_Wilcoxon_W": inf.comp_vs_loop_wilcoxon_two_sided.statistic_value,
                    "Comp_vs_Loop_Wilcoxon_p_2sided": inf.comp_vs_loop_wilcoxon_two_sided.p_value,
                    "Comp_vs_Loop_Wilcoxon_p_1sided": inf.comp_vs_loop_wilcoxon_one_sided.p_value,
                    "Comp_vs_Loop_Paired_t": inf.comp_vs_loop_paired_t.statistic_value,
                    "Comp_vs_Loop_Paired_t_p": inf.comp_vs_loop_paired_t.p_value,
                    "Sensitivity_Consistent_NoOutliers": inf.sensitivity_check.decision_consistent,
                }
            )
        inf_path = self.config.reports_dir / "03_hasil_uji_hipotesis_2skala.csv"
        pd.DataFrame(inf_rows).to_csv(inf_path, index=False)
        paths.append(inf_path)

        # 4. Ringkasan Dampak Praktis & Effect Size (CSV)
        imp_rows = [bundles[scale.key].practical_impact.to_dict() for scale in self.config.scales]
        imp_path = self.config.reports_dir / "04_dampak_praktis_effect_size.csv"
        pd.DataFrame(imp_rows).to_csv(imp_path, index=False)
        paths.append(imp_path)

        # 5. Tren Skalabilitas Lintas Skala (CSV)
        scale_rows = [
            {
                "Method": t.method_label,
                "Mean_Skala1_100k_ms": t.mean_skala1_ms,
                "Mean_Skala2_1M_ms": t.mean_skala2_ms,
                "Growth_Factor_10x_Input": t.growth_factor,
                "CV_Skala1_pct": t.cv_skala1_pct,
                "CV_Skala2_pct": t.cv_skala2_pct,
                "CV_Delta_pct": t.cv_delta_pct,
            }
            for t in scalability.method_trends
        ]
        scale_path = self.config.reports_dir / "05_skalabilitas_lintas_skala.csv"
        pd.DataFrame(scale_rows).to_csv(scale_path, index=False)
        paths.append(scale_path)

        # 6. Laporan Lengkap JSON (Single Source of Truth)
        full_payload = {
            "project": "UAS Statistik — Topik 03 (2 Skala Input, Kelompok 4 Orang)",
            "team_members": [
                {
                    "nomor": m.nomor,
                    "nama": m.nama,
                    "nim": m.nim,
                    "peran": m.peran,
                    "fokus_tugas": m.fokus_tugas,
                }
                for m in self.config.team_members
            ],
            "environment": env_info.to_dict(),
            "scales": {
                scale.key: {
                    "validation": bundles[scale.key].validation.to_dict(),
                    "descriptives": [d.to_flat_dict() for d in bundles[scale.key].descriptives],
                    "inferential": bundles[scale.key].inferential.to_dict(),
                    "practical_impact": bundles[scale.key].practical_impact.to_dict(),
                }
                for scale in self.config.scales
            },
            "scalability_cross_scale": scalability.to_dict(),
        }
        json_path = self.config.reports_dir / "full_analysis_summary.json"
        json_path.write_text(
            json.dumps(full_payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        paths.append(json_path)

        return paths
