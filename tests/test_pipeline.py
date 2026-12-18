"""Unit tests untuk memverifikasi akurasi seluruh modul OOP pada proyek UAS Statistik Topik 03."""

import unittest

from src.analysis.descriptive import DescriptiveAnalyzer
from src.analysis.inferential import InferentialAnalyzer
from src.analysis.practical_impact import PracticalImpactAnalyzer
from src.analysis.scalability import CrossScaleAnalyzer
from src.config import ProjectConfig
from src.data_engineering.benchmark_runner import BenchmarkRunner
from src.data_engineering.loader import DatasetLoader
from src.data_engineering.validator import DataValidator
from src.models.results import ScaleAnalysisBundle


class TestTopik03Pipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = ProjectConfig()
        cls.loader = DatasetLoader(cls.config)
        cls.datasets = cls.loader.load_all_scales()
        cls.validator = DataValidator(cls.config)
        cls.desc_analyzer = DescriptiveAnalyzer(cls.config)
        cls.inf_analyzer = InferentialAnalyzer(cls.config)
        cls.prac_analyzer = PracticalImpactAnalyzer(cls.config)
        cls.scale_analyzer = CrossScaleAnalyzer(cls.config)

    def test_validation_passes_both_scales(self) -> None:
        for scale in self.config.scales:
            report = self.validator.validate(self.datasets[scale.key], scale)
            self.assertTrue(report.is_valid)
            self.assertEqual(report.row_count, 30)
            self.assertEqual(report.duplicate_runs, 0)

    def test_descriptive_and_outliers(self) -> None:
        s1 = self.config.scales[0]
        s2 = self.config.scales[1]
        d1 = {d.method_col: d for d in self.desc_analyzer.analyze_scale(self.datasets[s1.key], s1)}
        d2 = {d.method_col: d for d in self.desc_analyzer.analyze_scale(self.datasets[s2.key], s2)}

        self.assertAlmostEqual(d1["For_Loop_ms"].mean, 14.6263, places=3)
        self.assertEqual(d1["For_Loop_ms"].outlier_count, 1)
        self.assertAlmostEqual(d2["For_Loop_ms"].mean, 148.8370, places=3)
        self.assertEqual(d2["For_Loop_ms"].outlier_count, 3)
        self.assertAlmostEqual(d2["NumPy_Vectorized_ms"].mean, 3.7837, places=3)

    def test_inferential_selects_kruskal_and_rejects_h0(self) -> None:
        for scale in self.config.scales:
            df = self.datasets[scale.key]
            descs = self.desc_analyzer.analyze_scale(df, scale)
            inf = self.inf_analyzer.analyze_scale(df, scale, descs)
            self.assertEqual(inf.selected_method, "Kruskal-Wallis")
            self.assertEqual(inf.primary_test.decision, "Tolak H0")
            self.assertLess(inf.primary_test.p_value, 0.05)
            self.assertEqual(inf.comp_vs_loop_wilcoxon_two_sided.decision, "Tolak H0")
            self.assertTrue(inf.sensitivity_check.decision_consistent)

    def test_practical_impact_and_scalability(self) -> None:
        bundles = {}
        for scale in self.config.scales:
            df = self.datasets[scale.key]
            val = self.validator.validate(df, scale)
            descs = self.desc_analyzer.analyze_scale(df, scale)
            inf = self.inf_analyzer.analyze_scale(df, scale, descs)
            prac = self.prac_analyzer.analyze_scale(df, scale, inf)
            bundles[scale.key] = ScaleAnalysisBundle(
                scale.key, scale.label, scale.n_elements, val, descs, inf, prac
            )

        scalability = self.scale_analyzer.analyze(bundles["skala1_100k"], bundles["skala2_1m"])
        self.assertTrue(scalability.decisions_consistent)
        self.assertAlmostEqual(scalability.speedup_numpy_vs_loop_skala1, 33.71, places=1)
        self.assertAlmostEqual(scalability.speedup_numpy_vs_loop_skala2, 39.34, places=1)
        self.assertGreater(scalability.speedup_numpy_vs_loop_skala2, scalability.speedup_numpy_vs_loop_skala1)

    def test_live_benchmark_runner_small(self) -> None:
        runner = BenchmarkRunner(random_seed=42, warmup_runs=1)
        df_live = runner.run_benchmark(n_elements=1_000, n_runs=3)
        self.assertEqual(len(df_live), 3)
        self.assertListEqual(
            list(df_live.columns),
            ["Run", "For_Loop_ms", "List_Comprehension_ms", "NumPy_Vectorized_ms"],
        )


if __name__ == "__main__":
    unittest.main()
