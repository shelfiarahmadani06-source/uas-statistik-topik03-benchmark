"""Entry point utama Pipeline Analisis UAS Statistik — Topik 03 (2 Skala Input)."""

import argparse
from typing import Dict

from src.analysis.descriptive import DescriptiveAnalyzer
from src.analysis.inferential import InferentialAnalyzer
from src.analysis.practical_impact import PracticalImpactAnalyzer
from src.analysis.scalability import CrossScaleAnalyzer
from src.config import ProjectConfig
from src.data_engineering.benchmark_runner import BenchmarkRunner, SystemEnvironmentInfo
from src.data_engineering.loader import DatasetLoader
from src.data_engineering.validator import DataValidator
from src.models.results import ScaleAnalysisBundle
from src.reporting.console_reporter import ConsoleReporter
from src.reporting.excel_filler import ExcelWorksheetFiller
from src.reporting.exporter import ResultExporter
from src.visualization.plotter import BenchmarkVisualizer


class BenchmarkAnalysisPipeline:
    """Orchestrator OOP end-to-end dari pemuatan data hingga pelaporan dan visualisasi."""

    def __init__(self, config: ProjectConfig | None = None) -> None:
        self.config = config or ProjectConfig()
        self.loader = DatasetLoader(self.config)
        self.validator = DataValidator(self.config)
        self.descriptive_analyzer = DescriptiveAnalyzer(self.config)
        self.inferential_analyzer = InferentialAnalyzer(self.config)
        self.practical_analyzer = PracticalImpactAnalyzer(self.config)
        self.scalability_analyzer = CrossScaleAnalyzer(self.config)
        self.visualizer = BenchmarkVisualizer(self.config)
        self.excel_filler = ExcelWorksheetFiller(self.config)
        self.exporter = ResultExporter(self.config)
        self.console = ConsoleReporter(self.config)

    def run(self, run_live_benchmark: bool = False, live_runs: int = 5) -> None:
        """Menjalankan seluruh tahapan analisis pada dataset 2 skala."""
        self.config.ensure_directories()
        env_info = SystemEnvironmentInfo.capture()
        self.console.print_header(env_info)

        # 1. Memuat dataset resmi 2 skala & mengekspor CSV bersih (Anggota 1)
        datasets = self.loader.load_all_scales()
        csv_clean_paths = self.loader.export_clean_csvs(datasets)

        # 2. Analisis lengkap per skala (Anggota 1, 2, 3, 4)
        bundles: Dict[str, ScaleAnalysisBundle] = {}
        for scale in self.config.scales:
            df = datasets[scale.key]
            validation = self.validator.validate(df, scale)
            descriptives = self.descriptive_analyzer.analyze_scale(df, scale)
            inferential = self.inferential_analyzer.analyze_scale(df, scale, descriptives)
            practical = self.practical_analyzer.analyze_scale(df, scale, inferential)

            bundle = ScaleAnalysisBundle(
                scale_key=scale.key,
                scale_label=scale.label,
                n_elements=scale.n_elements,
                validation=validation,
                descriptives=descriptives,
                inferential=inferential,
                practical_impact=practical,
            )
            bundles[scale.key] = bundle
            self.console.print_scale_bundle(bundle)

        # 3. Analisis konsistensi lintas skala — wajib kelompok 4 orang (Anggota 4)
        scalability = self.scalability_analyzer.analyze(
            bundles["skala1_100k"],
            bundles["skala2_1m"],
        )
        self.console.print_scalability(scalability)

        # 4. Pembuatan 6 grafik publikasi 300 DPI (Anggota 4)
        figure_paths = self.visualizer.generate_all_figures(datasets, bundles, scalability)

        # 5. Ekspor tabel CSV, JSON, dan pengisian otomatis salinan Excel
        report_paths = self.exporter.export_all(bundles, scalability, env_info)
        filled_excel_path = self.excel_filler.fill_and_save(bundles, scalability)

        self.console.print_artifacts(
            csv_clean_paths=csv_clean_paths,
            report_paths=report_paths,
            figure_paths=figure_paths,
            filled_excel_path=filled_excel_path,
        )

        # 6. Opsional: jalankan live benchmark protokol referensi di mesin lokal
        if run_live_benchmark:
            print("\n[OPSIONAL] Menjalankan Live Benchmark Referensi (Strategy Pattern)...")
            runner = BenchmarkRunner(
                random_seed=self.config.random_seed,
                warmup_runs=self.config.warmup_runs,
            )
            for scale in self.config.scales:
                live_df = runner.run_benchmark(n_elements=scale.n_elements, n_runs=live_runs)
                out_live = self.config.reports_dir / f"live_benchmark_{scale.key}.csv"
                live_df.to_csv(out_live, index=False)
                print(
                    f"  - {scale.label} ({live_runs} runs) tersimpan di {out_live.relative_to(self.config.base_dir)} | "
                    f"Mean Loop={live_df['For_Loop_ms'].mean():.2f} ms, "
                    f"Comp={live_df['List_Comprehension_ms'].mean():.2f} ms, "
                    f"NumPy={live_df['NumPy_Vectorized_ms'].mean():.3f} ms"
                )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Pipeline Analisis Statistik UAS Topik 03: Loop Native vs. List Comprehension vs. NumPy (2 Skala)."
    )
    parser.add_argument(
        "--run-live-benchmark",
        action="store_true",
        help="Menjalankan skrip benchmark langsung di komputer lokal sebagai validasi protokol eksperimen.",
    )
    parser.add_argument(
        "--live-runs",
        type=int,
        default=5,
        help="Jumlah pengulangan saat mode --run-live-benchmark diaktifkan (default: 5; gunakan 30 untuk replikasi penuh).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    pipeline = BenchmarkAnalysisPipeline()
    pipeline.run(run_live_benchmark=args.run_live_benchmark, live_runs=args.live_runs)
