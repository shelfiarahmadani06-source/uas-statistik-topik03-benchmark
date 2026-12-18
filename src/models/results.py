"""Model data terstruktur (OOP Dataclasses) sebagai kontrak antar-modul analisis."""

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class ValidationReport:
    """Hasil validasi integritas dan kebersihan satu dataset benchmark."""
    scale_key: str
    scale_label: str
    row_count: int
    expected_rows: int
    columns_present: List[str]
    missing_values: Dict[str, int]
    duplicate_runs: int
    non_positive_values: Dict[str, int]
    numeric_dtypes_valid: bool
    is_valid: bool
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class OutlierDetail:
    """Detail satu titik data outlier berdasarkan aturan pagar IQR."""
    scale_key: str
    method_col: str
    method_label: str
    run_number: int
    value_ms: float
    lower_fence: float
    upper_fence: float
    direction: str  # "Lower" atau "Upper"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class DescriptiveMetrics:
    """Ringkasan statistik deskriptif lengkap (13 metrik) untuk satu metode pada satu skala."""
    scale_key: str
    scale_label: str
    method_col: str
    method_label: str
    n: int
    mean: float
    median: float
    sd: float
    variance: float
    minimum: float
    q1: float
    q3: float
    maximum: float
    iqr: float
    skewness: float
    ci_lower: float
    ci_upper: float
    margin_of_error: float
    cv_percent: float
    lower_fence: float
    upper_fence: float
    outlier_count: int
    outliers: List[OutlierDetail] = field(default_factory=list)

    def to_flat_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data.pop("outliers", None)
        data["outlier_runs"] = ", ".join(str(o.run_number) for o in self.outliers) if self.outliers else "-"
        return data


@dataclass
class NormalityResult:
    """Hasil uji normalitas Shapiro-Wilk untuk satu metode."""
    method_col: str
    method_label: str
    statistic_w: float
    p_value: float
    is_normal: bool


@dataclass
class HomogeneityResult:
    """Hasil uji homogenitas varians Levene's Test antar metode."""
    statistic: float
    p_value: float
    is_homogeneous: bool


@dataclass
class OmnibusTestResult:
    """Hasil uji hipotesis utama (>2 kelompok): Kruskal-Wallis atau One-Way ANOVA."""
    test_name: str
    statistic_name: str
    statistic_value: float
    df_label: str
    critical_value: float
    p_value: float
    alpha: float
    decision: str  # "Tolak H0" atau "Gagal Tolak H0"


@dataclass
class PairwiseTestResult:
    """Hasil uji lanjut berpasangan (Comp vs. Loop maupun pasangan lainnya)."""
    comparison_label: str
    test_name: str
    alternative: str
    statistic_name: str
    statistic_value: float
    df: Optional[int]
    critical_value: Optional[float]
    p_value: float
    p_adjusted: Optional[float]
    decision: str


@dataclass
class SensitivityCheckResult:
    """Uji sensitivitas dengan vs. tanpa outlier untuk memverifikasi ketangguhan keputusan."""
    removed_outlier_runs: List[int]
    kruskal_h_without_outliers: float
    kruskal_p_without_outliers: float
    decision_consistent: bool


@dataclass
class InferentialReport:
    """Paket lengkap hasil uji asumsi, uji utama, uji lanjut, dan sensitivitas pada satu skala."""
    scale_key: str
    scale_label: str
    alpha: float
    h0_statement: str
    h1_statement: str
    normality_results: List[NormalityResult]
    all_normal: bool
    homogeneity_result: HomogeneityResult
    selected_method: str  # "Kruskal-Wallis" atau "One-Way ANOVA"
    selection_rationale: str
    primary_test: OmnibusTestResult
    reference_anova: OmnibusTestResult
    reference_kruskal: OmnibusTestResult
    comp_vs_loop_diff_shapiro_p: float
    comp_vs_loop_wilcoxon_two_sided: PairwiseTestResult
    comp_vs_loop_wilcoxon_one_sided: PairwiseTestResult
    comp_vs_loop_paired_t: PairwiseTestResult
    posthoc_bonferroni: List[PairwiseTestResult]
    posthoc_tukey: List[PairwiseTestResult]
    sensitivity_check: SensitivityCheckResult

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class PracticalImpactResult:
    """Metrik signifikansi praktis: penghematan waktu, speedup, dan effect size."""
    scale_key: str
    scale_label: str
    savings_numpy_vs_loop_pct: float
    savings_numpy_vs_comp_pct: float
    savings_comp_vs_loop_pct: float
    speedup_numpy_vs_loop: float
    speedup_numpy_vs_comp: float
    speedup_comp_vs_loop: float
    cohens_d_loop_vs_comp_pooled: float
    cohens_dz_loop_vs_comp_paired: float
    cohens_d_loop_vs_numpy_pooled: float
    cohens_d_comp_vs_numpy_pooled: float
    eta_squared_anova: float
    epsilon_squared_kruskal: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class MethodScalingTrend:
    """Tren perubahan waktu dan variabilitas satu metode saat input naik 10x lipat."""
    method_col: str
    method_label: str
    mean_skala1_ms: float
    mean_skala2_ms: float
    growth_factor: float
    expected_linear_factor: float
    cv_skala1_pct: float
    cv_skala2_pct: float
    cv_delta_pct: float


@dataclass
class ScalabilityReport:
    """Analisis konsistensi lintas skala (wajib untuk kelompok 4 orang)."""
    input_growth_ratio: float
    decision_skala1: str
    decision_skala2: str
    decisions_consistent: bool
    pairwise_decisions_consistent: bool
    speedup_numpy_vs_loop_skala1: float
    speedup_numpy_vs_loop_skala2: float
    speedup_gain_pct: float
    savings_skala1_pct: float
    savings_skala2_pct: float
    method_trends: List[MethodScalingTrend]
    synthesis_narrative: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ScaleAnalysisBundle:
    """Kumpulan lengkap hasil analisis untuk satu skala."""
    scale_key: str
    scale_label: str
    n_elements: int
    validation: ValidationReport
    descriptives: List[DescriptiveMetrics]
    inferential: InferentialReport
    practical_impact: PracticalImpactResult
