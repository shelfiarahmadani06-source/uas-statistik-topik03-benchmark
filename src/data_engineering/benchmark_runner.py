"""Modul referensi benchmarking OOP dengan Strategy Pattern (Tugas Anggota 1).

Digunakan untuk:
1. Mendokumentasikan protokol eksperimen secara reproducible (warm-up, fixed seed, time.perf_counter).
2. Mencatat spesifikasi hardware/software lingkungan uji secara otomatis.
3. Opsional menjalankan live benchmark baru jika diinginkan melalui flag CLI --run-live-benchmark.
"""

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
import gc
import platform
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import scipy


@dataclass(frozen=True)
class SystemEnvironmentInfo:
    """Metadata lingkungan komputasi untuk dokumentasi Bab 3 Metodologi."""
    os_name: str
    os_release: str
    architecture: str
    processor: str
    python_version: str
    numpy_version: str
    pandas_version: str
    scipy_version: str

    @classmethod
    def capture(cls) -> "SystemEnvironmentInfo":
        return cls(
            os_name=platform.system(),
            os_release=platform.release(),
            architecture=platform.machine(),
            processor=platform.processor() or "Tidak terdeteksi oleh platform.processor()",
            python_version=sys.version.split()[0],
            numpy_version=np.__version__,
            pandas_version=pd.__version__,
            scipy_version=scipy.__version__,
        )

    def to_dict(self) -> Dict[str, str]:
        return asdict(self)


class BenchmarkStrategy(ABC):
    """Abstract Base Class (Strategy Pattern) untuk metode komputasi vektor numerik."""

    @property
    @abstractmethod
    def column_name(self) -> str:
        """Nama kolom hasil pengukuran pada DataFrame (ms)."""

    @property
    @abstractmethod
    def display_name(self) -> str:
        """Nama tampilan metode."""

    @abstractmethod
    def prepare_input(self, arr_a: np.ndarray, arr_b: np.ndarray) -> Tuple[object, object]:
        """Menyiapkan struktur data sebelum timer berjalan agar konversi tidak mencemari waktu uji."""

    @abstractmethod
    def execute(self, data_a: object, data_b: object) -> object:
        """Menjalankan operasi perkalian elemen vektor (element-wise multiplication)."""


class ForLoopStrategy(BenchmarkStrategy):
    """Implementasi komputasi vektor menggunakan for-loop Python standar."""

    @property
    def column_name(self) -> str:
        return "For_Loop_ms"

    @property
    def display_name(self) -> str:
        return "For-Loop Native"

    def prepare_input(self, arr_a: np.ndarray, arr_b: np.ndarray) -> Tuple[List[float], List[float]]:
        return arr_a.tolist(), arr_b.tolist()

    def execute(self, data_a: List[float], data_b: List[float]) -> List[float]:
        result: List[float] = []
        for a, b in zip(data_a, data_b):
            result.append(a * b)
        return result


class ListComprehensionStrategy(BenchmarkStrategy):
    """Implementasi komputasi vektor menggunakan Python List Comprehension."""

    @property
    def column_name(self) -> str:
        return "List_Comprehension_ms"

    @property
    def display_name(self) -> str:
        return "List Comprehension"

    def prepare_input(self, arr_a: np.ndarray, arr_b: np.ndarray) -> Tuple[List[float], List[float]]:
        return arr_a.tolist(), arr_b.tolist()

    def execute(self, data_a: List[float], data_b: List[float]) -> List[float]:
        return [a * b for a, b in zip(data_a, data_b)]


class NumPyVectorizedStrategy(BenchmarkStrategy):
    """Implementasi komputasi vektor menggunakan NumPy Vectorization (SIMD / C-backend)."""

    @property
    def column_name(self) -> str:
        return "NumPy_Vectorized_ms"

    @property
    def display_name(self) -> str:
        return "NumPy Vectorized"

    def prepare_input(self, arr_a: np.ndarray, arr_b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        return arr_a, arr_b

    def execute(self, data_a: np.ndarray, data_b: np.ndarray) -> np.ndarray:
        return data_a * data_b


class BenchmarkRunner:
    """Menjalankan protokol benchmarking terkontrol: fixed seed, warm-up, dan repeated measurements."""

    def __init__(
        self,
        strategies: List[BenchmarkStrategy] | None = None,
        random_seed: int = 42,
        warmup_runs: int = 3,
    ) -> None:
        self.strategies = strategies or [
            ForLoopStrategy(),
            ListComprehensionStrategy(),
            NumPyVectorizedStrategy(),
        ]
        self.random_seed = random_seed
        self.warmup_runs = warmup_runs

    def run_benchmark(self, n_elements: int, n_runs: int = 30) -> pd.DataFrame:
        """Menjalankan benchmark untuk satu ukuran input N sebanyak n_runs kali (hasil dalam ms)."""
        rng = np.random.default_rng(self.random_seed)
        arr_a = rng.random(n_elements, dtype=np.float64)
        arr_b = rng.random(n_elements, dtype=np.float64)

        prepared_inputs = {
            strategy.column_name: strategy.prepare_input(arr_a, arr_b)
            for strategy in self.strategies
        }

        # Fase warm-up sebelum pencatatan waktu untuk menstabilkan CPU cache & interpreter
        for strategy in self.strategies:
            in_a, in_b = prepared_inputs[strategy.column_name]
            for _ in range(self.warmup_runs):
                _ = strategy.execute(in_a, in_b)

        records: List[Dict[str, float | int]] = []
        for run_idx in range(1, n_runs + 1):
            row: Dict[str, float | int] = {"Run": run_idx}
            for strategy in self.strategies:
                in_a, in_b = prepared_inputs[strategy.column_name]
                gc.collect()
                start = time.perf_counter()
                _ = strategy.execute(in_a, in_b)
                elapsed_ms = (time.perf_counter() - start) * 1_000.0
                row[strategy.column_name] = round(elapsed_ms, 4)
            records.append(row)

        return pd.DataFrame(records)
