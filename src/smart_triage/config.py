# src/smart_triage/config.py
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class TriageConfig:
    seed: int = 42
    default_service_minutes: int = 10
    exponential_tau: float = 30.0
    output_dir: Path = Path("artifacts")
    clinical_priors: dict[str, tuple[float, float]] = field(
        default_factory=lambda: {
            "Febre": (0.70, 0.30),
            "Saturacao_O2": (0.80, 0.20),
            "Pressao_Arterial": (0.75, 0.25),
            "Frequencia_Cardiaca": (0.85, 0.15),
            "Dor": (0.60, 0.40),
            "Idade_Cronica": (0.65, 0.35),
        }
    )
    severity_weights: dict[str, int] = field(
        default_factory=lambda: {
            "Febre": 1,
            "Saturacao_O2": 3,
            "Pressao_Arterial": 2,
            "Frequencia_Cardiaca": 2,
            "Dor": 1,
            "Idade_Cronica": 2,
        }
    )