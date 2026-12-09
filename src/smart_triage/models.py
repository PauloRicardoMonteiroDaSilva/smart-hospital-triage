# src/smart_triage/models.py
from dataclasses import dataclass, field
from enum import Enum


class RiskModel(str, Enum):
    LINEAR = "linear"
    EXPONENTIAL = "exponencial"


@dataclass(frozen=True)
class Patient:
    patient_id: str
    name: str
    high_severity_prob: float
    service_minutes: int = 10
    symptoms: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not 0.0 <= self.high_severity_prob <= 1.0:
            raise ValueError(f"Probabilidade fora do intervalo [0, 1]: {self.high_severity_prob}")
        if self.service_minutes <= 0:
            raise ValueError(f"Tempo de atendimento deve ser positivo: {self.service_minutes}")


@dataclass(frozen=True)
class ScheduleResult:
    strategy: str
    risk_model: RiskModel
    ordered_ids: list[str]
    total_risk_cost: float
    expanded_states: int = 0