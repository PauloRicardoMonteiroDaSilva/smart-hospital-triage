# tests/test_triage.py
from itertools import permutations
import pytest

from smart_triage.bayesian_network import TriageBayesianNetwork
from smart_triage.config import TriageConfig
from smart_triage.models import Patient, RiskModel
from smart_triage.scheduler import (
    admissible_remaining_risk,
    evaluate_schedule,
    schedule_a_star,
    schedule_fifo,
    schedule_greedy,
)


def test_bayesian_network_valid_and_monotonic():
    bn = TriageBayesianNetwork(TriageConfig())
    low_risk = bn.predict_high_severity(
        {"Febre": 0, "Saturacao_O2": 0, "Pressao_Arterial": 0, "Frequencia_Cardiaca": 0, "Dor": 0, "Idade_Cronica": 0}
    )
    high_risk = bn.predict_high_severity(
        {"Febre": 1, "Saturacao_O2": 1, "Pressao_Arterial": 1, "Frequencia_Cardiaca": 1, "Dor": 1, "Idade_Cronica": 1}
    )
    assert 0.0 <= low_risk < high_risk <= 0.95


def test_sampled_cohort_connects_to_scheduler():
    bn = TriageBayesianNetwork(TriageConfig(seed=42))
    cohort = bn.sample_patient_cohort(cohort_size=12, seed=42)
    assert len(cohort) == 12
    assert all(0.0 <= p.high_severity_prob <= 1.0 for p in cohort)

    result = schedule_a_star(cohort[:6], RiskModel.EXPONENTIAL)
    assert len(result.ordered_ids) == 6
    assert set(result.ordered_ids) == {p.patient_id for p in cohort[:6]}


def test_a_star_matches_brute_force_global_optimum():
    patients = [
        Patient("P1", "P1", 0.20, service_minutes=15),
        Patient("P2", "P2", 0.85, service_minutes=10),
        Patient("P3", "P3", 0.50, service_minutes=20),
        Patient("P4", "P4", 0.90, service_minutes=5),
        Patient("P5", "P5", 0.35, service_minutes=10),
    ]
    patients_map = {p.patient_id: p for p in patients}

    for risk_model in (RiskModel.LINEAR, RiskModel.EXPONENTIAL):
        brute_force_best = min(
            evaluate_schedule(perm, patients_map, risk_model=risk_model)
            for perm in permutations(patients_map.keys())
        )
        astar_res = schedule_a_star(patients, risk_model=risk_model)
        fifo_res = schedule_fifo(patients, risk_model=risk_model)

        assert astar_res.total_risk_cost == pytest.approx(brute_force_best, rel=1e-9)
        assert astar_res.total_risk_cost <= fifo_res.total_risk_cost


def test_heuristic_is_strictly_admissible_and_zero_at_terminal():
    patients = [
        Patient("P1", "P1", 0.30, service_minutes=10),
        Patient("P2", "P2", 0.80, service_minutes=15),
        Patient("P3", "P3", 0.60, service_minutes=5),
    ]
    patients_map = {p.patient_id: p for p in patients}

    assert admissible_remaining_risk(frozenset(), patients_map, 20.0, RiskModel.LINEAR) == 0.0
    assert admissible_remaining_risk(frozenset({"P2"}), patients_map, 20.0, RiskModel.LINEAR) == 0.0

    all_ids = frozenset(patients_map.keys())
    h_val = admissible_remaining_risk(all_ids, patients_map, 0.0, RiskModel.EXPONENTIAL)
    optimal = schedule_a_star(patients, RiskModel.EXPONENTIAL).total_risk_cost
    assert h_val <= optimal + 1e-9


def test_a_star_scales_to_20_patients_without_pruning():
    bn = TriageBayesianNetwork(TriageConfig(seed=7))
    cohort_20 = bn.sample_patient_cohort(cohort_size=20, seed=7)

    astar_lin = schedule_a_star(cohort_20, RiskModel.LINEAR)
    greedy_lin = schedule_greedy(cohort_20, RiskModel.LINEAR)
    fifo_lin = schedule_fifo(cohort_20, RiskModel.LINEAR)

    assert len(astar_lin.ordered_ids) == 20
    assert astar_lin.total_risk_cost <= greedy_lin.total_risk_cost + 1e-9
    assert astar_lin.total_risk_cost <= fifo_lin.total_risk_cost + 1e-9