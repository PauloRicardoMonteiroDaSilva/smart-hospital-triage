# src/smart_triage/scheduler.py
import heapq
import math
from typing import Sequence

from smart_triage.models import Patient, RiskModel, ScheduleResult


def compute_waiting_risk(
    high_severity_prob: float,
    wait_minutes: float,
    risk_model: RiskModel = RiskModel.LINEAR,
    tau: float = 30.0,
) -> float:
    if wait_minutes <= 0.0:
        return 0.0
    if risk_model == RiskModel.LINEAR:
        return high_severity_prob * wait_minutes
    if risk_model == RiskModel.EXPONENTIAL:
        return high_severity_prob * math.exp(wait_minutes / tau)
    raise ValueError(f"Modelo de risco não suportado: {risk_model}")


def evaluate_schedule(
    ordered_ids: Sequence[str],
    patients_map: dict[str, Patient],
    risk_model: RiskModel = RiskModel.LINEAR,
    tau: float = 30.0,
) -> float:
    total_cost = 0.0
    current_time = 0.0
    remaining = set(ordered_ids)

    for pid in ordered_ids:
        remaining.remove(pid)
        current_time += patients_map[pid].service_minutes
        step_cost = sum(
            compute_waiting_risk(patients_map[rem_id].high_severity_prob, current_time, risk_model, tau)
            for rem_id in remaining
        )
        total_cost += step_cost

    return total_cost


def schedule_fifo(
    patients: Sequence[Patient],
    risk_model: RiskModel = RiskModel.LINEAR,
    tau: float = 30.0,
) -> ScheduleResult:
    patients_map = {p.patient_id: p for p in patients}
    ordered_ids = [p.patient_id for p in patients]
    cost = evaluate_schedule(ordered_ids, patients_map, risk_model=risk_model, tau=tau)
    return ScheduleResult(
        strategy="FIFO",
        risk_model=risk_model,
        ordered_ids=ordered_ids,
        total_risk_cost=cost,
        expanded_states=1,
    )


def schedule_greedy(
    patients: Sequence[Patient],
    risk_model: RiskModel = RiskModel.LINEAR,
    tau: float = 30.0,
) -> ScheduleResult:
    patients_map = {p.patient_id: p for p in patients}
    sorted_patients = sorted(
        patients,
        key=lambda p: (p.high_severity_prob / p.service_minutes, p.high_severity_prob),
        reverse=True,
    )
    ordered_ids = [p.patient_id for p in sorted_patients]
    cost = evaluate_schedule(ordered_ids, patients_map, risk_model=risk_model, tau=tau)
    return ScheduleResult(
        strategy="Gulosa",
        risk_model=risk_model,
        ordered_ids=ordered_ids,
        total_risk_cost=cost,
        expanded_states=1,
    )


def admissible_remaining_risk(
    remaining_ids: frozenset[str],
    patients_map: dict[str, Patient],
    current_time: float,
    risk_model: RiskModel = RiskModel.LINEAR,
    tau: float = 30.0,
) -> float:
    """
    Calcula um limitante inferior admissível e consistente para o risco acumulado
    futuro dos pacientes restantes, ordenando probabilidades em ordem decrescente
    e durações de atendimento em ordem crescente.
    """
    k = len(remaining_ids)
    if k <= 1:
        return 0.0

    rem_patients = [patients_map[pid] for pid in remaining_ids]
    probs_desc = sorted((p.high_severity_prob for p in rem_patients), reverse=True)
    durations_asc = sorted(p.service_minutes for p in rem_patients)

    lower_bound = 0.0
    projected_time = current_time

    for step in range(1, k):
        projected_time += durations_asc[step - 1]
        waiting_prob_sum = sum(probs_desc[step:])
        lower_bound += compute_waiting_risk(waiting_prob_sum, projected_time, risk_model, tau)

    return lower_bound


def schedule_a_star(
    patients: Sequence[Patient],
    risk_model: RiskModel = RiskModel.LINEAR,
    tau: float = 30.0,
) -> ScheduleResult:
    if not patients:
        return ScheduleResult(strategy="A*", risk_model=risk_model, ordered_ids=[], total_risk_cost=0.0)

    patients_map = {p.patient_id: p for p in patients}
    initial_remaining = frozenset(patients_map.keys())
    h_start = admissible_remaining_risk(initial_remaining, patients_map, 0.0, risk_model, tau)

    tie_breaker = 0
    open_heap: list[tuple[float, float, int, float, frozenset[str], list[str]]] = [
        (h_start, 0.0, tie_breaker, 0.0, initial_remaining, [])
    ]
    best_g: dict[tuple[frozenset[str], float], float] = {(initial_remaining, 0.0): 0.0}
    expanded_states = 0

    while open_heap:
        f_cost, g_cost, _, current_time, remaining, path = heapq.heappop(open_heap)
        expanded_states += 1

        if not remaining:
            return ScheduleResult(
                strategy="A*",
                risk_model=risk_model,
                ordered_ids=path,
                total_risk_cost=g_cost,
                expanded_states=expanded_states,
            )

        state_key = (remaining, current_time)
        if g_cost > best_g.get(state_key, float("inf")):
            continue

        for pid in remaining:
            next_remaining = remaining - {pid}
            next_time = current_time + patients_map[pid].service_minutes
            step_cost = sum(
                compute_waiting_risk(patients_map[rem_id].high_severity_prob, next_time, risk_model, tau)
                for rem_id in next_remaining
            )
            next_g = g_cost + step_cost
            next_key = (next_remaining, next_time)

            if next_g < best_g.get(next_key, float("inf")):
                best_g[next_key] = next_g
                h_next = admissible_remaining_risk(next_remaining, patients_map, next_time, risk_model, tau)
                tie_breaker += 1
                heapq.heappush(
                    open_heap,
                    (next_g + h_next, next_g, tie_breaker, next_time, next_remaining, path + [pid]),
                )

    raise RuntimeError("Não foi possível encontrar uma ordenação válida para a fila.")