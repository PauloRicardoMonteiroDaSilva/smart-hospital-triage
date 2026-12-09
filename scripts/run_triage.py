# scripts/run_triage.py
import argparse
from pathlib import Path
import time

import pandas as pd

from smart_triage.bayesian_network import TriageBayesianNetwork
from smart_triage.config import TriageConfig
from smart_triage.models import Patient, RiskModel
from smart_triage.scheduler import schedule_a_star, schedule_fifo, schedule_greedy
from smart_triage.visualization import plot_bayesian_network_dag, plot_benchmark_comparison


def simulate_queue_dispatch(
    ordered_ids: list[str],
    patients: list[Patient],
    strategy_name: str,
    delay_seconds: float = 0.0,
) -> None:
    print(f"\n--- Simulação de Chamada: {strategy_name} ---")
    patients_map = {p.patient_id: p for p in patients}
    elapsed = 0

    for pid in ordered_ids:
        patient = patients_map[pid]
        print(
            f"[{elapsed:03d} min] Chamando {patient.name} ({patient.patient_id}) "
            f"| P(Gravidade=Alta): {patient.high_severity_prob:.2%}"
        )
        if delay_seconds > 0.0:
            time.sleep(delay_seconds)
        elapsed += patient.service_minutes


def main() -> None:
    parser = argparse.ArgumentParser(description="Executa inferência Bayesiana e otimização de triagem via A*.")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--cohort-size", type=int, default=100)
    parser.add_argument("--delay", type=float, default=0.0, help="Atraso visual em segundos por chamada na simulação.")
    args = parser.parse_args()

    config = TriageConfig(output_dir=args.output_dir)
    bn = TriageBayesianNetwork(config=config)

    benchmark_evidence = {
        "Febre": 1,
        "Saturacao_O2": 1,
        "Pressao_Arterial": 1,
        "Dor": 1,
        "Idade_Cronica": 1,
    }
    posterior = bn.infer_severity_distribution(benchmark_evidence)
    print("=== Inferência de Referência (Seção 2.4) ===")
    for state, prob in posterior.items():
        print(f"  Gravidade={state}: {prob:.2%}")

    full_cohort = bn.sample_patient_cohort(cohort_size=args.cohort_size, seed=config.seed)
    df_cohort = bn.cohort_to_dataframe(full_cohort)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    df_cohort.to_csv(args.output_dir / "coorte_pacientes_100.csv", index=False)

    scenarios = {
        "Pequeno (6 Pacientes)": full_cohort[:6],
        "Médio (20 Pacientes)": full_cohort[6:26],
    }

    rows = []
    for scenario_name, cohort in scenarios.items():
        fifo_lin = schedule_fifo(cohort, RiskModel.LINEAR, config.exponential_tau)
        greedy_lin = schedule_greedy(cohort, RiskModel.LINEAR, config.exponential_tau)
        astar_lin = schedule_a_star(cohort, RiskModel.LINEAR, config.exponential_tau)

        fifo_exp = schedule_fifo(cohort, RiskModel.EXPONENTIAL, config.exponential_tau)
        greedy_exp = schedule_greedy(cohort, RiskModel.EXPONENTIAL, config.exponential_tau)
        astar_exp = schedule_a_star(cohort, RiskModel.EXPONENTIAL, config.exponential_tau)

        rows.append({
            "Cenário": scenario_name,
            "FIFO (Linear)": round(fifo_lin.total_risk_cost, 2),
            "Gulosa (Linear)": round(greedy_lin.total_risk_cost, 2),
            "A* (Linear)": round(astar_lin.total_risk_cost, 2),
            "FIFO (Exponencial)": round(fifo_exp.total_risk_cost, 2),
            "Gulosa (Exponencial)": round(greedy_exp.total_risk_cost, 2),
            "A* (Exponencial)": round(astar_exp.total_risk_cost, 2),
        })

    df_results = pd.DataFrame(rows).set_index("Cenário")
    print("\n=== Comparativo de Risco Acumulado ===")
    print(df_results.to_string())

    plot_bayesian_network_dag(bn.model, args.output_dir / "rede_bayesiana_dag.png")
    plot_benchmark_comparison(df_results, args.output_dir / "comparativo_risco_triagem.png")

    demo_cohort = scenarios["Pequeno (6 Pacientes)"]
    demo_fifo = schedule_fifo(demo_cohort, RiskModel.LINEAR)
    demo_astar = schedule_a_star(demo_cohort, RiskModel.LINEAR)

    simulate_queue_dispatch(demo_fifo.ordered_ids, demo_cohort, "FIFO", delay_seconds=args.delay)
    simulate_queue_dispatch(demo_astar.ordered_ids, demo_cohort, "A* (Heurística Admissível)", delay_seconds=args.delay)


if __name__ == "__main__":
    main()