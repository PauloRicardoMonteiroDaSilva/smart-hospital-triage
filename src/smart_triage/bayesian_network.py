# src/smart_triage/bayesian_network.py
import inspect
import numpy as np
import pandas as pd
from pgmpy.factors.discrete import TabularCPD
from pgmpy.inference import VariableElimination
from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.sampling import BayesianModelSampling

from smart_triage.config import TriageConfig
from smart_triage.models import Patient


class TriageBayesianNetwork:
    def __init__(self, config: TriageConfig = TriageConfig()) -> None:
        self.config = config
        self.symptom_nodes = list(config.clinical_priors.keys())
        self.model = self._build_network()
        self.inference = VariableElimination(self.model)

    def _build_severity_cpt(self) -> TabularCPD:
        num_parents = len(self.symptom_nodes)
        num_combinations = 2**num_parents
        cpt_values = np.zeros((3, num_combinations), dtype=np.float64)
        max_score = sum(self.config.severity_weights[node] for node in self.symptom_nodes)

        for col_idx in range(num_combinations):
            bits = format(col_idx, f"0{num_parents}b")
            risk_score = sum(
                int(bits[pos]) * self.config.severity_weights[node]
                for pos, node in enumerate(self.symptom_nodes)
            )
            risk_factor = risk_score / max_score

            prob_high = min(0.95, risk_factor**1.5)
            prob_low = max(0.05, 1.0 - risk_factor - 0.2) if risk_factor < 0.5 else 0.05
            prob_medium = max(0.0, 1.0 - prob_high - prob_low)

            probs = np.array([prob_low, prob_medium, prob_high], dtype=np.float64)
            cpt_values[:, col_idx] = probs / probs.sum()

        return TabularCPD(
            variable="Gravidade",
            variable_card=3,
            values=cpt_values,
            evidence=self.symptom_nodes,
            evidence_card=[2] * num_parents,
            state_names={
                "Gravidade": ["Baixa", "Media", "Alta"],
                **{node: [0, 1] for node in self.symptom_nodes},
            },
        )

    def _build_network(self) -> DiscreteBayesianNetwork:
        edges = [(node, "Gravidade") for node in self.symptom_nodes]
        network = DiscreteBayesianNetwork(edges)

        marginal_cpds = [
            TabularCPD(
                variable=node,
                variable_card=2,
                values=[[p_absent], [p_present]],
                state_names={node: [0, 1]},
            )
            for node, (p_absent, p_present) in self.config.clinical_priors.items()
        ]
        severity_cpd = self._build_severity_cpt()

        network.add_cpds(*marginal_cpds, severity_cpd)
        if not network.check_model():
            raise ValueError("A estrutura ou as CPTs da Rede Bayesiana são inválidas.")

        return network

    def infer_severity_distribution(self, evidence: dict[str, int]) -> dict[str, float]:
        filtered_evidence = {k: int(v) for k, v in evidence.items() if k in self.symptom_nodes}
        posterior = self.inference.query(variables=["Gravidade"], evidence=filtered_evidence)
        labels = ["Baixa", "Media", "Alta"]
        return {label: float(prob) for label, prob in zip(labels, posterior.values)}

    def predict_high_severity(self, evidence: dict[str, int]) -> float:
        return self.infer_severity_distribution(evidence)["Alta"]

    def sample_patient_cohort(self, cohort_size: int, seed: int | None = None) -> list[Patient]:
        effective_seed = self.config.seed if seed is None else seed
        sampler = BayesianModelSampling(self.model)

        sample_kwargs: dict[str, object] = {"size": cohort_size, "seed": effective_seed}
        if "show_progress" in inspect.signature(sampler.forward_sample).parameters:
            sample_kwargs["show_progress"] = False

        sampled_df = sampler.forward_sample(**sample_kwargs)
        patients: list[Patient] = []

        for idx, row in sampled_df.iterrows():
            symptoms = {node: int(row[node]) for node in self.symptom_nodes}
            prob_high = round(self.predict_high_severity(symptoms), 4)
            patients.append(
                Patient(
                    patient_id=f"PAC-{idx + 1:03d}",
                    name=f"Paciente {idx + 1:03d}",
                    high_severity_prob=prob_high,
                    service_minutes=self.config.default_service_minutes,
                    symptoms=symptoms,
                )
            )
        return patients

    def cohort_to_dataframe(self, patients: list[Patient]) -> pd.DataFrame:
        records = [
            {
                "ID": p.patient_id,
                "Nome": p.name,
                **p.symptoms,
                "Prob_Gravidade_Alta": p.high_severity_prob,
            }
            for p in patients
        ]
        return pd.DataFrame(records)