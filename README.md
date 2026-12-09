# Smart Hospital Triage — Redes Bayesianas & Busca Heurística $A^*$

Sistema híbrido de apoio à decisão clínica que combina **inferência probabilística** (Rede Bayesiana discreta com `pgmpy`) e **otimização combinatória** (algoritmo $A^*$ com heurística admissível) para priorização de filas hospitalares.

## Arquitetura do Projeto

```text
smart-hospital-triage/
├── pyproject.toml
├── requirements.txt
├── scripts/
│   └── run_triage.py
├── src/
│   └── smart_triage/
│       ├── config.py             # Parâmetros clínicos, pesos de gravidade e hiperparâmetros
│       ├── models.py             # Entidades imutáveis (Patient, RiskModel, ScheduleResult)
│       ├── bayesian_network.py   # DAG causal, CPTs, VariableElimination e amostragem conjunta
│       ├── scheduler.py          # Funções de risco, FIFO, Gulosa (WSPT) e A* admissível
│       └── visualization.py      # Exportação do grafo causal e gráficos comparativos
└── tests/
    └── test_triage.py            # Verificação de otimalidade, admissibilidade e consistência