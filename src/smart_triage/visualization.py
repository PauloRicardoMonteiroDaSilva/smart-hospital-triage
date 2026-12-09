# src/smart_triage/visualization.py
from pathlib import Path
import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
from pgmpy.models import DiscreteBayesianNetwork


def plot_bayesian_network_dag(model: DiscreteBayesianNetwork, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    graph = nx.DiGraph()
    graph.add_edges_from(model.edges())

    symptom_nodes = [node for node in model.nodes() if node != "Gravidade"]
    positions: dict[str, tuple[float, float]] = {}

    span = max(1, len(symptom_nodes) - 1)
    for idx, node in enumerate(symptom_nodes):
        x_coord = -1.0 + (2.0 * idx / span) if len(symptom_nodes) > 1 else 0.0
        positions[node] = (x_coord, 1.0)
    positions["Gravidade"] = (0.0, 0.0)

    fig, ax = plt.subplots(figsize=(11, 5.5))
    node_colors = ["#fca5a5" if node == "Gravidade" else "#93c5fd" for node in graph.nodes()]

    nx.draw(
        graph,
        pos=positions,
        ax=ax,
        with_labels=True,
        node_size=3400,
        node_color=node_colors,
        edge_color="#475569",
        font_size=9,
        font_weight="bold",
        arrows=True,
        arrowsize=20,
    )
    ax.set_title("Estrutura Causal da Rede Bayesiana de Triagem", fontsize=13, pad=14)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_benchmark_comparison(df_results: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    df_results[["FIFO (Linear)", "Gulosa (Linear)", "A* (Linear)"]].plot(
        kind="bar",
        ax=axes[0],
        color=["#dc2626", "#f59e0b", "#16a34a"],
        edgecolor="#1e293b",
    )
    axes[0].set_title("Risco Acumulado de Espera — Modelo Linear")
    axes[0].set_ylabel("Custo Total Acumulado")
    axes[0].tick_params(axis="x", rotation=0)
    axes[0].grid(axis="y", alpha=0.3)

    df_results[["FIFO (Exponencial)", "Gulosa (Exponencial)", "A* (Exponencial)"]].plot(
        kind="bar",
        ax=axes[1],
        color=["#dc2626", "#f59e0b", "#16a34a"],
        edgecolor="#1e293b",
    )
    axes[1].set_title("Risco Acumulado de Espera — Modelo Exponencial")
    axes[1].set_ylabel("Custo Total Acumulado")
    axes[1].tick_params(axis="x", rotation=0)
    axes[1].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)