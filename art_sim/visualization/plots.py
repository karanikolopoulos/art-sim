from collections.abc import Sequence

import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
import seaborn as sns
from matplotlib.figure import Figure
from matplotlib.patches import Patch

PARTITION_COLORS = {"train": "#15bf00", "val": "#ff5d1d", "test": "#efe800"}
METRIC_LABELS = {"ndcg": "nDCG@200", "mrr": "MRR@200"}


def plot_tracks_per_artist(counts: pd.Series) -> Figure:
    """Artists per number of tracks, `counts` being indexed by track count."""
    fig, ax = plt.subplots(figsize=(11, 4), layout="constrained")

    counts.plot.bar(ax=ax, width=0.9, rot=0, logy=True)
    ax.set(xlabel="tracks", ylabel="artists", title="tracks per artist")

    return fig


def plot_degree_distribution(counts: pd.Series) -> Figure:
    """Artists per number of connections, linear and log-log, `counts` being indexed by degree."""
    fig, (linear, loglog) = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")

    linear.bar(counts.index, counts.to_numpy(), width=1.0)
    linear.set(xlabel="connections", ylabel="artists", title="degree distribution")

    loglog.scatter(counts.index, counts.to_numpy(), s=8)
    loglog.set(xscale="log", yscale="log", xlabel="connections", ylabel="artists", title="log-log")

    return fig


def plot_components(graph: nx.Graph, partitions: Sequence[str]) -> Figure:
    """Draw a graph with each artist coloured by its partition, `partitions` being in node order."""
    fig, ax = plt.subplots(figsize=(14, 7), layout="constrained")

    colors = [PARTITION_COLORS[partitions[node]] for node in graph]
    nx.draw(graph, ax=ax, node_color=colors, node_size=60)

    ax.legend(handles=[Patch(color=color, label=name) for name, color in PARTITION_COLORS.items()])
    ax.set_title(f"{graph.number_of_nodes()} artists")

    return fig


def plot_partition_matrix(pairwise: pd.DataFrame) -> Figure:
    """Heatmap of the relations running between each pair of partitions."""
    fig, ax = plt.subplots(figsize=(5, 4), layout="constrained")
    ax.imshow(pairwise, cmap="Blues")

    labels = list(pairwise.columns)
    ax.set(xticks=range(len(labels)), yticks=range(len(labels)), xticklabels=labels, yticklabels=labels)
    for i, row in enumerate(pairwise.itertuples(index=False)):
        for j, count in enumerate(row):
            ax.text(j, i, f"{count:,}", ha="center", va="center")

    ax.set_title("relations between partitions")

    return fig


def plot_most_connected(degree: pd.Series) -> Figure:
    """Horizontal bars of artist degrees, `degree` being indexed by name, the first drawn on top."""
    fig, ax = plt.subplots(figsize=(8, len(degree) / 4), layout="constrained")

    degree.iloc[::-1].plot.barh(ax=ax)
    ax.set(xlabel="connections", ylabel="", title="most connected artists")

    return fig


def plot_sweep(scores: pd.DataFrame, x: str, hue: str, metric: str = "ndcg", title: str = "") -> Figure:
    """Grouped bars of a test metric, averaged over the runs sharing `x` and `hue`, with their spread as error bars.

    Args:
        scores: One row per run, as returned by `load_run_scores`.
        x: Setting along the x axis, e.g. `num_neighbors`.
        hue: Setting that splits each group into bars, e.g. `num_blocks`.
        metric: `ndcg` or `mrr`.
        title: Figure title, typically the feature set.
    """
    fig, ax = plt.subplots(figsize=(14, 5), layout="constrained")
    sns.barplot(scores, x=x, y=metric, hue=hue, errorbar="sd", palette="tab10", ax=ax)

    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.2f", fontsize=8)

    ax.set(xlabel=x.replace("_", " "), ylabel=METRIC_LABELS[metric], title=title)
    sns.move_legend(
        ax, "lower center", bbox_to_anchor=(0.5, 1.05), ncols=scores[hue].nunique(), title=hue.replace("_", " ")
    )

    return fig
