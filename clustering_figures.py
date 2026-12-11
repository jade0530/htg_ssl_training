"""Save clustering figures without changing the underlying labels or assignments."""
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def category_scatter(xy, labels, title, destination):
    labels = labels.astype(str).replace('', 'Unknown')
    most_common = labels.value_counts().head(12).index
    display = labels.where(labels.isin(most_common), 'Other categories')
    fig, ax = plt.subplots(figsize=(7.8, 4.7), layout='constrained')
    palette = plt.get_cmap('tab20')
    for i, label in enumerate(display.value_counts().index):
        points = xy[display.eq(label)]
        color = '#9ca3af' if label in {'Other categories', 'Unannotated', 'Unknown'} else palette(i)
        ax.scatter(*points.T, c=[color], s=max(3, min(20, 20000 / len(xy))), label=label,
                   linewidths=0, alpha=0.8)
    ax.set(xlabel='UMAP 1', ylabel='UMAP 2', title=title, xticks=[], yticks=[])
    ax.legend(loc='center left', bbox_to_anchor=(1, 0.5), frameon=False, fontsize=7, markerscale=1.2)
    fig.savefig(destination, dpi=170)
    plt.close(fig)


def plot_embedding(xy, metadata, composition, output):
    for column, name in [('cell_type', 'CELLxGENE cell type'), ('leiden', 'Leiden cluster'),
                         ('dataset_id', 'Dataset'), ('tissue', 'Tissue')]:
        category_scatter(xy, metadata[column], name, output / f'umap_{column.removesuffix("_id")}.png')
    if composition.empty:
        return
    top_types = composition.sum().nlargest(15).index
    top_clusters = composition.sum(1).nlargest(24).index
    shown = composition.loc[top_clusters, top_types].copy()
    hidden = composition.loc[top_clusters].drop(columns=top_types).sum(1)
    if hidden.any():
        shown['Other cell types'] = hidden
    fractions = shown.div(composition.loc[top_clusters].sum(1), axis=0)
    fig, ax = plt.subplots(figsize=(9, max(3, min(10, len(shown) * 0.34))), layout='constrained')
    image = ax.imshow(fractions, aspect='auto', vmin=0, vmax=1, cmap='Blues')
    ax.set_xticks(range(len(shown.columns)), shown.columns, rotation=50, ha='right', fontsize=8)
    ax.set_yticks(range(len(shown)), shown.index)
    ax.set(xlabel='CELLxGENE cell type', ylabel='Leiden cluster')
    fig.colorbar(image, ax=ax, label='Fraction of annotated cluster cells')
    fig.savefig(output / 'cluster_composition.png', dpi=170)
    plt.close(fig)


def comparison(metrics, output):
    metrics = metrics.set_index('model').reindex(
        [method for method in ('PCA', 'C0', 'C1', 'C2', 'C3', 'H1') if method in set(metrics.model)]
    )
    x = np.arange(len(metrics))
    fig, ax = plt.subplots(figsize=(6.5, 4.0), layout='constrained')
    for offset, metric, color in [(-0.18, 'ari', '#2264a2'), (0.18, 'nmi', '#c76225')]:
        values = metrics[metric].astype(float)
        if values.notna().any():
            ax.bar(x[values.notna()] + offset, values.dropna(), 0.36, label=metric.upper(), color=color)
    ax.set_xticks(x, metrics.index)
    ax.set(ylabel='Agreement with cell-type labels')
    if ax.has_data():
        ax.axhline(0, linewidth=0.7, color='#444444')
        ax.legend(frameon=False)
    else:
        ax.text(0.5, 0.5, 'Fewer than two annotated cell types', transform=ax.transAxes, ha='center')
    fig.savefig(output, dpi=170)
    plt.close(fig)
