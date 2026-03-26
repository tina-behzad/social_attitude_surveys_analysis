import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
import plotly.graph_objects as go
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns
from constants.likert_mappings import SURVEY_LIKERT_MAP


def plot_two_surveys_means_by_label_stacked(
    data: pd.DataFrame,
    lit_question_cols: list[str],
    gpt_question_cols: list[str],
    label_col: str = "Label",
    personas_order: list[str] = None,
    palette: list[str] = None,
    fig_title: str = "Mean response per question by persona label",
    figsize=(18, 12),
    save_path: str | None = None,
    normalize: str = "minmax"
):


    df = data.copy()
    df[label_col] = pd.Categorical(df[label_col], categories=personas_order, ordered=True)

    # ✅ counts per label for legend
    label_counts = (
        df[label_col]
        .value_counts()
        .reindex(personas_order)
        .fillna(0)
        .astype(int)
    )
    label_with_n = {lbl: f"{lbl} (n={label_counts[lbl]})" for lbl in personas_order}
    all_q_cols = list(dict.fromkeys(lit_question_cols + gpt_question_cols))  # preserve order, unique

    if normalize == "zscore":
        # per-question z-score across ALL users: (x - mean) / std
        mu = df[all_q_cols].mean(axis=0)
        sigma = df[all_q_cols].std(axis=0, ddof=0).replace(0, np.nan)
        df[all_q_cols] = (df[all_q_cols] - mu) / sigma
    elif normalize == "minmax":
        # per-question min-max to [0,1]
        qmin = df[all_q_cols].min(axis=0)
        qmax = df[all_q_cols].max(axis=0)
        rng = (qmax - qmin).replace(0, np.nan)
        df[all_q_cols] = (df[all_q_cols] - qmin) / rng
    else:
        raise ValueError("normalize must be 'zscore' or 'minmax'")

    constant_cols = df[all_q_cols].columns[df[all_q_cols].isna().all()].tolist()
    if constant_cols:
        print("Dropping constant columns after normalization:", constant_cols)
        lit_question_cols = [c for c in lit_question_cols if c not in constant_cols]
        gpt_question_cols = [c for c in gpt_question_cols if c not in constant_cols]
        all_q_cols = [c for c in all_q_cols if c not in constant_cols]
    def _means_matrix(question_cols: list[str]) -> pd.DataFrame:
        long = df[[label_col] + question_cols].melt(
            id_vars=[label_col],
            value_vars=question_cols,
            var_name="question",
            value_name="value",
        )
        q_to_num = {q: i + 1 for i, q in enumerate(question_cols)}
        long["qnum"] = long["question"].map(q_to_num)

        means = (
            long.groupby([label_col, "qnum"], observed=True)["value"]
            .mean()
            .reset_index()
        )
        mat = means.pivot(index="qnum", columns=label_col, values="value").reindex(
            columns=personas_order
        )
        return mat

    def _plot_grouped(ax, mat: pd.DataFrame, title: str):
        n_questions = mat.shape[0]
        x = np.arange(1, n_questions + 1)
        n_groups = len(personas_order)
        width = 0.8 / n_groups

        for i, (label, color) in enumerate(zip(personas_order, palette)):
            offsets = x - 0.4 + (i + 0.5) * width
            ax.bar(
                offsets,
                mat[label].values,
                width=width,
                label=label_with_n[label],   # ✅ legend includes (n=...)
                color=color,
            )

        ax.set_xticks(x)
        ax.set_xticklabels([str(i) for i in x])
        ax.set_xlabel("Question number")
        ax.set_ylabel("Mean response")
        ax.set_title(title)

    plt.rcParams.update({
        'font.size': 20,
        'axes.titlesize': 20,
        'axes.labelsize': 20,
        'xtick.labelsize': 20,
        'ytick.labelsize': 20,
    })
    lit_mat = _means_matrix(lit_question_cols)
    gpt_mat = _means_matrix(gpt_question_cols)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize, sharey=False)
    # fig.suptitle(fig_title, y=0.98, fontsize=14)

    _plot_grouped(ax1, lit_mat, "Human Baseline Survey (top)")
    _plot_grouped(ax2, gpt_mat, "GPT survey (bottom)")

    # One shared legend (right side)
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper right', bbox_to_anchor=(1, 1.05), fontsize=13)

    plt.tight_layout(rect=[0, 0, 0.88, 0.96])

    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches="tight")




def plot_lit_vs_gpt_survey_boxplots(
    df: pd.DataFrame,
    lit_cols: list[str],
    gpt_cols: list[str],
    lit_color: str = "#CD5C5C",   # you can change
    gpt_color: str = "#6082B6",   # you can change
    figsize=(12, 5),
    title: str = "Survey ratings: Literature vs GPT",
    save_path: str | None = None,
):


    # Pretty titles in the exact order you specified (applies to both lists)
    pretty_titles = [
        "ambiguity",
        "bias",
        "relevance",
        "over-specificity",
    ]

    if len(lit_cols) != 4 or len(gpt_cols) != 4:
        raise ValueError("lit_cols and gpt_cols must each contain exactly 4 columns.")

    def normalize_likert_strings(df_subset: pd.DataFrame) -> pd.DataFrame:
        df_clean = df_subset.copy()

        for col in df_clean.columns:
            df_clean[col] = (
                df_clean[col]
                .astype(str)
                .str.strip()
                .replace({"": np.nan, "nan": np.nan})
            )

        return df_clean
    # Map strings -> numeric, preserving order
    lit_vals = normalize_likert_strings(df[lit_cols]).replace(SURVEY_LIKERT_MAP)
    gpt_vals = normalize_likert_strings(df[gpt_cols]).replace(SURVEY_LIKERT_MAP)
    # Safety: check for unmapped values
    before_lit = lit_vals.shape[0]
    before_gpt = gpt_vals.shape[0]

    lit_vals = lit_vals.dropna()
    gpt_vals = gpt_vals.dropna()

    after_lit = lit_vals.shape[0]
    after_gpt = gpt_vals.shape[0]

    print(f"Lit dropped {before_lit - after_lit} rows due to NaNs")
    print(f"GPT dropped {before_gpt - after_gpt} rows due to NaNs")
    if lit_vals.isna().any().any() or gpt_vals.isna().any().any():
        bad_lit = {c: df.loc[lit_vals[c].isna(), c].unique().tolist() for c in lit_cols}
        bad_gpt = {c: df.loc[gpt_vals[c].isna(), c].unique().tolist() for c in gpt_cols}
        raise ValueError(
            "Found unmapped Likert strings.\n"
            f"Bad lit values by col: {bad_lit}\n"
            f"Bad gpt values by col: {bad_gpt}"
        )

    fig, ax = plt.subplots(figsize=figsize)

    # positions: two boxes per metric (lit then gpt), grouped by metric index
    base = np.arange(1, 5)          # 1..4 metrics
    offset = 0.18
    pos_lit = base - offset
    pos_gpt = base + offset

    # Build data arrays in the same metric order
    lit_data = [lit_vals[c].astype(float).values for c in lit_cols]
    gpt_data = [gpt_vals[c].astype(float).values for c in gpt_cols]

    # Plot lit
    b1 = ax.boxplot(
        lit_data,
        positions=pos_lit,
        widths=0.30,
        patch_artist=True,
        showfliers=False,
    )
    for patch in b1["boxes"]:
        patch.set_facecolor(lit_color)

    # Plot gpt
    b2 = ax.boxplot(
        gpt_data,
        positions=pos_gpt,
        widths=0.30,
        patch_artist=True,
        showfliers=False,
    )
    for patch in b2["boxes"]:
        patch.set_facecolor(gpt_color)

    # Ax formatting
    ax.set_xticks(base)
    ax.set_xticklabels(pretty_titles, rotation=20, ha="right")
    ax.set_ylabel("Rating (1=Not at all … 5=Extremely)")
    ax.set_title(title)

    # Legend
    ax.legend(
        [b1["boxes"][0], b2["boxes"][0]],
        ["Literature survey", "GPT survey"],
        loc="upper right",
        frameon=False,
    )

    ax.set_ylim(0.5, 5.5)
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches="tight")




def plot_k_selection(k_range, silhouettes, inertias, title, save_path):
    fig, ax1 = plt.subplots(figsize=(7, 4))

    l1, = ax1.plot(
        k_range, silhouettes,
        marker="o",
        label="Silhouette score"
    )
    ax1.set_xlabel("k")
    ax1.set_ylabel("Silhouette score")
    ax1.set_title(title)

    ax2 = ax1.twinx()
    l2, = ax2.plot(
        k_range, inertias,
        linestyle="--",
        label="Inertia"
    )
    ax2.set_ylabel("Inertia")

    # combined legend
    ax1.legend(
        handles=[l1, l2],
        loc="best",
        frameon=False
    )

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")


def plot_gmm_selection(k_range, bic_values, title, save_path):
    plt.figure(figsize=(7, 4))
    plt.plot(k_range, bic_values, marker="o")
    plt.xlabel("k")
    plt.ylabel("BIC")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")


def plot_dbi(k_range, dbi_vals, title, save_path):
    plt.figure(figsize=(7,4))
    plt.plot(list(k_range), dbi_vals, marker="o")
    plt.xlabel("k")
    plt.ylabel("Davies–Bouldin Index")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")


def plot_pca_curves(lit_var, lit_cum, gpt_var, gpt_cum,
                    lit_title="Literature survey", gpt_title="GPT survey",
                    save_path: str | None = None):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    # Explained variance per PC
    axes[0, 0].plot(range(1, len(lit_var) + 1), lit_var, marker="o")
    axes[0, 0].set_title(f"{lit_title}: explained variance per PC")
    axes[0, 0].set_xlabel("PC index")
    axes[0, 0].set_ylabel("Explained variance ratio")

    axes[1, 0].plot(range(1, len(gpt_var) + 1), gpt_var, marker="o")
    axes[1, 0].set_title(f"{gpt_title}: explained variance per PC")
    axes[1, 0].set_xlabel("PC index")
    axes[1, 0].set_ylabel("Explained variance ratio")

    # Cumulative explained variance
    axes[0, 1].plot(range(1, len(lit_cum) + 1), lit_cum, marker="o")
    axes[0, 1].axhline(0.7, linestyle="--", alpha=0.6)
    axes[0, 1].axhline(0.8, linestyle="--", alpha=0.6)
    axes[0, 1].set_title(f"{lit_title}: cumulative explained variance")
    axes[0, 1].set_xlabel("# PCs")
    axes[0, 1].set_ylabel("Cumulative explained variance")

    axes[1, 1].plot(range(1, len(gpt_cum) + 1), gpt_cum, marker="o")
    axes[1, 1].axhline(0.7, linestyle="--", alpha=0.6)
    axes[1, 1].axhline(0.8, linestyle="--", alpha=0.6)
    axes[1, 1].set_title(f"{gpt_title}: cumulative explained variance")
    axes[1, 1].set_xlabel("# PCs")
    axes[1, 1].set_ylabel("Cumulative explained variance")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches="tight")


def plot_cluster_sankey(
    labels_a,
    labels_b,
    title="Cluster movement (A → B)",
    persona_order=None,
    cluster_order=None,
    a_name="A",
    b_name="B",
    a_colors=None,              # NEW
    b_colors=None,
    a_display_labels=None,      # NEW
    b_display_labels=None,      # optional symmetry
    save_path=None
):

    a = pd.Series(labels_a)
    b = pd.Series(labels_b)

    if len(a) != len(b):
        raise ValueError("Length mismatch")

    # ---- FORCE ORDER ----
    if cluster_order is None:
        cluster_order = sorted(a.unique())
    if persona_order is None:
        persona_order = sorted(b.unique())

    # ---- DISPLAY LABELS ----
    if a_display_labels is None:
        left_nodes = [f"{a_name}:{x}" for x in cluster_order]
    else:
        if len(a_display_labels) != len(cluster_order):
            raise ValueError("a_display_labels must match cluster_order length")
        left_nodes = a_display_labels

    if b_display_labels is None:
        right_nodes = [f"{b_name}:{x}" for x in persona_order]
    else:
        if len(b_display_labels) != len(persona_order):
            raise ValueError("b_display_labels must match persona_order length")
        right_nodes = b_display_labels

    node_labels = left_nodes + right_nodes

    # ---- NODE COLORS ----
    if a_colors is not None:
        if len(a_colors) != len(cluster_order):
            raise ValueError("a_colors must match cluster_order length")
        left_colors = a_colors
    else:
        left_colors = ["lightgray"] * len(cluster_order)

    if b_colors is not None:
        right_colors = b_colors
    else:
        right_colors = ["lightgray"] * len(persona_order)

    node_colors = left_colors + right_colors

    # ---- INDEX MAPPING ----
    a_idx = {cat: i for i, cat in enumerate(cluster_order)}
    b_idx = {cat: i + len(cluster_order) for i, cat in enumerate(persona_order)}

    # ---- COUNT FLOWS ----
    flows = (
        pd.DataFrame({"A": a, "B": b})
        .groupby(["A", "B"])
        .size()
        .reset_index(name="count")
    )

    flows = flows[
        flows["A"].isin(cluster_order) &
        flows["B"].isin(persona_order)
    ]

    sources = [a_idx[row.A] for row in flows.itertuples(index=False)]
    targets = [b_idx[row.B] for row in flows.itertuples(index=False)]
    values = flows["count"].tolist()

    fig = go.Figure(
        data=[go.Sankey(
            node=dict(
                label=node_labels,
                color=node_colors,
                pad=15,
                thickness=18
            ),
            link=dict(
                source=sources,
                target=targets,
                value=values
            )
        )]
    )

    fig.update_layout(title_text=title, font_size=12)

    if save_path:
        fig.write_image(save_path, width=1100, height=600)


def cluster_answer_box_plots(question_cols_human, question_cols_gpt, save_path, human_sub, gpt_sub, cluster_id, n_group, title_prefix):
    fig, axes = plt.subplots(1, 2, figsize=(max(10, len(question_cols_human) * 0.5), 5), sharey=True)

    # GPT subplot
    gpt_data = [gpt_sub[col].dropna().values for col in question_cols_gpt]
    axes[0].boxplot(gpt_data, tick_labels=question_cols_gpt)
    axes[0].set_title(f"GPT Survey - Cluster {cluster_id} (n={n_group})")
    axes[0].set_xlabel("Questions")
    axes[0].set_ylabel("Answer Distribution")
    axes[0].tick_params(axis='x', rotation=90)

    # Human subplot
    human_data = [human_sub[col].dropna().values for col in question_cols_human]
    axes[1].boxplot(human_data, tick_labels=question_cols_human)
    axes[1].set_title(f"Human Survey - Cluster {cluster_id} (n={n_group})")
    axes[1].set_xlabel("Questions")
    axes[1].tick_params(axis='x', rotation=90)

    fig.suptitle(f"{title_prefix} {cluster_id}", y=1.02)
    plt.tight_layout()

    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()



def transition_matrix_heatmap(
    mat,
    row_display_names=None,
    col_display_names=None,
    normalize=True,
    figsize=(8, 6),
    title=None,
    save_path=None,
    annot=True
):
    """
    rows = labels_a
    cols = labels_b

    Parameters
    ----------
    labels_a, labels_b : array-like
        Input labels of same length
    row_order : list or None
        Desired row order based on original row labels
    col_order : list or None
        Desired column order based on original column labels
    row_display_names : list or None
        Names to display on heatmap rows, in the same order as row_order
    col_display_names : list or None
        Names to display on heatmap columns, in the same order as col_order
    normalize : bool
        If True, row-normalize the matrix
    save_path : str or None
        If provided, save figure to this path
    annot : bool
        If True, show values inside cells
    """


    plot_mat = mat.copy()

    if row_display_names is not None:
        if len(row_display_names) != len(plot_mat.index):
            raise ValueError("row_display_names must have same length as number of rows in the matrix")
        plot_mat.index = row_display_names

    if col_display_names is not None:
        if len(col_display_names) != len(plot_mat.columns):
            raise ValueError("col_display_names must have same length as number of columns in the matrix")
        plot_mat.columns = col_display_names

    gray_green = LinearSegmentedColormap.from_list(
        "gray_green",
        ["#d3d3d3", "#008000"]
    )

    plt.figure(figsize=figsize)
    sns.heatmap(
        plot_mat,
        cmap=gray_green,
        vmin=0,
        vmax=1,
        annot=annot,
        fmt=".2f" if normalize else "d",
        cbar=True
    )

    plt.title(title if title else "Transition Matrix Heatmap")
    plt.xlabel("Columns")
    plt.ylabel("Rows")
    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
