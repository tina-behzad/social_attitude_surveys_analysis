import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.metrics import silhouette_score, davies_bouldin_score, adjusted_rand_score, normalized_mutual_info_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder


def standardize( X: pd.DataFrame):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X.values)
    return X_scaled


def kmeans_coarse_split(X, random_state=42, n_init=20):
    km = KMeans(n_clusters=2, random_state=random_state, n_init=n_init)
    return km.fit_predict(X)  # 0/1

def select_lpa_k_by_bic(
    X_sub,
    k_candidates=range(1, 3),
    covariance_type="diag",
    random_state=42,
    plot=False,
    title=None
):
    """
    Returns:
        best_k,
        bic_table (pd.DataFrame),
        fitted_best_model
    """

    rows = []
    best = None
    best_k = None
    best_model = None

    for k in k_candidates:
        gmm = GaussianMixture(
            n_components=k,
            covariance_type=covariance_type,
            random_state=random_state,
            n_init=20,
            reg_covar=1e-6
        )
        gmm.fit(X_sub)

        bic = gmm.bic(X_sub)
        aic = gmm.aic(X_sub)

        rows.append({"k": k, "bic": bic, "aic": aic})

        if best is None or bic < best:
            best = bic
            best_k = k
            best_model = gmm

    bic_table = pd.DataFrame(rows).sort_values("k").reset_index(drop=True)

    # ---- BIC Plot ----
    if plot:
        plt.figure(figsize=(6, 4))
        plt.plot(bic_table["k"], bic_table["bic"], marker="o")
        plt.scatter(best_k, best, s=100)
        plt.xlabel("Number of Profiles (k)")
        plt.ylabel("BIC")
        plt.title(title if title else "BIC Model Selection")
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.show()

    return best_k, bic_table, best_model

def two_stage_kmeans_then_lpa(
    X,
    k_candidates=range(1, 3),
    covariance_type="full",
    random_state=42
):
    """
    Returns:
      coarse_labels: (n,) 0/1 from kmeans
      fine_labels:   (n,) global subcluster ids (unique across both coarse groups)
      details: dict with per-coarse-cluster BIC tables, chosen k, etc.
    """
    X = np.asarray(X)
    n = X.shape[0]

    coarse = kmeans_coarse_split(X, random_state=random_state)
    fine = np.full(n, fill_value=-1, dtype=int)

    details = {"coarse": {}, "mapping": {}}
    next_global_id = 0

    for c in [0, 1]:
        idx = np.where(coarse == c)[0]
        Xc = X[idx]

        best_k, bic_table, best_model = select_lpa_k_by_bic(
            Xc,
            k_candidates=k_candidates,
            covariance_type=covariance_type,
            random_state=random_state
        )

        sub = best_model.predict(Xc)  # 0..best_k-1 within this coarse cluster

        # Make subcluster ids globally unique (so you can sankey/transition easily)
        global_ids = sub + next_global_id
        fine[idx] = global_ids

        details["coarse"][c] = {
            "n_points": len(idx),
            "best_k": best_k,
            "bic_table": bic_table,
            "model": best_model,
            "global_id_offset": next_global_id
        }
        details["mapping"][c] = {
            "local_subcluster_ids": list(range(best_k)),
            "global_subcluster_ids": list(range(next_global_id, next_global_id + best_k))
        }

        next_global_id += best_k

    return coarse, fine, details


def kmeans_k_scan(X, k_range=range(2, 11), random_state=42):
    silhouettes = []
    inertias = []

    for k in k_range:
        km = KMeans(n_clusters=k, n_init=20, random_state=random_state)
        labels = km.fit_predict(X)
        silhouettes.append(silhouette_score(X, labels))
        inertias.append(km.inertia_)

    return silhouettes, inertias

def gmm_k_scan(X, k_range=range(2, 11), random_state=42):
    bics = []
    for k in k_range:
        gmm = GaussianMixture(n_components=k, random_state=random_state)
        gmm.fit(X)
        bics.append(gmm.bic(X))
    return bics

def dbi_scan_kmeans(X: np.ndarray, k_range=range(2, 11), random_state=42):
    dbis = []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=20, random_state=random_state)
        labels = km.fit_predict(X)
        dbis.append(davies_bouldin_score(X, labels))
    return dbis


def bootstrap_cluster_stability_ari(
    x,
    k: int,
    n_boot: int = 200,
    sample_frac: float = 0.8,
    random_state: int = 42,
    n_init: int = 20,
):
    """
    Stability under resampling via bootstrap/subsample:
      - sample users with replacement (bootstrap)
      - recluster each sample
      - compute ARI on the overlap between two bootstrap runs
        (using two independent clusterings per iteration)

    Returns:
      aris: np.ndarray of length n_boot (ARI values)
    """
    rng = np.random.default_rng(random_state)
    n = x.shape[0]
    m = max(2, int(round(sample_frac * n)))

    aris = np.empty(n_boot, dtype=float)

    for b in range(n_boot):
        # two independent bootstrap samples (with replacement)
        idx1 = rng.integers(0, n, size=m)
        idx2 = rng.integers(0, n, size=m)

        # fit k-means on each sample
        km1 = KMeans(n_clusters=k, n_init=n_init, random_state=rng.integers(0, 1_000_000))
        km2 = KMeans(n_clusters=k, n_init=n_init, random_state=rng.integers(0, 1_000_000))

        lab1 = km1.fit_predict(x[idx1])
        lab2 = km2.fit_predict(x[idx2])

        # ARI needs labels for the SAME items -> compute on overlap users
        # Use user indices as IDs; overlap defined by intersection of sampled indices
        common = np.intersect1d(idx1, idx2, assume_unique=False)

        if common.size < k:  # too little overlap to compare meaningfully
            aris[b] = np.nan
            continue

        # For each common user, take its first occurrence label in each bootstrap sample
        # (consistent mapping from user -> assigned cluster in that run)
        pos1 = {u: np.where(idx1 == u)[0][0] for u in common}
        pos2 = {u: np.where(idx2 == u)[0][0] for u in common}

        y1 = np.array([lab1[pos1[u]] for u in common])
        y2 = np.array([lab2[pos2[u]] for u in common])

        aris[b] = adjusted_rand_score(y1, y2)

    # drop NaNs if any
    aris_clean = aris[~np.isnan(aris)]
    return aris_clean



def pca_variance_and_erank(x_std):
    """
    Returns:
      var_ratio: explained_variance_ratio_ (array length = #cols)
      cum_ratio: cumulative explained variance
      erank: effective rank based on variance ratios
    """

    pca = PCA()
    pca.fit(x_std)

    var_ratio = pca.explained_variance_ratio_
    cum_ratio = np.cumsum(var_ratio)

    # effective rank = exp(entropy(var_ratio))
    p = var_ratio[var_ratio > 0]
    erank = float(np.exp(-(p * np.log(p)).sum()))

    return var_ratio, cum_ratio, erank

def transition_matrix(lit_labels, gpt_labels, normalize: bool = True):
    df = pd.DataFrame({
        "lit_cluster": lit_labels,
        "gpt_cluster": gpt_labels
    })

    mat = pd.crosstab(
        df["lit_cluster"],
        df["gpt_cluster"],
        normalize="index" if normalize else False
    )

    return mat

def feature_based_r2(X: pd.DataFrame, y: pd.Series, alpha=1.0):
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("ridge", Ridge(alpha=alpha)),
    ])
    scores = cross_val_score(pipe, X, y, cv=5, scoring="r2")
    return scores.mean(), scores.std()

def cluster_based_r2(cluster_labels, y):
    enc = OneHotEncoder(drop="first", sparse_output=False)
    Z = enc.fit_transform(cluster_labels.reshape(-1, 1))

    model = LinearRegression()
    scores = cross_val_score(model, Z, y, cv=5, scoring="r2")
    return scores.mean(), scores.std()

def cluster_entropy(cluster_labels, normalize=True):
    """
    Computes entropy of cluster assignment distribution.
    """
    labels, counts = np.unique(cluster_labels, return_counts=True)
    p = counts / counts.sum()

    H = -np.sum(p * np.log(p))

    if normalize:
        H /= np.log(len(labels))

    return H

def mi_per_question(data: pd.DataFrame, question_cols: list[str], cluster_labels):
    """
    Computes normalized mutual information between each question and cluster labels.
    Returns a DataFrame sorted by MI.
    """
    rows = []

    for q in question_cols:
        mi = normalized_mutual_info_score(
            data[q].values,
            cluster_labels
        )
        rows.append({
            "question": q,
            "nmi_with_cluster": mi
        })

    out = pd.DataFrame(rows).sort_values(
        "nmi_with_cluster", ascending=False
    ).reset_index(drop=True)

    return out


def general_transition_matrix(labels_a, labels_b, col_b_order=None, col_a_order=None):
    """
    rows = labels_a
    cols = labels_b
    """

    df = pd.DataFrame({
        "A": labels_a,
        "B": labels_b
    })

    mat = pd.crosstab(df["A"], df["B"])

    # Apply row order
    if col_a_order is not None:
        mat = mat.reindex(index=col_a_order, fill_value=0)

    # Apply column order
    if col_b_order is not None:
        mat = mat.reindex(columns=col_b_order, fill_value=0)

    # Row-normalize
    mat = mat.div(mat.sum(axis=1), axis=0)

    return mat


def run_kmeans(X, k=6, random_state=42):
    model = KMeans(n_clusters=k, n_init=50, random_state=random_state)
    return model.fit_predict(X)

def _consensus_gmm_subclustering(X_sub,fine_random_states,covariance_type,gmm_n_init):
    """
    Repeated GMM(n_components=3) on one coarse cluster.
    Build co-assignment matrix, then cluster consensus matrix into 3 groups.
    """
    n_sub = X_sub.shape[0]

    if n_sub < 3:
        raise ValueError(
            f"A coarse cluster has only {n_sub} samples; cannot split into 3 subclusters."
        )

    run_labels = []
    coassoc = np.zeros((n_sub, n_sub), dtype=float)

    for seed in fine_random_states:
        gmm = GaussianMixture(
            n_components=3,
            covariance_type=covariance_type,
            random_state=seed,
            n_init=gmm_n_init,
            reg_covar=1e-6
        )

        labels = gmm.fit_predict(X_sub)
        run_labels.append(labels)

        same_cluster = (labels[:, None] == labels[None, :]).astype(float)
        coassoc += same_cluster

    coassoc /= len(fine_random_states)

    # Final clustering from consensus matrix
    distance = 1.0 - coassoc
    final_model = AgglomerativeClustering(
        n_clusters=3,
        metric="precomputed",
        linkage="average"
    )
    final_labels_local = final_model.fit_predict(distance)

    # Stability summary
    pairwise_aris = []
    for i in range(len(run_labels)):
        for j in range(i + 1, len(run_labels)):
            pairwise_aris.append(adjusted_rand_score(run_labels[i], run_labels[j]))

    mean_pairwise_ari = float(np.mean(pairwise_aris)) if len(pairwise_aris) > 0 else np.nan

    return final_labels_local, coassoc, run_labels, mean_pairwise_ari

def _two_stage_consensus(X,coarse_random_state,kmeans_n_init,fine_random_states,covariance_type,gmm_n_init):
    X = np.asarray(X)
    n = X.shape[0]

    # Stage 1: fixed coarse split
    coarse_model = KMeans(
        n_clusters=2,
        random_state=coarse_random_state,
        n_init=kmeans_n_init
    )
    coarse_labels = coarse_model.fit_predict(X)

    fine_labels = np.full(n, -1, dtype=int)
    details = {}

    for coarse_id in [0, 1]:
        idx = np.where(coarse_labels == coarse_id)[0]
        X_sub = X[idx]

        local_labels, coassoc, run_labels, mean_pairwise_ari = _consensus_gmm_subclustering(X_sub,fine_random_states,covariance_type,gmm_n_init)

        # Map local 0,1,2 -> global labels
        global_labels = local_labels + 3 * coarse_id
        fine_labels[idx] = global_labels

        details[coarse_id] = {
            "indices": idx,
            "coassoc": coassoc,
            "run_labels": run_labels,
            "mean_pairwise_ari": mean_pairwise_ari,
            "final_local_labels": local_labels,
            "final_global_labels": global_labels
        }

    return coarse_labels, fine_labels, details