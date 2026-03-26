import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.mixture import GaussianMixture

from constants.survey_constants import QUESTION_COLS, OUTCOME_PREDICTORS, PERSONAS
from utils.analysis import standardize, run_kmeans, general_transition_matrix, two_stage_kmeans_then_lpa, \
     _two_stage_consensus
from utils.plotting import plot_cluster_sankey, cluster_answer_box_plots, transition_matrix_heatmap

COLOR_PALETTE = [
    "#731100",  # dark red
    "#FC4328",  # red
    "#F5DD27",  # yellow
    "#0A9113",  # green
    "#628FF9",  # blue
    "#0303CE"   # dark blue
]

class survey_subgroup_analysis:
    def __init__(self, topic, data, base_save_path = './plots'):
        self.lit_question_columns = QUESTION_COLS[f"{topic}_lit_question_column_names"]
        self.gpt_question_columns = QUESTION_COLS[f"{topic}_gpt_question_column_names"]
        self.lit_survey_columns = QUESTION_COLS[f"{topic}_lit_survey_column_names"]
        self.gpt_survey_columns = QUESTION_COLS[f"{topic}_gpt_survey_column_names"]
        self.data = data

        self.second_label_exists = True if topic == "climate_change" else False
        self.plot_title_topic = "Climate Change" if topic == "climate_change" else topic
        self.label_name = "Label"
        self.outcome_predictors = OUTCOME_PREDICTORS[topic]
        self.personas = PERSONAS[topic]
        x_lit = data[self.lit_question_columns]
        x_gpt = data[self.gpt_question_columns]
        self.X_lit_std = standardize(x_lit)
        self.X_gpt_std = standardize(x_gpt)
        self.color_map = dict(zip(self.personas, COLOR_PALETTE))
        self.saving_format = ".png"
        self.base_save_path = f"{base_save_path}/{topic}/{self.saving_format.replace('.','')}/"
        self.gpt_fine_grained_clusters = None
        self.human_fine_grained_clusters = None
        self.gpt_coarse_clusters = None
        self.human_coarse_clusters = None


    def transition_report(self, clustering_method):
        # human_order = [4, 3, 5, 2, 0, 1]
        human_order = [4, 5, 3, 0, 1, 2]
        gpt_order = [3, 5, 4, 0, 1, 2]
        T_hg = general_transition_matrix(self.human_fine_grained_clusters, self.gpt_fine_grained_clusters, col_a_order=human_order, col_b_order= gpt_order)
        save_path = f"{self.base_save_path}transition_matrix_human_gpt_cosine{self.saving_format}"
        transition_matrix_heatmap(T_hg, row_display_names=self.personas, col_display_names=self.personas,title="Human → GPT Transition Matrix", save_path=save_path)
        T_hp = general_transition_matrix(self.human_fine_grained_clusters, self.data[self.label_name],
                                         col_b_order=self.personas, col_a_order=human_order)
        save_path = f"{self.base_save_path}transition_matrix_human_persona_cosine{self.saving_format}"
        transition_matrix_heatmap(T_hp, row_display_names=self.personas, col_display_names=self.personas,
                                  title="Human → Persona Transition Matrix", save_path=save_path)
        T_hp.columns = range(len(T_hp.columns))
        T_gp = general_transition_matrix(self.gpt_fine_grained_clusters, self.data[self.label_name],
                                         col_b_order=self.personas, col_a_order=gpt_order)
        save_path = f"{self.base_save_path}transition_matrix_gpt_persona_cosine{self.saving_format}"
        transition_matrix_heatmap(T_gp, row_display_names=self.personas, col_display_names=self.personas,
                                  title="GPT → Persona Transition Matrix", save_path=save_path)
        T_gp.columns = range(len(T_gp.columns))

        print(f"\n--- Human → GPT Transition Matrix {clustering_method}---")
        print(T_hg.round(3))
        # print("\nRow-normalized:")
        # print(normalize_rows(T_hg).round(3))

        print(f"\n--- Human → Persona Transition Matrix {clustering_method} ---")
        print(T_hp.round(3))
        # print("\nRow-normalized:")
        # print(normalize_rows(T_hp).round(3))

        print(f"\n--- GPT → Persona Transition Matrix {clustering_method}---")
        print(T_gp.round(3))
        # print("\nRow-normalized:")
        # print(normalize_rows(T_gp).round(3))

        plot_cluster_sankey(
            self.human_fine_grained_clusters,
            self.data[self.label_name],
            title="Climate: Human Survey k=6 → Persona",
            persona_order=self.personas,
            cluster_order=human_order,
            a_name="Human",
            b_name="Persona",
            a_colors= COLOR_PALETTE,
            b_colors=COLOR_PALETTE,
            a_display_labels=self.personas,
            save_path=f"{self.base_save_path}sankey_human_labels_cosine_{clustering_method}{self.saving_format}"
        )

        plot_cluster_sankey(
            self.gpt_fine_grained_clusters,
            self.data[self.label_name],
            title="Climate: GPT Survey k=6 → Persona",
            persona_order=self.personas,
            cluster_order=gpt_order,
            a_name="GPT",
            b_name="Persona",
            a_colors=COLOR_PALETTE,
            b_colors=COLOR_PALETTE,
            a_display_labels=self.personas,
            save_path=f"{self.base_save_path}sankey_GPT_labels_cosine_{clustering_method}{self.saving_format}"
        )

        plot_cluster_sankey(
            self.gpt_fine_grained_clusters,
            self.human_fine_grained_clusters,
            title="Climate: GPT Survey k=6 → Human Survey",
            persona_order=human_order,
            cluster_order=gpt_order,
            a_name="GPT",
            b_name="Human",
            a_colors=COLOR_PALETTE,
            b_colors=COLOR_PALETTE,
            a_display_labels=self.personas,
            b_display_labels=self.personas,
            save_path=f"{self.base_save_path}sankey_GPT_human_cosine_{clustering_method}{self.saving_format}"
        )

    def run_and_print(self,clustering_method = "kmeans", k=6, report = False):
        print(f"\n========== {self.plot_title_topic.upper()} | k={k} ==========")

        if clustering_method == "kmeans":
            self.human_fine_grained_clusters = run_kmeans(self.X_lit_std, k)
            self.gpt_fine_grained_clusters = run_kmeans(self.X_gpt_std, k)
        elif clustering_method == "LPA":
            self.human_coarse_clusters, self.human_fine_grained_clusters, info_h = two_stage_kmeans_then_lpa(
                self.X_lit_std,
                k_candidates=range(1, 4),  # try 1..10 profiles within each coarse group
                covariance_type="diag"

            )


            self.gpt_coarse_clusters, self.gpt_fine_grained_clusters, info_g = two_stage_kmeans_then_lpa(
                self.X_gpt_std,
                k_candidates=range(1, 4),
                covariance_type="diag"
            )

        # ARI between surveys
        # ari = adjusted_rand_score(clusters_human, self.gpt_fine_grained_clusters)
        # print(f"\nARI (Human vs GPT): {ari:.4f}")
        if report:
            self.transition_report(clustering_method)
        # return {
        #     "clusters_human": self.human_coarse_clusters,
        #     "self.gpt_fine_grained_clusters": self.gpt_fine_grained_clusters,
        #     "T_human_gpt": T_hg,
        #     "T_human_persona": T_hp,
        #     "T_gpt_persona": T_gp,
        #     # "ARI": ari
        # }


    def summarize_all_clusters(self):
        result,_,_ = self.summarize_clusters(self.human_coarse_clusters)
        results_to_dataframe(result).to_csv("./data/analysis_results/subgroup_coarse_human_2.csv", index = False)
        result,_,_ = self.summarize_clusters(self.gpt_coarse_clusters)
        results_to_dataframe(result).to_csv("./data/analysis_results/subgroup_coarse_gpt_2.csv", index=False)
        result,_,_ = self.summarize_clusters(self.human_fine_grained_clusters)
        results_to_dataframe(result).to_csv("./data/analysis_results/subgroup_fine_grained_human_2.csv", index=False)
        result, _,_ = self.summarize_clusters(self.gpt_fine_grained_clusters)
        results_to_dataframe(result).to_csv("./data/analysis_results/subgroup_fine_grained_gpt_2.csv", index=False)

    def run_two_stage_consensus_gmm(
            self,
            coarse_random_state=42,
            fine_n_runs=30,
            fine_random_states=None,
            kmeans_n_init=50,
            gmm_n_init=20,
            covariance_type="diag",
            print_results=True
    ):
        """
        Two-stage clustering:
          1) fixed coarse KMeans(k=2)
          2) consensus GMM(k=3) within each coarse cluster

        Final fine labels are forced to be:
          coarse 0 -> 0,1,2
          coarse 1 -> 3,4,5

        Sets:
          self.human_coarse_clusters
          self.gpt_coarse_clusters
          self.human_fine_grained_clusters
          self.gpt_fine_grained_clusters
        """

        if fine_random_states is None:
            fine_random_states = list(range(fine_n_runs))
        human_coarse, human_fine, human_details = _two_stage_consensus(self.X_lit_std,coarse_random_state,kmeans_n_init,fine_random_states,covariance_type,gmm_n_init)

        # GPT
        gpt_coarse, gpt_fine, gpt_details = _two_stage_consensus(self.X_gpt_std,coarse_random_state,kmeans_n_init,fine_random_states,covariance_type,gmm_n_init)

        # Save final outputs to class variables
        self.human_coarse_clusters = human_coarse
        self.gpt_coarse_clusters = gpt_coarse
        self.human_fine_grained_clusters = human_fine
        self.gpt_fine_grained_clusters = gpt_fine

        # Optional: save detailed stability info too
        self.human_consensus_details = human_details
        self.gpt_consensus_details = gpt_details

        if print_results:
            print("\nTwo-stage consensus GMM clustering completed.")

            print("\nHuman coarse cluster sizes:")
            print(np.bincount(self.human_coarse_clusters, minlength=2))

            print("\nHuman fine-grained cluster sizes:")
            print(np.bincount(self.human_fine_grained_clusters, minlength=6))

            print("\nGPT coarse cluster sizes:")
            print(np.bincount(self.gpt_coarse_clusters, minlength=2))

            print("\nGPT fine-grained cluster sizes:")
            print(np.bincount(self.gpt_fine_grained_clusters, minlength=6))

            print("\nHuman fine clustering stability (mean pairwise ARI within each coarse cluster):")
            for coarse_id in [0, 1]:
                print(f"  Coarse cluster {coarse_id}: {human_details[coarse_id]['mean_pairwise_ari']:.4f}")

            print("\nGPT fine clustering stability (mean pairwise ARI within each coarse cluster):")
            for coarse_id in [0, 1]:
                print(f"  Coarse cluster {coarse_id}: {gpt_details[coarse_id]['mean_pairwise_ari']:.4f}")
        self.transition_report("stable_clustering")

    def summarize_clusters(
            self,
            clusters,
            plot=True,
            cluster_order=None,
            print_results = True,
            title_prefix="cluster"
    ):
        """
        Summarize each cluster by:
          - number of respondents
          - average answer per question for human survey
          - average answer per question for GPT survey

        Optionally:
          - save one figure per cluster
          - each figure has 2 subplots:
              left  = GPT answer distributions across questions
              right = Human answer distributions across questions

        Parameters
        ----------
        clusters : array-like, shape (n_samples,)
            Cluster label for each respondent.
        df_human : pd.DataFrame
            Human survey dataframe, one row per respondent.
        df_gpt : pd.DataFrame
            GPT survey dataframe, one row per respondent.
        question_cols_human : list or None
            Columns in df_human corresponding to question responses.
            If None, all numeric columns are used.
        question_cols_gpt : list or None
            Columns in df_gpt corresponding to question responses.
            If None, all numeric columns are used.
        plot : bool
            Whether to generate and save boxplots.
        save_dir : str or None
            Directory to save plots if plot=True.
        cluster_order : list or None
            Order in which to process/display clusters.
            If None, sorted unique cluster labels are used.
        title_prefix : str
            Prefix for saved plot filenames / plot titles.

        Returns
        -------
        results : dict
            Dictionary keyed by cluster label, each containing:
              - n
              - human_means
              - gpt_means
        summary_df_human : pd.DataFrame
            Rows = clusters, columns = human questions + n
        summary_df_gpt : pd.DataFrame
            Rows = clusters, columns = gpt questions + n
        """

        clusters = pd.Series(clusters, name="cluster")

        if len(clusters) != len(self.data):
            raise ValueError(
                f"Length mismatch: len(clusters)={len(clusters)}, "
                f"len(df_human)={len(self.data)}"
            )

        # df_human = df_human.copy()
        # df_gpt = df_gpt.copy()

        # if question_cols_human is None:
        #     question_cols_human = df_human.select_dtypes(include=[np.number]).columns.tolist()

        # if question_cols_gpt is None:
        #     question_cols_gpt = df_gpt.select_dtypes(include=[np.number]).columns.tolist()

        if cluster_order is None:
            cluster_order = sorted(clusters.dropna().unique())

        results = {}
        human_rows = []
        gpt_rows = []

        for cluster_id in cluster_order:
            idx = clusters[clusters == cluster_id].index
            human_sub = self.data.loc[idx, self.lit_question_columns]
            gpt_sub = self.data.loc[idx, self.gpt_question_columns]

            n_group = len(idx)

            human_means = human_sub.mean(axis=0)
            gpt_means = gpt_sub.mean(axis=0)

            results[cluster_id] = {
                "n": n_group,
                "human_means": human_means,
                "gpt_means": gpt_means
            }

            if print_results:
                print("\n======================================")
                print(f"Cluster {cluster_id}")
                print(f"Number of respondents: {n_group}")

                print("\nHuman Survey Mean Answers")
                print(human_means.round(3))

                print("\nGPT Survey Mean Answers")
                print(gpt_means.round(3))
                print("======================================")

            human_row = {"cluster": cluster_id, "n": n_group}
            human_row.update(human_means.to_dict())
            human_rows.append(human_row)

            gpt_row = {"cluster": cluster_id, "n": n_group}
            gpt_row.update(gpt_means.to_dict())
            gpt_rows.append(gpt_row)

            if plot:
                file_name = f"{self.base_save_path}_cluster_{cluster_id}_out_of_{len(cluster_order)}_box_plot{self.saving_format}"
                cluster_answer_box_plots(self.lit_question_columns, self.gpt_question_columns, file_name, human_sub, gpt_sub,
                                         cluster_id, n_group, title_prefix)


        summary_df_human = pd.DataFrame(human_rows).set_index("cluster")
        summary_df_gpt = pd.DataFrame(gpt_rows).set_index("cluster")

        return results, summary_df_human, summary_df_gpt



    def report_centroid_similarities(
        self,
        feature_cols=None,
        label_col=None,
        normalize_centroids=False,
        print_results=True
    ):
        """
        Compare centroid similarity across:
          1) human fine clusters vs gpt fine clusters
          2) human fine clusters vs label groups
          3) gpt fine clusters vs label groups

        Parameters
        ----------
        feature_cols : list or None
            Columns used to compute centroids.
            If None, defaults to self.labels.
        label_col : str or None
            Column in self.data containing external labels / personas.
            If None, defaults to self.label_name.
        normalize_centroids : bool
            If True, row-normalize centroids before cosine similarity.
        print_results : bool
            Whether to print the results.

        Returns
        -------
        results : dict
            Dictionary with similarity scores and matching details.
        """

        if feature_cols is None:
            feature_cols = self.gpt_question_columns + self.lit_question_columns

        if label_col is None:
            label_col = self.label_name

        X = pd.DataFrame(standardize(self.data[feature_cols].copy()),columns=feature_cols,index=self.data.index)
        y_human = pd.Series(self.human_fine_grained_clusters, index=self.data.index, name="human")
        y_gpt = pd.Series(self.gpt_fine_grained_clusters, index=self.data.index, name="gpt")
        y_label = self.data[label_col]

        def _centroids(X_df, groups):
            tmp = X_df.copy()
            tmp["_group"] = groups.values if isinstance(groups, pd.Series) else groups
            cent = tmp.groupby("_group").mean().sort_index()
            return cent

        def _mean_matched_cosine(cent_a, cent_b, name_a="A", name_b="B", print_pairs=True):

            common_cols = cent_a.columns.intersection(cent_b.columns)

            A = cent_a[common_cols].to_numpy()
            B = cent_b[common_cols].to_numpy()

            sim = cosine_similarity(A, B)

            # Hungarian algorithm
            row_ind, col_ind = linear_sum_assignment(-sim)

            matched_sims = sim[row_ind, col_ind]
            mean_sim = float(np.mean(matched_sims))

            pairs = []
            for r, c in zip(row_ind, col_ind):

                a_group = cent_a.index[r]
                b_group = cent_b.index[c]
                s = sim[r, c]

                pairs.append((a_group, b_group, s))

                if print_pairs:
                    print(f"{name_a} group {a_group}  ↔  {name_b} group {b_group}   similarity = {s:.3f}")

            print(f"\nMean centroid similarity ({name_a} vs {name_b}) = {mean_sim:.3f}\n")

            return mean_sim, sim, pairs

        human_cent = _centroids(X, y_human)
        gpt_cent = _centroids(X, y_gpt)
        label_cent = _centroids(X, y_label)

        human_vs_gpt, sim_hg, map_hg = _mean_matched_cosine(human_cent, gpt_cent, name_a="human", name_b="gpt")
        human_vs_label, sim_hl, map_hl = _mean_matched_cosine(human_cent, label_cent, name_a="human", name_b="persona")
        gpt_vs_label, sim_gl, map_gl = _mean_matched_cosine(gpt_cent, label_cent, name_a="gpt", name_b="persona")

        results = {
            "human_vs_gpt": {
                "mean_similarity": human_vs_gpt,
                "mapping": map_hg,
                "similarity_matrix": pd.DataFrame(sim_hg, index=human_cent.index, columns=gpt_cent.index),
            },
            "human_vs_label": {
                "mean_similarity": human_vs_label,
                "mapping": map_hl,
                "similarity_matrix": pd.DataFrame(sim_hl, index=human_cent.index, columns=label_cent.index),
            },
            "gpt_vs_label": {
                "mean_similarity": gpt_vs_label,
                "mapping": map_gl,
                "similarity_matrix": pd.DataFrame(sim_gl, index=gpt_cent.index, columns=label_cent.index),
            },
        }

        if print_results:
            print("\nCentroid similarities")
            print(f"Human fine vs GPT fine   : {human_vs_gpt:.4f}")
            print(f"Human fine vs Labels     : {human_vs_label:.4f}")
            print(f"GPT fine vs Labels       : {gpt_vs_label:.4f}")

        return results

    def permutation_cluster_similarity(self, n_perm=1000, random_state=42, print_results=True):

        rng = np.random.default_rng(random_state)

        human = np.array(self.human_fine_grained_clusters)
        gpt = np.array(self.gpt_fine_grained_clusters)
        persona = np.array(self.data[self.label_name])

        def run_test(a, b):

            real_score = adjusted_rand_score(a, b)

            perm_scores = []

            for _ in range(n_perm):
                shuffled = rng.permutation(b)
                perm_score = adjusted_rand_score(a, shuffled)
                perm_scores.append(perm_score)

            perm_scores = np.array(perm_scores)

            p_value = np.mean(perm_scores >= real_score)

            return {
                "real_ari": real_score,
                "random_mean": perm_scores.mean(),
                "random_std": perm_scores.std(),
                "p_value": p_value,
                "perm_scores": perm_scores
            }

        results = {
            "human_vs_gpt": run_test(human, gpt),
            "human_vs_persona": run_test(human, persona),
            "gpt_vs_persona": run_test(gpt, persona)
        }

        if print_results:

            print("\nPermutation Test Results (ARI)")

            for name, res in results.items():
                print(f"\n{name.replace('_', ' ').title()}")

                print(f"Observed ARI: {res['real_ari']:.4f}")
                print(f"Random ARI mean: {res['random_mean']:.4f}")
                print(f"Random ARI std: {res['random_std']:.4f}")
                print(f"P-value: {res['p_value']:.6f}")

        return results
def results_to_dataframe(results):

    rows = []

    for cluster_id, data in results.items():

        row = {
            "cluster": cluster_id,
            "n": data["n"]
        }

        # human means
        for q, v in data["human_means"].items():
            row[f"human_{q}"] = v

        # gpt means
        for q, v in data["gpt_means"].items():
            row[f"gpt_{q}"] = v

        rows.append(row)

    df = pd.DataFrame(rows).sort_values("cluster")

    return df




if __name__ == "__main__":
    data = pd.read_csv("./data/climate_cleaned_with_Sassy_labels.csv")
    analyzer = survey_subgroup_analysis("climate_change", data)
    # analyzer.run_and_print(clustering_method="kmeans")
    analyzer.run_and_print(clustering_method="LPA")
    analyzer.permutation_cluster_similarity()
    # analyzer.summarize_all_clusters()
    # results = analyzer.report_centroid_similarities()

