import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
from sklearn.metrics import adjusted_rand_score,normalized_mutual_info_score
from utils.analysis import standardize, kmeans_k_scan, gmm_k_scan, dbi_scan_kmeans, bootstrap_cluster_stability_ari, \
    pca_variance_and_erank, transition_matrix, feature_based_r2, cluster_based_r2, cluster_entropy, mi_per_question
from utils.plotting import plot_k_selection, plot_two_surveys_means_by_label_stacked, plot_lit_vs_gpt_survey_boxplots, \
    plot_gmm_selection, plot_dbi, plot_pca_curves
from constants.survey_constants import QUESTION_COLS, OUTCOME_PREDICTORS, PERSONAS,DEMOGRAPHIC_INFO_COLS


RANDOM_STATE = 42
COLOR_PALETTE_PCP = [
    "#731100",  # dark red
    "#FC4328",  # red
    "#F5DD27",  # yellow
    "#0A9113",  # green
    "#628FF9",  # blue
    "#0303CE"   # dark blue
]

class survey_analysis_pipeline:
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
        self.saving_format = ".pdf"
        self.base_save_path = f"{base_save_path}/{topic}/{self.saving_format.replace('.','')}/"


    def demographic_summary(self):
        summary = {}

        for demo_name, col in DEMOGRAPHIC_INFO_COLS.items():
            print(f"\n--- {demo_name.upper()} ---")

            counts = self.data[col].value_counts(dropna=False).sort_index()
            perc = round(100 * counts / len(self.data), 1)

            demo_df = pd.DataFrame({
                "n": counts,
                "%": perc
            })

            print(demo_df)

            summary[demo_name] = demo_df

        return summary
    def initial_report(self):
        print("\n=== ROW COUNTS BY LABEL ===")
        label_counts = data.groupby("Label").size().sort_values(ascending=False)
        print(label_counts)
        plot_two_surveys_means_by_label_stacked(
            data= self.data,
            label_col="Label",
            personas_order=self.personas,
            palette=COLOR_PALETTE_PCP,
            lit_question_cols=self.lit_question_columns,
            gpt_question_cols=self.gpt_question_columns,
            fig_title=f"{self.plot_title_topic} surveys: mean response per question by persona label",
            save_path=f"{self.base_save_path}plot_means_by_label_lit_top_gpt_bottom_normalized{self.saving_format}",
        )
        if self.second_label_exists:
            plot_two_surveys_means_by_label_stacked(
                data= self.data,
                label_col="SASSY_Label",
                personas_order=["Dismissive","Doubtful","Disengaged","Cautious","Concerned","Alarmed"],
                palette=COLOR_PALETTE_PCP,
                lit_question_cols=self.lit_question_columns,
                gpt_question_cols=self.gpt_question_columns,
                fig_title= f"{self.plot_title_topic} surveys: mean response per question by persona label",
                save_path= f"{self.base_save_path}plot_means_by_SASSY_lit_top_gpt_bottom{self.saving_format}",
            )

        plot_lit_vs_gpt_survey_boxplots(
            df=self.data,
            lit_cols=self.lit_survey_columns,
            gpt_cols=self.gpt_survey_columns,
            title="Lit vs GPT survey opinion questions",
            save_path=f"{self.base_save_path}lit_vs_gpt_survey_boxplots{self.saving_format}",
        )

    def find_number_of_clusters(self):
        k_range = range(2, 11)
        lit_sil, lit_inertia = kmeans_k_scan(self.X_lit_std, k_range, random_state=RANDOM_STATE)
        gpt_sil, gpt_inertia = kmeans_k_scan(self.X_gpt_std, k_range, random_state=RANDOM_STATE)
        plot_k_selection(k_range, lit_sil, lit_inertia, "Human Baseline survey: k selection",
                         f"{self.base_save_path}kmeans_k_selection_lit{self.saving_format}")
        plot_k_selection(k_range, gpt_sil, gpt_inertia, "GPT survey: k selection",
                         f"{self.base_save_path}kmeans_k_selection_gpt{self.saving_format}")
        lit_bic = gmm_k_scan(self.X_lit_std, k_range, random_state=RANDOM_STATE)
        gpt_bic = gmm_k_scan(self.X_gpt_std, k_range, random_state=RANDOM_STATE)
        plot_gmm_selection(k_range, lit_bic, "Human Baseline survey: GMM BIC",
                           f"{self.base_save_path}gmm_k_selection_lit{self.saving_format}")
        plot_gmm_selection(k_range, gpt_bic, "GPT survey: GMM BIC", f"{self.base_save_path}gmm_k_selection_gpt{self.saving_format}")

        lit_dbi = dbi_scan_kmeans(self.X_lit_std, k_range, random_state=RANDOM_STATE)
        gpt_dbi = dbi_scan_kmeans(self.X_gpt_std, k_range, random_state=RANDOM_STATE)

        # Plot
        plot_dbi(k_range, lit_dbi, "Literature survey: Davies–Bouldin by k (k-means)",
                 f"{self.base_save_path}dbi_plot_lit{self.saving_format}")
        plot_dbi(k_range, gpt_dbi, "GPT survey: Davies–Bouldin by k (k-means)", f"{self.base_save_path}dbi_plot_gpt{self.saving_format}")

        # Print best k by DBI (minimum)
        best_lit_k = list(k_range)[int(np.argmin(lit_dbi))]
        best_gpt_k = list(k_range)[int(np.argmin(gpt_dbi))]
        print("Best k (Lit) by DBI:", best_lit_k, "DBI:", min(lit_dbi))
        print("Best k (GPT) by DBI:", best_gpt_k, "DBI:", min(gpt_dbi))

    def stability_analysis(self, k_gpt=2, k_lit=2):
        lit_aris = bootstrap_cluster_stability_ari(
            x=self.X_lit_std,
            k=k_lit,
            n_boot=300,
            sample_frac=0.8,
            random_state=RANDOM_STATE,
        )
        gpt_aris = bootstrap_cluster_stability_ari(
            x=self.X_gpt_std,
            k=k_gpt,
            n_boot=300,
            sample_frac=0.8,
            random_state=RANDOM_STATE,
        )

        self._stability_summary_and_plot(lit_aris, f"Literature survey (k={k_lit})")
        self._stability_summary_and_plot(gpt_aris, f"GPT survey (k={k_gpt})")

    def dimensional_efficiency(self):
        lit_var, lit_cum, lit_erank = pca_variance_and_erank(
            self.X_lit_std
        )

        gpt_var, gpt_cum, gpt_erank = pca_variance_and_erank(
            self.X_gpt_std
        )

        # Plots (2x2): variance per PC and cumulative variance for both surveys
        plot_pca_curves(
            lit_var, lit_cum, gpt_var, gpt_cum,
            lit_title="Literature survey",
            gpt_title="GPT survey",
            save_path=f"{self.base_save_path}pca_curves_lit_vs_gpt{self.saving_format}"
        )
        # Print effective ranks + #PCs to hit 70%/80%
        print("\n=== PCA dimensional efficiency summary ===")
        print(f"Lit effective rank: {lit_erank:.3f}")
        print(f"GPT effective rank: {gpt_erank:.3f}")

        for thr in [0.7, 0.8]:
            print(f"\nPCs to reach {int(thr * 100)}% variance:")
            print(f"  Lit: {self._pcs_to_reach_threshold(lit_cum, thr)} / {len(lit_cum)}")
            print(f"  GPT: {self._pcs_to_reach_threshold(gpt_cum, thr)} / {len(gpt_cum)}")

    def between_survey_agreement(self, k_lit=2, k_gpt=2):

        lit_labels = KMeans(
            n_clusters=k_lit, n_init=20, random_state=42
        ).fit_predict(self.X_lit_std)

        gpt_labels = KMeans(
            n_clusters=k_gpt, n_init=20, random_state=42
        ).fit_predict(self.X_gpt_std)
        ari_between = adjusted_rand_score(lit_labels, gpt_labels)
        nmi_between = normalized_mutual_info_score(lit_labels, gpt_labels)
        print("Between-survey agreement:")
        print(f"ARI: {ari_between:.3f}")
        print(f"NMI: {nmi_between:.3f}")

        trans_mat = transition_matrix(lit_labels, gpt_labels, normalize=True)
        print("Transition matrix (rows sum to 1):")
        print(trans_mat.round(3))

    def label_alignment(self, k_lit=2, k_gpt=2, label_column = None, aggregate_label_mappings = None):

        lit_clusters = KMeans(
            n_clusters=k_lit, n_init=20, random_state=42
        ).fit_predict(self.X_lit_std)

        gpt_clusters = KMeans(
            n_clusters=k_gpt, n_init=20, random_state=42
        ).fit_predict(self.X_gpt_std)
        if label_column:
            labels = data[label_column].values
        elif aggregate_label_mappings:
            self.data["Label_agg"] = self.data[self.label_name].map(aggregate_label_mappings)
            labels = data["Label_agg"].values
        else:
            labels = data[self.label_name].values

        ari_lit = adjusted_rand_score(labels, lit_clusters)
        nmi_lit = normalized_mutual_info_score(labels, lit_clusters)

        ari_gpt = adjusted_rand_score(labels, gpt_clusters)
        nmi_gpt = normalized_mutual_info_score(labels, gpt_clusters)

        print("Alignment with personas (Label):")
        print(f"Literature survey  → ARI: {ari_lit:.3f}, NMI: {nmi_lit:.3f}")
        print(f"GPT survey         → ARI: {ari_gpt:.3f}, NMI: {nmi_gpt:.3f}")

        lit_enrich = self._enrichment_table(lit_clusters, labels)
        gpt_enrich = self._enrichment_table(gpt_clusters, labels)

        print("\nLiterature survey – cluster → persona distribution:")
        with pd.option_context(
                "display.max_rows", None,
                "display.max_columns", None,
                "display.width", None,
                "display.max_colwidth", None,
        ):
            print(lit_enrich.round(3))

        print("\nGPT survey – cluster → persona distribution:")
        with pd.option_context(
                "display.max_rows", None,
                "display.max_columns", None,
                "display.width", None,
                "display.max_colwidth", None,
        ):
            print(gpt_enrich.round(3))

    def predictive_validity(self, k_lit=2, k_gpt=2):
        lit_clusters = KMeans(n_clusters=k_lit, n_init=20, random_state=RANDOM_STATE).fit_predict(self.X_lit_std)
        gpt_clusters = KMeans(n_clusters=k_gpt, n_init=20, random_state=RANDOM_STATE).fit_predict(self.X_gpt_std)
        print("=== Predictive validity (R², mean ± std) ===\n")
        lit_predictors = self._make_predictors(self.lit_question_columns)
        gpt_predictors = self._make_predictors(self.gpt_question_columns)
        for outcome, qs in self.outcome_predictors.items():
            y = data[qs].mean(axis=1)

            # Feature-based
            lit_feat = feature_based_r2(data[lit_predictors], y)
            gpt_feat = feature_based_r2(data[gpt_predictors], y)

            # Cluster-based
            lit_clust = cluster_based_r2(lit_clusters, y)
            gpt_clust = cluster_based_r2(gpt_clusters, y)

            print(f"Outcome: {outcome}")
            print(f"  Lit  features → R² = {lit_feat[0]:.3f} ± {lit_feat[1]:.3f}")
            print(f"  GPT  features → R² = {gpt_feat[0]:.3f} ± {gpt_feat[1]:.3f}")
            print(f"  Lit  clusters → R² = {lit_clust[0]:.3f} ± {lit_clust[1]:.3f}")
            print(f"  GPT  clusters → R² = {gpt_clust[0]:.3f} ± {gpt_clust[1]:.3f}")
            print()

    def cluster_entropy_analysis(self, k_lit=2, k_gpt=2):
        lit_clusters = KMeans(
            n_clusters=k_lit, n_init=20, random_state=RANDOM_STATE
        ).fit_predict(self.X_lit_std)

        gpt_clusters = KMeans(
            n_clusters=k_gpt, n_init=20, random_state=RANDOM_STATE
        ).fit_predict(self.X_gpt_std)
        H_lit = cluster_entropy(lit_clusters, normalize=True)
        H_gpt = cluster_entropy(gpt_clusters, normalize=True)
        print("Normalized entropy of cluster assignments:")
        print(f"Literature survey: {H_lit:.3f}")
        print(f"GPT survey:        {H_gpt:.3f}")

    def question_MI_analysis(self, k_lit=2, k_gpt=2):
        lit_clusters = KMeans(
            n_clusters=k_lit, n_init=20, random_state=RANDOM_STATE
        ).fit_predict(self.X_lit_std)

        gpt_clusters = KMeans(
            n_clusters=k_gpt, n_init=20, random_state=RANDOM_STATE
        ).fit_predict(self.X_gpt_std)

        lit_mi = mi_per_question(
            self.data,
            self.lit_question_columns,  # lit questions excluding outcomes
            lit_clusters
        )

        gpt_mi = mi_per_question(
            self.data,
            self.gpt_question_columns,  # gpt questions excluding outcomes
            gpt_clusters
        )
        with pd.option_context(
                "display.max_rows", None,
                "display.max_columns", None,
        ):
            print("\nLiterature survey – MI per question:")
            print(lit_mi.round(3))

            print("\nGPT survey – MI per question:")
            print(gpt_mi.round(3))

    def _stability_summary_and_plot(self,aris: np.ndarray, name: str):
        print(f"\n=== Stability (ARI) | {name} ===")
        print(f"runs: {len(aris)}")
        print(f"mean ARI:  {aris.mean():.3f}")
        print(f"median:    {np.median(aris):.3f}")
        print(f"p10/p90:   {np.quantile(aris, 0.10):.3f} / {np.quantile(aris, 0.90):.3f}")
        print(f"min/max:   {aris.min():.3f} / {aris.max():.3f}")
        plt.figure(figsize=(7, 4))
        plt.hist(aris, bins=20, alpha=0.8)
        plt.xlabel("ARI")
        plt.ylabel("Count")
        plt.title(f"Bootstrap stability | {name}")
        plt.tight_layout()
        plt.savefig(f"{self.base_save_path}stability_{name.lower().replace(' ', '_').replace('=', '_')}{self.saving_format}", dpi=300,
                    bbox_inches="tight")

    @staticmethod
    def _enrichment_table(cluster_labels, persona_labels, normalize=True):
        df = pd.DataFrame({
            "cluster": cluster_labels,
            "persona": persona_labels
        })
        return pd.crosstab(
            df["cluster"],
            df["persona"],
            normalize="index" if normalize else False
        )

    def _make_predictors(self, question_cols: list[str]) -> list[str]:
        """Return question_cols with any outcome columns removed (no leakage)."""
        outcome_cols = {c for cols in self.outcome_predictors.values() for c in cols}
        return [c for c in question_cols if c not in outcome_cols]

    @staticmethod
    def _pcs_to_reach_threshold(cum_ratio: np.ndarray, threshold: float) -> int:
        """Small helper: number of PCs needed to reach a given cumulative variance threshold."""
        return int(np.searchsorted(cum_ratio, threshold) + 1)




if __name__ == "__main__":
    data = pd.read_csv("./data/DEI_cleaned.csv")
    analyzer = survey_analysis_pipeline("DEI", data)
    # analyzer.demographic_summary()
    analyzer.initial_report()
    # print("========================initial report done=====================")
    # analyzer.find_number_of_clusters()
    # print("========================finding clusters done=====================")
    # analyzer.stability_analysis(k_lit=2,k_gpt=2)
    # print("========================stability analysis done=====================")
    # analyzer.dimensional_efficiency()
    # print("========================dimensional efficiency done=====================")
    # analyzer.between_survey_agreement(k_lit=2,k_gpt=2)
    # print("========================between survey agreement done=====================")
    # analyzer.label_alignment(k_lit=2,k_gpt=2)
    # print("==================original label alignment done==================")
    # analyzer.label_alignment(k_lit=2,k_gpt=2, label_column='SASSY_Label')
    # print("=============SASSY Label alignment done=================")
    # AGG_LABEL_MAP = {
    #     "Advocate for Avoiding Climate Alarmism": "Against",
    #     "Climate Policy Skeptic": "Against",
    #     "Neutral observer of Climate Change": "Neutral",
    #     "Advocate for Balanced Climate Action": "Neutral",
    #     "Advocate for Proactive Climate Policy": "Pro-climate_change",
    #     "Climate Action Advocate": "Pro-climate_change",
    # }
    #
    # analyzer.label_alignment(k_lit=3,k_gpt=3, aggregate_label_mappings=AGG_LABEL_MAP)
    # print("========================aggregated label alignment done=====================")
    # analyzer.predictive_validity(k_lit=2,k_gpt=2)
    # print("========================predictive validity done=====================")
    # analyzer.cluster_entropy_analysis(k_lit=2,k_gpt=2)
    # print("========================cluster entropy done=====================")
    # analyzer.question_MI_analysis(k_lit=2,k_gpt=2)
    # print("========================question MI done=====================")