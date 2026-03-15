import preprocessing
import numpy as np
import hdbscan
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.cluster import HDBSCAN
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from kneed import KneeLocator
from evalution_processing import print_clusters_composition
from scipy.spatial.distance import cdist

'''
Clustering parametrization:

min_values_for_an_id = min_cluster_size = min_samples

'CIVIC': min_values_for_an_id = 6, EPSILON = 0.15
'CORSA': min_values_for_an_id = 2, EPSILON = 0.5
'DUSTER': min_values_for_an_id = 9, EPSILON = 0.5
'ECOSPORT': min_values_for_an_id = 2, EPSILON = 0.5
'I20': min_values_for_an_id = 2, EPSILON = 0.5
'IX35': min_values_for_an_id = 4, EPSILON = 0.35
'KUGA': min_values_for_an_id = 2, EPSILON = 0.15
'LOGAN': min_values_for_an_id = 6, EPSILON = 0.15
'FIESTA': min_values_for_an_id = 2, EPSILON = 0.15
'JOHN DEERE': min_values_for_an_id = 2, EPSILON = 0.15

'''

ROOT_DIRECTORY_INDEX = 9
min_values_for_an_id = 2
PLOTS_FOLDER = "plots_test"
# CACHED_TSNE_DATA_FOLDER = "matplotlib_plots/cached_tsne/"
COMPONENTS = 8  # 8 for JD
EPSILON = 0.15
USE_TSNE = True
PERPLEXITY = 15
NOTE = f"jd_first_lib_test_{COMPONENTS}_perplexity_{PERPLEXITY}_{EPSILON}"  # _{COMPONENTS}"
K = min_values_for_an_id

pd.set_option("display.max_rows", None)


def run_hdbscan(data):
    model = hdbscan.HDBSCAN(
        min_cluster_size=min_values_for_an_id,
        min_samples=min_values_for_an_id,
        cluster_selection_epsilon=EPSILON,
        prediction_data=True
    )

    # For scikit-learn JD clustering
    # model = HDBSCAN(min_cluster_size=min_values_for_an_id,
    #                 min_samples=min_values_for_an_id,
    #                 cluster_selection_epsilon=EPSILON)

    model.fit(data)

    # For post-clustering EPSILON selection, uncomment this function call:
    # condensed_tree_exp(model.condensed_tree_,
    #                    f"{PLOTS_FOLDER}/POST_CLUSTERING_{preprocessing.INDEX_TO_DATASET_MAP[ROOT_DIRECTORY_INDEX][0]}"
    #                    f"_{min_values_for_an_id}.png")

    cluster_labels = model.fit_predict(data)
    unique_labels = np.unique(cluster_labels[cluster_labels >= 0])

    cluster_summary = []
    centroid_list = {}
    for label in unique_labels:
        samples_in_cluster = data[cluster_labels == label]
        centroid_list[label] = samples_in_cluster.mean(axis=0)

    for label in unique_labels:
        samples_in_cluster = data[cluster_labels == label]
        n_samples = len(samples_in_cluster)
        centroid = centroid_list[label]

        distances_to_centroid = cdist(samples_in_cluster, [centroid]).flatten()
        mean_dist = distances_to_centroid.mean()
        std_dist = distances_to_centroid.std()

        # minimum distance to the centroids of the other clusters
        other_clusters_centroid_list = [v for k, v in centroid_list.items() if k != label]
        inter_dists = cdist([centroid], other_clusters_centroid_list)
        min_inter_centroid_dist = inter_dists.min()

        cluster_summary.append({
            "Cluster": f"Cluster {label + 1}",
            "Samples": n_samples,
            "Mean internal dist.": round(mean_dist, 3),
            "Std internal dist.": round(std_dist, 3),
            "Min dist. to the centroids of the other clusters": round(min_inter_centroid_dist, 3)
        })

    summary_df = pd.DataFrame(cluster_summary)
    pd.set_option("display.max_colwidth", None)
    print()
    print("Metrics")
    print(summary_df)
    print()

    return model.labels_


def elbow_method(X_reduced, output_file):
    neighbors = NearestNeighbors(n_neighbors=K)
    neighbors.fit(X_reduced)
    distances, indices = neighbors.kneighbors(X_reduced)

    # k-th neighbor distances
    sorted_k_distances = np.sort(distances[:, K - 1])
    epsilon_index = np.where(sorted_k_distances >= EPSILON)[0]

    plt.figure(figsize=(6, 4))
    plt.plot(sorted_k_distances, linewidth=2)
    if len(epsilon_index) > 0:
        plt.axvline(x=epsilon_index[0], color='red', linestyle='--', label=f'ε={EPSILON}')
    if K == 1:
        plt.xlabel(f"Points sorted by distance to {K}-st nearest neighbor")
        plt.ylabel(f"Distance to {K}-st nearest neighbor")
    elif K == 2:
        plt.xlabel(f"Points sorted by distance to {K}-nd nearest neighbor")
        plt.ylabel(f"Distance to {K}-nd nearest neighbor")
    elif K == 3:
        plt.xlabel(f"Points sorted by distance to {K}-rd nearest neighbor")
        plt.ylabel(f"Distance to {K}-rd nearest neighbor")
    else:
        plt.xlabel(f"Points sorted by distance to {K}-th nearest neighbor")
        plt.ylabel(f"Distance to {K}-th nearest neighbor")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches="tight")


def condensed_tree_exp(condensed_tree, output_file):
    tree_dataframe = condensed_tree.to_pandas()
    lambda_values = tree_dataframe["lambda_val"].values
    lambda_values = lambda_values[lambda_values > 0]

    epsilon_values = 1.0 / lambda_values
    epsilon_values = np.sort(epsilon_values)

    knee_finder = KneeLocator(
        range(len(epsilon_values)), epsilon_values, curve="convex", direction="increasing"
    )
    elbow_index = knee_finder.knee
    elbow_epsilon = epsilon_values[elbow_index]

    plt.figure(figsize=(8, 5))
    plt.scatter(range(len(epsilon_values)), epsilon_values, s=5)
    plt.axvline(
        x=elbow_index,
        color="red",
        linestyle="--",
        label=f"Elbow at ε ≈ {elbow_epsilon:.4f}",
    )
    plt.xlabel("Sorted Cluster Splits")
    plt.ylabel("Effective ε (1 / λ)")
    plt.ylim(0, 1)
    plt.yticks(np.arange(0, 1.1, 0.1))
    plt.legend()
    plt.grid(True)
    plt.savefig(output_file, dpi=300, bbox_inches="tight")

    print(f"Estimated optimal ε: {elbow_epsilon:.4f}")


if __name__ == "__main__":
    data_frame = preprocessing.read_data(ROOT_DIRECTORY_INDEX)

    preprocessing.print_initial_ecu_statistics(data_frame)
    data_res = np.stack(data_frame["Data"], axis=0)

    pca = PCA(COMPONENTS)
    X_reduced = pca.fit_transform(data_res)

    labels = run_hdbscan(X_reduced)
    data_frame["Prediction"] = labels

    print("\n\nRESULTS:\n\n")
    print_clusters_composition(data_frame)

    # For pre-clustering EPSILON selection, uncomment this function call:
    # elbow_method(
    #     X_reduced,
    #     f"{PLOTS_FOLDER}/PRE_CLUSTERING_{preprocessing.INDEX_TO_DATASET_MAP[ROOT_DIRECTORY_INDEX][0]}"
    #     f"_{min_values_for_an_id}.png",
    # )

