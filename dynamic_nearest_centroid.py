import numpy as np
import preprocessing
import joblib
import pickle
import sys
import os

from collections import defaultdict
from pympler import asizeof
from sklearn.neighbors import NearestCentroid
from sklearn.metrics import precision_recall_fscore_support
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix

ROOT_DIRECTORY_INDEX_COLD = 0
DATA_FOLDER_COLD = "data/ECU_PRINT_GT"
ROOT_DIRECTORY_INDEX_HOT = 10
DATA_FOLDER_HOT = "data/CIVIC_dynamic_aligned"
# "data/FIESTA_static_aligned"
COMPONENTS = 16
N_RUNS = 10
OUT_FOLDER = "plots_test"
USE_CENTROID_UPDATE = False
MIN_TRAIN_SAMPLES = 10
MAX_TRAIN_SAMPLES = 20
USE_HOT_DATA = True


def train_test_k_samples_per_label(X, Y, k):
    label_samples = defaultdict(list)

    for x, y in zip(X, Y):
        label_samples[y].append(x)

    X_train, y_train = [], []
    X_test, y_test = [], []

    for label, samples in label_samples.items():
        samples = np.array(samples)
        np.random.shuffle(samples)

        min_train_n_samples = min(k, len(samples) - 1) if len(samples) > 1 else 0

        X_train.extend(samples[:min_train_n_samples])
        y_train.extend([label] * min_train_n_samples)

        X_test.extend(samples[min_train_n_samples:])
        y_test.extend([label] * (len(samples) - min_train_n_samples))

    return (np.array(X_train), np.array(y_train)), (np.array(X_test), np.array(y_test))


def calculate_metrics(y_gt, y_predictions):
    confusion_mat = confusion_matrix(y_gt, y_predictions)
    classes = np.unique(y_gt)
    metrics = {}

    precision, recall, _, _ = precision_recall_fscore_support(y_gt, y_predictions, average='macro', zero_division=0)

    for count, cls in enumerate(classes):
        tp = confusion_mat[count, count]
        fn = confusion_mat[count, :].sum() - tp
        fp = confusion_mat[:, count].sum() - tp
        tn = confusion_mat.sum() - tp - fn - fp
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        tar = tp / (tp + fn) if (tp + fn) > 0 else 0
        far = fp / (fp + tn) if (fp + tn) > 0 else 0
        frr = fn / (tp + fn) if (tp + fn) > 0 else 0

        metrics[cls] = {
            'tp': tp,
            'fn': fn,
            'fp': fp,
            'tn': tn,
            'TAR': tar, 'FAR': far, 'FRR': frr,
            'precision': precision
        }

    return metrics


if __name__ == "__main__":
    if USE_CENTROID_UPDATE:
        use_update_text = "USE_CENTROID_UPDATE"
    else:
        use_update_text = "NO_UPDATE"

    print("Cold data: ")
    data_frame_cold = preprocessing.read_data(root_directory_index=ROOT_DIRECTORY_INDEX_COLD, dir=DATA_FOLDER_COLD)
    preprocessing.print_initial_ecu_statistics(data_frame_cold)
    X_cold = np.stack(data_frame_cold["Data"], axis=0)
    y_cold = data_frame_cold["Label_Code"].to_numpy()
    print(f"X_cold length: {len(X_cold)}, shape: {X_cold.shape}")

    if USE_HOT_DATA:
        print("Hot data: ")
        data_frame_hot = preprocessing.read_data(root_directory_index=ROOT_DIRECTORY_INDEX_HOT, dir=DATA_FOLDER_HOT)
        preprocessing.print_initial_ecu_statistics(data_frame_hot)
        X_hot = np.stack(data_frame_hot["Data"], axis=0)
        y_hot = data_frame_hot["Label_Code"].to_numpy()
        print(f"X_hot length: {len(X_hot)}, shape: {X_hot.shape}")

    cold_per_class_results = f'{OUT_FOLDER}/{use_update_text}_' \
                             f'{preprocessing.INDEX_TO_DATASET_MAP[ROOT_DIRECTORY_INDEX_COLD][0]}' \
                             f'_cold_perclass_results.csv'
    with open(cold_per_class_results, 'w') as f:
        f.write('Training_Samples,Run,Class_Code,Class_Name,TP,TN,FP,FN,TAR,FAR,FRR,Precision\n')
    f.close()

    if USE_HOT_DATA:
        hot_per_class_results = f'{OUT_FOLDER}/{use_update_text}_' \
                                f'{preprocessing.INDEX_TO_DATASET_MAP[ROOT_DIRECTORY_INDEX_HOT][0]}' \
                                f'_hot_perclass_results.csv'
        with open(hot_per_class_results, 'w') as f:
            f.write('Training_Samples,Run,Class_Code,Class_Name,TP,TN,FP,FN,TAR,FAR,FRR,Precision\n')
        f.close()

    for i in range(MIN_TRAIN_SAMPLES, MAX_TRAIN_SAMPLES + 1):
        per_class_cold_dict = defaultdict(
            lambda: {'TAR': [], 'FAR': [], 'FRR': [], 'precision': [], 'FN': [], 'TP': [], 'TN': [], 'FP': []})
        per_class_hot_dict = defaultdict(
            lambda: {'TAR': [], 'FAR': [], 'FRR': [], 'precision': [], 'FN': [], 'TP': [], 'TN': [], 'FP': []})

        for run in range(N_RUNS):
            (X_train_cold, y_train_cold), (X_test_cold, y_test_cold) = train_test_k_samples_per_label(X_cold, y_cold, i)
            pca = PCA(COMPONENTS)
            X_train_cold = pca.fit_transform(X_train_cold)
            X_test_cold = pca.transform(X_test_cold)

            nc_classifier = NearestCentroid()
            nc_classifier.fit(X_train_cold, y_train_cold)

            if run == 0 and i == MIN_TRAIN_SAMPLES:  # only on first run
                model_file_name = f'{OUT_FOLDER}/' \
                                  f'{preprocessing.INDEX_TO_DATASET_MAP[ROOT_DIRECTORY_INDEX_COLD][0]}' \
                                  f'_model_train_samples_{i}.pkl'
                joblib.dump(nc_classifier, model_file_name)

                # calculate memory footprint
                file_size = os.path.getsize(model_file_name)
                memory_size = sys.getsizeof(pickle.dumps(nc_classifier))
                memory_runtime = asizeof.asizeof(nc_classifier)
                print(f"Model saved: {model_file_name}")
                print(f"File size: {file_size} bytes ({file_size / 1024:.2f} KB)")
                print(f"Memory size: {memory_size} bytes ({memory_size / 1024:.2f} KB)")
                print(f"Runtime memory usage: {memory_runtime} bytes ({memory_runtime / 1024:.2f} KB)")

            print("Evaluation is running...")
            y_predictions_cold = nc_classifier.predict(X_test_cold)
            metrics_cold = calculate_metrics(y_test_cold, y_predictions_cold)

            for cls in np.unique(y_test_cold):
                if cls in metrics_cold:
                    per_class_cold_dict[cls]['TAR'].append(metrics_cold[cls]['TAR'])
                    per_class_cold_dict[cls]['FAR'].append(metrics_cold[cls]['FAR'])
                    per_class_cold_dict[cls]['FRR'].append(metrics_cold[cls]['FRR'])
                    per_class_cold_dict[cls]['precision'].append(metrics_cold[cls]['precision'])
                    per_class_cold_dict[cls]['FN'].append(metrics_cold[cls]['fn'])
                    per_class_cold_dict[cls]['TP'].append(metrics_cold[cls]['tp'])
                    per_class_cold_dict[cls]['TN'].append(metrics_cold[cls]['tn'])
                    per_class_cold_dict[cls]['FP'].append(metrics_cold[cls]['fp'])

            with open(cold_per_class_results, 'a') as f:
                for cls in np.unique(y_test_cold):
                    if cls in metrics_cold:
                        class_name = data_frame_cold[data_frame_cold['Label_Code'] == cls]['Label'].iloc[0]
                        f.write(
                            f'{i},{run},{cls},{class_name},'
                            f'{metrics_cold[cls]["tp"]},'
                            f'{metrics_cold[cls]["tn"]},'
                            f'{metrics_cold[cls]["fp"]},'
                            f'{metrics_cold[cls]["fn"]},'
                            f'{metrics_cold[cls]["TAR"]:.8f},'
                            f'{metrics_cold[cls]["FAR"]:.8f},'
                            f'{metrics_cold[cls]["FRR"]:.8f},'
                            f'{metrics_cold[cls]["precision"]:.8f}\n')
            f.close()

            if USE_HOT_DATA:
                previous_classes_counts = {label: np.sum(y_train_cold == label) for label in np.unique(y_train_cold)}
                (X_train_hot, y_train_hot), (X_test_hot, y_test_hot) = train_test_k_samples_per_label(X_hot, y_hot, i)

                X_train_hot = pca.transform(X_train_hot)
                X_test_hot = pca.transform(X_test_hot)

                labels = np.unique(y_train_hot)
                if USE_CENTROID_UPDATE:
                    for label in labels:
                        new_class_samples = X_train_hot[y_train_hot == label]
                        n_new_class = new_class_samples.shape[0]
                        new_centroid = new_class_samples.mean(axis=0)
                        old_centroid = nc_classifier.centroids_[label]
                        n_old_class = previous_classes_counts.get(label, 0)
                        updated_centroid = (n_old_class * old_centroid + n_new_class * new_centroid) / (
                                n_old_class + n_new_class)
                        nc_classifier.centroids_[label] = updated_centroid
                        previous_classes_counts[label] = n_old_class + n_new_class

                y_predictions_hot = nc_classifier.predict(X_test_hot)
                metrics_hot = calculate_metrics(y_test_hot, y_predictions_hot)

                for cls in np.unique(y_test_hot):
                    if cls in metrics_hot:
                        per_class_hot_dict[cls]['TAR'].append(metrics_hot[cls]['TAR'])
                        per_class_hot_dict[cls]['FAR'].append(metrics_hot[cls]['FAR'])
                        per_class_hot_dict[cls]['FRR'].append(metrics_hot[cls]['FRR'])
                        per_class_hot_dict[cls]['precision'].append(metrics_hot[cls]['precision'])
                        per_class_hot_dict[cls]['FN'].append(metrics_hot[cls]['fn'])
                        per_class_hot_dict[cls]['TP'].append(metrics_hot[cls]['tp'])
                        per_class_hot_dict[cls]['TN'].append(metrics_hot[cls]['tn'])
                        per_class_hot_dict[cls]['FP'].append(metrics_hot[cls]['fp'])

                with open(hot_per_class_results, 'a') as f:
                    for cls in np.unique(y_test_hot):
                        if cls in metrics_hot:
                            class_name = data_frame_hot[data_frame_hot['Label_Code'] == cls]['Label'].iloc[0]
                            f.write(
                                f'{i},{run},{cls},{class_name},'
                                f'{metrics_hot[cls]["tp"]},'
                                f'{metrics_hot[cls]["tn"]},'
                                f'{metrics_hot[cls]["fp"]},'
                                f'{metrics_hot[cls]["fn"]},'
                                f'{metrics_hot[cls]["TAR"]:.8f},'
                                f'{metrics_hot[cls]["FAR"]:.8f},'
                                f'{metrics_hot[cls]["FRR"]:.8f},'
                                f'{metrics_hot[cls]["precision"]:.8f}\n')
                f.close()

        with open(cold_per_class_results, 'a') as f:
            for cls in per_class_cold_dict:
                class_name = data_frame_cold[data_frame_cold['Label_Code'] == cls]['Label'].iloc[0]
                f.write(
                    f'{i},AVG,{cls},{class_name}'
                    f',{np.mean(per_class_cold_dict[cls]["TP"]):.1f},'
                    f'{np.mean(per_class_cold_dict[cls]["TN"]):.1f},'
                    f'{np.mean(per_class_cold_dict[cls]["FP"]):.1f},'
                    f'{np.mean(per_class_cold_dict[cls]["FN"]):.1f},'
                    f'{np.mean(per_class_cold_dict[cls]["TAR"]):.8f},'
                    f'{np.mean(per_class_cold_dict[cls]["FAR"]):.8f},'
                    f'{np.mean(per_class_cold_dict[cls]["FRR"]):.8f},'
                    f'{np.mean(per_class_cold_dict[cls]["precision"]):.8f}\n')
        f.close()

        if USE_HOT_DATA:
            with open(hot_per_class_results, 'a') as f:
                for cls in per_class_hot_dict:
                    class_name = data_frame_hot[data_frame_hot['Label_Code'] == cls]['Label'].iloc[0]
                    f.write(
                        f'{i},AVG,{cls},{class_name},'
                        f'{np.mean(per_class_hot_dict[cls]["TP"]):.1f},'
                        f'{np.mean(per_class_hot_dict[cls]["TN"]):.1f},'
                        f'{np.mean(per_class_hot_dict[cls]["FP"]):.1f},'
                        f'{np.mean(per_class_hot_dict[cls]["FN"]):.1f},'
                        f'{np.mean(per_class_hot_dict[cls]["TAR"]):.8f},'
                        f'{np.mean(per_class_hot_dict[cls]["FAR"]):.8f},'
                        f'{np.mean(per_class_hot_dict[cls]["FRR"]):.8f},'
                        f'{np.mean(per_class_hot_dict[cls]["precision"]):.8f}\n')
            f.close()
