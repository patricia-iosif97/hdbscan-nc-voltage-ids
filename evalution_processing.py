import pandas as pd

pd.set_option('display.max_rows', None)


def print_clusters_composition(dataset):
    pd.set_option('display.max_rows', 500)
    pd.set_option('display.max_columns', 500)
    pd.set_option('display.width', 1000)
    predictions = dataset['Prediction'].unique()
    print(f"N clusters {len(predictions)}")
    for prediction in predictions:
        if prediction == -1:
            dataset['Prediction'] = dataset['Prediction'].replace(-1, 'Outliers')
        else:
            dataset['Prediction'] = dataset['Prediction'].replace(prediction, f'Cluster {prediction + 1}')
    id_counts_df = dataset.groupby(['Prediction', 'Label', 'Id'])['Data'].count()
    total_predictions_df = dataset.groupby(['Prediction'])['Data'].count()
    print('\n\nTotal Predictions:\n')
    print(total_predictions_df)
    print('\n\nId Predictions:\n')
    print(id_counts_df.to_string())
