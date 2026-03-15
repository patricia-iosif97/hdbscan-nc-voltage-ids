import os
import pandas as pd
from typing import List, Dict, Union

INDEX_TO_DATASET_MAP: Dict[int, List[Union[str, Dict[int, str]]]] = {
    0: ['CIVIC', {0: 'ECU1', 1: 'ECU2', 2: 'ECU3', 3: 'ECU4', 4: 'ECU5', 5: 'ECU6'}],
    1: ['CORSA', {0: 'ECU1', 1: 'ECU2', 2: 'ECU3', 3: 'ECU4'}],
    2: ['DUSTER', {0: 'ECU1', 1: 'ECU2', 2: 'ECU3'}],
    3: ['ECOSPORT', {0: 'ECU1', 1: 'ECU2', 2: 'ECU3', 3: 'ECU4', 4: 'ECU5'}],
    4: ['FIESTA', {0: 'ECU1', 1: 'ECU2', 2: 'ECU3', 3: 'ECU4', 4: 'ECU5', 5: 'ECU6', 6: 'ECU7'}],
    5: ['I20', {0: 'ECU1', 1: 'ECU2', 2: 'ECU3', 3: 'ECU4', 4: 'ECU5', 5: 'ECU6'}],
    6: ['IX35', {0: 'ECU1', 1: 'ECU2', 2: 'ECU3', 3: 'ECU4', 4: 'ECU5', 5: 'ECU6'}],
    7: ['KUGA', {0: 'ECU1', 1: 'ECU2', 2: 'ECU3', 3: 'ECU4', 4: 'ECU5', 5: 'ECU6', 6: 'ECU7', 7: 'ECU8', 8: 'ECU9', 9: 'ECU10', 10: 'ECU11'}],
    8: ['LOGAN', {0: 'ECU1', 1: 'ECU2', 2: 'ECU3', 3: 'ECU4', 4: 'ECU5', 5: 'ECU6'}],
    9: ['JOHNDEERE', {0: 'ECU1', 1: 'ECU2', 2: 'ECU3'}],
    10: ['CIVIC_10min_dynamic_aligned', {0: 'ECU1', 1: 'ECU2', 2: 'ECU3', 3: 'ECU4', 4: 'ECU5', 5: 'ECU6'}],
    11: ['CIVIC_30min_dynamic_aligned', {0: 'ECU1', 1: 'ECU2', 2: 'ECU3', 3: 'ECU4', 4: 'ECU5', 5: 'ECU6'}],
    12: ['CIVIC_60min_dynamic_aligned', {0: 'ECU1', 1: 'ECU2', 2: 'ECU3', 3: 'ECU4', 4: 'ECU5', 5: 'ECU6'}],
    13: ['FIESTA_30min_static_aligned', {0: 'ECU1', 1: 'ECU2', 2: 'ECU3', 3: 'ECU4', 4: 'ECU5', 5: 'ECU6', 6: 'ECU7'}],
    14: ['FIESTA_60min_static_aligned', {0: 'ECU1', 1: 'ECU2', 2: 'ECU3', 3: 'ECU4', 4: 'ECU5', 5: 'ECU6', 6: 'ECU7'}],
}

ECU_TO_IDS = {}


def get_key_from_value(given_map: Dict[int, str], val: str) -> str:
    for key, value in given_map.items():
        if val == value:
            return key
    return 'Key does not exist'


def read_data(root_directory_index: int, dir="data/ECU_PRINT_GT") -> (List[List[float]], List[int]):
    data, time, labels, ids, files = [], [], [], [], []
    root = os.path.join(dir, INDEX_TO_DATASET_MAP.get(root_directory_index)[0])
    # 'data/ECU_PRINT_GT' -> for clustering
    for item in os.listdir(root):
        if os.path.isdir(os.path.join(root, item)):
            label = item
            print(item)
            ECU_TO_IDS[item] = []
            for sub_item in os.listdir(os.path.join(root, item)):
                print(f'Subdirectory: {sub_item}')
                ECU_TO_IDS[item].append(sub_item)
                for file in os.listdir(os.path.join(root, item, sub_item)):
                    file_name = os.path.join(root, item, sub_item, file)
                    print(f'Reading data from file: {file_name}')
                    df = pd.read_csv(file_name, sep=',', header=[3])
                    df.drop(labels=0, axis='index', inplace=True)
                    df.reset_index(inplace=True, drop=True)
                    # for JD, use channels C and D instead of A and B
                    df['Channel C'] = pd.to_numeric(df['Channel C'], errors='coerce').fillna(0).astype(float)
                    df['Channel D'] = pd.to_numeric(df['Channel D'], errors='coerce').fillna(0).astype(float)
                    df['Time'] = pd.to_numeric(df['Time'], errors='coerce').fillna(0).astype(float)
                    data.append((df['Channel C'] - df['Channel D']).to_numpy())
                    time.append(df['Time'].to_numpy())
                    labels.append(label)
                    ids.append(sub_item)
                    files.append(file_name)

    dataset = pd.DataFrame(
        {
            'Data': data,
            'Time': time,
            'Label': labels,
            'Id': ids,
            'File_Name': files
         }
    )
    dataset["Label_Code"] = dataset.Label.astype("category").cat.codes
    print_initial_ecu_statistics(dataset)

    return dataset


def print_initial_ecu_statistics(dataset):
    pd.set_option('display.max_rows', 500)
    pd.set_option('display.max_columns', 500)
    pd.set_option('display.width', 1000)
    print('\nActual ECU statistics:\n')
    print(dataset.groupby('Label')['Data'].count())
    print("\n\nIds:\n\n")
    id_counts_df = dataset.groupby(['Label', 'Id'])['Data'].count()
    print(id_counts_df)
    ecu = "ECU1"
    print(ecu)
    s = ""
    i = 1
    j = 0
    max_ecu = len(dataset.groupby('Label')['Data'].count())
    for index, value in id_counts_df.items():
        if index[0] != ecu:
            ecu = index[0]
            print(s)
            s = ""
            print()
            print(ecu)
            i += 1
        s += f"{index[1].split('_')[0]}, "
        j += 1
        if i == max_ecu and j == len(id_counts_df):
            print(s)
            print()
