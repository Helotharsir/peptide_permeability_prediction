
import pandas as pd
import pickle

import click
from sklearn.preprocessing import StandardScaler, normalize
from src.data.load_data import load_dataset, save_dataset
import numpy as np
import ast
import json

def standardize_numeric(df:pd.DataFrame):
    numeric_cols = df.select_dtypes(include='number').columns.tolist()
    scaler = StandardScaler()
    scaled_values = scaler.fit_transform(df[numeric_cols])
    df_scaled = pd.DataFrame(scaled_values, columns=numeric_cols, index=df.index)
    return df_scaled, scaler

def tuple_to_dense(fp_tuple: tuple) -> np.array:
    if type(fp_tuple) == str:
        fp_tuple = ast.literal_eval(fp_tuple)
    counts_dict, _, fpsize = fp_tuple
    arr = np.zeros(fpsize, dtype=int)
    for idx, val in counts_dict.items():
        arr[idx] = val
    return arr

def normalize_counts(df:pd.DataFrame, fp_col:str):
    # Expand the list column into separate columns
    dense_array = np.vstack(df[fp_col].tolist())
    dense_l2 = normalize(dense_array, norm='l2', axis=1)
    df_dense_l2 = pd.DataFrame({'MorgFP': dense_l2.tolist()}, index=df.index)
    return df_dense_l2

def standardize_df(df:pd.DataFrame, fp_col:str, is_count=True):
    keep_columns = []
    for column in df.columns:
        if 'smiles' in column.lower():
            keep_columns.append(column)
        elif 'inchikey' in column.lower():
            keep_columns.append(column)

    df_numeric_standard, numeric_scale = standardize_numeric(df)
    print(df_numeric_standard)
    if is_count:
        df_count_normalized = normalize_counts(df, fp_col)
        df_final = pd.concat([df[keep_columns], df_numeric_standard, df_count_normalized], axis=1)
    else:
        df_final = pd.concat([df[keep_columns], df_numeric_standard, df[fp_col]], axis=1)
    return df_final, numeric_scale

@click.command()
@click.argument('input')
@click.option("--filetype", type=click.Choice(['json', 'parquet', 'csv']), default='json', help='Filetype of output file (default=json)')
@click.option('--fp_col', default='MorgFP')
def main(input, filetype, fp_col):
    df = load_dataset(input)
    print(df)
    if 'bit' in input:
        vector_type = 'bit'
        is_count=False
    else:
        vector_type = 'count'
        is_count=True
    df_standard, numeric_scaler = standardize_df(df, fp_col, is_count=is_count)
    if numeric_scaler:
        with open(input.split(".")[0] + f'_standardize_feature{vector_type}' + "_num_scal.pkl", 'wb') as f:
            pickle.dump(numeric_scaler, f)
    save_dataset(df_standard, input, filetype=filetype, current_step=f'standardize_feature{vector_type}', prior_step='feature')
if __name__ == '__main__':
    main()