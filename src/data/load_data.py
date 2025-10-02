import pandas as pd
from pathlib import Path
import click
import ast
import logging

def safe_eval(x):
    ''' Attempts to transform string into python object using literal_eval in ast'''
    try:
        return ast.literal_eval(x)
    except (ValueError, SyntaxError):
        return x  # Keep

def is_number(s):
    '''Checks if string is a number'''
    try:
        float(s)
        return True
    except ValueError:
        return False

def normalize_dataframe_types(df:pd.DataFrame) -> pd.DataFrame:
    ''' Normalizes datatypes in DataFrame'''
    for column in df.columns:
        if type(df[column][0]) == str and df[column][0].startswith('['):
            df[column] = df[column].fillna('[]')
            df[column] = df[column].map(safe_eval)

        if type(df[column][0]) == str and df[column][0].isdigit():
            df[column] = df[column].map(int)
        elif type(df[column][0]) == str and is_number(df[column][0]):
            df[column] = df[column].map(float)
    return df

def load_dataset(path: str, clean_smiles=True) -> pd.DataFrame:
    ''' Loads csv containing'''
    if path.endswith('.csv'):
        df = pd.read_csv(path, dtype=object)
    elif path.endswith('.parquet'):
        df = pd.read_parquet(path)

    df = df.dropna(subset=['SMILES', 'Permeability'])
    if clean_smiles:
        for column in df.columns:
            if 'smiles' in column.lower():
                df[column] = df[column].str.strip().str.replace(' ', '')
    return df

@click.command()
@click.option("--input", required=True, help="Path to raw data")
@click.option("--output", required=True, help="Path to cleaned data")
def main(input, output):
    logging.info(f"Loading {input}...")
    df = load_dataset(input)
    logging.info('Normalizing DataFrame Types...')
    df = normalize_dataframe_types(df)
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    logging.info(f"Saving to {output}")
    if output.endswith('.parquet'):
        df.to_parquet(output, index=False)
    elif output.endswith('.csv'):
        df.to_csv(output, index=False)

if __name__ == "__main__":
    logging.basicConfig(
        filename='loading_data.log',
        filemode='w',
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(message)s'
    )
    main()