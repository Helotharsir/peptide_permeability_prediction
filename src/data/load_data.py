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
        df = pd.read_csv(path)
    elif path.endswith('.parquet'):
        df = pd.read_parquet(path)
    elif path.endswith('.json'):
        df = pd.read_json(path)
    
    df = normalize_dataframe_types(df)

    df = df.dropna(subset=['SMILES', 'Permeability'])
    if clean_smiles:
        for column in df.columns:
            if 'smiles' in column.lower():
                df[column] = df[column].str.strip().str.replace(' ', '')
    return df
def save_dataset(df, input, filetype='json', current_step='format', prior_step=''):
    if prior_step == '':
        output = '_'.join([input.split('.')[0], current_step]) + f'.{filetype}'  
    else:
        output = '_'.join(input.split('_')[0:-1] + [current_step]) + f'.{filetype}'    
    logging.info(f"Saving to {output}")
    if filetype == 'parquet':
        df.to_parquet(output, index=False)
    elif filetype == 'csv':
        df.to_csv(output, index=False)
    elif filetype == 'json':
        df.to_json(output, index=False)
    else:
        print('Please select a filetype from the following [json parquet csv] (default=json)')
@click.command()
@click.argument("input")
@click.option("--filetype", type=click.Choice(['json', 'parquet', 'csv']), default='json', help='Filetype of output file (default=json)')
def main(input, filetype):
    logging.info(f"Loading {input}...")
    df = load_dataset(input)
    logging.info('Formatting DataFrame Types...')
    df = normalize_dataframe_types(df)
    save_dataset(df, input, filetype=filetype)
if __name__ == "__main__":
    logging.basicConfig(
        filename='loading_data.log',
        filemode='w',
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(message)s'
    )
    main()