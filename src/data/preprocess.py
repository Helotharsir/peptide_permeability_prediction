import pandas as pd
from pathlib import Path
from typing import List
import click

from rdkit import Chem
from rdkit.Chem import rdMolHash
from rdkit.Chem.MolStandardize import rdMolStandardize
from src.data.load_data import load_dataset, save_dataset

from openbabel import pybel

import logging
from sklearn.preprocessing import StandardScaler


def dedup_smiles_from_df(df:pd.DataFrame) -> pd.DataFrame:
    logging.info(f'Shape before dedup {df.shape}')
    logging.info('Standardizing tautomers, creating canonical smiles, removing duplicates...')
    for column in df.columns:
        if 'smiles' in column.lower():
            list_unique_canonical_smiles = []
            index_duplicate_smiles = []
            for i, smiles in enumerate(df[column]):
                mol = Chem.MolFromSmiles(smiles)
                mol = rdMolStandardize.CanonicalTautomer(mol)
                canonical_smiles = rdMolHash.MolHash(mol, rdMolHash.HashFunction.CanonicalSmiles)
                list_unique_canonical_smiles.append(canonical_smiles)
                if smiles not in list_unique_canonical_smiles:
                    list_unique_canonical_smiles.append(smiles)
                else:
                    index_duplicate_smiles.append(df.index[i])

    df = df.drop(index_duplicate_smiles)
    # logging.info(f'Shape after dedup {df.shape}')
    return df

def canonicalize_smiles(df:pd.DataFrame) -> pd.DataFrame:
    '''Standardizing molelcules using InchiKeys, Generating Canonical Smiles and dedupping DataFrame'''

    logging.info(f'Shape df before dedup {df.shape}')
    for column in df.columns:
        if 'smiles' in column.lower():
            index_unique_canonical_smiles = []
            list_unique_canonical_smiles = []
            index_duplicate_inchikey = []
            dict_duplicate_canonical_smiles = {}
            unique_inchikeys = []
            k = -1
            for i, smiles in enumerate(df[column]):
                mol = Chem.MolFromSmiles(smiles)
                if mol == None:
                    index_duplicate_inchikey.append(i)
                    logging.warning(f'Could not read molecule: {i}')
                    continue
                canonical_smiles = Chem.MolToSmiles(mol)
                inchikey = Chem.inchi.MolToInchi(mol)
                duplicate_found = False
                for j, inchi in enumerate(unique_inchikeys):
                    if inchi == inchikey:
                        index_duplicate_inchikey.append(df.index[i])
                        if not duplicate_found:
                            dict_duplicate_canonical_smiles[canonical_smiles] = [index_unique_canonical_smiles[j], [df.index[i]]]
                            k += 1
                        else:
                            dict_duplicate_canonical_smiles[canonical_smiles][1].append([index_unique_canonical_smiles[j]])
                        duplicate_found = True
                if not duplicate_found:
                    list_unique_canonical_smiles.append(canonical_smiles)
                    unique_inchikeys.append(inchikey)
                    index_unique_canonical_smiles.append(df.index[i])

    new_row_names = {0: 'Unique', 1: 'Duplicates'}
    df_duplicates = pd.DataFrame(data=dict_duplicate_canonical_smiles)
    df_duplicates.rename(index=new_row_names, inplace=True)


    df = df.drop(index_duplicate_inchikey)
    logging.info(f'Shape df after dedup {df.shape}')
    logging.info(f'Number of duplicate smiles removed {len(index_duplicate_inchikey)}')
    df[column] = list_unique_canonical_smiles
    df.insert(loc=10, column='InChiKey', value=unique_inchikeys) 
    logging.info(f'Shape df after adding InChiKey {df.shape}')
    return df, df_duplicates

def protonate_at_ph(df:pd.DataFrame, pH:float) -> pd.DataFrame:
    for column in df.columns:
        if 'smiles' in column.lower():
            list_smiles = []
            inchikeys = []
            for smiles in df[column]:
                mol = pybel.readstring("smi", smiles)

                # Protonate at pH 7.4
                mol.OBMol.CorrectForPH(7.4)

                # Add explicit hydrogens
                # mol.addh()

                # Convert back to SMILES
                mol.removeh()
                smiles = mol.write("smi").strip()
                inchikey = mol.write("inchi").strip()
                list_smiles.append(smiles)
                inchikeys.append(inchikey)
            df[column] = list_smiles
            for column in df.columns:
                if 'inchikey' in column.lower():
                    df[column] = inchikeys
                else:
                    df['InChiKey'] = inchikeys
    return df

def filter_columns(df:pd.DataFrame, columns_to_keep:List[str]) -> pd.DataFrame:
    columns = []
    for string in columns_to_keep:
        for column in df.columns:
            if string.lower() == 'permeability':
                if string.lower() == column.lower():
                    columns.append(column)
                continue
            if string.lower() in column.lower():
                columns.append(column)
    df = df[columns]
    return df

def standardize_dataset(df: pd.DataFrame):
    """
    Standardizes numeric features in a DataFrame using z-score normalization.

    Args:
        df: pandas DataFrame containing numeric features and optional labels
        label_cols: list of column names to exclude from scaling (e.g., labels)

    Returns:
        df_scaled: DataFrame with numeric features standardized
        scaler: fitted StandardScaler object (useful for transforming new data)
    """

    # Identify numeric features, excluding labels
    numeric_features = df.select_dtypes(include='number').columns.difference(label_cols)
    
    # Initialize scaler
    scaler = StandardScaler()
    
    # Copy df to avoid modifying original
    df_scaled = df.copy()
    
    # Fit and transform numeric features
    df_scaled[numeric_features] = scaler.fit_transform(df_scaled[numeric_features])
    
    return df_scaled, scaler
    
@click.command()
@click.argument("input")
@click.option("--filetype", type=click.Choice(['json', 'parquet', 'csv']), default='json', help='Filetype of output file (default=json)')
@click.option("--pH", default=7.4, help="pH used to protonate macrocycles")
def main(input, filetype, ph):
    logging.info(f"Loading {input}...")
    df = load_dataset(input, clean_smiles=False)
    logging.info('Dedupping Smiles')
    df, df_duplicates = canonicalize_smiles(df)
    logging.info(f'Protonating at pH {ph}')
    df = protonate_at_ph(df, ph)
    logging.info(f'Filtering columns')
    df = filter_columns(df, ['SMILES', 'InChiKey', 'Permeability'])
    output = input.split(".")[0]
    duplicates_path = output + '_duplicates.csv'
    logging.info(f'Saving Duplicate SMILES, both kept and removed for inspection {duplicates_path}')
    logging.info(f'NOTE: Add 2 to index value when looking in excel due to header and 1-based index')
    save_dataset(df, input, filetype=filetype, current_step='preprocess', prior_step='format')

if __name__ == '__main__':
    logging.basicConfig(
        filename='preprocessing_data.log',
        filemode='w',
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(message)s'
    )
    main()


