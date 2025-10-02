import pandas as pd
from pathlib import Path
import click

from rdkit import Chem
from rdkit.Chem import rdMolHash
from rdkit.Chem.MolStandardize import rdMolStandardize
from load_data import load_dataset

import logging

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

@click.command()
@click.option("--input", required=True, help="Path to raw data")
@click.option("--output", required=True, help="Path to cleaned data")
def main(input, output):
    logging.info(f"Loading {input}...")
    df = load_dataset(input, clean_smiles=False)
    df, df_duplicates = canonicalize_smiles(df)
    logging.info(f"Saving to {output}")
    duplicates_path = Path(output).parent / 'duplicates.csv'
    logging.info(f'Saving Duplicate SMILES, both kept and removed for inspection {duplicates_path}')
    logging.info(f'NOTE: Add 2 to index value when looking in excel due to header and 1-based index')
    if output.endswith('.parquet'):
        df.to_parquet(output, index=False)
    elif output.endswith('.csv'):
        df.to_csv(output, index=False)
    df_duplicates.to_csv(duplicates_path)
if __name__ == '__main__':
    logging.basicConfig(
        filename='preprocessing_data.log',
        filemode='w',
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(message)s'
    )
    main()


