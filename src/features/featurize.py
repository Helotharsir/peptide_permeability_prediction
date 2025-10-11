from pathlib import Path
from typing import List
import logging

import pandas as pd
import numpy as np
import pickle

import click

from rdkit import Chem
from rdkit.Chem import Descriptors
from rdkit.Chem import AllChem

from src.data.load_data import load_dataset, save_dataset

def molfromsmiles(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        try:
            # Sanitize but skip kekulization
            mol = Chem.MolFromSmiles(smiles, sanitize=False)
            Chem.SanitizeMol(
                mol, 
                sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_KEKULIZE
            )
            print('Sanitized without kekulization')
        except:
            print('Skipping due to inability to sanitize')
            # skip molecules that still fail
            return None
    return mol
def compute_descriptors(mol):
    features = {
        "MolWt": Descriptors.MolWt(mol),
        "LogP": Descriptors.MolLogP(mol),
        "NumHDonors": Descriptors.NumHDonors(mol),
        "NumHAcceptors": Descriptors.NumHAcceptors(mol),
        "TPSA": Descriptors.TPSA(mol),
        "NumRotatableBonds": Descriptors.NumRotatableBonds(mol)
    }
    return features

def gen_dense_fp(morgfp:dict, fpsize):
    fp_array = np.zeros(fpsize, dtype=int)
    for idx, count in morgfp.items():
        fp_array[idx] = count
    return fp_array

def compute_morgfp(mol, radius=3, fp_size=2048, vector_type='count'):
    if vector_type == 'count':
        fpgen = AllChem.GetMorganGenerator(radius=radius, fpSize=fp_size)
        morgfp = fpgen.GetCountFingerprint(mol).GetNonzeroElements()
        morgfp = gen_dense_fp(morgfp, fp_size)
    elif vector_type == 'bit':
        fpgen = AllChem.GetMorganGenerator(radius=radius, fpSize=fp_size)
        morgfp = np.array(list(fpgen.GetFingerprint(mol).ToBitString())).astype(int)
    return morgfp

def featurize_df(df:pd.DataFrame, radius=3, fp_size=2048, vector_type='count') -> pd.DataFrame :
    morgfps = []
    features = []
    for column in df.columns:
        if 'smiles' in column.lower():
            for i, smiles in enumerate(df[column]):
                mol = molfromsmiles(smiles)
                morgfp = compute_morgfp(mol, radius=radius, fp_size=fp_size,vector_type=vector_type)
                morgfps.append(morgfp)
                features.append(compute_descriptors(mol))
    features = pd.DataFrame(features, index=df.index)
    df = pd.concat([df, features], axis=1)
    return df, morgfps
@click.command()
@click.argument('input')
@click.option("--filetype", type=click.Choice(['json', 'parquet', 'csv']), default='json', help='Filetype of output file (default=json)')
@click.option('--radius', default=3, type=int, help='Select radius for morgan fingerprint (default=3).')
@click.option('--fp_size', default=2048, type=int, help='Select size of vector (default=2048)')
@click.option('--fp_vector_type', type=click.Choice(['count', 'bit']), default='count', help='Select the type of vector used for morgan fingerprint (default=count).')
def main(input, filetype, radius, fp_size, fp_vector_type):
    df = load_dataset(input)
    df, morgfps = featurize_df(df, radius, fp_size, fp_vector_type)

    if filetype != 'json':
        with open(input.split(".")[0] + "_MorgFPs.pkl", 'wb') as f:
            pickle.dump(morgfps, f)
    else:
        df['MorgFP'] = pd.Series(morgfps, index=df.index)

    print(df)
        
    save_dataset(df, input, filetype=filetype, current_step=f'feature{fp_vector_type}', prior_step='preprocess')

if __name__ == '__main__':
    logging.basicConfig(
        filename='featurization.log',
        filemode='w',
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(message)s'
    )
    main()


