
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Draw
from typing import List
from src.data.load_data import load_dataset
from openbabel import pybel

import click

def visualize_molecules(
    df: pd.DataFrame,
    indices: List[int],
    smiles_column: str = "SMILES",
    n_per_row = 5,
    mol_size = (250, 250),
    highlight: bool = True,
):    
    mols = []
    legends = []

    for idx in indices:
        smiles = df.loc[idx, smiles_column]
        # Create a Pybel molecule from SMILES
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            continue
        if highlight:
            Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
        mols.append(mol)
        legends.append(str(idx))  # label with row index (can swap for ID/sequence)

    if len(indices) > 1:
        return Draw.MolsToGridImage(
            mols,
            molsPerRow=n_per_row,
            subImgSize=mol_size,
            legends=legends
        )
    else:
        return Draw.MolToImage(mols[0], size=mol_size)

@click.command()
@click.argument("input")
@click.option("--smiles_column", help="Name of smiles column", default='SMILES')
@click.option("--indices", help="Indices to draw", default='0,1,2,3,4,5,6,7,8,9')
@click.option("--n_per_row", help='Number of molecules per row', default=5)
def main(input, smiles_column, indices, n_per_row):
    '''Visualize molecules in dataframe
    
    INPUT is the path to the file to load (.csv, .parquet)'''
    indices = [int(i) for i in indices.split(',')]
    df = load_dataset(input, clean_smiles=False)
    img = visualize_molecules(df, indices, smiles_column, n_per_row)
    img.show()

if __name__ == '__main__':
    main()