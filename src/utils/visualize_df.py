
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import click

from src.data.load_data import load_dataset

def visualize_df(
    df: pd.DataFrame,
):  
    df = df.apply(pd.to_numeric, errors='ignore')
    df["Permeability Label"] = pd.qcut(df["Permeability"], 4, labels=["Low", "Medium-Low", "Medium-High", "High"])
    numeric_df = df.select_dtypes(include='number')
    numeric_df["Permeability Label"] = df["Permeability Label"]
    label_col = "Permeability Label"
    features = [col for col in numeric_df.columns if col != label_col]
    if len(features) <= 10:  # keep readable
        sns.pairplot(df, vars=features, hue=label_col, diag_kind="kde", corner=True)
        plt.suptitle("Pairwise Feature Distributions by Label", y=1.02)
        plt.show()
    corr = df[features].corr(method='pearson')
    plt.figure(figsize=(1.2*len(features), 1.2*len(features)))  # bigger figure for more features
    sns.heatmap(
        corr, 
        annot=True,           # no numbers
        cmap='coolwarm', 
        vmin=-1, vmax=1,
        square=True, 
        linewidths=0.5,
        cbar_kws={"shrink": 0.8},
        xticklabels=True, 
        yticklabels=True
    )
    plt.title("Pearson Correlation Between Numeric Descriptors", fontsize=14)
    plt.xticks(rotation=45, ha='right', fontsize=10)
    plt.yticks(fontsize=10)
    plt.tight_layout()
    plt.show()
@click.command()
@click.argument("input")
def main(input):
    '''Visualize molecules in dataframe
    
    INPUT is the path to the file to load (.csv, .parquet)'''
    df = load_dataset(input, clean_smiles=False)
    visualize_df(df)
if __name__ == '__main__':
    main()