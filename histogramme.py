import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from itertools import combinations
from pathlib import Path

def generate_histogram(data,bins=10):
    """
    Generate a histogram from the given data.
    Parameters:
    data (pd.DataFrame): The input data for which the histogram is to be generated.
    Returns:
    np.ndarray: The histogram values.
    """
    # Assuming 'data' is a pandas DataFrame with numerical values
    bin_edges = np.histogram_bin_edges(data.to_numpy().ravel(), bins=bins)
    
    histograms = {
        column: np.histogram(data[column], bins=bin_edges)[0]
        for column in data.columns
    }
    print(f" {histograms}")
    return histograms, bin_edges

def display_histogram(histograms, bin_edges):
    """
    Display the histogram using matplotlib.
    Parameters:
    histogram (np.ndarray): The histogram values to be displayed.
    """

    labels = {
        'valence_intensity': 'Valence',
        'fear_intensity': 'Peur',
        'anger_intensity': 'Colère',
        'happiness_intensity': 'Joie',
        'sadness_intensity': 'Tristesse',
    }
    fig, ax = plt.subplots(figsize=(10, 6), layout='constrained')
    for column, histogram in histograms.items():
        ax.bar(
            bin_edges[:-1], histogram, width=np.diff(bin_edges),
            align='edge', alpha=0.5, label=labels.get(column, column),
            edgecolor='white', linewidth=0.7,
        )
    ax.set_xlabel('Intensité mesurée', fontsize=12)
    ax.set_ylabel('Effectif (nombre d’observations)', fontsize=12)
    ax.set_title(
        'Distribution des intensités\n'
        + ' / '.join(labels.get(column, column) for column in histograms),
        fontsize=14, pad=15,
    )
    ax.tick_params(axis='both', labelsize=11)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_axisbelow(True)
    ax.grid(axis='y', alpha=0.3)
    ax.legend(title='Variable mesurée', fontsize=11, title_fontsize=11)
    plt.show()    

def main():
    """
    Main function to execute the histogram generation and display.
    """
    # Example data for histogram
    data_pd = pd.read_csv(Path(__file__).with_name('dataTp2.csv'))
    columns_all = data_pd.columns[1:-1]  # Assuming the first column is an index or non-numeric
    column_paire = list(combinations(columns_all, 2))
    for paire in column_paire:
        histograms, bin_edges = generate_histogram(data_pd[list(paire)], bins=10)
        display_histogram(histograms, bin_edges)
    
if __name__ == "__main__":
    main()
