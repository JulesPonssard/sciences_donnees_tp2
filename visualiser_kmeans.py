"""Visualiser les affectations exportées par kmeans.py, sans réentraîner K-means.

Depuis la racine du projet :
    python tp2/visualiser_kmeans.py
    python tp2/visualiser_kmeans.py --experience attributs_reduits --k 3
    python tp2/visualiser_kmeans.py --x fear_intensity --y anger_intensity

Exécuter kmeans.py une fois après l'ajout de l'export des affectations.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA


DOSSIER = Path(__file__).resolve().parent


def afficher_resultats(donnees, k=3, nom="cinq_attributs", x=None, y=None):
    """Comparer les mêmes points colorés par cluster puis par sentiment.

Les colonnes *_intensity du tableau sont les attributs utilisés par K-means.
La PCA sert uniquement à afficher ces données, sans modifier les clusters.
Renvoie la figure et enregistre un PNG à côté du script.
"""
    attributs = [c for c in donnees.columns if c.endswith("_intensity")]
    colonne_cluster = f"cluster_k{k}"
    if colonne_cluster not in donnees:
        raise ValueError(f"Aucune affectation pour K={k} dans ce tableau.")
    if len(attributs) < 2 or "sentiment" not in donnees:
        raise ValueError("Il faut au moins deux attributs et la colonne sentiment.")
    x = x or attributs[0]
    y = y or attributs[1]
    if x not in attributs or y not in attributs or x == y:
        raise ValueError(f"Choisir deux attributs distincts parmi {attributs}.")

    X = donnees[attributs]
    clusters = donnees[colonne_cluster].to_numpy()
    sentiments = donnees["sentiment"].to_numpy()
    # Même échelle brute que dans kmeans.py ; PCA centre les données.
    pca = PCA(n_components=2)
    projection = pca.fit_transform(X)
    variance = pca.explained_variance_ratio_ * 100
    groupes = np.sort(np.unique(clusters))
    couleurs = plt.get_cmap("tab10")

    fig, axes = plt.subplots(2, 2, figsize=(14, 10), layout="constrained")
    vues = [
        (projection, f"PC1 ({variance[0]:.1f} %)", f"PC2 ({variance[1]:.1f} %)"),
        (X[[x, y]].to_numpy(), x, y),
    ]
    for ligne, (points, etiquette_x, etiquette_y) in enumerate(vues):
        ax_clusters, ax_sentiments = axes[ligne]
        for i, groupe in enumerate(groupes):
            masque = clusters == groupe
            couleur = couleurs(i % 10)
            ax_clusters.scatter(
                points[masque, 0], points[masque, 1],
                color=couleur, s=14, alpha=0.4,
                label=f"Cluster {groupe} (n={masque.sum()})",
            )
            # Moyenne des points du groupe dans cette vue.
            centre = points[masque].mean(axis=0)
            ax_clusters.scatter(*centre, color=couleur, marker="X", s=180,
                                edgecolors="black", linewidths=1)
        for sentiment, libelle, couleur in [
            (-1, "Négatif", "#d62728"),
            (0, "Neutre", "#7f7f7f"),
            (1, "Positif", "#2ca02c"),
        ]:
            masque = sentiments == sentiment
            ax_sentiments.scatter(
                points[masque, 0], points[masque, 1],
                color=couleur, s=14, alpha=0.4,
                label=f"{libelle} (n={masque.sum()})",
            )
        ax_clusters.set_title("Groupes K-means — croix : moyennes des groupes")
        ax_sentiments.set_title("Sentiments réels — mêmes points, mêmes positions")
        for ax in (ax_clusters, ax_sentiments):
            ax.set_xlabel(etiquette_x)
            ax.set_ylabel(etiquette_y)
            ax.grid(alpha=0.2)
            ax.legend(fontsize=8)
        # Échelles identiques pour faciliter la comparaison gauche/droite.
        ax_sentiments.set_xlim(ax_clusters.get_xlim())
        ax_sentiments.set_ylim(ax_clusters.get_ylim())

    fig.suptitle(
        f"{nom} — K={k} — {len(donnees)} observations\n"
        f"PCA : {variance.sum():.1f} % de variance représentée ; "
        "un chevauchement en 2D peut masquer une séparation dans les autres dimensions.",
        fontsize=12,
    )
    sortie = DOSSIER / f"visualisation_{nom}_k{k}_{x}_{y}.png"
    fig.savefig(sortie, dpi=160)
    print(f"Figure enregistrée : {sortie}")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experience", default="cinq_attributs",
                        choices=["cinq_attributs", "attributs_reduits"])
    parser.add_argument("--k", type=int, default=3, choices=range(3, 11))
    parser.add_argument("--x", help="Attribut de l'axe horizontal de la seconde vue")
    parser.add_argument("--y", help="Attribut de l'axe vertical de la seconde vue")
    args = parser.parse_args()
    fichier = DOSSIER / f"affectations_{args.experience}.csv"
    if not fichier.exists():
        parser.error(f"{fichier.name} absent : exécuter d'abord kmeans.py.")
    donnees = pd.read_csv(fichier)
    try:
        afficher_resultats(donnees, args.k, args.experience, args.x, args.y)
    except ValueError as erreur:
        parser.error(str(erreur))
    plt.show()


if __name__ == "__main__":
    main()
