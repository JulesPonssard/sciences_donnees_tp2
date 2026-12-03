"""TP 2, section 2.3 — Clustering spectral : code à compléter.

Lancement depuis la racine du projet : python tp2/spectral.py
Dépendances : numpy, pandas, scipy, scikit-learn (déjà utilisées par le TP).
Compléter les trous S1 à S6 dans l'ordre. Les exports sont fournis.
Il faut disposer des CSV de K-means sur les CINQ attributs, avant amélioration.
Importer kmeans ne lance pas ses expériences.

POURQUOI LE CLUSTERING SPECTRAL ?
1. Relier chaque observation à ses voisins pour former un graphe de similarité.
2. Utiliser les vecteurs propres du laplacien de ce graphe pour représenter
   les observations dans un nouvel espace (calcul effectué par scikit-learn).
3. Regrouper les observations dans cet espace. Ici, l'étape finale utilise
   K-means : la différence avec la référence est la représentation utilisée.

On conserve les cinq attributs BRUTS et toutes les observations, comme pour
K-means. Les sentiments servent uniquement à l'évaluation après clustering.
On reprend K=3 et les K optimaux déjà trouvés en section 2.2, sans rechercher
de nouveaux optimums et sans refaire les travaux d'amélioration.

Documentation :
https://scikit-learn.org/stable/modules/generated/sklearn.cluster.SpectralClustering.html
"""

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.cluster import SpectralClustering

from kmeans import (
    DOSSIER, GRAINE, a_completer, charger_donnees, choisir_k, evaluer_sentiments,
)


# Nombre de voisins du graphe, DISTINCT du nombre K de clusters.
# 15 est un point de départ à justifier, pas une valeur optimale démontrée.
# Un graphe trop fragmenté peut nécessiter davantage de voisins.
# Ne pas sélectionner ce paramètre en consultant les sentiments réels.
N_VOISINS = 15


def recuperer_valeurs_k():
    """Lire les résultats de référence ; aucun K-means n'est recalculé."""
    fichier = DOSSIER / "indices_cinq_attributs.csv"
    if not fichier.exists():
        raise FileNotFoundError("Exécute d'abord kmeans.py pour créer les indices de référence.")

    # TROU S1 : lire le CSV fichier dans un DataFrame.
    # Indice : fonction read_csv de pandas.
    # K doit rester une colonne : choisir_k la lit avec .loc[..., "K"].
    tableau = pd.read_csv(fichier)

    # TROU S2 : obtenir les deux K optimaux grâce à choisir_k, importée ci-dessus.
    # Cette fonction reçoit le tableau et renvoie deux entiers.
    k_silhouette, k_db = choisir_k(tableau)

    # Fourni : dédupliquer les valeurs si les critères choisissent le même K.
    return sorted({3, k_silhouette, k_db})


def explorer_spectral(X, y, valeurs_k):
    """Apprendre sans y, puis évaluer avec la même règle que K-means."""
    observations = X.copy()
    observations["sentiment"] = y.to_numpy()
    comparaisons = []
    diagnostics = []
    for k in valeurs_k:
        print(f"Clustering spectral pour K={k}, voisins={N_VOISINS}...")

        # TROU S3 : construire un SpectralClustering.
        # Paramètres : n_clusters=k, affinity="nearest_neighbors",
        # n_neighbors=N_VOISINS, assign_labels="kmeans", n_init=10,
        # random_state=GRAINE et eigen_solver="arpack".
        # Le graphe de voisins évite une matrice RBF dense de 30000 x 30000.
        # La décomposition spectrale peut tout de même prendre du temps.
        modele = SpectralClustering(
            n_clusters=k,
            affinity="nearest_neighbors",
            n_neighbors=N_VOISINS,
            assign_labels="kmeans",
            n_init=10,
            random_state=GRAINE,
            eigen_solver="arpack"
        )

        # TROU S4 : apprendre sur X et récupérer un cluster par observation.
        # Indice : méthode fit_predict du modèle ; ne jamais lui passer y.
        clusters = modele.fit_predict(X)

        if np.asarray(clusters).shape != (len(X),):
            raise ValueError("Il faut exactement un numéro de cluster par observation.")
        n_groupes = len(np.unique(clusters))
        print(f"Nombre de groupes obtenus : {n_groupes}")
        if n_groupes != k:
            print("Attention : le nombre de groupes obtenus diffère du K demandé.")

        # Diagnostic fourni : une composante est une partie isolée du graphe.
        n_composantes, _ = connected_components(modele.affinity_matrix_, directed=False)
        print(f"Nombre de composantes connexes du graphe : {n_composantes}")
        if n_composantes > 1:
            print("Graphe non connexe : examiner sa fragmentation et justifier N_VOISINS.")
        diagnostics.append({"K": k, "Voisins": N_VOISINS,
                            "Composantes": n_composantes, "Groupes_obtenus": n_groupes})

        # TROU S5 : réutiliser evaluer_sentiments avec y et clusters.
        # Elle associe chaque cluster au sentiment majoritaire et calcule
        # précision, rappel et F1. Les numéros de clusters sont arbitraires !
        contingence, correspondance, rapport = evaluer_sentiments(y, clusters)

        print("Effectifs cluster × sentiment :\n", contingence)
        print("Sentiment majoritaire par cluster :\n", correspondance)
        print("Précision, rappel et F1 :\n", rapport.round(4))
        observations[f"cluster_k{k}"] = clusters
        contingence.to_csv(DOSSIER / f"contingence_spectral_cinq_attributs_k{k}.csv")
        rapport.to_csv(DOSSIER / f"evaluation_spectral_cinq_attributs_k{k}.csv")
        ajouter_comparaison(comparaisons, rapport, "Spectral", k)

        reference = DOSSIER / f"evaluation_cinq_attributs_k{k}.csv"
        if reference.exists():
            rapport_kmeans = pd.read_csv(reference, index_col=0)
            ajouter_comparaison(comparaisons, rapport_kmeans, "K-means", k)
        else:
            print(f"Comparaison incomplète : {reference.name} absent. Relancer kmeans.py.")

    observations.to_csv(DOSSIER / "affectations_spectral_cinq_attributs.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(DOSSIER / "diagnostics_spectral.csv", index=False)
    comparaison = pd.DataFrame(comparaisons)
    comparaison.to_csv(DOSSIER / "comparaison_spectral_kmeans.csv", index=False)
    print("\nComparaison avec K-means :\n", comparaison.round(4).to_string(index=False))


def ajouter_comparaison(lignes, rapport, algorithme, k):
    """Fourni : rassembler les métriques par sentiment et les moyennes."""
    for classe in ["Négatif", "Neutre", "Positif", "macro avg", "weighted avg"]:
        lignes.append({"Algorithme": algorithme, "K": k, "Classe": classe,
                       "Précision": rapport.loc[classe, "precision"],
                       "Rappel": rapport.loc[classe, "recall"],
                       "F1": rapport.loc[classe, "f1-score"]})


def main():
    X, y = charger_donnees()
    valeurs_k = recuperer_valeurs_k()
    print("K repris de la section 2.2 :", valeurs_k)
    # TROU S6 : lancer explorer_spectral avec X, y et valeurs_k.
    explorer_spectral(X, y, valeurs_k)


# POUR LE RAPPORT
# - Expliquer le graphe, N_VOISINS et la représentation spectrale.
# - Indiquer les K testés et conserver les mêmes données que la référence.
# - Comparer précision, rappel et F1 par sentiment, ainsi que le F1 macro.
# - Quels sentiments sont mieux retrouvés ? Avec quel compromis précision/rappel ?
# - Discuter la connectivité du graphe et les limites du choix des voisins.
# - Une approche avancée ne garantit pas une amélioration : conclure selon les scores.
# - Comme pour K-means, association majoritaire et évaluation utilisent les mêmes
#   observations : ces scores décrivent l'échantillon, pas la généralisation.


if __name__ == "__main__":
    main()
