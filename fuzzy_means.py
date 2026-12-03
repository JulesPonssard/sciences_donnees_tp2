"""TP 2 - Fuzzy C-means : exercice avec les trous 15 a 20.

Installation : python -m pip install scikit-fuzzy
Lancement : python tp2/fuzzy_means.py
Commencer par le trou 20, puis les trous 15 a 19.
Importer kmeans ne lance pas ses experiences.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import davies_bouldin_score, silhouette_score

from kmeans import (
    DOSSIER, GRAINE, VALEURS_K, a_completer,
    charger_donnees, mener_experience,
)


def explorer_fcm(X):
    """Étape 6 : comparer FCM à K-means avec les mêmes données et les mêmes K.

    FCM associe chaque point à TOUS les groupes avec des degrés d'appartenance
    dont la somme vaut 1. Ce ne sont pas des probabilités de sentiment.
    Exemple pour un point : [0.15, 0.70, 0.15] -> groupe retenu : 1.
    Le paramètre m > 1 contrôle le flou ; ici on fixe m=2 pour l'expérience.
    FCM minimise la somme des u_ji**m * distance(x_i, centre_j)**2.

    Pour réutiliser Silhouette, Davies-Bouldin et evaluer_sentiments, on retient
    le groupe d'appartenance maximale. Ces scores évaluent donc la partition
    rendue stricte, pas directement toute l'information floue.
    Documentation : https://scikit-fuzzy.github.io/scikit-fuzzy/api/index.html#skfuzzy.cmeans
    """
    # Import local : la dépendance supplémentaire ne sert qu'au script FCM.
    try:
        from skfuzzy.cluster import cmeans
    except ImportError as erreur:
        raise ImportError(
            "Pour FCM, installe la dépendance : python -m pip install scikit-fuzzy"
        ) from erreur

    # TROU 15 : convertir X en tableau NumPy de flottants puis le transposer.
    # cmeans attend (nombre d'attributs, nombre d'observations), contrairement
    # à KMeans. Indices : to_numpy(dtype=float), puis .T.
    donnees_fcm = np.array(X, dtype=float).T
    lignes = []
    affectations = {}
    for k in VALEURS_K:
        print(f"Calcul FCM pour K = {k}...")
        meilleur = None
        # Comme pour K-means : dix initialisations, sans consulter y.
        for essai in range(10):
            # TROU 16 : appeler cmeans sur donnees_fcm.
            # Paramètres : c=k, m=2, error=0.005, maxiter=1000,
            # init=None et seed=GRAINE + essai.
            # Les sept sorties sont, dans l'ordre : centres, appartenances,
            # appartenances initiales, distances, historique de l'objectif,
            # nombre d'itérations et coefficient de partition floue (FPC).
            centres, u, u_initial, distances, objectifs, iterations, fpc = cmeans(
                donnees_fcm, c=k, m=2, error=0.005, maxiter=1000, init=None, seed=GRAINE + essai
            )
            if meilleur is None or objectifs[-1] < meilleur[0]:
                meilleur = (objectifs[-1], u.copy(), fpc, iterations)

        objectif, u, fpc, iterations = meilleur
        if iterations >= 999:
            print("Attention : limite d'itérations approchée ; vérifier la convergence.")
        if u.shape != (k, len(X)) or not np.allclose(u.sum(axis=0), 1):
            raise ValueError("Les appartenances doivent avoir la forme (K, n) et sommer à 1 par point.")

        # TROU 17 : pour chaque observation, prendre l'INDICE du groupe dont
        # l'appartenance est maximale. u a K lignes et n colonnes.
        # Indice : argmax sur l'axe des groupes ; résultat de longueur n.
        clusters = np.argmax(u, axis=0)
        groupes_obtenus = len(np.unique(clusters))
        # Une partition floue peut donner moins de K groupes après argmax.
        # On garde les appartenances, mais on exclut les scores non définis.
        if 2 <= groupes_obtenus < len(X):
            # TROUS 18 et 19 : mêmes indices que pour K-means, sur X et clusters.
            sil = silhouette_score(X, clusters)
            db = davies_bouldin_score(X, clusters)
        else:
            print(f"K={k} : partition stricte dégénérée, indices non définis.")
            sil, db = np.nan, np.nan
        lignes.append({"K": k, "Silhouette": sil, "Davies-Bouldin": db,
                       "FPC": fpc, "Groupes_obtenus": groupes_obtenus})
        affectations[k] = clusters
        # Une ligne par observation, une colonne par groupe : garder le flou.
        pd.DataFrame(u.T, columns=[f"groupe_{j}" for j in range(k)]).to_csv(
            DOSSIER / f"appartenances_fcm_cinq_attributs_k{k}.csv", index=False
        )

    tableau = pd.DataFrame(lignes)
    if tableau["Silhouette"].isna().all():
        raise ValueError("Aucune partition FCM valide pour choisir K avec les indices internes.")
    # FPC = somme(u**2) / n : proche de 1, appartenances plus tranchées.
    # Il dépend de K (minimum 1/K) et ne mesure pas l'accord avec les sentiments.
    return tableau, affectations


def ameliorer_fcm(X, y):
    """Réutiliser toute l'analyse avec FCM et les cinq attributs d'origine."""
    # TROU 20 : appeler mener_experience avec X, y, le nom
    # "fcm_cinq_attributs" et explorateur=explorer_fcm.
    # Passer la fonction exploratrice elle-même, sans l'appeler ici.
    # Les indices, affectations, contingences, rapports et graphiques seront
    # exportés comme pour K-means, sous des noms distincts.
    mener_experience(X, y, "fcm_cinq_attributs", explorateur=explorer_fcm)


def main():
    X, y = charger_donnees()
    ameliorer_fcm(X, y)


# - FCM : comparer d'abord à K-means pour un même K (notamment K=3),
#   avec les mêmes cinq attributs bruts et les mêmes observations.
# - Comparer ensuite les K retenus par les indices, les F1 macro et les rappels.
# - Les appartenances FCM sont-elles tranchées ou partagées entre groupes ?
#   Rappeler que l'évaluation utilise argmax et perd une partie du flou.


if __name__ == "__main__":
    main()
