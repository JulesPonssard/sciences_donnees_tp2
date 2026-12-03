"""TP 2 — Exploration avec K-means : squelette à compléter.

MODE D'EMPLOI
Remplace chaque appel a_completer(...) par ton code, dans l'ordre des numéros.
Un trou peut demander plusieurs lignes. Les indices donnent des pistes, sans
fournir les expressions complètes. Le programme s'arrête au premier trou restant.
Dépendances : numpy, pandas, matplotlib, scikit-learn.
Lancement habituel : python tp2/kmeans.py

AVANT DE CODER : POURQUOI FAIRE TOUT CELA ?
1. Chaque internaute est un point décrit par cinq intensités. K-means cherche
   K centres : il affecte les points au centre le plus proche, puis recalcule
   chaque centre comme la moyenne des points affectés. Il répète ces étapes.
   L'objectif est de réduire la somme des distances euclidiennes AU CARRÉ entre
   les points et leur centre. Plusieurs initialisations limitent les mauvais
   minima locaux ; elles ne garantissent pas l'optimum global.
2. Le sentiment est caché pendant cette recherche : c'est du non-supervisé.
   Trois sentiments connus ne signifient pas forcément trois groupes naturels.
3. On compare K = 3 à 10 avec deux critères INTERNES, sans utiliser le sentiment :
   - Silhouette : s = (b - a) / max(a, b), où a est la distance moyenne aux autres
     points du même cluster et b la plus petite distance moyenne à un autre
     cluster. Proche de 1 : bonne séparation ; proche de 0 : chevauchement ;
     négatif : affectation potentiellement mauvaise. On MAXIMISE la moyenne.
   - Davies–Bouldin : compare la dispersion des groupes à la distance entre leurs
     centres, en retenant pour chaque groupe son voisin le plus similaire.
     On MINIMISE ce score (minimum théorique : 0).
   Les critères peuvent choisir des K différents. « Optimal » signifie ici
   meilleur parmi les valeurs testées, pour un critère et une représentation.
4. Ensuite seulement, on révèle les sentiments pour une évaluation EXTERNE.
   Les identifiants de clusters sont arbitraires : cluster 0 ne veut PAS dire
   sentiment neutre. On construit une table cluster × sentiment, puis on associe
   chaque cluster au sentiment majoritaire. Plusieurs clusters peuvent avoir
   le même sentiment, ce qui fonctionne aussi quand K > 3.
   Convention en cas d'égalité : choisir le premier sentiment dans [-1, 0, 1].
5. Pour chaque sentiment considéré comme la classe positive :
   précision = VP / (VP + FP) : les prédictions de ce sentiment sont-elles fiables ?
   rappel = VP / (VP + FN) : retrouve-t-on les internautes de ce sentiment ?
   F1 = 2PR / (P + R) : compromis entre précision et rappel.
   La moyenne macro donne le même poids aux trois sentiments ; la moyenne
   pondérée donne davantage de poids aux sentiments les plus fréquents.
   Ici l'association majoritaire et l'évaluation utilisent les mêmes données :
   c'est une description de l'échantillon, pas une mesure de généralisation.
6. Amélioration choisie : recommencer avec 4 ou 3 attributs. Une variable bruitée
   ou redondante peut déformer les distances. En retirer peut aider, mais peut
   aussi supprimer de l'information utile : il faut comparer les résultats.

CHOIX DE REPRÉSENTATION
On conserve les intensités brutes comme référence. Vérifie leurs échelles avec
describe() : K-means dépend des unités et de la dispersion des variables.
Une standardisation serait une autre expérience ; elle n'est pas automatique.
Pour comparer les sous-ensembles, conserve la même règle de prétraitement.

DOCUMENTATION
https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html
https://scikit-learn.org/stable/modules/generated/sklearn.metrics.silhouette_score.html
https://scikit-learn.org/stable/modules/generated/sklearn.metrics.davies_bouldin_score.html
https://scikit-learn.org/stable/modules/generated/sklearn.metrics.classification_report.html
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import (
    classification_report,
    davies_bouldin_score,
    silhouette_score,
)


ATTRIBUTS = [
    "valence_intensity", "fear_intensity", "anger_intensity",
    "happiness_intensity", "sadness_intensity",
]
SENTIMENTS = [-1, 0, 1]
VALEURS_K = range(3, 11)
GRAINE = 42
DOSSIER = Path(__file__).resolve().parent


def a_completer(numero):
    """Signale clairement la prochaine étape à remplir."""
    raise NotImplementedError(f"À toi de compléter le trou {numero} !")


def charger_donnees():
    """Étape 1 : séparer les mesures des réponses connues."""
    donnees = pd.read_csv(DOSSIER / 'dataTp2.csv')
    X = donnees[ATTRIBUTS]

    y = donnees["sentiment"] 

    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError("Les attributs contiennent des valeurs manquantes ou infinies.")
    if not y.isin(SENTIMENTS).all():
        raise ValueError("Les sentiments doivent être -1, 0 ou 1.")
    print("Résumé des attributs :\n", X.describe())
    return X, y


def explorer_k(X):
    """Étape 2 : tableau des indices et conservation des affectations."""
    lignes = []
    affectations = {}
    for k in VALEURS_K:
        print(f"Calcul pour K = {k}...")
        # TROU 4 : construire un KMeans avec k groupes.
        # Indices : n_clusters, random_state=GRAINE et n_init=10.
        # n_init relance l'optimisation avec plusieurs initialisations.
        modele = KMeans(n_clusters=k, random_state=GRAINE, n_init=10)

        # TROU 5 : apprendre sur X et obtenir un numéro de cluster par ligne.
        # Indice : fit_predict combine ces deux opérations.
        clusters = modele.fit_predict(X) 

        if not 2 <= len(np.unique(clusters)) < len(X):
            raise ValueError(f"Partition non valide pour la Silhouette avec K={k}.")

        # TROUS 6 et 7 : calculer les deux indices sur X et clusters, jamais y.
        # Indices : fonctions importées en tête du fichier.
        # La Silhouette complète peut être coûteuse sur un grand jeu de données.
        sil = silhouette_score(X, clusters)
        db = davies_bouldin_score(X, clusters)
        lignes.append({"K": k, "Silhouette": sil, "Davies-Bouldin": db})
        affectations[k] = clusters

    return pd.DataFrame(lignes), affectations


def choisir_k(tableau):
    """Étape 3 : choisir les deux optimums parmi les K testés."""
    # TROU 8 : récupérer le K associé à la plus grande Silhouette.
    # Indices : idxmax() donne l'INDEX de ligne, pas la valeur de K !
    # Utilise ensuite .loc[index_de_ligne, 'K'] pour retrouver K.
    k_silhouette = tableau.loc[tableau["Silhouette"].idxmax(), "K"]

    # TROU 9 : même raisonnement pour Davies–Bouldin, dans l'autre sens.
    # Indice : idxmin(). En cas d'égalité, on retient le premier K du tableau.
    k_db = tableau.loc[tableau["Davies-Bouldin"].idxmin(), "K"]
    return int(k_silhouette), int(k_db)


def tracer_indices(tableau, nom):
    """Affichage fourni : titres, axes et sens d'optimisation explicites."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    for ax, indice, objectif in zip(
        axes, ["Silhouette", "Davies-Bouldin"], ["maximiser", "minimiser"]
    ):
        ax.plot(tableau["K"], tableau[indice], marker="o")
        ax.set_title(f"{indice} — à {objectif}")
        ax.set_xlabel("Nombre de clusters K")
        ax.set_ylabel(f"Indice {indice} (sans unité)")
        ax.set_xticks(list(VALEURS_K))
        ax.grid(alpha=0.3)
    fig.suptitle(f"Qualité interne du clustering — {nom}", fontsize=14)
    fig.savefig(DOSSIER / f"indices_{nom}.png", dpi=160)
    plt.show()


def evaluer_sentiments(y, clusters):
    """Étape 4 : interpréter les clusters, puis mesurer leur correspondance."""
    # TROU 10 : compter les internautes pour chaque paire (cluster, sentiment).
    # Indice : pd.crosstab ; clusters en lignes et y en colonnes.
    contingence = pd.crosstab(clusters, y)
    contingence = contingence.reindex(columns=SENTIMENTS, fill_value=0)

    # TROU 11 : pour chaque ligne, trouver la COLONNE de l'effectif maximal.
    # Indice : idxmax(axis=1). Résultat attendu : Series cluster -> sentiment.
    correspondance = contingence.idxmax(axis=1)

    # TROU 12 : transformer chaque numéro de cluster en sentiment prédit.
    # Indices : pd.Series(clusters), puis .map(correspondance).
    predictions = pd.Series(clusters).map(correspondance)

    # TROU 13 : produire précision, rappel et F1 par sentiment et les moyennes.
    # Indice : classification_report(y, predictions, ...), avec
    # labels=SENTIMENTS, target_names=['Négatif', 'Neutre', 'Positif'],
    # output_dict=True et zero_division=0. Convertir le résultat en DataFrame
    # et le transposer (.T) pour avoir une ligne par sentiment.
    # zero_division=0 fixe à zéro les mesures non définies, par convention.
    rapport = pd.DataFrame(classification_report(
        y, predictions,
        labels=SENTIMENTS,
        target_names=['Négatif', 'Neutre', 'Positif'],
        output_dict=True,
        zero_division=0,
    )).T
    return contingence, correspondance, rapport


def mener_experience(X, y, nom, explorateur=explorer_k):
    """Enchaînement fourni ; exporte les tableaux une fois les trous remplis."""
    tableau, affectations = explorateur(X)
    # Garder les mesures et le cluster de chaque ligne pour les visualisations.
    observations = X.copy()
    observations["sentiment"] = y.to_numpy()
    for k, clusters in affectations.items():
        observations[f"cluster_k{k}"] = clusters
    observations.to_csv(DOSSIER / f"affectations_{nom}.csv", index=False)
    print(f"\nIndices internes — {nom}\n", tableau.round(4).to_string(index=False))
    tableau.to_csv(DOSSIER / f"indices_{nom}.csv", index=False)
    k_silhouette, k_db = choisir_k(tableau)
    print(f"K optimal Silhouette : {k_silhouette} ; Davies–Bouldin : {k_db}")
    tracer_indices(tableau, nom)

    # set évite de répéter l'évaluation si les critères choisissent le même K.
    for k in sorted({3, k_silhouette, k_db}):
        contingence, correspondance, rapport = evaluer_sentiments(y, affectations[k])
        print(f"\nÉvaluation externe — {nom}, K={k}")
        print("Effectifs cluster × sentiment :\n", contingence)
        print("Sentiment majoritaire par cluster :\n", correspondance)
        print("Précision, rappel et F1 :\n", rapport.round(4))
        contingence.to_csv(DOSSIER / f"contingence_{nom}_k{k}.csv")
        rapport.to_csv(DOSSIER / f"evaluation_{nom}_k{k}.csv")


def ameliorer(X, y):
    """Étape 5 : refaire toute l'analyse avec moins d'attributs."""
    # TROU 14 : choisir une liste de 3 ou 4 noms parmi ATTRIBUTS.
    # Avant le calcul, formule une hypothèse : quelle variable pourrait être
    # redondante ou peu informative ? Les histogrammes peuvent t'orienter.
    # Ne retire pas de lignes : y doit rester aligné avec X.
    attributs_retenus = ["valence_intensity", "fear_intensity", "anger_intensity"]  # Exemple : à adapter selon ton analyse
    if len(set(attributs_retenus)) not in (3, 4):
        raise ValueError("Choisis 3 ou 4 attributs distincts.")
    if not set(attributs_retenus).issubset(ATTRIBUTS):
        raise ValueError("Les noms doivent appartenir à ATTRIBUTS.")
    print("Attributs retenus :", attributs_retenus)
    mener_experience(X[attributs_retenus], y, "attributs_reduits")


def main():
    X, y = charger_donnees()
    mener_experience(X, y, "cinq_attributs")
    ameliorer(X, y)


# POUR RÉDIGER TA CONCLUSION (à remplir après avoir obtenu les résultats)
# - Quels K les deux indices ont-ils choisis ? Sont-ils d'accord ?
# - K=3 correspond-il bien aux sentiments ? Appuie-toi sur la contingence.
# - Quel sentiment a le plus faible rappel ? Quelle est sa fréquence ?
# - Les groupes bien séparés correspondent-ils à de bons F1 macro ?
# - Le sous-ensemble améliore-t-il les mesures externes, internes, ou les deux ?
#   Les indices internes portent sur des espaces différents : leur comparaison
#   entre sous-ensembles ne suffit pas à prouver une amélioration des sentiments.
# - Rappelle que l'association aux sentiments a été construite et évaluée sur
#   le même échantillon. Ne présente pas ces scores comme ceux d'un test inédit.
# - Ne suppose pas que l'amélioration fonctionne : une conclusion négative,
#   si elle est justifiée par les résultats, reste une conclusion valable.



if __name__ == "__main__":
    main()
