"""Compare des modèles de catégorie et d'urgence, puis crée la soumission de test.

    python modele/entrainer.py
"""

from pathlib import Path

import joblib
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

from druides import lire, mlflow_pret, promouvoir
from service.texte import texte_ticket

TABLE_ENTRAINEMENT = "marts.tickets_entrainement"
TABLE_TEST = "staging.stg_jeu_de_test"
EXPERIENCES = {
    "categorie": "reponses-categorie",
    "urgence": "reponses-urgence",
}
NOMS_MODELES = {
    "categorie": "reponses-categorie",
    "urgence": "reponses-urgence",
}
METRIQUES_DECISION = {
    "categorie": "f1_macro",
    "urgence": "rappel_haute",
}
APPROCHES = {
    "reference-naive": lambda: DummyClassifier(strategy="most_frequent"),
    "tfidf-mots": lambda: make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        LogisticRegression(max_iter=2000, class_weight="balanced"),
    ),
    "tfidf-caracteres": lambda: make_pipeline(
        TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            min_df=2,
            sublinear_tf=True,
        ),
        LogisticRegression(max_iter=2000, class_weight="balanced"),
    ),
}


def construire_entrees(df):
    return [
        texte_ticket(canal, objet, texte)
        for canal, objet, texte in zip(
            df["canal"].fillna(""),
            df["objet"].fillna(""),
            df["texte"].fillna(""),
        )
    ]


def mesurer(cible, y_vrai, y_predit):
    scores = {
        "exactitude": accuracy_score(y_vrai, y_predit),
        "f1_macro": f1_score(y_vrai, y_predit, average="macro", zero_division=0),
    }
    if cible == "urgence":
        scores["rappel_haute"] = recall_score(
            y_vrai, y_predit, labels=["haute"], average="macro", zero_division=0
        )
        scores["precision_haute"] = precision_score(
            y_vrai, y_predit, labels=["haute"], average="macro", zero_division=0
        )
    return scores


def entrainer_cible(df, cible):
    donnees = df.loc[df[cible].notna()].copy()
    y = donnees[cible].astype(str)
    if y.nunique() < 2 or y.value_counts().min() < 2:
        raise ValueError(f"Pas assez d'exemples par classe pour entraîner {cible}.")

    x = construire_entrees(donnees)
    x_train, x_validation, y_train, y_validation = train_test_split(
        x,
        y,
        test_size=0.2,
        stratify=y,
        random_state=42,
    )
    print(
        f"{cible}: {len(x_train)} lignes pour apprendre, "
        f"{len(x_validation)} pour valider"
    )

    mlflow = mlflow_pret(EXPERIENCES[cible])
    for nom, fabrique in APPROCHES.items():
        with mlflow.start_run(run_name=f"{cible}-{nom}"):
            modele = fabrique().fit(x_train, y_train)
            y_predit = modele.predict(x_validation)
            scores = mesurer(cible, y_validation, y_predit)
            mlflow.log_params(
                {
                    "approche": nom,
                    "table": TABLE_ENTRAINEMENT,
                    "cible": cible,
                    "entrees": "canal+objet+texte",
                    "n_entrainement": len(x_train),
                    "n_validation": len(x_validation),
                    "random_state": 42,
                }
            )
            mlflow.log_metrics(scores)
            mlflow.log_text(
                classification_report(
                    y_validation,
                    y_predit,
                    digits=3,
                    zero_division=0,
                ),
                "rapport_par_classe.txt",
            )
            if nom != "reference-naive":
                mlflow.sklearn.log_model(
                    modele,
                    artifact_path="modele",
                    registered_model_name=NOMS_MODELES[cible],
                )
            resume = "  ".join(f"{cle}={valeur:.3f}" for cle, valeur in scores.items())
            print(f"{nom:22} {resume}")

    destination = Path("service/modeles") / f"{cible}.joblib"
    champion = promouvoir(
        NOMS_MODELES[cible],
        METRIQUES_DECISION[cible],
        str(destination),
    )
    print(
        f"Champion {cible}: version={champion['version']} "
        f"{METRIQUES_DECISION[cible]}={champion[METRIQUES_DECISION[cible]]:.3f}"
    )
    return destination


def creer_soumission(modeles):
    jeu_test = lire(
        f"select ticket_id, canal, objet, texte from {TABLE_TEST} order by ticket_id"
    )
    if len(jeu_test) != 800:
        raise ValueError(f"Le jeu de test doit contenir 800 tickets, reçu: {len(jeu_test)}.")
    if jeu_test["ticket_id"].isna().any() or jeu_test["ticket_id"].duplicated().any():
        raise ValueError("Le jeu de test contient un identifiant manquant ou dupliqué.")

    x_test = construire_entrees(jeu_test)
    predictions = {
        cible: joblib.load(chemin).predict(x_test)
        for cible, chemin in modeles.items()
    }
    soumission = jeu_test[["ticket_id"]].rename(columns={"ticket_id": "id"})
    soumission["categorie"] = predictions["categorie"]
    soumission["urgence"] = predictions["urgence"]

    destination = Path("sortie/soumission_jeu_de_test.csv")
    destination.parent.mkdir(parents=True, exist_ok=True)
    soumission.to_csv(destination, index=False)
    print(f"Soumission créée: {destination} ({len(soumission)} lignes)")


def main():
    df = lire(f"select * from {TABLE_ENTRAINEMENT}")
    modeles = {
        cible: entrainer_cible(df, cible)
        for cible in ("categorie", "urgence")
    }
    creer_soumission(modeles)


if __name__ == "__main__":
    main()
