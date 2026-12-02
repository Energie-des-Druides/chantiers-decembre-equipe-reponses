"""Service de l'équipe Réponses : classer un ticket, préparer un brouillon de réponse.

    GET  /sante      le service tourne-t-il, modèles et fiches chargés ?
    POST /classer    {"objet", "texte", "canal"} -> catégorie, urgence, confiance
    POST /repondre   idem -> + brouillon rédigé par le LLM à partir des fiches publiables
    GET  /stats      supervision : volumes, latence, confiance, jetons, coût

Le service ne lit jamais DuckDB : il charge des fichiers exportés (modèles .joblib, fiches .json).
Rien n'est envoyé à un client : toute réponse porte le statut « a_valider ».
"""

import json
import os
import statistics
import time
from collections import Counter, deque
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

try:  # lancé comme `service.app` (tests) ou comme `app` (dans l'image Docker)
    from service.fiches import Index, construire_messages
    from service.texte import texte_ticket
except ImportError:
    from fiches import Index, construire_messages
    from texte import texte_ticket

DOSSIER_MODELES = Path(os.environ.get("DOSSIER_MODELES", "modeles"))
FICHIER_FICHES = Path(os.environ.get("FICHIER_FICHES", "donnees/fiches_publiables.json"))
JOURNAL = Path(os.environ.get("JOURNAL_APPELS", "logs/appels.jsonl"))
FENETRE_CONFIANCE = 1000

REPONSE_SANS_FICHE = (
    "Aucune fiche de la base de connaissances ne correspond à cette demande : "
    "un conseiller doit la traiter."
)


class Ticket(BaseModel):
    objet: str | None = None
    texte: str | None = None
    canal: str | None = None


class Etat:
    """Ce que le service garde en mémoire : modèles, index des fiches, compteurs."""

    def __init__(self):
        self.modeles = {}
        self.index = Index([])
        self.debut = time.time()
        self.classements = 0
        self.reponses = 0
        self.sans_fiche = 0
        self.erreurs_llm = 0
        self.jetons = 0
        self.latences_ms = deque(maxlen=FENETRE_CONFIANCE)
        self.confiances = {"categorie": deque(maxlen=FENETRE_CONFIANCE),
                           "urgence": deque(maxlen=FENETRE_CONFIANCE)}
        self.par_categorie = Counter()
        self.par_urgence = Counter()


etat = Etat()


def charger():
    """(Re)charge les fichiers exportés. Appelé au démarrage ; redémarrer le conteneur après une promotion."""
    for cible in ("categorie", "urgence"):
        chemin = DOSSIER_MODELES / f"{cible}.joblib"
        if chemin.exists():
            etat.modeles[cible] = joblib.load(chemin)
    if FICHIER_FICHES.exists():
        fiches = json.loads(FICHIER_FICHES.read_text(encoding="utf-8"))
        etat.index = Index(fiches)


@asynccontextmanager
async def cycle_de_vie(_app):
    charger()
    yield


app = FastAPI(title="Réponses", lifespan=cycle_de_vie)


def appeler_llm(messages):
    """Appelle le LLM configuré dans .env. Renvoie (texte, nombre de jetons). Remplacé dans les tests."""
    from openai import OpenAI

    client = OpenAI(base_url=os.environ["LLM_BASE_URL"], api_key=os.environ["LLM_API_KEY"])
    retour = client.chat.completions.create(
        model=os.environ["LLM_MODEL"], messages=messages, temperature=0.2, max_tokens=400
    )
    jetons = retour.usage.total_tokens if retour.usage else 0
    return retour.choices[0].message.content or "", jetons


def classer_ticket(entree):
    if len(etat.modeles) < 2:
        raise HTTPException(503, "modèles non chargés")
    resultat = {}
    for cible, modele in etat.modeles.items():
        probabilites = modele.predict_proba([entree])[0]
        meilleure = int(probabilites.argmax())
        resultat[cible] = str(modele.classes_[meilleure])
        resultat[f"confiance_{cible}"] = round(float(probabilites[meilleure]), 4)
        etat.confiances[cible].append(float(probabilites[meilleure]))
    etat.par_categorie[resultat["categorie"]] += 1
    etat.par_urgence[resultat["urgence"]] += 1
    etat.classements += 1
    return resultat


def journaliser(evenement):
    """Une ligne par appel, SANS le texte du ticket : sert à surveiller la dérive."""
    try:
        JOURNAL.parent.mkdir(parents=True, exist_ok=True)
        with JOURNAL.open("a", encoding="utf-8") as f:
            f.write(json.dumps(evenement, ensure_ascii=False) + "\n")
    except OSError:
        pass


@app.get("/sante")
def sante():
    pret = len(etat.modeles) == 2
    corps = {"statut": "ok" if pret else "modeles_absents",
             "modeles": sorted(etat.modeles), "fiches": len(etat.index.fiches)}
    if not pret:
        raise HTTPException(503, corps)
    return corps


@app.post("/classer")
def classer(ticket: Ticket):
    debut = time.perf_counter()
    entree = texte_ticket(ticket.canal, ticket.objet, ticket.texte)
    resultat = classer_ticket(entree)
    etat.latences_ms.append((time.perf_counter() - debut) * 1000)
    journaliser({"t": time.time(), "route": "classer", **resultat})
    return resultat


@app.post("/repondre")
def repondre(ticket: Ticket):
    debut = time.perf_counter()
    entree = texte_ticket(ticket.canal, ticket.objet, ticket.texte)
    resultat = classer_ticket(entree)
    fiches = etat.index.chercher(entree)
    jetons, messages = 0, []
    if not fiches:
        etat.sans_fiche += 1
        brouillon, statut = REPONSE_SANS_FICHE, "a_traiter_par_un_conseiller"
    else:
        try:
            messages = construire_messages(entree, fiches)
            brouillon, jetons = appeler_llm(messages)
            statut = "a_valider"
            etat.reponses += 1
            etat.jetons += jetons
        except Exception as erreur:  # noqa: BLE001  (le LLM est externe : tout peut arriver)
            etat.erreurs_llm += 1
            raise HTTPException(502, f"LLM indisponible : {type(erreur).__name__}") from erreur
    duree_ms = (time.perf_counter() - debut) * 1000
    etat.latences_ms.append(duree_ms)
    # charte data, règle 10 : date, modèle, volume envoyé et reçu, durée, coût (jamais le texte du client)
    journaliser({"t": time.time(), "route": "repondre", "appel_llm": bool(messages),
                 "modele": os.environ.get("LLM_MODEL") if messages else None,
                 "caracteres_envoyes": sum(len(m["content"]) for m in messages),
                 "caracteres_recus": len(brouillon) if messages else 0,
                 "duree_ms": round(duree_ms), "jetons": jetons,
                 "cout_usd": round(jetons * float(os.environ.get("PRIX_PAR_MILLION_JETONS", "0")) / 1_000_000, 8),
                 "fiches": [f["fiche_id"] for f in fiches], **resultat})
    return {**resultat, "reponse": brouillon, "statut": statut,
            "fiches_utilisees": [f["fiche_id"] for f in fiches], "jetons": jetons}


def mediane(valeurs):
    return round(statistics.median(valeurs), 4) if valeurs else None


@app.get("/stats")
def stats():
    prix = float(os.environ.get("PRIX_PAR_MILLION_JETONS", "0"))
    latences = sorted(etat.latences_ms)
    p95 = latences[int(0.95 * (len(latences) - 1))] if latences else None
    return {
        "depuis_s": round(time.time() - etat.debut),
        "classements": etat.classements,
        "reponses": etat.reponses,
        "sans_fiche": etat.sans_fiche,
        "erreurs_llm": etat.erreurs_llm,
        "latence_ms_mediane": round(statistics.median(latences), 1) if latences else None,
        "latence_ms_p95": round(p95, 1) if p95 is not None else None,
        "confiance_mediane": {c: mediane(v) for c, v in etat.confiances.items()},
        "par_categorie": dict(etat.par_categorie),
        "par_urgence": dict(etat.par_urgence),
        "jetons": etat.jetons,
        "cout_usd": round(etat.jetons * prix / 1_000_000, 6),
        "cout_par_reponse_usd": round(etat.jetons * prix / 1_000_000 / etat.reponses, 6)
        if etat.reponses else None,
    }
