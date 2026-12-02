# Kit de départ : session 2

Le tronc commun des trois équipes. Il fonctionne déjà : vous partez de là et vous construisez votre mission dessus.

```
API ──► ingestion/ingerer.py ──► DuckDB (raw.*) ──► dbt (staging.*, marts.*) ──► votre modèle (MLflow) ──► votre service (Docker)
```

| Brique | Outil | Dans le kit |
|---|---|---|
| Données | DuckDB + dbt | ingestion de toute l'API ; tickets, clients, agents et jeu de test nettoyés et testés |
| Modèle | scikit-learn + MLflow | `druides.py` : lire DuckDB, configurer MLflow, promouvoir un modèle |
| Service | FastAPI dans Docker | `lancer_service.sh` |
| LLM | OpenRouter (ou Ollama) | client compatible OpenAI, configuré dans `.env` |

## 1. Installer (une fois par VPS)

```bash
cd ~/druides
curl -LsSf https://astral.sh/uv/install.sh | sh          # si uv n'est pas installé
uv venv --python 3.12 .venv                              # le kit exige Python 3.12
. .venv/bin/activate
uv pip install -r requirements.txt
echo $PWD > .venv/lib/python3.12/site-packages/druides.pth   # « import druides » marche depuis n'importe quel script
cp .env.exemple .env        # puis compléter : jeton de l'équipe, clé OpenRouter
```

Les versions sont figées dans `requirements.txt` : ne les changez pas sans raison, un modèle enregistré avec une version de scikit-learn se recharge mal avec une autre. `dbt --version` annonce une mise à jour : ignorez-la.

**À chaque nouveau terminal** : `. .venv/bin/activate && set -a && . ./.env && set +a`

## 2. Récupérer les données

```bash
python ingestion/ingerer.py          # 8 minutes environ la première fois, quelques secondes ensuite
```

Chaque ressource arrive dans `raw.<ressource>` : le JSON tel quel, une ligne par réception. L'ingestion est incrémentale (`modifie_depuis`) et respecte la limite de débit.

**Une seule ingestion par équipe** : la limite de 40 requêtes par minute est partagée par tous ceux qui utilisent le même jeton.

## 3. Nettoyer et tester avec dbt

```bash
dbt build --project-dir dbt --profiles-dir dbt     # modèles + tests
dbt docs generate --project-dir dbt --profiles-dir dbt && dbt docs serve --project-dir dbt --profiles-dir dbt --port 8080
```

`dbt docs` montre la lignée : de quelle table brute vient chaque colonne.

Déjà fait dans `dbt/models/staging/` : `stg_tickets`, `stg_clients`, `stg_agents`, `stg_jeu_de_test` et `stg_base_connaissances`. Lisez `stg_tickets.sql` : chaque correction y est commentée.

Pour l'équipe Réponses, `marts/tickets_entrainement` et `marts/tickets_a_traiter` sont préparées. `marts/fiches_publiables` ne garde que les fiches de diffusion `client` au statut `en_vigueur`. Ce filtre de métadonnées ne remplace pas la relecture du contenu : vérifiez qu'il ne contient pas d'information interne ni d'instructions à suivre par le LLM avant de l'utiliser en réponse.

Pour les autres missions : créez la table de staging de votre nouvelle ressource (`paiements` ou `echanges`), ses tests, puis vos tables `marts/`.

Un test en échec (`ERROR`) bloque la suite de la chaîne, un avertissement (`WARN`) la laisse passer. Choisissez pour chaque test.

**DuckDB n'accepte qu'un seul écrivain** : pendant une ingestion ou un `dbt build`, personne d'autre ne peut ouvrir la base. Pour explorer, ouvrez-la en lecture seule : `duckdb -readonly data/druides.duckdb`, ou `lire()` en Python.

## 4. Entraîner et suivre avec MLflow

Le script `modele/entrainer.py` compare une référence naïve, un TF-IDF de mots et un TF-IDF de caractères pour la catégorie et l'urgence. Il enregistre les essais dans MLflow, promeut un champion par cible et crée `sortie/soumission_jeu_de_test.csv`. La même fonction `service/texte.py` construit le texte d'entrée pour l'entraînement et le futur service.

La décision de sélection est le F1 macro pour la catégorie et le rappel de la classe `haute` pour l'urgence ; la précision de cette classe est aussi enregistrée pour rendre visibles les fausses alertes.

Sur le VPS, après activation de l'environnement Python et chargement de `.env`, lancez `python modele/entrainer.py`. Le script réserve 20 % des données étiquetées pour la validation ; le jeu de test n'est lu qu'après la sélection et la promotion des modèles. Les fichiers de modèles et de soumission sont ignorés par Git.

Pour lancer les tests unitaires : `python -m unittest discover -s tests`.

### Résultats de l'exécution R5 (1er décembre 2026)

Les résultats ci-dessous viennent d'un split stratifié fixe : 3 958 tickets pour l'entraînement et 990 pour la validation, par cible. Ils ne mesurent pas la performance sur le jeu de test, dont les 800 lignes ont uniquement reçu des prédictions.

| Cible | Approche | Exactitude | F1 macro | Rappel `haute` | Précision `haute` |
|---|---|---:|---:|---:|---:|
| Catégorie | Référence naïve | 0,211 | 0,039 | n/a | n/a |
| Catégorie | TF-IDF mots | 0,897 | 0,891 | n/a | n/a |
| Catégorie | TF-IDF caractères | 0,893 | 0,888 | n/a | n/a |
| Urgence | Référence naïve | 0,599 | 0,250 | 0,000 | 0,000 |
| Urgence | TF-IDF mots | 0,881 | 0,871 | 0,900 | 0,850 |
| Urgence | TF-IDF caractères | 0,877 | 0,867 | 0,900 | 0,850 |

Le champion catégorie est le TF-IDF mots (F1 macro 0,891). Pour l'urgence, les deux approches ont le même rappel `haute` ; la version caractères a été retenue au départage par numéro de version MLflow. La soumission a été créée, mais doit encore être envoyée au formateur pour obtenir une évaluation indépendante.

Ce qu'il fait, en résumé :

```python
from druides import lire, mlflow_pret
df = lire("select * from marts.ma_table")
mlflow = mlflow_pret("mon-equipe")
with mlflow.start_run(run_name="essai-1"):
    ...
    mlflow.log_metrics({"f1_macro": f1})
    mlflow.sklearn.log_model(modele, artifact_path="modele", registered_model_name="mon-modele")
```

```bash
mlflow ui --backend-store-uri sqlite:///mlflow/mlflow.db --port 5000
```

Depuis votre ordinateur : `ssh -L 5000:localhost:5000 <utilisateur>@<VPS>`, puis `http://localhost:5000`. Jamais `--host 0.0.0.0` : MLflow n'a pas de mot de passe.

Chaque essai devient un run (paramètres, scores, fichiers), et chaque modèle enregistré une nouvelle version. `promouvoir("mon-modele", "f1_macro", "service/modeles/mon-modele.joblib")` donne l'alias `champion` à la meilleure version, et l'exporte pour le service.

## 5. Servir avec Docker

Votre service FastAPI va dans `service/`, avec `app.py`, `requirements.txt` et un `Dockerfile`.

```bash
./lancer_service.sh            # construit l'image, relance le conteneur, vérifie /sante
docker logs -f druides-service
```

Le service ne lit pas DuckDB, qui n'accepte qu'un seul écrivain : il lit les fichiers exportés dans `service/modeles/` et `service/donnees/`, montés dans le conteneur. Après une promotion, relancez `./lancer_service.sh`.

Exposez une route `/stats` : c'est votre supervision (volumes, latence, version du modèle, jetons et coût du LLM).

## 6. Automatiser

Un script `tourner.sh` enchaîne ingestion, `dbt build` et votre traitement. Lancez-le avec cron :

```
*/10 * * * * cd ~/druides && flock -n /tmp/druides.lock ./tourner.sh >> logs/chaine.log 2>&1
```

`flock` empêche deux passages de se chevaucher.

## Rôles

| Rôle | Ce qu'il livre |
|---|---|
| Données | staging de la nouvelle ressource, tests dbt, tables `marts/`, `dbt docs` |
| Modèle | au moins deux approches comparées dans MLflow, la métrique de décision justifiée, un champion |
| Exploitation | le service dans Docker, `/stats`, la chaîne en cron, la détection de dérive |

## 5. Service FastAPI (R6)

Le service (`service/app.py`) classe un ticket et prépare un **brouillon** de réponse. Il ne lit jamais DuckDB : il charge `service/modeles/*.joblib` (écrits par `modele/entrainer.py`) et `service/donnees/fiches_publiables.json`.

```bash
python chaine/exporter_fiches.py     # fiches publiables -> JSON (écarte KB-081/042/043, retire les commentaires HTML)
./lancer_service.sh                  # construit l'image, relance le conteneur, vérifie /sante
curl -s localhost:8000/classer -H 'Content-Type: application/json' -d '{"objet":"…","texte":"…","canal":"email"}'
```

Routes : `GET /sante`, `POST /classer`, `POST /repondre`, `GET /stats`. Toute réponse porte `statut: a_valider` : rien ne part vers un client. Sans fiche pertinente, le LLM n'est pas appelé (`a_traiter_par_un_conseiller`). Après une promotion de modèle, relancer `./lancer_service.sh`.

Tests (LLM simulé, données synthétiques) : `python -m unittest discover -s tests -t .` ; les tests de routes demandent `fastapi` et `httpx`.
