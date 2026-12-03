# Copilote agentique de maintenance industrielle

Un agent IA qui diagnostique les arrêts d'équipements industriels : il croise les données
capteurs, un modèle de maintenance prédictive et la documentation technique, puis prépare
un ordre de travail **qu'un humain valide avant tout enregistrement**.

> **Données** : télémétrie et historique issus du jeu public *Microsoft Azure Predictive
> Maintenance* (Kaggle), avec des dates décalées. La documentation technique est **fictive**,
> générée par un LLM puis relue. Aucune connexion à de vrais automates ni à une vraie GMAO.

## Stack

LangGraph · MCP (FastMCP) · Gemini / Vertex AI · PostgreSQL + pgvector · XGBoost + MLflow ·
FastAPI · Gradio · Docker · GCP Cloud Run · GitHub Actions · Langfuse

## Démarrage local

```bash
# 1. Configuration
cp .env.example .env            # puis changer les mots de passe

# 2. Environnement Python
python -m venv .venv
.venv\Scripts\activate          # Windows (source .venv/bin/activate sous Linux/macOS)
pip install -e ".[dev]"

# 3. Base PostgreSQL + pgvector (exposée sur le port 5434 pour ne pas gêner
#    une installation locale de PostgreSQL sur 5432/5433)
docker compose -f infra/docker-compose.yml --env-file .env up -d

# 4. Données : placer les 5 CSV Kaggle dans data/raw/, puis
python data/load_dataset.py
```

## Modèle de risque de panne

```bash
python -m model_api.train                     # entraîne, enregistre dans MLflow
uvicorn model_api.main:app --port 8001         # API : http://localhost:8001/docs
mlflow ui --backend-store-uri sqlite:///mlflow.db   # historique des entraînements
```

Deux modèles XGBoost (horizons 24 h et 72 h) donnent la probabilité de panne de chaque
composant. Les variables (statistiques glissantes des capteurs, erreurs récentes, heures
depuis le dernier remplacement, modèle et âge de la machine) sont calculées par un seul
module, partagé entre l'entraînement et l'API. Des tests vérifient qu'aucune variable
n'utilise de données futures.

Évaluation sur les 3 derniers mois (découpage temporel, jamais vus à l'entraînement) :

| Horizon | PR-AUC | PR-AUC au hasard | ROC-AUC | Précision @0,5 | Rappel @0,5 |
|---|---|---|---|---|---|
| 24 h | 0,998 | 0,005 | 1,000 | 0,98 | 1,00 |
| 72 h | 0,731 | 0,014 | 0,990 | 0,23 | 0,94 |

**Limite à connaître** : le jeu Azure est simulé, et chaque panne y est précédée de codes
d'erreur caractéristiques dans les 24 h. Le score à 24 h reflète surtout cette propriété
du jeu de données ; il serait bien plus bas sur des données réelles. Le modèle à 72 h,
qui doit anticiper avant l'apparition des erreurs, donne une image plus réaliste.

L'API ne sert que la version portant l'alias `champion` dans le registre MLflow ; un
nouvel entraînement ne devient champion que s'il améliore la PR-AUC. Chaque réponse
indique la version du modèle qui l'a produite.

## Avancement

- [x] Squelette du dépôt, schéma PostgreSQL, rôles à droits minimaux
- [x] Chargement du jeu de données (dates décalées)
- [x] Modèle XGBoost dans MLflow, servi par FastAPI
- [ ] Serveur MCP `plant-data` (5 outils) + tests
- [ ] Graphe LangGraph minimal + interface Gradio
