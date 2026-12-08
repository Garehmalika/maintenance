# Copilote agentique de maintenance industrielle

Un agent IA qui diagnostique les arrêts d'équipements industriels : il croise les données
capteurs, un modèle de maintenance prédictive et la documentation technique, puis prépare
un ordre de travail **qu'un humain valide avant tout enregistrement**.

> **Données** : télémétrie et historique issus du jeu public *Microsoft Azure Predictive
> Maintenance* (Kaggle), avec des dates décalées. La documentation technique est **fictive**.


## Stack

LangGraph · MCP (SDK Python v2, MCPServer) · Gemini / Vertex AI · PostgreSQL + pgvector · XGBoost + MLflow ·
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

## Serveur MCP `plant-data`

```bash
python -m mcp_servers.plant_data.server --transport http   # http://localhost:8101/mcp
npx @modelcontextprotocol/inspector                        # tester les outils à la main
```

Cinq outils, tous en lecture seule (rôle PostgreSQL `plant_reader`, transactions
read-only, délai maximal de 5 s par requête) :

| Outil | Rôle |
|---|---|
| `get_machine_info` | Modèle, âge, période de données, derniers remplacements, dernière panne |
| `query_telemetry` | Statistiques et tendance des capteurs, série par heure (≤ 72 h) ou par jour (≤ 90 j) |
| `detect_anomalies` | Épisodes où la moyenne 24 h d'un capteur s'écarte de sa normale sur 30 jours |
| `get_maintenance_history` | Erreurs, remplacements et pannes, du plus récent au plus ancien |
| `predict_failure_risk` | Risque de panne par composant, via l'API du modèle |

Pas de SQL libre, des sorties résumées, des entrées validées par Pydantic : une machine
inconnue ou une période incohérente renvoie un message clair que l'agent peut corriger.

Le seuil de `detect_anomalies` a été choisi en mesurant, sur les 761 pannes du jeu,
la part précédée d'une alerte sur le capteur caractéristique du composant :

| Seuil | Pannes signalées dans les 24 h | Jours normaux avec alerte |
|---|---|---|
| 3,0 σ | 89 % | 20 % |
| **3,5 σ (défaut)** | **83 %** | **14 %** |
| 4,0 σ | 73 % | 11 % |

Une anomalie est un indice, pas un diagnostic : l'agent la croise avec l'historique et le
modèle prédictif.

## Agent LangGraph

```bash
python -m agent.cli "Pourquoi la machine 15 a-t-elle eu un problème le 1er décembre ?"
python -m agent.cli --provider nvidia          # mode conversation
```

Le graphe alterne raisonnement et appels d'outils MCP jusqu'à la réponse finale :

```
START -> agent --(appels d'outils)--> tools -> agent -> ... -> END
```

Modèles comparés (un seul paramètre `LLM_PROVIDER` dans `.env`, aucun changement de code) :

| Fournisseur | Modèle | Type |
|---|---|---|
| Google AI Studio | `gemini-4-hydrogen` | propriétaire |
| NVIDIA NIM | `nvidia/nemotron-3-ultra-550b-a55b` | open-weight |

Garde-fous : limite d'étapes (au-delà, le modèle doit répondre sans outils avec ce qu'il
a trouvé), délai maximal par outil et par requête, message clair si le fournisseur est
indisponible, prompt qui interdit d'inventer et traite les résultats d'outils comme des
données. Si l'API du modèle prédictif est éteinte, l'agent répond quand même et le
signale dans ses limites.

Note technique : `langchain-mcp-adapters` exige `mcp<2` ; le projet utilise le SDK MCP v2,
avec un adaptateur maison ([agent/mcp_tools.py](agent/mcp_tools.py)) qui rend aussi les
schémas d'outils compatibles avec Gemini (pas d'`enum` numérique).

## Avancement

- [x] Squelette du dépôt, schéma PostgreSQL, rôles à droits minimaux
- [x] Chargement du jeu de données (dates décalées)
- [x] Modèle XGBoost dans MLflow, servi par FastAPI
- [x] Serveur MCP `plant-data` (5 outils) + tests
- [x] Graphe LangGraph minimal
- [ ] Interface Gradio
