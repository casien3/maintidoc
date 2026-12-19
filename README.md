# MaintiDoc — Étape 1 : RAG multimodal agentique

Application de question-réponse sur des PDF contenant du **texte, des tableaux et des
figures**. Indexation multimodale dans **PostgreSQL + pgvector**, génération par un
**LLM open source local (Qwen via Ollama)**, orchestration **agentique LangChain**,
interface **Streamlit**.

```
PDF ──LlamaIndex──► passages ─────────┐
    ──PyMuPDF────► tableaux (MD) ─────┼─► BGE-M3 ──► chunks ─┐
    ──PyMuPDF────► images ─► VLM (description) ─► BGE-M3 ────┤  PGVector
                         └─► CLIP ───────────────► images ───┘
Streamlit ─► agent LangChain ─► outils de recherche ─► Qwen/Ollama ─► réponse + sources
```

## Correspondance avec le cahier des charges

| Exigence | Réalisation | Fichier |
|---|---|---|
| Parser le PDF avec LlamaIndex (texte, images, tableaux) | LlamaIndex (`PyMuPDFReader` + `SentenceSplitter`) pour le texte ; PyMuPDF pour tableaux et figures | `maintidoc/extraction.py` |
| Embeddings open source → PGVector | BGE-M3 (1024 d), tables `documents`, `chunks`, `images`, index HNSW | `models.py`, `db.py`, `ingestion.py` |
| CLIP + descriptions d'images indexées | CLIP `clip-ViT-B-32` ; description par VLM Qwen2.5-VL, indexée comme passage | `models.py`, `vision.py` |
| RAG avec LLM open source (Qwen/Ollama) | Récupération multimodale + fusion RRF, génération avec citations `[S#]` | `retrieval.py`, `rag_pipeline.py` |
| Interface Streamlit | Chargement, indexation, chat, sources avec images | `app.py` |
| RAG agentique LangChain | Agent à 4 outils (texte, tableaux, images, page), historique borné | `agent.py` |

## Installation

Prérequis : Python 3.11+, Docker, [Ollama](https://ollama.com).

Le projet est géré avec **uv** (`pyproject.toml`). Un script fait tout d'un coup :
`uv sync` (crée `.venv` et installe les dépendances), copie `.env`, démarre
PostgreSQL et lance `init-db`.

```bash
./init.sh            # Linux / macOS  (chmod +x init.sh si besoin)
.\init.ps1           # Windows PowerShell
```

Ou à la main :

```bash
uv sync                                   # .venv + dépendances
docker compose up -d                      # PostgreSQL + pgvector
ollama pull qwen2.5:7b                    # génération + appel d'outils
ollama pull qwen2.5vl:7b                  # description des images
cp .env.example .env                      # optionnel : modèles / DSN

uv run python cli.py init-db
uv run python cli.py ingest data/samples/attention_is_all_you_need.pdf
uv run python cli.py ask "Combien de têtes d'attention utilise le Transformer ?"
uv run streamlit run app.py
```

Dans un projet `uv init` existant, copiez simplement le dossier `maintidoc/`, `app.py`,
`cli.py` et ce `pyproject.toml` (ou `uv add` les dépendances listées dedans).

Au premier lancement, `sentence-transformers` télécharge BGE-M3 (~2,3 Go) et CLIP.
Sans VLM, l'indexation continue : les images restent cherchables par CLIP et par leur
légende (« Figure N ») détectée dans le PDF.

## Tests

```bash
uv run pytest -q    # extraction du PDF d'exemple, conversion de tableaux, fusion RRF
```

Les tests ne nécessitent ni PostgreSQL, ni Ollama, ni GPU.

## Organisation

```
maintidoc/
  config.py      paramètres (.env)
  extraction.py  PDF -> texte, tableaux, images (sans dépendance modèle/DB)
  vision.py      description d'image par VLM (Ollama)
  models.py      BGE-M3 et CLIP
  db.py          schéma PGVector, insertions, recherches
  ingestion.py   pipeline d'indexation
  retrieval.py   recherche texte/tableaux/images + fusion RRF
  rag_pipeline.py  RAG simple
  agent.py       RAG agentique LangChain
app.py           interface Streamlit
cli.py           init-db / ingest / ask / docs
NOTE_TECHNIQUE.md
```

## Étapes 2 et 3

- **Texte et photographie** associe Qwen2.5-VL, CLIP multilingue et reranking à la recherche de sources.
- **Tickets MCP** consulte l’historique de maintenance et prépare un ticket soumis à validation humaine.

Les procédures de démonstration, le workflow et les résultats du reranker sont dans [le guide des étapes 2 et 3](docs/etapes-2-3.md).

## Étudiant

Mohamed Alami Hassani


## Démonstration

### Exécuter les tests d’extraction

Depuis la racine du projet, après installation des dépendances, lancer la commande suivante.

    uv run pytest -v tests/test_extraction.py

Les **4 tests** ont réussi. Le test d’extraction ouvre le [PDF d’exemple](./data/samples/attention_is_all_you_need.pdf). L’extraction vérifiée a produit **24 passages, 3 tableaux et 3 figures**.

### Présenter le parcours dans Streamlit

Avec PostgreSQL et Ollama démarrés, lancer l’interface.

    uv run streamlit run app.py

Charger le PDF d’exemple, l’indexer, puis poser la question « Combien de têtes d’attention le Transformer utilise-t-il ? ». Ouvrir le panneau **Sources** et vérifier le passage cité. La réponse attendue d’après le PDF est **8**.

### Démonstration sur une photographie réelle

Dans **Conversation et indexation**, le bouton **+** de la barre de message permet de joindre une image JPEG ou PNG (10 Mo maximum) et de poser une question dans le même message.

![Photo envoyée dans la conversation, réponse sur les contrôles visuels et source PDF ouverte à la page citée](docs/demo/photo-conversation-source.png)

Indexer la [fiche de démonstration sur les pompes centrifuges](docs/demo/fiche-pompes-demonstration.pdf), puis charger la [photographie des pompes](docs/demo/pompes-centrifuges.jpg) dans **Texte et photographie**. La fiche décrit des contrôles génériques et sert de source au scénario.

La démonstration utilise la variante locale `qwen2.5vl:3b` dans Ollama. Pour reproduire cette configuration, télécharger le modèle avec `ollama pull qwen2.5vl:3b`, puis régler `VLM_MODEL` et `LLM_MODEL` sur `qwen2.5vl:3b` dans `.env` avant de lancer Streamlit.

**Photographie chargée et question sur le modèle constructeur.**

![Photo des pompes centrifuges chargée dans MaintiDoc avec la question sur le modèle constructeur](docs/demo/photo-entree.png)

**Demande de clarification produite par le parcours Ollama.**

![MaintiDoc demande la référence figurant sur la plaque signalétique](docs/demo/photo-clarification.png)

**Réponse sourcée à la question générale sur les contrôles visuels, avec la même photo.**

MaintiDoc affiche l’extrait qui décrit les contrôles et cite la page 1 de la fiche. La demande de plaque signalétique correspond au scénario d’identification du modèle exact illustré au-dessus.

![Réponse aux contrôles visuels avec citation de la page 1 de la fiche de démonstration](docs/demo/photo-reponse-sourcee.png)

Photographie de Saud, redimensionnée. [Source sur Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Centrifugal_Pump.jpg) · [Licence CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Les reproductions de la photographie dans les captures conservent cette licence.

### Étape 3 · Démonstration du ticket MCP

Dans **Tickets MCP**, sélectionner la pompe **P-101**, décrire une vibration au démarrage et cliquer sur **Consulter et préparer un brouillon**. L’interface affiche le brouillon et permet de consulter l’historique de l’équipement et les tickets ouverts.

![Brouillon du ticket P-101 en attente d’approbation dans Streamlit](docs/demo/mcp-approbation.png)

Cliquer sur **Approuver et créer le ticket**. Pendant l’essai sur le service de maintenance simulé, la base contenait zéro ticket avant l’approbation et exactement un après. Streamlit a confirmé la création du ticket nº 1.

![Confirmation de la création du ticket nº 1 après approbation dans Streamlit](docs/demo/mcp-ticket-cree.png)
