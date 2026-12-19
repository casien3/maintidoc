# MaintiDoc · Étapes 2 et 3

## Étape 2 · Recherche par texte et photographie

1. Installer l’environnement avec `uv sync`. Démarrer PostgreSQL avec `docker compose up -d`.
2. Démarrer Ollama puis télécharger `qwen2.5:7b` et `qwen2.5vl:7b` avec `ollama pull`.
3. Lancer `uv run streamlit run app.py`. Dans **Conversation et indexation**, indexer un manuel PDF comportant des figures. L’index conserve les pages et les noms de documents.
4. Dans **Texte et photographie**, déposer une photo de l’équipement couvert par le manuel et demander sa procédure d’inspection. Ouvrir les citations pour afficher les extraits et leurs pages. Refaire le scénario avec une photo floue pour observer la demande de précision.

Le VLM Qwen2.5-VL décrit la photo. BGE-M3 retrouve les passages et tableaux. La projection texte multilingue de CLIP cherche les figures et le CLIP visuel compare la photo aux figures. La fusion RRF combine les trois listes, puis le reranker v1 réordonne les résultats. Pydantic valide la réponse, les citations et l’incertitude. Une photo incohérente ou une réponse sans sources valides déclenche une clarification.

### Adaptation et comparaison

Reproduire avec `uv run python -m scripts.benchmark_reranker`. Le corpus de `data/evaluation/` comprend 160 requêtes d’adaptation et 20 requêtes de test en français et en anglais. Chaque requête a cinq candidats. Les 800 paires d’adaptation sont contrôlées automatiquement (unicité des requêtes, présence d’un seul positif et séparation par famille d’équipement). Les cas sont synthétiques et n’ont pas fait l’objet d’une annotation humaine indépendante. Le test utilise des équipements et des formulations distincts. Le modèle v1 versionné dans `maintidoc/reranker-v1.json` apprend un ordre relatif entre candidats positifs et négatifs.

| Configuration | nDCG@5 | MRR@10 |
| --- | ---: | ---: |
| Ordre initial des candidats, sans reranker | 0,6963 | 0,6000 |
| Reranker initial à coefficients fixes | 0,8339 | 0,7750 |
| Reranker v1 adapté | 1,0000 | 1,0000 |

Ces scores mesurent le reclassement sur un corpus synthétique à candidat pertinent unique et identifiants explicites. Ils ne mesurent pas la qualité du VLM ni celle du pipeline complet sur des manuels réels.

## Étape 3 · Tickets via MCP

Flux LangGraph : consultation de l’historique et des tickets ouverts → brouillon → interruption pour validation → création par MCP ou fin sur refus.

Le client lance le serveur FastMCP en sous-processus et communique par stdio. Le serveur contrôle le périmètre d’équipements avant chaque outil. Après clic d’approbation, l’interface émet un jeton opaque valable cinq minutes, associé à l’identité de la session et au contenu exact. SQLite contrôle le jeton et l’unicité du ticket dans une transaction. Un nouvel appel pour le même utilisateur et le même brouillon renvoie le ticket existant. Ce mode local repose sur la confiance accordée au processus Streamlit et aux permissions du compte système.

### Démonstration

1. Lancer `uv sync` puis `uv run streamlit run app.py`.
2. Ouvrir **Tickets MCP**, choisir **P-101**, saisir « Vibration constatée au dernier démarrage », puis cliquer sur **Consulter et préparer un brouillon**.
3. Ouvrir l’historique et les tickets ouverts. Relire le texte exact proposé, puis cliquer sur **Approuver et créer le ticket**. Le numéro apparaît dans l’interface.
4. Reprendre la même demande et l’approuver dans la même session. Le serveur renvoie le même numéro. Pour démontrer le refus, saisir un autre incident et cliquer sur **Refuser**.

Le parcours MCP fonctionne sans PostgreSQL ni Ollama. Le test automatisé exerce le véritable serveur stdio et vérifie le refus sans approbation, avec équipement interdit, utilisateur différent ou brouillon modifié, puis la création autorisée, le rejeu et le refus humain.

```bash
uv run pytest -q tests/test_stages.py
```
