# Pipeline agentique dev / test / deploy

Pipeline general qui prend un **cahier des charges** en entree (fichier texte/markdown) et
enchaine automatiquement des agents autonomes (LLM locaux via **Ollama**, orchestres avec
LangGraph) :

1. **Analyse** — transforme le cahier des charges en synthese technique actionnable.
2. **Dev + Test** — pour chaque modele configure, un agent implemente le projet dans son propre
   workspace (`workspaces/<projet>/<modele>/`), puis un agent QA ecrit et execute une suite de
   tests. Si plusieurs modeles sont configures, ils tournent **sequentiellement** (memoire GPU
   limitee) et sont ensuite compares.
   Une fois les tests et la revue de code passes, un **gate d'acceptation** confronte le service
   reellement lance aux criteres d'acceptation du cahier des charges (scenarios HTTP generes une
   fois par un modele, sauvegardes dans `<cahier>.acceptance.json`, executes par du code Python
   sans modele). Par defaut il est **informatif** (score affiche a la revue, rien n'est bloque) :
   relis et corrige le fichier de scenarios, puis `ACCEPTANCE_MODE=enforce` pour renvoyer en dev
   les candidats qui ne les valident pas tous.
   A la revue, chaque candidat affiche aussi des **metriques de processus** (fichiers ecrits par
   fallback texte, reparations, imports corriges automatiquement, commandes imposees : ce que
   l'echafaudage a du faire a la place du modele) et une **analyse statique informative** (ruff et
   bandit pour Python, `npm audit` pour Node ; un outil absent est signale « indisponible », jamais
   compte comme propre). Aucune des deux ne bloque un candidat.
3. **Retry automatique** — si les tests d'un modele echouent, il est automatiquement renvoye en
   dev avec le detail des erreurs (jusqu'a `MAX_AUTO_RETRIES` fois), sans intervention humaine.
4. **Revue humaine** — une fois les tests passes (ou les retries automatiques epuises), un
   tableau comparatif (reussite des tests, retries utilises, temps d'execution) est affiche ;
   tu choisis le candidat a deployer, ou rejettes avec un feedback texte renvoye a tous les
   agents dev pour une nouvelle iteration.
5. **Deploy** — containerise le candidat choisi (Dockerfile) et le lance en local, puis
   **verifie que le service repond** (`GET /health` sur le port expose, 30 s max) : un conteneur
   qui s'arrete juste apres `docker run` n'est plus compte comme un deploiement reussi.

## Architecture

```
pipeline/
  config.py    - liste des modeles Ollama, chemins, timeouts
  state.py     - etat partage du graphe LangGraph (candidats par modele)
  tools.py     - outils des agents : read_file / write_file / list_dir / run_shell
  agents.py    - prompts systeme + agents ReAct (LangGraph prebuilt) sur ChatOllama
  graph.py     - le graphe : analyze -> dev_test (par modele, retry auto sur echec test) -> [revue comparative] -> deploy
  evals/       - criteres d'evaluation (acceptance.py : criteres d'acceptation -> scenarios HTTP -> score)
  cli.py       - CLI qui pilote le graphe, affiche le tableau comparatif et gere les revues
specs/         - cahiers des charges (exemple fourni)
workspaces/    - projets generes par le pipeline (un sous-dossier par modele, ignore par git)
```

## Prerequis

- Python 3.11+
- [Ollama](https://ollama.com) installe et lance (`ollama serve`, generalement demarre
  automatiquement apres installation)
- Au moins un modele Ollama supportant le tool-calling **de maniere fiable**, tire localement
  (ex. `ollama pull llama3.1:8b`). Teste avant de l'ajouter a `MODELS` : certains modeles
  annoncent la capacite "tools" mais ne respectent pas le format attendu par Ollama et finissent
  par ecrire l'appel d'outil en texte brut au lieu de l'executer (`qwen2.5-coder:7b` fait ca
  avec la version d'Ollama testee ici — a eviter tant que ce n'est pas corrige).
- Docker installe et demarre (pour l'etape de deploiement locale)

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate        # PowerShell : .venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env        # ajuster MODELS si besoin
```

## Lancer le pipeline

```bash
python -m pipeline.cli run specs/example_todo_api.md
```

Au point de revue, un tableau compare chaque modele (tests OK/KO, duree dev/test). Repondre :
- un **numero** pour choisir le candidat correspondant a deployer,
- `n` pour rejeter tous les candidats et fournir un feedback texte (chaque agent dev reprend
  avec ce retour, dans son propre workspace),
- `q` pour quitter (l'etat est sauvegarde dans `pipeline_checkpoints.sqlite`, indexe par le nom
  du fichier de cahier des charges — relancer la meme commande reprend au meme point).

## Comparer plusieurs modeles

Dans `.env`, mets plusieurs modeles separes par une virgule :

```
MODELS=llama3.1:8b,mistral-nemo:12b
```

(verifie d'abord chaque nouveau modele avec un test de tool-calling isole avant de l'ajouter —
voir la note sur `qwen2.5-coder:7b` ci-dessus.)

Chaque modele tourne sur la meme tache dev+test, dans son propre workspace, l'un apres l'autre
(pas de vrai parallelisme : la VRAM d'un GPU laptop grand public ne tient generalement pas
plusieurs modeles 7B+ en meme temps). Le tableau de comparaison a la revue humaine permet de
choisir le meilleur candidat sur la base des tests et du temps d'execution.

## Ecrire son propre cahier des charges

N'importe quel fichier texte/markdown decrivant un besoin fonctionne : objectif, fonctionnalites,
contraintes techniques, criteres d'acceptation. Voir `specs/example_todo_api.md` pour un exemple.
Le pipeline n'est pas lie a un langage ou framework particulier : l'agent dev choisit la stack en
fonction du cahier des charges (a preciser explicitement si tu veux un choix particulier).

## Limites connues (v1)

- L'execution shell des agents est restreinte au dossier du projet genere, mais n'est pas
  sandboxee au niveau OS : ne pas utiliser sur des cahiers des charges non fiables.
- Une seule etape de deploiement (Docker local) ; pas de cloud pour l'instant.
- Comparaison multi-modeles sequentielle uniquement (pas de vrai parallelisme GPU).
- Les modeles locaux plus petits (7-8B) sont moins fiables que des modeles frontier sur des
  taches de code complexes : attends-toi a plus d'iterations de revision.
