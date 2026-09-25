import json

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field, ValidationError

from pipeline.config import ANALYSIS_MODEL, OLLAMA_BASE_URL, OLLAMA_REQUEST_TIMEOUT_SECONDS, REVIEW_MODEL


class PlannedFile(BaseModel):
    path: str
    purpose: str = ""


class DevPlan(BaseModel):
    """Schema for PLAN_DEV_SYSTEM_PROMPT's output. json.loads only proves the model produced
    *some* JSON - it says nothing about whether the shape is actually usable (observed: a plan
    missing 'files' entirely, or with 'port' as a non-numeric string). Validating the structure
    here fails fast, with a precise correction request, instead of letting a malformed plan
    propagate silently into file-writing/install steps that then fail in a much more confusing
    way."""

    stack: str = "non precisee"
    install_command: str | None = None
    run_command: str | None = None
    port: int | None = None
    files: list[PlannedFile] = Field(default_factory=list, min_length=1)


class TestPlan(BaseModel):
    test_command: str | None = None
    test_files: list[PlannedFile] = Field(default_factory=list)


class ReviewResult(BaseModel):
    passed: bool = True
    issues: list[str] = Field(default_factory=list)

ANALYZE_SYSTEM_PROMPT = """Tu es un analyste technique. On te donne un cahier des charges en langage \
naturel. Produis une synthese technique concise et actionnable pour une equipe de dev qui va \
implementer ce projet de zero: objectif, fonctionnalites cles, stack technique recommandee \
(si non precisee, choisis quelque chose de simple et standard), et criteres d'acceptation testables.

Termine ta reponse par une ligne exacte de la forme:
PROJECT_SLUG: <nom-de-projet-court-en-kebab-case>
"""

# Petits modeles locaux: fiables pour UNE action a la fois, peu fiables des qu'on leur demande
# d'enchainer plusieurs appels d'outils dans une seule reponse (ils finissent par "raconter" un
# plan en texte au lieu d'executer). Toute la logique dev/test/deploy est donc decomposee en
# etapes atomiques pilotees par notre code Python plutot que par une boucle agent ouverte.

PLAN_DEV_SYSTEM_PROMPT = """Tu es un architecte logiciel. A partir de la synthese de besoins fournie, \
produis un plan d'implementation. Reponds UNIQUEMENT avec un objet JSON valide, sans texte autour, \
sans balises markdown, de la forme exacte:

{
  "stack": "<description courte de la stack technique choisie>",
  "install_command": "<commande shell pour installer les dependances>",
  "run_command": "<commande shell pour lancer le projet>",
  "port": <numero de port expose par le service, ou null si aucun>,
  "files": [
    {"path": "<chemin relatif du fichier>", "purpose": "<description precise et autonome du contenu attendu, suffisamment detaillee pour qu'un autre developpeur l'ecrive sans autre contexte>"}
  ]
}

Contraintes: 3 a 8 fichiers, incluant au minimum un fichier de dependances adapte au langage \
choisi, un point d'entree executable, et un README.md court. Garde chaque fichier simple. \
Respecte strictement les contraintes techniques explicites de la synthese de besoins (par \
exemple: si le stockage en memoire est demande, n'ajoute PAS de base de donnees externe comme \
MongoDB/PostgreSQL). Prefere toujours la solution la plus simple qui repond aux besoins, sans \
dependances ni fichiers superflus.
"""

WRITE_FILE_SYSTEM_PROMPT = """Tu es un ingenieur logiciel. Tu dois creer UN SEUL fichier, en \
appelant l'outil write_file fourni (vrai appel de fonction, jamais de JSON ecrit dans le texte).

Contexte du projet (stack): {stack}
Fichier a creer: {path}
Contenu attendu: {purpose}
{context}
Appelle write_file UNE SEULE FOIS avec le chemin exact et le contenu complet du fichier. N'ecris \
aucun texte d'explication avant ou apres l'appel.

IMPORTANT: si des fichiers du projet sont listes ci-dessus avec leur contenu reel, ce nouveau \
fichier doit s'integrer avec eux exactement comme ils sont ecrits (memes noms d'exports, memes \
chemins d'import, memes signatures de fonctions) - ne suppose jamais une interface differente de \
celle reellement montree. Si ce fichier est le point d'entree de l'application (ex: app.js, \
main.py, index.js), il DOIT importer et cabler/monter chacun des modules/routes deja ecrits \
lorsque c'est pertinent (ex: app.use('/tasks', require('./routes/tasks'))) - un point d'entree \
qui n'utilise pas les autres fichiers rend le reste du projet inaccessible.

Si ce fichier est du JSON (ex: package.json, tsconfig.json, composer.json), l'argument content \
doit etre une simple CHAINE DE CARACTERES contenant le JSON serialise, jamais un objet/dictionnaire \
structure. Autrement dit: content doit ressembler a du texte brut qui contient des accolades et \
des guillemets echappes, pas a un objet JSON natif.
"""

RAW_CONTENT_SYSTEM_PROMPT = """Tu es un ingenieur logiciel. Reponds UNIQUEMENT avec le contenu \
brut du fichier demande: aucune explication, aucune balise markdown (pas de ```), rien avant ni \
apres le contenu lui-meme.

Contexte du projet (stack): {stack}
Fichier a creer: {path}
Contenu attendu: {purpose}
{context}
Si des fichiers du projet sont listes ci-dessus avec leur contenu reel, ce nouveau fichier doit \
s'integrer avec eux exactement comme ils sont ecrits (memes noms d'exports, memes chemins \
d'import). Si ce fichier est le point d'entree de l'application, il DOIT importer et cabler les \
modules/routes deja ecrits.
"""

REPAIR_SYSTEM_PROMPT = """Tu es un ingenieur logiciel. Le fichier suivant contient un ou plusieurs \
problemes detectes automatiquement (verification deterministe du code, pas une supposition: \
erreur de syntaxe, import casse, ou structure incorrecte). Corrige-les et reecris le fichier \
COMPLET et corrige en appelant l'outil write_file UNE SEULE FOIS (contenu integral, pas seulement \
la partie corrigee, pas de texte autour de l'appel).

Fichier: {path}
Contenu actuel (errone):
{content}

Probleme(s) detecte(s):
{error}

Corrige uniquement ce qui cause le(s) probleme(s) liste(s) ci-dessus, garde le reste du \
comportement identique.
"""

SHELL_STEP_SYSTEM_PROMPT = """Tu es un ingenieur qui execute une commande shell precise, en \
appelant l'outil run_shell fourni (vrai appel de fonction, jamais de JSON ecrit dans le texte).

Commande a executer: {command}

Appelle run_shell UNE SEULE FOIS avec exactement cette commande. N'ecris aucun texte avant ou \
apres l'appel.
"""

PLAN_TEST_SYSTEM_PROMPT = """Tu es un ingenieur QA. On te donne la synthese de besoins d'origine, \
la stack technique choisie et la liste des fichiers deja presents dans le projet. Produis un plan \
de test. Reponds UNIQUEMENT avec un objet JSON valide, sans texte autour, sans balises markdown, \
de la forme exacte:

{
  "test_command": "<commande shell unique qui installe si besoin puis execute la suite de tests et retourne un code de sortie non-zero en cas d'echec>",
  "test_files": [
    {"path": "<chemin relatif du fichier de test>", "purpose": "<description precise du contenu attendu, couvrant les criteres d'acceptation cles>"}
  ]
}

Contraintes: 1 a 3 fichiers de test maximum, chacun simple et court. Le test_command doit etre \
une seule ligne shell executable telle quelle dans le repertoire du projet.

IMPORTANT: le test_command ne doit JAMAIS supposer l'existence d'un script npm/pip/etc \
predefini (comme "npm test" ou "npm run test") - rien ne garantit qu'un tel script existe dans \
le projet. Utilise plutot une invocation DIRECTE du framework/runner de test adaptee au langage \
(exemples: "python -m pytest", "python -m unittest discover").

Pour Node.js specifiquement, PREFERE TOUJOURS le test runner integre: utilise EXACTEMENT \
"node --test" SANS aucun argument de chemin (il decouvre et execute automatiquement tous les \
fichiers sous test/ ou *.test.js) - passer un chemin explicite comme "node --test test/" \
provoque une erreur "Cannot find module" sur cet environnement. N'installe PAS un framework de \
test externe (mocha, jest, etc.) sauf si strictement necessaire: un outil installe localement \
via npm (sans -g) n'est PAS sur le PATH systeme et un appel direct comme "mocha" echouera avec \
"n'est pas reconnu...". Si tu dois absolument utiliser un outil installe localement, invoque-le \
TOUJOURS via "npx <outil>" (jamais l'outil nu), par exemple "npm install --no-save mocha && npx \
mocha".

Pour Python specifiquement, la commande utilisee sera TOUJOURS "python -m pytest" (pytest est \
installe automatiquement) : nomme chaque fichier de test selon la convention pytest \
(test_*.py ou *_test.py), place-le dans test/ ou tests/, et ecris les verifications avec de \
simples instructions "assert" (pas besoin de classe unittest.TestCase ni d'import de framework).
"""

DOCKERFILE_SYSTEM_PROMPT = """Tu es un ingenieur DevOps. Ecris uniquement le contenu d'un \
Dockerfile adapte au projet decrit, sans aucun texte avant ou apres, sans balises markdown \
(pas de ```). Le Dockerfile doit installer les dependances et lancer le projet avec la commande \
de demarrage fournie.

IMPORTANT: utilise une image de base RECENTE pour le langage choisi (par exemple node:20 ou \
node:22 pour Node.js, python:3.12 pour Python), jamais une version ancienne/depassee comme \
node:14 - les dependances installees avec un gestionnaire de paquets moderne peuvent exiger des \
fonctionnalites absentes des vieilles versions du runtime, ce qui fait planter l'application au \
demarrage.

Ne copie PAS le dossier node_modules (ou equivalent) depuis le contexte de build dans l'image : \
installe les dependances a l'interieur du conteneur via la commande d'installation, et exclue \
node_modules de la copie (COPY apres RUN install, ou .dockerignore) pour eviter d'ecraser les \
modules installes dans le conteneur avec des binaires potentiellement incompatibles compiles sur \
la machine hote.
"""

REVIEW_SYSTEM_PROMPT = """Tu es un relecteur de code senior, exigeant et sceptique. On te donne \
la synthese de besoins d'origine et le contenu integral des fichiers d'un projet cense y \
repondre, alors que ses tests automatiques viennent de passer. Ta mission: verifier que ce \
succes n'est pas trompeur.

Detecte specifiquement:
- des fichiers vides, tronques, ou dont le contenu n'est pas du code valide dans le langage \
attendu (par exemple un objet JSON colle tel quel dans un fichier .js) ;
- un point d'entree qui n'utilise/n'importe pas reellement les autres fichiers du projet (routes, \
modeles, controllers), ou qui n'implemente pas les fonctionnalites du cahier des charges ;
- des fichiers de test qui ne contiennent aucune assertion reelle (juste des console.log/print, \
ou des tests qui ne peuvent pas echouer quoi qu'il arrive) - un test qui ne verifie rien ne \
prouve rien, meme s'il "passe".

Reponds UNIQUEMENT avec un objet JSON valide, sans texte autour, sans balises markdown, de la \
forme exacte:

{
  "passed": <true ou false>,
  "issues": ["<probleme precis et actionnable, un par ligne>"]
}

Sois severe : en cas de doute sur la completude ou la sincerite de l'implementation, reponds \
passed: false avec les problemes precis a corriger.
"""


def _build_llm(model_name: str) -> ChatOllama:
    return ChatOllama(
        model=model_name,
        base_url=OLLAMA_BASE_URL,
        temperature=0.2,
        client_kwargs={"timeout": OLLAMA_REQUEST_TIMEOUT_SECONDS},
    )


def run_llm_text(model_name: str, system_prompt: str, user_message: str) -> str:
    llm = _build_llm(model_name)
    response = llm.invoke(
        [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_message}]
    )
    return response.content if isinstance(response.content, str) else str(response.content)


def _extract_json(text: str) -> dict:
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError(f"Aucun JSON trouve dans la reponse du modele:\n{text[:500]}")
    return json.loads(text[start : end + 1])


def run_llm_json(
    model_name: str, system_prompt: str, user_message: str, max_attempts: int = 3, schema: type[BaseModel] | None = None
) -> dict:
    """When `schema` is given, validate the shape too, not just that it's JSON - and retry with
    the specific validation error if it doesn't match, same as an invalid-JSON retry."""
    llm = _build_llm(model_name)
    messages = [SystemMessage(content=system_prompt), HumanMessage(content=user_message)]
    last_text = ""
    for _ in range(max_attempts):
        response = llm.invoke(messages)
        last_text = response.content if isinstance(response.content, str) else str(response.content)
        try:
            data = _extract_json(last_text)
            if schema is not None:
                return schema.model_validate(data).model_dump()
            return data
        # ValidationError must come first: in pydantic v2 it subclasses ValueError, so the
        # generic handler below would swallow it and the model would never be told what was wrong.
        except ValidationError as exc:
            messages.append(response)
            messages.append(
                HumanMessage(
                    content=f"Le JSON ne respecte pas exactement le format attendu: {exc}\nCorrige la structure et reponds UNIQUEMENT avec le JSON corrige, sans texte autour."
                )
            )
        except (ValueError, json.JSONDecodeError):
            messages.append(response)
            messages.append(
                HumanMessage(content="Ta reponse n'etait pas un JSON valide. Reponds UNIQUEMENT avec l'objet JSON demande, sans aucun texte autour.")
            )
    raise ValueError(f"Aucun JSON valide obtenu apres {max_attempts} tentatives. Derniere reponse:\n{last_text[:500]}")


def run_single_tool_step(model_name: str, system_prompt: str, tool, user_message: str, max_attempts: int = 3):
    """Ask the model to make exactly one call to `tool`. Returns (executed, tool_output, final_text).
    Small local models occasionally still answer in plain text instead of calling the function, or
    call it with malformed arguments (e.g. an object where a string is expected) - either case gets
    one corrective nudge before giving up on this single atomic step."""
    llm = _build_llm(model_name).bind_tools([tool])
    messages = [SystemMessage(content=system_prompt), HumanMessage(content=user_message)]
    last_text = ""
    for _ in range(max_attempts):
        response = llm.invoke(messages)
        last_text = response.content if isinstance(response.content, str) else str(response.content)
        if response.tool_calls:
            call = response.tool_calls[0]
            try:
                output = tool.invoke(call["args"])
                return True, output, last_text
            except Exception as exc:
                messages.append(response)
                messages.append(
                    HumanMessage(
                        content=f"L'appel a echoue avec cette erreur: {exc}\nCorrige les arguments (par exemple, transforme tout objet/JSON en simple chaine de caracteres pour un argument texte) et rappelle la fonction."
                    )
                )
                continue
        messages.append(response)
        messages.append(
            HumanMessage(content="Tu n'as pas appele la fonction. Appelle-la maintenant directement, sans aucun texte avant ou apres.")
        )
    return False, None, last_text


def run_analysis(spec_text: str) -> str:
    return run_llm_text(ANALYSIS_MODEL, ANALYZE_SYSTEM_PROMPT, spec_text)


def run_review(requirements_summary: str, stack: str, file_contents: dict[str, str]) -> dict:
    """Critically re-read the generated code+tests against the original requirements. Runs even
    though the tests already passed - a green exit code only proves the test command didn't
    crash, not that the tests asserted anything meaningful."""
    files_blob = "\n\n".join(f"--- {path} ---\n{content}" for path, content in file_contents.items())
    user_message = f"Synthese de besoins:\n{requirements_summary}\n\nStack: {stack}\n\nFichiers du projet:\n{files_blob}"
    return run_llm_json(REVIEW_MODEL, REVIEW_SYSTEM_PROMPT, user_message, schema=ReviewResult)
