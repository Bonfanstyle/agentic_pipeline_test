import argparse
import sys
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from pipeline.config import CHECKPOINT_DB
from pipeline.graph import build_pipeline_graph

console = Console()


def _print_candidates(payload: dict) -> list[str]:
    console.print(f"\n[bold yellow]{payload.get('message')}[/]")
    table = Table(title="Candidats")
    table.add_column("#")
    table.add_column("Modele")
    table.add_column("Tests")
    table.add_column("Revue")
    table.add_column("Accept.")
    table.add_column("Retries")
    table.add_column("Appels dev/test")
    table.add_column("Dev (s)")
    table.add_column("Test (s)")
    table.add_column("Mem. pic (MB)")
    table.add_column("Erreur")

    models = []
    for i, c in enumerate(payload["candidates"], start=1):
        models.append(c["model"])
        status = "[green]OK[/]" if c["test_passed"] else "[red]KO[/]"
        review_issues = c.get("review_issues") or []
        review_status = "[green]OK[/]" if c["test_passed"] else (f"[red]{len(review_issues)} pb.[/]" if review_issues else "-")
        acceptance = c.get("acceptance")
        if not acceptance or not acceptance["applicable"]:
            acceptance_status = "-"
        else:
            color = "green" if acceptance["passed"] == acceptance["total"] else "red"
            acceptance_status = f"[{color}]{acceptance['passed']}/{acceptance['total']}[/]"
        retries = f"{c['retries_used']}/{c['max_retries']}"
        calls = f"{c['dev_tool_calls']}/{c['test_tool_calls']}"
        mem = c.get("test_peak_memory_mb")
        mem_str = f"{mem:.1f}" if mem is not None else "-"
        table.add_row(
            str(i), c["model"], status, review_status, acceptance_status, retries, calls,
            str(c["dev_seconds"]), str(c["test_seconds"]), mem_str, c["error"] or "",
        )

    passing = [c for c in payload["candidates"] if c["test_passed"] and c.get("test_peak_memory_mb") is not None]
    if len(passing) > 1:
        best = min(passing, key=lambda c: c["test_peak_memory_mb"])
        console.print(f"[dim]Parmi les candidats qui passent les tests, {best['model']} a la plus faible empreinte memoire mesuree ({best['test_peak_memory_mb']:.1f} MB).[/]")
    console.print(table)
    if payload.get("acceptance_mode") == "advisory":
        console.print(
            "[dim]Gate d'acceptation en mode informatif: les scenarios (generes par un modele, donc a verifier) "
            f"ne bloquent aucun candidat. Relis/corrige {payload.get('acceptance_file')} puis ACCEPTANCE_MODE=enforce "
            "pour renvoyer en dev les candidats qui ne les valident pas.[/]"
        )

    for c in payload["candidates"]:
        body = f"[bold]Dev:[/]\n{c['dev_summary']}\n\n[bold]Tests:[/]\n{c['test_summary']}"
        if c.get("review_issues"):
            body += "\n\n[bold red]Revue de code - problemes detectes:[/]\n" + "\n".join(
                f"  - {issue}" for issue in c["review_issues"]
            )
        acceptance = c.get("acceptance")
        if acceptance and acceptance["scenarios"]:
            marks = {True: "[green]OK[/]", False: "[red]KO[/]", None: "[dim]ignore[/]"}
            body += "\n\n[bold]Criteres d'acceptation:[/]"
            for s in acceptance["scenarios"]:
                body += f"\n  {marks[s['passed']]} {s['criterion']}"
                if s["detail"]:
                    body += f"\n      [dim]{s['detail']}[/]"
        m = c.get("process_metrics")
        if m:
            yes_no = lambda flag: "oui" if flag else "non"
            body += (
                "\n\n[bold]Processus (aide de l'echafaudage):[/]"
                f"\n  fichiers ecrits: {m['files_written']} (dont {m['text_fallbacks']} par fallback texte, {m['write_failures']} echec(s))"
                f"\n  reparations: {m['files_needing_repair']} fichier(s), {m['repair_attempts']} tentative(s), {m['repairs_unresolved']} non resolue(s)"
                f"\n  imports corriges automatiquement: {m['imports_autofixed']} | manifeste genere: {yes_no(m['manifest_generated'])}"
                f" | commande d'install imposee: {yes_no(m['install_command_imposed'])} | commande de test imposee: {yes_no(m['test_command_imposed'])}"
            )
        static = c.get("static_analysis")
        if static and static["tools"]:
            marks = {"ok": "[green]OK[/]", "issues": "[yellow]a verifier[/]", "unavailable": "[dim]indisponible[/]"}
            body += "\n\n[bold]Analyse statique (informative):[/]"
            for t in static["tools"]:
                count = f" ({t['issues']})" if t["issues"] else ""
                body += f"\n  {marks[t['status']]} {t['name']}{count}"
                if t["detail"]:
                    body += f"\n      [dim]{t['detail']}[/]"
        body += "\n\n[bold]Fichiers:[/]\n" + "\n".join(f"  - {f}" for f in c["files"])
        console.print(Panel(body, title=f"[cyan]{c['model']}[/]"))

    return models


def _ask_decision(models: list[str]) -> dict:
    while True:
        answer = console.input(
            "\n[bold]Choisir un candidat a deployer (numero), 'n' pour rejeter + feedback, 'q' pour quitter[/] > "
        ).strip().lower()
        if answer == "q":
            console.print("[red]Arret demande par l'utilisateur.[/]")
            sys.exit(0)
        if answer == "n":
            feedback = console.input("Feedback pour les agents dev > ").strip()
            return {"approved": False, "feedback": feedback}
        if answer.isdigit() and 1 <= int(answer) <= len(models):
            return {"approved": True, "selected_model": models[int(answer) - 1]}
        console.print("[red]Reponse invalide.[/]")


def run_pipeline(spec_path: str) -> None:
    spec_file = Path(spec_path)
    if not spec_file.exists():
        console.print(f"[red]Fichier introuvable: {spec_path}[/]")
        sys.exit(1)

    spec_text = spec_file.read_text(encoding="utf-8")
    thread_id = spec_file.stem

    with SqliteSaver.from_conn_string(str(CHECKPOINT_DB)) as checkpointer:
        graph = build_pipeline_graph(checkpointer)
        config = {"configurable": {"thread_id": thread_id}}

        console.print(f"[bold cyan]Lancement du pipeline pour {spec_path} (thread: {thread_id})[/]")
        result = graph.invoke({"spec_path": str(spec_file), "spec_text": spec_text}, config)

        while "__interrupt__" in result:
            interrupt_obj = result["__interrupt__"][0]
            models = _print_candidates(interrupt_obj.value)
            decision = _ask_decision(models)
            result = graph.invoke(Command(resume=decision), config)

        deploy_ok = result.get("deploy_ok", False)
        console.print("\n[bold green]Pipeline termine.[/]" if deploy_ok or not result.get("deploy_summary") else "\n[bold red]Pipeline termine, mais le deploiement a echoue.[/]")
        if result.get("deploy_summary"):
            color = "green" if deploy_ok else "red"
            console.print(Panel(result["deploy_summary"], title=f"[bold {color}]Deploiement[/]"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Pipeline agentique dev/test/deploy.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="Lance le pipeline sur un cahier des charges.")
    run_parser.add_argument("spec_path", help="Chemin vers le fichier du cahier des charges (texte/markdown).")

    args = parser.parse_args()
    if args.command == "run":
        run_pipeline(args.spec_path)


if __name__ == "__main__":
    main()
