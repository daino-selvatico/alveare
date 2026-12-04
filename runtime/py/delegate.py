"""Delega di lavori all'operaio locale: un agente multi-turno che lavora in un worktree git isolato.

Il chiamante (es. un orchestratore Opus/Fable via MCP) passa un compito e un repository. L'agente:
* crea un worktree `alveare/delegate-<id>` dal HEAD del repo, così il checkout dell'utente non viene toccato;
* lavora con strumenti confinati al worktree (lettura, ricerca, modifica, scrittura) e con
  `run_command` limitato a una lista di comandi permessi, eseguiti senza shell;
* a fine lavoro committa sul branch di delega e restituisce riepilogo, diff e branch, che il chiamante rivede.
"""
from __future__ import annotations

import json
import os
import re
import shlex
import sys
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

DEFAULT_ALLOWED_COMMANDS = [
    "pytest", "python -m pytest", "python3 -m pytest", "ruff", "mypy",
    "npm test", "npm run test", "npm run lint", "npx vitest", "npx tsc",
    "cargo test", "cargo check", "go test", "go vet", "make test",
    "git status", "git diff", "git log", "ls",
]
MAX_OUTPUT = 12000
SYSTEM_PROMPT = (
    "Sei un operaio di coding a cui un orchestratore ha delegato un compito preciso. Lavori in un worktree git "
    "isolato tramite gli strumenti forniti (percorsi relativi alla root del repository). Procedi così: esplora quanto "
    "basta, fai le modifiche minime necessarie, verifica con run_command (test/linter) quando possibile. Non toccare "
    "file non pertinenti al compito. Quando hai finito rispondi SENZA chiamare strumenti con un riepilogo breve: cosa "
    "hai cambiato, come l'hai verificato, eventuali dubbi o cose non fatte. Se un comando di verifica fallisce per "
    "motivi di ambiente (eseguibile o modulo mancante, comando non permesso) non insistere e non cercare alternative: "
    "termina e segnalalo nel riepilogo."
)

TOOLS = [
    {"type": "function", "function": {"name": "list_files", "description": "Elenca i file sotto un percorso (ricorsivo, max 400)",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": []}}},
    {"type": "function", "function": {"name": "read_file", "description": "Legge un file di testo, opzionalmente un intervallo di righe (1-based, inclusivo)",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "start_line": {"type": "integer"}, "end_line": {"type": "integer"}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "grep", "description": "Cerca una regex nei file di testo del repository",
     "parameters": {"type": "object", "properties": {"pattern": {"type": "string"}, "glob": {"type": "string", "description": "filtro nomi file, es. *.py"}}, "required": ["pattern"]}}},
    {"type": "function", "function": {"name": "edit_file", "description": "Sostituisce una stringa esatta (deve comparire una sola volta) in un file",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "old": {"type": "string"}, "new": {"type": "string"}}, "required": ["path", "old", "new"]}}},
    {"type": "function", "function": {"name": "write_file", "description": "Crea o sovrascrive un file",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}}},
    {"type": "function", "function": {"name": "run_command", "description": "Esegue un comando nella root del repository (solo comandi permessi, senza shell: niente pipe né redirezioni)",
     "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}},
]

SKIP_DIRS = {".git", "node_modules", "__pycache__", ".pytest_cache", ".venv", "venv", "dist", "build", "target"}


class Toolbox:
    def __init__(self, root: Path, allowed_commands: List[str], command_timeout_s: int = 600):
        self.root = root.resolve()
        self.allowed = [shlex.split(c) for c in allowed_commands]
        self.timeout = command_timeout_s

    def _path(self, p: Optional[str]) -> Path:
        q = (self.root / (p or ".").lstrip("/")).resolve()
        if q != self.root and self.root not in q.parents:
            raise ValueError(f"percorso fuori dal repository: {p}")
        if ".git" in q.relative_to(self.root).parts:
            raise ValueError("la cartella .git non è accessibile")
        return q

    def command_env(self) -> Dict[str, str]:
        """PATH con prima il virtualenv del repository (se c'è), poi l'interprete di alveare."""
        dirs = [str(self.root / v / "bin") for v in (".venv", "venv", "env") if (self.root / v / "bin").is_dir()]
        dirs.append(str(Path(sys.executable).parent))
        env = dict(os.environ)
        env["PATH"] = os.pathsep.join(dirs + [env.get("PATH", "")])
        env.pop("PYTHONPATH", None)
        return env

    # opzioni che possono scrivere/cancellare fuori dal worktree o cambiare la configurazione
    _RISKY_OPT = re.compile(r"^(-o|-c|--(basetemp|output|rootdir|confcutdir|config|cache-dir|target-dir|"
                            r"manifest-path|override-ini|prefix|global|exec|upload-pack)\b)")

    def command_allowed(self, argv: List[str]) -> bool:
        if not any(argv[:len(a)] == a for a in self.allowed):
            return False
        for tok in argv[1:]:
            if tok.startswith(("/", "~")) or ".." in tok or self._RISKY_OPT.match(tok):
                return False
            if "=" in tok and tok.split("=", 1)[1].startswith(("/", "~")):
                return False
        return True

    def run(self, name: str, args: Dict[str, Any]) -> str:
        try:
            fn = getattr(self, f"t_{name}", None)
            if fn is None:
                return f"ERRORE: strumento sconosciuto '{name}'"
            return fn(**args)
        except TypeError as e:
            return f"ERRORE: argomenti non validi: {e}"
        except Exception as e:  # l'errore torna al modello, che può correggersi
            return f"ERRORE: {e}"

    def t_list_files(self, path: Optional[str] = None) -> str:
        base = self._path(path)
        out = []
        for x in sorted(base.rglob("*")):
            rel = x.relative_to(self.root)
            if x.is_file() and not (set(rel.parts) & SKIP_DIRS):
                out.append(str(rel))
                if len(out) >= 400:
                    out.append("... (troncato)")
                    break
        return "\n".join(out) or "(nessun file)"

    def t_read_file(self, path: str, start_line: Optional[int] = None, end_line: Optional[int] = None) -> str:
        lines = self._path(path).read_text(errors="replace").splitlines()
        s = max((start_line or 1), 1)
        e = min(end_line or len(lines), len(lines))
        body = "\n".join(f"{i}\t{lines[i - 1]}" for i in range(s, e + 1))
        return body[:MAX_OUTPUT * 2] + ("\n... (troncato: usa start_line/end_line)" if len(body) > MAX_OUTPUT * 2 else "")

    def t_grep(self, pattern: str, glob: Optional[str] = None) -> str:
        rx = re.compile(pattern)
        out = []
        for f in sorted(self.root.rglob(glob or "*")):
            rel = f.relative_to(self.root)
            if not f.is_file() or set(rel.parts) & SKIP_DIRS or f.stat().st_size > 2_000_000:
                continue
            try:
                for i, line in enumerate(f.read_text(errors="strict").splitlines(), 1):
                    if rx.search(line):
                        out.append(f"{rel}:{i}: {line[:300]}")
            except UnicodeDecodeError:
                continue
            if len(out) > 300:
                out.append("... (troncato)")
                break
        return "\n".join(out) or "nessun risultato"

    def t_edit_file(self, path: str, old: str, new: str) -> str:
        f = self._path(path)
        t = f.read_text()
        n = t.count(old)
        if n != 1:
            return f"ERRORE: la stringa compare {n} volte (deve comparire esattamente una volta; aggiungi contesto)"
        f.write_text(t.replace(old, new))
        return "ok"

    def t_write_file(self, path: str, content: str) -> str:
        f = self._path(path)
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(content)
        return "ok"

    def t_run_command(self, command: str) -> str:
        argv = shlex.split(command)
        if not argv:
            return "ERRORE: comando vuoto"
        if not self.command_allowed(argv):
            return ("ERRORE: comando non permesso (o argomenti con percorsi assoluti, '..' o opzioni rischiose). "
                    "Comandi permessi: " + ", ".join(" ".join(a) for a in self.allowed))
        try:
            p = subprocess.run(argv, cwd=self.root, capture_output=True, text=True, timeout=self.timeout,
                               env=self.command_env())
        except subprocess.TimeoutExpired:
            return f"ERRORE: timeout dopo {self.timeout}s"
        except FileNotFoundError:
            return f"ERRORE: eseguibile non trovato: {argv[0]}"
        out = (p.stdout + p.stderr)
        if len(out) > MAX_OUTPUT:
            out = "... (inizio troncato)\n" + out[-MAX_OUTPUT:]
        return f"[exit {p.returncode}]\n{out}"


@dataclass
class DelegateJob:
    id: str
    task: str
    repo: str
    status: str = "queued"  # queued | running | done | failed
    branch: str = ""
    worktree: str = ""
    turns: int = 0
    tool_calls: int = 0
    summary: str = ""
    diffstat: str = ""
    diff: str = ""
    commit: str = ""
    error: str = ""
    created: float = field(default_factory=time.time)
    finished: float = 0.0
    transcript: List[Dict[str, Any]] = field(default_factory=list)

    def public(self, with_transcript: bool = False) -> Dict[str, Any]:
        d = asdict(self)
        if not with_transcript:
            d.pop("transcript")
        d["elapsed_s"] = round((self.finished or time.time()) - self.created, 1)
        return d


def _git(repo: Path, *args: str, check: bool = True) -> str:
    p = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)
    if check and p.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)}: {p.stderr.strip()}")
    return p.stdout


def create_worktree(repo: Path, job_id: str, base_dir: Optional[Path] = None) -> tuple[Path, str]:
    top = Path(_git(repo, "rev-parse", "--show-toplevel").strip())
    branch = f"alveare/delegate-{job_id}"
    base = base_dir or (top.parent / f".alveare-delegate-{top.name}")
    wt = base / job_id
    base.mkdir(parents=True, exist_ok=True)
    _git(top, "worktree", "add", "-q", "-b", branch, str(wt), "HEAD")
    return wt, branch


def run_agent(chat: Callable[[Dict[str, Any]], Dict[str, Any]], job: DelegateJob, root: Path,
              allowed_commands: List[str], max_turns: int = 30, max_tokens: int = 4096) -> None:
    tb = Toolbox(root, allowed_commands)
    msgs: List[Dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT},
                                  {"role": "user", "content": job.task}]
    for turn in range(1, max_turns + 1):
        job.turns = turn
        resp = chat({"messages": msgs, "tools": TOOLS, "tool_choice": "auto", "max_tokens": max_tokens,
                     "temperature": 0.6, "top_p": 0.95, "top_k": 20})
        m = resp["choices"][0]["message"]
        calls = m.get("tool_calls") or []
        msgs.append({"role": "assistant", "content": m.get("content") or "", **({"tool_calls": calls} if calls else {})})
        job.transcript.append({"turn": turn, "content": m.get("content") or "", "tool_calls": calls})
        if not calls:
            job.summary = (m.get("content") or "").strip()
            return
        for c in calls:
            job.tool_calls += 1
            fn = c.get("function", {})
            try:
                args = json.loads(fn.get("arguments") or "{}") if isinstance(fn.get("arguments"), str) else (fn.get("arguments") or {})
            except json.JSONDecodeError as e:
                result = f"ERRORE: argomenti JSON non validi: {e}"
            else:
                result = tb.run(fn.get("name", ""), args if isinstance(args, dict) else {})
            job.transcript.append({"turn": turn, "tool": fn.get("name"), "result": result[:2000]})
            msgs.append({"role": "tool", "tool_call_id": c.get("id", ""), "content": result})
    job.summary = f"(interrotto: raggiunto il limite di {max_turns} turni)"


def finalize(job: DelegateJob, wt: Path) -> None:
    _git(wt, "add", "-A")
    job.diffstat = _git(wt, "diff", "--cached", "--stat")
    diff = _git(wt, "diff", "--cached")
    job.diff = diff if len(diff) < 60000 else diff[:60000] + "\n... (diff troncato, vedi il branch)"
    if job.diffstat.strip():
        msg = f"alveare delegate {job.id}: {job.task.splitlines()[0][:72]}"
        _git(wt, "-c", "user.name=Alveare Operaio", "-c", "user.email=operaio@alveare.local", "commit", "-q", "-m", msg)
        job.commit = _git(wt, "rev-parse", "HEAD").strip()


class DelegateManager:
    """Coda dei lavori delegati (uno alla volta: l'operaio serve una richiesta per volta)."""

    def __init__(self, chat: Callable[[Dict[str, Any]], Dict[str, Any]], log: Callable[[str], None] = print):
        self.chat = chat
        self.log = log
        self.jobs: Dict[str, DelegateJob] = {}
        self._lock = threading.Lock()

    def submit(self, task: str, repo: str, allowed_commands: Optional[List[str]] = None,
               max_turns: int = 30) -> DelegateJob:
        repo_p = Path(repo).expanduser().resolve()
        if not repo_p.is_dir():
            raise ValueError(f"repository non trovato: {repo}")
        _git(repo_p, "rev-parse", "--show-toplevel")  # deve essere un repo git
        job = DelegateJob(id=uuid.uuid4().hex[:8], task=task, repo=str(repo_p))
        self.jobs[job.id] = job
        threading.Thread(target=self._run, args=(job, allowed_commands or DEFAULT_ALLOWED_COMMANDS, max_turns),
                         daemon=True).start()
        return job

    def _run(self, job: DelegateJob, allowed: List[str], max_turns: int) -> None:
        with self._lock:
            job.status = "running"
            try:
                wt, job.branch = create_worktree(Path(job.repo), job.id)
                job.worktree = str(wt)
                self.log(f"[Delega {job.id}] avviata in {wt} ({job.branch})")
                run_agent(self.chat, job, wt, allowed, max_turns)
                finalize(job, wt)
                job.status = "done"
            except Exception as e:
                job.status, job.error = "failed", str(e)[:2000]
                self.log(f"[Delega {job.id}] ERRORE: {e}")
            finally:
                job.finished = time.time()
                self.log(f"[Delega {job.id}] {job.status} in {job.finished - job.created:.0f}s, "
                         f"{job.turns} turni, {job.tool_calls} strumenti")

    def wait(self, job_id: str, timeout_s: float) -> DelegateJob:
        t0 = time.time()
        job = self.jobs[job_id]
        while job.status in ("queued", "running") and time.time() - t0 < timeout_s:
            time.sleep(1)
        return job
