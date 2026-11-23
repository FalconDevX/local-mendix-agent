"""Tool registry and executor.

Every tool call from the model goes through `Toolbox.execute`: argument validation, permission
check, timeout, truncation and a ledger entry describing what actually happened.
"""
from __future__ import annotations

import asyncio
import base64
import fnmatch
import json
import re
import subprocess
import sys
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from lma.core.state import AppState, LedgerEntry, current_agent
from lma.core.roles import ROLES
from lma.editing.editor import Change, EditError, validate
from lma.project.scanner import classify, scan, tree
from lma.tools import git
from lma.tools.image import SCREENSHOT_PROMPT, load_bytes, load_image
from lma.tools.pack import DEFAULT_OUTPUT, docx_text, pack, read_text

Handler = Callable[[dict[str, Any]], Awaitable[str]]


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]
    risk: str  # read | stage | write | exec
    handler: Handler
    activity: str = "EXECUTING TOOL"
    timeout: float | None = None  # None = agent.tool_timeout_s

    def schema(self) -> dict[str, Any]:
        return {"type": "function", "function": {"name": self.name, "description": self.description, "parameters": self.parameters}}


@dataclass
class Outcome:
    ok: bool
    text: str


def obj(props: dict[str, Any], required: list[str] | None = None) -> dict[str, Any]:
    return {"type": "object", "properties": props, "required": required or []}


S = {"type": "string"}
I = {"type": "integer"}  # noqa: E741
B = {"type": "boolean"}


def summarize_args(args: dict[str, Any], limit: int = 90) -> str:
    parts = []
    for k, v in args.items():
        text = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
        text = text.replace("\n", "\\n")
        if len(text) > 40:  # of a path the end matters, of anything else the beginning
            text = "..." + text[-44:] if k in ("path", "source", "destination") else text[:40] + "..."
        parts.append(f"{k}={text}")
    out = ", ".join(parts)
    return out[:limit] + ("..." if len(out) > limit else "")


class Toolbox:
    def __init__(self, state: AppState) -> None:
        self.s = state
        self.tools: dict[str, ToolSpec] = {}
        self._register_builtin()

    # ---- registry ------------------------------------------------------
    def add(self, name: str, description: str, parameters: dict[str, Any], risk: str, handler: Handler,
            activity: str = "EXECUTING TOOL", timeout: float | None = None) -> None:
        self.tools[name] = ToolSpec(name, description, parameters, risk, handler, activity, timeout)

    def refresh_mcp(self) -> None:
        """(Re)build MCP tool entries from what the connected servers actually report."""
        for name in [n for n in self.tools if n.startswith("mcp__")]:
            del self.tools[name]
        for info in self.s.mcp.all_tools():
            if info.policy == "deny":
                continue
            full = f"mcp__{re.sub(r'[^A-Za-z0-9_-]', '_', info.server)}__{info.name}"
            label = "CALLING MAIA MCP" if info.server == "mendix" else f"CALLING MCP {info.server}"

            async def handler(args: dict[str, Any], _info=info) -> str:
                return await self._call_mcp(_info.server, _info.name, args)

            schema = dict(info.input_schema)
            schema.setdefault("type", "object")
            schema.setdefault("properties", {})
            self.add(full, (info.description or info.name)[:1000], schema, "read" if info.policy == "read" else "write", handler, label)

    def schemas(self, mode: str, sub: bool = False) -> list[dict[str, Any]]:
        read_only = mode in ("ask", "plan", "review", "vision")
        out = []
        for t in self.tools.values():
            if read_only and t.risk != "read":
                continue
            if t.name == "delegate" and (sub or read_only or not self.s.settings.agent.multi_agent):
                continue  # sub-agents never spawn agents themselves
            if t.name == "update_plan" and sub:
                continue  # the plan belongs to the lead agent
            if t.name == "run_command" and not self.s.settings.agent.allow_shell:
                continue
            if t.name == "mcp_read_resource":
                listing = self._resource_listing()
                if not listing:
                    continue  # no connected server exposes resources: do not invite guessed server names
                sch = t.schema()
                sch["function"]["description"] = f"{t.description} Available (server: uri): {listing}"
                out.append(sch)
                continue
            if self.s.workspace is None and not (t.name.startswith("mcp__") or t.name in ("remember", "recall", "update_plan", "mcp_read_resource")):
                continue
            if mode == "mendix" and t.name in ("run_command", "git_commit"):
                continue
            out.append(t.schema())
        return out

    # ---- execution -----------------------------------------------------
    async def execute(self, name: str, args: dict[str, Any]) -> Outcome:
        spec = self.tools.get(name)
        if spec is None:
            close = ", ".join(sorted(self.tools)[:40])
            return self._record(name, args, False, 0, f"unknown tool {name!r}. Available tools: {close}", "read")
        missing = [r for r in spec.parameters.get("required", []) if r not in args]
        if missing:
            return self._record(name, args, False, 0, f"missing required argument(s): {', '.join(missing)}", spec.risk)
        decision = await self.s.permissions.check(name, spec.risk, summarize_args(args, 200))
        if not decision.allowed:
            return self._record(name, args, False, 0, f"NOT EXECUTED - permission denied: {decision.reason}", spec.risk)
        self.s.emit("tool_call", (name, summarize_args(args), spec.activity))
        t0 = time.perf_counter()
        timeout = spec.timeout or self.s.settings.agent.tool_timeout_s
        try:
            text = await asyncio.wait_for(spec.handler(args), timeout)
            ok = True
        except asyncio.TimeoutError:
            ok, text = False, f"tool timed out after {timeout:.0f}s"
        except (EditError, FileNotFoundError, PermissionError, ValueError, KeyError, OSError) as exc:
            ok, text = False, f"{type(exc).__name__}: {exc}"
        except ToolFailure as exc:
            ok, text = False, str(exc)
        except Exception as exc:  # noqa: BLE001 - a tool must never crash the agent loop
            ok, text = False, f"{type(exc).__name__}: {exc}"
        return self._record(name, args, ok, time.perf_counter() - t0, text, spec.risk)

    def _record(self, name: str, args: dict[str, Any], ok: bool, seconds: float, text: str, risk: str) -> Outcome:
        limit = self.s.settings.agent.tool_result_chars
        shown = text if len(text) <= limit else text[:limit] + f"\n... [truncated {len(text) - limit} of {len(text)} chars; narrow the request]"
        entry = LedgerEntry(name, summarize_args(args), ok, seconds, text[:300], risk, agent=current_agent.get(),
                            lines=text.count("\n") + 1)
        self.s.ledger.append(entry)
        self.s.emit("tool_result", entry)
        return Outcome(ok, shown if ok else "ERROR: " + shown)

    # ---- MCP -----------------------------------------------------------
    async def _call_mcp(self, server: str, tool: str, args: dict[str, Any]) -> str:
        res = await self.s.mcp.get(server).call_tool(tool, args)
        text = res.text
        if res.images:
            if self.s.llm.model_id("vision"):
                self.s.emit("activity", ("THINKING", f"analysing {len(res.images)} image(s) returned by {tool}"))
                imgs = [load_bytes(base64.b64decode(b64), f"{tool}-{i}").data for i, (_, b64) in enumerate(res.images)]
                text += "\n[vision model description of returned image(s)]\n" + await self.s.llm.describe_images(SCREENSHOT_PROMPT, imgs)
            else:
                text += f"\n[{len(res.images)} image(s) returned but no local vision model is installed to read them]"
        if not res.ok:
            raise ToolFailure(res.error or text or "MCP tool reported an error")
        return text or "(tool returned no content)"

    # ---- built-in tools ------------------------------------------------
    def _ws(self):  # noqa: ANN202
        if self.s.workspace is None:
            raise ToolFailure("no project is open; the user must run /open <folder> first")
        return self.s.workspace

    def _register_builtin(self) -> None:
        a = self.add
        a("list_dir", "List files and folders of the project as a tree.", obj({"path": S, "depth": I}), "read", self.list_dir, "READING PROJECT")
        a("read_file", "Read a text file with line numbers. Use start_line/end_line for large files (max 400 lines per call).",
          obj({"path": S, "start_line": I, "end_line": I}, ["path"]), "read", self.read_file, "READING PROJECT")
        a("file_info", "Size, type, modification time and line count of a file.", obj({"path": S}, ["path"]), "read", self.file_info, "READING PROJECT")
        a("grep", "Regex search in file contents. Optional glob filters file paths (e.g. '*.py').",
          obj({"pattern": S, "glob": S, "max_results": I}, ["pattern"]), "read", self.grep, "SEARCHING FILES")
        a("search_code", "Semantic + keyword search over the indexed project. Best for 'where is X implemented' questions.",
          obj({"query": S, "limit": I}, ["query"]), "read", self.search_code, "SEARCHING FILES")
        a("find_symbol", "Find where a class/function/type is defined.", obj({"name": S}, ["name"]), "read", self.find_symbol, "SEARCHING FILES")
        a("file_dependencies", "What a file imports and which project files import it.", obj({"path": S}, ["path"]), "read", self.file_dependencies, "SEARCHING FILES")
        a("project_overview", "File statistics, most-imported files, Mendix project facts and the stored project summary.", obj({}), "read", self.project_overview, "READING PROJECT")
        a("write_file", "Create or fully overwrite a text file. The change is STAGED and shown to the user as a diff; it is written to disk only after approval.",
          obj({"path": S, "content": S}, ["path", "content"]), "stage", self.write_file, "EDITING")
        a("edit_file", "Replace an exact text fragment in a file (staged). old_text must match the file exactly and be unique unless replace_all is true.",
          obj({"path": S, "old_text": S, "new_text": S, "replace_all": B}, ["path", "old_text", "new_text"]), "stage", self.edit_file, "EDITING")
        a("concat_files", "Combine many project files into ONE text file (e.g. all *.py into code.txt), done by the tool itself: "
          "you do NOT read the files first. patterns: glob(s) separated by commas, e.g. '**/*.py' or 'src/**/*.ts, *.md'. "
          "Each file gets a header with its path; include_tree adds the folder structure at the top. The output is staged.",
          obj({"patterns": S, "output": S, "path": S, "include_tree": B}, ["patterns", "output"]), "stage", self.concat_files, "EDITING")
        a("save_tree", "Write the folder/file structure of the project (or of `path`) into a text file. Staged like write_file.",
          obj({"output": S, "path": S, "depth": I}, ["output"]), "stage", self.save_tree, "EDITING")
        a("mendix_export_model", "Export the Mendix app model of the open project (.mpr: domain model, microflows, pages, "
          "enumerations...) into readable files in .mendix-model/ (MODEL.md, modules/<Module>.md, json/). Works offline, "
          "without the Studio Pro MCP server. Afterwards read .mendix-model/MODEL.md or grep there.",
          obj({}), "read", self.mendix_export_model, "READING PROJECT", timeout=1200)
        a("pack_documents", "Pack all Word (.docx) and/or .json files of a folder into ONE .txt saved in that folder "
          "(default name _SPAKOWANE.txt), each file under a clear header. The tool extracts the text itself; do not read the "
          "files first. types: docx, json or both. recursive: include subfolders (default true). The output is staged.",
          obj({"path": S, "types": {"type": "string", "enum": ["docx", "json", "both"]}, "output": S, "recursive": B, "pretty_json": B}, ["path"]),
          "stage", self.pack_documents, "EDITING")
        a("delete_file", "Stage deletion of a file.", obj({"path": S}, ["path"]), "stage", self.delete_file, "EDITING")
        a("rename_file", "Stage moving/renaming a file.", obj({"source": S, "destination": S}, ["source", "destination"]), "stage", self.rename_file, "EDITING")
        a("create_dir", "Create a directory inside the project.", obj({"path": S}, ["path"]), "write", self.create_dir, "EDITING")
        a("git_status", "Git branch and changed files.", obj({}), "read", self.git_status, "READING PROJECT")
        a("git_diff", "Git diff of the working tree (optionally one path).", obj({"path": S}), "read", self.git_diff, "READING PROJECT")
        a("git_log", "Recent commits.", obj({"count": I}), "read", self.git_log, "READING PROJECT")
        a("git_commit", "Commit all applied changes with a message (needs user approval).", obj({"message": S}, ["message"]), "exec", self.git_commit)
        a("run_command", "Run a shell command in the project root (needs user approval every time). Use for tests/builds.",
          obj({"command": S, "timeout_s": I}, ["command"]), "exec", self.run_command)
        a("analyze_image", "Let the local vision model look at an image file (screenshot) of the project and answer a question about it.",
          obj({"path": S, "question": S}, ["path"]), "read", self.analyze_image, "THINKING")
        a("remember", "Save an important fact, decision or convention to persistent memory. scope: project or global.",
          obj({"text": S, "kind": S, "scope": {"type": "string", "enum": ["project", "global"]}}, ["text"]), "read", self.remember)
        a("recall", "Search persistent memory (earlier sessions, decisions, project facts).", obj({"query": S}, ["query"]), "read", self.recall)
        a("update_plan", "Update the status of a plan step. status: in_progress, done, failed or skipped.",
          obj({"step": I, "status": {"type": "string", "enum": ["in_progress", "done", "failed", "skipped"]}, "note": S}, ["step", "status"]), "read", self.update_plan, "PLANNING")
        a("delegate", "Hand a self-contained sub-task to a sub-agent that works with its own fresh context and returns a "
          "written report. Use it to explore large areas of the project, to implement an independent part, or to get a "
          "review. Several delegate calls in one message run in parallel. The sub-agent knows nothing about this "
          "conversation: put every needed detail (goal, files, constraints) into `task`. "
          "Roles: " + "; ".join(f"{name} = {role.summary}" for name, role in ROLES.items()) + ".",
          obj({"role": {"type": "string", "enum": list(ROLES)}, "task": S}, ["role", "task"]), "read", self.delegate, "THINKING", timeout=3600)
        a("mcp_read_resource", "Read a resource exposed by a connected MCP server.", obj({"server": S, "uri": S}, ["server", "uri"]), "read", self.mcp_read_resource)

    # filesystem ---------------------------------------------------------
    async def list_dir(self, args: dict[str, Any]) -> str:
        ws = self._ws()
        target = ws.resolve(args.get("path") or ".")
        if not target.is_dir():
            raise ToolFailure(f"{args.get('path')} is not a directory")
        depth = int(args.get("depth") or 2)
        out = tree(target, self.s.settings.index.ignore_dirs, max_depth=depth)
        if target == ws.root:  # the additional folders are part of the workspace too
            for extra in ws.extra:
                out += f"\n\n[additional context folder {extra.as_posix()}]\n" + tree(extra, self.s.settings.index.ignore_dirs, max_depth=depth, max_entries=80)
        return out

    async def read_file(self, args: dict[str, Any]) -> str:
        ws = self._ws()
        try:
            text = ws.read(args["path"])
        except EditError as exc:
            if "does not exist" not in str(exc) and "outside" not in str(exc):
                raise
            raise ToolFailure(f"{exc}{self._did_you_mean(args['path'])}") from exc
        lines = text.splitlines()
        start = max(1, int(args.get("start_line") or 1))
        end = min(len(lines), int(args.get("end_line") or start + 399), start + 399)
        body = "\n".join(f"{i:>5}| {lines[i - 1]}" for i in range(start, end + 1))
        staged = " (showing STAGED, not yet applied content)" if ws.rel(args["path"]) in ws.pending else ""
        more = f"\n... file has {len(lines)} lines; call again with start_line={end + 1}" if end < len(lines) else ""
        return f"{ws.rel(args['path'])} lines {start}-{end} of {len(lines)}{staged}\n{body}{more}"

    def _did_you_mean(self, path: str) -> str:
        """Files with the same name elsewhere in the context: small models often get a folder wrong."""
        name = Path(str(path).replace("\\", "/")).name.lower()
        if not name:
            return ""
        ws, found = self._ws(), []
        for root in ws.roots:
            for f in scan(root, self.s.settings.index.ignore_dirs):
                if f.path.name.lower() == name:
                    found.append(ws.rel(f.path))
                    if len(found) >= 5:
                        break
        return f". Did you mean: {', '.join(found)}" if found else ". No file with that name exists in the project; use list_dir or grep."

    async def file_info(self, args: dict[str, Any]) -> str:
        ws = self._ws()
        p = ws.resolve(args["path"])
        if not p.exists():
            raise ToolFailure(f"{args['path']} does not exist")
        st = p.stat()
        kind = "directory" if p.is_dir() else classify(p)
        info = f"{ws.rel(p)}: {kind}, {st.st_size} bytes, modified {time.strftime('%Y-%m-%d %H:%M', time.localtime(st.st_mtime))}"
        if p.is_file() and kind not in ("binary", "image") and not kind.startswith("mendix") and st.st_size < 5_000_000:
            info += f", {len(ws.read(p).splitlines())} lines"
        return info

    async def grep(self, args: dict[str, Any]) -> str:
        ws = self._ws()
        try:
            rx = re.compile(args["pattern"], re.I)
        except re.error as exc:
            raise ToolFailure(f"invalid regex: {exc}") from exc
        glob, limit = args.get("glob"), int(args.get("max_results") or 40)
        hits: list[str] = []
        for root in ws.roots:
            for f in scan(root, self.s.settings.index.ignore_dirs):
                if not f.is_text or f.size > self.s.settings.index.max_file_bytes:
                    continue
                if glob and not (fnmatch.fnmatch(f.rel, glob) or fnmatch.fnmatch(Path(f.rel).name, glob)):
                    continue
                shown = ws.rel(f.path)  # project-relative, or absolute inside an additional folder
                try:
                    content = ws.read(f.path)
                except EditError:
                    continue
                for n, line in enumerate(content.splitlines(), 1):
                    if rx.search(line):
                        hits.append(f"{shown}:{n}: {line.strip()[:200]}")
                        if len(hits) >= limit:
                            return "\n".join(hits) + f"\n... stopped at {limit} matches"
        return "\n".join(hits) if hits else "no matches"

    async def search_code(self, args: dict[str, Any]) -> str:
        self._index()
        hits = await self.s.search(args["query"], int(args.get("limit") or 6))
        if not hits:
            return "no results (try grep with a regex, or other keywords)"
        embedded = any(idx.counts()["embedded"] for _, idx, _ in self.s.indexes())
        mode = "hybrid (keyword + embeddings)" if embedded and self.s.embedder else "keyword only (no embedding model installed)"
        parts = [f"search mode: {mode}"]
        for h in hits:
            snippet = "\n".join(h.text.splitlines()[:25])
            parts.append(f"--- {h.path}:{h.start}-{h.end} [{h.source}]\n{snippet}")
        return "\n".join(parts)

    def _index(self):  # noqa: ANN202
        self._ws()
        idx = self.s.index
        if idx is None or not self.s.indexed():
            raise ToolFailure("the project is not indexed yet; ask the user to run /index (grep and read_file still work)")
        return idx

    async def find_symbol(self, args: dict[str, Any]) -> str:
        self._index()
        rows = self.s.find_symbol(args["name"])
        return "\n".join(f"{kind} {name} - {path}:{line}" for name, kind, path, line in rows) or "symbol not found in the index"

    async def file_dependencies(self, args: dict[str, Any]) -> str:
        idx = self._index()
        rel = self._ws().rel(args["path"])
        deps = idx.dependencies(rel)
        users = idx.dependents(rel)
        imports = "\n".join(f"  {t}" + (f"  -> {r}" if r else "  (external)") for t, r in deps) or "  none found"
        return f"{rel} imports:\n{imports}\nimported by:\n" + ("\n".join("  " + u for u in users) or "  no project file")

    async def project_overview(self, args: dict[str, Any]) -> str:
        ws = self._ws()
        parts = [f"Project root: {ws.root}"]
        if ws.extra:
            parts.append("Additional context folders: " + ", ".join(p.as_posix() for p in ws.extra))
        if self.s.index and self.s.index.counts()["files"]:
            parts.append(self.s.index.overview())
        else:
            parts.append("(not indexed yet)")
        if self.s.mendix_project:
            parts.append(self.s.mendix_project.summary())
        if g := git.summary(ws.root):
            parts.append(f"Git: {g}")
        if summary := self.s.memory.get_kind("project_summary"):
            parts.append("Stored project summary:\n" + summary)
        parts.append(tree(ws.root, self.s.settings.index.ignore_dirs, max_depth=2, max_entries=80))
        return "\n".join(parts)

    # editing ------------------------------------------------------------
    def _staged(self, ch: Change) -> str:
        if ch.old == ch.new:
            return f"no change: {ch.rel} already has this content"
        old_n, new_n = len((ch.old or "").splitlines()), len((ch.new or "").splitlines())
        msg = f"STAGED {ch.kind} {ch.rel} ({old_n} -> {new_n} lines). Not written to disk until the user approves."
        if ch.new is not None:
            err = validate(ch.rel, ch.new)
            self.s.emit("activity", ("VALIDATING", f"{ch.rel}: {'syntax OK' if err is None else err}"))
            msg += f" Syntax check: {'OK' if err is None else 'FAILED - ' + err + ' - fix it with another edit.'}"
        return msg

    async def write_file(self, args: dict[str, Any]) -> str:
        return self._staged(self._ws().stage_write(args["path"], args["content"]))

    async def edit_file(self, args: dict[str, Any]) -> str:
        return self._staged(self._ws().stage_edit(args["path"], args["old_text"], args["new_text"], bool(args.get("replace_all"))))

    CONCAT_LIMIT = 20_000_000

    async def concat_files(self, args: dict[str, Any]) -> str:
        ws = self._ws()
        base = ws.resolve(args.get("path") or ".")
        if not base.is_dir():
            raise ToolFailure(f"{args.get('path')} is not a directory")
        raw = args["patterns"]
        items = raw if isinstance(raw, list) else re.split(r"[,;\n]", str(raw))
        pats = [str(p).strip().replace("\\", "/") for p in items if str(p).strip()]
        if not pats:
            raise ToolFailure("patterns is empty; give e.g. '**/*.py'")
        out_rel = ws.rel(args["output"])
        picked, skipped, total = [], [], 0
        for f in scan(base, self.s.settings.index.ignore_dirs):
            rel_base = f.path.relative_to(base).as_posix()
            if ws.rel(f.path) == out_rel:
                continue
            # '**/*.py' should also match top-level files, and a bare '*.py' should match at any depth
            if not any(fnmatch.fnmatch(rel_base, p) or (p.startswith("**/") and fnmatch.fnmatch(rel_base, p[3:]))
                       or ("/" not in p and fnmatch.fnmatch(f.path.name, p)) for p in pats):
                continue
            if f.path.suffix.lower() == ".docx":
                try:
                    text = docx_text(f.path)
                except Exception as exc:  # noqa: BLE001 - a broken document is skipped, not fatal
                    skipped.append(f"{rel_base} (unreadable docx: {exc})")
                    continue
            elif not f.is_text and f.kind != "text":
                skipped.append(f"{rel_base} (binary)")
                continue
            else:
                text = read_text(f.path)
            total += len(text)
            if total > self.CONCAT_LIMIT:
                raise ToolFailure(f"the result would exceed {self.CONCAT_LIMIT // 1_000_000} MB; use narrower patterns")
            picked.append((rel_base, text))
        if not picked:
            raise ToolFailure(f"no text files match {pats} under {ws.rel(base) or '.'}" + (f" (skipped: {', '.join(skipped[:5])})" if skipped else ""))
        parts = [f"# {len(picked)} files from {base.as_posix()} matching {', '.join(pats)}\n"]
        if args.get("include_tree"):
            parts.append("## Structure\n" + "\n".join(f"  {r}" for r, _ in picked) + "\n")
        for rel_base, text in picked:
            parts.append(f"{'=' * 20} {rel_base} {'=' * 20}\n{text.rstrip()}\n")
        msg = self._staged(self._ws().stage_write(out_rel, "\n".join(parts)))
        listing = ", ".join(r for r, _ in picked[:40]) + (f" ... (+{len(picked) - 40})" if len(picked) > 40 else "")
        return f"{msg}\nCombined {len(picked)} files ({total} chars): {listing}" + (f"\nSkipped: {', '.join(skipped[:10])}" if skipped else "")

    async def save_tree(self, args: dict[str, Any]) -> str:
        ws = self._ws()
        target = ws.resolve(args.get("path") or ".")
        if not target.is_dir():
            raise ToolFailure(f"{args.get('path')} is not a directory")
        text = tree(target, self.s.settings.index.ignore_dirs, max_depth=int(args.get("depth") or 20), max_entries=20000)
        return self._staged(ws.stage_write(args["output"], text + "\n")) + f"\n{text.count(chr(10)) + 1} lines"

    async def pack_documents(self, args: dict[str, Any]) -> str:
        ws = self._ws()
        try:
            folder = ws.resolve(args["path"])
        except EditError as exc:
            raise ToolFailure(f"{exc}. The user can add the folder with /add-dir <folder>, or pack it directly with /pack <folder>.") from exc
        res = await asyncio.to_thread(pack, folder, args.get("types") or "both", args.get("recursive", True) is not False,
                                      args.get("output") or DEFAULT_OUTPUT, bool(args.get("pretty_json")))
        return self._staged(ws.stage_write(res.output, res.text)) + "\n" + res.summary()

    async def mendix_export_model(self, args: dict[str, Any]) -> str:
        from lma.project.mendix_model import export_model
        ws = self._ws()
        mp = self.s.mendix_project
        if mp is None:
            raise ToolFailure(f"no .mpr file in {ws.root}; this is not a Mendix project folder")
        result = await asyncio.to_thread(export_model, ws.root, mp.mpr)
        return result.summary()

    async def delete_file(self, args: dict[str, Any]) -> str:
        return self._staged(self._ws().stage_delete(args["path"]))

    async def rename_file(self, args: dict[str, Any]) -> str:
        new, old = self._ws().stage_rename(args["source"], args["destination"])
        return f"STAGED rename {old.rel} -> {new.rel}. Not written to disk until the user approves."

    async def create_dir(self, args: dict[str, Any]) -> str:
        p = self._ws().resolve(args["path"])
        p.mkdir(parents=True, exist_ok=True)
        return f"directory {self._ws().rel(p)} exists now"

    # git / shell --------------------------------------------------------
    async def git_status(self, args: dict[str, Any]) -> str:
        ok, out = git.run_git(self._ws().root, "status", "--short", "--branch")
        if not ok:
            raise ToolFailure(out)
        return out or "clean working tree"

    async def git_diff(self, args: dict[str, Any]) -> str:
        cmd = ["diff", "--stat", "--patch"] + (["--", self._ws().rel(args["path"])] if args.get("path") else [])
        ok, out = git.run_git(self._ws().root, *cmd)
        if not ok:
            raise ToolFailure(out)
        return out or "no unstaged changes"

    async def git_log(self, args: dict[str, Any]) -> str:
        ok, out = git.run_git(self._ws().root, "log", f"-{int(args.get('count') or 10)}", "--pretty=format:%h %ad %an: %s", "--date=short")
        if not ok:
            raise ToolFailure(out)
        return out

    async def git_commit(self, args: dict[str, Any]) -> str:
        ws = self._ws()
        if ws.pending:
            raise ToolFailure("there are staged edits that are not applied yet; they must be applied (/apply) before committing")
        ok, out = git.run_git(ws.root, "add", "-A")
        if ok:
            ok, out = git.run_git(ws.root, "commit", "-m", args["message"])
        if not ok:
            raise ToolFailure(out)
        return out

    async def run_command(self, args: dict[str, Any]) -> str:
        ws = self._ws()
        if not self.s.settings.agent.allow_shell:
            raise ToolFailure("shell commands are disabled (agent.allow_shell is false)")
        timeout = min(int(args.get("timeout_s") or 60), self.s.settings.agent.tool_timeout_s - 5)
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0

        def run() -> tuple[int, str]:
            try:
                p = subprocess.run(args["command"], shell=True, cwd=ws.root, capture_output=True, text=True,
                                   encoding="utf-8", errors="replace", timeout=timeout, creationflags=flags)
                return p.returncode, (p.stdout + ("\n[stderr]\n" + p.stderr if p.stderr.strip() else "")).strip()
            except subprocess.TimeoutExpired:
                return -1, f"command timed out after {timeout}s"

        code, out = await asyncio.to_thread(run)
        text = f"exit code {code}\n{out}"
        if code != 0:
            raise ToolFailure(text)
        return text

    # vision / memory / plan ----------------------------------------------
    async def analyze_image(self, args: dict[str, Any]) -> str:
        img = load_image(self._ws().resolve(args["path"]))
        question = args.get("question") or ""
        prompt = SCREENSHOT_PROMPT + (f"\nThe user asks: {question}" if question else "")
        return f"[{img.meta()}]\n" + await self.s.llm.describe_images(prompt, [img.data])

    async def remember(self, args: dict[str, Any]) -> str:
        mid = await self.s.memory.remember(args["text"], args.get("kind") or "note", args.get("scope") or "project", self.s.embedder)
        return f"saved memory #{mid}"

    async def recall(self, args: dict[str, Any]) -> str:
        hits = await self.s.memory.search(args["query"], self.s.embedder)
        return "\n".join(f"#{m.id} [{m.scope}/{m.kind}] {m.text}" for m in hits) or "nothing relevant in memory"

    async def update_plan(self, args: dict[str, Any]) -> str:
        i = int(args["step"]) - 1
        if not 0 <= i < len(self.s.plan):
            raise ToolFailure(f"plan has {len(self.s.plan)} steps; step numbers start at 1")
        self.s.plan[i].status, self.s.plan[i].note = args["status"], args.get("note") or ""
        self.s.emit("plan", self.s.plan)
        return f"step {i + 1} marked {args['status']}"

    async def delegate(self, args: dict[str, Any]) -> str:
        from lma.core.team import run_subagent  # late import: team builds on the agent, which builds on this module

        if args["role"] not in ROLES:
            raise ToolFailure(f"unknown role {args['role']!r}; roles: {', '.join(ROLES)}")
        res = await run_subagent(self.s, self, args["role"], args["task"])
        if res.stopped == "error":
            raise ToolFailure(f"sub-agent failed: {res.error}")
        note = "" if res.stopped == "completed" else f"\n[sub-agent stopped early: {res.stopped}]"
        return (res.text or "(the sub-agent returned no text)") + note

    def _resource_listing(self) -> str:
        conns = [c for c in self.s.mcp.connections.values() if c.connected and c.resources]
        return "; ".join(f"{c.name}: {', '.join(str(r.uri) for r in c.resources[:20])}" for c in conns)

    async def mcp_read_resource(self, args: dict[str, Any]) -> str:
        wanted = str(args["server"]).strip().lower()
        connected = {n.lower(): c for n, c in self.s.mcp.connections.items() if c.connected}
        if wanted in ("maia", "studio pro", "studiopro", "mendix-studio-pro"):
            wanted = "mendix"
        conn = connected.get(wanted)
        if conn is None:
            if not connected:
                raise ToolFailure("no MCP server is connected (Maia is off). Tell the user to start Studio Pro 11.10+ "
                                  "with the MCP server enabled and run /mendix connect; do not retry this tool.")
            raise ToolFailure(f"unknown MCP server {args['server']!r}. Available (server: uri): {self._resource_listing() or 'none'}")
        return await conn.read_resource(args["uri"])


class ToolFailure(RuntimeError):
    """A tool ran (or was refused) and failed in an expected way."""
