"""Export the Mendix app model (.mpr) to readable JSON + Markdown summaries.

Model documents (domain models, microflows, pages, ...) are stored in binary units: BSON blobs in the
`Unit` table of the .mpr SQLite file (MPR v1) or in `mprcontents/**/*.mxunit` files (MPR v2). They
are read-only here: this module never writes the model, it produces a snapshot that the agent can
read, grep and search with its normal file tools.

Two sources, best first:
1. `mx dump-mpr` - the official command-line tool next to studiopro.exe (Studio Pro 10.4+).
2. a built-in reader (sqlite3 + a small BSON decoder) for when mx.exe is not available or fails.

The output goes to `<project>/.mendix-model/`, which carries its own `.gitignore` so it never ends
up in version control.
"""
from __future__ import annotations

import base64
import datetime as dt
import json
import os
import re
import shutil
import sqlite3
import struct
import subprocess
import sys
import tempfile
import time
import uuid
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

EXPORT_DIR = ".mendix-model"
MARKER = "EXPORTED_BY_LOCAL_MENDIX_AGENT"


# ---- BSON -----------------------------------------------------------------
class BsonError(ValueError):
    pass


def _id(raw: bytes) -> str:
    """Mendix ids are .NET GUIDs stored as 16-byte binaries."""
    return str(uuid.UUID(bytes_le=raw)) if len(raw) == 16 else base64.b64encode(raw).decode("ascii")


def bson_decode(data: bytes) -> dict[str, Any]:
    doc, end = _doc(data, 0)
    if end != len(data):
        raise BsonError(f"trailing bytes after document ({len(data) - end})")
    return doc


def _cstring(data: bytes, pos: int) -> tuple[str, int]:
    end = data.index(b"\x00", pos)
    return data[pos:end].decode("utf-8", "replace"), end + 1


def _doc(data: bytes, pos: int, as_list: bool = False) -> tuple[Any, int]:
    if pos + 4 > len(data):
        raise BsonError("truncated document")
    (size,) = struct.unpack_from("<i", data, pos)
    end = pos + size
    if size < 5 or end > len(data) or data[end - 1] != 0:
        raise BsonError("bad document length")
    pos += 4
    out: dict[str, Any] = {}
    while pos < end - 1:
        kind = data[pos]
        key, pos = _cstring(data, pos + 1)
        if kind == 0x01:
            (val,) = struct.unpack_from("<d", data, pos); pos += 8
        elif kind in (0x02, 0x0D, 0x0E):  # string, js code, symbol
            (n,) = struct.unpack_from("<i", data, pos)
            val = data[pos + 4:pos + 3 + n].decode("utf-8", "replace"); pos += 4 + n
        elif kind == 0x03:
            val, pos = _doc(data, pos)
        elif kind == 0x04:
            val, pos = _doc(data, pos, as_list=True)
        elif kind == 0x05:
            (n,) = struct.unpack_from("<i", data, pos)
            val = _id(data[pos + 5:pos + 5 + n]); pos += 5 + n
        elif kind == 0x07:
            val = data[pos:pos + 12].hex(); pos += 12
        elif kind == 0x08:
            val = data[pos] != 0; pos += 1
        elif kind == 0x09:
            (ms,) = struct.unpack_from("<q", data, pos); pos += 8
            try:
                val = (dt.datetime(1970, 1, 1, tzinfo=dt.timezone.utc) + dt.timedelta(milliseconds=ms)).isoformat()
            except OverflowError:
                val = ms
        elif kind in (0x0A, 0x06, 0xFF, 0x7F):  # null, undefined, min/max key
            val = None
        elif kind == 0x0B:
            pattern, pos = _cstring(data, pos)
            _, pos = _cstring(data, pos)
            val = pattern
        elif kind == 0x10:
            (val,) = struct.unpack_from("<i", data, pos); pos += 4
        elif kind in (0x11, 0x12):
            (val,) = struct.unpack_from("<q", data, pos); pos += 8
        elif kind == 0x13:
            val = data[pos:pos + 16].hex(); pos += 16
        else:
            raise BsonError(f"unsupported BSON type 0x{kind:02x} at key {key!r}")
        out[key] = val
    if as_list:
        return list(out.values()), end
    return out, end


def clean(value: Any) -> Any:
    """Mendix stores lists as [<list kind marker>, item, item, ...]; drop the marker."""
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, list):
        items = value
        if items and isinstance(items[0], int) and not isinstance(items[0], bool) and all(isinstance(x, dict) for x in items[1:]):
            items = items[1:]
        return [clean(v) for v in items]
    return value


# ---- reading units ----------------------------------------------------------
def read_units_builtin(mpr: Path) -> list[dict[str, Any]]:
    """Units with `$ID`, `$Type`, `$ContainerID` and their content, straight from the .mpr / .mxunit files."""
    tmp = Path(tempfile.mkdtemp(prefix="lma-mpr-"))
    try:
        copy = tmp / mpr.name  # Studio Pro may have the file open; work on a copy
        shutil.copy2(mpr, copy)
        for suffix in ("-wal", "-shm"):
            if (side := mpr.with_name(mpr.name + suffix)).exists():
                shutil.copy2(side, tmp / (mpr.name + suffix))
        con = sqlite3.connect(copy)
        try:
            cols = {r[1].lower(): r[1] for r in con.execute("PRAGMA table_info(Unit)")}
            if "unitid" not in cols:
                raise BsonError(f"{mpr.name} has no Unit table; is it a Mendix project file?")
            want = [cols["unitid"], cols.get("containerid"), cols.get("containmentname"), cols.get("contents")]
            sql = "SELECT " + ", ".join(c or "NULL" for c in want) + " FROM Unit"
            rows = con.execute(sql).fetchall()
        finally:
            con.close()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    files: dict[str, Path] = {}
    contents_dir = mpr.parent / "mprcontents"
    if contents_dir.is_dir():
        files = {p.stem.lower(): p for p in contents_dir.rglob("*.mxunit")}

    units: list[dict[str, Any]] = []
    for unit_id, container_id, containment, contents in rows:
        uid = _id(bytes(unit_id)) if isinstance(unit_id, (bytes, memoryview)) else str(unit_id)
        blob = bytes(contents) if contents else None
        if blob is None and files:  # MPR v2: the content lives in its own file
            raw = bytes(unit_id) if isinstance(unit_id, (bytes, memoryview)) else b""
            names = [uid] + ([str(uuid.UUID(bytes=raw))] if len(raw) == 16 else [])
            path = next((files[n] for n in names if n in files), None)
            blob = path.read_bytes() if path else None
        if not blob:
            continue
        try:
            doc = clean(bson_decode(blob))
        except (BsonError, struct.error, ValueError) as exc:
            doc = {"$Type": "Unreadable", "$Error": str(exc)}
        doc["$ID"] = uid
        if container_id is not None:
            doc["$ContainerID"] = _id(bytes(container_id)) if isinstance(container_id, (bytes, memoryview)) else str(container_id)
        if containment:
            doc.setdefault("$ContainerProperty", containment)
        units.append(doc)
    return units


def find_mx() -> Path | None:
    """mx.exe of a running Studio Pro, LMA_MX, or the newest installed Studio Pro."""
    if env := os.environ.get("LMA_MX"):
        return Path(env) if Path(env).is_file() else None
    try:
        from lma.mcpx.mendix import find_studio_pro
        for proc in find_studio_pro():
            cand = Path(proc.exe).parent / "mx.exe"
            if proc.exe and cand.is_file():
                return cand
    except Exception:  # noqa: BLE001 - discovery is best effort
        pass
    found = []
    for base in (os.environ.get("ProgramFiles", r"C:\Program Files"), os.path.expandvars(r"%LOCALAPPDATA%\Programs")):
        for mx in Path(base, "Mendix").glob("*/modeler/mx.exe"):
            m = re.match(r"(\d+)\.(\d+)\.(\d+)", mx.parent.parent.name)
            if m:
                found.append((tuple(int(x) for x in m.groups()), mx))
    return max(found)[1] if found else None


def read_units_mx(mx: Path, mpr: Path, timeout: int = 900) -> list[dict[str, Any]]:
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    with tempfile.TemporaryFile() as out:
        p = subprocess.run([str(mx), "dump-mpr", "--exclude-system-module", str(mpr)], stdout=out, stderr=subprocess.PIPE,
                           timeout=timeout, creationflags=flags)
        out.seek(0)
        raw = out.read()
    if p.returncode != 0:
        reasons = {1: "incorrect project file", 2: "unit type does not exist", 3: "unknown error during export",
                   4: "the .mpr is from a Studio Pro version this mx.exe cannot open"}
        err = p.stderr.decode("utf-8", "replace").strip()[-400:]
        raise RuntimeError(f"mx dump-mpr exit code {p.returncode} ({reasons.get(p.returncode, 'error')}) {err}".strip())
    text = raw.decode("utf-8-sig", "replace")
    start = text.find("{")  # tolerate a banner line before the JSON
    data = json.loads(text[start:] if start > 0 else text)
    units = data.get("units") if isinstance(data, dict) else data
    if not isinstance(units, list):
        raise RuntimeError("mx dump-mpr output has no 'units' list")
    return units


# ---- model helpers ------------------------------------------------------------
def g(d: Any, *keys: str, default: Any = None) -> Any:
    """Field lookup that works for both mx dump-mpr (camelCase) and raw BSON (PascalCase) units."""
    if not isinstance(d, dict):
        return default
    for k in keys:
        for cand in (k, k[:1].upper() + k[1:], k[:1].lower() + k[1:]):
            if cand in d and d[cand] not in (None, ""):
                return d[cand]
    return default


def kind_of(d: Any) -> str:
    t = d.get("$Type", "") if isinstance(d, dict) else ""
    k = t.split("$")[-1]
    return k[:-4] if k.endswith("Impl") else k


def walk(value: Any):  # noqa: ANN201
    if isinstance(value, dict):
        yield value
        for v in value.values():
            yield from walk(v)
    elif isinstance(value, list):
        for v in value:
            yield from walk(v)


def strings(value: Any):  # noqa: ANN201
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for k, v in value.items():
            if not k.startswith("$"):
                yield from strings(v)
    elif isinstance(value, list):
        for v in value:
            yield from strings(v)


def safe_name(name: str) -> str:
    return re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).strip(" .") or "_"


@dataclass
class Doc:
    unit: dict[str, Any]
    kind: str
    name: str
    module: str
    folder: str  # path inside the module, "" for the module root

    @property
    def qualified(self) -> str:
        return f"{self.module}.{self.name}" if self.module else self.name


@dataclass
class Model:
    source: str
    docs: list[Doc] = field(default_factory=list)
    modules: list[str] = field(default_factory=list)
    entity_names: dict[str, str] = field(default_factory=dict)  # entity id -> qualified name


CONTAINERS = {"Project", "Module", "Folder", "ProjectConversion"}


def build_model(units: list[dict[str, Any]], source: str) -> Model:
    by_id = {u.get("$ID"): u for u in units if u.get("$ID")}
    model = Model(source)

    def location(u: dict[str, Any]) -> tuple[str, str]:
        parts, module, seen = [], "", set()
        cur = by_id.get(u.get("$ContainerID"))
        while cur is not None and cur.get("$ID") not in seen:
            seen.add(cur.get("$ID"))
            k = kind_of(cur)
            if k == "Module":
                module = g(cur, "name", default="")
                break
            if k == "Folder":
                parts.append(g(cur, "name", default=""))
            cur = by_id.get(cur.get("$ContainerID"))
        return module, "/".join(reversed(parts))

    for u in units:
        k = kind_of(u)
        if k == "Module":
            model.modules.append(g(u, "name", default="?"))
        if k in CONTAINERS:
            continue
        module, folder = location(u)
        name = g(u, "name", default="") or ("DomainModel" if k == "DomainModel" else k)
        model.docs.append(Doc(u, k, name, module, folder))
        if k == "DomainModel":
            for e in g(u, "entities", default=[]) or []:
                if isinstance(e, dict) and e.get("$ID"):
                    model.entity_names[e["$ID"]] = f"{module}.{g(e, 'name', default='?')}"
    model.modules.sort(key=str.lower)
    return model


def attr_type(a: dict[str, Any]) -> str:
    t = g(a, "type", "newType", "attributeType")
    if isinstance(t, dict):
        k = kind_of(t).replace("AttributeType", "")
        if k == "Enumeration" and (enum := g(t, "enumeration")):
            return f"Enumeration({enum})"
        if k == "String" and (length := g(t, "length")):
            return f"String({length})"
        return k or "?"
    return str(t) if t else "?"


def entity_line(e: dict[str, Any], model: Model) -> str:
    attrs = [f"{g(a, 'name', default='?')}: {attr_type(a)}" for a in g(e, "attributes", default=[]) or [] if isinstance(a, dict)]
    gen_obj = g(e, "generalization", "maybeGeneralization")
    gen = gen_obj if isinstance(gen_obj, str) else g(gen_obj, "generalization")
    extra = f" extends {gen}" if isinstance(gen, str) else ""
    if isinstance(gen_obj, dict) and g(gen_obj, "persistable") is False:
        extra += " (non-persistable)"
    return f"- **{g(e, 'name', default='?')}**{extra}: " + (", ".join(attrs) if attrs else "no attributes")


def assoc_line(a: dict[str, Any], model: Model, module: str) -> str:
    def ref(*keys: str) -> str:
        v = g(a, *keys)
        if isinstance(v, str):
            return model.entity_names.get(v, v)
        return "?"
    parent = ref("parent", "parentPointer", "parentEntity")
    child = ref("child", "childPointer", "childEntity")
    typ = g(a, "type", default="")
    owner = g(a, "owner", default="")
    meta = ", ".join(str(x) for x in (typ, f"owner {owner}" if owner else "") if x)
    return f"- {g(a, 'name', default='?')}: {parent} -> {child}" + (f" ({meta})" if meta else "")


def references(doc: Doc, known: set[str]) -> list[str]:
    own = doc.qualified
    found = {s for s in strings(doc.unit) if s in known and s != own}
    return sorted(found)


def flow_summary(doc: Doc) -> str:
    actions: Counter[str] = Counter()
    params, calls = [], set()
    for d in walk(doc.unit):
        k = kind_of(d)
        if k in ("ActionActivity",):
            act = g(d, "action")
            actions[kind_of(act) or "Action"] += 1
        elif k.endswith("ParameterObject") or k == "MicroflowParameter":
            ptype = g(d, "variableType", "type")
            params.append(f"{g(d, 'name', default='?')}: {kind_of(ptype) if isinstance(ptype, dict) else ptype or '?'}"
                          + (f"({g(ptype, 'entity')})" if isinstance(ptype, dict) and g(ptype, "entity") else ""))
        elif k in ("MicroflowCall", "NanoflowCall") and isinstance(m := g(d, "microflow", "nanoflow"), str):
            calls.add(m)
    bits = []
    if params:
        bits.append("params " + ", ".join(params))
    if actions:
        bits.append("actions " + ", ".join(f"{a} x{n}" if n > 1 else a for a, n in actions.most_common()))
    if calls:
        bits.append("calls " + ", ".join(sorted(calls)))
    return "; ".join(bits)


DOC_ORDER = ["DomainModel", "Enumeration", "Microflow", "Nanoflow", "Rule", "Page", "Snippet", "Layout",
             "JavaAction", "JavaScriptAction", "ScheduledEvent", "Constant", "ImportMapping", "ExportMapping"]


def module_markdown(model: Model, module: str, docs: list[Doc], known: set[str]) -> str:
    out = [f"# Module {module}", ""]
    for doc in (d for d in docs if d.kind == "DomainModel"):
        ents = [e for e in g(doc.unit, "entities", default=[]) or [] if isinstance(e, dict)]
        assocs = [a for key in ("associations", "crossAssociations") for a in g(doc.unit, key, default=[]) or [] if isinstance(a, dict)]
        out += [f"## Domain model ({len(ents)} entities, {len(assocs)} associations)", ""]
        out += [entity_line(e, model) for e in ents] or ["(no entities)"]
        if assocs:
            out += ["", "Associations:"] + [assoc_line(a, model, module) for a in assocs]
        out.append("")
    groups: dict[str, list[Doc]] = defaultdict(list)
    for d in docs:
        if d.kind != "DomainModel":
            groups[d.kind].append(d)
    for kind in sorted(groups, key=lambda k: (DOC_ORDER.index(k) if k in DOC_ORDER else 99, k)):
        out += [f"## {kind} ({len(groups[kind])})", ""]
        for d in sorted(groups[kind], key=lambda x: (x.folder.lower(), x.name.lower())):
            where = f" [{d.folder}]" if d.folder else ""
            detail = ""
            if kind == "Enumeration":
                vals = [g(v, "name", default="?") for v in g(d.unit, "values", default=[]) or [] if isinstance(v, dict)]
                detail = "values " + ", ".join(vals)
            elif kind in ("Microflow", "Nanoflow", "Rule"):
                detail = flow_summary(d)
            if kind not in ("Microflow", "Nanoflow", "Rule") and (refs := references(d, known)):
                detail = (detail + "; " if detail else "") + "uses " + ", ".join(refs[:25]) + (" ..." if len(refs) > 25 else "")
            out.append(f"- {d.name}{where}" + (f": {detail}" if detail else ""))
        out.append("")
    return "\n".join(out)


# ---- export ---------------------------------------------------------------------
@dataclass
class ExportResult:
    out_dir: Path
    source: str
    modules: int
    documents: int
    kinds: Counter
    notes: list[str]

    def summary(self) -> str:
        top = ", ".join(f"{k} {n}" for k, n in self.kinds.most_common(10))
        return (f"Exported the Mendix model ({self.source}) to {self.out_dir.as_posix()}: {self.modules} modules, "
                f"{self.documents} documents ({top}). Start with {EXPORT_DIR}/MODEL.md, then {EXPORT_DIR}/modules/<Module>.md; "
                f"full JSON per document in {EXPORT_DIR}/json/<Module>/. This is a read-only snapshot: changes go through Studio Pro."
                + ("".join(f"\nNote: {n}" for n in self.notes)))


def export_model(root: Path, mpr: Path, use_mx: bool = True) -> ExportResult:
    notes: list[str] = []
    units, source = None, ""
    mx = find_mx() if use_mx else None
    if mx is not None:
        try:
            units, source = read_units_mx(mx, mpr), f"official mx dump-mpr, {mx}"
        except Exception as exc:  # noqa: BLE001 - fall back to the built-in reader
            notes.append(f"mx dump-mpr failed ({exc}); used the built-in reader instead")
    elif use_mx:
        notes.append("mx.exe (Studio Pro 10.4+) not found; used the built-in reader (set LMA_MX to point at mx.exe)")
    if units is None:
        units, source = read_units_builtin(mpr), "built-in .mpr reader"
    model = build_model(units, source)

    out = root / EXPORT_DIR
    if out.exists():
        if not (out / MARKER).exists():
            raise RuntimeError(f"{out} exists and was not created by this tool; move it away first")
        shutil.rmtree(out)
    (out / "json").mkdir(parents=True)
    (out / "modules").mkdir()
    (out / ".gitignore").write_text("*\n", encoding="utf-8")
    (out / MARKER).write_text(f"{time.strftime('%Y-%m-%d %H:%M:%S')}\n{source}\n", encoding="utf-8")

    known = {d.qualified for d in model.docs if d.module} | set(model.entity_names.values())
    by_module: dict[str, list[Doc]] = defaultdict(list)
    used: set[str] = set()
    for d in model.docs:
        by_module[d.module or "_project"].append(d)
        base = out / "json" / safe_name(d.module or "_project") / f"{safe_name(d.name)}.{d.kind}"
        path, n = base.with_suffix(base.suffix + ".json"), 2
        while path.as_posix().lower() in used:
            path, n = base.with_name(f"{base.name}_{n}.json"), n + 1
        used.add(path.as_posix().lower())
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(d.unit, indent=1, ensure_ascii=False, default=str), encoding="utf-8")

    for module, docs in by_module.items():
        (out / "modules" / f"{safe_name(module)}.md").write_text(module_markdown(model, module, docs, known), encoding="utf-8")

    kinds = Counter(d.kind for d in model.docs)
    index = [f"# Mendix model of {mpr.name}", "",
             f"Exported {time.strftime('%Y-%m-%d %H:%M')} from {source}. Read-only snapshot; re-export after changes in Studio Pro.", "",
             "| Module | Entities | Microflows | Nanoflows | Pages | Other |", "|---|---|---|---|---|---|"]
    for module in sorted(by_module, key=str.lower):
        c = Counter(d.kind for d in by_module[module])
        ents = sum(len(g(d.unit, "entities", default=[]) or []) for d in by_module[module] if d.kind == "DomainModel")
        other = sum(c.values()) - c["Microflow"] - c["Nanoflow"] - c["Page"] - c["DomainModel"]
        index.append(f"| [{module}](modules/{safe_name(module)}.md) | {ents} | {c['Microflow']} | {c['Nanoflow']} | {c['Page']} | {other} |")
    index += ["", "Document types: " + ", ".join(f"{k} {n}" for k, n in kinds.most_common()), "",
              "Files: `modules/<Module>.md` (entities with attributes, associations, microflow actions, page references), "
              "`json/<Module>/<Name>.<Type>.json` (complete document)."]
    if notes:
        index += [""] + [f"Note: {n}" for n in notes]
    (out / "MODEL.md").write_text("\n".join(index) + "\n", encoding="utf-8")
    return ExportResult(out, source, len(by_module), len(model.docs), kinds, notes)
