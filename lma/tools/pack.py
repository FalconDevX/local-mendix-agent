"""Pack .docx / .json files of a folder into one .txt with clear separators.

Used by the /pack command, the `pack_documents` tool and scripts/pack_files.py. Standard library only.
"""
from __future__ import annotations

import json
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from xml.etree import ElementTree as ET

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
LINE = "=" * 100
DEFAULT_OUTPUT = "_SPAKOWANE.txt"
TYPES = {"docx": (".docx",), "json": (".json",), "both": (".docx", ".json"), "oba": (".docx", ".json")}


def docx_text(path: Path) -> str:
    """Text of a .docx: paragraphs, tables (cells joined with ' | '), tabs and line breaks."""
    with zipfile.ZipFile(path) as z:
        root = ET.fromstring(z.read("word/document.xml"))
    body = root.find(f"{W}body")
    if body is None:
        return ""

    def para(p: ET.Element) -> str:
        out = []
        for el in p.iter():
            if el.tag == f"{W}t" and el.text:
                out.append(el.text)
            elif el.tag == f"{W}tab":
                out.append("\t")
            elif el.tag in (f"{W}br", f"{W}cr"):
                out.append("\n")
        return "".join(out)

    lines: list[str] = []
    for block in body:
        if block.tag == f"{W}p":
            lines.append(para(block))
        elif block.tag == f"{W}tbl":
            for row in block.iter(f"{W}tr"):
                lines.append(" | ".join(" ".join(para(p) for p in tc.iter(f"{W}p")).strip() for tc in row.iter(f"{W}tc")))
            lines.append("")
    return "\n".join(lines).strip()


def read_text(path: Path) -> str:
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "cp1250"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def json_text(path: Path, pretty: bool = False) -> str:
    text = read_text(path)
    if pretty:
        try:
            return json.dumps(json.loads(text), indent=2, ensure_ascii=False)
        except json.JSONDecodeError:
            pass  # invalid JSON is packed as it is
    return text.strip()


@dataclass
class Packed:
    folder: Path
    output: Path
    files: list[Path]
    text: str
    errors: list[str] = field(default_factory=list)

    def summary(self) -> str:
        names = ", ".join(str(p.relative_to(self.folder)) for p in self.files[:30]) + (f" ... (+{len(self.files) - 30})" if len(self.files) > 30 else "")
        err = f"\nUnreadable ({len(self.errors)}): " + "; ".join(self.errors[:10]) if self.errors else ""
        return f"{len(self.files)} files packed into {self.output} ({len(self.text) // 1024} KB): {names}{err}"


def pack(folder: Path, types: str = "both", recursive: bool = True, output: str = DEFAULT_OUTPUT, pretty_json: bool = False) -> Packed:
    """Build the packed text (does not write it)."""
    folder = folder.expanduser().resolve()
    if not folder.is_dir():
        raise NotADirectoryError(f"{folder} is not a folder")
    if types not in TYPES:
        raise ValueError(f"types must be one of: docx, json, both (got {types!r})")
    exts = TYPES[types]
    out = (folder / output).resolve()
    walker = folder.rglob("*") if recursive else folder.glob("*")
    files = sorted((p for p in walker if p.is_file() and p.suffix.lower() in exts
                    and not p.name.startswith("~$") and p.resolve() != out),  # ~$ = Word lock file
                   key=lambda p: str(p.relative_to(folder)).lower())
    if not files:
        raise FileNotFoundError(f"no {', '.join(exts)} files in {folder}" + ("" if recursive else " (subfolders not searched)"))
    parts = [f"SPAKOWANE PLIKI z: {folder}", f"Liczba plików: {len(files)}", "", "SPIS:"]
    parts += [f"  {i}. {p.relative_to(folder)}" for i, p in enumerate(files, 1)]
    parts.append("")
    errors: list[str] = []
    for i, p in enumerate(files, 1):
        rel = p.relative_to(folder)
        try:
            body = docx_text(p) if p.suffix.lower() == ".docx" else json_text(p, pretty_json)
        except (zipfile.BadZipFile, KeyError, ET.ParseError, OSError) as exc:
            body = f"[NIE UDAŁO SIĘ ODCZYTAĆ: {exc}]"
            errors.append(f"{rel}: {exc}")
        parts += [LINE, f"##### PLIK {i}/{len(files)}: {rel}", LINE, body or "[pusty plik]", "", f"##### KONIEC PLIKU: {rel}", ""]
    return Packed(folder, out, files, "\n".join(parts), errors)
