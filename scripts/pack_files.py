"""Pakuje pliki .docx i/lub .json z podanego folderu do jednego pliku .txt.

Użycie:
    python scripts\\pack_files.py "C:\\sciezka\\do\\folderu"            # docx + json, z podfolderami
    python scripts\\pack_files.py "C:\\folder" --typ docx               # tylko docx
    python scripts\\pack_files.py "C:\\folder" --typ json --bez-podfolderow
    python scripts\\pack_files.py "C:\\folder" --wyjscie wszystko.txt

Wynik (domyślnie _SPAKOWANE.txt) trafia do tego samego folderu. Każdy plik jest oddzielony
wyraźnym nagłówkiem ze ścieżką. Tylko biblioteka standardowa Pythona, bez instalowania czegokolwiek.
"""
from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
LINE = "=" * 100


def docx_text(path: Path) -> str:
    """Tekst z .docx: akapity, tabele (komórki rozdzielone ' | '), tabulatory i podziały linii."""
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
                cells = [" ".join(para(p) for p in tc.iter(f"{W}p")).strip() for tc in row.iter(f"{W}tc")]
                lines.append(" | ".join(cells))
            lines.append("")
    return "\n".join(lines).strip()


def text_file(path: Path) -> str:
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "cp1250"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def json_text(path: Path, pretty: bool) -> str:
    text = text_file(path)
    if pretty:
        try:
            return json.dumps(json.loads(text), indent=2, ensure_ascii=False)
        except json.JSONDecodeError:
            pass  # niepoprawny JSON: wklej jak jest
    return text.strip()


def main() -> int:
    ap = argparse.ArgumentParser(description="Pakuje .docx / .json z folderu do jednego .txt")
    ap.add_argument("sciezka", help="folder z plikami")
    ap.add_argument("--typ", choices=["docx", "json", "oba"], default="oba", help="jakie pliki pakować (domyślnie oba)")
    ap.add_argument("--bez-podfolderow", action="store_true", help="tylko pliki bezpośrednio w folderze")
    ap.add_argument("--wyjscie", default="_SPAKOWANE.txt", help="nazwa pliku wynikowego (w tym samym folderze)")
    ap.add_argument("--ladny-json", action="store_true", help="sformatuj JSON z wcięciami (np. gdy jest w jednej linii)")
    a = ap.parse_args()

    folder = Path(a.sciezka.strip('"')).expanduser().resolve()
    if not folder.is_dir():
        print(f"BŁĄD: {folder} nie jest folderem")
        return 1
    out = folder / a.wyjscie
    exts = {"docx": [".docx"], "json": [".json"], "oba": [".docx", ".json"]}[a.typ]
    walker = folder.glob("*") if a.bez_podfolderow else folder.rglob("*")
    files = sorted((p for p in walker if p.is_file() and p.suffix.lower() in exts
                    and not p.name.startswith("~$") and p.resolve() != out),  # ~$ = plik blokady Worda
                   key=lambda p: str(p.relative_to(folder)).lower())
    if not files:
        print(f"Brak plików {', '.join(exts)} w {folder}")
        return 1

    parts = [f"SPAKOWANE PLIKI z: {folder}", f"Liczba plików: {len(files)}", "", "SPIS:"]
    parts += [f"  {i}. {p.relative_to(folder)}" for i, p in enumerate(files, 1)]
    parts.append("")
    errors = 0
    for i, p in enumerate(files, 1):
        rel = p.relative_to(folder)
        try:
            body = docx_text(p) if p.suffix.lower() == ".docx" else json_text(p, a.ladny_json)
        except (zipfile.BadZipFile, KeyError, ET.ParseError, OSError) as exc:
            body, errors = f"[NIE UDAŁO SIĘ ODCZYTAĆ: {exc}]", errors + 1
        parts += [LINE, f"##### PLIK {i}/{len(files)}: {rel}", LINE, body or "[pusty plik]", "",
                  f"##### KONIEC PLIKU: {rel}", ""]
    out.write_text("\n".join(parts), encoding="utf-8")
    print(f"OK: {len(files)} plików -> {out} ({out.stat().st_size / 1024:.0f} KB)" + (f", błędy: {errors}" if errors else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
