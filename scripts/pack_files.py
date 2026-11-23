"""Pakuje pliki .docx i/lub .json z podanego folderu do jednego pliku .txt (bez uruchamiania agenta).

Użycie:
    pack.bat "C:\\sciezka\\do\\folderu"                 # docx + json, z podfolderami
    pack.bat "C:\\folder" --typ docx                    # tylko docx
    pack.bat "C:\\folder" --typ json --bez-podfolderow --ladny-json
    pack.bat "C:\\folder" --wyjscie wszystko.txt

To samo w konsoli agenta: /pack "C:\\folder" [docx|json] [--flat] [--pretty]
Wynik (domyślnie _SPAKOWANE.txt) trafia do tego samego folderu.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lma.tools.pack import DEFAULT_OUTPUT, pack  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="Pakuje .docx / .json z folderu do jednego .txt")
    ap.add_argument("sciezka", help="folder z plikami")
    ap.add_argument("--typ", choices=["docx", "json", "oba"], default="oba", help="jakie pliki pakować (domyślnie oba)")
    ap.add_argument("--bez-podfolderow", action="store_true", help="tylko pliki bezpośrednio w folderze")
    ap.add_argument("--wyjscie", default=DEFAULT_OUTPUT, help="nazwa pliku wynikowego (w tym samym folderze)")
    ap.add_argument("--ladny-json", action="store_true", help="sformatuj JSON z wcięciami")
    a = ap.parse_args()
    try:
        res = pack(Path(a.sciezka.strip('"')), a.typ, not a.bez_podfolderow, a.wyjscie, a.ladny_json)
    except (OSError, ValueError) as exc:
        print(f"BŁĄD: {exc}")
        return 1
    res.output.write_text(res.text, encoding="utf-8")
    print(f"OK: {len(res.files)} plików -> {res.output} ({res.output.stat().st_size / 1024:.0f} KB)"
          + (f", błędy: {len(res.errors)}" if res.errors else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
