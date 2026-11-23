"""concat_files / save_tree tools and the offline Mendix model export (synthetic .mpr, v1 and v2 layout)."""
from __future__ import annotations

import json
import sqlite3
import struct
import uuid
from pathlib import Path
from typing import Any

import pytest

from lma.core.state import AppState
from lma.project.mendix_model import EXPORT_DIR, bson_decode, export_model
from lma.tools.toolbox import Toolbox


# ---- a minimal BSON encoder, only for building test fixtures --------------------
class Bin(bytes):
    pass


def _el(key: str, v: Any) -> bytes:
    k = key.encode() + b"\x00"
    if isinstance(v, bool):
        return b"\x08" + k + (b"\x01" if v else b"\x00")
    if isinstance(v, int):
        return b"\x10" + k + struct.pack("<i", v)
    if isinstance(v, float):
        return b"\x01" + k + struct.pack("<d", v)
    if isinstance(v, str):
        s = v.encode() + b"\x00"
        return b"\x02" + k + struct.pack("<i", len(s)) + s
    if isinstance(v, Bin):
        return b"\x05" + k + struct.pack("<i", len(v)) + b"\x03" + bytes(v)
    if isinstance(v, dict):
        return b"\x03" + k + enc(v)
    if isinstance(v, list):
        return b"\x04" + k + enc({str(i): x for i, x in enumerate(v)})
    if v is None:
        return b"\x0a" + k
    raise TypeError(type(v))


def enc(d: dict[str, Any]) -> bytes:
    body = b"".join(_el(k, v) for k, v in d.items()) + b"\x00"
    return struct.pack("<i", len(body) + 4) + body


def gid() -> uuid.UUID:
    return uuid.uuid4()


def b(u: uuid.UUID) -> Bin:
    return Bin(u.bytes_le)


def build_units() -> list[tuple[uuid.UUID, uuid.UUID | None, str, dict[str, Any]]]:
    project, module, folder, dm, mf, sub, page, enum = (gid() for _ in range(8))
    customer, order = gid(), gid()
    entity = lambda i, name, attrs, gen=None: {  # noqa: E731
        "$ID": b(i), "$Type": "DomainModels$EntityImpl", "Name": name,
        "MaybeGeneralization": ({"$Type": "DomainModels$Generalization", "Generalization": gen} if gen
                                else {"$Type": "DomainModels$NoGeneralization", "Persistable": True}),
        "Attributes": [3] + [{"$ID": b(gid()), "$Type": "DomainModels$Attribute", "Name": n, "NewType": {"$Type": f"DomainModels${t}AttributeType"}}
                             for n, t in attrs]}
    return [
        (project, None, "", {"$ID": b(project), "$Type": "Projects$Project"}),
        (module, project, "Modules", {"$ID": b(module), "$Type": "Projects$ModuleImpl", "Name": "Sales"}),
        (folder, module, "Folders", {"$ID": b(folder), "$Type": "Projects$Folder", "Name": "Orders"}),
        (dm, module, "DomainModel", {"$ID": b(dm), "$Type": "DomainModels$DomainModel",
                                     "Entities": [3, entity(customer, "Customer", [("Name", "String"), ("Age", "Integer")]),
                                                  entity(order, "Order", [("Total", "Decimal")], "System.FileDocument")],
                                     "Associations": [3, {"$ID": b(gid()), "$Type": "DomainModels$Association", "Name": "Order_Customer",
                                                          "ParentPointer": b(order), "ChildPointer": b(customer), "Type": "Reference", "Owner": "Default"}]}),
        (enum, module, "Documents", {"$ID": b(enum), "$Type": "Enumerations$Enumeration", "Name": "Status",
                                     "Values": [2, {"$Type": "Enumerations$EnumerationValue", "Name": "Open"},
                                                {"$Type": "Enumerations$EnumerationValue", "Name": "Closed"}]}),
        (mf, folder, "Documents", {"$ID": b(mf), "$Type": "Microflows$Microflow", "Name": "ACT_CreateOrder",
                                   "ObjectCollection": {"$Type": "Microflows$MicroflowObjectCollection", "Objects": [3,
                                       {"$Type": "Microflows$ActionActivity", "Action": {"$Type": "Microflows$CreateObjectAction", "Entity": "Sales.Order"}},
                                       {"$Type": "Microflows$ActionActivity", "Action": {"$Type": "Microflows$MicroflowCallAction",
                                        "MicroflowCall": {"$Type": "Microflows$MicroflowCall", "Microflow": "Sales.SUB_Validate"}}}]}}),
        (sub, folder, "Documents", {"$ID": b(sub), "$Type": "Microflows$Microflow", "Name": "SUB_Validate"}),
        (page, module, "Documents", {"$ID": b(page), "$Type": "Forms$Page", "Name": "Order_Overview",
                                     "Widgets": [3, {"$Type": "Forms$DataGrid", "Entity": "Sales.Order", "OnClick": "Sales.ACT_CreateOrder"}]}),
    ]


def make_mpr(root: Path, v2: bool) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    mpr = root / "Shop.mpr"
    con = sqlite3.connect(mpr)
    con.execute("CREATE TABLE Unit (UnitID BLOB, ContainerID BLOB, ContainmentName TEXT, TreeConflict INT, ContentsHash TEXT"
                + ("" if v2 else ", Contents BLOB") + ")")
    for uid, cid, containment, doc in build_units():
        row = [uid.bytes_le, cid.bytes_le if cid else None, containment, 0, ""]
        if v2:
            s = str(uid)
            path = root / "mprcontents" / s[:2] / s[2:4] / f"{s}.mxunit"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(enc(doc))
        else:
            row.append(enc(doc))
        con.execute(f"INSERT INTO Unit VALUES ({','.join('?' * len(row))})", row)
    con.commit()
    con.close()
    return mpr


def test_bson_roundtrip():
    u = gid()
    doc = bson_decode(enc({"a": 1, "s": "zażółć", "f": 1.5, "t": True, "n": None, "id": b(u), "l": [3, {"x": "y"}]}))
    assert doc == {"a": 1, "s": "zażółć", "f": 1.5, "t": True, "n": None, "id": str(u), "l": [3, {"x": "y"}]}


@pytest.mark.parametrize("v2", [False, True])
def test_mendix_export_builtin(tmp_path: Path, v2: bool):
    root = tmp_path / "app"
    mpr = make_mpr(root, v2)
    res = export_model(root, mpr, use_mx=False)
    out = root / EXPORT_DIR
    assert res.modules == 1 and res.kinds["Microflow"] == 2 and res.kinds["Page"] == 1
    assert (out / ".gitignore").read_text() == "*\n"
    md = (out / "modules" / "Sales.md").read_text(encoding="utf-8")
    assert "**Customer**: Name: String, Age: Integer" in md
    assert "**Order** extends System.FileDocument: Total: Decimal" in md
    assert "Order_Customer: Sales.Order -> Sales.Customer" in md
    assert "values Open, Closed" in md
    assert "ACT_CreateOrder [Orders]: actions CreateObjectAction, MicroflowCallAction; calls Sales.SUB_Validate" in md
    assert "Order_Overview: uses Sales.ACT_CreateOrder, Sales.Order" in md
    assert "[Sales](modules/Sales.md) | 2 | 2 | 0 | 1 |" in (out / "MODEL.md").read_text(encoding="utf-8")
    page = json.loads((out / "json" / "Sales" / "Order_Overview.Page.json").read_text(encoding="utf-8"))
    assert page["Widgets"][0]["Entity"] == "Sales.Order"  # list marker dropped
    # a second export replaces the first; a foreign folder of the same name is never deleted
    export_model(root, mpr, use_mx=False)
    (out / "EXPORTED_BY_LOCAL_MENDIX_AGENT").unlink()
    with pytest.raises(RuntimeError):
        export_model(root, mpr, use_mx=False)


@pytest.fixture
def toolbox(settings, sample_repo: Path):
    st = AppState(settings, emit=lambda k, p: None)
    st.open_project(sample_repo, persist=False)
    yield Toolbox(st), st
    st.llm.shutdown()
    st.memory.close()
    if st.index:
        st.index.close()


async def test_concat_files_and_save_tree(toolbox):
    tb, st = toolbox
    msg = await tb.concat_files({"patterns": "**/*.py", "output": "all_code.txt", "include_tree": True})
    assert "STAGED" in msg and "Combined 6 files" in msg
    text = st.workspace.pending["all_code.txt"].new
    assert "==================== shop/orders/pricing.py ====================" in text
    assert "def order_total" in text and "node_modules" not in text and "app.ts" not in text
    # several patterns, a sub folder as base
    await tb.concat_files({"patterns": "*.ts, *.md", "output": "web.txt", "path": "web"})
    assert "export class Cart" in st.workspace.pending["web.txt"].new and "# Shop" not in st.workspace.pending["web.txt"].new
    msg = await tb.save_tree({"output": "structure.txt"})
    tree_text = st.workspace.pending["structure.txt"].new
    assert "pricing.py" in tree_text and "node_modules" not in tree_text
    # large staged files are shortened in the review, not in /diff
    short = st.workspace.diff(max_lines=40)
    assert "more diff lines; /diff all_code.txt" in short
    assert len(st.workspace.diff("all_code.txt").splitlines()) > 40


def make_docx(path: Path, paragraphs: list[str], table: list[list[str]] | None = None) -> None:
    import zipfile
    ns = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
    p = "".join(f"<w:p><w:r><w:t>{t}</w:t></w:r></w:p>" for t in paragraphs)
    tbl = ""
    if table:
        rows = "".join("<w:tr>" + "".join(f"<w:tc><w:p><w:r><w:t>{c}</w:t></w:r></w:p></w:tc>" for c in r) + "</w:tr>" for r in table)
        tbl = f"<w:tbl>{rows}</w:tbl>"
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("word/document.xml", f"<w:document {ns}><w:body>{p}{tbl}</w:body></w:document>")


async def test_pack_documents_tool(toolbox):
    tb, st = toolbox
    docs = st.workspace.root / "docs"
    make_docx(docs / "spec.docx", ["Zażółć gęślą jaźń"], [["A1", "B1"]])
    (docs / "sub").mkdir()
    (docs / "sub" / "data.json").write_text('{"a": [1, 2]}', encoding="utf-8")
    (docs / "~$spec.docx").write_bytes(b"lock")
    (docs / "broken.docx").write_text("not a zip")
    msg = await tb.pack_documents({"path": "docs", "pretty_json": True})
    assert "STAGED" in msg and "3 files packed" in msg and "broken.docx" in msg
    text = st.workspace.pending["docs/_SPAKOWANE.txt"].new
    assert "##### PLIK 2/3: spec.docx" in text and "Zażółć gęślą jaźń\nA1 | B1" in text
    assert '"a": [\n    1,' in text and "~$" not in text and "NIE UDAŁO SIĘ ODCZYTAĆ" in text
    with pytest.raises(FileNotFoundError, match="subfolders not searched"):
        await tb.pack_documents({"path": "docs", "types": "json", "recursive": False})
    out = await tb.execute("pack_documents", {"path": "C:/Windows"})  # outside the project: refused with a hint
    assert not out.ok and "/add-dir" in out.text
