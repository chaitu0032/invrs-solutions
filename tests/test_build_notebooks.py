"""Tests of the notebook builder."""

import base64
import io
import json
import re
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import build_notebooks


def test_imported_test_files_are_found_through_other_files(tmp_path):
    (tmp_path / "test_a.py").write_text("import numpy\nfrom test_b import helper\n")
    (tmp_path / "test_b.py").write_text("def f():\n    import test_c\n")
    (tmp_path / "test_c.py").write_text("import test_a\n")
    (tmp_path / "test_unused.py").write_text("")
    names = build_notebooks.with_imports(("test_a.py",), tmp_path)
    assert names == ("test_a.py", "test_b.py", "test_c.py")


@pytest.mark.parametrize("notebook", build_notebooks.ALL, ids=lambda n: n.name)
def test_notebook_holds_the_current_source(notebook):
    path = ROOT / "notebooks" / f"{notebook.name}.ipynb"
    cells = json.loads(path.read_text())["cells"]
    code = "\n".join(c["source"] for c in cells if c["cell_type"] == "code")
    encoded = re.search(r'SOURCE_ZIP = """(.*?)"""', code, re.DOTALL)
    assert encoded is not None
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(encoded[1]))) as archive:
        built = {name: archive.read(name) for name in archive.namelist()}
    with zipfile.ZipFile(io.BytesIO(build_notebooks.source_zip())) as archive:
        assert built == {name: archive.read(name) for name in archive.namelist()}
