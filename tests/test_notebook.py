"""Verify that the archived notebook was copied without modification."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "SELECTED_original.ipynb"
EXPECTED_SHA256 = "8419f10e4af6a23e6f151680fb5ceb966b8f44a5af864b0a08e93c450a079fa7"
EXPECTED_SIZE = 314_726
EXPECTED_CELLS = 42
EXPECTED_CODE_CELLS = 39
EXPECTED_MARKDOWN_CELLS = 3

# The archived notebook contains cells that were typed as markdown or horizontal
# rules but stored with ``cell_type`` equal to ``code``.  They are preserved
# unchanged and are documented in reports/Notebook_Audit.md.  The indices below
# are the cells that do not parse as Python; the remaining code cells must all
# parse.
KNOWN_NON_PYTHON_CELLS = {12, 19, 22, 27, 28, 29, 30, 31, 34, 36, 38, 39, 41}


def test_notebook_hash_is_unchanged() -> None:
    digest = hashlib.sha256(NOTEBOOK.read_bytes()).hexdigest()
    assert digest == EXPECTED_SHA256
    assert NOTEBOOK.stat().st_size == EXPECTED_SIZE


def test_notebook_structure_and_code_cells_parse() -> None:
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4
    assert len(notebook["cells"]) == EXPECTED_CELLS
    code_cells = [(index, cell) for index, cell in enumerate(notebook["cells"]) if cell["cell_type"] == "code"]
    markdown_cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "markdown"]
    assert len(code_cells) == EXPECTED_CODE_CELLS
    assert len(markdown_cells) == EXPECTED_MARKDOWN_CELLS

    non_python: set[int] = set()
    for index, cell in code_cells:
        source = "".join(cell["source"])
        try:
            ast.parse(source)
        except SyntaxError:
            non_python.add(index)
    assert non_python == KNOWN_NON_PYTHON_CELLS
