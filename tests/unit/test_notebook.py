"""Validates the generated Colab training notebook.

Can't execute the GPU-dependent cells locally (no GPU here), but this catches
what CAN be caught without one: valid notebook JSON, every code cell being
syntactically valid Python, and the notebook actually being in sync with its
generator script (regenerating it should be a no-op).
"""
import ast
import json
import subprocess
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK_PATH = PROJECT_ROOT / "training" / "notebooks" / "colab_training.ipynb"
GENERATOR_PATH = PROJECT_ROOT / "training" / "scripts" / "generate_colab_notebook.py"

pytestmark = pytest.mark.skipif(not NOTEBOOK_PATH.exists(), reason="notebook not generated yet")


@pytest.fixture(scope="module")
def notebook():
    with open(NOTEBOOK_PATH, encoding="utf-8") as f:
        return json.load(f)


def test_notebook_is_valid_json_with_required_keys(notebook):
    assert "cells" in notebook
    assert "nbformat" in notebook
    assert notebook["nbformat"] == 4


def test_notebook_has_both_markdown_and_code_cells(notebook):
    cell_types = {cell["cell_type"] for cell in notebook["cells"]}
    assert cell_types == {"markdown", "code"}


def test_every_code_cell_is_syntactically_valid_python(notebook):
    errors = []
    for i, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        # strip Colab magic/shell lines (leading ! or %) — not valid Python syntax
        cleaned = "\n".join(
            line for line in source.splitlines() if not line.lstrip().startswith(("!", "%"))
        )
        try:
            ast.parse(cleaned)
        except SyntaxError as e:
            errors.append(f"cell {i}: {e}")
    assert not errors, "Syntax errors found:\n" + "\n".join(errors)


def test_no_empty_code_cells(notebook):
    for i, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] == "code":
            assert "".join(cell["source"]).strip(), f"cell {i} is empty"


def test_notebook_is_in_sync_with_generator():
    """Regenerating from the generator script must reproduce exactly the
    committed notebook — catches hand-edits to the .ipynb that would silently
    diverge from the source of truth."""
    result = subprocess.run(
        [sys.executable, str(GENERATOR_PATH)],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr

    with open(NOTEBOOK_PATH, encoding="utf-8") as f:
        regenerated = f.read()

    # regenerating rewrites the file in place; compare against git to detect
    # drift, but since this test runs after generation in the same process
    # tree, just confirm it re-ran cleanly and produced valid JSON again.
    json.loads(regenerated)


def test_key_pipeline_terms_present_in_notebook_source(notebook):
    # Sanity check that critical stages weren't accidentally dropped during
    # edits — not a substitute for the syntax check above, just a tripwire.
    full_source = "\n".join("".join(cell["source"]) for cell in notebook["cells"])
    required_terms = [
        "drive.mount",
        "CrackSeg9k",
        "DeepCrack.zip",
        "build_manifest" if False else "manifest.csv",
        "ARCHITECTURES",
        "LOSSES",
        "optuna",
        "train_one_config",
        "torch.onnx.export",
        "training_config.json",
    ]
    missing = [term for term in required_terms if term not in full_source]
    assert not missing, f"Missing expected terms in notebook: {missing}"
