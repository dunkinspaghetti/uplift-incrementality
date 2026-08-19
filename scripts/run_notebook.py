"""Helper to execute notebooks programmatically with full output capture."""

import sys
import os
import nbformat
from nbconvert.preprocessors import ExecutePreprocessor


def execute_notebook(notebook_path: str, timeout: int = 600):
    print(f"Executing {notebook_path}...")
    with open(notebook_path, "r", encoding="utf-8") as f:
        nb = nbformat.read(f, as_version=4)

    ep = ExecutePreprocessor(timeout=timeout, kernel_name="python3")
    # Run within notebook's directory so relative paths work
    notebook_dir = os.path.dirname(os.path.abspath(notebook_path))
    ep.preprocess(nb, {"metadata": {"path": notebook_dir}})

    with open(notebook_path, "w", encoding="utf-8") as f:
        nbformat.write(nb, f)

    print(f"Executed and saved {notebook_path} successfully.")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python run_notebook.py <path_to_notebook>")
        sys.exit(1)
    execute_notebook(sys.argv[1])
