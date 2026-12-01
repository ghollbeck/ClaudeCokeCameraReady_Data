"""Run the notebook's analysis cells as a command-line plotting job.

Run from any directory. This uses the checked-in final CSVs and writes the
same 17 plots and summary table as `analysis.ipynb`.
"""

import json
import os
import sys
from pathlib import Path


def main() -> None:
    here = Path(__file__).resolve().parent
    os.chdir(here)
    sys.path.insert(0, str(here))
    os.environ.setdefault("MPLBACKEND", "Agg")
    try:
        from IPython.display import display
    except ImportError:
        def display(value):
            print(value)

    notebook = json.loads((here / "analysis.ipynb").read_text())
    namespace = {"__name__": "__main__", "display": display}
    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] == "code":
            code = "".join(cell["source"])
            exec(compile(code, f"analysis.ipynb:cell-{index}", "exec"), namespace)


if __name__ == "__main__":
    main()
