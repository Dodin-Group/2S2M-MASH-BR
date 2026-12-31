"""Typeset the approximation routes directly from the TikZ diagram."""
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory


def render():
    here = Path(__file__).resolve().parent
    root = Path(os.getenv("MASH_BR_RUN_ROOT", here.parent))
    out = root / "output/paper/figures"
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as tmp:
        subprocess.run(["pdflatex", "-halt-on-error", "-interaction=nonstopmode",
                        str(here / "fig2.tex")], cwd=tmp, check=True)
        (Path(tmp) / "fig2.pdf").replace(out / "fig2.pdf")
    subprocess.run(["pdftoppm", "-r", "450", "-singlefile", "-png",
                    str(out / "fig2.pdf"), str(out / "fig2")], check=True)


if __name__ == "__main__":
    render()
