"""Export the executed notebook to HTML and PDF and pack the submission.

Run after the notebook has been executed:
    .venv/bin/python export.py

Writes first_rl_agent.html and first_rl_agent.pdf next to the notebook, then
submission/RL_Assignment_Shreyash_Yadav/ and a .zip of it. The PDF is printed
by headless Google Chrome, with print styles that fit every code line on the
page, wrap long output at spaces and keep figures, tables and headings whole.

The slides, first_rl_agent_slides.pptx, are built by slides/build_slides.js.
Pass --pack-only to repack the submission without exporting again.
"""
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
NB = HERE / "first_rl_agent.ipynb"
HTML = NB.with_suffix(".html")
PDF = NB.with_suffix(".pdf")
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
NAME = "RL_Assignment_Shreyash_Yadav"
SHIP = ["first_rl_agent.pdf", "first_rl_agent.ipynb", "first_rl_agent.html",
        "first_rl_agent_slides.pptx", "README.md", "requirements.txt"]

PRINT_CSS = """<style id="print-fixes">
@page { size: Letter; margin: 14mm 12mm; }
@media print {
  pre { white-space: pre-wrap !important; overflow-wrap: break-word;
        word-break: normal !important; }
  /* Jupyter sets the code size with .cm-editor.cm-s-jupyter .highlight pre,
     so these need more specific selectors to win. At 12px a code line of
     up to 80 characters fits inside the cell. */
  .jp-CodeCell .cm-editor.cm-s-jupyter .highlight pre {
    font-size: 12px; line-height: 1.35; }
  .jp-OutputArea .jp-RenderedText pre { font-size: 12px; }
  img, table { break-inside: avoid; }
  h1, h2, h3 { break-inside: avoid; break-after: avoid; }
}
</style>
"""


def export():
    subprocess.run([sys.executable, "-m", "nbconvert", "--to", "html",
                    str(NB)], check=True)
    html = HTML.read_text(encoding="utf-8")
    if 'id="print-fixes"' not in html:
        html = html.replace("</head>", PRINT_CSS + "</head>", 1)
        HTML.write_text(html, encoding="utf-8")

    with tempfile.TemporaryDirectory() as profile:
        subprocess.run([CHROME, "--headless", "--disable-gpu",
                        "--no-pdf-header-footer", f"--user-data-dir={profile}",
                        "--virtual-time-budget=8000",
                        f"--print-to-pdf={PDF}", HTML.as_uri()],
                       check=True, capture_output=True)
    print(f"wrote {PDF.name} ({PDF.stat().st_size / 1e6:.1f} MB)")


def pack():
    folder = HERE / "submission" / NAME
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    for name in SHIP:
        shutil.copy2(HERE / name, folder / name)
    archive = folder.with_suffix(".zip")
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zf:
        for name in SHIP:
            zf.write(folder / name, f"{NAME}/{name}")
    print(f"wrote {archive.relative_to(HERE)} with {len(SHIP)} files")


def main():
    if "--pack-only" not in sys.argv[1:]:
        export()
    pack()


if __name__ == "__main__":
    main()
