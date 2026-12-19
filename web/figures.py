"""One XeLaTeX pass for the original drawings, without rasterizing a page."""

from pathlib import Path
import re
import subprocess

BUILD = Path(".web-build")
ASSETS = Path("site/assets")
VISUAL = re.compile(r"\\begin\{visual\}(.*?)\\end\{visual\}", re.S)


def draw(sources):
    BUILD.mkdir(exist_ok=True)
    ASSETS.mkdir(parents=True, exist_ok=True)
    pages = []
    for key, tex in sources.items():
        for i, figure in enumerate(VISUAL.findall(tex), 1):
            prefix = ""
            if key == "01" and i == 1:
                prefix = tex[
                    tex.index(r"\def\milestones") : tex.index(r"\begin{visual}")
                ]
            pages.append((f"{key}-{i}", prefix + figure.split(r"\caption")[0]))
    for name in ("objectives", "branches", "efficiency"):
        tex = Path(name + ".tex").read_text()
        diagram = tex[
            tex.index(r"\begin{companionmap}") : tex.index(r"\end{companionmap}")
        ]
        pages.append(
            (
                name,
                r"\begin{minipage}{\linewidth}"
                + diagram
                + r"\end{companionmap}\end{minipage}",
            )
        )
    preamble = r"""\documentclass[11pt,oneside,openany]{book}
\input{design}
\usepackage[active,tightpage,xetex]{preview}
\setlength\PreviewBorder{4pt}
\begin{document}
\renewcommand{\ref}[1]{\expandafter\webnumber#1!}
\def\webnumber ch:#1!{#1}

"""
    body = "".join(
        "\\begin{preview}\n\\small\\color{ink}\n" + tex + "\n\\end{preview}\n"
        for _, tex in pages
    )
    (BUILD / "figures.tex").write_text(preamble + body + r"\end{document}")
    with (BUILD / "compile.log").open("w") as log:
        subprocess.run(
            [
                "xelatex",
                "-halt-on-error",
                "-no-shell-escape",
                "-output-directory=.web-build",
                ".web-build/figures.tex",
            ],
            stdout=log,
            check=True,
        )
    for i, (name, _) in enumerate(pages, 1):
        subprocess.run(
            [
                "pdftocairo",
                "-svg",
                "-f",
                str(i),
                "-l",
                str(i),
                BUILD / "figures.pdf",
                ASSETS / (name + ".svg"),
            ],
            check=True,
        )
    subprocess.run(
        [
            "pdftocairo",
            "-png",
            "-scale-to",
            "1100",
            "-singlefile",
            "book.pdf",
            ASSETS / "cover",
        ],
        check=True,
    )


if __name__ == "__main__":
    draw(
        {
            p.stem: p.read_text()
            for p in sorted(Path("chapters").glob("*.tex")) + [Path("reference.tex")]
        }
    )
