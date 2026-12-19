"""Translate book-specific commands. Pandoc handles prose, math and citations."""

import json
from html import escape
from pathlib import Path
import re
import subprocess

from figures import VISUAL

ALT = json.loads(Path("web/alt.json").read_text())
MAPS = ["objectives", "branches", "efficiency"]


def args(text, count):
    """Read balanced TeX arguments, including nested formulas."""
    values = []
    for _ in range(count):
        text = text.lstrip()
        if not text.startswith("{"):
            raise ValueError(text[:100])
        depth = 0
        for m in re.finditer(r"(?<!\\)[{}]", text):
            depth += 1 if m[0] == "{" else -1
            if not depth:
                values.append(text[1 : m.start()])
                text = text[m.end() :]
                break
        else:
            raise ValueError(text[:100])
    return values, text


def table(tex, main=False):
    rows = []
    lanes = dict(re.findall(r"\\lanedot\{(\w+)\}~([^\\]+)", tex))
    for raw in re.findall(r"\\(?:itemrow|maprow)(\{.*)", tex):
        if main:
            (_, _, _, hue, date, name, ch, detail), _ = args(raw, 8)
        else:
            (hue, _, _, date, name, detail, ch), _ = args(raw, 7)
        lane = lanes.get(hue, "")
        rows.append(
            f'<tr><td>{escape(date)}</td><th scope="row">{escape(name)}'
            f"<small>{escape(lane)}</small></th><td>{escape(detail)} "
            f'<a href="{int(ch):02}.html">Chapter {ch}</a></td></tr>'
        )
    if not rows:
        raise ValueError("No timeline rows")
    return (
        "<table><thead><tr><th>Date</th><th>Milestone</th><th>What changed</th></tr>"
        "</thead><tbody>" + "".join(rows) + "</tbody></table>"
    )


def picture(name, alt):
    src = f"assets/{name}.svg"
    return (
        f'<a class="art" href="{src}" aria-label="Open full-size diagram: {escape(alt)}">'
        f'<img loading="lazy" src="{src}" alt="{escape(alt)}"></a>'
    )


def convert(key, tex, next_page, bibliography):
    # Protect HTML fragments across the Pandoc pass. User-facing text, including
    # captions and callouts, still goes through its normal math and citation parser.
    fragments = {}

    def mark(html):
        token = f"WEBMARK{len(fragments)}END"
        fragments[token] = html
        return token

    def block(html):
        return "\n\n" + mark(html) + "\n\n"

    def wrap(opening, text, closing):
        return block(opening) + text + block(closing)

    if key == "01":
        start = tex.index(r"\begingroup")
        end = tex.index(r"\input{objectives}")
        main = tex[start:end]
        tex = (
            tex[:start]
            + VISUAL.search(main)[0]
            + block(table(main, True))
            + (main.split(r"\end{tabular*}")[1].split(r"\endgroup")[0])
            + tex[end:]
        )
        tex = tex.replace("table opposite the timeline", "table below the timeline")
        for name in MAPS:
            source = Path(name + ".tex").read_text()
            title = source.split(r"\color{navy}", 1)[1].split(r"\par}", 1)[0]
            intro = source.split(r"\par}", 1)[1].split(r"\medskip")[0]
            tail = source.split(r"\end{companionmap}")[1]
            tex = tex.replace(
                r"\input{" + name + "}",
                r"\subsection{"
                + title
                + "}"
                + intro
                + block(picture(name, title) + table(source))
                + tail,
            )
        tex = tex.replace(
            r"\frontieryears", re.search(r"\\frontieryears\{([^}]+)", main)[1]
        )
    for i, match in enumerate(list(VISUAL.finditer(tex)), 1):
        (caption,), _ = args(match[1].split(r"\caption")[1], 1)
        alt = ALT[f"{key}-{i}"]
        tex = tex.replace(
            match[0],
            wrap(
                "<figure>" + picture(f"{key}-{i}", alt) + "<figcaption>",
                caption,
                "</figcaption></figure>",
            ),
            1,
        )

    if key.isdigit():
        (title, date, question), tex = args(tex.split(r"\lesson", 1)[1], 3)
        tex = (
            wrap('<div class="period">', date, "</div>")
            + wrap('<div class="question">', question, "</div>")
            + tex
        )
    else:
        title = re.search(r"\\chapter\*?\{([^}]+)", tex)[1]
        tex = re.sub(
            r"^\\(?:chapter\*?|markboth|addcontentsline)\{.*$", "", tex, flags=re.M
        )

    def command(name, a, opt):
        if name == "brush":
            return wrap(
                '<aside class="deeper"><strong>Going deeper</strong>'
                f'<nav><a href="#lab">Try the lab</a><a href="{next_page}.html">Continue to '
                + (
                    "Appendix A"
                    if next_page == "reference"
                    else f"Chapter {int(next_page)}"
                )
                + " →</a></nav>",
                r"\textbf{Math refresher.} " + a[0],
                "</aside>",
            )
        if name == "readerpair":
            return "".join(
                wrap(
                    f'<aside class="person {who}"><img alt="" src="assets/{who}.svg"><div>',
                    r"\textbf{" + who.title() + r"}~" + line,
                    "</div></aside>",
                )
                for who, line in zip(["mina", "leo"], a)
            )
        if name == "historynote":
            who, hue, author, bib, line = a
            year = re.search(r"\d{4}", bib)[0]
            return wrap(
                f'<aside class="person {hue}"><img alt="" src="assets/{who}.svg"><div>',
                r"\textbf{"
                + author
                + "} "
                + mark(f'<a href="#ref-{bib}">{year}</a>')
                + " "
                + line,
                "</div></aside>",
            )
        if name == "labsection":
            return (
                block('<span id="lab"></span>')
                + r"\section{Lab: "
                + a[0]
                + "}"
                + block(f'<a href="labs/{key}.py" download>Download labs/{key}.py</a>')
            )
        if name == "checkit":
            return wrap(
                '<aside class="check"><strong>Try it</strong>', a[0], "</aside>"
            ) + wrap("<details><summary>Solution</summary>", a[1], "</details>")
        if name == "paper":
            url, author, paper, prompt = a
            return (
                "\n\n"
                + r"\textbf{"
                + author
                + "} "
                + mark(f'<a href="{escape(url)}">')
                + paper
                + mark("</a>")
                + " "
                + prompt
                + "\n\n"
            )
        if name == "further":
            return (
                "\n\n"
                + r"\textcite"
                + opt
                + "{"
                + a[0]
                + "} "
                + mark(
                    f'<a href="#ref-{a[0]}">{escape(bibliography[a[0]]["title"])}</a>'
                )
                + " "
                + a[1]
                + "\n\n"
            )
        raise ValueError(name)

    sizes = dict(
        brush=1,
        readerpair=2,
        historynote=5,
        labsection=1,
        checkit=2,
        paper=4,
        further=2,
    )
    pattern = re.compile(r"\\(" + "|".join(sizes) + r")(\[[^\]]*\])?(?=\{)")
    parts = []
    while match := pattern.search(tex):
        parts.append(tex[: match.start()])
        a, tex = args(tex[match.end() :], sizes[match[1]])
        parts.append(command(match[1], a, match[2] or ""))
    tex = "".join(parts) + tex
    tex = tex.replace(r"\chapterrefs", r"\section{References}")
    tex = re.sub(
        r"\\ref\{ch:(\d+|A)\}",
        lambda m: mark(
            f'<a href="{("reference" if m[1] == "A" else m[1].zfill(2))}.html">{m[1]}</a>'
        ),
        tex,
    )
    if key == "guide":
        tex = tex.replace(
            r"notation sheet on page~\pageref{notation:sheet}",
            mark('<a href="02.html#notation:sheet">notation sheet</a>'),
        ).replace("The page numbers there", "The links there")
    tex = re.sub(r"\{\\rm (\w+)\}", r"{\\mathrm{\1}}", tex)
    tex = tex.replace(
        r"\accentlabel{sky!60}{$\downarrow$ Going deeper}", r"\textbf{Going deeper}"
    )
    tex = re.sub(
        r"\\begin\{tabular\}\{@\{\}.*",
        lambda m: r"\begin{tabular}{" + ("llll" if key == "18" else "lll") + "}",
        tex,
    )
    tex = re.sub(
        r"\\(?:begin|end)\{center\}|\\(?:begingroup|endgroup|clearpage|small\b|raggedright|sffamily|hfill)|\\setlength\\\w+\{[^}]+\}|\\renewcommand\{\\arraystretch\}\{[^}]+\}",
        "\n",
        tex,
    )
    proc = subprocess.run(
        [
            "pandoc",
            "-f",
            "latex",
            "-t",
            "html5",
            "--wrap=none",
            "--mathml",
            "--shift-heading-level-by=1",
            "--citeproc",
            "--csl=web/apa.csl",
            "--bibliography=references.bib",
            "-M",
            "link-citations=true",
        ],
        text=True,
        input=tex,
        capture_output=True,
    )
    warnings = [x for x in proc.stderr.splitlines() if "Deprecated: --mathml" not in x]
    if warnings or proc.returncode:
        raise RuntimeError(f"{key}: {warnings[:5]}")
    html = proc.stdout
    for token, value in fragments.items():
        if token not in html:
            raise ValueError((key, value))
        html = html.replace("<p>" + token + "</p>", value).replace(token, value)

    # A long inline derivation needs the same keyboard scrolling as a display.
    def equation(match):
        math = match[0]
        if 'display="block"' not in math:
            source = re.search(r"<annotation[^>]*>(.*?)</annotation>", math, re.S)
            if not source or len(source[1]) < 80:
                return math
            math = math.replace('display="inline"', 'display="block"')
        return (
            '<span class="scroll equation" tabindex="0" role="region" aria-label="Equation">'
            + math
            + "</span>"
        )

    html = re.sub(r"<math\b.*?</math>", equation, html, flags=re.S)
    html = re.sub(
        r"<table\b.*?</table>|<pre>.*?</pre>",
        lambda m: '<div class="scroll" tabindex="0" role="region" aria-label="'
        + ("Table" if m[0].startswith("<table") else "Code")
        + '">'
        + m[0]
        + "</div>",
        html,
        flags=re.S,
    )
    return title, html
