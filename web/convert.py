"""Translate book-specific commands. Pandoc handles prose, math and citations."""

import csv
import json
from functools import cache
from html import escape, unescape
from pathlib import Path
import re
import subprocess

from figures import BUILD, MAPS, VISUAL, figure_id


@cache
def pandoc_bibliography():
    # Pandoc drops BibLaTeX's eid. APA places the article number in the page slot.
    BUILD.mkdir(exist_ok=True)
    path = BUILD / "references.bib"
    path.write_text(re.sub(
        r"(?m)^\s*eid\s*=\s*\{([^{}]+)\}", r"  pages = {Article \1}",
        Path("sources/references.bib").read_text(),
    ))
    return path


def unique_json(path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"{path}: duplicate key {key}")
            result[key] = value
        return result

    return json.loads(Path(path).read_text(), object_pairs_hook=unique)


ALT = unique_json("web/alt.json")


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


def table(tex, title, name_key="main"):
    main = name_key == "main"
    with Path("sources/timeline-sources.csv").open(encoding="utf-8", newline="") as stream:
        records = [row for row in csv.DictReader(stream) if row["map"] == name_key]
    months = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
    rows = []
    lanes = dict(re.findall(r"\\lanedot\{(\w+)\}~([^\\]+)", tex))
    if main:
        lanes = dict(coral="Main path", sky="Text", jade="Vision", iris="Memory and sequences",
                     sun="Generation", rose="Experts", lime="Feedback", slate="Graphs", plum="Loops")
    lines = re.findall(r"\\(?:itemrow|maprow)(\{.*)", tex)
    for index, (raw, record) in enumerate(zip(lines, records, strict=True), 1):
        if main:
            (row, _, _, hue, date, name, ch, detail), _ = args(raw, 8)
        else:
            (hue, _, row, date, name, detail, ch), _ = args(raw, 7)
        year, month = record["date"].split("-")
        month_name = months[int(month) - 1]
        if (str(index) != record["row"] or row != record["row"] or name != record["milestone"]
                or date != f"{month_name} {year[-2:]}"):
            raise ValueError(f"{name_key} row {index}: {date} {name} disagrees with {record}")
        date = f"{month_name} {year}"
        lane = lanes.get(hue, "")
        attrs = f' data-lane="{hue}"' if main else ""
        rows.append(
            f'<tr{attrs}><td>{escape(date)}</td><th scope="row">{escape(name)}'
            f"<small>{escape(lane)}</small></th><td>{escape(detail)} "
            f'<a href="{int(ch):02}.html">Chapter {ch}</a></td></tr>'
        )
    if not rows:
        raise ValueError("No timeline rows")
    return (
        f"<table><caption>{escape(title)}</caption><thead><tr><th>Date</th><th>Milestone</th><th>What changed</th></tr>"
        "</thead><tbody>" + "".join(rows) + "</tbody></table>"
    )


def picture(name, alt):
    src = f"assets/{name}.svg"
    return (
        f'<a class="art" href="{src}">'
        f'<img loading="lazy" src="{src}" alt="{escape(alt)}"></a>'
    )


def label_pages():
    """Map each section and figure label to the reader page that defines it."""
    if not hasattr(label_pages, "cache"):
        sources = {path.stem: path for path in Path("chapters").glob("*.tex")}
        sources["reference"] = Path("manuscript/back/reference.tex")
        label_pages.cache = {
            label: page
            for page, path in sources.items()
            for label in re.findall(r"\\label\{((?:fig|sec):[\w-]+)\}", path.read_text(encoding="utf-8"))
        }
    return label_pages.cache


def convert(key, tex, next_page, bibliography, subject_index):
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
        start = tex.rindex(r"\begingroup", 0, tex.index(r"\def\milestones"))
        inputs = {name: r"\input{" + path.with_suffix("").as_posix() + "}" for name, path in MAPS.items()}
        end = tex.index(inputs["objectives"])
        main = tex[start:end]
        tex = (
            tex[:start]
            + VISUAL.search(main)[0]
            + block(table(main, "Milestones on the history map"))
            + (main.split(r"\end{tabular*}")[1].split(r"\endgroup")[0])
            + tex[end:]
        )
        for name, path in MAPS.items():
            source = path.read_text()
            (title,), rest = args(source.split(r"\mapheading", 1)[1], 1)
            intro = rest.split(r"\medskip", 1)[0]
            tail = source.split(r"\end{companionmap}")[1]
            tex = tex.replace(
                inputs[name],
                r"\subsection{"
                + title
                + "}"
                + intro
                + block(picture(name, ALT[name]) + table(source, title, {"objectives": "targets", "branches": "architectures"}.get(name, name)))
                + tail,
            )
        tex = tex.replace(
            r"\frontieryears", re.search(r"\\frontieryears\{([^}]+)", main)[1]
        )
        tex = tex.replace(r" (p.~\pageref{sec:one-decision})", "")
    for match in list(VISUAL.finditer(tex)):
        name = figure_id(key, match[1])
        (caption,), _ = args(match[1].split(r"\caption")[1], 1)
        label = re.search(r"\\label\{(fig:[\w-]+)\}", match[1])
        anchor = f' id="{label[1]}"' if label else ""
        alt = ALT[name]
        tex = tex.replace(
            match[0],
            wrap(
                f"<figure{anchor}>" + picture(name, alt) + "<figcaption>",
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

    if key == "subject-index":
        return title, subject_index.render(tex)
    tex = re.sub(r"\\index\{([^{}]+)\}", lambda m: mark(subject_index.point(key, m[1])), tex)
    tex = re.sub(
        r"\\hyperref\[(subject-index|concepts)\]\{([^}]+)\}",
        lambda m: mark(f'<a href="{m[1]}.html">{escape(m[2])}</a>'), tex,
    )
    if key == "concepts":
        rows = []
        concepts = re.findall(r"\\conceptrow\{([^{}\\]+)\}\{(\d+)\}\{(\d+)\}", tex)
        written = tex.count(r"\conceptrow")
        if len(concepts) != written:
            raise ValueError(f"concepts: read {len(concepts)} of {written} rows. Use plain text for each concept.")
        # An anchor's number is only an ID. Print the number of the section that contains it.
        sections = dict(re.findall(
            r"\\newlabel\{topic:(\d+-\d+)\}\{\{([\dA.]+)\}", Path("build/book.aux").read_text()
        ))
        for topic, chapter, section in concepts:
            if f"{chapter}-{section}" not in sections:
                raise ValueError(f"concepts: no anchor {chapter}-{section} for {topic}. Rebuild book.tex.")
            page = chapter.zfill(2) + ".html"
            rows.append(
                f'<tr><th scope="row">{escape(topic)}</th>'
                f'<td><a href="{page}">Chapter {chapter}</a></td>'
                f'<td><a href="{page}#topic-{chapter}-{section}">§{sections[f"{chapter}-{section}"]}</a></td>'
                f'<td><a href="{page}#lab">Lab {chapter}</a></td></tr>'
            )
        tex = tex.split(r"\begin{center}")[0] + block(
            "<table><thead><tr><th>Concept</th><th>Opening</th><th>Method</th><th>Lab</th></tr></thead>"
            + "<tbody>" + "".join(rows) + "</tbody></table>"
        )

    def command(name, a, opt):
        if name == "conceptanchor":
            return block(f'<span id="topic-{a[0]}"></span>')
        if name == "brush":
            return wrap(
                '<aside class="deeper" id="going-deeper"><strong>Going deeper</strong>'
                f'<nav aria-label="Going deeper"><a href="#lab">Try the lab</a><a href="{next_page}.html">Continue to '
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
                    f'<div class="person {who}" role="group" aria-label="{who.title()}"><img alt="" src="assets/{who}.svg"><div>',
                    r"\textbf{" + who.title() + r"}~" + line,
                    "</div></div>",
                )
                for who, line in zip(["mina", "leo"], a)
            )
        if name == "historynote":
            who, hue, author, bib, line = a
            return wrap(
                f'<div class="person {hue}" role="group" aria-label="Note from {escape(author)}"><img alt="" src="assets/{who}.svg"><div>',
                rf"\textbf{{{author}}} \citeyear{{{bib}}} " + line,
                "</div></div>",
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
                '<div class="check" role="group" aria-label="Try it"><div class="prompt"><strong>Try it</strong>',
                a[0],
                "</div>",
            ) + wrap("<details><summary>Solution</summary>", a[1], "</details></div>")
        if name == "paper":
            url, author, paper, prompt = a
            return (
                "\n\n"
                + r"\textbf{"
                + author
                + "} "
                + mark(f'<a href="{escape(url)}"><span aria-hidden="true">↗</span>&nbsp;')
                + paper
                + mark("</a>")
                + " --- "
                + prompt
                + "\n\n"
            )
        if name == "further":
            # Citeproc treats a comma in a locator as a new citation suffix.
            locator = opt[1:-1] if "," in opt else ""
            if locator:
                opt = ""
            return (
                "\n\n"
                + r"\textcite"
                + opt
                + "{"
                + a[0]
                + "} "
                + (locator + ". " if locator else "")
                + mark(
                    f'<a href="#ref-{a[0]}">{escape(bibliography[a[0]]["title"])}</a>'
                )
                + " --- "
                + a[1]
                + "\n\n"
            )
        raise ValueError(name)

    sizes = dict(
        conceptanchor=1,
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
    # Pandoc preserves section labels. Figures above are HTML, so use the
    # same local links and the actual printed numbers for both kinds of target.
    local_ref = r"\\ref\{((?:fig|sec):[\w-]+)\}"
    if re.search(local_ref, tex):
        numbers = dict(re.findall(
            r"\\newlabel\{((?:fig|sec):[\w-]+)\}\{\{([\dA.]+)\}",
            Path("build/book.aux").read_text(),
        ))
        def target(label):
            page = label_pages().get(label)
            return f"#{label}" if page in (None, key) else f"{page}.html#{label}"
        tex = re.sub(local_ref, lambda m: mark(
            f'<a href="{target(m[1])}">{numbers[m[1]]}</a>'
        ), tex)
    # Each chapter's lab section is the page's "lab" anchor.
    if re.search(r"\\ref\{lab:\d+\}", tex):
        lab_numbers = dict(re.findall(
            r"\\newlabel\{(lab:\d+)\}\{\{([\dA.]+)\}", Path("build/book.aux").read_text()
        ))
        tex = re.sub(r"\\ref\{(lab:(\d+))\}", lambda m: mark(
            f'<a href="{"" if m[2].zfill(2) == key else m[2].zfill(2) + ".html"}#lab">{lab_numbers[m[1]]}</a>'
        ), tex)
    tex = re.sub(
        r"\\ref\{ch:(\d+|A)\}",
        lambda m: mark(
            f'<a href="{("reference" if m[1] == "A" else m[1].zfill(2))}.html">{m[1]}</a>'
        ),
        tex,
    )
    tex = tex.replace(r"\furtherreading", r"\section{Further reading}")
    tex = tex.replace(r"\primaryreading", r"\section{Primary reading}").replace(
        r"\researchtest", r"\subsection"
    )
    notation = r"notation sheet on page~\pageref{notation:sheet}"
    if notation in tex:
        tex = tex.replace(notation, mark('<a href="02.html#notation:sheet">notation sheet</a>'))
    if key == "guide":
        tex = tex.replace("The page numbers there", "The links there")
    tex = re.sub(r"(?:page~)?\\pageref\{notation:sheet\}",
                 lambda _: mark('<a href="02.html#notation:sheet">Chapter 2</a>'), tex)
    tex = re.sub(r"\{\\rm (\w+)\}", r"{\\mathrm{\1}}", tex)
    # Pandoc 3.1 reads \Big and \Bigg but not their left and right forms.
    tex = re.sub(r"\\(Bigg?)[lr](?![A-Za-z])", r"\\\1", tex)
    tex = tex.replace(
        r"\accentlabel{sky!60}{$\downarrow$ Going deeper}", r"\textbf{Going deeper}"
    )
    def tabular(match):
        # Keep the number of columns when replacing fixed print widths.
        spec = re.sub(r"[@>p]\{[^{}]*\}", lambda m: "l" if m[0][0] == "p" else "", match[1])
        if not re.fullmatch("[lcr]+", spec):
            raise ValueError(f"Unknown table layout in {key}: {match[1]}")
        return r"\begin{tabular}{" + spec + "}"

    tex = re.sub(r"\\begin\{tabular\}\{(@\{\}.*)\}", tabular, tex)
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
            f"--bibliography={pandoc_bibliography()}",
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
            '<span class="scroll equation" tabindex="0">'
            + math
            + "</span>"
        )

    html = re.sub(r"<math\b.*?</math>", equation, html, flags=re.S)
    def scrollable(match):
        # Use the nearest section heading for tables without a caption.
        caption = re.search(r"<caption>(.*?)</caption>", match[0], re.S)
        headings = re.findall(r"<h[1-6][^>]*>(.*?)</h[1-6]>", match.string[:match.start()], re.S)
        subject = caption[1] if caption else headings[-1] if headings else escape(title)
        kind = "Table" if match[0].startswith("<table") else "Code"
        label = escape(unescape(re.sub(r"<[^>]+>", "", subject)))
        return (f'<div class="scroll" tabindex="0" role="group" aria-label="{kind} — {label}">'
                + match[0] + "</div>")

    html = re.sub(r"<table\b.*?</table>|<pre>.*?</pre>", scrollable, html, flags=re.S)
    if key == "guide":
        html = html.replace("Download the source", '<a download href="labs.zip">Download all 32 labs and the runner</a> or get the source')
        html = html.replace("<code>results.txt</code>", '<a download href="labs.zip"><code>results.txt</code> in the lab archive</a>')
    if key == "01":
        html = html.replace("<code>timeline-sources.csv</code>", '<a href="timeline-sources.csv">timeline-sources.csv</a>')
    if key == "contributors":
        for url, local in {
            "https://creativecommons.org/licenses/by-nc-sa/4.0/": "LICENSES/CC-BY-NC-SA-4.0.txt",
            "https://opensource.org/license/mit": "LICENSES/MIT.txt",
        }.items():
            html = html.replace(f'href="{url}"', f'href="{local}"')
        html = re.sub(r'href="https://github.com/amattas/nn-book/blob/[^/]+/THIRD-PARTY-NOTICES.txt"',
                      'href="THIRD-PARTY-NOTICES.txt"', html)
    return title, html
