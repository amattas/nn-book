"""Run from the repository root after latexmk."""

from pathlib import Path
import json
import re
import shutil
from zipfile import ZipFile, ZIP_DEFLATED
from html import escape, unescape
from html.parser import HTMLParser
from urllib.parse import unquote, urlsplit

from convert import ALT, convert, unique_json
import references
from figures import ASSETS, MAPS, VISUAL, draw, figure_id
from subject_index import SubjectIndex

SITE = Path("site")
TITLE = "A History of Neural Networks"
VERSION = json.loads(Path("version.json").read_text())["cover"]


def contents(current, pages, groups):
    def entry(key, title):
        active = ' aria-current="page"' if key == current else ""
        return f'<a href="{key}.html"{active}>{escape(title)}</a>'

    items = [entry("index", "Book overview")]
    last = None
    for key, (title, html) in pages.items():
        _, part, name = groups.get(key, ("", "", ""))
        if last != part:
            if last:
                items.append("</details>")
            if part:
                expanded = " open" if current in groups and groups[current][1] == part else ""
                items.append(f'<details data-part="{part}"{expanded}><summary>{part} · {escape(name)}</summary>')
            last = part
        items.append(entry(key, f"{int(key)}. {title}" if key.isdigit() else title))
        if current == key:
            for match in re.finditer(r'<h2[^>]* id="([^"]+)"[^>]*>(.*?)</h2>|<aside class="deeper" id="going-deeper">', html, re.S):
                anchor = match[1] or "going-deeper"
                label = re.sub("<[^>]+>", "", match[2] or "Going deeper")
                items.append(f'<a class="section" href="#{anchor}">{label}</a>')
    return "".join(items)


def document(title, body, accent, sidebar):
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{escape(title)} · {TITLE}</title><link rel="stylesheet" href="reader.css">
<script defer src="experiments.js"></script><script defer src="experiments-early.js"></script><script defer src="experiments-middle.js"></script><script defer src="experiments-late.js"></script><script defer src="reader.js"></script><script defer src="versions.js"></script></head><body style="--accent:#{accent}">
<a class="skip" href="#main">Skip to content</a>
<header><nav aria-label="Book"><a class="brand" href="index.html">{TITLE}</a>
<button hidden aria-controls="sidebar" aria-expanded="false">Contents</button>
<a download href="labs.zip">All labs</a><a download href="book.pdf">Download PDF</a></nav></header>
<div class="layout"><nav id="sidebar" aria-label="Book contents">{sidebar}</nav>
<main id="main">{body}</main></div>
<footer>By Anthony Mattas, Agents, and Friends · Version {escape(VERSION)} · <a href="errata.html">Errata and change log</a>
<br><a href="LICENSE.txt">Licensing</a> · Book and art <a rel="license" href="LICENSES/CC-BY-SA-4.0.txt">CC BY-SA 4.0</a> · Code <a href="LICENSES/MIT.txt">MIT</a> · <a href="THIRD-PARTY-NOTICES.txt">Third-party notices</a></footer>
</body></html>"""


class Links(HTMLParser):
    def __init__(self, html):
        super().__init__()
        self.ids, self.links = set(), []
        self.feed(html)
        sidebar = re.search(r'<nav id="sidebar".*?</nav>', html, re.S)
        if not sidebar or sidebar[0].count('aria-current="page"') != 1:
            raise ValueError("Expected one current page in the sidebar")

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if "id" in a:
            if a["id"] in self.ids:
                raise ValueError("Duplicate ID: " + a["id"])
            self.ids.add(a["id"])
        if tag == "img" and "alt" not in a:
            raise ValueError("Missing alt text")
        for attr in ["href", "src"]:
            if attr in a:
                self.links.append(a[attr])


def validate():
    pages = {p.name: Links(p.read_text()) for p in SITE.glob("*.html")}
    for name, page in pages.items():
        if "book.pdf" not in page.links:
            raise ValueError(f"{name}: missing PDF")
        for href in page.links:
            url = urlsplit(href)
            if url.scheme in ("http", "https", "mailto"):
                continue
            path = unquote(url.path) or name
            if not (SITE / path).is_file() or (
                url.fragment and unquote(url.fragment) not in pages[path].ids
            ):
                raise ValueError(f"{name}: broken link {href}")
    print(
        f"Checked {len(pages)} pages and {sum(len(p.links) for p in pages.values())} links and assets"
    )


def main():
    contents_file = Path("manuscript/contents.tex")
    paths = [Path(f"manuscript/front/{name}.tex") for name in ("foreword", "guide")]
    paths += [
        Path(name + ".tex")
        for name in re.findall(r"\\input\{([^}]+)\}", contents_file.read_text())
    ]
    paths += [Path(f"manuscript/back/{name}.tex") for name in (
        "reference", "concepts", "subject-index", "contributors", "errata"
    )]
    sources = {p.stem: p.read_text() for p in paths}
    keys = list(sources)
    ids = set(MAPS)
    for key, source in sources.items():
        for body in VISUAL.findall(source):
            name = figure_id(key, body)
            if name in ids:
                raise ValueError(f"Duplicate figure ID {name}")
            ids.add(name)
    if ids != ALT.keys() or not all(ALT.values()):
        raise ValueError(f"Missing, unused or empty figure descriptions: {ids ^ ALT.keys()}")
    unused = unique_json("web/experiment-cases.json").keys() - ids
    if unused:
        raise ValueError(f"Exercises without illustrations: {unused}")
    references.compare_readings(sources)
    draw(sources)
    shutil.copy("book.pdf", SITE)
    shutil.copy("sources/timeline-sources.csv", SITE)
    shutil.copy("web/reader.css", SITE)
    shutil.copy("web/versions.js", SITE)
    shutil.copy("web/reader.js", SITE)
    for script in Path("web").glob("experiments*.js"):
        shutil.copy(script, SITE)
    shutil.copytree("fonts", ASSETS, dirs_exist_ok=True)
    shutil.copy("LICENSE", SITE / "LICENSE.txt")
    shutil.copy("THIRD-PARTY-NOTICES.txt", SITE)
    shutil.copytree("LICENSES", SITE / "LICENSES", dirs_exist_ok=True)
    # Each lab can be downloaded separately, outside the licensed archive.
    notice = Path("LICENSES/MIT.txt").read_text()
    comments = "\n".join(("# " + line).rstrip() for line in notice.splitlines())
    (SITE / "labs").mkdir(exist_ok=True)
    for lab in Path("labs").glob("*.py"):
        (SITE / lab).write_text(lab.read_text().rstrip() + "\n\n" + comments + "\n")
    with ZipFile(SITE / "labs.zip", "w", ZIP_DEFLATED) as bundle:
        for path in (Path("run_labs.py"), Path("requirements.txt"), Path("results.txt"), contents_file):
            (SITE / path.name).unlink(missing_ok=True)  # Remove loose copies from older builds.
            bundle.write(path)
        bundle.write("LICENSES/MIT.txt", "LICENSE.txt")
        for lab in sorted(Path("labs").glob("*.py")):
            bundle.write(SITE / lab, lab)
    # Ship every portrait the TeX export approved.
    approved = re.findall(r"portrait@([a-z]+)", Path("manuscript/style/characters.tex").read_text())
    for person in dict.fromkeys(p for p in approved if p not in ("speech", "thought")):
        shutil.copy(Path("preview/character-proposal") / (person + ".svg"), ASSETS)
    colors = dict(
        re.findall(
            r"\\definecolor\{(\w+)\}\{HTML\}\{(\w+)\}", Path("manuscript/style/design.tex").read_text()
        )
    )
    groups = {}
    for line in Path("manuscript/front/navigation.tex").read_text().splitlines():
        if line.startswith(r"\groupname"):
            hue, roman, part = re.findall(r"\{([^}]+)\}", line)
        for n in re.findall(r"\\entry\{(\d+)\}", line):
            groups[n.zfill(2)] = (colors[hue], roman, part)
    bibliography = references.load()
    subject_index = SubjectIndex()
    pages = {}
    for i, k in enumerate(keys):
        pages[k] = convert(k, sources[k], keys[(i + 1) % len(keys)], bibliography, subject_index)
        body = pages[k][1]
        if k.isdigit():
            if f"labs/{k}.py" not in body or 'id="lab"' not in body or k not in groups:
                raise ValueError(f"Chapter {k} lacks a lab or contents group")
            for url in re.findall(r"\\paper\{([^}]+)", sources[k]):
                if f'href="{url}"' not in unescape(body):
                    raise ValueError(f"Chapter {k} lost the reading link {url}")
            if len(re.findall(r"<figure\b", body)) != sources[k].count(r"\begin{visual}"):
                raise ValueError(f"Chapter {k} lost a figure")
        if len(re.findall(r'<div class="scroll" [^>]+><table\b', body)) != body.count("<table"):
            raise ValueError(f"{k}: unwrapped table")
        if "WEBMARK" in body or 'class="math ' in body:
            raise ValueError(f"Unconverted material in {k}")
    references.compare(pages, bibliography)

    def link(k, label=""):
        return f'<a href="{k}.html">{label}{escape(pages[k][0])}</a>'

    home = f"""<section class="shelf"><img alt="" src="assets/cover.png">
    <div><h1>{TITLE}</h1><p>From the perceptron to multimodal mixtures of experts</p>
    <p>By Anthony Mattas, Agents, and Friends · Version {escape(VERSION)}</p>
    <a class="start" href="01.html">Start reading →</a></div></section>
    <h2 id="contents">Contents</h2><nav class="list" aria-label="Contents">"""
    last = None
    for i, (k, (title, html)) in enumerate(pages.items()):
        accent, roman, part = groups.get(k, (colors["slate"], "", ""))
        if part and part != last:
            home += f'<h3 style="--accent:#{accent}"><b>{roman}</b><span>{escape(part)}</span></h3>'
        last = part
        number = str(int(k)) if k.isdigit() else "A" if k == "reference" else ""
        home += link(k, f"<b>{number}</b>")
        chapter = f'<span class="badge">Chapter {number}</span>' if k.isdigit() else ""
        prev = link(keys[i - 1], "← ") if i else '<a href="index.html">← Contents</a>'
        nxt = (
            link(keys[i + 1], "Next · ")
            if i + 1 < len(keys)
            else '<a href="index.html">Contents →</a>'
        )
        content = f'{chapter}<h1>{escape(title)}</h1>{html}<nav class="turn" aria-label="Reading order">{prev}{nxt}</nav>'
        (SITE / f"{k}.html").write_text(document(title, content, accent, contents(k, pages, groups)))
    (SITE / "index.html").write_text(
        document("Contents", home + "</nav>", colors["coral"], contents("index", pages, groups))
    )
    validate()


if __name__ == "__main__":
    main()
