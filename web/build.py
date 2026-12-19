"""Run from the repository root after latexmk."""

from pathlib import Path
import json
import re
import shutil
from html import escape, unescape
from html.parser import HTMLParser
from urllib.parse import unquote, urlsplit

from convert import convert
import references
from figures import ASSETS, draw

SITE = Path("site")
TITLE = "A History of Neural Networks"
VERSION = json.loads(Path("version.json").read_text())["cover"]


def document(title, body, accent):
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{escape(title)} · {TITLE}</title><link rel="stylesheet" href="reader.css">
<script defer src="versions.js"></script></head><body style="--accent:#{accent}">
<a class="skip" href="#main">Skip to content</a>
<header><nav aria-label="Book"><a class="brand" href="index.html">{TITLE}</a>
<a href="index.html#contents">Contents</a><a download href="book.pdf">Download PDF</a></nav></header>
<main id="main">{body}</main>
<footer>By Anthony Mattas, Agents, and Friends · Version {escape(VERSION)} · <a href="errata.html">Errata and Change Log</a>
<br><a href="LICENSE.txt">Licensing</a> · Book and art <a rel="license" href="LICENSES/CC-BY-SA-4.0.txt">CC BY-SA 4.0</a> · Code <a href="LICENSES/MIT.txt">MIT</a> · <a href="THIRD-PARTY-NOTICES.txt">Third-party notices</a></footer>
</body></html>"""


class Links(HTMLParser):
    def __init__(self, html):
        super().__init__()
        self.ids, self.links = set(), []
        self.feed(html)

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
    paths = [Path(name + ".tex") for name in ("foreword", "guide")]
    paths += [
        Path(name + ".tex")
        for name in re.findall(r"\\input\{([^}]+)\}", Path("contents.tex").read_text())
    ]
    paths += [Path("reference.tex"), Path("contributors.tex"), Path("errata.tex")]
    sources = {p.stem: p.read_text() for p in paths}
    keys = list(sources)
    draw(sources)
    shutil.copy("book.pdf", SITE)
    shutil.copy("web/reader.css", SITE)
    shutil.copy("web/versions.js", SITE)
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
    for person in ["mina", "leo", "karen", "frank", "geoffrey", "fei"]:
        shutil.copy(Path("preview/character-proposal") / (person + ".svg"), ASSETS)
    colors = dict(
        re.findall(
            r"\\definecolor\{(\w+)\}\{HTML\}\{(\w+)\}", Path("design.tex").read_text()
        )
    )
    groups = {}
    for line in Path("navigation.tex").read_text().splitlines():
        if line.startswith(r"\groupname"):
            hue, roman, part = re.findall(r"\{([^}]+)\}", line)
        for n in re.findall(r"\\entry\{(\d+)\}", line):
            groups[n.zfill(2)] = (colors[hue], roman, part)
    bibliography = references.load()
    pages = {}
    for i, k in enumerate(keys):
        pages[k] = convert(k, sources[k], keys[(i + 1) % len(keys)], bibliography)
        body = pages[k][1]
        if k.isdigit():
            if f"labs/{k}.py" not in body or 'id="lab"' not in body or k not in groups:
                raise ValueError(f"Chapter {k} lacks a lab or contents group")
            for url in re.findall(r"\\paper\{([^}]+)", sources[k]):
                if f'href="{url}"' not in unescape(body):
                    raise ValueError(f"Chapter {k} lost the reading link {url}")
            if body.count("<figure>") != sources[k].count(r"\begin{visual}"):
                raise ValueError(f"Chapter {k} lost a figure")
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
        (SITE / f"{k}.html").write_text(document(title, content, accent))
    (SITE / "index.html").write_text(
        document("Contents", home + "</nav>", colors["coral"])
    )
    validate()


if __name__ == "__main__":
    main()
