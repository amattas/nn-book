"""Pair inline index markers with the page numbers XeLaTeX wrote at shipout."""

from collections import Counter, defaultdict
from html import escape
from itertools import groupby
from pathlib import Path
import re
import unicodedata


def alphabetize(term):
    # Match latexmkrc's MakeIndex sort keys and the -l option.
    term = re.sub(r"^([A-Za-z]+\d+)(?=-)", r"\1.0", term)
    return "".join(
        c for c in unicodedata.normalize("NFD", term.casefold())
        if c != " " and not unicodedata.category(c).startswith(("M", "Pd"))
    )


def identifier(term):
    return escape(term.replace(" ", "_"))


class SubjectIndex:
    def __init__(self):
        self.pages = iter(re.findall(
            r"\\indexentry\{([^{}|]+)\|hyperpage\}\{(\d+|[ivxlcdm]+)\}",
            Path("build/book.idx").read_text(),
        ))
        self.entries = defaultdict(dict)
        self.occurrences = Counter()

    def point(self, key, term):
        # Index only ordinary paragraphs. Their page order matches source order.
        printed, page = next(self.pages, (None, None))
        if printed != term:
            raise ValueError(f"{key}: index mismatch ({term!r}, PDF {printed!r}). Rebuild book.tex.")
        name, _, child = term.partition("!")
        if not name or "!" in child or term.endswith("!"):
            raise ValueError(f"{key}: expected a term or term!subentry, got {term!r}")
        self.occurrences[key, term] += 1
        anchor = f"idx-{identifier(term)}-{self.occurrences[key, term]}"
        # Like MakeIndex, list one link per printed page.
        locators = self.entries[name].setdefault(child, {})
        locators.setdefault(page, f"{key}.html#{anchor}")
        return f'<span class="index-point" id="{anchor}"></span>'

    def render(self, tex):
        if next(self.pages, None):
            raise ValueError("Unmatched PDF index entries. Rebuild book.tex.")
        aliases = {}
        for alias, target in re.findall(r"\\index\{([^{}|]+)\|see\{([^{}]+)\}\}", tex):
            if target not in self.entries or alias in self.entries or alias in aliases:
                raise ValueError(f"Invalid index cross-reference: {alias} → {target}")
            aliases[alias] = target

        def links(term, pages):
            return " ".join(
                f'<a href="{href}" aria-label="{escape(term)}, page {page}">{page}</a>'
                for page, href in pages.items()
            )

        letters, body = [], []
        names = sorted(self.entries.keys() | aliases.keys(), key=alphabetize)
        printed = re.findall(r"\\indexitem\{([^{}]+)\}", Path("build/book.ind").read_text())
        if names != printed:
            raise ValueError("Index headings or order differ from MakeIndex. Rebuild book.tex.")
        for letter, group in groupby(names, lambda name: name[0].upper()):
            letters.append(f'<a href="#letter-{letter}">{letter}</a>')
            body.append(f'<h2 id="letter-{letter}">{letter}</h2><ul class="index-terms">')
            for name in group:
                body.append(f'<li id="term-{identifier(name)}"><strong>{escape(name)}</strong> ')
                if name in aliases:
                    target = aliases[name]
                    body.append(f'<em>see</em> <a href="#term-{identifier(target)}">{escape(target)}</a>')
                else:
                    entries = self.entries[name]
                    body.append(links(name, entries.get("", {})))
                    children = sorted(entries.keys() - {""}, key=alphabetize)
                    if children:
                        body.append("<ul>")
                        for child in children:
                            refs = links(f"{name}, {child}", entries[child])
                            body.append(f"<li>{escape(child)} {refs}</li>")
                        body.append("</ul>")
                body.append("</li>")
            body.append("</ul>")
        return (
            '<p>Each page number links to the passage in the web edition.</p>'
            '<nav class="alphabet" aria-label="Index by letter">' + "".join(letters) + "</nav>"
            + "".join(body)
        )
