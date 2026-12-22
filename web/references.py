"""Check the online chapter bibliographies against Biber's print output."""

import csv
import json
from html import unescape
from pathlib import Path
import re
import subprocess
from urllib.parse import unquote


def load():
    entries = json.loads(
        subprocess.check_output(
            ["pandoc", "-f", "biblatex", "-t", "csljson", "sources/references.bib"]
        )
    )
    return {entry["id"]: entry for entry in entries}


def words(value):
    # The CSV uses plain text for math and typography.
    value = value.replace(r"\emph{", "{")
    # "Chapter~\ref{ch:21}" prints as "Chapter 21".
    value = re.sub(r"\\ref\{ch:(\d+)\}", r"\1", value)
    for tex, plain in [
        (r"\tanh", "tanh"),
        (r"\top", "T"),
        (r"\beta", "beta"),
        (r"\Lambda", "Lambda"),
        (r"\times", "x"),
        (r"\&", "&"),
        (r"\ln", "ln"),
        (r"\bar", ""),
        (r"\dot h", "dh/dt"),
    ]:
        value = value.replace(tex, plain)
    return "".join(c for c in value.casefold() if c.isalnum())


def family_name(author):
    # Pandoc 3.1 splits "van den Oord" across two CSL fields. Newer versions
    # preserve the braced surname in the family field.
    if "family" not in author:
        return author.get("literal", "")
    particle = author.get("non-dropping-particle", "")
    return f"{particle} {author['family']}".strip()


def registry_differences(bibliography):
    """Report catalog differences for editorial review. Some records omit fields."""
    records = json.loads(Path("web/doi-records.json").read_text())
    differences = {}
    for key, entry in bibliography.items():
        if not entry.get("DOI"):
            continue
        doi = entry["DOI"].lower()
        if doi not in records:
            raise ValueError(f"{key}: refresh web/doi-records.json for {doi}")
        authors, title, year, venue = records[doi]
        actual = [family_name(a) for a in entry["author"]]
        fields = {
            "authors": (authors, actual),
            "title": (title, entry["title"]),
            "year": (year, entry["issued"]["date-parts"][0][0]),
            "venue": (venue, entry.get("container-title", entry.get("publisher", ""))),
        }
        for field, (source, book) in fields.items():
            if source and book and words(str(source)) != words(str(book)):
                differences.setdefault(key, []).append(field)
    print(f"Compared {len(records)} DOI records. Catalog variations (review manually):")
    for key, fields in differences.items():
        print(f"  {key}: {', '.join(fields)}")


def check_record(key, number, pointer, row, bibliography):
    entry = bibliography[key]
    _, author, title, url, _ = row
    first = entry["author"][0]
    family = family_name(first)
    year = str(entry["issued"]["date-parts"][0][0])
    if "original-date" in entry:
        year = f'{entry["original-date"]["date-parts"][0][0]}/{year}'
    expected_title = entry["title"] + (f" ({pointer})" if pointer else "")
    expected_url = (
        "https://doi.org/" + entry["DOI"] if entry.get("DOI") else entry.get("URL", "")
    )
    # The COLM forum is still behind a verification screen. Keep the DOI
    # until the proceedings page can be checked against the published paper.
    open_copy = entry.get("DOI", "").startswith("10.52202/") and key != "gu2024mamba"
    if open_copy and entry.get("URL"):
        expected_url = entry["URL"]
    # APA adds the given-name initial to distinguish authors with the same surname.
    if first.get("given"):
        initials = " ".join(
            f"{part[0]}." for part in first["given"].replace("-", " ").split()
        )
        for prefix in (f"{initials} ", f"{first['given'][0]}. "):
            if author.startswith(prefix):
                author = author.removeprefix(prefix)
                break
    if (
        not family
        or not author.startswith(family)
        or not re.search(r"\b" + year + r"[ab]?\b", author)
    ):
        raise ValueError(
            f"Chapter {number}, {key}: expected {family}, {year} in {author}"
        )
    if words(expected_title) != words(title) or expected_url != url:
        raise ValueError(
            f"Chapter {number}, {key}: title or link differs from bibliography"
        )


def compare_readings(sources):
    """Check chapter order, primary links and the text of every reading prompt."""
    from convert import args

    bibliography = load()
    registry_differences(bibliography)
    with Path("sources/timeline-sources.csv").open(
        encoding="utf-8", newline=""
    ) as stream:
        for row in csv.DictReader(stream):
            if row["bibkey"] not in bibliography:
                raise ValueError(f"Missing timeline source: {row['bibkey']}")
    expected = []
    for chapter, tex in sources.items():
        if not chapter.isdigit():
            continue
        keys = iter(re.findall(r"\\nocite\{([^}]+)\}", tex)[-1].split(","))
        for m in re.finditer(r"\\(paper|further)(?:\[(.*?)\])?(?=\{)", tex):
            primary = m[1] == "paper"
            fields, _ = args(tex[m.end() :], 4 if primary else 2)
            key = next(keys) if primary else fields[0]
            expected.append((chapter, primary, fields, m[2], key))
        if next(keys, None):
            raise ValueError(f"Chapter {chapter}: extra primary citation keys")

    with Path("sources/readings.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.reader(stream)
        next(rows)
        for line, (item, row) in enumerate(zip(expected, rows, strict=True), 2):
            chapter, primary, fields, pointer, key = item
            check_record(key, chapter, pointer, row, bibliography)
            number, author, title, url, prompt = row
            if number != chapter or words(fields[-1]) != words(prompt):
                raise ValueError(
                    f"readings.csv:{line} differs from Chapter {chapter}: {prompt}"
                )
            if pointer and words(pointer) not in words(title):
                raise ValueError(f"readings.csv:{line} missing {pointer} in {title}")
            if primary and fields[:3] != [url, author, title]:
                raise ValueError(
                    f"readings.csv:{line} primary attribution, title or URL differs"
                )
    print(f"Checked {len(expected)} reading entries")


def compare(pages, bibliography):
    sections = re.findall(
        r"\\refsection\{(\d+)\}(.*?)\\endrefsection",
        Path("build/book.bbl").read_text(),
        re.S,
    )
    chapters = [html for key, (_, html) in pages.items() if key.isdigit()]
    count = dois = 0
    unique = set()
    for i, ((_, section), html) in enumerate(
        zip(sorted(sections, key=lambda x: int(x[0])), chapters, strict=True), 1
    ):
        expected = set(re.findall(r"\\entry\{([^}]+)\}", section))
        entries = dict(
            re.findall(r'<div id="ref-([^"]+)"[^>]*>(.*?)</div>', html, re.S)
        )
        if expected != entries.keys():
            raise ValueError(
                f"Chapter {i}: bibliography differs from PDF: {expected ^ entries.keys()}"
            )
        for key, entry in entries.items():
            unique.add(key)
            count += 1
            doi = bibliography[key].get("DOI")
            if doi:
                urls = [
                    unquote(unescape(href))
                    for href in re.findall(r'href="([^"]+)"', entry)
                ]
                if f"https://doi.org/{doi}" not in urls:
                    raise ValueError(
                        f"Chapter {i}: {key} missing DOI link {doi}, got {urls}"
                    )
                dois += 1
    print(
        f"Matched {count} references ({len(unique)} unique works) and {dois} DOI links across {len(chapters)} chapters"
    )
