"""Check the online chapter bibliographies against Biber's print output."""

import json
from html import unescape
from pathlib import Path
import re
import subprocess
from urllib.parse import unquote


def load():
    entries = json.loads(
        subprocess.check_output(
            ["pandoc", "-f", "biblatex", "-t", "csljson", "references.bib"]
        )
    )
    return {entry["id"]: entry for entry in entries}


def compare(pages, bibliography):
    sections = re.findall(
        r"\\refsection\{(\d+)\}(.*?)\\endrefsection", Path("book.bbl").read_text(), re.S
    )
    chapters = [html for key, (_, html) in pages.items() if key.isdigit()]
    count = dois = 0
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
        f"Matched {count} references and {dois} DOI links across {len(chapters)} chapters"
    )
