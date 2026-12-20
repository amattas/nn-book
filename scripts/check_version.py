"""The release workflow accepts SemVer. The book displays a shorter label."""

import json
from pathlib import Path
import re

manifest = json.loads(Path("version.json").read_text())
tag = manifest["version"]
cover = manifest["cover"]
match = re.fullmatch(r"(\d+\.\d+)\.(\d+)(?:-beta(\d+))?", tag)
if not match:
    raise SystemExit("Expected year.minor.patch or year.minor.patch-betaN")
line, patch, beta = match.groups()
expected = line if patch == "0" else f"{line}.{patch}"
if beta:
    expected += " Beta" + ("" if beta == "1" else " " + beta)
if (
    cover != expected
    or r"\newcommand{\bookversion}{" + cover + "}" not in Path("book.tex").read_text()
):
    raise SystemExit(f"Expected {expected} on the cover and in version.json")
if not beta and not re.search(
    r"Version[ ~]+" + re.escape(cover) + r"(?![.\d]| Beta)",
    Path("errata.tex").read_text(),
):
    raise SystemExit("Add this stable version to errata.tex before finalizing")
for filename, label in (("README.md", f"Version {cover}"), ("AGENTS.md", f"**Version {cover}**")):
    if label not in Path(filename).read_text():
        raise SystemExit(f"Expected {label} in {filename}")
print(tag, cover)
