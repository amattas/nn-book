"""The release workflow accepts SemVer. The book displays a shorter label."""

from datetime import date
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
reader_path = "dev" if beta else line
reader_url = f"https://amattas.github.io/nn-book/{reader_path}/"
if r"\href{" + reader_url + "}" not in Path("manuscript/front/guide.tex").read_text():
    raise SystemExit(f"Link the guide to the web edition at {reader_url}")
notices_ref = "main" if beta else tag
if f"/blob/{notices_ref}/THIRD-PARTY-NOTICES.txt" not in Path("manuscript/back/contributors.tex").read_text():
    raise SystemExit("Use the current release tag for the notices link (main during beta)")
errata = re.sub(r"(?m)(?<!\\)%.*", "", Path("manuscript/back/errata.tex").read_text())
headings = re.findall(r"\\(?:sub)*section\*?\{(Version[ ~]+[^}]+)\}", errata, re.I)
if any(re.search(r"beta|alpha|preview|(?:^|[ ~-])rc\d*", h, re.I) for h in headings):
    raise SystemExit("Keep prerelease entries out of the change log")
if beta:
    if not headings and "This page will list corrections" not in errata:
        raise SystemExit("Keep the introductory notice until the first full release")
else:
    if "This page will list corrections" in errata:
        raise SystemExit("Replace the introductory notice for the first full release")
    first = re.fullmatch(
        r"Version[ ~]+" + re.escape(cover) + r"[ ~]+(?:---|—)[ ~]+(\d{4}-\d{2}-\d{2})",
        headings[0] if headings else "",
    )
    if not first:
        raise SystemExit(f"Start the change log with Version {cover} --- YYYY-MM-DD")
    try:
        date.fromisoformat(first[1])
    except ValueError:
        raise SystemExit("Invalid change log date") from None
for filename, label in (("README.md", f"Version {cover}"), ("AGENTS.md", f"**Version {cover}**")):
    if label not in Path(filename).read_text():
        raise SystemExit(f"Expected {label} in {filename}")
print(tag, cover)
