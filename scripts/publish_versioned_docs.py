"""Publish a tested reader artifact to a versioned gh-pages branch with mike."""

import json
import re
from pathlib import Path
import subprocess
import sys


def run(*args):
    subprocess.run(args, check=True)


def publish(version):
    previous = subprocess.run(
        ["git", "show", "gh-pages:versions.json"], capture_output=True, text=True
    )
    existing = json.loads(previous.stdout) if not previous.returncode else []
    stable = [
        v["title"] for v in existing if re.fullmatch(r"\d+\.\d+\.\d+", v["title"])
    ]

    def number(tag):
        return tuple(map(int, tag.split(".")))

    if not Path("site/book.pdf").is_file() or not Path("site/index.html").is_file():
        raise SystemExit("Missing reader artifact")
    args = [
        "mike",
        "deploy",
        "--ignore-remote-status",
        "--alias-type",
        "redirect",
        "--update-aliases",
    ]
    if version == "dev":
        run(*args, "dev")
    else:
        if not re.fullmatch(r"\d+\.\d+\.\d+", version):
            raise SystemExit("Only stable releases receive a versioned Pages path")
        line = version.rsplit(".", 1)[0]
        if any(
            v.rsplit(".", 1)[0] == line and number(v) > number(version) for v in stable
        ):
            raise SystemExit("Refusing to replace a newer patch")
        stable.append(version)
        aliases = [version]
        if max(stable, key=number) == version:
            aliases.append("latest")
        run(*args, "--title", version, line, *aliases)
    run("mike", "set-default", "--ignore-remote-status", "latest" if stable else "dev")


if __name__ == "__main__":
    publish(sys.argv[1])
