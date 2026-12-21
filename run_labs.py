# SPDX-License-Identifier: MIT
"""Run the labs in fresh processes with assertions enabled."""
import argparse
import difflib
import os
import re
from pathlib import Path
import subprocess
import sys


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare output with results.txt")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               PYTHONIOENCODING="utf-8", MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    env.pop("PYTHONOPTIMIZE", None)
    # Check a child because the parent may itself have been launched with -O.
    probe = subprocess.run([sys.executable, "-c", "import sys; sys.exit(sys.flags.optimize)"],
                           env=env)
    if probe.returncode:
        sys.exit("The lab interpreter needs assertions enabled")
    output = []
    labs = sorted((root / "labs").glob("[0-9][0-9].py"))
    contents = root / "manuscript/contents.tex"
    expected = re.findall(r"\\input\{chapters/(\d+)\}", contents.read_text(encoding="utf-8"))
    if not expected or [path.stem for path in labs] != expected:
        sys.exit("Lab numbers do not match manuscript/contents.tex")
    for path in labs:
        heading = f"\n--- {path.name} ---\n"
        print(heading, end="", flush=True)
        result = subprocess.run([sys.executable, str(path)], cwd=root, env=env,
                                stdout=subprocess.PIPE, encoding="utf-8")
        print(result.stdout, end="", flush=True)
        if result.returncode:
            sys.exit(f"Lab {path.stem} failed")
        output.extend((heading, result.stdout))

    success = f"All {len(labs)} labs passed.\n"
    if args.check:
        expected = (root / "results.txt").read_text(encoding="utf-8")
        actual = "".join(output) + success
        if actual != expected:
            sys.stderr.writelines(difflib.unified_diff(
                expected.splitlines(True), actual.splitlines(True), "results.txt", "current"))
            sys.exit("Lab output differs from results.txt")
    print(success, end="")


if __name__ == "__main__":
    main()
