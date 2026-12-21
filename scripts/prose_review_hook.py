"""Return a scoped review reminder for Claude and Codex PostToolUse events."""

import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
FRONT_BACK = {
    "manuscript/front/foreword.tex", "manuscript/front/guide.tex",
    "manuscript/back/concepts.tex", "manuscript/back/contributors.tex", "manuscript/back/errata.tex",
}
TIMELINES = {f"manuscript/timelines/{name}.tex" for name in ("branches", "objectives", "efficiency")}


def reminder(event):
    tool = event.get("tool_name")
    data = event.get("tool_input") or {}
    if tool == "apply_patch":
        paths = re.findall(
            r"^\*\*\* (?:Update File|Add File|Delete File|Move to): (.+)$",
            data.get("command", ""), re.MULTILINE,
        )
        skills = ".agents/skills"
    elif tool in {"Write", "Edit"}:
        paths = [data.get("file_path", "")]
        skills = ".claude/skills"
    else:
        return ""

    prose = set()
    for path in paths:
        target = (Path(event.get("cwd") or ROOT) / path).resolve()
        if not target.is_relative_to(ROOT):
            continue
        name = target.relative_to(ROOT).as_posix()
        if re.fullmatch(r"chapters/[^/]+\.tex", name) or name == "manuscript/back/reference.tex":
            prose.add(name)
        elif name in TIMELINES:
            prose.update([name, "chapters/01.tex"])
        elif name in FRONT_BACK:
            prose.add(name)

    if not prose:
        return ""

    steps = ["Review the affected prose in " + ", ".join(sorted(prose)) + "."]
    if prose - FRONT_BACK:
        steps.append(
            f"Use {skills}/textbook-4c/SKILL.md on each affected numbered teaching "
            "section, including labs. Verify Context (bridge, obstacle, objective), "
            "Concept (intuition, definitions, anchored visual or table), Concrete "
            "(worked reasoning and pitfall) and Check (payoff and active recall). "
            "Keep the reader's progression and skip paths intact. Exclude source "
            "lists and front/back matter from 4C. Report remaining gaps by section."
        )
    steps.append(
        f"Before finishing, apply {skills}/humanize/SKILL.md once per changed "
        "prose file. Preserve the teaching structure, math, TikZ, citations and "
        "LaTeX commands."
    )
    return " ".join(steps)


if __name__ == "__main__":
    message = reminder(json.load(sys.stdin))
    if message:
        print(json.dumps({"hookSpecificOutput": {
            "hookEventName": "PostToolUse", "additionalContext": message,
        }}))
