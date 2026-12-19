# CLAUDE.md

@AGENTS.md

The project rules live in `AGENTS.md` (imported above) so every agent reads the same thing. Only Claude-specific notes go below.

## Claude Code notes

- **One subagent per chapter.** When drafting or revising several chapters, dispatch one subagent per chapter so each has enough context to go deep. Give each the chapter number, its neighbors' titles and handoff points, the "Chapter anatomy", "Readers", and "References and citations" sections of `AGENTS.md`, and the done-criteria in "Build and verify". Set `model` explicitly. Two agents never edit the same file; shared files (`design.tex`, `contents.tex`, `navigation.tex`, `readings.csv`, `run_labs.py`) are edited only by the main session during consolidation.
- **Consolidate in the main session.** After chapter agents finish: merge `readings.csv` rows, check cross-references and notation across chapters, rebuild the whole book, run all labs.
- **Verify citations with a fresh agent.** Reference lists and DOIs get an independent verification pass (resolve each DOI, confirm authors, year, title, venue) before the work is reported done. Treat unverifiable entries as defects.
- **Humanize hook.** `.claude/settings.json` has a PostToolUse hook that reminds you to run the `humanize` skill after any edit to `chapters/*.tex`, `guide.tex`, `objectives.tex`, or `reference.tex`. Act on it once per file before finishing, not after every edit.
- **Python environment.** Use the conda env `nn-book` (create it with the newest Python that satisfies `requirements.txt` if it does not exist). Never base, venv, or system pip.
- **Build output.** Redirect `latexmk`/`xelatex` output to a log file and grep it for errors, undefined references, and overfull boxes; do not stream the full log.
- **Scope.** Prose-only requests do not change `design.tex` or labs. Ask before renumbering chapters or restructuring the template.
