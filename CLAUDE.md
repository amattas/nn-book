# CLAUDE.md

@AGENTS.md

Use the imported instructions for the current release, chapter structure, accessibility, artwork, citations and verification. Keep shared rules in `AGENTS.md`.

## Claude Code workflow

- Load the project skill `/textbook-4c` for the required 4C section workflow in `AGENTS.md`. If unavailable, read `.claude/skills/textbook-4c/SKILL.md` directly. Include that path in each chapter subagent's brief and check section coverage during consolidation. Apply 4C before the final `humanize` pass.
- During consolidation, follow Credits and publication in the imported instructions. Verify the byline, license terms, the web build and the PDF together.
- **Release check.** When finalizing a full release, have the main session update `manuscript/back/errata.tex` and verify the final PDF page before publishing. Follow “Finalizing a release” in the imported instructions. Exclude betas and other prereleases from both errata and change history.

- When revising several chapters, assign one chapter and its matching lab to each chapter subagent. Set the model explicitly. Give each agent the relevant shared instructions, the neighboring openings up to Going deeper and the handoff points. Ask each to trace one example from basic high school CS to the technical analysis.
- Keep shared edits in the main session. Consolidate changes to the template, front matter, timelines, character assets, bibliography, readings, lab runner and results there. Check the openings in sequence with the technical sections hidden. Then read across the chapter boundaries for repeated explanations, missing definitions and inconsistent notation.
- Have a fresh agent verify new or changed citations and DOIs against the sources. Check that each researcher note credits collaborators and links to the correct entry.
- The `PostToolUse` hook in `.claude/settings.json` sends the 4C checklist for teaching material and the `humanize` reminder for book prose after Write or Edit. Follow the imported workflow even when using other tools.
- Follow Build and verify in the main session. Send verbose TeX output to a log and check `build/book.log` for errors, undefined references and overfull boxes. Review the affected pages in `book.pdf` and any regenerated video or character assets. Report the checks and any unresolved issues.
