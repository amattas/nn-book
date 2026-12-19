# CLAUDE.md

@AGENTS.md

Use the imported instructions for the current release, chapter structure, accessibility, artwork, citations and verification. Keep shared rules in `AGENTS.md`.

## Claude Code workflow

- During consolidation, follow Credits and publication in the imported instructions. Verify human and model credits, the web build and the PDF together.
- **Release check.** When finalizing a full release, have the main session update `errata.tex` and verify the final PDF page before publishing. Follow “Finalizing a release” in the imported instructions. Exclude betas and other prereleases from both errata and change history.

- When revising several chapters, assign one chapter and its matching lab to each chapter subagent. Set the model explicitly. Give each agent the relevant shared instructions, the neighboring openings up to Going deeper and the handoff points. Ask each to trace one example from basic high school CS to the technical analysis.
- Keep shared edits in the main session. Consolidate changes to the template, front matter, timelines, character assets, bibliography, readings, lab runner and results there. Check the openings in sequence with the technical sections hidden. Then read across the chapter boundaries for repeated explanations, missing definitions and inconsistent notation.
- Have a fresh agent verify new or changed citations and DOIs against the sources. Check that each researcher note credits collaborators and links to the correct entry.
- The PostToolUse hook in `.claude/settings.json` reminds you about prose edits made with Write or Edit. Apply the project humanize skill once per changed prose file, including edits made through other tools. Keep the hook's file list aligned with the shared Writing style section.
- Follow Build and verify in the main session. Send verbose TeX output to a log and inspect it for errors, undefined references and overfull boxes. Review the compiled pages and regenerated video or character assets when affected. Report the checks and any unresolved issues.
