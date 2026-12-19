# AGENTS.md

Instructions for any coding agent working on this repository. `CLAUDE.md` imports this file; keep shared rules here and put nothing in `CLAUDE.md` that another agent would also need.

## What this is

*A History of Neural Networks*: a LaTeX textbook that traces the field from the single perceptron to today's multimodal mixture-of-experts models, with a closing chapter on open research. Each chapter covers one major step (an architecture, or an enabling technique such as tokenizers and vectorizers), in the order the idea changed practice. Every chapter has a matching NumPy lab.

## Readers

Write every chapter for two readers at once.

1. **General programmer.** Can read a loop, debug a program and reason about runtime. No assumed calculus or linear algebra. This reader must be able to follow each chapter's motivation, the architecture, why it mattered, and how it leads to the next chapter, without working the derivations.
2. **BS/MS in computer science, rusty on math.** Wants the actual mechanics: shapes, gradients, objective functions, complexity, parameter counts, and the failure mode that motivated the next idea.

How to serve both:

- Open with a concrete question and a plain-language intuition before any symbol. The `\lesson` opening question and the first paragraphs must stand alone for reader 1.
- Introduce every symbol in words when it first appears. State the shape of every array.
- Put prerequisites in the `\brush` math refresher, and point to the appendix (`reference.tex`) rather than re-deriving basics.
- Then go deep: full derivations with the calculus and linear algebra shown, not asserted. Do not water down the math to serve reader 1; layer it after the intuition.
- Prefer programming analogies (state machines, symbol tables, caches, type signatures) over biological ones.
- Each section should end at a point where reader 1 can skip ahead without losing the thread.

## Layout

| Path | Role |
|---|---|
| `book.tex` | Root document. Front matter, `contents.tex`, appendix. |
| `design.tex` | Page geometry, fonts, colors, TikZ styles, and all custom commands. The template. |
| `cover.tex`, `guide.tex`, `navigation.tex` | Cover, "How to use this book", grouped contents page. |
| `contents.tex` | `\input`s `chapters/01.tex` … `chapters/26.tex` in order. |
| `objectives.tex` | Companion timeline ("who supplies the target?"). |
| `chapters/NN.tex` | One chapter fragment each. No preamble. |
| `reference.tex` | Appendix A: working math reference and debugging checklist. |
| `labs/NN.py` | Lab for chapter NN. NumPy only, CPU, assertion-checked. |
| `run_labs.py` | Runs every lab in a fresh process; stops at first failure. Chapter count is hard-coded. |
| `results.txt` | Reference output of a full lab run. |
| `readings.csv` | Every linked reading: chapter, attribution, title, URL, reading prompt. |
| `references.bib` | The single bibliography for every chapter. |
| `.claude/skills/humanize/SKILL.md` | Prose-editing rules every agent applies to book prose. |
| `fonts/` | IBM Plex Sans (OFL). Do not move or rename. |

## Chapter anatomy

Every chapter uses the commands defined in `design.tex`. Do not hand-format what a command already does.

1. `\lesson{Title}{Date range}{Opening question}`: creates the chapter and its `ch:N` label.
2. `\brush{...}`: the math to brush up on for this chapter.
3. Body sections: the architecture, why it mattered, and the math (derivations, shapes, costs). Section titles are specific to the content, often questions.
4. Figures, normally two per chapter and never none, each a TikZ diagram inside the `visual` environment with a `\caption`. Use the shared styles `box`, `hot`, `flow` and the palette colors (`ink`, `navy`, `teal`, `rust`, `mist`, `mint`, `apricot`). No external image files.
5. `\section{Lab: ...}`: describes `labs/NN.py`, what it asserts, and the numbers to expect.
6. `\checkit{question}{worked answer}`: at least one per chapter.
7. `\section{Primary reading}`: the quintessential papers, each as `\paper{URL}{Attribution, year}{Title}{Reading prompt}`.
8. `\section{Further reading}`: one `\further[Chapter N]{bibkey}{what the reader gets}` per entry; see below. The optional argument is for shelf-book chapter pointers.
9. `\nocite{...}` listing the keys of the Primary reading papers, then `\chapterrefs`, which prints the chapter's numbered References section in APA style.

Chapter 1 is the overview: the branching and recombining timeline from the perceptron to multimodal MoE models, plus a recap of the history. Chapter 26 is the outlook; forecasts are labeled as hypotheses.

## Further reading

Each chapter's Further reading section points the reader to deeper material. Draw from:

- Peer-reviewed papers, ACM and IEEE first, other venues where they are the better source. Always include the DOI.
- The common reference shelf below, cited with chapter or section numbers so the pointer is usable.

Common reference shelf (use these editions unless the repo records a different one):

- Deisenroth, M. P., Faisal, A. A., & Ong, C. S. (2020). *Mathematics for machine learning*. Cambridge University Press. https://doi.org/10.1017/9781108679930
- Russell, S., & Norvig, P. (2021). *Artificial intelligence: A modern approach* (4th ed.). Pearson.
- Strang, G. (2023). *Introduction to linear algebra* (6th ed.). Wellesley-Cambridge Press.
- Stewart, J., Clegg, D., & Watson, S. (2020). *Calculus* (9th ed.). Cengage.
- Knuth, D. E. (1997–2022). *The art of computer programming* (Vols. 1–4B). Addison-Wesley.

Do not force these in. Cite a shelf book only where a specific chapter or section genuinely helps with that chapter's material (for example Strang for SVD under latent semantic analysis, Stewart for the chain rule under backpropagation, Knuth for random numbers or searching). A chapter with no good Knuth pointer has no Knuth pointer. One line per entry saying what the reader gets from it.

## References and citations

- APA 7th edition, generated by `biblatex` (`style=apa`, `biber` backend, one reference section per chapter). Never hand-format a reference in a chapter.
- All entries live in `references.bib`. Keys are first author's family name + year + first significant title word, lowercase ASCII (`vaswani2017attention`). Reuse an existing key; never add a second entry for the same work.
- Each entry carries full authors, year, title in sentence case (brace proper nouns and acronyms: `{BERT}`), venue, volume, number, pages, and `doi` (bare DOI, no URL prefix).
- The shelf books are already in `references.bib`; cite them by their existing keys.
- Prefer the DOI of the published version. Use an arXiv or author-hosted URL only when there is no DOI, and say so.
- Never invent or guess a citation, DOI, page range, edition, or chapter number. Verify each against the publisher, DOI resolver, or the paper itself. If it cannot be verified, leave it out and flag it.
- Keep `readings.csv` in step with every `\paper` and Further reading entry added, changed, or removed.
- Attribute history carefully. The date in `\lesson` is when an idea changed practice; note earlier roots in the text. The chronology is a learning map, not a priority ruling.
- For recent systems, separate what is published from what is illustrative. Invented numbers used for teaching are labeled as such.

## Labs

- One lab per chapter, same number. NumPy only: no datasets, downloads, GPU, API keys, or deep-learning frameworks.
- Labs isolate one mechanism, often with hand-chosen weights so the math is visible. They are toy models, not reproductions of the research runs.
- Every claim the chapter makes about the lab is checked by an `assert` in the script. Numbers quoted in the chapter text must match the script's output.
- Deterministic: seed any randomness. Keep runtime to seconds.
- When a lab's output changes, regenerate `results.txt` from a full run.

## Build and verify

Book (XeLaTeX is required because `design.tex` uses `fontspec`; `latexmk` runs `biber` and the repeat passes itself; a full TeX Live or MacTeX install has everything needed):

```bash
latexmk -xelatex -halt-on-error book.tex
```

Labs (Python 3.10+, NumPy; use the project conda env, not base):

```bash
python run_labs.py
```

Before calling a change done:

- The book compiles with no errors, no undefined references, and no overfull boxes introduced by the change.
- `python run_labs.py` ends with `All 26 labs passed.`
- For any chapter with changed figures or layout, open the PDF and look at the affected pages.

## Adding or reordering a chapter

1. Copy an existing chapter fragment as the starting point and add the matching `labs/NN.py`.
2. Update `contents.tex` and the groups in `navigation.tex`.
3. Update the range and the final message in `run_labs.py`, and the chapter lists in `guide.tex`.
4. Renumbering shifts every `ch:N` label, lab filename, `readings.csv` chapter number, and cross-reference ("Chapter 14"). Search for all of them.
5. Add the chapter to the timeline in `chapters/01.tex` and, where relevant, `objectives.tex`.

## Figures

Figures should be something a reader wants to look at, not boxes joined by straight arrows.

- Show flow with curved, weighted paths. Branches that split and merge (the Chapter 1 timeline, `objectives.tex`, any lineage or data-flow figure) are drawn as smooth bands or Bézier curves whose width or color carries meaning, in the manner of a Sankey or alluvial diagram, not as elbowed connector lines.
- One idea per figure. Generous whitespace, a clear reading direction, few labels, and labels placed on or beside what they name rather than in a legend.
- Use the palette for meaning, consistently across the book: one hue per lineage or role, soft fills, darker strokes of the same hue. No rainbow, no pure black lines.
- Architecture figures show shapes and data movement: tensors as blocks with their dimensions, operations as the links between them.
- Put reusable styles in `design.tex` (`\tikzset`), not in each chapter.
- Every figure is checked in the compiled PDF at page size. Overlapping labels, clipped nodes, and text below about 7pt are defects.

## Writing style

- Apply the humanize skill (`.claude/skills/humanize/SKILL.md`) to all prose you write or change in `chapters/`, `guide.tex`, `objectives.tex`, and `reference.tex`, before the work is reported done. Read that file first if your tool does not load skills. Leave math, TikZ, citations, and LaTeX commands alone.
- Direct, concrete, second person where it helps. Short sentences. No filler, no hype.
- Show a worked number next to every formula that admits one.
- Keep notation consistent with `reference.tex` and earlier chapters; define anything new.
- Chapters are written independently (one author or agent per chapter), then consolidated: after drafting, check cross-references, notation, and that each chapter's ending hands off to the next.
- Do not change `design.tex` to solve a one-chapter problem. If a new command is needed, add it to `design.tex` and use it everywhere it applies.
