# AGENTS.md

Instructions for any coding agent working on this repository. `CLAUDE.md` imports this file. Keep shared rules here and reserve `CLAUDE.md` for Claude-specific instructions.

## What this is

*A History of Neural Networks* is a LaTeX textbook with 32 chapters and 32 matching NumPy labs. The six groups in `manuscript/front/navigation.tex` are “Foundations: decisions, vectors and backpropagation”, “Convolution, recurrence and learned features”, “Generating data”, “Attention, tokens and structure”, “Pretraining and scaling up”, and “Feedback, memory, reasoning and what comes next”. Chapter order follows the ideas needed to understand each step. The timelines give publication and release dates.

The current release is **Version 2027.0 Beta**. See Finalizing a release below. Preserve the author's first-person voice and biographical details in `manuscript/front/foreword.tex`. Keep changes within the requested scope. A prose edit alone should leave the template and labs alone.

## Finalizing a release

- Only full releases belong in the errata and change log. Exclude betas and other prereleases from both sections. Keep the introductory notice until the first full release. Track beta feedback in issues.
- When finalizing **every full release**, update `manuscript/back/errata.tex` before publishing. Replace the notice on the first release. Start each entry with \section*{Version <cover> --- YYYY-MM-DD}, newest first. Describe the changes readers will notice. For each verified correction, give the affected full version, chapter and location, correction and fixed version when known. Preserve earlier entries and their literal version numbers.
- Update the notices link in `manuscript/back/contributors.tex` to the release tag. Point the web edition link in `manuscript/front/guide.tex` to the release line (`<year.minor>/`). Use `dev/` during beta. Set the SemVer tag and cover label in `version.json` and match `\bookversion` in `book.tex`. Run `python scripts/check_version.py`. Match the version in `README.md` and this file. Rebuild the PDF, verify the contents link and page number, and compare the final page with the release records. Include it in the release commit.

## Credits and publication

- Apply CC BY-NC-SA 4.0 to the book and original artwork and MIT to the software, including labs. See `LICENSE` for scope. Review `THIRD-PARTY-NOTICES.txt` when changing fonts, citation styles, artwork or published browser assets. Preserve third-party notices, the License and contributing page terms, both license texts in the reader and the MIT notice in standalone lab downloads.

- Keep the byline “Anthony Mattas” on the cover, in PDF metadata and in the reader. The book lists no agent or model credits. Keep “How to contribute” focused on opening issues and submitting pull requests, and keep the permission-to-publish clause in both GitHub templates and `LICENSE`. Ask about book credit and preferred spelling in both templates. When the first outside contribution from someone who opts in is merged, add a Contributors section to `manuscript/back/contributors.tex` and credit each such person once, using their requested public name or handle. If their preference is unclear, leave the name out until confirmed.
- The same LaTeX sources feed the web reader. Map new macros in `web/convert.py`. Update `web/alt.json` when adding, editing or reordering diagrams. Keep the timeline tables, MathML, keyboard navigation, lab downloads, version-specific PDF and citation links available.
- After the PDF build, run `python web/build.py` and `zensical build --clean --strict`. Compare the generated web references with Biber using the built-in check. Check phone and desktop layouts and local fragment links. Keep `build/`, `site/`, `.web-build/` and `preview/local/` out of Git.
- See README.md for Checks, Docs and Release. Pushes to main update dev. Only full releases update stable Pages versions. Run the Release dry run before tagging. Keep publication permissions out of PR builds.

## Readers

Each chapter starts at high school level and builds to master's-level computer science.

1. **High school student with basic CS.** Assume variables, conditionals, loops, lists, and functions. Assume no machine learning, calculus, linear algebra, probability theory, or formal analysis of algorithms. A reader who stops at the math refresher should be able to explain what problem prompted the idea, trace how it works on a small example, and say what it fixes and where it still fails.
2. **Master's student in computer science.** The later sections should let this reader implement the mechanism, justify its behavior, and evaluate its limits. Show the derivation, array shapes, training objective, and computational costs where they apply. Work through a failure case or tradeoff and name the assumptions behind the result.

These readers mark the ends of one progression. Give readers a way to follow every step in between.

- Start with a concrete question in `\lesson`. Walk through a familiar input, the operation, and the result in ordinary language before introducing notation. Define unfamiliar terms as you use them. Let the student predict a result or catch a mistake.
- Carry the example into an algorithm a programmer could implement. Trace what changes in memory, work a small calculation, then give the general rule. Explain why each new abstraction helps before naming it. When you change examples, explain which question demands a new one.
- Build on earlier chapters. Recall a familiar operation in a phrase and spend the space on what changes. Avoid a second introduction after the refresher, repeated summaries, audience labels, and identical section patterns across chapters.
- Place `\brush` after the introductory explanation, at the transition to technical material. Point to the working math reference in Appendix A. The overview may use its timelines and table before this transition.
- Introduce symbols in words, state array shapes, and show the calculus and linear algebra behind the results. Keep the full technical treatment. Use a worked number wherever possible.
- End technical sections with the practical meaning of the result. Make it easy to skip a derivation and return for the lab or the question that leads to the next chapter.
- Assume readers can read a table. Explain what the values mean or ask a question they can answer with the data. Skip directions to read across rows or down columns.
- Prefer familiar programming examples. Explain advanced analogies such as caches or type signatures before relying on them.
- During revision, read across section and chapter boundaries. Repair jumps in difficulty and cut repeated explanations. Check that the math and lab answer the question the reader has been following.

### Required 4C section workflow

Use the project `textbook-4c` skill before planning, drafting, revising or reviewing every numbered teaching section, including labs and Appendix A. Invoke it by name or read `.agents/skills/textbook-4c/SKILL.md` if skill discovery is unavailable. Give chapter subagents the same instruction. Keep Primary reading, Further reading and generated References in their source-list formats.

Apply Context, Concept, Concrete and Check at the reader's current level. All four moves are required. The length and visual counts are targets. Build on the same example across sections, preserve the single Going deeper cue and keep full technical derivations. Use the skill's review pass to check the opening-only path and the direct jump to the lab. For edits, apply `humanize` after 4C and preserve the teaching moves.

The Claude Code and Codex `PostToolUse` hooks call `scripts/prose_review_hook.py` to remind you of these checks. For companion timelines, check the surrounding section in Chapter 1. The agent verifies the substance of each move. Perform the same review for edits made through shell commands, other clients or sessions without enabled hooks. Keep the hook's prose paths aligned with Writing style.

### The first pass through the book

Tell readers in the guide that they can stop partway through a chapter and come back. Give them a concrete stopping point. Once they can trace an example and explain what the method still gets wrong, they have enough to keep reading.

- Treat each opening as part of a continuous history. Before the math refresher, show why the idea mattered and give readers a reason to follow the next development. Leave room for a question. Avoid a formulaic recap or a summary of the next chapter.
- Use the shared Going deeper cue once, through `\brush`. It offers a choice to continue with the math, jump to the lab, or move ahead. Keep the refresher specific to the example. Keep the printed page numbers, PDF links, arrow, and text together so the cue works without color.
- Read the openings in sequence with everything from each cue onward hidden. If a later opening relies on vocabulary, results, or code introduced only in a skipped section, explain the missing idea where the reader needs it. Then read the full chapters and cut any repeated setup.
- Verify that every cue reaches its own lab and the next chapter. The last chapter points to the appendix. Check the links and printed page numbers after the final build.

## Layout

| Path | Role |
|---|---|
| `book.tex` | Root document. Loads the front matter, chapters, appendix and back matter. |
| `book.pdf` | Compiled reading copy. Refresh after changes that affect the book. |
| `build/` | Local XeLaTeX, Biber and MakeIndex files, including `build/book.log` and `build/book.ilg`. |
| `manuscript/contents.tex` | Loads `chapters/01.tex` through `chapters/32.tex` in order. |
| `chapters/NN.tex` | One chapter fragment per file, without a preamble. |
| `manuscript/front/cover.tex` | Cover. |
| `manuscript/front/foreword.tex` | Author's foreword. |
| `manuscript/front/guide.tex` | "How to use this book" and lab setup. |
| `manuscript/front/navigation.tex` | Grouped contents page and chapter colors. |
| `manuscript/timelines/objectives.tex` | Chapter 1 map of training targets. |
| `manuscript/timelines/branches.tex` | Chapter 1 map of architectures. |
| `manuscript/timelines/efficiency.tex` | Chapter 1 map of computing costs. |
| `manuscript/back/reference.tex` | Appendix A, the working math reference and debugging checklist. |
| `manuscript/back/concepts.tex` | Concept index linking openings, methods and labs. |
| `manuscript/back/subject-index.tex` | Alphabetical Index and alternate names. Keep `\index{term}` or `\index{term!subentry}` next to the explanation in running text. Use plain text for both levels. |
| `manuscript/back/contributors.tex` | License and contributing page after the index: how to contribute, license terms, third-party credits. |
| `manuscript/back/DECISIONS.md` | Notes on verifying contributor credits. |
| `manuscript/back/errata.tex` | Final unnumbered page for errata and version history, linked from the contents. |
| `manuscript/style/design.tex` | Shared template for page geometry, fonts, colors, TikZ styles and custom commands. |
| `manuscript/style/characters.tex` | Generated PGF artwork loaded by `manuscript/style/design.tex`. |
| `manuscript/style/subject-index.ist` | MakeIndex style loaded by `latexmkrc`. |
| `sources/readings.csv` | Chapter, attribution, title, URL and prompt for each linked reading. |
| `sources/references.bib` | The single bibliography for every chapter. |
| `sources/timeline-sources.csv` | Sources and date conventions for the main and companion timelines. |
| `labs/NN.py` | Lab for chapter NN. NumPy only, CPU, assertion-checked. |
| `run_labs.py` | Checks lab numbers against `manuscript/contents.tex`, runs each lab in a fresh process and stops at the first failure. |
| `results.txt` | Reference output of a full lab run. |
| `video/timeline.py` | Exports the main timeline as a horizontal overview, a continuous pan and three individual scenes. |
| `preview/character-proposal/` | Character generator, video assets, palette and TeX exporter. Keep this directory when cleaning up previews. |
| `preview/local/` | Local review renders and archives. |
| `web/` | Reader sources, figure descriptions, reference checks and interactive figures. |
| `site/`, `.web-build/` | Generated reader, intermediate files and Zensical output. |
| `.agents/skills/textbook-4c/SKILL.md` | Section design and review for numbered teaching sections. |
| `.agents/skills/humanize/SKILL.md` | Final prose-editing pass for book prose. |
| `fonts/` | IBM Plex Sans (OFL). Do not move or rename. |

## Chapter anatomy

Every chapter uses the commands defined in `manuscript/style/design.tex`. Do not hand-format what a command already does.

1. `\lesson{Title}{Date range}{Opening question}`: creates the chapter and its `ch:N` label.
2. `\brush{...}`: the math refresher after the introductory walkthrough described in Readers.
3. Body sections: the architecture, why it mattered, and the math (derivations, shapes, costs). Section titles are specific to the content, often questions.
4. Figures, normally two per chapter and never none, each a TikZ diagram inside the `visual` environment with a `\caption`. A section can meet its 4C visual target with a table or a new use of an existing diagram. Use the shared styles `box`, `hot`, `flow` and the colors in Style palette and accessibility. No external image files.
5. `\labsection{...}`: describes `labs/NN.py`, what it asserts, and the numbers to expect.
6. Include at least one `\checkit{question}{worked answer}` per chapter. Save these blocks for problems worth pausing over. A prediction in the prose, a figure the reader can test a guess against, or a lab assertion can also supply a section's Check.
7. `\primaryreading`: the quintessential papers, each as `\paper{URL}{Attribution, year}{Title}{Reading prompt}`.
8. `\furtherreading`: one `\further[Chapter N]{bibkey}{what the reader gets}` per entry; see below. The optional argument is for shelf-book chapter pointers.
9. `\nocite{...}` listing the keys of the Primary reading papers, then `\chapterrefs`, which prints the chapter's numbered References section in APA style.

Chapter 1 is the overview: the branching and recombining timeline from the perceptron to multimodal MoE models, plus a recap of the history. Chapter 2 is a worked introduction to math and statistics. Keep its notation sheet on one page and use the same notation in Appendix A. Chapter 19 compares text, image, audio and video tokenization using the same recording. Chapter 32 separates published work from hypotheses and proposes ways to test them.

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
- All entries live in `sources/references.bib`. Keys are first author's family name + year + first significant title word, lowercase ASCII (`vaswani2017attention`). Reuse an existing key; never add a second entry for the same work. If two works would share a key, use the next significant title word, as in `rumelhart1986learning` and `rumelhart1986internal`.
- Each entry carries full authors, year, title in sentence case (brace proper nouns and acronyms: `{BERT}`), venue, volume, number, pages, and `doi` (bare DOI, no URL prefix).
- The shelf books are already in `sources/references.bib`; cite them by their existing keys.
- Prefer the DOI of the published version. When a DOI leads to a paid download, keep the DOI in the bibliography and link the reading to the open proceedings page after verifying the edition and page range. Use an arXiv or author-hosted URL only when there is no DOI, and say so.
- Never invent or guess a citation, DOI, page range, edition, or chapter number. Verify each against the publisher, DOI resolver, or the paper itself. If it cannot be verified, leave it out and flag it.
- Keep `sources/readings.csv` in step with every `\paper` and Further reading entry added, changed, or removed.
- Attribute history carefully. The date in `\lesson` is when an idea changed practice; note earlier roots in the text. The chronology is a learning map, not a priority ruling.
- For recent systems, separate what is published from what is illustrative. Invented numbers used for teaching are labeled as such.

## Labs

- One lab per chapter, same number. NumPy only: no datasets, downloads, GPU, API keys, or deep-learning frameworks.
- Labs isolate one mechanism, often with hand-chosen weights so the math is visible. They are toy models, not reproductions of the research runs.
- Every claim the chapter makes about the lab is checked by an `assert` in the script. Numbers quoted in the chapter text must match the script's output.
- Deterministic: seed any randomness. Keep runtime to seconds.
- When a lab's output changes, regenerate `results.txt` from a full run.

## Build and verify

Build from the repository root. The template in `manuscript/style/design.tex` uses `fontspec` and requires XeLaTeX. A full TeX Live or MacTeX installation includes the tools. `latexmk` runs Biber, MakeIndex and repeat passes, writes `book.pdf` at the root and keeps intermediate files in `build/`.

```bash
latexmk -xelatex -halt-on-error book.tex
```

Labs require Python 3.10+ and NumPy from `requirements.txt`. Use the project conda environment `nn-book` when available, or a compatible non-base conda environment. Keep assertions enabled.

```bash
python run_labs.py
```

Before reporting a change as complete, run these checks.

- Check each affected numbered teaching section against `textbook-4c`. Report any remaining gaps by section. For reviews, stay within the requested scope.
- The `humanize` skill has been applied to every prose file the change touched (see "Writing style").
- Check `build/book.log` for errors, undefined references and overfull boxes. Resolve all errors and undefined references and any overfull boxes introduced by the change.
- Check that `build/book.ilg` reports zero rejected entries and zero warnings. The MakeIndex step in `latexmkrc` enforces both checks.
- `python run_labs.py` ends with `All 32 labs passed.`
- For any chapter with changed figures or layout, open the PDF and look at the affected pages.
- Check all 64 Going deeper destinations and printed page numbers after pagination changes. Check linked years against the correct chapter bibliography. Compare each chapter's primary and further reading entries with its zero-padded rows in `sources/readings.csv`.
- Keep the lab count and release instructions in this file and `README.md` current. Verify each project skill matches its Claude copy byte for byte.

## Adding or reordering a chapter

1. Copy an existing chapter fragment as the starting point and add the matching `labs/NN.py`.
2. Update `manuscript/contents.tex` and the groups in `manuscript/front/navigation.tex`.
3. Check the numbered labs against `manuscript/contents.tex`. Update the last chapter in `\brush` and the reading guide.
4. Renumbering shifts every `ch:N` label, lab filename, `sources/readings.csv` chapter number, and cross-reference ("Chapter 14"). Search for all of them.
5. Add the chapter to the timeline in `chapters/01.tex` and, where relevant, the companion maps of targets, architectures and efficiency. For a foundations chapter, link it from the opening and guide. Keep the main map and video in sync.

## Timeline and video

- In `chapters/01.tex`, edit each `\itemrow` once inside `\milestones`. It supplies the row, horizontal offset, label side, color, month and two-digit year, improvement name, chapter number and explanation. The map and its reference table share those records. Name the improvement on the map and explain the model or experiment in the table. Identify preprints, releases and hypotheses accurately.
- Keep the 31 milestones distinct from the 32 chapters. Several milestones can point to one chapter. If the event count or order changes, review the TikZ paths, marker positions, video scene boundaries, date range and label offsets. The exporter parses the first TikZ diagram and the literal row syntax.
- The dashed research frontier marks the recent work highlighted in this version. Set `\frontierrow` between two milestones and `\frontieryears` to the covered years in Chapter 1. The video exporter reads both values. Check the horizontal print divider and vertical video divider against the surrounding labels.
- Run `python video/timeline.py` with FontTools after changes to the main map, palette or fonts. Keep `video/timeline.svg` as one wide branching diagram on a white 1920 × 1080 frame. Check the 5760 × 1080 pan and each of the three 1920 × 1080 scenes for cropped labels and continuity. Refresh the PNGs with `rsvg-convert -w 3840 video/timeline.svg -o video/timeline-4k.png` and `rsvg-convert video/timeline-pan.svg -o video/timeline-pan.png`.

## Style palette and accessibility

Keep all cover headings white on deep navy with thin multicolored connections. Keep the named colors and reusable commands in `manuscript/style/design.tex`. Use a white page, dark type, and bright accents. Reuse the same role throughout a figure and its key. Each companion timeline has its own labeled key.

| Color | Hex | Chapter use | History map marker and role |
|---|---|---|---|
| `ink` | #182C3D | Body text, axes, and outlines | |
| `navy` | #10273C | Headings and text on light fills | |
| `covernavy` | #050E2B | Cover background and node centers | |
| `cobalt` | #204DA4 | Links and citations outside the contents page | |
| `teal` | #006E70 | Occasional figure details and timeline dates | |
| `rust` | #AB431D | Emphasis outlines and comparison paths | |
| `coral` | #FF7A33 | Part I and tinted operation boxes | Circle, main path |
| `jade` | #2DD4BF | Solutions and tinted data boxes | Up triangle, vision |
| `sky` | #4DA8FF | Part II and math refresher | Square, text |
| `sun` | #FFC233 | Part V and Try it | Hexagon, generation |
| `iris` | #B197FC | Part IV and sequence models | Diamond, memory and sequences |
| `rose` | #F77FB4 | Part VI and expert routing | Pentagon, experts |
| `lime` | #9BD63F | Part III and learning from outcomes | Down triangle, feedback |
| `slate` | #9AA8BC | Graph models | Wide rectangle, graphs |
| `plum` | #7A5C9E | Repeated blocks | Star, loops |
| `mist` | #E2F2EF | Light background | |
| `mint` | #62E3CA | Light accents on navy | |
| `apricot` | #FF9868 | Warm details in worked examples | |

- In `manuscript/front/navigation.tex`, `\groupname{color}{Roman numeral}{title}` sets the accent for the following entries. Each `\entry` registers its chapter color for the chapter label, section numbers and running rule. Keep the appendix slate. Use ink for contents links and navy for headers, dates and figure labels. Preserve the numbered bands, dotted leaders and right-aligned page numbers in grayscale.
- Choose the shared TikZ style by what a node represents. `box` for data, `hot` for a highlighted operation, `wordbox` for text, `statebox` for memory, `expertbox` for experts, `samplebox` for samples, `rewardbox` for rewards. Use `signal` and `comparison` for bright curves with dark edges. Distinguish series with labels, markers or dashes.
- Use `\accentlabel` for labeled highlights. Keep the text in navy on light tints. Use a pale tint of plum under dark text. Reserve white text for verified dark backgrounds.
- Aim for at least 4.5:1 contrast for text and 3:1 for meaningful graphic boundaries against adjacent backgrounds. Check the actual mixed colors. Give bright paths a dark edge with `edged`. Keep gaps visible where paths cross.
- Pair color with words, marker shapes, line patterns, or position. Name the quantity or landmark in prose. Use the same markers in the figure, key, and table. For example, the square on the history map marks text and the square on the objectives map marks reconstruction.
- Inspect changed pages at reading size in color and grayscale. Trace each path and match its labels without relying on hue. Check red-green and blue-yellow color vision simulations when adding or changing a palette. Fix ambiguous crossings, faint labels, and missing distinctions before delivery.

## Characters

- Use `\historynote{portrait}{color}{name}{bibkey}{text}` for a sourced history note. The year links to the paper in the chapter references. Credit collaborators and distinguish the historical result from the classroom example. Keep invented dialogue out of the portraits.
- Use `\readerpair{thought}{reply}` sparingly. Mina thinks aloud and Leo responds. Give readers a prediction to make or a small experiment to try. Cut nearby prose that gives away the answer. Keep each bubble to three short lines.
- Use one researcher portrait per chapter at most, from the approved cast: `frank` (Rosenblatt, Ch. 3), `karen` (Spärck Jones, Ch. 4), `john` (Hopfield, Ch. 5), `geoffrey` (Hinton, Ch. 6), `fei` (Li, Ch. 7), `jeffrey` (Elman, Ch. 8), `sepp` (Hochreiter, Ch. 10), `yoshua` (Bengio, Ch. 11), `kaiming` (He, Ch. 13), `diederik` (Kingma, Ch. 14), `ian` (Goodfellow, Ch. 15), `jascha` (Sohl-Dickstein, Ch. 16), `dzmitry` (Bahdanau, Ch. 17), `keyulu` (Xu, Ch. 20), `mathilde` (Caron, Ch. 22; a neutral figure, since no public photo was found), `ashish` (Vaswani, Ch. 21), `paul` (Christiano, Ch. 28), `albert` (Gu, Ch. 29) and `david` (Silver, Ch. 31). The author approves each new likeness; `preview/character-proposal/export_tex.py` exports only the ids in its `APPROVED` list. Introduce fictional readers Mina and Leo in the guide. Keep bubble text selectable in the PDF.
- Edit `preview/character-proposal/draw.cjs` for changes to the cast, clothing, hair, skin tones or bubbles. From the repository root, run `node preview/character-proposal/draw.cjs` with librsvg installed, then `python3 preview/character-proposal/export_tex.py`. Commit the updated SVGs, PNGs, palette files and generated `manuscript/style/characters.tex` together. Check portrait colors, bubble fit and source links after rebuilding.

## Figures

Figures should be something a reader wants to look at, not boxes joined by straight arrows.

- Show flow with curved, weighted paths. Branches that split and merge (the Chapter 1 timeline, `manuscript/timelines/objectives.tex`, any lineage or data-flow figure) are drawn as smooth bands or Bézier curves whose width or color carries meaning, in the manner of a Sankey or alluvial diagram, not as elbowed connector lines.
- Let the reader follow one example through a change. Show the input and result together when the difference is hard to picture. Use the caption to point to the evidence or ask a question the reader can answer from the drawing.
- Keep each visual’s permanent `% figure-id: NN-name` comment immediately after `\begin{visual}`. Use that ID for its web diagram, description, and exercise, even when its position changes.
- One idea per figure. Generous whitespace, a clear reading direction, few labels, and labels placed on or beside what they name rather than in a legend.
- Use the palette for meaning, consistently across the book: one hue per lineage or role, bright fills and dark outlines. Keep labels in ink or navy. Avoid decorative color changes and pure black lines.
- Architecture figures show shapes and data movement: tensors as blocks with their dimensions, operations as the links between them.
- Put reusable styles in `manuscript/style/design.tex` (`\tikzset`), not in each chapter.
- Use the Chapter 1 timeline and `manuscript/timelines/objectives.tex` as references. Keep one milestone per row in date order. Show only the name and month/year on the map. Put details and chapter links in the table or in separate columns. Use `waypoint` and `\lanedot` for matching markers and `\event` for compact companion maps via `\maprow`. Verify dates against the publisher or preprint record.
- Every figure is checked in the compiled PDF at page size. Overlapping labels, clipped nodes, and text below about 7pt are defects.

## Writing style

- **Always run the `humanize` skill on book prose.** Invoke it by name if your client loads skills. Otherwise read and follow `.agents/skills/humanize/SKILL.md`. Apply it once per changed prose file before reporting the work done, and say in your report that you did. Leave math, TikZ, citations and LaTeX commands alone. This applies to all of the following files.
  - Chapters in `chapters/` and companion maps in `manuscript/timelines/`.
  - `manuscript/front/foreword.tex` and `manuscript/front/guide.tex`.
  - `manuscript/back/contributors.tex`, `manuscript/back/errata.tex`, `manuscript/back/concepts.tex` and `manuscript/back/reference.tex`.
- For both `textbook-4c` and `humanize`, edit `.agents/skills/<name>/SKILL.md` and copy it to `.claude/skills/<name>/SKILL.md`. Keep each pair byte-identical and use plain files without symlinks.
- Direct, concrete, second person where it helps. Short sentences. No filler, no hype.
- Show a worked number next to every formula that admits one.
- Keep notation consistent with `manuscript/back/reference.tex` and earlier chapters; define anything new.
- Chapters are written independently (one author or agent per chapter), then consolidated: after drafting, check cross-references, notation, and that each chapter's ending hands off to the next.
- Do not change `manuscript/style/design.tex` to solve a one-chapter problem. If a new command is needed, add it to `manuscript/style/design.tex` and use it everywhere it applies.
