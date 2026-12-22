# A History of Neural Networks
By Anthony Mattas · Version 2027.0 Beta

[Download the PDF](book.pdf) · [License and contributing](manuscript/back/contributors.tex)

## Licenses

The book and original artwork use [CC BY-NC-SA 4.0](LICENSES/CC-BY-NC-SA-4.0.txt), which allows free noncommercial use. The author keeps the right to sell the book. The labs, code examples, and tooling use [MIT](LICENSES/MIT.txt). See [LICENSE](LICENSE) for scope and [third-party notices](THIRD-PARTY-NOTICES.txt) for external credits and licenses.

## Reading paths
Start with the opening example of each chapter. At Going deeper, follow the math, jump to the lab or continue to the next chapter. Chapter 2 has a one-page notation sheet. Chapter 19 compares text, image, audio and video tokens using the same one-second recording.

Look up a name or term in the alphabetical Index. The Concept index links each topic to the chapter opening, the section that explains the method, and the chapter's lab.

## Read and edit
Build from the repository root with a recent TeX Live or MacTeX installation. Let latexmk run XeLaTeX, Biber and MakeIndex and resolve the links.

    latexmk -xelatex -halt-on-error book.tex

The build leaves [book.pdf](book.pdf) beside [book.tex](book.tex) and writes logs and intermediate files to `build/`. In Overleaf, choose XeLaTeX and set `book.tex` as the main document. Keep the folder structure intact. A full recent TeX Live installation includes Latin Modern and the packages used in [the template](manuscript/style/design.tex). The [fonts folder](fonts/) contains IBM Plex Sans and its Open Font License.

### Where to edit

| To change | Open |
|---|---|
| A chapter or its lab | Match the numbers in [chapters/](chapters/) and [labs/](labs/), for example [Chapter 1](chapters/01.tex) and [Lab 1](labs/01.py). |
| Chapter order or groups | [manuscript/contents.tex](manuscript/contents.tex) loads Chapters 1 through 32. [Navigation](manuscript/front/navigation.tex) groups them on the contents page. |
| Opening pages | [Cover](manuscript/front/cover.tex), [foreword](manuscript/front/foreword.tex) and [reading guide](manuscript/front/guide.tex) in [manuscript/front/](manuscript/front/). |
| Timelines | [Chapter 1](chapters/01.tex) contains the main map. [Training targets](manuscript/timelines/objectives.tex), [architectures](manuscript/timelines/branches.tex) and [computing costs](manuscript/timelines/efficiency.tex) have companion maps. Check dates against [the timeline sources](sources/timeline-sources.csv). |
| Appendix and indexes | [Math and debugging](manuscript/back/reference.tex), [Concept index](manuscript/back/concepts.tex) and [alphabetical Index](manuscript/back/subject-index.tex) in [manuscript/back/](manuscript/back/). |
| License and corrections | [License and contributing](manuscript/back/contributors.tex) gives the terms and how to contribute. [Errata and change log](manuscript/back/errata.tex) closes the book and covers full releases only. |
| Page layout, type, colors or shared commands | [manuscript/style/design.tex](manuscript/style/design.tex) defines the page, chapter and figure styles. |
| Citations and reading prompts | [sources/references.bib](sources/references.bib) supplies every chapter's bibliography. [sources/readings.csv](sources/readings.csv) lists linked readings by chapter with their prompts. Some papers recur across chapters and some hosts require institutional access. |

For the alphabetical Index, put `\index{term}` or `\index{term!subentry}` beside the explanation in a paragraph. Use plain text in the marker. Add alternate names in [the index source](manuscript/back/subject-index.tex). The project [latexmkrc](latexmkrc) loads [the MakeIndex style](manuscript/style/subject-index.ist) to group entries by letter.

To opt into book credit, give your preferred name or handle in the [issue template](.github/ISSUE_TEMPLATE/book.md) or [pull request template](.github/pull_request_template.md).

## Character artwork

The book draws its portraits and bubbles from [manuscript/style/characters.tex](manuscript/style/characters.tex). The file contains native PGF rectangles, so a normal book build needs only the usual TeX tools. For a character redesign, edit [the drawing script](preview/character-proposal/draw.cjs) and run these commands from the repository root with Node.js, librsvg and Python installed.

    node preview/character-proposal/draw.cjs
    python3 preview/character-proposal/export_tex.py

The first command refreshes the SVG and PNG artwork for video. The second generates `manuscript/style/characters.tex` from the same SVG rectangles. Rebuild the book and check the researcher notes and dialogue at page size. Store local renders in `preview/local/`. Keep the [character source files](preview/character-proposal/) when cleaning up previews.

## Run the labs
Use Python 3.10 or later with NumPy 1.24 or later. CI runs every lab on Python 3.10 with NumPy 1.24 on Linux and Windows and checks the reference output on Python 3.12 with NumPy 2.5.4 on Linux. No dataset downloads, GPU or API keys required.

    python -m pip install -r requirements.txt
    python labs/19.py
    python run_labs.py

The runner starts a fresh process with assertions enabled for each chapter. Use `python run_labs.py --check` to compare the output with `results.txt`, recorded on Python 3.14.10 with NumPy 2.5.4. A successful run ends with `All 32 labs passed.` The comparison is exact. Even a rounding difference in the last digit can fail it when every assertion passes. Below the first `@@` line, `-` marks the saved output and `+` marks your run. The labs isolate mechanisms and often use hand-chosen weights to make the math visible. They do not reproduce the full research training runs.

## Extend the book
Copy a chapter fragment, change its `\lesson` heading and supply a matching lab. Update [the chapter list](manuscript/contents.tex) and [the grouped contents page](manuscript/front/navigation.tex). The runner checks the lab numbers against the chapter list. When adding chapters, update the final chapter number in the [Going deeper cue](manuscript/style/design.tex) and the [reading guide](manuscript/front/guide.tex).

Use the `visual` environment around TikZ diagrams. Give each `\checkit` command a question and a worked answer. Each `\paper` command takes a URL, attribution, title and reading prompt.

## Build the web reader

Install Python 3.12+, Pandoc 3, Poppler (including `pdftocairo`), and the TeX tools above. Build the PDF first. The reader uses `build/book.aux` for figure and section numbers, reads the index from `build/book.idx` and `build/book.ind`, and checks references against `build/book.bbl`. Run these commands from the repository root.

    python -m pip install -r requirements-docs.txt
    python web/build.py
    zensical build --clean --strict
    python -m http.server 8000 --bind 127.0.0.1 --directory site

Open [the local reader](http://127.0.0.1:8000/) or open `site/index.html` offline. The web build keeps intermediate files in `.web-build/`. The version menu appears on versioned Pages paths with a parent `versions.json`. Every page offers its own copy of the PDF.

Pandoc converts LaTeX to reflowable HTML and MathML. XeLaTeX renders each TikZ drawing and Poppler exports it as SVG. Each drawing opens at full size. Use the drawing's permanent `figure-id` for its description in `web/alt.json`. Check captions and keyboard access on a phone-sized screen.

The web build runs Pandoc citeproc on [sources/references.bib](sources/references.bib) with the bundled [APA 7 style](web/apa.csl) from the [Citation Style Language project](https://github.com/citation-style-language/styles/blob/master/apa.csl). The style retains its authors' [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) license. IBM Plex Sans retains its [Open Font License](fonts/OFL.txt).

The build compares the reference keys in each chapter against Biber, checks the DOI targets and tests internal links and fragment IDs. It also matches the readings against [sources/readings.csv](sources/readings.csv). The offline file [web/doi-records.json](web/doi-records.json) stores author surnames, title, year and venue from Crossref or DataCite by lowercase DOI. When adding a DOI, include its registry record in this file. A missing record fails the build. The build prints catalog differences for review because accents, name particles and proceedings titles vary across sources.

To test the 65 interactive figures, install Playwright and its Chromium browser in a development environment, build the reader and run `node web/check-experiments.cjs`. Each entry in web/experiment-cases.json gives the expected result or a distinctive part of it at the initial settings. The test changes controls and resets each figure at phone and desktop widths.

## GitHub Actions and Pages

Checks runs on pull requests and pushes to main. It validates version.json, runs the labs, builds the PDF and reader, checks strict Zensical packaging, and uploads book-pdf and reader artifacts. Pull request jobs have read-only permissions. Main also calls Docs, which packages the tested reader with Zensical and mike and pushes gh-pages. The workflow explicitly requests a Pages build when Pages is enabled.

For a public repository such as amattas/nn-book, enable GitHub Actions and access to the shared mattas-net/.github release workflow. After the first successful main build creates gh-pages, open Settings → Pages → Deploy from a branch. Select gh-pages and the root folder. The site uses relative links and works under a repository subpath.

The dev path follows main. Before the first stable release, the root opens dev. Each stable line keeps its newest patch at a path such as 2027.0/. The latest alias points to the highest stable line and becomes the default. The menu preserves the current chapter and section across matching versions. Earlier patch URLs follow the line. Each GitHub Release keeps its own exact PDF and offline reader archive.

## Cut a release

1. Set version.json and the cover in book.tex. The initial cover reads 2027.0 Beta and the tag is 2027.0.0-beta1. The first full release would use 2027.0 and 2027.0.0. Keep README.md and AGENTS.md in sync.
2. Review [License and contributing](manuscript/back/contributors.tex) and credit any outside contributors who opted in. For each full release, update [the errata and change log](manuscript/back/errata.tex) with the version, date, changes and verified corrections. Preserve earlier entries and exclude prereleases.
3. Merge to main and wait for Checks to pass. Under Actions → Release → Run workflow, select main and enter the bare tag from version.json. Leave dry-run enabled for the first pass.
4. Run again with dry-run disabled. The shared release workflow checks main, tags it and creates the release. The book workflow builds the tag, attaches book.pdf and reader.zip, then publishes the stable Pages version. Betas get prerelease downloads and stay off the stable menu.
5. If a job fails after tagging, rerun the failed jobs from that workflow run. Starting a new release with an existing tag will fail.
