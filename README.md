# A History of Neural Networks
By Anthony Mattas, Agents, and Friends · Version 2027.0 Beta

[Download the PDF](book.pdf) · [Contributors](contributors.tex)

## Licenses

The book and original artwork use [CC BY-SA 4.0](LICENSES/CC-BY-SA-4.0.txt). The labs, code examples, and tooling use [MIT](LICENSES/MIT.txt). See [LICENSE](LICENSE) for scope and [third-party notices](THIRD-PARTY-NOTICES.txt) for external credits and licenses.

## Reading paths
Start with the opening example of each chapter. At Going deeper, follow the math, jump to the lab or continue to the next chapter. Chapter 2 has a one-page notation sheet. Chapter 18 compares text, image, audio and video tokens using the same one-second recording.

Look up a name or term in the alphabetical Index. The Concept index links each topic to the chapter opening, the section that explains the method, and the chapter's lab.

## Read and edit
Build from the repository root with a recent TeX Live or MacTeX installation. Let latexmk run XeLaTeX, Biber and MakeIndex and resolve the links.

    latexmk -xelatex -halt-on-error book.tex

In Overleaf choose XeLaTeX and book.tex as the main document. A full recent TeX Live distribution includes the packages used in design.tex and Latin Modern. The IBM Plex Sans files and their Open Font License are in fonts/. Keep the folder structure intact.

- design.tex defines the page, typography, colors, chapter and figure commands.
- cover.tex, foreword.tex, guide.tex and navigation.tex define the opening pages.
- contents.tex loads chapters/01.tex through chapters/31.tex in order.
- The first history diagram lives in chapters/01.tex. The companion maps in objectives.tex, branches.tex and efficiency.tex track training targets, architectures and computing costs.
- reference.tex is the math and debugging appendix.
- concepts.tex lists the teaching topics. For the alphabetical Index, put `\index{term}` or `\index{term!subentry}` beside the explanation in a paragraph. Use plain text in the marker. Add alternate names in subject-index.tex. The project latexmkrc loads subject-index.ist to group entries by letter.
- contributors.tex credits human contributors and the model versions used. Use the issue or pull request template to opt into book credit and specify your preferred name or handle.
- errata.tex closes the book with corrections and a change log for full releases only. Set the current version in book.tex and keep earlier entries in errata.tex unchanged.
- readings.csv collects the linked readings with chapter numbers and prompts. Some articles recur across chapters and some hosts require institutional access.

## Character artwork

The book draws its portraits and bubbles from characters.tex. The file contains native PGF rectangles, so a normal book build needs only the usual TeX tools. For a character redesign, edit preview/character-proposal/draw.cjs and run these commands from the repository root with Node.js, librsvg and Python installed.

    node preview/character-proposal/draw.cjs
    python3 preview/character-proposal/export_tex.py

The first command refreshes the SVG and PNG artwork for video. The second updates characters.tex from the same SVG rectangles. Rebuild the book and check the researcher notes and dialogue at page size.

## Run the labs
Use Python 3.10 or later with NumPy 1.24 or later. CI runs every lab on Python 3.10 with NumPy 1.24 on Linux and Windows and checks the reference output on Python 3.12 with NumPy 2.5.4 on Linux. No dataset downloads, GPU or API keys required.

    python -m pip install -r requirements.txt
    python labs/18.py
    python run_labs.py

The runner starts a fresh process with assertions enabled for each chapter. Use `python run_labs.py --check` to compare the output with `results.txt`, recorded on Python 3.14.10 with NumPy 2.5.4. A successful run ends with `All 31 labs passed.` The comparison is exact. Even a rounding difference in the last digit can fail it when every assertion passes. Below the first `@@` line, `-` marks the saved output and `+` marks your run. The labs isolate mechanisms and often use hand-chosen weights to make the math visible. They do not reproduce the full research training runs.

## Extend the book
Copy a chapter fragment, change its lesson heading and supply a matching lab. Update both contents.tex and navigation.tex. Use the visual environment around TikZ diagrams. Give each checkit command a question and a worked answer. Each paper command takes a URL, attribution, title and reading prompt. The runner checks the numbered labs against contents.tex. Update the final chapter number in the Going deeper cue and the reading guide when adding chapters.

## Build the web reader

Install Python 3.12+, Pandoc 3, Poppler (including pdftocairo), and the TeX tools above. The reader uses `book.aux` for figure and section numbers, reads index pages from `book.idx` and checks references against `book.bbl`. From the repository root after building the PDF, run

    python -m pip install -r requirements-docs.txt
    python web/build.py
    zensical build --clean --strict
    python -m http.server 8000 --bind 127.0.0.1 --directory site

Open [the local reader](http://127.0.0.1:8000/). You can also open site/index.html offline. The version menu appears on versioned Pages paths with a parent versions.json. Every page offers its own copy of the PDF.

Pandoc converts LaTeX to reflowable HTML and MathML. XeLaTeX renders each TikZ drawing and Poppler exports it as SVG. Each drawing opens at full size. Use the drawing's permanent `figure-id` for its description in `web/alt.json`. Check captions and keyboard access on a phone-sized screen.

The web build runs Pandoc citeproc on references.bib with the bundled [APA 7 style](web/apa.csl) from the [Citation Style Language project](https://github.com/citation-style-language/styles/blob/master/apa.csl). The style retains its authors' [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) license. IBM Plex Sans retains its [Open Font License](fonts/OFL.txt).

The build compares the reference keys in each chapter against Biber, checks the DOI targets and tests internal links and fragment IDs. It also matches the readings against readings.csv. The offline file web/doi-records.json stores author surnames, title, year and venue from Crossref or DataCite by lowercase DOI. When adding a DOI, include its registry record in this file. A missing record fails the build. Catalog differences are printed for review because accents, name particles and proceedings titles vary across sources.

To test the 65 interactive figures, install Playwright and its Chromium browser in a development environment, build the reader and run `node web/check-experiments.cjs`. Each entry in web/experiment-cases.json gives the expected result or a distinctive part of it at the initial settings. The test changes controls and resets each figure at phone and desktop widths.

## GitHub Actions and Pages

Checks runs on pull requests and pushes to main. It validates version.json, runs the labs, builds the PDF and reader, checks strict Zensical packaging, and uploads book-pdf and reader artifacts. Pull request jobs have read-only permissions. Main also calls Docs, which packages the tested reader with Zensical and mike and pushes gh-pages. The workflow explicitly requests a Pages build when Pages is enabled.

For a public repository such as amattas/nn-book, enable GitHub Actions and access to the shared mattas-net/.github release workflow. After the first successful main build creates gh-pages, open Settings → Pages → Deploy from a branch. Select gh-pages and the root folder. The site uses relative links and works under a repository subpath.

The dev path follows main. Before the first stable release, the root opens dev. Each stable line keeps its newest patch at a path such as 2027.0/. The latest alias points to the highest stable line and becomes the default. The menu preserves the current chapter and section across matching versions. Earlier patch URLs follow the line. Each GitHub Release keeps its own exact PDF and offline reader archive.

## Cut a release

1. Set version.json and the cover in book.tex. The initial cover reads 2027.0 Beta and the tag is 2027.0.0-beta1. The first full release would use 2027.0 and 2027.0.0. Keep README.md and AGENTS.md in sync.
2. Review contributor names and agent versions. For each full release, update errata.tex with the version, date, changes and verified corrections. Exclude prereleases.
3. Merge to main and wait for Checks to pass. Under Actions → Release → Run workflow, select main and enter the bare tag from version.json. Leave dry-run enabled for the first pass.
4. Run again with dry-run disabled. The shared release workflow checks main, tags it and creates the release. The book workflow builds the tag, attaches book.pdf and reader.zip, then publishes the stable Pages version. Betas get prerelease downloads and stay off the stable menu.
5. If a job fails after tagging, rerun the failed jobs from that workflow run. Starting a new release with an existing tag will fail.
