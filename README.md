# A History of Neural Networks
Version 2027.0 Beta

## Reading paths
Start with the opening example of each chapter. At Going deeper, follow the math, jump to the lab or continue to the next chapter. Chapter 2 has a one-page notation sheet. Chapter 18 compares text, image, audio and video tokens using the same one-second recording.

## Read and edit
The root document is book.tex. Compile with XeLaTeX at least twice, once to write the page positions and once to resolve the cover, contents and links.

    xelatex -halt-on-error book.tex
    xelatex -halt-on-error book.tex

With latexmk installed, use latexmk -xelatex book.tex. In Overleaf choose XeLaTeX and book.tex as the main document. A full recent TeX Live distribution includes the packages used in design.tex and Latin Modern. The IBM Plex Sans files and their Open Font License are in fonts/. Keep the folder structure intact.

- design.tex defines the page, typography, colors, chapter and figure commands.
- cover.tex, foreword.tex, guide.tex and navigation.tex define the opening pages.
- contents.tex loads chapters/01.tex through chapters/31.tex in order.
- The first history diagram lives in chapters/01.tex. The companion maps in objectives.tex, branches.tex and efficiency.tex track training targets, architectures and computing costs.
- reference.tex is the math and debugging appendix.
- readings.csv collects the linked readings with chapter numbers and prompts. Some articles recur across chapters and some hosts require institutional access.

## Character artwork

The book draws its portraits and bubbles from characters.tex. The file contains native PGF rectangles, so a normal book build needs only the usual TeX tools. For a character redesign, edit preview/character-proposal/draw.cjs and run these commands from the repository root with Node.js, librsvg and Python installed.

    node preview/character-proposal/draw.cjs
    python3 preview/character-proposal/export_tex.py

The first command refreshes the SVG and PNG artwork for video. The second updates characters.tex from the same SVG rectangles. Rebuild the book and check the researcher notes and dialogue at page size.

## Run the labs
Use Python 3.10 or later with NumPy. Tested with Python 3.12 and NumPy 2.3.5 on CPU. No dataset downloads, GPU or API keys required.

    python -m pip install -r requirements.txt
    python labs/18.py
    python run_labs.py

The runner uses a separate process per chapter. Keep Python assertions enabled. See results.txt for a sample run. Different platforms can produce small numerical differences. The labs isolate mechanisms and often use hand-chosen weights to make the math visible. They do not reproduce the full research training runs.

## Extend the book
Copy a chapter fragment, change its lesson heading and supply a matching lab. Update both contents.tex and navigation.tex. Use the visual environment around TikZ diagrams. Give each checkit command a question and a worked answer. Each paper command takes a URL, attribution, title and reading prompt. Update the lab count in run_labs.py if adding chapters.
