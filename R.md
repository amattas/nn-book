# Open review items for *A History of Neural Networks*

- [ ] **TP-R3 · Verify PDF accessibility with a screen reader.** Test heading navigation, reading order, the spoken equation, table headers, figure alternatives and the portrait note before enabling tagging across the book.

  The book PDF remains untagged. A XeLaTeX and xdvipdfmx sample with tagging enabled produced heading, formula and column-header tags. XeLaTeX warned about interword spacing, and Poppler flagged text alignment on spans. Check both warnings against the spoken output. The web reader provides MathML, table headings and image descriptions.

- [ ] **IX-01 · Compare the six interactive pilots with the static figures.** Give readers the same time limit and randomly assign the static or interactive version of each figure. Hide the page before asking the question. Record each prediction and explanation before giving feedback, then compare the share of correct explanations for each figure.

| Figure | Question after reading | What a correct explanation includes |
| --- | --- | --- |
| 01-1 | Which 1991 branch reappears in a model that sends a token to only a few specialists? | The experts branch. The gate selects which specialists run. |
| 03-2 | Can a line separate the two positive XOR points from the other two? | The two diagonals share their midpoint, so such a separation is impossible. |
| 06-1 | Where do inputs 00 and 11 land after the two difference helpers? | Both map to the origin. This works for XOR and loses information needed by AND. |
| 18-3 | What happens to the pair count if the total position count doubles? | Both dimensions double, so the count quadruples. |
| 29-1 | What happens if both timestamps move forward by 0.7 seconds? | Their difference stays the same. |
| 31-1 | Can sampling more candidates hurt when coverage rises? | More persuasive wrong answers can win the final selection. |
