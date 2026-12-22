# Contributor credits for Version 2027.0 Beta

The author corrected the Opus credit to **Opus 5.5** during the review of X-FBM-01. The editing session identifies **GPT-6 via Codex** and its provider, OpenAI.

**Astra 6.3** and **Mythos 5.2** come from the existing beta credits. Check both names and versions against the original session records before the first full release. Add vendor or client names only where the record identifies them.

# Editorial decisions after the six-persona review (2026-12-21)

The six-persona review (stored locally in `preview/local/persona-review/`) produced confirmed and plausible findings for every chapter. The author decided:

- **Scope.** Fix every confirmed and plausible finding at every severity. A plausible finding may be declined only with a written reason in the findings ledger.
- **Chapter order.** Move diffusion and flow matching from Chapter 25 to Chapter 16, next to variational autoencoders and GANs. Former Chapters 16–24 become 17–25. Regroup the contents page so each group title matches its chapters.
- **Portraits.** Add researcher portraits beyond the original four. The author approves the cast and likenesses before chapters use them.
- **Git.** Work on `dev/persona-review-fixes`, commit locally after each batch passes the gates, and push only when the author asks.
- **Figure IDs after the move.** `web/figures.py` requires each `figure-id` to start with its chapter file's number, so the moved chapters' figure IDs, labels and web keys were renumbered with the chapters. IDs remain permanent when a figure moves within its chapter.
- **Author voice.** Chapters gain short first-person asides only where the author writes them. Agents propose spots and prompts; they never invent the author's views or anecdotes.

## License, byline and credits (2026-12-21)

- The book and original artwork move from CC BY-SA 4.0 to CC BY-NC-SA 4.0. Code stays MIT. The author keeps the right to sell the book or license a commercial edition. No earlier CC BY-SA copy has been used by anyone.
- Contributions come with a permission-to-publish grant (LICENSE, both GitHub templates): the author may publish a contribution under any license, including in a paid edition, and the contributor keeps the copyright.
- The byline is "Anthony Mattas" on the cover, in PDF metadata, the README and the reader.
- The book lists no agent or model credits. The Contributors page becomes "License and contributing" and keeps how to contribute, the license terms and third-party credits. A Contributors section returns when the first outside contributor who opts in is merged. The notes above on Astra, Opus, Mythos and GPT-6 are kept as history only.

## Structure after the third persona review (2026-12-22)

- Chapters 1 and 2 are trimmed without renumbering. Chapter 1's sections that re-teach the linear decision, the bag of words and backpropagation become short previews that point ahead to Chapters 3, 4 and 6. Chapter 2 stays the teaching text for the math, and Appendix A is the lookup sheet that points into it.
- The six groups keep their chapter order. Their titles are rewritten to describe what each group holds, and the author approves the wording before `manuscript/front/navigation.tex` changes.
- Chapter 27 splits into two chapters: learning from rewards (reinforcement learning basics) and learning from preferences (RLHF and preference training). Chapters 28–31 and their labs renumber to 29–32, and the book has 32 chapters and 32 labs.
- Approved group titles (2026-12-22): I "Foundations: decisions, vectors and backpropagation" (1–6), II "Convolution, recurrence and learned features" (7–13), III "Generating data" (14–16), IV "Attention, tokens and structure" (17–21), V "Pretraining and scaling up" (22–25), VI "Feedback, memory, reasoning and what comes next" (26–32).
