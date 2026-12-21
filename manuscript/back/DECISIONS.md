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
