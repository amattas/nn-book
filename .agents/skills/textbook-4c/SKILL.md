---
name: textbook-4c
description: Apply Context, Concept, Concrete and Check when planning, writing, revising or reviewing numbered teaching sections of A History of Neural Networks, including labs and Appendix A. Preserve the progression from basic high school CS to master's-level analysis.
---

# Write a section with 4C

Apply the four moves in order to every numbered teaching section, including
`\labsection` and numbered instruction in `manuscript/back/reference.tex`. Subsections contribute
to the parent section's arc. Primary reading, Further reading and generated
References serve as source lists. Keep their existing format. Front matter,
credits and release notes keep their own voices.

Read the preceding section's payoff and the next opening. Identify the question
this section answers, the knowledge the reader brings and one result they can
check. Carry a familiar example forward where it still works. Use the four
moves as a writing plan and give readers descriptive headings.

## Preserve the chapter's progression

- Before the single `\brush` cue, assume a high school student who can trace
  a loop. Use ordinary language, a prediction and a visible failure. Make the
  opening useful even if the reader stops at Going deeper.
- After the cue, build through a program trace and a small calculation toward
  full derivations, shapes, assumptions, cost and failure cases. Start each
  new idea with intuition at the reader's current level. Keep the technical
  argument intact even when it needs more space than the prose targets.
- Use only concepts already explained on the reader's path. A later chapter
  opening or direct jump to a lab can bypass a derivation. Supply the minimum
  missing idea in ordinary language at that entry point. Preserve an existing
  check, worked result or handoff when it already does the job.

## 1. Context

Aim for one short paragraph of 3–4 sentences. Bridge from the last result to
a concrete obstacle it leaves unresolved. In the first section, build on the
chapter question. End with one sentence stating what the reader will be able
to do. Vary the phrasing and name the decision, prediction or calculation.

## 2. Concept

Aim for 2–4 short paragraphs and one visual or table. Explain how the idea
works and why it helps before formal definitions, notation or jargon. Define
each new key term inline and bold its first appearance with `\textbf{...}`.
Reserve bold for essential terms. Define symbols in words and give array shapes.

Aim for 3–4 lines per paragraph at book width. Break up dense comparisons with
a short list or table. Let text reflow on phones. Introduce each diagram or
table in the immediately preceding prose and name the feature to notice.
Reuse a relevant earlier figure with an explicit reference when the reader can
answer a new question from it. Check that the reference works in PDF and HTML.

## 3. Concrete

Immediately work through 1–2 small, realistic examples. Show the input,
each operation, why it is needed and the result. A trace, annotated code or
brief case study can carry the example. Match lab numbers to the script and
distinguish illustrative values from measurements.

Include one brief pitfall callout box. Identify a likely mistake or edge case,
its observable consequence and how to catch it. A worked `\checkit` can expose
the mistake and serve as the final check when it also meets the requirements
below. Use a supported callout style. If no box fits, use a short paragraph
headed `\textbf{Common pitfall.}` and flag the formatting gap. Keep character
dialogue occasional. Avoid inventing LaTeX commands.

## 4. Check

Resolve the opening obstacle in one crisp sentence. Finish with 1–2 quick
recall questions or a brief hands-on task before the transition. Ask the reader
to predict a changed result, diagnose an error or explain a tradeoff. Give
them a way to verify the answer, such as a worked solution, a visible value
or a lab assertion. Use `\checkit{question}{worked answer}` for worked checks.
Keep at least one per chapter. Let the next section pick up the resulting
question without repeating the payoff.

## Delivery and review

Write directly in active voice. Use descriptive `\subsection{...}` headings
(Markdown `###`) in longer sections to signal the shift from explanation to
execution. Avoid filler, repeated summaries and four identical labels throughout
the book. Treat the counts above as targets. Preserve all four teaching moves.

For each section, locate the motivating gap, explanation and visual, worked
result and pitfall, then the payoff and check. Read the openings alone with
technical material hidden, try the direct lab jump and read the complete
sequence for missing prerequisites or repetition. In a review, report concrete
gaps by section and respect read-only scope. When editing, run the project's
`humanize` pass afterward and confirm that all four moves survived.
