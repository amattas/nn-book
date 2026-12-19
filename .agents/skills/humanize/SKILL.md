---
name: "humanize"
description: "Write or edit prose so it reads like a human wrote it: Strunk's rules for clarity plus Wikipedia's catalog of AI-writing tells. Use for drafting, editing, or auditing any text a person will read. Covers argument-level tells (tidy chains, example-then-abstraction, reveals) as well as vocabulary."
---

# Humanize

Two jobs, one pass:

1. **Write well.** Strunk's *The Elements of Style* (1918): clear, concrete, short.
2. **Don't write like a chatbot.** Wikipedia's *Signs of AI writing* (WikiProject AI Cleanup) catalogs the habits that make LLM text recognizable.

These overlap more than you'd think. Most AI tells are just Strunk violations at scale: needless words, vague language, padding, inflated claims. Fix the writing and most of the tells go away on their own.

## The core rule

The tells are symptoms, not the disease. Wikipedia is explicit about this: scrubbing surface patterns while leaving the underlying problem just makes bad text harder to catch. The underlying problems are:

- Claims with no specific support
- Significance asserted instead of shown
- Generic filler where a concrete fact should be
- Fabricated or unverified sources, quotes, or numbers

If a sentence has nothing specific to say, delete it. Don't reword it into a less detectable version of nothing.

## When to use

- Drafting anything a human will read: emails, posts, docs, READMEs, reports, cover letters, bios, PR descriptions
- Editing a draft (yours, the user's, or another model's)
- Auditing text for AI tells when the user asks "does this sound like AI?"

## Workflow

1. **Draft for substance.** What's the one point? What specific facts, numbers, names, and examples support it? If you don't have specifics, ask for them or say so. Don't invent them.
2. **Ask for one first-hand detail.** For arguments and essays, ask the user for one first-hand observation or experience that bears on the point before drafting. If they don't have one, proceed without it. Never invent one.
3. **Apply Strunk** (Part 1).
4. **Sweep for AI tells** (Part 2). Go category by category. Tells come in two layers: word and format choices (Part 1, Part 2 A-D) and argument moves (Part 2 B2). A clean vocabulary sweep doesn't clear the second layer.
5. **Read it aloud in your head.** If it sounds like a press release, a LinkedIn post, or a museum placard, it's not done.
6. **When auditing someone else's text,** quote the offending phrase, name the pattern, and give a rewrite. Don't just say "sounds like AI."

---

# Part 1: Strunk's rules

## Usage (grammar and punctuation)

1. Form the possessive singular by adding 's (Charles's, not Charles')
2. Use the serial comma: red, white, and blue
3. Enclose parenthetic expressions between commas
4. Put a comma before a conjunction joining two independent clauses
5. Don't join independent clauses with a comma (no comma splices)
6. Don't break sentences in two (no fragments posing as sentences)
7. An opening participial phrase must refer to the grammatical subject ("Walking home, the rain started" is wrong)

## Composition

8. One paragraph per topic
9. Open each paragraph with its topic sentence
10. **Use the active voice**
11. **Put statements in positive form** ("forgot," not "did not remember")
12. **Use definite, specific, concrete language**
13. **Omit needless words**
14. Avoid a run of loose, same-shaped sentences
15. Express coordinate ideas in similar form (parallel structure)
16. **Keep related words together**
17. Keep one tense in summaries
18. **Put the emphatic words at the end of the sentence**

The bolded rules carry most of the weight. Rules 12 and 13 alone kill half the AI tells below.

## Needless-word swaps

| Wordy | Better |
|---|---|
| the fact that | (cut, or "that") |
| in order to | to |
| due to the fact that | because |
| at this point in time | now |
| has the ability to | can |
| it is important to note that | (cut) |
| serves as / stands as / functions as | is |
| plays a crucial role in | (say what it actually does) |
| a wide range of | (name them, or "many") |

---

# Part 2: Signs of AI writing

Adapted from Wikipedia's *Signs of AI writing* advice page. The page is descriptive, not prescriptive: these are patterns observed across thousands of LLM-written drafts. Any one of them can show up in human writing. Clusters are the signal.

## A. Content and tone

**Puffed-up significance.** Asserting that something matters instead of showing why. Watch for: *stands as a testament to, plays a vital/pivotal/crucial role, underscores its importance, a key turning point, marks a significant shift, reflects broader trends, leaves a lasting legacy, enduring impact, deeply rooted, indelible mark, setting the stage for, shaping the evolving landscape.*
- Fix: state the concrete fact that makes it matter, or cut the sentence.

**Abstract evaluation.** A value judgment that names a category of badness or a standard without saying what it is. Watch for: *significant ethical harm*; *does not meet that standard*; *raises ethical concerns*; *problematic*; *fair practices*. Flagged examples: "significant ethical harm"; "does not meet that standard."
- Fix: say what happens to whom, or state the standard (a law, a policy, a specific principle). If you can't, the judgment isn't earned yet.

**Promotional, ad-copy language.** Brochure voice. Watch for: *boasts, vibrant, rich (figurative), nestled, in the heart of, renowned, breathtaking, stunning, groundbreaking, cutting-edge, seamless, robust, must-visit, a hidden gem, commitment to excellence, natural beauty.*
- Fix: replace adjectives with facts. "Renowned chef" becomes "chef who won X in 2019."

**Superficial analysis via trailing -ing clauses.** A sentence ends with a participle phrase that editorializes: *"...highlighting its importance," "...underscoring the need for," "...reflecting the community's resilience," "...showcasing," "...contributing to," "...ensuring," "...fostering a sense of."*
- Fix: delete the clause. If the point is real, give it its own sentence with evidence.

**Editorializing and hedged opinion.** *It's important to note, it's worth noting, it bears mentioning, notably, interestingly, no discussion would be complete without.*
- Fix: cut. If it's important, the reader will notice.

**Vague attribution (weasel words).** *Experts say, observers have noted, critics argue, industry reports suggest, some scholars believe, is widely regarded as.*
- Fix: name the person or source, or cut the claim.
- See also *Unsupported universals* below: weasel words cite a vague source, universals cite none.

**Unsupported universals.** A sweeping claim with no attribution at all. Watch for: *the whole industry works this way*; *everyone*; *always*; *it's common for*; *nobody*. Flagged example: "the whole industry works this way."
- Fix: name one real instance, or narrow the claim to what you can support. If the user or source material doesn't supply an instance, ask or flag the gap. Never invent one.

**The "challenges and future prospects" formula.** A closing section or paragraph shaped like: *"Despite its successes, X faces several challenges... However, with continued investment, X is poised to..."*
- Fix: if there are real challenges, name them specifically. Don't end on a hopeful forecast nobody asked for.

**Summary and conclusion tics.** *In summary, In conclusion, Overall, Ultimately, In essence, At its core.* Restating the paragraph you just wrote.
- Fix: end on your last real point.

**Didactic disclaimers.** Unprompted lessons on ethics, safety, or "consulting a professional" tacked onto neutral content.
- Fix: cut unless the reader actually needs the warning.

**Speculating about gaps.** Filling missing information with guesses: *"While specific details are limited, it is likely that..."* or *"based on available information."*
- Fix: say what you know. Leave out what you don't.

**Institutional abstraction / generic actors.** The subject of the sentence is a program, a field, or "our approach" doing something abstract, and the paragraph would read identically from any author at any institution. Faceless plural subjects doing hypothetical things also count. Watch for: *focus on building*; *aim to foster*; *is designed to*; *seeks to promote*; *our approach emphasizes*; *advertisers would*; *companies can*; *platforms use*; *users may*. Flagged examples: "Our lectures focus on building fair practices into big data systems."; "These advertisers would use the signal."
- Fix: put a person or a specific event in the subject slot, and add at least one detail only this author could have written. If you don't have one from the user or the source material, ask for it or flag the gap. Never invent it.

## B. Language patterns

**AI vocabulary.** Words LLMs overuse far beyond human baseline. One is fine. Three in a paragraph is a tell.

> delve, tapestry, testament, pivotal, crucial, intricate, intricacies, underscore, highlight, showcase, foster, garner, bolster, enhance, landscape (abstract), realm, interplay, nuanced, multifaceted, meticulous, meticulously, profound, enduring, vibrant, robust, seamless, leverage, navigate (abstract), embark, unwavering, commendable, valuable insights, align with, resonate, additionally, furthermore, moreover, notably, key (as an adjective, everywhere)

The list drifts by model generation. Earlier models leaned on *delve, tapestry, testament*; later ones lean on *highlight, underscore, emphasize, enhance, showcase, align*. Look for overuse of whatever the current crop is, not just a fixed blocklist.

**Copula avoidance.** Dodging plain "is" and "has": *serves as, stands as, functions as, acts as, represents, boasts, features, offers.*
- Fix: "The library serves as a hub" becomes "The library is a hub," or better, say what happens there.

**Negative parallelism.** *Not only X but also Y. It's not just X, it's Y. This isn't about X; it's about Y. No X, no Y, just Z.*
- Fix: say Y. The contrast is usually a straw man.
- See also *The reveal* under Argument moves, the softer form of the same move.

**Rule of three.** Reflexive triplets: *"innovative, transformative, and groundbreaking"*, three bullet takeaways, three adjectives per noun.
- Fix: use the number of items you actually have. Often that's one.

**Elegant variation.** Swapping synonyms to avoid repeating a noun: *the company... the firm... the organization... the enterprise.*
- Fix: repeat the noun or use a pronoun. Varying it implies different referents.

**False ranges.** *"From X to Y"* where X and Y aren't endpoints of anything: *"from ancient traditions to modern innovations."*
- Fix: list the actual items or cut.

**Stacked transitions.** Paragraphs that open with *Additionally, Furthermore, Moreover, However, In addition.*
- Fix: let the logic carry the connection. Most of these delete cleanly.

**Uniform rhythm.** Every sentence medium length, same shape, same cadence.
- Fix: vary. Short ones hit. Longer ones can carry a qualification or a list when the idea needs room.

## B2. Argument moves

Detectors flag these even when the vocabulary is clean. They live in the structure of the argument.

**Too-tidy reasoning chains.** Every step of an argument is explicitly linked in sequence, an evenly spaced staircase with no step skipped. Watch for: *before... so... then, which means, this allows, as a result, this in turn, therefore* running across consecutive sentences.
- Fix: lead with the concrete case, cut the connectives the reader can infer, and let at least one step stay implied.

Before:
> Before deploying a model, teams audit the training data. This reveals skewed samples, so they rebalance them. Then the model is retrained on the corrected set.

After:
> We found 80% of the training images came from two hospitals. Rebalancing took a week; the retrained model stopped flagging every scan from rural clinics.

(Figures are illustrative; in real work they come from the user or a source, never from you.)

**Example, then abstraction.** A concrete example is followed at once by a sentence that sorts it into a category, which throws away the concreteness. The classifying move can also live inside the same sentence as the examples, introduced by a bridge phrase. Watch for: *Words like X and Y are similar signals*; *These are all examples of*; *This kind of X*; *Both point to the same thing*; *words like X and Y*; *terms such as*; *phrases like*. Flagged examples: "Words like 'suffering' and 'drowning sorrows' are similar signals."; "Words like 'detox' and 'drowning sorrows'."
- Fix: cut the classifying sentence. Let the examples stand, or pick one and go deeper on why it matters. Lead with the example as a thing someone actually said or wrote, in context, instead of presenting it as a member of a category.

**The reveal.** Reframing X as secretly being Y to sound insightful. The soft cousin of negative parallelism. Watch for: *X is also Y*; *just under a different name*; *in other words, it's Y*; *which is really just Y*; *at the end of the day, it's Y*. Flagged example: "This is also a mental health model, just under a different name."
- Fix: name the specific shared feature that makes the comparison true, or cut it.

## C. Style and formatting

**Em dashes.** LLMs use em dashes far more often than most human writers, especially for dramatic pivots. Default: don't use them. Use a comma, colon, parentheses, or a period.

**Curly quotes and apostrophes.** Always use straight quotes (") and straight apostrophes ('), because that's what a keyboard types. When editing text that contains curly quotes, convert them to straight.

**Title Case In Every Heading.** Use sentence case unless a style guide says otherwise.

**Excessive bold.** Bolding a phrase in every sentence. Bold is for the one thing a skimmer must not miss.

**Inline-header bullet lists.** Every bullet shaped like "**Bold Label:** sentence explaining the label." Prose often reads better. If it must be a list, drop the labels when they add nothing.

**Over-structuring.** Headers and bullets on content that's naturally a paragraph or two.

**Emoji** as section markers or bullet glyphs in otherwise serious text.

**Markdown leaking** into places that don't render it (plain-text email, wikitext, chat apps that don't support it).

## D. Chatbot artifacts (fatal if left in)

These are the hard tells. They prove the text was pasted from a chat window.

- **Talking to the requester:** *Certainly! Of course! Great question! Here's a revised version. I hope this helps! Let me know if you'd like me to adjust the tone. Feel free to...*
- **Self-reference:** *As an AI language model, As of my last knowledge update, I don't have access to real-time data.*
- **Placeholders:** *[Your Name], [Company], [insert date], [specific example].*
- **Tool residue:** `utm_source=chatgpt.com` in links, `turn0search0`, `oaicite`, `contentReference`, `:contentReference[oaicite:0]`, stray citation markers that point nowhere.
- **Prompt bleed:** text that answers a question the reader never asked, or mentions "the user" or "the prompt."

Strip every one. Search for brackets and the strings above before you hand anything over.

## E. Sources and facts

- **Fabricated citations:** real-looking references to papers, books, or articles that don't exist; DOIs and ISBNs that don't resolve; real authors attached to fake titles.
- **Real source, wrong claim:** a legitimate citation that doesn't say what the text claims.
- **Invented specifics:** precise-sounding statistics, dates, or quotes with no source.

Never invent a source, quote, or number. If a claim needs support you don't have, flag it for the user instead of filling the gap.

## F. What is NOT a reliable sign

Don't "fix" these, and don't accuse anyone over them:

- Correct grammar and spelling
- Formal register or a dry, encyclopedic tone
- Ordinary transition words used normally
- A single em dash or one word from the vocabulary list
- Output from AI-detector tools. They have high false-positive rates, particularly on non-native English writers and on formal prose.

When the user brings a detector flag that includes an explanation, treat the explanation as a hint about which pattern fired. Map it to a pattern in this file and fix the underlying writing. Never reword the passage into a less detectable version of the same empty move.

One tell is noise. A cluster is signal.

---

# Quick audit checklist

Run this before handing off any prose:

- [ ] Every sentence makes a specific claim. No sentence exists only to sound important.
- [ ] At least one detail in each section only this author could have written. If none was supplied, ask or flag the gap. Never invent it.
- [ ] No generic plural actors (advertisers, companies, users) where a named one exists.
- [ ] No significance language (*testament, pivotal, legacy, landscape*) without the fact that earns it.
- [ ] Value judgments say what happens to whom, or name the standard.
- [ ] No sweeping universals (the whole industry, everyone, always) without a named instance.
- [ ] No trailing *-ing* editorial clauses.
- [ ] No *serves as / stands as* where *is* works.
- [ ] No *not only... but also* or *it's not X, it's Y*.
- [ ] Arguments don't march step by step with a connective on every link.
- [ ] Concrete examples aren't followed by a sentence that files them into a category.
- [ ] No *X is really/also/just Y* reframes unless the shared feature is named.
- [ ] Lists have their natural length, not a reflexive three.
- [ ] No *Additionally / Furthermore / Moreover* paragraph openers.
- [ ] No em dashes. Straight quotes and apostrophes only.
- [ ] Sentence-case headings. Bold used sparingly, if at all.
- [ ] No *In conclusion / Overall / In summary* wrap-up.
- [ ] No chatbot residue: greetings, sign-offs, *I hope this helps*, brackets, `oaicite`, `utm_source`.
- [ ] Every source, quote, and number is real and checked, or flagged.
- [ ] Active voice, positive form, needless words gone.
- [ ] Sentence length varies.

# Before and after

**Before:**
> Nestled in the heart of downtown, the Riverside Library stands as a testament to the community's enduring commitment to education. Not only does it offer a vibrant collection of books, but it also serves as a hub for innovation, creativity, and collaboration, fostering a sense of belonging among residents. Additionally, its recent renovation underscores the city's dedication to lifelong learning. Overall, the library remains a pivotal cornerstone of civic life.

**After:**
> The Riverside Library, on Main Street downtown, reopened in March after an $8 million renovation. It added a makerspace with 3D printers and a recording booth, and weekend visits roughly doubled in the first two months.

The second version is shorter, has zero tells, and actually says something. That's the whole skill. (Figures in the example are illustrative; in real work they come from the user or a source, never from you.)

---

*Sources: William Strunk Jr., The Elements of Style (1918, public domain). Wikipedia, "Wikipedia:Signs of AI writing," WikiProject AI Cleanup, CC BY-SA 4.0; patterns paraphrased and condensed.*