# Book 3, Step 1: chapter titles and one-page briefs

Date: 13 December 2026. Deliverable: `Book3_Step1_Chapter_Briefs.docx` (22 pages).
Checks: the immutable C# PlanCheck tool over the plan data, and an independent Python check that reads the produced document back and re-measures every word count from the manuscripts on disk. Both pass with no failures, and two runs of the C# tool are byte-identical.

## What Step 1 proposes
**Twenty-seven chapters in eight parts**, from **26 manuscripts and 99,460 words**. Twenty-six chapters have a manuscript behind them; Chapter 27 does not.

| Part | Chapters | Words |
|---|---|---|
| Opening | 1 | 11,026 |
| I Characters and words in cortex | 2–3 | 5,526 |
| II Smell and flavour | 4–6 | 16,033 |
| III Autonomic reflexes | 7–11 | 11,362 |
| IV Selection in the basal ganglia | 12–15 | 8,744 |
| V Cue, context and the defensive word | 16–19 | 14,393 |
| VI Episodes, the Papez circuit and the hypothalamus | 20–25 | 29,990 |
| VII Development, and how the account could fail | 26–27 | 2,386 |

The part totals match the scope agreed on 13 December exactly, which the C# tool checks rather than assumes.

## The through-line
Every chapter asks four questions of its system: what is a character here, what is a word, at which port does one become the other, and what does a summation forget?

The fourth is the book's spine. An additive code over events cannot represent an ordered or crossed relation, so whatever a later query needs must be written before the summation. The argument appears in Chapter 2 as two spellings of one multiset, in Chapter 16 as four crossed pairs an additive score cannot classify, in Chapter 18 as the state cost of an ordered buffer, in Chapter 19 as noncommuting transitions, and in Chapter 20 as two bindings with identical counts. These are one claim meeting five systems, and the plan says so rather than presenting them as five pieces of evidence.

## Six principles that recur
- **B1 Type at a port.** No region is typed; a component is typed at an output port, task and time scale.
- **B2 Summation forgets order.** Order, source, role and polarity are lost in a sum.
- **B3 A tally is not a queue.** A graded level records how many, not which came first. Capacity does not repair this.
- **B4 Anatomy constrains a type and does not fix one.**
- **B5 Divergent readers need not agree.** A property at one target and not another is a fact about the reader.
- **B6 An attained bound beats a loose one.**

## Propositions: 88, with status
| Status | Count | Meaning |
|---|---|---|
| Checked | 34 | Confirmed in the immutable C# library built for the 14 character–word manuscripts (48 checks) |
| Scratch check | 4 | Verified in a scratch program; Step 4 must reimplement |
| Toy | 8 | Verified in a manuscript's own Python toy over stated seeds |
| To script | 39 | Exact algebra that Step 3 must turn into an experiment |
| Prediction | 3 | Needs data this programme does not have |

Chapter 27 states no proposition of its own, so it does not change the count.

## Three decisions worth the author's attention
1. **Chapter 1 changes the book's opening.** *Mapping the Char–Word Brain* V5 becomes the opening chapter and absorbs the planned "scale and level come apart" essay. It types every component the rest of the book uses, at two resolutions.
2. **Chapter 27 has no manuscript.** It assembles the defeat conditions of the other 26 into four families — what published data could already decide, what needs matched recordings, what needs intervention, and what is handed to Step 10 — and names the three results whose failure would cost most. It must be written after Step 5.
3. **Chapter 23 leans on the Physical-AI line.** *Grid Cells as the Shared Frame* uses offline replay as its transport mechanism. It is the one chapter in the book that borrows from Book 5, and Step 3 must decide whether to keep that section or hand it over.

## Recorded failures
- The scope rule used on 13 December failed its controls before it was corrected, and the plan records this in its opening section, because it shapes what the book may claim: the book is defined by the question each chapter asks, not by a density of anatomy.
- Chapter 13's stopping certificate does not certify in its worked configuration (the pairwise bound is 0.80). This is kept as a result and inherited by Chapter 27.
- Chapter 22 registered eight predictions before its code existed; one corollary was tested and failed. The plan records the failure rather than removing it.
- The Python check initially reported a contents mismatch. The cause was the check's own regex, which did not allow for the indented contents lines; the document was correct.

## Left out, with reasons
The Waveletlet manuscripts (Book 4, spike-level), the embodiment and lifelong-memory manuscripts (Book 5, machine subjects), the bi-hemispheric and language manuscripts (Book 6, cortical and commissural), and hardware and the testing programme. Two manuscripts could not be placed by rule because their declared subject and measured vocabulary disagree — *What Must a Physical Agent Remember* and *Engram Features of KV Coefficient Memory* — and are left to the author.

## Next
Step 2: the chapters written without computational checks.
