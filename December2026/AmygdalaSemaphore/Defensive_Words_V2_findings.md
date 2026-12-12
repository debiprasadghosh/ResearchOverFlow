# From Neural Characters to Defensive Words, V2: the amygdala's connections to the other character and word systems

Date: 11 December 2026. Deliverable: `From_Neural_Characters_to_Defensive_Words_V2.docx` (13 pages; passes XSD validation against V1). Literature exploration only, as requested; no numerical audit.

## The question
The programme places characters and words in several systems — cortex, autonomic reflexes, basal ganglia, limbic cue-and-context circuits, the Papez network, and cerebellar loops. If the amygdala composes defensive words, its connections decide which of those systems can supply its characters, which can set the state in which they are read, and which can use the result. The new Section 3 maps the connections and asks what each one permits.

## What reaches the amygdala — four roles, four different afferents

| Role in the model | Pathway | Why the anatomy fits |
|---|---|---|
| Character delivery | Parabrachial and thalamic CGRP to LA/CeA (Kang et al., 2022) | Already in V1. Convergence limits cue identity. |
| State, not content | Posterior PVT to CeL (Penzo et al., 2015) | Prefers SOM-positive cells; brief stimulation evokes **no** fast synaptic current, only prolonged drive gives a slow BDNF/TrkB-dependent current. Too slow to deliver a timed character; right for a gain term. This matches the thalamus's programme role as a setter of relative gains. |
| Context | Ventral CA1 to basal amygdala (Kim & Cho, 2020) | Monosynaptic, potentiated selectively for the threat-predictive context and onto conditioning-active cells. This is the anatomical identity of the "initial state may incorporate prior context" clause. |
| Query | Prefrontal to BLA and CeM (Likhtik et al., 2014; Borkar et al., 2024) | Entrainment under safety; context-sensitive flight control. A query input should change which word is relayed without changing the word estimates. |
| Gating | Nucleus basalis to LA (Egorov et al., 2006) | Cholinergic control of graded persistent firing. The composer's memory is state-dependent, so every null result must record the state. |

## What the amygdala sends — and the convergence point

The strongest new finding for the programme: **the periaqueductal gray receives both the CeL relay and a direct cerebellar projection.** The cerebellar fastigial nucleus projects monosynaptically, through glutamatergic neurons, to vlPAG, and activating or inhibiting it during conditioning bidirectionally changes the resulting fear memory (Frontera et al., 2020). The programme places character-level timing in cerebellar loops and word-level relations in forebrain circuits; here the two land on one target.
This yields a clean dissociation: if the relation is composed in the amygdala, perturbing the cerebellar projection should change PAG timing and learning strength while leaving cross-exemplar relation decoding intact, and perturbing the CeL projection should do the reverse. Degrading both at either site would argue that the PAG, not the amygdala, composes the relation.

Other outputs:
- **Basal ganglia.** CeA to lateral substantia nigra preferentially inhibits GABAergic cells, so it acts by disinhibition, and is needed for fear learning and reward seeking (Steinberg et al., 2020). Release by reducing inhibition is the programme's basal-ganglia selection motif.
- **Papez / episode formation.** BLA to entorhinal cortex is required to *acquire* contextual fear but not to express it (Sparta et al., 2014). The pathway writes rather than reads: a defensive word can become part of an episode.
- **Autonomic.** CeM to NTS (Wang et al., 2025), already in V1, kept separate from the behavioural readout.

## The new prediction (Section 3.3)
Proposition 1 says order changes the score exactly when the readout detects the non-commuting part of the transition maps. **Each target applies its own readout.** So the same relayed word can be order-sensitive at one target and order-blind at another, with no contradiction and no change in what the amygdala computed.
This is testable with no new anatomy and no numerics, and it is now **Test 5. Divergent readouts**: record two targets in one task, prespecify which is expected to be order-sensitive, and compare the AB/BA difference at each.
- Order sensitivity at every target → order was resolved before the relay, so the relayed quantity is already a word.
- Order sensitivity differing by target → the relay carries a representation from which each reader extracts what its own readout detects, and the ordering belongs to the reader.

Two further consequences are stated: the four roles come from different afferents with different signatures, so no single manipulation tests the account; and because the outputs diverge, interrupting one target tests that reader and not the word, so at least two readers must be measured in the same task.

## Link to the rest of the programme
Proposition 1 is the state-space form of a result the programme already has in two other systems. In limbic cue-and-context circuits, two cues crossed with two contexts can share their marginals and demand opposite outcomes, so an additive cue-plus-context score classifies at most three of four pairs while a pair address classifies all four. In the hippocampal–diencephalic network the same problem appears as source and order confusion, where two bindings share every count. A composition whose maps commute is additive in the events and cannot separate AB from BA. This is a check on the formulation, not evidence for it, and the paper says so.

## Correction
The V1 reference list carried **two hyperlinks to private chatgpt.com library files including a personal account ID**, on Ghosh (2026a) and Ghosh (2026b). Both links and their orphaned relationship records were removed and replaced with repository URLs. The same problem was found and fixed in *The Amygdala as a Semaphore* V1, so other drafts are worth checking.

## Other changes
Abstract, keywords, literature survey, contribution and structure paragraph extended. Sections 3–6 renumbered 4–7 to make room. Closing paragraph revised. Seven references added (Egorov et al., 2006; Frontera et al., 2020; Kim & Cho, 2020; Likhtik et al., 2014; Penzo et al., 2015; Sparta et al., 2014; Steinberg et al., 2020), all verified against the publisher record, and the list re-sorted. Cited and listed references now match exactly.
