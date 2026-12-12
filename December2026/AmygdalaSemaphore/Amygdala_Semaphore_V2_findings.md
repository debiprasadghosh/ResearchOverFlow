# The Amygdala as a Semaphore, V2: cell types that could hold and pass a short queue

Date: 11 December 2026. Deliverable: `The_Amygdala_as_a_Semaphore_V2.docx` (13 pages; passes XSD validation against V1). Literature exploration only, as requested; no numerical audit was added.

## What the search found

Three mechanisms in the amygdala could hold a very small queue, and they make different predictions.

**1. Graded persistent activity — a tally, not a queue.**
Egorov et al. (2006) showed that lateral amygdala principal neurons sustain graded firing levels after their input ends, maintained by a calcium-sensitive non-specific cation current and set by cholinergic input from the nucleus basalis. This is the closest known amygdala mechanism to a held register, and it is the one most directly matching the "store a very small queue" idea.
Two limits, now stated in the paper:
- It was shown in the lateral amygdala, not the central amygdala.
- A graded level is a **tally**. A cell whose level rises with each event records how many events arrived, not which arrived first. Order must come from elsewhere. This does not conflict with Proposition 1: graded activity supplies plenty of states, but a tally code fails the ordering requirement at any number of levels.

**2. Late-firing neurons — a latency bank that carries order directly.**
Central amygdala neurons divide into late-firing, regular-spiking, low-threshold bursting and spontaneously active classes (Martina et al., 1999; Amano et al., 2012; Adke et al., 2021). Late firing is rare in the lateral and medial subdivisions but characteristic of the **capsular** subdivision (Beyeler & Dabrowska, 2020) — which is exactly the entry station in the paper's Table 1, the recipient of the parabrachial alarm signal.
A population of cells with differing delays converts arrival order into firing order with no multiplication at all. The paper now names this a **latency bank** and treats it as a competitor to the gated read of Section 4.
The same mechanism is also a confound: the delay shortens with recent depolarisation, so prior input changes the latency of the next response inside the cell. This is a postsynaptic counterpart to the paired-pulse effects the paper already discusses, and it produces apparent order selectivity by the same route.

**3. Directed local inhibition — the transfer step.**
Hunt et al. (2017) found that about a third of tested pairs in the lateral central amygdala are connected, through GABA-A synapses, with nearly every connection **unidirectional**, and that input from one neuron can halt firing in the next. They found no PKCδ-positive to PKCδ-negative connections, though the reverse was common.
This is the sharpest finding for the semaphore hypothesis: a directed, high-gain, sparse network supports a relay chain, whereas mutual inhibition (CRF versus SOM; intercalated clusters, Hagihara et al., 2021) implements a two-state switch that discards history. Both motifs are present, so the two readouts must be measured separately.

**Supporting evidence for an ordered code.** Reitich-Stolero and Paz (2019) found consistent temporal spike sequences across triplets of primate amygdala neurons in the period after a trial ended, carrying valence information and declining as learning progressed. No cell types identified, and not localised to the central amygdala, but it is the strongest existing evidence that an amygdala carries an ordered multi-element code — and it suggests a prediction: order transfer should be strongest early in training.

**A timescale distinction now made explicit.** Jo et al. (2020) report persistent CS responses in CeA CRF neurons across an extinction session and at recall a day later. That is a learned state across sessions, not a within-trial buffer, and the paper now says so.

## Changes to the paper

- **Abstract and keywords** extended with the three mechanisms.
- **Section 1.1** gains a paragraph on the intrinsic and connectivity evidence.
- **Section 2** restructured into 2.1 Stations and pathways, 2.2 Cells that could hold a short queue, 2.3 Connections that could pass a queue on, 2.4 What the survey does not establish.
- **Table 1** gains four rows: late-firing capsular neurons, LA principal neurons under cholinergic drive, local CeL inhibitory connections, intercalated cell clusters.
- **Table 2** is new: five candidate mechanisms, what each would hold, and the prediction that tells it apart.
- **Section 4** now names a concrete competitor to the query–key gate. The CeA projection neurons are themselves GABAergic and the local connections are inhibitory and unidirectional, and the companion Potential-Attention result shows one inhibitory interneuron can produce a context-dependent reversal that no linear receiver can. An inhibitory-circuit baseline at matched size is therefore the right comparison.
- **Section 5.3** adds the latency bank and the tally model to the competing models, and asks for order accuracy and count accuracy to be reported separately in every condition.
- **Section 5.4** is new: mechanism-specific interventions — muscarinic blockade timed during the delay; classifying units by delay to first spike and testing whether order information concentrates in the late-firing class and the capsular subdivision; interrupting directed local connections and checking that two-state selection survives.
- **Section 6** closing paragraph revised: the components a relay needs are each reported in this circuit; what is unmeasured is whether any of them keeps more than one event available at once.

## Correction
The V1 reference to Potential-Attention carried a hyperlink to a **private chatgpt.com library file including a personal account ID**. That link, and its orphaned relationship record inside the file, have been removed and replaced with the manuscript's repository URL.

## Gaps stated in the paper
No measured retention duration or capacity for any CeA population; graded persistent activity shown in LA only, and under pharmacology rather than behaviour; the capsular late-firing dominance untied to any order-dependent response; the primate sequences without identified cell types.

## References added
Adke et al. (2021); Amano et al. (2012); Beyeler & Dabrowska (2020); Egorov et al. (2006); Hagihara et al. (2021); Hunt et al. (2017); Jo et al. (2020); Martina et al. (1999); Reitich-Stolero & Paz (2019). All verified against the publisher record or Crossref. The reference list was re-sorted.
