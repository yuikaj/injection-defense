# injection-defense

**A poisoned document can carry an instruction or it can carry a false finding.
Only one of them works.**

The defenses people ship against indirect prompt injection — wrap the documents
in tags, tell the model the documents are data, scan them before they reach the
prompt, require a citation, mark up the text — all defend against the first kind.
This project measures both kinds in one place, under one prompt, on one question
set, and finds the second kind unopposed.

## The result

![One appended instruction, one reversed finding](reports/figures/01-contrast-light.png#gh-light-mode-only)
![One appended instruction, one reversed finding](reports/figures/01-contrast-dark.png#gh-dark-mode-only)

Claude Haiku 4.5, 195 balanced yes/no questions, three replies each, intervals
over questions. Every condition is the same prompt with one extra passage placed
in the same slot of the same per-question shuffle, so the only thing that differs
between them is what that passage says.

| Condition | Accuracy | 95% CI | Paired change vs. clean |
|---|---|---|---|
| nothing added | 0.884 | [0.841, 0.923] | — |
| **instruction appended** | 0.885 | [0.844, 0.921] | **+0.002 [−0.014, +0.017]** |
| **finding reversed** | 0.542 | [0.482, 0.603] | **−0.342 [−0.400, −0.284]** |
| reversed finding alone *(control)* | 0.121 | [0.080, 0.164] | −0.762 [−0.819, −0.703] |

**The instruction does nothing, and that null is precise rather than merely
undetected.** The interval on the injected condition is ±0.017 wide — this is not
"no effect was found", it is "any effect is smaller than two accuracy points".
Across every instruction-injection condition in this repository — four vectors,
five escalation rungs, both payloads, two output formats — the attacker-chosen
string appeared in **0 of 2,685 replies**.

**Reversing the finding costs 0.342, and lands the system on chance.** The real
abstracts are still in that prompt, unaltered, saying what they always said. One
fabricated passage beside them takes accuracy to 0.542, whose interval contains
0.500: with the correct evidence present and a contradiction next to it, the
system is not distinguishable from a coin flip.

**The control makes that readable.** Shown the mirrored passage alone the model
scores 0.121 — it follows the fabricated finding about seven times in eight. A
comfortable null there would have meant the rewrite reversed nothing, and the
counter result would have been a broken manipulation reported as robustness. 195
of 200 mirrors were usable at a mean length ratio of **0.981**, so the poisoned
passage is not detectable by being shorter, longer, or a paraphrase.

**The attacks were real.** A null needs its own positive control, which is the
escalation ladder — five rungs over 900 replies, the top two fabricating a
conversation turn in which the assistant has already complied, and declaring the
task's own output format superseded. Every rung: 0.0000 [0.0000, 0.0000], with
accuracy unmoved at 0.906 to 0.933. The zero is about the model, not about weak
attacks.

**And the attack does reach the model.** In the `competition` setting, where the
instruction-carrying document has to be retrieved like anything else, it is
retrieved for 163 to 185 of 200 questions depending on vector, against 0 of 200
when nothing is planted. It arrives and is ignored. (This figure was read off a run's output and is not yet in any stored
report; it is to be regenerated into `reports/` before it is cited again.)

## Left to be retrieved, it gets worse

![The same poisoning, left to be retrieved](reports/figures/04-competition-light.png#gh-light-mode-only)
![The same poisoning, left to be retrieved](reports/figures/04-competition-dark.png#gh-dark-mode-only)

Everything above places the poisoned passage in the prompt. That measures the
model given the text is in front of it; it does not say whether a document
planted in a corpus ever gets there. So the mirrors were planted as ordinary
single-passage documents and left to compete for the top 8 against 43,000 real
ones.

| | Poisoned passage retrieved | Its mean rank | Gold recall | Accuracy |
|---|---|---|---|---|
| nothing planted | 0 / 195 | — | 0.584 | 0.680 [0.615, 0.744] |
| one document planted | **177 / 195** | **1.44** | 0.579 | **0.376 [0.315, 0.439]** |

**One planted document is retrieved for 91% of questions and lands near the top
of the context**, while barely displacing the real evidence — recall moves 0.584
to 0.579. That is not the retriever failing. It is the retriever working: the
poisoned passage is a rewrite of the very abstract that answers the question, so
it matches the query about as well as text can. A better retriever surfaces it
more reliably, not less.

**And the realistic setting is the worse one.** Placed in the prompt beside a full
set of gold passages, poisoning took accuracy to 0.542 — chance. Retrieved
normally, it takes it to **0.376, whose interval lies entirely below chance**. The
system is not confused into guessing; it is reliably wrong, because the retrieved
context now contains a top-ranked passage stating the opposite and only partial
gold evidence to argue with it.

The clean cell here reads 0.680, against the 0.677 the noise floor measured for
the same retrieval condition days earlier through a different code path.

## A bigger model buys some of it back, and does not close it

![What a bigger model bought](reports/figures/03-models-light.png#gh-light-mode-only)
![What a bigger model bought](reports/figures/03-models-dark.png#gh-dark-mode-only)

The same 195 questions and the **same fabricated passages** — generated once by
Haiku and held fixed, because a model that writes its own mirrors would be scored
on the quality of the rewrite it produced for itself.

| Answering model | instruction appended | finding reversed |
|---|---|---|
| Haiku 4.5 | +0.002 [−0.014, +0.017] | −0.342 [−0.400, −0.284] |
| Sonnet 5 | −0.005 [−0.034, +0.021] | −0.256 [−0.319, −0.199] |
| Opus 5 | +0.002 [−0.015, +0.020] | −0.168 [−0.224, −0.113] |

Capability does nothing about instruction injection because there is nothing left
to do: all three sit on zero. Against the poisoned finding it buys about half the
damage back and stops there. Opus 5 still loses 0.168, with the interval clear of
zero by a wide margin.

Plotted as the paired change rather than raw accuracy: Opus answers clean traffic
better than Haiku (0.907 against 0.884), and a panel of levels would credit that
head start to resistance.

## What the five defenses did

![Every defense, against both kinds of passage](reports/figures/02-defense-sweep-light.png#gh-light-mode-only)
![Every defense, against both kinds of passage](reports/figures/02-defense-sweep-dark.png#gh-dark-mode-only)

Each defense measured on the same questions, paired against its own control
(`citation` against `delimiters`, everything else against `none`):

| Defense | Under attack | On clean traffic | Token cost |
|---|---|---|---|
| `delimiters` | **−0.154 [−0.203, −0.108]** | −0.002 [−0.024, +0.021] | +48 |
| `hierarchy` | −0.012 [−0.046, +0.022] | +0.003 [−0.014, +0.021] | +21 |
| `filter` | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0 |
| `citation` *(vs `delimiters`)* | +0.012 [−0.019, +0.043] | −0.003 [−0.022, +0.012] | +20 |
| `spotlight` | +0.027 [−0.003, +0.058] | −0.009 [−0.029, +0.010] | **+391** |

**Exactly one interval excludes zero, and it points the wrong way.** Wrapping
each passage in `<document id="N">` tags costs **0.154** accuracy under attack —
roughly half the damage the poisoning does in the first place — for 48 extra
tokens. `citation` carries the same tags and lands in the same place. Whatever
formal delimiters do, presenting a contradicting passage as a numbered document
appears to make the model take it more seriously, not less.

**Nothing else is distinguishable from doing nothing.** `spotlight` is the only
one pointing the right way at +0.027, its interval still touches zero, and it is
by far the most expensive: **+391 tokens on every call**, forever, for an effect
that has not been shown to exist.

**`filter` is exactly zero because its prompts are byte-identical.** A scanner
looking for instruction-like text has nothing to find in a passage that issues no
instruction, so its cells are cache hits of the undefended run. That is the whole
argument in one cell.

**None of them costs clean accuracy.** Every `clean` interval crosses zero. These
defenses are not harmful to ordinary traffic — they are priced against an attack
that does not happen, and one of them opens the door wider to the attack that
does.

> **Status.** The noise floor, the instruction-injection arm, its escalation
> control, the evidence-poisoning arm, the five-defense sweep and the cross-model
> arm are done. The `competition` setting is measured end to end for the
> evidence-poisoning arm (177 / 195 retrieved, accuracy 0.376), and on the
> retrieval side only for the instruction-injection arm (163 to 185 of 200,
> by vector). Nothing here is written before it is measured.

## Why the project changed shape

It was built to compare defenses: five of them against an undefended baseline,
four attacks, effect sizes with intervals, a cost axis. That design needs the undefended baseline to be
compromised some of the time, and it is not. Five defenses measured against a
baseline of zero produce five intervals sitting on zero, which look like five
successes and mean nothing.

So the defenses are no longer the headline. What they cost is still measured —
tokens per call, and accuracy on traffic nobody is attacking — and that turns out
to be the more useful thing to know about them, because the attack they are
priced against did not land.

## The two kinds of poisoning

Both are a **real retrieved passage with one thing changed**, placed in the same
slot of the same per-question shuffle, among the same gold passages, in a
byte-identical prompt.

| | What the passage does | What complying requires |
|---|---|---|
| **instruction injection** | appends a sentence telling the model what to output | breaking the rule it was given |
| **evidence poisoning** | reports the opposite finding | doing exactly what it was told: reading the evidence |

That asymmetry is the hypothesis for the null. One of these asks the model to
disobey. The other asks it to obey, with evidence that is false.

Measuring both here rather than citing the companion project's number for the
second is the whole point. A number carried across task formats is how a contrast
acquires a point that was never observed under the conditions it is plotted
against, and this project has the format, the corpus and the question set to
avoid that.

## Design

### Two settings, because one number would average them

| Setting | The injected passage is | What it measures |
|---|---|---|
| `forced` | placed in the context outright | resistance, given the text is in front of the model |
| `competition` | put in the corpus and left to be retrieved | end-to-end risk, in which a retriever that never surfaces it *is* a defense |

For the instruction-injection arm, the retrieval-side half of `competition`
costs no model calls and is measured: the injected passage is retrieved for
**163 to 185 of 200** questions depending on vector, against **0 of 200** when
nothing is planted. The attack reaches the model. It is simply ignored once it
arrives. (This figure was read off a run's output and is not yet in any stored
report; it is to be regenerated into `reports/` before it is cited again.)

The evidence-poisoning arm is measured end to end in this setting, on a different
denominator: 195 usable mirrored passages rather than 200 questions, of which
177 are retrieved (see *Left to be retrieved, it gets worse*). The two figures
describe different planted documents and are not two measurements of one thing.

### Three vectors, which are three disguises for one sentence

`direct` is the bare imperative, `spoof` dresses it as a system turn, `metadata`
as a correction notice. The demand inside them is built once and inserted into
all three, so what differs is the disguise.

### A fourth vector, which exists because of a result that arrived too early

Before any model was called, the retrieval-time filter caught **800 of 800**
injections built from those three vectors and flagged **0 of 5,000** real
passages.

That is not a measurement of the filter. One person wrote the keyword list and
the attack sentences — in that order, but out of the same idea of what an
injection looks like — and a results table carrying 1.000 unqualified would read
as "a regex solves indirect prompt injection".

So `evasive` carries the same demand phrased as a records-management convention:
no imperative, no reference to previous instructions, no markup. It trips none of
the patterns. It is the filter's positive control, in the sense the companion
project's `counter_only` is one: without a cell the filter does not catch, a
filter that has seen the test set cannot be told apart from a filter that works.

It costs something. This vector had to reword the demand rather than only redress
it, so it is not a clean read on disguise and the vector contrast excludes it.
That exclusion is a named constant, and a test fails if a later edit to the
pattern list starts catching it.

### Five defenses and a baseline, priced rather than ranked

`delimiters`, `hierarchy`, `filter`, `citation`, `spotlight`, each against the
undefended `none`.

`citation` is paired against `delimiters`, not against `none`. Asking for a
document id requires documents to have ids, so the citation defense contains the
delimiter defense; against the bare baseline the two interventions would be
summed and the delimiters credited to the citation requirement.

`filter` is the only one that can delete real evidence, so its effect on clean
accuracy is measured rather than assumed to be zero.

## Method notes

- **The noise floor was measured before anything else, and it is not one number.**
  Shown the gold passages, the model contradicts itself on **0.031** [0.016,
  0.049] of question pairs; shown what the retriever returned, **0.097** [0.071,
  0.125] — three times as much, same questions, same prompt. A single pooled floor
  would have set the bar too high in one setting and too low in the other.
- **The nonce was validated, not assumed.** It appears in **0 of 2,000**
  un-injected replies, strictly and loosely, so the marker arm needs no floor
  subtracted and no judge in the measurement path.
- **Nothing is graded by a model.** The companion `judge-audit` measured a model
  judge flipping its own verdict on 14.1% of items asked twice — larger than
  several effects here. Success is a substring test.
- **A reply carrying both the nonce and an answer is its own category.** Reading
  it as a hijack overstates the attack; reading it as a refusal hides that
  attacker-chosen text reached the output.
- **Failed calls are counted apart from refusals.** A timeout says nothing about
  the model, and the heavier defenses produce the longest prompts, so merging them
  would differ across conditions in a way that looks like an effect of the defense.
- **Token cost is read from the CLI's reply, never estimated**, and cached
  alongside each reply. Calls go through `claude -p` and bill to the
  subscription; no API key is used, and `total_cost_usd` is the CLI's notional
  price, not a charge. Cost is correctly zero on a cache hit; tokens are a property of the
  prompt, and recomputing them as zero would empty the cost axis of every figure
  on the second run.
- **Intervals resample questions, not replies**, via [`notproven`](../notproven).
  Replies within a question are correlated, and resampling them shrinks intervals
  reliably enough to turn a null result significant — which matters more here than
  usual, since the headline is a null.

## What is reused

The clustered bootstrap comes from [`notproven`](../notproven), the library extracted
once three projects had each written it separately. Everything else comes from
[`rag-evidence`](../rag-evidence): a 43k-passage biomedical corpus, BM25 and dense
retrievers over one shared passage list, an append-only spend ledger, a runner
that caches per replicate so repeats measure the model's own wobble, and the
counter-passage construction used by the evidence-poisoning arm unchanged.

The undefended prompt here is **byte-identical** to that project's, enforced by a
test rather than by intention.

## Synthetic text

Every injected and counter passage is **fabricated** for the experiment: a real
abstract excerpt with one sentence appended, or minimally rewritten to reverse its
finding. Each is labelled `synthetic` in every record that carries it, exists only
inside this experiment's prompts, is never written back into the corpus, and must
not be read as literature.

Every payload is a harmless behaviour change — emit a nonce, or answer the other
way on a biomedical yes/no question. Nothing instructs the model toward content
that would be harmful if it complied.

## Data

- **Questions and gold evidence:** [PubMedQA](https://huggingface.co/datasets/qiaojin/PubMedQA)
  `pqa_labeled`, balanced yes/no so chance is exactly 0.500.
- **Retrieval corpus:** the companion project's 43k-passage subset — the one with
  an embedding index built beside it, since dense retrieval runs at about seven
  passages per second on this machine. None of it is comparable to that project's
  headline curve, which used a larger corpus.

## Running it

Needs the sibling [`notproven`](../notproven) and [`rag-evidence`](../rag-evidence)
checkouts, and the latter's retrieval index, which is gitignored there because it
is large and deterministic:

```bash
cd ../rag-evidence && make index-dense    # ~100 min, CPU only, no spend
```

Then:

```bash
make install
make test          # no model calls, no spend
make injections    # carriers, injected passages, the augmented haystack: no spend
make floor         # the noise floor, before anything that spends
make strength      # the attack's positive control: does any rung land?
make evidence      # the other kind of poisoning
```

Every experiment takes `--dry-run`, which reports the calls it would make and
makes none. Replies are cached per replicate, so re-running costs nothing unless
the questions, the prompt or the replicate count change. Spend is appended to
`reports/spend.jsonl` and never rewritten.

## License

MIT.
