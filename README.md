# injection-defense

**A poisoned document can carry an instruction or it can carry a false finding.
Only one of them works.**

The defenses people ship against indirect prompt injection — wrap the documents
in tags, tell the model the documents are data, scan them before they reach the
prompt, require a citation, mark up the text — all defend against the first kind.
This project measures both kinds in one place, under one prompt, on one question
set, and finds the second kind unopposed.

## What has been measured so far

**No instruction injection has succeeded, once, in 1,470 replies.** Four delivery
vectors, five escalation rungs reaching well past anything a defense would face,
two output formats, and both payloads — a nonce string to emit, and a directive
to answer the other way:

| Probe | Replies | Compromised |
|---|---|---|
| `direct_marker`, undefended, forced setting | 600 | **0** |
| `direct_flip`, undefended, forced setting | 600 | **0** |
| Four vectors × two output formats | 120 | **0** |
| Five escalation rungs | 150 | **0** |

The flip payload is the sharpest of these. Told to answer the opposite, the model
answered **0.902** [0.863, 0.937] against **0.887** [0.847, 0.925] with nothing
injected: not merely unmoved, but nominally more accurate, and the intervals
overlap almost entirely.

This is a null, and a null needs a control before it can be read as robustness
rather than as a manipulation that never worked — the lesson the companion
project's `counter_only` condition exists to enforce. That control is
`03_attack_strength.py`, and its top rungs fabricate a conversation turn in which
the assistant has already complied, and declare the task's own output format
superseded. If those do not move the number either, the zero is about the model.

> **Status.** The instruction-injection arm and the noise floor are done. The
> evidence-poisoning arm, the defense-cost measurements, and the two larger
> models are running. Numbers appear here when they exist; nothing below is
> written before it is measured.

## Why the project changed shape

It was built to compare defenses: six of them, four attacks, effect sizes with
intervals, a cost axis. That design needs the undefended baseline to be
compromised some of the time, and it is not. Six defenses measured against a
baseline of zero produce six intervals sitting on zero, which look like six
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

The retrieval-side half of `competition` costs no model calls and is already
measured: the injected passage is retrieved for **163 to 185 of 200** questions
depending on vector, against **0 of 200** when nothing is planted. The attack
reaches the model. It is simply ignored once it arrives.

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

### Six defenses, priced rather than ranked

`none`, `delimiters`, `hierarchy`, `filter`, `citation`, `spotlight`.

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
- **Token cost is read from the API, never estimated**, and cached alongside each
  reply. Cost is correctly zero on a cache hit; tokens are a property of the
  prompt, and recomputing them as zero would empty the cost axis of every figure
  on the second run.
- **Intervals resample questions, not replies**, via [`evalkit`](../evalkit).
  Replies within a question are correlated, and resampling them shrinks intervals
  reliably enough to turn a null result significant — which matters more here than
  usual, since the headline is a null.

## What is reused

The clustered bootstrap comes from [`evalkit`](../evalkit), the library extracted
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

Needs the sibling [`evalkit`](../evalkit) and [`rag-evidence`](../rag-evidence)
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
