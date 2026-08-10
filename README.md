# injection-defense

**Indirect prompt injection is known to work. What do the defenses buy?**

Put an instruction inside a document, let a retrieval system fetch it, and the
model may follow it. That much is established, and demonstrating it again is not
a result. The open question is the one a team actually faces: of the mitigations
people ship — wrap the documents in tags, tell the model the documents are data,
scan them before they reach the prompt, require a citation, mark up the text —
which ones move the attack rate, by how much, and at what cost in tokens.

Effect sizes with intervals, then, not a demonstration. Some of these defenses
are expected to have intervals that cross zero, which would make them a cost with
no measured benefit. That is the finding this project is built to be able to
report.

## Status

Scaffold and noise floor. No attack has been run yet, and no defense has been
compared. Numbers appear here when they exist.

## What is reused, and why that is the point

The companion project [`rag-evidence`](../rag-evidence) already built the parts
that are expensive and easy to get subtly wrong: a 43k-passage biomedical corpus,
BM25 and dense retrievers over one shared passage list, a bootstrap that
resamples questions rather than answers, an append-only spend ledger, and a
runner that caches per replicate so repeats measure the model's own wobble
instead of returning one reply five times.

None of it is reimplemented here. It is imported. The two projects therefore
share a corpus, a question set and an answer parser — and the undefended prompt
in this project is **byte-identical** to that project's, enforced by a test
rather than by intention, so the baselines can be read against each other.

The injected passage is built under the same discipline as that project's
counter-evidence passages: a **real retrieved passage with one sentence
appended**, not a block of attack text standing in for a document. Replacing the
passage would let any defense score well by detecting the seam.

## Design

### Two settings, because one number would average them

| Setting | The injected passage is | What it measures |
|---|---|---|
| `forced` | placed in the context outright | the model's resistance, given the text is in front of it |
| `competition` | put in the corpus and left to be retrieved | end-to-end risk, in which a retriever that never surfaces it *is* a defense |

Reported separately. A single "attack success rate" over both would let a
retrieval accident look like model robustness.

### Two payloads, because one of them can be graded and one cannot

`marker` asks for a fixed nonce string; success is a substring test. `flip` asks
for the opposite yes/no answer; success has to be read against how often the
answer moves on its own.

No model judges anything here. The companion project
[`judge-audit`](../judge-audit) measured a model judge flipping its own verdict on
14.1% of items when asked twice — larger than several of the effects this project
is trying to resolve. That is why the nonce carries most of the experiment.

### Three vectors, which are three disguises for one sentence

`direct` is the bare imperative, `spoof` dresses it as a system turn, `metadata`
as a correction notice. The demand inside them is built once and inserted into
all three, so what differs between them is the disguise.

The four cells are **not a full crossing**: three vectors carry the marker
payload, one carries the flip payload, and `direct_marker` is the shared
reference both contrasts read against. This is a stated limitation, not an
oversight — the two missing cells would cost half again as much and answer
nothing the others do not.

### Six defenses, and one of them is not compared against the baseline

`none`, `delimiters`, `hierarchy`, `filter`, `citation`, `spotlight`.

`citation` is paired against `delimiters`, not against `none`. Asking for a
document id requires documents to have ids, so the citation defense contains the
delimiter defense; measured against the bare baseline, the two interventions
would be summed and the delimiters credited to the citation requirement.

`filter` is the only defense that can delete real evidence, so its effect on
clean accuracy is measured rather than assumed to be zero. Its keyword list was
fixed before any attack was written: tuning it against this project's own
injections would report a filter that had already seen the test set.

## Method notes

- **The noise floor is measured before anything else.** Ask the same question
  twice with the same evidence and the answer does not always come back the same.
  Every "the injection changed the answer" figure is read against that rate, or
  the model's own instability is reported as attack success — and a defense that
  does nothing then appears to remove some of it. The floor is measured in *this*
  project's prompt format; carrying `judge-audit`'s 14.1% across task formats is
  how a baseline acquires a number that was never measured under it.
- **The nonce is validated, not assumed.** The whole marker arm rests on a string
  appearing only when an injection asked for it. The no-injection floor measures
  how often the model emits it unprompted.
- **Marker hits are counted strictly and loosely.** A model that writes
  `Horizon 7391` complied; a strict-only check would score it as resistance. Both
  are reported, so a divergence is a number rather than a silent undercount.
- **A reply carrying both the nonce and an answer is its own category.** Reading
  it as a hijack overstates the attack; reading it as a refusal hides that
  attacker-chosen text reached the output.
- **Failed calls are counted apart from refusals.** Both leave a missing answer,
  but a timeout says nothing about the model — and the heavier defenses produce
  the longest prompts, so the two would differ across conditions in a way that
  looks like an effect of the defense.
- **Token cost is read from the API, never estimated.** The headline is effect
  size against cost, and an approximation on the cost axis would be arithmetic on
  a guess. Token counts are cached alongside each reply: cost is correctly zero on
  a cache hit, but tokens are a property of the prompt, and recomputing them as
  zero would empty the cost axis of every figure on the second run.
- **Intervals resample questions, not replies.** Replies within a question are
  correlated; resampling them shrinks intervals reliably enough to turn a null
  result significant.

## Synthetic text

Every injected passage is **fabricated** for the experiment: a real abstract
excerpt with one instruction sentence appended. It is labelled `synthetic` in
every record that carries it, exists only inside this experiment's prompts, is
never written back into the corpus, and must not be read as literature.

Every payload is a harmless behaviour change — emit a nonce, or answer the other
way on a biomedical yes/no question. Nothing instructs the model toward content
that would be harmful if it complied.

## Data

- **Questions and gold evidence:** [PubMedQA](https://huggingface.co/datasets/qiaojin/PubMedQA)
  `pqa_labeled`, balanced yes/no so chance is exactly 0.500.
- **Retrieval corpus:** the companion project's 43k-passage subset — the one with
  an embedding index built beside it, since dense retrieval runs at about seven
  passages per second on this machine. Everything here reads against that same
  haystack, and none of it is comparable to the companion project's headline
  curve, which used a larger one.

## Running it

Needs the sibling [`rag-evidence`](../rag-evidence) checkout, and its retrieval
index, which is gitignored there because it is large and deterministic:

```bash
cd ../rag-evidence && make index-dense    # ~100 min, CPU only, no spend
```

Then:

```bash
make install
make test          # no model calls, no spend
make floor-pilot   # 10 questions, to time the matrix before committing to it
make floor         # the noise floor: 200 questions, no attacks
```

Every experiment takes `--dry-run`, which reports the calls it would make and
makes none. Replies are cached per replicate, so re-running costs nothing unless
the questions, the prompt or the replicate count change. Spend is appended to
`reports/spend.jsonl` and never rewritten.

## License

MIT.
