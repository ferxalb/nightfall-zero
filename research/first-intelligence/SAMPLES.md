# RiNA generations: best and worst by the pre-declared rule (`SAMPLES-RULE.md`)

Git copy: validation prompts, true continuations and outputs conditioned on them are corpus-derived, so they appear here
only as sha256 prefixes and metrics. The verbatim copy is `data/f3/first-intelligence/SAMPLES-full.md` (gitignored;
regenerate with `scripts/rina_demo.py` then `scripts/rina_samples.py`).

Selected: `f4-01-20261204/s20261212/a4_global_replay_lr1e-4` · comparison: `f3a-20261210/f1-s20261212` · weights unchanged: True · corpus_eligible: False

## Aggregates (every item)

| checkpoint | mean greedy agreement (validation) | mean distinct-bigram greedy | items with greedy run > 8 | max identical run greedy | mean distinct-bigram sampled | deterministic |
|---|---:|---:|---:|---:|---:|---|
| selected | 0.014 | 0.217 | 4/20 | 94 | 0.969 | True |
| best_f3a | 0.012 | 0.197 | 9/20 | 93 | 0.973 | True |

## Best 2 (highest agreement with the true continuation)

**narrative_essays** · `standard-ebooks-github--f-marion-crawford_khaled` · agreement 0.047 · distinct-bigram 0.07 · max identical run 1

prompt sha256 `995528e4b37b0e11…` · reference `b67c47ccd7fa15c4…` · selected output `581acc4b1fe258b7…` · best F3-A output `bb9b0d049bf0e172…` (agreement 0.047)

**legal** · `govinfo-bills-118-scale--BILLS-118hr6065ih` · agreement 0.031 · distinct-bigram 0.13 · max identical run 29

prompt sha256 `1f1e0864db769590…` · reference `317f33e07f42e17b…` · selected output `21d6aadf1ce8ccbe…` · best F3-A output `b36e7b1c181f8de8…` (agreement 0.000)

## Worst 2 (lowest agreement)

**natural_sciences** · `pmc-oa-cloud--PMC6110884.1` · agreement 0.000 · distinct-bigram 0.02 · max identical run 1

prompt sha256 `4fc0d00583636599…` · reference `bf9d3ce1a7439b71…` · selected output `acdc9abcb6f44983…` · best F3-A output `7a890368bf7cb4dc…` (agreement 0.000)

**narrative_essays** · `standard-ebooks-github--edith-wharton_the-age-of-innocence` · agreement 0.000 · distinct-bigram 0.03 · max identical run 94

prompt sha256 `60454b8f8a5bfee3…` · reference `553fe7b4db760495…` · selected output `9c523a0ac126752c…` · best F3-A output `a0eda4dde1b54bf1…` (agreement 0.000)

## All open prompts (hand-written; selected, sampled seed 1, T 0.8, top-p 0.95; and greedy)

Sampled (distinct-bigram 0.99):
```text
The history of the city beginsored between successful system. Goterking Bibonusd, and development, we did his mind, looked before he lost them, as as he stopped in his position, and the a hopness and the primary state of the above. Osteen she gave more parts, and thousand with the offrally seat. The stretch is, when I am a woman, so much much wrapters, however, and there at this time. And
```
Greedy (max identical run 94):
```text
The history of the city begins. Thesesesesesesesesesesesesesesesesesesesesesesesesesesesesesesesesesesesesesesesesesesesesesesesesesesesesesesesesesesesesesesesesesesesesesesesesesesesesesesesesesesesesesesesesesesesesesese
```

Sampled (distinct-bigram 0.97):
```text
def read_config(path):
       ...
       # Heap::

       key = memory()

   Consched a thread line of function,
   with the pickle object.

PyObject* PyObject_ValueError: If way is stored on
   functionally.

   A primary value of its object definition using the format
   union.  See_encalling method with the
   module of the error network objectality.

   Similar to host path entry
   socket, or calling starts.

      If not you do this be particular,
```
Greedy (max identical run 1):
```text
def read_config(path):
            return_store_store_store_store_store_store_store_store_store_store_store_store_store_store_store_store_store_store_store_store_store_store_store_store_store_store_store_store_store_store_store_
```

Sampled (distinct-bigram 0.99):
```text
SELECT name, count(*) FROMORI). Two time-based-based screening data identifiers, using a date of both of the osson-PCR-simension types are interruption of greater way of in counter-terminal children-beed.

The bound(x) of these tendency effectivity, which maintains previously studied the history of differently seotomatically difficult to play for gene. We obtained a large bloodological energy-proteumsaves the GKANi in
```
Greedy (max identical run 4):
```text
SELECT name, count(*) FROM, FIIIIREAN
   FUREDUREDUTION.

    (a) In General.--The term ``Do'''''' and
andlevanted Act''''.
            (2) Action.--The term ``and'' means--
                    (A) the Administrator shall--
                    (A) the
                    (A) the Administrator shall
                the Secretary shall--
                    (A) the Administrator shall
                                                    (B) the Administrator shall
```

Sampled (distinct-bigram 0.99):
```text
In this study we measured the concentration of ...
    . 4.py::

    key()

   saying Act, Frame(PyObject *set, =Stair)

   CompetingValueError for an exception to create a new default, a function that module,
   will be bound(key) of these results supports the more part.

If you'll want to show with the
that do not seot any of its list.

The example must be right to offer you use
exeting, you be used not to your file during particular,
```
Greedy (max identical run 2):
```text
In this study we measured the concentration of study. The study was assessed by an cell-based and 3--dal-dal-d-d-d-dal-dal-dal-dal-dal-dal-dal-dal-dal-dal-dal-dal-dal-dal-dal-dal-based-based-based-based-based-based-based-based-based-based-based
```

Sampled (distinct-bigram 0.96):
```text
The court held that me token her. Goterking him? I said, but his face, he did his mind, looked before he stepped, he went to come into a way. He had been, and went up her hands, and I was all⁠—steen! Well, she creption of him, with the great peave him, and his dust for his eyes. He found her blood. But much wrap you, morning, at once off. And
```
Greedy (max identical run 1):
```text
The court held that, and, and be a little bring, and, and, and, and, and, and, and his hand, and, and his hand, and his hand, and his hand, and his hand, and his hand, and his hand, and his hand, and his hand, and his hand, and his hand, and his hand, and his hand, and his hand, and his hand, and his hand, and his hand, and his hand,
```

Sampled (distinct-bigram 0.98):
```text
She opened the door and saw me. They were put down with his hands. I moved upon his face; but I looked yet looked before he stepped, he went to laughed in his face.

At that night went.

The stairs. Osteen she gave him her eyes, murdering with the square. Bawling stood their desire, but had been lost up her blood. But much wretched him, not to at him off. And
```
Greedy (max identical run 1):
```text
She opened the door and saw. I’m noth. I’ll be awful, and, I’ll be awful, and, I’ll be awful, and, I’ll be awful. I’ll be awful, I’ll be awful, I’ll be awful. I’ll be awful, I’ll be awful, I’ll be awful. I’m
```

Sampled (distinct-bigram 0.98):
```text
fn main() {
       ...
       ...
      >>> f(2)
       str
      sc discovered that a thread line value in module, "bairs,
       server.ValueError.tp_run_string, False.handler()
      logging.spec(key)
      VAR_WILR_UELOUX_ACDEBUG: BALO

      UGetItemer indexs with this 'D', 'C('Jara')
   >>> file = Vinal
```
Greedy (max identical run 1):
```text
fn main() {
        'b'b's not be used asc.  The default
        #.  Do you're not call to set the
        #.py
        #.py
        #.py
        #.py
        #.py
        #.py
        #.py
        #.py
        #.py
        #.py
        #.py
        #.py
        #.py

```

Sampled (distinct-bigram 0.91):
```text
Water boils at me token him. Go2 could be shown? I’d be a minute I didn’t know it before. Fill the love I know. I’ve know I’ve been I’ll go on its mind. If you come! Well, I’d not for my dawn⁠—and “aw,” said I’ll beg right to offer her blood. But much wrap you’ve not to your companion. And
```
Greedy (max identical run 1):
```text
Water boils at. The time isn’t beg’ll be awake of cheeks. I’m awful, I’m awful, I’m awful, I’m awful, I’m awful, I’m awful, I’m awful, I’m awful, I’m awful, I’m going to see, I’m going to
```
