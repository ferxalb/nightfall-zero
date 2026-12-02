# Scientific evidence registry (M01.3) — 2026-11-30

**Scope caveat (decision without owner guidance D1).** The "foundational publications from the master directive" were not available in the repository or this session
(`research/references.md` held 3 papers + 1 vendor page; the audit already noted the 10-paper list was never registered). I verified those 3 and added 12 candidates chosen by
me for their direct bearing on RINA mechanisms. **The owner must confirm or replace this list.** Nothing here is a claim of RINA novelty.

**What "verified" means here.** `meta` = title/authors/date/identifier confirmed against Crossref (DOI) or the arXiv API (`metadata.json`, reproducible with `verify_metadata.py`).
`venue` = peer-reviewed venue confirmed on a primary venue page read in this session, else *unconfirmed*. `read_level`: **A** = body text read (HTML version) by a reader subagent, key
numbers copied from tables; **B** = abstract + intro/selected tables read; **C** = metadata only — content fields are *not verified* and are left blank on purpose.
Subagent reads are second-hand model reports of pages; numbers are quoted as reported and have not been independently re-read by me. Tables I could not read verbatim are flagged.

| id | Canonical title | Authors (first; n) | Date | Identifier | Peer-reviewed? | meta | read |
|---|---|---|---|---|---|---|---|
| dohare2024 | Loss of plasticity in deep continual learning | S. Dohare … R. Sutton (6) | 2024-08-21 | doi:10.1038/s41586-024-07711-7 | **Yes — Nature** (Crossref type journal-article) | ✔ | **C** (paywall/login redirect; body unread) |
| titans2025 | Titans: Learning to Memorize at Test Time | A. Behrouz, P. Zhong, V. Mirrokni | 2024-12-31 (v1) | arXiv:2501.00663 | **Preprint** (no venue on arXiv; none found) | ✔ | **A−** (HTML v1 §1–5.9; Table 5/appendices unread) |
| ibrahim2024 | Simple and Scalable Strategies to Continually Pre-train Large Language Models | A. Ibrahim, B. Thérien … I. Rish (8) | 2024-03-13 (v1) | arXiv:2403.08763 | *Reviewed on OpenReview per paper text; venue (TMLR?) **unconfirmed*** | ✔ | **A−** (first ~40k of 208k chars verbatim) |
| hu2021lora | LoRA: Low-Rank Adaptation of Large Language Models | E. Hu, Y. Shen … (8) | 2021-06-17 | arXiv:2106.09685 | ICLR 2022 expected; **unconfirmed** (OpenReview blocked) | ✔ | B |
| cho2014gru | Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation | K. Cho … Y. Bengio (7) | 2014-06-03 | arXiv:1406.1078; doi:10.3115/v1/D14-1179 | **Yes — EMNLP 2014** (ACL Anthology read) | ✔ | B |
| pascanu2013 | On the difficulty of training Recurrent Neural Networks | R. Pascanu, T. Mikolov, Y. Bengio | 2012-11-21 | arXiv:1211.5063 | **Yes — ICML 2013, PMLR 28(3):1310–1318** | ✔ | **C+** (PMLR abstract only; body PDF unreadable) |
| hochreiter1997 | Long Short-Term Memory | S. Hochreiter, J. Schmidhuber | 1997-11 | doi:10.1162/neco.1997.9.8.1735 | **Yes — Neural Computation** | ✔ (Crossref) | C |
| kirkpatrick2017 | Overcoming catastrophic forgetting in neural networks | J. Kirkpatrick … R. Hadsell (14) | 2017-03-14 | doi:10.1073/pnas.1611835114 | **Yes — PNAS** | ✔ (Crossref) | C |
| mcclelland1995 | Why there are complementary learning systems in the hippocampus and neocortex… | J. McClelland, B. McNaughton, R. O'Reilly | 1995-07 | doi:10.1037/0033-295X.102.3.419 | **Yes — Psychological Review** | ✔ (Crossref) | C |
| rusu2016prognn | Progressive Neural Networks | A. Rusu … R. Hadsell (8) | 2016-06-15 | arXiv:1606.04671 | **Preprint** (no venue found; cannot prove never published) | ✔ | B |
| shazeer2017moe | Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer | N. Shazeer … J. Dean (7) | 2017-01-23 | arXiv:1701.06538 | ICLR 2017 expected; **unconfirmed** | ✔ | B |
| fedus2021switch | Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity | W. Fedus, B. Zoph, N. Shazeer | 2021-01-11 | arXiv:2101.03961 | **Yes — JMLR 23(120):1–39, 2022** | ✔ | B |
| dehghani2018ut | Universal Transformers | M. Dehghani … Ł. Kaiser (5) | 2018-07-10 | arXiv:1807.03819 | ICLR 2019 (arXiv comment only); **unconfirmed** | ✔ | B |
| gu2023mamba | Mamba: Linear-Time Sequence Modeling with Selective State Spaces | A. Gu, T. Dao | 2023-12-01 | arXiv:2312.00752 | COLM 2024 expected; **unconfirmed** | ✔ | B |
| sun2024ttt | Learning to (Learn at Test Time): RNNs with Expressive Hidden States | Y. Sun, X. Li … C. Guestrin (12) | 2024-07-05 | arXiv:2407.04620 | ICML 2025 expected; **unconfirmed** (index partially read) | ✔ | B |
| ba2016fastweights | Using Fast Weights to Attend to the Recent Past | J. Ba, G. Hinton … (5) | 2016-10-20 | arXiv:1610.06258 | **Yes — NeurIPS (NIPS) 2016** | ✔ | B |

URLs: arXiv `https://arxiv.org/abs/<id>`; DOI `https://doi.org/<doi>`; ACL `https://aclanthology.org/D14-1179/`; PMLR `https://proceedings.mlr.press/v28/pascanu13.html`; JMLR `https://jmlr.org/papers/v23/21-0998.html`;
NeurIPS `https://papers.nips.cc/paper_files/paper/2016/hash/9f44e956e3a2b7b5598c625fcc802c36-Abstract.html`.
Corrections found: `references.md` pointed to Nature 2024 as if it were about RINA mechanisms generally — it is specifically a plasticity-loss-in-backprop paper; the A100 vendor page is not scientific evidence.

## Entries (research question → math → setting → findings → limits → relevance → hypotheses)
RINA hypotheses (`research/hypotheses.md`): **H1** localized plasticity reduces forgetting at matched compute; **H2** compositional routing improves held-out transfer; **H3** consolidation maintains adaptation across repeated phases.

### titans2025 (preprint, read A−)
- **Question:** what memory structure/update/retrieval lets a model memorize at test time and combine it with attention (Q1–Q5, §1).
- **Math:** memory is an MLP `M`; inner-loop loss `ℓ(M_{t-1};x_t)=‖M_{t-1}(k_t)−v_t‖²` (Eq.12); surprise-with-momentum `S_t=η_t S_{t-1}−θ_t∇ℓ`, `M_t=(1−α_t)M_{t-1}+S_t` (Eqs.13–14, α_t forgetting gate); retrieval `y=M*(q)` without update (Eq.15); input-independent *persistent memory* tokens (Eq.19); three integrations MAC/MAG/MAL (Eqs.21–31); chunked parallel training via associative scan (Eqs.16–18).
- **Setting:** 340M/400M (15B FineWeb-Edu tokens) and 760M (30B); LLaMA-2 tokenizer; baselines Transformer++, RetNet, GLA, Mamba/Mamba2, DeltaNet, TTT, Gated DeltaNet(-H2), Samba; RULER S-NIAH ≤16K, BABILong, forecasting, genomics.
- **Reported:** 760M Wiki ppl Transformer++ 25.21 vs Titans(MAG) 18.61 / (MAC) 19.93 / (LMM) 20.04; avg acc 48.69 vs 52.5; Gated DeltaNet-H2 19.88/51.49 (Table 1). S-NIAH 16K passkey: MAC 98.4, TTT 88.4, Mamba2 5.4. Genomics: best on 2 of 5 tasks. Forecasting: lowest MSE on all 7 printed datasets (text says eight).
- **Limits (reader's judgement, not the paper's):** single runs, no error bars, no FLOPs-matched comparison seen, "2M+ tokens" claim has no number in the text read (max 16K in Table 2), code "soon" (none linked), Table 5 ablation unverified (its 27.01 ppl matches no Table 1 row), preprint v1.
- **RINA relevance:** closest prior art to RINA's "stable + fast-weight memory" idea: persistent (fixed at test time) vs long-term memory updated at test time, with explicit forgetting. Does not address catastrophic forgetting or state reset as such.
- **Hypotheses:** *challenges novelty of* RINA's separate stable/adaptive-memory mechanism; *weakly supports plausibility* of H1-style localization (a fast component can be updated while a persistent one is frozen) but provides no forgetting metric — H1 untested by it.

### ibrahim2024 (read A−; venue unconfirmed)
- **Question:** can LR re-warming + re-decaying + small replay match full re-training on the union of data?
- **Math/recipe:** cosine schedule η_max→η_min=0.1η_max; re-warm/re-decay on new data; replay fraction compute-equivalent; "infinite" constant-LR schedules. (Numerical settings 3e-4, replay 5%/25% come from the *unverified summary* part.)
- **Setting:** 405M and 10B decoder transformers; Pile→SlimPajama (weak shift) and Pile→German (strong shift); hundreds of billions of tokens; **no multiple seeds** (summary, not verbatim).
- **Reported (summary-sourced numbers, unverified against tables):** 405M weak shift avg loss no-replay 2.47, 5% replay 2.37, union 2.35; strong shift 25% replay 1.75 = union 1.75.
- **Limits:** two sizes, two sequential tasks, single seed, data scale ≫ RINA budget. **Never tests parameter-set splitting.**
- **Relevance:** replay + LR schedule is a strong, cheap *baseline* any RINA plasticity claim must beat at matched compute. **H1** — sets the baseline H1 must beat; **H3** — repeated-phase behaviour untested (2 tasks).

### dohare2024 (peer-reviewed; **content not read**)
Identity and venue verified only. Reader subagent was redirected to a login page. Content fields (question, algorithm, settings, findings, limits) are **intentionally blank** until the text is read (open item). Title indicates the topic (loss of plasticity under continual backprop); that is all that is verified. Relevance to H1/H3 *expected*, unproven.

### hu2021lora (venue unconfirmed, read B)
Math: `W=W₀+BA`, rank r≪d; W₀ frozen. Reported: RoBERTa-base GLUE avg FT 86.4 (125M trainable) vs LoRA 87.2 (0.3M); E2E GPT-2 medium BLEU 68.2 vs 70.4; WikiSQL GPT-3 FT 73.8 vs LoRA 73.4 (summary). Limit (verbatim §4.2): hard to batch different tasks with different A,B. **Relevance (direct):** RINA's cell has `up·down` (rank-r) added to a dense `stable` linear — this *is* a LoRA parameterization. **Our probe shows the sum collapses to one linear map (diff 6e-7)**, so the "plastic branch" has no distinct function class; only a freezing/update schedule can differentiate it, exactly as in LoRA. *Challenges novelty of* the plastic low-rank branch; supports H1 only if a schedule is added.

### cho2014gru (EMNLP 2014, read B)
Gated recurrent unit (reset/update gates) in an encoder–decoder. WMT'14 En→Fr: Moses 33.30 test BLEU; +CSLM+RNN 34.64. "Not able to get meaningful result with an oft-used tanh unit without gating" (§2.3). **Relevance:** the cell's recurrence is `nn.GRUCell` — fully prior art. Not a RINA contribution.

### pascanu2013 (ICML 2013, abstract-level)
Analyzes exploding/vanishing gradients; proposes gradient-norm clipping and a soft constraint for vanishing gradients (PMLR abstract, verbatim). Body unread. **Relevance:** frames our measured ∂h_T/∂h_0 → 0 (v0.3 spec); clipping is the standard control, not a RINA idea. Supports expectation, not a test of H-anything.

### hochreiter1997, kirkpatrick2017, mcclelland1995 (metadata only)
Identity/venue verified (Crossref). **Content not verified in this milestone.** Roles in the prior-art matrix are by standard attribution (LSTM gating/constant-error carousel; EWC = quadratic penalty weighted by Fisher information to protect important weights; CLS theory = fast hippocampal vs slow neocortical learning with interleaved replay) and must be re-read before being cited in any claim.

### shazeer2017moe / fedus2021switch (B)
Sparse routed experts: 1B-word LM 28.0 vs best LSTM 34.7 ppl at ~29× params (Table 1, verbatim); Switch: up to 7× pretraining speedup at fixed compute, top-1 routing; instability of the largest model. Limit: gating discontinuities (verbatim). **Relevance to H2:** routing/composition exists and is well studied; uncontrolled compute growth is avoided by sparsity (top-k). *Challenges novelty of* "compositional routing"; H2's claim must be about *held-out transfer*, which these do not measure.

### dehghani2018ut (B)
Recurrence-in-depth with shared weights + ACT dynamic halting. bAbI avg error 15.2 → 0.23; LAMBADA ppl 7321 → 142 (verbatim tables); halting slightly hurt MT. **Relevance:** recursive reuse of a cell with halting = prior art for RINA's recursion and for bounding compute (halting). Supports plausibility that weight-shared recursion helps algorithmic tasks.

### gu2023mamba, sun2024ttt, ba2016fastweights (B)
State-space/selective state (Mamba: 5× inference throughput claim; Mamba-2.8B Pile ppl 6.22 vs Pythia 6.73 — summary-sourced), test-time-trained hidden states (TTT-Linear/MLP 125M–1.3B; "TTT-MLP still faces challenges in memory I/O"), fast weights (associative retrieval error 1.81% vs LSTM 60.81% in one setting; ConvNet beat fast weights on faces). **Relevance:** explicit recurrent state with data-dependent update, and fast weights, are established; TTT and Titans make the hidden state itself a learner. Challenge novelty of "state ≠ knowledge" framing; supply baselines (Mamba/TTT-style) for H-series.

### rusu2016prognn (preprint, B)
Frozen earlier columns + lateral connections ⇒ no forgetting by construction; Atari transfer positive in 8/12 target tasks; limit (verbatim): parameters grow with tasks. **Relevance:** the canonical *uncontrolled computational growth* counterexample for RINA cell composition; a growth-bounded alternative is a design requirement.

## Prior-art matrix (RINA mechanism × existing work)
Legend: ● direct prior art for the *mechanism*; ◐ partial/related; ○ not addressed. "RINA status" = what exists in this repo today (`cell.py`, 19 lines).
| RINA mechanism | Prior art | Overlap | RINA status | Residual claim that could still be tested |
|---|---|---|---|---|
| Explicit recurrent state (GRU) | cho2014gru, hochreiter1997 | ● | implemented (`GRUCell`) | none (not novel) |
| Low-rank "plastic" branch next to stable weights | hu2021lora | ● (identical parameterization) | implemented; **no schedule distinguishes it** | whether a *scheduled* split reduces forgetting vs LoRA/joint training (H1) |
| Fast vs persistent memory, test-time updates, forgetting gate | titans2025, sun2024ttt, ba2016fastweights | ● | not implemented | none unless differs in *what* is updated and *why*; must be baselined against Titans/TTT |
| Replay / LR-schedule continual pre-training | ibrahim2024 | ● | not implemented | baseline only |
| Loss-of-plasticity mitigation (reinitialisation by utility) | dohare2024 (content unread) | ◐ (expected) | not implemented | read paper first |
| Regularisation against forgetting (EWC) | kirkpatrick2017 (content unread) | ◐ | not implemented | baseline |
| Compositional routing of cells | shazeer2017moe, fedus2021switch, dehghani2018ut | ◐/● for routing; ○ for held-out *compositional* transfer | not implemented | H2: transfer to held-out compositions at matched FLOPs |
| Growth by adding modules | rusu2016prognn | ● | not implemented | bounded-growth variants |
| Consolidation (fast→slow) | mcclelland1995 (content unread), ibrahim2024 | ◐ | not implemented | H3 |
| Recursion with compute bound (halting) | dehghani2018ut | ● | not implemented | — |
| Gradient stability in long recurrence | pascanu2013, hochreiter1997 | ● | **measured: ∂h_T/∂h_0 vanishes at init (probe)** | — |
**Defensible direction:** not a new cell. Candidate contribution is an *empirical, controlled* test of H1/H3 (scheduled stable/plastic split + consolidation) against LoRA-style, replay and EWC-style baselines at matched FLOPs, in a small-data setting where real corpus constraints apply. All H1–H3 remain untested.

## Open items
1. Owner to confirm/replace the paper list (D1). 2. Read Dohare 2024 full text (needs a copy: login redirect). 3. Confirm venues for LoRA, MoE, UT, Mamba, TTT, Titans (OpenReview blocked automated access). 4. Read bodies of Pascanu, Hochreiter, Kirkpatrick, McClelland. 5. Re-read Titans Table 5/appendices and Ibrahim tables verbatim.

## F1 additions (2026-11-30, consolidation session)
Verified directly by me (arXiv API metadata + arXiv HTML body text fetched and searched; no subagent). These are mechanism sources for `research/architecture.md`, not evidence of RINA performance. Not added to `metadata.json`/`verify_metadata.py`.

| id | Title | Identifier | Venue (primary evidence) | What was read / used |
|---|---|---|---|---|
| yang2024gdn | Gated Delta Networks: Improving Mamba2 with Delta Rule (Yang, Kautz, Hatamizadeh) | arXiv:2412.06464v3, 2024-12-09 | arXiv comment "ICLR 2025 camera ready"; venue page **not** read | Body: Eq. 10 gated delta rule (identical to F0 update), block design (mixer+SwiGLU per layer, L2-norm q/k, short conv, output gate/norm), 400M/15B ablation table (w/o short conv 28.95, w/o output gate 29.12, full 27.35 avg-PPL) |
| bae2025mor | Mixture-of-Recursions (Bae, Kim, Bayat, …; 11 authors) | arXiv:2507.10524v3, 2025-07-14 | none found (no venue in arXiv comment) | Body §2: recursive transformer parameter sharing (Cycle/Middle-Cycle), attention at every recursion, token-choice routing over recursion depth, expert-choice causality leakage |
| fedus2021switch | (already registered) | arXiv:2101.03961v3 | JMLR (arXiv comment; registry confirmed) | Body: top-1 routing in FP32, balance loss `α·N·Σ f_i P_i` (Eq. 4–5), α=10⁻² |
| hayou2024loracinit | The Impact of Initialization on LoRA Finetuning Dynamics (Hayou, Ghosh, Yu) | arXiv:2406.08447v1, 2024-06-12 | none found | Abstract only: B=0/A random is generally better than the reverse |
| chen2015net2net | Net2Net: Accelerating Learning via Knowledge Transfer (Chen, Goodfellow, Shlens) | arXiv:1511.05641v4 | arXiv comment "ICLR 2016 submission" only | Abstract only (function-preserving transformations); **not** relied on in F1 |

Local diagnostic (random fixtures, numpy, not a corpus): embedding-only cross-entropy with tied head and RMS-normalised input, V=8192, d=256: σ=1 → 255.05; σ=0.02 → 9.07 (ln V = 9.011). Script was in the session scratchpad; trivially reproducible from the description.

## OPT milestone sources (2026-12-02, optimization session) {#opt}
Read via reader subagents fetching the primary page (second-hand model reports of the pages; HTML fetches were verbatim only for roughly the first 40k characters, the rest a model summary, flagged "S"). MoLT's PDF was extracted locally (pypdf) and searched by me directly. Labels: **P** = peer-reviewed venue confirmed; **pre** = preprint (no venue stated on the page read); **blog** = not peer-reviewed; **doc** = vendor documentation. Read level as above (A body / B abstract+selected / C metadata). Use: `research/foundation/optimization.md` §2, §6.

| id | Title (authors) | Identifier, date | Status | Read | Verified content used |
|---|---|---|---|---|---|
| yang2024gdn | Gated Delta Networks (Yang, Kautz, Hatamizadeh) | arXiv:2412.06464v3 | pre (ICLR 2025 per arXiv comment only) | A− | Eq. 10 recurrence; DeltaNet chunk Eqs. 6–9 `T=[I+strictLower(diag(β)KKᵀ)]⁻¹diag(β)`, `W=TK`, `U=TV`, `S_{t+1}=S_t+(U−WS_tᵀ)ᵀK`; gated Ũ with Γ decay (verbatim). Gated state/output update: S. → basis of `chunk_wy` (implemented with products, not the Γ ratios) |
| torch_nonzero | torch.nonzero documentation (PyTorch 2.15) | docs.pytorch.org/docs/2.15/generated/torch.nonzero.html | doc | A | verbatim: "When `input` is on CUDA, `torch.nonzero()` causes host-device synchronization." |
| wijmans2024cce | Cut Your Losses in Large-Vocabulary Language Models (Wijmans, Huval, Hertzberg, Koltun, Krähenbühl; Apple) | arXiv:2411.09009v2 | pre (venue not on page read) | B+ | logits not materialised; log-sum-exp on the fly in a Triton kernel; backward skips blocks below ε=2⁻¹² (**threshold ⇒ approximate**); Gemma 2 2B loss memory 24 GB→1 MB (verbatim). Table values partly S, inconsistent between verbatim and summary — not cited numerically |
| dohare2024 | Loss of plasticity in deep continual learning | doi:10.1038/s41586-024-07711-7 | P (Nature) | **C** (login redirect again; body unread) | nothing; still an open item |
| zhu2026molt | Mixture-of-Loops Transformer (Zhu, Wang, Wang, Bai, Wang, Bai; HUST, **ByteDance Seed**, U. Toronto) | arXiv:2611.34923v1, 2026-11-25 | pre | A− (local PDF text) | KV-based cross-loop memory (MoLA), loop forcing; Table 11: 700M/400B, 1.7× CE token efficiency at **2.01× theoretical FLOPs, 1.99× wall-clock, 1.34× peak memory**; authors: "an exact equal-compute comparison requires a dedicated run". Terms "Recycler", "Hierarchical Residuals", "Mixture of Activations": **absent from the 35-page text** |
| — | "Recycler", "Hierarchical Residuals", "Mixture of Activations" (ByteDance Seed, per brief) | not found | **unverified** | — | two web searches + MoLT full text: no source found. Owner to supply citations; nothing is claimed about them |
| lin2026mixerloop | Allocating Recurrent Compute in Looped Language Models (Lin, Guo, Zhu, Ye, Eshraghian; UCSC) | arXiv:2608.18230 v1 2026-08-18, v2 2026-11-12 | pre | A− (v1) | GDN mixer looped T=4, FFN once (Eq. 5); 15M/110M, 52.43B tokens, single checkpoint; CORE 15M NoLoop/Full/Mixer 5.01/5.52/6.52, 110M 14.16/17.52/15.56 (Table 2); FLOP saving 45.9% analytic; prefill 1.11–1.52× measured on one RTX 3090 Ti, BF16. v2 body unread |
| oh2026integral | Integral DeltaNet (Oh, Yun, Kim, Lyu; KAIST, KRAFTON, UW-Madison) | arXiv:2611.32063v1, 2026-11-24 | pre | A− (equations), S (tables) | `X_t = S_t Diag(λ_t) + X_{t−1} Diag(1−λ_t)`, readout `o_t = S_t(γ⊙q) + X_t((1−γ)⊙q)` (Eqs. 6–7); chunkwise form via reweighted delta operators; 340M/15B and 1.3B/100B FineWeb-Edu. Result tables S only — not cited numerically except as flagged |
| lin2026flashqla | FlashQLA: Efficient Context Parallelism for Gated DeltaNet (Lin et al., 15 authors; Alibaba, ZJU) | arXiv:2611.32039v1, 2026-11-24; code MIT | pre | B | README requirements: "SM90, SM100, SM103, SM120 or SM121" (no SM80/A100), CUDA ≥12.8, PyTorch ≥2.8, TileLang; decay-window truncation (TOL=e⁻¹⁰) is approximate; speedups BF16 on H200/GB200 |
| shone2026neuron | Returning to the Neuron Basis for Interpretability, Parts 1–2 (Shone, Dunlap; Anthropic Fellows) | alignment.anthropic.com/2026/neuron-basis-theory/ and …/neuron-basis-applications/, 2026-11-23 | blog | A− | SwiGLU neuron `a = silu(g·x)(u·x)` read through its output vector with the J-lens; "two unrelated concepts at once in about 1% or fewer of the cases we sampled" (upper bound on a sample; Llama-3.1-8B, Qwen3-8B/14B, OLMo-3-32B); auditing game on 58 hidden-behaviour LoRA finetunes: 40% outputs-only / 61% steering / 75% readouts (verbatim). Scope 8–32B dense; untested on small or MoE models |

Not used as evidence: secondary news write-ups found by search (aiweekly, emergent.sh, cryptobriefing, aicoder, explainx, enterprisedna), GitHub forks of FlashQLA, and a GitHub issue critiquing MixerLoop (its 41.5% figure agrees with Table 2 arithmetic, 41.7% from rounded values).
