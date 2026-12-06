# Angular Displacement as a Training Primitive for Open-Weight Models

A hypothesis whitepaper with a pre-registered, falsifiable protocol and small descriptive measurements. The frame is James Jackson's: a transformer layer turns the residual vector, training adjusts those turns, and a weight update might be composed as a sequence of **rotation operators** rather than a nudge in value space.

**Status: recommend-only working draft (v1, 2026-12-06).** The hypothesis is **Open**. Nothing here has been shown to work. The only computed results are small measurements on GPT-2 small. They make the metrics concrete and do not test the hypothesis.

| Artifact | Path |
|---|---|
| Whitepaper (single source) | [`paper/whitepaper.md`](paper/whitepaper.md) |
| LaTeX source (generated from the markdown) + bibliography | [`paper/latex/main.tex`](paper/latex/main.tex), [`paper/latex/refs.bib`](paper/latex/refs.bib), [`paper/latex/template.tex`](paper/latex/template.tex) |
| PDF | [`paper/build-artifacts/whitepaper.pdf`](paper/build-artifacts/whitepaper.pdf) |
| Word | [`paper/build-artifacts/whitepaper.docx`](paper/build-artifacts/whitepaper.docx) |
| Figures (PNG, generated) | [`figures/`](figures/) |
| Raw numbers (CSV / JSON) and run record | [`data/`](data/), [`data/RUNINFO.json`](data/RUNINFO.json) |
| Scripts | [`scripts/`](scripts/) |

## Label legend

Every claim in the paper carries one label.

- **Exact**: a mathematical identity with its derivation, or a statement that a cited source says something. It does not mean we reproduced the source.
- **Observed**: a measured result. Ours are single-run, small-scale and descriptive. Numbers reported by other authors are also Observed, because we did not reproduce them.
- **Open**: a hypothesis, interpretation, estimate or plan.

**No auto-promotion.** A label changes only when a HOLD gate passes and James Jackson approves the change.

## Claim boundaries

**What this repository shows (Observed, GPT-2 small, 32 fixed probe sentences, CPU, seed 0):**

- Per-block angular displacement $\theta_L$ between each block's residual input and output (Figure 1), and path length against net angle (Figure 2). A per-layer principal-angle variant is in Figure 3.
- A rotation-vs-stretch breakdown of the pretrained weight matrices (Figure 4). The same breakdown is applied to real weight deltas from a 60-step fine-tune on a toy memorization task and compared with Gaussian and spectrum-matched random deltas (Figure 5).
- A matched-norm comparison of a Gaussian value edit, a Cayley rotation edit and a stretch-only edit on one MLP matrix, with random edits and no task (Figure 6).

**What it does not show:**

- That a meta-model can write rotation updates (H1). No meta-model was trained.
- That rotation edits add capability value edits cannot (H2). No beyond-reach control was run.
- Anything about Qwen-scale models, held-out task families or real tasks.

**Proposed but not run:** Experiments 0–2 in Section 9 of the paper, with kill criteria (Section 10) and HOLD gates (Section 11).

## HOLD gates (summary)

Promotion means changing a label or stating a result outside this repository. Every promotion is James Jackson's decision. The full table, with the evidence each gate requires, is in Section 11 of the paper.

| Gate | Unlocks | Owner |
|---|---|---|
| G0 Sources | Final related-work citations (baseline confirmation, grafting source) | James Jackson |
| G1 Pre-registration lock | Running Experiment 0 on Qwen (`prereg-v1` tag) | James Jackson |
| G2 Instrument validity | Reading angular statistics as evidence | Weight Bot runs, James approves |
| G3 Experiment 0 verdict (KA1/KA2) | Training meta-models as an H1 test | James Jackson |
| G4 Admission | Calling a task "beyond reach" | Weight Bot runs + independent recount |
| G5 Held-out opening | Evaluating on A3/A6/R3 (once) | James Jackson |
| G6 / G7 | Promoting H1 / H2 | James Jackson |
| G8 Replication | Claims beyond one model | James Jackson |
| G9 IWT tie | Using angular divergence as an IWT training signal | James Jackson |

## Build

Everything regenerates from source on CPU.

```bash
# 1. Python environment (Python 3.13.5 was used for the recorded run)
python -m venv .venv && . .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.5.1
pip install -r requirements.txt

# 2. System tools for the paper (Debian/Ubuntu)
sudo apt-get install --no-install-recommends pandoc texlive-latex-base \
  texlive-latex-recommended texlive-fonts-recommended lmodern

# 3. Numbers -> figures -> paper
export OPENBLAS_NUM_THREADS=1   # multi-threaded BLAS made SVDs ~40x slower on a shared box
python scripts/compute.py        # downloads GPT-2 small (pinned revision), writes data/
python scripts/make_figures.py   # writes figures/*.png from data/ (no model needed)
bash scripts/build_paper.sh      # writes paper/latex/main.tex, PDF and docx
# or all three steps at once:
bash scripts/run_all.sh
```

`paper/whitepaper.md` is the single source. `main.tex` is generated by pandoc using `paper/latex/template.tex`. The PDF is built with pdflatex and bibtex (natbib). The docx is built with pandoc citeproc, with the figures embedded. Edit the markdown, not `main.tex`.

**Dependencies.**

- Python: torch 2.5.1 (CPU), transformers 4.46.3, tokenizers 0.20.3, huggingface_hub, safetensors, numpy 2.1.3 and matplotlib 3.9.2 (pinned in `requirements.txt`).
- System: pandoc ≥ 3.1 (3.1.11.1 used), pdflatex and bibtex from TeX Live with the latex-base, latex-recommended and fonts-recommended collections, plus lmodern.

**Recorded run.** `openai-community/gpt2` at revision `607a30d783dfa663caf39e06633721c8d4cfcd7e`, seed 0, CPU only (no GPU). Hardware and software versions are in `data/RUNINFO.json`.

## Prior art and sources

- **WeightCrack** (prior art, this account): <https://github.com/jacksonjp0311-gif/WeightCrack>, a surgical weight-editing scaffold. Its phases are done on a NumPy proxy only. Results come from the **WeightBridge** work it cites: <https://github.com/jacksonjp0311-gif/WeightBridge>, where direct weight proposals went 0/20.
- **Pallium** (the pre-registration this paper adapts): <https://github.com/jacksonjp0311-gif/pallium>.
- **Interior Web Transformer** (the tie in Section 2.7): <https://github.com/jacksonjp0311-gif/interior-web-transformer>.
- Baseline: Cohen and Shalev, "Can we compress backpropagation into a model?", November 2026, <https://roicohen.org/blog/compress-backpropagation/>.
- MIT CSAIL weight-space programming: Takehi, Teoh, Zhang and Khattab, "Sparks of Weight-Space Programming", 2 November 2026, <https://rikiyat.github.io/blog/weight-space-programming/>.
- Colorado audit: Yang, Wang and Bai, "Steering Out of the Loop", arXiv:2611.38097.
- "Surgical concept grafting": **no source found** with confidence. Section 8.3 of the paper cites three verified adjacent grafting and transplant papers instead and says so.

## License

No license file has been added. Choosing a license is left to James Jackson. Until one is added, default copyright applies.
