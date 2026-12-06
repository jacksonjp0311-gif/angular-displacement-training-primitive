---
title: "Angular Displacement as a Training Primitive for Open-Weight Models"
subtitle: "Working draft v1 — hypothesis paper with pre-registered protocol and small-scale descriptive measurements"
author: "James Jackson (hypothesis and angular frame) · drafted with Weight Bot"
date: "2026-12-06"
bibliography: latex/refs.bib
link-citations: true
---

> **Status.** Recommend-only working draft. Nothing in this paper is promoted beyond the label it carries. No claim moves from Open to Observed or Exact without passing the HOLD gates in Section 11, and every promotion is a human decision. The only computed results are small descriptive measurements on GPT-2 small (Sections 4 and 7). They do **not** test the hypothesis.

## Label legend

Every claim carries one label.

- **[Exact]** A mathematical identity with its derivation given or cited, or a statement that a cited source says something. "Exact" about a source means *the source says so*. It does not mean we reproduced it.
- **[Observed]** A measured result. Ours are single-run, small-scale descriptive measurements on one 124M-parameter model and a 32-sentence probe set. Author-reported numbers from other work are also Observed: we did not reproduce them.
- **[Open]** A hypothesis, interpretation, estimate or plan. Open claims are not believed true yet.

## Abstract

We set out a falsifiable research program for a single idea, due to James Jackson: that the useful object in a transformer is the *angle*, not the value. Each layer turns the residual-stream vector. Training is the adjustment of those turns until the final bearing points at the next token. A weight update could then be composed as a sequence of rotation operators instead of a nudge in value space [Open]. The mathematical spine is standard [Exact]. Every weight matrix factors as $W = U\Sigma V^\top$, a rotation, a stretch and a rotation. The angular displacement of block $L$ is $\theta_L = \arccos\big(h_{in}\cdot h_{out}/(\lVert h_{in}\rVert\lVert h_{out}\rVert)\big)$. The research hypothesis is new and untested [Open]. It says that a meta-model trained on task-gradient pairs can write per-layer rotation operators, with no gradient descent at inference, and that these transfer to held-out task families and beat a matched value-space meta-model. Its strongest form says that rotation-space edits can *add* capability where norm-matched value edits only *release* capability the model already had. We state the reparameterization confound up front. Unrestricted rotation plus stretch reaches every matrix, so the claim can only concern restricted arms at matched budgets [Exact]. We give a pre-registered protocol, kill criteria and HOLD gates. To make the metric concrete, we report small measurements on GPT-2 small [Observed]. Excluding the first token, the mean per-block angle over blocks 1–10 ranges from 13.0° to 20.7°. Block 0 turns the vector by 80.0° and block 11 by 36.0°. The summed per-block angle averages 264.4° per token against a net first-to-last angle of 90.5°. A 60-step Adam fine-tune on a toy task produced weight deltas that are 0.9996 "rotation" by a first-order split. Random deltas of the same norm score the same: the median stretch fraction is 3.88e-04 against 3.75e-04 (Gaussian) and 3.79e-04 (spectrum-matched). On this toy, "updates are mostly rotation" carries no information. At matched Frobenius norm, an orthogonal (Cayley) edit to one MLP output matrix moved the next-token distribution 2.1× less (mean KL) than a Gaussian value edit at $\lVert\Delta W\rVert/\lVert W\rVert=0.2$. These numbers describe one small model. They are not evidence for the hypothesis.

## 1. Introduction

Fine-tuning edits values: $W \leftarrow W - \eta\nabla_W\mathcal{L}$. Recent work asks whether something other than an optimizer can write the edit. Takehi et al. had a frontier model read and hand-edit 0.016% of Qwen3.5-0.8B's weights and report MATH-500 rising from 7.9% to 48.1% [Exact: the post says so; Observed for the number] [@takehi2026sparks]. Cohen and Shalev trained a meta-model that reads a task description and writes a weight update with no gradient step at test time. They report gains on 59 of 75 benchmarks [Exact: the post says so; Observed for the numbers] [@cohenshalev2026]. Yang, Wang and Bai audited the Takehi edit. They found that turning thinking off alone recovers 93% of its MATH-500 gain. They also found that 97.7% of its correct answers on always-looping problems lie within the unedited model's decoding reach [Exact: the paper says so] [@yang2026steering]. That is *release*, not *addition*. Cohen and Shalev describe their own update the same way: it removes base-model tendencies such as positional or label bias. They state that a description cannot add knowledge [Exact: the post says so].

The WeightCrack line of work in this account hit the same wall [@weightcrack; @weightbridge]. Free-form weight patches went 0 for 20. The only passes were host-fitted repairs of faults that had been injected first, which is release again (Section 8.4) [Exact: repository files say so].

This paper asks whether changing the *coordinate system* of the edit changes that picture. The proposal is to stop writing value deltas and write *angles*: per-layer rotations of the space the residual vector moves through. Section 2 states the frame as James Jackson gave it. Section 3 gives the linear algebra. Section 4 defines the metric and measures it on a small model. Sections 5 and 6 state the hypothesis and the confound that could make it empty. Section 7 reports small descriptive computations. Sections 9 to 11 pre-register the experiment that could falsify it.

**Contributions.**

1. A precise statement of the angular frame, labelled claim by claim (Section 2).
2. Two operational metrics: per-block angular displacement and a per-layer principal-angle variant. A third measure, a first-order stretch/rotation split of any weight delta, comes with mandatory random and spectrum-matched nulls (Sections 3–4).
3. A pre-registered, falsifiable protocol. It includes restricted rotation, stretch, value and full arms at matched budgets, held-out task families and a Colorado-style beyond-reach control (Section 9). Kill criteria and HOLD gates are fixed in advance (Sections 10–11).
4. Reproducible small-scale measurements on GPT-2 small, with scripts, raw numbers and figures, labelled Observed and explicitly not evidence for the hypothesis (Sections 4 and 7).

## 2. The Angular Frame: Mathematical Spine

This section reproduces the frame James Jackson gave in the working session of 2026-12-06. It is not softened. Labels mark what is mathematics and what is hypothesis.

> "It's all about the angular relationship."
>
> "Not momentum — the weights are fixed. Each transformation is a rotation in a subspace. Stack enough and you get accumulated torque. The vector doesn't carry angular momentum, but the path it traces accumulates angular displacement."
>
> "From inside the vector's own frame, it doesn't move. The space rotates around it."
>
> — James Jackson, working session, 2026-12-06

**2.1 Weight matrix decomposition.** Via SVD, $W = U S V^\top$. The orthogonal factor $U$ is a pure rotation. It preserves vector length and changes only direction. The diagonal $S$ is pure stretch. Rotation must be separated from stretch before any edit analysis. [Exact: the SVD exists for every real matrix, and $\lVert Ux\rVert = \lVert x\rVert$ for orthogonal $U$ [@golub2013matrix].][^det] Note: "separate before any edit analysis" is the methodological rule this paper adopts. It is a choice, not a theorem.

**2.2 Angular displacement at layer $L$.**
$$\theta_L = \arccos\!\left(\frac{h_{in}\cdot h_{out}}{\lVert h_{in}\rVert\,\lVert h_{out}\rVert}\right),$$
the angle between the layer's input activation and its output activation. This is the primary metric. It is not magnitude change and not value delta: it is angle. [Exact: definition.] Per-block distributions on GPT-2 small are in Figure 1 [Observed].

**2.3 The residual stream as a running sum of angular displacements.** Each layer is a course correction. Training is gradient descent adjusting those angles until the final bearing points at the next token. [Exact: the residual stream is literally a sum of vector updates, $h_{L+1} = h_L + f_L(h_L)$.] [Exact: "running sum of angular displacements" is the path-length reading. The per-layer angles add up to the angular path length traced by the direction of $h$.][^tri] [Open: the training interpretation, that training is best understood as adjusting these angles.] On GPT-2 small, the summed per-block angle exceeds the net angle for every token measured. This is required by the triangle inequality, and Figure 2 shows it [Observed].

**2.4 Attention and feed-forward as angular operations.** Attention selects which directions to borrow from, that is, which neighbour vectors to rotate toward. The feed-forward is a fixed bend in a learned plane. Both are angular operations. [Open: interpretation. Both sublayers add a vector to the residual stream, and any added vector that is not parallel to $h$ changes its direction. Calling them "angular operations" is a choice of description that this paper tests, not a derived fact.] Sub-step angles for attention and MLP are shown in Figure 1 [Observed].

**2.5 Hypothesis.** Weight updates can be composed as sequences of rotation operators rather than value nudges. A meta-model trained on task-gradient pairs writes the rotation sequence from a task description, with no gradient descent at inference. [Open.] (Section 5 makes this testable.)

**2.6 Falsification control.** Any rotation-space edit must be shown to carve a bearing that the equivalent value-space edit cannot reach, via SVD-matched controls. Until that control passes, the frame is Open. [Exact: this is the rule; it is already in the Pallium pre-registration draft [@pallium].] (Sections 6 and 9.4 make it concrete.)

**2.7 Tie to the Interior Web Transformer.** James Jackson's statement: the IWT's divergence tracking between six boundary transformers and the sparse interior *is* angular divergence, the angle between what each face predicts and what the core holds. Pallium's rotation operators could measure and steer that divergence directly as a label-free training signal. [Open: the tie.] What the IWT repository actually says [Exact: repository at commit `3824772` [@iwt]]:

- The toy module docstring reads: "Six boundary transformers. A shared interior of sparse packet slots that is itself learned content. Writes are sparse (top-k attention); reads are full attention over packets. Packets persist across forward passes so the interior holds memory." (`interior_web.py`)
- The divergence quantity it logs is face-to-face, not face-to-core, and it is a Euclidean distance, not an angle. The code comment reads "simple divergence proxy: mean pairwise L2 between faces". It computes `torch.pdist` over the six faces' mean states (`train.py`). It is printed as a diagnostic and does not enter the loss.

So the repository describes the mechanism differently from the tie as stated. An angular version would replace pairwise L2 with pairwise angles, $\arccos\cos(\bar f_i,\bar f_j)$, and add a face-to-interior angle, for example between each face's mean state and its attention read-out of the packets. Neither is implemented. Whether such a signal can serve as a label-free training signal is Open.

[^det]: [Exact] Precision note: an orthogonal $U$ may have $\det U = -1$, a rotation composed with a reflection. A proper rotation ($\det = +1$) is obtained by flipping the sign of one column of $U$ and the matching column of $V$ (or the sign of the matching singular value), which leaves $USV^\top$ unchanged. On GPT-2 small, 7 of the 12 square attention output projections have an orthogonal polar factor $UV^\top$ with determinant $-1$ [Observed].

[^tri]: [Exact] Precision note: the per-layer angles sum to the angular path length traced by $h$ on the unit sphere. By the triangle inequality for the great-circle metric, this sum upper-bounds the net angle between the first and last states: $\angle(h_0,h_L) \le \sum_{l<L}\theta_l$.

## 3. Background: orthogonal decomposition of weight matrices

**SVD.** Any real $W\in\mathbb{R}^{m\times n}$ factors as $W = U\Sigma V^\top$, with $U, V$ orthogonal and $\Sigma$ diagonal and non-negative [Exact] [@golub2013matrix].

**Polar decomposition.** $W = QP$ with $Q = UV^\top$ orthogonal (for square $W$) or with orthonormal columns, and $P = V\Sigma V^\top$ symmetric positive semidefinite. $Q$ is the orthogonal matrix nearest to $W$ in Frobenius norm [Exact] [@higham1986polar]. $Q$ is the "rotation" and $P$ the "stretch" in the frame's language.

**How close a matrix is to a scaled rotation.** If all singular values are equal, $W = sQ$ and the map is a rotation followed by a uniform scale. We summarize this with $\rho_{iso} = \bar\sigma^{2}/\overline{\sigma^{2}} \in (0,1]$, which equals 1 iff all $\sigma_i$ are equal [Exact: Cauchy–Schwarz]. Pretrained GPT-2 matrices are measured in Figure 4 [Observed].

**First-order split of a weight delta.** For $W' = W + \Delta$, write $M = U^\top\Delta V$. With $dU = U\Omega_U$ and $dV = V\Omega_V$ ($\Omega$ skew-symmetric), differentiating $W = U\Sigma V^\top$ gives $M = \Omega_U\Sigma + d\Sigma - \Sigma\Omega_V$. The diagonal of $M$ is the first-order change in singular values, $d\sigma_i = u_i^\top\Delta v_i$ (stretch). The off-diagonal part is the first-order rotation of the singular vectors [Exact]. We define the **stretch fraction** $s(\Delta) = \lVert\mathrm{diag}(M)\rVert^2 / \lVert\Delta\rVert_F^2$ and the rotation fraction $1-s$, using $\lVert M\rVert_F = \lVert\Delta\rVert_F$ by orthogonal invariance [Exact].

**Why a null is mandatory.** For a delta with random orientation, the diagonal carries about $\min(m,n)/(mn) = 1/\max(m,n)$ of the energy [Exact in expectation for i.i.d. Gaussian $\Delta$]. "Real updates are mostly rotation" is therefore trivially true and says nothing. Every stretch fraction must be read against (n1) a Gaussian delta and (n2) a spectrum-matched delta of the same Frobenius norm. The spectrum-matched delta keeps the real delta's singular values and uses Haar-random singular vectors [Exact: protocol rule].

**Cayley rotations.** For skew-symmetric $A$, $R = (I-A)^{-1}(I+A)$ is orthogonal with $\det R = +1$. The map $W\mapsto WR$ preserves every singular value of $W$ [Exact] [@golub2013matrix]. This is how the rotation edits in Section 7.3 are built.

## 4. The angular displacement metric

**Definition (per block).** For a transformer block $L$ with residual input $h^{in}_L(x,t)$ and output $h^{out}_L(x,t)$ at token $t$ of input $x$:
$$\theta_L(x,t) = \arccos\frac{\langle h^{in}_L, h^{out}_L\rangle}{\lVert h^{in}_L\rVert\lVert h^{out}_L\rVert}.$$
Sub-step angles split the block at the residual point between attention and MLP: $\theta^{attn}_L = \angle(h^{in}_L, h^{mid}_L)$ and $\theta^{mlp}_L = \angle(h^{mid}_L, h^{out}_L)$ [Exact: definitions].

**Path length and net angle.** $\Theta(x,t) = \sum_L \theta_L(x,t)$ is the angular path length. The net angle is $\angle(h^{in}_0, h^{out}_{L_{max}})$, and $\text{net} \le \Theta$ (footnote 2) [Exact].

**Principal-angle variant (per layer, population level).** Stack the centred inputs and outputs of block $L$ over all probe tokens. Take the top-$k$ principal directions of each ($k=16$), orthonormal bases $Q_{in}, Q_{out}$. The principal angles are $\phi_i = \arccos\sigma_i(Q_{in}^\top Q_{out})$ [Exact: definition [@golub2013matrix]]. This asks whether the *subspace* the activations occupy turns, not just individual vectors. The comparison baseline is two random 16-dimensional subspaces of $\mathbb{R}^{768}$.

**What the metric ignores.** Pre-norm sublayers see $\mathrm{LN}(h)$, which is invariant to positive rescaling of $h$ [Exact for the normalization step]. Direction is therefore what the next sublayer reads. But the residual stream is an unnormalized sum. The norm of each write sets its share of the total, so a pure-angle description is incomplete by construction [Exact]. We report the norm ratio alongside $\theta_L$ for that reason (Figure 1, right).

### 4.1 Measurement on GPT-2 small [Observed]

**Setup.** GPT-2 small [@radford2019gpt2] (`openai-community/gpt2`, revision `607a30d`, 12 blocks, $d=768$), float32 on CPU, seed 0. The probe set is 32 fixed hand-written English sentences, 406 tokens total (`scripts/probes.py`). Activations are captured with forward hooks at each block's input, at the residual point before `ln_2`, and at the block output. All angles are computed in float64. Token position 0 is excluded from the summary statistics: it carries GPT-2's very large first-position norm. Statistics including it are in `data/angles_summary.json`.

![**Figure 1** [Observed]. Left: per-block distribution of $\theta_L$ over 374 token positions (32 probes, position 0 excluded), with mean attention and MLP sub-step angles. Right: mean norm ratio $\lVert h_{out}\rVert/\lVert h_{in}\rVert$. GPT-2 small, CPU, seed 0. Descriptive only.](../figures/fig1_angular_displacement_per_layer.png){#fig:theta width=100%}

Results [Observed; one model, 32 probes]:

- Block 0 turns the vector most: mean $\theta_0$ = 80.0°, with a norm ratio of 10.95. Blocks 1–9 are flat at a mean $\theta_L$ of 13.0°–15.3°. Block 10 has 20.7° and block 11 has 36.0°.
- In blocks 1–10 the MLP sub-step turns the vector more than the attention sub-step: 12.7° vs 7.4° (mean over blocks 1–10). In block 11 attention dominates: 31.7° vs 9.6°.
- The norm grows slowly through the stack, with a mean ratio of 1.02–1.80 per block for blocks 1–11. A block can change the angle a lot while barely changing the norm.

![**Figure 2** [Observed]. Per-token angular path length $\sum_L\theta_L$ against the net angle between block-0 input and block-11 output. Every point lies above the diagonal, as the triangle inequality requires (footnote 2). Mean path length is 264.4°, mean net angle 90.5°; 0 violations in 406 tokens.](../figures/fig2_path_length_vs_net_angle.png){#fig:path width=60%}

![**Figure 3** [Observed]. Mean and largest principal angle between the top-16 PCA subspaces of block inputs and block outputs. Dashed line: mean principal angle between two random 16-dimensional subspaces of $\mathbb{R}^{768}$ (82.9°). Descriptive only.](../figures/fig3_principal_angles.png){#fig:pa width=65%}

The token-level path is long relative to the net turn: 264.4° of summed per-block turning for 90.5° of net displacement. Most of the per-block turning does not accumulate into net bearing [Observed]. At the population level, the top-16 activation subspace changes much less than random: mean principal angle 16.7°–26.5° for blocks 1–11, against 82.9° for random subspaces. Block 0 is the exception at 74.2° [Observed]. Whether this "much turning, little net turning" pattern is what training adjusts (item 2.3) is Open.

## 5. Hypotheses

**H1 (primary, angular) [Open].** A meta-model receives a new task's gradient signal: one forward and backward pass of the frozen base on $k$ examples, with no optimizer step. It outputs per-layer rotation operators $Q_\ell$ (orthogonal, built as Cayley maps of low-rank skew generators) and applies $W'_\ell = Q_\ell W_\ell$ with no gradient descent on the base. The resulting updates (i) transfer to task *families* never seen in meta-training and (ii) beat a value-space meta-model matched on parameter count, data, input and update-norm budget.

**H0-1.** On held-out families, the rotation meta-model is no better than the matched value-space meta-model, or no better than a norm-matched random rotation, or no better than a one-step Riemannian (rotation) gradient step.

**H2 (carving bearings) [Open].** Value-space edits only nudge existing bearings, which is Colorado *release*. Rotation-space edits can carve new bearings, which is *addition*. Operationally: on tasks verified to lie beyond the base model's decoding reach, rotation-only (norm-preserving) updates produce beyond-reach correct answers that stretch-only and norm-matched value updates do not.

**H0-2.** Rotation-only edits fail the beyond-reach control in the same way value and stretch edits do. Or value and stretch edits also add beyond-reach answers, in which case the rotation/value split does not map onto release/addition.

**Recorded prior [Open, recorded so it cannot be quietly promoted later].** Plain $k$-step LoRA is a value-space edit and will probably learn synthetic rules beyond reach. If it does, H2 as literally stated is false for gradient-trained value edits. Only a weaker version can survive: "under a fixed norm budget, rotation-only adds more".

**"Without gradient descent" boundary [Exact: definition used throughout].** At test time the base model gets one backward pass to produce a gradient as meta-model input, but no optimizer step. Baselines B1 and B1R (Section 9.3) isolate what the meta-model adds over using that gradient directly.

## 6. The reparameterization confound

- [Exact] Every real matrix is $U\Sigma V^\top$. Any $W'$ is reachable from $W$ by changing $(U,\Sigma,V)$. Unrestricted "rotation + stretch" is a reparameterization of value space and cannot differ from it in what is *reachable*. It can differ only in inductive bias and learnability.
- [Exact] A left-orthogonal update $W' = QW$ (or right-orthogonal, $W' = WR$) preserves all singular values of $W$. The rotation-only set is a strict subset of value space: $\dim SO(d) = d(d-1)/2$ against $dm$ for a $d\times m$ matrix. Stretch-only ($W' = U\,\mathrm{diag}(\sigma')\,V^\top$) is also a strict subset.
- [Exact, consequence] H2 is testable only with **restricted** arms at **equal** norm and degree-of-freedom budgets. The full arm (rotation ∘ stretch) can never be used to support H2. H1 is a claim about learnability and transfer, not reachability.
- [Exact] Any matrix also splits as $W = QP$ (polar), so "the angular version" of an arbitrary value edit always exists. The question is only whether a model can *predict* the angular factor better, and whether restricting to it changes what is learned [Open].

## 7. Small-scale computations [Observed; not evidence for H1 or H2]

All numbers in this section come from `scripts/compute.py` on GPT-2 small (revision `607a30d`), CPU, seed 0. Raw outputs are in `data/`. These computations make the metrics concrete and exercise the nulls. They do not test the hypothesis: there is no meta-model, no held-out family and no beyond-reach control.

### 7.1 Pretrained matrices: rotation vs stretch

![**Figure 4** [Observed]. $\rho_{iso} = \bar\sigma^2/\overline{\sigma^2}$ for every block matrix of GPT-2 small (1 = scaled rotation). Dotted: the same statistic for a Gaussian matrix of the same shape.](../figures/fig4_weight_rotation_vs_stretch.png){#fig:iso width=75%}

Results [Observed]: $\rho_{iso}$ ranges over 0.33–0.86 across the 48 block matrices. Gaussian matrices of the same shapes give 0.72–0.94. 48 of 48 pretrained matrices are *less* isotropic than a Gaussian matrix of the same shape. None reaches the isotropy of a random Gaussian matrix of the same shape, let alone a scaled rotation ($\rho_{iso}=1$). The stretch factor $P$ is far from uniform. The attention output projections are the most anisotropic, with $\rho_{iso}$ = 0.33–0.68 against 0.72 for a Gaussian matrix of the same shape. An angle-only description of $W$ itself would discard real structure.

### 7.2 Real weight deltas vs random and spectrum-matched nulls

**Setup.** Toy task: 48 invented pairs, "The code word for X is" → " Y" (`scripts/probes.py`). We train all 48 block weight matrices for 60 full-batch steps with Adam (lr $10^{-4}$) and, separately, with SGD (lr $5\times10^{-2}$); embeddings, biases and norms are frozen and dropout is off. Adam: training loss 11.13 → 0.00017, training accuracy 0/48 → 48/48. SGD: loss 11.13 → 0.0013, accuracy 0/48 → 48/48. Accuracy is measured on the training pairs themselves. This is memorization and makes no held-out claim. For each matrix we compute $s(\Delta)$ and compare it with 5 draws each of n1 (Gaussian) and n2 (spectrum-matched) at the same $\lVert\Delta\rVert_F$.

![**Figure 5** [Observed]. First-order stretch fraction of real fine-tune deltas against the Gaussian and spectrum-matched nulls, per matrix (log scale). Left: Adam. Right: SGD.](../figures/fig5_delta_stretch_vs_rotation.png){#fig:delta width=100%}

Results [Observed; one toy task, one seed]:

- **Adam.** Median stretch fraction 3.88e-04, against Gaussian 3.75e-04 and spectrum-matched 3.79e-04. 19 of 48 matrices are above both nulls. Rotation fraction median 0.9996.
- **SGD.** Median stretch fraction 3.20e-04, against Gaussian 3.75e-04 and spectrum-matched 3.78e-04. 11 of 48 are above both nulls.
- The first-order $d\sigma_i$ agrees with the true singular-value change: median correlation 0.941 (Adam) and 0.926 (SGD).
- Top-16 left singular subspace, largest principal angle between $W$ and $W+\Delta$: Adam real 0.9° vs spectrum-matched 0.6°; SGD real 0.3° vs 0.2° (medians).

- The deltas are small: median $\lVert\Delta\rVert_F/\lVert W\rVert_F$ is 0.69% (Adam) and 0.28% (SGD).
- By matrix type, the median ratio of the real stretch fraction to the spectrum-matched null is `attn.c_attn` 0.99 / 0.64, `attn.c_proj` 1.00 / 0.91, `mlp.c_fc` 1.10 / 1.11, `mlp.c_proj` 0.76 / 0.66 (Adam / SGD; 1 = null level).

Reading [Observed, with an Open interpretation]: in absolute terms the real deltas are overwhelmingly "rotation". The rotation fraction is at least 0.998 for every matrix. The nulls score the same. At the median, the real stretch fraction sits at the null level for both optimizers. Matrix by matrix, the real value lands above both nulls for some matrices (Adam 19/48, SGD 11/48) and below both for others (Adam 24/48, SGD 37/48), with no consistent sign. The one hint of a pattern by matrix type is the MLP input projection `mlp.c_fc`, which sits slightly above the null, and the MLP output projection `mlp.c_proj`, which sits below it. We drew only 5 null samples per matrix and did not record their spread, so none of these per-matrix differences has a confidence interval. This is exactly the trap Section 3 warns about. On this toy, "fine-tune updates are mostly rotation" is true and uninformative, and we see no robust angular structure beyond the null. Applied to this toy, a KA1-style reading would not find angular structure. But this is a 48-pair memorization task on GPT-2 small, not E0. Whether structure appears in LoRA-scale FT$_k$ deltas on real task families of Qwen3.5-0.8B is what Experiment 0 (Section 9.1) measures, with bootstrap CIs. Kill criterion KA1 is keyed to it.

### 7.3 Value-space vs rotation-space edits at matched norm

**Setup.** Edit site: block 6 `mlp.c_proj` (Conv1D weight $3072\times768$, $y = xW + b$). Three arms at matched $\lVert\Delta W\rVert_F = r\lVert W\rVert_F$, $r\in\{0.01,0.02,0.05,0.1,0.2,0.4\}$, 5 seeds each:

- **value**: $W + cG$, with $G$ i.i.d. Gaussian;
- **rotation (Cayley, output side)**: $WR$, with $R = (I-A)^{-1}(I+A)$, $A$ a random skew matrix scaled by bisection to hit the norm. Singular values are preserved, measured relative change ≤ 1.3e-15;
- **stretch-only**: $U\,\mathrm{diag}(\sigma + \delta)\,V^\top$, with singular vectors fixed.

Metrics over the probe set (position 0 excluded, 374 positions): mean next-token KL(base‖edited), top-1 agreement with base and mean angle between base and edited final hidden states (after `ln_f`).

![**Figure 6** [Observed]. Norm-matched edits of block 6 `mlp.c_proj`: Gaussian value edit vs Cayley rotation vs stretch-only (mean ± sd over 5 seeds).](../figures/fig6_value_vs_rotation_edit.png){#fig:edit width=100%}

| $r$ | arm | mean KL (nats) | top-1 agreement | final-state angle (°) |
|---|---|---|---|---|
| 0.01 | value (Gaussian) | 9.59e-06 ± 6.3e-07 | 0.998 | 0.02 |
| 0.01 | rotation (Cayley) | 4.56e-06 ± 2.7e-07 | 0.998 | 0.01 |
| 0.01 | stretch-only | 4.48e-06 ± 2.1e-07 | 0.997 | 0.01 |
| 0.02 | value (Gaussian) | 3.84e-05 ± 2.5e-06 | 0.997 | 0.04 |
| 0.02 | rotation (Cayley) | 1.83e-05 ± 1.1e-06 | 0.997 | 0.03 |
| 0.02 | stretch-only | 1.79e-05 ± 8.4e-07 | 0.996 | 0.03 |
| 0.05 | value (Gaussian) | 0.00024 ± 1.6e-05 | 0.993 | 0.11 |
| 0.05 | rotation (Cayley) | 0.000114 ± 6.9e-06 | 0.991 | 0.07 |
| 0.05 | stretch-only | 0.000112 ± 5.2e-06 | 0.993 | 0.07 |
| 0.1 | value (Gaussian) | 0.000958 ± 6.2e-05 | 0.979 | 0.21 |
| 0.1 | rotation (Cayley) | 0.000457 ± 2.9e-05 | 0.984 | 0.15 |
| 0.1 | stretch-only | 0.000447 ± 2e-05 | 0.984 | 0.14 |
| 0.2 | value (Gaussian) | 0.00384 ± 0.00025 | 0.957 | 0.43 |
| 0.2 | rotation (Cayley) | 0.00184 ± 0.00012 | 0.970 | 0.29 |
| 0.2 | stretch-only | 0.00179 ± 7.6e-05 | 0.966 | 0.29 |
| 0.4 | value (Gaussian) | 0.0155 ± 0.00098 | 0.911 | 0.86 |
| 0.4 | rotation (Cayley) | 0.00369 ± 0.00026 | 0.962 | 0.41 |
| 0.4 | stretch-only | 0.00717 ± 0.00029 | 0.940 | 0.58 |

Reading [Observed]: at every matched norm, the rotation edit and the stretch-only edit perturb the output *less* than a Gaussian value edit. Up to $r = 0.2$, the rotation and stretch-only edits are about equal, both near half the value edit's KL. At $r = 0.2$, the mean KL is 0.00384 (value), 0.00184 (rotation) and 0.00179 (stretch). At $r = 0.4$, the rotation edit is the least disruptive: KL 0.00369 against 0.00717 (stretch) and 0.0155 (value). This is consistent with a simple account [Open]. The rotation spreads its norm over directions aligned with $W$'s large singular values, so it re-routes existing outputs rather than injecting new ones. A Gaussian edit puts energy into directions the layer never wrote. **This does not bear on H2.** These are random edits with no task. "Less disruptive per unit norm" is not "carves new bearings". H2 needs the task-directed, beyond-reach protocol in Section 9.4.

## 8. Related work

### 8.1 Weight-space programming (MIT CSAIL)

Takehi, Teoh, Zhang and Khattab (MIT CSAIL blog post, 2 November 2026) report that a frontier model can read raw network weights to infer behaviour and can write or edit weights without gradients. Their examples include editing 0.016% of Qwen3.5-0.8B's weights in two MLP output projections, raising MATH-500 from 7.9% to 48.1% under the same sampling settings [Exact: the post says so; Observed for the numbers] [@takehi2026sparks]. This is the "edit without an optimizer" existence claim this paper builds on.

### 8.2 Meta-model weight updates (Cohen and Shalev)

Cohen and Shalev train a meta-model, much smaller than a frontier model, that reads a task description or examples and writes a weight update for Qwen3.5-2B. It takes a few seconds on one small GPU, with no gradient step at test time. They report raising scores on 59 of 75 public benchmarks and lowering them on 8 [Exact: the post says so; Observed for the numbers] [@cohenshalev2026]. Training is described as regression to gradient-descent adapters, then a functional loss through the frozen base, then a reward signal. The order of benefit is empirical, not ablated [Exact: the post says so]. They describe the mechanism as removing base-model tendencies (positional and label bias, over-long responses) and state that a description does not add knowledge about the world [Exact: the post says so]. With reasoning on, MATH-500 falls from 22.8 to 10.5 [Exact: the post says so]. No code or weights had been released when we read it [Exact: as of 2026-12-06]. This is the **baseline to beat**. Pallium must beat it on *adding* capability on held-out families, not on bias removal.

### 8.3 Surgical concept grafting

We could not identify, with confidence, a specific published work titled or commonly known as "surgical concept grafting" [Exact: web searches on 2026-12-06 found no such source]. We do not attribute the phrase to anyone. Three adjacent, verified works graft or transplant weights between models:

- Lee et al. apply diffusion-map embedding to base and reasoning-trained models. They graft weights from a contiguous layer span into instruction-tuned hosts and report improved mathematical reasoning on average [Exact: abstract says so] [@lee2026brain].
- Nutter et al. graft belief changes learned on a pre-training checkpoint onto a post-trained model [Exact: abstract says so] [@nutter2026grafting].
- Zhao et al. transfer a minimal subset of neurons from a donor to a recipient model for function addition or deletion [Exact: abstract says so] [@zhao2026cnt].

If the user had a specific source in mind, it should replace this subsection before any promotion (HOLD gate G0).

### 8.4 Decoding-release audit (Colorado)

Yang, Wang and Bai (University of Colorado Anschutz / Johns Hopkins) separate *release*, solving more reliably what the model could already solve, from *addition*, solving problems beyond the model's empirical reach [Exact: the paper says so] [@yang2026steering]. Their beyond-reach test defines the unedited model's decoding reach under eight decoding-only fixes, with $k=32$ samples. It counts an edit's correct answers beyond that reach against decoding-only references matched on finished samples, with a distillation positive control. On the Takehi edit they report the following [Exact: the paper says so]:

- Thinking-off alone recovers 93% of the MATH-500 gain.
- 97.7% [96.3, 98.9] of the edit's correct answers on always-looping MATH-500 problems lie within decoding reach.
- The edit-minus-thinking-off beyond-reach count is −21 [−33, −9] on MATH-500.

This is the **failure mode to avoid**. Section 9.4 adopts their reading rule.

### 8.5 Prior art in this account: WeightCrack and WeightBridge

WeightCrack is a "surgical weight-editing research scaffold" with host-gated sparse patch proposals and receipt-based audit [Exact: repository description] [@weightcrack]. Its phases are marked "Done (NumPy proxy)", and the tensor-level safetensors write path is still pending. WeightCrack itself contains no real-model result [Exact: `docs/PLAN.md` and `README.md` at commit `2e4a0e7`]. The WeightBridge results it builds on [@weightbridge] report the following [Exact: repository files say so]:

- A frozen 20-task direct-proposal qualification failed with 0/20 repairs. Candidate minus matched random was −2.97 points, 95% CI [−8.52, +1.17].
- A constrained loop on real Qwen3.5-0.8B passed 1 of 3 injected-fault cases.
- An activation-guided search beat matched random 11/12 but passed per-case gates on only 5/12.

The wall in one line: free-form weight writing did not transfer. What worked was host-fitted repair of faults injected first, which is release [Observed: synthesis of the above]. This paper's hypothesis must break that wall on held-out task families to count.

### 8.6 Orthogonal and magnitude–direction fine-tuning

Rotation-parameterized updates are not new as *parameterizations*. Orthogonal Finetuning (OFT) multiplies pretrained weights by a learned orthogonal matrix [@qiu2023oft]. BOFT makes this parameter-efficient with butterfly factorization [@liu2023boft]. DoRA splits each weight into magnitude and direction and adapts the direction with LoRA [@liu2024dora]. LoRA itself is the standard low-rank value edit [@hu2021lora]. Task arithmetic adds and subtracts fine-tuning deltas [@ilharco2022task]. [Exact: these works exist and propose these methods.] The novelty claimed here is not the rotation parameterization. It is two things, both [Open]: (a) a *meta-model* that writes rotations from a gradient signal without an optimizer, and (b) the H2 claim that the rotation restriction maps onto addition rather than release. OFT, BOFT and DoRA are gradient-trained and serve as reference points, not competitors, for H1.

## 9. Proposed experiments (pre-registered protocol)

This adapts the Pallium pre-registration draft v0.2 [@pallium]. It is frozen for v1 of this paper. Changes after the held-out families are opened are disallowed. Changes before that are logged with a reason.

**Base and edit site [Exact: choice].** Qwen3.5-0.8B at a pinned revision, chosen for continuity with Takehi, Colorado and WeightBridge, with thinking off for synthetic tasks. Edits go to MLP down/output projections in a pre-registered set of upper-half layers. A debug tier on a ~135M model never produces reported evidence.

**Task suite [Exact: design].** Each instance is (family, seed) → description, $k=16$ training examples and 200 test queries.

- A-families, addition candidates that are novel by construction:
  - A1: modular operator $x\circ y = (ax+by+c) \bmod p$.
  - A2: letter substitution cipher.
  - A3: fixed list permutation.
  - A4: random 12-symbol lookup.
  - A5: fictional entities.
  - A6: base-$b$ numerals with random glyphs.
  - A7: reverse-then-Caesar.
- R-families, release candidates:
  - R1: MCQ position debias.
  - R2: output format.
  - R3: label renaming.

An A-instance is admitted only if the base model's decoding reach is at chance. Decoding reach is pass@32 over 8 decoding-only probes, and admission requires it to be ≤ chance + 2 points.

**Splits.**

- Meta-train families: A1, A2, A4, A5, R1, R2 (400 instances each).
- Validation: A7.
- **Held out, opened once:** A3, A6, R3 (60 instances each).
- Seed ranges are partitioned, and generator code is hashed before meta-training.

### 9.1 Experiment 0 — angular measurement vs a spectrum-matched null (before any meta-model)

For each meta-train instance we train the reference update FT$_k$: LoRA rank 8 on the edit sites, plus a full-matrix fine-tune of those sites. We then measure:

- **M0.1, representation angles.** Per-block $\theta_L$ (Section 4) for base vs FT$_k$. Also per-token bearing change $\angle(h^{base}_\ell, h^{ft}_\ell)$, principal angles between top-16 subspaces, the final-bearing margin against the unembedding and the sublayer norm share.
- **M0.2, weight-delta decomposition.** Stretch fraction $s$ (full and top-$r$) and finite subspace angles. Also the polar factors of the transfer operator $T = W'W^{+}$, reported as $\lVert\log Q\rVert_F$ and $\lVert\log P\rVert_F$.
- Every M0.2 statistic is reported against n1 (Gaussian) and n2 (spectrum-matched), with bootstrap CIs. Only values above both nulls (structured stretch) or below both (structured rotation) count.
- **M0.3, do angular deltas carry task structure?** Nearest-family retrieval and silhouette of angular signatures, compared with value signatures and with norm-matched random-rotation signatures.

Section 7 is a toy dry run of M0.1 and M0.2 on GPT-2 small [Observed]. It is not E0.

### 9.2 Experiment 1 — restricted arms at matched budgets

All arms share the same input: per-layer top-8 SVD factors of the gradient $G = \partial\mathcal{L}/\partial W$ and a rank-8 sketch of the Riemannian rotation gradient $\mathrm{skew}(GW^\top)$. All arms share the same backbone (about 20–40M parameters, fixed in config before training), data, steps and per-layer norm cap $\tau_\ell$. The cap is the median $\lVert\Delta W\rVert_F$ of FT$_k$ at that layer. Degrees of freedom are matched within 5%.

- **MR (rotation, H1):** low-rank skew generator → Cayley $Q_\ell$, with $W' = Q_\ell W$.
- **MS (stretch-only):** $W' = U\,\mathrm{diag}(\sigma\odot e^{s})\,V^\top$.
- **MV (value, H1-V; Cohen and Shalev-style output):** low-rank $\Delta W$.
- **MF (full):** rotation ∘ stretch. Expected to be a reparameterization [Exact], so it is used only to measure the inductive-bias effect.

Training signal: a functional loss through the frozen base on the instance's examples plus a disjoint meta-loss split, with auxiliary regression to FT$_k$ (weight 0.1). Three meta-training seeds.

### 9.3 Baselines (same norm cap unless stated)

- B0 base, B0d base + description, B0i in-context learning.
- B1 one-step SGD on the same gradient.
- B1R one-step Riemannian rotation, Cayley$(-\eta\,\mathrm{skew}(GW^\top))$.
- B2 FT$_k$, the gradient-descent positive control.
- B3 mean update (value and rotation versions).
- B4 norm-matched random value and random rotation.
- B5 Cohen and Shalev re-implementation. Their code is unreleased, so the re-implementation gets the same backbone, data and tuning budget.
- B6 task arithmetic: retrieve the top-3 meta-train task vectors by gradient similarity.
- Colorado-style references: base resampled, ICL, and fine-tuning on the base model's own correct answers.

### 9.4 Experiment 2 — beyond-reach control (H2; the SVD-matched falsification control of item 2.6)

On admitted held-out A-instances, compare **rotation-only** (MR, B1R), **stretch-only** (MS), **value** (MV, B1) and **full** (MF) at identical $\lVert\Delta W\rVert_F$ cap and matched DoF. Separately, run the **oracle-restricted** version with no meta-model: gradient descent *within* each restricted family (rotation-only FT, stretch-only FT, value FT at the same cap). This asks whether rotation-only can reach addition at all, separately from whether a meta-model can write it.

The readout is the beyond-reach count. It counts correct test answers outside the base model's decoding reach (32 samples × 8 probes), with the arm sampled 32 times and matched on finished samples. It is chance-corrected as $(c-g)/(1-g)$ and read against the base-resampled, ICL, own-answer-FT and B2 references. If B2 does not exceed the references on a family, that family only *bounds* additions, and H2 cannot be confirmed there [Exact: Colorado reading rule [@yang2026steering]].

### 9.5 Metrics and statistics

- **Primary for H1:** gain-recovery $\rho = (\mathrm{acc}(arm) - \mathrm{acc}(B0d)) / (\mathrm{acc}(B2) - \mathrm{acc}(B0d))$ on held-out families. It is computed where B2's gain is at least 10 points.
- **Primary for H2:** the beyond-reach count.
- **Drift:** KL on 2,000 held-out general-text tokens, plus paired flips on 300 sentinel items.
- **Statistics:** paired bootstrap over instances stratified by family (10,000 resamples, seed 918273) with 95% CIs. Holm–Bonferroni correction over the primary contrasts. A claim needs the seed-mean CI to clear the threshold *and* at least 2 of 3 seeds individually.

**Compute [Open estimate].** About 90–130 GPU-hours on one 24 GB GPU. Running MR vs MV first roughly halves this, and any cut is logged before the held-out families are opened.

## 10. Kill criteria (frozen)

Outcomes are reported whichever way they fall. A KILL is a result.

- **KA1 (E0).** The stretch fraction and principal-angle statistics of real FT$_k$ deltas are indistinguishable from the spectrum-matched null at every edit layer. Then there is no special angular structure to learn, and H1 is downgraded to "parameterization only" before any meta-model claim.
- **KA2 (E0).** Angular signatures do not retrieve held-out instances by family above random-rotation signatures, and not above value signatures. Then angular deltas carry no transferable task structure.
- **KA3.** MR ≤ B4-rot or MR ≤ B1R on held-out families (CI includes 0 or is negative). The learned rotation writer adds nothing.
- **KA4.** The CI for MR − MV includes 0 or is negative on held-out families. H1 (rotation beats value) is not supported.
- **K2a.** Rotation-only arms' beyond-reach counts are not above the references. Rotation fails the new-capability control just as value edits do.
- **K2b.** Stretch-only or norm-matched value arms give beyond-reach counts ≥ rotation-only. The release/addition split does not map onto value/rotation.
- **K2c.** B2 fails to exceed the references on a family. That family is marked uninformative, which is not a kill.
- **K1.** The best meta-model is ≤ B1 one-step SGD. It is at most a preconditioner.
- **K3.** Held-out-family $\rho < 0.2$ for every meta-model while IID $\rho \ge 0.5$. There is no cross-family transfer.
- **K4.** B3 or B6 comes within 2 points of the best meta-model. The meta-model is retrieving a prior, not writing.
- **K5.** All A-task gains are within decoding or ICL reach. That is release only, so the addition claim is killed.
- **K6.** Sentinel drop > 5 points, or KL > 2× B2's. The gains are bought with damage.

**H1 PASS** requires all of the following:

- MR mean $\rho \ge 0.3$ on held-out A-families, with CI lower bound > 0.
- MR − MV > 0 (Holm CI > 0), pooled and not negative on any single family.
- MR beats B1R and B4-rot by ≥ 5 points.
- Drift no worse than B2.

**H2 SUPPORTED** only if all of the following hold on at least one held-out A-family where B2 detects:

- Rotation-only beyond-reach count > all references (CI > 0, Holm).
- Rotation-only beyond-reach count > the matched stretch-only and value arms.

## 11. HOLD gates

A HOLD gate is a checkpoint that must pass before any claim is promoted. Promotion means changing a label from Open to Observed or Exact, or stating a result outside this repository. **There is no auto-promotion.** An agent may run experiments and record results. Only the named human owner can promote. Each gate lists its owner and the evidence required.

| Gate | What it unlocks | Owner | Evidence required |
|---|---|---|---|
| G0 Sources | Citing related work as final | James Jackson | Baseline reference confirmed by James; "surgical concept grafting" source supplied or the subsection kept as "not found"; every citation opened and checked |
| G1 Pre-registration lock | Running E0 on Qwen | James Jackson | This protocol, configs, task generators and analysis code committed and SHA-256 hashed; tag `prereg-v1` pushed by James |
| G2 Instrument validity | Reading any angular statistic as evidence | Weight Bot runs; James Jackson approves | Unit tests: Cayley orthogonality < 1e-10, first-order $d\sigma$ vs true SVD correlation > 0.95 on small deltas, nulls reproduce the analytic $1/\max(m,n)$ expectation within 10% |
| G3 E0 verdict | Training any meta-model as an H1 test | James Jackson | KA1 and KA2 evaluated on FT$_k$ deltas with bootstrap CIs against n1 and n2; written verdict in CLAIMS.md |
| G4 Admission | Calling any A-task "beyond reach" | Weight Bot runs; independent recount | Admission test logs (pass@32 × 8 probes per instance), with chance-level verification recounted by a second agent or person from raw samples |
| G5 Held-out opening | Evaluating on A3, A6, R3 | James Jackson | All checkpoints, configs and the analysis script hashed; a single run; no re-runs except for a logged infrastructure failure |
| G6 H1 promotion | Changing H1 from Open | James Jackson | H1 PASS criteria met on the seed mean and ≥ 2/3 seeds; KA3, KA4, K1, K3, K4 not triggered; independent recount of the primary table |
| G7 H2 promotion | Changing H2 from Open | James Jackson | H2 SUPPORTED criteria met with B2 detecting on the same family; K2a, K2b, K5, K6 not triggered; the oracle-restricted result reported alongside |
| G8 Replication | Any claim beyond Qwen3.5-0.8B | James Jackson | The same protocol re-run on a second open-weight model family |
| G9 IWT tie | Using angular divergence as an IWT training signal | James Jackson | Angular face-to-face and face-to-interior divergence implemented in the IWT codebase; label-free signal shown to beat the existing L2 proxy under an IWT pre-registration |

## 12. Limitations

1. **The computed results are small and descriptive.** They come from one 124M model, 32 sentences, one seed for the fine-tunes and random edits with no task. They illustrate the metrics. They are not evidence for H1 or H2 [Exact: by design].
2. **The angular metric is incomplete.** The residual stream is an unnormalized sum, so norms matter [Exact]. $\theta_L$ ignores how much each block writes. We report norm ratios, but the frame has no account of magnitude [Open].
3. **Reparameterization.** Unrestricted rotation plus stretch is value space [Exact]. Any H2 result rests on the restricted arms and the choice of norm cap [Open: sensitivity at $0.5\tau$ and $2\tau$ is pre-registered as secondary].
4. **Synthetic tasks are not capability.** "Addition" means beyond the base model's decoding reach on narrow synthetic families [Open].
5. **The gradient carries the examples.** A meta-model fed $\partial\mathcal{L}/\partial W$ on $k$ examples could memorize them. Test queries are disjoint and require the rule to generalize [Open: mitigation, not proof].
6. **Baseline B5 is a re-implementation** of an unreleased, under-specified method. A weak re-implementation would flatter the hypothesis [Exact: risk]. Cohen and Shalev's own numbers are reported alongside, without any claim of equivalence.
7. **Single base model** until G8 [Exact: scope].
8. **Source gaps.** The "surgical concept grafting" source was not found (Section 8.3). The baseline is cited as Cohen and Shalev at the URL given [Exact: as instructed by James Jackson].
9. **Toy fine-tune.** Section 7.2 memorizes 48 invented pairs, with full-matrix updates of about 0.3–0.9% relative norm. The null comparison uses 5 draws without CIs. Its stretch fractions need not transfer to LoRA-scale FT$_k$ deltas on real families [Open].

## 13. Claims table

| # | Claim | Label | Where | Evidence or source |
|---|---|---|---|---|
| C1 | Every real matrix factors as $U\Sigma V^\top$; orthogonal factors preserve length | Exact | §2.1, §3 | Linear algebra [@golub2013matrix] |
| C2 | An orthogonal factor may have det −1; a sign flip makes it proper without changing $W$ | Exact | fn. 1 | Linear algebra |
| C3 | $\theta_L$ definition | Exact | §2.2, §4 | Definition |
| C4 | The residual stream is a sum of vector updates; $\sum\theta_L$ is the angular path length and bounds the net angle | Exact | §2.3, fn. 2 | Triangle inequality on the sphere |
| C5 | Training is best read as adjusting angles toward the next-token bearing | Open | §2.3 | — |
| C6 | Attention and FFN are "angular operations" (borrowed directions; fixed bend) | Open | §2.4 | — |
| C7 | Rotation-operator updates written by a meta-model transfer and beat value updates (H1) | Open | §2.5, §5 | Untested |
| C8 | Rotation edits carve bearings value edits cannot reach (H2) | Open | §2.6, §5 | Untested |
| C9 | IWT face–core divergence is angular divergence and can be a label-free signal | Open | §2.7 | IWT code logs pairwise L2 between faces (Exact) |
| C10 | Unrestricted rotation + stretch = value space; the H2 test needs restricted arms | Exact | §6 | Linear algebra |
| C11 | First-order stretch fraction $s = \lVert\mathrm{diag}(U^\top\Delta V)\rVert^2/\lVert\Delta\rVert^2$; random deltas give $\approx 1/\max(m,n)$ | Exact | §3 | Perturbation of the SVD |
| C12 | GPT-2 small: mean $\theta_L$ 13.0–15.3° in blocks 1–9; 80.0° (block 0), 36.0° (block 11) | Observed | §4.1, Fig. 1 | `data/angles_summary.json` |
| C13 | GPT-2 small: path length 264.4° vs net 90.5° per token; 0 bound violations | Observed | §4.1, Fig. 2 | `data/path_vs_net.csv` |
| C14 | GPT-2 small: top-16 activation subspaces turn 16.7–26.5° per block (1–11) vs 82.9° random | Observed | §4.1, Fig. 3 | `data/angles_summary.json` |
| C15 | GPT-2 small: all 48 block matrices are less isotropic than a same-shape Gaussian ($\rho_{iso}$ 0.33–0.86 vs 0.72–0.94) | Observed | §7.1, Fig. 4 | `data/weight_spectra.json` |
| C16 | Toy fine-tune deltas: stretch fraction at null level (median 3.88e-04 vs spectrum-matched 3.79e-04, Adam); per-matrix sign inconsistent | Observed | §7.2, Fig. 5 | `data/delta_breakdown.json` |
| C17 | At matched norm, random Cayley rotation and stretch-only edits perturb outputs less than a Gaussian value edit (KL 0.00184 / 0.00179 vs 0.00384 at $r=0.2$) | Observed | §7.3, Fig. 6 | `data/edit_comparison.csv` |
| C18 | Cohen and Shalev: 59/75 benchmarks up; the update removes biases and cannot add knowledge | Exact (post says) / Observed (numbers) | §8.2 | [@cohenshalev2026] |
| C19 | Colorado: 93% of the Takehi MATH gain recovered by thinking-off; 97.7% within decoding reach | Exact (paper says) / Observed (numbers) | §8.4 | [@yang2026steering] |
| C20 | WeightCrack: NumPy proxy only; WeightBridge direct proposals 0/20 | Exact (repo files) | §8.5 | [@weightcrack; @weightbridge] |
| C21 | Compute ≈ 90–130 GPU-h | Open | §9.5 | Estimate |

## Appendix A. Reproducibility

- **Model:** `openai-community/gpt2`, revision `607a30d783dfa663caf39e06633721c8d4cfcd7e`, float32; analysis in float64.
- **Seed:** 0, for torch and numpy. Null and edit draws use fixed `numpy.random.default_rng` seeds listed in `scripts/compute.py`.
- **Hardware:** Linux-6.12.113+-x86_64-with-glibc2.41, Intel Xeon (virtualized, 8 vCPU, 16 GB RAM), shared box. CPU only, no GPU. `OPENBLAS_NUM_THREADS=1` and 4 torch threads.
- **Software:** Python 3.13.5, torch 2.5.1+cpu, transformers 4.46.3, numpy 2.1.3. Pinned in `requirements.txt`.
- **Commands:** `bash scripts/run_all.sh` regenerates `data/`, `figures/`, the PDF and the docx.

## References

::: {#refs}
:::
