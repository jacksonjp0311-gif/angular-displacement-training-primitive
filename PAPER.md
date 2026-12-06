# Angular Displacement as a Training Primitive for Open-Weight Models

**Status: DRAFT**  
**Evidence label: Open (hypothesis). Not a demonstrated method.**

---

## Abstract

Current weight editing and fine-tuning methods operate in value space: they adjust the numerical entries of weight matrices and measure success by change in loss or downstream scores. Empirical audits show that many such edits primarily release latent capability already present in the base model rather than adding new capability. This paper proposes an alternative primitive: treating layer transformations as rotations in activation space and measuring progress as angular displacement of the residual stream. We define a per-layer angular displacement via the arccosine of the normalized dot product between pre- and post-layer activations, accumulate these angles into a bearing trajectory, and hypothesize that a meta-model can compute sequences of pure rotations that move the final bearing toward a target next-token direction without gradient descent on the target model. The hypothesis is falsifiable by a control that forces the angular method to produce a bearing unreachable by an equal-budget value-space edit. No experiment has been run. The claim is held at Open.

---

## 1. Motivation

Weight-space interventions (LoRA, rank-1 edits, weight-space programming, surgical grafting) have produced large score gains on narrow tasks. Independent audits, including the Colorado “beyond-reach” evaluation of a widely cited weight-space programming result, show that a large fraction of the apparent gain can be recovered by simply disabling thinking modes or applying other decoding changes. The edit unlocked an existing capability rather than installing a new one.

If the dominant effect of value-space edits is release of latent geometry, then a primitive that directly manipulates geometry may be more efficient. The geometry of a transformer residual stream is already rotational: each layer applies an approximately orthogonal transformation (attention) followed by a stretch (feed-forward). Measuring and steering the angular component of that transformation is a natural alternative to measuring and steering the value component.

## 2. Definitions

Let \( h^{(l)} \in \mathbb{R}^d \) be the residual-stream activation entering layer \( l \), and let \( h^{(l+1)} \) be the activation leaving the layer.

**Angular displacement at layer \( l \)** is

\[
\theta_l = \arccos\left( \frac{\langle h^{(l)}, h^{(l+1)} \rangle}{\|h^{(l)}\| \, \|h^{(l+1)}\|} \right).
\]

**Bearing trajectory** is the sequence \( (\theta_1, \theta_2, \dots, \theta_L) \).

**Final bearing** is the direction of the residual stream after the last layer, projected against the vocabulary embedding matrix to produce next-token logits.

**Rotation operator** is the orthogonal factor obtained from the singular-value decomposition of a weight matrix \( W = U \Sigma V^\top \). The pure rotation is the orthogonal part; the stretch is the singular-value diagonal.

## 3. Hypothesis

A meta-model that receives a task description (or a small set of verified examples) can emit a sequence of pure rotation operators. Applying those operators to selected layers of a frozen open-weight model changes the bearing trajectory so that the final bearing points more strongly at the correct next token than an equal-compute value-space edit applied to the same layers.

The meta-model does not run backpropagation on the target model. The target model is used only for forward passes that measure the resulting angular displacement and next-token accuracy.

## 4. Control that must be passed before the hypothesis is considered Observed

Any matrix admits an SVD decomposition into orthogonal and stretch factors. Therefore an angular edit can be algebraically rewritten as a value-space edit. The hypothesis is interesting only if there exist task instances for which:

1. A pure-rotation sequence moves the final bearing onto the correct token, and
2. No equal-budget value-space edit (same number of modified parameters, same forward-pass budget) achieves the same bearing change.

Until that control is demonstrated on a held-out set, the method remains Open. A method that merely re-expresses value-space edits in angular coordinates is not a new primitive.

## 5. Relation to prior work

- WeightCrack (prior audit) documented that value-space edits predominantly unlock latent ability.
- Interior Web Transformer measured divergence between boundary and interior streams; that divergence is an angular quantity and can serve as a label-free training signal.
- Cohen & Shapira (2026) and related weight-space programming results are the empirical baseline that must be beaten under the control above.
- The Colorado audit supplies the failure mode (release versus addition) that the control is designed to detect.

## 6. What this paper is not

- It is not a claim that angular displacement training has been demonstrated.
- It is not a claim that consciousness, mind geometry, or non-computational effects are involved.
- It is not a replacement for gradient descent on tasks that already have abundant verified data.
- It is not a recommendation to replace existing fine-tuning pipelines until the control in Section 4 is passed.

## 7. Next steps

1. Implement the angular-displacement measurement on a small open-weight model (e.g., Qwen2.5-0.5B or 1.5B) and verify that the measured \( \theta_l \) are stable across seeds and prompts.
2. Construct the control: for a fixed task and fixed parameter budget, compare pure-rotation sequences against value-space edits of equal cost.
3. Pre-register the task set, the budget, the success criterion, and the second coder before any results are collected.
4. Hold all claims at Open until the control is passed on held-out data.

## 8. HOLD Gate

> This document states a hypothesis. No experiment has been run. Every quantitative claim is Open. The control in Section 4 is the minimum bar for promotion from Open to Observed.

---

*Drafted 2026-12-06. Additive descendant of prior weight-audit and coherence work.*
