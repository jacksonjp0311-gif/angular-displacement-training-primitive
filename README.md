# Angular Displacement as a Training Primitive for Open-Weight Models

**Status: DRAFT — HOLD**  
**Evidence label: Open (hypothesis). No experiment has been run.**

Whitepaper proposing that transformer layer transformations can be treated as rotations in activation space, that progress can be measured as angular displacement of the residual stream, and that a meta-model may compute pure rotation sequences that move the final bearing without gradient descent on the target model.

## Reading order

1. [PAPER.md](PAPER.md) — the hypothesis, definitions, control, and HOLD gate.
2. This README.

## Core claim (Open)

A sequence of pure rotation operators, computed by a meta-model from a task description, can move the residual-stream bearing of a frozen open-weight model onto a correct next-token direction that an equal-budget value-space edit cannot reach.

The claim is falsified if every successful angular sequence can be matched by a value-space edit of equal parameter and forward-pass cost, or if the angular method fails the control in Section 4 of the paper.

## What is not claimed

- No demonstration exists.
- No replacement of gradient descent is asserted.
- No consciousness or non-computational mechanism is involved.

## Lineage

Additive descendant of prior weight-audit work (WeightCrack) and residual-stream geometry measurements (Interior Web Transformer). The Colorado beyond-reach audit of weight-space programming supplies the failure mode the control is designed to detect.

## HOLD Gate

> Hypothesis only. Control not yet run. All quantitative statements are Open.

---

*Initialized 2026-12-06.*
