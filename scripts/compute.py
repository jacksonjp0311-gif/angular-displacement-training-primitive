"""Compute every number behind the figures. CPU only, deterministic seed.

Run:  python scripts/compute.py   (writes data/*.csv, data/*.json)

Parts
  A  angular displacement theta_L between each GPT-2 block's residual input and
     output on the fixed probe set (scripts/probes.py), plus attention / MLP
     sub-steps, path length vs net angle, and a per-layer principal-angle variant.
  B  rotation-vs-stretch breakdown of the pretrained weight matrices and of real
     weight deltas from a short fine-tune on a toy task (Adam and SGD), against
     Gaussian and spectrum-matched random deltas of equal Frobenius norm.
  C  value-space vs rotation-space (Cayley) vs stretch-only edits of one matrix
     at matched Frobenius norm; effect on next-token KL, top-1 agreement and
     final-state angle over the probe set.

Everything here is small-scale and descriptive (label: Observed). Nothing here
tests the paper's hypothesis H1/H2.
"""
import json, math, os, platform, sys, time
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # BLAS thread contention made SVD ~40x slower on the shared box
import numpy as np
import torch
import torch.nn.functional as F
from transformers import GPT2LMHeadModel, GPT2TokenizerFast
import transformers

sys.path.insert(0, os.path.dirname(__file__))
from probes import PROBES, TOY_PAIRS

MODEL = "openai-community/gpt2"
REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
SEED = 0
OUT = os.path.join(os.path.dirname(__file__), "..", "data")
os.makedirs(OUT, exist_ok=True)
torch.manual_seed(SEED); np.random.seed(SEED)
torch.set_num_threads(4)
torch.use_deterministic_algorithms(True)

def deg(x):
    return float(np.degrees(x))

def angle(a, b):
    """theta = arccos(a.b / (|a||b|)), row-wise, radians (float64)."""
    a = a.double(); b = b.double()
    c = (a * b).sum(-1) / (a.norm(dim=-1) * b.norm(dim=-1))
    return torch.arccos(c.clamp(-1, 1))

def load():
    tok = GPT2TokenizerFast.from_pretrained(MODEL, revision=REVISION)
    model = GPT2LMHeadModel.from_pretrained(MODEL, revision=REVISION, torch_dtype=torch.float32)
    model.eval()
    return tok, model

tok, model = load()
blocks = model.transformer.h
L = len(blocks)
enc = [tok(p, return_tensors="pt").input_ids for p in PROBES]

# ---------------------------------------------------------------- Part A
cap = {}
def pre_block(i):
    def f(mod, args, kwargs=None):
        cap[("in", i)] = args[0].detach()
    return f
def post_block(i):
    def f(mod, args, out):
        cap[("out", i)] = (out[0] if isinstance(out, tuple) else out).detach()
    return f
def pre_ln2(i):
    def f(mod, args):
        cap[("mid", i)] = args[0].detach()
    return f

hooks = []
for i, b in enumerate(blocks):
    hooks.append(b.register_forward_pre_hook(pre_block(i)))
    hooks.append(b.register_forward_hook(post_block(i)))
    hooks.append(b.ln_2.register_forward_pre_hook(pre_ln2(i)))

rows = []
X_in = {i: [] for i in range(L)}; X_out = {i: [] for i in range(L)}
path_rows = []
with torch.no_grad():
    for pi, ids in enumerate(enc):
        cap.clear(); model(ids)
        T = ids.shape[1]
        for i in range(L):
            hin, hmid, hout = cap[("in", i)][0], cap[("mid", i)][0], cap[("out", i)][0]
            tb, ta, tm = angle(hin, hout), angle(hin, hmid), angle(hmid, hout)
            for t in range(T):
                rows.append((i, pi, t, deg(tb[t]), deg(ta[t]), deg(tm[t]),
                             float(hin[t].norm()), float(hout[t].norm())))
            X_in[i].append(hin[1:]); X_out[i].append(hout[1:])
        h0 = cap[("in", 0)][0]; hL = cap[("out", L - 1)][0]
        net = angle(h0, hL)
        plen = sum(angle(cap[("in", i)][0], cap[("out", i)][0]) for i in range(L))
        plen_sub = sum(angle(cap[("in", i)][0], cap[("mid", i)][0]) + angle(cap[("mid", i)][0], cap[("out", i)][0]) for i in range(L))
        for t in range(T):
            path_rows.append((pi, t, deg(net[t]), deg(plen[t]), deg(plen_sub[t])))
for h in hooks: h.remove()

import csv
with open(f"{OUT}/angles_per_token.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["layer", "probe", "pos", "theta_block_deg", "theta_attn_deg", "theta_mlp_deg", "norm_in", "norm_out"]); w.writerows(rows)
with open(f"{OUT}/path_vs_net.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["probe", "pos", "net_angle_deg", "path_len_blocks_deg", "path_len_substeps_deg"]); w.writerows(path_rows)

R = np.array([r[:6] + r[6:] for r in rows], dtype=float)
summary = {"n_probes": len(PROBES), "n_tokens_total": int(sum(e.shape[1] for e in enc)), "layers": []}
for i in range(L):
    for excl in (False, True):
        m = (R[:, 0] == i) & ((R[:, 2] > 0) if excl else True)
        th = R[m, 3]
        summary["layers"].append({
            "layer": i, "exclude_pos0": excl, "n": int(m.sum()),
            "theta_block_mean": float(th.mean()), "theta_block_median": float(np.median(th)),
            "theta_block_p10": float(np.percentile(th, 10)), "theta_block_p90": float(np.percentile(th, 90)),
            "theta_attn_mean": float(R[m, 4].mean()), "theta_mlp_mean": float(R[m, 5].mean()),
            "norm_ratio_mean": float((R[m, 7] / R[m, 6]).mean())})
P = np.array(path_rows, dtype=float)
pm = P[:, 1] > 0
summary["path_vs_net_excl_pos0"] = {
    "net_angle_mean": float(P[pm, 2].mean()), "path_len_blocks_mean": float(P[pm, 3].mean()),
    "path_len_substeps_mean": float(P[pm, 4].mean()),
    "violations_net_gt_path": int((P[:, 2] > P[:, 3] + 1e-6).sum()), "n": int(len(P))}

# principal-angle variant: top-k PCA subspaces of centred inputs vs outputs per layer
K = 16
pa_rows = []
rng = np.random.default_rng(SEED)
def pa(A, B):
    qa, _ = np.linalg.qr(A); qb, _ = np.linalg.qr(B)
    s = np.linalg.svd(qa.T @ qb, compute_uv=False).clip(-1, 1)
    return np.degrees(np.arccos(s))
null = [pa(rng.standard_normal((768, K)), rng.standard_normal((768, K))).mean() for _ in range(50)]
for i in range(L):
    A = torch.cat(X_in[i]).double().numpy(); B = torch.cat(X_out[i]).double().numpy()
    A -= A.mean(0); B -= B.mean(0)
    Ua = np.linalg.svd(A, full_matrices=False)[2][:K].T
    Ub = np.linalg.svd(B, full_matrices=False)[2][:K].T
    ang = pa(Ua, Ub)
    pa_rows.append({"layer": i, "k": K, "mean_principal_angle_deg": float(ang.mean()),
                    "max_principal_angle_deg": float(ang.max()), "min_principal_angle_deg": float(ang.min())})
summary["principal_angles"] = pa_rows
summary["principal_angle_null_random_subspaces_mean_deg"] = float(np.mean(null))
with open(f"{OUT}/angles_summary.json", "w") as f: json.dump(summary, f, indent=1)
print("Part A done", time.strftime("%X"), flush=True)

# ---------------------------------------------------------------- Part B
MATS = ["attn.c_attn", "attn.c_proj", "mlp.c_fc", "mlp.c_proj"]
def getW(m, i, name):
    mod = m.transformer.h[i]
    for p in name.split("."): mod = getattr(mod, p)
    return mod.weight

def iso_fraction(s):
    s = np.asarray(s, dtype=np.float64)
    return float(s.mean() ** 2 / (s ** 2).mean())

spec_rows = []
gnull = {}
for i in range(L):
    for name in MATS:
        W = getW(model, i, name).detach().double().numpy()
        U, s, Vt = np.linalg.svd(W, full_matrices=False)
        det = None
        if W.shape[0] == W.shape[1]:
            det = float(np.sign(np.linalg.det(U @ Vt)))
        if W.shape not in gnull:
            G = rng.standard_normal(W.shape)
            gnull[W.shape] = iso_fraction(np.linalg.svd(G, compute_uv=False))
        spec_rows.append({"layer": i, "matrix": name, "shape": list(W.shape),
                          "iso_fraction": iso_fraction(s), "gaussian_null_iso_fraction": gnull[W.shape],
                          "sigma_max": float(s[0]), "sigma_min": float(s[-1]),
                          "top10pct_energy": float((s[: max(1, len(s) // 10)] ** 2).sum() / (s ** 2).sum()),
                          "det_sign_orthogonal_factor": det})
with open(f"{OUT}/weight_spectra.json", "w") as f: json.dump(spec_rows, f, indent=1)
print("Part B spectra done", time.strftime("%X"), flush=True)

# toy fine-tune -> real deltas
def toy_batch():
    prompts = [f"The code word for {a} is" for a, _ in TOY_PAIRS]
    targets = [tok(" " + b).input_ids[0] for _, b in TOY_PAIRS]
    ids = [tok(p).input_ids for p in prompts]
    T = max(len(x) for x in ids)
    pad = tok.eos_token_id
    inp = torch.full((len(ids), T), pad); att = torch.zeros((len(ids), T), dtype=torch.long)
    last = []
    for k, x in enumerate(ids):
        inp[k, : len(x)] = torch.tensor(x); att[k, : len(x)] = 1; last.append(len(x) - 1)
    return inp, att, torch.tensor(last), torch.tensor(targets)

inp, att, last, tgt = toy_batch()
def toy_eval(m):
    with torch.no_grad():
        lg = m(inp, attention_mask=att).logits[torch.arange(len(last)), last]
        return float(F.cross_entropy(lg, tgt)), float((lg.argmax(-1) == tgt).float().mean())

ft_info = {}
deltas = {}
for opt_name, lr, steps in (("adam", 1e-4, 60), ("sgd", 5e-2, 60)):
    torch.manual_seed(SEED)
    _, m2 = load(); m2.train()
    for mod in m2.modules():
        if isinstance(mod, torch.nn.Dropout): mod.p = 0.0
    params = [getW(m2, i, n) for i in range(L) for n in MATS]
    for p in m2.parameters(): p.requires_grad_(False)
    for p in params: p.requires_grad_(True)
    opt = torch.optim.Adam(params, lr=lr) if opt_name == "adam" else torch.optim.SGD(params, lr=lr)
    l0, a0 = toy_eval(m2)
    for st in range(steps):
        lg = m2(inp, attention_mask=att).logits[torch.arange(len(last)), last]
        loss = F.cross_entropy(lg, tgt); opt.zero_grad(); loss.backward(); opt.step()
    l1, a1 = toy_eval(m2)
    ft_info[opt_name] = {"lr": lr, "steps": steps, "batch": len(TOY_PAIRS), "trainable": "all 48 block weight matrices (attn.c_attn, attn.c_proj, mlp.c_fc, mlp.c_proj x 12)",
                         "loss_before": l0, "loss_after": l1, "train_acc_before": a0, "train_acc_after": a1,
                         "note": "accuracy is on the 48 training pairs themselves; no held-out claim"}
    deltas[opt_name] = {(i, n): (getW(m2, i, n).detach() - getW(model, i, n).detach()).double().numpy() for i in range(L) for n in MATS}
    del m2, opt
    print("fine-tune", opt_name, ft_info[opt_name], time.strftime("%X"), flush=True)

def haar(n, k, g):
    q, r = np.linalg.qr(g.standard_normal((n, k)))
    return q * np.sign(np.diag(r))

def stretch_fraction(U, Vt, D):
    k = U.shape[1]
    d = np.einsum("ik,ij,kj->k", U, D, Vt.T[:, :k].T) if False else np.sum(U * (D @ Vt.T), axis=0)
    return float((d ** 2).sum() / (D ** 2).sum()), d

def subspace_angle(U0, W1, k=16):
    U1 = np.linalg.svd(W1, full_matrices=False)[0][:, :k]
    s = np.linalg.svd(U0[:, :k].T @ U1, compute_uv=False).clip(-1, 1)
    return float(np.degrees(np.arccos(s)).max())

NNULL = 5
d_rows = []
for i in range(L):
    for name in MATS:
        W0 = getW(model, i, name).detach().double().numpy()
        U, s, Vt = np.linalg.svd(W0, full_matrices=False)
        for opt_name in deltas:
            D = deltas[opt_name][(i, name)]
            nD = np.linalg.norm(D)
            sf, dsig = stretch_fraction(U, Vt, D)
            s1 = np.linalg.svd(W0 + D, compute_uv=False)
            true_ds = s1 - s
            fo_corr = float(np.corrcoef(dsig, true_ds)[0, 1]) if true_ds.std() > 0 else None
            sv = np.linalg.svd(D, compute_uv=False)
            g_sf, sm_sf, g_sa, sm_sa = [], [], [], []
            for r in range(NNULL):
                gg = np.random.default_rng(1000 * i + 10 * MATS.index(name) + r)
                G = gg.standard_normal(D.shape); G *= nD / np.linalg.norm(G)
                g_sf.append(stretch_fraction(U, Vt, G)[0])
                k = len(sv)
                Sm = haar(D.shape[0], k, gg) @ np.diag(sv) @ haar(D.shape[1], k, gg).T
                sm_sf.append(stretch_fraction(U, Vt, Sm)[0])
                if r < 2:
                    g_sa.append(subspace_angle(U, W0 + G)); sm_sa.append(subspace_angle(U, W0 + Sm))
            d_rows.append({"layer": i, "matrix": name, "optimizer": opt_name,
                           "delta_rel_norm": float(nD / np.linalg.norm(W0)),
                           "stretch_fraction_real": sf, "rotation_fraction_real": 1 - sf,
                           "stretch_fraction_gaussian_mean": float(np.mean(g_sf)),
                           "stretch_fraction_specmatched_mean": float(np.mean(sm_sf)),
                           "first_order_vs_true_dsigma_corr": fo_corr,
                           "top16_left_subspace_max_angle_real_deg": subspace_angle(U, W0 + D),
                           "top16_left_subspace_max_angle_gaussian_deg": float(np.mean(g_sa)),
                           "top16_left_subspace_max_angle_specmatched_deg": float(np.mean(sm_sa))})
        print("delta breakdown layer", i, time.strftime("%X"), flush=True)
with open(f"{OUT}/delta_breakdown.json", "w") as f: json.dump({"finetune": ft_info, "n_null_draws": NNULL, "rows": d_rows}, f, indent=1)

# ---------------------------------------------------------------- Part C
EDIT_LAYER, EDIT_MAT = 6, "mlp.c_proj"
Wp = getW(model, EDIT_LAYER, EDIT_MAT)
W0t = Wp.detach().clone()
W0 = W0t.double().numpy()
U, s, Vt = np.linalg.svd(W0, full_matrices=False)
nW = np.linalg.norm(W0)
n_out = W0.shape[1]

def base_outputs():
    outs = []
    with torch.no_grad():
        for ids in enc:
            o = model(ids, output_hidden_states=True)
            outs.append((F.log_softmax(o.logits[0].double(), -1), o.hidden_states[-1][0].double()))
    return outs
# note: hidden_states[-1] in HF GPT-2 is after the final layer norm ln_f
base = base_outputs()

def cayley(A):
    I = np.eye(A.shape[0])
    return np.linalg.solve(I - A, I + A)

def rotation_edit(target, g):
    S = g.standard_normal((n_out, n_out)); S = (S - S.T) / 2; S /= np.linalg.norm(S)
    lo, hi = 0.0, 4.0
    for _ in range(60):
        c = (lo + hi) / 2
        if np.linalg.norm(W0 @ cayley(c * S) - W0) < target: lo = c
        else: hi = c
    Rm = cayley(lo * S)
    return W0 @ Rm, float(np.abs(Rm.T @ Rm - np.eye(n_out)).max())

def value_edit(target, g):
    G = g.standard_normal(W0.shape); return W0 + G * target / np.linalg.norm(G), None

def stretch_edit(target, g):
    z = g.standard_normal(len(s)); dS = s * z; dS *= target / np.linalg.norm(dS)
    return U @ np.diag(s + dS) @ Vt, None

ARMS = {"value": value_edit, "rotation_cayley": rotation_edit, "stretch_only": stretch_edit}
REL = [0.01, 0.02, 0.05, 0.1, 0.2, 0.4]
SEEDS = [0, 1, 2, 3, 4]
e_rows = []
for rel in REL:
    for arm, fn in ARMS.items():
        for sd in SEEDS:
            g = np.random.default_rng(10_000 + sd)
            W1, orth_err = fn(rel * nW, g)
            s1 = np.linalg.svd(W1, compute_uv=False)
            with torch.no_grad():
                Wp.copy_(torch.from_numpy(W1).float())
                kl, agree, fang, n = 0.0, 0, 0.0, 0
                for (lp0, h0), ids in zip(base, enc):
                    o = model(ids, output_hidden_states=True)
                    lp1 = F.log_softmax(o.logits[0].double(), -1)
                    h1 = o.hidden_states[-1][0].double()
                    sl = slice(1, None)
                    kl += float((lp0[sl].exp() * (lp0[sl] - lp1[sl])).sum())
                    agree += int((lp0[sl].argmax(-1) == lp1[sl].argmax(-1)).sum())
                    fang += float(angle(h0[sl], h1[sl]).sum()); n += lp0[sl].shape[0]
                Wp.copy_(W0t)
            e_rows.append({"rel_norm": rel, "arm": arm, "seed": sd,
                           "achieved_rel_norm": float(np.linalg.norm(W1 - W0) / nW),
                           "sigma_change_rel": float(np.linalg.norm(s1 - s) / np.linalg.norm(s)),
                           "orthogonality_err": orth_err,
                           "kl_mean_nats": kl / n, "top1_agreement": agree / n,
                           "final_state_angle_mean_deg": float(np.degrees(fang / n)), "n_positions": n})
    print("edit rel", rel, time.strftime("%X"), flush=True)
with open(f"{OUT}/edit_comparison.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(e_rows[0].keys())); w.writeheader(); w.writerows(e_rows)

info = {"model": MODEL, "revision": REVISION, "dtype": "float32 (analysis in float64)", "seed": SEED,
        "torch": torch.__version__, "transformers": transformers.__version__, "numpy": np.__version__,
        "python": platform.python_version(), "platform": platform.platform(),
        "cpu": platform.processor() or "see lscpu", "threads": torch.get_num_threads(),
        "edit_site": f"transformer.h[{EDIT_LAYER}].{EDIT_MAT} (Conv1D weight {list(W0.shape)}, y = x W + b)",
        "principal_angle_k": K, "finished": time.strftime("%Y-%m-%d %H:%M:%S %Z")}
with open(f"{OUT}/RUNINFO.json", "w") as f: json.dump(info, f, indent=1)
print("ALL DONE", flush=True)
