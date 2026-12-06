"""Render figures/*.png from data/ (no model needed). Run after compute.py."""
import json, os, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = os.path.join(os.path.dirname(__file__), "..", "data")
FG = os.path.join(os.path.dirname(__file__), "..", "figures")
os.makedirs(FG, exist_ok=True)
plt.rcParams.update({"figure.dpi": 150, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
TAG = "Observed | GPT-2 small (124M), 32 fixed probes, CPU, seed 0"

def rd(name):
    with open(os.path.join(D, name)) as f: return list(csv.DictReader(f))

# Fig 1: per-layer theta distributions
rows = [r for r in rd("angles_per_token.csv") if int(r["pos"]) > 0]
L = 1 + max(int(r["layer"]) for r in rows)
th = [[float(r["theta_block_deg"]) for r in rows if int(r["layer"]) == i] for i in range(L)]
ta = [np.mean([float(r["theta_attn_deg"]) for r in rows if int(r["layer"]) == i]) for i in range(L)]
tm = [np.mean([float(r["theta_mlp_deg"]) for r in rows if int(r["layer"]) == i]) for i in range(L)]
nr = [np.mean([float(r["norm_out"]) / float(r["norm_in"]) for r in rows if int(r["layer"]) == i]) for i in range(L)]
fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [2, 1]})
a.violinplot(th, positions=range(L), showmedians=True, widths=0.8)
a.plot(range(L), ta, "s--", ms=3, lw=1, label="attention sub-step (mean)")
a.plot(range(L), tm, "^--", ms=3, lw=1, label="MLP sub-step (mean)")
a.set_xlabel("block L"); a.set_ylabel(r"$\theta_L$ (degrees)"); a.set_xticks(range(L))
a.set_title(r"Angular displacement $\theta_L$ = arccos(cos(h$_{in}$, h$_{out}$)) per block")
a.legend(frameon=False, fontsize=7)
b.plot(range(L), nr, "o-", ms=3); b.axhline(1, color="grey", lw=0.6)
b.set_xlabel("block L"); b.set_ylabel(r"mean $|h_{out}|/|h_{in}|$"); b.set_title("Norm ratio (for contrast)"); b.set_xticks(range(0, L, 2))
fig.text(0.01, 0.005, TAG + " | token position 0 excluded", fontsize=6, color="grey")
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(f"{FG}/fig1_angular_displacement_per_layer.png"); plt.close(fig)

# Fig 2: path length vs net angle
pv = [r for r in rd("path_vs_net.csv") if int(r["pos"]) > 0]
net = np.array([float(r["net_angle_deg"]) for r in pv]); pl = np.array([float(r["path_len_blocks_deg"]) for r in pv])
fig, a = plt.subplots(figsize=(4.6, 3.8))
a.scatter(net, pl, s=5, alpha=0.6)
m = max(pl.max(), net.max()); a.plot([0, m], [0, m], "k--", lw=0.7, label="path = net (bound)")
a.set_xlabel(r"net angle  $\angle(h_0^{in}, h_{11}^{out})$ (deg)"); a.set_ylabel(r"path length  $\sum_L \theta_L$ (deg)")
a.set_title("Per-token path length vs net angle"); a.legend(frameon=False, fontsize=7)
fig.text(0.01, 0.005, TAG, fontsize=5.5, color="grey")
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(f"{FG}/fig2_path_length_vs_net_angle.png"); plt.close(fig)

# Fig 3: principal angles
S = json.load(open(os.path.join(D, "angles_summary.json")))
pa = S["principal_angles"]
fig, a = plt.subplots(figsize=(5, 3.4))
a.plot([p["layer"] for p in pa], [p["mean_principal_angle_deg"] for p in pa], "o-", ms=3, label="mean principal angle")
a.plot([p["layer"] for p in pa], [p["max_principal_angle_deg"] for p in pa], "v:", ms=3, label="largest principal angle")
a.axhline(S["principal_angle_null_random_subspaces_mean_deg"], color="grey", ls="--", lw=0.8, label="random 16-dim subspaces (mean)")
a.set_xlabel("block L"); a.set_ylabel("degrees"); a.set_ylim(0, 92)
a.set_title("Principal angles: top-16 PCA subspace of inputs vs outputs"); a.legend(frameon=False, fontsize=7)
fig.text(0.01, 0.005, TAG, fontsize=5.5, color="grey")
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(f"{FG}/fig3_principal_angles.png"); plt.close(fig)

# Fig 4: weight-matrix stretch anisotropy
sp = json.load(open(os.path.join(D, "weight_spectra.json")))
mats = ["attn.c_attn", "attn.c_proj", "mlp.c_fc", "mlp.c_proj"]
fig, a = plt.subplots(figsize=(6, 3.4))
for k, mname in enumerate(mats):
    r = [x for x in sp if x["matrix"] == mname]
    ln, = a.plot([x["layer"] for x in r], [x["iso_fraction"] for x in r], "o-", ms=3, label=mname)
    a.axhline(r[0]["gaussian_null_iso_fraction"], color=ln.get_color(), ls=":", lw=0.8)
a.set_ylim(0, 1.02); a.set_xlabel("block L"); a.set_ylabel(r"$\rho_{iso} = \bar\sigma^2 / \overline{\sigma^2}$")
a.set_title("How close each W is to a scaled rotation (1 = pure rotation x scalar)\ndotted = Gaussian matrix of same shape")
a.legend(frameon=False, fontsize=7, ncol=2)
fig.text(0.01, 0.005, TAG.replace(", 32 fixed probes", "") + " | pretrained weights", fontsize=5.5, color="grey")
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(f"{FG}/fig4_weight_rotation_vs_stretch.png"); plt.close(fig)

# Fig 5: delta stretch fraction vs nulls
db = json.load(open(os.path.join(D, "delta_breakdown.json")))
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
for a, opt in zip(axes, ["adam", "sgd"]):
    r = [x for x in db["rows"] if x["optimizer"] == opt]
    xs = np.arange(len(r))
    a.semilogy(xs, [x["stretch_fraction_real"] for x in r], "o", ms=3, label="real fine-tune delta")
    a.semilogy(xs, [x["stretch_fraction_gaussian_mean"] for x in r], "x", ms=3, label="Gaussian delta (same norm)")
    a.semilogy(xs, [x["stretch_fraction_specmatched_mean"] for x in r], "+", ms=4, label="spectrum-matched random delta")
    a.set_xticks(xs[::4]); a.set_xticklabels([f"L{x['layer']}" for x in r][::4])
    fi = db["finetune"][opt]
    a.set_title(f"{opt.upper()}: {fi['steps']} steps, lr {fi['lr']}; toy train loss {fi['loss_before']:.2f} -> {fi['loss_after']:.1e}", fontsize=8)
    a.set_xlabel("weight matrix (4 per block: c_attn, attn.c_proj, c_fc, mlp.c_proj)")
axes[0].set_ylabel(r"stretch fraction $\|\mathrm{diag}(U^\top\Delta V)\|^2/\|\Delta\|^2$")
axes[0].legend(frameon=False, fontsize=7)
fig.suptitle("First-order split of a weight delta into stretch (singular-value change) and rotation (everything else)", fontsize=9)
fig.text(0.01, 0.005, TAG.replace(", 32 fixed probes", "") + " | toy task: 48 invented word pairs", fontsize=5.5, color="grey")
fig.tight_layout(rect=(0, 0.03, 1, 0.95)); fig.savefig(f"{FG}/fig5_delta_stretch_vs_rotation.png"); plt.close(fig)

# Fig 6: edit comparison
er = rd("edit_comparison.csv")
arms = ["value", "rotation_cayley", "stretch_only"]
fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
for arm in arms:
    rels = sorted({float(r["rel_norm"]) for r in er})
    for a, key, lab in zip(axes, ["kl_mean_nats", "final_state_angle_mean_deg", "top1_agreement"],
                           ["mean next-token KL(base||edit), nats", "final-state angle to base (deg)", "top-1 agreement with base"]):
        mu = [np.mean([float(r[key]) for r in er if r["arm"] == arm and float(r["rel_norm"]) == x]) for x in rels]
        sd = [np.std([float(r[key]) for r in er if r["arm"] == arm and float(r["rel_norm"]) == x]) for x in rels]
        a.errorbar(rels, mu, yerr=sd, marker="o", ms=3, capsize=2, label=arm)
        a.set_xscale("log"); a.set_xlabel(r"$\|\Delta W\|_F / \|W\|_F$"); a.set_ylabel(lab)
        if key == "kl_mean_nats": a.set_yscale("log")
axes[0].legend(frameon=False, fontsize=7)
fig.suptitle("Norm-matched edits of block 6 mlp.c_proj: value (Gaussian) vs rotation (Cayley, output side) vs stretch-only (5 seeds, mean ± sd)", fontsize=9)
fig.text(0.01, 0.005, TAG, fontsize=5.5, color="grey")
fig.tight_layout(rect=(0, 0.03, 1, 0.94)); fig.savefig(f"{FG}/fig6_value_vs_rotation_edit.png"); plt.close(fig)
print("figures written")
