import glob, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from shape import read_conf, shape

plt.rcParams.update({"font.size": 19, "axes.titlesize": 19, "legend.fontsize": 16,
                     "lines.linewidth": 3.2, "axes.linewidth": 1.5})
runs_dir = sys.argv[1:4]; n = int(sys.argv[4]); out = sys.argv[5]
star_dirs = sys.argv[6:8]; n_star = int(sys.argv[8]) if len(sys.argv) > 8 else 0
labels = ["Zener A = 3.3", "Zener A = 0.3", "no elasticity"]
colors = ["#c0392b", "#2471a3", "#5d6d7e"]
os.makedirs(out, exist_ok=True)

def snaps(d, n=n):
    return [(int(f.split(".")[-1]), *read_conf(f, n)) for f in sorted(glob.glob(f"{d}/conf.*"))]

data = [snaps(d) for d in runs_dir]
star = [snaps(d, n_star) for d in star_dirs] if n_star else []

panels = [(sn, lab, n, 110, "A4") for sn, lab in
          zip(data, ["square, A = 3.3", "diamond, A = 0.3", "no elasticity"])]
panels += [(sn, lab, n_star, 225, "arm") for sn, lab in zip(star, ["star, A = 4", "isotropic, A = 1"])]
fig, ax = plt.subplots(1, len(panels), figsize=(4.7 * len(panels), 5.6))
cmap = plt.get_cmap("viridis")
for a, (sn, lab, nn, w, kind) in zip(ax, panels):
    sel = sn[::2] if sn[::2][-1] is sn[-1] else sn[::2] + [sn[-1]]
    for k, (s, c, p) in enumerate(sel):
        a.contour(p.T, [0.5], colors=[cmap(k / max(1, len(sel) - 1))], linewidths=2.2)
    m = nn // 2
    a.set_xlim(m - w, m + w); a.set_ylim(m - w, m + w); a.set_aspect("equal")
    a.set_xticks([]); a.set_yticks([])
    R0, A4, th, R, _ = shape(sn[-1][2])
    if kind == "A4":
        val = f"A4 = {A4:+.3f}"
    else:
        val = f"arm/face = {R[[45, 135, 225, 315]].mean() / R[[0, 90, 180, 270]].mean():.2f}"
    a.set_title(f"{lab}\n{val}", fontsize=21)
sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1))
cb = fig.colorbar(sm, ax=ax, fraction=0.02, pad=0.015, ticks=[0, 1])
cb.ax.set_yticklabels(["seed", "end"]); cb.set_label("time")
fig.savefig(f"{out}/fig1_precipitate_shapes.png", dpi=170, bbox_inches="tight"); plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(12, 5.0))
rows = []
for sn, lab, col in zip(data, labels, colors):
    R = []; A = []; t = []
    for s, c, p in sn:
        r0, a4, *_ = shape(p); R.append(r0); A.append(a4); t.append(s)
        rows.append((lab, s, f"{r0:.2f}", f"{a4:+.5f}", f"{c.mean():.10f}"))
    ax[0].plot(R, A, "o-", color=col, label=lab, ms=7)
    ax[1].plot(t, R, "o-", color=col, label=lab, ms=7)
ax[0].axhline(0.139, color="0.5", ls=":", lw=2); ax[0].axhline(-0.139, color="0.5", ls=":", lw=2)
ax[0].text(51, 0.143, "perfect square", fontsize=14, color="0.4", va="bottom")
ax[0].text(51, -0.143, "perfect diamond", fontsize=14, color="0.4", va="top")
ax[0].set_xlabel("precipitate radius (cells)"); ax[0].set_ylabel("shape factor A4")
ax[0].set_ylim(-0.17, 0.17); ax[0].set_title("(a) shape vs size")
ax[1].set_xlabel("time step"); ax[1].set_ylabel("radius (cells)"); ax[1].set_title("(b) growth")
ax[1].legend(loc="lower right")
for a in ax: a.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(f"{out}/fig2_shape_and_growth.png", dpi=200); plt.close(fig)
with open(f"{out}/shape_vs_time.csv", "w") as f:
    f.write("case,step,radius_cells,A4,mean_composition\n")
    f.writelines(",".join(map(str, r)) + "\n" for r in rows)

print("figures written to", out)
