"""Figures for the README from three runs (A = 3.3, A = 0.3, elasticity off).

    python scripts/make_figures.py <run_A33> <run_A03> <run_off> <n> <out_dir>
"""
import glob, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from shape import read_conf, shape

plt.rcParams.update({"font.size": 19, "axes.titlesize": 19, "legend.fontsize": 16,
                     "lines.linewidth": 3.2, "axes.linewidth": 1.5})
runs_dir = sys.argv[1:4]; n = int(sys.argv[4]); out = sys.argv[5]
labels = ["Zener A = 3.3", "Zener A = 0.3", "no elasticity"]
colors = ["#c0392b", "#2471a3", "#5d6d7e"]
os.makedirs(out, exist_ok=True)

def snaps(d):
    return [(int(f.split(".")[-1]), *read_conf(f, n)) for f in sorted(glob.glob(f"{d}/conf.*"))]

data = [snaps(d) for d in runs_dir]

# Figure 1: phi = 0.5 outlines over time
fig, ax = plt.subplots(1, 3, figsize=(14, 5.3))
cmap = plt.get_cmap("viridis")
for a, sn, lab in zip(ax, data, labels):
    steps = [s for s, _, _ in sn]
    for k, (s, c, p) in enumerate(sn[::2]):
        a.contour(p.T, [0.5], colors=[cmap(k / max(1, len(sn[::2]) - 1))], linewidths=2.2)
    m = n // 2; w = 110
    a.set_xlim(m - w, m + w); a.set_ylim(m - w, m + w); a.set_aspect("equal")
    a.set_xticks([]); a.set_yticks([])
    A4 = shape(sn[-1][2])[1]
    a.set_title(f"{lab}\nA4 = {A4:+.3f}")
sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, data[0][-1][0]))
cb = fig.colorbar(sm, ax=ax, fraction=0.025, pad=0.02); cb.set_label("time step")
fig.savefig(f"{out}/fig1_precipitate_shapes.png", dpi=200, bbox_inches="tight"); plt.close(fig)

# Figure 2: A4 vs size, and growth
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

# Animation: composition field, three cases side by side
cm = plt.get_cmap("RdYlBu_r"); frames = []
for k in range(len(data[0])):
    tiles = []
    for sn in data:
        c = sn[k][1].T[::-1]
        m = n // 2; w = 128
        c = c[m - w:m + w, m - w:m + w]
        tiles.append((cm(np.clip(c, 0, 1))[..., :3] * 255).astype(np.uint8))
    gap = np.full((2 * w, 8, 3), 255, np.uint8)
    img = np.concatenate([tiles[0], gap, tiles[1], gap, tiles[2]], axis=1)
    frames.append(Image.fromarray(img).resize((img.shape[1] * 5 // 4, img.shape[0] * 5 // 4), Image.BILINEAR))
pal = frames[-1].quantize(colors=255, method=Image.Quantize.MEDIANCUT)
q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
q[0].save(f"{out}/precipitate_growth.gif", save_all=True, append_images=q[1:],
          duration=[250] * (len(q) - 1) + [1500], loop=0)
print("figures written to", out)
