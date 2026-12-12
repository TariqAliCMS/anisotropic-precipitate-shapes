import glob, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image
sys.path.insert(0, os.path.dirname(__file__))
from shape import read_conf, shape

plt.rcParams.update({"font.size": 22, "axes.titlesize": 24, "axes.linewidth": 1.5,
                     "lines.linewidth": 3.5, "legend.fontsize": 19})
CMAP = LinearSegmentedColormap.from_list("wr", ["#ffffff", "#b2001e"])
CMAP_C = LinearSegmentedColormap.from_list("c", [(0, "#08306b"), (0.22, "#4a90c8"), (0.5, "#fffbe0"), (0.75, "#f6b26b"), (1, "#a50026")])


EDGE = np.array([0.0, 0.0, 0.0])


def with_interface(rgb, phi):
    w = np.clip(4 * phi * (1 - phi), 0, 1) ** 0.5
    return rgb * (1 - w[..., None]) + EDGE * w[..., None]


def params(run):
    p = {}
    for line in open(os.path.join(run, "input_params.txt")):
        w = line.split()
        for k in range(0, len(w) - 1, 2):
            try:
                p[w[k]] = float(w[k + 1])
            except ValueError:
                pass
    return p


def snapshots(run, n):
    out = []
    for f in sorted(glob.glob(os.path.join(run, "conf.*"))):
        c, p = read_conf(f, n)
        R0, A4, th, R, _ = shape(p)
        diag = R[[45, 135, 225, 315]].mean()
        face = R[[0, 90, 180, 270]].mean()
        out.append(dict(step=int(f.split(".")[-1]), c=c, phi=p, R0=R0, A4=A4,
                        arm=diag / face, mean_c=c.mean()))
    return out


def crop(a, half):
    m = a.shape[0] // 2
    return a[m - half:m + half, m - half:m + half].T


def closest(snaps, R0):
    return min(snaps, key=lambda s: abs(s["R0"] - R0))


def centred(c, c0):
    c = np.clip(c, 0, 1)
    return np.where(c < c0, 0.5 * c / c0, 0.5 + 0.5 * (c - c0) / (1 - c0))


def panel_figure(runs, data, labels, R_target, half, name, out, root):
    n = len(runs)
    c_inf = [params(os.path.join(root, r))["c0"] for r in runs]
    fig, ax = plt.subplots(2, n, figsize=(5.2 * n + 1.6, 11.0), squeeze=False)
    for k, (r, lab) in enumerate(zip(runs, labels)):
        s = closest(data[r], R_target)
        p = np.clip(crop(s["phi"], half), 0, 1)
        ax[0, k].imshow(with_interface(CMAP(p)[..., :3], p), origin="lower")
        ax[1, k].imshow(CMAP_C(centred(crop(s["c"], half), c_inf[k]))[..., :3], origin="lower")
        ax[0, k].set_title(lab, fontsize=27, fontweight="bold")
        ax[1, k].text(0.5, -0.07, f"arm/face = {s['arm']:.2f}", transform=ax[1, k].transAxes,
                      ha="center", va="top", fontsize=23)
        for a in ax[:, k]:
            a.set_xticks([]); a.set_yticks([])
    ax[0, 0].set_ylabel("phase field φ", fontsize=24)
    ax[1, 0].set_ylabel("composition c", fontsize=24)
    fig.subplots_adjust(left=0.05, right=0.9, top=0.93, bottom=0.07, wspace=0.06, hspace=0.06)
    cax = fig.add_axes([0.915, 0.09, 0.018, 0.38])
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=CMAP_C, norm=plt.Normalize(0, 1)), cax=cax)
    cb.set_ticks([0, 0.5, 1])
    cb.set_ticklabels(["0", "c∞", "1"])
    cb.set_label("c", fontsize=22)
    fig.savefig(os.path.join(out, name), dpi=150)
    plt.close(fig)


def growth_figure(runs, data, labels, colors, name, out):
    fig, ax = plt.subplots(1, 2, figsize=(15, 6))
    for r, lab, col in zip(runs, labels, colors):
        R0 = [s["R0"] for s in data[r]]
        ax[0].plot([s["step"] for s in data[r]], R0, color=col, label=lab)
        ax[1].plot(R0, [s["arm"] for s in data[r]], color=col, label=lab)
    ax[0].set_xlabel("time steps"); ax[0].set_ylabel("mean radius (cells)")
    ax[1].set_xlabel("mean radius (cells)"); ax[1].set_ylabel("arm / face radius")
    ax[1].axhline(1.0, color="0.5", lw=1.5, ls="--")
    ax[1].axhline(np.sqrt(2), color="0.5", lw=1.5, ls=":")
    ax[1].legend(frameon=False)
    for a, t in zip(ax, "ab"):
        a.text(-0.16, 1.02, f"({t})", transform=a.transAxes, fontsize=24, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(out, name), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    root, n, fig_out, res_out = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
    runs = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))
                  and glob.glob(os.path.join(root, d, "conf.*")))
    data = {r: snapshots(os.path.join(root, r), n) for r in runs}
    with open(os.path.join(res_out, "star_shapes.csv"), "w") as f:
        f.write("run,zener_ratio,supersaturation,step,mean_radius_cells,A4,arm_to_face_ratio,mean_composition\n")
        for r in runs:
            p = params(os.path.join(root, r))
            for s in data[r]:
                f.write(f"{r},{p['Az_m']},{p['c0']},{s['step']},{s['R0']:.2f},{s['A4']:+.4f},"
                        f"{s['arm']:.4f},{s['mean_c']:.8f}\n")
    for r in runs:
        s = data[r][-1]
        drift = abs(data[r][-1]["mean_c"] - data[r][0]["mean_c"])
        print(f"{r:10s} step {s['step']:6d}  R0 {s['R0']:6.1f}  A4 {s['A4']:+.3f}  "
              f"arm/face {s['arm']:.3f}  solute drift {drift:.1e}")

    aniso = [r for r in ["A4_c0.45", "A3_c0.45", "A2_c0.45", "A1_c0.45"] if r in data]
    sat = [r for r in ["A4_c0.45", "A4_c0.35", "A4_c0.25"] if r in data]
    lab_a = {r: f"A = {params(os.path.join(root, r))['Az_m']:g}" for r in aniso}
    lab_s = {r: f"c∞ = {100 * params(os.path.join(root, r))['c0']:.0f} %" for r in sat}
    R_a = min(data[r][-1]["R0"] for r in aniso)
    R_s = min(data[r][-1]["R0"] for r in sat)
    half = 260
    panel_figure(aniso, data, [lab_a[r] for r in aniso], R_a, half, "fig3_star_vs_anisotropy.png", fig_out, root)
    panel_figure(sat, data, [lab_s[r] for r in sat], R_s, half, "fig4_star_vs_supersaturation.png", fig_out, root)
    cols = ["#b2182b", "#ef8a62", "#67a9cf", "#2166ac"]
    growth_figure(aniso, data, [lab_a[r] for r in aniso], cols, "fig5_star_growth.png", fig_out)
