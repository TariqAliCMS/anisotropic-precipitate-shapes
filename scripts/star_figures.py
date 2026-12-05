import glob, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
sys.path.insert(0, os.path.dirname(__file__))
from shape import read_conf, shape

plt.rcParams.update({"font.size": 22, "axes.titlesize": 24, "axes.linewidth": 1.5,
                     "lines.linewidth": 3.5, "legend.fontsize": 19})
CMAP = "RdYlBu_r"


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


def panel_figure(runs, data, labels, R_target, half, name, out):
    fig, ax = plt.subplots(1, len(runs), figsize=(5.2 * len(runs), 5.9))
    for a, r, lab in zip(np.atleast_1d(ax), runs, labels):
        s = closest(data[r], R_target)
        a.imshow(crop(s["c"], half), origin="lower", cmap=CMAP, vmin=0, vmax=1)
        a.set_title(lab, fontsize=27, fontweight="bold")
        a.text(0.5, -0.07, f"arm/face = {s['arm']:.2f}", transform=a.transAxes,
               ha="center", va="top", fontsize=23)
        a.set_xticks([]); a.set_yticks([])
    fig.subplots_adjust(left=0.01, right=0.99, top=0.88, bottom=0.11, wspace=0.06)
    fig.savefig(os.path.join(out, name), dpi=150)
    plt.close(fig)


def movie(runs, data, labels, half, name, out, every=1):
    steps = sorted(set.intersection(*[{s["step"] for s in data[r]} for r in runs]))[::every]
    imgs = []
    for st in steps:
        fig, ax = plt.subplots(1, len(runs), figsize=(4.6 * len(runs), 5.3))
        for a, r, lab in zip(np.atleast_1d(ax), runs, labels):
            s = next(x for x in data[r] if x["step"] == st)
            a.imshow(crop(s["c"], half), origin="lower", cmap=CMAP, vmin=0, vmax=1)
            a.set_title(lab, fontsize=30, fontweight="bold")
            a.set_xticks([]); a.set_yticks([])
        fig.suptitle(f"time steps = {st:,}", fontsize=27, y=0.07)
        fig.subplots_adjust(left=0.01, right=0.99, top=0.87, bottom=0.13, wspace=0.05)
        fig.canvas.draw()
        imgs.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()))
        plt.close(fig)
    pal = imgs[-1].quantize(colors=128, method=Image.MEDIANCUT, dither=Image.NONE)
    q = [im.quantize(palette=pal, dither=Image.NONE) for im in imgs]
    q[0].save(os.path.join(out, name), save_all=True, append_images=q[1:] + [q[-1]] * 8,
              duration=150, loop=0, optimize=False)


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


def header_movie(runs, data, half, name, out, tile=320):
    cm = plt.get_cmap(CMAP)
    steps = sorted(set.intersection(*[{s["step"] for s in data[r]} for r in runs]))
    frames = []
    for st in steps:
        tiles = []
        for r in runs:
            c = next(x for x in data[r] if x["step"] == st)["c"]
            c = crop(c, half)[::-1]
            rgb = (cm(np.clip(c, 0, 1))[..., :3] * 255).astype(np.uint8)
            tiles.append(np.asarray(Image.fromarray(rgb).resize((tile, tile), Image.LANCZOS)))
        gap = np.full((tile, 10, 3), 255, np.uint8)
        row = [tiles[0]]
        for t in tiles[1:]:
            row += [gap, t]
        frames.append(Image.fromarray(np.concatenate(row, axis=1)))
    pal = frames[-1].quantize(colors=255, method=Image.Quantize.MEDIANCUT)
    q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    q[0].save(os.path.join(out, name), save_all=True, append_images=q[1:],
              duration=[200] * (len(q) - 1) + [1500], loop=0)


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
    panel_figure(aniso, data, [lab_a[r] for r in aniso], R_a, half, "fig3_star_vs_anisotropy.png", fig_out)
    panel_figure(sat, data, [lab_s[r] for r in sat], R_s, half, "fig4_star_vs_supersaturation.png", fig_out)
    cols = ["#b2182b", "#ef8a62", "#67a9cf", "#2166ac"]
    growth_figure(aniso, data, [lab_a[r] for r in aniso], cols, "fig5_star_growth.png", fig_out)
    mv = [r for r in ["A4_c0.45", "A1_c0.45"] if r in data]
    movie(mv, data, [lab_a[r] if r in lab_a else r for r in mv], half, "star_growth.gif", fig_out)
    header_movie(mv, data, half, "star_growth_header.gif", fig_out)
