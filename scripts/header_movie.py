import glob, os, shutil, subprocess, sys, tempfile
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image, ImageDraw
sys.path.insert(0, os.path.dirname(__file__))
from shape import read_conf

CMAP = LinearSegmentedColormap.from_list("wr", ["#ffffff", "#b2001e"])
CMAP_C = LinearSegmentedColormap.from_list("c", [(0, "#08306b"), (0.22, "#4a90c8"), (0.5, "#fffbe0"), (0.75, "#f6b26b"), (1, "#a50026")])


EDGE = np.array([0.0, 0.0, 0.0])


def with_interface(rgb, phi):
    w = np.clip(4 * phi * (1 - phi), 0, 1) ** 0.5
    return rgb * (1 - w[..., None]) + EDGE * w[..., None]


def frames(run):
    return sorted(glob.glob(os.path.join(run, "conf.*")))


def matrix_composition(run):
    for line in open(os.path.join(run, "input_params.txt")):
        w = line.split()
        if w and w[0] == "c0":
            return float(w[1])


def centred(c, c0):
    c = np.clip(c, 0, 1)
    return np.where(c < c0, 0.5 * c / c0, 0.5 + 0.5 * (c - c0) / (1 - c0))


def tile(path, n, half, size, c0):
    c, phi = read_conf(path, n)
    m = n // 2
    out = []
    p = np.clip(phi, 0, 1)[m - half:m + half, m - half:m + half].T[::-1]
    q = centred(c, c0)[m - half:m + half, m - half:m + half].T[::-1]
    for rgb in (with_interface(CMAP(p)[..., :3], p), CMAP_C(q)[..., :3]):
        rgb = (rgb * 255).astype(np.uint8)
        out.append(Image.fromarray(rgb).resize((size, size), Image.LANCZOS))
    return out


def main(spec, out, nframes=30, size=260, gap=10, band=58, left=46):
    files = [frames(s[0]) for s in spec]
    width = left + len(spec) * size + (len(spec) - 1) * gap
    height = band + 2 * size + gap
    imgs = []
    for k in range(nframes):
        f = k / (nframes - 1)
        canvas = Image.new("RGB", (width, height), "white")
        for i, ((run, n, half, label), fl) in enumerate(zip(spec, files)):
            top, bot = tile(fl[round(f * (len(fl) - 1))], n, half, size, matrix_composition(run))
            x = left + i * (size + gap)
            canvas.paste(top, (x, band))
            ImageDraw.Draw(canvas).rectangle([x, band, x + size - 1, band + size - 1], outline=(170, 170, 170))
            canvas.paste(bot, (x, band + size + gap))
        imgs.append(canvas)
    fig = plt.figure(figsize=(width / 100, height / 100), dpi=100)
    for i, s in enumerate(spec):
        fig.text((left + i * (size + gap) + size / 2) / width, 1 - 0.45 * band / height, s[3],
                 ha="center", va="center", fontsize=19, fontweight="bold")
    fig.text(0.5 * left / width, 1 - (band + size / 2) / height, "phase field φ", rotation=90,
             ha="center", va="center", fontsize=17, fontweight="bold")
    fig.text(0.5 * left / width, 1 - (band + 1.5 * size + gap) / height, "composition c", rotation=90,
             ha="center", va="center", fontsize=17, fontweight="bold")
    fig.canvas.draw()
    lay = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    plt.close(fig)
    head = Image.fromarray(lay[:band])
    side = Image.fromarray(lay[:, :left])
    for im in imgs:
        im.paste(head, (0, 0))
        im.paste(side, (0, 0))
    with tempfile.TemporaryDirectory() as tmp:
        for k, im in enumerate(imgs):
            im.save(os.path.join(tmp, f"f{k:03d}.png"))
        hold = os.path.join(tmp, f"f{len(imgs) - 1:03d}.png")
        for k in range(len(imgs), len(imgs) + 9):
            shutil.copy(hold, os.path.join(tmp, f"f{k:03d}.png"))
        src = os.path.join(tmp, "f%03d.png")
        pal = os.path.join(tmp, "pal.png")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "5.5", "-i", src,
                        "-vf", "palettegen=stats_mode=full", pal], check=True)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "5.5", "-i", src, "-i", pal,
                        "-lavfi", "paletteuse=dither=sierra2_4a", "-loop", "0", out], check=True)

if __name__ == "__main__":
    a = sys.argv[1:]
    out = a[-1]
    spec = [(a[i], int(a[i + 1]), int(a[i + 2]), a[i + 3]) for i in range(0, len(a) - 1, 4)]
    main(spec, out)
