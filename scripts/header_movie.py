import glob, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image
sys.path.insert(0, os.path.dirname(__file__))
from shape import read_conf

CMAP = LinearSegmentedColormap.from_list("wr", [(0, "#ffffff"), (0.5, "#ffffff"), (1, "#b2001e")])


def frames(run):
    return sorted(glob.glob(os.path.join(run, "conf.*")))


def tile(path, n, half, size):
    c, _ = read_conf(path, n)
    m = n // 2
    c = c[m - half:m + half, m - half:m + half].T[::-1]
    rgb = (CMAP(np.clip(c, 0, 1))[..., :3] * 255).astype(np.uint8)
    return Image.fromarray(rgb).resize((size, size), Image.LANCZOS)


def main(spec, out, nframes=30, size=260, gap=10, band=58):
    files = [frames(s[0]) for s in spec]
    width = len(spec) * size + (len(spec) - 1) * gap
    imgs = []
    for k in range(nframes):
        f = k / (nframes - 1)
        canvas = Image.new("RGB", (width, size + band), "white")
        for i, ((run, n, half, label), fl) in enumerate(zip(spec, files)):
            canvas.paste(tile(fl[round(f * (len(fl) - 1))], n, half, size), (i * (size + gap), band))
        imgs.append(canvas)
    fig = plt.figure(figsize=(width / 100, band / 100), dpi=100)
    for i, s in enumerate(spec):
        fig.text((i * (size + gap) + size / 2) / width, 0.45, s[3], ha="center", va="center",
                 fontsize=19, fontweight="bold")
    fig.canvas.draw()
    head = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy())
    plt.close(fig)
    for im in imgs:
        im.paste(head, (0, 0))
    pal = imgs[-1].quantize(colors=255, method=Image.Quantize.MEDIANCUT)
    q = [im.quantize(palette=pal, dither=Image.Dither.NONE) for im in imgs]
    q[0].save(out, save_all=True, append_images=q[1:],
              duration=[180] * (len(q) - 1) + [1800], loop=0)


if __name__ == "__main__":
    a = sys.argv[1:]
    out = a[-1]
    spec = [(a[i], int(a[i + 1]), int(a[i + 2]), a[i + 3]) for i in range(0, len(a) - 1, 4)]
    main(spec, out)
