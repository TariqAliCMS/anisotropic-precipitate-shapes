"""Precipitate shape from conf.<step> files (binary: composition then phi, nx*ny doubles each).

R(theta): distance from the precipitate centre to the phi = 0.5 contour, found by
bilinear interpolation along 360 rays (sub-cell accuracy).
A4 = -2 <(R/R0) cos 4 theta>:  > 0  square with faces normal to x and y  (+0.139 = perfect square)
                               < 0  square rotated by 45 deg (diamond),  0 = circle
"""
import glob, os, sys
import numpy as np

def read_conf(path, n):
    d = np.fromfile(path)
    return d[:n * n].reshape(n, n), d[n * n:2 * n * n].reshape(n, n)

def bilinear(f, x, y):
    i, j = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = x - i, y - j
    n = f.shape[0]
    i0, j0, i1, j1 = i % n, j % n, (i + 1) % n, (j + 1) % n
    return (f[i0, j0] * (1 - fx) * (1 - fy) + f[i1, j0] * fx * (1 - fy)
            + f[i0, j1] * (1 - fx) * fy + f[i1, j1] * fx * fy)

def shape(phi, nth=360):
    m = phi > 0.5
    idx = np.argwhere(m)
    cx, cy = idx.mean(0)
    th = np.linspace(0, 2 * np.pi, nth, endpoint=False)
    rmax = 0.5 * phi.shape[0] - 2
    r = np.arange(0, rmax, 0.25)
    X = cx + r[None, :] * np.cos(th)[:, None]
    Y = cy + r[None, :] * np.sin(th)[:, None]
    v = bilinear(phi, X, Y)
    R = np.empty(nth)
    for k in range(nth):
        below = np.where(v[k] < 0.5)[0]
        b = below[0] if len(below) else len(r) - 1
        if b == 0:
            R[k] = 0.0; continue
        v0, v1 = v[k, b - 1], v[k, b]
        R[k] = r[b - 1] + (v0 - 0.5) / (v0 - v1) * (r[b] - r[b - 1])
    R0 = R.mean()
    A4 = -2 * np.mean(R / R0 * np.cos(4 * th))
    return R0, A4, th, R, (cx, cy)

if __name__ == "__main__":
    n = int(sys.argv[1])
    for run in sys.argv[2:]:
        print(f"== {run}")
        for f in sorted(glob.glob(os.path.join(run, "conf.*"))):
            c, p = read_conf(f, n)
            R0, A4, *_ = shape(p)
            print(f"  step {int(f.split('.')[-1]):6d}  R0 = {R0:6.1f} cells  A4 = {A4:+.4f}  mean c = {c.mean():.8f}")
