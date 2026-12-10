"""Animation of a 3D grass-fire run for the README: plan view and a side view that follows the head fire.

    python scripts/make_readme_gif.py data/output/f19_3d_v2_h05 --case F19 \
           --out examples/simulations/3D/f19_3d.gif

Top: gas temperature at the x-y plane of the run (about 1 m), the burnt area (half of the fuel column gone,
white contour) and the measured perimeters (dashed, from their time on). Bottom: x-z plane over the same x
range, heights stretched by --zscale, with wind arrows. Frames every --every outputs from
--t0 on; GIF written with Pillow.
"""
import argparse
import csv
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')


def perimeters(case):
    path = os.path.join(ROOT, 'validation', 'csiro', f'{case}_perimeters.csv')
    if not case or not os.path.exists(path):
        return {}
    out = {}
    with open(path) as f:
        for row in csv.reader(f):
            if not row or row[0].startswith('#') or not row[0].strip()[0].isdigit():
                continue
            t, x, y = map(float, row[:3])
            out.setdefault(t, []).append((x, y))
    return {t: np.array(p) for t, p in out.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('sim_dir')
    ap.add_argument('--case', default='', help='F19 or C064: draw the measured perimeters')
    ap.add_argument('--out', required=True)
    ap.add_argument('--xlim', type=float, nargs=2, default=(-10, 215))
    ap.add_argument('--ylim', type=float, nargs=2, default=(-110, 110))
    ap.add_argument('--zmax', type=float, default=20)
    ap.add_argument('--zscale', type=float, default=3, help='vertical exaggeration of the side view')
    ap.add_argument('--arrow_dx', type=float, default=8, help='side view: arrow spacing in x [m]')
    ap.add_argument('--t0', type=float, default=4)
    ap.add_argument('--t1', type=float, default=None)
    ap.add_argument('--every', type=int, default=1)
    ap.add_argument('--fps', type=int, default=10)
    ap.add_argument('--vmax', type=float, default=1300)
    ap.add_argument('--dpi', type=int, default=80)
    ap.add_argument('--stride', type=int, default=1, help='plan view: plot every n-th node (smaller file)')
    args = ap.parse_args()

    d = np.load(os.path.join(args.sim_dir, 'data.npz'))
    t, x, y, z = d['t'], d['x'], d['y'], d['z']
    s = args.stride
    T_xy = d['xy_T'][:, ::s, ::s]
    col = d['fuel_column']
    frac = col / np.where(col[0] > 0, col[0], np.nan)
    frac = frac[:, ::s, ::s]
    xs, ys = x[::s], y[::s]
    T_xz, u_xz, w_xz = d['xz_T'], d['xz_u'], d['xz_w']
    j = int(np.argmin(np.abs(y - float(d['y_slice']))))
    burnt_line = frac[:, int(np.argmin(np.abs(ys - float(d['y_slice'])))), :] < 0.5
    head = np.array([xs[b].max() if b.any() else np.nan for b in burnt_line])
    per = perimeters(args.case)

    t1 = args.t1 if args.t1 is not None else t[-1]
    frames = [n for n in range(0, len(t), args.every) if args.t0 <= t[n] <= t1 + 1e-9]
    kz = int(np.searchsorted(z, args.zmax)) + 1

    side_h = args.zmax * args.zscale / (args.ylim[1] - args.ylim[0])
    fig = plt.figure(figsize=(8, 7.2 + 6.2 * side_h))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, side_h], width_ratios=[1, 0.025], hspace=0.22, wspace=0.04)
    ax1, ax2, cax = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[:, 1])
    kw = dict(cmap='inferno', vmin=300, vmax=args.vmax, shading='auto', rasterized=True)
    im1 = ax1.pcolormesh(xs, ys, T_xy[frames[0]], **kw)
    ax1.set(xlim=args.xlim, ylim=args.ylim, aspect='equal', xlabel='x [m]', ylabel='y [m]')
    ax1.plot([0, 200, 200, 0, 0], [-100, -100, 100, 100, -100], color='0.6', lw=0.6, ls=':')
    im2 = ax2.pcolormesh(x, z[:kz], T_xz[frames[0], :kz], **kw)
    ax2.set(xlim=args.xlim, ylim=(0, args.zmax), aspect=args.zscale, xlabel='x [m]', ylabel='z [m]')
    ax2.plot([0, 200], [0, 0], color='limegreen', lw=3, solid_capstyle='butt')   # the grass plot
    fig.colorbar(im1, cax=cax, label='gas temperature [K]')
    title = fig.suptitle('')
    zq = np.linspace(1, args.zmax - 1.5, 6)
    kq = [int(np.argmin(np.abs(z - v))) for v in zq]
    ii = [int(np.argmin(np.abs(x - v))) for v in np.arange(args.xlim[0] + 4, args.xlim[1], args.arrow_dx)]
    dyn = []

    def draw(n):
        for a in dyn:
            a.remove()
        dyn.clear()
        im1.set_array(T_xy[n].ravel())
        im2.set_array(T_xz[n, :kz].ravel())
        if np.nanmin(frac[n]) < 0.5:
            cs = ax1.contour(xs, ys, np.nan_to_num(frac[n], nan=1.0), levels=[0.5], colors='white', linewidths=0.9)
            dyn.append(cs)
        for tp, p in per.items():
            if t[n] >= tp:
                dyn.extend(ax1.plot(p[:, 0], p[:, 1], '--o', color='cyan', ms=2, lw=1))
                if t[n] < tp + 3:
                    dyn.append(ax1.text(p[:, 0].max() + 2, 0, f'measured, {tp:g} s', color='cyan', fontsize=8))
        xh = head[n] if np.isfinite(head[n]) else 0.0
        dyn.append(ax2.quiver(x[ii], z[kq], u_xz[n][np.ix_(kq, ii)], w_xz[n][np.ix_(kq, ii)] * args.zscale,
                              color='white', alpha=0.6, scale=400, width=0.002))
        dyn.append(ax1.axhline(float(d['y_slice']), color='white', lw=0.4, ls='--', alpha=0.5))
        ax1.set_title(f'plan view at z = {float(d["z_slice"]):.1f} m; white: half of the fuel burned; '
                      f'cyan: measured perimeters', fontsize=9)
        ax2.set_title(f'side view at y = {float(d["y_slice"]):g} m (dashed line above), heights x{args.zscale:g}; '
                      f'arrows: wind; green: grass plot', fontsize=9)
        title.set_text(f'{args.case + ": " if args.case else ""}t = {t[n]:5.0f} s, head fire at x = {xh:.0f} m')
        return []

    anim = FuncAnimation(fig, draw, frames=frames, blit=False)
    anim.save(args.out, writer=PillowWriter(fps=args.fps), dpi=args.dpi)
    print(f'wrote {args.out}: {len(frames)} frames, {os.path.getsize(args.out) / 1e6:.1f} MB')


if __name__ == '__main__':
    main()
