"""Compare the flow around the head fire of 2D runs at the same head position.

    python scripts/compare_fronts_2d.py data/output/res2d_dx0.5_fixed data/output/res2d_dx0.25_fixed --head 100

For each run it takes the first output at which the head fire (most downwind ground node where half of the
fuel is gone) has reached --head and shows, around the head (x - x_head in --window, height up to --zmax):
  - the gas temperature with the velocity vectors;
  - the horizontal wind u at --zline (default 1 m) against x - x_head: the indraft ahead of the head is the drop
    of u below its ambient value (u of the first output at the same height, far upstream);
  - the vertical velocity w at the same height;
  - the vertical profile of u 5 m ahead of the head.
It prints, per run: the time, the head speed (from the positions 5 s before and after), the wind 0-10 m ahead of
the head at --zline against the ambient wind, the position and height of the flame (heat-release-weighted
centroid relative to the head) and the flame height (90% of the heat release below it). Writes
<first run>/figures/fronts_<head>m.png (or --out).
"""
import argparse
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def head_positions(d):
    Y = d['Y'][:, 0, :]                                   # ground row, (t, x)
    had = Y[0] > 0.5
    burnt = (Y < 0.5) & had
    x = d['x']
    return np.array([x[b].max() if b.any() else np.nan for b in burnt])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='+')
    ap.add_argument('--head', type=float, default=100.0, help='head-fire position to compare at (m)')
    ap.add_argument('--window', type=float, nargs=2, default=(-40.0, 30.0), help='x - x_head range (m)')
    ap.add_argument('--zmax', type=float, default=15.0)
    ap.add_argument('--zline', type=float, default=1.0, help='height of the wind lines (m)')
    ap.add_argument('--out')
    args = ap.parse_args()

    n = len(args.runs)
    fig = plt.figure(figsize=(13, 3.0 * n + 3.4), constrained_layout=True)
    gs = fig.add_gridspec(n + 1, 3)
    ax_u, ax_w, ax_p = fig.add_subplot(gs[n, 0]), fig.add_subplot(gs[n, 1]), fig.add_subplot(gs[n, 2])
    print(f"head fire at {args.head:.0f} m, wind at z = {args.zline} m")
    print(f"{'run':24s} {'t [s]':>6} {'speed [m/s]':>11} {'u ahead':>8} {'u amb.':>7} {'flame x-xh':>10} {'flame z':>8} {'flame h90':>9}")
    for r, run in enumerate(args.runs):
        d = np.load(os.path.join(run, 'data.npz'))
        x, z, t = d['x'], d['y'], d['t']
        xh_all = head_positions(d)
        ok = np.flatnonzero(np.isfinite(xh_all) & (xh_all >= args.head))
        name = os.path.basename(os.path.normpath(run))
        if ok.size == 0:
            print(f"{name:24s} head never reaches {args.head} m")
            continue
        k = ok[0]
        xh = xh_all[k]
        dt5 = int(round(5.0 / (t[1] - t[0])))
        i0, i1 = max(k - dt5, 0), min(k + dt5, len(t) - 1)
        speed = (xh_all[i1] - xh_all[i0]) / (t[i1] - t[i0])
        X = x - xh
        sel = (X >= args.window[0]) & (X <= args.window[1])
        zs = z <= args.zmax
        T, U, W, H = d['T'][k], d['u'][k], d['v'][k], d['HRR'][k]
        kz = int(np.argmin(abs(z - args.zline)))
        ahead = (X >= 0) & (X <= 10)
        u_amb = float(np.median(d['u'][0, kz]))                     # initial wind at that height
        u_ahead = float(U[kz, ahead].mean())
        Hw = H[:, sel] * zs[:, None]
        tot = Hw.sum()
        if tot > 0:
            fx = float((Hw * X[sel][None, :]).sum() / tot)
            fz = float((Hw * z[:, None]).sum() / tot)
            cum = np.cumsum(Hw.sum(axis=1)) / tot
            h90 = float(z[np.searchsorted(cum, 0.9)])
        else:
            fx = fz = h90 = np.nan
        print(f"{name:24s} {t[k]:6.0f} {speed:11.2f} {u_ahead:8.2f} {u_amb:7.2f} {fx:10.1f} {fz:8.2f} {h90:9.2f}")
        ax = fig.add_subplot(gs[r, :])
        m = ax.pcolormesh(X[sel], z[zs], T[np.ix_(zs, sel)], cmap='inferno', vmin=300, vmax=1400, shading='auto')
        sx = max(1, int(round(1.5 / (x[1] - x[0]))))
        zq = np.arange(0.25, args.zmax, 1.0)
        iz = [int(np.argmin(abs(z - zz))) for zz in zq]
        ix = np.flatnonzero(sel)[::sx]
        ax.quiver(X[ix], z[iz], U[np.ix_(iz, ix)], W[np.ix_(iz, ix)], color='w', scale=300, width=0.0015, alpha=0.8)
        ax.axvline(0, color='c', lw=0.8, ls='--')
        ax.set(xlim=args.window, ylim=(0, args.zmax), ylabel='z [m]',
               title=f"{name}: t = {t[k]:.0f} s, head at {xh:.1f} m, speed {speed:.2f} m/s")
        ax.set_aspect('equal')
        fig.colorbar(m, ax=ax, label='T [K]', shrink=0.8)
        ax_u.plot(X[sel], U[kz, sel], label=name)
        ax_w.plot(X[sel], W[kz, sel], label=name)
        ia = int(np.argmin(abs(X - 5.0)))
        ax_p.plot(U[zs, ia], z[zs], label=name)
    ax_u.axhline(u_amb, color='k', lw=0.8, ls=':')
    ax_u.set(xlabel='x - x_head [m]', ylabel=f'u at z = {args.zline} m [m/s]', title='horizontal wind (dotted: ambient)')
    ax_w.set(xlabel='x - x_head [m]', ylabel=f'w at z = {args.zline} m [m/s]', title='vertical velocity')
    ax_p.set(xlabel='u [m/s]', ylabel='z [m]', title='wind profile 5 m ahead of the head')
    for a in (ax_u, ax_w, ax_p):
        a.grid(alpha=0.3)
        a.axvline(0, color='c', lw=0.8, ls='--') if a is not ax_p else None
    ax_u.legend(fontsize=7)
    out = args.out or os.path.join(args.runs[0], 'figures', f'fronts_{args.head:.0f}m.png')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=120)
    print('wrote', out)


if __name__ == '__main__':
    main()
