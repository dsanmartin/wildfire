"""Run a simulation: python src/main.py parameters.ini [-n NAME] [-path DIR] [--device cuda] ..."""
import argparse
import glob
import json
import os
import pickle
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime, timedelta
import numpy as np
import torch
from config import load_config
from setup import build
from model import Model, ENERGY_TERMS


def pick_device(name):
    if name != 'auto':
        return torch.device(name)
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')   # MPS only on request: it has no float64


def with_periodic_ends(a, axes=None):
    """Repeat the first node of every periodic axis at its end. By default all axes but the first
    (the vertical one): (Nz, [Ny-1,] Nx-1) -> (Nz, [Ny,] Nx)."""
    for axis in (range(1, a.ndim) if axes is None else axes):
        a = np.concatenate([a, np.take(a, [0], axis=axis)], axis=axis)
    return a


class Recorder:
    """Collects the output at the saved times (every NT steps): the state, p and the derived fields
    of Model.output_fields.

    2D: the full fields. 3D: three planes of every field: x-z through y = y_slice, x-y at
    z = z_slice, and y-z through the head fire (the most downwind burnt node of the ground row on the
    x-z plane), plus the fuel left in every column, and the full fields of the last output.
    Full-field snapshots at a chosen interval (``[output] full_interval``, both 2D and 3D) are written
    by ``save_full`` to separate files, so memory does not grow with them."""

    def __init__(self, cfg, grid, names):
        self.cfg, self.nd, self.names = cfg, cfg.ndim, names
        self.times, self.frames = [], []
        self.structures = []                     # per-building diagnostics at each output (burning structures)
        if self.nd == 3:
            y_nodes, z_nodes = grid['y'][:-1], grid['z']
            y0 = cfg.y_slice if cfg.y_slice is not None else 0.5 * (cfg.y_min + cfg.y_max)
            self.j = int(np.argmin(np.abs(y_nodes - y0)))
            self.k = int(np.argmin(np.abs(z_nodes - cfg.z_slice)))
            self.x_nodes = grid['x'][:-1]
            self.ix0 = int(np.argmin(np.abs(self.x_nodes - cfg.T0_x_end)))
            self.y_value, self.z_value = float(y_nodes[self.j]), float(z_nodes[self.k])
            self.had_fuel = grid['state'][cfg.ndim + 1][0, self.j] > 0.5     # ground row on the x-z plane

    def add(self, y, p, t, extra):
        """extra: dict of derived fields (same order at every call)."""
        self.times.append(t)
        full = torch.cat([y, p.unsqueeze(0)] + [v.unsqueeze(0) for v in extra.values()])
        if self.nd == 2:
            self.frames.append(full.cpu().numpy())
            return
        nd = self.nd
        Y = y[nd + 1]
        burnt = (Y[0, self.j] < 0.5).cpu().numpy() & self.had_fuel & (self.x_nodes >= self.cfg.T0_x_start)
        ix = int(np.flatnonzero(burnt).max()) if burnt.any() else self.ix0
        self.frames.append({'xz': full[:, :, self.j, :].cpu().numpy(), 'xy': full[:, self.k].cpu().numpy(),
                            'yz': full[:, :, :, ix].cpu().numpy(), 'yz_x': self.x_nodes[ix],
                            'fuel_column': Y.clamp(min=0).sum(0).cpu().numpy()})
        self.last = full.cpu().numpy()

    def arrays(self):
        names = self.names
        if self.nd == 2:
            z = np.stack(self.frames)
            return {name: np.stack([with_periodic_ends(f) for f in z[:, i]]) for i, name in enumerate(names)}
        out = {}
        for plane, axes in (('xz', [1]), ('xy', [0, 1]), ('yz', [1])):
            stack = np.stack([f[plane] for f in self.frames])            # (t, nfields, a, b)
            for i, name in enumerate(names):
                out[f'{plane}_{name}'] = np.stack([with_periodic_ends(s, axes) for s in stack[:, i]])
        out['yz_x'] = np.array([f['yz_x'] for f in self.frames])
        out['fuel_column'] = np.stack([with_periodic_ends(f['fuel_column'], [0, 1]) for f in self.frames])
        for i, name in enumerate(names):
            out['final_' + name] = with_periodic_ends(self.last[i])
        out['y_slice'], out['z_slice'] = self.y_value, self.z_value
        return out


def save_full(cfg, grid, names, y, p, extra, t):
    """Write all fields at time t to NAME/full/t_XXXXX.XXX.npz (precision: [output] full_dtype)."""
    folder = os.path.join(cfg.save_path, 'full')
    os.makedirs(folder, exist_ok=True)
    full = torch.cat([y, p.unsqueeze(0)] + [v.unsqueeze(0) for v in extra.values()]).cpu().numpy()
    data = {name: with_periodic_ends(full[i]).astype(cfg.full_dtype) for i, name in enumerate(names)}
    data['t'], data['x'] = t, grid['x']
    if cfg.ndim == 2:
        data['y'] = grid['z']
    else:
        data['y'], data['z'] = grid['y'], grid['z']
    np.savez(os.path.join(folder, f't_{t:09.3f}.npz'), **data)


def make_runner(model, y, p, say):
    """CUDA-graph runner, or None (with a message) if it cannot be used."""
    from cudagraph import GraphRunner, graph_problems
    problems = graph_problems(model)
    if problems:
        say(f"CUDA graphs disabled: {problems}")
        return None
    try:
        runner = GraphRunner(model, y, p, log=say, error_dir=model.cfg.save_path)
        if runner.emulate:
            say(f"CUDA graphs: emulated on {y.device} (PCG chunks of {runner.chunk} iterations)")
        return runner
    except Exception as e:                                       # fall back to direct execution
        say(f"CUDA graphs disabled: capture failed ({type(e).__name__}: {e})")
        return None


def run(cfg, verbose=True, restart=False):
    device = pick_device(cfg.device)
    dtype = getattr(torch, cfg.dtype)
    if device.type == 'mps' and dtype == torch.float64:
        raise ValueError("the MPS backend has no float64; use --dtype float32 or --device cpu")
    if cfg.model == 'planview':
        from planview import run_planview
        return run_planview(cfg, device, dtype, verbose)
    grid = build(cfg)
    model = Model(cfg, grid, device, dtype)
    nd, Nt, NT, t = cfg.ndim, cfg.Nt, cfg.NT, grid['t']
    os.makedirs(cfg.save_path, exist_ok=True)
    ck_path = os.path.join(cfg.save_path, 'checkpoint.pt')
    if restart and not os.path.exists(ck_path):
        raise FileNotFoundError(f'no checkpoint to restart from: {ck_path}')
    log = open(os.path.join(cfg.save_path, 'log.txt'), 'a' if restart else 'w')

    def say(*lines):
        for line in lines:
            print(line, file=log, flush=True)
            if verbose:
                print(line)

    say(f"Simulation: {cfg.sim_name} ({nd}D), device: {device}, dtype: {cfg.dtype}, Poisson: {model.poisson.method}",
        f"Grid: {'x'.join(str(s) for s in model.shape)} (z, {'y, ' if nd == 3 else ''}x), "
        f"spacings (dx, {'dy, ' if nd == 3 else ''}dz): {model.h}, dt: {model.dt:.3e}, steps: {Nt}")
    if model.k_fuel < model.shape[0]:
        say(f"Fuel slab: rows 0-{model.k_fuel - 1} of {model.shape[0]} "
            f"(z <= {float(model.Zm[model.k_fuel - 1].max()):.2f} m)")
    y = torch.as_tensor(grid['state'], dtype=dtype, device=device)
    if model.has_terrain and not cfg.legacy:
        model.apply_bc(y)
    p = torch.zeros(model.shape, dtype=dtype, device=device)
    names = ['u', 'v', 'T', 'Y'] if nd == 2 else ['u', 'v', 'w', 'T', 'Y']
    if cfg.solid_temperature:
        names += ['Ts', 'W', 'YF', 'YO2']        # solid fuel temperature, moisture, fuel gas, oxygen
    extra = model.output_fields(y)
    names = names + ['p'] + list(extra)
    rec = Recorder(cfg, grid, names)
    unit = 'kJ/m' if nd == 2 else 'kJ'
    munit = 'kg/m' if nd == 2 else 'kg'
    next_full = None
    if restart:                     # continue from checkpoint.pt (written by write_checkpoint)
        ck = torch.load(ck_path, map_location='cpu', weights_only=False)
        dt_ck = ck['loop']['dt_max']
        if abs(model.dt - dt_ck) > 1e-12 * dt_ck:
            raise ValueError(f"(t_max - t_min) / Nt = {model.dt:.6g} s differs from the checkpoint's {dt_ck:.6g} s: "
                             "to extend a run, scale Nt with t_max")
        y = ck['y'].to(device=device, dtype=dtype)
        p = ck['p'].to(device=device, dtype=dtype)
        model.load_checkpoint_state(ck['model'])
        rec.times, rec.frames = ck['rec']['times'], ck['rec']['frames']
        rec.structures = ck['rec'].get('structures', [])
        if 'last' in ck['rec']:
            rec.last = ck['rec']['last']
        energy, mass = ck['energy'], ck['mass']
        next_full = ck['loop']['next_full']
        say("", f"Restarted from {ck_path} at t = {ck['loop']['t_now']:.4f} s (step {ck['loop']['n']}), "
                f"continuing to t_max = {cfg.t_max} s", "")
    else:
        rec.add(y, p, t[0], extra)
        if cfg.full_interval and cfg.full_interval > 0:
            save_full(cfg, grid, names, y, p, extra, t[0])
            next_full = t[0] + cfg.full_interval
        energy = {key: [0.0] for key in ENERGY_TERMS}
        mass = {'total': [float(model.mass_total(y))], 'outflow': [0.0], 'pyrolysis': [0.0], 'residual': [0.0]} \
            if model.mass is not None else {}
    # Time stepping. Fixed step dt_max = (t_max - t_min) / Nt, or adaptive ([numerics] cfl > 0): each step
    # takes the largest dt allowed by the CFL target and the diffusion limit, at most dt_max, and steps
    # are shortened to land exactly on the output times, which stay every NT * dt_max seconds.
    dt_max = model.dt
    if restart:                     # the checkpoint's exact value (t_max / Nt of another file can differ by an ulp)
        dt_max = dt_ck
    out_dt = NT * dt_max
    t_end = t[-1]
    t_now, n, steps_since = t[0], 0, 0
    next_out = t[0] + out_dt
    if restart:
        t_now, n, next_out = ck['loop']['t_now'], ck['loop']['n'], ck['loop']['next_out']
        del ck
    n_here = 0                                                   # steps taken in this process
    dt_min_seen, dt_max_seen = np.inf, 0.0
    runner = None
    use_graph = cfg.cuda_graph == 'on' or (cfg.cuda_graph == 'auto' and device.type == 'cuda')
    start = last = time.perf_counter()
    with torch.no_grad():
        while t_now < t_end - 1e-9 * out_dt:
            # dt_stable: the step the stability limits allow; the last step before an output is shortened to land
            # on it, which is not a limit of the flow, so the log reports dt_stable (min/max since the last output)
            dt_stable = model.stable_dt(y, dt_max) if cfg.cfl > 0 else dt_max
            dt = min(dt_stable, next_out - t_now, t_end - t_now)
            model.set_dt(dt)
            model.set_time(t_now)
            dt_min_seen, dt_max_seen = min(dt_min_seen, dt_stable), max(dt_max_seen, dt_stable)
            if runner is None and use_graph and n_here == 3:     # capture after a few direct steps
                runner = make_runner(model, y, p, say)
            if runner is not None:
                y, p = runner.step()
            else:
                y, p = model.step(t_now, y, p)
            t_now += dt
            n += 1
            n_here += 1
            steps_since += 1
            if next_full is not None and t_now >= next_full - 0.5 * dt:
                save_full(cfg, grid, names, y, p, model.output_fields(y), t_now)
                next_full += cfg.full_interval
            if t_now >= next_out - 1e-9 * out_dt or t_now >= t_end - 1e-9 * out_dt:
                next_out += out_dt
                model.update_diagnostics()
                cfl, T_min, T_max, Y_min, Y_max = model.diagnostics(y)     # also synchronises the device
                now = time.perf_counter()
                say(f"Time step: {n:6d}, Simulation time: {t_now:.4f} s",
                    f"CFL: {cfl * dt_stable / dt:.6f}, dt: {dt_stable:.3e} s" + (f" (since last output: min {dt_min_seen:.3e}, max {dt_max_seen:.3e})"
                                                        if cfg.cfl > 0 else ""),
                    f"Gas temperature: Min = {T_min:.2f} K, Max {T_max:.2f} K",
                    f"Fuel: Min = {Y_min:.2f}, Max {Y_max:.2f}",
                    *([f"Fuel temperature (nodes with fuel): Min = {s[0]:.2f} K, Max {s[1]:.2f} K"]
                      if (s := model.solid_diagnostics(y) if cfg.solid_temperature else None) else []),
                    *([f"Heat release rate: {fd[0] / 1e6:.3f} {'MW/m' if nd == 2 else 'MW'}, "
                       f"HRR-weighted gas temperature: {fd[1]:.1f} K"] if (fd := model.flame_diagnostics(y)) else []),
                    *([f"Max discrete divergence error (face fluxes): {model.max_divergence:.3e} 1/s"]
                      if cfg.projection == 'face' else []),
                    *([f"Max divergence error next to buildings: {model.wall_divergence:.3e} 1/s"]
                      if getattr(model, 'has_solids', False) else []),
                    f"Pressure iterations: {model.pressure_iterations}, "
                    f"mean step time: {(now - last) / steps_since:.6f} s"
                    + (f", GPU memory peak {torch.cuda.max_memory_allocated(device) / 2**30:.1f} GiB"
                       if device.type == 'cuda' else ""))
                last, steps_since = now, 0
                dt_min_seen, dt_max_seen = np.inf, 0.0
                E = {key: float(v) / 1e3 for key, v in model.energy.items()}
                dE = {key: E[key] - energy[key][-1] for key in E}
                ratio = lambda key, d: f"{100 * d[key] / d['combustion']:.1f}%" if d['combustion'] > 0 else "n/a"
                say(f"Energy since start [{unit}]: combustion {E['combustion']:.4g}, fuel overshoot {E['fuel_overshoot']:.4g} "
                    f"({ratio('fuel_overshoot', E)}), clip low {E['clip_low']:.4g} ({ratio('clip_low', E)}), "
                    f"clip high {E['clip_high']:.4g} ({ratio('clip_high', E)})",
                    f"Energy since last output: clip low {ratio('clip_low', dE)}, fuel overshoot {ratio('fuel_overshoot', dE)} "
                    f"of combustion")
                for key in E:
                    energy[key].append(E[key])
                if model.mass is not None:
                    M = {'total': float(model.mass_total(y)), 'outflow': float(model.mass['outflow']),
                         'pyrolysis': float(model.mass['pyrolysis'])}
                    M['residual'] = (M['total'] - mass['total'][0]) - (M['pyrolysis'] - M['outflow'])
                    dM = {key: M[key] - mass[key][-1] for key in M}
                    share = lambda r, out: f"{100 * r / out:.2f}%" if abs(out) > 1e-9 * mass['total'][0] else "n/a"
                    say(f"Mass since start [{munit}]: change {M['total'] - mass['total'][0]:.4g}, outflow {M['outflow']:.4g}, "
                        f"{'pyrolysis + burner' if model.burner is not None else 'pyrolysis'} {M['pyrolysis']:.4g}, "
                        f"residual {M['residual']:.3g} "
                        f"({share(M['residual'], M['outflow'])} of the outflow, "
                        f"{100 * abs(M['residual']) / mass['total'][0]:.1e}% of the initial mass)",
                        f"Mass since last output: residual {share(dM['residual'], dM['outflow'])} of the outflow")
                    for key in M:
                        mass[key].append(M[key])
                if cfg.solid_temperature or 'Y' in names:
                    x_head, burnt = model.head_fire(y)
                    say(f"Head fire: x = {x_head:.1f} m, burnt {'area' if nd == 3 else 'length'} of the ground row "
                        f"{burnt:.4g} {'m^2' if nd == 3 else 'm'}")
                if cfg.cfl > 0:                                   # where the CFL rate peaks, per direction
                    say("CFL peaks [1/s]: " + "; ".join(
                        f"|u_{name}|/d{name} {rate:.0f} at ({', '.join(f'{c:.1f}' for c in xyz)}) m, u_{name} = {u:+.1f} m/s"
                        for name, rate, xyz, u in model.cfl_hotspots(y)))
                if model.struct is not None:                      # burning structures, one line per building
                    sd = model.structure_diagnostics(y)
                    rec.structures.append(sd)
                    for b, name in enumerate(model.struct.names):
                        t_ign = sd['t_ignition'][b]
                        say(f"Structure {name}: surface T mean {sd['T_s_mean'][b]:.0f} K, max {sd['T_s_max'][b]:.0f} K, "
                            f"burning {100 * sd['burning_fraction'][b]:.0f}% of {sd['area'][b]:.0f} "
                            f"{'m^2' if nd == 3 else 'm'}"
                            + (f" (first at {t_ign:.1f} s)" if np.isfinite(t_ign) else "")
                            + f", fuel release {sd['release_hrr'][b] / 1e6:.3f} MW, gas HRR around it "
                            f"{sd['gas_hrr'][b] / 1e6:.3f} MW, gauge heat flux {sd['gauge_heat_flux'][b] / 1e6:.3f} MW")
                say("")
                if not np.isfinite(T_max):
                    say("Non-finite temperature: stopping")
                    break
                rec.add(y, p, t_now, model.output_fields(y))
                if cfg.save_every > 0 and len(rec.times) % cfg.save_every == 0:   # partial data.npz
                    write_data(cfg, grid, rec, energy, mass)
                if cfg.checkpoint_every > 0 and len(rec.times) % cfg.checkpoint_every == 0:
                    write_checkpoint(cfg, model, y, p, rec, energy, mass,
                                     dict(t_now=t_now, n=n, next_out=next_out, next_full=next_full, dt_max=dt_max))
    elapsed = time.perf_counter() - start
    # Steps of this process (after a restart n also counts the steps before it, which this process did not take)
    say(f"\nSolver time: {timedelta(seconds=round(elapsed))} ({elapsed / max(n_here, 1) * 1e3:.2f} ms per step, "
        f"{n_here} steps" + (f"; {n} steps since t = {t[0]:g} s" if n != n_here else "") + ")\n")
    if cfg.checkpoint_every >= 0:                                 # restart point at the end of the run
        write_checkpoint(cfg, model, y, p, rec, energy, mass,
                         dict(t_now=t_now, n=n, next_out=next_out, next_full=next_full, dt_max=dt_max))
    log.close()

    data = write_data(cfg, grid, rec, energy, mass)
    parameters = cfg.to_dict()
    parameters.update(x=grid['x'], y=data['y'], t=grid['t'], dt=model.dt,
                      cut_nodes=np.where(grid['cut']), dead_nodes=np.where(grid['dead']))
    with open(os.path.join(cfg.save_path, 'parameters.pkl'), 'wb') as f:
        pickle.dump(parameters, f)
    return data, elapsed


def write_checkpoint(cfg, model, y, p, rec, energy, mass, loop):
    """Write checkpoint.pt: everything needed to continue the run exactly (main.py --restart): the state,
    the pressure, the model buffers carried between steps, the outputs recorded so far, the budgets and the
    loop counters. Written to a temporary file and renamed."""
    path = os.path.join(cfg.save_path, 'checkpoint.pt')
    ck = {'y': y.detach().cpu().clone(), 'p': p.detach().cpu().clone(), 'model': model.checkpoint_state(),
          'rec': {'times': list(rec.times), 'frames': list(rec.frames), 'structures': list(rec.structures)},
          'energy': energy, 'mass': mass,
          'loop': loop}
    if hasattr(rec, 'last'):
        ck['rec']['last'] = rec.last
    torch.save(ck, path + '.partial')
    os.replace(path + '.partial', path)


def write_data(cfg, grid, rec, energy, mass):
    """Write data.npz with everything recorded so far (called at the end of the run and, with
    [output] save_every, during it). Written to a temporary file and renamed, so an interrupted
    write never leaves a broken data.npz. Returns the dict of arrays."""
    data = rec.arrays()
    data['x'], data['t'] = grid['x'], np.array(rec.times)
    if grid['solid'].any():
        data['solid'] = with_periodic_ends(grid['solid'])
    if rec.structures:                      # burning structures: S_<quantity>, shape (outputs, buildings)
        n_s = min(len(rec.structures), len(rec.times))
        for key in rec.structures[0]:
            data['S_' + key] = np.stack([d[key] for d in rec.structures[:n_s]])
        data['S_t'] = np.array(rec.times[len(rec.times) - n_s:])
    n_saved = len(rec.times)
    for key, values in energy.items():      # cumulative, in J (per metre in 2D), at the saved times
        data['E_' + key] = np.array(values[:n_saved]) * 1e3
    for key, values in mass.items():        # kg (per metre in 2D): mass in the domain, cumulative fluxes
        data['M_' + key] = np.array(values[:n_saved])
    if cfg.ndim == 2:
        data['y'] = grid['z']                                        # the vertical axis is called y in 2D
    else:
        data['y'], data['z'] = grid['y'], grid['z']
    path = os.path.join(cfg.save_path, 'data.npz')
    tmp = path + '.partial'
    with open(tmp, 'wb') as f:
        np.savez(f, **data)
    os.replace(tmp, path)
    return data


def save_provenance(cfg, parameters_file, device, subdir=None):
    """Store what is needed to reproduce the run: the parameter file as given, all resolved
    parameters, the code that ran (src/*.py, which also covers uncommitted changes) and the git
    and library versions."""
    out = cfg.save_path if subdir is None else os.path.join(cfg.save_path, subdir)
    os.makedirs(out, exist_ok=True)
    shutil.copyfile(parameters_file, os.path.join(out, 'input.ini'))
    with open(os.path.join(out, 'config.json'), 'w') as f:
        json.dump(cfg.to_dict(), f, indent=2)
    src = os.path.dirname(os.path.abspath(__file__))
    code_dir = os.path.join(out, 'code')
    os.makedirs(code_dir, exist_ok=True)
    for path in glob.glob(os.path.join(src, '*.py')):
        shutil.copy2(path, code_dir)

    def git(*args):
        try:
            return subprocess.run(['git', *args], cwd=src, capture_output=True, text=True, timeout=10).stdout.rstrip()
        except Exception:
            return None
    status = git('status', '--porcelain', '--', '.')
    info = {
        'date': datetime.now().isoformat(timespec='seconds'),
        'command': ' '.join(sys.argv),
        'parameters_file': os.path.abspath(parameters_file),
        'git_branch': git('rev-parse', '--abbrev-ref', 'HEAD'),
        'git_commit': git('rev-parse', 'HEAD'),
        'git_uncommitted_changes_in_src': bool(status) if status is not None else None,
        'git_status_src': status.splitlines() if status else [],
        'python': platform.python_version(), 'torch': torch.__version__, 'numpy': np.__version__,
        'device': str(device),
        'gpu': torch.cuda.get_device_name(device) if torch.device(device).type == 'cuda' else None,
        'host': platform.node(),
    }
    with open(os.path.join(out, 'run_info.json'), 'w') as f:
        json.dump(info, f, indent=2)


def main():
    ap = argparse.ArgumentParser(description='Coupled wildfire-atmosphere simulation (PyTorch)')
    ap.add_argument('parameters_file')
    ap.add_argument('-n', '--name', default=datetime.now().strftime('%Y%m%d%H%M%S'))
    ap.add_argument('-path', '--save-path', default=None)
    ap.add_argument('--device', default=None, help='auto (cuda if available, else cpu), cpu, cuda, cuda:1, mps')
    ap.add_argument('--dtype', default=None, choices=['float64', 'float32'])
    ap.add_argument('--poisson', default=None, choices=['auto', 'thomas', 'eig'])
    ap.add_argument('--legacy', action='store_true', default=None,
                    help='reproduce the original src_legacy/ code, defects included (see src/README.md)')
    ap.add_argument('--threads', type=int, default=None, help='CPU threads')
    ap.add_argument('--cuda-graph', dest='cuda_graph', action='store_const', const='on', default=None,
                    help='replay each time step as CUDA graphs (default: auto, on with CUDA; emulated on CPU)')
    ap.add_argument('--no-cuda-graph', dest='cuda_graph', action='store_const', const='off',
                    help='run every step directly, without CUDA graphs')
    ap.add_argument('--restart', action='store_true',
                    help='continue the run in the output folder from its checkpoint.pt (keep t_max / Nt; a larger '
                         't_max extends the run)')
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    save_path = args.save_path or f'./data/output/{args.name}/'
    cfg = load_config(args.parameters_file, sim_name=args.name, save_path=save_path, device=args.device,
                      dtype=args.dtype, poisson=args.poisson, legacy=args.legacy, cuda_graph=args.cuda_graph)
    save_provenance(cfg, args.parameters_file, pick_device(cfg.device),
                    subdir=datetime.now().strftime('restart_%Y%m%d%H%M%S') if args.restart else None)
    run(cfg, restart=args.restart)
    print("Simulation name:", cfg.sim_name)


if __name__ == '__main__':
    main()
