#!/bin/bash
# 3D run of the CSIRO F19 grass fire with the FDS Case_F19 setup (burner lit along the line at 1.56 m/s).
#
#   bash scripts/f19_3d.sh write    # only write the parameter files
#   bash scripts/f19_3d.sh smoke    # 3 s test: speed, GPU memory, CUDA graphs, budgets (a few minutes)
#   bash scripts/f19_3d.sh full     # 140 s run in the background (several hours)
#   bash scripts/f19_3d.sh sz_smoke # stretched vertical grid, exact fuel load (below)
#   bash scripts/f19_3d.sh sz_full
#   bash scripts/f19_3d.sh ux_full  # uniform grid, exact fuel load: the reference for sz_full
#   bash scripts/f19_3d.sh h05_smoke  # stretched grid with 0.5 m horizontal cells, as FDS (below)
#   bash scripts/f19_3d.sh h05_full
#   bash scripts/f19_3d.sh sponge_test  # four sponge-zone variants at 1.25 m, 70 s, in parallel (below)
#   bash scripts/f19_3d.sh vgrid_test   # three vertical-grid / domain-top variants at 1.25 m, 70 s (below)
#   bash scripts/f19_3d.sh v2_full       # current setup at 1.25 m, 180 s (below; about 0.6 h)
#   bash scripts/f19_3d.sh v2_h05_smoke  # the same with 0.5 m horizontal cells: 3 s check
#   bash scripts/f19_3d.sh v2_h05_full   # 180 s (about 15-18 h)
#
# Grid: x -60..260 m, y -180..180 m, z 0..20 m; 256 x 288 x 160 cells of 1.25 x 1.25 x 0.125 m (11.8 M cells,
# about 4 cells across the 0.49 m fuel bed). Grass plot x = 0-200 m, y = -100..100 m as in FDS; periodic in x
# and y. The wind is driven by a sponge zone at x = -60..-20 m (velocity relaxed to the initial profile, T and
# the species to ambient), so air leaving downstream re-enters as ambient air and the fire itself is not
# forced; the plot covers 56% of the width (the periodic images of the fire are 160 m apart).
# Fuel: FDS Arrhenius pyrolysis (A = 1040 1/s, E = 61 kJ/mol: T_act = 7342 K, no threshold) and the FDS
# fuel heat capacity ramp (1100 -> 2000 J/(kg K) from 0 to 200 C); in 2D these halved the spread rate
# (4.8 -> 2.3 m/s, scripts/calibrate_f19_pyro.sh).
# Speed: float32 (--dtype float32, pressure solver tolerance 1e-6) and radiation angle increment 4 (each
# update solves a quarter of the directions): about 3 times faster than float64 with the full radiation
# (profile: 870 -> ~290 ms per step, memory 17 -> 9 GiB). In 2D both left the front position (within 1 m)
# and the heat released (0.4%) unchanged; float32 conserves mass to ~1e-5 of the domain mass.
# Adaptive time step (CFL 0.4, at most 5 ms). Case: H_C = 13.1 MJ/kg (FDS
# gas-phase equivalent), kappa_gas = 0.1 1/m, ambient 34 C, F19 wind (4.9 m/s at 2 m, L = -500 m), grid-based
# filter width ((dx dy dz)^(1/3) = 0.58 m; a fixed 0.30 m would be far below the horizontal spacing).
# Output: planes every 1 s (x-z at y = 10 m, x-y at z = 1 m, y-z through the head fire), full fields every 20 s.
# The side view is off the center line: the setup is symmetric in y and the front has a narrow notch at y = 0.
# Output in data/output/f19_3d_sponge (the earlier run without sponge, 240 m wide, is data/output/f19_3d).
# Stretched vertical grid (f19_3d_sz): 57 rows instead of 161, cell heights growing by 4% per row from 0.13 m
# at the ground (4 nodes in the fuel bed, as on the uniform grid) to at most 0.5 m (0.17 m at 1 m, 0.21 m at
# 2 m, 0.33 m at 5 m, 0.5 m above 9.5 m); filter width and mixing time follow the local cell height.
# Both grid-comparison runs (f19_3d_sz, f19_3d_ux) use [fuel] fill = exact, so that both hold the 0.49 m bed
# (with fill = nodes the uniform grid holds 0.4375 m and the stretched one 0.475 m).
# The sz, ux and h05 runs simulate 180 s, the T_END of the FDS case, so their wall-clock times compare directly with
# FDS. A run finished at 140 s (earlier version of this script) is extended with its restart checkpoint:
#   python src/main.py data/input/3D/f19/f19_3d_sz.ini -n f19_3d_sz --device cuda --dtype float32 --restart
# (same dt_max: 180 s / 36000 = 140 s / 28000 = 5 ms); its wall-clock time is then the sum of both parts.
# 0.5 m horizontal cells (f19_3d_h05): the stretched case with dx = dy = 0.5 m, the horizontal resolution of the
# FDS run (0.5 m cubes), for a comparison at equal horizontal resolution and as a horizontal grid test. Same
# domain and sponge zone as the 1.25 m runs, so only the horizontal resolution changes: 640 x 720 x 57 = 26.3 M
# cells, about 16 GiB of GPU memory in float32 (20.5 M cells took 12.6 GiB with CUDA graphs). Full fields every
# 40 s (about 1.5 GB each), restart checkpoints every 10 s. About 1 s per step on the RTX 4090: 10-17 h for 180 s. The filter width is grid-based, so it
# shrinks with the cells ((0.5 x 0.5 x dz)^(1/3) = 0.32 m at the ground instead of 0.59 m), as in FDS.
# Sponge test (f19_sp_*): at 0.5 m the time step (1.9 ms on average instead of 5 ms) is limited by the flow near the
# downwind end of the domain (x = 200-260 m), where the plume is drawn into the sponge zone and contracts as it is
# cooled (up to 30 m/s horizontally and 28 m/s vertically, 1-3 m above the ground). Four variants of the stretched
# 1.25 m case, 70 s each: base (zone x = -60..-20 m, relaxation time 1 s); tau3 (relaxation time 3 s); wide (zone
# -60..-10 m, 2 s); long (domain extended downwind to x = 320 m, base zone). The log line 'CFL peaks' gives where and
# how large |u|/dx, |v|/dy and |w|/dz are; the head-fire positions must stay those of base (the inflow must stay clean).
# Result: the four variants are the same (head 96-98 m at 70 s, CFL peaks within a few percent): the sponge zone is
# not the limit. The largest term is |w|/dz = 25-42 1/s in the plume 3-5 m above the ground (w 6-9 m/s in cells of
# 0.24-0.33 m) and in downdrafts of 11-18 m/s at x = 180-190 m, some at the 20 m top.
# Vertical-grid test (f19_vg_*), against f19_sp_base (57 rows growing by 4%, top at 20 m): fast (49 rows growing by
# 8.5% from 0.13 m, 4 rows in the bed as before; 0.21 m at 1 m, 0.30 m at 2 m, 0.5 m from 4.5 m up), tall (the base
# grid with the top at 40 m: 97 rows, the same nodes below 20 m), fast_tall (the fast grid to 40 m: 89 rows). The
# fast grid should lower |w|/dz in the plume by about a third (a larger step at 0.5 m); the head-fire positions show
# whether the coarser flame region changes the fire, and tall whether the 20 m top does.
# Result (70 s): fast lowers the largest |w|/dz from 25-41 to 17-25 1/s with the same fire (head 98.8 vs 97.5 m,
# 1.74 vs 1.70 m/s); a 40 m top makes the fire 6-8% faster (head 105-109 m) and removes the downdrafts at the top.
# Current setup (f19_3d_v2, f19_3d_v2_h05), from the tests above: the fast vertical grid (49 rows growing by 8.5%),
# a fixed filter width of 0.59 m ([turbulence] filter_width; with the grid-based width the head slows strongly
# under horizontal refinement, scripts/resolution_2d.sh), the 20 m top of the FDS case (a 40 m top would make the
# fire 6-8% faster, but does not fit in the GPU at 0.5 m), exact fuel load, 180 s. 1.25 m: 256 x 288 x 49 = 3.6 M
# cells; 0.5 m: 640 x 720 x 49 = 22.6 M cells (about 14 GiB), full fields every 40 s, checkpoints every 10 s.
# Result (180 s; CSIRO head 71 / 110 / 191.5 m at 56 / 86 / 121 s): 1.25 m 67.5 / 121.3 / 187.5 m, 191.5 m at
# 123 s, 0.64 h (64 ms per step, 36,173 steps); 0.5 m 71.0 / 115.5 / 173.0 m, 191.5 m at 134 s, 17.0 h (0.87 s per
# step, 70,037 steps, mean dt 2.6 ms). The two resolutions agree to about 90 s; FDS at 0.5 m: 64 / 111 / 166 m,
# 13.5 h on 24 cores. Flanks reach only y = +-87 m (ends of the ignition line) against 93-102 m measured.
# Compare with: python src/firefront.py data/output/f19_3d_sponge data/output/f19_3d --obs data/input/f19_front_fds.csv
set -e
cd "$(dirname "$0")/.."
mkdir -p logs                                  # console output of the runs: logs/<name>.out
mode=${1:-smoke}
dir=data/input/3D/f19
mkdir -p "$dir"

write_ini() {   # name t_max Nt NT full_interval [Nz] [extra numerics lines] [extra fuel lines]
    cat > "$dir/$1.ini" <<EOF
[domain]
x_min = -60
x_max = 260
y_min = -180
y_max = 180
z_min = 0
z_max = 20
t_min = 0
t_max = $2
[numerics]
Nx = 257
Ny = 289
Nz = ${6:-161}
Nt = $3
NT = $4
cfl = 0.4
$7
[pressure]
tol = 1e-6
[temperature]
T_inf = 307.15
T_pc = 300
[ignition]
model = burner
[wind]
u_r = 4.9
z_r = 2
L = -500
forcing = sponge
sponge_start = -60
sponge_end = -20
[fuel]
H_C = 13.1e6
pyrolysis = arrhenius
A = 1040
T_act = 7342
Y_f = 1
c_s_model = fds
x_start = 0
x_end = 200
y_start = -100
y_end = 100
$8
[radiation]
kappa_gas = 0.1
angle_increment = 4
[output]
y_slice = 10
z_slice = 1
full_interval = $5
EOF
}

write_ini f19_3d_sponge_smoke 3 600 100 0         # dt_max 5 ms, output every 0.5 s, no full snapshots
write_ini f19_3d_sponge 140 28000 200 20          # dt_max 5 ms, output every 1 s, full fields every 20 s
SZ="z_ratio = 1.04
z_dz_max = 0.5"
write_ini f19_3d_sz_smoke 3 600 100 0 57 "$SZ" "fill = exact"
write_ini f19_3d_sz 180 36000 200 20 57 "$SZ" "fill = exact"     # 180 s as the FDS case (T_END); dt_max 5 ms
write_ini f19_3d_ux 180 36000 200 20 161 "" "fill = exact"
write_ini f19_3d_h05_smoke 3 600 100 0 57 "$SZ" "fill = exact"
write_ini f19_3d_h05 180 36000 200 40 57 "$SZ" "fill = exact"
for name in f19_3d_h05_smoke f19_3d_h05; do    # 0.5 m horizontal cells, same domain (see above)
    sed -i.bak -e 's/^Nx = .*/Nx = 641/; s/^Ny = .*/Ny = 721/' \
        -e 's/^full_interval = \(.*\)/full_interval = \1\ncheckpoint_every = 10/' "$dir/$name.ini" && rm -f "$dir/$name.ini.bak"
done
echo "parameter files in $dir: f19_3d_sponge_smoke.ini, f19_3d_sponge.ini, f19_3d_sz_smoke.ini, f19_3d_sz.ini, f19_3d_ux.ini,"
echo "                          f19_3d_h05_smoke.ini, f19_3d_h05.ini"
for v in base tau3 wide long; do                   # sponge test: 1.25 m stretched, 70 s, no full snapshots
    write_ini f19_sp_$v 70 14000 200 0 57 "$SZ" "fill = exact"
done
sed -i.bak 's/^sponge_end = .*/sponge_end = -20\nsponge_time = 3/' "$dir/f19_sp_tau3.ini"
sed -i.bak 's/^sponge_end = .*/sponge_end = -10\nsponge_time = 2/' "$dir/f19_sp_wide.ini"
sed -i.bak 's/^x_max = .*/x_max = 320/; s/^Nx = .*/Nx = 305/' "$dir/f19_sp_long.ini"
rm -f "$dir"/f19_sp_*.ini.bak
echo "                          f19_sp_base.ini, f19_sp_tau3.ini, f19_sp_wide.ini, f19_sp_long.ini"
FAST="z_ratio = 1.085
z_dz_max = 0.5"
write_ini f19_vg_fast 70 14000 200 0 49 "$FAST" "fill = exact"
write_ini f19_vg_tall 70 14000 200 0 97 "$SZ" "fill = exact"
write_ini f19_vg_fast_tall 70 14000 200 0 89 "$FAST" "fill = exact"
sed -i.bak 's/^z_max = .*/z_max = 40/' "$dir/f19_vg_tall.ini" "$dir/f19_vg_fast_tall.ini" && rm -f "$dir"/f19_vg_*.ini.bak
echo "                          f19_vg_fast.ini, f19_vg_tall.ini, f19_vg_fast_tall.ini"
write_ini f19_3d_v2 180 36000 200 20 49 "$FAST" "fill = exact"
write_ini f19_3d_v2_h05_smoke 3 600 100 0 49 "$FAST" "fill = exact"
write_ini f19_3d_v2_h05 180 36000 200 40 49 "$FAST" "fill = exact"
for name in f19_3d_v2_h05_smoke f19_3d_v2_h05; do
    sed -i.bak -e 's/^Nx = .*/Nx = 641/; s/^Ny = .*/Ny = 721/' \
        -e 's/^full_interval = \(.*\)/full_interval = \1\ncheckpoint_every = 10/' "$dir/$name.ini" && rm -f "$dir/$name.ini.bak"
done
for name in f19_3d_v2 f19_3d_v2_h05_smoke f19_3d_v2_h05; do
    printf '[turbulence]\nfilter_width = 0.59\n' >> "$dir/$name.ini"
done
echo "                          f19_3d_v2.ini, f19_3d_v2_h05_smoke.ini, f19_3d_v2_h05.ini"

case "$mode" in
    write) ;;
    smoke)
        python -u src/main.py "$dir/f19_3d_sponge_smoke.ini" -n f19_3d_sponge_smoke --device cuda --dtype float32 2>&1 | tee logs/f19_3d_sponge_smoke.out
        echo
        echo "check: 'CUDA graphs: captured ...', mean step time, GPU memory peak, mass residual near 0%" ;;
    full)
        nohup python -u src/main.py "$dir/f19_3d_sponge.ini" -n f19_3d_sponge --device cuda --dtype float32 > logs/f19_3d_sponge.out 2>&1 &
        echo "started; follow with: tail -f logs/f19_3d_sponge.out" ;;
    sz_smoke)
        python -u src/main.py "$dir/f19_3d_sz_smoke.ini" -n f19_3d_sz_smoke --device cuda --dtype float32 2>&1 | tee logs/f19_3d_sz_smoke.out ;;
    sz_full)
        nohup python -u src/main.py "$dir/f19_3d_sz.ini" -n f19_3d_sz --device cuda --dtype float32 > logs/f19_3d_sz.out 2>&1 &
        echo "started; follow with: tail -f logs/f19_3d_sz.out" ;;
    ux_full)
        nohup python -u src/main.py "$dir/f19_3d_ux.ini" -n f19_3d_ux --device cuda --dtype float32 > logs/f19_3d_ux.out 2>&1 &
        echo "started; follow with: tail -f logs/f19_3d_ux.out" ;;
    h05_smoke)
        python -u src/main.py "$dir/f19_3d_h05_smoke.ini" -n f19_3d_h05_smoke --device cuda --dtype float32 2>&1 | tee logs/f19_3d_h05_smoke.out
        echo
        echo "check: GPU memory peak (24 GB card), mean step time, dt, 'CUDA graphs: captured ...'" ;;
    sponge_test)
        for v in base tau3 wide long; do
            nohup python -u src/main.py "$dir/f19_sp_$v.ini" -n f19_sp_$v --device cuda --dtype float32 > logs/f19_sp_$v.out 2>&1 &
        done
        echo "started the four sponge variants; follow with: grep 'CFL peaks' logs/f19_sp_base.out | tail -3" ;;
    v2_full)
        nohup python -u src/main.py "$dir/f19_3d_v2.ini" -n f19_3d_v2 --device cuda --dtype float32 > logs/f19_3d_v2.out 2>&1 &
        echo "started; follow with: tail -f logs/f19_3d_v2.out" ;;
    v2_h05_smoke)
        python -u src/main.py "$dir/f19_3d_v2_h05_smoke.ini" -n f19_3d_v2_h05_smoke --device cuda --dtype float32 2>&1 | tee logs/f19_3d_v2_h05_smoke.out
        echo
        echo "check: 'CUDA graphs: captured ...', GPU memory peak, mean step time, dt and 'CFL peaks'" ;;
    v2_h05_full)
        nohup python -u src/main.py "$dir/f19_3d_v2_h05.ini" -n f19_3d_v2_h05 --device cuda --dtype float32 > logs/f19_3d_v2_h05.out 2>&1 &
        echo "started; follow with: tail -f logs/f19_3d_v2_h05.out" ;;
    vgrid_test)
        for v in fast tall fast_tall; do
            nohup python -u src/main.py "$dir/f19_vg_$v.ini" -n f19_vg_$v --device cuda --dtype float32 > logs/f19_vg_$v.out 2>&1 &
        done
        echo "started the three vertical-grid variants (reference: f19_sp_base); follow with: tail -f logs/f19_vg_fast.out" ;;
    h05_full)
        nohup python -u src/main.py "$dir/f19_3d_h05.ini" -n f19_3d_h05 --device cuda --dtype float32 > logs/f19_3d_h05.out 2>&1 &
        echo "started; follow with: tail -f logs/f19_3d_h05.out" ;;
    *) echo "usage: bash scripts/f19_3d.sh [write|smoke|full|sz_smoke|sz_full|ux_full|h05_smoke|h05_full|sponge_test|vgrid_test|v2_full|v2_h05_smoke|v2_h05_full]"; exit 1 ;;
esac
