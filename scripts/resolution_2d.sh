#!/bin/bash
# F19 in 2D: horizontal resolution and filter width. Why does the 3D head fire spread about 45% slower with 0.5 m
# than with 1.25 m horizontal cells (f19_3d_h05 vs f19_3d_sz)?
#
#   bash scripts/resolution_2d.sh write    # only write the parameter files
#   bash scripts/resolution_2d.sh          # write them and run all six in parallel in the background (default)
#
# Runs (output in data/output/<name>/, log in logs/<name>.out), dx = 1.25, 0.5 and 0.25 m, each with
#   res2d_dx<dx>_grid    grid-based filter width Delta = (dx dz)^(1/2) per row, mixing time sqrt(2 Delta / g) (default)
#   res2d_dx<dx>_fixed   fixed filter width 0.59 m (that of the 3D 1.25 m run at the ground), hence a fixed mixing
#                        time of 0.35 s: subgrid mixing and combustion time independent of the grid
# If the fixed-width runs agree across dx and the grid-based ones do not, the filter width (and the mixing time
# tied to it) is the cause of the grid dependence.
# Setup as the 3D F19 runs (scripts/f19_3d.sh sz): x -60..260 m, z 0..20 m on the stretched vertical grid (57 rows,
# 0.13 m at the ground growing by 4% per row to 0.5 m), burner at 1460 kW/m2, FDS Arrhenius kinetics and fuel heat
# capacity, exact fuel load, H_C = 13.1 MJ/kg, kappa_gas = 0.1 1/m, 34 C, F19 wind with a sponge zone at
# x = -60..-20 m. 130 s (the measured head reaches 191.5 m at 121 s), double precision, outputs every 1 s.
# Compare: python src/firefront.py data/output/res2d_dx1.25_grid data/output/res2d_dx0.5_grid \
#              data/output/res2d_dx0.25_grid data/output/res2d_dx1.25_fixed data/output/res2d_dx0.5_fixed \
#              data/output/res2d_dx0.25_fixed --obs validation/csiro/F19_front.csv
# (2D spreads faster than 3D: the comparison is between resolutions, not with the measurements.)
set -e
cd "$(dirname "$0")/.."
mkdir -p logs
mode=${1:-run}
dir=data/input/2D/resolution
mkdir -p "$dir"

write_ini() {   # name, Nx, [turbulence] lines
    cat > "$dir/$1.ini" <<EOF
[domain]
x_min = -60
x_max = 260
y_min = 0
y_max = 20
t_min = 0
t_max = 130
[numerics]
Nx = $2
Ny = 57
Nt = 26000
NT = 200
cfl = 0.4
z_ratio = 1.04
z_dz_max = 0.5
[pressure]
tol = 1e-8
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
fill = exact
[radiation]
kappa_gas = 0.1
[turbulence]
$3
EOF
}

runs=""
for pair in "1.25 257" "0.5 641" "0.25 1281"; do
    set -- $pair
    write_ini "res2d_dx$1_grid" "$2" ""
    write_ini "res2d_dx$1_fixed" "$2" "filter_width = 0.59"
    runs="$runs res2d_dx$1_grid res2d_dx$1_fixed"
done
echo "parameter files in $dir:$runs"

if [ "$mode" = "write" ]; then
    exit 0
fi
for r in $runs; do
    nohup python -u src/main.py "$dir/$r.ini" -n "$r" --device cuda > "logs/$r.out" 2>&1 &
done
echo "started all six runs; follow with: tail -f logs/res2d_dx0.25_grid.out"
