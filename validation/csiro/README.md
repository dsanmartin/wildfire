# CSIRO grassland fires F19 and C064

Measured data used by the FDS validation suite
([firemodels/exp, CSIRO_Grassland_Fires](https://github.com/firemodels/exp/tree/master/CSIRO_Grassland_Fires)),
converted to plain CSV:

| File | Content |
|---|---|
| `F19_front.csv` | F19 head-fire position `t [s], x [m]` from the original CSIRO record (`annaburroo_1986/`), for `firefront.py --obs` |
| `F19_front_fds_suite.csv` | F19 head-fire position as listed by the FDS validation suite (read from a figure; third time 138 s instead of 121 s) |
| `C064_front.csv` | C064 head-fire position `t [s], x [m]` (FDS validation suite; consistent with the CSIRO record within a few metres) |
| `F19_perimeters.csv`, `C064_perimeters.csv` | measured fire perimeters, one point per row: `t [s], x [m], y [m]` |

Coordinates as in the FDS cases (`Case_F19.fds`, `Case_C064.fds`): x downwind from the ignition line, y
across it, t from the start of ignition. The FDS input files themselves are in
[firemodels/fds, Validation/CSIRO_Grassland_Fires](https://github.com/firemodels/fds/tree/master/Validation/CSIRO_Grassland_Fires/FDS_Input_Files).

## Original CSIRO record

`annaburroo_1986/` holds files from the CSIRO data collection of the 1986 Annaburroo experiments (Gould, Cruz &
Sullivan 2023, https://doi.org/10.25919/ycd3-w209, CC BY 4.0): plot-averaged and per-interval data for all 121
fires and the F19 isochron map. For F19 the CSIRO record places the head fire at 71, 110 and 191.5 m at 56, 86 and
121 s after ignition; the FDS suite lists 80, 120 and 200 m at 56, 86 and 138 s. The isochron map has only these
three fronts, so the third FDS-suite perimeter in `F19_perimeters.csv`, labeled 138 s by the suite, is the 12:58:01
isochron and is relabeled 121 s; its positions are kept (the FDS digitization puts the heads 9-10 m beyond `CumDist`).
`CumDist` is measured from the ignition line; the interval distances of the same record (`IncDist`: 71, 45.5 and 84.5 m,
which give its rates of spread) add up to 201 m at 121 s, so the measured head position is uncertain by about 10 m.
