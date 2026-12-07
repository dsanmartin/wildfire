# 1986 Annaburroo Experimental Grassland Fire Data (subset)

Files copied unchanged (renamed only) from:

> Gould, J., Cruz, M. G., and Sullivan, A. (2023). *1986 Annaburroo Experimental Grassland Fire Data*, v3.
> CSIRO Data Collection. https://doi.org/10.25919/ycd3-w209 (landing page: https://data.csiro.au/collection/csiro:58746)

Licence: Creative Commons Attribution 4.0 International (CC BY 4.0). Cite the collection above when using these data.

| File | Content |
|---|---|
| `Plot_Average_Data.csv` | per-fire averages for all 121 fires: wind, weather, fuel, rate of spread (`ROS.ms`, `RSS.ms`) |
| `Burn_Period_Data.csv` | per-interval data: time since ignition, head-fire distance (`CumDist.m`), rate of spread |
| `ReadMe_datafile_descriptions.txt` | variable descriptions and list of fires by date (CSIRO) |
| `F19_2mwind.csv` | 2-m wind at the four plot corners during F19 |
| `F19_Fire_Isochrones.jpg` | CSIRO map of the F19 fire isochrons (12:56:56, 12:57:25, 12:58:01) |

The full collection (584 MB) also contains the oblique aerial photographs, isochron and fuel maps of every fire.

F19 values used in `../F19_front.csv` (ignition at 12:56:00):

| Time since ignition (s) | Head-fire distance (m) | Interval ROS (m/s) |
|---|---|---|
| 56 | 71.0 | 1.27 |
| 86 | 110.0 | 1.52 |
| 121 | 191.5 | 2.41 |

Plot average: ROS 1.731 m/s, steady-state RSS 1.85 m/s; 2-m wind 4.83 m/s; fuel load 0.313 kg/m2; fuel height 0.51 m;
curing 95%; ignition line 200 m.
