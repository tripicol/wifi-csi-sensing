# Simulation (computer model, not measured data)

`simulate_zones.py` is a simple 2D multipath model of the lab room (AP and Pi 3.5 m apart, walls, floor,
ceiling, furniture, a person who reflects and blocks signal). It writes `.pcap` files in Nexmon's format so
the analysis scripts can read them.

We used it only to **choose the zone layout** before recording:

- a single link mostly sees the area along the AP–Pi line (`figures/zone_sensitivity_map.png`)
- positions that are mirror images across the middle of the line look the same
- model accuracy: symmetric layout 43 %, asymmetric layout 68 %

Every number and figure in this folder comes from the model and its chosen parameters. They say nothing about
real-world accuracy; the real results are in `../results/`.

```
python simulate_zones.py --out sim_data
```
