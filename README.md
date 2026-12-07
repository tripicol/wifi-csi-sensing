# Locating a person with Wi‑Fi: CSI sensing on a Raspberry Pi 5

IT 465 Wireless Networking and Security · course project · December 2026
Team: Jayden Smith · [Teammate name] · [Teammate name]

We turned a Raspberry Pi 5 into a Wi‑Fi sensor with the [Nexmon CSI](https://github.com/seemoo-lab/nexmon_csi)
firmware and used the channel state information (CSI) of a single AP→Pi link to detect motion and to tell
which of four floor zones a person is standing in.

## Results (real measurements)

| What | Result |
|---|---|
| Motion detection | Motion score 0.0002–0.0009 in an empty room vs 0.01–0.20 while walking (≈100× on average) |
| Zone classification (empty + 4 zones) | **90.4 %** correct vs 20 % chance, leave-one-round-out ([full output](results/zone_classification.txt)) |
| Per label | empty 88 % · zone 1 96 % · zone 2 95 % · zone 3 82 % · zone 4 91 % |
| Where the link "sees" (grid) | 1.6–2.5 dB change on the AP–Pi line vs 0.4–0.9 dB 1 m off it (empty-vs-empty noise 0.31 dB) |
| CSI rate fix | 13.6 → 111.4 usable CSI packets/s by switching to broadcast traffic |

![Zone accuracy](results/figures/zone_accuracy.png)
**Empty room vs walking** (30 s each):

![Empty room](results/figures/empty_test_csi.png)
![Walking](results/figures/walking_test_csi.png)
![Motion comparison](results/figures/motion_comparison.png)

**Measured sensitivity grid:** how much a person standing at each spot changes the CSI shape.
![Sensitivity grid](results/figures/map_grid.png)

**Estimated positions:** each held-out 1 s window placed by the classifier's zone probabilities; confusions are between neighbouring zones.
![Estimated positions](results/figures/map_positions.png)

More: [zone fingerprints](results/figures/map_fingerprints.png) · [feature map (PCA)](results/figures/map_features.png)

## How it works

```
Capture:   traffic.py on Pi --Ethernet--> AP (Archer C7, 5 GHz ch 36) ~~air~~> Pi Wi-Fi in monitor mode
                                                                             (Nexmon CSI, AP MAC filter)
                                                                                  -> tcpdump -> .pcap
Analysis:  keep one frame type, drop bad subcarriers -> 1 s windows (32 bands: shape + fluctuation)
           -> random forest, train on 4 rounds / test on the 5th -> zone, accuracy, room maps
```

## Repository layout

```
analysis/     csi_plot.py (read + plot a capture), csi_zones.py (zone classifier),
              csi_map.py (feature map, position map, grid map), positions.csv (our layout, metres from the AP)
pi/           csi_start.sh, record.sh, traffic.py   (copy to the Pi's home folder)
recording/    record_all.ps1   (voice-guided recording of all 34 positions, from Windows)
results/      classifier output and figures from the real recordings
simulation/   simulate_zones.py + figures: a COMPUTER MODEL used to choose the zone layout (not measured data)
data/         put the .pcap recordings here (see data/README.md)
```

## Hardware

- Raspberry Pi 5 (BCM43455c0 Wi‑Fi), microSD, official 27 W power supply
- TP‑Link Archer C7 AP: 5 GHz, channel 36 (fixed), 11a/n/ac mixed, WPA2, no internet needed
- Laptop (Windows) on the AP's Wi‑Fi; Pi connected to an AP LAN port by Ethernet

## 1. Set up the Pi (once)

Based on [nexmon_csi discussion #395](https://github.com/seemoo-lab/nexmon_csi/discussions/395).

1. Flash **Raspberry Pi OS Lite 64‑bit, Bookworm** (Legacy) with Raspberry Pi Imager; enable SSH.
   *Trixie crashed (`sudo` and NetworkManager) on our board.*
2. Set the Wi‑Fi country (otherwise rfkill keeps Wi‑Fi off): `sudo raspi-config nonint do_wifi_country US`
3. Switch to the 4K‑page kernel (the Pi 5 default 16K kernel breaks the Nexmon build):
   ```
   echo 'kernel=kernel8.img' | sudo tee -a /boot/firmware/config.txt && sudo reboot
   getconf PAGESIZE    # must print 4096
   ```
4. Build tools, 32‑bit libraries and Python 2.7: follow steps 2–4 of discussion #395
   (`libnl-genl-3-dev` is a lowercase L).
5. Build Nexmon, nexutil and nexmon_csi:
   ```
   git clone --depth=1 https://github.com/seemoo-lab/nexmon.git && cd nexmon && source setup_env.sh
   sed -i '1 s/$/2.7/' $NEXMON_ROOT/buildtools/b43-v3/debug/b43-beautifier && make
   cd $NEXMON_ROOT/utilities/nexutil && sudo -E make install USE_VENDOR_CMD=1 && sudo setcap cap_net_admin+ep /usr/bin/nexutil
   cd $NEXMON_ROOT/patches/bcm43455c0/7_45_189 && git clone --depth=1 https://github.com/seemoo-lab/nexmon_csi.git
   cd nexmon_csi && make -f Makefile.rpi install-firmware && sudo reboot
   cd utils/makecsiparams && make
   ```
   After the reboot `dmesg | grep "Firmware: BCM"` must show `7.45.189 (nexmon.org/csi...)`.
6. Copy `pi/*` to the Pi's home folder, `chmod +x *.sh`, and put your AP's parameter string in `csi_start.sh`.

## 2. Record

```
ssh <user>@<pi-ip> "./csi_start.sh 0"                       # monitor mode + broadcast traffic
ssh <user>@<pi-ip> "sudo tcpdump -i wlan0 dst port 5500 -c 20"  # packets must appear
.\recording\record_all.ps1 -Pi <user>@<pi-ip>                 # 34 recordings, ~26 min, voice-guided
scp <user>@<pi-ip>:~/*.pcap data\
```

Stand still on each tape mark facing the Pi; for "empty" stand at the podium, away from the AP–Pi line.

## 3. Analyze

```
pip install numpy matplotlib scikit-learn
cd data
python ../analysis/csi_plot.py empty_a.pcap zone1_a.pcap --mac E8:94:F6:91:4B:1F
python ../analysis/csi_zones.py zone*.pcap empty_?.pcap --mac E8:94:F6:91:4B:1F
python ../analysis/csi_map.py --positions ../analysis/positions.csv --mac E8:94:F6:91:4B:1F
```

## Lessons learned

- **Broadcast traffic.** The AP sends unicast data to the laptop with multiple spatial streams, which the
  Pi's single antenna can't decode, so the MAC filter drops them (≈14 CSI/s, mostly beacons). Broadcast
  frames are always single-stream 20 MHz legacy frames: ≈110 CSI/s.
- **Frame filtering.** With an 80 MHz configuration, most captured frames use only the primary 20 MHz
  quarter of the band. Mixing them with full‑band frames made amplitudes jump; the scripts keep one frame
  type and drop guard, DC‑leak and stuck subcarriers.
- **Zone layout.** A single link mostly sees the area along the AP–Pi line, and mirror‑image positions look
  alike (see `simulation/`, model only); we used an asymmetric layout.

## Limitations

One link gives zone-level position (one of the trained spots), not coordinates · fingerprints hold only for
this room and setup · one person, standing still · zone positions paced in heel-to-toe steps (~0.3 m).

## Credits

- [seemoo-lab/nexmon_csi](https://github.com/seemoo-lab/nexmon_csi) and [nexmon](https://github.com/seemoo-lab/nexmon) (GPL‑3.0), not included here
- Pi 5 instructions: [nexmon_csi discussion #395](https://github.com/seemoo-lab/nexmon_csi/discussions/395)
