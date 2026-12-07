# Data

Put the recordings here (they are not in the repository by default; see `.gitignore`):

```
empty_a.pcap ... empty_e.pcap        empty room, person at the podium (5 rounds)
zone1_a.pcap ... zone4_e.pcap        person standing still in zone 1-4 (5 rounds each)
grid01_a.pcap ... grid09_a.pcap      person standing at each grid spot (1 round)
```

Each file is a 30 s tcpdump capture of Nexmon CSI UDP packets (port 5500), about 3.5 MB,
~3,200 CSI packets, from AP MAC `E8:94:F6:91:4B:1F`, channel 36.

The full set (34 files, ~120 MB) is attached as `csi_recordings.zip` under the repository's Releases.
