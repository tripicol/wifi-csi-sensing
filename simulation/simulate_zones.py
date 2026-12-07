#!/usr/bin/env python3
"""
simulate_zones.py - Simulated Nexmon CSI recordings of the zone experiment.

THIS IS A COMPUTER MODEL, NOT MEASURED DATA. It writes .pcap files in the same
format your Pi produces, so csi_plot.py and csi_zones.py can read them, but every
number in them comes from the physics model below and the parameters chosen in it.
The zone accuracy you get depends on those choices, not on how well a real room
would work.

Model (2D floor plan, one 20 MHz channel = channel 36, 5180 MHz):
  - AP and Pi 3.5 m apart in an 8 m x 6 m room, same height (0.9 m)
  - paths: direct line, 4 wall reflections (image method), floor and ceiling bounce,
    10 fixed furniture scatterers
  - person: a body that reflects signal (3 scattering points across the torso) and
    blocks the direct path when standing near it (first Fresnel zone)
  - a standing person sways slightly (random drift ~1.5 cm) and breathes (~4 mm)
  - each round the person stands a few cm differently on the tape, and the furniture
    reflections drift slightly
  - Nexmon quirks seen in your real captures: most frames are 20 MHz broadcast frames
    in the lowest quarter of the 80 MHz band, a few are full 80 MHz frames, a DC leak
    at subcarrier 0, a stuck value at subcarrier -128, per-packet gain changes,
    receiver noise, int16 quantisation

Usage:
    python simulate_zones.py                 # writes 25 files into sim_data/
    python simulate_zones.py --out sim_data --rounds 5 --seconds 30
Then:
    cd sim_data
    python ..\\csi_zones.py zone*.pcap empty_?.pcap --mac E8:94:F6:91:4B:1F
"""
import argparse
import os
import struct

import numpy as np

C = 3e8
ROOM = (8.0, 6.0)
AP = np.array([2.25, 3.0])
PI = np.array([5.75, 3.0])
ZONES = {
    "zone1": np.array([3.25, 3.0]),    # on the line, 1 m from the AP
    "zone2": np.array([4.75, 3.0]),    # on the line, 1 m from the Pi
    "zone3": np.array([3.25, 1.75]),   # 1.25 m to the side of zone 1
    "zone4": np.array([4.75, 1.75]),   # 1.25 m to the side of zone 2
}
PODIUM = np.array([7.3, 5.4])          # where you stand for "empty"
AP_MAC = bytes.fromhex("E894F6914B1F")
CHANSPEC = 0xE02A                      # 5 GHz, 80 MHz, centre channel 42
F80 = 5210e6                           # centre of the 80 MHz block 36-48
SPACING = 312.5e3
DEV_H = 0.9                            # device height above floor (m)
CEIL_H = 3.0

# shifted subcarrier index i (0..255) -> frequency
FREQS = F80 + (np.arange(256) - 128) * SPACING
LEGACY_K = np.array([k for k in range(-26, 27) if k != 0])   # 20 MHz legacy frame
IDX20 = 32 + LEGACY_K                  # lowest quarter, centred on 5180 MHz
IDX80 = np.array([i for i in range(256) if 6 <= i <= 250 and abs(i - 128) > 1])


def _static_paths(rng):
    """Paths that don't involve the person: (length_m, complex_gain)."""
    paths = []
    los = np.linalg.norm(PI - AP)
    paths.append(("los", los, 1.0 / los))
    W, H = ROOM
    for img in ([-AP[0], AP[1]], [2 * W - AP[0], AP[1]], [AP[0], -AP[1]], [AP[0], 2 * H - AP[1]]):
        d = np.linalg.norm(PI - np.array(img))
        paths.append(("wall", d, -0.45 / d))
    for h, g in ((DEV_H, -0.40), (CEIL_H - DEV_H, -0.30)):
        d = np.hypot(los, 2 * h)
        paths.append(("floorceil", d, g / d))
    for _ in range(10):  # furniture
        s = rng.uniform([0.5, 0.5], [ROOM[0] - 0.5, ROOM[1] - 0.5])
        d1, d2 = np.linalg.norm(s - AP), np.linalg.norm(s - PI)
        g = rng.uniform(0.08, 0.2) * np.exp(1j * rng.uniform(0, 2 * np.pi))
        paths.append(("furniture", d1 + d2, g / (d1 * d2)))
    return paths


def _blockage(p):
    """Attenuation of the direct path by a body at p (1 = no blocking)."""
    v = PI - AP
    t = np.dot(p - AP, v) / np.dot(v, v)
    if t <= 0.05 or t >= 0.95:
        return 1.0
    d = np.linalg.norm(AP + t * v - p)
    return 1.0 - 0.75 * np.exp(-(d / 0.25) ** 2)


def channel(person, static, freqs, body_gain=0.5, furniture_scale=1.0):
    """Channel frequency response H(f) for a person at `person` (None = nobody)."""
    H = np.zeros(len(freqs), dtype=complex)
    k = 2 * np.pi * freqs / C
    block = 1.0 if person is None else _blockage(person)
    for kind, d, g in static:
        if kind == "los":
            g = g * block
        elif kind == "floorceil":
            g = g * (1 - 0.5 * (1 - block))
        elif kind == "furniture":
            g = g * furniture_scale
        H += g * np.exp(-1j * k * d)
    if person is not None:
        u = (PI - AP) / np.linalg.norm(PI - AP)
        side = np.array([-u[1], u[0]])
        for off, w in ((-0.12, 0.3), (0.0, 0.4), (0.12, 0.3)):  # torso
            q = person + off * side
            d1, d2 = np.linalg.norm(q - AP), np.linalg.norm(q - PI)
            H += body_gain * w * np.exp(1j * 2.1) / (d1 * d2) * np.exp(-1j * k * (d1 + d2))
    return H


def _pcap_header():
    return struct.pack("<IHHiIII", 0xA1B2C3D4, 2, 4, 0, 0, 65535, 1)


def _packet(ts, seq, csi256):
    c = np.fft.ifftshift(csi256)             # back to Nexmon's FFT order
    iq = np.empty(512, dtype="<i2")
    iq[0::2] = np.clip(np.round(c.real), -32767, 32767)
    iq[1::2] = np.clip(np.round(c.imag), -32767, 32767)
    pl = (b"\x11\x11" + struct.pack("b", -57) + b"\x08" + AP_MAC +
          struct.pack("<H", seq % 65536) + b"\x01\x00" + struct.pack("<H", CHANSPEC) +
          b"\x45\x43" + iq.tobytes())
    udp = struct.pack("!HHHH", 5500, 5500, 8 + len(pl), 0) + pl
    ip = (bytes([0x45, 0]) + struct.pack("!H", 20 + len(udp)) + b"\0\0\0\0\x40\x11\0\0" +
          bytes([10, 10, 10, 10, 255, 255, 255, 255]))
    frame = b"\xff" * 6 + b"\x00" * 6 + b"\x08\x00" + ip + udp
    sec = int(ts)
    return struct.pack("<IIII", sec, int((ts - sec) * 1e6), len(frame), len(frame)) + frame


def simulate_recording(label, rng, static, seconds=30.0, rate=110.0):
    """Return list of (timestamp, csi256) for one 30 s recording."""
    if label == "empty":
        base = PODIUM.copy()
    else:
        base = ZONES[label].copy()
    # how you stand this round: a few cm off the tape mark, slightly different body angle
    base = base + rng.normal(0, 0.05, 2)
    body_gain = 0.5 * rng.uniform(0.9, 1.1)
    furn = 1.0 + rng.normal(0, 0.03)
    t, out, drift, i = 1000.0, [], np.zeros(2), 0
    breath_dir = rng.normal(size=2)
    breath_dir /= np.linalg.norm(breath_dir)
    while t < 1000.0 + seconds:
        dt = rng.exponential(1.0 / rate) * 0.5 + 0.5 / rate
        t += dt
        drift += -drift * dt / 2.0 + rng.normal(0, 0.015 * np.sqrt(2 * dt / 2.0), 2)  # sway
        pos = base + drift + 0.004 * np.sin(2 * np.pi * 0.25 * (t - 1000)) * breath_dir
        full = rng.random() < 0.045
        idx = IDX80 if full else IDX20
        H = channel(pos, static, FREQS[idx], body_gain, furn)
        gain = 10 ** (rng.normal(0, 1.0) / 20) * (0.55 if full else 1.0)
        csi = np.zeros(256, dtype=complex)
        scale = 1500 / np.median(np.abs(H))
        sig = H * scale * gain * np.exp(1j * rng.uniform(0, 2 * np.pi))
        noise = (rng.normal(size=len(idx)) + 1j * rng.normal(size=len(idx))) * np.median(np.abs(sig)) * 0.03
        csi[idx] = sig + noise
        floor = np.setdiff1d(np.arange(256), idx)
        csi[floor] = (rng.normal(size=len(floor)) + 1j * rng.normal(size=len(floor))) * 25
        csi[128] = 1150 * np.exp(1j * 0.3)    # DC leak
        csi[0] = 2800                         # stuck value at subcarrier -128
        out.append((t, csi))
        i += 1
    return out


ORDER = {  # the randomised order from your plan
    "a": ["empty", "zone1", "zone3", "zone2", "zone4"],
    "b": ["zone4", "zone2", "empty", "zone1", "zone3"],
    "c": ["zone3", "zone1", "zone4", "empty", "zone2"],
    "d": ["zone2", "empty", "zone4", "zone3", "zone1"],
    "e": ["zone1", "zone4", "zone2", "zone3", "empty"],
}


def main():
    ap = argparse.ArgumentParser(description="Write SIMULATED zone recordings as .pcap files")
    ap.add_argument("--out", default="sim_data")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    static = _static_paths(np.random.default_rng(1))  # same room every time
    for run in list(ORDER)[: args.rounds]:
        for label in ORDER[run]:
            rec = simulate_recording(label, rng, static, args.seconds)
            fn = os.path.join(args.out, f"{label}_{run}.pcap")
            with open(fn, "wb") as f:
                f.write(_pcap_header())
                for seq, (ts, csi) in enumerate(rec):
                    f.write(_packet(ts, seq, csi))
            print(f"wrote {fn}  ({len(rec)} packets)")


if __name__ == "__main__":
    main()
