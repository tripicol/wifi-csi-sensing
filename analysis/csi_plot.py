#!/usr/bin/env python3
"""
csi_plot.py - Read a Nexmon CSI capture (.pcap) and plot it.

Usage:
    python csi_plot.py capture.pcap
    python csi_plot.py capture.pcap --mac AA:BB:CC:DD:EE:FF   # only frames from your AP
    python csi_plot.py capture.pcap --save                    # save PNG instead of showing
    python csi_plot.py empty.pcap walking.pcap                # compare several captures

Needs: numpy, matplotlib   (pip install numpy matplotlib)

What you get for each capture:
  1. Heatmap  - CSI amplitude for every subcarrier over time.
                Still room = smooth horizontal stripes. Motion = the stripes break up.
  2. Line     - amplitude of a few subcarriers over time.
  3. Motion   - moving variance of amplitude (averaged over subcarriers).
                This is the simplest "is someone moving?" signal.
It also writes <capture>_csi.npy (complex array, packets x subcarriers) for your own analysis.
"""
import argparse
import os
import struct
import sys

import numpy as np

NEXMON_PORT = 5500
NEXMON_HDR = 18  # magic(2) rssi(1) fc(1) mac(6) seq(2) core/ss(2) chanspec(2) chipver(2)


def read_pcap(path):
    """Yield (timestamp_seconds, raw_frame_bytes) from a classic .pcap file."""
    with open(path, "rb") as f:
        gh = f.read(24)
        if len(gh) < 24:
            raise ValueError("file too short to be a pcap")
        magic = gh[:4]
        if magic in (b"\xd4\xc3\xb2\xa1", b"\x4d\x3c\xb2\xa1"):
            endian = "<"
        elif magic in (b"\xa1\xb2\xc3\xd4", b"\xa1\xb2\x3c\x4d"):
            endian = ">"
        else:
            raise ValueError("not a classic pcap file (pcapng is not supported; "
                             "capture with tcpdump -w, which writes classic pcap)")
        nano = magic in (b"\x4d\x3c\xb2\xa1", b"\xa1\xb2\x3c\x4d")
        linktype = struct.unpack(endian + "I", gh[20:24])[0]
        while True:
            ph = f.read(16)
            if len(ph) < 16:
                return
            ts_s, ts_frac, incl, _orig = struct.unpack(endian + "IIII", ph)
            data = f.read(incl)
            if len(data) < incl:
                return
            ts = ts_s + ts_frac / (1e9 if nano else 1e6)
            yield ts, linktype, data


def udp_payload(linktype, frame):
    """Return UDP payload if this is IPv4/UDP to port 5500, else None."""
    if linktype == 1:            # Ethernet
        if len(frame) < 14:
            return None
        eth_type = struct.unpack("!H", frame[12:14])[0]
        off = 14
        if eth_type == 0x8100:   # VLAN tag
            eth_type = struct.unpack("!H", frame[16:18])[0]
            off = 18
        if eth_type != 0x0800:
            return None
    elif linktype == 113:        # Linux cooked (tcpdump -i any)
        off = 16
    elif linktype == 101:        # raw IP
        off = 0
    else:
        return None
    ip = frame[off:]
    if len(ip) < 20 or ip[0] >> 4 != 4 or ip[9] != 17:
        return None
    ihl = (ip[0] & 0x0F) * 4
    udp = ip[ihl:]
    if len(udp) < 8:
        return None
    dport = struct.unpack("!H", udp[2:4])[0]
    if dport != NEXMON_PORT:
        return None
    return udp[8:]


def parse_capture(path, mac_filter=None):
    times, csis, rssis, macs = [], [], [], {}
    for ts, lt, frame in read_pcap(path):
        p = udp_payload(lt, frame)
        if p is None or len(p) <= NEXMON_HDR or p[0:2] != b"\x11\x11":
            continue
        rssi = struct.unpack("b", p[2:3])[0]
        mac = ":".join(f"{b:02X}" for b in p[4:10])
        macs[mac] = macs.get(mac, 0) + 1
        if mac_filter and mac != mac_filter:
            continue
        raw = p[NEXMON_HDR:]
        nsub = len(raw) // 4
        # bcm43455c0 (Pi 3B+/4/5): int16 real, int16 imag, little endian
        iq = np.frombuffer(raw[: nsub * 4], dtype="<i2").astype(np.float32)
        c = iq[0::2] + 1j * iq[1::2]
        times.append(ts)
        csis.append(np.fft.fftshift(c))
        rssis.append(rssi)
    if not csis:
        return None, macs
    # keep only the most common subcarrier count (one bandwidth)
    counts = {}
    for c in csis:
        counts[len(c)] = counts.get(len(c), 0) + 1
    n = max(counts, key=counts.get)
    keep = [i for i, c in enumerate(csis) if len(c) == n]
    t = np.array([times[i] for i in keep])
    return {
        "t": t - t[0],
        "csi": np.vstack([csis[i] for i in keep]),
        "rssi": np.array([rssis[i] for i in keep]),
        "nsub": n,
    }, macs


def occupancy(amp, thresh=0.25):
    """Per packet, which 20 MHz quarters carry energy, as a string like '1111' or '1000'."""
    n = amp.shape[1]
    q = max(1, n // 64)
    if q == 1:
        return np.array(["1"] * amp.shape[0])
    # median, not mean, so a single bright DC/leakage subcarrier can't make a quarter look "on"
    qm = np.stack([np.median(amp[:, i * 64:(i + 1) * 64], axis=1) for i in range(q)], axis=1)
    on = qm > thresh * qm.max(axis=1, keepdims=True)
    return np.array(["".join("1" if b else "0" for b in row) for row in on])


def select_frames(d, frames="auto", pattern=None):
    """
    Nexmon reports 80 MHz-sized CSI for every frame, but the AP sends some frames
    (beacons, control, low-rate data) at only 20 or 40 MHz. Those packets have energy
    in only part of the band, and mixing them with full-band packets makes the
    amplitude jump packet to packet. Keep one frame type and only the subcarriers
    it actually uses.
      frames='auto' : keep the most common occupancy pattern (or `pattern` if given)
      frames='full' : keep only packets using the whole band
      frames='all'  : keep everything (old behaviour)
    Returns (new_d, pattern_used, counts_dict).
    """
    amp = np.abs(d["csi"])
    occ = occupancy(amp)
    vals, cnts = np.unique(occ, return_counts=True)
    counts = dict(zip(vals.tolist(), cnts.tolist()))
    if frames == "all":
        return d, "all", counts
    if pattern is None:
        pattern = ("1" * len(vals[0])) if frames == "full" else vals[np.argmax(cnts)]
    keep = occ == pattern
    if keep.sum() == 0:
        return None, pattern, counts
    cols = np.zeros(d["nsub"], dtype=bool)
    for i, b in enumerate(pattern):
        if b == "1":
            cols[i * 64:(i + 1) * 64] = True
    out = dict(d)
    out["t"] = d["t"][keep] - d["t"][keep][0]
    out["csi"] = d["csi"][keep][:, cols]
    out["rssi"] = d["rssi"][keep]
    out["sub_idx"] = (np.arange(d["nsub"]) - d["nsub"] // 2)[cols]
    return out, pattern, counts


def active_subcarriers(amp):
    """
    Drop subcarriers that aren't real channel measurements:
      - guard/null subcarriers (near zero)
      - stuck ones (never change)
      - edge/DC ones that are zero in some packets and not others
        (legacy 802.11a frames use fewer subcarriers than HT/VHT frames)
    """
    med = np.median(amp, axis=0)
    s = amp.std(axis=0)
    ok = (med > 0.05 * np.median(med)) & (s > 1e-3 * (med + 1e-9))
    dropouts = (amp < 0.2 * (med + 1e-9)).mean(axis=0)
    ok &= dropouts < 0.02
    # DC leakage: a subcarrier far brighter than its neighbours
    ok &= med < 4 * np.median(med[ok]) if ok.any() else ok
    return ok


def moving_var(x, win):
    if len(x) < win:
        win = max(1, len(x))
    k = np.ones(win) / win
    xp = np.pad(x, (win // 2, win - 1 - win // 2), mode="edge")
    m = np.convolve(xp, k, mode="valid")
    m2 = np.convolve(xp * xp, k, mode="valid")
    return np.maximum(m2 - m * m, 0)


def main():
    ap = argparse.ArgumentParser(description="Plot Nexmon CSI captures")
    ap.add_argument("pcaps", nargs="+")
    ap.add_argument("--mac", help="only keep frames from this source MAC")
    ap.add_argument("--save", action="store_true", help="save PNGs instead of showing")
    ap.add_argument("--win", type=int, default=50, help="motion window in packets (default 50)")
    ap.add_argument("--frames", choices=["auto", "full", "all"], default="auto",
                    help="which frame type to keep (default auto = most common)")
    args = ap.parse_args()

    import matplotlib
    if args.save:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mac = args.mac.upper() if args.mac else None
    results = []
    for path in args.pcaps:
        d, macs = parse_capture(path, mac)
        print(f"\n== {path}")
        if macs:
            print("  CSI frames per source MAC:")
            for m, cnt in sorted(macs.items(), key=lambda x: -x[1])[:8]:
                print(f"    {m}  {cnt}")
        if d is None:
            print("  No CSI packets found (check the port-5500 capture and --mac).")
            continue
        total = len(d["t"])
        dur_all = d["t"][-1] if total > 1 else 0
        d, pat, counts = select_frames(d, args.frames)
        print("  Frame types (which 20 MHz quarters have signal, low->high):")
        for k, v in sorted(counts.items(), key=lambda x: -x[1]):
            mark = "  <- used" if k == pat else ""
            print(f"    {k}: {v} packets ({v / max(dur_all, 1e-9):.1f}/s){mark}")
        if d is None:
            print("  No packets of the selected frame type.")
            continue
        dur = d["t"][-1] if len(d["t"]) > 1 else 0
        rate = len(d["t"]) / dur if dur > 0 else float("nan")
        print(f"  using {len(d['t'])} of {total} packets  duration={dur:.1f}s  rate={rate:.1f} pkt/s  "
              f"subcarriers used={d['csi'].shape[1]}  mean RSSI={d['rssi'].mean():.1f} dBm")
        np.save(os.path.splitext(path)[0] + "_csi.npy", d["csi"])
        results.append((path, d))

    if not results:
        sys.exit(1)

    for path, d in results:
        amp = np.abs(d["csi"])
        active = active_subcarriers(amp)
        amp_a = amp[:, active]
        amp_db = 20 * np.log10(amp_a + 1e-9)
        sub_idx = d.get("sub_idx", np.arange(amp.shape[1]) - amp.shape[1] // 2)[active]

        # motion metric: cancel per-packet gain, then per-subcarrier normalize,
        # moving variance, averaged over subcarriers
        g = amp_a / (amp_a.mean(axis=1, keepdims=True) + 1e-9)
        norm = g / (g.mean(axis=0, keepdims=True) + 1e-9)
        motion = np.mean([moving_var(norm[:, k], args.win) for k in range(norm.shape[1])], axis=0)

        fig, axs = plt.subplots(3, 1, figsize=(11, 9), sharex=True,
                                gridspec_kw={"height_ratios": [2, 1, 1]})
        fig.suptitle(os.path.basename(path))
        axs[0].pcolormesh(d["t"], np.arange(amp_db.shape[1]), amp_db.T, cmap="viridis",
                          shading="nearest", rasterized=True)
        ticks = np.linspace(0, amp_db.shape[1] - 1, 6).astype(int)
        axs[0].set_yticks(ticks)
        axs[0].set_yticklabels([str(sub_idx[i]) for i in ticks])
        axs[0].set_ylabel("Subcarrier")
        axs[0].set_title("CSI amplitude (dB)")
        picks = np.linspace(0, amp_a.shape[1] - 1, 4).astype(int)
        for k in picks:
            axs[1].plot(d["t"], amp_a[:, k], lw=0.8, label=f"sc {sub_idx[k]}")
        axs[1].set_ylabel("Amplitude")
        axs[1].legend(loc="upper right", fontsize=8, ncol=4)
        axs[2].plot(d["t"], motion, lw=1)
        axs[2].set_ylabel("Motion score")
        axs[2].set_xlabel("Time (s)")
        fig.tight_layout()
        if args.save:
            out = os.path.splitext(path)[0] + "_csi.png"
            fig.savefig(out, dpi=120)
            print(f"  saved {out}")

    if len(results) > 1:
        fig, ax = plt.subplots(figsize=(8, 4))
        names, scores = [], []
        for path, d in results:
            amp = np.abs(d["csi"])
            a = amp[:, active_subcarriers(amp)]
            g = a / (a.mean(axis=1, keepdims=True) + 1e-9)
            norm = g / (g.mean(axis=0, keepdims=True) + 1e-9)
            scores.append(np.mean(np.var(norm, axis=0)))
            names.append(os.path.basename(path))
        ax.bar(names, scores)
        ax.set_ylabel("Mean normalized amplitude variance")
        ax.set_title("Motion comparison between captures")
        fig.tight_layout()
        if args.save:
            fig.savefig("comparison.png", dpi=120)
            print("\nsaved comparison.png")
        for n, s in zip(names, scores):
            print(f"  {n}: motion score {s:.5f}")

    if not args.save:
        plt.show()


if __name__ == "__main__":
    main()
