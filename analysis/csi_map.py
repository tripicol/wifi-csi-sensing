#!/usr/bin/env python3
"""
csi_map.py - Map your CSI recordings onto the room.

Put this file in the same folder as csi_plot.py, csi_zones.py, your .pcap files
and a coordinates file (positions.csv).

1) Measure positions with a tape measure from one corner of the room (x along one
   wall, y along the other, in metres) and write positions.csv like this:

       name,x,y
       room,8.0,6.0          <- optional: room size, for the plot outline
       AP,2.25,3.0
       Pi,5.75,3.0
       zone1,2.95,3.0
       zone2,4.0,3.0
       zone3,3.6,3.35
       zone4,5.0,2.55
       grid01,3.0,2.0        <- optional: extra spots for the sensitivity grid
       grid02,4.0,2.0
       ...

2) Name recordings  <name>_<round>.pcap  : zone1_a.pcap, empty_b.pcap, grid01_a.pcap ...
   ("empty" recordings are needed; "grid" spots need only one round each.)

3) Run:
       python csi_map.py --mac E8:94:F6:91:4B:1F

Makes (in this folder):
   map_fingerprints.png  average CSI shape for each zone and for the empty room
   map_features.png      every 1 s window of every zone recording, as dots on a 2D map
                          of the features (PCA): separate clouds = zones look different
   map_positions.png     floor plan: where the classifier places each held-out window
                          (trained on the other rounds), with the true zones marked
   map_grid.png          floor plan: how much standing at each grid spot changes the
                          signal compared with the empty room (only if grid spots exist)

Needs: numpy, matplotlib, scikit-learn
"""
import argparse
import contextlib
import csv
import glob
import io
import os
import sys

import numpy as np

try:
    from csi_plot import parse_capture, select_frames, active_subcarriers
    from csi_zones import load, label_and_run
except ImportError:
    sys.exit("csi_plot.py and csi_zones.py must be in the same folder as csi_map.py")

COLORS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00", "#56B4E9", "#F0E442", "#000000"]
EMPTY_COLOR = "#8c8c8c"


def read_positions(path):
    pos, room = {}, None
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            name = row["name"].strip()
            if not name:
                continue
            xy = (float(row["x"]), float(row["y"]))
            if name.lower() == "room":
                room = xy
            else:
                pos[name] = np.array(xy)
    ap = next((pos[k] for k in pos if k.lower() == "ap"), None)
    pi = next((pos[k] for k in pos if k.lower() == "pi"), None)
    return pos, room, ap, pi


def shape_profile(path, mac, pattern):
    """Average CSI shape of one recording: per-packet amplitude / its mean, in dB."""
    d, _ = parse_capture(path, mac)
    if d is None:
        return None, None
    d, _, _ = select_frames(d, "auto", pattern)
    if d is None or len(d["t"]) < 20:
        return None, None
    return d["sub_idx"], 20 * np.log10(np.abs(d["csi"]) + 1e-9)


def common_profiles(paths, mac, pattern):
    """Profiles for many recordings on one shared set of good subcarriers."""
    raw = {}
    for p in paths:
        sub, db = shape_profile(p, mac, pattern)
        if sub is not None:
            raw[p] = (sub, db)
    if not raw:
        return None, {}
    ref_sub = next(iter(raw.values()))[0]
    lin = np.vstack([10 ** (db / 20) for s, db in raw.values() if np.array_equal(s, ref_sub)])
    keep = active_subcarriers(lin)
    out = {}
    for p, (s, db) in raw.items():
        if not np.array_equal(s, ref_sub):
            continue
        a = 10 ** (db[:, keep] / 20)
        out[p] = (20 * np.log10(a / a.mean(axis=1, keepdims=True))).mean(axis=0)
    return ref_sub[keep], out


def draw_devices(ax, ap, pi):
    for xy, name, ha, dx in ((ap, "AP", "right", -5), (pi, "Pi", "left", 5)):
        if xy is not None:
            ax.plot(*xy, marker="s", ms=7, color="black", zorder=5)
            ax.annotate(name, xy, xytext=(dx, 6), textcoords="offset points", ha=ha, fontsize=8)
    if ap is not None and pi is not None:
        ax.plot([ap[0], pi[0]], [ap[1], pi[1]], ls="--", lw=0.8, color="black", zorder=1)


def main():
    ap_ = argparse.ArgumentParser(description="Map CSI zone and grid recordings onto the room")
    ap_.add_argument("--positions", default="positions.csv")
    ap_.add_argument("--mac", help="AP MAC to keep (recommended)")
    ap_.add_argument("--window", type=float, default=1.0)
    args = ap_.parse_args()

    from sklearn.decomposition import PCA
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import StandardScaler
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not os.path.exists(args.positions):
        sys.exit(f"{args.positions} not found - see the instructions at the top of this script")
    pos, room, ap_xy, pi_xy = read_positions(args.positions)
    mac = args.mac.upper() if args.mac else None
    zones = sorted(k for k in pos if k.lower().startswith("zone"))
    grids = sorted(k for k in pos if k.lower().startswith("grid"))
    allp = sorted(glob.glob("*.pcap"))
    by_label = {}
    for p in allp:
        lab, run = label_and_run(p)
        by_label.setdefault(lab, []).append(p)
    if "empty" not in by_label:
        sys.exit("No empty_<round>.pcap recordings found: they are the reference for the maps.")
    missing = [z for z in zones if z not in by_label]
    if missing:
        print("No recordings for:", ", ".join(missing))
    zones = [z for z in zones if z in by_label]
    colors = {z: COLORS[i % len(COLORS)] for i, z in enumerate(zones)}
    colors["empty"] = EMPTY_COLOR

    # ---- features for zone + empty recordings (same as csi_zones.py)
    zpaths = [p for lab in zones + ["empty"] for p in by_label[lab]]
    with contextlib.redirect_stdout(io.StringIO()):
        X, y, g, info, mask, nsub, pattern = load(zpaths, mac, args.window, 32)
    if X is None:
        sys.exit("No usable CSI in the zone recordings (check --mac).")
    print(f"Frame type used: {pattern}   windows: {len(y)}   rounds: {sorted(set(g))}")

    # ---- 1. fingerprints
    sub, prof = common_profiles(zpaths, mac, pattern)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for lab in ["empty"] + zones:
        ps = [prof[p] for p in by_label[lab] if p in prof]
        if not ps:
            continue
        m = np.mean(ps, axis=0)
        for one in ps:
            ax.plot(sub, one, color=colors[lab], lw=0.5, alpha=0.35)
        ax.plot(sub, m, color=colors[lab], lw=2.0 if lab != "empty" else 2.6,
                label=f"{lab} ({len(ps)} rounds)")
    ax.set_xlabel("Subcarrier")
    ax.set_ylabel("Relative amplitude (dB)")
    ax.set_title("Average CSI shape per zone (thin lines: single rounds)", loc="left")
    ax.legend(frameon=False, fontsize=8, ncol=3)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig("map_fingerprints.png", dpi=200)
    plt.close(fig)
    print("Saved map_fingerprints.png")

    # ---- 2. feature map (PCA)
    Z = PCA(n_components=2, random_state=0).fit_transform(StandardScaler().fit_transform(X))
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    for lab in ["empty"] + zones:
        m = y == lab
        ax.scatter(Z[m, 0], Z[m, 1], s=8, color=colors[lab], alpha=0.6, lw=0, label=lab)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("Feature direction 1 (PCA)")
    ax.set_ylabel("Feature direction 2 (PCA)")
    ax.set_title("Each dot = 1 s of data. Separate clouds = zones look different", loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=8, markerscale=2.5)
    fig.tight_layout()
    fig.savefig("map_features.png", dpi=200)
    plt.close(fig)
    print("Saved map_features.png")

    # ---- 3. estimated positions (leave-one-round-out)
    runs = sorted(set(g))
    if len(runs) >= 2 and len(zones) >= 2:
        est, true_lab, correct, total = [], [], 0, 0
        for r in runs:
            tr, te = g != r, g == r
            if len(set(y[tr])) < 2 or te.sum() == 0:
                continue
            clf = RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=-1).fit(X[tr], y[tr])
            P = clf.predict_proba(X[te])
            correct += (clf.predict(X[te]) == y[te]).sum()
            total += te.sum()
            zc = [i for i, c in enumerate(clf.classes_) if c in pos]
            if not zc:
                continue
            Pz = P[:, zc] / np.clip(P[:, zc].sum(axis=1, keepdims=True), 1e-9, None)
            centres = np.array([pos[clf.classes_[i]] for i in zc])
            for row, lab in zip(Pz, y[te]):
                if lab in pos:
                    est.append(row @ centres)
                    true_lab.append(lab)
        est, true_lab = np.array(est), np.array(true_lab)
        acc = correct / max(total, 1) * 100
        print(f"Zone classification (leave-one-round-out, incl. empty): {acc:.1f}% "
              f"(chance {100 / len(set(y)):.0f}%)")
        fig, ax = plt.subplots(figsize=(7, 5))
        if room:
            ax.add_patch(plt.Rectangle((0, 0), room[0], room[1], fill=False, lw=1.0, color="black"))
        for z in zones:
            m = true_lab == z
            if m.any():
                ax.scatter(est[m, 0], est[m, 1], s=9, color=colors[z], alpha=0.45, lw=0, zorder=3)
                err = np.linalg.norm(est[m] - pos[z], axis=1).mean()
                print(f"  {z}: mean distance of estimate from true spot {err:.2f} m")
            ax.plot(*pos[z], marker="x", ms=10, mew=2, color=colors[z], zorder=4)
            ax.annotate(z, pos[z], xytext=(0, -12), textcoords="offset points", ha="center",
                        va="top", fontsize=8, color=colors[z])
        draw_devices(ax, ap_xy, pi_xy)
        ax.set_aspect("equal")
        pts = np.array([pos[z] for z in zones] + [p for p in (ap_xy, pi_xy) if p is not None])
        lo, hi = pts.min(axis=0) - 0.8, pts.max(axis=0) + 0.8
        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(lo[1], hi[1])
        ax.set_xlabel("Room x (m)")
        ax.set_ylabel("Room y (m)")
        ax.set_title(f"Estimated positions of held-out windows ({acc:.0f}% correct zone)", loc="left", fontsize=10)
        fig.tight_layout()
        fig.savefig("map_positions.png", dpi=200)
        plt.close(fig)
        print("Saved map_positions.png")
    else:
        print("Need at least 2 rounds and 2 zones for map_positions.png")

    # ---- 4. sensitivity grid
    gspots = [k for k in grids if k in by_label]
    if gspots:
        gpaths = [p for k in gspots for p in by_label[k]] + by_label["empty"]
        gsub, gprof = common_profiles(gpaths, mac, pattern)
        empties = [gprof[p] for p in by_label["empty"] if p in gprof]
        ref = np.mean(empties, axis=0)
        floor = (np.mean([np.mean(np.abs(e - np.mean([o for o in empties if o is not e], axis=0)))
                          for e in empties]) if len(empties) > 1 else np.nan)
        vals = {k: np.mean([np.mean(np.abs(gprof[p] - ref)) for p in by_label[k] if p in gprof]) for k in gspots}
        print(f"Grid: change vs empty room (dB); empty-vs-empty noise floor ~{floor:.2f} dB")
        for k in gspots:
            print(f"  {k} at {pos[k]}: {vals[k]:.2f} dB")
        fig, ax = plt.subplots(figsize=(7, 5))
        if room:
            ax.add_patch(plt.Rectangle((0, 0), room[0], room[1], fill=False, lw=1.0, color="black"))
        xy = np.array([pos[k] for k in gspots])
        v = np.array([vals[k] for k in gspots])
        sc = ax.scatter(xy[:, 0], xy[:, 1], c=v, cmap="magma", s=650, vmin=0, edgecolors="black",
                        linewidths=0.5, zorder=3)
        for (xx, yy), val in zip(xy, v):
            ax.text(xx, yy, f"{val:.1f}", ha="center", va="center", fontsize=7, zorder=4,
                    color="white" if val < 0.6 * v.max() else "black")
        for z in zones:
            ax.plot(*pos[z], marker="x", ms=9, mew=2, color=colors[z], zorder=5)
        draw_devices(ax, ap_xy, pi_xy)
        cb = fig.colorbar(sc, ax=ax, shrink=0.8)
        cb.set_label("Change in CSI shape vs empty room (dB)")
        if not np.isnan(floor):
            cb.ax.axhline(floor, color="cyan", lw=1.5)
            ax.text(0.01, 0.01, f"cyan line on colour bar = empty-vs-empty noise ({floor:.2f} dB)",
                    transform=ax.transAxes, fontsize=7)
        ax.set_aspect("equal")
        ax.margins(0.12)
        ax.set_xlabel("Room x (m)")
        ax.set_ylabel("Room y (m)")
        ax.set_title("Where a standing person changes the signal (measured grid)", loc="left", fontsize=10)
        fig.tight_layout()
        fig.savefig("map_grid.png", dpi=200)
        plt.close(fig)
        print("Saved map_grid.png")
    else:
        print("No grid recordings (grid01_a.pcap ...) - skipping map_grid.png")


if __name__ == "__main__":
    main()
