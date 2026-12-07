#!/usr/bin/env python3
"""
csi_zones.py - Train and test a zone classifier on Nexmon CSI captures.

Put this file in the same folder as csi_plot.py and your .pcap files.

Name recordings  <label>_<run>.pcap   e.g.
    zone1_a.pcap zone1_b.pcap ... zone4_e.pcap  empty_a.pcap ... empty_e.pcap
The part before "_" is the label (zone1, zone2, empty, ...).
The part after "_" is the run (a, b, c, ...). Same run letter = recorded in the same round.

Usage:
    python csi_zones.py *.pcap --mac E8:94:F6:91:4B:1F
    python csi_zones.py zone*.pcap empty*.pcap --mac E8:94:F6:91:4B:1F --window 1.0
    python csi_zones.py *.pcap --mac ... --predict test_unknown.pcap

How it tests (honest evaluation):
    Leave-one-run-out. It trains on every run except one (e.g. a,b,c,d), tests on the
    held-out run (e), then repeats for each run. The model never sees the test
    recordings during training.

Outputs:
    - accuracy per held-out run and overall
    - per-zone precision/recall
    - confusion_matrix.png   (rows = true zone, columns = predicted zone)
    - feature_importance.png (which parts of the spectrum matter most)

Needs: numpy, matplotlib, scikit-learn
"""
import argparse
import glob
import os
import sys

import numpy as np

try:
    from csi_plot import parse_capture, select_frames, active_subcarriers
except ImportError:
    sys.exit("csi_plot.py must be in the same folder as csi_zones.py")


def label_and_run(path):
    stem = os.path.splitext(os.path.basename(path))[0]
    if "_" in stem:
        label, run = stem.rsplit("_", 1)
    else:
        label, run = stem, "a"
    return label, run


def window_features(amp, t, win_s, n_bins):
    """
    amp: packets x active_subcarriers (linear amplitude)
    Returns features per time window.
    Per packet, amplitude is divided by its mean to cancel automatic gain changes.
    Subcarriers are grouped into n_bins bands; per band we take the mean shape
    and how much it fluctuates in the window, plus one overall motion value.
    """
    norm = amp / (amp.mean(axis=1, keepdims=True) + 1e-9)
    bands = np.array_split(np.arange(norm.shape[1]), n_bins)
    banded = np.stack([norm[:, b].mean(axis=1) for b in bands], axis=1)  # packets x bins

    feats = []
    if len(t) == 0:
        return np.empty((0, 2 * n_bins + 1))
    edges = np.arange(t[0], t[-1] + win_s, win_s)
    for lo in edges:
        m = (t >= lo) & (t < lo + win_s)
        if m.sum() < 10:  # skip windows with too few packets
            continue
        w = banded[m]
        mean = w.mean(axis=0)
        std = w.std(axis=0)
        motion = np.mean(np.std(norm[m], axis=0))
        feats.append(np.concatenate([mean, std, [motion]]))
    return np.array(feats)


def load(paths, mac, win_s, n_bins, active_mask=None, nsub=None, frames="auto", pattern=None):
    """pattern: frame type to keep in every file (decided from all files if None)."""
    X, y, g, info = [], [], [], []
    parsed = []
    for p in paths:
        d, _ = parse_capture(p, mac)
        if d is None:
            print(f"  skip {os.path.basename(p)}: no CSI packets")
            continue
        parsed.append((p, d))
    if pattern is None and frames != "all" and parsed:
        # same frame type for every recording: the most common one overall
        tot = {}
        for _, d in parsed:
            _, _, c = select_frames(d, "all")
            for k, v in c.items():
                tot[k] = tot.get(k, 0) + v
        pattern = ("1" * len(next(iter(tot)))) if frames == "full" else max(tot, key=tot.get)
        print(f"Frame type used for all recordings: {pattern}  (counts over all files: {tot})")
    for p, d in parsed:
        label, run = label_and_run(p)
        if nsub is None:
            nsub = d["nsub"]
        if d["nsub"] != nsub:
            print(f"  skip {os.path.basename(p)}: {d['nsub']} subcarriers (expected {nsub})")
            continue
        if frames != "all":
            d, _, _ = select_frames(d, frames, pattern)
            if d is None or len(d["t"]) < 20:
                print(f"  skip {os.path.basename(p)}: too few packets of type {pattern}")
                continue
        amp = np.abs(d["csi"])
        if active_mask is None:
            active_mask = active_subcarriers(amp)
        f = window_features(amp[:, active_mask], d["t"], win_s, n_bins)
        if len(f) == 0:
            print(f"  skip {os.path.basename(p)}: too short")
            continue
        X.append(f)
        y += [label] * len(f)
        g += [run] * len(f)
        info.append((os.path.basename(p), label, run, len(d["t"]), len(f)))
    if not X:
        return None, None, None, info, active_mask, nsub, pattern
    return np.vstack(X), np.array(y), np.array(g), info, active_mask, nsub, pattern


def main():
    ap = argparse.ArgumentParser(description="Zone classifier for Nexmon CSI")
    ap.add_argument("pcaps", nargs="+", help="training recordings (wildcards OK)")
    ap.add_argument("--mac", help="AP MAC to keep (recommended)")
    ap.add_argument("--window", type=float, default=1.0, help="window length in seconds (default 1.0)")
    ap.add_argument("--bins", type=int, default=32, help="number of subcarrier bands (default 32)")
    ap.add_argument("--predict", nargs="*", help="unlabeled recordings to classify after training")
    ap.add_argument("--frames", choices=["auto", "full", "all"], default="auto",
                    help="which frame type to keep (default auto = most common)")
    args = ap.parse_args()

    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paths = []
    for p in args.pcaps:
        paths += glob.glob(p) if any(c in p for c in "*?[") else [p]
    paths = sorted(set(paths))
    if args.predict:
        paths = [p for p in paths if os.path.basename(p) not in {os.path.basename(q) for q in args.predict}]
    mac = args.mac.upper() if args.mac else None

    print(f"Loading {len(paths)} recordings...")
    X, y, g, info, mask, nsub, pattern = load(paths, mac, args.window, args.bins, frames=args.frames)
    if X is None:
        sys.exit("No usable recordings. Check file names, --mac, and that the captures contain CSI.")

    print(f"\n{'file':<22}{'label':<10}{'run':<5}{'packets':>8}{'windows':>9}")
    for f, lab, run, n, w in info:
        print(f"{f:<22}{lab:<10}{run:<5}{n:>8}{w:>9}")

    labels = sorted(str(v) for v in set(y))
    runs = sorted(str(v) for v in set(g))
    print(f"\nLabels: {labels}")
    print(f"Runs:   {runs}   |  windows: {len(y)}  |  features per window: {X.shape[1]}")
    if len(labels) < 2:
        sys.exit("Need at least 2 different labels (e.g. zone1 and zone2).")
    if len(runs) < 2:
        sys.exit("Need at least 2 runs (e.g. _a and _b) so one can be held out for testing.")

    def model():
        return RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=-1)

    all_true, all_pred = [], []
    print("\nLeave-one-run-out results:")
    for r in runs:
        tr, te = g != r, g == r
        if len(set(y[tr])) < 2 or te.sum() == 0:
            continue
        clf = model().fit(X[tr], y[tr])
        pred = clf.predict(X[te])
        acc = accuracy_score(y[te], pred)
        print(f"  test on run '{r}': accuracy {acc*100:5.1f}%  ({te.sum()} windows)")
        all_true += list(y[te])
        all_pred += list(pred)

    overall = accuracy_score(all_true, all_pred)
    chance = 1 / len(labels)
    print(f"\nOVERALL accuracy: {overall*100:.1f}%   (random guessing would be {chance*100:.1f}%)")
    print("\nPer-label results:")
    print(classification_report(all_true, all_pred, labels=labels, zero_division=0))

    cm = confusion_matrix(all_true, all_pred, labels=labels)
    cm_pct = cm / cm.sum(axis=1, keepdims=True).clip(min=1) * 100
    fig, ax = plt.subplots(figsize=(1.2 * len(labels) + 3, 1.0 * len(labels) + 2.5))
    im = ax.imshow(cm_pct, cmap="Blues", vmin=0, vmax=100)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Zone classification (overall {overall*100:.1f}%)")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{cm_pct[i, j]:.0f}%", ha="center", va="center",
                    color="white" if cm_pct[i, j] > 50 else "black", fontsize=9)
    fig.colorbar(im, ax=ax, label="% of true label")
    fig.tight_layout()
    fig.savefig("confusion_matrix.png", dpi=130)
    print("Saved confusion_matrix.png")

    # final model on everything, feature importance
    clf = model().fit(X, y)
    imp = clf.feature_importances_
    b = args.bins
    fig, ax = plt.subplots(figsize=(9, 3.5))
    ax.bar(np.arange(b) - 0.2, imp[:b], width=0.4, label="band mean (shape)")
    ax.bar(np.arange(b) + 0.2, imp[b:2 * b], width=0.4, label="band fluctuation")
    ax.set_xlabel("Subcarrier band (low to high frequency)")
    ax.set_ylabel("Importance")
    ax.set_title(f"Feature importance (motion feature: {imp[-1]:.3f})")
    ax.legend()
    fig.tight_layout()
    fig.savefig("feature_importance.png", dpi=130)
    print("Saved feature_importance.png")

    if args.predict:
        print("\nPredictions for new recordings:")
        for p in args.predict:
            Xp, _, _, _, _, _, _ = load([p], mac, args.window, args.bins, mask, nsub,
                                        frames=args.frames, pattern=pattern)
            if Xp is None:
                print(f"  {p}: no usable CSI")
                continue
            pred = clf.predict(Xp)
            vals, counts = np.unique(pred, return_counts=True)
            order = np.argsort(-counts)
            summary = ", ".join(f"{vals[i]} {counts[i]/len(pred)*100:.0f}%" for i in order)
            print(f"  {os.path.basename(p)}: most likely {vals[order[0]]}   ({summary})")


if __name__ == "__main__":
    main()
