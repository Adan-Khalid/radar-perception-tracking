"""Classify tracks as pedestrian, cyclist or car, and score on the validation day.

Data: data/cache/tracks_<sequence>.npz (scripts/build_track_dataset.py). Each track is cut into
windows of 30 frames (1 s), a new window every 10 frames. A window is labelled with the class of
the labelled object its track matched in at least 60 % of the window's frames; other windows
are left out. Training uses the tuning days, scoring the validation day (configs/split.yaml).

Models:
- random forest on 11 window features (speed, Doppler spread, size, points, range-corrected
  power, micro-Doppler bandwidth; radar_perception.features.WINDOW_FEATURES), the baseline;
- a small CNN on the micro-Doppler patch (30 frames x 255 Doppler bins, relative dB). The speed
  axis is mirrored at random during training, so moving towards or away looks the same.

Scores per window and per track (a track's class is the mean of its windows' probabilities):
macro-F1, accuracy and recall per class, and confusion matrices.
Outputs: reports/classification/<tag>/ (dataset.csv, metrics.csv, confusion_*.csv,
predictions_tracks.csv, settings.txt, micro_doppler_signatures.png, confusion_matrices.png).
Options: --patch-scale peak|noise, --early-stopping. Fixed seeds.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from matplotlib.colors import LinearSegmentedColormap
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, f1_score, recall_score
from sklearn.tree import DecisionTreeClassifier
from torch import nn

from radar_perception.cube import ProcessingConfig, speed_axis_m_per_s
from radar_perception.features import WINDOW_FEATURES, window_features
from radar_perception.labels import MAIN_CLASSES
from radar_perception.plotting import INK_SECONDARY, MAP_CMAP, use_style
from radar_perception.radar_config import RadarConfig

REPO = Path(__file__).resolve().parents[1]
CACHE = REPO / "data" / "cache"
FIGS = REPO / "reports" / "figures"
WINDOW, STRIDE, MIN_SHARE = 30, 10, 0.6
SEED = 0
FLOOR_DB = -40.0
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#fcfcfb", "#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#184f95", "#0d366b"]
)


def windows(seq: str, bin_m_per_s: float) -> list[dict]:
    d = dict(np.load(CACHE / f"tracks_{seq}.npz"))
    out = []
    if "track_id" not in d:  # no confirmed tracks in this sequence (nothing moving was tracked)
        return out
    for tid in np.unique(d["track_id"]):
        idx = np.nonzero(d["track_id"] == tid)[0]
        idx = idx[np.argsort(d["frame"][idx])]
        for start in range(0, len(idx) - WINDOW + 1, STRIDE):
            w = idx[start : start + WINDOW]
            codes = Counter(int(c) for c in d["class_code"][w] if c >= 0)
            if not codes:
                continue
            label, n = codes.most_common(1)[0]
            if n / WINDOW < MIN_SHARE:
                continue
            rows = {k: d[k][w] for k in ("radial_speed", "vx", "vy", "speed_spread", "points",
                                         "extent", "power_db", "range_m", "profile")}  # fmt: skip
            out.append({"sequence": seq, "track_id": int(tid), "start": int(d["frame"][w[0]]),
                        "label": label, "features": window_features(rows, bin_m_per_s),
                        "patch": d["profile"][w].astype(np.float32)})  # fmt: skip
    return out


class SignatureNet(nn.Module):
    def __init__(self, n_classes: int = 3):
        super().__init__()

        def block(i, o, k, pool):
            return nn.Sequential(nn.Conv2d(i, o, k, padding=(k[0] // 2, k[1] // 2)),
                                 nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(pool))  # fmt: skip

        self.features = nn.Sequential(
            block(1, 16, (3, 7), (1, 2)), block(16, 32, (3, 5), (2, 2)),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )  # fmt: skip
        self.head = nn.Linear(64, n_classes)

    def forward(self, x):
        return self.head(self.features(x).flatten(1))


def scale_patches(patches: np.ndarray, mode: str) -> np.ndarray:
    """Map patches (relative dB, peak 0, floor -40) to [0, 1].

    peak:  each frame relative to its own peak (weak objects show their noise floor),
    noise: each frame in dB above its own median (the noise floor, since most Doppler bins hold
           only noise), clipped to 0..40 dB, so only what stands out above the noise remains.
    """
    if mode == "peak":
        return (patches - FLOOR_DB) / -FLOOR_DB
    if mode == "noise":
        above = patches - np.median(patches, axis=-1, keepdims=True)
        return np.clip(above, 0.0, -FLOOR_DB) / -FLOOR_DB
    raise ValueError(f"unknown patch scaling {mode!r}")


def to_tensor(scaled: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(scaled)).float().unsqueeze(1)


def train_cnn(x, y, epochs=30, x_val=None, y_val=None) -> tuple[SignatureNet, list[float]]:
    """Train on scaled patches x. With x_val, also return the held-out loss after each epoch."""
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    net = SignatureNet(len(MAIN_CLASSES))
    counts = np.bincount(y, minlength=len(MAIN_CLASSES)).astype(float)
    weights = torch.tensor(
        counts.sum() / (len(counts) * np.maximum(counts, 1)), dtype=torch.float32
    )
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    xt, yt = to_tensor(x), torch.from_numpy(y).long()
    val_losses: list[float] = []
    if x_val is not None:
        xv, yv = to_tensor(x_val), torch.from_numpy(y_val).long()
    for epoch in range(epochs):
        net.train()
        order = rng.permutation(len(yt))
        total = 0.0
        for b in range(0, len(order), 64):
            i = torch.from_numpy(order[b : b + 64])
            xb = xt[i].clone()
            flip = torch.from_numpy(rng.random(len(i)) < 0.5)
            xb[flip] = torch.flip(xb[flip], dims=[-1])  # mirror the speed axis
            opt.zero_grad()
            loss = loss_fn(net(xb), yt[i])
            loss.backward()
            opt.step()
            total += loss.item() * len(i)
        if x_val is not None:
            net.eval()
            with torch.no_grad():
                val_losses.append(loss_fn(net(xv), yv).item())
        if epoch % 5 == 4 or epoch == epochs - 1:
            extra = f", held-out loss {val_losses[-1]:.3f}" if val_losses else ""
            train_loss = total / len(yt)
            print(f"  CNN epoch {epoch + 1}: training loss {train_loss:.3f}{extra}", flush=True)
    return net, val_losses


def predict_cnn(net: SignatureNet, x: np.ndarray) -> np.ndarray:
    net.eval()
    with torch.no_grad():
        logits = net(to_tensor(x))
        mirrored = net(torch.flip(to_tensor(x), dims=[-1]))  # average both speed directions
    return (torch.softmax(logits, 1) + torch.softmax(mirrored, 1)).numpy() / 2


def scores(y_true, y_pred) -> dict:
    rec = recall_score(y_true, y_pred, labels=range(3), average=None, zero_division=0)
    return {"macro_f1": round(float(f1_score(y_true, y_pred, labels=range(3), average="macro")), 3),
            "accuracy": round(float(np.mean(np.asarray(y_true) == np.asarray(y_pred))), 3),
            **{f"recall_{c}": round(float(r), 3) for c, r in zip(MAIN_CLASSES, rec, strict=True)},
            "n": len(y_true)}  # fmt: skip


def track_level(meta: list[dict], proba: np.ndarray):
    groups = defaultdict(list)
    for m, p in zip(meta, proba, strict=True):
        groups[(m["sequence"], m["track_id"])].append((m["label"], p))
    keys = sorted(groups)
    y = [Counter(lbl for lbl, _ in groups[k]).most_common(1)[0][0] for k in keys]
    pred = [int(np.argmax(np.mean([p for _, p in groups[k]], axis=0))) for k in keys]
    return keys, y, pred


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="tune_vs_validate")
    ap.add_argument("--epochs", type=int, default=30, help="CNN epochs (maximum if early stopping)")
    ap.add_argument("--patch-scale", choices=("peak", "noise"), default="peak")
    ap.add_argument(
        "--early-stopping", action="store_true",
        help="choose the CNN epochs by training on one tuning day and checking on the other",
    )  # fmt: skip
    ap.add_argument("--no-cnn", action="store_true", help="skip the CNN (parked, D18)")
    ap.add_argument(
        "--final", action="store_true",
        help="train on tuning and validation days, score the test day (run once)",
    )  # fmt: skip
    args = ap.parse_args(argv)
    cfg = RadarConfig.from_yaml(REPO / "configs" / "radar.yaml")
    pc = ProcessingConfig.from_yaml(REPO / "configs" / "pipeline.yaml")
    with open(REPO / "configs" / "split.yaml", encoding="utf-8") as f:
        split = yaml.safe_load(f)
    bin_w = cfg.speed_resolution_m_per_s
    out = REPO / "reports" / "classification" / args.tag

    train_days = split["tune"] + (split["validate"] if args.final else [])
    score_days = split["test"] if args.final else split["validate"]
    data = {"train": [], "validate": []}  # "validate" holds whichever day is scored
    for p in sorted(CACHE.glob("tracks_*.npz")):
        seq = p.stem.removeprefix("tracks_")
        part = "train" if seq[:10] in train_days else "validate" if seq[:10] in score_days else None
        if part:
            data[part] += windows(seq, bin_w)
    ds_rows = []
    for part, ws in data.items():
        for c, name in enumerate(MAIN_CLASSES):
            sel = [w for w in ws if w["label"] == c]
            ds_rows.append(
                {
                    "split": part,
                    "class": name,
                    "windows": len(sel),
                    "tracks": len({(w["sequence"], w["track_id"]) for w in sel}),
                }
            )
    write_csv(out / "dataset.csv", ds_rows)
    for r in ds_rows:
        print(r)

    tr, va = data["train"], data["validate"]
    y_tr = np.array([w["label"] for w in tr])
    y_va = np.array([w["label"] for w in va])
    models = {}
    rf = RandomForestClassifier(n_estimators=400, min_samples_leaf=2, n_jobs=-1,
                                class_weight="balanced_subsample", random_state=SEED)  # fmt: skip
    rf.fit(np.stack([w["features"] for w in tr]), y_tr)
    models["random forest, window features"] = rf.predict_proba(
        np.stack([w["features"] for w in va])
    )
    # Speed-only baseline: a depth-2 decision tree on the mean ground speed alone.
    speed_col = [WINDOW_FEATURES.index("ground_speed_mean")]
    tree = DecisionTreeClassifier(max_depth=2, class_weight="balanced", random_state=SEED)
    tree.fit(np.stack([w["features"] for w in tr])[:, speed_col], y_tr)
    models["speed only, depth-2 tree"] = tree.predict_proba(
        np.stack([w["features"] for w in va])[:, speed_col]
    )
    x_tr = scale_patches(np.stack([w["patch"] for w in tr]), args.patch_scale)
    x_va = scale_patches(np.stack([w["patch"] for w in va]), args.patch_scale)
    epochs = args.epochs
    if args.early_stopping and not args.no_cnn:  # held-out tuning day, never the validation day
        days = sorted({w["sequence"][:10] for w in tr})
        curves = []
        for day in days:
            fit = np.array([w["sequence"][:10] != day for w in tr])
            _, curve = train_cnn(x_tr[fit], y_tr[fit], args.epochs, x_tr[~fit], y_tr[~fit])
            curves.append(curve)
        mean_curve = np.mean(curves, axis=0)
        epochs = int(np.argmin(mean_curve)) + 1
        rows = []
        for e in range(args.epochs):
            row = {"epoch": e + 1}
            for d, c in zip(days, curves, strict=True):
                row[f"held_out_{d}"] = round(c[e], 4)
            row["mean"] = round(float(mean_curve[e]), 4)
            rows.append(row)
        write_csv(out / "inner_validation.csv", rows)
        print(f"early stopping: {epochs} epochs (lowest mean held-out loss)")
    if not args.no_cnn:
        net, _ = train_cnn(x_tr, y_tr, epochs)
        models["CNN, micro-Doppler patch"] = predict_cnn(net, x_va)
    settings = [f"patch_scale: {args.patch_scale}", f"epochs: {epochs}",
                f"early_stopping: {args.early_stopping}", f"cnn: {not args.no_cnn}",
                f"train days: {train_days}", f"scored days: {score_days}", ""]  # fmt: skip
    (out / "settings.txt").write_text("\n".join(settings), encoding="utf-8")

    metric_rows, track_rows, confusions = [], [], {}
    for name, proba in models.items():
        pred = proba.argmax(1)
        metric_rows.append({"model": name, "level": "window", **scores(y_va, pred)})
        keys, y_t, p_t = track_level(va, proba)
        metric_rows.append({"model": name, "level": "track", **scores(y_t, p_t)})
        confusions[name] = confusion_matrix(y_t, p_t, labels=range(3))
        for (seq, tid), yt, pt in zip(keys, y_t, p_t, strict=True):
            track_rows.append(
                {
                    "model": name,
                    "sequence": seq,
                    "track_id": tid,
                    "label": MAIN_CLASSES[yt],
                    "predicted": MAIN_CLASSES[pt],
                }
            )
        tag = {"random": "rf", "speed": "speed_tree", "CNN": "cnn"}[
            name.split(" ")[0].split(",")[0]
        ]
        write_csv(out / f"confusion_{tag}_track.csv",
                  [{"labelled": MAIN_CLASSES[i], **{MAIN_CLASSES[j]: int(confusions[name][i, j])
                    for j in range(3)}} for i in range(3)])  # fmt: skip
    write_csv(out / "metrics.csv", metric_rows)
    write_csv(out / "predictions_tracks.csv", track_rows)
    for r in metric_rows:
        print(r)
    importances = sorted(
        zip(WINDOW_FEATURES, rf.feature_importances_, strict=True), key=lambda t: -t[1]
    )
    write_csv(
        out / "rf_feature_importance.csv",
        [{"feature": f, "importance": round(float(v), 4)} for f, v in importances],
    )

    # Figures --------------------------------------------------------------------------------
    use_style()
    v_axis = speed_axis_m_per_s(cfg, pc)
    ref_name = "CNN, micro-Doppler patch" if "CNN, micro-Doppler patch" in models else (
        "random forest, window features")  # fmt: skip
    ref_p = models[ref_name]
    fig, axes = plt.subplots(1, 3, figsize=(9.0, 3.2), sharey=True, layout="constrained")
    for c, ax in enumerate(axes):  # the scored window the reference model is most sure of
        cand = [i for i, w in enumerate(va) if w["label"] == c]
        i = max(cand, key=lambda j: ref_p[j, c]) if cand else None
        if i is None:
            continue
        t = np.arange(WINDOW) / (1.0 / cfg.frame_period_s)
        ax.imshow(x_va[i].T, aspect="auto", cmap=MAP_CMAP, vmin=0, vmax=1,
                  extent=[t[0], t[-1], v_axis[0], v_axis[-1]])  # fmt: skip
        ax.set_title(f"{MAIN_CLASSES[c].capitalize()}")
        ax.set_xlabel("Time (s)")
        ax.grid(False)
    axes[0].set_ylabel("Radial speed (m/s)")
    fig.savefig(out / "micro_doppler_signatures.png")
    plt.close(fig)

    n_panels = len(confusions)
    day_word = "test day" if args.final else "validation day"
    fig, axes = plt.subplots(1, n_panels, figsize=(4.0 * n_panels, 3.6), layout="constrained")
    for ax, (name, cm) in zip(axes, confusions.items(), strict=True):
        share = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        ax.imshow(share, cmap=BLUES, vmin=0, vmax=1, origin="upper")
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", fontsize=9,
                        color="#ffffff" if share[i, j] > 0.55 else "#0b0b0b")  # fmt: skip
        ax.set_xticks(range(3), MAIN_CLASSES)
        ax.set_yticks(range(3), MAIN_CLASSES)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Labelled")
        f1 = next(
            r["macro_f1"] for r in metric_rows if r["model"] == name and r["level"] == "track"
        )
        ax.set_title(f"{name}\nmacro-F1 {f1:.2f} (tracks, {day_word})")
        ax.grid(False)
        ax.tick_params(colors=INK_SECONDARY)
    fig.savefig(out / "confusion_matrices.png")
    plt.close(fig)
    print(f"wrote {out.relative_to(REPO)} (tables and the two figures)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
