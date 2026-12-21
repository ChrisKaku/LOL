import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class TemporalHighlightNet(nn.Module):
    def __init__(self, in_dim=512, hidden_dim=256, nhead=4, num_layers=2, dropout=0.3, max_clips=75):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.local_conv = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
        )
        self.pos_emb = nn.Parameter(torch.randn(1, max_clips, hidden_dim) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=nhead,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.head_cls = nn.Linear(hidden_dim, 1)
        self.head_sal = nn.Linear(hidden_dim, 1)

    def forward(self, x, mask):
        h = self.proj(x)
        h_conv = self.local_conv(h.transpose(1, 2)).transpose(1, 2)
        h = h + h_conv + self.pos_emb[:, : x.size(1), :]
        pad_mask = mask == 0
        h = self.encoder(h, src_key_padding_mask=pad_mask)
        logits = self.head_cls(h).squeeze(-1)
        sal_pred = torch.sigmoid(self.head_sal(h).squeeze(-1))
        return logits, sal_pred


def probs_to_intervals(
    probs,
    clip_sec=2.0,
    threshold=0.5,
    smooth_k=3,
    merge_gap=4.0,
    min_dur=4.0,
    pad_before=2.0,
    pad_after=2.0,
    max_dur=None,
):
    probs = np.asarray(probs, dtype=np.float32)
    if len(probs) == 0:
        return []
    if smooth_k > 1 and len(probs) >= smooth_k:
        kernel = np.ones(smooth_k, dtype=np.float32) / smooth_k
        smoothed = np.convolve(probs, kernel, mode="same")
    else:
        smoothed = probs.copy()

    active = smoothed >= threshold
    raw_windows = []
    start_idx = None
    for i, flag in enumerate(active):
        if flag and start_idx is None:
            start_idx = i
        elif not flag and start_idx is not None:
            raw_windows.append((start_idx * clip_sec, i * clip_sec))
            start_idx = None
    if start_idx is not None:
        raw_windows.append((start_idx * clip_sec, len(active) * clip_sec))

    merged = []
    for s, e in raw_windows:
        if merged and s - merged[-1][1] <= merge_gap:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))

    limit = float(max_dur) if max_dur is not None else len(probs) * clip_sec
    final_windows = []
    for s, e in merged:
        if (e - s) < min_dur:
            continue
        ns = max(0.0, s - pad_before)
        ne = min(limit, e + pad_after)
        if final_windows and ns <= final_windows[-1][1]:
            final_windows[-1] = (final_windows[-1][0], max(final_windows[-1][1], ne))
        else:
            final_windows.append((ns, ne))
    return final_windows


def calc_iou(win_a, win_b):
    inter = max(0.0, min(win_a[1], win_b[1]) - max(win_a[0], win_b[0]))
    union = (win_a[1] - win_a[0]) + (win_b[1] - win_b[0]) - inter
    return inter / union if union > 0 else 0.0


def load_s16_matches(jsonl_path: Path):
    records = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            feat = np.load(row["feat_path"])["features"].astype(np.float32)
            norms = np.linalg.norm(feat, axis=-1, keepdims=True)
            feat = feat / (norms + 1e-6)
            T = len(feat)
            y_bin = np.zeros(T, dtype=np.float32)
            for cid in row["relevant_clip_ids"]:
                if 0 <= cid < T:
                    y_bin[cid] = 1.0
            # Soft target for saliency head (smoothed highlight density)
            y_sal = np.convolve(y_bin, np.array([0.2, 0.6, 0.2], dtype=np.float32), mode="same")
            records.append({
                "match_id": row["match_id"],
                "series": row["series"],
                "feat": feat,
                "y_bin": y_bin,
                "y_sal": y_sal,
                "length": T,
                "windows": row["relevant_windows"],
                "duration": T * 2.0,
            })
    return records


def load_legacy_2023_windows(dataset_dir: Path, max_clips=75):
    jp_list = [
        dataset_dir / "Simple_query_data" / "highlight_train_release.jsonl",
        dataset_dir / "Complex_query_data" / "highlight_train_release.jsonl",
    ]
    complex_dir = dataset_dir / "Complex_query_data" / "features" / "clip_features"
    simple_dir = dataset_dir / "Simple_query_data" / "features" / "clip_features"
    vid_map = {}
    for jp in jp_list:
        if not jp.is_file():
            continue
        with open(jp, "r", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                vid = row["vid"]
                if vid not in vid_map:
                    vid_map[vid] = {"clip_scores": {}}
                cids = row.get("relevant_clip_ids", [])
                scores = row.get("saliency_scores", [])
                for idx, cid in enumerate(cids):
                    sal = float(np.mean(scores[idx])) / 4.0 if idx < len(scores) and scores[idx] else 0.5
                    vid_map[vid]["clip_scores"][cid] = max(vid_map[vid]["clip_scores"].get(cid, 0.0), sal)

    windows = []
    for vid, info in sorted(vid_map.items()):
        p = complex_dir / f"{vid}.npz"
        if not p.is_file():
            p = simple_dir / f"{vid}.npz"
        if not p.is_file():
            continue
        arr = np.load(p)["features"].astype(np.float32)
        arr = arr / (np.linalg.norm(arr, axis=-1, keepdims=True) + 1e-6)
        T = min(len(arr), max_clips)
        y_bin = np.zeros(T, dtype=np.float32)
        y_sal = np.zeros(T, dtype=np.float32)
        for cid, sal in info["clip_scores"].items():
            if 0 <= cid < T:
                y_bin[cid] = 1.0
                y_sal[cid] = float(sal)
        windows.append({"feat": arr[:T], "y_bin": y_bin, "y_sal": y_sal, "length": T})
    return windows


def slice_matches_to_windows(matches, window_size=75, stride=37, min_len=30):
    samples = []
    for m in matches:
        T = m["length"]
        starts = list(range(0, max(1, T - window_size + 1), stride))
        if T > window_size and starts[-1] + window_size < T:
            starts.append(T - window_size)
        for s in starts:
            e = min(s + window_size, T)
            if (e - s) < min_len:
                continue
            samples.append({
                "feat": m["feat"][s:e],
                "y_bin": m["y_bin"][s:e],
                "y_sal": m["y_sal"][s:e],
                "length": e - s,
            })
    return samples


class WindowDataset(Dataset):
    def __init__(self, samples, max_clips=75):
        self.samples = samples
        self.max_clips = max_clips

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        T = s["length"]
        D = s["feat"].shape[-1]
        pad_feat = np.zeros((self.max_clips, D), dtype=np.float32)
        pad_bin = np.zeros(self.max_clips, dtype=np.float32)
        pad_sal = np.zeros(self.max_clips, dtype=np.float32)
        mask = np.zeros(self.max_clips, dtype=np.float32)
        pad_feat[:T] = s["feat"]
        pad_bin[:T] = s["y_bin"]
        pad_sal[:T] = s["y_sal"]
        mask[:T] = 1.0
        return (
            torch.from_numpy(pad_feat),
            torch.from_numpy(pad_bin),
            torch.from_numpy(pad_sal),
            torch.from_numpy(mask),
        )


def predict_full_match(model, feat, device, window_size=75, stride=37):
    T = len(feat)
    prob_sum = np.zeros(T, dtype=np.float32)
    prob_cnt = np.zeros(T, dtype=np.float32)
    model.eval()
    with torch.no_grad():
        starts = list(range(0, max(1, T - window_size + 1), stride))
        if T > window_size and starts[-1] + window_size < T:
            starts.append(T - window_size)
        for s in starts:
            e = min(s + window_size, T)
            chunk = feat[s:e]
            cur_len = len(chunk)
            pad_feat = np.zeros((1, window_size, chunk.shape[-1]), dtype=np.float32)
            mask = np.zeros((1, window_size), dtype=np.float32)
            pad_feat[0, :cur_len] = chunk
            mask[0, :cur_len] = 1.0
            logits, _ = model(torch.from_numpy(pad_feat).to(device), torch.from_numpy(mask).to(device))
            probs = torch.sigmoid(logits)[0, :cur_len].cpu().numpy()
            prob_sum[s:e] += probs
            prob_cnt[s:e] += 1.0
    return prob_sum / np.maximum(prob_cnt, 1.0)


def eval_full_matches(model, val_matches, device, threshold=0.5, window_size=75):
    all_probs = []
    all_targets = []
    per_match = []
    gt_total = 0
    gt_hit_05 = 0

    for m in val_matches:
        probs = predict_full_match(model, m["feat"], device, window_size=window_size, stride=37)
        y = m["y_bin"].astype(int)
        all_probs.append(probs)
        all_targets.append(y)
        pred_wins = probs_to_intervals(
            probs, clip_sec=2.0, threshold=threshold, smooth_k=3, merge_gap=4.0, min_dur=4.0, pad_before=0.0, pad_after=0.0, max_dur=m["duration"]
        )
        for gw in m["windows"]:
            gt_total += 1
            best_iou = max((calc_iou(pw, gw) for pw in pred_wins), default=0.0)
            if best_iou >= 0.5:
                gt_hit_05 += 1
        per_match.append({"match_id": m["match_id"], "probs": probs, "y_bin": y, "pred_windows": pred_wins, "gt_windows": m["windows"]})

    pf = np.concatenate(all_probs)
    tf = np.concatenate(all_targets)
    pb = (pf >= threshold).astype(int)
    tp = int(((pb == 1) & (tf == 1)).sum())
    tn = int(((pb == 0) & (tf == 0)).sum())
    fp = int(((pb == 1) & (tf == 0)).sum())
    fn = int(((pb == 0) & (tf == 1)).sum())
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    acc = (tp + tn) / max(len(tf), 1)
    order = np.argsort(-pf)
    st = tf[order]
    ap = float(((np.cumsum(st) / (np.arange(len(st)) + 1)) * st).sum() / max(tf.sum(), 1))
    seg_rec_05 = gt_hit_05 / max(gt_total, 1)
    return {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "ap": ap,
        "seg_rec_05": seg_rec_05,
        "pred_pos_rate": float(pb.mean()),
        "gt_pos_rate": float(tf.mean()),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    }, per_match


def train_experiment(mode_name, train_samples, val_matches, device, ckpt_init=None, epochs=30, lr=3e-4, pos_weight_cap=3.0):
    set_seed(42)
    train_ds = WindowDataset(train_samples, max_clips=75)
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)

    train_pos = sum(int(s["y_bin"].sum()) for s in train_samples)
    train_tot = sum(s["length"] for s in train_samples)
    raw_pw = (train_tot - train_pos) / max(train_pos, 1)
    pw_val = min(raw_pw, pos_weight_cap)

    model = TemporalHighlightNet(in_dim=512, hidden_dim=256, nhead=4, num_layers=2, dropout=0.3, max_clips=75).to(device)
    if ckpt_init is not None:
        model.load_state_dict(ckpt_init["state"])

    bce_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pw_val], device=device), reduction="none")
    sal_fn = nn.SmoothL1Loss(reduction="none")
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_ap = -1.0
    best_state = None
    history = []

    for ep in range(1, epochs + 1):
        model.train()
        tot_loss = 0.0
        tot_clips = 0
        for x, yb, ys, mask in train_loader:
            x, yb, ys, mask = x.to(device), yb.to(device), ys.to(device), mask.to(device)
            logits, sal_pred = model(x, mask)
            l_cls = (bce_fn(logits, yb) * mask).sum() / mask.sum()
            l_sal = (sal_fn(sal_pred, ys) * mask).sum() / mask.sum()
            loss = l_cls + 0.5 * l_sal
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            bc = int(mask.sum().item())
            tot_loss += loss.item() * bc
            tot_clips += bc
        scheduler.step()

        val_m, _ = eval_full_matches(model, val_matches, device, threshold=0.5)
        history.append({"epoch": ep, "train_loss": tot_loss / max(tot_clips, 1), **{f"val_{k}": v for k, v in val_m.items()}})
        if val_m["ap"] > best_ap:
            best_ap = val_m["ap"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    # Sweep best threshold on val matches
    best_thr, best_f1, best_metrics, best_preds = 0.5, -1.0, None, None
    for thr in np.arange(0.30, 0.86, 0.05):
        m, preds = eval_full_matches(model, val_matches, device, threshold=float(thr))
        if m["f1"] > best_f1:
            best_f1 = m["f1"]
            best_thr = float(round(thr, 2))
            best_metrics = m
            best_preds = preds
    best_metrics["best_threshold"] = best_thr
    best_metrics["pos_weight_used"] = round(pw_val, 3)
    best_metrics["mode"] = mode_name
    print(
        f"[{mode_name}] Best AP={best_metrics['ap']:.4f} | F1={best_metrics['f1']:.4f} "
        f"(P={best_metrics['precision']:.3f}, R={best_metrics['recall']:.3f}) | "
        f"SegRec@0.5={best_metrics['seg_rec_05']:.4f} | thr={best_thr:.2f} | "
        f"pred_pos={best_metrics['pred_pos_rate']:.1%} vs gt={best_metrics['gt_pos_rate']:.1%}",
        flush=True,
    )
    return model, best_state, best_metrics, best_preds, pd.DataFrame(history)


def main():
    root = Path.cwd()
    s16_dir = root / "outputs" / "s16_dataset"
    out_dir = root / "outputs" / "s16_model"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_matches = load_s16_matches(s16_dir / "s16_train.jsonl")
    val_matches = load_s16_matches(s16_dir / "s16_val.jsonl")
    s16_train_wins = slice_matches_to_windows(train_matches, window_size=75, stride=37, min_len=30)
    print(f"S16 Train: {len(train_matches)} matches -> {len(s16_train_wins)} windows | Val: {len(val_matches)} matches", flush=True)

    legacy_ckpt = torch.load(root / "outputs" / "highlight_model.pt", map_location="cpu", weights_only=False)
    legacy_model = TemporalHighlightNet(in_dim=512, hidden_dim=256, nhead=4, num_layers=2, dropout=0.3, max_clips=75).to(device)
    legacy_model.load_state_dict({k: v.to(device) for k, v in legacy_ckpt["state"].items()})
    base_m, _ = eval_full_matches(legacy_model, val_matches, device, threshold=0.5)
    print(
        f"[baseline_2023 @ thr=0.50] AP={base_m['ap']:.4f} | F1={base_m['f1']:.4f} "
        f"(P={base_m['precision']:.3f}, R={base_m['recall']:.3f}) | pred_pos={base_m['pred_pos_rate']:.1%}",
        flush=True,
    )

    legacy_wins = load_legacy_2023_windows(root / "lol-highlight-dataset-main", max_clips=75)
    mixed_wins = s16_train_wins + legacy_wins
    print(f"Mixed Train windows: {len(mixed_wins)} ({len(s16_train_wins)} S16 + {len(legacy_wins)} 2023)", flush=True)

    results = []
    # 1. S16 from scratch
    res1 = train_experiment("s16_scratch", s16_train_wins, val_matches, device, ckpt_init=None, epochs=30, lr=3e-4, pos_weight_cap=3.0)
    results.append(res1)
    # 2. Fine-tune from 2023 checkpoint
    res2 = train_experiment("s16_finetune", s16_train_wins, val_matches, device, ckpt_init=legacy_ckpt, epochs=25, lr=1e-4, pos_weight_cap=3.0)
    results.append(res2)
    # 3. Mixed 2023 + S16
    res3 = train_experiment("mixed_2023_s16", mixed_wins, val_matches, device, ckpt_init=None, epochs=30, lr=3e-4, pos_weight_cap=3.0)
    results.append(res3)

    # Pick winner by val F1 (tie-break by AP)
    winner = max(results, key=lambda r: (r[2]["f1"], r[2]["ap"]))
    _, best_state, best_metrics, best_preds, hist_df = winner
    print(f"\nWinner model: {best_metrics['mode']} (F1={best_metrics['f1']:.4f}, AP={best_metrics['ap']:.4f})", flush=True)

    torch.save(
        {
            "state": best_state,
            "feature_mode": "clip_only",
            "in_dim": 512,
            "hidden_dim": 256,
            "nhead": 4,
            "num_layers": 2,
            "dropout": 0.3,
            "max_clips": 75,
            "clip_sec": 2.0,
            "trained_on": best_metrics["mode"],
        },
        out_dir / "highlight_model_s16.pt",
    )
    with open(out_dir / "metrics_s16.json", "w", encoding="utf-8") as f:
        json.dump(best_metrics, f, indent=2)
    with open(out_dir / "comparison_metrics.json", "w", encoding="utf-8") as f:
        json.dump({"baseline_2023": base_m, **{r[2]["mode"]: r[2] for r in results}}, f, indent=2)
    hist_df.to_csv(out_dir / "training_log_s16.csv", index=False)

    # Plot training curve + val timelines for the 4 unseen GEN vs BLG Finals matches
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    axes[0].plot(hist_df["epoch"], hist_df["train_loss"], label="Train Loss")
    axes[0].set_title(f"Training Loss ({best_metrics['mode']})")
    axes[0].set_xlabel("Epoch")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()
    axes[1].plot(hist_df["epoch"], hist_df["val_f1"], label="Val F1@0.5")
    axes[1].plot(hist_df["epoch"], hist_df["val_ap"], label="Val AP")
    axes[1].plot(hist_df["epoch"], hist_df["val_seg_rec_05"], label="Val SegRec@0.5")
    axes[1].set_title("Unseen S16 Finals Validation Metrics")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylim(0, 1.0)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(out_dir / "s16_training_curves.png", dpi=200)
    plt.close(fig)

    fig, axes = plt.subplots(len(best_preds), 1, figsize=(15, 3.2 * len(best_preds)), sharex=False)
    if len(best_preds) == 1:
        axes = [axes]
    thr = best_metrics["best_threshold"]
    for ax, item in zip(axes, best_preds):
        t = np.arange(len(item["probs"])) * 2.0 / 60.0
        ax.plot(t, item["probs"], color="#1f77b4", linewidth=1.1, label="Pred Prob")
        ax.axhline(thr, color="red", linestyle="--", linewidth=1.0, label=f"Thr ({thr:.2f})")
        for idx_w, (gs, ge) in enumerate(item["gt_windows"]):
            ax.axvspan(gs / 60.0, ge / 60.0, color="green", alpha=0.22, label="GT Highlight" if idx_w == 0 else None)
        for idx_w, (ps, pe) in enumerate(item["pred_windows"]):
            ax.axvspan(ps / 60.0, pe / 60.0, color="orange", alpha=0.22, hatch="//", label="Predicted" if idx_w == 0 else None)
        ax.set_title(f"Unseen Finals Val: {item['match_id']}")
        ax.set_ylabel("Prob")
        ax.set_ylim(0, 1.05)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", ncol=4, fontsize=8)
    axes[-1].set_xlabel("Time (minutes)")
    plt.tight_layout()
    plt.savefig(out_dir / "s16_val_timelines.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
