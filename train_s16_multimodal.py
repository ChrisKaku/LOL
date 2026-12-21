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

from train_s16 import calc_iou, probs_to_intervals, set_seed, slice_matches_to_windows, WindowDataset


class MultimodalHighlightNet(nn.Module):
    """Tri-modal (CLIP Visual + Acoustic Prosody + Whisper Speech) 1D-Conv + Transformer."""

    def __init__(
        self,
        vis_dim=512,
        ac_dim=20,
        wh_dim=768,
        hidden_dim=256,
        nhead=4,
        num_layers=2,
        dropout=0.3,
        max_clips=75,
        use_ac=True,
        use_wh=True,
    ):
        super().__init__()
        self.vis_dim = vis_dim
        self.ac_dim = ac_dim if use_ac else 0
        self.wh_dim = wh_dim if use_wh else 0
        self.use_ac = use_ac
        self.use_wh = use_wh

        self.vis_proj = nn.Sequential(
            nn.Linear(vis_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        fused_in = hidden_dim
        if use_ac:
            self.aud_proj = nn.Sequential(
                nn.Linear(ac_dim, 64),
                nn.LayerNorm(64),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            fused_in += 64
        if use_wh:
            self.wh_proj = nn.Sequential(
                nn.Linear(wh_dim, 192),
                nn.LayerNorm(192),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            fused_in += 192

        self.fuse = nn.Sequential(
            nn.Linear(fused_in, hidden_dim),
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

    def forward(self, x, mask, modality_drop_p=0.0):
        # x layout: [vis (512), ac (0 or 20), wh (0 or 768)]
        parts = [self.vis_proj(x[:, :, : self.vis_dim])]
        offset = self.vis_dim

        drop_audio = self.training and modality_drop_p > 0.0 and (random.random() < modality_drop_p)

        if self.use_ac:
            xa = x[:, :, offset : offset + self.ac_dim]
            offset += self.ac_dim
            if drop_audio:
                xa = torch.zeros_like(xa)
            parts.append(self.aud_proj(xa))

        if self.use_wh:
            xw = x[:, :, offset : offset + self.wh_dim]
            if drop_audio:
                xw = torch.zeros_like(xw)
            parts.append(self.wh_proj(xw))

        h = self.fuse(torch.cat(parts, dim=-1))
        h = h + self.local_conv(h.transpose(1, 2)).transpose(1, 2) + self.pos_emb[:, : x.size(1), :]
        h = self.encoder(h, src_key_padding_mask=(mask == 0))
        return self.head_cls(h).squeeze(-1), torch.sigmoid(self.head_sal(h).squeeze(-1))


def load_multimodal_matches(jsonl_path: Path, ac_dir: Path, wh_dir: Path, use_ac=True, use_wh=True):
    records = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            mid = row["match_id"]
            vf = np.load(row["feat_path"])["features"].astype(np.float32)
            vf = vf / (np.linalg.norm(vf, axis=-1, keepdims=True) + 1e-6)
            feats = [vf]
            T = len(vf)

            if use_ac:
                af = np.load(ac_dir / f"{mid}_acoustic.npz")["acoustic"].astype(np.float32)
                af = np.clip(af, -10.0, 10.0)
                T = min(T, len(af))
                feats.append(af)
            if use_wh:
                wf = np.load(wh_dir / f"{mid}_whisper.npz")["whisper"].astype(np.float32)
                wf = wf / (np.linalg.norm(wf, axis=-1, keepdims=True) + 1e-6)
                T = min(T, len(wf))
                feats.append(wf)

            feat = np.concatenate([arr[:T] for arr in feats], axis=-1)
            y_bin = np.zeros(T, dtype=np.float32)
            for cid in row["relevant_clip_ids"]:
                if 0 <= cid < T:
                    y_bin[cid] = 1.0
            y_sal = np.convolve(y_bin, np.array([0.2, 0.6, 0.2], dtype=np.float32), mode="same")
            records.append({
                "match_id": mid,
                "series": row["series"],
                "feat": feat,
                "y_bin": y_bin,
                "y_sal": y_sal,
                "length": T,
                "windows": row["relevant_windows"],
                "duration": T * 2.0,
            })
    return records


def predict_full_mm(model, feat, device, window_size=75, stride=37):
    T = len(feat)
    ps, pc = np.zeros(T, dtype=np.float32), np.zeros(T, dtype=np.float32)
    model.eval()
    with torch.no_grad():
        starts = list(range(0, max(1, T - window_size + 1), stride))
        if T > window_size and starts[-1] + window_size < T:
            starts.append(T - window_size)
        for s in starts:
            e = min(s + window_size, T)
            chunk = feat[s:e]
            cur = len(chunk)
            pf = np.zeros((1, window_size, chunk.shape[-1]), dtype=np.float32)
            mk = np.zeros((1, window_size), dtype=np.float32)
            pf[0, :cur] = chunk
            mk[0, :cur] = 1.0
            logits, _ = model(torch.from_numpy(pf).to(device), torch.from_numpy(mk).to(device))
            ps[s:e] += torch.sigmoid(logits)[0, :cur].cpu().numpy()
            pc[s:e] += 1.0
    return ps / np.maximum(pc, 1.0)


def eval_mm(model, val_matches, device, threshold=0.5):
    ap_l, tf_l, per_match, hit, tot = [], [], [], 0, 0
    for m in val_matches:
        p = predict_full_mm(model, m["feat"], device)
        y = m["y_bin"].astype(int)
        ap_l.append(p)
        tf_l.append(y)
        pwins = probs_to_intervals(p, 2.0, threshold, 3, 4.0, 4.0, 0.0, 0.0, m["duration"])
        for gw in m["windows"]:
            tot += 1
            if max((calc_iou(pw, gw) for pw in pwins), default=0.0) >= 0.5:
                hit += 1
        per_match.append({"match_id": m["match_id"], "probs": p, "y_bin": y, "pred_windows": pwins, "gt_windows": m["windows"]})
    pf, tf = np.concatenate(ap_l), np.concatenate(tf_l)
    pb = (pf >= threshold).astype(int)
    tp = int(((pb == 1) & (tf == 1)).sum())
    tn = int(((pb == 0) & (tf == 0)).sum())
    fp = int(((pb == 1) & (tf == 0)).sum())
    fn = int(((pb == 0) & (tf == 1)).sum())
    prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    acc = (tp + tn) / max(len(tf), 1)
    order = np.argsort(-pf)
    st = tf[order]
    ap = float(((np.cumsum(st) / (np.arange(len(st)) + 1)) * st).sum() / max(tf.sum(), 1))
    return {
        "accuracy": acc, "precision": prec, "recall": rec, "f1": f1, "ap": ap,
        "seg_rec_05": hit / max(tot, 1), "pred_pos_rate": float(pb.mean()), "gt_pos_rate": float(tf.mean()),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    }, per_match


def run_mm_experiment(name, s16_dir, device, use_ac=True, use_wh=True, epochs=30, lr=2.5e-4, drop_p=0.1):
    set_seed(42)
    ac_dir = s16_dir / "features_acoustic"
    wh_dir = s16_dir / "features_whisper"
    tr_m = load_multimodal_matches(s16_dir / "s16_train.jsonl", ac_dir, wh_dir, use_ac=use_ac, use_wh=use_wh)
    va_m = load_multimodal_matches(s16_dir / "s16_val.jsonl", ac_dir, wh_dir, use_ac=use_ac, use_wh=use_wh)

    ac_mean, ac_std = None, None
    if use_ac:
        tr_ac = np.concatenate([m["feat"][:, 512:532] for m in tr_m], axis=0)
        ac_mean = tr_ac.mean(0).astype(np.float32)
        ac_std = (tr_ac.std(0) + 1e-6).astype(np.float32)
        for m in tr_m + va_m:
            m["feat"][:, 512:532] = (m["feat"][:, 512:532] - ac_mean) / ac_std

    tr_w = slice_matches_to_windows(tr_m, 75, 37, 30)
    loader = DataLoader(WindowDataset(tr_w, 75), batch_size=32, shuffle=True)

    model = MultimodalHighlightNet(512, 20, 768, use_ac=use_ac, use_wh=use_wh).to(device)
    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([3.0], device=device), reduction="none")
    sal_fn = nn.SmoothL1Loss(reduction="none")
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_score, best_state = -1.0, None
    history = []
    for ep in range(1, epochs + 1):
        model.train()
        tot_loss, tot_clips = 0.0, 0
        for x, yb, ys, mk in loader:
            x, yb, ys, mk = x.to(device), yb.to(device), ys.to(device), mk.to(device)
            lo, sp = model(x, mk, modality_drop_p=drop_p)
            loss = (bce(lo, yb) * mk).sum() / mk.sum() + 0.5 * (sal_fn(sp, ys) * mk).sum() / mk.sum()
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            bc = int(mk.sum().item())
            tot_loss += loss.item() * bc
            tot_clips += bc
        sch.step()
        m, _ = eval_mm(model, va_m, device, 0.5)
        history.append({"epoch": ep, "train_loss": tot_loss / max(tot_clips, 1), **{f"val_{k}": v for k, v in m.items()}})
        score = m["ap"]
        if score > best_score:
            best_score = score
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    best_thr, best_f1, best_metrics, best_preds = 0.5, -1.0, None, None
    for thr in np.arange(0.30, 0.86, 0.05):
        m, preds = eval_mm(model, va_m, device, float(thr))
        if m["f1"] > best_f1:
            best_f1 = m["f1"]
            best_thr = float(round(thr, 2))
            best_metrics = m
            best_preds = preds
    best_metrics["best_threshold"] = best_thr
    best_metrics["mode"] = name
    print(
        f"[{name}] AP={best_metrics['ap']:.4f} | F1={best_metrics['f1']:.4f} "
        f"(P={best_metrics['precision']:.3f}, R={best_metrics['recall']:.3f}) | "
        f"SegRec@0.5={best_metrics['seg_rec_05']:.4f} | thr={best_thr:.2f} | "
        f"pred_pos={best_metrics['pred_pos_rate']:.1%} vs gt={best_metrics['gt_pos_rate']:.1%}",
        flush=True,
    )
    return {
        "name": name, "state": best_state, "metrics": best_metrics, "preds": best_preds,
        "history": pd.DataFrame(history), "use_ac": use_ac, "use_wh": use_wh,
        "ac_mean": ac_mean, "ac_std": ac_std,
    }


def main():
    root = Path.cwd()
    s16_dir = root / "outputs" / "s16_dataset"
    out_dir = root / "outputs" / "s16_multimodal"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load previous visual-only S16 benchmark for direct comparison
    vis_only_metrics = json.loads((root / "outputs" / "s16_model" / "metrics_s16.json").read_text(encoding="utf-8"))
    print(
        f"[visual_only_s16] AP={vis_only_metrics['ap']:.4f} | F1={vis_only_metrics['f1']:.4f} "
        f"(P={vis_only_metrics['precision']:.3f}, R={vis_only_metrics['recall']:.3f}) | "
        f"SegRec@0.5={vis_only_metrics['seg_rec_05']:.4f}",
        flush=True,
    )

    exp_ac = run_mm_experiment("visual_acoustic", s16_dir, device, use_ac=True, use_wh=False)
    exp_wh = run_mm_experiment("visual_whisper", s16_dir, device, use_ac=False, use_wh=True)
    exp_full = run_mm_experiment("visual_acoustic_whisper", s16_dir, device, use_ac=True, use_wh=True)

    winner = max([exp_ac, exp_wh, exp_full], key=lambda e: (e["metrics"]["f1"], e["metrics"]["ap"]))
    print(f"\nWinner Multimodal Model: {winner['name']} (F1={winner['metrics']['f1']:.4f}, AP={winner['metrics']['ap']:.4f})", flush=True)

    torch.save(
        {
            "state": winner["state"],
            "mode": winner["name"],
            "vis_dim": 512,
            "ac_dim": 20,
            "wh_dim": 768,
            "use_ac": winner["use_ac"],
            "use_wh": winner["use_wh"],
            "ac_mean": winner["ac_mean"],
            "ac_std": winner["ac_std"],
            "hidden_dim": 256,
            "nhead": 4,
            "num_layers": 2,
            "dropout": 0.3,
            "max_clips": 75,
            "clip_sec": 2.0,
        },
        out_dir / "highlight_model_s16_mm.pt",
    )
    with open(out_dir / "metrics_s16_mm.json", "w", encoding="utf-8") as f:
        json.dump(winner["metrics"], f, indent=2)
    with open(out_dir / "ablation_metrics.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "visual_only_s16": vis_only_metrics,
                "visual_acoustic": exp_ac["metrics"],
                "visual_whisper": exp_wh["metrics"],
                "visual_acoustic_whisper": exp_full["metrics"],
            },
            f,
            indent=2,
        )
    winner["history"].to_csv(out_dir / "training_log_mm.csv", index=False)

    # Plot ablation comparison & val timelines
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    models = ["visual_only", "vis+acoustic", "vis+whisper", "vis+ac+whisper"]
    aps = [vis_only_metrics["ap"], exp_ac["metrics"]["ap"], exp_wh["metrics"]["ap"], exp_full["metrics"]["ap"]]
    f1s = [vis_only_metrics["f1"], exp_ac["metrics"]["f1"], exp_wh["metrics"]["f1"], exp_full["metrics"]["f1"]]
    x = np.arange(len(models))
    axes[0].bar(x - 0.18, aps, width=0.35, label="AP")
    axes[0].bar(x + 0.18, f1s, width=0.35, label="F1")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(models, rotation=12)
    axes[0].set_ylim(0, 0.75)
    axes[0].set_title("Unseen S16 Finals Ablation: Visual vs Audio-Visual")
    axes[0].grid(True, axis="y", alpha=0.3)
    axes[0].legend()
    for xi, (a, f1v) in enumerate(zip(aps, f1s)):
        axes[0].text(xi - 0.18, a + 0.015, f"{a:.3f}", ha="center", fontsize=8)
        axes[0].text(xi + 0.18, f1v + 0.015, f"{f1v:.3f}", ha="center", fontsize=8)

    hist_df = winner["history"]
    axes[1].plot(hist_df["epoch"], hist_df["val_ap"], label="Val AP")
    axes[1].plot(hist_df["epoch"], hist_df["val_f1"], label="Val F1@0.5")
    axes[1].plot(hist_df["epoch"], hist_df["val_seg_rec_05"], label="Val SegRec@0.5")
    axes[1].set_title(f"Winner ({winner['name']}) Validation Curves")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylim(0, 0.85)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(out_dir / "mm_ablation_curves.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
