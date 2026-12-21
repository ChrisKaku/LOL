import argparse
import json
import shutil
import subprocess
import time
from pathlib import Path

import cv2
import imageio_ffmpeg
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from transformers import CLIPModel, CLIPProcessor


class TemporalHighlightNet(nn.Module):
    """1D-Conv + Transformer Encoder for highlight classification and saliency."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 256,
        nhead: int = 4,
        num_layers: int = 2,
        dropout: float = 0.3,
        max_clips: int = 75,
    ):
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

    def forward(self, x: torch.Tensor, mask: torch.Tensor):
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


def extract_clip_features_from_video(video_path: Path, device: torch.device, clip_sec=2.0, batch_size=64):
    t0 = time.time()
    clip_model_name = "openai/clip-vit-base-patch32"
    try:
        clip_processor = CLIPProcessor.from_pretrained(clip_model_name, local_files_only=True)
        clip_model = CLIPModel.from_pretrained(clip_model_name, local_files_only=True).to(device)
    except OSError:
        clip_processor = CLIPProcessor.from_pretrained(clip_model_name)
        clip_model = CLIPModel.from_pretrained(clip_model_name).to(device)
    clip_model.eval()

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    duration = frame_count / max(fps, 1e-6)
    step = max(1, round(fps * clip_sec))
    target_mod = step // 2

    feats = []
    batch_imgs = []
    frame_idx = -1

    def flush_batch(imgs):
        inputs = clip_processor(images=imgs, return_tensors="pt").to(device)
        emb = clip_model.get_image_features(**inputs)
        if not isinstance(emb, torch.Tensor):
            emb = emb.pooler_output
        emb = emb / (emb.norm(dim=-1, keepdim=True) + 1e-6)
        feats.append(emb.cpu().numpy())

    with torch.no_grad():
        while True:
            ret = cap.grab()
            if not ret:
                break
            frame_idx += 1
            if frame_idx % step == target_mod:
                ok, frame = cap.retrieve()
                if not ok:
                    continue
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                batch_imgs.append(Image.fromarray(rgb))
                if len(batch_imgs) >= batch_size:
                    flush_batch(batch_imgs)
                    batch_imgs.clear()
        if batch_imgs:
            flush_batch(batch_imgs)
    cap.release()

    if not feats:
        raise ValueError(f"No frames extracted from: {video_path}")

    arr = np.concatenate(feats, axis=0).astype(np.float32)
    print(f"Extracted CLIP features: shape={arr.shape}, duration={duration:.2f}s in {time.time() - t0:.1f}s", flush=True)
    return arr, duration


def predict_long_video_probs(model, features, device, window_size=75, stride=37):
    T = len(features)
    prob_sum = np.zeros(T, dtype=np.float32)
    prob_cnt = np.zeros(T, dtype=np.float32)
    sal_sum = np.zeros(T, dtype=np.float32)

    model.eval()
    with torch.no_grad():
        starts = list(range(0, max(1, T - window_size + 1), stride))
        if T > window_size and starts[-1] + window_size < T:
            starts.append(T - window_size)

        for s in starts:
            e = min(s + window_size, T)
            chunk = features[s:e]
            cur_len = len(chunk)

            pad_feat = np.zeros((1, window_size, chunk.shape[-1]), dtype=np.float32)
            mask = np.zeros((1, window_size), dtype=np.float32)
            pad_feat[0, :cur_len] = chunk
            mask[0, :cur_len] = 1.0

            logits, sal_pred = model(
                torch.from_numpy(pad_feat).to(device),
                torch.from_numpy(mask).to(device),
            )
            probs = torch.sigmoid(logits)[0, :cur_len].cpu().numpy()
            sals = sal_pred[0, :cur_len].cpu().numpy()
            prob_sum[s:e] += probs
            sal_sum[s:e] += sals
            prob_cnt[s:e] += 1.0

    cnt = np.maximum(prob_cnt, 1.0)
    return prob_sum / cnt, sal_sum / cnt


def fmt_mmss(sec: float) -> str:
    m = int(sec // 60)
    s = sec - m * 60
    return f"{m:02d}:{s:05.2f}"


def main():
    parser = argparse.ArgumentParser(description="Auto-clip LoL highlights from a full match video.")
    parser.add_argument("--video-glob", required=True, help="Glob pattern inside source/, e.g. '*P97*.mp4'")
    parser.add_argument("--out-dir", required=True, help="Output directory, e.g. 'outputs/p97'")
    parser.add_argument("--prefix", required=True, help="Output file prefix, e.g. 'p97'")
    parser.add_argument("--thr", type=float, default=None, help="Probability threshold override")
    parser.add_argument("--ckpt", type=str, default=None, help="Checkpoint path (.pt)")
    parser.add_argument("--metrics", type=str, default=None, help="Metrics json path for default threshold")
    parser.add_argument("--feat-cache", type=str, default=None, help="Optional existing .npz feature cache path")
    parser.add_argument("--pad-before", type=float, default=2.0, help="Seconds to pad before each interval")
    parser.add_argument("--pad-after", type=float, default=2.0, help="Seconds to pad after each interval")
    parser.add_argument("--merge-gap", type=float, default=4.0, help="Merge intervals within this gap (seconds)")
    parser.add_argument("--inspect-only", action="store_true", help="Only extract features and print threshold stats")
    args = parser.parse_args()

    root = Path.cwd()
    base_outputs = root / "outputs"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    matches = sorted((root / "source").glob(args.video_glob))
    if not matches:
        raise FileNotFoundError(f"No video matching source/{args.video_glob}")
    video_path = matches[0]
    print(f"Target video: {video_path}", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = Path(args.ckpt) if args.ckpt else (base_outputs / "highlight_model.pt")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    clip_sec = float(ckpt.get("clip_sec", 2.0))
    max_clips = int(ckpt.get("max_clips", 75))

    default_thr = 0.50
    metrics_path = Path(args.metrics) if args.metrics else (base_outputs / "metrics.json")
    if metrics_path.is_file():
        with open(metrics_path, "r", encoding="utf-8") as f:
            default_thr = float(json.load(f).get("best_threshold", 0.50))

    model = TemporalHighlightNet(
        in_dim=int(ckpt["in_dim"]),
        hidden_dim=int(ckpt["hidden_dim"]),
        nhead=int(ckpt["nhead"]),
        num_layers=int(ckpt["num_layers"]),
        dropout=float(ckpt["dropout"]),
        max_clips=max_clips,
    ).to(device)
    model.load_state_dict(ckpt["state"])
    model.eval()

    feat_cache = Path(args.feat_cache) if args.feat_cache else (out_dir / f"{args.prefix}_clip_features.npz")
    if feat_cache.is_file():
        data = np.load(feat_cache)
        feats = data["features"].astype(np.float32)
        duration = float(data["duration"])
        print(f"Loaded cached features: {feats.shape}, duration={duration:.2f}s", flush=True)
    else:
        feats, duration = extract_clip_features_from_video(video_path, device, clip_sec=clip_sec)
        np.savez_compressed(feat_cache, features=feats, duration=np.array(duration, dtype=np.float32))

    probs, sals = predict_long_video_probs(
        model, feats, device, window_size=max_clips, stride=max(1, max_clips // 2)
    )

    smooth_k = 3
    merge_gap = float(args.merge_gap)
    min_dur = 4.0
    pad_before = float(args.pad_before)
    pad_after = float(args.pad_after)

    qs = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0]
    print("prob quantiles (0,10,25,50,75,90,95,99,100):", np.round(np.quantile(probs, qs), 4), flush=True)
    print("sal quantiles:", np.round(np.quantile(sals, qs), 4), flush=True)
    for thr_test in [0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95, 0.98, 0.99, 0.992]:
        iv = probs_to_intervals(probs, clip_sec, thr_test, smooth_k, merge_gap, min_dur, pad_before, pad_after, duration)
        print(f"  thr={thr_test:.3f}: n={len(iv)}, total_dur={sum(e - s for s, e in iv):.1f}s", flush=True)

    if args.inspect_only:
        return

    use_thr = default_thr if args.thr is None else float(args.thr)
    default_intervals = probs_to_intervals(
        probs, clip_sec, default_thr, smooth_k, merge_gap, min_dur, pad_before, pad_after, duration
    )
    intervals = probs_to_intervals(
        probs, clip_sec, use_thr, smooth_k, merge_gap, min_dur, pad_before, pad_after, duration
    )

    summary_info = {
        "video": video_path.name,
        "duration_sec": round(duration, 2),
        "num_clips_2s": int(len(probs)),
        "prob_quantiles": {
            "min": round(float(probs.min()), 4),
            "p10": round(float(np.quantile(probs, 0.10)), 4),
            "p25": round(float(np.quantile(probs, 0.25)), 4),
            "p50": round(float(np.quantile(probs, 0.50)), 4),
            "p75": round(float(np.quantile(probs, 0.75)), 4),
            "p90": round(float(np.quantile(probs, 0.90)), 4),
            "max": round(float(probs.max()), 4),
        },
        "default_threshold": default_thr,
        "default_intervals_count": len(default_intervals),
        "default_total_duration_sec": round(sum(e - s for s, e in default_intervals), 2),
        "threshold_used_for_cutting": use_thr,
        "intervals_count": len(intervals),
        "total_duration_sec": round(sum(e - s for s, e in intervals), 2),
    }
    with open(out_dir / f"{args.prefix}_inference_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_info, f, ensure_ascii=False, indent=2)

    times = np.arange(len(probs)) * clip_sec / 60.0
    fig, ax = plt.subplots(figsize=(16, 4.8))
    ax.plot(times, probs, label="Highlight Prob", color="#1f77b4", linewidth=1.1, alpha=0.85)
    if abs(use_thr - default_thr) > 1e-6:
        ax.axhline(default_thr, color="gray", linestyle=":", linewidth=1.1, label=f"Default Thr ({default_thr:.2f})")
    ax.axhline(use_thr, color="red", linestyle="--", linewidth=1.1, label=f"Used Thr ({use_thr:.3f})")
    for i, (s, e) in enumerate(intervals):
        ax.axvspan(s / 60.0, e / 60.0, color="orange", alpha=0.35, label=f"Auto Clips (n={len(intervals)})" if i == 0 else None)
    ax.set_title(f"{args.prefix.upper()} Auto-Highlight Prediction")
    ax.set_xlabel("Time (minutes)")
    ax.set_ylabel("Highlight Probability")
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower left", ncol=4)
    plt.tight_layout()
    plt.savefig(out_dir / f"{args.prefix}_timeline.png", dpi=200)
    plt.close(fig)

    clips_dir = out_dir / "auto_clips"
    if clips_dir.exists():
        for old in clips_dir.glob("highlight_*.mp4"):
            old.unlink()
    clips_dir.mkdir(parents=True, exist_ok=True)

    ffmpeg_exe = shutil.which("ffmpeg") or imageio_ffmpeg.get_ffmpeg_exe()
    print(f"Cutting {len(intervals)} clips at thr={use_thr}...", flush=True)

    rows = []
    clip_paths = []
    t_cut = time.time()
    for idx, (s, e) in enumerate(intervals, start=1):
        out_mp4 = clips_dir / f"highlight_{idx:03d}.mp4"
        cmd = [
            ffmpeg_exe, "-y", "-loglevel", "error",
            "-ss", f"{s:.2f}",
            "-i", str(video_path),
            "-t", f"{e - s:.2f}",
            "-c:v", "libx264", "-preset", "fast", "-c:a", "aac",
            str(out_mp4),
        ]
        subprocess.run(cmd, check=True)
        clip_paths.append(out_mp4)
        s_idx = min(len(probs) - 1, max(0, int(s // clip_sec)))
        e_idx = min(len(probs), max(s_idx + 1, int(np.ceil(e / clip_sec))))
        rows.append(
            {
                "clip": out_mp4.name,
                "start": round(s, 2),
                "end": round(e, 2),
                "start_mmss": fmt_mmss(s),
                "end_mmss": fmt_mmss(e),
                "duration": round(e - s, 2),
                "max_prob": round(float(probs[s_idx:e_idx].max()), 4),
                "mean_prob": round(float(probs[s_idx:e_idx].mean()), 4),
                "max_sal": round(float(sals[s_idx:e_idx].max()), 4),
            }
        )
        print(f"  [{idx:02d}/{len(intervals)}] {out_mp4.name}: {fmt_mmss(s)} ~ {fmt_mmss(e)} ({e - s:.1f}s)", flush=True)

    pd.DataFrame(rows).to_csv(out_dir / "auto_highlights.csv", index=False)

    if clip_paths:
        concat_txt = clips_dir / "concat_list.txt"
        concat_txt.write_text(
            "\n".join(f"file '{p.resolve().as_posix()}'" for p in clip_paths),
            encoding="utf-8",
        )
        reel_path = out_dir / "highlight_reel.mp4"
        subprocess.run(
            [
                ffmpeg_exe, "-y", "-loglevel", "error",
                "-f", "concat", "-safe", "0",
                "-i", str(concat_txt),
                "-c", "copy",
                str(reel_path),
            ],
            check=True,
        )
        total_hl_dur = sum(r["duration"] for r in rows)
        print(
            f"Done in {time.time() - t_cut:.1f}s! Highlight reel: {reel_path} "
            f"({total_hl_dur:.1f}s across {len(clip_paths)} clips)",
            flush=True,
        )


if __name__ == "__main__":
    main()
