import json
import re
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor


def extract_clip_features(video_path: Path, clip_model, clip_processor, device, clip_sec=2.0, batch_size=128):
    t0 = time.time()
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    n_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    dur = float(n_frames / max(fps, 1e-6))
    step = max(1, round(fps * clip_sec))
    target_mod = step // 2

    feats = []
    times = []
    imgs = []
    idx = -1

    def flush():
        inputs = clip_processor(images=imgs, return_tensors="pt").to(device)
        emb = clip_model.get_image_features(**inputs)
        if not isinstance(emb, torch.Tensor):
            emb = emb.pooler_output
        emb = emb / (emb.norm(dim=-1, keepdim=True) + 1e-6)
        feats.append(emb.cpu().numpy())

    with torch.no_grad():
        while True:
            if not cap.grab():
                break
            idx += 1
            if idx % step == target_mod:
                ok, frame = cap.retrieve()
                if not ok:
                    continue
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                imgs.append(Image.fromarray(rgb))
                times.append(idx / max(fps, 1e-6))
                if len(imgs) >= batch_size:
                    flush()
                    imgs.clear()
        if imgs:
            flush()
    cap.release()
    arr = np.concatenate(feats, axis=0).astype(np.float32)
    return arr, np.array(times, dtype=np.float32), dur, time.time() - t0


def get_or_extract(video_path: Path, cache_path: Path, clip_model, clip_processor, device, clip_sec=2.0):
    if cache_path.is_file():
        d = np.load(cache_path)
        return (
            d["features"].astype(np.float32),
            d["times"].astype(np.float32),
            float(d["duration"]),
            0.0,
            True,
        )
    feats, times, dur, elapsed = extract_clip_features(video_path, clip_model, clip_processor, device, clip_sec=clip_sec)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, features=feats.astype(np.float16), times=times, duration=np.array(dur, dtype=np.float32))
    return feats, times, dur, elapsed, False


def align_highlight_to_vod(hl_feats, vod_feats, vod_times, sim_thr=0.90, min_run=2, bridge_gap_clips=1):
    sim = hl_feats @ vod_feats.T
    best_vod_idx = sim.argmax(axis=1)
    best_sim = sim[np.arange(len(hl_feats)), best_vod_idx]

    runs = []
    cur_hl = []
    cur_vod = []
    for i in range(len(hl_feats)):
        v_idx = int(best_vod_idx[i])
        s = float(best_sim[i])
        if s >= sim_thr:
            if cur_vod and (0 <= v_idx - cur_vod[-1] <= 3):
                cur_hl.append(i)
                cur_vod.append(v_idx)
            else:
                if len(cur_vod) >= min_run:
                    runs.append((cur_vod[0], cur_vod[-1], float(np.mean([best_sim[k] for k in cur_hl]))))
                cur_hl = [i]
                cur_vod = [v_idx]
        else:
            if len(cur_vod) >= min_run:
                runs.append((cur_vod[0], cur_vod[-1], float(np.mean([best_sim[k] for k in cur_hl]))))
            cur_hl = []
            cur_vod = []
    if len(cur_vod) >= min_run:
        runs.append((cur_vod[0], cur_vod[-1], float(np.mean([best_sim[k] for k in cur_hl]))))

    mask = np.zeros(len(vod_feats), dtype=np.float32)
    sim_track = np.zeros(len(vod_feats), dtype=np.float32)
    for vs, ve, ms in runs:
        mask[vs : ve + 1] = 1.0
        sim_track[vs : ve + 1] = np.maximum(sim_track[vs : ve + 1], ms)

    # Bridge tiny interior gaps (e.g., 1 clip = 2s) within the same teamfight
    if bridge_gap_clips > 0:
        active = np.where(mask > 0)[0]
        for a, b in zip(active[:-1], active[1:]):
            if 1 < (b - a) <= bridge_gap_clips + 1:
                mask[a + 1 : b] = 1.0
                sim_track[a + 1 : b] = min(sim_track[a], sim_track[b])

    # Extract merged (start_sec, end_sec) intervals
    windows = []
    start_idx = None
    for idx, flag in enumerate(mask > 0):
        if flag and start_idx is None:
            start_idx = idx
        elif not flag and start_idx is not None:
            windows.append([round(float(start_idx * 2.0), 1), round(float(idx * 2.0), 1)])
            start_idx = None
    if start_idx is not None:
        windows.append([round(float(start_idx * 2.0), 1), round(float(len(mask) * 2.0), 1)])

    return mask, sim_track, windows, best_sim


def safe_slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]+", "_", text).strip("_")


def main():
    root = Path.cwd()
    s16_root = root / "source" / "英雄联盟冠军赛S16"
    out_root = root / "outputs" / "s16_dataset"
    vod_feat_dir = out_root / "features_vod"
    hl_feat_dir = out_root / "features_hl"
    out_root.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)
    clip_name = "openai/clip-vit-base-patch32"
    proc = CLIPProcessor.from_pretrained(clip_name, local_files_only=True)
    clip_model = CLIPModel.from_pretrained(clip_name, local_files_only=True).to(device)
    clip_model.eval()

    summary_rows = []
    train_records = []
    val_records = []

    val_series_keyword = "GEN VS BLG S16决赛"

    for series_dir in sorted(s16_root.iterdir()):
        if not series_dir.is_dir():
            continue
        vods = sorted([p for p in series_dir.glob("*.mp4") if re.fullmatch(r"\d+", p.stem)], key=lambda p: int(p.stem))
        hls = sorted([p for p in series_dir.glob("*.mp4") if not re.fullmatch(r"\d+", p.stem)])
        if not vods or not hls:
            print(f"[SKIP] {series_dir.name}: vods={len(vods)}, hls={len(hls)}", flush=True)
            continue

        split = "val" if val_series_keyword in series_dir.name else "train"
        series_slug = safe_slug(series_dir.name)
        print(f"\n=== [{split.upper()}] {series_dir.name} ({len(vods)} VODs, {len(hls)} HLs) ===", flush=True)

        # Extract all VODs in this series
        vod_data = {}
        for v in vods:
            cache_p = vod_feat_dir / f"{series_slug}_g{v.stem}.npz"
            vf, vt, vdur, dt, cached = get_or_extract(v, cache_p, clip_model, proc, device, clip_sec=2.0)
            vod_data[v.stem] = (v, vf, vt, vdur, cache_p)
            print(f"  VOD {v.name}: shape={vf.shape}, dur={vdur:.1f}s ({'cached' if cached else f'{dt:.1f}s'})", flush=True)

        # Extract all HLs and auto-match to the best VOD (verifying GAME k)
        for idx_h, h in enumerate(hls, start=1):
            m = re.search(r"GAME\s*(\d+)", h.name, re.IGNORECASE)
            g_tag = m.group(1) if m else f"idx{idx_h}"
            cache_h = hl_feat_dir / f"{series_slug}_hl_g{g_tag}_{idx_h}.npz"
            hf, ht, hdur, dt, cached = get_or_extract(h, cache_h, clip_model, proc, device, clip_sec=2.0)
            print(f"  HL  GAME {g_tag}: shape={hf.shape}, dur={hdur:.1f}s ({'cached' if cached else f'{dt:.1f}s'})", flush=True)

            # Find best matching VOD in series
            best_v_key = None
            best_score = -1.0
            for v_key, (_, vf, _, _, _) in vod_data.items():
                sim_mat = hf @ vf.T
                top_sims = sim_mat.max(axis=1)
                score = float(np.quantile(top_sims, 0.75))
                if score > best_score:
                    best_score = score
                    best_v_key = v_key

            v_path, vf, vt, vdur, v_cache = vod_data[best_v_key]
            mask, sim_track, windows, best_sim = align_highlight_to_vod(hf, vf, vt, sim_thr=0.90, min_run=2, bridge_gap_clips=1)
            pos_clips = int(mask.sum())
            pos_ratio = pos_clips / max(len(mask), 1)
            hl_hit_ratio = float((best_sim >= 0.90).mean())

            match_id = f"{series_slug}_g{best_v_key}"
            print(
                f"    -> Matched to VOD {v_path.name} (p75_sim={best_score:.4f}, hl_hit={hl_hit_ratio:.1%}) | "
                f"pos={pos_clips}/{len(mask)} ({pos_ratio:.1%}), windows={len(windows)}",
                flush=True,
            )

            rec = {
                "match_id": match_id,
                "split": split,
                "series": series_dir.name,
                "vod_name": v_path.name,
                "hl_name": h.name,
                "feat_path": str(v_cache.as_posix()),
                "num_clips": int(len(mask)),
                "duration": round(vdur, 2),
                "hl_duration": round(hdur, 2),
                "pos_clips": pos_clips,
                "pos_ratio": round(pos_ratio, 4),
                "hl_hit_ratio": round(hl_hit_ratio, 4),
                "p75_sim": round(best_score, 4),
                "relevant_clip_ids": [int(i) for i in np.where(mask > 0)[0]],
                "relevant_windows": windows,
            }
            if split == "val":
                val_records.append(rec)
            else:
                train_records.append(rec)

            summary_rows.append({
                "split": split,
                "match_id": match_id,
                "series": series_dir.name,
                "vod_file": v_path.name,
                "hl_game_tag": g_tag,
                "vod_dur_s": round(vdur, 1),
                "hl_dur_s": round(hdur, 1),
                "num_clips": int(len(mask)),
                "pos_clips": pos_clips,
                "pos_ratio": round(pos_ratio, 4),
                "num_windows": len(windows),
                "hl_hit_ratio": round(hl_hit_ratio, 4),
                "p75_sim": round(best_score, 4),
            })

    with open(out_root / "s16_train.jsonl", "w", encoding="utf-8") as f:
        for r in train_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(out_root / "s16_val.jsonl", "w", encoding="utf-8") as f:
        for r in val_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    df = pd.DataFrame(summary_rows)
    df.to_csv(out_root / "s16_alignment_summary.csv", index=False)
    print("\n=== Alignment Summary ===", flush=True)
    print(df.groupby("split").agg(
        matches=("match_id", "count"),
        total_vod_s=("vod_dur_s", "sum"),
        total_clips=("num_clips", "sum"),
        pos_clips=("pos_clips", "sum"),
        avg_pos_ratio=("pos_ratio", "mean"),
        total_windows=("num_windows", "sum"),
    ), flush=True)


if __name__ == "__main__":
    main()
