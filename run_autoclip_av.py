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
from PIL import Image
from scipy.signal import butter, sosfiltfilt
from transformers import (
    CLIPModel,
    CLIPProcessor,
    WhisperForConditionalGeneration,
    WhisperProcessor,
)

from extract_s16_acoustic import compute_acoustic_features, decode_audio_16k
from extract_s16_whisper import extract_whisper_encoder_features
from train_s16 import TemporalHighlightNet, predict_full_match, probs_to_intervals
from train_s16_multimodal import MultimodalHighlightNet, predict_full_mm


def fmt_mmss(sec: float) -> str:
    m = int(sec // 60)
    s = sec - m * 60
    return f"{m:02d}:{s:05.2f}"


def extract_clip_visual(video_path: Path, device: torch.device, clip_sec: float = 2.0, batch_size: int = 256):
    t0 = time.time()
    clip_name = "openai/clip-vit-base-patch32"
    proc = CLIPProcessor.from_pretrained(clip_name, local_files_only=True)
    model = CLIPModel.from_pretrained(clip_name, local_files_only=True).to(device).eval()

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    dur = float(n_frames / max(fps, 1e-6))

    # Exact frame indices for uniform sampling every clip_sec
    n_samples = max(1, int(dur // clip_sec))
    target_frames = {min(n_frames - 1, int(round((k + 0.5) * clip_sec * fps))) for k in range(n_samples)}

    feats, imgs = [], []
    idx = -1

    def flush():
        inputs = proc(images=imgs, return_tensors="pt").to(device)
        emb = model.get_image_features(**inputs)
        if not isinstance(emb, torch.Tensor):
            emb = emb.pooler_output
        emb = emb / (emb.norm(dim=-1, keepdim=True) + 1e-6)
        feats.append(emb.cpu().numpy())

    with torch.no_grad():
        while True:
            if not cap.grab():
                break
            idx += 1
            if idx in target_frames:
                ok, frame = cap.retrieve()
                if not ok:
                    continue
                imgs.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
                if len(imgs) >= batch_size:
                    flush()
                    imgs.clear()
        if imgs:
            flush()
    cap.release()
    arr = np.concatenate(feats, axis=0).astype(np.float32)
    print(f"Extracted CLIP visual ({clip_sec:.2f}s step): {arr.shape}, dur={dur:.1f}s ({time.time() - t0:.1f}s)", flush=True)
    return arr, dur


def transcribe_around_intervals(
    wav_16k: np.ndarray,
    intervals,
    device: torch.device,
    cache_json: Path,
    duration: float,
):
    """Transcribe <=28s windows covering [s-10, e+14] around candidate intervals, reusing covered regions."""
    existing = []
    covered = []
    if cache_json.is_file():
        data = json.loads(cache_json.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            existing = data.get("segments", [])
            covered = data.get("covered", [])
        elif isinstance(data, list):
            existing = data
            covered = []

    def is_region_covered(ws: float, we: float) -> bool:
        # Check whether [ws, we] is fully covered by previously recorded transcription windows
        if covered:
            cur = ws
            for cs, ce in sorted(covered):
                if cs <= cur + 1.0 and ce > cur:
                    cur = max(cur, ce)
                if cur >= we - 1.0:
                    return True
            return cur >= we - 1.0
        return False

    missing_intervals = []
    for s, e in intervals:
        ws, we = max(0.0, s - 10.0), min(duration, e + 14.0)
        if not is_region_covered(ws, we):
            missing_intervals.append((ws, we))

    if not missing_intervals:
        print(f"Loaded cached transcript: {len(existing)} segments (full coverage verified)", flush=True)
        return existing

    t0 = time.time()
    model_id = "openai/whisper-small"
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    proc = WhisperProcessor.from_pretrained(model_id, local_files_only=True)
    wh_model = WhisperForConditionalGeneration.from_pretrained(model_id, local_files_only=True, dtype=dtype).to(device)
    wh_model.eval()
    forced_ids = proc.get_decoder_prompt_ids(language="chinese", task="transcribe")

    expanded = []
    for ws, we in sorted(missing_intervals):
        if expanded and ws <= expanded[-1][1] + 2.0:
            expanded[-1] = (expanded[-1][0], max(expanded[-1][1], we))
        else:
            expanded.append((ws, we))

    windows_28s = []
    for ws, we in expanded:
        cur = ws
        while cur < we:
            nxt = min(we, cur + 28.0)
            if nxt - cur >= 1.0:
                windows_28s.append((cur, nxt))
            cur = nxt if nxt == we else (nxt - 2.0)

    segs = list(existing)
    new_covered = list(covered)
    sr = 16000
    print(f"Transcribing {len(windows_28s)} speech windows for full edge coverage...", flush=True)
    with torch.no_grad():
        for idx, (ws, we) in enumerate(windows_28s, start=1):
            chunk = wav_16k[int(ws * sr) : int(we * sr)]
            inputs = proc(chunk, sampling_rate=sr, return_tensors="pt")
            inp_feats = inputs.input_features.to(device=device, dtype=dtype)
            pred_ids = wh_model.generate(
                inp_feats,
                forced_decoder_ids=forced_ids,
                return_timestamps=True,
                max_new_tokens=256,
            )
            decoded = proc.batch_decode(pred_ids, skip_special_tokens=False, output_offsets=True)[0]
            offsets = decoded.get("offsets", []) if isinstance(decoded, dict) else []
            for off in offsets:
                ts0, ts1 = off.get("timestamp", (None, None))
                txt = off.get("text", "").strip()
                if ts0 is None or ts1 is None or not txt:
                    continue
                abs_s = round(ws + float(ts0), 2)
                abs_e = round(min(duration, ws + float(ts1)), 2)
                if abs_e > abs_s:
                    if segs and any(abs(x["start"] - abs_s) < 1.5 and abs(x["end"] - abs_e) < 1.5 for x in segs):
                        continue
                    segs.append({"start": abs_s, "end": abs_e, "text": txt})
            new_covered.append([round(ws, 2), round(we, 2)])
            if idx % 10 == 0 or idx == len(windows_28s):
                print(f"  Whisper progress: {idx}/{len(windows_28s)} windows ({time.time()-t0:.1f}s)", flush=True)

    segs.sort(key=lambda x: x["start"])
    merged_cov = []
    for cs, ce in sorted(new_covered):
        if merged_cov and cs <= merged_cov[-1][1] + 0.5:
            merged_cov[-1][1] = max(merged_cov[-1][1], ce)
        else:
            merged_cov.append([cs, ce])
    cache_json.write_text(json.dumps({"covered": merged_cov, "segments": segs}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Transcribed total {len(segs)} speech segments in {time.time() - t0:.1f}s", flush=True)
    return segs


def snap_intervals_to_speech(
    intervals,
    speech_segs,
    wav_16k: np.ndarray,
    duration: float,
    max_left_ext: float = 12.0,
    max_right_ext: float = 12.0,
    pause_gap_sec: float = 0.45,
    merge_close_sec: float = 8.0,
):
    """Snap start/end using vocal-band (300-3400Hz) VAD, clause completeness, and +0.35s tail pad."""
    if not intervals:
        return []

    sr = 16000
    hop = 800  # 50ms energy envelope
    n_frames = len(wav_16k) // hop
    # Vocal bandpass (300-3400 Hz) separates human speech from game SFX/explosions
    sos = butter(4, [300, 3400], btype="bandpass", fs=sr, output="sos")
    wav_vocal = sosfiltfilt(sos, wav_16k[: n_frames * hop].astype(np.float64)).astype(np.float32)
    env_raw = np.sqrt(np.mean(wav_vocal.reshape(n_frames, hop) ** 2, axis=1) + 1e-10)
    env = np.convolve(env_raw, np.ones(4, dtype=np.float32) / 4.0, mode="same")
    quiet_thr = float(np.quantile(env_raw, 0.22))

    raw_segs = sorted(speech_segs, key=lambda x: (x["start"], -(x["end"] - x["start"])))
    segs = []
    for cand in raw_segs:
        cs, ce = cand["start"], cand["end"]
        c_dur = ce - cs
        is_dup = False
        for idx, prev in enumerate(segs):
            ps, pe = prev["start"], prev["end"]
            inter = max(0.0, min(ce, pe) - max(cs, ps))
            if inter > 0.45 * min(c_dur, pe - ps) or (abs(cs - ps) < 0.8 and abs(ce - pe) < 2.5):
                if c_dur > (pe - ps):
                    segs[idx] = cand
                is_dup = True
                break
        if not is_dup:
            segs.append(cand)
    segs.sort(key=lambda x: (x["start"], x["end"]))

    INCOMPLETE_ENDINGS = (
        "的", "在", "是", "而", "但", "且", "或", "與", "跟", "把", "被", "讓", "給",
        "情況下", "底下", "的話", "因為", "所以", "但是", "然後", "就是", "這個",
        "那個", "一個", "而且", "如果", "甚至", "之後", "之中", "當中", "時候",
    )
    COMPLETE_ENDINGS = (
        "。", "！", "？", "!", "?", ".", "了", "喔", "啊", "吧", "嗎", "呢", "啦",
        "掉", "殺", "走", "龍", "塔", "贏", "輸", "退", "拆", "拿", "優勢", "可惜", "漂亮",
    )

    def clause_completeness_penalty(idx: int) -> float:
        txt = segs[idx]["text"].strip()
        k = min(len(env) - 1, max(0, int(segs[idx]["end"] / 0.05)))
        vocal_e = float(np.mean(env[max(0, k - 2) : min(len(env), k + 3)]))
        penalty = vocal_e * 5.0
        if any(txt.endswith(w) for w in INCOMPLETE_ENDINGS):
            penalty += 1.5
        if any(txt.endswith(w) for w in COMPLETE_ENDINGS):
            penalty -= 0.8
        return penalty

    def sustained_quiet_at(t_sec: float, win_frames: int = 9) -> bool:
        """True only if >= 450ms (9 frames) of vocal-band audio around t_sec stays quiet."""
        c = min(len(env) - 1, max(0, int(t_sec / 0.05)))
        lo = max(0, c - win_frames // 2)
        hi = min(len(env), lo + win_frames)
        return hi > lo and float(np.mean(env[lo:hi])) <= quiet_thr * 1.15

    def has_silence_between(t_a: float, t_b: float) -> bool:
        lo = max(0, int((t_a - 0.10) / 0.05))
        hi = min(len(env) - 1, int((t_b + 0.10) / 0.05))
        if hi - lo < 6:
            return sustained_quiet_at(0.5 * (t_a + t_b), win_frames=6)
        for k in range(lo, hi - 6):
            if float(np.mean(env[k : k + 7])) <= quiet_thr * 1.15:
                return True
        return False

    def is_pause_after(idx: int) -> bool:
        if idx >= len(segs) - 1:
            return True
        gap = segs[idx + 1]["start"] - segs[idx]["end"]
        if gap >= 2.0 and has_silence_between(segs[idx]["end"], segs[idx + 1]["start"]):
            return True
        if gap >= 4.0:
            return True
        if gap >= pause_gap_sec and has_silence_between(segs[idx]["end"], segs[idx + 1]["start"]):
            return True
        t_end = segs[idx]["end"]
        if sustained_quiet_at(t_end, win_frames=7) and segs[idx]["text"].endswith(("。", "！", "？", "!", "?", ".")):
            return True
        return False

    def is_pause_before(idx: int) -> bool:
        if idx <= 0:
            return True
        gap = segs[idx]["start"] - segs[idx - 1]["end"]
        if gap >= 2.0 and has_silence_between(segs[idx - 1]["end"], segs[idx]["start"]):
            return True
        if gap >= 4.0:
            return True
        return gap >= pause_gap_sec and has_silence_between(segs[idx - 1]["end"], segs[idx]["start"])

    def nearest_chunk_edge(t_sec: float, want_end: bool = True) -> float:
        if not segs:
            return t_sec
        if want_end:
            near_idxs = [i for i, sg in enumerate(segs) if (t_sec - 4.0) <= sg["end"] <= (t_sec + 3.0)]
            if near_idxs:
                best_i = min(near_idxs, key=clause_completeness_penalty)
                return float(segs[best_i]["end"])
        cands = [sg["end"] if want_end else sg["start"] for sg in segs]
        return float(min(cands, key=lambda c: abs(c - t_sec)))

    def push_to_next_silence(t_sec: float, max_lookahead: float = 5.0) -> float:
        """Advance up to max_lookahead to find >=450ms vocal silence, or pick cleanest clause boundary."""
        if sustained_quiet_at(t_sec, win_frames=9):
            return t_sec
        lo = max(0, int(t_sec / 0.05))
        hi = min(len(env) - 1, int((t_sec + max_lookahead) / 0.05))
        for k in range(lo, hi - 8):
            if float(np.mean(env[k : k + 9])) <= quiet_thr * 1.15:
                return float(min(duration, (k + 4) * 0.05))
        return nearest_chunk_edge(t_sec, want_end=True)

    def pull_to_prev_silence(t_sec: float, max_lookback: float = 2.5) -> float:
        if sustained_quiet_at(t_sec, win_frames=7):
            return t_sec
        lo = max(0, int((t_sec - max_lookback) / 0.05))
        hi = min(len(env) - 1, int(t_sec / 0.05))
        for k in range(hi - 6, lo - 1, -1):
            if float(np.mean(env[k : k + 7])) <= quiet_thr * 1.15:
                return float(max(0.0, (k + 3) * 0.05))
        return nearest_chunk_edge(t_sec, want_end=False)

    snapped = []
    for s, e in intervals:
        ns, ne = s, e

        hit_left = None
        for idx, seg in enumerate(segs):
            if seg["start"] - 0.50 <= ns <= seg["end"] + 0.80:
                hit_left = idx
                break
        if hit_left is not None:
            j = hit_left
            while j > 0 and not is_pause_before(j):
                cand_s = segs[j - 1]["start"]
                if (ns - cand_s) > max_left_ext:
                    break
                j -= 1
            seg_s = segs[j]["start"]
            if j > 0 and not is_pause_before(j):
                lo = max(0, int(max(segs[j - 1]["end"] + 0.02, seg_s - 0.05) / 0.05))
                hi = min(len(env_raw) - 1, int((seg_s + 0.15) / 0.05))
                ns = float((lo + int(np.argmin(env_raw[lo : hi + 1]))) * 0.05) if hi >= lo else seg_s
            else:
                pad_l = 0.25
                if j > 0:
                    pad_l = min(pad_l, max(0.0, seg_s - segs[j - 1]["end"] - 0.02))
                ns = pull_to_prev_silence(max(0.0, seg_s - pad_l), max_lookback=2.5)
        else:
            ns = pull_to_prev_silence(ns, max_lookback=2.5)

        hit_right = None
        for idx, seg in enumerate(segs):
            if seg["start"] <= ne <= seg["end"] + 0.60:
                hit_right = idx
        if hit_right is not None:
            j = hit_right
            while j < len(segs) - 1 and not is_pause_after(j):
                cand_e = segs[j + 1]["end"]
                if (cand_e - ne) > max_right_ext:
                    break
                j += 1
            if j < len(segs) - 1 and not is_pause_after(j):
                # Pick the most grammatically complete boundary among [j-2, j] without entering segs[j+1]
                cand_idxs = [k for k in range(max(hit_right, j - 2), j + 1)]
                best_j = min(cand_idxs, key=clause_completeness_penalty)
                seg_e = segs[best_j]["end"]
                lo = max(0, int((seg_e - 0.15) / 0.05))
                hi = min(len(env_raw) - 1, int(min(seg_e + 0.10, segs[best_j + 1]["start"] - 0.02) / 0.05))
                ne = float((lo + int(np.argmin(env_raw[lo : hi + 1]))) * 0.05) if hi >= lo else seg_e
            else:
                seg_e = segs[j]["end"]
                # +0.35s tail guard to protect quiet trailing syllables, capped before next segment
                pad_r = 0.35
                if j < len(segs) - 1:
                    pad_r = min(pad_r, max(0.0, segs[j + 1]["start"] - seg_e - 0.02))
                ne = push_to_next_silence(min(duration, seg_e + pad_r), max_lookahead=5.0)
        else:
            ne = push_to_next_silence(ne, max_lookahead=5.0)

        ne = max(ne, ns + 6.0)
        snapped.append((round(ns, 2), round(min(duration, ne), 2)))

    merged = []
    for s, e in sorted(snapped):
        if merged and s - merged[-1][1] <= merge_close_sec:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged


ENGAGE_KEYWORDS = (
    "TP", "傳送", "閃現", "閃", "踩", "勾", "抓", "繞後", "越塔",
    "開戰", "進場", "大招", "大絕", "單殺", "跳臉", "埋伏", "蹲", "逼閃",
)


def apply_adaptive_leadin(
    core_intervals,
    probs: np.ndarray,
    speech_segs,
    duration: float,
    clip_sec: float = 2.0,
    base_pad_before: float = 2.0,
    pad_after: float = 3.0,
    short_core_sec: float = 12.0,
    short_pad_before: float = 6.0,
    ramp_thr: float = 0.25,
    max_ramp_pad: float = 6.5,
    max_kw_pad: float = 7.5,
    merge_gap: float = 6.0,
):
    """Extend lead-in selectively only for short bursts, pre-peak prob ramps, or engagement keywords."""
    expanded = []
    for core_s, core_e in core_intervals:
        core_dur = core_e - core_s
        pad_b = base_pad_before
        reasons = []

        # 1. Short burst (solo kill / flash trade) needs wider context
        if core_dur <= short_core_sec:
            pad_b = max(pad_b, short_pad_before)
            reasons.append(f"short({core_dur:.0f}s)")

        # 2. Pre-peak hysteresis probability ramp (probs >= 0.25 contiguous before core_s)
        c_idx = int(round(core_s / clip_sec))
        max_steps = int(round(max_ramp_pad / clip_sec))
        ramp_steps = 0
        for step in range(1, max_steps + 1):
            if c_idx - step < 0:
                break
            if probs[c_idx - step] >= ramp_thr:
                ramp_steps = step
            else:
                break
        if ramp_steps > 0:
            ramp_pad = ramp_steps * clip_sec + 1.0
            if ramp_pad > pad_b:
                pad_b = min(max_ramp_pad, ramp_pad)
                reasons.append(f"ramp({ramp_pad:.1f}s)")

        # 3. Whisper engagement/mobility keyword in [core_s - max_kw_pad, core_s]
        for seg in speech_segs:
            if (core_s - max_kw_pad) <= seg["start"] <= core_s + 0.5:
                if any(kw in seg["text"] for kw in ENGAGE_KEYWORDS):
                    kw_pad = core_s - seg["start"] + 0.3
                    if kw_pad > pad_b:
                        pad_b = min(max_kw_pad, kw_pad)
                        reasons.append("kw")

        ns = max(0.0, core_s - pad_b)
        ne = min(duration, core_e + pad_after)
        tag = "+".join(reasons) if reasons else "base"
        print(f"  Lead-in [{core_s:6.1f}~{core_e:6.1f}]: pad_b={pad_b:.1f}s ({tag})", flush=True)
        expanded.append((ns, ne))

    merged = []
    for s, e in sorted(expanded):
        if merged and s - merged[-1][1] <= merge_gap:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged


def summarize_speech_in_window(s, e, speech_segs):
    texts = [seg["text"] for seg in speech_segs if seg["end"] > s and seg["start"] < e]
    if not texts:
        return ""
    joined = " / ".join(texts)
    return joined if len(joined) <= 120 else (joined[:58] + " ... " + joined[-58:])


def main():
    parser = argparse.ArgumentParser(description="Multimodal + Speech-Snapped Auto-Clipper")
    parser.add_argument("--video-glob", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--ckpt", default="outputs/s16_multimodal/highlight_model_s16_mm.pt")
    parser.add_argument("--metrics", default="outputs/s16_multimodal/metrics_s16_mm.json")
    parser.add_argument("--vis-ckpt", default=None, help="Optional visual-only checkpoint for visual-lead ensemble")
    parser.add_argument("--vis-weight", type=float, default=0.0, help="Weight of visual model in [0, 1]")
    parser.add_argument("--clip-cache", default=None)
    parser.add_argument("--ac-cache", default=None)
    parser.add_argument("--wh-cache", default=None)
    parser.add_argument("--transcript-cache", default=None)
    parser.add_argument("--thr", type=float, default=None)
    parser.add_argument("--pad-before", type=float, default=2.0)
    parser.add_argument("--pad-after", type=float, default=2.0)
    parser.add_argument("--merge-gap", type=float, default=5.0)
    parser.add_argument("--scan-step", type=float, default=2.0, help="Linear scan step in seconds (e.g. 2.0, 1.0, 0.5, 0.25)")
    parser.add_argument("--dense-cache", default=None, help="Optional cache path for interleaved dense features")
    parser.add_argument("--adaptive-leadin", action="store_true", help="Selectively extend lead-in for short bursts/ramps/keywords")
    parser.add_argument("--reel-name", default="highlight_reel.mp4", help="Output merged reel filename")
    parser.add_argument("--no-speech-snap", action="store_true")
    parser.add_argument("--inspect-only", action="store_true")
    args = parser.parse_args()

    root = Path.cwd()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    matches = sorted((root / "source").glob(args.video_glob))
    if not matches:
        raise FileNotFoundError(f"No video matching source/{args.video_glob}")
    video_path = matches[0]
    print(f"Target video: {video_path}", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    default_thr = float(json.loads(Path(args.metrics).read_text(encoding="utf-8")).get("best_threshold", 0.50))
    use_thr = default_thr if args.thr is None else float(args.thr)

    scan_step = float(args.scan_step)
    stride_factor = max(1, int(round(2.0 / scan_step)))
    use_ac = bool(ckpt.get("use_ac", True))
    use_wh = bool(ckpt.get("use_wh", True))

    wav_16k = decode_audio_16k(video_path, sr=16000)

    if stride_factor == 1:
        clip_cache = Path(args.clip_cache) if args.clip_cache else (out_dir / f"{args.prefix}_clip_features.npz")
        if clip_cache.is_file():
            d = np.load(clip_cache)
            vf = d["features"].astype(np.float32)
            duration = float(d["duration"])
        else:
            vf, duration = extract_clip_visual(video_path, device, clip_sec=2.0)
            np.savez_compressed(clip_cache, features=vf, duration=np.array(duration, dtype=np.float32))
        vf = vf / (np.linalg.norm(vf, axis=-1, keepdims=True) + 1e-6)
        feats = [vf]
        T = len(vf)

        if use_ac:
            ac_cache = Path(args.ac_cache) if args.ac_cache else (out_dir / f"{args.prefix}_acoustic.npz")
            if ac_cache.is_file():
                af = np.load(ac_cache)["acoustic"].astype(np.float32)
            else:
                af = compute_acoustic_features(wav_16k, num_clips=T, clip_sec=2.0, sr=16000)
                np.savez_compressed(ac_cache, acoustic=af)
            af = np.clip(af, -10.0, 10.0)
            if ckpt.get("ac_mean") is not None:
                af = (af - ckpt["ac_mean"]) / ckpt["ac_std"]
            T = min(T, len(af))
            feats.append(af)

        if use_wh:
            wh_cache = Path(args.wh_cache) if args.wh_cache else (out_dir / f"{args.prefix}_whisper.npz")
            if wh_cache.is_file():
                wf = np.load(wh_cache)["whisper"].astype(np.float32)
            else:
                dtype = torch.float16 if device.type == "cuda" else torch.float32
                proc = WhisperProcessor.from_pretrained("openai/whisper-small", local_files_only=True)
                wh_m = WhisperForConditionalGeneration.from_pretrained("openai/whisper-small", local_files_only=True, dtype=dtype).to(device).eval()
                wf = extract_whisper_encoder_features(wav_16k, T, proc, wh_m, device).astype(np.float32)
                np.savez_compressed(wh_cache, whisper=wf.astype(np.float16))
            wf = wf / (np.linalg.norm(wf, axis=-1, keepdims=True) + 1e-6)
            T = min(T, len(wf))
            feats.append(wf)

        vf_offsets = [vf[:T]]
        feat_offsets = [np.concatenate([arr[:T] for arr in feats], axis=-1)]
    else:
        dense_cache = Path(args.dense_cache) if args.dense_cache else (out_dir / f"{args.prefix}_dense_{scan_step:.2f}s.npz")
        if dense_cache.is_file():
            dz = np.load(dense_cache)
            vf_dense = dz["vf"].astype(np.float32)
            af_dense = dz["af"].astype(np.float32) if "af" in dz else None
            wf_dense = dz["wf"].astype(np.float32) if "wf" in dz else None
            duration = float(dz["duration"])
            print(f"Loaded dense {scan_step:.2f}s cache: vf={vf_dense.shape}", flush=True)
        else:
            vf_dense, duration = extract_clip_visual(video_path, device, clip_sec=scan_step)
            T_dense = len(vf_dense)
            af_dense = np.zeros((T_dense, 20), dtype=np.float32) if use_ac else None
            wf_dense = np.zeros((T_dense, 768), dtype=np.float16) if use_wh else None

            if use_wh:
                dtype = torch.float16 if device.type == "cuda" else torch.float32
                proc = WhisperProcessor.from_pretrained("openai/whisper-small", local_files_only=True)
                wh_m = WhisperForConditionalGeneration.from_pretrained("openai/whisper-small", local_files_only=True, dtype=dtype).to(device).eval()

            t_aud = time.time()
            for m in range(stride_factor):
                n_m = len(vf_dense[m::stride_factor])
                shift_samples = int(round(m * scan_step * 16000))
                wav_m = wav_16k[shift_samples:]
                if use_ac:
                    af_m = compute_acoustic_features(wav_m, num_clips=n_m, clip_sec=2.0, sr=16000)
                    af_dense[m::stride_factor] = af_m[:n_m]
                if use_wh:
                    wf_m = extract_whisper_encoder_features(wav_m, n_m, proc, wh_m, device)
                    wf_dense[m::stride_factor] = wf_m[:n_m]
                print(f"  Audio/Whisper offset {m + 1}/{stride_factor} done ({time.time() - t_aud:.1f}s)", flush=True)

            save_dict = {"vf": vf_dense.astype(np.float16), "duration": np.array(duration, dtype=np.float32)}
            if af_dense is not None:
                save_dict["af"] = af_dense.astype(np.float32)
            if wf_dense is not None:
                save_dict["wf"] = wf_dense.astype(np.float16)
            np.savez_compressed(dense_cache, **save_dict)

        vf_dense = vf_dense / (np.linalg.norm(vf_dense, axis=-1, keepdims=True) + 1e-6)
        if use_ac and af_dense is not None:
            af_dense = np.clip(af_dense, -10.0, 10.0)
            if ckpt.get("ac_mean") is not None:
                af_dense = (af_dense - ckpt["ac_mean"]) / ckpt["ac_std"]
        if use_wh and wf_dense is not None:
            wf_dense = wf_dense.astype(np.float32)
            wf_dense = wf_dense / (np.linalg.norm(wf_dense, axis=-1, keepdims=True) + 1e-6)

        vf_offsets, feat_offsets = [], []
        for m in range(stride_factor):
            vm_slice = vf_dense[m::stride_factor]
            parts = [vm_slice]
            if use_ac and af_dense is not None:
                parts.append(af_dense[m::stride_factor])
            if use_wh and wf_dense is not None:
                parts.append(wf_dense[m::stride_factor])
            Tm = min(len(p) for p in parts)
            vf_offsets.append(vm_slice[:Tm])
            feat_offsets.append(np.concatenate([p[:Tm] for p in parts], axis=-1))

    model = MultimodalHighlightNet(
        vis_dim=ckpt["vis_dim"],
        ac_dim=ckpt["ac_dim"],
        wh_dim=ckpt["wh_dim"],
        hidden_dim=ckpt["hidden_dim"],
        nhead=ckpt["nhead"],
        num_layers=ckpt["num_layers"],
        dropout=ckpt["dropout"],
        max_clips=ckpt["max_clips"],
        use_ac=use_ac,
        use_wh=use_wh,
    ).to(device)
    model.load_state_dict({k: v.to(device) for k, v in ckpt["state"].items()})

    probs_per_offset = [predict_full_mm(model, fm, device, window_size=ckpt["max_clips"], stride=37) for fm in feat_offsets]
    if args.vis_ckpt and args.vis_weight > 0.0:
        vckpt = torch.load(args.vis_ckpt, map_location="cpu", weights_only=False)
        vm = TemporalHighlightNet(
            in_dim=vckpt["in_dim"], hidden_dim=vckpt["hidden_dim"], nhead=vckpt["nhead"],
            num_layers=vckpt["num_layers"], dropout=vckpt["dropout"], max_clips=vckpt["max_clips"],
        ).to(device)
        vm.load_state_dict({k: v.to(device) for k, v in vckpt["state"].items()})
        w_v = float(args.vis_weight)
        for m in range(stride_factor):
            vis_p = predict_full_match(vm, vf_offsets[m], device, window_size=vckpt["max_clips"], stride=37)
            probs_per_offset[m] = w_v * vis_p + (1.0 - w_v) * probs_per_offset[m]
        print(f"Applied visual-lead ensemble: w_vis={w_v:.2f}, w_mm={1.0 - w_v:.2f}", flush=True)

    if stride_factor == 1:
        probs = probs_per_offset[0]
    else:
        total_len = sum(len(p) for p in probs_per_offset)
        probs = np.zeros(total_len, dtype=np.float32)
        for m, pm in enumerate(probs_per_offset):
            probs[m::stride_factor] = pm

    smooth_k = 3 if scan_step >= 1.5 else max(3, int(round(2.5 / scan_step)) | 1)
    print(f"Scan step: {scan_step:.2f}s (offsets={stride_factor}, smooth_k={smooth_k}, len={len(probs)})", flush=True)
    print("prob quantiles:", np.round(np.quantile(probs, [0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 1.0]), 4), flush=True)
    for t_scan in [0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]:
        iv = probs_to_intervals(probs, scan_step, t_scan, smooth_k, args.merge_gap, 4.0, args.pad_before, args.pad_after, duration)
        print(f"  thr={t_scan:.2f}: n={len(iv)}, dur={sum(e - s for s, e in iv):.1f}s", flush=True)

    if args.inspect_only:
        return

    core_intervals = probs_to_intervals(
        probs, scan_step, use_thr, smooth_k, args.merge_gap, 4.0, 0.0, 0.0, duration
    )
    tr_cache = Path(args.transcript_cache) if args.transcript_cache else (out_dir / f"{args.prefix}_transcript.json")
    probe_intervals = [(max(0.0, s - max(args.pad_before, 6.5)), min(duration, e + args.pad_after)) for s, e in core_intervals]
    speech_segs = transcribe_around_intervals(wav_16k, probe_intervals, device, tr_cache, duration)
    if args.adaptive_leadin:
        raw_intervals = apply_adaptive_leadin(
            core_intervals, probs, speech_segs, duration,
            clip_sec=scan_step, base_pad_before=args.pad_before, pad_after=args.pad_after, merge_gap=args.merge_gap,
        )
    else:
        raw_intervals = probs_to_intervals(
            probs, scan_step, use_thr, smooth_k, args.merge_gap, 4.0, args.pad_before, args.pad_after, duration
        )
    if args.no_speech_snap:
        final_intervals = raw_intervals
    else:
        final_intervals = snap_intervals_to_speech(raw_intervals, speech_segs, wav_16k, duration)

    print(
        f"Intervals: raw={len(raw_intervals)} ({sum(e-s for s,e in raw_intervals):.1f}s) -> "
        f"speech-snapped={len(final_intervals)} ({sum(e-s for s,e in final_intervals):.1f}s) at thr={use_thr:.2f}",
        flush=True,
    )

    # Save timeline plot
    times = np.arange(len(probs)) * scan_step / 60.0
    fig, ax = plt.subplots(figsize=(16, 4.8))
    ax.plot(times, probs, color="#1f77b4", linewidth=1.1, label="Multimodal Prob")
    ax.axhline(use_thr, color="red", linestyle="--", linewidth=1.0, label=f"Threshold ({use_thr:.2f})")
    for i, (s, e) in enumerate(final_intervals):
        ax.axvspan(s / 60.0, e / 60.0, color="orange", alpha=0.35, label=f"Speech-Snapped Clips (n={len(final_intervals)})" if i == 0 else None)
    ax.set_title(f"{args.prefix.upper()} Multimodal + Speech-Snapped Auto-Highlights")
    ax.set_xlabel("Time (minutes)")
    ax.set_ylabel("Highlight Probability")
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(out_dir / f"{args.prefix}_timeline.png", dpi=200)
    plt.close(fig)

    clips_dir = out_dir / "auto_clips"
    if clips_dir.exists():
        for old in clips_dir.glob("highlight_*.mp4"):
            old.unlink()
    clips_dir.mkdir(parents=True, exist_ok=True)

    ffmpeg_exe = shutil.which("ffmpeg") or imageio_ffmpeg.get_ffmpeg_exe()
    rows = []
    clip_paths = []
    for idx, (s, e) in enumerate(final_intervals, start=1):
        out_mp4 = clips_dir / f"highlight_{idx:03d}.mp4"
        clip_dur = max(0.5, e - s)
        fade_out_st = max(0.15, clip_dur - 0.22)
        afade_filter = f"afade=t=in:st=0:d=0.12,afade=t=out:st={fade_out_st:.2f}:d=0.22"
        subprocess.run(
            [
                ffmpeg_exe, "-y", "-loglevel", "error",
                "-ss", f"{s:.2f}", "-i", str(video_path), "-t", f"{clip_dur:.2f}",
                "-af", afade_filter,
                "-c:v", "libx264", "-preset", "fast", "-c:a", "aac",
                str(out_mp4),
            ],
            check=True,
        )
        clip_paths.append(out_mp4)
        si = min(len(probs) - 1, max(0, int(s // scan_step)))
        ei = min(len(probs), max(si + 1, int(np.ceil(e / scan_step))))
        rows.append({
            "clip": out_mp4.name,
            "start": round(s, 2),
            "end": round(e, 2),
            "start_mmss": fmt_mmss(s),
            "end_mmss": fmt_mmss(e),
            "duration": round(e - s, 2),
            "max_prob": round(float(probs[si:ei].max()), 4),
            "mean_prob": round(float(probs[si:ei].mean()), 4),
            "speech_preview": summarize_speech_in_window(s, e, speech_segs),
        })
        print(f"  [{idx:02d}/{len(final_intervals)}] {out_mp4.name}: {fmt_mmss(s)}~{fmt_mmss(e)} ({e-s:.1f}s) | {rows[-1]['speech_preview'][:50]}", flush=True)

    pd.DataFrame(rows).to_csv(out_dir / "auto_highlights.csv", index=False)
    if clip_paths:
        concat_txt = clips_dir / "concat_list.txt"
        concat_txt.write_text("\n".join(f"file '{p.resolve().as_posix()}'" for p in clip_paths), encoding="utf-8")
        reel_path = out_dir / args.reel_name
        subprocess.run(
            [ffmpeg_exe, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(concat_txt), "-c", "copy", str(reel_path)],
            check=True,
        )
        print(f"Saved highlight reel: {reel_path} ({sum(r['duration'] for r in rows):.1f}s across {len(clip_paths)} clips)", flush=True)


if __name__ == "__main__":
    main()
