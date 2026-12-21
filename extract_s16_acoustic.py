import json
import time
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from scipy.signal import stft


def decode_audio_16k(video_path: Path, sr: int = 16000) -> np.ndarray:
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    proc = __import__("subprocess").run(
        [ff, "-i", str(video_path), "-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-loglevel", "error", "pipe:1"],
        capture_output=True,
        check=True,
    )
    return np.frombuffer(proc.stdout, dtype=np.float32)


def compute_acoustic_features(wav: np.ndarray, num_clips: int, clip_sec: float = 2.0, sr: int = 16000) -> np.ndarray:
    """Compute 20-dim per-2s acoustic & prosody features aligned to num_clips."""
    samples_per_clip = int(round(sr * clip_sec))
    sub_samples = int(round(sr * 0.25))  # 250ms sub-frames (8 per 2s clip)

    # Precompute STFT for spectral features (nperseg=512 -> 32ms window, hop=256)
    f_bins, _, Zxx = stft(wav, fs=sr, nperseg=512, noverlap=256, boundary=None)
    mag = np.abs(Zxx)  # (F, frames)
    power = mag ** 2
    frames_per_clip = (samples_per_clip - 256) // 256 + 1

    bass_mask = (f_bins >= 50) & (f_bins < 300)
    vocal_mask = (f_bins >= 300) & (f_bins < 3000)
    high_mask = (f_bins >= 3000) & (f_bins <= 8000)

    raw_feats = np.zeros((num_clips, 12), dtype=np.float32)
    frames_per_sec = sr / 256.0

    for i in range(num_clips):
        s = i * samples_per_clip
        e = s + samples_per_clip
        seg = wav[s:e]
        if len(seg) < sub_samples:
            continue

        rms = float(np.sqrt(np.mean(seg ** 2) + 1e-10))
        log_rms = float(np.log10(rms + 1e-6))
        peak = float(np.max(np.abs(seg)) + 1e-6)
        crest = float(peak / (rms + 1e-6))
        zcr = float(np.mean(np.abs(np.diff(np.signbit(seg)))) )

        # Sub-frame 250ms RMS dynamics (captures bursts / shout peaks inside 2s)
        n_sub = len(seg) // sub_samples
        if n_sub >= 1:
            sub_rms = np.sqrt(np.mean(seg[: n_sub * sub_samples].reshape(n_sub, sub_samples) ** 2, axis=1) + 1e-10)
            sub_max = float(np.log10(np.max(sub_rms) + 1e-6))
            sub_std = float(np.std(np.log10(sub_rms + 1e-6)))
            sub_p90_p10 = float(np.log10(np.percentile(sub_rms, 90) + 1e-6) - np.log10(np.percentile(sub_rms, 10) + 1e-6))
        else:
            sub_max, sub_std, sub_p90_p10 = log_rms, 0.0, 0.0

        # Spectral frame slice
        fs = int(i * clip_sec * frames_per_sec)
        fe = min(mag.shape[1], int((i + 1) * clip_sec * frames_per_sec))
        if fe > fs:
            p_slice = power[:, fs:fe]
            m_slice = mag[:, fs:fe]
            tot_p = float(np.sum(p_slice) + 1e-10)
            bass_r = float(np.sum(p_slice[bass_mask]) / tot_p)
            vocal_r = float(np.sum(p_slice[vocal_mask]) / tot_p)
            high_r = float(np.sum(p_slice[high_mask]) / tot_p)
            centroid = float(np.sum(f_bins[:, None] * m_slice) / (np.sum(m_slice) + 1e-10) / 8000.0)
            flux = float(np.mean(np.sqrt(np.sum(np.diff(m_slice, axis=1) ** 2, axis=0)))) if m_slice.shape[1] > 1 else 0.0
        else:
            bass_r = vocal_r = high_r = centroid = flux = 0.0

        raw_feats[i] = [
            log_rms, sub_max, sub_std, sub_p90_p10, crest, zcr,
            bass_r, vocal_r, high_r, centroid, flux,
            float(np.log1p(flux)),
        ]

    # Match-level normalization & temporal derivatives (8 extra dims -> total 20 dims)
    lr = raw_feats[:, 0]
    lr_mean, lr_std = float(np.mean(lr)), float(np.std(lr) + 1e-6)
    lr_z = (lr - lr_mean) / lr_std

    sm = raw_feats[:, 1]
    sm_z = (sm - float(np.mean(sm))) / float(np.std(sm) + 1e-6)

    # Local 30s (15 clips) baseline z-score to detect sudden excitement spikes
    win = 15
    pad_lr = np.pad(lr, (win // 2, win // 2), mode="edge")
    local_mean = np.convolve(pad_lr, np.ones(win, dtype=np.float32) / win, mode="valid")[:num_clips]
    local_diff = lr - local_mean

    # Temporal deltas (current vs previous 2s and 6s)
    d1 = np.zeros(num_clips, dtype=np.float32)
    d1[1:] = lr[1:] - lr[:-1]
    d3 = np.zeros(num_clips, dtype=np.float32)
    d3[3:] = lr[3:] - lr[:-3]

    # Vocal energy z-score & high-freq excitement z-score
    voc = raw_feats[:, 7]
    voc_z = (voc - float(np.mean(voc))) / float(np.std(voc) + 1e-6)
    hi = raw_feats[:, 8]
    hi_z = (hi - float(np.mean(hi))) / float(np.std(hi) + 1e-6)
    fl = raw_feats[:, 11]
    fl_z = (fl - float(np.mean(fl))) / float(np.std(fl) + 1e-6)

    extra = np.stack([lr_z, sm_z, local_diff, d1, d3, voc_z, hi_z, fl_z], axis=-1).astype(np.float32)
    return np.concatenate([raw_feats, extra], axis=-1).astype(np.float32)


def process_video(video_path: Path, num_clips: int, out_npz: Path):
    if out_npz.is_file():
        return True, 0.0
    t0 = time.time()
    wav = decode_audio_16k(video_path, sr=16000)
    feats = compute_acoustic_features(wav, num_clips=num_clips, clip_sec=2.0, sr=16000)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, acoustic=feats)
    return False, time.time() - t0


def main():
    root = Path.cwd()
    s16_dir = root / "outputs" / "s16_dataset"
    ac_dir = s16_dir / "features_acoustic"
    s16_root = root / "source" / "英雄联盟冠军赛S16"

    for jp in [s16_dir / "s16_train.jsonl", s16_dir / "s16_val.jsonl"]:
        with open(jp, "r", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                vid_path = s16_root / row["series"] / row["vod_name"]
                out_npz = ac_dir / f"{row['match_id']}_acoustic.npz"
                cached, dt = process_video(vid_path, int(row["num_clips"]), out_npz)
                print(f"  {row['match_id']}: shape=({row['num_clips']}, 20) ({'cached' if cached else f'{dt:.1f}s'})", flush=True)

    # Also extract for IG vs TES G1 and P97
    extras = [
        ("ig_tes_g1", s16_root / "湾湾解说 IG VS TES S16淘汰赛 Day8" / "1.mp4", root / "outputs" / "ig_tes_g1" / "ig_tes_g1_clip_features.npz", root / "outputs" / "ig_tes_g1" / "ig_tes_g1_acoustic.npz"),
        ("p97", root / "source" / "P97-② 湾湾解说.mp4", root / "outputs" / "p97" / "p97_clip_features.npz", root / "outputs" / "p97" / "p97_acoustic.npz"),
    ]
    for name, vpath, clip_npz, out_npz in extras:
        if vpath.is_file() and clip_npz.is_file():
            n_clips = int(len(np.load(clip_npz)["features"]))
            cached, dt = process_video(vpath, n_clips, out_npz)
            print(f"  [{name}]: shape=({n_clips}, 20) ({'cached' if cached else f'{dt:.1f}s'})", flush=True)


if __name__ == "__main__":
    main()
