import json
import subprocess
import time
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor


def decode_audio_16k(video_path: Path, sr: int = 16000) -> np.ndarray:
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    proc = subprocess.run(
        [ff, "-i", str(video_path), "-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-loglevel", "error", "pipe:1"],
        capture_output=True,
        check=True,
    )
    return np.frombuffer(proc.stdout, dtype=np.float32)


def extract_whisper_encoder_features(
    wav: np.ndarray,
    num_clips: int,
    processor: WhisperProcessor,
    model: WhisperForConditionalGeneration,
    device: torch.device,
    sr: int = 16000,
    batch_size: int = 8,
) -> np.ndarray:
    """Extract 768-dim Whisper-small encoder embeddings aligned to 2s clips."""
    chunk_sec = 30.0
    clips_per_chunk = 15  # 30s / 2s
    chunk_samples = int(chunk_sec * sr)  # 480,000
    n_chunks = int(np.ceil(num_clips / clips_per_chunk))

    chunks = []
    for c in range(n_chunks):
        s = c * chunk_samples
        e = s + chunk_samples
        seg = wav[s:e]
        if len(seg) < chunk_samples:
            pad = np.zeros(chunk_samples, dtype=np.float32)
            pad[: len(seg)] = seg
            seg = pad
        chunks.append(seg)

    encoder = model.get_encoder()
    all_embs = []
    with torch.no_grad():
        for i in range(0, len(chunks), batch_size):
            batch_wavs = chunks[i : i + batch_size]
            inputs = processor(batch_wavs, sampling_rate=sr, return_tensors="pt")
            inp_feats = inputs.input_features.to(device=device, dtype=model.dtype)
            enc_out = encoder(inp_feats).last_hidden_state  # (B, 1500, 768)
            B, L, D = enc_out.shape
            # 1500 frames -> 15 clips of 100 frames (2s each)
            pooled = enc_out.view(B, clips_per_chunk, L // clips_per_chunk, D).mean(dim=2)
            pooled = pooled / (pooled.norm(dim=-1, keepdim=True) + 1e-6)
            all_embs.append(pooled.float().cpu().numpy().reshape(-1, D))

    arr = np.concatenate(all_embs, axis=0)[:num_clips].astype(np.float16)
    return arr


def process_video(video_path: Path, num_clips: int, out_npz: Path, processor, model, device):
    if out_npz.is_file():
        return True, 0.0
    t0 = time.time()
    wav = decode_audio_16k(video_path, sr=16000)
    emb = extract_whisper_encoder_features(wav, num_clips, processor, model, device)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, whisper=emb)
    return False, time.time() - t0


def main():
    root = Path.cwd()
    s16_dir = root / "outputs" / "s16_dataset"
    wh_dir = s16_dir / "features_whisper"
    s16_root = root / "source" / "英雄联盟冠军赛S16"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    model_id = "openai/whisper-small"
    processor = WhisperProcessor.from_pretrained(model_id, local_files_only=True)
    model = WhisperForConditionalGeneration.from_pretrained(model_id, local_files_only=True, torch_dtype=dtype).to(device)
    model.eval()
    print(f"Loaded {model_id} on {device} ({dtype})", flush=True)

    for jp in [s16_dir / "s16_train.jsonl", s16_dir / "s16_val.jsonl"]:
        with open(jp, "r", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                vid_path = s16_root / row["series"] / row["vod_name"]
                out_npz = wh_dir / f"{row['match_id']}_whisper.npz"
                cached, dt = process_video(vid_path, int(row["num_clips"]), out_npz, processor, model, device)
                print(f"  {row['match_id']}: shape=({row['num_clips']}, 768) ({'cached' if cached else f'{dt:.1f}s'})", flush=True)

    extras = [
        ("ig_tes_g1", s16_root / "湾湾解说 IG VS TES S16淘汰赛 Day8" / "1.mp4", root / "outputs" / "ig_tes_g1" / "ig_tes_g1_clip_features.npz", root / "outputs" / "ig_tes_g1" / "ig_tes_g1_whisper.npz"),
        ("p97", root / "source" / "P97-② 湾湾解说.mp4", root / "outputs" / "p97" / "p97_clip_features.npz", root / "outputs" / "p97" / "p97_whisper.npz"),
    ]
    for name, vpath, clip_npz, out_npz in extras:
        if vpath.is_file() and clip_npz.is_file():
            n_clips = int(len(np.load(clip_npz)["features"]))
            cached, dt = process_video(vpath, n_clips, out_npz, processor, model, device)
            print(f"  [{name}]: shape=({n_clips}, 768) ({'cached' if cached else f'{dt:.1f}s'})", flush=True)


if __name__ == "__main__":
    main()
