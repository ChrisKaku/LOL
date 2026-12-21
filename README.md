# LoL S16 多模態賽事精華自動剪輯系統

結合 **CLIP 視覺語意**、**STFT 聲學韻律（20 維）** 與 **Whisper 語音編碼（768 維）** 的《英雄聯盟》賽事精華自動偵測與語音邊界修復系統。支援從完整賽局 VOD 自動學習高光片段，並透過 `0.25s` 密集掃描、人聲頻段（`300–3400 Hz`）SOS 帶通 VAD、句法完整度評分與音訊淡入淡出，輸出對話完整且無過擬合的精華總片。

---

## 核心程式結構

### 1. 資料建置與多模態特徵提取
- `build_s16_dataset.py`：提取 S16 比賽 VOD 與精華片每 2 秒 CLIP (`ViT-B/32`) 視覺向量，透過餘弦相似度矩陣 $\hat{H}\hat{V}^\top$ 自動對齊 21 場比賽（17 場訓練、4 場 `GEN VS BLG` 決賽驗證），輸出 `outputs/s16_dataset/s16_train.jsonl`、`s16_val.jsonl` 與 `s16_alignment_summary.csv`。
- `extract_s16_acoustic.py`：解碼 16kHz 音訊並以 STFT 提取 20 維聲學韻律特徵（對數 RMS、250ms 子窗動態、波峰因數、過零率、低／中／高頻能量比、頻譜質心、頻譜通量與整場 Z-score／局部差分）。
- `extract_s16_whisper.py`：以 `openai/whisper-small` Encoder 提取每 2 秒平均池化之 768 維語音語意向量。

### 2. 模型訓練與消融評估
- `train_s16.py`：純視覺基準模型 `TemporalHighlightNet`（`1D-Conv + TransformerEncoder`），支援從頭訓練、微調與混合 2023/S16 訓練比較，輸出於 `outputs/s16_model/`。
- `train_s16_multimodal.py`：三模態融合模型 `MultimodalHighlightNet`（視覺 `512→256` + 聲學 `20→64` + 語音 `768→192` + `LayerNorm` + `Modality Dropout` + `TransformerEncoder`），輸出最佳權重 `outputs/s16_multimodal/highlight_model_s16_mm.pt` 與消融比較結果。

### 3. 實戰自動剪輯推論
- `run_autoclip_av.py`（主力推論腳本）：
  - `--scan-step 0.25` 交錯多偏移掃描 + `--adaptive-leadin` 動態前因延伸（單殺、機率斜坡、開戰關鍵字）
  - Whisper 視窗級轉錄 + 重疊片段去重
  - `300–3400 Hz` 4 階 Butterworth SOS 帶通濾波器偵測 `>=450ms` 持續靜音 + 句尾完整度懲罰 + `ffmpeg afade` 淡入淡出
- `run_autoclip.py`：早期純視覺推論腳本（配合 `outputs/highlight_model.pt`）。
- `LoL_Progress_Colab.ipynb`：原始 Colab 開發與實驗筆記本。

### 4. 技術報告
- [`outputs/LoL_S16_Matrix_Theory_Report.pdf`](outputs/LoL_S16_Matrix_Theory_Report.pdf)：從矩陣理論與線性系統角度撰寫之完整數學推導與程式使用報告（12 頁 PDF）。

---

## 驗證集量化指標（`GEN VS BLG` S16 決賽 4 場，未見過驗證集）

| 模型版本 | 最佳門檻 | Accuracy | Precision | Recall | F1 Score | AP (PR-AUC) | SegRec@0.5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `baseline_2023`（舊版視覺） | — | 0.3315 | 0.1103 | 0.8237 | 0.1946 | 0.1339 | 0.0063 |
| `s16_scratch`（S16 純視覺從頭） | 0.65 | 0.8615 | 0.3635 | 0.5501 | 0.4377 | 0.3998 | 0.1076 |
| `s16_finetune`（S16 純視覺微調） | 0.65 | 0.8721 | 0.3898 | 0.5388 | 0.4523 | 0.4046 | 0.0949 |
| `visual_acoustic`（視覺＋聲學） | 0.60 | **0.8858** | **0.4336** | 0.5388 | 0.4805 | **0.4416** | 0.1203 |
| `visual_whisper`（視覺＋語音） | 0.45 | 0.8680 | 0.3912 | 0.6234 | 0.4807 | 0.4112 | **0.1582** |
| **`visual_acoustic_whisper`（三模態）** | **0.50** | 0.8617 | 0.3820 | **0.6643** | **0.4851** | 0.4310 | 0.1329 |

---

## 快速執行指令

```bash
# 1. 建立資料集與多模態特徵（需將比賽 VOD 與精華放入 source/英雄联盟冠军赛S16/）
python -u build_s16_dataset.py
python -u extract_s16_acoustic.py
python -u extract_s16_whisper.py

# 2. 訓練三模態模型與消融實驗
python -u train_s16_multimodal.py

# 3. 執行自動精華剪輯（通用參數）
python -u run_autoclip_av.py \
  --video-glob "英雄联盟冠军赛S16/*IG*TES*/2.mp4" \
  --out-dir "outputs/ig_tes_g2_final" \
  --prefix "ig_tes_g2_final" \
  --scan-step 0.25 --thr 0.50 --pad-before 2.0 --pad-after 4.0 --merge-gap 6.0 --adaptive-leadin
```

### IG vs TES 實戰輸出紀錄（通用鎖定參數）
- **Game 1**（`1.mp4`, 2603.1s）：17 片段、總長 `877.1s` → `outputs/ig_tes_g1_final/`
- **Game 2 盲測**（`2.mp4`, 3349.9s）：21 片段、總長 `1294.6s` → `outputs/ig_tes_g2_final/`

> 註：原始影片（`source/`）、剪輯輸出 `.mp4`、外部資料集 `lol-highlight-dataset-main/` 及大型特徵快取 `.npz` 已透過 `.gitignore` 排除，避免超過 GitHub 單檔限制。
