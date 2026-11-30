# LoL 精華片段自動偵測與剪輯 (`TemporalHighlightNet`)

使用 `lol-highlight-dataset` 訓練時序精華偵測模型（`1D-Conv + Transformer Encoder`），支援針對完整賽事 `.mp4` 影片抽取每 2 秒 CLIP `ViT-B/32` 特徵、滑動視窗推論精華機率並以 `ffmpeg` 自動剪輯與合併。

## 專案檔案說明

- `LoL_Progress_Colab.ipynb`：完整訓練、驗證評估、圖表繪製與 Colab 推論剪輯筆記本。
- `run_autoclip.py`：本機長影片推論與自動剪輯 CLI 腳本（支援特徵快取與峰值門檻掃描）。
- `outputs/`：訓練權重（`highlight_model.pt`）、驗證指標（`metrics.json`、`training_log.csv`、`confusion_matrix.png`、`training_curves.png`、`val_timeline_examples.png`）及 S16 影片推論結果。
- `outputs/p97/`：P97 解說賽事影片推論結果。

## 驗證集指標 (`clip_only`, `threshold=0.50`)

- Accuracy：`0.8635`
- Precision：`0.7888`
- Recall：`0.8087`
- F1-score：`0.7986`
- Average Precision：`0.8908`
- SegRec@IoU=0.5：`0.5195`

## 實戰影片推論測試

| 測試影片 | 總長度 | 使用門檻 | 偵測片段數 | 精華總時長 | 時間軸結果 |
|---|---:|---:|---:|---:|---|
| S16 GEN.Ruler EZ 第一視角 | 3217.13s | 0.992 | 25 | 438.0s | `outputs/s16_timeline.png` |
| P97-② 灣灣解說 | 3856.49s | 0.965 | 25 | 400.0s | `outputs/p97/p97_timeline.png` |

> 註：原始 `.mp4` 影片檔、剪輯輸出 `.mp4` 以及外部資料集 `lol-highlight-dataset-main/` 因檔案大小超過 GitHub 單檔限制已於 `.gitignore` 排除。執行 `run_autoclip.py` 時將影片放入 `source/` 後即可重現剪輯：
>
> ```bash
> python run_autoclip.py --video-glob "*P97*.mp4" --out-dir outputs/p97 --prefix p97 --thr 0.965
> ```
