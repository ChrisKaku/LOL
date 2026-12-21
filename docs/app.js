(function () {
  const DATA = window.LOL_PROJECT_DATA || {};

  // Mobile menu
  const navToggle = document.getElementById("navToggle");
  const navLinks = document.getElementById("navLinks");
  navToggle?.addEventListener("click", () => navLinks.classList.toggle("open"));
  navLinks?.querySelectorAll("a").forEach((a) =>
    a.addEventListener("click", () => navLinks.classList.remove("open"))
  );

  // 1. Pipeline Interactive Cards
  const pipelineStages = [
    {
      num: "STAGE 01",
      title: "CLIP 自動標註對齊",
      dim: "S = ĤV̂ᵀ (512D)",
      desc: "無需人工逐格拉時間軸，以預訓練 CLIP ViT-B/32 提取官方精華與完整 VOD 每 2 秒影格的 L2 單位向量，單次 GEMM 矩陣乘法求得餘弦相似度矩陣。",
      bullets: [
        "以每列最高相似度第 75 百分位（p75_sim 實測 0.9855–0.9902）自動配對 BO5 正確局次。",
        "保留相似度 ≥ 0.90、單調步長 0 ≤ Δj ≤ 3 且連續命中 ≥ 2 格之區間，並填補 1 格轉場空隙。",
        "實作模組：build_s16_dataset.py"
      ],
      formulaLabel: "內積空間與餘弦相似度矩陣",
      formula: "ĥ_i = h_i / ||h_i||₂,  v̂_j = v_j / ||v_j||₂\nS = Ĥ V̂ᵀ ∈ ℝ^(N_hl × N_vod)\nS[i, j] = ⟨ĥ_i, v̂_j⟩ = cos(θ_{i,j})"
    },
    {
      num: "STAGE 02",
      title: "STFT 酉矩陣聲學",
      dim: "20 維韻律特徵",
      desc: "將 16kHz 音軌以視窗 N=512 (32ms)、步長 H_s=256 (16ms) 執行短時距傅立葉轉換，提取音量突增與頻譜結構變化。",
      bullets: [
        "利用頻率遮罩計算低頻 (50–300Hz)、主播人聲 (300–3000Hz) 與尖叫/金屬音效 (3000–8000Hz) 能量佔比。",
        "結合 250ms 子窗峰值、波峰因數、過零率、頻譜質心、L2 頻譜通量與全場 Z-score / 30s 局部突增差分。",
        "實作模組：extract_s16_acoustic.py"
      ],
      formulaLabel: "酉矩陣變換與 Parseval 能量守恆",
      formula: "Z = F · (W ⊙ X_frame),   F* F = I_N\n||Z[:, m]||₂² = ||W ⊙ X_frame[:, m]||₂²\nE_band[m] = m_bandᵀ P[:, m],  P = |Z|²"
    },
    {
      num: "STAGE 03",
      title: "Whisper 編碼與子空間投影",
      dim: "512/20/768 → 256D",
      desc: "以 openai/whisper-small Encoder 擷取每 20ms 隱藏狀態並均值池化對齊 2 秒格，再將三種異質模態投影至可控制通道比例。",
      bullets: [
        "獨立線性投影 + LayerNorm：CLIP 512→256、STFT 20→64、Whisper 768→192，避免高維向量主導梯度。",
        "串接為 512 維後再由 W_fuse 壓縮至 256 維共同表徵流形。",
        "訓練啟用 Modality Dropout (drop_p = 0.1) 隨機遮蔽聲學與語音，強迫模型保留純視覺辨識能力。"
      ],
      formulaLabel: "子空間投影與融合矩陣",
      formula: "h_vis = LN(W_vis x_vis),   W_vis ∈ ℝ^(256×512)\nh_ac  = LN(W_ac  x_ac ),   W_ac  ∈ ℝ^(64×20)\nh_wh  = LN(W_wh  x_wh ),   W_wh  ∈ ℝ^(192×768)\nh_0   = GELU(W_fuse [h_vis; h_ac; h_wh])"
    },
    {
      num: "STAGE 04",
      title: "Toeplitz 捲積與 Transformer",
      dim: "2×Conv1d + 4-Head",
      desc: "透過帶狀 Toeplitz 一維捲積抓局部起手與音量突增，再以兩層 4 頭 Self-Attention 整合開戰前兆與滯後賽評語音。",
      bullets: [
        "標籤軟化 k=[0.2, 0.6, 0.2]ᵀ 等價於左乘 Toeplitz 矩陣 C_toep，搭配兩層 stride=1, kernel=3 的 Conv1d。",
        "Pre-LN Transformer (d_k = 256/4 = 64) 除以 √d_k = 8，將內積變異數嚴格拉回 1 避免 Softmax 飽和。",
        "採用 pos_weight = 3.0 雙任務損失解決 9.8% 類別不平衡，選驗證 AP 最高第 7 輪權重。"
      ],
      formulaLabel: "Toeplitz 矩陣與縮放點積注意力",
      formula: "y_sal = C_toep y_bin\nAttn(Q, K, V) = softmax((Q Kᵀ) / √d_k + M_pad) V\n√d_k = √64 = 8  ⇒  Var(qᵀk / 8) = 1"
    },
    {
      num: "STAGE 05",
      title: "0.25s 交錯掃描與 SOS 切點",
      dim: "300–3400 Hz 零相位",
      desc: "推論採 8 路偏移交錯掃描細化機率解析度至 0.25 秒，並透過二階節點 (SOS) 帶通濾波找到賽評自然停頓點。",
      bullets: [
        "4 階 Butterworth (300–3400 Hz) 分解為 4 組 2×2 SOS 狀態空間矩陣，極點 |λ_i| < 1 確保 BIBO 穩定。",
        "雙向 sosfiltfilt 實現零相位延遲；每 50ms 算包絡，需連續 ≥9 幀 (450ms) 低於第 22 百分位門檻。",
        "搭配句法完整度懲罰、動態前延（短交戰 ≤12s 前延 6s / 關鍵字最高 7.5s）與 ffmpeg afade 淡出。"
      ],
      formulaLabel: "SOS 狀態空間與零相位雙向濾波",
      formula: "x_k[n+1] = [[-a_k1, -a_k2], [1, 0]] x_k[n] + [1, 0]ᵀ u_k[n]\nH_total(e^jω) = |H_SOS(e^jω)|²  (∠H_total ≡ 0)\nquiet_thr = quantile(env_raw, 0.22)"
    }
  ];

  const pipeStepsEl = document.getElementById("pipeSteps");
  const pipeDetailEl = document.getElementById("pipeDetail");

  function renderPipeline(activeIdx = 0) {
    pipeStepsEl.innerHTML = pipelineStages
      .map(
        (s, i) => `
      <button class="pipe-step ${i === activeIdx ? "active" : ""}" data-idx="${i}" type="button">
        <div class="pipe-num">${s.num}</div>
        <div class="pipe-title">${s.title}</div>
        <div class="pipe-dim">${s.dim}</div>
      </button>`
      )
      .join("");

    const cur = pipelineStages[activeIdx];
    pipeDetailEl.innerHTML = `
      <div>
        <h3>${cur.num}｜${cur.title}</h3>
        <p>${cur.desc}</p>
        <ul class="pipe-bullets">
          ${cur.bullets.map((b) => `<li>${b}</li>`).join("")}
        </ul>
      </div>
      <div class="formula-box">
        <div class="formula-label">${cur.formulaLabel}</div>
        <div class="formula-text">${cur.formula}</div>
      </div>
    `;

    pipeStepsEl.querySelectorAll(".pipe-step").forEach((btn) =>
      btn.addEventListener("click", () => renderPipeline(Number(btn.dataset.idx)))
    );
  }
  renderPipeline(0);

  // 2. Ablation & Comparison Models
  const comp = DATA.comparison || {};
  const abl = DATA.ablation || {};
  const modelRows = [
    { key: "baseline_2023", label: "baseline_2023", short: "2023 舊版視覺", data: comp.baseline_2023 },
    { key: "s16_scratch", label: "s16_scratch", short: "S16 從頭訓練", data: comp.s16_scratch },
    { key: "visual_only_s16", label: "s16_finetune", short: "S16 純視覺微調", data: abl.visual_only_s16 },
    { key: "visual_acoustic", label: "visual_acoustic", short: "視覺 + STFT", data: abl.visual_acoustic },
    { key: "visual_whisper", label: "visual_whisper", short: "視覺 + Whisper", data: abl.visual_whisper },
    { key: "visual_acoustic_whisper", label: "三模態最終模型", short: "三模態融合", data: abl.visual_acoustic_whisper, highlight: true },
  ].filter((r) => r.data);

  const ablationChartEl = document.getElementById("ablationChart");
  const metricTabs = document.getElementById("metricTabs");

  function renderAblationChart(metricKey) {
    const vals = modelRows.map((r) => Number(r.data[metricKey] || 0));
    const maxVal = Math.max(...vals, 0.5);
    const W = 540;
    const H = 260;
    const padL = 42;
    const padR = 16;
    const padT = 22;
    const padB = 56;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;
    const barGap = 14;
    const barW = (plotW - barGap * (modelRows.length - 1)) / modelRows.length;

    const bestVal = Math.max(...vals);
    const ticks = [0, 0.25, 0.5, 0.75, 1.0].filter((t) => t <= Math.ceil(maxVal * 4) / 4 + 0.01);

    const gridSvg = ticks
      .map((t) => {
        const y = padT + plotH - (t / Math.max(maxVal * 1.12, 0.01)) * plotH;
        return `<line x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}" stroke="rgba(212,211,232,0.14)" />
                <text x="${padL - 6}" y="${(y + 4).toFixed(1)}" text-anchor="end" fill="#a6a8c3" font-size="10">${(t * 100).toFixed(0)}%</text>`;
      })
      .join("");

    const barsSvg = modelRows
      .map((r, i) => {
        const v = Number(r.data[metricKey] || 0);
        const h = (v / Math.max(maxVal * 1.12, 0.01)) * plotH;
        const x = padL + i * (barW + barGap);
        const y = padT + plotH - h;
        const isBest = Math.abs(v - bestVal) < 1e-6;
        const fill = isBest ? "#46b7a8" : r.highlight ? "#6855b0" : "#516bba";
        return `
          <rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${barW.toFixed(1)}" height="${Math.max(h, 2).toFixed(1)}" rx="6" fill="${fill}" opacity="${isBest ? 1 : 0.85}" />
          <text x="${(x + barW / 2).toFixed(1)}" y="${(y - 6).toFixed(1)}" text-anchor="middle" fill="${isBest ? "#7ae5d7" : "#f3f3fa"}" font-size="11" font-weight="700">${(v * 100).toFixed(1)}%</text>
          <text x="${(x + barW / 2).toFixed(1)}" y="${H - 28}" text-anchor="middle" fill="#d0d2e8" font-size="10">${r.short}</text>
        `;
      })
      .join("");

    ablationChartEl.innerHTML = `
      <svg viewBox="0 0 ${W} ${H}" width="100%" height="auto" role="img" aria-label="消融指標長條圖">
        ${gridSvg}
        ${barsSvg}
      </svg>
    `;
  }

  metricTabs?.querySelectorAll(".tab-btn").forEach((btn) =>
    btn.addEventListener("click", () => {
      metricTabs.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      renderAblationChart(btn.dataset.metric);
    })
  );
  renderAblationChart("f1");

  // Fill ablation table
  const ablTbody = document.querySelector("#ablationTable tbody");
  const bestMetrics = {
    precision: Math.max(...modelRows.map((r) => r.data.precision)),
    recall: Math.max(...modelRows.filter((r) => r.key !== "baseline_2023").map((r) => r.data.recall)),
    f1: Math.max(...modelRows.map((r) => r.data.f1)),
    ap: Math.max(...modelRows.map((r) => r.data.ap)),
    seg_rec_05: Math.max(...modelRows.map((r) => r.data.seg_rec_05)),
  };

  ablTbody.innerHTML = modelRows
    .map((r) => {
      const d = r.data;
      const cls = (k) => (Math.abs(d[k] - bestMetrics[k]) < 1e-6 ? "best-cell" : "");
      return `
      <tr class="${r.highlight ? "highlight-row" : ""}">
        <td><strong>${r.label}</strong></td>
        <td>${d.best_threshold !== undefined ? d.best_threshold.toFixed(2) : "—"}</td>
        <td>${(d.accuracy * 100).toFixed(2)}%</td>
        <td class="${cls("precision")}">${(d.precision * 100).toFixed(2)}%</td>
        <td class="${cls("recall")}">${(d.recall * 100).toFixed(2)}%</td>
        <td class="${cls("f1")}">${d.f1.toFixed(4)}</td>
        <td class="${cls("ap")}">${d.ap.toFixed(4)}</td>
        <td class="${cls("seg_rec_05")}">${(d.seg_rec_05 * 100).toFixed(2)}%</td>
      </tr>`;
    })
    .join("");

  // 3. IG vs TES Explorer
  const matchConfigs = {
    g1: {
      title: "IG vs TES 第一局",
      totalSec: 2603.1,
      totalStr: "43 分 23 秒 (2,603.1s)",
      hlSec: 877.1,
      hlStr: "14 分 37 秒 (877.1s)",
      ratio: "33.7%",
      img: "assets/ig_tes_g1_final_timeline.png",
      cap: "IG vs TES 第一局：17 段自動剪輯區間與多模態機率時間軸",
      clips: DATA.ig_tes_g1 || [],
    },
    g2: {
      title: "IG vs TES 第二局（完全盲測）",
      totalSec: 3349.9,
      totalStr: "55 分 50 秒 (3,349.9s)",
      hlSec: 1294.6,
      hlStr: "21 分 35 秒 (1,294.6s)",
      ratio: "38.6%",
      img: "assets/ig_tes_g2_final_timeline.png",
      cap: "IG vs TES 第二局盲測：21 段自動剪輯區間與多模態機率時間軸",
      clips: DATA.ig_tes_g2 || [],
    },
  };

  let activeMatch = "g1";
  let selectedClipIdx = 0;

  const matchSummaryEl = document.getElementById("matchSummary");
  const timelineEl = document.getElementById("interactiveTimeline");
  const ticksEl = document.getElementById("timelineTicks");
  const durLabelEl = document.getElementById("timelineDurationLabel");
  const inspectorEl = document.getElementById("clipInspector");
  const clipListEl = document.getElementById("clipList");
  const clipSearchEl = document.getElementById("clipSearch");
  const matchImgEl = document.getElementById("matchTimelineImg");
  const matchCapEl = document.getElementById("matchTimelineCap");
  const matchFigEl = document.getElementById("matchTimelineFigure");

  function renderMatch(key) {
    activeMatch = key;
    const cfg = matchConfigs[key];
    const clips = cfg.clips;
    if (selectedClipIdx >= clips.length) selectedClipIdx = 0;

    matchSummaryEl.innerHTML = `
      <div class="ms-box"><span>場次</span><strong>${cfg.title}</strong></div>
      <div class="ms-box"><span>原始賽局時長</span><strong>${cfg.totalStr}</strong></div>
      <div class="ms-box"><span>剪出精華總長</span><strong>${cfg.hlStr}</strong></div>
      <div class="ms-box"><span>段數 / 保留比例</span><strong>${clips.length} 段 / ${cfg.ratio}</strong></div>
    `;

    durLabelEl.textContent = `00:00 → ${(cfg.totalSec / 60).toFixed(1)} min`;

    timelineEl.innerHTML = clips
      .map((c, idx) => {
        const s = Number(c.start);
        const d = Number(c.duration);
        const leftPct = (s / cfg.totalSec) * 100;
        const widthPct = Math.max((d / cfg.totalSec) * 100, 0.7);
        const prob = Number(c.max_prob);
        const bg = prob >= 0.88 ? "#46b7a8" : prob >= 0.80 ? "#6855b0" : "#516bba";
        return `<button class="tl-block ${idx === selectedClipIdx ? "selected" : ""}"
                  data-idx="${idx}"
                  style="left:${leftPct.toFixed(2)}%; width:${widthPct.toFixed(2)}%; background:${bg};"
                  title="${c.clip} (${c.start_mmss} - ${c.end_mmss})"
                  type="button"></button>`;
      })
      .join("");

    const mins = Math.ceil(cfg.totalSec / 60);
    const stepM = 10;
    const tickLabels = [];
    for (let m = 0; m <= mins; m += stepM) tickLabels.push(`<span>${m} 分</span>`);
    ticksEl.innerHTML = tickLabels.join("");

    matchImgEl.src = cfg.img;
    matchCapEl.textContent = cfg.cap;
    matchFigEl.dataset.img = cfg.img;
    matchFigEl.dataset.caption = cfg.cap;

    renderInspectorAndList();

    timelineEl.querySelectorAll(".tl-block").forEach((b) =>
      b.addEventListener("click", () => {
        selectedClipIdx = Number(b.dataset.idx);
        renderMatch(activeMatch);
      })
    );
  }

  function renderInspectorAndList() {
    const cfg = matchConfigs[activeMatch];
    const clips = cfg.clips;
    const c = clips[selectedClipIdx];

    if (c) {
      inspectorEl.innerHTML = `
        <h4>${c.clip}</h4>
        <div class="insp-meta">
          <div><span>起訖時間</span><br /><strong>${c.start_mmss} ~ ${c.end_mmss}</strong></div>
          <div><span>片段長度</span><br /><strong>${Number(c.duration).toFixed(2)} 秒</strong></div>
          <div><span>最高精華機率</span><br /><strong>${(Number(c.max_prob) * 100).toFixed(1)}%</strong></div>
          <div><span>區間平均機率</span><br /><strong>${(Number(c.mean_prob) * 100).toFixed(1)}%</strong></div>
        </div>
        <div class="speech-preview">
          <strong>Whisper 賽評逐字稿摘要：</strong><br />
          ${c.speech_preview || "（無逐字稿摘要）"}
        </div>
      `;
    }

    const q = (clipSearchEl.value || "").trim().toLowerCase();
    const filtered = clips
      .map((item, idx) => ({ item, idx }))
      .filter(({ item }) => !q || item.clip.toLowerCase().includes(q) || (item.speech_preview || "").toLowerCase().includes(q));

    clipListEl.innerHTML = filtered.length
      ? filtered
          .map(
            ({ item, idx }) => `
          <button class="clip-row-btn ${idx === selectedClipIdx ? "selected" : ""}" data-idx="${idx}" type="button">
            <span><strong>${item.clip}</strong> · ${item.start_mmss}–${item.end_mmss}</span>
            <span>${Number(item.duration).toFixed(1)}s · ${(Number(item.max_prob) * 100).toFixed(0)}%</span>
          </button>`
          )
          .join("")
      : `<div style="color:var(--muted);font-size:0.85rem;padding:8px;">沒有符合關鍵字的片段</div>`;

    clipListEl.querySelectorAll(".clip-row-btn").forEach((b) =>
      b.addEventListener("click", () => {
        selectedClipIdx = Number(b.dataset.idx);
        renderMatch(activeMatch);
      })
    );
  }

  document.querySelectorAll(".switch-btn").forEach((btn) =>
    btn.addEventListener("click", () => {
      document.querySelectorAll(".switch-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      selectedClipIdx = 0;
      clipSearchEl.value = "";
      renderMatch(btn.dataset.match);
    })
  );
  clipSearchEl?.addEventListener("input", renderInspectorAndList);
  renderMatch("g1");

  // 4. 21 Matches Alignment Table
  const alignData = DATA.alignment || [];
  const datasetTbody = document.querySelector("#datasetTable tbody");
  const datasetStat = document.getElementById("datasetStat");

  function renderDataset(splitFilter = "all") {
    const rows = alignData.filter((r) => splitFilter === "all" || r.split === splitFilter);
    const totalClips = rows.reduce((acc, r) => acc + Number(r.num_clips), 0);
    const posClips = rows.reduce((acc, r) => acc + Number(r.pos_clips), 0);
    const ratio = totalClips ? ((posClips / totalClips) * 100).toFixed(2) : "0.00";
    datasetStat.textContent = `顯示 ${rows.length} 場｜共 ${totalClips.toLocaleString()} 格｜精華 ${posClips.toLocaleString()} 格 (${ratio}%)`;

    datasetTbody.innerHTML = rows
      .map(
        (r) => `
      <tr>
        <td><span class="badge-split ${r.split === "val" ? "badge-val" : "badge-train"}">${r.split.toUpperCase()}</span></td>
        <td><code>${r.match_id}</code></td>
        <td>${r.series}</td>
        <td>${(Number(r.vod_dur_s) / 60).toFixed(1)} 分</td>
        <td>${Number(r.num_clips).toLocaleString()}</td>
        <td>${Number(r.pos_clips).toLocaleString()}</td>
        <td>${(Number(r.pos_ratio) * 100).toFixed(2)}%</td>
        <td>${r.num_windows}</td>
        <td>${(Number(r.hl_hit_ratio) * 100).toFixed(1)}%</td>
        <td><strong>${Number(r.p75_sim).toFixed(4)}</strong></td>
      </tr>`
      )
      .join("");
  }

  document.querySelectorAll("#splitFilters .pill-btn").forEach((btn) =>
    btn.addEventListener("click", () => {
      document.querySelectorAll("#splitFilters .pill-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      renderDataset(btn.dataset.split);
    })
  );
  renderDataset("all");

  // 5. Image Lightbox Modal
  const imgModal = document.getElementById("imgModal");
  const modalImg = document.getElementById("modalImg");
  const modalCaption = document.getElementById("modalCaption");

  document.querySelectorAll(".thumb-card").forEach((fig) =>
    fig.addEventListener("click", () => {
      modalImg.src = fig.dataset.img || fig.querySelector("img")?.src;
      modalCaption.textContent = fig.dataset.caption || "";
      imgModal.hidden = false;
    })
  );
  document.getElementById("closeImgModal")?.addEventListener("click", () => (imgModal.hidden = true));
  imgModal?.addEventListener("click", (e) => {
    if (e.target === imgModal) imgModal.hidden = true;
  });
})();
