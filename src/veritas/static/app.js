const THEME_PALETTES = {
  light: {
    tracks: {
      overall: "#201c30",
      micro_expression: "#e0483e",
      ocular_head: "#c97a00",
      rppg: "#138a5e",
      audio_prosody: "#1a73b8",
      linguistic: "#7c4dff",
    },
    risk: {
      low: "#1d7a4a",
      moderate: "#b4690e",
      elevated: "#d23a1c",
    },
    kind: {
      neutral: "#1d7a4a",
      critical: "#d23a1c",
      control: "#b4690e",
    },
    cue: {
      honesty_emphasis: "#d23a1c",
      negation: "#e67700",
      filler: "#eab308",
      hedging: "#1a73b8",
      first_person_singular: "#1d7a4a",
    },
    plotBg: "#fffcf7",
    gridLine: "rgba(32, 28, 48, 0.08)",
    gridLineH: "rgba(32, 28, 48, 0.07)",
    thresh40: "rgba(180, 105, 14, 0.42)",
    thresh65: "rgba(210, 58, 28, 0.45)",
    thresh65Subtle: "rgba(210, 58, 28, 0.25)",
    axisText: "#6c6579",
    baselineBg: "rgba(29, 122, 74, 0.11)",
    baselineText: "#1d7a4a",
    anomalyBg: "rgba(210, 58, 28, 0.1)",
    qaText: "#201c30",
    laneBg: "rgba(32, 28, 48, 0.025)",
    laneStroke: "rgba(32, 28, 48, 0.09)",
    laneLabel: "#3c364f",
    areaTop: "rgba(210, 58, 28, 0.16)",
    areaMid: "rgba(255, 201, 62, 0.05)",
    areaBottom: "rgba(255, 249, 241, 0)",
    hoverCross: "rgba(32, 28, 48, 0.35)",
    dotStroke: "#fffcf7",
    playhead: "#d23a1c",
    scopeCursor: "rgba(210, 58, 28, 0.65)",
    scopeDotStroke: "#fffcf7",
  },
  dark: {
    tracks: {
      overall: "#fff3e6",
      micro_expression: "#ff7a6b",
      ocular_head: "#ffc93e",
      rppg: "#38d9a9",
      audio_prosody: "#4dabf7",
      linguistic: "#b197fc",
    },
    risk: {
      low: "#6ee7a8",
      moderate: "#ffc93e",
      elevated: "#ff7a5f",
    },
    kind: {
      neutral: "#6ee7a8",
      critical: "#ff7a5f",
      control: "#ffc93e",
    },
    cue: {
      honesty_emphasis: "#ff7a5f",
      negation: "#ffa94d",
      filler: "#ffc93e",
      hedging: "#4dabf7",
      first_person_singular: "#6ee7a8",
    },
    plotBg: "#13101d",
    gridLine: "rgba(244, 239, 250, 0.065)",
    gridLineH: "rgba(244, 239, 250, 0.075)",
    thresh40: "rgba(255, 201, 62, 0.42)",
    thresh65: "rgba(255, 122, 95, 0.48)",
    thresh65Subtle: "rgba(255, 122, 95, 0.25)",
    axisText: "#aaa2b8",
    baselineBg: "rgba(110, 231, 168, 0.12)",
    baselineText: "#6ee7a8",
    anomalyBg: "rgba(255, 122, 95, 0.13)",
    qaText: "#f4effa",
    laneBg: "rgba(255, 255, 255, 0.025)",
    laneStroke: "rgba(255, 255, 255, 0.08)",
    laneLabel: "#d7d0e3",
    areaTop: "rgba(255, 106, 77, 0.22)",
    areaMid: "rgba(255, 201, 62, 0.05)",
    areaBottom: "rgba(19, 16, 29, 0)",
    hoverCross: "rgba(244, 239, 250, 0.38)",
    dotStroke: "#13101d",
    playhead: "#ff6a4d",
    scopeCursor: "rgba(255, 106, 77, 0.65)",
    scopeDotStroke: "#13101d",
  },
};

const TRACK_META = [
  { key: "overall", label: "综合偏离分", short: "综合偏离", width: 2.5, toneVar: "" },
  { key: "micro_expression", label: "面部微表情", short: "微表情", width: 1.7, toneVar: "var(--peach)" },
  { key: "ocular_head", label: "眼动与头部姿态", short: "眼动头姿", width: 1.7, toneVar: "var(--butter)" },
  { key: "rppg", label: "非接触脉搏 rPPG", short: "脉搏 rPPG", width: 1.7, toneVar: "var(--mint)" },
  { key: "audio_prosody", label: "语音副语言声学", short: "副语言声学", width: 1.7, toneVar: "var(--sky)" },
  { key: "linguistic", label: "语言学与应答模式", short: "语言线索", width: 1.7, toneVar: "var(--lilac)" },
];

const KIND_LABELS = {
  neutral: ["中性问题", "kind-neutral"],
  critical: ["关键问题", "kind-critical"],
  control: ["对照问题", "kind-control"],
};

function getThemePalette() {
  return document.documentElement.classList.contains("dark") ? THEME_PALETTES.dark : THEME_PALETTES.light;
}

const MODALITY_METRIC_PRIORITY = {
  micro_expression: ["brow_tension", "lip_compression", "smile_asymmetry"],
  ocular_head: ["blink_rate", "gaze_aversion", "head_angular_speed"],
  rppg: ["bpm", "hrv_rmssd"],
  audio_prosody: ["f0_mean", "jitter_pct", "pause_ratio"],
  linguistic: ["honesty_emphasis_rate", "hedging_rate", "response_latency"],
};

const state = {
  currentJobId: null,
  currentReport: null,
  pollTimer: null,
  visibleTracks: new Set(TRACK_META.map((t) => t.key)),
  timelineMode: "overlay", // "overlay" | "stacked"
  history: [],
  featureLabels: {},
  camStream: null,
  mediaRecorder: null,
  recordedChunks: [],
  recStartMs: 0,
  recTicker: null,
  recalSeq: 0,
  loadSeq: 0,
  hoverTime: null,
  isScrubbing: false,
  showFaceHud: true,
  theme: "light",
  rafId: null,
  offscreenCanvas: null,
  timelineLayout: null,
  confirmResolver: null,
};

const $ = (id) => document.getElementById(id);

function escapeHtml(str) {
  return String(str ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function fmtTime(sec) {
  const s = Math.max(0, Number(sec) || 0);
  const m = Math.floor(s / 60);
  const r = s - m * 60;
  return `${String(m).padStart(2, "0")}:${r.toFixed(1).padStart(4, "0")}`;
}

function showError(msg) {
  const box = $("globalError");
  if (!msg) {
    box.classList.add("hidden");
    box.textContent = "";
    return;
  }
  box.textContent = msg;
  box.classList.remove("hidden");
}

function setButtonLoading(btn, loading) {
  if (!btn) return;
  btn.disabled = loading;
  btn.classList.toggle("is-loading", loading);
}

function setProgress(visible, pct = 0, stage = "") {
  const banner = $("progressBanner");
  if (!visible) {
    banner.classList.add("hidden");
    return;
  }
  banner.classList.remove("hidden");
  $("progressStage").textContent = stage || "处理中…";
  $("progressPct").textContent = `${Math.round(pct)}%`;
  $("progressFill").style.width = `${Math.max(0, Math.min(100, pct))}%`;
}

async function fetchJson(url, opts = {}) {
  const res = await fetch(url, opts);
  const text = await res.text();
  let data = null;
  try {
    data = text ? JSON.parse(text) : null;
  } catch {
    data = { detail: text };
  }
  if (!res.ok) {
    const detail = data?.detail || `请求失败（HTTP ${res.status}）`;
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
  }
  return data;
}

function withViewTransition(fn) {
  const reduced =
    typeof window.matchMedia === "function" &&
    window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  if (typeof document.startViewTransition === "function" && !reduced) {
    return document.startViewTransition(fn);
  }
  fn();
  return null;
}

// View switching (Capture Studio <-> Forensic Workbench)
function showCaptureView() {
  const apply = () => {
    $("workbenchView").classList.add("hidden");
    $("captureView").classList.remove("hidden");
    $("btnTopExport").classList.add("hidden");
    $("sessionBreadcrumb").textContent = "新建采集与导入工作区";
    renderRailHistory();
  };
  const switching = $("captureView").classList.contains("hidden");
  if (switching) withViewTransition(apply);
  else apply();
}

function showWorkbenchView(report) {
  $("captureView").classList.add("hidden");
  $("workbenchView").classList.remove("hidden");
  $("btnTopExport").classList.remove("hidden");
  $("sessionBreadcrumb").textContent = `${report.title} · ${report.duration_sec.toFixed(1)}s`;
}

// Confirmation modal (native <dialog>)
function bindConfirmModal() {
  const modal = $("confirmModal");
  const finish = (accepted) => {
    if (modal.open) modal.close();
    if (state.confirmResolver) {
      const fn = state.confirmResolver;
      state.confirmResolver = null;
      fn(accepted);
    }
  };
  $("btnConfirmCancel").addEventListener("click", () => finish(false));
  $("btnConfirmOk").addEventListener("click", () => finish(true));
  modal.addEventListener("cancel", (e) => {
    e.preventDefault();
    finish(false);
  });
  modal.addEventListener("click", (e) => {
    if (e.target === modal) finish(false);
  });
}

function openConfirmModal({ title, desc }) {
  return new Promise((resolve) => {
    state.confirmResolver = resolve;
    $("confirmTitle").textContent = title || "确认操作";
    $("confirmDesc").textContent = desc || "";
    const modal = $("confirmModal");
    if (!modal.open) modal.showModal();
    $("btnConfirmCancel").focus();
  });
}

function applyTheme(mode, useTransition = false) {
  const apply = () => {
    const isDark = mode === "dark";
    state.theme = isDark ? "dark" : "light";
    document.documentElement.classList.toggle("dark", isDark);
    const btn = $("btnToggleTheme");
    if (btn) {
      btn.setAttribute("aria-pressed", String(isDark));
      btn.title = isDark ? "切换为浅色主题" : "切换为深色主题";
    }
    try {
      localStorage.setItem("veritas_theme", state.theme);
    } catch {
      // Ignore storage errors in restricted contexts
    }

    if (state.currentReport) {
      const pal = getThemePalette();
      const riskColor = pal.risk[state.currentReport.risk_level] || pal.risk.low;
      const arc = $("gaugeArc");
      if (arc) arc.style.stroke = riskColor;
      const scoreEl = $("overallScore");
      if (scoreEl) scoreEl.style.color = riskColor;
      renderModalityCards(state.currentReport);
      renderTrackToggles(state.currentReport);
      renderTranscript(state.currentReport);
      renderTimelineStaticLayer();
      syncPlayhead($("resultVideo")?.currentTime || 0);
    }
  };

  if (useTransition) withViewTransition(apply);
  else apply();
}

function initTheme() {
  let saved = "light";
  try {
    const stored = localStorage.getItem("veritas_theme");
    if (stored === "dark" || stored === "light") saved = stored;
  } catch {
    saved = "light";
  }
  applyTheme(saved, false);
  $("btnToggleTheme")?.addEventListener("click", () => {
    applyTheme(state.theme === "dark" ? "light" : "dark", true);
  });
}

// App initialization
async function initApp() {
  initTheme();
  bindRailAndNavigation();
  bindTabs();
  bindPresetAndPolicyCards();
  bindUploadForm();
  bindCameraCapture();
  bindInspectorTabs();
  bindTransportControls();
  bindRecalibration();
  bindQaForm();
  bindDrawers();
  bindConfirmModal();
  bindVideoAndCanvas();

  try {
    const h = await fetchJson("/api/health");
    state.featureLabels = h.feature_labels || {};
    const badge = $("healthBadge");
    badge.className = "status-pill status-ok";
    badge.innerHTML = `<i class="status-dot"></i><span>服务就绪 · v${escapeHtml(h.version)}</span>`;
  } catch {
    const badge = $("healthBadge");
    badge.className = "status-pill status-err";
    badge.innerHTML = `<i class="status-dot"></i><span>连接异常</span>`;
  }

  await refreshHistory();
}

function bindRailAndNavigation() {
  $("btnToggleRail").addEventListener("click", () => {
    if (window.innerWidth <= 1020) {
      const open = $("sessionRail").classList.toggle("mobile-open");
      $("drawerBackdrop").classList.toggle("is-open", open);
      $("drawerBackdrop").setAttribute("aria-hidden", String(!open));
    } else {
      $("appShell").classList.toggle("rail-collapsed");
    }
  });

  $("btnNewSession").addEventListener("click", () => {
    stopPolling();
    showError("");
    setProgress(false);
    state.currentJobId = null;
    state.currentReport = null;
    const vid = $("resultVideo");
    if (vid) vid.pause();
    showCaptureView();
    if (window.innerWidth <= 1020) {
      $("sessionRail").classList.remove("mobile-open");
      $("drawerBackdrop").classList.remove("is-open");
    }
  });

  $("btnTopExport").addEventListener("click", () => {
    if (!state.currentJobId) return;
    window.open(`/api/jobs/${encodeURIComponent(state.currentJobId)}/report.html?download=1`, "_blank");
  });
}

function stopCameraTracks() {
  if (state.recTicker) {
    clearInterval(state.recTicker);
    state.recTicker = null;
  }
  if (state.camStream) {
    state.camStream.getTracks().forEach((t) => t.stop());
    state.camStream = null;
  }
  const preview = $("livePreview");
  if (preview) preview.srcObject = null;
  $("recCountdown").classList.add("hidden");
  $("btnRecStart").disabled = true;
  $("btnRecStop").disabled = true;
  $("btnCamClose").disabled = true;
}

function bindTabs() {
  document.querySelectorAll("#captureView .tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      if (target !== "camera" && state.camStream && (!state.mediaRecorder || state.mediaRecorder.state === "inactive")) {
        stopCameraTracks();
      }
      document.querySelectorAll("#captureView .tab-btn").forEach((b) => {
        const active = b.dataset.tab === target;
        b.classList.toggle("active", active);
        b.setAttribute("aria-selected", String(active));
      });
      $("tabUpload").classList.toggle("active", target === "upload");
      $("tabCamera").classList.toggle("active", target === "camera");
    });
  });
}

function bindPresetAndPolicyCards() {
  const presetSelect = $("selectPreset");
  document.querySelectorAll("#presetCards .preset-card").forEach((card) => {
    card.addEventListener("click", () => {
      const val = card.dataset.preset;
      presetSelect.value = val;
      document.querySelectorAll("#presetCards .preset-card").forEach((c) => {
        c.classList.toggle("active", c.dataset.preset === val);
      });
    });
  });

  const policySelect = $("selectFacePolicy");
  document.querySelectorAll("#facePolicyGroup .seg-pill").forEach((pill) => {
    pill.addEventListener("click", () => {
      const val = pill.dataset.policy;
      policySelect.value = val;
      document.querySelectorAll("#facePolicyGroup .seg-pill").forEach((p) => {
        p.classList.toggle("active", p.dataset.policy === val);
      });
    });
  });
}

function bindDropZone(zoneEl, inputEl, onUpdated) {
  if (!zoneEl || !inputEl) return;
  ["dragenter", "dragover"].forEach((ev) => {
    zoneEl.addEventListener(ev, (e) => {
      e.preventDefault();
      zoneEl.classList.add("dragover");
    });
  });
  ["dragleave", "drop"].forEach((ev) => {
    zoneEl.addEventListener(ev, (e) => {
      e.preventDefault();
      zoneEl.classList.remove("dragover");
    });
  });
  zoneEl.addEventListener("drop", (e) => {
    if (e.dataTransfer?.files?.length) {
      inputEl.files = e.dataTransfer.files;
      onUpdated();
    }
  });
}

function bindUploadForm() {
  const inputVideo = $("inputVideo");
  const inputBase = $("inputBaselineVideo");

  const updateFileText = () => {
    const f = inputVideo.files?.[0];
    $("videoFileInfo").textContent = f
      ? `已选待测视频：${f.name} (${(f.size / (1024 * 1024)).toFixed(2)} MB)`
      : "支持 MP4 / MOV / MKV / WebM，竖屏手机录像自动摆正，上限 300 MB";
    const bf = inputBase.files?.[0];
    $("baselineFileInfo").textContent = bf
      ? `已选独立基线：${bf.name} (${(bf.size / (1024 * 1024)).toFixed(2)} MB)`
      : "若提供同一受试者平静状态录像，将优先以此建立个体基线";
  };

  inputVideo.addEventListener("change", updateFileText);
  inputBase.addEventListener("change", updateFileText);

  bindDropZone($("dropTarget"), inputVideo, updateFileText);
  bindDropZone($("dropBaselineTarget"), inputBase, updateFileText);

  $("btnClearFiles").addEventListener("click", () => {
    $("uploadForm").reset();
    $("chkEnableAsr").checked = true;
    $("selectPreset").value = "standard_interview";
    $("selectFacePolicy").value = "largest";
    document.querySelectorAll("#presetCards .preset-card").forEach((c) => {
      c.classList.toggle("active", c.dataset.preset === "standard_interview");
    });
    document.querySelectorAll("#facePolicyGroup .seg-pill").forEach((p) => {
      p.classList.toggle("active", p.dataset.policy === "largest");
    });
    updateFileText();
    showError("");
  });

  $("uploadForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    showError("");
    const file = inputVideo.files?.[0];
    if (!file) {
      showError("请先选择或拖入一段待测视频文件。");
      return;
    }

    const baseStart = $("inputBaseStart").value;
    const baseEnd = $("inputBaseEnd").value;
    if (baseStart !== "" && baseEnd !== "" && Number(baseEnd) <= Number(baseStart)) {
      showError("基线终点秒数必须大于起点秒数。");
      return;
    }

    const fd = new FormData();
    fd.append("video", file);
    if (inputBase.files?.[0]) {
      fd.append("baseline_video", inputBase.files[0]);
    }
    fd.append("scene_preset", $("selectPreset").value);
    fd.append("face_policy", $("selectFacePolicy").value);
    fd.append("enable_asr", String($("chkEnableAsr").checked));
    fd.append("whisper_model", $("selectWhisperModel").value);
    if ($("selectLanguage").value) fd.append("language", $("selectLanguage").value);
    if ($("inputTitle").value.trim()) fd.append("title", $("inputTitle").value.trim());
    if (baseStart !== "") fd.append("baseline_start", baseStart);
    if (baseEnd !== "") fd.append("baseline_end", baseEnd);

    const btn = $("btnStartAnalyze");
    try {
      setButtonLoading(btn, true);
      setProgress(true, 4, "正在上传视频至本地分析服务…");
      const job = await fetchJson("/api/analyze", { method: "POST", body: fd });
      startPollingJob(job.job_id);
    } catch (err) {
      setProgress(false);
      showError(err.message || "提交分析任务失败。");
    } finally {
      setButtonLoading(btn, false);
    }
  });

  $("btnDemo").addEventListener("click", async () => {
    showError("");
    const btn = $("btnDemo");
    try {
      setButtonLoading(btn, true);
      setProgress(true, 5, "正在创建本地多模态演示样本任务…");
      const job = await fetchJson("/api/demo", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          enable_asr: $("demoEnableAsr").checked,
          scene_preset: $("selectPreset").value || "standard_interview",
        }),
      });
      startPollingJob(job.job_id);
    } catch (err) {
      setProgress(false);
      showError(err.message || "启动演示样本失败。");
    } finally {
      setButtonLoading(btn, false);
    }
  });
}

// Camera recording
function bindCameraCapture() {
  const showCamErr = (msg) => {
    const el = $("camError");
    if (!msg) {
      el.classList.add("hidden");
      el.textContent = "";
    } else {
      el.textContent = msg;
      el.classList.remove("hidden");
    }
  };

  window.addEventListener("beforeunload", stopCameraTracks);

  $("btnCamOpen").addEventListener("click", async () => {
    showCamErr("");
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      showCamErr("当前浏览器环境不支持摄像头调用，或页面未处于 localhost 安全上下文，请改用录像文件上传。");
      return;
    }
    try {
      stopCameraTracks();
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 20 } },
        audio: true,
      });
      state.camStream = stream;
      $("livePreview").srcObject = stream;
      $("btnRecStart").disabled = false;
      $("btnCamClose").disabled = false;
    } catch (err) {
      showCamErr(`未能获取摄像头或麦克风权限（${err.name || "访问被拒绝"}），请检查设备连接或浏览器权限设置。`);
    }
  });

  $("btnCamClose").addEventListener("click", () => {
    stopCameraTracks();
    showCamErr("");
  });

  $("btnRecStart").addEventListener("click", () => {
    if (!state.camStream) return;
    showCamErr("");
    if (typeof MediaRecorder === "undefined") {
      showCamErr("当前浏览器不支持 MediaRecorder 录制接口，请使用新版 Chrome 或 Edge。");
      return;
    }
    const mimeCandidates = [
      "video/webm;codecs=vp9,opus",
      "video/webm;codecs=vp8,opus",
      "video/webm",
    ];
    const chosenMime = mimeCandidates.find((m) => MediaRecorder.isTypeSupported(m)) || "";
    try {
      state.recordedChunks = [];
      const recorder = chosenMime
        ? new MediaRecorder(state.camStream, { mimeType: chosenMime })
        : new MediaRecorder(state.camStream);
      state.mediaRecorder = recorder;

      recorder.ondataavailable = (ev) => {
        if (ev.data && ev.data.size > 0) state.recordedChunks.push(ev.data);
      };
      recorder.onstop = async () => {
        if (state.recTicker) {
          clearInterval(state.recTicker);
          state.recTicker = null;
        }
        $("recCountdown").classList.add("hidden");
        const elapsedSec = (Date.now() - state.recStartMs) / 1000;
        const blob = new Blob(state.recordedChunks, { type: chosenMime || "video/webm" });
        if (blob.size < 1024) {
          showCamErr("录制时间过短，未产生有效视频数据，请至少录制数秒后重试。");
          return;
        }
        const fd = new FormData();
        const stamp = new Date().toISOString().slice(11, 19).replaceAll(":", "");
        fd.append("video", blob, `camera_${stamp}.webm`);
        fd.append("title", `摄像头现场录制 ${stamp}`);
        fd.append("scene_preset", $("selectPreset").value);
        fd.append("face_policy", $("selectFacePolicy").value);
        fd.append("enable_asr", String($("chkEnableAsr").checked));
        fd.append("whisper_model", $("selectWhisperModel").value);
        if ($("selectLanguage").value) fd.append("language", $("selectLanguage").value);
        if (elapsedSec >= 10.0) {
          fd.append("baseline_start", "0");
          fd.append("baseline_end", "8");
        }
        try {
          setProgress(true, 6, "正在提交现场录制 WebM 视频至本地分析引擎…");
          const job = await fetchJson("/api/analyze", { method: "POST", body: fd });
          startPollingJob(job.job_id);
        } catch (err) {
          setProgress(false);
          showError(err.message || "提交录制视频失败。");
        }
      };

      recorder.start(250);
      state.recStartMs = Date.now();
      $("btnRecStart").disabled = true;
      $("btnRecStop").disabled = false;

      const banner = $("recCountdown");
      banner.classList.remove("hidden", "phase-critical");
      const updateBanner = () => {
        const sec = (Date.now() - state.recStartMs) / 1000;
        if (sec < 8.0) {
          banner.classList.remove("phase-critical");
          banner.textContent = `平静基线采集倒计时 ${(8.0 - sec).toFixed(1)}s · 请保持自然陈述中性话题`;
        } else {
          banner.classList.add("phase-critical");
          banner.textContent = `基线采集已完成 · 请提出关键问题（已录制 ${sec.toFixed(1)}s）`;
        }
      };
      updateBanner();
      state.recTicker = setInterval(updateBanner, 150);
    } catch (err) {
      showCamErr(`启动录像失败：${err.message || err}`);
    }
  });

  $("btnRecStop").addEventListener("click", () => {
    if (state.mediaRecorder && state.mediaRecorder.state !== "inactive") {
      state.mediaRecorder.stop();
      $("btnRecStop").disabled = true;
      $("btnRecStart").disabled = false;
    }
  });
}

// Job polling
function stopPolling() {
  if (state.pollTimer) {
    clearTimeout(state.pollTimer);
    state.pollTimer = null;
  }
}

function startPollingJob(jobId) {
  stopPolling();
  state.currentJobId = jobId;
  const seq = ++state.loadSeq;

  const poll = async () => {
    if (seq !== state.loadSeq) return;
    try {
      const status = await fetchJson(`/api/jobs/${encodeURIComponent(jobId)}`);
      if (seq !== state.loadSeq) return;
      if (status.status === "completed" && status.report) {
        setProgress(false);
        renderReport(status.report);
        await refreshHistory();
        return;
      }
      if (status.status === "failed") {
        setProgress(false);
        showError(`分析失败：${status.error || "未知错误"}`);
        await refreshHistory();
        return;
      }
      setProgress(true, status.progress || 10, status.stage || "分析进行中…");
      state.pollTimer = setTimeout(poll, 450);
    } catch (err) {
      setProgress(false);
      showError(err.message || "轮询任务状态失败。");
    }
  };
  poll();
}

async function loadExistingJob(jobId) {
  stopPolling();
  showError("");
  const seq = ++state.loadSeq;
  try {
    const status = await fetchJson(`/api/jobs/${encodeURIComponent(jobId)}`);
    if (seq !== state.loadSeq) return;
    state.currentJobId = jobId;
    if (status.status === "completed" && status.report) {
      setProgress(false);
      renderReport(status.report);
      renderRailHistory();
    } else if (status.status === "failed") {
      setProgress(false);
      showError(`历史任务失败：${status.error || "未知错误"}`);
    } else {
      startPollingJob(jobId);
    }
    if (window.innerWidth <= 1020) {
      $("sessionRail").classList.remove("mobile-open");
      $("drawerBackdrop").classList.remove("is-open");
    }
  } catch (err) {
    showError(err.message || "加载历史任务失败。");
  }
}

// Inspector Tabs
function bindInspectorTabs() {
  const paneMap = {
    live: "paneLive",
    transcript: "paneTranscript",
    anomalies: "paneAnomalies",
    calibration: "paneCalibration",
  };
  document.querySelectorAll(".inspector-tabs .insp-tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      const key = btn.dataset.insp;
      document.querySelectorAll(".inspector-tabs .insp-tab").forEach((b) => {
        const active = b.dataset.insp === key;
        b.classList.toggle("active", active);
        b.setAttribute("aria-selected", String(active));
      });
      Object.entries(paneMap).forEach(([k, id]) => {
        $(id).classList.toggle("active", k === key);
      });
      if (key === "live" && state.currentReport) {
        drawLiveScopes($("resultVideo")?.currentTime || 0);
      }
    });
  });
}

// NLE Transport Controls
function bindTransportControls() {
  const vid = $("resultVideo");

  $("btnPlayPause").addEventListener("click", () => {
    if (!vid.src) return;
    if (vid.paused) vid.play();
    else vid.pause();
  });

  vid.addEventListener("play", () => {
    $("btnPlayPause").textContent = "暂停";
  });
  vid.addEventListener("pause", () => {
    $("btnPlayPause").textContent = "播放";
  });

  $("btnStepBack").addEventListener("click", () => seekVideoTo((vid.currentTime || 0) - 1.0));
  $("btnStepFwd").addEventListener("click", () => seekVideoTo((vid.currentTime || 0) + 1.0));

  document.querySelectorAll(".speed-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const spd = Number(btn.dataset.speed) || 1;
      vid.playbackRate = spd;
      document.querySelectorAll(".speed-btn").forEach((b) => b.classList.toggle("active", b === btn));
    });
  });

  $("btnJumpBaseline").addEventListener("click", () => {
    const startSec = state.currentReport?.baseline?.start_sec ?? 0;
    seekVideoTo(startSec);
  });

  $("btnToggleFaceHud").addEventListener("click", () => {
    state.showFaceHud = !state.showFaceHud;
    const btn = $("btnToggleFaceHud");
    btn.classList.toggle("active-toggle", state.showFaceHud);
    btn.textContent = state.showFaceHud ? "追踪框: 开" : "追踪框: 关";
    drawFaceOverlay(vid.currentTime || 0);
  });

  const startLoop = () => {
    if (state.rafId != null) return;
    const tick = () => {
      if (vid.paused || vid.ended) {
        state.rafId = null;
        return;
      }
      syncPlayhead(vid.currentTime || 0);
      state.rafId = requestAnimationFrame(tick);
    };
    state.rafId = requestAnimationFrame(tick);
  };

  const stopLoop = () => {
    if (state.rafId != null) {
      cancelAnimationFrame(state.rafId);
      state.rafId = null;
    }
  };

  vid.addEventListener("play", startLoop);
  vid.addEventListener("pause", () => {
    stopLoop();
    syncPlayhead(vid.currentTime || 0);
  });
  vid.addEventListener("ended", () => {
    stopLoop();
    syncPlayhead(vid.currentTime || 0);
  });
  vid.addEventListener("loadedmetadata", () => {
    drawFaceOverlay(vid.currentTime || 0);
  });

  document.addEventListener("keydown", (e) => {
    if ($("workbenchView").classList.contains("hidden")) return;
    if ($("guideDrawer")?.open || $("confirmModal")?.open) return;
    const tag = document.activeElement?.tagName;
    if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA" || tag === "BUTTON") return;
    if (e.code === "Space") {
      e.preventDefault();
      if (vid.paused) vid.play();
      else vid.pause();
    } else if (e.code === "ArrowLeft") {
      e.preventDefault();
      seekVideoTo((vid.currentTime || 0) - 1.0);
    } else if (e.code === "ArrowRight") {
      e.preventDefault();
      seekVideoTo((vid.currentTime || 0) + 1.0);
    }
  });
}

// Render complete report in Forensic Workbench
function renderReport(report) {
  const switchingView = $("workbenchView").classList.contains("hidden");
  if (switchingView) {
    withViewTransition(() => renderReportContent(report));
  } else {
    renderReportContent(report);
  }
}

function renderReportContent(report) {
  const prevJobId = state.currentReport?.job_id;
  const isNewJob = prevJobId !== report.job_id;
  state.currentReport = report;
  state.currentJobId = report.job_id;
  showWorkbenchView(report);

  $("disclaimerBox").textContent = report.disclaimer;
  const warnBox = $("warningsBox");
  if (report.warnings && report.warnings.length > 0) {
    warnBox.innerHTML = `<strong>质量与场景提醒：</strong>${report.warnings.map(escapeHtml).join("；")}`;
    warnBox.classList.remove("hidden");
  } else {
    warnBox.classList.add("hidden");
  }

  $("reportTitle").textContent = report.title;
  $("reportMeta").textContent = `时长 ${report.duration_sec.toFixed(1)}s · ${report.fps.toFixed(1)} fps · 预设：${report.scene_preset_label}`;

  // Reload video source only when switching job
  const vid = $("resultVideo");
  const expectedSrc = `/api/jobs/${encodeURIComponent(report.job_id)}/video`;
  if (!vid.dataset.jobId || vid.dataset.jobId !== report.job_id || isNewJob) {
    vid.dataset.jobId = report.job_id;
    vid.src = expectedSrc;
    vid.load();
    $("btnPlayPause").textContent = "播放";
  }

  // Sync calibration controls
  const dur = Math.max(1, report.duration_sec);
  $("calMode").value = report.baseline.mode;
  const extOpt = $("calMode").querySelector('option[value="external_video"]');
  if (extOpt) extOpt.disabled = !report.has_external_baseline;
  $("btnRestoreExternalBaseline").classList.toggle(
    "hidden",
    !(report.has_external_baseline && report.baseline.mode !== "external_video")
  );
  $("calPreset").value = report.scene_preset;

  const startVal = report.baseline.start_sec ?? 0;
  const endVal = report.baseline.end_sec ?? Math.min(dur, 8);
  ["calStartRange", "calStartNum", "calEndRange", "calEndNum"].forEach((id) => {
    $(id).max = String(dur.toFixed(1));
  });
  $("calStartRange").value = String(startVal);
  $("calStartNum").value = String(startVal);
  $("calEndRange").value = String(endVal);
  $("calEndNum").value = String(endVal);
  $("manualRangeControls").classList.toggle("hidden", report.baseline.mode !== "manual_segment");

  // Gauge & KPI summary
  const score = Number(report.overall_score) || 0;
  $("overallScore").textContent = score.toFixed(1);
  $("peakScore").textContent = Number(report.peak_score || 0).toFixed(1);
  $("overallConfidence").textContent = `${Math.round((report.overall_confidence || 0) * 100)}%`;
  $("baselineAvgScore").textContent = Number(report.baseline.baseline_avg_score || 0).toFixed(1);
  $("baselineDesc").textContent = report.baseline.description;

  const riskBadge = $("riskBadge");
  riskBadge.textContent = report.risk_label;
  riskBadge.className = `risk-pill risk-${report.risk_level}`;

  const pal = getThemePalette();
  const arcLen = 213.63;
  const arc = $("gaugeArc");
  const riskColor = pal.risk[report.risk_level] || pal.risk.low;
  arc.style.strokeDashoffset = String(arcLen * (1 - Math.max(0, Math.min(100, score)) / 100));
  arc.style.stroke = riskColor;
  $("overallScore").style.color = riskColor;

  renderModalityCards(report);
  renderTrackToggles(report);
  renderTimelineStaticLayer();
  renderQaTable(report);
  renderAnomalies(report);
  renderTranscript(report);
  syncPlayhead(vid.currentTime || 0);
}

function formatMetricValue(key, val) {
  const meta = state.featureLabels[key];
  const label = meta ? meta.label : key;
  const unit = meta?.unit || "";
  const formatted = Math.abs(val) >= 10 ? val.toFixed(1) : val.toFixed(2);
  return {
    label,
    value: unit ? `${formatted} ${unit}` : formatted,
  };
}

function renderModalityCards(report) {
  const container = $("modalityCards");
  const pal = getThemePalette();
  const modTracks = TRACK_META.filter((t) => t.key !== "overall");
  container.innerHTML = modTracks
    .map((meta) => {
      const m = report.modalities?.[meta.key];
      if (!m) return "";
      const modColor = pal.tracks[meta.key];
      const toneStyle = meta.toneVar ? `;--scope-tone:${meta.toneVar}` : "";

      const keys = MODALITY_METRIC_PRIORITY[meta.key] || Object.keys(m.key_metrics || {});
      let metricSummary = m.available ? `权重 ${Math.round(m.weight * 100)}%` : "已降级";
      if (m.available && m.key_metrics) {
        const parts = [];
        for (const fk of keys) {
          const v = m.key_metrics[fk];
          if (v == null) continue;
          if ((fk === "hrv_rmssd" || fk === "f0_mean" || fk === "jitter_pct") && v <= 0) continue;
          const item = formatMetricValue(fk, Number(v));
          parts.push(`${item.label} ${item.value}`);
          if (parts.length >= 2) break;
        }
        if (parts.length) metricSummary = parts.join(" · ");
      }

      return `
        <div class="scope-row ${m.available ? "" : "degraded"}" data-mod-row="${meta.key}" style="--mod-color:${modColor}${toneStyle}">
          <div class="scope-head">
            <div class="scope-head-left">
              <i class="scope-dot" style="background:${modColor}"></i>
              <span class="scope-name">${escapeHtml(meta.short)}</span>
              <span class="scope-metric num">${escapeHtml(metricSummary)}</span>
            </div>
            <div class="scope-head-right num">
              <span class="muted xs">均 ${m.available ? m.score.toFixed(1) : "—"}</span>
              <strong class="scope-now" data-live-score="${meta.key}" style="color:${modColor}">${m.available ? m.score.toFixed(1) : "—"}</strong>
            </div>
          </div>
          <div class="scope-canvas-wrap">
            <canvas class="scope-canvas" data-scope-canvas="${meta.key}"></canvas>
          </div>
        </div>
      `;
    })
    .join("");
}

function sampleSeriesAt(pts, key, tSec) {
  if (!pts || pts.length === 0) return 0;
  if (tSec <= pts[0].t) return Number(pts[0][key] ?? 0);
  const last = pts[pts.length - 1];
  if (tSec >= last.t) return Number(last[key] ?? 0);
  const i0 = Math.max(0, Math.min(pts.length - 2, Math.floor(tSec)));
  const a = pts[i0];
  const b = pts[i0 + 1];
  const span = Math.max(1e-6, b.t - a.t);
  const alpha = Math.max(0, Math.min(1, (tSec - a.t) / span));
  return Number(a[key] ?? 0) * (1 - alpha) + Number(b[key] ?? 0) * alpha;
}

function drawLiveScopes(curSec) {
  const report = state.currentReport;
  if (!report) return;
  const pal = getThemePalette();
  const pts = report.timeline || [];
  const pastSpan = 6.0;
  const futureSpan = 1.5;
  const totalSpan = pastSpan + futureSpan;
  const tStart = curSec - pastSpan;
  const dpr = window.devicePixelRatio || 1;

  TRACK_META.slice(1).forEach((meta) => {
    const canvas = document.querySelector(`[data-scope-canvas="${meta.key}"]`);
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    if (rect.width < 20 || rect.height < 10) return;

    const tw = Math.round(rect.width * dpr);
    const th = Math.round(rect.height * dpr);
    if (canvas.width !== tw || canvas.height !== th) {
      canvas.width = tw;
      canvas.height = th;
    }

    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, rect.width, rect.height);

    const w = rect.width;
    const h = rect.height;
    const padY = 3;
    const yOf = (v) => h - padY - (Math.max(0, Math.min(100, v)) / 100) * (h - padY * 2);
    const playX = (pastSpan / totalSpan) * w;
    const modColor = pal.tracks[meta.key];

    // 65-score threshold guide
    const y65 = yOf(65);
    ctx.strokeStyle = pal.thresh65Subtle;
    ctx.lineWidth = 1;
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(0, y65);
    ctx.lineTo(w, y65);
    ctx.stroke();
    ctx.setLineDash([]);

    const avail = Boolean(report.modalities?.[meta.key]?.available);
    if (!avail || pts.length === 0) return;

    // Past waveform [curSec - 6s, curSec]
    const stepPx = 2;
    ctx.beginPath();
    let started = false;
    let firstX = 0;
    for (let px = 0; px <= playX; px += stepPx) {
      const t = tStart + (px / w) * totalSpan;
      if (t < 0) continue;
      const py = yOf(sampleSeriesAt(pts, meta.key, t));
      if (!started) {
        ctx.moveTo(px, py);
        firstX = px;
        started = true;
      } else {
        ctx.lineTo(px, py);
      }
    }
    const nowY = yOf(sampleSeriesAt(pts, meta.key, curSec));
    if (started) {
      ctx.lineTo(playX, nowY);
      ctx.strokeStyle = modColor;
      ctx.lineWidth = 1.7;
      ctx.stroke();

      // Area fill under past waveform
      ctx.lineTo(playX, h);
      ctx.lineTo(firstX, h);
      ctx.closePath();
      ctx.fillStyle = `${modColor}26`;
      ctx.fill();
    }

    // Future preview waveform (curSec, curSec + 1.5s]
    const dur = Math.max(1, report.duration_sec);
    if (curSec < dur) {
      ctx.save();
      ctx.beginPath();
      ctx.moveTo(playX, nowY);
      for (let px = playX + stepPx; px <= w; px += stepPx) {
        const t = tStart + (px / w) * totalSpan;
        if (t > dur) break;
        ctx.lineTo(px, yOf(sampleSeriesAt(pts, meta.key, t)));
      }
      ctx.strokeStyle = modColor;
      ctx.globalAlpha = 0.36;
      ctx.setLineDash([3, 3]);
      ctx.lineWidth = 1.2;
      ctx.stroke();
      ctx.restore();
    }

    // Playhead cursor line & live dot
    ctx.strokeStyle = pal.scopeCursor;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(playX, 0);
    ctx.lineTo(playX, h);
    ctx.stroke();

    ctx.beginPath();
    ctx.arc(playX, nowY, 2.8, 0, Math.PI * 2);
    ctx.fillStyle = modColor;
    ctx.fill();
    ctx.strokeStyle = pal.scopeDotStroke;
    ctx.lineWidth = 1;
    ctx.stroke();
  });
}

function getVideoContentRect(video, containerRect) {
  const vw = video?.videoWidth || 0;
  const vh = video?.videoHeight || 0;
  if (!vw || !vh) {
    // Fallback 4:3 centered rect before video metadata finishes loading
    const fallbackAspect = 4 / 3;
    const boxAspect = containerRect.width / Math.max(1, containerRect.height);
    if (boxAspect > fallbackAspect) {
      const h = containerRect.height;
      const w = h * fallbackAspect;
      return { x: (containerRect.width - w) * 0.5, y: 0, w, h };
    }
    const w = containerRect.width;
    const h = w / fallbackAspect;
    return { x: 0, y: (containerRect.height - h) * 0.5, w, h };
  }
  const vidAspect = vw / vh;
  const boxAspect = containerRect.width / Math.max(1, containerRect.height);
  if (boxAspect > vidAspect) {
    const h = containerRect.height;
    const w = h * vidAspect;
    return { x: (containerRect.width - w) * 0.5, y: 0, w, h };
  }
  const w = containerRect.width;
  const h = w / vidAspect;
  return { x: 0, y: (containerRect.height - h) * 0.5, w, h };
}

function interpolateFaceTrack(tracks, tSec) {
  if (!tracks || tracks.length === 0) return null;
  if (tSec <= tracks[0].t) return tracks[0];
  const last = tracks[tracks.length - 1];
  if (tSec >= last.t) return last;

  let lo = 0;
  let hi = tracks.length - 1;
  while (lo + 1 < hi) {
    const mid = (lo + hi) >> 1;
    if (tracks[mid].t <= tSec) lo = mid;
    else hi = mid;
  }
  const a = tracks[lo];
  const b = tracks[hi];
  if (!a.detected && !b.detected) return null;
  if (!a.detected) return b;
  if (!b.detected) return a;

  const span = b.t - a.t;
  const alpha = span > 1e-4 ? Math.max(0, Math.min(1, (tSec - a.t) / span)) : 0;
  const lerpBox = (ba, bb) => {
    if (!ba || ba.length !== 4) return bb && bb.length === 4 ? bb : [];
    if (!bb || bb.length !== 4) return ba;
    return [
      ba[0] + (bb[0] - ba[0]) * alpha,
      ba[1] + (bb[1] - ba[1]) * alpha,
      ba[2] + (bb[2] - ba[2]) * alpha,
      ba[3] + (bb[3] - ba[3]) * alpha,
    ];
  };

  return {
    detected: true,
    bbox: lerpBox(a.bbox, b.bbox),
    forehead: lerpBox(a.forehead, b.forehead),
    left_cheek: lerpBox(a.left_cheek, b.left_cheek),
    right_cheek: lerpBox(a.right_cheek, b.right_cheek),
  };
}

function drawFaceOverlay(curSec) {
  const canvas = $("faceOverlayCanvas");
  const vid = $("resultVideo");
  const report = state.currentReport;
  if (!canvas || !vid) return;

  const rect = canvas.getBoundingClientRect();
  if (rect.width < 20 || rect.height < 20) return;
  const dpr = window.devicePixelRatio || 1;
  const tw = Math.round(rect.width * dpr);
  const th = Math.round(rect.height * dpr);
  if (canvas.width !== tw || canvas.height !== th) {
    canvas.width = tw;
    canvas.height = th;
  }

  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, rect.width, rect.height);

  if (!state.showFaceHud || !report) return;
  const track = interpolateFaceTrack(report.face_tracks, curSec);
  if (!track || !track.detected || !track.bbox || track.bbox.length !== 4) return;

  const box = getVideoContentRect(vid, rect);
  const toPx = (b) => ({
    x: box.x + b[0] * box.w,
    y: box.y + b[1] * box.h,
    w: (b[2] - b[0]) * box.w,
    h: (b[3] - b[1]) * box.h,
  });

  const pts = report.timeline || [];
  const idx = pts.length ? Math.max(0, Math.min(pts.length - 1, Math.floor(curSec))) : 0;
  const pt = pts[idx];
  const scoreNow = pt ? Number(pt.overall || 0) : 0;
  const bpmNow = pt?.bpm ?? null;
  const frameColor = scoreNow >= 65 ? "#ff6a4d" : scoreNow >= 40 ? "#ffc93e" : "#38d9a9";

  // 1. Forehead & Cheek rPPG ROI sampling outlines with subtle pulse
  const pulseOsc = bpmNow ? 0.5 + 0.5 * Math.sin(2 * Math.PI * (bpmNow / 60) * curSec) : 0.4;
  const roiStrokeAlpha = 0.48 + 0.35 * pulseOsc;
  const roiFillAlpha = 0.06 + 0.08 * pulseOsc;
  [
    { coords: track.forehead, tag: "rPPG 额头区" },
    { coords: track.left_cheek, tag: "" },
    { coords: track.right_cheek, tag: "" },
  ].forEach((roi) => {
    if (!roi.coords || roi.coords.length !== 4) return;
    const r = toPx(roi.coords);
    ctx.save();
    ctx.strokeStyle = `rgba(56, 217, 169, ${roiStrokeAlpha.toFixed(2)})`;
    ctx.fillStyle = `rgba(56, 217, 169, ${roiFillAlpha.toFixed(2)})`;
    ctx.lineWidth = 1;
    ctx.setLineDash([3, 3]);
    ctx.fillRect(r.x, r.y, r.w, r.h);
    ctx.strokeRect(r.x, r.y, r.w, r.h);
    ctx.restore();
  });

  // 2. Main Face Target Lock Box (1px subtle frame + sharp 14px corner brackets)
  const fb = toPx(track.bbox);
  ctx.save();
  ctx.strokeStyle = `${frameColor}38`;
  ctx.lineWidth = 1;
  ctx.strokeRect(fb.x, fb.y, fb.w, fb.h);

  const arm = Math.max(10, Math.min(18, Math.min(fb.w, fb.h) * 0.16));
  ctx.strokeStyle = frameColor;
  ctx.lineWidth = 2;
  ctx.beginPath();
  // Top-left
  ctx.moveTo(fb.x, fb.y + arm);
  ctx.lineTo(fb.x, fb.y);
  ctx.lineTo(fb.x + arm, fb.y);
  // Top-right
  ctx.moveTo(fb.x + fb.w - arm, fb.y);
  ctx.lineTo(fb.x + fb.w, fb.y);
  ctx.lineTo(fb.x + fb.w, fb.y + arm);
  // Bottom-left
  ctx.moveTo(fb.x, fb.y + fb.h - arm);
  ctx.lineTo(fb.x, fb.y + fb.h);
  ctx.lineTo(fb.x + arm, fb.y + fb.h);
  // Bottom-right
  ctx.moveTo(fb.x + fb.w - arm, fb.y + fb.h);
  ctx.lineTo(fb.x + fb.w, fb.y + fb.h);
  ctx.lineTo(fb.x + fb.w, fb.y + fb.h - arm);
  ctx.stroke();

  // 3. Minimal target lock label anchored to box
  let topPeakMod = "";
  if (pt && scoreNow >= 55) {
    let bestScore = -1;
    TRACK_META.slice(1).forEach((m) => {
      if (report.modalities?.[m.key]?.available && Number(pt[m.key] ?? 0) > bestScore) {
        bestScore = Number(pt[m.key] ?? 0);
        topPeakMod = m.short;
      }
    });
  }
  const tagText = topPeakMod
    ? `LOCKED · DEV ${scoreNow.toFixed(1)} · ${topPeakMod}`
    : `SUBJECT LOCKED · DEV ${scoreNow.toFixed(1)}`;
  ctx.font = '600 10.5px "JetBrains Mono", Consolas, monospace';
  const twText = ctx.measureText(tagText).width + 12;
  const labelY = fb.y >= box.y + 22 ? fb.y - 20 : fb.y + 4;
  ctx.fillStyle = "rgba(21, 18, 31, 0.84)";
  ctx.fillRect(fb.x, labelY, twText, 17);
  ctx.strokeStyle = `${frameColor}88`;
  ctx.lineWidth = 1;
  ctx.strokeRect(fb.x, labelY, twText, 17);
  ctx.fillStyle = frameColor;
  ctx.fillText(tagText, fb.x + 6, labelY + 12);
  ctx.restore();
}

function syncPlayhead(sec) {
  const report = state.currentReport;
  if (!report) return;
  const dur = Math.max(1, report.duration_sec);
  const clamped = Math.max(0, Math.min(dur, Number(sec) || 0));

  $("playTimeBadge").textContent = `${fmtTime(clamped)} / ${fmtTime(dur)}`;
  $("hudTimecode").textContent = `TC ${fmtTime(clamped)}`;

  const pts = report.timeline || [];
  if (pts.length > 0) {
    const idx = Math.max(0, Math.min(pts.length - 1, Math.floor(clamped)));
    const pt = pts[idx];

    $("hudLiveBpm").textContent = pt.bpm != null ? `HR ${pt.bpm.toFixed(0)} BPM` : "HR -- BPM";
    $("hudLiveF0").textContent = pt.f0_hz != null ? `F0 ${pt.f0_hz.toFixed(0)} Hz` : "F0 -- Hz";
    $("hudLiveScore").textContent = `DEV ${pt.overall.toFixed(1)}`;

    const liveRisk = $("hudLiveRisk");
    if (pt.overall >= 65) {
      liveRisk.className = "risk-pill risk-elevated";
      liveRisk.textContent = "显著偏离";
    } else if (pt.overall >= 40) {
      liveRisk.className = "risk-pill risk-moderate";
      liveRisk.textContent = "负荷波动";
    } else {
      liveRisk.className = "risk-pill risk-low";
      liveRisk.textContent = "平稳接近";
    }

    // Update live 5-modality scores inside Inspector
    TRACK_META.slice(1).forEach((meta) => {
      const m = report.modalities?.[meta.key];
      if (!m || !m.available) return;
      const val = sampleSeriesAt(pts, meta.key, clamped);
      const scoreEl = document.querySelector(`[data-live-score="${meta.key}"]`);
      if (scoreEl) scoreEl.textContent = val.toFixed(1);
    });
  }

  drawFaceOverlay(clamped);
  drawLiveScopes(clamped);
  highlightActiveTranscript(clamped);
  compositeTimeline();
}

function seekVideoTo(sec) {
  const vid = $("resultVideo");
  const dur = state.currentReport ? Math.max(1, state.currentReport.duration_sec) : 9999;
  const target = Math.max(0, Math.min(dur, Number(sec) || 0));
  if (vid) vid.currentTime = target;
  syncPlayhead(target);
}

// Timeline Mode & Track Toggles
function renderTrackToggles(report) {
  const container = $("trackToggles");
  const pal = getThemePalette();
  container.innerHTML = TRACK_META.map((t) => {
    const off = !state.visibleTracks.has(t.key);
    const avail = t.key === "overall" || report.modalities?.[t.key]?.available;
    const col = pal.tracks[t.key];
    return `
      <button class="track-chip ${off || !avail ? "off" : ""}" data-track="${t.key}" type="button">
        <i class="track-swatch" style="background:${col}"></i>
        <span>${escapeHtml(t.short)}</span>
      </button>
    `;
  }).join("");

  container.querySelectorAll(".track-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      const k = chip.dataset.track;
      if (state.visibleTracks.has(k)) {
        if (state.visibleTracks.size > 1) state.visibleTracks.delete(k);
      } else {
        state.visibleTracks.add(k);
      }
      renderTrackToggles(state.currentReport);
      renderTimelineStaticLayer();
      compositeTimeline();
    });
  });
}

function computeTimelineLayout(canvas) {
  const rect = canvas.getBoundingClientRect();
  const isStacked = state.timelineMode === "stacked";
  return {
    w: Math.max(340, rect.width),
    h: Math.max(isStacked ? 320 : 220, rect.height),
    padL: isStacked ? 98 : 42,
    padR: 16,
    padT: 32,
    padB: 26,
    isStacked,
  };
}

function renderTimelineStaticLayer() {
  const report = state.currentReport;
  const canvas = $("timelineCanvas");
  const wrap = $("timelineWrap");
  if (!report || !canvas || !wrap) return;

  wrap.classList.toggle("is-stacked", state.timelineMode === "stacked");

  const dpr = window.devicePixelRatio || 1;
  const layout = computeTimelineLayout(canvas);
  state.timelineLayout = layout;

  const targetW = Math.round(layout.w * dpr);
  const targetH = Math.round(layout.h * dpr);
  if (canvas.width !== targetW || canvas.height !== targetH) {
    canvas.width = targetW;
    canvas.height = targetH;
  }

  if (!state.offscreenCanvas) {
    state.offscreenCanvas = document.createElement("canvas");
  }
  const off = state.offscreenCanvas;
  if (off.width !== targetW || off.height !== targetH) {
    off.width = targetW;
    off.height = targetH;
  }

  const ctx = off.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, layout.w, layout.h);

  const pal = getThemePalette();
  const plotW = layout.w - layout.padL - layout.padR;
  const plotH = layout.h - layout.padT - layout.padB;
  const dur = Math.max(1, report.duration_sec);
  const xOf = (t) => layout.padL + (Math.max(0, Math.min(dur, t)) / dur) * plotW;

  // Plot background
  ctx.fillStyle = pal.plotBg;
  ctx.fillRect(layout.padL, layout.padT, plotW, plotH);

  // Vertical time guide grid
  const tickCount = Math.min(10, Math.max(2, Math.round(dur / 2)));
  ctx.strokeStyle = pal.gridLine;
  ctx.lineWidth = 1;
  for (let i = 1; i < tickCount; i++) {
    const gx = xOf((dur * i) / tickCount);
    ctx.beginPath();
    ctx.moveTo(gx, layout.padT);
    ctx.lineTo(gx, layout.padT + plotH);
    ctx.stroke();
  }

  // Baseline band & Anomaly bands
  if (report.baseline.start_sec != null && report.baseline.end_sec != null) {
    const bx0 = xOf(report.baseline.start_sec);
    const bx1 = xOf(report.baseline.end_sec);
    ctx.fillStyle = pal.baselineBg;
    ctx.fillRect(bx0, layout.padT, Math.max(2, bx1 - bx0), plotH);
    ctx.font = '600 10.5px "Geist Mono", "JetBrains Mono", Consolas, monospace';
    ctx.fillStyle = pal.baselineText;
    ctx.textAlign = "left";
    ctx.fillText("基线区间", bx0 + 6, layout.padT + 14);
  }

  (report.anomalies || []).forEach((ev) => {
    const ax0 = xOf(ev.start_sec);
    const ax1 = xOf(ev.end_sec);
    ctx.fillStyle = pal.anomalyBg;
    ctx.fillRect(ax0, layout.padT, Math.max(3, ax1 - ax0), plotH);
  });

  // Top Q&A marker ribbons with clipping
  ctx.font = '600 11px "Geist Variable", "PingFang SC", "Microsoft YaHei UI", sans-serif';
  (report.qa_markers || []).forEach((m) => {
    const mx0 = xOf(m.start_sec);
    const mx1 = xOf(m.end_sec);
    const mw = Math.max(4, mx1 - mx0);
    const col = pal.kind[m.kind] || pal.playhead;
    ctx.fillStyle = `${col}24`;
    ctx.fillRect(mx0, 5, mw, 20);
    ctx.strokeStyle = col;
    ctx.lineWidth = 1;
    ctx.strokeRect(mx0, 5, mw, 20);

    ctx.save();
    ctx.beginPath();
    ctx.rect(mx0 + 2, 5, Math.max(0, mw - 4), 20);
    ctx.clip();
    ctx.fillStyle = pal.qaText;
    ctx.textAlign = "left";
    ctx.fillText(m.label, mx0 + 6, 19);
    ctx.restore();
  });

  const pts = report.timeline || [];

  if (!layout.isStacked) {
    // Overlay Mode
    const yOf = (v) => layout.padT + plotH - (Math.max(0, Math.min(100, v)) / 100) * plotH;
    ctx.font = '10.5px "Geist Mono", "JetBrains Mono", Consolas, monospace';
    [0, 20, 40, 65, 80, 100].forEach((val) => {
      const yy = yOf(val);
      ctx.strokeStyle = val === 65 ? pal.thresh65 : val === 40 ? pal.thresh40 : pal.gridLineH;
      ctx.setLineDash(val === 40 || val === 65 ? [5, 4] : []);
      ctx.beginPath();
      ctx.moveTo(layout.padL, yy);
      ctx.lineTo(layout.padL + plotW, yy);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = pal.axisText;
      ctx.textAlign = "right";
      ctx.fillText(String(val), layout.padL - 8, yy + 4);
    });

    if (pts.length > 0) {
      if (state.visibleTracks.has("overall")) {
        const grad = ctx.createLinearGradient(0, layout.padT, 0, layout.padT + plotH);
        grad.addColorStop(0, pal.areaTop);
        grad.addColorStop(0.65, pal.areaMid);
        grad.addColorStop(1, pal.areaBottom);
        ctx.beginPath();
        pts.forEach((pt, idx) => {
          const px = xOf(pt.t);
          const py = yOf(pt.overall ?? 0);
          if (idx === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        });
        const lastPt = pts[pts.length - 1];
        ctx.lineTo(xOf(dur), yOf(lastPt.overall ?? 0));
        ctx.lineTo(xOf(dur), yOf(0));
        ctx.lineTo(xOf(pts[0].t), yOf(0));
        ctx.closePath();
        ctx.fillStyle = grad;
        ctx.fill();
      }

      const ordered = [...TRACK_META.slice(1), TRACK_META[0]];
      ordered.forEach((meta) => {
        if (!state.visibleTracks.has(meta.key)) return;
        if (meta.key !== "overall" && !report.modalities?.[meta.key]?.available) return;
        ctx.beginPath();
        ctx.strokeStyle = pal.tracks[meta.key];
        ctx.lineWidth = meta.width;
        ctx.globalAlpha = meta.key === "overall" ? 0.98 : 0.86;
        pts.forEach((pt, idx) => {
          const px = xOf(pt.t);
          const py = yOf(pt[meta.key] ?? 0);
          if (idx === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        });
        const lastPt = pts[pts.length - 1];
        ctx.lineTo(xOf(dur), yOf(lastPt[meta.key] ?? 0));
        ctx.stroke();
        ctx.globalAlpha = 1;
      });
    }
  } else {
    // Stacked Multi-Track Polygraph Mode
    const activeTracks = TRACK_META.filter((meta) => {
      if (!state.visibleTracks.has(meta.key)) return false;
      return meta.key === "overall" || report.modalities?.[meta.key]?.available;
    });
    const laneCount = Math.max(1, activeTracks.length);
    const laneGap = 6;
    const laneH = (plotH - laneGap * (laneCount - 1)) / laneCount;

    activeTracks.forEach((meta, laneIdx) => {
      const top = layout.padT + laneIdx * (laneH + laneGap);
      const bottom = top + laneH;
      const yLane = (v) => bottom - 3 - (Math.max(0, Math.min(100, v)) / 100) * Math.max(8, laneH - 8);
      const col = pal.tracks[meta.key];

      // Lane backdrop & label
      ctx.fillStyle = pal.laneBg;
      ctx.fillRect(layout.padL, top, plotW, laneH);
      ctx.strokeStyle = pal.laneStroke;
      ctx.lineWidth = 1;
      ctx.strokeRect(layout.padL, top, plotW, laneH);

      // 65 threshold line inside each lane
      const threshY = yLane(65);
      ctx.strokeStyle = pal.thresh65Subtle;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(layout.padL, threshY);
      ctx.lineTo(layout.padL + plotW, threshY);
      ctx.stroke();
      ctx.setLineDash([]);

      // Left gutter lane title
      ctx.fillStyle = col;
      ctx.fillRect(6, top + 6, 3, Math.max(8, laneH - 12));
      ctx.fillStyle = pal.laneLabel;
      ctx.font = '600 11px "Geist Variable", "PingFang SC", "Microsoft YaHei UI", sans-serif';
      ctx.textAlign = "right";
      ctx.fillText(meta.short, layout.padL - 8, top + laneH * 0.5 + 4);

      if (pts.length > 0) {
        // Area fill
        ctx.beginPath();
        pts.forEach((pt, idx) => {
          const px = xOf(pt.t);
          const py = yLane(pt[meta.key] ?? 0);
          if (idx === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        });
        const lastPt = pts[pts.length - 1];
        ctx.lineTo(xOf(dur), yLane(lastPt[meta.key] ?? 0));
        ctx.lineTo(xOf(dur), bottom);
        ctx.lineTo(xOf(pts[0].t), bottom);
        ctx.closePath();
        ctx.fillStyle = `${col}22`;
        ctx.fill();

        // Stroke line
        ctx.beginPath();
        ctx.strokeStyle = col;
        ctx.lineWidth = 1.8;
        pts.forEach((pt, idx) => {
          const px = xOf(pt.t);
          const py = yLane(pt[meta.key] ?? 0);
          if (idx === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        });
        ctx.lineTo(xOf(dur), yLane(lastPt[meta.key] ?? 0));
        ctx.stroke();
      }
    });
  }

  // X-axis ticks
  ctx.font = '10.5px "Geist Mono", "JetBrains Mono", Consolas, monospace';
  ctx.fillStyle = pal.axisText;
  ctx.textAlign = "center";
  for (let i = 0; i <= tickCount; i++) {
    const tv = (dur * i) / tickCount;
    const xx = xOf(tv);
    ctx.fillText(`${tv.toFixed(0)}s`, xx, layout.padT + plotH + 17);
  }
}

function compositeTimeline() {
  const report = state.currentReport;
  const canvas = $("timelineCanvas");
  const off = state.offscreenCanvas;
  const layout = state.timelineLayout;
  if (!report || !canvas || !off || !layout) return;

  const dpr = window.devicePixelRatio || 1;
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, layout.w, layout.h);
  ctx.drawImage(off, 0, 0, layout.w, layout.h);

  const pal = getThemePalette();
  const plotW = layout.w - layout.padL - layout.padR;
  const plotH = layout.h - layout.padT - layout.padB;
  const dur = Math.max(1, report.duration_sec);
  const xOf = (t) => layout.padL + (Math.max(0, Math.min(dur, t)) / dur) * plotW;

  // Hover vertical crosshair & highlight dots (in overlay mode)
  if (state.hoverTime != null && report.timeline?.length) {
    const hx = xOf(state.hoverTime);
    ctx.strokeStyle = pal.hoverCross;
    ctx.lineWidth = 1;
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    ctx.moveTo(hx, layout.padT);
    ctx.lineTo(hx, layout.padT + plotH);
    ctx.stroke();
    ctx.setLineDash([]);

    if (!layout.isStacked) {
      const yOf = (v) => layout.padT + plotH - (Math.max(0, Math.min(100, v)) / 100) * plotH;
      const idx = Math.max(0, Math.min(report.timeline.length - 1, Math.floor(state.hoverTime)));
      const pt = report.timeline[idx];
      TRACK_META.forEach((meta) => {
        if (!state.visibleTracks.has(meta.key)) return;
        if (meta.key !== "overall" && !report.modalities?.[meta.key]?.available) return;
        const py = yOf(pt[meta.key] ?? 0);
        ctx.beginPath();
        ctx.arc(hx, py, meta.key === "overall" ? 4.2 : 3.0, 0, Math.PI * 2);
        ctx.fillStyle = pal.tracks[meta.key];
        ctx.fill();
        ctx.strokeStyle = pal.dotStroke;
        ctx.lineWidth = 1.2;
        ctx.stroke();
      });
    }
  }

  // Live video playhead cursor
  const vid = $("resultVideo");
  const curT = vid ? vid.currentTime || 0 : 0;
  const cx = xOf(curT);
  ctx.save();
  ctx.strokeStyle = pal.playhead;
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(cx, layout.padT);
  ctx.lineTo(cx, layout.padT + plotH);
  ctx.stroke();
  ctx.fillStyle = pal.playhead;
  ctx.beginPath();
  ctx.moveTo(cx, layout.padT + 5);
  ctx.lineTo(cx - 4.5, layout.padT - 1);
  ctx.lineTo(cx + 4.5, layout.padT - 1);
  ctx.closePath();
  ctx.fill();
  ctx.restore();
}

function bindVideoAndCanvas() {
  const vid = $("resultVideo");
  const canvas = $("timelineCanvas");
  const wrap = $("timelineWrap");
  const tip = $("timelineTooltip");

  vid.addEventListener("timeupdate", () => {
    if (!state.isScrubbing) {
      syncPlayhead(vid.currentTime || 0);
    }
  });

  $("btnModeOverlay").addEventListener("click", () => {
    state.timelineMode = "overlay";
    $("btnModeOverlay").classList.add("active");
    $("btnModeStacked").classList.remove("active");
    renderTimelineStaticLayer();
    compositeTimeline();
  });

  $("btnModeStacked").addEventListener("click", () => {
    state.timelineMode = "stacked";
    $("btnModeStacked").classList.add("active");
    $("btnModeOverlay").classList.remove("active");
    renderTimelineStaticLayer();
    compositeTimeline();
  });

  if (typeof ResizeObserver !== "undefined" && wrap) {
    const ro = new ResizeObserver(() => {
      if (state.currentReport) {
        renderTimelineStaticLayer();
        syncPlayhead(vid.currentTime || 0);
      }
    });
    ro.observe(wrap);
  } else {
    window.addEventListener("resize", () => {
      if (state.currentReport) {
        renderTimelineStaticLayer();
        syncPlayhead(vid.currentTime || 0);
      }
    });
  }

  const secFromMouse = (e) => {
    const report = state.currentReport;
    if (!report) return null;
    const rect = canvas.getBoundingClientRect();
    const layout = state.timelineLayout || computeTimelineLayout(canvas);
    const plotW = layout.w - layout.padL - layout.padR;
    const x = e.clientX - rect.left;
    const ratio = Math.max(0, Math.min(1, (x - layout.padL) / plotW));
    return ratio * Math.max(1, report.duration_sec);
  };

  canvas.addEventListener("mousedown", (e) => {
    if (e.button !== 0) return;
    const t = secFromMouse(e);
    if (t != null) {
      state.isScrubbing = true;
      seekVideoTo(t);
    }
  });

  window.addEventListener("mousemove", (e) => {
    if (!state.isScrubbing) return;
    const t = secFromMouse(e);
    if (t != null) seekVideoTo(t);
  });

  window.addEventListener("mouseup", () => {
    if (state.isScrubbing) {
      state.isScrubbing = false;
    }
  });

  canvas.addEventListener("mousemove", (e) => {
    const report = state.currentReport;
    if (!report || !report.timeline?.length) return;
    const t = secFromMouse(e);
    if (t == null) return;
    state.hoverTime = t;
    compositeTimeline();

    const idx = Math.max(0, Math.min(report.timeline.length - 1, Math.floor(t)));
    const pt = report.timeline[idx];
    const extras = [];
    if (pt.bpm != null) extras.push(`心率 ${pt.bpm.toFixed(0)} BPM`);
    if (pt.f0_hz != null) extras.push(`基频 ${pt.f0_hz.toFixed(0)} Hz`);
    if (pt.blink_rate != null) extras.push(`眨眼 ${pt.blink_rate.toFixed(0)} 次/分`);
    tip.innerHTML = `
      <div class="num"><strong>${fmtTime(t)}</strong> · 综合 <strong>${pt.overall.toFixed(1)}</strong></div>
      <div class="xs muted num">微表情 ${pt.micro_expression.toFixed(0)} / 眼动 ${pt.ocular_head.toFixed(0)} / rPPG ${pt.rppg.toFixed(0)}</div>
      <div class="xs muted num">声学 ${pt.audio_prosody.toFixed(0)} / 语言 ${pt.linguistic.toFixed(0)}</div>
      ${extras.length ? `<div class="xs num" style="color:var(--coral-text);margin-top:3px">${extras.join(" · ")}</div>` : ""}
    `;
    const rect = canvas.getBoundingClientRect();
    const mouseX = e.clientX - rect.left;
    const tipW = 205;
    const left = mouseX + 14 + tipW > rect.width ? Math.max(8, mouseX - tipW - 12) : Math.max(8, mouseX + 14);
    tip.style.left = `${left}px`;
    tip.style.top = "36px";
    tip.classList.remove("hidden");
  });

  canvas.addEventListener("mouseleave", () => {
    state.hoverTime = null;
    tip.classList.add("hidden");
    compositeTimeline();
  });
}

// Recalibration controls
function bindRecalibration() {
  const syncPair = (rangeId, numId) => {
    $(rangeId).addEventListener("input", () => {
      $(numId).value = $(rangeId).value;
      $("calMode").value = "manual_segment";
    });
    $(numId).addEventListener("input", () => {
      $(rangeId).value = $(numId).value;
      $("calMode").value = "manual_segment";
    });
  };
  syncPair("calStartRange", "calStartNum");
  syncPair("calEndRange", "calEndNum");

  $("calMode").addEventListener("change", () => {
    $("manualRangeControls").classList.toggle("hidden", $("calMode").value !== "manual_segment");
  });

  $("btnPickBaseStart").addEventListener("click", () => {
    const t = Number(($("resultVideo").currentTime || 0).toFixed(1));
    $("calStartRange").value = String(t);
    $("calStartNum").value = String(t);
    $("calMode").value = "manual_segment";
    $("manualRangeControls").classList.remove("hidden");
  });

  $("btnPickBaseEnd").addEventListener("click", () => {
    const t = Number(($("resultVideo").currentTime || 0).toFixed(1));
    $("calEndRange").value = String(t);
    $("calEndNum").value = String(t);
    $("calMode").value = "manual_segment";
    $("manualRangeControls").classList.remove("hidden");
  });

  $("btnRecalibrate").addEventListener("click", async () => {
    if (!state.currentJobId) return;
    showError("");
    const mode = $("calMode").value;
    const payload = {
      mode,
      scene_preset: $("calPreset").value,
    };
    if (mode === "manual_segment") {
      const s = Number($("calStartNum").value);
      const e = Number($("calEndNum").value);
      if (!(e > s)) {
        showError("手动基线终点秒数必须大于起点秒数。");
        return;
      }
      payload.baseline_start = s;
      payload.baseline_end = e;
    }
    await runRecalibrate(payload, $("btnRecalibrate"));
  });

  $("btnRestoreExternalBaseline").addEventListener("click", async () => {
    await runRecalibrate(
      { mode: "external_video", scene_preset: $("calPreset").value },
      $("btnRestoreExternalBaseline")
    );
  });

  $("btnExportHtml").addEventListener("click", () => {
    if (!state.currentJobId) return;
    window.open(`/api/jobs/${encodeURIComponent(state.currentJobId)}/report.html?download=1`, "_blank");
  });

  $("btnDeleteCurrent").addEventListener("click", async () => {
    if (!state.currentJobId) return;
    await confirmAndDeleteJob(state.currentJobId, state.currentReport?.title);
  });
}

async function runRecalibrate(payload, triggerBtn = null) {
  if (!state.currentJobId) return;
  showError("");
  const seq = ++state.recalSeq;
  const targetJobId = state.currentJobId;
  setButtonLoading(triggerBtn, true);
  try {
    const updated = await fetchJson(`/api/jobs/${encodeURIComponent(targetJobId)}/recalibrate`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (seq !== state.recalSeq || targetJobId !== state.currentJobId) return;
    renderReport(updated);
    await refreshHistory();
  } catch (err) {
    if (seq === state.recalSeq) {
      showError(err.message || "重新校准失败。");
    }
  } finally {
    setButtonLoading(triggerBtn, false);
  }
}

// Q&A Markers
function bindQaForm() {
  $("btnQaStartNow").addEventListener("click", () => {
    $("qaStart").value = String(Number(($("resultVideo").currentTime || 0).toFixed(1)));
  });
  $("btnQaEndNow").addEventListener("click", () => {
    $("qaEnd").value = String(Number(($("resultVideo").currentTime || 0).toFixed(1)));
  });

  $("qaForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!state.currentReport) return;
    const label = $("qaLabel").value.trim();
    const kind = $("qaKind").value;
    const startSec = Number($("qaStart").value);
    const endSec = Number($("qaEnd").value);
    if (!label || !(endSec > startSec)) {
      showError("请填写问题标签并确保结束秒数大于开始秒数。");
      return;
    }
    const nextMarkers = [
      ...(state.currentReport.qa_markers || []),
      {
        id: `qa-${Date.now().toString(36).slice(-5)}`,
        label,
        kind,
        start_sec: startSec,
        end_sec: endSec,
        notes: "",
      },
    ];
    $("qaLabel").value = "";
    await runRecalibrate({ qa_markers: nextMarkers }, $("btnAddQa"));
  });
}

function renderQaTable(report) {
  const tbody = $("qaTableBody");
  const rows = report.qa_comparison || [];
  $("qaCountBadge").textContent = String(rows.length);
  if (!rows.length) {
    tbody.innerHTML = `<tr><td colspan="10" class="muted" style="text-align:center">尚未添加问答分段标记，请在上方标注中性问题与关键问题时间区间。</td></tr>`;
    return;
  }

  tbody.innerHTML = rows
    .map((row) => {
      const [kindLbl, kindCls] = KIND_LABELS[row.kind] || ["问答", "kind-control"];
      const deltaCls = row.delta_vs_baseline >= 10 ? "delta-pos" : "delta-low";
      const deltaSign = row.delta_vs_baseline >= 0 ? "+" : "";
      const mods = row.triggered_modalities?.length ? row.triggered_modalities.join("、") : "平稳";
      return `
        <tr>
          <td><strong>${escapeHtml(row.label)}</strong></td>
          <td><span class="kind-pill ${kindCls}">${kindLbl}</span></td>
          <td><button class="btn-link mono num" data-seek="${row.start_sec}" type="button">${fmtTime(row.start_sec)} - ${fmtTime(row.end_sec)}</button></td>
          <td class="num"><strong>${row.avg_score.toFixed(1)}</strong></td>
          <td class="num">${row.peak_score.toFixed(1)}</td>
          <td class="num ${deltaCls}">${deltaSign}${row.delta_vs_baseline.toFixed(1)}</td>
          <td><span class="risk-pill risk-${row.risk_level}">${escapeHtml(row.risk_label)}</span></td>
          <td class="small">${escapeHtml(mods)}</td>
          <td class="small muted">${escapeHtml(row.transcript_excerpt || "—")}</td>
          <td class="qa-actions">
            <button class="btn btn-xs btn-ctrl" data-setbase="${row.start_sec},${row.end_sec}" type="button">设为基线</button>
            <button class="btn btn-xs btn-danger-outline" data-delqa="${escapeHtml(row.marker_id)}" type="button">删除</button>
          </td>
        </tr>
      `;
    })
    .join("");

  tbody.querySelectorAll("[data-seek]").forEach((btn) => {
    btn.addEventListener("click", () => seekVideoTo(Number(btn.dataset.seek)));
  });
  tbody.querySelectorAll("[data-setbase]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const [s, e] = btn.dataset.setbase.split(",").map(Number);
      await runRecalibrate({ mode: "manual_segment", baseline_start: s, baseline_end: e });
    });
  });
  tbody.querySelectorAll("[data-delqa]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const targetId = btn.dataset.delqa;
      const kept = (state.currentReport?.qa_markers || []).filter((m) => m.id !== targetId);
      await runRecalibrate({ qa_markers: kept });
    });
  });
}

// Anomalies & Synchronized Transcript
function renderAnomalies(report) {
  const list = $("anomalyList");
  const events = report.anomalies || [];
  $("anomalyCount").textContent = String(events.length);
  if (!events.length) {
    list.innerHTML = `<p class="muted small">全片未检出综合偏离分数持续超过 58 分的异常事件。</p>`;
    return;
  }
  list.innerHTML = events
    .map((ev) => {
      const evItems = (ev.evidence || []).map((x) => `<li>${escapeHtml(x)}</li>`).join("");
      const quote = ev.transcript_excerpt
        ? `<div class="xs" style="color:var(--coral-text);margin-top:5px">语段：${escapeHtml(ev.transcript_excerpt)}</div>`
        : "";
      return `
        <div class="event-item" data-seek="${ev.start_sec}">
          <div class="event-head">
            <strong class="mono num">${fmtTime(ev.start_sec)} - ${fmtTime(ev.end_sec)}</strong>
            <span class="risk-pill risk-${ev.risk_level} num">峰值 ${ev.peak_score.toFixed(1)}</span>
          </div>
          <div class="small">${escapeHtml(ev.summary)}</div>
          <ul>${evItems}</ul>
          ${quote}
        </div>
      `;
    })
    .join("");

  list.querySelectorAll(".event-item").forEach((card) => {
    card.addEventListener("click", () => seekVideoTo(Number(card.dataset.seek)));
  });
}

function renderCueHtml(seg) {
  const text = seg.text || "";
  const cues = [...(seg.cues || [])].sort((a, b) => a.start_char - b.start_char);
  if (!cues.length) return escapeHtml(text);

  const pal = getThemePalette();
  let html = "";
  let cursor = 0;
  for (const cue of cues) {
    const s0 = Math.max(cursor, Math.min(text.length, cue.start_char));
    const s1 = Math.max(s0, Math.min(text.length, cue.end_char));
    if (s0 > cursor) html += escapeHtml(text.slice(cursor, s0));
    const col = pal.cue[cue.category] || pal.tracks.audio_prosody;
    html += `<mark class="cue" style="border-color:${col};background:${col}24" title="${escapeHtml(cue.category_label)}">${escapeHtml(text.slice(s0, s1))}</mark>`;
    cursor = s1;
  }
  if (cursor < text.length) html += escapeHtml(text.slice(cursor));
  return html;
}

function renderTranscript(report) {
  const list = $("transcriptList");
  const segs = report.transcript || [];
  if (!segs.length) {
    list.innerHTML = `<p class="muted small">当前记录无语音转写文本，可在提交分析时开启本地 Whisper 语音转写。</p>`;
    return;
  }
  list.innerHTML = segs
    .map((seg) => {
      const badges = [];
      if (seg.response_latency_sec > 1.0) {
        badges.push(`<span class="kind-pill kind-control num">应答延迟 ${seg.response_latency_sec.toFixed(1)}s</span>`);
      }
      if (seg.intra_pause_count > 0) {
        badges.push(`<span class="kind-pill kind-critical num">句内停顿 ${seg.intra_pause_count} 次</span>`);
      }
      return `
        <div class="transcript-item" data-start="${seg.start_sec}" data-end="${seg.end_sec}">
          <div class="transcript-meta">
            <span class="mono num">${fmtTime(seg.start_sec)} - ${fmtTime(seg.end_sec)}</span>
            ${badges.join("")}
          </div>
          <div>${renderCueHtml(seg)}</div>
        </div>
      `;
    })
    .join("");

  list.querySelectorAll(".transcript-item").forEach((el) => {
    el.addEventListener("click", () => seekVideoTo(Number(el.dataset.start)));
  });
}

function highlightActiveTranscript(currentSec) {
  document.querySelectorAll(".transcript-item").forEach((el) => {
    const s = Number(el.dataset.start);
    const e = Number(el.dataset.end);
    const active = currentSec >= s && currentSec <= e;
    const wasActive = el.classList.contains("active");
    el.classList.toggle("active", active);
    if (active && !wasActive && $("paneTranscript").classList.contains("active")) {
      el.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
  });
}

// Drawers (native <dialog>) & Left Rail History
function openDrawer(id) {
  closeDrawers();
  const drawer = $(id);
  if (drawer && typeof drawer.showModal === "function" && !drawer.open) {
    drawer.showModal();
  }
}

function closeDrawers() {
  $("drawerBackdrop").classList.remove("is-open");
  $("drawerBackdrop").setAttribute("aria-hidden", "true");
  $("sessionRail").classList.remove("mobile-open");
  const d = $("guideDrawer");
  if (d && d.open) {
    d.close();
  }
}

function bindDrawers() {
  $("btnGuide").addEventListener("click", () => openDrawer("guideDrawer"));
  $("drawerBackdrop").addEventListener("click", closeDrawers);
  const d = $("guideDrawer");
  if (d) {
    d.addEventListener("click", (e) => {
      if (e.target === d) d.close();
    });
  }
  document.querySelectorAll(".drawer-close").forEach((btn) => {
    btn.addEventListener("click", closeDrawers);
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && $("sessionRail").classList.contains("mobile-open")) {
      closeDrawers();
    }
  });
}

function renderRailHistory() {
  const list = $("historyList");
  const items = state.history || [];
  $("historyCount").textContent = String(items.length);
  if (!items.length) {
    list.innerHTML = `<p class="muted xs" style="padding:8px 6px">暂无历史分析会话，可上传录像或点击“一键演示样本”。</p>`;
    return;
  }
  list.innerHTML = items
    .map((item) => {
      const active = item.job_id === state.currentJobId ? "active" : "";
      const scoreBadge =
        item.overall_score != null
          ? `<span class="risk-pill risk-${item.risk_level || "low"} num">${item.overall_score.toFixed(1)}</span>`
          : `<span class="muted xs">${escapeHtml(item.status)}</span>`;
      return `
        <div class="rail-item ${active}" data-open-job="${escapeHtml(item.job_id)}">
          <div class="rail-item-top">
            <span class="rail-item-title">${escapeHtml(item.title)}</span>
            ${scoreBadge}
          </div>
          <div class="rail-item-meta num">
            <span>${item.duration_sec.toFixed(1)}s · ${escapeHtml(item.created_at.slice(5, 16).replace("T", " "))}</span>
            <button class="rail-del-btn" data-del-job="${escapeHtml(item.job_id)}" data-del-title="${escapeHtml(item.title)}" type="button" title="删除会话">删除</button>
          </div>
        </div>
      `;
    })
    .join("");

  list.querySelectorAll("[data-open-job]").forEach((card) => {
    card.addEventListener("click", (e) => {
      if (e.target.closest("[data-del-job]")) return;
      loadExistingJob(card.dataset.openJob);
    });
  });
  list.querySelectorAll("[data-del-job]").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      confirmAndDeleteJob(btn.dataset.delJob, btn.dataset.delTitle);
    });
  });
}

async function refreshHistory() {
  try {
    const items = await fetchJson("/api/history");
    state.history = items;
    renderRailHistory();
  } catch {
    // Non-fatal
  }
}

async function confirmAndDeleteJob(jobId, title = "") {
  const displayName = title ? `「${title}」` : "该分析记录";
  const ok = await openConfirmModal({
    title: "确认永久删除分析记录",
    desc: `即将删除 ${displayName}，并同步清理本地 SQLite 记录与磁盘上传的视频文件，此操作不可撤销。`,
  });
  if (!ok) return;
  await deleteJobById(jobId);
}

async function deleteJobById(jobId) {
  try {
    await fetchJson(`/api/jobs/${encodeURIComponent(jobId)}`, { method: "DELETE" });
    if (state.currentJobId === jobId) {
      state.currentJobId = null;
      state.currentReport = null;
      showCaptureView();
    }
    await refreshHistory();
  } catch (err) {
    showError(err.message || "删除记录失败。");
  }
}

initApp();
