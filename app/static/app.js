(() => {
  "use strict";

  const STORAGE_HISTORY_KEY = "ai_translate_history_v3";
  const STORAGE_THEME_KEY = "ai_translate_theme_v1";

  const LANG_NAMES = {
    vi: "Tiếng Việt",
    en: "Tiếng Anh",
    ja: "Tiếng Nhật",
    ko: "Tiếng Hàn",
    "zh-CN": "Trung (Giản)",
    "zh-TW": "Trung (Phồn)",
    fr: "Tiếng Pháp",
    de: "Tiếng Đức",
    es: "Tiếng Tây Ban Nha",
    pt: "Tiếng Bồ Đào Nha",
    it: "Tiếng Ý",
    ru: "Tiếng Nga",
    id: "Tiếng Indonesia",
    th: "Tiếng Thái",
    lo: "Tiếng Lào",
    km: "Tiếng Khmer",
    hi: "Tiếng Hindi",
    ar: "Tiếng Ả Rập",
    he: "Tiếng Do Thái",
  };

  const MODEL_DISPLAY_NAMES = {
    "translategemma:12b": "TranslateGemma 12B",
    "translategemma:4b": "TranslateGemma 4B",
    "translategemma:27b": "TranslateGemma 27B",
    "qwen3:14b": "Qwen3 14B",
    "qwen3:8b": "Qwen3 8B",
    "qwen3:32b": "Qwen3 32B",
  };

  function formatModelLabel(modelId) {
    if (!modelId) return "";
    const clean = String(modelId).replace(/^mock-/, "");
    return MODEL_DISPLAY_NAMES[clean] || clean;
  }

  const $ = (id) => document.getElementById(id);
  const el = {
    workspaceRoot: $("workspaceRoot"),
    themeBtn: $("themeBtn"),
    historyBtn: $("historyBtn"),
    historyCount: $("historyCount"),
    historyDrawer: $("historyDrawer"),
    historyList: $("historyList"),
    closeHistoryBtn: $("closeHistoryBtn"),
    clearHistoryBtn: $("clearHistoryBtn"),
    tabTextBtn: $("tabTextBtn"),
    tabDocBtn: $("tabDocBtn"),
    textWorkspace: $("textWorkspace"),
    docWorkspace: $("docWorkspace"),
    sourceLangSelect: $("sourceLangSelect"),
    targetLangSelect: $("targetLangSelect"),
    swapLangBtn: $("swapLangBtn"),
    tonePreset: $("tonePreset"),
    customToneRow: $("customToneRow"),
    toneCustom: $("toneCustom"),
    glossaryToggleBtn: $("glossaryToggleBtn"),
    glossaryCountBadge: $("glossaryCountBadge"),
    glossaryPanel: $("glossaryPanel"),
    glossaryRows: $("glossaryRows"),
    addGlossaryRowBtn: $("addGlossaryRowBtn"),
    dntInput: $("dntInput"),
    internalToggleWrap: $("internalToggleWrap"),
    internalModeCheck: $("internalModeCheck"),
    internalModelSelect: $("internalModelSelect"),
    internalRibbon: $("internalRibbon"),
    internalRibbonModel: $("internalRibbonModel"),
    sourcePaneTitle: $("sourcePaneTitle"),
    targetPaneTitle: $("targetPaneTitle"),
    sourceText: $("sourceText"),
    detectedChip: $("detectedChip"),
    pasteBtn: $("pasteBtn"),
    clearBtn: $("clearBtn"),
    wordCount: $("wordCount"),
    charCount: $("charCount"),
    translateBtn: $("translateBtn"),
    translateBtnLabel: $("translateBtnLabel"),
    stopBtn: $("stopBtn"),
    providerBadge: $("providerBadge"),
    copyBtn: $("copyBtn"),
    alertStack: $("alertStack"),
    outputPlaceholder: $("outputPlaceholder"),
    outputRaw: $("outputRaw"),
    metaBar: $("metaBar"),
    metaMode: $("metaMode"),
    metaLatency: $("metaLatency"),
    metaCache: $("metaCache"),
    glossaryAppliedBar: $("glossaryAppliedBar"),
    // Tải tài liệu lên và tiến độ
    docFileInput: $("docFileInput"),
    docUploadCard: $("docUploadCard"),
    docDropzone: $("docDropzone"),
    docActiveView: $("docActiveView"),
    docExtBadge: $("docExtBadge"),
    docFileName: $("docFileName"),
    docFileMeta: $("docFileMeta"),
    docRemoveBtn: $("docRemoveBtn"),
    docAlertStack: $("docAlertStack"),
    docProgressBox: $("docProgressBox"),
    docProgressLabel: $("docProgressLabel"),
    docProgressPct: $("docProgressPct"),
    docProgressFill: $("docProgressFill"),
    docCancelBtn: $("docCancelBtn"),
    docTranslateBtn: $("docTranslateBtn"),
    docTranslateBtnLabel: $("docTranslateBtnLabel"),
    // Đối chiếu tài liệu song song
    docCompareView: $("docCompareView"),
    cmpExtBadge: $("cmpExtBadge"),
    cmpOrigName: $("cmpOrigName"),
    cmpOutName: $("cmpOutName"),
    cmpModeBadge: $("cmpModeBadge"),
    cmpMetaSub: $("cmpMetaSub"),
    cmpZoomGroup: $("cmpZoomGroup"),
    cmpZoomOutBtn: $("cmpZoomOutBtn"),
    cmpZoomInBtn: $("cmpZoomInBtn"),
    cmpZoomLabel: $("cmpZoomLabel"),
    cmpNewFileBtn: $("cmpNewFileBtn"),
    docDownloadLink: $("docDownloadLink"),
    docWordLink: $("docWordLink"),
    cmpProgressBox: $("cmpProgressBox"),
    cmpProgressLabel: $("cmpProgressLabel"),
    cmpProgressPct: $("cmpProgressPct"),
    cmpProgressFill: $("cmpProgressFill"),
    cmpCancelBtn: $("cmpCancelBtn"),
    cmpAlertStack: $("cmpAlertStack"),
    cmpVisualPanes: $("cmpVisualPanes"),
    cmpLeftTitle: $("cmpLeftTitle"),
    cmpRightTitle: $("cmpRightTitle"),
    cmpPageCountHint: $("cmpPageCountHint"),
    cmpLeftViewport: $("cmpLeftViewport"),
    cmpRightViewport: $("cmpRightViewport"),
  };

  let state = {
    activeTab: "text", // "text" (văn bản) hoặc "doc" (tài liệu)
    translatedText: "",
    lastDetectedLang: null,
    isTranslating: false,
    abortController: null,
    // Trạng thái của tài liệu
    selectedFile: null,
    isDocTranslating: false,
    activeJobId: null,
    docDownload: null,
    docWord: null,
    pollTimer: null,
    docStream: null, // EventSource của tiến trình đang chạy
    liveJobId: null, // Tiến trình đang hiện dần từng trang khi chưa dịch xong
    pdfZoom: 100, // phần trăm: 60..180
    docType: "pdf",
    isSyncingScroll: false,
  };

  // --- Giao diện sáng / tối ---
  function applyTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    el.themeBtn.textContent = theme === "dark" ? "☀️" : "🌙";
    localStorage.setItem(STORAGE_THEME_KEY, theme);
  }

  function initTheme() {
    const saved = localStorage.getItem(STORAGE_THEME_KEY);
    if (saved === "dark" || saved === "light") {
      applyTheme(saved);
    } else if (window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches) {
      applyTheme("dark");
    }
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function formatBytes(bytes) {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }

  // --- Chuyển thẻ (Văn bản / Tài liệu) ---
  function setActiveTab(tab) {
    state.activeTab = tab === "doc" ? "doc" : "text";
    const isDoc = state.activeTab === "doc";
    el.tabTextBtn.classList.toggle("active", !isDoc);
    el.tabTextBtn.setAttribute("aria-selected", String(!isDoc));
    el.tabDocBtn.classList.toggle("active", isDoc);
    el.tabDocBtn.setAttribute("aria-selected", String(isDoc));
    el.textWorkspace.classList.toggle("hidden", isDoc);
    el.docWorkspace.classList.toggle("hidden", !isDoc);
  }

  // --- Hàm phụ cho cặp ngôn ngữ và chế độ ---
  function isInternalMode() {
    return el.internalModeCheck.checked;
  }

  function getSelectedInternalModel() {
    return el.internalModelSelect ? el.internalModelSelect.value : "";
  }

  function getSourceLang() {
    return el.sourceLangSelect.value;
  }

  function getTargetLang() {
    return el.targetLangSelect.value;
  }

  function syncLabels() {
    const src = getSourceLang();
    const tgt = getTargetLang();
    const tgtName = LANG_NAMES[tgt] || tgt;
    el.sourcePaneTitle.textContent = src === "auto" ? "Văn bản gốc" : LANG_NAMES[src] || src;
    el.targetPaneTitle.textContent = tgtName;

    if (src !== "auto") {
      el.detectedChip.classList.add("hidden");
    }

    if (!state.isTranslating) {
      el.translateBtnLabel.textContent = isInternalMode()
        ? `Dịch Nội bộ sang ${tgtName}`
        : `Dịch sang ${tgtName}`;
    }
    if (!state.isDocTranslating) {
      el.docTranslateBtnLabel.textContent = isInternalMode()
        ? `Dịch Nội bộ tài liệu sang ${tgtName}`
        : `Dịch tài liệu sang ${tgtName}`;
    }
  }

  function syncInternalModeUI() {
    const isInternal = isInternalMode();
    el.internalToggleWrap.classList.toggle("active-internal", isInternal);
    if (el.internalModelSelect) {
      el.internalModelSelect.classList.toggle("hidden", !isInternal);
    }
    if (el.internalRibbonModel && el.internalModelSelect) {
      el.internalRibbonModel.textContent = formatModelLabel(el.internalModelSelect.value);
    }
    el.internalRibbon.classList.toggle("hidden", !isInternal);
    el.workspaceRoot.classList.toggle("is-internal", isInternal);
    syncLabels();
  }

  function handleSourceChange() {
    const src = getSourceLang();
    const tgt = getTargetLang();
    if (src !== "auto" && src === tgt) {
      el.targetLangSelect.value = src === "vi" ? "en" : "vi";
    }
    syncLabels();
  }

  function handleTargetChange() {
    const src = getSourceLang();
    const tgt = getTargetLang();
    if (src !== "auto" && src === tgt) {
      el.sourceLangSelect.value = tgt === "vi" ? "en" : "vi";
    }
    syncLabels();
  }

  function swapLanguages() {
    const currentSrc = getSourceLang();
    const currentTgt = getTargetLang();

    let nextTarget = currentSrc;
    if (currentSrc === "auto") {
      if (state.lastDetectedLang && state.lastDetectedLang !== currentTgt) {
        nextTarget = state.lastDetectedLang;
      } else {
        nextTarget = currentTgt === "vi" ? "en" : "vi";
      }
    }

    el.sourceLangSelect.value = currentTgt;
    el.targetLangSelect.value = nextTarget;
    state.lastDetectedLang = null;
    syncLabels();

    if (state.activeTab === "text" && state.translatedText.trim()) {
      const prevTranslated = state.translatedText;
      el.sourceText.value = prevTranslated;
      renderOutputText("");
      clearAlerts();
      el.metaBar.classList.add("hidden");
      el.glossaryAppliedBar.classList.add("hidden");
      el.providerBadge.classList.add("hidden");
      updateCounters();
    }
  }

  function updateCounters() {
    const text = el.sourceText.value;
    const trimmed = text.trim();
    const words = trimmed ? trimmed.split(/\s+/).length : 0;
    el.wordCount.textContent = `${words} từ`;
    el.charCount.textContent = `${text.length} ký tự`;
  }

  function setBusy(busy) {
    state.isTranslating = busy;
    el.translateBtn.disabled = busy;
    const tgtName = LANG_NAMES[getTargetLang()] || getTargetLang();
    el.translateBtnLabel.textContent = busy
      ? "Đang dịch..."
      : isInternalMode()
      ? `Dịch Nội bộ sang ${tgtName}`
      : `Dịch sang ${tgtName}`;
    el.stopBtn.classList.toggle("hidden", !busy);
    el.outputRaw.classList.toggle("streaming", busy);
  }

  function renderOutputText(text) {
    state.translatedText = text;
    const hasText = Boolean(text);
    el.outputPlaceholder.classList.toggle("hidden", hasText);
    el.copyBtn.disabled = !hasText;

    if (!hasText) {
      el.outputRaw.classList.add("hidden");
      return;
    }

    el.outputRaw.textContent = text;
    el.outputRaw.classList.remove("hidden");
  }

  function clearAlerts() {
    el.alertStack.innerHTML = "";
  }

  function addAlert(kind, htmlContent, container = el.alertStack) {
    const box = document.createElement("div");
    box.className = `alert-box ${kind}`;
    box.innerHTML = htmlContent;
    container.appendChild(box);
  }

  function updateHeaderBadges(info) {
    if (info.detected_lang) {
      state.lastDetectedLang = info.detected_lang;
    }

    if (info.source_lang_requested === "auto" && info.detected_lang) {
      el.detectedChip.textContent = `Phát hiện: ${LANG_NAMES[info.detected_lang] || info.detected_lang}`;
      el.detectedChip.classList.remove("hidden");
    } else if (info.source_lang_requested && info.source_lang_requested !== "auto") {
      el.detectedChip.classList.add("hidden");
    }

    if (info.provider_used) {
      const isInternal = info.provider_used === "internal_llm" || info.privacy_level === "private";
      const modLabel = isInternal && info.model_used ? ` • ${formatModelLabel(info.model_used)}` : "";
      el.providerBadge.textContent = isInternal ? `Nội bộ${modLabel}` : "Công khai";
      el.providerBadge.className = "meta-chip " + (isInternal ? "private" : "");
      el.providerBadge.classList.remove("hidden");
    }
  }

  function renderMismatchAlert(info, container = el.alertStack, onRetry = runTranslation) {
    if (info.lang_mismatch && info.actual_detected_lang) {
      const actualCode = info.actual_detected_lang;
      const actualName = LANG_NAMES[actualCode] || actualCode;
      const selectedName = LANG_NAMES[info.source_lang_requested] || info.source_lang_requested;
      const box = document.createElement("div");
      box.className = "alert-box warn alert-row";
      box.innerHTML =
        `<span>Nội dung có vẻ là <strong>${escapeHtml(actualName)}</strong>, khác với ngôn ngữ đang chọn (${escapeHtml(selectedName)}).</span>` +
        `<button type="button" class="mini-btn switch-lang-btn">Chuyển sang ${escapeHtml(actualName)} &amp; dịch lại</button>`;
      box.querySelector(".switch-lang-btn").addEventListener("click", () => {
        el.sourceLangSelect.value = actualCode;
        handleSourceChange();
        onRetry();
      });
      container.appendChild(box);
      return;
    }

    if (
      info.source_lang_requested === "auto" &&
      info.detected_lang &&
      info.target_lang &&
      info.detected_lang === info.target_lang
    ) {
      const suggestedTarget = info.detected_lang === "vi" ? "en" : "vi";
      const suggestedName = LANG_NAMES[suggestedTarget] || suggestedTarget;
      const detectedName = LANG_NAMES[info.detected_lang] || info.detected_lang;
      const box = document.createElement("div");
      box.className = "alert-box warn alert-row";
      box.innerHTML =
        `<span>Nội dung gốc đang là <strong>${escapeHtml(detectedName)}</strong> (trùng ngôn ngữ đích).</span>` +
        `<button type="button" class="mini-btn switch-lang-btn">Dịch sang ${escapeHtml(suggestedName)}</button>`;
      box.querySelector(".switch-lang-btn").addEventListener("click", () => {
        el.sourceLangSelect.value = info.detected_lang;
        el.targetLangSelect.value = suggestedTarget;
        syncLabels();
        onRetry();
      });
      container.appendChild(box);
    }
  }

  function maybeAddInternalModelFallbackNotice(requestedModel, actualModel, container) {
    if (!requestedModel || !actualModel) return;
    const cleanActual = String(actualModel).replace(/^mock-/, "");
    if (cleanActual && cleanActual !== requestedModel) {
      addAlert(
        "warn",
        `Model <strong>${escapeHtml(formatModelLabel(requestedModel))}</strong> chưa có trên máy chủ Nội bộ ` +
          `(cài bằng <code>ollama pull ${escapeHtml(requestedModel)}</code>), hệ thống đã tự chuyển sang <strong>${escapeHtml(formatModelLabel(cleanActual))}</strong> nội bộ.`,
        container
      );
    }
  }

  function updateMetaBar(data, requestedInternalModel = "") {
    el.metaBar.classList.remove("hidden");
    const isInternal = data.provider_used === "internal_llm" || data.privacy_level === "private";
    const modelPart = data.model_used ? ` (${escapeHtml(formatModelLabel(data.model_used))})` : "";
    el.metaMode.innerHTML = `Chế độ: <strong>${isInternal ? "Nội bộ" : "Công khai"}${modelPart}</strong>`;
    el.metaLatency.innerHTML = `Thời gian: <strong>${data.latency_ms ?? "-"} ms</strong>`;
    el.metaCache.innerHTML = data.cache_hit ? `<strong>Từ bộ nhớ đệm</strong>` : "";

    const terms = data.glossary_terms_applied || [];
    if (terms.length > 0) {
      el.glossaryAppliedBar.innerHTML =
        `<span>Thuật ngữ đã áp dụng:</span>` +
        terms.map((t) => `<span class="term-tag">${escapeHtml(t)}</span>`).join("");
      el.glossaryAppliedBar.classList.remove("hidden");
    } else {
      el.glossaryAppliedBar.classList.add("hidden");
    }

    clearAlerts();
    renderMismatchAlert(data, el.alertStack, runTranslation);
    if (isInternal && requestedInternalModel) {
      maybeAddInternalModelFallbackNotice(requestedInternalModel, data.model_used, el.alertStack);
    }

    if (data.pii_detected) {
      const types = (data.pii_types || []).join(", ");
      addAlert(
        "private",
        `<strong>Phát hiện dữ liệu nhạy cảm (${escapeHtml(types || "PII")}):</strong> ` +
          `Hệ thống đã tự động chuyển sang xử lý <strong>Nội bộ</strong> để bảo mật.`
      );
    }

    if (data.fallback_triggered) {
      addAlert("warn", "Hệ thống đã tự động chuyển sang máy chủ Nội bộ do dịch vụ công khai tạm gián đoạn.");
    }

    if (data.format_warnings && data.format_warnings.length > 0) {
      const hasLeak = data.format_warnings.some((w) => w.startsWith("cjk_leakage:"));
      const lostNumbers = data.format_warnings.find((w) => w.startsWith("number_mismatch:"));
      if (lostNumbers) {
        const list = escapeHtml(lostNumbers.slice("number_mismatch:".length));
        addAlert("warn", `Hãy đối chiếu lại các số, mã sau, chưa thấy trong bản dịch: <strong>${list}</strong>`);
      }
      const maybeReversed = data.format_warnings.includes("prohibition_may_be_reversed");
      if (maybeReversed) {
        addAlert("warn", "Bản gốc có câu cấm nhưng bản dịch có thể đã đổi nghĩa thành cho phép hoặc bắt buộc, hãy đối chiếu lại câu đó.");
      }
      if (hasLeak) {
        addAlert("warn", "Bản dịch vẫn còn sót một số từ ngôn ngữ gốc, bạn nên kiểm tra lại câu đó.");
      } else if (!maybeReversed || data.format_warnings.length > 1) {
        addAlert("warn", "Một số định dạng hoặc biến trong văn bản gốc có thể đã thay đổi, vui lòng kiểm tra lại.");
      }
    }
  }

  // --- Hàm phụ cho thuật ngữ và tùy chọn ---
  function updateGlossaryBadge() {
    let count = 0;
    el.glossaryRows.querySelectorAll(".glossary-row").forEach((row) => {
      if (row.querySelector(".gl-src").value.trim() && row.querySelector(".gl-tgt").value.trim()) {
        count += 1;
      }
    });
    const dntCount = el.dntInput.value
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean).length;
    const total = count + dntCount;
    el.glossaryCountBadge.textContent = String(total);
    el.glossaryCountBadge.classList.toggle("hidden", total === 0);
  }

  function addGlossaryRow(src = "", tgt = "") {
    const row = document.createElement("div");
    row.className = "glossary-row";
    row.innerHTML = `
      <input type="text" class="gl-src" placeholder="Từ gốc" value="${escapeHtml(src)}" />
      <input type="text" class="gl-tgt" placeholder="Bản dịch" value="${escapeHtml(tgt)}" />
      <button type="button" class="mini-btn gl-del" title="Xóa dòng">✕</button>
    `;
    row.querySelector(".gl-src").addEventListener("input", updateGlossaryBadge);
    row.querySelector(".gl-tgt").addEventListener("input", updateGlossaryBadge);
    row.querySelector(".gl-del").addEventListener("click", () => {
      row.remove();
      updateGlossaryBadge();
    });
    el.glossaryRows.appendChild(row);
  }

  function collectCommonOptions() {
    const glossary = {};
    el.glossaryRows.querySelectorAll(".glossary-row").forEach((row) => {
      const k = row.querySelector(".gl-src").value.trim();
      const v = row.querySelector(".gl-tgt").value.trim();
      if (k && v) glossary[k] = v;
    });

    const dnt = el.dntInput.value
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean);

    let tone = el.tonePreset.value;
    if (tone === "custom") {
      tone = el.toneCustom.value.trim();
    }

    const mode = isInternalMode() ? "internal" : "public";
    const internalModel = mode === "internal" ? getSelectedInternalModel() : null;
    return {
      source_lang: getSourceLang(),
      target_lang: getTargetLang(),
      mode,
      internal_model: internalModel || null,
      tone: tone || null,
      is_confidential: mode === "internal",
      glossary,
      do_not_translate: dnt,
    };
  }

  function collectPayload() {
    return {
      text: el.sourceText.value,
      ...collectCommonOptions(),
      skip_cache: false,
    };
  }

  // --- Lịch sử (localStorage, bỏ qua nội dung riêng tư) ---
  function loadHistory() {
    try {
      return JSON.parse(localStorage.getItem(STORAGE_HISTORY_KEY) || "[]");
    } catch {
      return [];
    }
  }

  function saveHistoryEntry(entry) {
    if (entry.privacy_level === "private" || entry.pii_detected) {
      return;
    }
    const items = loadHistory();
    items.unshift(entry);
    localStorage.setItem(STORAGE_HISTORY_KEY, JSON.stringify(items.slice(0, 20)));
    renderHistory();
  }

  function renderHistory() {
    const items = loadHistory();
    el.historyCount.textContent = String(items.length);
    if (!items.length) {
      el.historyList.innerHTML = `<p class="output-placeholder">Chưa có lịch sử dịch.</p>`;
      return;
    }
    el.historyList.innerHTML = "";
    items.forEach((item) => {
      const srcLabel = LANG_NAMES[item.detected_lang] || item.detected_lang || "Tự động";
      const tgtLabel = LANG_NAMES[item.target_lang] || item.target_lang || "Tiếng Việt";
      const card = document.createElement("div");
      card.className = "history-item";
      card.innerHTML = `
        <div class="history-meta">
          <span>${escapeHtml(srcLabel)} → ${escapeHtml(tgtLabel)}</span>
          <span>${escapeHtml(item.time || "")}</span>
        </div>
        <div class="history-src">${escapeHtml(item.source)}</div>
        <div class="history-tgt">${escapeHtml(item.translated)}</div>
      `;
      card.addEventListener("click", () => {
        setActiveTab("text");
        if (item.detected_lang) el.sourceLangSelect.value = item.detected_lang;
        if (item.target_lang) el.targetLangSelect.value = item.target_lang;
        syncLabels();
        el.sourceText.value = item.source;
        updateCounters();
        renderOutputText(item.translated);
        el.historyDrawer.classList.add("hidden");
      });
      el.historyList.appendChild(card);
    });
  }

  // --- Dịch văn bản và hiện dần qua SSE ---
  async function translateStream(payload, signal) {
    const res = await fetch("/v1/translate/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal,
    });
    if (!res.ok || !res.body) {
      let msg = `Lỗi HTTP ${res.status}`;
      try {
        const err = await res.json();
        msg = err.detail?.message || err.detail || msg;
      } catch {
        // bỏ qua
      }
      throw new Error(msg);
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";
    let streamedText = "";
    let metaInfo = {};

    const handleEvent = (eventType, rawData) => {
      let data = {};
      try {
        data = JSON.parse(rawData);
      } catch {
        return;
      }
      if (eventType === "meta") {
        metaInfo = data;
        updateHeaderBadges(data);
        renderMismatchAlert(data, el.alertStack, runTranslation);
        if (data.pii_detected) {
          addAlert(
            "private",
            `<strong>Phát hiện dữ liệu nhạy cảm (${escapeHtml((data.pii_types || []).join(", ") || "PII")}):</strong> Đang tự động xử lý bằng chế độ Nội bộ...`
          );
        }
      } else if (eventType === "delta") {
        streamedText += data.text || "";
        renderOutputText(streamedText);
      } else if (eventType === "done") {
        const merged = { ...metaInfo, ...data };
        updateHeaderBadges(merged);
        renderOutputText(data.translated_text ?? streamedText);
        updateMetaBar(merged, payload.internal_model || "");
        saveHistoryEntry({
          source: payload.text,
          translated: data.translated_text ?? streamedText,
          detected_lang: merged.detected_lang,
          target_lang: merged.target_lang || payload.target_lang,
          privacy_level: merged.privacy_level,
          pii_detected: merged.pii_detected,
          time: new Date().toLocaleTimeString("vi-VN", { hour: "2-digit", minute: "2-digit" }),
        });
      } else if (eventType === "error") {
        throw new Error(data.message || "Không thể dịch văn bản lúc này. Vui lòng thử lại.");
      }
    };

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      const frames = buffer.split("\n\n");
      buffer = frames.pop() || "";

      for (const frame of frames) {
        let eventType = "message";
        const dataLines = [];
        for (const line of frame.split("\n")) {
          if (line.startsWith("event:")) {
            eventType = line.slice(6).trim();
          } else if (line.startsWith("data:")) {
            dataLines.push(line.slice(5).trim());
          }
        }
        if (dataLines.length) {
          handleEvent(eventType, dataLines.join("\n"));
        }
      }
    }
  }

  async function runTranslation() {
    const payload = collectPayload();
    if (!payload.text.trim()) {
      el.sourceText.focus();
      return;
    }

    clearAlerts();
    renderOutputText("");
    el.metaBar.classList.add("hidden");
    el.glossaryAppliedBar.classList.add("hidden");

    const controller = new AbortController();
    state.abortController = controller;
    setBusy(true);

    try {
      await translateStream(payload, controller.signal);
    } catch (err) {
      if (err.name === "AbortError") {
        addAlert("warn", "Đã dừng quá trình dịch.");
      } else {
        addAlert("error", `<strong>Không thể dịch:</strong> ${escapeHtml(err.message || String(err))}`);
      }
    } finally {
      state.abortController = null;
      setBusy(false);
    }
  }

  // --- Vẽ phần đối chiếu tài liệu song song ---
  function highlightMatchingSeg(segId, active) {
    if (!segId) return;
    document
      .querySelectorAll(`[data-seg-id="${CSS.escape(String(segId))}"]`)
      .forEach((node) => {
        node.classList.toggle("seg-highlight", active);
      });
  }

  function scrollCounterpartIntoView(clickedEl, segId) {
    if (!segId) return;
    const inLeft = el.cmpLeftViewport.contains(clickedEl);
    const targetViewport = inLeft ? el.cmpRightViewport : el.cmpLeftViewport;
    const targetNode = targetViewport.querySelector(
      `[data-seg-id="${CSS.escape(String(segId))}"]`
    );
    if (targetNode) {
      targetNode.scrollIntoView({ behavior: "smooth", block: "center" });
    }
  }

  function bindInteractiveSegHandlers(rootEl) {
    rootEl.addEventListener("mouseover", (e) => {
      const target = e.target.closest("[data-seg-id]");
      if (target) highlightMatchingSeg(target.dataset.segId, true);
    });
    rootEl.addEventListener("mouseout", (e) => {
      const target = e.target.closest("[data-seg-id]");
      if (target) highlightMatchingSeg(target.dataset.segId, false);
    });
    rootEl.addEventListener("click", (e) => {
      const target = e.target.closest("[data-seg-id]");
      if (target) scrollCounterpartIntoView(target, target.dataset.segId);
    });
  }

  function applyPdfZoom() {
    el.cmpZoomLabel.textContent = `${state.pdfZoom}%`;
    document.querySelectorAll(".pdf-page-sheet").forEach((sheet) => {
      sheet.style.width = `${state.pdfZoom}%`;
      sheet.style.maxWidth = state.pdfZoom > 100 ? "none" : "100%";
    });
  }

  function addPdfPageImage(sheet, jobId, side, pNum) {
    const img = document.createElement("img");
    img.className = "pdf-page-img";
    img.loading = pNum <= 2 ? "eager" : "lazy";
    img.alt = `${side} page ${pNum}`;
    img.src = `/v1/translate/document/${encodeURIComponent(jobId)}/page/${side}/${pNum}`;
    sheet.appendChild(img);
    return img;
  }

  function addPdfPageBoxes(sheet, side, boxes) {
    (boxes || []).forEach((b) => {
      const rect = side === "original" ? b.orig : b.trans;
      if (!rect || rect.length < 4) return;
      const box = document.createElement("div");
      box.className = "pdf-overlay-box";
      box.dataset.segId = String(b.index);
      box.style.left = `${(rect[0] * 100).toFixed(2)}%`;
      box.style.top = `${(rect[1] * 100).toFixed(2)}%`;
      box.style.width = `${(rect[2] * 100).toFixed(2)}%`;
      box.style.height = `${(rect[3] * 100).toFixed(2)}%`;
      sheet.appendChild(box);
    });
  }

  // Khi có `waiting`, trang dịch lúc đầu để trống rồi `showTranslatedPage` điền vào.
  function renderPdfVisualComparison(jobId, pdfPages, waiting = false) {
    el.cmpLeftViewport.innerHTML = "";
    el.cmpRightViewport.innerHTML = "";

    pdfPages.forEach((pg) => {
      const pNum = pg.page_number;
      ["original", "translated"].forEach((side) => {
        const sheet = document.createElement("div");
        sheet.className = "pdf-page-sheet";
        sheet.dataset.page = String(pNum);
        // Trang dịch có thể dài hơn trang gốc
        const height = side === "original" ? pg.original_height || pg.height : pg.height;
        sheet.style.aspectRatio = `${pg.width} / ${height}`;
        sheet.style.width = `${state.pdfZoom}%`;

        const badge = document.createElement("span");
        badge.className = "pdf-page-label";
        badge.textContent = `Trang ${pNum}/${pdfPages.length}`;
        sheet.appendChild(badge);

        if (waiting && side === "translated") {
          const wait = document.createElement("div");
          wait.className = "pdf-page-wait";
          sheet.appendChild(wait);
        } else {
          addPdfPageImage(sheet, jobId, side, pNum);
          addPdfPageBoxes(sheet, side, pg.boxes);
        }

        if (side === "original") {
          el.cmpLeftViewport.appendChild(sheet);
        } else {
          el.cmpRightViewport.appendChild(sheet);
        }
      });
    });
  }

  function showTranslatedPage(jobId, page) {
    const find = (viewport) =>
      viewport.querySelector(`.pdf-page-sheet[data-page="${Number(page.page_number)}"]`);
    const right = find(el.cmpRightViewport);
    const left = find(el.cmpLeftViewport);
    const draft = right && right.querySelector(".pdf-page-wait, .pdf-page-draft");
    if (!draft || right.dataset.done) return; // Đã hiện rồi
    right.dataset.done = "1";
    right.style.aspectRatio = `${page.width} / ${page.height}`;
    const img = addPdfPageImage(right, jobId, "translated", page.page_number);
    if (draft.classList.contains("pdf-page-draft")) {
      // Giữ các khối đã dịch trên màn hình cho đến khi trang hoàn chỉnh tải xong
      img.addEventListener("load", () => draft.remove());
    } else {
      draft.remove();
    }
    addPdfPageBoxes(right, "translated", page.boxes);
    if (left) addPdfPageBoxes(left, "original", page.boxes);
  }

  function placeOnPage(node, rect) {
    ["left", "top", "width", "height"].forEach((side, i) => {
      node.style[side] = `${(rect[i] * 100).toFixed(2)}%`;
    });
  }

  // Chữ giữ nguyên cỡ: khối nào dài thêm thì các khối bên dưới nó dời xuống.
  function pushDraftBlocksDown(draft) {
    const pageHeight = draft.clientHeight;
    if (!pageHeight) return;
    const placed = [];
    Array.from(draft.children)
      .map((node) => ({
        node,
        rect: JSON.parse(node.dataset.rect),
        cover: JSON.parse(node.dataset.cover),
      }))
      .sort((a, b) => a.rect[1] - b.rect[1])
      .forEach(({ node, rect, cover }) => {
        const [left, top, width] = rect;
        let y = top * pageHeight;
        placed.forEach((above) => {
          const sameColumn = above.left < left + width && left < above.left + above.width;
          // Giữ khoảng cách đoạn như bản gốc
          const gap = Math.max(0, cover[1] - above.end) * pageHeight;
          if (sameColumn && above.top < top) y = Math.max(y, above.bottom + gap);
        });
        node.style.top = `${((y / pageHeight) * 100).toFixed(2)}%`;
        const range = document.createRange();
        range.selectNodeContents(node);
        const textHeight = range.getBoundingClientRect().height;
        placed.push({ left, top, width, end: cover[1] + cover[3], bottom: y + textHeight });
      });
  }

  // Đặt các khối đã dịch lên trang trống cho đến khi trang hoàn chỉnh thay vào.
  function showTranslatedBlocks(blocks) {
    blocks.forEach((block) => {
      const pNum = Number(block.page_number);
      const sheet = el.cmpRightViewport.querySelector(`.pdf-page-sheet[data-page="${pNum}"]`);
      if (!sheet || sheet.dataset.done) return;
      let draft = sheet.querySelector(".pdf-page-draft");
      if (!draft) {
        const wait = sheet.querySelector(".pdf-page-wait");
        if (wait) wait.remove();
        draft = document.createElement("div");
        draft.className = "pdf-page-draft";
        sheet.appendChild(draft);
      }
      const key = block.cover.join(",");
      draft.querySelectorAll("[data-block]").forEach((old) => {
        if (old.dataset.block === key) old.remove(); // Bản dịch đã được sửa lại
      });

      const text = document.createElement("div");
      text.className = "pdf-draft-text";
      text.dir = "auto"; // tiếng Ả Rập, Do Thái viết từ phải sang trái
      text.dataset.block = key;
      (block.pieces || [[block.text, false]]).forEach(([words, isBold]) => {
        const piece = document.createElement(isBold ? "b" : "span");
        piece.textContent = words;
        text.appendChild(piece);
      });
      text.style.fontWeight = block.bold ? "700" : "400";
      text.style.fontStyle = block.italic ? "italic" : "normal";
      text.style.textAlign = block.align || "left";
      text.style.textIndent = `${(block.indent || 0) * 100}cqw`;
      text.style.paddingInlineStart = `${Math.max(0, -(block.indent || 0)) * 100}cqw`;
      text.style.textDecoration = block.underlined ? "underline" : "none";
      placeOnPage(text, block.rect);
      text.style.minHeight = text.style.height;
      text.style.height = "auto";
      text.dataset.rect = JSON.stringify(block.rect);
      text.dataset.cover = JSON.stringify(block.cover);
      draft.appendChild(text);

      // `cqw` tính theo chiều rộng trang, nên chữ giữ đúng tỉ lệ khi phóng to
      text.style.fontSize = `${block.font_size * 100}cqw`;
      pushDraftBlocksDown(draft);
    });
    labelWaitingPages("Đang dịch trang này...", "Chờ dịch");
  }

  function labelWaitingPages(currentText, laterText) {
    // Trang đang dịch có thể đã hiện những khối đầu tiên
    const hasDraft = el.cmpRightViewport.querySelector(
      ".pdf-page-sheet:not([data-done]) .pdf-page-draft"
    );
    el.cmpRightViewport.querySelectorAll(".pdf-page-wait").forEach((wait, idx) => {
      const isCurrent = idx === 0 && !hasDraft;
      wait.classList.toggle("is-current", isCurrent && currentText !== laterText);
      wait.textContent = isCurrent ? currentText : laterText;
    });
  }

  function buildDocxParagraphHtml(block, sideKey) {
    const htmlBody = block[sideKey] || "";
    const segAttr = block.seg_id ? ` data-seg-id="${block.seg_id}"` : "";
    const alignStyle = block.align && block.align !== "left" ? ` style="text-align:${block.align}"` : "";
    if (block.tag === "h1" || block.tag === "h2" || block.tag === "h3") {
      return `<${block.tag} dir="auto" class="docx-block"${segAttr}${alignStyle}>${htmlBody}</${block.tag}>`;
    }
    if (block.tag === "li") {
      return `<div dir="auto" class="docx-block docx-li"${segAttr}${alignStyle}>${htmlBody}</div>`;
    }
    return `<p dir="auto" class="docx-block"${segAttr}${alignStyle}>${htmlBody}</p>`;
  }

  function buildDocxTableHtml(tableItem, sideKey) {
    const colWidths = Array.isArray(tableItem.col_widths) ? tableItem.col_widths : [];
    const colgroupHtml = colWidths.length
      ? `<colgroup>${colWidths
          .map((w) => `<col style="width:${Number(w).toFixed(2)}%" />`)
          .join("")}</colgroup>`
      : "";

    const rowsHtml = (tableItem.rows || [])
      .map((row) => {
        const cellsHtml = row
          .map((cell) => {
            const colspanAttr = cell.colspan > 1 ? ` colspan="${Number(cell.colspan)}"` : "";
            const rowspanAttr = cell.rowspan > 1 ? ` rowspan="${Number(cell.rowspan)}"` : "";
            const segAttr = cell.seg_id ? ` data-seg-id="${cell.seg_id}"` : "";

            const styles = [];
            if (typeof cell.width_pct === "number" && cell.width_pct > 0) {
              styles.push(`width:${cell.width_pct.toFixed(2)}%`);
            }
            if (typeof cell.bg_hex === "string" && /^#[0-9a-fA-F]{6}$/.test(cell.bg_hex)) {
              styles.push(`background-color:${cell.bg_hex}`);
            }
            const styleAttr = styles.length ? ` style="${styles.join(";")}"` : "";

            const inner = (cell.blocks || [])
              .map((b) =>
                b.type === "table"
                  ? buildDocxTableHtml(b, sideKey)
                  : buildDocxParagraphHtml(b, sideKey)
              )
              .join("");
            return `<td class="docx-cell"${colspanAttr}${rowspanAttr}${segAttr}${styleAttr}>${inner}</td>`;
          })
          .join("");
        return `<tr>${cellsHtml}</tr>`;
      })
      .join("");
    return `<table class="docx-table">${colgroupHtml}<tbody>${rowsHtml}</tbody></table>`;
  }

  function buildDocxSidePaper(layout, sideKey) {
    const headers = [];
    const body = [];
    const footers = [];

    layout.forEach((item) => {
      if (item.type === "paragraph") {
        const rendered = buildDocxParagraphHtml(item, sideKey);
        if (item.section === "header") headers.push(rendered);
        else if (item.section === "footer") footers.push(rendered);
        else body.push(rendered);
      } else if (item.type === "table") {
        body.push(buildDocxTableHtml(item, sideKey));
      }
    });

    const headerHtml = headers.length ? `<div class="docx-header-zone">${headers.join("")}</div>` : "";
    const footerHtml = footers.length ? `<div class="docx-footer-zone">${footers.join("")}</div>` : "";
    return `<div class="docx-paper">${headerHtml}${body.join("")}${footerHtml}</div>`;
  }

  function renderDocxVisualComparison(layout) {
    el.cmpLeftViewport.innerHTML = buildDocxSidePaper(layout, "source_html");
    el.cmpRightViewport.innerHTML = buildDocxSidePaper(layout, "translated_html");
  }

  async function fetchTranslatedFile(url) {
    const res = await fetch(url);
    if (!res.ok) {
      throw new Error(
        res.status === 404
          ? "File đã hết hạn hoặc máy chủ vừa khởi động lại. Vui lòng dịch lại tài liệu."
          : `Máy chủ trả về lỗi HTTP ${res.status}.`
      );
    }
    return res.blob();
  }

  // Tải file về ngay khi xong để vẫn lưu được sau khi máy chủ xóa tiến trình.
  function prepareDocDownload(link, url, filename) {
    link.href = url;
    link.setAttribute("download", filename);
    const entry = { url, filename, blob: null, pending: null };
    entry.pending = fetchTranslatedFile(url)
      .then((blob) => { entry.blob = blob; })
      .catch(() => { /* bấm nút tải thì thử lại */ });
    return entry;
  }

  async function downloadTranslatedFile(event, entry) {
    event.preventDefault();
    if (!entry) return;
    try {
      await entry.pending;
      if (!entry.blob) entry.blob = await fetchTranslatedFile(entry.url);
      const objectUrl = URL.createObjectURL(entry.blob);
      const link = document.createElement("a");
      link.href = objectUrl;
      link.download = entry.filename;
      document.body.appendChild(link);
      link.click();
      link.remove();
      setTimeout(() => URL.revokeObjectURL(objectUrl), 60000);
    } catch (err) {
      addAlert(
        "error",
        `<strong>Không tải được file:</strong> ${escapeHtml(err.message || String(err))}`,
        el.cmpAlertStack
      );
    }
  }

  // Mở phần đối chiếu ngay; phần nào dịch xong thì điền vào phần đó.
  function openLiveComparison(jobId, layout) {
    if (state.liveJobId === jobId) return; // Vừa kết nối lại
    state.liveJobId = jobId;
    const isPdf = Array.isArray(layout.pdf_pages);
    state.docType = isPdf ? "pdf" : "docx";
    state.pdfZoom = 100;
    el.cmpZoomLabel.textContent = "100%";

    el.docUploadCard.classList.add("hidden");
    el.docCompareView.classList.remove("hidden");
    el.cmpVisualPanes.classList.remove("hidden");
    el.cmpProgressBox.classList.remove("hidden");
    el.cmpZoomGroup.classList.toggle("hidden", !isPdf);
    // Chưa có gì để tải về cho đến khi cả file xong
    el.docDownloadLink.classList.add("hidden");
    el.docWordLink.classList.add("hidden");
    el.cmpNewFileBtn.classList.add("hidden");

    const tgtName = LANG_NAMES[getTargetLang()] || getTargetLang();
    el.cmpExtBadge.textContent = isPdf ? "PDF" : "DOCX";
    el.cmpExtBadge.className = `ext-pill ${state.docType}`;
    el.cmpOrigName.textContent = state.selectedFile ? state.selectedFile.name : "";
    el.cmpOutName.textContent = tgtName;
    // Chế độ public vẫn có thể bị khóa vào máy chủ nội bộ, đến cuối mới biết chắc
    el.cmpModeBadge.textContent = "Nội bộ";
    el.cmpModeBadge.className = "meta-chip private" + (isInternalMode() ? "" : " hidden");
    el.cmpMetaSub.textContent = "";
    el.cmpLeftTitle.textContent = "Bản gốc";
    el.cmpRightTitle.textContent = `Bản dịch (${tgtName})`;
    el.cmpPageCountHint.textContent = isPdf ? `${layout.pdf_pages.length} trang` : "";
    el.cmpAlertStack.innerHTML = "";

    if (isPdf) {
      renderPdfVisualComparison(jobId, layout.pdf_pages, true);
      labelWaitingPages("Đang dịch trang này...", "Chờ dịch");
    } else {
      renderDocxVisualComparison(layout.docx_layout || []);
      el.cmpRightViewport
        .querySelectorAll(".docx-block[data-seg-id]")
        .forEach((node) => node.classList.add("seg-waiting"));
    }
    el.cmpLeftViewport.scrollTop = 0;
    el.cmpRightViewport.scrollTop = 0;
  }

  function showTranslatedSegments(items) {
    items.forEach((item) => {
      const node = el.cmpRightViewport.querySelector(
        `.docx-block[data-seg-id="${Number(item.index)}"]`
      );
      if (!node) return;
      node.innerHTML = item.html;
      node.classList.remove("seg-waiting");
    });
  }

  async function openDocumentComparison(job) {
    // Các trang đã hiện sẵn: chỉ còn thiếu tiêu đề, nút tải và thông báo
    const isLive = state.liveJobId === job.job_id;
    const res = await fetch(`/v1/translate/document/${encodeURIComponent(job.job_id)}/comparison`);
    if (!res.ok) {
      throw new Error(`Không tải được dữ liệu đối chiếu (HTTP ${res.status})`);
    }
    const cmp = await res.json();
    state.docType = cmp.doc_type;
    if (!isLive) {
      state.pdfZoom = 100;
      el.cmpZoomLabel.textContent = "100%";
    }
    el.cmpProgressBox.classList.add("hidden");
    el.docDownloadLink.classList.remove("hidden");
    el.cmpNewFileBtn.classList.remove("hidden");

    // Cập nhật thanh tiêu đề (KHÔNG tự tải file về!)
    el.docUploadCard.classList.add("hidden");
    el.docCompareView.classList.remove("hidden");
    el.cmpVisualPanes.classList.remove("hidden");
    el.cmpZoomGroup.classList.toggle("hidden", cmp.doc_type !== "pdf");

    const ext = cmp.doc_type === "pdf" ? "pdf" : "docx";
    el.cmpExtBadge.textContent = ext.toUpperCase();
    el.cmpExtBadge.className = `ext-pill ${ext}`;
    el.cmpOrigName.textContent = cmp.original_filename;
    el.cmpOutName.textContent = cmp.output_filename;

    const isPriv = job.privacy_level === "private";
    const activeDocModel = job.model_used || cmp.model_used || "";
    const docModelSuffix = isPriv && activeDocModel ? ` • ${formatModelLabel(activeDocModel)}` : "";
    el.cmpModeBadge.textContent = isPriv ? `Nội bộ${docModelSuffix}` : "Công khai";
    el.cmpModeBadge.className = "meta-chip " + (isPriv ? "private" : "");

    const srcName = LANG_NAMES[job.detected_lang] || job.detected_lang || "Gốc";
    const tgtName = LANG_NAMES[job.target_lang] || job.target_lang || "Đích";
    const segCount = (cmp.items || []).length;
    const timeSec = ((job.latency_ms || 0) / 1000).toFixed(1);
    const pagePart = cmp.page_count ? `${cmp.page_count} trang • ` : "";
    el.cmpMetaSub.textContent = `${srcName} → ${tgtName} • ${pagePart}${segCount} khối văn bản • ${timeSec}s${job.academic ? " • Văn phong học thuật" : ""}`;

    el.cmpLeftTitle.textContent = `Bản gốc (${srcName})`;
    el.cmpRightTitle.textContent = `Bản dịch (${tgtName})`;
    el.cmpPageCountHint.textContent = cmp.page_count ? `${cmp.page_count} trang` : `${segCount} đoạn`;

    const outName = cmp.output_filename || "translated";
    const downloadUrl = `/v1/translate/document/${encodeURIComponent(job.job_id)}/download`;
    state.docDownload = prepareDocDownload(el.docDownloadLink, downloadUrl, outName);
    const isPdf = cmp.doc_type === "pdf";
    el.docWordLink.classList.toggle("hidden", !isPdf);
    state.docWord = isPdf
      ? prepareDocDownload(
          el.docWordLink,
          `${downloadUrl}?format=word`,
          outName.replace(/\.pdf$/i, "") + ".word.docx"
        )
      : null;

    // Thông báo (chọn nhầm ngôn ngữ / dữ liệu cá nhân / dự phòng)
    el.cmpAlertStack.innerHTML = "";
    renderMismatchAlert(job, el.cmpAlertStack, runDocumentTranslation);
    if (isPriv && state.lastDocRequestedInternalModel) {
      maybeAddInternalModelFallbackNotice(
        state.lastDocRequestedInternalModel,
        activeDocModel,
        el.cmpAlertStack
      );
    }
    if (job.pii_detected) {
      const types = (job.pii_types || []).join(", ");
      addAlert(
        "private",
        `<strong>Phát hiện dữ liệu nhạy cảm (${escapeHtml(types || "PII")}):</strong> ` +
          `Toàn bộ tài liệu đã được tự động dịch bằng máy chủ <strong>Nội bộ</strong>.`,
        el.cmpAlertStack
      );
    }

    if (cmp.doc_type === "pdf") {
      if (isLive) {
        (cmp.pdf_pages || []).forEach((page) => showTranslatedPage(job.job_id, page));
      } else {
        renderPdfVisualComparison(job.job_id, cmp.pdf_pages || []);
      }
    } else if (isLive) {
      const top = el.cmpRightViewport.scrollTop;
      renderDocxVisualComparison(cmp.docx_layout || []);
      el.cmpRightViewport.scrollTop = top;
      el.cmpLeftViewport.scrollTop = top;
    } else {
      renderDocxVisualComparison(cmp.docx_layout || []);
    }
  }

  // --- Tải tài liệu lên và dịch trực tiếp ---
  function clearDocPolling() {
    if (state.pollTimer) {
      clearTimeout(state.pollTimer);
      state.pollTimer = null;
    }
    if (state.docStream) {
      state.docStream.close();
      state.docStream = null;
    }
  }

  function closeLiveComparison() {
    state.liveJobId = null;
    el.cmpProgressBox.classList.add("hidden");
    el.docDownloadLink.classList.remove("hidden");
    el.cmpNewFileBtn.classList.remove("hidden");
    el.docCompareView.classList.add("hidden");
    el.docUploadCard.classList.remove("hidden");
  }

  function setDocBusy(busy) {
    state.isDocTranslating = busy;
    el.docTranslateBtn.disabled = busy;
    el.docRemoveBtn.disabled = busy;
    el.docCancelBtn.classList.toggle("hidden", !busy);
    const tgtName = LANG_NAMES[getTargetLang()] || getTargetLang();
    el.docTranslateBtnLabel.textContent = busy
      ? "Đang dịch tài liệu..."
      : isInternalMode()
      ? `Dịch Nội bộ tài liệu sang ${tgtName}`
      : `Dịch tài liệu sang ${tgtName}`;
  }

  function selectDocumentFile(file) {
    if (!file) return;
    const ext = (file.name.split(".").pop() || "").toLowerCase();
    el.docCompareView.classList.add("hidden");
    el.docUploadCard.classList.remove("hidden");
    el.docAlertStack.innerHTML = "";

    if (!["pdf", "docx", "doc"].includes(ext)) {
      el.docDropzone.classList.add("hidden");
      el.docActiveView.classList.remove("hidden");
      el.docFileName.textContent = file.name;
      el.docFileMeta.textContent = formatBytes(file.size);
      el.docTranslateBtn.disabled = true;
      addAlert("error", "Chỉ hỗ trợ định dạng file <strong>.pdf</strong>, <strong>.docx</strong> hoặc <strong>.doc</strong>.", el.docAlertStack);
      return;
    }

    state.selectedFile = file;
    el.docTranslateBtn.disabled = false;
    el.docDropzone.classList.add("hidden");
    el.docActiveView.classList.remove("hidden");
    el.docProgressBox.classList.add("hidden");

    el.docExtBadge.textContent = ext.toUpperCase();
    el.docExtBadge.className = `ext-pill ${ext}`;
    el.docFileName.textContent = file.name;
    el.docFileMeta.textContent = formatBytes(file.size);
    syncLabels();
  }

  function resetDocumentSelection() {
    clearDocPolling();
    closeLiveComparison();
    state.selectedFile = null;
    state.activeJobId = null;
    state.docDownload = null;
    state.docWord = null;
    el.docFileInput.value = "";
    el.docAlertStack.innerHTML = "";
    el.cmpAlertStack.innerHTML = "";
    el.cmpLeftViewport.innerHTML = "";
    el.cmpRightViewport.innerHTML = "";
    el.docCompareView.classList.add("hidden");
    el.docUploadCard.classList.remove("hidden");
    el.docProgressBox.classList.add("hidden");
    el.docActiveView.classList.add("hidden");
    el.docDropzone.classList.remove("hidden");
    setDocBusy(false);
  }

  function updateDocProgressUI(job) {
    const pct = Math.max(0, Math.min(100, job.progress_percent || 0));
    el.docProgressPct.textContent = `${pct}%`;
    el.docProgressFill.style.width = `${pct}%`;

    if (job.status === "extracting") {
      el.docProgressLabel.textContent = "Đang phân tích cấu trúc & bố cục tài liệu...";
    } else if (job.status === "translating") {
      if (job.page_count > 0) {
        el.docProgressLabel.textContent = `Đã dịch ${job.pages_done}/${job.page_count} trang (${job.done_segments} khối văn bản) — phần nào dịch xong sẽ hiện ngay`;
      } else if (job.total_segments > 0) {
        el.docProgressLabel.textContent = `Đang dịch các khối văn bản (${job.done_segments}/${job.total_segments})...`;
      } else {
        el.docProgressLabel.textContent = "Đang dịch nội dung tài liệu...";
      }
    } else if (job.status === "rebuilding") {
      el.docProgressLabel.textContent = "Đang dựng lại file giữ nguyên định dạng...";
    } else if (job.status === "completed") {
      el.docProgressLabel.textContent = "Đang mở giao diện đối chiếu...";
    }
    el.cmpProgressPct.textContent = el.docProgressPct.textContent;
    el.cmpProgressFill.style.width = el.docProgressFill.style.width;
    el.cmpProgressLabel.textContent = el.docProgressLabel.textContent;
  }

  function showDocFailure(jobId, messageHtml) {
    clearDocPolling();
    setDocBusy(false);
    el.docProgressBox.classList.add("hidden");
    const hasFinishedParts =
      state.liveJobId === jobId &&
      el.cmpRightViewport.querySelector('.pdf-page-img, .pdf-draft-text, .docx-block[data-seg-id]:not(.seg-waiting)');
    if (!hasFinishedParts) {
      closeLiveComparison();
      addAlert("error", messageHtml, el.docAlertStack);
      return;
    }
    // Giữ lại phần đã dịch trên màn hình
    el.cmpProgressBox.classList.add("hidden");
    el.cmpNewFileBtn.classList.remove("hidden");
    labelWaitingPages("Chưa dịch", "Chưa dịch");
    addAlert("error", `${messageHtml} Các phần đã dịch xong vẫn được giữ lại bên dưới.`, el.cmpAlertStack);
  }

  // Cập nhật màn hình theo trạng thái tiến trình. Trả về true khi tiến trình đã kết thúc.
  async function applyDocJobStatus(job) {
    updateDocProgressUI(job);
    if (job.status === "completed") {
      clearDocPolling();
      setDocBusy(false);
      el.docProgressBox.classList.add("hidden");
      await openDocumentComparison(job);
      return true;
    }
    if (job.status === "failed") {
      showDocFailure(
        job.job_id,
        `<strong>Không thể dịch tài liệu:</strong> ${escapeHtml(job.error || "Lỗi không xác định.")}`
      );
      return true;
    }
    if (job.status === "cancelled") {
      clearDocPolling();
      setDocBusy(false);
      el.docProgressBox.classList.add("hidden");
      closeLiveComparison();
      addAlert("warn", "Đã hủy dịch tài liệu.", el.docAlertStack);
      return true;
    }
    return false;
  }

  // Server-Sent Events: trang nào xong thì hiện ngay, không đợi cả file.
  function watchDocumentJob(jobId) {
    if (!window.EventSource) {
      pollDocumentJob(jobId);
      return;
    }
    const stream = new EventSource(`/v1/translate/document/${encodeURIComponent(jobId)}/events`);
    state.docStream = stream;
    const on = (name, handler) =>
      stream.addEventListener(name, (event) => {
        if (state.activeJobId === jobId) handler(JSON.parse(event.data));
      });
    on("layout", (layout) => openLiveComparison(jobId, layout));
    on("page", (page) => {
      showTranslatedPage(jobId, page);
      labelWaitingPages("Đang dịch trang này...", "Chờ dịch");
    });
    on("blocks", (data) => showTranslatedBlocks(data.items || []));
    on("segments", (data) => showTranslatedSegments(data.items || []));
    on("status", (job) => {
      applyDocJobStatus(job).catch((err) =>
        showDocFailure(jobId, `<strong>Lỗi kết nối:</strong> ${escapeHtml(err.message || String(err))}`)
      );
    });
    stream.onerror = () => {
      // Trình duyệt tự kết nối lại; luồng bị đóng hẳn nghĩa là máy chủ đã từ chối
      if (stream.readyState === EventSource.CLOSED && state.docStream === stream) {
        state.docStream = null;
        pollDocumentJob(jobId);
      }
    };
  }

  async function pollDocumentJob(jobId) {
    if (state.activeJobId !== jobId) return;
    try {
      const res = await fetch(`/v1/translate/document/${encodeURIComponent(jobId)}`);
      if (!res.ok) {
        throw new Error(`Không kiểm tra được trạng thái (HTTP ${res.status})`);
      }
      const job = await res.json();
      if (await applyDocJobStatus(job)) return;
      state.pollTimer = setTimeout(() => pollDocumentJob(jobId), 450);
    } catch (err) {
      showDocFailure(jobId, `<strong>Lỗi kết nối:</strong> ${escapeHtml(err.message || String(err))}`);
    }
  }

  async function runDocumentTranslation() {
    if (!state.selectedFile || state.isDocTranslating) return;
    clearDocPolling();

    // Hiện thẻ tiến độ cho đến khi biết bố cục trang
    closeLiveComparison();
    el.docDropzone.classList.add("hidden");
    el.docActiveView.classList.remove("hidden");

    const opts = collectCommonOptions();
    state.lastDocRequestedInternalModel = opts.internal_model || "";
    const formData = new FormData();
    formData.append("file", state.selectedFile);
    formData.append("source_lang", opts.source_lang);
    formData.append("target_lang", opts.target_lang);
    formData.append("mode", opts.mode);
    formData.append("internal_model", opts.internal_model || "");
    formData.append("tone", opts.tone || "");
    formData.append("is_confidential", String(opts.is_confidential));
    formData.append("glossary_json", JSON.stringify(opts.glossary));
    formData.append("do_not_translate", opts.do_not_translate.join(","));

    el.docAlertStack.innerHTML = "";
    el.docProgressBox.classList.remove("hidden");
    el.docProgressPct.textContent = "5%";
    el.docProgressFill.style.width = "5%";
    el.docProgressLabel.textContent = "Đang tải lên và phân tích cấu trúc tài liệu...";
    setDocBusy(true);

    try {
      const res = await fetch("/v1/translate/document", {
        method: "POST",
        body: formData,
      });
      if (!res.ok) {
        let msg = `Lỗi HTTP ${res.status}`;
        try {
          const err = await res.json();
          msg = err.detail?.message || err.detail || msg;
        } catch {
          // bỏ qua
        }
        throw new Error(msg);
      }
      const job = await res.json();
      state.activeJobId = job.job_id;
      updateDocProgressUI(job);
      watchDocumentJob(job.job_id);
    } catch (err) {
      setDocBusy(false);
      el.docProgressBox.classList.add("hidden");
      addAlert("error", `<strong>Không thể dịch tài liệu:</strong> ${escapeHtml(err.message || String(err))}`, el.docAlertStack);
    }
  }

  async function cancelActiveDocumentJob() {
    const jobId = state.activeJobId;
    clearDocPolling();
    state.activeJobId = null;
    setDocBusy(false);
    el.docProgressBox.classList.add("hidden");
    closeLiveComparison();
    addAlert("warn", "Đã hủy dịch tài liệu.", el.docAlertStack);
    if (jobId) {
      try {
        await fetch(`/v1/translate/document/${encodeURIComponent(jobId)}`, { method: "DELETE" });
      } catch {
        // bỏ qua
      }
    }
  }

  // --- Cuộn đồng bộ hai bên trái và phải (luôn bật) ---
  function syncViewportScroll(sourceEl, targetEl) {
    if (state.isSyncingScroll) return;
    state.isSyncingScroll = true;
    const maxSrc = sourceEl.scrollHeight - sourceEl.clientHeight;
    const maxTgt = targetEl.scrollHeight - targetEl.clientHeight;
    if (maxSrc > 0 && maxTgt > 0) {
      const ratio = sourceEl.scrollTop / maxSrc;
      targetEl.scrollTop = ratio * maxTgt;
    }
    const maxSrcX = sourceEl.scrollWidth - sourceEl.clientWidth;
    const maxTgtX = targetEl.scrollWidth - targetEl.clientWidth;
    if (maxSrcX > 0 && maxTgtX > 0) {
      targetEl.scrollLeft = (sourceEl.scrollLeft / maxSrcX) * maxTgtX;
    }
    requestAnimationFrame(() => {
      state.isSyncingScroll = false;
    });
  }

  // --- Gắn sự kiện ---
  el.tabTextBtn.addEventListener("click", () => setActiveTab("text"));
  el.tabDocBtn.addEventListener("click", () => setActiveTab("doc"));

  el.sourceLangSelect.addEventListener("change", handleSourceChange);
  el.targetLangSelect.addEventListener("change", handleTargetChange);
  el.swapLangBtn.addEventListener("click", swapLanguages);

  el.internalModeCheck.addEventListener("change", syncInternalModeUI);
  if (el.internalModelSelect) {
    el.internalModelSelect.addEventListener("change", syncInternalModeUI);
  }

  async function loadInternalModelsFromServer() {
    if (!el.internalModelSelect) return;
    try {
      const res = await fetch("/v1/providers");
      if (!res.ok) return;
      const providers = await res.json();
      const internalProv = (providers || []).find((p) => p.name === "internal_llm");
      if (!internalProv || !Array.isArray(internalProv.available_models)) return;
      const models = internalProv.available_models.filter(Boolean);
      if (!models.length) return;
      el.internalModelSelect.innerHTML = models
        .map(
          (m, idx) =>
            `<option value="${escapeHtml(m)}"${idx === 0 ? " selected" : ""}>${escapeHtml(
              formatModelLabel(m)
            )}</option>`
        )
        .join("");
      syncInternalModeUI();
    } catch {
      // Giữ các tùy chọn mặc định
    }
  }

  el.tonePreset.addEventListener("change", () => {
    const isCustom = el.tonePreset.value === "custom";
    el.customToneRow.classList.toggle("hidden", !isCustom);
    if (isCustom) el.toneCustom.focus();
  });

  el.glossaryToggleBtn.addEventListener("click", () => {
    const willOpen = el.glossaryPanel.classList.contains("hidden");
    el.glossaryPanel.classList.toggle("hidden", !willOpen);
    el.glossaryToggleBtn.classList.toggle("active", willOpen);
  });

  el.addGlossaryRowBtn.addEventListener("click", () => addGlossaryRow());
  el.dntInput.addEventListener("input", updateGlossaryBadge);

  el.sourceText.addEventListener("input", updateCounters);
  el.sourceText.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
      e.preventDefault();
      if (!state.isTranslating) runTranslation();
    }
  });

  el.translateBtn.addEventListener("click", runTranslation);
  el.stopBtn.addEventListener("click", () => {
    if (state.abortController) state.abortController.abort();
  });

  el.clearBtn.addEventListener("click", () => {
    el.sourceText.value = "";
    updateCounters();
    renderOutputText("");
    clearAlerts();
    el.detectedChip.classList.add("hidden");
    el.providerBadge.classList.add("hidden");
    el.metaBar.classList.add("hidden");
    el.glossaryAppliedBar.classList.add("hidden");
    el.sourceText.focus();
  });

  el.pasteBtn.addEventListener("click", async () => {
    try {
      const clip = await navigator.clipboard.readText();
      el.sourceText.value = clip;
      updateCounters();
    } catch {
      el.sourceText.focus();
    }
  });

  el.copyBtn.addEventListener("click", async () => {
    if (!state.translatedText) return;
    try {
      await navigator.clipboard.writeText(state.translatedText);
      const prev = el.copyBtn.textContent;
      el.copyBtn.textContent = "Đã sao chép";
      setTimeout(() => (el.copyBtn.textContent = prev), 1500);
    } catch {
      // bỏ qua
    }
  });

  // Vùng thả tài liệu và nút điều khiển phần đối chiếu
  el.docDropzone.addEventListener("click", () => el.docFileInput.click());
  el.docDropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      el.docFileInput.click();
    }
  });
  el.docFileInput.addEventListener("change", () => {
    if (el.docFileInput.files && el.docFileInput.files[0]) {
      selectDocumentFile(el.docFileInput.files[0]);
    }
  });

  ["dragenter", "dragover"].forEach((evt) => {
    el.docDropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      e.stopPropagation();
      el.docDropzone.classList.add("dragover");
    });
  });
  ["dragleave", "drop"].forEach((evt) => {
    el.docDropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      e.stopPropagation();
      el.docDropzone.classList.remove("dragover");
    });
  });
  el.docDropzone.addEventListener("drop", (e) => {
    const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
    if (file) selectDocumentFile(file);
  });

  el.docRemoveBtn.addEventListener("click", resetDocumentSelection);
  el.docTranslateBtn.addEventListener("click", runDocumentTranslation);
  el.docCancelBtn.addEventListener("click", cancelActiveDocumentJob);
  el.cmpCancelBtn.addEventListener("click", cancelActiveDocumentJob);

  el.cmpZoomOutBtn.addEventListener("click", () => {
    state.pdfZoom = Math.max(60, state.pdfZoom - 20);
    applyPdfZoom();
  });
  el.cmpZoomInBtn.addEventListener("click", () => {
    state.pdfZoom = Math.min(180, state.pdfZoom + 20);
    applyPdfZoom();
  });
  el.docDownloadLink.addEventListener("click", (e) => downloadTranslatedFile(e, state.docDownload));
  el.docWordLink.addEventListener("click", (e) => downloadTranslatedFile(e, state.docWord));
  el.cmpNewFileBtn.addEventListener("click", () => {
    resetDocumentSelection();
    el.docFileInput.click();
  });

  el.cmpLeftViewport.addEventListener("scroll", () =>
    syncViewportScroll(el.cmpLeftViewport, el.cmpRightViewport)
  );
  el.cmpRightViewport.addEventListener("scroll", () =>
    syncViewportScroll(el.cmpRightViewport, el.cmpLeftViewport)
  );
  bindInteractiveSegHandlers(el.cmpLeftViewport);
  bindInteractiveSegHandlers(el.cmpRightViewport);

  el.themeBtn.addEventListener("click", () => {
    const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
    applyTheme(next);
  });

  el.historyBtn.addEventListener("click", () => {
    renderHistory();
    el.historyDrawer.classList.remove("hidden");
  });
  el.closeHistoryBtn.addEventListener("click", () => el.historyDrawer.classList.add("hidden"));
  el.clearHistoryBtn.addEventListener("click", () => {
    localStorage.removeItem(STORAGE_HISTORY_KEY);
    renderHistory();
  });

  // --- Khởi động ---
  initTheme();
  syncInternalModeUI();
  loadInternalModelsFromServer();
  addGlossaryRow();
  updateGlossaryBadge();
  updateCounters();
  renderHistory();
})();
