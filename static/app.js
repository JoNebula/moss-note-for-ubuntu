const $ = (selector) => document.querySelector(selector);
let localDefault = "q4";
const state = { notes: [], current: null, saveTimer: null, pollTimer: null, transcriptView: "edited" };
const colors = ["#17ad6d", "#e49a3d", "#6878df", "#db667a", "#2ca5b7", "#9c67c5"];

async function api(path, options = {}) {
  const response = await fetch(path, options);
  if (!response.ok) {
    let message = `요청 실패 (${response.status})`;
    try { message = (await response.json()).detail || message; } catch (_) {}
    throw new Error(message);
  }
  if (response.status === 204) return null;
  return response.json();
}

function toast(message, error = false) {
  const element = $("#toast");
  element.textContent = message;
  element.className = `toast show${error ? " error" : ""}`;
  clearTimeout(element.timer);
  element.timer = setTimeout(() => element.className = "toast", 2800);
}

function formatDate(value) {
  return new Intl.DateTimeFormat("ko-KR", { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" }).format(new Date(value));
}

function clock(seconds = 0) {
  const total = Math.max(0, Math.floor(seconds));
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = total % 60;
  return h ? `${String(h).padStart(2,"0")}:${String(m).padStart(2,"0")}:${String(s).padStart(2,"0")}` : `${String(m).padStart(2,"0")}:${String(s).padStart(2,"0")}`;
}

function statusText(status) {
  return { queued: "대기 중", processing: "전사 중", done: "완료", error: "오류" }[status] || status;
}

function escapeHtml(value = "") {
  const div = document.createElement("div");
  div.textContent = value;
  return div.innerHTML;
}

function renderList() {
  const query = $("#note-search").value.trim().toLowerCase();
  const notes = state.notes.filter(note => note.title.toLowerCase().includes(query));
  $("#note-count").textContent = state.notes.length;
  $("#note-list").innerHTML = notes.length ? notes.map(note => `
    <button class="note-item ${state.current?.id === note.id ? "active" : ""}" data-id="${note.id}">
      <b>${escapeHtml(note.title)}</b>
      <small><span>${formatDate(note.created_at)}</span><span class="note-status ${note.status}">${note.status === "processing" && note.progress ? "전사 중 " + note.progress.percent + "%" : statusText(note.status)}</span></small>
    </button>`).join("") : `<div class="empty-list">${query ? "검색 결과가 없습니다" : "첫 노트를 만들어 보세요"}</div>`;
  document.querySelectorAll(".note-item").forEach(button => button.addEventListener("click", () => openNote(button.dataset.id)));
}

async function loadNotes() {
  try {
    state.notes = await api("/api/notes");
    renderList();
  } catch (error) { toast(error.message, true); }
}

async function openNote(id, quiet = false) {
  try {
    const previousId = state.current?.id;
    const previousCorrection = state.current?.correction_status;
    state.current = await api(`/api/notes/${id}`);
    if (previousId !== id) {
      state.transcriptView = state.current.correction_status === "done" ? "corrected" : "edited";
    } else if (["queued", "processing"].includes(previousCorrection) && state.current.correction_status === "done") {
      state.transcriptView = "corrected";
    }
    $("#welcome").classList.add("hidden");
    $("#workspace").classList.remove("hidden");
    renderWorkspace();
    renderList();
    if (["queued", "processing"].includes(state.current.status) || ["queued", "processing"].includes(state.current.correction_status) || summaryBusy(state.current)) schedulePoll();
    else clearTimeout(state.pollTimer);
  } catch (error) { if (!quiet) toast(error.message, true); }
}

function renderWorkspace() {
  const note = state.current;
  $("#note-title").value = note.title;
  const chunkMeta = note.chunk_count > 1 ? ` · ${note.chunk_count}개 청크 자동 분할` : "";
  $("#note-meta").textContent = `${formatDate(note.created_at)} · ${note.original_filename}${chunkMeta}`;
  const pending = ["queued", "processing"].includes(note.status);
  $("#processing-card").classList.toggle("hidden", !pending && note.status !== "error");
  $("#editor").classList.toggle("hidden", note.status !== "done");
  $("#export-toggle").disabled = note.status !== "done";
  $("#delete-note").disabled = pending;

  $("#asr-meter").classList.add("hidden");
  $("#asr-percent").textContent = "";
  if (pending) {
    showProgress(note, note.progress || {status:note.status});
  } else if (note.status === "error") {
    $("#processing-title").textContent = "전사하지 못했습니다";
    $("#processing-copy").textContent = note.error || "vLLM 서버와 파일을 확인해 주세요.";
  } else if (note.status === "done") {
    renderEditor();
  }
}

function displayedSegments() {
  const note = state.current;
  if (["corrected", "diff"].includes(state.transcriptView) && note?.corrected_segments?.length) return note.corrected_segments;
  return note?.segments || [];
}

const aiModes = {
  codex: [["medium","Medium"],["low","Low"],["high","High"]],
  claude: [["sonnet","Sonnet"],["opus","Opus"],["haiku","Haiku"]],
  gemini: [["auto","자동"],["flash","3.5 Flash"],["pro","2.5 Pro"]]
};
const aiServices = {codex:"OpenAI", claude:"Anthropic", gemini:"Google"};

function showModes(mode) {
  const provider = $("#ai-model").value;
  const external = !!aiServices[provider];
  $("#ai-mode-label").classList.toggle("hidden", !external);
  $("#ai-mode-label span").textContent = provider === "codex" ? "추론 강도" : "모델 설정";
  $("#ai-mode").replaceChildren(...(aiModes[provider] || []).map(([id,name]) => new Option(name,id)));
  if (aiModes[provider]?.some(([id]) => id === mode)) $("#ai-mode").value = mode;
  $("#ai-disclosure").classList.toggle("external", external);
  $("#ai-disclosure").textContent = external ?
    `${aiServices[provider]}에 전사 텍스트·앞뒤 문맥·화자 ID·지정 용어를 전송합니다. 오디오는 전송하지 않습니다. 계정 사용량이 차감될 수 있습니다.` +
    (provider === "gemini" ? " 최초 사용 전 터미널에서 Gemini CLI에 로그인하세요." : "") :
    provider ? "로컬 · Basalt의 Qwen4 35B-A3B NVFP4를 사용합니다." : "Basalt를 설정하거나 외부 CLI를 직접 선택하세요.";
}
$("#ai-model").addEventListener("change", () => showModes());

function renderCorrection() {
  const note = state.current;
  const status = note.correction_status || "idle";
  const running = ["queued", "processing"].includes(status);
  const hasResult = note.corrected_segments?.length > 0;
  const summarizing = summaryBusy(note);
  const button = $("#start-correction");
  const copy = $("#correction-copy");
  const progress = $("#correction-progress");
  const chunks = $("#correction-chunks");
  const options = $("#ai-options");
  if (options.dataset.note !== note.id || (running && note.correction_provider && !options.disabled)) {
    if (options.dataset.note !== note.id) $("#auto-summary").checked = note.auto_action === "correct_summary";
    options.dataset.note = note.id;
    const saved = note.correction_provider;
    $("#ai-model").value = (running || status === "error") && saved && aiServices[saved] ? saved : localDefault;
    $("#ai-batch").value = note.correction_batch || 48;
    $("#ai-context").value = note.correction_context ?? 12;
    if (summarizing) $("#ai-model").value = note.summary_provider;
    showModes(summarizing ? note.summary_mode : note.correction_mode);
  }
  options.disabled = running || summarizing;
  button.disabled = running || summarizing;
  $("#delete-note").disabled = running || summarizing;
  $("#start-summary").disabled = running || summarizing;
  $("#start-summary").textContent = summarizing ? "요약 중…" : state.transcriptView === "edited" ? "편집본 요약" : "교정본 요약";
  renderSummary(note);
  progress.classList.toggle("hidden", !running);
  const totalChunks = note.correction_total_windows || 0;
  const completedChunks = note.correction_processed_windows || 0;
  chunks.classList.toggle("hidden", !totalChunks || (!["processing", "error"].includes(status) && status !== "done"));
  chunks.innerHTML = totalChunks ? Array.from({ length: totalChunks }, (_, index) => {
    const number = index + 1;
    const chunkStatus = number <= completedChunks ? "completed" : (status === "processing" && number === completedChunks + 1 ? "current" : "pending");
    const label = chunkStatus === "completed" ? "완료" : chunkStatus === "current" ? "처리 중" : "대기";
    return `<span class="${chunkStatus}" title="교정 청크 ${number}: ${label}">${number}</span>`;
  }).join("") : "";

  const live = note.correction_progress;
  const pct = status === "done" ? 100 : live?.percent ?? (totalChunks ? Math.min(99, Math.floor(100 * completedChunks / totalChunks)) : 0);
  $("#ai-percent").textContent = running || status === "done" ? `${pct}%` : "";
  $("#ai-times").classList.toggle("hidden", status !== "processing");
  progress.setAttribute("aria-valuenow", pct);
  progress.querySelector("i").style.width = `${pct}%`;
  if (status === "queued") {
    button.textContent = "대기 중";
    copy.textContent = "앞선 AI 교정 작업이 끝나면 자동으로 시작됩니다.";
  } else if (status === "processing") {
    button.textContent = "교정 중…";
    const stage = live?.phase === "merge" ? "교정본 저장 중" :
      live?.phase === "loading" ? live.detail || "Qwen4 준비 중" :
      live?.phase === "retry" ? "현재 구간 다시 시도 중" : "AI 교정 중";
    copy.textContent = `${stage} · ${completedChunks}/${totalChunks}구간 완료`;
    $("#ai-elapsed").textContent = live ? `경과 ${clock(live.elapsed)}` : "진행 상황 확인 중";
    $("#ai-eta").textContent = live?.phase === "merge" ? "곧 완료" :
      live?.remaining == null ? "남은 시간 계산 중" : `예상 남은 시간 ${clock(live.remaining)}`;
  } else if (status === "done") {
    button.textContent = "다시 교정";
    copy.textContent = `${note.correction_model || "Qwen4-35B-A3B-NVFP4"}가 ${note.correction_changes || 0}개 발화를 수정했습니다. 변경 비교에서 원문과 확인할 수 있습니다.`;
  } else if (status === "error") {
    button.textContent = "다시 시도";
    copy.textContent = `교정 실패: ${note.correction_error || "선택한 모델의 상태를 확인해 주세요."}`;
  } else {
    button.textContent = "AI 교정 시작";
    copy.textContent = "기술 용어와 오탈자를 교정하고 원본을 보존합니다.";
  }

  document.querySelectorAll("[data-transcript-view]").forEach(tab => {
    const requiresResult = tab.dataset.transcriptView !== "edited";
    tab.disabled = requiresResult && !hasResult;
    tab.classList.toggle("active", tab.dataset.transcriptView === state.transcriptView);
  });
}

function renderEditor() {
  const note = state.current;
  if (["corrected", "diff"].includes(state.transcriptView) && !note.corrected_segments?.length) state.transcriptView = "edited";
  const segments = displayedSegments();
  const source = note.correction_source_segments?.length ? note.correction_source_segments : note.segments;
  const sourceById = Object.fromEntries(source.map(segment => [segment.id, segment]));
  const speakers = [...new Set(note.segments.map(segment => segment.speaker))];
  const speakerIndex = Object.fromEntries(speakers.map((speaker, index) => [speaker, index]));
  const isDiff = state.transcriptView === "diff";
  const editable = !isDiff;
  renderCorrection();
  $("#media-player").src = `/api/notes/${note.id}/media`;
  $("#file-pill").textContent = note.original_filename;
  $("#duration-label").textContent = note.duration ? `· ${clock(note.duration)}` : "";
  const changed = segments.filter(segment => sourceById[segment.id]?.text !== segment.text).length;
  $("#segment-count").textContent = `${segments.length}개 구간 · ${speakers.length}명${isDiff ? ` · ${changed}개 변경` : ""}`;
  $("#chunk-notice").classList.toggle("hidden", note.chunk_count <= 1);
  $("#chunk-notice").textContent = note.chunk_count > 1
    ? `이 파일은 ${note.chunk_count}개로 자동 분할되었습니다. 경계 주변 음성을 다시 전사해 양쪽 화자 ID를 연결했습니다. 브리지 구간에서 말하지 않은 화자는 별도 ID로 남을 수 있습니다.`
    : "";
  $("#speaker-panel").innerHTML = speakers.map(speaker => `
    <label class="speaker-chip" style="--speaker-color:${colors[speakerIndex[speaker] % colors.length]}">
      <i></i><small>${speaker}</small><input data-speaker="${speaker}" value="${escapeHtml(note.speaker_names[speaker] || speaker)}" maxlength="30" />
    </label>`).join("");
  $("#segments").innerHTML = segments.map((segment, index) => {
    const original = sourceById[segment.id]?.text || "";
    const changed = original !== segment.text;
    return `
    <article class="segment${isDiff && changed ? " corrected-change" : ""}${isDiff && !changed ? " unchanged" : ""}" data-index="${index}" data-id="${segment.id}" data-start="${segment.start}" data-end="${segment.end}">
      <button class="time-button" data-seek="${segment.start}">${clock(segment.start)}</button>
      <div class="speaker-label"><i class="speaker-dot" style="--speaker-color:${colors[speakerIndex[segment.speaker] % colors.length]}"></i><span>${escapeHtml(note.speaker_names[segment.speaker] || segment.speaker)}</span></div>
      <div class="segment-text-wrap">
        <div class="segment-text" contenteditable="${editable}" spellcheck="true">${escapeHtml(segment.text)}</div>
        ${isDiff && changed ? `<div class="original-text"><b>교정 전</b>${escapeHtml(original)}</div>` : ""}
      </div>
    </article>`;
  }).join("");
  bindEditorEvents();
}

function bindEditorEvents() {
  document.querySelectorAll("[data-seek]").forEach(button => button.addEventListener("click", () => {
    $("#media-player").currentTime = Number(button.dataset.seek);
    $("#media-player").play();
  }));
  document.querySelectorAll(".segment-text").forEach(element => element.addEventListener("input", () => {
    if (state.transcriptView === "diff") return;
    const id = Number(element.closest(".segment").dataset.id);
    const field = state.transcriptView === "corrected" ? "corrected_segments" : "segments";
    const segment = state.current[field].find(item => Number(item.id) === id);
    if (!segment) return;
    segment.text = element.textContent.trim();
    queueSave({ [field]: state.current[field] });
  }));
  document.querySelectorAll("[data-speaker]").forEach(input => input.addEventListener("input", () => {
    state.current.speaker_names[input.dataset.speaker] = input.value.trim() || input.dataset.speaker;
    document.querySelectorAll(".segment").forEach((row, index) => {
      const speaker = state.current.segments[index].speaker;
      row.querySelector(".speaker-label span").textContent = state.current.speaker_names[speaker] || speaker;
    });
    queueSave({ speaker_names: state.current.speaker_names });
  }));
}

function queueSave(changes) {
  state.pendingChanges = { ...(state.pendingChanges || {}), ...changes };
  $("#save-state").textContent = "저장 중…";
  $("#save-state").classList.add("saving");
  clearTimeout(state.saveTimer);
  state.saveTimer = setTimeout(saveChanges, 650);
}

async function saveChanges() {
  if (!state.current || !state.pendingChanges) return;
  const changes = state.pendingChanges;
  state.pendingChanges = null;
  if ("title" in changes && !changes.title.trim()) {
    $("#note-title").value = state.current.title;
    delete changes.title;
  }
  if (!Object.keys(changes).length) {
    $("#save-state").textContent = "저장됨";
    $("#save-state").classList.remove("saving");
    return;
  }
  try {
    state.current = await api(`/api/notes/${state.current.id}`, { method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify(changes) });
    $("#save-state").textContent = "저장됨";
    $("#save-state").classList.remove("saving");
    await loadNotes();
  } catch (error) { toast(error.message, true); }
}

function showProgress(note, data) {
  const queued = data.status === "queued";
  const stage = {
    prepare: "음성 준비 중", loading: data.detail || "모델 준비 중",
    audio: "음성 전사 중", bridge: "구간별 화자 연결 중", merge: "전사 결과 정리 중"
  }[data.phase] || "전사 준비 중";
  const part = data.count > 1 && ["audio", "bridge"].includes(data.phase) ? ` · ${data.index}/${data.count} 구간` : "";
  $("#processing-title").textContent = queued ? "전사 순서를 기다리고 있어요" : stage + part;
  $("#processing-copy").textContent = queued ? "앞선 작업이 끝나면 자동으로 시작됩니다." :
    "화자 연결을 포함한 전체 진행률입니다. 창을 닫아도 전사는 계속됩니다.";
  $("#asr-meter").classList.toggle("hidden", queued);
  const pct = data.percent ?? 0;
  $("#asr-percent").textContent = queued ? "" : `${pct}%`;
  $(".asr-track").setAttribute("aria-valuenow", pct);
  $(".asr-track i").style.width = `${pct}%`;
  $("#asr-elapsed").textContent = `경과 ${clock(data.elapsed)}`;
  $("#asr-eta").textContent = data.phase === "merge" ? "곧 완료" :
    data.remaining == null ? "남은 시간 계산 중" : `예상 남은 시간 ${clock(data.remaining)}`;
  const item = state.notes.find(n => n.id === note.id);
  if (item) Object.assign(item, {status:data.status, progress:data});
  const label = document.querySelector(".note-item.active .note-status");
  if (label && !queued) label.textContent = `전사 중 ${pct}%`;
}

async function pollTranscription(id) {
  try {
    const data = await api(`/api/notes/${id}/progress`);
    if (state.current?.id !== id) return;
    if (!["processing","queued"].includes(data.status)) {
      await openNote(id, true);
      await loadNotes();
      if (data.status === "done") toast("전사가 완료되었습니다.");
      if (["processing","queued"].includes(state.current?.status)) schedulePoll();
      return;
    }
    Object.assign(state.current, {status:data.status, progress:data});
    showProgress(state.current, data);
  } catch (_) {
    if (state.current?.id !== id) return;
    $("#processing-copy").textContent = "진행 상황을 다시 확인하고 있습니다.";
  }
  if (state.current?.id === id) schedulePoll();
}

function schedulePoll() {
  clearTimeout(state.pollTimer);
  if (["processing","queued"].includes(state.current?.status)) {
    const id = state.current.id;
    state.pollTimer = setTimeout(() => pollTranscription(id), state.current.progress ? 1000 : 100);
    return;
  }
  const id = state.current?.id;
  if (summaryBusy(state.current)) {
    state.pollTimer = setTimeout(() => pollSummary(id), 1000);
    return;
  }
  state.pollTimer = setTimeout(() => pollCorrection(id), state.current?.correction_progress ? 1000 : 250);
}

async function pollCorrection(id) {
  if (state.current?.id !== id) return;
  try {
    const data = await api(`/api/notes/${id}/progress`);
    if (state.current?.id !== id) return;
    if (!["queued","processing"].includes(data.correction_status)) {
      await openNote(id, true);
      await loadNotes();
      if (state.current?.id === id && state.current.correction_status === "done") toast("AI 기술 용어 교정이 완료되었습니다.");
      if (state.current?.id === id && ["queued","processing"].includes(state.current.correction_status)) schedulePoll();
      return;
    }
    const live = data.correction_progress;
    Object.assign(state.current, {
      correction_status:data.correction_status, correction_progress:live,
      correction_total_windows:live?.total ?? data.correction_total_windows,
      correction_processed_windows:live?.done ?? data.correction_processed_windows
    });
    renderCorrection();
  } catch (_) {
    if (state.current?.id !== id) return;
    $("#correction-copy").textContent = "진행 상황을 다시 확인하고 있습니다.";
  }
  if (state.current?.id === id) schedulePoll();
}

function summaryBusy(note) {
  return ["queued","processing"].includes(note?.summary_status);
}

function renderSummary(note) {
  const busy = summaryBusy(note);
  const hasText = !!note.summary_text;
  $("#summary-box").classList.toggle("hidden", !busy && !hasText && !note.summary_error);
  $("#sum-label").textContent = hasText ? (busy || note.summary_error ? "이전 요약 · " : "") + note.summary_label : "";
  $("#sum-copy").classList.toggle("hidden", !hasText);
  $("#sum-download").classList.toggle("hidden", !hasText);
  $("#sum-state").textContent = busy ? (note.summary_status === "queued" ? "요약 대기 중" :
      note.summary_total ? `요약 중 · ${note.summary_done}/${note.summary_total}단계 완료` : "요약 모델 준비 중") :
      note.summary_error ? "요약 실패 · " + note.summary_error : "";
  const output = $("#sum-content");
  if (output.dataset.text === (note.summary_text || "")) return;
  output.dataset.text = note.summary_text || "";
  output.replaceChildren();
  for (const block of (note.summary_text || "").split(/\n\n+/).filter(Boolean)) {
    const [heading,...body] = block.split("\n");
    const section = document.createElement("section");
    const h = document.createElement("h4");
    h.textContent = heading;
    const paragraph = document.createElement("p");
    paragraph.textContent = body.join("\n");
    section.append(h,paragraph);
    output.append(section);
  }
}

async function pollSummary(id) {
  if (state.current?.id !== id) return;
  try {
    const data = await api(`/api/notes/${id}/progress`);
    if (state.current?.id !== id) return;
    if (!summaryBusy(data)) {
      const final = await api(`/api/notes/${id}`);
      if (state.current?.id !== id) return;
      for (const key of Object.keys(final)) if (key.startsWith("summary_")) state.current[key] = final[key];
      renderCorrection();
      if (final.summary_status === "done") toast("AI 요약이 완료되었습니다.");
      return;
    }
    Object.assign(state.current,{summary_status:data.summary_status,summary_done:data.summary_done,summary_total:data.summary_total});
    renderSummary(state.current);
  } catch (_) {
    if (state.current?.id !== id) return;
    $("#sum-state").textContent = "요약 상태를 다시 확인하고 있습니다.";
  }
  if (state.current?.id === id) schedulePoll();
}

$("#sum-copy").onclick = async () => {
  try { await navigator.clipboard.writeText(state.current.summary_text); toast("요약을 복사했습니다."); }
  catch (_) { toast("클립보드를 사용할 수 없습니다.", true); }
};
$("#sum-download").onclick = () => {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([state.current.summary_text],{type:"text/plain;charset=utf-8"}));
  link.download = state.current.title + " - 요약.txt";
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href),1000);
};

$("#start-summary").onclick = async () => {
  const model = $("#ai-model").value;
  if (!model) return toast("AI 모델을 선택하세요.", true);
  const service = aiServices[model];
  const source = state.transcriptView === "edited" ? "edited" : "corrected";
  if (service && !confirm(`${service}에 선택한 전사본의 텍스트와 화자 ID를 전송해 요약할까요? 오디오는 전송되지 않으며 계정 사용량이 차감될 수 있습니다.`)) return;
  const params = new URLSearchParams({model,mode:$("#ai-mode").value,source});
  const id = state.current.id;
  $("#start-summary").disabled = true;
  try {
    await saveChanges();
    const note = await api(`/api/notes/${id}/summary?${params}`, {method:"POST",headers:service ? {"X-Moss-External":model} : {}});
    if (state.current?.id !== id) return;
    state.current = note;
    renderCorrection();
    schedulePoll();
  } catch (error) { renderCorrection(); toast(error.message,true); }
};

$("#upload-model").innerHTML = $("#ai-model").innerHTML;
function uploadOptions() {
  const active = $("#upload-action").value !== "none";
  const provider = $("#upload-model").value;
  const service = active && aiServices[provider];
  $("#upload-ai").classList.toggle("hidden", !active);
  $("#upload-mode-label").classList.toggle("hidden", !service);
  $("#upload-mode").replaceChildren(...(aiModes[provider] || []).map(([id,label])=>new Option(label,id)));
  $("#upload-privacy").textContent = service ? `전사 내용과 화자 ID가 ${service}로 전송됩니다. 오디오는 이 컴퓨터에 남습니다.` : "음성과 전사 내용은 이 컴퓨터에서 처리됩니다.";
}
$("#upload-model").onchange = $("#upload-action").onchange = uploadOptions;
uploadOptions();

function openUpload() {
  $("#upload-dialog").showModal();
}

$("#open-upload").addEventListener("click", openUpload);
$("#welcome-upload").addEventListener("click", openUpload);
$("#close-upload").addEventListener("click", () => $("#upload-dialog").close());
$("#note-search").addEventListener("input", renderList);
$("#note-title").addEventListener("input", event => queueSave({ title: event.target.value }));
document.querySelectorAll("[data-transcript-view]").forEach(button => button.addEventListener("click", () => {
  if (button.disabled || !state.current) return;
  state.transcriptView = button.dataset.transcriptView;
  renderEditor();
}));
$("#start-correction").addEventListener("click", async () => {
  if (!state.current) return;
  try {
    const model = $("#ai-model").value;
    if (!model) return toast("AI 모델을 선택하세요.", true);
    const service = aiServices[model];
    const summarize = $("#auto-summary").checked;
    if (service && !window.confirm(`${service}의 CLI로 이 노트의 전사 내용과 지정 용어를 보내 ${summarize ? "교정하고 요약" : "교정"}할까요?\n오디오 파일은 전송되지 않습니다. 계정 사용량이 차감될 수 있습니다.`)) return;
    const params = new URLSearchParams({model,summarize,mode:$("#ai-mode").value,batch:$("#ai-batch").value,context:$("#ai-context").value});
    const id = state.current.id;
    $("#start-correction").disabled = true;
    await saveChanges();
    const queued = await api(`/api/notes/${id}/postprocess?${params}`, {method:"POST",headers:service ? {"X-Moss-External":model} : {}});
    if (state.current?.id !== id) return;
    state.current = queued;
    state.transcriptView = "edited";
    renderWorkspace();
    schedulePoll();
    toast("AI 교정 대기열에 추가했습니다.");
  } catch (error) { renderCorrection(); toast(error.message, true); }
});

$("#upload-form").addEventListener("submit", async event => {
  event.preventDefault();
  const button = event.target.querySelector("button[type=submit]");
  button.disabled = true;
  button.firstChild.textContent = "업로드 중… ";
  try {
    const provider = $("#upload-model").value;
    if (!provider && $("#upload-action").value !== "none") throw new Error("AI 모델을 선택하세요.");
    const service = $("#upload-action").value !== "none" && aiServices[provider];
    if (service && !confirm(`전사가 끝나면 ${service}에 전사 텍스트와 화자 ID를 보내 선택한 자동 작업을 실행합니다. 교정 시 지정 용어도 전송됩니다. 계정 사용량이 차감될 수 있습니다. 계속할까요?`)) return;
    const note = await api("/api/notes", { method: "POST", body: new FormData(event.target), headers:service ? {"X-Moss-External":provider} : {} });
    $("#upload-dialog").close();
    event.target.reset();
    uploadOptions();
    resetDropZone();
    await loadNotes();
    await openNote(note.id);
    toast("전사 대기열에 추가했습니다.");
  } catch (error) { toast(error.message, true); }
  finally { button.disabled = false; button.firstChild.textContent = "전사 시작하기 "; }
});

const dropZone = $("#drop-zone");
const fileInput = $("#audio-file");
function resetDropZone() {
  $("#drop-title").textContent = "음성 또는 영상 파일을 놓으세요";
  $("#drop-copy").textContent = "MP3, WAV, M4A, MP4 등 · 45분 초과 시 자동 분할 · 최대 5GB";
}
function showFile(file) {
  if (!file) return resetDropZone();
  $("#drop-title").textContent = file.name;
  $("#drop-copy").textContent = `${(file.size / 1024 / 1024).toFixed(1)} MB · 준비됨`;
}
fileInput.addEventListener("change", () => showFile(fileInput.files[0]));
["dragenter", "dragover"].forEach(name => dropZone.addEventListener(name, event => { event.preventDefault(); dropZone.classList.add("dragging"); }));
["dragleave", "drop"].forEach(name => dropZone.addEventListener(name, event => { event.preventDefault(); dropZone.classList.remove("dragging"); }));
dropZone.addEventListener("drop", event => {
  if (!event.dataTransfer.files.length) return;
  fileInput.files = event.dataTransfer.files;
  showFile(fileInput.files[0]);
});

$("#transcript-search").addEventListener("input", event => {
  const query = event.target.value.trim().toLowerCase();
  const segments = displayedSegments();
  document.querySelectorAll(".segment").forEach((row, index) => {
    const segment = segments[index];
    const speaker = state.current.speaker_names[segment.speaker] || segment.speaker;
    row.classList.toggle("filtered", query && !`${speaker} ${segment.text}`.toLowerCase().includes(query));
  });
});

$("#media-player").addEventListener("timeupdate", event => {
  const time = event.target.currentTime;
  document.querySelectorAll(".segment").forEach(row => row.classList.toggle("active", time >= Number(row.dataset.start) && time < Number(row.dataset.end)));
});

$("#export-toggle").addEventListener("click", () => $("#export-options").classList.toggle("open"));
document.querySelectorAll("[data-format]").forEach(button => button.addEventListener("click", () => {
  if (state.current) {
    const version = ["corrected", "diff"].includes(state.transcriptView) ? "corrected" : "edited";
    window.location.href = `/api/notes/${state.current.id}/export/${button.dataset.format}?version=${version}`;
  }
  $("#export-options").classList.remove("open");
}));

$("#delete-note").addEventListener("click", async () => {
  if (!state.current || !confirm(`'${state.current.title}' 노트와 원본 파일을 삭제할까요?`)) return;
  try {
    await api(`/api/notes/${state.current.id}`, { method: "DELETE" });
    state.current = null;
    $("#workspace").classList.add("hidden");
    $("#welcome").classList.remove("hidden");
    await loadNotes();
    toast("노트를 삭제했습니다.");
  } catch (error) { toast(error.message, true); }
});

async function checkHealth() {
  const element = $("#server-state");
  try {
    const health = await api("/api/health");
    const online = health.vllm.ok;
    const qwen = health.qwen?.ok;
    element.className = `server-state ${online ? "online" : "offline"}`;
    element.querySelector("b").textContent = health.local_state || (online ? "MOSS 준비됨" : "전사 모델 확인 중");
    localDefault = health.q4_enabled && qwen ? "q4" : "";
    for (const id of ["ai-model", "upload-model"]) {
      const select = document.getElementById(id);
      const q4 = select.querySelector('option[value="q4"]');
      q4.disabled = !health.q4_enabled || !qwen;
      q4.textContent = q4.disabled ? "Basalt Q4 · 설정 필요" : "Qwen4 · NVFP4 (Basalt)";
      // Never select an external service automatically.
      if (select.value === "q4" && q4.disabled || !select.value && !q4.disabled) {
        select.value = localDefault;
        if (id === "ai-model") showModes();
        else uploadOptions();
      }
    }
    const available = [health.q4_enabled && qwen && "Basalt Q4", ...health.cli_models].filter(Boolean);
    element.querySelector("small").textContent = available.join(" · ") || "전사 전용 · 요약 모델 미설치";
  } catch (_) {
    element.className = "server-state offline";
  }
}

loadNotes();
checkHealth();
setInterval(checkHealth, 10000);
