"use strict";

const liveRequests = new Map();
const livePolling = new Set();
const liveDrafts = new Map();
let liveRequestID = 0;
let modelChoices = [];
let modelChoicesWorkspace;
let modelChoicesLoaded = false;
let modelMenuOrigin = null;
let modelMenuThread = null;
const EFFORT_LABELS = {none: "关闭", low: "低", high: "高", max: "最高"};
const LIVE_ACTIVITY = {reasoning: "模型正在推理", answering: "正在生成回复", tool_arguments: "正在准备工具"};
const FINAL_TURNS = new Set(["completed", "failed", "cancelled"]);
const HOST_NETWORK_SETTINGS = new Set(["search-status", "search-save", "search-check", "search-import",
  "approval-review-status"]);

function runtimeID() {
  return Array.from(crypto.getRandomValues(new Uint8Array(16)), value => value.toString(16).padStart(2, "0")).join("");
}

function runtimeRequest(op, thread, fields = {}) {
  const workspace = thread ? workspaceFor(thread)?.path : fields.workspace;
  if (!workspace && op !== "models" && !op.startsWith("model-") && !op.startsWith("plugin-") &&
      !op.startsWith("skill-source") && !HOST_NETWORK_SETTINGS.has(op)) {
    return Promise.reject(new Error("请先打开工作区。"));
  }
  const id = ++liveRequestID;
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => {
      liveRequests.delete(id);
      reject(new Error("本机 Praxis 没有及时响应。"));
    }, ["mcp-login", "mcp-reconnect", "model-check", "plugin-install"].includes(op) ? 210000 : 30000);
    liveRequests.set(id, {resolve, reject, timer});
    bridge.postMessage({action: "runtime", request: {
      id, op, workspace, ...(thread ? {thread: thread.runtimeId, mode: thread.mode === "auto" ? "on-request" : "ask"} : {}),
      ...fields
    }});
  });
}

window.workbenchRuntimeMessage = function (line) {
  const packet = JSON.parse(line);
  if (packet.id) {
    const request = liveRequests.get(packet.id);
    if (!request) return;
    liveRequests.delete(packet.id);
    clearTimeout(request.timer);
    if (packet.error) request.reject(new Error(packet.error));
    else request.resolve(packet.result);
    return;
  }
  const thread = state.threads.find(entry => entry.runtimeId === packet.thread && workspaceFor(entry)?.path === packet.workspace);
  if (!thread) return;
  if (packet.event === "stream") acceptLiveStream(thread, packet);
  if (packet.event === "operation_error") {
    if (thread.modeReview) thread.mode = thread.modeReview.previous;
    thread.modeReview = null;
    thread.operationError = packet.message;
    thread.submission = null;
    if (thread === threadNow()) toast(packet.message);
  }
  if (packet.event === "settled") {
    thread.sending = false;
    thread.busy = false;
    thread.modeReview = null;
    if (thread === threadNow() && thread.temp && !thread.temp.responseSeq) {
      thread.temp = null;
      paint();
    }
    if (thread === threadNow()) renderLiveTelemetry(thread);
    void refreshLiveThread(thread);
  }
};

window.workbenchRuntimeStopped = function () {
  for (const {timer, reject} of liveRequests.values()) {
    clearTimeout(timer);
    reject(new Error("本机 Praxis 已断开。"));
  }
  liveRequests.clear();
  for (const thread of state.threads) {
    thread.sending = false;
    thread.busy = false;
    thread.temp = null;
  }
  renderLiveTelemetry(null);
  $("environment-state").textContent = "内核已断开";
  $("environment-label").hidden = true;
  $("window-state").querySelector(".window-divider").hidden = true;
  $("window-state").hidden = false;
};

function liveWindowState() {
  return {...state, threads: state.threads.map(thread => {
    const {events, turn, plan, review, diff, temp, cursor, hasOlder, busy, sending, loaded,
      operationError, artifact, modeReview, approvalSubmitting, ...ui} = thread;
    return {...ui, stage: "idle"};
  })};
}

function loadModelChoices() {
  const workspace = state.workspaces.find(item => item.id === state.workspace)?.path;
  if (modelChoicesLoaded && modelChoicesWorkspace === workspace) return;
  modelChoicesLoaded = true;
  modelChoicesWorkspace = workspace;
  modelChoices = [];
  if (threadNow()) updateLiveComposer(threadNow());
  void runtimeRequest("models", null, {workspace}).then(choices => {
    if (modelChoicesWorkspace !== workspace) return;
    modelChoices = choices;
    if (threadNow()) updateLiveComposer(threadNow());
  }).catch(error => {
    if (modelChoicesWorkspace !== workspace) return;
    modelChoicesLoaded = false;
    toast(error.message);
  });
}

function bootstrapLive() {
  STATUS.paused = "已暂停";
  $("window-state").hidden = true;
  $("preview-model-label").hidden = true;
  $("turn-settings").hidden = false;
  loadModelChoices();
  installModelPicker();
  installEffortSlider();
  installThreadMenu();
  installWorkbenchSettings();
  $("stop").textContent = "取消执行";
  $("earlier").innerHTML = icon("up") + "较早消息";
  $("earlier").insertAdjacentHTML("beforebegin", `<div id="live-progress" class="live-progress" hidden>
    <span id="live-progress-phase" class="live-progress-phase" role="status"></span>
    <span id="live-progress-tokens" class="live-progress-tokens mono"></span>
    <time id="live-progress-time" class="live-progress-time mono"></time>
  </div>`);
  document.querySelector(".scenario-label").hidden = true;
  document.querySelectorAll("[data-open-workspace]").forEach(button => { button.hidden = false; });
  for (const thread of state.threads) {
    thread.events = [];
    thread.review = [];
    thread.cursor = 0;
    thread.loaded = false;
    if (thread.trashedAt && thread.id === state.active) state.active = null;
  }
  setInterval(() => {
    const active = threadNow();
    renderLiveTelemetry(active);
    for (const thread of state.threads) {
      if (thread === active || thread.busy || thread.sending) void refreshLiveThread(thread);
    }
  }, 700);
  for (const workspace of state.workspaces) {
    void syncWorkspace(workspace).catch(error => {
      if (workspace.id === state.workspace) toast(error.message);
    });
  }
}

function showEmptyLive() {
  shownThread = null;
  renderSidebar();
  const workspace = state.workspaces.find(entry => entry.id === state.workspace);
  $("path").textContent = workspace?.title || "本机工作区";
  $("title").textContent = workspace ? "开始会话" : "打开本机工作区";
  $("status").textContent = "";
  $("branch").textContent = "";
  $("inspector").hidden = true;
  $("inspector-toggle").hidden = true;
  $("create").disabled = !workspace;
  $("earlier").hidden = true;
  $("jump").hidden = true;
  draft.disabled = true;
  $("mode").disabled = true;
  $("send").disabled = true;
  $("composer-note").textContent = workspace ? "" : "选择目录后即可发起任务。";
  timeline.innerHTML = workspace ?
    `<div class="empty"><button class="action primary" data-new-live>${icon("plus")} 新建任务</button></div>` :
    `<div class="empty"><button class="action primary" data-open-workspace>${icon("folder")} 选择工作区</button></div>`;
  updateTurnControls(null);
  renderDraftInputs(null);
  renderLiveTelemetry(null);
}

function newLiveThread(workspace, runtimeId) {
  return {...makeThread(workspace.id + "-" + runtimeId, workspace.id, "新会话", clock()),
    runtimeId, review: [], revision: 0, cursor: 0, loaded: false};
}
function createLiveThread() {
  const workspace = state.workspaces.find(entry => entry.id === state.workspace);
  if (!workspace) return;
  const thread = newLiveThread(workspace, runtimeID());
  const current = threadNow();
  thread.model = current?.model || state.modelChoice;
  thread.effort = current?.effort || state.effortChoice;
  thread.mode = current?.mode || state.modeChoice || "manual";
  thread.focus = "editor";
  state.threads.unshift(thread);
  changeThread(thread.id);
}

function switchLiveWorkspace(id) {
  if (id === state.workspace && threadNow()) return;
  const available = state.threads.filter(entry => entry.workspace === id && !entry.trashedAt);
  const target = available.find(entry => entry.id === state.lastThread?.[id]) || available[0];
  if (target) changeThread(target.id);
  else {
    if (threadNow()) captureEditor(threadNow());
    state.workspace = id;
    state.active = null;
    loadModelChoices();
    paint();
    save();
  }
}

async function syncWorkspace(workspace) {
  const data = await runtimeRequest("workspace", null, {workspace: workspace.path});
  workspace.path = data.path;
  workspace.title = data.name;
  workspace.directory = data.name;
  workspace.branch = data.branch;
  for (const id of data.threads.slice(0, 100)) {
    if (!state.threads.some(thread => thread.workspace === workspace.id && thread.runtimeId === id)) {
      const thread = newLiveThread(workspace, id);
      thread.title = "会话 " + id.slice(0, 8);
      state.threads.push(thread);
    }
  }
  paint();
  save();
}
window.workbenchWorkspaceChosen = async function (path) {
  let changed = true;
  try {
    const existing = state.workspaces.find(entry => entry.path === path);
    if (existing) {
      switchLiveWorkspace(existing.id);
      return;
    }
    const data = await runtimeRequest("workspace", null, {workspace: path});
    const canonical = state.workspaces.find(entry => entry.path === data.path);
    if (canonical) {
      switchWorkspace(canonical.id);
      return;
    }
    const workspace = {
      id: runtimeID(), path: data.path, title: data.name,
      directory: data.name, branch: data.branch, note: "本机工作区"
    };
    state.workspaces.push(workspace);
    if (!data.threads.length) {
      if (threadNow()) {
        captureEditor(threadNow());
        captureAnchor(threadNow());
      }
      state.workspace = workspace.id;
      createLiveThread();
      return;
    }
    const threads = data.threads.slice(0, 100).map(id => {
      const thread = newLiveThread(workspace, id);
      thread.title = "会话 " + id.slice(0, 8);
      return thread;
    });
    state.threads.unshift(...threads);
    changeThread(threads[0].id);
  } catch (error) {
    changed = false;
    if ($("settings").open) settingsStatus(error.message, true);
    else toast(error.message);
  } finally {
    if (changed && $("settings").open) void showSettings(settingsPage);
  }
};

function readModelUsage(usage) {
  if (!usage || ![usage.input_tokens, usage.output_tokens].every(value => Number.isSafeInteger(value) && value >= 0)) return null;
  const cached = usage.cached_input_tokens;
  const known = usage.source === "provider" && Number.isInteger(cached) && cached >= 0 && cached <= usage.input_tokens &&
    (usage.cache_reported === true || (usage.cache_reported == null && cached > 0));
  return {input: usage.input_tokens, output: usage.output_tokens, cached: known ? cached : null, source: usage.source};
}

function usageCalls(records, turn) {
  const calls = [];
  let attempt = 0;
  for (const item of records) {
    if (item.turn !== turn) continue;
    const p = item.payload;
    if (item.kind === "model_attempt" && p.outcome === "failed") {
      calls.push({attempt: ++attempt, failed: true, unavailable: true, failure: p.kind});
    } else if (item.kind === "model_response" || item.kind === "summary") {
      const usage = readModelUsage(p.usage);
      const activity = [
        p.reasoning_present && "推理",
        (p.has_text || p.content) && "回复",
        p.tool_call_count > 0 && `${p.tool_call_count} 个工具调用`,
      ].filter(Boolean).join(" · ");
      calls.push({attempt: ++attempt, summary: item.kind === "summary", activity, unavailable: !usage, ...usage});
    } else if (item.kind === "approval_review" && p.phase === "finished") {
      const usage = readModelUsage(p.usage);
      if (usage || p.model) calls.push({reviewRequest: p.request_seq, model: p.model, unavailable: !usage, ...usage});
    }
  }
  return calls;
}

function usageFor(thread) {
  return usageCalls(thread.review || [], thread.turn?.id);
}

function usageTotals(calls) {
  const reported = calls.filter(call => !call.unavailable);
  const cache = reported.filter(call => call.cached !== null);
  const sum = (items, field) => items.reduce((total, item) => total + item[field], 0);
  const cached = cache.length ? sum(cache, "cached") : null;
  const cacheInput = sum(cache, "input");
  const partial = calls.length !== reported.length;
  return {
    input: !reported.length && partial ? null : sum(reported, "input"),
    output: !reported.length && partial ? null : sum(reported, "output"),
    cached, cacheRatio: cacheInput > 0 ? Math.round(100 * cached / cacheInput) : null,
    cachePartial: cache.length > 0 && cache.length !== calls.length,
    partial, estimated: reported.some(call => call.source === "estimated"),
  };
}

function shortTokenCount(value) {
  return value <= 1000 ? String(value) : (value / 1000).toFixed(1) + "k";
}

function turnElapsed(turn, now = Date.now()) {
  const start = turn?.started_at;
  const end = turn?.finished_at ?? (turn?.status === "running" ? now / 1000 :
    ["paused", "interrupted"].includes(turn?.status) ? turn.updated_at : null);
  return Number.isFinite(start) && Number.isFinite(end) && end >= start ? Math.floor(end - start) : null;
}

function elapsedText(seconds) {
  if (seconds === null) return "—";
  const minutes = Math.floor(seconds / 60);
  if (minutes >= 60) return `${Math.floor(minutes / 60)} 小时 ${minutes % 60} 分`;
  return minutes ? `${minutes} 分 ${seconds % 60} 秒` : `${seconds} 秒`;
}

function liveProgress(thread, now = Date.now()) {
  if (!thread || !(thread.busy || thread.sending || (thread.temp && !thread.temp.responseSeq))) return null;
  const attempt = thread.temp;
  const turn = thread.turn;
  const activeTurn = FINAL_TURNS.has(turn?.status) || (attempt?.turn && attempt.turn !== turn?.id) ? null : turn;
  const timing = activeTurn?.reviewing ? {...activeTurn, status: "running"} : activeTurn;
  const elapsed = turnElapsed(timing, now) ?? (attempt ? Math.max(0, Math.floor((now - attempt.started) / 1000)) : null);
  const phase = activeTurn?.reviewing ? "正在审查权限" : attempt?.activity === "committed" ? "正在接续任务" :
    LIVE_ACTIVITY[attempt?.activity] || (attempt ? "等待模型响应" : thread.sending ? "正在发起任务" : "正在执行任务");
  return {phase, usage: attempt?.usage, elapsed};
}

function renderLiveTelemetry(thread) {
  const node = $("live-progress");
  if (!node) return;
  const progress = liveProgress(thread);
  node.hidden = !progress;
  const phase = progress?.phase || "";
  const usage = progress?.usage;
  const count = usage ? `${shortTokenCount(usage.input + usage.output)} tokens${usage.source === "estimated" ? " · 估算" : ""}` : "";
  const elapsed = progress?.elapsed == null ? "" : elapsedText(progress.elapsed);
  const values = {
    "live-progress-phase": phase,
    "live-progress-tokens": count,
    "live-progress-time": elapsed,
    "live-inspector-phase": phase,
    "live-inspector-input": usage ? shortTokenCount(usage.input) : "—",
    "live-inspector-output": usage ? shortTokenCount(usage.output) : "—",
    "live-inspector-time": elapsed || "—",
    "live-inspector-total-time": elapsed || "—",
    "live-inspector-source": usage ? (usage.source === "estimated" ? "本地估算" : "供应商返回") : "等待用量",
  };
  for (const [id, value] of Object.entries(values)) {
    const view = $(id);
    if (view && view.textContent !== value) view.textContent = value;
  }
  const current = $("live-inspector-current");
  if (current) current.hidden = !progress;
  const tokens = $("live-progress-tokens");
  tokens.title = usage ? `当前请求合计 ${num(usage.input + usage.output)} tokens · 输入 ${num(usage.input)} · 输出 ${num(usage.output)}` : "";
}
function liveTime(at) {
  return new Intl.DateTimeFormat("zh-CN", {hour: "2-digit", minute: "2-digit", hourCycle: "h23"}).format(new Date(at * 1000));
}
function liveItem(raw) {
  const base = {id: "item-" + raw.seq, seq: raw.seq, turn: raw.turn, time: liveTime(raw.at), raw};
  const p = raw.payload;
  if (raw.kind === "user_message" || raw.kind === "steering") {
    return {...base, type: "message", role: "user", text: p.text || p.content || ""};
  }
  if (raw.kind === "model_response" && p.content) return {...base, type: "message", role: "assistant", text: p.content};
  if (raw.kind === "approval_request") return {...base, type: "approval"};
  if (raw.kind === "turn_status") return {...base, type: "status"};
  return {...base, type: "fact"};
}
function liveEntries(thread) {
  const hidden = new Set(["chat_draft", "model_budget_claim", "model_budget_dispatch", "model_budget_settled",
    "approval_review", "approval_decision"]);
  const entries = thread.events.filter(item => !hidden.has(item.raw.kind) &&
    (item.raw.kind !== "model_response" || item.text || item.raw.payload.reasoning_present || item.raw.payload.tool_call_count) &&
    (item.raw.kind !== "model_attempt" || item.raw.payload.outcome === "failed") &&
    (item.raw.kind !== "turn_status" || !["running", "paused"].includes(item.raw.payload.to)));
  if (thread.temp?.text) entries.push(thread.temp);
  return entries;
}

function acceptLiveStream(thread, packet) {
  if (packet.phase === "start") {
    thread.temp = {id: "stream-" + packet.attempt, attempt: packet.attempt, type: "stream", role: "assistant",
                   turn: packet.turn, text: "", time: clock(), started: Date.now(), usage: readModelUsage(packet.usage)};
    if (thread === threadNow()) renderLiveTelemetry(thread);
    return;
  }
  if (thread.temp?.attempt !== packet.attempt) return;
  const usage = readModelUsage(packet.usage);
  if (usage && (usage.source === "provider" || thread.temp.usage?.source !== "provider")) thread.temp.usage = usage;
  if (packet.phase === "text") {
    thread.temp.activity = "answering";
    const first = !thread.temp.text;
    thread.temp.text += packet.text;
    if (thread === threadNow() && first) renderTimeline(thread, {countUnread: true});
    else followStream(thread, thread.temp);
  } else if (packet.phase === "progress") {
    if (Object.hasOwn(LIVE_ACTIVITY, packet.activity)) thread.temp.activity = packet.activity;
  } else if (packet.phase === "commit") {
    thread.temp.activity = "committed";
    thread.temp.responseSeq = packet.seq;
    if (thread.cursor >= packet.seq) {
      thread.temp = null;
      if (thread === threadNow()) renderTimeline(thread);
    }
    void refreshLiveThread(thread);
  } else if (packet.phase === "discard") {
    thread.temp = null;
    if (thread === threadNow()) renderTimeline(thread);
  }
  if (thread === threadNow()) renderLiveTelemetry(thread);
}

function updateLiveState(thread, response, historyOnly = false) {
  for (const raw of response.items) {
    if (thread.events.some(entry => entry.seq === raw.seq)) continue;
    const entry = liveItem(raw);
    if (thread.temp && (raw.seq === thread.temp.responseSeq ||
        (raw.kind === "model_response" && raw.turn === thread.temp.turn && entry.text === thread.temp.text))) {
      if (thread === threadNow()) {
        const node = $(thread.temp.id);
        if (node) node.id = entry.id;
      }
      if (thread.anchor?.id === thread.temp.id) thread.anchor.id = entry.id;
      thread.temp = null;
    }
    thread.events.push(entry);
  }
  thread.events.sort((a, b) => a.seq - b.seq);
  if (historyOnly) { thread.hasOlder = response.has_more; return; }

  const previousTurn = JSON.stringify(thread.turn);
  const previousStage = thread.stage;
  thread.turn = response.turn;
  if (!thread.loaded || response.items.length) {
    thread.plan = response.plan;
    thread.review = response.review;
  }
  thread.cursor = Math.max(thread.cursor || 0, response.items.at(-1)?.seq || 0);
  thread.busy = response.busy;
  const active = thread.turn;
  if (!thread.modeReview) {
    if (active?.requested_mode === "ask") thread.mode = "manual";
    if (active?.requested_mode === "on-request") thread.mode = "auto";
  }
  thread.stage = thread.sending || response.busy ? "running" : ({
    paused: active?.pending?.length ? "waiting" : "paused", cancelled: "stopped"
  })[active?.status] || active?.status || "idle";
  const saved = response.draft;
  const observedRevision = response.draft_revision ?? saved?.revision ?? 0;
  const submission = thread.submission;
  const submitted = submission && saved?.turn && saved.text === submission.text &&
    observedRevision > submission.afterRevision;
  if (submitted) {
    if (thread.draft === submission.text && !saved.editable) {
      thread.draft = "";
      thread.caret = [0, 0, "none"];
      thread.draftDirty = false;
      thread.attachments = [];
      thread.skill = null;
      thread.shareBrowser = false;
      if (thread === threadNow()) restoreEditor(thread, false);
    }
    thread.revision = Math.max(thread.revision ?? 0, observedRevision);
    thread.submission = null;
  }
  const restoreDraft = !thread.loaded;
  if (saved?.editable && observedRevision >= (thread.revision || 0)) {
    thread.attachments = saved.attachments || [];
    thread.skill = saved.skill || null;
    thread.shareBrowser = saved.share_browser === true;
  } else if (restoreDraft) {
    thread.attachments = [];
    thread.skill = null;
    thread.shareBrowser = false;
  }
  if (restoreDraft) {
    const unsaved = thread.draftDirty && thread.draft !== (saved?.editable ? saved.text : "");
    const diverged = unsaved && saved?.editable && observedRevision !== (thread.revision ?? 0);
    thread.draftDirty = Boolean(unsaved);
    thread.draftConflict = Boolean(diverged);
    thread.revision = observedRevision;
    const text = saved?.editable ? saved.text : "";
    if (!unsaved && thread.draft !== text) {
      thread.draft = text;
      thread.caret = [text.length, text.length, "none"];
      if (thread === threadNow()) restoreEditor(thread, false);
    }
  } else if (!thread.draftDirty && !thread.draftConflict) {
    thread.revision = Math.max(thread.revision ?? 0, observedRevision);
  }
  if (["新会话", "会话 " + thread.runtimeId.slice(0, 8)].includes(thread.title)) {
    const opening = thread.events.find(entry => entry.raw.kind === "user_message");
    if (opening) thread.title = [...opening.text.split("\n")[0]].slice(0, 24).join("");
  }
  const changed = !thread.loaded || previousTurn !== JSON.stringify(active) || previousStage !== thread.stage || response.items.length;
  if (!thread.loaded) thread.hasOlder = response.has_more;
  thread.loaded = true;
  if (restoreDraft && thread.draftDirty && !thread.draftConflict) queueLiveDraft(thread);
  if (changed) {
    if (thread === threadNow()) paint({countUnread: Boolean(response.items.length && previousTurn)});
    else {
      thread.unread ||= Boolean(response.items.length);
      renderSidebar();
    }
    save();
  }
}

async function refreshLiveThread(thread) {
  if (!thread || livePolling.has(thread.id)) return;
  livePolling.add(thread.id);
  try {
    const savedAnchor = thread.follow ? null : /^item-(\d+)$/.exec(thread.anchor?.id || "");
    const options = thread.loaded ? {after: thread.cursor} : savedAnchor ? {around: Number(savedAnchor[1])} : {};
    const response = await runtimeRequest("view", thread, options);
    updateLiveState(thread, response);
  } catch (error) {
    if (thread.operationError !== error.message && thread === threadNow()) toast(error.message);
    thread.operationError = error.message;
  } finally {
    livePolling.delete(thread.id);
  }
}
async function loadOlder(thread) {
  if (!thread.events.length) return;
  try {
    const view = await runtimeRequest("view", thread, {before: thread.events[0].seq});
    if (thread === threadNow()) {
      captureAnchor(thread, false);
      thread.follow = false;
    }
    updateLiveState(thread, view, true);
    if (thread === threadNow()) paint();
    if (!view.has_more) toast("已加载最早的记录");
  } catch (error) { toast(error.message); }
}

function approvalState(item, thread) {
  const related = kind => {
    const match = raw => raw.turn === item.turn && raw.kind === kind && raw.payload.request_seq === item.seq;
    return (thread.review || []).findLast(match) || thread.events.findLast(entry => match(entry.raw))?.raw;
  };
  const decision = related("approval_decision");
  const review = related("approval_review");
  const current = thread.turn?.id === item.turn && thread.turn.pending.some(entry => entry.seq === item.seq);
  const rechecked = thread.events.find(entry => entry.turn === item.turn && entry.raw.kind === "approval_consumed" &&
    entry.raw.payload.request_seq === item.seq && entry.raw.payload.outcome === "mode_recheck");
  return {decision, review, current, rechecked, reviewing: current && thread.turn.reviewing === item.seq};
}
function approvalRevision(item, thread) {
  const {decision, review, current, rechecked, reviewing} = approvalState(item, thread);
  return [decision?.seq, review?.seq, rechecked?.seq, current && thread.turn.status_seq, reviewing, thread.busy, thread.mode,
    thread.approvalSubmitting === item.seq, window.praxisFlashReviewEnabled].join(":");
}
function stoppedByReviewLimit(review) {
  const p = review?.payload;
  return p?.phase === "finished" && p.verdict === "human" &&
    p.reason === "Automatic review limit reached for this turn.";
}
function approvalReviewSummary({review, reviewing, current}) {
  if (!review) return "";
  const p = review.payload;
  const label = p.phase === "started" ? (reviewing ? "正在审查此请求" : current ? "审查未完成，等待人工" : "审查未完成") :
    ({allow: "建议允许", deny: "建议拒绝", human: "转人工审批", superseded: "审查已结束"})[p.verdict] || "审查完成";
  const detail = stoppedByReviewLimit(review)
    ? "旧版因次数上限转为人工审批。" : p.reason;
  return `<div class="approval-review"><div class="approval-review-status">${reviewing ? '<span class="approval-activity"></span>' : ''}
    <strong>${label}</strong>${p.model ? `<span class="mono">${html(p.model)}</span>` : ""}</div>
    ${detail ? `<p>${html(detail)}</p>` : ""}</div>`;
}
function evidenceTitle(raw) {
  const p = raw.payload;
  return p.tool_name || raw.kind;
}
function approvalEffects(effects) {
  const labels = {read_workspace: "读取工作区", write_workspace: "写入工作区",
    execute_process: "执行本机命令", network: "访问网络", destructive: "可能影响现有数据"};
  return effects?.map(effect => labels[effect] || effect).join(" · ");
}
function runtimeLink(raw) {
  const kind = raw.payload.tool_name === "web_fetch" || raw.payload.tool_name === "web_search" ? "globe" : "terminal";
  const label = evidenceTitle(raw);
  return `<button class="evidence-link" data-detail="runtime" data-source="item-${raw.seq}"><span class="start">${icon(kind)}</span><span>${html(label)} · #${raw.seq}</span><span class="end">${icon("arrow")}</span></button>`;
}
function renderRuntimeItem(item, thread) {
  const raw = item.raw;
  const p = raw.payload;
  if (raw.kind === "approval_request") {
    const state = approvalState(item, thread);
    const {decision, current, rechecked, reviewing} = state;
    const fields = `data-turn="${html(item.turn)}" data-request="${item.seq}" data-pause="${thread.turn?.status_seq || ""}"`;
    const verdict = decision?.payload.verdict;
    const source = decision?.payload.source === "model" ? "自动审查" : "人工";
    const canDecide = current && !decision && (!thread.busy || reviewing);
    const disabled = thread.approvalSubmitting === item.seq ? "disabled" : "";
    const switchMode = thread.turn?.host_owned ? "" : reviewing ? "manual" : thread.mode === "manual" ? "auto" : "";
    const retryReview = canDecide && !thread.busy && thread.mode === "auto" && !thread.turn.host_owned &&
      window.praxisFlashReviewEnabled && p.reviewable === true && stoppedByReviewLimit(state.review);
    const retryButton = retryReview ? `<button class="action primary" data-resume ${fields}>继续自动审查</button>` : "";
    const decisionLabel = verdict ? `${source}${verdict === "allow" ? "已允许本次请求" : "已拒绝本次请求"}` : "";
    return `<div class="request"><div class="card-header">${icon("shield")} 工具执行审批 <span class="card-ref">请求 #${item.seq}</span></div>
      <p class="card-copy">${html(approvalEffects(p.effects) || p.reason || "运行权限确认")}</p>
      <code class="request-line live-request-line">${html(p.tool_name)} ${html((p.targets || []).map(target => {
        const value = target.path || target.url || target.host || target.value || "";
        const prefix = workspaceFor(thread).path + "/";
        return value.startsWith(prefix) ? value.slice(prefix.length) : value;
      }).filter(Boolean).join(" · "))}</code>
      ${approvalReviewSummary(state)}
      <div class="card-actions">${canDecide ? `${retryButton}<button class="action${retryReview ? "" : " primary"}" data-decision="allow" ${fields} ${disabled}>${reviewing ? "人工允许本次" : "仅本次允许"}</button><button class="action" data-decision="deny" ${fields} ${disabled}>拒绝</button>${switchMode ? `<button id="approval-mode-${item.seq}" class="action soft" data-approval-mode="${switchMode}" ${fields} ${disabled}>${reviewing ? "切到人工审批" : "切到按风险审批"}</button>` : ""}` :
        verdict ? `<span class="decision">${decisionLabel}</span>` :
          rechecked ? '<span class="decision">已按新模式重新判断</span>' : ""}<button class="action soft" data-detail="runtime" data-source="${item.id}">请求详情 ${icon("arrow")}</button></div></div>`;
  }
  if (raw.kind === "tool_result") {
    const setup = p.error_code === "web_search_unconfigured"
      ? '<button class="action soft" data-open-search-settings>配置网页搜索</button>' : "";
    return `<div class="panel-card live-evidence-row">${runtimeLink(raw)}${setup}</div>`;
  }
  if (raw.kind === "model_response") {
    const activity = [p.reasoning_present && "已完成推理", p.tool_call_count > 0 && `准备了 ${p.tool_call_count} 个工具调用`]
      .filter(Boolean).join(" · ");
    return `<div class="live-model-step">${icon("mark")} <span>${activity}</span><time>${item.time}</time></div>`;
  }
  if (raw.kind === "turn_status") {
    const status = p.to;
    const metrics = `<div id="turn-usage-${item.seq}" class="live-terminal-usage" hidden></div>`;
    if (status === "completed") return `<div class="result-card"><div class="card-header">${icon("check")} 轮次已完成</div>${metrics}<button class="action" data-tab="changes">审查文件变更</button></div>`;
    if (status === "failed" || status === "interrupted" || status === "cancelled") {
      const label = {failed: "轮次失败", interrupted: "执行已中断", cancelled: "执行已取消"}[status];
      return `<div class="failure-card"><div class="card-header">${icon("alert")} ${label}</div><p class="card-copy">${html(p.reason || "")}</p>${metrics}</div>`;
    }
  }
  if (raw.kind === "approval_decision") return "";
  return `<details class="runtime-record"><summary>${html(evidenceTitle(raw))} · #${raw.seq}</summary><pre>${html(JSON.stringify(p, null, 2))}</pre></details>`;
}

function liveMessageBody(text, id) {
  const tokens = text.split(/(```[^\n]*\n[\s\S]*?\n```)/g);
  return tokens.map((token, index) => {
    if (!token) return "";
    if (token.startsWith("```") && token.endsWith("```")) {
      const split = token.indexOf("\n");
      return codebox(token.slice(3, split).trim() || "代码", token.slice(split + 1, -4), id + "-" + index);
    }
    return token.split("\n\n").map(paragraph => `<p>${html(paragraph)}</p>`).join("");
  }).join("");
}

function usageSummary(total, elapsed, sample = false, liveElapsed = false) {
  const value = number => number === null ? "未知" : num(number);
  const hit = total.cached === null ? "未知" : value(total.cached) +
    (total.cacheRatio === null ? "" : ` · ${total.cacheRatio}%`);
  const note = [
    sample && "样例数据",
    total.estimated && "含本地估算",
    total.partial && "部分请求缺少用量",
    total.cachePartial && "缓存仅统计已报告请求",
  ].filter(Boolean).join(" · ");
  return `<dl class="live-usage-metrics">
    <div><dt>输入</dt><dd>${value(total.input)}</dd></div>
    <div><dt>输出</dt><dd>${value(total.output)}</dd></div>
    <div><dt>缓存命中</dt><dd>${hit}</dd></div>
    <div><dt>耗时</dt><dd ${liveElapsed ? 'id="live-inspector-total-time"' : ""}>${elapsedText(elapsed)}</dd></div>
  </dl>${note ? `<p class="live-usage-note">${note}</p>` : ""}`;
}

function renderTerminalUsage(thread) {
  const turns = new Map();
  const active = thread.turn;
  let changed = false;
  for (const [index, item] of thread.events.entries()) {
    if (!item.turn) continue;
    const raw = item.raw;
    let history = turns.get(item.turn);
    if (!history) {
      history = {records: [], start: null};
      turns.set(item.turn, history);
    }
    history.records.push(raw);
    if (!history.start && ["user_message", "operator_request"].includes(raw.kind)) history.start = {index, raw};
    if (raw.kind !== "turn_status" || !["completed", "failed", "cancelled", "interrupted"].includes(raw.payload.to)) continue;
    const panel = $("turn-usage-" + item.seq);
    if (!panel || selectionInside(panel)) continue;
    const isCurrent = active?.id === item.turn && active.status_seq === item.seq;
    const start = history.start;
    if (!isCurrent && (!start || item.seq - start.raw.seq !== index - start.index)) continue;
    const records = isCurrent ? thread.review || [] : history.records;
    const turn = isCurrent ? active : {started_at: start.raw.at, finished_at: raw.at};
    const markup = usageSummary(usageTotals(usageCalls(records, item.turn)), turnElapsed(turn), isCurrent && active.model === "scripted");
    if (panel.dataset.usage !== markup) {
      panel.innerHTML = markup;
      panel.dataset.usage = markup;
      changed = true;
    }
    panel.hidden = false;
  }
  if (changed) restoreAnchor(thread);
}

function currentUsagePanel(thread) {
  const progress = liveProgress(thread);
  const usage = progress?.usage;
  const source = usage ? (usage.source === "estimated" ? "本地估算" : "供应商返回") : "等待用量";
  return `<div id="live-inspector-current" class="panel-card live-current-usage" ${progress ? "" : "hidden"}>
    <div class="between"><strong id="live-inspector-phase">${progress?.phase || ""}</strong><span id="live-inspector-source">${source}</span></div>
    <dl class="live-usage-metrics">
      <div><dt>输入</dt><dd id="live-inspector-input">${usage ? shortTokenCount(usage.input) : "—"}</dd></div>
      <div><dt>输出</dt><dd id="live-inspector-output">${usage ? shortTokenCount(usage.output) : "—"}</dd></div>
      <div><dt>本轮耗时</dt><dd id="live-inspector-time">${elapsedText(progress?.elapsed ?? null)}</dd></div>
    </dl>
  </div>`;
}

function livePanel(thread) {
  if (thread.detail) return liveDetail(thread);
  if (thread.view === "changes") return liveChanges(thread);
  const calls = usageFor(thread);
  const sample = thread.turn?.model === "scripted";
  const sourceLabel = call => sample ? "测试适配器 · 样例" :
    ({provider: "供应商返回", estimated: "本地估算"})[call.source] || "来源未记录";
  const callTitle = call => call.reviewRequest ?
    `审批审查 · #${call.reviewRequest}` : call.summary ? `整理上下文 · 第 ${call.attempt} 次请求` : `第 ${call.attempt} 次请求`;
  const totals = usageTotals(calls);
  const elapsed = turnElapsed(thread.turn);
  const totalPanel = thread.turn ? `<section class="panel-section">
    ${heading("gauge", FINAL_TURNS.has(thread.turn.status) ? "本轮累计" : "本轮已记录")}
    <div class="panel-card live-total-usage">${usageSummary(totals, elapsed, sample, thread.turn.status === "running")}</div>
  </section>` : "";
  if (thread.view === "usage") {
    const cards = calls.map(call => {
      if (call.unavailable) return `<article class="call"><h3>${callTitle(call)}${call.failed ? " · 失败" : ""}</h3><p class="description">${call.failure || call.model ? html(call.failure || call.model) + " · " : ""}用量未提供</p></article>`;
      const ratio = call.cached === null ? null : usageRatio(call);
      return `<article class="call"><h3>${callTitle(call)}</h3><dl class="details-meta">
        ${call.model ? `<dt>审查模型</dt><dd class="mono">${html(call.model)}</dd>` : ""}
        ${call.activity ? `<dt>过程</dt><dd>${call.activity}</dd>` : ""}
        <dt>来源</dt><dd>${sourceLabel(call)}</dd>
        <dt>输入 / 输出</dt><dd class="mono">${num(call.input)} / ${num(call.output)}</dd>
        <dt>缓存命中</dt><dd class="mono">${call.cached === null ? "未知" : `${num(call.cached)}${ratio === null ? "" : " · " + ratio + "%"}`}</dd>
        <dt>总量</dt><dd class="mono">${num(call.input + call.output)} tokens</dd></dl>${usageBar(ratio)}</article>`;
    }).join("");
    return `${currentUsagePanel(thread)}${totalPanel}<section class="panel-section">${heading("gauge", "逐次模型用量", calls.length + " 次")}${cards || '<p class="description">本轮暂无已记录的模型响应。</p>'}</section>`;
  }
  const steps = thread.plan?.steps || [];
  const complete = steps.filter(step => step.status === "completed").length;
  const plan = steps.length ? `<ol class="plan">${steps.map((step, index) => {
    const done = step.status === "completed";
    const current = step.status === "in_progress";
    return `<li class="${done ? "done" : current ? "current" : "pending"}"><span class="plan-mark">${done ? icon("check") : index + 1}</span><span>${html(step.step)}</span><small>${done ? "完成" : current ? "进行中" : "待开始"}</small></li>`;
  }).join("")}</ol>` : '<p class="description">代理提交计划后会显示在这里。</p>';
  const evidence = thread.review.filter(item => item.kind === "tool_result" || item.kind === "approval_request")
    .map(raw => raw.kind === "approval_request"
      ? `<button class="evidence-link" data-detail="runtime" data-source="item-${raw.seq}"><span class="start">${icon("shield")}</span><span>审批记录 · #${raw.seq}</span><span class="end">${icon("arrow")}</span></button>`
      : runtimeLink(raw)).join("");
  return `${currentUsagePanel(thread)}<section class="panel-section">${heading("log", "执行计划", steps.length ? `${complete} / ${steps.length}` : "")}${plan}</section>
    <section class="panel-section">${heading("stack", "工具与网页证据")}${evidence ? `<div class="panel-card">${evidence}</div>` : '<p class="description">本轮暂无工具结果。</p>'}</section>
    ${totalPanel}`;
}

function liveChanges(thread) {
  const diff = thread.diff;
  const tests = thread.review.filter(item => item.kind === "tool_result" && (
    item.payload.tool_name === "verify_changes" ||
    ["bash", "run_python", "manage_command"].includes(item.payload.tool_name)));
  const rows = diff?.files?.map((file, index) =>
    `<button class="evidence-link" data-detail="worktree-diff" data-source="${index}" title="${html(file.path)}"><span class="start">${icon("file")}</span><span class="mono">${html(file.path)}</span><span class="end">${icon("arrow")}</span></button>`).join("");
  return `<section class="panel-section">${heading("file", "当前工作区 Diff", diff?.total ? diff.total + " 个文件" : "")}
    <p class="description">以 Git HEAD 为基准，包含工作区原有改动。${diff?.head ? " 基点 " + html(diff.head.slice(0, 10)) + "。" : ""}</p>
    <button class="action" data-refresh-diff>刷新 Diff</button>
    ${diff?.error ? `<p class="description">${html(diff.error)}</p>` : rows ? `<div class="panel-card live-diff-list">${rows}</div>` : '<p class="description">暂无已读取的文件变更。</p>'}
    ${diff?.files?.length < diff?.total ? '<p class="description">列表只显示前 80 个文件。</p>' : ""}</section>
    <section class="panel-section">${heading("flask", "测试与命令结果")}${tests.length ?
    `<div class="panel-card">${tests.map(runtimeLink).join("")}</div>` : '<p class="description">本轮暂无测试与命令记录。</p>'}
    ${thread.turn && !thread.busy && !["waiting", "interrupted", "paused"].includes(thread.stage)
      ? '<button class="action live-diff-list" data-detail="verify">运行已配置的检查</button>' : ""}</section>`;
}

function liveDetail(thread) {
  const {key, source} = thread.detail;
  const back = `<button class="utility" data-back>${icon("back")} 返回</button>`;
  if (key === "reconcile") {
    const rows = thread.turn.unknown.map((call, index) => `<label class="live-check"><span class="mono">${html(call)}</span>
      <select id="reconcile-${index}"><option value="">选择实际结果</option><option value="ok">已执行成功</option><option value="failed">执行失败</option></select></label>`).join("");
    return back + `<h3 class="detail-title">核对工具执行结果</h3><p class="description">先检查文件或工具现场，再告诉 Praxis 每个调用的实际结果。</p>${rows}<button class="action primary" data-reconcile>提交结果并继续</button>`;
  }
  if (key === "verify") {
    return back + `<h3 class="detail-title">运行已配置的检查</h3><p class="description">输入 Praxis 工作区中登记的检查名称，检查会由本机内核执行。</p><label class="live-check">检查名称<input id="check-name" type="text" autocomplete="off"></label>
      <button class="action primary" data-verify>运行检查</button>`;
  }
  if (key === "worktree-diff") {
    const file = thread.diff?.files[Number(source)];
    if (!file) return back;
    const copy = "live-diff-" + source;
    copies.set(copy, file.patch);
    return back + `<h3 class="detail-title">工作区文件 Diff</h3><p class="description mono">${html(file.path)}</p>${file.limited ? '<p class="description">文件大小或类型超出窗口预览范围。</p>' : ""}
    ${file.patch ? `<button class="utility" data-copy="${copy}">${icon("copy")} 复制 Diff</button><div class="diff">${file.patch.split("\n").map(line =>
      `<div class="${line.startsWith("+") ? "plus" : line.startsWith("-") ? "minus" : ""}">${html(line)}</div>`).join("")}</div>` : ""}`;
  }
  const item = thread.events.find(row => row.id === source)?.raw ||
    thread.review.find(raw => "item-" + raw.seq === source);
  if (!item) return back + '<p class="description">原条目尚未载入，可先浏览较早记录。</p>';
  const p = item.payload;
  const name = p.tool_name || item.kind;
  const call = thread.review.find(candidate => candidate.kind === "tool_call" && candidate.turn === item.turn &&
    candidate.payload.call_id === p.call_id && candidate.payload.window_seq === p.window_seq);
  const meta = p.metadata || {};
  const arguments_ = p.arguments || call?.payload.arguments;
  const content = typeof p.content === "string" ? p.content :
    (Array.isArray(p.content) ? p.content.map(value => value.data?.text ?? JSON.stringify(value)).join("\n") : "");
  const target = meta.final_url || meta.url || arguments_?.url;
  const approval = item.kind === "approval_request" ? approvalState(item, thread) : null;
  const verdict = approval?.decision?.payload;
  const pause = approval?.current ? thread.turn.status_seq : null;
  return back + `<h3 class="detail-title">${p.tool_name ? html(name) : "Item 记录"}</h3><dl class="details-meta">
    <dt>轮次</dt><dd class="mono">${html(item.turn ?? "—")}</dd><dt>条目</dt><dd class="mono">#${item.seq}</dd>
    <dt>取得时间</dt><dd>${liveTime(item.at)}</dd>
    ${pause ? `<dt>当前暂停序号</dt><dd class="mono">#${pause}</dd>` : ""}
    ${p.effects?.length ? `<dt>操作影响</dt><dd>${html(approvalEffects(p.effects))}</dd>` : ""}
    ${p.args_digest ? `<dt>参数摘要</dt><dd class="mono">${html(p.args_digest)}</dd>` : ""}
    ${target ? `<dt>网址</dt><dd class="mono">${html(target)}</dd>` : ""}
    ${verdict ? `<dt>审批结果</dt><dd>${verdict.verdict === "allow" ? "允许本次" : "拒绝"} · ${verdict.source === "model" ? "自动审查" : "人工"}</dd>` : ""}
    ${p.status ? `<dt>结果</dt><dd>${html(p.status)}</dd>` : ""}
    ${meta.exit_code != null ? `<dt>退出码</dt><dd class="mono">${html(meta.exit_code)}</dd>` : ""}
    ${meta.version ? `<dt>验证版本</dt><dd class="mono">${html(meta.version)}</dd>` : ""}
    ${p.error_message ? `<dt>错误</dt><dd>${html(p.error_message)}</dd>` : ""}</dl>
    ${approval ? approvalReviewSummary(approval) : ""}
    ${arguments_ ? codebox("请求参数", JSON.stringify(arguments_, null, 2), "arguments-" + item.seq) : ""}
    ${content ? codebox("工具输出", content, "tool-" + item.seq) : ""}
    ${meta.artifact_digest ? `<button class="action" data-artifact="${item.seq}">读取完整工件</button>` : ""}
    ${thread.artifact?.seq === item.seq ? codebox("工件", thread.artifact.text, "artifact-" + item.seq) : ""}
    <details class="runtime-record"><summary>原始 Item</summary><pre>${html(JSON.stringify(p, null, 2))}</pre></details>
    ${$(source) ? `<button class="action" data-locate="${source}">定位到时间线</button>` : ""}`;
}

async function loadLiveDiff(thread) {
  try { thread.diff = await runtimeRequest("diff", thread); }
  catch (error) { thread.diff = {error: error.message}; }
  if (thread === threadNow()) paint();
}
function updateLiveComposer(thread) {
  renderLiveTelemetry(thread);
  $("create").disabled = false;
  $("earlier").hidden = false;
  draft.disabled = false;
  const blocked = ["running", "waiting", "interrupted", "paused"].includes(thread.stage);
  const background = workspaceFor(thread)?.background === true;
  $("mode").disabled = Boolean(thread.modeReview || background || thread.turn?.host_owned);
  updateTurnControls(thread);
  renderDraftInputs(thread);
  const model = selectedModel(thread);
  $("send").disabled = blocked || !draft.value.trim() || !thread.loaded || thread.draftConflict ||
    (!background && (!model || model.available === false));
  const resume = thread.turn && (thread.turn.can_resume || thread.turn.ready.length || thread.turn.unknown.length);
  const footer = $("composer-note");
  if (thread.draftConflict) {
    footer.innerHTML = '内核草稿已更新。 <button class="utility" data-keep-draft>保留此窗口的草稿</button>';
  } else if (thread.turn?.reviewing) {
    footer.textContent = "自动审批正在审查，可以先编辑草稿。";
  } else if (blocked && !thread.busy && !thread.sending && resume) {
    footer.innerHTML = thread.turn.unknown.length
      ? '<button class="action" data-detail="reconcile">核对未确认的工具结果</button>'
      : '<button class="action" data-resume>继续本轮</button>';
  } else if (thread.stage === "paused") {
    footer.textContent = thread.turn?.reason || "本轮已暂停。";
  } else if (thread.stage === "failed") {
    footer.textContent = "失败记录保留在时间线，可以发起新一轮。";
  } else if (blocked && thread.turn?.model && thread.turn.model !== "scripted" &&
      (thread.turn.model !== thread.model || (thread.turn.effort || "high") !== (thread.effort || "high"))) {
    footer.textContent = `本轮 ${thread.turn.model} · ${EFFORT_LABELS[thread.turn.effort || "high"]}，新设置用于下一轮。`;
  }
}
function queueLiveDraft(thread) {
  thread.draftDirty = true;
  if (!thread.loaded || thread.sending || thread.draftConflict) return;
  const entry = liveDrafts.get(thread.id) || {};
  clearTimeout(entry.timer);
  entry.timer = setTimeout(() => {
    void flushLiveDraft(thread).catch(error => {
      if (thread === threadNow()) toast(error.message);
    });
  }, 420);
  liveDrafts.set(thread.id, entry);
}
async function flushLiveDraft(thread) {
  const entry = liveDrafts.get(thread.id) || {};
  clearTimeout(entry.timer);
  liveDrafts.set(thread.id, entry);
  if (entry.pending) await entry.pending;
  if (!thread.draftDirty) return;
  const text = thread.draft;
  const revision = thread.revision;
  entry.pending = runtimeRequest("draft", thread, {text, revision});
  try {
    const result = await entry.pending;
    thread.revision = result.revision;
    if (thread.draft === text) thread.draftDirty = false;
    else queueLiveDraft(thread);
    save();
  } catch (error) {
    if (/revision changed/u.test(error.message)) {
      thread.draftConflict = true;
      const current = await runtimeRequest("view", thread, {after: thread.cursor});
      thread.revision = current.draft_revision ?? current.draft?.revision ?? 0;
      if (thread === threadNow()) renderComposer(thread);
      save();
    }
    throw error;
  } finally {
    entry.pending = null;
  }
}
async function liveOperation(thread, op, fields) {
  if (!thread || thread.sending || thread.busy) return;
  thread.sending = true;
  try {
    const background = op === "submit" ? workspaceFor(thread)?.background === true :
      thread.turn?.host_owned === true || thread.backgroundTurn === true;
    await runtimeRequest(op, thread, {...fields, background});
    if (op === "submit") { thread.backgroundTurn = background; save(); }
    void refreshLiveThread(thread);
  } catch (error) {
    thread.sending = false;
    if (op === "submit") thread.submission = null;
    toast(error.message);
  } finally {
    if (thread === threadNow()) paint();
  }
}
async function decideLiveApproval(thread, fields) {
  if (!thread.busy) return liveOperation(thread, "decide", fields);
  if (thread.turn?.id !== fields.turn || thread.turn.status_seq !== fields.pause ||
      thread.turn.reviewing !== fields.request || thread.approvalSubmitting) return;
  thread.approvalSubmitting = fields.request;
  if (thread === threadNow()) paint();
  try {
    await runtimeRequest("decide", thread, fields);
  } catch (error) {
    toast(error.message);
  } finally {
    thread.approvalSubmitting = null;
    if (thread === threadNow()) paint();
    void refreshLiveThread(thread);
  }
}
async function submitLive() {
  const thread = threadNow();
  if (!thread || $("send").disabled) return;
  captureEditor(thread);
  const text = thread.draft;
  try {
    await flushLiveDraft(thread);
    if (thread !== threadNow() || text !== thread.draft || thread.draftDirty) return;
    const model = selectedModel(thread);
    if (!workspaceFor(thread)?.background && (!model || model.available === false)) return;
    const levels = model?.efforts || [];
    const effort = levels.includes(thread.effort) ? thread.effort : (levels.includes("high") ? "high" : levels[0]);
    thread.submission = {text, afterRevision: thread.revision};
    save();
    await liveOperation(thread, "submit", {text, revision: thread.revision, model: model?.id, effort});
  } catch (error) { toast(error.message); }
}
function handleLiveAction(data, button) {
  const thread = threadNow();
  if ("openWorkspace" in data) {
    bridge.postMessage({action: "choose-workspace"});
    return true;
  }
  if ("newLive" in data) { createLiveThread(); return true; }
  if (data.threadMenu) { openThreadMenu(data.threadMenu, button); return true; }
  if (data.trashThread) { trashThread(data.trashThread); return true; }
  if (data.restoreThread) { restoreTrashedThread(data.restoreThread); return true; }
  if ("trashToggle" in data) {
    state.trashOpen = state.trashOpen === state.workspace ? null : state.workspace;
    renderTrash();
    save();
    return true;
  }
  if (!thread) return false;
  if (data.decision) {
    void decideLiveApproval(thread, {turn: data.turn, request: Number(data.request),
      pause: Number(data.pause), verdict: data.decision});
  } else if (data.approvalMode) {
    const turn = thread.turn;
    if (turn?.id === data.turn && turn.status_seq === Number(data.pause) &&
        turn.pending.some(item => item.seq === Number(data.request))) void selectLiveMode(data.approvalMode);
  } else if ("resume" in data) {
    const turn = thread.turn;
    if (turn && (!data.request || (turn.id === data.turn && turn.status_seq === Number(data.pause) &&
        turn.pending.some(item => item.seq === Number(data.request))))) {
      void liveOperation(thread, "resume", {turn: turn.id, pause: turn.status_seq, confirm: turn.status === "interrupted"});
    }
  } else if ("stop" in data) {
    if (thread.turn?.status === "running" || thread.turn?.reviewing) {
      void runtimeRequest("cancel", thread, {turn: thread.turn.id}).catch(error => toast(error.message));
    }
  } else if ("refreshDiff" in data) {
    void loadLiveDiff(thread);
  } else if (data.artifact) {
    void (async () => {
      try {
        const seq = Number(data.artifact);
        thread.artifact = {seq, ...(await runtimeRequest("artifact", thread, {seq}))};
        if (thread === threadNow()) paint();
      } catch (error) { toast(error.message); }
    })();
  } else if ("verify" in data) {
    const check = $("check-name").value.trim();
    if (check) {
      selectTab("changes");
      void liveOperation(thread, "verify", {turn: thread.turn.id, check});
    }
  } else if ("keepDraft" in data) {
    thread.draftConflict = false;
    queueLiveDraft(thread);
    renderComposer(thread);
  } else if ("reconcile" in data) {
    const reconcile = Object.fromEntries(thread.turn.unknown.map((call, i) => [call, $("reconcile-" + i).value]));
    if (Object.values(reconcile).some(value => !value)) return true;
    selectTab("overview");
    void liveOperation(thread, "resume", {turn: thread.turn.id, pause: thread.turn.status_seq,
      confirm: thread.turn.status === "interrupted", reconcile});
  } else {
    return false;
  }
  return true;
}

function selectedModel(thread) {
  if (thread?.model) return modelChoices.find(option => option.id === thread.model);
  return modelChoices.find(option => option.is_default && option.available !== false) ||
    modelChoices.find(option => option.available !== false);
}

function updateTurnControls(thread) {
  const model = $("model-trigger");
  const effort = $("effort-slider");
  const selected = selectedModel(thread);
  const levels = selected?.efforts || [];
  const level = levels.includes(thread?.effort) ? thread.effort : levels.includes("high") ? "high" : levels[0];
  const stop = Math.max(0, levels.indexOf(level));
  const last = Math.max(0, levels.length - 1);
  const background = thread && workspaceFor(thread)?.background;
  model.disabled = !thread || background || !modelChoices.length;
  model.setAttribute("aria-label", selected ? "选择模型，当前为 " + selected.label : "选择模型");
  if (modelMenuThread && modelMenuThread !== thread?.id) closeModelMenu();
  effort.max = last;
  effort.value = stop;
  effort.disabled = !thread || background || levels.length < 2;
  effort.closest(".effort-control").hidden = Boolean(background || selected && !levels.length);
  const label = EFFORT_LABELS[level] || "—";
  effort.setAttribute("aria-valuetext", label);
  const modelChoice = $("model-choice");
  modelChoice.textContent = background ? "宿主模型" : selected?.label || (thread?.model ? "选择可用模型" : "模型");
  modelChoice.title = selected?.available === false ? selected.reason || "模型当前不可用" : selected?.id || "";
  $("effort-choice").textContent = label;
  $("effort-range").style.setProperty("--effort-progress", last ? `${stop / last * 100}%` : "0%");
  $("effort-stops").innerHTML = levels.map((_, index) => index <= stop ? '<i class="reached"></i>' : "<i></i>").join("");
}

function closeModelMenu(restoreFocus = false) {
  const menu = $("model-menu");
  if (menu.hidden) return;
  const origin = modelMenuOrigin;
  menu.hidden = true;
  $("model-trigger").setAttribute("aria-expanded", "false");
  modelMenuOrigin = null;
  modelMenuThread = null;
  if (restoreFocus && origin?.isConnected) origin.focus({preventScroll: true});
}

function installModelPicker() {
  const picker = $("model-picker");
  const trigger = $("model-trigger");
  const menu = $("model-menu");
  $("model-icon").innerHTML = icon("stack");
  $("model-chevron").innerHTML = icon("chevron");

  function openModelMenu() {
    const thread = threadNow();
    if (!thread || trigger.disabled) return;
    modelMenuOrigin = document.activeElement === draft ? draft : trigger;
    modelMenuThread = thread.id;
    const selected = selectedModel(thread)?.id;
    menu.innerHTML = '<div class="model-menu-heading" aria-hidden="true">模型</div>' +
      modelChoices.map(option => {
        const current = option.id === selected;
        const unavailable = option.available === false;
        const note = unavailable ? option.reason || "当前不可用" : option.provider || "";
        return `<button class="model-option" type="button" role="menuitemradio" tabindex="-1"
          aria-checked="${current}" aria-disabled="${unavailable}" data-model-option="${html(option.id)}">
          <span class="model-option-copy"><strong>${html(option.label)}</strong>${note ? `<small>${html(note)}</small>` : ""}</span>
          ${current ? icon("check") : ""}</button>`;
      }).join("");
    menu.hidden = false;
    trigger.setAttribute("aria-expanded", "true");
    const row = menu.querySelector('[aria-checked="true"]') || menu.querySelector('.model-option');
    row?.focus({preventScroll: true});
    row?.scrollIntoView({block: "nearest"});
  }

  trigger.addEventListener("click", () => menu.hidden ? openModelMenu() : closeModelMenu(true));
  trigger.addEventListener("keydown", event => {
    if (menu.hidden && (event.key === "ArrowDown" || event.key === "ArrowUp")) {
      event.preventDefault();
      openModelMenu();
    }
  });
  menu.addEventListener("click", event => {
    const option = modelChoices.find(choice => choice.id === event.target.closest("[data-model-option]")?.dataset.modelOption);
    const thread = threadNow();
    if (!option || thread?.id !== modelMenuThread) return;
    if (option.available === false) { toast(option.reason || "模型当前不可用"); return; }
    thread.model = state.modelChoice = option.id;
    if (thread.effort && !option.efforts.includes(thread.effort)) {
      thread.effort = state.effortChoice = option.efforts.includes("high") ? "high" : option.efforts[0];
    }
    closeModelMenu(true);
    updateLiveComposer(thread);
    save();
  });
  menu.addEventListener("keydown", event => {
    if (event.key === "Escape") {
      event.preventDefault();
      closeModelMenu(true);
      return;
    }
    if (!["ArrowDown", "ArrowUp", "Home", "End"].includes(event.key)) return;
    event.preventDefault();
    const rows = [...menu.querySelectorAll(".model-option")];
    const index = rows.indexOf(document.activeElement);
    const step = event.key === "ArrowUp" ? -1 : 1;
    const next = event.key === "Home" ? 0 : event.key === "End" ? rows.length - 1 :
      (index + rows.length + step) % rows.length;
    rows[next]?.focus({preventScroll: true});
    rows[next]?.scrollIntoView({block: "nearest"});
  });
  document.addEventListener("pointerdown", event => {
    if (!picker.contains(event.target)) closeModelMenu();
  });
  picker.addEventListener("focusout", event => {
    if (event.relatedTarget && !picker.contains(event.relatedTarget)) closeModelMenu();
  });
}

function installEffortSlider() {
  const slider = $("effort-slider");
  function applySelection() {
    const thread = threadNow();
    const effort = selectedModel(thread)?.efforts[Number(slider.value)];
    if (!thread || !effort) return;
    thread.effort = state.effortChoice = effort;
    updateLiveComposer(thread);
    save();
  }
  slider.addEventListener("input", applySelection);
  let accumulated = 0;
  let previous = 0;
  slider.addEventListener("wheel", event => {
    if (slider.disabled || Math.abs(event.deltaX) <= Math.abs(event.deltaY)) return;
    event.preventDefault();
    if (event.timeStamp - previous > 180 || Math.sign(accumulated) !== Math.sign(event.deltaX)) accumulated = 0;
    previous = event.timeStamp;
    accumulated += event.deltaX;
    if (Math.abs(accumulated) < 22) return;
    const step = Math.sign(accumulated);
    accumulated = 0;
    slider.value = Math.max(+slider.min, Math.min(+slider.max, +slider.value + step));
    applySelection();
  }, {passive: false});
}

async function selectLiveMode(value) {
  const thread = threadNow();
  if (!thread || thread.mode === value || thread.modeReview) return;
  const previous = thread.mode;
  const turn = thread.turn;
  thread.mode = value;
  if (thread.stage === "idle" || ["completed", "failed", "stopped", "interrupted"].includes(thread.stage)) {
    state.modeChoice = value;
    updateLiveComposer(thread);
    save();
    return;
  }
  const approvalPause = turn?.status === "paused" && turn.reason === "approval_required";
  thread.modeReview = {previous};
  updateLiveComposer(thread);
  try {
    const result = await runtimeRequest("mode", thread, approvalPause ? {turn: turn.id, pause: turn.status_seq} : {});
    state.modeChoice = value;
    if (result.accepted) {
      void refreshLiveThread(thread);
    } else {
      thread.modeReview = null;
      if (result.outcome === "next_dispatch" || result.outcome === "starting") toast("新的模式从下一次工具判断生效");
      if (result.outcome === "next_turn" && thread.stage === "running") toast("当前任务由另一个进程运行，新模式用于下轮");
    }
  } catch (error) {
    thread.mode = previous;
    thread.modeReview = null;
    toast(error.message);
    void refreshLiveThread(thread);
  } finally {
    if (thread === threadNow()) updateLiveComposer(thread);
    save();
  }
}

function installThreadMenu() {
  document.addEventListener("contextmenu", event => {
    const row = event.target.closest("[data-thread]");
    if (!row) return;
    event.preventDefault();
    openThreadMenu(row.dataset.thread, row, {x: event.clientX, y: event.clientY});
  });
  document.addEventListener("pointerdown", event => {
    if (!event.target.closest("#thread-actions, [data-thread-menu]")) $("thread-actions").hidden = true;
  });
  document.addEventListener("keydown", event => {
    if (event.key === "Escape") $("thread-actions").hidden = true;
  });
}

function openThreadMenu(id, anchor, point) {
  const thread = state.threads.find(entry => entry.id === id && !entry.trashedAt);
  if (!thread) return;
  const menu = $("thread-actions");
  if (!menu.hidden && menu.querySelector("button")?.dataset.trashThread === id) {
    menu.hidden = true;
    return;
  }
  menu.innerHTML = `<button role="menuitem" data-trash-thread="${html(id)}">${icon("trash")} 删除会话</button>`;
  menu.hidden = false;
  const bounds = anchor.getBoundingClientRect();
  const x = point?.x ?? bounds.right - menu.offsetWidth;
  const y = point?.y ?? bounds.bottom + 2;
  menu.style.left = Math.max(6, Math.min(x, innerWidth - menu.offsetWidth - 6)) + "px";
  menu.style.top = Math.max(6, Math.min(y, innerHeight - menu.offsetHeight - 6)) + "px";
  menu.querySelector("button").focus({preventScroll: true});
}

function renderTrash() {
  const container = $("trash");
  const removed = state.threads.filter(entry => entry.workspace === state.workspace && entry.trashedAt)
    .sort((a, b) => b.trashedAt - a.trashedAt);
  const open = state.trashOpen === state.workspace;
  container.hidden = !removed.length;
  container.innerHTML = `<button class="utility" data-trash-toggle aria-expanded="${open}">${icon("trash")} 废纸篓 · ${removed.length}</button>` +
    (open ? removed.map(thread => `<div class="trash-entry"><span class="side-title" title="${html(thread.title)}">${html(thread.title)}</span><button class="utility" data-restore-thread="${html(thread.id)}">恢复</button></div>`).join("") : "");
}

function trashThread(id) {
  const thread = state.threads.find(entry => entry.id === id && !entry.trashedAt);
  if (!thread) return;
  $("thread-actions").hidden = true;
  thread.trashedAt = Date.now();
  if (thread === threadNow()) {
    const target = state.threads.find(entry => entry.workspace === thread.workspace && !entry.trashedAt);
    if (target) changeThread(target.id);
    else {
      captureEditor(thread);
      captureAnchor(thread);
      state.active = null;
      paint();
    }
  } else {
    renderSidebar();
  }
  const activeRun = thread.stage === "running";
  toast(activeRun ? "会话已移到废纸篓，任务继续运行" : "会话已移到废纸篓");
  $("toast").insertAdjacentHTML("beforeend", `<button class="utility" data-restore-thread="${html(id)}">撤销</button>`);
  save();
}

function restoreTrashedThread(id) {
  const thread = state.threads.find(entry => entry.id === id && entry.trashedAt);
  if (!thread) return;
  delete thread.trashedAt;
  changeThread(thread.id);
  toast("已恢复会话");
  save();
}
