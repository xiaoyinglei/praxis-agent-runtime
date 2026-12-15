"use strict";

const ICONS = {
  mark: '<path d="M8 4H4v4m12-4h4v4m0 8v4h-4M8 20H4v-4"/><path d="M11 11h2v2h-2z" fill="currentColor"/>',
  plus: '<path d="M12 5v14M5 12h14"/>',
  folder: '<path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/>',
  branch: '<circle cx="6" cy="5" r="2"/><circle cx="6" cy="19" r="2"/><circle cx="18" cy="7" r="2"/><path d="M6 7v10m2-4h4a6 6 0 0 0 6-4"/>',
  panel: '<rect x="3" y="5" width="18" height="14" rx="2"/><path d="M15 5v14"/>',
  close: '<path d="m6 6 12 12M18 6 6 18"/>',
  more: '<circle cx="5" cy="12" r="1"/><circle cx="12" cy="12" r="1"/><circle cx="19" cy="12" r="1"/>',
  trash: '<path d="M4 7h16M9 7V4h6v3M6 7l1 13h10l1-13M10 10v6m4-6v6"/>',
  up: '<path d="M12 19V5m-5 5 5-5 5 5"/>',
  down: '<path d="M12 5v14m-5-5 5 5 5-5"/>',
  send: '<path d="M12 19V5m-6 6 6-6 6 6"/>',
  terminal: '<rect x="3" y="5" width="18" height="14" rx="2"/><path d="m7 9 3 3-3 3m6 0h4"/>',
  globe: '<circle cx="12" cy="12" r="9"/><path d="M3 12h18m-9-9c4 4.5 4 13.5 0 18-4-4.5-4-13.5 0-18z"/>',
  arrow: '<path d="m9 6 6 6-6 6"/>',
  chevron: '<path d="m6 9 6 6 6-6"/>',
  back: '<path d="m15 6-6 6 6 6"/>',
  shield: '<path d="M12 22c4-2 7-4.7 7-9V6l-7-3-7 3v7c0 4.3 3 7 7 9z"/><path d="m9.5 12 1.7 1.7 3.3-3.3"/>',
  check: '<path d="m5 12 4 4 10-10"/>',
  log: '<path d="M8 6h12M8 12h12M8 18h12M4 6h.01M4 12h.01M4 18h.01"/>',
  stack: '<path d="m12 3 9 5-9 5-9-5 9-5zm-8 9 8 5 8-5m-16 5 8 5 8-5"/>',
  gauge: '<path d="M4 17a8 8 0 1 1 16 0zM12 14l4-4"/><circle cx="12" cy="14" r="1"/>',
  copy: '<rect x="8" y="8" width="12" height="12" rx="2"/><path d="M16 8V6a2 2 0 0 0-2-2H6a2 2 0 0 0-2 2v8a2 2 0 0 0 2 2h2"/>',
  flask: '<path d="M9 3h6m-5 0v7l-5 8a2 2 0 0 0 2 3h10a2 2 0 0 0 2-3l-5-8V3M8 15h8"/>',
  alert: '<path d="M12 3 2.6 20h18.8L12 3zm0 7v4m0 3h.01"/>',
  file: '<path d="M13 3H6a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V10zm0 0v7h7M8 15h8"/>',
  save: '<path d="M4 7h16v12H4zm-1 0 2-4h14l2 4M9 12h6"/>'
};
const icon = name => `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${ICONS[name]}</svg>`;
const html = value => String(value).replace(/[&<>"']/g, character => ({"&":"&amp;", "<":"&lt;", ">":"&gt;", '"':"&quot;", "'":"&#39;"})[character]);
const $ = id => document.getElementById(id);
const num = value => new Intl.NumberFormat("en-US").format(value);
const clock = () => new Intl.DateTimeFormat("zh-CN", {hour: "2-digit", minute: "2-digit", hourCycle: "h23"}).format();
const bridge = window.webkit?.messageHandlers?.workbench;
const LIVE = window.praxisLiveMode === true;
const scroll = $("scroll");
const timeline = $("timeline");
const draft = $("draft");
const timers = new Map();
const copies = new Map([["result-code", EXAMPLE]]);
const reviewTabs = [["overview", "概览"], ["changes", "变更"], ["usage", "用量"]];
let shownThread = null;
let scrollSave = null;
let toastTimer = null;
let restoringEditor = false;
let state = restoreState();

function restoreState() {
  try {
    const stored = window.nativeWorkbenchState ?? JSON.parse(localStorage.getItem("praxis-preview-v1") || "null");
    if (stored?.version === 1 && (LIVE ? Array.isArray(stored.workspaces) :
        stored.threads.some(thread => thread.id === stored.active))) return stored;
  } catch (error) {
    console.warn("Could not load preview state", error);
  }
  return LIVE ? {version: 1, workspace: null, active: null, threads: [], workspaces: []} : seed();
}
function threadNow() { return state.threads.find(thread => thread.id === state.active); }
function workspaceFor(thread) {
  return (LIVE ? state.workspaces : WORKSPACES).find(workspace => workspace.id === thread.workspace);
}
function save() {
  if (bridge) {
    bridge.postMessage({action: "save", state: LIVE ? liveWindowState() : state});
  } else {
    try {
      localStorage.setItem("praxis-preview-v1", JSON.stringify(state));
      window.workbenchSaveStatus(true);
    } catch {
      window.workbenchSaveStatus(false);
    }
  }
}
window.workbenchSaveStatus = ok => {
  $("saved-status").innerHTML = icon(ok ? "save" : "alert") + (ok ? "草稿与进度保存在本机" : "本机保存失败");
};
window.workbenchCopyStatus = ok => toast(ok ? "已复制到剪贴板" : "复制失败，请拖选后按 ⌘C");

function toast(text) {
  clearTimeout(toastTimer);
  const element = $("toast");
  element.textContent = text;
  element.hidden = false;
  toastTimer = setTimeout(() => { element.hidden = true; }, 2400);
}
function announce(text) { $("announcement").textContent = text; }

function selectedHistory() {
  return selectionInside(timeline);
}
function selectionInside(node) {
  const selection = window.getSelection();
  return selection && !selection.isCollapsed &&
    [selection.anchorNode, selection.focusNode].some(endpoint => endpoint && node.contains(endpoint));
}
function nearEnd() {
  return scroll.scrollHeight - scroll.scrollTop - scroll.clientHeight < 64;
}
function captureAnchor(thread, updateFollow = true) {
  const top = scroll.getBoundingClientRect().top;
  const first = Array.from(timeline.children).find(node => node.getBoundingClientRect().bottom > top + 1);
  thread.anchor = first ? {id: first.id, offset: first.getBoundingClientRect().top - top} : null;
  if (updateFollow) thread.follow = nearEnd() && !selectedHistory();
}
function restoreAnchor(thread) {
  if (thread.follow) {
    scroll.scrollTop = scroll.scrollHeight;
    return;
  }
  const node = thread.anchor ? $(thread.anchor.id) : null;
  if (node) {
    scroll.scrollTop += node.getBoundingClientRect().top - scroll.getBoundingClientRect().top - thread.anchor.offset;
  }
}
function topLine() {
  const thread = threadNow();
  if (LIVE && thread?.hasOlder) {
    void loadOlder(thread);
    return;
  }
  scroll.scrollTop = 0;
  captureAnchor(thread);
  updateJump(thread);
  save();
}
function goLatest() {
  const thread = threadNow();
  thread.follow = true;
  thread.unread = false;
  restoreAnchor(thread);
  captureAnchor(thread);
  updateJump(thread);
  save();
}
function updateJump(thread) {
  const button = $("jump");
  button.hidden = (thread.follow && !thread.unread) || (nearEnd() && !thread.unread);
  button.innerHTML = icon("down") + (thread.unread ? " 有新输出 · 回到最新" : " 回到最新");
}

function captureEditor(thread) {
  thread.draft = draft.value;
  thread.caret = [draft.selectionStart, draft.selectionEnd, draft.selectionDirection];
  thread.editorScroll = draft.scrollTop;
  if (document.activeElement === draft) thread.focus = "editor";
}
function restoreEditor(thread, focus = true) {
  restoringEditor = true;
  draft.value = thread.draft;
  if (thread.focus === "editor" && focus) draft.focus({preventScroll: true});
  draft.setSelectionRange(...thread.caret);
  draft.scrollTop = thread.editorScroll || 0;
  restoringEditor = false;
}
function smartButtonFocus(event) {
  if (event.button === 0 && document.activeElement === draft &&
      event.target.closest("button") && !event.target.closest("#send")) {
    event.preventDefault();
  }
}

function statusMarkup(thread) {
  return `<span class="status ${thread.stage}"><i class="dot ${thread.stage}"></i>${STATUS[thread.stage]}</span>`;
}
function renderSidebar() {
  $("workspaces").innerHTML = (LIVE ? state.workspaces : WORKSPACES).map(workspace => {
    const current = workspace.id === state.workspace;
    return `<button class="side-row workspace-row" data-workspace="${html(workspace.id)}" aria-current="${current}"><span class="workspace-mark">${icon("folder")}</span><span class="side-title">${html(workspace.title)}</span>${current ? '<small>本机</small>' : ""}</button>`;
  }).join("");
  const threads = state.threads.filter(thread => thread.workspace === state.workspace && (!LIVE || !thread.trashedAt));
  $("conversation-label").innerHTML = `会话 <span>${String(threads.length).padStart(2, "0")}</span>`;
  $("sessions").innerHTML = threads.map(thread => {
    const row = `<button class="side-row session-row" title="${html(thread.title)} · ${STATUS[thread.stage]}" data-thread="${html(thread.id)}" aria-current="${thread.id === state.active}"><i class="dot ${thread.stage}"></i><span class="side-title">${html(thread.title)}</span><span class="session-meta-mini">${thread.unread ? "新输出" : html(thread.updated)}</span></button>`;
    return LIVE ? `<div class="session-entry">${row}<button class="session-menu" data-thread-menu="${html(thread.id)}" aria-label="${html(thread.title)}的会话操作" aria-haspopup="menu">${icon("more")}</button></div>` : row;
  }).join("");
  if (LIVE) renderTrash();
}
function renderHeader(thread) {
  const workspace = workspaceFor(thread);
  $("path").innerHTML = icon("folder") + `<span>${html(workspace.directory)}</span><span class="path-sep">/</span><span>${html(workspace.note)}</span>`;
  $("title").textContent = thread.title;
  $("title").title = thread.title;
  $("status").innerHTML = statusMarkup(thread);
  $("branch").innerHTML = workspace.branch ? icon("branch") + html(workspace.branch) : "";
  $("inspector-toggle").hidden = thread.inspector;
  $("inspector-toggle").setAttribute("aria-expanded", String(thread.inspector));
  $("inspector").hidden = !thread.inspector;
}

function toolButton(ref, inline = false, source = "") {
  const detail = DETAILS[ref];
  return `<button class="${inline ? "evidence-event" : "evidence-link"}" data-detail="${ref}" data-source="${source}" title="${html(detail.title)}"><span class="start">${icon(detail.icon)}</span><span class="text">${html(detail.title)}</span>${inline ? `<span class="mono">${detail.type}</span>` : ""}<span class="end">${icon("arrow")}</span></button>`;
}
function codebox(language, text, id) {
  copies.set(id, text);
  return `<div class="codebox"><div class="code-head"><span>${html(language)}</span><button class="copy" data-copy="${id}" title="复制完整内容">${icon("copy")} 复制</button></div><pre><code>${html(text)}</code></pre></div>`;
}
function getDecision(thread, request) {
  return thread.events.find(item => item.type === "decision" && item.turn === request.turn && item.request === request.seq);
}
function renderApproval(item, thread) {
  const snapshot = item.snapshot;
  const resolution = getDecision(thread, item);
  const current = thread.stage === "waiting" && thread.run?.id === item.turn && !resolution;
  const original = `data-turn="${item.turn}" data-request="${item.seq}"`;
  return `<div class="request"><div class="card-header">${icon("shield")} <span>工具执行审批</span><span class="card-ref">${html(item.turn)} / #${item.seq}</span></div>
    <p class="card-copy">${html(snapshot.reason)} ${html(snapshot.effects)}。</p>
    <code class="request-line">${html(snapshot.tool)} → ${html(snapshot.target)}</code>
    ${current ? `<div class="card-actions"><button class="action primary" data-decision="allow" ${original}>${icon("check")} 仅本次允许</button><button class="action" data-decision="deny" ${original}>拒绝</button><button class="action soft" data-detail="approval" data-source="${item.id}">请求详情 ${icon("arrow")}</button></div>` : `<div class="decision">${icon(resolution?.verdict === "allow" ? "check" : "shield")} ${resolution ? (resolution.verdict === "allow" ? "已允许本次请求" : "已拒绝本次请求") : "请求已结束"}<button class="action soft" data-detail="approval" data-source="${item.id}">查看原请求 ${icon("arrow")}</button></div>`}
  </div>`;
}
function renderEvent(item, thread) {
  if (LIVE && item.raw && !["message", "stream"].includes(item.type)) return renderRuntimeItem(item, thread);
  if (item.type === "message" || item.type === "stream") {
    const user = item.role === "user";
    const attachments = user ? item.raw?.payload.attachments : null;
    const files = attachments?.length
      ? `<div class="message-attachments">${attachments.map(({name}) => `<span>${html(name)}</span>`).join("")}</div>`
      : "";
    const body = item.type === "stream"
      ? `<div class="assistant-message"><span class="live-copy"></span></div>`
      : user ? `<div class="user-message">${html(item.text)}${files}</div>`
        : item.raw?.payload.content_html
          ? `<div class="assistant-message markdown-body">${item.raw.payload.content_html}</div>`
          : `<div class="assistant-message">${LIVE ? liveMessageBody(item.text, item.id) : item.text.split("\n\n").map(paragraph => `<p>${html(paragraph)}</p>`).join("")}</div>`;
    return `<div class="message-head"><span class="avatar ${user ? "" : "agent"}">${user ? "你" : icon("mark")}</span><span>${user ? "你" : "Praxis"}</span><time>${html(item.time)}</time></div>${body}${item.code ? codebox("Python", item.code, thread.id + "-" + item.id) : ""}`;
  }
  if (item.type === "evidence") {
    return `<div class="${item.refs.length > 1 ? "inline-pair" : ""}">${item.refs.map(ref => toolButton(ref, true, item.id)).join("")}</div>`;
  }
  if (item.type === "approval") return renderApproval(item, thread);
  if (item.type === "failure") {
    const retryable = thread.stage === "failed" && thread.run?.id === item.turn;
    return `<div class="failure-card"><div class="card-header">${icon("alert")} 回归测试失败 <span class="card-ref">${html(item.turn)}</span></div><p class="card-copy">${html(item.reason)}</p><div class="card-actions">${retryable ? `<button class="action primary" data-recover="${item.turn}">从失败点恢复</button>` : ""}<button class="action soft" data-detail="failedTest" data-source="${item.id}">查看失败证据 ${icon("arrow")}</button></div></div>`;
  }
  if (item.type === "recovery") return `<div class="recovery-card"><div class="card-header">${icon("check")} 已恢复原轮次 <span class="card-ref">${html(item.turn)}</span></div><p class="card-copy">${html(item.text)}</p></div>`;
  if (item.type === "interrupted") {
    const resumable = thread.stage === "interrupted" && thread.run?.id === item.turn &&
      thread.events.findLast(entry => entry.type === "interrupted" && entry.turn === item.turn) === item;
    return `<div class="failure-card"><div class="card-header">${icon("alert")} 样例执行已暂停 <span class="card-ref">${html(item.turn)}</span></div><p class="card-copy">已保存本轮输出和执行位置。</p>${resumable ? `<div class="card-actions"><button class="action primary" data-recover="${item.turn}">继续本轮</button></div>` : ""}</div>`;
  }
  if (item.type === "result") {
    return `<div class="result-card"><div class="card-header">${icon("check")} ${html(item.title)} <span class="card-ref">${html(item.turn)}</span></div><p class="card-copy">${html(item.text)}</p>${item.review ? '<div class="card-actions"><button class="action" data-tab="changes">审查文件 Diff</button><button class="action soft" data-detail="tests">查看测试证据 →</button></div>' : ""}</div>`;
  }
  return "";
}

function displayItem(item) { return !["decision", "statusItem"].includes(item.type); }
function updateEvent(node, item, thread) {
  const live = node.querySelector(".live-copy");
  if (item.type === "stream") {
    if (live) {
      if (!live.firstChild) live.append(document.createTextNode(""));
      const text = live.firstChild;
      if (item.text.startsWith(text.data)) text.appendData(item.text.slice(text.length));
      else text.data = item.text;
      return;
    }
  }
  const revision = item.type + (item.type === "approval"
    ? ":" + (LIVE ? approvalRevision(item, thread) :
        getDecision(thread, item)?.verdict ?? (thread.stage === "waiting" && thread.run?.id === item.turn))
    : ["failure", "interrupted"].includes(item.type) ? ":" + (thread.stage + ":" + thread.run?.id) : "");
  if (node.dataset.revision === revision) return;
  if (item.type === "message" && live) {
    if (LIVE && !selectionInside(node)) {
      node.innerHTML = renderEvent(item, thread);
    } else {
      live.classList.remove("live-copy");
      if (item.code) node.insertAdjacentHTML("beforeend", codebox("Python", item.code, thread.id + "-" + item.id));
      if (LIVE) node.dataset.pendingFormat = "true";
    }
  } else {
    node.innerHTML = renderEvent(item, thread);
  }
  if (item.type === "stream") node.querySelector(".live-copy").textContent = item.text;
  decorateMarkdownCode(node);
  node.dataset.revision = revision;
}
function decorateMarkdownCode(node) {
  node.querySelectorAll(".markdown-body pre > code").forEach((code, index) => {
    const id = node.id + "-markdown-" + index;
    const wrapper = document.createElement("div");
    wrapper.innerHTML = codebox(code.className.replace(/^language-/u, "") || "代码", code.textContent, id);
    code.parentElement.replaceWith(wrapper.firstElementChild);
  });
}
function renderTimeline(thread, {reset = false, countUnread = false} = {}) {
  if (reset) timeline.replaceChildren();
  const entries = LIVE ? liveEntries(thread) : thread.events.filter(displayItem);
  if (!entries.length) {
    timeline.innerHTML = '<div class="empty"><strong>开始一个任务</strong>描述你想完成的工作。计划、审批和审查结果会按顺序出现在这里。</div>';
    updateJump(thread);
    return;
  }
  timeline.querySelector(".empty")?.remove();
  if (countUnread && !thread.follow) thread.unread = true;
  let next = timeline.firstElementChild;
  for (const item of entries) {
    let node = $(item.id);
    if (!node) {
      node = document.createElement("article");
      node.id = item.id;
      node.className = "event";
      node.dataset.turn = item.turn || "";
    }
    if (node !== next) timeline.insertBefore(node, next);
    next = node.nextElementSibling;
    updateEvent(node, item, thread);
  }
  while (next) {
    const old = next;
    next = old.nextElementSibling;
    old.remove();
  }
  restoreAnchor(thread);
  updateJump(thread);
}
function followStream(thread, item) {
  if (state.active !== thread.id) {
    if (!thread.unread) {
      thread.unread = true;
      renderSidebar();
    }
    return;
  }
  if (selectedHistory()) thread.follow = false;
  const node = $(item.id);
  if (node) updateEvent(node, item, thread);
  if (thread.follow) {
    scroll.scrollTop = scroll.scrollHeight;
  } else {
    thread.unread = true;
  }
  updateJump(thread);
}

function heading(iconName, text, trailing = "") {
  return `<h3 class="panel-heading">${icon(iconName)} ${text}${trailing ? `<small>${trailing}</small>` : ""}</h3>`;
}
function latestEvidence(thread) {
  const items = thread.events.filter(item => item.turn === thread.run?.id && item.type === "evidence");
  return items.flatMap(item => item.refs.map(ref => toolButton(ref, false, item.id))).join("");
}
function planHTML(thread) {
  if (!thread.run) return '<p class="description">发起任务后显示代理的计划。</p>';
  const completed = ({inspect: 0, approval: 1, verify: 2, "test-failed": 2, done: 3})[thread.run.phase] ?? 1;
  return heading("log", "执行计划", `${completed} / 3`) + "<ol class=\"plan\">" + STEPS.map((text, index) => {
    const done = index < completed;
    const current = index === completed && !["stopped", "interrupted"].includes(thread.stage);
    const stateText = done ? "完成" : !current ? "待开始" : ({waiting:"待审批", failed:"失败", running:"进行中"})[thread.stage] || "待继续";
    return `<li class="${done ? "done" : current ? "current" : "pending"}"><span class="plan-mark">${done ? icon("check") : index + 1}</span><span>${text}</span><small>${stateText}</small></li>`;
  }).join("") + "</ol>";
}
function usageRatio(call) {
  if (call.source !== "provider" || call.input === 0) return null;
  return Math.round(100 * call.cached / call.input);
}
function usageBar(ratio) {
  return ratio === null ? "" : `<div class="cachebar" role="meter" aria-label="缓存命中率" aria-valuenow="${ratio}" aria-valuemin="0" aria-valuemax="100"><i style="width:${ratio}%"></i></div>`;
}
function overviewHTML(thread) {
  const evidence = latestEvidence(thread);
  const approval = [...thread.events].reverse().find(item => item.type === "approval" && item.turn === thread.run?.id);
  const call = thread.run?.requests.at(-1);
  const ratio = call ? usageRatio(call) : null;
  return `<section class="panel-section">${planHTML(thread)}</section>
    <section class="panel-section">${heading("stack", "工具与网页证据")}${evidence || approval ? `<div class="panel-card">${evidence}${approval ? `<button class="evidence-link" data-detail="approval" data-source="${approval.id}"><span class="start">${icon("shield")}</span><span>审批记录 · #${approval.seq}</span><span class="end">${icon("arrow")}</span></button>` : ""}</div>` : '<p class="description">本轮暂时没有证据。</p>'}</section>
    <section class="panel-section">${heading("gauge", "最近一次模型请求")}${call ? `<div class="panel-card preview-call"><div class="between"><strong>第 ${call.attempt} 次请求</strong><span>${call.source === "provider" ? "供应商返回 · 样例" : "本地估算 · 样例"}</span></div><div class="between"><span>输入 <strong class="mono">${num(call.input)}</strong></span><span>输出 <strong class="mono">${num(call.output)}</strong></span></div><div class="between"><span>缓存命中</span><strong class="mono">${ratio === null ? "未知" : num(call.cached) + " / " + ratio + "%"}</strong></div>${usageBar(ratio)}</div>` : '<p class="description">请求结束后显示用量。</p>'}</section>`;
}
function changesHTML(thread) {
  const run = thread.run;
  const review = thread.events.some(item => item.type === "result" && item.review && item.turn === run?.id);
  if (!review) {
    return `<section class="panel-section">${heading("file", "文件变更")}<p class="description">本轮尚无可审查的文件变更。</p></section>${run?.phase === "test-failed" ? `<section class="panel-section">${heading("flask", "验证结果")}<div class="panel-card">${toolButton("failedTest")}</div></section>` : ""}`;
  }
  return `<section class="panel-section">${heading("file", "文件 Diff", "2 个文件")}<div class="panel-card">${DIFF.map((file, index) => `<button class="evidence-link" data-detail="diff-${index}" title="${html(file.path)}"><span class="start">${icon("file")}</span><span class="mono">${html(file.path)}</span><span class="end change-stats"><b class="plus">+${file.add}</b><b class="minus">−${file.remove}</b></span></button>`).join("")}</div></section>
  <section class="panel-section">${heading("flask", "验证结果")}<div class="panel-card">${toolButton("tests")}${run.recovered ? toolButton("failedTest") : ""}</div><p class="description">10 项测试通过 · 退出码 0 · 样例</p></section>`;
}
function usageHTML(thread) {
  const calls = thread.run?.requests || [];
  if (!calls.length) return '<p class="description">本轮还没有已完成的模型请求。</p>';
  return `<section class="panel-section">${heading("gauge", "逐次模型用量", `${calls.length} 次`)}<p class="description">每次模型响应单独计数。缓存命中属于输入 token；样例展示供应商返回与本地估算两种口径。</p>
  ${calls.map(call => {
    const ratio = usageRatio(call);
    return `<article class="call"><h3 class="between"><span>第 ${call.attempt} 次请求</span><span class="mono">#${call.attempt.toString().padStart(2, "0")}</span></h3><dl class="details-meta">
    <dt>来源</dt><dd>${call.source === "provider" ? "供应商返回 · 样例" : "本地估算 · 样例"}</dd>
    <dt>输入 / 输出</dt><dd class="mono">${num(call.input)} / ${num(call.output)}</dd>
    <dt>缓存命中</dt><dd class="mono">${ratio === null ? "未知" : `${num(call.cached)} · ${ratio}%`}</dd>
    <dt>总量</dt><dd class="mono">${num(call.input + call.output)} tokens</dd></dl>${usageBar(ratio)}</article>`;
  }).join("")}</section>`;
}
function detailHTML(thread) {
  const {key, source} = thread.detail;
  const back = `<button class="utility" data-back>${icon("back")} 返回${reviewTabs.find(([tab]) => tab === thread.detailFrom)?.[1] ?? "概览"}</button>`;
  if (key === "approval") {
    const item = thread.events.find(entry => entry.id === source && entry.type === "approval");
    if (!item) return back + '<p class="description">找不到审批原始记录。</p>';
    const decision = getDecision(thread, item);
    const pause = thread.events.find(entry => entry.type === "statusItem" && entry.turn === item.turn && entry.request === item.seq);
    return back + `<h3 class="detail-title">工具执行审批</h3><p class="description">${html(item.snapshot.reason)}</p><dl class="details-meta"><dt>会话</dt><dd class="mono">${thread.id}</dd><dt>轮次</dt><dd class="mono">${html(item.turn)}</dd><dt>请求序号</dt><dd class="mono">#${item.seq}</dd><dt>暂停序号</dt><dd class="mono">#${pause?.seq ?? "—"}</dd><dt>工具</dt><dd class="mono">${html(item.snapshot.tool)}</dd><dt>写入目标</dt><dd class="mono">${html(item.snapshot.target)}</dd><dt>影响范围</dt><dd>${html(item.snapshot.effects)}</dd><dt>参数摘要</dt><dd class="mono">${html(item.snapshot.digest)}</dd><dt>结果</dt><dd>${decision ? (decision.verdict === "allow" ? "仅本次允许" : "拒绝") : "等待处理"}${decision ? ` · 决定 #${decision.seq}` : ""}</dd></dl><button class="action" data-locate="${item.id}">定位原请求</button>`;
  }
  if (key.startsWith("diff-")) {
    const file = DIFF[Number(key.slice(5))];
    if (!file) return back;
    copies.set(key, file.lines.join("\n"));
    return back + `<h3 class="detail-title">文件 Diff</h3><p class="description mono">${html(file.path)}</p><div class="between"><span class="change-stats"><b class="plus">+${file.add}</b><b class="minus">−${file.remove}</b></span><button class="utility" data-copy="${key}">${icon("copy")} 复制 Diff</button></div><div class="diff">${file.lines.map(line => `<div class="${line.startsWith("+") ? "plus" : line.startsWith("-") ? "minus" : ""}">${html(line)}</div>`).join("")}</div>`;
  }
  const detail = DETAILS[key];
  if (!detail) return back;
  const original = thread.events.find(entry => entry.id === source) ??
    thread.events.findLast(entry => entry.type === "evidence" && entry.refs.includes(key) && entry.turn === thread.run?.id);
  return back + `<h3 class="detail-title">${html(detail.title)}</h3><p class="description">${html(detail.description)}</p><dl class="details-meta"><dt>工具</dt><dd class="mono">${html(detail.tool)}</dd><dt>${key === "web" ? "最终 URL" : "执行目标"}</dt><dd class="mono">${html(detail.target)}</dd><dt>取得时间</dt><dd>${html(original?.time ?? thread.updated)} · 样例</dd><dt>耗时</dt><dd class="mono">${detail.duration}</dd>${original ? `<dt>来源条目</dt><dd class="mono">#${original.seq}</dd>` : ""}</dl>${codebox(detail.language, detail.text, "evidence-" + key)}${original ? `<button class="action" data-locate="${original.id}">定位到时间线</button>` : ""}`;
}
function renderPanel(thread) {
  if (!thread.inspector) return;
  const tabs = $("tabs");
  const panel = $("panel");
  $("inspector").classList.toggle("review-wide", LIVE && thread.view === "changes");
  tabs.innerHTML = reviewTabs.map(([view, text]) =>
    `<button class="tab" id="tab-${view}" role="tab" aria-controls="panel" aria-selected="${thread.view === view}" tabindex="${thread.view === view ? "0" : "-1"}" data-tab="${view}">${text}</button>`).join("");
  panel.setAttribute("aria-labelledby", "tab-" + thread.view);
  panel.innerHTML = LIVE ? livePanel(thread) : thread.detail ? detailHTML(thread) :
    ({overview: overviewHTML, changes: changesHTML, usage: usageHTML})[thread.view](thread);
}
function renderComposer(thread) {
  $("mode").value = thread.mode;
  $("scenario").value = thread.scenario;
  const pending = ["running", "waiting", "interrupted"].includes(thread.stage);
  $("mode").disabled = pending;
  $("scenario").disabled = pending;
  $("send").disabled = pending || !draft.value.trim();
  $("stop").hidden = thread.stage !== "running";
  const idleNote = {
    manual: "编辑工作区外的文件或使用互联网时先请求批准。",
    auto: "规则允许的操作直接执行，需要确认的操作会请求批准。",
    full: "文件与联网工具直接执行，仍受 macOS 和已配置规则约束。",
  }[thread.mode];
  $("composer-note").textContent = ({
    running: "本轮正在执行，草稿可继续编辑。",
    waiting: "处理本轮请求后，可以发送草稿。",
    interrupted: "恢复未完成轮次后，可以发送草稿。"
  })[thread.stage] ?? idleNote;
  if (LIVE) updateLiveComposer(thread);
}
window.workbenchFlashReviewChanged = enabled => {
  window.praxisFlashReviewEnabled = enabled;
  const control = $("flash-review");
  if (control) {
    control.checked = enabled;
    void refreshFlashReviewStatus();
  }
  const thread = threadNow();
  if (thread) renderComposer(thread);
};
function focusID(node) {
  if (!node || !node.matches("button")) return null;
  if (node.id) return "#" + CSS.escape(node.id);
  const attributes = ["workspace", "thread", "tab", "detail", "source", "request", "decision", "recover",
    "locate", "copy", "back", "stop", "diff-scope", "review-turn", "refresh-diff", "revise-hunk", "file-index"];
  const identity = attributes.filter(key => node.hasAttribute("data-" + key))
    .map(key => `[data-${key}="${CSS.escape(node.getAttribute("data-" + key))}"]`).join("");
  if (!identity) return null;
  const area = node.closest("#panel, #tabs, #timeline, #sessions, #workspaces");
  return (area ? "#" + area.id + " " : "") + "button" + identity;
}
function paint({reset = false, countUnread = false, panelTop = false} = {}) {
  const thread = threadNow();
  if (LIVE && !thread) { showEmptyLive(); return; }
  const active = document.activeElement;
  const focusKey = focusID(active);
  const previousPanelTop = $("panel").scrollTop;
  if (shownThread !== thread.id) {
    shownThread = thread.id;
    reset = true;
    restoreEditor(thread);
  } else if (selectedHistory()) {
    // Keep native text selections intact while a stream grows at the end.
    thread.follow = false;
  }
  renderHeader(thread);
  renderTimeline(thread, {reset, countUnread});
  if (LIVE) renderTerminalUsage(thread);
  renderSidebar();
  renderComposer(thread);
  renderPanel(thread);
  $("panel").scrollTop = panelTop || reset ? 0 : previousPanelTop;
  if (active !== draft && document.activeElement !== draft && focusKey && !document.contains(active)) {
    const replacement = document.querySelector(focusKey);
    if (replacement && !replacement.closest("[hidden]")) replacement.focus({preventScroll: true});
  }
}
function changeThread(id) {
  if (id === state.active) return;
  const target = state.threads.find(thread => thread.id === id);
  if (!target || (LIVE && target.trashedAt)) return;
  const previous = threadNow();
  if (previous) {
    captureEditor(previous);
    captureAnchor(previous);
  }
  state.workspace = target.workspace;
  state.lastThread ??= {};
  if (previous) state.lastThread[previous.workspace] = previous.id;
  state.lastThread[target.workspace] = target.id;
  state.active = id;
  paint({reset: true});
  if (LIVE) {
    loadModelChoices();
    void refreshLiveThread(target);
  }
  if (target.focus !== "editor" && document.activeElement === draft) {
    const row = document.querySelector(`[data-thread="${CSS.escape(target.id)}"]`);
    row?.focus({preventScroll: true});
  }
  save();
}
function newThread() {
  if (LIVE) { createLiveThread(); return; }
  const thread = makeThread("T-" + (++state.count), state.workspace, "新会话", clock());
  state.threads.unshift(thread);
  thread.focus = "editor";
  changeThread(thread.id);
}
function switchWorkspace(id) {
  if (LIVE) { switchLiveWorkspace(id); return; }
  if (id === state.workspace) return;
  const thread = state.threads.find(entry => entry.id === state.lastThread?.[id]) ??
    state.threads.find(entry => entry.workspace === id);
  if (thread) changeThread(thread.id);
}

function selectTab(view, focusTab = false) {
  const thread = threadNow();
  captureAnchor(thread);
  thread.inspector = true;
  thread.view = view;
  thread.detail = null;
  if (LIVE && view === "changes" &&
      (thread.diffScope === "workspace" ? !thread.diff :
        thread.turnReview?.turn !== (thread.selectedReviewTurn ?? thread.reviewTurn))) void loadLiveDiff(thread);
  paint({panelTop: true});
  if (focusTab) $("tab-" + view)?.focus({preventScroll: true});
  save();
}
function showDetail(key, source = "") {
  const thread = threadNow();
  captureAnchor(thread);
  thread.inspector = true;
  thread.detailFrom = thread.view;
  thread.detail = {key, source};
  const focusPanel = document.activeElement !== draft;
  paint({panelTop: true});
  if (focusPanel) $("panel").focus({preventScroll: true});
  save();
}
function toggleInspector(open) {
  const thread = threadNow();
  captureAnchor(thread);
  const focusInInspector = $("inspector").contains(document.activeElement);
  const focusOnToggle = document.activeElement === $("inspector-toggle");
  thread.inspector = open;
  paint();
  if ((!open && focusInInspector) || (open && focusOnToggle)) {
    $(open ? "inspector-close" : "inspector-toggle").focus({preventScroll: true});
  }
  save();
}
function locate(id) {
  const node = $(id);
  if (!node) return;
  node.scrollIntoView({block: "center", behavior: "instant"});
  node.classList.add("flash");
  setTimeout(() => node.classList.remove("flash"), 1100);
  captureAnchor(threadNow());
  updateJump(threadNow());
  save();
}
async function copyText(id) {
  const text = copies.get(id);
  if (typeof text !== "string") return;
  if (bridge) {
    bridge.postMessage({action: "copy", text});
  } else {
    const active = document.activeElement;
    try {
      if (navigator.clipboard) {
        await navigator.clipboard.writeText(text);
      } else {
        const temp = document.createElement("textarea");
        temp.value = text;
        temp.setAttribute("class", "visually-hidden");
        document.body.append(temp);
        temp.select();
        const copied = document.execCommand("copy");
        temp.remove();
        active?.focus({preventScroll: true});
        if (!copied) throw new Error("Clipboard unavailable");
      }
      window.workbenchCopyStatus(true);
    } catch {
      window.workbenchCopyStatus(false);
    }
  }
}

$("create").innerHTML = icon("plus") + '新建任务 <span class="key">⌘ N</span>';
$("earlier").innerHTML = icon("up") + "最早消息";
$("inspector-toggle").innerHTML = icon("panel") + "检查台";
$("inspector-close").innerHTML = icon("panel");
$("mode-icon").innerHTML = icon("shield");
$("send").innerHTML = icon("send");
$("saved-status").innerHTML = icon("save") + "本机草稿与进度";
$("jump").addEventListener("click", goLatest);
$("earlier").addEventListener("click", topLine);
$("create").addEventListener("click", newThread);
$("inspector-toggle").addEventListener("click", () => toggleInspector(true));
$("inspector-close").addEventListener("click", () => toggleInspector(false));
document.addEventListener("mousedown", smartButtonFocus);
document.addEventListener("keydown", event => {
  if (event.key.toLowerCase() === "n" && event.metaKey && !event.shiftKey && !event.altKey) {
    event.preventDefault();
    newThread();
  }
  if (event.key === "Enter" && event.metaKey && document.activeElement === draft && !event.isComposing) {
    event.preventDefault();
    $("composer").requestSubmit();
  }
  if (event.target.closest("[role=tablist]") && ["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) {
    event.preventDefault();
    const index = reviewTabs.findIndex(([tab]) => tab === threadNow().view);
    const keys = {ArrowLeft: (index + 2) % 3, ArrowRight: (index + 1) % 3, Home: 0, End: 2};
    selectTab(reviewTabs[keys[event.key]][0], true);
  }
});
document.addEventListener("click", event => {
  const button = event.target.closest("button");
  if (!button) return;
  const data = button.dataset;
  if (LIVE && "openSearchSettings" in data) {
    void showSettings("search");
    return;
  }
  if (LIVE && handleLiveAction(data, button)) return;
  if (data.thread) changeThread(data.thread);
  if (data.workspace) switchWorkspace(data.workspace);
  if (data.tab) selectTab(data.tab, button.getAttribute("role") === "tab" && document.activeElement !== draft);
  if (data.detail) showDetail(data.detail, data.source);
  if ("back" in data) selectTab(threadNow().detailFrom);
  if (data.locate) locate(data.locate);
  if (data.copy) void copyText(data.copy);
  if (data.decision) decide(data.turn, Number(data.request), data.decision);
  if (data.recover) recover(data.recover);
  if ("stop" in data) stop();
});
$("composer").addEventListener("submit", event => {
  event.preventDefault();
  if (LIVE) void submitLive();
  else start();
});
for (const type of ["input", "select", "keyup", "pointerup", "focus", "scroll"]) {
  draft.addEventListener(type, () => {
    if (restoringEditor || !threadNow()) return;
    const thread = threadNow();
    captureEditor(thread);
    if (type === "input") renderComposer(threadNow());
    if (LIVE && type === "input") queueLiveDraft(thread);
    save();
  });
}
$("mode").addEventListener("change", () => {
  if (LIVE) {
    void selectLiveMode($("mode").value);
    return;
  }
  threadNow().mode = $("mode").value;
  renderComposer(threadNow());
  save();
});
$("scenario").addEventListener("change", () => {
  threadNow().scenario = $("scenario").value;
  save();
});
scroll.addEventListener("scroll", () => {
  const thread = threadNow();
  if (!thread) return;
  captureAnchor(thread);
  if (nearEnd() && thread.follow) thread.unread = false;
  updateJump(thread);
  clearTimeout(scrollSave);
  scrollSave = setTimeout(save, 180);
});
document.addEventListener("selectionchange", () => {
  if (document.activeElement === draft && threadNow()) {
    captureEditor(threadNow());
    save();
  }
  if (selectedHistory() && threadNow()) captureAnchor(threadNow());
  if (LIVE && threadNow() && !selectedHistory()) {
    const thread = threadNow();
    for (const node of timeline.querySelectorAll("[data-pending-format]")) {
      const item = thread.events.find(entry => entry.id === node.id);
      if (item) {
        captureAnchor(thread);
        node.innerHTML = renderEvent(item, thread);
        decorateMarkdownCode(node);
        restoreAnchor(thread);
      }
      delete node.dataset.pendingFormat;
    }
  }
});
window.addEventListener("pagehide", () => {
  if (threadNow()) {
    captureEditor(threadNow());
    captureAnchor(threadNow());
  }
  save();
});

const INTRO = [
  "我先检查会话输出的追加路径和历史视口。",
  "正在核对滚轮和拖选是否能独立于流式渲染工作。",
  "发现自动跟随条件覆盖了用户浏览旧内容的状态。"
];
const VERIFY = [
  "已保留当前阅读锚点。只有接近尾部且没有文字选区时，视口才继续跟随输出。",
  "现在检查长回复末尾、代码复制和回归测试。"
];
const MAIN_TEXT = "修复已进入审查。你可以打开两个文件的 Diff，并核对测试命令、退出码和输出。";

function start() {
  const thread = threadNow();
  const input = draft.value.trim();
  if (!input || ["running", "waiting", "interrupted"].includes(thread.stage)) return;
  if (!thread.turnCount && thread.title === "新会话") {
    const first = [...input.split("\n")[0]];
    thread.title = first.slice(0, 23).join("") + (first.length > 23 ? "…" : "");
  }
  thread.updated = clock();
  newRun(thread, "inspect");
  event(thread, "message", {role: "user", text: input});
  thread.draft = "";
  thread.caret = [0, 0, "none"];
  thread.editorScroll = 0;
  thread.focus = "editor";
  restoreEditor(thread);
  thread.follow = true;
  thread.unread = false;
  thread.view = "overview";
  thread.detail = null;
  thread.stage = "running";
  announce("任务已发起");
  stream(thread, INTRO, finishInspection);
}
function stream(thread, chunks, finish, delay = 610) {
  const item = event(thread, "stream", {role: "assistant", text: ""});
  thread.run.streamOffset = 0;
  thread.run.streamItem = item.id;
  thread.run.streamStarted = true;
  updateThread(thread, true);
  driveStream(thread, item, chunks, finish, delay);
}
function driveStream(thread, item, chunks, finish, delay) {
  const turn = thread.run.id;
  const step = () => {
    if (thread.stage !== "running" || thread.run.id !== turn) return;
    const offset = thread.run.streamOffset;
    if (offset === chunks.length) {
      timers.delete(thread.id);
      item.type = "message";
      thread.run.streamStarted = false;
      delete thread.run.streamItem;
      finish(thread, item);
      return;
    }
    item.text += (offset === 0 ? "" : "\n\n") + chunks[offset];
    thread.run.streamOffset += 1;
    followStream(thread, item);
    save();
    timers.set(thread.id, setTimeout(step, delay));
  };
  timers.set(thread.id, setTimeout(step, delay));
}
function updateThread(thread, newOutput = false) {
  if (state.active === thread.id) {
    paint({countUnread: newOutput});
  } else {
    if (newOutput) thread.unread = true;
    renderSidebar();
  }
  save();
}
function finishInspection(thread) {
  event(thread, "evidence", {refs: ["read", "web"]});
  thread.run.requests.push(usage(1, 2184, 382, 1536));
  if (thread.run.scenario === "long") {
    thread.run.phase = "long";
    const paragraphs = longParagraphs().split("\n\n");
    stream(thread, ["长回复样例 · 开始", ...paragraphs, "长回复样例 · 结束"], finishLong, 260);
  } else if (thread.run.mode === "auto" && !workspaceFor(thread).requiresApproval) {
    beginVerification(thread);
  } else {
    thread.run.phase = "approval";
    requestApproval(thread);
    thread.stage = "waiting";
    if (state.active === thread.id) announce("等待工具执行审批");
    updateThread(thread, true);
  }
}
function finishLong(thread, item) {
  item.code = EXAMPLE;
  thread.run.requests.push(usage(2, 3825, 4510, 0, "estimated"));
  thread.run.phase = "done";
  thread.stage = "completed";
  event(thread, "result", {title: "长回复已完整保留", text: "你可以从最早消息滚动回来，再拖选或复制正文和代码。"});
  updateThread(thread, true);
}
function decide(turn, requestSeq, verdict) {
  const thread = threadNow();
  const request = thread.events.find(item => item.type === "approval" && item.seq === requestSeq && item.turn === turn);
  const tail = thread.events.at(-1);
  if (!request || thread.stage !== "waiting" || thread.run?.id !== turn || getDecision(thread, request) ||
      tail?.type !== "statusItem" || tail.turn !== turn || tail.request !== requestSeq) {
    toast("此审批已失效，请核对当前请求。");
    return;
  }
  event(thread, "decision", {request: request.seq, pause: tail.seq, verdict});
  if (verdict === "deny") {
    thread.run.phase = "denied";
    thread.stage = "stopped";
    event(thread, "result", {title: "已按你的决定停止", text: "本次请求未执行。工具证据和审批结果保留在原轮次。"});
    announce("已拒绝工具执行");
    updateThread(thread, true);
    return;
  }
  announce("已允许本次请求，继续执行");
  beginVerification(thread);
}
function beginVerification(thread) {
  thread.stage = "running";
  thread.run.phase = "verify";
  stream(thread, VERIFY, finishVerification, 780);
}
function finishVerification(thread) {
  const run = thread.run;
  run.requests.push(usage(run.requests.length + 1, 2632, 618, 2048));
  if (run.scenario === "failure" && !run.recovered) {
    event(thread, "evidence", {refs: ["failedTest"]});
    run.phase = "test-failed";
    thread.stage = "failed";
    event(thread, "failure", {reason: "回归测试退出码为 1，阅读锚点断言失败。"});
    if (state.active === thread.id) announce("回归测试失败，可从失败点恢复");
  } else {
    event(thread, "evidence", {refs: ["tests"]});
    run.phase = "done";
    thread.stage = "completed";
    event(thread, "message", {role: "assistant", text: MAIN_TEXT, code: EXAMPLE});
    event(thread, "result", {title: "验证已完成", text: "2 个文件可审查，10 项回归测试通过。", review: true});
    if (state.active === thread.id) announce("验证已完成，可以审查变更");
  }
  updateThread(thread, true);
}
function recover(turn) {
  const thread = threadNow();
  if (thread.run?.id !== turn || !["failed", "interrupted"].includes(thread.stage)) return;
  const wasFailed = thread.stage === "failed";
  event(thread, "recovery", {text: wasFailed ? "保留失败日志，使用同一轮次再次验证阅读锚点。" : "读取已保存的进度，继续当前阶段。"});
  thread.stage = "running";
  announce("正在恢复同一轮次");
  if (wasFailed) {
    thread.run.recovered = true;
    beginVerification(thread);
    return;
  }
  const item = thread.events.find(entry => entry.id === thread.run.streamItem);
  if (!item || item.type !== "stream") {
    thread.stage = "stopped";
    updateThread(thread, true);
    return;
  }
  const phase = thread.run.phase;
  const chunks = phase === "long" ? ["长回复样例 · 开始", ...longParagraphs().split("\n\n"), "长回复样例 · 结束"] :
    phase === "inspect" ? INTRO : VERIFY;
  const finish = phase === "long" ? finishLong : phase === "inspect" ? finishInspection : finishVerification;
  updateThread(thread, true);
  driveStream(thread, item, chunks, finish, phase === "long" ? 260 : 610);
}
function stop() {
  const thread = threadNow();
  if (thread.stage !== "running") return;
  clearTimeout(timers.get(thread.id));
  timers.delete(thread.id);
  thread.stage = "interrupted";
  event(thread, "interrupted");
  announce("执行已暂停，可以恢复");
  updateThread(thread, true);
}

if (LIVE) {
  bootstrapLive();
} else {
  $("window-state").hidden = false;
  for (const thread of state.threads) {
    if (thread.stage === "running") {
      thread.stage = "interrupted";
      event(thread, "interrupted");
    }
  }
}
paint();
save();
