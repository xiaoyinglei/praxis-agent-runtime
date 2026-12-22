"use strict";

const WORKSPACES = [
  {id: "praxis", title: "Praxis", branch: "codex/praxis-phase7-token", directory: "RAG学习", note: "阶段 7 试用工作树"},
  {id: "lab", title: "交互实验室", branch: "preview/transcript", directory: "工作台实验", note: "样例工作区", requiresApproval: true}
];
const STEPS = ["定位滚动与选区行为", "调整历史视口与跟随策略", "运行回归测试并审查"];
const APPROVAL = {
  tool: "apply_patch", target: "preview/transcript.py · tests/test_transcript.py", effects: "写入样例工作区 · 2 个文件",
  digest: "f79be8b4…81f2", reason: "本轮申请更新历史视口的跟随条件。"
};
const COMMAND = "uv run pytest tests/test_transcript.py -q";
const EXAMPLE = [
  "def should_follow(distance_from_end: int, selection_active: bool) -> bool:",
  "    if selection_active:",
  "        return False",
  "    return distance_from_end <= 64"
].join("\n");
const DIFF = [
  {path: "preview/transcript.py", add: 4, remove: 1, lines: [
    "@@ -48,4 +48,7 @@",
    " def should_follow(distance_from_end, selection_active):",
    "-    return True",
    "+    if selection_active:",
    "+        return False",
    "+    return distance_from_end <= 64",
    "+",
    " def keep_reading_anchor(events):"
  ]},
  {path: "tests/test_transcript.py", add: 6, remove: 0, lines: [
    "@@ -73,2 +73,8 @@",
    "     assert should_follow(0, False)",
    "+",
    "+def test_history_selection_blocks_follow():",
    "+    assert not should_follow(0, True)",
    "+",
    "+def test_scrolled_reader_stays_put():",
    "+    assert not should_follow(320, False)"
  ]}
];
const DETAILS = {
  read: {icon: "terminal", type: "工具", title: "读取视口代码", tool: "read_file", target: "preview/transcript.py", duration: "180 ms", description: "定位追加输出后自动移动滚动位置的调用点。", language: "Python", text: "# 样例读取结果 · preview/transcript.py\ndef append_message(message):\n    viewport.append(message)\n    viewport.scroll_to_end()"},
  web: {icon: "globe", type: "网页", title: "Scroll anchoring", tool: "web_fetch", target: "https://developer.mozilla.org/en-US/docs/Web/CSS/Guides/Scroll_anchoring", duration: "420 ms", description: "样例快照。保留最终 URL、取得时间与可引用的原文片段。", language: "网页证据 · 样例摘要", text: "浏览器的滚动锚定可以缓和视口外内容变化造成的位置偏移。需要精确跟随会话输出时，视口可由应用显式维护。"},
  tests: {icon: "flask", type: "测试", title: "历史滚动回归测试", tool: "verify_changes", target: COMMAND, duration: "1.42 s", description: "审查时可核对运行命令、退出码和可选取的原始输出。", language: "stdout", text: "$ " + COMMAND + "\n.......... [100%]\n10 passed in 1.42s\nexit 0"},
  failedTest: {icon: "flask", type: "测试", title: "上一次失败的回归测试", tool: "verify_changes", target: COMMAND, duration: "0.94 s", description: "失败证据会留在原轮次，恢复后的结果另行追加。", language: "stdout", text: "$ " + COMMAND + "\nFAILED tests/test_transcript.py::test_reading_anchor\nAssertionError: anchor changed after append\n1 failed, 9 passed in 0.94s\nexit 1"}
};
function usage(attempt, input, output, cached, source = "provider") {
  return {attempt, input, output, cached, source};
}

function longParagraphs(count = 56) {
  const topics = [
    ["阅读位置", "浏览早期消息时，把视口中第一个可见条目和它距离顶部的偏移记下来。后续输出只在时间线尾部增长。"],
    ["文字选区", "原生选区可以从段落跨到代码框。拖选期间保持消息节点原位，复制时保留原始换行。"],
    ["提交事件", "实时增量先进入末尾的临时消息，持久 Item 提交后以同一条消息原位确认为正文。"],
    ["重新连接", "重开工作台先回放持久记录，再用最后确认的序号补齐漏收条目。已确认的消息按身份去重。"],
    ["审批快照", "在原请求卡片上核对工具、目标、影响和请求序号；继续时复核对应的暂停点。"],
    ["证据链接", "网页快照、工具输出和验证结果逐条保留身份，允许在检查台打开原始内容并回到时间线。"],
    ["输入恢复", "会话切换时记住草稿与插入点，从检查台返回后直接接着输入。审批结果与草稿独立保存。"]
  ];
  return Array.from({length: count}, (_, index) => {
    const [topic, note] = topics[index % topics.length];
    return `第 ${String(index + 1).padStart(2, "0")} 段 · ${topic}。 ${note}`;
  }).join("\n\n");
}

function event(thread, type, data = {}) {
  thread.seq += 1;
  const item = {
    type, id: `item-${thread.seq}`, seq: thread.seq,
    turn: thread.run?.id ?? null, time: thread.updated, ...data
  };
  thread.events.push(item);
  return item;
}

function newRun(thread, phase, scenario = thread.scenario) {
  thread.turnCount += 1;
  thread.run = {
    id: `${thread.id}.${String(thread.turnCount).padStart(2, "0")}`,
    phase, scenario, mode: thread.mode, requests: [], recovered: false, streamOffset: 0
  };
  return thread.run;
}

function requestApproval(thread) {
  const item = event(thread, "approval", {snapshot: {...APPROVAL}});
  // In the preview these are synthetic cursors. A production pause comes from Session.status_seq.
  event(thread, "statusItem", {value: "waiting", request: item.seq});
  return item;
}

function seed() {
  const primary = makeThread("P7-014", "praxis", "修复长会话滚动", "09:42");
  newRun(primary, "approval");
  event(primary, "message", {role: "user", text: "修复工作台的会话历史。滚轮和拖选需要正常工作，新输出不能拉走正在读旧消息的人。改完后请给我看 Diff 和测试结果。"});
  event(primary, "message", {role: "assistant", text: "找到两个问题：输出追加时视口会跳到末尾，长回复也缺少完整的可选取渲染。先保留阅读位置，再验证输出跟随和代码复制。"});
  event(primary, "evidence", {refs: ["read", "web"]});
  primary.run.requests.push(usage(1, 2184, 382, 1536));
  requestApproval(primary);
  primary.stage = "waiting";

  const history = makeThread("P7-009", "praxis", "长回复与复制验收", "昨天");
  newRun(history, "done", "long");
  event(history, "message", {role: "user", text: "给我一条完整的长回复。我会从顶部滚动到底部，再拖选代码和跨段文字。"});
  event(history, "message", {role: "assistant", text: "长回复样例 · 开始\n\n" + longParagraphs() + "\n\n长回复样例 · 结束", code: EXAMPLE});
  history.run.requests.push(usage(1, 3825, 4510, 0, "estimated"));
  history.stage = "completed";

  const failure = makeThread("P7-012", "praxis", "回归测试失败与恢复", "09:18");
  newRun(failure, "test-failed", "failure");
  event(failure, "message", {role: "user", text: "请跑历史视口的回归测试，保留失败现场。"});
  event(failure, "message", {role: "assistant", text: "测试已运行。一个用例发现追加输出后锚点仍在跳动，工具输出和退出码已保留。"});
  event(failure, "evidence", {refs: ["failedTest"]});
  event(failure, "failure", {reason: "回归测试退出码为 1，阅读锚点断言失败。"});
  failure.run.requests.push(usage(1, 1480, 246, 512));
  failure.stage = "failed";

  const lab = makeThread("LAB-003", "lab", "滚轮与焦点实验", "昨天");
  event(lab, "message", {role: "user", text: "我想切换到别的会话，再回到这个输入框。"});
  event(lab, "message", {role: "assistant", text: "在输入框写一段未发送的文字，并把光标放在中间。切换会话、打开检查台，或关闭工作台再打开，就能验证是否回到原来的位置。"});
  return {version: 1, active: primary.id, workspace: "praxis", count: 14, threads: [primary, failure, history, lab]};
}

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

function bootstrapPreview() {
  $("window-state").hidden = false;
  for (const thread of state.threads) {
    if (thread.stage === "running") {
      thread.stage = "interrupted";
      event(thread, "interrupted");
    }
  }
}
