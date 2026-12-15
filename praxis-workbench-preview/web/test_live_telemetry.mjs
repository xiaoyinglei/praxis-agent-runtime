import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import test from "node:test";
import {createContext, runInContext} from "node:vm";

const sandbox = createContext({
  window: {},
  num: value => String(value),
  html: value => String(value),
  icon: () => "",
  workspaceFor: () => null,
  Date,
});
runInContext(readFileSync(new URL("./live.js", import.meta.url), "utf8"), sandbox);
const run = code => runInContext(code, sandbox);
const plain = value => JSON.parse(JSON.stringify(value));

test("search setup and Flash readiness are available before opening a project", async () => {
  const posted = [];
  sandbox.setTimeout = setTimeout;
  sandbox.clearTimeout = clearTimeout;
  sandbox.bridge = {
    postMessage({request}) {
      posted.push(request.op);
      sandbox.window.workbenchRuntimeMessage(JSON.stringify({id: request.id, result: {ok: true}}));
    },
  };
  const operations = ["search-status", "search-save", "search-check", "search-import", "approval-review-status"];
  for (const operation of operations) {
    assert.equal((await run(`runtimeRequest(${JSON.stringify(operation)}, null)`)).ok, true);
  }
  assert.deepEqual(posted, operations);
  await assert.rejects(run('runtimeRequest("submit", null)'), /请先打开工作区/);
});

test("live counter uses full integers up to 1000", () => {
  assert.deepEqual(plain(run("[0, 39, 999, 1000, 1001, 1100].map(shortTokenCount)")),
    ["0", "39", "999", "1000", "1.0k", "1.1k"]);
});

test("approval previews place the exact requested write above the decision", () => {
  const rendered = run(`renderRuntimeItem({id: "item-5", seq: 5, turn: "t", raw: {
    kind: "approval_request", payload: {tool_name: "write", arguments: {content: "new content"}}
  }}, {mode: "manual", events: [], review: [], turn: {id: "t", status_seq: 6, pending: [{seq: 5}]}})`);
  assert.match(rendered, /new content[\s\S]*data-decision="allow"[^>]*data-pause="6"/);
});

test("the timeline keeps in-flight commands and pairs settled commands by dispatch", () => {
  assert.deepEqual(plain(run(`liveEntries({events: [
    {id: "first", raw: {id: "dispatch-1", kind: "tool_call", payload: {tool_name: "bash"}}},
    {id: "second", raw: {id: "dispatch-2", kind: "tool_call", payload: {tool_name: "bash"}}},
    {id: "result", raw: {kind: "tool_result", payload: {dispatch_item_id: "dispatch-1", status: "error"}}},
    {id: "plan", raw: {kind: "tool_result", payload: {tool_name: "update_plan", status: "ok"}}},
  ]}).map(item => item.id)`)), ["second", "result"]);
});

test("a diff revision prompt includes just the selected hunk", () => {
  const patch = "--- a/report.txt\n+++ b/report.txt\n@@ -1 +1 @@\n-old\n-new\n@@ -20 +20 @@\n-a\n+b\n";
  sandbox.reviewFixturePatch = patch;
  const result = run(`diffHunks(reviewFixturePatch)`);
  assert.deepEqual(plain(result), ["@@ -1 +1 @@\n-old\n-new", "@@ -20 +20 @@\n-a\n+b"]);
});

test("turn totals deduplicate attempts and preserve partial cache coverage", () => {
  const result = run(`(() => {
    const provider = (input, output, cached, reported) => ({
      input_tokens: input, output_tokens: output, cached_input_tokens: cached,
      cache_reported: reported, source: "provider"
    });
    const facts = [
      {turn: "old", kind: "model_response", payload: {usage: provider(999, 999, 999, true)}},
      {turn: "new", kind: "model_attempt", payload: {outcome: "succeeded"}},
      {turn: "new", kind: "model_response", payload: {usage: provider(200, 25, 0, true)}},
      {turn: "new", kind: "model_attempt", payload: {outcome: "failed", kind: "rate_limit"}},
      {turn: "new", kind: "approval_review", payload: {phase: "started", model: "fast", request_seq: 1}},
      {turn: "new", kind: "approval_review", payload: {phase: "finished", model: "fast", request_seq: 1,
        usage: provider(50, 5, 25, true)}},
      {turn: "new", kind: "summary", payload: {usage: {input_tokens: 40, output_tokens: 4, source: "estimated"}}},
    ];
    const calls = usageCalls(facts, "new");
    return {count: calls.length, totals: usageTotals(calls)};
  })()`);
  assert.deepEqual(plain(result), {count: 4, totals: {
    input: 290, output: 34, cached: 25, cacheRatio: 10, cachePartial: true, partial: true, estimated: true,
  }});
});

test("unreported cache and elapsed time stay truthful across pause and finish", () => {
  assert.equal(run(`readModelUsage({
    input_tokens: 60, output_tokens: 17, cached_input_tokens: 0, source: "provider"
  }).cached`), null);
  assert.equal(run(`turnElapsed({started_at: 50, status: "running"}, 86_000)`), 36);
  assert.equal(run(`turnElapsed({started_at: 50, updated_at: 65, status: "paused"}, 86_000)`), 15);
  assert.equal(run(`turnElapsed({started_at: 50, finished_at: 80, status: "completed"}, 86_000)`), 30);
  assert.equal(run(`turnElapsed({started_at: 50, status: "completed"}, 86_000)`), null);
});

test("a current legacy quota pause can resume automatic review", () => {
  const rendered = run(`(() => {
    globalThis.icon = () => "";
    const limit = "Automatic review limit reached for this turn.";
    const approval = {id: "item-5", seq: 5, turn: "t", raw: {kind: "approval_request",
      payload: {tool_name: "web_fetch", reviewable: true}}};
    const review = {turn: "t", kind: "approval_review", payload: {
      request_seq: 5, phase: "finished", verdict: "human", reason: limit}};
    const thread = {mode: "auto", turn: {id: "t", status_seq: 6, pending: [{seq: 5}]},
      events: [], review: [review]};
    window.praxisFlashReviewEnabled = true;
    const legacy = renderRuntimeItem(approval, thread);
    review.payload.reason = "The request needs human approval.";
    const handoff = renderRuntimeItem(approval, thread);
    review.payload.reason = limit;
    window.praxisFlashReviewEnabled = false;
    const disabled = renderRuntimeItem(approval, thread);
    return {legacy, handoff, disabled};
  })()`);
  assert.match(rendered.legacy, /旧版因次数上限转为人工审批/);
  assert.match(rendered.legacy, /data-resume data-turn="t" data-request="5" data-pause="6">继续自动审查/);
  assert.doesNotMatch(rendered.handoff, /继续自动审查/);
  assert.doesNotMatch(rendered.disabled, /继续自动审查/);
});

test("live phase consumes activity and counts without importing reasoning text", () => {
  const rendered = run(`(() => {
    const thread = {busy: true, turn: {id: "t", status: "running", started_at: 1}};
    globalThis.threadNow = () => null;
    globalThis.clock = () => "00:01";
    const base = {turn: "t", attempt: "a"};
    acceptLiveStream(thread, {...base, phase: "start"});
    acceptLiveStream(thread, {...base, phase: "progress", activity: "reasoning", text: "private fixture",
      usage: {input_tokens: 150, output_tokens: 19, source: "estimated"}});
    acceptLiveStream(thread, {...base, attempt: "stale", phase: "progress", activity: "answering"});
    return {progress: liveProgress(thread, 7_000), text: thread.temp.text};
  })()`);
  assert.deepEqual(plain(rendered), {progress: {
    phase: "模型正在推理", usage: {input: 150, output: 19, cached: null, source: "estimated"}, elapsed: 6,
  }, text: ""});
});
