import {readFileSync} from "node:fs";
import assert from "node:assert/strict";
import vm from "node:vm";
import {test} from "node:test";

const liveSource = readFileSync(new URL("../web/live.js", import.meta.url), "utf8");

function restoredThread(thread, view) {
  const writes = [];
  const context = vm.createContext({
    window: {},
    thread: {id: "test", runtimeId: "editor-qa", events: [], loaded: false, mode: "auto", ...thread},
    response: {items: [], turn: null, busy: false, ...view},
    threadNow: () => context.thread,
    restoreEditor() {},
    paint() {},
    save() {},
  });
  vm.runInContext(liveSource, context);
  context.queueLiveDraft = thread => writes.push(thread.draft);
  vm.runInContext("updateLiveState(thread, response)", context);
  return {thread: context.thread, writes};
}

test("stale window conflict recovers the typed follow-up when the prior draft is consumed", () => {
  const {thread, writes} = restoredThread(
    {draft: "unsent follow-up", revision: 0, draftConflict: true, draftDirty: true},
    {draft_revision: 12, draft: {text: "prior question", revision: 12, turn: "old", editable: false}}
  );
  assert.equal(thread.draft, "unsent follow-up");
  assert.equal(thread.revision, 12);
  assert.equal(thread.draftConflict, false);
  assert.deepEqual(writes, ["unsent follow-up"]);
});

test("a newer editable draft from another window remains a visible conflict", () => {
  const {thread, writes} = restoredThread(
    {draft: "this window", revision: 4, draftDirty: true},
    {draft_revision: 8, draft: {text: "other window", revision: 8, editable: true}}
  );
  assert.equal(thread.draft, "this window");
  assert.equal(thread.draftConflict, true);
  assert.deepEqual(writes, []);
});

test("a sent draft clears even when the first poll already observes completion", () => {
  const {thread, writes} = restoredThread(
    {draft: "sent text", revision: 4, draftDirty: false, submission: {text: "sent text", afterRevision: 4}},
    {draft_revision: 5, draft: {text: "sent text", revision: 5, turn: "done", editable: false}}
  );
  assert.equal(thread.draft, "");
  assert.equal(thread.submission, null);
  assert.equal(thread.revision, 5);
  assert.deepEqual(writes, []);
});
