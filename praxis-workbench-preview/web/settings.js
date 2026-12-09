"use strict";

let settingsPage = "start";
let settingsGeneration = 0;
let attachmentThread = null;
let browserEnabled = false;
const providerDefaults = {
  deepseek: ["https://api.deepseek.com/v1", "deepseek-flash", "DEEPSEEK_API_KEY"],
  openai: ["https://api.openai.com/v1", "", "OPENAI_API_KEY"],
  compatible: ["", "", ""],
  ollama: ["http://127.0.0.1:11434", "", ""]
};
const searchProviders = {
  deepseek: ["DeepSeek", "DEEPSEEK_SEARCH_KEY"],
  brave: ["Brave", "BRAVE_SEARCH_KEY"],
  tavily: ["Tavily", "TAVILY_API_KEY"]
};

function settingsWorkspace() {
  return state.workspaces.find(item => item.id === state.workspace);
}

function settingsStatus(text = "", error = false) {
  const status = $("settings-status");
  status.textContent = text;
  status.dataset.error = String(error);
}

function settingsRequest(op, fields = {}) {
  return runtimeRequest(op, null, {workspace: settingsWorkspace()?.path, ...fields});
}

async function refreshFlashReviewStatus() {
  const target = $("flash-review-status");
  if (!target) return;
  try {
    const status = await settingsRequest("approval-review-status");
    target.textContent = !status.enabled ? "自动审查已关闭。" : status.has_credential
      ? "已找到 Flash 模型凭据。" : "缺少 Flash 模型凭据，请先在「模型」中配置 DeepSeek Flash。";
  } catch (error) { target.textContent = error.message; }
}

function settingsButton(label, data, primary = false) {
  return `<button class="action ${primary ? "primary" : ""}" type="button" ${data}>${html(label)}</button>`;
}

function settingRow(title, detail, buttons = "") {
  return `<div class="settings-row"><div><strong>${html(title)}</strong><p class="settings-hint">${html(detail)}</p></div>
    <div class="settings-buttons">${buttons}</div></div>`;
}

function modelForm() {
  return `<form class="settings-form" id="model-form" autocomplete="off">
    <div class="settings-fields">
      <label>供应商<select name="provider"><option value="deepseek">DeepSeek</option><option value="openai">OpenAI</option>
        <option value="compatible">OpenAI 兼容</option><option value="ollama">Ollama（本机）</option></select></label>
      <label>供应商模型名<input name="model" required value="deepseek-flash" spellcheck="false"></label>
      <label>API 地址<input name="base_url" type="url" required value="https://api.deepseek.com/v1" spellcheck="false"></label>
      <label id="model-secret">API 密钥<input name="credential" type="password" autocomplete="off" spellcheck="false"></label>
    </div>
    <details><summary>连接选项</summary><div class="settings-fields">
      <label>本地别名<input name="alias" placeholder="默认使用供应商模型名"></label>
      <label id="model-env">凭据环境变量<input name="api_key_env" value="DEEPSEEK_API_KEY" spellcheck="false"></label>
      <label>上下文 Token 上限<input name="context_tokens" type="number" min="2" placeholder="使用模型目录或内核默认值"></label>
      <label>输出 Token 上限<input name="output_tokens" type="number" min="1" placeholder="使用模型目录或内核默认值"></label>
    </div></details>
    <label class="settings-check"><input name="default" type="checkbox" checked>设为 Praxis 默认模型</label>
    <div class="settings-buttons"><button class="action" type="submit" value="model-check">测试连接</button>
      <button class="action primary" type="submit" value="model-save">保存模型</button></div>
  </form>`;
}

function mcpForm() {
  return `<details id="mcp-add"><summary>添加 MCP 服务器</summary>
    <form class="settings-form" id="mcp-form" autocomplete="off">
      <div class="settings-fields">
        <label>名称<input name="name" required></label>
        <label>传输<select name="transport"><option value="http">HTTP</option><option value="stdio">本机 stdio</option></select></label>
      </div>
      <div id="mcp-http" class="settings-fields">
        <label>服务地址<input name="url" type="url" placeholder="https://…/mcp"></label>
        <label>认证<select name="auth"><option value="oauth">OAuth</option><option value="keychain">钥匙串令牌</option><option value="env">环境变量</option></select></label>
        <label id="mcp-keychain" hidden>令牌<input name="bearer" type="password" autocomplete="off"></label>
        <label id="mcp-env" hidden>令牌环境变量<input name="bearer_env" spellcheck="false"></label>
        <label class="settings-check"><input name="read_write" type="checkbox">准许服务器声明写入工具</label>
      </div>
      <div id="mcp-stdio" class="settings-fields" hidden>
        <label>可执行文件绝对路径<input name="command" placeholder="/path/to/server"></label>
        <label>工作目录（可选）<input name="cwd" placeholder="/path/to/directory"></label>
        <label>参数（每行一个）<textarea name="args" rows="2"></textarea></label>
        <label>环境变量引用（每行一个）<textarea name="env" rows="2" placeholder="NAME=\${VAR}"></textarea></label>
      </div>
      <label>允许的工具名（每行一个）<textarea name="tools" rows="2"></textarea></label>
      <label class="settings-check"><input name="allow_all" type="checkbox">允许该服务器的全部工具进入 Praxis 权限流程</label>
      <button class="action primary" type="submit">添加服务器</button>
    </form></details>
    <form class="settings-form" id="mcp-token-form" hidden autocomplete="off">
      <label>更新钥匙串令牌 <input name="bearer" type="password" required autocomplete="off"></label>
      <button class="action primary" type="submit">保存令牌</button>
    </form>`;
}

function renderModelSettings(rows) {
  const target = $("settings-models");
  if (!target) return;
  const display = rows.filter(row => row.available || row.source === "praxis" ||
    row.source === "personal" || row.is_default || row.legacy_default);
  target.innerHTML = display.map(row => settingRow(row.label,
    [row.provider, row.source === "personal" && "个人模型", row.is_default && "工作台默认",
      row.legacy_default && "旧内核目录默认", row.available ? "可使用" : row.reason].filter(Boolean).join(" · "),
    row.available ? settingsButton("测试连接", `data-setting-op="model-check-existing" data-name="${html(row.id)}"`) +
      (row.is_default && row.source === "praxis" ? "" :
        settingsButton("设为默认", `data-setting-op="model-default" data-name="${html(row.id)}"`)) : "")).join("");
}

function renderModelDotenv(info) {
  const status = $("settings-model-dotenv");
  if (!status) return;
  status.innerHTML = [
    info.workspace_path && settingRow(info.workspace_path, info.workspace_file_exists ? "工作区 .env" : "此工作区没有 .env"),
    info.selected_path && settingRow(info.selected_path, "已选择的凭据文件",
      settingsButton("取消使用", 'data-model-dotenv-clear')),
  ].filter(Boolean).join("");
}

function renderSearchSettings(info) {
  const provider = searchProviders[info.provider];
  const saved = searchProviders[info.configured_provider];
  const source = info.provider_source === "web.json" ? "供应商来自本机 web.json。" :
    info.provider_source ? `启动环境变量 ${info.provider_source} 将供应商指定为 ${provider[0]}。` : "";
  const displaced = saved && info.configured_provider !== info.provider
    ? ` web.json 中仍保存着 ${saved[0]}。` : "";
  const status = info.configured
    ? provider[0] + (info.has_credential ? " 已有搜索凭据。" : " 缺少搜索凭据。")
    : info.legacy ? "发现旧版搜索配置，可将原密钥导入钥匙串。" : "还没有配置网页搜索。";
  $("settings-search").innerHTML = `<p>${html(status)}</p>
    ${source ? `<p class="settings-hint">${html(source + displaced)}</p>` : ""}
    <p class="settings-hint">网页工具默认连接方式为${info.uses_proxy ? "代理" : "直连"}。</p>
    ${info.legacy ? settingsButton("导入旧配置", `data-setting-op="search-import" data-name="${html(info.legacy)}"`) : ""}
    <form class="settings-form" id="search-form" autocomplete="off">
      <div class="settings-fields">
        <label>供应商<select name="provider">${Object.entries(searchProviders).map(([id, [name]]) =>
          `<option value="${id}"${id === info.provider ? " selected" : ""}>${name}</option>`).join("")}</select></label>
        <label>搜索 API 密钥<input name="credential" type="password" autocomplete="off" spellcheck="false"></label>
      </div>
      <details><summary>已有凭据变量</summary>
        <label>环境变量名<input name="api_key_env" value="${html(info.api_key_env)}" spellcheck="false"></label>
      </details>
      <p class="settings-hint">测试会向所选供应商发送一次固定的公开查询。</p>
      <div class="settings-buttons">
        <button class="action" type="submit" value="search-check">测试搜索</button>
        <button class="action primary" type="submit" value="search-save">保存搜索配置</button>
      </div>
    </form>`;
}

function renderSkillSettings(result) {
  $("settings-skill-sources").innerHTML = result.sources.map(source => settingRow(
    source.path, source.available ? "已添加" : "目录不可用",
    settingsButton("移除来源", `data-skill-remove="${html(source.path)}"`),
  )).join("") + result.suggestions.map(path => settingRow(path, "本机已有的 Skill 目录",
    settingsButton("选择目录", `data-skill-directory="${html(path)}"`),
  )).join("");
  $("settings-skills").innerHTML = result.skills.map(row => settingRow(row.name,
    [row.description, row.path, row.enabled ? "" : "Skill 禁止调用"].filter(Boolean).join("\n"),
    row.enabled && threadNow()?.loaded ? settingsButton(threadNow().skill === row.name ? "已选择" : "用于下一轮",
      `data-select-skill="${html(row.name)}"`, true) : "",
  )).join("") || (settingsWorkspace() ? "<p>此工作区没有可用的 Skill。</p>" : "<p>选择项目后可查看和使用 Skills。</p>");
}

function renderMcpSettings(rows) {
  const target = $("settings-mcp");
  if (!target) return;
  target.innerHTML = rows.length ? rows.map(row => {
    const identity = `data-name="${html(row.name)}"`;
    return settingRow(row.name, row.state + "\n" + row.detail,
      settingsButton(row.enabled ? "停用" : "启用", `data-setting-op="mcp-${row.enabled ? "disable" : "enable"}" ${identity}`) +
      (row.oauth && row.enabled ? settingsButton("OAuth 登录", `data-setting-op="mcp-login" ${identity}`) : "") +
      (row.keychain ? settingsButton("更新令牌", `data-enter-mcp-token ${identity}`) : ""));
  }).join("") : "<p>尚未配置 MCP 服务器。</p>";
}

function renderPlugin(status) {
  browserEnabled = status.enabled;
  const target = $("settings-plugin");
  if (!target) return;
  const label = status.installed ? (status.enabled ? "已启用" : "已停用") : "未安装";
  const op = status.installed ? (status.enabled ? "disable" : "enable") : "install";
  target.innerHTML = settingRow("Browser", [label, status.version].filter(Boolean).join(" · "),
    settingsButton({install: "安装", enable: "启用", disable: "停用"}[op], `data-setting-op="plugin-${op}"`, true));
  const share = $("browser-share");
  if (share) share.disabled = !browserEnabled || !threadNow()?.loaded;
}

async function showSettings(page = "models") {
  const dialog = $("settings");
  if (!LIVE || !dialog) return;
  settingsPage = page;
  const generation = ++settingsGeneration;
  const current = () => generation === settingsGeneration && dialog.open;
  if (!dialog.open) dialog.showModal();
  const workspace = settingsWorkspace();
  $("settings-project").textContent = workspace?.path ?? "尚未打开项目";
  settingsStatus();
  for (const button of dialog.querySelectorAll("[data-settings-page]")) {
    if (button.dataset.settingsPage === page) button.setAttribute("aria-current", "page");
    else button.removeAttribute("aria-current");
  }
  const content = $("settings-content");
  const chooser = settingsButton(workspace ? "更换工作区" : "选择工作区", 'data-open-workspace', !workspace);
  const needsWorkspace = "<p>请先选择项目文件夹。</p>" + chooser;
  if (page === "start") {
    content.innerHTML = `<h3>打开项目</h3><p>选择任务可以读取和修改的项目文件夹。</p>${chooser}
      <h3 class="settings-next">连接模型</h3><p id="settings-start-model">正在检查模型…</p><div class="settings-buttons">
      ${settingsButton("配置模型", 'data-settings-page="models"')}
      ${settingsButton("进入工作台", 'id="finish-setup" disabled', true)}</div>
      <h3 class="settings-next">联网与审批</h3>
      <div class="settings-buttons">${settingsButton("配置网页搜索", 'data-settings-page="search"')}</div>
      <label class="settings-check"><input type="checkbox" id="flash-review" ${window.praxisFlashReviewEnabled ? "checked" : ""}>
      用 DeepSeek Flash 自动审查</label>
      <p class="settings-hint">开启后，符合条件的请求会把任务文本和工具详情发送给 DeepSeek。更改将在下次发起或恢复前台任务时生效。后台任务使用宿主的审批配置。</p>
      <p class="settings-hint" id="flash-review-status" role="status"></p>
      <div id="settings-host" hidden><h3 class="settings-next">后台任务</h3>
      <p class="settings-hint">后台宿主使用 Praxis 默认模型与工作区权限。窗口关闭后会继续执行。窗口从 SQLite 更新进度。</p>
      <div class="settings-buttons">${settingsButton("启动后台宿主", 'data-setting-op="host-start"')}
      <label><input type="checkbox" id="use-background">新任务使用后台宿主</label></div></div>`;
  } else if (page === "models") {
    content.innerHTML = `<h3>连接模型</h3>${modelForm()}<h3 class="settings-next">已有 .env 凭据</h3>
      ${settingsButton("选择 .env 文件", 'data-model-dotenv')}
      <div id="settings-model-dotenv"></div><div id="settings-models"></div>`;
  } else if (page === "search") {
    content.innerHTML = '<h3>网页搜索</h3><div id="settings-search"><p>正在读取搜索设置…</p></div>';
  } else if (page === "mcp") {
    content.innerHTML = workspace ? `<div class="settings-buttons">${settingsButton("重连并检查", 'data-setting-op="mcp-reconnect"')}</div>
      <div id="settings-mcp"></div>${mcpForm()}` : needsWorkspace;
  } else if (page === "skills") {
    content.innerHTML = `<h3>个人 Skill 目录</h3><div class="settings-buttons">
      ${settingsButton("添加 Skill 目录", 'data-skill-directory=""', true)}
      ${settingsButton("刷新 Skills", 'data-settings-page="skills"')}
      ${threadNow()?.skill ? settingsButton("清除所选 Skill", 'data-select-skill=""') : ""}
      </div><div id="settings-skill-sources"></div><h3 class="settings-next">可用 Skills</h3><div id="settings-skills"></div>`;
  } else {
    content.innerHTML = `<div id="settings-plugin"></div>${page === "browser" ? `
      <h3 class="settings-next">共享 Chrome 标签页</h3>
      <p>安装官方 Playwright 扩展后，勾选下方选项并发送任务。按工作台提示审批，再在 Chrome 中选择要共享的标签页。</p>
      <div class="settings-buttons">${settingsButton("在 Chrome 中打开扩展说明", 'data-browser-extension')}
      <label><input type="checkbox" id="browser-share" ${threadNow()?.shareBrowser ? "checked" : ""} disabled>为下一轮共享</label></div>` :
      "<p class='settings-hint'>Browser 使用已安装的 Google Chrome。</p>"}`;
  }

  try {
    if (page === "start" || page === "models") {
      const rows = await settingsRequest("models");
      if (!current()) return;
      if (page === "models") {
        renderModelSettings(rows);
        const envStatus = await settingsRequest("model-dotenv-status");
        if (current()) renderModelDotenv(envStatus);
      }
      else {
        void refreshFlashReviewStatus();
        const ready = rows.find(row => row.available && row.is_default) || rows.find(row => row.available);
        $("settings-start-model").textContent = ready ? ready.label + " 可使用。" : "请选择供应商并配置一个可用的模型。";
        $("finish-setup").disabled = !(workspace && ready);
        if (workspace) {
          const status = await settingsRequest("host-status");
          if (!current()) return;
          $("settings-host").hidden = false;
          const toggle = $("use-background");
          toggle.checked = workspace.background === true;
          toggle.disabled = status.state !== "running";
          const start = content.querySelector('[data-setting-op="host-start"]');
          start.disabled = status.state === "running";
          if (start.disabled) start.textContent = "后台宿主已运行";
        }
      }
    } else if (page === "search") {
      const status = await settingsRequest("search-status");
      if (current()) renderSearchSettings(status);
    } else if (page === "mcp" && workspace) {
      const rows = await settingsRequest("mcp-list");
      if (current()) renderMcpSettings(rows);
    } else if (page === "skills") {
      const result = await settingsRequest("skill-sources");
      if (current()) renderSkillSettings(result);
    } else if (page === "browser" || page === "plugins") {
      const status = await settingsRequest("plugin-status");
      if (current()) renderPlugin(status);
    }
  } catch (error) { if (current()) settingsStatus(error.message, true); }
}

async function settingsAction(op, fields, control) {
  const generation = settingsGeneration;
  control.disabled = true;
  settingsStatus(op === "mcp-login" ? "请在浏览器中完成授权，完成后将自动更新。" : "正在处理…");
  try {
    const result = await settingsRequest(op, fields);
    if (generation !== settingsGeneration || !$("settings").open) return;
    if (op === "search-check") {
      settingsStatus(result.ok ? `搜索连接通过，返回 ${result.count} 条结果。` : result.detail, !result.ok);
      return;
    }
    if (op === "model-check" || op === "model-check-existing") {
      settingsStatus(result.ok ? "连接通过 · " + result.steps.join(" / ") : (result.detail || "连接失败。"), !result.ok);
      return;
    }
    if (op === "model-save" || op === "model-default") {
      if (op === "model-save") $("model-form").elements.credential.value = "";
      if (op === "model-default" || fields.default) {
        delete state.modelChoice;
        const thread = threadNow();
        if (thread) delete thread.model;
        save();
      }
      modelChoicesLoaded = false;
      loadModelChoices();
      await showSettings(state.onboardingComplete ? "models" : "start");
      settingsStatus("已保存 " + result.id);
    } else if (op === "search-save" || op === "search-import") {
      renderSearchSettings(result);
      settingsStatus("搜索配置已保存。");
    } else if (op.startsWith("mcp-")) {
      renderMcpSettings(result);
      if (op === "mcp-add") {
        $("mcp-form").reset();
        updateMcpForm();
        $("mcp-add").open = false;
      }
      if (op === "mcp-token") {
        $("mcp-token-form").reset();
        $("mcp-token-form").hidden = true;
      }
      settingsStatus(op === "mcp-login" ? "OAuth 授权完成。" : "设置已更新。");
    } else if (op.startsWith("plugin-")) {
      renderPlugin(result);
      settingsStatus("Browser 设置已更新。");
    } else {
      await showSettings("start");
    }
  } catch (error) {
    if (generation === settingsGeneration && $("settings").open) settingsStatus(error.message, true);
  } finally { control.disabled = false; }
}

function updateMcpForm() {
  const form = $("mcp-form");
  const http = form.elements.transport.value === "http";
  const auth = form.elements.auth.value;
  $("mcp-http").hidden = !http;
  $("mcp-stdio").hidden = http;
  $("mcp-keychain").hidden = auth !== "keychain";
  $("mcp-env").hidden = auth !== "env";
}

function renderDraftInputs(thread) {
  $("attach-file").hidden = !thread;
  $("choose-skill").hidden = !thread;
  $("attach-file").disabled = $("choose-skill").disabled = !thread?.loaded;
  const area = $("draft-inputs");
  const chips = thread ? (thread.attachments || []).map(({name}, index) =>
    `<span>${html(name)}<button type="button" data-remove-attachment="${index}" aria-label="移除 ${html(name)}">×</button></span>`) : [];
  if (thread?.skill) chips.push(`<span>Skill · ${html(thread.skill)}<button type="button" data-clear-skill aria-label="移除 Skill">×</button></span>`);
  if (thread?.shareBrowser) chips.push('<span>共享 Chrome 标签页<button type="button" data-clear-browser aria-label="取消共享">×</button></span>');
  area.innerHTML = chips.join("");
  area.hidden = chips.length === 0;
}

async function setDraftInputs(thread, changes = {}, op = "draft") {
  if (!thread?.loaded) return;
  if (thread === threadNow()) captureEditor(thread);
  try {
    await flushLiveDraft(thread);
    const update = await runtimeRequest(op, thread, {text: thread.draft, revision: thread.revision, ...changes});
    thread.revision = update.revision;
    thread.skill = update.skill;
    thread.attachments = update.attachments;
    thread.shareBrowser = update.share_browser;
    if (thread === threadNow()) renderDraftInputs(thread);
    save();
  } catch (error) { toast(error.message); }
}

window.workbenchOpenSettings = () => { void showSettings("models"); };
window.workbenchBrowserMessage = message => settingsStatus(message, true);
async function changeSkillDirectory(op, path) {
  const generation = settingsGeneration;
  try {
    const result = await settingsRequest(op, {path});
    if (generation === settingsGeneration && settingsPage === "skills" && $("settings").open) {
      renderSkillSettings(result);
      settingsStatus(op === "skill-source-add" ? "已添加 Skill 目录。" : "已移除 Skill 来源。");
    }
  } catch (error) {
    if (generation === settingsGeneration && $("settings").open) settingsStatus(error.message, true);
  }
}
window.workbenchSkillDirectoryChosen = path => { void changeSkillDirectory("skill-source-add", path); };
async function changeModelDotenv(op, path) {
  const generation = settingsGeneration;
  try {
    await settingsRequest(op, {path});
    modelChoicesLoaded = false;
    loadModelChoices();
    if (settingsGeneration !== generation || !$("settings").open) return;
    await showSettings("models");
    settingsStatus(op === "model-dotenv-select" ? "已选择 .env 凭据文件。" : "已取消使用额外的 .env。");
  } catch (error) {
    if (settingsGeneration === generation && $("settings").open) settingsStatus(error.message, true);
  }
}
window.workbenchModelDotenvChosen = (path, error) => {
  if (error) settingsStatus(error, true);
  else if (path) void changeModelDotenv("model-dotenv-select", path);
};
window.workbenchAttachmentChosen = (file, error) => {
  const thread = attachmentThread;
  attachmentThread = null;
  if (file) void setDraftInputs(thread, file, "attach");
  if (error) toast(error);
};

function installWorkbenchSettings() {
  const dialog = $("settings");
  $("open-settings").hidden = false;
  $("open-settings").addEventListener("click", window.workbenchOpenSettings);
  $("close-settings").addEventListener("click", () => dialog.close());
  $("choose-skill").addEventListener("click", () => void showSettings("skills"));
  $("attach-file").addEventListener("click", () => {
    attachmentThread = threadNow();
    bridge.postMessage({action: "choose-attachment"});
  });
  $("draft-inputs").addEventListener("click", event => {
    const data = event.target.dataset;
    if (data.removeAttachment !== undefined) void setDraftInputs(threadNow(), {index: Number(data.removeAttachment)}, "detach");
    if ("clearSkill" in data) void setDraftInputs(threadNow(), {skill: null});
    if ("clearBrowser" in data) void setDraftInputs(threadNow(), {share_browser: false});
  });
  dialog.addEventListener("close", () => {
    ++settingsGeneration;
    for (const input of dialog.querySelectorAll('input[type="password"]')) input.value = "";
  });
  dialog.addEventListener("click", event => {
    const button = event.target.closest("button");
    if (!button) return;
    const data = button.dataset;
    if (data.settingsPage) void showSettings(data.settingsPage);
    if (data.settingOp === "search-import") void settingsAction(data.settingOp, {provider: data.name}, button);
    else if (data.settingOp) void settingsAction(data.settingOp, {name: data.name, model: data.name}, button);
    if ("skillDirectory" in data) bridge.postMessage({action: "choose-skill-directory", suggested: data.skillDirectory});
    if (data.skillRemove) void changeSkillDirectory("skill-source-remove", data.skillRemove);
    if ("modelDotenv" in data) bridge.postMessage({action: "choose-model-dotenv"});
    if ("modelDotenvClear" in data) void changeModelDotenv("model-dotenv-clear");
    if ("selectSkill" in data) {
      void setDraftInputs(threadNow(), {skill: data.selectSkill || null});
      dialog.close();
    }
    if ("browserExtension" in data) bridge.postMessage({action: "open-browser-extension"});
    if ("enterMcpToken" in data) {
      const form = $("mcp-token-form");
      form.dataset.name = data.name;
      form.hidden = false;
      form.elements.bearer.focus();
    }
    if (button.id === "finish-setup") {
      state.onboardingComplete = true;
      save();
      dialog.close();
    }
  });
  dialog.addEventListener("change", event => {
    const element = event.target;
    if (element.form?.id === "model-form" && element.name === "provider") {
      const [url, name, env] = providerDefaults[element.value];
      element.form.elements.base_url.value = url;
      element.form.elements.model.value = name;
      element.form.elements.api_key_env.value = env;
      element.form.elements.credential.value = "";
      $("model-secret").hidden = $("model-env").hidden = element.value === "ollama";
    }
    if (element.form?.id === "mcp-form") updateMcpForm();
    if (element.form?.id === "search-form" && element.name === "provider") {
      element.form.elements.api_key_env.value = searchProviders[element.value][1];
      element.form.elements.credential.value = "";
    }
    if (element.id === "flash-review") bridge.postMessage({action: "set-flash-review", enabled: element.checked});
    if (element.id === "browser-share") void setDraftInputs(threadNow(), {share_browser: element.checked});
    if (element.id === "use-background") {
      settingsWorkspace().background = element.checked;
      save();
    }
  });
  dialog.addEventListener("submit", event => {
    event.preventDefault();
    const form = event.target;
    const control = event.submitter || form.querySelector('button[type="submit"]');
    const values = Object.fromEntries(new FormData(form));
    if (form.id === "model-form") {
      values.provider = values.provider === "ollama" ? "ollama" : "openai-compatible";
      values.default = form.elements.default.checked;
      for (const name of ["context_tokens", "output_tokens"]) values[name] = Number(values[name]) || null;
      void settingsAction(control.value, values, control);
    } else if (form.id === "search-form") {
      void settingsAction(control.value, values, control);
    } else if (form.id === "mcp-form") {
      for (const name of ["tools", "env"]) values[name] = values[name].split(/\r?\n/u).map(line => line.trim()).filter(Boolean);
      values.args = values.args.split(/\r?\n/u).filter(Boolean);
      for (const name of ["allow_all", "read_write"]) values[name] = form.elements[name].checked;
      if (values.transport === "stdio") delete values.bearer;
      void settingsAction("mcp-add", values, control);
    } else if (form.id === "mcp-token-form") {
      void settingsAction("mcp-token", {...values, name: form.dataset.name}, control);
    }
  });
  if (!state.onboardingComplete && !settingsWorkspace()) void showSettings("start");
}
