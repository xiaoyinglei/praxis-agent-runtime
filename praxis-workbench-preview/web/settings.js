"use strict";

let settingsPage = "start";
let settingsGeneration = 0;
let setupFlow = false;
let attachmentThread = null;
let directoryAccessThread = null;
let browserEnabled = false;
let taskModels = [];
let taskPolicy = null;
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
  $("settings-skills").innerHTML = result.skills.map(row => {
    const cleaned = row.description.replace(/```[\s\S]*(?:```|$)/gu, "").replace(/\s+/gu, " ").trim();
    const summary = [...cleaned].length > 112 ? [...cleaned].slice(0, 112).join("") + "…" : cleaned;
    const selected = threadNow()?.skill === row.name;
    const project = row.source === "project";
    return `<article class="skill-card">
      <span class="skill-icon ${project ? "project" : ""}">${icon(project ? "folder" : "stack")}</span>
      <div class="skill-copy"><strong>${html(row.name)}</strong>
        <p>${html(summary || "可在来源目录查看此 Skill 的说明。")}</p>
        <details><summary>查看详情</summary>
          ${row.when_to_use ? `<p>${html(row.when_to_use)}</p>` : ""}
          <p class="settings-hint">${project ? "工作区" : "个人目录"} · ${html(row.path)}</p>
        </details>
      </div><div>
        ${row.enabled && threadNow()?.loaded
          ? settingsButton(selected ? "已选择" : "用于下一轮", `data-select-skill="${html(row.name)}"`)
          : row.enabled ? "" : '<span class="settings-hint">不可调用</span>'}
      </div></article>`;
  }).join("") || (settingsWorkspace() ? "<p>此工作区没有可用的 Skill。</p>" : "<p>选择项目后可查看和使用 Skills。</p>");
}

function preferenceRow(label, control, hint = "") {
  return `<label class="task-preference"><span>${label}${hint ? `<small>${hint}</small>` : ""}</span>${control}</label>`;
}

function preferenceSelect(name, choices, value, disabled = false) {
  return `<select name="${name}" ${disabled ? "disabled" : ""}>${choices.map(([id, label]) =>
    `<option value="${html(id)}" ${id === value ? "selected" : ""}>${html(label)}</option>`).join("")}</select>`;
}

function renderTaskModel(model) {
  const choices = taskModels.map(row => [row.id, row.label]);
  const target = $("task-model-options");
  if (!choices.length) {
    target.innerHTML = `<p>请先连接一个可用的模型。</p>${settingsButton("连接模型", 'data-settings-page="models"')}`;
    return;
  }
  const efforts = model.efforts.map(level => [level, EFFORT_LABELS[level]]);
  const speed = model.speed_choices.map(tier => [tier, tier === "priority" ? "优先" : "标准"]);
  const chosenSpeed = speed.some(([id]) => id === model.speed) ? model.speed : "";
  if (!chosenSpeed) speed.unshift(["", "供应商默认"]);
  target.innerHTML = `<form class="task-preferences" id="task-model-form">
    <h3>模型</h3>${preferenceRow("默认模型", preferenceSelect("model", choices, model.id))}
    ${preferenceRow("默认推理强度", preferenceSelect("effort", efforts.length ? efforts : [["", "模型默认"]],
      selectedEffort(null, model.efforts), !efforts.length))}
    ${preferenceRow("速度", preferenceSelect("speed", speed, chosenSpeed, !model.speed_choices.length),
      model.speed_choices.length ? "优先档由供应商按所用服务级别计费。" : "")}
    <h3>Token 限制</h3>
    ${preferenceRow("模型上下文窗口", `<input name="context_tokens" type="number" min="${model.output_tokens + 1}"
      max="2147483647" required value="${model.context_tokens}">`, "需要大于模型的输出上限。")}
    ${preferenceRow("自动压缩上限", `<input name="compact_tokens" type="number" min="0"
      placeholder="自动 · ${num(model.default_compact_tokens)}" value="${model.compact_tokens ?? ""}">`, "留空自动计算，填 0 关闭自动压缩。")}
    <div class="settings-buttons"><button class="action primary" type="submit">保存模型默认值</button></div>
    </form>`;
}

function renderTaskPermissions(policy) {
  taskPolicy = policy;
  const profiles = [["workspace", "工作区读写"], ["read-only", "只读"]];
  if (policy.profile === "trusted-local") profiles.push(["trusted-local", "当前自定义配置"]);
  $("task-permission-options").innerHTML = `<form class="task-preferences" id="task-permission-form">
    <h3>权限</h3>
    ${preferenceRow("审批策略", preferenceSelect("approval", [
      ["manual", "请求批准"], ["auto", "帮我批准"], ["full", "完全访问权限"],
    ], state.modeChoice || "auto"), "用于新的前台任务。")}
    ${preferenceRow("文件访问", preferenceSelect("profile", profiles, policy.profile))}
    ${preferenceRow("网络访问", `<input type="checkbox" name="network" ${policy.network ? "checked" : ""}>`, "开启时仍按工作区网络规则执行。")}
    ${preferenceRow("网页搜索", `<input type="checkbox" name="search" ${policy.search ? "checked" : ""}>`, "搜索需要可用的供应商配置。")}
    <div class="settings-buttons"><button class="action primary" type="submit">保存权限默认值</button>
    ${settingsButton("配置搜索供应商", 'data-settings-page="search"')}</div>
    </form>`;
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
  target.innerHTML = settingRow("Browser", [label, status.version, "使用本机 Chrome"].filter(Boolean).join(" · "),
    settingsButton({install: "安装", enable: "启用", disable: "停用"}[op], `data-setting-op="plugin-${op}"`, true));
  const share = $("browser-share");
  if (share) share.disabled = !browserEnabled || !threadNow()?.loaded;
}

function renderWorkspaceUsage(usage) {
  const target = $("settings-usage");
  if (!usage.recorded_calls && !usage.unreported_calls) {
    target.textContent = `最近 ${usage.days} 天没有模型用量记录。`;
    return;
  }
  target.innerHTML = `<p>最近 ${usage.days} 天 · 当前工作区</p>
    <dl class="settings-metrics">
      <div><dt>总 Token</dt><dd>${usage.recorded_calls ? num(usage.input_tokens + usage.output_tokens) : "—"}</dd></div>
      <div><dt>输入</dt><dd>${usage.recorded_calls ? num(usage.input_tokens) : "—"}</dd></div>
      <div><dt>输出</dt><dd>${usage.recorded_calls ? num(usage.output_tokens) : "—"}</dd></div>
    </dl>
    <p class="settings-hint">已记录 ${num(usage.recorded_calls)} 次模型调用
      ${usage.estimated_calls ? ` · ${num(usage.estimated_calls)} 次为估算` : ""}
      ${usage.unreported_calls ? ` · ${num(usage.unreported_calls)} 次未返回用量` : ""}</p>`;
}

function refreshProfileButton() {
  $("profile-trigger").textContent = state.profileName || "个人资料";
}

async function showSettings(page = "models") {
  const dialog = $("settings");
  if (!LIVE || !dialog) return;
  const sections = [...dialog.querySelectorAll(".settings-nav [data-settings-page]")];
  const section = sections.find(button => button.dataset.settingsPage === page);
  if (!section) return;
  settingsPage = page;
  const generation = ++settingsGeneration;
  const current = () => generation === settingsGeneration && dialog.open;
  if (!dialog.open) {
    setupFlow = page === "start" && state.onboardingComplete !== true;
    dialog.showModal();
  }
  dialog.dataset.setup = String(setupFlow && page === "start");
  dialog.dataset.page = page;
  const workspace = settingsWorkspace();
  $("settings-project").textContent = workspace?.title ?? "尚未打开项目";
  $("settings-project").title = workspace?.path ?? "";
  settingsStatus();
  for (const button of sections) {
    if (button.dataset.settingsPage === page) button.setAttribute("aria-current", "page");
    else button.removeAttribute("aria-current");
  }
  const content = $("settings-content");
  const chooser = settingsButton(workspace ? "更换工作区" : "选择工作区", 'data-open-workspace', !workspace);
  const needsWorkspace = "<p>请先选择项目文件夹。</p>" + chooser;
  if (page === "start") {
    content.innerHTML = `<div class="setup-steps">
      ${settingRow("打开项目", workspace?.title || "选择任务可以读取和修改的文件夹。", chooser)}
      <div class="settings-row"><div><strong>连接模型</strong><p class="settings-hint" id="settings-start-model">正在检查模型…</p></div>
        <div class="settings-buttons">${settingsButton("配置模型", 'data-settings-page="models"')}</div>
      </div>
      </div><div class="settings-buttons setup-actions">
      ${settingsButton("进入工作台", 'id="finish-setup" disabled', true)}</div>`;
  } else if (page === "defaults") {
    content.innerHTML = `<div id="task-model-options"><p>正在读取模型设置…</p></div>
      <div id="task-permission-options">${workspace ? "<p>正在读取工作区权限…</p>" : needsWorkspace}</div>`;
  } else if (page === "execution") {
    content.innerHTML = `<h3>审批</h3>
      <label class="settings-check"><input type="checkbox" id="flash-review" ${window.praxisFlashReviewEnabled ? "checked" : ""}>
      用 DeepSeek Flash 自动审查</label>
      <p class="settings-hint">开启后，符合条件的请求会把任务文本和工具详情发送给 DeepSeek。更改将在下次发起或恢复前台任务时生效。后台任务使用宿主的审批配置。</p>
      <p class="settings-hint" id="flash-review-status" role="status"></p>
      <h3 class="settings-next">后台任务</h3>
      ${workspace ? `<p class="settings-hint">让新任务在窗口关闭后继续执行。后台任务使用 Praxis 默认模型及当前工作区的权限设置。</p>
      <div class="settings-buttons">${settingsButton("启动后台宿主", 'data-setting-op="host-start" disabled')}
      <label><input type="checkbox" id="use-background" disabled>新任务使用后台宿主</label></div>` : needsWorkspace}`;
  } else if (page === "models") {
    content.innerHTML = `${modelForm()}<h3 class="settings-next">已有 .env 凭据</h3>
      ${settingsButton("选择 .env 文件", 'data-model-dotenv')}
      <div id="settings-model-dotenv"></div><div id="settings-models"></div>`;
  } else if (page === "search") {
    content.innerHTML = '<div id="settings-search"><p>正在读取搜索设置…</p></div>';
  } else if (page === "mcp") {
    content.innerHTML = workspace ? `<div class="settings-buttons">${settingsButton("重连并检查", 'data-setting-op="mcp-reconnect"')}</div>
      <div id="settings-mcp"></div>${mcpForm()}` : needsWorkspace;
  } else if (page === "skills") {
    content.innerHTML = `<div class="settings-buttons skill-actions">
      ${settingsButton("刷新 Skills", 'data-settings-page="skills"')}
      ${threadNow()?.skill ? settingsButton("清除所选 Skill", 'data-select-skill=""') : ""}
      </div><div id="settings-skills"></div>
      <details class="skill-sources"><summary>管理 Skill 来源</summary>
        <div class="settings-buttons">${settingsButton("添加 Skill 目录", 'data-skill-directory=""', true)}</div>
        <div id="settings-skill-sources"></div>
      </details>`;
  } else if (page === "usage") {
    content.innerHTML = workspace ? `<div id="settings-usage"><p>正在汇总模型用量…</p></div>
      ${threadNow()?.loaded ? settingsButton("查看本轮用量", 'data-open-turn-usage') : ""}` : needsWorkspace;
  } else if (page === "profile") {
    content.innerHTML = `<form class="settings-form" id="profile-form">
      <label>显示名称<input name="profile_name" value="${html(state.profileName || "")}" maxlength="32" autocomplete="off"></label>
      <p class="settings-hint">名称保存在此 Mac 的 Praxis 设置中。</p>
      <div class="settings-buttons"><button class="action primary" type="submit">保存资料</button></div>
    </form>
    <div class="settings-connection">${settingRow("当前工作区", workspace?.title || "尚未打开项目", chooser)}
    ${settingRow("模型凭据", "在模型连接中管理供应商配置。", settingsButton("管理模型", 'data-settings-page="models"'))}</div>`;
  } else {
    content.innerHTML = `<div id="settings-plugin"><p>正在读取 Browser 状态…</p></div>${page === "browser" ? `
      <h3 class="settings-next">共享 Chrome 标签页</h3>
      <p>安装官方 Playwright 扩展后，勾选下方选项并发送任务。按工作台提示审批，再在 Chrome 中选择要共享的标签页。</p>
      <div class="settings-buttons">${settingsButton("在 Chrome 中打开扩展说明", 'data-browser-extension')}
      <label><input type="checkbox" id="browser-share" ${threadNow()?.shareBrowser ? "checked" : ""} disabled>为下一轮共享</label>` :
      `<div class="settings-connection">${settingRow("MCP 连接", "连接外部工具与服务。",
        settingsButton("管理连接", 'data-settings-page="mcp"'))}
      ${settingRow("Skills", "查看当前项目和个人目录中的可用流程。",
        settingsButton("查看 Skills", 'data-settings-page="skills"'))}</div>`}`;
  }
  content.insertAdjacentHTML("afterbegin", `<h3 id="settings-page-title">${html(section.textContent)}</h3>`);
  content.scrollTop = 0;

  try {
    if (page === "defaults") {
      const [models, policy] = await Promise.all([
        settingsRequest("models"), workspace ? settingsRequest("task-permissions") : null,
      ]);
      if (!current()) return;
      taskModels = models.filter(model => model.available && Number.isInteger(model.context_tokens));
      renderTaskModel(taskModels.find(model => model.is_default) || taskModels[0]);
      if (policy) renderTaskPermissions(policy);
    } else if (page === "start" || page === "models") {
      const rows = await settingsRequest("models");
      if (!current()) return;
      if (page === "models") {
        renderModelSettings(rows);
        const envStatus = await settingsRequest("model-dotenv-status");
        if (current()) renderModelDotenv(envStatus);
      }
      else {
        const ready = rows.find(row => row.available && row.is_default) || rows.find(row => row.available);
        $("settings-start-model").textContent = ready ? "已配置 " + ready.label : "请选择供应商并配置一个可用的模型。";
        $("finish-setup").disabled = !(workspace && ready);
      }
    } else if (page === "execution") {
      void refreshFlashReviewStatus();
      if (workspace) {
        const status = await settingsRequest("host-status");
        if (!current()) return;
        const toggle = $("use-background");
        toggle.checked = workspace.background === true;
        toggle.disabled = status.state !== "running";
        const start = content.querySelector('[data-setting-op="host-start"]');
        start.disabled = status.state === "running";
        if (start.disabled) start.textContent = "后台宿主已运行";
      }
    } else if (page === "usage" && workspace) {
      const usage = await settingsRequest("workspace-usage");
      if (current()) renderWorkspaceUsage(usage);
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
      await showSettings(setupFlow ? "start" : "models");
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
      await showSettings("execution");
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
  $("choose-skill").disabled = !thread?.loaded;
  $("attach-file").disabled = !thread?.loaded || Boolean(attachmentThread) || (thread?.attachments?.length ?? 0) >= 4;
  const area = $("draft-inputs");
  const chips = thread ? (thread.attachments || []).map(({name}, index) =>
    `<span>${html(name)}<button type="button" data-remove-attachment="${index}" aria-label="移除 ${html(name)}">×</button></span>`) : [];
  if (thread?.skill) chips.push(`<span>Skill · ${html(thread.skill)}<button type="button" data-clear-skill aria-label="移除 Skill">×</button></span>`);
  if (thread?.shareBrowser) chips.push('<span>共享 Chrome 标签页<button type="button" data-clear-browser aria-label="取消共享">×</button></span>');
  area.innerHTML = chips.join("");
  area.hidden = chips.length === 0;
}

function directoryAccessRequest(action, fields = {}) {
  const thread = directoryAccessThread;
  if (!thread) return;
  bridge.postMessage({action, workspace: workspaceFor(thread)?.path, thread: thread.runtimeId, ...fields});
}

window.workbenchExternalDirectoriesChanged = (workspace, id, directories, message) => {
  const thread = directoryAccessThread;
  if (!$("external-directory-dialog").open || thread?.runtimeId !== id || workspaceFor(thread)?.path !== workspace) return;
  $("external-directory-list").innerHTML = directories.length ? directories.map(path =>
    `<div class="directory-access-row"><code>${html(path)}</code><button class="action" type="button"
      data-revoke-directory="${html(path)}">撤销</button></div>`).join("") : "<p>当前会话还没有授权的外部目录。</p>";
  $("external-directory-status").textContent = message;
  $("add-external-directory").disabled = false;
};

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
    if (thread === threadNow()) renderComposer(thread);
    save();
  } catch (error) { toast(error.message); }
}

window.workbenchOpenSettings = page => { void showSettings(page || (settingsWorkspace() ? "defaults" : "start")); };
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
window.workbenchAttachmentChosen = async (files, error) => {
  const thread = attachmentThread;
  if (!thread) return;
  try {
    if (error) toast(error);
    if (files?.length) await setDraftInputs(thread, {files}, "attach");
  } finally {
    attachmentThread = null;
    const active = threadNow();
    if (active) renderComposer(active);
  }
};

function beginAttachmentImport(thread) {
  if (!thread?.loaded || attachmentThread) return 0;
  const remaining = 4 - (thread.attachments?.length ?? 0);
  if (remaining < 1) {
    toast("每轮最多添加 4 个附件。");
    return 0;
  }
  attachmentThread = thread;
  renderComposer(thread);
  return remaining;
}

window.workbenchBeginAttachmentDrop = async () => {
  if ($("settings").open || $("external-directory-dialog").open) return 0;
  if (!threadNow() && settingsWorkspace()) createLiveThread();
  const thread = threadNow();
  if (!thread) {
    toast("请先打开工作区，再拖入文件。");
    return 0;
  }
  if (!thread.loaded) await refreshLiveThread(thread);
  if (thread !== threadNow()) return 0;
  return beginAttachmentImport(thread);
};

function openDirectoryAccess(thread) {
  if (!thread?.loaded || thread.busy || thread.sending || workspaceFor(thread)?.background) return;
  directoryAccessThread = thread;
  $("external-directory-thread").textContent = thread.title;
  $("external-directory-list").replaceChildren();
  $("external-directory-status").textContent = "";
  $("add-external-directory").disabled = true;
  $("external-directory-dialog").showModal();
  directoryAccessRequest("external-directories");
}

function installWorkbenchSettings() {
  const dialog = $("settings");
  $("workbench-menu").hidden = false;
  refreshProfileButton();
  $("workbench-menu").addEventListener("click", event => {
    const button = event.target.closest("button");
    if (button) window.workbenchOpenSettings(button.dataset.settingsPage);
  });
  $("close-settings").addEventListener("click", () => dialog.close());
  $("choose-skill").addEventListener("click", () => void showSettings("skills"));
  const directoryDialog = $("external-directory-dialog");
  $("add-external-directory").addEventListener("click", () => {
    $("add-external-directory").disabled = true;
    directoryAccessRequest("choose-external-directory");
  });
  $("external-directory-list").addEventListener("click", event => {
    const button = event.target.closest("[data-revoke-directory]");
    if (!button) return;
    button.disabled = true;
    directoryAccessRequest("revoke-external-directory", {path: button.dataset.revokeDirectory});
  });
  directoryDialog.addEventListener("close", () => {
    if (!directoryDialog.open) directoryAccessThread = null;
  });
  $("attach-file").addEventListener("click", () => {
    const remaining = beginAttachmentImport(threadNow());
    if (remaining) bridge.postMessage({action: "choose-attachment", remaining});
  });
  $("draft-inputs").addEventListener("click", event => {
    const data = event.target.dataset;
    if (data.removeAttachment !== undefined) void setDraftInputs(threadNow(), {index: Number(data.removeAttachment)}, "detach");
    if ("clearSkill" in data) void setDraftInputs(threadNow(), {skill: null});
    if ("clearBrowser" in data) void setDraftInputs(threadNow(), {share_browser: false});
  });
  dialog.addEventListener("close", () => {
    if (dialog.open) return;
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
    if ("openTurnUsage" in data && threadNow()) {
      dialog.close();
      selectTab("usage", true);
    }
  });
  dialog.addEventListener("change", event => {
    const element = event.target;
    if (element.form?.id === "task-model-form" && element.name === "model") {
      renderTaskModel(taskModels.find(model => model.id === element.value));
      $("task-model-form").elements.model.focus();
    }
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
  dialog.addEventListener("submit", async event => {
    event.preventDefault();
    const form = event.target;
    const control = event.submitter || form.querySelector('button[type="submit"]');
    const values = Object.fromEntries(new FormData(form));
    if (form.id === "task-model-form" || form.id === "task-permission-form") {
      const generation = settingsGeneration;
      const modelForm = form.id === "task-model-form";
      control.disabled = true;
      settingsStatus("正在保存…");
      try {
        if (modelForm) {
          await settingsRequest("model-task-save", {
            model: values.model, context_tokens: Number(values.context_tokens),
            compact_tokens: values.compact_tokens === "" ? null : Number(values.compact_tokens),
            speed: values.speed || null,
          });
          state.effortChoice = values.effort || null;
          delete state.modelChoice;
          modelChoicesLoaded = false;
          loadModelChoices();
        } else {
          await settingsRequest("task-permissions-save", {
            revision: taskPolicy.revision, profile: values.profile,
            network: form.elements.network.checked, search: form.elements.search.checked,
          });
          state.modeChoice = values.approval;
        }
        const thread = threadNow();
        if (thread && !thread.busy && !["running", "waiting", "paused", "interrupted"].includes(thread.stage)) {
          if (modelForm) {
            thread.model = values.model;
            thread.effort = state.effortChoice;
          } else thread.mode = state.modeChoice;
          renderComposer(thread);
        }
        save();
        if (generation === settingsGeneration && dialog.open) {
          await showSettings("defaults");
          if (dialog.open && settingsPage === "defaults") settingsStatus("已保存。");
        }
      } catch (error) {
        if (generation === settingsGeneration && dialog.open) settingsStatus(error.message, true);
      } finally { control.disabled = false; }
    } else if (form.id === "profile-form") {
      state.profileName = values.profile_name.trim().slice(0, 32);
      refreshProfileButton();
      save();
      settingsStatus("个人资料已保存。");
    } else if (form.id === "model-form") {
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
