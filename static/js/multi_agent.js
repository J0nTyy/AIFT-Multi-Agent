/** Mixed-provider agent settings, reviewed plans, and task progress. */
"use strict";

(() => {
  const A = window.AIFT;
  const { st, el, q } = A;
  const PROVIDERS = { local: "Ollama", claude: "Anthropic", openai: "OpenAI", kimi: "Kimi" };
  const team = {
    plan: null, signature: "", loading: false, owner: null, abort: null,
    taskStates: {}, settingsJson: "", settingsDirty: false, models: [], discovery: null, providerOverride: false,
  };
  let nextAgent = 0;
  const node = (tag, options, children) => A.createDomElement(tag, options, children);
  const config = () => A.obj(A.obj(st.settings).ai).multi_agent || {};
  const enabled = () => A.boolSetting(config().enabled, false);

  function normalizeAgent(raw = {}, coordinator = false) {
    return {
      id: String(raw.id || (coordinator ? "coordinator" : `worker-${++nextAgent}`)),
      name: String(raw.name || (coordinator ? "Coordinator" : "Worker")),
      provider: Object.prototype.hasOwnProperty.call(PROVIDERS, raw.provider) ? raw.provider : "local",
      model: String(raw.model || ""),
      context_window: Math.max(1024, Math.min(2000000, Math.round(A.num(raw.context_window, 32768)))),
      ...(coordinator ? {} : { capabilities: String(raw.capabilities || "") }),
    };
  }

  function field(label, control) {
    const wrap = node("label", { className: "team-agent-field" });
    wrap.appendChild(node("span", { text: label }));
    wrap.appendChild(control);
    return wrap;
  }

  function agentCard(raw, coordinator = false) {
    const agent = normalizeAgent(raw, coordinator);
    const card = node("fieldset", { className: "team-agent-card", dataset: { agentId: agent.id } });
    card.appendChild(node("legend", { text: coordinator ? "Coordinator model" : "Worker model" }));
    const grid = node("div", { className: "team-agent-grid" });
    const input = (key, value, type = "text") => node("input", {
      attrs: { type, ...(type === "number" ? { min: "1024", max: "2000000", step: "1" } : {}) },
      dataset: { agentField: key }, props: { value },
    });
    grid.appendChild(field("Name", input("name", agent.name)));
    const provider = node("select", { dataset: { agentField: "provider" } });
    Object.entries(PROVIDERS).forEach(([value, text]) => provider.appendChild(node("option", { text, attrs: { value } })));
    provider.value = agent.provider;
    grid.appendChild(field("Provider", provider));
    const model = input("model", agent.model);
    const syncModelList = () => {
      if (provider.value === "local") model.setAttribute("list", "ollama-model-options");
      else model.removeAttribute("list");
    };
    provider.addEventListener("change", syncModelList);
    syncModelList();
    grid.appendChild(field("Model", model));
    grid.appendChild(field("Context window (tokens)", input("context_window", agent.context_window, "number")));
    card.appendChild(grid);
    if (!coordinator) {
      card.appendChild(field("Capabilities / strengths", node("textarea", {
        attrs: { rows: "2", placeholder: "e.g. Windows persistence and registry analysis" },
        dataset: { agentField: "capabilities" }, props: { value: agent.capabilities },
      })));
      const remove = node("button", { text: "Remove worker", attrs: { type: "button" }, className: "btn-secondary" });
      remove.addEventListener("click", () => { card.remove(); settingsEdited(); syncAddWorker(); });
      card.appendChild(remove);
    }
    return card;
  }

  function readAgent(card, coordinator = false) {
    const result = { id: card.dataset.agentId };
    card.querySelectorAll("[data-agent-field]").forEach((control) => {
      result[control.dataset.agentField] = A.val(control);
    });
    const normalized = normalizeAgent(result, coordinator);
    if (!normalized.name.trim() || !normalized.model.trim()) throw new Error("Every coordinator and worker needs a name and model.");
    const context = Number(result.context_window);
    if (!Number.isInteger(context) || context < 1024 || context > 2000000) throw new Error("Context windows must be whole numbers between 1,024 and 2,000,000 tokens.");
    normalized.context_window = context;
    return normalized;
  }

  function syncAddWorker() {
    const add = q("add-team-worker");
    if (add) add.disabled = q("team-workers").children.length >= 8;
  }

  function applyMultiAgentSettings(settings) {
    const serialized = JSON.stringify(settings || {});
    if (team.settingsJson && serialized !== team.settingsJson) invalidatePlan("Settings changed. Generate a new plan.");
    team.settingsJson = serialized;
    team.settingsDirty = false;
    const raw = A.obj(A.obj(settings).ai).multi_agent || {};
    q("setting-team-enabled").checked = A.boolSetting(raw.enabled, false);
    q("setting-team-parallel").value = String(A.num(raw.max_parallel_agents, 2));
    q("team-coordinator").replaceChildren(agentCard(raw.coordinator || {}, true));
    q("team-workers").replaceChildren();
    (Array.isArray(raw.agents) ? raw.agents : []).forEach((agent) => q("team-workers").appendChild(agentCard(agent)));
    syncAddWorker();
    syncMultiAgentControls();
  }

  function buildMultiAgentSettings() {
    const isEnabled = q("setting-team-enabled").checked;
    const parallel = Number(q("setting-team-parallel").value);
    if (!Number.isInteger(parallel) || parallel < 1 || parallel > 4) throw new Error("Maximum parallel agents must be between 1 and 4.");
    const read = (card, coordinator) => {
      if (isEnabled) return readAgent(card, coordinator);
      const raw = { id: card.dataset.agentId };
      card.querySelectorAll("[data-agent-field]").forEach((control) => { raw[control.dataset.agentField] = A.val(control); });
      return normalizeAgent(raw, coordinator);
    };
    const agents = Array.from(q("team-workers").children).map((card) => read(card, false));
    if (agents.length > 8 || (isEnabled && !agents.length)) throw new Error("An enabled agent team needs between one and eight workers.");
    return {
      enabled: isEnabled, max_parallel_agents: parallel,
      coordinator: read(q("team-coordinator").firstElementChild, true), agents,
    };
  }

  function settingsEdited() {
    team.settingsDirty = true;
    invalidatePlan("Save your settings, then generate a new plan.");
  }

  function planSignature() {
    return JSON.stringify([A.activeCaseId(), st.parsedSelections, A.val(el.prompt), team.settingsJson]);
  }

  function cancelAgentPlanning() {
    const prior = team.owner;
    const wasLoading = team.loading;
    team.owner = null;
    team.loading = false;
    if (team.abort) team.abort.abort();
    team.abort = null;
    if (wasLoading && prior && prior.caseId) {
      A.apiJson(`/api/cases/${encodeURIComponent(prior.caseId)}/analysis-plan/cancel`, { method: "POST" }).catch(() => {});
    }
    syncMultiAgentControls();
  }

  function invalidatePlan(message = "") {
    const hadPlan = !!team.plan;
    team.plan = null;
    team.signature = "";
    cancelAgentPlanning();
    if (q("agent-plan-review")) q("agent-plan-review").hidden = true;
    if (q("agent-plan-tasks")) q("agent-plan-tasks").replaceChildren();
    if (message && (hadPlan || enabled())) A.setMsg(q("agent-plan-message"), message, "info");
    else A.clearMsg(q("agent-plan-message"));
    syncMultiAgentControls();
  }

  function planningReady() {
    return enabled() && !!A.activeCaseId() && st.parse.done && !st.parse.selectionStale && st.selectedAi.length > 0;
  }

  function syncMultiAgentControls() {
    if (!q("agent-team-analysis")) return;
    if (team.plan && (team.signature !== planSignature() || st.parse.selectionStale || !st.parse.done)) {
      invalidatePlan("Analysis inputs changed. Generate a new plan.");
      return;
    }
    const on = enabled();
    const cfg = config();
    const agents = Array.isArray(cfg.agents) ? cfg.agents : [];
    if (on) {
      const coordinator = A.obj(cfg.coordinator);
      A.setProvider(`Agent team · coordinator: ${coordinator.name || "Coordinator"} · ${PROVIDERS[coordinator.provider] || coordinator.provider || "Ollama"} (${coordinator.model || "model required"})`);
      team.providerOverride = true;
    } else if (team.providerOverride) {
      const ai = A.obj(A.obj(st.settings).ai);
      const provider = A.normProvider(String(ai.provider || ""));
      const model = String(A.obj(ai[provider]).model || "");
      A.setProvider(provider ? `${A.prettyProvider(provider)}${model ? ` (${model})` : ""}` : "Not configured");
      team.providerOverride = false;
    }
    q("agent-team-body").hidden = !on;
    q("agent-team-roster").textContent = on
      ? `Coordinator: ${A.obj(cfg.coordinator).name || "Coordinator"} (${A.obj(cfg.coordinator).model || "model required"}). Up to ${cfg.max_parallel_agents || 2} workers at once.`
      : "Single-model analysis. Configure an agent team to have a coordinator assign work across local and cloud models.";
    q("agent-team-members").replaceChildren(...agents.map((agent) => node("li", {}, [
      node("strong", { text: agent.name || agent.id }),
      node("span", { text: ` · ${PROVIDERS[agent.provider] || agent.provider} / ${agent.model} · ${agent.context_window || 32768} tokens` }),
      node("p", { text: agent.capabilities || "No capability description provided." }),
    ])));
    q("generate-agent-plan").disabled = !planningReady() || team.loading || st.analysis.run || team.settingsDirty;
    q("generate-agent-plan").textContent = team.plan ? "Regenerate Plan" : "Generate Plan";
    q("cancel-agent-plan").hidden = !team.loading;
    q("agent-plan-review").querySelectorAll("select, textarea").forEach((control) => { control.disabled = st.analysis.run || team.loading; });
    if (el.runBtn) {
      el.runBtn.textContent = on ? "Run Reviewed Plan" : "Run Analysis";
      el.runBtn.disabled = st.analysis.run || (on && (!team.plan || team.signature !== planSignature() || team.loading || team.settingsDirty || !planningReady()));
    }
  }

  async function loadOllamaModels() {
    if (team.discovery) team.discovery.abort();
    const controller = new AbortController();
    team.discovery = controller;
    const button = q("load-ollama-models");
    button.disabled = true;
    A.setMsg(q("ollama-model-message"), "Loading installed Ollama models…", "info");
    try {
      const body = {};
      // Only the Local provider editor contains an Ollama endpoint. Kimi uses the same field.
      if (el.setProvider && el.setProvider.value === "local" && A.val(el.setLocalUrl)) body.base_url = A.val(el.setLocalUrl);
      const response = await A.apiJson("/api/ollama/models", { method: "POST", json: body, signal: controller.signal });
      if (team.discovery !== controller || controller.signal.aborted) return;
      team.models = Array.isArray(response.models) ? response.models : [];
      q("ollama-model-options").replaceChildren(...team.models.map((model) => node("option", {
        attrs: { value: model.name }, text: [model.parameter_size, model.quantization_level, model.context_window ? `${model.context_window} tokens` : ""].filter(Boolean).join(" · "),
      })));
      A.setMsg(q("ollama-model-message"), `${team.models.length} installed model${team.models.length === 1 ? "" : "s"} loaded. Choose a suggestion or enter a model name manually.`, "success");
    } catch (error) {
      if (controller.signal.aborted || team.discovery !== controller) return;
      A.setMsg(q("ollama-model-message"), `Could not load models: ${error.message} Model names can still be entered manually.`, "error");
    } finally {
      if (team.discovery === controller) { team.discovery = null; button.disabled = false; }
    }
  }

  async function generateAgentPlan() {
    if (!planningReady() || st.analysis.run || team.loading) {
      A.setMsg(q("agent-plan-message"), "Complete parsing with AI-enabled artifacts before generating a plan.", "error");
      return;
    }
    if (team.settingsDirty) return A.setMsg(q("agent-plan-message"), "Save your settings before generating a plan.", "error");
    invalidatePlan();
    const owner = A.newRunOwner(A.activeCaseId(), "agent-plan");
    const controller = new AbortController();
    const signature = planSignature();
    team.owner = owner;
    team.abort = controller;
    team.loading = true;
    const body = { prompt: A.val(el.prompt) };
    if (A.isMultiImage()) body.images = A._parsedMultiImageSelectionsForAnalysis();
    A.setMsg(q("agent-plan-message"), "The coordinator is preparing a plan…", "info");
    syncMultiAgentControls();
    try {
      const response = await A.apiJson(`/api/cases/${encodeURIComponent(owner.caseId)}/analysis-plan`, {
        method: "POST", json: body, signal: controller.signal, timeout: 0,
      });
      if (team.owner !== owner || owner.caseId !== A.activeCaseId() || controller.signal.aborted || signature !== planSignature()) return;
      const plan = response && response.plan;
      if (!plan || !plan.plan_id || !Array.isArray(plan.tasks) || !plan.tasks.length || !Array.isArray(plan.agents)) {
        throw new Error("The coordinator returned an incomplete plan. Try generating it again.");
      }
      team.plan = A.clone(plan);
      team.signature = signature;
      renderPlan();
      A.setMsg(q("agent-plan-message"), "Review the agent assignments and tasks, then run the reviewed plan.", "success");
    } catch (error) {
      if (team.owner !== owner || controller.signal.aborted) return;
      A.setMsg(q("agent-plan-message"), `Planning failed: ${error.message}`, "error");
    } finally {
      if (team.owner === owner) { team.owner = null; team.abort = null; team.loading = false; }
      syncMultiAgentControls();
    }
  }

  function renderPlan() {
    q("agent-plan-summary").textContent = String(team.plan.summary || "");
    const body = q("agent-plan-tasks");
    body.replaceChildren();
    team.plan.tasks.forEach((task) => {
      const row = node("tr", { dataset: { taskId: task.task_id } });
      const scope = node("td");
      scope.appendChild(node("strong", { text: task.image_label || task.image_id }));
      scope.appendChild(node("p", { text: task.artifact_name || task.artifact_key }));
      row.appendChild(scope);
      const assignment = node("select", { attrs: { "aria-label": `Agent for ${task.artifact_name || task.artifact_key}` }, dataset: { planField: "agent_id" } });
      team.plan.agents.forEach((agent) => assignment.appendChild(node("option", {
        text: `${agent.name || agent.id} · ${agent.model}`, attrs: { value: agent.id },
      })));
      assignment.value = task.agent_id;
      assignment.addEventListener("change", () => { task.agent_id = assignment.value; });
      const agentCell = node("td");
      agentCell.appendChild(assignment);
      row.appendChild(agentCell);
      const objective = node("textarea", { attrs: { rows: "4", "aria-label": `Task for ${task.artifact_name || task.artifact_key}` }, dataset: { planField: "objective" }, props: { value: task.objective || "" } });
      objective.addEventListener("input", () => { task.objective = objective.value; });
      const taskCell = node("td");
      taskCell.appendChild(objective);
      taskCell.appendChild(node("p", { className: "agent-task-reason", text: String(task.reason || "") }));
      row.appendChild(taskCell);
      body.appendChild(row);
    });
    q("agent-plan-review").hidden = false;
  }

  function reviewedExecutionPlan() {
    if (!enabled()) return null;
    if (!planningReady() || team.loading || team.settingsDirty || !team.plan || team.signature !== planSignature()) {
      invalidatePlan("Generate a current plan before running agent analysis.");
      throw new Error("Generate and review a current plan before running agent analysis.");
    }
    const ids = new Set(team.plan.agents.map((agent) => agent.id));
    if (team.plan.tasks.some((task) => !ids.has(task.agent_id) || !String(task.objective || "").trim())) {
      throw new Error("Every planned task needs an assigned agent and non-empty instructions.");
    }
    return A.clone(team.plan);
  }

  function resetMultiAgentAnalysis(options = {}) {
    if (!options.preserveTeamPlan) invalidatePlan();
    team.taskStates = {};
    q("agent-task-statuses").replaceChildren();
    q("agent-task-progress").hidden = true;
    syncMultiAgentControls();
  }

  function onAgentTask(event) {
    const id = String(event.task_id || (event.phase ? `phase:${event.phase}` : ""));
    if (!id) return;
    const previous = team.taskStates[id] || {};
    const current = Object.assign({}, previous, event);
    team.taskStates[id] = current;
    let item = previous.node;
    if (!item) {
      item = node("li", { dataset: { taskId: id } });
      q("agent-task-statuses").appendChild(item);
    }
    current.node = item;
    const attribution = [current.agent_name || current.agent_id, current.provider ? (PROVIDERS[current.provider] || current.provider) : "", current.model].filter(Boolean).join(" · ");
    const scope = [current.image_label || current.image_id, current.artifact_name || current.artifact_key].filter(Boolean).join(" / ");
    item.replaceChildren(
      node("strong", { text: attribution || current.phase || "Agent task" }),
      node("span", { className: "agent-task-state", text: String(current.status || current.phase || "working") }),
      node("p", { text: [scope, current.message || current.error].filter(Boolean).join(" — ") }),
    );
    q("agent-task-progress").hidden = false;
  }

  function setupMultiAgent() {
    if (!q("team-coordinator")) return;
    applyMultiAgentSettings(st.settings || {});
    q("add-team-worker").addEventListener("click", () => {
      if (q("team-workers").children.length >= 8) return;
      const ids = new Set(Array.from(q("team-workers").children).map((card) => card.dataset.agentId));
      if (q("team-coordinator").firstElementChild) ids.add(q("team-coordinator").firstElementChild.dataset.agentId);
      let id;
      do { id = `worker-${++nextAgent}`; } while (ids.has(id));
      q("team-workers").appendChild(agentCard({ id, name: `Worker ${q("team-workers").children.length + 1}` }));
      settingsEdited();
      syncAddWorker();
    });
    q("load-ollama-models").addEventListener("click", loadOllamaModels);
    q("generate-agent-plan").addEventListener("click", generateAgentPlan);
    q("cancel-agent-plan").addEventListener("click", () => invalidatePlan("Planning cancelled."));
    q("agent-team-settings").addEventListener("click", () => {
      A.openSettings();
      q("settings-tab-basic").click();
      q("agent-team-settings-section").open = true;
      q("setting-team-enabled").focus();
    });
    if (el.prompt) el.prompt.addEventListener("input", () => invalidatePlan("Investigation context changed. Generate a new plan."));
    if (el.settingsForm) {
      el.settingsForm.addEventListener("input", settingsEdited);
      el.settingsForm.addEventListener("change", settingsEdited);
    }
  }

  A.setupMultiAgent = setupMultiAgent;
  A.applyMultiAgentSettings = applyMultiAgentSettings;
  A.buildMultiAgentSettings = buildMultiAgentSettings;
  A.isMultiAgentEnabled = enabled;
  A.syncMultiAgentControls = syncMultiAgentControls;
  A.generateAgentPlan = generateAgentPlan;
  A.cancelAgentPlanning = cancelAgentPlanning;
  A.reviewedExecutionPlan = reviewedExecutionPlan;
  A.resetMultiAgentAnalysis = resetMultiAgentAnalysis;
  A.onAgentTask = onAgentTask;
  A.loadOllamaModels = loadOllamaModels;
})();
