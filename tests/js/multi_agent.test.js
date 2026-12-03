/** Agent team configuration and reviewed-plan flows use mocked network only. */
"use strict";

const { setupAift, mustGet, mustQuery, flushMicrotasks } = require("./harness");

let A;
beforeEach(async () => {
  A = setupAift();
  await flushMicrotasks();
});

function response(payload, status = 200) {
  return Promise.resolve({
    ok: status >= 200 && status < 300, status,
    headers: { get: () => "application/json" },
    json: async () => payload, text: async () => JSON.stringify(payload),
  });
}

function settings() {
  return {
    ai: {
      provider: "local",
      local: { base_url: "http://ollama-server:11434/v1", model: "general-model", api_key: "not-needed" },
      openai: { model: "cloud-model", api_key: "test-key" },
      multi_agent: {
        enabled: true, max_parallel_agents: 2,
        coordinator: { id: "coordinator", name: "Coordinator", provider: "openai", model: "planner-model", context_window: 32768 },
        agents: [
          { id: "registry", name: "Registry specialist", provider: "local", model: "local-model", context_window: 32768, capabilities: "Windows persistence" },
          { id: "timeline", name: "Timeline specialist", provider: "claude", model: "cloud-model", context_window: 64000, capabilities: "Correlate event timelines" },
        ],
      },
    },
    server: { port: 5000 },
    evidence: { large_file_threshold_mb: 0 },
    custom_extension: { keep: true },
  };
}

function ready(config = settings()) {
  A.st.settings = config;
  A.applyMultiAgentSettings(config);
  A.setCaseId("case-team");
  A.st.images = [{ image_id: "img-1", label: "Workstation" }];
  A.st.selected = ["runkeys"];
  A.st.selectedAi = ["runkeys"];
  A.st.parse.done = true;
  A.st.parse.selectionStale = false;
  A.st.parsedSelections = {
    caseId: "case-team", runId: "parse-1", mode: "single", artifacts: ["runkeys"], aiArtifacts: ["runkeys"],
    images: { "img-1": { image_id: "img-1", aiArtifacts: ["runkeys"] } },
  };
  A.el.prompt.value = "Investigate persistence";
  A.showStep(4);
}

function plan() {
  const cfg = settings().ai.multi_agent;
  return {
    schema_version: 1, plan_id: "plan-123", fingerprint: "server-fingerprint",
    summary: "Review persistence and its timeline.", coordinator: cfg.coordinator, agents: cfg.agents,
    tasks: [{
      task_id: "task-1", image_id: "img-1", image_label: "Workstation", artifact_key: "runkeys",
      artifact_name: "Run/RunOnce Keys", agent_id: "registry", objective: "Review autoruns", reason: "Persistence expertise",
    }],
  };
}

function planNetwork() {
  global.fetch.mockImplementation((url) => {
    if (url.endsWith("/analysis-plan")) return response({ success: true, plan: plan() });
    return response({ success: true });
  });
}

describe("agent team settings", () => {
  test("loads mixed-provider settings and saves edited roster without losing other config", async () => {
    const cfg = settings();
    global.fetch.mockImplementation(() => response(cfg));
    await A.loadSettings();
    expect(mustGet("setting-team-enabled").checked).toBe(true);
    expect(mustGet("team-workers").children).toHaveLength(2);
    expect(mustQuery(mustGet("team-coordinator"), '[data-agent-field="provider"]').value).toBe("openai");
    const capability = mustQuery(mustGet("team-workers"), '[data-agent-field="capabilities"]');
    capability.value = "Registry and service persistence";
    capability.dispatchEvent(new Event("input", { bubbles: true }));
    let saved;
    global.fetch.mockImplementation((_url, init) => {
      saved = JSON.parse(init.body);
      return response(saved);
    });
    mustGet("settings-form").dispatchEvent(new Event("submit", { bubbles: true, cancelable: true }));
    await flushMicrotasks(25);
    expect(saved.ai.multi_agent.agents[0]).toMatchObject({ id: "registry", provider: "local", capabilities: "Registry and service persistence" });
    expect(saved.ai.multi_agent.agents[1].provider).toBe("claude");
    expect(saved.ai.multi_agent.coordinator.model).toBe("planner-model");
    expect(saved.custom_extension).toEqual({ keep: true });
    expect(saved.ai.openai.api_key).toBe("test-key");
  });

  test("limits the roster to eight workers and validates concurrency", () => {
    for (let i = 0; i < 10; i += 1) mustGet("add-team-worker").click();
    expect(mustGet("team-workers").children).toHaveLength(8);
    expect(mustGet("add-team-worker").disabled).toBe(true);
    const ids = Array.from(mustGet("team-workers").children).map((card) => card.dataset.agentId);
    expect(new Set(ids).size).toBe(8);
    mustGet("setting-team-parallel").value = "5";
    expect(() => A.buildMultiAgentSettings()).toThrow(/between 1 and 4/);
  });

  test("labels the actual coordinator and restores the single-model provider when disabled", async () => {
    const cfg = settings();
    global.fetch.mockImplementation(() => response(cfg));
    await A.loadSettings();
    expect(A.el.providerName.textContent).toContain("Agent team");
    expect(A.el.providerName.textContent).toContain("OpenAI (planner-model)");
    cfg.ai.multi_agent.enabled = false;
    await A.loadSettings();
    expect(A.el.providerName.textContent).not.toContain("Agent team");
    expect(A.el.providerName.textContent).toContain("general-model");
  });

  test("discovery failure preserves manually configured models", async () => {
    ready();
    global.fetch.mockImplementation(() => response({ error: "Ollama unavailable" }, 503));
    await A.loadOllamaModels();
    expect(mustGet("ollama-model-message").textContent).toContain("Model names can still be entered manually");
    expect(mustQuery(mustGet("team-workers"), '[data-agent-field="model"]').value).toBe("local-model");
    expect(mustGet("load-ollama-models").disabled).toBe(false);
  });

  test("adding a worker after loading settings avoids saved worker and coordinator IDs", () => {
    const cfg = settings();
    cfg.ai.multi_agent.coordinator.id = "worker-2";
    cfg.ai.multi_agent.agents[0].id = "worker-1";
    ready(cfg);
    mustGet("add-team-worker").click();
    const cards = Array.from(mustGet("team-workers").children);
    expect(cards).toHaveLength(3);
    expect(["worker-1", "worker-2", "timeline"]).not.toContain(cards.at(-1).dataset.agentId);
    expect(new Set(cards.map((card) => card.dataset.agentId)).size).toBe(3);
  });

  test("validates the backend context-window bounds", () => {
    ready();
    const context = mustQuery(mustGet("team-coordinator"), '[data-agent-field="context_window"]');
    context.value = "1023";
    expect(() => A.buildMultiAgentSettings()).toThrow(/1,024 and 2,000,000/);
    context.value = "2000001";
    expect(() => A.buildMultiAgentSettings()).toThrow(/1,024 and 2,000,000/);
    context.value = "1024";
    expect(A.buildMultiAgentSettings().coordinator.context_window).toBe(1024);
  });

  test("loads installed model suggestions without confusing Kimi's endpoint with Ollama", async () => {
    ready();
    A.el.setProvider.value = "kimi";
    A.el.setLocalUrl.value = "https://api.moonshot.ai/v1";
    global.fetch.mockImplementation(() => response({ models: [{ name: "qwen:8b", parameter_size: "8B", quantization_level: "Q4", context_window: 32768 }] }));
    await A.loadOllamaModels();
    const call = global.fetch.mock.calls.at(-1);
    expect(call[0]).toBe("/api/ollama/models");
    expect(JSON.parse(call[1].body)).toEqual({});
    expect(mustGet("ollama-model-options").firstElementChild.value).toBe("qwen:8b");
    expect(mustGet("ollama-model-options").textContent).toContain("32768 tokens");
  });
});

describe("reviewed analysis plans", () => {
  test("keeps single-model mode unchanged and does not require a plan", async () => {
    const cfg = settings();
    cfg.ai.multi_agent.enabled = false;
    ready(cfg);
    global.fetch.mockImplementation(() => response({ success: true }));
    expect(mustGet("agent-team-body").hidden).toBe(true);
    expect(A.el.runBtn.textContent).toBe("Run Analysis");
    await A.submitAnalysis();
    expect(JSON.parse(global.fetch.mock.calls.at(-1)[1].body)).toEqual({ prompt: "Investigate persistence" });
    expect(A.st.analysis.run).toBe(true);
  });

  test("requires a plan and submits reviewed edits with server identity intact", async () => {
    ready();
    planNetwork();
    expect(A.el.runBtn.disabled).toBe(true);
    await A.submitAnalysis();
    expect(A.el.analysisMsg.textContent).toMatch(/Generate and review/);
    expect(global.fetch.mock.calls.filter(([url]) => url.endsWith("/analyze"))).toHaveLength(0);
    await A.generateAgentPlan();
    expect(mustGet("agent-plan-review").hidden).toBe(false);
    expect(A.el.runBtn.disabled).toBe(false);
    const row = mustGet("agent-plan-tasks").firstElementChild;
    const assignment = mustQuery(row, "select");
    assignment.value = "timeline";
    assignment.dispatchEvent(new Event("change", { bubbles: true }));
    const objective = mustQuery(row, "textarea");
    objective.value = "Correlate autorun timestamps and cite evidence.";
    objective.dispatchEvent(new Event("input", { bubbles: true }));
    await A.submitAnalysis();
    const payload = JSON.parse(global.fetch.mock.calls.find(([url]) => url.endsWith("/analyze"))[1].body);
    expect(payload.execution_plan).toMatchObject({
      schema_version: 1, plan_id: "plan-123", fingerprint: "server-fingerprint",
      tasks: [{ task_id: "task-1", image_id: "img-1", artifact_key: "runkeys", agent_id: "timeline", objective: "Correlate autorun timestamps and cite evidence." }],
    });
    expect(mustQuery(row, "textarea").disabled).toBe(true);
    expect(A.el.runBtn.disabled).toBe(true);
  });

  test("rejects empty task instructions instead of sending them", async () => {
    ready();
    planNetwork();
    await A.generateAgentPlan();
    const objective = mustQuery(mustGet("agent-plan-tasks"), "textarea");
    objective.value = "  ";
    objective.dispatchEvent(new Event("input", { bubbles: true }));
    await A.submitAnalysis();
    expect(A.el.analysisMsg.textContent).toMatch(/non-empty instructions/);
    expect(global.fetch.mock.calls.filter(([url]) => url.endsWith("/analyze"))).toHaveLength(0);
  });

  test("invalidates a reviewed plan on prompt, settings, and reparse changes", async () => {
    ready();
    planNetwork();
    await A.generateAgentPlan();
    A.el.prompt.value = "Investigate a different question";
    A.el.prompt.dispatchEvent(new Event("input", { bubbles: true }));
    expect(A.el.runBtn.disabled).toBe(true);
    expect(mustGet("agent-plan-review").hidden).toBe(true);
    await A.generateAgentPlan();
    mustGet("setting-team-parallel").value = "1";
    mustGet("setting-team-parallel").dispatchEvent(new Event("input", { bubbles: true }));
    expect(A.el.runBtn.disabled).toBe(true);
    expect(mustGet("generate-agent-plan").disabled).toBe(true);
    A.applyMultiAgentSettings(A.st.settings);
    await A.generateAgentPlan();
    A.resetParseState();
    expect(mustGet("agent-plan-review").hidden).toBe(true);
    expect(A.el.runBtn.disabled).toBe(true);
  });

  test("detects an altered parse snapshot even without a DOM change event", async () => {
    ready();
    planNetwork();
    await A.generateAgentPlan();
    A.st.parsedSelections.runId = "parse-2";
    await A.submitAnalysis();
    expect(A.el.analysisMsg.textContent).toMatch(/current plan/);
    expect(global.fetch.mock.calls.filter(([url]) => url.endsWith("/analyze"))).toHaveLength(0);
  });

  test("planning uses only successfully parsed AI-enabled image selections", async () => {
    ready();
    A.st.images.push({ image_id: "img-2", label: "Parse only" });
    A.st.parsedSelections.images["img-2"] = { image_id: "img-2", aiArtifacts: [] };
    planNetwork();
    await A.generateAgentPlan();
    const call = global.fetch.mock.calls.find(([url]) => url.endsWith("/analysis-plan"));
    expect(JSON.parse(call[1].body).images).toEqual([{ image_id: "img-1", artifacts: ["runkeys"] }]);
  });

  test("reset cancels the previous case's planner and ignores its late response", async () => {
    ready();
    let resolvePlanning;
    global.fetch.mockImplementation((url) => {
      if (url.endsWith("/analysis-plan")) return new Promise((resolve) => { resolvePlanning = resolve; });
      return response({ success: true });
    });
    const pending = A.generateAgentPlan();
    expect(mustGet("cancel-agent-plan").hidden).toBe(false);
    A.resetCaseUi();
    expect(global.fetch.mock.calls.some(([url]) => url === "/api/cases/case-team/analysis-plan/cancel")).toBe(true);
    A.setCaseId("case-new");
    resolvePlanning(await response({ success: true, plan: plan() }));
    await pending;
    expect(mustGet("agent-plan-review").hidden).toBe(true);
    expect(A.el.runBtn.disabled).toBe(true);
    expect(A.activeCaseId()).toBe("case-new");
  });
});

describe("task attribution", () => {
  test("tracks two tasks on the same artifact independently and safely updates their status", () => {
    ready();
    const base = { type: "agent_task", image_id: "img-1", artifact_key: "runkeys", provider: "local", model: "local-model", status: "running" };
    A._onAnalysisEvent({ ...base, task_id: "task-1", agent_id: "registry", agent_name: "Registry" });
    A._onAnalysisEvent({ ...base, task_id: "task-2", agent_id: "timeline", agent_name: "<img src=x onerror=alert(1)>" });
    A._onAnalysisEvent({ ...base, task_id: "task-1", status: "completed", message: "Evidence reviewed" });
    const list = mustGet("agent-task-statuses");
    expect(list.children).toHaveLength(2);
    expect(list.firstElementChild.textContent).toContain("completed");
    expect(list.firstElementChild.textContent).toContain("Registry");
    expect(list.querySelector("img")).toBeNull();
    expect(A.st.analysis.order).toHaveLength(0);
    A.resetAnalysisState();
    expect(list.children).toHaveLength(0);
    expect(mustGet("agent-task-progress").hidden).toBe(true);
  });

  test("old-run task events do not appear in the current case", () => {
    ready();
    A.st.analysis.owner = A.newRunOwner("case-team", "analysis");
    A._onAnalysisEvent({ type: "agent_task", task_id: "old", status: "running" }, { caseId: "case-old", runId: "old" });
    expect(mustGet("agent-task-statuses").children).toHaveLength(0);
  });
});
