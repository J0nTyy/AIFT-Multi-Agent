"use strict";

const { setupAift, mustGet, flushMicrotasks } = require("./harness");

let A;
beforeEach(async () => {
  A = setupAift();
  await flushMicrotasks();
});

function response(payload) {
  return Promise.resolve({
    ok: true, status: 200, headers: { get: () => "application/json" },
    json: async () => payload, text: async () => JSON.stringify(payload),
  });
}

function config(enabled = false) {
  return {
    ai: {
      provider: "local", local: { base_url: "http://localhost:11434/v1", model: "local-test", api_key: "not-needed" },
      multi_agent: {
        enabled, max_parallel_agents: 2,
        coordinator: { id: "coordinator", name: "Coordinator", provider: "local", model: "coordinator-test", context_window: 8192 },
        agents: [{ id: "worker", name: "Worker", provider: "local", model: "worker-test", context_window: 8192, capabilities: "Registry" }],
      },
    },
    server: { host: "127.0.0.1", port: 5000 },
    evidence: { large_file_threshold_mb: 1024 },
    automation: { run_retention_seconds: 86400, max_concurrent_runs: 2 },
    security: { local_only: true, check_for_updates: false, save_analysis_prompts: false, extra_flag: "keep" },
  };
}

test("legacy settings without privacy fields reset checkboxes to their documented defaults", async () => {
  const settings = config();
  settings.security.check_for_updates = true;
  settings.security.save_analysis_prompts = true;
  global.fetch.mockImplementation(() => response(settings));
  await A.loadSettings();
  delete settings.security;
  await A.loadSettings();
  for (const id of ["setting-local-only", "setting-check-updates", "setting-save-prompts"]) {
    expect(mustGet(id).checked).toBe(false);
  }
});

test("privacy settings round-trip through the real settings form", async () => {
  const initial = config();
  global.fetch.mockImplementation(() => response(initial));
  await A.loadSettings();
  expect(mustGet("setting-local-only").checked).toBe(true);
  expect(mustGet("setting-check-updates").checked).toBe(false);
  expect(mustGet("setting-save-prompts").checked).toBe(false);
  expect(mustGet("setting-max-concurrent-runs").value).toBe("2");

  mustGet("setting-local-only").checked = false;
  mustGet("setting-check-updates").checked = true;
  mustGet("setting-save-prompts").checked = true;
  mustGet("setting-max-concurrent-runs").value = "3";
  let saved;
  global.fetch.mockImplementation((_url, init) => {
    saved = JSON.parse(init.body);
    return response(saved);
  });
  mustGet("settings-form").dispatchEvent(new Event("submit", { bubbles: true, cancelable: true }));
  await flushMicrotasks(25);
  expect(saved.security).toEqual({ local_only: false, check_for_updates: true, save_analysis_prompts: true, extra_flag: "keep" });
  expect(saved.automation.max_concurrent_runs).toBe(3);
  expect(A.st.settings.security).toEqual(saved.security);
  expect(mustGet("setting-save-prompts").checked).toBe(true);
});

async function reviewedPlan() {
  const settings = config(true);
  A.st.settings = settings;
  A.applyMultiAgentSettings(settings);
  A.setCaseId("privacy-case");
  A.st.images = [{ image_id: "img-1", label: "Synthetic" }];
  A.st.selected = ["runkeys"];
  A.st.selectedAi = ["runkeys"];
  A.st.parse.done = true;
  A.st.parse.selectionStale = false;
  A.st.parsedSelections = {
    caseId: "privacy-case", runId: "parse-1", mode: "single", artifacts: ["runkeys"], aiArtifacts: ["runkeys"],
    images: { "img-1": { image_id: "img-1", aiArtifacts: ["runkeys"] } },
  };
  A.el.prompt.value = "Review synthetic evidence";
  A.showStep(4);
  const team = settings.ai.multi_agent;
  global.fetch.mockImplementation((url) => response(String(url).endsWith("/analysis-plan") ? {
    success: true, plan: {
      schema_version: 1, plan_id: "privacy-plan", fingerprint: "synthetic", summary: "Review registry",
      coordinator: team.coordinator, agents: team.agents,
      tasks: [{ task_id: "task-1", image_id: "img-1", image_label: "Synthetic", artifact_key: "runkeys", artifact_name: "Run keys", agent_id: "worker", objective: "Review registry", reason: "Registry skill" }],
    },
  } : { success: true }));
  await A.generateAgentPlan();
  expect(mustGet("agent-plan-review").hidden).toBe(false);
  expect(A.el.runBtn.disabled).toBe(false);
}

test.each(["setting-local-only", "setting-check-updates", "setting-save-prompts"])(
  "editing %s invalidates a reviewed plan before analysis can start", async (id) => {
    await reviewedPlan();
    const input = mustGet(id);
    input.checked = !input.checked;
    input.dispatchEvent(new Event("change", { bubbles: true }));
    expect(mustGet("agent-plan-review").hidden).toBe(true);
    expect(A.el.runBtn.disabled).toBe(true);
    await A.submitAnalysis();
    expect(global.fetch.mock.calls.some(([url]) => String(url).endsWith("/analyze"))).toBe(false);
  },
);

test("a settings response that changes privacy invalidates a previously reviewed plan", async () => {
  await reviewedPlan();
  const changed = JSON.parse(JSON.stringify(A.st.settings));
  changed.security.local_only = false;
  A.st.settings = changed;
  A.applyMultiAgentSettings(changed);
  expect(mustGet("agent-plan-review").hidden).toBe(true);
  expect(A.el.runBtn.disabled).toBe(true);
});
