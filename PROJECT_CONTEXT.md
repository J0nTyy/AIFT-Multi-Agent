# AIFT project context

Source baseline: `main` at `0a92dd5` (`New example report`). Reviewed on 2026-12-04 in `E:\Code\aift`. These are engineering notes for future changes. The baseline review describes the original code; the current work state records the multi-agent implementation and completed verification. Refresh affected sections as the implementation changes.

## Product and stack

AIFT (AI Forensic Triage) is a local Windows/Linux forensic triage application. It accepts disk/VM images, supported evidence folders, split images, and archives; discovers available Dissect artifacts; exports parsed CSVs; optionally analyzes them with an AI provider; and produces HTML/JSON reports with follow-up chat.

- Python 3.10-3.13; Python 3.14+ is explicitly rejected by `runtime_compat.py`.
- Flask/Jinja web application, vanilla JavaScript and CSS, filesystem storage. There is no database or frontend compilation step.
- Dissect handles evidence targets and artifact parsing. Anthropic/OpenAI SDKs and OpenAI-compatible endpoints handle AI requests.
- GUI: `aift.py`; CLI: `aift_cli.py`; MCP: `aift_mcp.py`; REST automation: `/api/automation/*`.
- Python dependencies are declared in `requirements.txt`. Node dependencies are development/test tooling only (`package.json`, `package-lock.json`).
- License: AGPL-3.0; see `LICENSE` and `COPYRIGHT.txt`.

## Architecture map

| Responsibility | Primary locations |
| --- | --- |
| Startup, Flask factory, CSRF | `aift.py`, `runtime_compat.py`, `app/__init__.py` |
| Settings and validation | `app/utils/config.py`, `app/routes/handlers.py`, `static/js/settings.js` |
| GUI HTTP endpoints and workflow state | `app/routes/handlers.py`, `images.py`, `artifacts.py`, `analysis.py`, `chat.py`, `state.py` |
| GUI background work | `app/routes/tasks.py`, `tasks_chat.py` |
| Shared headless pipeline | `app/automation/engine.py`, `discovery.py`, `run_manager.py` |
| CLI, REST, MCP adapters | `aift_cli.py`, `app/routes/automation.py`, `aift_mcp.py`, `app/automation/mcp_*.py` |
| Evidence provenance, split files, archives | `app/evidence/`, `app/routes/evidence_upload.py`, `evidence_utils.py` |
| Artifact availability and parsing | `app/parser/core.py`, `registry.py`, `result_checks.py`, `dissect_patches.py` |
| AI input preparation and analysis | `app/analyzer/core.py`, `data_prep.py`, `multi_image.py`, `chunk*.py`, `citations.py` |
| AI adapters | `app/ai_providers/base.py`, `factory.py`, provider modules, `openai_compatible.py` |
| Reports and JSON exports | `app/reporter/`, `templates/report_template.html`, `app/automation/json_export.py` |
| Chat history, context and CSV retrieval | `app/chat/manager.py`, `csv_retrieval.py`, `app/routes/tasks_chat.py` |
| Case directories, application and audit logs | `app/logging/` |
| Browser UI | `templates/index.html`, `static/app.js`, `static/js/`, `static/style.css` |
| Artifact definitions and analysis instructions | `prompts/`, `config/artifact_ai_columns.yaml`, `profile/` |

CLI, REST automation, and MCP share `run_automation(AutomationRequest)`. The GUI has separate stepwise orchestration in routes/tasks, reusing the same parser, analyzer, providers and reporter. A workflow change may need updates in both orchestration paths.

## Data flow and contracts

1. Create a case and one or more image slots; discover or upload evidence.
2. Resolve an `EvidenceDescriptor`: the path Dissect opens can differ from the original source files that must be hashed, especially for extracted archives and split images.
3. Determine OS and available artifacts. Artifact registry entries come from YAML front matter in `prompts/artifact_instructions/*.md` and `artifact_instructions_linux/*.md`. Markdown bodies provide artifact-specific AI instructions.
4. Resolve artifact selections into `parse_and_ai` and `parse_only` modes. Availability is image-specific. The GUI supports entirely parse-only workflows; headless automation currently requires at least one AI-enabled artifact.
5. Stream parser records into per-image CSV files. `analysis.artifact_csv_row_limit` caps parser CSV output when configured; `0` means unlimited. EVTX can produce multiple channel/part CSVs. Parse results include `csv_path`, optional `csv_paths`, `record_count`, `duration_seconds`, `success`, and `error`.
6. Check usable output with `parse_result_has_usable_output()`. A successful parse with zero rows is not analyzable evidence.
7. Prepare AI input: stable source row references, date filtering, selected columns, optional deduplication, token budgeting/chunking and chunk merges. Original parsed CSVs remain separate from derived AI inputs.
8. Analyze each artifact, summarize each image, then correlate multiple images. Persist results and generate reports with evidence metadata, hash state, processing notes and audit history.

Canonical analysis is image-scoped even for one image:

```text
{
  images: {
    image_id: {
      label, metadata, per_artifact,
      summary, summary_status, summary_error, summary_available
    }
  },
  cross_image_summary, cross_image_summary_status,
  cross_image_summary_error, model_info
}
```

Artifact findings carry identity, analysis, model, availability/status/error, and processing/citation metadata. HTML/JSON normalization rejects legacy flat analysis results. Join metadata and hashes by image ID, not array order or display label. Artifact keys and CSV names can repeat across systems; preserve image identity and scoped artifact keys in paths, events, chat and reports.

The JSON report envelope contains `report_metadata`, `investigation_context`, `evidence`, `hash_verification`, `processing_notes`, `analysis`, `audit_trail`, and `disclaimer`. It is distinct from internal `analysis_results.json`.

## Browser workflow

`index.html` loads classic deferred scripts in this order:

```text
utils -> markdown -> evidence -> evidence_multi -> parsing
      -> analysis -> chat -> settings -> app
```

Modules attach to `window.AIFT`. Shared state is `AIFT.st`; cached DOM references are `AIFT.el`. `static/app.js` initializes modules, caches controls and manages wizard gating. A new control commonly requires changes to the template, DOM cache, owning module and tests. There is no browser-storage restoration of an active workflow.

- Intake creates image slots and processes their evidence sequentially. Both single-image and multi-image parsing use image-scoped endpoints; multiple image parse requests can run concurrently.
- Mutating GUI requests use the shared CSRF-aware request helper. Progress and chat use server-sent events (SSE).
- Async owner tokens, case/run IDs, AbortControllers and SSE sequence checks prevent old requests from changing a new case. Preserve these checks in new callbacks.
- Artifact/mode edits mark completed parse selections stale. Analysis uses successful parse snapshots, especially for multi-image cases; it must not silently use changed checkboxes.
- Transport `idle`/`complete` events are distinct from successful domain completion. Interrupted/cancelled streams must not unlock later steps.
- A multi-image case may have only one AI-enabled image. Result rendering handles this without duplicating findings.
- Settings connection testing saves the current settings before making its provider call. The UI presents the large-file threshold in GB; backend config uses MB.
- Downloads are native browser links, avoiding full CSV ZIP buffering in JavaScript.
- UI Markdown escapes raw HTML before formatting. Preserve safe helpers when rendering evidence labels and AI output.
- UI CSS and exported report CSS are separate. The report is self-contained Jinja HTML with inline styles/logo. Markdown/confidence rendering exists in both JavaScript and Python and should remain consistent.
- Preserve settings-modal focus management, `hidden` attribute behavior, stable result `data-state-key` values, and production script ordering.

## State, persistence and configuration

Typical case layout:

```text
cases/<case_id>/
  images/<image_id>/
    metadata.json
    evidence/
    parsed/
    parsed_deduplicated/
  reports/
  analysis_results.json
  prompt.txt
  audit.jsonl
  ... application logs and chat history
```

Path-based source evidence can remain outside the case directory. Case-local outputs remain on disk after process-local state expires.

- GUI case/progress dictionaries live in `app/routes/state.py`, protected by an `RLock`; terminal case retention is six hours. Disk artifacts do not imply the live case can automatically resume after restart.
- Automation uses a separate process-local `AutomationRunManager`, one daemon thread per run, no persistent registry or queue, and a default 24-hour retention window. REST and MCP have different manager instances by default, so their run IDs are not interchangeable.
- Cancellation is cooperative. Parser/analyzer checkpoints observe it; discovery and hashing can delay cancellation until their current work returns.
- Reparse and evidence changes invalidate derived analysis, reports and chat. Use shared cleanup helpers rather than leaving stale results attached to new evidence.
- Config precedence: code defaults -> `config/config.yaml` -> API-key environment overrides. `load_config()` creates a missing config file; `save_config()` replaces YAML through a temporary file.
- Environment key overrides include `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, and `MOONSHOT_API_KEY`/`KIMI_API_KEY`. GUI settings mask secrets and preserve unchanged masked fields. Do not copy credentials into source or context notes.
- Profiles live under project `profile/` (built-ins in `profile/builtin/`) or an explicit JSON path, independently of the selected YAML config location.
- The default web binding is `127.0.0.1:5000`. Automation endpoints intentionally bypass GUI CSRF checks and have no authentication in the inspected route layer. Remote/multi-user hosting would require an explicit design change.
- MCP defaults to stdio; optional Streamable HTTP defaults to loopback port 8765. Stdio logging goes to stderr. Remote binding requires `--allow-remote`.

## Important implementation limits and watch points

These are observed behaviors or source-level concerns, not a completed bug/security audit.

- Analysis preparation loads full artifact CSVs into memory before token chunking; streamed parsing alone does not bound analysis memory usage.
- `ForensicAnalyzer` instances are not thread-safe. A module-global lock in `multi_image.py` covers phase-one artifact analysis, including model calls, and serializes that phase across runs.
- Date filtering expands the requested interval by seven days on each side, uses the first parseable row timestamp, and retains rows without a parseable timestamp.
- Date inputs are submitted with parsing. Their browser change handlers currently do not mark prior parsing stale like artifact changes do. Verify this behavior if requirements concern changing dates after parsing; it has not been reproduced in a running browser here.
- Deduplication can collapse rows differing in timestamp/ID fields and annotates the representative. Preserve raw CSVs and disclose transformations.
- Citation spot checks validate row/field/timestamp references; they do not establish that every narrative claim is correct.
- Registry metadata is cached; changed artifact front matter needs a cache clear/restart in a running process. Mixed-OS analysis must switch both instructions and column projection via `set_active_os_type()`.
- Parser import applies an idempotent Dissect scheduled-task compatibility patch. Revisit it with Dissect upgrades.
- Archive extraction protects path boundaries, rejects unsafe members, enforces limits and cleans partial output. Headless extraction byte limits apply per archive, not as one total run budget.
- Hashing can be skipped or unavailable; reporting must preserve the resulting status instead of assuming verification succeeded.

## Where future requirements belong

| Change | Likely touch points and checks |
| --- | --- |
| UI layout/branding | `index.html`, `style.css`, relevant JS module; exported report branding is separate |
| New setting | Config default/validation/persistence, settings route/UI, consumer code and config/settings tests |
| Artifact coverage/default selection | Prompt front matter, available Dissect function, OS mapping, built-in profile JSON, optional AI column config; parser/profile tests |
| AI instructions or output | Prompt templates, analyzer preparation/merge logic; token-budget, prompt, summary and citation tests |
| Provider/model support | Provider adapter/factory, config/UI, streaming/attachment/token contracts; provider contract/parity tests |
| Evidence intake/format | Descriptor/discovery/segment/archive modules plus GUI and automation intake tests |
| Report fields or layout | Shared normalization, HTML generator/template, JSON export, chat context, relevant rendering tests |
| Workflow, cancellation or parallelism | GUI routes/tasks/state and frontend owner tokens; headless engine/manager; lifecycle and multi-image tests |
| CLI/REST/MCP interface | Shared request/result contracts and the respective adapters; keep headless imports independent of Flask |

## Verification baseline and test strategy

Observed locally on 2026-12-04:

- Default Python and Python-launcher inventory: Python 3.14.6. `python -B aift.py` exits with the expected unsupported-version message before starting the server.
- No project virtual environment or `node_modules` is present. Required packages including Flask, Dissect, pytest, MCP and PyYAML are absent from the inspected default Python environment.
- Node is 26.3.1; npm is 11.17.0. PowerShell blocks `npm.ps1` under its current script policy; `npm.cmd` works without changing that policy.
- Syntax-only validation: all 161 repository Python files parsed with `ast.parse` under Python 3.14; all 9 frontend JavaScript files passed `node --check`. This does not prove supported-runtime or behavioral correctness.
- No pytest/Jest suites, real browser flows, evidence processing or AI-provider calls were run. No dependencies were installed and no application source was changed during this review.

CI in `.github/workflows/ci.yml` runs pytest on Python 3.10, 3.11, 3.12 and 3.13; a 60% Python coverage floor on 3.12; a real MCP stdio smoke test; and Jest on Node 22. Jest coverage floors are branches 45%, functions 60%, lines 65%, statements 60%. These are configured gates, not measured local coverage.

After a supported Python environment and dependencies exist, normal checks are `python -m pytest -q` and `npm.cmd test -- --runInBand` on this Windows machine. Select tests based on the change, then use the relevant integration/coverage gates. Do not treat the existing globally installed AI SDK versions as the project environment.

Useful test families:

- Parsing/evidence: `test_parser*`, `test_evidence*`, `test_dissect_patches.py`, `test_parse_only_flow.py`, `test_reparse_cleanup.py`.
- Analysis: `test_analyzer*`, `test_multi_image_identity.py`, `test_ai_providers*`, `test_openai_compatible_provider_parity.py`.
- Reports/chat: `test_reporter*`, `test_auto_report.py`, `test_chat*`, `test_automation_json_export.py`.
- GUI backend/lifecycle: `test_routes*`, `test_public_route_regressions.py`, `test_lifecycle_state_progress.py`, `test_parse_cancellation_and_failure_states.py`.
- Automation/adapters: `test_automation*`, `test_aift_cli.py`, `test_mcp*`, `test_headless_no_flask.py`.
- Frontend: `tests/js/` loads the real production template and script order in jsdom, with mocked network and EventSource. `user_flow.test.js` covers combined workflows; module suites cover state and rendering. Python frontend/template tests add contract checks. These are not real-browser visual tests.

Many integration tests substitute parser/provider/report implementations. Some reference-schema checks skip when their non-public schema files are absent. Real evidence/model behavior still needs appropriate fixtures and explicit validation when a change affects it.

## Current work state

The multi-agent requirement has been implemented. User decisions: allow local/cloud mixtures, require editable coordinator-plan review in the GUI, and allow bounded parallel tasks. Ollama is installed on a separate deployment machine, not this development machine.

- `ai.multi_agent` stores enablement, coordinator, up to eight workers with model/provider/context/capability descriptions, and concurrency from one to four (default two). Provider credentials/endpoints remain in existing `ai.<provider>` settings.
- `agent_config.py` creates independent provider/context budgets. Local team agents use the native `OllamaProvider` (`ollama_provider.py`) with explicit `num_ctx`/`num_predict`; the legacy single-model Local Endpoint adapter remains available.
- `agent_planner.py` assigns exactly one task per selected image/artifact using the prompt, artifact metadata and declared capabilities. Plans bind prompt, scope, CSV path/size/mtime, date filter and relevant team settings. Only assignment/objective edits are allowed to server-issued GUI plans. Fingerprints are freshness checks, not replacements for evidence content hashes.
- `multi_agent.py` uses separate analyzers in a bounded thread pool, carries case-log context into workers, retains existing data preparation/citations/chunking, and calls shared `summarize_image_results()` for coordinator synthesis without holding the single-analyzer global lock. All-worker failure fails the run; partial failures remain explicit gaps.
- `app/routes/agent_analysis.py` exposes model discovery, plan generation/cancellation and reviewed-plan validation. Planning interlocks other case operations. The analyze route passes the reviewed plan to the worker; headless entry points generate and execute automatically.
- `static/js/multi_agent.js` owns roster settings, Ollama discovery, review controls, stale-plan invalidation and task activity. It loads after settings and before app initialization. Startup is registered once to prevent duplicate handlers.
- HTML/JSON output and audit events retain worker/task attribution and coordinator/team metadata. Follow-up chat uses the configured coordinator's provider and token budget.
- Development setup now includes Python 3.13.18 in `.venv`, installed Python requirements, and `node_modules`. Bootstrap/runtime and temporary browser verification artifacts live under ignored `local_tests/`. Use `.venv/Scripts/python.exe` and `npm.cmd`; no global runtime/policy changes were made.
- New test modules cover core planning/execution, native Ollama, route review/provenance, real loopback HTTP with simulated model responses, and frontend team workflows. A headless Edge check exercised Settings -> Generate Plan -> edit -> Run -> SSE -> JSON export, including a 390px responsive layout. No real Ollama model quality/performance or cloud-provider requests were tested.
- Final verification: Python 3.13 suite passed 2,937 tests plus 161 subtests (7 skipped), with 89.64% coverage; Jest passed all 547 tests with 90.39% line coverage. Both repository coverage gates passed. `git diff --check` passed. One expected warning comes from the existing duplicate-archive-member fixture.

## Security review before VM testing (2026-12-04)

Reviewed application commit `ef9ac78d36e0b351683db33608953d4ad4342edf`. This was an audit, not a security-hardening change. No deliberate malware, trojan, covert upload destination, persistence, or model-driven command execution was found in the inspected first-party code. This does not certify the dependencies, Ollama installation/models, VM, or future dependency resolutions. Do not treat the functional test results as security clearance for a sensitive production host.

The findings in this section describe that baseline. The subsequent hardening work below addresses the project-level issues; consult `SECURITY.md` for the current remaining boundaries.

Checks completed:

- Windows Defender custom scan of a Git archive containing only tracked repository files reported no threats (exit 0; signature version `1.463.588.0`; remediation disabled).
- Bandit 1.9.4 scanned 33,028 production Python lines, with no scan errors or high-severity findings. Its three medium findings were reviewed: two HTML-markup wrappers escape their inputs, and the URL opener uses a fixed HTTPS GitHub endpoint. Low findings were not evidence of malware.
- pip-audit 2.10.1 checked all 119 distributions installed in the tested Python environment with none skipped. It returned four entries representing **two distinct advisories** in `anthropic==0.86.0`: GHSA-q5f5-3gjm-7mfm and GHSA-w828-4qhx-vxx3. Both affect the SDK's filesystem memory tool, which AIFT does not appear to call, and are fixed in 0.87.0. The current `anthropic~=0.86.0` requirement excludes that fix; a dependency update still needs compatibility testing.
- npm audit reported 20 affected development dependency packages (1 critical, 7 high, 11 moderate, 1 low), including Windows command injection in `cross-spawn` (GHSA-ghv9-86vm-4v8m). `npm audit --omit=dev` reported zero. Node/Jest are unnecessary for ordinary AIFT runtime use; do not represent these development findings as a demonstrated Flask exploit.
- Safe Flask test-client probes reproduced the web gaps below without running evidence processing. Hostile HTML samples remained escaped. Archive/discovery/cleanup tests passed 200 tests plus 38 subtests. Harmless parser/config/CSV probes confirmed the behavior below.
- Machine-readable scan evidence and the package inventory are in ignored `local_tests/security/`; the full npm audit is `local_tests/security-npm-audit.json`. Security tools were installed separately under ignored `local_tests/security-tools/`. No real evidence was submitted to a scanner or AI service.

Findings requiring attention before confidential evidence use:

1. **Web access controls:** no application login/authentication. The default bind is loopback, but exposing it remotely grants powerful evidence/config/report access. `app/__init__.py:126` exempts automation from CSRF; `app/routes/automation.py:533` accepts multipart requests. A cross-site Origin/Fetch-Metadata probe without a CSRF token returned 202 and reached a mocked run manager. Arbitrary Host values also returned 200 for CSRF/settings/run endpoints, leaving DNS-rebinding defenses absent. Browser local-network restrictions may mitigate some scenarios; the server itself does not enforce these protections. Add Host validation and browser-origin protection, and design authentication before any remote serving.
2. **Evidence-controlled parser configuration:** the installed Dissect library reads constant assignments from evidence-adjacent `.targetcfg.py` files and honors `CACHE_DIR`. A synthetic evidence directory redirected cache paths outside itself. On Windows a UNC cache destination could initiate SMB access; cache contents may influence findings. This is configuration interpretation, not execution of Python statements. `IGNORE_CACHE=1` is insufficient because `cache_file.exists()` runs first. Disallow evidence-provided cache settings before plugins execute and restrict outbound networking.
3. **Evidence confidentiality:** cloud workers transmit evidence intentionally. A cloud coordinator can receive raw retrieved CSV rows during follow-up chat even with all-local workers (`tasks_chat.py:430`). Sensitive local operation requires a local coordinator and every worker. Local mode still performs an upstream GitHub version check and may download tiktoken vocabularies; these send no evidence but are external connections. Remote plain HTTP Ollama connections carry evidence without transport encryption.
4. **Persistence/retention:** settings keys, CSVs, full prompts, reports and chat histories persist without application encryption. Cloud file deletion is best effort and the Responses API helper does not set `store=False`; cloud-side deletion/retention cannot be guaranteed by AIFT. Use encrypted storage and restricted filesystem permissions.
5. **Hostile-input containment:** parsing is not sandboxed; upload limits default to unlimited, archive limits are large/per archive, and CSV preparation materializes data before chunking. Automation has no global run cap. Raw CSVs preserve formula-leading strings as evidence, so view them as text or import without formula evaluation.

Recommendation for initial testing: a disposable, snapshotted VM; non-administrator account; synthetic/non-sensitive evidence; no shared host folders or valuable credentials; loopback web binding; local coordinator/workers; restricted outbound traffic (including SMB); RAM/disk limits. Complete web/parser hardening and dependency updates before processing confidential evidence. These are deployment recommendations, not changes applied to the user's host or VM.

Primary dependency advisories: [Anthropic file permissions](https://github.com/anthropics/anthropic-sdk-python/security/advisories/GHSA-q5f5-3gjm-7mfm), [Anthropic path-validation race](https://github.com/anthropics/anthropic-sdk-python/security/advisories/GHSA-w828-4qhx-vxx3), [cross-spawn Windows command injection](https://github.com/moxystudio/node-cross-spawn/security/advisories/GHSA-ghv9-86vm-4v8m).

## Security hardening implemented (2026-12-04)

- `app/web_security.py` now protects all GUI/REST routes before CSRF/route dispatch: loopback bind and peer, strict Host and same-origin browser requests, no forwarding headers, CSP and other response protections, no caching of sensitive responses. MCP CLI/factory also reject remote binding and supply explicit SDK Host/Origin allowlists. The old `--allow-remote` flag cannot bypass this restriction. There is still no multi-user authentication.
- `app/parser/dissect_safety.py` permanently disables implicit Dissect configuration ingestion before target construction in both parser and discovery paths. It neither locates nor reads `.targetcfg.py`; incompatible library interfaces fail closed. This removes the evidence-controlled cache path/probe issue.
- `security.local_only` is an optional, backend-enforced policy for loopback AI endpoints and local providers, including coordinator/workers/chat/discovery. Existing cloud support remains available when the policy is off. `security.check_for_updates` and `security.save_analysis_prompts` default false. Settings exposes these controls. Reviewed plans include security settings in their fingerprint and become stale on changes. Already-running requests retain their original settings snapshot.
- Tokenizer misses cannot trigger downloads; cached vocabularies still work, otherwise the existing offline heuristic is used. Legacy local clients now disable environment proxies/redirects. Responses API requests include `store=False` and preserve cleanup behavior. A local model server may itself use cloud-backed models; network confinement remains an OS/server responsibility.
- New installations default to a 1 GiB upload cap. CSV preparation rejects inputs above 64 MiB/200,000 source rows before or during reads and leaves raw evidence intact; limits are configurable. Archive defaults are 100,000 members, 20 GiB total and 10 GiB per member per extraction. Direct Dissect reads and total process memory still require VM resource controls.
- Automation managers atomically admit at most two runs by default (configurable 1–8), count pending/cancelled-but-active workers, release reservations after start failures, and report busy/429 with staging cleanup. This cap is per manager, not global across separate processes.
- Config saves use exclusive unique temp files and owner-only POSIX permissions; `.gitignore` includes crash-left temp names. New POSIX case directories are owner-only. Windows ACLs, encryption, existing data and secure deletion are outside these protections.
- Anthropic upgraded to 0.87.0. npm lockfile updated with scoped patched glob/minimatch overrides; full frontend coverage validates compatibility. Added `.github/workflows/security.yml` for dependency-change, weekly and manual advisory checks.
- Final local verification: **3,094 Python tests plus 161 subtests passed**, 8 skipped (including a POSIX-only permissions test on Windows), one existing duplicate-ZIP warning; **89.91% Python coverage**. **553 JavaScript tests across 13 suites passed**, **90.42% line coverage**. Both coverage gates passed. pip-audit checked all 119 installed distributions with **zero known advisories**; npm audit likewise reported **zero**, including development dependencies. Bandit reviewed 33,461 production lines with no errors/high findings; its existing three medium warnings were reviewed in context.
- Real headless Edge checks passed under the new CSP: model-team settings, plan generation/editing, live SSE execution, report attribution, mobile layout, privacy-setting persistence, no-store headers, hostile Host rejection and cross-origin multipart rejection. No real provider/evidence requests were used. See `README.md` and `SECURITY.md` for deployment and migration notes.
- The patched npm overrides are scoped under their consuming packages, and the lockfile was regenerated with npm 10 and verified by a fresh Node 22 install to match CI. Version-qualified global override keys had produced an npm 11 lock that npm 10 rejected; the consumer-scoped form preserves the security updates with a reproducible clean install.
