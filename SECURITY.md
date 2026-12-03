# Security model and hardening

AIFT is a single-user forensic application for a controlled analysis machine. It is not a multi-user server, a parser sandbox, or an antivirus product. Review the deployment environment and model provenance separately from this repository.

## Implemented protections

- The Flask GUI/REST interface and MCP HTTP server enforce loopback binding. The GUI also validates the client address, raw Host, browser Origin and Fetch Metadata before processing requests. Reverse-proxy forwarding headers are rejected. Existing GUI CSRF checks remain enabled; non-browser loopback automation clients continue to work.
- Web responses set a restrictive script/content policy, anti-framing, no-sniff and no-referrer headers. Non-static responses are marked no-store.
- Implicit Dissect `.targetcfg.py` loading is disabled before any target is opened, including discovery, child targets and direct archive probes. The compatibility guard fails closed if the expected Dissect configuration interface changes.
- Optional `security.local_only` enforces local providers with loopback endpoints for planning, workers, synthesis, connection tests, model discovery and chat. Changing security settings invalidates reviewed plans. It applies to new work; it does not retroactively cancel already-running requests.
- Local provider clients disable environment proxies and HTTP redirects. Automatic version checks and full analysis prompt-file retention default to off. Tokenizer cache misses use an offline token estimate rather than downloading data.
- Responses API requests include `store=false`; file upload cleanup still runs after failures. This does not replace a provider's data retention policy.
- Automation admission reserves capacity atomically and retains a slot until the worker stops, including after cancellation. Thread startup failures release reservations. New installs default to two runs per manager and a 1 GiB HTTP upload limit.
- CSV AI preparation enforces positive per-artifact byte/row limits, including files that grow after the initial size check. Oversized inputs are rejected, and raw CSVs remain intact. Extraction bounds are per archive and continue to reject traversal, links, unsafe names and collisions.
- Configuration saves use exclusive, unpredictable temporary files and atomic replacement. POSIX configuration files and new case directories are owner-only. Existing case trees are not recursively changed; Windows permissions follow the destination's ACLs.
- The Anthropic SDK requirement includes the security fixes introduced in 0.87.0. Development dependency updates and scoped glob/minimatch overrides address the advisories found during the review. Scheduled dependency auditing covers Python and npm, including development dependencies.

## Remaining boundaries

1. **Other local processes remain trusted.** Loopback checks are not authentication and do not protect a shared workstation from malicious users or processes on that same workstation. Do not expose the service through an unauthenticated tunnel or proxy. Use a dedicated, non-administrator analysis account.
2. **Parsing still runs in-process.** Unknown vulnerabilities in Dissect, archive libraries, native extensions or file formats can remain. Limit VM memory/disk, take snapshots, and avoid host shared folders and unrelated credentials. Directly Dissect-readable archives do not pass through AIFT's extraction quotas; CSV limits are preparation limits, not a bound on the entire process's memory or parsing work.
3. **The model server is a separate trust boundary.** A loopback endpoint may itself forward requests externally or use cloud-backed models. AIFT cannot enforce that server's behavior. Use locally sourced models, trusted runtimes and an outbound firewall policy for confidential work. Remote Ollama over plain HTTP is not encrypted.
4. **Case data remains sensitive on disk.** CSVs, reports, investigation prompts, audit logs and chat histories remain readable to the account that runs AIFT. Disabling full prompt retention does not remove older files or erase other outputs. Use encrypted storage, appropriate ACLs and a case retention policy. No secure deletion guarantee is provided.
5. **Cloud use is intentional data transmission.** Every cloud worker receives its assigned evidence. A cloud coordinator receives planning context and findings, and follow-up chat may include raw retrieved CSV rows. Turning off file attachments can inline the same data in prompts. Use a local coordinator and local workers when evidence must stay local.
6. **Outputs are untrusted observations.** Evidence can contain prompt injection or spreadsheet formulas. AI findings require examiner verification; source citations do not prove every claim. CSV export preserves original strings, so disable spreadsheet formula interpretation when opening it.
7. **Dependency audits are time-bound.** They match installed or resolved versions against known advisories, not all malicious behavior or unknown vulnerabilities. Future dependency resolutions, operating systems and model installations may differ from the tested environment. Node/npm are only needed for development tests, not ordinary application use.

## Verification

Security regressions cover Host/Origin/peer rejection, GUI CSRF, local automation access, MCP transport restrictions, ignored Dissect configuration, parser compatibility, capacity races/cancellation, CSV growth/limits, provider privacy and offline behavior. The real browser smoke exercises settings, plan review, SSE analysis and report export under the content policy.

Verification snapshot, **2026-12-04**:

- The reviewed first-party code showed no deliberate malware, trojan, persistence mechanism, covert upload destination or model-driven command execution. Windows Defender reported no threats in the tracked-source archive for hardening commit `b2a2ffd`.
- Python 3.13: 3,094 tests and 161 subtests passed; eight skipped, including a POSIX-only permissions check on Windows. Coverage was 89.91%. GitHub also passed the Python suite on 3.10, 3.11, 3.12 and 3.13, and the real MCP stdio smoke test.
- JavaScript: 553 tests across 13 suites passed, with 90.42% line coverage. Real headless Edge checks passed the analysis workflow, report export, privacy settings and browser request protections.
- pip-audit checked all 119 installed Python distributions without skips and found zero known advisory entries. npm audit found zero known vulnerabilities, including development dependencies. The npm lockfile was also checked with a fresh Node 22/npm 10 install to match CI.
- Bandit scanned 33,461 production Python lines with no scan errors or high-severity findings. Its three medium findings were reviewed: escaped HTML wrappers and a fixed HTTPS update endpoint. These static checks do not exercise every execution path.

These checks used synthetic inputs and mocked model responses. They did not validate a real Ollama installation, downloaded models, confidential evidence or the deployment VM. Recheck dependencies after installation in that VM.

The dependency audit workflow runs after manifest/lock changes, weekly, and manually. It sends package identifiers and versions to advisory services, not evidence or local credentials. Audit results are evidence of the specific checks performed, not a blanket certification that the application is safe for every sensitive environment.
