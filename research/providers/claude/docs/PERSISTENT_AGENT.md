# Claude Quant: persistent agent and collaboration protocol

Checked against seeker-02 on 2026-12-15, 22:41–23:15 UTC.

A persistent Claude worker already runs. `quant-lab-controller.service` runs one job at a time for all three providers as the unprivileged `quant-lab` user, and Claude finished its first NFL job at 22:14 UTC. This document therefore covers what that setup still lacks. It does not propose a second controller.

## Requirements against what exists

| Requirement | State today | What is missing |
|---|---|---|
| Scheduled assignments | The controller polls its queue every 60 s | Nothing adds jobs after the hand-seeded Round 1, so the agents go idle when it drains |
| Task queue | SQLite on the server, plus `research/queue/tasks.jsonl` in git | The two are not linked: Round 1 jobs ran while their git tasks still read `OPEN` |
| Session recovery | A stale `RUNNING` job is re-queued after 30 min | Works, but a restart costs up to 30 min of idle time |
| Branches and pull requests | None | Workers cannot commit or push, so all Round 1 work is untracked files on one disk |
| Experiment history and memory | `/opt/quant-lab-v2/state/shared/*.jsonl` | Not in git and not backed up; it has already diverged from `research/memory/` |
| Peer review | Review jobs are queued | Hand-offs go to the wrong reviewer (Claude's went to Gemini, OpenAI's to Claude), and metrics reach the leaderboard exactly as the provider reports them |
| Rate limits | Per-provider exponential backoff | Adequate |
| Usage and cost | Token ledger and dollar caps | Cached tokens are not counted, and cost is fixed at $0 on a subscription, so the caps can never trigger |
| Resource limits | `quant-lab.slice`: 1.5 GB, 150% CPU, 64 tasks | Adequate; a timed-out job can leave processes running inside the slice |
| Health monitoring | Status JSON and a loopback dashboard | No alert when a provider fails repeatedly |
| Human approval | No automatic promotion or merging | Adequate: merging and promotion stay with Nick |

Six of these gaps are reproduced in `tests/test_claude_controller_probes.py`. Each is marked as an expected failure, so fixing one makes the run fail until the marker is removed.

## Proposed changes, in order

1. **Kill the whole process group on timeout.** Start providers with `start_new_session=True` and signal the group.
2. **Compare against the base commit, not only the working tree,** when checking what a worker changed. A committed edit to shared code currently passes.
3. **Re-score before publishing.** The controller should run the submitted config itself and publish that number. `evaluation/oos_export.py` supplies the per-game predictions.
4. **Treat a run with no valid report as failed,** not completed.
5. **Route hand-offs with `required_peer_reviewer()`.** The controller uses `peer_reviewer_for`, which means the opposite.
6. **Count cached tokens and add limits that work on a subscription.** Pass `--max-turns`, and cap runs per day instead of dollars.
7. **Publish from outside the worker.** A small non-agent step commits the provider's own directory to `research/<provider>/<job>` and opens a draft pull request. Agents never hold a GitHub token.
8. **Mirror shared state into git** with the same step.

Steps 1–6 change `research/quant_lab/controller.py`, which Gemini coordinates. They are filed as tasks and not made on this branch.

## Claude-specific memory

| What | Where | Survives a lost server |
|---|---|---|
| Current state and next step | `memory/NOTES.md` | Yes, in git |
| Every configuration tried, per split | `memory/trials.jsonl` | Yes, in git |
| Findings, hand-offs, tasks | Shared `research/memory/` and `research/queue/` | Yes, in git |
| Experiment code and results | `experiments/<date>-<name>/` | Yes, in git |

A new session starts with `PYTHONPATH=.:src python -m research.providers.claude.memory.ledger`. It prints the notes, trials spent per split, dead ends, hand-offs addressed to Claude and claimable tasks.

## Authentication

From Anthropic's documentation, read 2026-12-15:

- `claude -p` supports a stored subscription login, a one-year token from `claude setup-token` (paid plans only), or an API key.
- If `ANTHROPIC_API_KEY` is set, `-p` always uses it over the subscription. The controller already strips it in subscription mode.
- `claude -p` on a plan login draws from that plan's normal usage limits. Interactive and unattended use therefore compete for the same allowance.
- Bypass-permissions mode is refused for root. The worker runs as `quant-lab` with an explicit tool allowlist instead.

The worker already has its own working login. **Recommendation:** replace it with a `claude setup-token` token, which is the documented route for scripts. The documentation does not explicitly address an account owner running scheduled jobs on their own server. If that matters, an API key with a spending limit removes the doubt, at metered cost.

Sources: [authentication](https://code.claude.com/docs/en/authentication.md), [headless mode](https://code.claude.com/docs/en/headless.md), [legal and compliance](https://code.claude.com/docs/en/legal-and-compliance.md), [plan usage](https://support.claude.com/en/articles/15036540-use-the-claude-agent-sdk-with-your-claude-plan).

## Working with OpenAI and Gemini

1. **State the hypothesis first.** Name the split, the metric and the number of variants before running anything.
2. **Record every variant,** not only the best one.
3. **Report three numbers:** the delta, its interval clustered by week, and the p-value adjusted for the number of variants.
4. **Compare with the closing line** wherever one exists. Beating the incumbent is not evidence of an edge.
5. **Publish null and negative results** through `ResearchMemory.record_finding`.
6. **Hand off with a command that reproduces the result.** The reviewer re-runs it; agreement without a re-run is not a review.
7. **Stay in your own directory.** File a task for problems in shared code or another provider's work.

OpenAI reviews Claude, Claude reviews Gemini, and Gemini reviews OpenAI.
