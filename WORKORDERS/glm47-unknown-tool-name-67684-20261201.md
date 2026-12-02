# WORKORDER: glm47/minimax unknown-tool-name drop (#67684) — upstream PR lane + fork-side rejected-name decision

Created: 2026-12-01 (columbo, llm-test-tools session — owner-directed
check of vllm-project/vllm#67684). The vllm PR lane owns the upstream
work; the fork-side rejected-name decision is an owner call. **Slice
status verified 2026-12-01: the truncation slice is FIXED fork-side and
deployed; the rejected-name slice is LIVE in prod and unfixed upstream.**

## The bug (verified at source + wheel level)

- `glm47_moe` sets `validate_tool_names=True` in its ParserEngineConfig
  (next `vllm/parser/glm47_moe.py:298`; confirmed in the deployed wheel
  `vllm-2026.10.2.dev1916+ae.1.g1cc08838a`). An unknown tool name is
  silently rejected and the whole call dropped — no warning, no delta —
  so a turn that is only that call returns HTTP 200 with
  `content=null, reasoning=null, tool_calls=null, finish_reason="stop"`.
  Agent clients that retry on empty responses loop forever.
- Engine default is `False` (`parser_engine_config.py:147`); only
  `glm47_moe` and `minimax_m2` enable it. **minimax_m2 has the same
  bug** (shiv2077 repro on main 6cddaa4dd, 2026-11-29, both streaming
  and non-streaming).
- Production signature: #67513's cut-position matrix — the glm47
  "14 no-content" rows are this family. Reporter's production shape:
  VS Code agent client against GLM-5.3-Flash-FP4-Local, deterministic
  at temperature 0, 5/5 replays.

## Slice ledger (what is fixed where, as of 2026-12-01)

| slice | upstream main | fork next | deployed wheel 1cc08838a |
|---|---|---|---|
| truncation (no close tag; max_tokens cut mid-call) | FAILS (4/8 tests, `63bcaee474`) | **FIXED** `ddbfd295d6` (11-21) + 8 tests | **FIXED** (wheel parser_engine.py byte-identical to next — verified) |
| rejected name (validate_tool_names=True drop) | FAILS (#67797 open, stalled) | **LIVE** (`glm47_moe.py:298`) | **LIVE** |

The truncation fix (`ddbfd295d6`: leak unclosed tool-region text to
content at the parser engine's TOOL_CALL_END guard, + streaming twin,
+ `tests/parser/engine/test_glm47_unclosed_leak.py`) predates our
11-28 hand-off comment — it has never been cut as an upstream PR.

## Upstream state

- **#67797** (rejected-name slice, glm47 only): open since ~11-15,
  REVIEW_REQUIRED with bot-only reviews — stalled in the review queue
  ~2 weeks. Its approach: emit the unknown-name call structured so the
  client can error on it (reporter's preference #1).
- **Our hand-off comment** (michael-gpu, 11-28): truncation-slice tests
  + engine mechanism offered to whoever lands a fix; direction ratified
  by owner as evidence+tests hand-off, NOT a competing PR. No
  maintainer response since.
- **Pento95 (12-01)**: inkling data point — grammar-masking the name
  (the suppress approach) loops to max_tokens; supports emit-the-call.
- **shiv2077 (11-29)**: minimax_m2 same bug; #67797 only touches
  glm47_moe.py.

## The ask (vllm PR lane)

1. **Upstream PR — truncation slice**: cut from UPSTREAM main per the
   repo model (pr-to-upstream Phase 4; the #71078 incident rule —
   upstream PR branches are ALWAYS cut from upstream main and contain
   only the fix). Carry `ddbfd295d6`'s parser-engine change
   (parser_engine.py + streaming_parser_engine.py) + the 8-test file,
   rebased/verified on latest upstream main. Draft via new_draft.sh
   with `<name>.destination` = upstream (G14 now enforces the ## Files
   subset — declare exactly the touched files). Full review pipeline,
   owner approval before `gh pr create` (G11 + gate). Reference #67797
   and #67684; the slices are disjoint (truncation produces no name and
   no close tag — nothing for name validation to act on), so no
   conflict.
2. **Rejected-name slice — fork-side decision (owner)**: take #67797's
   approach on next (emit unknown-name calls; glm47_moe + minimax_m2
   configs flip to match the engine default or handle rejection
   structurally) vs keep validation and wait for upstream. If landed
   fork-side: both parser configs + tests for both parsers, ride the
   normal nightly cycle (next → wheel → canary → prod).
3. **minimax_m2 coverage**: run shiv2077's repro against our engine
   patch — the truncation fix is engine-level, so it should cover
   minimax_m2 too; if verified, say so in the upstream PR description
   (one fix, two parsers benefit).
4. **Comment remediation (G3b leak, ours)**: our 11-28 comment body
   carries a leading HTML comment with internal routing metadata
   (`<!-- Comment target: POST /repos/... Direction ratified by
   owner: ... -->`) — publicly visible in the raw body. Edit the
   comment to strip it. Public write: owner approval → review pipeline
   comment tier → gate request. The courtesy-comment-tier TODO row
   (llm-test-tools) is the class fix; this is the instance fix.
5. **Track #67797**: if it gains review/lands, rebase the truncation
   PR on it and drop any now-redundant context.

## Evidence on record

- `~/.pr-drafts/evidence/glm47-truncation-evidence/` (vllm-nightly):
  `WORKORDERS/evidence/prefix-run-63bcaee474.txt` (4 failed / 4 passed on upstream main),
  `WORKORDERS/evidence/base-and-fix-runs.txt` (8/8 with the engine patch).
- Issue #67684 thread: reporter's CPU-only parser repro + token-level
  evidence; shiv2077's minimax repro; Pento95's inkling data.
- Wheel verification (2026-12-01): deployed wheel parser_engine.py
  byte-identical to next; glm47_moe.py carries `validate_tool_names=
  True` (rejected-name slice live in prod).

## Verification bar

- Truncation PR: reproduce the 4-fail baseline on clean upstream main
  first, then 8/8 green on the PR branch; CI green; no fork-internal
  vocabulary in the body (G3b).
- Rejected-name (if landed fork-side): the issue's parser-level A/B
  (validate on/off) green for BOTH glm47 and minimax; prod wheel boots;
  GLM tier-0 green after promote.
- Comment edit: raw comment body shows no HTML comment; thread history
  otherwise preserved.

## Status

- [ ] Owner call: rejected-name slice fork-side (emit vs keep-validate)
- [ ] Truncation upstream PR cut from upstream main + review pipeline
      + owner approval + file
      — branch fix/glm47-unclosed-leak @ 07ddb5685a cut 2026-12-01
      (upstream main 1e4feadd1e15 + cherry-pick of ddbfd295d6); baseline
      4F/4P reproduced on current upstream main, 8/8 with fix, full
      tests/parser/engine 7158 passed; draft glm47-truncation-leak in
      review pipeline (smell findings 4.1/6.1/7.1 addressed 12-01)
- [x] minimax_m2 verified against the engine patch (repro from #67684)
      — engine-level leak covers minimax on both paths; A/B in
      WORKORDERS/evidence/minimax-coverage-ab.txt
- [ ] 11-28 comment HTML-metadata leak edited out (gate + review tier)
      — edit draft glm47-67684-comment-edit prepared (pure 5-line head
      deletion, before/after captured); awaiting pipeline + owner
- [ ] #67797 tracked; rebase truncation PR if it lands
      — checked 12-01: still open, bot-only reviews, stalled
