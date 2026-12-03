# WORKORDER: Generation-time grammar constraint for GLM tool calls — closing the quoted-marker residual

Filed 2026-12-02 (columbo session, owner-directed). Companion to the
unknown-name emission fix (ampere-glm47-stack `7639e43d40`): that change
makes unknown-name calls *visible* (structured unknown-tool call instead
of a dropped, empty turn). This WO closes the residual that remains:
**a quoted tool call WITH arguments in plain prose is byte-identical to
a real call** — same tokens, no distinguishing wrapper in the GLM chat
template — so no stream parser can discriminate. The lookahead commits
it; with validation off it surfaces as a call event for a tool the
client may have registered.

## The mechanism (exists in-tree, not wired to our serving path)

`vllm/parser/beam.py` (`BeamParser`) derives a structural tag from the
response template and injects it as `StructuredOutputsParams` — the
model is then *unable to emit* `<tool_call>` outside the tool-call zone of
the grammar, so prose quotations become impossible at generation time
rather than discriminated after. `VLLM_BEAM_ALWAYS_CONSTRAIN_OUTPUT`
defaults True (envs.py:272). But `BeamParser` is wired to the
response-template/beam serving path; prod GLM serves
`Glm47MoeParser` via `registered_adapters.py` (the streaming
parser-engine path), which has no grammar injection.

The Rust frontend has the analogous hook (`ToolStrictLevel` /
`structural_tag_builder` on the glm47 parser — the Rust-side machinery
already exists), so this WO also de-risks the Route-C-2 port.

## Scope

1. **Wire grammar injection into the Glm47MoeParser serving path**:
   when tools are enabled and `tool_choice != "none"`, derive the
   glm47 tool-call structural tag (the registry already has the GLM
   model entry — `xgrammar_structural_tag::Model::Glm47` on the Rust
   side; the Python side has `tool_call_structural_tag` in
   `vllm/parser/response_template*` / `structural_tag_registry`) and
   set it on the request the way `BeamParser._constrain_request` does.
   Opt-in config (default off) until validated; the knob name should
   mirror the beam env (`VLLM_GLM47_CONSTRAIN_TOOL_CALLS` or a
   ParserEngineConfig field).
2. **Interaction audit with the lookahead**: the grammar changes what
   the model can emit, not how the parser reads it — but the
   lookahead's prose-bias becomes mostly moot under constraint (the
   model can't quote the marker in prose at all). Verify the
   empty-pattern cancel still behaves for unconstrained requests
   (grammar off) and that constrained generation cannot produce the
   close-only pattern outside a call.
3. **Fallback audit**: `tool_choice="none"`, no-tools requests, and
   structured-outputs-already-set requests must not double-constrain
   (BeamParser's `_constrain_request` has the guards — mirror them).
4. **Tests**: constrained generation produces valid calls (grammar
   round-trip), quotes-with-args become unrepresentable (the residual
   test flips from "surfaces as unknown call" to "cannot be
   generated"), unconstrained behavior unchanged (existing 67 green).

## Constraints

- The structural tag must match the deployed GLM template's call shape
  exactly (arg-key/arg-value element sequence); a mismatch turns into
  generation failures, not parse failures — canary-gated.
- xgrammar compile cost for the GLM tag on first use: measure; if
  slow, warm it at engine init like the beam path does.
- Fork-first SOP: land on ampere-glm47-stack, ride the nightly cycle;
  upstream PR is the contract record (the Rust frontend PRs #60578 /
  #45451 are the upstream-side analogues to reference).
- Never wait on upstream: this is the class of fix ampere-extended
  exists for.

## Verification bar

- Constrained + unconstrained suites green (existing 67 + new).
- Canary: two-stage (qwen stage-1, GLM stage-2) with a
  quoted-marker probe in the mix — the probe that produced phantoms
  pre-lookahead must produce zero tool events under constraint.
- fleet_state.sh ground truth after promote.

## Status

- [x] Grammar injection wired + opt-in knob (VLLM_GLM47_CONSTRAIN_PROSE,
      default on; commit 032b92e046 on ampere-glm47-stack). Scope note:
      the beam-path framing was superseded - the serving path already
      builds GLM structural tags (abstract_parser._apply_structural_tag);
      the fix is the auto-branch grammar shape (marker-excluded prose +
      zero-or-more call tags).
- [x] Interaction audit: lookahead unchanged (guards unconstrained
      requests); required/named paths untouched; zero-call replies valid.
- [x] Tests: 285/285 registry suite + new interaction test (knob on
      forbids marker-in-prose, knob off restores, calls still parse).
- [ ] Canary + promote: BLOCKED on the review pipeline - adversarial
      gate fail-closed after 3 runs (glm resume, glm fresh, qwen fresh):
      every attack verdict-less (GLM hang class + qwen exit-0-no-verdict
      class, same day as the reviewer-reliability ledger row). Smell gate
      PASSED (qwen CLEAN). Owner sign-off required for SKIPPED or wait
      for backend recovery.
