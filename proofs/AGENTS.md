# Lean 4 Formalization Guidelines (`proofs/`)

This directory contains the Lean 4 (`leanprover/lean4:v4.36.0` + Mathlib) formalization of Slinky's Input IR, Output IR, semantics, and verified `buildPipeline` compiler. Follow these guidelines whenever adding passes, extending semantics, or refactoring proofs.

## Architecture & Boundaries

- **Specification layer (Layer 1)**: `Slinky/{Core,Input,Output,Semantics}/` and `Slinky/Correctness.lean` define the IRs, operational/functional semantics, and top-level contracts (`BuildPipelineSound`, `BuildPipelineComplete`). Do not modify Layer 1 to work around a compiler proof obligation; only change it when intentionally updating the specification.
- **Compiler & proofs (`Slinky/Builder/`)**: Organized as a shallow, parallelizable DAG (`Tactics/`, `Fresh`, `Sanitize`, `Resolve`, `Bounds/`, `Analyze/`, `Affine`, `SlideFold/`, `Alias/`, `LowerCopy`, `InPlace/`, `Emit`, `ViewLemmas/`, `Soundness/`).
- **Module separation from day 1**: For any new pass or subsystem, separate `Defs.lean` (data structures & algorithm), `Valid.lean` (named invariant structures & lightweight lookup lemmas), and focused proof submodules, re-exported through a thin barrel if needed.

## Hard Structural Budgets

- **File size**: Target ≤ 1,500 lines per `.lean` file (hard cap: 2,000 lines).
- **Theorem size**: Target ≤ 150 lines per theorem (hard cap: 200 lines). If a proof grows past ~150 lines, pause and factor a combinator, context bundle, or domain lemma rather than appending more inline `have`/`cases` chains.
- **Named structures over `And`-tuples**: Never add positional `And`-tuples of more than 3 conjuncts in invariants or specifications. Define named `structure`s with descriptive fields so downstream proofs use dot-field access instead of wide `obtain` destructurings and `.2.2.2...` chains.
- **Zero signature copy-paste**: When decomposing proofs into private helpers, put shared parameters/hypotheses in a `section ... variable ... end` block or a compact bundled context `structure` (e.g., `AfterWriteCtx`, `CopyEdgeSetup`, `LoopCtx`, `CommitCtx`). Do not split a theorem if repeating parameter lists produces a net LOC increase.

## Build the Substrate Before Writing Proofs

Before writing proof bodies for a new pass, register its core rewrite/frame/lookup lemmas and reuse existing automation rather than proving everything in raw `cases`/`have`/`rw` primitives:

1. **Use `Slinky/Builder/Tactics/` (`Attrs.lean`, `Simp.lean`, `Macros.lean`)**:
   - **Monadic & boolean inversion**: `peel_monad`, `split_ok h : e => pat, hx`, `split_some h : e => pat, hx`, `simp_bool`, `var_omega`.
   - **Domain automation**: `slinky_frame`, `slinky_safe`, `slinky_bounds`, `grind`, `omega`.
   - **Shared list/map bridges**: `list_find?_eq_some_of_nodup_key`, `list_mapM_except_ok_iff`, `list_mapM_option_eq_some_iff`, `lookupBuffers_ok_iff`, `evalPureBox_eq_ok_iff`, `env_lookupBuf_eq_some_iff`, `env_lookupInt_eq_some_iff`, `nodup_getElem?_inj`. Check Mathlib/Batteries and `Tactics/Simp.lean` before writing new list, `Nodup`, or `mapM` lemmas.
   - **Register new lemmas immediately**: Tag new lookup/frame/safety lemmas with `@[slinky_frame]`, `@[slinky_safe]`, `@[slinky_arith]`, `@[slinky_inv]`, or `@[grind =]` / `@[grind →]` when introducing new data structures. (Avoid non-terminating or overly general `@[grind]` patterns, and avoid adding new global `@[simp]` lemmas.)
2. **Never duplicate `_sound` and `_complete` proofs**:
   - In `Soundness/`, prove combined Hoare triples using `StmtSpec` (`Soundness/StmtSpec.lean`: `conseq`, `nop`, `seq`, `listBlock`, `letBind`, `forLoop`) so soundness stays unconditional (no `CompleteCtx` hypothesis) while sharing setup, inductions, and statement combinators with completeness.
   - For opposite-direction simulations (like `InPlace/`), keep soundness and completeness theorems separate if their directions differ, but factor shared bidirectional expression-transport helpers (`*_sync` / `EvalPair`) and shared postcondition/transition lemmas in a `section`.
3. **Use frame combinators instead of manual struct rebuilds**:
   - `Soundness/SimInv.lean`: `SimInv.{mapEnv, withHeapFrame, pushLive, dropLive}`, `LiveBufValid.{mapEnv, withLiveExt, withHeapUnchanged}`, `HeapWrittenFrame`.
   - `InPlace/`: `StateRel.{withHeaps, withHeapOpt, withHeapOrig, allocOrig, freshIdOpt_absent, freshIdOrig_absent}`, `Phase1Inv.{withState, withEnvAliases, withEnv, setFreshBuf, setAliasA, setAliasB, ofFreshAllocB, lookupBuf_opt, lookupBuf_orig}`, `TryAliasInv.*`.

## Compile-Time Performance Hygiene

- **Keep elaboration fast**: Treat any single file taking > 10s to elaborate as a performance bug.
- **Prefer structural recursion over non-structural `mutual` WF blocks**: Large `mutual` well-founded recursion blocks incur heavy `guessLex`/`decreasing_tactic` overhead. Pull list/loop helpers outside `mutual` blocks so recursive functions use `termination_by structural` (or `Nat.strong_induction_on` on `sizeOf`).
- **Avoid `simp_all` and unconstrained `simp`/`aesop` in large contexts**: Use targeted `simp only [...]`, `grind`, `omega`, `var_omega`, and `simp_bool`. Reserve `aesop` for small side conditions where `simp`/`grind`/`omega` do not apply.
- **Fast single-file checking (and no concurrent `lake build`)**: Never run concurrent `lake build` processes in the same workspace. When iterating on a single file whose imports have not changed after a build, check it read-only via:
  ```bash
  lake env lean -DwarningAsError=true \
    --setup .lake/build/ir/<Module/Path>.setup.json <Module/Path>.lean
  ```

## Verification Checklist (Required Before Every Commit)

Run all checks from `proofs/`:

1. **Zero-warning build**: `lake build --wfail` (0 errors, 0 warnings).
2. **End-to-end tests**: `lake test` (all semantics and `buildPipeline` tests pass; add tests in `Slinky/Examples/` for every new compiler feature or pass).
3. **Axiom audit**: `lake env lean --run scripts/check_axioms.lean` — must pass with only standard Lean axioms (`[propext, Classical.choice, Quot.sound]`). Zero `sorry`, `admit`, `native_decide`, or custom `axiom`.
4. **Top-level contracts**: Preserve `Slinky.Builder.buildPipeline_sound : Slinky.BuildPipelineSound Slinky.Builder.buildPipeline` and `Slinky.Builder.buildPipeline_complete : Slinky.BuildPipelineComplete Slinky.Builder.buildPipeline`.
5. **CI budget**: Keep clean cold builds comfortably within the `.github/workflows/proofs.yml` timeout (target < 10 minutes).
