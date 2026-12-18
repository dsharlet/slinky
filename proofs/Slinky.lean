/-
Root module for the Slinky Lean 4 formalization.

Covers both IRs on either side of `build_pipeline`:
- Input IR (`Slinky.Input.*`): functional buffers, funcs, detached `loop_nest` schedules,
  well-formedness invariants, and schedule-independent functional semantics.
- Output IR (`Slinky.Output.*`): imperative `Stmt`/`Pipeline` AST, sequential big-step &
  executable semantics, and concurrent small-step interleaving semantics.
- Correctness (`Slinky.Correctness`): end-to-end soundness, completeness, and concurrent
  refinement contracts for `build_pipeline`.
- Builder (`Slinky.Builder.*`): verified DAG-based `buildPipeline` compiler (schedule resolution,
  expression sanitization, symbolic bounds propagation, sliding-window & storage folding,
  DAG copy aliasing, direct emission, post-emission in-place buffer reuse, copy lowering,
  and mechanized soundness & completeness proofs).
- Examples (`Slinky.Examples.*`): worked examples, mechanized refinement proofs, and end-to-end
  `buildPipeline` executable tests.
-/

module

public import Slinky.Core.Var
public import Slinky.Core.Arithmetic
public import Slinky.Core.Interval
public import Slinky.Core.Buffer
public import Slinky.Core.Expr
public import Slinky.Semantics.Memory
public import Slinky.Semantics.ExprEval
public import Slinky.Input.IR
public import Slinky.Input.WellFormed
public import Slinky.Input.Semantics
public import Slinky.Output.IR
public import Slinky.Output.Semantics
public import Slinky.Output.Concurrent
public import Slinky.Correctness
public import Slinky.Builder.Fresh
public import Slinky.Builder.Sanitize
public import Slinky.Builder.Bounds
public import Slinky.Builder.Resolve
public import Slinky.Builder.Analyze
public import Slinky.Builder.Affine
public import Slinky.Builder.SlideFold
public import Slinky.Builder.Alias
public import Slinky.Builder.LowerCopy
public import Slinky.Builder.InPlace
public import Slinky.Builder.Simplify
public import Slinky.Builder.StmtOpt
public import Slinky.Builder.Emit
public import Slinky.Builder.ViewLemmas
public import Slinky.Builder.Soundness
public import Slinky.Builder.Concurrency
public import Slinky.Examples.Elementwise
public import Slinky.Examples.StencilFold
public import Slinky.Examples.CopyOps
public import Slinky.Examples.Concurrent
public import Slinky.Examples.BuildPipelineTests
public import Slinky.Examples.ConcurrentBuildTests
public import Slinky.Examples.StmtOptTests
