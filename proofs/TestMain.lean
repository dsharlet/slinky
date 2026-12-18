/-
Executable smoke-test suite exercising the Slinky Input IR functional evaluator
and Output IR executable interpreter across all worked examples.
-/

module

public import Slinky

public def main : IO UInt32 := do
  let checks : List (String × Bool) := [
    ("Elementwise (1D tiled mul2 -> add1 vs functional spec)",
      Slinky.Examples.Elementwise.runElementwiseTest),
    ("StencilFold (2D add1 -> 3x3 stencil, sliding window + foldFactor=3 vs functional spec)",
      Slinky.Examples.StencilFold.runStencilFoldTest),
    ("CopyOps.PaddedCopy (copy_stmt with out-of-bounds pad buffer)",
      Slinky.Examples.CopyOps.runPaddedCopyTest),
    ("CopyOps.Concat (make_concat via crop_dim + copy_stmt)",
      Slinky.Examples.CopyOps.runConcatTest),
    ("CopyOps.Stack (make_stack via slice_dim + copy_stmt)",
      Slinky.Examples.CopyOps.runStackTest),
    ("CopyOps.Transpose (transpose view + copy_stmt)",
      Slinky.Examples.CopyOps.runTransposeTest),
    ("BuildPipeline.Elementwise (compiled 1D tiled mul2 -> add1 vs functional spec)",
      Slinky.Examples.BuildPipelineTests.runElementwiseBuildTest),
    ("BuildPipeline.Stencil (compiled 2D add1 -> 3x3 stencil with LoopNest place/store)",
      Slinky.Examples.BuildPipelineTests.runStencilBuildTest),
    ("BuildPipeline.Diamond (compiled diamond DAG in -> a, b -> out)",
      Slinky.Examples.BuildPipelineTests.runDiamondBuildTest),
    ("BuildPipeline.PaddedCopy (compiled external & internal inputCrop padded copies)",
      Slinky.Examples.BuildPipelineTests.runPaddedCopyBuildTest),
    ("BuildPipeline.Concat (compiled makeConcat vs functional spec)",
      Slinky.Examples.BuildPipelineTests.runConcatBuildTest),
    ("BuildPipeline.Stack (compiled makeStack vs functional spec)",
      Slinky.Examples.BuildPipelineTests.runStackBuildTest),
    ("BuildPipeline.ConstLetsMeta (compiled const buffer + lets + bufMin/Max + call scalars)",
      Slinky.Examples.BuildPipelineTests.runConstLetsMetaBuildTest),
    ("BuildPipeline.Nested2DTiled (compiled 2D nested LoopNest ly/lx with place & store)",
      Slinky.Examples.BuildPipelineTests.runNested2DTiledBuildTest),
    ("BuildPipeline.NegativeRejections (rejects cyclic DAGs and invalid schedules)",
      Slinky.Examples.BuildPipelineTests.runNegativeRejectionTests),
    ("BuildPipeline.StencilSlideFold (emits foldFactor=3 + warmup shift min-2 + exact output)",
      Slinky.Examples.BuildPipelineTests.runStencilSlideFoldBuildTest),
    ("BuildPipeline.DisjointTileFold (emits foldFactor=3 on store(tmp, root) disjoint tiles)",
      Slinky.Examples.BuildPipelineTests.runDisjointTileFoldBuildTest),
    ("BuildPipeline.CoupledDimGuards (skips unsound sliding on multi-output & coupled-dim producers)",
      Slinky.Examples.BuildPipelineTests.runCoupledDimGuardBuildTest),
    ("BuildPipeline.ZeroElemSizeNoFold (leaves elemSize=0 buffer unfolded)",
      Slinky.Examples.BuildPipelineTests.runZeroElemSizeNoFoldBuildTest),
    ("BuildPipeline.SymbolicStepSlide (emits origMinVar letStmt + select fallback for symbolic step)",
      Slinky.Examples.BuildPipelineTests.runSymbolicStepSlideBuildTest),
    ("BuildPipeline.UserFoldFactor (accepts widened foldFactor=4, rejects too-small foldFactor=2)",
      Slinky.Examples.BuildPipelineTests.runUserFoldFactorBuildTest),
    ("BuildPipeline.ForwardIdentityAlias (eliminates internal identity copy & child allocate)",
      Slinky.Examples.BuildPipelineTests.runForwardIdentityAliasBuildTest),
    ("BuildPipeline.BackwardExtOutAlias (internal producer writes directly into external output)",
      Slinky.Examples.BuildPipelineTests.runBackwardExtOutAliasBuildTest),
    ("BuildPipeline.ShiftedAlias (eliminates shifted copy via makeBuffer + bufferAt offset)",
      Slinky.Examples.BuildPipelineTests.runShiftedAliasBuildTest),
    ("BuildPipeline.TransposeAlias (eliminates 2D transpose copy via transposeView)",
      Slinky.Examples.BuildPipelineTests.runTransposeAliasBuildTest),
    ("BuildPipeline.ConcatBackwardAlias (makeConcat internal producers backward-alias into output)",
      Slinky.Examples.BuildPipelineTests.runConcatBackwardAliasBuildTest),
    ("BuildPipeline.StackBackwardAlias (makeStack internal producers backward-alias via sliceView)",
      Slinky.Examples.BuildPipelineTests.runStackBackwardAliasBuildTest),
    ("BuildPipeline.PaddedAliasGrowth (forward padded alias grows internal root via sharedSym)",
      Slinky.Examples.BuildPipelineTests.runPaddedAliasGrowthBuildTest),
    ("BuildPipeline.FoldedAlias (forward-aliases folded root inside loop, rejects escaping consumer)",
      Slinky.Examples.BuildPipelineTests.runFoldedAliasBuildTest),
    ("BuildPipeline.AliasInPlace (in-place single + 2-call chain reuse, live-after-use guard, stmtIsPureSeq)",
      Slinky.Examples.BuildPipelineTests.runAliasInPlaceBuildTest),
    ("BuildPipeline.ImplementCopies (lowers strided & coupled padded copies into primitive loops)",
      Slinky.Examples.BuildPipelineTests.runImplementCopiesBuildTest),
    ("BuildPipeline.DataParallel (parallel loop closure + adversarial out-of-order execution)",
      Slinky.Examples.ConcurrentBuildTests.runDataParallelBuildTest),
    ("BuildPipeline.PipelinedStencil (semaphore sync + backpressure row S + scaled fold + adversarial scheduling)",
      Slinky.Examples.ConcurrentBuildTests.runPipelinedStencilBuildTest),
    ("BuildPipeline.SerialFallbackOuterScratch (demotes non-disjoint outer scratch loop to serial)",
      Slinky.Examples.ConcurrentBuildTests.runSerialFallbackOuterScratchTest),
    ("BuildPipeline.ParallelAliasedCopy (parallel loop copy aliasing + out-of-order execution)",
      Slinky.Examples.ConcurrentBuildTests.runParallelAliasedCopyTest),
    ("StmtOpt.UndefAndSimplifyExpr (undef constructors + algebraic expression simplifier)",
      Slinky.Examples.StmtOptTests.runUndefAndSimplifyExprTest),
    ("StmtOpt.SimplifyStmt (constant checks, empty loops, block flattening, empty lets)",
      Slinky.Examples.StmtOptTests.runSimplifyStmtTest),
    ("StmtOpt.DeshadowAndLiftConstants (binder uniqueness + root constant hoisting)",
      Slinky.Examples.StmtOptTests.runDeshadowAndLiftConstantsTest),
    ("StmtOpt.FuseSiblings (adjacent identical view fusion with var substitution)",
      Slinky.Examples.StmtOptTests.runFuseSiblingsTest),
    ("StmtOpt.RemovePureDims (unit output dim slicing respecting minRank)",
      Slinky.Examples.StmtOptTests.runRemovePureDimsTest),
    ("StmtOpt.InsertEarlyFree (eager heap free inserted after last use before trailing work)",
      Slinky.Examples.StmtOptTests.runInsertEarlyFreeTest),
    ("StmtOpt.RemoveChecksAndNoChecks (pure check stripping + buildPipelineNoChecks parity)",
      Slinky.Examples.StmtOptTests.runRemoveChecksAndNoChecksTest)
  ]
  let mut failed : Nat := 0
  for (name, ok) in checks do
    if ok then
      IO.println s!"[PASS] {name}"
    else
      IO.eprintln s!"[FAIL] {name}"
      failed := failed + 1
  if failed == 0 then
    IO.println s!"All {checks.length} Slinky semantics tests passed."
    return 0
  else
    IO.eprintln s!"{failed} / {checks.length} tests failed."
    return 1
