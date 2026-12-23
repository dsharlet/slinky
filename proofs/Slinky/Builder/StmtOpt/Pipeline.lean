/-
Composition of the Layer 6 post-emission statement optimization pipeline (`optimizeStmt`):
`deshadow` → `liftConstants` → `simplifyStmt` → `removePureDims` → `fuseSiblings` →
`simplifyStmt` → `insertEarlyFree`.

Kept below `Emit.lean` in the import DAG so `optimizePipeline` and `buildPipelineNoChecks`
can invoke `optimizeStmt` and `removeChecks` directly.
-/

module

public import Slinky.Builder.Simplify.Stmt
public import Slinky.Builder.StmtOpt.LiftConstants
public import Slinky.Builder.StmtOpt.RemoveChecks

@[expose] public section

namespace Slinky.Builder

/-- Full post-copy-lowering statement optimization pipeline:
    1. `deshadow` (alpha-rename shadowed binders for global uniqueness)
    2. `liftConstants` (hoist literal constants to a root constant `letStmt`)
    3. `simplifyStmt {}` (algebraic & structural simplification)
    4. `removePureDims outSyms` (slice provably unit dimensions at call sites)
    5. `fuseSiblings` (fuse identical adjacent buffer views)
    6. `simplifyStmt {}` (second simplification pass after view fusion / slicing)
    7. `insertEarlyFree` (insert `free(sym)` after last use of heap allocations) -/
def optimizeStmt (extSyms outSyms : List Var) (s : Stmt) : Stmt :=
  let s1 := deshadow s extSyms
  let s2 := liftConstants s1
  let s3 := simplifyStmt {} s2
  let s4 := removePureDims outSyms s3
  let s5 := fuseSiblings s4
  let s6 := simplifyStmt {} s5
  insertEarlyFree s6

theorem optimizeStmt_hasNoClosures {extSyms outSyms : List Var} {s : Stmt}
    (h : stmtHasNoClosures s = true) :
    stmtHasNoClosures (optimizeStmt extSyms outSyms s) = true :=
  insertEarlyFree_hasNoClosures <|
  simplifyStmt_hasNoClosures {} <|
  fuseSiblings_hasNoClosures <|
  removePureDims_hasNoClosures <|
  simplifyStmt_hasNoClosures {} <|
  liftConstants_hasNoClosures <|
  deshadow_hasNoClosures h

theorem optimizeStmt_allCallsInSpec {spec : PipelineSpec} {extSyms outSyms : List Var} {s : Stmt}
    (h : AllCallsInSpec spec s) :
    AllCallsInSpec spec (optimizeStmt extSyms outSyms s) :=
  insertEarlyFree_allCallsInSpec <|
  simplifyStmt_allCallsInSpec {} <|
  fuseSiblings_allCallsInSpec.mpr <|
  removePureDims_allCallsInSpec.mpr <|
  simplifyStmt_allCallsInSpec {} <|
  liftConstants_allCallsInSpec.mpr <|
  (deshadow_allCallsInSpec spec).mpr h

end Slinky.Builder
