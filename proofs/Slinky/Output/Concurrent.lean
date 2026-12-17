/-
Concurrent small-step interleaving semantics for the Output IR.
Faithfully models parallel loops (`maxWorkers > 1`), `let_stmt` closures (`init_context`),
`async` / `wait_for`, and atomic multi-semaphore synchronization (`semaphore_init`,
`semaphore_signal`, `semaphore_wait`) as implemented in `slinky/runtime/evaluate.cc`.
-/

module

public import Mathlib.Logic.Relation
public import Slinky.Output.Semantics

@[expose] public section

namespace Slinky

/-- Continuation frame on a concurrent task's control stack. -/
inductive KontFrame where
  /-- Remaining statements in a `block`. -/
  | seq        (rest : List Stmt) (env : Env)
  /-- Restore lexical `Env` upon exiting a scoped binding (`let`, `crop`, `slice`, `transpose`, etc.). -/
  | restoreEnv (savedEnv : Env)
  /-- Free an `allocate`d buffer upon exiting its scope (even on failure unwind). -/
  | freeOnExit (allocId : AllocId) (savedEnv : Env)
  /-- Remaining iterations of a serial loop (`maxWorkers ≤ 1`). -/
  | loopNext   (sym : Var) (iters : List Int) (body : Stmt) (savedEnv : Env)
  /-- Join point waiting for all worker tasks of a parallel loop (`maxWorkers > 1`). -/
  | joinLoop   (children : List TaskId) (savedEnv : Env)
  /-- Join point waiting for an `async` child task upon exiting `body`. -/
  | joinAsync  (child : TaskId) (savedEnv : Env)

/-- Execution state of a single concurrent task. -/
inductive TaskStatus where
  | running (stmt : Stmt) (env : Env) (kont : List KontFrame)
  | returnOk (kont : List KontFrame)
  | unwindFail (code : Int) (kont : List KontFrame)
  | done (code : Int)

/-- Global concurrent machine state: task pool plus shared mutable heap, semaphores, and trace. -/
structure ConcState where
  tasks  : List TaskStatus
  shared : RuntimeState

namespace ConcState

def isTaskDone (cs : ConcState) (tid : TaskId) : Bool :=
  match cs.tasks[tid.id]? with
  | some (.done _) => true
  | _ => false

def taskReturnCode? (cs : ConcState) (tid : TaskId) : Option Int :=
  match cs.tasks[tid.id]? with
  | some (.done c) => some c
  | _ => none

def allDone (cs : ConcState) (tids : List TaskId) : Bool :=
  tids.all cs.isTaskDone

/-- First non-zero return code among completed `tids`, or `0` if all succeeded. -/
def firstFailureCode (cs : ConcState) (tids : List TaskId) : Int :=
  tids.foldl (fun acc tid =>
    if acc != 0 then acc
    else match cs.taskReturnCode? tid with
      | some c => c
      | none => 0) 0

def setTask (cs : ConcState) (tid : TaskId) (status : TaskStatus) : ConcState :=
  { cs with tasks := cs.tasks.set tid.id status }

def freeOnShared (cs : ConcState) (id : AllocId) : ConcState :=
  { cs with shared := { cs.shared with heap := cs.shared.heap.freeIfAlive id } }

def spawnTask (cs : ConcState) (status : TaskStatus) : TaskId × ConcState :=
  let tid : TaskId := ⟨cs.tasks.length⟩
  (tid, { cs with tasks := cs.tasks ++ [status] })

def spawnTasks (cs : ConcState) (statuses : List TaskStatus) : List TaskId × ConcState :=
  let base := cs.tasks.length
  let tids := (List.range statuses.length).map fun k => ⟨base + k⟩
  (tids, { cs with tasks := cs.tasks ++ statuses })

end ConcState

/-- Initialize a worker task's context when spawning a parallel loop body or `async` task,
    mirroring `init_context` in `slinky/runtime/evaluate.cc` lines 513–540.
    If `s` is a closure `let_stmt`, extracts its body and restricts the captured environment. -/
def initWorkerTask (parentEnv : Env) (s : Stmt) (exclude? : Option Var := none) :
    Stmt × Env :=
  match s with
  | .letStmt lets innerBody true _ _ =>
    let captured := (lets.map Prod.fst).filter fun v => exclude? != some v
    (innerBody, parentEnv.restrict captured)
  | _ => (s, parentEnv)

/-- Helper computing the post-spawn state for a parallel loop step. -/
def spawnParallelLoop (cs : ConcState) (sh₃ : RuntimeState) (tid : TaskId)
    (env : Env) (k : List KontFrame) (sym : Var) (body : Stmt) (iters : List Int) : ConcState :=
  let (workerBody, baseEnv) := initWorkerTask env body (some sym)
  let workerStatuses := iters.map fun i =>
    TaskStatus.running workerBody (baseEnv.set sym (.int i)) []
  let (childIds, csSpawned) := { cs with shared := sh₃ }.spawnTasks workerStatuses
  csSpawned.setTask tid (.returnOk (.joinLoop childIds env :: k))

/-- Helper computing the post-spawn state for an `async` step. -/
def spawnAsyncTask (cs : ConcState) (tid : TaskId) (env : Env) (k : List KontFrame)
    (sym? : Option Var) (task body : Stmt) : ConcState :=
  let (taskStmt, taskEnv) := initWorkerTask env task none
  let (childId, csSpawned) := cs.spawnTask (.running taskStmt taskEnv [])
  let envParent := match sym? with
    | some v => env.set v (.task childId)
    | none => env
  let (bodyStmt, bodyEnv) := initWorkerTask envParent body none
  csSpawned.setTask tid (.running bodyStmt bodyEnv (.joinAsync childId env :: k))

/-- Non-deterministic single-step transition of the concurrent machine:
    picks any runnable task `tid` and advances it by one atomic step.
    Tasks blocked on `semaphore_wait`, `wait_for`, `joinLoop`, or `joinAsync` simply have no
    enabled transition until another task satisfies the condition. -/
inductive ConcStep (rtEnv : RuntimeOpEnv) : ConcState → ConcState → Prop where

  -- 1. Returning normally from a statement: pop one continuation frame.
  | ret_done {cs : ConcState} {tid : TaskId} :
      cs.tasks[tid.id]? = some (.returnOk []) →
      ConcStep rtEnv cs (cs.setTask tid (.done 0))

  | ret_seq_nil {cs : ConcState} {tid : TaskId} {env : Env} {k : List KontFrame} :
      cs.tasks[tid.id]? = some (.returnOk (.seq [] env :: k)) →
      ConcStep rtEnv cs (cs.setTask tid (.returnOk k))

  | ret_seq_cons {cs : ConcState} {tid : TaskId} {s : Stmt} {rest : List Stmt}
      {env : Env} {k : List KontFrame} :
      cs.tasks[tid.id]? = some (.returnOk (.seq (s :: rest) env :: k)) →
      ConcStep rtEnv cs (cs.setTask tid (.running s env (.seq rest env :: k)))

  | ret_restoreEnv {cs : ConcState} {tid : TaskId} {saved : Env} {k : List KontFrame} :
      cs.tasks[tid.id]? = some (.returnOk (.restoreEnv saved :: k)) →
      ConcStep rtEnv cs (cs.setTask tid (.returnOk k))

  | ret_freeOnExit {cs : ConcState} {tid : TaskId} {id : AllocId}
      {saved : Env} {k : List KontFrame} :
      cs.tasks[tid.id]? = some (.returnOk (.freeOnExit id saved :: k)) →
      ConcStep rtEnv cs ((cs.setTask tid (.returnOk k)).freeOnShared id)

  | ret_loopNext_nil {cs : ConcState} {tid : TaskId} {sym : Var} {body : Stmt}
      {saved : Env} {k : List KontFrame} :
      cs.tasks[tid.id]? = some (.returnOk (.loopNext sym [] body saved :: k)) →
      ConcStep rtEnv cs (cs.setTask tid (.returnOk k))

  | ret_loopNext_cons {cs : ConcState} {tid : TaskId} {sym : Var} {i : Int}
      {rest : List Int} {body : Stmt} {saved : Env} {k : List KontFrame} :
      cs.tasks[tid.id]? = some (.returnOk (.loopNext sym (i :: rest) body saved :: k)) →
      ConcStep rtEnv cs
        (cs.setTask tid (.running body (saved.set sym (.int i)) (.loopNext sym rest body saved :: k)))

  | ret_joinLoop {cs : ConcState} {tid : TaskId} {children : List TaskId}
      {saved : Env} {k : List KontFrame} :
      cs.tasks[tid.id]? = some (.returnOk (.joinLoop children saved :: k)) →
      cs.allDone children = true →
      ConcStep rtEnv cs
        (cs.setTask tid
          (if cs.firstFailureCode children == 0 then .returnOk k
           else .unwindFail (cs.firstFailureCode children) k))

  | ret_joinAsync {cs : ConcState} {tid : TaskId} {child : TaskId}
      {saved : Env} {k : List KontFrame} {childCode : Int} :
      cs.tasks[tid.id]? = some (.returnOk (.joinAsync child saved :: k)) →
      cs.taskReturnCode? child = some childCode →
      ConcStep rtEnv cs
        (cs.setTask tid (if childCode == 0 then .returnOk k else .unwindFail childCode k))

  -- 2. Unwinding a non-zero error code: free allocations and join spawned children before exiting.
  | fail_done {cs : ConcState} {tid : TaskId} {code : Int} :
      cs.tasks[tid.id]? = some (.unwindFail code []) →
      ConcStep rtEnv cs (cs.setTask tid (.done code))

  | fail_skip_seq {cs : ConcState} {tid : TaskId} {code : Int}
      {rest : List Stmt} {env : Env} {k : List KontFrame} :
      cs.tasks[tid.id]? = some (.unwindFail code (.seq rest env :: k)) →
      ConcStep rtEnv cs (cs.setTask tid (.unwindFail code k))

  | fail_skip_restoreEnv {cs : ConcState} {tid : TaskId} {code : Int}
      {saved : Env} {k : List KontFrame} :
      cs.tasks[tid.id]? = some (.unwindFail code (.restoreEnv saved :: k)) →
      ConcStep rtEnv cs (cs.setTask tid (.unwindFail code k))

  | fail_skip_loopNext {cs : ConcState} {tid : TaskId} {code : Int}
      {sym : Var} {iters : List Int} {body : Stmt} {saved : Env} {k : List KontFrame} :
      cs.tasks[tid.id]? = some (.unwindFail code (.loopNext sym iters body saved :: k)) →
      ConcStep rtEnv cs (cs.setTask tid (.unwindFail code k))

  | fail_freeOnExit {cs : ConcState} {tid : TaskId} {code : Int}
      {id : AllocId} {saved : Env} {k : List KontFrame} :
      cs.tasks[tid.id]? = some (.unwindFail code (.freeOnExit id saved :: k)) →
      ConcStep rtEnv cs ((cs.setTask tid (.unwindFail code k)).freeOnShared id)

  | fail_joinLoop {cs : ConcState} {tid : TaskId} {code : Int}
      {children : List TaskId} {saved : Env} {k : List KontFrame} :
      cs.tasks[tid.id]? = some (.unwindFail code (.joinLoop children saved :: k)) →
      cs.allDone children = true →
      ConcStep rtEnv cs (cs.setTask tid (.unwindFail code k))

  | fail_joinAsync {cs : ConcState} {tid : TaskId} {code : Int}
      {child : TaskId} {saved : Env} {k : List KontFrame} {childCode : Int} :
      cs.tasks[tid.id]? = some (.unwindFail code (.joinAsync child saved :: k)) →
      cs.taskReturnCode? child = some childCode →
      ConcStep rtEnv cs
        (cs.setTask tid (.unwindFail (if childCode != 0 then childCode else code) k))

  -- 3. Stepping statements.
  | step_nop {cs : ConcState} {tid : TaskId} {env : Env} {k : List KontFrame} :
      cs.tasks[tid.id]? = some (.running .nop env k) →
      ConcStep rtEnv cs (cs.setTask tid (.returnOk k))

  | step_block {cs : ConcState} {tid : TaskId} {stmts : List Stmt}
      {env : Env} {k : List KontFrame} :
      cs.tasks[tid.id]? = some (.running (.block stmts) env k) →
      ConcStep rtEnv cs (cs.setTask tid (.returnOk (.seq stmts env :: k)))

  | step_call_ok {cs : ConcState} {tid : TaskId} {env : Env} {k : List KontFrame}
      {opId : OpId} {inSyms outSyms : List Var} {scalarExprs : List Expr} {attrs : CallAttrs}
      {inBufs outBufs : List BufferVal} {scalars : List Int} {sh₁ : RuntimeState}
      {cb : RuntimeCallback} {h' : Heap} :
      cs.tasks[tid.id]? = some (.running (.callStmt opId inSyms outSyms scalarExprs attrs) env k) →
      lookupBuffers env inSyms = .ok inBufs →
      lookupBuffers env outSyms = .ok outBufs →
      evalIntExprList rtEnv.exprFns cs.isTaskDone env cs.shared scalarExprs = .ok (scalars, sh₁) →
      rtEnv.ops opId = some cb →
      cb inBufs outBufs scalars sh₁.heap = .ok h' →
      ConcStep rtEnv cs { (cs.setTask tid (.returnOk k)) with shared := { sh₁ with heap := h' } }

  | step_call_fail {cs : ConcState} {tid : TaskId} {env : Env} {k : List KontFrame}
      {opId : OpId} {inSyms outSyms : List Var} {scalarExprs : List Expr} {attrs : CallAttrs}
      {inBufs outBufs : List BufferVal} {scalars : List Int} {sh₁ : RuntimeState}
      {cb : RuntimeCallback} {code : Int} :
      cs.tasks[tid.id]? = some (.running (.callStmt opId inSyms outSyms scalarExprs attrs) env k) →
      lookupBuffers env inSyms = .ok inBufs →
      lookupBuffers env outSyms = .ok outBufs →
      evalIntExprList rtEnv.exprFns cs.isTaskDone env cs.shared scalarExprs = .ok (scalars, sh₁) →
      rtEnv.ops opId = some cb →
      cb inBufs outBufs scalars sh₁.heap = .error code →
      code ≠ 0 →
      ConcStep rtEnv cs { (cs.setTask tid (.unwindFail code k)) with shared := sh₁ }

  | step_copy {cs : ConcState} {tid : TaskId} {env : Env} {k : List KontFrame}
      {copyOpId : Option CopyOpId} {src dst : Var} {srcX : List Expr} {dstX : List Var}
      {pad? : Option Var} {srcBuf dstBuf : BufferVal} {padBuf? : Option BufferVal}
      {sh' : RuntimeState} :
      cs.tasks[tid.id]? = some (.running (.copyStmt copyOpId src srcX dst dstX pad?) env k) →
      env.lookupBuf src = some srcBuf →
      env.lookupBuf dst = some dstBuf →
      (match pad? with
        | none => padBuf? = none
        | some pv => ∃ pb, env.lookupBuf pv = some pb ∧ padBuf? = some pb) →
      execCopyStmt rtEnv.exprFns cs.isTaskDone env cs.shared srcBuf srcX dstBuf dstX padBuf? =
        .ok sh' →
      ConcStep rtEnv cs { (cs.setTask tid (.returnOk k)) with shared := sh' }

  | step_let {cs : ConcState} {tid : TaskId} {env env₁ : Env} {k : List KontFrame}
      {lets : List (Var × Expr)} {body : Stmt}
      {isClosure isConst : Bool} {maxSym : Option Nat} {sh₁ : RuntimeState} :
      cs.tasks[tid.id]? = some (.running (.letStmt lets body isClosure isConst maxSym) env k) →
      evalLetExprBindings rtEnv.exprFns cs.isTaskDone env cs.shared lets = .ok (env₁, sh₁) →
      ConcStep rtEnv cs
        { (cs.setTask tid (.running body (applyLetEnv lets env₁ isClosure) (.restoreEnv env :: k)))
          with shared := sh₁ }

  | step_loop_serial {cs : ConcState} {tid : TaskId} {env : Env} {k : List KontFrame}
      {sym : Var} {maxWorkers : Expr} {bounds : IntervalExpr} {stepE? : Option Expr} {body : Stmt}
      {mw step : Int} {iv : Interval} {iters : List Int} {sh₁ sh₂ sh₃ : RuntimeState} :
      cs.tasks[tid.id]? = some (.running (.loop sym maxWorkers bounds stepE? body) env k) →
      evalIntExpr rtEnv.exprFns cs.isTaskDone env cs.shared maxWorkers = .ok (mw, sh₁) →
      evalIntervalExpr rtEnv.exprFns cs.isTaskDone env sh₁ bounds = .ok (iv, sh₂) →
      evalOptIntExpr rtEnv.exprFns cs.isTaskDone env sh₂ stepE? 1 = .ok (step, sh₃) →
      loopIters iv step = some iters →
      (mw ≤ 1 ∨ iters.length ≤ 1) →
      ConcStep rtEnv cs
        { (cs.setTask tid (.returnOk (.loopNext sym iters body env :: k))) with shared := sh₃ }

  | step_loop_parallel {cs : ConcState} {tid : TaskId} {env : Env} {k : List KontFrame}
      {sym : Var} {maxWorkers : Expr} {bounds : IntervalExpr} {stepE? : Option Expr} {body : Stmt}
      {mw step : Int} {iv : Interval} {iters : List Int} {sh₁ sh₂ sh₃ : RuntimeState} :
      cs.tasks[tid.id]? = some (.running (.loop sym maxWorkers bounds stepE? body) env k) →
      evalIntExpr rtEnv.exprFns cs.isTaskDone env cs.shared maxWorkers = .ok (mw, sh₁) →
      evalIntervalExpr rtEnv.exprFns cs.isTaskDone env sh₁ bounds = .ok (iv, sh₂) →
      evalOptIntExpr rtEnv.exprFns cs.isTaskDone env sh₂ stepE? 1 = .ok (step, sh₃) →
      loopIters iv step = some iters →
      mw > 1 →
      iters.length > 1 →
      ConcStep rtEnv cs (spawnParallelLoop cs sh₃ tid env k sym body iters)

  | step_allocate_ok {cs : ConcState} {tid : TaskId} {env : Env} {k : List KontFrame}
      {sym : Var} {storage : MemoryType} {elemSizeE : Expr} {dimExprs : List DimExpr}
      {body : Stmt} {elemSize : Int} {rawDims : List DimVal}
      {id : AllocId} {buf : BufferVal} {hAlloc : Heap} {sh₁ sh₂ : RuntimeState} :
      cs.tasks[tid.id]? = some (.running (.allocate sym storage elemSizeE dimExprs body) env k) →
      evalIntExpr rtEnv.exprFns cs.isTaskDone env cs.shared elemSizeE = .ok (elemSize, sh₁) →
      evalDimExprs rtEnv.exprFns cs.isTaskDone env sh₁ dimExprs 1 DimVal.unfolded =
        .ok (rawDims, sh₂) →
      elemSize ≥ 0 →
      (dropTrailingBroadcasts rawDims).all (fun d => d.allocExtent ≥ 0) = true →
      sh₂.heap.alloc (dropTrailingBroadcasts rawDims) elemSize storage = (id, buf, hAlloc) →
      ConcStep rtEnv cs
        { (cs.setTask tid (.running body (env.set sym (.buf buf)) (.freeOnExit id env :: k)))
          with shared := { sh₂ with heap := hAlloc } }

  | step_allocate_fail {cs : ConcState} {tid : TaskId} {env : Env} {k : List KontFrame}
      {sym : Var} {storage : MemoryType} {elemSizeE : Expr} {dimExprs : List DimExpr}
      {body : Stmt} {elemSize : Int} {rawDims : List DimVal} {sh₁ sh₂ : RuntimeState} :
      cs.tasks[tid.id]? = some (.running (.allocate sym storage elemSizeE dimExprs body) env k) →
      evalIntExpr rtEnv.exprFns cs.isTaskDone env cs.shared elemSizeE = .ok (elemSize, sh₁) →
      evalDimExprs rtEnv.exprFns cs.isTaskDone env sh₁ dimExprs 1 DimVal.unfolded =
        .ok (rawDims, sh₂) →
      (elemSize < 0 ∨ (dropTrailingBroadcasts rawDims).all (fun d => d.allocExtent ≥ 0) = false) →
      ConcStep rtEnv cs { (cs.setTask tid (.unwindFail (-1) k)) with shared := sh₂ }

  | step_makeBuffer_ok {cs : ConcState} {tid : TaskId} {env : Env} {k : List KontFrame}
      {sym : Var} {baseE? elemSizeE? : Option Expr} {dimExprs : List DimExpr} {body : Stmt}
      {elemSize : Int} {baseVal? : Option RuntimeVal} {rawDims : List DimVal}
      {buf : BufferVal} {sh₁ sh₂ sh₃ : RuntimeState} :
      cs.tasks[tid.id]? = some (.running (.makeBuffer sym baseE? elemSizeE? dimExprs body) env k) →
      evalOptIntExpr rtEnv.exprFns cs.isTaskDone env cs.shared elemSizeE? 0 = .ok (elemSize, sh₁) →
      (match baseE? with
        | none => baseVal? = none ∧ sh₂ = sh₁
        | some be => ∃ bv, evalExpr rtEnv.exprFns cs.isTaskDone env sh₁ be = .ok (bv, sh₂) ∧
            baseVal? = some bv) →
      evalDimExprs rtEnv.exprFns cs.isTaskDone env sh₂ dimExprs 1 DimVal.unfolded =
        .ok (rawDims, sh₃) →
      buildMakeBufferVal baseVal? elemSize rawDims = .ok buf →
      buf.validate = true →
      ConcStep rtEnv cs
        { (cs.setTask tid (.running body (env.set sym (.buf buf)) (.restoreEnv env :: k)))
          with shared := sh₃ }

  | step_makeBuffer_fail {cs : ConcState} {tid : TaskId} {env : Env} {k : List KontFrame}
      {sym : Var} {baseE? elemSizeE? : Option Expr} {dimExprs : List DimExpr} {body : Stmt}
      {elemSize : Int} {baseVal? : Option RuntimeVal} {rawDims : List DimVal}
      {buf : BufferVal} {sh₁ sh₂ sh₃ : RuntimeState} :
      cs.tasks[tid.id]? = some (.running (.makeBuffer sym baseE? elemSizeE? dimExprs body) env k) →
      evalOptIntExpr rtEnv.exprFns cs.isTaskDone env cs.shared elemSizeE? 0 = .ok (elemSize, sh₁) →
      (match baseE? with
        | none => baseVal? = none ∧ sh₂ = sh₁
        | some be => ∃ bv, evalExpr rtEnv.exprFns cs.isTaskDone env sh₁ be = .ok (bv, sh₂) ∧
            baseVal? = some bv) →
      evalDimExprs rtEnv.exprFns cs.isTaskDone env sh₂ dimExprs 1 DimVal.unfolded =
        .ok (rawDims, sh₃) →
      buildMakeBufferVal baseVal? elemSize rawDims = .ok buf →
      buf.validate = false →
      ConcStep rtEnv cs { (cs.setTask tid (.unwindFail (-1) k)) with shared := sh₃ }

  | step_cloneBuffer {cs : ConcState} {tid : TaskId} {env : Env} {k : List KontFrame}
      {sym src : Var} {body : Stmt} {srcBuf : BufferVal} :
      cs.tasks[tid.id]? = some (.running (.cloneBuffer sym src body) env k) →
      env.lookupBuf src = some srcBuf →
      ConcStep rtEnv cs
        (cs.setTask tid (.running body (env.set sym (.buf srcBuf.clone)) (.restoreEnv env :: k)))

  | step_cropBuffer {cs : ConcState} {tid : TaskId} {env : Env} {k : List KontFrame}
      {sym src : Var} {bounds : List IntervalExpr} {body : Stmt}
      {srcBuf : BufferVal} {evalBounds : List (Option Int × Option Int)} {sh₁ : RuntimeState} :
      cs.tasks[tid.id]? = some (.running (.cropBuffer sym src bounds body) env k) →
      env.lookupBuf src = some srcBuf →
      evalOptIntervalList rtEnv.exprFns cs.isTaskDone env cs.shared bounds = .ok (evalBounds, sh₁) →
      ConcStep rtEnv cs
        { (cs.setTask tid
            (.running body (env.set sym (.buf (srcBuf.cropBuffer evalBounds))) (.restoreEnv env :: k)))
          with shared := sh₁ }

  | step_cropDim {cs : ConcState} {tid : TaskId} {env : Env} {k : List KontFrame}
      {sym src : Var} {dim : Nat} {bounds : IntervalExpr} {body : Stmt}
      {srcBuf : BufferVal} {iv : Interval} {sh₁ : RuntimeState} :
      cs.tasks[tid.id]? = some (.running (.cropDim sym src dim bounds body) env k) →
      env.lookupBuf src = some srcBuf →
      evalIntervalExprWithDefault rtEnv.exprFns cs.isTaskDone env cs.shared bounds
        (srcBuf.dim dim).bounds = .ok (iv, sh₁) →
      ConcStep rtEnv cs
        { (cs.setTask tid
            (.running body (env.set sym (.buf (srcBuf.cropDim dim iv.min iv.max))) (.restoreEnv env :: k)))
          with shared := sh₁ }

  | step_sliceBuffer {cs : ConcState} {tid : TaskId} {env : Env} {k : List KontFrame}
      {sym src : Var} {atCoords : List (Option Expr)} {body : Stmt}
      {srcBuf : BufferVal} {vals : List (Option Int)} {sh₁ : RuntimeState} :
      cs.tasks[tid.id]? = some (.running (.sliceBuffer sym src atCoords body) env k) →
      env.lookupBuf src = some srcBuf →
      evalOptIntExprList rtEnv.exprFns cs.isTaskDone env cs.shared atCoords = .ok (vals, sh₁) →
      ConcStep rtEnv cs
        { (cs.setTask tid
            (.running body (env.set sym (.buf (srcBuf.sliceBuffer vals))) (.restoreEnv env :: k)))
          with shared := sh₁ }

  | step_sliceDim {cs : ConcState} {tid : TaskId} {env : Env} {k : List KontFrame}
      {sym src : Var} {dim : Nat} {atCoord : Expr} {body : Stmt}
      {srcBuf : BufferVal} {atVal : Int} {sh₁ : RuntimeState} :
      cs.tasks[tid.id]? = some (.running (.sliceDim sym src dim atCoord body) env k) →
      env.lookupBuf src = some srcBuf →
      evalIntExpr rtEnv.exprFns cs.isTaskDone env cs.shared atCoord = .ok (atVal, sh₁) →
      ConcStep rtEnv cs
        { (cs.setTask tid
            (.running body (env.set sym (.buf (srcBuf.sliceDim dim atVal))) (.restoreEnv env :: k)))
          with shared := sh₁ }

  | step_transpose {cs : ConcState} {tid : TaskId} {env : Env} {k : List KontFrame}
      {sym src : Var} {dims : List (Option Nat)} {body : Stmt} {srcBuf : BufferVal} :
      cs.tasks[tid.id]? = some (.running (.transpose sym src dims body) env k) →
      env.lookupBuf src = some srcBuf →
      ConcStep rtEnv cs
        (cs.setTask tid
          (.running body (env.set sym (.buf (srcBuf.transpose dims))) (.restoreEnv env :: k)))

  | step_async {cs : ConcState} {tid : TaskId} {env : Env} {k : List KontFrame}
      {sym? : Option Var} {task body : Stmt} :
      cs.tasks[tid.id]? = some (.running (.async sym? task body) env k) →
      ConcStep rtEnv cs (spawnAsyncTask cs tid env k sym? task body)

  | step_check_pass {cs : ConcState} {tid : TaskId} {env : Env} {k : List KontFrame}
      {cond : Expr} {v : RuntimeVal} {sh₁ : RuntimeState} :
      cs.tasks[tid.id]? = some (.running (.check cond) env k) →
      evalExpr rtEnv.exprFns cs.isTaskDone env cs.shared cond = .ok (v, sh₁) →
      v.isTruthy = true →
      ConcStep rtEnv cs { (cs.setTask tid (.returnOk k)) with shared := sh₁ }

  | step_check_fail {cs : ConcState} {tid : TaskId} {env : Env} {k : List KontFrame}
      {cond : Expr} {v : RuntimeVal} {sh₁ : RuntimeState} :
      cs.tasks[tid.id]? = some (.running (.check cond) env k) →
      evalExpr rtEnv.exprFns cs.isTaskDone env cs.shared cond = .ok (v, sh₁) →
      v.isTruthy = false →
      ConcStep rtEnv cs { (cs.setTask tid (.unwindFail 1 k)) with shared := sh₁ }

/-- Multi-step concurrent execution (reflexive-transitive closure via Mathlib's `Relation.ReflTransGen`). -/
abbrev ConcSteps (rtEnv : RuntimeOpEnv) : ConcState → ConcState → Prop :=
  Relation.ReflTransGen (ConcStep rtEnv)

/-- Initial concurrent state for running a `Pipeline` from root task `⟨0⟩`. -/
def initConcPipeline (pipe : Pipeline) (argVals : List Int)
    (inBufs outBufs : List BufferVal) (st₀ : RuntimeState) : ConcState :=
  { tasks := [.running pipe.body (setupPipelineEnv pipe argVals inBufs outBufs) []]
    shared := st₀ }

/-- Top-level concurrent semantics of a `Pipeline`:
    a terminating interleaving reaches a terminal `ConcState` where root task `0` (and all
    spawned child tasks) are `done`, returning `EvalOutcome`. -/
def ConcEvalPipeline (rtEnv : RuntimeOpEnv) (pipe : Pipeline)
    (argVals : List Int) (inBufs outBufs : List BufferVal)
    (st₀ : RuntimeState) (out : EvalOutcome) : Prop :=
  argVals.length = pipe.args.length ∧
  inBufs.length = pipe.inputs.length ∧
  outBufs.length = pipe.outputs.length ∧
  ∃ (csEnd : ConcState) (code : Int),
    ConcSteps rtEnv (initConcPipeline pipe argVals inBufs outBufs st₀) csEnd ∧
    csEnd.tasks[0]? = some (.done code) ∧
    (∀ t ∈ csEnd.tasks, ∃ c, t = .done c) ∧
    out = (if code == 0 then .ok csEnd.shared else .failed code csEnd.shared)

end Slinky
