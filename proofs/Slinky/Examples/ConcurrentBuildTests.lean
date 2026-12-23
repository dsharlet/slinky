/-
End-to-end executable & adversarial concurrent tests for Layer 5 (`buildPipeline`
parallel loop closures, pipelined semaphore scheduling with backpressure row `S`,
ring-buffer fold-factor scaling, serial fallback guards, and `buildPipeline_concSound`).

Includes an executable small-step concurrent interpreter mirroring `ConcStep` that
runs compiled pipelines under multiple adversarial scheduling policies:
- `reverse`: always picks the highest-index runnable worker (maximally out-of-order,
  forcing `semaphore_wait` blocks and backpressure row `S` stalls before earlier workers
  signal!).
- `roundRobin`: rotates runnable worker selection on every step (maximal interleaving).
-/

module

public import Slinky.Builder.Concurrency
public import Slinky.Examples.BuildPipelineTests

@[expose] public section

namespace Slinky.Examples.ConcurrentBuildTests

open Slinky.Builder

/-! ### 1. Executable Adversarial Concurrent Machine (`ConcStep` Simulator) -/

/-- Attempt a single `ConcStep` for task `tid` in `cs`. Returns `none` if `tid` is
    done, blocked (on `joinLoop`, `joinAsync`, `semaphore_wait`, `wait_for`), or stuck. -/
def concStepTask (rtEnv : RuntimeOpEnv) (cs : ConcState) (tid : TaskId) : Option ConcState :=
  match cs.tasks[tid.id]? with
  | none => none
  | some (.done _) => none
  | some (.returnOk []) => some (cs.setTask tid (.done 0))
  | some (.returnOk (.seq [] _ :: k)) => some (cs.setTask tid (.returnOk k))
  | some (.returnOk (.seq (s :: rest) env :: k)) =>
    some (cs.setTask tid (.running s env (.seq rest env :: k)))
  | some (.returnOk (.restoreEnv _ :: k)) => some (cs.setTask tid (.returnOk k))
  | some (.returnOk (.freeOnExit id _ :: k)) =>
    some ((cs.setTask tid (.returnOk k)).freeOnShared id)
  | some (.returnOk (.loopNext _ [] _ _ :: k)) => some (cs.setTask tid (.returnOk k))
  | some (.returnOk (.loopNext sym (i :: rest) body saved :: k)) =>
    some (cs.setTask tid (.running body (saved.set sym (.int i)) (.loopNext sym rest body saved :: k)))
  | some (.returnOk (.joinLoop ch _ :: k)) =>
    if cs.allDone ch then
      let fc := cs.firstFailureCode ch
      some (cs.setTask tid (if fc == 0 then .returnOk k else .unwindFail fc k))
    else none
  | some (.returnOk (.joinAsync ch _ :: k)) =>
    match cs.taskReturnCode? ch with
    | some c => some (cs.setTask tid (if c == 0 then .returnOk k else .unwindFail c k))
    | none => none
  | some (.unwindFail code []) => some (cs.setTask tid (.done code))
  | some (.unwindFail code (.seq _ _ :: k))
  | some (.unwindFail code (.restoreEnv _ :: k))
  | some (.unwindFail code (.loopNext _ _ _ _ :: k)) =>
    some (cs.setTask tid (.unwindFail code k))
  | some (.unwindFail code (.freeOnExit id _ :: k)) =>
    some ((cs.setTask tid (.unwindFail code k)).freeOnShared id)
  | some (.unwindFail code (.joinLoop ch _ :: k)) =>
    if cs.allDone ch then some (cs.setTask tid (.unwindFail code k)) else none
  | some (.unwindFail code (.joinAsync ch _ :: k)) =>
    match cs.taskReturnCode? ch with
    | some c => some (cs.setTask tid (.unwindFail (if c != 0 then c else code) k))
    | none => none
  | some (.running .nop _ k) => some (cs.setTask tid (.returnOk k))
  | some (.running (.block ss) env k) => some (cs.setTask tid (.returnOk (.seq ss env :: k)))
  | some (.running (.callStmt opId inSyms outSyms scExprs _) env k) =>
    match lookupBuffers env inSyms, lookupBuffers env outSyms,
          evalIntExprList rtEnv.exprFns cs.isTaskDone env cs.shared scExprs,
          rtEnv.ops opId with
    | .ok inBufs, .ok outBufs, .ok (scalars, sh₁), some cb =>
      match cb inBufs outBufs scalars sh₁.heap with
      | .ok h' => some { (cs.setTask tid (.returnOk k)) with shared := { sh₁ with heap := h' } }
      | .error c => if c != 0 then some { (cs.setTask tid (.unwindFail c k)) with shared := sh₁ } else none
    | _, _, _, _ => none
  | some (.running (.copyStmt _ src srcX dst dstX pad?) env k) =>
    match env.lookupBuf src, env.lookupBuf dst with
    | some srcBuf, some dstBuf =>
      let padRes : Option (Option BufferVal) :=
        match pad? with
        | none => some none
        | some pv => (env.lookupBuf pv).map some
      match padRes with
      | some padBuf? =>
        match execCopyStmt rtEnv.exprFns cs.isTaskDone env cs.shared srcBuf srcX dstBuf dstX padBuf? with
        | .ok sh' => some { (cs.setTask tid (.returnOk k)) with shared := sh' }
        | .error _ => none
      | none => none
    | _, _ => none
  | some (.running (.letStmt lets body isCl _ _) env k) =>
    match evalLetExprBindings rtEnv.exprFns cs.isTaskDone env cs.shared lets with
    | .ok (env₁, sh₁) =>
      some { (cs.setTask tid (.running body (applyLetEnv lets env₁ isCl) (.restoreEnv env :: k)))
             with shared := sh₁ }
    | .error _ => none
  | some (.running (.loop sym mwE bounds stepE? body) env k) =>
    match evalIntExpr rtEnv.exprFns cs.isTaskDone env cs.shared mwE with
    | .ok (mw, sh₁) =>
      match evalIntervalExpr rtEnv.exprFns cs.isTaskDone env sh₁ bounds with
      | .ok (iv, sh₂) =>
        match evalOptIntExpr rtEnv.exprFns cs.isTaskDone env sh₂ stepE? 1 with
        | .ok (step, sh₃) =>
          match loopIters iv step with
          | some iters =>
            if mw > 1 && iters.length > 1 then
              some (spawnParallelLoop cs sh₃ tid env k sym body iters)
            else
              some { (cs.setTask tid (.returnOk (.loopNext sym iters body env :: k))) with shared := sh₃ }
          | none => none
        | .error _ => none
      | .error _ => none
    | .error _ => none
  | some (.running (.allocate sym storage esE dims body) env k) =>
    match evalIntExpr rtEnv.exprFns cs.isTaskDone env cs.shared esE with
    | .ok (es, sh₁) =>
      match evalDimExprs rtEnv.exprFns cs.isTaskDone env sh₁ dims 1 DimVal.unfolded with
      | .ok (rawDims, sh₂) =>
        let cleanDims := dropTrailingBroadcasts rawDims
        if es ≥ 0 && cleanDims.all (fun d => d.allocExtent ≥ 0) then
          let (id, buf, hAlloc) := sh₂.heap.alloc cleanDims es storage
          some { (cs.setTask tid (.running body (env.set sym (.buf buf)) (.freeOnExit id env :: k)))
                 with shared := { sh₂ with heap := hAlloc } }
        else
          some { (cs.setTask tid (.unwindFail (-1) k)) with shared := sh₂ }
      | .error _ => none
    | .error _ => none
  | some (.running (.makeBuffer sym baseE? esE? dims body) env k) =>
    match evalOptIntExpr rtEnv.exprFns cs.isTaskDone env cs.shared esE? 0 with
    | .ok (es, sh₁) =>
      let baseRes : Option (Option RuntimeVal × RuntimeState) :=
        match baseE? with
        | none => some (none, sh₁)
        | some be =>
          match evalExpr rtEnv.exprFns cs.isTaskDone env sh₁ be with
          | .ok (bv, sh₂) => some (some bv, sh₂)
          | .error _ => none
      match baseRes with
      | some (baseVal?, sh₂) =>
        match evalDimExprs rtEnv.exprFns cs.isTaskDone env sh₂ dims 1 DimVal.unfolded with
        | .ok (rawDims, sh₃) =>
          match buildMakeBufferVal baseVal? es rawDims with
          | .ok buf =>
            if buf.validate then
              some { (cs.setTask tid (.running body (env.set sym (.buf buf)) (.restoreEnv env :: k)))
                     with shared := sh₃ }
            else
              some { (cs.setTask tid (.unwindFail (-1) k)) with shared := sh₃ }
          | .error _ => none
        | .error _ => none
      | none => none
    | .error _ => none
  | some (.running (.cloneBuffer sym src body) env k) =>
    (env.lookupBuf src).map fun b =>
      cs.setTask tid (.running body (env.set sym (.buf b.clone)) (.restoreEnv env :: k))
  | some (.running (.cropBuffer sym src bounds body) env k) =>
    match env.lookupBuf src, evalOptIntervalList rtEnv.exprFns cs.isTaskDone env cs.shared bounds with
    | some b, .ok (bs, sh₁) =>
      some { (cs.setTask tid (.running body (env.set sym (.buf (b.cropBuffer bs))) (.restoreEnv env :: k)))
             with shared := sh₁ }
    | _, _ => none
  | some (.running (.cropDim sym src dim bounds body) env k) =>
    match env.lookupBuf src with
    | some b =>
      match evalIntervalExprWithDefault rtEnv.exprFns cs.isTaskDone env cs.shared bounds (b.dim dim).bounds with
      | .ok (iv, sh₁) =>
        some { (cs.setTask tid (.running body (env.set sym (.buf (b.cropDim dim iv.min iv.max))) (.restoreEnv env :: k)))
               with shared := sh₁ }
      | .error _ => none
    | none => none
  | some (.running (.sliceBuffer sym src coords body) env k) =>
    match env.lookupBuf src, evalOptIntExprList rtEnv.exprFns cs.isTaskDone env cs.shared coords with
    | some b, .ok (vs, sh₁) =>
      some { (cs.setTask tid (.running body (env.set sym (.buf (b.sliceBuffer vs))) (.restoreEnv env :: k)))
             with shared := sh₁ }
    | _, _ => none
  | some (.running (.sliceDim sym src dim atE body) env k) =>
    match env.lookupBuf src, evalIntExpr rtEnv.exprFns cs.isTaskDone env cs.shared atE with
    | some b, .ok (v, sh₁) =>
      some { (cs.setTask tid (.running body (env.set sym (.buf (b.sliceDim dim v))) (.restoreEnv env :: k)))
             with shared := sh₁ }
    | _, _ => none
  | some (.running (.transpose sym src dims body) env k) =>
    (env.lookupBuf src).map fun b =>
      cs.setTask tid (.running body (env.set sym (.buf (b.transpose dims))) (.restoreEnv env :: k))
  | some (.running (.async sym? task body) env k) =>
    some (spawnAsyncTask cs tid env k sym? task body)
  | some (.running (.check cond) env k) =>
    match evalExpr rtEnv.exprFns cs.isTaskDone env cs.shared cond with
    | .ok (v, sh₁) =>
      if v.isTruthy then some { (cs.setTask tid (.returnOk k)) with shared := sh₁ }
      else some { (cs.setTask tid (.unwindFail 1 k)) with shared := sh₁ }
    | .error _ => none

inductive ConcSchedule where
  /-- Always pick the highest-index runnable task (maximal out-of-order / reverse-worker stress). -/
  | reverse
  /-- Rotate starting task index by 1 on every step (maximal interleaving across workers). -/
  | roundRobin

/-- Run the concurrent machine under `sched` for up to `fuel` steps, returning `(finalState, maxTasks)`. -/
def execConcLoop (rtEnv : RuntimeOpEnv) (sched : ConcSchedule) :
    Nat → Nat → Nat → ConcState → Option (ConcState × Nat)
  | 0, _, _, _ => none
  | fuel + 1, cursor, maxTasks, cs =>
    let maxT := max maxTasks cs.tasks.length
    if cs.tasks.all (fun t => match t with | .done 0 => true | _ => false) then
      some (cs, maxT)
    else
      let n := cs.tasks.length
      let order : List Nat :=
        match sched with
        | .reverse => (List.range n).reverse
        | .roundRobin => (List.range n).map fun k => (cursor + k) % n
      let picked := order.findSome? fun i =>
        (concStepTask rtEnv cs ⟨i⟩).map fun cs' => (i, cs')
      match picked with
      | some (i, cs') => execConcLoop rtEnv sched fuel (i + 1) maxT cs'
      | none => none

/-- Verify a compiled pipeline under BOTH sequential execution and adversarial concurrent
    scheduling (`reverse` and `roundRobin`), confirming parallel worker spawning when `expectPar`
    is true and cell-by-cell agreement with `evalFuncGraphOrdered`. -/
def checkCompiledConcAndSeq (opEnv : OpEnv) (rtEnv : RuntimeOpEnv)
    (spec : PipelineSpec) (argVals : List Int)
    (inBufs outBufs : List BufferVal) (h₀ : Heap)
    (expectPar : Bool) (fuel : Nat := 12000) : Bool :=
  match buildPipeline spec,
        evalFuncGraphOrdered opEnv spec argVals inBufs (inBufs.map (readMathBuf h₀)) outBufs with
  | .ok pipe, .ok expectedOuts =>
    let seqOk := BuildPipelineTests.checkCompiledMatchesFunctional opEnv rtEnv spec argVals inBufs outBufs h₀ 2000
    let checkSched (sched : ConcSchedule) : Bool :=
      match execConcLoop rtEnv sched fuel 0 1 (initConcPipeline pipe argVals inBufs outBufs (RuntimeState.ofHeap h₀)) with
      | some (csEnd, maxT) =>
        let spawnedOk := if expectPar then maxT > 1 else maxT == 1
        let cellsOk :=
          expectedOuts.length == outBufs.length &&
          (outBufs.zip expectedOuts).all fun (ob, expMB) =>
            (Box.allCoords ob.domain).all fun c =>
              let got := csEnd.shared.heap.readBuf ob c
              got.isSome && got == expMB.data c
        spawnedOk && cellsOk
      | none => false
    seqOk && checkSched .reverse && checkSched .roundRobin
  | _, _ => false

/-! ### 2. AST Inspection Helpers for Parallel Closures & Semaphores -/

def isConstInt (n : Int) : Expr → Bool
  | .const c => c == n
  | _ => false

partial def hasParLoopWithClosure : Stmt → Bool
  | .loop _ mw _ _ body =>
    let isPar := !isConstInt 1 mw
    let isCl := match body with | .letStmt _ _ true _ _ => true | _ => false
    (isPar && isCl) || hasParLoopWithClosure body
  | .block ss => ss.any hasParLoopWithClosure
  | .letStmt _ b _ _ _ | .allocate _ _ _ _ b | .makeBuffer _ _ _ _ b
  | .cloneBuffer _ _ b | .cropBuffer _ _ _ b | .cropDim _ _ _ _ b
  | .sliceBuffer _ _ _ b | .sliceDim _ _ _ _ b | .transpose _ _ _ b =>
    hasParLoopWithClosure b
  | .async _ t b => hasParLoopWithClosure t || hasParLoopWithClosure b
  | _ => false

partial def exprHasIntrinsic (ik : Intrinsic) : Expr → Bool
  | .intrinsic k args => k == ik || args.any fun o => match o with | some e => exprHasIntrinsic ik e | none => false
  | .call _ args => args.any (exprHasIntrinsic ik)
  | .binOp _ a b => exprHasIntrinsic ik a || exprHasIntrinsic ik b
  | .not a => exprHasIntrinsic ik a
  | .select c t f => exprHasIntrinsic ik c || exprHasIntrinsic ik t || exprHasIntrinsic ik f
  | .letE lets body => lets.any (fun p => exprHasIntrinsic ik p.2) || exprHasIntrinsic ik body
  | _ => false

partial def stmtHasIntrinsic (ik : Intrinsic) : Stmt → Bool
  | .check c => exprHasIntrinsic ik c
  | .block ss => ss.any (stmtHasIntrinsic ik)
  | .letStmt _ b _ _ _ | .loop _ _ _ _ b | .allocate _ _ _ _ b | .makeBuffer _ _ _ _ b
  | .cloneBuffer _ _ b | .cropBuffer _ _ _ b | .cropDim _ _ _ _ b
  | .sliceBuffer _ _ _ b | .sliceDim _ _ _ _ b | .transpose _ _ _ b =>
    stmtHasIntrinsic ik b
  | .async _ t b => stmtHasIntrinsic ik t || stmtHasIntrinsic ik b
  | _ => false

/-! ### 3. Test 1: Data-Parallel Loop + Closure Wrapping (Reverse & Round-Robin Execution) -/

def runDataParallelBuildTest : Bool :=
  let vIn  : Var := ⟨0⟩
  let vTmp : Var := ⟨1⟩
  let vOut : Var := ⟨2⟩
  let vX   : Var := ⟨3⟩
  let fMul : Func :=
    { id := ⟨0⟩
      kind := .call Elementwise.opMul2 [] { name := "mul2" }
      inputs := [{ buffer := vIn, bounds := [IntervalExpr.point (.var vX)] }]
      outputs := [{ buffer := vTmp, dims := [vX] }] }
  let fAdd : Func :=
    { id := ⟨1⟩
      kind := .call Elementwise.opAdd1 [] { name := "add1" }
      inputs := [{ buffer := vTmp, bounds := [IntervalExpr.point (.var vX)] }]
      outputs := [{ buffer := vOut, dims := [vX] }] }
  let (lx, nest) := (LoopNest.mk [] [] []).addLoop LoopNest.root [⟨vOut, vX⟩] (.const 4) (.const 4)
  let nest := (nest.place ⟨0⟩ lx).place ⟨1⟩ lx
  let nest := nest.store vTmp lx
  let spec : PipelineSpec :=
    { inputs := [vIn], outputs := [vOut]
      buffers := [BufferExpr.make vIn 1 (.const 4), BufferExpr.make vTmp 1 (.const 4),
                  BufferExpr.make vOut 1 (.const 4)]
      funcs := [fMul, fAdd]
      loops := nest }
  match resolveSchedule spec >>= analyzePipeline spec >>= slideAndFold, buildPipeline spec with
  | .ok fp, .ok pipe =>
    let concOk :=
      match fp.findScopeConc? lx with
      | some sci => sci.dataParallel && sci.syncStages == 0 && isConstInt 4 sci.effectiveMaxWorkers
      | none => false
    let astOk := hasParLoopWithClosure pipe.body && !stmtHasIntrinsic .semaphoreWait pipe.body
    let dim16 : DimVal := ⟨0, 15, 4, DimVal.unfolded⟩
    let (_, inBuf, h1) := Heap.empty.allocInit [dim16] 4 (fun c => some (c.getD 0 0 * 3 + 5))
    let (_, outBuf, h2) := h1.alloc [dim16] 4
    concOk && astOk &&
      checkCompiledConcAndSeq Elementwise.testOpEnv Elementwise.testRtEnv spec [] [inBuf] [outBuf] h2 true
  | _, _ => false

/-! ### 4. Test 2: Pipelined Stencil (Semaphore Sync + Backpressure Row `S` + Scaled Fold Factor) -/

def runPipelinedStencilBuildTest : Bool :=
  let vIn  : Var := ⟨0⟩
  let vTmp : Var := ⟨1⟩
  let vOut : Var := ⟨2⟩
  let vX   : Var := ⟨3⟩
  let vY   : Var := ⟨4⟩
  let fProd : Func :=
    { id := ⟨0⟩
      kind := .call StencilFold.opAdd1 [] { name := "add1_2d" }
      inputs := [{ buffer := vIn, bounds := [IntervalExpr.point (.var vX), IntervalExpr.point (.var vY)] }]
      outputs := [{ buffer := vTmp, dims := [vX, vY] }] }
  let fSten : Func :=
    { id := ⟨1⟩
      kind := .call StencilFold.opSum3x3 [] { name := "stencil3x3" }
      inputs := [{ buffer := vTmp
                   bounds := [ IntervalExpr.bounds (.sub (.var vX) (.const 1)) (.add (.var vX) (.const 1)),
                               IntervalExpr.bounds (.sub (.var vY) (.const 1)) (.add (.var vY) (.const 1)) ] }]
      outputs := [{ buffer := vOut, dims := [vX, vY] }] }
  -- Parallel `ly` (`maxWorkers = 4`, `step = 1`) with `tmp` stored at root:
  -- requires pipelined synchronization (`syncStages = 2`, backpressure row `S = 2`,
  -- scaled ring-buffer fold factor `3 + (2 - 1) * 1 = 4`).
  let (ly, nest) := (LoopNest.mk [] [] []).addLoop LoopNest.root [⟨vOut, vY⟩] (.const 1) (.const 4)
  let nest := ((nest.place ⟨0⟩ ly).place ⟨1⟩ ly).store vTmp LoopNest.root
  let spec : PipelineSpec :=
    { inputs := [vIn], outputs := [vOut]
      buffers := [BufferExpr.make vIn 2 (.const 2), BufferExpr.make vTmp 2 (.const 2),
                  BufferExpr.make vOut 2 (.const 2)]
      funcs := [fProd, fSten]
      loops := nest }
  match resolveSchedule spec >>= analyzePipeline spec >>= slideAndFold, buildPipeline spec with
  | .ok fp, .ok pipe =>
    let concOk :=
      match fp.findScopeConc? ly with
      | some sci =>
        !sci.dataParallel && sci.syncStages == 2 &&
        isConstInt 2 sci.effectiveMaxWorkers && sci.semSym?.isSome
      | none => false
    let foldOk :=
      match fp.dimFoldAt vTmp 1 with
      | some fi => fi.factor ≥ 4
      | none => false
    let astOk :=
      hasParLoopWithClosure pipe.body &&
      stmtHasIntrinsic .semaphoreInit pipe.body &&
      stmtHasIntrinsic .semaphoreWait pipe.body &&
      stmtHasIntrinsic .semaphoreSignal pipe.body
    let (_, inBuf, h1) := Heap.empty.allocInit
      [⟨-1, 4, 2, DimVal.unfolded⟩, ⟨-1, 6, 12, DimVal.unfolded⟩] 2
      (fun c => some (c.getD 0 0 + 10 * c.getD 1 0 + 7))
    let (_, outBuf, h2) := h1.alloc
      [⟨0, 3, 2, DimVal.unfolded⟩, ⟨0, 5, 8, DimVal.unfolded⟩] 2
    concOk && foldOk && astOk &&
      checkCompiledConcAndSeq StencilFold.stencilOpEnv StencilFold.stencilRtEnv spec [] [inBuf] [outBuf] h2 true 30000
  | _, _ => false

/-! ### 5. Test 3: Serial Fallback on Non-Disjoint Outer Scratch & Racy Alias Guard -/

/-- When a loop with `maxWorkers = 4` writes overlapping cells into an outer-stored buffer
    within a single stage (so neither disjoint data-parallelism nor sliding-window pipelining
    is sound), Stage 3a must demote `effectiveMaxWorkers` to `.const 1` (serial fallback). -/
def runSerialFallbackOuterScratchTest : Bool :=
  let vIn  : Var := ⟨0⟩
  let vTmp : Var := ⟨1⟩
  let vOut : Var := ⟨2⟩
  let vX   : Var := ⟨3⟩
  let fProd : Func :=
    { id := ⟨0⟩
      kind := .call Elementwise.opMul2 [] { name := "mul2" }
      inputs := [{ buffer := vIn, bounds := [IntervalExpr.point (.var vX)] }]
      outputs := [{ buffer := vTmp, dims := [vX] }] }
  let fCons : Func :=
    { id := ⟨1⟩
      kind := .call BuildPipelineTests.opReadAt3 [] { name := "readAt3" }
      inputs := [{ buffer := vTmp, bounds := [IntervalExpr.point (.const 3)] }]
      outputs := [{ buffer := vOut, dims := [vX] }] }
  -- `vTmp` is stored at root; every iteration of `lx` reads constant coordinate `[3]`
  -- (not a monotonic sliding window in `lx`), so `lx` cannot run data-parallel or pipelined!
  let (lx, nest) := (LoopNest.mk [] [] []).addLoop LoopNest.root [⟨vOut, vX⟩] (.const 2) (.const 4)
  let nest := ((nest.place ⟨0⟩ lx).place ⟨1⟩ lx).store vTmp LoopNest.root
  let spec : PipelineSpec :=
    { inputs := [vIn], outputs := [vOut]
      buffers := [BufferExpr.make vIn 1 (.const 4), BufferExpr.make vTmp 1 (.const 4),
                  BufferExpr.make vOut 1 (.const 4)]
      funcs := [fProd, fCons]
      loops := nest }
  let opEnv : OpEnv :=
    { ops := fun id =>
        if id == Elementwise.opMul2 then some (Elementwise.unaryOpSpec (· * 2))
        else if id == BuildPipelineTests.opReadAt3 then some BuildPipelineTests.readAt3Spec
        else none }
  let rtEnv : RuntimeOpEnv :=
    { ops := fun id =>
        if id == Elementwise.opMul2 then some (Elementwise.unaryRuntimeCb (· * 2))
        else if id == BuildPipelineTests.opReadAt3 then some BuildPipelineTests.readAt3Cb
        else none }
  match resolveSchedule spec >>= analyzePipeline spec >>= slideAndFold, buildPipeline spec with
  | .ok fp, .ok pipe =>
    let demotedOk :=
      match fp.findScopeConc? lx with
      | some sci => isConstInt 1 sci.effectiveMaxWorkers && !sci.dataParallel && sci.syncStages == 0
      | none => false
    let astOk := !hasParLoopWithClosure pipe.body
    let (_, inBuf, h1) := Heap.empty.allocInit [⟨0, 7, 4, DimVal.unfolded⟩] 4 (fun c => some (c.getD 0 0 + 1))
    let (_, outBuf, h2) := h1.alloc [⟨0, 7, 4, DimVal.unfolded⟩] 4
    demotedOk && astOk && checkCompiledConcAndSeq opEnv rtEnv spec [] [inBuf] [outBuf] h2 false
  | _, _ => false

/-- Parallel loop with a copy edge from an internal producer into the external output:
    verifies Stage 3b copy aliasing under parallel loops + adversarial out-of-order execution. -/
def runParallelAliasedCopyTest : Bool :=
  let vIn  : Var := ⟨0⟩
  let vTmp : Var := ⟨1⟩
  let vOut : Var := ⟨2⟩
  let vX   : Var := ⟨3⟩
  let fProd : Func :=
    { id := ⟨0⟩
      kind := .call Elementwise.opMul2 [] { name := "mul2" }
      inputs := [{ buffer := vIn, bounds := [IntervalExpr.point (.var vX)] }]
      outputs := [{ buffer := vTmp, dims := [vX] }] }
  let fCopy : Func :=
    Func.makeCopy ⟨1⟩ { buffer := vTmp, bounds := [IntervalExpr.point (.var vX)] } { buffer := vOut, dims := [vX] }
  let (lx, nest) := (LoopNest.mk [] [] []).addLoop LoopNest.root [⟨vOut, vX⟩] (.const 3) (.const 4)
  let nest := ((nest.place ⟨0⟩ lx).place ⟨1⟩ lx).store vTmp lx
  let spec : PipelineSpec :=
    { inputs := [vIn], outputs := [vOut]
      buffers := [BufferExpr.make vIn 1 (.const 4), BufferExpr.make vTmp 1 (.const 4),
                  BufferExpr.make vOut 1 (.const 4)]
      funcs := [fProd, fCopy]
      loops := nest }
  match buildPipeline spec with
  | .ok pipe =>
    let astOk := hasParLoopWithClosure pipe.body
    let (_, inBuf, h1) := Heap.empty.allocInit [⟨0, 11, 4, DimVal.unfolded⟩] 4 (fun c => some (c.getD 0 0 + 10))
    let (_, outBuf, h2) := h1.alloc [⟨0, 11, 4, DimVal.unfolded⟩] 4
    astOk && checkCompiledConcAndSeq Elementwise.testOpEnv Elementwise.testRtEnv spec [] [inBuf] [outBuf] h2 true
  | .error _ => false

/-! ### 6. Type-Level Witness of `buildPipeline_concSound` Against Layer 1 Contract -/

/-- Direct witness confirming `Slinky.Builder.buildPipeline_concSound` inhabits Layer 1's
    untouched `Slinky.BuildPipelineConcSound` contract. -/
theorem buildPipeline_concSound_witness :
    Slinky.BuildPipelineConcSound Slinky.Builder.buildPipeline :=
  Slinky.Builder.buildPipeline_concSound

end Slinky.Examples.ConcurrentBuildTests
