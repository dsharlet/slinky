/-
Worked Example 4: Concurrent Execution (`ConcStep` / `ConcEvalPipeline`).

Mechanized zero-`sorry` derivations exercising Slinky's concurrency primitives:
1. `parallel_loop_out_of_order_trace`: A 2-iteration parallel loop (`maxWorkers = 4`)
   with a `let_stmt` closure (`isClosure = true`) writing disjoint cells `[0]` and `[1]`
   of an output buffer, executed out-of-order (worker 1 completes before worker 0).
2. `async_semaphore_handoff_trace`: An `async` producer task that writes a value to a
   shared buffer and calls `semaphore_signal(sem, 1)`, synchronized with the parent consumer
   calling `semaphore_wait(sem, 1)`, copying the produced value to `out`, and calling `wait_for`.
-/

module

public import Slinky.Correctness

@[expose] public section

namespace Slinky.Examples.Concurrent

def vOut  : Var := ⟨0⟩
def vTmp  : Var := ⟨1⟩
def vSem  : Var := ⟨2⟩
def vTask : Var := ⟨3⟩
def vI    : Var := ⟨4⟩

def opWriteConst : OpId := ⟨20⟩
def opCopy0      : OpId := ⟨21⟩

/-- Callback that writes `scalars[0]` to cell `[scalars[1]]` of `outBufs[0]`. -/
def writeAtCb : RuntimeCallback :=
  fun _ outBufs scalars h =>
    match outBufs, scalars with
    | [dst], [val, idx] =>
      match h.writeBuf dst [idx] val with
      | some h' => .ok h'
      | none => .error 1
    | _, _ => .error 1

/-- Callback that copies cell `[0]` from `inBufs[0]` to cell `[0]` of `outBufs[0]`. -/
def copyCell0Cb : RuntimeCallback :=
  fun inBufs outBufs _ h =>
    match inBufs, outBufs with
    | [src], [dst] =>
      match h.readBuf src [0] with
      | some v =>
        match h.writeBuf dst [0] v with
        | some h' => .ok h'
        | none => .error 1
      | none => .error 1
    | _, _ => .error 1

def concRtEnv : RuntimeOpEnv :=
  { ops := fun id =>
      if id == opWriteConst then some writeAtCb
      else if id == opCopy0 then some copyCell0Cb
      else none }

private theorem step_of_eq {rtEnv : RuntimeOpEnv} {cs₁ cs₂ cs₂' : ConcState}
    (h : ConcStep rtEnv cs₁ cs₂) (heq : cs₂ = cs₂') : ConcStep rtEnv cs₁ cs₂' :=
  heq ▸ h

/-! ### 1. Parallel Loop with Closure Executed Out-of-Order -/

/-- Parallel loop over `i ∈ [0, 1]` with `maxWorkers = 4` and a closure `let_stmt` capturing
    `vOut` and `vI`, writing `(i + 1) * 10` to `out[i]`. -/
def parallelLoopPipeline : Pipeline :=
  let closureBody : Stmt :=
    .letStmt [(vOut, .var vOut), (vI, .var vI)]
      (.callStmt opWriteConst [] [vOut] [.mul (.add (.var vI) (.const 1)) (.const 10), .var vI])
      true false none
  { inputs := [], outputs := [vOut]
    body := .loop vI (.const 4) (IntervalExpr.bounds (.const 0) (.const 1)) (some (.const 1))
      closureBody }

/-- Mechanized concurrent derivation showing that running worker 1 BEFORE worker 0 in
    `parallelLoopPipeline` terminates cleanly with `out[0] = 10` and `out[1] = 20`. -/
theorem parallel_loop_out_of_order_trace :
    let (_, outBuf, h0) := Heap.empty.alloc [⟨0, 1, 4, DimVal.unfolded⟩] 4
    ∃ stEnd : RuntimeState,
      ConcEvalPipeline concRtEnv parallelLoopPipeline [] [] [outBuf]
        (RuntimeState.ofHeap h0) (.ok stEnd) ∧
      stEnd.heap.readBuf outBuf [0] = some 10 ∧
      stEnd.heap.readBuf outBuf [1] = some 20 := by
  dsimp only
  set allocRes := Heap.empty.alloc [⟨0, 1, 4, DimVal.unfolded⟩] 4
  set outBuf := allocRes.2.1
  set h0 := allocRes.2.2
  set st0 := RuntimeState.ofHeap h0
  set env0 := setupPipelineEnv parallelLoopPipeline [] [] [outBuf]
  set workerStmt : Stmt :=
    .callStmt opWriteConst [] [vOut] [.mul (.add (.var vI) (.const 1)) (.const 10), .var vI]
  set workerEnv0 : Env := (env0.restrict [vOut]).set vI (.int 0)
  set workerEnv1 : Env := (env0.restrict [vOut]).set vI (.int 1)
  set kJoin : List KontFrame := [.joinLoop [⟨1⟩, ⟨2⟩] env0]
  set cs0 := initConcPipeline parallelLoopPipeline [] [] [outBuf] st0
  -- Flat states avoid deeply nested `List.set` chains during kernel reduction.
  set cs1 : ConcState :=
    { tasks := [.returnOk kJoin, .running workerStmt workerEnv0 [], .running workerStmt workerEnv1 []]
      shared := st0 }
  -- Step 1: Root task 0 spawns parallel workers 1 (i = 0) and 2 (i = 1).
  have hS1 : ConcStep concRtEnv cs0 cs1 := by
    apply step_of_eq
    · apply ConcStep.step_loop_parallel (tid := ⟨0⟩) (mw := 4) (step := 1) (iv := ⟨0, 1⟩)
        (iters := [0, 1]) (sh₁ := st0) (sh₂ := st0) (sh₃ := st0)
      · rfl
      · simp [cs0, initConcPipeline, evalIntExpr, evalExpr, bind, Except.bind]
      · simp [IntervalExpr.bounds, evalIntervalExpr, evalIntExpr, evalExpr, bind, Except.bind]
      · simp [evalOptIntExpr, evalIntExpr, evalExpr, bind, Except.bind]
      · decide
      · omega
      · simp
    · rfl
  -- Step 2 (OUT OF ORDER!): Worker 2 (`i = 1`) executes `callStmt` FIRST, writing `20` to `out[1]`.
  set h1 : Heap := (h0.writeBuf outBuf [1] 20).getD h0
  have hw1 : writeAtCb [] [outBuf] [20, 1] h0 = .ok h1 := by rfl
  set st1 : RuntimeState := { st0 with heap := h1 }
  set cs2 : ConcState :=
    { tasks := [.returnOk kJoin, .running workerStmt workerEnv0 [], .returnOk []]
      shared := st1 }
  have hS2 : ConcStep concRtEnv cs1 cs2 := by
    refine step_of_eq ?_ rfl
    apply ConcStep.step_call_ok (tid := ⟨2⟩) (inBufs := []) (outBufs := [outBuf])
      (scalars := [20, 1]) (sh₁ := st0) (cb := writeAtCb) (h' := h1)
    · rfl
    · simp [lookupBuffers, pure, Except.pure]
    · simp [lookupBuffers, workerEnv1, env0, Env.lookupBuf, Env.set, Env.restrict,
        setupPipelineEnv, parallelLoopPipeline, RuntimeVal.asBuf?, vOut, vI,
        bind, pure, Except.bind, Except.pure]
    · simp [cs1, evalIntExprList, evalExpr, evalBinOp, evalIntBinOp, Expr.mul, Expr.add,
        workerEnv1, Env.set, vI, bind, Except.bind]
    · simp [concRtEnv]
    · exact hw1
  -- Step 3: Worker 2 transitions to `done 0`.
  set cs3 : ConcState :=
    { tasks := [.returnOk kJoin, .running workerStmt workerEnv0 [], .done 0]
      shared := st1 }
  have hS3 : ConcStep concRtEnv cs2 cs3 :=
    step_of_eq (ConcStep.ret_done (tid := ⟨2⟩) rfl) rfl
  -- Step 4: Worker 1 (`i = 0`) executes `callStmt` SECOND, writing `10` to `out[0]`.
  set h2 : Heap := (h1.writeBuf outBuf [0] 10).getD h1
  have hw2 : writeAtCb [] [outBuf] [10, 0] h1 = .ok h2 := by rfl
  set st2 : RuntimeState := { st0 with heap := h2 }
  set cs4 : ConcState :=
    { tasks := [.returnOk kJoin, .returnOk [], .done 0]
      shared := st2 }
  have hS4 : ConcStep concRtEnv cs3 cs4 := by
    refine step_of_eq ?_ rfl
    apply ConcStep.step_call_ok (tid := ⟨1⟩) (inBufs := []) (outBufs := [outBuf])
      (scalars := [10, 0]) (sh₁ := st1) (cb := writeAtCb) (h' := h2)
    · rfl
    · simp [lookupBuffers, pure, Except.pure]
    · simp [lookupBuffers, workerEnv0, env0, Env.lookupBuf, Env.set, Env.restrict,
        setupPipelineEnv, parallelLoopPipeline, RuntimeVal.asBuf?, vOut, vI,
        bind, pure, Except.bind, Except.pure]
    · simp [cs3, evalIntExprList, evalExpr, evalBinOp, evalIntBinOp, Expr.mul, Expr.add,
        workerEnv0, Env.set, vI, bind, Except.bind]
    · simp [concRtEnv]
    · exact hw2
  -- Step 5: Worker 1 transitions to `done 0`.
  set cs5 : ConcState :=
    { tasks := [.returnOk kJoin, .done 0, .done 0]
      shared := st2 }
  have hS5 : ConcStep concRtEnv cs4 cs5 :=
    step_of_eq (ConcStep.ret_done (tid := ⟨1⟩) rfl) rfl
  -- Step 6: Root task 0 joins `[⟨1⟩, ⟨2⟩]`.
  set cs6 : ConcState :=
    { tasks := [.returnOk [], .done 0, .done 0]
      shared := st2 }
  have hS6 : ConcStep concRtEnv cs5 cs6 :=
    step_of_eq (ConcStep.ret_joinLoop (tid := ⟨0⟩) rfl rfl) rfl
  -- Step 7: Root task 0 finishes with `done 0`.
  set cs7 : ConcState :=
    { tasks := [.done 0, .done 0, .done 0]
      shared := st2 }
  have hS7 : ConcStep concRtEnv cs6 cs7 :=
    step_of_eq (ConcStep.ret_done (tid := ⟨0⟩) rfl) rfl
  -- Chain all 7 steps into `ConcSteps`.
  have hTrace : ConcSteps concRtEnv cs0 cs7 :=
    Relation.ReflTransGen.head hS1 <|
    Relation.ReflTransGen.head hS2 <|
    Relation.ReflTransGen.head hS3 <|
    Relation.ReflTransGen.head hS4 <|
    Relation.ReflTransGen.head hS5 <|
    Relation.ReflTransGen.head hS6 <|
    Relation.ReflTransGen.single hS7
  refine ⟨st2, ⟨rfl, rfl, rfl, cs7, 0, hTrace, rfl, ?_, rfl⟩, rfl, rfl⟩
  intro t ht
  simp only [cs7, List.mem_cons, List.not_mem_nil, or_false] at ht
  rcases ht with rfl | rfl | rfl <;> exact ⟨0, rfl⟩

/-! ### 2. `async` + Counting Semaphores (`semaphore_init`, `signal`, `wait`) + `wait_for` -/

/-- Producer-consumer pipeline using `async`, counting semaphores, and `wait_for`:
    1. Allocates shared 1-element `tmp` and 1-element `sem` buffers.
    2. Initializes `sem[0]` to `0` via `check(semaphore_init(buffer_at(sem, 0), 0))`.
    3. Spawns `async` producer writing `42` into `tmp[0]` and signaling `sem[0]`.
    4. Parent waits on `sem[0]` (`semaphore_wait`), copies `tmp[0]` to `out[0]`,
       and explicitly calls `wait_for(task)`. -/
def asyncSemPipeline : Pipeline :=
  let dim1 : DimExpr := { bounds := IntervalExpr.point (.const 0) }
  let semPtr : Expr := Expr.bufferAt vSem [some (.const 0)]
  let producer : Stmt :=
    .block [
      .callStmt opWriteConst [] [vTmp] [.const 42, .const 0],
      .check (Expr.semaphoreSignal [(semPtr, some (.const 1))])
    ]
  let consumer : Stmt :=
    .block [
      .check (Expr.semaphoreWait [(semPtr, some (.const 1))]),
      .callStmt opCopy0 [vTmp] [vOut],
      .check (Expr.waitFor [vTask])
    ]
  { inputs := [], outputs := [vOut]
    body :=
      .allocate vTmp .automatic (.const 4) [dim1]
        (.allocate vSem .automatic (.const 4) [dim1]
          (.block [
            .check (Expr.semaphoreInit semPtr (some (.const 0))),
            .async (some vTask) producer consumer
          ])) }

/-- Mechanized proof that `asyncSemPipeline` has a valid concurrent execution trace
    where the producer signals the semaphore, unblocking the consumer, and writes `42`
    into `out[0]`. -/
theorem async_semaphore_handoff_trace :
    let (_, outBuf, h0) := Heap.empty.alloc [⟨0, 0, 4, DimVal.unfolded⟩] 4
    ∃ stEnd : RuntimeState,
      ConcEvalPipeline concRtEnv asyncSemPipeline [] [] [outBuf]
        (RuntimeState.ofHeap h0) (.ok stEnd) ∧
      stEnd.heap.readBuf outBuf [0] = some 42 := by
  dsimp only
  set allocRes := Heap.empty.alloc [⟨0, 0, 4, DimVal.unfolded⟩] 4
  set outBuf := allocRes.2.1
  set h0 := allocRes.2.2
  set st0 := RuntimeState.ofHeap h0
  set cs0 := initConcPipeline asyncSemPipeline [] [] [outBuf] st0
  set env0 := setupPipelineEnv asyncSemPipeline [] [] [outBuf]
  -- Allocate `tmp` (allocId 1) and `sem` (allocId 2).
  set tmpAlloc := h0.alloc [⟨0, 0, 1, DimVal.unfolded⟩] 4 .automatic
  set tmpId := tmpAlloc.1
  set tmpBuf := tmpAlloc.2.1
  set h1 := tmpAlloc.2.2
  set env1 := env0.set vTmp (.buf tmpBuf)
  set semAlloc := h1.alloc [⟨0, 0, 1, DimVal.unfolded⟩] 4 .automatic
  set semId := semAlloc.1
  set semBuf := semAlloc.2.1
  set h2 := semAlloc.2.2
  set env2 := env1.set vSem (.buf semBuf)
  set dim1 : DimExpr := { bounds := IntervalExpr.point (.const 0) }
  set semPtr : Expr := Expr.bufferAt vSem [some (.const 0)]
  set sSemInit : Stmt := .check (Expr.semaphoreInit semPtr (some (.const 0)))
  set sWriteTmp : Stmt := .callStmt opWriteConst [] [vTmp] [.const 42, .const 0]
  set sSemSig : Stmt := .check (Expr.semaphoreSignal [(semPtr, some (.const 1))])
  set sSemWait : Stmt := .check (Expr.semaphoreWait [(semPtr, some (.const 1))])
  set sCopyOut : Stmt := .callStmt opCopy0 [vTmp] [vOut]
  set sWaitFor : Stmt := .check (Expr.waitFor [vTask])
  set producer : Stmt := .block [sWriteTmp, sSemSig]
  set consumer : Stmt := .block [sSemWait, sCopyOut, sWaitFor]
  set sAsync : Stmt := .async (some vTask) producer consumer
  set kAlloc : List KontFrame := [.freeOnExit semId env1, .freeOnExit tmpId env0]
  set envC : Env := env2.set vTask (.task ⟨1⟩)
  set kParent : List KontFrame := .joinAsync ⟨1⟩ env2 :: .seq [] env2 :: kAlloc
  set sh1 : RuntimeState := { st0 with heap := h1 }
  set sh2 : RuntimeState := { st0 with heap := h2 }
  -- Step 1: allocate `tmp`
  set cs1 : ConcState :=
    { tasks := [.running (.allocate vSem .automatic (.const 4) [dim1] (.block [sSemInit, sAsync]))
                  env1 [.freeOnExit tmpId env0]]
      shared := sh1 }
  have hS1 : ConcStep concRtEnv cs0 cs1 := by
    refine step_of_eq ?_ rfl
    apply ConcStep.step_allocate_ok (tid := ⟨0⟩) (elemSize := 4)
      (rawDims := [⟨0, 0, 1, DimVal.unfolded⟩]) (id := tmpId) (buf := tmpBuf)
      (hAlloc := h1) (sh₁ := st0) (sh₂ := st0)
    · rfl
    · simp [cs0, initConcPipeline, evalIntExpr, evalExpr, bind, Except.bind]
    · simp [IntervalExpr.point, evalDimExprs, evalDimExpr, evalIntervalExpr,
        evalOptIntExpr, evalIntExpr, evalExpr, bind, pure, Except.bind, Except.pure]
    · omega
    · decide
    · rfl
  -- Step 2: allocate `sem`
  set cs2 : ConcState :=
    { tasks := [.running (.block [sSemInit, sAsync]) env2 kAlloc]
      shared := sh2 }
  have hS2 : ConcStep concRtEnv cs1 cs2 := by
    refine step_of_eq ?_ rfl
    apply ConcStep.step_allocate_ok (tid := ⟨0⟩) (elemSize := 4)
      (rawDims := [⟨0, 0, 1, DimVal.unfolded⟩]) (id := semId) (buf := semBuf)
      (hAlloc := h2) (sh₁ := sh1) (sh₂ := sh1)
    · rfl
    · simp [cs1, evalIntExpr, evalExpr, bind, Except.bind]
    · simp [dim1, IntervalExpr.point, evalDimExprs, evalDimExpr, evalIntervalExpr,
        evalOptIntExpr, evalIntExpr, evalExpr, bind, pure, Except.bind, Except.pure]
    · omega
    · decide
    · rfl
  -- Step 3-4: enter block, start `check(semaphoreInit ...)`
  set cs3 : ConcState :=
    { tasks := [.returnOk (.seq [sSemInit, sAsync] env2 :: kAlloc)], shared := sh2 }
  have hS3 : ConcStep concRtEnv cs2 cs3 :=
    step_of_eq (ConcStep.step_block (tid := ⟨0⟩) rfl) rfl
  set cs4 : ConcState :=
    { tasks := [.running sSemInit env2 (.seq [sAsync] env2 :: kAlloc)], shared := sh2 }
  have hS4 : ConcStep concRtEnv cs3 cs4 :=
    step_of_eq (ConcStep.ret_seq_cons (tid := ⟨0⟩) rfl) rfl
  -- Step 5: execute `semaphoreInit(sem[0], 0)`
  set semAddr : BufPtr := ⟨.alloc semId, [0]⟩
  set shInit : RuntimeState := { sh2 with sems := Semaphores.empty.set semAddr 0 }
  set cs5 : ConcState :=
    { tasks := [.returnOk (.seq [sAsync] env2 :: kAlloc)], shared := shInit }
  have hS5 : ConcStep concRtEnv cs4 cs5 := by
    refine step_of_eq ?_ rfl
    apply ConcStep.step_check_pass (tid := ⟨0⟩) (v := .int 1) (sh₁ := shInit)
    · rfl
    · simp [cs4, Expr.semaphoreInit, semPtr, Expr.bufferAt, evalExpr, evalOptIntExprList,
        env2, Env.lookupBuf, Env.set, RuntimeVal.asBuf?, vSem, bind, Except.bind]
      rfl
    · rfl
  -- Step 6: pop `async` statement from seq
  set cs6 : ConcState :=
    { tasks := [.running sAsync env2 (.seq [] env2 :: kAlloc)], shared := shInit }
  have hS6 : ConcStep concRtEnv cs5 cs6 :=
    step_of_eq (ConcStep.ret_seq_cons (tid := ⟨0⟩) rfl) rfl
  -- Step 7: spawn `async` producer as task `⟨1⟩`
  set cs7 : ConcState :=
    { tasks := [.running consumer envC kParent, .running producer env2 []]
      shared := shInit }
  have hS7 : ConcStep concRtEnv cs6 cs7 :=
    step_of_eq (ConcStep.step_async (tid := ⟨0⟩) rfl) rfl
  -- Note: parent task `⟨0⟩` is blocked on `semaphoreWait` because `sems semAddr = 0 < 1`.
  -- Child producer task `⟨1⟩` runs first:
  -- Step 8-9: producer enters block & pops `callStmt opWriteConst`
  set cs8 : ConcState :=
    { tasks := [.running consumer envC kParent, .returnOk [.seq [sWriteTmp, sSemSig] env2]]
      shared := shInit }
  have hS8 : ConcStep concRtEnv cs7 cs8 :=
    step_of_eq (ConcStep.step_block (tid := ⟨1⟩) rfl) rfl
  set cs9 : ConcState :=
    { tasks := [.running consumer envC kParent,
                .running sWriteTmp env2 [.seq [sSemSig] env2]]
      shared := shInit }
  have hS9 : ConcStep concRtEnv cs8 cs9 :=
    step_of_eq (ConcStep.ret_seq_cons (tid := ⟨1⟩) rfl) rfl
  -- Step 10: producer writes `42` into `tmp[0]`
  set h3 : Heap := (h2.writeBuf tmpBuf [0] 42).getD h2
  have hwTmp : writeAtCb [] [tmpBuf] [42, 0] h2 = .ok h3 := by rfl
  set sh3 : RuntimeState := { shInit with heap := h3 }
  set cs10 : ConcState :=
    { tasks := [.running consumer envC kParent, .returnOk [.seq [sSemSig] env2]]
      shared := sh3 }
  have hS10 : ConcStep concRtEnv cs9 cs10 := by
    refine step_of_eq ?_ rfl
    apply ConcStep.step_call_ok (tid := ⟨1⟩) (inBufs := []) (outBufs := [tmpBuf])
      (scalars := [42, 0]) (sh₁ := shInit) (cb := writeAtCb) (h' := h3)
    · rfl
    · simp [lookupBuffers, pure, Except.pure]
    · simp [lookupBuffers, env2, env1, Env.lookupBuf, Env.set, RuntimeVal.asBuf?, vTmp, vSem,
        bind, pure, Except.bind, Except.pure]
    · simp [cs9, evalIntExprList, evalExpr, bind, Except.bind]
    · simp [concRtEnv]
    · exact hwTmp
  -- Step 11-12: producer executes `semaphoreSignal(sem[0], 1)` -> `sems semAddr = 1`!
  set cs11 : ConcState :=
    { tasks := [.running consumer envC kParent, .running sSemSig env2 [.seq [] env2]]
      shared := sh3 }
  have hS11 : ConcStep concRtEnv cs10 cs11 :=
    step_of_eq (ConcStep.ret_seq_cons (tid := ⟨1⟩) rfl) rfl
  set sh4 : RuntimeState := { sh3 with sems := sh3.sems.add semAddr 1 }
  set cs12 : ConcState :=
    { tasks := [.running consumer envC kParent, .returnOk [.seq [] env2]]
      shared := sh4 }
  have hS12 : ConcStep concRtEnv cs11 cs12 := by
    refine step_of_eq ?_ rfl
    apply ConcStep.step_check_pass (tid := ⟨1⟩) (v := .int 1) (sh₁ := sh4)
    · rfl
    · simp [cs11, Expr.semaphoreSignal, semPtr, Expr.bufferAt, evalExpr, evalSemPairs,
        evalOptIntExprList, env2, Env.lookupBuf, Env.set, RuntimeVal.asBuf?, vSem,
        bind, Except.bind]
      rfl
    · rfl
  -- Step 13-14: producer finishes (`done 0`)
  set cs13 : ConcState :=
    { tasks := [.running consumer envC kParent, .returnOk []], shared := sh4 }
  have hS13 : ConcStep concRtEnv cs12 cs13 :=
    step_of_eq (ConcStep.ret_seq_nil (tid := ⟨1⟩) rfl) rfl
  set cs14 : ConcState :=
    { tasks := [.running consumer envC kParent, .done 0], shared := sh4 }
  have hS14 : ConcStep concRtEnv cs13 cs14 :=
    step_of_eq (ConcStep.ret_done (tid := ⟨1⟩) rfl) rfl
  -- Now consumer task `⟨0⟩` is UNBLOCKED (`sems semAddr = 1 ≥ 1` and task `⟨1⟩` is `done 0`)!
  -- Step 15-16: consumer enters block & starts `check(semaphoreWait ...)`
  set cs15 : ConcState :=
    { tasks := [.returnOk (.seq [sSemWait, sCopyOut, sWaitFor] envC :: kParent), .done 0]
      shared := sh4 }
  have hS15 : ConcStep concRtEnv cs14 cs15 :=
    step_of_eq (ConcStep.step_block (tid := ⟨0⟩) rfl) rfl
  set cs16 : ConcState :=
    { tasks := [.running sSemWait envC (.seq [sCopyOut, sWaitFor] envC :: kParent), .done 0]
      shared := sh4 }
  have hS16 : ConcStep concRtEnv cs15 cs16 :=
    step_of_eq (ConcStep.ret_seq_cons (tid := ⟨0⟩) rfl) rfl
  -- Step 17: consumer acquires semaphore (`sems semAddr` goes `1 → 0`)!
  set sh5 : RuntimeState := { sh4 with sems := sh4.sems.add semAddr (-1) }
  set cs17 : ConcState :=
    { tasks := [.returnOk (.seq [sCopyOut, sWaitFor] envC :: kParent), .done 0]
      shared := sh5 }
  have hS17 : ConcStep concRtEnv cs16 cs17 := by
    refine step_of_eq ?_ rfl
    apply ConcStep.step_check_pass (tid := ⟨0⟩) (v := .int 1) (sh₁ := sh5)
    · rfl
    · simp [cs16, Expr.semaphoreWait, semPtr, Expr.bufferAt, evalExpr, evalSemPairs,
        evalOptIntExprList, envC, env2, Env.lookupBuf, Env.set, RuntimeVal.asBuf?,
        vSem, vTask, bind, Except.bind]
      rfl
    · rfl
  -- Step 18-19: consumer copies `tmp[0]` (= 42) into `out[0]`!
  set cs18 : ConcState :=
    { tasks := [.running sCopyOut envC (.seq [sWaitFor] envC :: kParent), .done 0]
      shared := sh5 }
  have hS18 : ConcStep concRtEnv cs17 cs18 :=
    step_of_eq (ConcStep.ret_seq_cons (tid := ⟨0⟩) rfl) rfl
  set h4 : Heap := (h3.writeBuf outBuf [0] 42).getD h3
  have hCopy : copyCell0Cb [tmpBuf] [outBuf] [] h3 = .ok h4 := by rfl
  set sh6 : RuntimeState := { sh5 with heap := h4 }
  set cs19 : ConcState :=
    { tasks := [.returnOk (.seq [sWaitFor] envC :: kParent), .done 0]
      shared := sh6 }
  have hS19 : ConcStep concRtEnv cs18 cs19 := by
    refine step_of_eq ?_ rfl
    apply ConcStep.step_call_ok (tid := ⟨0⟩) (inBufs := [tmpBuf]) (outBufs := [outBuf])
      (scalars := []) (sh₁ := sh5) (cb := copyCell0Cb) (h' := h4)
    · rfl
    · simp [lookupBuffers, envC, env2, env1, Env.lookupBuf, Env.set, RuntimeVal.asBuf?,
        vTmp, vSem, vTask, bind, pure, Except.bind, Except.pure]
    · simp [lookupBuffers, envC, env2, env1, env0, setupPipelineEnv, asyncSemPipeline,
        Env.lookupBuf, Env.set, RuntimeVal.asBuf?, vOut, vTmp, vSem, vTask,
        bind, pure, Except.bind, Except.pure]
    · simp [cs18, evalIntExprList]
    · simp [concRtEnv, opCopy0, opWriteConst]
    · exact hCopy
  -- Step 20-21: consumer executes `check(wait_for(task))`
  set cs20 : ConcState :=
    { tasks := [.running sWaitFor envC (.seq [] envC :: kParent), .done 0]
      shared := sh6 }
  have hS20 : ConcStep concRtEnv cs19 cs20 :=
    step_of_eq (ConcStep.ret_seq_cons (tid := ⟨0⟩) rfl) rfl
  set cs21 : ConcState :=
    { tasks := [.returnOk (.seq [] envC :: kParent), .done 0]
      shared := sh6 }
  have hS21 : ConcStep concRtEnv cs20 cs21 := by
    refine step_of_eq ?_ rfl
    apply ConcStep.step_check_pass (tid := ⟨0⟩) (v := .int 1) (sh₁ := sh6)
    · rfl
    · simp [cs20, ConcState.isTaskDone, Expr.waitFor, evalExpr, evalWaitForArgs, envC, Env.set,
        vTask, bind, Except.bind]
    · rfl
  -- Step 22-27: unwind consumer block, join async child `⟨1⟩`, outer block, free `sem` & `tmp`, done!
  set cs22 : ConcState := { tasks := [.returnOk kParent, .done 0], shared := sh6 }
  have hS22 : ConcStep concRtEnv cs21 cs22 :=
    step_of_eq (ConcStep.ret_seq_nil (tid := ⟨0⟩) rfl) rfl
  set cs23 : ConcState := { tasks := [.returnOk (.seq [] env2 :: kAlloc), .done 0], shared := sh6 }
  have hS23 : ConcStep concRtEnv cs22 cs23 :=
    step_of_eq (ConcStep.ret_joinAsync (tid := ⟨0⟩) (childCode := 0) rfl rfl) rfl
  set cs24 : ConcState := { tasks := [.returnOk kAlloc, .done 0], shared := sh6 }
  have hS24 : ConcStep concRtEnv cs23 cs24 :=
    step_of_eq (ConcStep.ret_seq_nil (tid := ⟨0⟩) rfl) rfl
  set sh7 : RuntimeState := { sh6 with heap := h4.freeIfAlive semId }
  set cs25 : ConcState := { tasks := [.returnOk [.freeOnExit tmpId env0], .done 0], shared := sh7 }
  have hS25 : ConcStep concRtEnv cs24 cs25 :=
    step_of_eq (ConcStep.ret_freeOnExit (tid := ⟨0⟩) rfl) rfl
  set sh8 : RuntimeState := { sh7 with heap := (h4.freeIfAlive semId).freeIfAlive tmpId }
  set cs26 : ConcState := { tasks := [.returnOk [], .done 0], shared := sh8 }
  have hS26 : ConcStep concRtEnv cs25 cs26 :=
    step_of_eq (ConcStep.ret_freeOnExit (tid := ⟨0⟩) rfl) rfl
  set cs27 : ConcState := { tasks := [.done 0, .done 0], shared := sh8 }
  have hS27 : ConcStep concRtEnv cs26 cs27 :=
    step_of_eq (ConcStep.ret_done (tid := ⟨0⟩) rfl) rfl
  have hTrace : ConcSteps concRtEnv cs0 cs27 :=
    Relation.ReflTransGen.head hS1 <| Relation.ReflTransGen.head hS2 <|
    Relation.ReflTransGen.head hS3 <| Relation.ReflTransGen.head hS4 <|
    Relation.ReflTransGen.head hS5 <| Relation.ReflTransGen.head hS6 <|
    Relation.ReflTransGen.head hS7 <| Relation.ReflTransGen.head hS8 <|
    Relation.ReflTransGen.head hS9 <| Relation.ReflTransGen.head hS10 <|
    Relation.ReflTransGen.head hS11 <| Relation.ReflTransGen.head hS12 <|
    Relation.ReflTransGen.head hS13 <| Relation.ReflTransGen.head hS14 <|
    Relation.ReflTransGen.head hS15 <| Relation.ReflTransGen.head hS16 <|
    Relation.ReflTransGen.head hS17 <| Relation.ReflTransGen.head hS18 <|
    Relation.ReflTransGen.head hS19 <| Relation.ReflTransGen.head hS20 <|
    Relation.ReflTransGen.head hS21 <| Relation.ReflTransGen.head hS22 <|
    Relation.ReflTransGen.head hS23 <| Relation.ReflTransGen.head hS24 <|
    Relation.ReflTransGen.head hS25 <| Relation.ReflTransGen.head hS26 <|
    Relation.ReflTransGen.single hS27
  refine ⟨sh8, ⟨rfl, rfl, rfl, cs27, 0, hTrace, rfl, ?_, rfl⟩, rfl⟩
  intro t ht
  simp only [cs27, List.mem_cons, List.not_mem_nil, or_false] at ht
  rcases ht with rfl | rfl <;> exact ⟨0, rfl⟩

end Slinky.Examples.Concurrent
