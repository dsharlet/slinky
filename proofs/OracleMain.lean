/-
Differential testing oracle & fuzzer executable (`slinky_oracle`).

Modes:
  --mode=oracle <path.json>
      Accepts a single `DiffCase` JSON object or a JSON array of `DiffCase`s.
      Compiles each `spec` via Lean `buildPipeline` (or `buildPipelineNoChecks` when
      `spec.options.noChecks = true`), runs `execPipeline` and `evalFuncGraphOrdered`,
      optionally runs adversarial concurrent scheduling (`reverse` and `roundRobin`),
      and compares cell-by-cell against Lean's functional spec and C++ outputs.

  --mode=exec-cpp-stmt <path.json>
      Accepts a single `DiffCase` or JSON array containing `cpp_pipeline` (C++'s actual
      lowered `slinky::pipeline` / `stmt` AST). Executes Lean's `execPipeline` directly on
      C++'s emitted `Stmt` (expanding C++'s `"init_semaphores"` call into explicit Lean
      `semaphoreInit` loops) and verifies cell-by-cell agreement against BOTH Lean's
      `evalFuncGraphOrdered` and C++'s `cpp_outputs`.

  --mode=fuzz [--seed=N] [--count=M] [--out=FILE]
      Generates `M` deterministic well-formed `DiffCase`s and writes them as JSON.

  --mode=self-test
      Verifies JSON round-tripping and runs the Lean oracle on 25 fuzzed cases.
-/

module

public import Lean.Data.Json
public import Slinky
public import Slinky.Interop.OpCatalog
public import Slinky.Interop.Json
public import Slinky.Interop.Fuzz

open Lean
open Slinky
open Slinky.Builder
open Slinky.Interop
open Slinky.Examples.ConcurrentBuildTests

private def allocateConcreteBuf (h : Heap) (cb : ConcreteBuf) : BufferVal × Heap :=
  let initFn : Coord → Option Val := fun c =>
    (cb.entries.find? (fun (k, _) => k == c)).map Prod.snd
  let (_, buf, h') := h.allocInit cb.dims cb.elemSize initFn
  (buf, h')

private def allocateConcreteBufs (h : Heap) : List ConcreteBuf → List BufferVal × Heap
  | [] => ([], h)
  | cb :: rest =>
    let (b, h1) := allocateConcreteBuf h cb
    let (bs, h2) := allocateConcreteBufs h1 rest
    (b :: bs, h2)

private def allocCaseHeap (dc : DiffCase) : List BufferVal × List BufferVal × Heap :=
  let (inBufs, h1) := allocateConcreteBufs Heap.empty dc.inBufs
  let (outBufs, h2) := allocateConcreteBufs h1 dc.outBufs
  (inBufs, outBufs, h2)

private def lookupConcreteEntry (cb : ConcreteBuf) (c : Coord) : Option Val :=
  (cb.entries.find? (fun (k, _) => k == c)).map Prod.snd

private def compareHeapVsFunc (outBufs : List BufferVal) (expectedOuts : List MathBuf)
    (h : Heap) (label : String) : Except String Unit := do
  if expectedOuts.length != outBufs.length then
    throw s!"{label}: output buffer count mismatch (expected {expectedOuts.length}, got {outBufs.length})"
  for ((ob, expMB), idx) in (outBufs.zip expectedOuts).zipIdx do
    for c in Box.allCoords ob.domain do
      let got := h.readBuf ob c
      let exp := expMB.data c
      if got != exp then
        throw s!"{label}: out[{idx}]@{repr c} mismatch: got {repr got}, expected functional {repr exp}"

private def compareHeapVsCpp (outBufs : List BufferVal) (cppOuts : List ConcreteBuf)
    (h : Heap) (label : String) : Except String Unit := do
  if cppOuts.length != outBufs.length then
    throw s!"{label}: C++ output count mismatch (cpp {cppOuts.length}, spec {outBufs.length})"
  for ((ob, cppCB), idx) in (outBufs.zip cppOuts).zipIdx do
    for c in Box.allCoords ob.domain do
      let got := h.readBuf ob c
      let cppVal := lookupConcreteEntry cppCB c
      if got != cppVal then
        throw s!"{label}: out[{idx}]@{repr c} mismatch: Lean {repr got} vs C++ {repr cppVal}"

private structure PendingLoop where
  sym       : Var
  body      : Stmt
  env       : Env
  remIters  : List Int
  activeIds : List TaskId

private def refillPendingLoops (cs : ConcState) :
    List PendingLoop → Option (ConcState × List PendingLoop)
  | [] => none
  | pl :: rest =>
    match pl.remIters with
    | [] => refillPendingLoops cs rest
    | nextI :: moreI =>
      match pl.activeIds.find? (fun tid => match cs.tasks[tid.id]? with | some (.done 0) => true | _ => false) with
      | some wTid =>
        let (wBody, wEnv) := initWorkerTask pl.env pl.body (some pl.sym)
        let cs' := cs.setTask wTid (.running wBody (wEnv.set pl.sym (.int nextI)) [])
        let pending' := if moreI.isEmpty then rest else { pl with remIters := moreI } :: rest
        some (cs', pending')
      | none =>
        (refillPendingLoops cs rest).map fun (cs', rest') => (cs', pl :: rest')

private def concStepTaskBounded (rtEnv : RuntimeOpEnv) (cs : ConcState) (tid : TaskId) :
    Option (ConcState × Option PendingLoop) :=
  match cs.tasks[tid.id]? with
  | some (.running (.loop sym mw bounds stepE? body) env k) =>
    match evalIntExpr rtEnv.exprFns cs.isTaskDone env cs.shared mw with
    | .ok (mwV, sh₁) =>
      match evalIntervalExpr rtEnv.exprFns cs.isTaskDone env sh₁ bounds with
      | .ok (iv, sh₂) =>
        match evalOptIntExpr rtEnv.exprFns cs.isTaskDone env sh₂ stepE? 1 with
        | .ok (stepV, sh₃) =>
          match loopIters iv stepV with
          | some iters =>
            if mwV ≤ 1 || iters.length ≤ 1 then
              some ({ (cs.setTask tid (.returnOk (.loopNext sym iters body env :: k))) with shared := sh₃ }, none)
            else
              let cap := min mwV.toNat iters.length
              let active := iters.take cap
              let rem := iters.drop cap
              let (wBody, wEnv) := initWorkerTask env body (some sym)
              let workers := active.map fun ivVal => TaskStatus.running wBody (wEnv.set sym (.int ivVal)) []
              let (chIds, cs1) := ({ cs with shared := sh₃ }).spawnTasks workers
              let cs2 := cs1.setTask tid (.returnOk (.joinLoop chIds env :: k))
              let pl? := if rem.isEmpty then none else some { sym, body, env, remIters := rem, activeIds := chIds }
              some (cs2, pl?)
          | none => none
        | .error _ => none
      | .error _ => none
    | .error _ => none
  | _ => (concStepTask rtEnv cs tid).map (·, none)

/-- `max_workers`-bounded adversarial concurrent simulator faithfully modeling C++'s
    `thread_pool::enqueue(n, body, max_workers)` worker cap while exercising maximal
    out-of-order (`reverse` and `roundRobin`) interleavings across active workers. -/
private def execConcLoopBounded (rtEnv : RuntimeOpEnv) (sched : ConcSchedule) :
    Nat → Nat → ConcState → List PendingLoop → Option ConcState
  | 0, _, _, _ => none
  | fuel + 1, cursor, cs, pending =>
    match refillPendingLoops cs pending with
    | some (cs', pending') => execConcLoopBounded rtEnv sched fuel cursor cs' pending'
    | none =>
      if pending.isEmpty && cs.tasks.all (fun t => match t with | .done 0 => true | _ => false) then
        some cs
      else
        let n := cs.tasks.length
        let order : List Nat :=
          match sched with
          | .reverse => (List.range n).reverse
          | .roundRobin => (List.range n).map fun k => (cursor + k) % n
        let picked := order.findSome? fun i =>
          (concStepTaskBounded rtEnv cs ⟨i⟩).map fun (cs', pl?) => (i, cs', pl?)
        match picked with
        | some (i, cs', pl?) =>
          let pending' := match pl? with | some pl => pl :: pending | none => pending
          execConcLoopBounded rtEnv sched fuel (i + 1) cs' pending'
        | none => none

private def checkConcurrentExec (pipe : Pipeline) (dc : DiffCase)
    (inBufs outBufs : List BufferVal) (expectedOuts : List MathBuf) (h₀ : Heap)
    (bounded : Bool := false) (fuel : Nat := 60000) : Except String Unit := do
  let initCs := initConcPipeline pipe dc.args inBufs outBufs (RuntimeState.ofHeap h₀)
  for (sname, sched) in [("reverse", ConcSchedule.reverse), ("roundRobin", ConcSchedule.roundRobin)] do
    let res? :=
      if bounded then execConcLoopBounded catalogRtEnv sched fuel 0 initCs []
      else (execConcLoop catalogRtEnv sched fuel 0 1 initCs).map Prod.fst
    match res? with
    | none => throw s!"concurrent({sname}{if bounded then ",bounded" else ""}): failed or exhausted fuel ({fuel})"
    | some csEnd =>
      compareHeapVsFunc outBufs expectedOuts csEnd.shared.heap s!"concurrent({sname})"

private def runOracleCase (dc : DiffCase) : OracleResult :=
  let mode := "oracle"
  let (inBufs, outBufs, h₀) := allocCaseHeap dc
  let mathInBufs := inBufs.map (readMathBuf h₀)
  let buildRes :=
    if dc.spec.options.noChecks then buildPipelineNoChecks dc.spec
    else buildPipeline dc.spec
  match buildRes with
  | .error bErr =>
    match dc.cppBuildOk with
    | some false => { name := dc.name, mode, ok := true, message := s!"both rejected: {repr bErr}" }
    | _ => { name := dc.name, mode, ok := false, message := s!"Lean buildPipeline failed: {repr bErr}" }
  | .ok pipe =>
    match dc.cppBuildOk with
    | some false =>
      { name := dc.name, mode, ok := false,
        message := "build status divergence: Lean accepted spec but C++ rejected it" }
    | _ =>
      match evalFuncGraphOrdered catalogOpEnv dc.spec dc.args inBufs mathInBufs outBufs with
      | .error fErr =>
        { name := dc.name, mode, ok := false, message := s!"evalFuncGraphOrdered failed: {repr fErr}" }
      | .ok expectedOuts =>
        match execPipeline catalogRtEnv 20000 pipe dc.args inBufs outBufs (RuntimeState.ofHeap h₀) with
        | .error eErr =>
          { name := dc.name, mode, ok := false, message := s!"Lean execPipeline error: {repr eErr}" }
        | .ok (.failed code _) =>
          { name := dc.name, mode, ok := false, message := s!"Lean execPipeline failed with code {code}" }
        | .ok (.ok stFinal) =>
          let checkRes : Except String Unit := do
            compareHeapVsFunc outBufs expectedOuts stFinal.heap "lean_compiled"
            if let some cppOuts := dc.cppOutputs then
              compareHeapVsCpp outBufs cppOuts stFinal.heap "lean_vs_cpp"
            if dc.checkConcurrent then
              checkConcurrentExec pipe dc inBufs outBufs expectedOuts h₀
          match checkRes with
          | .ok () => { name := dc.name, mode, ok := true, message := "ok" }
          | .error msg => { name := dc.name, mode, ok := false, message := msg }

private def runExecCppStmtCase (dc : DiffCase) : OracleResult :=
  let mode := "exec-cpp-stmt"
  match dc.cppPipeline with
  | none => { name := dc.name, mode, ok := false, message := "missing cpp_pipeline field" }
  | some rawCppPipe =>
    let freshBase := stmtMaxVarId rawCppPipe.body + 100
    let cppPipe : Pipeline := { rawCppPipe with body := expandInitSemaphores freshBase rawCppPipe.body }
    let (inBufs, outBufs, h₀) := allocCaseHeap dc
    let mathInBufs := inBufs.map (readMathBuf h₀)
    match evalFuncGraphOrdered catalogOpEnv dc.spec dc.args inBufs mathInBufs outBufs with
    | .error fErr =>
      { name := dc.name, mode, ok := false, message := s!"evalFuncGraphOrdered failed: {repr fErr}" }
    | .ok expectedOuts =>
      match execPipeline catalogRtEnv 25000 cppPipe dc.args inBufs outBufs (RuntimeState.ofHeap h₀) with
      | .error eErr =>
        { name := dc.name, mode, ok := false, message := s!"Lean execPipeline(cpp_stmt) error: {repr eErr}" }
      | .ok (.failed code _) =>
        { name := dc.name, mode, ok := false, message := s!"Lean execPipeline(cpp_stmt) failed with code {code}" }
      | .ok (.ok stFinal) =>
        let checkRes : Except String Unit := do
          compareHeapVsFunc outBufs expectedOuts stFinal.heap "cpp_stmt_vs_func"
          if let some cppOuts := dc.cppOutputs then
            compareHeapVsCpp outBufs cppOuts stFinal.heap "cpp_stmt_vs_cpp_eval"
          if dc.checkConcurrent then
            checkConcurrentExec cppPipe dc inBufs outBufs expectedOuts h₀ (bounded := true)
        match checkRes with
        | .ok () => { name := dc.name, mode, ok := true, message := "ok" }
        | .error msg => { name := dc.name, mode, ok := false, message := msg }

private def parseCasesJson (text : String) : Except String (List DiffCase) := do
  let j ← Json.parse text
  match j with
  | Json.arr elems => elems.toList.mapM (fromJson? (α := DiffCase))
  | _ => return [← fromJson? (α := DiffCase) j]

private def runBatch (runner : DiffCase → OracleResult) (path : String) : IO UInt32 := do
  let content ← IO.FS.readFile path
  match parseCasesJson content with
  | .error err =>
    IO.eprintln s!"[ERROR] Failed to parse {path}: {err}"
    return 2
  | .ok cases =>
    let results := cases.map runner
    let failed := results.filter (!·.ok)
    for r in results do
      if r.ok then
        IO.println s!"[PASS] [{r.mode}] {r.name}: {r.message}"
      else
        IO.eprintln s!"[FAIL] [{r.mode}] {r.name}: {r.message}"
    if failed.isEmpty then
      IO.println s!"All {results.length} {if results.isEmpty then "" else results.head!.mode} case(s) passed."
      return 0
    else
      IO.eprintln s!"{failed.length} / {results.length} case(s) failed."
      return 1

private def runSelfTest : IO UInt32 := do
  let cases := generateFuzzCases 0x51a4c0de 30
  let encoded := (toJson cases).compress
  match parseCasesJson encoded with
  | .error err =>
    IO.eprintln s!"[FAIL] JSON round-trip failed: {err}"
    return 1
  | .ok decoded =>
    if decoded.length != cases.length then
      IO.eprintln s!"[FAIL] JSON round-trip count mismatch: {decoded.length} vs {cases.length}"
      return 1
    let results := decoded.map runOracleCase
    let failed := results.filter (!·.ok)
    for r in failed do
      IO.eprintln s!"[FAIL] [self-test] {r.name}: {r.message}"
    if failed.isEmpty then
      IO.println s!"[PASS] slinky_oracle self-test: {results.length}/{results.length} fuzzed cases round-tripped & verified."
      return 0
    else
      IO.eprintln s!"[FAIL] slinky_oracle self-test: {failed.length}/{results.length} failed."
      return 1

private def parseFlagValue (args : List String) (prefixStr : String) : Option String :=
  args.findSome? fun a =>
    if a.startsWith prefixStr then some ((a.drop prefixStr.length).toString) else none

public def main (args : List String) : IO UInt32 := do
  let mode := (parseFlagValue args "--mode=").getD ""
  let posArgs := args.filter fun a => !a.startsWith "--"
  match mode with
  | "oracle" =>
    match posArgs with
    | [path] => runBatch runOracleCase path
    | _ =>
      IO.eprintln "Usage: slinky_oracle --mode=oracle <case_or_batch.json>"
      return 2
  | "exec-cpp-stmt" =>
    match posArgs with
    | [path] => runBatch runExecCppStmtCase path
    | _ =>
      IO.eprintln "Usage: slinky_oracle --mode=exec-cpp-stmt <case_or_batch.json>"
      return 2
  | "fuzz" =>
    let seed : UInt64 := ((parseFlagValue args "--seed=").bind String.toNat?).getD 42 |>.toUInt64
    let count : Nat := ((parseFlagValue args "--count=").bind String.toNat?).getD 50
    let cases := generateFuzzCases seed count
    let payload := (toJson cases).compress
    match parseFlagValue args "--out=" with
    | some outPath =>
      IO.FS.writeFile outPath payload
      return 0
    | none =>
      IO.println payload
      return 0
  | "self-test" => runSelfTest
  | _ =>
    IO.eprintln "Usage: slinky_oracle --mode={oracle|exec-cpp-stmt|fuzz|self-test} [options]"
    return 2
