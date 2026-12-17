/-
Sequential big-step operational semantics and executable reference interpreter for the Output IR.
Mirrors `slinky::evaluate` and `slinky::pipeline::evaluate` (`slinky/runtime/{evaluate,pipeline}.cc`),
plus direct mathematical semantics for `copy_stmt` prior to `implement_copies`.
-/

module

public import Slinky.Core.Var
public import Slinky.Core.Arithmetic
public import Slinky.Core.Interval
public import Slinky.Core.Buffer
public import Slinky.Core.Expr
public import Slinky.Semantics.Memory
public import Slinky.Semantics.ExprEval
public import Slinky.Input.Semantics
public import Slinky.Output.IR

@[expose] public section

namespace Slinky

/-- Concrete runtime callback signature for `call_stmt`.
    Returns `.ok heap'` (status code `0`) or `.error code` (non-zero failure code). -/
abbrev RuntimeCallback :=
  (inBufs : List BufferVal) → (outBufs : List BufferVal) → (scalars : List Int) →
  Heap → Except Int Heap

/-- Runtime operation environment interpreting pure expression callbacks and `call_stmt` ops. -/
structure RuntimeOpEnv where
  exprFns : PureExprEnv := PureExprEnv.empty
  ops     : OpId → Option RuntimeCallback := fun _ => none

namespace RuntimeOpEnv

def empty : RuntimeOpEnv := {}

end RuntimeOpEnv

/-- Result of evaluating a statement without undefined behavior:
    - `ok st`: completed normally (return code `0`).
    - `failed code st`: terminated early with non-zero status code (e.g., failed `check`,
      failing callback, or failed `allocate`/`make_buffer`). -/
inductive EvalOutcome where
  | ok     (st : RuntimeState)
  | failed (code : Int) (st : RuntimeState)

namespace EvalOutcome

def state : EvalOutcome → RuntimeState
  | .ok st => st
  | .failed _ st => st

def isOk : EvalOutcome → Bool
  | .ok _ => true
  | .failed _ _ => false

def statusCode : EvalOutcome → Int
  | .ok _ => 0
  | .failed c _ => c

end EvalOutcome

/-- Enumerate loop iteration values matching `eval_loop_serial` (`slinky/runtime/evaluate.cc`):
    - `step = 0`: invalid (`none`).
    - `step > 0`: `iv.min, iv.min + step, ...` while `≤ iv.max` (empty when `iv.min > iv.max`).
    - `step < 0`: single iteration `[iv.min]`. -/
def loopIters (iv : Interval) (step : Int) : Option (List Int) :=
  if step == 0 then
    none
  else if step > 0 then
    if iv.min ≤ iv.max then
      let count : Nat := ((iv.max - iv.min) / step + 1).toNat
      some ((List.range count).map fun (k : Nat) => iv.min + (k : Int) * step)
    else
      some []
  else
    some [iv.min]

/-- Characterization of `loopIters` for positive `step`:
    every iteration is `iv.min + k * step ≤ iv.max` for some `k : Nat`. -/
theorem mem_loopIters_pos {iv : Interval} {step : Int} (hstep : 0 < step) (x : Int) :
    ∃ iters, loopIters iv step = some iters ∧
      (x ∈ iters ↔ ∃ k : Nat, x = iv.min + (k : Int) * step ∧ x ≤ iv.max) := by
  unfold loopIters
  have hne : (step == 0) = false := by simp [show step ≠ 0 by omega]
  simp only [hne, hstep, ↓reduceIte, Bool.false_eq_true]
  split
  · rename_i hle
    refine ⟨_, rfl, ?_⟩
    simp only [List.mem_map, List.mem_range]
    constructor
    · rintro ⟨k, hk, rfl⟩
      refine ⟨k, rfl, ?_⟩
      have hdiv_nonneg : 0 ≤ (iv.max - iv.min) / step := Int.ediv_nonneg (by omega) (by omega)
      have hk_int : (k : Int) ≤ (iv.max - iv.min) / step := by omega
      have hmul : (k : Int) * step ≤ ((iv.max - iv.min) / step) * step :=
        Int.mul_le_mul_of_nonneg_right hk_int (by omega)
      have hed := Int.mul_ediv_add_emod (iv.max - iv.min) step
      have hmod_nonneg : 0 ≤ (iv.max - iv.min) % step := Int.emod_nonneg _ (by omega)
      have hcomm : ((iv.max - iv.min) / step) * step = step * ((iv.max - iv.min) / step) :=
        Int.mul_comm _ _
      omega
    · rintro ⟨k, rfl, hmax⟩
      refine ⟨k, ?_, rfl⟩
      have hdiv_nonneg : 0 ≤ (iv.max - iv.min) / step := Int.ediv_nonneg (by omega) (by omega)
      have hle_div : (k : Int) * step ≤ iv.max - iv.min := by omega
      have hcomm : step * (k : Int) ≤ iv.max - iv.min := by rw [Int.mul_comm]; exact hle_div
      have hk_le : (k : Int) ≤ (iv.max - iv.min) / step := by
        have hlt : (k : Int) < (iv.max - iv.min) / step + 1 := by
          by_contra hge
          have hk1 : (iv.max - iv.min) / step + 1 ≤ (k : Int) := by omega
          have hm : step * ((iv.max - iv.min) / step + 1) ≤ step * (k : Int) :=
            Int.mul_le_mul_of_nonneg_left hk1 (by omega)
          have hed := Int.mul_ediv_add_emod (iv.max - iv.min) step
          have hmod_lt : (iv.max - iv.min) % step < step := Int.emod_lt_of_pos _ hstep
          rw [Int.mul_add, Int.mul_one] at hm
          omega
        omega
      omega
  · rename_i hgt
    refine ⟨[], rfl, ?_⟩
    simp only [List.not_mem_nil, false_iff]
    rintro ⟨k, rfl, hmax⟩
    have hnonneg : 0 ≤ (k : Int) * step := Int.mul_nonneg (Int.natCast_nonneg k) (by omega)
    omega

/-- Coverage lemma for tiled loops: for any `x ∈ [iv.min, iv.max]` and `step > 0`,
    there exists a loop iteration `i ∈ iters` whose tile `[i, i + step - 1]` contains `x`. -/
theorem loopIters_covers_interval {iv : Interval} {step : Int} (hstep : 0 < step)
    {x : Int} (hx : iv.Contains x) :
    ∃ iters, loopIters iv step = some iters ∧
      ∃ i ∈ iters, i ≤ x ∧ x ≤ i + step - 1 := by
  obtain ⟨iters, hiters, hmem⟩ := mem_loopIters_pos (iv := iv) hstep (iv.min + ((x - iv.min) / step) * step)
  refine ⟨iters, hiters, iv.min + ((x - iv.min) / step) * step, ?_, ?_, ?_⟩
  · rw [hmem]
    have hlo : iv.min ≤ x := hx.1
    have hhi : x ≤ iv.max := hx.2
    have hq_nonneg : 0 ≤ (x - iv.min) / step := Int.ediv_nonneg (by omega) (by omega)
    refine ⟨((x - iv.min) / step).toNat, ?_, ?_⟩
    · have hcast : ((((x - iv.min) / step).toNat : Nat) : Int) = (x - iv.min) / step := by omega
      rw [hcast]
    · have hed := Int.mul_ediv_add_emod (x - iv.min) step
      have hmod_nonneg : 0 ≤ (x - iv.min) % step := Int.emod_nonneg _ (by omega)
      have hcomm : ((x - iv.min) / step) * step = step * ((x - iv.min) / step) := Int.mul_comm _ _
      omega
  · have hed := Int.mul_ediv_add_emod (x - iv.min) step
    have hmod_nonneg : 0 ≤ (x - iv.min) % step := Int.emod_nonneg _ (by omega)
    have hcomm : ((x - iv.min) / step) * step = step * ((x - iv.min) / step) := Int.mul_comm _ _
    omega
  · have hed := Int.mul_ediv_add_emod (x - iv.min) step
    have hmod_lt : (x - iv.min) % step < step := Int.emod_lt_of_pos _ hstep
    have hcomm : ((x - iv.min) / step) * step = step * ((x - iv.min) / step) := Int.mul_comm _ _
    omega

/-- Direct operational step for `copy_stmt`: for every coordinate `c` in `dst.domain`,
    computes `cSrc := eval(srcX, env[dstX ↦ c])` and copies from `src(cSrc)` if in bounds,
    or falls back to `pad(c)` if `pad?` is provided. -/
def execCopyStmt (fnEnv : PureExprEnv) (taskDone : TaskId → Bool)
    (env : Env) (st : RuntimeState)
    (src : BufferVal) (srcX : List Expr) (dst : BufferVal) (dstX : List Var)
    (pad? : Option BufferVal) : Except EvalError RuntimeState := do
  if dst.isEmpty || dst.isNull then
    return st
  let coords := Box.allCoords dst.domain
  coords.foldlM (fun curSt c => do
    let envC := bindOutputCoords env dstX c
    let (cSrc, st₁) ← evalIntExprList fnEnv taskDone envC curSt srcX
    if !src.isNull && src.containsCoord cSrc then
      match st₁.heap.readBuf src cSrc with
      | some v =>
        match st₁.heap.writeBuf dst c v with
        | some h' => .ok { st₁ with heap := h' }
        | none => .error .outOfBounds
      | none => .error .outOfBounds
    else
      match pad? with
      | some padBuf =>
        if !padBuf.isNull && padBuf.containsCoord c then
          match st₁.heap.readBuf padBuf c with
          | some v =>
            match st₁.heap.writeBuf dst c v with
            | some h' => .ok { st₁ with heap := h' }
            | none => .error .outOfBounds
          | none => .error .outOfBounds
        else
          .error .outOfBounds
      | none => .ok st₁
  ) st

/-- Build a `BufferVal` for `make_buffer`, matching `eval(const make_buffer*, eval_context&)`
    in `slinky/runtime/evaluate.cc` lines 748–784. -/
def buildMakeBufferVal (baseVal? : Option RuntimeVal) (elemSize : Int)
    (dims : List DimVal) : Except EvalError BufferVal := do
  let finalDims := dropTrailingBroadcasts dims
  match baseVal? with
  | none =>
    .ok { backing := .none
          elemSize := elemSize
          dims := finalDims
          coordMap := CoordMap.identity finalDims.length }
  | some (.int 0) | some (.ptr none) =>
    .ok { backing := .none
          elemSize := elemSize
          dims := finalDims
          coordMap := CoordMap.identity finalDims.length }
  | some (.ptr (some ptr)) =>
    let baseMap : CoordMap := (ptr.coord.zipIdx).map fun (offset, d) =>
      if d < finalDims.length then
        let dd := finalDims.getD d DimVal.broadcast
        if dd.stride == 0 then AxisExpr.const offset
        else if dd.foldFactor > 0 then AxisExpr.var d
        else ⟨offset - dd.min, [(d, 1)]⟩
      else
        AxisExpr.const offset
    .ok { backing := ptr.backing
          elemSize := elemSize
          dims := finalDims
          coordMap := baseMap }
  | some _ => .error (.typeMismatch "make_buffer base expects pointer or 0")

/-- Lookup a list of buffer symbols in `env`. -/
def lookupBuffers (env : Env) (syms : List Var) : Except EvalError (List BufferVal) :=
  syms.mapM fun v =>
    match env.lookupBuf v with
    | some b => .ok b
    | none => .error (.unboundVar v)

/-- Evaluate a list of `IntervalExpr`s to optional bounds for `crop_buffer`. -/
def evalOptIntervalList (fnEnv : PureExprEnv) (taskDone : TaskId → Bool)
    (env : Env) (st : RuntimeState) (bounds : List IntervalExpr) :
    Except EvalError (List (Option Int × Option Int) × RuntimeState) :=
  bounds.foldlM (fun (acc, s) iv => do
    let (pair, s') ← evalOptIntervalExpr fnEnv taskDone env s iv
    .ok (acc ++ [pair], s')) ([], st)

/-- Prepare the inner `Env` for `let_stmt` (honoring `isClosure`). -/
def applyLetEnv (lets : List (Var × Expr)) (envAfter : Env) (isClosure : Bool) : Env :=
  if isClosure then
    envAfter.restrict (lets.map Prod.fst)
  else
    envAfter

def EvalOutcome.freeOnExit (id : AllocId) : EvalOutcome → EvalOutcome
  | .ok st => .ok { st with heap := st.heap.freeIfAlive id }
  | .failed c st => .failed c { st with heap := st.heap.freeIfAlive id }

def EvalOutcome.combineAsync (outTask outBody : EvalOutcome) : EvalOutcome :=
  match outTask with
  | .failed c _ => .failed c outBody.state
  | .ok _ => outBody

mutual

/-- Sequential big-step operational semantics for `Stmt`.
    Covers all 16 `Stmt` constructors faithfully (`async` and parallel `loop` run
    sequentially; see `Slinky/Output/Concurrent.lean` for concurrent interleaving). -/
inductive EvalStmt (rtEnv : RuntimeOpEnv) :
    Env → RuntimeState → Stmt → EvalOutcome → Prop where
  | nop (env : Env) (st : RuntimeState) :
      EvalStmt rtEnv env st .nop (.ok st)

  | call_ok {env : Env} {st st₁ : RuntimeState} {opId : OpId}
      {inSyms outSyms : List Var} {scalarExprs : List Expr} {attrs : CallAttrs}
      {inBufs outBufs : List BufferVal} {scalars : List Int}
      {cb : RuntimeCallback} {h' : Heap} :
      lookupBuffers env inSyms = .ok inBufs →
      lookupBuffers env outSyms = .ok outBufs →
      evalIntExprList rtEnv.exprFns (fun _ => true) env st scalarExprs = .ok (scalars, st₁) →
      rtEnv.ops opId = some cb →
      cb inBufs outBufs scalars st₁.heap = .ok h' →
      EvalStmt rtEnv env st (.callStmt opId inSyms outSyms scalarExprs attrs)
        (.ok { st₁ with heap := h' })

  | call_fail {env : Env} {st st₁ : RuntimeState} {opId : OpId}
      {inSyms outSyms : List Var} {scalarExprs : List Expr} {attrs : CallAttrs}
      {inBufs outBufs : List BufferVal} {scalars : List Int}
      {cb : RuntimeCallback} {code : Int} :
      lookupBuffers env inSyms = .ok inBufs →
      lookupBuffers env outSyms = .ok outBufs →
      evalIntExprList rtEnv.exprFns (fun _ => true) env st scalarExprs = .ok (scalars, st₁) →
      rtEnv.ops opId = some cb →
      cb inBufs outBufs scalars st₁.heap = .error code →
      code ≠ 0 →
      EvalStmt rtEnv env st (.callStmt opId inSyms outSyms scalarExprs attrs)
        (.failed code st₁)

  | copy_ok {env : Env} {st st' : RuntimeState} {copyOpId : Option CopyOpId}
      {src dst : Var} {srcX : List Expr} {dstX : List Var} {pad? : Option Var}
      {srcBuf dstBuf : BufferVal} {padBuf? : Option BufferVal} :
      env.lookupBuf src = some srcBuf →
      env.lookupBuf dst = some dstBuf →
      (match pad? with
        | none => padBuf? = none
        | some pv => ∃ pb, env.lookupBuf pv = some pb ∧ padBuf? = some pb) →
      execCopyStmt rtEnv.exprFns (fun _ => true) env st srcBuf srcX dstBuf dstX padBuf? = .ok st' →
      EvalStmt rtEnv env st (.copyStmt copyOpId src srcX dst dstX pad?) (.ok st')

  | let_stmt {env env₁ : Env} {st st₁ : RuntimeState}
      {lets : List (Var × Expr)} {body : Stmt}
      {isClosure isConst : Bool} {maxSym : Option Nat} {out : EvalOutcome} :
      evalLetExprBindings rtEnv.exprFns (fun _ => true) env st lets = .ok (env₁, st₁) →
      EvalStmt rtEnv (applyLetEnv lets env₁ isClosure) st₁ body out →
      EvalStmt rtEnv env st (.letStmt lets body isClosure isConst maxSym) out

  | block {env : Env} {st : RuntimeState} {stmts : List Stmt} {out : EvalOutcome} :
      EvalStmts rtEnv env st stmts out →
      EvalStmt rtEnv env st (.block stmts) out

  | loop {env : Env} {st st₁ st₂ st₃ : RuntimeState}
      {sym : Var} {maxWorkers : Expr} {bounds : IntervalExpr}
      {stepE? : Option Expr} {body : Stmt}
      {mw step : Int} {iv : Interval} {iters : List Int} {out : EvalOutcome} :
      evalIntExpr rtEnv.exprFns (fun _ => true) env st maxWorkers = .ok (mw, st₁) →
      evalIntervalExpr rtEnv.exprFns (fun _ => true) env st₁ bounds = .ok (iv, st₂) →
      evalOptIntExpr rtEnv.exprFns (fun _ => true) env st₂ stepE? 1 = .ok (step, st₃) →
      loopIters iv step = some iters →
      EvalLoopIters rtEnv env st₃ sym body iters out →
      EvalStmt rtEnv env st (.loop sym maxWorkers bounds stepE? body) out

  | allocate_ok {env : Env} {st st₁ st₂ : RuntimeState}
      {sym : Var} {storage : MemoryType} {elemSizeE : Expr} {dimExprs : List DimExpr}
      {body : Stmt} {elemSize : Int} {rawDims : List DimVal}
      {id : AllocId} {buf : BufferVal} {hAlloc : Heap} {out : EvalOutcome} :
      evalIntExpr rtEnv.exprFns (fun _ => true) env st elemSizeE = .ok (elemSize, st₁) →
      evalDimExprs rtEnv.exprFns (fun _ => true) env st₁ dimExprs 1 DimVal.unfolded =
        .ok (rawDims, st₂) →
      elemSize ≥ 0 →
      (dropTrailingBroadcasts rawDims).all (fun d => d.allocExtent ≥ 0) = true →
      st₂.heap.alloc (dropTrailingBroadcasts rawDims) elemSize storage = (id, buf, hAlloc) →
      EvalStmt rtEnv (env.set sym (.buf buf)) { st₂ with heap := hAlloc } body out →
      EvalStmt rtEnv env st (.allocate sym storage elemSizeE dimExprs body)
        (out.freeOnExit id)

  | allocate_fail {env : Env} {st st₁ st₂ : RuntimeState}
      {sym : Var} {storage : MemoryType} {elemSizeE : Expr} {dimExprs : List DimExpr}
      {body : Stmt} {elemSize : Int} {rawDims : List DimVal} :
      evalIntExpr rtEnv.exprFns (fun _ => true) env st elemSizeE = .ok (elemSize, st₁) →
      evalDimExprs rtEnv.exprFns (fun _ => true) env st₁ dimExprs 1 DimVal.unfolded =
        .ok (rawDims, st₂) →
      (elemSize < 0 ∨ (dropTrailingBroadcasts rawDims).all (fun d => d.allocExtent ≥ 0) = false) →
      EvalStmt rtEnv env st (.allocate sym storage elemSizeE dimExprs body) (.failed (-1) st₂)

  | makeBuffer_ok {env : Env} {st st₁ st₂ st₃ : RuntimeState}
      {sym : Var} {baseE? elemSizeE? : Option Expr} {dimExprs : List DimExpr} {body : Stmt}
      {elemSize : Int} {baseVal? : Option RuntimeVal} {rawDims : List DimVal}
      {buf : BufferVal} {out : EvalOutcome} :
      evalOptIntExpr rtEnv.exprFns (fun _ => true) env st elemSizeE? 0 = .ok (elemSize, st₁) →
      (match baseE? with
        | none => baseVal? = none ∧ st₂ = st₁
        | some be => ∃ bv, evalExpr rtEnv.exprFns (fun _ => true) env st₁ be = .ok (bv, st₂) ∧
            baseVal? = some bv) →
      evalDimExprs rtEnv.exprFns (fun _ => true) env st₂ dimExprs 1 DimVal.unfolded =
        .ok (rawDims, st₃) →
      buildMakeBufferVal baseVal? elemSize rawDims = .ok buf →
      buf.validate = true →
      EvalStmt rtEnv (env.set sym (.buf buf)) st₃ body out →
      EvalStmt rtEnv env st (.makeBuffer sym baseE? elemSizeE? dimExprs body) out

  | makeBuffer_fail {env : Env} {st st₁ st₂ st₃ : RuntimeState}
      {sym : Var} {baseE? elemSizeE? : Option Expr} {dimExprs : List DimExpr} {body : Stmt}
      {elemSize : Int} {baseVal? : Option RuntimeVal} {rawDims : List DimVal}
      {buf : BufferVal} :
      evalOptIntExpr rtEnv.exprFns (fun _ => true) env st elemSizeE? 0 = .ok (elemSize, st₁) →
      (match baseE? with
        | none => baseVal? = none ∧ st₂ = st₁
        | some be => ∃ bv, evalExpr rtEnv.exprFns (fun _ => true) env st₁ be = .ok (bv, st₂) ∧
            baseVal? = some bv) →
      evalDimExprs rtEnv.exprFns (fun _ => true) env st₂ dimExprs 1 DimVal.unfolded =
        .ok (rawDims, st₃) →
      buildMakeBufferVal baseVal? elemSize rawDims = .ok buf →
      buf.validate = false →
      EvalStmt rtEnv env st (.makeBuffer sym baseE? elemSizeE? dimExprs body) (.failed (-1) st₃)

  | cloneBuffer {env : Env} {st : RuntimeState} {sym src : Var} {body : Stmt}
      {srcBuf : BufferVal} {out : EvalOutcome} :
      env.lookupBuf src = some srcBuf →
      EvalStmt rtEnv (env.set sym (.buf srcBuf.clone)) st body out →
      EvalStmt rtEnv env st (.cloneBuffer sym src body) out

  | cropBuffer {env : Env} {st st₁ : RuntimeState} {sym src : Var}
      {bounds : List IntervalExpr} {body : Stmt}
      {srcBuf : BufferVal} {evalBounds : List (Option Int × Option Int)} {out : EvalOutcome} :
      env.lookupBuf src = some srcBuf →
      evalOptIntervalList rtEnv.exprFns (fun _ => true) env st bounds = .ok (evalBounds, st₁) →
      EvalStmt rtEnv (env.set sym (.buf (srcBuf.cropBuffer evalBounds))) st₁ body out →
      EvalStmt rtEnv env st (.cropBuffer sym src bounds body) out

  | cropDim {env : Env} {st st₁ : RuntimeState} {sym src : Var}
      {dim : Nat} {bounds : IntervalExpr} {body : Stmt}
      {srcBuf : BufferVal} {iv : Interval} {out : EvalOutcome} :
      env.lookupBuf src = some srcBuf →
      evalIntervalExprWithDefault rtEnv.exprFns (fun _ => true) env st bounds
        (srcBuf.dim dim).bounds = .ok (iv, st₁) →
      EvalStmt rtEnv (env.set sym (.buf (srcBuf.cropDim dim iv.min iv.max))) st₁ body out →
      EvalStmt rtEnv env st (.cropDim sym src dim bounds body) out

  | sliceBuffer {env : Env} {st st₁ : RuntimeState} {sym src : Var}
      {atCoords : List (Option Expr)} {body : Stmt}
      {srcBuf : BufferVal} {vals : List (Option Int)} {out : EvalOutcome} :
      env.lookupBuf src = some srcBuf →
      evalOptIntExprList rtEnv.exprFns (fun _ => true) env st atCoords = .ok (vals, st₁) →
      EvalStmt rtEnv (env.set sym (.buf (srcBuf.sliceBuffer vals))) st₁ body out →
      EvalStmt rtEnv env st (.sliceBuffer sym src atCoords body) out

  | sliceDim {env : Env} {st st₁ : RuntimeState} {sym src : Var}
      {dim : Nat} {atCoord : Expr} {body : Stmt}
      {srcBuf : BufferVal} {atVal : Int} {out : EvalOutcome} :
      env.lookupBuf src = some srcBuf →
      evalIntExpr rtEnv.exprFns (fun _ => true) env st atCoord = .ok (atVal, st₁) →
      EvalStmt rtEnv (env.set sym (.buf (srcBuf.sliceDim dim atVal))) st₁ body out →
      EvalStmt rtEnv env st (.sliceDim sym src dim atCoord body) out

  | transpose {env : Env} {st : RuntimeState} {sym src : Var}
      {dims : List (Option Nat)} {body : Stmt} {srcBuf : BufferVal} {out : EvalOutcome} :
      env.lookupBuf src = some srcBuf →
      EvalStmt rtEnv (env.set sym (.buf (srcBuf.transpose dims))) st body out →
      EvalStmt rtEnv env st (.transpose sym src dims body) out

  | async_seq {env : Env} {st : RuntimeState} {sym? : Option Var} {task body : Stmt}
      {outTask outBody : EvalOutcome} :
      -- Sequential fallback matching `evaluate.cc` line 649 when `pool == nullptr`.
      EvalStmt rtEnv env st task outTask →
      EvalStmt rtEnv (match sym? with | some s => env.set s (.task ⟨0⟩) | none => env)
        outTask.state body outBody →
      EvalStmt rtEnv env st (.async sym? task body) (EvalOutcome.combineAsync outTask outBody)

  | check_pass {env : Env} {st st₁ : RuntimeState} {cond : Expr} {v : RuntimeVal} :
      evalExpr rtEnv.exprFns (fun _ => true) env st cond = .ok (v, st₁) →
      v.isTruthy = true →
      EvalStmt rtEnv env st (.check cond) (.ok st₁)

  | check_fail {env : Env} {st st₁ : RuntimeState} {cond : Expr} {v : RuntimeVal} :
      evalExpr rtEnv.exprFns (fun _ => true) env st cond = .ok (v, st₁) →
      v.isTruthy = false →
      EvalStmt rtEnv env st (.check cond) (.failed 1 st₁)

/-- Sequential execution of a `block`'s statement list, short-circuiting on failure. -/
inductive EvalStmts (rtEnv : RuntimeOpEnv) :
    Env → RuntimeState → List Stmt → EvalOutcome → Prop where
  | nil (env : Env) (st : RuntimeState) :
      EvalStmts rtEnv env st [] (.ok st)
  | cons_ok {env : Env} {st st₁ : RuntimeState} {s : Stmt} {rest : List Stmt} {out : EvalOutcome} :
      EvalStmt rtEnv env st s (.ok st₁) →
      EvalStmts rtEnv env st₁ rest out →
      EvalStmts rtEnv env st (s :: rest) out
  | cons_fail {env : Env} {st st₁ : RuntimeState} {s : Stmt} {rest : List Stmt} {code : Int} :
      EvalStmt rtEnv env st s (.failed code st₁) →
      EvalStmts rtEnv env st (s :: rest) (.failed code st₁)

/-- Sequential execution of loop iterations, short-circuiting on failure. -/
inductive EvalLoopIters (rtEnv : RuntimeOpEnv) :
    Env → RuntimeState → Var → Stmt → List Int → EvalOutcome → Prop where
  | nil (env : Env) (st : RuntimeState) (sym : Var) (body : Stmt) :
      EvalLoopIters rtEnv env st sym body [] (.ok st)
  | cons_ok {env : Env} {st st₁ : RuntimeState} {sym : Var} {body : Stmt}
      {i : Int} {rest : List Int} {out : EvalOutcome} :
      EvalStmt rtEnv (env.set sym (.int i)) st body (.ok st₁) →
      EvalLoopIters rtEnv env st₁ sym body rest out →
      EvalLoopIters rtEnv env st sym body (i :: rest) out
  | cons_fail {env : Env} {st st₁ : RuntimeState} {sym : Var} {body : Stmt}
      {i : Int} {rest : List Int} {code : Int} :
      EvalStmt rtEnv (env.set sym (.int i)) st body (.failed code st₁) →
      EvalLoopIters rtEnv env st sym body (i :: rest) (.failed code st₁)

end

/-- Build the initial `Env` for executing a `Pipeline` (`pipeline::setup`). -/
def setupPipelineEnv (pipe : Pipeline) (argVals : List Int)
    (inBufs outBufs : List BufferVal) : Env :=
  let e1 := (pipe.args.zip argVals).foldl (fun e (v, x) => e.set v (.int x)) Env.empty
  let e2 := (pipe.inputs.zip inBufs).foldl (fun e (v, b) => e.set v (.buf b)) e1
  (pipe.outputs.zip outBufs).foldl (fun e (v, b) => e.set v (.buf b)) e2

/-- Top-level sequential big-step semantics for a `Pipeline`. -/
def EvalPipeline (rtEnv : RuntimeOpEnv) (pipe : Pipeline)
    (argVals : List Int) (inBufs outBufs : List BufferVal)
    (st₀ : RuntimeState) (out : EvalOutcome) : Prop :=
  argVals.length = pipe.args.length ∧
  inBufs.length = pipe.inputs.length ∧
  outBufs.length = pipe.outputs.length ∧
  EvalStmt rtEnv (setupPipelineEnv pipe argVals inBufs outBufs) st₀ pipe.body out

/-- Fuel-bounded executable reference interpreter mirroring `EvalStmt` for `#eval` / `#guard`. -/
def execStmt (rtEnv : RuntimeOpEnv) :
    Nat → Env → RuntimeState → Stmt → Except EvalError EvalOutcome
  | 0, _, _, _ => .error .outOfFuel
  | fuel + 1, env, st, s =>
    match s with
    | .nop => .ok (.ok st)
    | .callStmt opId inSyms outSyms scalarExprs _ => do
      let inBufs ← lookupBuffers env inSyms
      let outBufs ← lookupBuffers env outSyms
      let (scalars, st₁) ← evalIntExprList rtEnv.exprFns (fun _ => true) env st scalarExprs
      let cb ← match rtEnv.ops opId with
        | some f => .ok f
        | none => .error (.unknownOp opId)
      match cb inBufs outBufs scalars st₁.heap with
      | .ok h' => .ok (.ok { st₁ with heap := h' })
      | .error code => .ok (.failed code st₁)
    | .copyStmt _ src srcX dst dstX pad? => do
      let srcBuf ← match env.lookupBuf src with
        | some b => .ok b
        | none => .error (.unboundVar src)
      let dstBuf ← match env.lookupBuf dst with
        | some b => .ok b
        | none => .error (.unboundVar dst)
      let padBuf? ← match pad? with
        | none => .ok none
        | some pv =>
          match env.lookupBuf pv with
          | some pb => .ok (some pb)
          | none => .error (.unboundVar pv)
      let st' ← execCopyStmt rtEnv.exprFns (fun _ => true) env st srcBuf srcX dstBuf dstX padBuf?
      .ok (.ok st')
    | .letStmt lets body isClosure _ _ => do
      let (env₁, st₁) ← evalLetExprBindings rtEnv.exprFns (fun _ => true) env st lets
      execStmt rtEnv fuel (applyLetEnv lets env₁ isClosure) st₁ body
    | .block stmts =>
      stmts.foldlM (fun acc stmt =>
        match acc with
        | .ok curSt => execStmt rtEnv fuel env curSt stmt
        | .failed c curSt => .ok (.failed c curSt)) (.ok st)
    | .loop sym maxWorkers bounds stepE? body => do
      let (_, st₁) ← evalIntExpr rtEnv.exprFns (fun _ => true) env st maxWorkers
      let (iv, st₂) ← evalIntervalExpr rtEnv.exprFns (fun _ => true) env st₁ bounds
      let (step, st₃) ← evalOptIntExpr rtEnv.exprFns (fun _ => true) env st₂ stepE? 1
      let iters ← match loopIters iv step with
        | some xs => .ok xs
        | none => .error .invalidStep
      iters.foldlM (fun acc i =>
        match acc with
        | .ok curSt => execStmt rtEnv fuel (env.set sym (.int i)) curSt body
        | .failed c curSt => .ok (.failed c curSt)) (.ok st₃)
    | .allocate sym storage elemSizeE dimExprs body => do
      let (elemSize, st₁) ← evalIntExpr rtEnv.exprFns (fun _ => true) env st elemSizeE
      let (rawDims, st₂) ← evalDimExprs rtEnv.exprFns (fun _ => true) env st₁ dimExprs 1 DimVal.unfolded
      let finalDims := dropTrailingBroadcasts rawDims
      if elemSize < 0 || !finalDims.all (fun d => d.allocExtent ≥ 0) then
        return .failed (-1) st₂
      let (id, buf, hAlloc) := st₂.heap.alloc finalDims elemSize storage
      let out ← execStmt rtEnv fuel (env.set sym (.buf buf)) { st₂ with heap := hAlloc } body
      let finalSt := { out.state with heap := out.state.heap.freeIfAlive id }
      match out with
      | .ok _ => .ok (.ok finalSt)
      | .failed c _ => .ok (.failed c finalSt)
    | .makeBuffer sym baseE? elemSizeE? dimExprs body => do
      let (elemSize, st₁) ← evalOptIntExpr rtEnv.exprFns (fun _ => true) env st elemSizeE? 0
      let (baseVal?, st₂) ← match baseE? with
        | none => .ok (none, st₁)
        | some be => do
          let (bv, s) ← evalExpr rtEnv.exprFns (fun _ => true) env st₁ be
          .ok (some bv, s)
      let (rawDims, st₃) ← evalDimExprs rtEnv.exprFns (fun _ => true) env st₂ dimExprs 1 DimVal.unfolded
      let buf ← buildMakeBufferVal baseVal? elemSize rawDims
      if !buf.validate then
        return .failed (-1) st₃
      execStmt rtEnv fuel (env.set sym (.buf buf)) st₃ body
    | .cloneBuffer sym src body => do
      let srcBuf ← match env.lookupBuf src with
        | some b => .ok b
        | none => .error (.unboundVar src)
      execStmt rtEnv fuel (env.set sym (.buf srcBuf.clone)) st body
    | .cropBuffer sym src bounds body => do
      let srcBuf ← match env.lookupBuf src with
        | some b => .ok b
        | none => .error (.unboundVar src)
      let (evalBounds, st₁) ← evalOptIntervalList rtEnv.exprFns (fun _ => true) env st bounds
      execStmt rtEnv fuel (env.set sym (.buf (srcBuf.cropBuffer evalBounds))) st₁ body
    | .cropDim sym src dim bounds body => do
      let srcBuf ← match env.lookupBuf src with
        | some b => .ok b
        | none => .error (.unboundVar src)
      let (iv, st₁) ← evalIntervalExprWithDefault rtEnv.exprFns (fun _ => true) env st bounds
        (srcBuf.dim dim).bounds
      execStmt rtEnv fuel (env.set sym (.buf (srcBuf.cropDim dim iv.min iv.max))) st₁ body
    | .sliceBuffer sym src atCoords body => do
      let srcBuf ← match env.lookupBuf src with
        | some b => .ok b
        | none => .error (.unboundVar src)
      let (vals, st₁) ← evalOptIntExprList rtEnv.exprFns (fun _ => true) env st atCoords
      execStmt rtEnv fuel (env.set sym (.buf (srcBuf.sliceBuffer vals))) st₁ body
    | .sliceDim sym src dim atCoord body => do
      let srcBuf ← match env.lookupBuf src with
        | some b => .ok b
        | none => .error (.unboundVar src)
      let (atVal, st₁) ← evalIntExpr rtEnv.exprFns (fun _ => true) env st atCoord
      execStmt rtEnv fuel (env.set sym (.buf (srcBuf.sliceDim dim atVal))) st₁ body
    | .transpose sym src dims body => do
      let srcBuf ← match env.lookupBuf src with
        | some b => .ok b
        | none => .error (.unboundVar src)
      execStmt rtEnv fuel (env.set sym (.buf (srcBuf.transpose dims))) st body
    | .async sym? task body => do
      let outTask ← execStmt rtEnv fuel env st task
      let envBody := match sym? with
        | some v => env.set v (.task ⟨0⟩)
        | none => env
      let outBody ← execStmt rtEnv fuel envBody outTask.state body
      match outTask with
      | .failed c _ => .ok (.failed c outBody.state)
      | .ok _ => .ok outBody
    | .check cond => do
      let (v, st₁) ← evalExpr rtEnv.exprFns (fun _ => true) env st cond
      if v.isTruthy then .ok (.ok st₁) else .ok (.failed 1 st₁)

/-- Executable top-level pipeline interpreter. -/
def execPipeline (rtEnv : RuntimeOpEnv) (fuel : Nat) (pipe : Pipeline)
    (argVals : List Int) (inBufs outBufs : List BufferVal) (st₀ : RuntimeState) :
    Except EvalError EvalOutcome :=
  execStmt rtEnv fuel (setupPipelineEnv pipe argVals inBufs outBufs) st₀ pipe.body

end Slinky
