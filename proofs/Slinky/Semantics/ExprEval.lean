/-
Pure and effectful expression evaluation semantics.
Mirrors `eval(expr_ref, eval_context&)` and all 13 intrinsics in `slinky/runtime/evaluate.cc`.
-/

module

public import Slinky.Core.Var
public import Slinky.Core.Arithmetic
public import Slinky.Core.Interval
public import Slinky.Core.Buffer
public import Slinky.Core.Expr
public import Slinky.Semantics.Memory

@[expose] public section

namespace Slinky

/-- Environment of pure user-defined expression callbacks (`call` with `intrinsic::none`). -/
abbrev PureExprEnv := ExprFnId → List Int → Option Int

namespace PureExprEnv

def empty : PureExprEnv := fun _ _ => none

end PureExprEnv

/-- Runtime evaluation errors (undefined behavior / invalid IR / blocked synchronization).
    Distinct from non-zero status codes returned by failing `check`, `call_stmt`, or `allocate`. -/
inductive EvalError where
  | unboundVar (v : Var)
  | typeMismatch (msg : String)
  | nullBuffer (v : Var)
  | useAfterFree (id : AllocId)
  | doubleFree (id : AllocId)
  | readonlyBuffer
  | outOfBounds
  | invalidStep
  | blocked
  | badIntrinsicArgs (fn : Intrinsic)
  | unknownExprFn (id : ExprFnId)
  | unknownOp (id : OpId)
  | outOfFuel
  deriving DecidableEq, Repr

/-- Evaluate a `BufferField` projection on a `BufferVal` (`eval_variable` in `evaluate.cc`). -/
def evalBufField (b : BufferVal) : BufferField → Int
  | .rank => (b.rank : Int)
  | .elemSize => b.elemSize
  | .min d => (b.dim d).min
  | .max d => (b.dim d).max
  | .stride d => (b.dim d).stride
  | .foldFactor d => (b.dim d).foldFactor

/-- Evaluate a `BinOp` on two integers (`make_binary<T>` in `slinky/runtime/expr.h`). -/
def evalIntBinOp : BinOp → Int → Int → Int
  | .add, a, b => a + b
  | .sub, a, b => a - b
  | .mul, a, b => a * b
  | .div, a, b => slinkyDiv a b
  | .mod, a, b => slinkyMod a b
  | .min, a, b => min a b
  | .max, a, b => max a b
  | .eq,  a, b => ofBool (a == b)
  | .ne,  a, b => ofBool (a != b)
  | .lt,  a, b => ofBool (a < b)
  | .le,  a, b => ofBool (a ≤ b)
  | .and, a, b => ofBool (toBool a && toBool b)
  | .or,  a, b => ofBool (toBool a || toBool b)

/-- Evaluate a `BinOp` on `RuntimeVal`s.
    Supports pointer/buffer non-null comparison against `0` (used by `check_buffer`:
    `expr(b->sym()) != 0`), as well as logical ops on truthiness. -/
def evalBinOp (op : BinOp) (a b : RuntimeVal) : Except EvalError RuntimeVal :=
  match op, a, b with
  | _, .int x, .int y => .ok (.int (evalIntBinOp op x y))
  | .eq, .buf _, .int 0 => .ok (.int 0)
  | .eq, .int 0, .buf _ => .ok (.int 0)
  | .ne, .buf _, .int 0 => .ok (.int 1)
  | .ne, .int 0, .buf _ => .ok (.int 1)
  | .eq, .ptr p, .int 0 => .ok (.int (ofBool p.isNone))
  | .eq, .int 0, .ptr p => .ok (.int (ofBool p.isNone))
  | .ne, .ptr p, .int 0 => .ok (.int (ofBool p.isSome))
  | .ne, .int 0, .ptr p => .ok (.int (ofBool p.isSome))
  | .and, x, y => .ok (.int (ofBool (x.isTruthy && y.isTruthy)))
  | .or,  x, y => .ok (.int (ofBool (x.isTruthy || y.isTruthy)))
  | _, _, _ => .error (.typeMismatch "binary op operand type mismatch")

mutual

/-- Full expression evaluation matching `eval(expr_ref, eval_context&)` in `evaluate.cc`.
    Parameterized by `taskDone` so `wait_for` shares semantics between sequential and concurrent
    execution. -/
def evalExpr (fnEnv : PureExprEnv) (taskDone : TaskId → Bool)
    (env : Env) (st : RuntimeState) : Expr → Except EvalError (RuntimeVal × RuntimeState)
  | .var sym =>
    match env sym with
    | some v => .ok (v, st)
    | none => .error (.unboundVar sym)
  | .bufField sym field =>
    match env.lookupBuf sym with
    | some b => .ok (.int (evalBufField b field), st)
    | none => .error (.unboundVar sym)
  | .const val => .ok (.int val, st)
  | .constBuf cb => .ok (.buf (BufferVal.ofConst cb), st)
  | .letE lets body => do
    let (env', st') ← evalLetExprBindings fnEnv taskDone env st lets
    evalExpr fnEnv taskDone env' st' body
  | .binOp op a b => do
    let (va, st₁) ← evalExpr fnEnv taskDone env st a
    let (vb, st₂) ← evalExpr fnEnv taskDone env st₁ b
    let res ← evalBinOp op va vb
    .ok (res, st₂)
  | .not a => do
    let (va, st₁) ← evalExpr fnEnv taskDone env st a
    .ok (.int (ofBool (!va.isTruthy)), st₁)
  | .select cond t f => do
    let (vc, st₁) ← evalExpr fnEnv taskDone env st cond
    if vc.isTruthy then
      evalExpr fnEnv taskDone env st₁ t
    else
      evalExpr fnEnv taskDone env st₁ f
  | .call fnId args => do
    let (vals, st') ← evalIntExprList fnEnv taskDone env st args
    match fnEnv fnId vals with
    | some r => .ok (.int r, st')
    | none => .error (.unknownExprFn fnId)
  | .intrinsic fn args =>
    match fn, args with
    | .abs, [some e] => do
      let (v, st₁) ← evalExpr fnEnv taskDone env st e
      match v with
      | .int n => .ok (.int (Int.ofNat n.natAbs), st₁)
      | _ => .error (.typeMismatch "abs expects integer")
    | .abs, _ => .error (.badIntrinsicArgs .abs)

    | .andThen, xs => evalShortCircuit fnEnv taskDone env st true xs
    | .orElse, xs => evalShortCircuit fnEnv taskDone env st false xs

    | .bufferAt, some (.var sym) :: coordArgs =>
      match env.lookupBuf sym with
      | none => .error (.unboundVar sym)
      | some b => do
        let (coords, st₁) ← evalOptIntExprList fnEnv taskDone env st coordArgs
        .ok (.ptr (b.bufferAt coords), st₁)
    | .bufferAt, _ => .error (.badIntrinsicArgs .bufferAt)

    | .bufferSizeBytes, [some (.var sym)] =>
      match env.lookupBuf sym with
      | none => .ok (.int 0, st)
      | some b => .ok (.int b.sizeBytes, st)
    | .bufferSizeBytes, _ => .error (.badIntrinsicArgs .bufferSizeBytes)

    | .validateBuffer, [some (.var sym)] =>
      match env.lookupBuf sym with
      | none => .ok (.int 0, st)
      | some b => .ok (.int (ofBool b.validate), st)
    | .validateBuffer, _ => .error (.badIntrinsicArgs .validateBuffer)

    | .free, [some (.var sym)] =>
      match env.lookupBuf sym with
      | none => .error (.unboundVar sym)
      | some b =>
        match b.backing with
        | .alloc id =>
          match st.heap.free id with
          | some h' => .ok (.int 1, { st with heap := h' })
          | none => .error (.doubleFree id)
        | .const _ => .error .readonlyBuffer
        | .none => .ok (.int 1, st)
    | .free, _ => .error (.badIntrinsicArgs .free)

    | .traceBegin, [some nameE] => do
      let (nv, st₁) ← evalExpr fnEnv taskDone env st nameE
      let namePtr ← match nv with
        | .ptr p => .ok p
        | .int 0 => .ok none
        | _ => .error (.typeMismatch "trace_begin expects pointer")
      let tok := st₁.nextTraceToken
      let st₂ := { st₁ with
        trace := st₁.trace ++ [.begin namePtr tok]
        nextTraceToken := tok + 1 }
      .ok (.int (tok : Int), st₂)
    | .traceBegin, _ => .error (.badIntrinsicArgs .traceBegin)

    | .traceEnd, [some tokE] => do
      let (tv, st₁) ← evalExpr fnEnv taskDone env st tokE
      match tv with
      | .int tok =>
        let st₂ := { st₁ with trace := st₁.trace ++ [.end_ tok.toNat] }
        .ok (.int 1, st₂)
      | _ => .error (.typeMismatch "trace_end expects integer token")
    | .traceEnd, _ => .error (.badIntrinsicArgs .traceEnd)

    | .semaphoreInit, [some semE, countE?] => do
      let (sv, st₁) ← evalExpr fnEnv taskDone env st semE
      let ptr ← match sv with
        | .ptr (some p) => .ok p
        | _ => .error (.typeMismatch "semaphore_init expects non-null pointer")
      let (cnt, st₂) ← match countE? with
        | none => .ok (0, st₁)
        | some ce => do
          let (cv, st') ← evalExpr fnEnv taskDone env st₁ ce
          match cv with
          | .int n => .ok (n, st')
          | _ => .error (.typeMismatch "semaphore_init count expects integer")
      .ok (.int 1, { st₂ with sems := st₂.sems.set ptr cnt })
    | .semaphoreInit, _ => .error (.badIntrinsicArgs .semaphoreInit)

    | .semaphoreSignal, xs => do
      let (pairs, st₁) ← evalSemPairs fnEnv taskDone env st .semaphoreSignal xs
      let sems' := pairs.foldl (fun s (p, c) => s.add p c) st₁.sems
      .ok (.int 1, { st₁ with sems := sems' })

    | .semaphoreWait, xs => do
      let (pairs, st₁) ← evalSemPairs fnEnv taskDone env st .semaphoreWait xs
      -- Atomic all-or-nothing check matching `evaluate.cc` lines 339-346.
      if pairs.all (fun (p, c) => st₁.sems p ≥ c) then
        let sems' := pairs.foldl (fun s (p, c) => s.add p (-c)) st₁.sems
        .ok (.int 1, { st₁ with sems := sems' })
      else
        .error .blocked

    | .waitFor, [] => .error (.badIntrinsicArgs .waitFor)
    | .waitFor, xs => do
      let (n, st₁) ← evalWaitForArgs fnEnv taskDone env st xs
      .ok (.int (n : Int), st₁)
termination_by e => sizeOf e

def evalLetExprBindings (fnEnv : PureExprEnv) (taskDone : TaskId → Bool)
    (env : Env) (st : RuntimeState) :
    List (Var × Expr) → Except EvalError (Env × RuntimeState)
  | [] => .ok (env, st)
  | (v, e) :: rest => do
    let (val, st₁) ← evalExpr fnEnv taskDone env st e
    evalLetExprBindings fnEnv taskDone (env.set v val) st₁ rest
termination_by lets => sizeOf lets

def evalIntExprList (fnEnv : PureExprEnv) (taskDone : TaskId → Bool)
    (env : Env) (st : RuntimeState) :
    List Expr → Except EvalError (List Int × RuntimeState)
  | [] => .ok ([], st)
  | e :: rest => do
    let (v, st₁) ← evalExpr fnEnv taskDone env st e
    match v with
    | .int n =>
      let (ns, st₂) ← evalIntExprList fnEnv taskDone env st₁ rest
      .ok (n :: ns, st₂)
    | _ => .error (.typeMismatch "expected integer argument")
termination_by args => sizeOf args

def evalOptIntExprList (fnEnv : PureExprEnv) (taskDone : TaskId → Bool)
    (env : Env) (st : RuntimeState) :
    List (Option Expr) → Except EvalError (List (Option Int) × RuntimeState)
  | [] => .ok ([], st)
  | none :: rest => do
    let (ns, st₁) ← evalOptIntExprList fnEnv taskDone env st rest
    .ok (none :: ns, st₁)
  | some e :: rest => do
    let (v, st₁) ← evalExpr fnEnv taskDone env st e
    match v with
    | .int n =>
      let (ns, st₂) ← evalOptIntExprList fnEnv taskDone env st₁ rest
      .ok (some n :: ns, st₂)
    | _ => .error (.typeMismatch "expected integer coordinate")
termination_by args => sizeOf args

def evalShortCircuit (fnEnv : PureExprEnv) (taskDone : TaskId → Bool)
    (env : Env) (st : RuntimeState) (isAnd : Bool) :
    List (Option Expr) → Except EvalError (RuntimeVal × RuntimeState)
  | [] => .ok (.int (ofBool isAnd), st)
  | some e :: rest => do
    let (v, st₁) ← evalExpr fnEnv taskDone env st e
    if isAnd && !v.isTruthy then
      .ok (.int 0, st₁)
    else if !isAnd && v.isTruthy then
      .ok (.int 1, st₁)
    else
      evalShortCircuit fnEnv taskDone env st₁ isAnd rest
  | none :: _ => .error (.badIntrinsicArgs (if isAnd then .andThen else .orElse))
termination_by args => sizeOf args

def evalSemPairs (fnEnv : PureExprEnv) (taskDone : TaskId → Bool)
    (env : Env) (st : RuntimeState) (fn : Intrinsic) :
    List (Option Expr) → Except EvalError (List (BufPtr × Int) × RuntimeState)
  | [] => .ok ([], st)
  | some semE :: countE? :: rest => do
    let (sv, st₁) ← evalExpr fnEnv taskDone env st semE
    let ptr ← match sv with
      | .ptr (some p) => .ok p
      | _ => .error (.typeMismatch "semaphore expects non-null pointer")
    let (cnt, st₂) ← match countE? with
      | none => .ok (1, st₁)
      | some ce => do
        let (cv, st') ← evalExpr fnEnv taskDone env st₁ ce
        match cv with
        | .int n => .ok (n, st')
        | _ => .error (.typeMismatch "semaphore count expects integer")
    let (more, st₃) ← evalSemPairs fnEnv taskDone env st₂ fn rest
    .ok ((ptr, cnt) :: more, st₃)
  | _ => .error (.badIntrinsicArgs fn)
termination_by args => sizeOf args

def evalWaitForArgs (fnEnv : PureExprEnv) (taskDone : TaskId → Bool)
    (env : Env) (st : RuntimeState) :
    List (Option Expr) → Except EvalError (Nat × RuntimeState)
  | [] => .ok (0, st)
  | some e :: rest => do
    let (v, st₁) ← evalExpr fnEnv taskDone env st e
    match v with
    | .task tid =>
      if taskDone tid then
        let (n, st₂) ← evalWaitForArgs fnEnv taskDone env st₁ rest
        .ok (n + 1, st₂)
      else
        .error .blocked
    | .int 0 =>
      let (n, st₂) ← evalWaitForArgs fnEnv taskDone env st₁ rest
      .ok (n + 1, st₂)
    | _ => .error (.typeMismatch "wait_for expects task handle")
  | none :: _ => .error (.badIntrinsicArgs .waitFor)
termination_by args => sizeOf args

end

/-- Evaluate an expression expecting an integer result. -/
def evalIntExpr (fnEnv : PureExprEnv) (taskDone : TaskId → Bool)
    (env : Env) (st : RuntimeState) (e : Expr) : Except EvalError (Int × RuntimeState) := do
  let (v, st') ← evalExpr fnEnv taskDone env st e
  match v with
  | .int n => .ok (n, st')
  | _ => .error (.typeMismatch "expected integer expression")

/-- Evaluate an optional integer expression, returning `defaultVal` when `none`. -/
def evalOptIntExpr (fnEnv : PureExprEnv) (taskDone : TaskId → Bool)
    (env : Env) (st : RuntimeState) (e? : Option Expr) (defaultVal : Int) :
    Except EvalError (Int × RuntimeState) :=
  match e? with
  | some e => evalIntExpr fnEnv taskDone env st e
  | none => .ok (defaultVal, st)

/-- Evaluate a fully defined `IntervalExpr` (`eval(interval_expr, ctx)`). -/
def evalIntervalExpr (fnEnv : PureExprEnv) (taskDone : TaskId → Bool)
    (env : Env) (st : RuntimeState) (iv : IntervalExpr) :
    Except EvalError (Interval × RuntimeState) :=
  match iv.min, iv.max with
  | some loE, some hiE => do
    let (lo, st₁) ← evalIntExpr fnEnv taskDone env st loE
    let (hi, st₂) ← evalIntExpr fnEnv taskDone env st₁ hiE
    .ok (⟨lo, hi⟩, st₂)
  | _, _ => .error (.typeMismatch "unbounded interval cannot be evaluated without defaults")

/-- Evaluate an `IntervalExpr` with fallback bounds (`eval(interval_expr, def, ctx)`). -/
def evalIntervalExprWithDefault (fnEnv : PureExprEnv) (taskDone : TaskId → Bool)
    (env : Env) (st : RuntimeState) (iv : IntervalExpr) (defIv : Interval) :
    Except EvalError (Interval × RuntimeState) := do
  let (lo, st₁) ← evalOptIntExpr fnEnv taskDone env st iv.min defIv.min
  let (hi, st₂) ← evalOptIntExpr fnEnv taskDone env st₁ iv.max defIv.max
  .ok (⟨lo, hi⟩, st₂)

/-- Evaluate an `IntervalExpr` to optional bounds (for `crop_buffer`). -/
def evalOptIntervalExpr (fnEnv : PureExprEnv) (taskDone : TaskId → Bool)
    (env : Env) (st : RuntimeState) (iv : IntervalExpr) :
    Except EvalError ((Option Int × Option Int) × RuntimeState) := do
  let (lo?, st₁) ← match iv.min with
    | some e => do
      let (v, s) ← evalIntExpr fnEnv taskDone env st e
      .ok (some v, s)
    | none => .ok (none, st)
  let (hi?, st₂) ← match iv.max with
    | some e => do
      let (v, s) ← evalIntExpr fnEnv taskDone env st₁ e
      .ok (some v, s)
    | none => .ok (none, st₁)
  .ok ((lo?, hi?), st₂)

/-- Evaluate a `DimExpr` using defaults for omitted `stride` and `foldFactor`. -/
def evalDimExpr (fnEnv : PureExprEnv) (taskDone : TaskId → Bool)
    (env : Env) (st : RuntimeState) (d : DimExpr)
    (defaultStride : Int := 1) (defaultFold : Int := DimVal.unfolded) :
    Except EvalError (DimVal × RuntimeState) := do
  let (iv, st₁) ← evalIntervalExpr fnEnv taskDone env st d.bounds
  let (stride, st₂) ← evalOptIntExpr fnEnv taskDone env st₁ d.stride defaultStride
  let (fold, st₃) ← evalOptIntExpr fnEnv taskDone env st₂ d.foldFactor defaultFold
  .ok (⟨iv.min, iv.max, stride, fold⟩, st₃)

/-- Evaluate a list of `DimExpr`s in order. -/
def evalDimExprs (fnEnv : PureExprEnv) (taskDone : TaskId → Bool)
    (env : Env) (st : RuntimeState) (dims : List DimExpr)
    (defaultStride : Int := 1) (defaultFold : Int := DimVal.unfolded) :
    Except EvalError (List DimVal × RuntimeState) :=
  dims.foldlM (fun (acc, s) d => do
    let (dv, s') ← evalDimExpr fnEnv taskDone env s d defaultStride defaultFold
    .ok (acc ++ [dv], s')) ([], st)

/-- Pure expression evaluation against a read-only `Env` (used in Input IR specs & bounds). -/
def evalPureExpr (fnEnv : PureExprEnv) (env : Env) (e : Expr) : Except EvalError RuntimeVal :=
  (evalExpr fnEnv (fun _ => false) env {} e).map Prod.fst

def evalPureInt (fnEnv : PureExprEnv) (env : Env) (e : Expr) : Except EvalError Int := do
  match ← evalPureExpr fnEnv env e with
  | .int n => .ok n
  | _ => .error (.typeMismatch "expected pure integer")

def evalPureInterval (fnEnv : PureExprEnv) (env : Env) (iv : IntervalExpr) :
    Except EvalError (Option Int × Option Int) := do
  let lo? ← match iv.min with
    | some e => (evalPureInt fnEnv env e).map some
    | none => .ok none
  let hi? ← match iv.max with
    | some e => (evalPureInt fnEnv env e).map some
    | none => .ok none
  .ok (lo?, hi?)

def evalPureBox (fnEnv : PureExprEnv) (env : Env) (box : BoxExpr) :
    Except EvalError (List (Option Int × Option Int)) :=
  box.mapM (evalPureInterval fnEnv env)

end Slinky
