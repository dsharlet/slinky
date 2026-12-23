/-
Verified algebraic expression simplifier (`simplifyExpr`) mirroring Slinky's `simplify_rules.h`.

To ensure every rewrite—including subexpression-dropping identities (`x * 0 ↦ 0`, `x - x ↦ 0`,
`min(x, max(x, y)) ↦ x`, `select(c, x, x) ↦ x`, `x % 1 ↦ 0`, `x < x ↦ 0`)—preserves exact
`evalExpr` semantics (never suppressing `unboundVar` or `typeMismatch` errors), algebraic rules
are guarded by `isTotalIntExpr te`, a decidable static check guaranteeing pure, total integer
evaluation under any environment satisfying `IntBufEnvOk te env`.
-/

module

public import Slinky.Output.Semantics
public import Slinky.Builder.Simplify.Undef

@[expose] public section

namespace Slinky.Builder

/-! ### Section 1: Static Variable-Type Tracking (`TypeEnv` & `IntBufEnvOk`) -/

/-- Static tracking of variables known to be bound to integers or buffers in scope. -/
structure TypeEnv where
  intVars : List Var := []
  bufVars : List Var := []
  deriving Repr, DecidableEq, Inhabited

def TypeEnv.bindInt (te : TypeEnv) (v : Var) : TypeEnv :=
  { intVars := v :: te.intVars, bufVars := te.bufVars.filter (· != v) }

def TypeEnv.bindBuf (te : TypeEnv) (v : Var) : TypeEnv :=
  { intVars := te.intVars.filter (· != v), bufVars := v :: te.bufVars }

def TypeEnv.bindUnknown (te : TypeEnv) (v : Var) : TypeEnv :=
  { intVars := te.intVars.filter (· != v), bufVars := te.bufVars.filter (· != v) }

/-- Initial `TypeEnv` matching `setupPipelineEnv` binding order (`args`, then `inputs`, then `outputs`). -/
def initTypeEnv (args inputs outputs : List Var) : TypeEnv :=
  let t1 := args.foldl TypeEnv.bindInt {}
  let t2 := inputs.foldl TypeEnv.bindBuf t1
  outputs.foldl TypeEnv.bindBuf t2

/-- Invariant: every variable in `te.intVars` maps to an `.int` in `env`,
    and every variable in `te.bufVars` maps to a `.buf` in `env`. -/
structure IntBufEnvOk (te : TypeEnv) (env : Env) : Prop where
  intOk : ∀ v ∈ te.intVars, ∃ n : Int, env v = some (.int n)
  bufOk : ∀ v ∈ te.bufVars, ∃ b : BufferVal, env v = some (.buf b)

theorem intBufEnvOk_empty (env : Env) : IntBufEnvOk {} env := by
  constructor <;> (intro _ h; cases h)

theorem intBufEnvOk_bindInt {te : TypeEnv} {env : Env} (hOk : IntBufEnvOk te env)
    (v : Var) (n : Int) : IntBufEnvOk (te.bindInt v) (env.set v (.int n)) := by
  constructor
  · intro w hw
    simp only [TypeEnv.bindInt, List.mem_cons] at hw
    rcases hw with rfl | hw
    · exact ⟨n, by simp [Env.set]⟩
    · by_cases hEq : w = v
      · subst hEq; exact ⟨n, by simp [Env.set]⟩
      · simpa [Env.set, hEq] using hOk.intOk w hw
  · intro w hw
    simp only [TypeEnv.bindInt, List.mem_filter, bne_iff_ne, ne_eq] at hw
    simpa [Env.set, hw.2] using hOk.bufOk w hw.1

theorem intBufEnvOk_bindBuf {te : TypeEnv} {env : Env} (hOk : IntBufEnvOk te env)
    (v : Var) (b : BufferVal) : IntBufEnvOk (te.bindBuf v) (env.set v (.buf b)) := by
  constructor
  · intro w hw
    simp only [TypeEnv.bindBuf, List.mem_filter, bne_iff_ne, ne_eq] at hw
    simpa [Env.set, hw.2] using hOk.intOk w hw.1
  · intro w hw
    simp only [TypeEnv.bindBuf, List.mem_cons] at hw
    rcases hw with rfl | hw
    · exact ⟨b, by simp [Env.set]⟩
    · by_cases hEq : w = v
      · subst hEq; exact ⟨b, by simp [Env.set]⟩
      · simpa [Env.set, hEq] using hOk.bufOk w hw

theorem intBufEnvOk_bindUnknown {te : TypeEnv} {env : Env} (hOk : IntBufEnvOk te env)
    (v : Var) (rv : RuntimeVal) : IntBufEnvOk (te.bindUnknown v) (env.set v rv) := by
  constructor
  · intro w hw
    simp only [TypeEnv.bindUnknown, List.mem_filter, bne_iff_ne, ne_eq] at hw
    simpa [Env.set, hw.2] using hOk.intOk w hw.1
  · intro w hw
    simp only [TypeEnv.bindUnknown, List.mem_filter, bne_iff_ne, ne_eq] at hw
    simpa [Env.set, hw.2] using hOk.bufOk w hw.1

private theorem intBufEnvOk_foldl_int {vs : List Var} {ns : List Int} {te : TypeEnv} {env : Env}
    (hlen : ns.length = vs.length) (hOk : IntBufEnvOk te env) :
    IntBufEnvOk (vs.foldl TypeEnv.bindInt te)
      ((vs.zip ns).foldl (fun e (v, x) => e.set v (.int x)) env) := by
  induction vs generalizing ns te env with
  | nil => simp [hOk]
  | cons v vs ih =>
    cases ns with
    | nil => cases hlen
    | cons n ns =>
      simp only [List.length_cons, Nat.succ.injEq] at hlen
      exact ih hlen (intBufEnvOk_bindInt hOk v n)

private theorem intBufEnvOk_foldl_buf {vs : List Var} {bs : List BufferVal} {te : TypeEnv} {env : Env}
    (hlen : bs.length = vs.length) (hOk : IntBufEnvOk te env) :
    IntBufEnvOk (vs.foldl TypeEnv.bindBuf te)
      ((vs.zip bs).foldl (fun e (v, b) => e.set v (.buf b)) env) := by
  induction vs generalizing bs te env with
  | nil => simp [hOk]
  | cons v vs ih =>
    cases bs with
    | nil => cases hlen
    | cons b bs =>
      simp only [List.length_cons, Nat.succ.injEq] at hlen
      exact ih hlen (intBufEnvOk_bindBuf hOk v b)

theorem intBufEnvOk_setupPipelineEnv (pipe : Pipeline) (argVals : List Int)
    (inBufs outBufs : List BufferVal)
    (hArgs : argVals.length = pipe.args.length)
    (hIn : inBufs.length = pipe.inputs.length)
    (hOut : outBufs.length = pipe.outputs.length) :
    IntBufEnvOk (initTypeEnv pipe.args pipe.inputs pipe.outputs)
      (setupPipelineEnv pipe argVals inBufs outBufs) := by
  unfold initTypeEnv setupPipelineEnv
  exact intBufEnvOk_foldl_buf hOut
    (intBufEnvOk_foldl_buf hIn
      (intBufEnvOk_foldl_int hArgs (intBufEnvOk_empty Env.empty)))

/-! ### Section 2: Decidable Total Pure Integer Expressions (`isTotalIntExpr`) -/

/-- Decidable static check that `e` is pure and guaranteed to evaluate to an `.int` under any
    environment satisfying `IntBufEnvOk te env` (structurally recursive on `Expr`). -/
def isTotalIntExpr (te : TypeEnv) : Expr → Bool
  | .const _ => true
  | .var v => te.intVars.contains v
  | .bufField s _ => te.bufVars.contains s
  | .constBuf _ => false
  | .letE _ _ => false
  | .binOp _ a b => isTotalIntExpr te a && isTotalIntExpr te b
  | .not a => isTotalIntExpr te a
  | .select c t f => isTotalIntExpr te c && isTotalIntExpr te t && isTotalIntExpr te f
  | .intrinsic .abs [some a] => isTotalIntExpr te a
  | .intrinsic .andThen [some a, some b] => isTotalIntExpr te a && isTotalIntExpr te b
  | .intrinsic .orElse [some a, some b] => isTotalIntExpr te a && isTotalIntExpr te b
  | .intrinsic _ _ => false
  | .call _ _ => false

/-- Update `TypeEnv` after binding `v := e` in a `let` binding. -/
def updateTypeEnvForLet (te : TypeEnv) (v : Var) (e : Expr) : TypeEnv :=
  if isTotalIntExpr te e then te.bindInt v
  else match e with
    | .constBuf _ => te.bindBuf v
    | _ => te.bindUnknown v

theorem isTotalIntExpr_isPure (te : TypeEnv) :
    ∀ e : Expr, isTotalIntExpr te e = true → isPureExpr e = true
  | .const _, _ => rfl
  | .var _, _ => rfl
  | .bufField _ _, _ => rfl
  | .constBuf _, h => nomatch h
  | .letE _ _, h => nomatch h
  | .binOp _ a b, h => by
    simp only [isTotalIntExpr, Bool.and_eq_true] at h
    simp only [isPureExpr, isTotalIntExpr_isPure te a h.1, isTotalIntExpr_isPure te b h.2, Bool.and_self]
  | .not a, h => by
    simp only [isTotalIntExpr] at h
    exact isTotalIntExpr_isPure te a h
  | .select c t f, h => by
    simp only [isTotalIntExpr, Bool.and_eq_true] at h
    simp only [isPureExpr, isTotalIntExpr_isPure te c h.1.1,
      isTotalIntExpr_isPure te t h.1.2, isTotalIntExpr_isPure te f h.2, Bool.and_self]
  | .intrinsic fn args, h => by
    cases fn with
    | abs =>
      match args with
      | [some a] =>
        simp only [isTotalIntExpr] at h
        simp only [isPureExpr, isPureIntrinsic, isPureExprOptList, isTotalIntExpr_isPure te a h, Bool.and_self]
      | [] | [none] | _ :: _ :: _ => simp [isTotalIntExpr] at h
    | andThen =>
      match args with
      | [some a, some b] =>
        simp only [isTotalIntExpr, Bool.and_eq_true] at h
        simp only [isPureExpr, isPureIntrinsic, isPureExprOptList,
          isTotalIntExpr_isPure te a h.1, isTotalIntExpr_isPure te b h.2, Bool.and_self]
      | [] | [_] | none :: _ :: _ | some _ :: none :: _ | _ :: _ :: _ :: _ => simp [isTotalIntExpr] at h
    | orElse =>
      match args with
      | [some a, some b] =>
        simp only [isTotalIntExpr, Bool.and_eq_true] at h
        simp only [isPureExpr, isPureIntrinsic, isPureExprOptList,
          isTotalIntExpr_isPure te a h.1, isTotalIntExpr_isPure te b h.2, Bool.and_self]
      | [] | [_] | none :: _ :: _ | some _ :: none :: _ | _ :: _ :: _ :: _ => simp [isTotalIntExpr] at h
    | bufferAt | bufferSizeBytes | validateBuffer | free | traceBegin | traceEnd
    | semaphoreInit | semaphoreSignal | semaphoreWait | waitFor => simp [isTotalIntExpr] at h
  | .call _ _, h => nomatch h

theorem isTotalIntExpr_eval_ok {te : TypeEnv} {env : Env} (hOk : IntBufEnvOk te env)
    (fnEnv : PureExprEnv) (td : TaskId → Bool) (st : RuntimeState) :
    ∀ e : Expr, isTotalIntExpr te e = true →
      ∃ n : Int, evalExpr fnEnv td env st e = .ok (.int n, st)
  | .const c, _ => ⟨c, by simp [evalExpr]⟩
  | .var v, h => by
    simp only [isTotalIntExpr, List.contains_iff_mem] at h
    obtain ⟨n, hn⟩ := hOk.intOk v h
    exact ⟨n, by simp [evalExpr, hn]⟩
  | .bufField s fld, h => by
    simp only [isTotalIntExpr, List.contains_iff_mem] at h
    obtain ⟨b, hb⟩ := hOk.bufOk s h
    exact ⟨evalBufField b fld, by simp [evalExpr, Env.lookupBuf, hb, RuntimeVal.asBuf?]⟩
  | .constBuf _, h => nomatch h
  | .letE _ _, h => nomatch h
  | .binOp op a b, h => by
    simp only [isTotalIntExpr, Bool.and_eq_true] at h
    obtain ⟨va, ha⟩ := isTotalIntExpr_eval_ok hOk fnEnv td st a h.1
    obtain ⟨vb, hb⟩ := isTotalIntExpr_eval_ok hOk fnEnv td st b h.2
    exact ⟨evalIntBinOp op va vb, by simp [evalExpr, ha, hb, evalBinOp, bind, Except.bind]⟩
  | .not a, h => by
    simp only [isTotalIntExpr] at h
    obtain ⟨va, ha⟩ := isTotalIntExpr_eval_ok hOk fnEnv td st a h
    exact ⟨ofBool (!toBool va), by simp [evalExpr, ha, bind, Except.bind, RuntimeVal.isTruthy, toBool]⟩
  | .select c t f, h => by
    simp only [isTotalIntExpr, Bool.and_eq_true] at h
    obtain ⟨vc, hc⟩ := isTotalIntExpr_eval_ok hOk fnEnv td st c h.1.1
    obtain ⟨vt, ht⟩ := isTotalIntExpr_eval_ok hOk fnEnv td st t h.1.2
    obtain ⟨vf, hf⟩ := isTotalIntExpr_eval_ok hOk fnEnv td st f h.2
    refine ⟨if toBool vc then vt else vf, ?_⟩
    simp only [evalExpr, hc, bind, Except.bind, RuntimeVal.isTruthy, toBool]
    by_cases hB : (vc != 0) = true <;> simp [hB, ht, hf]
  | .intrinsic fn args, h => by
    cases fn with
    | abs =>
      match args with
      | [some a] =>
        simp only [isTotalIntExpr] at h
        obtain ⟨va, ha⟩ := isTotalIntExpr_eval_ok hOk fnEnv td st a h
        exact ⟨Int.ofNat va.natAbs, by simp [evalExpr, ha, bind, Except.bind]⟩
      | [] | [none] | _ :: _ :: _ => simp [isTotalIntExpr] at h
    | andThen =>
      match args with
      | [some a, some b] =>
        simp only [isTotalIntExpr, Bool.and_eq_true] at h
        obtain ⟨va, ha⟩ := isTotalIntExpr_eval_ok hOk fnEnv td st a h.1
        obtain ⟨vb, hb⟩ := isTotalIntExpr_eval_ok hOk fnEnv td st b h.2
        refine ⟨ofBool (toBool va && toBool vb), ?_⟩
        simp only [evalExpr, evalShortCircuit, ha, hb, bind, Except.bind, RuntimeVal.isTruthy, toBool]
        cases (va != 0) <;> cases (vb != 0) <;> rfl
      | [] | [_] | none :: _ :: _ | some _ :: none :: _ | _ :: _ :: _ :: _ => simp [isTotalIntExpr] at h
    | orElse =>
      match args with
      | [some a, some b] =>
        simp only [isTotalIntExpr, Bool.and_eq_true] at h
        obtain ⟨va, ha⟩ := isTotalIntExpr_eval_ok hOk fnEnv td st a h.1
        obtain ⟨vb, hb⟩ := isTotalIntExpr_eval_ok hOk fnEnv td st b h.2
        refine ⟨ofBool (toBool va || toBool vb), ?_⟩
        simp only [evalExpr, evalShortCircuit, ha, hb, bind, Except.bind, RuntimeVal.isTruthy, toBool]
        cases (va != 0) <;> cases (vb != 0) <;> rfl
      | [] | [_] | none :: _ :: _ | some _ :: none :: _ | _ :: _ :: _ :: _ => simp [isTotalIntExpr] at h
    | bufferAt | bufferSizeBytes | validateBuffer | free | traceBegin | traceEnd
    | semaphoreInit | semaphoreSignal | semaphoreWait | waitFor => simp [isTotalIntExpr] at h
  | .call _ _, h => nomatch h

theorem isTotalIntExpr_mkBoolean {te : TypeEnv} {e : Expr}
    (h : isTotalIntExpr te e = true) : isTotalIntExpr te (mkBoolean e) = true := by
  unfold mkBoolean
  split <;> first | exact h | simp [Expr.ne, isTotalIntExpr, h]

/-! ### Section 3: Algebraic Rewrite Rules (`simplify_rules.h` Parity) -/

def mkAddConst (x : Expr) (c : Int) : Expr :=
  if c == 0 then x
  else match x with
    | .const c0 => .const (c0 + c)
    | .binOp .add y (.const c0) =>
      if c0 + c == 0 then y else .binOp .add y (.const (c0 + c))
    | _ => .binOp .add x (.const c)

def mkMulConst (x : Expr) (c : Int) : Expr :=
  if c == 0 then .const 0
  else if c == 1 then x
  else match x with
    | .const c0 => .const (c0 * c)
    | .binOp .mul y (.const c0) =>
      if c0 * c == 0 then .const 0
      else if c0 * c == 1 then y
      else .binOp .mul y (.const (c0 * c))
    | _ => .binOp .mul x (.const c)

/-- Algebraic simplification of `a + b` (assumes `a, b` are total integer expressions). -/
def rewriteAdd (a b : Expr) : Expr :=
  match a, b with
  | .const c0, .const c1 => .const (c0 + c1)
  | x, .const 0 => x
  | .const 0, x => x
  | .const c0, x => mkAddConst x c0
  | .binOp .add x (.const c0), .const c1 => mkAddConst x (c0 + c1)
  | .binOp .sub x (.const c0), .const c1 => mkAddConst x (c1 - c0)
  | .binOp .sub (.const c0) x, .const c1 => .binOp .sub (.const (c0 + c1)) x
  | x, .binOp .sub y z =>
    if exprEq x z then y else .binOp .add a b
  | .binOp .sub x y, z =>
    if exprEq y z then x else .binOp .add a b
  | .binOp .mul x (.const c0), .binOp .mul y (.const c1) =>
    if exprEq x y then mkMulConst x (c0 + c1) else .binOp .add a b
  | .binOp .mul (.binOp .div x (.const c0)) (.const c1), .binOp .mod y (.const c2) =>
    if c0 != 0 && c0 == c1 && c0 == c2 && exprEq x y then x else .binOp .add a b
  | .binOp .mod y (.const c2), .binOp .mul (.binOp .div x (.const c0)) (.const c1) =>
    if c0 != 0 && c0 == c1 && c0 == c2 && exprEq x y then x else .binOp .add a b
  | .binOp .mul x (.const c0), y =>
    if exprEq x y then mkMulConst x (c0 + 1) else .binOp .add a b
  | x, .binOp .mul y (.const c0) =>
    if exprEq x y then mkMulConst x (c0 + 1) else .binOp .add a b
  | x, y =>
    if exprEq x y then mkMulConst x 2 else .binOp .add a b

/-- Algebraic simplification of `a - b` (assumes `a, b` are total integer expressions). -/
def rewriteSub (a b : Expr) : Expr :=
  if exprEq a b then .const 0
  else match a, b with
  | .const c0, .const c1 => .const (c0 - c1)
  | x, .const 0 => x
  | x, .const c0 => mkAddConst x (-c0)
  | .const 0, .binOp .sub (.const 0) x => x
  | .const 0, .binOp .sub x y => .binOp .sub y x
  | x, .binOp .sub (.const 0) y => .binOp .add x y
  | .binOp .add x (.const c0), .binOp .add y (.const c1) =>
    if exprEq x y then .const (c0 - c1) else .binOp .sub a b
  | .binOp .add x y, z =>
    if exprEq x z then y
    else if exprEq y z then x
    else .binOp .sub a b
  | x, .binOp .add y z =>
    if exprEq x y then .binOp .sub (.const 0) z
    else if exprEq x z then .binOp .sub (.const 0) y
    else .binOp .sub a b
  | .binOp .sub x y, z =>
    if exprEq x z then .binOp .sub (.const 0) y
    else .binOp .sub a b
  | x, .binOp .sub y z =>
    if exprEq x y then z else .binOp .sub a b
  | .binOp .mul x (.const c0), .binOp .mul y (.const c1) =>
    if exprEq x y then mkMulConst x (c0 - c1) else .binOp .sub a b
  | x, .binOp .mul (.binOp .div y (.const c0)) (.const c1) =>
    if c0 != 0 && c0 == c1 && exprEq x y then .binOp .mod x (.const c0) else .binOp .sub a b
  | _, _ => .binOp .sub a b

/-- Algebraic simplification of `a * b` (assumes `a, b` are total integer expressions). -/
def rewriteMul (a b : Expr) : Expr :=
  match a, b with
  | .const c0, .const c1 => .const (c0 * c1)
  | _, .const 0 => .const 0
  | .const 0, _ => .const 0
  | x, .const 1 => x
  | .const 1, x => x
  | .const c0, x => mkMulConst x c0
  | .binOp .mul x (.const c0), .const c1 => mkMulConst x (c0 * c1)
  | .binOp .add x (.const c0), .const c1 => mkAddConst (mkMulConst x c1) (c0 * c1)
  | .binOp .sub (.const 0) x, .const c0 => mkMulConst x (-c0)
  | _, _ => .binOp .mul a b

/-- Algebraic simplification of Euclidean `a / b` (`slinkyDiv`). -/
def rewriteDiv (a b : Expr) : Expr :=
  match a, b with
  | .const c0, .const c1 => .const (slinkyDiv c0 c1)
  | .const 0, _ => .const 0
  | _, .const 0 => .const 0
  | x, .const 1 => x
  | x, .const (-1) => .binOp .sub (.const 0) x
  | .binOp .mul x (.const c0), .const c1 =>
    if c1 > 0 && slinkyMod c0 c1 == 0 then mkMulConst x (slinkyDiv c0 c1)
    else if c0 == c1 && c1 != 0 then x
    else .binOp .div a b
  | .binOp .div x (.const c0), .const c1 =>
    if c0 > 0 && c1 > 0 then .binOp .div x (.const (c0 * c1)) else .binOp .div a b
  | .binOp .add (.binOp .mul x (.const c0)) (.const c1), .const c2 =>
    if c2 > 0 && slinkyMod c0 c2 == 0 then
      mkAddConst (mkMulConst x (slinkyDiv c0 c2)) (slinkyDiv c1 c2)
    else .binOp .div a b
  | .binOp .add (.binOp .mul x (.const c0)) y, .const c1 =>
    if c1 > 0 && c0 == c1 then .binOp .add x (.binOp .div y (.const c1))
    else .binOp .div a b
  | .binOp .add y (.binOp .mul x (.const c0)), .const c1 =>
    if c1 > 0 && c0 == c1 then .binOp .add x (.binOp .div y (.const c1))
    else .binOp .div a b
  | _, _ => .binOp .div a b

/-- Algebraic simplification of Euclidean `a % b` (`slinkyMod`). -/
def rewriteMod (a b : Expr) : Expr :=
  if exprEq a b then .const 0
  else match a, b with
  | .const c0, .const c1 => .const (slinkyMod c0 c1)
  | .const 0, _ => .const 0
  | _, .const 0 => .const 0
  | _, .const 1 => .const 0
  | _, .const (-1) => .const 0
  | .binOp .mul _ (.const c0), .const c1 =>
    if c1 != 0 && slinkyMod c0 c1 == 0 then .const 0 else .binOp .mod a b
  | .binOp .mod x (.const c0), .const c1 =>
    if c0 == c1 then .binOp .mod x (.const c0) else .binOp .mod a b
  | .binOp .add x (.const c0), .const c1 =>
    if c1 != 0 && slinkyMod c0 c1 == 0 then .binOp .mod x (.const c1) else .binOp .mod a b
  | .binOp .add (.binOp .mul _ (.const c0)) y, .const c1 =>
    if c1 != 0 && slinkyMod c0 c1 == 0 then .binOp .mod y (.const c1) else .binOp .mod a b
  | .binOp .add y (.binOp .mul _ (.const c0)), .const c1 =>
    if c1 != 0 && slinkyMod c0 c1 == 0 then .binOp .mod y (.const c1) else .binOp .mod a b
  | _, _ => .binOp .mod a b

/-- Algebraic simplification of `min(a, b)`. -/
def rewriteMin (a b : Expr) : Expr :=
  if exprEq a b then a
  else match a, b with
  | .const c0, .const c1 => .const (min c0 c1)
  | .const c0, x => .binOp .min x (.const c0)
  | .binOp .min x (.const c0), .const c1 => .binOp .min x (.const (min c0 c1))
  | .binOp .max _ (.const c0), .const c1 =>
    if c1 ≤ c0 then .const c1 else .binOp .min a b
  | .binOp .add x (.const c0), .binOp .add y (.const c1) =>
    if exprEq x y then mkAddConst x (min c0 c1)
    else if c0 == c1 then mkAddConst (.binOp .min x y) c0
    else .binOp .min a b
  | x, .binOp .add y (.const c0) =>
    if exprEq x y then (if 0 ≤ c0 then x else b) else .binOp .min a b
  | .binOp .add x (.const c0), y =>
    if exprEq x y then (if 0 ≤ c0 then y else a) else .binOp .min a b
  | x, .binOp .max y z =>
    if exprEq x y || exprEq x z then x else .binOp .min a b
  | .binOp .max y z, x =>
    if exprEq x y || exprEq x z then x else .binOp .min a b
  | .binOp .min x y, z =>
    if exprEq x z || exprEq y z then a else .binOp .min a b
  | z, .binOp .min x y =>
    if exprEq z x || exprEq z y then b else .binOp .min a b
  | x, .intrinsic .abs [some y] =>
    if exprEq x y then x else .binOp .min a b
  | .intrinsic .abs [some y], x =>
    if exprEq x y then x else .binOp .min a b
  | _, _ => .binOp .min a b

/-- Algebraic simplification of `max(a, b)`. -/
def rewriteMax (a b : Expr) : Expr :=
  if exprEq a b then a
  else match a, b with
  | .const c0, .const c1 => .const (max c0 c1)
  | .const c0, x => .binOp .max x (.const c0)
  | .binOp .max x (.const c0), .const c1 => .binOp .max x (.const (max c0 c1))
  | .binOp .min _ (.const c0), .const c1 =>
    if c0 ≤ c1 then .const c1 else .binOp .max a b
  | .binOp .add x (.const c0), .binOp .add y (.const c1) =>
    if exprEq x y then mkAddConst x (max c0 c1)
    else if c0 == c1 then mkAddConst (.binOp .max x y) c0
    else .binOp .max a b
  | x, .binOp .add y (.const c0) =>
    if exprEq x y then (if 0 ≤ c0 then b else x) else .binOp .max a b
  | .binOp .add x (.const c0), y =>
    if exprEq x y then (if 0 ≤ c0 then a else y) else .binOp .max a b
  | x, .binOp .min y z =>
    if exprEq x y || exprEq x z then x else .binOp .max a b
  | .binOp .min y z, x =>
    if exprEq x y || exprEq x z then x else .binOp .max a b
  | .binOp .max x y, z =>
    if exprEq x z || exprEq y z then a else .binOp .max a b
  | z, .binOp .max x y =>
    if exprEq z x || exprEq z y then b else .binOp .max a b
  | x, .intrinsic .abs [some y] =>
    if exprEq x y then b else .binOp .max a b
  | .intrinsic .abs [some y], x =>
    if exprEq x y then a else .binOp .max a b
  | _, _ => .binOp .max a b

/-- Algebraic simplification of `a < b`. -/
def rewriteLt (a b : Expr) : Expr :=
  if exprEq a b then .const 0
  else match a, b with
  | .const c0, .const c1 => .const (ofBool (c0 < c1))
  | .binOp .add x (.const c0), .const c1 => .binOp .lt x (.const (c1 - c0))
  | .const c0, .binOp .add x (.const c1) => .binOp .lt (.const (c0 - c1)) x
  | .binOp .add x (.const c0), .binOp .add y (.const c1) =>
    if exprEq x y then .const (ofBool (c0 < c1)) else .binOp .lt a b
  | x, .binOp .add y (.const c0) =>
    if exprEq x y then .const (ofBool (0 < c0)) else .binOp .lt a b
  | .binOp .add x (.const c0), y =>
    if exprEq x y then .const (ofBool (c0 < 0)) else .binOp .lt a b
  | .binOp .min _ (.const c0), .const c1 =>
    if c0 < c1 then .const 1 else .binOp .lt a b
  | .const c0, .binOp .max _ (.const c1) =>
    if c0 < c1 then .const 1 else .binOp .lt a b
  | x, .binOp .min y z =>
    if exprEq x y || exprEq x z then .const 0 else .binOp .lt a b
  | .binOp .max y z, x =>
    if exprEq x y || exprEq x z then .const 0 else .binOp .lt a b
  | .binOp .mod _ (.const c0), .const c1 =>
    if c1 ≤ 0 then .const 0
    else if 0 < c0 && c0 ≤ c1 then .const 1
    else .binOp .lt a b
  | _, _ => .binOp .lt a b

/-- Algebraic simplification of `a ≤ b`. -/
def rewriteLe (a b : Expr) : Expr :=
  if exprEq a b then .const 1
  else match a, b with
  | .const c0, .const c1 => .const (ofBool (c0 ≤ c1))
  | .binOp .add x (.const c0), .const c1 => .binOp .le x (.const (c1 - c0))
  | .const c0, .binOp .add x (.const c1) => .binOp .le (.const (c0 - c1)) x
  | .binOp .add x (.const c0), .binOp .add y (.const c1) =>
    if exprEq x y then .const (ofBool (c0 ≤ c1)) else .binOp .le a b
  | x, .binOp .add y (.const c0) =>
    if exprEq x y then .const (ofBool (0 ≤ c0)) else .binOp .le a b
  | .binOp .add x (.const c0), y =>
    if exprEq x y then .const (ofBool (c0 ≤ 0)) else .binOp .le a b
  | .binOp .min _ (.const c0), .const c1 =>
    if c0 ≤ c1 then .const 1 else .binOp .le a b
  | .const c0, .binOp .max _ (.const c1) =>
    if c0 ≤ c1 then .const 1 else .binOp .le a b
  | .binOp .min x y, z =>
    if exprEq x z || exprEq y z then .const 1 else .binOp .le a b
  | z, .binOp .max x y =>
    if exprEq z x || exprEq z y then .const 1 else .binOp .le a b
  | .const c0, .binOp .mod _ _ =>
    if c0 ≤ 0 then .const 1 else .binOp .le a b
  | _, _ => .binOp .le a b

/-- Algebraic simplification of `a == b`. -/
def rewriteEq (a b : Expr) : Expr :=
  if exprEq a b then .const 1
  else match a, b with
  | .const c0, .const c1 => .const (ofBool (c0 == c1))
  | .const c0, x => .binOp .eq x (.const c0)
  | .binOp .add x (.const c0), .const c1 => .binOp .eq x (.const (c1 - c0))
  | .binOp .add x (.const c0), .binOp .add y (.const c1) =>
    if exprEq x y then .const (ofBool (c0 == c1)) else .binOp .eq a b
  | x, .binOp .add y (.const c0) =>
    if exprEq x y then .const (ofBool (0 == c0)) else .binOp .eq a b
  | .binOp .add x (.const c0), y =>
    if exprEq x y then .const (ofBool (c0 == 0)) else .binOp .eq a b
  | .not x, .const 0 => mkBoolean x
  | .binOp .eq x y, .const 0 => .binOp .ne x y
  | .binOp .ne x y, .const 0 => .binOp .eq x y
  | _, _ => .binOp .eq a b

/-- Algebraic simplification of `a != b`. -/
def rewriteNe (a b : Expr) : Expr :=
  if exprEq a b then .const 0
  else match a, b with
  | .const c0, .const c1 => .const (ofBool (c0 != c1))
  | .const c0, x => .binOp .ne x (.const c0)
  | .binOp .add x (.const c0), .const c1 => .binOp .ne x (.const (c1 - c0))
  | .binOp .add x (.const c0), .binOp .add y (.const c1) =>
    if exprEq x y then .const (ofBool (c0 != c1)) else .binOp .ne a b
  | x, .binOp .add y (.const c0) =>
    if exprEq x y then .const (ofBool (0 != c0)) else .binOp .ne a b
  | .binOp .add x (.const c0), y =>
    if exprEq x y then .const (ofBool (c0 != 0)) else .binOp .ne a b
  | .binOp .eq x y, .const 0 => .binOp .eq x y
  | .binOp .ne x y, .const 0 => .binOp .ne x y
  | .binOp .lt x y, .const 0 => .binOp .lt x y
  | .binOp .le x y, .const 0 => .binOp .le x y
  | .not x, .const 0 => .not x
  | _, _ => .binOp .ne a b

/-- Algebraic simplification of `a && b`. -/
def rewriteAnd (a b : Expr) : Expr :=
  if exprEq a b then mkBoolean a
  else match a, b with
  | .const c0, .const c1 => .const (ofBool (toBool c0 && toBool c1))
  | .const 0, _ => .const 0
  | _, .const 0 => .const 0
  | .const _, x => mkBoolean x
  | x, .const _ => mkBoolean x
  | x, .not y => if exprEq x y then .const 0 else .binOp .and a b
  | .not x, y => if exprEq x y then .const 0 else .binOp .and a b
  | x, .binOp .or y z => if exprEq x y || exprEq x z then mkBoolean x else .binOp .and a b
  | .binOp .or y z, x => if exprEq x y || exprEq x z then mkBoolean x else .binOp .and a b
  | _, _ => .binOp .and a b

/-- Algebraic simplification of `a || b`. -/
def rewriteOr (a b : Expr) : Expr :=
  if exprEq a b then mkBoolean a
  else match a, b with
  | .const c0, .const c1 => .const (ofBool (toBool c0 || toBool c1))
  | .const 0, x => mkBoolean x
  | x, .const 0 => mkBoolean x
  | .const _, _ => .const 1
  | _, .const _ => .const 1
  | x, .not y => if exprEq x y then .const 1 else .binOp .or a b
  | .not x, y => if exprEq x y then .const 1 else .binOp .or a b
  | x, .binOp .and y z => if exprEq x y || exprEq x z then mkBoolean x else .binOp .or a b
  | .binOp .and y z, x => if exprEq x y || exprEq x z then mkBoolean x else .binOp .or a b
  | _, _ => .binOp .or a b

/-- Algebraic simplification of `!a`. -/
def rewriteNot (a : Expr) : Expr :=
  match a with
  | .const c => .const (ofBool (!toBool c))
  | .not x => mkBoolean x
  | .binOp .eq x y => .binOp .ne x y
  | .binOp .ne x y => .binOp .eq x y
  | .binOp .lt x y => .binOp .le y x
  | .binOp .le x y => .binOp .lt y x
  | _ => .not a

/-- Algebraic simplification of `select(c, t, f)`. -/
def rewriteSelect (c t f : Expr) : Expr :=
  if exprEq t f then t
  else match c with
  | .const cv => if cv != 0 then t else f
  | .not c' => .select c' f t
  | .binOp .le x y =>
    if exprEq x t && exprEq y f then .binOp .min x y
    else if exprEq y t && exprEq x f then .binOp .max x y
    else .select c t f
  | .binOp .lt x y =>
    if exprEq x t && exprEq y f then .binOp .min x y
    else if exprEq y t && exprEq x f then .binOp .max x y
    else .select c t f
  | _ => .select c t f

/-- Algebraic simplification of `abs(a)`. -/
def rewriteAbs (a : Expr) : Expr :=
  match a with
  | .const c => .const (Int.ofNat c.natAbs)
  | .intrinsic .abs [some x] => .intrinsic .abs [some x]
  | .binOp .sub (.const 0) x => .intrinsic .abs [some x]
  | _ => .intrinsic .abs [some a]

/-- Algebraic simplification of 2-argument `andThen(a, b)`. -/
def rewriteAndThen (a b : Expr) : Expr :=
  if exprEq a b then mkBoolean a
  else match a, b with
  | .const c0, .const c1 => .const (ofBool (toBool c0 && toBool c1))
  | .const 0, _ => .const 0
  | _, .const 0 => .const 0
  | .const _, x => mkBoolean x
  | x, .const _ => mkBoolean x
  | _, _ => .intrinsic .andThen [some a, some b]

/-- Algebraic simplification of 2-argument `orElse(a, b)`. -/
def rewriteOrElse (a b : Expr) : Expr :=
  if exprEq a b then mkBoolean a
  else match a, b with
  | .const c0, .const c1 => .const (ofBool (toBool c0 || toBool c1))
  | .const 0, x => mkBoolean x
  | x, .const 0 => mkBoolean x
  | .const _, _ => .const 1
  | _, .const _ => .const 1
  | _, _ => .intrinsic .orElse [some a, some b]

def simplifyBinOp (te : TypeEnv) (op : BinOp) (a b : Expr) : Expr :=
  if isTotalIntExpr te a && isTotalIntExpr te b then
    match op with
    | .add => rewriteAdd a b
    | .sub => rewriteSub a b
    | .mul => rewriteMul a b
    | .div => rewriteDiv a b
    | .mod => rewriteMod a b
    | .min => rewriteMin a b
    | .max => rewriteMax a b
    | .lt  => rewriteLt a b
    | .le  => rewriteLe a b
    | .eq  => rewriteEq a b
    | .ne  => rewriteNe a b
    | .and => rewriteAnd a b
    | .or  => rewriteOr a b
  else
    .binOp op a b

def simplifyNot (te : TypeEnv) (a : Expr) : Expr :=
  if isTotalIntExpr te a then rewriteNot a else .not a

def simplifySelect (te : TypeEnv) (c t f : Expr) : Expr :=
  if isTotalIntExpr te c && isTotalIntExpr te t && isTotalIntExpr te f then
    rewriteSelect c t f
  else
    .select c t f

def simplifyIntrinsic (te : TypeEnv) (fn : Intrinsic) (args : List (Option Expr)) : Expr :=
  match fn, args with
  | .abs, [some a] =>
    if isTotalIntExpr te a then rewriteAbs a else .intrinsic .abs [some a]
  | .andThen, [some a, some b] =>
    if isTotalIntExpr te a && isTotalIntExpr te b then rewriteAndThen a b
    else .intrinsic .andThen [some a, some b]
  | .orElse, [some a, some b] =>
    if isTotalIntExpr te a && isTotalIntExpr te b then rewriteOrElse a b
    else .intrinsic .orElse [some a, some b]
  | _, _ => .intrinsic fn args

/-! ### Section 4: Bottom-Up Expression & Metadata Simplifier -/

mutual

def simplifyExpr (te : TypeEnv) : Expr → Expr
  | .var sym => .var sym
  | .bufField sym fld => .bufField sym fld
  | .const val => .const val
  | .constBuf cb => .constBuf cb
  | .letE lets body =>
    let (lets', te') := simplifyExprLets te lets
    .letE lets' (simplifyExpr te' body)
  | .binOp op a b => simplifyBinOp te op (simplifyExpr te a) (simplifyExpr te b)
  | .not a => simplifyNot te (simplifyExpr te a)
  | .select c t f => simplifySelect te (simplifyExpr te c) (simplifyExpr te t) (simplifyExpr te f)
  | .intrinsic fn args =>
    match fn with
    | .bufferAt =>
      match args with
      | some (.var sym) :: rest =>
        .intrinsic .bufferAt (some (.var sym) :: simplifyOptExprList te rest)
      | _ => .intrinsic .bufferAt args
    | .bufferSizeBytes | .validateBuffer | .free => .intrinsic fn args
    | _ => simplifyIntrinsic te fn (simplifyOptExprList te args)
  | .call fnId args => .call fnId (simplifyExprList te args)

def simplifyExprLets (te : TypeEnv) : List (Var × Expr) → List (Var × Expr) × TypeEnv
  | [] => ([], te)
  | (v, e) :: rest =>
    let e' := simplifyExpr te e
    let te₁ := updateTypeEnvForLet te v e'
    let (rest', te₂) := simplifyExprLets te₁ rest
    ((v, e') :: rest', te₂)

def simplifyExprList (te : TypeEnv) : List Expr → List Expr
  | [] => []
  | e :: rest => simplifyExpr te e :: simplifyExprList te rest

def simplifyOptExprList (te : TypeEnv) : List (Option Expr) → List (Option Expr)
  | [] => []
  | none :: rest => none :: simplifyOptExprList te rest
  | some e :: rest => some (simplifyExpr te e) :: simplifyOptExprList te rest

end

def simplifyOptExpr (te : TypeEnv) : Option Expr → Option Expr
  | none => none
  | some e => some (simplifyExpr te e)

def simplifyIntervalExpr (te : TypeEnv) (iv : IntervalExpr) : IntervalExpr :=
  { min := simplifyOptExpr te iv.min, max := simplifyOptExpr te iv.max }

def simplifyDimExpr (te : TypeEnv) (d : DimExpr) : DimExpr :=
  { bounds := simplifyIntervalExpr te d.bounds
    stride := simplifyOptExpr te d.stride
    foldFactor := simplifyOptExpr te d.foldFactor }

end Slinky.Builder
