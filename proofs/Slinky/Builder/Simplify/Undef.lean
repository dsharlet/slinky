/-
Structural equality for `Expr`/`IntervalExpr`/`DimExpr` and relational `undef` (finite unknown
integer) semantics mirroring Slinky's `expr()` value semantics:

- Defined value expressions (`Expr`) never contain undefined sub-operands.
- `Option Expr` models nullable `expr()`, where `none` (`undef`) denotes an arbitrary finite `Int`.
- Smart value constructors (`mkBinOpU`, `mkNotU`, `mkSelectU`, `mkAbsU`, `mkAndThenU`, `mkOrElseU`,
  `mkLetEU`) fold constant-invariant absorbing operations (`0 * undef ↦ 0`, `undef % 1 ↦ 0`,
  `false && undef ↦ false`, `true || undef ↦ true`, `select(undef, a, a) ↦ a`, etc.) and
  soundly over-approximate all other undefined combinations to `none`.
-/

module

public import Slinky.Semantics.ExprEval
public import Slinky.Builder.Fresh

@[expose] public section

namespace Slinky.Builder

/-! ### Section 1: Decidable Structural Equality for `Expr`, `IntervalExpr`, `DimExpr` -/

mutual

def exprEq : Expr → Expr → Bool
  | .var a, .var b => a == b
  | .bufField s₁ f₁, .bufField s₂ f₂ => s₁ == s₂ && f₁ == f₂
  | .const a, .const b => a == b
  | .constBuf a, .constBuf b => a == b
  | .letE l₁ b₁, .letE l₂ b₂ => exprLetsEq l₁ l₂ && exprEq b₁ b₂
  | .binOp o₁ a₁ b₁, .binOp o₂ a₂ b₂ => o₁ == o₂ && exprEq a₁ a₂ && exprEq b₁ b₂
  | .not a, .not b => exprEq a b
  | .select c₁ t₁ f₁, .select c₂ t₂ f₂ => exprEq c₁ c₂ && exprEq t₁ t₂ && exprEq f₁ f₂
  | .intrinsic fn₁ a₁, .intrinsic fn₂ a₂ => fn₁ == fn₂ && optExprListEq a₁ a₂
  | .call fn₁ a₁, .call fn₂ a₂ => fn₁ == fn₂ && exprListEq a₁ a₂
  | _, _ => false

def exprLetsEq : List (Var × Expr) → List (Var × Expr) → Bool
  | [], [] => true
  | (v₁, e₁) :: r₁, (v₂, e₂) :: r₂ => v₁ == v₂ && exprEq e₁ e₂ && exprLetsEq r₁ r₂
  | _, _ => false

def exprListEq : List Expr → List Expr → Bool
  | [], [] => true
  | a :: r₁, b :: r₂ => exprEq a b && exprListEq r₁ r₂
  | _, _ => false

def optExprListEq : List (Option Expr) → List (Option Expr) → Bool
  | [], [] => true
  | none :: r₁, none :: r₂ => optExprListEq r₁ r₂
  | some a :: r₁, some b :: r₂ => exprEq a b && optExprListEq r₁ r₂
  | _, _ => false

end

def optExprEq : Option Expr → Option Expr → Bool
  | none, none => true
  | some a, some b => exprEq a b
  | _, _ => false

def intervalExprEq (a b : IntervalExpr) : Bool :=
  optExprEq a.min b.min && optExprEq a.max b.max

def dimExprEq (a b : DimExpr) : Bool :=
  intervalExprEq a.bounds b.bounds && optExprEq a.stride b.stride && optExprEq a.foldFactor b.foldFactor

private theorem exprEq_iff_all :
    ∀ n : Nat,
      (∀ a b : Expr, sizeOf a ≤ n → (exprEq a b = true ↔ a = b)) ∧
      (∀ a b : List (Var × Expr), sizeOf a ≤ n → (exprLetsEq a b = true ↔ a = b)) ∧
      (∀ a b : List Expr, sizeOf a ≤ n → (exprListEq a b = true ↔ a = b)) ∧
      (∀ a b : List (Option Expr), sizeOf a ≤ n → (optExprListEq a b = true ↔ a = b)) := by
  intro n
  induction n using Nat.strong_induction_on with
  | ind n ih =>
    refine ⟨?_, ?_, ?_, ?_⟩
    · intro a b hle
      cases a with
      | var v1 => cases b <;> simp only [exprEq, beq_iff_eq, reduceCtorEq, Bool.false_eq_true, Expr.var.injEq]
      | bufField s1 f1 =>
        cases b <;> simp only [exprEq, Bool.and_eq_true, beq_iff_eq, reduceCtorEq, Bool.false_eq_true, Expr.bufField.injEq]
      | const c1 => cases b <;> simp only [exprEq, beq_iff_eq, reduceCtorEq, Bool.false_eq_true, Expr.const.injEq]
      | constBuf c1 => cases b <;> simp only [exprEq, beq_iff_eq, reduceCtorEq, Bool.false_eq_true, Expr.constBuf.injEq]
      | letE l1 b1 =>
        cases b with
        | letE l2 b2 =>
          simp only [exprEq, Bool.and_eq_true, Expr.letE.injEq]
          rw [(ih (sizeOf l1) (by simp at hle; omega)).2.1 l1 l2 le_rfl,
              (ih (sizeOf b1) (by simp at hle; omega)).1 b1 b2 le_rfl]
        | _ => simp only [exprEq, reduceCtorEq, Bool.false_eq_true]
      | binOp o1 a1 b1 =>
        cases b with
        | binOp o2 a2 b2 =>
          simp only [exprEq, Bool.and_eq_true, beq_iff_eq, Expr.binOp.injEq, and_assoc]
          rw [(ih (sizeOf a1) (by simp at hle; omega)).1 a1 a2 le_rfl,
              (ih (sizeOf b1) (by simp at hle; omega)).1 b1 b2 le_rfl]
        | _ => simp only [exprEq, reduceCtorEq, Bool.false_eq_true]
      | not a1 =>
        cases b with
        | not a2 =>
          simp only [exprEq, Expr.not.injEq]
          exact (ih (sizeOf a1) (by simp at hle; omega)).1 a1 a2 le_rfl
        | _ => simp only [exprEq, reduceCtorEq, Bool.false_eq_true]
      | select c1 t1 f1 =>
        cases b with
        | select c2 t2 f2 =>
          simp only [exprEq, Bool.and_eq_true, Expr.select.injEq, and_assoc]
          rw [(ih (sizeOf c1) (by simp at hle; omega)).1 c1 c2 le_rfl,
              (ih (sizeOf t1) (by simp at hle; omega)).1 t1 t2 le_rfl,
              (ih (sizeOf f1) (by simp at hle; omega)).1 f1 f2 le_rfl]
        | _ => simp only [exprEq, reduceCtorEq, Bool.false_eq_true]
      | intrinsic fn1 a1 =>
        cases b with
        | intrinsic fn2 a2 =>
          simp only [exprEq, Bool.and_eq_true, beq_iff_eq, Expr.intrinsic.injEq]
          rw [(ih (sizeOf a1) (by simp at hle; omega)).2.2.2 a1 a2 le_rfl]
        | _ => simp only [exprEq, reduceCtorEq, Bool.false_eq_true]
      | call fn1 a1 =>
        cases b with
        | call fn2 a2 =>
          simp only [exprEq, Bool.and_eq_true, beq_iff_eq, Expr.call.injEq]
          rw [(ih (sizeOf a1) (by simp at hle; omega)).2.2.1 a1 a2 le_rfl]
        | _ => simp only [exprEq, reduceCtorEq, Bool.false_eq_true]
    · intro a b hle
      cases a with
      | nil => cases b <;> simp [exprLetsEq]
      | cons p1 r1 =>
        cases b with
        | nil => simp [exprLetsEq]
        | cons p2 r2 =>
          rcases p1 with ⟨v1, e1⟩; rcases p2 with ⟨v2, e2⟩
          simp only [exprLetsEq, Bool.and_eq_true, beq_iff_eq]
          have h1 := (ih _ (by simp at hle; omega)).1 e1 e2 le_rfl
          have h2 := (ih _ (by simp at hle; omega)).2.1 r1 r2 le_rfl
          rw [h1, h2]; exact ⟨fun ⟨⟨hv, he⟩, hr⟩ => by rw [hv, he, hr], fun h => by cases h; exact ⟨⟨rfl, rfl⟩, rfl⟩⟩
    · intro a b hle
      cases a with
      | nil => cases b <;> simp [exprListEq]
      | cons e1 r1 =>
        cases b with
        | nil => simp [exprListEq]
        | cons e2 r2 =>
          simp only [exprListEq, Bool.and_eq_true]
          have h1 := (ih _ (by simp at hle; omega)).1 e1 e2 le_rfl
          have h2 := (ih _ (by simp at hle; omega)).2.2.1 r1 r2 le_rfl
          rw [h1, h2]; exact ⟨fun ⟨he, hr⟩ => by rw [he, hr], fun h => by cases h; exact ⟨rfl, rfl⟩⟩
    · intro a b hle
      cases a with
      | nil => cases b <;> simp [optExprListEq]
      | cons o1 r1 =>
        cases b with
        | nil => simp [optExprListEq]
        | cons o2 r2 =>
          cases o1 with
          | none =>
            cases o2 with
            | none =>
              simp only [optExprListEq, List.cons.injEq, true_and]
              exact (ih (sizeOf r1) (by simp at hle; omega)).2.2.2 r1 r2 le_rfl
            | some e2 => simp only [optExprListEq, List.cons.injEq, reduceCtorEq, false_and, Bool.false_eq_true]
          | some e1 =>
            cases o2 with
            | none => simp only [optExprListEq, List.cons.injEq, reduceCtorEq, false_and, Bool.false_eq_true]
            | some e2 =>
              simp only [optExprListEq, Bool.and_eq_true, List.cons.injEq, Option.some.injEq]
              rw [(ih (sizeOf e1) (by simp at hle; omega)).1 e1 e2 le_rfl,
                  (ih (sizeOf r1) (by simp at hle; omega)).2.2.2 r1 r2 le_rfl]

theorem exprEq_iff (a b : Expr) : exprEq a b = true ↔ a = b :=
  (exprEq_iff_all (sizeOf a)).1 a b le_rfl

theorem exprEq_refl (a : Expr) : exprEq a a = true :=
  (exprEq_iff a a).mpr rfl

theorem optExprEq_iff (a b : Option Expr) : optExprEq a b = true ↔ a = b := by
  cases a <;> cases b <;> simp [optExprEq, exprEq_iff]

theorem intervalExprEq_iff (a b : IntervalExpr) : intervalExprEq a b = true ↔ a = b := by
  cases a; cases b; simp [intervalExprEq, optExprEq_iff]

theorem dimExprEq_iff (a b : DimExpr) : dimExprEq a b = true ↔ a = b := by
  cases a; cases b; simp [dimExprEq, intervalExprEq_iff, optExprEq_iff, and_assoc]

theorem exprListEq_iff (a b : List Expr) : exprListEq a b = true ↔ a = b :=
  (exprEq_iff_all (sizeOf a)).2.2.1 a b le_rfl

theorem optExprListEq_iff (a b : List (Option Expr)) : optExprListEq a b = true ↔ a = b :=
  (exprEq_iff_all (sizeOf a)).2.2.2 a b le_rfl

/-! ### Section 2: Relational `undef` Semantics (`OptExprDenotes`) -/

/-- Relational denotation of a nullable expression (`none` = `undef`, denoting any finite `Int`;
    `some e` = exact pure evaluation via `evalPureExpr`). -/
def OptExprDenotes (fnEnv : PureExprEnv) (env : Env) : Option Expr → RuntimeVal → Prop
  | none,   .int _ => True
  | none,   _      => False
  | some e, v      => evalPureExpr fnEnv env e = .ok v

/-- Integer specialization of `OptExprDenotes`. -/
def OptExprDenotesInt (fnEnv : PureExprEnv) (env : Env) (oe : Option Expr) (n : Int) : Prop :=
  OptExprDenotes fnEnv env oe (.int n)

theorem optExprDenotesInt_none (fnEnv : PureExprEnv) (env : Env) (n : Int) :
    OptExprDenotesInt fnEnv env none n := trivial

theorem optExprDenotesInt_some_iff (fnEnv : PureExprEnv) (env : Env) (e : Expr) (n : Int) :
    OptExprDenotesInt fnEnv env (some e) n ↔ evalPureInt fnEnv env e = .ok n := by
  unfold OptExprDenotesInt OptExprDenotes evalPureInt
  cases h : evalPureExpr fnEnv env e with
  | error _ => simp [h, bind, Except.bind]
  | ok rv => cases rv <;> simp [h, bind, Except.bind]

/-- A nullable expression `rhs` soundly over-approximates a relational value set `P`
    (every finite integer value in `P` is denoted by `rhs`). -/
def OptExprSound (fnEnv : PureExprEnv) (env : Env) (P : Int → Prop) (rhs : Option Expr) : Prop :=
  ∀ n : Int, P n → OptExprDenotesInt fnEnv env rhs n

/-- Exact set equality between a relational value set `P` and `OptExprDenotesInt rhs`. -/
def OptExprExact (fnEnv : PureExprEnv) (env : Env) (P : Int → Prop) (rhs : Option Expr) : Prop :=
  ∀ n : Int, P n ↔ OptExprDenotesInt fnEnv env rhs n

/-! ### Section 3: Smart `undef`-Aware Value Constructors (Exact Parity with Slinky `undef`) -/

def asConstInt? : Option Expr → Option Int
  | some (.const c) => some c
  | _ => none

/-- Canonical boolean expression (`x != 0`). -/
def mkBoolean (e : Expr) : Expr :=
  match e with
  | .const c => .const (ofBool (toBool c))
  | .binOp .eq _ _ | .binOp .ne _ _ | .binOp .lt _ _ | .binOp .le _ _
  | .binOp .and _ _ | .binOp .or _ _ | .not _ => e
  | _ => .ne e (.const 0)

/-- `undef`-aware binary operator constructor mirroring `simplify_exprs.cc`. -/
def mkBinOpU (op : BinOp) (a b : Option Expr) : Option Expr :=
  match op with
  | .mul =>
    if asConstInt? a == some 0 || asConstInt? b == some 0 then some (.const 0)
    else match a, b with
      | some ea, some eb => some (.binOp .mul ea eb)
      | _, _ => none
  | .div =>
    if asConstInt? a == some 0 || asConstInt? b == some 0 then some (.const 0)
    else match a, b with
      | some ea, some eb => some (.binOp .div ea eb)
      | _, _ => none
  | .mod =>
    if asConstInt? a == some 0 || asConstInt? b == some 0 ||
       asConstInt? b == some 1 || asConstInt? b == some (-1) then some (.const 0)
    else match a, b with
      | some ea, some eb => some (.binOp .mod ea eb)
      | _, _ => none
  | .and =>
    if asConstInt? a == some 0 || asConstInt? b == some 0 then some (.const 0)
    else match a, b with
      | some ea, some eb => some (.binOp .and ea eb)
      | _, _ => none
  | .or =>
    match asConstInt? a, asConstInt? b with
    | some ca, _ =>
      if ca != 0 then some (.const 1)
      else match a, b with
        | some ea, some eb => some (.binOp .or ea eb)
        | _, _ => none
    | _, some cb =>
      if cb != 0 then some (.const 1)
      else match a, b with
        | some ea, some eb => some (.binOp .or ea eb)
        | _, _ => none
    | none, none =>
      match a, b with
      | some ea, some eb => some (.binOp .or ea eb)
      | _, _ => none
  | _ =>
    match a, b with
    | some ea, some eb => some (.binOp op ea eb)
    | _, _ => none

/-- `undef`-aware logical negation. -/
def mkNotU : Option Expr → Option Expr
  | some a => some (.not a)
  | none => none

/-- `undef`-aware `abs`. -/
def mkAbsU : Option Expr → Option Expr
  | some a => some (.abs a)
  | none => none

/-- `undef`-aware `select(c, t, f)`:
    - `select(c ≠ 0, t, f) ↦ t`
    - `select(0, t, f) ↦ f`
    - `select(undef, a, a) ↦ a` (when `a` is defined)
    - `select(c, undef, a)` / `select(c, a, undef)` for non-constant `c` ↦ `undef`. -/
def mkSelectU (c t f : Option Expr) : Option Expr :=
  match asConstInt? c with
  | some cv => if cv != 0 then t else f
  | none =>
    match c with
    | none =>
      match t, f with
      | some et, some ef => if exprEq et ef then some et else none
      | _, _ => none
    | some ec =>
      match t, f with
      | some et, some ef => some (.select ec et ef)
      | _, _ => none

/-- `undef`-aware `and_then(a, b)`: `and_then(false, u) ↦ false`, `and_then(true, b) ↦ bool(b)`. -/
def mkAndThenU (a b : Option Expr) : Option Expr :=
  match asConstInt? a with
  | some ca =>
    if ca == 0 then some (.const 0)
    else b.map mkBoolean
  | none =>
    match a, b with
    | some ea, some eb => some (.andThen [ea, eb])
    | _, _ => none

/-- `undef`-aware `or_else(a, b)`: `or_else(true, u) ↦ true`, `or_else(false, b) ↦ bool(b)`. -/
def mkOrElseU (a b : Option Expr) : Option Expr :=
  match asConstInt? a with
  | some ca =>
    if ca != 0 then some (.const 1)
    else b.map mkBoolean
  | none =>
    match a, b with
    | some ea, some eb => some (.orElse [ea, eb])
    | _, _ => none

/-! ### Section 4: Soundness Proofs for All `undef` Rules -/

def optIsPure : Option Expr → Bool
  | none => true
  | some e => isPureExpr e

private theorem evalPureInt_of_pure_eval {fnEnv : PureExprEnv} {env : Env} {e : Expr} {n : Int}
    (hP : isPureExpr e = true) (h : evalPureInt fnEnv env e = .ok n) :
    evalExpr fnEnv (fun _ => false) env {} e = .ok (.int n, {}) := by
  rw [evalExpr_eq_evalPureExpr hP]
  unfold evalPureInt at h
  cases hE : evalPureExpr fnEnv env e with
  | error _ => simp [hE, bind, Except.bind] at h
  | ok rv =>
    cases rv <;> simp [hE, bind, Except.bind] at h
    subst h; rfl

private theorem evalPureInt_of_evalExpr {fnEnv : PureExprEnv} {env : Env} {e : Expr} {n : Int}
    {st : RuntimeState} (h : evalExpr fnEnv (fun _ => false) env {} e = .ok (.int n, st)) :
    evalPureInt fnEnv env e = .ok n := by
  simp [evalPureInt, evalPureExpr, h, Except.map, bind, Except.bind]

private theorem evalPureInt_binOp_pure {fnEnv : PureExprEnv} {env : Env} {op : BinOp}
    {ea eb : Expr} {va vb : Int}
    (hPa : isPureExpr ea = true) (hPb : isPureExpr eb = true)
    (ha : evalPureInt fnEnv env ea = .ok va)
    (hb : evalPureInt fnEnv env eb = .ok vb) :
    evalPureInt fnEnv env (.binOp op ea eb) = .ok (evalIntBinOp op va vb) := by
  apply evalPureInt_of_evalExpr (st := {})
  simp only [evalExpr, evalPureInt_of_pure_eval hPa ha, evalPureInt_of_pure_eval hPb hb,
    bind, Except.bind, evalBinOp]

private theorem evalPureInt_not_pure {fnEnv : PureExprEnv} {env : Env} {ea : Expr} {va : Int}
    (hPa : isPureExpr ea = true) (ha : evalPureInt fnEnv env ea = .ok va) :
    evalPureInt fnEnv env (.not ea) = .ok (ofBool (!toBool va)) := by
  apply evalPureInt_of_evalExpr (st := {})
  simp only [evalExpr, evalPureInt_of_pure_eval hPa ha, bind, Except.bind, RuntimeVal.isTruthy, toBool]

private theorem evalPureInt_abs_pure {fnEnv : PureExprEnv} {env : Env} {ea : Expr} {va : Int}
    (hPa : isPureExpr ea = true) (ha : evalPureInt fnEnv env ea = .ok va) :
    evalPureInt fnEnv env (.abs ea) = .ok (Int.ofNat va.natAbs) := by
  apply evalPureInt_of_evalExpr (st := {})
  simp only [Expr.abs, evalExpr, evalPureInt_of_pure_eval hPa ha, bind, Except.bind]

private theorem evalPureInt_const_ok (fnEnv : PureExprEnv) (env : Env) (c : Int) :
    evalPureInt fnEnv env (.const c) = .ok c := by
  simp [evalPureInt, evalPureExpr, evalExpr, Except.map, bind, Except.bind]

private theorem evalPureInt_select_pure {fnEnv : PureExprEnv} {env : Env}
    {ec et ef : Expr} {vc vt vf : Int}
    (hPc : isPureExpr ec = true) (hPt : isPureExpr et = true) (hPf : isPureExpr ef = true)
    (hc : evalPureInt fnEnv env ec = .ok vc)
    (ht : evalPureInt fnEnv env et = .ok vt)
    (hf : evalPureInt fnEnv env ef = .ok vf) :
    evalPureInt fnEnv env (.select ec et ef) = .ok (if toBool vc then vt else vf) := by
  apply evalPureInt_of_evalExpr (st := {})
  simp only [evalExpr, evalPureInt_of_pure_eval hPc hc, bind, Except.bind, RuntimeVal.isTruthy, toBool]
  by_cases h : (vc != 0) = true
  · simp only [h, ↓reduceIte]; exact evalPureInt_of_pure_eval hPt ht
  · simp only [h, Bool.false_eq_true, ↓reduceIte]; exact evalPureInt_of_pure_eval hPf hf

private theorem ofBool_toBool_ofBool (b : Bool) : ofBool (toBool (ofBool b)) = ofBool b := by
  cases b <;> rfl

private theorem evalBinOp_bool_result {op : BinOp} {v₁ v₂ : RuntimeVal} {n : Int}
    (hOp : op = .eq ∨ op = .ne ∨ op = .lt ∨ op = .le ∨ op = .and ∨ op = .or)
    (h : evalBinOp op v₁ v₂ = .ok (.int n)) : ofBool (toBool n) = n := by
  unfold evalBinOp at h
  split at h
  · injection h with h1; injection h1 with h2; subst h2
    rcases hOp with rfl | rfl | rfl | rfl | rfl | rfl <;> exact ofBool_toBool_ofBool _
  all_goals
    first
    | (injection h with h1; injection h1 with h2; subst h2; first | rfl | exact ofBool_toBool_ofBool _)
    | nomatch h

theorem evalPureInt_mkBoolean {fnEnv : PureExprEnv} {env : Env} {e : Expr} {v : Int}
    (hP : isPureExpr e = true) (hv : evalPureInt fnEnv env e = .ok v) :
    evalPureInt fnEnv env (mkBoolean e) = .ok (ofBool (toBool v)) := by
  have hBoolOut : ∀ {a b : Expr} {op : BinOp},
      (op = .eq ∨ op = .ne ∨ op = .lt ∨ op = .le ∨ op = .and ∨ op = .or) →
      evalPureInt fnEnv env (.binOp op a b) = .ok v →
      ofBool (toBool v) = v := by
    intro a b op hOp hEv
    have hE := hEv; unfold evalPureInt evalPureExpr at hE
    simp only [evalExpr, bind, Except.bind] at hE
    cases h1 : evalExpr fnEnv (fun _ => false) env {} a with
    | error _ => simp [h1, Except.map] at hE
    | ok p1 =>
      cases h2 : evalExpr fnEnv (fun _ => false) env p1.2 b with
      | error _ => simp [h1, h2, Except.map] at hE
      | ok p2 =>
        simp only [h1, h2] at hE
        cases h3 : evalBinOp op p1.1 p2.1 with
        | error _ => simp [h3, Except.map] at hE
        | ok rv =>
          simp only [h3, Except.map] at hE
          cases rv <;> simp at hE; subst hE
          exact evalBinOp_bool_result hOp h3
  unfold mkBoolean
  split
  · rename_i c; simp [evalPureInt, evalPureExpr, evalExpr, Except.map, bind, Except.bind] at hv ⊢; rw [hv]
  · rw [hv, hBoolOut (.inl rfl) hv]
  · rw [hv, hBoolOut (.inr (.inl rfl)) hv]
  · rw [hv, hBoolOut (.inr (.inr (.inl rfl))) hv]
  · rw [hv, hBoolOut (.inr (.inr (.inr (.inl rfl)))) hv]
  · rw [hv, hBoolOut (.inr (.inr (.inr (.inr (.inl rfl))))) hv]
  · rw [hv, hBoolOut (.inr (.inr (.inr (.inr (.inr rfl))))) hv]
  · rename_i a
    have hE := hv; unfold evalPureInt evalPureExpr at hE
    simp only [evalExpr, bind, Except.bind] at hE
    cases h1 : evalExpr fnEnv (fun _ => false) env {} a with
    | error _ => simp [h1, Except.map] at hE
    | ok p1 =>
      simp only [h1, Except.map, Except.ok.injEq] at hE; subst hE
      rw [hv]; exact congrArg Except.ok (ofBool_toBool_ofBool _).symm
  · exact evalPureInt_binOp_pure (op := .ne) hP rfl hv (evalPureInt_const_ok fnEnv env 0)

/-- Soundness of `mkBinOpU`: for any concrete integer realizations `va` of `a` and `vb` of `b`,
    `evalIntBinOp op va vb` is denoted by `mkBinOpU op a b`. -/
theorem mkBinOpU_sound {fnEnv : PureExprEnv} {env : Env} (op : BinOp)
    {a b : Option Expr} (hPa : optIsPure a = true) (hPb : optIsPure b = true) :
    OptExprSound fnEnv env
      (fun n => ∃ va vb, OptExprDenotesInt fnEnv env a va ∧ OptExprDenotesInt fnEnv env b vb ∧
        n = evalIntBinOp op va vb)
      (mkBinOpU op a b) := by
  intro n ⟨va, vb, ha, hb, hn⟩; subst hn
  have hConst : ∀ {oe : Option Expr} {c v : Int}, asConstInt? oe = some c →
      OptExprDenotesInt fnEnv env oe v → v = c := by
    intro oe c v hc hv
    cases oe with | none => cases hc | some e =>
      cases e <;> simp [asConstInt?] at hc
      subst hc; rw [optExprDenotesInt_some_iff] at hv
      simpa [evalPureInt, evalPureExpr, evalExpr, Except.map, bind, Except.bind] using hv.symm
  cases op with
  | mul =>
    unfold mkBinOpU; dsimp only
    split
    · rename_i hZ; simp only [Bool.or_eq_true, beq_iff_eq] at hZ
      rw [optExprDenotesInt_some_iff]
      rcases hZ with hZa | hZb
      · rw [hConst hZa ha]; simp [evalIntBinOp, evalPureInt_const_ok]
      · rw [hConst hZb hb]; simp [evalIntBinOp, evalPureInt_const_ok]
    · cases a <;> cases b <;> try exact trivial
      rw [optExprDenotesInt_some_iff] at ha hb ⊢
      exact evalPureInt_binOp_pure hPa hPb ha hb
  | div =>
    unfold mkBinOpU; dsimp only
    split
    · rename_i hZ; simp only [Bool.or_eq_true, beq_iff_eq] at hZ
      rw [optExprDenotesInt_some_iff]
      rcases hZ with hZa | hZb
      · rw [hConst hZa ha]; simp [evalIntBinOp, evalPureInt_const_ok]
      · rw [hConst hZb hb]; simp [evalIntBinOp, evalPureInt_const_ok]
    · cases a <;> cases b <;> try exact trivial
      rw [optExprDenotesInt_some_iff] at ha hb ⊢
      exact evalPureInt_binOp_pure hPa hPb ha hb
  | mod =>
    unfold mkBinOpU; dsimp only
    split
    · rename_i hZ; simp only [Bool.or_eq_true, beq_iff_eq] at hZ
      rw [optExprDenotesInt_some_iff]
      rcases hZ with ((hZa | hZb) | hZb1) | hZbm1
      · rw [hConst hZa ha]; simp [evalIntBinOp, evalPureInt_const_ok]
      · rw [hConst hZb hb]; simp [evalIntBinOp, evalPureInt_const_ok]
      · rw [hConst hZb1 hb]; simp [evalIntBinOp, evalPureInt_const_ok]
      · rw [hConst hZbm1 hb]; simp [evalIntBinOp, evalPureInt_const_ok]
    · cases a <;> cases b <;> try exact trivial
      rw [optExprDenotesInt_some_iff] at ha hb ⊢
      exact evalPureInt_binOp_pure hPa hPb ha hb
  | and =>
    unfold mkBinOpU; dsimp only
    split
    · rename_i hZ; simp only [Bool.or_eq_true, beq_iff_eq] at hZ
      rw [optExprDenotesInt_some_iff]
      rcases hZ with hZa | hZb
      · rw [hConst hZa ha]; simp [evalIntBinOp, toBool, ofBool, evalPureInt_const_ok]
      · rw [hConst hZb hb]; simp [evalIntBinOp, toBool, ofBool, evalPureInt_const_ok]
    · cases a <;> cases b <;> try exact trivial
      rw [optExprDenotesInt_some_iff] at ha hb ⊢
      exact evalPureInt_binOp_pure hPa hPb ha hb
  | or =>
    unfold mkBinOpU; dsimp only
    cases hCa : asConstInt? a with
    | some ca =>
      dsimp only; split
      · rename_i hNe; rw [optExprDenotesInt_some_iff, hConst hCa ha]
        simp [evalIntBinOp, toBool, hNe, ofBool, evalPureInt_const_ok]
      · cases a <;> cases b <;> try exact trivial
        rw [optExprDenotesInt_some_iff] at ha hb ⊢
        exact evalPureInt_binOp_pure hPa hPb ha hb
    | none =>
      cases hCb : asConstInt? b with
      | some cb =>
        dsimp only; split
        · rename_i hNe; rw [optExprDenotesInt_some_iff, hConst hCb hb]
          simp [evalIntBinOp, toBool, hNe, ofBool, evalPureInt_const_ok]
        · cases a <;> cases b <;> try exact trivial
          rw [optExprDenotesInt_some_iff] at ha hb ⊢
          exact evalPureInt_binOp_pure hPa hPb ha hb
      | none =>
        dsimp only; cases a <;> cases b <;> try exact trivial
        rw [optExprDenotesInt_some_iff] at ha hb ⊢
        exact evalPureInt_binOp_pure hPa hPb ha hb
  | add | sub | min | max | eq | ne | lt | le =>
    unfold mkBinOpU; dsimp only
    cases a <;> cases b <;> try exact trivial
    rw [optExprDenotesInt_some_iff] at ha hb ⊢
    exact evalPureInt_binOp_pure hPa hPb ha hb

/-- Soundness of `mkNotU`. -/
theorem mkNotU_sound {fnEnv : PureExprEnv} {env : Env}
    {a : Option Expr} (hPa : optIsPure a = true) :
    OptExprSound fnEnv env
      (fun n => ∃ va, OptExprDenotesInt fnEnv env a va ∧ n = ofBool (!toBool va))
      (mkNotU a) := by
  intro n ⟨va, ha, hn⟩; subst hn
  cases a with
  | none => trivial
  | some ea =>
    simp only [mkNotU, optExprDenotesInt_some_iff] at ha ⊢
    exact evalPureInt_not_pure hPa ha

/-- Soundness of `mkAbsU`. -/
theorem mkAbsU_sound {fnEnv : PureExprEnv} {env : Env}
    {a : Option Expr} (hPa : optIsPure a = true) :
    OptExprSound fnEnv env
      (fun n => ∃ va, OptExprDenotesInt fnEnv env a va ∧ n = Int.ofNat va.natAbs)
      (mkAbsU a) := by
  intro n ⟨va, ha, hn⟩; subst hn
  cases a with
  | none => trivial
  | some ea =>
    simp only [mkAbsU, optExprDenotesInt_some_iff] at ha ⊢
    exact evalPureInt_abs_pure hPa ha

/-- Soundness of `mkSelectU`: covers `select(true, t, undef) ↦ t`, `select(false, undef, f) ↦ f`,
    `select(undef, a, a) ↦ a`, and over-approximates `select(c, undef, f) / select(c, t, undef)` to `none`. -/
theorem mkSelectU_sound {fnEnv : PureExprEnv} {env : Env}
    {c t f : Option Expr} (hPc : optIsPure c = true) (hPt : optIsPure t = true) (hPf : optIsPure f = true) :
    OptExprSound fnEnv env
      (fun n => ∃ vc vt vf, OptExprDenotesInt fnEnv env c vc ∧
        OptExprDenotesInt fnEnv env t vt ∧ OptExprDenotesInt fnEnv env f vf ∧
        n = if toBool vc then vt else vf)
      (mkSelectU c t f) := by
  intro n ⟨vc, vt, vf, hc, ht, hf, hn⟩; subst hn
  unfold mkSelectU
  cases hCc : asConstInt? c with
  | some cv =>
    have hVc : vc = cv := by
      cases c with | none => cases hCc | some ec =>
        cases ec <;> simp [asConstInt?] at hCc
        subst hCc; rw [optExprDenotesInt_some_iff] at hc
        simpa [evalPureInt, evalPureExpr, evalExpr, Except.map, bind, Except.bind] using hc.symm
    subst hVc; simp only [toBool]
    by_cases hB : (vc != 0) = true
    · simp only [hB, ↓reduceIte]; exact ht
    · simp only [hB, Bool.false_eq_true, ↓reduceIte]; exact hf
  | none =>
    cases c with
    | none =>
      cases t with
      | none => trivial
      | some et =>
        cases f with
        | none => trivial
        | some ef =>
          dsimp only; split
          · rename_i hEq
            have hE := (exprEq_iff et ef).mp hEq; subst ef
            rw [optExprDenotesInt_some_iff] at ht hf
            have hVtVf : vt = vf := Except.ok.inj (ht.symm.trans hf)
            subst vf; simp only [ite_self]; exact (optExprDenotesInt_some_iff ..).mpr ht
          · trivial
    | some ec =>
      cases t <;> cases f <;> try exact trivial
      rw [optExprDenotesInt_some_iff] at hc ht hf ⊢
      exact evalPureInt_select_pure hPc hPt hPf hc ht hf

/-- Soundness of `mkAndThenU` (`and_then(false, undef) ↦ false`, `and_then(true, b) ↦ bool(b)`). -/
theorem mkAndThenU_sound {fnEnv : PureExprEnv} {env : Env}
    {a b : Option Expr} (hPa : optIsPure a = true) (hPb : optIsPure b = true) :
    OptExprSound fnEnv env
      (fun n => ∃ va vb, OptExprDenotesInt fnEnv env a va ∧ OptExprDenotesInt fnEnv env b vb ∧
        n = ofBool (toBool va && toBool vb))
      (mkAndThenU a b) := by
  intro n ⟨va, vb, ha, hb, hn⟩; subst hn
  unfold mkAndThenU
  cases hCa : asConstInt? a with
  | some ca =>
    have hVa : va = ca := by
      cases a with | none => cases hCa | some ea =>
        cases ea <;> simp [asConstInt?] at hCa
        subst hCa; rw [optExprDenotesInt_some_iff] at ha
        simpa [evalPureInt, evalPureExpr, evalExpr, Except.map, bind, Except.bind] using ha.symm
    subst hVa; dsimp only
    by_cases hZ : (va == 0) = true
    · simp only [hZ, ↓reduceIte]
      have hV0 : va = 0 := by simpa using hZ
      subst hV0; rw [optExprDenotesInt_some_iff]; simp [toBool, ofBool, evalPureInt_const_ok]
    · simp only [hZ, Bool.false_eq_true, ↓reduceIte]
      cases b with
      | none => trivial
      | some eb =>
        simp only [Option.map_some, optExprDenotesInt_some_iff] at hb ⊢
        have hNz : (va != 0) = true := by simp_all [bne_iff_ne]
        simp only [toBool, hNz, Bool.true_and]
        exact evalPureInt_mkBoolean hPb hb
  | none =>
    cases a <;> cases b <;> try exact trivial
    rename_i ea eb
    rw [optExprDenotesInt_some_iff] at ha hb ⊢
    apply evalPureInt_of_evalExpr (st := {})
    simp only [Expr.andThen, List.map, evalExpr, evalShortCircuit,
      evalPureInt_of_pure_eval hPa ha, evalPureInt_of_pure_eval hPb hb,
      bind, Except.bind, RuntimeVal.isTruthy, toBool]
    cases (va != 0) <;> cases (vb != 0) <;> rfl

/-- Soundness of `mkOrElseU` (`or_else(true, undef) ↦ true`, `or_else(false, b) ↦ bool(b)`). -/
theorem mkOrElseU_sound {fnEnv : PureExprEnv} {env : Env}
    {a b : Option Expr} (hPa : optIsPure a = true) (hPb : optIsPure b = true) :
    OptExprSound fnEnv env
      (fun n => ∃ va vb, OptExprDenotesInt fnEnv env a va ∧ OptExprDenotesInt fnEnv env b vb ∧
        n = ofBool (toBool va || toBool vb))
      (mkOrElseU a b) := by
  intro n ⟨va, vb, ha, hb, hn⟩; subst hn
  unfold mkOrElseU
  cases hCa : asConstInt? a with
  | some ca =>
    have hVa : va = ca := by
      cases a with | none => cases hCa | some ea =>
        cases ea <;> simp [asConstInt?] at hCa
        subst hCa; rw [optExprDenotesInt_some_iff] at ha
        simpa [evalPureInt, evalPureExpr, evalExpr, Except.map, bind, Except.bind] using ha.symm
    subst hVa; dsimp only
    by_cases hNz : (va != 0) = true
    · simp only [hNz, ↓reduceIte]
      rw [optExprDenotesInt_some_iff]; simp [toBool, hNz, ofBool, evalPureInt_const_ok]
    · simp only [hNz, Bool.false_eq_true, ↓reduceIte]
      cases b with
      | none => trivial
      | some eb =>
        simp only [Option.map_some, optExprDenotesInt_some_iff] at hb ⊢
        simp only [toBool, Bool.eq_false_iff.mpr hNz, Bool.false_or]
        exact evalPureInt_mkBoolean hPb hb
  | none =>
    cases a <;> cases b <;> try exact trivial
    rename_i ea eb
    rw [optExprDenotesInt_some_iff] at ha hb ⊢
    apply evalPureInt_of_evalExpr (st := {})
    simp only [Expr.orElse, List.map, evalExpr, evalShortCircuit,
      evalPureInt_of_pure_eval hPa ha, evalPureInt_of_pure_eval hPb hb,
      bind, Except.bind, RuntimeVal.isTruthy, toBool]
    cases (va != 0) <;> cases (vb != 0) <;> rfl

/-- Exactness witnesses for the key constant-invariant `undef` absorbing rules. -/
theorem undef_absorbing_exact :
    (mkBinOpU .mul (some (.const 0)) none = some (.const 0)) ∧
    (mkBinOpU .mul none (some (.const 0)) = some (.const 0)) ∧
    (mkBinOpU .div (some (.const 0)) none = some (.const 0)) ∧
    (mkBinOpU .div none (some (.const 0)) = some (.const 0)) ∧
    (mkBinOpU .mod (some (.const 0)) none = some (.const 0)) ∧
    (mkBinOpU .mod none (some (.const 0)) = some (.const 0)) ∧
    (mkBinOpU .mod none (some (.const 1)) = some (.const 0)) ∧
    (mkBinOpU .mod none (some (.const (-1))) = some (.const 0)) ∧
    (mkBinOpU .and (some (.const 0)) none = some (.const 0)) ∧
    (mkBinOpU .and none (some (.const 0)) = some (.const 0)) ∧
    (mkBinOpU .or (some (.const 1)) none = some (.const 1)) ∧
    (mkBinOpU .or none (some (.const 1)) = some (.const 1)) ∧
    (mkAndThenU (some (.const 0)) none = some (.const 0)) ∧
    (mkOrElseU (some (.const 1)) none = some (.const 1)) ∧
    (∀ e : Expr, mkSelectU none (some e) (some e) = some e) ∧
    (∀ e : Expr, mkSelectU (some (.const 1)) (some e) none = some e) ∧
    (∀ e : Expr, mkSelectU (some (.const 0)) none (some e) = some e) := by
  refine ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, ?_, fun _ => rfl, fun _ => rfl⟩
  intro e; simp [mkSelectU, asConstInt?, exprEq_refl]

end Slinky.Builder
