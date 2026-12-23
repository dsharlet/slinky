/-
Sound static arithmetic, shift, and interval provers for Stage 3b copy aliasing.
-/

module

public import Slinky.Core.Var
public import Slinky.Core.Expr
public import Slinky.Core.Arithmetic
public import Slinky.Input.IR
public import Slinky.Input.Semantics
public import Slinky.Correctness
public import Slinky.Builder.Fresh
public import Slinky.Builder.Bounds
public import Slinky.Builder.Resolve
public import Slinky.Builder.Analyze.Valid
public import Slinky.Builder.Affine
public import Slinky.Builder.SlideFold.Valid

@[expose] public section

namespace Slinky.Builder

/-! ### Section 1: Sound Static Arithmetic, Shift & Interval Provers -/

section
variable {fnEnv : PureExprEnv} {ρ : Env}

/-- Check if an expression is syntactically the constant `0`. -/
def isConstZero : Expr → Bool
  | .const k => k == 0
  | _ => false

theorem isConstZero_eq_iff {e : Expr} : isConstZero e = true ↔ e = .const 0 := by
  cases e <;> simp [isConstZero]

@[simp]
theorem isConstZero_zero : isConstZero (.const 0) = true := rfl

private theorem intervalSafe_mk {P : Var → Prop} {lo hi : Expr}
    (h1 : ExprSafe P lo) (h2 : ExprSafe P hi) : IntervalSafe P ⟨some lo, some hi⟩ :=
  ⟨fun _ h => by cases h; exact h1, fun _ h => by cases h; exact h2⟩

private theorem exprSafe_binOp_parts {P : Var → Prop} {op : BinOp} {a b : Expr}
    (h : ExprSafe P (.binOp op a b)) : ExprSafe P a ∧ ExprSafe P b := by
  have ⟨hp, hnb, hm⟩ := h; simp only [isPureExpr, exprHasNoBufField] at hp hnb; simp_bool at hp hnb
  exact ⟨⟨hp.1, hnb.1, fun v hv => hm v (by simp [exprMentionsVar, hv])⟩,
         ⟨hp.2, hnb.2, fun v hv => hm v (by simp [exprMentionsVar, hv])⟩⟩

private theorem evalPureInterval_bounded_iff {lo hi : Expr} {oi : Option Int × Option Int} :
    evalPureInterval fnEnv ρ ⟨some lo, some hi⟩ = .ok oi ↔
      ∃ vL vH, oi = (some vL, some vH) ∧ evalPureInt fnEnv ρ lo = .ok vL ∧ evalPureInt fnEnv ρ hi = .ok vH := by
  rcases oi with ⟨_ | vL, _ | vH⟩ <;> rw [evalPureInterval_iff] <;> simp [OptEndpointEval]

/-- Exact branch inversion for `evalPureInt` on `.select c t f` preserving the condition value. -/
theorem evalPureInt_select_cond_inv {c t f : Expr} {x : Int}
    (hpt : isPureExpr t = true) (hpf : isPureExpr f = true)
    (h : evalPureInt fnEnv ρ (.select c t f) = .ok x) :
    ∃ vc : RuntimeVal, evalPureExpr fnEnv ρ c = .ok vc ∧
      (vc.isTruthy = true ∧ evalPureInt fnEnv ρ t = .ok x ∨
       vc.isTruthy = false ∧ evalPureInt fnEnv ρ f = .ok x) := by
  rw [evalPureInt_eq_ok_iff] at h; unfold evalPureExpr at h; simp only [evalExpr, bind, Except.bind] at h
  split_ok h : evalExpr fnEnv (fun _ => false) ρ {} c => ⟨vc, _⟩, hc
  refine ⟨vc, by simp [evalPureExpr, hc, Except.map], ?_⟩
  cases hTr : vc.isTruthy <;>
    simp only [hTr, Bool.false_eq_true, ↓reduceIte, evalExpr_eq_evalPureExpr hpt, evalExpr_eq_evalPureExpr hpf] at h
  · cases hf : evalPureExpr fnEnv ρ f with | error _ => simp [hf, Except.map] at h | ok _ =>
      simp only [hf, Except.map, Except.ok.injEq] at h; exact Or.inr ⟨rfl, evalPureInt_eq_ok_iff.mpr (h ▸ hf)⟩
  · cases ht : evalPureExpr fnEnv ρ t with | error _ => simp [ht, Except.map] at h | ok _ =>
      simp only [ht, Except.map, Except.ok.injEq] at h; exact Or.inl ⟨rfl, evalPureInt_eq_ok_iff.mpr (h ▸ ht)⟩

/-- Decompose `e` into `(base, offset)` such that `e = base + offset` (exact on `ℤ`),
    pushing trailing constant additions/subtractions into `offset`. -/
def splitBaseConst : Expr → Expr × Int
  | .const k => (.const 0, k)
  | .binOp .add a b =>
    match b with
    | .const k => let (ba, ca) := splitBaseConst a; (ba, ca + k)
    | _ =>
      match a with
      | .const k => let (bb, cb) := splitBaseConst b; (bb, k + cb)
      | _ => (.binOp .add a b, 0)
  | .binOp .sub a b =>
    match b with
    | .const k => let (ba, ca) := splitBaseConst a; (ba, ca - k)
    | _ => (.binOp .sub a b, 0)
  | e => (e, 0)

theorem splitBaseConst_sound :
    ∀ {e : Expr} {v : Int}, isPureExpr e = true → evalPureInt fnEnv ρ e = .ok v →
      ∃ vb : Int, evalPureInt fnEnv ρ (splitBaseConst e).1 = .ok vb ∧ v = vb + (splitBaseConst e).2 := by
  intro e v hp h
  fun_induction splitBaseConst e generalizing v <;> try exact ⟨v, h, by omega⟩
  · rw [evalPureInt_const, Except.ok.injEq] at h; exact ⟨0, evalPureInt_const .., by omega⟩
  · rename_i hS ih; simp only [isPureExpr] at hp; simp_bool at hp
    obtain ⟨_, _, hva, hvk, rfl⟩ := evalPureInt_binOp_inv (by simp) rfl h
    rw [evalPureInt_const, Except.ok.injEq] at hvk
    obtain ⟨vb, hvb, hEq⟩ := ih hp.1 hva; rw [hS] at hvb hEq; exact ⟨vb, hvb, by simp only [evalIntBinOp]; omega⟩
  · rename_i _ _ ih; simp only [isPureExpr] at hp; simp_bool at hp
    obtain ⟨_, _, hvk, hvb0, rfl⟩ := evalPureInt_binOp_inv (by simp) hp.2 h
    rw [evalPureInt_const, Except.ok.injEq] at hvk
    obtain ⟨vb, hvb, hEq⟩ := ih hp.2 hvb0; exact ⟨vb, hvb, by simp only [evalIntBinOp]; omega⟩
  · rename_i hS ih; simp only [isPureExpr] at hp; simp_bool at hp
    obtain ⟨_, _, hva, hvk, rfl⟩ := evalPureInt_binOp_inv (by simp) rfl h
    rw [evalPureInt_const, Except.ok.injEq] at hvk
    obtain ⟨vb, hvb, hEq⟩ := ih hp.1 hva; rw [hS] at hvb hEq; exact ⟨vb, hvb, by simp only [evalIntBinOp]; omega⟩

theorem isPureExpr_splitBaseConst : ∀ {e : Expr},
    isPureExpr e = true → isPureExpr (splitBaseConst e).1 = true := by
  intro e hp; fun_induction splitBaseConst e <;> simp_all [isPureExpr]

/-- Check shifted-`min` on LHS (`(min x y) + c ≤ b`) or shifted-`max` on RHS (`a ≤ (max u v) + c`). -/
def proveLeShiftedStep (rec : Expr → Expr → Bool) (a b : Expr) : Bool :=
  let (ba, ca) := splitBaseConst a
  let (bb, cb) := splitBaseConst b
  (match ba with
   | .binOp .min x y => ca != 0 && (rec (.binOp .add x (.const ca)) b || rec (.binOp .add y (.const ca)) b)
   | _ => false) ||
  (match bb with
   | .binOp .max u v => cb != 0 && (rec a (.binOp .add u (.const cb)) || rec a (.binOp .add v (.const cb)))
   | _ => false)

/-- Fuel-bounded sound static inequality prover: `proveLeAux fuel a b = true` implies
    `va ≤ vb` whenever `evalPureInt a = .ok va` and `evalPureInt b = .ok vb`. -/
def proveLeAux : Nat → Expr → Expr → Bool
  | 0, a, b =>
    let (ba, ca) := splitBaseConst a; let (bb, cb) := splitBaseConst b
    exprBeq ba bb && decide (ca ≤ cb)
  | fuel + 1, a, b =>
    let (ba, ca) := splitBaseConst a; let (bb, cb) := splitBaseConst b
    if exprBeq ba bb && decide (ca ≤ cb) then true
    else if ca == 0 && !exprBeq ba a then proveLeAux fuel ba b
    else if cb == 0 && !exprBeq bb b then proveLeAux fuel a bb
    else
      match a, b with
      | .binOp .max x y, _ => proveLeAux fuel x b && proveLeAux fuel y b
      | .binOp .min x y, _ => proveLeAux fuel x b || proveLeAux fuel y b
      | _, .binOp .max u v => proveLeAux fuel a u || proveLeAux fuel a v
      | _, .binOp .min u v => proveLeAux fuel a u && proveLeAux fuel a v
      | _, _ =>
        if proveLeShiftedStep (proveLeAux fuel) a b then true
        else
          match a, b with
          | .binOp .add x y, .binOp .add x' y' =>
            (proveLeAux fuel x x' && proveLeAux fuel y y') || (proveLeAux fuel x y' && proveLeAux fuel y x')
          | .binOp .sub x y, .binOp .sub x' y' => proveLeAux fuel x x' && proveLeAux fuel y' y
          | .select _ t f, _ => proveLeAux fuel t b && proveLeAux fuel f b
          | _, .select _ t f => proveLeAux fuel a t && proveLeAux fuel a f
          | _, _ => false

def proveLe (a b : Expr) : Bool := proveLeAux 12 a b

/-- Helper: `exprBeq a b = true → evalPureInt fnEnv ρ a = evalPureInt fnEnv ρ b`. -/
theorem evalPureInt_of_exprBeq {a b : Expr} (h : exprBeq a b = true) :
    evalPureInt fnEnv ρ a = evalPureInt fnEnv ρ b := by
  rw [exprBeq_eq_true_imp h]

private theorem proveLe_base_sound {a b : Expr} {va vb : Int}
    (hpA : isPureExpr a = true) (hpB : isPureExpr b = true)
    (hEq : exprBeq (splitBaseConst a).1 (splitBaseConst b).1 = true)
    (hLe : (splitBaseConst a).2 ≤ (splitBaseConst b).2)
    (ha : evalPureInt fnEnv ρ a = .ok va) (hb : evalPureInt fnEnv ρ b = .ok vb) : va ≤ vb := by
  obtain ⟨_, hvba, rfl⟩ := splitBaseConst_sound hpA ha; obtain ⟨_, hvbb, rfl⟩ := splitBaseConst_sound hpB hb
  rw [evalPureInt_of_exprBeq hEq, hvbb, Except.ok.injEq] at hvba; omega

private theorem proveLeShiftedStep_sound {rec : Expr → Expr → Bool}
    (hRec : ∀ {x y : Expr} {vx vy : Int}, isPureExpr x = true → isPureExpr y = true →
      rec x y = true → evalPureInt fnEnv ρ x = .ok vx → evalPureInt fnEnv ρ y = .ok vy → vx ≤ vy)
    {a b : Expr} {va vb : Int} (hpA : isPureExpr a = true) (hpB : isPureExpr b = true)
    (hSh : proveLeShiftedStep rec a b = true)
    (ha : evalPureInt fnEnv ρ a = .ok va) (hb : evalPureInt fnEnv ρ b = .ok vb) : va ≤ vb := by
  unfold proveLeShiftedStep at hSh; simp_bool at hSh
  rcases hSh with hL | hR
  · split at hL <;> [skip; simp at hL]; rename_i x y hBA; simp_bool at hL
    have hpBA := isPureExpr_splitBaseConst hpA; rw [hBA] at hpBA; simp only [isPureExpr] at hpBA; simp_bool at hpBA
    obtain ⟨_, hvba, rfl⟩ := splitBaseConst_sound hpA ha; rw [hBA] at hvba
    obtain ⟨_, _, hvx, hvy, rfl⟩ := evalPureInt_binOp_inv (by simp) hpBA.2 hvba
    rcases hL.2 with h | h
    · have := hRec (by simp [isPureExpr, hpBA.1]) hpB h (evalPureInt_binOp (op := .add) rfl hvx (evalPureInt_const ..)) hb; simp only [evalIntBinOp] at this ⊢; omega
    · have := hRec (by simp [isPureExpr, hpBA.2]) hpB h (evalPureInt_binOp (op := .add) rfl hvy (evalPureInt_const ..)) hb; simp only [evalIntBinOp] at this ⊢; omega
  · split at hR <;> [skip; simp at hR]; rename_i u v hBB; simp_bool at hR
    have hpBB := isPureExpr_splitBaseConst hpB; rw [hBB] at hpBB; simp only [isPureExpr] at hpBB; simp_bool at hpBB
    obtain ⟨_, hvbb, rfl⟩ := splitBaseConst_sound hpB hb; rw [hBB] at hvbb
    obtain ⟨_, _, hvu, hvv, rfl⟩ := evalPureInt_binOp_inv (by simp) hpBB.2 hvbb
    rcases hR.2 with h | h
    · have := hRec hpA (by simp [isPureExpr, hpBB.1]) h ha (evalPureInt_binOp (op := .add) rfl hvu (evalPureInt_const ..)); simp only [evalIntBinOp] at this ⊢; omega
    · have := hRec hpA (by simp [isPureExpr, hpBB.2]) h ha (evalPureInt_binOp (op := .add) rfl hvv (evalPureInt_const ..)); simp only [evalIntBinOp] at this ⊢; omega

theorem proveLeAux_sound :
    ∀ (fuel : Nat) {a b : Expr} {va vb : Int},
      isPureExpr a = true → isPureExpr b = true → proveLeAux fuel a b = true →
      evalPureInt fnEnv ρ a = .ok va → evalPureInt fnEnv ρ b = .ok vb → va ≤ vb
  | 0, _, _, _, _, hpA, hpB, hP, ha, hb => by
    simp only [proveLeAux] at hP; simp_bool at hP; exact proveLe_base_sound hpA hpB hP.1 hP.2 ha hb
  | fuel + 1, a, b, va, vb, hpA, hpB, hP, ha, hb => by
    unfold proveLeAux at hP; dsimp only at hP
    split at hP; · rename_i hB; simp_bool at hB; exact proveLe_base_sound hpA hpB hB.1 hB.2 ha hb
    split at hP
    · rename_i hS; simp_bool at hS; obtain ⟨_, hvba, hEq⟩ := splitBaseConst_sound hpA ha
      rw [hS.1, Int.add_zero] at hEq; subst hEq; exact proveLeAux_sound fuel (isPureExpr_splitBaseConst hpA) hpB hP hvba hb
    split at hP
    · rename_i hS; simp_bool at hS; obtain ⟨_, hvbb, hEq⟩ := splitBaseConst_sound hpB hb
      rw [hS.1, Int.add_zero] at hEq; subst hEq; exact proveLeAux_sound fuel hpA (isPureExpr_splitBaseConst hpB) hP ha hvbb
    split at hP
    · simp only [isPureExpr] at hpA; simp_bool at hpA hP
      obtain ⟨_, _, hvx, hvy, rfl⟩ := evalPureInt_binOp_inv (by simp) hpA.2 ha
      have := proveLeAux_sound fuel hpA.1 hpB hP.1 hvx hb; have := proveLeAux_sound fuel hpA.2 hpB hP.2 hvy hb; simp only [evalIntBinOp]; omega
    · simp only [isPureExpr] at hpA; simp_bool at hpA hP
      obtain ⟨_, _, hvx, hvy, rfl⟩ := evalPureInt_binOp_inv (by simp) hpA.2 ha; simp only [evalIntBinOp]
      rcases hP with h | h <;> [have := proveLeAux_sound fuel hpA.1 hpB h hvx hb; have := proveLeAux_sound fuel hpA.2 hpB h hvy hb] <;> omega
    · simp only [isPureExpr] at hpB; simp_bool at hpB hP
      obtain ⟨_, _, hvu, hvv, rfl⟩ := evalPureInt_binOp_inv (by simp) hpB.2 hb; simp only [evalIntBinOp]
      rcases hP with h | h <;> [have := proveLeAux_sound fuel hpA hpB.1 h ha hvu; have := proveLeAux_sound fuel hpA hpB.2 h ha hvv] <;> omega
    · simp only [isPureExpr] at hpB; simp_bool at hpB hP
      obtain ⟨_, _, hvu, hvv, rfl⟩ := evalPureInt_binOp_inv (by simp) hpB.2 hb
      have := proveLeAux_sound fuel hpA hpB.1 hP.1 ha hvu; have := proveLeAux_sound fuel hpA hpB.2 hP.2 ha hvv; simp only [evalIntBinOp]; omega
    · split at hP
      · exact proveLeShiftedStep_sound (fun h1 h2 h3 h4 h5 => proveLeAux_sound fuel h1 h2 h3 h4 h5) hpA hpB ‹_› ha hb
      split at hP
      · simp only [isPureExpr] at hpA hpB; simp_bool at hpA hpB hP
        obtain ⟨_, _, hvx, hvy, rfl⟩ := evalPureInt_binOp_inv (by simp) hpA.2 ha
        obtain ⟨_, _, hvu, hvv, rfl⟩ := evalPureInt_binOp_inv (by simp) hpB.2 hb; simp only [evalIntBinOp]
        rcases hP with ⟨h1, h2⟩ | ⟨h1, h2⟩
        · have := proveLeAux_sound fuel hpA.1 hpB.1 h1 hvx hvu; have := proveLeAux_sound fuel hpA.2 hpB.2 h2 hvy hvv; omega
        · have := proveLeAux_sound fuel hpA.1 hpB.2 h1 hvx hvv; have := proveLeAux_sound fuel hpA.2 hpB.1 h2 hvy hvu; omega
      · simp only [isPureExpr] at hpA hpB; simp_bool at hpA hpB hP
        obtain ⟨_, _, hvx, hvy, rfl⟩ := evalPureInt_binOp_inv (by simp) hpA.2 ha
        obtain ⟨_, _, hvu, hvv, rfl⟩ := evalPureInt_binOp_inv (by simp) hpB.2 hb
        have := proveLeAux_sound fuel hpA.1 hpB.1 hP.1 hvx hvu; have := proveLeAux_sound fuel hpB.2 hpA.2 hP.2 hvv hvy; simp only [evalIntBinOp]; omega
      · simp only [isPureExpr] at hpA; simp_bool at hpA hP
        exact (evalPureInt_select_inv hpA.1.2 hpA.2 ha).elim
          (fun h => proveLeAux_sound fuel hpA.1.2 hpB hP.1 h hb) (fun h => proveLeAux_sound fuel hpA.2 hpB hP.2 h hb)
      · simp only [isPureExpr] at hpB; simp_bool at hpB hP
        exact (evalPureInt_select_inv hpB.1.2 hpB.2 hb).elim
          (fun h => proveLeAux_sound fuel hpA hpB.1.2 hP.1 ha h) (fun h => proveLeAux_sound fuel hpA hpB.2 hP.2 ha h)
      · cases hP

theorem proveLe_sound {a b : Expr} {va vb : Int}
    (hpA : isPureExpr a = true) (hpB : isPureExpr b = true) (hP : proveLe a b = true)
    (ha : evalPureInt fnEnv ρ a = .ok va) (hb : evalPureInt fnEnv ρ b = .ok vb) : va ≤ vb :=
  proveLeAux_sound 12 hpA hpB hP ha hb

/-- Sound static inequality `a ≠ b`: true if `a + 1 ≤ b` or `b + 1 ≤ a`. -/
def proveNe (a b : Expr) : Bool :=
  proveLe (.add a (.const 1)) b || proveLe (.add b (.const 1)) a

theorem proveNe_sound {a b : Expr} {va vb : Int}
    (hpA : isPureExpr a = true) (hpB : isPureExpr b = true) (hP : proveNe a b = true)
    (ha : evalPureInt fnEnv ρ a = .ok va) (hb : evalPureInt fnEnv ρ b = .ok vb) : va ≠ vb := by
  unfold proveNe at hP; simp_bool at hP
  rcases hP with h | h
  · have := proveLe_sound (by simp [Expr.add, isPureExpr, hpA]) hpB h
      (evalPureInt_binOp (op := .add) rfl ha (evalPureInt_const ..)) hb; simp only [evalIntBinOp] at this; omega
  · have := proveLe_sound (by simp [Expr.add, isPureExpr, hpB]) hpA h
      (evalPureInt_binOp (op := .add) rfl hb (evalPureInt_const ..)) ha; simp only [evalIntBinOp] at this; omega

/-- Match a self-empty-guarded interval `[select (hi < lo) 1 lo, select (hi < lo) 0 hi]`. -/
def isSelfEmptyGuard? (iv : IntervalExpr) : Option (Expr × Expr) :=
  match iv.min, iv.max with
  | some (.select (.binOp .lt hi1 lo1) (.const 1) lo2),
    some (.select (.binOp .lt hi2 lo2') (.const 0) hi2') =>
    if exprBeq lo1 lo2 && exprBeq lo1 lo2' && exprBeq hi1 hi2 && exprBeq hi1 hi2' then some (lo1, hi1) else none
  | _, _ => none

/-- Match either a direct empty-guarded interval or one shifted by a common `+ k` or `- k`,
    returning an inner interval `(lo', hi')` that is semantically identical whenever the guard
    is false (and the outer interval is empty whenever the guard is true). -/
def matchShiftedGuardEmpty? (iv : IntervalExpr) : Option (Expr × Expr) :=
  match matchGuardEmpty? iv with
  | some (_, lo', hi') => some (lo', hi')
  | none =>
    match iv.min, iv.max with
    | some (.binOp .add (.select c1 (.const 1) lo') k1), some (.binOp .add (.select c2 (.const 0) hi') k2) =>
      if exprBeq c1 c2 && exprBeq k1 k2 then some (.add lo' k1, .add hi' k1) else none
    | some (.binOp .sub (.select c1 (.const 1) lo') k1), some (.binOp .sub (.select c2 (.const 0) hi') k2) =>
      if exprBeq c1 c2 && exprBeq k1 k2 then some (.sub lo' k1, .sub hi' k1) else none
    | _, _ => none

/-- Match an empty-guarded interval with a `<`-comparison condition:
    `[select (hi0 < lo0) 1 loR, select (hi0 < lo0) 0 hiR]`. -/
def matchGuardEmptyWithLtCond? (iv : IntervalExpr) : Option (Expr × Expr × Expr × Expr) :=
  match iv.min, iv.max with
  | some (.select (.binOp .lt hi1 lo1) (.const 1) loR), some (.select (.binOp .lt hi2 lo2) (.const 0) hiR) =>
    if exprBeq hi1 hi2 && exprBeq lo1 lo2 then some (hi1, lo1, loR, hiR) else none
  | _, _ => none

private theorem evalGuardEmptyPair {c lo hi : Expr} {vLo vHi : Int}
    (hPLo : isPureExpr lo = true) (hPHi : isPureExpr hi = true)
    (h1 : evalPureInt fnEnv ρ (.select c (.const 1) lo) = .ok vLo)
    (h2 : evalPureInt fnEnv ρ (.select c (.const 0) hi) = .ok vHi) :
    ∃ vc, evalPureExpr fnEnv ρ c = .ok vc ∧
      ((vc.isTruthy = true ∧ vLo = 1 ∧ vHi = 0) ∨
       (vc.isTruthy = false ∧ evalPureInt fnEnv ρ lo = .ok vLo ∧ evalPureInt fnEnv ρ hi = .ok vHi)) := by
  obtain ⟨vc, hvc, hBr1⟩ := evalPureInt_select_cond_inv rfl hPLo h1
  obtain ⟨vc2, hvc2, hBr2⟩ := evalPureInt_select_cond_inv rfl hPHi h2
  rw [hvc, Except.ok.injEq] at hvc2; subst vc2; refine ⟨vc, hvc, ?_⟩
  rcases hBr1 with ⟨hT, h1'⟩ | ⟨hF, h1'⟩ <;> rcases hBr2 with ⟨hT2, h2'⟩ | ⟨hF2, h2'⟩ <;>
    simp_all [evalPureInt_const]

private theorem matchShiftedGuardEmpty_binOp {op : BinOp} (hop : op = .add ∨ op = .sub)
    {c lo hi k : Expr} {oi : Option Int × Option Int}
    (hS : IntervalSafe (fun _ => True) ⟨some (.binOp op (.select c (.const 1) lo) k),
      some (.binOp op (.select c (.const 0) hi) k)⟩)
    (hEv : evalPureInterval fnEnv ρ ⟨some (.binOp op (.select c (.const 1) lo) k),
      some (.binOp op (.select c (.const 0) hi) k)⟩ = .ok oi) :
    IntervalSafe (fun _ => True) ⟨some (.binOp op lo k), some (.binOp op hi k)⟩ ∧
    ((∃ lo hi, oi.1 = some lo ∧ oi.2 = some hi ∧ hi < lo) ∨
      evalPureInterval fnEnv ρ ⟨some (.binOp op lo k), some (.binOp op hi k)⟩ = .ok oi) := by
  have ⟨hSM1, hSK⟩ := exprSafe_binOp_parts (hS.1 _ rfl); have ⟨hSH1, _⟩ := exprSafe_binOp_parts (hS.2 _ rfl)
  have hSLo := (exprSafe_select_parts hSM1).2.2; have hSHi := (exprSafe_select_parts hSH1).2.2
  refine ⟨intervalSafe_mk (exprSafe_binOp hSLo hSK) (exprSafe_binOp hSHi hSK), ?_⟩
  obtain ⟨_, _, rfl, hLo, hHi⟩ := evalPureInterval_bounded_iff.mp hEv
  have hop' : op = .add ∨ op = .sub ∨ op = .mul ∨ op = .div ∨ op = .mod ∨ op = .min ∨ op = .max := by rcases hop with rfl | rfl <;> simp
  obtain ⟨_, vk1, hS1, hk1, rfl⟩ := evalPureInt_binOp_inv hop' hSK.1 hLo
  obtain ⟨_, vk2, hS2, hk2, rfl⟩ := evalPureInt_binOp_inv hop' hSK.1 hHi
  rw [hk1, Except.ok.injEq] at hk2; subst vk2
  obtain ⟨_, _, ⟨_, rfl, rfl⟩ | ⟨_, hLo1, hHi1⟩⟩ := evalGuardEmptyPair hSLo.1 hSHi.1 hS1 hS2
  · exact Or.inl ⟨_, _, rfl, rfl, by rcases hop with rfl | rfl <;> simp [evalIntBinOp]⟩
  · exact Or.inr (evalPureInterval_bounded_iff.mpr
      ⟨_, _, rfl, evalPureInt_binOp (op := op) hSK.1 hLo1 hk1, evalPureInt_binOp (op := op) hSK.1 hHi1 hk1⟩)

theorem matchShiftedGuardEmpty?_sound {iv : IntervalExpr} {lo' hi' : Expr} {oi : Option Int × Option Int}
    (hS : IntervalSafe (fun _ => True) iv)
    (hM : matchShiftedGuardEmpty? iv = some (lo', hi'))
    (hEv : evalPureInterval fnEnv ρ iv = .ok oi) :
    IntervalSafe (fun _ => True) ⟨some lo', some hi'⟩ ∧
    ((∃ lo hi, oi.1 = some lo ∧ oi.2 = some hi ∧ hi < lo) ∨
      evalPureInterval fnEnv ρ ⟨some lo', some hi'⟩ = .ok oi) := by
  unfold matchShiftedGuardEmpty? at hM
  cases hGE : matchGuardEmpty? iv with
  | some trip =>
    rcases trip with ⟨_, l0, h0⟩; simp only [hGE] at hM; peel_monad at hM; rcases hM with ⟨rfl, rfl⟩
    have hSpec := matchGuardEmpty?_spec hGE; subst hSpec
    have hSLo := (exprSafe_select_parts (hS.1 _ rfl)).2.2; have hSHi := (exprSafe_select_parts (hS.2 _ rfl)).2.2
    refine ⟨intervalSafe_mk hSLo hSHi, ?_⟩
    obtain ⟨_, _, rfl, hLo, hHi⟩ := evalPureInterval_bounded_iff.mp hEv
    obtain ⟨_, _, ⟨_, rfl, rfl⟩ | ⟨_, hLo', hHi'⟩⟩ := evalGuardEmptyPair hSLo.1 hSHi.1 hLo hHi
    · exact Or.inl ⟨1, 0, rfl, rfl, by omega⟩
    · exact Or.inr (evalPureInterval_bounded_iff.mpr ⟨_, _, rfl, hLo', hHi'⟩)
  | none =>
    simp only [hGE] at hM; rcases iv with ⟨min?, max?⟩; dsimp only at hM
    split at hM <;> try cases hM
    all_goals
      split at hM <;> [skip; cases hM]; rename_i hEqC; simp_bool at hEqC
      have := exprBeq_eq_true_imp hEqC.1; have := exprBeq_eq_true_imp hEqC.2; subst_vars
      peel_monad at hM; rcases hM with ⟨rfl, rfl⟩
      first | exact matchShiftedGuardEmpty_binOp (Or.inl rfl) hS hEv | exact matchShiftedGuardEmpty_binOp (Or.inr rfl) hS hEv

theorem matchGuardEmptyWithLtCond?_sound {iv : IntervalExpr} {hi0 lo0 loR hiR : Expr}
    {oi : Option Int × Option Int}
    (hS : IntervalSafe (fun _ => True) iv)
    (hM : matchGuardEmptyWithLtCond? iv = some (hi0, lo0, loR, hiR))
    (hEv : evalPureInterval fnEnv ρ iv = .ok oi) :
    IntervalSafe (fun _ => True) ⟨some loR, some hiR⟩ ∧
    isPureExpr hi0 = true ∧ isPureExpr lo0 = true ∧
    ∃ vHi0 vLo0 : Int,
      evalPureInt fnEnv ρ hi0 = .ok vHi0 ∧ evalPureInt fnEnv ρ lo0 = .ok vLo0 ∧
      ((vHi0 < vLo0 ∧ oi = (some 1, some 0)) ∨
       (vLo0 ≤ vHi0 ∧ evalPureInterval fnEnv ρ ⟨some loR, some hiR⟩ = .ok oi)) := by
  rcases iv with ⟨min?, max?⟩; unfold matchGuardEmptyWithLtCond? at hM; dsimp only at hM
  split at hM <;> [split at hM <;> [skip; cases hM]; cases hM]
  rename_i hi1 lo1 loR1 hi2 lo2 hiR1 hEqs; simp_bool at hEqs; peel_monad at hM
  rcases hM with ⟨h1, h2, h3, h4⟩; subst hi1; subst lo1; subst loR1; subst hiR1
  rw [← exprBeq_eq_true_imp hEqs.1, ← exprBeq_eq_true_imp hEqs.2] at hS hEv
  have ⟨hSCond, _, hSLoR⟩ := exprSafe_select_parts (hS.1 _ rfl)
  have hSHiR := (exprSafe_select_parts (hS.2 _ rfl)).2.2; have ⟨hSHi0, hSLo0⟩ := exprSafe_binOp_parts hSCond
  refine ⟨intervalSafe_mk hSLoR hSHiR, hSHi0.1, hSLo0.1, ?_⟩
  obtain ⟨_, _, rfl, hLo, hHi⟩ := evalPureInterval_bounded_iff.mp hEv
  obtain ⟨vc, hvc, hBr⟩ := evalGuardEmptyPair hSLoR.1 hSHiR.1 hLo hHi
  unfold evalPureExpr at hvc; simp only [evalExpr, bind, Except.bind] at hvc
  split_ok hvc : evalExpr fnEnv (fun _ => false) ρ {} hi0 => ⟨rvh, _⟩, ha'
  rw [evalExpr_eq_evalPureExpr hSLo0.1] at hvc
  cases hb' : evalPureExpr fnEnv ρ lo0 with | error _ => simp [hb', Except.map] at hvc | ok rvl =>
  simp only [hb', Except.map] at hvc
  cases rvh <;> cases rvl <;> simp [evalBinOp] at hvc; subst vc; rename_i vh vl
  refine ⟨vh, vl, evalPureInt_eq_ok_iff.mpr (by simp [evalPureExpr, ha', Except.map]), evalPureInt_eq_ok_iff.mpr hb', ?_⟩
  rcases hBr with ⟨hT, rfl, rfl⟩ | ⟨hF, hLo1, hHi1⟩
  · exact Or.inl ⟨by simp [RuntimeVal.isTruthy, evalIntBinOp, ofBool] at hT; exact hT, rfl⟩
  · exact Or.inr ⟨by simp [RuntimeVal.isTruthy, evalIntBinOp, ofBool] at hF; omega,
      evalPureInterval_bounded_iff.mpr ⟨_, _, rfl, hLo1, hHi1⟩⟩

theorem isSelfEmptyGuard?_sound {iv : IntervalExpr} {lo' hi' : Expr} {oi : Option Int × Option Int}
    (hS : IntervalSafe (fun _ => True) iv)
    (hM : isSelfEmptyGuard? iv = some (lo', hi'))
    (hEv : evalPureInterval fnEnv ρ iv = .ok oi) :
    IntervalSafe (fun _ => True) ⟨some lo', some hi'⟩ ∧
    ∃ vLo vHi : Int,
      evalPureInterval fnEnv ρ ⟨some lo', some hi'⟩ = .ok (some vLo, some vHi) ∧
      ((vHi < vLo ∧ oi = (some 1, some 0)) ∨ (vLo ≤ vHi ∧ oi = (some vLo, some vHi))) := by
  have hLt : matchGuardEmptyWithLtCond? iv = some (hi', lo', lo', hi') := by
    rcases iv with ⟨_, _⟩; unfold isSelfEmptyGuard? at hM; unfold matchGuardEmptyWithLtCond?; dsimp only at hM ⊢
    split at hM <;> [split at hM <;> [skip; cases hM]; cases hM]
    rename_i hEqs; simp_bool at hEqs; peel_monad at hM; rcases hM with ⟨rfl, rfl⟩
    have h1 := exprBeq_eq_true_imp hEqs.1.1.1; have h2 := exprBeq_eq_true_imp hEqs.1.1.2
    have h3 := exprBeq_eq_true_imp hEqs.1.2; have h4 := exprBeq_eq_true_imp hEqs.2
    simp [hEqs.1.1.2, hEqs.1.2, ← h1, ← h4]
  obtain ⟨hS', _, _, vHi, vLo, hvh, hvl, hOr⟩ := matchGuardEmptyWithLtCond?_sound hS hLt hEv
  have hBnd := evalPureInterval_bounded_iff.mpr ⟨vLo, vHi, rfl, hvl, hvh⟩
  refine ⟨hS', vLo, vHi, hBnd, hOr.imp_right fun ⟨hle, hEv'⟩ => ?_⟩
  rw [hBnd, Except.ok.injEq] at hEv'; exact ⟨hle, hEv'.symm⟩

/-- Fuel-bounded sound static interval subset check `ivA ⊆ ivB`:
    handles direct `proveLe` comparisons, recursively peels empty-guarded (and shifted empty-guarded)
    `ivA`, splits intersected `ivB`, and peels self- or shift-implied empty-guarded `ivB`. -/
def proveIntervalSubsetAux : Nat → IntervalExpr → IntervalExpr → Bool
  | 0, _, _ => false
  | fuel + 1, ivA, ivB =>
    let loOk := match ivB.min with
      | none => true
      | some loB => match ivA.min with | some loA => proveLe loB loA | none => false
    let hiOk := match ivB.max with
      | none => true
      | some hiB => match ivA.max with | some hiA => proveLe hiA hiB | none => false
    if loOk && hiOk then true
    else
      let byPeelA := match matchShiftedGuardEmpty? ivA with
        | some (loA', hiA') => proveIntervalSubsetAux fuel ⟨some loA', some hiA'⟩ ivB
        | none => false
      let byInterB := match ivB.min, ivB.max with
        | some (.binOp .max lb1 lb2), some (.binOp .min hb1 hb2) =>
          proveIntervalSubsetAux fuel ivA ⟨some lb1, some hb1⟩ && proveIntervalSubsetAux fuel ivA ⟨some lb2, some hb2⟩
        | _, _ => false
      let byPeelB := match matchGuardEmptyWithLtCond? ivB with
        | some (hi0, lo0, loR, hiR) =>
          if exprBeq lo0 loR && exprBeq hi0 hiR then proveIntervalSubsetAux fuel ivA ⟨some loR, some hiR⟩
          else match ivA.min, ivA.max with
            | some loA, some hiA =>
              let (bLoA, cLoA) := splitBaseConst loA
              let (bHiA, cHiA) := splitBaseConst hiA
              let (bLo0, cLo0) := splitBaseConst lo0
              let (bHi0, cHi0) := splitBaseConst hi0
              if exprBeq bLoA bLo0 && exprBeq bHiA bHi0 && decide (cHiA - cHi0 ≤ cLoA - cLo0) then
                proveIntervalSubsetAux fuel ivA ⟨some loR, some hiR⟩
              else false
            | _, _ => false
        | none => false
      byPeelA || byInterB || byPeelB

/-- Sound static interval subset check `ivA ⊆ ivB` (supports unbounded `ivB` endpoints and
    nested/shifted empty-guarded intervals on both sides). -/
def proveIntervalSubset (ivA ivB : IntervalExpr) : Bool :=
  proveIntervalSubsetAux 8 ivA ivB

theorem proveIntervalSubsetAux_sound :
    ∀ (fuel : Nat) {ivA ivB : IntervalExpr} {oiA oiB : Option Int × Option Int},
      IntervalSafe (fun _ => True) ivA → IntervalSafe (fun _ => True) ivB →
      proveIntervalSubsetAux fuel ivA ivB = true →
      evalPureInterval fnEnv ρ ivA = .ok oiA → evalPureInterval fnEnv ρ ivB = .ok oiB →
      OptIntervalSubset oiA oiB
  | 0, _, _, _, _, _, _, hP, _, _ => by cases hP
  | fuel + 1, ivA, ivB, oiA, oiB, hSA, hSB, hP, hA, hB => by
    unfold proveIntervalSubsetAux at hP
    by_cases hDir : ((match ivB.min with | none => true | some loB => match ivA.min with | some loA => proveLe loB loA | none => false) &&
      (match ivB.max with | none => true | some hiB => match ivA.max with | some hiA => proveLe hiA hiB | none => false)) = true
    · simp_bool at hDir; rcases oiA with ⟨loA?, hiA?⟩; rcases oiB with ⟨loB?, hiB?⟩
      obtain ⟨hALo, hAHi⟩ := (evalPureInterval_iff ..).mp hA; obtain ⟨hBLo, hBHi⟩ := (evalPureInterval_iff ..).mp hB
      right; constructor
      · intro vLoB h; subst h
        cases hBM : ivB.min <;> rw [hBM] at hBLo hDir <;> [simp [OptEndpointEval] at hBLo; skip]
        cases hAM : ivA.min <;> rw [hAM] at hALo hDir <;> [simp at hDir; skip]
        cases loA? <;> [simp [OptEndpointEval] at hALo; exact ⟨_, rfl, proveLe_sound (hSB.1 _ hBM).1 (hSA.1 _ hAM).1 hDir.1 hBLo hALo⟩]
      · intro vHiB h; subst h
        cases hBM : ivB.max <;> rw [hBM] at hBHi hDir <;> [simp [OptEndpointEval] at hBHi; skip]
        cases hAM : ivA.max <;> rw [hAM] at hAHi hDir <;> [simp at hDir; skip]
        cases hiA? <;> [simp [OptEndpointEval] at hAHi; exact ⟨_, rfl, proveLe_sound (hSA.2 _ hAM).1 (hSB.2 _ hBM).1 hDir.2 hAHi hBHi⟩]
    · simp only [hDir, Bool.false_eq_true, ↓reduceIte] at hP; simp_bool at hP
      rcases hP with (hPA | hIB) | hPB
      · cases hMA : matchShiftedGuardEmpty? ivA with | none => simp [hMA] at hPA | some pA =>
        simp only [hMA] at hPA; obtain ⟨hSA', hEmp | hA'⟩ := matchShiftedGuardEmpty?_sound hSA hMA hA
        · exact Or.inl hEmp
        · exact proveIntervalSubsetAux_sound fuel hSA' hSB hPA hA' hB
      · split at hIB <;> [skip; cases hIB]; rename_i lb1 lb2 hb1 hb2 hMinB hMaxB; simp_bool at hIB
        have ⟨hSL1, hSL2⟩ := exprSafe_binOp_parts (hSB.1 _ hMinB); have ⟨hSH1, hSH2⟩ := exprSafe_binOp_parts (hSB.2 _ hMaxB)
        have hEqB : ivB = ⟨some (.binOp .max lb1 lb2), some (.binOp .min hb1 hb2)⟩ := by rcases ivB with ⟨_, _⟩; simp_all
        rw [hEqB] at hB; obtain ⟨_, _, rfl, hBLo, hBHi⟩ := evalPureInterval_bounded_iff.mp hB
        obtain ⟨vl1, vl2, hvl1, hvl2, rfl⟩ := evalPureInt_binOp_inv (by simp) hSL2.1 hBLo
        obtain ⟨vh1, vh2, hvh1, hvh2, rfl⟩ := evalPureInt_binOp_inv (by simp) hSH2.1 hBHi
        rcases proveIntervalSubsetAux_sound fuel hSA (intervalSafe_mk hSL1 hSH1) hIB.1 hA (evalPureInterval_bounded_iff.mpr ⟨_, _, rfl, hvl1, hvh1⟩)
          with hEmp | ⟨hLo1, hHi1⟩; · exact Or.inl hEmp
        rcases proveIntervalSubsetAux_sound fuel hSA (intervalSafe_mk hSL2 hSH2) hIB.2 hA (evalPureInterval_bounded_iff.mpr ⟨_, _, rfl, hvl2, hvh2⟩)
          with hEmp | ⟨hLo2, hHi2⟩; · exact Or.inl hEmp
        right; exact ⟨
          fun _ hv => by cases hv; obtain ⟨vA, h1, _⟩ := hLo1 vl1 rfl; obtain ⟨_, h2, _⟩ := hLo2 vl2 rfl; rw [h1, Option.some.injEq] at h2; exact ⟨vA, h1, by simp only [evalIntBinOp]; omega⟩,
          fun _ hv => by cases hv; obtain ⟨vA, h1, _⟩ := hHi1 vh1 rfl; obtain ⟨_, h2, _⟩ := hHi2 vh2 rfl; rw [h1, Option.some.injEq] at h2; exact ⟨vA, h1, by simp only [evalIntBinOp]; omega⟩⟩
      · cases hMB : matchGuardEmptyWithLtCond? ivB with | none => simp [hMB] at hPB | some tB =>
        rcases tB with ⟨hi0, lo0, loR, hiR⟩; simp only [hMB] at hPB
        obtain ⟨hSB', hPHi0, hPLo0, vHi0, vLo0, hvHi0, hvLo0, hOrB⟩ := matchGuardEmptyWithLtCond?_sound hSB hMB hB
        split at hPB
        · rename_i hSelf
          have := exprBeq_eq_true_imp hSelf.1; have := exprBeq_eq_true_imp hSelf.2; subst_vars
          have hB' := evalPureInterval_bounded_iff.mpr ⟨vLo0, vHi0, rfl, hvLo0, hvHi0⟩
          have hIH := proveIntervalSubsetAux_sound fuel hSA hSB' hPB hA hB'
          rcases hOrB with ⟨_, rfl⟩ | ⟨_, hEvR⟩
          · rcases hIH with hEmp | ⟨hLo, hHi⟩; · exact Or.inl hEmp
            obtain ⟨_, h1, _⟩ := hLo vLo0 rfl; obtain ⟨_, h2, _⟩ := hHi vHi0 rfl; exact Or.inl ⟨_, _, h1, h2, by omega⟩
          · rw [hB', Except.ok.injEq] at hEvR; subst hEvR; exact hIH
        · split at hPB <;> [split at hPB <;> [skip; cases hPB]; cases hPB]
          rename_i loA hiA hMinA hMaxA hShiftA
          rcases hOrB with ⟨_, rfl⟩ | ⟨_, hEvR⟩
          · have hEqA : ivA = ⟨some loA, some hiA⟩ := by rcases ivA with ⟨_, _⟩; simp_all
            rw [hEqA] at hA; obtain ⟨_, _, rfl, hALo, hAHi⟩ := evalPureInterval_bounded_iff.mp hA
            obtain ⟨_, hvbLoA, rfl⟩ := splitBaseConst_sound (hSA.1 loA hMinA).1 hALo
            obtain ⟨_, hvbHiA, rfl⟩ := splitBaseConst_sound (hSA.2 hiA hMaxA).1 hAHi
            obtain ⟨_, hvbLo0, rfl⟩ := splitBaseConst_sound hPLo0 hvLo0
            obtain ⟨_, hvbHi0, rfl⟩ := splitBaseConst_sound hPHi0 hvHi0
            rw [evalPureInt_of_exprBeq hShiftA.1.1, hvbLo0, Except.ok.injEq] at hvbLoA
            rw [evalPureInt_of_exprBeq hShiftA.1.2, hvbHi0, Except.ok.injEq] at hvbHiA
            exact Or.inl ⟨_, _, rfl, rfl, by omega⟩
          · exact proveIntervalSubsetAux_sound fuel hSA hSB' hPB hA hEvR

theorem proveIntervalSubset_sound {ivA ivB : IntervalExpr} {oiA oiB : Option Int × Option Int}
    (hSA : IntervalSafe (fun _ => True) ivA) (hSB : IntervalSafe (fun _ => True) ivB)
    (hP : proveIntervalSubset ivA ivB = true)
    (hA : evalPureInterval fnEnv ρ ivA = .ok oiA) (hB : evalPureInterval fnEnv ρ ivB = .ok oiB) :
    OptIntervalSubset oiA oiB :=
  proveIntervalSubsetAux_sound 8 hSA hSB hP hA hB

/-- Sound static box subset check `boxA ⊆ boxB` (elementwise across `boxB.length` dims). -/
def proveBoxSubset (boxA boxB : BoxExpr) : Bool :=
  (boxB.zipIdx).all fun (ivB, d) =>
    match boxA[d]? with
    | some ivA => proveIntervalSubset ivA ivB
    | none => ivB.min.isNone && ivB.max.isNone

theorem proveBoxSubset_sound {boxA boxB : BoxExpr} {eA eB : List (Option Int × Option Int)}
    (hSA : BoxSafe (fun _ => True) boxA) (hSB : BoxSafe (fun _ => True) boxB)
    (hP : proveBoxSubset boxA boxB = true)
    (hA : evalPureBox fnEnv ρ boxA = .ok eA) (hB : evalPureBox fnEnv ρ boxB = .ok eB)
    (hLen : boxB.length ≤ boxA.length)
    (hNonEmptyA : ∀ (d : Nat) (lo hi : Int), eA[d]? = some (some lo, some hi) → lo ≤ hi) :
    ∀ c : Coord, MathBuf.CoordInOptBox eA c → MathBuf.CoordInOptBox eB c := by
  obtain ⟨hLenA, hGetA⟩ := evalPureBox_eq_ok_iff.mp hA; obtain ⟨hLenB, hGetB⟩ := evalPureBox_eq_ok_iff.mp hB
  intro c hcA d loB? hiB? hdB
  have hdLtB : d < boxB.length := by have := (List.getElem?_eq_some_iff.mp hdB).1; omega
  have hdLtA : d < boxA.length := Nat.lt_of_lt_of_le hdLtB hLen
  have hEvB := hGetB d boxB[d] (loB?, hiB?) (List.getElem?_eq_getElem hdLtB) hdB
  have hEvA := hGetA d boxA[d] eA[d] (List.getElem?_eq_getElem hdLtA) (List.getElem?_eq_getElem (by omega))
  have hSubD := List.all_eq_true.mp hP (boxB[d], d) (List.mem_iff_getElem.mpr ⟨d, by simp [hdLtB], by simp [List.getElem_zipIdx]⟩)
  simp only [List.getElem?_eq_getElem hdLtA] at hSubD
  rcases proveIntervalSubset_sound (hSA _ (List.getElem_mem hdLtA)) (hSB _ (List.getElem_mem hdLtB)) hSubD hEvA hEvB
    with ⟨loA, hiA, h1, h2, hlt⟩ | ⟨hLo, hHi⟩
  · have hEq : eA[d] = (some loA, some hiA) := Prod.ext h1 h2
    exact absurd hlt (by have := hNonEmptyA d loA hiA (by rw [List.getElem?_eq_getElem (by omega), hEq]); omega)
  · have hcD := hcA d eA[d].1 eA[d].2 (List.getElem?_eq_getElem (by omega))
    exact ⟨fun loB h => by obtain ⟨_, hA', hle⟩ := hLo loB h; exact le_trans hle (hcD.1 _ hA'),
           fun hiB h => by obtain ⟨_, hA', hle⟩ := hHi hiB h; exact le_trans (hcD.2 _ hA') hle⟩

/-- Sound static interval disjointness check: true implies no integer lies in both `ivA` and `ivB`. -/
def proveIntervalDisjoint (ivA ivB : IntervalExpr) : Bool :=
  match ivA.min, ivA.max, ivB.min, ivB.max with
  | some aLo, some aHi, some bLo, some bHi => proveLe (.add aHi (.const 1)) bLo || proveLe (.add bHi (.const 1)) aLo
  | _, _, _, _ => false

theorem proveIntervalDisjoint_sound {ivA ivB : IntervalExpr} {oiA oiB : Option Int × Option Int}
    (hSA : IntervalSafe (fun _ => True) ivA) (hSB : IntervalSafe (fun _ => True) ivB)
    (hP : proveIntervalDisjoint ivA ivB = true)
    (hA : evalPureInterval fnEnv ρ ivA = .ok oiA) (hB : evalPureInterval fnEnv ρ ivB = .ok oiB) :
    ∀ x : Int, ¬ (OptIntervalContains oiA x ∧ OptIntervalContains oiB x) := by
  rcases ivA with ⟨_ | aLo, _ | aHi⟩ <;> rcases ivB with ⟨_ | bLo, _ | bHi⟩ <;>
    simp only [proveIntervalDisjoint] at hP <;> try cases hP
  simp_bool at hP
  obtain ⟨_, _, rfl, hALo, hAHi⟩ := evalPureInterval_bounded_iff.mp hA
  obtain ⟨_, _, rfl, hBLo, hBHi⟩ := evalPureInterval_bounded_iff.mp hB
  intro x ⟨⟨h1, h2⟩, ⟨h3, h4⟩⟩
  have := h1 _ rfl; have := h2 _ rfl; have := h3 _ rfl; have := h4 _ rfl
  rcases hP with h | h
  · have := proveLe_sound (by simp [Expr.add, isPureExpr, (hSA.2 _ rfl).1]) (hSB.1 _ rfl).1 h
      (evalPureInt_binOp (op := .add) rfl hAHi (evalPureInt_const ..)) hBLo; simp only [evalIntBinOp] at this; omega
  · have := proveLe_sound (by simp [Expr.add, isPureExpr, (hSB.2 _ rfl).1]) (hSA.1 _ rfl).1 h
      (evalPureInt_binOp (op := .add) rfl hBHi (evalPureInt_const ..)) hALo; simp only [evalIntBinOp] at this; omega

/-- Check whether `e` mentions any variable in `vars`. -/
def exprMentionsAny (vars : List Var) (e : Expr) : Bool :=
  vars.any (fun v => exprMentionsVar v e)

/-- Simplify adding/subtracting constant `0` on pure offset expressions. -/
def simpAddOff (a b : Expr) : Expr :=
  if isConstZero a then b else if isConstZero b then a else .add a b

def simpSubOff (a b : Expr) : Expr :=
  if isConstZero b then a else .sub a b

def simpNegOff (a : Expr) : Expr :=
  match a with
  | .const k => .const (-k)
  | .binOp .sub (.const 0) b => b
  | _ => .sub (.const 0) a

/-- Extract `offset` such that `e = x + offset` where `offset` does not mention any variable
    in `dstX` (handling `x`, `x + c`, `c + x`, `x - c`, and nested sums/differences). -/
def extractUnitShift? (x : Var) (dstX : List Var) : Expr → Option Expr
  | .var v => if v == x then some (.const 0) else none
  | .binOp .add a b =>
    if !exprMentionsAny dstX a then (extractUnitShift? x dstX b).map (fun off => simpAddOff a off)
    else if !exprMentionsAny dstX b then (extractUnitShift? x dstX a).map (fun off => simpAddOff off b)
    else none
  | .binOp .sub a b =>
    if !exprMentionsAny dstX b then (extractUnitShift? x dstX a).map (fun off => simpSubOff off b)
    else none
  | _ => none

theorem simpAddOff_eval {a b : Expr} {va vb : Int}
    (ha : evalPureInt fnEnv ρ a = .ok va) (hb : evalPureInt fnEnv ρ b = .ok vb) (hpB : isPureExpr b = true) :
    evalPureInt fnEnv ρ (simpAddOff a b) = .ok (va + vb) := by
  unfold simpAddOff; split
  · obtain rfl := isConstZero_eq_iff.mp ‹_›; rw [evalPureInt_const, Except.ok.injEq] at ha; simpa [← ha] using hb
  · split
    · obtain rfl := isConstZero_eq_iff.mp ‹_›; rw [evalPureInt_const, Except.ok.injEq] at hb; simpa [← hb] using ha
    · exact evalPureInt_binOp (op := .add) hpB ha hb

theorem simpSubOff_eval {a b : Expr} {va vb : Int}
    (ha : evalPureInt fnEnv ρ a = .ok va) (hb : evalPureInt fnEnv ρ b = .ok vb) (hpB : isPureExpr b = true) :
    evalPureInt fnEnv ρ (simpSubOff a b) = .ok (va - vb) := by
  unfold simpSubOff; split
  · obtain rfl := isConstZero_eq_iff.mp ‹_›; rw [evalPureInt_const, Except.ok.injEq] at hb; simpa [← hb] using ha
  · exact evalPureInt_binOp (op := .sub) hpB ha hb

theorem simpNegOff_eval {a : Expr} {va : Int}
    (ha : evalPureInt fnEnv ρ a = .ok va) (hpA : isPureExpr a = true) :
    evalPureInt fnEnv ρ (simpNegOff a) = .ok (-va) := by
  unfold simpNegOff; split
  · rw [evalPureInt_const, Except.ok.injEq] at ha; subst va; exact evalPureInt_const ..
  · simp only [isPureExpr] at hpA; simp_bool at hpA
    obtain ⟨v0, _, hv0, hvb, rfl⟩ := evalPureInt_binOp_inv (by simp) hpA.2 ha
    rw [evalPureInt_const, Except.ok.injEq] at hv0; subst v0; simpa [evalIntBinOp] using hvb
  · simpa [Expr.sub, evalIntBinOp] using evalPureInt_binOp (op := .sub) hpA (evalPureInt_const fnEnv ρ 0) ha

theorem simpAddOff_safe {P : Var → Prop} {a b : Expr}
    (ha : ExprSafe P a) (hb : ExprSafe P b) : ExprSafe P (simpAddOff a b) := by
  unfold simpAddOff; split; exact hb; split; exact ha; exact exprSafe_binOp ha hb

theorem simpSubOff_safe {P : Var → Prop} {a b : Expr}
    (ha : ExprSafe P a) (hb : ExprSafe P b) : ExprSafe P (simpSubOff a b) := by
  unfold simpSubOff; split; exact ha; exact exprSafe_binOp ha hb

theorem simpNegOff_safe {P : Var → Prop} {a : Expr} (ha : ExprSafe P a) : ExprSafe P (simpNegOff a) := by
  unfold simpNegOff; split; exact exprSafe_const P _; exact (exprSafe_binOp_parts ha).2
  exact exprSafe_binOp (exprSafe_const P 0) ha

theorem exprMentionsVar_simpAddOff {v : Var} {a b : Expr}
    (h : exprMentionsVar v (simpAddOff a b) = true) :
    exprMentionsVar v a = true ∨ exprMentionsVar v b = true := by
  unfold simpAddOff at h; split at h; exact Or.inr h; split at h; exact Or.inl h
  simpa [Expr.add, exprMentionsVar, Bool.or_eq_true] using h

theorem exprMentionsVar_simpSubOff {v : Var} {a b : Expr}
    (h : exprMentionsVar v (simpSubOff a b) = true) :
    exprMentionsVar v a = true ∨ exprMentionsVar v b = true := by
  unfold simpSubOff at h; split at h; exact Or.inl h
  simpa [Expr.sub, exprMentionsVar, Bool.or_eq_true] using h

theorem exprMentionsVar_simpNegOff {v : Var} {a : Expr}
    (h : exprMentionsVar v (simpNegOff a) = true) : exprMentionsVar v a = true := by
  unfold simpNegOff at h; split at h
  · simp [exprMentionsVar] at h
  · simp [exprMentionsVar, h]
  · simp [Expr.sub, exprMentionsVar] at h; exact h

private theorem simpAddOff_eval_inv {a b : Expr} {v : Int}
    (hpb : isPureExpr b = true) (h : evalPureInt fnEnv ρ (simpAddOff a b) = .ok v) :
    ∃ va vb, evalPureInt fnEnv ρ a = .ok va ∧ evalPureInt fnEnv ρ b = .ok vb ∧ v = va + vb := by
  unfold simpAddOff at h; split at h
  · obtain rfl := isConstZero_eq_iff.mp ‹_›; exact ⟨0, v, evalPureInt_const .., h, by omega⟩
  · split at h
    · obtain rfl := isConstZero_eq_iff.mp ‹_›; exact ⟨v, 0, h, evalPureInt_const .., by omega⟩
    · obtain ⟨va, vb, ha, hb, rfl⟩ := evalPureInt_binOp_inv (by simp) hpb h; exact ⟨va, vb, ha, hb, rfl⟩

private theorem simpSubOff_eval_inv {a b : Expr} {v : Int}
    (hpb : isPureExpr b = true) (h : evalPureInt fnEnv ρ (simpSubOff a b) = .ok v) :
    ∃ va vb, evalPureInt fnEnv ρ a = .ok va ∧ evalPureInt fnEnv ρ b = .ok vb ∧ v = va - vb := by
  unfold simpSubOff at h; split at h
  · obtain rfl := isConstZero_eq_iff.mp ‹_›; exact ⟨v, 0, h, evalPureInt_const .., by omega⟩
  · obtain ⟨va, vb, ha, hb, rfl⟩ := evalPureInt_binOp_inv (by simp) hpb h; exact ⟨va, vb, ha, hb, rfl⟩

/-- Structural properties of `extractUnitShift?`: the extracted `offset` mentions no `dstX` var,
    only mentions vars already mentioned in `e`, and inherits `ExprSafe`. -/
theorem extractUnitShift?_props {x : Var} {dstX : List Var} :
    ∀ {e off : Expr}, extractUnitShift? x dstX e = some off →
      exprMentionsAny dstX off = false ∧
      (∀ v, exprMentionsVar v off = true → exprMentionsVar v e = true) ∧
      (∀ (P : Var → Prop), ExprSafe (fun v => P v ∨ v ∈ dstX) e → ExprSafe P off) := by
  suffices hBasic : ∀ {e off : Expr}, extractUnitShift? x dstX e = some off →
      exprMentionsAny dstX off = false ∧
      (∀ v, exprMentionsVar v off = true → exprMentionsVar v e = true) ∧
      (ExprSafe (fun _ => True) e → ExprSafe (fun _ => True) off) by
    intro e off h; obtain ⟨hNo, hSub, hT⟩ := hBasic h
    refine ⟨hNo, hSub, fun P hS => ?_⟩
    have hO := hT ⟨hS.1, hS.2.1, fun _ _ => trivial⟩
    exact ⟨hO.1, hO.2.1, fun v hv => (hS.2.2 v (hSub v hv)).resolve_right fun hd => by
      simp only [exprMentionsAny, List.any_eq_false] at hNo; exact hNo v hd hv⟩
  intro e off h; fun_induction extractUnitShift? x dstX e generalizing off <;> try contradiction
  · peel_monad at h; subst h
    exact ⟨by simp [exprMentionsAny, exprMentionsVar], by simp [exprMentionsVar], fun _ => exprSafe_const _ 0⟩
  · rename_i hNo ih; peel_monad at h; rcases h with ⟨_, hB, rfl⟩; obtain ⟨hNoB, hSubB, hTB⟩ := ih hB
    simp only [Bool.not_eq_true', exprMentionsAny, List.any_eq_false] at hNo hNoB
    exact ⟨by simp only [exprMentionsAny, List.any_eq_false]; intro v hv hm; exact (exprMentionsVar_simpAddOff hm).elim (hNo v hv) (hNoB v hv),
           fun v hv => by simp only [exprMentionsVar, Bool.or_eq_true]; exact (exprMentionsVar_simpAddOff hv).imp_right (hSubB v),
           fun hS => simpAddOff_safe (exprSafe_binOp_parts hS).1 (hTB (exprSafe_binOp_parts hS).2)⟩
  · rename_i _ hNo ih; peel_monad at h; rcases h with ⟨_, hA, rfl⟩; obtain ⟨hNoA, hSubA, hTA⟩ := ih hA
    simp only [Bool.not_eq_true', exprMentionsAny, List.any_eq_false] at hNo hNoA
    exact ⟨by simp only [exprMentionsAny, List.any_eq_false]; intro v hv hm; exact (exprMentionsVar_simpAddOff hm).elim (hNoA v hv) (hNo v hv),
           fun v hv => by simp only [exprMentionsVar, Bool.or_eq_true]; exact (exprMentionsVar_simpAddOff hv).imp_left (hSubA v),
           fun hS => simpAddOff_safe (hTA (exprSafe_binOp_parts hS).1) (exprSafe_binOp_parts hS).2⟩
  · rename_i hNo ih; peel_monad at h; rcases h with ⟨_, hA, rfl⟩; obtain ⟨hNoA, hSubA, hTA⟩ := ih hA
    simp only [Bool.not_eq_true', exprMentionsAny, List.any_eq_false] at hNo hNoA
    exact ⟨by simp only [exprMentionsAny, List.any_eq_false]; intro v hv hm; exact (exprMentionsVar_simpSubOff hm).elim (hNoA v hv) (hNo v hv),
           fun v hv => by simp only [exprMentionsVar, Bool.or_eq_true]; exact (exprMentionsVar_simpSubOff hv).imp_left (hSubA v),
           fun hS => simpSubOff_safe (hTA (exprSafe_binOp_parts hS).1) (exprSafe_binOp_parts hS).2⟩

private theorem foldl_bindOutputCoords_ne (c : Coord) (v : Var) :
    ∀ (xs : List (Var × Nat)) (e₀ : Env), (∀ p ∈ xs, p.1 ≠ v) →
      (xs.foldl (fun acc (w, i) => acc.set w (.int (c.getD i 0))) e₀) v = e₀ v
  | [], _, _ => rfl
  | p :: rest, e₀, hne => by
    simp only [List.foldl_cons]
    rw [foldl_bindOutputCoords_ne c v rest _ (fun q hq => hne q (List.mem_cons_of_mem _ hq)),
      Env.set_ne e₀ _ (Ne.symm (hne p List.mem_cons_self))]

private theorem fst_mem_of_mem_zipIdx {α : Type _} {xs : List α} {n : Nat} {p : α × Nat}
    (hp : p ∈ xs.zipIdx n) : p.1 ∈ xs := by
  obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hp
  have hk' : k < xs.length := by simpa using hk
  rw [List.getElem_zipIdx] at hgk; rw [← hgk]; exact List.getElem_mem hk'

/-- Helper: `bindOutputCoords ρ dstX c` agrees with `ρ` on any expression not mentioning `dstX`. -/
theorem evalPureInt_bindOutputCoords_of_not_mentions {dstX : List Var} {c : Coord} {e : Expr}
    (hNo : exprMentionsAny dstX e = false) :
    evalPureInt fnEnv (bindOutputCoords ρ dstX c) e = evalPureInt fnEnv ρ e := by
  apply evalPureInt_agreeOn fnEnv e; intro v hv; apply foldl_bindOutputCoords_ne c v; intro p hp hEq
  simp only [exprMentionsAny, List.any_eq_false] at hNo; exact hNo v (hEq ▸ fst_mem_of_mem_zipIdx hp) hv

theorem bindOutputCoords_getElem_alias {dstX : List Var} {idx : Nat} {x : Var}
    (hNd : dstX.Nodup) (hIdx : dstX[idx]? = some x) (c : Coord) :
    (bindOutputCoords ρ dstX c) x = some (.int (c.getD idx 0)) := by
  unfold bindOutputCoords
  suffices ∀ (off0 : Nat) (xs : List Var) (e₀ : Env) (k : Nat), xs.Nodup → xs[k]? = some x →
      ((xs.zipIdx off0).foldl (fun acc (w, i) => acc.set w (.int (c.getD i 0))) e₀) x =
        some (.int (c.getD (off0 + k) 0)) by
    simpa using this 0 dstX ρ idx hNd hIdx
  intro off0 xs; induction xs generalizing off0 with
  | nil => intro _ _ _ hk; simp at hk
  | cons w rest ih =>
    intro e₀ k hnd hk; simp only [List.nodup_cons] at hnd; simp only [List.zipIdx_cons, List.foldl_cons]
    cases k with
    | zero =>
      simp only [List.getElem?_cons_zero, Option.some.injEq] at hk; subst hk
      rw [foldl_bindOutputCoords_ne c w _ _ (fun p hp hEq => hnd.1 (hEq ▸ fst_mem_of_mem_zipIdx hp)), Env.set_same]; simp
    | succ k' =>
      simpa [Nat.add_assoc, Nat.add_comm 1 k'] using ih (off0 + 1) (e₀.set w (.int (c.getD off0 0))) k' hnd.2 hk

/-- Semantic soundness of `extractUnitShift?`:
    under `bindOutputCoords ρ dstX c`, `e` evaluates to `c[idx] + vOff` (bidirectional!). -/
theorem extractUnitShift?_eval {x : Var} {dstX : List Var} {idx : Nat} {c : Coord}
    (hNd : dstX.Nodup) (hIdx : dstX[idx]? = some x) :
    ∀ {e off : Expr}, isPureExpr e = true → exprHasNoBufField e = true →
      extractUnitShift? x dstX e = some off →
      (∀ vOff : Int, evalPureInt fnEnv ρ off = .ok vOff →
        evalPureInt fnEnv (bindOutputCoords ρ dstX c) e = .ok (c.getD idx 0 + vOff)) ∧
      (∀ ve : Int, evalPureInt fnEnv (bindOutputCoords ρ dstX c) e = .ok ve →
        ∃ vOff : Int, evalPureInt fnEnv ρ off = .ok vOff ∧ ve = c.getD idx 0 + vOff) := by
  intro e off hp hnb hEx
  fun_induction extractUnitShift? x dstX e generalizing off <;> try contradiction
  · rename_i hEq; simp_bool at hEq; subst hEq; peel_monad at hEx; subst hEx
    have hX := evalPureInt_var_ok (fnEnv := fnEnv) (bindOutputCoords_getElem_alias (ρ := ρ) hNd hIdx c)
    exact ⟨fun _ hOff => by rw [evalPureInt_const, Except.ok.injEq] at hOff; simpa [← hOff] using hX,
           fun _ hve => by rw [hX, Except.ok.injEq] at hve; exact ⟨0, evalPureInt_const .., by omega⟩⟩
  · rename_i hNo ih; simp only [isPureExpr, exprHasNoBufField] at hp hnb; simp_bool at hp hnb
    peel_monad at hEx; rcases hEx with ⟨_, hExB, rfl⟩; obtain ⟨hB1, hB2⟩ := ih hp.2 hnb.2 hExB
    have hSafeB := (extractUnitShift?_props hExB).2.2 (fun _ => True) ⟨hp.2, hnb.2, fun _ _ => Or.inl trivial⟩
    have hAgA := evalPureInt_bindOutputCoords_of_not_mentions (fnEnv := fnEnv) (ρ := ρ) (c := c) (by simpa using hNo)
    refine ⟨fun _ hOff => ?_, fun _ hve => ?_⟩
    · obtain ⟨_, _, hva, hvob, rfl⟩ := simpAddOff_eval_inv hSafeB.1 hOff; rw [← hAgA] at hva
      simpa [evalIntBinOp, Int.add_assoc, Int.add_left_comm, Int.add_comm] using evalPureInt_binOp (op := .add) hp.2 hva (hB1 _ hvob)
    · obtain ⟨va, _, hva, hvb, rfl⟩ := evalPureInt_binOp_inv (by simp) hp.2 hve; rw [hAgA] at hva
      obtain ⟨vob, hvob, rfl⟩ := hB2 _ hvb; exact ⟨va + vob, simpAddOff_eval hva hvob hSafeB.1, by simp only [evalIntBinOp]; omega⟩
  · rename_i _ hNo ih; simp only [isPureExpr, exprHasNoBufField] at hp hnb; simp_bool at hp hnb
    peel_monad at hEx; rcases hEx with ⟨_, hExA, rfl⟩; obtain ⟨hA1, hA2⟩ := ih hp.1 hnb.1 hExA
    have hAgB := evalPureInt_bindOutputCoords_of_not_mentions (fnEnv := fnEnv) (ρ := ρ) (c := c) (by simpa using hNo)
    refine ⟨fun _ hOff => ?_, fun _ hve => ?_⟩
    · obtain ⟨_, _, hvoa, hvb, rfl⟩ := simpAddOff_eval_inv hp.2 hOff; rw [← hAgB] at hvb
      simpa [evalIntBinOp, Int.add_assoc] using evalPureInt_binOp (op := .add) hp.2 (hA1 _ hvoa) hvb
    · obtain ⟨_, vb, hva, hvb, rfl⟩ := evalPureInt_binOp_inv (by simp) hp.2 hve; rw [hAgB] at hvb
      obtain ⟨voa, hvoa, rfl⟩ := hA2 _ hva; exact ⟨voa + vb, simpAddOff_eval hvoa hvb hp.2, by simp only [evalIntBinOp]; omega⟩
  · rename_i hNo ih; simp only [isPureExpr, exprHasNoBufField] at hp hnb; simp_bool at hp hnb
    peel_monad at hEx; rcases hEx with ⟨_, hExA, rfl⟩; obtain ⟨hA1, hA2⟩ := ih hp.1 hnb.1 hExA
    have hAgB := evalPureInt_bindOutputCoords_of_not_mentions (fnEnv := fnEnv) (ρ := ρ) (c := c) (by simpa using hNo)
    refine ⟨fun _ hOff => ?_, fun _ hve => ?_⟩
    · obtain ⟨_, _, hvoa, hvb, rfl⟩ := simpSubOff_eval_inv hp.2 hOff; rw [← hAgB] at hvb
      simpa [evalIntBinOp, Int.add_sub_assoc] using evalPureInt_binOp (op := .sub) hp.2 (hA1 _ hvoa) hvb
    · obtain ⟨_, vb, hva, hvb, rfl⟩ := evalPureInt_binOp_inv (by simp) hp.2 hve; rw [hAgB] at hvb
      obtain ⟨voa, hvoa, rfl⟩ := hA2 _ hva; exact ⟨voa - vb, simpSubOff_eval hvoa hvb hp.2, by simp only [evalIntBinOp]; omega⟩

/-- `extractUnitShift? x dstX e = some off` implies `e` mentions `x`. -/
theorem extractUnitShift?_mentions_x {x : Var} {dstX : List Var} :
    ∀ {e off : Expr}, extractUnitShift? x dstX e = some off → exprMentionsVar x e = true := by
  intro e off h; fun_induction extractUnitShift? x dstX e generalizing off <;> try contradiction
  · simp_all [exprMentionsVar]
  · rename_i ih; peel_monad at h; rcases h with ⟨_, hB, _⟩; simp [exprMentionsVar, ih hB]
  · rename_i ih; peel_monad at h; rcases h with ⟨_, hA, _⟩; simp [exprMentionsVar, ih hA]
  · rename_i ih; peel_monad at h; rcases h with ⟨_, hA, _⟩; simp [exprMentionsVar, ih hA]

private theorem evalPureInt_of_evalExprBounds_noMentions {dimBounds : Var → Option Interval}
    {dstX : List Var} {e : Expr} {r : Option Int × Option Int}
    (hDomSub : ∀ v, (dimBounds v).isSome = true → v ∈ dstX)
    (hNo : exprMentionsAny dstX e = false) (hEv : evalExprBounds fnEnv ρ dimBounds e = .ok r) :
    ∃ v : Int, evalPureInt fnEnv ρ e = .ok v := by
  have hNotUses : exprUsesVarPred (fun v => (dimBounds v).isSome) e = false := by
    cases hU : exprUsesVarPred (fun v => (dimBounds v).isSome) e with
    | false => rfl
    | true =>
      obtain ⟨v, hvDom, hvM⟩ := exprUsesVarPred_imp_mentionsVar e hU
      exact absurd hvM (List.any_eq_false.mp hNo v (hDomSub v hvDom))
  unfold evalExprBounds at hEv; simp only [hNotUses, Bool.not_false, ↓reduceIte, bind, Except.bind] at hEv
  cases hP : evalPureInt fnEnv ρ e with | error _ => simp [hP] at hEv | ok v => exact ⟨v, rfl⟩

private theorem evalExprBounds_binOp_children_ok {dimBounds : Var → Option Interval}
    {op : BinOp} (hop : op = .add ∨ op = .sub) {a b : Expr} {r : Option Int × Option Int}
    (hUses : exprUsesVarPred (fun v => (dimBounds v).isSome) (.binOp op a b) = true)
    (hEv : evalExprBounds fnEnv ρ dimBounds (.binOp op a b) = .ok r) :
    (∃ ia, evalExprBounds fnEnv ρ dimBounds a = .ok ia) ∧
    (∃ ib, evalExprBounds fnEnv ρ dimBounds b = .ok ib) := by
  rcases hop with rfl | rfl <;>
    (unfold evalExprBounds at hEv; simp only [hUses, Bool.not_true, Bool.false_eq_true, ↓reduceIte, bind, Except.bind] at hEv;
     cases hA : evalExprBounds fnEnv ρ dimBounds a with | error _ => simp [hA] at hEv | ok ia =>
     cases hB : evalExprBounds fnEnv ρ dimBounds b with | error _ => simp [hA, hB] at hEv | ok ib =>
     exact ⟨⟨ia, rfl⟩, ⟨ib, rfl⟩⟩)

/-- Completeness helper: if `extractUnitShift? x dstX e = some off` and `evalExprBounds`
    succeeds on `e` under `dimBounds` binding `dstX`, then `evalPureInt` succeeds on `off`. -/
theorem extractUnitShift?_evalExprBounds_ok {dimBounds : Var → Option Interval} {x : Var} {dstX : List Var}
    (hxDom : (dimBounds x).isSome = true) (hDomSub : ∀ v, (dimBounds v).isSome = true → v ∈ dstX) :
    ∀ {e off : Expr}, isPureExpr e = true → exprHasNoBufField e = true →
      extractUnitShift? x dstX e = some off →
      (∃ r, evalExprBounds fnEnv ρ dimBounds e = .ok r) → ∃ v : Int, evalPureInt fnEnv ρ off = .ok v := by
  intro e off hp hnb hEx hEv
  fun_induction extractUnitShift? x dstX e generalizing off <;> try contradiction
  · peel_monad at hEx; subst hEx; exact ⟨0, evalPureInt_const ..⟩
  · rename_i a b hNo ih; rcases hEv with ⟨_, hEv⟩
    have hUses : exprUsesVarPred (fun v => (dimBounds v).isSome) (.binOp .add a b) = true :=
      exprMentionsVar_imp_usesVarPred hxDom (.binOp .add a b) hnb (by
        peel_monad at hEx; rcases hEx with ⟨_, hB, _⟩; simp [exprMentionsVar, extractUnitShift?_mentions_x hB])
    simp only [isPureExpr, exprHasNoBufField] at hp hnb; simp_bool at hp hnb
    obtain ⟨⟨_, hEvA⟩, hEvB⟩ := evalExprBounds_binOp_children_ok (Or.inl rfl) hUses hEv
    peel_monad at hEx; rcases hEx with ⟨_, hExB, rfl⟩
    obtain ⟨va, hPA⟩ := evalPureInt_of_evalExprBounds_noMentions hDomSub (by simpa using hNo) hEvA
    obtain ⟨vb, hPB⟩ := ih hp.2 hnb.2 hExB hEvB
    have hPureB := ((extractUnitShift?_props hExB).2.2 (fun _ => True) ⟨hp.2, hnb.2, fun _ _ => Or.inl trivial⟩).1
    exact ⟨va + vb, simpAddOff_eval hPA hPB hPureB⟩
  · rename_i a b _ hNo ih; rcases hEv with ⟨_, hEv⟩
    have hUses : exprUsesVarPred (fun v => (dimBounds v).isSome) (.binOp .add a b) = true :=
      exprMentionsVar_imp_usesVarPred hxDom (.binOp .add a b) hnb (by
        peel_monad at hEx; rcases hEx with ⟨_, hA, _⟩; simp [exprMentionsVar, extractUnitShift?_mentions_x hA])
    simp only [isPureExpr, exprHasNoBufField] at hp hnb; simp_bool at hp hnb
    obtain ⟨hEvA, ⟨_, hEvB⟩⟩ := evalExprBounds_binOp_children_ok (Or.inl rfl) hUses hEv
    peel_monad at hEx; rcases hEx with ⟨_, hExA, rfl⟩
    obtain ⟨vb, hPB⟩ := evalPureInt_of_evalExprBounds_noMentions hDomSub (by simpa using hNo) hEvB
    obtain ⟨va, hPA⟩ := ih hp.1 hnb.1 hExA hEvA; exact ⟨va + vb, simpAddOff_eval hPA hPB hp.2⟩
  · rename_i a b hNo ih; rcases hEv with ⟨_, hEv⟩
    have hUses : exprUsesVarPred (fun v => (dimBounds v).isSome) (.binOp .sub a b) = true :=
      exprMentionsVar_imp_usesVarPred hxDom (.binOp .sub a b) hnb (by
        peel_monad at hEx; rcases hEx with ⟨_, hA, _⟩; simp [exprMentionsVar, extractUnitShift?_mentions_x hA])
    simp only [isPureExpr, exprHasNoBufField] at hp hnb; simp_bool at hp hnb
    obtain ⟨hEvA, ⟨_, hEvB⟩⟩ := evalExprBounds_binOp_children_ok (Or.inr rfl) hUses hEv
    peel_monad at hEx; rcases hEx with ⟨_, hExA, rfl⟩
    obtain ⟨vb, hPB⟩ := evalPureInt_of_evalExprBounds_noMentions hDomSub (by simpa using hNo) hEvB
    obtain ⟨va, hPA⟩ := ih hp.1 hnb.1 hExA hEvA; exact ⟨va - vb, simpSubOff_eval hPA hPB hp.2⟩

theorem collectOutputDimBounds_single_props {f : Func} {o : FuncOutput}
    (hOuts : f.outputs = [o]) (slices : List (Option Expr)) (outBox : Box) :
    let db := collectOutputDimBounds f slices [outBox]
    (∀ v, (db v).isSome = true → v ∈ o.dims) ∧
    (∀ d dv, o.dims[d]? = some dv → unslicedDim slices d < outBox.length → (db dv).isSome = true) := by
  dsimp only [collectOutputDimBounds]; rw [hOuts]
  simp only [List.zip_cons_cons, List.zip_nil_right, List.foldl_cons, List.foldl_nil]
  suffices ∀ (xs : List (Var × Nat)) (m : Var → Option Interval),
      (∀ v, (m v).isSome = true → v ∈ o.dims) → (∀ p ∈ xs, p.1 ∈ o.dims) →
      let m' := xs.foldl (fun m' (dv, d) =>
        match outBox[unslicedDim slices d]? with
        | some iv => fun v => if v == dv then some (match m' dv with | some prev => Interval.union prev iv | none => iv) else m' v
        | none => m') m
      (∀ v, (m' v).isSome = true → v ∈ o.dims) ∧ (∀ v, (m v).isSome = true → (m' v).isSome = true) ∧
      (∀ dv d, (dv, d) ∈ xs → unslicedDim slices d < outBox.length → (m' dv).isSome = true) by
    have hAll := this o.dims.zipIdx (fun _ => none) (by simp) (fun _ hp => fst_mem_of_mem_zipIdx hp)
    refine ⟨hAll.1, fun d dv hdv hLt => hAll.2.2 dv d ?_ hLt⟩
    have hd := (List.getElem?_eq_some_iff.mp hdv).1
    exact List.mem_iff_getElem.mpr ⟨d, by simp [hd], by
      simp only [List.getElem_zipIdx, Nat.zero_add, Prod.mk.injEq, and_true]
      exact Option.some.inj (by rw [← List.getElem?_eq_getElem hd, hdv])⟩
  intro xs; induction xs with
  | nil => intro m hm _; exact ⟨hm, fun _ h => h, fun _ _ h => by simp at h⟩
  | cons p xr ih =>
    intro m hm hxs; rcases p with ⟨dv0, d0⟩; simp only [List.foldl_cons]
    have hSubR : ∀ q ∈ xr, q.1 ∈ o.dims := fun q hq => hxs q (List.mem_cons_of_mem _ hq)
    cases hGet : outBox[unslicedDim slices d0]? with
    | none =>
      obtain ⟨h1, h2, h3⟩ := ih m hm hSubR
      refine ⟨h1, h2, fun dv d hMem hLt => (List.mem_cons.mp hMem).elim (fun hEq => ?_) (fun hR => h3 dv d hR hLt)⟩
      rcases Prod.mk.inj hEq with ⟨rfl, rfl⟩; rw [List.getElem?_eq_getElem hLt] at hGet; cases hGet
    | some iv =>
      let m1 : Var → Option Interval :=
        fun v => if v == dv0 then some (match m dv0 with | some prev => Interval.union prev iv | none => iv) else m v
      have hm1 : ∀ v, (m1 v).isSome = true → v ∈ o.dims := fun v hv => by
        dsimp only [m1] at hv; split at hv <;> [simp_all [hxs (dv0, d0) List.mem_cons_self]; exact hm v hv]
      have hMono : ∀ v, (m v).isSome = true → (m1 v).isSome = true := fun v hv => by dsimp only [m1]; split <;> [rfl; exact hv]
      obtain ⟨h1, h2, h3⟩ := ih m1 hm1 hSubR
      refine ⟨h1, fun v hv => h2 v (hMono v hv), fun dv d hMem hLt => (List.mem_cons.mp hMem).elim (fun hEq => ?_) (fun hR => h3 dv d hR hLt)⟩
      rcases Prod.mk.inj hEq with ⟨rfl, rfl⟩; exact h2 dv (by simp [m1])

theorem evalFuncInputBounds_min_ok {f : Func} {inp : FuncInput}
    {outBoxes : List Box} {inOptBox : List (Option Int × Option Int)}
    (hEv : evalFuncInputBounds fnEnv ρ f inp outBoxes = .ok inOptBox)
    {d : Nat} {iv : IntervalExpr} {e : Expr}
    (hGet : inp.bounds[d]? = some iv) (hMin : iv.min = some e) :
    ∃ r, evalExprBounds fnEnv ρ (collectOutputDimBounds f inp.outputSlice outBoxes) e = .ok r := by
  obtain ⟨hLen, hAll⟩ := list_mapM_except_ok_iff.mp hEv
  have hdB := (List.getElem?_eq_some_iff.mp hGet).1; have hdO : d < inOptBox.length := by simp at hLen; omega
  have hStep := hAll d (iv, d) inOptBox[d] (by rw [List.getElem?_zipIdx, hGet]; simp) (List.getElem?_eq_getElem hdO)
  split_ok hStep : evalIntervalBounds fnEnv ρ (collectOutputDimBounds f inp.outputSlice outBoxes) iv => base, hIv
  unfold evalIntervalBounds at hIv; rw [hMin] at hIv; simp only [bind, Except.bind] at hIv
  cases hE : evalExprBounds fnEnv ρ (collectOutputDimBounds f inp.outputSlice outBoxes) e with
  | error _ => simp [hE] at hIv | ok r => exact ⟨r, rfl⟩

/-- Shift an `IntervalExpr` by adding `off` to both endpoints (no-op when `off = 0`). -/
def shiftIntervalExpr (iv : IntervalExpr) (off : Expr) : IntervalExpr :=
  if isConstZero off then iv
  else ⟨iv.min.map (fun e => simpAddOff e off), iv.max.map (fun e => simpAddOff e off)⟩

theorem shiftIntervalExpr_eval {iv : IntervalExpr} {off : Expr} {oi : Option Int × Option Int} {vOff : Int}
    (hIv : evalPureInterval fnEnv ρ iv = .ok oi)
    (hOff : evalPureInt fnEnv ρ off = .ok vOff) (hpOff : isPureExpr off = true) :
    evalPureInterval fnEnv ρ (shiftIntervalExpr iv off) =
      .ok (oi.1.map (· + vOff), oi.2.map (· + vOff)) := by
  rcases oi with ⟨lo?, hi?⟩; unfold shiftIntervalExpr; split
  · obtain rfl := isConstZero_eq_iff.mp ‹_›; rw [evalPureInt_const, Except.ok.injEq] at hOff; subst vOff
    cases lo? <;> cases hi? <;> simpa using hIv
  · have hEnd : ∀ (e? : Option Expr) (v? : Option Int), OptEndpointEval fnEnv ρ e? v? →
        OptEndpointEval fnEnv ρ (e?.map (fun e => simpAddOff e off)) (v?.map (· + vOff)) := fun e? v? h => by
      cases e? <;> cases v? <;> simp [OptEndpointEval] at h ⊢; exact simpAddOff_eval h hOff hpOff
    obtain ⟨hLo, hHi⟩ := (evalPureInterval_iff ..).mp hIv
    exact (evalPureInterval_iff ..).mpr ⟨hEnd _ _ hLo, hEnd _ _ hHi⟩

theorem shiftIntervalExpr_safe {P : Var → Prop} {iv : IntervalExpr} {off : Expr}
    (hIv : IntervalSafe P iv) (hOff : ExprSafe P off) :
    IntervalSafe P (shiftIntervalExpr iv off) := by
  unfold shiftIntervalExpr; split; · exact hIv
  refine ⟨fun e he => ?_, fun e he => ?_⟩
  · peel_monad at he; rcases he with ⟨eLo, hm, rfl⟩; exact simpAddOff_safe (hIv.1 eLo hm) hOff
  · peel_monad at he; rcases he with ⟨eHi, hM, rfl⟩; exact simpAddOff_safe (hIv.2 eHi hM) hOff

theorem isBoundedInterval_shiftIntervalExpr {iv : IntervalExpr} {off : Expr}
    (h : isBoundedInterval iv = true) :
    isBoundedInterval (shiftIntervalExpr iv off) = true := by
  unfold shiftIntervalExpr; split; · exact h
  rcases iv with ⟨_ | _, _ | _⟩ <;> simp [isBoundedInterval] at h ⊢

end

end Slinky.Builder
