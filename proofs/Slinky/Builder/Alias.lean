/-
Stage 3b of verified DAG-based `build_pipeline`: DAG-level copy aliasing,
root physical allocation growth, and alias-forest invariants
(`aliasCopies : FoldedPipeline → Except BuildError AliasedPipeline`).

Mirrors `alias_copies_dag`, `build_forward_transform`, `build_backward_transform`,
and `try_commit_alias` in `slinky/builder/pipeline.cc`, producing an `AliasedPipeline`
with verified `AliasedValid` invariants for Stage 4 (`Emit`) and `Soundness`.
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
public import Slinky.Builder.Analyze
public import Slinky.Builder.Affine
public import Slinky.Builder.SlideFold

@[expose] public section

namespace Slinky.Builder

/-! ### Section 1: Sound Static Arithmetic, Shift & Interval Provers -/

/-- Check if an expression is syntactically the constant `0`. -/
def isConstZero : Expr → Bool
  | .const k => k == 0
  | _ => false

theorem isConstZero_eq_iff {e : Expr} : isConstZero e = true ↔ e = .const 0 := by
  cases e <;> simp [isConstZero]

@[simp]
theorem isConstZero_zero : isConstZero (.const 0) = true := rfl

/-- Exact branch inversion for `evalPureInt` on `.select c t f` preserving the condition value. -/
theorem evalPureInt_select_cond_inv {fnEnv : PureExprEnv} {ρ : Env} {c t f : Expr} {x : Int}
    (hpt : isPureExpr t = true) (hpf : isPureExpr f = true)
    (h : evalPureInt fnEnv ρ (.select c t f) = .ok x) :
    ∃ vc : RuntimeVal,
      evalPureExpr fnEnv ρ c = .ok vc ∧
      (vc.isTruthy = true ∧ evalPureInt fnEnv ρ t = .ok x ∨
       vc.isTruthy = false ∧ evalPureInt fnEnv ρ f = .ok x) := by
  unfold evalPureInt evalPureExpr at h ⊢
  simp only [evalExpr, bind, Except.bind] at h ⊢
  cases hc : evalExpr fnEnv (fun _ => false) ρ {} c with
  | error _ => simp [hc, Except.map] at h
  | ok pc =>
    rcases pc with ⟨vc, stc⟩
    simp only [hc] at h
    refine ⟨vc, by simp [Except.map], ?_⟩
    by_cases hTr : vc.isTruthy = true
    · simp only [hTr, ↓reduceIte] at h
      rw [evalExpr_eq_evalPureExpr hpt] at h
      left; refine ⟨hTr, ?_⟩
      cases ht : evalPureExpr fnEnv ρ t with
      | error _ => simp [ht, Except.map] at h
      | ok rv => simp [ht, Except.map] at h; unfold evalPureExpr at ht; rw [ht]; exact h
    · have hF : vc.isTruthy = false := by cases h0 : vc.isTruthy <;> simp [h0] at hTr ⊢
      simp only [hF, Bool.false_eq_true, ↓reduceIte] at h
      rw [evalExpr_eq_evalPureExpr hpf] at h
      right; refine ⟨hF, ?_⟩
      cases hf : evalPureExpr fnEnv ρ f with
      | error _ => simp [hf, Except.map] at h
      | ok rv => simp [hf, Except.map] at h; unfold evalPureExpr at hf; rw [hf]; exact h

/-- Decompose `e` into `(base, offset)` such that `e = base + offset` (exact on `ℤ`),
    pushing trailing constant additions/subtractions into `offset`. -/
def splitBaseConst : Expr → Expr × Int
  | .const k => (.const 0, k)
  | .binOp .add a b =>
    match b with
    | .const k =>
      let (ba, ca) := splitBaseConst a
      (ba, ca + k)
    | _ =>
      match a with
      | .const k =>
        let (bb, cb) := splitBaseConst b
        (bb, k + cb)
      | _ => (.binOp .add a b, 0)
  | .binOp .sub a b =>
    match b with
    | .const k =>
      let (ba, ca) := splitBaseConst a
      (ba, ca - k)
    | _ => (.binOp .sub a b, 0)
  | e => (e, 0)

theorem splitBaseConst_sound {fnEnv : PureExprEnv} {ρ : Env} :
    ∀ {e : Expr} {v : Int},
      isPureExpr e = true →
      evalPureInt fnEnv ρ e = .ok v →
      ∃ vb : Int, evalPureInt fnEnv ρ (splitBaseConst e).1 = .ok vb ∧
        v = vb + (splitBaseConst e).2
  | .const k, v, _, h => by
    rw [evalPureInt_const] at h; cases h
    exact ⟨0, evalPureInt_const fnEnv ρ 0, by simp [splitBaseConst]⟩
  | .binOp .add a b, v, hp, h => by
    cases b with
    | const k =>
      have hpA : isPureExpr a = true := (Bool.and_eq_true _ _ |>.mp hp).1
      obtain ⟨va, vk, hva, hvk, rfl⟩ := evalPureInt_binOp_inv (Or.inl rfl) rfl h
      rw [evalPureInt_const] at hvk; cases hvk
      obtain ⟨vb, hvb, hEqA⟩ := splitBaseConst_sound hpA hva
      refine ⟨vb, ?_, ?_⟩
      · simpa [splitBaseConst] using hvb
      · dsimp only [splitBaseConst, evalIntBinOp]; omega
    | var _ | bufField _ _ | constBuf _ | letE _ _ | binOp _ _ _ | not _
    | select _ _ _ | intrinsic _ _ | call _ _ =>
      cases a with
      | const k =>
        have hpB : isPureExpr _ = true := (Bool.and_eq_true _ _ |>.mp hp).2
        obtain ⟨vk, vb0, hvk, hvb0, rfl⟩ := evalPureInt_binOp_inv (Or.inl rfl) hpB h
        rw [evalPureInt_const] at hvk; cases hvk
        obtain ⟨vb, hvb, hEqB⟩ := splitBaseConst_sound hpB hvb0
        refine ⟨vb, ?_, ?_⟩
        · simpa [splitBaseConst] using hvb
        · simp only [splitBaseConst] at hEqB ⊢; simp only [evalIntBinOp]; omega
      | var _ | bufField _ _ | constBuf _ | letE _ _ | binOp _ _ _ | not _
      | select _ _ _ | intrinsic _ _ | call _ _ =>
        exact ⟨v, h, by simp [splitBaseConst]⟩
  | .binOp .sub a b, v, hp, h => by
    cases b with
    | const k =>
      have hpA : isPureExpr a = true := (Bool.and_eq_true _ _ |>.mp hp).1
      obtain ⟨va, vk, hva, hvk, rfl⟩ := evalPureInt_binOp_inv (Or.inr (Or.inl rfl)) rfl h
      rw [evalPureInt_const] at hvk; cases hvk
      obtain ⟨vb, hvb, hEqA⟩ := splitBaseConst_sound hpA hva
      refine ⟨vb, ?_, ?_⟩
      · simpa [splitBaseConst] using hvb
      · dsimp only [splitBaseConst, evalIntBinOp]; omega
    | var _ | bufField _ _ | constBuf _ | letE _ _ | binOp _ _ _ | not _
    | select _ _ _ | intrinsic _ _ | call _ _ =>
      exact ⟨v, h, by simp [splitBaseConst]⟩
  | .var _, v, _, h | .bufField _ _, v, _, h | .constBuf _, v, _, h | .letE _ _, v, _, h
  | .not _, v, _, h | .select _ _ _, v, _, h | .intrinsic _ _, v, _, h | .call _ _, v, _, h
  | .binOp .mul _ _, v, _, h | .binOp .div _ _, v, _, h | .binOp .mod _ _, v, _, h
  | .binOp .min _ _, v, _, h | .binOp .max _ _, v, _, h | .binOp .eq _ _, v, _, h
  | .binOp .ne _ _, v, _, h | .binOp .lt _ _, v, _, h | .binOp .le _ _, v, _, h
  | .binOp .and _ _, v, _, h | .binOp .or _ _, v, _, h =>
    ⟨v, h, by simp [splitBaseConst]⟩

theorem isPureExpr_splitBaseConst : ∀ {e : Expr},
    isPureExpr e = true → isPureExpr (splitBaseConst e).1 = true
  | .const _, _ => rfl
  | .binOp .add a b, hp => by
    cases b with
    | const k =>
      simpa [splitBaseConst] using isPureExpr_splitBaseConst (e := a) (Bool.and_eq_true _ _ |>.mp hp).1
    | var _ | bufField _ _ | constBuf _ | letE _ _ | binOp _ _ _ | not _
    | select _ _ _ | intrinsic _ _ | call _ _ =>
      cases a with
      | const k =>
        simpa [splitBaseConst] using isPureExpr_splitBaseConst (Bool.and_eq_true _ _ |>.mp hp).2
      | var _ | bufField _ _ | constBuf _ | letE _ _ | binOp _ _ _ | not _
      | select _ _ _ | intrinsic _ _ | call _ _ => exact hp
  | .binOp .sub a b, hp => by
    cases b with
    | const k =>
      simpa [splitBaseConst] using isPureExpr_splitBaseConst (e := a) (Bool.and_eq_true _ _ |>.mp hp).1
    | var _ | bufField _ _ | constBuf _ | letE _ _ | binOp _ _ _ | not _
    | select _ _ _ | intrinsic _ _ | call _ _ => exact hp
  | .var _, hp | .bufField _ _, hp | .constBuf _, hp | .letE _ _, hp
  | .not _, hp | .select _ _ _, hp | .intrinsic _ _, hp | .call _ _, hp
  | .binOp .mul _ _, hp | .binOp .div _ _, hp | .binOp .mod _ _, hp
  | .binOp .min _ _, hp | .binOp .max _ _, hp | .binOp .eq _ _, hp
  | .binOp .ne _ _, hp | .binOp .lt _ _, hp | .binOp .le _ _, hp
  | .binOp .and _ _, hp | .binOp .or _ _, hp => hp

/-- Check shifted-`min` on LHS (`(min x y) + c ≤ b`) or shifted-`max` on RHS (`a ≤ (max u v) + c`). -/
def proveLeShiftedStep (rec : Expr → Expr → Bool) (a b : Expr) : Bool :=
  let (ba, ca) := splitBaseConst a
  let (bb, cb) := splitBaseConst b
  (match ba with
   | .binOp .min x y =>
     ca != 0 && (rec (.binOp .add x (.const ca)) b || rec (.binOp .add y (.const ca)) b)
   | _ => false) ||
  (match bb with
   | .binOp .max u v =>
     cb != 0 && (rec a (.binOp .add u (.const cb)) || rec a (.binOp .add v (.const cb)))
   | _ => false)

/-- Fuel-bounded sound static inequality prover: `proveLeAux fuel a b = true` implies
    `va ≤ vb` whenever `evalPureInt a = .ok va` and `evalPureInt b = .ok vb`. -/
def proveLeAux : Nat → Expr → Expr → Bool
  | 0, a, b =>
    let (ba, ca) := splitBaseConst a
    let (bb, cb) := splitBaseConst b
    exprBeq ba bb && decide (ca ≤ cb)
  | fuel + 1, a, b =>
    let (ba, ca) := splitBaseConst a
    let (bb, cb) := splitBaseConst b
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
            (proveLeAux fuel x x' && proveLeAux fuel y y') ||
            (proveLeAux fuel x y' && proveLeAux fuel y x')
          | .binOp .sub x y, .binOp .sub x' y' =>
            proveLeAux fuel x x' && proveLeAux fuel y' y
          | .select _ t f, _ => proveLeAux fuel t b && proveLeAux fuel f b
          | _, .select _ t f => proveLeAux fuel a t && proveLeAux fuel a f
          | _, _ => false

def proveLe (a b : Expr) : Bool := proveLeAux 12 a b

/-- Helper: `exprBeq a b = true → evalPureInt fnEnv ρ a = evalPureInt fnEnv ρ b`. -/
theorem evalPureInt_of_exprBeq {fnEnv : PureExprEnv} {ρ : Env} {a b : Expr}
    (h : exprBeq a b = true) :
    evalPureInt fnEnv ρ a = evalPureInt fnEnv ρ b := by
  rw [exprBeq_eq_true_imp h]

theorem proveLeAux_sound {fnEnv : PureExprEnv} {ρ : Env} :
    ∀ (fuel : Nat) {a b : Expr} {va vb : Int},
      isPureExpr a = true → isPureExpr b = true →
      proveLeAux fuel a b = true →
      evalPureInt fnEnv ρ a = .ok va →
      evalPureInt fnEnv ρ b = .ok vb →
      va ≤ vb
  | 0, a, b, va, vb, hpA, hpB, hP, ha, hb => by
    simp only [proveLeAux, Bool.and_eq_true, decide_eq_true_eq] at hP
    obtain ⟨vba, hvba, rfl⟩ := splitBaseConst_sound hpA ha
    obtain ⟨vbb, hvbb, rfl⟩ := splitBaseConst_sound hpB hb
    rw [evalPureInt_of_exprBeq hP.1] at hvba
    rw [hvba, Except.ok.injEq] at hvbb; subst hvbb
    omega
  | fuel + 1, a, b, va, vb, hpA, hpB, hP, ha, hb => by
    unfold proveLeAux at hP
    by_cases hBase : (exprBeq (splitBaseConst a).1 (splitBaseConst b).1 &&
        decide ((splitBaseConst a).2 ≤ (splitBaseConst b).2)) = true
    · simp only [Bool.and_eq_true, decide_eq_true_eq] at hBase
      obtain ⟨vba, hvba, rfl⟩ := splitBaseConst_sound hpA ha
      obtain ⟨vbb, hvbb, rfl⟩ := splitBaseConst_sound hpB hb
      rw [evalPureInt_of_exprBeq hBase.1] at hvba
      rw [hvba, Except.ok.injEq] at hvbb; subst hvbb
      omega
    · simp only [hBase, Bool.false_eq_true, ↓reduceIte] at hP
      by_cases hSimpA : ((splitBaseConst a).2 == 0 && !exprBeq (splitBaseConst a).1 a) = true
      · simp only [hSimpA, ↓reduceIte] at hP
        simp only [Bool.and_eq_true, beq_iff_eq] at hSimpA
        obtain ⟨vba, hvba, hEqA⟩ := splitBaseConst_sound hpA ha
        have hvEq : va = vba := by rw [hSimpA.1] at hEqA; omega
        subst hvEq
        exact proveLeAux_sound fuel (isPureExpr_splitBaseConst hpA) hpB hP hvba hb
      simp only [hSimpA, Bool.false_eq_true, ↓reduceIte] at hP
      by_cases hSimpB : ((splitBaseConst b).2 == 0 && !exprBeq (splitBaseConst b).1 b) = true
      · simp only [hSimpB, ↓reduceIte] at hP
        simp only [Bool.and_eq_true, beq_iff_eq] at hSimpB
        obtain ⟨vbb, hvbb, hEqB⟩ := splitBaseConst_sound hpB hb
        have hvEq : vb = vbb := by rw [hSimpB.1] at hEqB; omega
        subst hvEq
        exact proveLeAux_sound fuel hpA (isPureExpr_splitBaseConst hpB) hP ha hvbb
      simp only [hSimpB, Bool.false_eq_true, ↓reduceIte] at hP
      split at hP
      · rename_i x y _
        have hpX := (Bool.and_eq_true _ _ |>.mp hpA).1
        have hpY := (Bool.and_eq_true _ _ |>.mp hpA).2
        simp only [Bool.and_eq_true] at hP
        obtain ⟨vx, vy, hvx, hvy, rfl⟩ := evalPureInt_binOp_inv (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr rfl)))))) hpY ha
        simp only [evalIntBinOp]
        exact max_le (proveLeAux_sound fuel hpX hpB hP.1 hvx hb) (proveLeAux_sound fuel hpY hpB hP.2 hvy hb)
      · rename_i x y _
        have hpX := (Bool.and_eq_true _ _ |>.mp hpA).1
        have hpY := (Bool.and_eq_true _ _ |>.mp hpA).2
        simp only [Bool.or_eq_true] at hP
        obtain ⟨vx, vy, hvx, hvy, rfl⟩ := evalPureInt_binOp_inv (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl rfl)))))) hpY ha
        simp only [evalIntBinOp]
        rcases hP with h1 | h2
        · exact le_trans (min_le_left _ _) (proveLeAux_sound fuel hpX hpB h1 hvx hb)
        · exact le_trans (min_le_right _ _) (proveLeAux_sound fuel hpY hpB h2 hvy hb)
      · rename_i u v _
        have hpU := (Bool.and_eq_true _ _ |>.mp hpB).1
        have hpV := (Bool.and_eq_true _ _ |>.mp hpB).2
        simp only [Bool.or_eq_true] at hP
        obtain ⟨vu, vv, hvu, hvv, rfl⟩ := evalPureInt_binOp_inv (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr rfl)))))) hpV hb
        simp only [evalIntBinOp]
        rcases hP with h1 | h2
        · exact le_trans (proveLeAux_sound fuel hpA hpU h1 ha hvu) (le_max_left _ _)
        · exact le_trans (proveLeAux_sound fuel hpA hpV h2 ha hvv) (le_max_right _ _)
      · rename_i u v _
        have hpU := (Bool.and_eq_true _ _ |>.mp hpB).1
        have hpV := (Bool.and_eq_true _ _ |>.mp hpB).2
        simp only [Bool.and_eq_true] at hP
        obtain ⟨vu, vv, hvu, hvv, rfl⟩ := evalPureInt_binOp_inv (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl rfl)))))) hpV hb
        simp only [evalIntBinOp]
        exact le_min (proveLeAux_sound fuel hpA hpU hP.1 ha hvu) (proveLeAux_sound fuel hpA hpV hP.2 ha hvv)
      · by_cases hShift : proveLeShiftedStep (proveLeAux fuel) a b = true
        · unfold proveLeShiftedStep at hShift
          simp only [Bool.or_eq_true] at hShift
          rcases hShift with hShMin | hShMax
          · cases hBA : (splitBaseConst a).1 with
            | binOp op x y =>
              cases op with
              | min =>
                simp only [hBA, Bool.and_eq_true, Bool.or_eq_true] at hShMin
                have hpBA := isPureExpr_splitBaseConst hpA
                rw [hBA] at hpBA
                have hpX := (Bool.and_eq_true _ _ |>.mp hpBA).1
                have hpY := (Bool.and_eq_true _ _ |>.mp hpBA).2
                obtain ⟨vba, hvba, rfl⟩ := splitBaseConst_sound hpA ha
                rw [hBA] at hvba
                obtain ⟨vx, vy, hvx, hvy, rfl⟩ := evalPureInt_binOp_inv (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl rfl)))))) hpY hvba
                simp only [evalIntBinOp]
                rcases hShMin.2 with h1 | h2
                · have hxC : evalPureInt fnEnv ρ (.binOp .add x (.const (splitBaseConst a).2)) = .ok (vx + (splitBaseConst a).2) :=
                    evalPureInt_binOp (op := .add) rfl hvx (evalPureInt_const fnEnv ρ _)
                  have hle := proveLeAux_sound fuel (by simp [isPureExpr, hpX]) hpB h1 hxC hb
                  omega
                · have hyC : evalPureInt fnEnv ρ (.binOp .add y (.const (splitBaseConst a).2)) = .ok (vy + (splitBaseConst a).2) :=
                    evalPureInt_binOp (op := .add) rfl hvy (evalPureInt_const fnEnv ρ _)
                  have hle := proveLeAux_sound fuel (by simp [isPureExpr, hpY]) hpB h2 hyC hb
                  omega
              | add | sub | mul | div | mod | max | eq | ne | lt | le | and | or =>
                simp [hBA] at hShMin
            | var _ | bufField _ _ | const _ | constBuf _ | letE _ _ | not _
            | select _ _ _ | intrinsic _ _ | call _ _ => simp [hBA] at hShMin
          · cases hBB : (splitBaseConst b).1 with
            | binOp op u v =>
              cases op with
              | max =>
                simp only [hBB, Bool.and_eq_true, Bool.or_eq_true] at hShMax
                have hpBB := isPureExpr_splitBaseConst hpB
                rw [hBB] at hpBB
                have hpU := (Bool.and_eq_true _ _ |>.mp hpBB).1
                have hpV := (Bool.and_eq_true _ _ |>.mp hpBB).2
                obtain ⟨vbb, hvbb, rfl⟩ := splitBaseConst_sound hpB hb
                rw [hBB] at hvbb
                obtain ⟨vu, vv, hvu, hvv, rfl⟩ := evalPureInt_binOp_inv (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr rfl)))))) hpV hvbb
                simp only [evalIntBinOp]
                rcases hShMax.2 with h1 | h2
                · have huC : evalPureInt fnEnv ρ (.binOp .add u (.const (splitBaseConst b).2)) = .ok (vu + (splitBaseConst b).2) :=
                    evalPureInt_binOp (op := .add) rfl hvu (evalPureInt_const fnEnv ρ _)
                  have hle := proveLeAux_sound fuel hpA (by simp [isPureExpr, hpU]) h1 ha huC
                  omega
                · have hvC : evalPureInt fnEnv ρ (.binOp .add v (.const (splitBaseConst b).2)) = .ok (vv + (splitBaseConst b).2) :=
                    evalPureInt_binOp (op := .add) rfl hvv (evalPureInt_const fnEnv ρ _)
                  have hle := proveLeAux_sound fuel hpA (by simp [isPureExpr, hpV]) h2 ha hvC
                  omega
              | add | sub | mul | div | mod | min | eq | ne | lt | le | and | or =>
                simp [hBB] at hShMax
            | var _ | bufField _ _ | const _ | constBuf _ | letE _ _ | not _
            | select _ _ _ | intrinsic _ _ | call _ _ => simp [hBB] at hShMax
        · rw [ite_eq_right_iff.mpr (fun h => absurd h hShift)] at hP
          split at hP
          · rename_i x y x' y'
            have hpX := (Bool.and_eq_true _ _ |>.mp hpA).1
            have hpY := (Bool.and_eq_true _ _ |>.mp hpA).2
            have hpX' := (Bool.and_eq_true _ _ |>.mp hpB).1
            have hpY' := (Bool.and_eq_true _ _ |>.mp hpB).2
            simp only [Bool.or_eq_true, Bool.and_eq_true] at hP
            obtain ⟨vx, vy, hvx, hvy, rfl⟩ := evalPureInt_binOp_inv (Or.inl rfl) hpY ha
            obtain ⟨vu, vv, hvu, hvv, rfl⟩ := evalPureInt_binOp_inv (Or.inl rfl) hpY' hb
            simp only [evalIntBinOp]
            rcases hP with ⟨h1, h2⟩ | ⟨h1, h2⟩
            · have := proveLeAux_sound fuel hpX hpX' h1 hvx hvu
              have := proveLeAux_sound fuel hpY hpY' h2 hvy hvv
              omega
            · have := proveLeAux_sound fuel hpX hpY' h1 hvx hvv
              have := proveLeAux_sound fuel hpY hpX' h2 hvy hvu
              omega
          · rename_i x y x' y'
            have hpX := (Bool.and_eq_true _ _ |>.mp hpA).1
            have hpY := (Bool.and_eq_true _ _ |>.mp hpA).2
            have hpX' := (Bool.and_eq_true _ _ |>.mp hpB).1
            have hpY' := (Bool.and_eq_true _ _ |>.mp hpB).2
            simp only [Bool.and_eq_true] at hP
            obtain ⟨vx, vy, hvx, hvy, rfl⟩ := evalPureInt_binOp_inv (Or.inr (Or.inl rfl)) hpY ha
            obtain ⟨vu, vv, hvu, hvv, rfl⟩ := evalPureInt_binOp_inv (Or.inr (Or.inl rfl)) hpY' hb
            simp only [evalIntBinOp]
            have := proveLeAux_sound fuel hpX hpX' hP.1 hvx hvu
            have := proveLeAux_sound fuel hpY' hpY hP.2 hvv hvy
            omega
          · rename_i c t f _
            simp only [isPureExpr, Bool.and_eq_true] at hpA
            simp only [Bool.and_eq_true] at hP
            rcases evalPureInt_select_inv hpA.1.2 hpA.2 ha with ht | hf
            · exact proveLeAux_sound fuel hpA.1.2 hpB hP.1 ht hb
            · exact proveLeAux_sound fuel hpA.2 hpB hP.2 hf hb
          · rename_i c t f _
            simp only [isPureExpr, Bool.and_eq_true] at hpB
            simp only [Bool.and_eq_true] at hP
            rcases evalPureInt_select_inv hpB.1.2 hpB.2 hb with ht | hf
            · exact proveLeAux_sound fuel hpA hpB.1.2 hP.1 ha ht
            · exact proveLeAux_sound fuel hpA hpB.2 hP.2 ha hf
          · cases hP

theorem proveLe_sound {fnEnv : PureExprEnv} {ρ : Env} {a b : Expr} {va vb : Int}
    (hpA : isPureExpr a = true) (hpB : isPureExpr b = true)
    (hP : proveLe a b = true)
    (ha : evalPureInt fnEnv ρ a = .ok va)
    (hb : evalPureInt fnEnv ρ b = .ok vb) : va ≤ vb :=
  proveLeAux_sound 12 hpA hpB hP ha hb

/-- Sound static inequality `a ≠ b`: true if `a + 1 ≤ b` or `b + 1 ≤ a`. -/
def proveNe (a b : Expr) : Bool :=
  proveLe (.add a (.const 1)) b || proveLe (.add b (.const 1)) a

theorem proveNe_sound {fnEnv : PureExprEnv} {ρ : Env} {a b : Expr} {va vb : Int}
    (hpA : isPureExpr a = true) (hpB : isPureExpr b = true)
    (hP : proveNe a b = true)
    (ha : evalPureInt fnEnv ρ a = .ok va)
    (hb : evalPureInt fnEnv ρ b = .ok vb) : va ≠ vb := by
  unfold proveNe at hP
  simp only [Bool.or_eq_true] at hP
  rcases hP with h1 | h2
  · have hA1 : evalPureInt fnEnv ρ (.add a (.const 1)) = .ok (va + 1) :=
      evalPureInt_binOp (op := .add) rfl ha (evalPureInt_const fnEnv ρ 1)
    have hpA1 : isPureExpr (.add a (.const 1)) = true := by simp [Expr.add, isPureExpr, hpA]
    have := proveLe_sound hpA1 hpB h1 hA1 hb; omega
  · have hB1 : evalPureInt fnEnv ρ (.add b (.const 1)) = .ok (vb + 1) :=
      evalPureInt_binOp (op := .add) rfl hb (evalPureInt_const fnEnv ρ 1)
    have hpB1 : isPureExpr (.add b (.const 1)) = true := by simp [Expr.add, isPureExpr, hpB]
    have := proveLe_sound hpB1 hpA h2 hB1 ha; omega

/-- Match a self-empty-guarded interval `[select (hi < lo) 1 lo, select (hi < lo) 0 hi]`. -/
def isSelfEmptyGuard? (iv : IntervalExpr) : Option (Expr × Expr) :=
  match iv.min, iv.max with
  | some (.select (.binOp .lt hi1 lo1) (.const 1) lo2),
    some (.select (.binOp .lt hi2 lo2') (.const 0) hi2') =>
    if exprBeq lo1 lo2 && exprBeq lo1 lo2' && exprBeq hi1 hi2 && exprBeq hi1 hi2' then
      some (lo1, hi1)
    else none
  | _, _ => none

/-- Match either a direct empty-guarded interval or one shifted by a common `+ k` or `- k`,
    returning an inner interval `(lo', hi')` that is semantically identical whenever the guard
    is false (and the outer interval is empty whenever the guard is true). -/
def matchShiftedGuardEmpty? (iv : IntervalExpr) : Option (Expr × Expr) :=
  match matchGuardEmpty? iv with
  | some (_, lo', hi') => some (lo', hi')
  | none =>
    match iv.min, iv.max with
    | some (.binOp .add (.select c1 (.const 1) lo') k1),
      some (.binOp .add (.select c2 (.const 0) hi') k2) =>
      if exprBeq c1 c2 && exprBeq k1 k2 then some (.add lo' k1, .add hi' k1) else none
    | some (.binOp .sub (.select c1 (.const 1) lo') k1),
      some (.binOp .sub (.select c2 (.const 0) hi') k2) =>
      if exprBeq c1 c2 && exprBeq k1 k2 then some (.sub lo' k1, .sub hi' k1) else none
    | _, _ => none

theorem matchShiftedGuardEmpty?_sound {fnEnv : PureExprEnv} {ρ : Env}
    {iv : IntervalExpr} {lo' hi' : Expr} {oi : Option Int × Option Int}
    (hS : IntervalSafe (fun _ => True) iv)
    (hM : matchShiftedGuardEmpty? iv = some (lo', hi'))
    (hEv : evalPureInterval fnEnv ρ iv = .ok oi) :
    IntervalSafe (fun _ => True) ⟨some lo', some hi'⟩ ∧
    ((∃ lo hi, oi.1 = some lo ∧ oi.2 = some hi ∧ hi < lo) ∨
      evalPureInterval fnEnv ρ ⟨some lo', some hi'⟩ = .ok oi) := by
  rcases oi with ⟨lo?, hi?⟩
  obtain ⟨hLo, hHi⟩ := (evalPureInterval_iff fnEnv ρ iv lo? hi?).mp hEv
  unfold matchShiftedGuardEmpty? at hM
  cases hGE : matchGuardEmpty? iv with
  | some trip =>
    rcases trip with ⟨cond, l0, h0⟩
    simp only [hGE, Option.some.injEq, Prod.mk.injEq] at hM
    rcases hM with ⟨hlEq, hhEq⟩; subst l0; subst h0
    have hSpec := matchGuardEmpty?_spec hGE
    have hSM := hS.1 (.select cond (.const 1) lo') (by rw [hSpec])
    have hSH := hS.2 (.select cond (.const 0) hi') (by rw [hSpec])
    have hPLo' : isPureExpr lo' = true := (Bool.and_eq_true _ _ |>.mp hSM.1).2
    have hPHi' : isPureExpr hi' = true := (Bool.and_eq_true _ _ |>.mp hSH.1).2
    have hSafe' : IntervalSafe (fun _ => True) ⟨some lo', some hi'⟩ :=
      ⟨fun e he => by
         cases he
         refine ⟨hPLo', (Bool.and_eq_true _ _ |>.mp hSM.2.1).2, fun _ _ => trivial⟩,
       fun e he => by
         cases he
         refine ⟨hPHi', (Bool.and_eq_true _ _ |>.mp hSH.2.1).2, fun _ _ => trivial⟩⟩
    refine ⟨hSafe', ?_⟩
    rw [hSpec] at hLo hHi
    cases lo? with
    | none => simp [OptEndpointEval] at hLo
    | some vLo =>
      cases hi? with
      | none => simp [OptEndpointEval] at hHi
      | some vHi =>
        dsimp only [OptEndpointEval] at hLo hHi
        obtain ⟨vc1, hvc1, hBr1⟩ := evalPureInt_select_cond_inv rfl hPLo' hLo
        obtain ⟨vc2, hvc2, hBr2⟩ := evalPureInt_select_cond_inv rfl hPHi' hHi
        rw [hvc1, Except.ok.injEq] at hvc2; subst vc2
        rcases hBr1 with ⟨hTr, h1⟩ | ⟨hFl, hLo'⟩
        · rcases hBr2 with ⟨_, h0⟩ | ⟨hFl, _⟩
          · rw [evalPureInt_const] at h1 h0; cases h1; cases h0
            exact Or.inl ⟨1, 0, rfl, rfl, by omega⟩
          · rw [hTr] at hFl; cases hFl
        · rcases hBr2 with ⟨hTr, _⟩ | ⟨_, hHi'⟩
          · rw [hFl] at hTr; cases hTr
          · exact Or.inr ((evalPureInterval_iff ..).mpr ⟨hLo', hHi'⟩)
  | none =>
    simp only [hGE] at hM
    rcases iv with ⟨min?, max?⟩
    dsimp only at hM hLo hHi
    split at hM
    · rename_i c1 lo1 k1 c2 hi1 k2
      split at hM
      · rename_i hEqC
        simp only [Bool.and_eq_true] at hEqC
        have hcEq := exprBeq_eq_true_imp hEqC.1; subst c2
        have hkEq := exprBeq_eq_true_imp hEqC.2; subst k2
        simp only [Option.some.injEq, Prod.mk.injEq] at hM
        rcases hM with ⟨rfl, rfl⟩
        have hSM := hS.1 _ rfl
        have hSH := hS.2 _ rfl
        have hP1 := Bool.and_eq_true _ _ |>.mp hSM.1
        have hP2 := Bool.and_eq_true _ _ |>.mp hSH.1
        have hPLo1 := (Bool.and_eq_true _ _ |>.mp hP1.1).2
        have hPHi1 := (Bool.and_eq_true _ _ |>.mp hP2.1).2
        have hNB1 := Bool.and_eq_true _ _ |>.mp hSM.2.1
        have hNB2 := Bool.and_eq_true _ _ |>.mp hSH.2.1
        refine ⟨⟨fun e he => by
          cases he
          refine ⟨by simp [Expr.add, isPureExpr, hPLo1, hP1.2],
            by simp [Expr.add, exprHasNoBufField, (Bool.and_eq_true _ _ |>.mp hNB1.1).2, hNB1.2],
            fun _ _ => trivial⟩,
          fun e he => by
          cases he
          refine ⟨by simp [Expr.add, isPureExpr, hPHi1, hP1.2],
            by simp [Expr.add, exprHasNoBufField, (Bool.and_eq_true _ _ |>.mp hNB2.1).2, hNB1.2],
            fun _ _ => trivial⟩⟩, ?_⟩
        cases lo? with
        | none => simp [OptEndpointEval] at hLo
        | some vLo =>
          cases hi? with
          | none => simp [OptEndpointEval] at hHi
          | some vHi =>
            dsimp only [OptEndpointEval] at hLo hHi
            obtain ⟨vS1, vk1, hS1, hk1, rfl⟩ := evalPureInt_binOp_inv (Or.inl rfl) hP1.2 hLo
            obtain ⟨vS2, vk2, hS2, hk2, rfl⟩ := evalPureInt_binOp_inv (Or.inl rfl) hP1.2 hHi
            rw [hk1, Except.ok.injEq] at hk2; subst vk2
            obtain ⟨vc1, hvc1, hBr1⟩ := evalPureInt_select_cond_inv rfl hPLo1 hS1
            obtain ⟨vc2, hvc2, hBr2⟩ := evalPureInt_select_cond_inv rfl hPHi1 hS2
            rw [hvc1, Except.ok.injEq] at hvc2; subst vc2
            rcases hBr1 with ⟨hTr, h1⟩ | ⟨hFl, hLo1⟩
            · rcases hBr2 with ⟨_, h0⟩ | ⟨hFl, _⟩
              · rw [evalPureInt_const] at h1 h0; cases h1; cases h0
                exact Or.inl ⟨evalIntBinOp .add 1 vk1, evalIntBinOp .add 0 vk1, rfl, rfl, by simp [evalIntBinOp]⟩
              · rw [hTr] at hFl; cases hFl
            · rcases hBr2 with ⟨hTr, _⟩ | ⟨_, hHi1⟩
              · rw [hFl] at hTr; cases hTr
              · exact Or.inr ((evalPureInterval_iff ..).mpr
                  ⟨evalPureInt_binOp (op := .add) hP1.2 hLo1 hk1,
                   evalPureInt_binOp (op := .add) hP1.2 hHi1 hk1⟩)
      · cases hM
    · rename_i c1 lo1 k1 c2 hi1 k2
      split at hM
      · rename_i hEqC
        simp only [Bool.and_eq_true] at hEqC
        have hcEq := exprBeq_eq_true_imp hEqC.1; subst c2
        have hkEq := exprBeq_eq_true_imp hEqC.2; subst k2
        simp only [Option.some.injEq, Prod.mk.injEq] at hM
        rcases hM with ⟨rfl, rfl⟩
        have hSM := hS.1 _ rfl
        have hSH := hS.2 _ rfl
        have hP1 := Bool.and_eq_true _ _ |>.mp hSM.1
        have hP2 := Bool.and_eq_true _ _ |>.mp hSH.1
        have hPLo1 := (Bool.and_eq_true _ _ |>.mp hP1.1).2
        have hPHi1 := (Bool.and_eq_true _ _ |>.mp hP2.1).2
        have hNB1 := Bool.and_eq_true _ _ |>.mp hSM.2.1
        have hNB2 := Bool.and_eq_true _ _ |>.mp hSH.2.1
        refine ⟨⟨fun e he => by
          cases he
          refine ⟨by simp [Expr.sub, isPureExpr, hPLo1, hP1.2],
            by simp [Expr.sub, exprHasNoBufField, (Bool.and_eq_true _ _ |>.mp hNB1.1).2, hNB1.2],
            fun _ _ => trivial⟩,
          fun e he => by
          cases he
          refine ⟨by simp [Expr.sub, isPureExpr, hPHi1, hP1.2],
            by simp [Expr.sub, exprHasNoBufField, (Bool.and_eq_true _ _ |>.mp hNB2.1).2, hNB1.2],
            fun _ _ => trivial⟩⟩, ?_⟩
        cases lo? with
        | none => simp [OptEndpointEval] at hLo
        | some vLo =>
          cases hi? with
          | none => simp [OptEndpointEval] at hHi
          | some vHi =>
            dsimp only [OptEndpointEval] at hLo hHi
            obtain ⟨vS1, vk1, hS1, hk1, rfl⟩ := evalPureInt_binOp_inv (Or.inr (Or.inl rfl)) hP1.2 hLo
            obtain ⟨vS2, vk2, hS2, hk2, rfl⟩ := evalPureInt_binOp_inv (Or.inr (Or.inl rfl)) hP1.2 hHi
            rw [hk1, Except.ok.injEq] at hk2; subst vk2
            obtain ⟨vc1, hvc1, hBr1⟩ := evalPureInt_select_cond_inv rfl hPLo1 hS1
            obtain ⟨vc2, hvc2, hBr2⟩ := evalPureInt_select_cond_inv rfl hPHi1 hS2
            rw [hvc1, Except.ok.injEq] at hvc2; subst vc2
            rcases hBr1 with ⟨hTr, h1⟩ | ⟨hFl, hLo1⟩
            · rcases hBr2 with ⟨_, h0⟩ | ⟨hFl, _⟩
              · rw [evalPureInt_const] at h1 h0; cases h1; cases h0
                exact Or.inl ⟨evalIntBinOp .sub 1 vk1, evalIntBinOp .sub 0 vk1, rfl, rfl, by simp [evalIntBinOp]⟩
              · rw [hTr] at hFl; cases hFl
            · rcases hBr2 with ⟨hTr, _⟩ | ⟨_, hHi1⟩
              · rw [hFl] at hTr; cases hTr
              · exact Or.inr ((evalPureInterval_iff ..).mpr
                  ⟨evalPureInt_binOp (op := .sub) hP1.2 hLo1 hk1,
                   evalPureInt_binOp (op := .sub) hP1.2 hHi1 hk1⟩)
      · cases hM
    · cases hM

theorem isSelfEmptyGuard?_sound {fnEnv : PureExprEnv} {ρ : Env}
    {iv : IntervalExpr} {lo' hi' : Expr} {oi : Option Int × Option Int}
    (hS : IntervalSafe (fun _ => True) iv)
    (hM : isSelfEmptyGuard? iv = some (lo', hi'))
    (hEv : evalPureInterval fnEnv ρ iv = .ok oi) :
    IntervalSafe (fun _ => True) ⟨some lo', some hi'⟩ ∧
    ∃ vLo vHi : Int,
      evalPureInterval fnEnv ρ ⟨some lo', some hi'⟩ = .ok (some vLo, some vHi) ∧
      ((vHi < vLo ∧ oi = (some 1, some 0)) ∨ (vLo ≤ vHi ∧ oi = (some vLo, some vHi))) := by
  rcases oi with ⟨lo?, hi?⟩
  obtain ⟨hLo, hHi⟩ := (evalPureInterval_iff fnEnv ρ iv lo? hi?).mp hEv
  unfold isSelfEmptyGuard? at hM
  rcases iv with ⟨min?, max?⟩
  dsimp only at hM hLo hHi
  split at hM
  · rename_i hi1 lo1 lo2 hi2 lo2' hi2'
    split at hM
    · rename_i hEqs
      simp only [Bool.and_eq_true] at hEqs
      have h1 := exprBeq_eq_true_imp hEqs.1.1.1; subst lo2
      have h2 := exprBeq_eq_true_imp hEqs.1.1.2; subst lo2'
      have h3 := exprBeq_eq_true_imp hEqs.1.2; subst hi2
      have h4 := exprBeq_eq_true_imp hEqs.2; subst hi2'
      simp only [Option.some.injEq, Prod.mk.injEq] at hM
      rcases hM with ⟨hlEq, hhEq⟩; subst lo1; subst hi1
      have hSM := hS.1 _ rfl
      have hSH := hS.2 _ rfl
      have hPLo' := (Bool.and_eq_true _ _ |>.mp hSM.1).2
      have hPHi' := (Bool.and_eq_true _ _ |>.mp hSH.1).2
      refine ⟨⟨fun e he => by
        cases he; exact ⟨hPLo', (Bool.and_eq_true _ _ |>.mp hSM.2.1).2, fun _ _ => trivial⟩,
        fun e he => by
        cases he; exact ⟨hPHi', (Bool.and_eq_true _ _ |>.mp hSH.2.1).2, fun _ _ => trivial⟩⟩, ?_⟩
      cases lo? with
      | none => simp [OptEndpointEval] at hLo
      | some vLo =>
        cases hi? with
        | none => simp [OptEndpointEval] at hHi
        | some vHi =>
          dsimp only [OptEndpointEval] at hLo hHi
          obtain ⟨vc1, hvc1, hBr1⟩ := evalPureInt_select_cond_inv rfl hPLo' hLo
          obtain ⟨vc2, hvc2, hBr2⟩ := evalPureInt_select_cond_inv rfl hPHi' hHi
          rw [hvc1, Except.ok.injEq] at hvc2; subst vc2
          unfold evalPureExpr at hvc1
          simp only [evalExpr, bind, Except.bind] at hvc1
          cases ha' : evalExpr fnEnv (fun _ => false) ρ {} hi' with
          | error _ => simp [ha', Except.map] at hvc1
          | ok pa =>
            rcases pa with ⟨rvh, sth⟩
            simp only [ha'] at hvc1
            rw [evalExpr_eq_evalPureExpr hPLo'] at hvc1
            cases hb' : evalPureExpr fnEnv ρ lo' with
            | error _ => simp [hb', Except.map] at hvc1
            | ok rvl =>
              simp only [hb', Except.map] at hvc1
              cases rvh <;> cases rvl <;> simp [evalBinOp] at hvc1
              rename_i vh vl
              subst vc1
              have hvh : evalPureInt fnEnv ρ hi' = .ok vh := by
                unfold evalPureInt evalPureExpr; rw [ha']; rfl
              have hvl : evalPureInt fnEnv ρ lo' = .ok vl := by
                unfold evalPureInt; rw [hb']; rfl
              refine ⟨vl, vh, (evalPureInterval_iff ..).mpr ⟨hvl, hvh⟩, ?_⟩
              by_cases hlt : vh < vl
              · have hTr : (RuntimeVal.int (evalIntBinOp .lt vh vl)).isTruthy = true := by
                  simp [RuntimeVal.isTruthy, evalIntBinOp, ofBool, hlt]
                rcases hBr1 with ⟨_, h1'⟩ | ⟨hF, _⟩
                · rcases hBr2 with ⟨_, h0'⟩ | ⟨hF, _⟩
                  · rw [evalPureInt_const] at h1' h0'; cases h1'; cases h0'
                    exact Or.inl ⟨hlt, rfl⟩
                  · rw [hTr] at hF; cases hF
                · rw [hTr] at hF; cases hF
              · have hFl : (RuntimeVal.int (evalIntBinOp .lt vh vl)).isTruthy = false := by
                  simp [RuntimeVal.isTruthy, evalIntBinOp, ofBool, hlt]
                rcases hBr1 with ⟨hT, _⟩ | ⟨_, hLo1⟩
                · rw [hFl] at hT; cases hT
                · rcases hBr2 with ⟨hT, _⟩ | ⟨_, hHi1⟩
                  · rw [hFl] at hT; cases hT
                  · rw [hvl, Except.ok.injEq] at hLo1; subst vLo
                    rw [hvh, Except.ok.injEq] at hHi1; subst vHi
                    exact Or.inr ⟨by omega, rfl⟩
    · cases hM
  · cases hM

/-- Match an empty-guarded interval with a `<`-comparison condition:
    `[select (hi0 < lo0) 1 loR, select (hi0 < lo0) 0 hiR]`. -/
def matchGuardEmptyWithLtCond? (iv : IntervalExpr) : Option (Expr × Expr × Expr × Expr) :=
  match iv.min, iv.max with
  | some (.select (.binOp .lt hi1 lo1) (.const 1) loR),
    some (.select (.binOp .lt hi2 lo2) (.const 0) hiR) =>
    if exprBeq hi1 hi2 && exprBeq lo1 lo2 then some (hi1, lo1, loR, hiR) else none
  | _, _ => none

theorem matchGuardEmptyWithLtCond?_sound {fnEnv : PureExprEnv} {ρ : Env}
    {iv : IntervalExpr} {hi0 lo0 loR hiR : Expr} {oi : Option Int × Option Int}
    (hS : IntervalSafe (fun _ => True) iv)
    (hM : matchGuardEmptyWithLtCond? iv = some (hi0, lo0, loR, hiR))
    (hEv : evalPureInterval fnEnv ρ iv = .ok oi) :
    IntervalSafe (fun _ => True) ⟨some loR, some hiR⟩ ∧
    isPureExpr hi0 = true ∧ isPureExpr lo0 = true ∧
    ∃ vHi0 vLo0 : Int,
      evalPureInt fnEnv ρ hi0 = .ok vHi0 ∧
      evalPureInt fnEnv ρ lo0 = .ok vLo0 ∧
      ((vHi0 < vLo0 ∧ oi = (some 1, some 0)) ∨
       (vLo0 ≤ vHi0 ∧ evalPureInterval fnEnv ρ ⟨some loR, some hiR⟩ = .ok oi)) := by
  rcases oi with ⟨lo?, hi?⟩
  obtain ⟨hLo, hHi⟩ := (evalPureInterval_iff fnEnv ρ iv lo? hi?).mp hEv
  unfold matchGuardEmptyWithLtCond? at hM
  rcases iv with ⟨min?, max?⟩
  dsimp only at hM hLo hHi
  split at hM
  · rename_i hi1 lo1 loR1 hi2 lo2 hiR1
    split at hM
    · rename_i hEqs
      simp only [Bool.and_eq_true] at hEqs
      have h1 := exprBeq_eq_true_imp hEqs.1; subst hi2
      have h2 := exprBeq_eq_true_imp hEqs.2; subst lo2
      simp only [Option.some.injEq, Prod.mk.injEq] at hM
      rcases hM with ⟨hHiEq, hLoEq, hLoREq, hHiREq⟩
      subst hi1; subst lo1; subst loR1; subst hiR1
      have hSM := hS.1 _ rfl
      have hSH := hS.2 _ rfl
      have hPM := hSM.1
      have hPH := hSH.1
      simp only [isPureExpr, Bool.and_eq_true] at hPM hPH
      have hPLo0 := hPM.1.1.2
      have hPHi0 := hPM.1.1.1
      have hPLoR := hPM.2
      have hPHiR := hPH.2
      refine ⟨⟨fun e he => by
          cases he; exact ⟨hPLoR, (Bool.and_eq_true _ _ |>.mp hSM.2.1).2, fun _ _ => trivial⟩,
        fun e he => by
          cases he; exact ⟨hPHiR, (Bool.and_eq_true _ _ |>.mp hSH.2.1).2, fun _ _ => trivial⟩⟩,
        hPHi0, hPLo0, ?_⟩
      cases lo? with
      | none => simp [OptEndpointEval] at hLo
      | some vLo =>
        cases hi? with
        | none => simp [OptEndpointEval] at hHi
        | some vHi =>
          dsimp only [OptEndpointEval] at hLo hHi
          obtain ⟨vc1, hvc1, hBr1⟩ := evalPureInt_select_cond_inv rfl hPLoR hLo
          obtain ⟨vc2, hvc2, hBr2⟩ := evalPureInt_select_cond_inv rfl hPHiR hHi
          rw [hvc1, Except.ok.injEq] at hvc2; subst vc2
          unfold evalPureExpr at hvc1
          simp only [evalExpr, bind, Except.bind] at hvc1
          cases ha' : evalExpr fnEnv (fun _ => false) ρ {} hi0 with
          | error _ => simp [ha', Except.map] at hvc1
          | ok pa =>
            rcases pa with ⟨rvh, sth⟩
            simp only [ha'] at hvc1
            rw [evalExpr_eq_evalPureExpr hPLo0] at hvc1
            cases hb' : evalPureExpr fnEnv ρ lo0 with
            | error _ => simp [hb', Except.map] at hvc1
            | ok rvl =>
              simp only [hb', Except.map] at hvc1
              cases rvh <;> cases rvl <;> simp [evalBinOp] at hvc1
              rename_i vh vl
              subst vc1
              have hvh : evalPureInt fnEnv ρ hi0 = .ok vh := by
                unfold evalPureInt evalPureExpr; rw [ha']; rfl
              have hvl : evalPureInt fnEnv ρ lo0 = .ok vl := by
                unfold evalPureInt; rw [hb']; rfl
              refine ⟨vh, vl, hvh, hvl, ?_⟩
              by_cases hlt : vh < vl
              · have hTr : (RuntimeVal.int (evalIntBinOp .lt vh vl)).isTruthy = true := by
                  simp [RuntimeVal.isTruthy, evalIntBinOp, ofBool, hlt]
                rcases hBr1 with ⟨_, h1'⟩ | ⟨hF, _⟩
                · rcases hBr2 with ⟨_, h0'⟩ | ⟨hF, _⟩
                  · rw [evalPureInt_const] at h1' h0'; cases h1'; cases h0'
                    exact Or.inl ⟨hlt, rfl⟩
                  · rw [hTr] at hF; cases hF
                · rw [hTr] at hF; cases hF
              · have hFl : (RuntimeVal.int (evalIntBinOp .lt vh vl)).isTruthy = false := by
                  simp [RuntimeVal.isTruthy, evalIntBinOp, ofBool, hlt]
                rcases hBr1 with ⟨hT, _⟩ | ⟨_, hLo1⟩
                · rw [hFl] at hT; cases hT
                · rcases hBr2 with ⟨hT, _⟩ | ⟨_, hHi1⟩
                  · rw [hFl] at hT; cases hT
                  · exact Or.inr ⟨by omega, (evalPureInterval_iff ..).mpr ⟨hLo1, hHi1⟩⟩
    · cases hM
  · cases hM

/-- Fuel-bounded sound static interval subset check `ivA ⊆ ivB`:
    handles direct `proveLe` comparisons, recursively peels empty-guarded (and shifted empty-guarded)
    `ivA`, splits intersected `ivB`, and peels self- or shift-implied empty-guarded `ivB`. -/
def proveIntervalSubsetAux : Nat → IntervalExpr → IntervalExpr → Bool
  | 0, _, _ => false
  | fuel + 1, ivA, ivB =>
    let loOk := match ivB.min with
      | none => true
      | some loB => match ivA.min with
        | some loA => proveLe loB loA
        | none => false
    let hiOk := match ivB.max with
      | none => true
      | some hiB => match ivA.max with
        | some hiA => proveLe hiA hiB
        | none => false
    if loOk && hiOk then true
    else
      let byPeelA :=
        match matchShiftedGuardEmpty? ivA with
        | some (loA', hiA') => proveIntervalSubsetAux fuel ⟨some loA', some hiA'⟩ ivB
        | none => false
      let byInterB :=
        match ivB.min, ivB.max with
        | some (.binOp .max lb1 lb2), some (.binOp .min hb1 hb2) =>
          proveIntervalSubsetAux fuel ivA ⟨some lb1, some hb1⟩ &&
          proveIntervalSubsetAux fuel ivA ⟨some lb2, some hb2⟩
        | _, _ => false
      let byPeelB :=
        match matchGuardEmptyWithLtCond? ivB with
        | some (hi0, lo0, loR, hiR) =>
          if exprBeq lo0 loR && exprBeq hi0 hiR then
            proveIntervalSubsetAux fuel ivA ⟨some loR, some hiR⟩
          else
            match ivA.min, ivA.max with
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

theorem proveIntervalSubsetAux_sound {fnEnv : PureExprEnv} {ρ : Env} :
    ∀ (fuel : Nat) {ivA ivB : IntervalExpr} {oiA oiB : Option Int × Option Int},
      IntervalSafe (fun _ => True) ivA →
      IntervalSafe (fun _ => True) ivB →
      proveIntervalSubsetAux fuel ivA ivB = true →
      evalPureInterval fnEnv ρ ivA = .ok oiA →
      evalPureInterval fnEnv ρ ivB = .ok oiB →
      OptIntervalSubset oiA oiB
  | 0, _, _, _, _, _, _, hP, _, _ => by cases hP
  | fuel + 1, ivA, ivB, oiA, oiB, hSA, hSB, hP, hA, hB => by
    unfold proveIntervalSubsetAux at hP
    dsimp only at hP
    by_cases hDir : ((match ivB.min with
        | none => true
        | some loB => match ivA.min with | some loA => proveLe loB loA | none => false) &&
      (match ivB.max with
        | none => true
        | some hiB => match ivA.max with | some hiA => proveLe hiA hiB | none => false)) = true
    · rcases oiA with ⟨loA?, hiA?⟩
      rcases oiB with ⟨loB?, hiB?⟩
      obtain ⟨hALo, hAHi⟩ := (evalPureInterval_iff fnEnv ρ ivA loA? hiA?).mp hA
      obtain ⟨hBLo, hBHi⟩ := (evalPureInterval_iff fnEnv ρ ivB loB? hiB?).mp hB
      simp only [Bool.and_eq_true] at hDir
      right
      constructor
      · intro vLoB hvLoB; subst hvLoB
        cases hBM : ivB.min with
        | none => rw [hBM] at hBLo; simp [OptEndpointEval] at hBLo
        | some eLoB =>
          rw [hBM] at hBLo hDir; dsimp only [OptEndpointEval] at hBLo
          cases hAM : ivA.min with
          | none => simp [hAM] at hDir
          | some eLoA =>
            rw [hAM] at hALo hDir
            cases loA? with
            | none => simp [OptEndpointEval] at hALo
            | some vLoA =>
              dsimp only [OptEndpointEval] at hALo
              exact ⟨vLoA, rfl, proveLe_sound (hSB.1 eLoB hBM).1 (hSA.1 eLoA hAM).1 hDir.1 hBLo hALo⟩
      · intro vHiB hvHiB; subst hvHiB
        cases hBM : ivB.max with
        | none => rw [hBM] at hBHi; simp [OptEndpointEval] at hBHi
        | some eHiB =>
          rw [hBM] at hBHi hDir; dsimp only [OptEndpointEval] at hBHi
          cases hAM : ivA.max with
          | none => simp [hAM] at hDir
          | some eHiA =>
            rw [hAM] at hAHi hDir
            cases hiA? with
            | none => simp [OptEndpointEval] at hAHi
            | some vHiA =>
              dsimp only [OptEndpointEval] at hAHi
              exact ⟨vHiA, rfl, proveLe_sound (hSA.2 eHiA hAM).1 (hSB.2 eHiB hBM).1 hDir.2 hAHi hBHi⟩
    · simp only [hDir, Bool.false_eq_true, ↓reduceIte, Bool.or_eq_true] at hP
      rcases hP with (hPA | hIB) | hPB
      · cases hMA : matchShiftedGuardEmpty? ivA with
        | none => simp [hMA] at hPA
        | some pA =>
          rcases pA with ⟨loA', hiA'⟩
          simp only [hMA] at hPA
          obtain ⟨hSA', hOrA⟩ := matchShiftedGuardEmpty?_sound hSA hMA hA
          rcases hOrA with hEmp | hA'
          · exact Or.inl hEmp
          · exact proveIntervalSubsetAux_sound fuel hSA' hSB hPA hA' hB
      · split at hIB
        · rename_i lb1 lb2 hb1 hb2 hMinB hMaxB
          simp only [Bool.and_eq_true] at hIB
          have hSB1 : IntervalSafe (fun _ => True) ⟨some lb1, some hb1⟩ :=
            ⟨fun e he => by cases he; have hm := hSB.1 _ hMinB; exact ⟨(Bool.and_eq_true _ _ |>.mp hm.1).1, (Bool.and_eq_true _ _ |>.mp hm.2.1).1, fun _ _ => trivial⟩,
             fun e he => by cases he; have hm := hSB.2 _ hMaxB; exact ⟨(Bool.and_eq_true _ _ |>.mp hm.1).1, (Bool.and_eq_true _ _ |>.mp hm.2.1).1, fun _ _ => trivial⟩⟩
          have hSB2 : IntervalSafe (fun _ => True) ⟨some lb2, some hb2⟩ :=
            ⟨fun e he => by cases he; have hm := hSB.1 _ hMinB; exact ⟨(Bool.and_eq_true _ _ |>.mp hm.1).2, (Bool.and_eq_true _ _ |>.mp hm.2.1).2, fun _ _ => trivial⟩,
             fun e he => by cases he; have hm := hSB.2 _ hMaxB; exact ⟨(Bool.and_eq_true _ _ |>.mp hm.1).2, (Bool.and_eq_true _ _ |>.mp hm.2.1).2, fun _ _ => trivial⟩⟩
          rcases oiB with ⟨loB?, hiB?⟩
          obtain ⟨hBLo, hBHi⟩ := (evalPureInterval_iff ..).mp hB
          rw [hMinB] at hBLo; rw [hMaxB] at hBHi
          cases loB? with
          | none => simp [OptEndpointEval] at hBLo
          | some vLoB =>
            cases hiB? with
            | none => simp [OptEndpointEval] at hBHi
            | some vHiB =>
              dsimp only [OptEndpointEval] at hBLo hBHi
              obtain ⟨vl1, vl2, hvl1, hvl2, rfl⟩ := evalPureInt_binOp_inv (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr rfl)))))) (hSB2.1 _ rfl).1 hBLo
              obtain ⟨vh1, vh2, hvh1, hvh2, rfl⟩ := evalPureInt_binOp_inv (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl rfl)))))) (hSB2.2 _ rfl).1 hBHi
              have hEvB1 : evalPureInterval fnEnv ρ ⟨some lb1, some hb1⟩ = .ok (some vl1, some vh1) :=
                (evalPureInterval_iff fnEnv ρ ⟨some lb1, some hb1⟩ (some vl1) (some vh1)).mpr ⟨hvl1, hvh1⟩
              have hEvB2 : evalPureInterval fnEnv ρ ⟨some lb2, some hb2⟩ = .ok (some vl2, some vh2) :=
                (evalPureInterval_iff fnEnv ρ ⟨some lb2, some hb2⟩ (some vl2) (some vh2)).mpr ⟨hvl2, hvh2⟩
              have hIH1 := proveIntervalSubsetAux_sound fuel hSA hSB1 hIB.1 hA hEvB1
              have hIH2 := proveIntervalSubsetAux_sound fuel hSA hSB2 hIB.2 hA hEvB2
              rcases hIH1 with hEmp | ⟨hLo1, hHi1⟩
              · exact Or.inl hEmp
              · rcases hIH2 with hEmp | ⟨hLo2, hHi2⟩
                · exact Or.inl hEmp
                · right; constructor
                  · intro v hv; simp only [Option.some.injEq] at hv; subst hv
                    obtain ⟨vA, hA1, hle1⟩ := hLo1 vl1 rfl
                    obtain ⟨vA2, hA2, hle2⟩ := hLo2 vl2 rfl
                    rw [hA1, Option.some.injEq] at hA2; subst vA2
                    exact ⟨vA, hA1, by simp only [evalIntBinOp]; omega⟩
                  · intro v hv; simp only [Option.some.injEq] at hv; subst hv
                    obtain ⟨vA, hA1, hle1⟩ := hHi1 vh1 rfl
                    obtain ⟨vA2, hA2, hle2⟩ := hHi2 vh2 rfl
                    rw [hA1, Option.some.injEq] at hA2; subst vA2
                    exact ⟨vA, hA1, by simp only [evalIntBinOp]; omega⟩
        · cases hIB
      · cases hMB : matchGuardEmptyWithLtCond? ivB with
        | none => simp [hMB] at hPB
        | some tB =>
          rcases tB with ⟨hi0, lo0, loR, hiR⟩
          simp only [hMB] at hPB
          obtain ⟨hSB', hPHi0, hPLo0, vHi0, vLo0, hvHi0, hvLo0, hOrB⟩ :=
            matchGuardEmptyWithLtCond?_sound hSB hMB hB
          split at hPB
          · rename_i hSelf
            simp only [Bool.and_eq_true] at hSelf
            have hEqLo := exprBeq_eq_true_imp hSelf.1; subst lo0
            have hEqHi := exprBeq_eq_true_imp hSelf.2; subst hi0
            have hB' : evalPureInterval fnEnv ρ ⟨some loR, some hiR⟩ = .ok (some vLo0, some vHi0) :=
              (evalPureInterval_iff ..).mpr ⟨hvLo0, hvHi0⟩
            have hIH := proveIntervalSubsetAux_sound fuel hSA hSB' hPB hA hB'
            rcases hOrB with ⟨hlt, rfl⟩ | ⟨_, hEvR⟩
            · rcases hIH with hEmp | ⟨hLo, hHi⟩
              · exact Or.inl hEmp
              · obtain ⟨vLoA, h1, hle1⟩ := hLo vLo0 rfl
                obtain ⟨vHiA, h2, hle2⟩ := hHi vHi0 rfl
                exact Or.inl ⟨vLoA, vHiA, h1, h2, by omega⟩
            · rw [hB', Except.ok.injEq] at hEvR; subst hEvR; exact hIH
          · split at hPB
            · rename_i loA hiA hMinA hMaxA
              split at hPB
              · rename_i hShiftA
                simp only [Bool.and_eq_true, decide_eq_true_eq] at hShiftA
                rcases hOrB with ⟨hlt, rfl⟩ | ⟨_, hEvR⟩
                · rcases oiA with ⟨loA?, hiA?⟩
                  obtain ⟨hALo, hAHi⟩ := (evalPureInterval_iff ..).mp hA
                  rw [hMinA] at hALo; rw [hMaxA] at hAHi
                  cases loA? with
                  | none => simp [OptEndpointEval] at hALo
                  | some vLoA =>
                    cases hiA? with
                    | none => simp [OptEndpointEval] at hAHi
                    | some vHiA =>
                      dsimp only [OptEndpointEval] at hALo hAHi
                      obtain ⟨vbLoA, hvbLoA, rfl⟩ := splitBaseConst_sound (hSA.1 loA hMinA).1 hALo
                      obtain ⟨vbHiA, hvbHiA, rfl⟩ := splitBaseConst_sound (hSA.2 hiA hMaxA).1 hAHi
                      obtain ⟨vbLo0, hvbLo0, rfl⟩ := splitBaseConst_sound hPLo0 hvLo0
                      obtain ⟨vbHi0, hvbHi0, rfl⟩ := splitBaseConst_sound hPHi0 hvHi0
                      rw [evalPureInt_of_exprBeq hShiftA.1.1] at hvbLoA
                      rw [hvbLoA, Except.ok.injEq] at hvbLo0; subst vbLo0
                      rw [evalPureInt_of_exprBeq hShiftA.1.2] at hvbHiA
                      rw [hvbHiA, Except.ok.injEq] at hvbHi0; subst vbHi0
                      exact Or.inl ⟨_, _, rfl, rfl, by omega⟩
                · exact proveIntervalSubsetAux_sound fuel hSA hSB' hPB hA hEvR
              · cases hPB
            · cases hPB

theorem proveIntervalSubset_sound {fnEnv : PureExprEnv} {ρ : Env}
    {ivA ivB : IntervalExpr} {oiA oiB : Option Int × Option Int}
    (hSA : IntervalSafe (fun _ => True) ivA)
    (hSB : IntervalSafe (fun _ => True) ivB)
    (hP : proveIntervalSubset ivA ivB = true)
    (hA : evalPureInterval fnEnv ρ ivA = .ok oiA)
    (hB : evalPureInterval fnEnv ρ ivB = .ok oiB) :
    OptIntervalSubset oiA oiB :=
  proveIntervalSubsetAux_sound 8 hSA hSB hP hA hB

/-- Sound static box subset check `boxA ⊆ boxB` (elementwise across `boxB.length` dims). -/
def proveBoxSubset (boxA boxB : BoxExpr) : Bool :=
  (boxB.zipIdx).all fun (ivB, d) =>
    match boxA[d]? with
    | some ivA => proveIntervalSubset ivA ivB
    | none => ivB.min.isNone && ivB.max.isNone

theorem proveBoxSubset_sound {fnEnv : PureExprEnv} {ρ : Env}
    {boxA boxB : BoxExpr} {eA eB : List (Option Int × Option Int)}
    (hSA : BoxSafe (fun _ => True) boxA) (hSB : BoxSafe (fun _ => True) boxB)
    (hP : proveBoxSubset boxA boxB = true)
    (hA : evalPureBox fnEnv ρ boxA = .ok eA)
    (hB : evalPureBox fnEnv ρ boxB = .ok eB)
    (hLen : boxB.length ≤ boxA.length)
    (hNonEmptyA : ∀ (d : Nat) (lo hi : Int), eA[d]? = some (some lo, some hi) → lo ≤ hi) :
    ∀ c : Coord, MathBuf.CoordInOptBox eA c → MathBuf.CoordInOptBox eB c := by
  have hLenA := (evalPureBox_getElem?_ok hA).1
  have hLenB := (evalPureBox_getElem?_ok hB).1
  intro c hcA d loB? hiB? hdB
  have hdLtB : d < boxB.length := by
    have := (List.getElem?_eq_some_iff.mp hdB).1; omega
  have hdLtA : d < boxA.length := Nat.lt_of_lt_of_le hdLtB hLen
  obtain ⟨oiB, hGetEB, hEvB⟩ := (evalPureBox_getElem?_ok hB).2 d boxB[d] (List.getElem?_eq_getElem hdLtB)
  rw [hdB, Option.some.injEq] at hGetEB; subst hGetEB
  obtain ⟨oiA, hGetEA, hEvA⟩ := (evalPureBox_getElem?_ok hA).2 d boxA[d] (List.getElem?_eq_getElem hdLtA)
  unfold proveBoxSubset at hP
  rw [List.all_eq_true] at hP
  have hMem : (boxB[d], d) ∈ boxB.zipIdx := by
    rw [List.mem_iff_getElem]
    refine ⟨d, by simp [hdLtB], ?_⟩
    simp [List.getElem_zipIdx]
  have hSubD := hP (boxB[d], d) hMem
  simp only [List.getElem?_eq_getElem hdLtA] at hSubD
  have hOptSub := proveIntervalSubset_sound (hSA _ (List.getElem_mem hdLtA))
    (hSB _ (List.getElem_mem hdLtB)) hSubD hEvA hEvB
  rcases hOptSub with ⟨loA, hiA, h1, h2, hlt⟩ | ⟨hLo, hHi⟩
  · rcases oiA with ⟨o1, o2⟩; simp at h1 h2; subst h1; subst h2
    exact absurd hlt (by have := hNonEmptyA d loA hiA hGetEA; omega)
  · have hcD := hcA d oiA.1 oiA.2 hGetEA
    constructor
    · intro loB hloB; obtain ⟨loA, hloA, hle⟩ := hLo loB hloB
      exact le_trans hle (hcD.1 loA hloA)
    · intro hiB hhiB; obtain ⟨hiA, hhiA, hle⟩ := hHi hiB hhiB
      exact le_trans (hcD.2 hiA hhiA) hle

/-- Sound static interval disjointness check: true implies no integer lies in both `ivA` and `ivB`. -/
def proveIntervalDisjoint (ivA ivB : IntervalExpr) : Bool :=
  match ivA.min, ivA.max, ivB.min, ivB.max with
  | some aLo, some aHi, some bLo, some bHi =>
    proveLe (.add aHi (.const 1)) bLo || proveLe (.add bHi (.const 1)) aLo
  | _, _, _, _ => false

theorem proveIntervalDisjoint_sound {fnEnv : PureExprEnv} {ρ : Env}
    {ivA ivB : IntervalExpr} {oiA oiB : Option Int × Option Int}
    (hSA : IntervalSafe (fun _ => True) ivA) (hSB : IntervalSafe (fun _ => True) ivB)
    (hP : proveIntervalDisjoint ivA ivB = true)
    (hA : evalPureInterval fnEnv ρ ivA = .ok oiA)
    (hB : evalPureInterval fnEnv ρ ivB = .ok oiB) :
    ∀ x : Int, ¬ (OptIntervalContains oiA x ∧ OptIntervalContains oiB x) := by
  unfold proveIntervalDisjoint at hP
  cases ha1 : ivA.min with | none => simp [ha1] at hP | some aLo =>
  cases ha2 : ivA.max with | none => simp [ha1, ha2] at hP | some aHi =>
  cases hb1 : ivB.min with | none => simp [ha1, ha2, hb1] at hP | some bLo =>
  cases hb2 : ivB.max with | none => simp [ha1, ha2, hb1, hb2] at hP | some bHi =>
  simp only [ha1, ha2, hb1, hb2, Bool.or_eq_true] at hP
  rcases oiA with ⟨loA?, hiA?⟩
  rcases oiB with ⟨loB?, hiB?⟩
  obtain ⟨hALo, hAHi⟩ := (evalPureInterval_iff fnEnv ρ ivA loA? hiA?).mp hA
  obtain ⟨hBLo, hBHi⟩ := (evalPureInterval_iff fnEnv ρ ivB loB? hiB?).mp hB
  rw [ha1] at hALo; rw [ha2] at hAHi; rw [hb1] at hBLo; rw [hb2] at hBHi
  cases loA? with | none => simp [OptEndpointEval] at hALo | some vaLo =>
  cases hiA? with | none => simp [OptEndpointEval] at hAHi | some vaHi =>
  cases loB? with | none => simp [OptEndpointEval] at hBLo | some vbLo =>
  cases hiB? with | none => simp [OptEndpointEval] at hBHi | some vbHi =>
  dsimp only [OptEndpointEval] at hALo hAHi hBLo hBHi
  intro x ⟨⟨h1, h2⟩, ⟨h3, h4⟩⟩
  have hx1 := h1 vaLo rfl; have hx2 := h2 vaHi rfl
  have hx3 := h3 vbLo rfl; have hx4 := h4 vbHi rfl
  rcases hP with hL | hR
  · have hEv : evalPureInt fnEnv ρ (.add aHi (.const 1)) = .ok (vaHi + 1) :=
      evalPureInt_binOp (op := .add) rfl hAHi (evalPureInt_const fnEnv ρ 1)
    have hp1 : isPureExpr (.add aHi (.const 1)) = true := by simp [Expr.add, isPureExpr, (hSA.2 aHi ha2).1]
    have := proveLe_sound hp1 (hSB.1 bLo hb1).1 hL hEv hBLo; omega
  · have hEv : evalPureInt fnEnv ρ (.add bHi (.const 1)) = .ok (vbHi + 1) :=
      evalPureInt_binOp (op := .add) rfl hBHi (evalPureInt_const fnEnv ρ 1)
    have hp1 : isPureExpr (.add bHi (.const 1)) = true := by simp [Expr.add, isPureExpr, (hSB.2 bHi hb2).1]
    have := proveLe_sound hp1 (hSA.1 aLo ha1).1 hR hEv hALo; omega

/-- Check whether `e` mentions any variable in `vars`. -/
def exprMentionsAny (vars : List Var) (e : Expr) : Bool :=
  vars.any (fun v => exprMentionsVar v e)

/-- Simplify adding/subtracting constant `0` on pure offset expressions. -/
def simpAddOff (a b : Expr) : Expr :=
  if isConstZero a then b
  else if isConstZero b then a
  else .add a b

def simpSubOff (a b : Expr) : Expr :=
  if isConstZero b then a
  else .sub a b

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
    if !exprMentionsAny dstX a then
      (extractUnitShift? x dstX b).map (fun off => simpAddOff a off)
    else if !exprMentionsAny dstX b then
      (extractUnitShift? x dstX a).map (fun off => simpAddOff off b)
    else none
  | .binOp .sub a b =>
    if !exprMentionsAny dstX b then
      (extractUnitShift? x dstX a).map (fun off => simpSubOff off b)
    else none
  | _ => none

theorem simpAddOff_eval {fnEnv : PureExprEnv} {ρ : Env} {a b : Expr} {va vb : Int}
    (ha : evalPureInt fnEnv ρ a = .ok va)
    (hb : evalPureInt fnEnv ρ b = .ok vb)
    (hpB : isPureExpr b = true) :
    evalPureInt fnEnv ρ (simpAddOff a b) = .ok (va + vb) := by
  unfold simpAddOff
  by_cases hA0 : isConstZero a = true
  · have hEqA := isConstZero_eq_iff.mp hA0; subst hEqA
    rw [evalPureInt_const] at ha; cases ha
    simp [isConstZero, hb]
  · simp only [hA0, Bool.false_eq_true, ↓reduceIte]
    by_cases hB0 : isConstZero b = true
    · have hEqB := isConstZero_eq_iff.mp hB0; subst hEqB
      rw [evalPureInt_const] at hb; cases hb
      simp [isConstZero, ha]
    · simp only [hB0, Bool.false_eq_true, ↓reduceIte]
      exact evalPureInt_binOp (op := .add) hpB ha hb

theorem simpSubOff_eval {fnEnv : PureExprEnv} {ρ : Env} {a b : Expr} {va vb : Int}
    (ha : evalPureInt fnEnv ρ a = .ok va)
    (hb : evalPureInt fnEnv ρ b = .ok vb)
    (hpB : isPureExpr b = true) :
    evalPureInt fnEnv ρ (simpSubOff a b) = .ok (va - vb) := by
  unfold simpSubOff
  by_cases hB0 : isConstZero b = true
  · have hEqB := isConstZero_eq_iff.mp hB0; subst hEqB
    rw [evalPureInt_const] at hb; cases hb
    simp [isConstZero, ha]
  · simp only [hB0, Bool.false_eq_true, ↓reduceIte]
    exact evalPureInt_binOp (op := .sub) hpB ha hb

theorem simpNegOff_eval {fnEnv : PureExprEnv} {ρ : Env} {a : Expr} {va : Int}
    (ha : evalPureInt fnEnv ρ a = .ok va)
    (hpA : isPureExpr a = true) :
    evalPureInt fnEnv ρ (simpNegOff a) = .ok (-va) := by
  unfold simpNegOff
  split
  · rename_i k
    rw [evalPureInt_const, Except.ok.injEq] at ha; subst va
    exact evalPureInt_const fnEnv ρ (-k)
  · rename_i b
    have hpB : isPureExpr b = true := (Bool.and_eq_true _ _ |>.mp hpA).2
    obtain ⟨v0, vb, hv0, hvb, rfl⟩ := evalPureInt_binOp_inv (Or.inr (Or.inl rfl)) hpB ha
    rw [evalPureInt_const, Except.ok.injEq] at hv0; subst v0
    simpa [evalIntBinOp] using hvb
  · simpa [Expr.sub, evalIntBinOp] using evalPureInt_binOp (op := .sub) hpA (evalPureInt_const fnEnv ρ 0) ha

theorem simpAddOff_safe {P : Var → Prop} {a b : Expr}
    (ha : ExprSafe P a) (hb : ExprSafe P b) : ExprSafe P (simpAddOff a b) := by
  unfold simpAddOff
  split
  · exact hb
  · split
    · exact ha
    · exact ⟨by simp [Expr.add, isPureExpr, ha.1, hb.1],
             by simp [Expr.add, exprHasNoBufField, ha.2.1, hb.2.1],
             fun v hv => by
               simp only [Expr.add, exprMentionsVar, Bool.or_eq_true] at hv
               rcases hv with h1 | h2
               · exact ha.2.2 v h1
               · exact hb.2.2 v h2⟩

theorem simpSubOff_safe {P : Var → Prop} {a b : Expr}
    (ha : ExprSafe P a) (hb : ExprSafe P b) : ExprSafe P (simpSubOff a b) := by
  unfold simpSubOff
  split
  · exact ha
  · exact ⟨by simp [Expr.sub, isPureExpr, ha.1, hb.1],
           by simp [Expr.sub, exprHasNoBufField, ha.2.1, hb.2.1],
           fun v hv => by
             simp only [Expr.sub, exprMentionsVar, Bool.or_eq_true] at hv
             rcases hv with h1 | h2
             · exact ha.2.2 v h1
             · exact hb.2.2 v h2⟩

theorem simpNegOff_safe {P : Var → Prop} {a : Expr}
    (ha : ExprSafe P a) : ExprSafe P (simpNegOff a) := by
  unfold simpNegOff
  split
  · exact ⟨rfl, rfl, fun _ h => by simp [exprMentionsVar] at h⟩
  · rename_i b
    exact ⟨(Bool.and_eq_true _ _ |>.mp ha.1).2,
           (Bool.and_eq_true _ _ |>.mp ha.2.1).2,
           fun v hv => ha.2.2 v (by simp [exprMentionsVar, hv])⟩
  · exact ⟨by simp [Expr.sub, isPureExpr, ha.1],
           by simp [Expr.sub, exprHasNoBufField, ha.2.1],
           fun v hv => by
             simp only [Expr.sub, exprMentionsVar, Bool.or_eq_true] at hv
             rcases hv with h1 | h2
             · simp at h1
             · exact ha.2.2 v h2⟩

theorem exprMentionsVar_simpAddOff {v : Var} {a b : Expr}
    (h : exprMentionsVar v (simpAddOff a b) = true) :
    exprMentionsVar v a = true ∨ exprMentionsVar v b = true := by
  unfold simpAddOff at h
  split at h
  · exact Or.inr h
  · split at h
    · exact Or.inl h
    · simp only [Expr.add, exprMentionsVar, Bool.or_eq_true] at h; exact h

theorem exprMentionsVar_simpSubOff {v : Var} {a b : Expr}
    (h : exprMentionsVar v (simpSubOff a b) = true) :
    exprMentionsVar v a = true ∨ exprMentionsVar v b = true := by
  unfold simpSubOff at h
  split at h
  · exact Or.inl h
  · simp only [Expr.sub, exprMentionsVar, Bool.or_eq_true] at h; exact h

theorem exprMentionsVar_simpNegOff {v : Var} {a : Expr}
    (h : exprMentionsVar v (simpNegOff a) = true) :
    exprMentionsVar v a = true := by
  unfold simpNegOff at h
  split at h
  · simp [exprMentionsVar] at h
  · simp [exprMentionsVar, h]
  · simp only [Expr.sub, exprMentionsVar, Bool.or_eq_true] at h
    rcases h with h0 | h1
    · simp at h0
    · exact h1

/-- Structural properties of `extractUnitShift?`: the extracted `offset` mentions no `dstX` var,
    only mentions vars already mentioned in `e`, and inherits `ExprSafe`. -/
theorem extractUnitShift?_props {x : Var} {dstX : List Var} :
    ∀ {e off : Expr},
      extractUnitShift? x dstX e = some off →
      exprMentionsAny dstX off = false ∧
      (∀ v, exprMentionsVar v off = true → exprMentionsVar v e = true) ∧
      (∀ (P : Var → Prop), ExprSafe (fun v => P v ∨ v ∈ dstX) e → ExprSafe P off)
  | .var v, off, h => by
    unfold extractUnitShift? at h
    split at h
    · simp only [Option.some.injEq] at h; subst off
      refine ⟨by simp [exprMentionsAny, exprMentionsVar],
              fun _ hm => by simp [exprMentionsVar] at hm,
              fun _ _ => ⟨rfl, rfl, fun _ hm => by simp [exprMentionsVar] at hm⟩⟩
    · simp at h
  | .binOp .add a b, off, h => by
    unfold extractUnitShift? at h
    by_cases hA : (!exprMentionsAny dstX a) = true
    · simp only [hA, ↓reduceIte, Option.map_eq_some_iff] at h
      rcases h with ⟨offB, hB, rfl⟩
      obtain ⟨hNoB, hSubB, hSafeB⟩ := extractUnitShift?_props hB
      have hNoA : exprMentionsAny dstX a = false := by cases h0 : exprMentionsAny dstX a <;> simp [h0] at hA ⊢
      refine ⟨?_, ?_, ?_⟩
      · simp only [exprMentionsAny, List.any_eq_false] at hNoA hNoB ⊢
        intro v hv
        cases hM : exprMentionsVar v (simpAddOff a offB) with
        | false => exact Bool.false_ne_true
        | true =>
          rcases exprMentionsVar_simpAddOff hM with h1 | h2
          · exact absurd h1 (by simp [hNoA v hv])
          · exact absurd h2 (by simp [hNoB v hv])
      · intro v hv
        simp only [exprMentionsVar, Bool.or_eq_true]
        rcases exprMentionsVar_simpAddOff hv with h1 | h2
        · exact Or.inl h1
        · exact Or.inr (hSubB v h2)
      · intro P hS
        have hSA : ExprSafe P a := by
          refine ⟨(Bool.and_eq_true _ _ |>.mp hS.1).1, (Bool.and_eq_true _ _ |>.mp hS.2.1).1, fun v hv => ?_⟩
          rcases hS.2.2 v (by simp [exprMentionsVar, hv]) with hp | hd
          · exact hp
          · simp only [exprMentionsAny, List.any_eq_false] at hNoA
            exact absurd hv (by simp [hNoA v hd])
        have hSB : ExprSafe (fun v => P v ∨ v ∈ dstX) b :=
          ⟨(Bool.and_eq_true _ _ |>.mp hS.1).2, (Bool.and_eq_true _ _ |>.mp hS.2.1).2,
           fun v hv => hS.2.2 v (by simp [exprMentionsVar, hv])⟩
        exact simpAddOff_safe hSA (hSafeB P hSB)
    · simp only [hA, Bool.false_eq_true, ↓reduceIte] at h
      by_cases hB : (!exprMentionsAny dstX b) = true
      · simp only [hB, ↓reduceIte, Option.map_eq_some_iff] at h
        rcases h with ⟨offA, hA', rfl⟩
        obtain ⟨hNoA, hSubA, hSafeA⟩ := extractUnitShift?_props hA'
        have hNoB : exprMentionsAny dstX b = false := by cases h0 : exprMentionsAny dstX b <;> simp [h0] at hB ⊢
        refine ⟨?_, ?_, ?_⟩
        · simp only [exprMentionsAny, List.any_eq_false] at hNoA hNoB ⊢
          intro v hv
          cases hM : exprMentionsVar v (simpAddOff offA b) with
          | false => exact Bool.false_ne_true
          | true =>
            rcases exprMentionsVar_simpAddOff hM with h1 | h2
            · exact absurd h1 (by simp [hNoA v hv])
            · exact absurd h2 (by simp [hNoB v hv])
        · intro v hv
          simp only [exprMentionsVar, Bool.or_eq_true]
          rcases exprMentionsVar_simpAddOff hv with h1 | h2
          · exact Or.inl (hSubA v h1)
          · exact Or.inr h2
        · intro P hS
          have hSA : ExprSafe (fun v => P v ∨ v ∈ dstX) a :=
            ⟨(Bool.and_eq_true _ _ |>.mp hS.1).1, (Bool.and_eq_true _ _ |>.mp hS.2.1).1,
             fun v hv => hS.2.2 v (by simp [exprMentionsVar, hv])⟩
          have hSB : ExprSafe P b := by
            refine ⟨(Bool.and_eq_true _ _ |>.mp hS.1).2, (Bool.and_eq_true _ _ |>.mp hS.2.1).2, fun v hv => ?_⟩
            rcases hS.2.2 v (by simp [exprMentionsVar, hv]) with hp | hd
            · exact hp
            · simp only [exprMentionsAny, List.any_eq_false] at hNoB
              exact absurd hv (by simp [hNoB v hd])
          exact simpAddOff_safe (hSafeA P hSA) hSB
      · simp [hB] at h
  | .binOp .sub a b, off, h => by
    unfold extractUnitShift? at h
    by_cases hB : (!exprMentionsAny dstX b) = true
    · simp only [hB, ↓reduceIte, Option.map_eq_some_iff] at h
      rcases h with ⟨offA, hA', rfl⟩
      obtain ⟨hNoA, hSubA, hSafeA⟩ := extractUnitShift?_props hA'
      have hNoB : exprMentionsAny dstX b = false := by cases h0 : exprMentionsAny dstX b <;> simp [h0] at hB ⊢
      refine ⟨?_, ?_, ?_⟩
      · simp only [exprMentionsAny, List.any_eq_false] at hNoA hNoB ⊢
        intro v hv
        cases hM : exprMentionsVar v (simpSubOff offA b) with
        | false => exact Bool.false_ne_true
        | true =>
          rcases exprMentionsVar_simpSubOff hM with h1 | h2
          · exact absurd h1 (by simp [hNoA v hv])
          · exact absurd h2 (by simp [hNoB v hv])
      · intro v hv
        simp only [exprMentionsVar, Bool.or_eq_true]
        rcases exprMentionsVar_simpSubOff hv with h1 | h2
        · exact Or.inl (hSubA v h1)
        · exact Or.inr h2
      · intro P hS
        have hSA : ExprSafe (fun v => P v ∨ v ∈ dstX) a :=
          ⟨(Bool.and_eq_true _ _ |>.mp hS.1).1, (Bool.and_eq_true _ _ |>.mp hS.2.1).1,
           fun v hv => hS.2.2 v (by simp [exprMentionsVar, hv])⟩
        have hSB : ExprSafe P b := by
          refine ⟨(Bool.and_eq_true _ _ |>.mp hS.1).2, (Bool.and_eq_true _ _ |>.mp hS.2.1).2, fun v hv => ?_⟩
          rcases hS.2.2 v (by simp [exprMentionsVar, hv]) with hp | hd
          · exact hp
          · simp only [exprMentionsAny, List.any_eq_false] at hNoB
            exact absurd hv (by simp [hNoB v hd])
        exact simpSubOff_safe (hSafeA P hSA) hSB
    · simp [hB] at h
  | .const _, _, h | .bufField _ _, _, h | .constBuf _, _, h | .letE _ _, _, h
  | .not _, _, h | .select _ _ _, _, h | .intrinsic _ _, _, h | .call _ _, _, h
  | .binOp .mul _ _, _, h | .binOp .div _ _, _, h | .binOp .mod _ _, _, h
  | .binOp .min _ _, _, h | .binOp .max _ _, _, h | .binOp .eq _ _, _, h
  | .binOp .ne _ _, _, h | .binOp .lt _ _, _, h | .binOp .le _ _, _, h
  | .binOp .and _ _, _, h | .binOp .or _ _, _, h => by
    simp [extractUnitShift?] at h

/-- Helper: `bindOutputCoords ρ dstX c` agrees with `ρ` on any expression not mentioning `dstX`. -/
theorem evalPureInt_bindOutputCoords_of_not_mentions {fnEnv : PureExprEnv} {ρ : Env}
    {dstX : List Var} {c : Coord} {e : Expr}
    (hNo : exprMentionsAny dstX e = false) :
    evalPureInt fnEnv (bindOutputCoords ρ dstX c) e = evalPureInt fnEnv ρ e := by
  apply evalPureInt_agreeOn fnEnv e
  intro v hv
  have hNotMem : v ∉ dstX := fun hm => by
    simp only [exprMentionsAny, List.any_eq_false] at hNo
    exact absurd hv (by simp [hNo v hm])
  unfold bindOutputCoords
  suffices ∀ (xs : List (Var × Nat)) (e₀ : Env),
      (∀ p ∈ xs, p.1 ≠ v) →
      (xs.foldl (fun acc (w, i) => acc.set w (.int (c.getD i 0))) e₀) v = e₀ v from
    this (dstX.zipIdx) ρ (fun p hp' hEq => by
      have hMem : p.1 ∈ dstX := by
        obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hp'
        have hk' : k < dstX.length := by simpa using hk
        rw [List.getElem_zipIdx] at hgk; rw [← hgk]; exact List.getElem_mem hk'
      exact hNotMem (hEq ▸ hMem))
  intro xs
  induction xs with
  | nil => intro e₀ _; rfl
  | cons p rest ih =>
    intro e₀ hne
    simp only [List.foldl_cons]
    rw [ih _ (fun q hq => hne q (List.mem_cons_of_mem _ hq))]
    exact Env.set_ne e₀ _ (Ne.symm (hne p List.mem_cons_self))

theorem bindOutputCoords_getElem_alias {ρ : Env} {dstX : List Var} {idx : Nat} {x : Var}
    (hNd : dstX.Nodup) (hIdx : dstX[idx]? = some x) (c : Coord) :
    (bindOutputCoords ρ dstX c) x = some (.int (c.getD idx 0)) := by
  unfold bindOutputCoords
  suffices ∀ (off0 : Nat) (xs : List Var) (e₀ : Env) (k : Nat),
      xs.Nodup → xs[k]? = some x →
      ((xs.zipIdx off0).foldl (fun acc (w, i) => acc.set w (.int (c.getD i 0))) e₀) x =
        some (.int (c.getD (off0 + k) 0)) by
    simpa using this 0 dstX ρ idx hNd hIdx
  intro off0 xs
  induction xs generalizing off0 with
  | nil => intro _ _ _ hk; simp at hk
  | cons w rest ih =>
    intro e₀ k hnd hk
    simp only [List.nodup_cons] at hnd
    simp only [List.zipIdx_cons, List.foldl_cons]
    cases k with
    | zero =>
      simp only [List.getElem?_cons_zero, Option.some.injEq] at hk; subst hk
      have hNot : ∀ p ∈ rest.zipIdx (off0 + 1), p.1 ≠ w := fun p hp hEq => by
        obtain ⟨j, hj, hgj⟩ := List.getElem_of_mem hp
        have hj' : j < rest.length := by simpa using hj
        rw [List.getElem_zipIdx] at hgj
        exact hnd.1 (hEq ▸ hgj ▸ List.getElem_mem hj')
      suffices ∀ (ps : List (Var × Nat)) (e1 : Env),
          (∀ p ∈ ps, p.1 ≠ w) →
          (ps.foldl (fun acc (u, i) => acc.set u (.int (c.getD i 0))) e1) w = e1 w by
        rw [this _ _ hNot, Env.set_same]; simp
      intro ps; induction ps with
      | nil => intro _ _; rfl
      | cons q qr ihp =>
        intro e1 hq; simp only [List.foldl_cons]
        rw [ihp _ (fun p hp => hq p (List.mem_cons_of_mem _ hp))]
        exact Env.set_ne e1 _ (Ne.symm (hq q List.mem_cons_self))
    | succ k' =>
      simp only [List.getElem?_cons_succ] at hk
      have hEq := ih (off0 + 1) (e₀.set w (.int (c.getD off0 0))) k' hnd.2 hk
      have hIdxEq : off0 + 1 + k' = off0 + (k' + 1) := by omega
      rw [hIdxEq] at hEq; exact hEq

/-- Semantic soundness of `extractUnitShift?`:
    under `bindOutputCoords ρ dstX c`, `e` evaluates to `c[idx] + vOff` (bidirectional!). -/
theorem extractUnitShift?_eval {fnEnv : PureExprEnv} {ρ : Env}
    {x : Var} {dstX : List Var} {idx : Nat} {c : Coord}
    (hNd : dstX.Nodup) (hIdx : dstX[idx]? = some x) :
    ∀ {e off : Expr},
      isPureExpr e = true → exprHasNoBufField e = true →
      extractUnitShift? x dstX e = some off →
      (∀ vOff : Int, evalPureInt fnEnv ρ off = .ok vOff →
        evalPureInt fnEnv (bindOutputCoords ρ dstX c) e = .ok (c.getD idx 0 + vOff)) ∧
      (∀ ve : Int, evalPureInt fnEnv (bindOutputCoords ρ dstX c) e = .ok ve →
        ∃ vOff : Int, evalPureInt fnEnv ρ off = .ok vOff ∧ ve = c.getD idx 0 + vOff)
  | .var v, off, _, _, hEx => by
    unfold extractUnitShift? at hEx
    by_cases hEq : v = x
    · subst hEq; simp only [beq_self_eq_true, ↓reduceIte, Option.some.injEq] at hEx; subst off
      have hBindX := bindOutputCoords_getElem_alias (ρ := ρ) hNd hIdx c
      constructor
      · intro vOff hOff; rw [evalPureInt_const] at hOff; cases hOff
        simpa [Int.add_zero] using evalPureInt_var_ok (fnEnv := fnEnv) hBindX
      · intro ve hve
        have h1 := evalPureInt_var_ok (fnEnv := fnEnv) hBindX
        rw [h1, Except.ok.injEq] at hve; subst hve
        exact ⟨0, evalPureInt_const fnEnv ρ 0, by omega⟩
    · simp [beq_false_of_ne hEq] at hEx
  | .binOp .add a b, off, hp, hnb, hEx => by
    have hpA : isPureExpr a = true := (Bool.and_eq_true _ _ |>.mp hp).1
    have hpB : isPureExpr b = true := (Bool.and_eq_true _ _ |>.mp hp).2
    have hnbA : exprHasNoBufField a = true := (Bool.and_eq_true _ _ |>.mp hnb).1
    have hnbB : exprHasNoBufField b = true := (Bool.and_eq_true _ _ |>.mp hnb).2
    unfold extractUnitShift? at hEx
    by_cases hNoA : (!exprMentionsAny dstX a) = true
    · simp only [hNoA, ↓reduceIte, Option.map_eq_some_iff] at hEx
      rcases hEx with ⟨offB, hExB, rfl⟩
      have hNoA' : exprMentionsAny dstX a = false := by cases h0 : exprMentionsAny dstX a <;> simp [h0] at hNoA ⊢
      obtain ⟨hB1, hB2⟩ := extractUnitShift?_eval (fnEnv := fnEnv) (ρ := ρ) (c := c) hNd hIdx hpB hnbB hExB
      have hSafeOffB := (extractUnitShift?_props hExB).2.2 (fun _ => True) ⟨hpB, hnbB, fun _ _ => Or.inl trivial⟩
      have hAgA := evalPureInt_bindOutputCoords_of_not_mentions (fnEnv := fnEnv) (ρ := ρ) (c := c) hNoA'
      constructor
      · intro vOff hOff
        by_cases hA0 : isConstZero a = true
        · have hEqA := isConstZero_eq_iff.mp hA0; subst hEqA
          simp only [simpAddOff, isConstZero_zero, ↓reduceIte] at hOff
          have hEvB := hB1 vOff hOff
          simpa [evalIntBinOp] using evalPureInt_binOp (op := .add) hpB (evalPureInt_const fnEnv _ 0) hEvB
        · by_cases hB0 : isConstZero offB = true
          · have hEqB := isConstZero_eq_iff.mp hB0; subst hEqB
            unfold simpAddOff at hOff
            rw [ite_eq_right hA0, ite_eq_left isConstZero_zero] at hOff
            have hEvB := hB1 0 (evalPureInt_const fnEnv ρ 0)
            rw [← hAgA] at hOff
            simpa [evalIntBinOp, Int.add_comm] using evalPureInt_binOp (op := .add) hpB hOff hEvB
          · unfold simpAddOff at hOff
            rw [ite_eq_right hA0, ite_eq_right hB0] at hOff
            obtain ⟨va, vob, hva, hvob, rfl⟩ := evalPureInt_binOp_inv (Or.inl rfl) hSafeOffB.1 hOff
            rw [← hAgA] at hva
            have hEvB := hB1 vob hvob
            have hRes := evalPureInt_binOp (op := .add) hpB hva hEvB
            simpa [evalIntBinOp, Int.add_assoc, Int.add_left_comm, Int.add_comm] using hRes
      · intro ve hve
        obtain ⟨va, vb, hva, hvb, rfl⟩ := evalPureInt_binOp_inv (Or.inl rfl) hpB hve
        rw [hAgA] at hva
        obtain ⟨vob, hvob, rfl⟩ := hB2 vb hvb
        refine ⟨va + vob, simpAddOff_eval hva hvob hSafeOffB.1, ?_⟩
        simp [evalIntBinOp]; omega
    · simp only [hNoA, Bool.false_eq_true, ↓reduceIte] at hEx
      by_cases hNoB : (!exprMentionsAny dstX b) = true
      · simp only [hNoB, ↓reduceIte, Option.map_eq_some_iff] at hEx
        rcases hEx with ⟨offA, hExA, rfl⟩
        have hNoB' : exprMentionsAny dstX b = false := by cases h0 : exprMentionsAny dstX b <;> simp [h0] at hNoB ⊢
        obtain ⟨hA1, hA2⟩ := extractUnitShift?_eval (fnEnv := fnEnv) (ρ := ρ) (c := c) hNd hIdx hpA hnbA hExA
        have hAgB := evalPureInt_bindOutputCoords_of_not_mentions (fnEnv := fnEnv) (ρ := ρ) (c := c) hNoB'
        constructor
        · intro vOff hOff
          by_cases hA0 : isConstZero offA = true
          · have hEqA := isConstZero_eq_iff.mp hA0; subst hEqA
            simp only [simpAddOff, isConstZero_zero, ↓reduceIte] at hOff
            have hEvA := hA1 0 (evalPureInt_const fnEnv ρ 0)
            rw [← hAgB] at hOff
            simpa [evalIntBinOp] using evalPureInt_binOp (op := .add) hpB hEvA hOff
          · by_cases hB0 : isConstZero b = true
            · have hEqB := isConstZero_eq_iff.mp hB0; subst hEqB
              unfold simpAddOff at hOff
              rw [ite_eq_right hA0, ite_eq_left isConstZero_zero] at hOff
              have hEvA := hA1 vOff hOff
              simpa [evalIntBinOp] using evalPureInt_binOp (op := .add) hpB hEvA (evalPureInt_const fnEnv _ 0)
            · unfold simpAddOff at hOff
              rw [ite_eq_right hA0, ite_eq_right hB0] at hOff
              obtain ⟨voa, vb, hvoa, hvb, rfl⟩ := evalPureInt_binOp_inv (Or.inl rfl) hpB hOff
              rw [← hAgB] at hvb
              have hEvA := hA1 voa hvoa
              have hRes := evalPureInt_binOp (op := .add) hpB hEvA hvb
              simpa [evalIntBinOp, Int.add_assoc] using hRes
        · intro ve hve
          obtain ⟨va, vb, hva, hvb, rfl⟩ := evalPureInt_binOp_inv (Or.inl rfl) hpB hve
          rw [hAgB] at hvb
          obtain ⟨voa, hvoa, rfl⟩ := hA2 va hva
          refine ⟨voa + vb, simpAddOff_eval hvoa hvb hpB, ?_⟩
          simp [evalIntBinOp]; omega
      · simp [hNoB] at hEx
  | .binOp .sub a b, off, hp, hnb, hEx => by
    have hpA : isPureExpr a = true := (Bool.and_eq_true _ _ |>.mp hp).1
    have hpB : isPureExpr b = true := (Bool.and_eq_true _ _ |>.mp hp).2
    have hnbA : exprHasNoBufField a = true := (Bool.and_eq_true _ _ |>.mp hnb).1
    have hnbB : exprHasNoBufField b = true := (Bool.and_eq_true _ _ |>.mp hnb).2
    unfold extractUnitShift? at hEx
    by_cases hNoB : (!exprMentionsAny dstX b) = true
    · simp only [hNoB, ↓reduceIte, Option.map_eq_some_iff] at hEx
      rcases hEx with ⟨offA, hExA, rfl⟩
      have hNoB' : exprMentionsAny dstX b = false := by cases h0 : exprMentionsAny dstX b <;> simp [h0] at hNoB ⊢
      obtain ⟨hA1, hA2⟩ := extractUnitShift?_eval (fnEnv := fnEnv) (ρ := ρ) (c := c) hNd hIdx hpA hnbA hExA
      have hAgB := evalPureInt_bindOutputCoords_of_not_mentions (fnEnv := fnEnv) (ρ := ρ) (c := c) hNoB'
      constructor
      · intro vOff hOff
        by_cases hB0 : isConstZero b = true
        · have hEqB := isConstZero_eq_iff.mp hB0; subst hEqB
          simp only [simpSubOff, isConstZero_zero, ↓reduceIte] at hOff
          have hEvA := hA1 vOff hOff
          simpa [evalIntBinOp] using evalPureInt_binOp (op := .sub) hpB hEvA (evalPureInt_const fnEnv _ 0)
        · unfold simpSubOff at hOff
          rw [ite_eq_right hB0] at hOff
          obtain ⟨voa, vb, hvoa, hvb, rfl⟩ := evalPureInt_binOp_inv (Or.inr (Or.inl rfl)) hpB hOff
          rw [← hAgB] at hvb
          have hEvA := hA1 voa hvoa
          have hRes := evalPureInt_binOp (op := .sub) hpB hEvA hvb
          simpa [evalIntBinOp, Int.add_sub_assoc] using hRes
      · intro ve hve
        obtain ⟨va, vb, hva, hvb, rfl⟩ := evalPureInt_binOp_inv (Or.inr (Or.inl rfl)) hpB hve
        rw [hAgB] at hvb
        obtain ⟨voa, hvoa, rfl⟩ := hA2 va hva
        refine ⟨voa - vb, simpSubOff_eval hvoa hvb hpB, ?_⟩
        simp [evalIntBinOp]; omega
    · simp [hNoB] at hEx
  | .const _, _, _, _, hEx | .bufField _ _, _, _, _, hEx | .constBuf _, _, _, _, hEx
  | .letE _ _, _, _, _, hEx | .not _, _, _, _, hEx | .select _ _ _, _, _, _, hEx
  | .intrinsic _ _, _, _, _, hEx | .call _ _, _, _, _, hEx
  | .binOp .mul _ _, _, _, _, hEx | .binOp .div _ _, _, _, _, hEx | .binOp .mod _ _, _, _, _, hEx
  | .binOp .min _ _, _, _, _, hEx | .binOp .max _ _, _, _, _, hEx | .binOp .eq _ _, _, _, _, hEx
  | .binOp .ne _ _, _, _, _, hEx | .binOp .lt _ _, _, _, _, hEx | .binOp .le _ _, _, _, _, hEx
  | .binOp .and _ _, _, _, _, hEx | .binOp .or _ _, _, _, _, hEx => by
    simp [extractUnitShift?] at hEx

/-- `extractUnitShift? x dstX e = some off` implies `e` mentions `x`. -/
theorem extractUnitShift?_mentions_x {x : Var} {dstX : List Var} :
    ∀ {e off : Expr}, extractUnitShift? x dstX e = some off → exprMentionsVar x e = true
  | .var v, off, h => by
    unfold extractUnitShift? at h
    split at h
    · rename_i hEq; simp [exprMentionsVar, beq_iff_eq.mp hEq]
    · simp at h
  | .binOp .add a b, off, h => by
    unfold extractUnitShift? at h
    split at h
    · rw [Option.map_eq_some_iff] at h; rcases h with ⟨offB, hB, _⟩
      simp [exprMentionsVar, extractUnitShift?_mentions_x hB]
    · split at h
      · rw [Option.map_eq_some_iff] at h; rcases h with ⟨offA, hA, _⟩
        simp [exprMentionsVar, extractUnitShift?_mentions_x hA]
      · simp at h
  | .binOp .sub a b, off, h => by
    unfold extractUnitShift? at h
    split at h
    · rw [Option.map_eq_some_iff] at h; rcases h with ⟨offA, hA, _⟩
      simp [exprMentionsVar, extractUnitShift?_mentions_x hA]
    · simp at h
  | .const _, _, h | .bufField _ _, _, h | .constBuf _, _, h
  | .letE _ _, _, h | .not _, _, h | .select _ _ _, _, h
  | .intrinsic _ _, _, h | .call _ _, _, h
  | .binOp .mul _ _, _, h | .binOp .div _ _, _, h | .binOp .mod _ _, _, h
  | .binOp .min _ _, _, h | .binOp .max _ _, _, h | .binOp .eq _ _, _, h
  | .binOp .ne _ _, _, h | .binOp .lt _ _, _, h | .binOp .le _ _, _, h
  | .binOp .and _ _, _, h | .binOp .or _ _, _, h => by simp [extractUnitShift?] at h

/-- Completeness helper: if `extractUnitShift? x dstX e = some off` and `evalExprBounds`
    succeeds on `e` under `dimBounds` binding `dstX`, then `evalPureInt` succeeds on `off`. -/
theorem extractUnitShift?_evalExprBounds_ok {fnEnv : PureExprEnv} {ρ : Env}
    {dimBounds : Var → Option Interval} {x : Var} {dstX : List Var}
    (hxDom : (dimBounds x).isSome = true)
    (hDomSub : ∀ v, (dimBounds v).isSome = true → v ∈ dstX) :
    ∀ {e off : Expr},
      isPureExpr e = true → exprHasNoBufField e = true →
      extractUnitShift? x dstX e = some off →
      (∃ r, evalExprBounds fnEnv ρ dimBounds e = .ok r) →
      ∃ v : Int, evalPureInt fnEnv ρ off = .ok v
  | .var v, off, _, _, hEx, _ => by
    unfold extractUnitShift? at hEx
    split at hEx
    · simp only [Option.some.injEq] at hEx; subst off; exact ⟨0, evalPureInt_const fnEnv ρ 0⟩
    · simp at hEx
  | .binOp .add a b, off, hp, hnb, hEx, ⟨r, hEv⟩ => by
    have hUses : exprUsesVarPred (fun v => (dimBounds v).isSome) (.binOp .add a b) = true :=
      exprMentionsVar_imp_usesVarPred hxDom (.binOp .add a b) hnb (extractUnitShift?_mentions_x hEx)
    unfold evalExprBounds at hEv
    simp only [hUses, Bool.not_true, Bool.false_eq_true, ↓reduceIte, bind, Except.bind] at hEv
    cases hEvA : evalExprBounds fnEnv ρ dimBounds a with
    | error _ => simp [hEvA] at hEv
    | ok ia =>
      cases hEvB : evalExprBounds fnEnv ρ dimBounds b with
      | error _ => simp [hEvA, hEvB] at hEv
      | ok ib =>
        simp only [isPureExpr, Bool.and_eq_true] at hp
        simp only [exprHasNoBufField, Bool.and_eq_true] at hnb
        unfold extractUnitShift? at hEx
        by_cases hNoA : (!exprMentionsAny dstX a) = true
        · simp only [hNoA, ↓reduceIte, Option.map_eq_some_iff] at hEx
          rcases hEx with ⟨offB, hExB, rfl⟩
          have hNoA' : exprMentionsAny dstX a = false := by cases h0 : exprMentionsAny dstX a <;> simp [h0] at hNoA ⊢
          have hNotUsesA : exprUsesVarPred (fun v => (dimBounds v).isSome) a = false := by
            cases hU : exprUsesVarPred (fun v => (dimBounds v).isSome) a with
            | false => rfl
            | true =>
              exfalso
              obtain ⟨v, hvDom, hvM⟩ := exprUsesVarPred_imp_mentionsVar a hU
              have hvIn : v ∈ dstX := hDomSub v hvDom
              have hF := List.any_eq_false.mp hNoA' v hvIn
              exact hF hvM
          unfold evalExprBounds at hEvA
          simp only [hNotUsesA, Bool.not_false, ↓reduceIte, bind, Except.bind] at hEvA
          cases hPA : evalPureInt fnEnv ρ a with
          | error _ => simp [hPA] at hEvA
          | ok va =>
            obtain ⟨vb, hPB⟩ := extractUnitShift?_evalExprBounds_ok hxDom hDomSub hp.2 hnb.2 hExB ⟨ib, hEvB⟩
            have hPureOffB : isPureExpr offB = true :=
              ((extractUnitShift?_props hExB).2.2 (fun _ => True) ⟨hp.2, hnb.2, fun _ _ => Or.inl trivial⟩).1
            exact ⟨va + vb, simpAddOff_eval hPA hPB hPureOffB⟩
        · simp only [hNoA, Bool.false_eq_true, ↓reduceIte] at hEx
          by_cases hNoB : (!exprMentionsAny dstX b) = true
          · simp only [hNoB, ↓reduceIte, Option.map_eq_some_iff] at hEx
            rcases hEx with ⟨offA, hExA, rfl⟩
            have hNoB' : exprMentionsAny dstX b = false := by cases h0 : exprMentionsAny dstX b <;> simp [h0] at hNoB ⊢
            have hNotUsesB : exprUsesVarPred (fun v => (dimBounds v).isSome) b = false := by
              cases hU : exprUsesVarPred (fun v => (dimBounds v).isSome) b with
              | false => rfl
              | true =>
                exfalso
                obtain ⟨v, hvDom, hvM⟩ := exprUsesVarPred_imp_mentionsVar b hU
                have hvIn : v ∈ dstX := hDomSub v hvDom
                have hF := List.any_eq_false.mp hNoB' v hvIn
                exact hF hvM
            unfold evalExprBounds at hEvB
            simp only [hNotUsesB, Bool.not_false, ↓reduceIte, bind, Except.bind] at hEvB
            cases hPB : evalPureInt fnEnv ρ b with
            | error _ => simp [hPB] at hEvB
            | ok vb =>
              obtain ⟨va, hPA⟩ := extractUnitShift?_evalExprBounds_ok hxDom hDomSub hp.1 hnb.1 hExA ⟨ia, hEvA⟩
              exact ⟨va + vb, simpAddOff_eval hPA hPB hp.2⟩
          · simp [hNoB] at hEx
  | .binOp .sub a b, off, hp, hnb, hEx, ⟨r, hEv⟩ => by
    have hUses : exprUsesVarPred (fun v => (dimBounds v).isSome) (.binOp .sub a b) = true :=
      exprMentionsVar_imp_usesVarPred hxDom (.binOp .sub a b) hnb (extractUnitShift?_mentions_x hEx)
    unfold evalExprBounds at hEv
    simp only [hUses, Bool.not_true, Bool.false_eq_true, ↓reduceIte, bind, Except.bind] at hEv
    cases hEvA : evalExprBounds fnEnv ρ dimBounds a with
    | error _ => simp [hEvA] at hEv
    | ok ia =>
      cases hEvB : evalExprBounds fnEnv ρ dimBounds b with
      | error _ => simp [hEvA, hEvB] at hEv
      | ok ib =>
        simp only [isPureExpr, Bool.and_eq_true] at hp
        simp only [exprHasNoBufField, Bool.and_eq_true] at hnb
        unfold extractUnitShift? at hEx
        by_cases hNoB : (!exprMentionsAny dstX b) = true
        · simp only [hNoB, ↓reduceIte, Option.map_eq_some_iff] at hEx
          rcases hEx with ⟨offA, hExA, rfl⟩
          have hNoB' : exprMentionsAny dstX b = false := by cases h0 : exprMentionsAny dstX b <;> simp [h0] at hNoB ⊢
          have hNotUsesB : exprUsesVarPred (fun v => (dimBounds v).isSome) b = false := by
            cases hU : exprUsesVarPred (fun v => (dimBounds v).isSome) b with
            | false => rfl
            | true =>
              exfalso
              obtain ⟨v, hvDom, hvM⟩ := exprUsesVarPred_imp_mentionsVar b hU
              have hvIn : v ∈ dstX := hDomSub v hvDom
              have hF := List.any_eq_false.mp hNoB' v hvIn
              exact hF hvM
          unfold evalExprBounds at hEvB
          simp only [hNotUsesB, Bool.not_false, ↓reduceIte, bind, Except.bind] at hEvB
          cases hPB : evalPureInt fnEnv ρ b with
          | error _ => simp [hPB] at hEvB
          | ok vb =>
            obtain ⟨va, hPA⟩ := extractUnitShift?_evalExprBounds_ok hxDom hDomSub hp.1 hnb.1 hExA ⟨ia, hEvA⟩
            exact ⟨va - vb, simpSubOff_eval hPA hPB hp.2⟩
        · simp [hNoB] at hEx
  | .const _, _, _, _, hEx, _ | .bufField _ _, _, _, _, hEx, _ | .constBuf _, _, _, _, hEx, _
  | .letE _ _, _, _, _, hEx, _ | .not _, _, _, _, hEx, _ | .select _ _ _, _, _, _, hEx, _
  | .intrinsic _ _, _, _, _, hEx, _ | .call _ _, _, _, _, hEx, _
  | .binOp .mul _ _, _, _, _, hEx, _ | .binOp .div _ _, _, _, _, hEx, _ | .binOp .mod _ _, _, _, _, hEx, _
  | .binOp .min _ _, _, _, _, hEx, _ | .binOp .max _ _, _, _, _, hEx, _ | .binOp .eq _ _, _, _, _, hEx, _
  | .binOp .ne _ _, _, _, _, hEx, _ | .binOp .lt _ _, _, _, _, hEx, _ | .binOp .le _ _, _, _, _, hEx, _
  | .binOp .and _ _, _, _, _, hEx, _ | .binOp .or _ _, _, _, _, hEx, _ => by
    simp [extractUnitShift?] at hEx

theorem collectOutputDimBounds_single_props {f : Func} {o : FuncOutput}
    (hOuts : f.outputs = [o]) (slices : List (Option Expr)) (outBox : Box) :
    let db := collectOutputDimBounds f slices [outBox]
    (∀ v, (db v).isSome = true → v ∈ o.dims) ∧
    (∀ d dv, o.dims[d]? = some dv → unslicedDim slices d < outBox.length → (db dv).isSome = true) := by
  dsimp only [collectOutputDimBounds]; rw [hOuts]
  simp only [List.zip_cons_cons, List.zip_nil_right, List.foldl_cons, List.foldl_nil]
  suffices ∀ (xs : List (Var × Nat)) (m : Var → Option Interval),
      (∀ v, (m v).isSome = true → v ∈ o.dims) →
      (∀ p ∈ xs, p.1 ∈ o.dims) →
      let m' := xs.foldl (fun m' (dv, d) =>
        match outBox[unslicedDim slices d]? with
        | some iv => fun v => if v == dv then some (match m' dv with | some prev => Interval.union prev iv | none => iv) else m' v
        | none => m') m
      (∀ v, (m' v).isSome = true → v ∈ o.dims) ∧
      (∀ v, (m v).isSome = true → (m' v).isSome = true) ∧
      (∀ dv d, (dv, d) ∈ xs → unslicedDim slices d < outBox.length → (m' dv).isSome = true) by
    have hAll := this (o.dims.zipIdx) (fun _ => none) (fun _ h => by simp at h) (fun p hp => by
      obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hp
      have hk' : k < o.dims.length := by simpa using hk
      rw [List.getElem_zipIdx] at hgk; rw [← hgk]; exact List.getElem_mem hk')
    refine ⟨hAll.1, fun d dv hdv hLt => hAll.2.2 dv d ?_ hLt⟩
    have hd : d < o.dims.length := (List.getElem?_eq_some_iff.mp hdv).1
    have hEq : o.dims[d] = dv := Option.some.inj (by rw [← List.getElem?_eq_getElem hd, hdv])
    have hMem : (o.dims.zipIdx)[d]'(by simpa using hd) ∈ o.dims.zipIdx := List.getElem_mem (by simpa using hd)
    simpa [List.getElem_zipIdx, hEq] using hMem
  intro xs; induction xs with
  | nil => intro m hm _; exact ⟨hm, fun _ h => h, fun _ _ h => by simp at h⟩
  | cons p xr ih =>
    intro m hm hxs
    rcases p with ⟨dv0, d0⟩
    simp only [List.foldl_cons]
    have hMem0 : dv0 ∈ o.dims := hxs (dv0, d0) List.mem_cons_self
    have hSubR : ∀ q ∈ xr, q.1 ∈ o.dims := fun q hq => hxs q (List.mem_cons_of_mem _ hq)
    cases hGet : outBox[unslicedDim slices d0]? with
    | none =>
      obtain ⟨h1, h2, h3⟩ := ih m hm hSubR
      refine ⟨h1, h2, fun dv d hMem hLt => ?_⟩
      rcases List.mem_cons.mp hMem with hEq | hR
      · rcases Prod.mk.inj hEq with ⟨rfl, rfl⟩
        rw [List.getElem?_eq_getElem hLt] at hGet; cases hGet
      · exact h3 dv d hR hLt
    | some iv =>
      set m1 : Var → Option Interval :=
        fun v => if v == dv0 then some (match m dv0 with | some prev => Interval.union prev iv | none => iv) else m v
      have hm1 : ∀ v, (m1 v).isSome = true → v ∈ o.dims := by
        intro v hv; dsimp only [m1] at hv
        by_cases hEq : v = dv0
        · subst v; exact hMem0
        · simp only [beq_false_of_ne hEq, Bool.false_eq_true, ↓reduceIte] at hv; exact hm v hv
      have hMono : ∀ v, (m v).isSome = true → (m1 v).isSome = true := by
        intro v hv; dsimp only [m1]
        by_cases hEq : v = dv0
        · simp [hEq]
        · simp [beq_false_of_ne hEq, hv]
      obtain ⟨h1, h2, h3⟩ := ih m1 hm1 hSubR
      refine ⟨h1, fun v hv => h2 v (hMono v hv), fun dv d hMem hLt => ?_⟩
      rcases List.mem_cons.mp hMem with hEq | hR
      · rcases Prod.mk.inj hEq with ⟨rfl, rfl⟩
        exact h2 dv (by simp [m1])
      · exact h3 dv d hR hLt

theorem evalFuncInputBounds_min_ok {fnEnv : PureExprEnv} {ρ : Env} {f : Func} {inp : FuncInput}
    {outBoxes : List Box} {inOptBox : List (Option Int × Option Int)}
    (hEv : evalFuncInputBounds fnEnv ρ f inp outBoxes = .ok inOptBox)
    {d : Nat} {iv : IntervalExpr} {e : Expr}
    (hGet : inp.bounds[d]? = some iv) (hMin : iv.min = some e) :
    ∃ r, evalExprBounds fnEnv ρ (collectOutputDimBounds f inp.outputSlice outBoxes) e = .ok r := by
  unfold evalFuncInputBounds at hEv
  have hMapM : ∀ {α β ε : Type} {g : α → Except ε β} {xs : List α} {ys : List β},
      xs.mapM g = .ok ys →
      xs.length = ys.length ∧ ∀ (i : Nat) (a : α) (b : β), xs[i]? = some a → ys[i]? = some b → g a = .ok b := by
    intro α β ε g xs; induction xs with
    | nil => intro ys h; simp only [List.mapM_nil, pure, Except.pure, Except.ok.injEq] at h; subst ys; exact ⟨rfl, fun _ _ _ h1 => by simp at h1⟩
    | cons x xr ih =>
      intro ys h
      simp only [List.mapM_cons, bind, Except.bind, pure, Except.pure] at h
      cases hx : g x with
      | error _ => simp [hx] at h
      | ok y =>
        simp only [hx] at h
        cases hr : xr.mapM g with
        | error _ => simp [hr] at h
        | ok yr =>
          simp only [hr, Except.ok.injEq] at h; subst ys
          obtain ⟨hL, hA⟩ := ih hr
          refine ⟨by simp [hL], fun i a b ha hb => ?_⟩
          cases i with
          | zero => simp only [List.getElem?_cons_zero, Option.some.injEq] at ha hb; subst a; subst b; exact hx
          | succ j => exact hA j a b ha hb
  obtain ⟨hLen, hAll⟩ := hMapM hEv
  have hdB : d < inp.bounds.length := (List.getElem?_eq_some_iff.mp hGet).1
  have hdZ : d < (inp.bounds.zipIdx).length := by simpa using hdB
  have hdO : d < inOptBox.length := by omega
  have hGetZ : (inp.bounds.zipIdx)[d]? = some (iv, d) := by
    rw [List.getElem?_zipIdx, hGet]; simp
  have hStep := hAll d (iv, d) inOptBox[d] hGetZ (List.getElem?_eq_getElem hdO)
  dsimp only [bind, Except.bind] at hStep
  cases hIv : evalIntervalBounds fnEnv ρ (collectOutputDimBounds f inp.outputSlice outBoxes) iv with
  | error _ => simp [hIv] at hStep
  | ok base =>
    unfold evalIntervalBounds at hIv
    rw [hMin] at hIv
    simp only [bind, Except.bind] at hIv
    cases hE : evalExprBounds fnEnv ρ (collectOutputDimBounds f inp.outputSlice outBoxes) e with
    | error _ => simp [hE] at hIv
    | ok r => exact ⟨r, rfl⟩

/-- Shift an `IntervalExpr` by adding `off` to both endpoints (no-op when `off = 0`). -/
def shiftIntervalExpr (iv : IntervalExpr) (off : Expr) : IntervalExpr :=
  if isConstZero off then iv
  else ⟨iv.min.map (fun e => simpAddOff e off), iv.max.map (fun e => simpAddOff e off)⟩

theorem shiftIntervalExpr_eval {fnEnv : PureExprEnv} {ρ : Env}
    {iv : IntervalExpr} {off : Expr} {oi : Option Int × Option Int} {vOff : Int}
    (hIv : evalPureInterval fnEnv ρ iv = .ok oi)
    (hOff : evalPureInt fnEnv ρ off = .ok vOff)
    (hpOff : isPureExpr off = true) :
    evalPureInterval fnEnv ρ (shiftIntervalExpr iv off) =
      .ok (oi.1.map (· + vOff), oi.2.map (· + vOff)) := by
  unfold shiftIntervalExpr
  by_cases hZ : isConstZero off = true
  · have hEqO := isConstZero_eq_iff.mp hZ; subst hEqO
    rw [evalPureInt_const] at hOff; cases hOff
    simp only [isConstZero_zero, ↓reduceIte]
    rcases oi with ⟨lo?, hi?⟩
    have h1 : lo?.map (· + 0) = lo? := by cases lo? <;> simp
    have h2 : hi?.map (· + 0) = hi? := by cases hi? <;> simp
    rw [h1, h2]; exact hIv
  · simp only [hZ, Bool.false_eq_true, ↓reduceIte]
    rcases oi with ⟨lo?, hi?⟩
    obtain ⟨hLo, hHi⟩ := (evalPureInterval_iff fnEnv ρ iv lo? hi?).mp hIv
    rw [evalPureInterval_iff]
    constructor
    · cases hm : iv.min with
      | none => rw [hm] at hLo; cases lo? <;> simp [OptEndpointEval] at hLo ⊢
      | some eLo =>
        rw [hm] at hLo
        cases lo? with
        | none => simp [OptEndpointEval] at hLo
        | some vLo =>
          dsimp only [OptEndpointEval] at hLo ⊢
          exact simpAddOff_eval hLo hOff hpOff
    · cases hM : iv.max with
      | none => rw [hM] at hHi; cases hi? <;> simp [OptEndpointEval] at hHi ⊢
      | some eHi =>
        rw [hM] at hHi
        cases hi? with
        | none => simp [OptEndpointEval] at hHi
        | some vHi =>
          dsimp only [OptEndpointEval] at hHi ⊢
          exact simpAddOff_eval hHi hOff hpOff

theorem shiftIntervalExpr_safe {P : Var → Prop} {iv : IntervalExpr} {off : Expr}
    (hIv : IntervalSafe P iv) (hOff : ExprSafe P off) :
    IntervalSafe P (shiftIntervalExpr iv off) := by
  unfold shiftIntervalExpr
  split
  · exact hIv
  · constructor
    · intro e he
      cases hm : iv.min with
      | none => simp [hm] at he
      | some eLo =>
        simp only [hm, Option.map_some, Option.some.injEq] at he; subst e
        exact simpAddOff_safe (hIv.1 eLo hm) hOff
    · intro e he
      cases hM : iv.max with
      | none => simp [hM] at he
      | some eHi =>
        simp only [hM, Option.map_some, Option.some.injEq] at he; subst e
        exact simpAddOff_safe (hIv.2 eHi hM) hOff

theorem isBoundedInterval_shiftIntervalExpr {iv : IntervalExpr} {off : Expr}
    (h : isBoundedInterval iv = true) :
    isBoundedInterval (shiftIntervalExpr iv off) = true := by
  unfold shiftIntervalExpr
  split
  · exact h
  · unfold isBoundedInterval at h ⊢
    cases hm : iv.min <;> cases hM : iv.max <;> simp [hm, hM] at h ⊢

/-! ### Section 2: Stage 3b Data Structures (`AliasTransform`, `AliasForest`, `AliasedPipeline`) -/

/-- Concrete view-statement recipe emitted for an aliased child buffer `child` of `parent`. -/
inductive AliasEmitKind where
  /-- Identity coordinate view (`cloneBuffer` or `cropBuffer` to `physBounds`). -/
  | cropOnly (noCrop : Bool := false)
  /-- Sliced view of `parent` (`sliceBuffer` at `slices`, then optional `cropBuffer`). -/
  | sliceView (slices : List (Option Expr))
  /-- Permuted view of `parent` (`transpose` with bijective/injective `perm`, then optional `cropBuffer`). -/
  | transposeView (perm : List (Option Nat)) (noCrop : Bool := false)
  /-- Affine shifted/folded `makeBuffer` view of an internal-rooted diagonal-`CoordMap` `parent`. -/
  | shiftedMakeBuffer (offsets : List Expr) (inheritFold : List Bool)
  deriving Repr

/-- Per-edge affine copy-aliasing transform linking `child` to `parent`. -/
structure AliasTransform where
  copyFunc     : FuncId
  inputIdx     : Nat
  isForward    : Bool
  isPadded     : Bool
  isMultiInput : Bool
  emitKind     : AliasEmitKind
  /-- Maps child dim `d` to parent dim `some pd`. Always injective with no `none` entries. -/
  permutation  : List (Option Nat)
  /-- Per child dim scale (`1` for all unit-stride affine aliases). -/
  scales       : List Int
  /-- Per child dim offset: `parent_coord[perm[d]] = child_coord[d] + offsets[d]`. -/
  offsets      : List Expr
  /-- For backward `makeStack` aliases: sliced dimensions of `parent`. -/
  outputSlice  : List (Option Expr)
  /-- Whether child dim `d` inherits `parent`'s ring-buffer fold factor. -/
  inheritFold  : List Bool
  deriving Repr

/-- DAG-level alias forest produced by Stage 3b (`aliasCopies`). -/
structure AliasForest where
  /-- Association list `(child, parent, tr)` for every aliased internal buffer. -/
  parentOf        : List (Var × Var × AliasTransform) := []
  /-- Physical allocation bounds at `storeAt` (may be grown beyond `rawBoundsAt storeAt`). -/
  physBounds      : List (Var × BoxExpr) := []
  /-- Internal roots whose physical bounds were grown beyond `origBounds`. -/
  wasGrown        : List Var := []
  /-- Fresh `.shared` backing symbol allocated for each `wasGrown` buffer. -/
  sharedSyms      : List (Var × Var) := []
  /-- Fresh intermediate view symbol for each `.sliceView`/`.transposeView` child that crops. -/
  viewTmpSyms     : List (Var × Var) := []
  /-- Copy edges `(copyFunc.id, inputIdx)` completely eliminated by aliasing. -/
  eliminatedEdges : List (FuncId × Nat) := []
  deriving Repr

/-- Complete Stage 3b output passed to Stage 4 (`Emit`). -/
structure AliasedPipeline where
  folded    : FoldedPipeline
  forest    : AliasForest
  nextVarId : Nat

namespace AliasForest

def empty : AliasForest := {}

def parentOf? (af : AliasForest) (v : Var) : Option (Var × AliasTransform) :=
  (af.parentOf.find? (fun p => p.1 == v)).map Prod.snd

def isAliased (af : AliasForest) (v : Var) : Bool :=
  (af.parentOf? v).isSome

def findRootFuel (af : AliasForest) : Nat → Var → Var
  | 0, v => v
  | fuel + 1, v =>
    match af.parentOf? v with
    | some (p, _) => af.findRootFuel fuel p
    | none => v

def findRoot (af : AliasForest) (v : Var) : Var :=
  af.findRootFuel (af.parentOf.length + 1) v

def aliasDepthFuel (af : AliasForest) : Nat → Var → Nat
  | 0, _ => 0
  | fuel + 1, v =>
    match af.parentOf? v with
    | some (p, _) => 1 + af.aliasDepthFuel fuel p
    | none => 0

def aliasDepth (af : AliasForest) (v : Var) : Nat :=
  af.aliasDepthFuel (af.parentOf.length + 1) v

def isGrown (af : AliasForest) (v : Var) : Bool :=
  v ∈ af.wasGrown

def sharedSym? (af : AliasForest) (v : Var) : Option Var :=
  (af.sharedSyms.find? (fun p => p.1 == v)).map Prod.snd

def viewTmpSym? (af : AliasForest) (v : Var) : Option Var :=
  (af.viewTmpSyms.find? (fun p => p.1 == v)).map Prod.snd

def isEliminatedEdge (af : AliasForest) (fid : FuncId) (idx : Nat) : Bool :=
  af.eliminatedEdges.any (fun p => p.1 == fid && p.2 == idx)

def physBoundsOf? (af : AliasForest) (v : Var) : Option BoxExpr :=
  getBoxAssoc af.physBounds v

/-- Check whether every edge from `v` up to its alias root uses only `.cropOnly` or
    `.shiftedMakeBuffer` (preserving diagonal `CoordMap` on internal roots). -/
def chainIsDiagonalFuel (af : AliasForest) : Nat → Var → Bool
  | 0, _ => false
  | fuel + 1, v =>
    match af.parentOf? v with
    | none => true
    | some (p, tr) =>
      match tr.emitKind with
      | .cropOnly _ | .shiftedMakeBuffer _ _ => af.chainIsDiagonalFuel fuel p
      | .sliceView _ | .transposeView _ _ => false

def chainIsDiagonal (af : AliasForest) (v : Var) : Bool :=
  af.chainIsDiagonalFuel (af.parentOf.length + 1) v

end AliasForest

namespace AliasedPipeline

abbrev ap (al : AliasedPipeline) : AnalyzedPipeline := al.folded.base
abbrev spec (al : AliasedPipeline) : PipelineSpec := al.folded.base.spec

/-- Physical allocation bounds for `sym` at its `storeAt` scope. -/
def physBoundsAtStore (al : AliasedPipeline) (sym : Var) : BoxExpr :=
  match al.forest.physBoundsOf? sym with
  | some bx => bx
  | none =>
    match al.ap.findNode? sym with
    | some n => (al.folded.rawBoundsAt n.storeAt sym).getD n.allocBounds
    | none => []

/-- Backing symbol of `sym` to use when creating an alias child of `sym`:
    `sharedSym` if grown, else `uncroppedSym` if cropped inside a loop, else `sym`. -/
def backingSymForAlias (al : AliasedPipeline) (sym : Var) : Var :=
  match al.forest.sharedSym? sym with
  | some s => s
  | none =>
    match al.ap.findNode? sym with
    | some n => if n.needsUncropped then n.uncroppedSym.getD sym else sym
    | none => sym

/-- Whether `f` is an unpadded copy whose edges were ALL eliminated by aliasing. -/
def isEliminatedCopyFunc (al : AliasedPipeline) (f : Func) : Bool :=
  match f.kind with
  | .copy _ false =>
    (List.range f.inputs.length).all (fun i => al.forest.isEliminatedEdge f.id i)
  | _ => false

/-- Whether `sym`'s producer in `spec.funcs` is a completely eliminated unpadded copy. -/
def isEliminatedProducer (al : AliasedPipeline) (sym : Var) : Bool :=
  match al.spec.findProducer? sym with
  | some f => al.isEliminatedCopyFunc f
  | none => false

/-- Whether `sym`'s alias-tree root is a read-only external input or constant buffer. -/
def isExtReadOnlyRoot (al : AliasedPipeline) (sym : Var) : Bool :=
  match al.ap.findNode? (al.forest.findRoot sym) with
  | some rn => rn.isInput || rn.isConstant
  | none => false

/-- Effective ring-buffer fold factor of buffer `sym` on dim `d`:
    - Unaliased roots keep Stage 3a's `folded.dimFoldAt sym d`.
    - Aliased children inherit fold factor only when `tr.inheritFold[d] = true`
      (and recursively from their parent); otherwise unfolded (`none`). -/
def effectiveDimFoldFuel (al : AliasedPipeline) : Nat → Var → Nat → Option DimFoldInfo
  | 0, _, _ => none
  | fuel + 1, sym, d =>
    match al.forest.parentOf? sym with
    | none => al.folded.dimFoldAt sym d
    | some (p, tr) =>
      if tr.inheritFold.getD d false then
        match tr.permutation[d]? with
        | some (some pd) => al.effectiveDimFoldFuel fuel p pd
        | _ => none
      else none

def effectiveDimFoldAt (al : AliasedPipeline) (sym : Var) (d : Nat) : Option DimFoldInfo :=
  al.effectiveDimFoldFuel (al.forest.parentOf.length + 1) sym d

end AliasedPipeline

/-! ### Section 3: Coordinate Transform Semantics & Box Mapping -/

/-- Pure coordinate mapping induced by a single `AliasTransform` edge (from child logical
    coordinates `c` to parent logical coordinates), given evaluated offsets and slice values.
    Always returns a `Coord` of length `parentRank`. -/
def evalEdgeMap (tr : AliasTransform) (parentRank : Nat)
    (offVals : List Int) (sliceVals : List (Option Int)) (c : Coord) : Coord :=
  match tr.emitKind with
  | .cropOnly _ => (List.range parentRank).map fun d => c.getD d 0
  | .sliceView _ =>
    let rec ins : Nat → List (Option Int) → Nat → Coord
      | 0, _, _ => []
      | n + 1, [], ci => c.getD ci 0 :: ins n [] (ci + 1)
      | n + 1, some v :: sRest, ci => v :: ins n sRest ci
      | n + 1, none :: sRest, ci => c.getD ci 0 :: ins n sRest (ci + 1)
    ins parentRank sliceVals 0
  | .transposeView perm _ =>
    (List.range parentRank).map fun pd =>
      match (perm.zipIdx).find? (fun (p?, _) => p? == some pd) with
      | some (_, cd) => c.getD cd 0
      | none => 0
  | .shiftedMakeBuffer _ _ =>
    (List.range parentRank).map fun pd => c.getD pd 0 + offVals.getD pd 0

/-- Map a symbolic child box `childBox` into `parent`'s coordinate space via `tr`. -/
def mapChildBoxToParent (tr : AliasTransform) (childBox : BoxExpr) (parentRank : Nat) : BoxExpr :=
  match tr.emitKind with
  | .cropOnly _ => childBox.take parentRank
  | .sliceView slices =>
    let rec go : Nat → List (Option Expr) → Nat → BoxExpr
      | 0, _, _ => []
      | n + 1, [], ci =>
        childBox.getD ci IntervalExpr.all :: go n [] (ci + 1)
      | n + 1, some se :: sRest, ci =>
        IntervalExpr.point se :: go n sRest ci
      | n + 1, none :: sRest, ci =>
        childBox.getD ci IntervalExpr.all :: go n sRest (ci + 1)
    go parentRank slices 0
  | .transposeView perm _ =>
    (List.range parentRank).map fun pd =>
      match (perm.zipIdx).find? (fun (p?, _) => p? == some pd) with
      | some (_, cd) => childBox.getD cd IntervalExpr.all
      | none => IntervalExpr.point (.const 0)
  | .shiftedMakeBuffer offsets _ =>
    (List.range parentRank).map fun pd =>
      shiftIntervalExpr (childBox.getD pd IntervalExpr.all) (offsets.getD pd (.const 0))

/-! ### Section 4: Affine Copy-Edge Analysis (`buildForwardTransform`, `buildBackwardTransform`) -/

/-- Whether a buffer has any Stage 3a fold factor on any dimension. -/
def hasAnyFold (fp : FoldedPipeline) (sym : Var) : Bool :=
  match fp.findBufFold? sym with
  | some bf => bf.foldFactors.any Option.isSome
  | none => false

/-- Whether a buffer has any Stage 3a fold factor OR sliding decision. -/
def hasAnyFoldOrSlide (fp : FoldedPipeline) (sym : Var) : Bool :=
  match fp.findBufFold? sym with
  | some bf => bf.foldFactors.any Option.isSome || bf.slideInfo?.isSome
  | none => false

/-- Whether `sym` is used as the primary `src` (`inputs[0]`) of any padded copy in `spec.funcs`. -/
def isSrcOfAnyPaddedCopy (spec : PipelineSpec) (sym : Var) : Bool :=
  spec.funcs.any fun f =>
    match f.kind, f.inputs with
    | .copy _ true, srcInp :: _ => srcInp.buffer == sym
    | _, _ => false

/-- Whether `sym` is used by any copy that is unsafe when `sym` aliases an external input
    or constant buffer:
    - primary `src` (`inputs[0]`) of a padded copy (OOB external input would write `pad` instead of aborting),
    - input of an unpadded copy writing directly to an external output (OOB external input would skip),
    - input of an unpadded copy with non-implied `inputCrop` (`.cropBuffer` cannot crop broadcast dims). -/
def isSrcOfUnsafeCopyForExtRoot (spec : PipelineSpec) (sym : Var) : Bool :=
  spec.funcs.any fun f =>
    match f.kind, f.outputs with
    | .copy _ true, _ =>
      match f.inputs with
      | srcInp :: _ => srcInp.buffer == sym
      | _ => false
    | .copy _ false, [o] =>
      let dstRank := (spec.findBuffer? o.buffer).map (·.dims.length) |>.getD 0
      f.inputs.any fun inp =>
        inp.buffer == sym && (spec.outputs.contains o.buffer || !edgeInputCropImplied o dstRank inp)
    | _, _ => false

/-- Check whether `perm` is a bijection on `0 .. rank - 1` (all `some k`, `k < rank`, `Nodup`,
    length = `rank`). -/
def isBijectivePerm (rank : Nat) (perm : List (Option Nat)) : Bool :=
  perm.length == rank &&
  let idxs := perm.filterMap id
  idxs.length == rank &&
  idxs.all (fun k => k < rank) &&
  idxs.eraseDups.length == rank

/-- Check whether `perm` is the identity permutation `[some 0, some 1, ..., some (rank - 1)]`. -/
def isIdentityPerm (rank : Nat) (perm : List (Option Nat)) : Bool :=
  perm == (List.range rank).map some

/-- Analyze `sinp.bounds` against `o.dims` to extract `(src_d, offset)` for each `dst_d`:
    every `src_x[src_d]` must have the form `o.dims[dst_d] + offset` for a unique `dst_d`,
    and every `dst_d` must map to a unique `src_d < srcRank` (`srcRank = sinp.bounds.length`). -/
def analyzeAffineCopyAxes (srcRank : Nat) (dstDims : List Var) (srcBounds : BoxExpr) :
    Option (List (Nat × Expr)) :=
  if srcBounds.length != srcRank then none
  else
    -- Each `dst_d` finds the unique `src_d` whose bound mentions `dstDims[dst_d]` and is a unit shift.
    let pairs? : Option (List (Nat × Expr)) := (dstDims.zipIdx).mapM fun (dv, _) =>
      let hits := (srcBounds.zipIdx).filterMap fun (iv, sd) =>
        match iv.min, iv.max with
        | some lo, some hi =>
          if exprBeq lo hi && exprMentionsVar dv lo then
            (extractUnitShift? dv dstDims lo).map (fun off => (sd, off))
          else none
        | _, _ => none
      match hits with
      | [(sd, off)] => if sd < srcRank then some (sd, off) else none
      | _ => none
    match pairs? with
    | none => none
    | some pairs =>
      let srcDims := pairs.map Prod.fst
      if srcDims.eraseDups.length == pairs.length && pairs.length == srcRank then
        some pairs
      else none

/-- Analyze a forward copy-aliasing candidate (`dst` aliasing `src`) for copy edge `(sf, inputIdx)`. -/
def buildForwardTransform (fp : FoldedPipeline) (af : AliasForest)
    (sf : SanitizedFunc) (inputIdx : Nat) : Option AliasTransform :=
  let ap := fp.base
  match sf.orig.kind, sf.orig.outputs, sf.inputs[inputIdx]? with
  | .copy _ isPadded, [o], some sinp =>
    let isMulti := !isPadded && sf.inputs.length > 1
    if isMulti then none
    else if sinp.outputSlice.any Option.isSome then none
    else if !sinp.outputCrop.all isUnconstrainedInterval then none
    else
      match ap.findNode? sinp.orig.buffer, ap.findNode? o.buffer with
      | some srcNode, some dstNode =>
        let srcRank := srcNode.expr.dims.length
        let dstRank := dstNode.expr.dims.length
        if o.dims.length != dstRank || srcRank != dstRank then none
        else
          match analyzeAffineCopyAxes srcRank o.dims sinp.bounds with
          | none => none
          | some pairs =>
            let perm : List (Option Nat) := pairs.map (fun p => some p.1)
            let offs : List Expr := pairs.map Prod.snd
            let allZero := offs.all isConstZero
            let isId := isIdentityPerm dstRank perm
            let rootSym := af.findRoot srcNode.sym
            let rootIsExtReadOnly :=
              match ap.findNode? rootSym with
              | some rn => rn.isInput || rn.isConstant
              | none => true
            let rootIsInternal :=
              match ap.findNode? rootSym with
              | some rn => !rn.isInput && !rn.isOutput && !rn.isConstant
              | none => false
            let srcFolded := hasAnyFold fp srcNode.sym
            let inheritFold : List Bool := (List.range dstRank).map fun d =>
              (fp.dimFoldAt srcNode.sym d).isSome
            let emitKind? : Option AliasEmitKind :=
              if isId && allZero && !srcFolded then
                some (.cropOnly rootIsExtReadOnly)
              else if !isId && allZero && !isPadded && !srcFolded && isBijectivePerm dstRank perm then
                some (.transposeView perm rootIsExtReadOnly)
              else if isId && rootIsInternal && af.chainIsDiagonal srcNode.sym then
                -- For folded parents, only allow zero offset on folded dims.
                let foldOffOk := (List.range dstRank).all fun d =>
                  !(inheritFold.getD d false) || isConstZero (offs.getD d (.const 0))
                if foldOffOk then
                  if allZero && !srcFolded then some (.cropOnly false)
                  else some (.shiftedMakeBuffer offs inheritFold)
                else none
              else none
            emitKind?.map fun ek =>
              { copyFunc := sf.orig.id
                inputIdx := inputIdx
                isForward := true
                isPadded := isPadded
                isMultiInput := false
                emitKind := ek
                permutation := perm
                scales := List.replicate dstRank 1
                offsets := offs
                outputSlice := []
                inheritFold := inheritFold }
      | _, _ => none
  | _, _, _ => none

/-- Analyze a backward copy-aliasing candidate (`src` aliasing `dst`) for copy edge `(sf, inputIdx)`.
    Supports `makeCopy`, `makePaddedCopy`, `makeConcat`, and `makeStack`. -/
def buildBackwardTransform (fp : FoldedPipeline) (af : AliasForest)
    (sf : SanitizedFunc) (inputIdx : Nat) : Option AliasTransform :=
  let ap := fp.base
  match sf.orig.kind, sf.orig.outputs, sf.inputs[inputIdx]? with
  | .copy _ isPadded, [o], some sinp =>
    let isMulti := !isPadded && sf.inputs.length > 1
    match ap.findNode? sinp.orig.buffer, ap.findNode? o.buffer with
    | some srcNode, some dstNode =>
      let srcRank := srcNode.expr.dims.length
      let dstRank := dstNode.expr.dims.length
      let hasSlice := sinp.outputSlice.any Option.isSome
      let numSliced := sinp.outputSlice.countP Option.isSome
      if o.dims.length != srcRank then none
      else if hasSlice && (srcRank + numSliced != dstRank || isPadded) then none
      else if !hasSlice && srcRank != dstRank then none
      else
        match analyzeAffineCopyAxes srcRank o.dims sinp.bounds with
        | none => none
        | some pairs =>
          -- `pairs[dst_d] = (src_d, off)` means `src_coord[src_d] = dst_unsliced[dst_d] + off`,
          -- hence `dst_coord[unslicedDim outputSlice dst_d] = src_coord[src_d] + (-off)`.
          let invPairs? : Option (List (Nat × Expr)) := (List.range srcRank).mapM fun sd =>
            match (pairs.zipIdx).find? (fun ((s, _), _) => s == sd) with
            | some ((_, off), dst_d) =>
              let od := unslicedDim sinp.outputSlice dst_d
              if od < dstRank then some (od, simpNegOff off) else none
            | none => none
          match invPairs? with
          | none => none
          | some invPairs =>
            let perm : List (Option Nat) := invPairs.map (fun p => some p.1)
            let offs : List Expr := invPairs.map Prod.snd
            let allZero := offs.all isConstZero
            let rootSym := af.findRoot dstNode.sym
            let rootIsInternal :=
              match ap.findNode? rootSym with
              | some rn => !rn.isInput && !rn.isOutput && !rn.isConstant
              | none => false
            let emitKind? : Option AliasEmitKind :=
              if hasSlice then
                -- `makeStack` style: require identity on unsliced dims & zero offsets.
                let sliceIdentity := (List.range srcRank).all fun d =>
                  perm[d]? == some (some (unslicedDim sinp.outputSlice d))
                if sliceIdentity && allZero && sinp.outputSlice.length ≤ dstRank then
                  some (.sliceView sinp.outputSlice)
                else none
              else
                let isId := isIdentityPerm dstRank perm
                if isId && allZero then
                  some (.cropOnly false)
                else if !isId && allZero && !isPadded && isBijectivePerm dstRank perm then
                  some (.transposeView perm false)
                else if isId && rootIsInternal && af.chainIsDiagonal dstNode.sym then
                  some (.shiftedMakeBuffer offs (List.replicate srcRank false))
                else none
            emitKind?.map fun ek =>
              { copyFunc := sf.orig.id
                inputIdx := inputIdx
                isForward := false
                isPadded := isPadded
                isMultiInput := isMulti
                emitKind := ek
                permutation := perm
                scales := List.replicate srcRank 1
                offsets := offs
                outputSlice := sinp.outputSlice
                inheritFold := List.replicate srcRank false }
    | _, _ => none
  | _, _, _ => none

/-! ### Section 5: Safety Checks & Commit (`tryCommitAlias`) -/

/-- Check that merging `childRoot`'s alias tree into `parentRoot`'s alias tree never puts
    two distinct outputs of a `.call` func in the same tree, never puts an input and an
    output of the same `.call` func in the same tree, never puts a padded copy's `pad`
    buffer in the same tree as its `dst`, and never puts a padded copy's `src` and `dst`
    in the same tree unless that padded copy itself is committed as an alias edge. -/
def callAndPadTreesDisjoint (spec : PipelineSpec) (af : AliasForest)
    (childRoot parentRoot : Var) (newPaddedCopy? : Option FuncId := none) : Bool :=
  let inC (v : Var) : Bool := af.findRoot v == childRoot
  let inP (v : Var) : Bool := af.findRoot v == parentRoot
  let cross (u v : Var) : Bool := (inC u && inP v) || (inP u && inC v)
  spec.funcs.all fun f =>
    match f.kind with
    | .call _ _ _ =>
      let outs := f.outputs.map (·.buffer)
      let ins := f.inputs.map (·.buffer)
      -- No two distinct outputs of `f` merge into one tree.
      (outs.zipIdx).all (fun (o1, j1) =>
        (outs.zipIdx).all (fun (o2, j2) => j1 == j2 || !cross o1 o2)) &&
      -- No input and output of `f` merge into one tree.
      ins.all (fun inp => outs.all (fun out => !cross inp out))
    | .copy _ true =>
      match f.inputs, f.outputs with
      | [srcInp, padInp], [o] =>
        let isAliasedPad := newPaddedCopy? == some f.id ||
          af.parentOf.any (fun (_, _, tr) => tr.copyFunc == f.id && tr.isPadded)
        !cross padInp.buffer o.buffer && (isAliasedPad || !cross srcInp.buffer o.buffer)
      | _, _ => true
    | .copy _ false =>
      -- Prevent two distinct un-eliminated inputs of a non-eliminated copy from conflicting
      -- with `dst` in ways not justified by their own edge: actually an un-eliminated edge
      -- `src → dst` must not have `src` and `dst` in the same tree!
      match f.outputs with
      | [o] =>
        (f.inputs.zipIdx).all fun (inp, i) =>
          af.isEliminatedEdge f.id i || !cross inp.buffer o.buffer
      | _ => true

/-- Check whether two input edges `i ≠ j` of a multi-input copy `sf` write provably disjoint
    regions of output `o` (either via distinct `outputSlice` values at some dim, or disjoint
    `outputCrop` intervals at some dim). -/
def copyEdgesDisjoint (sinpI sinpJ : SanitizedFuncInput) (dstRank : Nat) : Bool :=
  (List.range dstRank).any fun d =>
    -- Disjoint via `outputSlice`: both slice dim `d` at provably unequal expressions.
    let sliceDisj :=
      match sinpI.outputSlice[d]?, sinpJ.outputSlice[d]? with
      | some (some e1), some (some e2) => proveNe e1 e2
      | _, _ => false
    -- Disjoint via `outputCrop`: both crop dim `d` to provably disjoint intervals.
    let cropDisj :=
      match sinpI.outputCrop[d]?, sinpJ.outputCrop[d]? with
      | some iv1, some iv2 => proveIntervalDisjoint iv1 iv2
      | _, _ => false
    sliceDisj || cropDisj

/-- Check whether `child`'s mapped bounds fit inside `sinp.outputCrop` and `sinp.outputSlice`
    and whether `sinp` is provably disjoint from every other input edge of `sf`. -/
def multiInputSliceSafe (sf : SanitizedFunc) (inputIdx : Nat) (dstRank : Nat)
    (mappedInParent parentOrigBounds : BoxExpr) : Bool :=
  match sf.inputs[inputIdx]? with
  | none => false
  | some sinp =>
    let allDisj := (sf.inputs.zipIdx).all fun (other, j) =>
      j == inputIdx || copyEdgesDisjoint sinp other dstRank
    let fitsOutCrop :=
      if sinp.outputCrop.isEmpty then true
      else proveBoxSubset mappedInParent sinp.outputCrop
    let fitsParentOrig := proveBoxSubset mappedInParent parentOrigBounds
    allDisj && fitsOutCrop && fitsParentOrig

/-- Current physical bounds of `sym` in `(fp, af)`. -/
def curPhysBounds (fp : FoldedPipeline) (af : AliasForest) (sym : Var) : BoxExpr :=
  match af.physBoundsOf? sym with
  | some bx => bx
  | none =>
    match fp.base.findNode? sym with
    | some n => (fp.rawBoundsAt n.storeAt sym).getD n.allocBounds
    | none => []

/-- Check whether `child`'s `origBounds` at `parent.storeAt` fits inside `sinp.inputCrop`
    (required for padded copies so border writes never clobber `src` interior). -/
def paddedInputCropSafe (fp : FoldedPipeline) (sinp : SanitizedFuncInput) (srcNode : BufferNode) : Bool :=
  if sinp.inputCrop.all isUnconstrainedInterval then true
  else
    let srcOrig := (fp.rawBoundsAt srcNode.storeAt srcNode.sym).getD srcNode.allocBounds
    proveBoxSubset srcOrig sinp.inputCrop

/-- Check whether `sf`'s `inputCrop` is implied for an unpadded copy edge. -/
def unpaddedInputCropSafe (ap : AnalyzedPipeline) (sf : SanitizedFunc) (sinp : SanitizedFuncInput) : Bool :=
  match sf.orig.outputs with
  | [o] =>
    let dstRank := (ap.spec.findBuffer? o.buffer).map (·.dims.length) |>.getD 0
    edgeInputCropImplied o dstRank sinp.orig
  | _ => false

/-- Check whether any node in `rootSym`'s alias tree is a padded alias child. -/
def treeHasNoPaddedChild (af : AliasForest) (rootSym : Var) : Bool :=
  af.parentOf.all fun (_, p, tr) =>
    !(af.findRoot p == rootSym && tr.isPadded)

/-- Check whether any node in `rootSym`'s alias tree uses `.shiftedMakeBuffer`. -/
def treeHasShiftedMakeBuffer (af : AliasForest) (rootSym : Var) : Bool :=
  af.parentOf.any fun (_, p, tr) =>
    af.findRoot p == rootSym &&
    match tr.emitKind with
    | .shiftedMakeBuffer _ _ => true
    | _ => false

/-- Check whether `v` is itself a forward padded alias child (kept strictly as a leaf). -/
def isForwardPaddedChild (af : AliasForest) (v : Var) : Bool :=
  match af.parentOf? v with
  | some (_, tr) => tr.isForward && tr.isPadded
  | none => false

/-- Check whether `sym` has any existing alias child in `af`. -/
def hasAliasChild (af : AliasForest) (sym : Var) : Bool :=
  af.parentOf.any (fun (_, p, _) => p == sym)

/-- Check whether `sym` is in `resolved.loopCrops` for some loop `r`. -/
def isLoopCroppedAnywhere (ap : AnalyzedPipeline) (sym : Var) : Bool :=
  (List.range (ap.spec.loops.size - 1)).any fun i =>
    let r : LoopRef := i + 1
    (ap.resolved.loopCrops r).any (fun p => p.1 == sym)

/-- Check whether every buffer currently in `treeRoot`'s alias tree has a total producer
    (`.call` or padded `.copy`, never an unpadded `.copy` that could leave unwritten cells
    exposing pre-existing caller data when aliased into an external output buffer). -/
def treeProducersTotalForExtOut (spec : PipelineSpec) (af : AliasForest) (treeRoot : Var) : Bool :=
  spec.buffers.all fun b =>
    if af.findRoot b.sym == treeRoot then
      match spec.findProducer? b.sym with
      | some f =>
        match f.kind with
        | .copy _ false => false
        | _ => true
      | none => false
    else true

/-- Try to commit `childSym` aliasing `parentSym` via `tr`, returning updated `AliasForest`
    if every soundness check passes. -/
def tryCommitAlias (fp : FoldedPipeline) (af : AliasForest)
    (sf : SanitizedFunc) (childSym parentSym : Var) (tr : AliasTransform) :
    Option AliasForest :=
  let ap := fp.base
  let spec := ap.spec
  match ap.findNode? childSym, ap.findNode? parentSym, sf.inputs[tr.inputIdx]? with
  | some child, some parent, some sinp =>
    -- 1. Basic structural & acyclicity checks.
    if child.isInput || child.isOutput || child.isConstant then none
    else if (spec.findProducer? childSym).isNone then none
    else if af.isAliased childSym then none
    else
      let childRoot := af.findRoot childSym
      let parentRoot := af.findRoot parentSym
      if childRoot == parentRoot then none
      else if isForwardPaddedChild af parentSym then none
      else if !spec.loops.isAncestor parent.storeAt child.storeAt then none
      else if !exprBeq child.elemSize parent.elemSize then none
      else
        match ap.findNode? parentRoot with
        | none => none
        | some rootNode =>
          -- 2. Call-argument and padded-copy tree disjointness (preserves `ValidCallArgs`!).
          -- Note: for unpadded edges, `sf`'s own `(sf.id, tr.inputIdx)` edge will be eliminated,
          -- so check disjointness with that edge already marked eliminated if `!tr.isPadded`.
          let afPre := if tr.isPadded then af
            else { af with eliminatedEdges := (sf.orig.id, tr.inputIdx) :: af.eliminatedEdges }
          if !callAndPadTreesDisjoint spec afPre childRoot parentRoot
              (if tr.isPadded then some sf.orig.id else none) then none
          -- 3. Input crop safety.
          else if !tr.isPadded && !unpaddedInputCropSafe ap sf sinp then none
          else if tr.isPadded && !paddedInputCropSafe fp sinp (if tr.isForward then parent else child) then none
          -- 4. External input / constant root restrictions (read-only forward aliases only!).
          else if rootNode.isInput || rootNode.isConstant then
            -- External inputs/constants may be broadcast or read-only: only unpadded forward
            -- aliases without existing children or unsafe downstream copy uses are allowed.
            if !tr.isForward || tr.isPadded || hasAliasChild af childSym ||
               isSrcOfUnsafeCopyForExtRoot spec childSym || isLoopCroppedAnywhere ap childSym ||
               hasAnyFoldOrSlide fp childSym then none
            else
              -- Emit without crop (`noCrop = true`) so broadcast dims never get emptied.
              -- External inputs may carry arbitrary broadcast/coordMap descriptors, so only
              -- `.cropOnly true` is allowed on them; constant roots allow `.transposeView _ true`
              -- when the `ConstBuffer` is non-broadcast with matching rank.
              let noCropOk := match tr.emitKind with
                | .cropOnly true =>
                  match rootNode.expr.constant with
                  | some cb => cb.dims.length ≤ rootNode.expr.dims.length
                  | none => true
                | .transposeView _ true =>
                  !rootNode.isInput &&
                  match rootNode.expr.constant with
                  | some cb => cb.dims.length == rootNode.expr.dims.length && cb.dims.all (fun d => d.stride != 0)
                  | none => false
                | _ => false
              if !noCropOk then none
              else
                some { af with
                  parentOf := (childSym, parentSym, tr) :: af.parentOf
                  eliminatedEdges := (sf.orig.id, tr.inputIdx) :: af.eliminatedEdges }
          -- 4b. External output root: every buffer in `childRoot`'s tree must have a total producer.
          else if rootNode.isOutput && !treeProducersTotalForExtOut spec af childRoot then
            none
          -- 5. Folding & sliding compatibility.
          else if hasAnyFoldOrSlide fp childSym then
            -- Conservatively forbid aliasing a buffer that Stage 3a folded or slid.
            none
          else if hasAnyFoldOrSlide fp parentRoot || hasAnyFoldOrSlide fp parentSym then
            -- Parent/root is folded or slid: only allow read-only unpadded forward alias
            -- whose consumers all stay inside every fold loop of `parent` and without growth!
            if !tr.isForward || tr.isPadded || hasAliasChild af childSym ||
               af.isAliased parentSym || isLoopCroppedAnywhere ap childSym then none
            else
              let foldLoopsOk := match fp.findBufFold? parentSym with
                | some bf =>
                  bf.foldFactors.all (fun fi? =>
                    match fi? with
                    | none => true
                    | some fi => allConsumersInLoop ap fi.loopRef childSym) &&
                  (match bf.slideInfo? with
                   | none => true
                   | some si => allConsumersInLoop ap si.loopRef childSym)
                | none => false
              let childAtParent := (fp.rawBoundsAt parent.storeAt childSym).getD child.allocBounds
              let parentOrig := (fp.rawBoundsAt parent.storeAt parentSym).getD parent.allocBounds
              let mapped := mapChildBoxToParent tr childAtParent parent.expr.dims.length
              if foldLoopsOk && proveBoxSubset mapped parentOrig then
                some { af with
                  parentOf := (childSym, parentSym, tr) :: af.parentOf
                  eliminatedEdges := (sf.orig.id, tr.inputIdx) :: af.eliminatedEdges }
              else none
          -- 6. Unfolded, non-broadcast parent (internal or external output).
          else
            -- If `child` was already grown by an inner padded copy, do not re-alias `child`
            -- onto another buffer (keeps growth strictly at tree roots).
            if af.isGrown childSym then none
            else if tr.isPadded then
              if !treeHasNoPaddedChild af parentRoot || !treeHasNoPaddedChild af childRoot then none
              else if tr.isForward then
                -- Forward padded copy (`dst` aliases `src` with optional root growth):
                -- `parent` must be an unaliased, ungrown internal root at the same `storeAt`,
                -- with no existing children (so border writes cannot collide with anything!).
                if rootNode.isOutput || af.isAliased parentSym || af.isGrown parentSym ||
                   hasAliasChild af parentSym || hasAliasChild af childSym ||
                   parent.storeAt != child.storeAt then none
                else
                  let childOrig := (fp.rawBoundsAt child.storeAt childSym).getD child.allocBounds
                  let parentOrig := (fp.rawBoundsAt parent.storeAt parentSym).getD parent.allocBounds
                  let mapped := mapChildBoxToParent tr childOrig parent.expr.dims.length
                  let fitsNoGrow := proveBoxSubset mapped parentOrig
                  if fitsNoGrow then
                    some { af with
                      parentOf := (childSym, parentSym, tr) :: af.parentOf }
                  else
                    -- Grow internal root `parent` to `boxUnion parentOrig mapped`!
                    let grown := boxUnion parentOrig mapped
                    some { af with
                      parentOf := (childSym, parentSym, tr) :: af.parentOf
                      physBounds := setBoxAssoc af.physBounds parentSym grown
                      wasGrown := parentSym :: af.wasGrown }
              else
                -- Backward padded copy (`src` aliases `dst`): no growth, `src` fits inside `dst.origBounds`.
                if af.isGrown parentSym || hasAliasChild af childSym then none
                else
                  let childAtParent := (fp.rawBoundsAt parent.storeAt childSym).getD child.allocBounds
                  let parentOrig := (fp.rawBoundsAt parent.storeAt parentSym).getD parent.allocBounds
                  let mapped := mapChildBoxToParent tr childAtParent parent.expr.dims.length
                  if proveBoxSubset mapped parentOrig then
                    some { af with
                      parentOf := (childSym, parentSym, tr) :: af.parentOf }
                  else none
            else
              -- Unpadded copy onto unfolded non-broadcast parent (internal or external output).
              -- If `parent` was grown (for a forward padded copy), only allow if `child` stays
              -- strictly inside `parent.origBounds`.
              let childAtParent := (fp.rawBoundsAt parent.storeAt childSym).getD child.allocBounds
              let parentOrig := (fp.rawBoundsAt parent.storeAt parentSym).getD parent.allocBounds
              let mapped := mapChildBoxToParent tr childAtParent parent.expr.dims.length
              if tr.isMultiInput then
                -- Multi-input (`makeConcat` / `makeStack`): backward alias only, must stay inside
                -- `parentOrig` AND `outputCrop` AND be pairwise disjoint from all sibling inputs!
                if tr.isForward || af.isGrown parentSym || hasAliasChild af childSym then none
                else if multiInputSliceSafe sf tr.inputIdx parent.expr.dims.length mapped parentOrig then
                  some { af with
                    parentOf := (childSym, parentSym, tr) :: af.parentOf
                    eliminatedEdges := (sf.orig.id, tr.inputIdx) :: af.eliminatedEdges }
                else none
              else
                -- Single-input unpadded copy (forward or backward): `child` fits in `parentOrig`.
                -- If `child` already has children (chained aliasing), require `child.storeAt == parent.storeAt`,
                -- no padded descendants, and diagonal preservation if any descendant uses `.shiftedMakeBuffer`.
                let chainOk := !hasAliasChild af childSym ||
                  (child.storeAt == parent.storeAt && treeHasNoPaddedChild af childSym)
                let subtreeDiagOk := !treeHasShiftedMakeBuffer af childSym ||
                  (!rootNode.isInput && !rootNode.isOutput && !rootNode.isConstant &&
                   af.chainIsDiagonal parentSym &&
                   match tr.emitKind with | .cropOnly _ | .shiftedMakeBuffer _ _ => true | _ => false)
                let outCropOk := tr.isForward || sinp.outputCrop.isEmpty ||
                  proveBoxSubset mapped sinp.outputCrop
                if !chainOk || !subtreeDiagOk || !outCropOk then none
                else if proveBoxSubset mapped parentOrig then
                  some { af with
                    parentOf := (childSym, parentSym, tr) :: af.parentOf
                    eliminatedEdges := (sf.orig.id, tr.inputIdx) :: af.eliminatedEdges }
                else none
  | _, _, _ => none

/-! ### Section 6: Top-Level Stage 3b Driver (`aliasCopies`) -/

structure CopyEdgeCandidate where
  sf           : SanitizedFunc
  inputIdx     : Nat
  src          : Var
  dst          : Var
  isPadded     : Bool
  isMultiInput : Bool
  maxDepth     : Nat

def collectCopyEdges (fp : FoldedPipeline) : List CopyEdgeCandidate :=
  let ap := fp.base
  ap.sanFuncs.flatMap fun sf =>
    match sf.orig.kind, sf.orig.outputs with
    | .copy _ isPadded, [o] =>
      let numInputs := if isPadded then min 1 sf.inputs.length else sf.inputs.length
      let isMulti := !isPadded && numInputs > 1
      let dstDepth := match ap.findNode? o.buffer with
        | some n => ap.spec.loops.depth n.storeAt
        | none => 0
      (List.range numInputs).filterMap fun i =>
        (sf.inputs[i]?).map fun sinp =>
          let srcDepth := match ap.findNode? sinp.orig.buffer with
            | some n => ap.spec.loops.depth n.storeAt
            | none => 0
          { sf := sf
            inputIdx := i
            src := sinp.orig.buffer
            dst := o.buffer
            isPadded := isPadded
            isMultiInput := isMulti
            maxDepth := max srcDepth dstDepth }
    | _, _ => []

def tryEdge (fp : FoldedPipeline) (af : AliasForest) (e : CopyEdgeCandidate)
    (onlyToExternal : Bool) : AliasForest × Bool :=
  let ap := fp.base
  let sRoot := af.findRoot e.src
  let dRoot := af.findRoot e.dst
  let isExt (v : Var) : Bool :=
    match ap.findNode? v with
    | some n => n.isInput || n.isOutput || n.isConstant
    | none => false
  let sExt := isExt sRoot
  let dExt := isExt dRoot
  if onlyToExternal && !sExt && !dExt then (af, false)
  else
    let tryFwd : Option AliasForest :=
      (buildForwardTransform fp af e.sf e.inputIdx).bind fun tr =>
        tryCommitAlias fp af e.sf e.dst e.src tr
    let tryBwd : Option AliasForest :=
      (buildBackwardTransform fp af e.sf e.inputIdx).bind fun tr =>
        tryCommitAlias fp af e.sf e.src e.dst tr
    let res? : Option AliasForest :=
      if onlyToExternal then
        if sExt then tryFwd.orElse (fun _ => if dExt then tryBwd else none)
        else if dExt then tryBwd
        else none
      else if e.isMultiInput then
        tryBwd
      else
        let preferBwd := (dExt && !sExt) || e.isPadded
        if preferBwd then tryBwd.orElse (fun _ => tryFwd)
        else tryFwd.orElse (fun _ => tryBwd)
    match res? with
    | some af' => (af', true)
    | none => (af, false)

def runEdgesPass (fp : FoldedPipeline) (edges : List CopyEdgeCandidate)
    (onlyToExternal : Bool) (af : AliasForest) : AliasForest × Bool :=
  edges.foldl (fun (cur, chg) e =>
    let (cur', ok) := tryEdge fp cur e onlyToExternal
    (cur', chg || ok)) (af, false)

def runEdgesFixpoint (fp : FoldedPipeline) (edges : List CopyEdgeCandidate)
    (onlyToExternal : Bool) : Nat → AliasForest → AliasForest
  | 0, af => af
  | fuel + 1, af =>
    let (af', changed) := runEdgesPass fp edges onlyToExternal af
    if changed then runEdgesFixpoint fp edges onlyToExternal fuel af' else af'

/-- Assign fresh `.shared` symbols for every `wasGrown` buffer and fresh intermediate view
    symbols for every `.sliceView` / `.transposeView` child that crops. -/
def assignAliasFreshSyms (af : AliasForest) (startId : Nat) : AliasForest × Nat :=
  let (shSyms, nxt1) := af.wasGrown.foldl (fun (acc, nxt) v =>
    (acc ++ [(v, ⟨nxt⟩)], nxt + 1)) ([], startId)
  let (vtSyms, nxt2) := af.parentOf.foldl (fun (acc, nxt) (child, _, tr) =>
    match tr.emitKind with
    | .sliceView _ => (acc ++ [(child, ⟨nxt⟩)], nxt + 1)
    | .transposeView _ false => (acc ++ [(child, ⟨nxt⟩)], nxt + 1)
    | _ => (acc, nxt)) ([], nxt1)
  ({ af with sharedSyms := shSyms, viewTmpSyms := vtSyms }, nxt2)

/-- Top-level Stage 3b entry point (`alias_copies_dag`). -/
def aliasCopies (fp : FoldedPipeline) : Except BuildError AliasedPipeline :=
  if fp.base.spec.options.noAliasBuffers then
    .ok { folded := fp, forest := AliasForest.empty, nextVarId := fp.nextVarId }
  else
    let edges := collectCopyEdges fp
    let maxDepth := edges.foldl (fun acc e => max acc e.maxDepth) 0
    let depths := (List.range (maxDepth + 1)).reverse
    let fuel := edges.length + 1
    let af0 := depths.foldl (fun af depth =>
      let dUnpad := edges.filter (fun e => e.maxDepth == depth && !e.isPadded)
      let dPad := edges.filter (fun e => e.maxDepth == depth && e.isPadded)
      let af1 := runEdgesFixpoint fp dUnpad true fuel af
      let af2 := runEdgesFixpoint fp dUnpad false fuel af1
      (runEdgesPass fp dPad false af2).1) AliasForest.empty
    let (afFin, nxtFin) := assignAliasFreshSyms af0 fp.nextVarId
    .ok { folded := fp, forest := afFin, nextVarId := nxtFin }

/-! ### Section 7: Stage 3b Invariants (`AliasedValid`) & Verification -/

/-- Topological sort of `nodes` at scope `r` by increasing `aliasDepth` so every parent
    is declared strictly outside (before) its same-scope alias children. -/
def sortNodesByAliasDepth (af : AliasForest) (nodes : List BufferNode) : List BufferNode :=
  nodes.mergeSort (fun a b => af.aliasDepth a.sym ≤ af.aliasDepth b.sym)

/-- Every alias edge `(child, parent, tr)` in `af` satisfies all structural, scope, bounds,
    and semantic safety invariants needed by `Emit` and `Soundness`. -/
def AliasEdgeValid (spec : PipelineSpec) (fp : FoldedPipeline) (af : AliasForest)
    (childSym parentSym : Var) (tr : AliasTransform) : Prop :=
  ∃ child parent sf sinp o,
    fp.base.findNode? childSym = some child ∧
    fp.base.findNode? parentSym = some parent ∧
    fp.base.findSanFunc? tr.copyFunc = some sf ∧
    sf.orig.outputs = [o] ∧
    sf.inputs[tr.inputIdx]? = some sinp ∧
    (∃ copyOp, sf.orig.kind = .copy copyOp tr.isPadded) ∧
    (tr.isForward = true → sinp.orig.buffer = parentSym ∧ o.buffer = childSym ∧
      tr.isMultiInput = false ∧
      sinp.outputSlice.all Option.isNone = true ∧
      sinp.outputCrop.all isUnconstrainedInterval = true) ∧
    (tr.isForward = false → sinp.orig.buffer = childSym ∧ o.buffer = parentSym ∧
      ((∀ slices, tr.emitKind ≠ .sliceView slices) → sinp.outputSlice.all Option.isNone = true) ∧
      tr.outputSlice = sinp.outputSlice) ∧
    (tr.isPadded = false → tr.isMultiInput = decide (sf.inputs.length > 1) ∧
      (tr.copyFunc, tr.inputIdx) ∈ af.eliminatedEdges) ∧
    -- `child` is a produced internal buffer; `parent.storeAt` dominates `child.storeAt`.
    child.isInput = false ∧ child.isOutput = false ∧ child.isConstant = false ∧
    (spec.findProducer? childSym).isSome = true ∧
    spec.loops.Ancestor parent.storeAt child.storeAt ∧
    exprBeq child.elemSize parent.elemSize = true ∧
    -- `tr` fields are well-sized and `offsets` / `outputSlice` are `ExprSafe`.
    tr.permutation.length = child.expr.dims.length ∧
    tr.offsets.length = child.expr.dims.length ∧
    tr.inheritFold.length = child.expr.dims.length ∧
    (∀ off ∈ tr.offsets, ExprSafe (OkVarAtScope spec fp.base.resolved fp.base.sanitizer 0) off) ∧
    (∀ s? ∈ tr.outputSlice, ∀ e, s? = some e →
      ExprSafe (OkVarAtScope spec fp.base.resolved fp.base.sanitizer 0) e) ∧
    -- Emit-kind exact invariants.
    (match tr.emitKind with
     | .cropOnly noCrop =>
       child.expr.dims.length = parent.expr.dims.length ∧
       isIdentityPerm child.expr.dims.length tr.permutation = true ∧
       tr.offsets.all isConstZero = true ∧
       (noCrop = true → tr.isForward = true ∧ tr.isPadded = false ∧
         isSrcOfUnsafeCopyForExtRoot spec childSym = false ∧ isLoopCroppedAnywhere fp.base childSym = false)
     | .sliceView slices =>
       tr.isForward = false ∧ tr.isPadded = false ∧
       slices = sinp.outputSlice ∧
       slices.length ≤ parent.expr.dims.length ∧
       child.expr.dims.length + slices.countP Option.isSome = parent.expr.dims.length ∧
       tr.offsets.all isConstZero = true ∧
       (∀ d < child.expr.dims.length, tr.permutation[d]? = some (some (unslicedDim slices d)))
     | .transposeView perm noCrop =>
       tr.isPadded = false ∧
       perm = tr.permutation ∧
       child.expr.dims.length = parent.expr.dims.length ∧
       isBijectivePerm child.expr.dims.length perm = true ∧
       tr.offsets.all isConstZero = true ∧
       (noCrop = true → tr.isForward = true ∧
         isSrcOfUnsafeCopyForExtRoot spec childSym = false ∧ isLoopCroppedAnywhere fp.base childSym = false)
     | .shiftedMakeBuffer offs inh =>
       offs = tr.offsets ∧ inh = tr.inheritFold ∧
       child.expr.dims.length = parent.expr.dims.length ∧
       isIdentityPerm child.expr.dims.length tr.permutation = true ∧
       (∃ rn, fp.base.findNode? (af.findRoot parentSym) = some rn ∧
         rn.isInput = false ∧ rn.isOutput = false ∧ rn.isConstant = false) ∧
       af.chainIsDiagonal parentSym = true ∧
       (∀ d < child.expr.dims.length,
         (inh.getD d false = true ↔ (fp.dimFoldAt parentSym d).isSome = true) ∧
         (inh.getD d false = true → isConstZero (offs.getD d (.const 0)) = true))) ∧
    -- Exact coordinate equation linking `sinp.bounds` to `evalEdgeMap`.
    (∀ (fnEnv : PureExprEnv) (ρ : Env) (offVals : List Int) (sliceVals : List (Option Int)),
      tr.offsets.mapM (evalPureInt fnEnv ρ) = Except.ok offVals →
      (tr.outputSlice.mapM (fun s? => match s? with
        | none => (Except.ok none : Except EvalError (Option Int))
        | some e => (evalPureInt fnEnv ρ e).map some)) = Except.ok sliceVals →
      if tr.isForward then
        ∀ (c : Coord),
          sinp.bounds.mapM (fun iv => match iv.min with
            | some e => evalPureInt fnEnv (bindOutputCoords ρ o.dims c) e
            | none => Except.error .outOfBounds) =
            Except.ok (evalEdgeMap tr parent.expr.dims.length offVals sliceVals c)
      else
        (∀ (c : Coord),
          let cP := evalEdgeMap tr parent.expr.dims.length offVals sliceVals c
          sinp.bounds.mapM (fun iv => match iv.min with
            | some e => evalPureInt fnEnv (bindOutputCoords ρ o.dims (dropSlicedCoords sinp.outputSlice cP)) e
            | none => Except.error .outOfBounds) =
            Except.ok ((List.range child.expr.dims.length).map fun d => c.getD d 0)) ∧
        (∀ (cP cSrc : Coord),
          (∀ d v, sliceVals[d]? = some (some v) → cP.getD d 0 = v) →
          sinp.bounds.mapM (fun iv => match iv.min with
            | some e => evalPureInt fnEnv (bindOutputCoords ρ o.dims (dropSlicedCoords sinp.outputSlice cP)) e
            | none => Except.error .outOfBounds) = Except.ok cSrc →
          evalEdgeMap tr parent.expr.dims.length offVals sliceVals cSrc =
            (List.range parent.expr.dims.length).map fun d => cP.getD d 0)) ∧
    -- Bounds fit, crop safety, multi-input disjointness, and folding/padding safety.
    (tr.isPadded = false → unpaddedInputCropSafe fp.base sf sinp = true) ∧
    (tr.isPadded = true →
      hasAnyFoldOrSlide fp (af.findRoot parentSym) = false ∧
      hasAnyFoldOrSlide fp parentSym = false ∧
      paddedInputCropSafe fp sinp (if tr.isForward then parent else child) = true ∧
      (tr.isForward = true →
        parent.storeAt = child.storeAt ∧
        af.parentOf? parentSym = none ∧
        parent.isInput = false ∧ parent.isOutput = false ∧ parent.isConstant = false ∧
        ∀ c' p' tr', (c', p', tr') ∈ af.parentOf → p' = childSym → False)) ∧
    (hasAnyFoldOrSlide fp childSym = false) ∧
    (af.isGrown childSym = false) ∧
    (∀ rn, fp.base.findNode? (af.findRoot parentSym) = some rn →
      (rn.isInput = true ∨ rn.isConstant = true) →
      tr.isForward = true ∧ tr.isPadded = false ∧
      isSrcOfUnsafeCopyForExtRoot spec childSym = false ∧
      isLoopCroppedAnywhere fp.base childSym = false ∧
      (match tr.emitKind with
       | .cropOnly true =>
         ∀ cb, rn.expr.constant = some cb → cb.dims.length ≤ rn.expr.dims.length
       | .transposeView _ true =>
         rn.isInput = false ∧
         ∃ cb, rn.expr.constant = some cb ∧ cb.dims.length = rn.expr.dims.length ∧
           ∀ d ∈ cb.dims, d.stride ≠ 0
       | _ => False)) ∧
    (∀ rn, fp.base.findNode? (af.findRoot parentSym) = some rn →
      rn.isInput = false → rn.isConstant = false →
      (match tr.emitKind with
       | .cropOnly nc => nc = false
       | .transposeView _ nc => nc = false
       | _ => True) ∧
      (hasAnyFold fp (af.findRoot parentSym) = true →
        ∃ offs inh, tr.emitKind = .shiftedMakeBuffer offs inh) ∧
      (hasAnyFoldOrSlide fp (af.findRoot parentSym) = true ∨ hasAnyFoldOrSlide fp parentSym = true →
        tr.isForward = true ∧ tr.isPadded = false ∧ af.parentOf? parentSym = none ∧
        isLoopCroppedAnywhere fp.base childSym = false ∧
        (∀ d fi, fp.dimFoldAt parentSym d = some fi → allConsumersInLoop fp.base fi.loopRef childSym = true) ∧
        (∀ si, fp.slideInfoOf parentSym = some si → allConsumersInLoop fp.base si.loopRef childSym = true)) ∧
      (∀ childAtPar parentOrig,
        fp.rawBoundsAt parent.storeAt childSym = some childAtPar →
        fp.rawBoundsAt parent.storeAt parentSym = some parentOrig →
        let mapped := mapChildBoxToParent tr childAtPar parent.expr.dims.length
        (tr.isMultiInput = true →
          tr.isForward = false ∧ tr.isPadded = false ∧
          multiInputSliceSafe sf tr.inputIdx parent.expr.dims.length mapped parentOrig = true) ∧
        (tr.isForward = false → tr.isPadded = false → sinp.outputCrop.isEmpty = false →
          proveBoxSubset mapped sinp.outputCrop = true) ∧
        ((¬ (tr.isForward = true ∧ tr.isPadded = true ∧ parentSym ∈ af.wasGrown)) →
          proveBoxSubset mapped parentOrig = true) ∧
        (∀ pPhys,
          (match af.physBoundsOf? parentSym with | some bx => bx | none => parentOrig) = pPhys →
          ∀ fnEnv env, BoxEvalCovers fnEnv env mapped pPhys)))

/-- Acyclicity & well-formedness invariant bundle for Stage 3b (`aliasCopies`). -/
structure AliasedValid (spec : PipelineSpec) (al : AliasedPipeline) : Prop where
  folded_valid : FoldedValid spec al.folded
  nextVarId_ge : al.folded.nextVarId ≤ al.nextVarId
  /-- Each child appears at most once in `parentOf`. -/
  parentOf_nodup : (al.forest.parentOf.map Prod.fst).Nodup
  /-- Strict acyclicity: every edge strictly increases `aliasDepth` (`depth parent < depth child`)
      and `findRoot` reaches a root (`parentOf? root = none`). -/
  acyclic : ∀ child parent tr, (child, parent, tr) ∈ al.forest.parentOf →
    al.forest.aliasDepth parent < al.forest.aliasDepth child ∧
    al.forest.findRoot child = al.forest.findRoot parent
  root_unaliased : ∀ v, al.forest.parentOf? (al.forest.findRoot v) = none
  /-- Fresh `.shared` and intermediate view symbols are distinct and strictly in `[folded.nextVarId, al.nextVarId)`. -/
  fresh_syms_nodup : (al.forest.sharedSyms.map Prod.snd ++ al.forest.viewTmpSyms.map Prod.snd).Nodup
  fresh_syms_range : ∀ v ∈ al.forest.sharedSyms.map Prod.snd ++ al.forest.viewTmpSyms.map Prod.snd,
    al.folded.nextVarId ≤ v.id ∧ v.id < al.nextVarId
  sharedSyms_complete : ∀ v, v ∈ al.forest.wasGrown ↔ (al.forest.sharedSym? v).isSome = true
  viewTmpSyms_complete : ∀ child parent tr, (child, parent, tr) ∈ al.forest.parentOf →
    (match tr.emitKind with | .sliceView _ | .transposeView _ false => True | _ => False) →
    (al.forest.viewTmpSym? child).isSome = true
  /-- Grown buffers are unaliased, unfolded internal roots whose `physBounds` are `BoxSafe`,
      bounded, matching rank, and cover `origBounds`. -/
  grown_valid : ∀ v ∈ al.forest.wasGrown,
    ∃ n pBox origBox,
      al.ap.findNode? v = some n ∧
      n.isInput = false ∧ n.isOutput = false ∧ n.isConstant = false ∧
      al.forest.parentOf? v = none ∧
      hasAnyFoldOrSlide al.folded v = false ∧
      al.forest.physBoundsOf? v = some pBox ∧
      al.folded.rawBoundsAt n.storeAt v = some origBox ∧
      pBox.length = n.expr.dims.length ∧
      BoxSafe (OkVarAtFoldScope al.folded n.storeAt) pBox ∧
      isBoundedBox pBox = true ∧
      (∀ fnEnv env, BoxEvalSub fnEnv env origBox pBox)
  /-- Global call & padded-copy tree disjointness (preserves `ValidCallArgs`!). -/
  trees_call_pad_disjoint :
    ∀ f ∈ spec.funcs,
      match f.kind with
      | .call _ _ _ =>
        (∀ (j1 j2 : Nat) (o1 o2 : FuncOutput), j1 ≠ j2 → f.outputs[j1]? = some o1 → f.outputs[j2]? = some o2 →
          al.forest.findRoot o1.buffer ≠ al.forest.findRoot o2.buffer) ∧
        (∀ inp ∈ f.inputs, ∀ o ∈ f.outputs,
          al.forest.findRoot inp.buffer ≠ al.forest.findRoot o.buffer)
      | .copy _ true =>
        ∀ srcInp padInp o, f.inputs = [srcInp, padInp] → f.outputs = [o] →
          al.forest.findRoot padInp.buffer ≠ al.forest.findRoot o.buffer ∧
          (al.forest.findRoot srcInp.buffer ≠ al.forest.findRoot o.buffer ∨
            ∃ c p tr, (c, p, tr) ∈ al.forest.parentOf ∧ tr.copyFunc = f.id ∧ tr.isPadded = true)
      | .copy _ false =>
        ∀ o, f.outputs = [o] →
          ∀ i inp, f.inputs[i]? = some inp →
            al.forest.isEliminatedEdge f.id i = false →
            al.forest.findRoot inp.buffer ≠ al.forest.findRoot o.buffer
  /-- Every eliminated edge corresponds to a committed unpadded alias edge in `parentOf`. -/
  eliminated_valid : ∀ fid idx, (fid, idx) ∈ al.forest.eliminatedEdges →
    ∃ child parent tr, (child, parent, tr) ∈ al.forest.parentOf ∧
      tr.copyFunc = fid ∧ tr.inputIdx = idx ∧ tr.isPadded = false
  /-- At most one padded alias edge exists in any single alias tree. -/
  tree_at_most_one_padded :
    ∀ c1 p1 tr1 c2 p2 tr2,
      (c1, p1, tr1) ∈ al.forest.parentOf → (c2, p2, tr2) ∈ al.forest.parentOf →
      al.forest.findRoot p1 = al.forest.findRoot p2 →
      tr1.isPadded = true → tr2.isPadded = true → c1 = c2
  /-- No internal buffer produced by an unpadded copy is aliased into an external-output tree. -/
  extOut_tree_producers_total :
    ∀ b ∈ spec.buffers, b.sym ∉ spec.outputs →
      al.forest.findRoot b.sym ∈ spec.outputs →
      ∀ f, spec.findProducer? b.sym = some f → ∀ copyOp, f.kind ≠ .copy copyOp false
  /-- Every alias edge in `parentOf` satisfies `AliasEdgeValid`. -/
  edges_valid : ∀ child parent tr, (child, parent, tr) ∈ al.forest.parentOf →
    AliasEdgeValid spec al.folded al.forest child parent tr
  /-- Completeness helper: every alias edge's offsets evaluate cleanly whenever `evalFuncInputBounds`
      succeeds on its copy edge. -/
  edges_offsets_eval_ok :
    ∀ child parent tr, (child, parent, tr) ∈ al.forest.parentOf →
      ∀ sf sinp o, al.ap.findSanFunc? tr.copyFunc = some sf →
        sf.orig.outputs = [o] → sf.inputs[tr.inputIdx]? = some sinp →
        ∀ (fnEnv : PureExprEnv) (ρ : Env) (outBox : Box) (inOptBox : List (Option Int × Option Int)),
          (∀ ob, spec.findBuffer? o.buffer = some ob → outBox.length = ob.dims.length) →
          evalFuncInputBounds fnEnv ρ sf.toFunc sinp.toFuncInput [outBox] = .ok inOptBox →
          ∃ offVals, tr.offsets.mapM (evalPureInt fnEnv ρ) = .ok offVals
  /-- Completeness helper: every grown root's `physBounds` evaluates cleanly whenever its original
      bounds, its forward-padded child's bounds, and the child edge's offsets evaluate cleanly. -/
  grown_eval_ok :
    ∀ v ∈ al.forest.wasGrown,
      ∃ n pBox origBox cSym tr cBox,
        al.ap.findNode? v = some n ∧
        al.forest.physBoundsOf? v = some pBox ∧
        al.folded.rawBoundsAt n.storeAt v = some origBox ∧
        (cSym, v, tr) ∈ al.forest.parentOf ∧
        al.folded.rawBoundsAt n.storeAt cSym = some cBox ∧
        ∀ fnEnv env eOrig eChild offVals,
          evalPureBox fnEnv env origBox = .ok eOrig →
          evalPureBox fnEnv env cBox = .ok eChild →
          tr.offsets.mapM (evalPureInt fnEnv env) = .ok offVals →
          ∃ ePBox, evalPureBox fnEnv env pBox = .ok ePBox
  /-- Every forward alias edge has empty `outputSlice`. -/
  forward_outputSlice_nil : ∀ c p tr, (c, p, tr) ∈ al.forest.parentOf → tr.isForward = true → tr.outputSlice = []
  /-- Only grown buffers have `physBoundsOf?` set. -/
  physBounds_only_grown : ∀ v, (al.forest.physBoundsOf? v).isSome = true → v ∈ al.forest.wasGrown

/-! ### Section 8: Acyclicity, Transform Analysis & `aliasCopies_valid` Proofs -/

theorem proveBoxSubset_boxEvalCovers_any {fnEnv : PureExprEnv} {ρ : Env}
    {boxA boxB : BoxExpr}
    (hSA : BoxSafe (fun _ => True) boxA) (hSB : BoxSafe (fun _ => True) boxB)
    (hP : proveBoxSubset boxA boxB = true) :
    BoxEvalCovers fnEnv ρ boxA boxB := by
  intro eA eB hA hB c hcA d loB? hiB? hdB
  have hLenA := (evalPureBox_getElem?_ok hA).1
  have hLenB := (evalPureBox_getElem?_ok hB).1
  have hdLtB : d < boxB.length := by have := (List.getElem?_eq_some_iff.mp hdB).1; omega
  obtain ⟨oiB, hGetEB, hEvB⟩ := (evalPureBox_getElem?_ok hB).2 d boxB[d] (List.getElem?_eq_getElem hdLtB)
  rw [hdB, Option.some.injEq] at hGetEB; subst hGetEB
  unfold proveBoxSubset at hP
  rw [List.all_eq_true] at hP
  have hMem : (boxB[d], d) ∈ boxB.zipIdx := by
    rw [List.mem_iff_getElem]
    exact ⟨d, by simp [hdLtB], by simp [List.getElem_zipIdx]⟩
  have hSubD := hP (boxB[d], d) hMem
  cases hGA : boxA[d]? with
  | none =>
    simp only [hGA, Bool.and_eq_true, Option.isNone_iff_eq_none] at hSubD
    have hIvB := (evalPureInterval_iff fnEnv ρ boxB[d] loB? hiB?).mp hEvB
    rw [hSubD.1] at hIvB; rw [hSubD.2] at hIvB
    cases loB? with
    | some _ => simp [OptEndpointEval] at hIvB
    | none =>
      cases hiB? with
      | some _ => simp [OptEndpointEval] at hIvB
      | none => exact ⟨(fun _ h => by cases h), (fun _ h => by cases h)⟩
  | some ivA =>
    simp only [hGA] at hSubD
    obtain ⟨oiA, hGetEA, hEvA⟩ := (evalPureBox_getElem?_ok hA).2 d ivA hGA
    have hOptSub := proveIntervalSubset_sound (hSA ivA (List.mem_of_getElem? hGA))
      (hSB _ (List.mem_of_getElem? (List.getElem?_eq_getElem hdLtB))) hSubD hEvA hEvB
    have hcD := hcA d oiA.1 oiA.2 hGetEA
    rcases hOptSub with ⟨loA, hiA, h1, h2, hlt⟩ | ⟨hLo, hHi⟩
    · have := le_trans (hcD.1 loA h1) (hcD.2 hiA h2); omega
    · exact ⟨fun loB hloB => let ⟨loA, hloA, hle⟩ := hLo loB hloB; le_trans hle (hcD.1 loA hloA),
             fun hiB hhiB => let ⟨hiA, hhiA, hle⟩ := hHi hiB hhiB; le_trans (hcD.2 hiA hhiA) hle⟩

theorem proveBoxSubset_boxEvalCovers {fnEnv : PureExprEnv} {ρ : Env}
    {boxA boxB : BoxExpr}
    (hSA : BoxSafe (fun _ => True) boxA) (hSB : BoxSafe (fun _ => True) boxB)
    (hLen : boxB.length ≤ boxA.length)
    (hP : proveBoxSubset boxA boxB = true) :
    BoxEvalCovers fnEnv ρ boxA boxB := by
  intro eA eB hA hB c hcA
  refine proveBoxSubset_sound hSA hSB hP hA hB hLen ?_ c hcA
  intro d lo hi hd
  have h1 := hcA d (some lo) (some hi) hd
  exact le_trans (h1.1 lo rfl) (h1.2 hi rfl)

theorem boxUnion_boxEvalCovers_left {fnEnv : PureExprEnv} {ρ : Env}
    {a b : BoxExpr} (hLen : a.length = b.length)
    (haB : isBoundedBox a = true) (hbB : isBoundedBox b = true)
    (haS : BoxSafe (fun _ => True) a) (hbS : BoxSafe (fun _ => True) b) :
    BoxEvalCovers fnEnv ρ a (boxUnion a b) := by
  intro ea eu ha hu c hc
  obtain ⟨va, _, hva, _, hL, _⟩ := evalPureBox_boxUnion_inv hLen haB hbB haS hbS hu
  rw [ha, Except.ok.injEq] at hva; subst hva
  exact hL c hc

theorem boxUnion_boxEvalCovers_right {fnEnv : PureExprEnv} {ρ : Env}
    {a b : BoxExpr} (hLen : a.length = b.length)
    (haB : isBoundedBox a = true) (hbB : isBoundedBox b = true)
    (haS : BoxSafe (fun _ => True) a) (hbS : BoxSafe (fun _ => True) b) :
    BoxEvalCovers fnEnv ρ b (boxUnion a b) := by
  intro eb eu hb hu c hc
  obtain ⟨_, vb, _, hvb, _, hR⟩ := evalPureBox_boxUnion_inv hLen haB hbB haS hbS hu
  rw [hb, Except.ok.injEq] at hvb; subst hvb
  exact hR c hc

/-! #### Forest Graph & Acyclicity Lemmas -/

/-- Well-founded acyclicity witness for an `AliasForest`. -/
def ForestAcyclic (af : AliasForest) : Prop :=
  (af.parentOf.map Prod.fst).Nodup ∧
  ∃ rank : Var → Nat, ∀ c p tr, (c, p, tr) ∈ af.parentOf → rank p < rank c

theorem parentOf?_eq_some_iff {af : AliasForest} (hNd : (af.parentOf.map Prod.fst).Nodup)
    {c p : Var} {tr : AliasTransform} :
    af.parentOf? c = some (p, tr) ↔ (c, p, tr) ∈ af.parentOf := by
  unfold AliasForest.parentOf?
  rw [Option.map_eq_some_iff]
  constructor
  · rintro ⟨⟨c', p', tr'⟩, hFind, hEq⟩
    simp only [Prod.mk.injEq] at hEq
    rcases hEq with ⟨rfl, rfl⟩
    have hMem := List.mem_of_find?_eq_some hFind
    have hBeq := List.find?_some hFind
    simp only [beq_iff_eq] at hBeq; subst c'; exact hMem
  · intro hMem
    refine ⟨(c, p, tr), ?_, rfl⟩
    suffices ∀ (xs : List (Var × Var × AliasTransform)),
        (xs.map Prod.fst).Nodup → (c, p, tr) ∈ xs →
        xs.find? (fun x => x.1 == c) = some (c, p, tr) from
      this af.parentOf hNd hMem
    intro xs; induction xs with
    | nil => intro _ hm; simp at hm
    | cons hd rest ih =>
      intro hnd hm
      simp only [List.map_cons, List.nodup_cons] at hnd
      rcases List.mem_cons.mp hm with rfl | hR
      · simp
      · have hne : hd.1 ≠ c := fun heq => hnd.1 (heq ▸ List.mem_map.mpr ⟨(c, p, tr), hR, rfl⟩)
        simp [beq_false_of_ne hne, ih hnd.2 hR]

theorem parentOf?_eq_none_iff {af : AliasForest} {c : Var} :
    af.parentOf? c = none ↔ ∀ p tr, (c, p, tr) ∉ af.parentOf := by
  unfold AliasForest.parentOf?
  rw [Option.map_eq_none_iff, List.find?_eq_none]
  constructor
  · intro h p tr hMem
    have := h (c, p, tr) hMem; simp at this
  · intro h x hMem
    rcases x with ⟨c', p, tr⟩
    simp only [beq_iff_eq]
    intro hEq; subst hEq
    exact h p tr hMem

theorem forest_path_bound {af : AliasForest} (hA : ForestAcyclic af) :
    ∀ (k : Nat) (v : Var), af.parentOf.length < k →
      ∃ n ≤ af.parentOf.length,
        af.findRootFuel k v = af.findRootFuel n v ∧
        af.parentOf? (af.findRootFuel n v) = none ∧
        af.aliasDepthFuel k v = af.aliasDepthFuel n v ∧
        af.aliasDepthFuel n v ≤ n := by
  rcases hA with ⟨hNd, rank, hRank⟩
  -- Every chain of distinct nodes with edges in `af.parentOf` has length ≤ `af.parentOf.length`.
  have hChain : ∀ (n : Nat) (v : Var) (seen : List Var),
      seen.Nodup →
      (∀ u ∈ seen, rank v < rank u) →
      (∀ u ∈ seen, u ∈ af.parentOf.map Prod.fst) →
      n + seen.length > af.parentOf.length →
      ∃ m ≤ af.parentOf.length - seen.length,
        af.findRootFuel n v = af.findRootFuel m v ∧
        af.parentOf? (af.findRootFuel m v) = none ∧
        af.aliasDepthFuel n v = af.aliasDepthFuel m v ∧
        af.aliasDepthFuel m v ≤ m := by
    intro n
    induction n with
    | zero =>
      intro v seen hSeenNd _ hSub hGt
      have hLe : seen.length ≤ (af.parentOf.map Prod.fst).length := by
        have hCard : seen.length ≤ (af.parentOf.map Prod.fst).length := by
          have : ∀ (l₁ l₂ : List Var), l₁.Nodup → (∀ x ∈ l₁, x ∈ l₂) → l₁.length ≤ l₂.length := by
            intro l₁; induction l₁ with
            | nil => intros; simp
            | cons a r ihr =>
              intro l₂ hnd hsub
              simp only [List.nodup_cons] at hnd
              have haMem : a ∈ l₂ := hsub a List.mem_cons_self
              have hErase : ∀ x ∈ r, x ∈ l₂.erase a := fun x hx =>
                (List.mem_erase_of_ne (fun hEq => by subst hEq; exact hnd.1 hx)).mpr (hsub x (List.mem_cons_of_mem _ hx))
              have h1 := ihr (l₂.erase a) hnd.2 hErase
              have hLenE := List.length_erase_of_mem haMem
              have hPos : 0 < l₂.length := List.length_pos_of_mem haMem
              simp only [List.length_cons]; omega
          exact this seen (af.parentOf.map Prod.fst) hSeenNd hSub
        exact hCard
      simp only [List.length_map] at hLe; omega
    | succ n' ih =>
      intro v seen hSeenNd hRkSeen hSub hGt
      cases hP : af.parentOf? v with
      | none =>
        refine ⟨0, Nat.zero_le _, ?_, ?_, ?_, Nat.le_refl 0⟩
        · simp [AliasForest.findRootFuel, hP]
        · simpa [AliasForest.findRootFuel] using hP
        · simp [AliasForest.aliasDepthFuel, hP]
      | some pr =>
        rcases pr with ⟨p, tr⟩
        have hMem := (parentOf?_eq_some_iff hNd).mp hP
        have hRkP : rank p < rank v := hRank v p tr hMem
        have hvNotSeen : v ∉ seen := fun hm => by have := hRkSeen v hm; omega
        have hvInDom : v ∈ af.parentOf.map Prod.fst := List.mem_map.mpr ⟨(v, p, tr), hMem, rfl⟩
        have hSeenNd' : (v :: seen).Nodup := List.nodup_cons.mpr ⟨hvNotSeen, hSeenNd⟩
        have hRk' : ∀ u ∈ v :: seen, rank p < rank u := fun u hu => by
          rcases List.mem_cons.mp hu with rfl | huR
          · exact hRkP
          · exact Nat.lt_trans hRkP (hRkSeen u huR)
        have hSub' : ∀ u ∈ v :: seen, u ∈ af.parentOf.map Prod.fst := fun u hu => by
          rcases List.mem_cons.mp hu with rfl | huR
          · exact hvInDom
          · exact hSub u huR
        have hGt' : n' + (v :: seen).length > af.parentOf.length := by simp only [List.length_cons]; omega
        obtain ⟨m, hmLe, hR, hRN, hD, hDLe⟩ := ih p (v :: seen) hSeenNd' hRk' hSub' hGt'
        have hm1Le : m + 1 ≤ af.parentOf.length - seen.length := by
          have hLenLe : (v :: seen).length ≤ af.parentOf.length := by
            have : ∀ (l₁ l₂ : List Var), l₁.Nodup → (∀ x ∈ l₁, x ∈ l₂) → l₁.length ≤ l₂.length := by
              intro l₁; induction l₁ with
              | nil => intros; simp
              | cons a r ihr =>
                intro l₂ hnd hsub
                simp only [List.nodup_cons] at hnd
                have haMem : a ∈ l₂ := hsub a List.mem_cons_self
                have h1 := ihr (l₂.erase a) hnd.2 (fun x hx =>
                  (List.mem_erase_of_ne (fun hEq => by subst hEq; exact hnd.1 hx)).mpr (hsub x (List.mem_cons_of_mem _ hx)))
                have hLenE := List.length_erase_of_mem haMem
                have hPos : 0 < l₂.length := List.length_pos_of_mem haMem
                simp only [List.length_cons]; omega
            simpa [List.length_map] using this (v :: seen) (af.parentOf.map Prod.fst) hSeenNd' hSub'
          simp only [List.length_cons] at hmLe hLenLe; omega
        refine ⟨m + 1, hm1Le, ?_, ?_, ?_, ?_⟩
        · simp [AliasForest.findRootFuel, hP, hR]
        · simpa [AliasForest.findRootFuel, hP] using hRN
        · simp [AliasForest.aliasDepthFuel, hP, hD]
        · simp [AliasForest.aliasDepthFuel, hP]; omega
  intro k v hk
  simpa using hChain k v [] List.nodup_nil (by simp) (by simp) (by simpa using hk)

theorem findRootFuel_stable {af : AliasForest} :
    ∀ {m k : Nat} {v : Var},
      af.parentOf? (af.findRootFuel m v) = none →
      m ≤ k →
      af.findRootFuel k v = af.findRootFuel m v ∧
      af.aliasDepthFuel k v = af.aliasDepthFuel m v
  | 0, k, v, hNone, _ => by
    simp only [AliasForest.findRootFuel] at hNone
    cases k with
    | zero => exact ⟨rfl, rfl⟩
    | succ k' => simp [AliasForest.findRootFuel, AliasForest.aliasDepthFuel, hNone]
  | m + 1, k, v, hNone, hle => by
    cases k with
    | zero => omega
    | succ k' =>
      cases hP : af.parentOf? v with
      | none => simp [AliasForest.findRootFuel, AliasForest.aliasDepthFuel, hP]
      | some pr =>
        rcases pr with ⟨p, tr⟩
        simp only [AliasForest.findRootFuel, hP] at hNone
        obtain ⟨hR, hD⟩ := findRootFuel_stable hNone (Nat.le_of_succ_le_succ hle)
        simp [AliasForest.findRootFuel, AliasForest.aliasDepthFuel, hP, hR, hD]

theorem forestAcyclic_props {af : AliasForest} (hA : ForestAcyclic af) :
    (∀ v, af.parentOf? (af.findRoot v) = none) ∧
    (∀ c p tr, (c, p, tr) ∈ af.parentOf →
      af.findRoot c = af.findRoot p ∧ af.aliasDepth p < af.aliasDepth c) ∧
    (∀ k v, af.parentOf.length < k →
      af.findRootFuel k v = af.findRoot v ∧ af.aliasDepthFuel k v = af.aliasDepth v) := by
  have hStab : ∀ k v, af.parentOf.length < k →
      af.findRootFuel k v = af.findRoot v ∧ af.aliasDepthFuel k v = af.aliasDepth v := by
    intro k v hk
    obtain ⟨m, hmLe, hR1, hNone, hD1, _⟩ := forest_path_bound hA k v hk
    have h2 := findRootFuel_stable hNone (Nat.le_trans hmLe (Nat.le_succ _))
    exact ⟨hR1.trans h2.1.symm, hD1.trans h2.2.symm⟩
  have hNoneAll : ∀ v, af.parentOf? (af.findRoot v) = none := by
    intro v
    obtain ⟨m, hmLe, hR1, hNone, _, _⟩ := forest_path_bound hA (af.parentOf.length + 1) v (Nat.lt_succ_self _)
    unfold AliasForest.findRoot; rw [hR1]; exact hNone
  refine ⟨hNoneAll, ?_, hStab⟩
  intro c p tr hMem
  have hP := (parentOf?_eq_some_iff hA.1).mpr hMem
  have h2 := hStab (af.parentOf.length + 2) c (by omega)
  have hR : af.findRoot c = af.findRoot p := by
    rw [← h2.1]
    simp only [AliasForest.findRootFuel, hP]
    rfl
  have hD : af.aliasDepth p < af.aliasDepth c := by
    have h2d := h2.2
    unfold AliasForest.aliasDepth at h2d ⊢
    rw [← h2d]
    simp only [AliasForest.aliasDepthFuel, hP]
    omega
  exact ⟨hR, hD⟩

theorem findRoot_of_parentOf?_none {af : AliasForest} {v : Var}
    (h : af.parentOf? v = none) : af.findRoot v = v := by
  unfold AliasForest.findRoot AliasForest.findRootFuel
  simp [h]

/-- Adding a new edge `(child, parent, tr)` with `parentOf? child = none` and
    `findRoot child ≠ findRoot parent` preserves `ForestAcyclic` and updates `findRoot` cleanly. -/
theorem forestAcyclic_add_edge {af : AliasForest} (hA : ForestAcyclic af)
    {child parent : Var} {tr : AliasTransform}
    (hUnal : af.parentOf? child = none)
    (hDiff : af.findRoot child ≠ af.findRoot parent) :
    let af' : AliasForest := { af with parentOf := (child, parent, tr) :: af.parentOf }
    ForestAcyclic af' ∧
    (∀ v, af'.findRoot v = if af.findRoot v == child then af.findRoot parent else af.findRoot v) ∧
    (∀ v, af.findRoot v ≠ child →
      af'.findRoot v = af.findRoot v ∧
      af'.chainIsDiagonal v = af.chainIsDiagonal v) := by
  intro af'
  have hRootChild : af.findRoot child = child := findRoot_of_parentOf?_none hUnal
  have hNotMem : child ∉ af.parentOf.map Prod.fst := by
    intro hm
    obtain ⟨⟨c', p', tr'⟩, hMem, hEq⟩ := List.mem_map.mp hm
    dsimp only at hEq; subst hEq
    exact (parentOf?_eq_none_iff.mp hUnal) p' tr' hMem
  have hNd' : (af'.parentOf.map Prod.fst).Nodup := by
    dsimp only [af']; simp [List.nodup_cons, hNotMem, hA.1]
  rcases hA with ⟨hNd, rank, hRank⟩
  have hProps := forestAcyclic_props ⟨hNd, rank, hRank⟩
  have hA' : ForestAcyclic af' := by
    refine ⟨hNd', fun v => if af.findRoot v == child then rank v + (rank parent + 1) else rank v, ?_⟩
    intro c p t hMem
    dsimp only [af'] at hMem
    rcases List.mem_cons.mp hMem with hEq | hOld
    · rcases Prod.mk.inj hEq with ⟨rfl, h2⟩; rcases Prod.mk.inj h2 with ⟨rfl, rfl⟩
      have hParNe : (af.findRoot p == c) = false := by
        apply beq_false_of_ne; intro hEqP; exact hDiff (hRootChild.trans hEqP.symm)
      dsimp only
      simp only [hRootChild, beq_self_eq_true, ↓reduceIte, hParNe, Bool.false_eq_true]
      omega
    · have hSame := (hProps.2.1 c p t hOld).1
      dsimp only
      rw [hSame]
      have hLt := hRank c p t hOld
      split <;> omega
  have hProps' := forestAcyclic_props hA'
  -- Helper: stepping in `af'` from any `v` with `af.findRoot v ≠ child` matches `af`!
  have hStepUnch : ∀ (fuel : Nat) (v : Var), af.findRoot v ≠ child →
      af'.findRootFuel fuel v = af.findRootFuel fuel v ∧
      af'.chainIsDiagonalFuel fuel v = af.chainIsDiagonalFuel fuel v := by
    intro fuel
    induction fuel with
    | zero => intro v _; exact ⟨rfl, rfl⟩
    | succ fuel' ih =>
      intro v hNe
      have hvNeC : v ≠ child := fun hEq => hNe (hEq ▸ hRootChild)
      have hParEq : af'.parentOf? v = af.parentOf? v := by
        unfold AliasForest.parentOf?
        dsimp only [af']
        simp [beq_false_of_ne hvNeC.symm]
      cases hP : af.parentOf? v with
      | none =>
        simp [AliasForest.findRootFuel, AliasForest.chainIsDiagonalFuel, hParEq, hP]
      | some pr =>
        rcases pr with ⟨p, t⟩
        have hMem := (parentOf?_eq_some_iff hNd).mp hP
        have hSame := (hProps.2.1 v p t hMem).1
        have hNeP : af.findRoot p ≠ child := hSame ▸ hNe
        obtain ⟨hR, hD⟩ := ih p hNeP
        simp only [AliasForest.findRootFuel, AliasForest.chainIsDiagonalFuel, hParEq, hP, hR]
        cases t.emitKind <;> simp [hD]
  have hUnch : ∀ v, af.findRoot v ≠ child →
      af'.findRoot v = af.findRoot v ∧ af'.chainIsDiagonal v = af.chainIsDiagonal v := by
    intro v hNe
    have h1 := (hProps'.2.2 (af'.parentOf.length + 1) v (Nat.lt_succ_self _)).1
    have h2 := (hStepUnch (af'.parentOf.length + 1) v hNe).1
    have h3 := (hProps.2.2 (af'.parentOf.length + 1) v (by dsimp [af']; omega)).1
    have hR : af'.findRoot v = af.findRoot v := by
      unfold AliasForest.findRoot at *; rw [h2, h3]
    -- Also `chainIsDiagonal` stabilizes for `fuel > af.parentOf.length`!
    have hDiagStab : ∀ (k : Nat) (w : Var),
        af.parentOf.length < k →
        af.chainIsDiagonalFuel k w = af.chainIsDiagonal w := by
      intro k w hk
      obtain ⟨m, hmLe, _, hNone, _, _⟩ := forest_path_bound ⟨hNd, rank, hRank⟩ k w hk
      suffices ∀ (m' k₁ k₂ : Nat) (u : Var),
          af.parentOf? (af.findRootFuel m' u) = none → m' < k₁ → m' < k₂ →
          af.chainIsDiagonalFuel k₁ u = af.chainIsDiagonalFuel k₂ u from
        this m k (af.parentOf.length + 1) w hNone (by omega) (by omega)
      intro m'; induction m' with
      | zero =>
        intro k₁ k₂ u hN hk1 hk2
        simp only [AliasForest.findRootFuel] at hN
        cases k₁ with | zero => omega | succ k1' =>
        cases k₂ with | zero => omega | succ k2' =>
        simp [AliasForest.chainIsDiagonalFuel, hN]
      | succ m'' ihm =>
        intro k₁ k₂ u hN hk1 hk2
        cases k₁ with | zero => omega | succ k1' =>
        cases k₂ with | zero => omega | succ k2' =>
        cases hPu : af.parentOf? u with
        | none => simp [AliasForest.chainIsDiagonalFuel, hPu]
        | some pr =>
          rcases pr with ⟨p, t⟩
          simp only [AliasForest.findRootFuel, hPu] at hN
          simp only [AliasForest.chainIsDiagonalFuel, hPu]
          cases t.emitKind <;> simp [ihm k1' k2' p hN (by omega) (by omega)]
    have hD : af'.chainIsDiagonal v = af.chainIsDiagonal v := by
      unfold AliasForest.chainIsDiagonal
      rw [(hStepUnch (af'.parentOf.length + 1) v hNe).2]
      exact hDiagStab (af'.parentOf.length + 1) v (by dsimp [af']; omega)
    exact ⟨hR, hD⟩
  -- For any `v` with `af.findRoot v = child`, `af'.findRoot v = af.findRoot parent`.
  have hNewRoot : ∀ v, af'.findRoot v = if af.findRoot v == child then af.findRoot parent else af.findRoot v := by
    intro v
    by_cases hEq : af.findRoot v = child
    · simp only [hEq, beq_self_eq_true, ↓reduceIte]
      have hParEdge : af'.findRoot child = af'.findRoot parent :=
        (hProps'.2.1 child parent tr (by dsimp [af']; exact List.mem_cons_self)).1
      have hParUnch : af'.findRoot parent = af.findRoot parent :=
        (hUnch parent (fun h => hDiff (hRootChild.trans h.symm))).1
      -- Induct on `af.aliasDepth v` to show `af'.findRoot v = af'.findRoot child`.
      suffices ∀ (d : Nat) (u : Var), af.aliasDepth u = d → af.findRoot u = child →
          af'.findRoot u = af'.findRoot child by
        rw [this (af.aliasDepth v) v rfl hEq, hParEdge, hParUnch]
      intro d; induction d with
      | zero =>
        intro u hd hRu
        cases hPu : af.parentOf? u with
        | none =>
          have := findRoot_of_parentOf?_none hPu
          rw [this] at hRu; subst hRu; rfl
        | some pr =>
          rcases pr with ⟨p, t⟩
          have hLt := (hProps.2.1 u p t ((parentOf?_eq_some_iff hNd).mp hPu)).2
          omega
      | succ d' ihd =>
        intro u hd hRu
        cases hPu : af.parentOf? u with
        | none =>
          have h0 : af.aliasDepth u = 0 := by unfold AliasForest.aliasDepth AliasForest.aliasDepthFuel; simp [hPu]
          omega
        | some pr =>
          rcases pr with ⟨p, t⟩
          have hMem := (parentOf?_eq_some_iff hNd).mp hPu
          have hSameOld := (hProps.2.1 u p t hMem).1
          have hSameNew := (hProps'.2.1 u p t (by dsimp [af']; exact List.mem_cons_of_mem _ hMem)).1
          have hDepthP : af.aliasDepth p = d' := by
            have hStep : af.aliasDepthFuel (af.parentOf.length + 2) u = af.aliasDepth u :=
              (hProps.2.2 (af.parentOf.length + 2) u (by omega)).2
            have hUnf : af.aliasDepthFuel (af.parentOf.length + 2) u = 1 + af.aliasDepth p := by
              unfold AliasForest.aliasDepth
              simp [AliasForest.aliasDepthFuel, hPu]
            omega
          rw [hSameNew, ihd p hDepthP (hSameOld.symm.trans hRu)]
    · simp only [beq_false_of_ne hEq, Bool.false_eq_true, ↓reduceIte]
      exact (hUnch v hEq).1
  exact ⟨hA', hNewRoot, hUnch⟩

/-- `chainIsDiagonal` on a new edge `(child, parent, tr)` is `true` iff `parent`'s chain is
    diagonal and `tr.emitKind` is `.cropOnly` or `.shiftedMakeBuffer`. -/
theorem chainIsDiagonal_step {af : AliasForest} (hA : ForestAcyclic af)
    {c p : Var} {tr : AliasTransform} (hMem : (c, p, tr) ∈ af.parentOf) :
    af.chainIsDiagonal c =
      match tr.emitKind with
      | .cropOnly _ | .shiftedMakeBuffer _ _ => af.chainIsDiagonal p
      | .sliceView _ | .transposeView _ _ => false := by
  have hPc := (parentOf?_eq_some_iff hA.1).mpr hMem
  have hStab : ∀ (k : Nat) (w : Var), af.parentOf.length < k →
      af.chainIsDiagonalFuel k w = af.chainIsDiagonal w := by
    intro k w hk
    obtain ⟨m, hmLe, _, hNone, _, _⟩ := forest_path_bound hA k w hk
    suffices ∀ (m' k₁ k₂ : Nat) (u : Var),
        af.parentOf? (af.findRootFuel m' u) = none → m' < k₁ → m' < k₂ →
        af.chainIsDiagonalFuel k₁ u = af.chainIsDiagonalFuel k₂ u from
      this m k (af.parentOf.length + 1) w hNone (by omega) (by omega)
    intro m'; induction m' with
    | zero =>
      intro k₁ k₂ u hN hk1 hk2
      simp only [AliasForest.findRootFuel] at hN
      cases k₁ with | zero => omega | succ k1' =>
      cases k₂ with | zero => omega | succ k2' =>
      simp [AliasForest.chainIsDiagonalFuel, hN]
    | succ m'' ihm =>
      intro k₁ k₂ u hN hk1 hk2
      cases k₁ with | zero => omega | succ k1' =>
      cases k₂ with | zero => omega | succ k2' =>
      cases hPu : af.parentOf? u with
      | none => simp [AliasForest.chainIsDiagonalFuel, hPu]
      | some pr =>
        rcases pr with ⟨p', t'⟩
        simp only [AliasForest.findRootFuel, hPu] at hN
        simp only [AliasForest.chainIsDiagonalFuel, hPu]
        cases t'.emitKind <;> simp [ihm k1' k2' p' hN (by omega) (by omega)]
  rw [← hStab (af.parentOf.length + 2) c (by omega)]
  simp only [AliasForest.chainIsDiagonalFuel, hPc]
  cases tr.emitKind <;> rfl

/-! #### `mapChildBoxToParent` Structural & Evaluation Lemmas -/

theorem mapChildBoxToParent_length (tr : AliasTransform) (childBox : BoxExpr) (parentRank : Nat)
    (hLen : match tr.emitKind with | .cropOnly _ => parentRank ≤ childBox.length | _ => True) :
    (mapChildBoxToParent tr childBox parentRank).length = parentRank := by
  unfold mapChildBoxToParent
  cases hk : tr.emitKind with
  | cropOnly _ => rw [hk] at hLen; simp [hLen]
  | sliceView slices =>
    suffices ∀ (n ci : Nat) (sl : List (Option Expr)),
        (mapChildBoxToParent.go childBox n sl ci).length = n from this parentRank 0 slices
    intro n; induction n with
    | zero => intros; rfl
    | succ n' ih =>
      intro ci sl; cases sl with
      | nil => simp [mapChildBoxToParent.go, ih]
      | cons s? rest => cases s? <;> simp [mapChildBoxToParent.go, ih]
  | transposeView perm _ => simp
  | shiftedMakeBuffer offs _ => simp

theorem mapChildBoxToParent_safe {P : Var → Prop} {tr : AliasTransform}
    {childBox : BoxExpr} {parentRank : Nat}
    (hCB : BoxSafe P childBox)
    (hOff : ∀ off ∈ tr.offsets, ExprSafe P off)
    (hSl : ∀ s? ∈ tr.outputSlice, ∀ e, s? = some e → ExprSafe P e)
    (hEq : match tr.emitKind with
      | .sliceView sl => sl = tr.outputSlice
      | .shiftedMakeBuffer offs _ => offs = tr.offsets
      | _ => True) :
    BoxSafe P (mapChildBoxToParent tr childBox parentRank) := by
  have hGetSafe : ∀ ci, IntervalSafe P (childBox.getD ci IntervalExpr.all) := fun ci => by
    rw [List.getD_eq_getElem?_getD]
    cases h : childBox[ci]? with
    | none => exact ⟨fun _ hm => by simp [IntervalExpr.all] at hm, fun _ hm => by simp [IntervalExpr.all] at hm⟩
    | some iv => exact hCB iv (List.mem_of_getElem? h)
  have hPointZero : IntervalSafe P (IntervalExpr.point (.const 0)) :=
    ⟨fun e he => by simp [IntervalExpr.point] at he; subst e; exact ⟨rfl, rfl, fun _ h => by simp [exprMentionsVar] at h⟩,
     fun e he => by simp [IntervalExpr.point] at he; subst e; exact ⟨rfl, rfl, fun _ h => by simp [exprMentionsVar] at h⟩⟩
  unfold mapChildBoxToParent
  cases hk : tr.emitKind with
  | cropOnly _ =>
    intro iv hiv; exact hCB iv (List.mem_of_mem_take hiv)
  | sliceView slices =>
    rw [hk] at hEq; subst hEq
    suffices ∀ (n ci : Nat) (sl : List (Option Expr)),
        (∀ s? ∈ sl, ∀ e, s? = some e → ExprSafe P e) →
        BoxSafe P (mapChildBoxToParent.go childBox n sl ci) from
      this parentRank 0 tr.outputSlice hSl
    intro n; induction n with
    | zero => intro _ _ _ iv hiv; simp [mapChildBoxToParent.go] at hiv
    | succ n' ih =>
      intro ci sl hsl iv hiv
      cases sl with
      | nil =>
        simp only [mapChildBoxToParent.go, List.mem_cons] at hiv
        rcases hiv with rfl | hR
        · exact hGetSafe ci
        · exact ih (ci + 1) [] (by simp) iv hR
      | cons s? rest =>
        cases s? with
        | none =>
          simp only [mapChildBoxToParent.go, List.mem_cons] at hiv
          rcases hiv with rfl | hR
          · exact hGetSafe ci
          · exact ih (ci + 1) rest (fun x hx => hsl x (List.mem_cons_of_mem _ hx)) iv hR
        | some se =>
          simp only [mapChildBoxToParent.go, List.mem_cons] at hiv
          rcases hiv with rfl | hR
          · have hse := hsl (some se) List.mem_cons_self se rfl
            exact ⟨fun e he => by simp [IntervalExpr.point] at he; subst e; exact hse,
                   fun e he => by simp [IntervalExpr.point] at he; subst e; exact hse⟩
          · exact ih ci rest (fun x hx => hsl x (List.mem_cons_of_mem _ hx)) iv hR
  | transposeView perm _ =>
    intro iv hiv
    simp only [List.mem_map, List.mem_range] at hiv
    rcases hiv with ⟨pd, _, rfl⟩
    split
    · exact hGetSafe _
    · exact hPointZero
  | shiftedMakeBuffer offs _ =>
    rw [hk] at hEq; subst hEq
    intro iv hiv
    simp only [List.mem_map, List.mem_range] at hiv
    rcases hiv with ⟨pd, _, rfl⟩
    apply shiftIntervalExpr_safe (hGetSafe pd)
    rw [List.getD_eq_getElem?_getD]
    cases h : tr.offsets[pd]? with
    | none => exact ⟨rfl, rfl, fun _ hm => by simp [exprMentionsVar] at hm⟩
    | some off => exact hOff off (List.mem_of_getElem? h)

theorem mapChildBoxToParent_bounded {tr : AliasTransform} {childBox : BoxExpr} {parentRank : Nat}
    (hBnd : isBoundedBox childBox = true)
    (hRanks : match tr.emitKind with
      | .cropOnly _ => parentRank ≤ childBox.length
      | .sliceView sl => sl.length ≤ parentRank ∧ parentRank ≤ childBox.length + sl.countP Option.isSome
      | .transposeView perm _ => ∀ pd < parentRank, ∀ cd,
          (perm.zipIdx).find? (fun (p?, _) => p? == some pd) = some (some pd, cd) → cd < childBox.length
      | .shiftedMakeBuffer _ _ => parentRank ≤ childBox.length) :
    isBoundedBox (mapChildBoxToParent tr childBox parentRank) = true := by
  have hGetBnd : ∀ ci, ci < childBox.length → isBoundedInterval (childBox.getD ci IntervalExpr.all) = true := by
    intro ci hci
    rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hci, Option.getD_some]
    exact List.all_eq_true.mp hBnd _ (List.getElem_mem hci)
  unfold mapChildBoxToParent isBoundedBox
  cases hk : tr.emitKind with
  | cropOnly _ =>
    rw [hk] at hRanks
    rw [List.all_eq_true]
    intro iv hiv; exact List.all_eq_true.mp hBnd iv (List.mem_of_mem_take hiv)
  | sliceView slices =>
    rw [hk] at hRanks
    suffices ∀ (n ci : Nat) (sl : List (Option Expr)),
        sl.length ≤ n →
        ci + n ≤ childBox.length + sl.countP Option.isSome →
        (mapChildBoxToParent.go childBox n sl ci).all isBoundedInterval = true from
      this parentRank 0 slices hRanks.1 (by simpa using hRanks.2)
    intro n; induction n with
    | zero => intro _ _ _ _; simp [mapChildBoxToParent.go]
    | succ n' ih =>
      intro ci sl hSlLe hLe
      cases sl with
      | nil =>
        simp only [List.countP_nil] at hLe
        simp only [mapChildBoxToParent.go, List.all_cons, Bool.and_eq_true]
        exact ⟨hGetBnd ci (by omega), ih (ci + 1) [] (Nat.zero_le _) (by simp; omega)⟩
      | cons s? rest =>
        simp only [List.length_cons] at hSlLe
        have hCntLe : rest.countP Option.isSome ≤ n' :=
          Nat.le_trans List.countP_le_length (by omega)
        cases s? with
        | none =>
          simp only [List.countP_cons, Option.isSome_none, Bool.false_eq_true, ↓reduceIte] at hLe
          simp only [mapChildBoxToParent.go, List.all_cons, Bool.and_eq_true]
          exact ⟨hGetBnd ci (by omega), ih (ci + 1) rest (by omega) (by omega)⟩
        | some se =>
          simp only [List.countP_cons, Option.isSome_some, ↓reduceIte] at hLe
          simp only [mapChildBoxToParent.go, List.all_cons, Bool.and_eq_true]
          exact ⟨by simp [IntervalExpr.point, isBoundedInterval], ih ci rest (by omega) (by omega)⟩
  | transposeView perm _ =>
    rw [hk] at hRanks
    rw [List.all_eq_true]
    intro iv hiv
    simp only [List.mem_map, List.mem_range] at hiv
    rcases hiv with ⟨pd, hpd, rfl⟩
    cases hF : (perm.zipIdx).find? (fun (p?, _) => p? == some pd) with
    | none => simp [IntervalExpr.point, isBoundedInterval]
    | some pair =>
      rcases pair with ⟨p?, cd⟩
      have hBeq := List.find?_some hF
      simp only [beq_iff_eq] at hBeq; subst p?
      exact hGetBnd cd (hRanks pd hpd cd hF)
  | shiftedMakeBuffer offs _ =>
    rw [hk] at hRanks
    rw [List.all_eq_true]
    intro iv hiv
    simp only [List.mem_map, List.mem_range] at hiv
    rcases hiv with ⟨pd, hpd, rfl⟩
    exact isBoundedInterval_shiftIntervalExpr (hGetBnd pd (Nat.lt_of_lt_of_le hpd hRanks))

theorem evalPureBox_mapChildBoxToParent_ok {fnEnv : PureExprEnv} {ρ : Env}
    {tr : AliasTransform} {childBox : BoxExpr} {parentRank : Nat}
    {eChild : List (Option Int × Option Int)} {offVals : List Int}
    (hNoSlice : ∀ slices, tr.emitKind ≠ .sliceView slices)
    (hRanks : match tr.emitKind with
      | .cropOnly _ => parentRank ≤ childBox.length
      | .sliceView _ => True
      | .transposeView perm _ =>
        ∀ pd < parentRank, ∀ cd, (perm.zipIdx).find? (fun (p?, _) => p? == some pd) = some (some pd, cd) → cd < childBox.length
      | .shiftedMakeBuffer offs _ =>
        parentRank ≤ childBox.length ∧ offs = tr.offsets ∧ parentRank ≤ tr.offsets.length ∧
        ∀ off ∈ tr.offsets, isPureExpr off = true)
    (hEvChild : evalPureBox fnEnv ρ childBox = .ok eChild)
    (hEvOffs : tr.offsets.mapM (evalPureInt fnEnv ρ) = .ok offVals) :
    ∃ eMapped, evalPureBox fnEnv ρ (mapChildBoxToParent tr childBox parentRank) = .ok eMapped := by
  obtain ⟨hLenC, hMapC⟩ := evalPureBox_getElem?_ok hEvChild
  apply evalPureBox_of_getElem?_ok
  intro d iv hd
  unfold mapChildBoxToParent at hd
  cases hk : tr.emitKind with
  | sliceView sl => exact absurd hk (hNoSlice sl)
  | cropOnly nc =>
    rw [hk] at hd hRanks
    have hdLt : d < parentRank := by
      have := (List.getElem?_eq_some_iff.mp hd).1; rw [List.length_take] at this; omega
    rw [List.getElem?_take_of_lt hdLt] at hd
    obtain ⟨oi, _, hEv⟩ := hMapC d iv hd
    exact ⟨oi, hEv⟩
  | transposeView perm nc =>
    rw [hk] at hd hRanks
    by_cases hdLt : d < parentRank
    · rw [List.getElem?_map, List.getElem?_range hdLt] at hd
      simp only [Option.map_some, Option.some.injEq] at hd; subst iv
      cases hF : (perm.zipIdx).find? (fun (p?, _) => p? == some d) with
      | none => exact ⟨(some 0, some 0), by simp [IntervalExpr.point, evalPureInterval, evalPureInt_const, Except.map, bind, Except.bind]⟩
      | some pair =>
        rcases pair with ⟨p?, cd⟩
        have hBeq := List.find?_some hF; simp only [beq_iff_eq] at hBeq; subst p?
        have hcd := hRanks d hdLt cd hF
        obtain ⟨oi, _, hEv⟩ := hMapC cd childBox[cd] (List.getElem?_eq_getElem hcd)
        refine ⟨oi, ?_⟩
        simpa [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hcd] using hEv
    · rw [List.getElem?_map, List.getElem?_eq_none (by simp; omega)] at hd; cases hd
  | shiftedMakeBuffer offs inh =>
    rw [hk] at hd hRanks
    obtain ⟨hLeC, hOffEq, hLeO, hPureO⟩ := hRanks; subst offs
    by_cases hdLt : d < parentRank
    · rw [List.getElem?_map, List.getElem?_range hdLt] at hd
      simp only [Option.map_some, Option.some.injEq] at hd; subst iv
      have hdC : d < childBox.length := Nat.lt_of_lt_of_le hdLt hLeC
      have hdO : d < tr.offsets.length := Nat.lt_of_lt_of_le hdLt hLeO
      obtain ⟨oi, _, hEvI⟩ := hMapC d childBox[d] (List.getElem?_eq_getElem hdC)
      have hMapM : ∀ {α β ε : Type} {g : α → Except ε β} {xs : List α} {ys : List β},
          xs.mapM g = .ok ys →
          xs.length = ys.length ∧ ∀ (i : Nat) (a : α) (b : β), xs[i]? = some a → ys[i]? = some b → g a = .ok b := by
        intro α β ε g xs; induction xs with
        | nil => intro ys h; simp only [List.mapM_nil, pure, Except.pure, Except.ok.injEq] at h; subst ys; exact ⟨rfl, fun _ _ _ h1 => by simp at h1⟩
        | cons x xr ih =>
          intro ys h
          simp only [List.mapM_cons, bind, Except.bind, pure, Except.pure] at h
          cases hx : g x with | error _ => simp [hx] at h | ok y =>
          simp only [hx] at h
          cases hr : xr.mapM g with | error _ => simp [hr] at h | ok yr =>
          simp only [hr, Except.ok.injEq] at h; subst ys
          obtain ⟨hL, hA⟩ := ih hr
          refine ⟨by simp [hL], fun i a b ha hb => ?_⟩
          cases i with
          | zero => simp only [List.getElem?_cons_zero, Option.some.injEq] at ha hb; subst a; subst b; exact hx
          | succ j => exact hA j a b ha hb
      obtain ⟨hLenO, hAllO⟩ := hMapM hEvOffs
      have hEvO := hAllO d tr.offsets[d] offVals[d] (List.getElem?_eq_getElem hdO) (List.getElem?_eq_getElem (by omega))
      have hGetC : childBox.getD d IntervalExpr.all = childBox[d] := by
        simp [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hdC]
      have hGetO : tr.offsets.getD d (.const 0) = tr.offsets[d] := by
        simp [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hdO]
      rw [hGetC, hGetO]
      exact ⟨_, shiftIntervalExpr_eval hEvI hEvO (hPureO _ (List.getElem_mem hdO))⟩
    · rw [List.getElem?_map, List.getElem?_eq_none (by simp; omega)] at hd; cases hd

theorem evalPureBox_boxUnion_ok {fnEnv : PureExprEnv} {ρ : Env} {a b : BoxExpr}
    {ea eb : List (Option Int × Option Int)}
    (hLen : a.length = b.length)
    (hSa : BoxSafe (fun _ => True) a) (hSb : BoxSafe (fun _ => True) b)
    (hEva : evalPureBox fnEnv ρ a = .ok ea) (hEvb : evalPureBox fnEnv ρ b = .ok eb) :
    ∃ eu, evalPureBox fnEnv ρ (boxUnion a b) = .ok eu := by
  obtain ⟨_, hMa⟩ := evalPureBox_getElem?_ok hEva
  obtain ⟨_, hMb⟩ := evalPureBox_getElem?_ok hEvb
  apply evalPureBox_of_getElem?_ok
  intro d iv hd
  unfold boxUnion at hd
  rw [hLen, Nat.max_self] at hd
  by_cases hdLt : d < b.length
  · rw [List.getElem?_map, List.getElem?_range hdLt] at hd
    simp only [Option.map_some, Option.some.injEq] at hd
    have hdA : d < a.length := hLen.symm ▸ hdLt
    rw [List.getElem?_eq_getElem hdA, List.getElem?_eq_getElem hdLt] at hd; subst iv
    obtain ⟨oa, _, hEa⟩ := hMa d a[d] (List.getElem?_eq_getElem hdA)
    obtain ⟨ob, _, hEb⟩ := hMb d b[d] (List.getElem?_eq_getElem hdLt)
    exact ⟨_, evalPureInterval_emptyAwareIntervalUnion (hSa _ (List.getElem_mem hdA)) (hSb _ (List.getElem_mem hdLt)) hEa hEb⟩
  · rw [List.getElem?_map, List.getElem?_eq_none (by simp; omega)] at hd; cases hd

/-! #### `analyzeAffineCopyAxes`, `buildForwardTransform`, `buildBackwardTransform` Specs -/

theorem mapM_option_eq_some_iff {α β : Type} {f : α → Option β} :
    ∀ {xs : List α} {ys : List β},
      xs.mapM f = some ys ↔
      xs.length = ys.length ∧ ∀ (i : Nat) (a : α) (b : β), xs[i]? = some a → ys[i]? = some b → f a = some b
  | [], ys => by
    cases ys <;> simp [pure]
  | x :: rest, ys => by
    simp only [List.mapM_cons, bind, Option.bind, pure]
    cases hfx : f x with
    | none =>
      simp only [reduceCtorEq, false_iff, not_and]
      intro hLen hall
      cases ys with
      | nil => simp at hLen
      | cons y yrest =>
        have := hall 0 x y rfl rfl; rw [hfx] at this; cases this
    | some y0 =>
      cases hR : rest.mapM f with
      | none =>
        simp only [reduceCtorEq, false_iff, not_and]
        intro hLen hall
        cases ys with
        | nil => simp at hLen
        | cons y yrest =>
          have hSub := (mapM_option_eq_some_iff (f := f) (xs := rest) (ys := yrest)).mpr
            ⟨by simpa using hLen, fun i a b ha hb => hall (i + 1) a b (by simpa using ha) (by simpa using hb)⟩
          rw [hR] at hSub; cases hSub
      | some yrest =>
        simp only [Option.some.injEq]
        obtain ⟨hRLen, hRAll⟩ := (mapM_option_eq_some_iff (f := f) (xs := rest) (ys := yrest)).mp hR
        constructor
        · intro hEq; subst ys
          refine ⟨by simp [hRLen], fun i a b ha hb => ?_⟩
          cases i with
          | zero => simp at ha hb; subst ha; subst hb; exact hfx
          | succ i' => exact hRAll i' a b (by simpa using ha) (by simpa using hb)
        · rintro ⟨hLen, hall⟩
          cases ys with
          | nil => simp at hLen
          | cons y ys' =>
            have h0 := hall 0 x y rfl rfl; rw [hfx, Option.some.injEq] at h0; subst y
            have hSub := (mapM_option_eq_some_iff (f := f) (xs := rest) (ys := ys')).mpr
              ⟨by simpa using hLen, fun i a b ha hb => hall (i + 1) a b (by simpa using ha) (by simpa using hb)⟩
            rw [hR, Option.some.injEq] at hSub; subst ys'; rfl

theorem eraseDups_length_le {α : Type} [BEq α] :
    ∀ (l : List α), l.eraseDups.length ≤ l.length := by
  intro l
  suffices ∀ (n : Nat) (xs : List α), xs.length ≤ n → xs.eraseDups.length ≤ xs.length from
    this l.length l (Nat.le_refl _)
  intro n; induction n with
  | zero =>
    intro xs hle; cases xs with | nil => simp | cons _ _ => simp at hle
  | succ n' ih =>
    intro xs hle
    cases xs with
    | nil => simp
    | cons a rest =>
      rw [List.eraseDups_cons]
      simp only [List.length_cons] at hle ⊢
      have hF : (rest.filter (fun b => !b == a)).length ≤ rest.length := List.length_filter_le _ _
      have h1 := ih (rest.filter (fun b => !b == a)) (by omega)
      omega

theorem nodup_of_eraseDups_length_eq {α : Type} [BEq α] [LawfulBEq α] :
    ∀ {xs : List α}, xs.eraseDups.length = xs.length → xs.Nodup
  | [], _ => List.nodup_nil
  | x :: rest, h => by
    rw [List.eraseDups_cons] at h
    simp only [List.length_cons, Nat.add_right_cancel_iff] at h
    have h1 := eraseDups_length_le (rest.filter (fun y => !(y == x)))
    have h2 : (rest.filter (fun y => !(y == x))).length ≤ rest.length := List.length_filter_le _ _
    have hFiltEq : (rest.filter (fun y => !(y == x))).length = rest.length := by omega
    have hNoX : x ∉ rest := by
      intro hx
      have hAll : ∀ y ∈ rest, (!(y == x)) = true := List.length_filter_eq_length_iff.mp hFiltEq
      have := hAll x hx; simp at this
    have hFiltId : rest.filter (fun y => !(y == x)) = rest := by
      rw [List.filter_eq_self]
      intro y hy
      have hne : y ≠ x := fun hEq => hNoX (hEq ▸ hy)
      simp [beq_false_of_ne hne]
    rw [hFiltId] at h
    exact List.nodup_cons.mpr ⟨hNoX, nodup_of_eraseDups_length_eq h⟩

/-- Exact specification of `analyzeAffineCopyAxes`:
    extracts a bijection `(dst_d ↦ (src_d, off))` with `srcBounds[src_d]` a point interval
    satisfying `extractUnitShift? dstDims[dst_d] dstDims lo = some off`. -/
theorem analyzeAffineCopyAxes_spec {srcRank : Nat} {dstDims : List Var} {srcBounds : BoxExpr}
    {pairs : List (Nat × Expr)}
    (h : analyzeAffineCopyAxes srcRank dstDims srcBounds = some pairs) :
    srcBounds.length = srcRank ∧
    pairs.length = dstDims.length ∧
    pairs.length = srcRank ∧
    (pairs.map Prod.fst).Nodup ∧
    (∀ (dst_d : Nat) (dv : Var) (sd : Nat) (off : Expr),
      dstDims[dst_d]? = some dv → pairs[dst_d]? = some (sd, off) →
      sd < srcRank ∧
      ∃ iv lo hi, srcBounds[sd]? = some iv ∧ iv.min = some lo ∧ iv.max = some hi ∧
        lo = hi ∧ extractUnitShift? dv dstDims lo = some off) := by
  unfold analyzeAffineCopyAxes at h
  by_cases hLenNe : (srcBounds.length != srcRank) = true
  · simp [hLenNe] at h
  · have hSBLen : srcBounds.length = srcRank := by
      cases h0 : (srcBounds.length == srcRank) with
      | true => exact beq_iff_eq.mp h0
      | false => simp [bne, h0] at hLenNe
    simp only [hLenNe, Bool.false_eq_true, ↓reduceIte] at h
    split at h
    · cases h
    · rename_i ps hMap
      by_cases hOk : ((ps.map Prod.fst).eraseDups.length == ps.length && (ps.length == srcRank)) = true
      · simp only [hOk, ↓reduceIte, Option.some.injEq] at h; subst h
        simp only [Bool.and_eq_true, beq_iff_eq] at hOk
        obtain ⟨hPLen0, hPAll⟩ := mapM_option_eq_some_iff.mp hMap
        simp only [List.length_zipIdx] at hPLen0
        refine ⟨hSBLen, hPLen0.symm, hOk.2, nodup_of_eraseDups_length_eq (by simpa using hOk.1), ?_⟩
        intro dst_d dv sd off hDv hPr
        have hZip : (dstDims.zipIdx)[dst_d]? = some (dv, dst_d) := by
          rw [List.getElem?_zipIdx]; simp [hDv]
        have hItem := hPAll dst_d (dv, dst_d) (sd, off) hZip hPr
        dsimp only at hItem
        split at hItem
        · rename_i sd' off' hHits
          by_cases hLt : sd' < srcRank
          · simp only [hLt, ↓reduceIte, Option.some.injEq, Prod.mk.injEq] at hItem
            rcases hItem with ⟨hSdEq, hOffEq⟩
            subst hSdEq; subst hOffEq
            have hInHits := List.mem_filterMap.mp (show (sd', off') ∈ _ by rw [hHits]; exact List.mem_cons_self)
            rcases hInHits with ⟨⟨iv, sd0⟩, hMemZip, hF⟩
            obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hMemZip
            have hk' : k < srcBounds.length := by simpa using hk
            rw [List.getElem_zipIdx, Prod.mk.injEq] at hgk
            rcases hgk with ⟨hIvEq, hSd0⟩; simp at hSd0; subst hSd0
            cases hMin : iv.min with | none => simp [hMin] at hF | some lo =>
            cases hMax : iv.max with | none => simp [hMin, hMax] at hF | some hi =>
            simp only [hMin, hMax] at hF
            by_cases hCond : (exprBeq lo hi && exprMentionsVar dv lo) = true
            · simp only [hCond, ↓reduceIte, Option.map_eq_some_iff] at hF
              rcases hF with ⟨off0, hEx, hEqP⟩
              rcases Prod.mk.inj hEqP with ⟨hEq1, hEq2⟩; subst hEq1; subst hEq2
              simp only [Bool.and_eq_true] at hCond
              exact ⟨hLt, iv, lo, hi, by rw [List.getElem?_eq_getElem hk', hIvEq], hMin, hMax,
                exprBeq_eq_true_imp hCond.1, hEx⟩
            · simp [hCond] at hF
          · simp [hLt] at hItem
        · simp at hItem
      · simp [hOk] at h

/-- Bijection surjectivity on `{0 .. n - 1}`: a `Nodup` list of length `n` with all elements `< n`
    contains every `k < n`. -/
theorem mem_of_nodup_lt_length {n : Nat} {xs : List Nat}
    (hNd : xs.Nodup) (hLen : xs.length = n) (hLt : ∀ x ∈ xs, x < n) :
    ∀ k < n, k ∈ xs := by
  intro k hk
  by_contra hNot
  have hSub : ∀ x ∈ xs, x ∈ (List.range n).erase k := fun x hx =>
    (List.mem_erase_of_ne (fun hEq => by subst hEq; exact hNot hx)).mpr (List.mem_range.mpr (hLt x hx))
  have hLe : xs.length ≤ ((List.range n).erase k).length := by
    have : ∀ (l₁ l₂ : List Nat), l₁.Nodup → (∀ x ∈ l₁, x ∈ l₂) → l₁.length ≤ l₂.length := by
      intro l₁; induction l₁ with
      | nil => intros; simp
      | cons a r ihr =>
        intro l₂ hnd hsub
        simp only [List.nodup_cons] at hnd
        have haMem : a ∈ l₂ := hsub a List.mem_cons_self
        have h1 := ihr (l₂.erase a) hnd.2 (fun x hx =>
          (List.mem_erase_of_ne (fun hEq => by subst hEq; exact hnd.1 hx)).mpr (hsub x (List.mem_cons_of_mem _ hx)))
        have hLenE := List.length_erase_of_mem haMem
        have hPos : 0 < l₂.length := List.length_pos_of_mem haMem
        simp only [List.length_cons]; omega
    exact this xs ((List.range n).erase k) hNd hSub
  have hELen := List.length_erase_of_mem (List.mem_range.mpr hk)
  simp only [List.length_range] at hELen
  omega

/-- Helper: `dropSlicedCoords` is identity when all entries are `none`. -/
theorem dropSlicedCoords_of_all_none_alias :
    ∀ {slices : List (Option Expr)} (c : Coord),
      slices.all Option.isNone = true →
      dropSlicedCoords slices c = c := by
  intro slices c hAll
  unfold dropSlicedCoords
  suffices ∀ (off : Nat) (xs : List Int),
      (xs.zipIdx off).filterMap (fun (x, d) =>
        match slices[d]? with | some (some _) => none | _ => some x) = xs from this 0 c
  intro off xs
  induction xs generalizing off with
  | nil => rfl
  | cons x rest ih =>
    simp only [List.zipIdx_cons, List.filterMap_cons]
    cases hGet : slices[off]? with
    | none => simp [ih (off + 1)]
    | some o =>
      have ho := List.all_eq_true.mp hAll o (List.mem_of_getElem? hGet)
      cases o with
      | none => simp [ih (off + 1)]
      | some _ => simp at ho

theorem dropSlicedCoords_nil_eq (c : Coord) : dropSlicedCoords [] c = c := by
  exact dropSlicedCoords_of_all_none_alias c rfl

theorem dropSlicedCoords_cons_none (eRest : List (Option Expr)) (x : Int) (xs : Coord) :
    dropSlicedCoords (none :: eRest) (x :: xs) = x :: dropSlicedCoords eRest xs := by
  unfold dropSlicedCoords
  simp only [List.zipIdx_cons, List.filterMap_cons, List.getElem?_cons_zero, Nat.zero_add]
  congr 1
  suffices ∀ (k : Nat) (ys : List Int),
      (ys.zipIdx (k + 1)).filterMap (fun (y, d) =>
        match (none :: eRest)[d]? with | some (some _) => none | _ => some y) =
      (ys.zipIdx k).filterMap (fun (y, d) =>
        match eRest[d]? with | some (some _) => none | _ => some y) from this 0 xs
  intro k ys; induction ys generalizing k with
  | nil => rfl
  | cons y yr ih =>
    simp only [List.zipIdx_cons, List.filterMap_cons, List.getElem?_cons_succ]
    cases eRest[k]? with
    | none => simp [ih (k + 1)]
    | some o => cases o <;> simp [ih (k + 1)]

theorem dropSlicedCoords_cons_some (e : Expr) (eRest : List (Option Expr)) (x : Int) (xs : Coord) :
    dropSlicedCoords (some e :: eRest) (x :: xs) = dropSlicedCoords eRest xs := by
  unfold dropSlicedCoords
  simp only [List.zipIdx_cons, List.filterMap_cons, List.getElem?_cons_zero, Nat.zero_add]
  suffices ∀ (k : Nat) (ys : List Int),
      (ys.zipIdx (k + 1)).filterMap (fun (y, d) =>
        match (some e :: eRest)[d]? with | some (some _) => none | _ => some y) =
      (ys.zipIdx k).filterMap (fun (y, d) =>
        match eRest[d]? with | some (some _) => none | _ => some y) from this 0 xs
  intro k ys; induction ys generalizing k with
  | nil => rfl
  | cons y yr ih =>
    simp only [List.zipIdx_cons, List.filterMap_cons, List.getElem?_cons_succ]
    cases eRest[k]? with
    | none => simp [ih (k + 1)]
    | some o => cases o <;> simp [ih (k + 1)]

/-- Helper: `evalEdgeMap` for `.sliceView` followed by `dropSlicedCoords` recovers `c` on `< srcRank`. -/
theorem dropSlicedCoords_evalEdgeMap_sliceView
    {slices : List (Option Expr)} {sliceVals : List (Option Int)} {parentRank srcRank : Nat}
    (hLenS : slices.length = sliceVals.length)
    (hSomeMatch : ∀ (d : Nat), (slices[d]?.bind id).isSome = (sliceVals[d]?.bind id).isSome)
    (hRank : srcRank + slices.countP Option.isSome = parentRank)
    (hSlLe : slices.length ≤ parentRank)
    (c : Coord) :
    dropSlicedCoords slices (evalEdgeMap.ins c parentRank sliceVals 0) =
      (List.range srcRank).map (fun d => c.getD d 0) := by
  suffices ∀ (n ci : Nat) (slE : List (Option Expr)) (slV : List (Option Int)),
      slE.length = slV.length →
      slE.length ≤ n →
      (∀ (d : Nat), (slE[d]?.bind id).isSome = (slV[d]?.bind id).isSome) →
      dropSlicedCoords slE (evalEdgeMap.ins c n slV ci) =
        (List.range (n - slE.countP Option.isSome)).map (fun k => c.getD (ci + k) 0) by
    have h1 := this parentRank 0 slices sliceVals hLenS hSlLe hSomeMatch
    have hSub : parentRank - slices.countP Option.isSome = srcRank := by omega
    rw [hSub] at h1
    simpa using h1
  intro n; induction n with
  | zero =>
    intro ci slE slV hL hLe _
    have hE : slE = [] := List.eq_nil_of_length_eq_zero (by omega)
    have hV : slV = [] := List.eq_nil_of_length_eq_zero (by omega)
    subst hE; subst hV; simp [evalEdgeMap.ins, dropSlicedCoords]
  | succ n' ih =>
    intro ci slE slV hL hLe hM
    cases slE with
    | nil =>
      have hV : slV = [] := List.eq_nil_of_length_eq_zero (by simpa using hL.symm)
      subst hV
      have hRec := ih (ci + 1) [] [] rfl (Nat.zero_le _) (by simp)
      simp only [List.countP_nil, Nat.sub_zero, dropSlicedCoords_nil_eq] at hRec
      simp only [evalEdgeMap.ins, List.countP_nil, Nat.sub_zero, dropSlicedCoords_nil_eq]
      rw [hRec, List.range_succ_eq_map, List.map_cons, List.map_map]
      congr 1; apply List.map_congr_left; intro k _
      show c.getD (ci + 1 + k) 0 = c.getD (ci + (k + 1)) 0
      congr 1; omega
    | cons e? eRest =>
      cases slV with
      | nil => simp at hL
      | cons v? vRest =>
        have hM0 := hM 0; simp only [List.getElem?_cons_zero, Option.bind_some] at hM0
        have hMRest : ∀ (d : Nat), (eRest[d]?.bind id).isSome = (vRest[d]?.bind id).isSome := fun d => by
          simpa using hM (d + 1)
        cases e? with
        | none =>
          cases v? with
          | some _ => simp at hM0
          | none =>
            simp only [evalEdgeMap.ins, dropSlicedCoords_cons_none]
            rw [ih (ci + 1) eRest vRest (by simpa using hL) (by simp at hLe; omega) hMRest]
            simp only [List.countP_cons, Option.isSome_none, Bool.false_eq_true, ↓reduceIte, Nat.add_zero]
            have hCLe : eRest.countP Option.isSome ≤ n' :=
              Nat.le_trans List.countP_le_length (by simp at hLe; omega)
            have hSub : n' + 1 - eRest.countP Option.isSome = (n' - eRest.countP Option.isSome) + 1 := by omega
            rw [hSub, List.range_succ_eq_map, List.map_cons, List.map_map]
            congr 1; apply List.map_congr_left; intro k _
            show c.getD (ci + 1 + k) 0 = c.getD (ci + (k + 1)) 0
            congr 1; omega
        | some e =>
          cases v? with
          | none => simp at hM0
          | some v =>
            simp only [evalEdgeMap.ins, dropSlicedCoords_cons_some]
            rw [ih ci eRest vRest (by simpa using hL) (by simp at hLe; omega) hMRest]
            simp only [List.countP_cons, Option.isSome_some, ↓reduceIte]
            have hSub : n' + 1 - (eRest.countP Option.isSome + 1) = n' - eRest.countP Option.isSome := by omega
            rw [hSub]

/-- Helper: `evalEdgeMap.ins` applied to `cSrc` agreeing with `dropSlicedCoords slices cP`
    on unsliced dims recovers `cP` on `< parentRank` whenever `cP` matches `sliceVals`. -/
theorem evalEdgeMap_ins_of_dropSlicedCoords
    {slices : List (Option Expr)} {sliceVals : List (Option Int)} {parentRank : Nat}
    (hLenS : slices.length = sliceVals.length)
    (hSomeMatch : ∀ (d : Nat), (slices[d]?.bind id).isSome = (sliceVals[d]?.bind id).isSome)
    (hSlLe : slices.length ≤ parentRank)
    {cP cSrc : Coord}
    (hMatch : ∀ d v, sliceVals[d]? = some (some v) → cP.getD d 0 = v)
    (hSrcAg : ∀ k < parentRank - slices.countP Option.isSome,
      cSrc.getD k 0 = (dropSlicedCoords slices cP).getD k 0) :
    evalEdgeMap.ins cSrc parentRank sliceVals 0 =
      (List.range parentRank).map (fun d => cP.getD d 0) := by
  suffices ∀ (n ci : Nat) (slE : List (Option Expr)) (slV : List (Option Int)) (cOut : Coord),
      slE.length = slV.length → slE.length ≤ n →
      (∀ d, (slE[d]?.bind id).isSome = (slV[d]?.bind id).isSome) →
      (∀ d v, slV[d]? = some (some v) → cOut.getD d 0 = v) →
      (∀ k < n - slE.countP Option.isSome, cSrc.getD (ci + k) 0 = (dropSlicedCoords slE cOut).getD k 0) →
      evalEdgeMap.ins cSrc n slV ci = (List.range n).map (fun d => cOut.getD d 0) from
    this parentRank 0 slices sliceVals cP hLenS hSlLe hSomeMatch hMatch (fun k hk => by simpa using hSrcAg k hk)
  intro n; induction n with
  | zero => intro _ _ _ _ _ _ _ _ _; rfl
  | succ n' ih =>
    intro ci slE slV cOut hL hLe hM hMat hAg
    have hTailGet : ∀ (k : Nat), cOut.tail.getD k 0 = cOut.getD (k + 1) 0 := fun k => by cases cOut <;> rfl
    have hDrop0 : ∀ (sl : List (Option Expr)),
        match sl with
        | [] => (dropSlicedCoords sl cOut).getD 0 0 = cOut.getD 0 0 ∧
            ∀ k, (dropSlicedCoords sl cOut).getD (k + 1) 0 = (dropSlicedCoords [] cOut.tail).getD k 0
        | none :: slR => (dropSlicedCoords sl cOut).getD 0 0 = cOut.getD 0 0 ∧
            ∀ k, (dropSlicedCoords sl cOut).getD (k + 1) 0 = (dropSlicedCoords slR cOut.tail).getD k 0
        | some _ :: slR => ∀ k, (dropSlicedCoords sl cOut).getD k 0 = (dropSlicedCoords slR cOut.tail).getD k 0 := by
      intro sl
      cases sl with
      | nil =>
        refine ⟨by simp [dropSlicedCoords_nil_eq], fun k => by simp [dropSlicedCoords_nil_eq]⟩
      | cons e? slR =>
        cases e? with
        | none =>
          cases cOut with
          | nil => simp [dropSlicedCoords]
          | cons x xs =>
            exact ⟨by simp [dropSlicedCoords_cons_none], fun k => by simp [dropSlicedCoords_cons_none]⟩
        | some e =>
          cases cOut with
          | nil => simp [dropSlicedCoords]
          | cons x xs =>
            intro k; simp [dropSlicedCoords_cons_some]
    cases slE with
    | nil =>
      have hV : slV = [] := List.eq_nil_of_length_eq_zero (by simpa using hL.symm)
      subst hV
      simp only [evalEdgeMap.ins, List.range_succ_eq_map, List.map_cons, List.map_map]
      have hD0 := hDrop0 []
      have h0 : cSrc.getD ci 0 = cOut.getD 0 0 := by
        have := hAg 0 (by simp); rw [Nat.add_zero] at this; exact this.trans hD0.1
      rw [h0]; congr 1
      rw [ih (ci + 1) [] [] cOut.tail rfl (Nat.zero_le _) (by simp) (by simp) (fun k hk => by
        have h1 := hAg (k + 1) (by simp at hk ⊢; omega)
        have h2 : ci + (k + 1) = ci + 1 + k := by omega
        rw [h2, hD0.2 k] at h1; exact h1)]
      apply List.map_congr_left; intro k _; exact hTailGet k
    | cons e? eRest =>
      cases slV with
      | nil => simp at hL
      | cons v? vRest =>
        have hM0 := hM 0; simp only [List.getElem?_cons_zero, Option.bind_some] at hM0
        have hMRest : ∀ d, (eRest[d]?.bind id).isSome = (vRest[d]?.bind id).isSome := fun d => by
          simpa using hM (d + 1)
        have hMatRest : ∀ d v, vRest[d]? = some (some v) → cOut.tail.getD d 0 = v := fun d v hdv => by
          rw [hTailGet d]; exact hMat (d + 1) v (by simpa using hdv)
        cases e? with
        | none =>
          cases v? with
          | some _ => simp at hM0
          | none =>
            have hD0 := hDrop0 (none :: eRest)
            have hCLe : eRest.countP Option.isSome ≤ n' :=
              Nat.le_trans List.countP_le_length (by simp at hLe; omega)
            have h0 : cSrc.getD ci 0 = cOut.getD 0 0 := by
              have := hAg 0 (by simp only [List.countP_cons, Option.isSome_none, Bool.false_eq_true, ↓reduceIte, Nat.add_zero]; omega)
              rw [Nat.add_zero] at this; exact this.trans hD0.1
            simp only [evalEdgeMap.ins, List.range_succ_eq_map, List.map_cons, List.map_map, h0]
            congr 1
            rw [ih (ci + 1) eRest vRest cOut.tail (by simpa using hL) (by simp at hLe; omega) hMRest hMatRest (fun k hk => by
              have h1 := hAg (k + 1) (by simp only [List.countP_cons, Option.isSome_none, Bool.false_eq_true, ↓reduceIte, Nat.add_zero]; omega)
              have h2 : ci + (k + 1) = ci + 1 + k := by omega
              rw [h2, hD0.2 k] at h1; exact h1)]
            apply List.map_congr_left; intro k _; exact hTailGet k
        | some e =>
          cases v? with
          | none => simp at hM0
          | some v =>
            have hD0 := hDrop0 (some e :: eRest)
            have h0 : v = cOut.getD 0 0 := (hMat 0 v rfl).symm
            simp only [evalEdgeMap.ins, List.range_succ_eq_map, List.map_cons, List.map_map, h0]
            congr 1
            rw [ih ci eRest vRest cOut.tail (by simpa using hL) (by simp at hLe; omega) hMRest hMatRest (fun k hk => by
              have h1 := hAg k (by simp only [List.countP_cons, Option.isSome_some, ↓reduceIte]; omega)
              rw [hD0 k] at h1; exact h1)]
            apply List.map_congr_left; intro k _; exact hTailGet k

theorem evalEdgeMap_length (tr : AliasTransform) (parentRank : Nat)
    (offVals : List Int) (sliceVals : List (Option Int)) (c : Coord) :
    (evalEdgeMap tr parentRank offVals sliceVals c).length = parentRank := by
  unfold evalEdgeMap
  cases tr.emitKind with
  | cropOnly _ | transposeView _ _ | shiftedMakeBuffer _ _ => simp
  | sliceView _ =>
    suffices ∀ (n ci : Nat) (sv : List (Option Int)), (evalEdgeMap.ins c n sv ci).length = n from
      this parentRank 0 sliceVals
    intro n; induction n with
    | zero => intros; rfl
    | succ n' ih =>
      intro ci sv; cases sv with
      | nil => simp [evalEdgeMap.ins, ih]
      | cons v? rest => cases v? <;> simp [evalEdgeMap.ins, ih]

/-- Helper: `mapM` over `List` with `Except` characterized by index-wise evaluation. -/
theorem mapM_except_eq_ok_iff {α β ε : Type} {f : α → Except ε β} :
    ∀ {xs : List α} {ys : List β},
      xs.mapM f = .ok ys ↔
      xs.length = ys.length ∧ ∀ (i : Nat) (a : α) (b : β), xs[i]? = some a → ys[i]? = some b → f a = .ok b
  | [], ys => by cases ys <;> simp [pure, Except.pure]
  | x :: rest, ys => by
    simp only [List.mapM_cons, bind, Except.bind, pure, Except.pure]
    cases hfx : f x with
    | error e =>
      simp only [reduceCtorEq, false_iff, not_and]
      intro hLen hall
      cases ys with
      | nil => simp at hLen
      | cons y _ => have := hall 0 x y rfl rfl; rw [hfx] at this; cases this
    | ok y0 =>
      cases hR : rest.mapM f with
      | error e =>
        simp only [reduceCtorEq, false_iff, not_and]
        intro hLen hall
        cases ys with
        | nil => simp at hLen
        | cons y yrest =>
          have hSub := (mapM_except_eq_ok_iff (f := f) (xs := rest) (ys := yrest)).mpr
            ⟨by simpa using hLen, fun i a b ha hb => hall (i + 1) a b (by simpa using ha) (by simpa using hb)⟩
          rw [hR] at hSub; cases hSub
      | ok yrest =>
        simp only [Except.ok.injEq]
        obtain ⟨hRLen, hRAll⟩ := (mapM_except_eq_ok_iff (f := f) (xs := rest) (ys := yrest)).mp hR
        constructor
        · intro hEq; subst ys
          refine ⟨by simp [hRLen], fun i a b ha hb => ?_⟩
          cases i with
          | zero => simp at ha hb; subst ha; subst hb; exact hfx
          | succ i' => exact hRAll i' a b (by simpa using ha) (by simpa using hb)
        · rintro ⟨hLen, hall⟩
          cases ys with
          | nil => simp at hLen
          | cons y ys' =>
            have h0 := hall 0 x y rfl rfl; rw [hfx, Except.ok.injEq] at h0; subst y
            have hSub := (mapM_except_eq_ok_iff (f := f) (xs := rest) (ys := ys')).mpr
              ⟨by simpa using hLen, fun i a b ha hb => hall (i + 1) a b (by simpa using ha) (by simpa using hb)⟩
            rw [hR, Except.ok.injEq] at hSub; subst ys'; rfl

/-! #### `simpNegOff`, `unslicedDim`, `isBijectivePerm`, `isIdentityPerm` Helpers -/

theorem simpNegOff_eval_inv {fnEnv : PureExprEnv} {ρ : Env} {e : Expr} {vNeg : Int}
    (hp : isPureExpr e = true)
    (h : evalPureInt fnEnv ρ (simpNegOff e) = .ok vNeg) :
    evalPureInt fnEnv ρ e = .ok (-vNeg) := by
  unfold simpNegOff at h
  split at h
  · rename_i k
    rw [evalPureInt_const, Except.ok.injEq] at h; subst vNeg
    simpa using evalPureInt_const fnEnv ρ k
  · rename_i b
    have hpB : isPureExpr b = true := (Bool.and_eq_true _ _ |>.mp hp).2
    simpa [evalIntBinOp] using evalPureInt_binOp (op := .sub) hpB (evalPureInt_const fnEnv ρ 0) h
  · simp only [Expr.sub] at h
    obtain ⟨v0, ve, hv0, hve, hEq⟩ := evalPureInt_binOp_inv (Or.inr (Or.inl rfl)) hp h
    rw [evalPureInt_const, Except.ok.injEq] at hv0; subst hv0
    simp only [evalIntBinOp] at hEq
    have hVe : ve = -vNeg := by omega
    rw [hVe] at hve; exact hve

theorem unslicedDim_of_all_none {slices : List (Option Expr)}
    (hAll : slices.all Option.isNone = true) (d : Nat) :
    unslicedDim slices d = d := by
  unfold unslicedDim
  suffices ∀ (ps : List (Option Expr × Nat)) (acc : Nat),
      (∀ p ∈ ps, p.1.isNone = true) →
      ps.foldl (fun od (s?, sliceD) => if sliceD ≤ od && s?.isSome then od + 1 else od) acc = acc by
    apply this
    intro p hp
    obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hp
    have hk' : k < slices.length := by simpa using hk
    rw [List.getElem_zipIdx] at hgk
    have h1 := List.all_eq_true.mp hAll slices[k] (List.getElem_mem hk')
    simpa [← hgk] using h1
  intro ps; induction ps with
  | nil => intro acc _; rfl
  | cons hd rest ih =>
    intro acc hall
    rcases hd with ⟨s?, sd⟩
    simp only [List.foldl_cons]
    have h0 := hall (s?, sd) List.mem_cons_self
    cases s? with
    | none =>
      simp only [Option.isSome_none, Bool.and_false, Bool.false_eq_true, ↓reduceIte]
      exact ih acc (fun p hp => hall p (List.mem_cons_of_mem _ hp))
    | some _ => simp at h0

theorem unslicedDim_strictMono (slices : List (Option Expr)) {d₁ d₂ : Nat} (h : d₁ < d₂) :
    unslicedDim slices d₁ < unslicedDim slices d₂ := by
  unfold unslicedDim
  suffices ∀ (ps : List (Option Expr × Nat)) (a b : Nat), a < b →
      ps.foldl (fun od (s?, sliceD) => if sliceD ≤ od && s?.isSome then od + 1 else od) a <
      ps.foldl (fun od (s?, sliceD) => if sliceD ≤ od && s?.isSome then od + 1 else od) b from
    this (slices.zipIdx) d₁ d₂ h
  intro ps; induction ps with
  | nil => intro a b hab; exact hab
  | cons hd rest ih =>
    intro a b hab
    simp only [List.foldl_cons]
    apply ih
    rcases hd with ⟨s?, sd⟩
    cases s? with
    | none => simp [hab]
    | some _ =>
      by_cases h1 : sd ≤ a
      · have h2 : sd ≤ b := by omega
        simp [h1, h2]; omega
      · by_cases h2 : sd ≤ b
        · simp [h1, h2]; omega
        · simp [h1, h2, hab]

theorem unslicedDim_injective (slices : List (Option Expr)) {d₁ d₂ : Nat}
    (h : unslicedDim slices d₁ = unslicedDim slices d₂) : d₁ = d₂ := by
  by_cases hlt : d₁ < d₂
  · have := unslicedDim_strictMono slices hlt; omega
  · by_cases hgt : d₂ < d₁
    · have := unslicedDim_strictMono slices hgt; omega
    · omega

theorem isIdentityPerm_spec {rank : Nat} {perm : List (Option Nat)}
    (h : isIdentityPerm rank perm = true) :
    perm.length = rank ∧ ∀ d < rank, perm[d]? = some (some d) := by
  unfold isIdentityPerm at h
  have hEq : perm = (List.range rank).map some := beq_iff_eq.mp h
  subst hEq
  refine ⟨by simp, fun d hd => ?_⟩
  rw [List.getElem?_map, List.getElem?_range hd]; rfl

theorem filterMap_id_length_eq_imp_all_some {α : Type} :
    ∀ {xs : List (Option α)},
      (xs.filterMap id).length = xs.length →
      ∀ (i : Nat), i < xs.length → ∃ a, xs[i]? = some (some a)
  | [], _, i, hi => by simp at hi
  | none :: rest, hLen, _, _ => by
    simp only [List.filterMap_cons, id, List.length_cons] at hLen
    have hLe : (rest.filterMap id).length ≤ rest.length := List.length_filterMap_le _ _
    omega
  | some a :: rest, hLen, i, hi => by
    simp only [List.filterMap_cons, id, List.length_cons, Nat.add_right_cancel_iff] at hLen
    cases i with
    | zero => exact ⟨a, rfl⟩
    | succ i' =>
      simp only [List.length_cons] at hi
      simpa using filterMap_id_length_eq_imp_all_some hLen i' (by omega)

theorem filterMap_id_getElem?_of_all_some {α : Type} :
    ∀ {xs : List (Option α)},
      (∀ i < xs.length, ∃ a, xs[i]? = some (some a)) →
      ∀ (i : Nat) (a : α), xs[i]? = some (some a) ↔ (xs.filterMap id)[i]? = some a
  | [], _, i, a => by simp
  | none :: rest, hAll, _, _ => by
    obtain ⟨a, ha⟩ := hAll 0 (by simp); simp at ha
  | some x :: rest, hAll, i, a => by
    have hSub : ∀ j < rest.length, ∃ b, rest[j]? = some (some b) := fun j hj => by
      simpa using hAll (j + 1) (by simp; omega)
    cases i with
    | zero => simp
    | succ i' =>
      simp only [List.filterMap_cons, id, List.getElem?_cons_succ]
      exact filterMap_id_getElem?_of_all_some hSub i' a

theorem isBijectivePerm_spec {rank : Nat} {perm : List (Option Nat)}
    (h : isBijectivePerm rank perm = true) :
    perm.length = rank ∧
    (∀ i < rank, ∃ k < rank, perm[i]? = some (some k)) ∧
    (∀ (i j k : Nat), perm[i]? = some (some k) → perm[j]? = some (some k) → i = j) ∧
    (∀ k < rank, ∃ i < rank, perm[i]? = some (some k)) := by
  unfold isBijectivePerm at h
  simp only [Bool.and_eq_true, beq_iff_eq, List.all_eq_true, decide_eq_true_eq] at h
  rcases h with ⟨hPLen, ⟨hFLen, hFLt⟩, hFErase⟩
  have hAllSome : ∀ i < perm.length, ∃ k, perm[i]? = some (some k) :=
    filterMap_id_length_eq_imp_all_some (hFLen.trans hPLen.symm)
  have hGetEquiv := filterMap_id_getElem?_of_all_some hAllSome
  have hNd : (perm.filterMap id).Nodup := nodup_of_eraseDups_length_eq (hFErase.trans hFLen.symm)
  refine ⟨hPLen, ?_, ?_, ?_⟩
  · intro i hi
    obtain ⟨k, hk⟩ := hAllSome i (by omega)
    have hInF : k ∈ perm.filterMap id := List.mem_of_getElem? ((hGetEquiv i k).mp hk)
    exact ⟨k, hFLt k hInF, hk⟩
  · intro i j k hi hj
    have hi' := (hGetEquiv i k).mp hi
    have hj' := (hGetEquiv j k).mp hj
    have hiLt : i < (perm.filterMap id).length := (List.getElem?_eq_some_iff.mp hi').1
    have hjLt : j < (perm.filterMap id).length := (List.getElem?_eq_some_iff.mp hj').1
    have hEq : (perm.filterMap id)[i] = (perm.filterMap id)[j] := by
      have h1 := List.getElem?_eq_getElem hiLt; rw [hi', Option.some.injEq] at h1
      have h2 := List.getElem?_eq_getElem hjLt; rw [hj', Option.some.injEq] at h2
      exact h1.symm.trans h2
    suffices ∀ {α : Type} {xs : List α} {i j : Nat}, xs.Nodup → (hi : i < xs.length) → (hj : j < xs.length) →
        xs[i] = xs[j] → i = j from this hNd hiLt hjLt hEq
    intro α xs; induction xs with
    | nil => intro i _ _ hi; simp at hi
    | cons x xr ih =>
      intro i j hnd hi hj heq
      simp only [List.nodup_cons] at hnd
      cases i with
      | zero =>
        cases j with
        | zero => rfl
        | succ j' =>
          simp only [List.getElem_cons_zero, List.getElem_cons_succ] at heq
          exfalso; exact hnd.1 (heq ▸ List.getElem_mem (by simp at hj; omega))
      | succ i' =>
        cases j with
        | zero =>
          simp only [List.getElem_cons_zero, List.getElem_cons_succ] at heq
          exfalso; exact hnd.1 (heq.symm ▸ List.getElem_mem (by simp at hi; omega))
        | succ j' =>
          simp only [List.getElem_cons_succ] at heq
          exact congrArg Nat.succ (ih hnd.2 (by simp at hi; omega) (by simp at hj; omega) heq)
  · intro k hk
    have hkMem : k ∈ perm.filterMap id := mem_of_nodup_lt_length hNd hFLen hFLt k hk
    obtain ⟨i, hi, hgi⟩ := List.getElem_of_mem hkMem
    have hi' : i < rank := by omega
    refine ⟨i, hi', (hGetEquiv i k).mpr ?_⟩
    rw [List.getElem?_eq_getElem hi, hgi]

theorem isBijectivePerm_find? {rank : Nat} {perm : List (Option Nat)}
    (hBij : isBijectivePerm rank perm = true) {cd pd : Nat}
    (hAt : perm[cd]? = some (some pd)) :
    (perm.zipIdx).find? (fun (p?, _) => p? == some pd) = some (some pd, cd) := by
  obtain ⟨hPLen, _, hInj, _⟩ := isBijectivePerm_spec hBij
  have hCdLt : cd < perm.length := (List.getElem?_eq_some_iff.mp hAt).1
  cases hF : (perm.zipIdx).find? (fun (p?, _) => p? == some pd) with
  | none =>
    have hNone := List.find?_eq_none.mp hF
    have hMem : (some pd, cd) ∈ perm.zipIdx := by
      have h1 : cd < (perm.zipIdx).length := by simpa using hCdLt
      have h2 : (perm.zipIdx)[cd] = (some pd, cd) := by
        rw [List.getElem_zipIdx]
        have h3 := List.getElem?_eq_getElem hCdLt; rw [hAt, Option.some.injEq] at h3
        simp [h3]
      rw [← h2]; exact List.getElem_mem h1
    have := hNone (some pd, cd) hMem; simp at this
  | some pr =>
    rcases pr with ⟨p?, cd'⟩
    have hBeq := List.find?_some hF
    simp only [beq_iff_eq] at hBeq; subst p?
    have hMem := List.mem_of_find?_eq_some hF
    obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hMem
    have hk' : k < perm.length := by simpa using hk
    rw [List.getElem_zipIdx, Prod.mk.injEq] at hgk
    rcases hgk with ⟨hPk, hCd'⟩; simp at hCd'; subst hCd'
    have hAt' : perm[k]? = some (some pd) := by rw [List.getElem?_eq_getElem hk', hPk]
    have hEq := hInj k cd pd hAt' hAt
    subst hEq; rfl

theorem mapM_optExpr_isSome_match {fnEnv : PureExprEnv} {ρ : Env}
    {slices : List (Option Expr)} {sliceVals : List (Option Int)}
    (hMap : slices.mapM (fun s? => match s? with
      | none => (Except.ok none : Except EvalError (Option Int))
      | some e => (evalPureInt fnEnv ρ e).map some) = Except.ok sliceVals) :
    slices.length = sliceVals.length ∧
    ∀ (d : Nat), (slices[d]?.bind id).isSome = (sliceVals[d]?.bind id).isSome := by
  obtain ⟨hLen, hAll⟩ := mapM_except_eq_ok_iff.mp hMap
  refine ⟨hLen, fun d => ?_⟩
  by_cases hd : d < slices.length
  · have hd' : d < sliceVals.length := by omega
    have hItem := hAll d slices[d] sliceVals[d] (List.getElem?_eq_getElem hd) (List.getElem?_eq_getElem hd')
    rw [List.getElem?_eq_getElem hd, List.getElem?_eq_getElem hd', Option.bind_some, Option.bind_some]
    cases hs : slices[d] with
    | none =>
      simp only [hs, Except.ok.injEq] at hItem; rw [← hItem]; rfl
    | some e =>
      simp only [hs] at hItem
      cases hEv : evalPureInt fnEnv ρ e with
      | error _ => simp [hEv, Except.map] at hItem
      | ok v => simp only [hEv, Except.map, Except.ok.injEq] at hItem; rw [← hItem]; rfl
  · rw [List.getElem?_eq_none (by omega), List.getElem?_eq_none (by omega)]; rfl

theorem evalPureInt_of_isConstZero {fnEnv : PureExprEnv} {ρ : Env} {e : Expr} {v : Int}
    (h0 : isConstZero e = true) (hv : evalPureInt fnEnv ρ e = .ok v) : v = 0 := by
  have hEq := isConstZero_eq_iff.mp h0; subst hEq
  rw [evalPureInt_const, Except.ok.injEq] at hv; exact hv.symm

/-- Specification of `buildForwardTransform`: certifies all transform, emit-kind,
    `ExprSafe`, and coordinate-equation clauses of `AliasEdgeValid`. -/
theorem buildForwardTransform_spec {spec : PipelineSpec} {fp : FoldedPipeline} {af : AliasForest}
    (hfv : FoldedValid spec fp) (sf : SanitizedFunc) (inputIdx : Nat) (tr : AliasTransform)
    (hSf : sf ∈ fp.base.sanFuncs)
    (hBuild : buildForwardTransform fp af sf inputIdx = some tr) :
    ∃ (srcNode dstNode : BufferNode) (sinp : SanitizedFuncInput) (o : FuncOutput) (copyOp : Option CopyOpId),
      fp.base.findNode? sinp.orig.buffer = some srcNode ∧
      fp.base.findNode? o.buffer = some dstNode ∧
      sf.orig.kind = .copy copyOp tr.isPadded ∧
      sf.orig.outputs = [o] ∧
      sf.inputs[inputIdx]? = some sinp ∧
      tr.copyFunc = sf.orig.id ∧
      tr.inputIdx = inputIdx ∧
      tr.isForward = true ∧
      tr.isMultiInput = false ∧
      (tr.isPadded = false → decide (sf.inputs.length > 1) = false) ∧
      sinp.outputSlice.all Option.isNone = true ∧
      sinp.outputCrop.all isUnconstrainedInterval = true ∧
      tr.outputSlice = [] ∧
      tr.permutation.length = dstNode.expr.dims.length ∧
      tr.offsets.length = dstNode.expr.dims.length ∧
      tr.inheritFold.length = dstNode.expr.dims.length ∧
      (∀ off ∈ tr.offsets, ExprSafe (OkVarAtScope spec fp.base.resolved fp.base.sanitizer 0) off) ∧
      (match tr.emitKind with
       | .cropOnly noCrop =>
         dstNode.expr.dims.length = srcNode.expr.dims.length ∧
         isIdentityPerm dstNode.expr.dims.length tr.permutation = true ∧
         tr.offsets.all isConstZero = true ∧
         hasAnyFold fp srcNode.sym = false ∧
         (noCrop = true → ∀ rn, fp.base.findNode? (af.findRoot srcNode.sym) = some rn →
           rn.isInput = true ∨ rn.isConstant = true)
       | .transposeView perm noCrop =>
         tr.isPadded = false ∧
         perm = tr.permutation ∧
         dstNode.expr.dims.length = srcNode.expr.dims.length ∧
         isBijectivePerm dstNode.expr.dims.length perm = true ∧
         tr.offsets.all isConstZero = true ∧
         hasAnyFold fp srcNode.sym = false ∧
         (noCrop = true → ∀ rn, fp.base.findNode? (af.findRoot srcNode.sym) = some rn →
           rn.isInput = true ∨ rn.isConstant = true)
       | .shiftedMakeBuffer offs inh =>
         offs = tr.offsets ∧ inh = tr.inheritFold ∧
         dstNode.expr.dims.length = srcNode.expr.dims.length ∧
         isIdentityPerm dstNode.expr.dims.length tr.permutation = true ∧
         (∃ rn, fp.base.findNode? (af.findRoot srcNode.sym) = some rn ∧
           rn.isInput = false ∧ rn.isOutput = false ∧ rn.isConstant = false) ∧
         af.chainIsDiagonal srcNode.sym = true ∧
         (∀ d < dstNode.expr.dims.length,
           (inh.getD d false = true ↔ (fp.dimFoldAt srcNode.sym d).isSome = true) ∧
           (inh.getD d false = true → isConstZero (offs.getD d (.const 0)) = true))
       | .sliceView _ => False) ∧
      (∀ (fnEnv : PureExprEnv) (ρ : Env) (offVals : List Int) (sliceVals : List (Option Int)),
        tr.offsets.mapM (evalPureInt fnEnv ρ) = Except.ok offVals →
        ∀ (c : Coord),
          sinp.bounds.mapM (fun iv => match iv.min with
            | some e => evalPureInt fnEnv (bindOutputCoords ρ o.dims c) e
            | none => Except.error .outOfBounds) =
          Except.ok (evalEdgeMap tr srcNode.expr.dims.length offVals sliceVals c)) ∧
      (∀ (fnEnv : PureExprEnv) (ρ : Env) (outBox : Box) (inOptBox : List (Option Int × Option Int)),
        (∀ ob, spec.findBuffer? o.buffer = some ob → outBox.length = ob.dims.length) →
        evalFuncInputBounds fnEnv ρ sf.toFunc sinp.toFuncInput [outBox] = .ok inOptBox →
        ∃ offVals, tr.offsets.mapM (evalPureInt fnEnv ρ) = .ok offVals) := by
  have ha := hfv.base_valid
  have hv := ha.resolved_valid
  obtain ⟨hSfOrig, hSfLen, hSfInps, _, _⟩ := ha.sanFuncs_props sf hSf
  unfold buildForwardTransform at hBuild
  cases hk : sf.orig.kind with
  | call _ _ _ => simp [hk] at hBuild
  | copy copyOp isPadded =>
    cases hOuts : sf.orig.outputs with
    | nil => simp [hk, hOuts] at hBuild
    | cons o oRest =>
      cases oRest with
      | cons _ _ => simp [hk, hOuts] at hBuild
      | nil =>
        cases hInp : sf.inputs[inputIdx]? with
        | none => simp [hk, hOuts, hInp] at hBuild
        | some sinp =>
          simp only [hk, hOuts, hInp] at hBuild
          by_cases hMulti : (!isPadded && decide (sf.inputs.length > 1)) = true
          · simp [hMulti] at hBuild
          · simp only [hMulti, Bool.false_eq_true, ↓reduceIte] at hBuild
            by_cases hSl : sinp.outputSlice.any Option.isSome = true
            · simp [hSl] at hBuild
            · simp only [hSl, Bool.false_eq_true, ↓reduceIte] at hBuild
              by_cases hOC : (!sinp.outputCrop.all isUnconstrainedInterval) = true
              · simp [hOC] at hBuild
              · simp only [hOC, Bool.false_eq_true, ↓reduceIte] at hBuild
                cases hSrc : fp.base.findNode? sinp.orig.buffer with
                | none => simp [hSrc] at hBuild
                | some srcNode =>
                  cases hDst : fp.base.findNode? o.buffer with
                  | none => simp [hSrc, hDst] at hBuild
                  | some dstNode =>
                    simp only [hSrc, hDst] at hBuild
                    by_cases hRankBad : (o.dims.length != dstNode.expr.dims.length ||
                        srcNode.expr.dims.length != dstNode.expr.dims.length) = true
                    · simp [hRankBad] at hBuild
                    · simp only [hRankBad, Bool.false_eq_true, ↓reduceIte] at hBuild
                      have hRankEqs : o.dims.length = dstNode.expr.dims.length ∧
                          srcNode.expr.dims.length = dstNode.expr.dims.length := by
                        simp only [Bool.or_eq_true, bne_iff_ne, not_or, Decidable.not_not] at hRankBad
                        exact hRankBad
                      cases hAn : analyzeAffineCopyAxes srcNode.expr.dims.length o.dims sinp.bounds with
                      | none => simp [hAn] at hBuild
                      | some pairs =>
                        simp only [hAn, Option.map_eq_some_iff] at hBuild
                        rcases hBuild with ⟨ek, hEk, rfl⟩
                        obtain ⟨hSBLen, hPLenD, hPLenS, hPFsNd, hPAll⟩ := analyzeAffineCopyAxes_spec hAn
                        have hIdxLt : inputIdx < sf.orig.inputs.length := by
                          have := (List.getElem?_eq_some_iff.mp hInp).1; omega
                        obtain ⟨hOrigEq, _, _, _, _, _, _, _, _, hBoundsSafe, _, _, _⟩ :=
                          hSfInps inputIdx sinp sf.orig.inputs[inputIdx] hInp (List.getElem?_eq_getElem hIdxLt)
                        obtain ⟨_, _, hODimsNd, _⟩ :=
                          hv.funcs_outputs_valid sf.orig hSfOrig o (by rw [hOuts]; exact List.mem_cons_self)
                        -- Safety of all offsets.
                        have hOffSafe : ∀ off ∈ pairs.map Prod.snd,
                            ExprSafe (OkVarAtScope spec fp.base.resolved fp.base.sanitizer 0) off := by
                          intro off hMem
                          obtain ⟨⟨sd, off'⟩, hMemP, hEq⟩ := List.mem_map.mp hMem
                          dsimp only at hEq; subst hEq
                          obtain ⟨dst_d, hLt, hGet⟩ := List.getElem_of_mem hMemP
                          have hLtO : dst_d < o.dims.length := by omega
                          have hDv : o.dims[dst_d]? = some o.dims[dst_d] := List.getElem?_eq_getElem hLtO
                          have hPr : pairs[dst_d]? = some (sd, off') := by rw [List.getElem?_eq_getElem hLt, hGet]
                          obtain ⟨_, iv, lo, _, hIvGet, hMin, _, _, hEx⟩ := hPAll dst_d o.dims[dst_d] sd off' hDv hPr
                          have hLoSafe := (hBoundsSafe iv (List.mem_of_getElem? hIvGet)).1 lo hMin
                          have hProps := extractUnitShift?_props hEx
                          refine ⟨?_, ?_, fun v hv => ?_⟩
                          · exact (hProps.2.2 _ ⟨hLoSafe.1, hLoSafe.2.1, fun w hw => Or.inl (hLoSafe.2.2 w hw)⟩).1
                          · exact (hProps.2.2 _ ⟨hLoSafe.1, hLoSafe.2.1, fun w hw => Or.inl (hLoSafe.2.2 w hw)⟩).2.1
                          · exact hLoSafe.2.2 v (hProps.2.1 v hv)
                        -- Helper: evaluating `sinp.bounds[sd].min` for `pairs[dst_d] = (sd, off)`.
                        have hEvalOne : ∀ (fnEnv : PureExprEnv) (ρ : Env) (offVals : List Int) (c : Coord),
                            (pairs.map Prod.snd).mapM (evalPureInt fnEnv ρ) = Except.ok offVals →
                            ∀ (dst_d sd : Nat) (off : Expr),
                              dst_d < pairs.length → pairs[dst_d]? = some (sd, off) →
                              ∃ iv e, sinp.bounds[sd]? = some iv ∧ iv.min = some e ∧
                                evalPureInt fnEnv (bindOutputCoords ρ o.dims c) e =
                                  Except.ok (c.getD dst_d 0 + offVals.getD dst_d 0) := by
                          intro fnEnv ρ offVals c hOffM dst_d sd off hLt hPr
                          have hLtO : dst_d < o.dims.length := by omega
                          obtain ⟨_, iv, lo, _, hIvGet, hMin, _, _, hEx⟩ :=
                            hPAll dst_d o.dims[dst_d] sd off (List.getElem?_eq_getElem hLtO) hPr
                          obtain ⟨hOLen, hOAll⟩ := mapM_except_eq_ok_iff.mp hOffM
                          have hOffGet : (pairs.map Prod.snd)[dst_d]? = some off := by
                            rw [List.getElem?_map, hPr]; rfl
                          have hOvLt : dst_d < offVals.length := by simp at hOLen; omega
                          have hOffEv := hOAll dst_d off offVals[dst_d] hOffGet (List.getElem?_eq_getElem hOvLt)
                          have hLoSafe := (hBoundsSafe iv (List.mem_of_getElem? hIvGet)).1 lo hMin
                          have hEv := (extractUnitShift?_eval (fnEnv := fnEnv) (ρ := ρ) (c := c)
                            hODimsNd (List.getElem?_eq_getElem hLtO) hLoSafe.1 hLoSafe.2.1 hEx).1 offVals[dst_d] hOffEv
                          refine ⟨iv, lo, hIvGet, hMin, ?_⟩
                          simpa [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hOvLt] using hEv
                        -- Also surjectivity of `pairs.map Prod.fst` on `0 .. srcRank - 1`.
                        have hSurj : ∀ sd < srcNode.expr.dims.length,
                            ∃ dst_d < pairs.length, ∃ off, pairs[dst_d]? = some (sd, off) := by
                          intro sd hsd
                          have hFstLt : ∀ x ∈ pairs.map Prod.fst, x < srcNode.expr.dims.length := by
                            intro x hx
                            obtain ⟨⟨s, o'⟩, hmp, rfl⟩ := List.mem_map.mp hx
                            obtain ⟨i, hi, hgi⟩ := List.getElem_of_mem hmp
                            have hio : i < o.dims.length := by omega
                            exact (hPAll i o.dims[i] s o' (List.getElem?_eq_getElem hio) (by rw [List.getElem?_eq_getElem hi, hgi])).1
                          have hMem : sd ∈ pairs.map Prod.fst :=
                            mem_of_nodup_lt_length hPFsNd (by simp [hPLenS]) hFstLt sd hsd
                          obtain ⟨⟨s, off⟩, hmp, hEq⟩ := List.mem_map.mp hMem
                          dsimp only at hEq; subst hEq
                          obtain ⟨dst_d, hLt, hGet⟩ := List.getElem_of_mem hmp
                          exact ⟨dst_d, hLt, off, by rw [List.getElem?_eq_getElem hLt, hGet]⟩
                        have hSlAllNone : sinp.outputSlice.all Option.isNone = true := by
                          rw [List.all_eq_true]; intro s? hs?
                          cases s? with
                          | none => rfl
                          | some e => exfalso; exact hSl (List.any_eq_true.mpr ⟨some e, hs?, rfl⟩)
                        have hOCAllUncon : sinp.outputCrop.all isUnconstrainedInterval = true := by
                          cases h0 : sinp.outputCrop.all isUnconstrainedInterval <;> simp [h0] at hOC ⊢
                        have hNotMulti : isPadded = false → decide (sf.inputs.length > 1) = false := by
                          intro hp; cases h0 : decide (sf.inputs.length > 1) <;> simp [hp, h0] at hMulti ⊢
                        refine ⟨srcNode, dstNode, sinp, o, copyOp, hSrc, hDst, rfl, rfl, rfl,
                          rfl, rfl, rfl, rfl, hNotMulti, hSlAllNone, hOCAllUncon, rfl,
                          by simp [hPLenD, hRankEqs.1], by simp [hPLenD, hRankEqs.1],
                          by simp, hOffSafe, ?_, ?_, ?_⟩
                        -- Analyze the 3 branches of `ek`.
                        · split at hEk
                          · -- `.cropOnly rootIsExtReadOnly`
                            rename_i hC1
                            simp only [Option.some.injEq] at hEk; subst hEk
                            simp only [Bool.and_eq_true, Bool.not_eq_true'] at hC1
                            refine ⟨hRankEqs.2.symm, hC1.1.1, hC1.1.2, hC1.2, ?_⟩
                            intro hNoCrop rn hRn
                            simp only [hRn] at hNoCrop
                            exact Bool.or_eq_true _ _ |>.mp hNoCrop
                          · split at hEk
                            · -- `.transposeView perm rootIsExtReadOnly`
                              rename_i hC2
                              simp only [Option.some.injEq] at hEk; subst hEk
                              simp only [Bool.and_eq_true, Bool.not_eq_true'] at hC2
                              refine ⟨hC2.1.1.2, rfl, hRankEqs.2.symm, hC2.2, hC2.1.1.1.2, hC2.1.2, ?_⟩
                              intro hNoCrop rn hRn
                              simp only [hRn] at hNoCrop
                              exact Bool.or_eq_true _ _ |>.mp hNoCrop
                            · cases hRn : fp.base.findNode? (af.findRoot srcNode.sym) with
                              | none => simp [hRn] at hEk
                              | some rn =>
                                simp only [hRn] at hEk
                                split at hEk
                                · rename_i hC3
                                  simp only [Bool.and_eq_true, Bool.not_eq_true'] at hC3
                                  split at hEk
                                  · rename_i hFoldOffOk
                                    split at hEk
                                    · rename_i hC4
                                      simp only [Option.some.injEq] at hEk; subst hEk
                                      simp only [Bool.and_eq_true, Bool.not_eq_true'] at hC4
                                      exact ⟨hRankEqs.2.symm, hC3.1.1, hC4.1, hC4.2, fun h => by cases h⟩
                                    · simp only [Option.some.injEq] at hEk; subst hEk
                                      refine ⟨rfl, rfl, hRankEqs.2.symm, hC3.1.1,
                                        ⟨rn, rfl, hC3.1.2.1.1, hC3.1.2.1.2, hC3.1.2.2⟩, hC3.2, fun d hd => ?_⟩
                                      have hInhAt : ((List.range dstNode.expr.dims.length).map fun k => (fp.dimFoldAt srcNode.sym k).isSome).getD d false =
                                          (fp.dimFoldAt srcNode.sym d).isSome := by
                                        simp [List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_range hd]
                                      refine ⟨by rw [hInhAt], fun hInhT => ?_⟩
                                      have hAll := List.all_eq_true.mp hFoldOffOk d (List.mem_range.mpr hd)
                                      simp only [Bool.or_eq_true, Bool.not_eq_true'] at hAll
                                      rw [hInhT] at hAll
                                      exact hAll.resolve_left (by decide)
                                  · simp at hEk
                                · simp at hEk
                        · -- Coordinate equation across the 3 `ek` branches.
                          intro fnEnv ρ offVals sliceVals hOffM c
                          rw [mapM_except_eq_ok_iff]
                          refine ⟨by rw [evalEdgeMap_length]; exact hSBLen, ?_⟩
                          intro sd iv v hIv hV
                          have hSdLt : sd < srcNode.expr.dims.length := by
                            have := (List.getElem?_eq_some_iff.mp hIv).1; omega
                          obtain ⟨dst_d, hDstLt, off, hPr⟩ := hSurj sd hSdLt
                          obtain ⟨iv', lo, hIv', hMin, hEv⟩ := hEvalOne fnEnv ρ offVals c hOffM dst_d sd off hDstLt hPr
                          rw [hIv, Option.some.injEq] at hIv'; subst iv'
                          rw [hMin]; dsimp only; rw [hEv, Except.ok.injEq]
                          -- Compute `v` from `evalEdgeMap` for each branch of `ek`!
                          split at hEk
                          · -- `.cropOnly`
                            rename_i hC1
                            simp only [Option.some.injEq] at hEk; subst hEk
                            simp only [Bool.and_eq_true] at hC1
                            have ⟨_, hId⟩ := isIdentityPerm_spec hC1.1.1
                            have hPermAt : (pairs.map (fun p => some p.1))[dst_d]? = some (some sd) := by
                              rw [List.getElem?_map, hPr]; rfl
                            have hIdAt := hId dst_d (by omega)
                            rw [hPermAt] at hIdAt; simp at hIdAt; subst dst_d
                            have hOff0 : isConstZero off = true :=
                              List.all_eq_true.mp hC1.1.2 off (List.mem_of_getElem? (by rw [List.getElem?_map, hPr]; rfl))
                            obtain ⟨hOLen, hOAll⟩ := mapM_except_eq_ok_iff.mp hOffM
                            have hOvLt : sd < offVals.length := by simp at hOLen; omega
                            have hOffEv := hOAll sd off offVals[sd] (by rw [List.getElem?_map, hPr]; rfl) (List.getElem?_eq_getElem hOvLt)
                            have hVal0 := evalPureInt_of_isConstZero hOff0 hOffEv
                            have hV' : v = c.getD sd 0 := by
                              simp only [evalEdgeMap, List.getElem?_map, List.getElem?_range hSdLt, Option.map_some, Option.some.injEq] at hV
                              exact hV.symm
                            rw [hV']; simp only [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hOvLt, Option.getD_some, hVal0, Int.add_zero]
                          · split at hEk
                            · -- `.transposeView`
                              rename_i hC2
                              simp only [Option.some.injEq] at hEk; subst hEk
                              simp only [Bool.and_eq_true] at hC2
                              have hPermAt : (pairs.map (fun p => some p.1))[dst_d]? = some (some sd) := by
                                rw [List.getElem?_map, hPr]; rfl
                              have hFind := isBijectivePerm_find? hC2.2 hPermAt
                              have hOff0 : isConstZero off = true :=
                                List.all_eq_true.mp hC2.1.1.1.2 off (List.mem_of_getElem? (by rw [List.getElem?_map, hPr]; rfl))
                              obtain ⟨hOLen, hOAll⟩ := mapM_except_eq_ok_iff.mp hOffM
                              have hOvLt : dst_d < offVals.length := by simp at hOLen; omega
                              have hOffEv := hOAll dst_d off offVals[dst_d] (by rw [List.getElem?_map, hPr]; rfl) (List.getElem?_eq_getElem hOvLt)
                              have hVal0 := evalPureInt_of_isConstZero hOff0 hOffEv
                              have hV' : v = c.getD dst_d 0 := by
                                simp only [evalEdgeMap, List.getElem?_map, List.getElem?_range hSdLt, Option.map_some, hFind, Option.some.injEq] at hV
                                exact hV.symm
                              rw [hV']; simp only [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hOvLt, Option.getD_some, hVal0, Int.add_zero]
                            · cases hRn : fp.base.findNode? (af.findRoot srcNode.sym) with
                              | none => simp [hRn] at hEk
                              | some rn =>
                                simp only [hRn] at hEk
                                split at hEk
                                · rename_i hC3
                                  simp only [Bool.and_eq_true] at hC3
                                  have ⟨_, hId⟩ := isIdentityPerm_spec hC3.1.1
                                  have hPermAt : (pairs.map (fun p => some p.1))[dst_d]? = some (some sd) := by
                                    rw [List.getElem?_map, hPr]; rfl
                                  have hIdAt := hId dst_d (by omega)
                                  rw [hPermAt] at hIdAt; simp at hIdAt; subst dst_d
                                  split at hEk
                                  · split at hEk
                                    · rename_i hC4
                                      simp only [Option.some.injEq] at hEk; subst hEk
                                      simp only [Bool.and_eq_true] at hC4
                                      have hOff0 : isConstZero off = true :=
                                        List.all_eq_true.mp hC4.1 off (List.mem_of_getElem? (by rw [List.getElem?_map, hPr]; rfl))
                                      obtain ⟨hOLen, hOAll⟩ := mapM_except_eq_ok_iff.mp hOffM
                                      have hOvLt : sd < offVals.length := by simp at hOLen; omega
                                      have hOffEv := hOAll sd off offVals[sd] (by rw [List.getElem?_map, hPr]; rfl) (List.getElem?_eq_getElem hOvLt)
                                      have hVal0 := evalPureInt_of_isConstZero hOff0 hOffEv
                                      have hV' : v = c.getD sd 0 := by
                                        simp only [evalEdgeMap, List.getElem?_map, List.getElem?_range hSdLt, Option.map_some, Option.some.injEq] at hV
                                        exact hV.symm
                                      rw [hV']; simp only [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hOvLt, Option.getD_some, hVal0, Int.add_zero]
                                    · simp only [Option.some.injEq] at hEk; subst hEk
                                      have hV' : v = c.getD sd 0 + offVals.getD sd 0 := by
                                        simp only [evalEdgeMap, List.getElem?_map, List.getElem?_range hSdLt, Option.map_some, Option.some.injEq] at hV
                                        exact hV.symm
                                      exact hV'.symm
                                  · simp at hEk
                                · simp at hEk
                        · -- Offset evaluation completeness from `evalFuncInputBounds`.
                          intro fnEnv ρ outBox inOptBox hOBLen hEvIB
                          have hOutLen : outBox.length = dstNode.expr.dims.length := by
                            obtain ⟨bo, hfbo, _⟩ := hv.funcs_outputs_valid sf.orig hSfOrig o (by rw [hOuts]; simp)
                            have hboM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbo
                            obtain ⟨n', hF', _, hE', _⟩ := ha.nodes_complete bo hboM.1
                            rw [hboM.2, hDst, Option.some.injEq] at hF'; subst n'
                            rw [hE']; exact hOBLen bo hfbo
                          have hDB := collectOutputDimBounds_single_props (f := sf.toFunc) (o := o) hOuts sinp.outputSlice outBox
                          have hOffEvAll : ∀ off ∈ pairs.map Prod.snd, ∃ v : Int, evalPureInt fnEnv ρ off = .ok v := by
                            intro off hoff
                            obtain ⟨⟨sd, off'⟩, hMemP, hEq⟩ := List.mem_map.mp hoff
                            dsimp only at hEq; subst hEq
                            obtain ⟨dst_d, hDstLt, hPr⟩ := List.getElem_of_mem hMemP
                            have hLtO : dst_d < o.dims.length := by omega
                            obtain ⟨_, iv, lo, _, hIvGet, hMin, _, _, hEx⟩ :=
                              hPAll dst_d o.dims[dst_d] sd off' (List.getElem?_eq_getElem hLtO) (by rw [List.getElem?_eq_getElem hDstLt, hPr])
                            have hLoSafe := (hBoundsSafe iv (List.mem_of_getElem? hIvGet)).1 lo hMin
                            have hUnslEq : unslicedDim sinp.outputSlice dst_d = dst_d := unslicedDim_of_all_none hSlAllNone dst_d
                            have hDomX : (collectOutputDimBounds sf.toFunc sinp.outputSlice [outBox] o.dims[dst_d]).isSome = true :=
                              hDB.2 dst_d o.dims[dst_d] (List.getElem?_eq_getElem hLtO) (by rw [hUnslEq, hOutLen]; omega)
                            have hEvMin := evalFuncInputBounds_min_ok hEvIB hIvGet hMin
                            exact extractUnitShift?_evalExprBounds_ok hDomX hDB.1 hLoSafe.1 hLoSafe.2.1 hEx hEvMin
                          suffices ∀ (xs : List Expr), (∀ e ∈ xs, ∃ v : Int, evalPureInt fnEnv ρ e = .ok v) →
                              ∃ vs, xs.mapM (evalPureInt fnEnv ρ) = .ok vs from this (pairs.map Prod.snd) hOffEvAll
                          intro xs; induction xs with
                          | nil => intro _; exact ⟨[], rfl⟩
                          | cons x xr ih =>
                            intro hAll
                            obtain ⟨vx, hvx⟩ := hAll x List.mem_cons_self
                            obtain ⟨vr, hvr⟩ := ih (fun e he => hAll e (List.mem_cons_of_mem _ he))
                            exact ⟨vx :: vr, by simp [hvx, hvr, bind, Except.bind, pure, Except.pure]⟩

/-- Specification of `buildBackwardTransform`: certifies all transform, emit-kind,
    `ExprSafe`, and coordinate-equation clauses of `AliasEdgeValid`. -/
theorem buildBackwardTransform_spec {spec : PipelineSpec} {fp : FoldedPipeline} {af : AliasForest}
    (hfv : FoldedValid spec fp) (sf : SanitizedFunc) (inputIdx : Nat) (tr : AliasTransform)
    (hSf : sf ∈ fp.base.sanFuncs)
    (hBuild : buildBackwardTransform fp af sf inputIdx = some tr) :
    ∃ (srcNode dstNode : BufferNode) (sinp : SanitizedFuncInput) (o : FuncOutput) (copyOp : Option CopyOpId),
      fp.base.findNode? sinp.orig.buffer = some srcNode ∧
      fp.base.findNode? o.buffer = some dstNode ∧
      sf.orig.kind = .copy copyOp tr.isPadded ∧
      sf.orig.outputs = [o] ∧
      sf.inputs[inputIdx]? = some sinp ∧
      tr.copyFunc = sf.orig.id ∧
      tr.inputIdx = inputIdx ∧
      tr.isForward = false ∧
      tr.isMultiInput = (!tr.isPadded && decide (sf.inputs.length > 1)) ∧
      tr.outputSlice = sinp.outputSlice ∧
      tr.permutation.length = srcNode.expr.dims.length ∧
      tr.offsets.length = srcNode.expr.dims.length ∧
      tr.inheritFold.length = srcNode.expr.dims.length ∧
      (∀ off ∈ tr.offsets, ExprSafe (OkVarAtScope spec fp.base.resolved fp.base.sanitizer 0) off) ∧
      (∀ s? ∈ tr.outputSlice, ∀ e, s? = some e →
        ExprSafe (OkVarAtScope spec fp.base.resolved fp.base.sanitizer 0) e) ∧
      (match tr.emitKind with
       | .cropOnly noCrop =>
         noCrop = false ∧
         sinp.outputSlice.all Option.isNone = true ∧
         srcNode.expr.dims.length = dstNode.expr.dims.length ∧
         isIdentityPerm srcNode.expr.dims.length tr.permutation = true ∧
         tr.offsets.all isConstZero = true
       | .sliceView slices =>
         tr.isPadded = false ∧
         slices = sinp.outputSlice ∧
         slices.length ≤ dstNode.expr.dims.length ∧
         srcNode.expr.dims.length + slices.countP Option.isSome = dstNode.expr.dims.length ∧
         tr.offsets.all isConstZero = true ∧
         (∀ d < srcNode.expr.dims.length, tr.permutation[d]? = some (some (unslicedDim slices d)))
       | .transposeView perm noCrop =>
         noCrop = false ∧
         sinp.outputSlice.all Option.isNone = true ∧
         tr.isPadded = false ∧
         perm = tr.permutation ∧
         srcNode.expr.dims.length = dstNode.expr.dims.length ∧
         isBijectivePerm srcNode.expr.dims.length perm = true ∧
         tr.offsets.all isConstZero = true
       | .shiftedMakeBuffer offs inh =>
         offs = tr.offsets ∧ inh = tr.inheritFold ∧
         sinp.outputSlice.all Option.isNone = true ∧
         srcNode.expr.dims.length = dstNode.expr.dims.length ∧
         isIdentityPerm srcNode.expr.dims.length tr.permutation = true ∧
         (∃ rn, fp.base.findNode? (af.findRoot dstNode.sym) = some rn ∧
           rn.isInput = false ∧ rn.isOutput = false ∧ rn.isConstant = false) ∧
         af.chainIsDiagonal dstNode.sym = true ∧
         (∀ d < srcNode.expr.dims.length, inh.getD d false = false)) ∧
      (∀ (fnEnv : PureExprEnv) (ρ : Env) (offVals : List Int) (sliceVals : List (Option Int)),
        tr.offsets.mapM (evalPureInt fnEnv ρ) = Except.ok offVals →
        (tr.outputSlice.mapM (fun s? => match s? with
          | none => (Except.ok none : Except EvalError (Option Int))
          | some e => (evalPureInt fnEnv ρ e).map some)) = Except.ok sliceVals →
        (∀ (c : Coord),
          let cP := evalEdgeMap tr dstNode.expr.dims.length offVals sliceVals c
          sinp.bounds.mapM (fun iv => match iv.min with
            | some e => evalPureInt fnEnv (bindOutputCoords ρ o.dims (dropSlicedCoords sinp.outputSlice cP)) e
            | none => Except.error .outOfBounds) =
          Except.ok ((List.range srcNode.expr.dims.length).map fun d => c.getD d 0)) ∧
        (∀ (cP cSrc : Coord),
          (∀ d v, sliceVals[d]? = some (some v) → cP.getD d 0 = v) →
          sinp.bounds.mapM (fun iv => match iv.min with
            | some e => evalPureInt fnEnv (bindOutputCoords ρ o.dims (dropSlicedCoords sinp.outputSlice cP)) e
            | none => Except.error .outOfBounds) = Except.ok cSrc →
          evalEdgeMap tr dstNode.expr.dims.length offVals sliceVals cSrc =
            (List.range dstNode.expr.dims.length).map fun d => cP.getD d 0)) ∧
      (∀ (fnEnv : PureExprEnv) (ρ : Env) (outBox : Box) (inOptBox : List (Option Int × Option Int)),
        (∀ ob, spec.findBuffer? o.buffer = some ob → outBox.length = ob.dims.length) →
        evalFuncInputBounds fnEnv ρ sf.toFunc sinp.toFuncInput [outBox] = .ok inOptBox →
        ∃ offVals, tr.offsets.mapM (evalPureInt fnEnv ρ) = .ok offVals) := by
  have ha := hfv.base_valid
  have hv := ha.resolved_valid
  obtain ⟨hSfOrig, hSfLen, hSfInps, _, _⟩ := ha.sanFuncs_props sf hSf
  unfold buildBackwardTransform at hBuild
  cases hk : sf.orig.kind with
  | call _ _ _ => simp [hk] at hBuild
  | copy copyOp isPadded =>
    cases hOuts : sf.orig.outputs with
    | nil => simp [hk, hOuts] at hBuild
    | cons o oRest =>
      cases oRest with
      | cons _ _ => simp [hk, hOuts] at hBuild
      | nil =>
        cases hInp : sf.inputs[inputIdx]? with
        | none => simp [hk, hOuts, hInp] at hBuild
        | some sinp =>
          simp only [hk, hOuts, hInp] at hBuild
          cases hSrc : fp.base.findNode? sinp.orig.buffer with
          | none => simp [hSrc] at hBuild
          | some srcNode =>
            cases hDst : fp.base.findNode? o.buffer with
            | none => simp [hSrc, hDst] at hBuild
            | some dstNode =>
              simp only [hSrc, hDst] at hBuild
              by_cases hODBad : (o.dims.length != srcNode.expr.dims.length) = true
              · simp [hODBad] at hBuild
              · simp only [hODBad, Bool.false_eq_true, ↓reduceIte] at hBuild
                have hODLen : o.dims.length = srcNode.expr.dims.length := by
                  simp only [bne_iff_ne, Decidable.not_not] at hODBad; exact hODBad
                by_cases hSlBad : (sinp.outputSlice.any Option.isSome &&
                    (srcNode.expr.dims.length + sinp.outputSlice.countP Option.isSome != dstNode.expr.dims.length ||
                     isPadded)) = true
                · simp [hSlBad] at hBuild
                · simp only [hSlBad, Bool.false_eq_true, ↓reduceIte] at hBuild
                  by_cases hNoSlBad : (!sinp.outputSlice.any Option.isSome &&
                      srcNode.expr.dims.length != dstNode.expr.dims.length) = true
                  · simp [hNoSlBad] at hBuild
                  · simp only [hNoSlBad, Bool.false_eq_true, ↓reduceIte] at hBuild
                    cases hAn : analyzeAffineCopyAxes srcNode.expr.dims.length o.dims sinp.bounds with
                    | none => simp [hAn] at hBuild
                    | some pairs =>
                      simp only [hAn] at hBuild
                      cases hInv : (List.range srcNode.expr.dims.length).mapM (fun sd =>
                          match (pairs.zipIdx).find? (fun ((s, _), _) => s == sd) with
                          | some ((_, off), dst_d) =>
                            let od := unslicedDim sinp.outputSlice dst_d
                            if od < dstNode.expr.dims.length then some (od, simpNegOff off) else none
                          | none => none) with
                      | none => simp [hInv] at hBuild
                      | some invPairs =>
                        simp only [hInv, Option.map_eq_some_iff] at hBuild
                        rcases hBuild with ⟨ek, hEk, rfl⟩
                        obtain ⟨hSBLen, hPLenD, hPLenS, hPFsNd, hPAll⟩ := analyzeAffineCopyAxes_spec hAn
                        obtain ⟨hInvLen0, hInvAll⟩ := mapM_option_eq_some_iff.mp hInv
                        simp only [List.length_range] at hInvLen0
                        have hIdxLt : inputIdx < sf.orig.inputs.length := by
                          have := (List.getElem?_eq_some_iff.mp hInp).1; omega
                        obtain ⟨_, _, _, _, _, _, _, _, hOSSafe, hBoundsSafe, _, _, _⟩ :=
                          hSfInps inputIdx sinp sf.orig.inputs[inputIdx] hInp (List.getElem?_eq_getElem hIdxLt)
                        obtain ⟨_, _, hODimsNd, _⟩ :=
                          hv.funcs_outputs_valid sf.orig hSfOrig o (by rw [hOuts]; exact List.mem_cons_self)
                        -- For every `sd < srcRank`, `invPairs[sd]` comes from a matching `pairs[dst_d] = (sd, off)`.
                        have hInvSpec : ∀ (sd : Nat), sd < srcNode.expr.dims.length →
                            ∃ (dst_d : Nat) (off : Expr),
                              dst_d < pairs.length ∧
                              pairs[dst_d]? = some (sd, off) ∧
                              invPairs[sd]? = some (unslicedDim sinp.outputSlice dst_d, simpNegOff off) ∧
                              unslicedDim sinp.outputSlice dst_d < dstNode.expr.dims.length := by
                          intro sd hsd
                          have hsdI : sd < invPairs.length := by omega
                          have hItem := hInvAll sd sd invPairs[sd] (List.getElem?_range hsd) (List.getElem?_eq_getElem hsdI)
                          dsimp only at hItem
                          cases hFind : (pairs.zipIdx).find? (fun ((s, _), _) => s == sd) with
                          | none => simp [hFind] at hItem
                          | some hit =>
                            rcases hit with ⟨⟨s, off⟩, dst_d⟩
                            have hBeq := List.find?_some hFind
                            simp only [beq_iff_eq] at hBeq; subst s
                            have hMem := List.mem_of_find?_eq_some hFind
                            obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hMem
                            have hk' : k < pairs.length := by simpa using hk
                            rw [List.getElem_zipIdx, Prod.mk.injEq] at hgk
                            rcases hgk with ⟨hPk, hK⟩; simp at hK; subst hK
                            simp only [hFind] at hItem
                            by_cases hOdLt : unslicedDim sinp.outputSlice k < dstNode.expr.dims.length
                            · simp only [hOdLt, ↓reduceIte, Option.some.injEq] at hItem
                              exact ⟨k, off, hk', by rw [List.getElem?_eq_getElem hk', hPk],
                                by rw [List.getElem?_eq_getElem hsdI, ← hItem], hOdLt⟩
                            · simp [hOdLt] at hItem
                        -- Safety of `offsets` and `outputSlice`.
                        have hOffSafe : ∀ off ∈ invPairs.map Prod.snd,
                            ExprSafe (OkVarAtScope spec fp.base.resolved fp.base.sanitizer 0) off := by
                          intro off hMem
                          obtain ⟨⟨od, off'⟩, hmp, hEq⟩ := List.mem_map.mp hMem
                          dsimp only at hEq; subst hEq
                          obtain ⟨sd, hsdI, hGet⟩ := List.getElem_of_mem hmp
                          obtain ⟨dst_d, off0, hDstLt, hPr, hInvAt, _⟩ := hInvSpec sd (by omega)
                          rw [List.getElem?_eq_getElem hsdI, hGet, Option.some.injEq, Prod.mk.injEq] at hInvAt
                          rcases hInvAt with ⟨_, rfl⟩
                          have hLtO : dst_d < o.dims.length := by omega
                          obtain ⟨_, iv, lo, _, hIvGet, hMin, _, _, hEx⟩ :=
                            hPAll dst_d o.dims[dst_d] sd off0 (List.getElem?_eq_getElem hLtO) hPr
                          have hLoSafe := (hBoundsSafe iv (List.mem_of_getElem? hIvGet)).1 lo hMin
                          have hProps := extractUnitShift?_props hEx
                          apply simpNegOff_safe
                          refine ⟨?_, ?_, fun v hv => ?_⟩
                          · exact (hProps.2.2 _ ⟨hLoSafe.1, hLoSafe.2.1, fun w hw => Or.inl (hLoSafe.2.2 w hw)⟩).1
                          · exact (hProps.2.2 _ ⟨hLoSafe.1, hLoSafe.2.1, fun w hw => Or.inl (hLoSafe.2.2 w hw)⟩).2.1
                          · exact hLoSafe.2.2 v (hProps.2.1 v hv)
                        have hSlSafe : ∀ s? ∈ sinp.outputSlice, ∀ e, s? = some e →
                            ExprSafe (OkVarAtScope spec fp.base.resolved fp.base.sanitizer 0) e := by
                          intro s? hs? e he; subst he
                          have hPure : isPureExpr e = true := by
                            suffices ∀ (xs : List (Option Expr)), isPureExprOptList xs = true → some e ∈ xs → isPureExpr e = true from
                              this sinp.outputSlice hOSSafe.1 hs?
                            intro xs; induction xs with
                            | nil => simp
                            | cons x xr ih =>
                              intro hp hm
                              cases x with
                              | none =>
                                rcases List.mem_cons.mp hm with h1 | h2
                                · cases h1
                                · exact ih hp h2
                              | some x' =>
                                simp only [isPureExprOptList, Bool.and_eq_true] at hp
                                rcases List.mem_cons.mp hm with h1 | h2
                                · cases h1; exact hp.1
                                · exact ih hp.2 h2
                          have hNoBf : exprHasNoBufField e = true := by
                            suffices ∀ (xs : List (Option Expr)), exprHasNoBufFieldOptList xs = true → some e ∈ xs → exprHasNoBufField e = true from
                              this sinp.outputSlice hOSSafe.2.1 hs?
                            intro xs; induction xs with
                            | nil => simp
                            | cons x xr ih =>
                              intro hp hm
                              cases x with
                              | none =>
                                rcases List.mem_cons.mp hm with h1 | h2
                                · cases h1
                                · exact ih hp h2
                              | some x' =>
                                simp only [exprHasNoBufFieldOptList, Bool.and_eq_true] at hp
                                rcases List.mem_cons.mp hm with h1 | h2
                                · cases h1; exact hp.1
                                · exact ih hp.2 h2
                          refine ⟨hPure, hNoBf, fun v hv => hOSSafe.2.2 v ?_⟩
                          suffices ∀ (xs : List (Option Expr)), some e ∈ xs → exprMentionsVarOptList v xs = true from
                            this sinp.outputSlice hs?
                          intro xs; induction xs with
                          | nil => simp
                          | cons x xr ih =>
                            intro hm
                            cases x with
                            | none =>
                              rcases List.mem_cons.mp hm with h1 | h2
                              · cases h1
                              · exact ih h2
                            | some x' =>
                              simp only [exprMentionsVarOptList, Bool.or_eq_true]
                              rcases List.mem_cons.mp hm with h1 | h2
                              · cases h1; exact Or.inl hv
                              · exact Or.inr (ih h2)
                        -- Helper for evaluating `sinp.bounds[sd].min` at any `cUnsl`.
                        have hEvalOne : ∀ (fnEnv : PureExprEnv) (ρ : Env) (offVals : List Int) (cUnsl : Coord),
                            (invPairs.map Prod.snd).mapM (evalPureInt fnEnv ρ) = Except.ok offVals →
                            ∀ (sd dst_d : Nat) (off : Expr),
                              sd < srcNode.expr.dims.length → dst_d < pairs.length →
                              pairs[dst_d]? = some (sd, off) →
                              invPairs[sd]? = some (unslicedDim sinp.outputSlice dst_d, simpNegOff off) →
                              ∃ iv e, sinp.bounds[sd]? = some iv ∧ iv.min = some e ∧
                                evalPureInt fnEnv (bindOutputCoords ρ o.dims cUnsl) e =
                                  Except.ok (cUnsl.getD dst_d 0 + (-offVals.getD sd 0)) := by
                          intro fnEnv ρ offVals cUnsl hOffM sd dst_d off hSdLt hDstLt hPr hInvAt
                          have hLtO : dst_d < o.dims.length := by omega
                          obtain ⟨_, iv, lo, _, hIvGet, hMin, _, _, hEx⟩ :=
                            hPAll dst_d o.dims[dst_d] sd off (List.getElem?_eq_getElem hLtO) hPr
                          have hLoSafe := (hBoundsSafe iv (List.mem_of_getElem? hIvGet)).1 lo hMin
                          have hOff0Pure : isPureExpr off = true :=
                            ((extractUnitShift?_props hEx).2.2 _ ⟨hLoSafe.1, hLoSafe.2.1, fun _ _ => Or.inl trivial⟩).1
                          obtain ⟨hOLen, hOAll⟩ := mapM_except_eq_ok_iff.mp hOffM
                          have hOvLt : sd < offVals.length := by simp at hOLen; omega
                          have hOffGet : (invPairs.map Prod.snd)[sd]? = some (simpNegOff off) := by
                            rw [List.getElem?_map, hInvAt]; rfl
                          have hOffNegEv := hOAll sd (simpNegOff off) offVals[sd] hOffGet (List.getElem?_eq_getElem hOvLt)
                          have hOffPosEv := simpNegOff_eval_inv hOff0Pure hOffNegEv
                          have hEv := (extractUnitShift?_eval (fnEnv := fnEnv) (ρ := ρ) (c := cUnsl)
                            hODimsNd (List.getElem?_eq_getElem hLtO) hLoSafe.1 hLoSafe.2.1 hEx).1 (-offVals[sd]) hOffPosEv
                          refine ⟨iv, lo, hIvGet, hMin, ?_⟩
                          simpa [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hOvLt] using hEv
                        refine ⟨srcNode, dstNode, sinp, o, copyOp, hSrc, hDst, rfl, rfl, rfl,
                          rfl, rfl, rfl, rfl, rfl, by simp [hInvLen0], by simp [hInvLen0], by simp,
                          hOffSafe, hSlSafe, ?_, ?_, ?_⟩
                        -- Analyze `ek` branches.
                        · by_cases hHasSl : sinp.outputSlice.any Option.isSome = true
                          · simp only [hHasSl, ↓reduceIte] at hEk hSlBad
                            simp only [Bool.true_and, Bool.or_eq_true, bne_iff_ne, not_or, Decidable.not_not] at hSlBad
                            split at hEk
                            · rename_i hCond
                              simp only [Option.some.injEq] at hEk; subst hEk
                              simp only [Bool.and_eq_true, List.all_eq_true, List.mem_range, beq_iff_eq, decide_eq_true_eq] at hCond
                              exact ⟨by cases isPadded <;> simp at hSlBad ⊢, rfl, hCond.2, hSlBad.1,
                                List.all_eq_true.mpr hCond.1.2, hCond.1.1⟩
                            · simp at hEk
                          · simp only [hHasSl, Bool.false_eq_true, ↓reduceIte] at hEk
                            have hAllNone0 : sinp.outputSlice.all Option.isNone = true := by
                              rw [List.all_eq_true]; intro s? hs?
                              cases s? with
                              | none => rfl
                              | some e => exfalso; exact hHasSl (List.any_eq_true.mpr ⟨some e, hs?, rfl⟩)
                            have hRankEq : srcNode.expr.dims.length = dstNode.expr.dims.length := by
                              have hF : sinp.outputSlice.any Option.isSome = false := by
                                cases h0 : sinp.outputSlice.any Option.isSome <;> simp [h0] at hHasSl ⊢
                              simp only [hF, Bool.not_false, Bool.true_and, bne_iff_ne, Decidable.not_not] at hNoSlBad
                              exact hNoSlBad
                            split at hEk
                            · rename_i hC1
                              simp only [Option.some.injEq] at hEk; subst hEk
                              simp only [Bool.and_eq_true] at hC1
                              exact ⟨rfl, hAllNone0, hRankEq, hRankEq ▸ hC1.1, hC1.2⟩
                            · split at hEk
                              · rename_i hC2
                                simp only [Option.some.injEq] at hEk; subst hEk
                                simp only [Bool.and_eq_true, Bool.not_eq_true'] at hC2
                                exact ⟨rfl, hAllNone0, hC2.1.2, rfl, hRankEq, hRankEq ▸ hC2.2, hC2.1.1.2⟩
                              · cases hRn : fp.base.findNode? (af.findRoot dstNode.sym) with
                                | none => simp [hRn] at hEk
                                | some rn =>
                                  simp only [hRn] at hEk
                                  split at hEk
                                  · rename_i hC3
                                    simp only [Option.some.injEq] at hEk; subst hEk
                                    simp only [Bool.and_eq_true, Bool.not_eq_true'] at hC3
                                    exact ⟨rfl, rfl, hAllNone0, hRankEq, hRankEq ▸ hC3.1.1,
                                      ⟨rn, rfl, hC3.1.2.1.1, hC3.1.2.1.2, hC3.1.2.2⟩, hC3.2,
                                      fun d hd => by simp [List.getD_eq_getElem?_getD, hd]⟩
                                  · simp at hEk
                        · -- Coordinate equations (both directions) across all 4 `ek` branches.
                          intro fnEnv ρ offVals sliceVals hOffM hSlM
                          constructor
                          · intro c
                            rw [mapM_except_eq_ok_iff]
                            refine ⟨by simp [hSBLen], ?_⟩
                            intro sd iv v hIv hV
                            have hSdLt : sd < srcNode.expr.dims.length := by
                              have := (List.getElem?_eq_some_iff.mp hIv).1; omega
                            have hVEq : v = c.getD sd 0 := by
                              simp only [List.getElem?_map, List.getElem?_range hSdLt, Option.map_some, Option.some.injEq] at hV
                              exact hV.symm
                            subst hVEq
                            obtain ⟨dst_d, off, hDstLt, hPr, hInvAt, hOdLt⟩ := hInvSpec sd hSdLt
                            let trB : AliasTransform :=
                              { copyFunc := sf.orig.id, inputIdx := inputIdx, isForward := false, isPadded := isPadded,
                                isMultiInput := !isPadded && decide (sf.inputs.length > 1), emitKind := ek,
                                permutation := invPairs.map (fun p => some p.1),
                                scales := List.replicate srcNode.expr.dims.length 1,
                                offsets := invPairs.map Prod.snd,
                                outputSlice := sinp.outputSlice,
                                inheritFold := List.replicate srcNode.expr.dims.length false }
                            obtain ⟨iv', lo, hIv', hMin, hEv⟩ := hEvalOne fnEnv ρ offVals
                              (dropSlicedCoords sinp.outputSlice (evalEdgeMap trB dstNode.expr.dims.length offVals sliceVals c))
                              hOffM sd dst_d off hSdLt hDstLt hPr hInvAt
                            rw [hIv, Option.some.injEq] at hIv'; subst iv'
                            change (match iv.min with
                              | some e => evalPureInt fnEnv (bindOutputCoords ρ o.dims
                                  (dropSlicedCoords sinp.outputSlice (evalEdgeMap trB dstNode.expr.dims.length offVals sliceVals c))) e
                              | none => Except.error .outOfBounds) = Except.ok (c.getD sd 0)
                            rw [hMin]; dsimp only; rw [hEv, Except.ok.injEq]
                            dsimp only [trB]
                            by_cases hHasSl : sinp.outputSlice.any Option.isSome = true
                            · simp only [hHasSl, ↓reduceIte] at hEk hSlBad
                              simp only [Bool.true_and, Bool.or_eq_true, bne_iff_ne, not_or, Decidable.not_not] at hSlBad
                              split at hEk
                              · rename_i hCond
                                simp only [Option.some.injEq] at hEk; subst hEk
                                simp only [Bool.and_eq_true, List.all_eq_true, List.mem_range, beq_iff_eq, decide_eq_true_eq] at hCond
                                have hPermSd := hCond.1.1 sd hSdLt
                                rw [List.getElem?_map, hInvAt] at hPermSd
                                simp only [Option.map_some, Option.some.injEq] at hPermSd
                                have hDstEq : dst_d = sd := unslicedDim_injective sinp.outputSlice hPermSd
                                subst dst_d
                                obtain ⟨hLenS, hMatchS⟩ := mapM_optExpr_isSome_match hSlM
                                have hDrop := dropSlicedCoords_evalEdgeMap_sliceView hLenS hMatchS hSlBad.1 hCond.2 c
                                have hOff0 : isConstZero (simpNegOff off) = true :=
                                  hCond.1.2 (simpNegOff off) (List.mem_of_getElem? (by rw [List.getElem?_map, hInvAt]; rfl))
                                obtain ⟨hOLen, hOAll⟩ := mapM_except_eq_ok_iff.mp hOffM
                                have hOvLt : sd < offVals.length := by simp at hOLen; omega
                                have hOffEv := hOAll sd (simpNegOff off) offVals[sd] (by rw [List.getElem?_map, hInvAt]; rfl) (List.getElem?_eq_getElem hOvLt)
                                have hVal0 := evalPureInt_of_isConstZero hOff0 hOffEv
                                simp only [evalEdgeMap, hDrop, List.getD_eq_getElem?_getD,
                                  List.getElem?_map, List.getElem?_range hSdLt, Option.map_some,
                                  List.getElem?_eq_getElem hOvLt, Option.getD_some]
                                rw [hVal0]; omega
                              · simp at hEk
                            · simp only [hHasSl, Bool.false_eq_true, ↓reduceIte] at hEk
                              have hAllNone : sinp.outputSlice.all Option.isNone = true := by
                                rw [List.all_eq_true]
                                intro s? hs?
                                cases s? with
                                | none => rfl
                                | some e =>
                                  exfalso; apply hHasSl
                                  exact List.any_eq_true.mpr ⟨some e, hs?, rfl⟩
                              have hRankEq : srcNode.expr.dims.length = dstNode.expr.dims.length := by
                                have hF : sinp.outputSlice.any Option.isSome = false := by
                                  cases h0 : sinp.outputSlice.any Option.isSome <;> simp [h0] at hHasSl ⊢
                                simp only [hF, Bool.not_false, Bool.true_and, bne_iff_ne, Decidable.not_not] at hNoSlBad
                                exact hNoSlBad
                              have hUnslEq : unslicedDim sinp.outputSlice dst_d = dst_d :=
                                unslicedDim_of_all_none hAllNone dst_d
                              rw [hUnslEq] at hInvAt hOdLt
                              rw [dropSlicedCoords_of_all_none_alias _ hAllNone]
                              split at hEk
                              · -- `.cropOnly false`
                                rename_i hC1
                                simp only [Option.some.injEq] at hEk; subst hEk
                                simp only [Bool.and_eq_true] at hC1
                                have ⟨_, hId⟩ := isIdentityPerm_spec hC1.1
                                have hIdAt := hId sd (by omega)
                                rw [List.getElem?_map, hInvAt] at hIdAt; simp at hIdAt; subst dst_d
                                have hOff0 : isConstZero (simpNegOff off) = true :=
                                  List.all_eq_true.mp hC1.2 _ (List.mem_of_getElem? (by rw [List.getElem?_map, hInvAt]; rfl))
                                obtain ⟨hOLen, hOAll⟩ := mapM_except_eq_ok_iff.mp hOffM
                                have hOvLt : sd < offVals.length := by simp at hOLen; omega
                                have hOffEv := hOAll sd (simpNegOff off) offVals[sd] (by rw [List.getElem?_map, hInvAt]; rfl) (List.getElem?_eq_getElem hOvLt)
                                have hVal0 := evalPureInt_of_isConstZero hOff0 hOffEv
                                simp only [evalEdgeMap, List.getD_eq_getElem?_getD,
                                  List.getElem?_map, List.getElem?_range (by omega : sd < dstNode.expr.dims.length),
                                  Option.map_some, List.getElem?_eq_getElem hOvLt, Option.getD_some, hVal0]
                                omega
                              · split at hEk
                                · -- `.transposeView perm false`
                                  rename_i hC2
                                  simp only [Option.some.injEq] at hEk; subst hEk
                                  simp only [Bool.and_eq_true] at hC2
                                  have hPermAt : (invPairs.map (fun p => some p.1))[sd]? = some (some dst_d) := by
                                    rw [List.getElem?_map, hInvAt]; rfl
                                  have hFind := isBijectivePerm_find? hC2.2 hPermAt
                                  have hOff0 : isConstZero (simpNegOff off) = true :=
                                    List.all_eq_true.mp hC2.1.1.2 _ (List.mem_of_getElem? (by rw [List.getElem?_map, hInvAt]; rfl))
                                  obtain ⟨hOLen, hOAll⟩ := mapM_except_eq_ok_iff.mp hOffM
                                  have hOvLt : sd < offVals.length := by simp at hOLen; omega
                                  have hOffEv := hOAll sd (simpNegOff off) offVals[sd] (by rw [List.getElem?_map, hInvAt]; rfl) (List.getElem?_eq_getElem hOvLt)
                                  have hVal0 := evalPureInt_of_isConstZero hOff0 hOffEv
                                  simp only [evalEdgeMap, List.getD_eq_getElem?_getD,
                                    List.getElem?_map, List.getElem?_range hOdLt,
                                    Option.map_some, hFind, List.getElem?_eq_getElem hOvLt, Option.getD_some, hVal0]
                                  omega
                                · cases hRn : fp.base.findNode? (af.findRoot dstNode.sym) with
                                  | none => simp [hRn] at hEk
                                  | some rn =>
                                    simp only [hRn] at hEk
                                    split at hEk
                                    · -- `.shiftedMakeBuffer`
                                      rename_i hC3
                                      simp only [Option.some.injEq] at hEk; subst hEk
                                      simp only [Bool.and_eq_true] at hC3
                                      have ⟨_, hId⟩ := isIdentityPerm_spec hC3.1.1
                                      have hIdAt := hId sd (by omega)
                                      rw [List.getElem?_map, hInvAt] at hIdAt; simp at hIdAt; subst dst_d
                                      simp only [evalEdgeMap, List.getD_eq_getElem?_getD,
                                        List.getElem?_map, List.getElem?_range (by omega : sd < dstNode.expr.dims.length),
                                        Option.map_some, Option.getD_some]
                                      omega
                                    · simp at hEk
                          · -- Reverse direction: `sinp.bounds` at `cP` gives `cSrc`, so `evalEdgeMap ... cSrc = canonCoord dstRank cP`!
                            intro cP cSrc hSliceMat hSrcEv
                            obtain ⟨hSrcLen, hSrcAll⟩ := mapM_except_eq_ok_iff.mp hSrcEv
                            have hCSrcAt : ∀ sd dst_d off, sd < srcNode.expr.dims.length → dst_d < pairs.length →
                                pairs[dst_d]? = some (sd, off) →
                                invPairs[sd]? = some (unslicedDim sinp.outputSlice dst_d, simpNegOff off) →
                                cSrc.getD sd 0 = (dropSlicedCoords sinp.outputSlice cP).getD dst_d 0 + (-offVals.getD sd 0) := by
                              intro sd dst_d off hSdLt hDstLt hPr hInvAt
                              obtain ⟨iv', lo, hIv', hMin, hEv⟩ := hEvalOne fnEnv ρ offVals
                                (dropSlicedCoords sinp.outputSlice cP) hOffM sd dst_d off hSdLt hDstLt hPr hInvAt
                              have hSdC : sd < cSrc.length := by omega
                              have hAt := hSrcAll sd iv' cSrc[sd] hIv' (List.getElem?_eq_getElem hSdC)
                              rw [hMin] at hAt; dsimp only at hAt
                              rw [hEv, Except.ok.injEq] at hAt
                              simpa [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hSdC] using hAt.symm
                            by_cases hHasSl : sinp.outputSlice.any Option.isSome = true
                            · simp only [hHasSl, ↓reduceIte] at hEk hSlBad
                              simp only [Bool.true_and, Bool.or_eq_true, bne_iff_ne, not_or, Decidable.not_not] at hSlBad
                              split at hEk
                              · rename_i hCond
                                simp only [Option.some.injEq] at hEk; subst hEk
                                simp only [Bool.and_eq_true, List.all_eq_true, List.mem_range, beq_iff_eq, decide_eq_true_eq] at hCond
                                obtain ⟨hLenS, hMatchS⟩ := mapM_optExpr_isSome_match hSlM
                                unfold evalEdgeMap; dsimp only
                                apply evalEdgeMap_ins_of_dropSlicedCoords hLenS hMatchS hCond.2 hSliceMat
                                intro sd hsd
                                dsimp only at hsd
                                have hSdLt : sd < srcNode.expr.dims.length := by omega
                                obtain ⟨dst_d, off, hDstLt, hPr, hInvAt, _⟩ := hInvSpec sd hSdLt
                                have hPermSd := hCond.1.1 sd hSdLt
                                rw [List.getElem?_map, hInvAt] at hPermSd
                                simp only [Option.map_some, Option.some.injEq] at hPermSd
                                have hDstEq : dst_d = sd := unslicedDim_injective sinp.outputSlice hPermSd
                                subst dst_d
                                have hOff0 : isConstZero (simpNegOff off) = true :=
                                  hCond.1.2 (simpNegOff off) (List.mem_of_getElem? (by rw [List.getElem?_map, hInvAt]; rfl))
                                obtain ⟨hOLen, hOAll⟩ := mapM_except_eq_ok_iff.mp hOffM
                                have hOvLt : sd < offVals.length := by simp at hOLen; omega
                                have hVal0 := evalPureInt_of_isConstZero hOff0
                                  (hOAll sd (simpNegOff off) offVals[sd] (by rw [List.getElem?_map, hInvAt]; rfl) (List.getElem?_eq_getElem hOvLt))
                                have hCS := hCSrcAt sd sd off hSdLt hDstLt hPr hInvAt
                                rw [hCS]; simp [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hOvLt, hVal0]
                              · simp at hEk
                            · simp only [hHasSl, Bool.false_eq_true, ↓reduceIte] at hEk
                              have hAllNone : sinp.outputSlice.all Option.isNone = true := by
                                rw [List.all_eq_true]; intro s? hs?
                                cases s? with | none => rfl | some e => exfalso; exact hHasSl (List.any_eq_true.mpr ⟨some e, hs?, rfl⟩)
                              have hRankEq : srcNode.expr.dims.length = dstNode.expr.dims.length := by
                                have hF : sinp.outputSlice.any Option.isSome = false := by
                                  cases h0 : sinp.outputSlice.any Option.isSome <;> simp [h0] at hHasSl ⊢
                                simp only [hF, Bool.not_false, Bool.true_and, bne_iff_ne, Decidable.not_not] at hNoSlBad
                                exact hNoSlBad
                              have hDropP := dropSlicedCoords_of_all_none_alias cP hAllNone
                              split at hEk
                              · -- `.cropOnly false`
                                rename_i hC1
                                simp only [Option.some.injEq] at hEk; subst hEk
                                simp only [Bool.and_eq_true] at hC1
                                unfold evalEdgeMap; dsimp only
                                apply List.map_congr_left; intro sd hsd
                                rw [List.mem_range] at hsd
                                have hSdLt : sd < srcNode.expr.dims.length := by omega
                                obtain ⟨dst_d, off, hDstLt, hPr, hInvAt, _⟩ := hInvSpec sd hSdLt
                                have hUnslEq : unslicedDim sinp.outputSlice dst_d = dst_d := unslicedDim_of_all_none hAllNone dst_d
                                have ⟨_, hId⟩ := isIdentityPerm_spec hC1.1
                                have hIdAt := hId sd (by omega)
                                rw [List.getElem?_map, hInvAt, hUnslEq] at hIdAt; simp at hIdAt; subst dst_d
                                have hOff0 : isConstZero (simpNegOff off) = true :=
                                  List.all_eq_true.mp hC1.2 _ (List.mem_of_getElem? (by rw [List.getElem?_map, hInvAt]; rfl))
                                obtain ⟨hOLen, hOAll⟩ := mapM_except_eq_ok_iff.mp hOffM
                                have hOvLt : sd < offVals.length := by simp at hOLen; omega
                                have hVal0 := evalPureInt_of_isConstZero hOff0
                                  (hOAll sd (simpNegOff off) offVals[sd] (by rw [List.getElem?_map, hInvAt]; rfl) (List.getElem?_eq_getElem hOvLt))
                                have hCS := hCSrcAt sd sd off hSdLt hDstLt hPr hInvAt
                                rw [hCS, hDropP]; simp [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hOvLt, hVal0]
                              · split at hEk
                                · -- `.transposeView perm false`
                                  rename_i hC2
                                  simp only [Option.some.injEq] at hEk; subst hEk
                                  simp only [Bool.and_eq_true] at hC2
                                  unfold evalEdgeMap; dsimp only
                                  apply List.map_congr_left; intro pd hpd
                                  rw [List.mem_range] at hpd
                                  obtain ⟨_, _, _, hSurj⟩ := isBijectivePerm_spec hC2.2
                                  obtain ⟨sd, hsd, hPermAt⟩ := hSurj pd hpd
                                  have hSdLt : sd < srcNode.expr.dims.length := by omega
                                  obtain ⟨dst_d, off, hDstLt, hPr, hInvAt, _⟩ := hInvSpec sd hSdLt
                                  have hUnslEq : unslicedDim sinp.outputSlice dst_d = dst_d := unslicedDim_of_all_none hAllNone dst_d
                                  have hFind := isBijectivePerm_find? hC2.2 hPermAt
                                  rw [List.getElem?_map, hInvAt, hUnslEq] at hPermAt
                                  simp only [Option.map_some, Option.some.injEq] at hPermAt; subst pd
                                  have hOff0 : isConstZero (simpNegOff off) = true :=
                                    List.all_eq_true.mp hC2.1.1.2 _ (List.mem_of_getElem? (by rw [List.getElem?_map, hInvAt]; rfl))
                                  obtain ⟨hOLen, hOAll⟩ := mapM_except_eq_ok_iff.mp hOffM
                                  have hOvLt : sd < offVals.length := by simp at hOLen; omega
                                  have hVal0 := evalPureInt_of_isConstZero hOff0
                                    (hOAll sd (simpNegOff off) offVals[sd] (by rw [List.getElem?_map, hInvAt]; rfl) (List.getElem?_eq_getElem hOvLt))
                                  have hCS := hCSrcAt sd dst_d off hSdLt hDstLt hPr hInvAt
                                  rw [hFind]; dsimp only; rw [hCS, hDropP]
                                  simp [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hOvLt, hVal0]
                                · cases hRn : fp.base.findNode? (af.findRoot dstNode.sym) with
                                  | none => simp [hRn] at hEk
                                  | some rn =>
                                    simp only [hRn] at hEk
                                    split at hEk
                                    · -- `.shiftedMakeBuffer`
                                      rename_i hC3
                                      simp only [Option.some.injEq] at hEk; subst hEk
                                      simp only [Bool.and_eq_true] at hC3
                                      unfold evalEdgeMap; dsimp only
                                      apply List.map_congr_left; intro sd hsd
                                      rw [List.mem_range] at hsd
                                      have hSdLt : sd < srcNode.expr.dims.length := by omega
                                      obtain ⟨dst_d, off, hDstLt, hPr, hInvAt, _⟩ := hInvSpec sd hSdLt
                                      have hUnslEq : unslicedDim sinp.outputSlice dst_d = dst_d := unslicedDim_of_all_none hAllNone dst_d
                                      have ⟨_, hId⟩ := isIdentityPerm_spec hC3.1.1
                                      have hIdAt := hId sd (by omega)
                                      rw [List.getElem?_map, hInvAt, hUnslEq] at hIdAt; simp at hIdAt; subst dst_d
                                      have hCS := hCSrcAt sd sd off hSdLt hDstLt hPr hInvAt
                                      rw [hCS, hDropP]; omega
                                    · simp at hEk
                        · -- Offset evaluation completeness from `evalFuncInputBounds`.
                          intro fnEnv ρ outBox inOptBox hOBLen hEvIB
                          have hOutLen : outBox.length = dstNode.expr.dims.length := by
                            obtain ⟨bo, hfbo, _⟩ := hv.funcs_outputs_valid sf.orig hSfOrig o (by rw [hOuts]; simp)
                            have hboM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbo
                            obtain ⟨n', hF', _, hE', _⟩ := ha.nodes_complete bo hboM.1
                            rw [hboM.2, hDst, Option.some.injEq] at hF'; subst n'
                            rw [hE']; exact hOBLen bo hfbo
                          have hDB := collectOutputDimBounds_single_props (f := sf.toFunc) (o := o) hOuts sinp.outputSlice outBox
                          have hOffEvAll : ∀ offE ∈ invPairs.map Prod.snd, ∃ v : Int, evalPureInt fnEnv ρ offE = .ok v := by
                            intro offE hoffE
                            obtain ⟨⟨od, offE'⟩, hMemI, hEq⟩ := List.mem_map.mp hoffE
                            dsimp only at hEq; subst hEq
                            obtain ⟨sd, hSdLt, hGetI⟩ := List.getElem_of_mem hMemI
                            have hSdR : sd < srcNode.expr.dims.length := by omega
                            obtain ⟨dst_d, off, hDstLt, hPr, hInvAt, hOdLt⟩ := hInvSpec sd hSdR
                            rw [List.getElem?_eq_getElem hSdLt, hGetI, Option.some.injEq, Prod.mk.injEq] at hInvAt
                            rcases hInvAt with ⟨_, rfl⟩
                            have hLtO : dst_d < o.dims.length := by omega
                            obtain ⟨_, iv, lo, _, hIvGet, hMin, _, _, hEx⟩ :=
                              hPAll dst_d o.dims[dst_d] sd off (List.getElem?_eq_getElem hLtO) hPr
                            have hLoSafe := (hBoundsSafe iv (List.mem_of_getElem? hIvGet)).1 lo hMin
                            have hDomX : (collectOutputDimBounds sf.toFunc sinp.outputSlice [outBox] o.dims[dst_d]).isSome = true :=
                              hDB.2 dst_d o.dims[dst_d] (List.getElem?_eq_getElem hLtO) (hOutLen.symm ▸ hOdLt)
                            have hEvMin := evalFuncInputBounds_min_ok hEvIB hIvGet hMin
                            obtain ⟨v, hvE⟩ := extractUnitShift?_evalExprBounds_ok hDomX hDB.1 hLoSafe.1 hLoSafe.2.1 hEx hEvMin
                            have hPureOff : isPureExpr off = true :=
                              ((extractUnitShift?_props hEx).2.2 (fun _ => True) ⟨hLoSafe.1, hLoSafe.2.1, fun _ _ => Or.inl trivial⟩).1
                            exact ⟨-v, simpNegOff_eval hvE hPureOff⟩
                          suffices ∀ (xs : List Expr), (∀ e ∈ xs, ∃ v : Int, evalPureInt fnEnv ρ e = .ok v) →
                              ∃ vs, xs.mapM (evalPureInt fnEnv ρ) = .ok vs from this (invPairs.map Prod.snd) hOffEvAll
                          intro xs; induction xs with
                          | nil => intro _; exact ⟨[], rfl⟩
                          | cons x xr ih =>
                            intro hAll
                            obtain ⟨vx, hvx⟩ := hAll x List.mem_cons_self
                            obtain ⟨vr, hvr⟩ := ih (fun e he => hAll e (List.mem_cons_of_mem _ he))
                            exact ⟨vx :: vr, by simp [hvx, hvr, bind, Except.bind, pure, Except.pure]⟩

/-! #### `ForestStateInv`, `tryCommitAlias_preserves`, and `aliasCopies_valid` -/

/-- Unified specification of a transform produced by either `buildForwardTransform` or
    `buildBackwardTransform` for edge `(sf, tr.inputIdx)` aliasing `childSym` onto `parentSym`. -/
def TransformBuiltSpec (spec : PipelineSpec) (fp : FoldedPipeline) (af : AliasForest)
    (sf : SanitizedFunc) (childSym parentSym : Var) (tr : AliasTransform) : Prop :=
  ∃ (child parent : BufferNode) (sinp : SanitizedFuncInput) (o : FuncOutput) (copyOp : Option CopyOpId),
    sf ∈ fp.base.sanFuncs ∧
    fp.base.findNode? childSym = some child ∧
    fp.base.findNode? parentSym = some parent ∧
    sf.orig.kind = .copy copyOp tr.isPadded ∧
    sf.orig.outputs = [o] ∧
    sf.inputs[tr.inputIdx]? = some sinp ∧
    tr.copyFunc = sf.orig.id ∧
    (tr.isMultiInput = true → tr.isForward = false ∧ tr.isPadded = false) ∧
    (tr.isPadded = false → tr.isMultiInput = decide (sf.inputs.length > 1)) ∧
    (tr.isForward = true → sinp.orig.buffer = parentSym ∧ o.buffer = childSym ∧
      tr.isMultiInput = false ∧
      sinp.outputSlice.all Option.isNone = true ∧
      sinp.outputCrop.all isUnconstrainedInterval = true) ∧
    (tr.isForward = false → sinp.orig.buffer = childSym ∧ o.buffer = parentSym ∧
      ((∀ slices, tr.emitKind ≠ .sliceView slices) → sinp.outputSlice.all Option.isNone = true) ∧
      tr.outputSlice = sinp.outputSlice) ∧
    tr.permutation.length = child.expr.dims.length ∧
    tr.offsets.length = child.expr.dims.length ∧
    tr.inheritFold.length = child.expr.dims.length ∧
    (∀ off ∈ tr.offsets, ExprSafe (OkVarAtScope spec fp.base.resolved fp.base.sanitizer 0) off) ∧
    (∀ s? ∈ tr.outputSlice, ∀ e, s? = some e →
      ExprSafe (OkVarAtScope spec fp.base.resolved fp.base.sanitizer 0) e) ∧
    (match tr.emitKind with
     | .cropOnly noCrop =>
       child.expr.dims.length = parent.expr.dims.length ∧
       isIdentityPerm child.expr.dims.length tr.permutation = true ∧
       tr.offsets.all isConstZero = true ∧
       (tr.isForward = true → hasAnyFold fp parentSym = false) ∧
       (noCrop = true → tr.isForward = true ∧
         ∀ rn, fp.base.findNode? (af.findRoot parentSym) = some rn →
           rn.isInput = true ∨ rn.isConstant = true)
     | .sliceView slices =>
       tr.isForward = false ∧ tr.isPadded = false ∧
       slices = sinp.outputSlice ∧ slices = tr.outputSlice ∧
       slices.length ≤ parent.expr.dims.length ∧
       child.expr.dims.length + slices.countP Option.isSome = parent.expr.dims.length ∧
       tr.offsets.all isConstZero = true ∧
       (∀ d < child.expr.dims.length, tr.permutation[d]? = some (some (unslicedDim slices d)))
     | .transposeView perm noCrop =>
       tr.isPadded = false ∧
       perm = tr.permutation ∧
       child.expr.dims.length = parent.expr.dims.length ∧
       isBijectivePerm child.expr.dims.length perm = true ∧
       tr.offsets.all isConstZero = true ∧
       (tr.isForward = true → hasAnyFold fp parentSym = false) ∧
       (noCrop = true → tr.isForward = true ∧
         ∀ rn, fp.base.findNode? (af.findRoot parentSym) = some rn →
           rn.isInput = true ∨ rn.isConstant = true)
     | .shiftedMakeBuffer offs inh =>
       offs = tr.offsets ∧ inh = tr.inheritFold ∧
       child.expr.dims.length = parent.expr.dims.length ∧
       isIdentityPerm child.expr.dims.length tr.permutation = true ∧
       (∃ rn, fp.base.findNode? (af.findRoot parentSym) = some rn ∧
         rn.isInput = false ∧ rn.isOutput = false ∧ rn.isConstant = false) ∧
       af.chainIsDiagonal parentSym = true ∧
       (∀ d < child.expr.dims.length,
         (tr.isForward = true →
           (inh.getD d false = true ↔ (fp.dimFoldAt parentSym d).isSome = true) ∧
           (inh.getD d false = true → isConstZero (offs.getD d (.const 0)) = true)) ∧
         (tr.isForward = false → inh.getD d false = false))) ∧
    (∀ (fnEnv : PureExprEnv) (ρ : Env) (offVals : List Int) (sliceVals : List (Option Int)),
      tr.offsets.mapM (evalPureInt fnEnv ρ) = Except.ok offVals →
      (tr.outputSlice.mapM (fun s? => match s? with
        | none => (Except.ok none : Except EvalError (Option Int))
        | some e => (evalPureInt fnEnv ρ e).map some)) = Except.ok sliceVals →
      if tr.isForward then
        ∀ (c : Coord),
          sinp.bounds.mapM (fun iv => match iv.min with
            | some e => evalPureInt fnEnv (bindOutputCoords ρ o.dims c) e
            | none => Except.error .outOfBounds) =
          Except.ok (evalEdgeMap tr parent.expr.dims.length offVals sliceVals c)
      else
        (∀ (c : Coord),
          let cP := evalEdgeMap tr parent.expr.dims.length offVals sliceVals c
          sinp.bounds.mapM (fun iv => match iv.min with
            | some e => evalPureInt fnEnv (bindOutputCoords ρ o.dims (dropSlicedCoords sinp.outputSlice cP)) e
            | none => Except.error .outOfBounds) =
          Except.ok ((List.range child.expr.dims.length).map fun d => c.getD d 0)) ∧
        (∀ (cP cSrc : Coord),
          (∀ d v, sliceVals[d]? = some (some v) → cP.getD d 0 = v) →
          sinp.bounds.mapM (fun iv => match iv.min with
            | some e => evalPureInt fnEnv (bindOutputCoords ρ o.dims (dropSlicedCoords sinp.outputSlice cP)) e
            | none => Except.error .outOfBounds) = Except.ok cSrc →
          evalEdgeMap tr parent.expr.dims.length offVals sliceVals cSrc =
            (List.range parent.expr.dims.length).map fun d => cP.getD d 0)) ∧
    (∀ (fnEnv : PureExprEnv) (ρ : Env) (outBox : Box) (inOptBox : List (Option Int × Option Int)),
      (∀ ob, spec.findBuffer? o.buffer = some ob → outBox.length = ob.dims.length) →
      evalFuncInputBounds fnEnv ρ sf.toFunc sinp.toFuncInput [outBox] = .ok inOptBox →
      ∃ offVals, tr.offsets.mapM (evalPureInt fnEnv ρ) = .ok offVals) ∧
    (tr.isForward = true → tr.outputSlice = [])

/-- Loop invariant maintained throughout Stage 3b's fixpoint edge commitment (before fresh symbol assignment). -/
structure ForestStateInv (spec : PipelineSpec) (fp : FoldedPipeline) (af : AliasForest) : Prop where
  acyclic : ForestAcyclic af
  grown_nodup : af.wasGrown.Nodup
  grown_valid : ∀ v ∈ af.wasGrown,
    ∃ n pBox origBox,
      fp.base.findNode? v = some n ∧
      n.isInput = false ∧ n.isOutput = false ∧ n.isConstant = false ∧
      af.parentOf? v = none ∧
      hasAnyFoldOrSlide fp v = false ∧
      af.physBoundsOf? v = some pBox ∧
      fp.rawBoundsAt n.storeAt v = some origBox ∧
      pBox.length = n.expr.dims.length ∧
      BoxSafe (OkVarAtFoldScope fp n.storeAt) pBox ∧
      isBoundedBox pBox = true ∧
      (∀ fnEnv env, BoxEvalSub fnEnv env origBox pBox)
  grown_has_child : ∀ v ∈ af.wasGrown, hasAliasChild af v = true
  physBounds_only_grown : ∀ v, (af.physBoundsOf? v).isSome = true → v ∈ af.wasGrown
  trees_call_pad_disjoint :
    ∀ f ∈ spec.funcs,
      match f.kind with
      | .call _ _ _ =>
        (∀ (j1 j2 : Nat) (o1 o2 : FuncOutput), j1 ≠ j2 → f.outputs[j1]? = some o1 → f.outputs[j2]? = some o2 →
          af.findRoot o1.buffer ≠ af.findRoot o2.buffer) ∧
        (∀ inp ∈ f.inputs, ∀ o ∈ f.outputs,
          af.findRoot inp.buffer ≠ af.findRoot o.buffer)
      | .copy _ true =>
        ∀ srcInp padInp o, f.inputs = [srcInp, padInp] → f.outputs = [o] →
          af.findRoot padInp.buffer ≠ af.findRoot o.buffer ∧
          (af.findRoot srcInp.buffer ≠ af.findRoot o.buffer ∨
            ∃ c p tr, (c, p, tr) ∈ af.parentOf ∧ tr.copyFunc = f.id ∧ tr.isPadded = true)
      | .copy _ false =>
        ∀ o, f.outputs = [o] →
          ∀ i inp, f.inputs[i]? = some inp →
            af.isEliminatedEdge f.id i = false →
            af.findRoot inp.buffer ≠ af.findRoot o.buffer
  eliminated_valid : ∀ fid idx, (fid, idx) ∈ af.eliminatedEdges →
    ∃ child parent tr, (child, parent, tr) ∈ af.parentOf ∧
      tr.copyFunc = fid ∧ tr.inputIdx = idx ∧ tr.isPadded = false
  tree_at_most_one_padded :
    ∀ c1 p1 tr1 c2 p2 tr2,
      (c1, p1, tr1) ∈ af.parentOf → (c2, p2, tr2) ∈ af.parentOf →
      af.findRoot p1 = af.findRoot p2 →
      tr1.isPadded = true → tr2.isPadded = true → c1 = c2
  extOut_tree_producers_total :
    ∀ b ∈ spec.buffers, b.sym ∉ spec.outputs →
      af.findRoot b.sym ∈ spec.outputs →
      ∀ f, spec.findProducer? b.sym = some f → ∀ copyOp, f.kind ≠ .copy copyOp false
  edges_valid : ∀ child parent tr, (child, parent, tr) ∈ af.parentOf →
    AliasEdgeValid spec fp af child parent tr
  edges_offsets_eval_ok :
    ∀ child parent tr, (child, parent, tr) ∈ af.parentOf →
      ∀ sf sinp o, fp.base.findSanFunc? tr.copyFunc = some sf →
        sf.orig.outputs = [o] → sf.inputs[tr.inputIdx]? = some sinp →
        ∀ (fnEnv : PureExprEnv) (ρ : Env) (outBox : Box) (inOptBox : List (Option Int × Option Int)),
          (∀ ob, spec.findBuffer? o.buffer = some ob → outBox.length = ob.dims.length) →
          evalFuncInputBounds fnEnv ρ sf.toFunc sinp.toFuncInput [outBox] = .ok inOptBox →
          ∃ offVals, tr.offsets.mapM (evalPureInt fnEnv ρ) = .ok offVals
  grown_eval_ok :
    ∀ v ∈ af.wasGrown,
      ∃ n pBox origBox cSym tr cBox,
        fp.base.findNode? v = some n ∧
        af.physBoundsOf? v = some pBox ∧
        fp.rawBoundsAt n.storeAt v = some origBox ∧
        (cSym, v, tr) ∈ af.parentOf ∧
        fp.rawBoundsAt n.storeAt cSym = some cBox ∧
        ∀ fnEnv env eOrig eChild offVals,
          evalPureBox fnEnv env origBox = .ok eOrig →
          evalPureBox fnEnv env cBox = .ok eChild →
          tr.offsets.mapM (evalPureInt fnEnv env) = .ok offVals →
          ∃ ePBox, evalPureBox fnEnv env pBox = .ok ePBox
  forward_outputSlice_nil : ∀ c p tr, (c, p, tr) ∈ af.parentOf → tr.isForward = true → tr.outputSlice = []

theorem findNode?_basic {spec : PipelineSpec} {fp : FoldedPipeline}
    (hfv : FoldedValid spec fp) {sym : Var} {n : BufferNode}
    (hFind : fp.base.findNode? sym = some n) :
    n.sym = sym ∧ n.expr ∈ spec.buffers ∧
    n.isInput = decide (sym ∈ spec.inputs) ∧
    n.isOutput = decide (sym ∈ spec.outputs) ∧
    n.isConstant = n.expr.constant.isSome ∧
    n.storeAt = fp.base.resolved.storeAt sym := by
  have ha := hfv.base_valid
  have hFindRaw : fp.base.nodes.find? (fun x => x.sym == sym) = some n := hFind
  have hMemN : n ∈ fp.base.nodes := List.mem_of_find?_eq_some hFindRaw
  have hSymEq : n.sym = sym := beq_iff_eq.mp (List.find?_some (p := fun (x : BufferNode) => x.sym == sym) hFindRaw)
  have hInMap : sym ∈ spec.buffers.map (·.sym) := by
    rw [← ha.nodes_map]; exact List.mem_map.mpr ⟨n, hMemN, hSymEq⟩
  obtain ⟨b, hbMem, hbSym⟩ := List.mem_map.mp hInMap
  obtain ⟨n', hFind', _, hExpr', hIn', hOut', hConst', hSt', _, _, _, _, _⟩ := ha.nodes_complete b hbMem
  rw [hbSym] at hFind' hIn' hOut'
  rw [hFind, Option.some.injEq] at hFind'; subst n'
  have hInDec : n.isInput = decide (sym ∈ spec.inputs) := by
    cases h0 : n.isInput with
    | true => simp [← hIn', h0]
    | false =>
      have hNot : sym ∉ spec.inputs := by rw [← hIn', h0]; decide
      simp [hNot]
  have hOutDec : n.isOutput = decide (sym ∈ spec.outputs) := by
    cases h0 : n.isOutput with
    | true => simp [← hOut', h0]
    | false =>
      have hNot : sym ∉ spec.outputs := by rw [← hOut', h0]; decide
      simp [hNot]
  exact ⟨hSymEq, hExpr' ▸ hbMem, hInDec, hOutDec, hExpr' ▸ hConst', hbSym ▸ hSt'⟩

theorem findNode?_storeAt_lt {spec : PipelineSpec} {fp : FoldedPipeline}
    (hfv : FoldedValid spec fp) {sym : Var} {n : BufferNode}
    (hFind : fp.base.findNode? sym = some n)
    (hUsed : n.isInput = true ∨ n.isOutput = true ∨ n.isConstant = true ∨ (spec.findProducer? sym).isSome = true) :
    n.storeAt < spec.loops.size ∧
    ∃ origBox, fp.rawBoundsAt n.storeAt sym = some origBox ∧
      origBox.length = n.expr.dims.length ∧
      BoxSafe (OkVarAtFoldScope fp n.storeAt) origBox ∧
      (sym ∉ spec.inputs → isBoundedBox origBox = true) := by
  have ha := hfv.base_valid
  have hv := ha.resolved_valid
  obtain ⟨hSymEq, hbMem, hIn, hOut, hConst, hSt⟩ := findNode?_basic hfv hFind
  have hbSym : n.expr.sym = sym := by
    have hFindRaw : fp.base.nodes.find? (fun x => x.sym == sym) = some n := hFind
    obtain ⟨b, hbM, hbS⟩ := List.mem_map.mp (by rw [← ha.nodes_map]; exact List.mem_map.mpr ⟨n, List.mem_of_find?_eq_some hFindRaw, hSymEq⟩)
    obtain ⟨n', hF', _, hE', _⟩ := ha.nodes_complete b hbM
    rw [hbS, hFind, Option.some.injEq] at hF'; subst n'; rw [hE']; exact hbS
  have hStLt : n.storeAt < spec.loops.size := by
    rw [hSt]
    by_cases hExt : n.expr.sym ∈ spec.inputs ∨ n.expr.sym ∈ spec.outputs ∨ n.expr.constant.isSome = true
    · have h0 := hv.storeAt_ext_zero n.expr hbMem hExt
      rw [← hbSym, h0]; exact Nat.zero_lt_succ _
    · push Not at hExt
      rcases hUsed with hI | hO | hC | hP
      · exfalso; exact hExt.1 (by rw [hbSym]; exact decide_eq_true_eq.mp (hIn ▸ hI))
      · exfalso; exact hExt.2.1 (by rw [hbSym]; exact decide_eq_true_eq.mp (hOut ▸ hO))
      · exfalso; exact hExt.2.2 (hConst ▸ hC)
      · obtain ⟨f, hf⟩ := Option.isSome_iff_exists.mp hP
        have hNC : n.expr.constant.isNone = true := by
          cases h0 : n.expr.constant <;> simp [h0] at hExt ⊢
        rw [← hbSym]
        exact (hv.storeAt_internal_valid n.expr hbMem hExt.1 hExt.2.1 hNC f (hbSym ▸ hf)).1
  obtain ⟨rawB, _, hRaw, _, hLen, _, hSafe, _, hBnd⟩ := hfv.bounds_complete n.storeAt hStLt n.expr hbMem
  rw [hbSym] at hRaw hBnd
  exact ⟨hStLt, rawB, hRaw, hLen, hSafe, fun hni => (hBnd hni).1⟩

theorem okVarAtScope_zero_to_foldScope {spec : PipelineSpec} {fp : FoldedPipeline}
    (hfv : FoldedValid spec fp) {r : LoopRef} (hr : r < spec.loops.size) {v : Var}
    (hv : OkVarAtScope spec fp.base.resolved fp.base.sanitizer 0 v) :
    OkVarAtFoldScope fp r v := by
  have hAnc : spec.loops.Ancestor 0 r :=
    LoopNest.root_ancestor hfv.base_valid.resolved_valid.tree_wf hr
  exact okVarAtFoldScope_mono hfv.base_valid.spec_eq hAnc (Or.inl (hfv.base_valid.spec_eq.symm ▸ hv))

theorem boxSafe_to_true {P : Var → Prop} {bx : BoxExpr} (h : BoxSafe P bx) :
    BoxSafe (fun _ => True) bx :=
  fun iv hiv =>
    ⟨fun e he => ⟨(h iv hiv).1 e he |>.1, (h iv hiv).1 e he |>.2.1, fun _ _ => trivial⟩,
     fun e he => ⟨(h iv hiv).2 e he |>.1, (h iv hiv).2 e he |>.2.1, fun _ _ => trivial⟩⟩

theorem forestStateInv_empty {spec : PipelineSpec} {fp : FoldedPipeline}
    (hfv : FoldedValid spec fp) :
    ForestStateInv spec fp AliasForest.empty := by
  have hv := hfv.base_valid.resolved_valid
  have hEmptyRoot : ∀ v : Var, AliasForest.empty.findRoot v = v := fun v => by
    unfold AliasForest.findRoot AliasForest.findRootFuel AliasForest.parentOf? AliasForest.empty
    rfl
  have hInpNeOut : ∀ f ∈ spec.funcs, ∀ inp ∈ f.inputs, ∀ o ∈ f.outputs, inp.buffer ≠ o.buffer := by
    intro f hf inp hinp o ho hEq
    have hProd : spec.findProducer? inp.buffer = some f := by
      rw [hEq]
      exact findProducer?_eq_some_of_mem hv.all_out_bufs_nodup hf ho
    obtain ⟨i2, i1, h1, h2, hLt⟩ := hv.order_dep f hf f hf ⟨inp, hinp, hProd⟩
    rw [h1, Option.some.injEq] at h2; omega
  refine ⟨⟨List.nodup_nil, fun _ => 0, by simp [AliasForest.empty]⟩, List.nodup_nil,
    by simp [AliasForest.empty], by simp [AliasForest.empty],
    by simp [AliasForest.empty, AliasForest.physBoundsOf?, getBoxAssoc],
    ?_, by simp [AliasForest.empty], by simp [AliasForest.empty],
    fun b _ hNO hRO => absurd (by rwa [hEmptyRoot] at hRO) hNO,
    by simp [AliasForest.empty], by simp [AliasForest.empty], by simp [AliasForest.empty],
    by simp [AliasForest.empty]⟩
  intro f hf
  cases hk : f.kind with
  | call _ _ _ =>
    refine ⟨?_, ?_⟩
    · intro j1 j2 o1 o2 hne hj1 hj2
      rw [hEmptyRoot, hEmptyRoot]
      intro hEq
      -- Distinct outputs of `f` have distinct buffers by `all_out_bufs_nodup`.
      have hNdF : (f.outputs.map (·.buffer)).Nodup := by
        obtain ⟨l₁, l₂, hSp⟩ := List.append_of_mem hf
        have hAll := hv.all_out_bufs_nodup
        rw [hSp, List.flatMap_append, List.flatMap_cons, List.nodup_append, List.nodup_append] at hAll
        exact hAll.2.1.1
      have hlt1 : j1 < f.outputs.length := (List.getElem?_eq_some_iff.mp hj1).1
      have hlt2 : j2 < f.outputs.length := (List.getElem?_eq_some_iff.mp hj2).1
      have h1 := List.getElem?_eq_getElem hlt1; rw [hj1, Option.some.injEq] at h1
      have h2 := List.getElem?_eq_getElem hlt2; rw [hj2, Option.some.injEq] at h2
      have hBeq : (f.outputs.map (·.buffer))[j1]'(by simpa using hlt1) =
                  (f.outputs.map (·.buffer))[j2]'(by simpa using hlt2) := by
        simp only [List.getElem_map]; rw [← h1, ← h2]; exact hEq
      suffices ∀ {α : Type} {xs : List α} {a b : Nat}, xs.Nodup → (ha : a < xs.length) → (hb : b < xs.length) →
          xs[a] = xs[b] → a = b from hne (this hNdF (by simpa using hlt1) (by simpa using hlt2) hBeq)
      intro α xs; induction xs with
      | nil => intro a _ _ ha; simp at ha
      | cons x xr ih =>
        intro a b hnd ha hb heq
        simp only [List.nodup_cons] at hnd
        cases a with
        | zero =>
          cases b with
          | zero => rfl
          | succ b' =>
            simp only [List.getElem_cons_zero, List.getElem_cons_succ] at heq
            exfalso; exact hnd.1 (heq ▸ List.getElem_mem (by simp at hb; omega))
        | succ a' =>
          cases b with
          | zero =>
            simp only [List.getElem_cons_zero, List.getElem_cons_succ] at heq
            exfalso; exact hnd.1 (heq.symm ▸ List.getElem_mem (by simp at ha; omega))
          | succ b' =>
            simp only [List.getElem_cons_succ] at heq
            exact congrArg Nat.succ (ih hnd.2 (by simp at ha; omega) (by simp at hb; omega) heq)
    · intro inp hinp o ho
      rw [hEmptyRoot, hEmptyRoot]
      exact hInpNeOut f hf inp hinp o ho
  | copy _ isPadded =>
    cases isPadded with
    | true =>
      intro srcInp padInp o hIns hOuts
      rw [hEmptyRoot, hEmptyRoot, hEmptyRoot]
      exact ⟨hInpNeOut f hf padInp (by rw [hIns]; simp) o (by rw [hOuts]; simp),
        Or.inl (hInpNeOut f hf srcInp (by rw [hIns]; simp) o (by rw [hOuts]; simp))⟩
    | false =>
      intro o hOuts i inp hInp _
      rw [hEmptyRoot, hEmptyRoot]
      exact hInpNeOut f hf inp (List.mem_of_getElem? hInp) o (by rw [hOuts]; simp)

/-- If `(c, p, tr) ∈ af.parentOf` and `af.findRoot p = r`, then `hasAliasChild af r = true`. -/
theorem hasAliasChild_of_edge_root {af : AliasForest} (hA : ForestAcyclic af)
    {c p r : Var} {tr : AliasTransform}
    (hMem : (c, p, tr) ∈ af.parentOf) (hR : af.findRoot p = r) :
    hasAliasChild af r = true := by
  have hProps := forestAcyclic_props hA
  suffices ∀ (d : Nat) (u : Var), af.aliasDepth u = d → af.findRoot u = r →
      (∃ p' t', (u, p', t') ∈ af.parentOf) → hasAliasChild af r = true by
    exact this (af.aliasDepth c) c rfl ((hProps.2.1 c p tr hMem).1.trans hR) ⟨p, tr, hMem⟩
  intro d; induction d with
  | zero =>
    intro u hd _ hEx
    rcases hEx with ⟨p', t', hm⟩
    have hLt := (hProps.2.1 u p' t' hm).2
    omega
  | succ d' ih =>
    intro u hd hRu hEx
    rcases hEx with ⟨p', t', hm⟩
    cases hPp : af.parentOf? p' with
    | none =>
      have hRp : af.findRoot p' = p' := findRoot_of_parentOf?_none hPp
      have hEq : p' = r := hRp.symm.trans ((hProps.2.1 u p' t' hm).1.symm.trans hRu)
      subst hEq
      exact List.any_eq_true.mpr ⟨(u, p', t'), hm, by simp⟩
    | some pr =>
      rcases pr with ⟨gp, t2⟩
      have hMemP := (parentOf?_eq_some_iff hA.1).mp hPp
      have hDepthP : af.aliasDepth p' = d' := by
        have hPu := (parentOf?_eq_some_iff hA.1).mpr hm
        have hStab := (hProps.2.2 (af.parentOf.length + 2) u (by omega)).2
        have hUnf : af.aliasDepthFuel (af.parentOf.length + 2) u = 1 + af.aliasDepth p' := by
          unfold AliasForest.aliasDepth; simp [AliasForest.aliasDepthFuel, hPu]
        omega
      exact ih p' hDepthP ((hProps.2.1 u p' t' hm).1.symm.trans hRu) ⟨gp, t2, hMemP⟩

/-- Adding a diagonal edge `(child, parent, tr)` with `af.chainIsDiagonal parent = true` preserves
    `chainIsDiagonal = true` for every node in `af`. -/
theorem chainIsDiagonal_add_edge {af : AliasForest} (hA : ForestAcyclic af)
    {child parent : Var} {tr : AliasTransform}
    (hUnaliased : af.parentOf? child = none)
    (hDiff : af.findRoot child ≠ af.findRoot parent)
    (hParDiag : af.chainIsDiagonal parent = true)
    (hEkDiag : match tr.emitKind with | .cropOnly _ | .shiftedMakeBuffer _ _ => true | _ => false) :
    let af' : AliasForest := { af with parentOf := (child, parent, tr) :: af.parentOf }
    ∀ v, af.chainIsDiagonal v = true → af'.chainIsDiagonal v = true := by
  intro af' v hDiagV
  obtain ⟨hA', _, hUnch⟩ := forestAcyclic_add_edge hA hUnaliased hDiff (tr := tr)
  by_cases hNe : af.findRoot v ≠ child
  · rw [(hUnch v hNe).2]; exact hDiagV
  · push Not at hNe
    have hProps := forestAcyclic_props hA
    -- Induct on `af.aliasDepth v` to show `af'.chainIsDiagonal v = true`.
    suffices ∀ (d : Nat) (u : Var), af.aliasDepth u = d → af.findRoot u = child →
        af.chainIsDiagonal u = true → af'.chainIsDiagonal u = true from
      this (af.aliasDepth v) v rfl hNe hDiagV
    intro d; induction d with
    | zero =>
      intro u hd hRu _
      cases hPu : af.parentOf? u with
      | none =>
        have hEq : u = child := (findRoot_of_parentOf?_none hPu).symm.trans hRu
        subst hEq
        have hStep := chainIsDiagonal_step hA' (by dsimp [af']; exact List.mem_cons_self : (u, parent, tr) ∈ af'.parentOf)
        rw [hStep]
        have hParUnch : af'.chainIsDiagonal parent = af.chainIsDiagonal parent :=
          (hUnch parent (fun h => hDiff ((findRoot_of_parentOf?_none hUnaliased).trans h.symm))).2
        cases hEk : tr.emitKind with
        | cropOnly _ => rw [hParUnch]; exact hParDiag
        | shiftedMakeBuffer _ _ => rw [hParUnch]; exact hParDiag
        | sliceView _ => simp [hEk] at hEkDiag
        | transposeView _ _ => simp [hEk] at hEkDiag
      | some pr =>
        rcases pr with ⟨p, t⟩
        have := (hProps.2.1 u p t ((parentOf?_eq_some_iff hA.1).mp hPu)).2
        omega
    | succ d' ih =>
      intro u hd hRu hDu
      cases hPu : af.parentOf? u with
      | none =>
        have : af.aliasDepth u = 0 := by unfold AliasForest.aliasDepth AliasForest.aliasDepthFuel; simp [hPu]
        omega
      | some pr =>
        rcases pr with ⟨p, t⟩
        have hMem := (parentOf?_eq_some_iff hA.1).mp hPu
        have hOldStep := chainIsDiagonal_step hA hMem
        have hNewStep := chainIsDiagonal_step hA' (by dsimp [af']; exact List.mem_cons_of_mem _ hMem)
        have hDepthP : af.aliasDepth p = d' := by
          have hStab := (hProps.2.2 (af.parentOf.length + 2) u (by omega)).2
          have hUnf : af.aliasDepthFuel (af.parentOf.length + 2) u = 1 + af.aliasDepth p := by
            unfold AliasForest.aliasDepth; simp [AliasForest.aliasDepthFuel, hPu]
          omega
        have hRp : af.findRoot p = child := (hProps.2.1 u p t hMem).1.symm.trans hRu
        rw [hOldStep] at hDu
        rw [hNewStep]
        cases hEt : t.emitKind with
        | cropOnly _ => simp only [hEt] at hDu ⊢; exact ih p hDepthP hRp hDu
        | shiftedMakeBuffer _ _ => simp only [hEt] at hDu ⊢; exact ih p hDepthP hRp hDu
        | sliceView _ => simp [hEt] at hDu
        | transposeView _ _ => simp [hEt] at hDu

/-- Helper: adding edge `(child, parent, tr)` preserves `trees_call_pad_disjoint` when
    `callAndPadTreesDisjoint spec afPre childRoot parentRoot = true`. -/
theorem callAndPadTreesDisjoint_step {spec : PipelineSpec} {af : AliasForest}
    {childSym parentSym : Var} {tr : AliasTransform}
    (hNewRoot : ∀ v, ({ af with parentOf := (childSym, parentSym, tr) :: af.parentOf } : AliasForest).findRoot v =
      if af.findRoot v == childSym then af.findRoot parentSym else af.findRoot v)
    (hDisjOld : ∀ f ∈ spec.funcs,
      match f.kind with
      | .call _ _ _ =>
        (∀ (j1 j2 : Nat) (o1 o2 : FuncOutput), j1 ≠ j2 → f.outputs[j1]? = some o1 → f.outputs[j2]? = some o2 →
          af.findRoot o1.buffer ≠ af.findRoot o2.buffer) ∧
        (∀ inp ∈ f.inputs, ∀ o ∈ f.outputs,
          af.findRoot inp.buffer ≠ af.findRoot o.buffer)
      | .copy _ true =>
        ∀ srcInp padInp o, f.inputs = [srcInp, padInp] → f.outputs = [o] →
          af.findRoot padInp.buffer ≠ af.findRoot o.buffer ∧
          (af.findRoot srcInp.buffer ≠ af.findRoot o.buffer ∨
            ∃ c p tr, (c, p, tr) ∈ af.parentOf ∧ tr.copyFunc = f.id ∧ tr.isPadded = true)
      | .copy _ false =>
        ∀ o, f.outputs = [o] →
          ∀ i inp, f.inputs[i]? = some inp →
            af.isEliminatedEdge f.id i = false →
            af.findRoot inp.buffer ≠ af.findRoot o.buffer)
    (hCheck : callAndPadTreesDisjoint spec
      (if tr.isPadded then af else { af with eliminatedEdges := (tr.copyFunc, tr.inputIdx) :: af.eliminatedEdges })
      childSym (af.findRoot parentSym) (if tr.isPadded then some tr.copyFunc else none) = true)
    (af' : AliasForest)
    (hParEq : af'.parentOf = (childSym, parentSym, tr) :: af.parentOf)
    (hElimEq : af'.eliminatedEdges = if tr.isPadded then af.eliminatedEdges else (tr.copyFunc, tr.inputIdx) :: af.eliminatedEdges) :
    ∀ f ∈ spec.funcs,
      match f.kind with
      | .call _ _ _ =>
        (∀ (j1 j2 : Nat) (o1 o2 : FuncOutput), j1 ≠ j2 → f.outputs[j1]? = some o1 → f.outputs[j2]? = some o2 →
          af'.findRoot o1.buffer ≠ af'.findRoot o2.buffer) ∧
        (∀ inp ∈ f.inputs, ∀ o ∈ f.outputs,
          af'.findRoot inp.buffer ≠ af'.findRoot o.buffer)
      | .copy _ true =>
        ∀ srcInp padInp o, f.inputs = [srcInp, padInp] → f.outputs = [o] →
          af'.findRoot padInp.buffer ≠ af'.findRoot o.buffer ∧
          (af'.findRoot srcInp.buffer ≠ af'.findRoot o.buffer ∨
            ∃ c p tr', (c, p, tr') ∈ af'.parentOf ∧ tr'.copyFunc = f.id ∧ tr'.isPadded = true)
      | .copy _ false =>
        ∀ o, f.outputs = [o] →
          ∀ i inp, f.inputs[i]? = some inp →
            af'.isEliminatedEdge f.id i = false →
            af'.findRoot inp.buffer ≠ af'.findRoot o.buffer := by
  have hFindEq : ∀ v, af'.findRoot v = if af.findRoot v == childSym then af.findRoot parentSym else af.findRoot v := by
    intro v
    have h1 : af'.findRoot v = ({ af with parentOf := (childSym, parentSym, tr) :: af.parentOf } : AliasForest).findRoot v := by
      unfold AliasForest.findRoot
      have hGo : ∀ (k : Nat) (w : Var),
          af'.findRootFuel k w = ({ af with parentOf := (childSym, parentSym, tr) :: af.parentOf } : AliasForest).findRootFuel k w := by
        intro k; induction k with
        | zero => intro _; rfl
        | succ k' ih =>
          intro w; simp only [AliasForest.findRootFuel, AliasForest.parentOf?, hParEq]
          cases _ : (((childSym, parentSym, tr) :: af.parentOf).find? (fun p => p.1 == w)).map Prod.snd with
          | none => rfl
          | some pr => exact ih pr.1
      rw [hParEq]; exact hGo _ v
    exact h1.trans (hNewRoot v)
  have hPairDisj : ∀ u w, af.findRoot u ≠ af.findRoot w →
      (!(((af.findRoot u == childSym) && (af.findRoot w == af.findRoot parentSym)) ||
         ((af.findRoot u == af.findRoot parentSym) && (af.findRoot w == childSym)))) = true →
      af'.findRoot u ≠ af'.findRoot w := by
    intro u w hOld hNoCross hEq
    rw [hFindEq u, hFindEq w] at hEq
    by_cases hu : af.findRoot u = childSym <;> by_cases hw : af.findRoot w = childSym
    · exact hOld (hu.trans hw.symm)
    · simp only [hu, beq_self_eq_true, ↓reduceIte, beq_false_of_ne hw, Bool.false_eq_true] at hEq
      simp [hu, hEq.symm] at hNoCross
    · simp only [hw, beq_self_eq_true, ↓reduceIte, beq_false_of_ne hu, Bool.false_eq_true] at hEq
      simp [hw, hEq] at hNoCross
    · simp only [beq_false_of_ne hu, beq_false_of_ne hw, Bool.false_eq_true, ↓reduceIte] at hEq
      exact hOld hEq
  let afPre := if tr.isPadded then af else { af with eliminatedEdges := (tr.copyFunc, tr.inputIdx) :: af.eliminatedEdges }
  have hPreParEq : afPre.parentOf = af.parentOf := by dsimp [afPre]; cases tr.isPadded <;> rfl
  have hPreRoot : ∀ v, afPre.findRoot v = af.findRoot v := by
    intro v
    unfold AliasForest.findRoot
    have hGo : ∀ (k : Nat) (w : Var), afPre.findRootFuel k w = af.findRootFuel k w := by
      intro k; induction k with
      | zero => intro _; rfl
      | succ k' ih =>
        intro w; simp only [AliasForest.findRootFuel, AliasForest.parentOf?, hPreParEq]
        cases _ : (af.parentOf.find? (fun p => p.1 == w)).map Prod.snd with
        | none => rfl
        | some pr => exact ih pr.1
    rw [hPreParEq]; exact hGo _ v
  have hPreElim : ∀ fid i, afPre.isEliminatedEdge fid i = af'.isEliminatedEdge fid i := by
    intro fid i
    unfold AliasForest.isEliminatedEdge
    rw [hElimEq]; dsimp [afPre]; cases tr.isPadded <;> rfl
  change callAndPadTreesDisjoint spec afPre childSym (af.findRoot parentSym) (if tr.isPadded then some tr.copyFunc else none) = true at hCheck
  unfold callAndPadTreesDisjoint at hCheck
  have hCheckAll := List.all_eq_true.mp hCheck
  intro f hf
  have hCf := hCheckAll f hf
  have hOf := hDisjOld f hf
  cases hk : f.kind with
  | call opId scalars attrs =>
    rw [hk] at hCf hOf
    simp only [Bool.and_eq_true, List.all_eq_true, Bool.or_eq_true, beq_iff_eq] at hCf
    refine ⟨?_, ?_⟩
    · intro j1 j2 o1 o2 hne hj1 hj2
      have h1 : (o1.buffer, j1) ∈ (f.outputs.map (·.buffer)).zipIdx := by
        have hlt : j1 < f.outputs.length := (List.getElem?_eq_some_iff.mp hj1).1
        have hlt' : j1 < ((f.outputs.map (·.buffer)).zipIdx).length := by simp [hlt]
        have hg : ((f.outputs.map (·.buffer)).zipIdx)[j1] = (o1.buffer, j1) := by
          rw [List.getElem_zipIdx, List.getElem_map]
          have := List.getElem?_eq_getElem hlt; rw [hj1, Option.some.injEq] at this; simp [this]
        rw [← hg]; exact List.getElem_mem hlt'
      have h2 : (o2.buffer, j2) ∈ (f.outputs.map (·.buffer)).zipIdx := by
        have hlt : j2 < f.outputs.length := (List.getElem?_eq_some_iff.mp hj2).1
        have hlt' : j2 < ((f.outputs.map (·.buffer)).zipIdx).length := by simp [hlt]
        have hg : ((f.outputs.map (·.buffer)).zipIdx)[j2] = (o2.buffer, j2) := by
          rw [List.getElem_zipIdx, List.getElem_map]
          have := List.getElem?_eq_getElem hlt; rw [hj2, Option.some.injEq] at this; simp [this]
        rw [← hg]; exact List.getElem_mem hlt'
      rcases hCf.1 (o1.buffer, j1) h1 (o2.buffer, j2) h2 with hEqJ | hNC
      · exact absurd hEqJ hne
      · apply hPairDisj o1.buffer o2.buffer (hOf.1 j1 j2 o1 o2 hne hj1 hj2)
        simpa [hPreRoot] using hNC
    · intro inp hinp o ho
      have hNC := hCf.2 inp.buffer (List.mem_map.mpr ⟨inp, hinp, rfl⟩) o.buffer (List.mem_map.mpr ⟨o, ho, rfl⟩)
      apply hPairDisj inp.buffer o.buffer (hOf.2 inp hinp o ho)
      simpa [hPreRoot] using hNC
  | copy copyOp isPadded =>
    cases isPadded with
    | true =>
      rw [hk] at hCf hOf
      intro srcInp padInp o hIns hOuts
      rw [hIns, hOuts] at hCf
      simp only [Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq] at hCf
      obtain ⟨hPadOld, hSrcOld⟩ := hOf srcInp padInp o hIns hOuts
      refine ⟨hPairDisj padInp.buffer o.buffer hPadOld (by simpa [hPreRoot] using hCf.1), ?_⟩
      rcases hSrcOld with hDisjS | ⟨c, p, t, hm, h1, h2⟩
      · rcases hCf.2 with (hNewP | hAnyP) | hNoCrossS
        · cases htp : tr.isPadded with
          | false => simp [htp] at hNewP
          | true =>
            simp only [htp, ↓reduceIte, Option.some.injEq] at hNewP
            exact Or.inr ⟨childSym, parentSym, tr, by rw [hParEq]; exact List.mem_cons_self, hNewP, htp⟩
        · obtain ⟨⟨c, p, t⟩, hm, ht⟩ := List.any_eq_true.mp hAnyP
          rw [hPreParEq] at hm
          simp only [Bool.and_eq_true, beq_iff_eq] at ht
          exact Or.inr ⟨c, p, t, by rw [hParEq]; exact List.mem_cons_of_mem _ hm, ht.1, ht.2⟩
        · exact Or.inl (hPairDisj srcInp.buffer o.buffer hDisjS (by simpa [hPreRoot] using hNoCrossS))
      · exact Or.inr ⟨c, p, t, by rw [hParEq]; exact List.mem_cons_of_mem _ hm, h1, h2⟩
    | false =>
      rw [hk] at hCf hOf
      intro o hOuts i inp hInp hNotElim'
      rw [hOuts] at hCf
      have hNotElimPre : afPre.isEliminatedEdge f.id i = false := by rw [hPreElim]; exact hNotElim'
      have hNotElimOld : af.isEliminatedEdge f.id i = false := by
        unfold AliasForest.isEliminatedEdge at hNotElim' ⊢
        rw [hElimEq] at hNotElim'
        cases htp : tr.isPadded with
        | true => simpa [htp] using hNotElim'
        | false =>
          simp only [htp, Bool.false_eq_true, ↓reduceIte, List.any_cons, Bool.or_eq_false_iff] at hNotElim'
          exact hNotElim'.2
      have hMem : (inp, i) ∈ f.inputs.zipIdx := by
        have hlt : i < f.inputs.length := (List.getElem?_eq_some_iff.mp hInp).1
        have hlt' : i < (f.inputs.zipIdx).length := by simp [hlt]
        have hg : (f.inputs.zipIdx)[i] = (inp, i) := by
          rw [List.getElem_zipIdx]
          have := List.getElem?_eq_getElem hlt; rw [hInp, Option.some.injEq] at this; simp [this]
        rw [← hg]; exact List.getElem_mem hlt'
      have hC := List.all_eq_true.mp hCf (inp, i) hMem
      simp only [Bool.or_eq_true, hNotElimPre, Bool.false_eq_true, false_or] at hC
      apply hPairDisj inp.buffer o.buffer (hOf o hOuts i inp hInp hNotElimOld)
      simpa [hPreRoot] using hC

/-- Core Stage 3b preservation theorem: every successful `tryCommitAlias` preserves `ForestStateInv`. -/
theorem tryCommitAlias_preserves {spec : PipelineSpec} {fp : FoldedPipeline} {af af' : AliasForest}
    {sf : SanitizedFunc} {childSym parentSym : Var} {tr : AliasTransform}
    (hfv : FoldedValid spec fp)
    (hInv : ForestStateInv spec fp af)
    (hSpec : TransformBuiltSpec spec fp af sf childSym parentSym tr)
    (hCommit : tryCommitAlias fp af sf childSym parentSym tr = some af') :
    ForestStateInv spec fp af' := by
  have ha := hfv.base_valid
  have hv := ha.resolved_valid
  obtain ⟨child, parent, sinp, o, copyOp, hSfMem, hChildF, hParentF, hSfKind, hSfOuts, hSinpAt,
    hCopyId, hMultiSpec, hMultiEq, hFwdBufs, hBwdBufs, hPermLen, hOffLen, hInhLen, hOffSafe, hSlSafe, hEkSpec, hCoordEq, hOffEvalOk, hFwdOSNil⟩ := hSpec
  have hSfFind : fp.base.findSanFunc? tr.copyFunc = some sf := by
    rw [hCopyId]
    have hOrigMem : sf.orig ∈ spec.funcs := (ha.sanFuncs_props sf hSfMem).1
    obtain ⟨sf', hF', hO'⟩ := ha.sanFuncs_complete sf.orig hOrigMem
    have hMem' : sf' ∈ fp.base.sanFuncs := List.mem_of_find?_eq_some hF'
    have hEqSf : sf' = sf := by
      obtain ⟨i, hi, hgi⟩ := List.getElem_of_mem hMem'
      obtain ⟨j, hj, hgj⟩ := List.getElem_of_mem hSfMem
      have hIdEq : (fp.base.sanFuncs.map (fun x => x.orig.id))[i]'(by simpa using hi) =
                   (fp.base.sanFuncs.map (fun x => x.orig.id))[j]'(by simpa using hj) := by
        simp only [List.getElem_map, hgi, hgj, hO']
      have hij : i = j := by
        suffices ∀ {α : Type} {xs : List α} {a b : Nat}, xs.Nodup → (ha : a < xs.length) → (hb : b < xs.length) →
            xs[a] = xs[b] → a = b from this ha.sanFuncs_nodup (by simpa using hi) (by simpa using hj) hIdEq
        intro α xs; induction xs with
        | nil => intro a _ _ ha'; simp at ha'
        | cons x xr ih =>
          intro a b hnd ha' hb' heq
          simp only [List.nodup_cons] at hnd
          cases a with
          | zero =>
            cases b with
            | zero => rfl
            | succ b' =>
              simp only [List.getElem_cons_zero, List.getElem_cons_succ] at heq
              exfalso; exact hnd.1 (heq ▸ List.getElem_mem (by simp at hb'; omega))
          | succ a' =>
            cases b with
            | zero =>
              simp only [List.getElem_cons_zero, List.getElem_cons_succ] at heq
              exfalso; exact hnd.1 (heq.symm ▸ List.getElem_mem (by simp at ha'; omega))
            | succ b' =>
              simp only [List.getElem_cons_succ] at heq
              exact congrArg Nat.succ (ih hnd.2 (by simp at ha'; omega) (by simp at hb'; omega) heq)
      subst hij; rw [← hgi, hgj]
    rw [hEqSf] at hF'; exact hF'
  -- Unfold `tryCommitAlias` and extract all common checks (1..3).
  unfold tryCommitAlias at hCommit
  dsimp only at hCommit
  rw [ha.spec_eq, hChildF, hParentF, hSinpAt] at hCommit
  dsimp only at hCommit
  by_cases hExtC : (child.isInput || child.isOutput || child.isConstant) = true
  · simp [hExtC] at hCommit
  simp only [hExtC, Bool.false_eq_true, ↓reduceIte] at hCommit
  simp only [Bool.or_eq_true, not_or] at hExtC
  have hCNotIn : child.isInput = false := by cases h0 : child.isInput <;> simp [h0] at hExtC ⊢
  have hCNotOut : child.isOutput = false := by cases h0 : child.isOutput <;> simp [h0] at hExtC ⊢
  have hCNotConst : child.isConstant = false := by cases h0 : child.isConstant <;> simp [h0] at hExtC ⊢
  by_cases hNoProd : (spec.findProducer? childSym).isNone = true
  · simp [hNoProd] at hCommit
  simp only [hNoProd, Bool.false_eq_true, ↓reduceIte] at hCommit
  have hHasProd : (spec.findProducer? childSym).isSome = true := by
    cases h0 : spec.findProducer? childSym <;> simp [h0] at hNoProd ⊢
  by_cases hAliased : af.isAliased childSym = true
  · simp [hAliased] at hCommit
  simp only [hAliased, Bool.false_eq_true, ↓reduceIte] at hCommit
  have hUnaliased : af.parentOf? childSym = none := by
    unfold AliasForest.isAliased at hAliased
    cases h0 : af.parentOf? childSym <;> simp [h0] at hAliased ⊢
  have hRootChild : af.findRoot childSym = childSym := findRoot_of_parentOf?_none hUnaliased
  by_cases hSameRoot : (af.findRoot childSym == af.findRoot parentSym) = true
  · simp [hSameRoot] at hCommit
  simp only [hSameRoot, Bool.false_eq_true, ↓reduceIte] at hCommit
  have hDiffRoot : af.findRoot childSym ≠ af.findRoot parentSym := by
    intro hEq; exact hSameRoot (beq_iff_eq.mpr hEq)
  by_cases hFwdPadP : isForwardPaddedChild af parentSym = true
  · simp [hFwdPadP] at hCommit
  simp only [hFwdPadP, Bool.false_eq_true, ↓reduceIte] at hCommit
  by_cases hNotAnc : (!spec.loops.isAncestor parent.storeAt child.storeAt) = true
  · simp [hNotAnc] at hCommit
  simp only [hNotAnc, Bool.false_eq_true, ↓reduceIte] at hCommit
  -- Check `parent` is used (so `parent.storeAt < spec.loops.size`).
  have hParentUsed : parent.isInput = true ∨ parent.isOutput = true ∨ parent.isConstant = true ∨
      (spec.findProducer? parentSym).isSome = true := by
    have hSfOrig : sf.orig ∈ spec.funcs := (ha.sanFuncs_props sf hSfMem).1
    cases htf : tr.isForward with
    | true =>
      obtain ⟨hPBuf, _⟩ := hFwdBufs htf
      have hInpLt : tr.inputIdx < sf.orig.inputs.length := by
        have := (List.getElem?_eq_some_iff.mp hSinpAt).1
        have hL := (ha.sanFuncs_props sf hSfMem).2.1; omega
      have hOrigEq := ((ha.sanFuncs_props sf hSfMem).2.2.1 tr.inputIdx sinp sf.orig.inputs[tr.inputIdx]
        hSinpAt (List.getElem?_eq_getElem hInpLt)).1
      have hMemI : sinp.orig ∈ sf.orig.inputs := by rw [hOrigEq]; exact List.getElem_mem hInpLt
      obtain ⟨b, hbF, _, _, _, _, hSrcKind⟩ := hv.funcs_inputs_valid sf.orig hSfOrig sinp.orig hMemI
      rw [hPBuf] at hbF hSrcKind
      obtain ⟨_, _, hPIn, hPOut, hPConst, _⟩ := findNode?_basic hfv hParentF
      have hBFind := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hbF
      have hBExpr : parent.expr = b := by
        obtain ⟨n', hF', _, hE', _⟩ := ha.nodes_complete b hBFind.1
        rw [hBFind.2, hParentF, Option.some.injEq] at hF'; subst n'; exact hE'
      rcases hSrcKind with hI | hC | ⟨g, hg, og, hog, hogEq⟩
      · exact Or.inl (by rw [hPIn]; exact decide_eq_true_eq.mpr hI)
      · exact Or.inr (Or.inr (Or.inl (by rw [hPConst, hBExpr]; exact hC)))
      · exact Or.inr (Or.inr (Or.inr (by
          rw [← hogEq, findProducer?_eq_some_of_mem hv.all_out_bufs_nodup hg hog]; rfl)))
    | false =>
      obtain ⟨_, hPBuf, _⟩ := hBwdBufs htf
      exact Or.inr (Or.inr (Or.inr (by
        rw [← hPBuf, findProducer?_eq_some_of_mem hv.all_out_bufs_nodup hSfOrig
          (by rw [hSfOuts]; exact List.mem_cons_self)]; rfl)))
  obtain ⟨hChildStLt, childOrigBox, hChildOrig, hChildOrigLen, hChildOrigSafe, hChildOrigBnd⟩ :=
    findNode?_storeAt_lt hfv hChildF (Or.inr (Or.inr (Or.inr hHasProd)))
  obtain ⟨hParentStLt, parentOrigBox, hParentOrig, hParentOrigLen, hParentOrigSafe, hParentOrigBnd⟩ :=
    findNode?_storeAt_lt hfv hParentF hParentUsed
  have hAnc : spec.loops.Ancestor parent.storeAt child.storeAt := by
    have hIso : spec.loops.isAncestor parent.storeAt child.storeAt = true := by
      cases h0 : spec.loops.isAncestor parent.storeAt child.storeAt <;> simp [h0] at hNotAnc ⊢
    exact (LoopNest.isAncestor_iff_Ancestor hv.tree_wf hChildStLt).mp hIso
  by_cases hElemNe : (!exprBeq child.elemSize parent.elemSize) = true
  · simp [hElemNe] at hCommit
  simp only [hElemNe, Bool.false_eq_true, ↓reduceIte] at hCommit
  have hElemEq : exprBeq child.elemSize parent.elemSize = true := by
    cases h0 : exprBeq child.elemSize parent.elemSize <;> simp [h0] at hElemNe ⊢
  cases hRootF : fp.base.findNode? (af.findRoot parentSym) with
  | none => simp [hRootF] at hCommit
  | some rootNode =>
    simp only [hRootF] at hCommit
    by_cases hDisjBad : (!callAndPadTreesDisjoint spec
        (if tr.isPadded then af else { af with eliminatedEdges := (sf.orig.id, tr.inputIdx) :: af.eliminatedEdges })
        (af.findRoot childSym) (af.findRoot parentSym) (if tr.isPadded then some sf.orig.id else none)) = true
    · simp [hDisjBad] at hCommit
    simp only [hDisjBad, Bool.false_eq_true, ↓reduceIte] at hCommit
    have hDisjOk : callAndPadTreesDisjoint spec
        (if tr.isPadded then af else { af with eliminatedEdges := (tr.copyFunc, tr.inputIdx) :: af.eliminatedEdges })
        childSym (af.findRoot parentSym) (if tr.isPadded then some tr.copyFunc else none) = true := by
      rw [hCopyId, ← hRootChild]
      cases h0 : callAndPadTreesDisjoint spec
          (if tr.isPadded then af else { af with eliminatedEdges := (sf.orig.id, tr.inputIdx) :: af.eliminatedEdges })
          (af.findRoot childSym) (af.findRoot parentSym) (if tr.isPadded then some sf.orig.id else none) <;>
        simp [h0] at hDisjBad ⊢
    by_cases hUnpCropBad : (!tr.isPadded && !unpaddedInputCropSafe fp.base sf sinp) = true
    · simp [hUnpCropBad] at hCommit
    simp only [hUnpCropBad, Bool.false_eq_true, ↓reduceIte] at hCommit
    have hUnpCropOk : tr.isPadded = false → unpaddedInputCropSafe fp.base sf sinp = true := by
      intro hp
      cases h0 : unpaddedInputCropSafe fp.base sf sinp <;> simp [hp, h0] at hUnpCropBad ⊢
    by_cases hPadCropBad : (tr.isPadded && !paddedInputCropSafe fp sinp (if tr.isForward then parent else child)) = true
    · simp [hPadCropBad] at hCommit
    simp only [hPadCropBad, Bool.false_eq_true, ↓reduceIte] at hCommit
    have hPadCropOk : tr.isPadded = true →
        paddedInputCropSafe fp sinp (if tr.isForward then parent else child) = true := by
      intro hp
      cases h0 : paddedInputCropSafe fp sinp (if tr.isForward then parent else child) <;>
        simp [hp, h0] at hPadCropBad ⊢
    -- Common acyclicity lemma for adding `(childSym, parentSym, tr)`.
    obtain ⟨hA', hNewRoot, hUnch⟩ := forestAcyclic_add_edge hInv.acyclic hUnaliased hDiffRoot (tr := tr)
    have hAcyProps := forestAcyclic_props hInv.acyclic
    -- Helper: preserving EVERY old edge `(cOld, pOld, trOld) ∈ af.parentOf` when we know how
    -- `af'` relates to `af`.
    have hPreserveOld :
        af'.parentOf = (childSym, parentSym, tr) :: af.parentOf →
        (∀ v, af'.findRoot v = if af.findRoot v == childSym then af.findRoot parentSym else af.findRoot v) →
        (∀ v, af.findRoot v ≠ childSym → af'.chainIsDiagonal v = af.chainIsDiagonal v) →
        (∀ x, x ∈ af.eliminatedEdges → x ∈ af'.eliminatedEdges) →
        (∀ v ∈ af.parentOf.map Prod.fst, af'.isGrown v = af.isGrown v) →
        (∀ cOld pOld trOld, (cOld, pOld, trOld) ∈ af.parentOf →
          af'.physBoundsOf? pOld = af.physBoundsOf? pOld ∧
          (pOld ∈ af'.wasGrown ↔ pOld ∈ af.wasGrown)) →
        (hasAliasChild af childSym = true →
          rootNode.isInput = false ∧ rootNode.isConstant = false ∧
          hasAnyFoldOrSlide fp (af.findRoot parentSym) = false ∧
          hasAnyFoldOrSlide fp childSym = false ∧
          treeHasNoPaddedChild af childSym = true ∧
          (treeHasShiftedMakeBuffer af childSym = true →
            rootNode.isOutput = false ∧ af.chainIsDiagonal parentSym = true ∧
            match tr.emitKind with | .cropOnly _ | .shiftedMakeBuffer _ _ => true | _ => false)) →
        ∀ cOld pOld trOld, (cOld, pOld, trOld) ∈ af.parentOf →
          AliasEdgeValid spec fp af' cOld pOld trOld := by
      intro hParEq hRootStep hDiagUnch hElimMono hGrownOldC hPhysOldP hChainCase cOld pOld trOld hOldMem
      have hOldV := hInv.edges_valid cOld pOld trOld hOldMem
      rcases hOldV with ⟨chO, paO, sfO, sinpO, oO, hChO, hPaO, hSfO, hOutsO, hSinpO, hKindO,
        hFwdO, hBwdO, hUnpElimO, hInO, hOutO, hConO, hProdO, hAncO, hElemO, hPLenO, hOLenO, hILenO,
        hOSafeO, hSSafeO, hEkO, hCoordO, hUnpO, hPadO, hFoldCO, hGrownCO, hExtRO, hNonExtO⟩
      have hParEq' : ∀ u, u ≠ childSym → af'.parentOf? u = af.parentOf? u := by
        intro u hne
        unfold AliasForest.parentOf?
        rw [hParEq, List.find?_cons, beq_false_of_ne (Ne.symm hne)]
      have hNoNewChildOfFwdPad : trOld.isPadded = true → trOld.isForward = true →
          ∀ c' p' tr', (c', p', tr') ∈ af'.parentOf → p' = cOld → False := by
        intro hp hf c' p' tr' hm hpEq
        rw [hParEq, List.mem_cons] at hm
        rcases hm with hEq | hM
        · rcases Prod.mk.inj hEq with ⟨_, hEq2⟩
          rcases Prod.mk.inj hEq2 with ⟨rfl, _⟩
          have hPCOld := (parentOf?_eq_some_iff hInv.acyclic.1).mpr hOldMem
          rw [hpEq] at hFwdPadP
          simp [isForwardPaddedChild, hPCOld, hp, hf] at hFwdPadP
        · exact (hPadO hp).2.2.2 hf |>.2.2.2.2.2 c' p' tr' hM hpEq
      have hCOldNotGrown' : af'.isGrown cOld = false := by
        rw [hGrownOldC cOld (List.mem_map.mpr ⟨(cOld, pOld, trOld), hOldMem, rfl⟩)]; exact hGrownCO
      obtain ⟨hPhysP, hWasP⟩ := hPhysOldP cOld pOld trOld hOldMem
      have hChA' : ForestAcyclic af' := by
        have hEqA : af'.parentOf = ({ af with parentOf := (childSym, parentSym, tr) :: af.parentOf } : AliasForest).parentOf := hParEq
        exact ⟨hEqA ▸ hA'.1, hEqA ▸ hA'.2⟩
      by_cases hROld : af.findRoot pOld ≠ childSym
      · -- Case A: `(cOld, pOld, trOld)` is in a different tree from `childSym`.
        have hRootEq : af'.findRoot pOld = af.findRoot pOld := by
          rw [hRootStep, beq_false_of_ne hROld]; rfl
        have hPOldNeChild : pOld ≠ childSym := fun hEq => hROld (hEq ▸ hRootChild)
        refine ⟨chO, paO, sfO, sinpO, oO, hChO, hPaO, hSfO, hOutsO, hSinpO, hKindO,
          hFwdO, hBwdO, (fun hp => ⟨(hUnpElimO hp).1, hElimMono _ (hUnpElimO hp).2⟩),
          hInO, hOutO, hConO, hProdO, hAncO, hElemO, hPLenO, hOLenO, hILenO,
          hOSafeO, hSSafeO, ?_, hCoordO, hUnpO, ?_, hFoldCO, hCOldNotGrown', ?_, ?_⟩
        · cases hEt : trOld.emitKind with
          | cropOnly _ => simpa [hEt] using hEkO
          | sliceView _ => simpa [hEt] using hEkO
          | transposeView _ _ => simpa [hEt] using hEkO
          | shiftedMakeBuffer _ _ =>
            simp only [hEt] at hEkO ⊢
            rw [hRootEq, hDiagUnch pOld hROld]; exact hEkO
        · intro hp
          have hP := hPadO hp
          refine ⟨hRootEq.symm ▸ hP.1, hP.2.1, hP.2.2.1, fun hf => ?_⟩
          have hF := hP.2.2.2 hf
          exact ⟨hF.1, (hParEq' pOld hPOldNeChild).trans hF.2.1, hF.2.2.1, hF.2.2.2.1, hF.2.2.2.2.1,
            hNoNewChildOfFwdPad hp hf⟩
        · intro rn hRn hExt
          rw [hRootEq] at hRn; exact hExtRO rn hRn hExt
        · intro rn hRn hNI hNC
          rw [hRootEq] at hRn
          have hN := hNonExtO rn hRn hNI hNC
          refine ⟨hN.1, (fun hF => hN.2.1 (hRootEq ▸ hF)), (fun hFold => ?_), ?_⟩
          · rw [hRootEq] at hFold
            have hF := hN.2.2.1 hFold
            exact ⟨hF.1, hF.2.1, (hParEq' pOld hPOldNeChild).trans hF.2.2.1, hF.2.2.2⟩
          · intro cAP pO h1 h2
            have hB := hN.2.2.2 cAP pO h1 h2
            refine ⟨hB.1, hB.2.1, fun hNotG => hB.2.2.1 (fun ⟨hf, hp, hm⟩ => hNotG ⟨hf, hp, hWasP.mpr hm⟩),
              fun pPhys hP => hB.2.2.2 pPhys (hPhysP ▸ hP)⟩
      · -- Case B: `af.findRoot pOld = childSym` (re-rooting `childSym`'s tree onto `parentSym`).
        push Not at hROld
        have hHasChild : hasAliasChild af childSym = true :=
          hasAliasChild_of_edge_root hInv.acyclic hOldMem hROld
        obtain ⟨hRnNI, hRnNC, hRnNoFold, hChildNoFold, hNoPadSub, hShiftSub⟩ := hChainCase hHasChild
        have hRootEq : af'.findRoot pOld = af.findRoot parentSym := by
          rw [hRootStep, hROld, beq_self_eq_true]; rfl
        have hTrOldNotPad : trOld.isPadded = false := by
          have hAll := List.all_eq_true.mp hNoPadSub (cOld, pOld, trOld) hOldMem
          cases h0 : trOld.isPadded <;> simp [hROld, h0] at hAll ⊢
        -- Old root was `childSym`, which has `child.isInput = false ∧ child.isConstant = false`.
        have hOldNonExt := hNonExtO child (by rw [hROld]; exact hChildF) hCNotIn hCNotConst
        have hPOldNoFold : hasAnyFoldOrSlide fp pOld = false := by
          cases h0 : hasAnyFoldOrSlide fp pOld with
          | false => rfl
          | true =>
            have hPNone := (hOldNonExt.2.2.1 (Or.inr h0)).2.2.1
            have hEq := (findRoot_of_parentOf?_none hPNone).symm.trans hROld
            subst hEq; rw [hChildNoFold] at h0; cases h0
        refine ⟨chO, paO, sfO, sinpO, oO, hChO, hPaO, hSfO, hOutsO, hSinpO, hKindO,
          hFwdO, hBwdO, (fun hp => ⟨(hUnpElimO hp).1, hElimMono _ (hUnpElimO hp).2⟩),
          hInO, hOutO, hConO, hProdO, hAncO, hElemO, hPLenO, hOLenO, hILenO,
          hOSafeO, hSSafeO, ?_, hCoordO, hUnpO, (fun hp => by rw [hTrOldNotPad] at hp; cases hp),
          hFoldCO, hCOldNotGrown', ?_, ?_⟩
        · cases hEt : trOld.emitKind with
          | cropOnly _ => simpa [hEt] using hEkO
          | sliceView _ => simpa [hEt] using hEkO
          | transposeView _ _ => simpa [hEt] using hEkO
          | shiftedMakeBuffer _ _ =>
            simp only [hEt] at hEkO ⊢
            have hHasSh : treeHasShiftedMakeBuffer af childSym = true :=
              List.any_eq_true.mpr ⟨(cOld, pOld, trOld), hOldMem, by simp [hROld, hEt]⟩
            obtain ⟨hRnNO, hParDiag, hEkDiag⟩ := hShiftSub hHasSh
            have hDiagP' : af'.chainIsDiagonal pOld = true := by
              have h1 := chainIsDiagonal_add_edge hInv.acyclic hUnaliased hDiffRoot hParDiag hEkDiag pOld hEkO.2.2.2.2.2.1
              have hEqD : af'.chainIsDiagonal pOld =
                  ({ af with parentOf := (childSym, parentSym, tr) :: af.parentOf } : AliasForest).chainIsDiagonal pOld := by
                unfold AliasForest.chainIsDiagonal
                have hGo : ∀ (k : Nat) (w : Var),
                    af'.chainIsDiagonalFuel k w =
                    ({ af with parentOf := (childSym, parentSym, tr) :: af.parentOf } : AliasForest).chainIsDiagonalFuel k w := by
                  intro k; induction k with
                  | zero => intro _; rfl
                  | succ k' ih =>
                    intro w; simp only [AliasForest.chainIsDiagonalFuel, AliasForest.parentOf?, hParEq]
                    cases _ : (((childSym, parentSym, tr) :: af.parentOf).find? (fun p => p.1 == w)).map Prod.snd with
                    | none => rfl
                    | some pr => cases pr.2.emitKind <;> simp [ih pr.1]
                rw [hParEq]; exact hGo _ pOld
              rw [hEqD]; exact h1
            exact ⟨hEkO.1, hEkO.2.1, hEkO.2.2.1, hEkO.2.2.2.1,
              ⟨rootNode, hRootEq.symm ▸ hRootF, hRnNI, hRnNO, hRnNC⟩, hDiagP', hEkO.2.2.2.2.2.2⟩
        · intro rn hRn hExt
          rw [hRootEq, hRootF, Option.some.injEq] at hRn; subst rn
          rcases hExt with hI | hC
          · rw [hRnNI] at hI; cases hI
          · rw [hRnNC] at hC; cases hC
        · intro rn hRn _ _
          have hRnNoFoldPure : hasAnyFold fp (af.findRoot parentSym) = false := by
            unfold hasAnyFoldOrSlide at hRnNoFold
            unfold hasAnyFold
            cases hBF : fp.findBufFold? (af.findRoot parentSym) with
            | none => rfl
            | some bf => simp only [hBF, Bool.or_eq_false_iff] at hRnNoFold; exact hRnNoFold.1
          refine ⟨hOldNonExt.1, (fun hF => by rw [hRootEq, hRnNoFoldPure] at hF; cases hF), (fun hFold => ?_), ?_⟩
          · rw [hRootEq, hRnNoFold, hPOldNoFold] at hFold; simp at hFold
          · intro cAP pO h1 h2
            have hB := hOldNonExt.2.2.2 cAP pO h1 h2
            refine ⟨hB.1, hB.2.1, fun _ => hB.2.2.1 (by simp [hTrOldNotPad]),
              fun pPhys hP => hB.2.2.2 pPhys (hPhysP ▸ hP)⟩
    -- Helper: `af'` root/diag equality when `af'.parentOf = (childSym, parentSym, tr) :: af.parentOf`.
    have hNewRootOf : ∀ (afX : AliasForest), afX.parentOf = (childSym, parentSym, tr) :: af.parentOf →
        (∀ v, afX.findRoot v = if af.findRoot v == childSym then af.findRoot parentSym else af.findRoot v) ∧
        (∀ v, af.findRoot v ≠ childSym → afX.chainIsDiagonal v = af.chainIsDiagonal v) := by
      intro afX hParX
      constructor
      · intro v
        have hGo : ∀ (k : Nat) (w : Var),
            afX.findRootFuel k w = ({ af with parentOf := (childSym, parentSym, tr) :: af.parentOf } : AliasForest).findRootFuel k w := by
          intro k; induction k with
          | zero => intro _; rfl
          | succ k' ih =>
            intro w; simp only [AliasForest.findRootFuel, AliasForest.parentOf?, hParX]
            cases _ : (((childSym, parentSym, tr) :: af.parentOf).find? (fun p => p.1 == w)).map Prod.snd with
            | none => rfl
            | some pr => exact ih pr.1
        have hEq1 : afX.findRoot v = ({ af with parentOf := (childSym, parentSym, tr) :: af.parentOf } : AliasForest).findRoot v := by
          unfold AliasForest.findRoot; rw [hParX]; exact hGo _ v
        exact hEq1.trans (hNewRoot v)
      · intro v hNe
        have hGo : ∀ (k : Nat) (w : Var),
            afX.chainIsDiagonalFuel k w = ({ af with parentOf := (childSym, parentSym, tr) :: af.parentOf } : AliasForest).chainIsDiagonalFuel k w := by
          intro k; induction k with
          | zero => intro _; rfl
          | succ k' ih =>
            intro w; simp only [AliasForest.chainIsDiagonalFuel, AliasForest.parentOf?, hParX]
            cases _ : (((childSym, parentSym, tr) :: af.parentOf).find? (fun p => p.1 == w)).map Prod.snd with
            | none => rfl
            | some pr => cases pr.2.emitKind <;> simp [ih pr.1]
        have hEq1 : afX.chainIsDiagonal v = ({ af with parentOf := (childSym, parentSym, tr) :: af.parentOf } : AliasForest).chainIsDiagonal v := by
          unfold AliasForest.chainIsDiagonal; rw [hParX]; exact hGo _ v
        exact hEq1.trans (hUnch v hNe).2
    -- Helper: `af.findRoot parentSym ≠ childSym` so `parentSym` keeps its root & chainIsDiagonal in `af'`.
    have hParRootNeChild : af.findRoot parentSym ≠ childSym := fun hEq => hDiffRoot (hRootChild.trans hEq.symm)
    -- Helper: `parentSym ≠ childSym`.
    have hParNeChild : parentSym ≠ childSym := fun hEq => hParRootNeChild (hEq ▸ hRootChild)
    -- Helper: `mapChildBoxToParent` safe/bounded/length at `parent.storeAt`.
    have hChildAtParProps : ∀ cAP, fp.rawBoundsAt parent.storeAt childSym = some cAP →
        cAP.length = child.expr.dims.length ∧
        BoxSafe (OkVarAtFoldScope fp parent.storeAt) cAP ∧
        isBoundedBox cAP = true ∧
        (mapChildBoxToParent tr cAP parent.expr.dims.length).length = parent.expr.dims.length ∧
        BoxSafe (OkVarAtFoldScope fp parent.storeAt) (mapChildBoxToParent tr cAP parent.expr.dims.length) ∧
        isBoundedBox (mapChildBoxToParent tr cAP parent.expr.dims.length) = true := by
      intro cAP hCAP
      obtain ⟨hCSym, hCBMem, hCIn, _, _, _⟩ := findNode?_basic hfv hChildF
      have hCBsym : child.expr.sym = childSym := by
        obtain ⟨b, hbM, hbS⟩ := List.mem_map.mp (by rw [← ha.nodes_map]; exact List.mem_map.mpr ⟨child, List.mem_of_find?_eq_some hChildF, hCSym⟩)
        obtain ⟨n', hF', _, hE', _⟩ := ha.nodes_complete b hbM
        rw [hbS, hChildF, Option.some.injEq] at hF'; subst n'; rw [hE']; exact hbS
      obtain ⟨rawB, _, hRawB, _, hLenB, _, hSafeB, _, hBndB⟩ := hfv.bounds_complete parent.storeAt hParentStLt child.expr hCBMem
      rw [hCBsym] at hRawB hBndB
      rw [hRawB, Option.some.injEq] at hCAP; subst hCAP
      have hCNotInList : childSym ∉ spec.inputs := by
        intro hm; have := hCIn.symm; rw [decide_eq_true_eq.mpr hm] at this; rw [hCNotIn] at this; cases this
      have hBndTrue : isBoundedBox rawB = true := (hBndB hCNotInList).1
      have hOffFold : ∀ off ∈ tr.offsets, ExprSafe (OkVarAtFoldScope fp parent.storeAt) off := fun off hoff =>
        exprSafe_mono (fun _ hv => okVarAtScope_zero_to_foldScope hfv hParentStLt hv) (hOffSafe off hoff)
      have hSlFold : ∀ s? ∈ tr.outputSlice, ∀ e, s? = some e → ExprSafe (OkVarAtFoldScope fp parent.storeAt) e :=
        fun s? hs? e he => exprSafe_mono (fun _ hv => okVarAtScope_zero_to_foldScope hfv hParentStLt hv) (hSlSafe s? hs? e he)
      have hMapLen : (mapChildBoxToParent tr rawB parent.expr.dims.length).length = parent.expr.dims.length := by
        apply mapChildBoxToParent_length
        cases hEt : tr.emitKind with
        | cropOnly _ => simp only [hEt] at hEkSpec; omega
        | _ => trivial
      have hMapSafe : BoxSafe (OkVarAtFoldScope fp parent.storeAt) (mapChildBoxToParent tr rawB parent.expr.dims.length) := by
        apply mapChildBoxToParent_safe hSafeB hOffFold hSlFold
        cases hEt : tr.emitKind with
        | sliceView sl => simp only [hEt] at hEkSpec; exact hEkSpec.2.2.2.1
        | shiftedMakeBuffer offs _ => simp only [hEt] at hEkSpec; exact hEkSpec.1
        | _ => trivial
      have hMapBnd : isBoundedBox (mapChildBoxToParent tr rawB parent.expr.dims.length) = true := by
        apply mapChildBoxToParent_bounded hBndTrue
        cases hEt : tr.emitKind with
        | cropOnly _ => simp only [hEt] at hEkSpec; omega
        | sliceView sl =>
          simp only [hEt] at hEkSpec; exact ⟨hEkSpec.2.2.2.2.1, by omega⟩
        | transposeView perm _ =>
          simp only [hEt] at hEkSpec
          intro pd hpd cd hF
          have hMem := List.mem_of_find?_eq_some hF
          obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hMem
          have hk' : k < perm.length := by simpa using hk
          rw [List.getElem_zipIdx, Prod.mk.injEq] at hgk
          have hCdEq : cd = k := by simpa using hgk.2.symm
          have hPLenP : perm.length = child.expr.dims.length := hEkSpec.2.1 ▸ hPermLen
          omega
        | shiftedMakeBuffer _ _ => simp only [hEt] at hEkSpec; omega
      exact ⟨hLenB, hSafeB, hBndTrue, hMapLen, hMapSafe, hMapBnd⟩
    -- Helper: `hasAliasChild af childSym = false → childSym ∉ af.wasGrown`.
    have hNotGrownOfNoChild : hasAliasChild af childSym = false → childSym ∉ af.wasGrown := fun hNoCh hm => by
      have := hInv.grown_has_child childSym hm; rw [hNoCh] at this; cases this
    -- Helper: common `AliasEdgeValid` constructor for the new edge `(childSym, parentSym, tr)`
    -- in `af'`.
    have hMakeNewEdge :
        af'.parentOf = (childSym, parentSym, tr) :: af.parentOf →
        (∀ v, af'.findRoot v = if af.findRoot v == childSym then af.findRoot parentSym else af.findRoot v) →
        (∀ v, af.findRoot v ≠ childSym → af'.chainIsDiagonal v = af.chainIsDiagonal v) →
        (tr.isPadded = false → (tr.copyFunc, tr.inputIdx) ∈ af'.eliminatedEdges) →
        hasAnyFoldOrSlide fp childSym = false →
        af'.isGrown childSym = false →
        (∀ rn, fp.base.findNode? (af.findRoot parentSym) = some rn →
          (rn.isInput = true ∨ rn.isConstant = true) →
          tr.isForward = true ∧ tr.isPadded = false ∧
          isSrcOfUnsafeCopyForExtRoot spec childSym = false ∧
          isLoopCroppedAnywhere fp.base childSym = false ∧
          (match tr.emitKind with
           | .cropOnly true =>
             ∀ cb, rn.expr.constant = some cb → cb.dims.length ≤ rn.expr.dims.length
           | .transposeView _ true =>
             rn.isInput = false ∧
             ∃ cb, rn.expr.constant = some cb ∧ cb.dims.length = rn.expr.dims.length ∧
               ∀ d ∈ cb.dims, d.stride ≠ 0
           | _ => False)) →
        (tr.isPadded = true →
          hasAnyFoldOrSlide fp (af.findRoot parentSym) = false ∧
          hasAnyFoldOrSlide fp parentSym = false ∧
          (tr.isForward = true →
            parent.storeAt = child.storeAt ∧
            af'.parentOf? parentSym = none ∧
            parent.isInput = false ∧ parent.isOutput = false ∧ parent.isConstant = false ∧
            hasAliasChild af childSym = false)) →
        (∀ rn, fp.base.findNode? (af.findRoot parentSym) = some rn →
          rn.isInput = false → rn.isConstant = false →
          (hasAnyFoldOrSlide fp (af.findRoot parentSym) = true ∨ hasAnyFoldOrSlide fp parentSym = true →
            tr.isForward = true ∧ tr.isPadded = false ∧ af'.parentOf? parentSym = none ∧
            isLoopCroppedAnywhere fp.base childSym = false ∧
            (∀ d fi, fp.dimFoldAt parentSym d = some fi → allConsumersInLoop fp.base fi.loopRef childSym = true) ∧
            (∀ si, fp.slideInfoOf parentSym = some si → allConsumersInLoop fp.base si.loopRef childSym = true)) ∧
          (∀ childAtPar parentOrig,
            fp.rawBoundsAt parent.storeAt childSym = some childAtPar →
            fp.rawBoundsAt parent.storeAt parentSym = some parentOrig →
            let mapped := mapChildBoxToParent tr childAtPar parent.expr.dims.length
            (tr.isMultiInput = true →
              tr.isForward = false ∧ tr.isPadded = false ∧
              multiInputSliceSafe sf tr.inputIdx parent.expr.dims.length mapped parentOrig = true) ∧
            (tr.isForward = false → tr.isPadded = false → sinp.outputCrop.isEmpty = false →
              proveBoxSubset mapped sinp.outputCrop = true) ∧
            ((¬ (tr.isForward = true ∧ tr.isPadded = true ∧ parentSym ∈ af'.wasGrown)) →
              proveBoxSubset mapped parentOrig = true) ∧
            (∀ pPhys,
              (match af'.physBoundsOf? parentSym with | some bx => bx | none => parentOrig) = pPhys →
              ∀ fnEnv env, BoxEvalCovers fnEnv env mapped pPhys))) →
        AliasEdgeValid spec fp af' childSym parentSym tr := by
      intro hParEq hRootStep hDiagUnch hNewElim hCNoFold hCGrown' hExtClause hPadClause hNonExtClause
      have hPRootEq : af'.findRoot parentSym = af.findRoot parentSym := by
        rw [hRootStep, beq_false_of_ne hParRootNeChild]; rfl
      have hPDiagEq : af'.chainIsDiagonal parentSym = af.chainIsDiagonal parentSym :=
        hDiagUnch parentSym hParRootNeChild
      refine ⟨child, parent, sf, sinp, o, hChildF, hParentF, hSfFind, hSfOuts, hSinpAt,
        ⟨copyOp, hSfKind⟩, hFwdBufs, hBwdBufs, (fun hp => ⟨hMultiEq hp, hNewElim hp⟩),
        hCNotIn, hCNotOut, hCNotConst, hHasProd,
        hAnc, hElemEq, hPermLen, hOffLen, hInhLen, hOffSafe, hSlSafe, ?_, hCoordEq,
        hUnpCropOk, ?_, hCNoFold, hCGrown', ?_, ?_⟩
      · cases hEt : tr.emitKind with
        | cropOnly nc =>
          simp only [hEt] at hEkSpec ⊢
          refine ⟨hEkSpec.1, hEkSpec.2.1, hEkSpec.2.2.1, fun hnc => ?_⟩
          have hExt := hExtClause rootNode hRootF ((hEkSpec.2.2.2.2 hnc).2 rootNode hRootF)
          exact ⟨hExt.1, hExt.2.1, hExt.2.2.1, hExt.2.2.2.1⟩
        | sliceView sl =>
          simp only [hEt] at hEkSpec ⊢
          exact ⟨hEkSpec.1, hEkSpec.2.1, hEkSpec.2.2.1, hEkSpec.2.2.2.2.1,
            hEkSpec.2.2.2.2.2.1, hEkSpec.2.2.2.2.2.2.1, hEkSpec.2.2.2.2.2.2.2⟩
        | transposeView perm nc =>
          simp only [hEt] at hEkSpec ⊢
          refine ⟨hEkSpec.1, hEkSpec.2.1, hEkSpec.2.2.1, hEkSpec.2.2.2.1, hEkSpec.2.2.2.2.1, fun hnc => ?_⟩
          have hExt := hExtClause rootNode hRootF ((hEkSpec.2.2.2.2.2.2 hnc).2 rootNode hRootF)
          exact ⟨hExt.1, hExt.2.2.1, hExt.2.2.2.1⟩
        | shiftedMakeBuffer offs inh =>
          simp only [hEt] at hEkSpec ⊢
          rw [hPRootEq, hPDiagEq]
          refine ⟨hEkSpec.1, hEkSpec.2.1, hEkSpec.2.2.1, hEkSpec.2.2.2.1, hEkSpec.2.2.2.2.1,
            hEkSpec.2.2.2.2.2.1, fun d hd => ?_⟩
          cases hFwd0 : tr.isForward with
          | true => exact (hEkSpec.2.2.2.2.2.2 d hd).1 hFwd0
          | false =>
            have hInhF : inh.getD d false = false := (hEkSpec.2.2.2.2.2.2 d hd).2 hFwd0
            have hNoFoldP : (fp.dimFoldAt parentSym d).isSome = false := by
              obtain ⟨rn, hRnF, hNI, _, hNC⟩ := hEkSpec.2.2.2.2.1
              have hNonE := hNonExtClause rn hRnF hNI hNC
              cases hDF : fp.dimFoldAt parentSym d with
              | none => rfl
              | some fi =>
                exfalso
                have hHasF : hasAnyFoldOrSlide fp parentSym = true := by
                  unfold FoldedPipeline.dimFoldAt at hDF
                  unfold hasAnyFoldOrSlide
                  cases hBF : fp.findBufFold? parentSym with
                  | none => simp [hBF] at hDF
                  | some bf =>
                    simp only [hBF] at hDF ⊢
                    have hMem : some fi ∈ bf.foldFactors := by
                      cases hG : bf.foldFactors[d]? with
                      | none => simp [hG] at hDF
                      | some x =>
                        simp only [hG, Option.bind_some, id_eq] at hDF; subst x
                        exact List.mem_of_getElem? hG
                    have hAny : bf.foldFactors.any Option.isSome = true :=
                      List.any_eq_true.mpr ⟨some fi, hMem, rfl⟩
                    simp [hAny]
                have hT := (hNonE.1 (Or.inr hHasF)).1
                rw [hFwd0] at hT; cases hT
            exact ⟨by rw [hInhF, hNoFoldP], fun h => by rw [hInhF] at h; cases h⟩
      · intro hp
        have hP := hPadClause hp
        refine ⟨hPRootEq.symm ▸ hP.1, hP.2.1, hPadCropOk hp, fun hf => ?_⟩
        have hF := hP.2.2 hf
        refine ⟨hF.1, hF.2.1, hF.2.2.1, hF.2.2.2.1, hF.2.2.2.2.1, fun c' p' tr' hm hpEq => ?_⟩
        rw [hParEq, List.mem_cons] at hm
        rcases hm with hEq | hM
        · rcases Prod.mk.inj hEq with ⟨_, hEq2⟩
          rcases Prod.mk.inj hEq2 with ⟨rfl, _⟩
          exact hParNeChild hpEq
        · have hAny : hasAliasChild af childSym = true :=
            List.any_eq_true.mpr ⟨(c', p', tr'), hM, by simp [hpEq]⟩
          rw [hF.2.2.2.2.2] at hAny; cases hAny
      · intro rn hRn hExt
        rw [hPRootEq] at hRn; exact hExtClause rn hRn hExt
      · intro rn hRn hNI hNC
        rw [hPRootEq] at hRn ⊢
        have hNE := hNonExtClause rn hRn hNI hNC
        refine ⟨?_, ?_, hNE.1, hNE.2⟩
        · cases hEt : tr.emitKind with
          | cropOnly nc =>
            simp only [hEt] at hEkSpec
            cases nc with
            | false => rfl
            | true =>
              rcases (hEkSpec.2.2.2.2 rfl).2 rn hRn with h | h <;> simp [hNI, hNC] at h
          | transposeView perm nc =>
            simp only [hEt] at hEkSpec
            cases nc with
            | false => rfl
            | true =>
              rcases (hEkSpec.2.2.2.2.2.2 rfl).2 rn hRn with h | h <;> simp [hNI, hNC] at h
          | sliceView _ => trivial
          | shiftedMakeBuffer _ _ => trivial
        · intro hHasF
          have hFS : hasAnyFoldOrSlide fp (af.findRoot parentSym) = true := by
            unfold hasAnyFold at hHasF
            unfold hasAnyFoldOrSlide
            cases hBF : fp.findBufFold? (af.findRoot parentSym) with
            | none => simp [hBF] at hHasF
            | some bf => simp [hBF] at hHasF ⊢; exact Or.inl hHasF
          have hFInfo := hNE.1 (Or.inl hFS)
          have hParNoneOld : af.parentOf? parentSym = none := by
            have h1 := hFInfo.2.2.1
            unfold AliasForest.parentOf? at h1 ⊢
            rw [hParEq, List.find?_cons, beq_false_of_ne (Ne.symm hParNeChild)] at h1
            exact h1
          have hParRootEqSelf : af.findRoot parentSym = parentSym := findRoot_of_parentOf?_none hParNoneOld
          rw [hParRootEqSelf] at hHasF
          cases hEt : tr.emitKind with
          | shiftedMakeBuffer offs inh => exact ⟨offs, inh, rfl⟩
          | cropOnly nc =>
            simp only [hEt] at hEkSpec
            have hNF := hEkSpec.2.2.2.1 hFInfo.1
            rw [hHasF] at hNF; cases hNF
          | transposeView perm nc =>
            simp only [hEt] at hEkSpec
            have hNF := hEkSpec.2.2.2.2.2.1 hFInfo.1
            rw [hHasF] at hNF; cases hNF
          | sliceView sl =>
            simp only [hEt] at hEkSpec
            have hF := hEkSpec.1
            rw [hFInfo.1] at hF; cases hF
    -- Helper: `hasAliasChild` is preserved when cons-ing a new edge onto `parentOf`.
    have hHasChildMono : ∀ v, hasAliasChild af v = true →
        hasAliasChild { af with parentOf := (childSym, parentSym, tr) :: af.parentOf } v = true := fun v h => by
      obtain ⟨e, he, hp⟩ := List.any_eq_true.mp h
      exact List.any_eq_true.mpr ⟨e, List.mem_cons_of_mem _ he, hp⟩
    -- Helper: `parentOf? u` for `u ≠ childSym` is unchanged when cons-ing `(childSym, parentSym, tr)`.
    have hParOfNe : ∀ (afX : AliasForest), afX.parentOf = (childSym, parentSym, tr) :: af.parentOf →
        ∀ u, u ≠ childSym → afX.parentOf? u = af.parentOf? u := by
      intro afX hParX u hne
      unfold AliasForest.parentOf?
      rw [hParX, List.find?_cons, beq_false_of_ne (Ne.symm hne)]
    -- Helper: `grown_valid` preserved when `wasGrown` and `physBounds` are unchanged and `childSym ∉ af.wasGrown`.
    have hGrownUnch : ∀ (afX : AliasForest),
        afX.parentOf = (childSym, parentSym, tr) :: af.parentOf →
        afX.wasGrown = af.wasGrown →
        afX.physBounds = af.physBounds →
        childSym ∉ af.wasGrown →
        ∀ v ∈ afX.wasGrown,
          ∃ n pBox origBox,
            fp.base.findNode? v = some n ∧
            n.isInput = false ∧ n.isOutput = false ∧ n.isConstant = false ∧
            afX.parentOf? v = none ∧
            hasAnyFoldOrSlide fp v = false ∧
            afX.physBoundsOf? v = some pBox ∧
            fp.rawBoundsAt n.storeAt v = some origBox ∧
            pBox.length = n.expr.dims.length ∧
            BoxSafe (OkVarAtFoldScope fp n.storeAt) pBox ∧
            isBoundedBox pBox = true ∧
            (∀ fnEnv env, BoxEvalSub fnEnv env origBox pBox) := by
      intro afX hParX hWG hPB hCNG v hv
      rw [hWG] at hv
      obtain ⟨n, pBox, origBox, h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12⟩ := hInv.grown_valid v hv
      have hvNe : v ≠ childSym := fun hEq => hCNG (hEq ▸ hv)
      refine ⟨n, pBox, origBox, h1, h2, h3, h4, (hParOfNe afX hParX v hvNe).trans h5, h6, ?_, h8, h9, h10, h11, h12⟩
      unfold AliasForest.physBoundsOf?; rw [hPB]; exact h7
    -- Helper: `tree_at_most_one_padded` preserved when adding `(childSym, parentSym, tr)`.
    have hPadUnique : ∀ (afX : AliasForest),
        afX.parentOf = (childSym, parentSym, tr) :: af.parentOf →
        (∀ v, afX.findRoot v = if af.findRoot v == childSym then af.findRoot parentSym else af.findRoot v) →
        (tr.isPadded = true → treeHasNoPaddedChild af (af.findRoot parentSym) = true ∧ treeHasNoPaddedChild af childSym = true) →
        (tr.isPadded = false → hasAliasChild af childSym = true → treeHasNoPaddedChild af childSym = true) →
        ∀ c1 p1 tr1 c2 p2 tr2,
          (c1, p1, tr1) ∈ afX.parentOf → (c2, p2, tr2) ∈ afX.parentOf →
          afX.findRoot p1 = afX.findRoot p2 →
          tr1.isPadded = true → tr2.isPadded = true → c1 = c2 := by
      intro afX hParX hRootX hPadNew hUnpadChain c1 p1 tr1 c2 p2 tr2 h1 h2 hR hP1 hP2
      have hOldNotChildRoot : ∀ cO pO tO, (cO, pO, tO) ∈ af.parentOf → tO.isPadded = true → af.findRoot pO ≠ childSym := by
        intro cO pO tO hmO hpO hEqR
        have hNoP : treeHasNoPaddedChild af childSym = true := by
          cases hTP : tr.isPadded with
          | true => exact (hPadNew hTP).2
          | false => exact hUnpadChain hTP (hasAliasChild_of_edge_root hInv.acyclic hmO hEqR)
        have hAll := List.all_eq_true.mp hNoP (cO, pO, tO) hmO
        simp [hEqR, hpO] at hAll
      rw [hParX] at h1 h2
      rcases List.mem_cons.mp h1 with h1New | h1Old <;> rcases List.mem_cons.mp h2 with h2New | h2Old
      · rcases Prod.mk.inj h1New with ⟨rfl, _⟩; rcases Prod.mk.inj h2New with ⟨rfl, _⟩; rfl
      · rcases Prod.mk.inj h1New with ⟨rfl, h1b⟩; rcases Prod.mk.inj h1b with ⟨rfl, rfl⟩
        have hNe2 := hOldNotChildRoot c2 p2 tr2 h2Old hP2
        simp only [hRootX p1, beq_false_of_ne hParRootNeChild, hRootX p2, beq_false_of_ne hNe2,
          Bool.false_eq_true, ↓reduceIte] at hR
        have hAll := List.all_eq_true.mp (hPadNew hP1).1 (c2, p2, tr2) h2Old
        simp [hR.symm, hP2] at hAll
      · rcases Prod.mk.inj h2New with ⟨rfl, h2b⟩; rcases Prod.mk.inj h2b with ⟨rfl, rfl⟩
        have hNe1 := hOldNotChildRoot c1 p1 tr1 h1Old hP1
        simp only [hRootX p1, beq_false_of_ne hNe1, hRootX p2, beq_false_of_ne hParRootNeChild,
          Bool.false_eq_true, ↓reduceIte] at hR
        have hAll := List.all_eq_true.mp (hPadNew hP2).1 (c1, p1, tr1) h1Old
        simp [hR, hP1] at hAll
      · have hNe1 := hOldNotChildRoot c1 p1 tr1 h1Old hP1
        have hNe2 := hOldNotChildRoot c2 p2 tr2 h2Old hP2
        simp only [hRootX p1, beq_false_of_ne hNe1, hRootX p2, beq_false_of_ne hNe2,
          Bool.false_eq_true, ↓reduceIte] at hR
        exact hInv.tree_at_most_one_padded c1 p1 tr1 c2 p2 tr2 h1Old h2Old hR hP1 hP2
    -- Helper: `eliminated_valid` when `tr.isPadded = false` and `eliminatedEdges` adds `(sf.orig.id, tr.inputIdx)`.
    have hElimAdd : ∀ (afX : AliasForest),
        afX.parentOf = (childSym, parentSym, tr) :: af.parentOf →
        afX.eliminatedEdges = (sf.orig.id, tr.inputIdx) :: af.eliminatedEdges →
        tr.isPadded = false →
        ∀ fid idx, (fid, idx) ∈ afX.eliminatedEdges →
          ∃ c p t, (c, p, t) ∈ afX.parentOf ∧ t.copyFunc = fid ∧ t.inputIdx = idx ∧ t.isPadded = false := by
      intro afX hParX hElX hPF fid idx hm
      rw [hElX, List.mem_cons] at hm
      rcases hm with hEq | hOld
      · rcases Prod.mk.inj hEq with ⟨rfl, rfl⟩
        exact ⟨childSym, parentSym, tr, by rw [hParX]; exact List.mem_cons_self, hCopyId, rfl, hPF⟩
      · obtain ⟨c, p, t, hmP, h1, h2, h3⟩ := hInv.eliminated_valid fid idx hOld
        exact ⟨c, p, t, by rw [hParX]; exact List.mem_cons_of_mem _ hmP, h1, h2, h3⟩
    -- Helper: `extOut_tree_producers_total` preserved across any edge addition!
    have hExtOutTotal : ∀ (afX : AliasForest),
        (∀ v, afX.findRoot v = if af.findRoot v == childSym then af.findRoot parentSym else af.findRoot v) →
        (rootNode.isOutput = true → treeProducersTotalForExtOut spec af childSym = true) →
        ∀ b ∈ spec.buffers, b.sym ∉ spec.outputs →
          afX.findRoot b.sym ∈ spec.outputs →
          ∀ f, spec.findProducer? b.sym = some f → ∀ copyOp, f.kind ≠ .copy copyOp false := by
      intro afX hRootX hTotOk b hb hNO hRX f hf copyOp hk
      rw [hRootX b.sym] at hRX
      by_cases hInC : af.findRoot b.sym = childSym
      · simp only [hInC, beq_self_eq_true, ↓reduceIte] at hRX
        have hRnOut : rootNode.isOutput = true := by
          obtain ⟨_, _, _, hOutD, _, _⟩ := findNode?_basic hfv hRootF
          rw [hOutD]; exact decide_eq_true_eq.mpr hRX
        have hAll := List.all_eq_true.mp (hTotOk hRnOut) b hb
        simp only [hInC, beq_self_eq_true, ↓reduceIte, hf, hk] at hAll
        cases hAll
      · simp only [beq_false_of_ne hInC, Bool.false_eq_true, ↓reduceIte] at hRX
        exact hInv.extOut_tree_producers_total b hb hNO hRX f hf copyOp hk
    -- Helper: `edges_offsets_eval_ok` preserved across any edge addition!
    have hEdgesOffOk : ∀ (afX : AliasForest),
        afX.parentOf = (childSym, parentSym, tr) :: af.parentOf →
        ∀ c p t, (c, p, t) ∈ afX.parentOf →
          ∀ sf' sinp' o', fp.base.findSanFunc? t.copyFunc = some sf' →
            sf'.orig.outputs = [o'] → sf'.inputs[t.inputIdx]? = some sinp' →
            ∀ (fnEnv : PureExprEnv) (ρ : Env) (outBox : Box) (inOptBox : List (Option Int × Option Int)),
              (∀ ob, spec.findBuffer? o'.buffer = some ob → outBox.length = ob.dims.length) →
              evalFuncInputBounds fnEnv ρ sf'.toFunc sinp'.toFuncInput [outBox] = .ok inOptBox →
              ∃ offVals, t.offsets.mapM (evalPureInt fnEnv ρ) = .ok offVals := by
      intro afX hParX c p t hm sf' sinp' o' hSf' hOuts' hSinp' fnEnv ρ outBox inOptBox hOBLen hEvIB
      rw [hParX, List.mem_cons] at hm
      rcases hm with hEq | hOld
      · rcases Prod.mk.inj hEq with ⟨rfl, hEq2⟩; rcases Prod.mk.inj hEq2 with ⟨rfl, rfl⟩
        rw [hSfFind, Option.some.injEq] at hSf'; subst sf'
        rw [hSfOuts, List.cons.injEq] at hOuts'; rcases hOuts' with ⟨rfl, _⟩
        rw [hSinpAt, Option.some.injEq] at hSinp'; subst sinp'
        exact hOffEvalOk fnEnv ρ outBox inOptBox hOBLen hEvIB
      · exact hInv.edges_offsets_eval_ok c p t hOld sf' sinp' o' hSf' hOuts' hSinp' fnEnv ρ outBox inOptBox hOBLen hEvIB
    -- Helper: `grown_eval_ok` preserved when `wasGrown` and `physBounds` are unchanged!
    have hGrownEvalUnch : ∀ (afX : AliasForest),
        afX.parentOf = (childSym, parentSym, tr) :: af.parentOf →
        afX.wasGrown = af.wasGrown → afX.physBounds = af.physBounds →
        ∀ v ∈ afX.wasGrown,
          ∃ n pBox origBox cSym t cBox,
            fp.base.findNode? v = some n ∧ afX.physBoundsOf? v = some pBox ∧
            fp.rawBoundsAt n.storeAt v = some origBox ∧ (cSym, v, t) ∈ afX.parentOf ∧
            fp.rawBoundsAt n.storeAt cSym = some cBox ∧
            ∀ fnEnv env eOrig eChild offVals,
              evalPureBox fnEnv env origBox = .ok eOrig → evalPureBox fnEnv env cBox = .ok eChild →
              t.offsets.mapM (evalPureInt fnEnv env) = .ok offVals → ∃ ePBox, evalPureBox fnEnv env pBox = .ok ePBox := by
      intro afX hParX hWG hPB v hv
      rw [hWG] at hv
      obtain ⟨n, pBox, origBox, cSym, t, cBox, h1, h2, h3, h4, h5, h6⟩ := hInv.grown_eval_ok v hv
      exact ⟨n, pBox, origBox, cSym, t, cBox, h1, by unfold AliasForest.physBoundsOf?; rw [hPB]; exact h2,
        h3, by rw [hParX]; exact List.mem_cons_of_mem _ h4, h5, h6⟩
    have hFwdSlPres : ∀ (afX : AliasForest),
        afX.parentOf = (childSym, parentSym, tr) :: af.parentOf →
        ∀ c p t, (c, p, t) ∈ afX.parentOf → t.isForward = true → t.outputSlice = [] := by
      intro afX hParX c p t hm hFt
      rw [hParX, List.mem_cons] at hm
      rcases hm with hEq | hOld
      · rcases Prod.mk.inj hEq with ⟨rfl, hEq2⟩; rcases Prod.mk.inj hEq2 with ⟨rfl, rfl⟩
        exact hFwdOSNil hFt
      · exact hInv.forward_outputSlice_nil c p t hOld hFt
    -- Now case-split on the 3 major branches (4, 5, 6) of `tryCommitAlias`!
    by_cases hExtRoot : (rootNode.isInput || rootNode.isConstant) = true
    · -- Branch 4: External input or constant root (read-only forward alias with `noCrop = true`).
      simp only [hExtRoot, ↓reduceIte] at hCommit
      by_cases hB4Bad : (!tr.isForward || tr.isPadded || hasAliasChild af childSym ||
          isSrcOfUnsafeCopyForExtRoot spec childSym || isLoopCroppedAnywhere fp.base childSym ||
          hasAnyFoldOrSlide fp childSym) = true
      · simp [hB4Bad] at hCommit
      simp only [hB4Bad, Bool.false_eq_true, ↓reduceIte] at hCommit
      simp only [Bool.or_eq_true, Bool.not_eq_true', not_or] at hB4Bad
      have hFwdT : tr.isForward = true := by cases h0 : tr.isForward <;> simp [h0] at hB4Bad ⊢
      have hPadF : tr.isPadded = false := by cases h0 : tr.isPadded <;> simp [h0] at hB4Bad ⊢
      have hNoChC : hasAliasChild af childSym = false := by cases h0 : hasAliasChild af childSym <;> simp [h0] at hB4Bad ⊢
      have hNoSrcPad : isSrcOfUnsafeCopyForExtRoot spec childSym = false := by cases h0 : isSrcOfUnsafeCopyForExtRoot spec childSym <;> simp [h0] at hB4Bad ⊢
      have hNoLoopCrop : isLoopCroppedAnywhere fp.base childSym = false := by cases h0 : isLoopCroppedAnywhere fp.base childSym <;> simp [h0] at hB4Bad ⊢
      have hNoFoldC : hasAnyFoldOrSlide fp childSym = false := by cases h0 : hasAnyFoldOrSlide fp childSym <;> simp [h0] at hB4Bad ⊢
      have hNoCropTrue : (match tr.emitKind with
          | .cropOnly true =>
            ∀ cb, rootNode.expr.constant = some cb → cb.dims.length ≤ rootNode.expr.dims.length
          | .transposeView _ true =>
            rootNode.isInput = false ∧
            ∃ cb, rootNode.expr.constant = some cb ∧ cb.dims.length = rootNode.expr.dims.length ∧
              ∀ d ∈ cb.dims, d.stride ≠ 0
          | _ => False) ∧
          af' = { af with parentOf := (childSym, parentSym, tr) :: af.parentOf,
                          eliminatedEdges := (sf.orig.id, tr.inputIdx) :: af.eliminatedEdges } := by
        cases hEt : tr.emitKind with
        | cropOnly nc =>
          cases nc with
          | false => simp [hEt] at hCommit
          | true =>
            simp only [hEt] at hCommit
            cases hRC : rootNode.expr.constant with
            | none =>
              simp only [hRC, Bool.not_true, Bool.false_eq_true, ↓reduceIte, Option.some.injEq] at hCommit
              exact ⟨(fun _ h => by cases h), hCommit.symm⟩
            | some cb =>
              simp only [hRC] at hCommit
              by_cases hLenOk : decide (cb.dims.length ≤ rootNode.expr.dims.length) = true
              · simp only [hLenOk, Bool.not_true, Bool.false_eq_true, ↓reduceIte, Option.some.injEq] at hCommit
                exact ⟨fun cb' h => by cases h; exact decide_eq_true_eq.mp hLenOk, hCommit.symm⟩
              · simp [hLenOk] at hCommit
        | transposeView _ nc =>
          cases nc with
          | false => simp [hEt] at hCommit
          | true =>
            simp only [hEt] at hCommit
            cases hRIn : rootNode.isInput with
            | true => simp [hRIn] at hCommit
            | false =>
              cases hRC : rootNode.expr.constant with
              | none => simp [hRIn, hRC] at hCommit
              | some cb =>
                simp only [hRIn, hRC, Bool.not_false, Bool.true_and] at hCommit
                by_cases hCbOk : (cb.dims.length == rootNode.expr.dims.length && cb.dims.all (fun d => d.stride != 0)) = true
                · simp only [hCbOk, Bool.not_true, Bool.false_eq_true, ↓reduceIte, Option.some.injEq] at hCommit
                  simp only [Bool.and_eq_true, beq_iff_eq, List.all_eq_true, bne_iff_ne] at hCbOk
                  exact ⟨⟨rfl, cb, rfl, hCbOk.1, hCbOk.2⟩, hCommit.symm⟩
                · simp [hCbOk] at hCommit
        | sliceView _ => simp [hEt] at hCommit
        | shiftedMakeBuffer _ _ => simp [hEt] at hCommit
      rcases hNoCropTrue with ⟨hNoCropTrue, rfl⟩
      obtain ⟨hRootStep, hDiagUnch⟩ := hNewRootOf
        { af with parentOf := (childSym, parentSym, tr) :: af.parentOf,
                  eliminatedEdges := (sf.orig.id, tr.inputIdx) :: af.eliminatedEdges } rfl
      have hCNG : childSym ∉ af.wasGrown := hNotGrownOfNoChild hNoChC
      have hNewEdge : AliasEdgeValid spec fp _ childSym parentSym tr :=
        hMakeNewEdge rfl hRootStep hDiagUnch (fun _ => by rw [hCopyId]; exact List.mem_cons_self) hNoFoldC
          (by simp [AliasForest.isGrown, hCNG])
          (fun rn hRn _ => by
            rw [hRootF, Option.some.injEq] at hRn; subst rn
            exact ⟨hFwdT, hPadF, hNoSrcPad, hNoLoopCrop, hNoCropTrue⟩)
          (fun hp => by rw [hPadF] at hp; cases hp)
          (fun rn hRn hNI hNC => by
            rw [hRootF, Option.some.injEq] at hRn; subst rn
            simp [hNI, hNC] at hExtRoot)
      have hOldEdges := hPreserveOld rfl hRootStep hDiagUnch (fun _ h => List.mem_cons_of_mem _ h) (fun _ _ => rfl)
        (fun _ _ _ _ => ⟨rfl, Iff.rfl⟩) (fun h => by rw [hNoChC] at h; cases h)
      refine ⟨⟨hA'.1, hA'.2⟩, hInv.grown_nodup, hGrownUnch _ rfl rfl rfl hCNG,
        fun v hv => hHasChildMono v (hInv.grown_has_child v hv), hInv.physBounds_only_grown,
        callAndPadTreesDisjoint_step hNewRoot hInv.trees_call_pad_disjoint hDisjOk _ rfl
          (by simp [hPadF, hCopyId]),
        hElimAdd _ rfl rfl hPadF,
        hPadUnique _ rfl hRootStep (fun hp => by rw [hPadF] at hp; cases hp) (fun _ hc => by rw [hNoChC] at hc; cases hc),
        hExtOutTotal _ hRootStep (fun hRnOut => by
          exfalso
          obtain ⟨_, _, hRIn, hROut, hRConst, _⟩ := findNode?_basic hfv hRootF
          have hMemOut : af.findRoot parentSym ∈ spec.outputs := decide_eq_true_eq.mp (hROut.symm.trans hRnOut)
          simp only [Bool.or_eq_true] at hExtRoot
          rcases hExtRoot with hI | hC
          · have hMemIn : af.findRoot parentSym ∈ spec.inputs := decide_eq_true_eq.mp (hRIn.symm.trans hI)
            exact (List.nodup_append.mp hv.ext_nodup).2.2 _ (List.mem_append_right _ hMemIn) _ hMemOut rfl
          · obtain ⟨rb, hfrb, hCNone, _⟩ := hv.outputs_valid _ hMemOut
            have hrbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfrb
            obtain ⟨n', hF', _, hE', _⟩ := ha.nodes_complete rb hrbM.1
            rw [hrbM.2, hRootF, Option.some.injEq] at hF'; subst n'
            rw [hE'] at hRConst; rw [hRConst] at hC; cases h0 : rb.constant <;> simp [h0] at hC hCNone),
        fun c p t hm => ?_, hEdgesOffOk _ rfl, hGrownEvalUnch _ rfl rfl rfl, hFwdSlPres _ rfl⟩
      rcases List.mem_cons.mp hm with hEq | hOld
      · rcases Prod.mk.inj hEq with ⟨rfl, hEq2⟩; rcases Prod.mk.inj hEq2 with ⟨rfl, rfl⟩; exact hNewEdge
      · exact hOldEdges c p t hOld
    · -- Non-ext-read-only root (`rootNode.isInput = false ∧ rootNode.isConstant = false`).
      simp only [hExtRoot, Bool.false_eq_true, ↓reduceIte] at hCommit
      have hRnNI : rootNode.isInput = false := by cases h0 : rootNode.isInput <;> simp [h0] at hExtRoot ⊢
      have hRnNC : rootNode.isConstant = false := by cases h0 : rootNode.isConstant <;> simp [h0] at hExtRoot ⊢
      by_cases hExtOutBad : (rootNode.isOutput && !treeProducersTotalForExtOut spec af (af.findRoot childSym)) = true
      · simp [hExtOutBad] at hCommit
      simp only [hExtOutBad, Bool.false_eq_true, ↓reduceIte] at hCommit
      have hExtOutTotOk : rootNode.isOutput = true → treeProducersTotalForExtOut spec af childSym = true := by
        intro hO
        rw [← hRootChild]
        cases h0 : treeProducersTotalForExtOut spec af (af.findRoot childSym) <;> simp [hO, h0] at hExtOutBad ⊢
      by_cases hFoldC : hasAnyFoldOrSlide fp childSym = true
      · simp [hFoldC] at hCommit
      simp only [hFoldC, Bool.false_eq_true, ↓reduceIte] at hCommit
      have hNoFoldC : hasAnyFoldOrSlide fp childSym = false := by
        cases h0 : hasAnyFoldOrSlide fp childSym <;> simp [h0] at hFoldC ⊢
      by_cases hFoldP : (hasAnyFoldOrSlide fp (af.findRoot parentSym) || hasAnyFoldOrSlide fp parentSym) = true
      · -- Branch 5: Folded or slid parent (read-only unpadded forward alias, no growth).
        simp only [hFoldP, ↓reduceIte] at hCommit
        by_cases hB5Bad : (!tr.isForward || tr.isPadded || hasAliasChild af childSym ||
            af.isAliased parentSym || isLoopCroppedAnywhere fp.base childSym) = true
        · simp [hB5Bad] at hCommit
        simp only [hB5Bad, Bool.false_eq_true, ↓reduceIte] at hCommit
        simp only [Bool.or_eq_true, Bool.not_eq_true', not_or] at hB5Bad
        have hFwdT : tr.isForward = true := by cases h0 : tr.isForward <;> simp [h0] at hB5Bad ⊢
        have hPadF : tr.isPadded = false := by cases h0 : tr.isPadded <;> simp [h0] at hB5Bad ⊢
        have hNoChC : hasAliasChild af childSym = false := by cases h0 : hasAliasChild af childSym <;> simp [h0] at hB5Bad ⊢
        have hParUnal : af.parentOf? parentSym = none := by
          unfold AliasForest.isAliased at hB5Bad
          cases h0 : af.parentOf? parentSym <;> simp [h0] at hB5Bad ⊢
        have hNoLoopCrop : isLoopCroppedAnywhere fp.base childSym = false := by
          cases h0 : isLoopCroppedAnywhere fp.base childSym <;> simp [h0] at hB5Bad ⊢
        have hParIsRoot : af.findRoot parentSym = parentSym := findRoot_of_parentOf?_none hParUnal
        have hParFoldT : hasAnyFoldOrSlide fp parentSym = true := by
          rw [hParIsRoot] at hFoldP; simpa using hFoldP
        have hParNotGrown : parentSym ∉ af.wasGrown := fun hm => by
          obtain ⟨_, _, _, _, _, _, _, _, hNF, _⟩ := hInv.grown_valid parentSym hm
          rw [hParFoldT] at hNF; cases hNF
        have hParNoPhys : af.physBoundsOf? parentSym = none := by
          cases h0 : af.physBoundsOf? parentSym with
          | none => rfl
          | some _ => exfalso; exact hParNotGrown (hInv.physBounds_only_grown parentSym (by simp [h0]))
        cases hBF0 : fp.findBufFold? parentSym with
        | none => simp [hBF0] at hCommit
        | some bf0 =>
          simp only [hBF0] at hCommit
          by_cases hB5Ok : ((bf0.foldFactors.all (fun fi? => match fi? with | none => true | some fi => allConsumersInLoop fp.base fi.loopRef childSym) &&
              (match bf0.slideInfo? with | none => true | some si => allConsumersInLoop fp.base si.loopRef childSym)) &&
              proveBoxSubset (mapChildBoxToParent tr ((fp.rawBoundsAt parent.storeAt childSym).getD child.allocBounds) parent.expr.dims.length)
                ((fp.rawBoundsAt parent.storeAt parentSym).getD parent.allocBounds)) = true
          · simp only [hB5Ok, ↓reduceIte, Option.some.injEq] at hCommit; subst af'
            simp only [Bool.and_eq_true] at hB5Ok
            obtain ⟨hFoldLoopsOk, hSubOk⟩ := hB5Ok
            obtain ⟨hRootStep, hDiagUnch⟩ := hNewRootOf
              { af with parentOf := (childSym, parentSym, tr) :: af.parentOf,
                        eliminatedEdges := (sf.orig.id, tr.inputIdx) :: af.eliminatedEdges } rfl
            have hCNG : childSym ∉ af.wasGrown := hNotGrownOfNoChild hNoChC
            have hFoldD : ∀ d fi, fp.dimFoldAt parentSym d = some fi → allConsumersInLoop fp.base fi.loopRef childSym = true := by
              intro d fi hDF
              unfold FoldedPipeline.dimFoldAt at hDF
              rw [hBF0] at hDF; simp only [Option.bind_some] at hDF
              have hMem : some fi ∈ bf0.foldFactors := by
                cases hG : bf0.foldFactors[d]? with
                | none => simp [hG] at hDF
                | some o =>
                  simp only [hG, Option.bind_some, id] at hDF; subst o; exact List.mem_of_getElem? hG
              exact List.all_eq_true.mp hFoldLoopsOk.1 (some fi) hMem
            have hSlideD : ∀ si, fp.slideInfoOf parentSym = some si → allConsumersInLoop fp.base si.loopRef childSym = true := by
              intro si hSI
              unfold FoldedPipeline.slideInfoOf at hSI
              rw [hBF0] at hSI; simp only [Option.bind_some] at hSI
              have h2 := hFoldLoopsOk.2; rw [hSI] at h2; exact h2
            have hNewEdge : AliasEdgeValid spec fp _ childSym parentSym tr :=
              hMakeNewEdge rfl hRootStep hDiagUnch (fun _ => by rw [hCopyId]; exact List.mem_cons_self) hNoFoldC (by simp [AliasForest.isGrown, hCNG])
                (fun rn hRn hExt => by
                  rw [hRootF, Option.some.injEq] at hRn; subst rn
                  rcases hExt with h | h <;> simp [hRnNI, hRnNC] at h)
                (fun hp => by rw [hPadF] at hp; cases hp)
                (fun rn hRn _ _ => by
                  refine ⟨fun _ => ⟨hFwdT, hPadF, (hParOfNe _ rfl parentSym hParNeChild).trans hParUnal,
                    hNoLoopCrop, hFoldD, hSlideD⟩, ?_⟩
                  intro cAP pO hCAP hPO
                  rw [hCAP, hPO, Option.getD_some, Option.getD_some] at hSubOk
                  obtain ⟨_, _, _, hMLen, hMSafe, _⟩ := hChildAtParProps cAP hCAP
                  rw [hParentOrig, Option.some.injEq] at hPO; subst pO
                  refine ⟨(fun hm => by have := (hMultiSpec hm).1; rw [hFwdT] at this; cases this),
                    (fun hf => by rw [hFwdT] at hf; cases hf),
                    (fun _ => hSubOk), (fun pPhys hP fnEnv env => ?_)⟩
                  change (match af.physBoundsOf? parentSym with | some bx => bx | none => parentOrigBox) = pPhys at hP; rw [hParNoPhys] at hP; subst pPhys
                  exact proveBoxSubset_boxEvalCovers (boxSafe_to_true hMSafe)
                    (boxSafe_to_true hParentOrigSafe) (hParentOrigLen.trans hMLen.symm).le hSubOk)
            have hOldEdges := hPreserveOld rfl hRootStep hDiagUnch (fun _ h => List.mem_cons_of_mem _ h) (fun _ _ => rfl)
              (fun _ _ _ _ => ⟨rfl, Iff.rfl⟩) (fun h => by rw [hNoChC] at h; cases h)
            refine ⟨⟨hA'.1, hA'.2⟩, hInv.grown_nodup, hGrownUnch _ rfl rfl rfl hCNG,
              fun v hv => hHasChildMono v (hInv.grown_has_child v hv), hInv.physBounds_only_grown,
              callAndPadTreesDisjoint_step hNewRoot hInv.trees_call_pad_disjoint hDisjOk _ rfl
                (by simp [hPadF, hCopyId]),
              hElimAdd _ rfl rfl hPadF,
              hPadUnique _ rfl hRootStep (fun hp => by rw [hPadF] at hp; cases hp) (fun _ hc => by rw [hNoChC] at hc; cases hc),
              hExtOutTotal _ hRootStep hExtOutTotOk,
              fun c p t hm => ?_, hEdgesOffOk _ rfl, hGrownEvalUnch _ rfl rfl rfl, hFwdSlPres _ rfl⟩
            rcases List.mem_cons.mp hm with hEq | hOld
            · rcases Prod.mk.inj hEq with ⟨rfl, hEq2⟩; rcases Prod.mk.inj hEq2 with ⟨rfl, rfl⟩; exact hNewEdge
            · exact hOldEdges c p t hOld
          · simp [hB5Ok] at hCommit
      · -- Branch 6: Unfolded, non-ext-read-only parent.
        simp only [hFoldP, Bool.false_eq_true, ↓reduceIte] at hCommit
        have hRnNoFold : hasAnyFoldOrSlide fp (af.findRoot parentSym) = false := by
          cases h0 : hasAnyFoldOrSlide fp (af.findRoot parentSym) <;> simp [h0] at hFoldP ⊢
        have hParNoFold : hasAnyFoldOrSlide fp parentSym = false := by
          cases h0 : hasAnyFoldOrSlide fp parentSym <;> simp [h0] at hFoldP ⊢
        by_cases hCGrown : af.isGrown childSym = true
        · simp [hCGrown] at hCommit
        simp only [hCGrown, Bool.false_eq_true, ↓reduceIte] at hCommit
        have hCNG : childSym ∉ af.wasGrown := by
          unfold AliasForest.isGrown at hCGrown; simpa using hCGrown
        by_cases hPadT : tr.isPadded = true
        · -- Branch 6a & 6b: Padded copy.
          simp only [hPadT, ↓reduceIte] at hCommit
          by_cases hHasPad : (!treeHasNoPaddedChild af (af.findRoot parentSym) ||
              !treeHasNoPaddedChild af (af.findRoot childSym)) = true
          · simp [hHasPad] at hCommit
          simp only [hHasPad, Bool.false_eq_true, ↓reduceIte] at hCommit
          have hNoPadBoth : treeHasNoPaddedChild af (af.findRoot parentSym) = true ∧
              treeHasNoPaddedChild af childSym = true := by
            simp only [Bool.or_eq_true, Bool.not_eq_true', not_or, hRootChild] at hHasPad
            exact ⟨by cases h0 : treeHasNoPaddedChild af (af.findRoot parentSym) <;> simp [h0] at hHasPad ⊢,
                   by cases h0 : treeHasNoPaddedChild af childSym <;> simp [h0] at hHasPad ⊢⟩
          by_cases hFwdT : tr.isForward = true
          · -- Branch 6a: Forward padded copy (with optional root growth!).
            simp only [hFwdT, ↓reduceIte] at hCommit
            by_cases h6aBad : (rootNode.isOutput || af.isAliased parentSym || af.isGrown parentSym ||
                hasAliasChild af parentSym || hasAliasChild af childSym ||
                parent.storeAt != child.storeAt) = true
            · simp [h6aBad] at hCommit
            simp only [h6aBad, Bool.false_eq_true, ↓reduceIte] at hCommit
            simp only [Bool.or_eq_true, bne_iff_ne, not_or, Decidable.not_not] at h6aBad
            have hRnNO : rootNode.isOutput = false := by cases h0 : rootNode.isOutput <;> simp [h0] at h6aBad ⊢
            have hParUnal : af.parentOf? parentSym = none := by
              unfold AliasForest.isAliased at h6aBad
              cases h0 : af.parentOf? parentSym <;> simp [h0] at h6aBad ⊢
            have hParNG : parentSym ∉ af.wasGrown := by
              unfold AliasForest.isGrown at h6aBad; simpa using h6aBad.1.1.1.2
            have hParNoPhys : af.physBoundsOf? parentSym = none := by
              cases h0 : af.physBoundsOf? parentSym with
              | none => rfl
              | some _ => exfalso; exact hParNG (hInv.physBounds_only_grown parentSym (by simp [h0]))
            have hNoChP : hasAliasChild af parentSym = false := by
              cases h0 : hasAliasChild af parentSym <;> simp [h0] at h6aBad ⊢
            have hNoChC : hasAliasChild af childSym = false := by
              cases h0 : hasAliasChild af childSym <;> simp [h0] at h6aBad ⊢
            have hStEq : parent.storeAt = child.storeAt := h6aBad.2
            have hParIsRoot : af.findRoot parentSym = parentSym := findRoot_of_parentOf?_none hParUnal
            have hParEqRoot : parent = rootNode := by
              rw [hParIsRoot] at hRootF; rw [hParentF, Option.some.injEq] at hRootF; exact hRootF
            have hParNotIn : parentSym ∉ spec.inputs := by
              obtain ⟨_, _, hPIn, _, _, _⟩ := findNode?_basic hfv hParentF
              rw [hParEqRoot, hRnNI] at hPIn
              intro hm; rw [decide_eq_true_eq.mpr hm] at hPIn; cases hPIn
            have hParBnd : isBoundedBox parentOrigBox = true := hParentOrigBnd hParNotIn
            have hChildAtParEq : fp.rawBoundsAt parent.storeAt childSym = some childOrigBox := by
              rw [hStEq]; exact hChildOrig
            obtain ⟨_, _, _, hMLen, hMSafe, hMBnd⟩ := hChildAtParProps childOrigBox hChildAtParEq
            by_cases hFits : proveBoxSubset
                (mapChildBoxToParent tr ((fp.rawBoundsAt child.storeAt childSym).getD child.allocBounds) parent.expr.dims.length)
                ((fp.rawBoundsAt parent.storeAt parentSym).getD parent.allocBounds) = true
            · -- No growth needed.
              simp only [hFits, ↓reduceIte, Option.some.injEq] at hCommit; subst af'
              rw [hChildOrig, hParentOrig, Option.getD_some, Option.getD_some] at hFits
              obtain ⟨hRootStep, hDiagUnch⟩ := hNewRootOf
                { af with parentOf := (childSym, parentSym, tr) :: af.parentOf } rfl
              have hNewEdge : AliasEdgeValid spec fp _ childSym parentSym tr :=
                hMakeNewEdge rfl hRootStep hDiagUnch (fun hp => by rw [hPadT] at hp; cases hp) hNoFoldC (by simp [AliasForest.isGrown, hCNG])
                  (fun rn hRn hExt => by rw [hRootF, Option.some.injEq] at hRn; subst rn; rcases hExt with h | h <;> simp [hRnNI, hRnNC] at h)
                  (fun _ => ⟨hRnNoFold, hParNoFold, fun _ =>
                    ⟨hStEq, (hParOfNe _ rfl parentSym hParNeChild).trans hParUnal,
                     hParEqRoot ▸ hRnNI, hParEqRoot ▸ hRnNO, hParEqRoot ▸ hRnNC, hNoChC⟩⟩)
                  (fun _ _ _ _ => ⟨fun hF => by simp [hRnNoFold, hParNoFold] at hF, fun cAP pO hCAP hPO => by
                    rw [hChildAtParEq, Option.some.injEq] at hCAP; subst cAP
                    rw [hParentOrig, Option.some.injEq] at hPO; subst pO
                    refine ⟨(fun hm => by have := (hMultiSpec hm).2; rw [hPadT] at this; cases this),
                      (fun _ hp => by rw [hPadT] at hp; cases hp),
                      (fun _ => hFits), (fun pPhys hP fnEnv env => ?_)⟩
                    change (match af.physBoundsOf? parentSym with | some bx => bx | none => parentOrigBox) = pPhys at hP; rw [hParNoPhys] at hP; subst pPhys
                    exact proveBoxSubset_boxEvalCovers (boxSafe_to_true hMSafe)
                      (boxSafe_to_true hParentOrigSafe) (hParentOrigLen.trans hMLen.symm).le hFits⟩)
              have hOldEdges := hPreserveOld rfl hRootStep hDiagUnch (fun _ h => h) (fun _ _ => rfl)
                (fun _ _ _ _ => ⟨rfl, Iff.rfl⟩) (fun h => by rw [hNoChC] at h; cases h)
              refine ⟨⟨hA'.1, hA'.2⟩, hInv.grown_nodup, hGrownUnch _ rfl rfl rfl hCNG,
                fun v hv => hHasChildMono v (hInv.grown_has_child v hv), hInv.physBounds_only_grown,
                callAndPadTreesDisjoint_step hNewRoot hInv.trees_call_pad_disjoint hDisjOk _ rfl
                  (by simp [hPadT]),
                fun fid idx hm => by
                  obtain ⟨c, p, t, hmP, h1, h2, h3⟩ := hInv.eliminated_valid fid idx hm
                  exact ⟨c, p, t, List.mem_cons_of_mem _ hmP, h1, h2, h3⟩,
                hPadUnique _ rfl hRootStep (fun _ => hNoPadBoth) (fun hp => by rw [hPadT] at hp; cases hp),
                hExtOutTotal _ hRootStep hExtOutTotOk,
                fun c p t hm => ?_, hEdgesOffOk _ rfl, hGrownEvalUnch _ rfl rfl rfl, hFwdSlPres _ rfl⟩
              rcases List.mem_cons.mp hm with hEq | hOld
              · rcases Prod.mk.inj hEq with ⟨rfl, hEq2⟩; rcases Prod.mk.inj hEq2 with ⟨rfl, rfl⟩; exact hNewEdge
              · exact hOldEdges c p t hOld
            · -- Grow internal root `parentSym` to `boxUnion parentOrigBox mapped`!
              simp only [hFits, Bool.false_eq_true, ↓reduceIte, Option.some.injEq] at hCommit; subst af'
              obtain ⟨hRootStep, hDiagUnch⟩ := hNewRootOf
                { af with
                  parentOf := (childSym, parentSym, tr) :: af.parentOf
                  physBounds := setBoxAssoc af.physBounds parentSym
                    (boxUnion ((fp.rawBoundsAt parent.storeAt parentSym).getD parent.allocBounds)
                      (mapChildBoxToParent tr ((fp.rawBoundsAt child.storeAt childSym).getD child.allocBounds)
                        parent.expr.dims.length))
                  wasGrown := parentSym :: af.wasGrown } rfl
              let mapped := mapChildBoxToParent tr childOrigBox parent.expr.dims.length
              let grown := boxUnion parentOrigBox mapped
              have hEqGrown : boxUnion ((fp.rawBoundsAt parent.storeAt parentSym).getD parent.allocBounds)
                  (mapChildBoxToParent tr ((fp.rawBoundsAt child.storeAt childSym).getD child.allocBounds)
                    parent.expr.dims.length) = grown := by
                simp only [hParentOrig, hChildOrig, Option.getD_some, mapped, grown]
              have hGrownLen : grown.length = parent.expr.dims.length := by
                dsimp [grown]; rw [boxUnion_length, hParentOrigLen, hMLen, Nat.max_self]
              have hGrownSafe : BoxSafe (OkVarAtFoldScope fp parent.storeAt) grown :=
                boxUnion_safe hParentOrigSafe hMSafe
              have hGrownBnd : isBoundedBox grown = true :=
                isBoundedBox_boxUnion hParBnd hMBnd
              have hGrownSubOrig : ∀ fnEnv env, BoxEvalSub fnEnv env parentOrigBox grown := fun fnEnv env eU hU => by
                obtain ⟨va, _, hva, _, hL, _⟩ := evalPureBox_boxUnion_inv (hParentOrigLen.trans hMLen.symm)
                  hParBnd hMBnd (boxSafe_to_true hParentOrigSafe) (boxSafe_to_true hMSafe) hU
                exact ⟨va, hva, hL⟩
              have hGrownCoversMapped : ∀ fnEnv env, BoxEvalCovers fnEnv env mapped grown := fun fnEnv env =>
                boxUnion_boxEvalCovers_right (hParentOrigLen.trans hMLen.symm)
                  hParBnd hMBnd (boxSafe_to_true hParentOrigSafe) (boxSafe_to_true hMSafe)
              have hPhysParent : (setBoxAssoc af.physBounds parentSym grown |> fun m => getBoxAssoc m parentSym) = some grown :=
                getBoxAssoc_set_self af.physBounds parentSym grown
              have hNewEdge : AliasEdgeValid spec fp _ childSym parentSym tr :=
                hMakeNewEdge rfl hRootStep hDiagUnch (fun hp => by rw [hPadT] at hp; cases hp) hNoFoldC
                  (by simp [AliasForest.isGrown, hCNG, Ne.symm hParNeChild])
                  (fun rn hRn hExt => by rw [hRootF, Option.some.injEq] at hRn; subst rn; rcases hExt with h | h <;> simp [hRnNI, hRnNC] at h)
                  (fun _ => ⟨hRnNoFold, hParNoFold, fun _ =>
                    ⟨hStEq, (hParOfNe _ rfl parentSym hParNeChild).trans hParUnal,
                     hParEqRoot ▸ hRnNI, hParEqRoot ▸ hRnNO, hParEqRoot ▸ hRnNC, hNoChC⟩⟩)
                  (fun _ _ _ _ => ⟨fun hF => by simp [hRnNoFold, hParNoFold] at hF, fun cAP pO hCAP hPO => by
                    rw [hChildAtParEq, Option.some.injEq] at hCAP; subst cAP
                    rw [hParentOrig, Option.some.injEq] at hPO; subst pO
                    refine ⟨(fun hm => by have := (hMultiSpec hm).2; rw [hPadT] at this; cases this),
                      (fun _ hp => by rw [hPadT] at hp; cases hp),
                      (fun hNotG => by exfalso; exact hNotG ⟨hFwdT, hPadT, List.mem_cons_self⟩),
                      (fun pPhys hP fnEnv env => ?_)⟩
                    have hPh : getBoxAssoc (setBoxAssoc af.physBounds parentSym grown) parentSym = some grown :=
                      getBoxAssoc_set_self ..
                    simp only [AliasForest.physBoundsOf?, hEqGrown, hPh] at hP; subst pPhys
                    exact hGrownCoversMapped fnEnv env⟩)
              have hOldEdges := hPreserveOld rfl hRootStep hDiagUnch (fun _ h => h)
                (fun v hv => by
                  have hvNeP : v ≠ parentSym := fun hEq => by
                    obtain ⟨⟨c', p', t'⟩, hm, hvEq⟩ := List.mem_map.mp hv
                    dsimp only at hvEq; subst hvEq
                    have := (parentOf?_eq_some_iff hInv.acyclic.1).mpr hm
                    rw [hEq, hParUnal] at this; cases this
                  simp [AliasForest.isGrown, hvNeP])
                (fun cOld pOld trOld hm => by
                  have hpNeP : pOld ≠ parentSym := fun hEq => by
                    have hHas : hasAliasChild af parentSym = true :=
                      List.any_eq_true.mpr ⟨(cOld, pOld, trOld), hm, by simp [hEq]⟩
                    rw [hNoChP] at hHas; cases hHas
                  refine ⟨?_, by simp [hpNeP]⟩
                  unfold AliasForest.physBoundsOf?
                  exact getBoxAssoc_set_ne af.physBounds _ hpNeP)
                (fun h => by rw [hNoChC] at h; cases h)
              refine ⟨⟨hA'.1, hA'.2⟩, List.nodup_cons.mpr ⟨hParNG, hInv.grown_nodup⟩, ?_, ?_, ?_,
                callAndPadTreesDisjoint_step hNewRoot hInv.trees_call_pad_disjoint hDisjOk _ rfl
                  (by simp [hPadT]),
                fun fid idx hm => by
                  obtain ⟨c, p, t, hmP, h1, h2, h3⟩ := hInv.eliminated_valid fid idx hm
                  exact ⟨c, p, t, List.mem_cons_of_mem _ hmP, h1, h2, h3⟩,
                hPadUnique _ rfl hRootStep (fun _ => hNoPadBoth) (fun hp => by rw [hPadT] at hp; cases hp),
                hExtOutTotal _ hRootStep hExtOutTotOk,
                fun c p t hm => ?_, hEdgesOffOk _ rfl, ?_, hFwdSlPres _ rfl⟩
              · intro v hv
                rcases List.mem_cons.mp hv with hVeq | hOldG
                · subst v
                  refine ⟨parent, grown, parentOrigBox, hParentF, hParEqRoot ▸ hRnNI,
                    hParEqRoot ▸ hRnNO, hParEqRoot ▸ hRnNC,
                    (hParOfNe _ rfl parentSym hParNeChild).trans hParUnal, hParNoFold, ?_,
                    hParentOrig, hGrownLen, hGrownSafe, hGrownBnd, hGrownSubOrig⟩
                  unfold AliasForest.physBoundsOf?; rw [hEqGrown]; exact getBoxAssoc_set_self ..
                · obtain ⟨n, pBox, origBox, h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12⟩ := hInv.grown_valid v hOldG
                  have hvNeC : v ≠ childSym := fun hEq => hCNG (hEq ▸ hOldG)
                  have hvNeP : v ≠ parentSym := fun hEq => hParNG (hEq ▸ hOldG)
                  refine ⟨n, pBox, origBox, h1, h2, h3, h4, (hParOfNe _ rfl v hvNeC).trans h5, h6, ?_, h8, h9, h10, h11, h12⟩
                  unfold AliasForest.physBoundsOf?; rw [getBoxAssoc_set_ne _ _ hvNeP]; exact h7
              · intro v hv
                rcases List.mem_cons.mp hv with hVeq | hOldG
                · subst v; exact List.any_eq_true.mpr ⟨(childSym, parentSym, tr), List.mem_cons_self, by simp⟩
                · exact hHasChildMono v (hInv.grown_has_child v hOldG)
              · intro v hv
                by_cases hvp : v = parentSym
                · subst hvp; exact List.mem_cons_self
                · unfold AliasForest.physBoundsOf? at hv
                  rw [getBoxAssoc_set_ne _ _ hvp] at hv
                  exact List.mem_cons_of_mem _ (hInv.physBounds_only_grown v hv)
              · rcases List.mem_cons.mp hm with hEq | hOld
                · rcases Prod.mk.inj hEq with ⟨rfl, hEq2⟩; rcases Prod.mk.inj hEq2 with ⟨rfl, rfl⟩; exact hNewEdge
                · exact hOldEdges c p t hOld
              · intro v hv
                rcases List.mem_cons.mp hv with hVeq | hOldG
                · subst v
                  refine ⟨parent, grown, parentOrigBox, childSym, tr, childOrigBox, hParentF, ?_, hParentOrig,
                    List.mem_cons_self, hStEq ▸ hChildOrig, fun fnEnv env eOrig eChild offVals hEvO hEvC hEvOffs => ?_⟩
                  · unfold AliasForest.physBoundsOf?; rw [hEqGrown]; exact getBoxAssoc_set_self ..
                  · have hEvM : ∃ eMapped, evalPureBox fnEnv env mapped = .ok eMapped := by
                      apply evalPureBox_mapChildBoxToParent_ok (eChild := eChild) (offVals := offVals)
                      · intro sl hSl; rw [hSl] at hEkSpec; rw [hFwdT] at hEkSpec; cases hEkSpec.1
                      · cases hEt : tr.emitKind with
                        | sliceView _ => simp [hEt] at hEkSpec; rw [hFwdT] at hEkSpec; cases hEkSpec.1
                        | cropOnly _ =>
                          rw [hEt] at hEkSpec; rw [hChildOrigLen, hEkSpec.1]
                        | transposeView _ _ =>
                          rw [hEt] at hEkSpec; rw [hPadT] at hEkSpec; cases hEkSpec.1
                        | shiftedMakeBuffer offs inh =>
                          rw [hEt] at hEkSpec
                          exact ⟨by rw [hChildOrigLen, hEkSpec.2.2.1], hEkSpec.1,
                            by rw [hOffLen, hEkSpec.2.2.1], fun off hoff => (hOffSafe off hoff).1⟩
                      · exact hEvC
                      · exact hEvOffs
                    obtain ⟨eMapped, hEvM⟩ := hEvM
                    exact evalPureBox_boxUnion_ok (hParentOrigLen.trans hMLen.symm)
                      (boxSafe_to_true hParentOrigSafe) (boxSafe_to_true hMSafe) hEvO hEvM
                · obtain ⟨n, pBox, origBox, cSym, t, cBox, h1, h2, h3, h4, h5, h6⟩ := hInv.grown_eval_ok v hOldG
                  have hvNeP : v ≠ parentSym := fun hEq => hParNG (hEq ▸ hOldG)
                  refine ⟨n, pBox, origBox, cSym, t, cBox, h1, ?_, h3, List.mem_cons_of_mem _ h4, h5, h6⟩
                  unfold AliasForest.physBoundsOf?; rw [getBoxAssoc_set_ne _ _ hvNeP]; exact h2
          · -- Branch 6b: Backward padded copy (no growth).
            simp only [hFwdT, Bool.false_eq_true, ↓reduceIte] at hCommit
            have hFwdF : tr.isForward = false := by cases h0 : tr.isForward <;> simp [h0] at hFwdT ⊢
            by_cases h6bBad : (af.isGrown parentSym || hasAliasChild af childSym) = true
            · simp [h6bBad] at hCommit
            simp only [h6bBad, Bool.false_eq_true, ↓reduceIte] at hCommit
            simp only [Bool.or_eq_true, not_or] at h6bBad
            have hParNG : parentSym ∉ af.wasGrown := by unfold AliasForest.isGrown at h6bBad; simpa using h6bBad.1
            have hParNoPhys : af.physBoundsOf? parentSym = none := by
              cases h0 : af.physBoundsOf? parentSym with
              | none => rfl
              | some _ => exfalso; exact hParNG (hInv.physBounds_only_grown parentSym (by simp [h0]))
            have hNoChC : hasAliasChild af childSym = false := by
              cases h0 : hasAliasChild af childSym <;> simp [h0] at h6bBad ⊢
            split at hCommit
            · rename_i hSubOk
              simp only [Option.some.injEq] at hCommit; subst af'
              obtain ⟨hRootStep, hDiagUnch⟩ := hNewRootOf
                { af with parentOf := (childSym, parentSym, tr) :: af.parentOf } rfl
              have hNewEdge : AliasEdgeValid spec fp _ childSym parentSym tr :=
                hMakeNewEdge rfl hRootStep hDiagUnch (fun hp => by rw [hPadT] at hp; cases hp) hNoFoldC (by simp [AliasForest.isGrown, hCNG])
                  (fun rn hRn hExt => by rw [hRootF, Option.some.injEq] at hRn; subst rn; rcases hExt with h | h <;> simp [hRnNI, hRnNC] at h)
                  (fun _ => ⟨hRnNoFold, hParNoFold, fun hf => by rw [hFwdF] at hf; cases hf⟩)
                  (fun _ _ _ _ => ⟨fun hF => by simp [hRnNoFold, hParNoFold] at hF, fun cAP pO hCAP hPO => by
                    rw [hCAP, hPO, Option.getD_some, Option.getD_some] at hSubOk
                    obtain ⟨_, _, _, hMLen, hMSafe, _⟩ := hChildAtParProps cAP hCAP
                    rw [hParentOrig, Option.some.injEq] at hPO; subst pO
                    refine ⟨(fun hm => by have := (hMultiSpec hm).2; rw [hPadT] at this; cases this),
                      (fun _ hp => by rw [hPadT] at hp; cases hp),
                      (fun _ => hSubOk), (fun pPhys hP fnEnv env => ?_)⟩
                    change (match af.physBoundsOf? parentSym with | some bx => bx | none => parentOrigBox) = pPhys at hP; rw [hParNoPhys] at hP; subst pPhys
                    exact proveBoxSubset_boxEvalCovers (boxSafe_to_true hMSafe)
                      (boxSafe_to_true hParentOrigSafe) (hParentOrigLen.trans hMLen.symm).le hSubOk⟩)
              have hOldEdges := hPreserveOld rfl hRootStep hDiagUnch (fun _ h => h) (fun _ _ => rfl)
                (fun _ _ _ _ => ⟨rfl, Iff.rfl⟩) (fun h => by rw [hNoChC] at h; cases h)
              refine ⟨⟨hA'.1, hA'.2⟩, hInv.grown_nodup, hGrownUnch _ rfl rfl rfl hCNG,
                fun v hv => hHasChildMono v (hInv.grown_has_child v hv), hInv.physBounds_only_grown,
                callAndPadTreesDisjoint_step hNewRoot hInv.trees_call_pad_disjoint hDisjOk _ rfl
                  (by simp [hPadT]),
                fun fid idx hm => by
                  obtain ⟨c, p, t, hmP, h1, h2, h3⟩ := hInv.eliminated_valid fid idx hm
                  exact ⟨c, p, t, List.mem_cons_of_mem _ hmP, h1, h2, h3⟩,
                hPadUnique _ rfl hRootStep (fun _ => hNoPadBoth) (fun hp => by rw [hPadT] at hp; cases hp),
                hExtOutTotal _ hRootStep hExtOutTotOk,
                fun c p t hm => ?_, hEdgesOffOk _ rfl, hGrownEvalUnch _ rfl rfl rfl, hFwdSlPres _ rfl⟩
              rcases List.mem_cons.mp hm with hEq | hOld
              · rcases Prod.mk.inj hEq with ⟨rfl, hEq2⟩; rcases Prod.mk.inj hEq2 with ⟨rfl, rfl⟩; exact hNewEdge
              · exact hOldEdges c p t hOld
            · simp at hCommit
        · -- Branch 6c & 6d: Unpadded copy onto unfolded non-ext-read-only parent.
          simp only [hPadT, Bool.false_eq_true, ↓reduceIte] at hCommit
          have hPadF : tr.isPadded = false := by cases h0 : tr.isPadded <;> simp [h0] at hPadT ⊢
          by_cases hMulti : tr.isMultiInput = true
          · -- Branch 6c: Multi-input unpadded copy (`makeConcat` / `makeStack`).
            simp only [hMulti, ↓reduceIte] at hCommit
            by_cases h6cBad : (tr.isForward || af.isGrown parentSym || hasAliasChild af childSym) = true
            · simp [h6cBad] at hCommit
            simp only [h6cBad, Bool.false_eq_true, ↓reduceIte] at hCommit
            simp only [Bool.or_eq_true, not_or] at h6cBad
            have hFwdF : tr.isForward = false := by cases h0 : tr.isForward <;> simp [h0] at h6cBad ⊢
            have hParNG : parentSym ∉ af.wasGrown := by unfold AliasForest.isGrown at h6cBad; simpa using h6cBad.1.2
            have hParNoPhys : af.physBoundsOf? parentSym = none := by
              cases h0 : af.physBoundsOf? parentSym with
              | none => rfl
              | some _ => exfalso; exact hParNG (hInv.physBounds_only_grown parentSym (by simp [h0]))
            have hNoChC : hasAliasChild af childSym = false := by
              cases h0 : hasAliasChild af childSym <;> simp [h0] at h6cBad ⊢
            split at hCommit
            · rename_i hMultiOk
              simp only [Option.some.injEq] at hCommit; subst af'
              obtain ⟨hRootStep, hDiagUnch⟩ := hNewRootOf
                { af with parentOf := (childSym, parentSym, tr) :: af.parentOf,
                          eliminatedEdges := (sf.orig.id, tr.inputIdx) :: af.eliminatedEdges } rfl
              have hNewEdge : AliasEdgeValid spec fp _ childSym parentSym tr :=
                hMakeNewEdge rfl hRootStep hDiagUnch (fun _ => by rw [hCopyId]; exact List.mem_cons_self) hNoFoldC (by simp [AliasForest.isGrown, hCNG])
                  (fun rn hRn hExt => by rw [hRootF, Option.some.injEq] at hRn; subst rn; rcases hExt with h | h <;> simp [hRnNI, hRnNC] at h)
                  (fun hp => by rw [hPadF] at hp; cases hp)
                  (fun _ _ _ _ => ⟨fun hF => by simp [hRnNoFold, hParNoFold] at hF, fun cAP pO hCAP hPO => by
                    rw [hCAP, hPO, Option.getD_some, Option.getD_some] at hMultiOk
                    have hFitsOC : sinp.outputCrop.isEmpty = false →
                        proveBoxSubset (mapChildBoxToParent tr cAP parent.expr.dims.length) sinp.outputCrop = true := by
                      intro hNE
                      unfold multiInputSliceSafe at hMultiOk
                      rw [hSinpAt] at hMultiOk; simp only [Bool.and_eq_true, hNE, Bool.false_eq_true, ↓reduceIte] at hMultiOk
                      exact hMultiOk.1.2
                    have hSubOk : proveBoxSubset (mapChildBoxToParent tr cAP parent.expr.dims.length) pO = true := by
                      unfold multiInputSliceSafe at hMultiOk
                      rw [hSinpAt] at hMultiOk; simp only [Bool.and_eq_true] at hMultiOk; exact hMultiOk.2
                    obtain ⟨_, _, _, hMLen, hMSafe, _⟩ := hChildAtParProps cAP hCAP
                    rw [hParentOrig, Option.some.injEq] at hPO; subst pO
                    refine ⟨fun _ => ⟨hFwdF, hPadF, hMultiOk⟩, fun _ _ hNE => hFitsOC hNE, fun _ => hSubOk, fun pPhys hP fnEnv env => ?_⟩
                    change (match af.physBoundsOf? parentSym with | some bx => bx | none => parentOrigBox) = pPhys at hP; rw [hParNoPhys] at hP; subst pPhys
                    exact proveBoxSubset_boxEvalCovers (boxSafe_to_true hMSafe)
                      (boxSafe_to_true hParentOrigSafe) (hParentOrigLen.trans hMLen.symm).le hSubOk⟩)
              have hOldEdges := hPreserveOld rfl hRootStep hDiagUnch (fun _ h => List.mem_cons_of_mem _ h) (fun _ _ => rfl)
                (fun _ _ _ _ => ⟨rfl, Iff.rfl⟩) (fun h => by rw [hNoChC] at h; cases h)
              refine ⟨⟨hA'.1, hA'.2⟩, hInv.grown_nodup, hGrownUnch _ rfl rfl rfl hCNG,
                fun v hv => hHasChildMono v (hInv.grown_has_child v hv), hInv.physBounds_only_grown,
                callAndPadTreesDisjoint_step hNewRoot hInv.trees_call_pad_disjoint hDisjOk _ rfl
                  (by simp [hPadF, hCopyId]),
                hElimAdd _ rfl rfl hPadF,
                hPadUnique _ rfl hRootStep (fun hp => by rw [hPadF] at hp; cases hp) (fun _ hc => by rw [hNoChC] at hc; cases hc),
                hExtOutTotal _ hRootStep hExtOutTotOk,
                fun c p t hm => ?_, hEdgesOffOk _ rfl, hGrownEvalUnch _ rfl rfl rfl, hFwdSlPres _ rfl⟩
              rcases List.mem_cons.mp hm with hEq | hOld
              · rcases Prod.mk.inj hEq with ⟨rfl, hEq2⟩; rcases Prod.mk.inj hEq2 with ⟨rfl, rfl⟩; exact hNewEdge
              · exact hOldEdges c p t hOld
            · simp at hCommit
          · -- Branch 6d: Single-input unpadded copy (forward or backward, possibly chained!).
            simp only [hMulti, Bool.false_eq_true, ↓reduceIte] at hCommit
            have hMultiF : tr.isMultiInput = false := by cases h0 : tr.isMultiInput <;> simp [h0] at hMulti ⊢
            simp at hCommit
            rcases hCommit with ⟨⟨⟨hC1, hC2⟩, hOutCropOk⟩, hSubOk, rfl⟩
            obtain ⟨hRootStep, hDiagUnch⟩ := hNewRootOf
              { af with parentOf := (childSym, parentSym, tr) :: af.parentOf,
                        eliminatedEdges := (sf.orig.id, tr.inputIdx) :: af.eliminatedEdges } rfl
            have hNewEdge : AliasEdgeValid spec fp _ childSym parentSym tr :=
              hMakeNewEdge rfl hRootStep hDiagUnch (fun _ => by rw [hCopyId]; exact List.mem_cons_self) hNoFoldC (by simp [AliasForest.isGrown, hCNG])
                (fun rn hRn hExt => by rw [hRootF, Option.some.injEq] at hRn; subst rn; rcases hExt with h | h <;> simp [hRnNI, hRnNC] at h)
                (fun hp => by rw [hPadF] at hp; cases hp)
                (fun _ _ _ _ => ⟨fun hF => by simp [hRnNoFold, hParNoFold] at hF, fun cAP pO hCAP hPO => by
                  rw [hCAP, hPO, Option.getD_some, Option.getD_some] at hSubOk
                  rw [hCAP, Option.getD_some] at hOutCropOk
                  obtain ⟨_, _, _, hMLen, hMSafe, _⟩ := hChildAtParProps cAP hCAP
                  rw [hParentOrig, Option.some.injEq] at hPO; subst pO
                  refine ⟨(fun hm => by rw [hMultiF] at hm; cases hm),
                    (fun hFwdF _ hNE => hOutCropOk hFwdF (by cases h0 : sinp.outputCrop <;> simp [h0] at hNE ⊢)),
                    (fun _ => hSubOk), (fun pPhys hP fnEnv env => ?_)⟩
                  have hCovOrig : BoxEvalCovers fnEnv env (mapChildBoxToParent tr cAP parent.expr.dims.length) parentOrigBox :=
                    proveBoxSubset_boxEvalCovers (boxSafe_to_true hMSafe)
                      (boxSafe_to_true hParentOrigSafe) (hParentOrigLen.trans hMLen.symm).le hSubOk
                  cases hPh : af.physBoundsOf? parentSym with
                  | none =>
                    change (match af.physBoundsOf? parentSym with | some bx => bx | none => parentOrigBox) = pPhys at hP
                    rw [hPh] at hP; subst pPhys; exact hCovOrig
                  | some pBox =>
                    change (match af.physBoundsOf? parentSym with | some bx => bx | none => parentOrigBox) = pPhys at hP
                    rw [hPh] at hP; subst pPhys
                    have hParGrown : parentSym ∈ af.wasGrown := hInv.physBounds_only_grown parentSym (by simp [hPh])
                    obtain ⟨nG, pBoxG, origBoxG, hFG, _, _, _, _, _, hPhG, hOrigG, _, _, _, hSubG⟩ := hInv.grown_valid parentSym hParGrown
                    rw [hParentF, Option.some.injEq] at hFG; subst nG
                    rw [hPh, Option.some.injEq] at hPhG; subst pBoxG
                    rw [hParentOrig, Option.some.injEq] at hOrigG; subst origBoxG
                    intro eM eP hM hP' pt hpt
                    obtain ⟨eO, hO, hOinP⟩ := hSubG fnEnv env eP hP'
                    exact hOinP pt (hCovOrig eM eO hM hO pt hpt)⟩)
            have hOldEdges := hPreserveOld rfl hRootStep hDiagUnch (fun _ h => List.mem_cons_of_mem _ h) (fun _ _ => rfl)
              (fun _ _ _ _ => ⟨rfl, Iff.rfl⟩)
              (fun hHasCh => ⟨hRnNI, hRnNC, hRnNoFold, hNoFoldC, (hC1 hHasCh).2, fun hSh =>
                ⟨(hC2 hSh).1.1.1.2, (hC2 hSh).1.2,
                 by have h := (hC2 hSh).2; cases hEt : tr.emitKind <;> simp [hEt] at h ⊢⟩⟩)
            refine ⟨⟨hA'.1, hA'.2⟩, hInv.grown_nodup, hGrownUnch _ rfl rfl rfl hCNG,
              fun v hv => hHasChildMono v (hInv.grown_has_child v hv), hInv.physBounds_only_grown,
              callAndPadTreesDisjoint_step hNewRoot hInv.trees_call_pad_disjoint hDisjOk _ rfl
                (by simp [hPadF, hCopyId]),
              hElimAdd _ rfl rfl hPadF,
              hPadUnique _ rfl hRootStep (fun hp => by rw [hPadF] at hp; cases hp) (fun _ hc => (hC1 hc).2),
              hExtOutTotal _ hRootStep hExtOutTotOk,
              fun c p t hm => ?_, hEdgesOffOk _ rfl, hGrownEvalUnch _ rfl rfl rfl, hFwdSlPres _ rfl⟩
            rcases List.mem_cons.mp hm with hEq | hOld
            · rcases Prod.mk.inj hEq with ⟨rfl, hEq2⟩; rcases Prod.mk.inj hEq2 with ⟨rfl, rfl⟩; exact hNewEdge
            · exact hOldEdges c p t hOld

/-- Convert `buildForwardTransform` into `TransformBuiltSpec`. -/
theorem buildForwardTransform_to_spec {spec : PipelineSpec} {fp : FoldedPipeline} {af : AliasForest}
    (hfv : FoldedValid spec fp) {e : CopyEdgeCandidate} {tr : AliasTransform}
    (heSf : e.sf ∈ fp.base.sanFuncs)
    (heSrc : ∀ sinp, e.sf.inputs[e.inputIdx]? = some sinp → sinp.orig.buffer = e.src)
    (heDst : ∀ o, e.sf.orig.outputs = [o] → o.buffer = e.dst)
    (hBuild : buildForwardTransform fp af e.sf e.inputIdx = some tr) :
    TransformBuiltSpec spec fp af e.sf e.dst e.src tr := by
  obtain ⟨srcNode, dstNode, sinp, o, copyOp, hSrcF, hDstF, hKind, hOuts, hInp, hCopyId, hIdx,
    hFwd, hMulti, hNotMulti, hSlAllNone, hOCAllUncon, hOS, hPLen, hOLen, hILen, hOSafe, hEk, hCoord, hOffEv⟩ :=
    buildForwardTransform_spec hfv e.sf e.inputIdx tr heSf hBuild
  have hSrcEq := heSrc sinp hInp
  have hDstEq := heDst o hOuts
  have hSrcSym : srcNode.sym = e.src := by rw [← hSrcEq]; exact (findNode?_basic hfv hSrcF).1
  rw [hSrcEq] at hSrcF; rw [hDstEq] at hDstF
  refine ⟨dstNode, srcNode, sinp, o, copyOp, heSf, hDstF, hSrcF, hKind, hOuts, hIdx ▸ hInp,
    hCopyId, (fun hm => by rw [hMulti] at hm; cases hm),
    (fun hp => by rw [hMulti, hNotMulti hp]),
    (fun _ => ⟨hSrcEq, hDstEq, hMulti, hSlAllNone, hOCAllUncon⟩),
    (fun hf => by rw [hFwd] at hf; cases hf), hPLen, hOLen, hILen, hOSafe,
    (by rw [hOS]; simp), ?_, ?_, hOffEv, fun _ => hOS⟩
  · cases hEt : tr.emitKind with
    | cropOnly nc =>
      simp only [hEt] at hEk ⊢
      exact ⟨hEk.1, hEk.2.1, hEk.2.2.1, (fun _ => hSrcSym ▸ hEk.2.2.2.1),
        fun hnc => ⟨hFwd, hSrcSym ▸ hEk.2.2.2.2 hnc⟩⟩
    | sliceView _ => simp [hEt] at hEk
    | transposeView perm nc =>
      simp only [hEt] at hEk ⊢
      exact ⟨hEk.1, hEk.2.1, hEk.2.2.1, hEk.2.2.2.1, hEk.2.2.2.2.1,
        (fun _ => hSrcSym ▸ hEk.2.2.2.2.2.1),
        fun hnc => ⟨hFwd, hSrcSym ▸ hEk.2.2.2.2.2.2 hnc⟩⟩
    | shiftedMakeBuffer offs inh =>
      simp only [hEt] at hEk ⊢
      rw [← hSrcSym]
      exact ⟨hEk.1, hEk.2.1, hEk.2.2.1, hEk.2.2.2.1, hEk.2.2.2.2.1, hEk.2.2.2.2.2.1,
        fun d hd => ⟨(fun _ => hEk.2.2.2.2.2.2 d hd), (fun hf => by rw [hFwd] at hf; cases hf)⟩⟩
  · intro fnEnv ρ offVals sliceVals hOffM _
    simp only [hFwd, ↓reduceIte]
    exact hCoord fnEnv ρ offVals sliceVals hOffM

/-- Convert `buildBackwardTransform` into `TransformBuiltSpec`. -/
theorem buildBackwardTransform_to_spec {spec : PipelineSpec} {fp : FoldedPipeline} {af : AliasForest}
    (hfv : FoldedValid spec fp) {e : CopyEdgeCandidate} {tr : AliasTransform}
    (heSf : e.sf ∈ fp.base.sanFuncs)
    (heSrc : ∀ sinp, e.sf.inputs[e.inputIdx]? = some sinp → sinp.orig.buffer = e.src)
    (heDst : ∀ o, e.sf.orig.outputs = [o] → o.buffer = e.dst)
    (hBuild : buildBackwardTransform fp af e.sf e.inputIdx = some tr) :
    TransformBuiltSpec spec fp af e.sf e.src e.dst tr := by
  obtain ⟨srcNode, dstNode, sinp, o, copyOp, hSrcF, hDstF, hKind, hOuts, hInp, hCopyId, hIdx,
    hFwd, hMulti, hOS, hPLen, hOLen, hILen, hOSafe, hSSafe, hEk, hCoord, hOffEv⟩ :=
    buildBackwardTransform_spec hfv e.sf e.inputIdx tr heSf hBuild
  have hSrcEq := heSrc sinp hInp
  have hDstEq := heDst o hOuts
  have hDstSym : dstNode.sym = e.dst := by rw [← hDstEq]; exact (findNode?_basic hfv hDstF).1
  rw [hSrcEq] at hSrcF; rw [hDstEq] at hDstF
  have hNotSlAllNone : (∀ slices, tr.emitKind ≠ .sliceView slices) → sinp.outputSlice.all Option.isNone = true := by
    intro hNe
    cases hEt : tr.emitKind with
    | sliceView sl => exact absurd hEt (hNe sl)
    | cropOnly _ => simp only [hEt] at hEk; exact hEk.2.1
    | transposeView _ _ => simp only [hEt] at hEk; exact hEk.2.1
    | shiftedMakeBuffer _ _ => simp only [hEt] at hEk; exact hEk.2.2.1
  refine ⟨srcNode, dstNode, sinp, o, copyOp, heSf, hSrcF, hDstF, hKind, hOuts, hIdx ▸ hInp,
    hCopyId, (fun hm => ⟨hFwd, by rw [hMulti, Bool.and_eq_true, Bool.not_eq_true'] at hm; exact hm.1⟩),
    (fun hp => by rw [hMulti, hp]; simp),
    (fun hf => by rw [hFwd] at hf; cases hf), (fun _ => ⟨hSrcEq, hDstEq, hNotSlAllNone, hOS⟩),
    hPLen, hOLen, hILen, hOSafe, hSSafe, ?_, ?_, hOffEv, fun hf => by rw [hFwd] at hf; cases hf⟩
  · cases hEt : tr.emitKind with
    | cropOnly nc =>
      simp only [hEt] at hEk ⊢
      exact ⟨hEk.2.2.1, hEk.2.2.2.1, hEk.2.2.2.2, (fun hf => by rw [hFwd] at hf; cases hf),
        fun hnc => by rw [hEk.1] at hnc; cases hnc⟩
    | sliceView sl =>
      simp only [hEt] at hEk ⊢
      exact ⟨hFwd, hEk.1, hEk.2.1, hEk.2.1.trans hOS.symm, hEk.2.2.1, hEk.2.2.2.1, hEk.2.2.2.2.1, hEk.2.2.2.2.2⟩
    | transposeView perm nc =>
      simp only [hEt] at hEk ⊢
      exact ⟨hEk.2.2.1, hEk.2.2.2.1, hEk.2.2.2.2.1, hEk.2.2.2.2.2.1, hEk.2.2.2.2.2.2,
        (fun hf => by rw [hFwd] at hf; cases hf),
        fun hnc => by rw [hEk.1] at hnc; cases hnc⟩
    | shiftedMakeBuffer offs inh =>
      simp only [hEt] at hEk ⊢
      rw [← hDstSym]
      exact ⟨hEk.1, hEk.2.1, hEk.2.2.2.1, hEk.2.2.2.2.1, hEk.2.2.2.2.2.1, hEk.2.2.2.2.2.2.1,
        fun d hd => ⟨(fun hf => by rw [hFwd] at hf; cases hf), (fun _ => hEk.2.2.2.2.2.2.2 d hd)⟩⟩
  · intro fnEnv ρ offVals sliceVals hOffM hSlM
    simp only [hFwd, Bool.false_eq_true, ↓reduceIte]
    exact hCoord fnEnv ρ offVals sliceVals hOffM hSlM

/-- Validity predicate for a `CopyEdgeCandidate` produced by `collectCopyEdges`. -/
def ValidCopyCandidate (fp : FoldedPipeline) (e : CopyEdgeCandidate) : Prop :=
  e.sf ∈ fp.base.sanFuncs ∧
  (∀ sinp, e.sf.inputs[e.inputIdx]? = some sinp → sinp.orig.buffer = e.src) ∧
  (∀ o, e.sf.orig.outputs = [o] → o.buffer = e.dst)

theorem collectCopyEdges_valid (fp : FoldedPipeline) :
    ∀ e ∈ collectCopyEdges fp, ValidCopyCandidate fp e := by
  intro e he
  unfold collectCopyEdges at he
  obtain ⟨sf, hSf, hInSf⟩ := List.mem_flatMap.mp he
  cases hk : sf.orig.kind with
  | call _ _ _ => simp [hk] at hInSf
  | copy copyOp isPadded =>
    cases hOuts : sf.orig.outputs with
    | nil => simp [hk, hOuts] at hInSf
    | cons o oRest =>
      cases oRest with
      | cons _ _ => simp [hk, hOuts] at hInSf
      | nil =>
        simp only [hk, hOuts, List.mem_filterMap, List.mem_range] at hInSf
        rcases hInSf with ⟨i, _, hMap⟩
        cases hInp : sf.inputs[i]? with
        | none => simp [hInp] at hMap
        | some sinp =>
          simp only [hInp, Option.map_some, Option.some.injEq] at hMap
          subst e
          refine ⟨hSf, ?_, ?_⟩
          · intro sinp' h'; rw [hInp, Option.some.injEq] at h'; subst sinp'; rfl
          · intro o' h'; rw [hOuts, List.cons.injEq] at h'; rw [h'.1]

theorem tryEdge_preserves {spec : PipelineSpec} {fp : FoldedPipeline} {af : AliasForest}
    {e : CopyEdgeCandidate} {onlyToExternal : Bool}
    (hfv : FoldedValid spec fp)
    (hInv : ForestStateInv spec fp af)
    (he : ValidCopyCandidate fp e) :
    ForestStateInv spec fp (tryEdge fp af e onlyToExternal).1 := by
  unfold tryEdge
  dsimp only
  split
  · exact hInv
  · have hFwdOk : ∀ af', ((buildForwardTransform fp af e.sf e.inputIdx).bind fun tr =>
        tryCommitAlias fp af e.sf e.dst e.src tr) = some af' → ForestStateInv spec fp af' := by
      intro af' hB
      cases hTr : buildForwardTransform fp af e.sf e.inputIdx with
      | none => simp [hTr] at hB
      | some tr =>
        simp only [hTr, Option.bind_some] at hB
        exact tryCommitAlias_preserves hfv hInv (buildForwardTransform_to_spec hfv he.1 he.2.1 he.2.2 hTr) hB
    have hBwdOk : ∀ af', ((buildBackwardTransform fp af e.sf e.inputIdx).bind fun tr =>
        tryCommitAlias fp af e.sf e.src e.dst tr) = some af' → ForestStateInv spec fp af' := by
      intro af' hB
      cases hTr : buildBackwardTransform fp af e.sf e.inputIdx with
      | none => simp [hTr] at hB
      | some tr =>
        simp only [hTr, Option.bind_some] at hB
        exact tryCommitAlias_preserves hfv hInv (buildBackwardTransform_to_spec hfv he.1 he.2.1 he.2.2 hTr) hB
    have hOrElse : ∀ (o1 o2 : Option AliasForest),
        (∀ x, o1 = some x → ForestStateInv spec fp x) →
        (∀ x, o2 = some x → ForestStateInv spec fp x) →
        ∀ x, o1.orElse (fun _ => o2) = some x → ForestStateInv spec fp x := by
      intro o1 o2 h1 h2 x hx
      cases o1 with
      | some a => simp [Option.orElse] at hx; subst x; exact h1 a rfl
      | none => simp [Option.orElse] at hx; exact h2 x hx
    let sExt : Bool :=
      match fp.base.findNode? (af.findRoot e.src) with
      | some n => n.isInput || n.isOutput || n.isConstant
      | none => false
    let dExt : Bool :=
      match fp.base.findNode? (af.findRoot e.dst) with
      | some n => n.isInput || n.isOutput || n.isConstant
      | none => false
    let tryFwd := (buildForwardTransform fp af e.sf e.inputIdx).bind fun tr => tryCommitAlias fp af e.sf e.dst e.src tr
    let tryBwd := (buildBackwardTransform fp af e.sf e.inputIdx).bind fun tr => tryCommitAlias fp af e.sf e.src e.dst tr
    let res? : Option AliasForest :=
      if onlyToExternal then
        if sExt then tryFwd.orElse (fun _ => if dExt then tryBwd else none)
        else if dExt then tryBwd
        else none
      else if e.isMultiInput then tryBwd
      else if (dExt && !sExt) || e.isPadded then tryFwd |> fun f => tryBwd.orElse (fun _ => f)
      else tryFwd.orElse (fun _ => tryBwd)
    have hResOk : ∀ x, res? = some x → ForestStateInv spec fp x := by
      intro x hx
      dsimp only [res?] at hx
      by_cases hOT : onlyToExternal = true
      · simp only [hOT, ↓reduceIte] at hx
        by_cases hSE : sExt = true
        · simp only [hSE, ↓reduceIte] at hx
          exact hOrElse tryFwd (if dExt then tryBwd else none) hFwdOk
            (fun y hy => by
              by_cases hDE : dExt = true
              · simp only [hDE, ↓reduceIte] at hy; exact hBwdOk y hy
              · simp [hDE] at hy) x hx
        · simp only [hSE, Bool.false_eq_true, ↓reduceIte] at hx
          by_cases hDE : dExt = true
          · simp only [hDE, ↓reduceIte] at hx; exact hBwdOk x hx
          · simp [hDE] at hx
      · simp only [hOT, Bool.false_eq_true, ↓reduceIte] at hx
        by_cases hMI : e.isMultiInput = true
        · simp only [hMI, ↓reduceIte] at hx; exact hBwdOk x hx
        · simp only [hMI, Bool.false_eq_true, ↓reduceIte] at hx
          by_cases hPB : ((dExt && !sExt) || e.isPadded) = true
          · simp only [hPB, ↓reduceIte] at hx; exact hOrElse tryBwd tryFwd hBwdOk hFwdOk x hx
          · simp only [hPB, Bool.false_eq_true, ↓reduceIte] at hx; exact hOrElse tryFwd tryBwd hFwdOk hBwdOk x hx
    change ForestStateInv spec fp (match res? with | some af' => (af', true) | none => (af, false)).1
    cases hR : res? with
    | some af' => exact hResOk af' hR
    | none => exact hInv

theorem runEdgesPass_preserves {spec : PipelineSpec} {fp : FoldedPipeline}
    (hfv : FoldedValid spec fp) (onlyToExternal : Bool) :
    ∀ (edges : List CopyEdgeCandidate) (af : AliasForest),
      ForestStateInv spec fp af →
      (∀ e ∈ edges, ValidCopyCandidate fp e) →
      ForestStateInv spec fp (runEdgesPass fp edges onlyToExternal af).1 := by
  intro edges af hInv hEs
  unfold runEdgesPass
  suffices ∀ (es : List CopyEdgeCandidate) (cur : AliasForest) (chg : Bool),
      ForestStateInv spec fp cur →
      (∀ e ∈ es, ValidCopyCandidate fp e) →
      ForestStateInv spec fp (es.foldl (fun (p : AliasForest × Bool) e =>
        let r := tryEdge fp p.1 e onlyToExternal; (r.1, p.2 || r.2)) (cur, chg)).1 from
    this edges af false hInv hEs
  intro es; induction es with
  | nil => intro cur _ h _; exact h
  | cons e rest ih =>
    intro cur chg h hes
    simp only [List.foldl_cons]
    exact ih _ _ (tryEdge_preserves hfv h (hes e List.mem_cons_self))
      (fun e' he' => hes e' (List.mem_cons_of_mem _ he'))

theorem runEdgesFixpoint_preserves {spec : PipelineSpec} {fp : FoldedPipeline}
    (hfv : FoldedValid spec fp) (edges : List CopyEdgeCandidate) (onlyToExternal : Bool)
    (hEs : ∀ e ∈ edges, ValidCopyCandidate fp e) :
    ∀ (fuel : Nat) (af : AliasForest),
      ForestStateInv spec fp af →
      ForestStateInv spec fp (runEdgesFixpoint fp edges onlyToExternal fuel af)
  | 0, af, hInv => hInv
  | fuel + 1, af, hInv => by
    unfold runEdgesFixpoint
    dsimp only
    have h1 := runEdgesPass_preserves hfv onlyToExternal edges af hInv hEs
    split
    · exact runEdgesFixpoint_preserves hfv edges onlyToExternal hEs fuel _ h1
    · exact h1

/-- Helper: fresh symbol allocation via `foldl` produces strictly increasing, `Nodup` IDs in `[lo, nxt)`. -/
theorem assignFreshList_props {α : Type} (pred : α → Option Var) :
    ∀ (xs : List α) (acc : List (Var × Var)) (lo nxt0 : Nat),
      lo ≤ nxt0 →
      (acc.map Prod.snd).Nodup →
      (∀ v ∈ acc.map Prod.snd, lo ≤ v.id ∧ v.id < nxt0) →
      let res := xs.foldl (fun (p : List (Var × Var) × Nat) x =>
        match pred x with
        | some k => (p.1 ++ [(k, ⟨p.2⟩)], p.2 + 1)
        | none => p) (acc, nxt0)
      nxt0 ≤ res.2 ∧
      (res.1.map Prod.snd).Nodup ∧
      (∀ v ∈ res.1.map Prod.snd, lo ≤ v.id ∧ v.id < res.2) ∧
      (∀ k, k ∈ res.1.map Prod.fst ↔ k ∈ acc.map Prod.fst ∨ ∃ x ∈ xs, pred x = some k)
  | [], acc, lo, nxt0, hle, hnd, hrng =>
    ⟨Nat.le_refl _, hnd, hrng, fun k => by simp⟩
  | x :: rest, acc, lo, nxt0, hle, hnd, hrng => by
    simp only [List.foldl_cons]
    cases hp : pred x with
    | none =>
      have hSub := assignFreshList_props pred rest acc lo nxt0 hle hnd hrng
      refine ⟨hSub.1, hSub.2.1, hSub.2.2.1, fun k => ?_⟩
      rw [hSub.2.2.2 k]
      constructor
      · rintro (hA | ⟨y, hy, hpy⟩)
        · exact Or.inl hA
        · exact Or.inr ⟨y, List.mem_cons_of_mem _ hy, hpy⟩
      · rintro (hA | ⟨y, hy, hpy⟩)
        · exact Or.inl hA
        · rcases List.mem_cons.mp hy with rfl | hyR
          · rw [hp] at hpy; cases hpy
          · exact Or.inr ⟨y, hyR, hpy⟩
    | some k0 =>
      have hNotMem : (Var.mk nxt0) ∉ acc.map Prod.snd := fun hm => by
        have := (hrng (Var.mk nxt0) hm).2; dsimp only at this; omega
      have hNd' : ((acc ++ [(k0, Var.mk nxt0)]).map Prod.snd).Nodup := by
        rw [List.map_append, List.map_singleton, List.nodup_append]
        exact ⟨hnd, List.nodup_cons.mpr ⟨by simp, List.nodup_nil⟩, fun a ha b hb hEq => by
          simp only [List.mem_singleton] at hb; subst hb; subst hEq; exact hNotMem ha⟩
      have hRng' : ∀ v ∈ (acc ++ [(k0, Var.mk nxt0)]).map Prod.snd, lo ≤ v.id ∧ v.id < nxt0 + 1 := by
        intro v hv
        rw [List.map_append, List.map_singleton, List.mem_append, List.mem_singleton] at hv
        rcases hv with hOld | rfl
        · have := hrng v hOld; omega
        · dsimp only; omega
      have hSub := assignFreshList_props pred rest (acc ++ [(k0, Var.mk nxt0)]) lo (nxt0 + 1) (by omega) hNd' hRng'
      dsimp only
      refine ⟨Nat.le_trans (Nat.le_succ _) hSub.1, hSub.2.1, hSub.2.2.1, fun k => ?_⟩
      rw [hSub.2.2.2 k, List.map_append, List.map_singleton, List.mem_append, List.mem_singleton]
      constructor
      · rintro ((hA | rfl) | ⟨y, hy, hpy⟩)
        · exact Or.inl hA
        · exact Or.inr ⟨x, List.mem_cons_self, hp⟩
        · exact Or.inr ⟨y, List.mem_cons_of_mem _ hy, hpy⟩
      · rintro (hA | ⟨y, hy, hpy⟩)
        · exact Or.inl (Or.inl hA)
        · rcases List.mem_cons.mp hy with rfl | hyR
          · rw [hp, Option.some.injEq] at hpy; subst k0; exact Or.inl (Or.inr rfl)
          · exact Or.inr ⟨y, hyR, hpy⟩

theorem find_fst_isSome_iff {α : Type} {xs : List (Var × α)} {k : Var} :
    ((xs.find? (fun p => p.1 == k)).map Prod.snd).isSome = true ↔ k ∈ xs.map Prod.fst := by
  constructor
  · intro h
    obtain ⟨v, hv⟩ := Option.isSome_iff_exists.mp h
    obtain ⟨⟨k', v'⟩, hF, _⟩ := Option.map_eq_some_iff.mp hv
    have hBeq := List.find?_some hF
    simp only [beq_iff_eq] at hBeq; subst k'
    exact List.mem_map.mpr ⟨(k, v'), List.mem_of_find?_eq_some hF, rfl⟩
  · intro h
    obtain ⟨⟨k', v'⟩, hMem, hEq⟩ := List.mem_map.mp h
    dsimp only at hEq; subst k'
    cases hF : xs.find? (fun p => p.1 == k) with
    | some _ => simp
    | none =>
      have := List.find?_eq_none.mp hF (k, v') hMem; simp at this

/-- Main Stage 3b correctness theorem: `aliasCopies` always certifies `AliasedValid`. -/
theorem aliasCopies_valid {spec : PipelineSpec} {fp : FoldedPipeline} {al : AliasedPipeline}
    (hfv : FoldedValid spec fp)
    (hRun : aliasCopies fp = .ok al) :
    AliasedValid spec al := by
  unfold aliasCopies at hRun
  by_cases hNoAlias : fp.base.spec.options.noAliasBuffers = true
  · simp only [hNoAlias, ↓reduceIte, Except.ok.injEq] at hRun; subst al
    have hEmp := forestStateInv_empty hfv
    have hProps := forestAcyclic_props hEmp.acyclic
    exact
      { folded_valid := hfv
        nextVarId_ge := Nat.le_refl _
        parentOf_nodup := hEmp.acyclic.1
        acyclic := fun c p t hm => (hProps.2.1 c p t hm).symm
        root_unaliased := hProps.1
        fresh_syms_nodup := List.nodup_nil
        fresh_syms_range := by simp [AliasForest.empty]
        sharedSyms_complete := by simp [AliasForest.empty, AliasForest.sharedSym?]
        viewTmpSyms_complete := by simp [AliasForest.empty]
        grown_valid := hEmp.grown_valid
        trees_call_pad_disjoint := hEmp.trees_call_pad_disjoint
        eliminated_valid := hEmp.eliminated_valid
        tree_at_most_one_padded := hEmp.tree_at_most_one_padded
        extOut_tree_producers_total := hEmp.extOut_tree_producers_total
        edges_valid := hEmp.edges_valid
        edges_offsets_eval_ok := hEmp.edges_offsets_eval_ok
        grown_eval_ok := hEmp.grown_eval_ok
        forward_outputSlice_nil := hEmp.forward_outputSlice_nil
        physBounds_only_grown := hEmp.physBounds_only_grown }
  · simp only [hNoAlias, Bool.false_eq_true, ↓reduceIte, Except.ok.injEq] at hRun
    -- Prove `ForestStateInv` after the depth-ordered fold!
    let edges := collectCopyEdges fp
    have hEdgesValid : ∀ e ∈ edges, ValidCopyCandidate fp e := collectCopyEdges_valid fp
    let maxDepth := edges.foldl (fun acc e => max acc e.maxDepth) 0
    let depths := (List.range (maxDepth + 1)).reverse
    let fuel := edges.length + 1
    let af0 := depths.foldl (fun af depth =>
      let dUnpad := edges.filter (fun e => e.maxDepth == depth && !e.isPadded)
      let dPad := edges.filter (fun e => e.maxDepth == depth && e.isPadded)
      let af1 := runEdgesFixpoint fp dUnpad true fuel af
      let af2 := runEdgesFixpoint fp dUnpad false fuel af1
      (runEdgesPass fp dPad false af2).1) AliasForest.empty
    have hInv0 : ForestStateInv spec fp af0 := by
      suffices ∀ (ds : List Nat) (cur : AliasForest),
          ForestStateInv spec fp cur →
          ForestStateInv spec fp (ds.foldl (fun af depth =>
            let dUnpad := edges.filter (fun e => e.maxDepth == depth && !e.isPadded)
            let dPad := edges.filter (fun e => e.maxDepth == depth && e.isPadded)
            let af1 := runEdgesFixpoint fp dUnpad true fuel af
            let af2 := runEdgesFixpoint fp dUnpad false fuel af1
            (runEdgesPass fp dPad false af2).1) cur) from
        this depths AliasForest.empty (forestStateInv_empty hfv)
      intro ds; induction ds with
      | nil => intro cur h; exact h
      | cons d rest ih =>
        intro cur h
        simp only [List.foldl_cons]
        have hUnpV : ∀ e ∈ edges.filter (fun e => e.maxDepth == d && !e.isPadded), ValidCopyCandidate fp e :=
          fun e he => hEdgesValid e (List.mem_filter.mp he).1
        have hPadV : ∀ e ∈ edges.filter (fun e => e.maxDepth == d && e.isPadded), ValidCopyCandidate fp e :=
          fun e he => hEdgesValid e (List.mem_filter.mp he).1
        have h1 := runEdgesFixpoint_preserves hfv _ true hUnpV fuel cur h
        have h2 := runEdgesFixpoint_preserves hfv _ false hUnpV fuel _ h1
        have h3 := runEdgesPass_preserves hfv false _ _ h2 hPadV
        exact ih _ h3
    -- Analyze `assignAliasFreshSyms af0 fp.nextVarId`.
    have hSh := assignFreshList_props (fun v : Var => some v) af0.wasGrown [] fp.nextVarId fp.nextVarId
      (Nat.le_refl _) List.nodup_nil (by simp)
    let shRes := af0.wasGrown.foldl (fun (p : List (Var × Var) × Nat) v => (p.1 ++ [(v, ⟨p.2⟩)], p.2 + 1))
      ([], fp.nextVarId)
    have hShEq : shRes = af0.wasGrown.foldl (fun (p : List (Var × Var) × Nat) x =>
        match (some x : Option Var) with
        | some k => (p.1 ++ [(k, ⟨p.2⟩)], p.2 + 1)
        | none => p) ([], fp.nextVarId) := rfl
    have hVt := assignFreshList_props
      (fun (e : Var × Var × AliasTransform) =>
        match e.2.2.emitKind with
        | .sliceView _ => some e.1
        | .transposeView _ false => some e.1
        | _ => none)
      af0.parentOf [] shRes.2 shRes.2 (Nat.le_refl _) List.nodup_nil (by simp)
    let vtRes := af0.parentOf.foldl (fun (p : List (Var × Var) × Nat) (e : Var × Var × AliasTransform) =>
      match e.2.2.emitKind with
      | .sliceView _ => (p.1 ++ [(e.1, ⟨p.2⟩)], p.2 + 1)
      | .transposeView _ false => (p.1 ++ [(e.1, ⟨p.2⟩)], p.2 + 1)
      | _ => p) ([], shRes.2)
    have hVtEq : vtRes = af0.parentOf.foldl (fun (p : List (Var × Var) × Nat) (x : Var × Var × AliasTransform) =>
        match (match x.2.2.emitKind with
               | .sliceView _ => some x.1
               | .transposeView _ false => some x.1
               | _ => none) with
        | some k => (p.1 ++ [(k, ⟨p.2⟩)], p.2 + 1)
        | none => p) ([], shRes.2) := by
      dsimp only [vtRes]
      congr 1; funext p x; cases x.2.2.emitKind with
      | cropOnly _ => rfl
      | sliceView _ => rfl
      | transposeView _ nc => cases nc <;> rfl
      | shiftedMakeBuffer _ _ => rfl
    have hAssignEq : assignAliasFreshSyms af0 fp.nextVarId =
        ({ af0 with sharedSyms := shRes.1, viewTmpSyms := vtRes.1 }, vtRes.2) := rfl
    change { folded := fp, forest := (assignAliasFreshSyms af0 fp.nextVarId).1,
             nextVarId := (assignAliasFreshSyms af0 fp.nextVarId).2 } = al at hRun
    rw [hAssignEq] at hRun; subst al
    have hProps := forestAcyclic_props hInv0.acyclic
    -- Updating `sharedSyms`/`viewTmpSyms` leaves `parentOf`, `physBounds`, `wasGrown`, `eliminatedEdges`,
    -- `findRoot`, `aliasDepth`, `chainIsDiagonal`, `parentOf?`, `physBoundsOf?`, `isGrown`, `isEliminatedEdge`
    -- definitionally unchanged!
    let afFin : AliasForest := { af0 with sharedSyms := shRes.1, viewTmpSyms := vtRes.1 }
    have hFinRoot : ∀ v, afFin.findRoot v = af0.findRoot v := fun v => by
      unfold AliasForest.findRoot
      suffices ∀ (k : Nat) (w : Var), afFin.findRootFuel k w = af0.findRootFuel k w from this _ v
      intro k; induction k with
      | zero => intro _; rfl
      | succ k' ih =>
        intro w; simp only [AliasForest.findRootFuel, AliasForest.parentOf?, afFin]
        cases _ : (af0.parentOf.find? (fun p => p.1 == w)).map Prod.snd with
        | none => rfl
        | some pr => exact ih pr.1
    have hFinDepth : ∀ v, afFin.aliasDepth v = af0.aliasDepth v := fun v => by
      unfold AliasForest.aliasDepth
      suffices ∀ (k : Nat) (w : Var), afFin.aliasDepthFuel k w = af0.aliasDepthFuel k w from this _ v
      intro k; induction k with
      | zero => intro _; rfl
      | succ k' ih =>
        intro w; simp only [AliasForest.aliasDepthFuel, AliasForest.parentOf?, afFin]
        cases _ : (af0.parentOf.find? (fun p => p.1 == w)).map Prod.snd with
        | none => rfl
        | some pr => exact congrArg (1 + ·) (ih pr.1)
    have hFinDiag : ∀ v, afFin.chainIsDiagonal v = af0.chainIsDiagonal v := fun v => by
      unfold AliasForest.chainIsDiagonal
      suffices ∀ (k : Nat) (w : Var), afFin.chainIsDiagonalFuel k w = af0.chainIsDiagonalFuel k w from this _ v
      intro k; induction k with
      | zero => intro _; rfl
      | succ k' ih =>
        intro w; simp only [AliasForest.chainIsDiagonalFuel, AliasForest.parentOf?, afFin]
        cases _ : (af0.parentOf.find? (fun p => p.1 == w)).map Prod.snd with
        | none => rfl
        | some pr =>
          dsimp only
          cases pr.2.emitKind with
          | cropOnly _ => exact ih pr.1
          | shiftedMakeBuffer _ _ => exact ih pr.1
          | sliceView _ => rfl
          | transposeView _ _ => rfl
    rw [← hShEq] at hSh
    rw [← hVtEq] at hVt
    refine
      { folded_valid := hfv
        nextVarId_ge := Nat.le_trans hSh.1 hVt.1
        parentOf_nodup := hInv0.acyclic.1
        acyclic := fun c p t hm => by
          rw [hFinDepth, hFinDepth, hFinRoot, hFinRoot]
          exact ⟨(hProps.2.1 c p t hm).2, (hProps.2.1 c p t hm).1⟩
        root_unaliased := fun v => by rw [hFinRoot]; exact hProps.1 v
        fresh_syms_nodup := by
          rw [List.nodup_append]
          refine ⟨hSh.2.1, hVt.2.1, fun a ha b hb hEq => ?_⟩
          have h1 := (hSh.2.2.1 a ha).2
          have h2 := (hVt.2.2.1 b hb).1
          rw [hEq] at h1; omega
        fresh_syms_range := by
          intro v hv
          rw [List.mem_append] at hv
          rcases hv with h1 | h2
          · have := hSh.2.2.1 v h1; exact ⟨this.1, Nat.lt_of_lt_of_le this.2 hVt.1⟩
          · have := hVt.2.2.1 v h2; exact ⟨Nat.le_trans hSh.1 this.1, this.2⟩
        sharedSyms_complete := fun v => by
          unfold AliasForest.sharedSym?
          rw [find_fst_isSome_iff, hSh.2.2.2 v]; simp
        viewTmpSyms_complete := fun child parent tr hm hKind => by
          unfold AliasForest.viewTmpSym?
          rw [find_fst_isSome_iff, hVt.2.2.2 child]
          right
          refine ⟨(child, parent, tr), hm, ?_⟩
          cases hEt : tr.emitKind with
          | sliceView _ => rfl
          | transposeView _ nc =>
            cases nc with
            | false => rfl
            | true => simp [hEt] at hKind
          | cropOnly _ => simp [hEt] at hKind
          | shiftedMakeBuffer _ _ => simp [hEt] at hKind
        grown_valid := hInv0.grown_valid
        trees_call_pad_disjoint := by
          intro f hf
          have h0 := hInv0.trees_call_pad_disjoint f hf
          cases hk : f.kind with
          | call _ _ _ =>
            rw [hk] at h0
            exact ⟨fun j1 j2 o1 o2 hne h1 h2 => by rw [hFinRoot, hFinRoot]; exact h0.1 j1 j2 o1 o2 hne h1 h2,
                   fun inp hinp o ho => by rw [hFinRoot, hFinRoot]; exact h0.2 inp hinp o ho⟩
          | copy _ isPadded =>
            cases isPadded with
            | true =>
              rw [hk] at h0
              intro s p o h1 h2
              obtain ⟨hPad, hSrc⟩ := h0 s p o h1 h2
              rw [hFinRoot, hFinRoot, hFinRoot]
              exact ⟨hPad, hSrc⟩
            | false =>
              rw [hk] at h0
              exact fun o h1 i inp h2 h3 => by rw [hFinRoot, hFinRoot]; exact h0 o h1 i inp h2 h3
        eliminated_valid := hInv0.eliminated_valid
        tree_at_most_one_padded := fun c1 p1 t1 c2 p2 t2 h1 h2 hR hp1 hp2 => by
          rw [hFinRoot, hFinRoot] at hR
          exact hInv0.tree_at_most_one_padded c1 p1 t1 c2 p2 t2 h1 h2 hR hp1 hp2
        extOut_tree_producers_total := fun b hb hNO hR f hf copyOp => by
          rw [hFinRoot] at hR
          exact hInv0.extOut_tree_producers_total b hb hNO hR f hf copyOp
        edges_valid := fun c p t hm => by
          have hE := hInv0.edges_valid c p t hm
          rcases hE with ⟨ch, pa, sf, sinp, o, h1, h2, h3, h4, h5, h6, h7, h8, h8b, h9, h10, h11, h12,
            h13, h14, h15, h16, h17, h18, h19, hEk, hCoord, hUnp, hPad, hFold, hGrown, hExtR, hNonExt⟩
          refine ⟨ch, pa, sf, sinp, o, h1, h2, h3, h4, h5, h6, h7, h8, h8b, h9, h10, h11, h12,
            h13, h14, h15, h16, h17, h18, h19, ?_, hCoord, hUnp, ?_, hFold, hGrown, ?_, ?_⟩
          · cases hEt : t.emitKind with
            | cropOnly _ => simpa [hEt] using hEk
            | sliceView _ => simpa [hEt] using hEk
            | transposeView _ _ => simpa [hEt] using hEk
            | shiftedMakeBuffer _ _ =>
              simp only [hEt] at hEk ⊢; rw [hFinRoot, hFinDiag]; exact hEk
          · intro hp; rw [hFinRoot]; exact hPad hp
          · intro rn hRn hExt; rw [hFinRoot] at hRn; exact hExtR rn hRn hExt
          · intro rn hRn hNI hNC; rw [hFinRoot] at hRn ⊢; exact hNonExt rn hRn hNI hNC
        edges_offsets_eval_ok := hInv0.edges_offsets_eval_ok
        grown_eval_ok := hInv0.grown_eval_ok
        forward_outputSlice_nil := hInv0.forward_outputSlice_nil
        physBounds_only_grown := hInv0.physBounds_only_grown }

/-! ### Section 9: Downstream Helpers for `Emit` and `Soundness` -/

theorem sortNodesByAliasDepth_perm (af : AliasForest) (nodes : List BufferNode) :
    (sortNodesByAliasDepth af nodes).Perm nodes :=
  List.mergeSort_perm nodes _

/-- In `sortNodesByAliasDepth af nodes`, an alias parent ALWAYS appears strictly before
    its same-scope alias child (so parent declarations wrap child view declarations). -/
theorem sortNodesByAliasDepth_parent_before_child {af : AliasForest}
    (hAcy : ∀ c p tr, (c, p, tr) ∈ af.parentOf → af.aliasDepth p < af.aliasDepth c)
    {nodes : List BufferNode} {l₁ l₂ : List BufferNode} {child parent : BufferNode} {tr : AliasTransform}
    (hSplit : sortNodesByAliasDepth af nodes = l₁ ++ child :: l₂)
    (hParMem : parent ∈ l₂)
    (hEdge : (child.sym, parent.sym, tr) ∈ af.parentOf) : False := by
  have hPw : List.Pairwise (fun a b => decide (af.aliasDepth a.sym ≤ af.aliasDepth b.sym) = true)
      (sortNodesByAliasDepth af nodes) :=
    List.pairwise_mergeSort (le := fun a b => decide (af.aliasDepth a.sym ≤ af.aliasDepth b.sym))
      (fun a b c h1 h2 => decide_eq_true_eq.mpr (Nat.le_trans (decide_eq_true_eq.mp h1) (decide_eq_true_eq.mp h2)))
      (fun a b => by simp only [Bool.or_eq_true, decide_eq_true_eq]; omega)
      nodes
  rw [hSplit] at hPw
  have hPw2 := (List.pairwise_append.mp hPw).2.1
  have hLe := decide_eq_true_eq.mp ((List.pairwise_cons.mp hPw2).1 parent hParMem)
  have hLt := hAcy child.sym parent.sym tr hEdge
  omega

/-- Injectivity of `evalEdgeMap` on child coordinates of length `childRank`. -/
theorem evalEdgeMap_injective {tr : AliasTransform} {childRank parentRank : Nat}
    {offVals : List Int} {sliceVals : List (Option Int)}
    (hEk : match tr.emitKind with
      | .cropOnly _ => childRank = parentRank
      | .sliceView slices =>
        slices.length = sliceVals.length ∧
        slices.length ≤ parentRank ∧
        (∀ d : Nat, (slices[d]?.bind id).isSome = (sliceVals[d]?.bind id).isSome) ∧
        childRank + slices.countP Option.isSome = parentRank
      | .transposeView perm _ => childRank = parentRank ∧ isBijectivePerm childRank perm = true
      | .shiftedMakeBuffer _ _ => childRank = parentRank)
    {c₁ c₂ : Coord} (hLen1 : c₁.length = childRank) (hLen2 : c₂.length = childRank)
    (hEq : evalEdgeMap tr parentRank offVals sliceVals c₁ =
           evalEdgeMap tr parentRank offVals sliceVals c₂) :
    c₁ = c₂ := by
  apply List.ext_getElem (by omega)
  intro d hd1 hd2
  have hd : d < childRank := by omega
  cases hEt : tr.emitKind with
  | cropOnly _ =>
    simp only [hEt] at hEk
    unfold evalEdgeMap at hEq; simp only [hEt] at hEq
    have hD := congrArg (fun l => l[d]?) hEq
    simp only [List.getElem?_map, List.getElem?_range (by omega : d < parentRank),
      Option.map_some, Option.some.injEq, List.getD_eq_getElem?_getD,
      List.getElem?_eq_getElem hd1, List.getElem?_eq_getElem hd2, Option.getD_some] at hD
    exact hD
  | sliceView slices =>
    simp only [hEt] at hEk
    unfold evalEdgeMap at hEq; simp only [hEt] at hEq
    have hDrop := congrArg (dropSlicedCoords slices) hEq
    rw [dropSlicedCoords_evalEdgeMap_sliceView hEk.1 hEk.2.2.1 hEk.2.2.2 hEk.2.1 c₁,
        dropSlicedCoords_evalEdgeMap_sliceView hEk.1 hEk.2.2.1 hEk.2.2.2 hEk.2.1 c₂] at hDrop
    have hD := congrArg (fun l => l[d]?) hDrop
    simp only [List.getElem?_map, List.getElem?_range hd, Option.map_some, Option.some.injEq,
      List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hd1, List.getElem?_eq_getElem hd2, Option.getD_some] at hD
    exact hD
  | transposeView perm _ =>
    simp only [hEt] at hEk
    obtain ⟨_, hAllSome, _, _⟩ := isBijectivePerm_spec hEk.2
    obtain ⟨pd, hpdLt, hPermAt⟩ := hAllSome d hd
    have hFind := isBijectivePerm_find? hEk.2 hPermAt
    unfold evalEdgeMap at hEq; simp only [hEt] at hEq
    have hD := congrArg (fun l => l[pd]?) hEq
    simp only [List.getElem?_map, List.getElem?_range (by omega : pd < parentRank),
      Option.map_some, hFind, Option.some.injEq, List.getD_eq_getElem?_getD,
      List.getElem?_eq_getElem hd1, List.getElem?_eq_getElem hd2, Option.getD_some] at hD
    exact hD
  | shiftedMakeBuffer _ _ =>
    simp only [hEt] at hEk
    unfold evalEdgeMap at hEq; simp only [hEt] at hEq
    have hD := congrArg (fun l => l[d]?) hEq
    simp only [List.getElem?_map, List.getElem?_range (by omega : d < parentRank),
      Option.map_some, Option.some.injEq, List.getD_eq_getElem?_getD,
      List.getElem?_eq_getElem hd1, List.getElem?_eq_getElem hd2, Option.getD_some] at hD
    omega

/-- Semantic soundness of `mapChildBoxToParent`: if `c` lies in `evalPureBox childBox`, then
    `evalEdgeMap tr parentRank offVals sliceVals c` lies in `evalPureBox (mapChildBoxToParent tr childBox parentRank)`. -/
theorem mapChildBoxToParent_eval {fnEnv : PureExprEnv} {ρ : Env}
    {tr : AliasTransform} {childBox : BoxExpr} {parentRank : Nat}
    {eChild eMapped : List (Option Int × Option Int)}
    {offVals : List Int} {sliceVals : List (Option Int)}
    (hEvChild : evalPureBox fnEnv ρ childBox = .ok eChild)
    (hEvMap : evalPureBox fnEnv ρ (mapChildBoxToParent tr childBox parentRank) = .ok eMapped)
    (hOffM : tr.offsets.mapM (evalPureInt fnEnv ρ) = .ok offVals)
    (hSlM : tr.outputSlice.mapM (fun s? => match s? with
      | none => (Except.ok none : Except EvalError (Option Int))
      | some e => (evalPureInt fnEnv ρ e).map some) = .ok sliceVals)
    (hEk : match tr.emitKind with
      | .cropOnly _ => parentRank ≤ childBox.length
      | .sliceView sl => sl = tr.outputSlice ∧ sl.length ≤ parentRank ∧
        parentRank ≤ childBox.length + sl.countP Option.isSome
      | .transposeView perm _ => ∀ pd < parentRank, ∀ cd,
        (perm.zipIdx).find? (fun (p?, _) => p? == some pd) = some (some pd, cd) → cd < childBox.length
      | .shiftedMakeBuffer offs _ => offs = tr.offsets ∧ parentRank ≤ childBox.length ∧
        parentRank ≤ tr.offsets.length ∧
        ∀ off ∈ tr.offsets, isPureExpr off = true)
    {c : Coord} (hc : MathBuf.CoordInOptBox eChild c) :
    MathBuf.CoordInOptBox eMapped (evalEdgeMap tr parentRank offVals sliceVals c) := by
  obtain ⟨hCLen, hCMap⟩ := evalPureBox_getElem?_ok hEvChild
  obtain ⟨hMLen, hMMap⟩ := evalPureBox_getElem?_ok hEvMap
  have hGetChild : ∀ (ci : Nat), ci < childBox.length →
      ∀ oi, evalPureInterval fnEnv ρ (childBox.getD ci IntervalExpr.all) = .ok oi →
      OptIntervalContains oi (c.getD ci 0) := by
    intro ci hci oi hoi
    rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hci, Option.getD_some] at hoi
    obtain ⟨oi', hoi', hEv'⟩ := hCMap ci childBox[ci] (List.getElem?_eq_getElem hci)
    rw [hoi, Except.ok.injEq] at hEv'; subst oi'
    rcases oi with ⟨lo?, hi?⟩
    exact hc ci lo? hi? hoi'
  cases hEt : tr.emitKind with
  | cropOnly _ =>
    simp only [hEt] at hEk
    intro pd lo? hi? hpd
    have hpdLt : pd < parentRank := by
      have := (List.getElem?_eq_some_iff.mp hpd).1
      have hL : (mapChildBoxToParent tr childBox parentRank).length = parentRank := by
        unfold mapChildBoxToParent; rw [hEt]; simp [hEk]
      omega
    have hAt : (mapChildBoxToParent tr childBox parentRank)[pd]? = some childBox[pd] := by
      unfold mapChildBoxToParent; rw [hEt, List.getElem?_take_of_lt hpdLt, List.getElem?_eq_getElem (by omega)]
    obtain ⟨oi, hoi, hEv⟩ := hMMap pd childBox[pd] hAt
    rw [hpd, Option.some.injEq] at hoi; subst hoi
    have hCoordAt : (evalEdgeMap tr parentRank offVals sliceVals c).getD pd 0 = c.getD pd 0 := by
      unfold evalEdgeMap; simp [hEt, List.getD_eq_getElem?_getD, List.getElem?_range hpdLt]
    rw [hCoordAt]
    obtain ⟨oi', hoi', hEv'⟩ := hCMap pd childBox[pd] (List.getElem?_eq_getElem (by omega))
    rw [hEv, Except.ok.injEq] at hEv'; subst oi'
    exact hc pd lo? hi? hoi'
  | sliceView slices =>
    simp only [hEt] at hEk
    rcases hEk with ⟨rfl, hSlLe, hRankLe⟩
    obtain ⟨hSlLen, hSlAll⟩ := mapM_except_eq_ok_iff.mp hSlM
    -- Prove directly by induction on `n` over `mapChildBoxToParent.go` and `evalEdgeMap.ins`!
    suffices ∀ (n ci : Nat) (slE : List (Option Expr)) (slV : List (Option Int))
        (eG : List (Option Int × Option Int)),
        slE.length = slV.length →
        slE.length ≤ n →
        ci + n ≤ childBox.length + slE.countP Option.isSome →
        (∀ i e? v?, slE[i]? = some e? → slV[i]? = some v? →
          match e? with | none => v? = none | some e => ∃ v, evalPureInt fnEnv ρ e = Except.ok v ∧ v? = some v) →
        evalPureBox fnEnv ρ (mapChildBoxToParent.go childBox n slE ci) = .ok eG →
        MathBuf.CoordInOptBox eG (evalEdgeMap.ins c n slV ci) by
      unfold mapChildBoxToParent at hEvMap; simp only [hEt] at hEvMap
      unfold evalEdgeMap; simp only [hEt]
      refine this parentRank 0 tr.outputSlice sliceVals eMapped hSlLen hSlLe (by omega) ?_ hEvMap
      intro i e? v? he? hv?
      have hIt := hSlAll i e? v? he? hv?
      cases e? with
      | none => simp only [Except.ok.injEq] at hIt; exact hIt.symm
      | some e =>
        cases hEv : evalPureInt fnEnv ρ e with
        | error _ => simp [hEv, Except.map] at hIt
        | ok v => simp only [hEv, Except.map, Except.ok.injEq] at hIt; exact ⟨v, hEv, hIt.symm⟩
    intro n; induction n with
    | zero =>
      intro ci slE slV eG _ _ _ _ hEv
      change evalPureBox fnEnv ρ [] = Except.ok eG at hEv
      simp only [evalPureBox, List.mapM_nil, pure, Except.pure, Except.ok.injEq] at hEv
      subst eG; intro d _ _ hd; simp at hd
    | succ n' ih =>
      intro ci slE slV eG hLen hLe hSum hMatch hEv
      cases slE with
      | nil =>
        have hVNil : slV = [] := List.eq_nil_of_length_eq_zero (by simpa using hLen.symm)
        subst hVNil
        change evalPureBox fnEnv ρ (childBox.getD ci IntervalExpr.all :: mapChildBoxToParent.go childBox n' [] (ci + 1)) = Except.ok eG at hEv
        unfold evalPureBox at hEv
        simp only [List.mapM_cons, bind, Except.bind, pure, Except.pure] at hEv
        cases h0 : evalPureInterval fnEnv ρ (childBox.getD ci IntervalExpr.all) with
        | error _ => simp only [h0] at hEv; cases hEv
        | ok oi0 =>
          cases hR : (mapChildBoxToParent.go childBox n' [] (ci + 1)).mapM (evalPureInterval fnEnv ρ) with
          | error _ => simp only [h0, hR] at hEv; cases hEv
          | ok eR =>
            simp only [h0, hR, Except.ok.injEq] at hEv; subst eG
            simp only [List.countP_nil] at hSum
            have hTail := ih (ci + 1) [] [] eR rfl (Nat.zero_le _) (by simp; omega) (by simp) hR
            intro d lo? hi? hd
            cases d with
            | zero =>
              simp only [List.getElem?_cons_zero, Option.some.injEq] at hd; subst hd
              simpa [evalEdgeMap.ins, OptIntervalContains] using hGetChild ci (by omega) (lo?, hi?) h0
            | succ d' =>
              simp only [List.getElem?_cons_succ] at hd
              simpa [evalEdgeMap.ins] using hTail d' lo? hi? hd
      | cons e? eRest =>
        cases slV with
        | nil => simp at hLen
        | cons v? vRest =>
          have hM0 := hMatch 0 e? v? rfl rfl
          have hMRest : ∀ i a b, eRest[i]? = some a → vRest[i]? = some b →
              match a with | none => b = none | some e => ∃ v, evalPureInt fnEnv ρ e = Except.ok v ∧ b = some v :=
            fun i a b ha hb => hMatch (i + 1) a b (by simpa using ha) (by simpa using hb)
          cases e? with
          | none =>
            subst v?
            change evalPureBox fnEnv ρ (childBox.getD ci IntervalExpr.all :: mapChildBoxToParent.go childBox n' eRest (ci + 1)) = Except.ok eG at hEv
            unfold evalPureBox at hEv
            simp only [List.mapM_cons, bind, Except.bind, pure, Except.pure] at hEv
            cases h0 : evalPureInterval fnEnv ρ (childBox.getD ci IntervalExpr.all) with
            | error _ => simp only [h0] at hEv; cases hEv
            | ok oi0 =>
              cases hR : (mapChildBoxToParent.go childBox n' eRest (ci + 1)).mapM (evalPureInterval fnEnv ρ) with
              | error _ => simp only [h0, hR] at hEv; cases hEv
              | ok eR =>
                simp only [h0, hR, Except.ok.injEq] at hEv; subst eG
                simp only [List.countP_cons, Option.isSome_none, Bool.false_eq_true, ↓reduceIte, Nat.add_zero] at hSum
                have hCLe : eRest.countP Option.isSome ≤ n' :=
                  Nat.le_trans List.countP_le_length (by simp at hLe; omega)
                have hTail := ih (ci + 1) eRest vRest eR (by simpa using hLen) (by simp at hLe; omega) (by omega) hMRest hR
                intro d lo? hi? hd
                cases d with
                | zero =>
                  simp only [List.getElem?_cons_zero, Option.some.injEq] at hd; subst hd
                  simpa [evalEdgeMap.ins, OptIntervalContains] using hGetChild ci (by omega) (lo?, hi?) h0
                | succ d' =>
                  simp only [List.getElem?_cons_succ] at hd
                  simpa [evalEdgeMap.ins] using hTail d' lo? hi? hd
          | some se =>
            rcases hM0 with ⟨v, hvEv, rfl⟩
            change evalPureBox fnEnv ρ (IntervalExpr.point se :: mapChildBoxToParent.go childBox n' eRest ci) = Except.ok eG at hEv
            unfold evalPureBox at hEv
            simp only [List.mapM_cons, bind, Except.bind, pure, Except.pure] at hEv
            cases h0 : evalPureInterval fnEnv ρ (IntervalExpr.point se) with
            | error _ => simp [h0] at hEv
            | ok oi0 =>
              cases hR : (mapChildBoxToParent.go childBox n' eRest ci).mapM (evalPureInterval fnEnv ρ) with
              | error _ => simp [h0, hR] at hEv
              | ok eR =>
                simp only [h0, hR, Except.ok.injEq] at hEv; subst eG
                simp only [List.countP_cons, Option.isSome_some, ↓reduceIte] at hSum
                have hTail := ih ci eRest vRest eR (by simpa using hLen) (by simp at hLe; omega) (by omega) hMRest hR
                have hPtEq : oi0 = (some v, some v) := by
                  rcases oi0 with ⟨a, b⟩
                  rw [evalPureInterval_iff] at h0
                  simp only [IntervalExpr.point, OptEndpointEval] at h0
                  cases a with | none => simp at h0 | some va =>
                  cases b with | none => simp at h0 | some vb =>
                  simp only [hvEv, Except.ok.injEq] at h0
                  rcases h0 with ⟨rfl, rfl⟩; rfl
                subst hPtEq
                intro d lo? hi? hd
                cases d with
                | zero =>
                  simp only [List.getElem?_cons_zero, Option.some.injEq, Prod.mk.injEq] at hd
                  rcases hd with ⟨rfl, rfl⟩
                  simp [evalEdgeMap.ins]
                | succ d' =>
                  simp only [List.getElem?_cons_succ] at hd
                  simpa [evalEdgeMap.ins] using hTail d' lo? hi? hd
  | transposeView perm _ =>
    simp only [hEt] at hEk
    intro pd lo? hi? hpd
    have hpdLt : pd < parentRank := by
      have := (List.getElem?_eq_some_iff.mp hpd).1
      have hL : (mapChildBoxToParent tr childBox parentRank).length = parentRank := by
        unfold mapChildBoxToParent; rw [hEt]; simp
      omega
    have hAt : (mapChildBoxToParent tr childBox parentRank)[pd]? =
        some (match (perm.zipIdx).find? (fun (p?, _) => p? == some pd) with
              | some (_, cd) => childBox.getD cd IntervalExpr.all
              | none => IntervalExpr.point (.const 0)) := by
      unfold mapChildBoxToParent; rw [hEt, List.getElem?_map, List.getElem?_range hpdLt]; rfl
    obtain ⟨oi, hoi, hEv⟩ := hMMap pd _ hAt
    rw [hpd, Option.some.injEq] at hoi; subst hoi
    have hCoordAt : (evalEdgeMap tr parentRank offVals sliceVals c).getD pd 0 =
        match (perm.zipIdx).find? (fun (p?, _) => p? == some pd) with
        | some (_, cd) => c.getD cd 0
        | none => 0 := by
      unfold evalEdgeMap; simp [hEt, List.getD_eq_getElem?_getD, List.getElem?_range hpdLt]
    rw [hCoordAt]
    cases hF : (perm.zipIdx).find? (fun (p?, _) => p? == some pd) with
    | none =>
      simp only [hF] at hEv ⊢
      have hPt : (lo?, hi?) = (some 0, some 0) := by
        rw [evalPureInterval_iff] at hEv
        cases lo? with | none => simp [IntervalExpr.point, OptEndpointEval] at hEv | some a =>
        cases hi? with | none => simp [IntervalExpr.point, OptEndpointEval] at hEv | some b =>
        simp only [IntervalExpr.point, OptEndpointEval, evalPureInt_const, Except.ok.injEq] at hEv
        rcases hEv with ⟨rfl, rfl⟩; rfl
      rcases Prod.mk.inj hPt with ⟨rfl, rfl⟩
      simp
    | some pr =>
      rcases pr with ⟨p?, cd⟩
      have hBeq := List.find?_some hF; simp only [beq_iff_eq] at hBeq; subst p?
      simp only [hF] at hEv ⊢
      exact hGetChild cd (hEk pd hpdLt cd hF) (lo?, hi?) hEv
  | shiftedMakeBuffer offs _ =>
    simp only [hEt] at hEk
    rcases hEk with ⟨rfl, hRankLe, hOffLe, hOffPure⟩
    obtain ⟨hOffLen, hOffAll⟩ := mapM_except_eq_ok_iff.mp hOffM
    intro pd lo? hi? hpd
    have hpdLt : pd < parentRank := by
      have := (List.getElem?_eq_some_iff.mp hpd).1
      have hL : (mapChildBoxToParent tr childBox parentRank).length = parentRank := by
        unfold mapChildBoxToParent; rw [hEt]; simp
      omega
    have hAt : (mapChildBoxToParent tr childBox parentRank)[pd]? =
        some (shiftIntervalExpr (childBox.getD pd IntervalExpr.all) (tr.offsets.getD pd (.const 0))) := by
      unfold mapChildBoxToParent; rw [hEt, List.getElem?_map, List.getElem?_range hpdLt]; rfl
    obtain ⟨oi, hoi, hEv⟩ := hMMap pd _ hAt
    rw [hpd, Option.some.injEq] at hoi; subst hoi
    have hCoordAt : (evalEdgeMap tr parentRank offVals sliceVals c).getD pd 0 = c.getD pd 0 + offVals.getD pd 0 := by
      unfold evalEdgeMap; simp [hEt, List.getD_eq_getElem?_getD, List.getElem?_range hpdLt]
    rw [hCoordAt]
    have hpdC : pd < childBox.length := by omega
    have hpdO : pd < tr.offsets.length := by omega
    have hpdOV : pd < offVals.length := by omega
    obtain ⟨oiC, hoiC, hEvC⟩ := hCMap pd childBox[pd] (List.getElem?_eq_getElem hpdC)
    have hEvOff := hOffAll pd tr.offsets[pd] offVals[pd]
      (List.getElem?_eq_getElem hpdO) (List.getElem?_eq_getElem hpdOV)
    have hShift := shiftIntervalExpr_eval (fnEnv := fnEnv) (ρ := ρ)
      (iv := childBox[pd]) (off := tr.offsets[pd])
      hEvC hEvOff (hOffPure _ (List.getElem_mem hpdO))
    rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hpdC, Option.getD_some,
        List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hpdO, Option.getD_some] at hEv
    rw [hShift, Except.ok.injEq] at hEv
    rcases oiC with ⟨loC?, hiC?⟩
    have hcC : OptIntervalContains (loC?, hiC?) (c.getD pd 0) := hc pd loC? hiC? hoiC
    rcases Prod.mk.inj hEv with ⟨hLoEq, hHiEq⟩
    have hOV : offVals.getD pd 0 = offVals[pd] := by
      rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hpdOV, Option.getD_some]
    rw [← hLoEq, ← hHiEq, hOV]
    unfold OptIntervalContains at hcC
    constructor
    · intro l hl
      cases loC? with
      | none => simp at hl
      | some lc => simp only [Option.map_some, Option.some.injEq] at hl; subst hl; have := hcC.1 lc rfl; omega
    · intro u hu
      cases hiC? with
      | none => simp at hu
      | some uc => simp only [Option.map_some, Option.some.injEq] at hu; subst hu; have := hcC.2 uc rfl; omega

/-- For a `.sliceView slices` transform, `evalEdgeMap` equals `sliceVals[d]` at every sliced dimension `d`. -/
theorem evalEdgeMap_sliceView_matches_slice {tr : AliasTransform} {slices : List (Option Expr)}
    {parentRank : Nat} {offVals : List Int} {sliceVals : List (Option Int)}
    (hEt : tr.emitKind = .sliceView slices) (c : Coord) :
    ∀ (d : Nat) (v : Int), d < parentRank → sliceVals[d]? = some (some v) →
      (evalEdgeMap tr parentRank offVals sliceVals c).getD d 0 = v := by
  unfold evalEdgeMap; rw [hEt]
  suffices ∀ (n ci : Nat) (sv : List (Option Int)) (d : Nat) (v : Int),
      d < n → sv[d]? = some (some v) → (evalEdgeMap.ins c n sv ci).getD d 0 = v from
    this parentRank 0 sliceVals
  intro n; induction n with
  | zero => intro _ _ d _ hd; omega
  | succ n' ih =>
    intro ci sv d v hd hsv
    cases sv with
    | nil => simp at hsv
    | cons s0 sRest =>
      cases d with
      | zero =>
        simp only [List.getElem?_cons_zero, Option.some.injEq] at hsv; subst s0
        simp [evalEdgeMap.ins]
      | succ d' =>
        simp only [List.getElem?_cons_succ] at hsv
        cases s0 with
        | none => simpa [evalEdgeMap.ins] using ih (ci + 1) sRest d' v (by omega) hsv
        | some _ => simpa [evalEdgeMap.ins] using ih ci sRest d' v (by omega) hsv

/-- Soundness of `copyEdgesDisjoint`: if `copyEdgesDisjoint sinpI sinpJ dstRank = true`, then
    no coordinate `c` satisfies both `sinpI`'s (`outputSlice`, `outputCrop`) and `sinpJ`'s
    (`outputSlice`, `outputCrop`). -/
theorem copyEdgesDisjoint_sound {fnEnv : PureExprEnv} {ρ : Env}
    {sinpI sinpJ : SanitizedFuncInput} {dstRank : Nat}
    (hSafeI : BoxSafe (fun _ => True) sinpI.outputCrop)
    (hSafeJ : BoxSafe (fun _ => True) sinpJ.outputCrop)
    (hSlSafeI : ∀ s? ∈ sinpI.outputSlice, ∀ e, s? = some e → ExprSafe (fun _ => True) e)
    (hSlSafeJ : ∀ s? ∈ sinpJ.outputSlice, ∀ e, s? = some e → ExprSafe (fun _ => True) e)
    (hDisj : copyEdgesDisjoint sinpI sinpJ dstRank = true)
    {c : Coord}
    (hSlI : ∀ (d : Nat) (e : Expr), sinpI.outputSlice[d]? = some (some e) → evalPureInt fnEnv ρ e = .ok (c.getD d 0))
    (hSlJ : ∀ (d : Nat) (e : Expr), sinpJ.outputSlice[d]? = some (some e) → evalPureInt fnEnv ρ e = .ok (c.getD d 0))
    {eOCI eOCJ : List (Option Int × Option Int)}
    (hEvI : evalPureBox fnEnv ρ sinpI.outputCrop = .ok eOCI)
    (hEvJ : evalPureBox fnEnv ρ sinpJ.outputCrop = .ok eOCJ)
    (hInI : MathBuf.CoordInOptBox eOCI c)
    (hInJ : MathBuf.CoordInOptBox eOCJ c) : False := by
  unfold copyEdgesDisjoint at hDisj
  obtain ⟨d, _, hdOk⟩ := List.any_eq_true.mp hDisj
  simp only [Bool.or_eq_true] at hdOk
  rcases hdOk with hSlDisj | hCrDisj
  · cases h1 : sinpI.outputSlice[d]? with
    | none => simp [h1] at hSlDisj
    | some o1 =>
      cases o1 with
      | none => simp [h1] at hSlDisj
      | some e1 =>
        cases h2 : sinpJ.outputSlice[d]? with
        | none => simp [h1, h2] at hSlDisj
        | some o2 =>
          cases o2 with
          | none => simp [h1, h2] at hSlDisj
          | some e2 =>
            simp only [h1, h2] at hSlDisj
            have hS1 := hSlSafeI _ (List.mem_of_getElem? h1) e1 rfl
            have hS2 := hSlSafeJ _ (List.mem_of_getElem? h2) e2 rfl
            exact proveNe_sound hS1.1 hS2.1 hSlDisj (hSlI d e1 h1) (hSlJ d e2 h2) rfl
  · cases h1 : sinpI.outputCrop[d]? with
    | none => simp [h1] at hCrDisj
    | some iv1 =>
      cases h2 : sinpJ.outputCrop[d]? with
      | none => simp [h1, h2] at hCrDisj
      | some iv2 =>
        simp only [h1, h2] at hCrDisj
        obtain ⟨_, hMapI⟩ := evalPureBox_getElem?_ok hEvI
        obtain ⟨_, hMapJ⟩ := evalPureBox_getElem?_ok hEvJ
        obtain ⟨oi1, hoi1, hEv1⟩ := hMapI d iv1 h1
        obtain ⟨oi2, hoi2, hEv2⟩ := hMapJ d iv2 h2
        have hC1 : OptIntervalContains oi1 (c.getD d 0) := by rcases oi1 with ⟨a, b⟩; exact hInI d a b hoi1
        have hC2 : OptIntervalContains oi2 (c.getD d 0) := by rcases oi2 with ⟨a, b⟩; exact hInJ d a b hoi2
        exact proveIntervalDisjoint_sound (hSafeI iv1 (List.mem_of_getElem? h1))
          (hSafeJ iv2 (List.mem_of_getElem? h2)) hCrDisj hEv1 hEv2 (c.getD d 0) ⟨hC1, hC2⟩

end Slinky.Builder
