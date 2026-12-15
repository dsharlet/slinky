/-
Sound static arithmetic, substitution, empty-guard stripping, monotonicity, and affine
lower/upper bound provers (`isTotalArithExpr`, `substVar`, `stripEmptyGuardReq`,
`isMonoNonDec`, `affineLower`, `affineUpper`, `constExtentUpperBound`, `proveDisjoint`,
`findWarmupShift`) supporting Stage 3a (`SlideFold`) and subsequent optimization passes.
-/

module

public import Mathlib.Tactic.Ring
public import Slinky.Core.Var
public import Slinky.Core.Expr
public import Slinky.Core.Arithmetic
public import Slinky.Semantics.ExprEval
public import Slinky.Builder.Fresh
public import Slinky.Builder.Bounds
public import Slinky.Builder.Resolve
public import Slinky.Builder.Analyze

@[expose] public section

namespace Slinky.Builder

/-! ### Section 1: Total Arithmetic Expressions (`isTotalArithExpr`) & Substitution (`substVar`) -/

/-- Decidable check that `e` is built solely from total pure integer arithmetic operations
    (`.const`, `.var`, `.binOp`, `.not`, `.select`, `.intrinsic .abs [some _]`).
    Every `isTotalArithExpr` expression is pure, has no `.bufField`, and evaluates cleanly to
    an `.int` whenever every mentioned variable is bound to an `.int`. -/
def isTotalArithExpr : Expr → Bool
  | .const _ => true
  | .var _ => true
  | .binOp _ a b => isTotalArithExpr a && isTotalArithExpr b
  | .not a => isTotalArithExpr a
  | .select c t f => isTotalArithExpr c && isTotalArithExpr t && isTotalArithExpr f
  | .intrinsic .abs [some a] => isTotalArithExpr a
  | _ => false

def isTotalArithInterval (iv : IntervalExpr) : Bool :=
  match iv.min, iv.max with
  | some lo, some hi => isTotalArithExpr lo && isTotalArithExpr hi
  | _, _ => false

theorem isTotalArithExpr_isPure : ∀ {e : Expr}, isTotalArithExpr e = true → isPureExpr e = true
  | .const _, _ => rfl
  | .var _, _ => rfl
  | .binOp _ a b, h => by
    simp only [isTotalArithExpr, Bool.and_eq_true] at h
    simp [isPureExpr, isTotalArithExpr_isPure h.1, isTotalArithExpr_isPure h.2]
  | .not a, h => by
    simp only [isTotalArithExpr] at h
    simp [isPureExpr, isTotalArithExpr_isPure h]
  | .select c t f, h => by
    simp only [isTotalArithExpr, Bool.and_eq_true] at h
    simp [isPureExpr, isTotalArithExpr_isPure h.1.1, isTotalArithExpr_isPure h.1.2,
      isTotalArithExpr_isPure h.2]
  | .intrinsic .abs [some a], h => by
    simp only [isTotalArithExpr] at h
    simp [isPureExpr, isPureIntrinsic, isPureExprOptList, isTotalArithExpr_isPure h]
  | .bufField _ _, h | .constBuf _, h | .letE _ _, h | .call _ _, h
  | .intrinsic .abs [], h | .intrinsic .abs (none :: _), h
  | .intrinsic .abs (some _ :: _ :: _), h
  | .intrinsic .andThen _, h | .intrinsic .orElse _, h
  | .intrinsic .bufferAt _, h | .intrinsic .bufferSizeBytes _, h
  | .intrinsic .semaphoreInit _, h | .intrinsic .semaphoreSignal _, h
  | .intrinsic .semaphoreWait _, h | .intrinsic .waitFor _, h
  | .intrinsic .traceBegin _, h | .intrinsic .traceEnd _, h
  | .intrinsic .free _, h | .intrinsic .validateBuffer _, h => by
    simp [isTotalArithExpr] at h

theorem isTotalArithExpr_noBufField :
    ∀ {e : Expr}, isTotalArithExpr e = true → exprHasNoBufField e = true
  | .const _, _ => rfl
  | .var _, _ => rfl
  | .binOp _ a b, h => by
    simp only [isTotalArithExpr, Bool.and_eq_true] at h
    simp [exprHasNoBufField, isTotalArithExpr_noBufField h.1, isTotalArithExpr_noBufField h.2]
  | .not a, h => by
    simp only [isTotalArithExpr] at h
    simp [exprHasNoBufField, isTotalArithExpr_noBufField h]
  | .select c t f, h => by
    simp only [isTotalArithExpr, Bool.and_eq_true] at h
    simp [exprHasNoBufField, isTotalArithExpr_noBufField h.1.1, isTotalArithExpr_noBufField h.1.2,
      isTotalArithExpr_noBufField h.2]
  | .intrinsic .abs [some a], h => by
    simp only [isTotalArithExpr] at h
    simp [exprHasNoBufField, exprHasNoBufFieldOptList, isTotalArithExpr_noBufField h]
  | .bufField _ _, h | .constBuf _, h | .letE _ _, h | .call _ _, h
  | .intrinsic .abs [], h | .intrinsic .abs (none :: _), h
  | .intrinsic .abs (some _ :: _ :: _), h
  | .intrinsic .andThen _, h | .intrinsic .orElse _, h
  | .intrinsic .bufferAt _, h | .intrinsic .bufferSizeBytes _, h
  | .intrinsic .semaphoreInit _, h | .intrinsic .semaphoreSignal _, h
  | .intrinsic .semaphoreWait _, h | .intrinsic .waitFor _, h
  | .intrinsic .traceBegin _, h | .intrinsic .traceEnd _, h
  | .intrinsic .free _, h | .intrinsic .validateBuffer _, h => by
    simp [isTotalArithExpr] at h

/-- Helper: `evalExpr` state-preservation on pure expressions at `{}` (extracting `st' = {}`). -/
theorem evalExpr_pure_empty_state {fnEnv : PureExprEnv} {ρ : Env} {e : Expr} {rv : RuntimeVal}
    {st' : RuntimeState} (hp : isPureExpr e = true)
    (h : evalExpr fnEnv (fun _ => false) ρ {} e = .ok (rv, st')) : st' = {} := by
  have h1 := evalExpr_of_isPure fnEnv (fun _ => false) (fun _ => false) ρ {} {} e hp
  rw [h] at h1; simp [Except.map] at h1; exact h1

/-- Helper: `evalPureInt` of `.const k` is always `.ok k`. -/
theorem evalPureInt_const_ok (fnEnv : PureExprEnv) (ρ : Env) (k : Int) :
    evalPureInt fnEnv ρ (.const k) = .ok k := by
  simp [evalPureInt, evalPureExpr, evalExpr, Except.map, bind, Except.bind]

/-- Helper: `evalPureInt` of `.var v` when `ρ v = some (.int val)`. -/
theorem evalPureInt_var_ok {fnEnv : PureExprEnv} {ρ : Env} {v : Var} {val : Int}
    (hv : ρ v = some (.int val)) :
    evalPureInt fnEnv ρ (.var v) = .ok val := by
  simp [evalPureInt, evalPureExpr, evalExpr, hv, Except.map, bind, Except.bind]

/-- Unconditional totality of `evalPureInt` on `isTotalArithExpr` under an integer-bound env. -/
theorem evalPureInt_total_of_intEnv {fnEnv : PureExprEnv} {ρ : Env} :
    ∀ {e : Expr}, isTotalArithExpr e = true →
      (∀ v, exprMentionsVar v e = true → ∃ val : Int, ρ v = some (.int val)) →
      ∃ val : Int, evalPureInt fnEnv ρ e = .ok val
  | .const k, _, _ => ⟨k, evalPureInt_const_ok fnEnv ρ k⟩
  | .var sym, _, hEnv => by
    obtain ⟨val, hval⟩ := hEnv sym (by simp [exprMentionsVar])
    exact ⟨val, evalPureInt_var_ok hval⟩
  | .binOp op a b, hT, hEnv => by
    simp only [isTotalArithExpr, Bool.and_eq_true] at hT
    obtain ⟨va, hva⟩ := evalPureInt_total_of_intEnv (fnEnv := fnEnv) (ρ := ρ) hT.1
      (fun v hv => hEnv v (by simp [exprMentionsVar, hv]))
    obtain ⟨vb, hvb⟩ := evalPureInt_total_of_intEnv (fnEnv := fnEnv) (ρ := ρ) hT.2
      (fun v hv => hEnv v (by simp [exprMentionsVar, hv]))
    exact ⟨evalIntBinOp op va vb, evalPureInt_binOp (isTotalArithExpr_isPure hT.2) hva hvb⟩
  | .not a, hT, hEnv => by
    simp only [isTotalArithExpr] at hT
    obtain ⟨va, hva⟩ := evalPureInt_total_of_intEnv (fnEnv := fnEnv) (ρ := ρ) hT
      (fun v hv => hEnv v (by simp [exprMentionsVar, hv]))
    unfold evalPureInt evalPureExpr at hva ⊢
    cases hEa : evalExpr fnEnv (fun _ => false) ρ {} a with
    | error _ => simp [hEa, Except.map, bind, Except.bind] at hva
    | ok p =>
      rcases p with ⟨v, sta⟩
      cases v with
      | int n =>
        simp only [evalExpr, hEa, bind, Except.bind, Except.map, RuntimeVal.isTruthy]
        exact ⟨ofBool (!(n != 0)), rfl⟩
      | buf _ | ptr _ | task _ => simp [hEa, Except.map, bind, Except.bind] at hva
  | .select c t f, hT, hEnv => by
    simp only [isTotalArithExpr, Bool.and_eq_true] at hT
    obtain ⟨vc, hvc⟩ := evalPureInt_total_of_intEnv (fnEnv := fnEnv) (ρ := ρ) hT.1.1
      (fun v hv => hEnv v (by simp [exprMentionsVar, hv]))
    obtain ⟨vt, hvt⟩ := evalPureInt_total_of_intEnv (fnEnv := fnEnv) (ρ := ρ) hT.1.2
      (fun v hv => hEnv v (by simp [exprMentionsVar, hv]))
    obtain ⟨vf, hvf⟩ := evalPureInt_total_of_intEnv (fnEnv := fnEnv) (ρ := ρ) hT.2
      (fun v hv => hEnv v (by simp [exprMentionsVar, hv]))
    have hpc := isTotalArithExpr_isPure hT.1.1
    unfold evalPureInt evalPureExpr at hvc hvt hvf ⊢
    cases hEc : evalExpr fnEnv (fun _ => false) ρ {} c with
    | error _ => simp [hEc, Except.map, bind, Except.bind] at hvc
    | ok pc =>
      rcases pc with ⟨rc, stc⟩
      have hStC := evalExpr_pure_empty_state hpc hEc; subst stc
      simp only [evalExpr, hEc, bind, Except.bind]
      by_cases hTr : rc.isTruthy = true
      · simp only [hTr, ↓reduceIte]; exact ⟨vt, hvt⟩
      · simp only [hTr, Bool.false_eq_true, ↓reduceIte]; exact ⟨vf, hvf⟩
  | .intrinsic .abs [some a], hT, hEnv => by
    simp only [isTotalArithExpr] at hT
    obtain ⟨va, hva⟩ := evalPureInt_total_of_intEnv (fnEnv := fnEnv) (ρ := ρ) hT
      (fun v hv => hEnv v (by simp [exprMentionsVar, exprMentionsVarOptList, hv]))
    unfold evalPureInt evalPureExpr at hva ⊢
    cases hEa : evalExpr fnEnv (fun _ => false) ρ {} a with
    | error _ => simp [hEa, Except.map, bind, Except.bind] at hva
    | ok p =>
      rcases p with ⟨v, sta⟩
      cases v with
      | int n =>
        simp only [evalExpr, hEa, bind, Except.bind, Except.map]
        exact ⟨Int.ofNat n.natAbs, rfl⟩
      | buf _ | ptr _ | task _ => simp [hEa, Except.map, bind, Except.bind] at hva
  | .bufField _ _, hT, _ | .constBuf _, hT, _ | .letE _ _, hT, _ | .call _ _, hT, _
  | .intrinsic .abs [], hT, _ | .intrinsic .abs (none :: _), hT, _
  | .intrinsic .abs (some _ :: _ :: _), hT, _
  | .intrinsic .andThen _, hT, _ | .intrinsic .orElse _, hT, _
  | .intrinsic .bufferAt _, hT, _ | .intrinsic .bufferSizeBytes _, hT, _
  | .intrinsic .semaphoreInit _, hT, _ | .intrinsic .semaphoreSignal _, hT, _
  | .intrinsic .semaphoreWait _, hT, _ | .intrinsic .waitFor _, hT, _
  | .intrinsic .traceBegin _, hT, _ | .intrinsic .traceEnd _, hT, _
  | .intrinsic .free _, hT, _ | .intrinsic .validateBuffer _, hT, _ => by
    simp [isTotalArithExpr] at hT

/-- Substitute every occurrence of `.var v` with `repl` inside an arithmetic expression. -/
def substVar (v : Var) (repl : Expr) : Expr → Expr
  | .var sym => if sym == v then repl else .var sym
  | .const k => .const k
  | .binOp op a b => .binOp op (substVar v repl a) (substVar v repl b)
  | .not a => .not (substVar v repl a)
  | .select c t f => .select (substVar v repl c) (substVar v repl t) (substVar v repl f)
  | .intrinsic .abs [some a] => .intrinsic .abs [some (substVar v repl a)]
  | e => e

def substVarInterval (v : Var) (repl : Expr) (iv : IntervalExpr) : IntervalExpr :=
  ⟨iv.min.map (substVar v repl), iv.max.map (substVar v repl)⟩

theorem isTotalArithExpr_substVar {v : Var} {repl : Expr} (hRepl : isTotalArithExpr repl = true) :
    ∀ {e : Expr}, isTotalArithExpr e = true → isTotalArithExpr (substVar v repl e) = true
  | .const _, _ => rfl
  | .var sym, _ => by
    simp only [substVar]
    split <;> [exact hRepl; rfl]
  | .binOp _ a b, h => by
    simp only [isTotalArithExpr, Bool.and_eq_true] at h
    simp [substVar, isTotalArithExpr, isTotalArithExpr_substVar hRepl h.1, isTotalArithExpr_substVar hRepl h.2]
  | .not a, h => by
    simp only [isTotalArithExpr] at h
    simp [substVar, isTotalArithExpr, isTotalArithExpr_substVar hRepl h]
  | .select c t f, h => by
    simp only [isTotalArithExpr, Bool.and_eq_true] at h
    simp [substVar, isTotalArithExpr, isTotalArithExpr_substVar hRepl h.1.1,
      isTotalArithExpr_substVar hRepl h.1.2, isTotalArithExpr_substVar hRepl h.2]
  | .intrinsic .abs [some a], h => by
    simp only [isTotalArithExpr] at h
    simp [substVar, isTotalArithExpr, isTotalArithExpr_substVar hRepl h]
  | .bufField _ _, h | .constBuf _, h | .letE _ _, h | .call _ _, h
  | .intrinsic .abs [], h | .intrinsic .abs (none :: _), h
  | .intrinsic .abs (some _ :: _ :: _), h
  | .intrinsic .andThen _, h | .intrinsic .orElse _, h
  | .intrinsic .bufferAt _, h | .intrinsic .bufferSizeBytes _, h
  | .intrinsic .semaphoreInit _, h | .intrinsic .semaphoreSignal _, h
  | .intrinsic .semaphoreWait _, h | .intrinsic .waitFor _, h
  | .intrinsic .traceBegin _, h | .intrinsic .traceEnd _, h
  | .intrinsic .free _, h | .intrinsic .validateBuffer _, h => by
    simp [isTotalArithExpr] at h

theorem exprMentionsVar_substVar {v w : Var} {repl : Expr} :
    ∀ (e : Expr), isTotalArithExpr e = true →
      exprMentionsVar w (substVar v repl e) = true →
      (exprMentionsVar w e = true ∧ w ≠ v) ∨ (exprMentionsVar v e = true ∧ exprMentionsVar w repl = true)
  | .const _, _, hm => by simp [substVar, exprMentionsVar] at hm
  | .var sym, _, hm => by
    simp only [substVar] at hm
    by_cases hEq : sym = v
    · subst hEq; simp only [beq_self_eq_true, ↓reduceIte] at hm
      exact Or.inr ⟨by simp [exprMentionsVar], hm⟩
    · simp only [beq_false_of_ne hEq, Bool.false_eq_true, ↓reduceIte, exprMentionsVar, beq_iff_eq] at hm
      subst hm; exact Or.inl ⟨by simp [exprMentionsVar], hEq⟩
  | .binOp _ a b, hT, hm => by
    simp only [isTotalArithExpr, Bool.and_eq_true] at hT
    simp only [substVar, exprMentionsVar, Bool.or_eq_true] at hm
    rcases hm with ha | hb
    · rcases exprMentionsVar_substVar (v := v) (w := w) a hT.1 ha with ⟨h1, h2⟩ | ⟨h1, h2⟩
      · exact Or.inl ⟨by simp [exprMentionsVar, h1], h2⟩
      · exact Or.inr ⟨by simp [exprMentionsVar, h1], h2⟩
    · rcases exprMentionsVar_substVar (v := v) (w := w) b hT.2 hb with ⟨h1, h2⟩ | ⟨h1, h2⟩
      · exact Or.inl ⟨by simp [exprMentionsVar, h1], h2⟩
      · exact Or.inr ⟨by simp [exprMentionsVar, h1], h2⟩
  | .not a, hT, hm => by
    simp only [isTotalArithExpr] at hT
    simp only [substVar, exprMentionsVar] at hm
    exact exprMentionsVar_substVar (v := v) (w := w) a hT hm
  | .select c t f, hT, hm => by
    simp only [isTotalArithExpr, Bool.and_eq_true] at hT
    simp only [substVar, exprMentionsVar, Bool.or_eq_true] at hm
    rcases hm with (hc | ht) | hf
    · rcases exprMentionsVar_substVar (v := v) (w := w) c hT.1.1 hc with ⟨h1, h2⟩ | ⟨h1, h2⟩
      · exact Or.inl ⟨by simp [exprMentionsVar, h1], h2⟩
      · exact Or.inr ⟨by simp [exprMentionsVar, h1], h2⟩
    · rcases exprMentionsVar_substVar (v := v) (w := w) t hT.1.2 ht with ⟨h1, h2⟩ | ⟨h1, h2⟩
      · exact Or.inl ⟨by simp [exprMentionsVar, h1], h2⟩
      · exact Or.inr ⟨by simp [exprMentionsVar, h1], h2⟩
    · rcases exprMentionsVar_substVar (v := v) (w := w) f hT.2 hf with ⟨h1, h2⟩ | ⟨h1, h2⟩
      · exact Or.inl ⟨by simp [exprMentionsVar, h1], h2⟩
      · exact Or.inr ⟨by simp [exprMentionsVar, h1], h2⟩
  | .intrinsic .abs [some a], hT, hm => by
    simp only [isTotalArithExpr] at hT
    simp only [substVar, exprMentionsVar, exprMentionsVarOptList, Bool.or_false] at hm
    rcases exprMentionsVar_substVar (v := v) (w := w) a hT hm with ⟨h1, h2⟩ | ⟨h1, h2⟩
    · exact Or.inl ⟨by simp [exprMentionsVar, exprMentionsVarOptList, h1], h2⟩
    · exact Or.inr ⟨by simp [exprMentionsVar, exprMentionsVarOptList, h1], h2⟩
  | .bufField _ _, hT, _ | .constBuf _, hT, _ | .letE _ _, hT, _ | .call _ _, hT, _
  | .intrinsic .abs [], hT, _ | .intrinsic .abs (none :: _), hT, _
  | .intrinsic .abs (some _ :: _ :: _), hT, _
  | .intrinsic .andThen _, hT, _ | .intrinsic .orElse _, hT, _
  | .intrinsic .bufferAt _, hT, _ | .intrinsic .bufferSizeBytes _, hT, _
  | .intrinsic .semaphoreInit _, hT, _ | .intrinsic .semaphoreSignal _, hT, _
  | .intrinsic .semaphoreWait _, hT, _ | .intrinsic .waitFor _, hT, _
  | .intrinsic .traceBegin _, hT, _ | .intrinsic .traceEnd _, hT, _
  | .intrinsic .free _, hT, _ | .intrinsic .validateBuffer _, hT, _ => by
    simp [isTotalArithExpr] at hT

theorem substVar_of_not_mentions {v : Var} {repl : Expr} :
    ∀ {e : Expr}, isTotalArithExpr e = true → exprMentionsVar v e = false → substVar v repl e = e
  | .const _, _, _ => rfl
  | .var sym, _, hnm => by
    have hne : sym ≠ v := by
      intro h; subst h; simp [exprMentionsVar] at hnm
    simp [substVar, beq_false_of_ne hne]
  | .binOp _ a b, hT, hnm => by
    simp only [isTotalArithExpr, Bool.and_eq_true] at hT
    simp only [exprMentionsVar, Bool.or_eq_false_iff] at hnm
    simp [substVar, substVar_of_not_mentions hT.1 hnm.1, substVar_of_not_mentions hT.2 hnm.2]
  | .not a, hT, hnm => by
    simp only [isTotalArithExpr] at hT
    simp only [exprMentionsVar] at hnm
    simp [substVar, substVar_of_not_mentions hT hnm]
  | .select c t f, hT, hnm => by
    simp only [isTotalArithExpr, Bool.and_eq_true] at hT
    simp only [exprMentionsVar, Bool.or_eq_false_iff] at hnm
    simp [substVar, substVar_of_not_mentions hT.1.1 hnm.1.1,
      substVar_of_not_mentions hT.1.2 hnm.1.2, substVar_of_not_mentions hT.2 hnm.2]
  | .intrinsic .abs [some a], hT, hnm => by
    simp only [isTotalArithExpr] at hT
    simp only [exprMentionsVar, exprMentionsVarOptList, Bool.or_false] at hnm
    simp [substVar, substVar_of_not_mentions hT hnm]
  | .bufField _ _, hT, _ | .constBuf _, hT, _ | .letE _ _, hT, _ | .call _ _, hT, _
  | .intrinsic .abs [], hT, _ | .intrinsic .abs (none :: _), hT, _
  | .intrinsic .abs (some _ :: _ :: _), hT, _
  | .intrinsic .andThen _, hT, _ | .intrinsic .orElse _, hT, _
  | .intrinsic .bufferAt _, hT, _ | .intrinsic .bufferSizeBytes _, hT, _
  | .intrinsic .semaphoreInit _, hT, _ | .intrinsic .semaphoreSignal _, hT, _
  | .intrinsic .semaphoreWait _, hT, _ | .intrinsic .waitFor _, hT, _
  | .intrinsic .traceBegin _, hT, _ | .intrinsic .traceEnd _, hT, _
  | .intrinsic .free _, hT, _ | .intrinsic .validateBuffer _, hT, _ => by
    simp [isTotalArithExpr] at hT

/-- Exact substitution evaluation lemma for `isTotalArithExpr`:
    evaluating `substVar v repl e` in `ρ` gives the exact same result as evaluating `e` in
    `ρ.set v (.int val)` whenever `evalPureInt fnEnv ρ repl = .ok val`. -/
theorem evalPureExpr_substVar {fnEnv : PureExprEnv} {ρ : Env} {v : Var} {repl : Expr} {val : Int}
    (hReplT : isTotalArithExpr repl = true)
    (hReplEv : evalPureInt fnEnv ρ repl = .ok val) :
    ∀ {e : Expr}, isTotalArithExpr e = true →
      evalPureExpr fnEnv ρ (substVar v repl e) = evalPureExpr fnEnv (ρ.set v (.int val)) e
  | .const _, _ => by simp [substVar, evalPureExpr, evalExpr]
  | .var sym, _ => by
    simp only [substVar]
    by_cases hEq : sym = v
    · subst hEq
      simp only [beq_self_eq_true, ↓reduceIte]
      have hEvR : evalPureExpr fnEnv ρ repl = .ok (.int val) := by
        unfold evalPureInt at hReplEv
        cases h1 : evalPureExpr fnEnv ρ repl with
        | error _ => simp [h1, bind, Except.bind] at hReplEv
        | ok rv => cases rv with
          | int n => simp only [h1, bind, Except.bind, Except.ok.injEq] at hReplEv; simp [hReplEv]
          | buf _ | ptr _ | task _ => simp [h1, bind, Except.bind] at hReplEv
      rw [hEvR]
      simp [evalPureExpr, evalExpr, Env.set, Except.map]
    · simp [beq_false_of_ne hEq, evalPureExpr, evalExpr, Env.set_ne _ _ hEq]
  | .binOp op a b, hT => by
    simp only [isTotalArithExpr, Bool.and_eq_true] at hT
    have ihA := evalPureExpr_substVar (v := v) hReplT hReplEv hT.1
    have ihB := evalPureExpr_substVar (v := v) hReplT hReplEv hT.2
    have hpA1 := isTotalArithExpr_isPure (isTotalArithExpr_substVar (v := v) hReplT hT.1)
    have hpA2 := isTotalArithExpr_isPure hT.1
    have hpB1 := isTotalArithExpr_isPure (isTotalArithExpr_substVar (v := v) hReplT hT.2)
    have hpB2 := isTotalArithExpr_isPure hT.2
    unfold evalPureExpr at ihA ihB ⊢
    simp only [substVar, evalExpr, bind, Except.bind, Except.map]
    cases h1 : evalExpr fnEnv (fun _ => false) ρ {} (substVar v repl a) with
    | error err1 =>
      rw [h1] at ihA
      cases h2 : evalExpr fnEnv (fun _ => false) (ρ.set v (.int val)) {} a with
      | error err2 => rw [h2] at ihA; simp [Except.map] at ihA; simp [ihA]
      | ok p2 => rw [h2] at ihA; simp [Except.map] at ihA
    | ok p1 =>
      rcases p1 with ⟨va1, st1⟩
      have hst1 := evalExpr_pure_empty_state hpA1 h1; subst st1
      rw [h1] at ihA
      cases h2 : evalExpr fnEnv (fun _ => false) (ρ.set v (.int val)) {} a with
      | error _ => rw [h2] at ihA; simp [Except.map] at ihA
      | ok p2 =>
        rcases p2 with ⟨va2, st2⟩
        have hst2 := evalExpr_pure_empty_state hpA2 h2; subst st2
        rw [h2] at ihA; simp only [Except.map, Except.ok.injEq] at ihA; subst va2
        cases h3 : evalExpr fnEnv (fun _ => false) ρ {} (substVar v repl b) with
        | error err3 =>
          rw [h3] at ihB
          cases h4 : evalExpr fnEnv (fun _ => false) (ρ.set v (.int val)) {} b with
          | error err4 => rw [h4] at ihB; simp [Except.map] at ihB; simp [h3, h4, ihB]
          | ok p4 => rw [h4] at ihB; simp [Except.map] at ihB
        | ok p3 =>
          rcases p3 with ⟨vb1, st3⟩
          have hst3 := evalExpr_pure_empty_state hpB1 h3; subst st3
          rw [h3] at ihB
          cases h4 : evalExpr fnEnv (fun _ => false) (ρ.set v (.int val)) {} b with
          | error _ => rw [h4] at ihB; simp [Except.map] at ihB
          | ok p4 =>
            rcases p4 with ⟨vb2, st4⟩
            have hst4 := evalExpr_pure_empty_state hpB2 h4; subst st4
            rw [h4] at ihB; simp only [Except.map, Except.ok.injEq] at ihB; subst vb2
            simp only [h3, h4]
  | .not a, hT => by
    simp only [isTotalArithExpr] at hT
    have ihA := evalPureExpr_substVar (v := v) hReplT hReplEv hT
    unfold evalPureExpr at ihA ⊢
    simp only [substVar, evalExpr, bind, Except.bind, Except.map]
    cases h1 : evalExpr fnEnv (fun _ => false) ρ {} (substVar v repl a) with
    | error err1 =>
      rw [h1] at ihA
      cases h2 : evalExpr fnEnv (fun _ => false) (ρ.set v (.int val)) {} a with
      | error err2 => rw [h2] at ihA; simp [Except.map] at ihA; simp [ihA]
      | ok p2 => rw [h2] at ihA; simp [Except.map] at ihA
    | ok p1 =>
      rcases p1 with ⟨va1, st1⟩; rw [h1] at ihA
      cases h2 : evalExpr fnEnv (fun _ => false) (ρ.set v (.int val)) {} a with
      | error _ => rw [h2] at ihA; simp [Except.map] at ihA
      | ok p2 =>
        rcases p2 with ⟨va2, st2⟩; rw [h2] at ihA
        simp only [Except.map, Except.ok.injEq] at ihA; subst va2; rfl
  | .select c t f, hT => by
    simp only [isTotalArithExpr, Bool.and_eq_true] at hT
    have ihC := evalPureExpr_substVar (v := v) hReplT hReplEv hT.1.1
    have ihT := evalPureExpr_substVar (v := v) hReplT hReplEv hT.1.2
    have ihF := evalPureExpr_substVar (v := v) hReplT hReplEv hT.2
    have hpC1 := isTotalArithExpr_isPure (isTotalArithExpr_substVar (v := v) hReplT hT.1.1)
    have hpC2 := isTotalArithExpr_isPure hT.1.1
    unfold evalPureExpr at ihC ihT ihF ⊢
    simp only [substVar, evalExpr, bind, Except.bind]
    cases h1 : evalExpr fnEnv (fun _ => false) ρ {} (substVar v repl c) with
    | error err1 =>
      rw [h1] at ihC
      cases h2 : evalExpr fnEnv (fun _ => false) (ρ.set v (.int val)) {} c with
      | error err2 => rw [h2] at ihC; simp [Except.map] at ihC; simp [ihC]
      | ok p2 => rw [h2] at ihC; simp [Except.map] at ihC
    | ok p1 =>
      rcases p1 with ⟨vc1, st1⟩
      have hst1 := evalExpr_pure_empty_state hpC1 h1; subst st1
      rw [h1] at ihC
      cases h2 : evalExpr fnEnv (fun _ => false) (ρ.set v (.int val)) {} c with
      | error _ => rw [h2] at ihC; simp [Except.map] at ihC
      | ok p2 =>
        rcases p2 with ⟨vc2, st2⟩
        have hst2 := evalExpr_pure_empty_state hpC2 h2; subst st2
        rw [h2] at ihC; simp only [Except.map, Except.ok.injEq] at ihC; subst vc2
        by_cases hTr : vc1.isTruthy = true
        · simp only [hTr, ↓reduceIte]; exact ihT
        · simp only [hTr, Bool.false_eq_true, ↓reduceIte]; exact ihF
  | .intrinsic .abs [some a], hT => by
    simp only [isTotalArithExpr] at hT
    have ihA := evalPureExpr_substVar (v := v) hReplT hReplEv hT
    unfold evalPureExpr at ihA ⊢
    simp only [substVar, evalExpr, bind, Except.bind, Except.map]
    cases h1 : evalExpr fnEnv (fun _ => false) ρ {} (substVar v repl a) with
    | error err1 =>
      rw [h1] at ihA
      cases h2 : evalExpr fnEnv (fun _ => false) (ρ.set v (.int val)) {} a with
      | error err2 => rw [h2] at ihA; simp [Except.map] at ihA; simp [ihA]
      | ok p2 => rw [h2] at ihA; simp [Except.map] at ihA
    | ok p1 =>
      rcases p1 with ⟨va1, st1⟩; rw [h1] at ihA
      cases h2 : evalExpr fnEnv (fun _ => false) (ρ.set v (.int val)) {} a with
      | error _ => rw [h2] at ihA; simp [Except.map] at ihA
      | ok p2 =>
        rcases p2 with ⟨va2, st2⟩; rw [h2] at ihA
        simp only [Except.map, Except.ok.injEq] at ihA; subst va2
        cases va1 <;> rfl
  | .bufField _ _, hT | .constBuf _, hT | .letE _ _, hT | .call _ _, hT
  | .intrinsic .abs [], hT | .intrinsic .abs (none :: _), hT
  | .intrinsic .abs (some _ :: _ :: _), hT
  | .intrinsic .andThen _, hT | .intrinsic .orElse _, hT
  | .intrinsic .bufferAt _, hT | .intrinsic .bufferSizeBytes _, hT
  | .intrinsic .semaphoreInit _, hT | .intrinsic .semaphoreSignal _, hT
  | .intrinsic .semaphoreWait _, hT | .intrinsic .waitFor _, hT
  | .intrinsic .traceBegin _, hT | .intrinsic .traceEnd _, hT
  | .intrinsic .free _, hT | .intrinsic .validateBuffer _, hT => by
    simp [isTotalArithExpr] at hT

theorem evalPureInt_substVar {fnEnv : PureExprEnv} {ρ : Env} {v : Var} {repl : Expr} {val : Int}
    (hReplT : isTotalArithExpr repl = true) (hReplEv : evalPureInt fnEnv ρ repl = .ok val)
    {e : Expr} (hT : isTotalArithExpr e = true) :
    evalPureInt fnEnv ρ (substVar v repl e) = evalPureInt fnEnv (ρ.set v (.int val)) e := by
  unfold evalPureInt
  rw [evalPureExpr_substVar hReplT hReplEv hT]

/-! ### Section 2: Empty-Guard Stripping (`stripEmptyGuardReq`) -/

/-- Recognize `guardIntervalByEmpty` (`select c 1 lo / select c 0 hi`). -/
def matchGuardEmpty? (iv : IntervalExpr) : Option (Expr × Expr × Expr) :=
  match iv.min, iv.max with
  | some (.select c1 (.const 1) lo), some (.select c2 (.const 0) hi) =>
    if exprBeq c1 c2 then some (c1, lo, hi) else none
  | _, _ => none

/-- Recognize `emptyAwareIntervalUnion` (`select (ha < la) lb (select (hb < lb) la (min la lb)) / ...`). -/
def matchEmptyAwareUnion? (iv : IntervalExpr) : Option (Expr × Expr × Expr × Expr) :=
  match iv.min, iv.max with
  | some (.select aE1 lb (.select bE1 la (.binOp .min la' lb'))),
    some (.select aE2 hb (.select bE2 ha (.binOp .max ha' hb'))) =>
    if exprBeq aE1 aE2 && exprBeq bE1 bE2 &&
       exprBeq aE1 (.lt ha la) && exprBeq bE1 (.lt hb lb) &&
       exprBeq la la' && exprBeq lb lb' &&
       exprBeq ha ha' && exprBeq hb hb' then
      some (la, ha, lb, hb)
    else none
  | _, _ => none

/-- Single-step recognizer for `stripEmptyGuardReq`. -/
def stripEmptyGuardMatch (iv : IntervalExpr) :
    Option (Sum (Expr × Expr × Expr) (Expr × Expr × Expr × Expr)) :=
  match matchGuardEmpty? iv with
  | some g => some (.inl g)
  | none => (matchEmptyAwareUnion? iv).map Sum.inr

theorem matchGuardEmpty?_spec {iv : IntervalExpr} {c lo hi : Expr}
    (h : matchGuardEmpty? iv = some (c, lo, hi)) :
    iv = ⟨some (.select c (.const 1) lo), some (.select c (.const 0) hi)⟩ := by
  cases iv with
  | mk lo? hi? =>
    unfold matchGuardEmpty? at h
    dsimp only at h
    split at h
    · split at h
      · rename_i c1 lo1 c2 hi1 hBeq
        have hEq := exprBeq_eq_true_imp hBeq; subst hEq
        simp only [Option.some.injEq, Prod.mk.injEq] at h
        rcases h with ⟨rfl, rfl, rfl⟩; rfl
      · simp at h
    · simp at h

theorem matchEmptyAwareUnion?_spec {iv : IntervalExpr} {la ha lb hb : Expr}
    (h : matchEmptyAwareUnion? iv = some (la, ha, lb, hb)) :
    iv = emptyAwareIntervalUnion ⟨some la, some ha⟩ ⟨some lb, some hb⟩ := by
  cases iv with
  | mk lo? hi? =>
    unfold matchEmptyAwareUnion? at h
    dsimp only at h
    split at h
    · split at h
      · rename_i aE1 lb1 bE1 la1 la' lb' aE2 hb1 bE2 ha1 ha' hb' hBeqs
        simp only [Bool.and_eq_true] at hBeqs
        have h1 := exprBeq_eq_true_imp hBeqs.1.1.1.1.1.1.1
        have h2 := exprBeq_eq_true_imp hBeqs.1.1.1.1.1.1.2
        have h3 := exprBeq_eq_true_imp hBeqs.1.1.1.1.1.2
        have h4 := exprBeq_eq_true_imp hBeqs.1.1.1.1.2
        have h5 := exprBeq_eq_true_imp hBeqs.1.1.1.2
        have h6 := exprBeq_eq_true_imp hBeqs.1.1.2
        have h7 := exprBeq_eq_true_imp hBeqs.1.2
        have h8 := exprBeq_eq_true_imp hBeqs.2
        simp only [Option.some.injEq, Prod.mk.injEq] at h
        rcases h with ⟨rfl, rfl, rfl, rfl⟩
        subst h1; subst h2; subst h3; subst h4; subst h5; subst h6; subst h7; subst h8
        rfl
      · simp at h
    · simp at h

theorem stripEmptyGuardMatch_spec {iv : IntervalExpr} :
    (∀ c lo hi, stripEmptyGuardMatch iv = some (.inl (c, lo, hi)) →
      iv = ⟨some (.select c (.const 1) lo), some (.select c (.const 0) hi)⟩) ∧
    (∀ la ha lb hb, stripEmptyGuardMatch iv = some (.inr (la, ha, lb, hb)) →
      iv = emptyAwareIntervalUnion ⟨some la, some ha⟩ ⟨some lb, some hb⟩) := by
  unfold stripEmptyGuardMatch
  constructor
  · intro c lo hi h
    cases hg : matchGuardEmpty? iv with
    | some g =>
      rw [hg] at h; simp only [Option.some.injEq, Sum.inl.injEq] at h; subst g
      exact matchGuardEmpty?_spec hg
    | none =>
      rw [hg] at h
      cases hu : matchEmptyAwareUnion? iv <;> simp [hu] at h
  · intro la ha lb hb h
    cases hg : matchGuardEmpty? iv with
    | some g => rw [hg] at h; simp at h
    | none =>
      rw [hg] at h
      cases hu : matchEmptyAwareUnion? iv with
      | none => simp [hu] at h
      | some u =>
        rw [hu] at h; simp only [Option.map_some, Option.some.injEq, Sum.inr.injEq] at h; subst u
        exact matchEmptyAwareUnion?_spec hu

/-- Fuel-bounded recursive empty-guard stripper. -/
def stripEmptyGuardReqAux : Nat → IntervalExpr → IntervalExpr
  | 0, iv => iv
  | fuel + 1, iv =>
    match stripEmptyGuardMatch iv with
    | some (.inl (_, lo, hi)) => stripEmptyGuardReqAux fuel ⟨some lo, some hi⟩
    | some (.inr (la, ha, lb, hb)) =>
      IntervalExpr.union
        (stripEmptyGuardReqAux fuel ⟨some la, some ha⟩)
        (stripEmptyGuardReqAux fuel ⟨some lb, some hb⟩)
    | none => iv

/-- Strip top-level `guardIntervalByEmpty` and `emptyAwareIntervalUnion` wrappers from a
    loop-local demand interval `req` (fuel 16 handles arbitrarily deep multi-consumer unions). -/
def stripEmptyGuardReq (iv : IntervalExpr) : IntervalExpr :=
  stripEmptyGuardReqAux 16 iv

/-- Helper: extract `ExprSafe P` of subexpressions of `.select c t f`. -/
theorem exprSafe_select_parts {P : Var → Prop} {c t f : Expr} (h : ExprSafe P (.select c t f)) :
    ExprSafe P c ∧ ExprSafe P t ∧ ExprSafe P f := by
  have hp := h.1; have hnb := h.2.1
  simp only [isPureExpr, Bool.and_eq_true] at hp
  simp only [exprHasNoBufField, Bool.and_eq_true] at hnb
  exact ⟨⟨hp.1.1, hnb.1.1, fun v hv => h.2.2 v (by simp [exprMentionsVar, hv])⟩,
         ⟨hp.1.2, hnb.1.2, fun v hv => h.2.2 v (by simp [exprMentionsVar, hv])⟩,
         ⟨hp.2, hnb.2, fun v hv => h.2.2 v (by simp [exprMentionsVar, hv])⟩⟩

theorem isBoundedInterval_stripEmptyGuardReqAux :
    ∀ (fuel : Nat) (iv : IntervalExpr), isBoundedInterval iv = true →
      isBoundedInterval (stripEmptyGuardReqAux fuel iv) = true
  | 0, _, hb => hb
  | fuel + 1, iv, hb => by
    unfold stripEmptyGuardReqAux
    cases hm : stripEmptyGuardMatch iv with
    | none => exact hb
    | some s => cases s with
      | inl p =>
        rcases p with ⟨c, lo, hi⟩
        exact isBoundedInterval_stripEmptyGuardReqAux fuel ⟨some lo, some hi⟩ rfl
      | inr p =>
        rcases p with ⟨la, ha, lb, hb'⟩
        have h1 := isBoundedInterval_stripEmptyGuardReqAux fuel ⟨some la, some ha⟩ rfl
        have h2 := isBoundedInterval_stripEmptyGuardReqAux fuel ⟨some lb, some hb'⟩ rfl
        simp only [isBoundedInterval, Bool.and_eq_true, Option.isSome_iff_exists] at h1 h2
        rcases h1 with ⟨⟨x1, hx1⟩, ⟨y1, hy1⟩⟩
        rcases h2 with ⟨⟨x2, hx2⟩, ⟨y2, hy2⟩⟩
        simp [IntervalExpr.union, hx1, hy1, hx2, hy2, isBoundedInterval]

theorem isBoundedInterval_stripEmptyGuardReq (iv : IntervalExpr)
    (hb : isBoundedInterval iv = true) :
    isBoundedInterval (stripEmptyGuardReq iv) = true :=
  isBoundedInterval_stripEmptyGuardReqAux 16 iv hb

theorem intervalSafe_stripEmptyGuardReqAux {P : Var → Prop} :
    ∀ (fuel : Nat) (iv : IntervalExpr), IntervalSafe P iv →
      IntervalSafe P (stripEmptyGuardReqAux fuel iv)
  | 0, _, hs => hs
  | fuel + 1, iv, hs => by
    unfold stripEmptyGuardReqAux
    cases hm : stripEmptyGuardMatch iv with
    | none => exact hs
    | some s => cases s with
      | inl p =>
        rcases p with ⟨c, lo, hi⟩
        have hEq := stripEmptyGuardMatch_spec.1 c lo hi hm
        subst hEq
        have h1 := (exprSafe_select_parts (hs.1 _ rfl)).2.2
        have h2 := (exprSafe_select_parts (hs.2 _ rfl)).2.2
        exact intervalSafe_stripEmptyGuardReqAux fuel ⟨some lo, some hi⟩
          ⟨fun e he => by simp at he; subst he; exact h1,
           fun e he => by simp at he; subst he; exact h2⟩
      | inr p =>
        rcases p with ⟨la, ha, lb, hb⟩
        have hEq := stripEmptyGuardMatch_spec.2 la ha lb hb hm
        rw [hEq] at hs
        simp only [emptyAwareIntervalUnion] at hs
        have hp1 := exprSafe_select_parts (hs.1 _ rfl)
        have hp2 := exprSafe_select_parts (hs.2 _ rfl)
        have hp1f := exprSafe_select_parts hp1.2.2
        have hp2f := exprSafe_select_parts hp2.2.2
        have hsA : IntervalSafe P ⟨some la, some ha⟩ :=
          ⟨fun e he => by simp at he; subst he; exact hp1f.2.1,
           fun e he => by simp at he; subst he; exact hp2f.2.1⟩
        have hsB : IntervalSafe P ⟨some lb, some hb⟩ :=
          ⟨fun e he => by simp at he; subst he; exact hp1.2.1,
           fun e he => by simp at he; subst he; exact hp2.2.1⟩
        have hIA := intervalSafe_stripEmptyGuardReqAux fuel ⟨some la, some ha⟩ hsA
        have hIB := intervalSafe_stripEmptyGuardReqAux fuel ⟨some lb, some hb⟩ hsB
        have hBA := isBoundedInterval_stripEmptyGuardReqAux fuel ⟨some la, some ha⟩ rfl
        have hBB := isBoundedInterval_stripEmptyGuardReqAux fuel ⟨some lb, some hb⟩ rfl
        simp only [isBoundedInterval, Bool.and_eq_true, Option.isSome_iff_exists] at hBA hBB
        rcases hBA with ⟨⟨x1, hx1⟩, ⟨y1, hy1⟩⟩
        rcases hBB with ⟨⟨x2, hx2⟩, ⟨y2, hy2⟩⟩
        have hX1 := hIA.1 x1 hx1; have hY1 := hIA.2 y1 hy1
        have hX2 := hIB.1 x2 hx2; have hY2 := hIB.2 y2 hy2
        simp only [IntervalExpr.union, hx1, hy1, hx2, hy2]
        refine ⟨fun e he => ?_, fun e he => ?_⟩
        · simp only [Option.some.injEq] at he; subst he
          exact ⟨by simp [Expr.min, isPureExpr, hX1.1, hX2.1],
                 by simp [Expr.min, exprHasNoBufField, hX1.2.1, hX2.2.1],
                 fun v hv => by
                   simp only [Expr.min, exprMentionsVar, Bool.or_eq_true] at hv
                   rcases hv with hv1 | hv2
                   · exact hX1.2.2 v hv1
                   · exact hX2.2.2 v hv2⟩
        · simp only [Option.some.injEq] at he; subst he
          exact ⟨by simp [Expr.max, isPureExpr, hY1.1, hY2.1],
                 by simp [Expr.max, exprHasNoBufField, hY1.2.1, hY2.2.1],
                 fun v hv => by
                   simp only [Expr.max, exprMentionsVar, Bool.or_eq_true] at hv
                   rcases hv with hv1 | hv2
                   · exact hY1.2.2 v hv1
                   · exact hY2.2.2 v hv2⟩

theorem intervalSafe_stripEmptyGuardReq {P : Var → Prop} (iv : IntervalExpr)
    (hs : IntervalSafe P iv) :
    IntervalSafe P (stripEmptyGuardReq iv) :=
  intervalSafe_stripEmptyGuardReqAux 16 iv hs

/-- `stripEmptyGuardReqAux` is always a semantic superset of `iv` whenever both evaluate. -/
theorem stripEmptyGuardReqAux_superset {fnEnv : PureExprEnv} {ρ : Env} :
    ∀ (fuel : Nat) (iv : IntervalExpr), IntervalSafe (fun _ => True) iv →
      ∀ oi oi', evalPureInterval fnEnv ρ iv = .ok oi →
        evalPureInterval fnEnv ρ (stripEmptyGuardReqAux fuel iv) = .ok oi' →
        OptIntervalSubset oi oi'
  | 0, _, _, oi, oi', hEv1, hEv2 => by
    rw [stripEmptyGuardReqAux, hEv1, Except.ok.injEq] at hEv2; subst oi'; exact optIntervalSubset_refl _
  | fuel + 1, iv, hSafe, oi, oi', hEv1, hEv2 => by
    unfold stripEmptyGuardReqAux at hEv2
    cases hm : stripEmptyGuardMatch iv with
    | none =>
      simp only [hm] at hEv2
      rw [hEv1, Except.ok.injEq] at hEv2; subst oi'; exact optIntervalSubset_refl _
    | some s =>
      simp only [hm] at hEv2
      cases s with
      | inl p =>
        rcases p with ⟨c, lo, hi⟩
        have hEq := stripEmptyGuardMatch_spec.1 c lo hi hm
        subst hEq
        have hp1 := exprSafe_select_parts (hSafe.1 _ rfl)
        have hp2 := exprSafe_select_parts (hSafe.2 _ rfl)
        have hpC : isPureExpr c = true := hp1.1.1
        have hSafeIn : IntervalSafe (fun _ => True) ⟨some lo, some hi⟩ :=
          ⟨fun e he => by simp at he; subst he; exact hp1.2.2,
           fun e he => by simp at he; subst he; exact hp2.2.2⟩
        unfold evalPureInterval at hEv1
        cases hL : evalPureInt fnEnv ρ (.select c (.const 1) lo) with
        | error _ => simp [hL, Except.map, bind, Except.bind] at hEv1
        | ok vL =>
          cases hH : evalPureInt fnEnv ρ (.select c (.const 0) hi) with
          | error _ => simp [hL, hH, Except.map, bind, Except.bind] at hEv1
          | ok vH =>
            simp only [hL, hH, Except.map, bind, Except.bind, Except.ok.injEq] at hEv1; subst oi
            unfold evalPureInt evalPureExpr at hL hH
            cases hEc : evalExpr fnEnv (fun _ => false) ρ {} c with
            | error _ => simp [evalExpr, hEc, bind, Except.bind, Except.map] at hL
            | ok pc =>
              rcases pc with ⟨rc, stc⟩
              have hst := evalExpr_pure_empty_state hpC hEc; subst stc
              simp only [evalExpr, hEc, bind, Except.bind] at hL hH
              by_cases hTr : rc.isTruthy = true
              · simp only [hTr, ↓reduceIte, Except.map, Except.ok.injEq] at hL hH
                subst vL; subst vH
                exact Or.inl ⟨1, 0, rfl, rfl, by omega⟩
              · simp only [hTr, Bool.false_eq_true, ↓reduceIte] at hL hH
                have hEvIn : evalPureInterval fnEnv ρ ⟨some lo, some hi⟩ = .ok (some vL, some vH) := by
                  simp only [evalPureInterval, evalPureInt, evalPureExpr, Except.map, bind, Except.bind] at hL hH ⊢
                  rw [hL, hH]
                exact stripEmptyGuardReqAux_superset fuel ⟨some lo, some hi⟩ hSafeIn _ _ hEvIn hEv2
      | inr p =>
        rcases p with ⟨la, ha, lb, hb⟩
        have hEq := stripEmptyGuardMatch_spec.2 la ha lb hb hm
        subst hEq
        simp only [emptyAwareIntervalUnion] at hSafe hEv1
        have hp1 := exprSafe_select_parts (hSafe.1 _ rfl)
        have hp2 := exprSafe_select_parts (hSafe.2 _ rfl)
        have hp1f := exprSafe_select_parts hp1.2.2
        have hp2f := exprSafe_select_parts hp2.2.2
        have hSafeA : IntervalSafe (fun _ => True) ⟨some la, some ha⟩ :=
          ⟨fun e he => by simp at he; subst he; exact hp1f.2.1,
           fun e he => by simp at he; subst he; exact hp2f.2.1⟩
        have hSafeB : IntervalSafe (fun _ => True) ⟨some lb, some hb⟩ :=
          ⟨fun e he => by simp at he; subst he; exact hp1.2.1,
           fun e he => by simp at he; subst he; exact hp2.2.1⟩
        have hBA := isBoundedInterval_stripEmptyGuardReqAux fuel ⟨some la, some ha⟩ rfl
        have hBB := isBoundedInterval_stripEmptyGuardReqAux fuel ⟨some lb, some hb⟩ rfl
        simp only [isBoundedInterval, Bool.and_eq_true, Option.isSome_iff_exists] at hBA hBB
        rcases hBA with ⟨⟨x1, hx1⟩, ⟨y1, hy1⟩⟩
        rcases hBB with ⟨⟨x2, hx2⟩, ⟨y2, hy2⟩⟩
        have hSafeSA := intervalSafe_stripEmptyGuardReqAux fuel ⟨some la, some ha⟩ hSafeA
        have hSafeSB := intervalSafe_stripEmptyGuardReqAux fuel ⟨some lb, some hb⟩ hSafeB
        have hEv2' := hEv2
        simp only [IntervalExpr.union, hx1, hy1, hx2, hy2, evalPureInterval, bind, Except.bind, Except.map] at hEv2'
        cases hMin : evalPureInt fnEnv ρ (.min x1 x2) with
        | error _ => simp [hMin] at hEv2'
        | ok vMin =>
          cases hMax : evalPureInt fnEnv ρ (.max y1 y2) with
          | error _ => simp [hMin, hMax] at hEv2'
          | ok vMax =>
            simp only [hMin, hMax, Except.ok.injEq] at hEv2'; subst oi'
            have hUnpackMinMax : ∀ (op : BinOp) (e1 e2 : Expr) (res : Int),
                (op = .min ∨ op = .max) → isPureExpr e1 = true → isPureExpr e2 = true →
                evalPureInt fnEnv ρ (.binOp op e1 e2) = .ok res →
                ∃ v1 v2 : Int, evalPureInt fnEnv ρ e1 = .ok v1 ∧ evalPureInt fnEnv ρ e2 = .ok v2 ∧
                  res = evalIntBinOp op v1 v2 := by
              intro op e1 e2 res hOpK hpE1 hpE2 hB
              unfold evalPureInt evalPureExpr at hB ⊢
              simp only [evalExpr, bind, Except.bind, Except.map] at hB
              cases hE1 : evalExpr fnEnv (fun _ => false) ρ {} e1 with
              | error _ => simp [hE1] at hB
              | ok p1 =>
                rcases p1 with ⟨r1, s1⟩
                have hs1 := evalExpr_pure_empty_state hpE1 hE1; subst s1
                simp only [hE1] at hB
                cases hE2 : evalExpr fnEnv (fun _ => false) ρ {} e2 with
                | error _ => simp [hE2] at hB
                | ok p2 =>
                  rcases p2 with ⟨r2, s2⟩
                  have hs2 := evalExpr_pure_empty_state hpE2 hE2; subst s2
                  simp only [hE2] at hB
                  rcases hOpK with rfl | rfl <;> (cases r1 <;> cases r2 <;> simp [evalBinOp] at hB)
                  · exact ⟨_, _, by simp [Except.map, bind, Except.bind], by simp [Except.map, bind, Except.bind], hB.symm⟩
                  · exact ⟨_, _, by simp [Except.map, bind, Except.bind], by simp [Except.map, bind, Except.bind], hB.symm⟩
            obtain ⟨vx1, vx2, hvx1, hvx2, hvMinEq⟩ := hUnpackMinMax .min x1 x2 vMin (Or.inl rfl) (hSafeSA.1 x1 hx1).1 (hSafeSB.1 x2 hx2).1 hMin
            obtain ⟨vy1, vy2, hvy1, hvy2, hvMaxEq⟩ := hUnpackMinMax .max y1 y2 vMax (Or.inr rfl) (hSafeSA.2 y1 hy1).1 (hSafeSB.2 y2 hy2).1 hMax
            have hEvSA : evalPureInterval fnEnv ρ (stripEmptyGuardReqAux fuel ⟨some la, some ha⟩) = .ok (some vx1, some vy1) := by
              simp [evalPureInterval, hx1, hy1, hvx1, hvy1, Except.map, bind, Except.bind]
            have hEvSB : evalPureInterval fnEnv ρ (stripEmptyGuardReqAux fuel ⟨some lb, some hb⟩) = .ok (some vx2, some vy2) := by
              simp [evalPureInterval, hx2, hy2, hvx2, hvy2, Except.map, bind, Except.bind]
            have hpAE : isPureExpr (.lt ha la) = true := hp1.1.1
            have hpBE : isPureExpr (.lt hb lb) = true := hp1f.1.1
            unfold evalPureInterval at hEv1
            cases hL1 : evalPureInt fnEnv ρ (.select (.lt ha la) lb (.select (.lt hb lb) la (.min la lb))) with
            | error _ => simp [hL1, Except.map, bind, Except.bind] at hEv1
            | ok vL1 =>
              cases hH1 : evalPureInt fnEnv ρ (.select (.lt ha la) hb (.select (.lt hb lb) ha (.max ha hb))) with
              | error _ => simp [hL1, hH1, Except.map, bind, Except.bind] at hEv1
              | ok vH1 =>
                simp only [hL1, hH1, Except.map, bind, Except.bind, Except.ok.injEq] at hEv1; subst oi
                unfold evalPureInt evalPureExpr at hL1 hH1
                cases hEaE : evalExpr fnEnv (fun _ => false) ρ {} (.lt ha la) with
                | error _ => simp [evalExpr, hEaE, bind, Except.bind, Except.map] at hL1
                | ok paE =>
                  rcases paE with ⟨raE, saE⟩
                  have hsaE := evalExpr_pure_empty_state hpAE hEaE; subst saE
                  simp only [evalExpr, hEaE, bind, Except.bind] at hL1 hH1
                  by_cases hTrA : raE.isTruthy = true
                  · simp only [hTrA, ↓reduceIte] at hL1 hH1
                    have hEvB : evalPureInterval fnEnv ρ ⟨some lb, some hb⟩ = .ok (some vL1, some vH1) := by
                      simp only [evalPureInterval, evalPureInt, evalPureExpr, Except.map, bind, Except.bind] at hL1 hH1 ⊢
                      rw [hL1, hH1]
                    rcases stripEmptyGuardReqAux_superset fuel ⟨some lb, some hb⟩ hSafeB _ _ hEvB hEvSB with hEmp | ⟨hSubL, hSubH⟩
                    · exact Or.inl hEmp
                    · obtain ⟨_, h1, hLe1⟩ := hSubL vx2 rfl; simp at h1; subst h1
                      obtain ⟨_, h2, hLe2⟩ := hSubH vy2 rfl; simp at h2; subst h2
                      exact Or.inr ⟨fun lo hlo => by simp at hlo; subst lo; exact ⟨vL1, rfl, by rw [hvMinEq]; simp [evalIntBinOp]; omega⟩,
                                    fun hi hhi => by simp at hhi; subst hi; exact ⟨vH1, rfl, by rw [hvMaxEq]; simp [evalIntBinOp]; omega⟩⟩
                  · simp only [hTrA, Bool.false_eq_true, ↓reduceIte] at hL1 hH1
                    cases hEbE : evalExpr fnEnv (fun _ => false) ρ {} (.lt hb lb) with
                    | error _ => simp [hEbE, Except.map] at hL1
                    | ok pbE =>
                      rcases pbE with ⟨rbE, sbE⟩
                      have hsbE := evalExpr_pure_empty_state hpBE hEbE; subst sbE
                      simp only [hEbE] at hL1 hH1
                      by_cases hTrB : rbE.isTruthy = true
                      · simp only [hTrB, ↓reduceIte] at hL1 hH1
                        have hEvA : evalPureInterval fnEnv ρ ⟨some la, some ha⟩ = .ok (some vL1, some vH1) := by
                          simp only [evalPureInterval, evalPureInt, evalPureExpr, Except.map, bind, Except.bind] at hL1 hH1 ⊢
                          rw [hL1, hH1]
                        rcases stripEmptyGuardReqAux_superset fuel ⟨some la, some ha⟩ hSafeA _ _ hEvA hEvSA with hEmp | ⟨hSubL, hSubH⟩
                        · exact Or.inl hEmp
                        · obtain ⟨_, h1, hLe1⟩ := hSubL vx1 rfl; simp at h1; subst h1
                          obtain ⟨_, h2, hLe2⟩ := hSubH vy1 rfl; simp at h2; subst h2
                          exact Or.inr ⟨fun lo hlo => by simp at hlo; subst lo; exact ⟨vL1, rfl, by rw [hvMinEq]; simp [evalIntBinOp]; omega⟩,
                                        fun hi hhi => by simp at hhi; subst hi; exact ⟨vH1, rfl, by rw [hvMaxEq]; simp [evalIntBinOp]; omega⟩⟩
                      · simp only [hTrB, Bool.false_eq_true, ↓reduceIte] at hL1 hH1
                        have hL1' : evalPureInt fnEnv ρ (.binOp .min la lb) = .ok vL1 := by
                          simp only [evalPureInt, evalPureExpr, bind, Except.bind] at hL1 ⊢; exact hL1
                        have hH1' : evalPureInt fnEnv ρ (.binOp .max ha hb) = .ok vH1 := by
                          simp only [evalPureInt, evalPureExpr, bind, Except.bind] at hH1 ⊢; exact hH1
                        obtain ⟨vla, vlb, hvla, hvlb, hL1Eq⟩ := hUnpackMinMax .min la lb vL1 (Or.inl rfl) (hSafeA.1 la rfl).1 (hSafeB.1 lb rfl).1 hL1'
                        obtain ⟨vha, vhb, hvha, hvhb, hH1Eq⟩ := hUnpackMinMax .max ha hb vH1 (Or.inr rfl) (hSafeA.2 ha rfl).1 (hSafeB.2 hb rfl).1 hH1'
                        have hEvA : evalPureInterval fnEnv ρ ⟨some la, some ha⟩ = .ok (some vla, some vha) := by
                          simp [evalPureInterval, hvla, hvha, Except.map, bind, Except.bind]
                        have hEvB : evalPureInterval fnEnv ρ ⟨some lb, some hb⟩ = .ok (some vlb, some vhb) := by
                          simp [evalPureInterval, hvlb, hvhb, Except.map, bind, Except.bind]
                        have hLtA := evalPureInt_binOp (op := .lt) (hSafeA.1 la rfl).1 hvha hvla
                        have hLtB := evalPureInt_binOp (op := .lt) (hSafeB.1 lb rfl).1 hvhb hvlb
                        have hRaEq : raE = .int (ofBool (decide (vha < vla))) := by
                          unfold evalPureInt evalPureExpr at hLtA
                          simp only [Expr.lt] at hEaE
                          rw [hEaE] at hLtA
                          cases raE with
                          | int n =>
                            simp only [Except.map, bind, Except.bind, Except.ok.injEq] at hLtA
                            simpa [evalIntBinOp] using hLtA
                          | buf _ | ptr _ | task _ => simp [Except.map, bind, Except.bind] at hLtA
                        have hRbEq : rbE = .int (ofBool (decide (vhb < vlb))) := by
                          unfold evalPureInt evalPureExpr at hLtB
                          simp only [Expr.lt] at hEbE
                          rw [hEbE] at hLtB
                          cases rbE with
                          | int n =>
                            simp only [Except.map, bind, Except.bind, Except.ok.injEq] at hLtB
                            simpa [evalIntBinOp] using hLtB
                          | buf _ | ptr _ | task _ => simp [Except.map, bind, Except.bind] at hLtB
                        have hANe : vla ≤ vha := by
                          rw [hRaEq] at hTrA; simp [RuntimeVal.isTruthy, ofBool] at hTrA; omega
                        have hBNe : vlb ≤ vhb := by
                          rw [hRbEq] at hTrB; simp [RuntimeVal.isTruthy, ofBool] at hTrB; omega
                        rcases stripEmptyGuardReqAux_superset fuel ⟨some la, some ha⟩ hSafeA _ _ hEvA hEvSA with ⟨lo', hi', h1, h2, hlt⟩ | ⟨hAL, hAH⟩
                        · simp at h1 h2; omega
                        · rcases stripEmptyGuardReqAux_superset fuel ⟨some lb, some hb⟩ hSafeB _ _ hEvB hEvSB with ⟨lo', hi', h1, h2, hlt⟩ | ⟨hBL, hBH⟩
                          · simp at h1 h2; omega
                          · obtain ⟨_, h1, hLeA1⟩ := hAL vx1 rfl; simp at h1; subst h1
                            obtain ⟨_, h2, hLeA2⟩ := hAH vy1 rfl; simp at h2; subst h2
                            obtain ⟨_, h3, hLeB1⟩ := hBL vx2 rfl; simp at h3; subst h3
                            obtain ⟨_, h4, hLeB2⟩ := hBH vy2 rfl; simp at h4; subst h4
                            exact Or.inr ⟨fun lo hlo => by simp at hlo; subst lo; exact ⟨vL1, rfl, by rw [hvMinEq, hL1Eq]; simp [evalIntBinOp]; omega⟩,
                                          fun hi hhi => by simp at hhi; subst hi; exact ⟨vH1, rfl, by rw [hvMaxEq, hH1Eq]; simp [evalIntBinOp]; omega⟩⟩

theorem stripEmptyGuardReq_superset {fnEnv : PureExprEnv} {ρ : Env}
    (iv : IntervalExpr) (hSafe : IntervalSafe (fun _ => True) iv)
    {oi oi' : Option Int × Option Int}
    (hEv1 : evalPureInterval fnEnv ρ iv = .ok oi)
    (hEv2 : evalPureInterval fnEnv ρ (stripEmptyGuardReq iv) = .ok oi') :
    OptIntervalSubset oi oi' :=
  stripEmptyGuardReqAux_superset 16 iv hSafe oi oi' hEv1 hEv2

/-! ### Section 3: Monotonicity Analyzer (`isMonoNonDec` / `isMonoNonInc`) -/

mutual

/-- Sound static check that `e` is monotonically non-decreasing in `lv`. -/
def isMonoNonDec (lv : Var) : Expr → Bool
  | .const _ => true
  | .var _ => true
  | .binOp .add a b => isMonoNonDec lv a && isMonoNonDec lv b
  | .binOp .sub a b => isMonoNonDec lv a && isMonoNonInc lv b
  | .binOp .min a b => isMonoNonDec lv a && isMonoNonDec lv b
  | .binOp .max a b => isMonoNonDec lv a && isMonoNonDec lv b
  | .binOp .mul a (.const c) => if c ≥ 0 then isMonoNonDec lv a else isMonoNonInc lv a
  | .binOp .mul (.const c) a => if c ≥ 0 then isMonoNonDec lv a else isMonoNonInc lv a
  | .binOp .div a (.const c) => (c > 0 && isMonoNonDec lv a) || !exprMentionsVar lv (.binOp .div a (.const c))
  | e => !exprMentionsVar lv e

/-- Sound static check that `e` is monotonically non-increasing in `lv`. -/
def isMonoNonInc (lv : Var) : Expr → Bool
  | .const _ => true
  | .var sym => sym != lv
  | .binOp .add a b => isMonoNonInc lv a && isMonoNonInc lv b
  | .binOp .sub a b => isMonoNonInc lv a && isMonoNonDec lv b
  | .binOp .min a b => isMonoNonInc lv a && isMonoNonInc lv b
  | .binOp .max a b => isMonoNonInc lv a && isMonoNonInc lv b
  | .binOp .mul a (.const c) => if c ≥ 0 then isMonoNonInc lv a else isMonoNonDec lv a
  | .binOp .mul (.const c) a => if c ≥ 0 then isMonoNonInc lv a else isMonoNonDec lv a
  | .binOp .div a (.const c) => (c > 0 && isMonoNonInc lv a) || !exprMentionsVar lv (.binOp .div a (.const c))
  | e => !exprMentionsVar lv e

end

/-- Unpack `evalPureInt fnEnv ρ (.binOp op a b) = .ok res` for `isTotalArithExpr` operands
    evaluated in an integer-bound environment. -/
theorem evalPureInt_binOp_unpack {fnEnv : PureExprEnv} {ρ : Env} {op : BinOp} {a b : Expr} {res : Int}
    (haT : isTotalArithExpr a = true) (hbT : isTotalArithExpr b = true)
    (hEnvA : ∀ v, exprMentionsVar v a = true → ∃ val : Int, ρ v = some (.int val))
    (hEnvB : ∀ v, exprMentionsVar v b = true → ∃ val : Int, ρ v = some (.int val))
    (hEv : evalPureInt fnEnv ρ (.binOp op a b) = .ok res) :
    ∃ va vb : Int, evalPureInt fnEnv ρ a = .ok va ∧ evalPureInt fnEnv ρ b = .ok vb ∧
      res = evalIntBinOp op va vb := by
  obtain ⟨va, hva⟩ := evalPureInt_total_of_intEnv (fnEnv := fnEnv) (ρ := ρ) haT hEnvA
  obtain ⟨vb, hvb⟩ := evalPureInt_total_of_intEnv (fnEnv := fnEnv) (ρ := ρ) hbT hEnvB
  have hEq := evalPureInt_binOp (op := op) (isTotalArithExpr_isPure hbT) hva hvb
  rw [hEq, Except.ok.injEq] at hEv
  exact ⟨va, vb, hva, hvb, hEv.symm⟩

/-- Soundness of `isMonoNonDec` and `isMonoNonInc`:
    if `e` is `isTotalArithExpr` and every variable mentioned in `e` other than `lv` is bound to
    an `.int` in `ρ`, then `x₁ ≤ x₂` implies `v₁ ≤ v₂` (for `NonDec`) or `v₂ ≤ v₁` (for `NonInc`). -/
theorem evalPureInt_isMono {fnEnv : PureExprEnv} {ρ : Env} {lv : Var} {x₁ x₂ : Int}
    (hx : x₁ ≤ x₂) :
    ∀ (e : Expr), isTotalArithExpr e = true →
      (∀ v, exprMentionsVar v e = true → v ≠ lv → ∃ val : Int, ρ v = some (.int val)) →
      ∀ v₁ v₂ : Int,
        evalPureInt fnEnv (ρ.set lv (.int x₁)) e = .ok v₁ →
        evalPureInt fnEnv (ρ.set lv (.int x₂)) e = .ok v₂ →
        (isMonoNonDec lv e = true → v₁ ≤ v₂) ∧ (isMonoNonInc lv e = true → v₂ ≤ v₁)
  | .const k, _, _, v₁, v₂, h1, h2 => by
    rw [evalPureInt_const_ok, Except.ok.injEq] at h1 h2; omega
  | .var sym, _, _, v₁, v₂, h1, h2 => by
    by_cases hEq : sym = lv
    · subst hEq
      rw [evalPureInt_var_ok (val := x₁) (by simp [Env.set]), Except.ok.injEq] at h1
      rw [evalPureInt_var_ok (val := x₂) (by simp [Env.set]), Except.ok.injEq] at h2
      subst v₁; subst v₂
      exact ⟨fun _ => hx, fun hInc => by simp [isMonoNonInc] at hInc⟩
    · have hnm : exprMentionsVar lv (.var sym) = false := by simp [exprMentionsVar, beq_false_of_ne (Ne.symm hEq)]
      rw [evalPureInt_set_nonmention _ _ _ hnm] at h1 h2
      rw [h1, Except.ok.injEq] at h2; omega
  | .binOp op a b, hT, hEnv, v₁, v₂, h1, h2 => by
    simp only [isTotalArithExpr, Bool.and_eq_true] at hT
    have hEnv1 : ∀ e', (∀ v, exprMentionsVar v e' = true → exprMentionsVar v (.binOp op a b) = true) →
        ∀ x : Int, ∀ v, exprMentionsVar v e' = true → ∃ val : Int, (ρ.set lv (.int x)) v = some (.int val) := by
      intro e' hSub x v hv
      by_cases hvl : v = lv
      · subst hvl; exact ⟨x, by simp [Env.set]⟩
      · obtain ⟨val, hval⟩ := hEnv v (hSub v hv) hvl
        exact ⟨val, by rw [Env.set_ne ρ _ hvl]; exact hval⟩
    have hEnvA1 := hEnv1 a (fun v hv => by simp [exprMentionsVar, hv]) x₁
    have hEnvA2 := hEnv1 a (fun v hv => by simp [exprMentionsVar, hv]) x₂
    have hEnvB1 := hEnv1 b (fun v hv => by simp [exprMentionsVar, hv]) x₁
    have hEnvB2 := hEnv1 b (fun v hv => by simp [exprMentionsVar, hv]) x₂
    obtain ⟨va1, vb1, hva1, hvb1, hv1Eq⟩ := evalPureInt_binOp_unpack hT.1 hT.2 hEnvA1 hEnvB1 h1
    obtain ⟨va2, vb2, hva2, hvb2, hv2Eq⟩ := evalPureInt_binOp_unpack hT.1 hT.2 hEnvA2 hEnvB2 h2
    obtain ⟨haDec, haInc⟩ := evalPureInt_isMono hx a hT.1 (fun v hv => hEnv v (by simp [exprMentionsVar, hv])) va1 va2 hva1 hva2
    obtain ⟨hbDec, hbInc⟩ := evalPureInt_isMono hx b hT.2 (fun v hv => hEnv v (by simp [exprMentionsVar, hv])) vb1 vb2 hvb1 hvb2
    have hFallback : exprMentionsVar lv (.binOp op a b) = false → v₁ = v₂ := by
      intro hnm
      rw [evalPureInt_set_nonmention _ _ _ hnm] at h1 h2
      rw [h1, Except.ok.injEq] at h2; exact h2
    cases op with
    | add =>
      constructor <;> intro hM <;> (
        simp only [isMonoNonDec, isMonoNonInc, Bool.and_eq_true] at hM
        rw [hv1Eq, hv2Eq]; simp only [evalIntBinOp]
        first | (have := haDec hM.1; have := hbDec hM.2; omega)
              | (have := haInc hM.1; have := hbInc hM.2; omega))
    | sub =>
      constructor <;> intro hM <;> (
        simp only [isMonoNonDec, isMonoNonInc, Bool.and_eq_true] at hM
        rw [hv1Eq, hv2Eq]; simp only [evalIntBinOp]
        first | (have := haDec hM.1; have := hbInc hM.2; omega)
              | (have := haInc hM.1; have := hbDec hM.2; omega))
    | min =>
      constructor <;> intro hM <;> (
        simp only [isMonoNonDec, isMonoNonInc, Bool.and_eq_true] at hM
        rw [hv1Eq, hv2Eq]; simp only [evalIntBinOp]
        first | (have := haDec hM.1; have := hbDec hM.2; omega)
              | (have := haInc hM.1; have := hbInc hM.2; omega))
    | max =>
      constructor <;> intro hM <;> (
        simp only [isMonoNonDec, isMonoNonInc, Bool.and_eq_true] at hM
        rw [hv1Eq, hv2Eq]; simp only [evalIntBinOp]
        first | (have := haDec hM.1; have := hbDec hM.2; omega)
              | (have := haInc hM.1; have := hbInc hM.2; omega))
    | mul =>
      cases b with
      | const c =>
        rw [evalPureInt_const_ok, Except.ok.injEq] at hvb1 hvb2; subst vb1; subst vb2
        constructor <;> intro hM <;> (
          simp only [isMonoNonDec, isMonoNonInc] at hM
          rw [hv1Eq, hv2Eq]; simp only [evalIntBinOp]
          split at hM
          · rename_i hc
            first | exact Int.mul_le_mul_of_nonneg_right (haDec hM) hc
                  | exact Int.mul_le_mul_of_nonneg_right (haInc hM) hc
          · rename_i hc
            first | exact Int.mul_le_mul_of_nonpos_right (haInc hM) (by omega)
                  | exact Int.mul_le_mul_of_nonpos_right (haDec hM) (by omega))
      | _ =>
        cases a with
        | const c =>
          rw [evalPureInt_const_ok, Except.ok.injEq] at hva1 hva2; subst va1; subst va2
          constructor <;> intro hM <;> (
            simp only [isMonoNonDec, isMonoNonInc] at hM
            rw [hv1Eq, hv2Eq]; simp only [evalIntBinOp]
            split at hM
            · rename_i hc
              first | exact Int.mul_le_mul_of_nonneg_left (hbDec hM) hc
                    | exact Int.mul_le_mul_of_nonneg_left (hbInc hM) hc
            · rename_i hc
              first | exact Int.mul_le_mul_of_nonpos_left (by omega) (hbInc hM)
                    | exact Int.mul_le_mul_of_nonpos_left (by omega) (hbDec hM))
        | _ =>
          constructor <;> intro hM <;> (
            simp only [isMonoNonDec, isMonoNonInc, Bool.not_eq_true'] at hM
            have := hFallback hM; omega)
    | div =>
      cases b with
      | const c =>
        rw [evalPureInt_const_ok, Except.ok.injEq] at hvb1 hvb2; subst vb1; subst vb2
        constructor <;> intro hM <;> (
          simp only [isMonoNonDec, isMonoNonInc, Bool.or_eq_true, Bool.and_eq_true,
            decide_eq_true_eq, Bool.not_eq_true'] at hM
          rcases hM with ⟨hc, hm⟩ | hnm
          · rw [hv1Eq, hv2Eq]; simp only [evalIntBinOp]
            first | exact slinkyDiv_mono (haDec hm) hc
                  | exact slinkyDiv_mono (haInc hm) hc
          · have := hFallback hnm; omega)
      | _ =>
        constructor <;> intro hM <;> (
          simp only [isMonoNonDec, isMonoNonInc, Bool.not_eq_true'] at hM
          have := hFallback hM; omega)
    | mod | eq | ne | lt | le | and | or =>
      constructor <;> intro hM <;> (
        simp only [isMonoNonDec, isMonoNonInc, Bool.not_eq_true'] at hM
        have := hFallback hM; omega)
  | .not a, _, _, v₁, v₂, h1, h2 => by
    constructor <;> intro hM <;> (
      simp only [isMonoNonDec, isMonoNonInc, Bool.not_eq_true'] at hM
      rw [evalPureInt_set_nonmention _ _ _ hM] at h1 h2
      rw [h1, Except.ok.injEq] at h2; omega)
  | .select c t f, _, _, v₁, v₂, h1, h2 => by
    constructor <;> intro hM <;> (
      simp only [isMonoNonDec, isMonoNonInc, Bool.not_eq_true'] at hM
      rw [evalPureInt_set_nonmention _ _ _ hM] at h1 h2
      rw [h1, Except.ok.injEq] at h2; omega)
  | .intrinsic fn args, _, _, v₁, v₂, h1, h2 => by
    constructor <;> intro hM <;> (
      simp only [isMonoNonDec, isMonoNonInc, Bool.not_eq_true'] at hM
      rw [evalPureInt_set_nonmention _ _ _ hM] at h1 h2
      rw [h1, Except.ok.injEq] at h2; omega)
  | .bufField _ _, hT, _, _, _, _, _ | .constBuf _, hT, _, _, _, _, _
  | .letE _ _, hT, _, _, _, _, _ | .call _ _, hT, _, _, _, _, _ => by
    simp [isTotalArithExpr] at hT

/-! ### Section 4: Affine Lower/Upper Bound Extractor (`AffineForm`) -/

/-- Symbolic affine form `lvCoeff * lv + stepCoeff * step + base? + offset`,
    where `base?` (if present) does NOT mention `lv` and is `isTotalArithExpr`. -/
structure AffineForm where
  lvCoeff   : Int
  stepCoeff : Int
  base?     : Option Expr
  offset    : Int
  deriving Repr

/-- Evaluate an `AffineForm` given integer values `lvVal`, `stepVal`, and environment `ρ`. -/
def AffineForm.eval (fnEnv : PureExprEnv) (ρ : Env) (lvVal stepVal : Int) (af : AffineForm) :
    Except EvalError Int :=
  match af.base? with
  | none => .ok (af.lvCoeff * lvVal + af.stepCoeff * stepVal + af.offset)
  | some b => do
    let bv ← evalPureInt fnEnv ρ b
    .ok (af.lvCoeff * lvVal + af.stepCoeff * stepVal + bv + af.offset)

def AffineForm.add? (a b : AffineForm) : Option AffineForm :=
  match a.base?, b.base? with
  | none, b2 => some ⟨a.lvCoeff + b.lvCoeff, a.stepCoeff + b.stepCoeff, b2, a.offset + b.offset⟩
  | some e1, none => some ⟨a.lvCoeff + b.lvCoeff, a.stepCoeff + b.stepCoeff, some e1, a.offset + b.offset⟩
  | some _, some _ => none

def AffineForm.sub? (a b : AffineForm) : Option AffineForm :=
  match a.base?, b.base? with
  | b1, none => some ⟨a.lvCoeff - b.lvCoeff, a.stepCoeff - b.stepCoeff, b1, a.offset - b.offset⟩
  | some e1, some e2 =>
    if exprBeq e1 e2 then
      some ⟨a.lvCoeff - b.lvCoeff, a.stepCoeff - b.stepCoeff, none, a.offset - b.offset⟩
    else none
  | none, some _ => none

def AffineForm.scale? (c : Int) (a : AffineForm) : Option AffineForm :=
  match a.base? with
  | none => some ⟨c * a.lvCoeff, c * a.stepCoeff, none, c * a.offset⟩
  | some _ =>
    if c == 0 then some ⟨0, 0, none, 0⟩
    else if c == 1 then some a
    else none

def AffineForm.divPos? (c : Int) (a : AffineForm) : Option AffineForm :=
  if c > 0 && a.base?.isNone && (a.lvCoeff % c == 0) && (a.stepCoeff % c == 0) then
    some ⟨a.lvCoeff / c, a.stepCoeff / c, none, slinkyDiv a.offset c⟩
  else none

/-- Combine two lists of `AffineForm`s with a binary combiner, capped to 8 entries for linear time. -/
def combineAffine (f : AffineForm → AffineForm → Option AffineForm)
    (xs ys : List AffineForm) : List AffineForm :=
  (xs.flatMap fun x => ys.filterMap fun y => f x y).take 8

/-- Merge two lists of `AffineForm`s by taking common `(lvCoeff, stepCoeff, base?)` forms
    and combining their offsets with `mergeOff` (e.g. `min` for lower bounds, `max` for upper bounds). -/
def intersectAffine (mergeOff : Int → Int → Int)
    (xs ys : List AffineForm) : List AffineForm :=
  (xs.flatMap fun x => ys.filterMap fun y =>
    if x.lvCoeff == y.lvCoeff && x.stepCoeff == y.stepCoeff && optExprBeq x.base? y.base? then
      some ⟨x.lvCoeff, x.stepCoeff, x.base?, mergeOff x.offset y.offset⟩
    else none).take 8

mutual

/-- Compute a small list of sound affine lower bounds (`af.eval ≤ e`) for `e`. -/
def affineLower (lv : Var) (step : Expr) : Expr → List AffineForm
  | .const k => [⟨0, 0, none, k⟩]
  | .var sym =>
    let base := if sym == lv then [⟨1, 0, none, 0⟩] else [⟨0, 0, some (.var sym), 0⟩]
    if exprBeq (.var sym) step then ⟨0, 1, none, 0⟩ :: base else base
  | .binOp .add a b =>
    let extra :=
      (if exprBeq (.binOp .add a b) step then [⟨0, 1, none, 0⟩] else []) ++
      (if !exprMentionsVar lv (.binOp .add a b) && isTotalArithExpr (.binOp .add a b) then
        [⟨0, 0, some (.binOp .add a b), 0⟩] else [])
    (extra ++ combineAffine AffineForm.add? (affineLower lv step a) (affineLower lv step b)).take 8
  | .binOp .sub a b =>
    let extra :=
      (if exprBeq (.binOp .sub a b) step then [⟨0, 1, none, 0⟩] else []) ++
      (if !exprMentionsVar lv (.binOp .sub a b) && isTotalArithExpr (.binOp .sub a b) then
        [⟨0, 0, some (.binOp .sub a b), 0⟩] else [])
    (extra ++ combineAffine AffineForm.sub? (affineLower lv step a) (affineUpper lv step b)).take 8
  | .binOp .max a b =>
    let extra := if !exprMentionsVar lv (.binOp .max a b) && isTotalArithExpr (.binOp .max a b) then
      [⟨0, 0, some (.binOp .max a b), 0⟩] else []
    (extra ++ affineLower lv step a ++ affineLower lv step b).take 8
  | .binOp .min a b =>
    let extra := if !exprMentionsVar lv (.binOp .min a b) && isTotalArithExpr (.binOp .min a b) then
      [⟨0, 0, some (.binOp .min a b), 0⟩] else []
    (extra ++ intersectAffine min (affineLower lv step a) (affineLower lv step b)).take 8
  | .binOp .mul a (.const c) =>
    let src := if c ≥ 0 then affineLower lv step a else affineUpper lv step a
    (src.filterMap (AffineForm.scale? c)).take 8
  | .binOp .mul (.const c) a =>
    let src := if c ≥ 0 then affineLower lv step a else affineUpper lv step a
    (src.filterMap (AffineForm.scale? c)).take 8
  | .binOp .div a (.const c) =>
    if c > 0 then ((affineLower lv step a).filterMap (AffineForm.divPos? c)).take 8 else []
  | .select _ t f =>
    intersectAffine min (affineLower lv step t) (affineLower lv step f)
  | e =>
    (if exprBeq e step then [⟨0, 1, none, 0⟩] else []) ++
    (if !exprMentionsVar lv e && isTotalArithExpr e then [⟨0, 0, some e, 0⟩] else [])

/-- Compute a small list of sound affine upper bounds (`e ≤ af.eval`) for `e`. -/
def affineUpper (lv : Var) (step : Expr) : Expr → List AffineForm
  | .const k => [⟨0, 0, none, k⟩]
  | .var sym =>
    let base := if sym == lv then [⟨1, 0, none, 0⟩] else [⟨0, 0, some (.var sym), 0⟩]
    if exprBeq (.var sym) step then ⟨0, 1, none, 0⟩ :: base else base
  | .binOp .add a b =>
    let extra :=
      (if exprBeq (.binOp .add a b) step then [⟨0, 1, none, 0⟩] else []) ++
      (if !exprMentionsVar lv (.binOp .add a b) && isTotalArithExpr (.binOp .add a b) then
        [⟨0, 0, some (.binOp .add a b), 0⟩] else [])
    (extra ++ combineAffine AffineForm.add? (affineUpper lv step a) (affineUpper lv step b)).take 8
  | .binOp .sub a b =>
    let extra :=
      (if exprBeq (.binOp .sub a b) step then [⟨0, 1, none, 0⟩] else []) ++
      (if !exprMentionsVar lv (.binOp .sub a b) && isTotalArithExpr (.binOp .sub a b) then
        [⟨0, 0, some (.binOp .sub a b), 0⟩] else [])
    (extra ++ combineAffine AffineForm.sub? (affineUpper lv step a) (affineLower lv step b)).take 8
  | .binOp .min a b =>
    let extra := if !exprMentionsVar lv (.binOp .min a b) && isTotalArithExpr (.binOp .min a b) then
      [⟨0, 0, some (.binOp .min a b), 0⟩] else []
    (extra ++ affineUpper lv step a ++ affineUpper lv step b).take 8
  | .binOp .max a b =>
    let extra := if !exprMentionsVar lv (.binOp .max a b) && isTotalArithExpr (.binOp .max a b) then
      [⟨0, 0, some (.binOp .max a b), 0⟩] else []
    (extra ++ intersectAffine max (affineUpper lv step a) (affineUpper lv step b)).take 8
  | .binOp .mul a (.const c) =>
    let src := if c ≥ 0 then affineUpper lv step a else affineLower lv step a
    (src.filterMap (AffineForm.scale? c)).take 8
  | .binOp .mul (.const c) a =>
    let src := if c ≥ 0 then affineUpper lv step a else affineLower lv step a
    (src.filterMap (AffineForm.scale? c)).take 8
  | .binOp .div a (.const c) =>
    if c > 0 then ((affineUpper lv step a).filterMap (AffineForm.divPos? c)).take 8 else []
  | .select _ t f =>
    intersectAffine max (affineUpper lv step t) (affineUpper lv step f)
  | e =>
    (if exprBeq e step then [⟨0, 1, none, 0⟩] else []) ++
    (if !exprMentionsVar lv e && isTotalArithExpr e then [⟨0, 0, some e, 0⟩] else [])

end

/-- Exact Euclidean division distribution when `c > 0` divides `a`:
    `slinkyDiv (a + b) c = a / c + slinkyDiv b c`. -/
theorem slinkyDiv_add_exact {a b c : Int} (hc : 0 < c) (hdvd : a % c = 0) :
    slinkyDiv (a + b) c = a / c + slinkyDiv b c := by
  have hne : c ≠ 0 := by omega
  rw [slinkyDiv_eq_ediv _ hne, slinkyDiv_eq_ediv _ hne]
  have ha : a = c * (a / c) := by have := Int.mul_ediv_add_emod a c; omega
  have h1 : a + b = b + c * (a / c) := by omega
  rw [h1, Int.add_mul_ediv_left b (a / c) hne]
  omega

/-- Well-formedness predicate for an `AffineForm` extracted from `e`. -/
def AffineForm.WF (lv : Var) (e : Expr) (af : AffineForm) : Prop :=
  ∀ b, af.base? = some b →
    isTotalArithExpr b = true ∧ exprMentionsVar lv b = false ∧
    ∀ v, exprMentionsVar v b = true → exprMentionsVar v e = true

theorem AffineForm.eval_set_lv {fnEnv : PureExprEnv} {ρ : Env} {lv : Var} {e : Expr}
    {lvVal lvVal' stepVal : Int} {af : AffineForm} (hWf : af.WF lv e) :
    af.eval fnEnv (ρ.set lv (.int lvVal')) lvVal stepVal = af.eval fnEnv ρ lvVal stepVal := by
  unfold AffineForm.eval
  cases hb : af.base? with
  | none => rfl
  | some b =>
    have hnm := (hWf b hb).2.1
    dsimp only
    rw [evalPureInt_set_nonmention _ _ _ hnm]

theorem mem_combineAffine {f : AffineForm → AffineForm → Option AffineForm}
    {xs ys : List AffineForm} {z : AffineForm} (h : z ∈ combineAffine f xs ys) :
    ∃ x ∈ xs, ∃ y ∈ ys, f x y = some z := by
  have h1 := List.mem_of_mem_take h
  rw [List.mem_flatMap] at h1
  rcases h1 with ⟨x, hx, hy⟩
  rw [List.mem_filterMap] at hy
  rcases hy with ⟨y, hy, hfz⟩
  exact ⟨x, hx, y, hy, hfz⟩

theorem mem_intersectAffine {mergeOff : Int → Int → Int}
    {xs ys : List AffineForm} {z : AffineForm} (h : z ∈ intersectAffine mergeOff xs ys) :
    ∃ x ∈ xs, ∃ y ∈ ys,
      x.lvCoeff = y.lvCoeff ∧ x.stepCoeff = y.stepCoeff ∧ x.base? = y.base? ∧
      z = ⟨x.lvCoeff, x.stepCoeff, x.base?, mergeOff x.offset y.offset⟩ := by
  have h1 := List.mem_of_mem_take h
  rw [List.mem_flatMap] at h1
  rcases h1 with ⟨x, hx, hy⟩
  rw [List.mem_filterMap] at hy
  rcases hy with ⟨y, hy, hfz⟩
  split at hfz
  · rename_i hc
    simp only [Bool.and_eq_true, beq_iff_eq] at hc
    simp only [Option.some.injEq] at hfz
    exact ⟨x, hx, y, hy, hc.1.1, hc.1.2, optExprBeq_eq_true_imp hc.2, hfz.symm⟩
  · simp at hfz

/-- Helper lemmas for `AffineForm` combinators. -/
theorem affineAdd_eval {fnEnv : PureExprEnv} {ρ : Env} {lvVal stepVal : Int}
    {x y z : AffineForm} {vx vy : Int} (hAdd : AffineForm.add? x y = some z)
    (hx : x.eval fnEnv ρ lvVal stepVal = .ok vx) (hy : y.eval fnEnv ρ lvVal stepVal = .ok vy) :
    z.eval fnEnv ρ lvVal stepVal = .ok (vx + vy) := by
  unfold AffineForm.add? at hAdd
  unfold AffineForm.eval at hx hy ⊢
  cases hbx : x.base? <;> cases hby : y.base? <;> simp only [hbx, hby] at hAdd hx hy
  · simp only [Option.some.injEq] at hAdd; subst z
    simp only [Except.ok.injEq] at hx hy; subst vx; subst vy
    simp only [Except.ok.injEq]; ring
  · rename_i b2
    simp only [Option.some.injEq] at hAdd; subst z
    simp only [Except.ok.injEq] at hx; subst vx
    cases hb2 : evalPureInt fnEnv ρ b2 with
    | error _ => simp [hb2, bind, Except.bind] at hy
    | ok bv2 => simp only [hb2, bind, Except.bind, Except.ok.injEq] at hy ⊢; subst vy; ring
  · rename_i b1
    simp only [Option.some.injEq] at hAdd; subst z
    simp only [Except.ok.injEq] at hy; subst vy
    cases hb1 : evalPureInt fnEnv ρ b1 with
    | error _ => simp [hb1, bind, Except.bind] at hx
    | ok bv1 => simp only [hb1, bind, Except.bind, Except.ok.injEq] at hx ⊢; subst vx; ring
  · simp at hAdd

theorem affineSub_eval {fnEnv : PureExprEnv} {ρ : Env} {lvVal stepVal : Int}
    {x y z : AffineForm} {vx vy : Int} (hSub : AffineForm.sub? x y = some z)
    (hx : x.eval fnEnv ρ lvVal stepVal = .ok vx) (hy : y.eval fnEnv ρ lvVal stepVal = .ok vy) :
    z.eval fnEnv ρ lvVal stepVal = .ok (vx - vy) := by
  unfold AffineForm.sub? at hSub
  unfold AffineForm.eval at hx hy ⊢
  cases hbx : x.base? <;> cases hby : y.base? <;> simp only [hbx, hby] at hSub hx hy
  · simp only [Option.some.injEq] at hSub; subst z
    simp only [Except.ok.injEq] at hx hy; subst vx; subst vy
    simp only [Except.ok.injEq]; ring
  · simp at hSub
  · rename_i b1
    simp only [Option.some.injEq] at hSub; subst z
    simp only [Except.ok.injEq] at hy; subst vy
    cases hb1 : evalPureInt fnEnv ρ b1 with
    | error _ => simp [hb1, bind, Except.bind] at hx
    | ok bv1 => simp only [hb1, bind, Except.bind, Except.ok.injEq] at hx ⊢; subst vx; ring
  · rename_i b1 b2
    split at hSub
    · rename_i hBeq
      have hbEq := exprBeq_eq_true_imp hBeq; subst b2
      simp only [Option.some.injEq] at hSub; subst z
      cases hb1 : evalPureInt fnEnv ρ b1 with
      | error _ => simp [hb1, bind, Except.bind] at hx
      | ok bv1 =>
        simp only [hb1, bind, Except.bind, Except.ok.injEq] at hx hy ⊢
        subst vx; subst vy; ring
    · simp at hSub

theorem affineScale_eval {fnEnv : PureExprEnv} {ρ : Env} {lvVal stepVal : Int}
    {c : Int} {x z : AffineForm} {vx : Int} (hSc : AffineForm.scale? c x = some z)
    (hx : x.eval fnEnv ρ lvVal stepVal = .ok vx) :
    z.eval fnEnv ρ lvVal stepVal = .ok (c * vx) := by
  unfold AffineForm.scale? at hSc
  unfold AffineForm.eval at hx ⊢
  cases hbx : x.base? <;> simp only [hbx] at hSc hx
  · simp only [Option.some.injEq] at hSc; subst z
    simp only [Except.ok.injEq] at hx; subst vx
    simp only [Except.ok.injEq]; ring
  · rename_i b1
    split at hSc
    · rename_i hc0; simp only [beq_iff_eq] at hc0; subst hc0
      simp only [Option.some.injEq] at hSc; subst z
      simp only [Except.ok.injEq]; ring
    · split at hSc
      · rename_i hc1; simp only [beq_iff_eq] at hc1; subst hc1
        simp only [Option.some.injEq] at hSc; subst z
        simpa [hbx] using hx
      · simp at hSc

theorem affineDivPos_eval {fnEnv : PureExprEnv} {ρ : Env} {lvVal stepVal : Int}
    {c : Int} {x z : AffineForm} {vx : Int} (hDv : AffineForm.divPos? c x = some z)
    (hx : x.eval fnEnv ρ lvVal stepVal = .ok vx) :
    z.eval fnEnv ρ lvVal stepVal = .ok (slinkyDiv vx c) := by
  unfold AffineForm.divPos? at hDv
  split at hDv
  · rename_i hCond
    simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq, Option.isNone_iff_eq_none] at hCond
    obtain ⟨⟨⟨hcPos, hbx⟩, hLvMod⟩, hStMod⟩ := hCond
    simp only [Option.some.injEq] at hDv; subst z
    unfold AffineForm.eval at hx ⊢
    rw [hbx] at hx; simp only [Except.ok.injEq] at hx; subst vx
    simp only [Except.ok.injEq]
    have h1 : x.lvCoeff = c * (x.lvCoeff / c) := by have := Int.mul_ediv_add_emod x.lvCoeff c; omega
    have h2 : x.stepCoeff = c * (x.stepCoeff / c) := by have := Int.mul_ediv_add_emod x.stepCoeff c; omega
    have h3 : x.lvCoeff * lvVal + x.stepCoeff * stepVal =
        c * (x.lvCoeff / c * lvVal + x.stepCoeff / c * stepVal) := by
      conv_lhs => rw [h1, h2]
      ring
    have hMod1 : (x.lvCoeff * lvVal + x.stepCoeff * stepVal) % c = 0 := by
      rw [h3, Int.mul_emod_right]
    rw [slinkyDiv_add_exact hcPos hMod1, h3, Int.mul_ediv_cancel_left _ (by omega)]
  · simp at hDv

theorem affineAdd_wf {lv : Var} {e a b : Expr} {x y z : AffineForm}
    (hma : ∀ v, exprMentionsVar v a = true → exprMentionsVar v e = true)
    (hmb : ∀ v, exprMentionsVar v b = true → exprMentionsVar v e = true)
    (hwx : x.WF lv a) (hwy : y.WF lv b) (hAdd : AffineForm.add? x y = some z) : z.WF lv e := by
  unfold AffineForm.add? at hAdd
  cases hbx : x.base? <;> cases hby : y.base? <;> simp only [hbx, hby] at hAdd
  · simp only [Option.some.injEq] at hAdd; subst z; intro _ h; simp at h
  · rename_i b2; simp only [Option.some.injEq] at hAdd; subst z
    intro b' hb'; simp only [Option.some.injEq] at hb'; subst b'
    obtain ⟨h1, h2, h3⟩ := hwy b2 hby
    exact ⟨h1, h2, fun v hv => hmb v (h3 v hv)⟩
  · rename_i b1; simp only [Option.some.injEq] at hAdd; subst z
    intro b' hb'; simp only [Option.some.injEq] at hb'; subst b'
    obtain ⟨h1, h2, h3⟩ := hwx b1 hbx
    exact ⟨h1, h2, fun v hv => hma v (h3 v hv)⟩
  · simp at hAdd

theorem affineSub_wf {lv : Var} {e a : Expr} {x y z : AffineForm}
    (hma : ∀ v, exprMentionsVar v a = true → exprMentionsVar v e = true)
    (hwx : x.WF lv a) (hSub : AffineForm.sub? x y = some z) : z.WF lv e := by
  unfold AffineForm.sub? at hSub
  cases hbx : x.base? <;> cases hby : y.base? <;> simp only [hbx, hby] at hSub
  · simp only [Option.some.injEq] at hSub; subst z; intro _ h; simp at h
  · simp at hSub
  · rename_i b1; simp only [Option.some.injEq] at hSub; subst z
    intro b' hb'; simp only [Option.some.injEq] at hb'; subst b'
    obtain ⟨h1, h2, h3⟩ := hwx b1 hbx
    exact ⟨h1, h2, fun v hv => hma v (h3 v hv)⟩
  · split at hSub
    · simp only [Option.some.injEq] at hSub; subst z; intro _ h; simp at h
    · simp at hSub

theorem affineScale_wf {lv : Var} {e a : Expr} {c : Int} {x z : AffineForm}
    (hma : ∀ v, exprMentionsVar v a = true → exprMentionsVar v e = true)
    (hwx : x.WF lv a) (hSc : AffineForm.scale? c x = some z) : z.WF lv e := by
  unfold AffineForm.scale? at hSc
  cases hbx : x.base? <;> simp only [hbx] at hSc
  · simp only [Option.some.injEq] at hSc; subst z; intro _ h; simp at h
  · rename_i b1
    split at hSc
    · simp only [Option.some.injEq] at hSc; subst z; intro _ h; simp at h
    · split at hSc
      · simp only [Option.some.injEq] at hSc; subst z
        intro b' hb'; rw [hbx, Option.some.injEq] at hb'; subst b'
        obtain ⟨h1, h2, h3⟩ := hwx b1 hbx
        exact ⟨h1, h2, fun v hv => hma v (h3 v hv)⟩
      · simp at hSc

theorem affineDivPos_wf {lv : Var} {e : Expr} {c : Int} {x z : AffineForm}
    (hDv : AffineForm.divPos? c x = some z) : z.WF lv e := by
  unfold AffineForm.divPos? at hDv
  split at hDv
  · simp only [Option.some.injEq] at hDv; subst z; intro _ h; simp at h
  · simp at hDv

theorem affineExtra_sound {fnEnv : PureExprEnv} {ρ : Env} {lv : Var} {step : Expr}
    {lvVal stepVal : Int} (hStep : evalPureInt fnEnv ρ step = .ok stepVal)
    {e : Expr} {val : Int} (hEv : evalPureInt fnEnv ρ e = .ok val)
    {af : AffineForm}
    (haf : af ∈ (if exprBeq e step then [⟨0, 1, none, 0⟩] else []) ++
                (if !exprMentionsVar lv e && isTotalArithExpr e then [⟨0, 0, some e, 0⟩] else [])) :
    af.WF lv e ∧ af.eval fnEnv ρ lvVal stepVal = .ok val := by
  rw [List.mem_append] at haf
  rcases haf with h1 | h2
  · split at h1
    · rename_i hBeq
      have hEq := exprBeq_eq_true_imp hBeq; subst hEq
      simp only [List.mem_singleton] at h1; subst af
      rw [hStep, Except.ok.injEq] at hEv; subst val
      exact ⟨fun _ h => by simp at h, by simp [AffineForm.eval]⟩
    · simp at h1
  · split at h2
    · rename_i hCond
      simp only [Bool.and_eq_true, Bool.not_eq_true'] at hCond
      simp only [List.mem_singleton] at h2; subst af
      exact ⟨fun b hb => by simp only [Option.some.injEq] at hb; subst b; exact ⟨hCond.2, hCond.1, fun _ h => h⟩,
             by simp [AffineForm.eval, hEv, bind, Except.bind]⟩
    · simp at h2

/-- Combined well-formedness & soundness of `affineLower` and `affineUpper`. -/
theorem affineBounds_sound {fnEnv : PureExprEnv} {ρ : Env} {lv : Var} {step : Expr}
    {lvVal stepVal : Int}
    (hLV : ρ lv = some (.int lvVal)) (hStep : evalPureInt fnEnv ρ step = .ok stepVal) :
    ∀ (e : Expr), isTotalArithExpr e = true →
      (∀ v, exprMentionsVar v e = true → ∃ val : Int, ρ v = some (.int val)) →
      ∀ val : Int, evalPureInt fnEnv ρ e = .ok val →
      (∀ af ∈ affineLower lv step e,
        af.WF lv e ∧ ∃ vAf : Int, af.eval fnEnv ρ lvVal stepVal = .ok vAf ∧ vAf ≤ val) ∧
      (∀ af ∈ affineUpper lv step e,
        af.WF lv e ∧ ∃ vAf : Int, af.eval fnEnv ρ lvVal stepVal = .ok vAf ∧ val ≤ vAf)
  | .const k, _, _, val, hEv => by
    rw [evalPureInt_const_ok, Except.ok.injEq] at hEv; subst val
    constructor <;> intro af haf <;> (
      simp only [affineLower, affineUpper, List.mem_singleton] at haf; subst af
      exact ⟨fun _ h => by simp at h, k, by simp [AffineForm.eval], le_refl _⟩)
  | .var sym, _, _, val, hEv => by
    let baseList : List AffineForm :=
      if sym == lv then [⟨1, 0, none, 0⟩] else [⟨0, 0, some (.var sym), 0⟩]
    let fullList : List AffineForm :=
      if exprBeq (.var sym) step then ⟨0, 1, none, 0⟩ :: baseList else baseList
    have hCore : ∀ af ∈ fullList,
        af.WF lv (.var sym) ∧ af.eval fnEnv ρ lvVal stepVal = .ok val := by
      intro af haf
      have hBase : ∀ af' ∈ baseList,
          af'.WF lv (.var sym) ∧ af'.eval fnEnv ρ lvVal stepVal = .ok val := by
        intro af' haf'
        dsimp only [baseList] at haf'
        by_cases hEq : sym = lv
        · subst hEq; simp only [beq_self_eq_true, ↓reduceIte, List.mem_singleton] at haf'; subst af'
          rw [evalPureInt_var_ok hLV, Except.ok.injEq] at hEv; subst val
          exact ⟨fun _ h => by simp at h, by simp [AffineForm.eval]⟩
        · simp only [beq_false_of_ne hEq, Bool.false_eq_true, ↓reduceIte, List.mem_singleton] at haf'; subst af'
          exact ⟨fun b hb => by
              simp only [Option.some.injEq] at hb; subst b
              exact ⟨rfl, by simp [exprMentionsVar, beq_false_of_ne (Ne.symm hEq)], fun _ h => h⟩,
            by simp [AffineForm.eval, hEv, bind, Except.bind]⟩
      dsimp only [fullList] at haf
      split at haf
      · rename_i hBeq
        rcases List.mem_cons.mp haf with rfl | hrest
        · have hEq := exprBeq_eq_true_imp hBeq
          rw [hEq, hStep, Except.ok.injEq] at hEv; subst val
          exact ⟨fun _ h => by simp at h, by simp [AffineForm.eval]⟩
        · exact hBase af hrest
      · exact hBase af haf
    exact ⟨fun af haf => let ⟨h1, h2⟩ := hCore af (by simpa [affineLower, fullList, baseList] using haf); ⟨h1, val, h2, le_refl _⟩,
           fun af haf => let ⟨h1, h2⟩ := hCore af (by simpa [affineUpper, fullList, baseList] using haf); ⟨h1, val, h2, le_refl _⟩⟩
  | .binOp op a b, hT, hEnv, val, hEv => by
    simp only [isTotalArithExpr, Bool.and_eq_true] at hT
    have hEnvA : ∀ v, exprMentionsVar v a = true → ∃ val : Int, ρ v = some (.int val) :=
      fun v hv => hEnv v (by simp [exprMentionsVar, hv])
    have hEnvB : ∀ v, exprMentionsVar v b = true → ∃ val : Int, ρ v = some (.int val) :=
      fun v hv => hEnv v (by simp [exprMentionsVar, hv])
    obtain ⟨va, vb, hva, hvb, hValEq⟩ := evalPureInt_binOp_unpack hT.1 hT.2 hEnvA hEnvB hEv
    obtain ⟨haLo, haHi⟩ := affineBounds_sound hLV hStep a hT.1 hEnvA va hva
    obtain ⟨hbLo, hbHi⟩ := affineBounds_sound hLV hStep b hT.2 hEnvB vb hvb
    have hma : ∀ v, exprMentionsVar v a = true → exprMentionsVar v (.binOp op a b) = true :=
      fun v hv => by simp [exprMentionsVar, hv]
    have hmb : ∀ v, exprMentionsVar v b = true → exprMentionsVar v (.binOp op a b) = true :=
      fun v hv => by simp [exprMentionsVar, hv]
    cases op with
    | add =>
      rw [hValEq]; simp only [evalIntBinOp]
      constructor
      · intro af haf
        have h1 := List.mem_of_mem_take haf
        rw [List.mem_append] at h1
        rcases h1 with hEx | hComb
        · obtain ⟨hw, he⟩ := affineExtra_sound (lv := lv) (lvVal := lvVal) hStep hEv hEx
          exact ⟨hw, val, he, by rw [hValEq]; simp [evalIntBinOp]⟩
        · obtain ⟨x, hx, y, hy, hAdd⟩ := mem_combineAffine hComb
          obtain ⟨hwx, vx, hvx, hleX⟩ := haLo x hx
          obtain ⟨hwy, vy, hvy, hleY⟩ := hbLo y hy
          exact ⟨affineAdd_wf hma hmb hwx hwy hAdd, vx + vy, affineAdd_eval hAdd hvx hvy, by omega⟩
      · intro af haf
        have h1 := List.mem_of_mem_take haf
        rw [List.mem_append] at h1
        rcases h1 with hEx | hComb
        · obtain ⟨hw, he⟩ := affineExtra_sound (lv := lv) (lvVal := lvVal) hStep hEv hEx
          exact ⟨hw, val, he, by rw [hValEq]; simp [evalIntBinOp]⟩
        · obtain ⟨x, hx, y, hy, hAdd⟩ := mem_combineAffine hComb
          obtain ⟨hwx, vx, hvx, hleX⟩ := haHi x hx
          obtain ⟨hwy, vy, hvy, hleY⟩ := hbHi y hy
          exact ⟨affineAdd_wf hma hmb hwx hwy hAdd, vx + vy, affineAdd_eval hAdd hvx hvy, by omega⟩
    | sub =>
      rw [hValEq]; simp only [evalIntBinOp]
      constructor
      · intro af haf
        have h1 := List.mem_of_mem_take haf
        rw [List.mem_append] at h1
        rcases h1 with hEx | hComb
        · obtain ⟨hw, he⟩ := affineExtra_sound (lv := lv) (lvVal := lvVal) hStep hEv hEx
          exact ⟨hw, val, he, by rw [hValEq]; simp [evalIntBinOp]⟩
        · obtain ⟨x, hx, y, hy, hSub⟩ := mem_combineAffine hComb
          obtain ⟨hwx, vx, hvx, hleX⟩ := haLo x hx
          obtain ⟨_, vy, hvy, hleY⟩ := hbHi y hy
          exact ⟨affineSub_wf hma hwx hSub, vx - vy, affineSub_eval hSub hvx hvy, by omega⟩
      · intro af haf
        have h1 := List.mem_of_mem_take haf
        rw [List.mem_append] at h1
        rcases h1 with hEx | hComb
        · obtain ⟨hw, he⟩ := affineExtra_sound (lv := lv) (lvVal := lvVal) hStep hEv hEx
          exact ⟨hw, val, he, by rw [hValEq]; simp [evalIntBinOp]⟩
        · obtain ⟨x, hx, y, hy, hSub⟩ := mem_combineAffine hComb
          obtain ⟨hwx, vx, hvx, hleX⟩ := haHi x hx
          obtain ⟨_, vy, hvy, hleY⟩ := hbLo y hy
          exact ⟨affineSub_wf hma hwx hSub, vx - vy, affineSub_eval hSub hvx hvy, by omega⟩
    | max =>
      rw [hValEq]; simp only [evalIntBinOp]
      constructor
      · intro af haf
        have h1 := List.mem_of_mem_take haf
        simp only [List.mem_append] at h1
        rcases h1 with (hEx | hA) | hB
        · split at hEx
          · rename_i hCond; simp only [Bool.and_eq_true, Bool.not_eq_true'] at hCond
            simp only [List.mem_singleton] at hEx; subst af
            exact ⟨fun b' hb' => by simp at hb'; subst b'; exact ⟨hCond.2, hCond.1, fun _ h => h⟩,
                   val, by simp [AffineForm.eval, hEv, bind, Except.bind], by rw [hValEq]; simp [evalIntBinOp]⟩
          · simp at hEx
        · obtain ⟨hwx, vx, hvx, hle⟩ := haLo af hA
          exact ⟨fun b' hb' => let ⟨h1, h2, h3⟩ := hwx b' hb'; ⟨h1, h2, fun v hv => hma v (h3 v hv)⟩,
                 vx, hvx, le_trans hle (le_max_left _ _)⟩
        · obtain ⟨hwy, vy, hvy, hle⟩ := hbLo af hB
          exact ⟨fun b' hb' => let ⟨h1, h2, h3⟩ := hwy b' hb'; ⟨h1, h2, fun v hv => hmb v (h3 v hv)⟩,
                 vy, hvy, le_trans hle (le_max_right _ _)⟩
      · intro af haf
        have h1 := List.mem_of_mem_take haf
        rw [List.mem_append] at h1
        rcases h1 with hEx | hInt
        · split at hEx
          · rename_i hCond; simp only [Bool.and_eq_true, Bool.not_eq_true'] at hCond
            simp only [List.mem_singleton] at hEx; subst af
            exact ⟨fun b' hb' => by simp at hb'; subst b'; exact ⟨hCond.2, hCond.1, fun _ h => h⟩,
                   val, by simp [AffineForm.eval, hEv, bind, Except.bind], by rw [hValEq]; simp [evalIntBinOp]⟩
          · simp at hEx
        · obtain ⟨x, hx, y, hy, hLvEq, hStEq, hBEq, rfl⟩ := mem_intersectAffine hInt
          obtain ⟨hwx, vx, hvx, hleX⟩ := haHi x hx
          obtain ⟨_, vy, hvy, hleY⟩ := hbHi y hy
          have hWfZ : AffineForm.WF lv (.binOp .max a b) ⟨x.lvCoeff, x.stepCoeff, x.base?, max x.offset y.offset⟩ :=
            fun b' hb' => let ⟨h1, h2, h3⟩ := hwx b' hb'; ⟨h1, h2, fun v hv => hma v (h3 v hv)⟩
          refine ⟨hWfZ, ?_⟩
          unfold AffineForm.eval at hvx hvy ⊢
          cases hbx : x.base? <;> simp only [hbx, ← hBEq, hLvEq, hStEq] at hvx hvy ⊢
          · simp only [Except.ok.injEq] at hvx hvy; subst vx; subst vy
            exact ⟨_, rfl, by omega⟩
          · rename_i b1
            cases hb1 : evalPureInt fnEnv ρ b1 with
            | error _ => simp [hb1, bind, Except.bind] at hvx
            | ok bv1 =>
              simp only [hb1, bind, Except.bind, Except.ok.injEq] at hvx hvy ⊢
              subst vx; subst vy
              exact ⟨_, rfl, by omega⟩
    | min =>
      rw [hValEq]; simp only [evalIntBinOp]
      constructor
      · intro af haf
        have h1 := List.mem_of_mem_take haf
        rw [List.mem_append] at h1
        rcases h1 with hEx | hInt
        · split at hEx
          · rename_i hCond; simp only [Bool.and_eq_true, Bool.not_eq_true'] at hCond
            simp only [List.mem_singleton] at hEx; subst af
            exact ⟨fun b' hb' => by simp at hb'; subst b'; exact ⟨hCond.2, hCond.1, fun _ h => h⟩,
                   val, by simp [AffineForm.eval, hEv, bind, Except.bind], by rw [hValEq]; simp [evalIntBinOp]⟩
          · simp at hEx
        · obtain ⟨x, hx, y, hy, hLvEq, hStEq, hBEq, rfl⟩ := mem_intersectAffine hInt
          obtain ⟨hwx, vx, hvx, hleX⟩ := haLo x hx
          obtain ⟨_, vy, hvy, hleY⟩ := hbLo y hy
          have hWfZ : AffineForm.WF lv (.binOp .min a b) ⟨x.lvCoeff, x.stepCoeff, x.base?, min x.offset y.offset⟩ :=
            fun b' hb' => let ⟨h1, h2, h3⟩ := hwx b' hb'; ⟨h1, h2, fun v hv => hma v (h3 v hv)⟩
          refine ⟨hWfZ, ?_⟩
          unfold AffineForm.eval at hvx hvy ⊢
          cases hbx : x.base? <;> simp only [hbx, ← hBEq, hLvEq, hStEq] at hvx hvy ⊢
          · simp only [Except.ok.injEq] at hvx hvy; subst vx; subst vy
            exact ⟨_, rfl, by omega⟩
          · rename_i b1
            cases hb1 : evalPureInt fnEnv ρ b1 with
            | error _ => simp [hb1, bind, Except.bind] at hvx
            | ok bv1 =>
              simp only [hb1, bind, Except.bind, Except.ok.injEq] at hvx hvy ⊢
              subst vx; subst vy
              exact ⟨_, rfl, by omega⟩
      · intro af haf
        have h1 := List.mem_of_mem_take haf
        simp only [List.mem_append] at h1
        rcases h1 with (hEx | hA) | hB
        · split at hEx
          · rename_i hCond; simp only [Bool.and_eq_true, Bool.not_eq_true'] at hCond
            simp only [List.mem_singleton] at hEx; subst af
            exact ⟨fun b' hb' => by simp at hb'; subst b'; exact ⟨hCond.2, hCond.1, fun _ h => h⟩,
                   val, by simp [AffineForm.eval, hEv, bind, Except.bind], by rw [hValEq]; simp [evalIntBinOp]⟩
          · simp at hEx
        · obtain ⟨hwx, vx, hvx, hle⟩ := haHi af hA
          exact ⟨fun b' hb' => let ⟨h1, h2, h3⟩ := hwx b' hb'; ⟨h1, h2, fun v hv => hma v (h3 v hv)⟩,
                 vx, hvx, le_trans (min_le_left _ _) hle⟩
        · obtain ⟨hwy, vy, hvy, hle⟩ := hbHi af hB
          exact ⟨fun b' hb' => let ⟨h1, h2, h3⟩ := hwy b' hb'; ⟨h1, h2, fun v hv => hmb v (h3 v hv)⟩,
                 vy, hvy, le_trans (min_le_right _ _) hle⟩
    | mul =>
      rw [hValEq]; simp only [evalIntBinOp]
      cases b with
      | const c =>
        rw [evalPureInt_const_ok, Except.ok.injEq] at hvb; subst vb
        constructor <;> intro af haf <;> (
          have h1 := List.mem_of_mem_take haf
          rw [List.mem_filterMap] at h1
          rcases h1 with ⟨x, hx, hSc⟩)
        · by_cases hc : c ≥ 0
          · simp only [hc, ↓reduceIte] at hx
            obtain ⟨hwx, vx, hvx, hle⟩ := haLo x hx
            exact ⟨affineScale_wf hma hwx hSc, c * vx, affineScale_eval hSc hvx,
              by rw [Int.mul_comm c vx]; exact Int.mul_le_mul_of_nonneg_right hle hc⟩
          · simp only [hc, ↓reduceIte] at hx
            obtain ⟨hwx, vx, hvx, hle⟩ := haHi x hx
            exact ⟨affineScale_wf hma hwx hSc, c * vx, affineScale_eval hSc hvx,
              by rw [Int.mul_comm c vx]; exact Int.mul_le_mul_of_nonpos_right hle (by omega)⟩
        · by_cases hc : c ≥ 0
          · simp only [hc, ↓reduceIte] at hx
            obtain ⟨hwx, vx, hvx, hle⟩ := haHi x hx
            exact ⟨affineScale_wf hma hwx hSc, c * vx, affineScale_eval hSc hvx,
              by rw [Int.mul_comm c vx]; exact Int.mul_le_mul_of_nonneg_right hle hc⟩
          · simp only [hc, ↓reduceIte] at hx
            obtain ⟨hwx, vx, hvx, hle⟩ := haLo x hx
            exact ⟨affineScale_wf hma hwx hSc, c * vx, affineScale_eval hSc hvx,
              by rw [Int.mul_comm c vx]; exact Int.mul_le_mul_of_nonpos_right hle (by omega)⟩
      | _ =>
        cases a with
        | const c =>
          rw [evalPureInt_const_ok, Except.ok.injEq] at hva; subst va
          constructor <;> intro af haf <;> (
            have h1 := List.mem_of_mem_take haf
            rw [List.mem_filterMap] at h1
            rcases h1 with ⟨x, hx, hSc⟩)
          · by_cases hc : c ≥ 0
            · simp only [hc, ↓reduceIte] at hx
              obtain ⟨hwx, vx, hvx, hle⟩ := hbLo x hx
              exact ⟨affineScale_wf hmb hwx hSc, c * vx, affineScale_eval hSc hvx,
                Int.mul_le_mul_of_nonneg_left hle hc⟩
            · simp only [hc, ↓reduceIte] at hx
              obtain ⟨hwx, vx, hvx, hle⟩ := hbHi x hx
              exact ⟨affineScale_wf hmb hwx hSc, c * vx, affineScale_eval hSc hvx,
                Int.mul_le_mul_of_nonpos_left (by omega) hle⟩
          · by_cases hc : c ≥ 0
            · simp only [hc, ↓reduceIte] at hx
              obtain ⟨hwx, vx, hvx, hle⟩ := hbHi x hx
              exact ⟨affineScale_wf hmb hwx hSc, c * vx, affineScale_eval hSc hvx,
                Int.mul_le_mul_of_nonneg_left hle hc⟩
            · simp only [hc, ↓reduceIte] at hx
              obtain ⟨hwx, vx, hvx, hle⟩ := hbLo x hx
              exact ⟨affineScale_wf hmb hwx hSc, c * vx, affineScale_eval hSc hvx,
                Int.mul_le_mul_of_nonpos_left (by omega) hle⟩
        | _ =>
          constructor <;> intro af haf <;> (
            obtain ⟨hw, he⟩ := affineExtra_sound (lv := lv) (lvVal := lvVal) hStep hEv haf
            exact ⟨hw, val, he, by rw [hValEq]; simp [evalIntBinOp]⟩)
    | div =>
      rw [hValEq]; simp only [evalIntBinOp]
      cases b with
      | const c =>
        rw [evalPureInt_const_ok, Except.ok.injEq] at hvb; subst vb
        constructor <;> intro af haf <;> (
          simp only [affineLower, affineUpper] at haf
          split at haf
          · rename_i hcPos
            have h1 := List.mem_of_mem_take haf
            rw [List.mem_filterMap] at h1
            rcases h1 with ⟨x, hx, hDv⟩
            first
            | (obtain ⟨_, vx, hvx, hle⟩ := haLo x hx
               exact ⟨affineDivPos_wf hDv, slinkyDiv vx c, affineDivPos_eval hDv hvx, slinkyDiv_mono hle hcPos⟩)
            | (obtain ⟨_, vx, hvx, hle⟩ := haHi x hx
               exact ⟨affineDivPos_wf hDv, slinkyDiv vx c, affineDivPos_eval hDv hvx, slinkyDiv_mono hle hcPos⟩)
          · simp at haf)
      | _ =>
        constructor <;> intro af haf <;> (
          obtain ⟨hw, he⟩ := affineExtra_sound (lv := lv) (lvVal := lvVal) hStep hEv haf
          exact ⟨hw, val, he, by rw [hValEq]; simp [evalIntBinOp]⟩)
    | mod | eq | ne | lt | le | and | or =>
      constructor <;> intro af haf <;> (
        obtain ⟨hw, he⟩ := affineExtra_sound (lv := lv) (lvVal := lvVal) hStep hEv haf
        exact ⟨hw, val, he, le_refl _⟩)
  | .select c t f, hT, hEnv, val, hEv => by
    simp only [isTotalArithExpr, Bool.and_eq_true] at hT
    have hEnvC : ∀ v, exprMentionsVar v c = true → ∃ val : Int, ρ v = some (.int val) :=
      fun v hv => hEnv v (by simp [exprMentionsVar, hv])
    have hEnvT : ∀ v, exprMentionsVar v t = true → ∃ val : Int, ρ v = some (.int val) :=
      fun v hv => hEnv v (by simp [exprMentionsVar, hv])
    have hEnvF : ∀ v, exprMentionsVar v f = true → ∃ val : Int, ρ v = some (.int val) :=
      fun v hv => hEnv v (by simp [exprMentionsVar, hv])
    obtain ⟨vc, hvc⟩ := evalPureInt_total_of_intEnv (fnEnv := fnEnv) (ρ := ρ) hT.1.1 hEnvC
    obtain ⟨vt, hvt⟩ := evalPureInt_total_of_intEnv (fnEnv := fnEnv) (ρ := ρ) hT.1.2 hEnvT
    obtain ⟨vf, hvf⟩ := evalPureInt_total_of_intEnv (fnEnv := fnEnv) (ρ := ρ) hT.2 hEnvF
    have hValCase : val = vt ∨ val = vf := by
      have hpc := isTotalArithExpr_isPure hT.1.1
      unfold evalPureInt evalPureExpr at hvc hvt hvf hEv
      cases hEc : evalExpr fnEnv (fun _ => false) ρ {} c with
      | error _ => simp [hEc, Except.map, bind, Except.bind] at hvc
      | ok pc =>
        rcases pc with ⟨rc, stc⟩
        have hst := evalExpr_pure_empty_state hpc hEc; subst stc
        simp only [evalExpr, hEc, bind, Except.bind] at hEv hvt hvf
        by_cases hTr : rc.isTruthy = true
        · simp only [hTr, ↓reduceIte] at hEv
          rw [hvt, Except.ok.injEq] at hEv; exact Or.inl hEv.symm
        · simp only [hTr, Bool.false_eq_true, ↓reduceIte] at hEv
          rw [hvf, Except.ok.injEq] at hEv; exact Or.inr hEv.symm
    obtain ⟨htLo, htHi⟩ := affineBounds_sound hLV hStep t hT.1.2 hEnvT vt hvt
    obtain ⟨hfLo, hfHi⟩ := affineBounds_sound hLV hStep f hT.2 hEnvF vf hvf
    have hmt : ∀ v, exprMentionsVar v t = true → exprMentionsVar v (.select c t f) = true :=
      fun v hv => by simp [exprMentionsVar, hv]
    constructor
    · intro af haf
      obtain ⟨x, hx, y, hy, hLvEq, hStEq, hBEq, rfl⟩ := mem_intersectAffine haf
      obtain ⟨hwx, vx, hvx, hleX⟩ := htLo x hx
      obtain ⟨_, vy, hvy, hleY⟩ := hfLo y hy
      have hWfZ : AffineForm.WF lv (.select c t f) ⟨x.lvCoeff, x.stepCoeff, x.base?, min x.offset y.offset⟩ :=
        fun b' hb' => let ⟨h1, h2, h3⟩ := hwx b' hb'; ⟨h1, h2, fun v hv => hmt v (h3 v hv)⟩
      refine ⟨hWfZ, ?_⟩
      unfold AffineForm.eval at hvx hvy ⊢
      cases hbx : x.base? <;> simp only [hbx, ← hBEq, hLvEq, hStEq] at hvx hvy ⊢
      · simp only [Except.ok.injEq] at hvx hvy; subst vx; subst vy
        exact ⟨_, rfl, by rcases hValCase with rfl | rfl <;> omega⟩
      · rename_i b1
        cases hb1 : evalPureInt fnEnv ρ b1 with
        | error _ => simp [hb1, bind, Except.bind] at hvx
        | ok bv1 =>
          simp only [hb1, bind, Except.bind, Except.ok.injEq] at hvx hvy ⊢
          subst vx; subst vy
          exact ⟨_, rfl, by rcases hValCase with rfl | rfl <;> omega⟩
    · intro af haf
      obtain ⟨x, hx, y, hy, hLvEq, hStEq, hBEq, rfl⟩ := mem_intersectAffine haf
      obtain ⟨hwx, vx, hvx, hleX⟩ := htHi x hx
      obtain ⟨_, vy, hvy, hleY⟩ := hfHi y hy
      have hWfZ : AffineForm.WF lv (.select c t f) ⟨x.lvCoeff, x.stepCoeff, x.base?, max x.offset y.offset⟩ :=
        fun b' hb' => let ⟨h1, h2, h3⟩ := hwx b' hb'; ⟨h1, h2, fun v hv => hmt v (h3 v hv)⟩
      refine ⟨hWfZ, ?_⟩
      unfold AffineForm.eval at hvx hvy ⊢
      cases hbx : x.base? <;> simp only [hbx, ← hBEq, hLvEq, hStEq] at hvx hvy ⊢
      · simp only [Except.ok.injEq] at hvx hvy; subst vx; subst vy
        exact ⟨_, rfl, by rcases hValCase with rfl | rfl <;> omega⟩
      · rename_i b1
        cases hb1 : evalPureInt fnEnv ρ b1 with
        | error _ => simp [hb1, bind, Except.bind] at hvx
        | ok bv1 =>
          simp only [hb1, bind, Except.bind, Except.ok.injEq] at hvx hvy ⊢
          subst vx; subst vy
          exact ⟨_, rfl, by rcases hValCase with rfl | rfl <;> omega⟩
  | .not _, _, _, val, hEv => by
    constructor <;> intro af haf <;> (
      obtain ⟨hw, he⟩ := affineExtra_sound (lv := lv) (lvVal := lvVal) hStep hEv haf
      exact ⟨hw, val, he, le_refl _⟩)
  | .intrinsic _ _, _, _, val, hEv => by
    constructor <;> intro af haf <;> (
      obtain ⟨hw, he⟩ := affineExtra_sound (lv := lv) (lvVal := lvVal) hStep hEv haf
      exact ⟨hw, val, he, le_refl _⟩)
  | .bufField _ _, hT, _, _, _ | .constBuf _, hT, _, _, _
  | .letE _ _, hT, _, _, _ | .call _ _, hT, _, _, _ => by
    simp [isTotalArithExpr] at hT

/-! ### Section 5: Derived Static Provers (`constExtentUpperBound`, `proveDisjoint`, `findWarmupShift`) -/

/-- Base affine-pair upper bound `ff > 0` on the extent `hi - lo + 1` of `iv`. -/
def constExtentUpperBoundBase (lv : Var) (step : Expr) (iv : IntervalExpr) : Option Int :=
  match iv.min, iv.max with
  | some loE, some hiE =>
    let los := affineLower lv step loE
    let his := affineUpper lv step hiE
    let cands : List Int := los.flatMap fun la => his.filterMap fun ha =>
      if la.lvCoeff == ha.lvCoeff && optExprBeq la.base? ha.base? then
        let dStep := ha.stepCoeff - la.stepCoeff
        if dStep == 0 then
          some (max 1 (ha.offset - la.offset + 1))
        else
          match step with
          | .const s =>
            if s > 0 then some (max 1 (dStep * s + (ha.offset - la.offset + 1)))
            else none
          | _ => none
      else none
    cands.foldl (fun acc x => match acc with | none => some x | some m => some (min m x)) none
  | _, _ => none

theorem foldl_min_opt_mem_exact :
    ∀ (xs : List Int) (acc : Option Int) (m : Int),
      xs.foldl (fun a x => match a with | none => some x | some k => some (min k x)) acc = some m →
      acc = some m ∨ m ∈ xs
  | [], acc, m, h => by simp only [List.foldl_nil] at h; exact Or.inl h
  | x :: rest, acc, m, h => by
    simp only [List.foldl_cons] at h
    rcases foldl_min_opt_mem_exact rest _ m h with hAcc | hMem
    · cases acc with
      | none => simp only [Option.some.injEq] at hAcc; exact Or.inr (hAcc ▸ List.mem_cons_self)
      | some a =>
        simp only [Option.some.injEq] at hAcc
        by_cases hle : a ≤ x
        · rw [min_eq_left hle] at hAcc; exact Or.inl (by rw [hAcc])
        · rw [min_eq_right (by omega)] at hAcc; exact Or.inr (hAcc ▸ List.mem_cons_self)
    · exact Or.inr (List.mem_cons_of_mem _ hMem)

/-- Soundness of `constExtentUpperBound`: if `constExtentUpperBound lv step iv = some ff`,
    then `ff > 0` and for every valid evaluation of `iv` to `[lo, hi]`, `hi - lo + 1 ≤ ff`. -/
theorem constExtentUpperBoundBase_sound {lv : Var} {step : Expr} {iv : IntervalExpr} {ff : Int}
    (hBnd : constExtentUpperBoundBase lv step iv = some ff) :
    ff > 0 ∧
    ∀ (fnEnv : PureExprEnv) (ρ : Env) (lvVal stepVal lo hi : Int),
      isTotalArithInterval iv = true →
      ρ lv = some (.int lvVal) →
      evalPureInt fnEnv ρ step = .ok stepVal →
      (∀ e, iv.min = some e → ∀ v, exprMentionsVar v e = true → ∃ val : Int, ρ v = some (.int val)) →
      (∀ e, iv.max = some e → ∀ v, exprMentionsVar v e = true → ∃ val : Int, ρ v = some (.int val)) →
      evalPureInterval fnEnv ρ iv = .ok (some lo, some hi) →
      hi - lo + 1 ≤ ff := by
  unfold constExtentUpperBoundBase at hBnd
  cases hMin : iv.min with
  | none => simp [hMin] at hBnd
  | some loE =>
    cases hMax : iv.max with
    | none => simp [hMin, hMax] at hBnd
    | some hiE =>
      simp only [hMin, hMax] at hBnd
      rcases foldl_min_opt_mem_exact _ none ff hBnd with hNone | hMem
      · simp at hNone
      · rw [List.mem_flatMap] at hMem
        rcases hMem with ⟨la, hla, hMem2⟩
        rw [List.mem_filterMap] at hMem2
        rcases hMem2 with ⟨ha, hha, hCand⟩
        split at hCand
        · rename_i hEqC
          simp only [Bool.and_eq_true, beq_iff_eq] at hEqC
          obtain ⟨hLvEq, hBEq⟩ := hEqC
          have hBaseEq := optExprBeq_eq_true_imp hBEq
          split at hCand
          · rename_i hdStep0
            simp only [beq_iff_eq] at hdStep0
            simp only [Option.some.injEq] at hCand; subst ff
            refine ⟨by omega, fun fnEnv ρ lvVal stepVal lo hi hT hLV hStep hEnvLo hEnvHi hEvIv => ?_⟩
            simp only [isTotalArithInterval, hMin, hMax, Bool.and_eq_true] at hT
            unfold evalPureInterval at hEvIv; rw [hMin, hMax] at hEvIv
            cases hEvLo : evalPureInt fnEnv ρ loE with
            | error _ => simp [hEvLo, Except.map, bind, Except.bind] at hEvIv
            | ok vLo =>
              cases hEvHi : evalPureInt fnEnv ρ hiE with
              | error _ => simp [hEvLo, hEvHi, Except.map, bind, Except.bind] at hEvIv
              | ok vHi =>
                simp only [hEvLo, hEvHi, Except.map, bind, Except.bind, Except.ok.injEq, Prod.mk.injEq, Option.some.injEq] at hEvIv
                obtain ⟨rfl, rfl⟩ := hEvIv
                obtain ⟨_, vLa, hvLa, hLeLo⟩ := (affineBounds_sound hLV hStep loE hT.1 (hEnvLo loE rfl) vLo hEvLo).1 la hla
                obtain ⟨_, vHa, hvHa, hLeHi⟩ := (affineBounds_sound hLV hStep hiE hT.2 (hEnvHi hiE rfl) vHi hEvHi).2 ha hha
                unfold AffineForm.eval at hvLa hvHa
                rw [hLvEq, hBaseEq] at hvLa
                cases hb : ha.base? <;> simp only [hb] at hvLa hvHa
                · simp only [Except.ok.injEq] at hvLa hvHa; subst vLa; subst vHa
                  have hStEq : ha.stepCoeff = la.stepCoeff := by omega
                  rw [hStEq] at hLeHi; omega
                · rename_i bE
                  cases hbe : evalPureInt fnEnv ρ bE with
                  | error _ => simp [hbe, bind, Except.bind] at hvLa
                  | ok bv =>
                    simp only [hbe, bind, Except.bind, Except.ok.injEq] at hvLa hvHa
                    subst vLa; subst vHa
                    have hStEq : ha.stepCoeff = la.stepCoeff := by omega
                    rw [hStEq] at hLeHi; omega
          · cases hStC : step with
            | const s =>
              simp only [hStC] at hCand
              split at hCand
              · rename_i hsPos
                simp only [Option.some.injEq] at hCand; subst ff
                refine ⟨by omega, fun fnEnv ρ lvVal stepVal lo hi hT hLV hStep hEnvLo hEnvHi hEvIv => ?_⟩
                rw [evalPureInt_const_ok, Except.ok.injEq] at hStep; subst stepVal
                simp only [isTotalArithInterval, hMin, hMax, Bool.and_eq_true] at hT
                unfold evalPureInterval at hEvIv; rw [hMin, hMax] at hEvIv
                cases hEvLo : evalPureInt fnEnv ρ loE with
                | error _ => simp [hEvLo, Except.map, bind, Except.bind] at hEvIv
                | ok vLo =>
                  cases hEvHi : evalPureInt fnEnv ρ hiE with
                  | error _ => simp [hEvLo, hEvHi, Except.map, bind, Except.bind] at hEvIv
                  | ok vHi =>
                    simp only [hEvLo, hEvHi, Except.map, bind, Except.bind, Except.ok.injEq, Prod.mk.injEq, Option.some.injEq] at hEvIv
                    obtain ⟨rfl, rfl⟩ := hEvIv
                    obtain ⟨_, vLa, hvLa, hLeLo⟩ := (affineBounds_sound hLV (evalPureInt_const_ok fnEnv ρ s) loE hT.1 (hEnvLo loE rfl) vLo hEvLo).1 la (hStC ▸ hla)
                    obtain ⟨_, vHa, hvHa, hLeHi⟩ := (affineBounds_sound hLV (evalPureInt_const_ok fnEnv ρ s) hiE hT.2 (hEnvHi hiE rfl) vHi hEvHi).2 ha (hStC ▸ hha)
                    unfold AffineForm.eval at hvLa hvHa
                    rw [hLvEq, hBaseEq] at hvLa
                    cases hb : ha.base? <;> simp only [hb] at hvLa hvHa
                    · simp only [Except.ok.injEq] at hvLa hvHa; subst vLa; subst vHa
                      have hMulSub : (ha.stepCoeff - la.stepCoeff) * s = ha.stepCoeff * s - la.stepCoeff * s := Int.sub_mul ..
                      omega
                    · rename_i bE
                      cases hbe : evalPureInt fnEnv ρ bE with
                      | error _ => simp [hbe, bind, Except.bind] at hvLa
                      | ok bv =>
                        simp only [hbe, bind, Except.bind, Except.ok.injEq] at hvLa hvHa
                        subst vLa; subst vHa
                        have hMulSub : (ha.stepCoeff - la.stepCoeff) * s = ha.stepCoeff * s - la.stepCoeff * s := Int.sub_mul ..
                        omega
              · simp at hCand
            | var _ | bufField _ _ | constBuf _ | letE _ _ | binOp _ _ _ | not _ | select _ _ _ | intrinsic _ _ | call _ _ =>
              simp [hStC] at hCand
        · simp at hCand

/-- Fuel-bounded recursive extent upper bound that also peels nested empty guards
    (`select c 1 lo .. select c 0 hi`) and interval intersections (`max la lb .. min ha hb`). -/
def constExtentUpperBoundAux : Nat → Var → Expr → IntervalExpr → Option Int
  | 0, lv, step, iv => constExtentUpperBoundBase lv step iv
  | fuel + 1, lv, step, iv =>
    match constExtentUpperBoundBase lv step iv with
    | some ff => some ff
    | none =>
      match iv.min, iv.max with
      | some (.select c1 (.const 1) lo0), some (.select c2 (.const 0) hi0) =>
        if exprBeq c1 c2 then
          constExtentUpperBoundAux fuel lv step ⟨some lo0, some hi0⟩
        else none
      | some (.binOp .max la lb), some (.binOp .min ha hb) =>
        match constExtentUpperBoundAux fuel lv step ⟨some la, some ha⟩ with
        | some ff => some ff
        | none => constExtentUpperBoundAux fuel lv step ⟨some lb, some hb⟩
      | _, _ => none

/-- Find a constant positive upper bound `ff > 0` on the extent `hi - lo + 1` of `iv`,
    returning the smallest provable constant across extracted affine pairs (descending into
    nested empty guards and interval intersections). -/
def constExtentUpperBound (lv : Var) (step : Expr) (iv : IntervalExpr) : Option Int :=
  constExtentUpperBoundAux 8 lv step iv

theorem constExtentUpperBoundAux_sound :
    ∀ (fuel : Nat) {lv : Var} {step : Expr} {iv : IntervalExpr} {ff : Int},
      constExtentUpperBoundAux fuel lv step iv = some ff →
      ff > 0 ∧
      ∀ (fnEnv : PureExprEnv) (ρ : Env) (lvVal stepVal lo hi : Int),
        isTotalArithInterval iv = true →
        ρ lv = some (.int lvVal) →
        evalPureInt fnEnv ρ step = .ok stepVal →
        (∀ e, iv.min = some e → ∀ v, exprMentionsVar v e = true → ∃ val : Int, ρ v = some (.int val)) →
        (∀ e, iv.max = some e → ∀ v, exprMentionsVar v e = true → ∃ val : Int, ρ v = some (.int val)) →
        evalPureInterval fnEnv ρ iv = .ok (some lo, some hi) →
        hi - lo + 1 ≤ ff
  | 0, _, _, _, _, h => constExtentUpperBoundBase_sound h
  | fuel + 1, lv, step, iv, ff, h => by
    unfold constExtentUpperBoundAux at h
    cases hBase : constExtentUpperBoundBase lv step iv with
    | some ff0 =>
      rw [hBase] at h; simp only [Option.some.injEq] at h; subst ff0
      exact constExtentUpperBoundBase_sound hBase
    | none =>
      rw [hBase] at h
      rcases iv with ⟨min?, max?⟩
      dsimp only at h
      split at h
      · rename_i c1 lo0 c2 hi0
        split at h
        · rename_i hEqC
          have hcEq := exprBeq_eq_true_imp hEqC; subst c2
          obtain ⟨hPos, hIH⟩ := constExtentUpperBoundAux_sound fuel h
          refine ⟨hPos, fun fnEnv ρ lvVal stepVal lo hi hT hLV hStep hEnvLo hEnvHi hEvIv => ?_⟩
          simp only [isTotalArithInterval, isTotalArithExpr, Bool.and_eq_true] at hT
          obtain ⟨hLo, hHi⟩ := (evalPureInterval_iff ..).mp hEvIv
          dsimp only [OptEndpointEval] at hLo hHi
          obtain ⟨vc, hvc⟩ := evalPureInt_total_of_intEnv (fnEnv := fnEnv) (ρ := ρ) hT.1.1.1
            (fun v hv => hEnvLo _ rfl v (by simp [exprMentionsVar, hv]))
          rw [evalPureInt_select rfl (isTotalArithExpr_isPure hT.1.2) hvc] at hLo
          rw [evalPureInt_select rfl (isTotalArithExpr_isPure hT.2.2) hvc] at hHi
          by_cases hTr : (vc != 0) = true
          · simp only [hTr, ↓reduceIte, evalPureInt_const_ok, Except.ok.injEq] at hLo hHi
            omega
          · simp only [hTr, Bool.false_eq_true, ↓reduceIte] at hLo hHi
            exact hIH fnEnv ρ lvVal stepVal lo hi
              (by simp [isTotalArithInterval, hT.1.2, hT.2.2]) hLV hStep
              (fun e he v hv => by cases he; exact hEnvLo _ rfl v (by simp [exprMentionsVar, hv]))
              (fun e he v hv => by cases he; exact hEnvHi _ rfl v (by simp [exprMentionsVar, hv]))
              ((evalPureInterval_iff ..).mpr ⟨hLo, hHi⟩)
        · cases h
      · rename_i la lb ha hb
        cases hL : constExtentUpperBoundAux fuel lv step ⟨some la, some ha⟩ with
        | some ff0 =>
          rw [hL] at h; simp only [Option.some.injEq] at h; subst ff0
          obtain ⟨hPos, hIH⟩ := constExtentUpperBoundAux_sound fuel hL
          refine ⟨hPos, fun fnEnv ρ lvVal stepVal lo hi hT hLV hStep hEnvLo hEnvHi hEvIv => ?_⟩
          simp only [isTotalArithInterval, isTotalArithExpr, Bool.and_eq_true] at hT
          obtain ⟨hLo, hHi⟩ := (evalPureInterval_iff ..).mp hEvIv
          dsimp only [OptEndpointEval] at hLo hHi
          obtain ⟨vla, vlb, hvla, _, hLoEq⟩ := evalPureInt_binOp_inv (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr rfl)))))) (isTotalArithExpr_isPure hT.1.2) hLo
          obtain ⟨vha, vhb, hvha, _, hHiEq⟩ := evalPureInt_binOp_inv (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl rfl)))))) (isTotalArithExpr_isPure hT.2.2) hHi
          have hSub := hIH fnEnv ρ lvVal stepVal vla vha
            (by simp [isTotalArithInterval, hT.1.1, hT.2.1]) hLV hStep
            (fun e he v hv => by cases he; exact hEnvLo _ rfl v (by simp [exprMentionsVar, hv]))
            (fun e he v hv => by cases he; exact hEnvHi _ rfl v (by simp [exprMentionsVar, hv]))
            ((evalPureInterval_iff ..).mpr ⟨hvla, hvha⟩)
          simp only [evalIntBinOp] at hLoEq hHiEq
          omega
        | none =>
          rw [hL] at h
          obtain ⟨hPos, hIH⟩ := constExtentUpperBoundAux_sound fuel h
          refine ⟨hPos, fun fnEnv ρ lvVal stepVal lo hi hT hLV hStep hEnvLo hEnvHi hEvIv => ?_⟩
          simp only [isTotalArithInterval, isTotalArithExpr, Bool.and_eq_true] at hT
          obtain ⟨hLo, hHi⟩ := (evalPureInterval_iff ..).mp hEvIv
          dsimp only [OptEndpointEval] at hLo hHi
          obtain ⟨vla, vlb, _, hvlb, hLoEq⟩ := evalPureInt_binOp_inv (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr rfl)))))) (isTotalArithExpr_isPure hT.1.2) hLo
          obtain ⟨vha, vhb, _, hvhb, hHiEq⟩ := evalPureInt_binOp_inv (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl rfl)))))) (isTotalArithExpr_isPure hT.2.2) hHi
          have hSub := hIH fnEnv ρ lvVal stepVal vlb vhb
            (by simp [isTotalArithInterval, hT.1.2, hT.2.2]) hLV hStep
            (fun e he v hv => by cases he; exact hEnvLo _ rfl v (by simp [exprMentionsVar, hv]))
            (fun e he v hv => by cases he; exact hEnvHi _ rfl v (by simp [exprMentionsVar, hv]))
            ((evalPureInterval_iff ..).mpr ⟨hvlb, hvhb⟩)
          simp only [evalIntBinOp] at hLoEq hHiEq
          omega
      · cases h

/-- Soundness of `constExtentUpperBound`: if `constExtentUpperBound lv step iv = some ff`,
    then `ff > 0` and for every valid evaluation of `iv` to `[lo, hi]`, `hi - lo + 1 ≤ ff`. -/
theorem constExtentUpperBound_sound {lv : Var} {step : Expr} {iv : IntervalExpr} {ff : Int}
    (hBnd : constExtentUpperBound lv step iv = some ff) :
    ff > 0 ∧
    ∀ (fnEnv : PureExprEnv) (ρ : Env) (lvVal stepVal lo hi : Int),
      isTotalArithInterval iv = true →
      ρ lv = some (.int lvVal) →
      evalPureInt fnEnv ρ step = .ok stepVal →
      (∀ e, iv.min = some e → ∀ v, exprMentionsVar v e = true → ∃ val : Int, ρ v = some (.int val)) →
      (∀ e, iv.max = some e → ∀ v, exprMentionsVar v e = true → ∃ val : Int, ρ v = some (.int val)) →
      evalPureInterval fnEnv ρ iv = .ok (some lo, some hi) →
      hi - lo + 1 ≤ ff :=
  constExtentUpperBoundAux_sound 8 hBnd

/-- Sound static check that `iv(lv - step)` and `iv(lv)` are strictly disjoint
    (`iv.max(lv - step) < iv.min(lv)`) for every positive `step > 0`. -/
def proveDisjoint (lv : Var) (step : Expr) (iv : IntervalExpr) : Bool :=
  match iv.min, iv.max with
  | some loE, some hiE =>
    let los := affineLower lv step loE
    let his := affineUpper lv step hiE
    los.any fun la => his.any fun ha =>
      if la.lvCoeff == ha.lvCoeff && optExprBeq la.base? ha.base? then
        let coeffStep := ha.stepCoeff - ha.lvCoeff - la.stepCoeff
        let dOff := ha.offset - la.offset
        (coeffStep ≤ 0 && dOff < 0) ||
        (coeffStep < 0 && dOff ≤ 0) ||
        match step with
        | .const s => s > 0 && coeffStep * s + dOff < 0
        | _ => false
      else false
  | _, _ => false

/-- Soundness of `proveDisjoint`: if `proveDisjoint lv step iv = true`, then whenever `step > 0`
    and `iv` evaluates at `lv - step` to `[lo₁, hi₁]` and at `lv` to `[lo₂, hi₂]`, `hi₁ < lo₂`. -/
theorem proveDisjoint_sound {lv : Var} {step : Expr} {iv : IntervalExpr}
    (hDisj : proveDisjoint lv step iv = true)
    {fnEnv : PureExprEnv} {ρ : Env} {lvVal stepVal lo₁ hi₁ lo₂ hi₂ : Int}
    (hT : isTotalArithInterval iv = true)
    (hStepNm : exprMentionsVar lv step = false)
    (hStep : evalPureInt fnEnv ρ step = .ok stepVal) (hStepPos : 0 < stepVal)
    (hEnvLo : ∀ e, iv.min = some e → ∀ v, exprMentionsVar v e = true → v ≠ lv → ∃ val : Int, ρ v = some (.int val))
    (hEnvHi : ∀ e, iv.max = some e → ∀ v, exprMentionsVar v e = true → v ≠ lv → ∃ val : Int, ρ v = some (.int val))
    (hEv1 : evalPureInterval fnEnv (ρ.set lv (.int (lvVal - stepVal))) iv = .ok (some lo₁, some hi₁))
    (hEv2 : evalPureInterval fnEnv (ρ.set lv (.int lvVal)) iv = .ok (some lo₂, some hi₂)) :
    hi₁ < lo₂ := by
  unfold proveDisjoint at hDisj
  cases hMin : iv.min with
  | none => simp [hMin] at hDisj
  | some loE =>
    cases hMax : iv.max with
    | none => simp [hMin, hMax] at hDisj
    | some hiE =>
      simp only [hMin, hMax, List.any_eq_true] at hDisj
      rcases hDisj with ⟨la, hla, ha, hha, hCond⟩
      split at hCond
      · rename_i hEqC
        simp only [Bool.and_eq_true, beq_iff_eq] at hEqC
        obtain ⟨hLvEq, hBEq⟩ := hEqC
        have hBaseEq := optExprBeq_eq_true_imp hBEq
        simp only [isTotalArithInterval, hMin, hMax, Bool.and_eq_true] at hT
        have hEvHi1 : evalPureInt fnEnv (ρ.set lv (.int (lvVal - stepVal))) hiE = .ok hi₁ := by
          unfold evalPureInterval at hEv1; rw [hMin, hMax] at hEv1
          cases h1 : evalPureInt fnEnv (ρ.set lv (.int (lvVal - stepVal))) loE with
          | error _ => simp [h1, Except.map, bind, Except.bind] at hEv1
          | ok _ =>
            cases h2 : evalPureInt fnEnv (ρ.set lv (.int (lvVal - stepVal))) hiE with
            | error _ => simp [h1, h2, Except.map, bind, Except.bind] at hEv1
            | ok v => simp [h1, h2, Except.map, bind, Except.bind] at hEv1; rw [hEv1.2]
        have hEvLo2 : evalPureInt fnEnv (ρ.set lv (.int lvVal)) loE = .ok lo₂ := by
          unfold evalPureInterval at hEv2; rw [hMin, hMax] at hEv2
          cases h1 : evalPureInt fnEnv (ρ.set lv (.int lvVal)) loE with
          | error _ => simp [h1, Except.map, bind, Except.bind] at hEv2
          | ok v =>
            cases h2 : evalPureInt fnEnv (ρ.set lv (.int lvVal)) hiE with
            | error _ => simp [h1, h2, Except.map, bind, Except.bind] at hEv2
            | ok _ => simp [h1, h2, Except.map, bind, Except.bind] at hEv2; rw [hEv2.1]
        have hSt1 : evalPureInt fnEnv (ρ.set lv (.int (lvVal - stepVal))) step = .ok stepVal := by
          rw [evalPureInt_set_nonmention _ _ _ hStepNm]; exact hStep
        have hSt2 : evalPureInt fnEnv (ρ.set lv (.int lvVal)) step = .ok stepVal := by
          rw [evalPureInt_set_nonmention _ _ _ hStepNm]; exact hStep
        have hEnvHi1 : ∀ v, exprMentionsVar v hiE = true → ∃ val : Int, (ρ.set lv (.int (lvVal - stepVal))) v = some (.int val) := by
          intro v hv; by_cases hvl : v = lv
          · subst hvl; exact ⟨lvVal - stepVal, by simp [Env.set]⟩
          · obtain ⟨val, hval⟩ := hEnvHi hiE hMax v hv hvl; exact ⟨val, by rw [Env.set_ne ρ _ hvl]; exact hval⟩
        have hEnvLo2 : ∀ v, exprMentionsVar v loE = true → ∃ val : Int, (ρ.set lv (.int lvVal)) v = some (.int val) := by
          intro v hv; by_cases hvl : v = lv
          · subst hvl; exact ⟨lvVal, by simp [Env.set]⟩
          · obtain ⟨val, hval⟩ := hEnvLo loE hMin v hv hvl; exact ⟨val, by rw [Env.set_ne ρ _ hvl]; exact hval⟩
        obtain ⟨hwHa, vHa, hvHa, hLeHi⟩ :=
          (affineBounds_sound (lvVal := lvVal - stepVal) (by simp [Env.set]) hSt1 hiE hT.2 hEnvHi1 hi₁ hEvHi1).2 ha hha
        obtain ⟨hwLa, vLa, hvLa, hLeLo⟩ :=
          (affineBounds_sound (lvVal := lvVal) (by simp [Env.set]) hSt2 loE hT.1 hEnvLo2 lo₂ hEvLo2).1 la hla
        rw [AffineForm.eval_set_lv hwHa] at hvHa
        rw [AffineForm.eval_set_lv hwLa] at hvLa
        have hDiffLe : vHa - vLa = (ha.stepCoeff - ha.lvCoeff - la.stepCoeff) * stepVal + (ha.offset - la.offset) := by
          unfold AffineForm.eval at hvHa hvLa
          rw [hLvEq, hBaseEq] at hvLa
          cases hb : ha.base? <;> simp only [hb] at hvHa hvLa
          · simp only [Except.ok.injEq] at hvHa hvLa; subst vHa; subst vLa; ring
          · rename_i bE
            cases hbe : evalPureInt fnEnv ρ bE with
            | error _ => simp [hbe, bind, Except.bind] at hvHa
            | ok bv =>
              simp only [hbe, bind, Except.bind, Except.ok.injEq] at hvHa hvLa
              subst vHa; subst vLa; ring
        simp only [Bool.or_eq_true, Bool.and_eq_true, decide_eq_true_eq] at hCond
        rcases hCond with (⟨hc1, hc2⟩ | ⟨hc1, hc2⟩) | hConst
        · have : (ha.stepCoeff - ha.lvCoeff - la.stepCoeff) * stepVal ≤ 0 :=
            Int.mul_nonpos_of_nonpos_of_nonneg hc1 (by omega)
          omega
        · have := Int.mul_le_mul_of_nonneg_right (show ha.stepCoeff - ha.lvCoeff - la.stepCoeff ≤ -1 by omega) (by omega : 0 ≤ stepVal)
          omega
        · cases hStC : step with
          | const s =>
            rw [hStC, evalPureInt_const_ok, Except.ok.injEq] at hStep; subst stepVal
            simp only [hStC, Bool.and_eq_true, decide_eq_true_eq] at hConst
            omega
          | var _ | bufField _ _ | constBuf _ | letE _ _ | binOp _ _ _ | not _ | select _ _ _ | intrinsic _ _ | call _ _ =>
            simp [hStC] at hConst
      · simp at hCond

/-- Find a non-negative warmup shift `newShift ≥ curShift` (when `step = .const s`, `s > 0`)
    such that for ANY `i₀ ≤ origLMin - newShift`, `iv.max(i₀ - s) + 1 ≤ iv.min(i₀)`. -/
def findWarmupShift (lv : Var) (step origLMin : Expr) (curShift : Int) (iv : IntervalExpr) :
    Option Int :=
  match step, iv.min, iv.max with
  | .const s, some loE, some hiE =>
    if s > 0 then
      let los := affineLower lv (.const s) loE
      let his := affineUpper lv (.const s) hiE
      let cands : List Int := his.flatMap fun ha => los.filterMap fun la =>
        if ha.lvCoeff == 1 && ha.base?.isNone &&
           la.lvCoeff == 0 && la.stepCoeff == 0 &&
           optExprBeq la.base? (some origLMin) then
          let needed := (ha.stepCoeff - 1) * s + ha.offset + 1 - la.offset
          some (max curShift (max 0 needed))
        else none
      cands.foldl (fun acc x => match acc with | none => some x | some m => some (min m x)) none
    else none
  | _, _, _ => none

/-- Soundness of `findWarmupShift`: if `findWarmupShift lv step origLMin curShift iv = some sh`,
    then `curShift ≤ sh`, `0 ≤ sh`, and for every `i₀ ≤ origLMinVal - sh`,
    `iv.max(i₀ - s) + 1 ≤ iv.min(i₀)`. -/
theorem findWarmupShift_sound {lv : Var} {step origLMin : Expr} {curShift sh : Int}
    {iv : IntervalExpr} (hWS : findWarmupShift lv step origLMin curShift iv = some sh) :
    curShift ≤ sh ∧ 0 ≤ sh ∧
    ∃ s : Int, step = .const s ∧ s > 0 ∧
      ∀ (fnEnv : PureExprEnv) (ρ : Env) (origLMinVal i₀ prevHi curLo : Int),
        isTotalArithInterval iv = true →
        exprMentionsVar lv origLMin = false →
        evalPureInt fnEnv ρ origLMin = .ok origLMinVal →
        i₀ ≤ origLMinVal - sh →
        (∀ e, iv.min = some e → ∀ v, exprMentionsVar v e = true → v ≠ lv → ∃ val : Int, ρ v = some (.int val)) →
        (∀ e, iv.max = some e → ∀ v, exprMentionsVar v e = true → v ≠ lv → ∃ val : Int, ρ v = some (.int val)) →
        (∀ e, iv.max = some e → evalPureInt fnEnv (ρ.set lv (.int (i₀ - s))) e = .ok prevHi) →
        (∀ e, iv.min = some e → evalPureInt fnEnv (ρ.set lv (.int i₀)) e = .ok curLo) →
        prevHi + 1 ≤ curLo := by
  unfold findWarmupShift at hWS
  cases hSt : step with
  | var _ | bufField _ _ | constBuf _ | letE _ _ | binOp _ _ _ | not _ | select _ _ _ | intrinsic _ _ | call _ _ =>
    simp [hSt] at hWS
  | const s =>
    cases hMin : iv.min with
    | none => simp [hSt, hMin] at hWS
    | some loE =>
      cases hMax : iv.max with
      | none => simp [hSt, hMin, hMax] at hWS
      | some hiE =>
        simp only [hSt, hMin, hMax] at hWS
        split at hWS
        · rename_i hsPos
          rcases foldl_min_opt_mem_exact _ none sh hWS with hNone | hMem
          · simp at hNone
          · rw [List.mem_flatMap] at hMem
            rcases hMem with ⟨ha, hha, hMem2⟩
            rw [List.mem_filterMap] at hMem2
            rcases hMem2 with ⟨la, hla, hCand⟩
            split at hCand
            · rename_i hCond
              simp only [Bool.and_eq_true, beq_iff_eq, Option.isNone_iff_eq_none] at hCond
              obtain ⟨⟨⟨⟨hHaLv, hHaBase⟩, hLaLv⟩, hLaSt⟩, hLaBaseEq⟩ := hCond
              have hLaBase := optExprBeq_eq_true_imp hLaBaseEq
              simp only [Option.some.injEq] at hCand; subst sh
              refine ⟨by omega, by omega, s, rfl, hsPos, ?_⟩
              intro fnEnv ρ origLMinVal i₀ prevHi curLo hT hOrigNm hEvOrig hi₀ hEnvLo hEnvHi hEvPrevHi hEvCurLo
              simp only [isTotalArithInterval, hMin, hMax, Bool.and_eq_true] at hT
              have hEnvHi1 : ∀ v, exprMentionsVar v hiE = true → ∃ val : Int, (ρ.set lv (.int (i₀ - s))) v = some (.int val) := by
                intro v hv; by_cases hvl : v = lv
                · subst hvl; exact ⟨i₀ - s, by simp [Env.set]⟩
                · obtain ⟨val, hval⟩ := hEnvHi hiE rfl v hv hvl; exact ⟨val, by rw [Env.set_ne ρ _ hvl]; exact hval⟩
              have hEnvLo2 : ∀ v, exprMentionsVar v loE = true → ∃ val : Int, (ρ.set lv (.int i₀)) v = some (.int val) := by
                intro v hv; by_cases hvl : v = lv
                · subst hvl; exact ⟨i₀, by simp [Env.set]⟩
                · obtain ⟨val, hval⟩ := hEnvLo loE rfl v hv hvl; exact ⟨val, by rw [Env.set_ne ρ _ hvl]; exact hval⟩
              obtain ⟨_, vHa, hvHa, hLeHi⟩ :=
                (affineBounds_sound (lvVal := i₀ - s) (by simp [Env.set]) (evalPureInt_const_ok ..) hiE hT.2 hEnvHi1 prevHi (hEvPrevHi hiE rfl)).2 ha hha
              obtain ⟨_, vLa, hvLa, hLeLo⟩ :=
                (affineBounds_sound (lvVal := i₀) (by simp [Env.set]) (evalPureInt_const_ok ..) loE hT.1 hEnvLo2 curLo (hEvCurLo loE rfl)).1 la hla
              unfold AffineForm.eval at hvHa hvLa
              rw [hHaBase, hHaLv] at hvHa
              rw [hLaBase, hLaLv, hLaSt] at hvLa
              dsimp only at hvHa hvLa
              rw [evalPureInt_set_nonmention _ _ _ hOrigNm, hEvOrig] at hvLa
              simp only [Except.ok.injEq, bind, Except.bind] at hvHa hvLa
              subst vHa; subst vLa
              have hMul : (ha.stepCoeff - 1) * s = ha.stepCoeff * s - s := by ring
              omega
            · simp at hCand
        · simp at hWS

end Slinky.Builder
