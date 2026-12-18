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
public import Slinky.Builder.Analyze.Valid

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

private theorem isTotalArithExpr_ind {P : Expr → Prop} {e : Expr} (h : isTotalArithExpr e = true)
    (hConst : ∀ k, P (.const k)) (hVar : ∀ v, P (.var v))
    (hBin : ∀ op a b, isTotalArithExpr a = true → isTotalArithExpr b = true → P a → P b → P (.binOp op a b))
    (hNot : ∀ a, isTotalArithExpr a = true → P a → P (.not a))
    (hSel : ∀ c t f, isTotalArithExpr c = true → isTotalArithExpr t = true → isTotalArithExpr f = true →
      P c → P t → P f → P (.select c t f))
    (hAbs : ∀ a, isTotalArithExpr a = true → P a → P (.intrinsic .abs [some a])) : P e :=
  go e h
where go : ∀ e, isTotalArithExpr e = true → P e
  | .const k, _ => hConst k
  | .var v, _ => hVar v
  | .binOp op a b, h => by simp only [isTotalArithExpr, Bool.and_eq_true] at h; exact hBin op a b h.1 h.2 (go a h.1) (go b h.2)
  | .not a, h => hNot a h (go a h)
  | .select c t f, h => by simp only [isTotalArithExpr, Bool.and_eq_true] at h; exact hSel c t f h.1.1 h.1.2 h.2 (go c h.1.1) (go t h.1.2) (go f h.2)
  | .intrinsic fn args, h => by cases fn with
    | abs => match args with | [some a] => exact hAbs a h (go a h) | [] | none :: _ | some _ :: _ :: _ => simp [isTotalArithExpr] at h
    | _ => simp [isTotalArithExpr] at h
  | .bufField _ _, h | .constBuf _, h | .letE _ _, h | .call _ _, h => by simp [isTotalArithExpr] at h

theorem isTotalArithExpr_isPure : ∀ {e : Expr}, isTotalArithExpr e = true → isPureExpr e = true := by
  intro e h; apply isTotalArithExpr_ind h <;> intros <;> simp_all [isPureExpr, isPureIntrinsic, isPureExprOptList]

theorem isTotalArithExpr_noBufField : ∀ {e : Expr}, isTotalArithExpr e = true → exprHasNoBufField e = true := by
  intro e h; apply isTotalArithExpr_ind h <;> intros <;> simp_all [exprHasNoBufField, exprHasNoBufFieldOptList]

/-- Helper: `evalExpr` state-preservation on pure expressions at `{}` (extracting `st' = {}`). -/
theorem evalExpr_pure_empty_state {fnEnv : PureExprEnv} {ρ : Env} {e : Expr} {rv : RuntimeVal} {st' : RuntimeState}
    (hp : isPureExpr e = true) (h : evalExpr fnEnv (fun _ => false) ρ {} e = .ok (rv, st')) : st' = {} := by
  have h1 := evalExpr_of_isPure fnEnv (fun _ => false) (fun _ => false) ρ {} {} e hp
  rw [h] at h1; simp [Except.map] at h1; exact h1

/-- Helper: `evalPureInt` of `.const k` is always `.ok k`. -/
theorem evalPureInt_const_ok (fnEnv : PureExprEnv) (ρ : Env) (k : Int) :
    evalPureInt fnEnv ρ (.const k) = .ok k := evalPureInt_const fnEnv ρ k

/-- Helper: `evalPureInt` of `.var v` when `ρ v = some (.int val)`. -/
theorem evalPureInt_var_ok {fnEnv : PureExprEnv} {ρ : Env} {v : Var} {val : Int}
    (hv : ρ v = some (.int val)) : evalPureInt fnEnv ρ (.var v) = .ok val := by
  simp [evalPureInt, evalPureExpr, evalExpr, hv, Except.map, bind, Except.bind]

/-- Unconditional totality of `evalPureInt` on `isTotalArithExpr` under an integer-bound env. -/
theorem evalPureInt_total_of_intEnv {fnEnv : PureExprEnv} {ρ : Env} :
    ∀ {e : Expr}, isTotalArithExpr e = true →
      (∀ v, exprMentionsVar v e = true → ∃ val : Int, ρ v = some (.int val)) →
      ∃ val : Int, evalPureInt fnEnv ρ e = .ok val := by
  intro e hT; apply isTotalArithExpr_ind hT
  · exact fun k _ => ⟨k, evalPureInt_const_ok fnEnv ρ k⟩
  · exact fun sym hEnv => let ⟨val, hv⟩ := hEnv sym (by simp [exprMentionsVar]); ⟨val, evalPureInt_var_ok hv⟩
  · intro op _ _ _ hb iha ihb hEnv
    obtain ⟨_, hva⟩ := iha fun v hv => hEnv v (by simp [exprMentionsVar, hv])
    obtain ⟨_, hvb⟩ := ihb fun v hv => hEnv v (by simp [exprMentionsVar, hv])
    exact ⟨_, evalPureInt_binOp (isTotalArithExpr_isPure hb) hva hvb⟩
  · intro _ ha iha hEnv
    obtain ⟨va, hva⟩ := iha fun v hv => hEnv v (by simp [exprMentionsVar, hv]); rw [evalPureInt_eq_ok_iff] at hva
    exact ⟨ofBool (!(va != 0)), evalPureInt_eq_ok_iff.mpr (by unfold evalPureExpr; simp only [evalExpr, evalExpr_eq_evalPureExpr (isTotalArithExpr_isPure ha), hva, Except.map, bind, Except.bind, RuntimeVal.isTruthy])⟩
  · intro _ _ _ _ ht hf ihc iht ihf hEnv
    obtain ⟨_, hvc⟩ := ihc fun v hv => hEnv v (by simp [exprMentionsVar, hv])
    obtain ⟨vt, hvt⟩ := iht fun v hv => hEnv v (by simp [exprMentionsVar, hv])
    obtain ⟨vf, hvf⟩ := ihf fun v hv => hEnv v (by simp [exprMentionsVar, hv])
    rw [evalPureInt_select (isTotalArithExpr_isPure ht) (isTotalArithExpr_isPure hf) hvc]
    split <;> [exact ⟨vt, hvt⟩; exact ⟨vf, hvf⟩]
  · intro _ ha iha hEnv
    obtain ⟨va, hva⟩ := iha fun v hv => hEnv v (by simp [exprMentionsVar, exprMentionsVarOptList, hv]); rw [evalPureInt_eq_ok_iff] at hva
    exact ⟨Int.ofNat va.natAbs, evalPureInt_eq_ok_iff.mpr (by unfold evalPureExpr; simp only [evalExpr, evalExpr_eq_evalPureExpr (isTotalArithExpr_isPure ha), hva, Except.map, bind, Except.bind])⟩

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
    ∀ {e : Expr}, isTotalArithExpr e = true → isTotalArithExpr (substVar v repl e) = true := by
  intro e h; apply isTotalArithExpr_ind h <;> intros <;>
    simp [substVar, isTotalArithExpr, *]; split <;> simp [isTotalArithExpr, *]

theorem exprMentionsVar_substVar {v w : Var} {repl : Expr} :
    ∀ (e : Expr), isTotalArithExpr e = true →
      exprMentionsVar w (substVar v repl e) = true →
      (exprMentionsVar w e = true ∧ w ≠ v) ∨ (exprMentionsVar v e = true ∧ exprMentionsVar w repl = true) := by
  intro e hT; apply isTotalArithExpr_ind hT
  · exact fun _ hm => by simp [substVar, exprMentionsVar] at hm
  · intro sym hm; simp only [substVar] at hm; split at hm <;> simp_bool at *
    · exact Or.inr ⟨by simp [exprMentionsVar, *], hm⟩
    · simp only [exprMentionsVar, beq_iff_eq] at hm; subst hm; exact Or.inl ⟨by simp [exprMentionsVar], by grind⟩
  · exact fun _ _ _ _ _ iha ihb hm => by simp only [substVar, exprMentionsVar, Bool.or_eq_true] at hm ⊢; rcases hm with h | h <;> (first | have := iha h | have := ihb h) <;> grind
  · exact fun _ _ iha hm => iha hm
  · exact fun _ _ _ _ _ _ ihc iht ihf hm => by simp only [substVar, exprMentionsVar, Bool.or_eq_true] at hm ⊢; rcases hm with (h | h) | h <;> (first | have := ihc h | have := iht h | have := ihf h) <;> grind
  · exact fun _ _ iha hm => by simp only [substVar, exprMentionsVar, exprMentionsVarOptList, Bool.or_false] at hm ⊢; exact iha hm

theorem substVar_of_not_mentions {v : Var} {repl : Expr} :
    ∀ {e : Expr}, isTotalArithExpr e = true → exprMentionsVar v e = false → substVar v repl e = e := by
  intro e hT; apply isTotalArithExpr_ind hT
  · exact fun _ _ => rfl
  · exact fun sym hnm => by simp only [exprMentionsVar, beq_eq_false_iff_ne] at hnm; simp [substVar, beq_false_of_ne (Ne.symm hnm)]
  · exact fun _ _ _ _ _ iha ihb hnm => by simp only [exprMentionsVar] at hnm; simp_bool at hnm; simp [substVar, iha hnm.1, ihb hnm.2]
  · exact fun _ _ iha hnm => by simp [substVar, iha hnm]
  · exact fun _ _ _ _ _ _ ihc iht ihf hnm => by simp only [exprMentionsVar] at hnm; simp_bool at hnm; simp [substVar, ihc hnm.1.1, iht hnm.1.2, ihf hnm.2]
  · exact fun _ _ iha hnm => by simp only [exprMentionsVar, exprMentionsVarOptList, Bool.or_false] at hnm; simp [substVar, iha hnm]

/-- Exact substitution evaluation lemma for `isTotalArithExpr`:
    evaluating `substVar v repl e` in `ρ` gives the exact same result as evaluating `e` in
    `ρ.set v (.int val)` whenever `evalPureInt fnEnv ρ repl = .ok val`. -/
theorem evalPureExpr_substVar {fnEnv : PureExprEnv} {ρ : Env} {v : Var} {repl : Expr} {val : Int}
    (hReplT : isTotalArithExpr repl = true) (hReplEv : evalPureInt fnEnv ρ repl = .ok val) :
    ∀ {e : Expr}, isTotalArithExpr e = true →
      evalPureExpr fnEnv ρ (substVar v repl e) = evalPureExpr fnEnv (ρ.set v (.int val)) e := by
  have hC : ∀ {a}, isTotalArithExpr a = true → evalPureExpr fnEnv ρ (substVar v repl a) = evalPureExpr fnEnv (ρ.set v (.int val)) a →
      ∀ st, evalExpr fnEnv (fun _ => false) ρ st (substVar v repl a) = evalExpr fnEnv (fun _ => false) (ρ.set v (.int val)) st a :=
    fun ha ih _ => by rw [evalExpr_eq_evalPureExpr (isTotalArithExpr_isPure (isTotalArithExpr_substVar hReplT ha)), evalExpr_eq_evalPureExpr (isTotalArithExpr_isPure ha), ih]
  intro e hT; apply isTotalArithExpr_ind hT
  · exact fun _ => by simp [substVar, evalPureExpr, evalExpr]
  · intro sym; simp only [substVar]; split <;> simp_bool at *
    · subst_vars; rw [evalPureInt_eq_ok_iff.mp hReplEv]; simp [evalPureExpr, evalExpr, Env.set, Except.map]
    · simp [evalPureExpr, evalExpr, Env.set_ne _ _ ‹_›]
  · exact fun _ _ _ ha hb iha ihb => by unfold evalPureExpr; simp only [substVar, evalExpr, hC ha iha]; cases evalExpr fnEnv (fun _ => false) (ρ.set v (.int val)) {} _ <;> simp [bind, Except.bind, hC hb ihb]
  · exact fun _ ha iha => by unfold evalPureExpr; simp only [substVar, evalExpr, hC ha iha]
  · exact fun _ _ _ hc ht hf ihc iht ihf => by unfold evalPureExpr; simp only [substVar, evalExpr, hC hc ihc]; cases evalExpr fnEnv (fun _ => false) (ρ.set v (.int val)) {} _ <;> simp [bind, Except.bind]; split <;> simp [hC ht iht, hC hf ihf]
  · exact fun _ ha iha => by unfold evalPureExpr; simp only [substVar, evalExpr, hC ha iha]

theorem evalPureInt_substVar {fnEnv : PureExprEnv} {ρ : Env} {v : Var} {repl : Expr} {val : Int}
    (hReplT : isTotalArithExpr repl = true) (hReplEv : evalPureInt fnEnv ρ repl = .ok val)
    {e : Expr} (hT : isTotalArithExpr e = true) :
    evalPureInt fnEnv ρ (substVar v repl e) = evalPureInt fnEnv (ρ.set v (.int val)) e := by
  unfold evalPureInt; rw [evalPureExpr_substVar hReplT hReplEv hT]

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
  rcases iv with ⟨lo?, hi?⟩; unfold matchGuardEmpty? at h; dsimp only at h
  split at h <;> [split at h <;> [skip; cases h]; cases h]
  have hEq := exprBeq_eq_true_imp ‹_›; peel_monad at h; rcases h with ⟨rfl, rfl, rfl⟩; subst hEq; rfl

theorem matchEmptyAwareUnion?_spec {iv : IntervalExpr} {la ha lb hb : Expr}
    (h : matchEmptyAwareUnion? iv = some (la, ha, lb, hb)) :
    iv = emptyAwareIntervalUnion ⟨some la, some ha⟩ ⟨some lb, some hb⟩ := by
  rcases iv with ⟨lo?, hi?⟩; unfold matchEmptyAwareUnion? at h; dsimp only at h
  split at h <;> [split at h <;> [skip; cases h]; cases h]
  rename_i hBeqs; simp_bool at hBeqs; obtain ⟨⟨⟨⟨⟨⟨⟨h1, h2⟩, h3⟩, h4⟩, h5⟩, h6⟩, h7⟩, h8⟩ := hBeqs
  peel_monad at h; rcases h with ⟨rfl, rfl, rfl, rfl⟩
  rw [← exprBeq_eq_true_imp h1, ← exprBeq_eq_true_imp h2, exprBeq_eq_true_imp h3, exprBeq_eq_true_imp h4,
    exprBeq_eq_true_imp h5, exprBeq_eq_true_imp h6, exprBeq_eq_true_imp h7, exprBeq_eq_true_imp h8]; rfl

theorem stripEmptyGuardMatch_spec {iv : IntervalExpr} :
    (∀ c lo hi, stripEmptyGuardMatch iv = some (.inl (c, lo, hi)) →
      iv = ⟨some (.select c (.const 1) lo), some (.select c (.const 0) hi)⟩) ∧
    (∀ la ha lb hb, stripEmptyGuardMatch iv = some (.inr (la, ha, lb, hb)) →
      iv = emptyAwareIntervalUnion ⟨some la, some ha⟩ ⟨some lb, some hb⟩) := by
  unfold stripEmptyGuardMatch; refine ⟨fun c lo hi h => ?_, fun la ha lb hb h => ?_⟩
  · cases hg : matchGuardEmpty? iv <;> simp [hg] at h; subst h; exact matchGuardEmpty?_spec hg
  · cases hg : matchGuardEmpty? iv with
    | some _ => simp [hg] at h
    | none => simp only [hg] at h; cases hu : matchEmptyAwareUnion? iv <;> simp [hu] at h; subst h; exact matchEmptyAwareUnion?_spec hu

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
  have ⟨hp, hnb, hm⟩ := h; simp only [isPureExpr, exprHasNoBufField] at hp hnb; simp_bool at hp hnb
  exact ⟨⟨hp.1.1, hnb.1.1, fun v hv => hm v (by simp [exprMentionsVar, hv])⟩,
         ⟨hp.1.2, hnb.1.2, fun v hv => hm v (by simp [exprMentionsVar, hv])⟩,
         ⟨hp.2, hnb.2, fun v hv => hm v (by simp [exprMentionsVar, hv])⟩⟩

private theorem isBoundedInterval_eq_some {iv : IntervalExpr} (h : isBoundedInterval iv = true) : ∃ lo hi, iv = ⟨some lo, some hi⟩ := by
  rcases iv with ⟨_ | lo, _ | hi⟩ <;> simp [isBoundedInterval] at h; exact ⟨lo, hi, rfl⟩

private theorem intervalSafe_mk {P : Var → Prop} {lo hi : Expr} (h1 : ExprSafe P lo) (h2 : ExprSafe P hi) :
    IntervalSafe P ⟨some lo, some hi⟩ := ⟨fun _ h => by cases h; exact h1, fun _ h => by cases h; exact h2⟩

theorem isBoundedInterval_stripEmptyGuardReqAux :
    ∀ (fuel : Nat) (iv : IntervalExpr), isBoundedInterval iv = true → isBoundedInterval (stripEmptyGuardReqAux fuel iv) = true
  | 0, _, hb => hb
  | fuel + 1, iv, hb => by
    unfold stripEmptyGuardReqAux; match stripEmptyGuardMatch iv with
    | none => exact hb
    | some (.inl (_, lo, hi)) => exact isBoundedInterval_stripEmptyGuardReqAux fuel ⟨some lo, some hi⟩ rfl
    | some (.inr (la, ha, lb, hb')) =>
      obtain ⟨_, _, h1⟩ := isBoundedInterval_eq_some (isBoundedInterval_stripEmptyGuardReqAux fuel ⟨some la, some ha⟩ rfl)
      obtain ⟨_, _, h2⟩ := isBoundedInterval_eq_some (isBoundedInterval_stripEmptyGuardReqAux fuel ⟨some lb, some hb'⟩ rfl)
      simp [h1, h2, IntervalExpr.union, isBoundedInterval]

theorem isBoundedInterval_stripEmptyGuardReq (iv : IntervalExpr) (hb : isBoundedInterval iv = true) :
    isBoundedInterval (stripEmptyGuardReq iv) = true := isBoundedInterval_stripEmptyGuardReqAux 16 iv hb

theorem intervalSafe_stripEmptyGuardReqAux {P : Var → Prop} :
    ∀ (fuel : Nat) (iv : IntervalExpr), IntervalSafe P iv → IntervalSafe P (stripEmptyGuardReqAux fuel iv)
  | 0, _, hs => hs
  | fuel + 1, iv, hs => by
    unfold stripEmptyGuardReqAux; match hm : stripEmptyGuardMatch iv with
    | none => exact hs
    | some (.inl (c, lo, hi)) =>
      rw [stripEmptyGuardMatch_spec.1 c lo hi hm] at hs
      exact intervalSafe_stripEmptyGuardReqAux fuel _ (intervalSafe_mk (exprSafe_select_parts (hs.1 _ rfl)).2.2 (exprSafe_select_parts (hs.2 _ rfl)).2.2)
    | some (.inr (la, ha, lb, hb)) =>
      rw [stripEmptyGuardMatch_spec.2 la ha lb hb hm] at hs; simp only [emptyAwareIntervalUnion] at hs
      have hp1 := exprSafe_select_parts (hs.1 _ rfl); have hp2 := exprSafe_select_parts (hs.2 _ rfl)
      exact intervalSafe_union (intervalSafe_stripEmptyGuardReqAux fuel _ (intervalSafe_mk (exprSafe_select_parts hp1.2.2).2.1 (exprSafe_select_parts hp2.2.2).2.1))
        (intervalSafe_stripEmptyGuardReqAux fuel _ (intervalSafe_mk hp1.2.1 hp2.2.1))

theorem intervalSafe_stripEmptyGuardReq {P : Var → Prop} (iv : IntervalExpr) (hs : IntervalSafe P iv) :
    IntervalSafe P (stripEmptyGuardReq iv) := intervalSafe_stripEmptyGuardReqAux 16 iv hs

private theorem evalPureInterval_bounded_iff {fnEnv : PureExprEnv} {ρ : Env} {lo hi : Expr} {oi : Option Int × Option Int} :
    evalPureInterval fnEnv ρ ⟨some lo, some hi⟩ = .ok oi ↔ ∃ vL vH, oi = (some vL, some vH) ∧ evalPureInt fnEnv ρ lo = .ok vL ∧ evalPureInt fnEnv ρ hi = .ok vH := by
  rcases oi with ⟨_ | vL, _ | vH⟩ <;> rw [evalPureInterval_iff] <;> simp [OptEndpointEval]

private theorem evalPureInt_select_pair {fnEnv : PureExprEnv} {ρ : Env} {c t₁ f₁ t₂ f₂ : Expr} {v₁ v₂ : Int}
    (hpc : isPureExpr c = true) (hpt₁ : isPureExpr t₁ = true) (hpf₁ : isPureExpr f₁ = true)
    (hpt₂ : isPureExpr t₂ = true) (hpf₂ : isPureExpr f₂ = true)
    (h1 : evalPureInt fnEnv ρ (.select c t₁ f₁) = .ok v₁) (h2 : evalPureInt fnEnv ρ (.select c t₂ f₂) = .ok v₂) :
    ∃ rc, evalPureExpr fnEnv ρ c = .ok rc ∧
      ((rc.isTruthy = true ∧ evalPureInt fnEnv ρ t₁ = .ok v₁ ∧ evalPureInt fnEnv ρ t₂ = .ok v₂) ∨
       (rc.isTruthy = false ∧ evalPureInt fnEnv ρ f₁ = .ok v₁ ∧ evalPureInt fnEnv ρ f₂ = .ok v₂)) := by
  have hMap : ∀ (x : Except EvalError RuntimeVal) (s : RuntimeState), (x.map (·, s)).map Prod.fst = x := fun x _ => by cases x <;> rfl
  rw [evalPureInt_eq_ok_iff] at h1 h2; unfold evalPureExpr at h1 h2
  simp only [evalExpr, evalExpr_eq_evalPureExpr hpc, bind, Except.bind] at h1 h2
  cases hrc : evalPureExpr fnEnv ρ c with
  | error _ => simp [hrc, Except.map] at h1
  | ok rc =>
    have hOk : Except.map (·, ({} : RuntimeState)) (.ok rc : Except EvalError RuntimeVal) = .ok (rc, {}) := rfl
    simp only [hrc, hOk] at h1 h2; refine ⟨rc, rfl, ?_⟩
    cases hTr : rc.isTruthy <;> simp only [hTr, Bool.false_eq_true, ↓reduceIte, evalExpr_eq_evalPureExpr hpt₁, evalExpr_eq_evalPureExpr hpt₂, evalExpr_eq_evalPureExpr hpf₁, evalExpr_eq_evalPureExpr hpf₂, hMap] at h1 h2 <;>
      [exact Or.inr ⟨rfl, evalPureInt_eq_ok_iff.mpr h1, evalPureInt_eq_ok_iff.mpr h2⟩; exact Or.inl ⟨rfl, evalPureInt_eq_ok_iff.mpr h1, evalPureInt_eq_ok_iff.mpr h2⟩]

private theorem optIntervalSubset_bounds {l₁ h₁ l₂ h₂ : Int} (hl : l₂ ≤ l₁) (hh : h₁ ≤ h₂) : OptIntervalSubset (some l₁, some h₁) (some l₂, some h₂) :=
  Or.inr ⟨fun _ h => by cases h; exact ⟨l₁, rfl, hl⟩, fun _ h => by cases h; exact ⟨h₁, rfl, hh⟩⟩

/-- `stripEmptyGuardReqAux` is always a semantic superset of `iv` whenever both evaluate. -/
theorem stripEmptyGuardReqAux_superset {fnEnv : PureExprEnv} {ρ : Env} :
    ∀ (fuel : Nat) (iv : IntervalExpr), IntervalSafe (fun _ => True) iv → ∀ oi oi',
      evalPureInterval fnEnv ρ iv = .ok oi → evalPureInterval fnEnv ρ (stripEmptyGuardReqAux fuel iv) = .ok oi' → OptIntervalSubset oi oi'
  | 0, _, _, _, _, hEv1, hEv2 => by rw [stripEmptyGuardReqAux, hEv1, Except.ok.injEq] at hEv2; subst hEv2; exact optIntervalSubset_refl _
  | fuel + 1, iv, hSafe, oi, oi', hEv1, hEv2 => by
    unfold stripEmptyGuardReqAux at hEv2; match hm : stripEmptyGuardMatch iv with
    | none => simp only [hm] at hEv2; rw [hEv1, Except.ok.injEq] at hEv2; subst hEv2; exact optIntervalSubset_refl _
    | some (.inl (c, lo, hi)) =>
      simp only [hm] at hEv2; have hEq := stripEmptyGuardMatch_spec.1 c lo hi hm; subst hEq
      have hp1 := exprSafe_select_parts (hSafe.1 _ rfl); have hp2 := exprSafe_select_parts (hSafe.2 _ rfl)
      obtain ⟨vL, vH, rfl, hL0, hH0⟩ := evalPureInterval_bounded_iff.mp hEv1
      obtain ⟨_, _, ⟨_, hL, hH⟩ | ⟨_, hL, hH⟩⟩ := evalPureInt_select_pair hp1.1.1 rfl hp1.2.2.1 rfl hp2.2.2.1 hL0 hH0
      · rw [evalPureInt_const_ok, Except.ok.injEq] at hL hH; subst hL hH; exact optIntervalSubset_empty _
      · exact stripEmptyGuardReqAux_superset fuel _ (intervalSafe_mk hp1.2.2 hp2.2.2) _ _ (evalPureInterval_bounded_iff.mpr ⟨vL, vH, rfl, hL, hH⟩) hEv2
    | some (.inr (la, ha, lb, hb)) =>
      simp only [hm] at hEv2; have hEq := stripEmptyGuardMatch_spec.2 la ha lb hb hm; subst hEq
      simp only [emptyAwareIntervalUnion] at hSafe hEv1
      have hp1 := exprSafe_select_parts (hSafe.1 _ rfl); have hp2 := exprSafe_select_parts (hSafe.2 _ rfl)
      have hp1f := exprSafe_select_parts hp1.2.2; have hp2f := exprSafe_select_parts hp2.2.2
      have hSafeA := intervalSafe_mk hp1f.2.1 hp2f.2.1; have hSafeB := intervalSafe_mk hp1.2.1 hp2.2.1
      obtain ⟨x1, y1, hSA⟩ := isBoundedInterval_eq_some (isBoundedInterval_stripEmptyGuardReqAux fuel ⟨some la, some ha⟩ rfl)
      obtain ⟨x2, y2, hSB⟩ := isBoundedInterval_eq_some (isBoundedInterval_stripEmptyGuardReqAux fuel ⟨some lb, some hb⟩ rfl)
      have hSafeSB := intervalSafe_stripEmptyGuardReqAux fuel ⟨some lb, some hb⟩ hSafeB; rw [hSB] at hSafeSB
      rw [hSA, hSB] at hEv2; obtain ⟨vMin, vMax, rfl, hMin, hMax⟩ := evalPureInterval_bounded_iff.mp hEv2
      obtain ⟨vx1, vx2, hvx1, hvx2, hvMinEq⟩ := evalPureInt_binOp_inv (by simp) (hSafeSB.1 x2 rfl).1 hMin
      obtain ⟨vy1, vy2, hvy1, hvy2, hvMaxEq⟩ := evalPureInt_binOp_inv (by simp) (hSafeSB.2 y2 rfl).1 hMax
      simp only [evalIntBinOp] at hvMinEq hvMaxEq
      have hEvSA := hSA ▸ evalPureInterval_bounded_iff.mpr ⟨vx1, vy1, rfl, hvx1, hvy1⟩
      have hEvSB := hSB ▸ evalPureInterval_bounded_iff.mpr ⟨vx2, vy2, rfl, hvx2, hvy2⟩
      obtain ⟨vL1, vH1, rfl, hL0, hH0⟩ := evalPureInterval_bounded_iff.mp hEv1
      obtain ⟨raE, hraE, ⟨_, hL1, hH1⟩ | ⟨hFa, hL1, hH1⟩⟩ := evalPureInt_select_pair hp1.1.1 hp1.2.1.1 hp1.2.2.1 hp2.2.1.1 hp2.2.2.1 hL0 hH0
      · exact optIntervalSubset_trans (stripEmptyGuardReqAux_superset fuel _ hSafeB _ _ (evalPureInterval_bounded_iff.mpr ⟨vL1, vH1, rfl, hL1, hH1⟩) hEvSB) (optIntervalSubset_bounds (by omega) (by omega))
      · obtain ⟨rbE, hrbE, ⟨_, hL2, hH2⟩ | ⟨hFb, hL2, hH2⟩⟩ := evalPureInt_select_pair hp1f.1.1 hp1f.2.1.1 hp1f.2.2.1 hp2f.2.1.1 hp2f.2.2.1 hL1 hH1
        · exact optIntervalSubset_trans (stripEmptyGuardReqAux_superset fuel _ hSafeA _ _ (evalPureInterval_bounded_iff.mpr ⟨vL1, vH1, rfl, hL2, hH2⟩) hEvSA) (optIntervalSubset_bounds (by omega) (by omega))
        · obtain ⟨vla, vlb, hvla, hvlb, hL1Eq⟩ := evalPureInt_binOp_inv (by simp) hp1.2.1.1 hL2
          obtain ⟨vha, vhb, hvha, hvhb, hH1Eq⟩ := evalPureInt_binOp_inv (by simp) hp2.2.1.1 hH2
          have hLtA := evalPureInt_eq_ok_iff.mp (evalPureInt_binOp (op := .lt) hp1f.2.1.1 hvha hvla)
          have hLtB := evalPureInt_eq_ok_iff.mp (evalPureInt_binOp (op := .lt) hp1.2.1.1 hvhb hvlb)
          simp only [Expr.lt] at hraE hrbE; rw [hraE, Except.ok.injEq] at hLtA; rw [hrbE, Except.ok.injEq] at hLtB
          have hANe : ¬(vha < vla) := by rw [hLtA] at hFa; simp [RuntimeVal.isTruthy, evalIntBinOp, ofBool] at hFa; omega
          have hBNe : ¬(vhb < vlb) := by rw [hLtB] at hFb; simp [RuntimeVal.isTruthy, evalIntBinOp, ofBool] at hFb; omega
          have hSubA := optIntervalSubset_trans (stripEmptyGuardReqAux_superset fuel _ hSafeA _ _ (evalPureInterval_bounded_iff.mpr ⟨vla, vha, rfl, hvla, hvha⟩) hEvSA) (optIntervalSubset_bounds (l₂ := vMin) (h₂ := vMax) (by omega) (by omega))
          have hSubB := optIntervalSubset_trans (stripEmptyGuardReqAux_superset fuel _ hSafeB _ _ (evalPureInterval_bounded_iff.mpr ⟨vlb, vhb, rfl, hvlb, hvhb⟩) hEvSB) (optIntervalSubset_bounds (l₂ := vMin) (h₂ := vMax) (by omega) (by omega))
          have hU := optIntervalEmptyAwareUnion_subset_bounded hSubA hSubB
          rw [hL1Eq, hH1Eq]; simpa only [optIntervalEmptyAwareUnion, hANe, hBNe, ↓reduceIte, evalIntBinOp] using hU

theorem stripEmptyGuardReq_superset {fnEnv : PureExprEnv} {ρ : Env} (iv : IntervalExpr) (hSafe : IntervalSafe (fun _ => True) iv)
    {oi oi' : Option Int × Option Int} (hEv1 : evalPureInterval fnEnv ρ iv = .ok oi)
    (hEv2 : evalPureInterval fnEnv ρ (stripEmptyGuardReq iv) = .ok oi') : OptIntervalSubset oi oi' :=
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

private theorem intEnv_set {ρ : Env} {lv : Var} {x : Int} {e : Expr}
    (hEnv : ∀ v, exprMentionsVar v e = true → v ≠ lv → ∃ val : Int, ρ v = some (.int val)) :
    ∀ v, exprMentionsVar v e = true → ∃ val : Int, (ρ.set lv (.int x)) v = some (.int val) := fun v hv =>
  if hvl : v = lv then ⟨x, by simp [hvl, Env.set]⟩ else let ⟨val, hval⟩ := hEnv v hv hvl; ⟨val, by rw [Env.set_ne _ _ hvl]; exact hval⟩

private theorem mul_mono_pair {y₁ y₂ c : Int} {d i : Bool} (hd : d = true → y₁ ≤ y₂) (hi : i = true → y₂ ≤ y₁) :
    ((if c ≥ 0 then d else i) = true → c * y₁ ≤ c * y₂) ∧ ((if c ≥ 0 then i else d) = true → c * y₂ ≤ c * y₁) := by
  constructor <;> intro h <;> (split at h <;> first | exact Int.mul_le_mul_of_nonneg_left (hd h) ‹_› | exact Int.mul_le_mul_of_nonneg_left (hi h) ‹_› | exact Int.mul_le_mul_of_nonpos_left (by omega) (hi h) | exact Int.mul_le_mul_of_nonpos_left (by omega) (hd h))

/-- Unpack `evalPureInt fnEnv ρ (.binOp op a b) = .ok res` for `isTotalArithExpr` operands. -/
theorem evalPureInt_binOp_unpack {fnEnv : PureExprEnv} {ρ : Env} {op : BinOp} {a b : Expr} {res : Int}
    (haT : isTotalArithExpr a = true) (hbT : isTotalArithExpr b = true)
    (hEnvA : ∀ v, exprMentionsVar v a = true → ∃ val : Int, ρ v = some (.int val))
    (hEnvB : ∀ v, exprMentionsVar v b = true → ∃ val : Int, ρ v = some (.int val))
    (hEv : evalPureInt fnEnv ρ (.binOp op a b) = .ok res) :
    ∃ va vb : Int, evalPureInt fnEnv ρ a = .ok va ∧ evalPureInt fnEnv ρ b = .ok vb ∧ res = evalIntBinOp op va vb := by
  obtain ⟨va, hva⟩ := evalPureInt_total_of_intEnv (fnEnv := fnEnv) (ρ := ρ) haT hEnvA
  obtain ⟨vb, hvb⟩ := evalPureInt_total_of_intEnv (fnEnv := fnEnv) (ρ := ρ) hbT hEnvB
  rw [evalPureInt_binOp (op := op) (isTotalArithExpr_isPure hbT) hva hvb, Except.ok.injEq] at hEv; exact ⟨va, vb, hva, hvb, hEv.symm⟩

/-- Soundness of `isMonoNonDec` and `isMonoNonInc`. -/
theorem evalPureInt_isMono {fnEnv : PureExprEnv} {ρ : Env} {lv : Var} {x₁ x₂ : Int} (hx : x₁ ≤ x₂) :
    ∀ (e : Expr), isTotalArithExpr e = true →
      (∀ v, exprMentionsVar v e = true → v ≠ lv → ∃ val : Int, ρ v = some (.int val)) → ∀ v₁ v₂ : Int,
      evalPureInt fnEnv (ρ.set lv (.int x₁)) e = .ok v₁ → evalPureInt fnEnv (ρ.set lv (.int x₂)) e = .ok v₂ →
      (isMonoNonDec lv e = true → v₁ ≤ v₂) ∧ (isMonoNonInc lv e = true → v₂ ≤ v₁)
  | .const _, _, _, _, _, h1, h2 => by rw [evalPureInt_const_ok, Except.ok.injEq] at h1 h2; omega
  | .var sym, _, _, _, _, h1, h2 => by
    by_cases hEq : sym = lv
    · subst hEq; simp only [evalPureInt_var_ok (Env.set_same ..), Except.ok.injEq] at h1 h2; subst h1 h2
      exact ⟨fun _ => hx, fun h => by simp [isMonoNonInc] at h⟩
    · rw [evalPureInt_set_nonmention _ _ _ (by simp [exprMentionsVar, beq_false_of_ne (Ne.symm hEq)])] at h1 h2; rw [h1, Except.ok.injEq] at h2; omega
  | .binOp op a b, hT, hEnv, v₁, v₂, h1, h2 => by
    simp only [isTotalArithExpr, Bool.and_eq_true] at hT
    have hEnvA := fun v (hv : exprMentionsVar v a = true) => hEnv v (by simp [exprMentionsVar, hv])
    have hEnvB := fun v (hv : exprMentionsVar v b = true) => hEnv v (by simp [exprMentionsVar, hv])
    obtain ⟨va1, vb1, hva1, hvb1, hv1Eq⟩ := evalPureInt_binOp_unpack hT.1 hT.2 (intEnv_set hEnvA) (intEnv_set hEnvB) h1
    obtain ⟨va2, vb2, hva2, hvb2, hv2Eq⟩ := evalPureInt_binOp_unpack hT.1 hT.2 (intEnv_set hEnvA) (intEnv_set hEnvB) h2
    obtain ⟨haDec, haInc⟩ := evalPureInt_isMono hx a hT.1 hEnvA va1 va2 hva1 hva2
    obtain ⟨hbDec, hbInc⟩ := evalPureInt_isMono hx b hT.2 hEnvB vb1 vb2 hvb1 hvb2
    have hFb : isMonoNonDec lv (.binOp op a b) = !exprMentionsVar lv (.binOp op a b) ∧
        isMonoNonInc lv (.binOp op a b) = !exprMentionsVar lv (.binOp op a b) →
        (isMonoNonDec lv (.binOp op a b) = true → v₁ ≤ v₂) ∧ (isMonoNonInc lv (.binOp op a b) = true → v₂ ≤ v₁) := fun ⟨h1', h2'⟩ => by
      rw [h1', h2']; constructor <;> intro hnm <;> (simp_bool at hnm; rw [evalPureInt_set_nonmention _ _ _ hnm] at h1 h2; rw [h1, Except.ok.injEq] at h2; omega)
    cases op with
    | add | min | max | sub =>
      constructor <;> intro hM <;> (
        simp only [isMonoNonDec, isMonoNonInc, Bool.and_eq_true] at hM; rw [hv1Eq, hv2Eq]; simp only [evalIntBinOp]
        first | (have := haDec hM.1; have := hbDec hM.2; omega) | (have := haInc hM.1; have := hbInc hM.2; omega)
              | (have := haDec hM.1; have := hbInc hM.2; omega) | (have := haInc hM.1; have := hbDec hM.2; omega))
    | mul =>
      by_cases hbC : ∃ c, b = .const c
      · rcases hbC with ⟨c, rfl⟩; rw [evalPureInt_const_ok, Except.ok.injEq] at hvb1 hvb2; subst vb1 vb2
        rw [hv1Eq, hv2Eq]; simp only [isMonoNonDec, isMonoNonInc, evalIntBinOp, Int.mul_comm _ c]; exact mul_mono_pair haDec haInc
      · by_cases haC : ∃ c, a = .const c
        · rcases haC with ⟨c, rfl⟩; rw [evalPureInt_const_ok, Except.ok.injEq] at hva1 hva2; subst va1 va2
          have hEqM : isMonoNonDec lv (.binOp .mul (.const c) b) = (if c ≥ 0 then isMonoNonDec lv b else isMonoNonInc lv b) ∧
              isMonoNonInc lv (.binOp .mul (.const c) b) = (if c ≥ 0 then isMonoNonInc lv b else isMonoNonDec lv b) := by
            cases b with | const c' => exact absurd ⟨c', rfl⟩ hbC | _ => exact ⟨rfl, rfl⟩
          rw [hEqM.1, hEqM.2, hv1Eq, hv2Eq]; simp only [evalIntBinOp]; exact mul_mono_pair hbDec hbInc
        · exact hFb (by cases b with | const c' => exact absurd ⟨c', rfl⟩ hbC | _ => cases a with | const c' => exact absurd ⟨c', rfl⟩ haC | _ => exact ⟨rfl, rfl⟩)
    | div =>
      by_cases hbC : ∃ c, b = .const c
      · rcases hbC with ⟨c, rfl⟩; rw [evalPureInt_const_ok, Except.ok.injEq] at hvb1 hvb2; subst vb1 vb2
        constructor <;> intro hM <;> (
          simp only [isMonoNonDec, isMonoNonInc] at hM; simp_bool at hM
          rcases hM with ⟨hc, hm⟩ | hnm
          · rw [hv1Eq, hv2Eq]; simp only [evalIntBinOp]; first | exact slinkyDiv_mono (haDec hm) hc | exact slinkyDiv_mono (haInc hm) hc
          · rw [evalPureInt_set_nonmention _ _ _ hnm] at h1 h2; rw [h1, Except.ok.injEq] at h2; omega)
      · exact hFb (by cases b with | const c' => exact absurd ⟨c', rfl⟩ hbC | _ => exact ⟨rfl, rfl⟩)
    | mod | eq | ne | lt | le | and | or => exact hFb ⟨rfl, rfl⟩
  | .not _, _, _, _, _, h1, h2 | .select _ _ _, _, _, _, _, h1, h2 | .intrinsic _ _, _, _, _, _, h1, h2 => by
    constructor <;> intro hM <;> (simp only [isMonoNonDec, isMonoNonInc, Bool.not_eq_true'] at hM; rw [evalPureInt_set_nonmention _ _ _ hM] at h1 h2; rw [h1, Except.ok.injEq] at h2; omega)
  | .bufField _ _, hT, _, _, _, _, _ | .constBuf _, hT, _, _, _, _, _ | .letE _ _, hT, _, _, _, _, _ | .call _ _, hT, _, _, _, _, _ => by simp [isTotalArithExpr] at hT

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

/-- Exact Euclidean division distribution when `c > 0` divides `a`. -/
theorem slinkyDiv_add_exact {a b c : Int} (hc : 0 < c) (hdvd : a % c = 0) :
    slinkyDiv (a + b) c = a / c + slinkyDiv b c := by
  have hne : c ≠ 0 := by omega
  rw [slinkyDiv_eq_ediv _ hne, slinkyDiv_eq_ediv _ hne]
  have ha : a = c * (a / c) := by have := Int.mul_ediv_add_emod a c; omega
  rw [show a + b = b + c * (a / c) by omega, Int.add_mul_ediv_left b (a / c) hne]; omega

/-- Well-formedness predicate for an `AffineForm` extracted from `e`. -/
def AffineForm.WF (lv : Var) (e : Expr) (af : AffineForm) : Prop :=
  ∀ b, af.base? = some b →
    isTotalArithExpr b = true ∧ exprMentionsVar lv b = false ∧
    ∀ v, exprMentionsVar v b = true → exprMentionsVar v e = true

private theorem affineEval_ok_iff {fnEnv : PureExprEnv} {ρ : Env} {lvVal stepVal v : Int} {af : AffineForm} :
    af.eval fnEnv ρ lvVal stepVal = .ok v ↔ match af.base? with
      | none => v = af.lvCoeff * lvVal + af.stepCoeff * stepVal + af.offset
      | some b => ∃ bv, evalPureInt fnEnv ρ b = .ok bv ∧ v = af.lvCoeff * lvVal + af.stepCoeff * stepVal + bv + af.offset := by
  unfold AffineForm.eval; cases af.base? with | none => simp [eq_comm] | some b => cases h : evalPureInt fnEnv ρ b <;> simp [h, bind, Except.bind, eq_comm]

private theorem affineWF_mono {lv : Var} {a e : Expr} {af : AffineForm}
    (h : ∀ v, exprMentionsVar v a = true → exprMentionsVar v e = true) (hw : af.WF lv a) : af.WF lv e :=
  fun b hb => let ⟨h1, h2, h3⟩ := hw b hb; ⟨h1, h2, fun v hv => h v (h3 v hv)⟩

theorem AffineForm.eval_set_lv {fnEnv : PureExprEnv} {ρ : Env} {lv : Var} {e : Expr}
    {lvVal lvVal' stepVal : Int} {af : AffineForm} (hWf : af.WF lv e) :
    af.eval fnEnv (ρ.set lv (.int lvVal')) lvVal stepVal = af.eval fnEnv ρ lvVal stepVal := by
  unfold AffineForm.eval; cases hb : af.base? with | none => rfl | some b => dsimp only; rw [evalPureInt_set_nonmention _ _ _ (hWf b hb).2.1]

theorem mem_combineAffine {f : AffineForm → AffineForm → Option AffineForm}
    {xs ys : List AffineForm} {z : AffineForm} (h : z ∈ combineAffine f xs ys) :
    ∃ x ∈ xs, ∃ y ∈ ys, f x y = some z := by
  simpa only [List.mem_flatMap, List.mem_filterMap] using List.mem_of_mem_take h

theorem mem_intersectAffine {mergeOff : Int → Int → Int}
    {xs ys : List AffineForm} {z : AffineForm} (h : z ∈ intersectAffine mergeOff xs ys) :
    ∃ x ∈ xs, ∃ y ∈ ys,
      x.lvCoeff = y.lvCoeff ∧ x.stepCoeff = y.stepCoeff ∧ x.base? = y.base? ∧
      z = ⟨x.lvCoeff, x.stepCoeff, x.base?, mergeOff x.offset y.offset⟩ := by
  obtain ⟨x, hx, y, hy, hfz⟩ := by simpa only [List.mem_flatMap, List.mem_filterMap] using List.mem_of_mem_take h
  split at hfz <;> [skip; cases hfz]; rename_i hc; simp_bool at hc; cases hfz
  exact ⟨x, hx, y, hy, hc.1.1, hc.1.2, optExprBeq_eq_true_imp hc.2, rfl⟩

/-- Helper lemmas for `AffineForm` combinators. -/
theorem affineAdd_eval {fnEnv : PureExprEnv} {ρ : Env} {lvVal stepVal : Int}
    {x y z : AffineForm} {vx vy : Int} (hAdd : AffineForm.add? x y = some z)
    (hx : x.eval fnEnv ρ lvVal stepVal = .ok vx) (hy : y.eval fnEnv ρ lvVal stepVal = .ok vy) :
    z.eval fnEnv ρ lvVal stepVal = .ok (vx + vy) := by
  unfold AffineForm.add? at hAdd; rw [affineEval_ok_iff] at hx hy ⊢
  cases hbx : x.base? <;> cases hby : y.base? <;> simp only [hbx, hby] at hAdd hx hy <;> cases hAdd
  · subst hx hy; ring
  · rcases hy with ⟨bv, hbv, rfl⟩; subst hx; exact ⟨bv, hbv, by ring⟩
  · rcases hx with ⟨bv, hbv, rfl⟩; subst hy; exact ⟨bv, hbv, by ring⟩

theorem affineSub_eval {fnEnv : PureExprEnv} {ρ : Env} {lvVal stepVal : Int} {x y z : AffineForm} {vx vy : Int}
    (hSub : AffineForm.sub? x y = some z) (hx : x.eval fnEnv ρ lvVal stepVal = .ok vx) (hy : y.eval fnEnv ρ lvVal stepVal = .ok vy) :
    z.eval fnEnv ρ lvVal stepVal = .ok (vx - vy) := by
  unfold AffineForm.sub? at hSub; rw [affineEval_ok_iff] at hx hy ⊢
  cases hbx : x.base? <;> cases hby : y.base? <;> simp only [hbx, hby] at hSub hx hy <;> try cases hSub
  · subst hx hy; ring
  · rcases hx with ⟨bv, hbv, rfl⟩; subst hy; exact ⟨bv, hbv, by ring⟩
  · split at hSub <;> [skip; cases hSub]; have := exprBeq_eq_true_imp ‹_›; subst this; cases hSub
    rcases hx with ⟨_, hbv, rfl⟩; rcases hy with ⟨_, hbv', rfl⟩; rw [hbv, Except.ok.injEq] at hbv'; subst hbv'; dsimp only; ring

theorem affineScale_eval {fnEnv : PureExprEnv} {ρ : Env} {lvVal stepVal : Int} {c : Int} {x z : AffineForm} {vx : Int}
    (hSc : AffineForm.scale? c x = some z) (hx : x.eval fnEnv ρ lvVal stepVal = .ok vx) :
    z.eval fnEnv ρ lvVal stepVal = .ok (c * vx) := by
  unfold AffineForm.scale? at hSc; rw [affineEval_ok_iff] at hx ⊢
  cases hbx : x.base? <;> simp only [hbx] at hSc hx
  · cases hSc; subst hx; dsimp only; ring
  · split at hSc
    · simp_bool at *; subst ‹c = 0›; cases hSc; dsimp only; ring
    · split at hSc <;> [skip; cases hSc]; simp_bool at *; subst ‹c = 1›; cases hSc
      rcases hx with ⟨bv, hbv, rfl⟩; simp only [hbx]; exact ⟨bv, hbv, by ring⟩

theorem affineDivPos_eval {fnEnv : PureExprEnv} {ρ : Env} {lvVal stepVal : Int} {c : Int} {x z : AffineForm} {vx : Int}
    (hDv : AffineForm.divPos? c x = some z) (hx : x.eval fnEnv ρ lvVal stepVal = .ok vx) :
    z.eval fnEnv ρ lvVal stepVal = .ok (slinkyDiv vx c) := by
  unfold AffineForm.divPos? at hDv; split at hDv <;> [skip; cases hDv]
  rename_i hCond; simp_bool at hCond; rw [Option.isNone_iff_eq_none] at hCond
  obtain ⟨⟨⟨hcPos, hbx⟩, hLvMod⟩, hStMod⟩ := hCond; cases hDv
  rw [affineEval_ok_iff] at hx ⊢; rw [hbx] at hx; subst hx; dsimp only
  have h3 : x.lvCoeff * lvVal + x.stepCoeff * stepVal = c * (x.lvCoeff / c * lvVal + x.stepCoeff / c * stepVal) := by
    have := Int.mul_ediv_add_emod x.lvCoeff c; have := Int.mul_ediv_add_emod x.stepCoeff c; grind
  rw [slinkyDiv_add_exact hcPos (by rw [h3, Int.mul_emod_right]), h3, Int.mul_ediv_cancel_left _ (by omega)]

theorem affineAdd_wf {lv : Var} {e a b : Expr} {x y z : AffineForm}
    (hma : ∀ v, exprMentionsVar v a = true → exprMentionsVar v e = true) (hmb : ∀ v, exprMentionsVar v b = true → exprMentionsVar v e = true)
    (hwx : x.WF lv a) (hwy : y.WF lv b) (hAdd : AffineForm.add? x y = some z) : z.WF lv e := by
  unfold AffineForm.add? at hAdd
  cases hbx : x.base? <;> cases hby : y.base? <;> simp only [hbx, hby] at hAdd <;> cases hAdd <;>
    intro _ h <;> cases h <;> first | exact affineWF_mono hmb hwy _ hby | exact affineWF_mono hma hwx _ hbx

theorem affineSub_wf {lv : Var} {e a : Expr} {x y z : AffineForm}
    (hma : ∀ v, exprMentionsVar v a = true → exprMentionsVar v e = true) (hwx : x.WF lv a) (hSub : AffineForm.sub? x y = some z) : z.WF lv e := by
  unfold AffineForm.sub? at hSub
  cases hbx : x.base? <;> cases hby : y.base? <;> simp only [hbx, hby] at hSub <;>
    (try split at hSub) <;> cases hSub <;> intro _ h <;> cases h; exact affineWF_mono hma hwx _ hbx

theorem affineScale_wf {lv : Var} {e a : Expr} {c : Int} {x z : AffineForm}
    (hma : ∀ v, exprMentionsVar v a = true → exprMentionsVar v e = true) (hwx : x.WF lv a) (hSc : AffineForm.scale? c x = some z) : z.WF lv e := by
  unfold AffineForm.scale? at hSc; cases hbx : x.base? <;> simp only [hbx] at hSc <;>
    (try split at hSc) <;> (try split at hSc) <;> cases hSc <;> first | exact affineWF_mono hma hwx | exact fun _ h => by cases h

theorem affineDivPos_wf {lv : Var} {e : Expr} {c : Int} {x z : AffineForm} (hDv : AffineForm.divPos? c x = some z) : z.WF lv e := by
  unfold AffineForm.divPos? at hDv; split at hDv <;> [cases hDv; cases hDv]; exact fun _ h => by cases h

private theorem affineBaseExtra_sound {fnEnv : PureExprEnv} {ρ : Env} {lv : Var} {lvVal stepVal : Int} {e : Expr} {val : Int}
    (hEv : evalPureInt fnEnv ρ e = .ok val) {af : AffineForm}
    (h : af ∈ if !exprMentionsVar lv e && isTotalArithExpr e then [⟨0, 0, some e, 0⟩] else []) :
    af.WF lv e ∧ af.eval fnEnv ρ lvVal stepVal = .ok val := by
  split at h <;> [skip; simp at h]; rename_i hc; simp_bool at hc; simp only [List.mem_singleton] at h; subst h
  exact ⟨fun _ hb => by cases hb; exact ⟨hc.2, hc.1, fun _ => id⟩, by simp [AffineForm.eval, hEv, bind, Except.bind]⟩

theorem affineExtra_sound {fnEnv : PureExprEnv} {ρ : Env} {lv : Var} {step : Expr} {lvVal stepVal : Int}
    (hStep : evalPureInt fnEnv ρ step = .ok stepVal) {e : Expr} {val : Int} (hEv : evalPureInt fnEnv ρ e = .ok val) {af : AffineForm}
    (haf : af ∈ (if exprBeq e step then [⟨0, 1, none, 0⟩] else []) ++ (if !exprMentionsVar lv e && isTotalArithExpr e then [⟨0, 0, some e, 0⟩] else [])) :
    af.WF lv e ∧ af.eval fnEnv ρ lvVal stepVal = .ok val := by
  rcases List.mem_append.mp haf with h1 | h2
  · split at h1 <;> [skip; simp at h1]; have hEq := exprBeq_eq_true_imp ‹_›; subst hEq
    simp only [List.mem_singleton] at h1; subst af; rw [hStep, Except.ok.injEq] at hEv; subst val
    exact ⟨fun _ h => (by cases h), by simp [AffineForm.eval]⟩
  · exact affineBaseExtra_sound hEv h2

private theorem affineIntersect_bounds {fnEnv : PureExprEnv} {ρ : Env} {lv : Var} {a b e : Expr} {lvVal stepVal : Int}
    (mergeOff : Int → Int → Int) (hShift : ∀ c x y, c + mergeOff x y = mergeOff (c + x) (c + y))
    (hma : ∀ v, exprMentionsVar v a = true → exprMentionsVar v e = true) {xs ys : List AffineForm} {pa pb : Int → Prop} {af : AffineForm}
    (hxs : ∀ x ∈ xs, x.WF lv a ∧ ∃ vx, x.eval fnEnv ρ lvVal stepVal = .ok vx ∧ pa vx)
    (hys : ∀ y ∈ ys, y.WF lv b ∧ ∃ vy, y.eval fnEnv ρ lvVal stepVal = .ok vy ∧ pb vy) (haf : af ∈ intersectAffine mergeOff xs ys) :
    af.WF lv e ∧ ∃ vx vy, af.eval fnEnv ρ lvVal stepVal = .ok (mergeOff vx vy) ∧ pa vx ∧ pb vy := by
  obtain ⟨x, hx, y, hy, hLv, hSt, hB, rfl⟩ := mem_intersectAffine haf
  obtain ⟨hwx, vx, hvx, hpx⟩ := hxs x hx; obtain ⟨_, vy, hvy, hpy⟩ := hys y hy
  refine ⟨affineWF_mono hma hwx, vx, vy, ?_, hpx, hpy⟩
  rw [affineEval_ok_iff] at hvx hvy ⊢; cases hbx : x.base? <;> simp only [hbx, ← hB, hLv, hSt] at hvx hvy ⊢
  · subst hvx hvy; exact (hShift _ _ _).symm
  · rcases hvx with ⟨bv, hbv, rfl⟩; rcases hvy with ⟨_, hbv', rfl⟩; rw [hbv, Except.ok.injEq] at hbv'; subst hbv'; exact ⟨bv, hbv, (hShift _ _ _).symm⟩

private theorem affineScale_bounds {fnEnv : PureExprEnv} {ρ : Env} {lv : Var} {a e : Expr} {lvVal stepVal c va : Int}
    (hma : ∀ v, exprMentionsVar v a = true → exprMentionsVar v e = true) {xs ys : List AffineForm}
    (hLo : ∀ x ∈ xs, x.WF lv a ∧ ∃ vx, x.eval fnEnv ρ lvVal stepVal = .ok vx ∧ vx ≤ va)
    (hHi : ∀ x ∈ ys, x.WF lv a ∧ ∃ vx, x.eval fnEnv ρ lvVal stepVal = .ok vx ∧ va ≤ vx) :
    (∀ af ∈ ((if c ≥ 0 then xs else ys).filterMap (AffineForm.scale? c)).take 8, af.WF lv e ∧ ∃ vAf, af.eval fnEnv ρ lvVal stepVal = .ok vAf ∧ vAf ≤ c * va) ∧
    (∀ af ∈ ((if c ≥ 0 then ys else xs).filterMap (AffineForm.scale? c)).take 8, af.WF lv e ∧ ∃ vAf, af.eval fnEnv ρ lvVal stepVal = .ok vAf ∧ c * va ≤ vAf) := by
  constructor <;> intro af haf <;> (
    obtain ⟨x, hx, hSc⟩ := List.mem_filterMap.mp (List.mem_of_mem_take haf)
    split at hx <;>
      first | (obtain ⟨hw, vx, hvx, hle⟩ := hLo x hx; exact ⟨affineScale_wf hma hw hSc, c * vx, affineScale_eval hSc hvx, by first | exact Int.mul_le_mul_of_nonneg_left hle ‹_› | exact Int.mul_le_mul_of_nonpos_left (by omega) hle⟩)
            | (obtain ⟨hw, vx, hvx, hle⟩ := hHi x hx; exact ⟨affineScale_wf hma hw hSc, c * vx, affineScale_eval hSc hvx, by first | exact Int.mul_le_mul_of_nonneg_left hle ‹_› | exact Int.mul_le_mul_of_nonpos_left (by omega) hle⟩))

/-- Combined well-formedness & soundness of `affineLower` and `affineUpper`. -/
theorem affineBounds_sound {fnEnv : PureExprEnv} {ρ : Env} {lv : Var} {step : Expr} {lvVal stepVal : Int}
    (hLV : ρ lv = some (.int lvVal)) (hStep : evalPureInt fnEnv ρ step = .ok stepVal) :
    ∀ (e : Expr), isTotalArithExpr e = true →
      (∀ v, exprMentionsVar v e = true → ∃ val : Int, ρ v = some (.int val)) → ∀ val : Int, evalPureInt fnEnv ρ e = .ok val →
      (∀ af ∈ affineLower lv step e, af.WF lv e ∧ ∃ vAf : Int, af.eval fnEnv ρ lvVal stepVal = .ok vAf ∧ vAf ≤ val) ∧
      (∀ af ∈ affineUpper lv step e, af.WF lv e ∧ ∃ vAf : Int, af.eval fnEnv ρ lvVal stepVal = .ok vAf ∧ val ≤ vAf)
  | .const k, _, _, val, hEv => by
    rw [evalPureInt_const_ok, Except.ok.injEq] at hEv; subst val
    constructor <;> intro af haf <;> (simp only [affineLower, affineUpper, List.mem_singleton] at haf; subst af; exact ⟨fun _ h => (by cases h), k, by simp [AffineForm.eval], le_refl _⟩)
  | .var sym, _, _, val, hEv => by
    have hCore : ∀ af ∈ affineLower lv step (.var sym), af.WF lv (.var sym) ∧ af.eval fnEnv ρ lvVal stepVal = .ok val := by
      intro af haf; simp only [affineLower] at haf
      have hBase : af ∈ (if sym == lv then [⟨1, 0, none, 0⟩] else [⟨0, 0, some (.var sym), 0⟩] : List AffineForm) →
          af.WF lv (.var sym) ∧ af.eval fnEnv ρ lvVal stepVal = .ok val := fun h => by
        split at h <;> simp_bool at * <;> simp only [List.mem_singleton] at h <;> subst h
        · subst ‹sym = lv›; rw [evalPureInt_var_ok hLV, Except.ok.injEq] at hEv; subst val; exact ⟨fun _ h => (by cases h), by simp [AffineForm.eval]⟩
        · exact ⟨fun _ hb => by cases hb; exact ⟨rfl, by simp [exprMentionsVar, beq_false_of_ne (Ne.symm ‹_›)], fun _ => id⟩, by simp [AffineForm.eval, hEv, bind, Except.bind]⟩
      split at haf
      · rename_i hBeq; rcases List.mem_cons.mp haf with rfl | h
        · rw [exprBeq_eq_true_imp hBeq, hStep, Except.ok.injEq] at hEv; subst val; exact ⟨fun _ h => (by cases h), by simp [AffineForm.eval]⟩
        · exact hBase h
      · exact hBase haf
    constructor <;> intro af haf <;> (obtain ⟨h1, h2⟩ := hCore af haf; exact ⟨h1, val, h2, le_refl _⟩)
  | .binOp op a b, hT, hEnv, val, hEv => by
    simp only [isTotalArithExpr, Bool.and_eq_true] at hT
    have hEnvA := fun v (hv : exprMentionsVar v a = true) => hEnv v (by simp [exprMentionsVar, hv])
    have hEnvB := fun v (hv : exprMentionsVar v b = true) => hEnv v (by simp [exprMentionsVar, hv])
    obtain ⟨va, vb, hva, hvb, hValEq⟩ := evalPureInt_binOp_unpack hT.1 hT.2 hEnvA hEnvB hEv
    obtain ⟨haLo, haHi⟩ := affineBounds_sound hLV hStep a hT.1 hEnvA va hva
    obtain ⟨hbLo, hbHi⟩ := affineBounds_sound hLV hStep b hT.2 hEnvB vb hvb
    have hma : ∀ v, exprMentionsVar v a = true → exprMentionsVar v (.binOp op a b) = true := fun v hv => by simp [exprMentionsVar, hv]
    have hmb : ∀ v, exprMentionsVar v b = true → exprMentionsVar v (.binOp op a b) = true := fun v hv => by simp [exprMentionsVar, hv]
    let exList : List AffineForm := (if exprBeq (.binOp op a b) step then [⟨0, 1, none, 0⟩] else []) ++ (if !exprMentionsVar lv (.binOp op a b) && isTotalArithExpr (.binOp op a b) then [⟨0, 0, some (.binOp op a b), 0⟩] else [])
    have hExBoth : (∀ af ∈ exList, af.WF lv (.binOp op a b) ∧ ∃ vAf, af.eval fnEnv ρ lvVal stepVal = .ok vAf ∧ vAf ≤ val) ∧
        (∀ af ∈ exList, af.WF lv (.binOp op a b) ∧ ∃ vAf, af.eval fnEnv ρ lvVal stepVal = .ok vAf ∧ val ≤ vAf) := by
      constructor <;> intro af h <;> (obtain ⟨hw, he⟩ := affineExtra_sound (lv := lv) (lvVal := lvVal) hStep hEv h; exact ⟨hw, val, he, le_refl _⟩)
    cases op with
    | add | sub =>
      constructor <;> intro af haf <;> (
        rcases List.mem_append.mp (List.mem_of_mem_take haf) with hE | hComb
        · first | exact hExBoth.1 af hE | exact hExBoth.2 af hE
        · obtain ⟨x, hx, y, hy, hC⟩ := mem_combineAffine hComb; rw [hValEq]; simp only [evalIntBinOp]
          first
          | (obtain ⟨hwx, vx, hvx, _⟩ := haLo x hx; obtain ⟨hwy, vy, hvy, _⟩ := hbLo y hy; exact ⟨affineAdd_wf hma hmb hwx hwy hC, vx + vy, affineAdd_eval hC hvx hvy, by omega⟩)
          | (obtain ⟨hwx, vx, hvx, _⟩ := haHi x hx; obtain ⟨hwy, vy, hvy, _⟩ := hbHi y hy; exact ⟨affineAdd_wf hma hmb hwx hwy hC, vx + vy, affineAdd_eval hC hvx hvy, by omega⟩)
          | (obtain ⟨hwx, vx, hvx, _⟩ := haLo x hx; obtain ⟨_, vy, hvy, _⟩ := hbHi y hy; exact ⟨affineSub_wf hma hwx hC, vx - vy, affineSub_eval hC hvx hvy, by omega⟩)
          | (obtain ⟨hwx, vx, hvx, _⟩ := haHi x hx; obtain ⟨_, vy, hvy, _⟩ := hbLo y hy; exact ⟨affineSub_wf hma hwx hC, vx - vy, affineSub_eval hC hvx hvy, by omega⟩))
    | max | min =>
      constructor <;> intro af haf <;> (
        have h1 := List.mem_of_mem_take haf; simp only [List.mem_append] at h1
        first
        | (rcases h1 with (hE | hA) | hB
           · obtain ⟨hw, he⟩ := affineBaseExtra_sound hEv hE; exact ⟨hw, val, he, le_refl _⟩
           · first | (obtain ⟨hw, vx, hvx, _⟩ := haLo af hA; exact ⟨affineWF_mono hma hw, vx, hvx, by rw [hValEq]; simp [evalIntBinOp]; omega⟩)
                   | (obtain ⟨hw, vx, hvx, _⟩ := haHi af hA; exact ⟨affineWF_mono hma hw, vx, hvx, by rw [hValEq]; simp [evalIntBinOp]; omega⟩)
           · first | (obtain ⟨hw, vy, hvy, _⟩ := hbLo af hB; exact ⟨affineWF_mono hmb hw, vy, hvy, by rw [hValEq]; simp [evalIntBinOp]; omega⟩)
                   | (obtain ⟨hw, vy, hvy, _⟩ := hbHi af hB; exact ⟨affineWF_mono hmb hw, vy, hvy, by rw [hValEq]; simp [evalIntBinOp]; omega⟩))
        | (rcases h1 with hE | hInt
           · obtain ⟨hw, he⟩ := affineBaseExtra_sound hEv hE; exact ⟨hw, val, he, le_refl _⟩
           · first | (obtain ⟨hw, _, _, he, _, _⟩ := affineIntersect_bounds max (fun _ _ _ => by omega) hma haHi hbHi hInt; exact ⟨hw, _, he, by rw [hValEq]; simp [evalIntBinOp]; omega⟩)
                   | (obtain ⟨hw, _, _, he, _, _⟩ := affineIntersect_bounds min (fun _ _ _ => by omega) hma haLo hbLo hInt; exact ⟨hw, _, he, by rw [hValEq]; simp [evalIntBinOp]; omega⟩)))
    | mul =>
      by_cases hbC : ∃ c, b = .const c
      · rcases hbC with ⟨c, rfl⟩; rw [evalPureInt_const_ok, Except.ok.injEq] at hvb; subst vb
        rw [hValEq]; simp only [evalIntBinOp, Int.mul_comm va c]; exact affineScale_bounds hma haLo haHi
      · by_cases haC : ∃ c, a = .const c
        · rcases haC with ⟨c, rfl⟩; rw [evalPureInt_const_ok, Except.ok.injEq] at hva; subst va
          have hEq : affineLower lv step (.binOp .mul (.const c) b) = ((if c ≥ 0 then affineLower lv step b else affineUpper lv step b).filterMap (AffineForm.scale? c)).take 8 ∧
            affineUpper lv step (.binOp .mul (.const c) b) = ((if c ≥ 0 then affineUpper lv step b else affineLower lv step b).filterMap (AffineForm.scale? c)).take 8 := by
            cases b with | const c' => exact absurd ⟨c', rfl⟩ hbC | _ => exact ⟨rfl, rfl⟩
          rw [hEq.1, hEq.2, hValEq]; simp only [evalIntBinOp]; exact affineScale_bounds hmb hbLo hbHi
        · have hEq : affineLower lv step (.binOp .mul a b) = exList ∧ affineUpper lv step (.binOp .mul a b) = exList := by
            cases b with | const c' => exact absurd ⟨c', rfl⟩ hbC | _ => cases a with | const c' => exact absurd ⟨c', rfl⟩ haC | _ => exact ⟨rfl, rfl⟩
          rw [hEq.1, hEq.2]; exact hExBoth
    | div =>
      by_cases hbC : ∃ c, b = .const c
      · rcases hbC with ⟨c, rfl⟩; rw [evalPureInt_const_ok, Except.ok.injEq] at hvb; subst vb; rw [hValEq]; simp only [evalIntBinOp]
        constructor <;> intro af haf <;> (
          simp only [affineLower, affineUpper] at haf; split at haf <;> [skip; simp at haf]
          rename_i hcPos; obtain ⟨x, hx, hDv⟩ := List.mem_filterMap.mp (List.mem_of_mem_take haf)
          first | (obtain ⟨_, vx, hvx, hle⟩ := haLo x hx; exact ⟨affineDivPos_wf hDv, slinkyDiv vx c, affineDivPos_eval hDv hvx, slinkyDiv_mono hle hcPos⟩)
                | (obtain ⟨_, vx, hvx, hle⟩ := haHi x hx; exact ⟨affineDivPos_wf hDv, slinkyDiv vx c, affineDivPos_eval hDv hvx, slinkyDiv_mono hle hcPos⟩))
      · have hEq : affineLower lv step (.binOp .div a b) = exList ∧ affineUpper lv step (.binOp .div a b) = exList := by
          cases b with | const c' => exact absurd ⟨c', rfl⟩ hbC | _ => exact ⟨rfl, rfl⟩
        rw [hEq.1, hEq.2]; exact hExBoth
    | mod | eq | ne | lt | le | and | or => exact hExBoth
  | .select c t f, hT, hEnv, val, hEv => by
    simp only [isTotalArithExpr, Bool.and_eq_true] at hT
    have hEnvT := fun v (hv : exprMentionsVar v t = true) => hEnv v (by simp [exprMentionsVar, hv])
    have hEnvF := fun v (hv : exprMentionsVar v f = true) => hEnv v (by simp [exprMentionsVar, hv])
    obtain ⟨vt, hvt⟩ := evalPureInt_total_of_intEnv (fnEnv := fnEnv) (ρ := ρ) hT.1.2 hEnvT
    obtain ⟨vf, hvf⟩ := evalPureInt_total_of_intEnv (fnEnv := fnEnv) (ρ := ρ) hT.2 hEnvF
    have hValCase : val = vt ∨ val = vf := by
      rcases evalPureInt_select_inv (isTotalArithExpr_isPure hT.1.2) (isTotalArithExpr_isPure hT.2) hEv with h | h <;>
        [rw [hvt, Except.ok.injEq] at h; rw [hvf, Except.ok.injEq] at h] <;> simp [h]
    obtain ⟨htLo, htHi⟩ := affineBounds_sound hLV hStep t hT.1.2 hEnvT vt hvt
    obtain ⟨hfLo, hfHi⟩ := affineBounds_sound hLV hStep f hT.2 hEnvF vf hvf
    have hmt : ∀ v, exprMentionsVar v t = true → exprMentionsVar v (.select c t f) = true := fun v hv => by simp [exprMentionsVar, hv]
    constructor <;> intro af haf <;> (
      first | obtain ⟨hw, _, _, he, _, _⟩ := affineIntersect_bounds min (fun _ _ _ => by omega) hmt htLo hfLo haf
            | obtain ⟨hw, _, _, he, _, _⟩ := affineIntersect_bounds max (fun _ _ _ => by omega) hmt htHi hfHi haf
      exact ⟨hw, _, he, by rcases hValCase with rfl | rfl <;> omega⟩)
  | .not _, _, _, val, hEv | .intrinsic _ _, _, _, val, hEv => by
    constructor <;> intro af haf <;> (obtain ⟨hw, he⟩ := affineExtra_sound (lv := lv) (lvVal := lvVal) hStep hEv haf; exact ⟨hw, val, he, le_refl _⟩)
  | .bufField _ _, hT, _, _, _ | .constBuf _, hT, _, _, _ | .letE _ _, hT, _, _, _ | .call _ _, hT, _, _, _ => by simp [isTotalArithExpr] at hT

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

private theorem affineDiff_eval {fnEnv : PureExprEnv} {ρ : Env} {lv₁ lv₂ stepVal v₁ v₂ : Int} {a₁ a₂ : AffineForm}
    (hLv : a₁.lvCoeff = a₂.lvCoeff) (hBase : a₁.base? = a₂.base?)
    (h1 : a₁.eval fnEnv ρ lv₁ stepVal = .ok v₁) (h2 : a₂.eval fnEnv ρ lv₂ stepVal = .ok v₂) :
    v₁ - v₂ = a₁.lvCoeff * (lv₁ - lv₂) + (a₁.stepCoeff - a₂.stepCoeff) * stepVal + (a₁.offset - a₂.offset) := by
  rw [affineEval_ok_iff] at h1 h2; rw [← hLv, ← hBase] at h2; cases hb : a₁.base? <;> simp only [hb] at h1 h2
  · subst h1 h2; ring
  · rcases h1 with ⟨_, hbv, rfl⟩; rcases h2 with ⟨_, hbv', rfl⟩; rw [hbv, Except.ok.injEq] at hbv'; subst hbv'; ring

theorem foldl_min_opt_mem_exact :
    ∀ (xs : List Int) (acc : Option Int) (m : Int),
      xs.foldl (fun a x => match a with | none => some x | some k => some (min k x)) acc = some m → acc = some m ∨ m ∈ xs
  | [], _, _, h => Or.inl h
  | x :: rest, acc, m, h => by
    rcases foldl_min_opt_mem_exact rest _ m h with hAcc | hMem
    · rcases acc with _ | a <;> cases hAcc
      · exact Or.inr List.mem_cons_self
      · by_cases hle : a ≤ x <;> [exact Or.inl (by rw [min_eq_left hle]); exact Or.inr (by rw [min_eq_right (by omega)]; exact List.mem_cons_self)]
    · exact Or.inr (List.mem_cons_of_mem _ hMem)

/-- Soundness of `constExtentUpperBoundBase`. -/
theorem constExtentUpperBoundBase_sound {lv : Var} {step : Expr} {iv : IntervalExpr} {ff : Int}
    (hBnd : constExtentUpperBoundBase lv step iv = some ff) :
    ff > 0 ∧ ∀ (fnEnv : PureExprEnv) (ρ : Env) (lvVal stepVal lo hi : Int),
      isTotalArithInterval iv = true → ρ lv = some (.int lvVal) → evalPureInt fnEnv ρ step = .ok stepVal →
      (∀ e, iv.min = some e → ∀ v, exprMentionsVar v e = true → ∃ val : Int, ρ v = some (.int val)) →
      (∀ e, iv.max = some e → ∀ v, exprMentionsVar v e = true → ∃ val : Int, ρ v = some (.int val)) →
      evalPureInterval fnEnv ρ iv = .ok (some lo, some hi) → hi - lo + 1 ≤ ff := by
  unfold constExtentUpperBoundBase at hBnd; rcases iv with ⟨_ | loE, _ | hiE⟩ <;> try cases hBnd
  dsimp only at hBnd; rcases foldl_min_opt_mem_exact _ none ff hBnd with hNone | hMem; · cases hNone
  obtain ⟨la, hla, ha, hha, hCand⟩ := by simpa only [List.mem_flatMap, List.mem_filterMap] using hMem
  split at hCand <;> [skip; cases hCand]; rename_i hEqC; simp_bool at hEqC
  have hCases : ff > 0 ∧ ((ha.stepCoeff - la.stepCoeff = 0 ∧ ff = max 1 (ha.offset - la.offset + 1)) ∨
      ∃ s, step = .const s ∧ s > 0 ∧ ff = max 1 ((ha.stepCoeff - la.stepCoeff) * s + (ha.offset - la.offset + 1))) := by
    split at hCand
    · simp_bool at *; cases hCand; exact ⟨by omega, Or.inl ⟨‹_›, rfl⟩⟩
    · cases step with | const s => dsimp only at hCand; split at hCand <;> cases hCand; exact ⟨by omega, Or.inr ⟨s, rfl, ‹_›, rfl⟩⟩ | _ => cases hCand
  refine ⟨hCases.1, fun fnEnv ρ lvVal stepVal lo hi hT hLV hStep hEnvLo hEnvHi hEvIv => ?_⟩
  simp only [isTotalArithInterval, Bool.and_eq_true] at hT
  obtain ⟨hEvLo, hEvHi⟩ := (evalPureInterval_iff ..).mp hEvIv
  obtain ⟨_, _, hvLa, _⟩ := (affineBounds_sound hLV hStep loE hT.1 (hEnvLo loE rfl) lo hEvLo).1 la hla
  obtain ⟨_, _, hvHa, _⟩ := (affineBounds_sound hLV hStep hiE hT.2 (hEnvHi hiE rfl) hi hEvHi).2 ha hha
  have hDiff := affineDiff_eval hEqC.1.symm (optExprBeq_eq_true_imp hEqC.2).symm hvHa hvLa
  rcases hCases.2 with ⟨hd0, rfl⟩ | ⟨s, rfl, _, rfl⟩
  · rw [hd0] at hDiff; omega
  · rw [evalPureInt_const_ok, Except.ok.injEq] at hStep; subst stepVal; omega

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
    ∀ (fuel : Nat) {lv : Var} {step : Expr} {iv : IntervalExpr} {ff : Int}, constExtentUpperBoundAux fuel lv step iv = some ff →
      ff > 0 ∧ ∀ (fnEnv : PureExprEnv) (ρ : Env) (lvVal stepVal lo hi : Int),
        isTotalArithInterval iv = true → ρ lv = some (.int lvVal) → evalPureInt fnEnv ρ step = .ok stepVal →
        (∀ e, iv.min = some e → ∀ v, exprMentionsVar v e = true → ∃ val : Int, ρ v = some (.int val)) →
        (∀ e, iv.max = some e → ∀ v, exprMentionsVar v e = true → ∃ val : Int, ρ v = some (.int val)) →
        evalPureInterval fnEnv ρ iv = .ok (some lo, some hi) → hi - lo + 1 ≤ ff
  | 0, _, _, _, _, h => constExtentUpperBoundBase_sound h
  | fuel + 1, lv, step, iv, ff, h => by
    unfold constExtentUpperBoundAux at h; cases hBase : constExtentUpperBoundBase lv step iv with
    | some _ => rw [hBase] at h; cases h; exact constExtentUpperBoundBase_sound hBase
    | none =>
      rw [hBase] at h; rcases iv with ⟨min?, max?⟩; dsimp only at h; split at h
      · rename_i c1 lo0 c2 hi0; split at h <;> [skip; cases h]; have := exprBeq_eq_true_imp ‹_›; subst c2
        obtain ⟨hPos, hIH⟩ := constExtentUpperBoundAux_sound fuel h; refine ⟨hPos, fun fnEnv ρ lvVal stepVal lo hi hT hLV hStep hEnvLo hEnvHi hEvIv => ?_⟩
        simp only [isTotalArithInterval, isTotalArithExpr, Bool.and_eq_true] at hT
        obtain ⟨hLo, hHi⟩ := (evalPureInterval_iff ..).mp hEvIv; dsimp only [OptEndpointEval] at hLo hHi
        obtain ⟨_, _, ⟨_, hL, hH⟩ | ⟨_, hL, hH⟩⟩ := evalPureInt_select_pair (isTotalArithExpr_isPure hT.1.1.1) rfl (isTotalArithExpr_isPure hT.1.2) rfl (isTotalArithExpr_isPure hT.2.2) hLo hHi
        · rw [evalPureInt_const_ok, Except.ok.injEq] at hL hH; omega
        · exact hIH fnEnv ρ lvVal stepVal lo hi (by simp [isTotalArithInterval, hT.1.2, hT.2.2]) hLV hStep
            (fun _ he v hv => by cases he; exact hEnvLo _ rfl v (by simp [exprMentionsVar, hv]))
            (fun _ he v hv => by cases he; exact hEnvHi _ rfl v (by simp [exprMentionsVar, hv])) ((evalPureInterval_iff ..).mpr ⟨hL, hH⟩)
      · rename_i la lb ha hb
        obtain ⟨eL, eH, hSide, hRec⟩ : ∃ eL eH, (eL = la ∧ eH = ha ∨ eL = lb ∧ eH = hb) ∧ constExtentUpperBoundAux fuel lv step ⟨some eL, some eH⟩ = some ff := by
          cases hL : constExtentUpperBoundAux fuel lv step ⟨some la, some ha⟩ <;> rw [hL] at h
          · exact ⟨lb, hb, Or.inr ⟨rfl, rfl⟩, h⟩
          · cases h; exact ⟨la, ha, Or.inl ⟨rfl, rfl⟩, hL⟩
        obtain ⟨hPos, hIH⟩ := constExtentUpperBoundAux_sound fuel hRec; refine ⟨hPos, fun fnEnv ρ lvVal stepVal lo hi hT hLV hStep hEnvLo hEnvHi hEvIv => ?_⟩
        simp only [isTotalArithInterval, isTotalArithExpr, Bool.and_eq_true] at hT
        obtain ⟨hLo, hHi⟩ := (evalPureInterval_iff ..).mp hEvIv; dsimp only [OptEndpointEval] at hLo hHi
        obtain ⟨_, _, hvla, hvlb, hLoEq⟩ := evalPureInt_binOp_inv (by simp) (isTotalArithExpr_isPure hT.1.2) hLo
        obtain ⟨_, _, hvha, hvhb, hHiEq⟩ := evalPureInt_binOp_inv (by simp) (isTotalArithExpr_isPure hT.2.2) hHi
        simp only [evalIntBinOp] at hLoEq hHiEq
        rcases hSide with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;> (
          have := hIH fnEnv ρ lvVal stepVal _ _ (by simp [isTotalArithInterval, hT]) hLV hStep
            (fun _ he v hv => by cases he; exact hEnvLo _ rfl v (by simp [exprMentionsVar, hv]))
            (fun _ he v hv => by cases he; exact hEnvHi _ rfl v (by simp [exprMentionsVar, hv]))
            ((evalPureInterval_iff ..).mpr (by first | exact ⟨hvla, hvha⟩ | exact ⟨hvlb, hvhb⟩)); omega)
      · cases h

/-- Soundness of `constExtentUpperBound`. -/
theorem constExtentUpperBound_sound {lv : Var} {step : Expr} {iv : IntervalExpr} {ff : Int}
    (hBnd : constExtentUpperBound lv step iv = some ff) :
    ff > 0 ∧ ∀ (fnEnv : PureExprEnv) (ρ : Env) (lvVal stepVal lo hi : Int),
      isTotalArithInterval iv = true → ρ lv = some (.int lvVal) → evalPureInt fnEnv ρ step = .ok stepVal →
      (∀ e, iv.min = some e → ∀ v, exprMentionsVar v e = true → ∃ val : Int, ρ v = some (.int val)) →
      (∀ e, iv.max = some e → ∀ v, exprMentionsVar v e = true → ∃ val : Int, ρ v = some (.int val)) →
      evalPureInterval fnEnv ρ iv = .ok (some lo, some hi) → hi - lo + 1 ≤ ff := constExtentUpperBoundAux_sound 8 hBnd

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

/-- Soundness of `proveDisjoint`. -/
theorem proveDisjoint_sound {lv : Var} {step : Expr} {iv : IntervalExpr} (hDisj : proveDisjoint lv step iv = true)
    {fnEnv : PureExprEnv} {ρ : Env} {lvVal stepVal lo₁ hi₁ lo₂ hi₂ : Int}
    (hT : isTotalArithInterval iv = true) (hStepNm : exprMentionsVar lv step = false)
    (hStep : evalPureInt fnEnv ρ step = .ok stepVal) (hStepPos : 0 < stepVal)
    (hEnvLo : ∀ e, iv.min = some e → ∀ v, exprMentionsVar v e = true → v ≠ lv → ∃ val : Int, ρ v = some (.int val))
    (hEnvHi : ∀ e, iv.max = some e → ∀ v, exprMentionsVar v e = true → v ≠ lv → ∃ val : Int, ρ v = some (.int val))
    (hEv1 : evalPureInterval fnEnv (ρ.set lv (.int (lvVal - stepVal))) iv = .ok (some lo₁, some hi₁))
    (hEv2 : evalPureInterval fnEnv (ρ.set lv (.int lvVal)) iv = .ok (some lo₂, some hi₂)) : hi₁ < lo₂ := by
  unfold proveDisjoint at hDisj; rcases iv with ⟨_ | loE, _ | hiE⟩ <;> try cases hDisj
  obtain ⟨la, hla, ha, hha, hCond⟩ := by simpa only [List.any_eq_true] using hDisj
  split at hCond <;> [skip; cases hCond]; rename_i hEqC; simp_bool at hEqC
  simp only [isTotalArithInterval, Bool.and_eq_true] at hT
  obtain ⟨_, hEvHi1⟩ := (evalPureInterval_iff ..).mp hEv1; obtain ⟨hEvLo2, _⟩ := (evalPureInterval_iff ..).mp hEv2
  have hSt : ∀ x, evalPureInt fnEnv (ρ.set lv (.int x)) step = .ok stepVal := fun _ => by rw [evalPureInt_set_nonmention _ _ _ hStepNm]; exact hStep
  obtain ⟨hwHa, vHa, hvHa, _⟩ := (affineBounds_sound (lvVal := lvVal - stepVal) (by simp [Env.set]) (hSt _) hiE hT.2 (intEnv_set (hEnvHi hiE rfl)) hi₁ hEvHi1).2 ha hha
  obtain ⟨hwLa, vLa, hvLa, _⟩ := (affineBounds_sound (lvVal := lvVal) (by simp [Env.set]) (hSt _) loE hT.1 (intEnv_set (hEnvLo loE rfl)) lo₂ hEvLo2).1 la hla
  rw [AffineForm.eval_set_lv hwHa] at hvHa; rw [AffineForm.eval_set_lv hwLa] at hvLa
  have hDiffLe : vHa - vLa = (ha.stepCoeff - ha.lvCoeff - la.stepCoeff) * stepVal + (ha.offset - la.offset) := by
    rw [affineDiff_eval hEqC.1.symm (optExprBeq_eq_true_imp hEqC.2).symm hvHa hvLa]; ring
  simp_bool at hCond
  rcases hCond with (⟨hc1, hc2⟩ | ⟨hc1, hc2⟩) | hConst
  · have := Int.mul_nonpos_of_nonpos_of_nonneg hc1 (by omega : 0 ≤ stepVal); omega
  · have := Int.mul_le_mul_of_nonneg_right (show ha.stepCoeff - ha.lvCoeff - la.stepCoeff ≤ -1 by omega) (by omega : 0 ≤ stepVal); omega
  · cases step with | const s => rw [evalPureInt_const_ok, Except.ok.injEq] at hStep; subst stepVal; simp_bool at hConst; omega | _ => cases hConst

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

/-- Soundness of `findWarmupShift`. -/
theorem findWarmupShift_sound {lv : Var} {step origLMin : Expr} {curShift sh : Int} {iv : IntervalExpr}
    (hWS : findWarmupShift lv step origLMin curShift iv = some sh) :
    curShift ≤ sh ∧ 0 ≤ sh ∧ ∃ s : Int, step = .const s ∧ s > 0 ∧
      ∀ (fnEnv : PureExprEnv) (ρ : Env) (origLMinVal i₀ prevHi curLo : Int),
        isTotalArithInterval iv = true → exprMentionsVar lv origLMin = false →
        evalPureInt fnEnv ρ origLMin = .ok origLMinVal → i₀ ≤ origLMinVal - sh →
        (∀ e, iv.min = some e → ∀ v, exprMentionsVar v e = true → v ≠ lv → ∃ val : Int, ρ v = some (.int val)) →
        (∀ e, iv.max = some e → ∀ v, exprMentionsVar v e = true → v ≠ lv → ∃ val : Int, ρ v = some (.int val)) →
        (∀ e, iv.max = some e → evalPureInt fnEnv (ρ.set lv (.int (i₀ - s))) e = .ok prevHi) →
        (∀ e, iv.min = some e → evalPureInt fnEnv (ρ.set lv (.int i₀)) e = .ok curLo) → prevHi + 1 ≤ curLo := by
  unfold findWarmupShift at hWS; cases step with
  | const s =>
    rcases iv with ⟨_ | loE, _ | hiE⟩ <;> try cases hWS
    dsimp only at hWS; split at hWS <;> [skip; cases hWS]; rename_i hsPos
    rcases foldl_min_opt_mem_exact _ none sh hWS with hNone | hMem; · cases hNone
    obtain ⟨ha, hha, la, hla, hCand⟩ := by simpa only [List.mem_flatMap, List.mem_filterMap] using hMem
    split at hCand <;> [skip; cases hCand]; rename_i hCond; simp_bool at hCond; rw [Option.isNone_iff_eq_none] at hCond
    obtain ⟨⟨⟨⟨hHaLv, hHaBase⟩, hLaLv⟩, hLaSt⟩, hLaBaseEq⟩ := hCond; cases hCand
    refine ⟨by omega, by omega, s, rfl, hsPos, fun fnEnv ρ origLMinVal i₀ prevHi curLo hT hOrigNm hEvOrig hi₀ hEnvLo hEnvHi hEvPrevHi hEvCurLo => ?_⟩
    simp only [isTotalArithInterval, Bool.and_eq_true] at hT
    obtain ⟨_, _, hvHa, _⟩ := (affineBounds_sound (lvVal := i₀ - s) (by simp [Env.set]) (evalPureInt_const_ok ..) hiE hT.2 (intEnv_set (hEnvHi hiE rfl)) prevHi (hEvPrevHi hiE rfl)).2 ha hha
    obtain ⟨_, _, hvLa, _⟩ := (affineBounds_sound (lvVal := i₀) (by simp [Env.set]) (evalPureInt_const_ok ..) loE hT.1 (intEnv_set (hEnvLo loE rfl)) curLo (hEvCurLo loE rfl)).1 la hla
    rw [affineEval_ok_iff] at hvHa hvLa; rw [hHaBase, hHaLv] at hvHa; rw [optExprBeq_eq_true_imp hLaBaseEq, hLaLv, hLaSt] at hvLa
    dsimp only at hvHa hvLa; rcases hvLa with ⟨bv, hbv, rfl⟩
    rw [evalPureInt_set_nonmention _ _ _ hOrigNm, hEvOrig, Except.ok.injEq] at hbv; subst bv
    have : (ha.stepCoeff - 1) * s = ha.stepCoeff * s - s := by ring
    omega
  | _ => cases hWS

/-! ### Section 6: Concurrency Bounds Provers (`exprAdvanceUpperBound`, `proveTileInterval`) -/

def exprAdvanceFallback (lv : Var) (step e : Expr) : Option Int :=
  let prev := substVar lv (.sub (.var lv) step) e
  constExtentUpperBound lv step ⟨some (.add prev (.const 1)), some e⟩

/-- Sound non-negative constant upper bound `adv ≥ 0` on `e(lv) - e(lv - step)` for a total
    arithmetic expression `e`. Peels `min`/`max` clamping and additive offsets so stencil halo
    bounds like `min (min N lv + 1) M` yield tight per-iteration advance bounds. -/
def exprAdvanceUpperBound (lv : Var) (step : Expr) : Expr → Option Int
  | .binOp .min a b =>
    if !exprMentionsVar lv (.binOp .min a b) then some 0
    else match exprAdvanceUpperBound lv step a, exprAdvanceUpperBound lv step b with
      | some advA, some advB => some (max advA advB)
      | _, _ => exprAdvanceFallback lv step (.binOp .min a b)
  | .binOp .max a b =>
    if !exprMentionsVar lv (.binOp .max a b) then some 0
    else match exprAdvanceUpperBound lv step a, exprAdvanceUpperBound lv step b with
      | some advA, some advB => some (max advA advB)
      | _, _ => exprAdvanceFallback lv step (.binOp .max a b)
  | .binOp .add a b =>
    if !exprMentionsVar lv (.binOp .add a b) then some 0
    else match exprAdvanceUpperBound lv step a, exprAdvanceUpperBound lv step b with
      | some advA, some advB => some (advA + advB)
      | _, _ => exprAdvanceFallback lv step (.binOp .add a b)
  | .binOp .sub a b =>
    if !exprMentionsVar lv (.binOp .sub a b) then some 0
    else if !exprMentionsVar lv b then
      match exprAdvanceUpperBound lv step a with
      | some advA => some advA
      | none => exprAdvanceFallback lv step (.binOp .sub a b)
    else exprAdvanceFallback lv step (.binOp .sub a b)
  | e =>
    if !exprMentionsVar lv e then some 0
    else exprAdvanceFallback lv step e

private theorem exprAdvanceFallback_sound {lv : Var} {step e : Expr} {adv : Int}
    (hAdv : exprAdvanceFallback lv step e = some adv) :
    0 ≤ adv ∧ ∀ (fnEnv : PureExprEnv) (ρ : Env) (lvVal stepVal vPrev vCur : Int),
      isTotalArithExpr e = true → isTotalArithExpr step = true → exprMentionsVar lv step = false →
      evalPureInt fnEnv ρ step = .ok stepVal →
      (∀ v, exprMentionsVar v step = true → ∃ val : Int, ρ v = some (.int val)) →
      (∀ v, exprMentionsVar v e = true → v ≠ lv → ∃ val : Int, ρ v = some (.int val)) →
      evalPureInt fnEnv (ρ.set lv (.int (lvVal - stepVal))) e = .ok vPrev →
      evalPureInt fnEnv (ρ.set lv (.int lvVal)) e = .ok vCur →
      vCur - vPrev ≤ adv := by
  obtain ⟨hPos, hUB⟩ := constExtentUpperBound_sound hAdv
  refine ⟨by omega, fun fnEnv ρ lvVal stepVal vPrev vCur hET hStT hStNm hStEv hEnvSt hEnvE hPrev hCur => ?_⟩
  set ρ' := ρ.set lv (.int lvVal)
  have hReplT : isTotalArithExpr (.sub (.var lv) step) = true := by simp [Expr.sub, isTotalArithExpr, hStT]
  have hPrevT : isTotalArithExpr (substVar lv (.sub (.var lv) step) e) = true := isTotalArithExpr_substVar hReplT hET
  have hSt' : evalPureInt fnEnv ρ' step = .ok stepVal := by rw [evalPureInt_set_nonmention _ _ _ hStNm]; exact hStEv
  have hReplEv : evalPureInt fnEnv ρ' (.sub (.var lv) step) = .ok (lvVal - stepVal) :=
    evalPureInt_binOp (op := .sub) (isTotalArithExpr_isPure hStT) (evalPureInt_var_ok (Env.set_same ..)) hSt'
  have hSetOw : ρ'.set lv (.int (lvVal - stepVal)) = ρ.set lv (.int (lvVal - stepVal)) := by
    funext w; by_cases hw : w = lv <;> simp [ρ', Env.set, hw]
  have hEvPrev' : evalPureInt fnEnv ρ' (substVar lv (.sub (.var lv) step) e) = .ok vPrev := by
    rw [evalPureInt_substVar hReplT hReplEv hET, hSetOw]; exact hPrev
  have hEvIv : evalPureInterval fnEnv ρ' ⟨some (.add (substVar lv (.sub (.var lv) step) e) (.const 1)), some e⟩ =
      .ok (some (vPrev + 1), some vCur) :=
    (evalPureInterval_iff ..).mpr ⟨evalPureInt_binOp (op := .add) rfl hEvPrev' (evalPureInt_const_ok ..), hCur⟩
  have hBound := hUB fnEnv ρ' lvVal stepVal (vPrev + 1) vCur
    (by simp [isTotalArithInterval, Expr.add, isTotalArithExpr, hPrevT, hET]) (Env.set_same ..) hSt'
    (fun _ hMin v hvm => by
      cases hMin; simp only [Expr.add, exprMentionsVar, Bool.or_false] at hvm
      rcases exprMentionsVar_substVar e hET hvm with ⟨hve, _⟩ | ⟨_, hvr⟩
      · exact intEnv_set hEnvE v hve
      · simp only [Expr.sub, exprMentionsVar, Bool.or_eq_true, beq_iff_eq] at hvr
        rcases hvr with rfl | hvs
        · exact ⟨lvVal, Env.set_same ..⟩
        · have hne : v ≠ lv := fun heq => by subst heq; simp [hvs] at hStNm
          obtain ⟨val, hval⟩ := hEnvSt v hvs; exact ⟨val, by dsimp only [ρ']; rw [Env.set_ne _ _ hne]; exact hval⟩)
    (fun _ hMax v hvm => by cases hMax; exact intEnv_set hEnvE v hvm) hEvIv
  omega

private theorem exprAdvance_noMent {lv : Var} {step : Expr} (e : Expr) (hnm : exprMentionsVar lv e = false) :
    0 ≤ (0 : Int) ∧ ∀ (fnEnv : PureExprEnv) (ρ : Env) (lvVal stepVal vPrev vCur : Int),
      isTotalArithExpr e = true → isTotalArithExpr step = true → exprMentionsVar lv step = false →
      evalPureInt fnEnv ρ step = .ok stepVal →
      (∀ v, exprMentionsVar v step = true → ∃ val : Int, ρ v = some (.int val)) →
      (∀ v, exprMentionsVar v e = true → v ≠ lv → ∃ val : Int, ρ v = some (.int val)) →
      evalPureInt fnEnv (ρ.set lv (.int (lvVal - stepVal))) e = .ok vPrev →
      evalPureInt fnEnv (ρ.set lv (.int lvVal)) e = .ok vCur →
      vCur - vPrev ≤ 0 :=
  ⟨le_refl 0, fun _ _ _ _ _ _ _ _ _ _ _ _ h1 h2 => by
    rw [evalPureInt_set_nonmention _ _ _ hnm] at h1 h2; rw [h1, Except.ok.injEq] at h2; omega⟩

/-- Soundness of `exprAdvanceUpperBound`: `adv ≥ 0` and `e(lv) - e(lv - step) ≤ adv`. -/
theorem exprAdvanceUpperBound_sound {lv : Var} {step : Expr} :
    ∀ {e : Expr} {adv : Int}, exprAdvanceUpperBound lv step e = some adv →
      0 ≤ adv ∧ ∀ (fnEnv : PureExprEnv) (ρ : Env) (lvVal stepVal vPrev vCur : Int),
        isTotalArithExpr e = true → isTotalArithExpr step = true → exprMentionsVar lv step = false →
        evalPureInt fnEnv ρ step = .ok stepVal →
        (∀ v, exprMentionsVar v step = true → ∃ val : Int, ρ v = some (.int val)) →
        (∀ v, exprMentionsVar v e = true → v ≠ lv → ∃ val : Int, ρ v = some (.int val)) →
        evalPureInt fnEnv (ρ.set lv (.int (lvVal - stepVal))) e = .ok vPrev →
        evalPureInt fnEnv (ρ.set lv (.int lvVal)) e = .ok vCur →
        vCur - vPrev ≤ adv
  | .binOp .min a b, adv, hAdv => by
    unfold exprAdvanceUpperBound at hAdv
    split at hAdv
    · rename_i hnm; simp_bool at hnm; cases hAdv; exact exprAdvance_noMent _ hnm
    · cases ha : exprAdvanceUpperBound lv step a with
      | none => rw [ha] at hAdv; exact exprAdvanceFallback_sound hAdv
      | some advA =>
        cases hb : exprAdvanceUpperBound lv step b with
        | none => rw [ha, hb] at hAdv; exact exprAdvanceFallback_sound hAdv
        | some advB =>
          rw [ha, hb] at hAdv; cases hAdv
          obtain ⟨hA0, hAB⟩ := exprAdvanceUpperBound_sound ha
          obtain ⟨hB0, hBB⟩ := exprAdvanceUpperBound_sound hb
          refine ⟨by omega, fun fnEnv ρ lvVal stepVal vPrev vCur hET hStT hStNm hStEv hEnvSt hEnvE h1 h2 => ?_⟩
          simp only [isTotalArithExpr, Bool.and_eq_true] at hET
          have hEnvA := fun v (hv : exprMentionsVar v a = true) hne => hEnvE v (by simp [exprMentionsVar, hv]) hne
          have hEnvB := fun v (hv : exprMentionsVar v b = true) hne => hEnvE v (by simp [exprMentionsVar, hv]) hne
          obtain ⟨va1, vb1, hva1, hvb1, hv1⟩ := evalPureInt_binOp_unpack hET.1 hET.2 (intEnv_set hEnvA) (intEnv_set hEnvB) h1
          obtain ⟨va2, vb2, hva2, hvb2, hv2⟩ := evalPureInt_binOp_unpack hET.1 hET.2 (intEnv_set hEnvA) (intEnv_set hEnvB) h2
          have := hAB fnEnv ρ lvVal stepVal va1 va2 hET.1 hStT hStNm hStEv hEnvSt hEnvA hva1 hva2
          have := hBB fnEnv ρ lvVal stepVal vb1 vb2 hET.2 hStT hStNm hStEv hEnvSt hEnvB hvb1 hvb2
          rw [hv1, hv2]; simp only [evalIntBinOp]; omega
  | .binOp .max a b, adv, hAdv => by
    unfold exprAdvanceUpperBound at hAdv
    split at hAdv
    · rename_i hnm; simp_bool at hnm; cases hAdv; exact exprAdvance_noMent _ hnm
    · cases ha : exprAdvanceUpperBound lv step a with
      | none => rw [ha] at hAdv; exact exprAdvanceFallback_sound hAdv
      | some advA =>
        cases hb : exprAdvanceUpperBound lv step b with
        | none => rw [ha, hb] at hAdv; exact exprAdvanceFallback_sound hAdv
        | some advB =>
          rw [ha, hb] at hAdv; cases hAdv
          obtain ⟨hA0, hAB⟩ := exprAdvanceUpperBound_sound ha
          obtain ⟨hB0, hBB⟩ := exprAdvanceUpperBound_sound hb
          refine ⟨by omega, fun fnEnv ρ lvVal stepVal vPrev vCur hET hStT hStNm hStEv hEnvSt hEnvE h1 h2 => ?_⟩
          simp only [isTotalArithExpr, Bool.and_eq_true] at hET
          have hEnvA := fun v (hv : exprMentionsVar v a = true) hne => hEnvE v (by simp [exprMentionsVar, hv]) hne
          have hEnvB := fun v (hv : exprMentionsVar v b = true) hne => hEnvE v (by simp [exprMentionsVar, hv]) hne
          obtain ⟨va1, vb1, hva1, hvb1, hv1⟩ := evalPureInt_binOp_unpack hET.1 hET.2 (intEnv_set hEnvA) (intEnv_set hEnvB) h1
          obtain ⟨va2, vb2, hva2, hvb2, hv2⟩ := evalPureInt_binOp_unpack hET.1 hET.2 (intEnv_set hEnvA) (intEnv_set hEnvB) h2
          have := hAB fnEnv ρ lvVal stepVal va1 va2 hET.1 hStT hStNm hStEv hEnvSt hEnvA hva1 hva2
          have := hBB fnEnv ρ lvVal stepVal vb1 vb2 hET.2 hStT hStNm hStEv hEnvSt hEnvB hvb1 hvb2
          rw [hv1, hv2]; simp only [evalIntBinOp]; omega
  | .binOp .add a b, adv, hAdv => by
    unfold exprAdvanceUpperBound at hAdv
    split at hAdv
    · rename_i hnm; simp_bool at hnm; cases hAdv; exact exprAdvance_noMent _ hnm
    · cases ha : exprAdvanceUpperBound lv step a with
      | none => rw [ha] at hAdv; exact exprAdvanceFallback_sound hAdv
      | some advA =>
        cases hb : exprAdvanceUpperBound lv step b with
        | none => rw [ha, hb] at hAdv; exact exprAdvanceFallback_sound hAdv
        | some advB =>
          rw [ha, hb] at hAdv; cases hAdv
          obtain ⟨hA0, hAB⟩ := exprAdvanceUpperBound_sound ha
          obtain ⟨hB0, hBB⟩ := exprAdvanceUpperBound_sound hb
          refine ⟨by omega, fun fnEnv ρ lvVal stepVal vPrev vCur hET hStT hStNm hStEv hEnvSt hEnvE h1 h2 => ?_⟩
          simp only [isTotalArithExpr, Bool.and_eq_true] at hET
          have hEnvA := fun v (hv : exprMentionsVar v a = true) hne => hEnvE v (by simp [exprMentionsVar, hv]) hne
          have hEnvB := fun v (hv : exprMentionsVar v b = true) hne => hEnvE v (by simp [exprMentionsVar, hv]) hne
          obtain ⟨va1, vb1, hva1, hvb1, hv1⟩ := evalPureInt_binOp_unpack hET.1 hET.2 (intEnv_set hEnvA) (intEnv_set hEnvB) h1
          obtain ⟨va2, vb2, hva2, hvb2, hv2⟩ := evalPureInt_binOp_unpack hET.1 hET.2 (intEnv_set hEnvA) (intEnv_set hEnvB) h2
          have := hAB fnEnv ρ lvVal stepVal va1 va2 hET.1 hStT hStNm hStEv hEnvSt hEnvA hva1 hva2
          have := hBB fnEnv ρ lvVal stepVal vb1 vb2 hET.2 hStT hStNm hStEv hEnvSt hEnvB hvb1 hvb2
          rw [hv1, hv2]; simp only [evalIntBinOp]; omega
  | .binOp .sub a b, adv, hAdv => by
    unfold exprAdvanceUpperBound at hAdv
    split at hAdv
    · rename_i hnm; simp_bool at hnm; cases hAdv; exact exprAdvance_noMent _ hnm
    · split at hAdv
      · rename_i hnmB; simp_bool at hnmB
        cases ha : exprAdvanceUpperBound lv step a with
        | none => rw [ha] at hAdv; exact exprAdvanceFallback_sound hAdv
        | some advA =>
          rw [ha] at hAdv; cases hAdv
          obtain ⟨hA0, hAB⟩ := exprAdvanceUpperBound_sound ha
          refine ⟨hA0, fun fnEnv ρ lvVal stepVal vPrev vCur hET hStT hStNm hStEv hEnvSt hEnvE h1 h2 => ?_⟩
          simp only [isTotalArithExpr, Bool.and_eq_true] at hET
          have hEnvA := fun v (hv : exprMentionsVar v a = true) hne => hEnvE v (by simp [exprMentionsVar, hv]) hne
          have hEnvB := fun v (hv : exprMentionsVar v b = true) hne => hEnvE v (by simp [exprMentionsVar, hv]) hne
          obtain ⟨va1, vb1, hva1, hvb1, hv1⟩ := evalPureInt_binOp_unpack hET.1 hET.2 (intEnv_set hEnvA) (intEnv_set hEnvB) h1
          obtain ⟨va2, vb2, hva2, hvb2, hv2⟩ := evalPureInt_binOp_unpack hET.1 hET.2 (intEnv_set hEnvA) (intEnv_set hEnvB) h2
          rw [evalPureInt_set_nonmention _ _ _ hnmB] at hvb1 hvb2
          rw [hvb1, Except.ok.injEq] at hvb2
          have := hAB fnEnv ρ lvVal stepVal va1 va2 hET.1 hStT hStNm hStEv hEnvSt hEnvA hva1 hva2
          rw [hv1, hv2]; simp only [evalIntBinOp]; omega
      · exact exprAdvanceFallback_sound hAdv
  | .const _, _, hAdv | .var _, _, hAdv | .not _, _, hAdv | .select _ _ _, _, hAdv
  | .bufField _ _, _, hAdv | .constBuf _, _, hAdv | .letE _ _, _, hAdv
  | .call _ _, _, hAdv | .intrinsic _ _, _, hAdv
  | .binOp .mul _ _, _, hAdv
  | .binOp .div _ _, _, hAdv | .binOp .mod _ _, _, hAdv | .binOp .eq _ _, _, hAdv
  | .binOp .ne _ _, _, hAdv | .binOp .lt _ _, _, hAdv | .binOp .le _ _, _, hAdv
  | .binOp .and _ _, _, hAdv | .binOp .or _ _, _, hAdv => by
    unfold exprAdvanceUpperBound at hAdv
    split at hAdv
    · rename_i hnm; simp_bool at hnm; cases hAdv; exact exprAdvance_noMent _ hnm
    · exact exprAdvanceFallback_sound hAdv

end Slinky.Builder
