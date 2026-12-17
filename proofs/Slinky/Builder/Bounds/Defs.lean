/-
Symbolic interval/box operations, ExprSafe preservation, dimEnv, and intervalEmptyGuard lemmas.
-/

module

public import Slinky.Builder.Sanitize
public import Slinky.Builder.Tactics

@[expose] public section

namespace Slinky.Builder

/-! ### Integer Arithmetic Lemmas -/

/-- Euclidean division by a positive constant `c > 0` is monotone. -/
theorem slinkyDiv_mono {a b c : Int} (hab : a ≤ b) (hc : 0 < c) : slinkyDiv a c ≤ slinkyDiv b c := by
  rw [slinkyDiv_eq_ediv a (by omega), slinkyDiv_eq_ediv b (by omega)]; exact Int.ediv_le_ediv hc hab

private theorem mul_in_endpoints {a b x y : Int} (hx : a ≤ x ∧ x ≤ b) :
    min (a * y) (b * y) ≤ x * y ∧ x * y ≤ max (a * y) (b * y) := by
  rcases le_total 0 y with hy | hy
  · have := Int.mul_le_mul_of_nonneg_right hx.1 hy; have := Int.mul_le_mul_of_nonneg_right hx.2 hy; omega
  · have := Int.mul_le_mul_of_nonpos_right hx.2 hy; have := Int.mul_le_mul_of_nonpos_right hx.1 hy; omega

/-- Every product `x * y` for `x ∈ [a₁, a₂]` and `y ∈ [b₁, b₂]` lies within the 4-corner hull. -/
theorem mul_in_four_corners {a₁ a₂ b₁ b₂ x y : Int} (hx : a₁ ≤ x ∧ x ≤ a₂) (hy : b₁ ≤ y ∧ y ≤ b₂) :
    min (min (a₁ * b₁) (a₁ * b₂)) (min (a₂ * b₁) (a₂ * b₂)) ≤ x * y ∧
    x * y ≤ max (max (a₁ * b₁) (a₁ * b₂)) (max (a₂ * b₁) (a₂ * b₂)) := by
  have := mul_in_endpoints (y := y) hx; have := mul_in_endpoints (y := a₁) hy; have := mul_in_endpoints (y := a₂) hy
  simp only [Int.mul_comm _ a₁, Int.mul_comm _ a₂] at *; omega

/-- The 4-corner multiplication hull is monotone on non-empty intervals. -/
theorem mul_four_corners_mono {a₁ a₂ a₁' a₂' b₁ b₂ b₁' b₂' : Int}
    (ha₁ : a₁' ≤ a₁) (ha : a₁ ≤ a₂) (ha₂ : a₂ ≤ a₂') (hb₁ : b₁' ≤ b₁) (hb : b₁ ≤ b₂) (hb₂ : b₂ ≤ b₂') :
    min (min (a₁' * b₁') (a₁' * b₂')) (min (a₂' * b₁') (a₂' * b₂')) ≤
      min (min (a₁ * b₁) (a₁ * b₂)) (min (a₂ * b₁) (a₂ * b₂)) ∧
    max (max (a₁ * b₁) (a₁ * b₂)) (max (a₂ * b₁) (a₂ * b₂)) ≤
      max (max (a₁' * b₁') (a₁' * b₂')) (max (a₂' * b₁') (a₂' * b₂')) := by
  have := mul_in_four_corners ⟨ha₁, le_trans ha ha₂⟩ ⟨hb₁, le_trans hb hb₂⟩
  have := mul_in_four_corners ⟨ha₁, le_trans ha ha₂⟩ ⟨le_trans hb₁ hb, hb₂⟩
  have := mul_in_four_corners ⟨le_trans ha₁ ha, ha₂⟩ ⟨hb₁, le_trans hb hb₂⟩
  have := mul_in_four_corners ⟨le_trans ha₁ ha, ha₂⟩ ⟨le_trans hb₁ hb, hb₂⟩; omega

/-! ### `exprHasNoBufField` & `exprUsesVarPred` Connection -/

mutual
/-- Whether `e` contains no `.bufField` nodes (true for all sanitized expressions). -/
def exprHasNoBufField : Expr → Bool
  | .var _ | .const _ | .constBuf _ => true
  | .bufField _ _ => false
  | .letE lets body => exprHasNoBufFieldLets lets && exprHasNoBufField body
  | .binOp _ a b => exprHasNoBufField a && exprHasNoBufField b
  | .not a => exprHasNoBufField a
  | .select c t f => exprHasNoBufField c && exprHasNoBufField t && exprHasNoBufField f
  | .intrinsic _ args => exprHasNoBufFieldOptList args
  | .call _ args => exprHasNoBufFieldList args

def exprHasNoBufFieldLets : List (Var × Expr) → Bool
  | [] => true
  | (_, e) :: rest => exprHasNoBufField e && exprHasNoBufFieldLets rest

def exprHasNoBufFieldOptList : List (Option Expr) → Bool
  | [] => true
  | none :: rest => exprHasNoBufFieldOptList rest
  | some e :: rest => exprHasNoBufField e && exprHasNoBufFieldOptList rest

def exprHasNoBufFieldList : List Expr → Bool
  | [] => true
  | e :: rest => exprHasNoBufField e && exprHasNoBufFieldList rest
end

mutual
theorem exprMentionsVar_imp_usesVarPred {p : Var → Bool} {v : Var} (hp : p v = true) :
    ∀ e : Expr, exprHasNoBufField e = true → exprMentionsVar v e = true → exprUsesVarPred p e = true
  | .var _, _, hm => by simp only [exprMentionsVar, beq_iff_eq] at hm; subst hm; simp [exprUsesVarPred, hp]
  | .bufField _ _, hnb, _ => by simp [exprHasNoBufField] at hnb
  | .const _, _, hm | .constBuf _, _, hm => by simp [exprMentionsVar] at hm
  | .letE l b, hnb, hm => by simp only [exprHasNoBufField, exprMentionsVar, exprUsesVarPred, Bool.and_eq_true, Bool.or_eq_true] at hnb hm ⊢; exact hm.imp (exprMentionsVarLets_imp_usesVarPred hp l hnb.1) (exprMentionsVar_imp_usesVarPred hp b hnb.2)
  | .binOp _ a b, hnb, hm => by simp only [exprHasNoBufField, exprMentionsVar, exprUsesVarPred, Bool.and_eq_true, Bool.or_eq_true] at hnb hm ⊢; exact hm.imp (exprMentionsVar_imp_usesVarPred hp a hnb.1) (exprMentionsVar_imp_usesVarPred hp b hnb.2)
  | .not a, hnb, hm => exprMentionsVar_imp_usesVarPred hp a hnb hm
  | .select c t f, hnb, hm => by simp only [exprHasNoBufField, exprMentionsVar, exprUsesVarPred, Bool.and_eq_true, Bool.or_eq_true] at hnb hm ⊢; exact hm.imp (·.imp (exprMentionsVar_imp_usesVarPred hp c hnb.1.1) (exprMentionsVar_imp_usesVarPred hp t hnb.1.2)) (exprMentionsVar_imp_usesVarPred hp f hnb.2)
  | .intrinsic _ args, hnb, hm => exprMentionsVarOptList_imp_usesVarPred hp args hnb hm
  | .call _ args, hnb, hm => exprMentionsVarList_imp_usesVarPred hp args hnb hm

theorem exprMentionsVarLets_imp_usesVarPred {p : Var → Bool} {v : Var} (hp : p v = true) :
    ∀ lets : List (Var × Expr), exprHasNoBufFieldLets lets = true → exprMentionsVarLets v lets = true → exprUsesVarPredLets p lets = true
  | [], _, hm => by simp [exprMentionsVarLets] at hm
  | (_, e) :: r, hnb, hm => by simp only [exprHasNoBufFieldLets, exprMentionsVarLets, exprUsesVarPredLets, Bool.and_eq_true, Bool.or_eq_true] at hnb hm ⊢; exact hm.imp (exprMentionsVar_imp_usesVarPred hp e hnb.1) (exprMentionsVarLets_imp_usesVarPred hp r hnb.2)

theorem exprMentionsVarOptList_imp_usesVarPred {p : Var → Bool} {v : Var} (hp : p v = true) :
    ∀ args : List (Option Expr), exprHasNoBufFieldOptList args = true → exprMentionsVarOptList v args = true → exprUsesVarPredOptList p args = true
  | [], _, hm => by simp [exprMentionsVarOptList] at hm
  | none :: r, hnb, hm => exprMentionsVarOptList_imp_usesVarPred hp r hnb hm
  | some e :: r, hnb, hm => by simp only [exprHasNoBufFieldOptList, exprMentionsVarOptList, exprUsesVarPredOptList, Bool.and_eq_true, Bool.or_eq_true] at hnb hm ⊢; exact hm.imp (exprMentionsVar_imp_usesVarPred hp e hnb.1) (exprMentionsVarOptList_imp_usesVarPred hp r hnb.2)

theorem exprMentionsVarList_imp_usesVarPred {p : Var → Bool} {v : Var} (hp : p v = true) :
    ∀ args : List Expr, exprHasNoBufFieldList args = true → exprMentionsVarList v args = true → exprUsesVarPredList p args = true
  | [], _, hm => by simp [exprMentionsVarList] at hm
  | e :: r, hnb, hm => by simp only [exprHasNoBufFieldList, exprMentionsVarList, exprUsesVarPredList, Bool.and_eq_true, Bool.or_eq_true] at hnb hm ⊢; exact hm.imp (exprMentionsVar_imp_usesVarPred hp e hnb.1) (exprMentionsVarList_imp_usesVarPred hp r hnb.2)
end

private theorem ex_bor {p q r : Var → Bool}
    (h : (∃ v, p v = true ∧ q v = true) ∨ (∃ v, p v = true ∧ r v = true)) :
    ∃ v, p v = true ∧ (q v || r v) = true :=
  h.elim (fun ⟨v, hp, hq⟩ => ⟨v, hp, by simp [hq]⟩) (fun ⟨v, hp, hr⟩ => ⟨v, hp, by simp [hr]⟩)

section
variable {p : Var → Bool}
mutual
theorem exprUsesVarPred_imp_mentionsVar :
    ∀ e : Expr, exprUsesVarPred p e = true → ∃ v, p v = true ∧ exprMentionsVar v e = true
  | .var sym, h => ⟨sym, h, by simp [exprMentionsVar]⟩
  | .bufField _ _, h | .const _, h | .constBuf _, h => by simp [exprUsesVarPred] at h
  | .letE l b, h => ex_bor ((Bool.or_eq_true _ _ |>.mp h).imp (exprUsesVarPredLets_imp_mentionsVar l) (exprUsesVarPred_imp_mentionsVar b))
  | .binOp _ a b, h => ex_bor ((Bool.or_eq_true _ _ |>.mp h).imp (exprUsesVarPred_imp_mentionsVar a) (exprUsesVarPred_imp_mentionsVar b))
  | .not a, h => exprUsesVarPred_imp_mentionsVar a h
  | .select c t f, h => ex_bor ((Bool.or_eq_true _ _ |>.mp h).imp (fun h => ex_bor ((Bool.or_eq_true _ _ |>.mp h).imp (exprUsesVarPred_imp_mentionsVar c) (exprUsesVarPred_imp_mentionsVar t))) (exprUsesVarPred_imp_mentionsVar f))
  | .intrinsic _ args, h => exprUsesVarPredOptList_imp_mentionsVar args h
  | .call _ args, h => exprUsesVarPredList_imp_mentionsVar args h

theorem exprUsesVarPredLets_imp_mentionsVar :
    ∀ lets : List (Var × Expr), exprUsesVarPredLets p lets = true → ∃ v, p v = true ∧ exprMentionsVarLets v lets = true
  | [], h => by simp [exprUsesVarPredLets] at h
  | (_, e) :: r, h => ex_bor ((Bool.or_eq_true _ _ |>.mp h).imp (exprUsesVarPred_imp_mentionsVar e) (exprUsesVarPredLets_imp_mentionsVar r))

theorem exprUsesVarPredOptList_imp_mentionsVar :
    ∀ args : List (Option Expr), exprUsesVarPredOptList p args = true → ∃ v, p v = true ∧ exprMentionsVarOptList v args = true
  | [], h => by simp [exprUsesVarPredOptList] at h
  | none :: r, h => exprUsesVarPredOptList_imp_mentionsVar r h
  | some e :: r, h => ex_bor ((Bool.or_eq_true _ _ |>.mp h).imp (exprUsesVarPred_imp_mentionsVar e) (exprUsesVarPredOptList_imp_mentionsVar r))

theorem exprUsesVarPredList_imp_mentionsVar :
    ∀ args : List Expr, exprUsesVarPredList p args = true → ∃ v, p v = true ∧ exprMentionsVarList v args = true
  | [], h => by simp [exprUsesVarPredList] at h
  | e :: r, h => ex_bor ((Bool.or_eq_true _ _ |>.mp h).imp (exprUsesVarPred_imp_mentionsVar e) (exprUsesVarPredList_imp_mentionsVar r))
end
end

mutual
theorem exprUsesVarPred_congr {p q : Var → Bool} (h : ∀ v, p v = q v) :
    ∀ e : Expr, exprUsesVarPred p e = exprUsesVarPred q e
  | .var sym => h sym
  | .bufField _ _ | .const _ | .constBuf _ => rfl
  | .letE l b => by simp [exprUsesVarPred, exprUsesVarPredLets_congr h l, exprUsesVarPred_congr h b]
  | .binOp _ a b => by simp [exprUsesVarPred, exprUsesVarPred_congr h a, exprUsesVarPred_congr h b]
  | .not a => exprUsesVarPred_congr h a
  | .select c t f => by simp [exprUsesVarPred, exprUsesVarPred_congr h c, exprUsesVarPred_congr h t, exprUsesVarPred_congr h f]
  | .intrinsic _ args => exprUsesVarPredOptList_congr h args
  | .call _ args => exprUsesVarPredList_congr h args

theorem exprUsesVarPredLets_congr {p q : Var → Bool} (h : ∀ v, p v = q v) :
    ∀ lets : List (Var × Expr), exprUsesVarPredLets p lets = exprUsesVarPredLets q lets
  | [] => rfl
  | (_, e) :: r => by simp [exprUsesVarPredLets, exprUsesVarPred_congr h e, exprUsesVarPredLets_congr h r]

theorem exprUsesVarPredOptList_congr {p q : Var → Bool} (h : ∀ v, p v = q v) :
    ∀ args : List (Option Expr), exprUsesVarPredOptList p args = exprUsesVarPredOptList q args
  | [] => rfl
  | none :: r => exprUsesVarPredOptList_congr h r
  | some e :: r => by simp [exprUsesVarPredOptList, exprUsesVarPred_congr h e, exprUsesVarPredOptList_congr h r]

theorem exprUsesVarPredList_congr {p q : Var → Bool} (h : ∀ v, p v = q v) :
    ∀ args : List Expr, exprUsesVarPredList p args = exprUsesVarPredList q args
  | [] => rfl
  | e :: r => by simp [exprUsesVarPredList, exprUsesVarPred_congr h e, exprUsesVarPredList_congr h r]
end

local macro "peel_bind " h:ident : tactic =>
  `(tactic| simp only [bind_except_eq_ok, Prod.exists, Except.ok.injEq, Prod.mk.injEq] at $h:ident)

mutual
/-- Every expression produced by `sanitizeExpr` contains no `.bufField` nodes. -/
theorem sanitizeExpr_noBufField {san san' : Sanitizer} {locals : List Var} :
    ∀ (e : Expr) {e' : Expr}, sanitizeExpr san locals e = .ok (e', san') → exprHasNoBufField e' = true
  | .var _, _, h | .bufField _ _, _, h => by simp only [sanitizeExpr] at h; split at h <;> first | (solve | simp at h) | (peel_monad at h; rw [← h.1]; rfl)
  | .const _, _, h | .constBuf _, _, h => by simp only [sanitizeExpr] at h; peel_monad at h; rw [← h.1]; rfl
  | .letE l b, _, h => by simp only [sanitizeExpr] at h; peel_bind h; rcases h with ⟨_, _, _, h1, _, _, h2, rfl, _⟩; simp [exprHasNoBufField, sanitizeLets_noBufField l h1, sanitizeExpr_noBufField b h2]
  | .binOp _ a b, _, h => by simp only [sanitizeExpr] at h; peel_bind h; rcases h with ⟨_, _, h1, _, _, h2, rfl, _⟩; simp [exprHasNoBufField, sanitizeExpr_noBufField a h1, sanitizeExpr_noBufField b h2]
  | .not a, _, h => by simp only [sanitizeExpr] at h; peel_bind h; rcases h with ⟨_, _, h1, rfl, _⟩; simpa [exprHasNoBufField] using sanitizeExpr_noBufField a h1
  | .select c t f, _, h => by simp only [sanitizeExpr] at h; peel_bind h; rcases h with ⟨_, _, h1, _, _, h2, _, _, h3, rfl, _⟩; simp [exprHasNoBufField, sanitizeExpr_noBufField c h1, sanitizeExpr_noBufField t h2, sanitizeExpr_noBufField f h3]
  | .call _ args, _, h => by simp only [sanitizeExpr] at h; peel_bind h; rcases h with ⟨_, _, h1, rfl, _⟩; exact sanitizeExprList_noBufField args h1
  | .intrinsic fn args, _, h => by
    cases fn with
    | bufferAt =>
      rcases args with _ | ⟨_ | a, rest⟩ <;> try simp [sanitizeExpr] at h
      cases a <;> simp only [sanitizeExpr] at h <;> try simp at h
      split at h <;> (try split at h) <;> first | (solve | simp at h) | (peel_bind h; rcases h with ⟨_, _, _, rfl, _⟩; rfl)
    | bufferSizeBytes | validateBuffer =>
      rcases args with _ | ⟨_ | a, _ | _⟩ <;> try simp [sanitizeExpr] at h
      cases a <;> simp only [sanitizeExpr] at h <;> try simp at h
      split at h <;> first | (solve | simp at h) | (peel_monad at h; rw [← h.1]; rfl)
    | abs | andThen | orElse => simp only [sanitizeExpr, isPureIntrinsic, ↓reduceIte] at h; peel_bind h; rcases h with ⟨_, _, h1, rfl, _⟩; exact sanitizeOptExprList_noBufField args h1
    | _ => simp [sanitizeExpr, isPureIntrinsic] at h
termination_by e => sizeOf e

theorem sanitizeLets_noBufField {san san' : Sanitizer} {locals locals' : List Var} :
    ∀ (lets : List (Var × Expr)) {lets' : List (Var × Expr)},
      sanitizeLets san locals lets = .ok (lets', locals', san') → exprHasNoBufFieldLets lets' = true
  | [], _, h => by simp only [sanitizeLets] at h; peel_monad at h; rw [← h.1]; rfl
  | (_, e) :: r, _, h => by
    simp only [sanitizeLets] at h; split at h; · simp at h
    split at h; · simp at h
    peel_bind h; rcases h with ⟨_, _, h1, _, _, _, h2, rfl, _⟩
    simp [exprHasNoBufFieldLets, sanitizeExpr_noBufField e h1, sanitizeLets_noBufField r h2]
termination_by lets => sizeOf lets

theorem sanitizeOptExprList_noBufField {san san' : Sanitizer} {locals : List Var} :
    ∀ (args : List (Option Expr)) {args' : List (Option Expr)},
      sanitizeOptExprList san locals args = .ok (args', san') → exprHasNoBufFieldOptList args' = true
  | [], _, h => by simp only [sanitizeOptExprList] at h; peel_monad at h; rw [← h.1]; rfl
  | none :: r, _, h => by simp only [sanitizeOptExprList] at h; peel_bind h; rcases h with ⟨_, _, h1, rfl, _⟩; simpa [exprHasNoBufFieldOptList] using sanitizeOptExprList_noBufField r h1
  | some a :: r, _, h => by simp only [sanitizeOptExprList] at h; peel_bind h; rcases h with ⟨_, _, h1, _, _, h2, rfl, _⟩; simp [exprHasNoBufFieldOptList, sanitizeExpr_noBufField a h1, sanitizeOptExprList_noBufField r h2]
termination_by args => sizeOf args

theorem sanitizeExprList_noBufField {san san' : Sanitizer} {locals : List Var} :
    ∀ (args : List Expr) {args' : List Expr},
      sanitizeExprList san locals args = .ok (args', san') → exprHasNoBufFieldList args' = true
  | [], _, h => by simp only [sanitizeExprList] at h; peel_monad at h; rw [← h.1]; rfl
  | a :: r, _, h => by simp only [sanitizeExprList] at h; peel_bind h; rcases h with ⟨_, _, h1, _, _, h2, rfl, _⟩; simp [exprHasNoBufFieldList, sanitizeExpr_noBufField a h1, sanitizeExprList_noBufField r h2]
termination_by args => sizeOf args
end

/-! ### Pure `evalPureInt` & `evalPureInterval` Lemmas -/

private theorem evalPureInt_evalExpr_iff {fnEnv : PureExprEnv} {ρ : Env} {e : Expr} {n : Int} :
    evalPureInt fnEnv ρ e = .ok n ↔ ∃ st, evalExpr fnEnv (fun _ => false) ρ {} e = .ok (.int n, st) := by
  rw [evalPureInt_eq_ok_iff]; unfold evalPureExpr; peel_monad
  exact ⟨fun ⟨⟨_, s⟩, h, rfl⟩ => ⟨s, h⟩, fun ⟨s, h⟩ => ⟨(.int n, s), h, rfl⟩⟩

private theorem evalBinOp_arith_eq_ok {op : BinOp} {a b r : RuntimeVal}
    (hop : op = .add ∨ op = .sub ∨ op = .mul ∨ op = .div ∨ op = .mod ∨ op = .min ∨ op = .max)
    (h : evalBinOp op a b = .ok r) : ∃ va vb, a = .int va ∧ b = .int vb ∧ r = .int (evalIntBinOp op va vb) := by
  unfold evalBinOp at h; split at h
  · cases h; exact ⟨_, _, rfl, rfl, rfl⟩
  all_goals first | simp at hop | cases h

theorem evalPureInt_const (fnEnv : PureExprEnv) (ρ : Env) (k : Int) :
    evalPureInt fnEnv ρ (.const k) = .ok k := by
  simp [evalPureInt, evalPureExpr, evalExpr, Except.map, bind, Except.bind]

section
variable {fnEnv : PureExprEnv} {ρ : Env}

theorem evalPureInt_binOp {op : BinOp} {a b : Expr} {va vb : Int} (hpb : isPureExpr b = true)
    (ha : evalPureInt fnEnv ρ a = .ok va) (hb : evalPureInt fnEnv ρ b = .ok vb) :
    evalPureInt fnEnv ρ (.binOp op a b) = .ok (evalIntBinOp op va vb) := by
  obtain ⟨sa, hsa⟩ := evalPureInt_evalExpr_iff.mp ha; rw [evalPureInt_evalExpr_iff]
  exact ⟨sa, by simp only [evalExpr, bind, Except.bind, hsa, evalExpr_eq_evalPureExpr hpb, evalPureInt_eq_ok_iff.mp hb, evalBinOp, Except.map]⟩

theorem evalPureInt_binOp_inv {op : BinOp} {a b : Expr} {x : Int}
    (hop : op = .add ∨ op = .sub ∨ op = .mul ∨ op = .div ∨ op = .mod ∨ op = .min ∨ op = .max)
    (hpb : isPureExpr b = true) (h : evalPureInt fnEnv ρ (.binOp op a b) = .ok x) :
    ∃ va vb, evalPureInt fnEnv ρ a = .ok va ∧ evalPureInt fnEnv ρ b = .ok vb ∧ x = evalIntBinOp op va vb := by
  obtain ⟨st, h⟩ := evalPureInt_evalExpr_iff.mp h
  simp only [evalExpr, bind_except_eq_ok, Prod.exists, Except.ok.injEq, Prod.mk.injEq] at h
  rcases h with ⟨rva, sa, ha, h⟩; rw [evalExpr_eq_evalPureExpr hpb] at h; simp only [slinky_inv, Prod.mk.injEq] at h
  obtain ⟨_, _, ⟨rvb, hb, rfl, _⟩, _, hbin, rfl, _⟩ := h
  obtain ⟨va, vb, rfl, rfl, hxeq⟩ := evalBinOp_arith_eq_ok hop hbin
  exact ⟨va, vb, evalPureInt_evalExpr_iff.mpr ⟨sa, ha⟩, evalPureInt_eq_ok_iff.mpr hb, by cases hxeq; rfl⟩

theorem evalPureInt_select {c t f : Expr} {vc : Int} (hpt : isPureExpr t = true) (hpf : isPureExpr f = true)
    (hc : evalPureInt fnEnv ρ c = .ok vc) :
    evalPureInt fnEnv ρ (.select c t f) = if vc != 0 then evalPureInt fnEnv ρ t else evalPureInt fnEnv ρ f := by
  obtain ⟨sc, hsc⟩ := evalPureInt_evalExpr_iff.mp hc; unfold evalPureInt
  conv_lhs => unfold evalPureExpr; simp only [evalExpr, bind, Except.bind, hsc, RuntimeVal.isTruthy]
  by_cases hvc : (vc != 0) = true <;> simp only [hvc, ↓reduceIte, Bool.false_eq_true]
  · rw [evalExpr_eq_evalPureExpr hpt]; cases evalPureExpr fnEnv ρ t <;> rfl
  · rw [evalExpr_eq_evalPureExpr hpf]; cases evalPureExpr fnEnv ρ f <;> rfl

theorem evalPureInt_select_inv {c t f : Expr} {x : Int} (hpt : isPureExpr t = true) (hpf : isPureExpr f = true)
    (h : evalPureInt fnEnv ρ (.select c t f) = .ok x) :
    evalPureInt fnEnv ρ t = .ok x ∨ evalPureInt fnEnv ρ f = .ok x := by
  obtain ⟨st, h⟩ := evalPureInt_evalExpr_iff.mp h
  simp only [evalExpr, bind_except_eq_ok, Prod.exists] at h; rcases h with ⟨_, _, _, h⟩; split at h
  · rw [evalExpr_eq_evalPureExpr hpt] at h; peel_monad at h; rcases h with ⟨_, ht, rfl, _⟩; exact .inl (evalPureInt_eq_ok_iff.mpr ht)
  · rw [evalExpr_eq_evalPureExpr hpf] at h; peel_monad at h; rcases h with ⟨_, hf, rfl, _⟩; exact .inr (evalPureInt_eq_ok_iff.mpr hf)

theorem evalPureInt_abs_inv {a : Expr} {x : Int} (h : evalPureInt fnEnv ρ (.intrinsic .abs [some a]) = .ok x) :
    ∃ va, evalPureInt fnEnv ρ a = .ok va ∧ x = Int.ofNat va.natAbs := by
  obtain ⟨st, h⟩ := evalPureInt_evalExpr_iff.mp h
  simp only [evalExpr, bind_except_eq_ok, Prod.exists] at h; rcases h with ⟨rva, sa, ha, h⟩
  cases rva <;> peel_monad at h <;> try contradiction
  exact ⟨_, evalPureInt_evalExpr_iff.mpr ⟨sa, ha⟩, by cases h.1; rfl⟩
end

/-- Clean endpoint predicate matching an optional `Expr` against an evaluated optional `Int`. -/
abbrev OptEndpointEval (fnEnv : PureExprEnv) (ρ : Env) (e? : Option Expr) (v? : Option Int) : Prop :=
  match e?, v? with
  | some e, some v => evalPureInt fnEnv ρ e = .ok v
  | none, none => True
  | _, _ => False

/-- Clean endpoint characterization of `evalPureInterval fnEnv ρ iv = .ok (lo?, hi?)`. -/
theorem evalPureInterval_iff (fnEnv : PureExprEnv) (ρ : Env) (iv : IntervalExpr) (lo? hi? : Option Int) :
    evalPureInterval fnEnv ρ iv = .ok (lo?, hi?) ↔
      OptEndpointEval fnEnv ρ iv.min lo? ∧ OptEndpointEval fnEnv ρ iv.max hi? := by
  rcases iv with ⟨_ | eMin, _ | eMax⟩ <;> unfold evalPureInterval <;>
    simp only [slinky_inv, Except.ok.injEq, Prod.mk.injEq] <;>
    cases lo? <;> cases hi? <;> simp only [OptEndpointEval] <;> grind

/-! ### Concrete Optional-Endpoint Interval Properties -/

/-- Membership in an optional-endpoint interval `(lo?, hi?)`. -/
def OptIntervalContains (oi : Option Int × Option Int) (x : Int) : Prop :=
  (∀ lo, oi.1 = some lo → lo ≤ x) ∧ (∀ hi, oi.2 = some hi → x ≤ hi)

/-- Empty-aware union of two concrete optional-endpoint intervals. -/
def optIntervalEmptyAwareUnion (a b : Option Int × Option Int) : Option Int × Option Int :=
  match a.1, a.2, b.1, b.2 with
  | some la, some ha, some lb, some hb =>
    if ha < la then (some lb, some hb)
    else if hb < lb then (some la, some ha)
    else (some (min la lb), some (max ha hb))
  | _, _, _, _ => optIntervalUnion a b

theorem optIntervalSubset_refl (a : Option Int × Option Int) : OptIntervalSubset a a :=
  .inr ⟨fun lo h => ⟨lo, h, le_refl _⟩, fun hi h => ⟨hi, h, le_refl _⟩⟩

theorem optIntervalSubset_trans {a b c : Option Int × Option Int}
    (hab : OptIntervalSubset a b) (hbc : OptIntervalSubset b c) : OptIntervalSubset a c := by
  rcases hab with h | ⟨hloAB, hhiAB⟩; · exact .inl h
  rcases hbc with ⟨loB, hiB, h1, h2, hlt⟩ | ⟨hloBC, hhiBC⟩
  · obtain ⟨loA, hloA, _⟩ := hloAB loB h1; obtain ⟨hiA, hhiA, _⟩ := hhiAB hiB h2; exact .inl ⟨loA, hiA, hloA, hhiA, by omega⟩
  · exact .inr ⟨fun loC hC => let ⟨_, hB, h1⟩ := hloBC loC hC; let ⟨_, hA, h2⟩ := hloAB _ hB; ⟨_, hA, le_trans h1 h2⟩,
                fun hiC hC => let ⟨_, hB, h1⟩ := hhiBC hiC hC; let ⟨_, hA, h2⟩ := hhiAB _ hB; ⟨_, hA, le_trans h2 h1⟩⟩

theorem optIntervalSubset_empty (b : Option Int × Option Int) : OptIntervalSubset (some 1, some 0) b :=
  Or.inl ⟨1, 0, rfl, rfl, by omega⟩

theorem optIntervalSubset_bounded_of_target {a : Option Int × Option Int} {lc hc : Int}
    (h : OptIntervalSubset a (some lc, some hc)) : ∃ la ha, a = (some la, some ha) := by
  rcases a with ⟨a1, a2⟩; rcases h with ⟨lo, hi, h1, h2, _⟩ | ⟨hlo, hhi⟩
  · simp only at h1 h2; exact ⟨lo, hi, by rw [h1, h2]⟩
  · obtain ⟨lo, h1, _⟩ := hlo lc rfl; obtain ⟨hi, h2, _⟩ := hhi hc rfl; simp only at h1 h2; exact ⟨lo, hi, by rw [h1, h2]⟩

section
variable {a b : Option Int × Option Int}

theorem optIntervalSubset_contains (hsub : OptIntervalSubset a b) {x : Int} (hx : OptIntervalContains a x) :
    OptIntervalContains b x := by
  rcases hsub with ⟨lo, hi, h1, h2, hlt⟩ | ⟨hlo, hhi⟩
  · have := hx.1 lo h1; have := hx.2 hi h2; omega
  · exact ⟨fun lo h => let ⟨_, hA, hle⟩ := hlo lo h; le_trans hle (hx.1 _ hA),
           fun hi h => let ⟨_, hA, hle⟩ := hhi hi h; le_trans (hx.2 _ hA) hle⟩

theorem optIntervalEmptyAwareUnion_contains_left {x : Int} (hx : OptIntervalContains a x) :
    OptIntervalContains (optIntervalEmptyAwareUnion a b) x := by
  rcases a with ⟨_ | la, _ | ha⟩ <;> rcases b with ⟨_ | lb, _ | hb⟩ <;>
    simp only [optIntervalEmptyAwareUnion, optIntervalUnion, OptIntervalContains] at hx ⊢ <;>
    (try split_ifs) <;> simp only [Option.some.injEq, reduceCtorEq, false_implies, implies_true, forall_eq', true_and, and_true] at hx ⊢ <;> omega

theorem optIntervalEmptyAwareUnion_contains_right {x : Int} (hx : OptIntervalContains b x) :
    OptIntervalContains (optIntervalEmptyAwareUnion a b) x := by
  rcases a with ⟨_ | la, _ | ha⟩ <;> rcases b with ⟨_ | lb, _ | hb⟩ <;>
    simp only [optIntervalEmptyAwareUnion, optIntervalUnion, OptIntervalContains] at hx ⊢ <;>
    (try split_ifs) <;> simp only [Option.some.injEq, reduceCtorEq, false_implies, implies_true, forall_eq', true_and, and_true] at hx ⊢ <;> omega

theorem optIntervalEmptyAwareUnion_subset_bounded {lc hc : Int}
    (hac : OptIntervalSubset a (some lc, some hc)) (hbc : OptIntervalSubset b (some lc, some hc)) :
    OptIntervalSubset (optIntervalEmptyAwareUnion a b) (some lc, some hc) := by
  obtain ⟨la, ha, rfl⟩ := optIntervalSubset_bounded_of_target hac; obtain ⟨lb, hb, rfl⟩ := optIntervalSubset_bounded_of_target hbc
  unfold optIntervalEmptyAwareUnion; dsimp only; split_ifs with hA hB
  · exact hbc
  · exact hac
  · simp only [OptIntervalSubset, Option.some.injEq, exists_and_left, exists_eq_left', forall_eq'] at hac hbc ⊢; omega

theorem optIntervalEmptyAwareUnion_mono_interval {ivA ivB : Interval}
    (hA : OptIntervalSubset a (some ivA.min, some ivA.max)) (hB : OptIntervalSubset b (some ivB.min, some ivB.max)) :
    OptIntervalSubset (optIntervalEmptyAwareUnion a b) (some (Interval.union ivA ivB).min, some (Interval.union ivA ivB).max) :=
  optIntervalEmptyAwareUnion_subset_bounded
    (optIntervalSubset_trans hA (.inr ⟨fun _ h => ⟨ivA.min, rfl, by simp [Interval.union] at h; omega⟩,
                                       fun _ h => ⟨ivA.max, rfl, by simp [Interval.union] at h; omega⟩⟩))
    (optIntervalSubset_trans hB (.inr ⟨fun _ h => ⟨ivB.min, rfl, by simp [Interval.union] at h; omega⟩,
                                       fun _ h => ⟨ivB.max, rfl, by simp [Interval.union] at h; omega⟩⟩))
end

theorem optIntervalIntersect_contains_iff (a b : Option Int × Option Int) (x : Int) :
    OptIntervalContains (optIntervalIntersect a b) x ↔ OptIntervalContains a x ∧ OptIntervalContains b x := by
  rcases a with ⟨la?, ha?⟩; rcases b with ⟨lb?, hb?⟩; unfold OptIntervalContains
  suffices ((∀ lo, (optIntervalIntersect (la?, ha?) (lb?, hb?)).1 = some lo → lo ≤ x) ↔ (∀ lo, la? = some lo → lo ≤ x) ∧ (∀ lo, lb? = some lo → lo ≤ x)) ∧
           ((∀ hi, (optIntervalIntersect (la?, ha?) (lb?, hb?)).2 = some hi → x ≤ hi) ↔ (∀ hi, ha? = some hi → x ≤ hi) ∧ (∀ hi, hb? = some hi → x ≤ hi)) by
    rw [this.1, this.2]; exact and_and_and_comm
  exact ⟨by cases la? <;> cases lb? <;> simp only [optIntervalIntersect, Option.some.injEq, reduceCtorEq, false_implies, implies_true, forall_eq', true_and, and_true]; omega,
         by cases ha? <;> cases hb? <;> simp only [optIntervalIntersect, Option.some.injEq, reduceCtorEq, false_implies, implies_true, forall_eq', true_and, and_true]; omega⟩

theorem optIntervalIntersect_mono_left {a₁ a₂ b : Option Int × Option Int} (h : OptIntervalSubset a₁ a₂) :
    OptIntervalSubset (optIntervalIntersect a₁ b) (optIntervalIntersect a₂ b) := by
  rcases a₁ with ⟨la₁?, ha₁?⟩; rcases a₂ with ⟨la₂?, ha₂?⟩; rcases b with ⟨lb?, hb?⟩
  rcases h with ⟨lo1, hi1, h1, h2, hlt⟩ | ⟨hlo, hhi⟩
  · simp only at h1 h2; subst h1 h2; left; cases lb? <;> cases hb? <;> exact ⟨_, _, rfl, rfl, by omega⟩
  · right; refine ⟨?_, ?_⟩
    · cases la₁? <;> cases la₂? <;> cases lb? <;>
        simp only [optIntervalIntersect, Option.some.injEq, reduceCtorEq, false_implies, implies_true, forall_eq', exists_eq_left'] at hlo ⊢ <;>
        first | trivial | omega | (obtain ⟨_, h, _⟩ := hlo; cases h)
    · cases ha₁? <;> cases ha₂? <;> cases hb? <;>
        simp only [optIntervalIntersect, Option.some.injEq, reduceCtorEq, false_implies, implies_true, forall_eq', exists_eq_left'] at hhi ⊢ <;>
        first | trivial | omega | (obtain ⟨_, h, _⟩ := hhi; cases h)

theorem bufferCoversOptInterval_mono_bounded {b : BufferVal} {d : Nat} {a : Option Int × Option Int} {lc hc : Int}
    (hsub : OptIntervalSubset a (some lc, some hc)) (hcov : BufferCoversOptInterval b d (some lc, some hc)) :
    BufferCoversOptInterval b d a := by
  rcases hsub with h | ⟨hlo, hhi⟩; · exact .inl h
  rcases hcov with ⟨loC, hiC, h1, h2, hlt⟩ | hbc | ⟨hmin, hmax⟩
  · obtain ⟨_, hA1, _⟩ := hlo loC h1; obtain ⟨_, hA2, _⟩ := hhi hiC h2; exact .inl ⟨_, _, hA1, hA2, by omega⟩
  · exact .inr (.inl hbc)
  · obtain ⟨_, hA1, hleLo⟩ := hlo lc rfl; obtain ⟨_, hA2, hleHi⟩ := hhi hc rfl
    exact .inr (.inr ⟨fun _ h => by rw [hA1] at h; cases h; exact le_trans (hmin lc rfl) hleLo,
                      fun _ h => by rw [hA2] at h; cases h; exact le_trans hleHi (hmax hc rfl)⟩)

/-! ### Symbolic Interval & Box Operations -/

/-- Canonical symbolic empty interval `[1, 0]`. -/
def emptyIntervalExpr : IntervalExpr := ⟨some (.const 1), some (.const 0)⟩

/-- Whether both endpoints of a symbolic `IntervalExpr` are defined. -/
def isBoundedInterval (iv : IntervalExpr) : Bool :=
  iv.min.isSome && iv.max.isSome

/-- Whether every dimension of a symbolic `BoxExpr` has both endpoints defined. -/
def isBoundedBox (box : BoxExpr) : Bool :=
  box.all isBoundedInterval

/-- Symbolic emptiness test `hi < lo` for a bounded `IntervalExpr`. -/
def intervalIsEmptyExpr (iv : IntervalExpr) : Option Expr :=
  match iv.min, iv.max with
  | some lo, some hi => some (.lt hi lo)
  | _, _ => none

/-- Empty-aware symbolic union of two `IntervalExpr`s. -/
def emptyAwareIntervalUnion (a b : IntervalExpr) : IntervalExpr :=
  match a.min, a.max, b.min, b.max with
  | some la, some ha, some lb, some hb =>
    let aEmpty := Expr.lt ha la
    let bEmpty := Expr.lt hb lb
    ⟨some (.select aEmpty lb (.select bEmpty la (.min la lb))),
     some (.select aEmpty hb (.select bEmpty ha (.max ha hb)))⟩
  | _, _, _, _ => IntervalExpr.union a b

/-- Guard a bounded `IntervalExpr` by an emptiness condition `cond` (yielding `[1, 0]` when truthy). -/
def guardIntervalByEmpty (cond : Expr) (iv : IntervalExpr) : IntervalExpr :=
  match iv.min, iv.max with
  | some lo, some hi => ⟨some (.select cond (.const 1) lo), some (.select cond (.const 0) hi)⟩
  | _, _ => iv

/-- Structural symbolic interval arithmetic mirroring `Correctness.evalExprBounds` 1-to-1. -/
def rawBoundsOfExpr (dimBounds : Var → Option IntervalExpr) (e : Expr) : IntervalExpr :=
  if !exprUsesVarPred (fun v => (dimBounds v).isSome) e then
    ⟨some e, some e⟩
  else
    match e with
    | .const k => ⟨some (.const k), some (.const k)⟩
    | .var v =>
      match dimBounds v with
      | some iv => iv
      | none => ⟨some (.var v), some (.var v)⟩
    | .binOp .add a b =>
      let ia := rawBoundsOfExpr dimBounds a
      let ib := rawBoundsOfExpr dimBounds b
      ⟨ia.min.bind (fun x => ib.min.map (Expr.add x ·)),
       ia.max.bind (fun x => ib.max.map (Expr.add x ·))⟩
    | .binOp .sub a b =>
      let ia := rawBoundsOfExpr dimBounds a
      let ib := rawBoundsOfExpr dimBounds b
      ⟨ia.min.bind (fun x => ib.max.map (Expr.sub x ·)),
       ia.max.bind (fun x => ib.min.map (Expr.sub x ·))⟩
    | .binOp .min a b =>
      let ia := rawBoundsOfExpr dimBounds a
      let ib := rawBoundsOfExpr dimBounds b
      ⟨ia.min.bind (fun x => ib.min.map (Expr.min x ·)),
       ia.max.bind (fun x => ib.max.map (Expr.min x ·))⟩
    | .binOp .max a b =>
      let ia := rawBoundsOfExpr dimBounds a
      let ib := rawBoundsOfExpr dimBounds b
      ⟨ia.min.bind (fun x => ib.min.map (Expr.max x ·)),
       ia.max.bind (fun x => ib.max.map (Expr.max x ·))⟩
    | .binOp .mul a b =>
      let ia := rawBoundsOfExpr dimBounds a
      let ib := rawBoundsOfExpr dimBounds b
      match ia.min, ia.max, ib.min, ib.max with
      | some a₁, some a₂, some b₁, some b₂ =>
        let p₁ := Expr.mul a₁ b₁; let p₂ := Expr.mul a₁ b₂
        let p₃ := Expr.mul a₂ b₁; let p₄ := Expr.mul a₂ b₂
        ⟨some (Expr.min (Expr.min p₁ p₂) (Expr.min p₃ p₄)),
         some (Expr.max (Expr.max p₁ p₂) (Expr.max p₃ p₄))⟩
      | _, _, _, _ => IntervalExpr.all
    | .binOp .div a (.const c) =>
      if c > 0 then
        let ia := rawBoundsOfExpr dimBounds a
        ⟨ia.min.map (Expr.div · (.const c)),
         ia.max.map (Expr.div · (.const c))⟩
      else
        IntervalExpr.all
    | .binOp .mod _ (.const c) =>
      if c > 0 then ⟨some (.const 0), some (.const (c - 1))⟩
      else IntervalExpr.all
    | .intrinsic .abs [some a] =>
      let ia := rawBoundsOfExpr dimBounds a
      match ia.min, ia.max with
      | some lo, some hi => ⟨some (.const 0), some (Expr.max (Expr.sub (.const 0) lo) hi)⟩
      | _, _ => ⟨some (.const 0), none⟩
    | .select _ t f =>
      IntervalExpr.union (rawBoundsOfExpr dimBounds t) (rawBoundsOfExpr dimBounds f)
    | _ => IntervalExpr.all

/-- Lookup a dimension variable in an association-list environment. -/
def dimEnvLookup (dimEnv : List (Var × IntervalExpr)) (v : Var) : Option IntervalExpr :=
  (dimEnv.find? (fun p => p.1 == v)).map Prod.snd

/-- Insert or empty-aware-union a dimension variable binding in `dimEnv`. -/
def updateDimEnv (dimEnv : List (Var × IntervalExpr)) (dv : Var) (iv : IntervalExpr) :
    List (Var × IntervalExpr) :=
  match dimEnv with
  | [] => [(dv, iv)]
  | (k, prev) :: rest =>
    if k == dv then (k, emptyAwareIntervalUnion prev iv) :: rest
    else (k, prev) :: updateDimEnv rest dv iv

/-- Collect output dimension bounds for `f` into a deduplicated association list,
    matching `Correctness.collectOutputDimBounds`. -/
def collectSymOutputDimEnv (f : Func) (slices : List (Option Expr)) (outBoxes : List BoxExpr) :
    List (Var × IntervalExpr) :=
  (f.outputs.zip outBoxes).foldl (fun env (o, ob) =>
    (o.dims.zipIdx).foldl (fun env' (dv, d) =>
      let od := unslicedDim slices d
      match ob[od]? with
      | some iv => updateDimEnv env' dv iv
      | none => env') env) []

/-- Disjunction of emptiness checks for every variable in `dimEnv` used by `iv`. -/
def intervalEmptyGuard (dimEnv : List (Var × IntervalExpr)) (iv : IntervalExpr) : Option Expr :=
  let usesVar (v : Var) : Bool :=
    (iv.min.map (exprUsesVarPred (· == v))).getD false ||
    (iv.max.map (exprUsesVarPred (· == v))).getD false
  let usedEmpty := dimEnv.filterMap fun (v, div) =>
    if usesVar v then intervalIsEmptyExpr div else none
  match usedEmpty with
  | [] => none
  | c :: cs => some (cs.foldl Expr.or c)

/-- Intersect `raw` with an optional non-trivial `inputCrop` interval. -/
def cropRawInterval (raw : IntervalExpr) (crop? : Option IntervalExpr) : IntervalExpr :=
  match crop? with
  | some ic =>
    if ic.min.isSome || ic.max.isSome then IntervalExpr.intersect raw ic else raw
  | none => raw

/-- Symbolic interval evaluation of `iv` under `dimEnv` (with optional `inputCrop` intersection
    and empty-dimension guard). -/
def boundsOfIntervalWithCrop (dimEnv : List (Var × IntervalExpr)) (iv : IntervalExpr)
    (crop? : Option IntervalExpr := none) : IntervalExpr :=
  let dimBounds := dimEnvLookup dimEnv
  let raw : IntervalExpr :=
    ⟨iv.min.bind fun e => (rawBoundsOfExpr dimBounds e).min,
     iv.max.bind fun e => (rawBoundsOfExpr dimBounds e).max⟩
  let cropped := cropRawInterval raw crop?
  match intervalEmptyGuard dimEnv iv with
  | none => cropped
  | some cond => guardIntervalByEmpty cond cropped

/-- Symbolic required input box for edge `inp` of `f` given symbolic output boxes `outBoxes`,
    mirroring `Correctness.evalFuncInputBounds` and `compute_input_bounds_from_outputs`. -/
def computeInputBounds (f : Func) (inp : FuncInput) (outBoxes : List BoxExpr) : BoxExpr :=
  let dimEnv := collectSymOutputDimEnv f inp.outputSlice outBoxes
  (inp.bounds.zipIdx).map fun (ib, d) =>
    boundsOfIntervalWithCrop dimEnv ib inp.inputCrop[d]?

/-- Dimension-wise empty-aware union of two symbolic boxes. -/
def boxUnion (a b : BoxExpr) : BoxExpr :=
  let n := max a.length b.length
  (List.range n).map fun d =>
    match a[d]?, b[d]? with
    | some ia, some ib => emptyAwareIntervalUnion ia ib
    | some ia, none => ia
    | none, some ib => ib
    | none, none => IntervalExpr.all

/-- Dimension-wise intersection of two symbolic boxes. -/
def boxIntersect (a b : BoxExpr) : BoxExpr :=
  let n := max a.length b.length
  (List.range n).map fun d =>
    match a[d]?, b[d]? with
    | some ia, some ib => IntervalExpr.intersect ia ib
    | some ia, none => ia
    | none, some ib => ib
    | none, none => IntervalExpr.all

/-- Whether `iv` is the default `DimExpr.ofBuffer sym d` bounds (`bufMin .. bufMax`) or `all`. -/
def isDefaultDimBounds (sym : Var) (d : Nat) (iv : IntervalExpr) : Bool :=
  match iv.min, iv.max with
  | none, none => true
  | some (.bufField s₁ (.min d₁)), some (.bufField s₂ (.max d₂)) =>
    s₁ == sym && d₁ == d && s₂ == sym && d₂ == d
  | _, _ => false

/-- Whether `stride?` is default (omitted or `bufStride sym d`). -/
def isDefaultDimStride (sym : Var) (d : Nat) : Option Expr → Bool
  | none => true
  | some (.bufField s (.stride d')) => s == sym && d' == d
  | _ => false

/-- Whether `foldFactor?` is default (omitted, `bufFoldFactor sym d`, or unfolded `≤ 0`). -/
def isDefaultDimFold (sym : Var) (d : Nat) : Option Expr → Bool
  | none => true
  | some (.bufField s (.foldFactor d')) => s == sym && d' == d
  | some (.const k) => k ≤ 0
  | _ => false

/-! ### Expression Invariant (`ExprSafe`) Preservation -/

/-- Predicate expressing that an `Expr` is pure, contains no `.bufField`, and only mentions
    variables satisfying `okVar`. -/
def ExprSafe (okVar : Var → Prop) (e : Expr) : Prop :=
  isPureExpr e = true ∧ exprHasNoBufField e = true ∧
    ∀ v, exprMentionsVar v e = true → okVar v

/-- Predicate lifting `ExprSafe` to both endpoints of an `IntervalExpr`. -/
def IntervalSafe (okVar : Var → Prop) (iv : IntervalExpr) : Prop :=
  (∀ e, iv.min = some e → ExprSafe okVar e) ∧
  (∀ e, iv.max = some e → ExprSafe okVar e)

/-- Predicate lifting `IntervalSafe` to every dimension of a `BoxExpr`. -/
def BoxSafe (okVar : Var → Prop) (box : BoxExpr) : Prop :=
  ∀ iv ∈ box, IntervalSafe okVar iv

@[slinky_safe]
theorem exprSafe_mono {p q : Var → Prop} (h : ∀ v, p v → q v) {e : Expr} (hs : ExprSafe p e) :
    ExprSafe q e := ⟨hs.1, hs.2.1, fun v hv => h v (hs.2.2 v hv)⟩

@[slinky_safe]
theorem intervalSafe_mono {p q : Var → Prop} (h : ∀ v, p v → q v) {iv : IntervalExpr} (hs : IntervalSafe p iv) :
    IntervalSafe q iv := ⟨fun e he => exprSafe_mono h (hs.1 e he), fun e he => exprSafe_mono h (hs.2 e he)⟩

@[slinky_safe, aesop safe (rule_sets := [SlinkySafe])]
theorem exprSafe_const (okVar : Var → Prop) (k : Int) : ExprSafe okVar (.const k) :=
  ⟨rfl, rfl, by simp [exprMentionsVar]⟩

section
variable {okVar : Var → Prop}

private theorem intervalSafe_all : IntervalSafe okVar IntervalExpr.all :=
  ⟨by simp [IntervalExpr.all], by simp [IntervalExpr.all]⟩

@[slinky_safe, aesop safe (rule_sets := [SlinkySafe])]
theorem exprSafe_binOp {op : BinOp} {a b : Expr} (ha : ExprSafe okVar a) (hb : ExprSafe okVar b) :
    ExprSafe okVar (.binOp op a b) :=
  ⟨by simp [isPureExpr, ha.1, hb.1], by simp [exprHasNoBufField, ha.2.1, hb.2.1],
   fun v hv => by simp only [exprMentionsVar, Bool.or_eq_true] at hv; exact hv.elim (ha.2.2 v) (hb.2.2 v)⟩

@[slinky_safe, aesop safe (rule_sets := [SlinkySafe])]
theorem exprSafe_select {c t f : Expr} (hc : ExprSafe okVar c) (ht : ExprSafe okVar t) (hf : ExprSafe okVar f) :
    ExprSafe okVar (.select c t f) :=
  ⟨by simp [isPureExpr, hc.1, ht.1, hf.1], by simp [exprHasNoBufField, hc.2.1, ht.2.1, hf.2.1],
   fun v hv => by simp only [exprMentionsVar, Bool.or_eq_true] at hv; exact hv.elim (·.elim (hc.2.2 v) (ht.2.2 v)) (hf.2.2 v)⟩

private theorem intervalSafe_optBinOp {op : BinOp} {a? b? : Option Expr}
    (ha : ∀ e, a? = some e → ExprSafe okVar e) (hb : ∀ e, b? = some e → ExprSafe okVar e) :
    ∀ e, (a?.bind fun x => b?.map (Expr.binOp op x ·)) = some e → ExprSafe okVar e := by
  intro e he; cases a? <;> cases b? <;> simp at he; subst he; exact exprSafe_binOp (ha _ rfl) (hb _ rfl)

@[slinky_safe, aesop safe (rule_sets := [SlinkySafe])]
theorem intervalSafe_union {a b : IntervalExpr} (ha : IntervalSafe okVar a) (hb : IntervalSafe okVar b) :
    IntervalSafe okVar (IntervalExpr.union a b) := by
  rcases a with ⟨la?, ha?⟩; rcases b with ⟨lb?, hb?⟩
  exact ⟨fun _ h => by cases la? <;> cases lb? <;> simp [IntervalExpr.union] at h; subst h; exact exprSafe_binOp (op := .min) (ha.1 _ rfl) (hb.1 _ rfl),
         fun _ h => by cases ha? <;> cases hb? <;> simp [IntervalExpr.union] at h; subst h; exact exprSafe_binOp (op := .max) (ha.2 _ rfl) (hb.2 _ rfl)⟩

@[slinky_safe, aesop safe (rule_sets := [SlinkySafe])]
theorem intervalSafe_intersect {a b : IntervalExpr} (ha : IntervalSafe okVar a) (hb : IntervalSafe okVar b) :
    IntervalSafe okVar (IntervalExpr.intersect a b) := by
  rcases a with ⟨la?, ha?⟩; rcases b with ⟨lb?, hb?⟩; refine ⟨fun _ h => ?_, fun _ h => ?_⟩
  · cases la? <;> cases lb? <;> simp [IntervalExpr.intersect] at h <;> subst h <;>
      first | exact hb.1 _ rfl | exact ha.1 _ rfl | exact exprSafe_binOp (op := .max) (ha.1 _ rfl) (hb.1 _ rfl)
  · cases ha? <;> cases hb? <;> simp [IntervalExpr.intersect] at h <;> subst h <;>
      first | exact hb.2 _ rfl | exact ha.2 _ rfl | exact exprSafe_binOp (op := .min) (ha.2 _ rfl) (hb.2 _ rfl)

@[slinky_safe, aesop safe (rule_sets := [SlinkySafe])]
theorem intervalSafe_emptyAwareIntervalUnion {a b : IntervalExpr} (ha : IntervalSafe okVar a) (hb : IntervalSafe okVar b) :
    IntervalSafe okVar (emptyAwareIntervalUnion a b) := by
  rcases a with ⟨_ | la, _ | haE⟩ <;> rcases b with ⟨_ | lb, _ | hbE⟩ <;> try exact intervalSafe_union ha hb
  have h1 := ha.1 la rfl; have h2 := ha.2 haE rfl; have h3 := hb.1 lb rfl; have h4 := hb.2 hbE rfl
  have haE' := exprSafe_binOp (op := .lt) h2 h1; have hbE' := exprSafe_binOp (op := .lt) h4 h3
  exact ⟨fun _ h => by cases h; exact exprSafe_select haE' h3 (exprSafe_select hbE' h1 (exprSafe_binOp (op := .min) h1 h3)),
         fun _ h => by cases h; exact exprSafe_select haE' h4 (exprSafe_select hbE' h2 (exprSafe_binOp (op := .max) h2 h4))⟩

@[slinky_safe, aesop safe (rule_sets := [SlinkySafe])]
theorem intervalSafe_guardIntervalByEmpty {cond : Expr} {iv : IntervalExpr}
    (hc : ExprSafe okVar cond) (hiv : IntervalSafe okVar iv) : IntervalSafe okVar (guardIntervalByEmpty cond iv) := by
  rcases iv with ⟨_ | lo, _ | hi⟩ <;> try exact hiv
  exact ⟨fun _ h => by cases h; exact exprSafe_select hc (exprSafe_const _ 1) (hiv.1 lo rfl),
         fun _ h => by cases h; exact exprSafe_select hc (exprSafe_const _ 0) (hiv.2 hi rfl)⟩

private theorem rawBoundsOfExpr_safe_noDim {dimBounds : Var → Option IntervalExpr}
    {e : Expr} (hp : isPureExpr e = true) (hnb : exprHasNoBufField e = true)
    (hVars : ∀ v, exprMentionsVar v e = true → (dimBounds v).isSome = false → okVar v)
    (hNot : ¬ exprUsesVarPred (fun v => (dimBounds v).isSome) e = true) : IntervalSafe okVar ⟨some e, some e⟩ := by
  have hSafe : ExprSafe okVar e := ⟨hp, hnb, fun v hv => hVars v hv (by cases hd : (dimBounds v).isSome <;> [rfl; exact absurd (exprMentionsVar_imp_usesVarPred hd e hnb hv) hNot])⟩
  exact ⟨fun _ h => by cases h; exact hSafe, fun _ h => by cases h; exact hSafe⟩

theorem rawBoundsOfExpr_safe {dimBounds : Var → Option IntervalExpr}
    (hDim : ∀ v iv, dimBounds v = some iv → IntervalSafe okVar iv) :
    ∀ (e : Expr), isPureExpr e = true → exprHasNoBufField e = true →
      (∀ v, exprMentionsVar v e = true → (dimBounds v).isSome = false → okVar v) →
      IntervalSafe okVar (rawBoundsOfExpr dimBounds e) := by
  intro e hp hnb hVars; unfold rawBoundsOfExpr; split
  · rename_i hNot; exact rawBoundsOfExpr_safe_noDim hp hnb hVars (by simp_bool at hNot; simp [hNot])
  · cases e with
    | var sym =>
      cases hdb : dimBounds sym with
      | some iv => simp only [hdb]; exact hDim sym iv hdb
      | none =>
        simp only [hdb]
        have hS : ExprSafe okVar (.var sym) := ⟨rfl, rfl, fun _ hv => by simp [exprMentionsVar] at hv; exact hv ▸ hVars sym (by simp [exprMentionsVar]) (by simp [hdb])⟩
        exact ⟨fun _ h => by cases h; exact hS, fun _ h => by cases h; exact hS⟩
    | const k => exact ⟨fun _ h => by cases h; exact exprSafe_const _ k, fun _ h => by cases h; exact exprSafe_const _ k⟩
    | bufField _ _ => simp [exprHasNoBufField] at hnb
    | binOp op a b =>
      simp only [isPureExpr, exprHasNoBufField, Bool.and_eq_true] at hp hnb
      have ha := rawBoundsOfExpr_safe hDim a hp.1 hnb.1 (fun v hv => hVars v (by simp [exprMentionsVar, hv]))
      have hb := rawBoundsOfExpr_safe hDim b hp.2 hnb.2 (fun v hv => hVars v (by simp [exprMentionsVar, hv]))
      cases op with
      | add => exact ⟨intervalSafe_optBinOp (op := .add) ha.1 hb.1, intervalSafe_optBinOp (op := .add) ha.2 hb.2⟩
      | sub => exact ⟨intervalSafe_optBinOp (op := .sub) ha.1 hb.2, intervalSafe_optBinOp (op := .sub) ha.2 hb.1⟩
      | min => exact ⟨intervalSafe_optBinOp (op := .min) ha.1 hb.1, intervalSafe_optBinOp (op := .min) ha.2 hb.2⟩
      | max => exact ⟨intervalSafe_optBinOp (op := .max) ha.1 hb.1, intervalSafe_optBinOp (op := .max) ha.2 hb.2⟩
      | mul =>
        dsimp only
        cases h1 : (rawBoundsOfExpr dimBounds a).min with | none => exact intervalSafe_all | some a₁ =>
        cases h2 : (rawBoundsOfExpr dimBounds a).max with | none => exact intervalSafe_all | some a₂ =>
        cases h3 : (rawBoundsOfExpr dimBounds b).min with | none => exact intervalSafe_all | some b₁ =>
        cases h4 : (rawBoundsOfExpr dimBounds b).max with | none => exact intervalSafe_all | some b₂ =>
        have p1 := exprSafe_binOp (op := .mul) (ha.1 a₁ h1) (hb.1 b₁ h3); have p2 := exprSafe_binOp (op := .mul) (ha.1 a₁ h1) (hb.2 b₂ h4)
        have p3 := exprSafe_binOp (op := .mul) (ha.2 a₂ h2) (hb.1 b₁ h3); have p4 := exprSafe_binOp (op := .mul) (ha.2 a₂ h2) (hb.2 b₂ h4)
        exact ⟨fun _ he => by cases he; exact exprSafe_binOp (op := .min) (exprSafe_binOp (op := .min) p1 p2) (exprSafe_binOp (op := .min) p3 p4),
               fun _ he => by cases he; exact exprSafe_binOp (op := .max) (exprSafe_binOp (op := .max) p1 p2) (exprSafe_binOp (op := .max) p3 p4)⟩
      | div =>
        cases b <;> try exact intervalSafe_all
        dsimp only; split_ifs <;> try exact intervalSafe_all
        exact ⟨fun _ he => by simp [Option.map_eq_some_iff] at he; rcases he with ⟨_, h1, rfl⟩; exact exprSafe_binOp (op := .div) (ha.1 _ h1) (exprSafe_const _ _),
               fun _ he => by simp [Option.map_eq_some_iff] at he; rcases he with ⟨_, h1, rfl⟩; exact exprSafe_binOp (op := .div) (ha.2 _ h1) (exprSafe_const _ _)⟩
      | mod =>
        cases b <;> try exact intervalSafe_all
        dsimp only; split_ifs <;> try exact intervalSafe_all
        exact ⟨fun _ he => by cases he; exact exprSafe_const _ 0, fun _ he => by cases he; exact exprSafe_const _ _⟩
      | _ => exact intervalSafe_all
    | select _ t f =>
      simp only [isPureExpr, exprHasNoBufField, Bool.and_eq_true] at hp hnb
      exact intervalSafe_union (rawBoundsOfExpr_safe hDim t hp.1.2 hnb.1.2 (fun v hv => hVars v (by simp [exprMentionsVar, hv])))
        (rawBoundsOfExpr_safe hDim f hp.2 hnb.2 (fun v hv => hVars v (by simp [exprMentionsVar, hv])))
    | intrinsic fn args =>
      cases fn <;> try exact intervalSafe_all
      cases args with | nil => exact intervalSafe_all | cons a? rest =>
      cases a? with | none => exact intervalSafe_all | some a =>
      cases rest with | cons _ _ => exact intervalSafe_all | nil =>
      simp only [isPureExpr, isPureIntrinsic, isPureExprOptList, exprHasNoBufField, exprHasNoBufFieldOptList, Bool.true_and, Bool.and_true] at hp hnb
      have ha := rawBoundsOfExpr_safe hDim a hp hnb (fun v hv => hVars v (by simp [exprMentionsVar, exprMentionsVarOptList, hv]))
      dsimp only
      cases h1 : (rawBoundsOfExpr dimBounds a).min with | none => exact ⟨fun _ he => by cases he; exact exprSafe_const _ 0, by simp⟩ | some lo =>
      cases h2 : (rawBoundsOfExpr dimBounds a).max with | none => exact ⟨fun _ he => by cases he; exact exprSafe_const _ 0, by simp⟩ | some hi =>
      exact ⟨fun _ he => by cases he; exact exprSafe_const _ 0,
             fun _ he => by cases he; exact exprSafe_binOp (op := .max) (exprSafe_binOp (op := .sub) (exprSafe_const _ 0) (ha.1 _ h1)) (ha.2 _ h2)⟩
    | _ => exact intervalSafe_all
termination_by e => sizeOf e

theorem updateDimEnv_safe {env : List (Var × IntervalExpr)}
    (henv : ∀ p ∈ env, IntervalSafe okVar p.2) {dv : Var} {iv : IntervalExpr} (hiv : IntervalSafe okVar iv) :
    ∀ p ∈ updateDimEnv env dv iv, IntervalSafe okVar p.2 := by
  induction env with
  | nil => simp [updateDimEnv, hiv]
  | cons hd rest ih =>
    rcases hd with ⟨k, prev⟩; intro p hp; simp only [updateDimEnv] at hp
    split at hp <;> rcases List.mem_cons.mp hp with rfl | hmem <;>
      first | exact intervalSafe_emptyAwareIntervalUnion (henv _ List.mem_cons_self) hiv
            | exact henv _ List.mem_cons_self | exact henv p (.tail _ hmem) | exact ih (fun q hq => henv q (.tail _ hq)) p hmem

theorem intervalEmptyGuard_safe {dimEnv : List (Var × IntervalExpr)}
    (hDim : ∀ p ∈ dimEnv, IntervalSafe okVar p.2) (iv : IntervalExpr) :
    ∀ cond, intervalEmptyGuard dimEnv iv = some cond → ExprSafe okVar cond := by
  intro cond hcond; unfold intervalEmptyGuard at hcond; dsimp only at hcond
  generalize hxs : (dimEnv.filterMap _) = xs at hcond
  have hAll : ∀ e ∈ xs, ExprSafe okVar e := by
    intro e he; rw [← hxs, List.mem_filterMap] at he; rcases he with ⟨⟨v, div⟩, hmem, hfm⟩; split at hfm
    · cases hlo : div.min <;> cases hhi : div.max <;> simp [intervalIsEmptyExpr, hlo, hhi] at hfm
      subst hfm; exact exprSafe_binOp (op := .lt) ((hDim _ hmem).2 _ hhi) ((hDim _ hmem).1 _ hlo)
    · simp at hfm
  cases xs with | nil => simp at hcond | cons c cs =>
  cases hcond
  have hc := hAll c List.mem_cons_self; have hcs : ∀ e ∈ cs, ExprSafe okVar e := fun e he => hAll e (.tail _ he)
  clear hxs hAll; induction cs generalizing c with
  | nil => exact hc
  | cons x xs ih => exact ih _ (exprSafe_binOp (op := .or) hc (hcs x List.mem_cons_self)) (fun e he => hcs e (.tail _ he))

private theorem boxZip_safe {op : IntervalExpr → IntervalExpr → IntervalExpr}
    (hop : ∀ {x y}, IntervalSafe okVar x → IntervalSafe okVar y → IntervalSafe okVar (op x y))
    {a b : BoxExpr} (ha : BoxSafe okVar a) (hb : BoxSafe okVar b) :
    BoxSafe okVar ((List.range (max a.length b.length)).map fun d =>
      match a[d]?, b[d]? with | some ia, some ib => op ia ib | some ia, none => ia | none, some ib => ib | none, none => IntervalExpr.all) := by
  intro iv hiv; simp only [List.mem_map, List.mem_range] at hiv; rcases hiv with ⟨d, _, rfl⟩
  cases h1 : a[d]? <;> cases h2 : b[d]? <;>
    first | exact intervalSafe_all | exact hop (ha _ (List.mem_of_getElem? h1)) (hb _ (List.mem_of_getElem? h2))
          | exact ha _ (List.mem_of_getElem? h1) | exact hb _ (List.mem_of_getElem? h2)

@[slinky_safe, aesop safe (rule_sets := [SlinkySafe])]
theorem boxUnion_safe {a b : BoxExpr} (ha : BoxSafe okVar a) (hb : BoxSafe okVar b) :
    BoxSafe okVar (boxUnion a b) := boxZip_safe intervalSafe_emptyAwareIntervalUnion ha hb

@[slinky_safe, aesop safe (rule_sets := [SlinkySafe])]
theorem boxIntersect_safe {a b : BoxExpr} (ha : BoxSafe okVar a) (hb : BoxSafe okVar b) :
    BoxSafe okVar (boxIntersect a b) := boxZip_safe intervalSafe_intersect ha hb
end

/-! ### Evaluation of Symbolic Union, Intersection, and Empty Guard (using `evalPureInterval_iff`) -/

section
variable {fnEnv : PureExprEnv} {ρ : Env}

theorem evalPureInterval_union {a b : IntervalExpr} {va vb : Option Int × Option Int}
    (hbP : IntervalSafe (fun _ => True) b)
    (ha : evalPureInterval fnEnv ρ a = .ok va) (hb : evalPureInterval fnEnv ρ b = .ok vb) :
    evalPureInterval fnEnv ρ (IntervalExpr.union a b) = .ok (optIntervalUnion va vb) := by
  rcases a with ⟨la?, ha?⟩; rcases b with ⟨lb?, hb?⟩; rcases va with ⟨vla?, vha?⟩; rcases vb with ⟨vlb?, vhb?⟩
  rw [evalPureInterval_iff] at ha hb ⊢; refine ⟨?_, ?_⟩
  · cases la? <;> cases vla? <;> first | exact absurd ha.1 id | (cases lb? <;> cases vlb? <;> first | exact absurd hb.1 id | trivial | exact evalPureInt_binOp (op := .min) (hbP.1 _ rfl).1 ha.1 hb.1)
  · cases ha? <;> cases vha? <;> first | exact absurd ha.2 id | (cases hb? <;> cases vhb? <;> first | exact absurd hb.2 id | trivial | exact evalPureInt_binOp (op := .max) (hbP.2 _ rfl).1 ha.2 hb.2)

theorem evalPureInterval_intersect {a b : IntervalExpr} {va vb : Option Int × Option Int}
    (hbP : IntervalSafe (fun _ => True) b)
    (ha : evalPureInterval fnEnv ρ a = .ok va) (hb : evalPureInterval fnEnv ρ b = .ok vb) :
    evalPureInterval fnEnv ρ (IntervalExpr.intersect a b) = .ok (optIntervalIntersect va vb) := by
  rcases a with ⟨la?, ha?⟩; rcases b with ⟨lb?, hb?⟩; rcases va with ⟨vla?, vha?⟩; rcases vb with ⟨vlb?, vhb?⟩
  rw [evalPureInterval_iff] at ha hb ⊢; refine ⟨?_, ?_⟩
  · cases la? <;> cases vla? <;> first | exact absurd ha.1 id | (cases lb? <;> cases vlb? <;> first | exact absurd hb.1 id | trivial | exact ha.1 | exact hb.1 | exact evalPureInt_binOp (op := .max) (hbP.1 _ rfl).1 ha.1 hb.1)
  · cases ha? <;> cases vha? <;> first | exact absurd ha.2 id | (cases hb? <;> cases vhb? <;> first | exact absurd hb.2 id | trivial | exact ha.2 | exact hb.2 | exact evalPureInt_binOp (op := .min) (hbP.2 _ rfl).1 ha.2 hb.2)

theorem evalPureInterval_emptyAwareIntervalUnion {a b : IntervalExpr} {va vb : Option Int × Option Int}
    (haP : IntervalSafe (fun _ => True) a) (hbP : IntervalSafe (fun _ => True) b)
    (ha : evalPureInterval fnEnv ρ a = .ok va) (hb : evalPureInterval fnEnv ρ b = .ok vb) :
    evalPureInterval fnEnv ρ (emptyAwareIntervalUnion a b) = .ok (optIntervalEmptyAwareUnion va vb) := by
  have ha' := (evalPureInterval_iff ..).mp ha; have hb' := (evalPureInterval_iff ..).mp hb
  rcases a with ⟨_ | la, _ | haE⟩ <;> rcases va with ⟨_ | nla, _ | nha⟩ <;>
    try first | exact absurd ha'.1 id | exact absurd ha'.2 id | exact evalPureInterval_union hbP ha hb
  rcases b with ⟨_ | lb, _ | hbE⟩ <;> rcases vb with ⟨_ | nlb, _ | nhb⟩ <;>
    try first | exact absurd hb'.1 id | exact absurd hb'.2 id | exact evalPureInterval_union hbP ha hb
  have hpa1 := (haP.1 la rfl).1; have hpa2 := (haP.2 haE rfl).1; have hpb1 := (hbP.1 lb rfl).1; have hpb2 := (hbP.2 hbE rfl).1
  have hsel : ∀ {eA eB eC : Expr} {vA vB vC : Int}, isPureExpr eA = true → isPureExpr eB = true → isPureExpr eC = true →
      evalPureInt fnEnv ρ eA = .ok vA → evalPureInt fnEnv ρ eB = .ok vB → evalPureInt fnEnv ρ eC = .ok vC →
      evalPureInt fnEnv ρ (.select (Expr.lt haE la) eB (.select (Expr.lt hbE lb) eA eC)) =
        .ok (if nha < nla then vB else if nhb < nlb then vA else vC) := fun hpA hpB hpC heA heB heC => by
    dsimp only [Expr.lt]
    rw [evalPureInt_select hpB (by simp [isPureExpr, hpb1, hpb2, hpA, hpC]) (evalPureInt_binOp (op := .lt) hpa1 ha'.2 ha'.1),
        evalPureInt_select hpA hpC (evalPureInt_binOp (op := .lt) hpb1 hb'.2 hb'.1)]
    by_cases h1 : nha < nla
    · simp [evalIntBinOp, h1, ofBool, heB]
    · by_cases h2 : nhb < nlb <;> simp [evalIntBinOp, h1, h2, ofBool, heA, heC]
  have hLo := hsel hpa1 hpb1 (by simp [isPureExpr, hpa1, hpb1]) ha'.1 hb'.1 (evalPureInt_binOp (op := .min) hpb1 ha'.1 hb'.1)
  have hHi := hsel hpa2 hpb2 (by simp [isPureExpr, hpa2, hpb2]) ha'.2 hb'.2 (evalPureInt_binOp (op := .max) hpb2 ha'.2 hb'.2)
  unfold emptyAwareIntervalUnion optIntervalEmptyAwareUnion; dsimp only
  split_ifs at hLo hHi ⊢ <;> (rw [evalPureInterval_iff]; exact ⟨hLo, hHi⟩)
end

/-! ### `dimEnv` Lookup & Deduplication Lemmas -/

section
variable {env : List (Var × IntervalExpr)}

theorem dimEnvLookup_updateDimEnv_same (hnodup : (env.map Prod.fst).Nodup) (dv : Var) (iv : IntervalExpr) :
    dimEnvLookup (updateDimEnv env dv iv) dv =
      match dimEnvLookup env dv with | some prev => some (emptyAwareIntervalUnion prev iv) | none => some iv := by
  induction env with
  | nil => simp [updateDimEnv, dimEnvLookup]
  | cons hd rest ih =>
    rcases hd with ⟨k, prev⟩; simp only [List.map_cons, List.nodup_cons] at hnodup; unfold updateDimEnv dimEnvLookup
    cases hkd : (k == dv) <;> first | (solve | simp [hkd]) | (simp only [Bool.false_eq_true, ↓reduceIte, List.find?_cons, hkd]; exact ih hnodup.2)

theorem dimEnvLookup_updateDimEnv_ne {dv v : Var} (hne : v ≠ dv) (iv : IntervalExpr) :
    dimEnvLookup (updateDimEnv env dv iv) v = dimEnvLookup env v := by
  induction env with
  | nil => simp [updateDimEnv, dimEnvLookup, beq_false_of_ne (Ne.symm hne)]
  | cons hd rest ih =>
    rcases hd with ⟨k, prev⟩; unfold updateDimEnv dimEnvLookup; cases hkd : (k == dv)
    · simp only [Bool.false_eq_true, ↓reduceIte, List.find?_cons]; cases hkv : (k == v) <;> first | exact ih | rfl
    · have hkdv : k = dv := beq_iff_eq.mp hkd; subst hkdv; simp [beq_false_of_ne (Ne.symm hne)]

private theorem mem_map_fst_updateDimEnv {dv : Var} {iv : IntervalExpr} {x : Var} :
    x ∈ (updateDimEnv env dv iv).map Prod.fst → x = dv ∨ x ∈ env.map Prod.fst := by
  induction env with
  | nil => simp [updateDimEnv]
  | cons hd rest ih =>
    rcases hd with ⟨k, _⟩; simp only [updateDimEnv]; split <;> simp only [List.map_cons, List.mem_cons]
    · exact .inr
    · exact fun h => h.elim (fun h => .inr (.inl h)) (fun h => (ih h).imp id .inr)

theorem updateDimEnv_nodup (hnodup : (env.map Prod.fst).Nodup) (dv : Var) (iv : IntervalExpr) :
    ((updateDimEnv env dv iv).map Prod.fst).Nodup := by
  induction env with
  | nil => simp [updateDimEnv]
  | cons hd rest ih =>
    rcases hd with ⟨k, prev⟩; simp only [List.map_cons, List.nodup_cons] at hnodup; unfold updateDimEnv
    cases hkd : (k == dv) <;> first | (solve | simp [hnodup.1, hnodup.2]) |
      (simp only [Bool.false_eq_true, ↓reduceIte, List.map_cons, List.nodup_cons]
       exact ⟨fun hmem => (mem_map_fst_updateDimEnv hmem).elim (fun h => by simp [h] at hkd) hnodup.1, ih hnodup.2⟩)

theorem mem_dimEnv_iff_lookup (hnodup : (env.map Prod.fst).Nodup) {v : Var} {iv : IntervalExpr} :
    (v, iv) ∈ env ↔ dimEnvLookup env v = some iv := by
  unfold dimEnvLookup; peel_monad; simp only [list_find?_eq_some_of_nodup_key hnodup]
  exact ⟨fun h => ⟨(v, iv), ⟨h, rfl⟩, rfl⟩, fun ⟨⟨_, _⟩, ⟨h, rfl⟩, rfl⟩ => h⟩
end

/-! ### Evaluation of `intervalEmptyGuard` -/

section
variable {fnEnv : PureExprEnv} {ρ : Env}

theorem evalPureInt_foldl_or :
    ∀ (es : List Expr) (acc : Expr) (accV : Int),
      (∀ e ∈ es, isPureExpr e = true ∧ ∃ v, evalPureInt fnEnv ρ e = .ok v) → evalPureInt fnEnv ρ acc = .ok accV →
      ∃ res, evalPureInt fnEnv ρ (es.foldl Expr.or acc) = .ok res ∧
        (toBool res = true ↔ toBool accV = true ∨ ∃ e ∈ es, ∃ v, evalPureInt fnEnv ρ e = .ok v ∧ toBool v = true)
  | [], _, accV, _, hacc => ⟨accV, hacc, by simp⟩
  | e :: rest, acc, accV, hes, hacc => by
    obtain ⟨hpe, ve, hve⟩ := hes e List.mem_cons_self
    obtain ⟨res, hres, hiff⟩ := evalPureInt_foldl_or rest (Expr.or acc e) _
      (fun x hx => hes x (.tail _ hx)) (evalPureInt_binOp (op := .or) hpe hacc hve)
    refine ⟨res, hres, hiff.trans ?_⟩; rw [evalIntBinOp, toBool_ofBool, Bool.or_eq_true]; grind

theorem intervalEmptyGuard_eval {dimEnv : List (Var × IntervalExpr)} {iv : IntervalExpr}
    (hDimSafe : ∀ p ∈ dimEnv, IntervalSafe (fun _ => True) p.2)
    (hDimEval : ∀ p ∈ dimEnv, ∃ lo hi, evalPureInterval fnEnv ρ p.2 = .ok (some lo, some hi)) :
    match intervalEmptyGuard dimEnv iv with
    | none =>
      ∀ v div, (v, div) ∈ dimEnv →
        ((iv.min.map (exprUsesVarPred (· == v))).getD false || (iv.max.map (exprUsesVarPred (· == v))).getD false) = true → False
    | some cond =>
      ∃ res, evalPureInt fnEnv ρ cond = .ok res ∧
        (toBool res = true ↔
          ∃ v div lo hi, (v, div) ∈ dimEnv ∧
            ((iv.min.map (exprUsesVarPred (· == v))).getD false || (iv.max.map (exprUsesVarPred (· == v))).getD false) = true ∧
            evalPureInterval fnEnv ρ div = .ok (some lo, some hi) ∧ hi < lo) := by
  have hBound : ∀ v div, (v, div) ∈ dimEnv → ∃ loE hiE lo hi, div = ⟨some loE, some hiE⟩ ∧
      isPureExpr (Expr.lt hiE loE) = true ∧ evalPureInt fnEnv ρ (Expr.lt hiE loE) = .ok (ofBool (decide (hi < lo))) ∧
      evalPureInterval fnEnv ρ div = .ok (some lo, some hi) := by
    intro v div hp; obtain ⟨lo, hi, hev⟩ := hDimEval (v, div) hp
    rcases div with ⟨_ | loE, _ | hiE⟩ <;> have hiff := (evalPureInterval_iff ..).mp hev <;> simp [OptEndpointEval] at hiff
    have hs := hDimSafe (v, _) hp
    exact ⟨loE, hiE, lo, hi, rfl, by simp [isPureExpr, Expr.lt, (hs.1 loE rfl).1, (hs.2 hiE rfl).1], evalPureInt_binOp (op := .lt) (hs.1 loE rfl).1 hiff.2 hiff.1, hev⟩
  let usesVar (v : Var) : Bool := (iv.min.map (exprUsesVarPred (· == v))).getD false || (iv.max.map (exprUsesVarPred (· == v))).getD false
  let filtered := dimEnv.filterMap fun (v, div) => if usesVar v then intervalIsEmptyExpr div else none
  have hItem : ∀ e ∈ filtered, isPureExpr e = true ∧ ∃ val, evalPureInt fnEnv ρ e = .ok val ∧
      (toBool val = true → ∃ v div lo hi, (v, div) ∈ dimEnv ∧ usesVar v = true ∧ evalPureInterval fnEnv ρ div = .ok (some lo, some hi) ∧ hi < lo) := by
    intro e he; simp only [filtered, List.mem_filterMap] at he; rcases he with ⟨⟨v, div⟩, hmem, hfm⟩; split at hfm
    · rename_i huse; obtain ⟨loE, hiE, lo, hi, rfl, hpLt, hevLt, hevDiv⟩ := hBound v div hmem
      simp only [intervalIsEmptyExpr, Option.some.injEq] at hfm; subst hfm
      exact ⟨hpLt, _, hevLt, fun ht => ⟨v, _, lo, hi, hmem, huse, hevDiv, by simpa [toBool_ofBool] using ht⟩⟩
    · simp at hfm
  unfold intervalEmptyGuard
  change match (match filtered with | [] => none | c :: cs => some (cs.foldl Expr.or c)) with | none => _ | some cond => _
  cases hfmList : filtered with
  | nil =>
    intro v div hmem huse; obtain ⟨loE, hiE, _, _, rfl, _, _, _⟩ := hBound v div hmem
    have hIn : Expr.lt hiE loE ∈ filtered := List.mem_filterMap.mpr ⟨(v, _), hmem, by simp [usesVar, huse, intervalIsEmptyExpr]⟩
    rw [hfmList] at hIn; cases hIn
  | cons c cs =>
    obtain ⟨_, vc, hvc, hvcImp⟩ := hItem c (hfmList ▸ List.mem_cons_self)
    obtain ⟨res, hres, hfoldIff⟩ := evalPureInt_foldl_or cs c vc (fun e he => let ⟨hp, v, hv, _⟩ := hItem e (hfmList ▸ .tail _ he); ⟨hp, v, hv⟩) hvc
    refine ⟨res, hres, hfoldIff.trans ⟨?_, ?_⟩⟩
    · rintro (hcT | ⟨e, he, ve, hve, hveT⟩)
      · exact hvcImp hcT
      · obtain ⟨_, _, hve', himp'⟩ := hItem e (hfmList ▸ .tail _ he); rw [hve'] at hve; cases hve; exact himp' hveT
    · rintro ⟨v, div, lo, hi, hmem, huse, hev, hlt⟩
      obtain ⟨loE, hiE, lo', hi', rfl, _, hevLt, hev'⟩ := hBound v div hmem
      rw [hev'] at hev; peel_monad at hev; rcases hev with ⟨rfl, rfl⟩
      have hIn : Expr.lt hiE loE ∈ c :: cs := hfmList ▸ List.mem_filterMap.mpr ⟨(v, _), hmem, by simp [usesVar, huse, intervalIsEmptyExpr]⟩
      rcases List.mem_cons.mp hIn with hEqC | hInCs
      · rw [hEqC, hvc] at hevLt; cases hevLt; exact .inl (by simp [toBool_ofBool, hlt])
      · exact .inr ⟨_, hInCs, _, hevLt, by simp [toBool_ofBool, hlt]⟩
end

end Slinky.Builder
