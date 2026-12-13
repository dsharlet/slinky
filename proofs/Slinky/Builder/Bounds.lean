/-
Sound symbolic interval arithmetic (`rawBoundsOfExpr`, `boundsOfIntervalWithCrop`,
`computeInputBounds`, `boxUnion`, `boxIntersect`) mirroring `compute_input_bounds_from_outputs`
in `slinky/builder/pipeline.cc`.

Key properties proved in this module:
1. `rawBoundsOfExpr` mirrors `Correctness.evalExprBounds` case-for-case on every operator.
2. `emptyAwareIntervalUnion` and `boundsOfIntervalWithCrop`'s `intervalEmptyGuard` handle empty
   intervals (`max < min`) cleanly so both soundness (`rawBoundsOfExpr_sound`,
   `boundsOfIntervalWithCrop_sound`, `computeInputBounds_sound`) and completeness/monotonicity
   (`rawBoundsOfExpr_mono`, `boundsOfIntervalWithCrop_mono`, `computeInputBounds_mono`) hold
   unconditionally.
3. `sanitizeExpr_evalExprBounds_eq` bridges unsanitized `Correctness.evalExprBounds` in `rootEnv`
   to sanitized expressions in `curEnv`.
-/

module

public import Slinky.Builder.Sanitize

@[expose] public section

namespace Slinky.Builder

/-! ### Integer Arithmetic Lemmas -/

/-- Euclidean division by a positive constant `c > 0` is monotone. -/
theorem slinkyDiv_mono {a b c : Int} (hab : a ≤ b) (hc : 0 < c) :
    slinkyDiv a c ≤ slinkyDiv b c := by
  have hne : c ≠ 0 := by omega
  rw [slinkyDiv_eq_ediv a hne, slinkyDiv_eq_ediv b hne]
  exact Int.ediv_le_ediv hc hab

/-- Every product `x * y` for `x ∈ [a₁, a₂]` and `y ∈ [b₁, b₂]` lies within the 4-corner hull. -/
theorem mul_in_four_corners {a₁ a₂ b₁ b₂ x y : Int}
    (hx : a₁ ≤ x ∧ x ≤ a₂) (hy : b₁ ≤ y ∧ y ≤ b₂) :
    min (min (a₁ * b₁) (a₁ * b₂)) (min (a₂ * b₁) (a₂ * b₂)) ≤ x * y ∧
    x * y ≤ max (max (a₁ * b₁) (a₁ * b₂)) (max (a₂ * b₁) (a₂ * b₂)) := by
  have h1 : min (a₁ * y) (a₂ * y) ≤ x * y ∧ x * y ≤ max (a₁ * y) (a₂ * y) := by
    by_cases hy0 : 0 ≤ y
    · have := Int.mul_le_mul_of_nonneg_right hx.1 hy0
      have := Int.mul_le_mul_of_nonneg_right hx.2 hy0
      omega
    · have hy0' : y ≤ 0 := by omega
      have := Int.mul_le_mul_of_nonpos_right hx.2 hy0'
      have := Int.mul_le_mul_of_nonpos_right hx.1 hy0'
      omega
  have h2 : min (a₁ * b₁) (a₁ * b₂) ≤ a₁ * y ∧ a₁ * y ≤ max (a₁ * b₁) (a₁ * b₂) := by
    by_cases ha : 0 ≤ a₁
    · have := Int.mul_le_mul_of_nonneg_left hy.1 ha
      have := Int.mul_le_mul_of_nonneg_left hy.2 ha
      omega
    · have ha' : a₁ ≤ 0 := by omega
      have := Int.mul_le_mul_of_nonpos_left ha' hy.2
      have := Int.mul_le_mul_of_nonpos_left ha' hy.1
      omega
  have h3 : min (a₂ * b₁) (a₂ * b₂) ≤ a₂ * y ∧ a₂ * y ≤ max (a₂ * b₁) (a₂ * b₂) := by
    by_cases ha : 0 ≤ a₂
    · have := Int.mul_le_mul_of_nonneg_left hy.1 ha
      have := Int.mul_le_mul_of_nonneg_left hy.2 ha
      omega
    · have ha' : a₂ ≤ 0 := by omega
      have := Int.mul_le_mul_of_nonpos_left ha' hy.2
      have := Int.mul_le_mul_of_nonpos_left ha' hy.1
      omega
  omega

/-- The 4-corner multiplication hull is monotone on non-empty intervals. -/
theorem mul_four_corners_mono {a₁ a₂ a₁' a₂' b₁ b₂ b₁' b₂' : Int}
    (ha₁ : a₁' ≤ a₁) (ha : a₁ ≤ a₂) (ha₂ : a₂ ≤ a₂')
    (hb₁ : b₁' ≤ b₁) (hb : b₁ ≤ b₂) (hb₂ : b₂ ≤ b₂') :
    min (min (a₁' * b₁') (a₁' * b₂')) (min (a₂' * b₁') (a₂' * b₂')) ≤
      min (min (a₁ * b₁) (a₁ * b₂)) (min (a₂ * b₁) (a₂ * b₂)) ∧
    max (max (a₁ * b₁) (a₁ * b₂)) (max (a₂ * b₁) (a₂ * b₂)) ≤
      max (max (a₁' * b₁') (a₁' * b₂')) (max (a₂' * b₁') (a₂' * b₂')) := by
  have c11 := mul_in_four_corners (a₁ := a₁') (a₂ := a₂') (b₁ := b₁') (b₂ := b₂')
    (x := a₁) (y := b₁) ⟨ha₁, by omega⟩ ⟨hb₁, by omega⟩
  have c12 := mul_in_four_corners (a₁ := a₁') (a₂ := a₂') (b₁ := b₁') (b₂ := b₂')
    (x := a₁) (y := b₂) ⟨ha₁, by omega⟩ ⟨by omega, hb₂⟩
  have c21 := mul_in_four_corners (a₁ := a₁') (a₂ := a₂') (b₁ := b₁') (b₂ := b₂')
    (x := a₂) (y := b₁) ⟨by omega, ha₂⟩ ⟨hb₁, by omega⟩
  have c22 := mul_in_four_corners (a₁ := a₁') (a₂ := a₂') (b₁ := b₁') (b₂ := b₂')
    (x := a₂) (y := b₂) ⟨by omega, ha₂⟩ ⟨by omega, hb₂⟩
  exact ⟨le_min (le_min c11.1 c12.1) (le_min c21.1 c22.1),
         max_le (max_le c11.2 c12.2) (max_le c21.2 c22.2)⟩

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
  | .var sym, _, hm => by
    simp only [exprMentionsVar, beq_iff_eq] at hm; subst hm
    simp [exprUsesVarPred, hp]
  | .bufField _ _, hnb, _ => by simp [exprHasNoBufField] at hnb
  | .const _, _, hm => by simp [exprMentionsVar] at hm
  | .constBuf _, _, hm => by simp [exprMentionsVar] at hm
  | .letE lets body, hnb, hm => by
    simp only [exprHasNoBufField, Bool.and_eq_true] at hnb
    simp only [exprMentionsVar, Bool.or_eq_true] at hm
    simp only [exprUsesVarPred, Bool.or_eq_true]
    exact hm.imp (exprMentionsVarLets_imp_usesVarPred hp lets hnb.1) (exprMentionsVar_imp_usesVarPred hp body hnb.2)
  | .binOp _ a b, hnb, hm => by
    simp only [exprHasNoBufField, Bool.and_eq_true] at hnb
    simp only [exprMentionsVar, Bool.or_eq_true] at hm
    simp only [exprUsesVarPred, Bool.or_eq_true]
    exact hm.imp (exprMentionsVar_imp_usesVarPred hp a hnb.1) (exprMentionsVar_imp_usesVarPred hp b hnb.2)
  | .not a, hnb, hm => exprMentionsVar_imp_usesVarPred hp a hnb hm
  | .select c t f, hnb, hm => by
    simp only [exprHasNoBufField, Bool.and_eq_true] at hnb
    simp only [exprMentionsVar, Bool.or_eq_true] at hm
    simp only [exprUsesVarPred, Bool.or_eq_true]
    rcases hm with (hc | ht) | hf
    · exact Or.inl (Or.inl (exprMentionsVar_imp_usesVarPred hp c hnb.1.1 hc))
    · exact Or.inl (Or.inr (exprMentionsVar_imp_usesVarPred hp t hnb.1.2 ht))
    · exact Or.inr (exprMentionsVar_imp_usesVarPred hp f hnb.2 hf)
  | .intrinsic _ args, hnb, hm => exprMentionsVarOptList_imp_usesVarPred hp args hnb hm
  | .call _ args, hnb, hm => exprMentionsVarList_imp_usesVarPred hp args hnb hm

theorem exprMentionsVarLets_imp_usesVarPred {p : Var → Bool} {v : Var} (hp : p v = true) :
    ∀ lets : List (Var × Expr), exprHasNoBufFieldLets lets = true →
      exprMentionsVarLets v lets = true → exprUsesVarPredLets p lets = true
  | [], _, hm => by simp [exprMentionsVarLets] at hm
  | (_, e) :: rest, hnb, hm => by
    simp only [exprHasNoBufFieldLets, Bool.and_eq_true] at hnb
    simp only [exprMentionsVarLets, Bool.or_eq_true] at hm
    simp only [exprUsesVarPredLets, Bool.or_eq_true]
    exact hm.imp (exprMentionsVar_imp_usesVarPred hp e hnb.1) (exprMentionsVarLets_imp_usesVarPred hp rest hnb.2)

theorem exprMentionsVarOptList_imp_usesVarPred {p : Var → Bool} {v : Var} (hp : p v = true) :
    ∀ args : List (Option Expr), exprHasNoBufFieldOptList args = true →
      exprMentionsVarOptList v args = true → exprUsesVarPredOptList p args = true
  | [], _, hm => by simp [exprMentionsVarOptList] at hm
  | none :: rest, hnb, hm => exprMentionsVarOptList_imp_usesVarPred hp rest hnb hm
  | some e :: rest, hnb, hm => by
    simp only [exprHasNoBufFieldOptList, Bool.and_eq_true] at hnb
    simp only [exprMentionsVarOptList, Bool.or_eq_true] at hm
    simp only [exprUsesVarPredOptList, Bool.or_eq_true]
    exact hm.imp (exprMentionsVar_imp_usesVarPred hp e hnb.1) (exprMentionsVarOptList_imp_usesVarPred hp rest hnb.2)

theorem exprMentionsVarList_imp_usesVarPred {p : Var → Bool} {v : Var} (hp : p v = true) :
    ∀ args : List Expr, exprHasNoBufFieldList args = true →
      exprMentionsVarList v args = true → exprUsesVarPredList p args = true
  | [], _, hm => by simp [exprMentionsVarList] at hm
  | e :: rest, hnb, hm => by
    simp only [exprHasNoBufFieldList, Bool.and_eq_true] at hnb
    simp only [exprMentionsVarList, Bool.or_eq_true] at hm
    simp only [exprUsesVarPredList, Bool.or_eq_true]
    exact hm.imp (exprMentionsVar_imp_usesVarPred hp e hnb.1) (exprMentionsVarList_imp_usesVarPred hp rest hnb.2)

end

mutual

theorem exprUsesVarPred_imp_mentionsVar {p : Var → Bool} :
    ∀ e : Expr, exprUsesVarPred p e = true → ∃ v, p v = true ∧ exprMentionsVar v e = true
  | .var sym, h => ⟨sym, h, by simp [exprMentionsVar]⟩
  | .bufField _ _, h => by simp [exprUsesVarPred] at h
  | .const _, h => by simp [exprUsesVarPred] at h
  | .constBuf _, h => by simp [exprUsesVarPred] at h
  | .letE lets body, h => by
    simp only [exprUsesVarPred, Bool.or_eq_true] at h
    rcases h with hl | hb
    · obtain ⟨v, hp, hm⟩ := exprUsesVarPredLets_imp_mentionsVar lets hl
      exact ⟨v, hp, by simp [exprMentionsVar, hm]⟩
    · obtain ⟨v, hp, hm⟩ := exprUsesVarPred_imp_mentionsVar body hb
      exact ⟨v, hp, by simp [exprMentionsVar, hm]⟩
  | .binOp _ a b, h => by
    simp only [exprUsesVarPred, Bool.or_eq_true] at h
    rcases h with ha | hb
    · obtain ⟨v, hp, hm⟩ := exprUsesVarPred_imp_mentionsVar a ha
      exact ⟨v, hp, by simp [exprMentionsVar, hm]⟩
    · obtain ⟨v, hp, hm⟩ := exprUsesVarPred_imp_mentionsVar b hb
      exact ⟨v, hp, by simp [exprMentionsVar, hm]⟩
  | .not a, h => exprUsesVarPred_imp_mentionsVar a h
  | .select c t f, h => by
    simp only [exprUsesVarPred, Bool.or_eq_true] at h
    rcases h with (hc | ht) | hf
    · obtain ⟨v, hp, hm⟩ := exprUsesVarPred_imp_mentionsVar c hc
      exact ⟨v, hp, by simp [exprMentionsVar, hm]⟩
    · obtain ⟨v, hp, hm⟩ := exprUsesVarPred_imp_mentionsVar t ht
      exact ⟨v, hp, by simp [exprMentionsVar, hm]⟩
    · obtain ⟨v, hp, hm⟩ := exprUsesVarPred_imp_mentionsVar f hf
      exact ⟨v, hp, by simp [exprMentionsVar, hm]⟩
  | .intrinsic _ args, h => exprUsesVarPredOptList_imp_mentionsVar args h
  | .call _ args, h => exprUsesVarPredList_imp_mentionsVar args h

theorem exprUsesVarPredLets_imp_mentionsVar {p : Var → Bool} :
    ∀ lets : List (Var × Expr), exprUsesVarPredLets p lets = true →
      ∃ v, p v = true ∧ exprMentionsVarLets v lets = true
  | [], h => by simp [exprUsesVarPredLets] at h
  | (_, e) :: rest, h => by
    simp only [exprUsesVarPredLets, Bool.or_eq_true] at h
    rcases h with he | hr
    · obtain ⟨v, hp, hm⟩ := exprUsesVarPred_imp_mentionsVar e he
      exact ⟨v, hp, by simp [exprMentionsVarLets, hm]⟩
    · obtain ⟨v, hp, hm⟩ := exprUsesVarPredLets_imp_mentionsVar rest hr
      exact ⟨v, hp, by simp [exprMentionsVarLets, hm]⟩

theorem exprUsesVarPredOptList_imp_mentionsVar {p : Var → Bool} :
    ∀ args : List (Option Expr), exprUsesVarPredOptList p args = true →
      ∃ v, p v = true ∧ exprMentionsVarOptList v args = true
  | [], h => by simp [exprUsesVarPredOptList] at h
  | none :: rest, h => exprUsesVarPredOptList_imp_mentionsVar rest h
  | some e :: rest, h => by
    simp only [exprUsesVarPredOptList, Bool.or_eq_true] at h
    rcases h with he | hr
    · obtain ⟨v, hp, hm⟩ := exprUsesVarPred_imp_mentionsVar e he
      exact ⟨v, hp, by simp [exprMentionsVarOptList, hm]⟩
    · obtain ⟨v, hp, hm⟩ := exprUsesVarPredOptList_imp_mentionsVar rest hr
      exact ⟨v, hp, by simp [exprMentionsVarOptList, hm]⟩

theorem exprUsesVarPredList_imp_mentionsVar {p : Var → Bool} :
    ∀ args : List Expr, exprUsesVarPredList p args = true →
      ∃ v, p v = true ∧ exprMentionsVarList v args = true
  | [], h => by simp [exprUsesVarPredList] at h
  | e :: rest, h => by
    simp only [exprUsesVarPredList, Bool.or_eq_true] at h
    rcases h with he | hr
    · obtain ⟨v, hp, hm⟩ := exprUsesVarPred_imp_mentionsVar e he
      exact ⟨v, hp, by simp [exprMentionsVarList, hm]⟩
    · obtain ⟨v, hp, hm⟩ := exprUsesVarPredList_imp_mentionsVar rest hr
      exact ⟨v, hp, by simp [exprMentionsVarList, hm]⟩

end

mutual

theorem exprUsesVarPred_congr {p q : Var → Bool} (h : ∀ v, p v = q v) :
    ∀ e : Expr, exprUsesVarPred p e = exprUsesVarPred q e
  | .var sym => h sym
  | .bufField _ _ => rfl
  | .const _ => rfl
  | .constBuf _ => rfl
  | .letE lets body => by
    simp [exprUsesVarPred, exprUsesVarPredLets_congr h lets, exprUsesVarPred_congr h body]
  | .binOp _ a b => by
    simp [exprUsesVarPred, exprUsesVarPred_congr h a, exprUsesVarPred_congr h b]
  | .not a => exprUsesVarPred_congr h a
  | .select c t f => by
    simp [exprUsesVarPred, exprUsesVarPred_congr h c, exprUsesVarPred_congr h t, exprUsesVarPred_congr h f]
  | .intrinsic _ args => exprUsesVarPredOptList_congr h args
  | .call _ args => exprUsesVarPredList_congr h args

theorem exprUsesVarPredLets_congr {p q : Var → Bool} (h : ∀ v, p v = q v) :
    ∀ lets : List (Var × Expr), exprUsesVarPredLets p lets = exprUsesVarPredLets q lets
  | [] => rfl
  | (_, e) :: rest => by
    simp [exprUsesVarPredLets, exprUsesVarPred_congr h e, exprUsesVarPredLets_congr h rest]

theorem exprUsesVarPredOptList_congr {p q : Var → Bool} (h : ∀ v, p v = q v) :
    ∀ args : List (Option Expr), exprUsesVarPredOptList p args = exprUsesVarPredOptList q args
  | [] => rfl
  | none :: rest => exprUsesVarPredOptList_congr h rest
  | some e :: rest => by
    simp [exprUsesVarPredOptList, exprUsesVarPred_congr h e, exprUsesVarPredOptList_congr h rest]

theorem exprUsesVarPredList_congr {p q : Var → Bool} (h : ∀ v, p v = q v) :
    ∀ args : List Expr, exprUsesVarPredList p args = exprUsesVarPredList q args
  | [] => rfl
  | e :: rest => by
    simp [exprUsesVarPredList, exprUsesVarPred_congr h e, exprUsesVarPredList_congr h rest]

end

mutual

/-- Every expression produced by `sanitizeExpr` contains no `.bufField` nodes. -/
theorem sanitizeExpr_noBufField {san san' : Sanitizer} {locals : List Var} :
    ∀ (e : Expr) {e' : Expr}, sanitizeExpr san locals e = .ok (e', san') →
      exprHasNoBufField e' = true
  | .var _, e', h => by
    simp only [sanitizeExpr] at h
    split at h
    · simp at h
    · simp only [Except.ok.injEq, Prod.mk.injEq] at h; rcases h with ⟨rfl, rfl⟩; rfl
  | .bufField _ _, e', h => by
    simp only [sanitizeExpr] at h
    split at h
    · simp only [Except.ok.injEq, Prod.mk.injEq] at h; rcases h with ⟨rfl, rfl⟩; rfl
    · simp at h
  | .const _, e', h => by
    simp only [sanitizeExpr, Except.ok.injEq, Prod.mk.injEq] at h; rcases h with ⟨rfl, rfl⟩; rfl
  | .constBuf _, e', h => by
    simp only [sanitizeExpr, Except.ok.injEq, Prod.mk.injEq] at h; rcases h with ⟨rfl, rfl⟩; rfl
  | .letE lets body, e', h => by
    simp only [sanitizeExpr, bind, Except.bind] at h
    cases h1 : sanitizeLets san locals lets with
    | error err => simp [h1] at h
    | ok p₁ =>
      rcases p₁ with ⟨lets', locals', san₁⟩; simp only [h1] at h
      cases h2 : sanitizeExpr san₁ locals' body with
      | error err => simp [h2] at h
      | ok p₂ =>
        rcases p₂ with ⟨body', san₂⟩
        simp only [h2, Except.ok.injEq, Prod.mk.injEq] at h; rcases h with ⟨rfl, rfl⟩
        simp [exprHasNoBufField, sanitizeLets_noBufField lets h1, sanitizeExpr_noBufField body h2]
  | .binOp _ a b, e', h => by
    simp only [sanitizeExpr, bind, Except.bind] at h
    cases h1 : sanitizeExpr san locals a with
    | error err => simp [h1] at h
    | ok p₁ =>
      rcases p₁ with ⟨a', san₁⟩; simp only [h1] at h
      cases h2 : sanitizeExpr san₁ locals b with
      | error err => simp [h2] at h
      | ok p₂ =>
        rcases p₂ with ⟨b', san₂⟩
        simp only [h2, Except.ok.injEq, Prod.mk.injEq] at h; rcases h with ⟨rfl, rfl⟩
        simp [exprHasNoBufField, sanitizeExpr_noBufField a h1, sanitizeExpr_noBufField b h2]
  | .not a, e', h => by
    simp only [sanitizeExpr, bind, Except.bind] at h
    cases h1 : sanitizeExpr san locals a with
    | error err => simp [h1] at h
    | ok p₁ =>
      rcases p₁ with ⟨a', san₁⟩
      simp only [h1, Except.ok.injEq, Prod.mk.injEq] at h; rcases h with ⟨rfl, rfl⟩
      simp [exprHasNoBufField, sanitizeExpr_noBufField a h1]
  | .select c t f, e', h => by
    simp only [sanitizeExpr, bind, Except.bind] at h
    cases h1 : sanitizeExpr san locals c with
    | error err => simp [h1] at h
    | ok p₁ =>
      rcases p₁ with ⟨c', san₁⟩; simp only [h1] at h
      cases h2 : sanitizeExpr san₁ locals t with
      | error err => simp [h2] at h
      | ok p₂ =>
        rcases p₂ with ⟨t', san₂⟩; simp only [h2] at h
        cases h3 : sanitizeExpr san₂ locals f with
        | error err => simp [h3] at h
        | ok p₃ =>
          rcases p₃ with ⟨f', san₃⟩
          simp only [h3, Except.ok.injEq, Prod.mk.injEq] at h; rcases h with ⟨rfl, rfl⟩
          simp [exprHasNoBufField, sanitizeExpr_noBufField c h1,
                sanitizeExpr_noBufField t h2, sanitizeExpr_noBufField f h3]
  | .call _ args, e', h => by
    simp only [sanitizeExpr, bind, Except.bind] at h
    cases h1 : sanitizeExprList san locals args with
    | error err => simp [h1] at h
    | ok p₁ =>
      rcases p₁ with ⟨args', san₁⟩
      simp only [h1, Except.ok.injEq, Prod.mk.injEq] at h; rcases h with ⟨rfl, rfl⟩
      exact sanitizeExprList_noBufField args h1
  | .intrinsic fn args, e', h => by
    cases fn with
    | bufferAt =>
      cases args with
      | nil => simp [sanitizeExpr] at h
      | cons hd rest =>
        cases hd with
        | none => simp [sanitizeExpr] at h
        | some a =>
          cases a with
          | var sym =>
            simp only [sanitizeExpr] at h
            split at h
            · split at h
              · simp at h
              · simp only [bind, Except.bind] at h
                cases h1 : sanitizeOptExprList san locals rest with
                | error err => simp [h1] at h
                | ok p₁ =>
                  rcases p₁ with ⟨coordArgs', san₁⟩
                  simp only [h1, Except.ok.injEq, Prod.mk.injEq] at h; rcases h with ⟨rfl, rfl⟩; rfl
            · simp at h
          | _ => simp [sanitizeExpr] at h
    | bufferSizeBytes | validateBuffer =>
      cases args with
      | nil => simp [sanitizeExpr] at h
      | cons hd rest =>
        cases hd with
        | none => simp [sanitizeExpr] at h
        | some a =>
          cases a with
          | var sym =>
            cases rest with
            | nil =>
              simp only [sanitizeExpr] at h
              split at h
              · simp only [Except.ok.injEq, Prod.mk.injEq] at h; rcases h with ⟨rfl, rfl⟩; rfl
              · simp at h
            | cons _ _ => simp [sanitizeExpr] at h
          | _ => simp [sanitizeExpr] at h
    | abs | andThen | orElse =>
      simp only [sanitizeExpr, isPureIntrinsic, ↓reduceIte, bind, Except.bind] at h
      cases h1 : sanitizeOptExprList san locals args with
      | error err => simp [h1] at h
      | ok p₁ =>
        rcases p₁ with ⟨args', san₁⟩
        simp only [h1, Except.ok.injEq, Prod.mk.injEq] at h; rcases h with ⟨rfl, rfl⟩
        exact sanitizeOptExprList_noBufField args h1
    | free | traceBegin | traceEnd | semaphoreInit | semaphoreSignal | semaphoreWait | waitFor =>
      simp [sanitizeExpr, isPureIntrinsic] at h
termination_by e => sizeOf e

theorem sanitizeLets_noBufField {san san' : Sanitizer} {locals locals' : List Var} :
    ∀ (lets : List (Var × Expr)) {lets' : List (Var × Expr)},
      sanitizeLets san locals lets = .ok (lets', locals', san') →
      exprHasNoBufFieldLets lets' = true
  | [], lets', h => by
    simp only [sanitizeLets, Except.ok.injEq, Prod.mk.injEq] at h; rcases h with ⟨rfl, rfl, rfl⟩; rfl
  | (sym, e) :: rest, lets', h => by
    simp only [sanitizeLets] at h
    split at h
    · simp at h
    · split at h
      · simp at h
      · simp only [bind, Except.bind] at h
        cases h1 : sanitizeExpr san locals e with
        | error err => simp [h1] at h
        | ok p₁ =>
          rcases p₁ with ⟨e', san₁⟩; simp only [h1] at h
          cases h2 : sanitizeLets san₁ (sym :: locals) rest with
          | error err => simp [h2] at h
          | ok p₂ =>
            rcases p₂ with ⟨rest', locals'', san₂⟩
            simp only [h2, Except.ok.injEq, Prod.mk.injEq] at h; rcases h with ⟨rfl, rfl, rfl⟩
            have h1' := sanitizeExpr_noBufField e h1
            have h2' := sanitizeLets_noBufField rest h2
            simp [exprHasNoBufFieldLets, h1', h2']
termination_by lets => sizeOf lets

theorem sanitizeOptExprList_noBufField {san san' : Sanitizer} {locals : List Var} :
    ∀ (args : List (Option Expr)) {args' : List (Option Expr)},
      sanitizeOptExprList san locals args = .ok (args', san') →
      exprHasNoBufFieldOptList args' = true
  | [], args', h => by
    simp only [sanitizeOptExprList, Except.ok.injEq, Prod.mk.injEq] at h; rcases h with ⟨rfl, rfl⟩; rfl
  | none :: rest, args', h => by
    simp only [sanitizeOptExprList, bind, Except.bind] at h
    cases h1 : sanitizeOptExprList san locals rest with
    | error err => simp [h1] at h
    | ok p₁ =>
      rcases p₁ with ⟨rest', san₁⟩
      simp only [h1, Except.ok.injEq, Prod.mk.injEq] at h; rcases h with ⟨rfl, rfl⟩
      have hr := sanitizeOptExprList_noBufField rest h1
      exact hr
  | some a :: rest, args', h => by
    simp only [sanitizeOptExprList, bind, Except.bind] at h
    cases h1 : sanitizeExpr san locals a with
    | error err => simp [h1] at h
    | ok p₁ =>
      rcases p₁ with ⟨a', san₁⟩; simp only [h1] at h
      cases h2 : sanitizeOptExprList san₁ locals rest with
      | error err => simp [h2] at h
      | ok p₂ =>
        rcases p₂ with ⟨rest', san₂⟩
        simp only [h2, Except.ok.injEq, Prod.mk.injEq] at h; rcases h with ⟨rfl, rfl⟩
        simp [exprHasNoBufFieldOptList, sanitizeExpr_noBufField a h1,
              sanitizeOptExprList_noBufField rest h2]
termination_by args => sizeOf args

theorem sanitizeExprList_noBufField {san san' : Sanitizer} {locals : List Var} :
    ∀ (args : List Expr) {args' : List Expr},
      sanitizeExprList san locals args = .ok (args', san') →
      exprHasNoBufFieldList args' = true
  | [], args', h => by
    simp only [sanitizeExprList, Except.ok.injEq, Prod.mk.injEq] at h; rcases h with ⟨rfl, rfl⟩; rfl
  | a :: rest, args', h => by
    simp only [sanitizeExprList, bind, Except.bind] at h
    cases h1 : sanitizeExpr san locals a with
    | error err => simp [h1] at h
    | ok p₁ =>
      rcases p₁ with ⟨a', san₁⟩; simp only [h1] at h
      cases h2 : sanitizeExprList san₁ locals rest with
      | error err => simp [h2] at h
      | ok p₂ =>
        rcases p₂ with ⟨rest', san₂⟩
        simp only [h2, Except.ok.injEq, Prod.mk.injEq] at h; rcases h with ⟨rfl, rfl⟩
        simp [exprHasNoBufFieldList, sanitizeExpr_noBufField a h1,
              sanitizeExprList_noBufField rest h2]
termination_by args => sizeOf args

end

/-! ### Pure `evalPureInt` & `evalPureInterval` Lemmas -/

theorem evalPureInt_const (fnEnv : PureExprEnv) (ρ : Env) (k : Int) :
    evalPureInt fnEnv ρ (.const k) = .ok k := by
  simp [evalPureInt, evalPureExpr, evalExpr, Except.map, bind, Except.bind]

theorem evalPureInt_binOp {fnEnv : PureExprEnv} {ρ : Env} {op : BinOp} {a b : Expr}
    {va vb : Int} (hpb : isPureExpr b = true)
    (ha : evalPureInt fnEnv ρ a = .ok va) (hb : evalPureInt fnEnv ρ b = .ok vb) :
    evalPureInt fnEnv ρ (.binOp op a b) = .ok (evalIntBinOp op va vb) := by
  unfold evalPureInt evalPureExpr at ha hb ⊢
  simp only [evalExpr, bind, Except.bind] at ha hb ⊢
  cases ha' : evalExpr fnEnv (fun _ => false) ρ {} a with
  | error err => simp [ha', Except.map] at ha
  | ok pa =>
    rcases pa with ⟨rva, sta⟩
    simp only [ha', Except.map] at ha
    cases rva with
    | int na =>
      simp only [Except.ok.injEq] at ha; subst ha
      dsimp only
      rw [evalExpr_eq_evalPureExpr hpb]
      cases hb' : evalPureExpr fnEnv ρ b with
      | error err =>
        unfold evalPureExpr at hb'
        rw [hb'] at hb; simp at hb
      | ok rvb =>
        unfold evalPureExpr at hb'
        rw [hb'] at hb
        cases rvb with
        | int nb =>
          simp only [Except.ok.injEq] at hb; subst hb
          simp [evalBinOp, Except.map]
        | _ => simp at hb
    | _ => simp at ha

theorem evalPureInt_binOp_inv {fnEnv : PureExprEnv} {ρ : Env} {op : BinOp} {a b : Expr} {x : Int}
    (hop : op = .add ∨ op = .sub ∨ op = .mul ∨ op = .div ∨ op = .mod ∨ op = .min ∨ op = .max)
    (hpb : isPureExpr b = true)
    (h : evalPureInt fnEnv ρ (.binOp op a b) = .ok x) :
    ∃ va vb, evalPureInt fnEnv ρ a = .ok va ∧ evalPureInt fnEnv ρ b = .ok vb ∧
      x = evalIntBinOp op va vb := by
  unfold evalPureInt evalPureExpr at h ⊢
  simp only [evalExpr, bind, Except.bind] at h ⊢
  cases ha' : evalExpr fnEnv (fun _ => false) ρ {} a with
  | error err => simp [ha', Except.map] at h
  | ok pa =>
    rcases pa with ⟨rva, sta⟩
    simp only [ha'] at h
    rw [evalExpr_eq_evalPureExpr hpb] at h
    cases hb' : evalPureExpr fnEnv ρ b with
    | error err => simp [hb', Except.map] at h
    | ok rvb =>
      simp only [hb', Except.map] at h
      cases rva <;> cases rvb <;>
        (rcases hop with rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
          simp [evalBinOp] at h)
      all_goals
        subst h
        exact ⟨_, _, by simp [Except.map], by unfold evalPureExpr at hb'; rw [hb'], rfl⟩

theorem evalPureInt_select {fnEnv : PureExprEnv} {ρ : Env} {c t f : Expr} {vc : Int}
    (hpt : isPureExpr t = true) (hpf : isPureExpr f = true)
    (hc : evalPureInt fnEnv ρ c = .ok vc) :
    evalPureInt fnEnv ρ (.select c t f) =
      if vc != 0 then evalPureInt fnEnv ρ t else evalPureInt fnEnv ρ f := by
  unfold evalPureInt evalPureExpr at hc ⊢
  simp only [evalExpr, bind, Except.bind] at hc ⊢
  cases hc' : evalExpr fnEnv (fun _ => false) ρ {} c with
  | error err => simp [hc', Except.map] at hc
  | ok pc =>
    rcases pc with ⟨rvc, stc⟩
    simp only [hc', Except.map] at hc
    cases rvc with
    | int nc =>
      simp only [Except.ok.injEq] at hc; subst hc
      simp only [RuntimeVal.isTruthy]
      by_cases hne : (nc != 0) = true
      · simp only [hne, ↓reduceIte]
        rw [evalExpr_eq_evalPureExpr hpt]
        unfold evalPureExpr
        cases evalExpr fnEnv (fun _ => false) ρ {} t with
        | error err => rfl
        | ok p => simp [Except.map]
      · simp only [hne, Bool.false_eq_true, ↓reduceIte]
        rw [evalExpr_eq_evalPureExpr hpf]
        unfold evalPureExpr
        cases evalExpr fnEnv (fun _ => false) ρ {} f with
        | error err => rfl
        | ok p => simp [Except.map]
    | _ => simp at hc

theorem evalPureInt_select_inv {fnEnv : PureExprEnv} {ρ : Env} {c t f : Expr} {x : Int}
    (hpt : isPureExpr t = true) (hpf : isPureExpr f = true)
    (h : evalPureInt fnEnv ρ (.select c t f) = .ok x) :
    evalPureInt fnEnv ρ t = .ok x ∨ evalPureInt fnEnv ρ f = .ok x := by
  unfold evalPureInt evalPureExpr at h ⊢
  simp only [evalExpr, bind, Except.bind] at h ⊢
  cases hc' : evalExpr fnEnv (fun _ => false) ρ {} c with
  | error err => simp [hc', Except.map] at h
  | ok pc =>
    rcases pc with ⟨rvc, stc⟩
    simp only [hc'] at h
    by_cases htr : rvc.isTruthy = true
    · simp only [htr, ↓reduceIte] at h
      rw [evalExpr_eq_evalPureExpr hpt] at h
      left
      cases ht' : evalPureExpr fnEnv ρ t with
      | error err => simp [ht', Except.map] at h
      | ok rvt =>
        simp only [ht', Except.map] at h
        unfold evalPureExpr at ht'; rw [ht']; exact h
    · simp only [htr, Bool.false_eq_true, ↓reduceIte] at h
      rw [evalExpr_eq_evalPureExpr hpf] at h
      right
      cases hf' : evalPureExpr fnEnv ρ f with
      | error err => simp [hf', Except.map] at h
      | ok rvf =>
        simp only [hf', Except.map] at h
        unfold evalPureExpr at hf'; rw [hf']; exact h

theorem evalPureInt_abs_inv {fnEnv : PureExprEnv} {ρ : Env} {a : Expr} {x : Int}
    (h : evalPureInt fnEnv ρ (.intrinsic .abs [some a]) = .ok x) :
    ∃ va, evalPureInt fnEnv ρ a = .ok va ∧ x = Int.ofNat va.natAbs := by
  unfold evalPureInt evalPureExpr at h ⊢
  simp only [evalExpr, bind, Except.bind] at h ⊢
  cases ha' : evalExpr fnEnv (fun _ => false) ρ {} a with
  | error err => simp [ha', Except.map] at h
  | ok pa =>
    rcases pa with ⟨rva, sta⟩
    simp only [ha'] at h
    cases rva with
    | int na =>
      simp only [Except.map, Except.ok.injEq] at h
      exact ⟨na, by simp [Except.map], h.symm⟩
    | _ => simp [Except.map] at h

/-- Clean endpoint predicate matching an optional `Expr` against an evaluated optional `Int`. -/
abbrev OptEndpointEval (fnEnv : PureExprEnv) (ρ : Env) (e? : Option Expr) (v? : Option Int) : Prop :=
  match e?, v? with
  | some e, some v => evalPureInt fnEnv ρ e = .ok v
  | none, none => True
  | _, _ => False

/-- Clean endpoint characterization of `evalPureInterval fnEnv ρ iv = .ok (lo?, hi?)`. -/
theorem evalPureInterval_iff (fnEnv : PureExprEnv) (ρ : Env) (iv : IntervalExpr)
    (lo? hi? : Option Int) :
    evalPureInterval fnEnv ρ iv = .ok (lo?, hi?) ↔
      OptEndpointEval fnEnv ρ iv.min lo? ∧ OptEndpointEval fnEnv ρ iv.max hi? := by
  rcases iv with ⟨min?, max?⟩
  unfold evalPureInterval OptEndpointEval; simp only [bind, Except.bind]
  cases min? with
  | none =>
    cases max? with
    | none =>
      cases lo? <;> cases hi? <;> simp
    | some eMax =>
      cases hMax : evalPureInt fnEnv ρ eMax with
      | error err => cases lo? <;> cases hi? <;> simp [Except.map, hMax]
      | ok vMax => cases lo? <;> cases hi? <;> simp [Except.map, hMax, eq_comm]
  | some eMin =>
    cases hMin : evalPureInt fnEnv ρ eMin with
    | error err => cases lo? <;> cases hi? <;> simp [Except.map, hMin]
    | ok vMin =>
      simp only [Except.map, hMin]
      cases max? with
      | none => cases lo? <;> cases hi? <;> simp [hMin, eq_comm]
      | some eMax =>
        cases hMax : evalPureInt fnEnv ρ eMax with
        | error err => cases lo? <;> cases hi? <;> simp [hMax]
        | ok vMax => cases lo? <;> cases hi? <;> simp [hMin, hMax, eq_comm]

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

theorem optIntervalSubset_refl (a : Option Int × Option Int) : OptIntervalSubset a a := by
  right
  exact ⟨fun lo h => ⟨lo, h, le_refl _⟩, fun hi h => ⟨hi, h, le_refl _⟩⟩

theorem optIntervalSubset_trans {a b c : Option Int × Option Int}
    (hab : OptIntervalSubset a b) (hbc : OptIntervalSubset b c) :
    OptIntervalSubset a c := by
  rcases hab with ⟨loA, hiA, h1, h2, hlt⟩ | ⟨hloAB, hhiAB⟩
  · exact Or.inl ⟨loA, hiA, h1, h2, hlt⟩
  · rcases hbc with ⟨loB, hiB, h1, h2, hlt⟩ | ⟨hloBC, hhiBC⟩
    · obtain ⟨loA, hloA, hle1⟩ := hloAB loB h1
      obtain ⟨hiA, hhiA, hle2⟩ := hhiAB hiB h2
      exact Or.inl ⟨loA, hiA, hloA, hhiA, by omega⟩
    · right
      constructor
      · intro loC hC
        obtain ⟨loB, hB, hle1⟩ := hloBC loC hC
        obtain ⟨loA, hA, hle2⟩ := hloAB loB hB
        exact ⟨loA, hA, le_trans hle1 hle2⟩
      · intro hiC hC
        obtain ⟨hiB, hB, hle1⟩ := hhiBC hiC hC
        obtain ⟨hiA, hA, hle2⟩ := hhiAB hiB hB
        exact ⟨hiA, hA, le_trans hle2 hle1⟩

theorem optIntervalSubset_empty (b : Option Int × Option Int) :
    OptIntervalSubset (some 1, some 0) b :=
  Or.inl ⟨1, 0, rfl, rfl, by omega⟩

theorem optIntervalSubset_bounded_of_target {a : Option Int × Option Int} {lc hc : Int}
    (h : OptIntervalSubset a (some lc, some hc)) :
    ∃ la ha, a = (some la, some ha) := by
  rcases h with ⟨lo, hi, h1, h2, _⟩ | ⟨hlo, hhi⟩
  · rcases a with ⟨a1, a2⟩; simp only at h1 h2; subst h1; subst h2; exact ⟨lo, hi, rfl⟩
  · obtain ⟨lo, h1, _⟩ := hlo lc rfl
    obtain ⟨hi, h2, _⟩ := hhi hc rfl
    rcases a with ⟨a1, a2⟩; simp only at h1 h2; subst h1; subst h2; exact ⟨lo, hi, rfl⟩

theorem optIntervalSubset_contains {a b : Option Int × Option Int}
    (hsub : OptIntervalSubset a b) {x : Int} (hx : OptIntervalContains a x) :
    OptIntervalContains b x := by
  rcases hsub with ⟨lo, hi, h1, h2, hlt⟩ | ⟨hlo, hhi⟩
  · have := hx.1 lo h1
    have := hx.2 hi h2
    omega
  · constructor
    · intro loB hB
      obtain ⟨loA, hA, hle⟩ := hlo loB hB
      exact le_trans hle (hx.1 loA hA)
    · intro hiB hB
      obtain ⟨hiA, hA, hle⟩ := hhi hiB hB
      exact le_trans (hx.2 hiA hA) hle

theorem optIntervalEmptyAwareUnion_contains_left {a b : Option Int × Option Int} {x : Int}
    (hx : OptIntervalContains a x) :
    OptIntervalContains (optIntervalEmptyAwareUnion a b) x := by
  rcases a with ⟨la?, ha?⟩; rcases b with ⟨lb?, hb?⟩
  unfold optIntervalEmptyAwareUnion
  cases la? with
  | none =>
    simp only [optIntervalUnion, OptIntervalContains] at hx ⊢
    refine ⟨fun _ h => by simp at h, fun hi h => ?_⟩
    cases ha? <;> cases hb? <;> simp at h
    subst h; exact le_trans (hx.2 _ rfl) (le_max_left _ _)
  | some la =>
    cases ha? with
    | none =>
      simp only [optIntervalUnion, OptIntervalContains] at hx ⊢
      refine ⟨fun lo h => ?_, fun _ h => by simp at h⟩
      cases lb? <;> simp at h; subst h; exact le_trans (min_le_left _ _) (hx.1 _ rfl)
    | some ha =>
      have hleA : la ≤ ha := le_trans (hx.1 la rfl) (hx.2 ha rfl)
      cases lb? with
      | none =>
        simp only [optIntervalUnion, OptIntervalContains] at hx ⊢
        refine ⟨fun _ h => by simp at h, fun hi h => ?_⟩
        cases hb? <;> simp at h; subst h; exact le_trans (hx.2 ha rfl) (le_max_left _ _)
      | some lb =>
        cases hb? with
        | none =>
          simp only [optIntervalUnion, OptIntervalContains] at hx ⊢
          exact ⟨fun lo h => by simp at h; subst h; exact le_trans (min_le_left _ _) (hx.1 la rfl),
                 fun _ h => by simp at h⟩
        | some hb =>
          have hnot : ¬ (ha < la) := by omega
          simp only [hnot, ↓reduceIte]
          split
          · exact hx
          · simp only [OptIntervalContains, Option.some.injEq] at hx ⊢
            exact ⟨fun lo h => h ▸ le_trans (min_le_left _ _) (hx.1 la rfl),
                   fun hi h => h ▸ le_trans (hx.2 ha rfl) (le_max_left _ _)⟩

theorem optIntervalEmptyAwareUnion_contains_right {a b : Option Int × Option Int} {x : Int}
    (hx : OptIntervalContains b x) :
    OptIntervalContains (optIntervalEmptyAwareUnion a b) x := by
  rcases a with ⟨la?, ha?⟩; rcases b with ⟨lb?, hb?⟩
  unfold optIntervalEmptyAwareUnion
  cases lb? with
  | none =>
    cases la? <;> cases ha? <;> simp only [optIntervalUnion, OptIntervalContains] at hx ⊢
    all_goals constructor
    all_goals first
      | (intro lo h; simp at h)
      | (intro hi h; cases hb? <;> simp at h; subst h; exact le_trans (hx.2 _ rfl) (le_max_right _ _))
  | some lb =>
    cases hb? with
    | none =>
      cases la? <;> cases ha? <;> simp only [optIntervalUnion, OptIntervalContains] at hx ⊢
      all_goals constructor
      all_goals first
        | (intro lo h; simp at h; subst h; exact le_trans (min_le_right _ _) (hx.1 lb rfl))
        | (intro lo h; simp at h)
    | some hb =>
      have hleB : lb ≤ hb := le_trans (hx.1 lb rfl) (hx.2 hb rfl)
      cases la? with
      | none =>
        simp only [optIntervalUnion, OptIntervalContains] at hx ⊢
        refine ⟨fun _ h => by simp at h, fun hi h => ?_⟩
        cases ha? <;> simp at h; subst h; exact le_trans (hx.2 hb rfl) (le_max_right _ _)
      | some la =>
        cases ha? with
        | none =>
          simp only [optIntervalUnion, OptIntervalContains] at hx ⊢
          exact ⟨fun lo h => by simp at h; subst h; exact le_trans (min_le_right _ _) (hx.1 lb rfl),
                 fun _ h => by simp at h⟩
        | some ha =>
          have hnotB : ¬ (hb < lb) := by omega
          by_cases hA : ha < la
          · simp only [hA, ↓reduceIte]; exact hx
          · simp only [hA, hnotB, ↓reduceIte]
            simp only [OptIntervalContains, Option.some.injEq] at hx ⊢
            exact ⟨fun lo h => h ▸ le_trans (min_le_right _ _) (hx.1 lb rfl),
                   fun hi h => h ▸ le_trans (hx.2 hb rfl) (le_max_right _ _)⟩

theorem optIntervalEmptyAwareUnion_subset_bounded {a b : Option Int × Option Int} {lc hc : Int}
    (hac : OptIntervalSubset a (some lc, some hc))
    (hbc : OptIntervalSubset b (some lc, some hc)) :
    OptIntervalSubset (optIntervalEmptyAwareUnion a b) (some lc, some hc) := by
  obtain ⟨la, ha, rfl⟩ := optIntervalSubset_bounded_of_target hac
  obtain ⟨lb, hb, rfl⟩ := optIntervalSubset_bounded_of_target hbc
  unfold optIntervalEmptyAwareUnion
  by_cases hA : ha < la
  · simp only [hA, ↓reduceIte]; exact hbc
  · by_cases hB : hb < lb
    · simp only [hA, hB, ↓reduceIte]; exact hac
    · simp only [hA, hB, ↓reduceIte]
      rcases hac with ⟨_, _, h1, h2, hlt⟩ | ⟨hloA, hhiA⟩
      · simp at h1 h2; omega
      · rcases hbc with ⟨_, _, h1, h2, hlt⟩ | ⟨hloB, hhiB⟩
        · simp at h1 h2; omega
        · obtain ⟨loA, hA1, hleA1⟩ := hloA lc rfl
          obtain ⟨hiA, hA2, hleA2⟩ := hhiA hc rfl
          obtain ⟨loB, hB1, hleB1⟩ := hloB lc rfl
          obtain ⟨hiB, hB2, hleB2⟩ := hhiB hc rfl
          simp only [Option.some.injEq] at hA1 hA2 hB1 hB2
          subst hA1; subst hA2; subst hB1; subst hB2
          right
          exact ⟨fun _ h => by simp at h; subst h; exact ⟨min la lb, rfl, le_min hleA1 hleB1⟩,
                 fun _ h => by simp at h; subst h; exact ⟨max ha hb, rfl, max_le hleA2 hleB2⟩⟩

theorem optIntervalEmptyAwareUnion_mono_interval {a b : Option Int × Option Int} {ivA ivB : Interval}
    (hA : OptIntervalSubset a (some ivA.min, some ivA.max))
    (hB : OptIntervalSubset b (some ivB.min, some ivB.max)) :
    OptIntervalSubset
      (optIntervalEmptyAwareUnion a b)
      (some (Interval.union ivA ivB).min, some (Interval.union ivA ivB).max) := by
  have hSubA : OptIntervalSubset a
      (some (Interval.union ivA ivB).min, some (Interval.union ivA ivB).max) :=
    optIntervalSubset_trans hA (Or.inr
      ⟨fun _ h => ⟨ivA.min, rfl, by simp [Interval.union] at h; omega⟩,
       fun _ h => ⟨ivA.max, rfl, by simp [Interval.union] at h; omega⟩⟩)
  have hSubB : OptIntervalSubset b
      (some (Interval.union ivA ivB).min, some (Interval.union ivA ivB).max) :=
    optIntervalSubset_trans hB (Or.inr
      ⟨fun _ h => ⟨ivB.min, rfl, by simp [Interval.union] at h; omega⟩,
       fun _ h => ⟨ivB.max, rfl, by simp [Interval.union] at h; omega⟩⟩)
  exact optIntervalEmptyAwareUnion_subset_bounded hSubA hSubB

theorem optIntervalIntersect_contains_iff (a b : Option Int × Option Int) (x : Int) :
    OptIntervalContains (optIntervalIntersect a b) x ↔
      OptIntervalContains a x ∧ OptIntervalContains b x := by
  rcases a with ⟨la?, ha?⟩; rcases b with ⟨lb?, hb?⟩
  unfold optIntervalIntersect OptIntervalContains
  cases la? <;> cases lb? <;> cases ha? <;> cases hb? <;> simp <;> omega

theorem optIntervalIntersect_mono_left {a₁ a₂ b : Option Int × Option Int}
    (h : OptIntervalSubset a₁ a₂) :
    OptIntervalSubset (optIntervalIntersect a₁ b) (optIntervalIntersect a₂ b) := by
  rcases a₁ with ⟨la₁?, ha₁?⟩; rcases a₂ with ⟨la₂?, ha₂?⟩; rcases b with ⟨lb?, hb?⟩
  rcases h with ⟨lo1, hi1, h1, h2, hlt⟩ | ⟨hlo, hhi⟩
  · simp only at h1 h2; subst h1; subst h2
    left
    cases lb? <;> cases hb? <;> simp only [optIntervalIntersect]
    · exact ⟨lo1, hi1, rfl, rfl, hlt⟩
    · exact ⟨lo1, min hi1 _, rfl, rfl, by omega⟩
    · exact ⟨max lo1 _, hi1, rfl, rfl, by omega⟩
    · exact ⟨max lo1 _, min hi1 _, rfl, rfl, by omega⟩
  · right
    constructor
    · intro loR hR
      cases la₂? with
      | none =>
        cases lb? with
        | none => simp [optIntervalIntersect] at hR
        | some lb =>
          simp only [optIntervalIntersect, Option.some.injEq] at hR; subst hR
          cases la₁? with
          | none => exact ⟨lb, rfl, le_refl _⟩
          | some la₁ => exact ⟨max la₁ lb, rfl, le_max_right _ _⟩
      | some la₂ =>
        obtain ⟨la₁, hA1, hleA⟩ := hlo la₂ rfl
        simp only at hA1; subst hA1
        cases lb? with
        | none =>
          simp only [optIntervalIntersect, Option.some.injEq] at hR; subst hR
          exact ⟨la₁, rfl, hleA⟩
        | some lb =>
          simp only [optIntervalIntersect, Option.some.injEq] at hR; subst hR
          exact ⟨max la₁ lb, rfl, max_le_max_right lb hleA⟩
    · intro hiR hR
      cases ha₂? with
      | none =>
        cases hb? with
        | none => simp [optIntervalIntersect] at hR
        | some hb =>
          simp only [optIntervalIntersect, Option.some.injEq] at hR; subst hR
          cases ha₁? with
          | none => exact ⟨hb, rfl, le_refl _⟩
          | some ha₁ => exact ⟨min ha₁ hb, rfl, min_le_right _ _⟩
      | some ha₂ =>
        obtain ⟨ha₁, hA1, hleA⟩ := hhi ha₂ rfl
        simp only at hA1; subst hA1
        cases hb? with
        | none =>
          simp only [optIntervalIntersect, Option.some.injEq] at hR; subst hR
          exact ⟨ha₁, rfl, hleA⟩
        | some hb =>
          simp only [optIntervalIntersect, Option.some.injEq] at hR; subst hR
          exact ⟨min ha₁ hb, rfl, min_le_min_right hb hleA⟩

theorem bufferCoversOptInterval_mono_bounded {b : BufferVal} {d : Nat}
    {a : Option Int × Option Int} {lc hc : Int}
    (hsub : OptIntervalSubset a (some lc, some hc))
    (hcov : BufferCoversOptInterval b d (some lc, some hc)) :
    BufferCoversOptInterval b d a := by
  rcases hsub with ⟨loA, hiA, h1, h2, hlt⟩ | ⟨hlo, hhi⟩
  · exact Or.inl ⟨loA, hiA, h1, h2, hlt⟩
  · rcases hcov with ⟨loC, hiC, h1, h2, hlt⟩ | hbc | ⟨hmin, hmax⟩
    · obtain ⟨loA, hA1, hle1⟩ := hlo loC h1
      obtain ⟨hiA, hA2, hle2⟩ := hhi hiC h2
      exact Or.inl ⟨loA, hiA, hA1, hA2, by omega⟩
    · exact Or.inr (Or.inl hbc)
    · right; right
      obtain ⟨loA, hA1, hleLo⟩ := hlo lc rfl
      obtain ⟨hiA, hA2, hleHi⟩ := hhi hc rfl
      refine ⟨fun lo h => ?_, fun hi h => ?_⟩
      · rw [hA1] at h; simp at h; subst h; exact le_trans (hmin lc rfl) hleLo
      · rw [hA2] at h; simp at h; subst h; exact le_trans hleHi (hmax hc rfl)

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

theorem exprSafe_mono {p q : Var → Prop} (h : ∀ v, p v → q v) {e : Expr} (hs : ExprSafe p e) :
    ExprSafe q e :=
  ⟨hs.1, hs.2.1, fun v hv => h v (hs.2.2 v hv)⟩

theorem intervalSafe_mono {p q : Var → Prop} (h : ∀ v, p v → q v) {iv : IntervalExpr}
    (hs : IntervalSafe p iv) : IntervalSafe q iv :=
  ⟨fun e he => exprSafe_mono h (hs.1 e he), fun e he => exprSafe_mono h (hs.2 e he)⟩

theorem exprSafe_const (okVar : Var → Prop) (k : Int) : ExprSafe okVar (.const k) :=
  ⟨rfl, rfl, by simp [exprMentionsVar]⟩

theorem exprSafe_binOp {okVar : Var → Prop} {op : BinOp} {a b : Expr}
    (ha : ExprSafe okVar a) (hb : ExprSafe okVar b) :
    ExprSafe okVar (.binOp op a b) :=
  ⟨by simp [isPureExpr, ha.1, hb.1],
   by simp [exprHasNoBufField, ha.2.1, hb.2.1],
   fun v hv => by
     simp only [exprMentionsVar, Bool.or_eq_true] at hv
     exact hv.elim (ha.2.2 v) (hb.2.2 v)⟩

theorem exprSafe_select {okVar : Var → Prop} {c t f : Expr}
    (hc : ExprSafe okVar c) (ht : ExprSafe okVar t) (hf : ExprSafe okVar f) :
    ExprSafe okVar (.select c t f) :=
  ⟨by simp [isPureExpr, hc.1, ht.1, hf.1],
   by simp [exprHasNoBufField, hc.2.1, ht.2.1, hf.2.1],
   fun v hv => by
     simp only [exprMentionsVar, Bool.or_eq_true] at hv
     rcases hv with (h1 | h2) | h3
     · exact hc.2.2 v h1
     · exact ht.2.2 v h2
     · exact hf.2.2 v h3⟩

theorem intervalSafe_union {okVar : Var → Prop} {a b : IntervalExpr}
    (ha : IntervalSafe okVar a) (hb : IntervalSafe okVar b) :
    IntervalSafe okVar (IntervalExpr.union a b) := by
  rcases a with ⟨la?, ha?⟩; rcases b with ⟨lb?, hb?⟩
  constructor
  · intro e he
    cases la? <;> cases lb? <;> simp [IntervalExpr.union] at he
    subst he; exact exprSafe_binOp (op := .min) (ha.1 _ rfl) (hb.1 _ rfl)
  · intro e he
    cases ha? <;> cases hb? <;> simp [IntervalExpr.union] at he
    subst he; exact exprSafe_binOp (op := .max) (ha.2 _ rfl) (hb.2 _ rfl)

theorem intervalSafe_intersect {okVar : Var → Prop} {a b : IntervalExpr}
    (ha : IntervalSafe okVar a) (hb : IntervalSafe okVar b) :
    IntervalSafe okVar (IntervalExpr.intersect a b) := by
  rcases a with ⟨la?, ha?⟩; rcases b with ⟨lb?, hb?⟩
  constructor
  · intro e he
    cases la? <;> cases lb? <;> simp [IntervalExpr.intersect] at he
    · subst he; exact hb.1 _ rfl
    · subst he; exact ha.1 _ rfl
    · subst he; exact exprSafe_binOp (op := .max) (ha.1 _ rfl) (hb.1 _ rfl)
  · intro e he
    cases ha? <;> cases hb? <;> simp [IntervalExpr.intersect] at he
    · subst he; exact hb.2 _ rfl
    · subst he; exact ha.2 _ rfl
    · subst he; exact exprSafe_binOp (op := .min) (ha.2 _ rfl) (hb.2 _ rfl)

theorem intervalSafe_emptyAwareIntervalUnion {okVar : Var → Prop} {a b : IntervalExpr}
    (ha : IntervalSafe okVar a) (hb : IntervalSafe okVar b) :
    IntervalSafe okVar (emptyAwareIntervalUnion a b) := by
  rcases a with ⟨la?, ha?⟩; rcases b with ⟨lb?, hb?⟩
  unfold emptyAwareIntervalUnion
  cases la? with
  | none => exact intervalSafe_union ha hb
  | some la =>
    cases ha? with
    | none => exact intervalSafe_union ha hb
    | some haE =>
      cases lb? with
      | none => exact intervalSafe_union ha hb
      | some lb =>
        cases hb? with
        | none => exact intervalSafe_union ha hb
        | some hbE =>
          have h1 := ha.1 la rfl; have h2 := ha.2 haE rfl
          have h3 := hb.1 lb rfl; have h4 := hb.2 hbE rfl
          have haEmpty := exprSafe_binOp (op := .lt) h2 h1
          have hbEmpty := exprSafe_binOp (op := .lt) h4 h3
          constructor
          · intro e he; simp only [Option.some.injEq] at he; subst he
            exact exprSafe_select haEmpty h3 (exprSafe_select hbEmpty h1 (exprSafe_binOp (op := .min) h1 h3))
          · intro e he; simp only [Option.some.injEq] at he; subst he
            exact exprSafe_select haEmpty h4 (exprSafe_select hbEmpty h2 (exprSafe_binOp (op := .max) h2 h4))

theorem intervalSafe_guardIntervalByEmpty {okVar : Var → Prop} {cond : Expr} {iv : IntervalExpr}
    (hc : ExprSafe okVar cond) (hiv : IntervalSafe okVar iv) :
    IntervalSafe okVar (guardIntervalByEmpty cond iv) := by
  rcases iv with ⟨lo?, hi?⟩
  unfold guardIntervalByEmpty
  cases lo? with
  | none => exact hiv
  | some lo =>
    cases hi? with
    | none => exact hiv
    | some hi =>
      constructor
      · intro e he; simp only [Option.some.injEq] at he; subst he
        exact exprSafe_select hc (exprSafe_const _ 1) (hiv.1 lo rfl)
      · intro e he; simp only [Option.some.injEq] at he; subst he
        exact exprSafe_select hc (exprSafe_const _ 0) (hiv.2 hi rfl)

private theorem rawBoundsOfExpr_safe_noDim {okVar : Var → Prop} {dimBounds : Var → Option IntervalExpr}
    {e : Expr} (hp : isPureExpr e = true) (hnb : exprHasNoBufField e = true)
    (hVars : ∀ v, exprMentionsVar v e = true → (dimBounds v).isSome = false → okVar v)
    (hNot : ¬ exprUsesVarPred (fun v => (dimBounds v).isSome) e = true) :
    IntervalSafe okVar ⟨some e, some e⟩ := by
  have hSafe : ExprSafe okVar e := ⟨hp, hnb, fun v hv => by
    apply hVars v hv
    cases hd : (dimBounds v).isSome with
    | false => rfl
    | true => exact absurd (exprMentionsVar_imp_usesVarPred hd e hnb hv) hNot⟩
  exact ⟨fun _ h => by simp at h; subst h; exact hSafe,
         fun _ h => by simp at h; subst h; exact hSafe⟩

theorem rawBoundsOfExpr_safe {okVar : Var → Prop} {dimBounds : Var → Option IntervalExpr}
    (hDim : ∀ v iv, dimBounds v = some iv → IntervalSafe okVar iv) :
    ∀ (e : Expr), isPureExpr e = true → exprHasNoBufField e = true →
      (∀ v, exprMentionsVar v e = true → (dimBounds v).isSome = false → okVar v) →
      IntervalSafe okVar (rawBoundsOfExpr dimBounds e)
  | .var sym, hp, hnb, hVars => by
    unfold rawBoundsOfExpr
    split
    · rename_i hNot; simp only [Bool.not_eq_true'] at hNot
      exact rawBoundsOfExpr_safe_noDim hp hnb hVars (by simp [hNot])
    · cases hdb : dimBounds sym with
      | some iv => simp only [hdb]; exact hDim sym iv hdb
      | none =>
        simp only [hdb]
        have hOk : okVar sym := hVars sym (by simp [exprMentionsVar]) (by simp [hdb])
        exact ⟨fun _ h => by simp at h; subst h; exact ⟨rfl, rfl, fun v hv => by simp [exprMentionsVar] at hv; subst hv; exact hOk⟩,
               fun _ h => by simp at h; subst h; exact ⟨rfl, rfl, fun v hv => by simp [exprMentionsVar] at hv; subst hv; exact hOk⟩⟩
  | .bufField _ _, _, hnb, _ => by simp [exprHasNoBufField] at hnb
  | .const k, _, _, _ => by
    unfold rawBoundsOfExpr
    split <;> exact ⟨fun _ h => by simp at h; subst h; exact exprSafe_const _ k,
                     fun _ h => by simp at h; subst h; exact exprSafe_const _ k⟩
  | .constBuf _, hp, hnb, hVars => by
    unfold rawBoundsOfExpr
    split
    · rename_i hNot; simp only [Bool.not_eq_true'] at hNot
      exact rawBoundsOfExpr_safe_noDim hp hnb hVars (by simp [hNot])
    · exact ⟨by simp [IntervalExpr.all], by simp [IntervalExpr.all]⟩
  | .letE lets body, hp, hnb, hVars => by
    unfold rawBoundsOfExpr
    split
    · rename_i hNot; simp only [Bool.not_eq_true'] at hNot
      exact rawBoundsOfExpr_safe_noDim hp hnb hVars (by simp [hNot])
    · exact ⟨by simp [IntervalExpr.all], by simp [IntervalExpr.all]⟩
  | .binOp op a b, hp, hnb, hVars => by
    unfold rawBoundsOfExpr
    split
    · rename_i hNot; simp only [Bool.not_eq_true'] at hNot
      exact rawBoundsOfExpr_safe_noDim hp hnb hVars (by simp [hNot])
    · simp only [isPureExpr, Bool.and_eq_true] at hp
      simp only [exprHasNoBufField, Bool.and_eq_true] at hnb
      have ha := rawBoundsOfExpr_safe hDim a hp.1 hnb.1 (fun v hv => hVars v (by simp [exprMentionsVar, hv]))
      have hb := rawBoundsOfExpr_safe hDim b hp.2 hnb.2 (fun v hv => hVars v (by simp [exprMentionsVar, hv]))
      cases op with
      | add =>
        constructor
        · intro e he; cases h1 : (rawBoundsOfExpr dimBounds a).min <;> cases h2 : (rawBoundsOfExpr dimBounds b).min <;> simp [h1, h2] at he
          subst he; exact exprSafe_binOp (op := .add) (ha.1 _ h1) (hb.1 _ h2)
        · intro e he; cases h1 : (rawBoundsOfExpr dimBounds a).max <;> cases h2 : (rawBoundsOfExpr dimBounds b).max <;> simp [h1, h2] at he
          subst he; exact exprSafe_binOp (op := .add) (ha.2 _ h1) (hb.2 _ h2)
      | sub =>
        constructor
        · intro e he; cases h1 : (rawBoundsOfExpr dimBounds a).min <;> cases h2 : (rawBoundsOfExpr dimBounds b).max <;> simp [h1, h2] at he
          subst he; exact exprSafe_binOp (op := .sub) (ha.1 _ h1) (hb.2 _ h2)
        · intro e he; cases h1 : (rawBoundsOfExpr dimBounds a).max <;> cases h2 : (rawBoundsOfExpr dimBounds b).min <;> simp [h1, h2] at he
          subst he; exact exprSafe_binOp (op := .sub) (ha.2 _ h1) (hb.1 _ h2)
      | min =>
        constructor
        · intro e he; cases h1 : (rawBoundsOfExpr dimBounds a).min <;> cases h2 : (rawBoundsOfExpr dimBounds b).min <;> simp [h1, h2] at he
          subst he; exact exprSafe_binOp (op := .min) (ha.1 _ h1) (hb.1 _ h2)
        · intro e he; cases h1 : (rawBoundsOfExpr dimBounds a).max <;> cases h2 : (rawBoundsOfExpr dimBounds b).max <;> simp [h1, h2] at he
          subst he; exact exprSafe_binOp (op := .min) (ha.2 _ h1) (hb.2 _ h2)
      | max =>
        constructor
        · intro e he; cases h1 : (rawBoundsOfExpr dimBounds a).min <;> cases h2 : (rawBoundsOfExpr dimBounds b).min <;> simp [h1, h2] at he
          subst he; exact exprSafe_binOp (op := .max) (ha.1 _ h1) (hb.1 _ h2)
        · intro e he; cases h1 : (rawBoundsOfExpr dimBounds a).max <;> cases h2 : (rawBoundsOfExpr dimBounds b).max <;> simp [h1, h2] at he
          subst he; exact exprSafe_binOp (op := .max) (ha.2 _ h1) (hb.2 _ h2)
      | mul =>
        cases h1 : (rawBoundsOfExpr dimBounds a).min with | none => simp only [h1]; exact ⟨by simp [IntervalExpr.all], by simp [IntervalExpr.all]⟩ | some a₁ =>
        cases h2 : (rawBoundsOfExpr dimBounds a).max with | none => simp only [h1, h2]; exact ⟨by simp [IntervalExpr.all], by simp [IntervalExpr.all]⟩ | some a₂ =>
        cases h3 : (rawBoundsOfExpr dimBounds b).min with | none => simp only [h1, h2, h3]; exact ⟨by simp [IntervalExpr.all], by simp [IntervalExpr.all]⟩ | some b₁ =>
        cases h4 : (rawBoundsOfExpr dimBounds b).max with | none => simp only [h1, h2, h3, h4]; exact ⟨by simp [IntervalExpr.all], by simp [IntervalExpr.all]⟩ | some b₂ =>
        simp only [h1, h2, h3, h4]
        have p1 := exprSafe_binOp (op := .mul) (ha.1 a₁ h1) (hb.1 b₁ h3)
        have p2 := exprSafe_binOp (op := .mul) (ha.1 a₁ h1) (hb.2 b₂ h4)
        have p3 := exprSafe_binOp (op := .mul) (ha.2 a₂ h2) (hb.1 b₁ h3)
        have p4 := exprSafe_binOp (op := .mul) (ha.2 a₂ h2) (hb.2 b₂ h4)
        exact ⟨fun _ he => by simp at he; subst he; exact exprSafe_binOp (op := .min) (exprSafe_binOp (op := .min) p1 p2) (exprSafe_binOp (op := .min) p3 p4),
               fun _ he => by simp at he; subst he; exact exprSafe_binOp (op := .max) (exprSafe_binOp (op := .max) p1 p2) (exprSafe_binOp (op := .max) p3 p4)⟩
      | div =>
        cases b with
        | const c =>
          by_cases hc : c > 0
          · simp only [hc, ↓reduceIte]
            constructor
            · intro e he; cases h1 : (rawBoundsOfExpr dimBounds a).min <;> simp [h1] at he
              subst he; exact exprSafe_binOp (op := .div) (ha.1 _ h1) (exprSafe_const _ c)
            · intro e he; cases h1 : (rawBoundsOfExpr dimBounds a).max <;> simp [h1] at he
              subst he; exact exprSafe_binOp (op := .div) (ha.2 _ h1) (exprSafe_const _ c)
          · simp only [hc, ↓reduceIte]
            exact ⟨by simp [IntervalExpr.all], by simp [IntervalExpr.all]⟩
        | _ => exact ⟨by simp [IntervalExpr.all], by simp [IntervalExpr.all]⟩
      | mod =>
        cases b with
        | const c =>
          by_cases hc : c > 0
          · simp only [hc, ↓reduceIte]
            exact ⟨fun _ he => by simp at he; subst he; exact exprSafe_const _ 0,
                   fun _ he => by simp at he; subst he; exact exprSafe_const _ (c - 1)⟩
          · simp only [hc, ↓reduceIte]
            exact ⟨by simp [IntervalExpr.all], by simp [IntervalExpr.all]⟩
        | _ => exact ⟨by simp [IntervalExpr.all], by simp [IntervalExpr.all]⟩
      | eq | ne | lt | le | and | or =>
        exact ⟨by simp [IntervalExpr.all], by simp [IntervalExpr.all]⟩
  | .not a, hp, hnb, hVars => by
    unfold rawBoundsOfExpr
    split
    · rename_i hNot; simp only [Bool.not_eq_true'] at hNot
      exact rawBoundsOfExpr_safe_noDim hp hnb hVars (by simp [hNot])
    · exact ⟨by simp [IntervalExpr.all], by simp [IntervalExpr.all]⟩
  | .select c t f, hp, hnb, hVars => by
    unfold rawBoundsOfExpr
    split
    · rename_i hNot; simp only [Bool.not_eq_true'] at hNot
      exact rawBoundsOfExpr_safe_noDim hp hnb hVars (by simp [hNot])
    · simp only [isPureExpr, Bool.and_eq_true] at hp
      simp only [exprHasNoBufField, Bool.and_eq_true] at hnb
      have ht := rawBoundsOfExpr_safe hDim t hp.1.2 hnb.1.2 (fun v hv => hVars v (by simp [exprMentionsVar, hv]))
      have hf := rawBoundsOfExpr_safe hDim f hp.2 hnb.2 (fun v hv => hVars v (by simp [exprMentionsVar, hv]))
      exact intervalSafe_union ht hf
  | .intrinsic fn args, hp, hnb, hVars => by
    unfold rawBoundsOfExpr
    split
    · rename_i hNot; simp only [Bool.not_eq_true'] at hNot
      exact rawBoundsOfExpr_safe_noDim hp hnb hVars (by simp [hNot])
    · cases fn with
      | abs =>
        cases args with
        | cons a? rest =>
          cases a? with
          | some a =>
            cases rest with
            | nil =>
              simp only [isPureExpr, isPureIntrinsic, isPureExprOptList, Bool.true_and, Bool.and_true] at hp
              simp only [exprHasNoBufField, exprHasNoBufFieldOptList, Bool.and_true] at hnb
              have ha := rawBoundsOfExpr_safe hDim a hp hnb
                (fun v hv => hVars v (by simp [exprMentionsVar, exprMentionsVarOptList, hv]))
              cases h1 : (rawBoundsOfExpr dimBounds a).min with
              | none => simp only [h1]; exact ⟨fun _ he => by simp at he; subst he; exact exprSafe_const _ 0, by simp⟩
              | some lo =>
                cases h2 : (rawBoundsOfExpr dimBounds a).max with
                | none => simp only [h1, h2]; exact ⟨fun _ he => by simp at he; subst he; exact exprSafe_const _ 0, by simp⟩
                | some hi =>
                  simp only [h1, h2]
                  exact ⟨fun _ he => by simp at he; subst he; exact exprSafe_const _ 0,
                         fun _ he => by simp at he; subst he; exact exprSafe_binOp (op := .max) (exprSafe_binOp (op := .sub) (exprSafe_const _ 0) (ha.1 lo h1)) (ha.2 hi h2)⟩
            | cons _ _ => exact ⟨by simp [IntervalExpr.all], by simp [IntervalExpr.all]⟩
          | none => exact ⟨by simp [IntervalExpr.all], by simp [IntervalExpr.all]⟩
        | nil => exact ⟨by simp [IntervalExpr.all], by simp [IntervalExpr.all]⟩
      | _ => exact ⟨by simp [IntervalExpr.all], by simp [IntervalExpr.all]⟩
  | .call _ _, hp, hnb, hVars => by
    unfold rawBoundsOfExpr
    split
    · rename_i hNot; simp only [Bool.not_eq_true'] at hNot
      exact rawBoundsOfExpr_safe_noDim hp hnb hVars (by simp [hNot])
    · exact ⟨by simp [IntervalExpr.all], by simp [IntervalExpr.all]⟩
termination_by e => sizeOf e

theorem updateDimEnv_safe {okVar : Var → Prop} {env : List (Var × IntervalExpr)}
    (henv : ∀ p ∈ env, IntervalSafe okVar p.2) {dv : Var} {iv : IntervalExpr}
    (hiv : IntervalSafe okVar iv) :
    ∀ p ∈ updateDimEnv env dv iv, IntervalSafe okVar p.2 := by
  induction env with
  | nil =>
    intro p hp; simp only [updateDimEnv, List.mem_singleton] at hp; subst hp; exact hiv
  | cons hd rest ih =>
    rcases hd with ⟨k, prev⟩
    intro p hp
    simp only [updateDimEnv] at hp
    by_cases hkd : (k == dv) = true
    · simp only [hkd, ↓reduceIte, List.mem_cons] at hp
      rcases hp with rfl | hmem
      · exact intervalSafe_emptyAwareIntervalUnion (henv (k, prev) List.mem_cons_self) hiv
      · exact henv p (List.mem_cons_of_mem _ hmem)
    · simp only [hkd, Bool.false_eq_true, ↓reduceIte, List.mem_cons] at hp
      rcases hp with rfl | hmem
      · exact henv (k, prev) List.mem_cons_self
      · exact ih (fun q hq => henv q (List.mem_cons_of_mem _ hq)) p hmem

theorem intervalEmptyGuard_safe {okVar : Var → Prop} {dimEnv : List (Var × IntervalExpr)}
    (hDim : ∀ p ∈ dimEnv, IntervalSafe okVar p.2) (iv : IntervalExpr) :
    ∀ cond, intervalEmptyGuard dimEnv iv = some cond → ExprSafe okVar cond := by
  unfold intervalEmptyGuard
  have hAllSafe : ∀ e ∈ (dimEnv.filterMap fun (v, div) =>
      if ((iv.min.map (exprUsesVarPred (· == v))).getD false ||
          (iv.max.map (exprUsesVarPred (· == v))).getD false)
      then intervalIsEmptyExpr div else none), ExprSafe okVar e := by
    intro e he
    simp only [List.mem_filterMap] at he
    rcases he with ⟨⟨v, div⟩, hmem, hfm⟩
    split at hfm
    · cases hlo : div.min with
      | none => simp [intervalIsEmptyExpr, hlo] at hfm
      | some lo =>
        cases hhi : div.max with
        | none => simp [intervalIsEmptyExpr, hlo, hhi] at hfm
        | some hi =>
          simp only [intervalIsEmptyExpr, hlo, hhi, Option.some.injEq] at hfm
          subst hfm
          have hs := hDim (v, div) hmem
          exact exprSafe_binOp (op := .lt) (hs.2 hi hhi) (hs.1 lo hlo)
    · simp at hfm
  intro cond hcond
  change (match (dimEnv.filterMap fun (v, div) =>
      if ((iv.min.map (exprUsesVarPred (· == v))).getD false ||
          (iv.max.map (exprUsesVarPred (· == v))).getD false)
      then intervalIsEmptyExpr div else none) with
    | [] => none | c :: cs => some (cs.foldl Expr.or c)) = some cond at hcond
  cases hxs : (dimEnv.filterMap fun (v, div) =>
      if ((iv.min.map (exprUsesVarPred (· == v))).getD false ||
          (iv.max.map (exprUsesVarPred (· == v))).getD false)
      then intervalIsEmptyExpr div else none) with
  | nil => rw [hxs] at hcond; simp at hcond
  | cons c cs =>
    rw [hxs] at hcond; simp only [Option.some.injEq] at hcond; subst hcond
    have hfold : ∀ (l : List Expr) (acc : Expr),
        ExprSafe okVar acc → (∀ e ∈ l, ExprSafe okVar e) →
        ExprSafe okVar (l.foldl Expr.or acc) := by
      intro l
      induction l with
      | nil => intro acc ha _; exact ha
      | cons x xs ih =>
        intro acc ha hxs'
        exact ih (Expr.or acc x) (exprSafe_binOp (op := .or) ha (hxs' x List.mem_cons_self))
          (fun e he => hxs' e (List.mem_cons_of_mem _ he))
    exact hfold cs c (hAllSafe c (by rw [hxs]; exact List.mem_cons_self))
      (fun e he => hAllSafe e (by rw [hxs]; exact List.mem_cons_of_mem _ he))

theorem boxUnion_safe {okVar : Var → Prop} {a b : BoxExpr}
    (ha : BoxSafe okVar a) (hb : BoxSafe okVar b) :
    BoxSafe okVar (boxUnion a b) := by
  intro iv hiv
  simp only [boxUnion, List.mem_map, List.mem_range] at hiv
  rcases hiv with ⟨d, _, rfl⟩
  cases h1 : a[d]? <;> cases h2 : b[d]?
  · exact ⟨by simp [IntervalExpr.all], by simp [IntervalExpr.all]⟩
  · exact hb _ (List.mem_of_getElem? h2)
  · exact ha _ (List.mem_of_getElem? h1)
  · exact intervalSafe_emptyAwareIntervalUnion (ha _ (List.mem_of_getElem? h1)) (hb _ (List.mem_of_getElem? h2))

theorem boxIntersect_safe {okVar : Var → Prop} {a b : BoxExpr}
    (ha : BoxSafe okVar a) (hb : BoxSafe okVar b) :
    BoxSafe okVar (boxIntersect a b) := by
  intro iv hiv
  simp only [boxIntersect, List.mem_map, List.mem_range] at hiv
  rcases hiv with ⟨d, _, rfl⟩
  cases h1 : a[d]? <;> cases h2 : b[d]?
  · exact ⟨by simp [IntervalExpr.all], by simp [IntervalExpr.all]⟩
  · exact hb _ (List.mem_of_getElem? h2)
  · exact ha _ (List.mem_of_getElem? h1)
  · exact intervalSafe_intersect (ha _ (List.mem_of_getElem? h1)) (hb _ (List.mem_of_getElem? h2))

/-! ### Evaluation of Symbolic Union, Intersection, and Empty Guard (using `evalPureInterval_iff`) -/

theorem evalPureInterval_union {fnEnv : PureExprEnv} {ρ : Env} {a b : IntervalExpr}
    {va vb : Option Int × Option Int}
    (hbP : IntervalSafe (fun _ => True) b)
    (ha : evalPureInterval fnEnv ρ a = .ok va) (hb : evalPureInterval fnEnv ρ b = .ok vb) :
    evalPureInterval fnEnv ρ (IntervalExpr.union a b) = .ok (optIntervalUnion va vb) := by
  rcases a with ⟨la?, ha?⟩; rcases b with ⟨lb?, hb?⟩
  rcases va with ⟨vla?, vha?⟩; rcases vb with ⟨vlb?, vhb?⟩
  rw [evalPureInterval_iff] at ha hb ⊢
  refine ⟨?_, ?_⟩
  · cases la? <;> cases lb? <;> cases vla? <;> cases vlb? <;>
      simp only [IntervalExpr.union, optIntervalUnion, OptEndpointEval] at ha hb ⊢ <;>
      (first | exact absurd ha.1 id | exact absurd hb.1 id
             | simpa [Expr.min, evalIntBinOp] using evalPureInt_binOp (op := .min) (hbP.1 _ rfl).1 ha.1 hb.1)
  · cases ha? <;> cases hb? <;> cases vha? <;> cases vhb? <;>
      simp only [IntervalExpr.union, optIntervalUnion, OptEndpointEval] at ha hb ⊢ <;>
      (first | exact absurd ha.2 id | exact absurd hb.2 id
             | simpa [Expr.max, evalIntBinOp] using evalPureInt_binOp (op := .max) (hbP.2 _ rfl).1 ha.2 hb.2)

theorem evalPureInterval_intersect {fnEnv : PureExprEnv} {ρ : Env} {a b : IntervalExpr}
    {va vb : Option Int × Option Int}
    (hbP : IntervalSafe (fun _ => True) b)
    (ha : evalPureInterval fnEnv ρ a = .ok va) (hb : evalPureInterval fnEnv ρ b = .ok vb) :
    evalPureInterval fnEnv ρ (IntervalExpr.intersect a b) = .ok (optIntervalIntersect va vb) := by
  rcases a with ⟨la?, ha?⟩; rcases b with ⟨lb?, hb?⟩
  rcases va with ⟨vla?, vha?⟩; rcases vb with ⟨vlb?, vhb?⟩
  rw [evalPureInterval_iff] at ha hb ⊢
  refine ⟨?_, ?_⟩
  · cases la? <;> cases lb? <;> cases vla? <;> cases vlb? <;>
      simp only [IntervalExpr.intersect, optIntervalIntersect, OptEndpointEval] at ha hb ⊢ <;>
      (first | exact absurd ha.1 id | exact absurd hb.1 id | exact ha.1 | exact hb.1
             | simpa [Expr.max, evalIntBinOp] using evalPureInt_binOp (op := .max) (hbP.1 _ rfl).1 ha.1 hb.1)
  · cases ha? <;> cases hb? <;> cases vha? <;> cases vhb? <;>
      simp only [IntervalExpr.intersect, optIntervalIntersect, OptEndpointEval] at ha hb ⊢ <;>
      (first | exact absurd ha.2 id | exact absurd hb.2 id | exact ha.2 | exact hb.2
             | simpa [Expr.min, evalIntBinOp] using evalPureInt_binOp (op := .min) (hbP.2 _ rfl).1 ha.2 hb.2)

theorem evalPureInterval_emptyAwareIntervalUnion {fnEnv : PureExprEnv} {ρ : Env} {a b : IntervalExpr}
    {va vb : Option Int × Option Int}
    (haP : IntervalSafe (fun _ => True) a) (hbP : IntervalSafe (fun _ => True) b)
    (ha : evalPureInterval fnEnv ρ a = .ok va) (hb : evalPureInterval fnEnv ρ b = .ok vb) :
    evalPureInterval fnEnv ρ (emptyAwareIntervalUnion a b) = .ok (optIntervalEmptyAwareUnion va vb) := by
  rcases a with ⟨la?, ha?⟩; rcases b with ⟨lb?, hb?⟩
  rcases va with ⟨vla?, vha?⟩; rcases vb with ⟨vlb?, vhb?⟩
  have ha' := (evalPureInterval_iff fnEnv ρ ⟨la?, ha?⟩ vla? vha?).mp ha
  have hb' := (evalPureInterval_iff fnEnv ρ ⟨lb?, hb?⟩ vlb? vhb?).mp hb
  cases la? <;> cases ha? <;> cases lb? <;> cases hb? <;>
  cases vla? <;> cases vha? <;> cases vlb? <;> cases vhb? <;>
    simp only at ha' hb'
  all_goals first
    | exact absurd ha'.1 id
    | exact absurd ha'.2 id
    | exact absurd hb'.1 id
    | exact absurd hb'.2 id
    | exact evalPureInterval_union hbP ha hb
    | (rename_i la haE lb hbE nla nha nlb nhb
       have hpa1 := (haP.1 la rfl).1; have hpa2 := (haP.2 haE rfl).1
       have hpb1 := (hbP.1 lb rfl).1; have hpb2 := (hbP.2 hbE rfl).1
       have haEmpty : evalPureInt fnEnv ρ (Expr.lt haE la) = .ok (ofBool (decide (nha < nla))) :=
         evalPureInt_binOp (op := .lt) hpa1 ha'.2 ha'.1
       have hbEmpty : evalPureInt fnEnv ρ (Expr.lt hbE lb) = .ok (ofBool (decide (nhb < nlb))) :=
         evalPureInt_binOp (op := .lt) hpb1 hb'.2 hb'.1
       have hmin : evalPureInt fnEnv ρ (Expr.min la lb) = .ok (min nla nlb) :=
         evalPureInt_binOp (op := .min) hpb1 ha'.1 hb'.1
       have hmax : evalPureInt fnEnv ρ (Expr.max haE hbE) = .ok (max nha nhb) :=
         evalPureInt_binOp (op := .max) hpb2 ha'.2 hb'.2
       have hLoSel : evalPureInt fnEnv ρ
           (.select (Expr.lt haE la) lb (.select (Expr.lt hbE lb) la (Expr.min la lb))) =
           .ok (if nha < nla then nlb else if nhb < nlb then nla else min nla nlb) := by
         rw [evalPureInt_select hpb1 (by simp [isPureExpr, Expr.lt, Expr.min, hpa1, hpb1, hpb2]) haEmpty]
         rw [evalPureInt_select hpa1 (by simp [isPureExpr, Expr.min, hpa1, hpb1]) hbEmpty]
         by_cases h1 : nha < nla
         · simp [h1, ofBool, hb'.1]
         · by_cases h2 : nhb < nlb
           · simp [h1, h2, ofBool, ha'.1]
           · simp [h1, h2, ofBool, hmin]
       have hHiSel : evalPureInt fnEnv ρ
           (.select (Expr.lt haE la) hbE (.select (Expr.lt hbE lb) haE (Expr.max haE hbE))) =
           .ok (if nha < nla then nhb else if nhb < nlb then nha else max nha nhb) := by
         rw [evalPureInt_select hpb2 (by simp [isPureExpr, Expr.lt, Expr.max, hpa2, hpb1, hpb2]) haEmpty]
         rw [evalPureInt_select hpa2 (by simp [isPureExpr, Expr.max, hpa2, hpb2]) hbEmpty]
         by_cases h1 : nha < nla
         · simp [h1, ofBool, hb'.2]
         · by_cases h2 : nhb < nlb
           · simp [h1, h2, ofBool, ha'.2]
           · simp [h1, h2, ofBool, hmax]
       unfold emptyAwareIntervalUnion optIntervalEmptyAwareUnion
       by_cases h1 : nha < nla
       · simp only [h1, ↓reduceIte] at hLoSel hHiSel ⊢
         rw [evalPureInterval_iff]; exact ⟨hLoSel, hHiSel⟩
       · by_cases h2 : nhb < nlb
         · simp only [h1, h2, ↓reduceIte] at hLoSel hHiSel ⊢
           rw [evalPureInterval_iff]; exact ⟨hLoSel, hHiSel⟩
         · simp only [h1, h2, ↓reduceIte] at hLoSel hHiSel ⊢
           rw [evalPureInterval_iff]; exact ⟨hLoSel, hHiSel⟩)

/-! ### `dimEnv` Lookup & Deduplication Lemmas -/

theorem dimEnvLookup_updateDimEnv_same {env : List (Var × IntervalExpr)}
    (hnodup : (env.map Prod.fst).Nodup) (dv : Var) (iv : IntervalExpr) :
    dimEnvLookup (updateDimEnv env dv iv) dv =
      match dimEnvLookup env dv with
      | some prev => some (emptyAwareIntervalUnion prev iv)
      | none => some iv := by
  induction env with
  | nil => simp [updateDimEnv, dimEnvLookup]
  | cons hd rest ih =>
    rcases hd with ⟨k, prev⟩
    simp only [List.map_cons, List.nodup_cons] at hnodup
    unfold updateDimEnv dimEnvLookup
    by_cases hkd : (k == dv) = true
    · simp [hkd]
    · have hne : (k == dv) = false := by cases h0 : (k == dv) <;> simp_all
      simp only [hne, Bool.false_eq_true, ↓reduceIte, List.find?_cons]
      exact ih hnodup.2

theorem dimEnvLookup_updateDimEnv_ne {env : List (Var × IntervalExpr)}
    {dv v : Var} (hne : v ≠ dv) (iv : IntervalExpr) :
    dimEnvLookup (updateDimEnv env dv iv) v = dimEnvLookup env v := by
  induction env with
  | nil =>
    have hnd : (dv == v) = false := by simp [Ne.symm hne]
    simp [updateDimEnv, dimEnvLookup, hnd]
  | cons hd rest ih =>
    rcases hd with ⟨k, prev⟩
    unfold updateDimEnv dimEnvLookup
    by_cases hkd : (k == dv) = true
    · have hkdv : k = dv := beq_iff_eq.mp hkd
      subst hkdv
      have hkv : (k == v) = false := by simp [Ne.symm hne]
      simp [hkv]
    · have hkdF : (k == dv) = false := by cases h0 : (k == dv) <;> simp_all
      by_cases hkv : (k == v) = true
      · simp [hkdF, hkv]
      · have hkvF : (k == v) = false := by cases h0 : (k == v) <;> simp_all
        simp only [hkdF, Bool.false_eq_true, ↓reduceIte, List.find?_cons, hkvF]
        exact ih

theorem updateDimEnv_nodup {env : List (Var × IntervalExpr)}
    (hnodup : (env.map Prod.fst).Nodup) (dv : Var) (iv : IntervalExpr) :
    ((updateDimEnv env dv iv).map Prod.fst).Nodup := by
  induction env with
  | nil => simp [updateDimEnv]
  | cons hd rest ih =>
    rcases hd with ⟨k, prev⟩
    simp only [List.map_cons, List.nodup_cons] at hnodup
    unfold updateDimEnv
    by_cases hkd : (k == dv) = true
    · simp [hkd, hnodup.1, hnodup.2]
    · have hkdF : (k == dv) = false := by cases h0 : (k == dv) <;> simp_all
      simp only [hkdF, Bool.false_eq_true, ↓reduceIte, List.map_cons, List.nodup_cons]
      refine ⟨?_, ih hnodup.2⟩
      intro hmem
      have hsub : ∀ x ∈ (updateDimEnv rest dv iv).map Prod.fst, x = dv ∨ x ∈ rest.map Prod.fst := by
        clear hnodup hkd hmem ih
        induction rest with
        | nil => intro x hx; simp [updateDimEnv] at hx; exact Or.inl hx
        | cons q qs ihq =>
          intro x hx
          rcases q with ⟨qk, qv⟩
          unfold updateDimEnv at hx
          split at hx
          · simp only [List.map_cons, List.mem_cons] at hx ⊢
            rcases hx with rfl | hr
            · exact Or.inr (Or.inl rfl)
            · exact Or.inr (Or.inr hr)
          · simp only [List.map_cons, List.mem_cons] at hx ⊢
            rcases hx with rfl | hrest
            · exact Or.inr (Or.inl rfl)
            · exact (ihq x hrest).imp id Or.inr
      rcases hsub k hmem with rfl | hkr
      · simp at hkd
      · exact hnodup.1 hkr

theorem mem_dimEnv_iff_lookup {env : List (Var × IntervalExpr)}
    (hnodup : (env.map Prod.fst).Nodup) {v : Var} {iv : IntervalExpr} :
    (v, iv) ∈ env ↔ dimEnvLookup env v = some iv := by
  induction env with
  | nil => simp [dimEnvLookup]
  | cons hd rest ih =>
    rcases hd with ⟨k, kv⟩
    simp only [List.map_cons, List.nodup_cons] at hnodup
    unfold dimEnvLookup
    by_cases hkv : k = v
    · subst hkv
      simp only [beq_self_eq_true, List.find?_cons_of_pos, Option.map_some, Option.some.injEq,
        List.mem_cons, Prod.mk.injEq, true_and]
      constructor
      · rintro (rfl | hmem)
        · rfl
        · exfalso; exact hnodup.1 (List.mem_map.mpr ⟨(k, iv), hmem, rfl⟩)
      · intro h; exact Or.inl h.symm
    · have hne : (k == v) = false := by simp [hkv]
      simp only [List.find?_cons, hne, List.mem_cons, Prod.mk.injEq,
        Ne.symm hkv, false_and, false_or]
      exact ih hnodup.2

/-! ### Evaluation of `intervalEmptyGuard` -/

theorem evalPureInt_foldl_or {fnEnv : PureExprEnv} {ρ : Env} :
    ∀ (es : List Expr) (acc : Expr) (accV : Int),
      (∀ e ∈ es, isPureExpr e = true ∧ ∃ v, evalPureInt fnEnv ρ e = .ok v) →
      evalPureInt fnEnv ρ acc = .ok accV →
      ∃ res, evalPureInt fnEnv ρ (es.foldl Expr.or acc) = .ok res ∧
        (toBool res = true ↔ toBool accV = true ∨ ∃ e ∈ es, ∃ v, evalPureInt fnEnv ρ e = .ok v ∧ toBool v = true)
  | [], acc, accV, _, hacc =>
    ⟨accV, hacc, by simp⟩
  | e :: rest, acc, accV, hes, hacc => by
    obtain ⟨hpe, ve, hve⟩ := hes e List.mem_cons_self
    have hor : evalPureInt fnEnv ρ (Expr.or acc e) = .ok (ofBool (toBool accV || toBool ve)) :=
      evalPureInt_binOp (op := .or) hpe hacc hve
    obtain ⟨res, hres, hiff⟩ :=
      evalPureInt_foldl_or rest (Expr.or acc e) (ofBool (toBool accV || toBool ve))
        (fun x hx => hes x (List.mem_cons_of_mem _ hx)) hor
    refine ⟨res, hres, ?_⟩
    rw [hiff, toBool_ofBool, Bool.or_eq_true]
    constructor
    · rintro ((hA | hE) | ⟨x, hx, vx, hvx, htv⟩)
      · exact Or.inl hA
      · exact Or.inr ⟨e, List.mem_cons_self, ve, hve, hE⟩
      · exact Or.inr ⟨x, List.mem_cons_of_mem _ hx, vx, hvx, htv⟩
    · rintro (hA | ⟨x, hx, vx, hvx, htv⟩)
      · exact Or.inl (Or.inl hA)
      · simp only [List.mem_cons] at hx
        rcases hx with rfl | hrest
        · rw [hve] at hvx; simp at hvx; subst hvx
          exact Or.inl (Or.inr htv)
        · exact Or.inr ⟨x, hrest, vx, hvx, htv⟩

theorem intervalEmptyGuard_eval {fnEnv : PureExprEnv} {ρ : Env}
    {dimEnv : List (Var × IntervalExpr)} {iv : IntervalExpr}
    (hDimSafe : ∀ p ∈ dimEnv, IntervalSafe (fun _ => True) p.2)
    (hDimEval : ∀ p ∈ dimEnv, ∃ lo hi, evalPureInterval fnEnv ρ p.2 = .ok (some lo, some hi)) :
    match intervalEmptyGuard dimEnv iv with
    | none =>
      ∀ v div, (v, div) ∈ dimEnv →
        ((iv.min.map (exprUsesVarPred (· == v))).getD false ||
         (iv.max.map (exprUsesVarPred (· == v))).getD false) = true →
        False
    | some cond =>
      ∃ res, evalPureInt fnEnv ρ cond = .ok res ∧
        (toBool res = true ↔
          ∃ v div lo hi, (v, div) ∈ dimEnv ∧
            ((iv.min.map (exprUsesVarPred (· == v))).getD false ||
             (iv.max.map (exprUsesVarPred (· == v))).getD false) = true ∧
            evalPureInterval fnEnv ρ div = .ok (some lo, some hi) ∧ hi < lo) := by
  have hBound : ∀ v div, (v, div) ∈ dimEnv → ∃ loE hiE lo hi, div = ⟨some loE, some hiE⟩ ∧
      evalPureInt fnEnv ρ loE = .ok lo ∧ evalPureInt fnEnv ρ hiE = .ok hi ∧
      evalPureInterval fnEnv ρ div = .ok (some lo, some hi) := by
    intro v div hp
    obtain ⟨lo, hi, hev⟩ := hDimEval (v, div) hp
    rcases div with ⟨lo?, hi?⟩
    have hiff := (evalPureInterval_iff fnEnv ρ ⟨lo?, hi?⟩ (some lo) (some hi)).mp hev
    cases lo? with | none => exact absurd hiff.1 id | some loE =>
    cases hi? with | none => exact absurd hiff.2 id | some hiE =>
    exact ⟨loE, hiE, lo, hi, rfl, hiff.1, hiff.2, hev⟩
  let usesVar (v : Var) : Bool :=
    (iv.min.map (exprUsesVarPred (· == v))).getD false ||
    (iv.max.map (exprUsesVarPred (· == v))).getD false
  let filtered := dimEnv.filterMap fun (v, div) => if usesVar v then intervalIsEmptyExpr div else none
  have hItem : ∀ e ∈ filtered,
      isPureExpr e = true ∧ ∃ val, evalPureInt fnEnv ρ e = .ok val ∧
        (toBool val = true ↔ ∃ v div lo hi, (v, div) ∈ dimEnv ∧ usesVar v = true ∧
          e = Expr.lt (div.max.getD (.const 0)) (div.min.getD (.const 0)) ∧
          evalPureInterval fnEnv ρ div = .ok (some lo, some hi) ∧ hi < lo) := by
    intro e he
    simp only [filtered, List.mem_filterMap] at he
    rcases he with ⟨⟨v, div⟩, hmem, hfm⟩
    split at hfm
    · rename_i huse
      obtain ⟨loE, hiE, lo, hi, hdivEq, hlo, hhi, hevDiv⟩ := hBound v div hmem
      simp only [hdivEq, intervalIsEmptyExpr, Option.some.injEq] at hfm
      subst hfm
      have hs := hDimSafe (v, div) hmem
      dsimp only at hs; rw [hdivEq] at hs
      refine ⟨by simp [isPureExpr, Expr.lt, (hs.1 loE rfl).1, (hs.2 hiE rfl).1],
        ofBool (decide (hi < lo)), evalPureInt_binOp (op := .lt) (hs.1 loE rfl).1 hhi hlo, ?_⟩
      rw [toBool_ofBool, decide_eq_true_eq]
      constructor
      · intro hlt
        exact ⟨v, div, lo, hi, hmem, huse, by simp [hdivEq], hevDiv, hlt⟩
      · rintro ⟨v', div', lo', hi', hmem', _, hltEq, hev', hlt'⟩
        obtain ⟨loE', hiE', lo'', hi'', hdivEq', hlo', hhi', hevDiv'⟩ := hBound v' div' hmem'
        rw [hevDiv'] at hev'; simp at hev'; rcases hev' with ⟨rfl, rfl⟩
        simp only [hdivEq', Option.getD_some, Expr.lt, Expr.binOp.injEq, true_and] at hltEq
        rcases hltEq with ⟨rfl, rfl⟩
        rw [hlo] at hlo'; rw [hhi] at hhi'; simp at hlo' hhi'
        omega
    · simp at hfm
  unfold intervalEmptyGuard
  change match (match filtered with | [] => none | c :: cs => some (cs.foldl Expr.or c)) with
    | none => _ | some cond => _
  cases hfmList : filtered with
  | nil =>
    intro v div hmem huse
    obtain ⟨loE, hiE, _, _, hdivEq, _, _, _⟩ := hBound v div hmem
    have hIn : Expr.lt hiE loE ∈ filtered := by
      refine List.mem_filterMap.mpr ⟨(v, div), hmem, ?_⟩
      simp [usesVar, huse, hdivEq, intervalIsEmptyExpr]
    rw [hfmList] at hIn; simp at hIn
  | cons c cs =>
    obtain ⟨_, vc, hvc, hvcIff⟩ := hItem c (by rw [hfmList]; exact List.mem_cons_self)
    have hcs : ∀ e ∈ cs, isPureExpr e = true ∧ ∃ val, evalPureInt fnEnv ρ e = .ok val := by
      intro e he
      obtain ⟨hp, val, hval, _⟩ := hItem e (by rw [hfmList]; exact List.mem_cons_of_mem _ he)
      exact ⟨hp, val, hval⟩
    obtain ⟨res, hres, hfoldIff⟩ := evalPureInt_foldl_or cs c vc hcs hvc
    refine ⟨res, hres, ?_⟩
    rw [hfoldIff]
    constructor
    · rintro (hcT | ⟨e, he, ve, hve, hveT⟩)
      · obtain ⟨v, div, lo, hi, hmem, huse, _, hev, hlt⟩ := hvcIff.mp hcT
        exact ⟨v, div, lo, hi, hmem, huse, hev, hlt⟩
      · obtain ⟨_, ve', hve', hiff'⟩ := hItem e (by rw [hfmList]; exact List.mem_cons_of_mem _ he)
        rw [hve'] at hve; simp at hve; subst hve
        obtain ⟨v, div, lo, hi, hmem, huse, _, hev, hlt⟩ := hiff'.mp hveT
        exact ⟨v, div, lo, hi, hmem, huse, hev, hlt⟩
    · rintro ⟨v, div, lo, hi, hmem, huse, hev, hlt⟩
      obtain ⟨loE, hiE, lo', hi', hdivEq, hlo, hhi, hev'⟩ := hBound v div hmem
      rw [hev'] at hev; simp only [Except.ok.injEq, Prod.mk.injEq, Option.some.injEq] at hev
      rcases hev with ⟨hloEq, hhiEq⟩; subst hloEq; subst hhiEq
      have hIn : Expr.lt hiE loE ∈ c :: cs := by
        rw [← hfmList]
        refine List.mem_filterMap.mpr ⟨(v, div), hmem, ?_⟩
        simp [usesVar, huse, hdivEq, intervalIsEmptyExpr]
      simp only [List.mem_cons] at hIn
      rcases hIn with hEqC | hInCs
      · left
        exact hvcIff.mpr ⟨v, div, lo', hi', hmem, huse, by simp [hdivEq, hEqC], hev', hlt⟩
      · right
        have hs := hDimSafe (v, div) hmem; dsimp only at hs; rw [hdivEq] at hs
        refine ⟨Expr.lt hiE loE, hInCs, ofBool (decide (hi' < lo')),
          evalPureInt_binOp (op := .lt) (hs.1 loE rfl).1 hhi hlo, ?_⟩
        rw [toBool_ofBool, decide_eq_true_eq]; exact hlt

/-! ### Soundness of `rawBoundsOfExpr` -/

private theorem rawBoundsOfExpr_sound_noDim {fnEnv : PureExprEnv} {ρ ρ' : Env}
    {dimBounds : Var → Option IntervalExpr}
    (hAgree : ∀ v, dimBounds v = none → ρ' v = ρ v)
    {e : Expr} {x : Int} (hnb : exprHasNoBufField e = true)
    (hx : evalPureInt fnEnv ρ' e = .ok x)
    (hNot : ¬ exprUsesVarPred (fun v => (dimBounds v).isSome) e = true) :
    (∀ loE lo, (IntervalExpr.mk (some e) (some e)).min = some loE → evalPureInt fnEnv ρ loE = .ok lo → lo ≤ x) ∧
    (∀ hiE hi, (IntervalExpr.mk (some e) (some e)).max = some hiE → evalPureInt fnEnv ρ hiE = .ok hi → x ≤ hi) := by
  have hEq : evalPureInt fnEnv ρ' e = evalPureInt fnEnv ρ e := by
    apply evalPureInt_agreeOn
    intro v hv; apply hAgree v
    cases hdb : dimBounds v with
    | none => rfl
    | some _ =>
      exact absurd (exprMentionsVar_imp_usesVarPred (p := fun w => (dimBounds w).isSome) (by simp [hdb]) e hnb hv) hNot
  rw [hEq] at hx
  exact ⟨fun _ _ h hev => by simp at h; subst h; rw [hx] at hev; simp at hev; omega,
         fun _ _ h hev => by simp at h; subst h; rw [hx] at hev; simp at hev; omega⟩

/-- **Soundness of `rawBoundsOfExpr`** (endpoint-wise). -/
theorem rawBoundsOfExpr_sound {fnEnv : PureExprEnv} {ρ ρ' : Env}
    {dimBounds : Var → Option IntervalExpr}
    (hDimSafe : ∀ v iv, dimBounds v = some iv → IntervalSafe (fun _ => True) iv)
    (hDimBound : ∀ v iv, dimBounds v = some iv →
      ∃ oi xv, evalPureInterval fnEnv ρ iv = .ok oi ∧ ρ' v = some (.int xv) ∧
        OptIntervalContains oi xv)
    (hAgree : ∀ v, dimBounds v = none → ρ' v = ρ v) :
    ∀ (e : Expr) {x : Int},
      isPureExpr e = true →
      exprHasNoBufField e = true →
      evalPureInt fnEnv ρ' e = .ok x →
      (∀ loE lo, (rawBoundsOfExpr dimBounds e).min = some loE →
        evalPureInt fnEnv ρ loE = .ok lo → lo ≤ x) ∧
      (∀ hiE hi, (rawBoundsOfExpr dimBounds e).max = some hiE →
        evalPureInt fnEnv ρ hiE = .ok hi → x ≤ hi)
  | .var sym, x, _, hnb, hx => by
    unfold rawBoundsOfExpr
    split
    · rename_i hNot; simp only [Bool.not_eq_true'] at hNot
      exact rawBoundsOfExpr_sound_noDim hAgree hnb hx (by simp [hNot])
    · cases hdb : dimBounds sym with
      | none =>
        simp only [hdb]
        have hEq : evalPureInt fnEnv ρ' (.var sym) = evalPureInt fnEnv ρ (.var sym) := by
          apply evalPureInt_agreeOn
          intro v hv; simp only [exprMentionsVar, beq_iff_eq] at hv; subst hv; exact hAgree v hdb
        rw [hEq] at hx
        exact ⟨fun _ _ h hev => by simp at h; subst h; rw [hx] at hev; simp at hev; omega,
               fun _ _ h hev => by simp at h; subst h; rw [hx] at hev; simp at hev; omega⟩
      | some iv =>
        simp only [hdb]
        obtain ⟨oi, xv, hoi, hρ', hcont⟩ := hDimBound sym iv hdb
        have hxv : x = xv := by
          simp [evalPureInt, evalPureExpr, evalExpr, hρ', Except.map, bind, Except.bind] at hx; exact hx.symm
        subst hxv
        rcases oi with ⟨oi1, oi2⟩
        have hiff := (evalPureInterval_iff fnEnv ρ iv oi1 oi2).mp hoi
        constructor
        · intro loE lo hmin hlo
          rw [hmin] at hiff
          cases oi1 with
          | none => exact absurd hiff.1 id
          | some nlo =>
            dsimp only [OptEndpointEval] at hiff
            rw [hlo] at hiff; simp only [Except.ok.injEq] at hiff
            rw [hiff.1]; exact hcont.1 nlo rfl
        · intro hiE hi hmax hhi
          rw [hmax] at hiff
          cases oi2 with
          | none => exact absurd hiff.2 id
          | some nhi =>
            dsimp only [OptEndpointEval] at hiff
            rw [hhi] at hiff; simp only [Except.ok.injEq] at hiff
            rw [hiff.2]; exact hcont.2 nhi rfl
  | .bufField _ _, _, _, hnb, _ => by simp [exprHasNoBufField] at hnb
  | .const k, x, _, _, hx => by
    rw [evalPureInt_const] at hx; simp at hx; subst hx
    unfold rawBoundsOfExpr
    split <;> exact ⟨fun _ _ h hev => by simp at h; subst h; rw [evalPureInt_const] at hev; simp at hev; omega,
                     fun _ _ h hev => by simp at h; subst h; rw [evalPureInt_const] at hev; simp at hev; omega⟩
  | .constBuf _, _, _, _, hx => by simp [evalPureInt, evalPureExpr, evalExpr, Except.map, bind, Except.bind] at hx
  | .letE lets body, x, _, hnb, hx => by
    unfold rawBoundsOfExpr
    split
    · rename_i hNot; simp only [Bool.not_eq_true'] at hNot
      exact rawBoundsOfExpr_sound_noDim hAgree hnb hx (by simp [hNot])
    · exact ⟨by simp [IntervalExpr.all], by simp [IntervalExpr.all]⟩
  | .binOp op a b, x, hp, hnb, hx => by
    unfold rawBoundsOfExpr
    split
    · rename_i hNot; simp only [Bool.not_eq_true'] at hNot
      exact rawBoundsOfExpr_sound_noDim hAgree hnb hx (by simp [hNot])
    · simp only [isPureExpr, Bool.and_eq_true] at hp
      simp only [exprHasNoBufField, Bool.and_eq_true] at hnb
      have haSafe := rawBoundsOfExpr_safe hDimSafe a hp.1 hnb.1 (fun _ _ _ => trivial)
      have hbSafe := rawBoundsOfExpr_safe hDimSafe b hp.2 hnb.2 (fun _ _ _ => trivial)
      cases op with
      | add =>
        obtain ⟨va, vb, hva, hvb, rfl⟩ := evalPureInt_binOp_inv (Or.inl rfl) hp.2 hx
        obtain ⟨haLo, haHi⟩ := rawBoundsOfExpr_sound hDimSafe hDimBound hAgree a hp.1 hnb.1 hva
        obtain ⟨hbLo, hbHi⟩ := rawBoundsOfExpr_sound hDimSafe hDimBound hAgree b hp.2 hnb.2 hvb
        constructor
        · intro loE lo hmin hlo
          cases h1 : (rawBoundsOfExpr dimBounds a).min <;> cases h2 : (rawBoundsOfExpr dimBounds b).min <;> simp [h1, h2] at hmin
          subst hmin
          obtain ⟨na, nb, hna, hnb', rfl⟩ := evalPureInt_binOp_inv (Or.inl rfl) (hbSafe.1 _ h2).1 hlo
          have := haLo _ na h1 hna; have := hbLo _ nb h2 hnb'; simp [evalIntBinOp]; omega
        · intro hiE hi hmax hhi
          cases h1 : (rawBoundsOfExpr dimBounds a).max <;> cases h2 : (rawBoundsOfExpr dimBounds b).max <;> simp [h1, h2] at hmax
          subst hmax
          obtain ⟨na, nb, hna, hnb', rfl⟩ := evalPureInt_binOp_inv (Or.inl rfl) (hbSafe.2 _ h2).1 hhi
          have := haHi _ na h1 hna; have := hbHi _ nb h2 hnb'; simp [evalIntBinOp]; omega
      | sub =>
        obtain ⟨va, vb, hva, hvb, rfl⟩ := evalPureInt_binOp_inv (Or.inr (Or.inl rfl)) hp.2 hx
        obtain ⟨haLo, haHi⟩ := rawBoundsOfExpr_sound hDimSafe hDimBound hAgree a hp.1 hnb.1 hva
        obtain ⟨hbLo, hbHi⟩ := rawBoundsOfExpr_sound hDimSafe hDimBound hAgree b hp.2 hnb.2 hvb
        constructor
        · intro loE lo hmin hlo
          cases h1 : (rawBoundsOfExpr dimBounds a).min <;> cases h2 : (rawBoundsOfExpr dimBounds b).max <;> simp [h1, h2] at hmin
          subst hmin
          obtain ⟨na, nb, hna, hnb', rfl⟩ := evalPureInt_binOp_inv (Or.inr (Or.inl rfl)) (hbSafe.2 _ h2).1 hlo
          have := haLo _ na h1 hna; have := hbHi _ nb h2 hnb'; simp [evalIntBinOp]; omega
        · intro hiE hi hmax hhi
          cases h1 : (rawBoundsOfExpr dimBounds a).max <;> cases h2 : (rawBoundsOfExpr dimBounds b).min <;> simp [h1, h2] at hmax
          subst hmax
          obtain ⟨na, nb, hna, hnb', rfl⟩ := evalPureInt_binOp_inv (Or.inr (Or.inl rfl)) (hbSafe.1 _ h2).1 hhi
          have := haHi _ na h1 hna; have := hbLo _ nb h2 hnb'; simp [evalIntBinOp]; omega
      | min =>
        obtain ⟨va, vb, hva, hvb, rfl⟩ := evalPureInt_binOp_inv (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl rfl)))))) hp.2 hx
        obtain ⟨haLo, haHi⟩ := rawBoundsOfExpr_sound hDimSafe hDimBound hAgree a hp.1 hnb.1 hva
        obtain ⟨hbLo, hbHi⟩ := rawBoundsOfExpr_sound hDimSafe hDimBound hAgree b hp.2 hnb.2 hvb
        constructor
        · intro loE lo hmin hlo
          cases h1 : (rawBoundsOfExpr dimBounds a).min <;> cases h2 : (rawBoundsOfExpr dimBounds b).min <;> simp [h1, h2] at hmin
          subst hmin
          obtain ⟨na, nb, hna, hnb', rfl⟩ :=
            evalPureInt_binOp_inv (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl rfl)))))) (hbSafe.1 _ h2).1 hlo
          have := haLo _ na h1 hna; have := hbLo _ nb h2 hnb'; simp [evalIntBinOp]; omega
        · intro hiE hi hmax hhi
          cases h1 : (rawBoundsOfExpr dimBounds a).max <;> cases h2 : (rawBoundsOfExpr dimBounds b).max <;> simp [h1, h2] at hmax
          subst hmax
          obtain ⟨na, nb, hna, hnb', rfl⟩ :=
            evalPureInt_binOp_inv (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl rfl)))))) (hbSafe.2 _ h2).1 hhi
          have := haHi _ na h1 hna; have := hbHi _ nb h2 hnb'; simp [evalIntBinOp]; omega
      | max =>
        obtain ⟨va, vb, hva, hvb, rfl⟩ := evalPureInt_binOp_inv (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr rfl)))))) hp.2 hx
        obtain ⟨haLo, haHi⟩ := rawBoundsOfExpr_sound hDimSafe hDimBound hAgree a hp.1 hnb.1 hva
        obtain ⟨hbLo, hbHi⟩ := rawBoundsOfExpr_sound hDimSafe hDimBound hAgree b hp.2 hnb.2 hvb
        constructor
        · intro loE lo hmin hlo
          cases h1 : (rawBoundsOfExpr dimBounds a).min <;> cases h2 : (rawBoundsOfExpr dimBounds b).min <;> simp [h1, h2] at hmin
          subst hmin
          obtain ⟨na, nb, hna, hnb', rfl⟩ :=
            evalPureInt_binOp_inv (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr rfl)))))) (hbSafe.1 _ h2).1 hlo
          have := haLo _ na h1 hna; have := hbLo _ nb h2 hnb'; simp [evalIntBinOp]; omega
        · intro hiE hi hmax hhi
          cases h1 : (rawBoundsOfExpr dimBounds a).max <;> cases h2 : (rawBoundsOfExpr dimBounds b).max <;> simp [h1, h2] at hmax
          subst hmax
          obtain ⟨na, nb, hna, hnb', rfl⟩ :=
            evalPureInt_binOp_inv (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr rfl)))))) (hbSafe.2 _ h2).1 hhi
          have := haHi _ na h1 hna; have := hbHi _ nb h2 hnb'; simp [evalIntBinOp]; omega
      | mul =>
        obtain ⟨va, vb, hva, hvb, rfl⟩ := evalPureInt_binOp_inv (Or.inr (Or.inr (Or.inl rfl))) hp.2 hx
        obtain ⟨haLo, haHi⟩ := rawBoundsOfExpr_sound hDimSafe hDimBound hAgree a hp.1 hnb.1 hva
        obtain ⟨hbLo, hbHi⟩ := rawBoundsOfExpr_sound hDimSafe hDimBound hAgree b hp.2 hnb.2 hvb
        cases h1 : (rawBoundsOfExpr dimBounds a).min with | none => simp only [h1]; exact ⟨by simp [IntervalExpr.all], by simp [IntervalExpr.all]⟩ | some a₁ =>
        cases h2 : (rawBoundsOfExpr dimBounds a).max with | none => simp only [h1, h2]; exact ⟨by simp [IntervalExpr.all], by simp [IntervalExpr.all]⟩ | some a₂ =>
        cases h3 : (rawBoundsOfExpr dimBounds b).min with | none => simp only [h1, h2, h3]; exact ⟨by simp [IntervalExpr.all], by simp [IntervalExpr.all]⟩ | some b₁ =>
        cases h4 : (rawBoundsOfExpr dimBounds b).max with | none => simp only [h1, h2, h3, h4]; exact ⟨by simp [IntervalExpr.all], by simp [IntervalExpr.all]⟩ | some b₂ =>
        simp only [h1, h2, h3, h4]
        have pa1 := (haSafe.1 a₁ h1).1; have pa2 := (haSafe.2 a₂ h2).1
        have pb1 := (hbSafe.1 b₁ h3).1; have pb2 := (hbSafe.2 b₂ h4).1
        constructor
        · intro loE lo hmin hlo
          simp only [Option.some.injEq] at hmin; subst hmin
          obtain ⟨m1, m2, hm1, hm2, rfl⟩ :=
            evalPureInt_binOp_inv (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl rfl))))))
              (by simp [isPureExpr, Expr.min, Expr.mul, pa2, pb1, pb2]) hlo
          obtain ⟨p1, p2, hp1, hp2, rfl⟩ :=
            evalPureInt_binOp_inv (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl rfl))))))
              (by simp [isPureExpr, Expr.mul, pa1, pb2]) hm1
          obtain ⟨p3, p4, hp3, hp4, rfl⟩ :=
            evalPureInt_binOp_inv (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl rfl))))))
              (by simp [isPureExpr, Expr.mul, pa2, pb2]) hm2
          obtain ⟨na1, nb1, hna1, hnb1, rfl⟩ := evalPureInt_binOp_inv (Or.inr (Or.inr (Or.inl rfl))) pb1 hp1
          obtain ⟨na1', nb2, hna1', hnb2, rfl⟩ := evalPureInt_binOp_inv (Or.inr (Or.inr (Or.inl rfl))) pb2 hp2
          obtain ⟨na2, nb1', hna2, hnb1', rfl⟩ := evalPureInt_binOp_inv (Or.inr (Or.inr (Or.inl rfl))) pb1 hp3
          obtain ⟨na2', nb2', hna2', hnb2', rfl⟩ := evalPureInt_binOp_inv (Or.inr (Or.inr (Or.inl rfl))) pb2 hp4
          rw [hna1] at hna1'; simp at hna1'; subst hna1'
          rw [hna2] at hna2'; simp at hna2'; subst hna2'
          rw [hnb1] at hnb1'; simp at hnb1'; subst hnb1'
          rw [hnb2] at hnb2'; simp at hnb2'; subst hnb2'
          have := mul_in_four_corners ⟨haLo a₁ na1 h1 hna1, haHi a₂ na2 h2 hna2⟩
            ⟨hbLo b₁ nb1 h3 hnb1, hbHi b₂ nb2 h4 hnb2⟩
          simpa [evalIntBinOp] using this.1
        · intro hiE hi hmax hhi
          simp only [Option.some.injEq] at hmax; subst hmax
          obtain ⟨m1, m2, hm1, hm2, rfl⟩ :=
            evalPureInt_binOp_inv (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr rfl))))))
              (by simp [isPureExpr, Expr.max, Expr.mul, pa2, pb1, pb2]) hhi
          obtain ⟨p1, p2, hp1, hp2, rfl⟩ :=
            evalPureInt_binOp_inv (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr rfl))))))
              (by simp [isPureExpr, Expr.mul, pa1, pb2]) hm1
          obtain ⟨p3, p4, hp3, hp4, rfl⟩ :=
            evalPureInt_binOp_inv (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr rfl))))))
              (by simp [isPureExpr, Expr.mul, pa2, pb2]) hm2
          obtain ⟨na1, nb1, hna1, hnb1, rfl⟩ := evalPureInt_binOp_inv (Or.inr (Or.inr (Or.inl rfl))) pb1 hp1
          obtain ⟨na1', nb2, hna1', hnb2, rfl⟩ := evalPureInt_binOp_inv (Or.inr (Or.inr (Or.inl rfl))) pb2 hp2
          obtain ⟨na2, nb1', hna2, hnb1', rfl⟩ := evalPureInt_binOp_inv (Or.inr (Or.inr (Or.inl rfl))) pb1 hp3
          obtain ⟨na2', nb2', hna2', hnb2', rfl⟩ := evalPureInt_binOp_inv (Or.inr (Or.inr (Or.inl rfl))) pb2 hp4
          rw [hna1] at hna1'; simp at hna1'; subst hna1'
          rw [hna2] at hna2'; simp at hna2'; subst hna2'
          rw [hnb1] at hnb1'; simp at hnb1'; subst hnb1'
          rw [hnb2] at hnb2'; simp at hnb2'; subst hnb2'
          have := mul_in_four_corners ⟨haLo a₁ na1 h1 hna1, haHi a₂ na2 h2 hna2⟩
            ⟨hbLo b₁ nb1 h3 hnb1, hbHi b₂ nb2 h4 hnb2⟩
          simpa [evalIntBinOp] using this.2
      | div =>
        cases b with
        | const c =>
          by_cases hc : c > 0
          · simp only [hc, ↓reduceIte]
            obtain ⟨va, vb, hva, hvb, rfl⟩ := evalPureInt_binOp_inv (Or.inr (Or.inr (Or.inr (Or.inl rfl)))) hp.2 hx
            rw [evalPureInt_const] at hvb; simp at hvb; subst hvb
            obtain ⟨haLo, haHi⟩ := rawBoundsOfExpr_sound hDimSafe hDimBound hAgree a hp.1 hnb.1 hva
            constructor
            · intro loE lo hmin hlo
              cases h1 : (rawBoundsOfExpr dimBounds a).min <;> simp [h1] at hmin
              subst hmin
              obtain ⟨na, nc, hna, hnc, rfl⟩ := evalPureInt_binOp_inv (Or.inr (Or.inr (Or.inr (Or.inl rfl)))) rfl hlo
              rw [evalPureInt_const] at hnc; simp at hnc; subst hnc
              simpa [evalIntBinOp] using slinkyDiv_mono (haLo _ na h1 hna) hc
            · intro hiE hi hmax hhi
              cases h1 : (rawBoundsOfExpr dimBounds a).max <;> simp [h1] at hmax
              subst hmax
              obtain ⟨na, nc, hna, hnc, rfl⟩ := evalPureInt_binOp_inv (Or.inr (Or.inr (Or.inr (Or.inl rfl)))) rfl hhi
              rw [evalPureInt_const] at hnc; simp at hnc; subst hnc
              simpa [evalIntBinOp] using slinkyDiv_mono (haHi _ na h1 hna) hc
          · simp only [hc, ↓reduceIte]
            exact ⟨by simp [IntervalExpr.all], by simp [IntervalExpr.all]⟩
        | _ => exact ⟨by simp [IntervalExpr.all], by simp [IntervalExpr.all]⟩
      | mod =>
        cases b with
        | const c =>
          by_cases hc : c > 0
          · simp only [hc, ↓reduceIte]
            obtain ⟨va, vb, _, hvb, rfl⟩ := evalPureInt_binOp_inv (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl rfl))))) hp.2 hx
            rw [evalPureInt_const] at hvb; simp at hvb; subst hvb
            have hnn := slinkyMod_nonneg va (show c ≠ 0 by omega)
            have hlt := slinkyMod_lt va hc
            exact ⟨fun _ _ h hev => by simp at h; subst h; rw [evalPureInt_const] at hev; simp at hev; simp [evalIntBinOp]; omega,
                   fun _ _ h hev => by simp at h; subst h; rw [evalPureInt_const] at hev; simp at hev; simp [evalIntBinOp]; omega⟩
          · simp only [hc, ↓reduceIte]
            exact ⟨by simp [IntervalExpr.all], by simp [IntervalExpr.all]⟩
        | _ => exact ⟨by simp [IntervalExpr.all], by simp [IntervalExpr.all]⟩
      | eq | ne | lt | le | and | or =>
        exact ⟨by simp [IntervalExpr.all], by simp [IntervalExpr.all]⟩
  | .not a, x, _, hnb, hx => by
    unfold rawBoundsOfExpr
    split
    · rename_i hNot; simp only [Bool.not_eq_true'] at hNot
      exact rawBoundsOfExpr_sound_noDim hAgree hnb hx (by simp [hNot])
    · exact ⟨by simp [IntervalExpr.all], by simp [IntervalExpr.all]⟩
  | .select c t f, x, hp, hnb, hx => by
    unfold rawBoundsOfExpr
    split
    · rename_i hNot; simp only [Bool.not_eq_true'] at hNot
      exact rawBoundsOfExpr_sound_noDim hAgree hnb hx (by simp [hNot])
    · simp only [isPureExpr, Bool.and_eq_true] at hp
      simp only [exprHasNoBufField, Bool.and_eq_true] at hnb
      have hfSafe := rawBoundsOfExpr_safe hDimSafe f hp.2 hnb.2 (fun _ _ _ => trivial)
      rcases evalPureInt_select_inv hp.1.2 hp.2 hx with ht | hf
      · obtain ⟨htLo, htHi⟩ := rawBoundsOfExpr_sound hDimSafe hDimBound hAgree t hp.1.2 hnb.1.2 ht
        constructor
        · intro loE lo hmin hlo
          cases h1 : (rawBoundsOfExpr dimBounds t).min <;> cases h2 : (rawBoundsOfExpr dimBounds f).min <;> simp [IntervalExpr.union, h1, h2] at hmin
          subst hmin
          obtain ⟨nt, nf, hnt, _, rfl⟩ :=
            evalPureInt_binOp_inv (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl rfl)))))) (hfSafe.1 _ h2).1 hlo
          have := htLo _ nt h1 hnt; simp [evalIntBinOp]; omega
        · intro hiE hi hmax hhi
          cases h1 : (rawBoundsOfExpr dimBounds t).max <;> cases h2 : (rawBoundsOfExpr dimBounds f).max <;> simp [IntervalExpr.union, h1, h2] at hmax
          subst hmax
          obtain ⟨nt, nf, hnt, _, rfl⟩ :=
            evalPureInt_binOp_inv (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr rfl)))))) (hfSafe.2 _ h2).1 hhi
          have := htHi _ nt h1 hnt; simp [evalIntBinOp]; omega
      · obtain ⟨hfLo, hfHi⟩ := rawBoundsOfExpr_sound hDimSafe hDimBound hAgree f hp.2 hnb.2 hf
        constructor
        · intro loE lo hmin hlo
          cases h1 : (rawBoundsOfExpr dimBounds t).min <;> cases h2 : (rawBoundsOfExpr dimBounds f).min <;> simp [IntervalExpr.union, h1, h2] at hmin
          subst hmin
          obtain ⟨nt, nf, _, hnf, rfl⟩ :=
            evalPureInt_binOp_inv (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl rfl)))))) (hfSafe.1 _ h2).1 hlo
          have := hfLo _ nf h2 hnf; simp [evalIntBinOp]; omega
        · intro hiE hi hmax hhi
          cases h1 : (rawBoundsOfExpr dimBounds t).max <;> cases h2 : (rawBoundsOfExpr dimBounds f).max <;> simp [IntervalExpr.union, h1, h2] at hmax
          subst hmax
          obtain ⟨nt, nf, _, hnf, rfl⟩ :=
            evalPureInt_binOp_inv (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr rfl)))))) (hfSafe.2 _ h2).1 hhi
          have := hfHi _ nf h2 hnf; simp [evalIntBinOp]; omega
  | .intrinsic fn args, x, hp, hnb, hx => by
    unfold rawBoundsOfExpr
    split
    · rename_i hNot; simp only [Bool.not_eq_true'] at hNot
      exact rawBoundsOfExpr_sound_noDim hAgree hnb hx (by simp [hNot])
    · cases fn with
      | abs =>
        cases args with
        | cons a? rest =>
          cases a? with
          | some a =>
            cases rest with
            | nil =>
              simp only [isPureExpr, isPureIntrinsic, isPureExprOptList, Bool.true_and, Bool.and_true] at hp
              simp only [exprHasNoBufField, exprHasNoBufFieldOptList, Bool.and_true] at hnb
              obtain ⟨va, hva, rfl⟩ := evalPureInt_abs_inv hx
              have haSafe := rawBoundsOfExpr_safe hDimSafe a hp hnb (fun _ _ _ => trivial)
              obtain ⟨haLo, haHi⟩ := rawBoundsOfExpr_sound hDimSafe hDimBound hAgree a hp hnb hva
              have hAbsNonneg : (0 : Int) ≤ Int.ofNat va.natAbs := Int.natCast_nonneg _
              have hAbsBounds : Int.ofNat va.natAbs = va ∨ Int.ofNat va.natAbs = -va := by
                cases va with
                | ofNat n => left; rfl
                | negSucc n => right; rfl
              cases h1 : (rawBoundsOfExpr dimBounds a).min with
              | none => simp only [h1]; exact ⟨fun _ _ h hev => by simp at h; subst h; rw [evalPureInt_const] at hev; simp at hev; omega, by simp⟩
              | some loA =>
                cases h2 : (rawBoundsOfExpr dimBounds a).max with
                | none => simp only [h1, h2]; exact ⟨fun _ _ h hev => by simp at h; subst h; rw [evalPureInt_const] at hev; simp at hev; omega, by simp⟩
                | some hiA =>
                  simp only [h1, h2]
                  constructor
                  · intro loE lo hmin hlo; simp at hmin; subst hmin; rw [evalPureInt_const] at hlo; simp at hlo; omega
                  · intro hiE hi hmax hhi
                    simp at hmax; subst hmax
                    obtain ⟨nNeg, nHi, hNeg, hHi', rfl⟩ :=
                      evalPureInt_binOp_inv (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr rfl)))))) (haSafe.2 hiA h2).1 hhi
                    obtain ⟨n0, nLo, h0, hLo', rfl⟩ :=
                      evalPureInt_binOp_inv (Or.inr (Or.inl rfl)) (haSafe.1 loA h1).1 hNeg
                    rw [evalPureInt_const] at h0; simp at h0; subst h0
                    have := haLo loA nLo h1 hLo'; have := haHi hiA nHi h2 hHi'
                    rcases hAbsBounds with hEq | hEq <;> rw [hEq] <;> (simp [evalIntBinOp]; omega)
            | cons _ _ => exact ⟨by simp [IntervalExpr.all], by simp [IntervalExpr.all]⟩
          | none => exact ⟨by simp [IntervalExpr.all], by simp [IntervalExpr.all]⟩
        | nil => exact ⟨by simp [IntervalExpr.all], by simp [IntervalExpr.all]⟩
      | _ => exact ⟨by simp [IntervalExpr.all], by simp [IntervalExpr.all]⟩
  | .call _ _, x, _, hnb, hx => by
    unfold rawBoundsOfExpr
    split
    · rename_i hNot; simp only [Bool.not_eq_true'] at hNot
      exact rawBoundsOfExpr_sound_noDim hAgree hnb hx (by simp [hNot])
    · exact ⟨by simp [IntervalExpr.all], by simp [IntervalExpr.all]⟩
termination_by e => sizeOf e

/-! ### Shape & Monotonicity of `rawBoundsOfExpr` vs. `Correctness.evalExprBounds` -/

/-- The syntactic presence (`isSome`) of endpoints produced by `rawBoundsOfExpr` matches
    `Correctness.evalExprBounds` exactly whenever every `dimBounds` entry is bounded. -/
theorem rawBoundsOfExpr_shape {fnEnv : PureExprEnv} {ρ : Env}
    {symDimBounds : Var → Option IntervalExpr} {concDimBounds : Var → Option Interval}
    (hDom : ∀ v, (symDimBounds v).isSome = (concDimBounds v).isSome)
    (hBnd : ∀ v iv, symDimBounds v = some iv → isBoundedInterval iv = true) :
    ∀ (e : Expr) {r₂ : Option Int × Option Int},
      evalExprBounds fnEnv ρ concDimBounds e = .ok r₂ →
      (rawBoundsOfExpr symDimBounds e).min.isSome = r₂.1.isSome ∧
      (rawBoundsOfExpr symDimBounds e).max.isSome = r₂.2.isSome
  | .var sym, r₂, hr₂ => by
    have hUseEq := exprUsesVarPred_congr hDom (.var sym)
    unfold evalExprBounds at hr₂; unfold rawBoundsOfExpr; rw [hUseEq]
    by_cases hUse : (!exprUsesVarPred (fun v => (concDimBounds v).isSome) (.var sym)) = true
    · simp only [hUse, ↓reduceIte, bind, Except.bind] at hr₂ ⊢
      cases he : evalPureInt fnEnv ρ (.var sym) with | error err => simp [he] at hr₂ | ok v =>
      simp [he] at hr₂; subst hr₂; simp
    · simp only [hUse, Bool.false_eq_true, ↓reduceIte] at hr₂ ⊢
      cases h1 : symDimBounds sym with
      | none =>
        have h2 : concDimBounds sym = none := by
          have := hDom sym; rw [h1] at this; cases h2' : concDimBounds sym <;> simp [h2'] at this; rfl
        rw [h2] at hr₂; simp only [bind, Except.bind] at hr₂
        cases he : evalPureInt fnEnv ρ (.var sym) with | error err => simp [he] at hr₂ | ok v =>
        simp [he] at hr₂; subst hr₂; simp
      | some ivE =>
        have h2 : ∃ ivC, concDimBounds sym = some ivC := by
          have := hDom sym; rw [h1] at this; cases h2' : concDimBounds sym <;> simp [h2'] at this; exact ⟨_, rfl⟩
        rcases h2 with ⟨ivC, h2⟩; rw [h2] at hr₂; simp at hr₂; subst hr₂
        have hb := hBnd sym ivE h1; simp [isBoundedInterval, Bool.and_eq_true] at hb
        exact ⟨by simp [hb.1], by simp [hb.2]⟩
  | .bufField sym f, r₂, hr₂ => by
    have hUseEq := exprUsesVarPred_congr hDom (.bufField sym f)
    unfold evalExprBounds at hr₂; unfold rawBoundsOfExpr; rw [hUseEq]
    simp only [exprUsesVarPred, Bool.not_false, ↓reduceIte, bind, Except.bind] at hr₂ ⊢
    cases he : evalPureInt fnEnv ρ (.bufField sym f) with | error err => simp [he] at hr₂ | ok v =>
    simp [he] at hr₂; subst hr₂; simp
  | .const k, r₂, hr₂ => by
    have hUseEq := exprUsesVarPred_congr hDom (.const k)
    unfold evalExprBounds at hr₂; unfold rawBoundsOfExpr; rw [hUseEq]
    simp only [exprUsesVarPred, Bool.not_false, ↓reduceIte, evalPureInt_const, bind, Except.bind, Except.ok.injEq] at hr₂ ⊢
    subst hr₂; simp
  | .constBuf cb, r₂, hr₂ => by
    have hUseEq := exprUsesVarPred_congr hDom (.constBuf cb)
    unfold evalExprBounds at hr₂; unfold rawBoundsOfExpr; rw [hUseEq]
    simp only [exprUsesVarPred, Bool.not_false, ↓reduceIte, bind, Except.bind] at hr₂ ⊢
    cases he : evalPureInt fnEnv ρ (.constBuf cb) with | error err => simp [he] at hr₂ | ok v =>
    simp [he] at hr₂; subst hr₂; simp
  | .letE lets body, r₂, hr₂ => by
    have hUseEq := exprUsesVarPred_congr hDom (.letE lets body)
    unfold evalExprBounds at hr₂; unfold rawBoundsOfExpr; rw [hUseEq]
    by_cases hUse : (!exprUsesVarPred (fun v => (concDimBounds v).isSome) (.letE lets body)) = true
    · simp only [hUse, ↓reduceIte, bind, Except.bind] at hr₂ ⊢
      cases he : evalPureInt fnEnv ρ (.letE lets body) with | error err => simp [he] at hr₂ | ok v =>
      simp [he] at hr₂; subst hr₂; simp
    · simp only [hUse, Bool.false_eq_true, ↓reduceIte, Except.ok.injEq] at hr₂ ⊢
      subst hr₂; simp [IntervalExpr.all]
  | .binOp op a b, r₂, hr₂ => by
    have hUseEq := exprUsesVarPred_congr hDom (.binOp op a b)
    unfold evalExprBounds at hr₂; unfold rawBoundsOfExpr; rw [hUseEq]
    by_cases hUse : (!exprUsesVarPred (fun v => (concDimBounds v).isSome) (.binOp op a b)) = true
    · simp only [hUse, ↓reduceIte, bind, Except.bind] at hr₂ ⊢
      cases he : evalPureInt fnEnv ρ (.binOp op a b) with | error err => simp [he] at hr₂ | ok v =>
      simp [he] at hr₂; subst hr₂; simp
    · simp only [hUse, Bool.false_eq_true, ↓reduceIte] at hr₂ ⊢
      cases op with
      | add | sub | min | max =>
        simp only [bind, Except.bind] at hr₂
        cases ha : evalExprBounds fnEnv ρ concDimBounds a with | error err => simp [ha] at hr₂ | ok ia =>
        simp only [ha] at hr₂
        cases hb : evalExprBounds fnEnv ρ concDimBounds b with | error err => simp [hb] at hr₂ | ok ib =>
        simp only [hb, Except.ok.injEq] at hr₂; subst hr₂
        obtain ⟨ha1, ha2⟩ := rawBoundsOfExpr_shape hDom hBnd a ha
        obtain ⟨hb1, hb2⟩ := rawBoundsOfExpr_shape hDom hBnd b hb
        constructor
        · cases h1 : (rawBoundsOfExpr symDimBounds a).min <;> cases h2 : (rawBoundsOfExpr symDimBounds b).min <;>
          cases h3 : (rawBoundsOfExpr symDimBounds b).max <;>
          cases h5 : ia.1 <;> cases h7 : ib.1 <;> cases h8 : ib.2 <;> simp_all
        · cases h1 : (rawBoundsOfExpr symDimBounds a).max <;> cases h2 : (rawBoundsOfExpr symDimBounds b).min <;>
          cases h3 : (rawBoundsOfExpr symDimBounds b).max <;>
          cases h5 : ia.2 <;> cases h7 : ib.1 <;> cases h8 : ib.2 <;> simp_all
      | mul =>
        simp only [bind, Except.bind] at hr₂
        cases ha : evalExprBounds fnEnv ρ concDimBounds a with | error err => simp [ha] at hr₂ | ok ia =>
        simp only [ha] at hr₂
        cases hb : evalExprBounds fnEnv ρ concDimBounds b with | error err => simp [hb] at hr₂ | ok ib =>
        simp only [hb] at hr₂
        obtain ⟨ha1, ha2⟩ := rawBoundsOfExpr_shape hDom hBnd a ha
        obtain ⟨hb1, hb2⟩ := rawBoundsOfExpr_shape hDom hBnd b hb
        rcases ia with ⟨ia1, ia2⟩; rcases ib with ⟨ib1, ib2⟩
        cases h1 : (rawBoundsOfExpr symDimBounds a).min <;>
        cases h2 : (rawBoundsOfExpr symDimBounds a).max <;>
        cases h3 : (rawBoundsOfExpr symDimBounds b).min <;>
        cases h4 : (rawBoundsOfExpr symDimBounds b).max
        all_goals
          simp only [h1, h2, h3, h4] at ha1 ha2 hb1 hb2 ⊢
          cases ia1 <;> cases ia2 <;> cases ib1 <;> cases ib2 <;> simp at ha1 ha2 hb1 hb2
          simp only [Except.ok.injEq] at hr₂; subst hr₂; simp [IntervalExpr.all]
      | div =>
        cases b with
        | const c =>
          by_cases hc : c > 0
          · simp only [hc, ↓reduceIte, bind, Except.bind] at hr₂ ⊢
            cases ha : evalExprBounds fnEnv ρ concDimBounds a with | error err => simp [ha] at hr₂ | ok ia =>
            simp only [ha, Except.ok.injEq] at hr₂; subst hr₂
            obtain ⟨ha1, ha2⟩ := rawBoundsOfExpr_shape hDom hBnd a ha
            constructor
            · cases h1 : (rawBoundsOfExpr symDimBounds a).min <;> cases h5 : ia.1 <;> simp_all
            · cases h2 : (rawBoundsOfExpr symDimBounds a).max <;> cases h6 : ia.2 <;> simp_all
          · simp only [hc, ↓reduceIte, Except.ok.injEq] at hr₂ ⊢; subst hr₂; simp [IntervalExpr.all]
        | _ => simp only [Except.ok.injEq] at hr₂; subst hr₂; simp [IntervalExpr.all]
      | mod =>
        cases b with
        | const c =>
          by_cases hc : c > 0
          · simp only [hc, ↓reduceIte, Except.ok.injEq] at hr₂ ⊢; subst hr₂; simp
          · simp only [hc, ↓reduceIte, Except.ok.injEq] at hr₂ ⊢; subst hr₂; simp [IntervalExpr.all]
        | _ => simp only [Except.ok.injEq] at hr₂; subst hr₂; simp [IntervalExpr.all]
      | eq | ne | lt | le | and | or => simp only [Except.ok.injEq] at hr₂; subst hr₂; simp [IntervalExpr.all]
  | .not a, r₂, hr₂ => by
    have hUseEq := exprUsesVarPred_congr hDom (.not a)
    unfold evalExprBounds at hr₂; unfold rawBoundsOfExpr; rw [hUseEq]
    by_cases hUse : (!exprUsesVarPred (fun v => (concDimBounds v).isSome) (.not a)) = true
    · simp only [hUse, ↓reduceIte, bind, Except.bind] at hr₂ ⊢
      cases he : evalPureInt fnEnv ρ (.not a) with | error err => simp [he] at hr₂ | ok v =>
      simp [he] at hr₂; subst hr₂; simp
    · simp only [hUse, Bool.false_eq_true, ↓reduceIte, Except.ok.injEq] at hr₂ ⊢
      subst hr₂; simp [IntervalExpr.all]
  | .select c t f, r₂, hr₂ => by
    have hUseEq := exprUsesVarPred_congr hDom (.select c t f)
    unfold evalExprBounds at hr₂; unfold rawBoundsOfExpr; rw [hUseEq]
    by_cases hUse : (!exprUsesVarPred (fun v => (concDimBounds v).isSome) (.select c t f)) = true
    · simp only [hUse, ↓reduceIte, bind, Except.bind] at hr₂ ⊢
      cases he : evalPureInt fnEnv ρ (.select c t f) with | error err => simp [he] at hr₂ | ok v =>
      simp [he] at hr₂; subst hr₂; simp
    · simp only [hUse, Bool.false_eq_true, ↓reduceIte, bind, Except.bind] at hr₂ ⊢
      cases ht : evalExprBounds fnEnv ρ concDimBounds t with | error err => simp [ht] at hr₂ | ok it =>
      simp only [ht] at hr₂
      cases hf : evalExprBounds fnEnv ρ concDimBounds f with | error err => simp [hf] at hr₂ | ok if_ =>
      simp only [hf, Except.ok.injEq] at hr₂; subst hr₂
      obtain ⟨ht1, ht2⟩ := rawBoundsOfExpr_shape hDom hBnd t ht
      obtain ⟨hf1, hf2⟩ := rawBoundsOfExpr_shape hDom hBnd f hf
      constructor
      · cases h1 : (rawBoundsOfExpr symDimBounds t).min <;> cases h3 : (rawBoundsOfExpr symDimBounds f).min <;>
        cases h5 : it.1 <;> cases h7 : if_.1 <;> simp_all [IntervalExpr.union, optIntervalUnion]
      · cases h2 : (rawBoundsOfExpr symDimBounds t).max <;> cases h4 : (rawBoundsOfExpr symDimBounds f).max <;>
        cases h6 : it.2 <;> cases h8 : if_.2 <;> simp_all [IntervalExpr.union, optIntervalUnion]
  | .intrinsic fn args, r₂, hr₂ => by
    have hUseEq := exprUsesVarPred_congr hDom (.intrinsic fn args)
    unfold evalExprBounds at hr₂; unfold rawBoundsOfExpr; rw [hUseEq]
    by_cases hUse : (!exprUsesVarPred (fun v => (concDimBounds v).isSome) (.intrinsic fn args)) = true
    · simp only [hUse, ↓reduceIte, bind, Except.bind] at hr₂ ⊢
      cases he : evalPureInt fnEnv ρ (.intrinsic fn args) with | error err => simp [he] at hr₂ | ok v =>
      simp [he] at hr₂; subst hr₂; simp
    · simp only [hUse, Bool.false_eq_true, ↓reduceIte] at hr₂ ⊢
      cases fn with
      | abs =>
        cases args with
        | cons a? rest =>
          cases a? with
          | some a =>
            cases rest with
            | nil =>
              simp only [bind, Except.bind] at hr₂
              cases ha : evalExprBounds fnEnv ρ concDimBounds a with | error err => simp [ha] at hr₂ | ok ia =>
              simp only [ha] at hr₂
              obtain ⟨ha1, ha2⟩ := rawBoundsOfExpr_shape hDom hBnd a ha
              rcases ia with ⟨ia1, ia2⟩
              cases h1 : (rawBoundsOfExpr symDimBounds a).min <;>
              cases h2 : (rawBoundsOfExpr symDimBounds a).max <;>
              cases ia1 <;> cases ia2 <;>
              simp_all <;> (subst hr₂; simp)
            | cons _ _ => simp only [Except.ok.injEq] at hr₂; subst hr₂; simp [IntervalExpr.all]
          | none => simp only [Except.ok.injEq] at hr₂; subst hr₂; simp [IntervalExpr.all]
        | nil => simp only [Except.ok.injEq] at hr₂; subst hr₂; simp [IntervalExpr.all]
      | _ => simp only [Except.ok.injEq] at hr₂; subst hr₂; simp [IntervalExpr.all]
  | .call fnId args, r₂, hr₂ => by
    have hUseEq := exprUsesVarPred_congr hDom (.call fnId args)
    unfold evalExprBounds at hr₂; unfold rawBoundsOfExpr; rw [hUseEq]
    by_cases hUse : (!exprUsesVarPred (fun v => (concDimBounds v).isSome) (.call fnId args)) = true
    · simp only [hUse, ↓reduceIte, bind, Except.bind] at hr₂ ⊢
      cases he : evalPureInt fnEnv ρ (.call fnId args) with | error err => simp [he] at hr₂ | ok v =>
      simp [he] at hr₂; subst hr₂; simp
    · simp only [hUse, Bool.false_eq_true, ↓reduceIte, Except.ok.injEq] at hr₂ ⊢
      subst hr₂; simp [IntervalExpr.all]
termination_by e => sizeOf e

private theorem evalPureInterval_mapOptBinOp {fnEnv : PureExprEnv} {ρ : Env} {op : BinOp}
    {a? b? : Option Expr} {va? vb? : Option Int}
    (ha : OptEndpointEval fnEnv ρ a? va?)
    (hb : OptEndpointEval fnEnv ρ b? vb?)
    (hpb : ∀ e, b? = some e → isPureExpr e = true) :
    OptEndpointEval fnEnv ρ (a?.bind (fun x => b?.map (.binOp op x ·)))
      (va?.bind (fun x => vb?.map (evalIntBinOp op x ·))) := by
  unfold OptEndpointEval at ha hb ⊢
  cases a? <;> cases b? <;> cases va? <;> cases vb? <;> simp only at ha hb ⊢
  all_goals first | trivial | exact evalPureInt_binOp (hpb _ rfl) ha hb

/-- **Monotonicity of `rawBoundsOfExpr` against `Correctness.evalExprBounds`** on non-empty
    dimension intervals. -/
theorem rawBoundsOfExpr_mono {fnEnv : PureExprEnv} {ρ : Env}
    {symDimBounds : Var → Option IntervalExpr} {concDimBounds : Var → Option Interval}
    (hDom : ∀ v, (symDimBounds v).isSome = (concDimBounds v).isSome)
    (hDimSafe : ∀ v iv, symDimBounds v = some iv → IntervalSafe (fun _ => True) iv) :
    ∀ (e : Expr) {r₂ : Option Int × Option Int},
      isPureExpr e = true →
      exprHasNoBufField e = true →
      (∀ v ivE ivC,
        exprUsesVarPred (· == v) e = true →
        symDimBounds v = some ivE → concDimBounds v = some ivC →
        ∃ lo₁ hi₁, evalPureInterval fnEnv ρ ivE = .ok (some lo₁, some hi₁) ∧
          ivC.min ≤ lo₁ ∧ lo₁ ≤ hi₁ ∧ hi₁ ≤ ivC.max) →
      evalExprBounds fnEnv ρ concDimBounds e = .ok r₂ →
      ∃ r₁, evalPureInterval fnEnv ρ (rawBoundsOfExpr symDimBounds e) = .ok r₁ ∧
        r₁.1.isSome = r₂.1.isSome ∧ r₁.2.isSome = r₂.2.isSome ∧
        (∀ lo₁ lo₂, r₁.1 = some lo₁ → r₂.1 = some lo₂ → lo₂ ≤ lo₁) ∧
        (∀ hi₁ hi₂, r₁.2 = some hi₁ → r₂.2 = some hi₂ → hi₁ ≤ hi₂) ∧
        (∀ lo₁ hi₁, r₁.1 = some lo₁ → r₁.2 = some hi₁ → lo₁ ≤ hi₁)
  | .var sym, r₂, _, _, hRel, hr₂ => by
    have hUseEq := exprUsesVarPred_congr hDom (.var sym)
    unfold evalExprBounds at hr₂; unfold rawBoundsOfExpr; rw [hUseEq]
    by_cases hUse : (!exprUsesVarPred (fun v => (concDimBounds v).isSome) (.var sym)) = true
    · simp only [hUse, ↓reduceIte, bind, Except.bind] at hr₂ ⊢
      cases he : evalPureInt fnEnv ρ (.var sym) with | error err => simp [he] at hr₂ | ok v =>
      simp only [he, Except.ok.injEq] at hr₂; subst hr₂
      exact ⟨(some v, some v), (evalPureInterval_iff ..).mpr ⟨he, he⟩, rfl, rfl, by simp, by simp, by simp⟩
    · simp only [hUse, Bool.false_eq_true, ↓reduceIte] at hr₂ ⊢
      cases h1 : symDimBounds sym with
      | none =>
        have h2 : concDimBounds sym = none := by
          have := hDom sym; rw [h1] at this; cases h2' : concDimBounds sym <;> simp [h2'] at this; rfl
        rw [h2] at hr₂; simp only [bind, Except.bind] at hr₂
        cases he : evalPureInt fnEnv ρ (.var sym) with | error err => simp [he] at hr₂ | ok v =>
        simp only [he, Except.ok.injEq] at hr₂; subst hr₂
        exact ⟨(some v, some v), (evalPureInterval_iff ..).mpr ⟨he, he⟩, rfl, rfl, by simp, by simp, by simp⟩
      | some ivE =>
        have h2 : ∃ ivC, concDimBounds sym = some ivC := by
          have := hDom sym; rw [h1] at this; cases h2' : concDimBounds sym <;> simp [h2'] at this; exact ⟨_, rfl⟩
        rcases h2 with ⟨ivC, h2⟩; rw [h2] at hr₂; simp at hr₂; subst hr₂
        obtain ⟨lo₁, hi₁, hev, hle1, hle2, hle3⟩ := hRel sym ivE ivC (by simp [exprUsesVarPred]) h1 h2
        exact ⟨(some lo₁, some hi₁), hev, rfl, rfl,
          fun _ _ ha hb => by simp at ha hb; omega,
          fun _ _ ha hb => by simp at ha hb; omega,
          fun _ _ ha hb => by simp at ha hb; omega⟩
  | .bufField _ _, _, _, hnb, _, _ => by simp [exprHasNoBufField] at hnb
  | .const k, r₂, _, _, _, hr₂ => by
    have hUseEq := exprUsesVarPred_congr hDom (.const k)
    unfold evalExprBounds at hr₂; unfold rawBoundsOfExpr; rw [hUseEq]
    simp only [exprUsesVarPred, Bool.not_false, ↓reduceIte, evalPureInt_const, bind, Except.bind, Except.ok.injEq] at hr₂ ⊢
    subst hr₂
    exact ⟨(some k, some k), (evalPureInterval_iff ..).mpr ⟨evalPureInt_const .., evalPureInt_const ..⟩,
      rfl, rfl, by simp, by simp, by simp⟩
  | .constBuf cb, r₂, _, _, _, hr₂ => by
    have hUseEq := exprUsesVarPred_congr hDom (.constBuf cb)
    unfold evalExprBounds at hr₂; unfold rawBoundsOfExpr; rw [hUseEq]
    simp only [exprUsesVarPred, Bool.not_false, ↓reduceIte, bind, Except.bind] at hr₂ ⊢
    cases he : evalPureInt fnEnv ρ (.constBuf cb) with
    | error err => simp [he] at hr₂
    | ok v => simp [evalPureInt, evalPureExpr, evalExpr, Except.map, bind, Except.bind] at he
  | .letE lets body, r₂, _, _, _, hr₂ => by
    have hUseEq := exprUsesVarPred_congr hDom (.letE lets body)
    unfold evalExprBounds at hr₂; unfold rawBoundsOfExpr; rw [hUseEq]
    by_cases hUse : (!exprUsesVarPred (fun v => (concDimBounds v).isSome) (.letE lets body)) = true
    · simp only [hUse, ↓reduceIte, bind, Except.bind] at hr₂ ⊢
      cases he : evalPureInt fnEnv ρ (.letE lets body) with | error err => simp [he] at hr₂ | ok v =>
      simp only [he, Except.ok.injEq] at hr₂; subst hr₂
      exact ⟨(some v, some v), (evalPureInterval_iff ..).mpr ⟨he, he⟩, rfl, rfl, by simp, by simp, by simp⟩
    · simp only [hUse, Bool.false_eq_true, ↓reduceIte, Except.ok.injEq] at hr₂ ⊢
      subst hr₂
      exact ⟨(none, none), (evalPureInterval_iff ..).mpr ⟨trivial, trivial⟩, rfl, rfl, by simp, by simp, by simp⟩
  | .binOp op a b, r₂, hp, hnb, hRel, hr₂ => by
    have hUseEq := exprUsesVarPred_congr hDom (.binOp op a b)
    unfold evalExprBounds at hr₂; unfold rawBoundsOfExpr; rw [hUseEq]
    by_cases hUse : (!exprUsesVarPred (fun v => (concDimBounds v).isSome) (.binOp op a b)) = true
    · simp only [hUse, ↓reduceIte, bind, Except.bind] at hr₂ ⊢
      cases he : evalPureInt fnEnv ρ (.binOp op a b) with | error err => simp [he] at hr₂ | ok v =>
      simp only [he, Except.ok.injEq] at hr₂; subst hr₂
      exact ⟨(some v, some v), (evalPureInterval_iff ..).mpr ⟨he, he⟩, rfl, rfl, by simp, by simp, by simp⟩
    · simp only [hUse, Bool.false_eq_true, ↓reduceIte] at hr₂ ⊢
      simp only [isPureExpr, Bool.and_eq_true] at hp
      simp only [exprHasNoBufField, Bool.and_eq_true] at hnb
      have haSafe := rawBoundsOfExpr_safe hDimSafe a hp.1 hnb.1 (fun _ _ _ => trivial)
      have hbSafe := rawBoundsOfExpr_safe hDimSafe b hp.2 hnb.2 (fun _ _ _ => trivial)
      have hRelA : ∀ v ivE ivC, exprUsesVarPred (· == v) a = true →
          symDimBounds v = some ivE → concDimBounds v = some ivC →
          ∃ lo₁ hi₁, evalPureInterval fnEnv ρ ivE = .ok (some lo₁, some hi₁) ∧
            ivC.min ≤ lo₁ ∧ lo₁ ≤ hi₁ ∧ hi₁ ≤ ivC.max :=
        fun v ivE ivC hv => hRel v ivE ivC (by simp [exprUsesVarPred, hv])
      have hRelB : ∀ v ivE ivC, exprUsesVarPred (· == v) b = true →
          symDimBounds v = some ivE → concDimBounds v = some ivC →
          ∃ lo₁ hi₁, evalPureInterval fnEnv ρ ivE = .ok (some lo₁, some hi₁) ∧
            ivC.min ≤ lo₁ ∧ lo₁ ≤ hi₁ ∧ hi₁ ≤ ivC.max :=
        fun v ivE ivC hv => hRel v ivE ivC (by simp [exprUsesVarPred, hv])
      cases op with
      | add =>
        simp only [bind, Except.bind] at hr₂
        cases ha : evalExprBounds fnEnv ρ concDimBounds a with | error err => simp [ha] at hr₂ | ok ia₂ =>
        simp only [ha] at hr₂
        cases hb : evalExprBounds fnEnv ρ concDimBounds b with | error err => simp [hb] at hr₂ | ok ib₂ =>
        simp only [hb, Except.ok.injEq] at hr₂; subst hr₂
        obtain ⟨ia₁, hia₁, hiaS1, hiaS2, hiaLo, hiaHi, hiaOrd⟩ := rawBoundsOfExpr_mono hDom hDimSafe a hp.1 hnb.1 hRelA ha
        obtain ⟨ib₁, hib₁, hibS1, hibS2, hibLo, hibHi, hibOrd⟩ := rawBoundsOfExpr_mono hDom hDimSafe b hp.2 hnb.2 hRelB hb
        have hia' := (evalPureInterval_iff ..).mp hia₁
        have hib' := (evalPureInterval_iff ..).mp hib₁
        refine ⟨(ia₁.1.bind (fun x => ib₁.1.map (x + ·)), ia₁.2.bind (fun x => ib₁.2.map (x + ·))),
          (evalPureInterval_iff ..).mpr
            ⟨by simpa [Expr.add, evalIntBinOp] using evalPureInterval_mapOptBinOp (op := .add) hia'.1 hib'.1 (fun e he => (hbSafe.1 e he).1),
             by simpa [Expr.add, evalIntBinOp] using evalPureInterval_mapOptBinOp (op := .add) hia'.2 hib'.2 (fun e he => (hbSafe.2 e he).1)⟩,
          ?_, ?_, ?_, ?_, ?_⟩
        · cases h1 : ia₁.1 <;> cases h2 : ia₂.1 <;> cases h3 : ib₁.1 <;> cases h4 : ib₂.1 <;> simp [h1, h2, h3, h4] at hiaS1 hibS1 ⊢
        · cases h1 : ia₁.2 <;> cases h2 : ia₂.2 <;> cases h3 : ib₁.2 <;> cases h4 : ib₂.2 <;> simp [h1, h2, h3, h4] at hiaS2 hibS2 ⊢
        · intro lo₁ lo₂ h1 h2
          cases ha1 : ia₁.1 <;> cases hb1 : ib₁.1 <;> simp [ha1, hb1] at h1
          cases ha2 : ia₂.1 <;> cases hb2 : ib₂.1 <;> simp [ha2, hb2] at h2
          have := hiaLo _ _ ha1 ha2; have := hibLo _ _ hb1 hb2; omega
        · intro hi₁ hi₂ h1 h2
          cases ha1 : ia₁.2 <;> cases hb1 : ib₁.2 <;> simp [ha1, hb1] at h1
          cases ha2 : ia₂.2 <;> cases hb2 : ib₂.2 <;> simp [ha2, hb2] at h2
          have := hiaHi _ _ ha1 ha2; have := hibHi _ _ hb1 hb2; omega
        · intro lo₁ hi₁ h1 h2
          cases ha1 : ia₁.1 <;> cases hb1 : ib₁.1 <;> simp [ha1, hb1] at h1
          cases ha2 : ia₁.2 <;> cases hb2 : ib₁.2 <;> simp [ha2, hb2] at h2
          have := hiaOrd _ _ ha1 ha2; have := hibOrd _ _ hb1 hb2; omega
      | sub =>
        simp only [bind, Except.bind] at hr₂
        cases ha : evalExprBounds fnEnv ρ concDimBounds a with | error err => simp [ha] at hr₂ | ok ia₂ =>
        simp only [ha] at hr₂
        cases hb : evalExprBounds fnEnv ρ concDimBounds b with | error err => simp [hb] at hr₂ | ok ib₂ =>
        simp only [hb, Except.ok.injEq] at hr₂; subst hr₂
        obtain ⟨ia₁, hia₁, hiaS1, hiaS2, hiaLo, hiaHi, hiaOrd⟩ := rawBoundsOfExpr_mono hDom hDimSafe a hp.1 hnb.1 hRelA ha
        obtain ⟨ib₁, hib₁, hibS1, hibS2, hibLo, hibHi, hibOrd⟩ := rawBoundsOfExpr_mono hDom hDimSafe b hp.2 hnb.2 hRelB hb
        have hia' := (evalPureInterval_iff ..).mp hia₁
        have hib' := (evalPureInterval_iff ..).mp hib₁
        refine ⟨(ia₁.1.bind (fun x => ib₁.2.map (x - ·)), ia₁.2.bind (fun x => ib₁.1.map (x - ·))),
          (evalPureInterval_iff ..).mpr
            ⟨by simpa [Expr.sub, evalIntBinOp] using evalPureInterval_mapOptBinOp (op := .sub) hia'.1 hib'.2 (fun e he => (hbSafe.2 e he).1),
             by simpa [Expr.sub, evalIntBinOp] using evalPureInterval_mapOptBinOp (op := .sub) hia'.2 hib'.1 (fun e he => (hbSafe.1 e he).1)⟩,
          ?_, ?_, ?_, ?_, ?_⟩
        · cases h1 : ia₁.1 <;> cases h2 : ia₂.1 <;> cases h3 : ib₁.2 <;> cases h4 : ib₂.2 <;> simp [h1, h2, h3, h4] at hiaS1 hibS2 ⊢
        · cases h1 : ia₁.2 <;> cases h2 : ia₂.2 <;> cases h3 : ib₁.1 <;> cases h4 : ib₂.1 <;> simp [h1, h2, h3, h4] at hiaS2 hibS1 ⊢
        · intro lo₁ lo₂ h1 h2
          cases ha1 : ia₁.1 <;> cases hb1 : ib₁.2 <;> simp [ha1, hb1] at h1
          cases ha2 : ia₂.1 <;> cases hb2 : ib₂.2 <;> simp [ha2, hb2] at h2
          have := hiaLo _ _ ha1 ha2; have := hibHi _ _ hb1 hb2; omega
        · intro hi₁ hi₂ h1 h2
          cases ha1 : ia₁.2 <;> cases hb1 : ib₁.1 <;> simp [ha1, hb1] at h1
          cases ha2 : ia₂.2 <;> cases hb2 : ib₂.1 <;> simp [ha2, hb2] at h2
          have := hiaHi _ _ ha1 ha2; have := hibLo _ _ hb1 hb2; omega
        · intro lo₁ hi₁ h1 h2
          cases ha1 : ia₁.1 <;> cases hb1 : ib₁.2 <;> simp [ha1, hb1] at h1
          cases ha2 : ia₁.2 <;> cases hb2 : ib₁.1 <;> simp [ha2, hb2] at h2
          have := hiaOrd _ _ ha1 ha2; have := hibOrd _ _ hb2 hb1; omega
      | min =>
        simp only [bind, Except.bind] at hr₂
        cases ha : evalExprBounds fnEnv ρ concDimBounds a with | error err => simp [ha] at hr₂ | ok ia₂ =>
        simp only [ha] at hr₂
        cases hb : evalExprBounds fnEnv ρ concDimBounds b with | error err => simp [hb] at hr₂ | ok ib₂ =>
        simp only [hb, Except.ok.injEq] at hr₂; subst hr₂
        obtain ⟨ia₁, hia₁, hiaS1, hiaS2, hiaLo, hiaHi, hiaOrd⟩ := rawBoundsOfExpr_mono hDom hDimSafe a hp.1 hnb.1 hRelA ha
        obtain ⟨ib₁, hib₁, hibS1, hibS2, hibLo, hibHi, hibOrd⟩ := rawBoundsOfExpr_mono hDom hDimSafe b hp.2 hnb.2 hRelB hb
        have hia' := (evalPureInterval_iff ..).mp hia₁
        have hib' := (evalPureInterval_iff ..).mp hib₁
        refine ⟨(ia₁.1.bind (fun x => ib₁.1.map (min x ·)), ia₁.2.bind (fun x => ib₁.2.map (min x ·))),
          (evalPureInterval_iff ..).mpr
            ⟨by simpa [Expr.min, evalIntBinOp] using evalPureInterval_mapOptBinOp (op := .min) hia'.1 hib'.1 (fun e he => (hbSafe.1 e he).1),
             by simpa [Expr.min, evalIntBinOp] using evalPureInterval_mapOptBinOp (op := .min) hia'.2 hib'.2 (fun e he => (hbSafe.2 e he).1)⟩,
          ?_, ?_, ?_, ?_, ?_⟩
        · cases h1 : ia₁.1 <;> cases h2 : ia₂.1 <;> cases h3 : ib₁.1 <;> cases h4 : ib₂.1 <;> simp [h1, h2, h3, h4] at hiaS1 hibS1 ⊢
        · cases h1 : ia₁.2 <;> cases h2 : ia₂.2 <;> cases h3 : ib₁.2 <;> cases h4 : ib₂.2 <;> simp [h1, h2, h3, h4] at hiaS2 hibS2 ⊢
        · intro lo₁ lo₂ h1 h2
          cases ha1 : ia₁.1 <;> cases hb1 : ib₁.1 <;> simp [ha1, hb1] at h1
          cases ha2 : ia₂.1 <;> cases hb2 : ib₂.1 <;> simp [ha2, hb2] at h2
          have := hiaLo _ _ ha1 ha2; have := hibLo _ _ hb1 hb2; omega
        · intro hi₁ hi₂ h1 h2
          cases ha1 : ia₁.2 <;> cases hb1 : ib₁.2 <;> simp [ha1, hb1] at h1
          cases ha2 : ia₂.2 <;> cases hb2 : ib₂.2 <;> simp [ha2, hb2] at h2
          have := hiaHi _ _ ha1 ha2; have := hibHi _ _ hb1 hb2; omega
        · intro lo₁ hi₁ h1 h2
          cases ha1 : ia₁.1 <;> cases hb1 : ib₁.1 <;> simp [ha1, hb1] at h1
          cases ha2 : ia₁.2 <;> cases hb2 : ib₁.2 <;> simp [ha2, hb2] at h2
          have := hiaOrd _ _ ha1 ha2; have := hibOrd _ _ hb1 hb2; omega
      | max =>
        simp only [bind, Except.bind] at hr₂
        cases ha : evalExprBounds fnEnv ρ concDimBounds a with | error err => simp [ha] at hr₂ | ok ia₂ =>
        simp only [ha] at hr₂
        cases hb : evalExprBounds fnEnv ρ concDimBounds b with | error err => simp [hb] at hr₂ | ok ib₂ =>
        simp only [hb, Except.ok.injEq] at hr₂; subst hr₂
        obtain ⟨ia₁, hia₁, hiaS1, hiaS2, hiaLo, hiaHi, hiaOrd⟩ := rawBoundsOfExpr_mono hDom hDimSafe a hp.1 hnb.1 hRelA ha
        obtain ⟨ib₁, hib₁, hibS1, hibS2, hibLo, hibHi, hibOrd⟩ := rawBoundsOfExpr_mono hDom hDimSafe b hp.2 hnb.2 hRelB hb
        have hia' := (evalPureInterval_iff ..).mp hia₁
        have hib' := (evalPureInterval_iff ..).mp hib₁
        refine ⟨(ia₁.1.bind (fun x => ib₁.1.map (max x ·)), ia₁.2.bind (fun x => ib₁.2.map (max x ·))),
          (evalPureInterval_iff ..).mpr
            ⟨by simpa [Expr.max, evalIntBinOp] using evalPureInterval_mapOptBinOp (op := .max) hia'.1 hib'.1 (fun e he => (hbSafe.1 e he).1),
             by simpa [Expr.max, evalIntBinOp] using evalPureInterval_mapOptBinOp (op := .max) hia'.2 hib'.2 (fun e he => (hbSafe.2 e he).1)⟩,
          ?_, ?_, ?_, ?_, ?_⟩
        · cases h1 : ia₁.1 <;> cases h2 : ia₂.1 <;> cases h3 : ib₁.1 <;> cases h4 : ib₂.1 <;> simp [h1, h2, h3, h4] at hiaS1 hibS1 ⊢
        · cases h1 : ia₁.2 <;> cases h2 : ia₂.2 <;> cases h3 : ib₁.2 <;> cases h4 : ib₂.2 <;> simp [h1, h2, h3, h4] at hiaS2 hibS2 ⊢
        · intro lo₁ lo₂ h1 h2
          cases ha1 : ia₁.1 <;> cases hb1 : ib₁.1 <;> simp [ha1, hb1] at h1
          cases ha2 : ia₂.1 <;> cases hb2 : ib₂.1 <;> simp [ha2, hb2] at h2
          have := hiaLo _ _ ha1 ha2; have := hibLo _ _ hb1 hb2; omega
        · intro hi₁ hi₂ h1 h2
          cases ha1 : ia₁.2 <;> cases hb1 : ib₁.2 <;> simp [ha1, hb1] at h1
          cases ha2 : ia₂.2 <;> cases hb2 : ib₂.2 <;> simp [ha2, hb2] at h2
          have := hiaHi _ _ ha1 ha2; have := hibHi _ _ hb1 hb2; omega
        · intro lo₁ hi₁ h1 h2
          cases ha1 : ia₁.1 <;> cases hb1 : ib₁.1 <;> simp [ha1, hb1] at h1
          cases ha2 : ia₁.2 <;> cases hb2 : ib₁.2 <;> simp [ha2, hb2] at h2
          have := hiaOrd _ _ ha1 ha2; have := hibOrd _ _ hb1 hb2; omega
      | mul =>
        simp only [bind, Except.bind] at hr₂
        cases ha : evalExprBounds fnEnv ρ concDimBounds a with | error err => simp [ha] at hr₂ | ok ia₂ =>
        simp only [ha] at hr₂
        cases hb : evalExprBounds fnEnv ρ concDimBounds b with | error err => simp [hb] at hr₂ | ok ib₂ =>
        simp only [hb] at hr₂
        obtain ⟨ia₁, hia₁, hiaS1, hiaS2, hiaLo, hiaHi, hiaOrd⟩ := rawBoundsOfExpr_mono hDom hDimSafe a hp.1 hnb.1 hRelA ha
        obtain ⟨ib₁, hib₁, hibS1, hibS2, hibLo, hibHi, hibOrd⟩ := rawBoundsOfExpr_mono hDom hDimSafe b hp.2 hnb.2 hRelB hb
        have hia' := (evalPureInterval_iff ..).mp hia₁
        have hib' := (evalPureInterval_iff ..).mp hib₁
        rcases ia₁ with ⟨ia1_1, ia1_2⟩; rcases ib₁ with ⟨ib1_1, ib1_2⟩
        rcases ia₂ with ⟨ia2_1, ia2_2⟩; rcases ib₂ with ⟨ib2_1, ib2_2⟩
        cases h1 : (rawBoundsOfExpr symDimBounds a).min with
        | none =>
          simp only [h1] at hia' ⊢
          cases ia1_1 with | some _ => exact absurd hia'.1 id | none =>
          cases ia2_1 with | some _ => simp at hiaS1 | none =>
          simp only [Except.ok.injEq] at hr₂; subst hr₂
          exact ⟨(none, none), (evalPureInterval_iff ..).mpr ⟨trivial, trivial⟩, rfl, rfl, by simp, by simp, by simp⟩
        | some a₁ =>
        cases h2 : (rawBoundsOfExpr symDimBounds a).max with
        | none =>
          simp only [h1, h2] at hia' ⊢
          cases ia1_2 with | some _ => exact absurd hia'.2 id | none =>
          cases ia2_2 with | some _ => simp at hiaS2 | none =>
          simp only [Except.ok.injEq] at hr₂; subst hr₂
          exact ⟨(none, none), (evalPureInterval_iff ..).mpr ⟨trivial, trivial⟩, rfl, rfl, by simp, by simp, by simp⟩
        | some a₂ =>
        cases h3 : (rawBoundsOfExpr symDimBounds b).min with
        | none =>
          simp only [h1, h2, h3] at hib' ⊢
          cases ib1_1 with | some _ => exact absurd hib'.1 id | none =>
          cases ib2_1 with | some _ => simp at hibS1 | none =>
          simp only [Except.ok.injEq] at hr₂; subst hr₂
          exact ⟨(none, none), (evalPureInterval_iff ..).mpr ⟨trivial, trivial⟩, rfl, rfl, by simp, by simp, by simp⟩
        | some b₁ =>
        cases h4 : (rawBoundsOfExpr symDimBounds b).max with
        | none =>
          simp only [h1, h2, h3, h4] at hib' ⊢
          cases ib1_2 with | some _ => exact absurd hib'.2 id | none =>
          cases ib2_2 with | some _ => simp at hibS2 | none =>
          simp only [Except.ok.injEq] at hr₂; subst hr₂
          exact ⟨(none, none), (evalPureInterval_iff ..).mpr ⟨trivial, trivial⟩, rfl, rfl, by simp, by simp, by simp⟩
        | some b₂ =>
        simp only [h1, h2, h3, h4] at hia' hib' ⊢
        cases ia1_1 with | none => exact absurd hia'.1 id | some na1 =>
        cases ia1_2 with | none => exact absurd hia'.2 id | some na2 =>
        cases ib1_1 with | none => exact absurd hib'.1 id | some nb1 =>
        cases ib1_2 with | none => exact absurd hib'.2 id | some nb2 =>
        cases ia2_1 with | none => simp at hiaS1 | some a1' =>
        cases ia2_2 with | none => simp at hiaS2 | some a2' =>
        cases ib2_1 with | none => simp at hibS1 | some b1' =>
        cases ib2_2 with | none => simp at hibS2 | some b2' =>
        simp only [Except.ok.injEq] at hr₂; subst hr₂
        have pa1 := (haSafe.1 a₁ h1).1; have pa2 := (haSafe.2 a₂ h2).1
        have pb1 := (hbSafe.1 b₁ h3).1; have pb2 := (hbSafe.2 b₂ h4).1
        have hp1 := evalPureInt_binOp (op := .mul) pb1 hia'.1 hib'.1
        have hp2 := evalPureInt_binOp (op := .mul) pb2 hia'.1 hib'.2
        have hp3 := evalPureInt_binOp (op := .mul) pb1 hia'.2 hib'.1
        have hp4 := evalPureInt_binOp (op := .mul) pb2 hia'.2 hib'.2
        have hloE : evalPureInt fnEnv ρ
            (Expr.min (Expr.min (Expr.mul a₁ b₁) (Expr.mul a₁ b₂))
              (Expr.min (Expr.mul a₂ b₁) (Expr.mul a₂ b₂))) =
            .ok (min (min (na1 * nb1) (na1 * nb2)) (min (na2 * nb1) (na2 * nb2))) := by
          have hm1 := evalPureInt_binOp (op := .min) (by simp [isPureExpr, pa1, pb2]) hp1 hp2
          have hm2 := evalPureInt_binOp (op := .min) (by simp [isPureExpr, pa2, pb2]) hp3 hp4
          simpa [Expr.min, Expr.mul, evalIntBinOp] using
            evalPureInt_binOp (op := .min) (by simp [isPureExpr, pa2, pb1, pb2]) hm1 hm2
        have hhiE : evalPureInt fnEnv ρ
            (Expr.max (Expr.max (Expr.mul a₁ b₁) (Expr.mul a₁ b₂))
              (Expr.max (Expr.mul a₂ b₁) (Expr.mul a₂ b₂))) =
            .ok (max (max (na1 * nb1) (na1 * nb2)) (max (na2 * nb1) (na2 * nb2))) := by
          have hm1 := evalPureInt_binOp (op := .max) (by simp [isPureExpr, pa1, pb2]) hp1 hp2
          have hm2 := evalPureInt_binOp (op := .max) (by simp [isPureExpr, pa2, pb2]) hp3 hp4
          simpa [Expr.max, Expr.mul, evalIntBinOp] using
            evalPureInt_binOp (op := .max) (by simp [isPureExpr, pa2, pb1, pb2]) hm1 hm2
        have hmono := mul_four_corners_mono
          (hiaLo na1 a1' rfl rfl) (hiaOrd na1 na2 rfl rfl) (hiaHi na2 a2' rfl rfl)
          (hibLo nb1 b1' rfl rfl) (hibOrd nb1 nb2 rfl rfl) (hibHi nb2 b2' rfl rfl)
        refine ⟨(some (min (min (na1 * nb1) (na1 * nb2)) (min (na2 * nb1) (na2 * nb2))),
                 some (max (max (na1 * nb1) (na1 * nb2)) (max (na2 * nb1) (na2 * nb2)))),
          (evalPureInterval_iff ..).mpr ⟨hloE, hhiE⟩, rfl, rfl,
          fun _ _ hA hB => by simp only [Option.some.injEq] at hA hB; subst hA; subst hB; exact hmono.1,
          fun _ _ hA hB => by simp only [Option.some.injEq] at hA hB; subst hA; subst hB; exact hmono.2,
          fun _ _ hA hB => by simp only [Option.some.injEq] at hA hB; subst hA; subst hB; omega⟩
      | div =>
        cases b with
        | const c =>
          by_cases hc : c > 0
          · simp only [hc, ↓reduceIte, bind, Except.bind] at hr₂ ⊢
            cases ha : evalExprBounds fnEnv ρ concDimBounds a with | error err => simp [ha] at hr₂ | ok ia₂ =>
            simp only [ha, Except.ok.injEq] at hr₂; subst hr₂
            obtain ⟨ia₁, hia₁, hiaS1, hiaS2, hiaLo, hiaHi, hiaOrd⟩ := rawBoundsOfExpr_mono hDom hDimSafe a hp.1 hnb.1 hRelA ha
            have hia' := (evalPureInterval_iff ..).mp hia₁
            have hMapDiv : ∀ {e? : Option Expr} {v? : Option Int},
                OptEndpointEval fnEnv ρ e? v? →
                OptEndpointEval fnEnv ρ (e?.map (Expr.div · (.const c))) (v?.map (slinkyDiv · c)) := by
              intro e? v? h
              unfold OptEndpointEval at h ⊢
              cases e? <;> cases v? <;> simp only at h ⊢
              all_goals first | trivial |
                simpa [Expr.div, evalIntBinOp] using evalPureInt_binOp (op := .div) rfl h (evalPureInt_const fnEnv ρ c)
            refine ⟨(ia₁.1.map (slinkyDiv · c), ia₁.2.map (slinkyDiv · c)),
              (evalPureInterval_iff ..).mpr ⟨hMapDiv hia'.1, hMapDiv hia'.2⟩, ?_, ?_, ?_, ?_, ?_⟩
            · cases h1 : ia₁.1 <;> cases h2 : ia₂.1 <;> simp_all
            · cases h1 : ia₁.2 <;> cases h2 : ia₂.2 <;> simp_all
            · intro lo₁ lo₂ h1 h2
              cases ha1 : ia₁.1 <;> simp [ha1] at h1; cases ha2 : ia₂.1 <;> simp [ha2] at h2
              subst h1; subst h2; exact slinkyDiv_mono (hiaLo _ _ ha1 ha2) hc
            · intro hi₁ hi₂ h1 h2
              cases ha1 : ia₁.2 <;> simp [ha1] at h1; cases ha2 : ia₂.2 <;> simp [ha2] at h2
              subst h1; subst h2; exact slinkyDiv_mono (hiaHi _ _ ha1 ha2) hc
            · intro lo₁ hi₁ h1 h2
              cases ha1 : ia₁.1 <;> simp [ha1] at h1; cases ha2 : ia₁.2 <;> simp [ha2] at h2
              subst h1; subst h2; exact slinkyDiv_mono (hiaOrd _ _ ha1 ha2) hc
          · simp only [hc, ↓reduceIte, Except.ok.injEq] at hr₂ ⊢; subst hr₂
            exact ⟨(none, none), (evalPureInterval_iff ..).mpr ⟨trivial, trivial⟩, rfl, rfl, by simp, by simp, by simp⟩
        | _ =>
          simp only [Except.ok.injEq] at hr₂; subst hr₂
          exact ⟨(none, none), (evalPureInterval_iff ..).mpr ⟨trivial, trivial⟩, rfl, rfl, by simp, by simp, by simp⟩
      | mod =>
        cases b with
        | const c =>
          by_cases hc : c > 0
          · simp only [hc, ↓reduceIte, Except.ok.injEq] at hr₂ ⊢; subst hr₂
            exact ⟨(some 0, some (c - 1)),
              (evalPureInterval_iff ..).mpr ⟨evalPureInt_const .., evalPureInt_const ..⟩,
              rfl, rfl, by simp, by simp, fun _ _ h1 h2 => by simp at h1 h2; omega⟩
          · simp only [hc, ↓reduceIte, Except.ok.injEq] at hr₂ ⊢; subst hr₂
            exact ⟨(none, none), (evalPureInterval_iff ..).mpr ⟨trivial, trivial⟩, rfl, rfl, by simp, by simp, by simp⟩
        | _ =>
          simp only [Except.ok.injEq] at hr₂; subst hr₂
          exact ⟨(none, none), (evalPureInterval_iff ..).mpr ⟨trivial, trivial⟩, rfl, rfl, by simp, by simp, by simp⟩
      | eq | ne | lt | le | and | or =>
        simp only [Except.ok.injEq] at hr₂; subst hr₂
        exact ⟨(none, none), (evalPureInterval_iff ..).mpr ⟨trivial, trivial⟩, rfl, rfl, by simp, by simp, by simp⟩
  | .not a, r₂, _, _, _, hr₂ => by
    have hUseEq := exprUsesVarPred_congr hDom (.not a)
    unfold evalExprBounds at hr₂; unfold rawBoundsOfExpr; rw [hUseEq]
    by_cases hUse : (!exprUsesVarPred (fun v => (concDimBounds v).isSome) (.not a)) = true
    · simp only [hUse, ↓reduceIte, bind, Except.bind] at hr₂ ⊢
      cases he : evalPureInt fnEnv ρ (.not a) with | error err => simp [he] at hr₂ | ok v =>
      simp only [he, Except.ok.injEq] at hr₂; subst hr₂
      exact ⟨(some v, some v), (evalPureInterval_iff ..).mpr ⟨he, he⟩, rfl, rfl, by simp, by simp, by simp⟩
    · simp only [hUse, Bool.false_eq_true, ↓reduceIte, Except.ok.injEq] at hr₂ ⊢
      subst hr₂
      exact ⟨(none, none), (evalPureInterval_iff ..).mpr ⟨trivial, trivial⟩, rfl, rfl, by simp, by simp, by simp⟩
  | .select c t f, r₂, hp, hnb, hRel, hr₂ => by
    have hUseEq := exprUsesVarPred_congr hDom (.select c t f)
    unfold evalExprBounds at hr₂; unfold rawBoundsOfExpr; rw [hUseEq]
    by_cases hUse : (!exprUsesVarPred (fun v => (concDimBounds v).isSome) (.select c t f)) = true
    · simp only [hUse, ↓reduceIte, bind, Except.bind] at hr₂ ⊢
      cases he : evalPureInt fnEnv ρ (.select c t f) with | error err => simp [he] at hr₂ | ok v =>
      simp only [he, Except.ok.injEq] at hr₂; subst hr₂
      exact ⟨(some v, some v), (evalPureInterval_iff ..).mpr ⟨he, he⟩, rfl, rfl, by simp, by simp, by simp⟩
    · simp only [hUse, Bool.false_eq_true, ↓reduceIte, bind, Except.bind] at hr₂ ⊢
      simp only [isPureExpr, Bool.and_eq_true] at hp
      simp only [exprHasNoBufField, Bool.and_eq_true] at hnb
      cases ht : evalExprBounds fnEnv ρ concDimBounds t with | error err => simp [ht] at hr₂ | ok it₂ =>
      simp only [ht] at hr₂
      cases hf : evalExprBounds fnEnv ρ concDimBounds f with | error err => simp [hf] at hr₂ | ok if₂ =>
      simp only [hf, Except.ok.injEq] at hr₂; subst hr₂
      have hfSafe := rawBoundsOfExpr_safe hDimSafe f hp.2 hnb.2 (fun _ _ _ => trivial)
      obtain ⟨it₁, hit₁, hitS1, hitS2, hitLo, hitHi, hitOrd⟩ :=
        rawBoundsOfExpr_mono hDom hDimSafe t hp.1.2 hnb.1.2
          (fun v ivE ivC hv => hRel v ivE ivC (by simp [exprUsesVarPred, hv])) ht
      obtain ⟨if₁, hif₁, hifS1, hifS2, hifLo, hifHi, hifOrd⟩ :=
        rawBoundsOfExpr_mono hDom hDimSafe f hp.2 hnb.2
          (fun v ivE ivC hv => hRel v ivE ivC (by simp [exprUsesVarPred, hv])) hf
      refine ⟨optIntervalUnion it₁ if₁, evalPureInterval_union hfSafe hit₁ hif₁, ?_, ?_, ?_, ?_, ?_⟩
      · cases h1 : it₁.1 <;> cases h2 : it₂.1 <;> cases h3 : if₁.1 <;> cases h4 : if₂.1 <;> simp_all [optIntervalUnion]
      · cases h1 : it₁.2 <;> cases h2 : it₂.2 <;> cases h3 : if₁.2 <;> cases h4 : if₂.2 <;> simp_all [optIntervalUnion]
      · intro lo₁ lo₂ h1 h2
        cases ht1 : it₁.1 <;> cases hf1 : if₁.1 <;> simp [optIntervalUnion, ht1, hf1] at h1
        cases ht2 : it₂.1 <;> cases hf2 : if₂.1 <;> simp [optIntervalUnion, ht2, hf2] at h2
        have := hitLo _ _ ht1 ht2; have := hifLo _ _ hf1 hf2; omega
      · intro hi₁ hi₂ h1 h2
        cases ht1 : it₁.2 <;> cases hf1 : if₁.2 <;> simp [optIntervalUnion, ht1, hf1] at h1
        cases ht2 : it₂.2 <;> cases hf2 : if₂.2 <;> simp [optIntervalUnion, ht2, hf2] at h2
        have := hitHi _ _ ht1 ht2; have := hifHi _ _ hf1 hf2; omega
      · intro lo₁ hi₁ h1 h2
        cases ht1 : it₁.1 <;> cases hf1 : if₁.1 <;> simp [optIntervalUnion, ht1, hf1] at h1
        cases ht2 : it₁.2 <;> cases hf2 : if₁.2 <;> simp [optIntervalUnion, ht2, hf2] at h2
        have := hitOrd _ _ ht1 ht2; have := hifOrd _ _ hf1 hf2; omega
  | .intrinsic fn args, r₂, hp, hnb, hRel, hr₂ => by
    have hUseEq := exprUsesVarPred_congr hDom (.intrinsic fn args)
    unfold evalExprBounds at hr₂; unfold rawBoundsOfExpr; rw [hUseEq]
    by_cases hUse : (!exprUsesVarPred (fun v => (concDimBounds v).isSome) (.intrinsic fn args)) = true
    · simp only [hUse, ↓reduceIte, bind, Except.bind] at hr₂ ⊢
      cases he : evalPureInt fnEnv ρ (.intrinsic fn args) with | error err => simp [he] at hr₂ | ok v =>
      simp only [he, Except.ok.injEq] at hr₂; subst hr₂
      exact ⟨(some v, some v), (evalPureInterval_iff ..).mpr ⟨he, he⟩, rfl, rfl, by simp, by simp, by simp⟩
    · simp only [hUse, Bool.false_eq_true, ↓reduceIte] at hr₂ ⊢
      cases fn with
      | abs =>
        cases args with
        | cons a? rest =>
          cases a? with
          | some a =>
            cases rest with
            | nil =>
              simp only [isPureExpr, isPureIntrinsic, isPureExprOptList, Bool.true_and, Bool.and_true] at hp
              simp only [exprHasNoBufField, exprHasNoBufFieldOptList, Bool.and_true] at hnb
              simp only [bind, Except.bind] at hr₂
              cases ha : evalExprBounds fnEnv ρ concDimBounds a with | error err => simp [ha] at hr₂ | ok ia₂ =>
              simp only [ha] at hr₂
              have haSafe := rawBoundsOfExpr_safe hDimSafe a hp hnb (fun _ _ _ => trivial)
              obtain ⟨ia₁, hia₁, hiaS1, hiaS2, hiaLo, hiaHi, hiaOrd⟩ :=
                rawBoundsOfExpr_mono hDom hDimSafe a hp hnb
                  (fun v ivE ivC hv => hRel v ivE ivC (by simp [exprUsesVarPred, exprUsesVarPredOptList, hv])) ha
              have hia' := (evalPureInterval_iff ..).mp hia₁
              rcases ia₁ with ⟨ia1_1, ia1_2⟩; rcases ia₂ with ⟨ia2_1, ia2_2⟩
              cases h1 : (rawBoundsOfExpr symDimBounds a).min with
              | none =>
                simp only [h1] at hia' ⊢
                cases ia1_1 with | some _ => exact absurd hia'.1 id | none =>
                cases ia2_1 with | some _ => simp at hiaS1 | none =>
                simp only [Except.ok.injEq] at hr₂; subst hr₂
                exact ⟨(some 0, none), (evalPureInterval_iff ..).mpr ⟨evalPureInt_const .., trivial⟩,
                  rfl, rfl, by simp, by simp, by simp⟩
              | some loA =>
              cases h2 : (rawBoundsOfExpr symDimBounds a).max with
              | none =>
                simp only [h1, h2] at hia' ⊢
                cases ia1_2 with | some _ => exact absurd hia'.2 id | none =>
                cases ia2_2 with | some _ => simp at hiaS2 | none =>
                simp only [Except.ok.injEq] at hr₂; subst hr₂
                exact ⟨(some 0, none), (evalPureInterval_iff ..).mpr ⟨evalPureInt_const .., trivial⟩,
                  rfl, rfl, by simp, by simp, by simp⟩
              | some hiA =>
              simp only [h1, h2] at hia' ⊢
              cases ia1_1 with | none => exact absurd hia'.1 id | some nlo =>
              cases ia1_2 with | none => exact absurd hia'.2 id | some nhi =>
              cases ia2_1 with | none => simp at hiaS1 | some lo2 =>
              cases ia2_2 with | none => simp at hiaS2 | some hi2 =>
              simp only [Except.ok.injEq] at hr₂; subst hr₂
              have hneg := evalPureInt_binOp (op := .sub) (haSafe.1 loA h1).1 (evalPureInt_const fnEnv ρ 0) hia'.1
              have hmax := evalPureInt_binOp (op := .max) (haSafe.2 hiA h2).1 hneg hia'.2
              have := hiaLo nlo lo2 rfl rfl; have := hiaHi nhi hi2 rfl rfl; have := hiaOrd nlo nhi rfl rfl
              refine ⟨(some 0, some (max (-nlo) nhi)),
                (evalPureInterval_iff ..).mpr ⟨evalPureInt_const .., by simpa [Expr.max, Expr.sub, evalIntBinOp] using hmax⟩,
                rfl, rfl,
                fun _ _ hA hB => by simp at hA hB; omega,
                fun _ _ hA hB => by simp at hA hB; omega,
                fun _ _ hA hB => by simp at hA hB; omega⟩
            | cons _ _ =>
              simp only [Except.ok.injEq] at hr₂; subst hr₂
              exact ⟨(none, none), (evalPureInterval_iff ..).mpr ⟨trivial, trivial⟩, rfl, rfl, by simp, by simp, by simp⟩
          | none =>
            simp only [Except.ok.injEq] at hr₂; subst hr₂
            exact ⟨(none, none), (evalPureInterval_iff ..).mpr ⟨trivial, trivial⟩, rfl, rfl, by simp, by simp, by simp⟩
        | nil =>
          simp only [Except.ok.injEq] at hr₂; subst hr₂
          exact ⟨(none, none), (evalPureInterval_iff ..).mpr ⟨trivial, trivial⟩, rfl, rfl, by simp, by simp, by simp⟩
      | _ =>
        simp only [Except.ok.injEq] at hr₂; subst hr₂
        exact ⟨(none, none), (evalPureInterval_iff ..).mpr ⟨trivial, trivial⟩, rfl, rfl, by simp, by simp, by simp⟩
  | .call fnId args, r₂, _, _, _, hr₂ => by
    have hUseEq := exprUsesVarPred_congr hDom (.call fnId args)
    unfold evalExprBounds at hr₂; unfold rawBoundsOfExpr; rw [hUseEq]
    by_cases hUse : (!exprUsesVarPred (fun v => (concDimBounds v).isSome) (.call fnId args)) = true
    · simp only [hUse, ↓reduceIte, bind, Except.bind] at hr₂ ⊢
      cases he : evalPureInt fnEnv ρ (.call fnId args) with | error err => simp [he] at hr₂ | ok v =>
      simp only [he, Except.ok.injEq] at hr₂; subst hr₂
      exact ⟨(some v, some v), (evalPureInterval_iff ..).mpr ⟨he, he⟩, rfl, rfl, by simp, by simp, by simp⟩
    · simp only [hUse, Bool.false_eq_true, ↓reduceIte, Except.ok.injEq] at hr₂ ⊢
      subst hr₂
      exact ⟨(none, none), (evalPureInterval_iff ..).mpr ⟨trivial, trivial⟩, rfl, rfl, by simp, by simp, by simp⟩
termination_by e => sizeOf e

/-! ### Sanitization Preservation of `Correctness.evalExprBounds` -/

theorem sanitizeLets_locals_sub {san san' : Sanitizer} {locals locals' : List Var} :
    ∀ {lets lets' : List (Var × Expr)},
      sanitizeLets san locals lets = .ok (lets', locals', san') →
      ∀ v ∈ locals, v ∈ locals'
  | [], _, h, v, hv => by
    simp only [sanitizeLets, Except.ok.injEq, Prod.mk.injEq] at h
    rcases h with ⟨_, rfl, _⟩; exact hv
  | (sym, rhs) :: rest, _, h, v, hv => by
    simp only [sanitizeLets] at h
    split at h
    · simp at h
    · split at h
      · simp at h
      · simp only [bind, Except.bind] at h
        cases hr : sanitizeExpr san locals rhs with
        | error err => simp [hr] at h
        | ok pr =>
          rcases pr with ⟨_, sR⟩; simp only [hr] at h
          cases hrest : sanitizeLets sR (sym :: locals) rest with
          | error err => simp [hrest] at h
          | ok pt =>
            rcases pt with ⟨_, locT, sT⟩
            simp only [hrest, Except.ok.injEq, Prod.mk.injEq] at h
            rcases h with ⟨_, rfl, _⟩
            exact sanitizeLets_locals_sub hrest v (List.mem_cons_of_mem _ hv)

mutual

/-- Sanitizing an expression preserves `exprUsesVarPred p` whenever every variable satisfying `p`
    lies in `locals` (with `v.id < san.initVarId` and `v ∉ san.externalSyms`). -/
theorem sanitizeExpr_usesVarPred_eq {san san' : Sanitizer} {locals : List Var} {p : Var → Bool}
    (hwf : san.WellFormed)
    (hpLoc : ∀ v, p v = true → v ∈ locals ∧ v.id < san.initVarId ∧ v ∉ san.externalSyms) :
    ∀ (e : Expr) {e' : Expr},
      (∀ v, exprMentionsVar v e = true → v.id < san.initVarId) →
      sanitizeExpr san locals e = .ok (e', san') →
      exprUsesVarPred p e' = exprUsesVarPred p e
  | .var sym, e', _, h => by
    simp only [sanitizeExpr] at h
    split at h
    · simp at h
    · simp only [Except.ok.injEq, Prod.mk.injEq] at h; rcases h with ⟨rfl, rfl⟩; rfl
  | .bufField _ _, e', _, h => by
    simp only [sanitizeExpr] at h
    split at h
    · simp only [Except.ok.injEq, Prod.mk.injEq] at h; rcases h with ⟨rfl, rfl⟩
      simp only [Sanitizer.addReplacement, exprUsesVarPred]
      cases hp : p ⟨san.nextVarId⟩ with
      | false => rfl
      | true =>
        have hlt := (hpLoc ⟨san.nextVarId⟩ hp).2.1
        have := hwf.init_le; simp at hlt; omega
    · simp at h
  | .const _, e', _, h => by
    simp only [sanitizeExpr, Except.ok.injEq, Prod.mk.injEq] at h; rcases h with ⟨rfl, rfl⟩; rfl
  | .constBuf _, e', _, h => by
    simp only [sanitizeExpr, Except.ok.injEq, Prod.mk.injEq] at h; rcases h with ⟨rfl, rfl⟩; rfl
  | .letE lets body, e', heVars, h => by
    simp only [sanitizeExpr, bind, Except.bind] at h
    cases h1 : sanitizeLets san locals lets with
    | error err => simp [h1] at h
    | ok p₁ =>
      rcases p₁ with ⟨lets', locals', san₁⟩; simp only [h1] at h
      cases h2 : sanitizeExpr san₁ locals' body with
      | error err => simp [h2] at h
      | ok p₂ =>
        rcases p₂ with ⟨body', san₂⟩
        simp only [h2, Except.ok.injEq, Prod.mk.injEq] at h; rcases h with ⟨rfl, rfl⟩
        obtain ⟨hwf₁, hext₁, _, _, _⟩ :=
          sanitizeLets_props lets hwf (fun v hv => heVars v (by simp [exprMentionsVar, hv])) h1
        have hL := sanitizeLets_usesVarPred_eq hwf hpLoc lets
          (fun v hv => heVars v (by simp [exprMentionsVar, hv])) h1
        have hpLoc₁ : ∀ v, p v = true → v ∈ locals' ∧ v.id < san₁.initVarId ∧ v ∉ san₁.externalSyms := by
          intro v hv
          obtain ⟨hl, hlt, hne⟩ := hpLoc v hv
          exact ⟨sanitizeLets_locals_sub h1 v hl, hext₁.init_eq ▸ hlt, hext₁.ext_eq ▸ hne⟩
        have hB := sanitizeExpr_usesVarPred_eq hwf₁ hpLoc₁ body
          (fun v hv => hext₁.init_eq ▸ heVars v (by simp [exprMentionsVar, hv])) h2
        simp [exprUsesVarPred, hL, hB]
  | .binOp _ a b, e', heVars, h => by
    simp only [sanitizeExpr, bind, Except.bind] at h
    cases h1 : sanitizeExpr san locals a with
    | error err => simp [h1] at h
    | ok p₁ =>
      rcases p₁ with ⟨a', san₁⟩; simp only [h1] at h
      cases h2 : sanitizeExpr san₁ locals b with
      | error err => simp [h2] at h
      | ok p₂ =>
        rcases p₂ with ⟨b', san₂⟩
        simp only [h2, Except.ok.injEq, Prod.mk.injEq] at h; rcases h with ⟨rfl, rfl⟩
        obtain ⟨hwf₁, hext₁, _, _, _⟩ :=
          sanitizeExpr_props a hwf (fun v hv => heVars v (by simp [exprMentionsVar, hv])) h1
        have ha := sanitizeExpr_usesVarPred_eq hwf hpLoc a
          (fun v hv => heVars v (by simp [exprMentionsVar, hv])) h1
        have hb := sanitizeExpr_usesVarPred_eq hwf₁
          (fun v hv => by obtain ⟨hl, hlt, hne⟩ := hpLoc v hv; exact ⟨hl, hext₁.init_eq ▸ hlt, hext₁.ext_eq ▸ hne⟩)
          b (fun v hv => hext₁.init_eq ▸ heVars v (by simp [exprMentionsVar, hv])) h2
        simp [exprUsesVarPred, ha, hb]
  | .not a, e', heVars, h => by
    simp only [sanitizeExpr, bind, Except.bind] at h
    cases h1 : sanitizeExpr san locals a with
    | error err => simp [h1] at h
    | ok p₁ =>
      rcases p₁ with ⟨a', san₁⟩
      simp only [h1, Except.ok.injEq, Prod.mk.injEq] at h; rcases h with ⟨rfl, rfl⟩
      have ha := sanitizeExpr_usesVarPred_eq hwf hpLoc a heVars h1
      exact ha
  | .select c t f, e', heVars, h => by
    simp only [sanitizeExpr, bind, Except.bind] at h
    cases h1 : sanitizeExpr san locals c with
    | error err => simp [h1] at h
    | ok p₁ =>
      rcases p₁ with ⟨c', san₁⟩; simp only [h1] at h
      cases h2 : sanitizeExpr san₁ locals t with
      | error err => simp [h2] at h
      | ok p₂ =>
        rcases p₂ with ⟨t', san₂⟩; simp only [h2] at h
        cases h3 : sanitizeExpr san₂ locals f with
        | error err => simp [h3] at h
        | ok p₃ =>
          rcases p₃ with ⟨f', san₃⟩
          simp only [h3, Except.ok.injEq, Prod.mk.injEq] at h; rcases h with ⟨rfl, rfl⟩
          obtain ⟨hwf₁, hext₁, _, _, _⟩ :=
            sanitizeExpr_props c hwf (fun v hv => heVars v (by simp [exprMentionsVar, hv])) h1
          obtain ⟨hwf₂, hext₂, _, _, _⟩ :=
            sanitizeExpr_props t hwf₁ (fun v hv => hext₁.init_eq ▸ heVars v (by simp [exprMentionsVar, hv])) h2
          have hc := sanitizeExpr_usesVarPred_eq hwf hpLoc c
            (fun v hv => heVars v (by simp [exprMentionsVar, hv])) h1
          have ht := sanitizeExpr_usesVarPred_eq hwf₁
            (fun v hv => by obtain ⟨hl, hlt, hne⟩ := hpLoc v hv; exact ⟨hl, hext₁.init_eq ▸ hlt, hext₁.ext_eq ▸ hne⟩)
            t (fun v hv => hext₁.init_eq ▸ heVars v (by simp [exprMentionsVar, hv])) h2
          have hf := sanitizeExpr_usesVarPred_eq hwf₂
            (fun v hv => by obtain ⟨hl, hlt, hne⟩ := hpLoc v hv; exact ⟨hl, (hext₁.trans hext₂).init_eq ▸ hlt, (hext₁.trans hext₂).ext_eq ▸ hne⟩)
            f (fun v hv => (hext₁.trans hext₂).init_eq ▸ heVars v (by simp [exprMentionsVar, hv])) h3
          simp [exprUsesVarPred, hc, ht, hf]
  | .call _ args, e', heVars, h => by
    simp only [sanitizeExpr, bind, Except.bind] at h
    cases h1 : sanitizeExprList san locals args with
    | error err => simp [h1] at h
    | ok p₁ =>
      rcases p₁ with ⟨args', san₁⟩
      simp only [h1, Except.ok.injEq, Prod.mk.injEq] at h; rcases h with ⟨rfl, rfl⟩
      have hargs := sanitizeExprList_usesVarPred_eq hwf hpLoc args heVars h1
      exact hargs
  | .intrinsic fn args, e', heVars, h => by
    cases fn with
    | bufferAt =>
      cases args with
      | nil => simp [sanitizeExpr] at h
      | cons hd rest =>
        cases hd with
        | none => simp [sanitizeExpr] at h
        | some a =>
          cases a with
          | var sym =>
            simp only [sanitizeExpr] at h
            split at h
            · rename_i hExtSym
              split at h
              · simp at h
              · rename_i hNoLoc
                simp only [bind, Except.bind] at h
                cases h1 : sanitizeOptExprList san locals rest with
                | error err => simp [h1] at h
                | ok p₁ =>
                  rcases p₁ with ⟨coordArgs', san₁⟩
                  simp only [h1, Except.ok.injEq, Prod.mk.injEq] at h; rcases h with ⟨rfl, rfl⟩
                  obtain ⟨hwf₁, hext₁, _, _, _⟩ :=
                    sanitizeOptExprList_props rest hwf
                      (fun v hv => heVars v (by simp [exprMentionsVar, exprMentionsVarOptList, hv])) h1
                  have hLhs : exprUsesVarPred p (.var ⟨san₁.nextVarId⟩) = false := by
                    simp only [exprUsesVarPred]
                    cases hp : p ⟨san₁.nextVarId⟩ with
                    | false => rfl
                    | true =>
                      have hlt := (hpLoc ⟨san₁.nextVarId⟩ hp).2.1
                      have := hext₁.init_eq; have := hwf₁.init_le; simp at hlt; omega
                  have hSymFalse : p sym = false := by
                    cases hp : p sym with
                    | false => rfl
                    | true => exact absurd hExtSym (hpLoc sym hp).2.2
                  have hRestFalse : exprUsesVarPredOptList p rest = false := by
                    cases hu : exprUsesVarPredOptList p rest with
                    | false => rfl
                    | true =>
                      obtain ⟨v, hpv, hmv⟩ := exprUsesVarPredOptList_imp_mentionsVar rest hu
                      have hvLoc : v ∈ locals := (hpLoc v hpv).1
                      have hAny : optListMentionsAny locals rest = true :=
                        List.any_eq_true.mpr ⟨v, hvLoc, hmv⟩
                      simp [hAny] at hNoLoc
                  simp [Sanitizer.addReplacement, exprUsesVarPred, exprUsesVarPredOptList,
                    hSymFalse, hRestFalse]
                  exact hLhs
            · simp at h
          | _ => simp [sanitizeExpr] at h
    | bufferSizeBytes | validateBuffer =>
      cases args with
      | nil => simp [sanitizeExpr] at h
      | cons hd rest =>
        cases hd with
        | none => simp [sanitizeExpr] at h
        | some a =>
          cases a with
          | var sym =>
            cases rest with
            | nil =>
              simp only [sanitizeExpr] at h
              split at h
              · rename_i hExtSym
                simp only [Except.ok.injEq, Prod.mk.injEq] at h; rcases h with ⟨rfl, rfl⟩
                have hSymFalse : p sym = false := by
                  cases hp : p sym with
                  | false => rfl
                  | true => exact absurd hExtSym (hpLoc sym hp).2.2
                have hGvFalse : p ⟨san.nextVarId⟩ = false := by
                  cases hp : p ⟨san.nextVarId⟩ with
                  | false => rfl
                  | true =>
                    have hlt := (hpLoc ⟨san.nextVarId⟩ hp).2.1
                    have := hwf.init_le; simp at hlt; omega
                simp [Sanitizer.addReplacement, exprUsesVarPred, exprUsesVarPredOptList, hSymFalse, hGvFalse]
              · simp at h
            | cons _ _ => simp [sanitizeExpr] at h
          | _ => simp [sanitizeExpr] at h
    | abs | andThen | orElse =>
      simp only [sanitizeExpr, isPureIntrinsic, ↓reduceIte, bind, Except.bind] at h
      cases h1 : sanitizeOptExprList san locals args with
      | error err => simp [h1] at h
      | ok p₁ =>
        rcases p₁ with ⟨args', san₁⟩
        simp only [h1, Except.ok.injEq, Prod.mk.injEq] at h; rcases h with ⟨rfl, rfl⟩
        have hargs := sanitizeOptExprList_usesVarPred_eq hwf hpLoc args heVars h1
        exact hargs
    | free | traceBegin | traceEnd | semaphoreInit | semaphoreSignal | semaphoreWait | waitFor =>
      simp [sanitizeExpr, isPureIntrinsic] at h
termination_by e => sizeOf e

theorem sanitizeLets_usesVarPred_eq {san san' : Sanitizer} {locals locals' : List Var} {p : Var → Bool}
    (hwf : san.WellFormed)
    (hpLoc : ∀ v, p v = true → v ∈ locals ∧ v.id < san.initVarId ∧ v ∉ san.externalSyms) :
    ∀ (lets : List (Var × Expr)) {lets' : List (Var × Expr)},
      (∀ v, exprMentionsVarLets v lets = true → v.id < san.initVarId) →
      sanitizeLets san locals lets = .ok (lets', locals', san') →
      exprUsesVarPredLets p lets' = exprUsesVarPredLets p lets
  | [], lets', _, h => by
    simp only [sanitizeLets, Except.ok.injEq, Prod.mk.injEq] at h; rcases h with ⟨rfl, rfl, rfl⟩; rfl
  | (sym, rhs) :: rest, lets', heVars, h => by
    simp only [sanitizeLets] at h
    split at h
    · simp at h
    · split at h
      · simp at h
      · simp only [bind, Except.bind] at h
        cases h1 : sanitizeExpr san locals rhs with
        | error err => simp [h1] at h
        | ok p₁ =>
          rcases p₁ with ⟨rhs', san₁⟩; simp only [h1] at h
          cases h2 : sanitizeLets san₁ (sym :: locals) rest with
          | error err => simp [h2] at h
          | ok p₂ =>
            rcases p₂ with ⟨rest', locals'', san₂⟩
            simp only [h2, Except.ok.injEq, Prod.mk.injEq] at h; rcases h with ⟨rfl, rfl, rfl⟩
            obtain ⟨hwf₁, hext₁, _, _, _⟩ :=
              sanitizeExpr_props rhs hwf (fun v hv => heVars v (by simp [exprMentionsVarLets, hv])) h1
            have hr := sanitizeExpr_usesVarPred_eq hwf hpLoc rhs
              (fun v hv => heVars v (by simp [exprMentionsVarLets, hv])) h1
            have hpLoc₁ : ∀ v, p v = true → v ∈ sym :: locals ∧ v.id < san₁.initVarId ∧ v ∉ san₁.externalSyms := by
              intro v hv
              obtain ⟨hl, hlt, hne⟩ := hpLoc v hv
              exact ⟨List.mem_cons_of_mem _ hl, hext₁.init_eq ▸ hlt, hext₁.ext_eq ▸ hne⟩
            have hrest := sanitizeLets_usesVarPred_eq hwf₁ hpLoc₁ rest
              (fun v hv => hext₁.init_eq ▸ heVars v (by simp [exprMentionsVarLets, hv])) h2
            simp [exprUsesVarPredLets, hr, hrest]
termination_by lets => sizeOf lets

theorem sanitizeOptExprList_usesVarPred_eq {san san' : Sanitizer} {locals : List Var} {p : Var → Bool}
    (hwf : san.WellFormed)
    (hpLoc : ∀ v, p v = true → v ∈ locals ∧ v.id < san.initVarId ∧ v ∉ san.externalSyms) :
    ∀ (args : List (Option Expr)) {args' : List (Option Expr)},
      (∀ v, exprMentionsVarOptList v args = true → v.id < san.initVarId) →
      sanitizeOptExprList san locals args = .ok (args', san') →
      exprUsesVarPredOptList p args' = exprUsesVarPredOptList p args
  | [], args', _, h => by
    simp only [sanitizeOptExprList, Except.ok.injEq, Prod.mk.injEq] at h; rcases h with ⟨rfl, rfl⟩; rfl
  | none :: rest, args', heVars, h => by
    simp only [sanitizeOptExprList, bind, Except.bind] at h
    cases h1 : sanitizeOptExprList san locals rest with
    | error err => simp [h1] at h
    | ok p₁ =>
      rcases p₁ with ⟨rest', san₁⟩
      simp only [h1, Except.ok.injEq, Prod.mk.injEq] at h; rcases h with ⟨rfl, rfl⟩
      have hr := sanitizeOptExprList_usesVarPred_eq hwf hpLoc rest heVars h1
      exact hr
  | some a :: rest, args', heVars, h => by
    simp only [sanitizeOptExprList, bind, Except.bind] at h
    cases h1 : sanitizeExpr san locals a with
    | error err => simp [h1] at h
    | ok p₁ =>
      rcases p₁ with ⟨a', san₁⟩; simp only [h1] at h
      cases h2 : sanitizeOptExprList san₁ locals rest with
      | error err => simp [h2] at h
      | ok p₂ =>
        rcases p₂ with ⟨rest', san₂⟩
        simp only [h2, Except.ok.injEq, Prod.mk.injEq] at h; rcases h with ⟨rfl, rfl⟩
        obtain ⟨hwf₁, hext₁, _, _, _⟩ :=
          sanitizeExpr_props a hwf (fun v hv => heVars v (by simp [exprMentionsVarOptList, hv])) h1
        have ha := sanitizeExpr_usesVarPred_eq hwf hpLoc a
          (fun v hv => heVars v (by simp [exprMentionsVarOptList, hv])) h1
        have hr := sanitizeOptExprList_usesVarPred_eq hwf₁
          (fun v hv => by obtain ⟨hl, hlt, hne⟩ := hpLoc v hv; exact ⟨hl, hext₁.init_eq ▸ hlt, hext₁.ext_eq ▸ hne⟩)
          rest (fun v hv => hext₁.init_eq ▸ heVars v (by simp [exprMentionsVarOptList, hv])) h2
        simp [exprUsesVarPredOptList, ha, hr]
termination_by args => sizeOf args

theorem sanitizeExprList_usesVarPred_eq {san san' : Sanitizer} {locals : List Var} {p : Var → Bool}
    (hwf : san.WellFormed)
    (hpLoc : ∀ v, p v = true → v ∈ locals ∧ v.id < san.initVarId ∧ v ∉ san.externalSyms) :
    ∀ (args : List Expr) {args' : List Expr},
      (∀ v, exprMentionsVarList v args = true → v.id < san.initVarId) →
      sanitizeExprList san locals args = .ok (args', san') →
      exprUsesVarPredList p args' = exprUsesVarPredList p args
  | [], args', _, h => by
    simp only [sanitizeExprList, Except.ok.injEq, Prod.mk.injEq] at h; rcases h with ⟨rfl, rfl⟩; rfl
  | a :: rest, args', heVars, h => by
    simp only [sanitizeExprList, bind, Except.bind] at h
    cases h1 : sanitizeExpr san locals a with
    | error err => simp [h1] at h
    | ok p₁ =>
      rcases p₁ with ⟨a', san₁⟩; simp only [h1] at h
      cases h2 : sanitizeExprList san₁ locals rest with
      | error err => simp [h2] at h
      | ok p₂ =>
        rcases p₂ with ⟨rest', san₂⟩
        simp only [h2, Except.ok.injEq, Prod.mk.injEq] at h; rcases h with ⟨rfl, rfl⟩
        obtain ⟨hwf₁, hext₁, _, _, _⟩ :=
          sanitizeExpr_props a hwf (fun v hv => heVars v (by simp [exprMentionsVarList, hv])) h1
        have ha := sanitizeExpr_usesVarPred_eq hwf hpLoc a
          (fun v hv => heVars v (by simp [exprMentionsVarList, hv])) h1
        have hr := sanitizeExprList_usesVarPred_eq hwf₁
          (fun v hv => by obtain ⟨hl, hlt, hne⟩ := hpLoc v hv; exact ⟨hl, hext₁.init_eq ▸ hlt, hext₁.ext_eq ▸ hne⟩)
          rest (fun v hv => hext₁.init_eq ▸ heVars v (by simp [exprMentionsVarList, hv])) h2
        simp [exprUsesVarPredList, ha, hr]
termination_by args => sizeOf args

end

/-- `sanitizeExpr` produces `.const c` only when its input was already `.const c`. -/
theorem sanitizeExpr_eq_const_imp {san san' : Sanitizer} {locals : List Var} {b : Expr} {c : Int}
    (h : sanitizeExpr san locals b = .ok (.const c, san')) : b = .const c := by
  cases b with
  | const k =>
    simp only [sanitizeExpr, Except.ok.injEq, Prod.mk.injEq, Expr.const.injEq] at h
    rw [h.1]
  | var _ => simp only [sanitizeExpr] at h; split at h <;> simp at h
  | bufField _ _ => simp only [sanitizeExpr] at h; split at h <;> simp [Sanitizer.addReplacement] at h
  | constBuf _ => simp [sanitizeExpr] at h
  | letE lets body =>
    simp only [sanitizeExpr, bind, Except.bind] at h
    cases h1 : sanitizeLets san locals lets with | error _ => simp [h1] at h | ok p₁ =>
    rcases p₁ with ⟨lets', locals', san₁⟩; simp only [h1] at h
    cases h2 : sanitizeExpr san₁ locals' body <;> simp [h2] at h
  | binOp _ a b =>
    simp only [sanitizeExpr, bind, Except.bind] at h
    cases h1 : sanitizeExpr san locals a with | error _ => simp [h1] at h | ok p₁ =>
    rcases p₁ with ⟨a', san₁⟩; simp only [h1] at h
    cases h2 : sanitizeExpr san₁ locals b <;> simp [h2] at h
  | not a =>
    simp only [sanitizeExpr, bind, Except.bind] at h
    cases h1 : sanitizeExpr san locals a <;> simp [h1] at h
  | select c0 t f =>
    simp only [sanitizeExpr, bind, Except.bind] at h
    cases h1 : sanitizeExpr san locals c0 with | error _ => simp [h1] at h | ok p₁ =>
    rcases p₁ with ⟨c', san₁⟩; simp only [h1] at h
    cases h2 : sanitizeExpr san₁ locals t with | error _ => simp [h2] at h | ok p₂ =>
    rcases p₂ with ⟨t', san₂⟩; simp only [h2] at h
    cases h3 : sanitizeExpr san₂ locals f <;> simp [h3] at h
  | call _ args =>
    simp only [sanitizeExpr, bind, Except.bind] at h
    cases h1 : sanitizeExprList san locals args <;> simp [h1] at h
  | intrinsic fn args =>
    cases fn with
    | bufferAt =>
      cases args with | nil => simp [sanitizeExpr] at h | cons hd rest =>
      cases hd with | none => simp [sanitizeExpr] at h | some a =>
      cases a with
      | var sym =>
        simp only [sanitizeExpr] at h
        split at h
        · split at h
          · simp at h
          · simp only [bind, Except.bind] at h
            cases h1 : sanitizeOptExprList san locals rest <;> simp [h1, Sanitizer.addReplacement] at h
        · simp at h
      | _ => simp [sanitizeExpr] at h
    | bufferSizeBytes | validateBuffer =>
      cases args with | nil => simp [sanitizeExpr] at h | cons hd rest =>
      cases hd with | none => simp [sanitizeExpr] at h | some a =>
      cases a with
      | var sym =>
        cases rest with
        | nil => simp only [sanitizeExpr] at h; split at h <;> simp [Sanitizer.addReplacement] at h
        | cons _ _ => simp [sanitizeExpr] at h
      | _ => simp [sanitizeExpr] at h
    | abs | andThen | orElse =>
      simp only [sanitizeExpr, isPureIntrinsic, ↓reduceIte, bind, Except.bind] at h
      cases h1 : sanitizeOptExprList san locals args <;> simp [h1] at h
    | free | traceBegin | traceEnd | semaphoreInit | semaphoreSignal | semaphoreWait | waitFor =>
      simp [sanitizeExpr, isPureIntrinsic] at h

/-- Sanitizing an expression preserves `Correctness.evalExprBounds` between `curEnv` and `rootEnv`. -/
theorem sanitizeExpr_evalExprBounds_eq {fnEnv : PureExprEnv}
    {san san' sanFull : Sanitizer} {locals : List Var}
    {rootEnv sanEnv curEnv : Env} {dimBounds : Var → Option Interval}
    (hwf : san.WellFormed) (hExt : san'.Extends sanFull)
    (hs : sanFull.EnvSoundAt fnEnv locals rootEnv sanEnv curEnv)
    (hDimLoc : ∀ v, (dimBounds v).isSome = true → v ∈ locals ∧ v.id < san.initVarId ∧ v ∉ san.externalSyms) :
    ∀ (e : Expr) {e' : Expr},
      (∀ v, exprMentionsVar v e = true → v.id < san.initVarId) →
      sanitizeExpr san locals e = .ok (e', san') →
      evalExprBounds fnEnv curEnv dimBounds e' = evalExprBounds fnEnv rootEnv dimBounds e
  | .var sym, e', heVars, h => by
    simp only [sanitizeExpr] at h
    split at h
    · simp at h
    · rename_i hnot
      simp only [Except.ok.injEq, Prod.mk.injEq] at h; rcases h with ⟨rfl, rfl⟩
      unfold evalExprBounds
      have heq := sanitizeExpr_evalPureInt_eq hwf hExt hs (e := .var sym) (e' := .var sym) heVars (by simp [sanitizeExpr, hnot])
      split
      · simp [bind, Except.bind, heq]
      · cases dimBounds sym <;> simp [bind, Except.bind, heq]
  | .bufField sym field, e', heVars, h => by
    have hUse := sanitizeExpr_usesVarPred_eq hwf hDimLoc (.bufField sym field) heVars h
    have hF : exprUsesVarPred (fun v => (dimBounds v).isSome) (.bufField sym field) = false := rfl
    have hF' : exprUsesVarPred (fun v => (dimBounds v).isSome) e' = false := hUse.trans hF
    unfold evalExprBounds
    simp only [hF, hF', Bool.not_false, ↓reduceIte, bind, Except.bind]
    rw [sanitizeExpr_evalPureInt_eq hwf hExt hs heVars h]
  | .const k, e', _, h => by
    simp only [sanitizeExpr, Except.ok.injEq, Prod.mk.injEq] at h; rcases h with ⟨rfl, rfl⟩
    simp [evalExprBounds, exprUsesVarPred, evalPureInt_const]
  | .constBuf cb, e', _, h => by
    simp only [sanitizeExpr, Except.ok.injEq, Prod.mk.injEq] at h; rcases h with ⟨rfl, rfl⟩
    simp [evalExprBounds, exprUsesVarPred, evalPureInt, evalPureExpr, evalExpr, Except.map]
  | .letE lets body, e', heVars, h => by
    have hUse := sanitizeExpr_usesVarPred_eq hwf hDimLoc (.letE lets body) heVars h
    by_cases hu : exprUsesVarPred (fun v => (dimBounds v).isSome) (.letE lets body) = true
    · have hu' : exprUsesVarPred (fun v => (dimBounds v).isSome) e' = true := hUse.trans hu
      simp only [sanitizeExpr, bind, Except.bind] at h
      cases h1 : sanitizeLets san locals lets with | error err => simp [h1] at h | ok p₁ =>
      rcases p₁ with ⟨lets', locals', san₁⟩; simp only [h1] at h
      cases h2 : sanitizeExpr san₁ locals' body with | error err => simp [h2] at h | ok p₂ =>
      rcases p₂ with ⟨body', san₂⟩
      simp only [h2, Except.ok.injEq, Prod.mk.injEq] at h; rcases h with ⟨rfl, rfl⟩
      unfold evalExprBounds; simp [hu, hu']
    · have huF : exprUsesVarPred (fun v => (dimBounds v).isSome) (.letE lets body) = false := by
        cases h0 : exprUsesVarPred (fun v => (dimBounds v).isSome) (.letE lets body) <;> simp_all
      have huF' : exprUsesVarPred (fun v => (dimBounds v).isSome) e' = false := hUse.trans huF
      unfold evalExprBounds
      simp only [huF, huF', Bool.not_false, ↓reduceIte, bind, Except.bind]
      rw [sanitizeExpr_evalPureInt_eq hwf hExt hs heVars h]
  | .binOp op a b, e', heVars, h => by
    have hUse := sanitizeExpr_usesVarPred_eq hwf hDimLoc (.binOp op a b) heVars h
    by_cases hu : exprUsesVarPred (fun v => (dimBounds v).isSome) (.binOp op a b) = true
    · have hu' : exprUsesVarPred (fun v => (dimBounds v).isSome) e' = true := hUse.trans hu
      simp only [sanitizeExpr, bind, Except.bind] at h
      cases h1 : sanitizeExpr san locals a with | error err => simp [h1] at h | ok p₁ =>
      rcases p₁ with ⟨a', san₁⟩; simp only [h1] at h
      cases h2 : sanitizeExpr san₁ locals b with | error err => simp [h2] at h | ok p₂ =>
      rcases p₂ with ⟨b', san₂⟩
      simp only [h2, Except.ok.injEq, Prod.mk.injEq] at h; rcases h with ⟨rfl, rfl⟩
      obtain ⟨hwf₁, hext₁, _, _, _⟩ :=
        sanitizeExpr_props a hwf (fun v hv => heVars v (by simp [exprMentionsVar, hv])) h1
      obtain ⟨_, hext₂, _, _, _⟩ :=
        sanitizeExpr_props b hwf₁ (fun v hv => hext₁.init_eq ▸ heVars v (by simp [exprMentionsVar, hv])) h2
      have ha := sanitizeExpr_evalExprBounds_eq hwf (hext₂.trans hExt) hs hDimLoc a
        (fun v hv => heVars v (by simp [exprMentionsVar, hv])) h1
      have hb := sanitizeExpr_evalExprBounds_eq hwf₁ hExt hs
        (fun v hv => by obtain ⟨hl, hlt, hne⟩ := hDimLoc v hv; exact ⟨hl, hext₁.init_eq ▸ hlt, hext₁.ext_eq ▸ hne⟩)
        b (fun v hv => hext₁.init_eq ▸ heVars v (by simp [exprMentionsVar, hv])) h2
      unfold evalExprBounds
      simp only [hu, hu', Bool.not_true, Bool.false_eq_true, ↓reduceIte]
      cases op with
      | add | sub | min | max | mul => simp only [bind, Except.bind, ha, hb]
      | div =>
        cases b with
        | const c =>
          simp only [sanitizeExpr, Except.ok.injEq, Prod.mk.injEq] at h2
          rcases h2 with ⟨rfl, rfl⟩
          by_cases hc : c > 0 <;> simp [hc, bind, Except.bind, ha]
        | _ =>
          cases hb' : b' with
          | const c =>
            subst hb'
            have hEqC := sanitizeExpr_eq_const_imp h2
            simp at hEqC
          | _ => rfl
      | mod =>
        cases b with
        | const c =>
          simp only [sanitizeExpr, Except.ok.injEq, Prod.mk.injEq] at h2
          rcases h2 with ⟨rfl, rfl⟩; rfl
        | _ =>
          cases hb' : b' with
          | const c =>
            subst hb'
            have hEqC := sanitizeExpr_eq_const_imp h2
            simp at hEqC
          | _ => rfl
      | eq | ne | lt | le | and | or => rfl
    · have huF : exprUsesVarPred (fun v => (dimBounds v).isSome) (.binOp op a b) = false := by
        cases h0 : exprUsesVarPred (fun v => (dimBounds v).isSome) (.binOp op a b) <;> simp_all
      have huF' : exprUsesVarPred (fun v => (dimBounds v).isSome) e' = false := hUse.trans huF
      unfold evalExprBounds
      simp only [huF, huF', Bool.not_false, ↓reduceIte, bind, Except.bind]
      rw [sanitizeExpr_evalPureInt_eq hwf hExt hs heVars h]
  | .not a, e', heVars, h => by
    have hUse := sanitizeExpr_usesVarPred_eq hwf hDimLoc (.not a) heVars h
    by_cases hu : exprUsesVarPred (fun v => (dimBounds v).isSome) (.not a) = true
    · have hu' : exprUsesVarPred (fun v => (dimBounds v).isSome) e' = true := hUse.trans hu
      simp only [sanitizeExpr, bind, Except.bind] at h
      cases h1 : sanitizeExpr san locals a with | error err => simp [h1] at h | ok p₁ =>
      rcases p₁ with ⟨a', san₁⟩
      simp only [h1, Except.ok.injEq, Prod.mk.injEq] at h; rcases h with ⟨rfl, rfl⟩
      unfold evalExprBounds; simp [hu, hu']
    · have huF : exprUsesVarPred (fun v => (dimBounds v).isSome) (.not a) = false := by
        cases h0 : exprUsesVarPred (fun v => (dimBounds v).isSome) (.not a) <;> simp_all
      have huF' : exprUsesVarPred (fun v => (dimBounds v).isSome) e' = false := hUse.trans huF
      unfold evalExprBounds
      simp only [huF, huF', Bool.not_false, ↓reduceIte, bind, Except.bind]
      rw [sanitizeExpr_evalPureInt_eq hwf hExt hs heVars h]
  | .select c t f, e', heVars, h => by
    have hUse := sanitizeExpr_usesVarPred_eq hwf hDimLoc (.select c t f) heVars h
    by_cases hu : exprUsesVarPred (fun v => (dimBounds v).isSome) (.select c t f) = true
    · have hu' : exprUsesVarPred (fun v => (dimBounds v).isSome) e' = true := hUse.trans hu
      simp only [sanitizeExpr, bind, Except.bind] at h
      cases h1 : sanitizeExpr san locals c with | error err => simp [h1] at h | ok p₁ =>
      rcases p₁ with ⟨c', san₁⟩; simp only [h1] at h
      cases h2 : sanitizeExpr san₁ locals t with | error err => simp [h2] at h | ok p₂ =>
      rcases p₂ with ⟨t', san₂⟩; simp only [h2] at h
      cases h3 : sanitizeExpr san₂ locals f with | error err => simp [h3] at h | ok p₃ =>
      rcases p₃ with ⟨f', san₃⟩
      simp only [h3, Except.ok.injEq, Prod.mk.injEq] at h; rcases h with ⟨rfl, rfl⟩
      obtain ⟨hwf₁, hext₁, _, _, _⟩ :=
        sanitizeExpr_props c hwf (fun v hv => heVars v (by simp [exprMentionsVar, hv])) h1
      obtain ⟨hwf₂, hext₂, _, _, _⟩ :=
        sanitizeExpr_props t hwf₁ (fun v hv => hext₁.init_eq ▸ heVars v (by simp [exprMentionsVar, hv])) h2
      obtain ⟨_, hext₃, _, _, _⟩ :=
        sanitizeExpr_props f hwf₂ (fun v hv => (hext₁.trans hext₂).init_eq ▸ heVars v (by simp [exprMentionsVar, hv])) h3
      have ht := sanitizeExpr_evalExprBounds_eq hwf₁ (hext₃.trans hExt) hs
        (fun v hv => by obtain ⟨hl, hlt, hne⟩ := hDimLoc v hv; exact ⟨hl, hext₁.init_eq ▸ hlt, hext₁.ext_eq ▸ hne⟩)
        t (fun v hv => hext₁.init_eq ▸ heVars v (by simp [exprMentionsVar, hv])) h2
      have hf := sanitizeExpr_evalExprBounds_eq hwf₂ hExt hs
        (fun v hv => by obtain ⟨hl, hlt, hne⟩ := hDimLoc v hv; exact ⟨hl, (hext₁.trans hext₂).init_eq ▸ hlt, (hext₁.trans hext₂).ext_eq ▸ hne⟩)
        f (fun v hv => (hext₁.trans hext₂).init_eq ▸ heVars v (by simp [exprMentionsVar, hv])) h3
      unfold evalExprBounds
      simp only [hu, hu', Bool.not_true, Bool.false_eq_true, ↓reduceIte, bind, Except.bind, ht, hf]
    · have huF : exprUsesVarPred (fun v => (dimBounds v).isSome) (.select c t f) = false := by
        cases h0 : exprUsesVarPred (fun v => (dimBounds v).isSome) (.select c t f) <;> simp_all
      have huF' : exprUsesVarPred (fun v => (dimBounds v).isSome) e' = false := hUse.trans huF
      unfold evalExprBounds
      simp only [huF, huF', Bool.not_false, ↓reduceIte, bind, Except.bind]
      rw [sanitizeExpr_evalPureInt_eq hwf hExt hs heVars h]
  | .call fnId args, e', heVars, h => by
    have hUse := sanitizeExpr_usesVarPred_eq hwf hDimLoc (.call fnId args) heVars h
    by_cases hu : exprUsesVarPred (fun v => (dimBounds v).isSome) (.call fnId args) = true
    · have hu' : exprUsesVarPred (fun v => (dimBounds v).isSome) e' = true := hUse.trans hu
      simp only [sanitizeExpr, bind, Except.bind] at h
      cases h1 : sanitizeExprList san locals args with | error err => simp [h1] at h | ok p₁ =>
      rcases p₁ with ⟨args', san₁⟩
      simp only [h1, Except.ok.injEq, Prod.mk.injEq] at h; rcases h with ⟨rfl, rfl⟩
      unfold evalExprBounds; simp [hu, hu']
    · have huF : exprUsesVarPred (fun v => (dimBounds v).isSome) (.call fnId args) = false := by
        cases h0 : exprUsesVarPred (fun v => (dimBounds v).isSome) (.call fnId args) <;> simp_all
      have huF' : exprUsesVarPred (fun v => (dimBounds v).isSome) e' = false := hUse.trans huF
      unfold evalExprBounds
      simp only [huF, huF', Bool.not_false, ↓reduceIte, bind, Except.bind]
      rw [sanitizeExpr_evalPureInt_eq hwf hExt hs heVars h]
  | .intrinsic fn args, e', heVars, h => by
    have hUse := sanitizeExpr_usesVarPred_eq hwf hDimLoc (.intrinsic fn args) heVars h
    by_cases hu : exprUsesVarPred (fun v => (dimBounds v).isSome) (.intrinsic fn args) = true
    · have hu' : exprUsesVarPred (fun v => (dimBounds v).isSome) e' = true := hUse.trans hu
      cases fn with
      | abs =>
        simp only [sanitizeExpr, isPureIntrinsic, ↓reduceIte, bind, Except.bind] at h
        cases h1 : sanitizeOptExprList san locals args with | error err => simp [h1] at h | ok p₁ =>
        rcases p₁ with ⟨args', san₁⟩
        simp only [h1, Except.ok.injEq, Prod.mk.injEq] at h; rcases h with ⟨rfl, rfl⟩
        unfold evalExprBounds
        simp only [hu, hu', Bool.not_true, Bool.false_eq_true, ↓reduceIte]
        cases args with
        | nil =>
          simp only [sanitizeOptExprList, Except.ok.injEq, Prod.mk.injEq] at h1; rcases h1 with ⟨rfl, rfl⟩; rfl
        | cons a? rest =>
          cases a? with
          | none =>
            simp only [sanitizeOptExprList, bind, Except.bind] at h1
            cases h2 : sanitizeOptExprList san locals rest with | error err => simp [h2] at h1 | ok p₂ =>
            rcases p₂ with ⟨r', s'⟩
            simp only [h2, Except.ok.injEq, Prod.mk.injEq] at h1; rcases h1 with ⟨rfl, rfl⟩; rfl
          | some a =>
            simp only [sanitizeOptExprList, bind, Except.bind] at h1
            cases h2 : sanitizeExpr san locals a with | error err => simp [h2] at h1 | ok p₂ =>
            rcases p₂ with ⟨a', sa⟩; simp only [h2] at h1
            cases h3 : sanitizeOptExprList sa locals rest with | error err => simp [h3] at h1 | ok p₃ =>
            rcases p₃ with ⟨r', sr⟩
            simp only [h3, Except.ok.injEq, Prod.mk.injEq] at h1; rcases h1 with ⟨rfl, rfl⟩
            cases rest with
            | nil =>
              simp only [sanitizeOptExprList, Except.ok.injEq, Prod.mk.injEq] at h3; rcases h3 with ⟨rfl, rfl⟩
              have ha := sanitizeExpr_evalExprBounds_eq hwf hExt hs hDimLoc a
                (fun v hv => heVars v (by simp [exprMentionsVar, exprMentionsVarOptList, hv])) h2
              simp only [bind, Except.bind, ha]
            | cons b? tail =>
              cases h3' : r' with
              | nil =>
                cases b? with
                | none =>
                  simp only [sanitizeOptExprList, bind, Except.bind] at h3
                  cases h4 : sanitizeOptExprList sa locals tail <;> simp [h4, h3'] at h3
                | some b =>
                  simp only [sanitizeOptExprList, bind, Except.bind] at h3
                  cases h4 : sanitizeExpr sa locals b with | error err => simp [h4] at h3 | ok p₄ =>
                  rcases p₄ with ⟨b', sb⟩; simp only [h4] at h3
                  cases h5 : sanitizeOptExprList sb locals tail <;> simp [h5, h3'] at h3
              | cons _ _ => rfl
      | andThen | orElse =>
        simp only [sanitizeExpr, isPureIntrinsic, ↓reduceIte, bind, Except.bind] at h
        cases h1 : sanitizeOptExprList san locals args with | error err => simp [h1] at h | ok p₁ =>
        rcases p₁ with ⟨args', san₁⟩
        simp only [h1, Except.ok.injEq, Prod.mk.injEq] at h; rcases h with ⟨rfl, rfl⟩
        unfold evalExprBounds; simp [hu, hu']
      | bufferAt =>
        cases args with | nil => simp [sanitizeExpr] at h | cons hd rest =>
        cases hd with | none => simp [sanitizeExpr] at h | some a =>
        cases a with
        | var sym =>
          simp only [sanitizeExpr] at h
          split at h
          · split at h
            · simp at h
            · simp only [bind, Except.bind] at h
              cases h1 : sanitizeOptExprList san locals rest with | error err => simp [h1] at h | ok p₁ =>
              rcases p₁ with ⟨_, san₁⟩
              simp only [h1, Except.ok.injEq, Prod.mk.injEq] at h; rcases h with ⟨rfl, rfl⟩
              obtain ⟨hwf₁, hext₁, _, _, _⟩ :=
                sanitizeOptExprList_props rest hwf
                  (fun v hv => heVars v (by simp [exprMentionsVar, exprMentionsVarOptList, hv])) h1
              simp only [Sanitizer.addReplacement, exprUsesVarPred] at hu'
              have hlt := (hDimLoc ⟨san₁.nextVarId⟩ hu').2.1
              have := hext₁.init_eq; have := hwf₁.init_le; simp at hlt; omega
          · simp at h
        | _ => simp [sanitizeExpr] at h
      | bufferSizeBytes | validateBuffer =>
        cases args with | nil => simp [sanitizeExpr] at h | cons hd rest =>
        cases hd with | none => simp [sanitizeExpr] at h | some a =>
        cases a with
        | var sym =>
          cases rest with
          | nil =>
            simp only [sanitizeExpr] at h
            split at h
            · simp only [Except.ok.injEq, Prod.mk.injEq] at h; rcases h with ⟨rfl, rfl⟩
              simp only [Sanitizer.addReplacement, exprUsesVarPred] at hu'
              have hlt := (hDimLoc ⟨san.nextVarId⟩ hu').2.1
              have := hwf.init_le; simp at hlt; omega
            · simp at h
          | cons _ _ => simp [sanitizeExpr] at h
        | _ => simp [sanitizeExpr] at h
      | free | traceBegin | traceEnd | semaphoreInit | semaphoreSignal | semaphoreWait | waitFor =>
        simp [sanitizeExpr, isPureIntrinsic] at h
    · have huF : exprUsesVarPred (fun v => (dimBounds v).isSome) (.intrinsic fn args) = false := by
        cases h0 : exprUsesVarPred (fun v => (dimBounds v).isSome) (.intrinsic fn args) <;> simp_all
      have huF' : exprUsesVarPred (fun v => (dimBounds v).isSome) e' = false := hUse.trans huF
      unfold evalExprBounds
      simp only [huF, huF', Bool.not_false, ↓reduceIte, bind, Except.bind]
      rw [sanitizeExpr_evalPureInt_eq hwf hExt hs heVars h]
termination_by e => sizeOf e

/-! ### Soundness & Monotonicity of `boundsOfIntervalWithCrop` -/

theorem boundsOfIntervalWithCrop_safe {okVar : Var → Prop}
    {dimEnv : List (Var × IntervalExpr)} {iv : IntervalExpr} {crop? : Option IntervalExpr}
    (hDim : ∀ p ∈ dimEnv, IntervalSafe okVar p.2)
    (hDimNodup : (dimEnv.map Prod.fst).Nodup)
    (hivPure : (∀ e, iv.min = some e → isPureExpr e = true ∧ exprHasNoBufField e = true ∧
      ∀ v, exprMentionsVar v e = true → (dimEnvLookup dimEnv v).isSome = false → okVar v) ∧
      (∀ e, iv.max = some e → isPureExpr e = true ∧ exprHasNoBufField e = true ∧
      ∀ v, exprMentionsVar v e = true → (dimEnvLookup dimEnv v).isSome = false → okVar v))
    (hCrop : ∀ ic, crop? = some ic → IntervalSafe okVar ic) :
    IntervalSafe okVar (boundsOfIntervalWithCrop dimEnv iv crop?) := by
  have hDimLookup : ∀ v iv', dimEnvLookup dimEnv v = some iv' → IntervalSafe okVar iv' := by
    intro v iv' hlk; exact hDim (v, iv') ((mem_dimEnv_iff_lookup hDimNodup).mpr hlk)
  unfold boundsOfIntervalWithCrop
  dsimp only
  have hRaw : IntervalSafe okVar
      ⟨iv.min.bind fun e => (rawBoundsOfExpr (dimEnvLookup dimEnv) e).min,
       iv.max.bind fun e => (rawBoundsOfExpr (dimEnvLookup dimEnv) e).max⟩ := by
    constructor
    · intro e' he'
      cases h1 : iv.min with | none => simp [h1] at he' | some e =>
      simp only [h1, Option.bind_some] at he'
      obtain ⟨hp, hnb, hvars⟩ := hivPure.1 e h1
      exact (rawBoundsOfExpr_safe hDimLookup e hp hnb hvars).1 e' he'
    · intro e' he'
      cases h1 : iv.max with | none => simp [h1] at he' | some e =>
      simp only [h1, Option.bind_some] at he'
      obtain ⟨hp, hnb, hvars⟩ := hivPure.2 e h1
      exact (rawBoundsOfExpr_safe hDimLookup e hp hnb hvars).2 e' he'
  have hCropped : IntervalSafe okVar (cropRawInterval
      ⟨iv.min.bind fun e => (rawBoundsOfExpr (dimEnvLookup dimEnv) e).min,
       iv.max.bind fun e => (rawBoundsOfExpr (dimEnvLookup dimEnv) e).max⟩ crop?) := by
    cases crop? with
    | none => exact hRaw
    | some ic =>
      unfold cropRawInterval
      by_cases hnt : (ic.min.isSome || ic.max.isSome) = true
      · simp only [hnt, ↓reduceIte]
        exact intervalSafe_intersect hRaw (hCrop ic rfl)
      · simp only [hnt, Bool.false_eq_true, ↓reduceIte]
        exact hRaw
  cases hg : intervalEmptyGuard dimEnv iv with
  | none => exact hCropped
  | some cond => exact intervalSafe_guardIntervalByEmpty (intervalEmptyGuard_safe hDim iv cond hg) hCropped

/-- **Soundness of `boundsOfIntervalWithCrop`** (concise via `evalPureInterval_iff`). -/
theorem boundsOfIntervalWithCrop_sound {fnEnv : PureExprEnv} {ρ ρ' : Env}
    {dimEnv : List (Var × IntervalExpr)} {iv : IntervalExpr} {crop? : Option IntervalExpr}
    (hDimNodup : (dimEnv.map Prod.fst).Nodup)
    (hDimSafe : ∀ p ∈ dimEnv, IntervalSafe (fun _ => True) p.2)
    (hDimBound : ∀ p ∈ dimEnv,
      ∃ lo hi xv, evalPureInterval fnEnv ρ p.2 = .ok (some lo, some hi) ∧
        ρ' p.1 = some (.int xv) ∧ lo ≤ xv ∧ xv ≤ hi)
    (hAgree : ∀ v, dimEnvLookup dimEnv v = none → ρ' v = ρ v)
    (hivPure : (∀ e, iv.min = some e → isPureExpr e = true ∧ exprHasNoBufField e = true) ∧
      (∀ e, iv.max = some e → isPureExpr e = true ∧ exprHasNoBufField e = true))
    {reqIv cropIv outIv : Option Int × Option Int} {x : Int}
    (hReq : evalPureInterval fnEnv ρ' iv = .ok reqIv)
    (hCropEval : match crop? with
      | some ic => if ic.min.isSome || ic.max.isSome then evalPureInterval fnEnv ρ ic = .ok cropIv else cropIv = (none, none)
      | none => cropIv = (none, none))
    (hCropSafe : ∀ ic, crop? = some ic → IntervalSafe (fun _ => True) ic)
    (hxReq : OptIntervalContains reqIv x)
    (hxCrop : OptIntervalContains cropIv x)
    (hOut : evalPureInterval fnEnv ρ (boundsOfIntervalWithCrop dimEnv iv crop?) = .ok outIv) :
    OptIntervalContains outIv x := by
  have hDimEval : ∀ p ∈ dimEnv, ∃ lo hi, evalPureInterval fnEnv ρ p.2 = .ok (some lo, some hi) :=
    fun p hp => by obtain ⟨lo, hi, _, hev, _, _, _⟩ := hDimBound p hp; exact ⟨lo, hi, hev⟩
  have hDimLookupSafe : ∀ v d, dimEnvLookup dimEnv v = some d → IntervalSafe (fun _ => True) d :=
    fun v d h => hDimSafe (v, d) ((mem_dimEnv_iff_lookup hDimNodup).mpr h)
  have hDimLookupBound : ∀ v d, dimEnvLookup dimEnv v = some d →
      ∃ oi xv, evalPureInterval fnEnv ρ d = .ok oi ∧ ρ' v = some (.int xv) ∧ OptIntervalContains oi xv := by
    intro v d h
    obtain ⟨lo, hi, xv, hev, hρ', h1, h2⟩ := hDimBound (v, d) ((mem_dimEnv_iff_lookup hDimNodup).mpr h)
    exact ⟨(some lo, some hi), xv, hev, hρ',
      ⟨fun _ h0 => by simp at h0; subst h0; exact h1, fun _ h0 => by simp at h0; subst h0; exact h2⟩⟩
  have hGuardFalse : ∀ cond, intervalEmptyGuard dimEnv iv = some cond →
      ∃ res, evalPureInt fnEnv ρ cond = .ok res ∧ (res != 0) = false := by
    intro cond hcond
    have hg := intervalEmptyGuard_eval hDimSafe hDimEval (iv := iv)
    rw [hcond] at hg
    obtain ⟨res, hres, hiff⟩ := hg
    refine ⟨res, hres, ?_⟩
    cases htb : (res != 0) with
    | false => rfl
    | true =>
      obtain ⟨v, div, lo, hi, hmem, _, hev, hlt⟩ := hiff.mp htb
      obtain ⟨lo', hi', _, hev', _, h1, h2⟩ := hDimBound (v, div) hmem
      rw [hev'] at hev; simp at hev; rcases hev with ⟨rfl, rfl⟩; omega
  let raw : IntervalExpr :=
    ⟨iv.min.bind fun e => (rawBoundsOfExpr (dimEnvLookup dimEnv) e).min,
     iv.max.bind fun e => (rawBoundsOfExpr (dimEnvLookup dimEnv) e).max⟩
  let cropped : IntervalExpr := cropRawInterval raw crop?
  have hRawSafe : IntervalSafe (fun _ => True) raw := by
    constructor
    · intro e' he'
      cases h1 : iv.min with | none => simp [raw, h1] at he' | some e =>
      simp only [raw, h1, Option.bind_some] at he'
      exact (rawBoundsOfExpr_safe hDimLookupSafe e (hivPure.1 e h1).1 (hivPure.1 e h1).2 (fun _ _ _ => trivial)).1 e' he'
    · intro e' he'
      cases h1 : iv.max with | none => simp [raw, h1] at he' | some e =>
      simp only [raw, h1, Option.bind_some] at he'
      exact (rawBoundsOfExpr_safe hDimLookupSafe e (hivPure.2 e h1).1 (hivPure.2 e h1).2 (fun _ _ _ => trivial)).2 e' he'
  have hCroppedSafe : IntervalSafe (fun _ => True) cropped := by
    dsimp only [cropped]
    clear hCropEval hOut
    cases crop? with
    | none => exact hRawSafe
    | some ic =>
      unfold cropRawInterval
      by_cases hnt : (ic.min.isSome || ic.max.isSome) = true
      · simp only [hnt, ↓reduceIte]; exact intervalSafe_intersect hRawSafe (hCropSafe ic rfl)
      · simp only [hnt, Bool.false_eq_true, ↓reduceIte]; exact hRawSafe
  have hCroppedEval : evalPureInterval fnEnv ρ cropped = .ok outIv := by
    unfold boundsOfIntervalWithCrop at hOut
    dsimp only at hOut
    change evalPureInterval fnEnv ρ
      (match intervalEmptyGuard dimEnv iv with
       | none => cropped
       | some cond => guardIntervalByEmpty cond cropped) = .ok outIv at hOut
    cases hg : intervalEmptyGuard dimEnv iv with
    | none => simpa [hg] using hOut
    | some cond =>
      simp only [hg] at hOut
      obtain ⟨res, hres, hresF⟩ := hGuardFalse cond hg
      have hGuarded := hOut
      rcases outIv with ⟨o1?, o2?⟩
      rw [evalPureInterval_iff] at hGuarded ⊢
      cases hclo : cropped.min with
      | none => simpa [guardIntervalByEmpty, hclo] using hGuarded
      | some clo =>
        cases hchi : cropped.max with
        | none => simpa [guardIntervalByEmpty, hclo, hchi] using hGuarded
        | some chi =>
          simp only [guardIntervalByEmpty, hclo, hchi] at hGuarded
          constructor
          · cases o1? with
            | none => exact absurd hGuarded.1 id
            | some v1 =>
              have hsel := evalPureInt_select (c := cond) (t := .const 1) (f := clo) rfl (hCroppedSafe.1 clo hclo).1 hres
              simp only [hresF, Bool.false_eq_true, ↓reduceIte] at hsel
              dsimp only [OptEndpointEval] at hGuarded ⊢
              rw [hsel] at hGuarded; exact hGuarded.1
          · cases o2? with
            | none => exact absurd hGuarded.2 id
            | some v2 =>
              have hsel := evalPureInt_select (c := cond) (t := .const 0) (f := chi) rfl (hCroppedSafe.2 chi hchi).1 hres
              simp only [hresF, Bool.false_eq_true, ↓reduceIte] at hsel
              dsimp only [OptEndpointEval] at hGuarded ⊢
              rw [hsel] at hGuarded; exact hGuarded.2
  have hReqIff := (evalPureInterval_iff fnEnv ρ' iv reqIv.1 reqIv.2).mp hReq
  have hRawMin : ∀ eLo lo, raw.min = some eLo → evalPureInt fnEnv ρ eLo = .ok lo → lo ≤ x := by
    intro eLo lo hmin hlo
    cases h1 : iv.min with | none => simp [raw, h1] at hmin | some e =>
    simp only [raw, h1, Option.bind_some] at hmin
    rw [h1] at hReqIff
    cases hr1 : reqIv.1 with
    | none => rw [hr1] at hReqIff; exact absurd hReqIff.1 id
    | some vx =>
      rw [hr1] at hReqIff
      have hLoLe := (rawBoundsOfExpr_sound hDimLookupSafe hDimLookupBound hAgree e
        (hivPure.1 e h1).1 (hivPure.1 e h1).2 hReqIff.1).1 eLo lo hmin hlo
      have := hxReq.1 vx hr1; omega
  have hRawMax : ∀ eHi hi, raw.max = some eHi → evalPureInt fnEnv ρ eHi = .ok hi → x ≤ hi := by
    intro eHi hi hmax hhi
    cases h2 : iv.max with | none => simp [raw, h2] at hmax | some e =>
    simp only [raw, h2, Option.bind_some] at hmax
    rw [h2] at hReqIff
    cases hr2 : reqIv.2 with
    | none => rw [hr2] at hReqIff; exact absurd hReqIff.2 id
    | some vx =>
      rw [hr2] at hReqIff
      have hHiGe := (rawBoundsOfExpr_sound hDimLookupSafe hDimLookupBound hAgree e
        (hivPure.2 e h2).1 (hivPure.2 e h2).2 hReqIff.2).2 eHi hi hmax hhi
      have := hxReq.2 vx hr2; omega
  rcases outIv with ⟨o1?, o2?⟩
  have hOutIff := (evalPureInterval_iff fnEnv ρ cropped o1? o2?).mp hCroppedEval
  have hRawCase : cropped = raw → OptIntervalContains (o1?, o2?) x := by
    intro hEq; rw [hEq] at hOutIff
    constructor
    · intro lo hlo; subst hlo
      cases hrm : raw.min with
      | none => rw [hrm] at hOutIff; exact absurd hOutIff.1 id
      | some eLo => rw [hrm] at hOutIff; exact hRawMin eLo lo hrm hOutIff.1
    · intro hi hhi; subst hhi
      cases hrm : raw.max with
      | none => rw [hrm] at hOutIff; exact absurd hOutIff.2 id
      | some eHi => rw [hrm] at hOutIff; exact hRawMax eHi hi hrm hOutIff.2
  dsimp only [cropped] at hOutIff hRawCase
  clear hCroppedSafe hCroppedEval hOut cropped
  revert hCropEval hCropSafe hOutIff hRawCase
  cases crop? with
  | none =>
    intro _ _ _ hRawCase
    exact hRawCase rfl
  | some ic =>
    intro hCropEval hCropSafe hOutIff hRawCase
    unfold cropRawInterval at hOutIff hRawCase
    by_cases hnt : (ic.min.isSome || ic.max.isSome) = true
    · simp only [hnt, ↓reduceIte] at hCropEval hOutIff
      have hicSafe := hCropSafe ic rfl
      have hCropIff := (evalPureInterval_iff fnEnv ρ ic cropIv.1 cropIv.2).mp hCropEval
      constructor
      · intro lo hlo; subst hlo
        cases hrm : raw.min <;> cases hcm : ic.min <;> simp only [IntervalExpr.intersect, hrm, hcm] at hOutIff
        · exact absurd hOutIff.1 id
        · rw [hcm] at hCropIff
          cases hcv : cropIv.1 with
          | none => rw [hcv] at hCropIff; exact absurd hCropIff.1 id
          | some ncm =>
            rw [hcv] at hCropIff; dsimp only [OptEndpointEval] at hCropIff hOutIff
            rw [hCropIff.1] at hOutIff; simp at hOutIff
            rw [← hOutIff.1]; exact hxCrop.1 ncm hcv
        · exact hRawMin _ lo hrm hOutIff.1
        · obtain ⟨nrm, ncm, h1, h2, rfl⟩ :=
            evalPureInt_binOp_inv (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr rfl)))))) (hicSafe.1 _ hcm).1 hOutIff.1
          have := hRawMin _ nrm hrm h1
          rw [hcm] at hCropIff
          cases hcv : cropIv.1 with
          | none => rw [hcv] at hCropIff; exact absurd hCropIff.1 id
          | some vcm =>
            rw [hcv] at hCropIff; dsimp only [OptEndpointEval] at hCropIff
            rw [hCropIff.1] at h2; simp at h2; subst h2
            have := hxCrop.1 vcm hcv; simp [evalIntBinOp]; omega
      · intro hi hhi; subst hhi
        cases hrm : raw.max <;> cases hcm : ic.max <;> simp only [IntervalExpr.intersect, hrm, hcm] at hOutIff
        · exact absurd hOutIff.2 id
        · rw [hcm] at hCropIff
          cases hcv : cropIv.2 with
          | none => rw [hcv] at hCropIff; exact absurd hCropIff.2 id
          | some ncm =>
            rw [hcv] at hCropIff; dsimp only [OptEndpointEval] at hCropIff hOutIff
            rw [hCropIff.2] at hOutIff; simp at hOutIff
            rw [← hOutIff.2]; exact hxCrop.2 ncm hcv
        · exact hRawMax _ hi hrm hOutIff.2
        · obtain ⟨nrm, ncm, h1, h2, rfl⟩ :=
            evalPureInt_binOp_inv (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl rfl)))))) (hicSafe.2 _ hcm).1 hOutIff.2
          have := hRawMax _ nrm hrm h1
          rw [hcm] at hCropIff
          cases hcv : cropIv.2 with
          | none => rw [hcv] at hCropIff; exact absurd hCropIff.2 id
          | some vcm =>
            rw [hcv] at hCropIff; dsimp only [OptEndpointEval] at hCropIff
            rw [hCropIff.2] at h2; simp at h2; subst h2
            have := hxCrop.2 vcm hcv; simp [evalIntBinOp]; omega
    · exact hRawCase (by simp [hnt])

/-- **Monotonicity of `boundsOfIntervalWithCrop` against `Correctness.evalIntervalBounds`**
    (handling both non-empty and empty dimensions cleanly!). -/
theorem boundsOfIntervalWithCrop_mono {fnEnv : PureExprEnv} {ρ : Env}
    {dimEnv : List (Var × IntervalExpr)} {concDimBounds : Var → Option Interval}
    {iv : IntervalExpr} {crop? : Option IntervalExpr}
    (hDimNodup : (dimEnv.map Prod.fst).Nodup)
    (hDimSafe : ∀ p ∈ dimEnv, IntervalSafe (fun _ => True) p.2)
    (hDom : ∀ v, (dimEnvLookup dimEnv v).isSome = (concDimBounds v).isSome)
    (hDimRel : ∀ p ∈ dimEnv, ∃ lo₁ hi₁,
      evalPureInterval fnEnv ρ p.2 = .ok (some lo₁, some hi₁) ∧
      ∀ ivC, concDimBounds p.1 = some ivC →
        OptIntervalSubset (some lo₁, some hi₁) (some ivC.min, some ivC.max))
    (hivPure : (∀ e, iv.min = some e → isPureExpr e = true ∧ exprHasNoBufField e = true) ∧
      (∀ e, iv.max = some e → isPureExpr e = true ∧ exprHasNoBufField e = true))
    {rBase rCrop : Option Int × Option Int}
    (hBase : evalIntervalBounds fnEnv ρ concDimBounds iv = .ok rBase)
    (hCropEval : match crop? with
      | some ic => if ic.min.isSome || ic.max.isSome then evalPureInterval fnEnv ρ ic = .ok rCrop else rCrop = (none, none)
      | none => rCrop = (none, none))
    {lc hc : Int}
    (hTarget : OptIntervalSubset (match crop? with
      | some ic => if ic.min.isSome || ic.max.isSome then optIntervalIntersect rBase rCrop else rBase
      | none => rBase) (some lc, some hc))
    (hCropSafe : ∀ ic, crop? = some ic → IntervalSafe (fun _ => True) ic) :
    ∃ r₁, evalPureInterval fnEnv ρ (boundsOfIntervalWithCrop dimEnv iv crop?) = .ok r₁ ∧
      OptIntervalSubset r₁ (some lc, some hc) := by
  have hDimEval : ∀ p ∈ dimEnv, ∃ lo hi, evalPureInterval fnEnv ρ p.2 = .ok (some lo, some hi) :=
    fun p hp => by obtain ⟨lo, hi, hev, _⟩ := hDimRel p hp; exact ⟨lo, hi, hev⟩
  have hDimBnd : ∀ v ivE, dimEnvLookup dimEnv v = some ivE → isBoundedInterval ivE = true := by
    intro v ivE hlk
    obtain ⟨lo, hi, hev⟩ := hDimEval (v, ivE) ((mem_dimEnv_iff_lookup hDimNodup).mpr hlk)
    have hiff := (evalPureInterval_iff fnEnv ρ ivE (some lo) (some hi)).mp hev
    cases h1 : ivE.min with | none => rw [h1] at hiff; exact absurd hiff.1 id | some _ =>
    cases h2 : ivE.max with | none => rw [h2] at hiff; exact absurd hiff.2 id | some _ =>
    simp [isBoundedInterval, h1, h2]
  have hDimLookupSafe : ∀ v d, dimEnvLookup dimEnv v = some d → IntervalSafe (fun _ => True) d :=
    fun v d h => hDimSafe (v, d) ((mem_dimEnv_iff_lookup hDimNodup).mpr h)
  let raw : IntervalExpr :=
    ⟨iv.min.bind fun e => (rawBoundsOfExpr (dimEnvLookup dimEnv) e).min,
     iv.max.bind fun e => (rawBoundsOfExpr (dimEnvLookup dimEnv) e).max⟩
  let cropped : IntervalExpr := cropRawInterval raw crop?
  have hRawShape : raw.min.isSome = rBase.1.isSome ∧ raw.max.isSome = rBase.2.isSome := by
    unfold evalIntervalBounds at hBase; simp only [bind, Except.bind] at hBase
    cases h1 : iv.min with
    | none =>
      cases h2 : iv.max with
      | none => simp [h1, h2] at hBase; subst hBase; simp [raw, h1, h2]
      | some e2 =>
        simp only [h1, h2] at hBase
        cases he2 : evalExprBounds fnEnv ρ concDimBounds e2 with | error err => simp [he2] at hBase | ok r2 =>
        simp only [he2, Except.ok.injEq] at hBase; subst hBase
        have hs2 := rawBoundsOfExpr_shape hDom hDimBnd e2 he2
        simp [raw, h1, h2, hs2.2]
    | some e1 =>
      simp only [h1] at hBase
      cases he1 : evalExprBounds fnEnv ρ concDimBounds e1 with | error err => simp [he1] at hBase | ok r1 =>
      simp only [he1] at hBase
      cases h2 : iv.max with
      | none =>
        simp only [h2, Except.ok.injEq] at hBase; subst hBase
        have hs1 := rawBoundsOfExpr_shape hDom hDimBnd e1 he1
        simp [raw, h1, h2, hs1.1]
      | some e2 =>
        simp only [h2] at hBase
        cases he2 : evalExprBounds fnEnv ρ concDimBounds e2 with | error err => simp [he2] at hBase | ok r2 =>
        simp only [he2, Except.ok.injEq] at hBase; subst hBase
        have hs1 := rawBoundsOfExpr_shape hDom hDimBnd e1 he1
        have hs2 := rawBoundsOfExpr_shape hDom hDimBnd e2 he2
        simp [raw, h1, h2, hs1.1, hs2.2]
  have hCroppedBounded : cropped.min.isSome = true ∧ cropped.max.isSome = true := by
    obtain ⟨lf, hf, hEqF⟩ := optIntervalSubset_bounded_of_target hTarget
    cases crop? with
    | none =>
      simp only at hEqF
      have h1 : rBase.1.isSome = true := by rw [hEqF]; rfl
      have h2 : rBase.2.isSome = true := by rw [hEqF]; rfl
      exact ⟨hRawShape.1.trans h1, hRawShape.2.trans h2⟩
    | some ic =>
      simp only at hEqF hCropEval
      by_cases hnt : (ic.min.isSome || ic.max.isSome) = true
      · simp only [hnt, ↓reduceIte] at hEqF hCropEval
        have h1 : (optIntervalIntersect rBase rCrop).1.isSome = true := by rw [hEqF]; rfl
        have h2 : (optIntervalIntersect rBase rCrop).2.isSome = true := by rw [hEqF]; rfl
        have hCropIff := (evalPureInterval_iff fnEnv ρ ic rCrop.1 rCrop.2).mp hCropEval
        have hic1 : ic.min.isSome = rCrop.1.isSome := by
          cases hm : ic.min <;> cases hr : rCrop.1 <;> simp [hm, hr] at hCropIff ⊢
        have hic2 : ic.max.isSome = rCrop.2.isSome := by
          cases hm : ic.max <;> cases hr : rCrop.2 <;> simp [hm, hr] at hCropIff ⊢
        dsimp only [cropped, cropRawInterval]; simp only [hnt, ↓reduceIte]
        constructor
        · cases ha1 : raw.min <;> cases hb1 : ic.min <;> cases hc1 : rBase.1 <;> cases hd1 : rCrop.1 <;>
            simp [IntervalExpr.intersect, optIntervalIntersect, ha1, hb1, hc1, hd1] at hRawShape hic1 h1 ⊢
        · cases ha2 : raw.max <;> cases hb2 : ic.max <;> cases hc2 : rBase.2 <;> cases hd2 : rCrop.2 <;>
            simp [IntervalExpr.intersect, optIntervalIntersect, ha2, hb2, hc2, hd2] at hRawShape hic2 h2 ⊢
      · simp only [hnt, Bool.false_eq_true, ↓reduceIte] at hEqF
        have h1 : rBase.1.isSome = true := by rw [hEqF]; rfl
        have h2 : rBase.2.isSome = true := by rw [hEqF]; rfl
        dsimp only [cropped, cropRawInterval]; simp only [hnt, Bool.false_eq_true, ↓reduceIte]
        exact ⟨hRawShape.1.trans h1, hRawShape.2.trans h2⟩
  have hCroppedSafe : IntervalSafe (fun _ => True) cropped := by
    have hRawSafe : IntervalSafe (fun _ => True) raw := by
      constructor
      · intro e' he'
        cases h1 : iv.min with | none => simp [raw, h1] at he' | some e =>
        simp only [raw, h1, Option.bind_some] at he'
        exact (rawBoundsOfExpr_safe hDimLookupSafe e (hivPure.1 e h1).1 (hivPure.1 e h1).2 (fun _ _ _ => trivial)).1 e' he'
      · intro e' he'
        cases h1 : iv.max with | none => simp [raw, h1] at he' | some e =>
        simp only [raw, h1, Option.bind_some] at he'
        exact (rawBoundsOfExpr_safe hDimLookupSafe e (hivPure.2 e h1).1 (hivPure.2 e h1).2 (fun _ _ _ => trivial)).2 e' he'
    dsimp only [cropped]
    clear hCroppedBounded hCropEval hTarget cropped
    cases crop? with
    | none => exact hRawSafe
    | some ic =>
      unfold cropRawInterval
      by_cases hnt : (ic.min.isSome || ic.max.isSome) = true
      · simp only [hnt, ↓reduceIte]; exact intervalSafe_intersect hRawSafe (hCropSafe ic rfl)
      · simp only [hnt, Bool.false_eq_true, ↓reduceIte]; exact hRawSafe
  have hNonEmptyCase :
      (∀ v div lo hi, (v, div) ∈ dimEnv →
        ((iv.min.map (exprUsesVarPred (· == v))).getD false ||
         (iv.max.map (exprUsesVarPred (· == v))).getD false) = true →
        evalPureInterval fnEnv ρ div = .ok (some lo, some hi) → lo ≤ hi) →
      ∃ r₁, evalPureInterval fnEnv ρ cropped = .ok r₁ ∧ OptIntervalSubset r₁ (some lc, some hc) := by
    intro hAllNE
    have hRawEval : ∃ rRaw, evalPureInterval fnEnv ρ raw = .ok rRaw ∧ OptIntervalSubset rRaw rBase := by
      unfold evalIntervalBounds at hBase; simp only [bind, Except.bind] at hBase
      have hMinStep : ∀ e1 r1, iv.min = some e1 → evalExprBounds fnEnv ρ concDimBounds e1 = .ok r1 →
          ∃ s1, evalPureInterval fnEnv ρ (rawBoundsOfExpr (dimEnvLookup dimEnv) e1) = .ok s1 ∧
            s1.1.isSome = r1.1.isSome ∧ (∀ lo1 lo2, s1.1 = some lo1 → r1.1 = some lo2 → lo2 ≤ lo1) := by
        intro e1 r1 he1Eq he1Eval
        obtain ⟨s1, hs1, hS1, _, hLo1, _, _⟩ :=
          rawBoundsOfExpr_mono hDom hDimLookupSafe e1 (hivPure.1 e1 he1Eq).1 (hivPure.1 e1 he1Eq).2
            (fun v ivE ivC hv hlk hconc => by
              have hmem := (mem_dimEnv_iff_lookup hDimNodup).mpr hlk
              obtain ⟨lo₁, hi₁, hev, hsub⟩ := hDimRel (v, ivE) hmem
              have hle : lo₁ ≤ hi₁ := hAllNE v ivE lo₁ hi₁ hmem (by simp [he1Eq, hv]) hev
              rcases hsub ivC hconc with ⟨_, _, h1, h2, hlt⟩ | ⟨hloC, hhiC⟩
              · simp at h1 h2; omega
              · obtain ⟨l', hl', hle1⟩ := hloC ivC.min rfl
                obtain ⟨h', hh', hle2⟩ := hhiC ivC.max rfl
                simp at hl' hh'; subst hl'; subst hh'
                exact ⟨lo₁, hi₁, hev, hle1, hle, hle2⟩) he1Eval
        exact ⟨s1, hs1, hS1, hLo1⟩
      have hMaxStep : ∀ e2 r2, iv.max = some e2 → evalExprBounds fnEnv ρ concDimBounds e2 = .ok r2 →
          ∃ s2, evalPureInterval fnEnv ρ (rawBoundsOfExpr (dimEnvLookup dimEnv) e2) = .ok s2 ∧
            s2.2.isSome = r2.2.isSome ∧ (∀ hi1 hi2, s2.2 = some hi1 → r2.2 = some hi2 → hi1 ≤ hi2) := by
        intro e2 r2 he2Eq he2Eval
        obtain ⟨s2, hs2, _, hS2, _, hHi2, _⟩ :=
          rawBoundsOfExpr_mono hDom hDimLookupSafe e2 (hivPure.2 e2 he2Eq).1 (hivPure.2 e2 he2Eq).2
            (fun v ivE ivC hv hlk hconc => by
              have hmem := (mem_dimEnv_iff_lookup hDimNodup).mpr hlk
              obtain ⟨lo₁, hi₁, hev, hsub⟩ := hDimRel (v, ivE) hmem
              have hle : lo₁ ≤ hi₁ := hAllNE v ivE lo₁ hi₁ hmem (by simp [he2Eq, hv]) hev
              rcases hsub ivC hconc with ⟨_, _, h1, h2, hlt⟩ | ⟨hloC, hhiC⟩
              · simp at h1 h2; omega
              · obtain ⟨l', hl', hle1⟩ := hloC ivC.min rfl
                obtain ⟨h', hh', hle2⟩ := hhiC ivC.max rfl
                simp at hl' hh'; subst hl'; subst hh'
                exact ⟨lo₁, hi₁, hev, hle1, hle, hle2⟩) he2Eval
        exact ⟨s2, hs2, hS2, hHi2⟩
      cases h1 : iv.min with
      | none =>
        cases h2 : iv.max with
        | none =>
          simp only [h1, h2, Except.ok.injEq] at hBase; subst hBase
          exact ⟨(none, none), (evalPureInterval_iff ..).mpr ⟨by simp [raw, h1, OptEndpointEval], by simp [raw, h2, OptEndpointEval]⟩,
            optIntervalSubset_refl _⟩
        | some e2 =>
          simp only [h1, h2] at hBase
          cases he2 : evalExprBounds fnEnv ρ concDimBounds e2 with | error err => simp [he2] at hBase | ok r2 =>
          simp only [he2, Except.ok.injEq] at hBase; subst hBase
          obtain ⟨s2, hs2, hS2, hHi2⟩ := hMaxStep e2 r2 h2 he2
          have hs2Iff := (evalPureInterval_iff ..).mp hs2
          refine ⟨(none, s2.2), (evalPureInterval_iff ..).mpr ⟨by simp [raw, h1, OptEndpointEval], by simpa [raw, h2] using hs2Iff.2⟩, ?_⟩
          right
          refine ⟨by simp, fun hiB hB => ?_⟩
          cases hs22 : s2.2 with
          | none => rw [hs22, hB] at hS2; simp at hS2
          | some vHi => exact ⟨vHi, rfl, hHi2 vHi hiB hs22 hB⟩
      | some e1 =>
        simp only [h1] at hBase
        cases he1 : evalExprBounds fnEnv ρ concDimBounds e1 with | error err => simp [he1] at hBase | ok r1 =>
        simp only [he1] at hBase
        obtain ⟨s1, hs1, hS1, hLo1⟩ := hMinStep e1 r1 h1 he1
        have hs1Iff := (evalPureInterval_iff ..).mp hs1
        cases h2 : iv.max with
        | none =>
          simp only [h2, Except.ok.injEq] at hBase; subst hBase
          refine ⟨(s1.1, none), (evalPureInterval_iff ..).mpr ⟨by simpa [raw, h1] using hs1Iff.1, by simp [raw, h2, OptEndpointEval]⟩, ?_⟩
          right
          refine ⟨fun loB hB => ?_, by simp⟩
          cases hs11 : s1.1 with
          | none => rw [hs11, hB] at hS1; simp at hS1
          | some vLo => exact ⟨vLo, rfl, hLo1 vLo loB hs11 hB⟩
        | some e2 =>
          simp only [h2] at hBase
          cases he2 : evalExprBounds fnEnv ρ concDimBounds e2 with | error err => simp [he2] at hBase | ok r2 =>
          simp only [he2, Except.ok.injEq] at hBase; subst hBase
          obtain ⟨s2, hs2, hS2, hHi2⟩ := hMaxStep e2 r2 h2 he2
          have hs2Iff := (evalPureInterval_iff ..).mp hs2
          refine ⟨(s1.1, s2.2),
            (evalPureInterval_iff ..).mpr ⟨by simpa [raw, h1] using hs1Iff.1, by simpa [raw, h2] using hs2Iff.2⟩, ?_⟩
          right
          refine ⟨fun loB hB => ?_, fun hiB hB => ?_⟩
          · cases hs11 : s1.1 with
            | none => rw [hs11, hB] at hS1; simp at hS1
            | some vLo => exact ⟨vLo, rfl, hLo1 vLo loB hs11 hB⟩
          · cases hs22 : s2.2 with
            | none => rw [hs22, hB] at hS2; simp at hS2
            | some vHi => exact ⟨vHi, rfl, hHi2 vHi hiB hs22 hB⟩
    obtain ⟨rRaw, hrRaw, hSubRaw⟩ := hRawEval
    dsimp only [cropped]
    clear hCroppedBounded hCroppedSafe cropped
    revert hCropEval hTarget hCropSafe
    cases crop? with
    | none =>
      intro _ hTarget _
      exact ⟨rRaw, hrRaw, optIntervalSubset_trans hSubRaw hTarget⟩
    | some ic =>
      intro hCropEval hTarget hCropSafe
      unfold cropRawInterval
      by_cases hnt : (ic.min.isSome || ic.max.isSome) = true
      · simp only [hnt, ↓reduceIte] at hCropEval hTarget ⊢
        exact ⟨optIntervalIntersect rRaw rCrop,
          evalPureInterval_intersect (hCropSafe ic rfl) hrRaw hCropEval,
          optIntervalSubset_trans (optIntervalIntersect_mono_left hSubRaw) hTarget⟩
      · simp only [hnt, Bool.false_eq_true, ↓reduceIte] at hTarget ⊢
        exact ⟨rRaw, hrRaw, optIntervalSubset_trans hSubRaw hTarget⟩
  -- Dispatch on `intervalEmptyGuard dimEnv iv`!
  unfold boundsOfIntervalWithCrop
  dsimp only
  change ∃ r₁, evalPureInterval fnEnv ρ
    (match intervalEmptyGuard dimEnv iv with
     | none => cropped
     | some cond => guardIntervalByEmpty cond cropped) = .ok r₁ ∧
    OptIntervalSubset r₁ (some lc, some hc)
  have hg := intervalEmptyGuard_eval hDimSafe hDimEval (iv := iv)
  cases hguard : intervalEmptyGuard dimEnv iv with
  | none =>
    rw [hguard] at hg
    exact hNonEmptyCase (fun v div _ _ hmem huse _ => absurd huse (by intro h; exact hg v div hmem h))
  | some cond =>
    rw [hguard] at hg
    obtain ⟨res, hres, hiff⟩ := hg
    cases hclo : cropped.min with | none => simp [hclo] at hCroppedBounded | some clo =>
    cases hchi : cropped.max with | none => simp [hchi] at hCroppedBounded | some chi =>
    have hEqCropped : cropped = ⟨some clo, some chi⟩ := by
      rcases cropped with ⟨cm, cM⟩; simp only [IntervalExpr.mk.injEq]; exact ⟨hclo, hchi⟩
    by_cases hEmpty : (res != 0) = true
    · refine ⟨(some 1, some 0), ?_, optIntervalSubset_empty _⟩
      rw [hEqCropped]
      unfold guardIntervalByEmpty
      rw [evalPureInterval_iff]
      dsimp only [OptEndpointEval]
      rw [evalPureInt_select rfl (hCroppedSafe.1 clo hclo).1 hres]
      rw [evalPureInt_select rfl (hCroppedSafe.2 chi hchi).1 hres]
      simp [hEmpty, evalPureInt_const]
    · have hresF : (res != 0) = false := by cases h0 : (res != 0) <;> simp_all
      have hAllNE : ∀ v div lo hi, (v, div) ∈ dimEnv →
          ((iv.min.map (exprUsesVarPred (· == v))).getD false ||
           (iv.max.map (exprUsesVarPred (· == v))).getD false) = true →
          evalPureInterval fnEnv ρ div = .ok (some lo, some hi) → lo ≤ hi := by
        intro v div lo hi hmem huse hev
        by_contra hgt
        have hlt : hi < lo := by omega
        have hT : toBool res = true := hiff.mpr ⟨v, div, lo, hi, hmem, huse, hev, hlt⟩
        simp [toBool, hresF] at hT
      obtain ⟨r₁, hr₁, hsub₁⟩ := hNonEmptyCase hAllNE
      refine ⟨r₁, ?_, hsub₁⟩
      rw [hEqCropped] at hr₁ ⊢
      rcases r₁ with ⟨r1_1, r1_2⟩
      rw [evalPureInterval_iff] at hr₁ ⊢
      unfold guardIntervalByEmpty
      cases r1_1 with
      | none => exact absurd hr₁.1 id
      | some v1 =>
        cases r1_2 with
        | none => exact absurd hr₁.2 id
        | some v2 =>
          dsimp only [OptEndpointEval] at hr₁ ⊢
          rw [evalPureInt_select rfl (hCroppedSafe.1 clo hclo).1 hres]
          rw [evalPureInt_select rfl (hCroppedSafe.2 chi hchi).1 hres]
          simp only [hresF, Bool.false_eq_true, ↓reduceIte]
          exact hr₁

/-! ### Top-Level Theorems on `collectSymOutputDimEnv`, `computeInputBounds`, and `boxUnion` -/

theorem collectSymOutputDimEnv_nodup (f : Func) (slices : List (Option Expr)) (outBoxes : List BoxExpr) :
    ((collectSymOutputDimEnv f slices outBoxes).map Prod.fst).Nodup := by
  unfold collectSymOutputDimEnv
  suffices ∀ (pairs : List (FuncOutput × BoxExpr)) (init : List (Var × IntervalExpr)),
      (init.map Prod.fst).Nodup →
      ((pairs.foldl (fun env (o, ob) =>
        (o.dims.zipIdx).foldl (fun env' (dv, d) =>
          let od := unslicedDim slices d
          match ob[od]? with
          | some iv => updateDimEnv env' dv iv
          | none => env') env) init).map Prod.fst).Nodup from
    this (f.outputs.zip outBoxes) [] List.nodup_nil
  intro pairs
  induction pairs with
  | nil => intro init h; exact h
  | cons hd rest ih =>
    intro init hinit
    rcases hd with ⟨o, ob⟩
    apply ih
    suffices ∀ (ds : List (Var × Nat)) (e : List (Var × IntervalExpr)),
        (e.map Prod.fst).Nodup →
        ((ds.foldl (fun env' (dv, d) =>
          let od := unslicedDim slices d
          match ob[od]? with
          | some iv => updateDimEnv env' dv iv
          | none => env') e).map Prod.fst).Nodup from
      this (o.dims.zipIdx) init hinit
    intro ds
    induction ds with
    | nil => intro e he; exact he
    | cons p ps ihp =>
      intro e he; rcases p with ⟨dv, d⟩; simp only [List.foldl_cons]; apply ihp
      cases ob[unslicedDim slices d]? with
      | none => exact he
      | some iv => exact updateDimEnv_nodup he dv iv

theorem collectSymOutputDimEnv_safe {okVar : Var → Prop}
    {f : Func} {slices : List (Option Expr)} {outBoxes : List BoxExpr}
    (hBoxes : ∀ ob ∈ outBoxes, BoxSafe okVar ob) :
    ∀ p ∈ collectSymOutputDimEnv f slices outBoxes, IntervalSafe okVar p.2 := by
  unfold collectSymOutputDimEnv
  suffices ∀ (pairs : List (FuncOutput × BoxExpr)) (init : List (Var × IntervalExpr)),
      (∀ p ∈ pairs, BoxSafe okVar p.2) →
      (∀ p ∈ init, IntervalSafe okVar p.2) →
      ∀ p ∈ pairs.foldl (fun env (o, ob) =>
        (o.dims.zipIdx).foldl (fun env' (dv, d) =>
          let od := unslicedDim slices d
          match ob[od]? with
          | some iv => updateDimEnv env' dv iv
          | none => env') env) init, IntervalSafe okVar p.2 by
    apply this (f.outputs.zip outBoxes) [] _ (by simp)
    intro p hp; exact hBoxes p.2 (List.of_mem_zip hp).2
  intro pairs
  induction pairs with
  | nil => intro init _ hinit; exact hinit
  | cons hd rest ih =>
    intro init hpairs hinit
    rcases hd with ⟨o, ob⟩
    apply ih _ (fun p hp => hpairs p (List.mem_cons_of_mem _ hp))
    have hob : BoxSafe okVar ob := hpairs (o, ob) List.mem_cons_self
    suffices ∀ (ds : List (Var × Nat)) (e : List (Var × IntervalExpr)),
        (∀ p ∈ e, IntervalSafe okVar p.2) →
        ∀ p ∈ ds.foldl (fun env' (dv, d) =>
          let od := unslicedDim slices d
          match ob[od]? with
          | some iv => updateDimEnv env' dv iv
          | none => env') e, IntervalSafe okVar p.2 from
      this (o.dims.zipIdx) init hinit
    intro ds
    induction ds with
    | nil => intro e he; exact he
    | cons q qs ihq =>
      intro e he; rcases q with ⟨dv, d⟩; simp only [List.foldl_cons]; apply ihq
      cases hget : ob[unslicedDim slices d]? with
      | none => exact he
      | some iv => exact updateDimEnv_safe he (hob iv (List.mem_of_getElem? hget))

/-- Alignment between symbolic `collectSymOutputDimEnv` and concrete `Correctness.collectOutputDimBounds`. -/
theorem collectSymOutputDimEnv_rel_conc {fnEnv : PureExprEnv} {ρ : Env}
    {f : Func} {slices : List (Option Expr)}
    {symOutBoxes : List BoxExpr} {concOutBoxes : List Box}
    (hLen : symOutBoxes.length = concOutBoxes.length)
    (hBoxesSafe : ∀ ob ∈ symOutBoxes, BoxSafe (fun _ => True) ob)
    (hBoxesRel : ∀ (j : Nat) (sb : BoxExpr) (cb : Box),
      symOutBoxes[j]? = some sb → concOutBoxes[j]? = some cb →
      sb.length = cb.length ∧
      ∀ (d : Nat) (siv : IntervalExpr) (civ : Interval),
        sb[d]? = some siv → cb[d]? = some civ →
        ∃ lo hi, evalPureInterval fnEnv ρ siv = .ok (some lo, some hi) ∧
          OptIntervalSubset (some lo, some hi) (some civ.min, some civ.max)) :
    let dimEnv := collectSymOutputDimEnv f slices symOutBoxes
    let concDim := collectOutputDimBounds f slices concOutBoxes
    (∀ v, (dimEnvLookup dimEnv v).isSome = (concDim v).isSome) ∧
    (∀ p ∈ dimEnv, ∃ lo hi,
      evalPureInterval fnEnv ρ p.2 = .ok (some lo, some hi) ∧
      ∀ ivC, concDim p.1 = some ivC →
        OptIntervalSubset (some lo, some hi) (some ivC.min, some ivC.max)) := by
  let Inv (dimEnv : List (Var × IntervalExpr)) (concDim : Var → Option Interval) : Prop :=
    (dimEnv.map Prod.fst).Nodup ∧
    (∀ p ∈ dimEnv, IntervalSafe (fun _ => True) p.2) ∧
    (∀ v, (dimEnvLookup dimEnv v).isSome = (concDim v).isSome) ∧
    (∀ p ∈ dimEnv, ∃ lo hi,
      evalPureInterval fnEnv ρ p.2 = .ok (some lo, some hi) ∧
      ∀ ivC, concDim p.1 = some ivC →
        OptIntervalSubset (some lo, some hi) (some ivC.min, some ivC.max))
  have hStep : ∀ {env : List (Var × IntervalExpr)} {m : Var → Option Interval}
      {dv : Var} {siv : IntervalExpr} {civ : Interval},
      Inv env m →
      IntervalSafe (fun _ => True) siv →
      (∃ lo hi, evalPureInterval fnEnv ρ siv = .ok (some lo, some hi) ∧
        OptIntervalSubset (some lo, some hi) (some civ.min, some civ.max)) →
      Inv (updateDimEnv env dv siv)
        (let iv' := match m dv with | some prev => Interval.union prev civ | none => civ
         fun v => if v == dv then some iv' else m v) := by
    intro env m dv siv civ ⟨hnodup, hsafe, hdom, hrel⟩ hsivSafe ⟨loS, hiS, hEvS, hSubS⟩
    refine ⟨updateDimEnv_nodup hnodup dv siv, updateDimEnv_safe hsafe hsivSafe, ?_, ?_⟩
    · intro v
      by_cases hvd : v = dv
      · subst hvd; rw [dimEnvLookup_updateDimEnv_same hnodup v siv]
        cases dimEnvLookup env v <;> simp
      · rw [dimEnvLookup_updateDimEnv_ne hvd siv]
        have hne : (v == dv) = false := by simp [hvd]
        simp only [hne, Bool.false_eq_true, ↓reduceIte]
        exact hdom v
    · intro p hp
      rcases p with ⟨v, iv'⟩
      have hlk := (mem_dimEnv_iff_lookup (updateDimEnv_nodup hnodup dv siv)).mp hp
      by_cases hvd : v = dv
      · subst hvd; rw [dimEnvLookup_updateDimEnv_same hnodup v siv] at hlk
        cases hprev : dimEnvLookup env v with
        | none =>
          simp only [hprev, Option.some.injEq] at hlk; subst hlk
          have hmN : m v = none := by
            have := hdom v; rw [hprev] at this; cases hm' : m v <;> simp [hm'] at this; rfl
          refine ⟨loS, hiS, hEvS, fun ivC hC => ?_⟩
          simp [hmN] at hC; subst hC; exact hSubS
        | some prev =>
          simp only [hprev, Option.some.injEq] at hlk; subst hlk
          have hmemPrev := (mem_dimEnv_iff_lookup hnodup).mpr hprev
          obtain ⟨loP, hiP, hEvP, hSubP⟩ := hrel (v, prev) hmemPrev
          have hmS : ∃ prevC, m v = some prevC := by
            have := hdom v; rw [hprev] at this; cases hm' : m v <;> simp [hm'] at this; exact ⟨_, rfl⟩
          rcases hmS with ⟨prevC, hmS⟩
          have hEvU := evalPureInterval_emptyAwareIntervalUnion (hsafe _ hmemPrev) hsivSafe hEvP hEvS
          have hSubU := optIntervalEmptyAwareUnion_mono_interval (hSubP prevC hmS) hSubS
          obtain ⟨loU, hiU, hEqU⟩ := optIntervalSubset_bounded_of_target hSubU
          rw [hEqU] at hEvU hSubU
          refine ⟨loU, hiU, hEvU, fun ivC hC => ?_⟩
          simp only [beq_self_eq_true, ↓reduceIte, hmS, Option.some.injEq] at hC; subst hC
          exact hSubU
      · rw [dimEnvLookup_updateDimEnv_ne hvd siv] at hlk
        have hmem := (mem_dimEnv_iff_lookup hnodup).mpr hlk
        obtain ⟨loP, hiP, hEvP, hSubP⟩ := hrel (v, iv') hmem
        have hne : (v == dv) = false := by simp [hvd]
        refine ⟨loP, hiP, hEvP, fun ivC hC => ?_⟩
        simp only [hne, Bool.false_eq_true, ↓reduceIte] at hC
        exact hSubP ivC hC
  suffices ∀ (os : List FuncOutput) (sbs : List BoxExpr) (cbs : List Box)
      (env : List (Var × IntervalExpr)) (m : Var → Option Interval),
      sbs.length = cbs.length →
      (∀ ob ∈ sbs, BoxSafe (fun _ => True) ob) →
      (∀ (j : Nat) (sb : BoxExpr) (cb : Box), sbs[j]? = some sb → cbs[j]? = some cb →
        sb.length = cb.length ∧
        ∀ (d : Nat) (siv : IntervalExpr) (civ : Interval), sb[d]? = some siv → cb[d]? = some civ →
          ∃ lo hi, evalPureInterval fnEnv ρ siv = .ok (some lo, some hi) ∧
            OptIntervalSubset (some lo, some hi) (some civ.min, some civ.max)) →
      Inv env m →
      Inv ((os.zip sbs).foldl (fun e (o, ob) =>
            (o.dims.zipIdx).foldl (fun e' (dv, d) =>
              match ob[unslicedDim slices d]? with
              | some iv => updateDimEnv e' dv iv
              | none => e') e) env)
          ((os.zip cbs).foldl (fun m0 (o, ob) =>
            (o.dims.zipIdx).foldl (fun m' (dv, d) =>
              match ob[unslicedDim slices d]? with
              | some iv =>
                let iv' := match m' dv with | some prev => Interval.union prev iv | none => iv
                fun v => if v == dv then some iv' else m' v
              | none => m') m0) m) by
    have hRes := this f.outputs symOutBoxes concOutBoxes [] (fun _ => none) hLen hBoxesSafe hBoxesRel
      ⟨List.nodup_nil, by simp, by simp [dimEnvLookup], by simp⟩
    exact ⟨hRes.2.2.1, hRes.2.2.2⟩
  intro os
  induction os with
  | nil => intro _ _ _ _ _ _ _ h; exact h
  | cons o osRest ih =>
    intro sbs cbs env m hlen hsafe hrel hInv
    cases sbs with
    | nil => cases cbs with | nil => exact hInv | cons _ _ => simp at hlen
    | cons sb sbsRest =>
      cases cbs with
      | nil => simp at hlen
      | cons cb cbsRest =>
        simp only [List.length_cons, Nat.add_right_cancel_iff] at hlen
        simp only [List.zip_cons_cons, List.foldl_cons]
        apply ih sbsRest cbsRest _ _ hlen
          (fun ob hob => hsafe ob (List.mem_cons_of_mem _ hob))
          (fun j sb' cb' h1 h2 => hrel (j + 1) sb' cb' (by simpa using h1) (by simpa using h2))
        obtain ⟨hBoxLen, hBoxDims⟩ := hrel 0 sb cb rfl rfl
        have hSbSafe := hsafe sb List.mem_cons_self
        suffices ∀ (ds : List (Var × Nat)) (e : List (Var × IntervalExpr)) (m0 : Var → Option Interval),
            Inv e m0 →
            Inv (ds.foldl (fun e' (dv, d) =>
                  match sb[unslicedDim slices d]? with
                  | some iv => updateDimEnv e' dv iv
                  | none => e') e)
                (ds.foldl (fun m' (dv, d) =>
                  match cb[unslicedDim slices d]? with
                  | some iv =>
                    let iv' := match m' dv with | some prev => Interval.union prev iv | none => iv
                    fun v => if v == dv then some iv' else m' v
                  | none => m') m0) from
          this (o.dims.zipIdx) env m hInv
        intro ds
        induction ds with
        | nil => intro e m0 h; exact h
        | cons q qs ihq =>
          intro e m0 h; rcases q with ⟨dv, d⟩; simp only [List.foldl_cons]; apply ihq
          cases h1 : sb[unslicedDim slices d]? with
          | none =>
            have h2 : cb[unslicedDim slices d]? = none := by rw [List.getElem?_eq_none_iff] at h1 ⊢; omega
            simp only [h2]; exact h
          | some siv =>
            have hlt : unslicedDim slices d < cb.length := by
              have := (List.getElem?_eq_some_iff.mp h1).1; omega
            have h2 : cb[unslicedDim slices d]? = some cb[unslicedDim slices d] := List.getElem?_eq_getElem hlt
            simp only [h2]
            exact hStep h (hSbSafe siv (List.mem_of_getElem? h1)) (hBoxDims _ siv _ h1 h2)

/-- **Top-Level Monotonicity of `computeInputBounds`** directly against `Correctness.evalFuncInputBounds`! -/
theorem computeInputBounds_mono {fnEnv : PureExprEnv} {ρ : Env}
    {f : Func} {inp : FuncInput}
    {symOutBoxes : List BoxExpr} {concOutBoxes : List Box}
    (hLen : symOutBoxes.length = concOutBoxes.length)
    (hBoxesSafe : ∀ ob ∈ symOutBoxes, BoxSafe (fun _ => True) ob)
    (hBoxesRel : ∀ (j : Nat) (sb : BoxExpr) (cb : Box),
      symOutBoxes[j]? = some sb → concOutBoxes[j]? = some cb →
      sb.length = cb.length ∧
      ∀ (d : Nat) (siv : IntervalExpr) (civ : Interval),
        sb[d]? = some siv → cb[d]? = some civ →
        ∃ lo hi, evalPureInterval fnEnv ρ siv = .ok (some lo, some hi) ∧
          OptIntervalSubset (some lo, some hi) (some civ.min, some civ.max))
    (hBoundsSafe : ∀ iv ∈ inp.bounds,
      (∀ e, iv.min = some e → isPureExpr e = true ∧ exprHasNoBufField e = true) ∧
      (∀ e, iv.max = some e → isPureExpr e = true ∧ exprHasNoBufField e = true))
    (hCropSafe : BoxSafe (fun _ => True) inp.inputCrop)
    {concInBox : List (Option Int × Option Int)}
    (hConc : evalFuncInputBounds fnEnv ρ f inp concOutBoxes = .ok concInBox)
    {targetBox : Box}
    (hTarget : ∀ (d : Nat) (oi : Option Int × Option Int) (iv : Interval),
      concInBox[d]? = some oi → targetBox[d]? = some iv →
      OptIntervalSubset oi (some iv.min, some iv.max)) :
    ∀ (d : Nat) (siv : IntervalExpr) (tiv : Interval),
      (computeInputBounds f inp symOutBoxes)[d]? = some siv →
      targetBox[d]? = some tiv →
      ∃ r₁, evalPureInterval fnEnv ρ siv = .ok r₁ ∧
        OptIntervalSubset r₁ (some tiv.min, some tiv.max) := by
  have hNodup := collectSymOutputDimEnv_nodup f inp.outputSlice symOutBoxes
  have hDimSafe := collectSymOutputDimEnv_safe hBoxesSafe (f := f) (slices := inp.outputSlice)
  obtain ⟨hDom, hDimRel⟩ := collectSymOutputDimEnv_rel_conc hLen hBoxesSafe hBoxesRel
  intro d siv tiv hsiv htiv
  unfold computeInputBounds at hsiv
  simp only [List.getElem?_map, List.getElem?_zipIdx] at hsiv
  cases hib : inp.bounds[d]? with
  | none => simp [hib] at hsiv
  | some ib =>
    simp only [hib, Option.map_some, Option.some.injEq] at hsiv; subst hsiv
    unfold evalFuncInputBounds at hConc
    have hMapM : ∀ {α β : Type} {g : α → Except EvalError β} {xs : List α} {ys : List β},
        xs.mapM g = .ok ys → ∀ (k : Nat) (a : α), xs[k]? = some a →
          ∃ b, ys[k]? = some b ∧ g a = .ok b := by
      intro α β g xs
      induction xs with
      | nil => intro ys _ k a hk; simp at hk
      | cons x xs ih =>
        intro ys h k a hk
        simp only [List.mapM_cons, bind, Except.bind, pure, Except.pure] at h
        cases hx : g x with | error err => simp [hx] at h | ok b0 =>
        simp only [hx] at h
        cases hxs : xs.mapM g with | error err => simp [hxs] at h | ok bs =>
        simp only [hxs, Except.ok.injEq] at h; subst h
        cases k with
        | zero => simp at hk; subst hk; exact ⟨b0, rfl, hx⟩
        | succ k' => exact ih hxs k' a (by simpa using hk)
    obtain ⟨oi, hoiGet, hoiEval⟩ := hMapM hConc d (ib, d) (by simp [List.getElem?_zipIdx, hib])
    have hSubT := hTarget d oi tiv hoiGet htiv
    simp only [bind, Except.bind] at hoiEval
    cases hBase : evalIntervalBounds fnEnv ρ (collectOutputDimBounds f inp.outputSlice concOutBoxes) ib with
    | error err => simp [hBase] at hoiEval
    | ok rBase =>
      simp only [hBase] at hoiEval
      have hIbPure := hBoundsSafe ib (List.mem_of_getElem? hib)
      cases hic : inp.inputCrop[d]? with
      | none =>
        simp only [hic, Except.ok.injEq] at hoiEval; subst hoiEval
        simp only [Nat.zero_add]; rw [hic]
        exact boundsOfIntervalWithCrop_mono (crop? := none) hNodup hDimSafe hDom hDimRel hIbPure
          hBase rfl hSubT (fun _ h => by simp at h)
      | some ic =>
        simp only [hic] at hoiEval
        have hicSafe : IntervalSafe (fun _ => True) ic := hCropSafe ic (List.mem_of_getElem? hic)
        by_cases hnt : (ic.min.isSome || ic.max.isSome) = true
        · simp only [hnt, ↓reduceIte] at hoiEval
          cases h1 : ic.min with
          | none =>
            simp only [h1] at hoiEval
            cases h2 : ic.max with
            | none => simp [h1, h2] at hnt
            | some e2 =>
              simp only [h2] at hoiEval
              cases he2 : evalPureInt fnEnv ρ e2 with | error err => simp [he2] at hoiEval | ok v2 =>
              simp only [he2, Except.ok.injEq] at hoiEval; subst hoiEval
              have hEvIc : evalPureInterval fnEnv ρ ic = .ok (none, some v2) :=
                (evalPureInterval_iff ..).mpr ⟨by simp [h1, OptEndpointEval], by simpa [h2, OptEndpointEval] using he2⟩
              simp only [Nat.zero_add]; rw [hic]
              exact boundsOfIntervalWithCrop_mono (crop? := some ic) (rCrop := (none, some v2)) hNodup hDimSafe hDom hDimRel hIbPure
                hBase (by simp [hnt, hEvIc]) (by simpa [hnt] using hSubT)
                (fun ic' h => by simp at h; subst h; exact hicSafe)
          | some e1 =>
            simp only [h1] at hoiEval
            cases he1 : evalPureInt fnEnv ρ e1 with | error err => simp [he1] at hoiEval | ok v1 =>
            simp only [he1] at hoiEval
            cases h2 : ic.max with
            | none =>
              simp only [h2, Except.ok.injEq] at hoiEval; subst hoiEval
              have hEvIc : evalPureInterval fnEnv ρ ic = .ok (some v1, none) :=
                (evalPureInterval_iff ..).mpr ⟨by simpa [h1, OptEndpointEval] using he1, by simp [h2, OptEndpointEval]⟩
              simp only [Nat.zero_add]; rw [hic]
              exact boundsOfIntervalWithCrop_mono (crop? := some ic) (rCrop := (some v1, none)) hNodup hDimSafe hDom hDimRel hIbPure
                hBase (by simp [hnt, hEvIc]) (by simpa [hnt] using hSubT)
                (fun ic' h => by simp at h; subst h; exact hicSafe)
            | some e2 =>
              simp only [h2] at hoiEval
              cases he2 : evalPureInt fnEnv ρ e2 with | error err => simp [he2] at hoiEval | ok v2 =>
              simp only [he2, Except.ok.injEq] at hoiEval; subst hoiEval
              have hEvIc : evalPureInterval fnEnv ρ ic = .ok (some v1, some v2) :=
                (evalPureInterval_iff ..).mpr ⟨by simpa [h1, OptEndpointEval] using he1, by simpa [h2, OptEndpointEval] using he2⟩
              simp only [Nat.zero_add]; rw [hic]
              exact boundsOfIntervalWithCrop_mono (crop? := some ic) (rCrop := (some v1, some v2)) hNodup hDimSafe hDom hDimRel hIbPure
                hBase (by simp [hnt, hEvIc]) (by simpa [hnt] using hSubT)
                (fun ic' h => by simp at h; subst h; exact hicSafe)
        · simp only [hnt, Bool.false_eq_true, ↓reduceIte, Except.ok.injEq] at hoiEval; subst hoiEval
          simp only [Nat.zero_add]; rw [hic]
          exact boundsOfIntervalWithCrop_mono (crop? := some ic) (rCrop := (none, none)) hNodup hDimSafe hDom hDimRel hIbPure
            hBase (by simp [hnt]) (by simpa [hnt] using hSubT)
            (fun ic' h => by simp at h; subst h; exact hicSafe)

theorem evalPureBox_getElem?_ok {fnEnv : PureExprEnv} {ρ : Env} :
    ∀ {xs : BoxExpr} {ys : List (Option Int × Option Int)},
      evalPureBox fnEnv ρ xs = .ok ys →
      ys.length = xs.length ∧
      ∀ (d : Nat) (iv : IntervalExpr), xs[d]? = some iv →
        ∃ oi, ys[d]? = some oi ∧ evalPureInterval fnEnv ρ iv = .ok oi
  | [], ys, h => by
    simp [evalPureBox] at h; cases h; exact ⟨rfl, by simp⟩
  | x :: rest, ys, h => by
    simp only [evalPureBox, List.mapM_cons, bind, Except.bind, pure, Except.pure] at h
    cases hx : evalPureInterval fnEnv ρ x with | error err => simp [hx] at h | ok ox =>
    simp only [hx] at h
    cases hr : rest.mapM (evalPureInterval fnEnv ρ) with | error err => simp [hr] at h | ok ors =>
    simp only [hr, Except.ok.injEq] at h; subst h
    obtain ⟨hlen, hrest⟩ := evalPureBox_getElem?_ok hr
    refine ⟨by simp [hlen], ?_⟩
    intro d iv hd
    cases d with
    | zero => simp at hd; subst hd; exact ⟨ox, rfl, hx⟩
    | succ d' => exact hrest d' iv (by simpa using hd)

theorem boxUnion_sound_left {fnEnv : PureExprEnv} {ρ : Env} {a b : BoxExpr}
    {va vb vu : List (Option Int × Option Int)}
    (hLen : b.length ≤ a.length)
    (haSafe : BoxSafe (fun _ => True) a) (hbSafe : BoxSafe (fun _ => True) b)
    (ha : evalPureBox fnEnv ρ a = .ok va) (hb : evalPureBox fnEnv ρ b = .ok vb)
    (hu : evalPureBox fnEnv ρ (boxUnion a b) = .ok vu)
    {c : Coord} (hc : MathBuf.CoordInOptBox va c) :
    MathBuf.CoordInOptBox vu c := by
  obtain ⟨_, hA⟩ := evalPureBox_getElem?_ok ha
  obtain ⟨_, hB⟩ := evalPureBox_getElem?_ok hb
  obtain ⟨hLenU, hU⟩ := evalPureBox_getElem?_ok hu
  intro d lo? hi? hd
  have hlt : d < (boxUnion a b).length := by
    have := (List.getElem?_eq_some_iff.mp hd).1; omega
  have hget : (boxUnion a b)[d]? = some (boxUnion a b)[d] := List.getElem?_eq_getElem hlt
  obtain ⟨oiU, hoiU, hevU⟩ := hU d _ hget
  rw [hd] at hoiU; simp at hoiU; subst hoiU
  have hltMax : d < max a.length b.length := by simpa [boxUnion] using hlt
  have hltA : d < a.length := by omega
  have hElem : (boxUnion a b)[d] = match a[d]?, b[d]? with
      | some ia, some ib => emptyAwareIntervalUnion ia ib
      | some ia, none => ia
      | none, some ib => ib
      | none, none => IntervalExpr.all := by
    simp [boxUnion]
  rw [hElem] at hevU
  have h1 : a[d]? = some a[d] := List.getElem?_eq_getElem hltA
  obtain ⟨oiA, hoiA, hevA⟩ := hA d a[d] h1
  have hcontA : OptIntervalContains oiA (c.getD d 0) := by
    rcases oiA with ⟨l?, h?⟩; exact hc d l? h? hoiA
  change OptIntervalContains (lo?, hi?) (c.getD d 0)
  cases h2 : b[d]? with
  | none =>
    simp only [h1, h2] at hevU; rw [hevA] at hevU; simp at hevU; rw [← hevU]; exact hcontA
  | some ib =>
    simp only [h1, h2] at hevU
    obtain ⟨oiB, _, hevB⟩ := hB d ib h2
    have hevUnion := evalPureInterval_emptyAwareIntervalUnion
      (haSafe a[d] (List.mem_of_getElem? h1)) (hbSafe ib (List.mem_of_getElem? h2)) hevA hevB
    rw [hevUnion] at hevU; simp at hevU; rw [← hevU]
    exact optIntervalEmptyAwareUnion_contains_left hcontA

theorem boxUnion_sound_right {fnEnv : PureExprEnv} {ρ : Env} {a b : BoxExpr}
    {va vb vu : List (Option Int × Option Int)}
    (hLen : a.length ≤ b.length)
    (haSafe : BoxSafe (fun _ => True) a) (hbSafe : BoxSafe (fun _ => True) b)
    (ha : evalPureBox fnEnv ρ a = .ok va) (hb : evalPureBox fnEnv ρ b = .ok vb)
    (hu : evalPureBox fnEnv ρ (boxUnion a b) = .ok vu)
    {c : Coord} (hc : MathBuf.CoordInOptBox vb c) :
    MathBuf.CoordInOptBox vu c := by
  obtain ⟨_, hA⟩ := evalPureBox_getElem?_ok ha
  obtain ⟨_, hB⟩ := evalPureBox_getElem?_ok hb
  obtain ⟨hLenU, hU⟩ := evalPureBox_getElem?_ok hu
  intro d lo? hi? hd
  have hlt : d < (boxUnion a b).length := by
    have := (List.getElem?_eq_some_iff.mp hd).1; omega
  have hget : (boxUnion a b)[d]? = some (boxUnion a b)[d] := List.getElem?_eq_getElem hlt
  obtain ⟨oiU, hoiU, hevU⟩ := hU d _ hget
  rw [hd] at hoiU; simp at hoiU; subst hoiU
  have hltMax : d < max a.length b.length := by simpa [boxUnion] using hlt
  have hltB : d < b.length := by omega
  have hElem : (boxUnion a b)[d] = match a[d]?, b[d]? with
      | some ia, some ib => emptyAwareIntervalUnion ia ib
      | some ia, none => ia
      | none, some ib => ib
      | none, none => IntervalExpr.all := by
    simp [boxUnion]
  rw [hElem] at hevU
  have h2 : b[d]? = some b[d] := List.getElem?_eq_getElem hltB
  obtain ⟨oiB, hoiB, hevB⟩ := hB d b[d] h2
  have hcontB : OptIntervalContains oiB (c.getD d 0) := by
    rcases oiB with ⟨l?, h?⟩; exact hc d l? h? hoiB
  change OptIntervalContains (lo?, hi?) (c.getD d 0)
  cases h1 : a[d]? with
  | none =>
    simp only [h1, h2] at hevU; rw [hevB] at hevU; simp at hevU; rw [← hevU]; exact hcontB
  | some ia =>
    simp only [h1, h2] at hevU
    obtain ⟨oiA, _, hevA⟩ := hA d ia h1
    have hevUnion := evalPureInterval_emptyAwareIntervalUnion
      (haSafe ia (List.mem_of_getElem? h1)) (hbSafe b[d] (List.mem_of_getElem? h2)) hevA hevB
    rw [hevUnion] at hevU; simp at hevU; rw [← hevU]
    exact optIntervalEmptyAwareUnion_contains_right hcontB

theorem boxUnion_mono_bounded {fnEnv : PureExprEnv} {ρ : Env} {a b : BoxExpr}
    {targetBox : Box}
    (haSafe : BoxSafe (fun _ => True) a) (hbSafe : BoxSafe (fun _ => True) b)
    (hA : ∀ (d : Nat) (ia : IntervalExpr) (tiv : Interval),
      a[d]? = some ia → targetBox[d]? = some tiv →
      ∃ oi, evalPureInterval fnEnv ρ ia = .ok oi ∧ OptIntervalSubset oi (some tiv.min, some tiv.max))
    (hB : ∀ (d : Nat) (ib : IntervalExpr) (tiv : Interval),
      b[d]? = some ib → targetBox[d]? = some tiv →
      ∃ oi, evalPureInterval fnEnv ρ ib = .ok oi ∧ OptIntervalSubset oi (some tiv.min, some tiv.max)) :
    ∀ (d : Nat) (iu : IntervalExpr) (tiv : Interval),
      (boxUnion a b)[d]? = some iu → targetBox[d]? = some tiv →
      ∃ oi, evalPureInterval fnEnv ρ iu = .ok oi ∧ OptIntervalSubset oi (some tiv.min, some tiv.max) := by
  intro d iu tiv hiu htiv
  by_cases hlt : d < max a.length b.length
  · simp only [boxUnion, List.getElem?_map, List.getElem?_range hlt, Option.map_some, Option.some.injEq] at hiu
    subst hiu
    cases h1 : a[d]? with
    | none =>
      cases h2 : b[d]? with
      | none => simp at h1 h2; omega
      | some ib => exact hB d ib tiv h2 htiv
    | some ia =>
      cases h2 : b[d]? with
      | none => exact hA d ia tiv h1 htiv
      | some ib =>
        obtain ⟨oiA, hevA, hsubA⟩ := hA d ia tiv h1 htiv
        obtain ⟨oiB, hevB, hsubB⟩ := hB d ib tiv h2 htiv
        exact ⟨optIntervalEmptyAwareUnion oiA oiB,
          evalPureInterval_emptyAwareIntervalUnion
            (haSafe ia (List.mem_of_getElem? h1)) (hbSafe ib (List.mem_of_getElem? h2)) hevA hevB,
          optIntervalEmptyAwareUnion_subset_bounded hsubA hsubB⟩
  · have hge : (boxUnion a b).length ≤ d := by simp [boxUnion]; omega
    rw [List.getElem?_eq_none hge] at hiu; simp at hiu

theorem boxIntersect_sound {fnEnv : PureExprEnv} {ρ : Env} {a b : BoxExpr}
    {va vb vi : List (Option Int × Option Int)}
    (hbSafe : BoxSafe (fun _ => True) b)
    (ha : evalPureBox fnEnv ρ a = .ok va) (hb : evalPureBox fnEnv ρ b = .ok vb)
    (hi : evalPureBox fnEnv ρ (boxIntersect a b) = .ok vi)
    {c : Coord} (hcA : MathBuf.CoordInOptBox va c) (hcB : MathBuf.CoordInOptBox vb c) :
    MathBuf.CoordInOptBox vi c := by
  obtain ⟨_, hA⟩ := evalPureBox_getElem?_ok ha
  obtain ⟨_, hB⟩ := evalPureBox_getElem?_ok hb
  obtain ⟨hLenI, hI⟩ := evalPureBox_getElem?_ok hi
  intro d lo? hi? hd
  have hlt : d < (boxIntersect a b).length := by
    have := (List.getElem?_eq_some_iff.mp hd).1; omega
  have hget : (boxIntersect a b)[d]? = some (boxIntersect a b)[d] := List.getElem?_eq_getElem hlt
  obtain ⟨oiI, hoiI, hevI⟩ := hI d _ hget
  rw [hd] at hoiI; simp at hoiI; subst hoiI
  have hElem : (boxIntersect a b)[d] = match a[d]?, b[d]? with
      | some ia, some ib => IntervalExpr.intersect ia ib
      | some ia, none => ia
      | none, some ib => ib
      | none, none => IntervalExpr.all := by
    simp [boxIntersect]
  rw [hElem] at hevI
  change OptIntervalContains (lo?, hi?) (c.getD d 0)
  cases h1 : a[d]? with
  | none =>
    cases h2 : b[d]? with
    | none =>
      simp [h1, h2, IntervalExpr.all, evalPureInterval, bind, Except.bind] at hevI
      rcases hevI with ⟨rfl, rfl⟩; exact ⟨by simp, by simp⟩
    | some ib =>
      simp only [h1, h2] at hevI
      obtain ⟨oiB, hoiB, hevB⟩ := hB d ib h2
      rw [hevB] at hevI; simp at hevI
      have hcontB : OptIntervalContains oiB (c.getD d 0) := by
        rcases oiB with ⟨l?, h?⟩; exact hcB d l? h? hoiB
      rw [← hevI]; exact hcontB
  | some ia =>
    obtain ⟨oiA, hoiA, hevA⟩ := hA d ia h1
    have hcontA : OptIntervalContains oiA (c.getD d 0) := by
      rcases oiA with ⟨l?, h?⟩; exact hcA d l? h? hoiA
    cases h2 : b[d]? with
    | none =>
      simp only [h1, h2] at hevI; rw [hevA] at hevI; simp at hevI; rw [← hevI]; exact hcontA
    | some ib =>
      simp only [h1, h2] at hevI
      obtain ⟨oiB, hoiB, hevB⟩ := hB d ib h2
      have hcontB : OptIntervalContains oiB (c.getD d 0) := by
        rcases oiB with ⟨l?, h?⟩; exact hcB d l? h? hoiB
      have hevInt := evalPureInterval_intersect (hbSafe ib (List.mem_of_getElem? h2)) hevA hevB
      rw [hevInt] at hevI; simp at hevI; rw [← hevI]
      exact (optIntervalIntersect_contains_iff oiA oiB (c.getD d 0)).mpr ⟨hcontA, hcontB⟩

/-! ### `dropSlicedCoords` ↔ `unslicedDim` and `computeInputBounds_sound` -/

private theorem unslicedDim_fold_shift (slices : List (Option Expr)) (k d : Nat) :
    (slices.zipIdx (k + 1)).foldl (fun od (s?, sliceD) =>
      if sliceD ≤ od && s?.isSome then od + 1 else od) (d + 1) =
    (slices.zipIdx k).foldl (fun od (s?, sliceD) =>
      if sliceD ≤ od && s?.isSome then od + 1 else od) d + 1 := by
  induction slices generalizing k d with
  | nil => rfl
  | cons s rest ih =>
    simp only [List.zipIdx_cons, List.foldl_cons]
    by_cases h1 : k ≤ d && s.isSome
    · have h2 : (k + 1 ≤ d + 1 && s.isSome) = true := by
        simp only [Bool.and_eq_true, decide_eq_true_eq] at h1 ⊢; exact ⟨by omega, h1.2⟩
      simp only [h1, h2, ↓reduceIte]; exact ih (k + 1) (d + 1)
    · have h2 : (k + 1 ≤ d + 1 && s.isSome) = false := by
        cases hs : s.isSome with
        | false => simp
        | true =>
          simp only [hs, Bool.and_true, decide_eq_true_eq] at h1
          simp [show ¬ (k + 1 ≤ d + 1) by omega]
      simp only [h1, h2, Bool.false_eq_true, ↓reduceIte]; exact ih (k + 1) d

private theorem unslicedDim_cons_none (rest : List (Option Expr)) (d : Nat) :
    unslicedDim (none :: rest) d =
      match d with
      | 0 => 0
      | d' + 1 => unslicedDim rest d' + 1 := by
  unfold unslicedDim
  simp only [List.zipIdx_cons, List.foldl_cons, Option.isSome_none, Bool.and_false,
    Bool.false_eq_true, ↓reduceIte]
  cases d with
  | zero =>
    suffices ∀ (l : List (Option Expr)) (k : Nat), 0 < k →
        (l.zipIdx k).foldl (fun od (s?, sliceD) =>
          if sliceD ≤ od && s?.isSome then od + 1 else od) 0 = 0 from
      this rest 1 (by omega)
    intro l
    induction l with
    | nil => intro _ _; rfl
    | cons s rs ih =>
      intro k hk; simp only [List.zipIdx_cons, List.foldl_cons]
      have h0 : (k ≤ 0 && s.isSome) = false := by simp [show ¬ (k ≤ 0) by omega]
      simp only [h0, Bool.false_eq_true, ↓reduceIte]; exact ih (k + 1) (by omega)
  | succ d' => exact unslicedDim_fold_shift rest 0 d'

private theorem unslicedDim_cons_some (e : Expr) (rest : List (Option Expr)) (d : Nat) :
    unslicedDim (some e :: rest) d = unslicedDim rest d + 1 := by
  unfold unslicedDim
  simp only [List.zipIdx_cons, List.foldl_cons, Nat.zero_le, decide_true, Option.isSome_some,
    Bool.and_self, ↓reduceIte]
  exact unslicedDim_fold_shift rest 0 d

private theorem dropSlicedCoords_cons (s? : Option Expr) (rest : List (Option Expr))
    (x : Int) (xs : Coord) :
    dropSlicedCoords (s? :: rest) (x :: xs) =
      match s? with
      | some _ => dropSlicedCoords rest xs
      | none => x :: dropSlicedCoords rest xs := by
  unfold dropSlicedCoords
  simp only [List.zipIdx_cons, List.filterMap_cons, List.getElem?_cons_zero]
  have hShift : ∀ (ys : Coord) (k : Nat),
      (ys.zipIdx (k + 1)).filterMap (fun p =>
        match (s? :: rest)[p.2]? with | some (some _) => none | _ => some p.1) =
      (ys.zipIdx k).filterMap (fun p =>
        match rest[p.2]? with | some (some _) => none | _ => some p.1) := by
    intro ys
    induction ys with
    | nil => intro _; rfl
    | cons y ys' ih =>
      intro k; simp only [List.zipIdx_cons, List.filterMap_cons, List.getElem?_cons_succ]
      cases rest[k]? with
      | none => simp [ih (k + 1)]
      | some o => cases o <;> simp [ih (k + 1)]
  cases s? with
  | none => exact congrArg (x :: ·) (hShift xs 0)
  | some _ => exact hShift xs 0

/-- Indexing into `dropSlicedCoords slices c` at `d` equals indexing into `c` at `unslicedDim slices d`. -/
theorem dropSlicedCoords_getD_eq_unslicedDim (slices : List (Option Expr)) :
    ∀ (c : Coord) (d : Nat),
      (dropSlicedCoords slices c).getD d 0 = c.getD (unslicedDim slices d) 0 := by
  induction slices with
  | nil =>
    intro c d
    have hdrop : dropSlicedCoords [] c = c := by
      unfold dropSlicedCoords
      suffices ∀ (ys : Coord) (k : Nat),
          (ys.zipIdx k).filterMap (fun (y, d) =>
            match ([] : List (Option Expr))[d]? with | some (some _) => none | _ => some y) = ys from
        this c 0
      intro ys
      induction ys with
      | nil => intro _; rfl
      | cons y ys' _ => intro k; simp [List.zipIdx_cons]
    simp [hdrop, unslicedDim]
  | cons s? rest ih =>
    intro c d
    cases c with
    | nil => simp [dropSlicedCoords]
    | cons x xs =>
      rw [dropSlicedCoords_cons]
      cases s? with
      | some e => rw [unslicedDim_cons_some]; simpa using ih xs d
      | none =>
        rw [unslicedDim_cons_none]
        cases d with
        | zero => simp
        | succ d' => simpa [List.getD_cons_succ] using ih xs d'

theorem bindOutputCoords_lookup_mem (ρ : Env) {dims : List Var} (hnodup : dims.Nodup)
    (c : Coord) {d : Nat} {v : Var} (hd : dims[d]? = some v) :
    bindOutputCoords ρ dims c v = some (.int (c.getD d 0)) := by
  unfold bindOutputCoords
  suffices ∀ (ds : List Var) (k : Nat) (e : Env),
      ds.Nodup →
      ∀ (i : Nat) (w : Var), ds[i]? = some w →
      (ds.zipIdx k).foldl (fun env (u, idx) => env.set u (.int (c.getD idx 0))) e w =
        some (.int (c.getD (k + i) 0)) by
    simpa using this dims 0 ρ hnodup d v hd
  intro ds
  induction ds with
  | nil => intro _ _ _ _ _ h; simp at h
  | cons u us ih =>
    intro k e hnd i w hi
    simp only [List.nodup_cons] at hnd
    simp only [List.zipIdx_cons, List.foldl_cons]
    cases i with
    | zero =>
      simp only [List.getElem?_cons_zero, Option.some.injEq] at hi; subst hi
      have hPres : ∀ (xs : List Var) (m : Nat) (env : Env),
          u ∉ xs → (xs.zipIdx m).foldl (fun env' (z, idx) => env'.set z (.int (c.getD idx 0))) env u = env u := by
        intro xs
        induction xs with
        | nil => intro _ _ _; rfl
        | cons z zs ihz =>
          intro m env hnot
          simp only [List.mem_cons, not_or] at hnot
          simp only [List.zipIdx_cons, List.foldl_cons]
          rw [ihz (m + 1) _ hnot.2, Env.set_ne _ _ hnot.1]
      rw [hPres us (k + 1) _ hnd.1, Env.set_same]; simp
    | succ i' =>
      simp only [List.getElem?_cons_succ] at hi
      have := ih (k + 1) (e.set u (.int (c.getD k 0))) hnd.2 i' w hi
      simpa [Nat.add_assoc, Nat.add_comm 1 i'] using this

theorem bindOutputCoords_lookup_not_mem (ρ : Env) (dims : List Var) (c : Coord)
    {v : Var} (hnot : v ∉ dims) :
    bindOutputCoords ρ dims c v = ρ v := by
  unfold bindOutputCoords
  suffices ∀ (ds : List Var) (k : Nat) (e : Env),
      v ∉ ds → (ds.zipIdx k).foldl (fun env (u, idx) => env.set u (.int (c.getD idx 0))) e v = e v from
    this dims 0 ρ hnot
  intro ds
  induction ds with
  | nil => intro _ _ _; rfl
  | cons u us ih =>
    intro k e hnm
    simp only [List.mem_cons, not_or] at hnm
    simp only [List.zipIdx_cons, List.foldl_cons]
    rw [ih (k + 1) _ hnm.2, Env.set_ne _ _ hnm.1]

/-- **Top-Level Soundness of `computeInputBounds`**:
    For any output `o = f.outputs[j]` and any coordinate `c` in `evalOutBoxes[j]`,
    every input coordinate `cIn` required by `inp.bounds` (at `c`) and `inp.inputCrop`
    lies inside `evalPureBox fnEnv ρ (computeInputBounds f inp outBoxes)`. -/
theorem computeInputBounds_sound {fnEnv : PureExprEnv} {ρ : Env}
    {f : Func} {inp : FuncInput} {outBoxes : List BoxExpr}
    {evalOutBoxes : List (List (Option Int × Option Int))}
    (hLen : outBoxes.length = f.outputs.length)
    (hEvalLen : evalOutBoxes.length = outBoxes.length)
    (hBoxesSafe : ∀ ob ∈ outBoxes, BoxSafe (fun _ => True) ob)
    (hBoxesEval : ∀ (k : Nat) (ob : BoxExpr) (eob : List (Option Int × Option Int)),
      outBoxes[k]? = some ob → evalOutBoxes[k]? = some eob →
      evalPureBox fnEnv ρ ob = .ok eob ∧ ∀ oi ∈ eob, ∃ lo hi, oi = (some lo, some hi))
    (hBoundsSafe : ∀ iv ∈ inp.bounds,
      (∀ e, iv.min = some e → isPureExpr e = true ∧ exprHasNoBufField e = true) ∧
      (∀ e, iv.max = some e → isPureExpr e = true ∧ exprHasNoBufField e = true))
    (hCropSafe : BoxSafe (fun _ => True) inp.inputCrop)
    {j : Nat} {o : FuncOutput} {eob : List (Option Int × Option Int)}
    (ho : f.outputs[j]? = some o)
    (heob : evalOutBoxes[j]? = some eob)
    (hDimsUnique : o.dims.Nodup)
    (hAllDimVarsInO : ∀ o' ∈ f.outputs, ∀ v ∈ o'.dims, v ∈ o.dims)
    (hDimsInRange : ∀ d < o.dims.length, unslicedDim inp.outputSlice d < eob.length)
    {c : Coord}
    (hc : MathBuf.CoordInOptBox eob c)
    {reqBox cropBox compBox : List (Option Int × Option Int)}
    (hReq : evalPureBox fnEnv (bindOutputCoords ρ o.dims (dropSlicedCoords inp.outputSlice c)) inp.bounds = .ok reqBox)
    (hCrop : evalPureBox fnEnv ρ inp.inputCrop = .ok cropBox)
    (hComp : evalPureBox fnEnv ρ (computeInputBounds f inp outBoxes) = .ok compBox)
    {cIn : Coord}
    (hcReq : MathBuf.CoordInOptBox reqBox cIn)
    (hcCrop : MathBuf.CoordInOptBox cropBox cIn) :
    MathBuf.CoordInOptBox compBox cIn := by
  let dimEnv := collectSymOutputDimEnv f inp.outputSlice outBoxes
  let ρ' := bindOutputCoords ρ o.dims (dropSlicedCoords inp.outputSlice c)
  have hNodup := collectSymOutputDimEnv_nodup f inp.outputSlice outBoxes
  have hDimSafe := collectSymOutputDimEnv_safe hBoxesSafe (f := f) (slices := inp.outputSlice)
  have hDimAllBound : ∀ p ∈ dimEnv,
      ∃ lo hi xv, evalPureInterval fnEnv ρ p.2 = .ok (some lo, some hi) ∧
        ρ' p.1 = some (.int xv) ∧ lo ≤ xv ∧ xv ≤ hi := by
    let foldStep (env : List (Var × IntervalExpr)) (p : FuncOutput × BoxExpr) :=
      (p.1.dims.zipIdx).foldl (fun env' (dv, d) =>
        match p.2[unslicedDim inp.outputSlice d]? with
        | some iv => updateDimEnv env' dv iv
        | none => env') env
    have hUpdateEval : ∀ {env : List (Var × IntervalExpr)} {dv : Var} {iv : IntervalExpr} {lo hi : Int},
        (env.map Prod.fst).Nodup →
        (∀ q ∈ env, IntervalSafe (fun _ => True) q.2) →
        (∀ q ∈ env, ∃ l h, evalPureInterval fnEnv ρ q.2 = .ok (some l, some h)) →
        IntervalSafe (fun _ => True) iv →
        evalPureInterval fnEnv ρ iv = .ok (some lo, some hi) →
        ∀ q ∈ updateDimEnv env dv iv, ∃ l h, evalPureInterval fnEnv ρ q.2 = .ok (some l, some h) := by
      intro env dv iv lo hi hnd hsf hev hsfIv hevIv q hq
      have hlk := (mem_dimEnv_iff_lookup (updateDimEnv_nodup hnd dv iv)).mp hq
      by_cases hqdv : q.1 = dv
      · rw [hqdv, dimEnvLookup_updateDimEnv_same hnd dv iv] at hlk
        cases hprev : dimEnvLookup env dv with
        | none => simp only [hprev, Option.some.injEq] at hlk; rw [← hlk]; exact ⟨lo, hi, hevIv⟩
        | some prev =>
          simp only [hprev, Option.some.injEq] at hlk; rw [← hlk]
          have hmemP := (mem_dimEnv_iff_lookup hnd).mpr hprev
          obtain ⟨lP, hP, hevP⟩ := hev (dv, prev) hmemP
          have hU := evalPureInterval_emptyAwareIntervalUnion (hsf _ hmemP) hsfIv hevP hevIv
          unfold optIntervalEmptyAwareUnion at hU
          by_cases h1 : hP < lP
          · simp only [h1, ↓reduceIte] at hU; exact ⟨lo, hi, hU⟩
          · by_cases h2 : hi < lo
            · simp only [h1, h2, ↓reduceIte] at hU; exact ⟨lP, hP, hU⟩
            · simp only [h1, h2, ↓reduceIte] at hU; exact ⟨min lP lo, max hP hi, hU⟩
      · rw [dimEnvLookup_updateDimEnv_ne hqdv iv] at hlk
        exact hev q ((mem_dimEnv_iff_lookup hnd).mpr hlk)
    have hUpdateContains : ∀ {env : List (Var × IntervalExpr)} {dv : Var} {iv : IntervalExpr} {lo hi : Int},
        (env.map Prod.fst).Nodup →
        (∀ q ∈ env, IntervalSafe (fun _ => True) q.2) →
        (∀ q ∈ env, ∃ l h, evalPureInterval fnEnv ρ q.2 = .ok (some l, some h)) →
        IntervalSafe (fun _ => True) iv →
        evalPureInterval fnEnv ρ iv = .ok (some lo, some hi) →
        ∀ {v : Var} {x : Int} {iv0 : IntervalExpr},
          dimEnvLookup env v = some iv0 →
          (∀ oi, evalPureInterval fnEnv ρ iv0 = .ok oi → OptIntervalContains oi x) →
          ∃ iv1, dimEnvLookup (updateDimEnv env dv iv) v = some iv1 ∧
            ∀ oi, evalPureInterval fnEnv ρ iv1 = .ok oi → OptIntervalContains oi x := by
      intro env dv iv lo hi hnd hsf hev hsfIv hevIv v x iv0 hlk0 hcont0
      by_cases hvd : v = dv
      · subst hvd; rw [dimEnvLookup_updateDimEnv_same hnd v iv, hlk0]
        refine ⟨emptyAwareIntervalUnion iv0 iv, rfl, fun oi hoi => ?_⟩
        have hmem0 := (mem_dimEnv_iff_lookup hnd).mpr hlk0
        obtain ⟨l0, h0, hev0⟩ := hev (v, iv0) hmem0
        have hU := evalPureInterval_emptyAwareIntervalUnion (hsf _ hmem0) hsfIv hev0 hevIv
        rw [hU] at hoi; simp at hoi; subst hoi
        exact optIntervalEmptyAwareUnion_contains_left (hcont0 _ hev0)
      · rw [dimEnvLookup_updateDimEnv_ne hvd iv]; exact ⟨iv0, hlk0, hcont0⟩
    have hObJ : ∃ obJ, outBoxes[j]? = some obJ := by
      have hlt := (List.getElem?_eq_some_iff.mp ho).1
      exact ⟨outBoxes[j]'(by omega), List.getElem?_eq_getElem (by omega)⟩
    obtain ⟨obJ, hobJ⟩ := hObJ
    obtain ⟨hevObJ, hBndObJ⟩ := hBoxesEval j obJ eob hobJ heob
    have hPairsAll : ∀ (k : Nat) (o' : FuncOutput) (ob' : BoxExpr),
        (f.outputs.zip outBoxes)[k]? = some (o', ob') →
        BoxSafe (fun _ => True) ob' ∧ (∀ v ∈ o'.dims, v ∈ o.dims) ∧
        ∀ iv ∈ ob', ∃ l h, evalPureInterval fnEnv ρ iv = .ok (some l, some h) := by
      intro k o' ob' hk
      have hkLt : k < (f.outputs.zip outBoxes).length := (List.getElem?_eq_some_iff.mp hk).1
      have hk1 : k < f.outputs.length := by simp at hkLt; omega
      have hk2 : k < outBoxes.length := by simp at hkLt; omega
      have hgetZ : (f.outputs.zip outBoxes)[k] = (f.outputs[k], outBoxes[k]) := List.getElem_zip
      rw [List.getElem?_eq_getElem hkLt, hgetZ, Option.some.injEq, Prod.mk.injEq] at hk
      rcases hk with ⟨rfl, rfl⟩
      have hlt : k < evalOutBoxes.length := by omega
      obtain ⟨hev, hbnd⟩ := hBoxesEval k outBoxes[k] evalOutBoxes[k] (List.getElem?_eq_getElem hk2) (List.getElem?_eq_getElem hlt)
      obtain ⟨_, hMap⟩ := evalPureBox_getElem?_ok hev
      refine ⟨hBoxesSafe _ (List.getElem_mem hk2), hAllDimVarsInO _ (List.getElem_mem hk1), ?_⟩
      intro iv hiv; obtain ⟨d, hd, hget⟩ := List.getElem_of_mem hiv
      obtain ⟨oi, hoi, hevIv⟩ := hMap d iv (by rw [List.getElem?_eq_getElem hd, hget])
      obtain ⟨l, h, rfl⟩ := hbnd oi (List.mem_of_getElem? hoi); exact ⟨l, h, hevIv⟩
    have hStepPres : ∀ (p : FuncOutput × BoxExpr) (env : List (Var × IntervalExpr)),
        (env.map Prod.fst).Nodup →
        (∀ q ∈ env, IntervalSafe (fun _ => True) q.2) →
        (∀ q ∈ env, q.1 ∈ o.dims) →
        (∀ q ∈ env, ∃ l h, evalPureInterval fnEnv ρ q.2 = .ok (some l, some h)) →
        BoxSafe (fun _ => True) p.2 →
        (∀ v ∈ p.1.dims, v ∈ o.dims) →
        (∀ iv ∈ p.2, ∃ l h, evalPureInterval fnEnv ρ iv = .ok (some l, some h)) →
        ((foldStep env p).map Prod.fst).Nodup ∧
        (∀ q ∈ foldStep env p, IntervalSafe (fun _ => True) q.2) ∧
        (∀ q ∈ foldStep env p, q.1 ∈ o.dims) ∧
        (∀ q ∈ foldStep env p, ∃ l h, evalPureInterval fnEnv ρ q.2 = .ok (some l, some h)) ∧
        (∀ v x iv0, dimEnvLookup env v = some iv0 →
          (∀ oi, evalPureInterval fnEnv ρ iv0 = .ok oi → OptIntervalContains oi x) →
          ∃ iv1, dimEnvLookup (foldStep env p) v = some iv1 ∧
            ∀ oi, evalPureInterval fnEnv ρ iv1 = .ok oi → OptIntervalContains oi x) := by
      intro p env hnd hsf hkeys hev hpb hpkeys hpev
      unfold foldStep
      suffices ∀ (ds : List (Var × Nat)) (e : List (Var × IntervalExpr)),
          (∀ q ∈ ds, q.1 ∈ o.dims) →
          (e.map Prod.fst).Nodup →
          (∀ q ∈ e, IntervalSafe (fun _ => True) q.2) →
          (∀ q ∈ e, q.1 ∈ o.dims) →
          (∀ q ∈ e, ∃ l h, evalPureInterval fnEnv ρ q.2 = .ok (some l, some h)) →
          let e' := ds.foldl (fun env' (dv, d) =>
            match p.2[unslicedDim inp.outputSlice d]? with
            | some iv => updateDimEnv env' dv iv
            | none => env') e
          (e'.map Prod.fst).Nodup ∧
          (∀ q ∈ e', IntervalSafe (fun _ => True) q.2) ∧
          (∀ q ∈ e', q.1 ∈ o.dims) ∧
          (∀ q ∈ e', ∃ l h, evalPureInterval fnEnv ρ q.2 = .ok (some l, some h)) ∧
          (∀ v x iv0, dimEnvLookup e v = some iv0 →
            (∀ oi, evalPureInterval fnEnv ρ iv0 = .ok oi → OptIntervalContains oi x) →
            ∃ iv1, dimEnvLookup e' v = some iv1 ∧
              ∀ oi, evalPureInterval fnEnv ρ iv1 = .ok oi → OptIntervalContains oi x) by
        apply this (p.1.dims.zipIdx) env _ hnd hsf hkeys hev
        intro q hq
        obtain ⟨k, hk, hget⟩ := List.getElem_of_mem hq
        have hk' : k < p.1.dims.length := by simpa using hk
        rw [List.getElem_zipIdx] at hget
        exact hpkeys q.1 (by rw [← hget]; exact List.getElem_mem hk')
      intro ds
      induction ds with
      | nil => intro e _ h1 h2 h3 h4; exact ⟨h1, h2, h3, h4, fun _ _ iv0 hlk hc0 => ⟨iv0, hlk, hc0⟩⟩
      | cons hd rest ih =>
        intro e hds h1 h2 h3 h4; rcases hd with ⟨dv, d⟩; simp only [List.foldl_cons]
        cases hget : p.2[unslicedDim inp.outputSlice d]? with
        | none => exact ih e (fun q hq => hds q (List.mem_cons_of_mem _ hq)) h1 h2 h3 h4
        | some iv =>
          have hsIv := hpb iv (List.mem_of_getElem? hget)
          obtain ⟨lo, hi, hevIv⟩ := hpev iv (List.mem_of_getElem? hget)
          have hKeysU : ∀ q ∈ updateDimEnv e dv iv, q.1 ∈ o.dims := by
            intro q hq
            have hlk := (mem_dimEnv_iff_lookup (updateDimEnv_nodup h1 dv iv)).mp hq
            by_cases hqd : q.1 = dv
            · rw [hqd]; exact hds (dv, d) List.mem_cons_self
            · rw [dimEnvLookup_updateDimEnv_ne hqd iv] at hlk
              exact h3 q ((mem_dimEnv_iff_lookup h1).mpr hlk)
          obtain ⟨r1, r2, r3, r4, r5⟩ := ih (updateDimEnv e dv iv)
            (fun q hq => hds q (List.mem_cons_of_mem _ hq))
            (updateDimEnv_nodup h1 dv iv) (updateDimEnv_safe h2 hsIv) hKeysU
            (hUpdateEval h1 h2 h4 hsIv hevIv)
          refine ⟨r1, r2, r3, r4, fun v x iv0 hlk0 hc0 => ?_⟩
          obtain ⟨ivMid, hlkMid, hcMid⟩ := hUpdateContains h1 h2 h4 hsIv hevIv hlk0 hc0
          exact r5 v x ivMid hlkMid hcMid
    have hStepEstablishes : ∀ (env : List (Var × IntervalExpr)),
        (env.map Prod.fst).Nodup →
        (∀ q ∈ env, IntervalSafe (fun _ => True) q.2) →
        (∀ q ∈ env, ∃ l h, evalPureInterval fnEnv ρ q.2 = .ok (some l, some h)) →
        ∀ (d : Nat) (v : Var), o.dims[d]? = some v →
          ∃ iv1, dimEnvLookup (foldStep env (o, obJ)) v = some iv1 ∧
            ∀ oi, evalPureInterval fnEnv ρ iv1 = .ok oi →
              OptIntervalContains oi (c.getD (unslicedDim inp.outputSlice d) 0) := by
      intro env hnd hsf hev d v hv
      obtain ⟨hLenObJ, hMapObJ⟩ := evalPureBox_getElem?_ok hevObJ
      have hObJSafe := hBoxesSafe obJ (List.mem_of_getElem? hobJ)
      have hObJEv : ∀ iv ∈ obJ, ∃ l h, evalPureInterval fnEnv ρ iv = .ok (some l, some h) := by
        intro iv hiv; obtain ⟨k, hk, hget⟩ := List.getElem_of_mem hiv
        obtain ⟨oi, hoi, hevIv⟩ := hMapObJ k iv (by rw [List.getElem?_eq_getElem hk, hget])
        obtain ⟨l, h, rfl⟩ := hBndObJ oi (List.mem_of_getElem? hoi); exact ⟨l, h, hevIv⟩
      have hdLt : d < o.dims.length := (List.getElem?_eq_some_iff.mp hv).1
      have hSplit : o.dims.zipIdx = (o.dims.zipIdx).take d ++ [(v, d)] ++ (o.dims.zipIdx).drop (d + 1) := by
        have hlenZ : d < (o.dims.zipIdx).length := by simp [hdLt]
        have hgetZ : (o.dims.zipIdx)[d] = (v, d) := by
          rw [List.getElem_zipIdx]; simp only [Nat.zero_add, Prod.mk.injEq, and_true]
          exact Option.some.inj (by rw [← List.getElem?_eq_getElem hdLt, hv])
        conv_lhs => rw [← List.take_append_drop d (o.dims.zipIdx)]
        rw [List.drop_eq_getElem_cons hlenZ, hgetZ]; simp [List.append_assoc]
      have hFoldPres : ∀ (ds : List (Var × Nat)) (e : List (Var × IntervalExpr)),
          (e.map Prod.fst).Nodup →
          (∀ q ∈ e, IntervalSafe (fun _ => True) q.2) →
          (∀ q ∈ e, ∃ l h, evalPureInterval fnEnv ρ q.2 = .ok (some l, some h)) →
          let e' := ds.foldl (fun env' (dv, idx) =>
            match obJ[unslicedDim inp.outputSlice idx]? with
            | some iv => updateDimEnv env' dv iv
            | none => env') e
          (e'.map Prod.fst).Nodup ∧
          (∀ q ∈ e', IntervalSafe (fun _ => True) q.2) ∧
          (∀ q ∈ e', ∃ l h, evalPureInterval fnEnv ρ q.2 = .ok (some l, some h)) ∧
          (∀ w x iv0, dimEnvLookup e w = some iv0 →
            (∀ oi, evalPureInterval fnEnv ρ iv0 = .ok oi → OptIntervalContains oi x) →
            ∃ iv1, dimEnvLookup e' w = some iv1 ∧
              ∀ oi, evalPureInterval fnEnv ρ iv1 = .ok oi → OptIntervalContains oi x) := by
        intro ds
        induction ds with
        | nil => intro e h1 h2 h3; exact ⟨h1, h2, h3, fun _ _ iv0 hlk hc0 => ⟨iv0, hlk, hc0⟩⟩
        | cons q qs ihq =>
          intro e h1 h2 h3; rcases q with ⟨dv, idx⟩; simp only [List.foldl_cons]
          cases hget : obJ[unslicedDim inp.outputSlice idx]? with
          | none => exact ihq e h1 h2 h3
          | some iv =>
            have hsIv := hObJSafe iv (List.mem_of_getElem? hget)
            obtain ⟨lo, hi, hevIv⟩ := hObJEv iv (List.mem_of_getElem? hget)
            obtain ⟨r1, r2, r3, r4⟩ := ihq (updateDimEnv e dv iv)
              (updateDimEnv_nodup h1 dv iv) (updateDimEnv_safe h2 hsIv) (hUpdateEval h1 h2 h3 hsIv hevIv)
            exact ⟨r1, r2, r3, fun w x iv0 hlk0 hc0 => by
              obtain ⟨ivM, hlkM, hcM⟩ := hUpdateContains h1 h2 h3 hsIv hevIv hlk0 hc0
              exact r4 w x ivM hlkM hcM⟩
      unfold foldStep
      rw [hSplit, List.foldl_append, List.foldl_append]; simp only [List.foldl_cons, List.foldl_nil]
      obtain ⟨hnd1, hsf1, hev1, _⟩ := hFoldPres ((o.dims.zipIdx).take d) env hnd hsf hev
      set e1 := ((o.dims.zipIdx).take d).foldl (fun env' (dv, idx) =>
        match obJ[unslicedDim inp.outputSlice idx]? with
        | some iv => updateDimEnv env' dv iv
        | none => env') env
      have hodLt : unslicedDim inp.outputSlice d < obJ.length := by have := hDimsInRange d hdLt; omega
      have hObGet : obJ[unslicedDim inp.outputSlice d]? = some obJ[unslicedDim inp.outputSlice d] :=
        List.getElem?_eq_getElem hodLt
      simp only [hObGet]
      set ivD := obJ[unslicedDim inp.outputSlice d]
      have hsIvD := hObJSafe ivD (List.mem_of_getElem? hObGet)
      obtain ⟨oiD, hoiD, hevIvD⟩ := hMapObJ (unslicedDim inp.outputSlice d) ivD hObGet
      obtain ⟨loD, hiD, rfl⟩ := hBndObJ oiD (List.mem_of_getElem? hoiD)
      have hcD : OptIntervalContains (some loD, some hiD) (c.getD (unslicedDim inp.outputSlice d) 0) :=
        hc (unslicedDim inp.outputSlice d) (some loD) (some hiD) hoiD
      have hMid : ∃ ivM, dimEnvLookup (updateDimEnv e1 v ivD) v = some ivM ∧
          ∀ oi, evalPureInterval fnEnv ρ ivM = .ok oi →
            OptIntervalContains oi (c.getD (unslicedDim inp.outputSlice d) 0) := by
        rw [dimEnvLookup_updateDimEnv_same hnd1 v ivD]
        cases hprev : dimEnvLookup e1 v with
        | none =>
          refine ⟨ivD, rfl, fun oi hoi => ?_⟩
          rw [hevIvD] at hoi; simp at hoi; subst hoi; exact hcD
        | some prev =>
          refine ⟨emptyAwareIntervalUnion prev ivD, rfl, fun oi hoi => ?_⟩
          have hmemP := (mem_dimEnv_iff_lookup hnd1).mpr hprev
          obtain ⟨lP, hP, hevP⟩ := hev1 (v, prev) hmemP
          have hU := evalPureInterval_emptyAwareIntervalUnion (hsf1 _ hmemP) hsIvD hevP hevIvD
          rw [hU] at hoi; simp at hoi; subst hoi
          exact optIntervalEmptyAwareUnion_contains_right hcD
      obtain ⟨ivM, hlkM, hcM⟩ := hMid
      obtain ⟨_, _, _, hAfter⟩ := hFoldPres ((o.dims.zipIdx).drop (d + 1)) (updateDimEnv e1 v ivD)
        (updateDimEnv_nodup hnd1 v ivD) (updateDimEnv_safe hsf1 hsIvD)
        (hUpdateEval hnd1 hsf1 hev1 hsIvD hevIvD)
      exact hAfter v _ ivM hlkM hcM
    have hjLt : j < (f.outputs.zip outBoxes).length := by
      have := (List.getElem?_eq_some_iff.mp ho).1; simp [hLen, this]
    have hgetJ : (f.outputs.zip outBoxes)[j] = (o, obJ) := by
      rw [List.getElem_zip]; simp only [Prod.mk.injEq]
      exact ⟨Option.some.inj (by rw [← List.getElem?_eq_getElem (by simp at hjLt; omega), ho]),
             Option.some.inj (by rw [← List.getElem?_eq_getElem (by simp at hjLt; omega), hobJ])⟩
    have hSplitPairs : f.outputs.zip outBoxes =
        (f.outputs.zip outBoxes).take j ++ [(o, obJ)] ++ (f.outputs.zip outBoxes).drop (j + 1) := by
      conv_lhs => rw [← List.take_append_drop j (f.outputs.zip outBoxes)]
      rw [List.drop_eq_getElem_cons hjLt, hgetJ]; simp [List.append_assoc]
    have hListPres : ∀ (ps : List (FuncOutput × BoxExpr)) (env : List (Var × IntervalExpr)),
        (∀ p ∈ ps, BoxSafe (fun _ => True) p.2 ∧ (∀ v ∈ p.1.dims, v ∈ o.dims) ∧
          ∀ iv ∈ p.2, ∃ l h, evalPureInterval fnEnv ρ iv = .ok (some l, some h)) →
        (env.map Prod.fst).Nodup →
        (∀ q ∈ env, IntervalSafe (fun _ => True) q.2) →
        (∀ q ∈ env, q.1 ∈ o.dims) →
        (∀ q ∈ env, ∃ l h, evalPureInterval fnEnv ρ q.2 = .ok (some l, some h)) →
        let e' := ps.foldl foldStep env
        (e'.map Prod.fst).Nodup ∧
        (∀ q ∈ e', IntervalSafe (fun _ => True) q.2) ∧
        (∀ q ∈ e', q.1 ∈ o.dims) ∧
        (∀ q ∈ e', ∃ l h, evalPureInterval fnEnv ρ q.2 = .ok (some l, some h)) ∧
        (∀ v x iv0, dimEnvLookup env v = some iv0 →
          (∀ oi, evalPureInterval fnEnv ρ iv0 = .ok oi → OptIntervalContains oi x) →
          ∃ iv1, dimEnvLookup e' v = some iv1 ∧
            ∀ oi, evalPureInterval fnEnv ρ iv1 = .ok oi → OptIntervalContains oi x) := by
      intro ps
      induction ps with
      | nil => intro env _ h1 h2 h3 h4; exact ⟨h1, h2, h3, h4, fun _ _ iv0 hlk hc0 => ⟨iv0, hlk, hc0⟩⟩
      | cons p rest ih =>
        intro env hps h1 h2 h3 h4
        obtain ⟨hpb, hpkeys, hpev⟩ := hps p List.mem_cons_self
        obtain ⟨s1, s2, s3, s4, s5⟩ := hStepPres p env h1 h2 h3 h4 hpb hpkeys hpev
        obtain ⟨r1, r2, r3, r4, r5⟩ := ih (foldStep env p)
          (fun q hq => hps q (List.mem_cons_of_mem _ hq)) s1 s2 s3 s4
        exact ⟨r1, r2, r3, r4, fun v x iv0 hlk0 hc0 => by
          obtain ⟨ivM, hlkM, hcM⟩ := s5 v x iv0 hlk0 hc0; exact r5 v x ivM hlkM hcM⟩
    have hAllMem : ∀ p ∈ f.outputs.zip outBoxes,
        BoxSafe (fun _ => True) p.2 ∧ (∀ v ∈ p.1.dims, v ∈ o.dims) ∧
        ∀ iv ∈ p.2, ∃ l h, evalPureInterval fnEnv ρ iv = .ok (some l, some h) := by
      intro p hp; obtain ⟨k, hk, hget⟩ := List.getElem_of_mem hp
      exact hPairsAll k p.1 p.2 (by rw [List.getElem?_eq_getElem hk, hget])
    have hDimEq : dimEnv = ((f.outputs.zip outBoxes).drop (j + 1)).foldl foldStep
        (foldStep (((f.outputs.zip outBoxes).take j).foldl foldStep []) (o, obJ)) := by
      change (f.outputs.zip outBoxes).foldl foldStep [] = _
      conv_lhs => rw [hSplitPairs, List.foldl_append, List.foldl_append]
      rfl
    obtain ⟨h1, h2, h3, h4, _⟩ := hListPres ((f.outputs.zip outBoxes).take j) []
      (fun p hp => hAllMem p (List.mem_of_mem_take hp)) List.nodup_nil (by simp) (by simp) (by simp)
    obtain ⟨hJpb, hJpkeys, hJpev⟩ := hAllMem (o, obJ) (by rw [← hgetJ]; exact List.getElem_mem hjLt)
    obtain ⟨m1, m2, m3, m4, _⟩ := hStepPres (o, obJ) _ h1 h2 h3 h4 hJpb hJpkeys hJpev
    obtain ⟨f1, f2, f3, f4, f5⟩ := hListPres ((f.outputs.zip outBoxes).drop (j + 1)) _
      (fun p hp => hAllMem p (List.mem_of_mem_drop hp)) m1 m2 m3 m4
    intro p hp; rw [hDimEq] at hp
    have hMemO : p.1 ∈ o.dims := f3 p hp
    obtain ⟨d, hd, hgetD⟩ := List.getElem_of_mem hMemO
    have hgetD' : o.dims[d]? = some p.1 := by rw [List.getElem?_eq_getElem hd, hgetD]
    obtain ⟨lo, hi, hevP⟩ := f4 p hp
    obtain ⟨ivMid, hlkMid, hcMid⟩ := hStepEstablishes _ h1 h2 h4 d p.1 hgetD'
    obtain ⟨ivFin, hlkFin, hcFin⟩ := f5 p.1 _ ivMid hlkMid hcMid
    have hlkP := (mem_dimEnv_iff_lookup f1).mp hp
    rw [hlkFin] at hlkP; simp at hlkP; subst hlkP
    have hCont := hcFin (some lo, some hi) hevP
    have hρ'v : ρ' p.1 = some (.int (c.getD (unslicedDim inp.outputSlice d) 0)) := by
      dsimp only [ρ']
      rw [bindOutputCoords_lookup_mem ρ hDimsUnique _ hgetD', dropSlicedCoords_getD_eq_unslicedDim]
    exact ⟨lo, hi, c.getD (unslicedDim inp.outputSlice d) 0, hevP, hρ'v, hCont.1 lo rfl, hCont.2 hi rfl⟩
  have hAgree : ∀ v, dimEnvLookup dimEnv v = none → ρ' v = ρ v := by
    intro v hNone; dsimp only [ρ']; apply bindOutputCoords_lookup_not_mem; intro hvInO
    obtain ⟨d, hd, hgetD⟩ := List.getElem_of_mem hvInO
    have hInKeys : v ∈ dimEnv.map Prod.fst := by
      have hUpdMem : ∀ (e : List (Var × IntervalExpr)) (dv : Var) (iv : IntervalExpr) (w : Var),
          (w = dv ∨ w ∈ e.map Prod.fst) → w ∈ (updateDimEnv e dv iv).map Prod.fst := by
        intro e
        induction e with
        | nil =>
          intro dv iv w hw
          rcases hw with rfl | hmem
          · simp [updateDimEnv]
          · simp at hmem
        | cons hdE rest ih =>
          intro dv iv w hw; rcases hdE with ⟨k, prev⟩; unfold updateDimEnv
          by_cases hkd : (k == dv) = true
          · simp only [hkd, ↓reduceIte, List.map_cons, List.mem_cons]
            rcases hw with rfl | hmem
            · exact Or.inl (beq_iff_eq.mp hkd).symm
            · simp only [List.map_cons, List.mem_cons] at hmem; exact hmem
          · have hkdF : (k == dv) = false := by cases h0 : (k == dv) <;> simp_all
            simp only [hkdF, Bool.false_eq_true, ↓reduceIte, List.map_cons, List.mem_cons]
            rcases hw with rfl | hmem
            · exact Or.inr (ih w iv w (Or.inl rfl))
            · simp only [List.map_cons, List.mem_cons] at hmem
              rcases hmem with rfl | hr
              · exact Or.inl rfl
              · exact Or.inr (ih dv iv w (Or.inr hr))
      have hFoldMono : ∀ (ps : List (FuncOutput × BoxExpr)) (e : List (Var × IntervalExpr)),
          v ∈ e.map Prod.fst →
          v ∈ (ps.foldl (fun env (o', ob') =>
            (o'.dims.zipIdx).foldl (fun env' (dv, idx) =>
              match ob'[unslicedDim inp.outputSlice idx]? with
              | some iv => updateDimEnv env' dv iv
              | none => env') env) e).map Prod.fst := by
        intro ps
        induction ps with
        | nil => intro _ h; exact h
        | cons p rest ih =>
          intro e he; simp only [List.foldl_cons]; apply ih
          suffices ∀ (ds : List (Var × Nat)) (e0 : List (Var × IntervalExpr)),
              v ∈ e0.map Prod.fst →
              v ∈ (ds.foldl (fun env' (dv, idx) =>
                match p.2[unslicedDim inp.outputSlice idx]? with
                | some iv => updateDimEnv env' dv iv
                | none => env') e0).map Prod.fst from
            this (p.1.dims.zipIdx) e he
          intro ds
          induction ds with
          | nil => intro _ h; exact h
          | cons q qs ihq =>
            intro e0 he0; rcases q with ⟨dv, idx⟩; simp only [List.foldl_cons]; apply ihq
            cases p.2[unslicedDim inp.outputSlice idx]? with
            | none => exact he0
            | some iv => exact hUpdMem e0 dv iv v (Or.inr he0)
      have hjLt : j < (f.outputs.zip outBoxes).length := by
        have := (List.getElem?_eq_some_iff.mp ho).1; simp [hLen, this]
      have hObJ : outBoxes[j]? = some (outBoxes[j]'(by have := (List.getElem?_eq_some_iff.mp ho).1; omega)) :=
        List.getElem?_eq_getElem (by have := (List.getElem?_eq_some_iff.mp ho).1; omega)
      set obJ := outBoxes[j]'(by have := (List.getElem?_eq_some_iff.mp ho).1; omega)
      have hgetJ : (f.outputs.zip outBoxes)[j] = (o, obJ) := by
        rw [List.getElem_zip]; simp only [Prod.mk.injEq]
        exact ⟨Option.some.inj (by rw [← List.getElem?_eq_getElem (by simp at hjLt; omega), ho]), rfl⟩
      have hSplitPairs : f.outputs.zip outBoxes =
          (f.outputs.zip outBoxes).take j ++ [(o, obJ)] ++ (f.outputs.zip outBoxes).drop (j + 1) := by
        conv_lhs => rw [← List.take_append_drop j (f.outputs.zip outBoxes)]
        rw [List.drop_eq_getElem_cons hjLt, hgetJ]; simp [List.append_assoc]
      change v ∈ ((f.outputs.zip outBoxes).foldl _ []).map Prod.fst
      rw [hSplitPairs, List.foldl_append, List.foldl_append]; simp only [List.foldl_cons, List.foldl_nil]
      apply hFoldMono
      have hlenZ : d < (o.dims.zipIdx).length := by simp [hd]
      have hgetZ : (o.dims.zipIdx)[d] = (v, d) := by
        rw [List.getElem_zipIdx]; simp [hgetD]
      have hSplitD : o.dims.zipIdx = (o.dims.zipIdx).take d ++ [(v, d)] ++ (o.dims.zipIdx).drop (d + 1) := by
        conv_lhs => rw [← List.take_append_drop d (o.dims.zipIdx)]
        rw [List.drop_eq_getElem_cons hlenZ, hgetZ]; simp [List.append_assoc]
      rw [hSplitD, List.foldl_append, List.foldl_append]; simp only [List.foldl_cons, List.foldl_nil]
      have hInnerMono : ∀ (ds : List (Var × Nat)) (e0 : List (Var × IntervalExpr)),
          v ∈ e0.map Prod.fst →
          v ∈ (ds.foldl (fun env' (dv, idx) =>
            match obJ[unslicedDim inp.outputSlice idx]? with
            | some iv => updateDimEnv env' dv iv
            | none => env') e0).map Prod.fst := by
        intro ds
        induction ds with
        | nil => intro _ h; exact h
        | cons q qs ihq =>
          intro e0 he0; rcases q with ⟨dv, idx⟩; simp only [List.foldl_cons]; apply ihq
          cases obJ[unslicedDim inp.outputSlice idx]? with
          | none => exact he0
          | some iv => exact hUpdMem e0 dv iv v (Or.inr he0)
      apply hInnerMono
      obtain ⟨hevObJ, _⟩ := hBoxesEval j obJ eob hObJ heob
      have hLenObJ := (evalPureBox_getElem?_ok hevObJ).1
      have hodLt : unslicedDim inp.outputSlice d < obJ.length := by have := hDimsInRange d hd; omega
      rw [List.getElem?_eq_getElem hodLt]
      exact hUpdMem _ v _ v (Or.inl rfl)
    obtain ⟨⟨v', iv'⟩, hmem, rfl⟩ := List.mem_map.mp hInKeys
    have hlk := (mem_dimEnv_iff_lookup hNodup).mp hmem
    rw [hNone] at hlk; simp at hlk
  obtain ⟨_, hReqMap⟩ := evalPureBox_getElem?_ok hReq
  obtain ⟨_, hCropMap⟩ := evalPureBox_getElem?_ok hCrop
  obtain ⟨hLenComp, hCompMap⟩ := evalPureBox_getElem?_ok hComp
  intro d lo? hi? hd
  have hlt : d < (computeInputBounds f inp outBoxes).length := by
    have := (List.getElem?_eq_some_iff.mp hd).1; omega
  have hgetComp : (computeInputBounds f inp outBoxes)[d]? = some (computeInputBounds f inp outBoxes)[d] :=
    List.getElem?_eq_getElem hlt
  obtain ⟨oiC, hoiC, hevC⟩ := hCompMap d _ hgetComp
  rw [hd] at hoiC; simp at hoiC; subst hoiC
  have hdInBounds : d < inp.bounds.length := by simpa [computeInputBounds] using hlt
  have hib : inp.bounds[d]? = some inp.bounds[d] := List.getElem?_eq_getElem hdInBounds
  have hCompElem : (computeInputBounds f inp outBoxes)[d] =
      boundsOfIntervalWithCrop dimEnv inp.bounds[d] inp.inputCrop[d]? := by
    simp [computeInputBounds, dimEnv]
  rw [hCompElem] at hevC
  obtain ⟨reqIv, hreqIvGet, hreqIvEval⟩ := hReqMap d inp.bounds[d] hib
  have hxReq : OptIntervalContains reqIv (cIn.getD d 0) := by
    rcases reqIv with ⟨l?, h?⟩; exact hcReq d l? h? hreqIvGet
  cases hic : inp.inputCrop[d]? with
  | none =>
    rw [hic] at hevC
    exact boundsOfIntervalWithCrop_sound (crop? := none) hNodup hDimSafe hDimAllBound hAgree
      (hBoundsSafe _ (List.mem_of_getElem? hib))
      hreqIvEval rfl (fun _ h => by simp at h) hxReq ⟨by simp, by simp⟩ hevC
  | some ic =>
    rw [hic] at hevC
    obtain ⟨cropIv, hcropIvGet, hcropIvEval⟩ := hCropMap d ic hic
    have hxCrop : OptIntervalContains cropIv (cIn.getD d 0) := by
      rcases cropIv with ⟨l?, h?⟩; exact hcCrop d l? h? hcropIvGet
    by_cases hnt : (ic.min.isSome || ic.max.isSome) = true
    · exact boundsOfIntervalWithCrop_sound (crop? := some ic) hNodup hDimSafe hDimAllBound hAgree
        (hBoundsSafe _ (List.mem_of_getElem? hib))
        hreqIvEval (by simp [hnt, hcropIvEval])
        (fun ic' h => by simp at h; subst h; exact hCropSafe ic (List.mem_of_getElem? hic))
        hxReq hxCrop hevC
    · exact boundsOfIntervalWithCrop_sound (crop? := some ic) (cropIv := (none, none)) hNodup hDimSafe hDimAllBound hAgree
        (hBoundsSafe _ (List.mem_of_getElem? hib))
        hreqIvEval (by simp [hnt])
        (fun ic' h => by simp at h; subst h; exact hCropSafe ic (List.mem_of_getElem? hic))
        hxReq ⟨by simp, by simp⟩ hevC

theorem computeInputBounds_safe {okVar : Var → Prop}
    {f : Func} {inp : FuncInput} {outBoxes : List BoxExpr}
    (hBoxes : ∀ ob ∈ outBoxes, BoxSafe okVar ob)
    (hBounds : ∀ iv ∈ inp.bounds,
      (∀ e, iv.min = some e → isPureExpr e = true ∧ exprHasNoBufField e = true ∧
        ∀ v, exprMentionsVar v e = true →
          (dimEnvLookup (collectSymOutputDimEnv f inp.outputSlice outBoxes) v).isSome = false → okVar v) ∧
      (∀ e, iv.max = some e → isPureExpr e = true ∧ exprHasNoBufField e = true ∧
        ∀ v, exprMentionsVar v e = true →
          (dimEnvLookup (collectSymOutputDimEnv f inp.outputSlice outBoxes) v).isSome = false → okVar v))
    (hCrop : BoxSafe okVar inp.inputCrop) :
    BoxSafe okVar (computeInputBounds f inp outBoxes) := by
  intro iv hiv
  simp only [computeInputBounds, List.mem_map] at hiv
  rcases hiv with ⟨⟨ib, d⟩, hmem, rfl⟩
  have hib : ib ∈ inp.bounds := by
    obtain ⟨k, hk, hget⟩ := List.getElem_of_mem hmem
    have hk' : k < inp.bounds.length := by simpa using hk
    rw [List.getElem_zipIdx, Prod.mk.injEq] at hget
    rw [← hget.1]; exact List.getElem_mem hk'
  exact boundsOfIntervalWithCrop_safe
    (collectSymOutputDimEnv_safe hBoxes)
    (collectSymOutputDimEnv_nodup f inp.outputSlice outBoxes)
    (hBounds ib hib)
    (fun ic hic => hCrop ic (List.mem_of_getElem? hic))

end Slinky.Builder
