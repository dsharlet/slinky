/-
Expression alpha-renaming (`renameExpr`) and evaluation equivalence up to error payload
(`ExceptOkEq`, `evalExpr_renameExpr_ok_iff`).

Shared utility module for post-emission statement optimizations (`Deshadow`, `FuseSiblings`).
Does NOT import `Slinky.Builder.Concurrency.NoFail`.
-/

module

public import Slinky.Builder.LowerCopy
public import Slinky.Builder.Concurrency.FreeVars

@[expose] public section

namespace Slinky.Builder

/-! ### Section 1: `ExceptOkEq` & Variable Renaming Maps -/

/-- Equivalence of two `Except EvalError α` results on `.ok` values (ignoring exact error
    payloads such as `.unboundVar v` vs `.unboundVar (ren v)`). -/
def ExceptOkEq {α : Type _} : Except EvalError α → Except EvalError α → Prop
  | .ok a, .ok b => a = b
  | .error _, .error _ => True
  | _, _ => False

theorem exceptOkEq_refl {α : Type _} (x : Except EvalError α) : ExceptOkEq x x := by
  cases x <;> simp [ExceptOkEq]

theorem ExceptOkEq.ok_iff {α : Type _} {x y : Except EvalError α} (h : ExceptOkEq x y) (a : α) :
    x = .ok a ↔ y = .ok a := by
  cases x <;> cases y <;> simp [ExceptOkEq] at h ⊢
  subst h; rfl

theorem exceptOkEq_bind {α β : Type _} {x₁ x₂ : Except EvalError α} {f₁ f₂ : α → Except EvalError β}
    (hx : ExceptOkEq x₁ x₂) (hf : ∀ a, ExceptOkEq (f₁ a) (f₂ a)) :
    ExceptOkEq (x₁ >>= f₁) (x₂ >>= f₂) := by
  cases x₁ <;> cases x₂ <;> simp [ExceptOkEq, bind, Except.bind] at hx ⊢
  subst hx; exact hf _

/-- Variable substitution map. -/
abbrev VarRen := Var → Var

/-- Pointwise update of a variable renaming map. -/
def VarRen.set (r : VarRen) (x y : Var) : VarRen :=
  fun v => if v == x then y else r v

@[simp] theorem VarRen.set_self (r : VarRen) (x y : Var) : r.set x y x = y := by
  simp [VarRen.set]

theorem VarRen.set_ne (r : VarRen) {x v : Var} (y : Var) (h : v ≠ x) : r.set x y v = r v := by
  simp [VarRen.set, beq_false_of_ne h]

/-- Safety predicate on `ren` relative to `baseId`: every original variable (`x.id < baseId`)
    is either unchanged or mapped to a fresh ID (`≥ baseId`). Guarantees no original
    `Expr.letE` or `copyStmt.dstX` binder (`id < baseId`) is ever captured. -/
def RenSafe (baseId : Nat) (ren : VarRen) : Prop :=
  ∀ x : Var, x.id < baseId → ren x = x ∨ baseId ≤ (ren x).id

theorem renSafe_id (baseId : Nat) : RenSafe baseId id := fun _ _ => Or.inl rfl

theorem renSafe_set_self {baseId : Nat} {ren : VarRen} (h : RenSafe baseId ren) (v : Var) :
    RenSafe baseId (ren.set v v) := fun x hx => by
  by_cases hxv : x = v
  · subst hxv; exact Or.inl (VarRen.set_self ren x x)
  · rw [VarRen.set_ne ren v hxv]; exact h x hx

theorem renSafe_set_fresh {baseId : Nat} {ren : VarRen} (h : RenSafe baseId ren) (v : Var)
    {fid : Nat} (hge : baseId ≤ fid) :
    RenSafe baseId (ren.set v ⟨fid⟩) := fun x hx => by
  by_cases hxv : x = v
  · subst hxv; exact Or.inr (by simp [VarRen.set, hge])
  · rw [VarRen.set_ne ren _ hxv]; exact h x hx

theorem renSafe_ne_orig {baseId : Nat} {ren : VarRen} (h : RenSafe baseId ren)
    {x v : Var} (hx : x.id < baseId) (hv : v.id < baseId) (hne : x ≠ v) :
    ren x ≠ v := by
  rcases h x hx with heq | hge
  · rwa [heq]
  · intro he; rw [he] at hge; omega

/-- Environment relation under a variable renaming: `envOpt (ren v) = envOrig v` on `vs`. -/
def EnvRenRel (vs : List Var) (ren : VarRen) (envOpt envOrig : Env) : Prop :=
  ∀ v ∈ vs, envOpt (ren v) = envOrig v

theorem envRenRel_mono {vs₁ vs₂ : List Var} {ren : VarRen} {e₁ e₂ : Env}
    (hSub : ∀ v ∈ vs₁, v ∈ vs₂) (h : EnvRenRel vs₂ ren e₁ e₂) : EnvRenRel vs₁ ren e₁ e₂ :=
  fun v hv => h v (hSub v hv)

theorem envRenRel_append_left {vs₁ vs₂ : List Var} {ren : VarRen} {e₁ e₂ : Env}
    (h : EnvRenRel (vs₁ ++ vs₂) ren e₁ e₂) : EnvRenRel vs₁ ren e₁ e₂ :=
  envRenRel_mono (fun _ hv => List.mem_append_left _ hv) h

theorem envRenRel_append_right {vs₁ vs₂ : List Var} {ren : VarRen} {e₁ e₂ : Env}
    (h : EnvRenRel (vs₁ ++ vs₂) ren e₁ e₂) : EnvRenRel vs₂ ren e₁ e₂ :=
  envRenRel_mono (fun _ hv => List.mem_append_right _ hv) h

theorem envRenRel_set_fresh {vs : List Var} {ren : VarRen} {e₁ e₂ : Env}
    {v v' : Var} {val : RuntimeVal}
    (hAvoid : ∀ x ∈ vs, x ≠ v → ren x ≠ v')
    (h : EnvRenRel (vs.filter (· != v)) ren e₁ e₂) :
    EnvRenRel vs (ren.set v v') (e₁.set v' val) (e₂.set v val) := by
  intro x hx
  by_cases hxv : x = v
  · subst hxv; simp [VarRen.set, Env.set]
  · rw [VarRen.set_ne ren v' hxv, Env.set_ne e₁ val (hAvoid x hx hxv), Env.set_ne e₂ val hxv]
    exact h x (List.mem_filter.mpr ⟨hx, bne_iff_ne.mpr hxv⟩)

/-! ### Section 2: Expression Renaming Functions -/

mutual

def renameExpr (ren : VarRen) : Expr → Expr
  | .var sym => .var (ren sym)
  | .bufField sym f => .bufField (ren sym) f
  | .const c => .const c
  | .constBuf cb => .constBuf cb
  | .letE lets body =>
    let (lets', ren') := renameExprLets ren lets
    .letE lets' (renameExpr ren' body)
  | .binOp op a b => .binOp op (renameExpr ren a) (renameExpr ren b)
  | .not a => .not (renameExpr ren a)
  | .select c t f => .select (renameExpr ren c) (renameExpr ren t) (renameExpr ren f)
  | .intrinsic fn args => .intrinsic fn (renameExprOptList ren args)
  | .call fn args => .call fn (renameExprList ren args)

def renameExprLets (ren : VarRen) : List (Var × Expr) → List (Var × Expr) × VarRen
  | [] => ([], ren)
  | (v, e) :: rest =>
    let e' := renameExpr ren e
    let (rest', ren') := renameExprLets (ren.set v v) rest
    ((v, e') :: rest', ren')

def renameExprOptList (ren : VarRen) : List (Option Expr) → List (Option Expr)
  | [] => []
  | none :: rest => none :: renameExprOptList ren rest
  | some e :: rest => some (renameExpr ren e) :: renameExprOptList ren rest

def renameExprList (ren : VarRen) : List Expr → List Expr
  | [] => []
  | e :: rest => renameExpr ren e :: renameExprList ren rest

end

def renameOptExpr (ren : VarRen) : Option Expr → Option Expr
  | none => none
  | some e => some (renameExpr ren e)

def renameIntervalExpr (ren : VarRen) (iv : IntervalExpr) : IntervalExpr :=
  ⟨renameOptExpr ren iv.min, renameOptExpr ren iv.max⟩

def renameDimExpr (ren : VarRen) (de : DimExpr) : DimExpr :=
  { bounds := renameIntervalExpr ren de.bounds
    stride := renameOptExpr ren de.stride
    foldFactor := renameOptExpr ren de.foldFactor }

def renameDimExprs (ren : VarRen) (ds : List DimExpr) : List DimExpr :=
  ds.map (renameDimExpr ren)

def renameBoxExpr (ren : VarRen) (bs : BoxExpr) : BoxExpr :=
  bs.map (renameIntervalExpr ren)

theorem renameExprList_length (ren : VarRen) : ∀ (es : List Expr), (renameExprList ren es).length = es.length
  | [] => rfl
  | _ :: rest => congrArg Nat.succ (renameExprList_length ren rest)

/-! ### Section 3: Max-Var-ID Bounds & Free-Variable Image -/

theorem foldl_max_ge {α : Type _} (f : α → Nat) :
    ∀ (xs : List α) (init : Nat), init ≤ xs.foldl (fun acc x => max acc (f x)) init
  | [], _ => Nat.le_refl _
  | _ :: rest, _ => Nat.le_trans (Nat.le_max_left _ _) (foldl_max_ge f rest _)

theorem foldl_max_mem {α : Type _} (f : α → Nat) :
    ∀ (xs : List α) (init : Nat) {x : α}, x ∈ xs → f x ≤ xs.foldl (fun acc y => max acc (f y)) init
  | [], _, _, h => by simp at h
  | _ :: rest, _, _, h => by
    rcases List.mem_cons.mp h with rfl | hr
    · exact Nat.le_trans (Nat.le_max_right _ _) (foldl_max_ge f rest _)
    · exact foldl_max_mem f rest _ hr

theorem exprFreeVars_lt_maxVarId_aux :
    (∀ (e : Expr) (v : Var), v ∈ exprFreeVars e → v.id ≤ exprMaxVarId e) ∧
    (∀ (lets : List (Var × Expr)) (bodyFVs : List Var) (v : Var),
      v ∈ exprLetsFreeVars lets bodyFVs → v.id ≤ exprMaxVarIdLets lets ∨ v ∈ bodyFVs) ∧
    (∀ (es : List Expr) (v : Var), v ∈ exprListFreeVars es → v.id ≤ exprMaxVarIdList es) ∧
    (∀ (es : List (Option Expr)) (v : Var), v ∈ exprOptListFreeVars es → v.id ≤ exprMaxVarIdOptList es) := by
  suffices h : ∀ (n : Nat),
      (∀ (e : Expr), sizeOf e ≤ n → ∀ v ∈ exprFreeVars e, v.id ≤ exprMaxVarId e) ∧
      (∀ (ls : List (Var × Expr)), sizeOf ls ≤ n → ∀ bodyFVs v, v ∈ exprLetsFreeVars ls bodyFVs →
        v.id ≤ exprMaxVarIdLets ls ∨ v ∈ bodyFVs) ∧
      (∀ (es : List Expr), sizeOf es ≤ n → ∀ v ∈ exprListFreeVars es, v.id ≤ exprMaxVarIdList es) ∧
      (∀ (es : List (Option Expr)), sizeOf es ≤ n → ∀ v ∈ exprOptListFreeVars es, v.id ≤ exprMaxVarIdOptList es) by
    exact ⟨fun e => (h (sizeOf e)).1 e le_rfl, fun ls => (h (sizeOf ls)).2.1 ls le_rfl,
      fun es => (h (sizeOf es)).2.2.1 es le_rfl, fun es => (h (sizeOf es)).2.2.2 es le_rfl⟩
  intro n; induction n using Nat.strong_induction_on with
  | ind n ih =>
    refine ⟨?_, ?_, ?_, ?_⟩
    · intro e hle v hv
      cases e with
      | var s | bufField s _ => simp only [exprFreeVars, List.mem_singleton] at hv; subst hv; exact Nat.le_refl _
      | const _ | constBuf _ => simp [exprFreeVars] at hv
      | letE lets body =>
        simp only [exprFreeVars, exprMaxVarId] at hv ⊢
        rcases (ih _ (by simp at hle; omega)).2.1 lets le_rfl (exprFreeVars body) v hv with h1 | h2
        · exact Nat.le_trans h1 (Nat.le_max_left _ _)
        · exact Nat.le_trans ((ih _ (by simp at hle; omega)).1 body le_rfl v h2) (Nat.le_max_right _ _)
      | binOp _ a b =>
        simp only [exprFreeVars, List.mem_append, exprMaxVarId] at hv ⊢
        rcases hv with h1 | h2
        · exact Nat.le_trans ((ih _ (by simp at hle; omega)).1 a le_rfl v h1) (Nat.le_max_left _ _)
        · exact Nat.le_trans ((ih _ (by simp at hle; omega)).1 b le_rfl v h2) (Nat.le_max_right _ _)
      | not a => exact (ih _ (by simp at hle; omega)).1 a le_rfl v hv
      | select c t f =>
        simp only [exprFreeVars, List.mem_append, exprMaxVarId] at hv ⊢
        rcases hv with (h1 | h2) | h3
        · exact Nat.le_trans ((ih _ (by simp at hle; omega)).1 c le_rfl v h1) (Nat.le_max_left _ _)
        · exact Nat.le_trans ((ih _ (by simp at hle; omega)).1 t le_rfl v h2) (Nat.le_trans (Nat.le_max_left _ _) (Nat.le_max_right _ _))
        · exact Nat.le_trans ((ih _ (by simp at hle; omega)).1 f le_rfl v h3) (Nat.le_trans (Nat.le_max_right _ _) (Nat.le_max_right _ _))
      | intrinsic _ args => exact (ih _ (by simp at hle; omega)).2.2.2 args le_rfl v hv
      | call _ args => exact (ih _ (by simp at hle; omega)).2.2.1 args le_rfl v hv
    · intro ls hle bodyFVs v hv
      cases ls with
      | nil => exact Or.inr hv
      | cons p rest =>
        rcases p with ⟨x, e⟩
        simp only [exprLetsFreeVars, List.mem_append, List.mem_filter, exprMaxVarIdLets] at hv ⊢
        rcases hv with h1 | ⟨h2, _⟩
        · exact Or.inl (Nat.le_trans ((ih _ (by simp at hle; omega)).1 e le_rfl v h1)
            (Nat.le_trans (Nat.le_max_left _ _) (Nat.le_max_right _ _)))
        · rcases (ih _ (by simp at hle; omega)).2.1 rest le_rfl bodyFVs v h2 with hr | hb
          · exact Or.inl (Nat.le_trans hr (Nat.le_trans (Nat.le_max_right _ _) (Nat.le_max_right _ _)))
          · exact Or.inr hb
    · intro es hle v hv
      cases es with
      | nil => simp [exprListFreeVars] at hv
      | cons e rest =>
        simp only [exprListFreeVars, List.mem_append, exprMaxVarIdList] at hv ⊢
        rcases hv with h1 | h2
        · exact Nat.le_trans ((ih _ (by simp at hle; omega)).1 e le_rfl v h1) (Nat.le_max_left _ _)
        · exact Nat.le_trans ((ih _ (by simp at hle; omega)).2.2.1 rest le_rfl v h2) (Nat.le_max_right _ _)
    · intro es hle v hv
      cases es with
      | nil => simp [exprOptListFreeVars] at hv
      | cons e? rest =>
        cases e? with
        | none => exact (ih _ (by simp at hle; omega)).2.2.2 rest le_rfl v hv
        | some e =>
          simp only [exprOptListFreeVars, List.mem_append, exprMaxVarIdOptList] at hv ⊢
          rcases hv with h1 | h2
          · exact Nat.le_trans ((ih _ (by simp at hle; omega)).1 e le_rfl v h1) (Nat.le_max_left _ _)
          · exact Nat.le_trans ((ih _ (by simp at hle; omega)).2.2.2 rest le_rfl v h2) (Nat.le_max_right _ _)

theorem exprFreeVars_le_maxVarId {e : Expr} {v : Var} (hv : v ∈ exprFreeVars e) :
    v.id ≤ exprMaxVarId e := exprFreeVars_lt_maxVarId_aux.1 e v hv

theorem exprListFreeVars_le_maxVarId {es : List Expr} {v : Var} (hv : v ∈ exprListFreeVars es) :
    v.id ≤ exprMaxVarIdList es := exprFreeVars_lt_maxVarId_aux.2.2.1 es v hv

private theorem renameExpr_freeVars_aux :
    (∀ (e : Expr) (ren : VarRen) (u : Var), u ∈ exprFreeVars (renameExpr ren e) →
      ∃ x ∈ exprFreeVars e, ren x = u) ∧
    (∀ (lets : List (Var × Expr)) (ren : VarRen) (bodyFVs' : List Var) (u : Var),
      u ∈ exprLetsFreeVars (renameExprLets ren lets).1 bodyFVs' →
      (∃ x ∈ exprLetsFreeVars lets [], ren x = u) ∨ (u ∈ bodyFVs' ∧ u ∉ lets.map Prod.fst)) ∧
    (∀ (es : List Expr) (ren : VarRen) (u : Var), u ∈ exprListFreeVars (renameExprList ren es) →
      ∃ x ∈ exprListFreeVars es, ren x = u) ∧
    (∀ (es : List (Option Expr)) (ren : VarRen) (u : Var), u ∈ exprOptListFreeVars (renameExprOptList ren es) →
      ∃ x ∈ exprOptListFreeVars es, ren x = u) := by
  suffices h : ∀ (n : Nat),
      (∀ (e : Expr), sizeOf e ≤ n → ∀ ren u, u ∈ exprFreeVars (renameExpr ren e) →
        ∃ x ∈ exprFreeVars e, ren x = u) ∧
      (∀ (ls : List (Var × Expr)), sizeOf ls ≤ n → ∀ ren bodyFVs' u,
        u ∈ exprLetsFreeVars (renameExprLets ren ls).1 bodyFVs' →
        (∃ x ∈ exprLetsFreeVars ls [], ren x = u) ∨ (u ∈ bodyFVs' ∧ u ∉ ls.map Prod.fst)) ∧
      (∀ (es : List Expr), sizeOf es ≤ n → ∀ ren u, u ∈ exprListFreeVars (renameExprList ren es) →
        ∃ x ∈ exprListFreeVars es, ren x = u) ∧
      (∀ (es : List (Option Expr)), sizeOf es ≤ n → ∀ ren u, u ∈ exprOptListFreeVars (renameExprOptList ren es) →
        ∃ x ∈ exprOptListFreeVars es, ren x = u) by
    exact ⟨fun e => (h (sizeOf e)).1 e le_rfl, fun ls => (h (sizeOf ls)).2.1 ls le_rfl,
      fun es => (h (sizeOf es)).2.2.1 es le_rfl, fun es => (h (sizeOf es)).2.2.2 es le_rfl⟩
  have hLetsRen : ∀ (ls : List (Var × Expr)) (ren : VarRen) (x : Var),
      x ∉ ls.map Prod.fst → (renameExprLets ren ls).2 x = ren x := by
    intro ls; induction ls with
    | nil => intros; rfl
    | cons p rest ih =>
      rcases p with ⟨v, _⟩; intro ren x hx
      simp only [List.map_cons, List.mem_cons, not_or] at hx
      simp only [renameExprLets]; rw [ih (ren.set v v) x hx.2, VarRen.set_ne ren v hx.1]
  have hLetsRenMem : ∀ (ls : List (Var × Expr)) (ren : VarRen) (x : Var),
      x ∈ ls.map Prod.fst → (renameExprLets ren ls).2 x = x := by
    intro ls; induction ls with
    | nil => intro _ _ h; simp at h
    | cons p rest ih =>
      rcases p with ⟨v, _⟩; intro ren x hx
      simp only [List.map_cons, List.mem_cons] at hx; simp only [renameExprLets]
      by_cases hxr : x ∈ rest.map Prod.fst
      · exact ih (ren.set v v) x hxr
      · rcases hx with rfl | hr
        · rw [hLetsRen rest (ren.set x x) x hxr, VarRen.set_self]
        · exact absurd hr hxr
  have hLetsMemRight : ∀ (ls : List (Var × Expr)) (vs : List Var) (x : Var),
      x ∈ vs → x ∉ ls.map Prod.fst → x ∈ exprLetsFreeVars ls vs := by
    intro ls; induction ls with
    | nil => intro _ _ hx _; exact hx
    | cons p rest ih =>
      rcases p with ⟨v, _⟩; intro vs x hx hnot
      simp only [List.map_cons, List.mem_cons, not_or] at hnot
      simp only [exprLetsFreeVars, List.mem_append, List.mem_filter, bne_iff_ne]
      exact Or.inr ⟨ih vs x hx hnot.2, hnot.1⟩
  have hLetsMono : ∀ (ls : List (Var × Expr)) (vs : List Var) (x : Var),
      x ∈ exprLetsFreeVars ls [] → x ∈ exprLetsFreeVars ls vs := by
    intro ls; induction ls with
    | nil => intro _ _ h; simp [exprLetsFreeVars] at h
    | cons p rest ih =>
      rcases p with ⟨_, _⟩; intro vs x h
      simp only [exprLetsFreeVars, List.mem_append, List.mem_filter] at h ⊢
      rcases h with h1 | ⟨h2, hne⟩
      · exact Or.inl h1
      · exact Or.inr ⟨ih vs x h2, hne⟩
  intro n; induction n using Nat.strong_induction_on with
  | ind n ih =>
    refine ⟨?_, ?_, ?_, ?_⟩
    · intro e hle ren u hu
      cases e with
      | var s | bufField s _ =>
        simp only [renameExpr, exprFreeVars, List.mem_singleton] at hu ⊢; exact ⟨s, rfl, hu.symm⟩
      | const _ | constBuf _ => simp [renameExpr, exprFreeVars] at hu
      | letE lets body =>
        simp only [renameExpr, exprFreeVars] at hu ⊢
        rcases (ih _ (by simp at hle; omega)).2.1 lets le_rfl ren _ u hu with ⟨x, hx, hrx⟩ | ⟨hb, hnot⟩
        · exact ⟨x, hLetsMono lets (exprFreeVars body) x hx, hrx⟩
        · obtain ⟨x, hx, hrx⟩ := (ih _ (by simp at hle; omega)).1 body le_rfl (renameExprLets ren lets).2 u hb
          by_cases hxB : x ∈ lets.map Prod.fst
          · rw [hLetsRenMem lets ren x hxB] at hrx; subst hrx; exact absurd hxB hnot
          · rw [hLetsRen lets ren x hxB] at hrx
            exact ⟨x, hLetsMemRight lets (exprFreeVars body) x hx hxB, hrx⟩
      | binOp _ a b =>
        simp only [renameExpr, exprFreeVars, List.mem_append] at hu ⊢
        rcases hu with h1 | h2
        · obtain ⟨x, hx, he⟩ := (ih _ (by simp at hle; omega)).1 a le_rfl ren u h1; exact ⟨x, Or.inl hx, he⟩
        · obtain ⟨x, hx, he⟩ := (ih _ (by simp at hle; omega)).1 b le_rfl ren u h2; exact ⟨x, Or.inr hx, he⟩
      | not a => exact (ih _ (by simp at hle; omega)).1 a le_rfl ren u hu
      | select c t f =>
        simp only [renameExpr, exprFreeVars, List.mem_append] at hu ⊢
        rcases hu with (h1 | h2) | h3
        · obtain ⟨x, hx, he⟩ := (ih _ (by simp at hle; omega)).1 c le_rfl ren u h1; exact ⟨x, Or.inl (Or.inl hx), he⟩
        · obtain ⟨x, hx, he⟩ := (ih _ (by simp at hle; omega)).1 t le_rfl ren u h2; exact ⟨x, Or.inl (Or.inr hx), he⟩
        · obtain ⟨x, hx, he⟩ := (ih _ (by simp at hle; omega)).1 f le_rfl ren u h3; exact ⟨x, Or.inr hx, he⟩
      | intrinsic _ args => exact (ih _ (by simp at hle; omega)).2.2.2 args le_rfl ren u hu
      | call _ args => exact (ih _ (by simp at hle; omega)).2.2.1 args le_rfl ren u hu
    · intro ls hle ren bodyFVs' u hu
      cases ls with
      | nil => exact Or.inr ⟨hu, by simp⟩
      | cons p rest =>
        rcases p with ⟨v, e⟩
        simp only [renameExprLets, exprLetsFreeVars, List.mem_append, List.mem_filter, bne_iff_ne,
          List.map_cons, List.mem_cons, not_or] at hu ⊢
        rcases hu with h1 | ⟨h2, huv⟩
        · obtain ⟨x, hx, he⟩ := (ih _ (by simp at hle; omega)).1 e le_rfl ren u h1
          exact Or.inl ⟨x, Or.inl hx, he⟩
        · rcases (ih _ (by simp at hle; omega)).2.1 rest le_rfl (ren.set v v) bodyFVs' u h2 with ⟨x, hx, he⟩ | ⟨hb, hnot⟩
          · by_cases hxv : x = v
            · subst hxv; rw [VarRen.set_self] at he; exact absurd he.symm huv
            · rw [VarRen.set_ne ren v hxv] at he; exact Or.inl ⟨x, Or.inr ⟨hx, hxv⟩, he⟩
          · exact Or.inr ⟨hb, huv, hnot⟩
    · intro es hle ren u hu
      cases es with
      | nil => simp [renameExprList, exprListFreeVars] at hu
      | cons e rest =>
        simp only [renameExprList, exprListFreeVars, List.mem_append] at hu ⊢
        rcases hu with h1 | h2
        · obtain ⟨x, hx, he⟩ := (ih _ (by simp at hle; omega)).1 e le_rfl ren u h1; exact ⟨x, Or.inl hx, he⟩
        · obtain ⟨x, hx, he⟩ := (ih _ (by simp at hle; omega)).2.2.1 rest le_rfl ren u h2; exact ⟨x, Or.inr hx, he⟩
    · intro es hle ren u hu
      cases es with
      | nil => simp [renameExprOptList, exprOptListFreeVars] at hu
      | cons e? rest =>
        cases e? with
        | none => exact (ih _ (by simp at hle; omega)).2.2.2 rest le_rfl ren u hu
        | some e =>
          simp only [renameExprOptList, exprOptListFreeVars, List.mem_append] at hu ⊢
          rcases hu with h1 | h2
          · obtain ⟨x, hx, he⟩ := (ih _ (by simp at hle; omega)).1 e le_rfl ren u h1; exact ⟨x, Or.inl hx, he⟩
          · obtain ⟨x, hx, he⟩ := (ih _ (by simp at hle; omega)).2.2.2 rest le_rfl ren u h2; exact ⟨x, Or.inr hx, he⟩

theorem renameExpr_freeVars {e : Expr} {ren : VarRen} {u : Var}
    (h : u ∈ exprFreeVars (renameExpr ren e)) : ∃ x ∈ exprFreeVars e, ren x = u :=
  renameExpr_freeVars_aux.1 e ren u h

theorem renameExprList_freeVars {es : List Expr} {ren : VarRen} {u : Var}
    (h : u ∈ exprListFreeVars (renameExprList ren es)) : ∃ x ∈ exprListFreeVars es, ren x = u :=
  renameExpr_freeVars_aux.2.2.1 es ren u h

theorem renameExprOptList_freeVars {es : List (Option Expr)} {ren : VarRen} {u : Var}
    (h : u ∈ exprOptListFreeVars (renameExprOptList ren es)) : ∃ x ∈ exprOptListFreeVars es, ren x = u :=
  renameExpr_freeVars_aux.2.2.2 es ren u h

theorem renameOptExpr_freeVars {e? : Option Expr} {ren : VarRen} {u : Var}
    (h : u ∈ optExprFreeVars (renameOptExpr ren e?)) : ∃ x ∈ optExprFreeVars e?, ren x = u := by
  cases e? with | none => simp [renameOptExpr, optExprFreeVars] at h | some e => exact renameExpr_freeVars h

theorem renameIntervalExpr_freeVars {iv : IntervalExpr} {ren : VarRen} {u : Var}
    (h : u ∈ intervalFreeVars (renameIntervalExpr ren iv)) : ∃ x ∈ intervalFreeVars iv, ren x = u := by
  simp only [renameIntervalExpr, intervalFreeVars, List.mem_append] at h ⊢
  rcases h with h1 | h2
  · obtain ⟨x, hx, he⟩ := renameOptExpr_freeVars h1; exact ⟨x, Or.inl hx, he⟩
  · obtain ⟨x, hx, he⟩ := renameOptExpr_freeVars h2; exact ⟨x, Or.inr hx, he⟩

theorem renameDimExpr_freeVars {de : DimExpr} {ren : VarRen} {u : Var}
    (h : u ∈ dimExprFreeVars (renameDimExpr ren de)) : ∃ x ∈ dimExprFreeVars de, ren x = u := by
  simp only [renameDimExpr, dimExprFreeVars, List.mem_append] at h ⊢
  rcases h with (h1 | h2) | h3
  · obtain ⟨x, hx, he⟩ := renameIntervalExpr_freeVars h1; exact ⟨x, Or.inl (Or.inl hx), he⟩
  · obtain ⟨x, hx, he⟩ := renameOptExpr_freeVars h2; exact ⟨x, Or.inl (Or.inr hx), he⟩
  · obtain ⟨x, hx, he⟩ := renameOptExpr_freeVars h3; exact ⟨x, Or.inr hx, he⟩

theorem renameDimExprs_freeVars {ds : List DimExpr} {ren : VarRen} {u : Var}
    (h : u ∈ dimExprListFreeVars (renameDimExprs ren ds)) : ∃ x ∈ dimExprListFreeVars ds, ren x = u := by
  simp only [renameDimExprs, dimExprListFreeVars, List.mem_flatMap, List.mem_map] at h ⊢
  rcases h with ⟨d', ⟨d, hd, rfl⟩, hu⟩
  obtain ⟨x, hx, he⟩ := renameDimExpr_freeVars hu; exact ⟨x, ⟨d, hd, hx⟩, he⟩

theorem renameBoxExpr_freeVars {bs : BoxExpr} {ren : VarRen} {u : Var}
    (h : u ∈ intervalListFreeVars (renameBoxExpr ren bs)) : ∃ x ∈ intervalListFreeVars bs, ren x = u := by
  simp only [renameBoxExpr, intervalListFreeVars, List.mem_flatMap, List.mem_map] at h ⊢
  rcases h with ⟨iv', ⟨iv, hiv, rfl⟩, hu⟩
  obtain ⟨x, hx, he⟩ := renameIntervalExpr_freeVars hu; exact ⟨x, ⟨iv, hiv, hx⟩, he⟩

/-! ### Section 4: Evaluation Equivalence (`ExceptOkEq`) under `renameExpr` -/

section RenameEval
variable {fnEnv : PureExprEnv} {td : TaskId → Bool} {baseId : Nat}

section Step
variable {n : Nat}
  (ih : ∀ (e : Expr), sizeOf e < n → ∀ {ren : VarRen} {e₁ e₂ : Env} {st : RuntimeState},
    RenSafe baseId ren → exprMaxVarId e < baseId → EnvRenRel (exprFreeVars e) ren e₁ e₂ →
    ExceptOkEq (evalExpr fnEnv td e₁ st (renameExpr ren e)) (evalExpr fnEnv td e₂ st e))
include ih

private theorem evalLetExprBindings_rename_step {lets : List (Var × Expr)} {bodyFVs : List Var}
    {ren : VarRen} {e₁ e₂ : Env} {st : RuntimeState}
    (hle : sizeOf lets ≤ n) (hSafe : RenSafe baseId ren) (hLt : exprMaxVarIdLets lets < baseId)
    (hBodyLt : ∀ v ∈ bodyFVs, v.id < baseId) (hRel : EnvRenRel (exprLetsFreeVars lets bodyFVs) ren e₁ e₂) :
    match evalLetExprBindings fnEnv td e₁ st (renameExprLets ren lets).1,
          evalLetExprBindings fnEnv td e₂ st lets with
    | .ok (e₁', st₁), .ok (e₂', st₂) =>
      st₁ = st₂ ∧ RenSafe baseId (renameExprLets ren lets).2 ∧
      EnvRenRel bodyFVs (renameExprLets ren lets).2 e₁' e₂'
    | .error _, .error _ => True
    | _, _ => False := by
  induction lets generalizing ren e₁ e₂ st with
  | nil => simp [renameExprLets, evalLetExprBindings]; exact ⟨hSafe, hRel⟩
  | cons p rest ihL =>
    rcases p with ⟨v, e⟩
    simp only [exprMaxVarIdLets, Nat.max_lt] at hLt
    simp only [renameExprLets, evalLetExprBindings, exprLetsFreeVars] at hRel ⊢
    have hE := ih e (by simp at hle; omega) (st := st) hSafe hLt.2.1 (envRenRel_append_left hRel)
    cases h1 : evalExpr fnEnv td e₁ st (renameExpr ren e) with
    | error _ =>
      cases h2 : evalExpr fnEnv td e₂ st e with
      | error _ => simp [bind, Except.bind]
      | ok _ => simp [h1, h2, ExceptOkEq] at hE
    | ok p1 =>
      cases h2 : evalExpr fnEnv td e₂ st e with
      | error _ => simp [h1, h2, ExceptOkEq] at hE
      | ok p2 =>
        simp only [h1, h2, ExceptOkEq] at hE; subst hE
        simp only [bind, Except.bind]
        have hRel1 : EnvRenRel (exprLetsFreeVars rest bodyFVs) (ren.set v v) (e₁.set v p1.1) (e₂.set v p1.1) := by
          refine envRenRel_set_fresh (fun x hx hxv => ?_) (envRenRel_append_right hRel)
          have hxLt : x.id < baseId := by
            rcases exprFreeVars_lt_maxVarId_aux.2.1 rest bodyFVs x hx with h1 | h2
            · exact Nat.lt_of_le_of_lt h1 hLt.2.2
            · exact hBodyLt x h2
          exact renSafe_ne_orig hSafe hxLt hLt.1 hxv
        exact ihL (by simp at hle; omega) (renSafe_set_self hSafe v) hLt.2.2 hRel1

private theorem evalIntExprList_rename_step {es : List Expr} {ren : VarRen} {e₁ e₂ : Env} {st : RuntimeState}
    (hle : sizeOf es ≤ n) (hSafe : RenSafe baseId ren) (hLt : exprMaxVarIdList es < baseId)
    (hRel : EnvRenRel (exprListFreeVars es) ren e₁ e₂) :
    ExceptOkEq (evalIntExprList fnEnv td e₁ st (renameExprList ren es)) (evalIntExprList fnEnv td e₂ st es) := by
  induction es generalizing st with
  | nil => simp [renameExprList, evalIntExprList, ExceptOkEq]
  | cons e rest ihL =>
    simp only [exprMaxVarIdList, Nat.max_lt] at hLt
    simp only [renameExprList, evalIntExprList, exprListFreeVars] at hRel ⊢
    refine exceptOkEq_bind (ih e (by simp at hle; omega) hSafe hLt.1 (envRenRel_append_left hRel)) fun p => ?_
    cases p.1 with
    | int _ => exact exceptOkEq_bind (ihL (by simp at hle; omega) hLt.2 (envRenRel_append_right hRel)) fun _ => exceptOkEq_refl _
    | _ => exact exceptOkEq_refl _

private theorem evalOptIntExprList_rename_step {es : List (Option Expr)} {ren : VarRen} {e₁ e₂ : Env}
    {st : RuntimeState} (hle : sizeOf es ≤ n) (hSafe : RenSafe baseId ren)
    (hLt : exprMaxVarIdOptList es < baseId) (hRel : EnvRenRel (exprOptListFreeVars es) ren e₁ e₂) :
    ExceptOkEq (evalOptIntExprList fnEnv td e₁ st (renameExprOptList ren es)) (evalOptIntExprList fnEnv td e₂ st es) := by
  induction es generalizing st with
  | nil => simp [renameExprOptList, evalOptIntExprList, ExceptOkEq]
  | cons e? rest ihL =>
    cases e? with
    | none =>
      simp only [renameExprOptList, evalOptIntExprList]
      exact exceptOkEq_bind (ihL (by simp at hle; omega) hLt hRel) fun _ => exceptOkEq_refl _
    | some e =>
      simp only [exprMaxVarIdOptList, Nat.max_lt] at hLt
      simp only [renameExprOptList, evalOptIntExprList, exprOptListFreeVars] at hRel ⊢
      refine exceptOkEq_bind (ih e (by simp at hle; omega) hSafe hLt.1 (envRenRel_append_left hRel)) fun p => ?_
      cases p.1 with
      | int _ => exact exceptOkEq_bind (ihL (by simp at hle; omega) hLt.2 (envRenRel_append_right hRel)) fun _ => exceptOkEq_refl _
      | _ => exact exceptOkEq_refl _

private theorem evalShortCircuit_rename_step {isAnd : Bool} {es : List (Option Expr)} {ren : VarRen}
    {e₁ e₂ : Env} {st : RuntimeState} (hle : sizeOf es ≤ n) (hSafe : RenSafe baseId ren)
    (hLt : exprMaxVarIdOptList es < baseId) (hRel : EnvRenRel (exprOptListFreeVars es) ren e₁ e₂) :
    ExceptOkEq (evalShortCircuit fnEnv td e₁ st isAnd (renameExprOptList ren es)) (evalShortCircuit fnEnv td e₂ st isAnd es) := by
  induction es generalizing st with
  | nil => simp [renameExprOptList, evalShortCircuit, ExceptOkEq]
  | cons e? rest ihL =>
    cases e? with
    | none => simp [renameExprOptList, evalShortCircuit, ExceptOkEq]
    | some e =>
      simp only [exprMaxVarIdOptList, Nat.max_lt] at hLt
      simp only [renameExprOptList, evalShortCircuit, exprOptListFreeVars] at hRel ⊢
      refine exceptOkEq_bind (ih e (by simp at hle; omega) hSafe hLt.1 (envRenRel_append_left hRel)) fun p => ?_
      split
      · exact exceptOkEq_refl _
      · split
        · exact exceptOkEq_refl _
        · exact ihL (by simp at hle; omega) hLt.2 (envRenRel_append_right hRel)

private theorem evalSemPairs_rename_step {fn : Intrinsic} :
    ∀ (es : List (Option Expr)) {ren : VarRen} {e₁ e₂ : Env} {st : RuntimeState},
      sizeOf es ≤ n → RenSafe baseId ren → exprMaxVarIdOptList es < baseId →
      EnvRenRel (exprOptListFreeVars es) ren e₁ e₂ →
      ExceptOkEq (evalSemPairs fnEnv td e₁ st fn (renameExprOptList ren es)) (evalSemPairs fnEnv td e₂ st fn es)
  | [], _, _, _, _, _, _, _, _ => by simp [renameExprOptList, evalSemPairs, ExceptOkEq]
  | none :: _, _, _, _, _, _, _, _, _ => by simp [renameExprOptList, evalSemPairs, ExceptOkEq]
  | [some _], _, _, _, _, _, _, _, _ => by simp [renameExprOptList, evalSemPairs, ExceptOkEq]
  | some semE :: none :: rest2, ren, e₁, e₂, st, hle, hSafe, hLt, hRel => by
    simp only [exprMaxVarIdOptList, Nat.max_lt] at hLt
    rw [renameExprOptList, renameExprOptList, evalSemPairs, evalSemPairs]
    dsimp only [exprOptListFreeVars] at hRel ⊢
    refine exceptOkEq_bind (ih semE (by simp at hle; omega) hSafe hLt.1 (envRenRel_append_left hRel)) fun q => ?_
    cases q.1 with
    | ptr opt =>
      cases opt with
      | none => exact exceptOkEq_refl _
      | some ptr =>
        dsimp only [bind, Except.bind]
        exact exceptOkEq_bind (evalSemPairs_rename_step rest2 (by simp at hle; omega) hSafe hLt.2 (envRenRel_append_right hRel)) fun _ => exceptOkEq_refl _
    | _ => exact exceptOkEq_refl _
  | some semE :: some ce :: rest2, ren, e₁, e₂, st, hle, hSafe, hLt, hRel => by
    simp only [exprMaxVarIdOptList, Nat.max_lt] at hLt
    rw [renameExprOptList, renameExprOptList, evalSemPairs, evalSemPairs]
    dsimp only [exprOptListFreeVars] at hRel ⊢
    refine exceptOkEq_bind (ih semE (by simp at hle; omega) hSafe hLt.1 (envRenRel_append_left hRel)) fun q => ?_
    cases q.1 with
    | ptr opt =>
      cases opt with
      | none => exact exceptOkEq_refl _
      | some ptr =>
        dsimp only [bind, Except.bind]
        refine exceptOkEq_bind (ih ce (by simp at hle; omega) hSafe hLt.2.1 (envRenRel_append_left (envRenRel_append_right hRel))) fun r => ?_
        cases r.1 with
        | int _ =>
          dsimp only [bind, Except.bind]
          exact exceptOkEq_bind (evalSemPairs_rename_step rest2 (by simp at hle; omega) hSafe hLt.2.2 (envRenRel_append_right (envRenRel_append_right hRel))) fun _ => exceptOkEq_refl _
        | _ => exact exceptOkEq_refl _
    | _ => exact exceptOkEq_refl _

private theorem evalWaitForArgs_rename_step {es : List (Option Expr)} {ren : VarRen} {e₁ e₂ : Env}
    {st : RuntimeState} (hle : sizeOf es ≤ n) (hSafe : RenSafe baseId ren)
    (hLt : exprMaxVarIdOptList es < baseId) (hRel : EnvRenRel (exprOptListFreeVars es) ren e₁ e₂) :
    ExceptOkEq (evalWaitForArgs fnEnv td e₁ st (renameExprOptList ren es)) (evalWaitForArgs fnEnv td e₂ st es) := by
  induction es generalizing st with
  | nil => simp [renameExprOptList, evalWaitForArgs, ExceptOkEq]
  | cons a rest ihL =>
    cases a with
    | none => simp [renameExprOptList, evalWaitForArgs, ExceptOkEq]
    | some e =>
      simp only [exprMaxVarIdOptList, Nat.max_lt] at hLt
      rw [renameExprOptList, evalWaitForArgs, evalWaitForArgs]
      dsimp only [exprOptListFreeVars] at hRel ⊢
      refine exceptOkEq_bind (ih e (by simp at hle; omega) hSafe hLt.1 (envRenRel_append_left hRel)) fun q => ?_
      cases q.1 with
      | task tid =>
        dsimp only; split
        · exact exceptOkEq_bind (ihL (by simp at hle; omega) hLt.2 (envRenRel_append_right hRel)) fun _ => exceptOkEq_refl _
        · exact exceptOkEq_refl _
      | int k =>
        cases k with
        | ofNat m =>
          cases m with
          | zero => exact exceptOkEq_bind (ihL (by simp at hle; omega) hLt.2 (envRenRel_append_right hRel)) fun _ => exceptOkEq_refl _
          | succ _ => exact exceptOkEq_refl _
        | negSucc _ => exact exceptOkEq_refl _
      | _ => exact exceptOkEq_refl _

private theorem evalIntrinsic_rename_step {fn : Intrinsic} {args : List (Option Expr)}
    {ren : VarRen} {e₁ e₂ : Env} {st : RuntimeState}
    (hle : sizeOf args ≤ n) (hSafe : RenSafe baseId ren)
    (hLt : exprMaxVarIdOptList args < baseId) (hRel : EnvRenRel (exprOptListFreeVars args) ren e₁ e₂) :
    ExceptOkEq (evalExpr fnEnv td e₁ st (renameExpr ren (.intrinsic fn args)))
               (evalExpr fnEnv td e₂ st (.intrinsic fn args)) := by
  simp only [renameExpr]
  cases fn with
  | abs | traceBegin | traceEnd =>
    cases args with
    | nil => simp [renameExprOptList, evalExpr, ExceptOkEq]
    | cons a rest =>
      cases a with
      | none => simp [renameExprOptList, evalExpr, ExceptOkEq]
      | some ae =>
        cases rest with
        | cons b _ => cases b <;> simp [renameExprOptList, evalExpr, ExceptOkEq]
        | nil =>
          simp only [renameExprOptList, exprOptListFreeVars, List.append_nil,
            exprMaxVarIdOptList, Nat.max_lt, evalExpr] at hLt hRel ⊢
          exact exceptOkEq_bind (ih ae (by simp at hle; omega) hSafe hLt.1 hRel) fun _ => exceptOkEq_refl _
  | andThen =>
    simp only [evalExpr]; exact evalShortCircuit_rename_step ih hle hSafe hLt hRel
  | orElse =>
    simp only [evalExpr]; exact evalShortCircuit_rename_step ih hle hSafe hLt hRel
  | bufferAt =>
    cases args with
    | nil => simp [renameExprOptList, evalExpr, ExceptOkEq]
    | cons a rest =>
      cases a with
      | none => simp [renameExprOptList, evalExpr, ExceptOkEq]
      | some ae =>
        cases ae with
        | var sym =>
          simp only [renameExprOptList, renameExpr, exprOptListFreeVars, exprFreeVars,
            exprMaxVarIdOptList, exprMaxVarId, Nat.max_lt, evalExpr] at hLt hRel ⊢
          simp only [Env.lookupBuf, hRel sym List.mem_cons_self]
          cases e₂ sym with
          | none => trivial
          | some rv =>
            cases rv with
            | buf b =>
              exact exceptOkEq_bind (evalOptIntExprList_rename_step ih (by simp at hle; omega) hSafe hLt.2 (envRenRel_append_right hRel)) fun _ => exceptOkEq_refl _
            | _ => trivial
        | bufField _ _ | const _ | constBuf _ | letE _ _ | binOp _ _ _ | not _
        | select _ _ _ | intrinsic _ _ | call _ _ => simp [renameExprOptList, renameExpr, evalExpr, ExceptOkEq]
  | bufferSizeBytes | validateBuffer | free =>
    cases args with
    | nil => simp [renameExprOptList, evalExpr, ExceptOkEq]
    | cons a rest =>
      cases a with
      | none => simp [renameExprOptList, evalExpr, ExceptOkEq]
      | some ae =>
        cases ae with
        | var sym =>
          cases rest with
          | cons b _ => cases b <;> simp [renameExprOptList, renameExpr, evalExpr, ExceptOkEq]
          | nil =>
            simp only [renameExprOptList, renameExpr, exprOptListFreeVars, exprFreeVars,
              List.append_nil, evalExpr] at hRel ⊢
            simp only [Env.lookupBuf, hRel sym List.mem_cons_self]
            cases (e₂ sym).bind RuntimeVal.asBuf? with
            | none => simp [ExceptOkEq]
            | some b => exact exceptOkEq_refl _
        | bufField _ _ | const _ | constBuf _ | letE _ _ | binOp _ _ _ | not _
        | select _ _ _ | intrinsic _ _ | call _ _ => simp [renameExprOptList, renameExpr, evalExpr, ExceptOkEq]
  | semaphoreInit =>
    cases args with
    | nil => simp [renameExprOptList, evalExpr, ExceptOkEq]
    | cons a rest =>
      cases a with
      | none => simp [renameExprOptList, evalExpr, ExceptOkEq]
      | some semE =>
        cases rest with
        | nil => simp [renameExprOptList, evalExpr, ExceptOkEq]
        | cons cnt? rest2 =>
          cases rest2 with
          | cons c _ =>
            cases cnt? <;> cases c <;> simp [renameExprOptList, evalExpr, ExceptOkEq]
          | nil =>
            cases cnt? with
            | none =>
              simp only [renameExprOptList, exprOptListFreeVars, List.append_nil,
                exprMaxVarIdOptList, Nat.max_lt, evalExpr] at hLt hRel ⊢
              exact exceptOkEq_bind (ih semE (by simp at hle; omega) hSafe hLt.1 hRel) fun _ => exceptOkEq_refl _
            | some ce =>
              simp only [renameExprOptList, exprOptListFreeVars, List.append_nil,
                exprMaxVarIdOptList, Nat.max_lt, evalExpr] at hLt hRel ⊢
              refine exceptOkEq_bind (ih semE (by simp at hle; omega) hSafe hLt.1 (envRenRel_append_left hRel)) fun q => ?_
              cases q.1 with
              | ptr opt =>
                cases opt with
                | none => exact exceptOkEq_refl _
                | some ptr =>
                  dsimp only [bind, Except.bind]
                  exact exceptOkEq_bind (ih ce (by simp at hle; omega) hSafe hLt.2.1 (envRenRel_append_right hRel)) fun _ => exceptOkEq_refl _
              | _ => exact exceptOkEq_refl _
  | semaphoreSignal | semaphoreWait =>
    unfold evalExpr
    exact exceptOkEq_bind (evalSemPairs_rename_step ih args hle hSafe hLt hRel) fun _ => exceptOkEq_refl _
  | waitFor =>
    cases args with
    | nil => simp [renameExprOptList, evalExpr, ExceptOkEq]
    | cons a rest =>
      cases a with
      | none => simp [renameExprOptList, evalExpr, evalWaitForArgs, bind, Except.bind, ExceptOkEq]
      | some e =>
        simp only [renameExprOptList, evalExpr]
        exact exceptOkEq_bind (evalWaitForArgs_rename_step ih hle hSafe hLt hRel) fun _ => exceptOkEq_refl _

end Step

private theorem evalExpr_rename_aux :
    ∀ (n : Nat) (e : Expr), sizeOf e < n → ∀ {ren : VarRen} {e₁ e₂ : Env} {st : RuntimeState},
      RenSafe baseId ren → exprMaxVarId e < baseId → EnvRenRel (exprFreeVars e) ren e₁ e₂ →
      ExceptOkEq (evalExpr fnEnv td e₁ st (renameExpr ren e)) (evalExpr fnEnv td e₂ st e)
  | 0, _, h, _, _, _, _, _, _, _ => by omega
  | n + 1, e, hle, ren, e₁, e₂, st, hSafe, hLt, hRel => by
    have ih := evalExpr_rename_aux n
    cases e with
    | var sym =>
      simp only [renameExpr, evalExpr, hRel sym List.mem_cons_self]
      cases e₂ sym <;> simp [ExceptOkEq]
    | bufField sym f =>
      simp only [renameExpr, evalExpr, Env.lookupBuf, hRel sym List.mem_cons_self]
      cases (e₂ sym).bind RuntimeVal.asBuf? <;> simp [ExceptOkEq]
    | const _ | constBuf _ => simp [renameExpr, evalExpr, ExceptOkEq]
    | letE lets body =>
      simp only [exprMaxVarId, Nat.max_lt] at hLt
      simp only [renameExpr, evalExpr]; dsimp only [bind, Except.bind]
      have hBodyLt : ∀ v ∈ exprFreeVars body, v.id < baseId := fun v hv =>
        Nat.lt_of_le_of_lt (exprFreeVars_le_maxVarId hv) hLt.2
      have hM := evalLetExprBindings_rename_step ih (st := st) (by simp at hle; omega) hSafe hLt.1 hBodyLt hRel
      cases h1 : evalLetExprBindings fnEnv td e₁ st (renameExprLets ren lets).1 with
      | error _ =>
        cases h2 : evalLetExprBindings fnEnv td e₂ st lets with
        | error _ => trivial
        | ok _ => simp [h1, h2] at hM
      | ok p1 =>
        cases h2 : evalLetExprBindings fnEnv td e₂ st lets with
        | error _ => simp [h1, h2] at hM
        | ok p2 =>
          simp only [h1, h2] at hM
          rcases hM with ⟨hStEq, hSafe', hRel'⟩
          dsimp only; rw [hStEq]
          exact ih body (by simp at hle; omega) hSafe' hLt.2 hRel'
    | binOp op a b =>
      simp only [exprMaxVarId, Nat.max_lt] at hLt
      simp only [renameExpr, evalExpr, exprFreeVars] at hRel ⊢
      refine exceptOkEq_bind (ih a (by simp at hle; omega) hSafe hLt.1 (envRenRel_append_left hRel)) fun _ => ?_
      exact exceptOkEq_bind (ih b (by simp at hle; omega) hSafe hLt.2 (envRenRel_append_right hRel)) fun _ => exceptOkEq_refl _
    | not a =>
      simp only [renameExpr, evalExpr]
      exact exceptOkEq_bind (ih a (by simp at hle; omega) hSafe hLt hRel) fun _ => exceptOkEq_refl _
    | select c t f =>
      simp only [exprMaxVarId, Nat.max_lt] at hLt
      simp only [renameExpr, evalExpr, exprFreeVars] at hRel ⊢
      refine exceptOkEq_bind (ih c (by simp at hle; omega) hSafe hLt.1 (envRenRel_append_left (envRenRel_append_left hRel))) fun _ => ?_
      split
      · exact ih t (by simp at hle; omega) hSafe hLt.2.1 (envRenRel_append_right (envRenRel_append_left hRel))
      · exact ih f (by simp at hle; omega) hSafe hLt.2.2 (envRenRel_append_right hRel)
    | call fn args =>
      simp only [renameExpr, evalExpr]
      exact exceptOkEq_bind (evalIntExprList_rename_step ih (by simp at hle; omega) hSafe hLt hRel) fun _ => exceptOkEq_refl _
    | intrinsic fn args =>
      exact evalIntrinsic_rename_step ih (by simp at hle; omega) hSafe hLt hRel

theorem evalExpr_renameExpr_okEq {e : Expr} {ren : VarRen} {e₁ e₂ : Env} {st : RuntimeState}
    (hSafe : RenSafe baseId ren) (hLt : exprMaxVarId e < baseId)
    (hRel : EnvRenRel (exprFreeVars e) ren e₁ e₂) :
    ExceptOkEq (evalExpr fnEnv td e₁ st (renameExpr ren e)) (evalExpr fnEnv td e₂ st e) :=
  evalExpr_rename_aux (sizeOf e + 1) e (Nat.lt_succ_self _) hSafe hLt hRel

theorem evalIntExpr_renameExpr_okEq {e : Expr} {ren : VarRen} {e₁ e₂ : Env} {st : RuntimeState}
    (hSafe : RenSafe baseId ren) (hLt : exprMaxVarId e < baseId)
    (hRel : EnvRenRel (exprFreeVars e) ren e₁ e₂) :
    ExceptOkEq (evalIntExpr fnEnv td e₁ st (renameExpr ren e)) (evalIntExpr fnEnv td e₂ st e) := by
  unfold evalIntExpr
  exact exceptOkEq_bind (evalExpr_renameExpr_okEq hSafe hLt hRel) fun _ => exceptOkEq_refl _

theorem evalOptIntExpr_renameOptExpr_okEq {e? : Option Expr} {ren : VarRen} {e₁ e₂ : Env} {st : RuntimeState} {d : Int}
    (hSafe : RenSafe baseId ren) (hLt : optExprMaxVarId e? < baseId)
    (hRel : EnvRenRel (optExprFreeVars e?) ren e₁ e₂) :
    ExceptOkEq (evalOptIntExpr fnEnv td e₁ st (renameOptExpr ren e?) d) (evalOptIntExpr fnEnv td e₂ st e? d) := by
  cases e? with
  | none => exact exceptOkEq_refl _
  | some e => exact evalIntExpr_renameExpr_okEq hSafe hLt hRel

theorem evalIntervalExpr_renameIntervalExpr_okEq {iv : IntervalExpr} {ren : VarRen} {e₁ e₂ : Env} {st : RuntimeState}
    (hSafe : RenSafe baseId ren) (hLt : intervalExprMaxVarId iv < baseId)
    (hRel : EnvRenRel (intervalFreeVars iv) ren e₁ e₂) :
    ExceptOkEq (evalIntervalExpr fnEnv td e₁ st (renameIntervalExpr ren iv)) (evalIntervalExpr fnEnv td e₂ st iv) := by
  unfold intervalExprMaxVarId at hLt; simp only [Nat.max_lt] at hLt
  unfold evalIntervalExpr renameIntervalExpr; unfold intervalFreeVars at hRel
  rcases iv with ⟨_ | lo, _ | hi⟩ <;> try exact exceptOkEq_refl _
  simp only [renameOptExpr, optExprFreeVars] at hRel ⊢
  refine exceptOkEq_bind (evalIntExpr_renameExpr_okEq hSafe hLt.1 (envRenRel_append_left hRel)) fun _ => ?_
  exact exceptOkEq_bind (evalIntExpr_renameExpr_okEq hSafe hLt.2 (envRenRel_append_right hRel)) fun _ => exceptOkEq_refl _

theorem evalIntervalExprWithDefault_renameIntervalExpr_okEq {iv : IntervalExpr} {ren : VarRen}
    {e₁ e₂ : Env} {st : RuntimeState} {defIv : Interval}
    (hSafe : RenSafe baseId ren) (hLt : intervalExprMaxVarId iv < baseId)
    (hRel : EnvRenRel (intervalFreeVars iv) ren e₁ e₂) :
    ExceptOkEq (evalIntervalExprWithDefault fnEnv td e₁ st (renameIntervalExpr ren iv) defIv)
      (evalIntervalExprWithDefault fnEnv td e₂ st iv defIv) := by
  unfold intervalExprMaxVarId at hLt; simp only [Nat.max_lt] at hLt
  unfold evalIntervalExprWithDefault renameIntervalExpr; unfold intervalFreeVars at hRel
  refine exceptOkEq_bind (evalOptIntExpr_renameOptExpr_okEq hSafe hLt.1 (envRenRel_append_left hRel)) fun _ => ?_
  exact exceptOkEq_bind (evalOptIntExpr_renameOptExpr_okEq hSafe hLt.2 (envRenRel_append_right hRel)) fun _ => exceptOkEq_refl _

theorem evalOptIntervalExpr_renameIntervalExpr_okEq {iv : IntervalExpr} {ren : VarRen}
    {e₁ e₂ : Env} {st : RuntimeState}
    (hSafe : RenSafe baseId ren) (hLt : intervalExprMaxVarId iv < baseId)
    (hRel : EnvRenRel (intervalFreeVars iv) ren e₁ e₂) :
    ExceptOkEq (evalOptIntervalExpr fnEnv td e₁ st (renameIntervalExpr ren iv)) (evalOptIntervalExpr fnEnv td e₂ st iv) := by
  unfold intervalExprMaxVarId at hLt; simp only [Nat.max_lt] at hLt
  unfold evalOptIntervalExpr renameIntervalExpr; unfold intervalFreeVars at hRel
  rcases iv with ⟨_ | lo, _ | hi⟩
  · exact exceptOkEq_refl _
  · simp only [renameOptExpr, optExprFreeVars, List.nil_append] at hRel ⊢
    dsimp only [bind, Except.bind]
    exact exceptOkEq_bind (evalIntExpr_renameExpr_okEq hSafe hLt.2 hRel) fun _ => exceptOkEq_refl _
  · simp only [renameOptExpr, optExprFreeVars, List.append_nil] at hRel ⊢
    exact exceptOkEq_bind (evalIntExpr_renameExpr_okEq hSafe hLt.1 hRel) fun _ => exceptOkEq_refl _
  · simp only [renameOptExpr, optExprFreeVars] at hRel ⊢
    refine exceptOkEq_bind (evalIntExpr_renameExpr_okEq hSafe hLt.1 (envRenRel_append_left hRel)) fun _ => ?_
    dsimp only [bind, Except.bind]
    exact exceptOkEq_bind (evalIntExpr_renameExpr_okEq hSafe hLt.2 (envRenRel_append_right hRel)) fun _ => exceptOkEq_refl _

theorem evalOptIntervalList_renameBoxExpr_okEq {bs : BoxExpr} {ren : VarRen} {e₁ e₂ : Env} {st : RuntimeState}
    (hSafe : RenSafe baseId ren) (hLt : ∀ iv ∈ bs, intervalExprMaxVarId iv < baseId)
    (hRel : EnvRenRel (intervalListFreeVars bs) ren e₁ e₂) :
    ExceptOkEq (evalOptIntervalList fnEnv td e₁ st (renameBoxExpr ren bs)) (evalOptIntervalList fnEnv td e₂ st bs) := by
  unfold evalOptIntervalList renameBoxExpr
  suffices ∀ (acc : List (Option Int × Option Int)) (s : RuntimeState),
      ExceptOkEq
        ((bs.map (renameIntervalExpr ren)).foldlM (fun (a, s) iv => do let (p, s') ← evalOptIntervalExpr fnEnv td e₁ s iv; .ok (a ++ [p], s')) (acc, s))
        (bs.foldlM (fun (a, s) iv => do let (p, s') ← evalOptIntervalExpr fnEnv td e₂ s iv; .ok (a ++ [p], s')) (acc, s)) from this [] st
  induction bs with
  | nil => intro _ _; exact exceptOkEq_refl _
  | cons b rest ih =>
    intro acc s; simp only [List.map_cons, List.foldlM_cons]
    simp only [intervalListFreeVars, List.flatMap_cons] at hRel
    refine exceptOkEq_bind (exceptOkEq_bind (evalOptIntervalExpr_renameIntervalExpr_okEq hSafe (hLt b List.mem_cons_self) (envRenRel_append_left hRel)) fun _ => exceptOkEq_refl _) fun _ => ?_
    exact ih (fun iv hiv => hLt iv (List.mem_cons_of_mem _ hiv)) (envRenRel_append_right hRel) _ _

theorem evalDimExpr_renameDimExpr_okEq {de : DimExpr} {ren : VarRen} {e₁ e₂ : Env} {st : RuntimeState} {ds df : Int}
    (hSafe : RenSafe baseId ren) (hLt : dimExprMaxVarId de < baseId)
    (hRel : EnvRenRel (dimExprFreeVars de) ren e₁ e₂) :
    ExceptOkEq (evalDimExpr fnEnv td e₁ st (renameDimExpr ren de) ds df) (evalDimExpr fnEnv td e₂ st de ds df) := by
  unfold dimExprMaxVarId at hLt; simp only [Nat.max_lt] at hLt
  unfold evalDimExpr renameDimExpr; unfold dimExprFreeVars at hRel
  refine exceptOkEq_bind (evalIntervalExpr_renameIntervalExpr_okEq hSafe hLt.1 (envRenRel_append_left (envRenRel_append_left hRel))) fun _ => ?_
  refine exceptOkEq_bind (evalOptIntExpr_renameOptExpr_okEq hSafe hLt.2.1 (envRenRel_append_right (envRenRel_append_left hRel))) fun _ => ?_
  exact exceptOkEq_bind (evalOptIntExpr_renameOptExpr_okEq hSafe hLt.2.2 (envRenRel_append_right hRel)) fun _ => exceptOkEq_refl _

theorem evalDimExprs_renameDimExprs_okEq {ds : List DimExpr} {ren : VarRen} {e₁ e₂ : Env} {st : RuntimeState} {dS dF : Int}
    (hSafe : RenSafe baseId ren) (hLt : ∀ d ∈ ds, dimExprMaxVarId d < baseId)
    (hRel : EnvRenRel (dimExprListFreeVars ds) ren e₁ e₂) :
    ExceptOkEq (evalDimExprs fnEnv td e₁ st (renameDimExprs ren ds) dS dF) (evalDimExprs fnEnv td e₂ st ds dS dF) := by
  unfold evalDimExprs renameDimExprs
  suffices ∀ (acc : List DimVal) (s : RuntimeState),
      ExceptOkEq
        ((ds.map (renameDimExpr ren)).foldlM (fun (a, s) d => do let (dv, s') ← evalDimExpr fnEnv td e₁ s d dS dF; .ok (a ++ [dv], s')) (acc, s))
        (ds.foldlM (fun (a, s) d => do let (dv, s') ← evalDimExpr fnEnv td e₂ s d dS dF; .ok (a ++ [dv], s')) (acc, s)) from this [] st
  induction ds with
  | nil => intro _ _; exact exceptOkEq_refl _
  | cons d rest ih =>
    intro acc s; simp only [List.map_cons, List.foldlM_cons]
    simp only [dimExprListFreeVars, List.flatMap_cons] at hRel
    refine exceptOkEq_bind (exceptOkEq_bind (evalDimExpr_renameDimExpr_okEq hSafe (hLt d List.mem_cons_self) (envRenRel_append_left hRel)) fun _ => exceptOkEq_refl _) fun _ => ?_
    exact ih (fun x hx => hLt x (List.mem_cons_of_mem _ hx)) (envRenRel_append_right hRel) _ _

theorem evalIntExprList_renameExprList_okEq {es : List Expr} {ren : VarRen} {e₁ e₂ : Env} {st : RuntimeState}
    (hSafe : RenSafe baseId ren) (hLt : exprMaxVarIdList es < baseId)
    (hRel : EnvRenRel (exprListFreeVars es) ren e₁ e₂) :
    ExceptOkEq (evalIntExprList fnEnv td e₁ st (renameExprList ren es)) (evalIntExprList fnEnv td e₂ st es) :=
  evalIntExprList_rename_step (evalExpr_rename_aux (sizeOf es)) le_rfl hSafe hLt hRel

theorem evalOptIntExprList_renameExprOptList_okEq {es : List (Option Expr)} {ren : VarRen} {e₁ e₂ : Env} {st : RuntimeState}
    (hSafe : RenSafe baseId ren) (hLt : exprMaxVarIdOptList es < baseId)
    (hRel : EnvRenRel (exprOptListFreeVars es) ren e₁ e₂) :
    ExceptOkEq (evalOptIntExprList fnEnv td e₁ st (renameExprOptList ren es)) (evalOptIntExprList fnEnv td e₂ st es) :=
  evalOptIntExprList_rename_step (evalExpr_rename_aux (sizeOf es)) le_rfl hSafe hLt hRel

theorem lookupBuffers_map_ren_okEq {syms : List Var} {ren : VarRen} {e₁ e₂ : Env}
    (hRel : EnvRenRel syms ren e₁ e₂) :
    ExceptOkEq (lookupBuffers e₁ (syms.map ren)) (lookupBuffers e₂ syms) := by
  induction syms with
  | nil => exact exceptOkEq_refl _
  | cons v rest ih =>
    simp only [List.map_cons, lookupBuffers, List.mapM_cons]
    have hHead : ExceptOkEq
        (match e₁.lookupBuf (ren v) with | some b => .ok b | none => .error (.unboundVar (ren v)))
        (match e₂.lookupBuf v with | some b => .ok b | none => .error (.unboundVar v)) := by
      simp only [Env.lookupBuf, hRel v List.mem_cons_self]
      cases (e₂ v).bind RuntimeVal.asBuf? <;> simp [ExceptOkEq]
    refine exceptOkEq_bind hHead fun _ => ?_
    exact exceptOkEq_bind (ih (fun x hx => hRel x (List.mem_cons_of_mem _ hx))) fun _ => exceptOkEq_refl _

theorem execCopyStmt_rename_okEq {srcBuf dstBuf : BufferVal} {padBuf? : Option BufferVal}
    {srcX : List Expr} {dstX : List Var} {ren : VarRen} {e₁ e₂ : Env} {st : RuntimeState}
    (hSafe : RenSafe baseId ren) (hSrcLt : exprMaxVarIdList srcX < baseId)
    (hDstLt : ∀ d ∈ dstX, d.id < baseId)
    (hRel : EnvRenRel ((exprListFreeVars srcX).filter fun v => !(v ∈ dstX)) ren e₁ e₂) :
    ExceptOkEq
      (execCopyStmt fnEnv td e₁ st srcBuf (renameExprList (dstX.foldl (fun r v => r.set v v) ren) srcX) dstBuf dstX padBuf?)
      (execCopyStmt fnEnv td e₂ st srcBuf srcX dstBuf dstX padBuf?) := by
  have hFoldSafe : ∀ (ds : List Var) (r : VarRen), RenSafe baseId r →
      RenSafe baseId (ds.foldl (fun acc v => acc.set v v) r) := by
    intro ds; induction ds with | nil => exact fun _ h => h | cons d rs ih => exact fun r h => ih _ (renSafe_set_self h d)
  have hFoldRel : ∀ (ps : List (Var × Nat)) (r : VarRen) (a₁ a₂ : Env) (c : Coord),
      RenSafe baseId r → (∀ p ∈ ps, p.1.id < baseId) →
      EnvRenRel ((exprListFreeVars srcX).filter fun v => !(v ∈ ps.map Prod.fst)) r a₁ a₂ →
      EnvRenRel (exprListFreeVars srcX) (ps.foldl (fun acc p => acc.set p.1 p.1) r)
        (ps.foldl (fun e (v, i) => e.set v (.int (c.getD i 0))) a₁)
        (ps.foldl (fun e (v, i) => e.set v (.int (c.getD i 0))) a₂) := by
    intro ps; induction ps with
    | nil =>
      intro r a₁ a₂ _ _ _ hR
      exact envRenRel_mono (fun x hx => List.mem_filter.mpr ⟨hx, by simp⟩) hR
    | cons p rest ih =>
      rcases p with ⟨d, idx⟩; intro r a₁ a₂ c hS hDLt hR
      simp only [List.foldl_cons]
      refine ih (r.set d d) _ _ c (renSafe_set_self hS d)
        (fun q hq => hDLt q (List.mem_cons_of_mem _ hq)) ?_
      refine envRenRel_set_fresh (fun x hx hxd => ?_) ?_
      · have hxLt : x.id < baseId := Nat.lt_of_le_of_lt (exprListFreeVars_le_maxVarId (List.mem_filter.mp hx).1) hSrcLt
        exact renSafe_ne_orig hS hxLt (hDLt (d, idx) List.mem_cons_self) hxd
      · refine envRenRel_mono (fun x hx => ?_) hR
        simp only [List.mem_filter, bne_iff_ne, Bool.not_eq_true', decide_eq_false_iff_not,
          List.map_cons, List.mem_cons, not_or] at hx ⊢
        exact ⟨hx.1.1, hx.2, hx.1.2⟩
  have hFoldEq : ∀ (ds : List Var) (k : Nat) (r : VarRen),
      (ds.zipIdx k).foldl (fun acc p => acc.set p.1 p.1) r = ds.foldl (fun acc v => acc.set v v) r := by
    intro ds; induction ds with | nil => intros; rfl | cons d rs ih => intro k r; exact ih (k + 1) (r.set d d)
  have hMapZip : ∀ (ds : List Var) (k : Nat), (ds.zipIdx k).map Prod.fst = ds := by
    intro ds; induction ds with | nil => intros; rfl | cons _ rs ih => intro k; exact congrArg (_ :: ·) (ih (k + 1))
  have hFoldM : ∀ (cs : List Coord) (f₁ f₂ : RuntimeState → Coord → Except EvalError RuntimeState) (s : RuntimeState),
      (∀ curSt c, ExceptOkEq (f₁ curSt c) (f₂ curSt c)) →
      ExceptOkEq (cs.foldlM f₁ s) (cs.foldlM f₂ s) := by
    intro cs; induction cs with
    | nil => intros; exact exceptOkEq_refl _
    | cons c rest ih =>
      intro f₁ f₂ s hf; simp only [List.foldlM_cons]
      exact exceptOkEq_bind (hf s c) fun s' => ih f₁ f₂ s' hf
  unfold execCopyStmt; dsimp only; split
  · exact exceptOkEq_refl _
  · refine hFoldM _ _ _ st fun curSt c => ?_
    have hR := hFoldRel dstX.zipIdx ren e₁ e₂ c hSafe
      (fun p hp => hDstLt p.1 (by rw [← hMapZip dstX 0]; exact List.mem_map.mpr ⟨p, hp, rfl⟩))
      (by rwa [hMapZip])
    rw [hFoldEq dstX 0 ren] at hR
    exact exceptOkEq_bind (evalIntExprList_renameExprList_okEq (hFoldSafe dstX ren hSafe) hSrcLt hR) fun _ => exceptOkEq_refl _

end RenameEval

end Slinky.Builder
