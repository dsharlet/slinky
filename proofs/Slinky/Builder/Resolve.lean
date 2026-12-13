/-
Stage 1 of verified DAG-based `build_pipeline`: topological sorting, `LoopNest` schedule
resolution, per-scope item ordering, and CompCert-style decidable validation.

Mirrors `topological_sort`, `resolve_loop_nest`, and `order_scope_items` in
`slinky/builder/pipeline.cc`.
-/

module

public import Slinky.Core.Var
public import Slinky.Input.IR
public import Slinky.Input.WellFormed
public import Slinky.Correctness
public import Slinky.Builder.Fresh

@[expose] public section

namespace Slinky.Builder

/-! ### Decidable List & `LoopNest` Helpers -/

/-- Return the index of the first occurrence of `x` in `l`, or `none`. -/
def idxOf? {α : Type} [BEq α] : List α → α → Option Nat
  | [], _ => none
  | a :: rest, x =>
    if a == x then some 0
    else (idxOf? rest x).map (· + 1)

theorem idxOf?_some_getElem? {α : Type} [BEq α] [LawfulBEq α] :
    ∀ {l : List α} {x : α} {i : Nat}, idxOf? l x = some i → l[i]? = some x
  | [], _, _, h => by simp [idxOf?] at h
  | a :: rest, x, i, h => by
    simp only [idxOf?] at h
    by_cases hax : (a == x) = true
    · simp only [hax, ↓reduceIte, Option.some.injEq] at h
      subst h
      simp [beq_iff_eq.mp hax]
    · simp only [hax, Bool.false_eq_true, ↓reduceIte] at h
      cases hr : idxOf? rest x with
      | none => simp [hr] at h
      | some j =>
        simp only [hr, Option.map_some, Option.some.injEq] at h
        subst h
        simpa using idxOf?_some_getElem? hr

theorem idxOf?_mem_iff {α : Type} [BEq α] [LawfulBEq α] :
    ∀ (l : List α) (x : α), x ∈ l ↔ (idxOf? l x).isSome = true
  | [], x => by simp [idxOf?]
  | a :: rest, x => by
    simp only [idxOf?, List.mem_cons]
    by_cases hax : a = x
    · subst hax; simp
    · have hne : (a == x) = false := beq_false_of_ne hax
      simp only [hne, Bool.false_eq_true, ↓reduceIte, Option.isSome_map]
      constructor
      · intro h; rcases h with h' | hr
        · exact absurd h'.symm hax
        · exact (idxOf?_mem_iff rest x).mp hr
      · intro h; exact Or.inr ((idxOf?_mem_iff rest x).mpr h)

theorem idxOf?_eq_some_of_nodup {α : Type} [BEq α] [LawfulBEq α] :
    ∀ {l : List α} {i : Nat} {x : α}, l.Nodup → l[i]? = some x → idxOf? l x = some i
  | [], _, _, _, h => by simp at h
  | a :: rest, 0, x, _, h => by
    simp only [List.getElem?_cons_zero, Option.some.injEq] at h
    subst h; simp [idxOf?]
  | a :: rest, i + 1, x, hnd, h => by
    simp only [List.getElem?_cons_succ] at h
    have ⟨hnot, hnd'⟩ := List.nodup_cons.mp hnd
    have hne : a ≠ x := fun heq => hnot (heq ▸ List.mem_of_getElem? h)
    have hbf : (a == x) = false := beq_false_of_ne hne
    simp only [idxOf?, hbf, Bool.false_eq_true, ↓reduceIte]
    rw [idxOf?_eq_some_of_nodup hnd' h]; rfl

theorem idxOf?_some_of_mem {α : Type} [BEq α] [LawfulBEq α] {l : List α} {x : α} (h : x ∈ l) :
    ∃ i, idxOf? l x = some i ∧ l[i]? = some x := by
  have hs := (idxOf?_mem_iff l x).mp h
  cases hi : idxOf? l x with
  | none => simp [hi] at hs
  | some i => exact ⟨i, rfl, idxOf?_some_getElem? hi⟩

/-- Computable `Nodup` decision procedure. -/
def listNodupBool {α : Type} [BEq α] : List α → Bool
  | [] => true
  | a :: rest => !(rest.any (· == a)) && listNodupBool rest

theorem listNodupBool_iff {α : Type} [BEq α] [LawfulBEq α] :
    ∀ l : List α, listNodupBool l = true ↔ l.Nodup
  | [] => by simp [listNodupBool]
  | a :: rest => by
    simp only [listNodupBool, Bool.and_eq_true, Bool.not_eq_true', List.any_eq_false,
      beq_iff_eq, List.nodup_cons, listNodupBool_iff rest]
    constructor
    · rintro ⟨h1, h2⟩
      exact ⟨fun ha => h1 a ha rfl, h2⟩
    · rintro ⟨h1, h2⟩
      exact ⟨fun x hx hxa => h1 (hxa ▸ hx), h2⟩

-- Computable structural equality on `Expr`.
mutual

def exprBeq : Expr → Expr → Bool
  | .var a, .var b => a == b
  | .bufField a fa, .bufField b fb => a == b && fa == fb
  | .const a, .const b => a == b
  | .constBuf a, .constBuf b => a == b
  | .letE l₁ b₁, .letE l₂ b₂ => exprLetsBeq l₁ l₂ && exprBeq b₁ b₂
  | .binOp o₁ a₁ b₁, .binOp o₂ a₂ b₂ => o₁ == o₂ && exprBeq a₁ a₂ && exprBeq b₁ b₂
  | .not a, .not b => exprBeq a b
  | .select c₁ t₁ f₁, .select c₂ t₂ f₂ => exprBeq c₁ c₂ && exprBeq t₁ t₂ && exprBeq f₁ f₂
  | .intrinsic f₁ a₁, .intrinsic f₂ a₂ => f₁ == f₂ && exprOptListBeq a₁ a₂
  | .call f₁ a₁, .call f₂ a₂ => f₁ == f₂ && exprListBeq a₁ a₂
  | _, _ => false

def exprLetsBeq : List (Var × Expr) → List (Var × Expr) → Bool
  | [], [] => true
  | (v₁, e₁) :: r₁, (v₂, e₂) :: r₂ => v₁ == v₂ && exprBeq e₁ e₂ && exprLetsBeq r₁ r₂
  | _, _ => false

def exprOptListBeq : List (Option Expr) → List (Option Expr) → Bool
  | [], [] => true
  | none :: r₁, none :: r₂ => exprOptListBeq r₁ r₂
  | some e₁ :: r₁, some e₂ :: r₂ => exprBeq e₁ e₂ && exprOptListBeq r₁ r₂
  | _, _ => false

def exprListBeq : List Expr → List Expr → Bool
  | [], [] => true
  | e₁ :: r₁, e₂ :: r₂ => exprBeq e₁ e₂ && exprListBeq r₁ r₂
  | _, _ => false

end

mutual

theorem exprBeq_eq_true_imp : ∀ {a b : Expr}, exprBeq a b = true → a = b
  | .var a, .var b, h => by simp [exprBeq] at h; rw [h]
  | .bufField a fa, .bufField b fb, h => by
    simp only [exprBeq, Bool.and_eq_true, beq_iff_eq] at h; rw [h.1, h.2]
  | .const a, .const b, h => by simp [exprBeq] at h; rw [h]
  | .constBuf a, .constBuf b, h => by simp [exprBeq] at h; rw [h]
  | .letE l₁ b₁, .letE l₂ b₂, h => by
    simp only [exprBeq, Bool.and_eq_true] at h
    rw [exprLetsBeq_eq_true_imp h.1, exprBeq_eq_true_imp h.2]
  | .binOp o₁ a₁ b₁, .binOp o₂ a₂ b₂, h => by
    simp only [exprBeq, Bool.and_eq_true, beq_iff_eq] at h
    rw [h.1.1, exprBeq_eq_true_imp h.1.2, exprBeq_eq_true_imp h.2]
  | .not a, .not b, h => by
    simp only [exprBeq] at h
    exact congrArg Expr.not (exprBeq_eq_true_imp (a := a) (b := b) h)
  | .select c₁ t₁ f₁, .select c₂ t₂ f₂, h => by
    simp only [exprBeq, Bool.and_eq_true] at h
    rw [exprBeq_eq_true_imp h.1.1, exprBeq_eq_true_imp h.1.2, exprBeq_eq_true_imp h.2]
  | .intrinsic f₁ a₁, .intrinsic f₂ a₂, h => by
    simp only [exprBeq, Bool.and_eq_true, beq_iff_eq] at h
    rw [h.1, exprOptListBeq_eq_true_imp h.2]
  | .call f₁ a₁, .call f₂ a₂, h => by
    simp only [exprBeq, Bool.and_eq_true, beq_iff_eq] at h
    rw [h.1, exprListBeq_eq_true_imp h.2]
  | .var _, .bufField _ _, h | .var _, .const _, h | .var _, .constBuf _, h | .var _, .letE _ _, h
  | .var _, .binOp _ _ _, h | .var _, .not _, h | .var _, .select _ _ _, h | .var _, .intrinsic _ _, h | .var _, .call _ _, h
  | .bufField _ _, .var _, h | .bufField _ _, .const _, h | .bufField _ _, .constBuf _, h | .bufField _ _, .letE _ _, h
  | .bufField _ _, .binOp _ _ _, h | .bufField _ _, .not _, h | .bufField _ _, .select _ _ _, h | .bufField _ _, .intrinsic _ _, h | .bufField _ _, .call _ _, h
  | .const _, .var _, h | .const _, .bufField _ _, h | .const _, .constBuf _, h | .const _, .letE _ _, h
  | .const _, .binOp _ _ _, h | .const _, .not _, h | .const _, .select _ _ _, h | .const _, .intrinsic _ _, h | .const _, .call _ _, h
  | .constBuf _, .var _, h | .constBuf _, .bufField _ _, h | .constBuf _, .const _, h | .constBuf _, .letE _ _, h
  | .constBuf _, .binOp _ _ _, h | .constBuf _, .not _, h | .constBuf _, .select _ _ _, h | .constBuf _, .intrinsic _ _, h | .constBuf _, .call _ _, h
  | .letE _ _, .var _, h | .letE _ _, .bufField _ _, h | .letE _ _, .const _, h | .letE _ _, .constBuf _, h
  | .letE _ _, .binOp _ _ _, h | .letE _ _, .not _, h | .letE _ _, .select _ _ _, h | .letE _ _, .intrinsic _ _, h | .letE _ _, .call _ _, h
  | .binOp _ _ _, .var _, h | .binOp _ _ _, .bufField _ _, h | .binOp _ _ _, .const _, h | .binOp _ _ _, .constBuf _, h
  | .binOp _ _ _, .letE _ _, h | .binOp _ _ _, .not _, h | .binOp _ _ _, .select _ _ _, h | .binOp _ _ _, .intrinsic _ _, h | .binOp _ _ _, .call _ _, h
  | .not _, .var _, h | .not _, .bufField _ _, h | .not _, .const _, h | .not _, .constBuf _, h
  | .not _, .letE _ _, h | .not _, .binOp _ _ _, h | .not _, .select _ _ _, h | .not _, .intrinsic _ _, h | .not _, .call _ _, h
  | .select _ _ _, .var _, h | .select _ _ _, .bufField _ _, h | .select _ _ _, .const _, h | .select _ _ _, .constBuf _, h
  | .select _ _ _, .letE _ _, h | .select _ _ _, .binOp _ _ _, h | .select _ _ _, .not _, h | .select _ _ _, .intrinsic _ _, h | .select _ _ _, .call _ _, h
  | .intrinsic _ _, .var _, h | .intrinsic _ _, .bufField _ _, h | .intrinsic _ _, .const _, h | .intrinsic _ _, .constBuf _, h
  | .intrinsic _ _, .letE _ _, h | .intrinsic _ _, .binOp _ _ _, h | .intrinsic _ _, .not _, h | .intrinsic _ _, .select _ _ _, h | .intrinsic _ _, .call _ _, h
  | .call _ _, .var _, h | .call _ _, .bufField _ _, h | .call _ _, .const _, h | .call _ _, .constBuf _, h
  | .call _ _, .letE _ _, h | .call _ _, .binOp _ _ _, h | .call _ _, .not _, h | .call _ _, .select _ _ _, h | .call _ _, .intrinsic _ _, h =>
    by simp [exprBeq] at h
termination_by a _ _ => sizeOf a

theorem exprLetsBeq_eq_true_imp : ∀ {a b : List (Var × Expr)}, exprLetsBeq a b = true → a = b
  | [], [], _ => rfl
  | (v₁, e₁) :: r₁, (v₂, e₂) :: r₂, h => by
    simp only [exprLetsBeq, Bool.and_eq_true, beq_iff_eq] at h
    rw [h.1.1, exprBeq_eq_true_imp h.1.2, exprLetsBeq_eq_true_imp h.2]
  | [], _ :: _, h | _ :: _, [], h => by simp [exprLetsBeq] at h
termination_by a _ _ => sizeOf a

theorem exprOptListBeq_eq_true_imp : ∀ {a b : List (Option Expr)}, exprOptListBeq a b = true → a = b
  | [], [], _ => rfl
  | none :: r₁, none :: r₂, h => by
    simp only [exprOptListBeq] at h
    exact congrArg (none :: ·) (exprOptListBeq_eq_true_imp (a := r₁) (b := r₂) h)
  | some e₁ :: r₁, some e₂ :: r₂, h => by
    simp only [exprOptListBeq, Bool.and_eq_true] at h
    rw [exprBeq_eq_true_imp h.1, exprOptListBeq_eq_true_imp h.2]
  | [], _ :: _, h | _ :: _, [], h | none :: _, some _ :: _, h | some _ :: _, none :: _, h =>
    by simp [exprOptListBeq] at h
termination_by a _ _ => sizeOf a

theorem exprListBeq_eq_true_imp : ∀ {a b : List Expr}, exprListBeq a b = true → a = b
  | [], [], _ => rfl
  | e₁ :: r₁, e₂ :: r₂, h => by
    simp only [exprListBeq, Bool.and_eq_true] at h
    rw [exprBeq_eq_true_imp h.1, exprListBeq_eq_true_imp h.2]
  | [], _ :: _, h | _ :: _, [], h => by simp [exprListBeq] at h
termination_by a _ _ => sizeOf a

end

def optExprBeq : Option Expr → Option Expr → Bool
  | none, none => true
  | some a, some b => exprBeq a b
  | _, _ => false

theorem optExprBeq_eq_true_imp : ∀ {a b : Option Expr}, optExprBeq a b = true → a = b
  | none, none, _ => rfl
  | some a, some b, h => congrArg some (exprBeq_eq_true_imp h)
  | none, some _, h | some _, none, h => by simp [optExprBeq] at h

end Slinky.Builder

namespace Slinky.LoopNest

/-- Computable check for `LoopNest.TreeWellFormed`. -/
def treeWellFormedBool (nest : LoopNest) : Bool :=
  (nest.loops.zipIdx).all (fun (node, i) => decide (node.parent < i + 1) && !node.dims.isEmpty) &&
  nest.placements.all (fun p => decide (p.2 < nest.size)) &&
  nest.stores.all (fun s => decide (s.2 < nest.size))

theorem treeWellFormedBool_iff (nest : LoopNest) :
    nest.treeWellFormedBool = true ↔ nest.TreeWellFormed := by
  unfold treeWellFormedBool
  simp only [Bool.and_eq_true, List.all_eq_true, Bool.not_eq_true', decide_eq_true_eq]
  constructor
  · rintro ⟨⟨hLoops, hPlace⟩, hStore⟩
    refine ⟨?_, ?_, ?_, ?_⟩
    · intro i node hget
      have hi : i < nest.loops.length := (List.getElem?_eq_some_iff.mp hget).1
      have hmem : (node, i) ∈ nest.loops.zipIdx := by
        have hlen : i < (nest.loops.zipIdx).length := by simp [hi]
        have hgi : (nest.loops.zipIdx)[i] = (node, i) := by
          rw [List.getElem_zipIdx]
          simp only [Nat.zero_add, Prod.mk.injEq, and_true]
          exact Option.some.inj (by rw [← List.getElem?_eq_getElem hi, hget])
        rw [← hgi]; exact List.getElem_mem hlen
      exact (hLoops (node, i) hmem).1
    · intro node hmem
      obtain ⟨i, hi, hget⟩ := List.getElem_of_mem hmem
      have hlen : i < (nest.loops.zipIdx).length := by simp [hi]
      have hgi : (nest.loops.zipIdx)[i] = (node, i) := by
        rw [List.getElem_zipIdx]; simp [hget]
      have hne := (hLoops (node, i) (by rw [← hgi]; exact List.getElem_mem hlen)).2
      cases hd : node.dims with
      | nil => simp [hd] at hne
      | cons _ _ => simp
    · exact hPlace
    · exact hStore
  · intro hwf
    refine ⟨⟨?_, ?_⟩, hwf.stores_valid⟩
    · intro p hp
      rcases p with ⟨node, i⟩
      obtain ⟨k, hk, hget⟩ := List.getElem_of_mem hp
      have hk' : k < nest.loops.length := by simpa using hk
      rw [List.getElem_zipIdx] at hget
      simp only [Nat.zero_add, Prod.mk.injEq] at hget
      rcases hget with ⟨h1, h2⟩; subst h2
      have hget' : nest.loops[k]? = some node := by rw [List.getElem?_eq_getElem hk', h1]
      have hlt := hwf.parent_lt k node hget'
      have hne := hwf.dims_nonempty node (List.mem_of_getElem? hget')
      exact ⟨hlt, by cases hd : node.dims with | nil => exact absurd hd hne | cons _ _ => rfl⟩
    · exact hwf.placements_valid

theorem isAncestorFuel_imp_Ancestor (nest : LoopNest) :
    ∀ (fuel : Nat) (anc desc : LoopRef),
      nest.isAncestorFuel fuel anc desc = true → nest.Ancestor anc desc
  | 0, anc, desc, h => by
    simp only [isAncestorFuel, beq_iff_eq] at h
    subst h; exact Ancestor.refl _
  | fuel + 1, anc, desc, h => by
    simp only [isAncestorFuel] at h
    by_cases had : (anc == desc) = true
    · rw [beq_iff_eq.mp had]; exact Ancestor.refl _
    · simp only [had, Bool.false_eq_true, ↓reduceIte] at h
      by_cases hd0 : (desc == 0) = true
      · simp [hd0] at h
      · simp only [hd0, Bool.false_eq_true, ↓reduceIte] at h
        have hne : desc ≠ 0 := fun h0 => by simp [h0] at hd0
        exact Ancestor.step hne (isAncestorFuel_imp_Ancestor nest fuel anc (nest.parentOf desc) h)

theorem Ancestor_imp_isAncestorFuel {nest : LoopNest} (hwf : nest.TreeWellFormed) :
    ∀ {fuel : Nat} {anc desc : LoopRef},
      desc < nest.size → desc ≤ fuel → nest.Ancestor anc desc →
      nest.isAncestorFuel fuel anc desc = true
  | fuel, anc, desc, hsz, hle, hanc => by
    induction hanc generalizing fuel with
    | refl =>
      cases fuel <;> simp [isAncestorFuel]
    | @step b hb hp ih =>
      have hplt : nest.parentOf b < b := parentOf_lt hwf hb hsz
      cases fuel with
      | zero => exact absurd (Nat.le_zero.mp hle) hb
      | succ f =>
        simp only [isAncestorFuel]
        by_cases hab : (anc == b) = true
        · simp [hab]
        · have hb0 : (b == 0) = false := beq_false_of_ne hb
          simp only [hab, hb0, Bool.false_eq_true, ↓reduceIte]
          exact ih f (Nat.lt_trans hplt hsz) (Nat.le_of_lt_succ (Nat.lt_of_lt_of_le hplt hle))

theorem isAncestor_iff_Ancestor {nest : LoopNest} (hwf : nest.TreeWellFormed)
    {anc desc : LoopRef} (hsz : desc < nest.size) :
    nest.isAncestor anc desc = true ↔ nest.Ancestor anc desc := by
  constructor
  · exact isAncestorFuel_imp_Ancestor nest nest.size anc desc
  · intro h
    exact Ancestor_imp_isAncestorFuel hwf hsz (Nat.le_of_lt hsz) h

theorem Ancestor_le {nest : LoopNest} (hwf : nest.TreeWellFormed)
    {anc desc : LoopRef} (hsz : desc < nest.size) (hanc : nest.Ancestor anc desc) :
    anc ≤ desc := by
  induction hanc with
  | refl => exact Nat.le_refl _
  | @step b hb _ ih =>
    have hplt : nest.parentOf b < b := parentOf_lt hwf hb hsz
    exact Nat.le_trans (ih (Nat.lt_trans hplt hsz)) (Nat.le_of_lt hplt)

theorem Ancestor_lt_size {nest : LoopNest} (hwf : nest.TreeWellFormed)
    {anc desc : LoopRef} (hsz : desc < nest.size) (hanc : nest.Ancestor anc desc) :
    anc < nest.size :=
  Nat.lt_of_le_of_lt (Ancestor_le hwf hsz hanc) hsz

theorem Ancestor_antisymm {nest : LoopNest} (hwf : nest.TreeWellFormed)
    {a b : LoopRef} (ha : a < nest.size) (hb : b < nest.size)
    (hab : nest.Ancestor a b) (hba : nest.Ancestor b a) : a = b :=
  Nat.le_antisymm (Ancestor_le hwf hb hab) (Ancestor_le hwf ha hba)

theorem Ancestor_parentOf_of_ne {nest : LoopNest}
    {anc desc : LoopRef} (hne : anc ≠ desc) (hanc : nest.Ancestor anc desc) :
    desc ≠ 0 ∧ nest.Ancestor anc (nest.parentOf desc) := by
  cases hanc with
  | refl => exact absurd rfl hne
  | step hb hp => exact ⟨hb, hp⟩

/-- Climb from `desc` up toward `anc` to find the direct child `c` of `anc` enclosing `desc`
    (assuming `anc ≠ desc` and `Ancestor anc desc`). -/
def directChildOfFuel (nest : LoopNest) : Nat → LoopRef → LoopRef → Option LoopRef
  | 0, _, _ => none
  | fuel + 1, anc, cur =>
    if cur == 0 || cur == anc then none
    else if nest.parentOf cur == anc then some cur
    else directChildOfFuel nest fuel anc (nest.parentOf cur)

def directChildOf (nest : LoopNest) (anc desc : LoopRef) : Option LoopRef :=
  nest.directChildOfFuel nest.size anc desc

theorem directChildOfFuel_spec {nest : LoopNest} (hwf : nest.TreeWellFormed) :
    ∀ {fuel : Nat} {anc cur c : LoopRef},
      cur < nest.size →
      nest.directChildOfFuel fuel anc cur = some c →
      c ≠ 0 ∧ c < nest.size ∧ nest.parentOf c = anc ∧ nest.Ancestor c cur
  | 0, _, _, _, _, h => by simp [directChildOfFuel] at h
  | fuel + 1, anc, cur, c, hsz, h => by
    simp only [directChildOfFuel] at h
    by_cases hstop : (cur == 0 || cur == anc) = true
    · simp [hstop] at h
    · simp only [hstop, Bool.false_eq_true, ↓reduceIte] at h
      have hcur0 : cur ≠ 0 := fun h0 => by simp [h0] at hstop
      by_cases hp : (nest.parentOf cur == anc) = true
      · simp only [hp, ↓reduceIte, Option.some.injEq] at h
        subst h
        exact ⟨hcur0, hsz, beq_iff_eq.mp hp, Ancestor.refl _⟩
      · simp only [hp, Bool.false_eq_true, ↓reduceIte] at h
        have hplt : nest.parentOf cur < cur := parentOf_lt hwf hcur0 hsz
        obtain ⟨hc0, hcsz, hcp, hca⟩ :=
          directChildOfFuel_spec hwf (Nat.lt_trans hplt hsz) h
        exact ⟨hc0, hcsz, hcp, Ancestor.step hcur0 hca⟩

theorem directChildOfFuel_exists {nest : LoopNest} (hwf : nest.TreeWellFormed) :
    ∀ {fuel : Nat} {anc cur : LoopRef},
      cur < nest.size → cur ≤ fuel → anc ≠ cur → nest.Ancestor anc cur →
      ∃ c, nest.directChildOfFuel fuel anc cur = some c
  | 0, anc, cur, _, hle, hne, hanc => by
    have hc0 : cur = 0 := Nat.le_zero.mp hle
    subst hc0
    cases hanc with
    | refl => exact absurd rfl hne
    | step hb _ => exact absurd rfl hb
  | fuel + 1, anc, cur, hsz, hle, hne, hanc => by
    obtain ⟨hcur0, hancP⟩ := Ancestor_parentOf_of_ne hne hanc
    have hstop : (cur == 0 || cur == anc) = false := by
      simp [beq_false_of_ne hcur0, beq_false_of_ne hne.symm]
    simp only [directChildOfFuel, hstop, Bool.false_eq_true, ↓reduceIte]
    by_cases hp : (nest.parentOf cur == anc) = true
    · exact ⟨cur, by simp [hp]⟩
    · simp only [hp, Bool.false_eq_true, ↓reduceIte]
      have hplt : nest.parentOf cur < cur := parentOf_lt hwf hcur0 hsz
      have hneP : anc ≠ nest.parentOf cur := fun heq => by simp [heq] at hp
      exact directChildOfFuel_exists hwf (Nat.lt_trans hplt hsz) (Nat.le_of_lt_succ (Nat.lt_of_lt_of_le hplt hle)) hneP hancP

theorem directChildOf_spec {nest : LoopNest} (hwf : nest.TreeWellFormed)
    {anc desc c : LoopRef} (hsz : desc < nest.size)
    (h : nest.directChildOf anc desc = some c) :
    c ≠ 0 ∧ c < nest.size ∧ nest.parentOf c = anc ∧ nest.Ancestor c desc :=
  directChildOfFuel_spec hwf hsz h

theorem directChildOf_exists {nest : LoopNest} (hwf : nest.TreeWellFormed)
    {anc desc : LoopRef} (hsz : desc < nest.size) (hne : anc ≠ desc)
    (hanc : nest.Ancestor anc desc) :
    ∃ c, nest.directChildOf anc desc = some c ∧
      c ≠ 0 ∧ c < nest.size ∧ nest.parentOf c = anc ∧ nest.Ancestor c desc := by
  obtain ⟨c, hc⟩ := directChildOfFuel_exists hwf hsz (Nat.le_of_lt hsz) hne hanc
  exact ⟨c, hc, directChildOf_spec hwf hsz hc⟩

theorem directChildOf_unique {nest : LoopNest} (hwf : nest.TreeWellFormed)
    {anc desc c₁ c₂ : LoopRef} (hsz : desc < nest.size)
    (hc1_0 : c₁ ≠ 0) (hc1_p : nest.parentOf c₁ = anc) (hc1_a : nest.Ancestor c₁ desc)
    (hc2_0 : c₂ ≠ 0) (hc2_p : nest.parentOf c₂ = anc) (hc2_a : nest.Ancestor c₂ desc) :
    c₁ = c₂ := by
  induction desc using Nat.strong_induction_on with
  | ind d ih =>
    by_cases hd1 : c₁ = d
    · subst hd1
      by_cases hd2 : c₂ = c₁
      · exact hd2.symm
      · obtain ⟨_, h2p⟩ := Ancestor_parentOf_of_ne hd2 hc2_a
        rw [hc1_p, ← hc2_p] at h2p
        have hplt : nest.parentOf c₂ < c₂ := parentOf_lt hwf hc2_0 (Ancestor_lt_size hwf hsz hc2_a)
        have hle := Ancestor_le hwf (Nat.lt_trans hplt (Ancestor_lt_size hwf hsz hc2_a)) h2p
        exact absurd hplt (Nat.not_lt.mpr hle)
    · by_cases hd2 : c₂ = d
      · subst hd2
        obtain ⟨_, h1p⟩ := Ancestor_parentOf_of_ne hd1 hc1_a
        rw [hc2_p, ← hc1_p] at h1p
        have hplt : nest.parentOf c₁ < c₁ := parentOf_lt hwf hc1_0 (Ancestor_lt_size hwf hsz hc1_a)
        have hle := Ancestor_le hwf (Nat.lt_trans hplt (Ancestor_lt_size hwf hsz hc1_a)) h1p
        exact absurd hplt (Nat.not_lt.mpr hle)
      · obtain ⟨hd0, h1p⟩ := Ancestor_parentOf_of_ne hd1 hc1_a
        obtain ⟨_, h2p⟩ := Ancestor_parentOf_of_ne hd2 hc2_a
        have hplt : nest.parentOf d < d := parentOf_lt hwf hd0 hsz
        exact ih (nest.parentOf d) hplt (Nat.lt_trans hplt hsz) h1p h2p

end Slinky.LoopNest

namespace Slinky.Builder

/-! ### Resolved Schedule Types -/

/-- A single executable unit inside a loop scope `r` (either a direct `Func` computed at `r`
    or a nested direct child loop `c` with `parentOf c = r`). -/
inductive ScopeItem where
  | directFunc (fid : FuncId)
  | childLoop  (ref : LoopRef)
  deriving DecidableEq, Repr, Inhabited

/-- Map a `Func` `(fid, compScope)` inside scope `r` to the `ScopeItem` at `r` containing it. -/
def scopeItemOf (nest : LoopNest) (r compScope : LoopRef) (fid : FuncId) : Option ScopeItem :=
  if compScope == r then some (.directFunc fid)
  else (nest.directChildOf r compScope).map ScopeItem.childLoop

/-- Complete resolved DAG + `LoopNest` schedule (Stage 1 output). -/
structure ResolvedSchedule where
  /-- Topological ordering of all `spec.funcs` IDs (consumers first, producers last). -/
  order       : List FuncId
  /-- Loop scope where each `Func` is executed (`compute_at`). -/
  computeAt   : FuncId → LoopRef
  /-- Scope immediately enclosing all loops tiling `f` (`parent(outermost_tiling)`, or
      `computeAt f` if untiled), matching `pipeline.cc:956`. -/
  defScope    : FuncId → LoopRef
  /-- Loop scope owning each buffer's allocation (`store_at`; `0` for external/constant buffers). -/
  storeAt     : Var → LoopRef
  /-- `(bufSym, unslicedBufDimIdx)` tiled by loop `r` (`[]` for `r = 0`). -/
  loopCrops   : LoopRef → List (Var × Nat)
  /-- `order` filtered to `Func`s executing at or inside `r`. -/
  loopFuncs   : LoopRef → List FuncId
  /-- Fresh induction variable allocated for each loop `r` (`⟨baseVarId + r - 1⟩` for `r ≥ 1`). -/
  loopVar     : LoopRef → Var
  /-- Direct child loops `c` of scope `r` (`parentOf c = r`). -/
  childLoops  : LoopRef → List LoopRef
  /-- Ordered executable items (direct `Func`s and direct child loops) inside scope `r`. -/
  scopeItems  : LoopRef → List ScopeItem
  /-- Global monotonic execution index for each `FuncId` in tree emission order. -/
  execIdx     : FuncId → Nat
  /-- First compiler-reserved `Var.id` (`specMaxVarId spec + 1`). -/
  baseVarId   : Nat
  /-- First `Var.id` available after loop induction variables (`specMaxVarId spec + spec.loops.size`). -/
  nextVarId   : Nat

/-! ### Stage 1 Computation: Topological Sort, Schedule Resolution & Scope Ordering -/

/-- Fuel-bounded DFS visiting `sym` and its transitive producer `Func`s, appending producers
    before consumers (`postOrder`) and rejecting cycles. -/
def dfsVisitBuf (spec : PipelineSpec) :
    Nat → Var → List FuncId → List FuncId → List FuncId →
    Except BuildError (List FuncId × List FuncId)
  | 0, _, _, _, _ => .error (.cyclicDependencies "topological sort fuel exhausted (possible cycle)")
  | fuel + 1, sym, visiting, visited, postOrder =>
    match spec.findProducer? sym with
    | none => .ok (visited, postOrder)
    | some f =>
      if f.id ∈ visiting then
        .error (.cyclicDependencies s!"cycle detected involving func {f.id.id}")
      else if f.id ∈ visited then
        .ok (visited, postOrder)
      else do
        let visiting' := f.id :: visiting
        let (visited', postOrder') ← f.inputs.foldlM (fun (vis, acc) inp =>
          dfsVisitBuf spec fuel inp.buffer visiting' vis acc) (visited, postOrder)
        .ok (f.id :: visited', f.id :: postOrder')

/-- Compute consumer-before-producer topological ordering of all `Func`s reachable from
    `spec.outputs`. Rejects cycles and unreachable dead `Func`s. -/
def topologicalSort (spec : PipelineSpec) : Except BuildError (List FuncId) := do
  let fuel := spec.funcs.length + 2
  let (_, revPostOrder) ← spec.outputs.foldlM (fun (vis, acc) outSym =>
    dfsVisitBuf spec fuel outSym [] vis acc) ([], [])
  -- `revPostOrder` has consumers prepended AFTER their producers, so it is ALREADY
  -- consumers-first, producers-last!
  if revPostOrder.length != spec.funcs.length then
    .error (.unsupportedFeature "pipeline contains unreachable func not contributing to any output")
  else
    .ok revPostOrder

/-- Lookup helper for association lists keyed by `FuncId`. -/
def assocLookupFunc {α : Type} (m : List (FuncId × α)) (fid : FuncId) (dflt : α) : α :=
  match m.find? (fun p => p.1 == fid) with
  | some (_, v) => v
  | none => dflt

/-- Lookup helper for association lists keyed by `Var`. -/
def assocLookupVar {α : Type} (m : List (Var × α)) (v : Var) (dflt : α) : α :=
  match m.find? (fun p => p.1 == v) with
  | some (_, val) => val
  | none => dflt

/-- Lookup helper for association lists keyed by `LoopRef`. -/
def assocLookupRef {α : Type} (m : List (LoopRef × α)) (r : LoopRef) (dflt : α) : α :=
  match m.find? (fun p => p.1 == r) with
  | some (_, val) => val
  | none => dflt

/-- Resolve all `(od.buf, od.dim)` entries of loop `r` to deduplicated `(bufSym, unslicedBufDimIdx)`. -/
def resolveLoopCropsForNode (spec : PipelineSpec) (node : LoopNode) :
    Except BuildError (List (Var × Nat)) := do
  let raw ← node.dims.mapM fun od => do
    let f ← match spec.findProducer? od.buf with
      | some f => .ok f
      | none => .error (.invalidSchedule s!"loop tiles buffer {od.buf.id} with no producer")
    let o ← match f.outputs.find? (fun o => o.buffer == od.buf) with
      | some o => .ok o
      | none => .error (.invalidSchedule "internal error: producer output mismatch")
    let dimIdx ← match idxOf? o.dims od.dim with
      | some d => .ok d
      | none => .error (.invalidSchedule s!"loop dim {od.dim.id} not in output dims of buffer {od.buf.id}")
    let slices := match f.inputs.head? with
      | some inp => inp.outputSlice
      | none => []
    .ok (od.buf, unslicedDim slices dimIdx)
  -- Deduplicate identical `(buf, dim)` pairs while preserving order.
  let dedup := raw.foldl (fun acc p => if p ∈ acc then acc else acc ++ [p]) []
  .ok dedup

/-- Kahn-style fuel-bounded topological sort of `ScopeItem`s inside scope `r`
    (producer item before consumer item), detecting sibling cycles. -/
def sortScopeItems (items : List ScopeItem) (edges : List (ScopeItem × ScopeItem)) :
    Except BuildError (List ScopeItem) :=
  let rec go : Nat → List ScopeItem → List ScopeItem → Except BuildError (List ScopeItem)
    | 0, [], acc => .ok acc
    | 0, _ :: _, _ => .error (.invalidSchedule "cyclic sibling dependencies inside loop scope")
    | fuel + 1, rem, acc =>
      if rem.isEmpty then .ok acc
      else
        let isReady (it : ScopeItem) : Bool :=
          !edges.any (fun (src, dst) => dst == it && src ∈ rem)
        match rem.find? isReady with
        | none => .error (.invalidSchedule "cyclic sibling dependencies inside loop scope")
        | some next => go fuel (rem.filter (· != next)) (acc ++ [next])
  go (items.length + 1) items []

/-- Compute ordered `ScopeItem`s for a single scope `r`. -/
def orderScopeItemsFor (spec : PipelineSpec)
    (order : List FuncId) (computeAtFn : FuncId → LoopRef)
    (childLoopsFn : LoopRef → List LoopRef) (r : LoopRef) :
    Except BuildError (List ScopeItem) := do
  let directItems : List ScopeItem :=
    (order.reverse.filter (fun fid => computeAtFn fid == r)).map ScopeItem.directFunc
  let childItems : List ScopeItem := (childLoopsFn r).map ScopeItem.childLoop
  let items := directItems ++ childItems
  let edges : List (ScopeItem × ScopeItem) :=
    spec.funcs.flatMap fun f₂ =>
      if !spec.loops.isAncestor r (computeAtFn f₂.id) then []
      else
        match scopeItemOf spec.loops r (computeAtFn f₂.id) f₂.id with
        | none => []
        | some dstItem =>
          f₂.inputs.filterMap fun inp =>
            match spec.findProducer? inp.buffer with
            | none => none
            | some f₁ =>
              if !spec.loops.isAncestor r (computeAtFn f₁.id) then none
              else
                match scopeItemOf spec.loops r (computeAtFn f₁.id) f₁.id with
                | none => none
                | some srcItem =>
                  if srcItem == dstItem then none else some (srcItem, dstItem)
  sortScopeItems items edges

/-- Stamp global monotonic `execIdx` values across the tree from `root = 0`. -/
def stampExecIndices (nest : LoopNest) (scopeItemsFn : LoopRef → List ScopeItem) :
    Nat → LoopRef → Nat → List (FuncId × Nat) → Nat × List (FuncId × Nat)
  | 0, _, cnt, acc => (cnt, acc)
  | fuel + 1, r, cnt, acc =>
    (scopeItemsFn r).foldl (fun (c, m) item =>
      match item with
      | .directFunc fid => (c + 1, (fid, c) :: m)
      | .childLoop child => stampExecIndices nest scopeItemsFn fuel child c m) (cnt, acc)

/-- Compute a candidate `ResolvedSchedule` mirroring `resolve_loop_nest` in `pipeline.cc`. -/
def resolveLoopNestRaw (spec : PipelineSpec) (order : List FuncId) :
    Except BuildError ResolvedSchedule := do
  let nest := spec.loops
  if !nest.treeWellFormedBool then
    .error (.invalidSchedule "LoopNest is not a well-formed tree")
  -- 1. Resolve loopCrops for each loop r ∈ [1 .. loops.length].
  let mut cropsAssoc : List (LoopRef × List (Var × Nat)) := []
  for (node, i) in nest.loops.zipIdx do
    let r : LoopRef := i + 1
    let cs ← resolveLoopCropsForNode spec node
    cropsAssoc := (r, cs) :: cropsAssoc
  let loopCropsFn (r : LoopRef) : List (Var × Nat) :=
    if r == 0 then [] else assocLookupRef cropsAssoc r []

  -- 2. Map each func to the list of loops tiling any of its outputs.
  let tilingLoopsOf (f : Func) : List LoopRef :=
    (List.range nest.loops.length).filterMap fun i =>
      let r : LoopRef := i + 1
      let cs := loopCropsFn r
      if f.outputs.any (fun o => cs.any (fun p => p.1 == o.buffer)) then some r else none

  -- 3. Walk `order` (consumers first, producers last) to compute `computeAt`, `defScope`, `storeAt`.
  let mut computeAtAssoc : List (FuncId × LoopRef) := []
  let mut defScopeAssoc : List (FuncId × LoopRef) := []
  let mut storeAtAssoc : List (Var × LoopRef) := []
  let mut consumerLca : List (Var × LoopRef) := []

  for fid in order do
    let f ← match spec.findFunc? fid with
      | some f => .ok f
      | none => .error (.invalidGraph s!"missing func {fid.id}")
    -- Explicit placement agreement across outputs of `f`.
    let mut explicitPlace : Option LoopRef := none
    for o in f.outputs do
      match nest.placedAt o.buffer with
      | none => pure ()
      | some p =>
        match explicitPlace with
        | none => explicitPlace := some p
        | some prev =>
          if prev != p then
            .error (.invalidSchedule "multi-output func has conflicting explicit placements")
    -- Innermost and outermost tiling loops for `f` (validating single chain).
    let tLoops := tilingLoopsOf f
    let (innerTiling, outerTiling) ← match tLoops with
      | [] => .ok (0, 0)
      | first :: rest =>
        rest.foldlM (fun (inn, out) l =>
          if nest.isAncestor inn l then .ok (l, out)
          else if nest.isAncestor l inn then
            .ok (inn, if nest.isAncestor l out then l else out)
          else
            .error (.invalidSchedule "loops tiling the same func do not lie on one ancestor chain"))
          (first, first)
    let isExt := spec.hasExternalOutput f
    let comp ← match explicitPlace with
      | some p =>
        if !nest.isAncestor innerTiling p then
          .error (.invalidSchedule "explicit place is not at or inside innermost tiling loop")
        else
          .ok p
      | none =>
        if innerTiling != 0 then .ok innerTiling
        else if !isExt then
          let consScopes := f.outputs.filterMap fun o =>
            (consumerLca.find? (fun p => p.1 == o.buffer)).map Prod.snd
          match consScopes with
          | [] => .ok 0
          | c0 :: cs => .ok (cs.foldl (fun acc c => nest.lca acc c) c0)
        else .ok 0
    let defS : LoopRef := if outerTiling == 0 then comp else nest.parentOf outerTiling
    computeAtAssoc := (fid, comp) :: computeAtAssoc
    defScopeAssoc := (fid, defS) :: defScopeAssoc
    -- Resolve `storeAt` for every internal output buffer of `f`.
    for o in f.outputs do
      if !spec.isExternalOutput o.buffer then
        let minStore := match consumerLca.find? (fun p => p.1 == o.buffer) with
          | some (_, cLca) => nest.lca defS cLca
          | none => defS
        let sAt ← match nest.storedAt o.buffer with
          | some expStore =>
            if !nest.isAncestor expStore minStore then
              .error (.invalidSchedule s!"explicit store for buffer {o.buffer.id} does not enclose producer and consumers")
            else .ok expStore
          | none => .ok minStore
        storeAtAssoc := (o.buffer, sAt) :: storeAtAssoc
    -- Record `f` as a consumer of each input buffer.
    for inp in f.inputs do
      match consumerLca.find? (fun p => p.1 == inp.buffer) with
      | none => consumerLca := (inp.buffer, comp) :: consumerLca
      | some (_, prev) =>
        let merged := nest.lca prev comp
        consumerLca := (inp.buffer, merged) :: consumerLca.filter (fun p => p.1 != inp.buffer)

  let computeAtFn (fid : FuncId) : LoopRef := assocLookupFunc computeAtAssoc fid 0
  let defScopeFn (fid : FuncId) : LoopRef := assocLookupFunc defScopeAssoc fid 0
  let storeAtFn (v : Var) : LoopRef := assocLookupVar storeAtAssoc v 0

  -- 4. Direct child loops & loopFuncs for every scope r ∈ [0 .. loops.length].
  let childLoopsFn (r : LoopRef) : List LoopRef :=
    (List.range nest.loops.length).filterMap fun i =>
      let c : LoopRef := i + 1
      if nest.parentOf c == r then some c else none
  let loopFuncsFn (r : LoopRef) : List FuncId :=
    order.filter (fun fid => nest.isAncestor r (computeAtFn fid))

  -- 5. Order scopeItems at every scope r ∈ [0 .. loops.length].
  let mut itemsAssoc : List (LoopRef × List ScopeItem) := []
  for r in List.range nest.size do
    let its ← orderScopeItemsFor spec order computeAtFn childLoopsFn r
    itemsAssoc := (r, its) :: itemsAssoc
  let scopeItemsFn (r : LoopRef) : List ScopeItem := assocLookupRef itemsAssoc r []

  -- 6. Stamp monotonic execution indices.
  let (_, execAssoc) := stampExecIndices nest scopeItemsFn (nest.size + 1) 0 0 []
  let execIdxFn (fid : FuncId) : Nat := assocLookupFunc execAssoc fid 0

  let maxId := specMaxVarId spec
  .ok {
    order := order
    computeAt := computeAtFn
    defScope := defScopeFn
    storeAt := storeAtFn
    loopCrops := loopCropsFn
    loopFuncs := loopFuncsFn
    loopVar := fun r => ⟨maxId + r⟩
    childLoops := childLoopsFn
    scopeItems := scopeItemsFn
    execIdx := execIdxFn
    baseVarId := maxId + 1
    nextVarId := maxId + nest.size
  }

/-! ### CompCert-Style Computable Validator & Reflection Theorem -/

/-- Whether a `FuncInput` has point bounds on every dimension (`min = some e ∧ max = some e`). -/
def isPointInterval (iv : IntervalExpr) : Bool :=
  match iv.min, iv.max with
  | some e₁, some e₂ => exprBeq e₁ e₂
  | _, _ => false

/-- Check whether `e` is a syntactic expression supported for copy source coordinates:
    pure integer arithmetic/select/abs/var/const (no `letE`, `call`, `constBuf`, or non-`abs`
    intrinsics), so evaluation is total whenever external vars are bound to integers. -/
def isCopyPointExpr : Expr → Bool
  | .var _ | .const _ => true
  | .bufField _ _ => true
  | .binOp _ a b => isCopyPointExpr a && isCopyPointExpr b
  | .not a => isCopyPointExpr a
  | .select c t f => isCopyPointExpr c && isCopyPointExpr t && isCopyPointExpr f
  | .intrinsic .abs [some a] => isCopyPointExpr a
  | _ => false

/-- Check whether `iv` is completely unconstrained (`IntervalExpr.all`). -/
def isUnconstrainedInterval (iv : IntervalExpr) : Bool :=
  iv.min.isNone && iv.max.isNone

/-- Extract a single-dimension `makeStack`-style slice `(dim, sliceExpr)` from `outputSlice`,
    if `outputSlice` has exactly one `some e` entry at index `d < rank`. -/
def extractSingleSlice (rank : Nat) (slices : List (Option Expr)) : Option (Nat × Expr) :=
  let found := (slices.zipIdx).filterMap fun (s?, d) => s?.map (d, ·)
  match found with
  | [(d, e)] => if d < rank then some (d, e) else none
  | _ => none

/-- Extract a single-dimension `makeConcat`-style crop `(dim, loExpr, hiExpr)` from `outputCrop`
    where all other dims are unconstrained (`all`), matching `Func.makeConcat` (and general
    1D-cropped concat). -/
def extractSingleCrop (rank : Nat) (crop : BoxExpr) : Option (Nat × Expr × Expr) :=
  let constrained := (crop.zipIdx).filter fun (iv, _) => !isUnconstrainedInterval iv
  match constrained with
  | [(iv, d)] =>
    if d < rank then
      match iv.min, iv.max with
      | some lo, some hi => some (d, lo, hi)
      | _, _ => none
    else none
  | _ => none

/-- Classify an unpadded `copy` `Func` whose destination is an **external output** so `Emit`
    can emit an exact (sound AND complete) coverage check when needed. -/
inductive ExtCopyCoverKind where
  /-- Single input with no `outputCrop`, `outputSlice`, or `inputCrop` (covered directly by input). -/
  | direct
  /-- `makeStack`-style multi-input slicing a single output dim `d` at `sliceExprs`. -/
  | stackDim (dim : Nat) (sliceExprs : List Expr)
  /-- `makeConcat`-style multi-input cropping a single output dim `d` to `[lo_i, hi_i]`, where
      every edge's `inputCrop` is implied by `outputCrop` and `bounds`. -/
  | concatDim (dim : Nat) (ranges : List (Expr × Expr))
  deriving Repr

/-- Check if an input edge's `inputCrop` is implied by its `outputCrop` on `dim` (`[lo, hi]`):
    either `inputCrop` is completely unconstrained (`all`), OR `inputCrop` only constrains `dim`
    to `[0, (hi' - lo) - 1]` matching `makeConcat` (`lo_crop = lo`, `hi_crop = sub hi' 1`,
    `inCrop[dim] = [0, sub (sub hi' lo) 1]`, `bounds[dim] = point (sub (var vd) lo)`). -/
def concatInputCropImplied (outDims : List Var) (vd : Var) (dim : Nat) (lo hi : Expr)
    (inp : FuncInput) : Bool :=
  if inp.inputCrop.all isUnconstrainedInterval then true
  else
    let inConstrained := (inp.inputCrop.zipIdx).filter fun (iv, _) => !isUnconstrainedInterval iv
    match inConstrained, hi, inp.bounds[dim]? with
    | [(icIv, dIn)], .binOp .sub hiEnd (.const 1), some bIv =>
      dIn == dim &&
      outDims.all (fun v => !exprMentionsVar v lo) &&
      optExprBeq icIv.min (some (.const 0)) &&
      optExprBeq icIv.max (some (.binOp .sub (.binOp .sub hiEnd lo) (.const 1))) &&
      optExprBeq bIv.min (some (.binOp .sub (.var vd) lo)) &&
      optExprBeq bIv.max (some (.binOp .sub (.var vd) lo))
    | _, _, _ => false

/-- Check if a copy edge's `inputCrop` is redundant because either `inputCrop` is unconstrained
    or it matches the `makeConcat` pattern where `outputCrop` + `bounds` already imply `inputCrop`. -/
def edgeInputCropImplied (o : FuncOutput) (rank : Nat) (inp : FuncInput) : Bool :=
  if inp.inputCrop.all isUnconstrainedInterval then true
  else
    match extractSingleCrop rank inp.outputCrop with
    | some (d, lo, hi) =>
      match o.dims[d]? with
      | some vd => inp.outputSlice.all Option.isNone && concatInputCropImplied o.dims vd d lo hi inp
      | none => false
    | none => false

/-- Attempt to classify an unpadded `copy` `Func` writing to an external output `o` (rank `rank`). -/
def classifyExtOutputCopy (o : FuncOutput) (rank : Nat) (inputs : List FuncInput) :
    Option ExtCopyCoverKind :=
  match inputs with
  | [] => none
  | [inp] =>
    if inp.outputCrop.all isUnconstrainedInterval &&
       inp.outputSlice.all Option.isNone &&
       inp.inputCrop.all isUnconstrainedInterval then
      some .direct
    else
      -- Still allow 1-input stack or concat!
      match extractSingleSlice rank inp.outputSlice with
      | some (d, e) =>
        if inp.outputCrop.all isUnconstrainedInterval && inp.inputCrop.all isUnconstrainedInterval then
          some (.stackDim d [e])
        else none
      | none =>
        match extractSingleCrop rank inp.outputCrop, o.dims[0]? with
        | some (d, lo, hi), _ =>
          match o.dims[d]? with
          | some vd =>
            if inp.outputSlice.all Option.isNone && concatInputCropImplied o.dims vd d lo hi inp then
              some (.concatDim d [(lo, hi)])
            else none
          | none => none
        | _, _ => none
  | inp0 :: _ =>
    -- Try stack pattern: every input slices the same dim `d` with no crops.
    match extractSingleSlice rank inp0.outputSlice with
    | some (d, _) =>
      let allStack := inputs.mapM fun inp =>
        if inp.outputCrop.all isUnconstrainedInterval && inp.inputCrop.all isUnconstrainedInterval then
          match extractSingleSlice rank inp.outputSlice with
          | some (d', e') => if d' == d then some e' else none
          | none => none
        else none
      allStack.map (ExtCopyCoverKind.stackDim d)
    | none =>
      -- Try concat pattern: every input crops the same dim `d` with no slices and implied `inputCrop`.
      match extractSingleCrop rank inp0.outputCrop with
      | some (d, _, _) =>
        match o.dims[d]? with
        | none => none
        | some vd =>
          let allConcat := inputs.mapM fun inp =>
            if inp.outputSlice.all Option.isNone then
              match extractSingleCrop rank inp.outputCrop with
              | some (d', lo', hi') =>
                if d' == d && concatInputCropImplied o.dims vd d lo' hi' inp then some (lo', hi') else none
              | none => none
            else none
          allConcat.map (ExtCopyCoverKind.concatDim d)
      | none => none

/-- Decidable check of ALL structural and scheduling invariants on `(spec, sched)`. -/
def resolvedValidBool (spec : PipelineSpec) (sched : ResolvedSchedule) : Bool :=
  let nest := spec.loops
  let maxId := specMaxVarId spec
  let letVars := spec.lets.map Prod.fst
  let bufSyms := spec.buffers.map (·.sym)
  let funcIds := spec.funcs.map (·.id)
  let allOutBufs := spec.funcs.flatMap (fun f => f.outputs.map (·.buffer))
  -- 1. Tree and fresh-variable range invariants.
  nest.treeWellFormedBool &&
  (sched.baseVarId == maxId + 1) &&
  (sched.nextVarId == maxId + nest.size) &&
  (List.range nest.size).all (fun r => sched.loopVar r == ⟨maxId + r⟩) &&
  -- 2. Distinctness and disjointness of symbols.
  listNodupBool (spec.args ++ spec.inputs ++ spec.outputs) &&
  listNodupBool bufSyms &&
  listNodupBool funcIds &&
  listNodupBool allOutBufs &&
  spec.inputs.all (fun v =>
    match spec.findBuffer? v with
    | some b => b.constant.isNone && !(v ∈ allOutBufs)
    | none => false) &&
  spec.outputs.all (fun v =>
    match spec.findBuffer? v with
    | some b => b.constant.isNone && (v ∈ allOutBufs)
    | none => false) &&
  spec.buffers.all (fun b =>
    !(b.sym ∈ spec.args) &&
    !(b.sym ∈ letVars) &&
    (b.constant.isSome → !(b.sym ∈ allOutBufs))) &&
  spec.lets.all (fun (_, e) => isPureExpr e) &&
  (spec.inputs ++ spec.outputs).all (fun v =>
    match spec.findBuffer? v with
    | some b =>
      isPureExpr b.elemSize &&
      b.dims.all (fun de =>
        (match de.bounds.min with | some e => isPureExpr e | none => true) &&
        (match de.bounds.max with | some e => isPureExpr e | none => true) &&
        (match de.stride with | some e => isPureExpr e | none => true) &&
        (match de.foldFactor with | some e => isPureExpr e | none => true))
    | none => false) &&
  -- 3. External outputs are sinks (no func consumes an external output in Layer 2).
  spec.funcs.all (fun f => f.inputs.all (fun inp => !(inp.buffer ∈ spec.outputs))) &&
  -- 4. Func structural invariants (outputs non-empty, declared buffers, dims valid, copy invariants).
  spec.funcs.all (fun f =>
    !f.outputs.isEmpty &&
    f.inputs.all (fun inp =>
      match spec.findBuffer? inp.buffer with
      | some b =>
        decide (inp.bounds.length ≤ b.dims.length) &&
        ((inp.buffer ∈ spec.inputs || b.constant.isSome) || (inp.bounds.length == b.dims.length)) &&
        (match b.constant with
          | some cb => (List.range b.dims.length).all fun d => decide (d < inp.bounds.length) || (cb.dim d).stride == 0
          | none => true) &&
        decide (inp.inputCrop.length ≤ b.dims.length) &&
        (inp.buffer ∈ spec.inputs || b.constant.isSome || inp.buffer ∈ allOutBufs)
      | none => false) &&
    f.outputs.all (fun o =>
      match spec.findBuffer? o.buffer with
      | some b =>
        listNodupBool o.dims &&
        o.dims.all (fun dv => !(dv ∈ spec.inputs) && !(dv ∈ spec.outputs) && !(dv ∈ bufSyms)) &&
        o.dims.length ≤ b.dims.length &&
        f.inputs.all (fun inp =>
          inp.outputCrop.length ≤ b.dims.length &&
          inp.outputSlice.length ≤ b.dims.length &&
          (List.range o.dims.length).all (fun d => decide (unslicedDim inp.outputSlice d < b.dims.length)))
      | none => false) &&
    f.outputs.all (fun o₁ => f.outputs.all (fun o₂ => o₂.dims.all (fun v => v ∈ o₁.dims))) &&
    (match f.kind with
      | .call _ _ _ =>
        f.inputs.all fun inp =>
          inp.inputCrop.all isUnconstrainedInterval &&
          inp.outputCrop.all isUnconstrainedInterval &&
          inp.outputSlice.all Option.isNone
      | .copy _ isPadded =>
        (f.outputs.length == 1) &&
        f.inputs.all (fun inp => inp.bounds.all isPointInterval) &&
        (match f.outputs with
          | [o] =>
            match spec.findBuffer? o.buffer with
            | some db =>
              f.inputs.all fun inp =>
                if inp.buffer ∈ spec.inputs then
                  edgeInputCropImplied o db.dims.length inp
                else
                  match spec.findBuffer? inp.buffer with
                  | some ib =>
                    match ib.constant with
                    | some cb =>
                      edgeInputCropImplied o db.dims.length inp ||
                      (inp.inputCrop.zipIdx).all (fun (iv, d) =>
                        isUnconstrainedInterval iv || (cb.dim d).stride != 0)
                    | none => true
                  | none => false
            | none => false
          | _ => false) &&
        (if isPadded then
          match f.inputs, f.outputs with
          | [srcInp, padInp], [o] =>
            srcInp.outputSlice.all Option.isNone &&
            srcInp.outputCrop.all isUnconstrainedInterval &&
            padInp.outputSlice.all Option.isNone &&
            padInp.outputCrop.all isUnconstrainedInterval &&
            padInp.inputCrop.all isUnconstrainedInterval &&
            (match spec.findBuffer? srcInp.buffer with
              | some sb => srcInp.bounds.length == sb.dims.length
              | none => false) &&
            (match spec.findBuffer? padInp.buffer, spec.findBuffer? o.buffer with
              | some pb, some db => decide (pb.dims.length ≤ db.dims.length)
              | _, _ => false)
          | _, _ => false
        else
          f.inputs.all (fun inp =>
            match spec.findBuffer? inp.buffer with
            | some sb => inp.bounds.length == sb.dims.length
            | none => false) &&
          match f.outputs with
          | [o] =>
            if o.buffer ∈ spec.outputs then
              match spec.findBuffer? o.buffer with
              | some db => (classifyExtOutputCopy o db.dims.length f.inputs).isSome
              | none => false
            else true
          | _ => false))) &&
  -- 5. Topological order is a permutation of `funcIds`, consumers strictly before producers.
  listNodupBool sched.order &&
  (sched.order.length == funcIds.length) &&
  funcIds.all (fun fid => fid ∈ sched.order) &&
  spec.funcs.all (fun f₂ =>
    f₂.inputs.all (fun inp =>
      match spec.findProducer? inp.buffer with
      | none => true
      | some f₁ =>
        match idxOf? sched.order f₂.id, idxOf? sched.order f₁.id with
        | some i₂, some i₁ => decide (i₂ < i₁)
        | _, _ => false)) &&
  -- 6. Scope bounds, computeAt / defScope / storeAt invariants.
  spec.funcs.all (fun f =>
    decide (sched.defScope f.id < nest.size) &&
    decide (sched.computeAt f.id < nest.size) &&
    nest.isAncestor (sched.defScope f.id) (sched.computeAt f.id)) &&
  spec.buffers.all (fun b =>
    if b.sym ∈ spec.inputs || b.sym ∈ spec.outputs || b.constant.isSome then
      sched.storeAt b.sym == 0
    else
      match spec.findProducer? b.sym with
      | none => sched.storeAt b.sym == 0
      | some f =>
        decide (sched.storeAt b.sym < nest.size) &&
        nest.isAncestor (sched.storeAt b.sym) (sched.defScope f.id) &&
        spec.funcs.all (fun g =>
          if g.inputs.any (fun inp => inp.buffer == b.sym) then
            nest.isAncestor (sched.storeAt b.sym) (sched.computeAt g.id)
          else true)) &&
  -- 7. LoopCrops invariants (for r = 1 .. loops.length): non-empty, <= 1 dim per buf,
  --    produced at/inside r, stored strictly outside r, and covering every escaping output!
  (sched.loopCrops 0).isEmpty &&
  (List.range nest.loops.length).all (fun i =>
    let r : LoopRef := i + 1
    let cs := sched.loopCrops r
    !cs.isEmpty &&
    listNodupBool (cs.map Prod.fst) &&
    cs.all (fun (buf, d) =>
      match spec.findProducer? buf, spec.findBuffer? buf with
      | some f, some b =>
        decide (d < b.dims.length) &&
        nest.isAncestor r (sched.computeAt f.id) &&
        nest.isAncestor (sched.storeAt buf) (nest.parentOf r) &&
        spec.funcs.all (fun g => !(g.inputs.any (fun inp => inp.buffer == buf) && nest.isAncestor r (sched.computeAt g.id)))
      | _, _ => false) &&
    -- Empty-loop coverage invariant: any buffer produced inside `r` and stored strictly outside `r`
    -- that is an external output OR consumed strictly outside `r` MUST be tiled by `r`.
    spec.funcs.all (fun f =>
      if !nest.isAncestor r (sched.computeAt f.id) then true
      else
        f.outputs.all (fun o =>
          let escapes :=
            o.buffer ∈ spec.outputs ||
            spec.funcs.any (fun g =>
              g.inputs.any (fun inp => inp.buffer == o.buffer) &&
              !nest.isAncestor r (sched.computeAt g.id))
          if escapes then
            nest.isAncestor (sched.storeAt o.buffer) (nest.parentOf r) &&
            cs.any (fun p => p.1 == o.buffer)
          else true))) &&
  -- 8. `loopFuncs`, `childLoops`, `scopeItems` completeness & sibling dependency order.
  (List.range nest.size).all (fun r =>
    let expectedLF := sched.order.filter (fun fid => nest.isAncestor r (sched.computeAt fid))
    let expectedCL := (List.range nest.loops.length).filterMap fun i =>
      let c := i + 1
      if nest.parentOf c == r then some c else none
    let items := sched.scopeItems r
    (sched.loopFuncs r == expectedLF) &&
    (sched.childLoops r == expectedCL) &&
    listNodupBool items &&
    spec.funcs.all (fun f =>
      (ScopeItem.directFunc f.id ∈ items) == (sched.computeAt f.id == r)) &&
    (List.range nest.loops.length).all (fun i =>
      let c := i + 1
      (ScopeItem.childLoop c ∈ items) == (nest.parentOf c == r)) &&
    items.all (fun it =>
      match it with
      | .directFunc fid => (fid ∈ funcIds) && (sched.computeAt fid == r)
      | .childLoop c => decide (1 ≤ c) && decide (c < nest.size) && (nest.parentOf c == r)) &&
    -- Sibling dependency ordering: producer item strictly precedes consumer item in `scopeItems r`.
    spec.funcs.all (fun f₂ =>
      if !nest.isAncestor r (sched.computeAt f₂.id) then true
      else
        f₂.inputs.all (fun inp =>
          match spec.findProducer? inp.buffer with
          | none => true
          | some f₁ =>
            if !nest.isAncestor r (sched.computeAt f₁.id) then true
            else
              match scopeItemOf nest r (sched.computeAt f₁.id) f₁.id,
                    scopeItemOf nest r (sched.computeAt f₂.id) f₂.id with
              | some it₁, some it₂ =>
                if it₁ == it₂ then true
                else
                  match idxOf? items it₁, idxOf? items it₂ with
                  | some idx₁, some idx₂ => decide (idx₁ < idx₂)
                  | _, _ => false
              | _, _ => false)))

/-- Validate a candidate `ResolvedSchedule`, returning `.ok ()` iff `resolvedValidBool` holds. -/
def validateResolved (spec : PipelineSpec) (sched : ResolvedSchedule) : Except BuildError Unit :=
  if resolvedValidBool spec sched then .ok ()
  else .error (.invalidSchedule "schedule validation failed (invalid graph, tiling, or scope constraints)")

/-- Full Stage 1 entry point: topologically sort, resolve `LoopNest`, and validate all invariants. -/
def resolveSchedule (spec : PipelineSpec) : Except BuildError ResolvedSchedule := do
  let order ← topologicalSort spec
  let sched ← resolveLoopNestRaw spec order
  validateResolved spec sched
  .ok sched

/-! ### Prop-Level Invariant Bundle & Reflection Proofs -/

/-- Complete structural and scheduling invariant bundle certified by `resolveSchedule`. -/
structure ResolvedValid (spec : PipelineSpec) (sched : ResolvedSchedule) : Prop where
  tree_wf : spec.loops.TreeWellFormed
  baseVarId_eq : sched.baseVarId = specMaxVarId spec + 1
  nextVarId_eq : sched.nextVarId = specMaxVarId spec + spec.loops.size
  loopVar_eq : ∀ r < spec.loops.size, sched.loopVar r = ⟨specMaxVarId spec + r⟩
  ext_nodup : (spec.args ++ spec.inputs ++ spec.outputs).Nodup
  buf_syms_nodup : (spec.buffers.map (·.sym)).Nodup
  func_ids_nodup : (spec.funcs.map (·.id)).Nodup
  all_out_bufs_nodup : (spec.funcs.flatMap (fun f => f.outputs.map (·.buffer))).Nodup
  inputs_valid : ∀ v ∈ spec.inputs, ∃ b, spec.findBuffer? v = some b ∧ b.constant.isNone = true ∧
    ∀ f ∈ spec.funcs, ∀ o ∈ f.outputs, o.buffer ≠ v
  outputs_valid : ∀ v ∈ spec.outputs, ∃ b, spec.findBuffer? v = some b ∧ b.constant.isNone = true ∧
    ∃ f ∈ spec.funcs, ∃ o ∈ f.outputs, o.buffer = v
  buffers_disjoint_args_lets : ∀ b ∈ spec.buffers,
    b.sym ∉ spec.args ∧ b.sym ∉ spec.lets.map Prod.fst ∧
    (b.constant.isSome = true → ∀ f ∈ spec.funcs, ∀ o ∈ f.outputs, o.buffer ≠ b.sym)
  lets_pure : ∀ p ∈ spec.lets, isPureExpr p.2 = true
  ext_buf_exprs_pure : ∀ v ∈ spec.inputs ++ spec.outputs, ∀ b, spec.findBuffer? v = some b →
    isPureExpr b.elemSize = true ∧
    ∀ de ∈ b.dims,
      (∀ e, de.bounds.min = some e → isPureExpr e = true) ∧
      (∀ e, de.bounds.max = some e → isPureExpr e = true) ∧
      (∀ e, de.stride = some e → isPureExpr e = true) ∧
      (∀ e, de.foldFactor = some e → isPureExpr e = true)
  outputs_sinks : ∀ f ∈ spec.funcs, ∀ inp ∈ f.inputs, inp.buffer ∉ spec.outputs
  funcs_outputs_nonempty : ∀ f ∈ spec.funcs, f.outputs ≠ []
  funcs_inputs_valid : ∀ f ∈ spec.funcs, ∀ inp ∈ f.inputs,
    ∃ b, spec.findBuffer? inp.buffer = some b ∧
      inp.bounds.length ≤ b.dims.length ∧
      (inp.buffer ∉ spec.inputs → b.constant.isNone = true → inp.bounds.length = b.dims.length) ∧
      (∀ cb, b.constant = some cb → ∀ d < b.dims.length, d < inp.bounds.length ∨ (cb.dim d).stride = 0) ∧
      inp.inputCrop.length ≤ b.dims.length ∧
      (inp.buffer ∈ spec.inputs ∨ b.constant.isSome = true ∨
        ∃ g ∈ spec.funcs, ∃ o ∈ g.outputs, o.buffer = inp.buffer)
  call_inputs_plain : ∀ f ∈ spec.funcs, ∀ opId scalars attrs, f.kind = .call opId scalars attrs →
    ∀ inp ∈ f.inputs,
      inp.inputCrop.all isUnconstrainedInterval = true ∧
      inp.outputCrop.all isUnconstrainedInterval = true ∧
      inp.outputSlice.all Option.isNone = true
  funcs_outputs_valid : ∀ f ∈ spec.funcs, ∀ o ∈ f.outputs,
    ∃ b, spec.findBuffer? o.buffer = some b ∧
      o.dims.Nodup ∧
      (∀ dv ∈ o.dims, dv ∉ spec.inputs ∧ dv ∉ spec.outputs ∧ dv ∉ spec.buffers.map (·.sym)) ∧
      o.dims.length ≤ b.dims.length ∧
      ∀ inp ∈ f.inputs,
        inp.outputCrop.length ≤ b.dims.length ∧
        inp.outputSlice.length ≤ b.dims.length ∧
        ∀ d < o.dims.length, unslicedDim inp.outputSlice d < b.dims.length
  funcs_dims_homog : ∀ f ∈ spec.funcs, ∀ o₁ ∈ f.outputs, ∀ o₂ ∈ f.outputs, ∀ v ∈ o₂.dims, v ∈ o₁.dims
  copy_struct : ∀ f ∈ spec.funcs, ∀ copyOp isPadded, f.kind = .copy copyOp isPadded →
    f.outputs.length = 1 ∧
    (∀ inp ∈ f.inputs, ∀ iv ∈ inp.bounds, ∃ e, iv.min = some e ∧ iv.max = some e) ∧
    (isPadded = true → ∃ srcInp padInp o pb db,
      f.inputs = [srcInp, padInp] ∧ f.outputs = [o] ∧
      srcInp.outputSlice.all Option.isNone = true ∧
      srcInp.outputCrop.all isUnconstrainedInterval = true ∧
      padInp.outputSlice.all Option.isNone = true ∧
      padInp.outputCrop.all isUnconstrainedInterval = true ∧
      padInp.inputCrop.all isUnconstrainedInterval = true ∧
      spec.findBuffer? padInp.buffer = some pb ∧
      spec.findBuffer? o.buffer = some db ∧
      pb.dims.length ≤ db.dims.length) ∧
    (isPadded = false → ∀ o db, f.outputs = [o] → o.buffer ∈ spec.outputs →
      spec.findBuffer? o.buffer = some db →
      (classifyExtOutputCopy o db.dims.length f.inputs).isSome = true)
  copy_inCrop_valid : ∀ f ∈ spec.funcs, ∀ copyOp isPadded, f.kind = .copy copyOp isPadded →
    ∀ o db, f.outputs = [o] → spec.findBuffer? o.buffer = some db →
      ∀ inp ∈ f.inputs,
        (inp.buffer ∈ spec.inputs → edgeInputCropImplied o db.dims.length inp = true) ∧
        (∀ ib cb, spec.findBuffer? inp.buffer = some ib → ib.constant = some cb →
          edgeInputCropImplied o db.dims.length inp = true ∨
          ∀ (d : Nat) (iv : IntervalExpr), inp.inputCrop[d]? = some iv →
            isUnconstrainedInterval iv = true ∨ (cb.dim d).stride ≠ 0)
  copy_srcBounds_len : ∀ f ∈ spec.funcs, ∀ copyOp isPadded, f.kind = .copy copyOp isPadded →
    (isPadded = true → ∀ srcInp padInp sb, f.inputs = [srcInp, padInp] →
      spec.findBuffer? srcInp.buffer = some sb → srcInp.bounds.length = sb.dims.length) ∧
    (isPadded = false → ∀ inp ∈ f.inputs, ∀ sb,
      spec.findBuffer? inp.buffer = some sb → inp.bounds.length = sb.dims.length)
  order_nodup : sched.order.Nodup
  order_len : sched.order.length = spec.funcs.length
  order_mem : ∀ f ∈ spec.funcs, f.id ∈ sched.order
  order_dep : ∀ f₁ ∈ spec.funcs, ∀ f₂ ∈ spec.funcs,
    (∃ inp ∈ f₂.inputs, spec.findProducer? inp.buffer = some f₁) →
    ∃ i₂ i₁ : Nat, idxOf? sched.order f₂.id = some i₂ ∧ idxOf? sched.order f₁.id = some i₁ ∧ i₂ < i₁
  func_scopes_valid : ∀ f ∈ spec.funcs,
    sched.defScope f.id < spec.loops.size ∧
    sched.computeAt f.id < spec.loops.size ∧
    spec.loops.Ancestor (sched.defScope f.id) (sched.computeAt f.id)
  storeAt_ext_zero : ∀ b ∈ spec.buffers,
    (b.sym ∈ spec.inputs ∨ b.sym ∈ spec.outputs ∨ b.constant.isSome = true) →
    sched.storeAt b.sym = 0
  storeAt_internal_valid : ∀ b ∈ spec.buffers,
    b.sym ∉ spec.inputs → b.sym ∉ spec.outputs → b.constant.isNone = true →
    ∀ f, spec.findProducer? b.sym = some f →
      sched.storeAt b.sym < spec.loops.size ∧
      spec.loops.Ancestor (sched.storeAt b.sym) (sched.defScope f.id) ∧
      ∀ g ∈ spec.funcs, (∃ inp ∈ g.inputs, inp.buffer = b.sym) →
        spec.loops.Ancestor (sched.storeAt b.sym) (sched.computeAt g.id)
  loopCrops_root : sched.loopCrops 0 = []
  loopCrops_valid : ∀ r, 1 ≤ r → r < spec.loops.size →
    sched.loopCrops r ≠ [] ∧
    ((sched.loopCrops r).map Prod.fst).Nodup ∧
    ∀ buf d, (buf, d) ∈ sched.loopCrops r →
      ∃ f b, spec.findProducer? buf = some f ∧ spec.findBuffer? buf = some b ∧
        d < b.dims.length ∧
        spec.loops.Ancestor r (sched.computeAt f.id) ∧
        spec.loops.Ancestor (sched.storeAt buf) (spec.loops.parentOf r) ∧
        ∀ g ∈ spec.funcs, (∃ inp ∈ g.inputs, inp.buffer = buf) →
          ¬ spec.loops.Ancestor r (sched.computeAt g.id)
  escaping_tiled : ∀ r, 1 ≤ r → r < spec.loops.size →
    ∀ f ∈ spec.funcs, spec.loops.Ancestor r (sched.computeAt f.id) →
      ∀ o ∈ f.outputs,
        (o.buffer ∈ spec.outputs ∨
          ∃ g ∈ spec.funcs, (∃ inp ∈ g.inputs, inp.buffer = o.buffer) ∧
            ¬ spec.loops.Ancestor r (sched.computeAt g.id)) →
        spec.loops.Ancestor (sched.storeAt o.buffer) (spec.loops.parentOf r) ∧
        ∃ d, (o.buffer, d) ∈ sched.loopCrops r
  loopFuncs_eq : ∀ r < spec.loops.size,
    sched.loopFuncs r = sched.order.filter (fun fid => spec.loops.isAncestor r (sched.computeAt fid))
  childLoops_eq : ∀ r < spec.loops.size,
    sched.childLoops r = (List.range spec.loops.loops.length).filterMap fun i =>
      let c := i + 1; if spec.loops.parentOf c == r then some c else none
  scopeItems_nodup : ∀ r < spec.loops.size, (sched.scopeItems r).Nodup
  scopeItems_directFunc_iff : ∀ r < spec.loops.size, ∀ f ∈ spec.funcs,
    (ScopeItem.directFunc f.id ∈ sched.scopeItems r ↔ sched.computeAt f.id = r)
  scopeItems_childLoop_iff : ∀ r < spec.loops.size, ∀ c, 1 ≤ c → c < spec.loops.size →
    (ScopeItem.childLoop c ∈ sched.scopeItems r ↔ spec.loops.parentOf c = r)
  scopeItems_sound : ∀ r < spec.loops.size, ∀ it ∈ sched.scopeItems r,
    match it with
    | .directFunc fid => (∃ f ∈ spec.funcs, f.id = fid) ∧ sched.computeAt fid = r
    | .childLoop c => 1 ≤ c ∧ c < spec.loops.size ∧ spec.loops.parentOf c = r
  scopeItems_dep : ∀ r < spec.loops.size, ∀ f₁ ∈ spec.funcs, ∀ f₂ ∈ spec.funcs,
    (∃ inp ∈ f₂.inputs, spec.findProducer? inp.buffer = some f₁) →
    spec.loops.Ancestor r (sched.computeAt f₁.id) →
    spec.loops.Ancestor r (sched.computeAt f₂.id) →
    ∀ it₁ it₂,
      scopeItemOf spec.loops r (sched.computeAt f₁.id) f₁.id = some it₁ →
      scopeItemOf spec.loops r (sched.computeAt f₂.id) f₂.id = some it₂ →
      it₁ ≠ it₂ →
      ∃ idx₁ idx₂, idxOf? (sched.scopeItems r) it₁ = some idx₁ ∧
        idxOf? (sched.scopeItems r) it₂ = some idx₂ ∧ idx₁ < idx₂

/-! ### Basic Derived Properties from `ResolvedValid` -/

theorem findBuffer?_eq_some_iff {spec : PipelineSpec} (hnd : (spec.buffers.map (·.sym)).Nodup)
    {v : Var} {b : BufferExpr} :
    spec.findBuffer? v = some b ↔ b ∈ spec.buffers ∧ b.sym = v := by
  unfold PipelineSpec.findBuffer?
  constructor
  · intro h
    have hmem := List.mem_of_find?_eq_some h
    have hp := List.find?_some h
    exact ⟨hmem, beq_iff_eq.mp hp⟩
  · rintro ⟨hmem, rfl⟩
    cases hf : spec.buffers.find? (fun x => x.sym == b.sym) with
    | none =>
      have := List.find?_eq_none.mp hf b hmem
      simp at this
    | some b' =>
      have hmem' := List.mem_of_find?_eq_some hf
      have hp' := List.find?_some hf
      have heq' : b'.sym = b.sym := beq_iff_eq.mp hp'
      have hbEq : b' = b := by
        obtain ⟨i, hi, hgi⟩ := List.getElem_of_mem hmem
        obtain ⟨j, hj, hgj⟩ := List.getElem_of_mem hmem'
        have hij : i = j := by
          by_contra hne
          have hm1 : (spec.buffers.map (·.sym))[i]'(by simp [hi]) = b.sym := by simp [hgi]
          have hm2 : (spec.buffers.map (·.sym))[j]'(by simp [hj]) = b'.sym := by simp [hgj]
          have hpair := List.pairwise_iff_getElem.mp hnd
          rcases Nat.lt_or_gt_of_ne hne with hlt | hgt
          · exact hpair i j (by simp [hi]) (by simp [hj]) hlt (by rw [hm1, hm2, heq'])
          · exact hpair j i (by simp [hj]) (by simp [hi]) hgt (by rw [hm1, hm2, heq'])
        subst hij; rw [← hgi, hgj]
      rw [hbEq]

theorem findFunc?_eq_some_iff {spec : PipelineSpec} (hnd : (spec.funcs.map (·.id)).Nodup)
    {fid : FuncId} {f : Func} :
    spec.findFunc? fid = some f ↔ f ∈ spec.funcs ∧ f.id = fid := by
  unfold PipelineSpec.findFunc?
  constructor
  · intro h
    have hp := List.find?_some h
    exact ⟨List.mem_of_find?_eq_some h, beq_iff_eq.mp hp⟩
  · rintro ⟨hmem, rfl⟩
    cases hf : spec.funcs.find? (fun x => x.id == f.id) with
    | none =>
      have := List.find?_eq_none.mp hf f hmem; simp at this
    | some f' =>
      have hmem' := List.mem_of_find?_eq_some hf
      have hp' := List.find?_some hf
      have heq' : f'.id = f.id := beq_iff_eq.mp hp'
      have hfEq : f' = f := by
        obtain ⟨i, hi, hgi⟩ := List.getElem_of_mem hmem
        obtain ⟨j, hj, hgj⟩ := List.getElem_of_mem hmem'
        have hij : i = j := by
          by_contra hne
          have hm1 : (spec.funcs.map (·.id))[i]'(by simp [hi]) = f.id := by simp [hgi]
          have hm2 : (spec.funcs.map (·.id))[j]'(by simp [hj]) = f'.id := by simp [hgj]
          have hpair := List.pairwise_iff_getElem.mp hnd
          rcases Nat.lt_or_gt_of_ne hne with hlt | hgt
          · exact hpair i j (by simp [hi]) (by simp [hj]) hlt (by rw [hm1, hm2, heq'])
          · exact hpair j i (by simp [hj]) (by simp [hi]) hgt (by rw [hm1, hm2, heq'])
        subst hij; rw [← hgi, hgj]
      rw [hfEq]

theorem findProducer?_eq_some_of_mem {spec : PipelineSpec}
    (hOutNodup : (spec.funcs.flatMap (fun f => f.outputs.map (·.buffer))).Nodup)
    {f : Func} (hf : f ∈ spec.funcs) {o : FuncOutput} (ho : o ∈ f.outputs) :
    spec.findProducer? o.buffer = some f := by
  unfold PipelineSpec.findProducer?
  cases h : spec.funcs.find? (fun g => g.outputs.any (fun o' => o'.buffer == o.buffer)) with
  | none =>
    have := List.find?_eq_none.mp h f hf
    have htrue : f.outputs.any (fun o' => o'.buffer == o.buffer) = true :=
      List.any_eq_true.mpr ⟨o, ho, by simp⟩
    simp [htrue] at this
  | some g =>
    have hg := List.mem_of_find?_eq_some h
    have hpred := List.find?_some h
    obtain ⟨o', ho', hbufEq⟩ := List.any_eq_true.mp hpred
    have hbufEq' : o'.buffer = o.buffer := beq_iff_eq.mp hbufEq
    have hfg : g = f := by
      obtain ⟨i, hi, hgi⟩ := List.getElem_of_mem hf
      obtain ⟨j, hj, hgj⟩ := List.getElem_of_mem hg
      have hij : i = j := by
        by_contra hne
        -- Split `spec.funcs` around `i` and `j` to contradict `hOutNodup`.
        have hdisj : ∀ (l : List Func) (a b : Func) (p q : Nat),
            (l.flatMap (fun x => x.outputs.map (·.buffer))).Nodup →
            (hp : p < l.length) → (hq : q < l.length) → p < q →
            l[p] = a → l[q] = b →
            ∀ v, v ∈ a.outputs.map (·.buffer) → v ∉ b.outputs.map (·.buffer) := by
          intro l
          induction l with
          | nil => intro _ _ _ _ _ hp; simp at hp
          | cons hd rest ih =>
            intro a b p q hnd hp hq hlt hgp hgq v hva hvb
            simp only [List.flatMap_cons, List.nodup_append] at hnd
            cases p with
            | zero =>
              cases q with
              | zero => omega
              | succ q' =>
                simp only [List.getElem_cons_zero] at hgp; subst hgp
                simp only [List.getElem_cons_succ] at hgq
                have hvR : v ∈ rest.flatMap (fun x => x.outputs.map (·.buffer)) :=
                  List.mem_flatMap.mpr ⟨b, by rw [← hgq]; exact List.getElem_mem (by simpa using hq), hvb⟩
                exact hnd.2.2 v hva v hvR rfl
            | succ p' =>
              cases q with
              | zero => omega
              | succ q' =>
                simp only [List.getElem_cons_succ] at hgp hgq
                exact ih a b p' q' hnd.2.1 (by simpa using hp) (by simpa using hq) (by omega) hgp hgq v hva hvb
        have hv1 : o.buffer ∈ f.outputs.map (·.buffer) := List.mem_map.mpr ⟨o, ho, rfl⟩
        have hv2 : o.buffer ∈ g.outputs.map (·.buffer) := List.mem_map.mpr ⟨o', ho', hbufEq'⟩
        rcases Nat.lt_or_gt_of_ne hne with hlt | hgt
        · exact hdisj spec.funcs f g i j hOutNodup hi hj hlt hgi hgj o.buffer hv1 hv2
        · exact hdisj spec.funcs g f j i hOutNodup hj hi hgt hgj hgi o.buffer hv2 hv1
      subst hij; rw [← hgi, hgj]
    rw [hfg]

theorem findProducer?_some_iff {spec : PipelineSpec}
    (hOutNodup : (spec.funcs.flatMap (fun f => f.outputs.map (·.buffer))).Nodup)
    {v : Var} {f : Func} :
    spec.findProducer? v = some f ↔ f ∈ spec.funcs ∧ ∃ o ∈ f.outputs, o.buffer = v := by
  constructor
  · intro h
    have hf := List.mem_of_find?_eq_some h
    have hpred := List.find?_some h
    obtain ⟨o, ho, heq⟩ := List.any_eq_true.mp hpred
    exact ⟨hf, o, ho, beq_iff_eq.mp heq⟩
  · rintro ⟨hf, o, ho, rfl⟩
    exact findProducer?_eq_some_of_mem hOutNodup hf ho

theorem resolvedValidBool_imp_valid {spec : PipelineSpec} {sched : ResolvedSchedule}
    (h : resolvedValidBool spec sched = true) :
    ResolvedValid spec sched := by
  unfold resolvedValidBool at h
  simp only [Bool.and_eq_true] at h
  rcases h with
    ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨hTreeB, hBaseB⟩, hNextB⟩, hLoopVarB⟩, hExtNd⟩, hBufNd⟩, hFuncNd⟩,
      hOutNd⟩, hInVal⟩, hOutVal⟩, hBufDisj⟩, hLetsP⟩, hExtPure⟩, hOutSink⟩, hFuncsVal⟩, hOrdNd⟩, hOrdLen⟩,
      hOrdMem⟩, hOrdDep⟩, hFScopes⟩, hStoreB⟩, hCrops0⟩, hCropsR⟩, hScopesR⟩
  have hTree : spec.loops.TreeWellFormed := (LoopNest.treeWellFormedBool_iff spec.loops).mp hTreeB
  have hBaseEq : sched.baseVarId = specMaxVarId spec + 1 := beq_iff_eq.mp hBaseB
  have hNextEq : sched.nextVarId = specMaxVarId spec + spec.loops.size := beq_iff_eq.mp hNextB
  have hBufNodup : (spec.buffers.map (·.sym)).Nodup := (listNodupBool_iff _).mp hBufNd
  have hFuncNodup : (spec.funcs.map (·.id)).Nodup := (listNodupBool_iff _).mp hFuncNd
  have hOutNodup : (spec.funcs.flatMap (fun f => f.outputs.map (·.buffer))).Nodup := (listNodupBool_iff _).mp hOutNd
  have hMemAllOut : ∀ v, v ∈ spec.funcs.flatMap (fun f => f.outputs.map (·.buffer)) ↔
      ∃ f ∈ spec.funcs, ∃ o ∈ f.outputs, o.buffer = v := by
    intro v
    simp [List.mem_flatMap, List.mem_map]
  have hFScopes' : ∀ f ∈ spec.funcs,
      sched.defScope f.id < spec.loops.size ∧
      sched.computeAt f.id < spec.loops.size ∧
      spec.loops.Ancestor (sched.defScope f.id) (sched.computeAt f.id) := by
    intro f hf
    have h1 := List.all_eq_true.mp hFScopes f hf
    simp only [Bool.and_eq_true, decide_eq_true_eq] at h1
    exact ⟨h1.1.1, h1.1.2, (LoopNest.isAncestor_iff_Ancestor hTree h1.1.2).mp h1.2⟩
  refine {
    tree_wf := hTree
    baseVarId_eq := hBaseEq
    nextVarId_eq := hNextEq
    loopVar_eq := fun r hr => by
      have h1 := List.all_eq_true.mp hLoopVarB r (List.mem_range.mpr hr)
      exact beq_iff_eq.mp h1
    ext_nodup := (listNodupBool_iff _).mp hExtNd
    buf_syms_nodup := hBufNodup
    func_ids_nodup := hFuncNodup
    all_out_bufs_nodup := hOutNodup
    inputs_valid := fun v hv => by
      have h1 := List.all_eq_true.mp hInVal v hv
      cases hfb : spec.findBuffer? v with
      | none => simp [hfb] at h1
      | some b =>
        simp only [hfb, Bool.and_eq_true, Bool.not_eq_true', decide_eq_false_iff_not] at h1
        refine ⟨b, rfl, h1.1, fun f hf o ho heq => h1.2 ((hMemAllOut v).mpr ⟨f, hf, o, ho, heq⟩)⟩
    outputs_valid := fun v hv => by
      have h1 := List.all_eq_true.mp hOutVal v hv
      cases hfb : spec.findBuffer? v with
      | none => simp [hfb] at h1
      | some b =>
        simp only [hfb, Bool.and_eq_true, decide_eq_true_eq] at h1
        exact ⟨b, rfl, h1.1, (hMemAllOut v).mp h1.2⟩
    buffers_disjoint_args_lets := fun b hb => by
      have h1 := List.all_eq_true.mp hBufDisj b hb
      simp only [Bool.and_eq_true, Bool.not_eq_true', decide_eq_false_iff_not, decide_eq_true_eq] at h1
      refine ⟨h1.1.1, h1.1.2, fun hc f hf o ho heq => ?_⟩
      exact h1.2 hc ((hMemAllOut b.sym).mpr ⟨f, hf, o, ho, heq⟩)
    lets_pure := fun p hp => List.all_eq_true.mp hLetsP p hp
    ext_buf_exprs_pure := fun v hv b hfb => by
      have h1 := List.all_eq_true.mp hExtPure v hv
      simp only [hfb, Bool.and_eq_true] at h1
      refine ⟨h1.1, fun de hde => ?_⟩
      have h2 := List.all_eq_true.mp h1.2 de hde
      simp only [Bool.and_eq_true] at h2
      refine ⟨fun e he => by rw [he] at h2; exact h2.1.1.1,
              fun e he => by rw [he] at h2; exact h2.1.1.2,
              fun e he => by rw [he] at h2; exact h2.1.2,
              fun e he => by rw [he] at h2; exact h2.2⟩
    outputs_sinks := fun f hf inp hinp => by
      have h1 := List.all_eq_true.mp (List.all_eq_true.mp hOutSink f hf) inp hinp
      simpa using h1
    funcs_outputs_nonempty := fun f hf => by
      have h1 := List.all_eq_true.mp hFuncsVal f hf
      simp only [Bool.and_eq_true, Bool.not_eq_true'] at h1
      cases ho : f.outputs with
      | nil => simp [ho] at h1
      | cons _ _ => simp
    funcs_inputs_valid := fun f hf inp hinp => by
      have h1 := List.all_eq_true.mp hFuncsVal f hf
      simp only [Bool.and_eq_true] at h1
      have h2 := List.all_eq_true.mp h1.1.1.1.2 inp hinp
      cases hfb : spec.findBuffer? inp.buffer with
      | none => simp [hfb] at h2
      | some b =>
        simp only [hfb, Bool.and_eq_true, Bool.or_eq_true, decide_eq_true_eq, beq_iff_eq] at h2
        refine ⟨b, rfl, h2.1.1.1.1, fun hNotIn hCNone => ?_, fun cb hcb d hd => ?_, h2.1.2, ?_⟩
        · rcases h2.1.1.1.2 with (hIn | hC) | hEq
          · exact absurd hIn hNotIn
          · cases hc : b.constant <;> simp_all
          · exact hEq
        · have hConst := h2.1.1.2
          rw [hcb] at hConst
          have hD := List.all_eq_true.mp hConst d (List.mem_range.mpr hd)
          simp only [Bool.or_eq_true, decide_eq_true_eq, beq_iff_eq] at hD
          exact hD
        · rcases h2.2 with (hIn | hC) | hOut
          · exact Or.inl hIn
          · exact Or.inr (Or.inl hC)
          · exact Or.inr (Or.inr ((hMemAllOut inp.buffer).mp hOut))
    call_inputs_plain := fun f hf opId scalars attrs hkind inp hinp => by
      have h1 := List.all_eq_true.mp hFuncsVal f hf
      simp only [Bool.and_eq_true] at h1
      have hc := h1.2
      rw [hkind] at hc
      have h2 := List.all_eq_true.mp hc inp hinp
      simp only [Bool.and_eq_true] at h2
      exact ⟨h2.1.1, h2.1.2, h2.2⟩
    funcs_outputs_valid := fun f hf o ho => by
      have h1 := List.all_eq_true.mp hFuncsVal f hf
      simp only [Bool.and_eq_true] at h1
      have h2 := List.all_eq_true.mp h1.1.1.2 o ho
      cases hfb : spec.findBuffer? o.buffer with
      | none => simp [hfb] at h2
      | some b =>
        simp only [hfb, Bool.and_eq_true, decide_eq_true_eq] at h2
        refine ⟨b, rfl, (listNodupBool_iff _).mp h2.1.1.1, ?_, h2.1.2, ?_⟩
        · intro dv hdv
          have h3 := List.all_eq_true.mp h2.1.1.2 dv hdv
          simp only [Bool.and_eq_true, Bool.not_eq_true', decide_eq_false_iff_not] at h3
          exact ⟨h3.1.1, h3.1.2, h3.2⟩
        · intro inp hinp
          have h3 := List.all_eq_true.mp h2.2 inp hinp
          simp only [Bool.and_eq_true, decide_eq_true_eq] at h3
          exact ⟨h3.1.1, h3.1.2, fun d hd => by
            have h4 := List.all_eq_true.mp h3.2 d (List.mem_range.mpr hd)
            simpa using h4⟩
    funcs_dims_homog := fun f hf o₁ ho₁ o₂ ho₂ v hv => by
      have h1 := List.all_eq_true.mp hFuncsVal f hf
      simp only [Bool.and_eq_true] at h1
      have h2 := List.all_eq_true.mp h1.1.2 o₁ ho₁
      have h3 := List.all_eq_true.mp h2 o₂ ho₂
      have h4 := List.all_eq_true.mp h3 v hv
      simpa using h4
    copy_struct := fun f hf copyOp isPadded hkind => by
      have h1 := List.all_eq_true.mp hFuncsVal f hf
      simp only [Bool.and_eq_true] at h1
      have hc := h1.2
      rw [hkind] at hc
      simp only [Bool.and_eq_true, beq_iff_eq] at hc
      refine ⟨hc.1.1.1, ?_, ?_, ?_⟩
      · intro inp hinp iv hiv
        have hp := List.all_eq_true.mp (List.all_eq_true.mp hc.1.1.2 inp hinp) iv hiv
        unfold isPointInterval at hp
        cases hm : iv.min with
        | none => simp [hm] at hp
        | some e₁ =>
          cases hM : iv.max with
          | none => simp [hm, hM] at hp
          | some e₂ =>
            simp only [hm, hM] at hp
            have heq := exprBeq_eq_true_imp hp; subst heq
            exact ⟨e₁, rfl, rfl⟩
      · intro hPad
        have hc2 := hc.2; simp only [hPad, ↓reduceIte] at hc2
        cases hinps : f.inputs with
        | nil => simp [hinps] at hc2
        | cons srcInp rest1 =>
          cases rest1 with
          | nil => simp [hinps] at hc2
          | cons padInp rest2 =>
            cases rest2 with
            | cons _ _ => simp [hinps] at hc2
            | nil =>
              cases houts : f.outputs with
              | nil => simp [hinps, houts] at hc2
              | cons o restO =>
                cases restO with
                | cons _ _ => simp [hinps, houts] at hc2
                | nil =>
                  simp only [hinps, houts, Bool.and_eq_true] at hc2
                  cases hsb : spec.findBuffer? srcInp.buffer with
                  | none => simp [hsb] at hc2
                  | some sb =>
                    cases hpb : spec.findBuffer? padInp.buffer with
                    | none => simp [hsb, hpb] at hc2
                    | some pb =>
                      cases hdb : spec.findBuffer? o.buffer with
                      | none => simp [hsb, hpb, hdb] at hc2
                      | some db =>
                        simp only [hsb, hpb, hdb, decide_eq_true_eq] at hc2
                        exact ⟨srcInp, padInp, o, pb, db, rfl, rfl,
                          hc2.1.1.1.1.1.1, hc2.1.1.1.1.1.2, hc2.1.1.1.1.2, hc2.1.1.1.2, hc2.1.1.2, hpb, hdb, hc2.2⟩
      · intro hUnpad o db houts hExt hdb
        have hc2 := hc.2
        simp only [hUnpad, Bool.false_eq_true, ↓reduceIte, Bool.and_eq_true, houts, hExt, hdb] at hc2
        exact hc2.2
    copy_inCrop_valid := fun f hf copyOp isPadded hkind o db houts hdb inp hinp => by
      have h1 := List.all_eq_true.mp hFuncsVal f hf
      simp only [Bool.and_eq_true] at h1
      have hc := h1.2
      rw [hkind] at hc
      simp only [Bool.and_eq_true] at hc
      have hic := hc.1.2
      simp only [houts, hdb] at hic
      have hEdge := List.all_eq_true.mp hic inp hinp
      constructor
      · intro hIn
        simpa [hIn] using hEdge
      · intro ib cb hfb hcb
        by_cases hIn : inp.buffer ∈ spec.inputs
        · exact Or.inl (by simpa [hIn] using hEdge)
        · simp only [hIn, ↓reduceIte, hfb, hcb, Bool.or_eq_true] at hEdge
          rcases hEdge with hImp | hDims
          · exact Or.inl hImp
          · refine Or.inr fun d iv hd => ?_
            have hlt : d < inp.inputCrop.length := (List.getElem?_eq_some_iff.mp hd).1
            have hmem : (iv, d) ∈ inp.inputCrop.zipIdx := by
              rw [List.mem_iff_getElem]
              refine ⟨d, by simp [hlt], ?_⟩
              rw [List.getElem_zipIdx]
              have hEq : inp.inputCrop[d] = iv := Option.some.inj (by rw [← List.getElem?_eq_getElem hlt, hd])
              simp [hEq]
            have hD := List.all_eq_true.mp hDims (iv, d) hmem
            simp only [Bool.or_eq_true, bne_iff_ne, ne_eq] at hD
            exact hD
    copy_srcBounds_len := fun f hf copyOp isPadded hkind => by
      have h1 := List.all_eq_true.mp hFuncsVal f hf
      simp only [Bool.and_eq_true] at h1
      have hc := h1.2
      rw [hkind] at hc
      simp only [Bool.and_eq_true] at hc
      constructor
      · intro hPad srcInp padInp sb hinps hsb
        have hc2 := hc.2
        simp only [hPad, ↓reduceIte, hinps] at hc2
        cases houts : f.outputs with
        | nil => simp [houts] at hc2
        | cons o restO =>
          cases restO with
          | cons _ _ => simp [houts] at hc2
          | nil =>
            simp only [houts, hsb, Bool.and_eq_true, beq_iff_eq] at hc2
            exact hc2.1.2
      · intro hUnpad inp hinp sb hsb
        have hc2 := hc.2
        simp only [hUnpad, Bool.false_eq_true, ↓reduceIte, Bool.and_eq_true] at hc2
        have hI := List.all_eq_true.mp hc2.1 inp hinp
        simp only [hsb, beq_iff_eq] at hI
        exact hI
    order_nodup := (listNodupBool_iff _).mp hOrdNd
    order_len := by simpa [beq_iff_eq] using hOrdLen
    order_mem := fun f hf => by
      have h1 := List.all_eq_true.mp hOrdMem f.id (List.mem_map.mpr ⟨f, hf, rfl⟩)
      simpa using h1
    order_dep := fun f₁ _ f₂ hf₂ ⟨inp, hinp, hprod⟩ => by
      have h1 := List.all_eq_true.mp (List.all_eq_true.mp hOrdDep f₂ hf₂) inp hinp
      rw [hprod] at h1
      cases hi₂ : idxOf? sched.order f₂.id with
      | none => simp [hi₂] at h1
      | some i₂ =>
        cases hi₁ : idxOf? sched.order f₁.id with
        | none => simp [hi₂, hi₁] at h1
        | some i₁ =>
          simp only [hi₂, hi₁, decide_eq_true_eq] at h1
          exact ⟨i₂, i₁, rfl, rfl, h1⟩
    func_scopes_valid := hFScopes'
    storeAt_ext_zero := fun b hb hExt => by
      have h1 := List.all_eq_true.mp hStoreB b hb
      have hcond : (b.sym ∈ spec.inputs || b.sym ∈ spec.outputs || b.constant.isSome) = true := by
        simp only [Bool.or_eq_true, decide_eq_true_eq]
        rcases hExt with h1' | h2' | h3'
        · exact Or.inl (Or.inl h1')
        · exact Or.inl (Or.inr h2')
        · exact Or.inr h3'
      simp only [hcond, ↓reduceIte, beq_iff_eq] at h1
      exact h1
    storeAt_internal_valid := fun b hb hNotIn hNotOut hNotC f hprod => by
      have h1 := List.all_eq_true.mp hStoreB b hb
      have hcond : (b.sym ∈ spec.inputs || b.sym ∈ spec.outputs || b.constant.isSome) = false := by
        cases hC : b.constant <;> simp_all
      simp only [hcond, Bool.false_eq_true, ↓reduceIte, hprod, Bool.and_eq_true, decide_eq_true_eq] at h1
      have hfMem : f ∈ spec.funcs := List.mem_of_find?_eq_some hprod
      have hFsc := hFScopes' f hfMem
      refine ⟨h1.1.1, (LoopNest.isAncestor_iff_Ancestor hTree hFsc.1).mp h1.1.2, ?_⟩
      intro g hg ⟨inp, hinp, hbuf⟩
      have h2 := List.all_eq_true.mp h1.2 g hg
      have hany : g.inputs.any (fun i => i.buffer == b.sym) = true :=
        List.any_eq_true.mpr ⟨inp, hinp, beq_iff_eq.mpr hbuf⟩
      simp only [hany, ↓reduceIte] at h2
      exact (LoopNest.isAncestor_iff_Ancestor hTree (hFScopes' g hg).2.1).mp h2
    loopCrops_root := by
      cases h0 : sched.loopCrops 0 with
      | nil => rfl
      | cons _ _ => simp [h0] at hCrops0
    loopCrops_valid := fun r hr1 hrLt => by
      have hidx : r - 1 < spec.loops.loops.length := by
        unfold LoopNest.size at hrLt; omega
      have h1 := List.all_eq_true.mp hCropsR (r - 1) (List.mem_range.mpr hidx)
      have hreq : r - 1 + 1 = r := by omega
      simp only [hreq, Bool.and_eq_true, Bool.not_eq_true'] at h1
      refine ⟨?_, (listNodupBool_iff _).mp h1.1.1.2, ?_⟩
      · cases hcs : sched.loopCrops r with
        | nil => simp [hcs] at h1
        | cons _ _ => simp
      · intro buf d hmem
        have h2 := List.all_eq_true.mp h1.1.2 (buf, d) hmem
        cases hprod : spec.findProducer? buf with
        | none => simp [hprod] at h2
        | some f =>
          cases hfb : spec.findBuffer? buf with
          | none => simp [hprod, hfb] at h2
          | some b =>
            simp only [hprod, hfb, Bool.and_eq_true, decide_eq_true_eq] at h2
            have hfMem := List.mem_of_find?_eq_some hprod
            have hprLt : spec.loops.parentOf r < spec.loops.size :=
              Nat.lt_trans (LoopNest.parentOf_lt hTree (Nat.ne_of_gt hr1) hrLt) hrLt
            exact ⟨f, b, rfl, rfl, h2.1.1.1,
              (LoopNest.isAncestor_iff_Ancestor hTree (hFScopes' f hfMem).2.1).mp h2.1.1.2,
              (LoopNest.isAncestor_iff_Ancestor hTree hprLt).mp h2.1.2,
              fun g hg ⟨inp, hinp, hbuf⟩ hAncG => by
                have h3 := List.all_eq_true.mp h2.2 g hg
                have hAncGB := (LoopNest.isAncestor_iff_Ancestor hTree (hFScopes' g hg).2.1).mpr hAncG
                have hany : g.inputs.any (fun i => i.buffer == buf) = true :=
                  List.any_eq_true.mpr ⟨inp, hinp, beq_iff_eq.mpr hbuf⟩
                simp [hany, hAncGB] at h3⟩
    escaping_tiled := fun r hr1 hrLt f hf hAnc o ho hEsc => by
      have hidx : r - 1 < spec.loops.loops.length := by unfold LoopNest.size at hrLt; omega
      have h1 := List.all_eq_true.mp hCropsR (r - 1) (List.mem_range.mpr hidx)
      have hreq : r - 1 + 1 = r := by omega
      simp only [hreq, Bool.and_eq_true] at h1
      have h2 := List.all_eq_true.mp h1.2 f hf
      have hAncB : spec.loops.isAncestor r (sched.computeAt f.id) = true :=
        (LoopNest.isAncestor_iff_Ancestor hTree (hFScopes' f hf).2.1).mpr hAnc
      simp only [hAncB, Bool.not_true, Bool.false_eq_true, ↓reduceIte] at h2
      have h3 := List.all_eq_true.mp h2 o ho
      have hEscB : (o.buffer ∈ spec.outputs || spec.funcs.any (fun g =>
          g.inputs.any (fun inp => inp.buffer == o.buffer) &&
          !spec.loops.isAncestor r (sched.computeAt g.id))) = true := by
        simp only [Bool.or_eq_true, decide_eq_true_eq, List.any_eq_true, Bool.and_eq_true, Bool.not_eq_true']
        rcases hEsc with hExt | ⟨g, hg, ⟨inp, hinp, hbuf⟩, hNotAnc⟩
        · exact Or.inl hExt
        · refine Or.inr ⟨g, hg, ⟨inp, hinp, beq_iff_eq.mpr hbuf⟩, ?_⟩
          cases hgb : spec.loops.isAncestor r (sched.computeAt g.id) with
          | false => rfl
          | true => exact absurd ((LoopNest.isAncestor_iff_Ancestor hTree (hFScopes' g hg).2.1).mp hgb) hNotAnc
      simp only [hEscB, ↓reduceIte, Bool.and_eq_true] at h3
      have hprLt : spec.loops.parentOf r < spec.loops.size :=
        Nat.lt_trans (LoopNest.parentOf_lt hTree (Nat.ne_of_gt hr1) hrLt) hrLt
      obtain ⟨⟨buf', d'⟩, hmem', hbeq⟩ := List.any_eq_true.mp h3.2
      have hbufEq : buf' = o.buffer := beq_iff_eq.mp hbeq
      subst hbufEq
      exact ⟨(LoopNest.isAncestor_iff_Ancestor hTree hprLt).mp h3.1, d', hmem'⟩
    loopFuncs_eq := fun r hr => by
      have h1 := List.all_eq_true.mp hScopesR r (List.mem_range.mpr hr)
      simp only [Bool.and_eq_true, beq_iff_eq] at h1
      exact h1.1.1.1.1.1.1
    childLoops_eq := fun r hr => by
      have h1 := List.all_eq_true.mp hScopesR r (List.mem_range.mpr hr)
      simp only [Bool.and_eq_true] at h1
      exact beq_iff_eq.mp h1.1.1.1.1.1.2
    scopeItems_nodup := fun r hr => by
      have h1 := List.all_eq_true.mp hScopesR r (List.mem_range.mpr hr)
      simp only [Bool.and_eq_true] at h1
      exact (listNodupBool_iff _).mp h1.1.1.1.1.2
    scopeItems_directFunc_iff := fun r hr f hf => by
      have h1 := List.all_eq_true.mp hScopesR r (List.mem_range.mpr hr)
      simp only [Bool.and_eq_true] at h1
      have h2 := beq_iff_eq.mp (List.all_eq_true.mp h1.1.1.1.2 f hf)
      simpa [beq_iff_eq] using congrArg (· = true) h2
    scopeItems_childLoop_iff := fun r hr c hc1 hcLt => by
      have h1 := List.all_eq_true.mp hScopesR r (List.mem_range.mpr hr)
      simp only [Bool.and_eq_true] at h1
      have hidx : c - 1 < spec.loops.loops.length := by
        have hsz : c < spec.loops.loops.length + 1 := hcLt
        omega
      have h2 := beq_iff_eq.mp (List.all_eq_true.mp h1.1.1.2 (c - 1) (List.mem_range.mpr hidx))
      have hceq : c - 1 + 1 = c := Nat.sub_add_cancel hc1
      rw [hceq] at h2
      simpa [beq_iff_eq] using congrArg (· = true) h2
    scopeItems_sound := fun r hr it hit => by
      have h1 := List.all_eq_true.mp hScopesR r (List.mem_range.mpr hr)
      simp only [Bool.and_eq_true] at h1
      have h2 := List.all_eq_true.mp h1.1.2 it hit
      cases it with
      | directFunc fid =>
        simp only [Bool.and_eq_true, decide_eq_true_eq, List.mem_map, beq_iff_eq] at h2
        exact h2
      | childLoop c =>
        simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at h2
        exact ⟨h2.1.1, h2.1.2, h2.2⟩
    scopeItems_dep := fun r hr f₁ hf₁ f₂ hf₂ ⟨inp, hinp, hprod⟩ hAnc1 hAnc2 it₁ it₂ hit₁ hit₂ hne => by
      have h1 := List.all_eq_true.mp hScopesR r (List.mem_range.mpr hr)
      simp only [Bool.and_eq_true] at h1
      have h2 := List.all_eq_true.mp h1.2 f₂ hf₂
      have hAnc2B := (LoopNest.isAncestor_iff_Ancestor hTree (hFScopes' f₂ hf₂).2.1).mpr hAnc2
      simp only [hAnc2B, Bool.not_true, Bool.false_eq_true, ↓reduceIte] at h2
      have h3 := List.all_eq_true.mp h2 inp hinp
      have hAnc1B := (LoopNest.isAncestor_iff_Ancestor hTree (hFScopes' f₁ hf₁).2.1).mpr hAnc1
      simp only [hprod, hAnc1B, Bool.not_true, Bool.false_eq_true, ↓reduceIte, hit₁, hit₂] at h3
      have hneB : (it₁ == it₂) = false := beq_false_of_ne hne
      simp only [hneB, Bool.false_eq_true, ↓reduceIte] at h3
      cases hi₁ : idxOf? (sched.scopeItems r) it₁ with
      | none => simp [hi₁] at h3
      | some idx₁ =>
        cases hi₂ : idxOf? (sched.scopeItems r) it₂ with
        | none => simp [hi₁, hi₂] at h3
        | some idx₂ =>
          simp only [hi₁, hi₂, decide_eq_true_eq] at h3
          exact ⟨idx₁, idx₂, rfl, rfl, h3⟩
  }

/-- Main Stage 1 certification theorem: whenever `resolveSchedule spec = .ok sched`,
    all structural and scheduling invariants in `ResolvedValid spec sched` hold. -/
theorem resolveSchedule_valid {spec : PipelineSpec} {sched : ResolvedSchedule}
    (h : resolveSchedule spec = .ok sched) :
    ResolvedValid spec sched := by
  unfold resolveSchedule validateResolved at h
  simp only [bind, Except.bind] at h
  cases h1 : topologicalSort spec with
  | error err => simp [h1] at h
  | ok ord =>
    simp only [h1] at h
    cases h2 : resolveLoopNestRaw spec ord with
    | error err => simp [h2] at h
    | ok s =>
      simp only [h2] at h
      by_cases hval : resolvedValidBool spec s = true
      · simp only [hval, ↓reduceIte, Except.ok.injEq] at h
        subst h
        exact resolvedValidBool_imp_valid hval
      · simp [hval] at h

/-! ### Key Derived Freshness & Scope Lemmas -/

theorem resolved_loopVars_fresh {spec : PipelineSpec} {sched : ResolvedSchedule}
    (hv : ResolvedValid spec sched) {r : LoopRef} (hr1 : 1 ≤ r) (hrLt : r < spec.loops.size) :
    sched.baseVarId ≤ (sched.loopVar r).id ∧ (sched.loopVar r).id < sched.nextVarId := by
  rw [hv.loopVar_eq r hrLt, hv.baseVarId_eq, hv.nextVarId_eq]
  dsimp only
  exact ⟨Nat.add_le_add_left hr1 _, Nat.add_lt_add_left hrLt _⟩

theorem resolved_loopVars_inj {spec : PipelineSpec} {sched : ResolvedSchedule}
    (hv : ResolvedValid spec sched) {r₁ r₂ : LoopRef}
    (h1 : r₁ < spec.loops.size) (h2 : r₂ < spec.loops.size)
    (heq : sched.loopVar r₁ = sched.loopVar r₂) : r₁ = r₂ := by
  rw [hv.loopVar_eq r₁ h1, hv.loopVar_eq r₂ h2, Var.mk.injEq] at heq
  exact Nat.add_left_cancel heq

theorem resolved_order_mem_iff {spec : PipelineSpec} {sched : ResolvedSchedule}
    (hv : ResolvedValid spec sched) (fid : FuncId) :
    fid ∈ sched.order ↔ ∃ f ∈ spec.funcs, f.id = fid := by
  constructor
  · intro hmem
    -- Since `sched.order` is nodup, has length `spec.funcs.length`, and contains `spec.funcs.map (·.id)`
    -- (which is also nodup), the two sets are identical.
    by_contra hnot
    have hsub : ∀ x ∈ spec.funcs.map (·.id), x ∈ sched.order := by
      intro x hx
      obtain ⟨f, hf, rfl⟩ := List.mem_map.mp hx
      exact hv.order_mem f hf
    have hnotin : fid ∉ spec.funcs.map (·.id) := by
      intro h; obtain ⟨f, hf, rfl⟩ := List.mem_map.mp h; exact hnot ⟨f, hf, rfl⟩
    have hnd' : (fid :: spec.funcs.map (·.id)).Nodup := List.nodup_cons.mpr ⟨hnotin, hv.func_ids_nodup⟩
    have hsub' : ∀ x ∈ fid :: spec.funcs.map (·.id), x ∈ sched.order := by
      intro x hx; rcases List.mem_cons.mp hx with rfl | h'
      · exact hmem
      · exact hsub x h'
    have hNodupLenLe : ∀ {l₁ l₂ : List FuncId}, l₁.Nodup → (∀ x ∈ l₁, x ∈ l₂) → l₁.length ≤ l₂.length := by
      intro l₁
      induction l₁ with
      | nil => intro _ _ _; simp
      | cons a rest ih =>
        intro l₂ hnd hsub
        obtain ⟨haNot, hndR⟩ := List.nodup_cons.mp hnd
        have haIn : a ∈ l₂ := hsub a List.mem_cons_self
        have hsubE : ∀ x ∈ rest, x ∈ l₂.erase a := by
          intro x hx
          have hne : x ≠ a := fun heq => haNot (heq ▸ hx)
          exact (List.mem_erase_of_ne hne).mpr (hsub x (List.mem_cons_of_mem _ hx))
        have hih := ih hndR hsubE
        have hlenE : (l₂.erase a).length + 1 = l₂.length := by
          rw [List.length_erase_of_mem haIn]
          have hpos : 0 < l₂.length := List.length_pos_of_mem haIn
          omega
        simp only [List.length_cons]; omega
    have hle : (fid :: spec.funcs.map (·.id)).length ≤ sched.order.length :=
      hNodupLenLe hnd' hsub'
    simp [hv.order_len] at hle
  · rintro ⟨f, hf, rfl⟩
    exact hv.order_mem f hf

theorem resolved_storeAt_encloses_computeAt {spec : PipelineSpec} {sched : ResolvedSchedule}
    (hv : ResolvedValid spec sched) {b : BufferExpr} (hb : b ∈ spec.buffers)
    {f : Func} (hprod : spec.findProducer? b.sym = some f) :
    spec.loops.Ancestor (sched.storeAt b.sym) (sched.computeAt f.id) := by
  have hfMem : f ∈ spec.funcs := List.mem_of_find?_eq_some hprod
  by_cases hExt : b.sym ∈ spec.inputs ∨ b.sym ∈ spec.outputs ∨ b.constant.isSome = true
  · rw [hv.storeAt_ext_zero b hb hExt]
    exact LoopNest.root_ancestor hv.tree_wf (hv.func_scopes_valid f hfMem).2.1
  · push Not at hExt
    have hCNone : b.constant.isNone = true := by
      cases hc : b.constant <;> simp_all
    have hs := hv.storeAt_internal_valid b hb hExt.1 hExt.2.1 hCNone f hprod
    exact LoopNest.Ancestor.trans hs.2.1 (hv.func_scopes_valid f hfMem).2.2

theorem resolved_scopeItemOf_exists {spec : PipelineSpec} {sched : ResolvedSchedule}
    (hv : ResolvedValid spec sched) {r : LoopRef} {f : Func} (hf : f ∈ spec.funcs)
    (hAnc : spec.loops.Ancestor r (sched.computeAt f.id)) :
    ∃ it, scopeItemOf spec.loops r (sched.computeAt f.id) f.id = some it ∧ it ∈ sched.scopeItems r := by
  have hcompLt := (hv.func_scopes_valid f hf).2.1
  have hrLt := LoopNest.Ancestor_lt_size hv.tree_wf hcompLt hAnc
  unfold scopeItemOf
  by_cases hEq : sched.computeAt f.id = r
  · simp only [hEq, beq_self_eq_true, ↓reduceIte]
    exact ⟨.directFunc f.id, rfl, (hv.scopeItems_directFunc_iff r hrLt f hf).mpr hEq⟩
  · have hneB : (sched.computeAt f.id == r) = false := beq_false_of_ne hEq
    simp only [hneB, Bool.false_eq_true, ↓reduceIte]
    obtain ⟨c, hc, hc0, hcLt, hcp, _⟩ := LoopNest.directChildOf_exists hv.tree_wf hcompLt (Ne.symm hEq) hAnc
    rw [hc]
    exact ⟨.childLoop c, rfl, (hv.scopeItems_childLoop_iff r hrLt c (Nat.pos_of_ne_zero hc0) hcLt).mpr hcp⟩

end Slinky.Builder
