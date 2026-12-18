/-
Stage 1 of verified DAG-based `build_pipeline`: topological sorting, `LoopNest` schedule
resolution, per-scope item ordering, and CompCert-style decidable validation.
Mirrors `topological_sort`, `resolve_loop_nest`, and `order_scope_items` in `slinky/builder/pipeline.cc`.
-/

module

public import Slinky.Core.Var
public import Slinky.Input.IR
public import Slinky.Input.WellFormed
public import Slinky.Correctness
public import Slinky.Builder.Fresh
public import Slinky.Builder.Tactics

@[expose] public section

namespace Slinky.Builder

/-! ### Decidable List & `LoopNest` Helpers -/

private theorem mem_zipIdx_iff {α : Type _} {l : List α} {x : α} {i : Nat} : (x, i) ∈ l.zipIdx ↔ l[i]? = some x :=
  ⟨fun h => by have ⟨_, hlt, heq⟩ := List.mem_zipIdx h; simp only [Nat.sub_zero] at heq; rw [List.getElem?_eq_getElem (by omega), ← heq],
   fun h => by have ⟨hlt, heq⟩ := List.getElem?_eq_some_iff.mp h; rw [List.mem_iff_getElem]; exact ⟨i, by simp [hlt], by simp [heq]⟩⟩

/-- Return the index of the first occurrence of `x` in `l`, or `none`. -/
def idxOf? {α : Type} [BEq α] : List α → α → Option Nat
  | [], _ => none | a :: rest, x => if a == x then some 0 else (idxOf? rest x).map (· + 1)

theorem idxOf?_some_getElem? {α : Type} [BEq α] [LawfulBEq α] :
    ∀ {l : List α} {x : α} {i : Nat}, idxOf? l x = some i → l[i]? = some x
  | [], _, _, h => by simp [idxOf?] at h
  | a :: rest, x, _, h => by
    simp only [idxOf?] at h; split at h
    · next hax => cases h; simp [beq_iff_eq.mp hax]
    · obtain ⟨j, hr, rfl⟩ := Option.map_eq_some_iff.mp h; simpa using idxOf?_some_getElem? hr
theorem idxOf?_mem_iff {α : Type} [BEq α] [LawfulBEq α] :
    ∀ (l : List α) (x : α), x ∈ l ↔ (idxOf? l x).isSome = true
  | [], _ => by simp [idxOf?]
  | a :: rest, x => by
    by_cases hax : a = x
    · subst hax; simp [idxOf?]
    · simp [idxOf?, beq_false_of_ne hax, Ne.symm hax, idxOf?_mem_iff rest x]
theorem idxOf?_eq_some_of_nodup {α : Type} [BEq α] [LawfulBEq α] :
    ∀ {l : List α} {i : Nat} {x : α}, l.Nodup → l[i]? = some x → idxOf? l x = some i
  | [], _, _, _, h => by simp at h
  | _ :: _, 0, _, _, h => by simp at h; subst h; simp [idxOf?]
  | a :: rest, i + 1, x, hnd, h => by
    have ⟨hnot, hnd'⟩ := List.nodup_cons.mp hnd; have hne : a ≠ x := fun heq => hnot (heq ▸ List.mem_of_getElem? h)
    simp [idxOf?, beq_false_of_ne hne, idxOf?_eq_some_of_nodup hnd' h]
theorem idxOf?_some_of_mem {α : Type} [BEq α] [LawfulBEq α] {l : List α} {x : α} (h : x ∈ l) :
    ∃ i, idxOf? l x = some i ∧ l[i]? = some x :=
  let ⟨i, hi⟩ := Option.isSome_iff_exists.mp ((idxOf?_mem_iff l x).mp h); ⟨i, hi, idxOf?_some_getElem? hi⟩

/-- Computable `Nodup` decision procedure. -/
def listNodupBool {α : Type} [BEq α] : List α → Bool
  | [] => true | a :: rest => !(rest.any (· == a)) && listNodupBool rest

theorem listNodupBool_iff {α : Type} [BEq α] [LawfulBEq α] : ∀ l : List α, listNodupBool l = true ↔ l.Nodup
  | [] => by simp [listNodupBool]
  | a :: rest => by
    simp only [listNodupBool, Bool.and_eq_true, Bool.not_eq_true', List.any_eq_false, beq_iff_eq, List.nodup_cons, listNodupBool_iff rest]
    exact ⟨fun ⟨h1, h2⟩ => ⟨fun ha => h1 a ha rfl, h2⟩, fun ⟨h1, h2⟩ => ⟨fun _ hx hxa => h1 (hxa ▸ hx), h2⟩⟩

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
  | [], [] => true | (v₁, e₁) :: r₁, (v₂, e₂) :: r₂ => v₁ == v₂ && exprBeq e₁ e₂ && exprLetsBeq r₁ r₂ | _, _ => false
def exprOptListBeq : List (Option Expr) → List (Option Expr) → Bool
  | [], [] => true | none :: r₁, none :: r₂ => exprOptListBeq r₁ r₂
  | some e₁ :: r₁, some e₂ :: r₂ => exprBeq e₁ e₂ && exprOptListBeq r₁ r₂ | _, _ => false
def exprListBeq : List Expr → List Expr → Bool
  | [], [] => true | e₁ :: r₁, e₂ :: r₂ => exprBeq e₁ e₂ && exprListBeq r₁ r₂ | _, _ => false
end

mutual
theorem exprBeq_eq_true_imp : ∀ {a b : Expr}, exprBeq a b = true → a = b
  | a, b, h => by
    cases a <;> cases b <;> simp only [exprBeq, Bool.and_eq_true, beq_iff_eq, Bool.false_eq_true] at h
    all_goals first
      | rw [h] | rw [h.1, h.2] | exact congrArg Expr.not (exprBeq_eq_true_imp h)
      | rw [exprLetsBeq_eq_true_imp h.1, exprBeq_eq_true_imp h.2]
      | rw [h.1.1, exprBeq_eq_true_imp h.1.2, exprBeq_eq_true_imp h.2]
      | rw [exprBeq_eq_true_imp h.1.1, exprBeq_eq_true_imp h.1.2, exprBeq_eq_true_imp h.2]
      | rw [h.1, exprOptListBeq_eq_true_imp h.2] | rw [h.1, exprListBeq_eq_true_imp h.2]
termination_by a _ _ => sizeOf a
theorem exprLetsBeq_eq_true_imp : ∀ {a b : List (Var × Expr)}, exprLetsBeq a b = true → a = b
  | [], [], _ => rfl
  | (_, _) :: _, (_, _) :: _, h => by simp only [exprLetsBeq, Bool.and_eq_true, beq_iff_eq] at h; rw [h.1.1, exprBeq_eq_true_imp h.1.2, exprLetsBeq_eq_true_imp h.2]
  | [], _ :: _, h | _ :: _, [], h => by simp [exprLetsBeq] at h
termination_by a _ _ => sizeOf a
theorem exprOptListBeq_eq_true_imp : ∀ {a b : List (Option Expr)}, exprOptListBeq a b = true → a = b
  | [], [], _ => rfl
  | none :: _, none :: _, h => by simp only [exprOptListBeq] at h; exact congrArg (none :: ·) (exprOptListBeq_eq_true_imp h)
  | some _ :: _, some _ :: _, h => by simp only [exprOptListBeq, Bool.and_eq_true] at h; rw [exprBeq_eq_true_imp h.1, exprOptListBeq_eq_true_imp h.2]
  | [], _ :: _, h | _ :: _, [], h | none :: _, some _ :: _, h | some _ :: _, none :: _, h => by simp [exprOptListBeq] at h
termination_by a _ _ => sizeOf a
theorem exprListBeq_eq_true_imp : ∀ {a b : List Expr}, exprListBeq a b = true → a = b
  | [], [], _ => rfl
  | _ :: _, _ :: _, h => by simp only [exprListBeq, Bool.and_eq_true] at h; rw [exprBeq_eq_true_imp h.1, exprListBeq_eq_true_imp h.2]
  | [], _ :: _, h | _ :: _, [], h => by simp [exprListBeq] at h
termination_by a _ _ => sizeOf a
end

def optExprBeq : Option Expr → Option Expr → Bool
  | none, none => true | some a, some b => exprBeq a b | _, _ => false

theorem optExprBeq_eq_true_imp : ∀ {a b : Option Expr}, optExprBeq a b = true → a = b
  | none, none, _ => rfl | some _, some _, h => congrArg some (exprBeq_eq_true_imp h)
  | none, some _, h | some _, none, h => by simp [optExprBeq] at h

end Slinky.Builder

namespace Slinky.LoopNest

/-- Computable check for `LoopNest.TreeWellFormed`. -/
def treeWellFormedBool (nest : LoopNest) : Bool :=
  (nest.loops.zipIdx).all (fun (node, i) => decide (node.parent < i + 1) && !node.dims.isEmpty) &&
  nest.placements.all (fun p => decide (p.2 < nest.size)) && nest.stores.all (fun s => decide (s.2 < nest.size))

theorem treeWellFormedBool_iff (nest : LoopNest) : nest.treeWellFormedBool = true ↔ nest.TreeWellFormed := by
  unfold treeWellFormedBool
  simp only [Bool.and_eq_true, List.all_eq_true, Bool.not_eq_true', decide_eq_true_eq, List.isEmpty_eq_false_iff]
  exact ⟨fun ⟨⟨hLoops, hPlace⟩, hStore⟩ =>
    ⟨fun i node hget => (hLoops (node, i) (Builder.mem_zipIdx_iff.mpr hget)).1,
     fun node hmem => let ⟨i, hi, hget⟩ := List.getElem_of_mem hmem
       (hLoops (node, i) (Builder.mem_zipIdx_iff.mpr (by rw [List.getElem?_eq_getElem hi, hget]))).2, hPlace, hStore⟩,
   fun hwf => ⟨⟨fun ⟨node, i⟩ hp => let hget := Builder.mem_zipIdx_iff.mp hp
     ⟨hwf.parent_lt i node hget, hwf.dims_nonempty node (List.mem_of_getElem? hget)⟩, hwf.placements_valid⟩, hwf.stores_valid⟩⟩

theorem isAncestorFuel_imp_Ancestor (nest : LoopNest) :
    ∀ (fuel : Nat) (anc desc : LoopRef), nest.isAncestorFuel fuel anc desc = true → nest.Ancestor anc desc
  | 0, _, _, h => by simp only [isAncestorFuel, beq_iff_eq] at h; subst h; exact .refl _
  | fuel + 1, anc, desc, h => by
    simp only [isAncestorFuel] at h; split at h
    · next had => rw [beq_iff_eq.mp had]; exact .refl _
    · split at h; · simp at h
      · next hd0 => exact .step (fun h0 => by simp [h0] at hd0) (isAncestorFuel_imp_Ancestor nest fuel anc _ h)

theorem Ancestor_imp_isAncestorFuel {nest : LoopNest} (hwf : nest.TreeWellFormed) :
    ∀ {fuel : Nat} {anc desc : LoopRef},
      desc < nest.size → desc ≤ fuel → nest.Ancestor anc desc → nest.isAncestorFuel fuel anc desc = true := by
  intro fuel anc desc hsz hle hanc; induction hanc generalizing fuel with
  | refl => cases fuel <;> simp [isAncestorFuel]
  | @step b hb _ ih =>
    have hplt := parentOf_lt hwf hb hsz
    cases fuel with
    | zero => exact absurd (Nat.le_zero.mp hle) hb
    | succ f => simp only [isAncestorFuel]; split; · rfl
                · simp [beq_false_of_ne hb, ih (Nat.lt_trans hplt hsz) (Nat.le_of_lt_succ (Nat.lt_of_lt_of_le hplt hle))]

theorem isAncestor_iff_Ancestor {nest : LoopNest} (hwf : nest.TreeWellFormed)
    {anc desc : LoopRef} (hsz : desc < nest.size) : nest.isAncestor anc desc = true ↔ nest.Ancestor anc desc :=
  ⟨isAncestorFuel_imp_Ancestor nest nest.size anc desc, Ancestor_imp_isAncestorFuel hwf hsz (Nat.le_of_lt hsz)⟩
@[slinky_safe]
theorem Ancestor_le {nest : LoopNest} (hwf : nest.TreeWellFormed)
    {anc desc : LoopRef} (hsz : desc < nest.size) (hanc : nest.Ancestor anc desc) : anc ≤ desc := by
  induction hanc with
  | refl => exact Nat.le_refl _
  | @step b hb _ ih => have hplt := parentOf_lt hwf hb hsz; exact Nat.le_trans (ih (Nat.lt_trans hplt hsz)) (Nat.le_of_lt hplt)
@[slinky_safe]
theorem Ancestor_lt_size {nest : LoopNest} (hwf : nest.TreeWellFormed)
    {anc desc : LoopRef} (hsz : desc < nest.size) (hanc : nest.Ancestor anc desc) : anc < nest.size :=
  Nat.lt_of_le_of_lt (Ancestor_le hwf hsz hanc) hsz
theorem Ancestor_antisymm {nest : LoopNest} (hwf : nest.TreeWellFormed)
    {a b : LoopRef} (ha : a < nest.size) (hb : b < nest.size) (hab : nest.Ancestor a b) (hba : nest.Ancestor b a) : a = b :=
  Nat.le_antisymm (Ancestor_le hwf hb hab) (Ancestor_le hwf ha hba)
theorem Ancestor_parentOf_of_ne {nest : LoopNest} {anc desc : LoopRef} (hne : anc ≠ desc) (hanc : nest.Ancestor anc desc) :
    desc ≠ 0 ∧ nest.Ancestor anc (nest.parentOf desc) := by
  cases hanc with | refl => exact absurd rfl hne | step hb hp => exact ⟨hb, hp⟩

/-- Climb from `desc` up toward `anc` to find the direct child `c` of `anc` enclosing `desc`. -/
def directChildOfFuel (nest : LoopNest) : Nat → LoopRef → LoopRef → Option LoopRef
  | 0, _, _ => none
  | fuel + 1, anc, cur => if cur == 0 || cur == anc then none
    else if nest.parentOf cur == anc then some cur else directChildOfFuel nest fuel anc (nest.parentOf cur)
def directChildOf (nest : LoopNest) (anc desc : LoopRef) : Option LoopRef := nest.directChildOfFuel nest.size anc desc

theorem directChildOfFuel_spec {nest : LoopNest} (hwf : nest.TreeWellFormed) :
    ∀ {fuel : Nat} {anc cur c : LoopRef}, cur < nest.size → nest.directChildOfFuel fuel anc cur = some c →
      c ≠ 0 ∧ c < nest.size ∧ nest.parentOf c = anc ∧ nest.Ancestor c cur
  | 0, _, _, _, _, h => by simp [directChildOfFuel] at h
  | fuel + 1, anc, cur, c, hsz, h => by
    simp only [directChildOfFuel] at h; split at h; · simp at h
    · next hstop =>
      have hcur0 : cur ≠ 0 := fun h0 => by simp [h0] at hstop
      split at h
      · next hp => cases h; exact ⟨hcur0, hsz, beq_iff_eq.mp hp, .refl _⟩
      · have ⟨hc0, hcsz, hcp, hca⟩ := directChildOfFuel_spec hwf (Nat.lt_trans (parentOf_lt hwf hcur0 hsz) hsz) h
        exact ⟨hc0, hcsz, hcp, .step hcur0 hca⟩
theorem directChildOfFuel_exists {nest : LoopNest} (hwf : nest.TreeWellFormed) :
    ∀ {fuel : Nat} {anc cur : LoopRef},
      cur < nest.size → cur ≤ fuel → anc ≠ cur → nest.Ancestor anc cur → ∃ c, nest.directChildOfFuel fuel anc cur = some c
  | 0, _, _, _, hle, hne, hanc => absurd (Nat.le_zero.mp hle) (Ancestor_parentOf_of_ne hne hanc).1
  | fuel + 1, anc, cur, hsz, hle, hne, hanc => by
    obtain ⟨hcur0, hancP⟩ := Ancestor_parentOf_of_ne hne hanc
    simp only [directChildOfFuel, beq_false_of_ne hcur0, beq_false_of_ne hne.symm, Bool.or_false, Bool.false_eq_true, ↓reduceIte]
    split; · exact ⟨cur, rfl⟩
    · next hp => have hplt := parentOf_lt hwf hcur0 hsz
                 exact directChildOfFuel_exists hwf (Nat.lt_trans hplt hsz) (Nat.le_of_lt_succ (Nat.lt_of_lt_of_le hplt hle))
                   (fun heq => by simp [heq] at hp) hancP
theorem directChildOf_spec {nest : LoopNest} (hwf : nest.TreeWellFormed)
    {anc desc c : LoopRef} (hsz : desc < nest.size) (h : nest.directChildOf anc desc = some c) :
    c ≠ 0 ∧ c < nest.size ∧ nest.parentOf c = anc ∧ nest.Ancestor c desc := directChildOfFuel_spec hwf hsz h
theorem directChildOf_exists {nest : LoopNest} (hwf : nest.TreeWellFormed)
    {anc desc : LoopRef} (hsz : desc < nest.size) (hne : anc ≠ desc) (hanc : nest.Ancestor anc desc) :
    ∃ c, nest.directChildOf anc desc = some c ∧ c ≠ 0 ∧ c < nest.size ∧ nest.parentOf c = anc ∧ nest.Ancestor c desc :=
  let ⟨c, hc⟩ := directChildOfFuel_exists hwf hsz (Nat.le_of_lt hsz) hne hanc; ⟨c, hc, directChildOf_spec hwf hsz hc⟩
theorem directChildOf_unique {nest : LoopNest} (hwf : nest.TreeWellFormed)
    {anc desc c₁ c₂ : LoopRef} (hsz : desc < nest.size)
    (hc1_0 : c₁ ≠ 0) (hc1_p : nest.parentOf c₁ = anc) (hc1_a : nest.Ancestor c₁ desc)
    (hc2_0 : c₂ ≠ 0) (hc2_p : nest.parentOf c₂ = anc) (hc2_a : nest.Ancestor c₂ desc) : c₁ = c₂ := by
  have hStrict : ∀ {a b}, a ≠ 0 → nest.parentOf a = anc → nest.parentOf b = anc → a ≠ b →
      nest.Ancestor a b → b < nest.size → False := fun ha0 hap hbp hne hab hbsz =>
    have hplt := parentOf_lt hwf ha0 (Ancestor_lt_size hwf hbsz hab)
    Nat.not_lt.mpr (Ancestor_le hwf (Nat.lt_trans hplt (Ancestor_lt_size hwf hbsz hab))
      (hap.symm ▸ hbp ▸ (Ancestor_parentOf_of_ne hne hab).2)) hplt
  induction desc using Nat.strong_induction_on with
  | ind d ih =>
    by_cases h1 : c₁ = d
    · subst h1; by_contra hne; exact hStrict hc2_0 hc2_p hc1_p (Ne.symm hne) hc2_a hsz
    · by_cases h2 : c₂ = d
      · subst h2; exact False.elim (hStrict hc1_0 hc1_p hc2_p h1 hc1_a hsz)
      · obtain ⟨hd0, h1p⟩ := Ancestor_parentOf_of_ne h1 hc1_a; have hplt := parentOf_lt hwf hd0 hsz
        exact ih _ hplt (Nat.lt_trans hplt hsz) h1p (Ancestor_parentOf_of_ne h2 hc2_a).2

end Slinky.LoopNest

namespace Slinky.Builder

/-! ### Resolved Schedule Types -/

/-- A single executable unit inside a loop scope `r` (direct `Func` or direct child loop). -/
inductive ScopeItem where
  | directFunc (fid : FuncId) | childLoop (ref : LoopRef)
  deriving DecidableEq, Repr, Inhabited

/-- Map a `Func` `(fid, compScope)` inside scope `r` to the `ScopeItem` at `r` containing it. -/
def scopeItemOf (nest : LoopNest) (r compScope : LoopRef) (fid : FuncId) : Option ScopeItem :=
  if compScope == r then some (.directFunc fid) else (nest.directChildOf r compScope).map ScopeItem.childLoop

/-- Complete resolved DAG + `LoopNest` schedule (Stage 1 output). -/
structure ResolvedSchedule where
  order       : List FuncId                -- Consumers-first topological ordering of all `spec.funcs` IDs.
  computeAt   : FuncId → LoopRef           -- Loop scope where each `Func` is executed (`compute_at`).
  defScope    : FuncId → LoopRef           -- Scope enclosing all loops tiling `f` (`pipeline.cc:956`).
  storeAt     : Var → LoopRef              -- Loop scope owning each buffer's allocation (`0` for ext/const).
  loopCrops   : LoopRef → List (Var × Nat) -- `(bufSym, unslicedBufDimIdx)` tiled by loop `r` (`[]` for `0`).
  loopFuncs   : LoopRef → List FuncId      -- `order` filtered to `Func`s executing at or inside `r`.
  loopVar     : LoopRef → Var              -- Fresh induction var for loop `r` (`⟨baseVarId + r - 1⟩` for `r ≥ 1`).
  childLoops  : LoopRef → List LoopRef     -- Direct child loops `c` of scope `r` (`parentOf c = r`).
  scopeItems  : LoopRef → List ScopeItem   -- Ordered executable items inside scope `r`.
  execIdx     : FuncId → Nat               -- Global monotonic execution index in tree emission order.
  baseVarId   : Nat                        -- First compiler-reserved `Var.id` (`specMaxVarId spec + 1`).
  nextVarId   : Nat                        -- First `Var.id` after loop vars (`specMaxVarId spec + spec.loops.size`).

/-! ### Stage 1 Computation: Topological Sort, Schedule Resolution & Scope Ordering -/

/-- Fuel-bounded DFS visiting `sym` and its transitive producers, rejecting cycles. -/
def dfsVisitBuf (spec : PipelineSpec) :
    Nat → Var → List FuncId → List FuncId → List FuncId → Except BuildError (List FuncId × List FuncId)
  | 0, _, _, _, _ => .error (.cyclicDependencies "topological sort fuel exhausted (possible cycle)")
  | fuel + 1, sym, visiting, visited, postOrder =>
    match spec.findProducer? sym with
    | none => .ok (visited, postOrder)
    | some f =>
      if f.id ∈ visiting then .error (.cyclicDependencies s!"cycle detected involving func {f.id.id}")
      else if f.id ∈ visited then .ok (visited, postOrder)
      else do
        let visiting' := f.id :: visiting
        let (visited', postOrder') ← f.inputs.foldlM (fun (vis, acc) inp => dfsVisitBuf spec fuel inp.buffer visiting' vis acc) (visited, postOrder)
        .ok (f.id :: visited', f.id :: postOrder')

/-- Compute consumer-before-producer topological ordering of `Func`s reachable from `spec.outputs`. -/
def topologicalSort (spec : PipelineSpec) : Except BuildError (List FuncId) := do
  let fuel := spec.funcs.length + 2
  let (_, revPostOrder) ← spec.outputs.foldlM (fun (vis, acc) outSym => dfsVisitBuf spec fuel outSym [] vis acc) ([], [])
  if revPostOrder.length != spec.funcs.length then
    .error (.unsupportedFeature "pipeline contains unreachable func not contributing to any output")
  else .ok revPostOrder

def assocLookupFunc {α : Type} (m : List (FuncId × α)) (fid : FuncId) (dflt : α) : α :=
  match m.find? (fun p => p.1 == fid) with | some (_, v) => v | none => dflt
def assocLookupVar {α : Type} (m : List (Var × α)) (v : Var) (dflt : α) : α :=
  match m.find? (fun p => p.1 == v) with | some (_, val) => val | none => dflt
def assocLookupRef {α : Type} (m : List (LoopRef × α)) (r : LoopRef) (dflt : α) : α :=
  match m.find? (fun p => p.1 == r) with | some (_, val) => val | none => dflt

/-- Resolve all `(od.buf, od.dim)` entries of loop `r` to deduplicated `(bufSym, unslicedBufDimIdx)`. -/
def resolveLoopCropsForNode (spec : PipelineSpec) (node : LoopNode) : Except BuildError (List (Var × Nat)) := do
  let raw ← node.dims.mapM fun od => do
    let f ← match spec.findProducer? od.buf with | some f => .ok f | none => .error (.invalidSchedule s!"loop tiles buffer {od.buf.id} with no producer")
    let o ← match f.outputs.find? (fun o => o.buffer == od.buf) with | some o => .ok o | none => .error (.invalidSchedule "internal error: producer output mismatch")
    let dimIdx ← match idxOf? o.dims od.dim with | some d => .ok d | none => .error (.invalidSchedule s!"loop dim {od.dim.id} not in output dims of buffer {od.buf.id}")
    let slices := match f.inputs.head? with | some inp => inp.outputSlice | none => []
    .ok (od.buf, unslicedDim slices dimIdx)
  let dedup := raw.foldl (fun acc p => if p ∈ acc then acc else acc ++ [p]) []
  .ok dedup

/-- Kahn-style fuel-bounded topological sort of `ScopeItem`s inside scope `r`, detecting sibling cycles. -/
def sortScopeItems (items : List ScopeItem) (edges : List (ScopeItem × ScopeItem)) : Except BuildError (List ScopeItem) :=
  let rec go : Nat → List ScopeItem → List ScopeItem → Except BuildError (List ScopeItem)
    | 0, [], acc => .ok acc
    | 0, _ :: _, _ => .error (.invalidSchedule "cyclic sibling dependencies inside loop scope")
    | fuel + 1, rem, acc =>
      if rem.isEmpty then .ok acc
      else
        let isReady (it : ScopeItem) : Bool := !edges.any (fun (src, dst) => dst == it && src ∈ rem)
        match rem.find? isReady with
        | none => .error (.invalidSchedule "cyclic sibling dependencies inside loop scope")
        | some next => go fuel (rem.filter (· != next)) (acc ++ [next])
  go (items.length + 1) items []

/-- Compute ordered `ScopeItem`s for a single scope `r`. -/
def orderScopeItemsFor (spec : PipelineSpec) (order : List FuncId) (computeAtFn : FuncId → LoopRef)
    (childLoopsFn : LoopRef → List LoopRef) (r : LoopRef) : Except BuildError (List ScopeItem) := do
  let directItems : List ScopeItem := (order.reverse.filter (fun fid => computeAtFn fid == r)).map ScopeItem.directFunc
  let childItems : List ScopeItem := (childLoopsFn r).map ScopeItem.childLoop
  let items := directItems ++ childItems
  let edges : List (ScopeItem × ScopeItem) := spec.funcs.flatMap fun f₂ =>
    if !spec.loops.isAncestor r (computeAtFn f₂.id) then []
    else match scopeItemOf spec.loops r (computeAtFn f₂.id) f₂.id with
      | none => []
      | some dstItem => f₂.inputs.filterMap fun inp => match spec.findProducer? inp.buffer with
          | none => none
          | some f₁ => if !spec.loops.isAncestor r (computeAtFn f₁.id) then none
            else match scopeItemOf spec.loops r (computeAtFn f₁.id) f₁.id with
              | none => none | some srcItem => if srcItem == dstItem then none else some (srcItem, dstItem)
  sortScopeItems items edges

/-- Stamp global monotonic `execIdx` values across the tree from `root = 0`. -/
def stampExecIndices (nest : LoopNest) (scopeItemsFn : LoopRef → List ScopeItem) :
    Nat → LoopRef → Nat → List (FuncId × Nat) → Nat × List (FuncId × Nat)
  | 0, _, cnt, acc => (cnt, acc)
  | fuel + 1, r, cnt, acc => (scopeItemsFn r).foldl (fun (c, m) item => match item with
      | .directFunc fid => (c + 1, (fid, c) :: m) | .childLoop child => stampExecIndices nest scopeItemsFn fuel child c m) (cnt, acc)

/-- Compute a candidate `ResolvedSchedule` mirroring `resolve_loop_nest` in `pipeline.cc`. -/
def resolveLoopNestRaw (spec : PipelineSpec) (order : List FuncId) : Except BuildError ResolvedSchedule := do
  let nest := spec.loops
  if !nest.treeWellFormedBool then .error (.invalidSchedule "LoopNest is not a well-formed tree")
  -- 1. Resolve loopCrops for each loop r ∈ [1 .. loops.length].
  let mut cropsAssoc : List (LoopRef × List (Var × Nat)) := []
  for (node, i) in nest.loops.zipIdx do
    let r : LoopRef := i + 1; let cs ← resolveLoopCropsForNode spec node; cropsAssoc := (r, cs) :: cropsAssoc
  let loopCropsFn (r : LoopRef) : List (Var × Nat) := if r == 0 then [] else assocLookupRef cropsAssoc r []
  -- 2. Map each func to the list of loops tiling any of its outputs.
  let tilingLoopsOf (f : Func) : List LoopRef := (List.range nest.loops.length).filterMap fun i =>
    let r : LoopRef := i + 1; let cs := loopCropsFn r
    if f.outputs.any (fun o => cs.any (fun p => p.1 == o.buffer)) then some r else none
  -- 3. Walk `order` (consumers first, producers last) to compute `computeAt`, `defScope`, `storeAt`.
  let mut computeAtAssoc : List (FuncId × LoopRef) := []; let mut defScopeAssoc : List (FuncId × LoopRef) := []
  let mut storeAtAssoc : List (Var × LoopRef) := []; let mut consumerLca : List (Var × LoopRef) := []
  for fid in order do
    let f ← match spec.findFunc? fid with | some f => .ok f | none => .error (.invalidGraph s!"missing func {fid.id}")
    let mut explicitPlace : Option LoopRef := none
    for o in f.outputs do match nest.placedAt o.buffer with
      | none => pure ()
      | some p => match explicitPlace with
        | none => explicitPlace := some p
        | some prev => if prev != p then .error (.invalidSchedule "multi-output func has conflicting explicit placements")
    let tLoops := tilingLoopsOf f
    let (innerTiling, outerTiling) ← match tLoops with
      | [] => .ok (0, 0)
      | first :: rest => rest.foldlM (fun (inn, out) l =>
          if nest.isAncestor inn l then .ok (l, out)
          else if nest.isAncestor l inn then .ok (inn, if nest.isAncestor l out then l else out)
          else .error (.invalidSchedule "loops tiling the same func do not lie on one ancestor chain")) (first, first)
    let isExt := spec.hasExternalOutput f
    let comp ← match explicitPlace with
      | some p => if !nest.isAncestor innerTiling p then .error (.invalidSchedule "explicit place is not at or inside innermost tiling loop") else .ok p
      | none =>
        if innerTiling != 0 then .ok innerTiling
        else if !isExt then
          let consScopes := f.outputs.filterMap fun o => (consumerLca.find? (fun p => p.1 == o.buffer)).map Prod.snd
          match consScopes with | [] => .ok 0 | c0 :: cs => .ok (cs.foldl (fun acc c => nest.lca acc c) c0)
        else .ok 0
    let defS : LoopRef := if outerTiling == 0 then comp else nest.parentOf outerTiling
    computeAtAssoc := (fid, comp) :: computeAtAssoc; defScopeAssoc := (fid, defS) :: defScopeAssoc
    for o in f.outputs do if !spec.isExternalOutput o.buffer then
      let minStore := match consumerLca.find? (fun p => p.1 == o.buffer) with | some (_, cLca) => nest.lca defS cLca | none => defS
      let sAt ← match nest.storedAt o.buffer with
        | some expStore => if !nest.isAncestor expStore minStore then
            .error (.invalidSchedule s!"explicit store for buffer {o.buffer.id} does not enclose producer and consumers") else .ok expStore
        | none => .ok minStore
      storeAtAssoc := (o.buffer, sAt) :: storeAtAssoc
    for inp in f.inputs do match consumerLca.find? (fun p => p.1 == inp.buffer) with
      | none => consumerLca := (inp.buffer, comp) :: consumerLca
      | some (_, prev) => let merged := nest.lca prev comp; consumerLca := (inp.buffer, merged) :: consumerLca.filter (fun p => p.1 != inp.buffer)
  let computeAtFn (fid : FuncId) : LoopRef := assocLookupFunc computeAtAssoc fid 0
  let defScopeFn (fid : FuncId) : LoopRef := assocLookupFunc defScopeAssoc fid 0
  let storeAtFn (v : Var) : LoopRef := assocLookupVar storeAtAssoc v 0
  -- 4. Direct child loops & loopFuncs for every scope r ∈ [0 .. loops.length].
  let childLoopsFn (r : LoopRef) : List LoopRef :=
    (List.range nest.loops.length).filterMap fun i => let c : LoopRef := i + 1; if nest.parentOf c == r then some c else none
  let loopFuncsFn (r : LoopRef) : List FuncId := order.filter (fun fid => nest.isAncestor r (computeAtFn fid))
  -- 5. Order scopeItems at every scope r ∈ [0 .. loops.length].
  let mut itemsAssoc : List (LoopRef × List ScopeItem) := []
  for r in List.range nest.size do
    let its ← orderScopeItemsFor spec order computeAtFn childLoopsFn r; itemsAssoc := (r, its) :: itemsAssoc
  let scopeItemsFn (r : LoopRef) : List ScopeItem := assocLookupRef itemsAssoc r []
  -- 6. Stamp monotonic execution indices.
  let (_, execAssoc) := stampExecIndices nest scopeItemsFn (nest.size + 1) 0 0 []
  let execIdxFn (fid : FuncId) : Nat := assocLookupFunc execAssoc fid 0
  let maxId := specMaxVarId spec
  .ok { order := order, computeAt := computeAtFn, defScope := defScopeFn, storeAt := storeAtFn,
        loopCrops := loopCropsFn, loopFuncs := loopFuncsFn, loopVar := fun r => ⟨maxId + r⟩,
        childLoops := childLoopsFn, scopeItems := scopeItemsFn, execIdx := execIdxFn,
        baseVarId := maxId + 1, nextVarId := maxId + nest.size }

/-! ### CompCert-Style Computable Validator & Reflection Theorem -/

/-- Whether a `FuncInput` has point bounds on every dimension (`min = some e ∧ max = some e`). -/
def isPointInterval (iv : IntervalExpr) : Bool :=
  match iv.min, iv.max with | some e₁, some e₂ => exprBeq e₁ e₂ | _, _ => false

/-- Check whether `e` is a syntactic expression supported for copy source coordinates. -/
def isCopyPointExpr : Expr → Bool
  | .var _ | .const _ => true | .bufField _ _ => true
  | .binOp _ a b => isCopyPointExpr a && isCopyPointExpr b | .not a => isCopyPointExpr a
  | .select c t f => isCopyPointExpr c && isCopyPointExpr t && isCopyPointExpr f
  | .intrinsic .abs [some a] => isCopyPointExpr a | _ => false

/-- Check whether `iv` is completely unconstrained (`IntervalExpr.all`). -/
def isUnconstrainedInterval (iv : IntervalExpr) : Bool := iv.min.isNone && iv.max.isNone

/-- Extract a single-dimension `makeStack`-style slice `(dim, sliceExpr)` from `outputSlice`. -/
def extractSingleSlice (rank : Nat) (slices : List (Option Expr)) : Option (Nat × Expr) :=
  let found := (slices.zipIdx).filterMap fun (s?, d) => s?.map (d, ·)
  match found with | [(d, e)] => if d < rank then some (d, e) else none | _ => none

/-- Extract a single-dimension `makeConcat`-style crop `(dim, loExpr, hiExpr)` from `outputCrop`. -/
def extractSingleCrop (rank : Nat) (crop : BoxExpr) : Option (Nat × Expr × Expr) :=
  let constrained := (crop.zipIdx).filter fun (iv, _) => !isUnconstrainedInterval iv
  match constrained with
  | [(iv, d)] => if d < rank then match iv.min, iv.max with | some lo, some hi => some (d, lo, hi) | _, _ => none else none | _ => none

/-- Classify an unpadded `copy` `Func` whose destination is an external output. -/
inductive ExtCopyCoverKind where
  | direct | stackDim (dim : Nat) (sliceExprs : List Expr) | concatDim (dim : Nat) (ranges : List (Expr × Expr))
  deriving Repr

/-- Check if an input edge's `inputCrop` is implied by its `outputCrop` on `dim` (`[lo, hi]`).
    Supports both symbolic `makeConcat` (`hi = hiEnd - 1`, `ic = [0, (hiEnd - lo) - 1]`,
    `bounds[d] = vd - lo`) and constant-folded C++ `func::make_concat` (`lo = const a`,
    `hi = const b`, `ic = [0, b - a]`, `bounds[d] = vd`, `vd + (-a)`, or `vd - a`). -/
def concatInputCropImplied (outDims : List Var) (vd : Var) (dim : Nat) (lo hi : Expr) (inp : FuncInput) : Bool :=
  if inp.inputCrop.all isUnconstrainedInterval then true
  else
    let inConstrained := (inp.inputCrop.zipIdx).filter fun (iv, _) => !isUnconstrainedInterval iv
    match inConstrained, inp.bounds[dim]? with
    | [(icIv, dIn)], some bIv =>
      if dIn != dim then false
      else
        let symbolicOk :=
          match hi with
          | .binOp .sub hiEnd (.const 1) =>
            outDims.all (fun v => !exprMentionsVar v lo) &&
            optExprBeq icIv.min (some (.const 0)) &&
            optExprBeq icIv.max (some (.binOp .sub (.binOp .sub hiEnd lo) (.const 1))) &&
            optExprBeq bIv.min (some (.binOp .sub (.var vd) lo)) &&
            optExprBeq bIv.max (some (.binOp .sub (.var vd) lo))
          | _ => false
        let constFoldedOk :=
          match lo, hi with
          | .const a, .const b =>
            let shifted : Expr := if a == 0 then .var vd else .binOp .add (.var vd) (.const (-a))
            optExprBeq icIv.min (some (.const 0)) &&
            optExprBeq icIv.max (some (.const (b - a))) &&
            ((optExprBeq bIv.min (some shifted) && optExprBeq bIv.max (some shifted)) ||
             (optExprBeq bIv.min (some (.binOp .sub (.var vd) (.const a))) &&
              optExprBeq bIv.max (some (.binOp .sub (.var vd) (.const a)))))
          | _, _ => false
        symbolicOk || constFoldedOk
    | _, _ => false

/-- Check if a copy edge's `inputCrop` is unconstrained or matches `makeConcat`. -/
def edgeInputCropImplied (o : FuncOutput) (rank : Nat) (inp : FuncInput) : Bool :=
  if inp.inputCrop.all isUnconstrainedInterval then true
  else match extractSingleCrop rank inp.outputCrop with
    | some (d, lo, hi) => match o.dims[d]? with
      | some vd => inp.outputSlice.all Option.isNone && concatInputCropImplied o.dims vd d lo hi inp | none => false
    | none => false

/-- Attempt to classify an unpadded `copy` `Func` writing to an external output `o` (rank `rank`). -/
def classifyExtOutputCopy (o : FuncOutput) (rank : Nat) (inputs : List FuncInput) : Option ExtCopyCoverKind :=
  match inputs with
  | [] => none
  | [inp] =>
    if inp.outputCrop.all isUnconstrainedInterval && inp.outputSlice.all Option.isNone && inp.inputCrop.all isUnconstrainedInterval then some .direct
    else match extractSingleSlice rank inp.outputSlice with
      | some (d, e) => if inp.outputCrop.all isUnconstrainedInterval && inp.inputCrop.all isUnconstrainedInterval then some (.stackDim d [e]) else none
      | none => match extractSingleCrop rank inp.outputCrop, o.dims[0]? with
        | some (d, lo, hi), _ => match o.dims[d]? with
          | some vd => if inp.outputSlice.all Option.isNone && concatInputCropImplied o.dims vd d lo hi inp then some (.concatDim d [(lo, hi)]) else none
          | none => none
        | _, _ => none
  | inp0 :: _ => match extractSingleSlice rank inp0.outputSlice with
    | some (d, _) =>
      let allStack := inputs.mapM fun inp => if inp.outputCrop.all isUnconstrainedInterval && inp.inputCrop.all isUnconstrainedInterval then
          match extractSingleSlice rank inp.outputSlice with | some (d', e') => if d' == d then some e' else none | none => none else none
      allStack.map (ExtCopyCoverKind.stackDim d)
    | none => match extractSingleCrop rank inp0.outputCrop with
      | some (d, _, _) => match o.dims[d]? with
        | none => none
        | some vd =>
          let allConcat := inputs.mapM fun inp => if inp.outputSlice.all Option.isNone then
              match extractSingleCrop rank inp.outputCrop with
              | some (d', lo', hi') => if d' == d && concatInputCropImplied o.dims vd d lo' hi' inp then some (lo', hi') else none | none => none else none
          allConcat.map (ExtCopyCoverKind.concatDim d)
      | none => none

/-- Decidable check of ALL structural and scheduling invariants on `(spec, sched)`. -/
def resolvedValidBool (spec : PipelineSpec) (sched : ResolvedSchedule) : Bool :=
  let nest := spec.loops; let maxId := specMaxVarId spec
  let letVars := spec.lets.map Prod.fst; let bufSyms := spec.buffers.map (·.sym)
  let funcIds := spec.funcs.map (·.id); let allOutBufs := spec.funcs.flatMap (fun f => f.outputs.map (·.buffer))
  -- 1. Tree and fresh-variable range invariants.
  nest.treeWellFormedBool && (sched.baseVarId == maxId + 1) && (sched.nextVarId == maxId + nest.size) &&
  (List.range nest.size).all (fun r => sched.loopVar r == ⟨maxId + r⟩) &&
  -- 2. Distinctness and disjointness of symbols.
  listNodupBool (spec.args ++ spec.inputs ++ spec.outputs) && listNodupBool bufSyms && listNodupBool funcIds && listNodupBool allOutBufs &&
  spec.inputs.all (fun v => match spec.findBuffer? v with | some b => b.constant.isNone && !(v ∈ allOutBufs) | none => false) &&
  spec.outputs.all (fun v => match spec.findBuffer? v with | some b => b.constant.isNone && (v ∈ allOutBufs) | none => false) &&
  spec.buffers.all (fun b => !(b.sym ∈ spec.args) && !(b.sym ∈ letVars) && (b.constant.isSome → !(b.sym ∈ allOutBufs))) &&
  spec.lets.all (fun (_, e) => isPureExpr e) &&
  (spec.inputs ++ spec.outputs).all (fun v => match spec.findBuffer? v with
    | some b => isPureExpr b.elemSize && b.dims.all (fun de =>
        (match de.bounds.min with | some e => isPureExpr e | none => true) &&
        (match de.bounds.max with | some e => isPureExpr e | none => true) &&
        (match de.stride with | some e => isPureExpr e | none => true) &&
        (match de.foldFactor with | some e => isPureExpr e | none => true))
    | none => false) &&
  -- 3. External outputs are sinks.
  spec.funcs.all (fun f => f.inputs.all (fun inp => !(inp.buffer ∈ spec.outputs))) &&
  -- 4. Func structural invariants.
  spec.funcs.all (fun f =>
    !f.outputs.isEmpty &&
    f.inputs.all (fun inp => match spec.findBuffer? inp.buffer with
      | some b => decide (inp.bounds.length ≤ b.dims.length) &&
        ((inp.buffer ∈ spec.inputs || b.constant.isSome) || (inp.bounds.length == b.dims.length)) &&
        (match b.constant with | some cb => (List.range b.dims.length).all fun d => decide (d < inp.bounds.length) || (cb.dim d).stride == 0 | none => true) &&
        decide (inp.inputCrop.length ≤ b.dims.length) && (inp.buffer ∈ spec.inputs || b.constant.isSome || inp.buffer ∈ allOutBufs)
      | none => false) &&
    f.outputs.all (fun o => match spec.findBuffer? o.buffer with
      | some b => listNodupBool o.dims && o.dims.all (fun dv => !(dv ∈ spec.inputs) && !(dv ∈ spec.outputs) && !(dv ∈ bufSyms)) &&
        o.dims.length ≤ b.dims.length && f.inputs.all (fun inp => inp.outputCrop.length ≤ b.dims.length && inp.outputSlice.length ≤ b.dims.length &&
          (List.range o.dims.length).all (fun d => decide (unslicedDim inp.outputSlice d < b.dims.length)))
      | none => false) &&
    f.outputs.all (fun o₁ => f.outputs.all (fun o₂ => o₂.dims.all (fun v => v ∈ o₁.dims))) &&
    (match f.kind with
      | .call _ _ _ => f.inputs.all fun inp => inp.inputCrop.all isUnconstrainedInterval && inp.outputCrop.all isUnconstrainedInterval && inp.outputSlice.all Option.isNone
      | .copy _ isPadded =>
        (f.outputs.length == 1) && f.inputs.all (fun inp => inp.bounds.all isPointInterval) &&
        (match f.outputs with
          | [o] => match spec.findBuffer? o.buffer with
            | some db => f.inputs.all fun inp =>
                if inp.buffer ∈ spec.inputs then edgeInputCropImplied o db.dims.length inp
                else match spec.findBuffer? inp.buffer with
                  | some ib => match ib.constant with
                    | some cb => edgeInputCropImplied o db.dims.length inp ||
                        (inp.inputCrop.zipIdx).all (fun (iv, d) => isUnconstrainedInterval iv || (cb.dim d).stride != 0)
                    | none => true
                  | none => false
            | none => false
          | _ => false) &&
        (if isPadded then match f.inputs, f.outputs with
          | [srcInp, padInp], [o] =>
            srcInp.outputSlice.all Option.isNone && srcInp.outputCrop.all isUnconstrainedInterval &&
            padInp.outputSlice.all Option.isNone && padInp.outputCrop.all isUnconstrainedInterval && padInp.inputCrop.all isUnconstrainedInterval &&
            (match spec.findBuffer? srcInp.buffer with | some sb => srcInp.bounds.length == sb.dims.length | none => false) &&
            (match spec.findBuffer? padInp.buffer, spec.findBuffer? o.buffer with | some pb, some db => decide (pb.dims.length ≤ db.dims.length) | _, _ => false)
          | _, _ => false
        else f.inputs.all (fun inp => match spec.findBuffer? inp.buffer with | some sb => inp.bounds.length == sb.dims.length | none => false) &&
          match f.outputs with
          | [o] => if o.buffer ∈ spec.outputs then match spec.findBuffer? o.buffer with | some db => (classifyExtOutputCopy o db.dims.length f.inputs).isSome | none => false else true
          | _ => false))) &&
  -- 5. Topological order is a permutation of `funcIds`, consumers strictly before producers.
  listNodupBool sched.order && (sched.order.length == funcIds.length) && funcIds.all (fun fid => fid ∈ sched.order) &&
  spec.funcs.all (fun f₂ => f₂.inputs.all (fun inp => match spec.findProducer? inp.buffer with
    | none => true
    | some f₁ => match idxOf? sched.order f₂.id, idxOf? sched.order f₁.id with | some i₂, some i₁ => decide (i₂ < i₁) | _, _ => false)) &&
  -- 6. Scope bounds, computeAt / defScope / storeAt invariants.
  spec.funcs.all (fun f => decide (sched.defScope f.id < nest.size) && decide (sched.computeAt f.id < nest.size) &&
    nest.isAncestor (sched.defScope f.id) (sched.computeAt f.id)) &&
  spec.buffers.all (fun b =>
    if b.sym ∈ spec.inputs || b.sym ∈ spec.outputs || b.constant.isSome then sched.storeAt b.sym == 0
    else match spec.findProducer? b.sym with
      | none => sched.storeAt b.sym == 0
      | some f => decide (sched.storeAt b.sym < nest.size) && nest.isAncestor (sched.storeAt b.sym) (sched.defScope f.id) &&
        spec.funcs.all (fun g => if g.inputs.any (fun inp => inp.buffer == b.sym) then nest.isAncestor (sched.storeAt b.sym) (sched.computeAt g.id) else true)) &&
  -- 7. LoopCrops invariants & escaping-output coverage.
  (sched.loopCrops 0).isEmpty &&
  (List.range nest.loops.length).all (fun i =>
    let r : LoopRef := i + 1; let cs := sched.loopCrops r
    !cs.isEmpty && listNodupBool (cs.map Prod.fst) &&
    cs.all (fun (buf, d) => match spec.findProducer? buf, spec.findBuffer? buf with
      | some f, some b => decide (d < b.dims.length) && nest.isAncestor r (sched.computeAt f.id) &&
        nest.isAncestor (sched.storeAt buf) (nest.parentOf r) &&
        spec.funcs.all (fun g => !(g.inputs.any (fun inp => inp.buffer == buf) && nest.isAncestor r (sched.computeAt g.id)))
      | _, _ => false) &&
    spec.funcs.all (fun f => if !nest.isAncestor r (sched.computeAt f.id) then true
      else f.outputs.all (fun o =>
        let escapes := o.buffer ∈ spec.outputs || spec.funcs.any (fun g =>
          g.inputs.any (fun inp => inp.buffer == o.buffer) && !nest.isAncestor r (sched.computeAt g.id))
        if escapes then nest.isAncestor (sched.storeAt o.buffer) (nest.parentOf r) && cs.any (fun p => p.1 == o.buffer) else true))) &&
  -- 8. `loopFuncs`, `childLoops`, `scopeItems` completeness & sibling dependency order.
  (List.range nest.size).all (fun r =>
    let expectedLF := sched.order.filter (fun fid => nest.isAncestor r (sched.computeAt fid))
    let expectedCL := (List.range nest.loops.length).filterMap fun i => let c := i + 1; if nest.parentOf c == r then some c else none
    let items := sched.scopeItems r
    (sched.loopFuncs r == expectedLF) && (sched.childLoops r == expectedCL) && listNodupBool items &&
    spec.funcs.all (fun f => (ScopeItem.directFunc f.id ∈ items) == (sched.computeAt f.id == r)) &&
    (List.range nest.loops.length).all (fun i => let c := i + 1; (ScopeItem.childLoop c ∈ items) == (nest.parentOf c == r)) &&
    items.all (fun it => match it with
      | .directFunc fid => (fid ∈ funcIds) && (sched.computeAt fid == r)
      | .childLoop c => decide (1 ≤ c) && decide (c < nest.size) && (nest.parentOf c == r)) &&
    spec.funcs.all (fun f₂ => if !nest.isAncestor r (sched.computeAt f₂.id) then true
      else f₂.inputs.all (fun inp => match spec.findProducer? inp.buffer with
        | none => true
        | some f₁ => if !nest.isAncestor r (sched.computeAt f₁.id) then true
          else match scopeItemOf nest r (sched.computeAt f₁.id) f₁.id, scopeItemOf nest r (sched.computeAt f₂.id) f₂.id with
            | some it₁, some it₂ => if it₁ == it₂ then true
              else match idxOf? items it₁, idxOf? items it₂ with | some idx₁, some idx₂ => decide (idx₁ < idx₂) | _, _ => false
            | _, _ => false)))

/-- Validate a candidate `ResolvedSchedule`, returning `.ok ()` iff `resolvedValidBool` holds. -/
def validateResolved (spec : PipelineSpec) (sched : ResolvedSchedule) : Except BuildError Unit :=
  if resolvedValidBool spec sched then .ok () else .error (.invalidSchedule "schedule validation failed (invalid graph, tiling, or scope constraints)")

/-- Full Stage 1 entry point: topologically sort, resolve `LoopNest`, and validate all invariants. -/
def resolveSchedule (spec : PipelineSpec) : Except BuildError ResolvedSchedule := do
  let order ← topologicalSort spec; let sched ← resolveLoopNestRaw spec order; validateResolved spec sched; .ok sched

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
  inputs_valid : ∀ v ∈ spec.inputs, ∃ b, spec.findBuffer? v = some b ∧ b.constant.isNone = true ∧ ∀ f ∈ spec.funcs, ∀ o ∈ f.outputs, o.buffer ≠ v
  outputs_valid : ∀ v ∈ spec.outputs, ∃ b, spec.findBuffer? v = some b ∧ b.constant.isNone = true ∧ ∃ f ∈ spec.funcs, ∃ o ∈ f.outputs, o.buffer = v
  buffers_disjoint_args_lets : ∀ b ∈ spec.buffers, b.sym ∉ spec.args ∧ b.sym ∉ spec.lets.map Prod.fst ∧
    (b.constant.isSome = true → ∀ f ∈ spec.funcs, ∀ o ∈ f.outputs, o.buffer ≠ b.sym)
  lets_pure : ∀ p ∈ spec.lets, isPureExpr p.2 = true
  ext_buf_exprs_pure : ∀ v ∈ spec.inputs ++ spec.outputs, ∀ b, spec.findBuffer? v = some b → isPureExpr b.elemSize = true ∧
    ∀ de ∈ b.dims, (∀ e, de.bounds.min = some e → isPureExpr e = true) ∧ (∀ e, de.bounds.max = some e → isPureExpr e = true) ∧
      (∀ e, de.stride = some e → isPureExpr e = true) ∧ (∀ e, de.foldFactor = some e → isPureExpr e = true)
  outputs_sinks : ∀ f ∈ spec.funcs, ∀ inp ∈ f.inputs, inp.buffer ∉ spec.outputs
  funcs_outputs_nonempty : ∀ f ∈ spec.funcs, f.outputs ≠ []
  funcs_inputs_valid : ∀ f ∈ spec.funcs, ∀ inp ∈ f.inputs,
    ∃ b, spec.findBuffer? inp.buffer = some b ∧ inp.bounds.length ≤ b.dims.length ∧
      (inp.buffer ∉ spec.inputs → b.constant.isNone = true → inp.bounds.length = b.dims.length) ∧
      (∀ cb, b.constant = some cb → ∀ d < b.dims.length, d < inp.bounds.length ∨ (cb.dim d).stride = 0) ∧
      inp.inputCrop.length ≤ b.dims.length ∧
      (inp.buffer ∈ spec.inputs ∨ b.constant.isSome = true ∨ ∃ g ∈ spec.funcs, ∃ o ∈ g.outputs, o.buffer = inp.buffer)
  call_inputs_plain : ∀ f ∈ spec.funcs, ∀ opId scalars attrs, f.kind = .call opId scalars attrs →
    ∀ inp ∈ f.inputs, inp.inputCrop.all isUnconstrainedInterval = true ∧ inp.outputCrop.all isUnconstrainedInterval = true ∧ inp.outputSlice.all Option.isNone = true
  funcs_outputs_valid : ∀ f ∈ spec.funcs, ∀ o ∈ f.outputs,
    ∃ b, spec.findBuffer? o.buffer = some b ∧ o.dims.Nodup ∧
      (∀ dv ∈ o.dims, dv ∉ spec.inputs ∧ dv ∉ spec.outputs ∧ dv ∉ spec.buffers.map (·.sym)) ∧ o.dims.length ≤ b.dims.length ∧
      ∀ inp ∈ f.inputs, inp.outputCrop.length ≤ b.dims.length ∧ inp.outputSlice.length ≤ b.dims.length ∧
        ∀ d < o.dims.length, unslicedDim inp.outputSlice d < b.dims.length
  funcs_dims_homog : ∀ f ∈ spec.funcs, ∀ o₁ ∈ f.outputs, ∀ o₂ ∈ f.outputs, ∀ v ∈ o₂.dims, v ∈ o₁.dims
  copy_struct : ∀ f ∈ spec.funcs, ∀ copyOp isPadded, f.kind = .copy copyOp isPadded →
    f.outputs.length = 1 ∧ (∀ inp ∈ f.inputs, ∀ iv ∈ inp.bounds, ∃ e, iv.min = some e ∧ iv.max = some e) ∧
    (isPadded = true → ∃ srcInp padInp o pb db, f.inputs = [srcInp, padInp] ∧ f.outputs = [o] ∧
      srcInp.outputSlice.all Option.isNone = true ∧ srcInp.outputCrop.all isUnconstrainedInterval = true ∧
      padInp.outputSlice.all Option.isNone = true ∧ padInp.outputCrop.all isUnconstrainedInterval = true ∧
      padInp.inputCrop.all isUnconstrainedInterval = true ∧ spec.findBuffer? padInp.buffer = some pb ∧
      spec.findBuffer? o.buffer = some db ∧ pb.dims.length ≤ db.dims.length) ∧
    (isPadded = false → ∀ o db, f.outputs = [o] → o.buffer ∈ spec.outputs →
      spec.findBuffer? o.buffer = some db → (classifyExtOutputCopy o db.dims.length f.inputs).isSome = true)
  copy_inCrop_valid : ∀ f ∈ spec.funcs, ∀ copyOp isPadded, f.kind = .copy copyOp isPadded →
    ∀ o db, f.outputs = [o] → spec.findBuffer? o.buffer = some db → ∀ inp ∈ f.inputs,
      (inp.buffer ∈ spec.inputs → edgeInputCropImplied o db.dims.length inp = true) ∧
      (∀ ib cb, spec.findBuffer? inp.buffer = some ib → ib.constant = some cb →
        edgeInputCropImplied o db.dims.length inp = true ∨
        ∀ (d : Nat) (iv : IntervalExpr), inp.inputCrop[d]? = some iv → isUnconstrainedInterval iv = true ∨ (cb.dim d).stride ≠ 0)
  copy_srcBounds_len : ∀ f ∈ spec.funcs, ∀ copyOp isPadded, f.kind = .copy copyOp isPadded →
    (isPadded = true → ∀ srcInp padInp sb, f.inputs = [srcInp, padInp] → spec.findBuffer? srcInp.buffer = some sb → srcInp.bounds.length = sb.dims.length) ∧
    (isPadded = false → ∀ inp ∈ f.inputs, ∀ sb, spec.findBuffer? inp.buffer = some sb → inp.bounds.length = sb.dims.length)
  order_nodup : sched.order.Nodup
  order_len : sched.order.length = spec.funcs.length
  order_mem : ∀ f ∈ spec.funcs, f.id ∈ sched.order
  order_dep : ∀ f₁ ∈ spec.funcs, ∀ f₂ ∈ spec.funcs, (∃ inp ∈ f₂.inputs, spec.findProducer? inp.buffer = some f₁) →
    ∃ i₂ i₁ : Nat, idxOf? sched.order f₂.id = some i₂ ∧ idxOf? sched.order f₁.id = some i₁ ∧ i₂ < i₁
  func_scopes_valid : ∀ f ∈ spec.funcs, sched.defScope f.id < spec.loops.size ∧
    sched.computeAt f.id < spec.loops.size ∧ spec.loops.Ancestor (sched.defScope f.id) (sched.computeAt f.id)
  storeAt_ext_zero : ∀ b ∈ spec.buffers, (b.sym ∈ spec.inputs ∨ b.sym ∈ spec.outputs ∨ b.constant.isSome = true) → sched.storeAt b.sym = 0
  storeAt_internal_valid : ∀ b ∈ spec.buffers, b.sym ∉ spec.inputs → b.sym ∉ spec.outputs → b.constant.isNone = true →
    ∀ f, spec.findProducer? b.sym = some f →
      sched.storeAt b.sym < spec.loops.size ∧ spec.loops.Ancestor (sched.storeAt b.sym) (sched.defScope f.id) ∧
      ∀ g ∈ spec.funcs, (∃ inp ∈ g.inputs, inp.buffer = b.sym) → spec.loops.Ancestor (sched.storeAt b.sym) (sched.computeAt g.id)
  loopCrops_root : sched.loopCrops 0 = []
  loopCrops_valid : ∀ r, 1 ≤ r → r < spec.loops.size →
    sched.loopCrops r ≠ [] ∧ ((sched.loopCrops r).map Prod.fst).Nodup ∧
    ∀ buf d, (buf, d) ∈ sched.loopCrops r →
      ∃ f b, spec.findProducer? buf = some f ∧ spec.findBuffer? buf = some b ∧ d < b.dims.length ∧
        spec.loops.Ancestor r (sched.computeAt f.id) ∧ spec.loops.Ancestor (sched.storeAt buf) (spec.loops.parentOf r) ∧
        ∀ g ∈ spec.funcs, (∃ inp ∈ g.inputs, inp.buffer = buf) → ¬ spec.loops.Ancestor r (sched.computeAt g.id)
  escaping_tiled : ∀ r, 1 ≤ r → r < spec.loops.size →
    ∀ f ∈ spec.funcs, spec.loops.Ancestor r (sched.computeAt f.id) → ∀ o ∈ f.outputs,
      (o.buffer ∈ spec.outputs ∨ ∃ g ∈ spec.funcs, (∃ inp ∈ g.inputs, inp.buffer = o.buffer) ∧ ¬ spec.loops.Ancestor r (sched.computeAt g.id)) →
      spec.loops.Ancestor (sched.storeAt o.buffer) (spec.loops.parentOf r) ∧ ∃ d, (o.buffer, d) ∈ sched.loopCrops r
  loopFuncs_eq : ∀ r < spec.loops.size, sched.loopFuncs r = sched.order.filter (fun fid => spec.loops.isAncestor r (sched.computeAt fid))
  childLoops_eq : ∀ r < spec.loops.size, sched.childLoops r = (List.range spec.loops.loops.length).filterMap fun i =>
    let c := i + 1; if spec.loops.parentOf c == r then some c else none
  scopeItems_nodup : ∀ r < spec.loops.size, (sched.scopeItems r).Nodup
  scopeItems_directFunc_iff : ∀ r < spec.loops.size, ∀ f ∈ spec.funcs, (ScopeItem.directFunc f.id ∈ sched.scopeItems r ↔ sched.computeAt f.id = r)
  scopeItems_childLoop_iff : ∀ r < spec.loops.size, ∀ c, 1 ≤ c → c < spec.loops.size → (ScopeItem.childLoop c ∈ sched.scopeItems r ↔ spec.loops.parentOf c = r)
  scopeItems_sound : ∀ r < spec.loops.size, ∀ it ∈ sched.scopeItems r,
    match it with
    | .directFunc fid => (∃ f ∈ spec.funcs, f.id = fid) ∧ sched.computeAt fid = r
    | .childLoop c => 1 ≤ c ∧ c < spec.loops.size ∧ spec.loops.parentOf c = r
  scopeItems_dep : ∀ r < spec.loops.size, ∀ f₁ ∈ spec.funcs, ∀ f₂ ∈ spec.funcs,
    (∃ inp ∈ f₂.inputs, spec.findProducer? inp.buffer = some f₁) →
    spec.loops.Ancestor r (sched.computeAt f₁.id) → spec.loops.Ancestor r (sched.computeAt f₂.id) →
    ∀ it₁ it₂, scopeItemOf spec.loops r (sched.computeAt f₁.id) f₁.id = some it₁ →
      scopeItemOf spec.loops r (sched.computeAt f₂.id) f₂.id = some it₂ → it₁ ≠ it₂ →
      ∃ idx₁ idx₂, idxOf? (sched.scopeItems r) it₁ = some idx₁ ∧ idxOf? (sched.scopeItems r) it₂ = some idx₂ ∧ idx₁ < idx₂

/-! ### Basic Derived Properties from `ResolvedValid` -/

theorem findBuffer?_eq_some_iff {spec : PipelineSpec} (hnd : (spec.buffers.map (·.sym)).Nodup)
    {v : Var} {b : BufferExpr} : spec.findBuffer? v = some b ↔ b ∈ spec.buffers ∧ b.sym = v :=
  list_find?_eq_some_of_nodup_key (key := BufferExpr.sym) hnd
theorem findFunc?_eq_some_iff {spec : PipelineSpec} (hnd : (spec.funcs.map (·.id)).Nodup)
    {fid : FuncId} {f : Func} : spec.findFunc? fid = some f ↔ f ∈ spec.funcs ∧ f.id = fid :=
  list_find?_eq_some_of_nodup_key (key := Func.id) hnd
theorem findProducer?_eq_some_of_mem {spec : PipelineSpec}
    (hOutNodup : (spec.funcs.flatMap (fun f => f.outputs.map (·.buffer))).Nodup)
    {f : Func} (hf : f ∈ spec.funcs) {o : FuncOutput} (ho : o ∈ f.outputs) : spec.findProducer? o.buffer = some f :=
  go hOutNodup hf
where
  go : ∀ {fs : List Func}, (fs.flatMap (fun g => g.outputs.map (·.buffer))).Nodup → f ∈ fs →
      fs.find? (fun g => g.outputs.any (fun o' => o'.buffer == o.buffer)) = some f
  | [], _, hf => nomatch hf
  | g :: gs, hnd, hf => by
    simp only [List.flatMap_cons, List.nodup_append, List.find?_cons] at hnd ⊢
    rcases List.mem_cons.mp hf with rfl | hf'
    · have hT : f.outputs.any (fun o' => o'.buffer == o.buffer) = true := List.any_eq_true.mpr ⟨o, ho, beq_self_eq_true _⟩; rw [hT]
    · have hF : g.outputs.any (fun o' => o'.buffer == o.buffer) = false := List.any_eq_false.mpr fun o' ho' heq =>
        hnd.2.2 o'.buffer (List.mem_map.mpr ⟨o', ho', rfl⟩) o.buffer (List.mem_flatMap.mpr ⟨f, hf', List.mem_map.mpr ⟨o, ho, rfl⟩⟩) (beq_iff_eq.mp heq)
      rw [hF]; exact go hnd.2.1 hf'
theorem findProducer?_some_iff {spec : PipelineSpec}
    (hOutNodup : (spec.funcs.flatMap (fun f => f.outputs.map (·.buffer))).Nodup)
    {v : Var} {f : Func} : spec.findProducer? v = some f ↔ f ∈ spec.funcs ∧ ∃ o ∈ f.outputs, o.buffer = v := by
  refine ⟨fun h => ?_, fun ⟨hf, o, ho, hEq⟩ => hEq ▸ findProducer?_eq_some_of_mem hOutNodup hf ho⟩
  unfold PipelineSpec.findProducer? at h; have hpred := List.find?_some h
  obtain ⟨o, ho, heq⟩ := List.any_eq_true.mp hpred; exact ⟨List.mem_of_find?_eq_some h, o, ho, beq_iff_eq.mp heq⟩

local macro "unopt " h:ident " : " e:term " => " x:ident ", " hx:ident : tactic =>
  `(tactic| (
    have ⟨$x:ident, $hx:ident⟩ : ∃ v, $e = Option.some v := by
      cases hSplit__ : $e with | none => simp [hSplit__] at $h:ident | some v => exact ⟨v, rfl⟩
    simp only [$hx:term] at $h:ident))
local macro "simp_b" loc:(Lean.Parser.Tactic.location)? : tactic =>
  `(tactic| simp only [Bool.and_eq_true, Bool.or_eq_true, Bool.not_eq_true', Bool.and_eq_false_iff,
      Bool.or_eq_false_iff, decide_eq_true_eq, decide_eq_false_iff_not, beq_iff_eq, beq_eq_false_iff_ne, bne_iff_ne] $[$loc]?)

theorem resolvedValidBool_imp_valid {spec : PipelineSpec} {sched : ResolvedSchedule}
    (h : resolvedValidBool spec sched = true) : ResolvedValid spec sched := by
  unfold resolvedValidBool at h; simp only [Bool.and_eq_true] at h
  rcases h with ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨hTreeB, hBaseB⟩, hNextB⟩, hLoopVarB⟩, hExtNd⟩, hBufNd⟩, hFuncNd⟩,
    hOutNd⟩, hInVal⟩, hOutVal⟩, hBufDisj⟩, hLetsP⟩, hExtPure⟩, hOutSink⟩, hFuncsVal⟩, hOrdNd⟩, hOrdLen⟩,
    hOrdMem⟩, hOrdDep⟩, hFScopes⟩, hStoreB⟩, hCrops0⟩, hCropsR⟩, hScopesR⟩
  have hTree := (LoopNest.treeWellFormedBool_iff spec.loops).mp hTreeB
  have hAncIff := fun {anc desc} (hsz : desc < spec.loops.size) => LoopNest.isAncestor_iff_Ancestor hTree (anc := anc) hsz
  have hMemAllOut : ∀ v, v ∈ spec.funcs.flatMap (fun f => f.outputs.map (·.buffer)) ↔ ∃ f ∈ spec.funcs, ∃ o ∈ f.outputs, o.buffer = v :=
    fun v => by simp [List.mem_flatMap, List.mem_map]
  have hFScopes' : ∀ f ∈ spec.funcs, sched.defScope f.id < spec.loops.size ∧ sched.computeAt f.id < spec.loops.size ∧
      spec.loops.Ancestor (sched.defScope f.id) (sched.computeAt f.id) := fun f hf => by
    have h1 := list_all_mem hFScopes hf; simp_b at h1; exact ⟨h1.1.1, h1.1.2, (hAncIff h1.1.2).mp h1.2⟩
  have hFn := fun {f} (hf : f ∈ spec.funcs) => by have h1 := list_all_mem hFuncsVal hf; simp only [Bool.and_eq_true] at h1; exact h1
  have hCopy := fun {f copyOp isPadded} (hf : f ∈ spec.funcs) (hk : f.kind = .copy copyOp isPadded) => by
    have hc := (hFn hf).2; rw [hk] at hc; simp only [Bool.and_eq_true] at hc; exact hc
  have hCrop := fun {r} (hr1 : 1 ≤ r) (hrLt : r < spec.loops.size) => by
    have hidx : r - 1 < spec.loops.loops.length := by unfold LoopNest.size at hrLt; omega
    have h1 := list_all_mem hCropsR (List.mem_range.mpr hidx); rw [Nat.sub_add_cancel hr1] at h1; simp only [Bool.and_eq_true] at h1; exact h1
  have hParLt := fun {r} (hr1 : 1 ≤ r) (hrLt : r < spec.loops.size) => Nat.lt_trans (LoopNest.parentOf_lt hTree (Nat.ne_of_gt hr1) hrLt) hrLt
  have hSc := fun {r} (hr : r < spec.loops.size) => by have h1 := list_all_mem hScopesR (List.mem_range.mpr hr); simp only [Bool.and_eq_true] at h1; exact h1
  refine {
    tree_wf := hTree, baseVarId_eq := beq_iff_eq.mp hBaseB, nextVarId_eq := beq_iff_eq.mp hNextB
    loopVar_eq := fun r hr => beq_iff_eq.mp (list_all_mem hLoopVarB (List.mem_range.mpr hr))
    ext_nodup := (listNodupBool_iff _).mp hExtNd, buf_syms_nodup := (listNodupBool_iff _).mp hBufNd
    func_ids_nodup := (listNodupBool_iff _).mp hFuncNd, all_out_bufs_nodup := (listNodupBool_iff _).mp hOutNd
    inputs_valid := fun v hv => by
      have h1 := list_all_mem hInVal hv; unopt h1 : spec.findBuffer? v => b, hfb; simp_b at h1
      exact ⟨b, hfb, h1.1, fun f hf o ho heq => h1.2 ((hMemAllOut v).mpr ⟨f, hf, o, ho, heq⟩)⟩
    outputs_valid := fun v hv => by
      have h1 := list_all_mem hOutVal hv; unopt h1 : spec.findBuffer? v => b, hfb; simp_b at h1; exact ⟨b, hfb, h1.1, (hMemAllOut v).mp h1.2⟩
    buffers_disjoint_args_lets := fun b hb => by
      have h1 := list_all_mem hBufDisj hb; simp_b at h1; exact ⟨h1.1.1, h1.1.2, fun hc f hf o ho heq => h1.2 hc ((hMemAllOut b.sym).mpr ⟨f, hf, o, ho, heq⟩)⟩
    lets_pure := fun p hp => list_all_mem hLetsP hp
    ext_buf_exprs_pure := fun v hv b hfb => by
      have h1 := list_all_mem hExtPure hv; simp only [hfb, Bool.and_eq_true] at h1
      refine ⟨h1.1, fun de hde => by
        have h2 := list_all_mem h1.2 hde; simp only [Bool.and_eq_true] at h2
        exact ⟨fun _ he => by rw [he] at h2; exact h2.1.1.1, fun _ he => by rw [he] at h2; exact h2.1.1.2,
               fun _ he => by rw [he] at h2; exact h2.1.2, fun _ he => by rw [he] at h2; exact h2.2⟩⟩
    outputs_sinks := fun f hf inp hinp => by simpa using list_all_mem (list_all_mem hOutSink hf) hinp
    funcs_outputs_nonempty := fun f hf => List.isEmpty_eq_false_iff.mp (by simpa using (hFn hf).1.1.1.1)
    funcs_inputs_valid := fun f hf inp hinp => by
      have h2 := list_all_mem (hFn hf).1.1.1.2 hinp; unopt h2 : spec.findBuffer? inp.buffer => b, hfb; simp_b at h2
      refine ⟨b, hfb, h2.1.1.1.1, fun hNotIn hCNone => ?_, fun cb hcb d hd => by
          have hConst := h2.1.1.2; rw [hcb] at hConst; have hD := list_all_mem hConst (List.mem_range.mpr hd); simp_b at hD; exact hD,
        h2.1.2, h2.2.elim (fun h => h.elim Or.inl (Or.inr ∘ Or.inl)) (Or.inr ∘ Or.inr ∘ (hMemAllOut inp.buffer).mp)⟩
      rcases h2.1.1.1.2 with (hIn | hC) | hEq
      · exact absurd hIn hNotIn
      · cases hc : b.constant <;> simp [hc] at hC hCNone
      · exact hEq
    call_inputs_plain := fun f hf _ _ _ hkind inp hinp => by
      have hc := (hFn hf).2; rw [hkind] at hc; have h2 := list_all_mem hc hinp; simp only [Bool.and_eq_true] at h2; exact ⟨h2.1.1, h2.1.2, h2.2⟩
    funcs_outputs_valid := fun f hf o ho => by
      have h2 := list_all_mem (hFn hf).1.1.2 ho; unopt h2 : spec.findBuffer? o.buffer => b, hfb; simp_b at h2
      refine ⟨b, hfb, (listNodupBool_iff _).mp h2.1.1.1, fun dv hdv => by have h3 := list_all_mem h2.1.1.2 hdv; simp_b at h3; exact ⟨h3.1.1, h3.1.2, h3.2⟩,
        h2.1.2, fun inp hinp => by have h3 := list_all_mem h2.2 hinp; simp_b at h3; exact ⟨h3.1.1, h3.1.2, fun d hd => by simpa using list_all_mem h3.2 (List.mem_range.mpr hd)⟩⟩
    funcs_dims_homog := fun f hf o₁ ho₁ o₂ ho₂ v hv => by simpa using list_all_mem (list_all_mem (list_all_mem (hFn hf).1.2 ho₁) ho₂) hv
    copy_struct := fun f hf _ _ hkind => by
      have ⟨⟨⟨hLen, hPts⟩, _⟩, hPadB⟩ := hCopy hf hkind
      refine ⟨beq_iff_eq.mp hLen, fun inp hinp iv hiv => by
          have hp := list_all_mem (list_all_mem hPts hinp) hiv; rcases iv with ⟨_ | e₁, _ | e₂⟩ <;> simp only [isPointInterval, Bool.false_eq_true] at hp
          exact ⟨e₁, rfl, congrArg some (exprBeq_eq_true_imp hp).symm⟩,
        fun hPad => ?_, fun hUnpad o db houts hExt hdb => by simp only [hUnpad, Bool.false_eq_true, ↓reduceIte, Bool.and_eq_true, houts, hExt, hdb] at hPadB; exact hPadB.2⟩
      simp only [hPad, ↓reduceIte] at hPadB
      rcases hinps : f.inputs with _ | ⟨srcInp, _ | ⟨padInp, _ | _⟩⟩ <;> simp only [hinps, Bool.false_eq_true] at hPadB
      rcases houts : f.outputs with _ | ⟨o, _ | _⟩ <;> simp only [houts, Bool.false_eq_true, Bool.and_eq_true] at hPadB
      have hPbDb := hPadB.2; unopt hPbDb : spec.findBuffer? padInp.buffer => pb, hpb; unopt hPbDb : spec.findBuffer? o.buffer => db, hdb
      exact ⟨srcInp, padInp, o, pb, db, rfl, rfl, hPadB.1.1.1.1.1.1, hPadB.1.1.1.1.1.2, hPadB.1.1.1.1.2, hPadB.1.1.1.2, hPadB.1.1.2, hpb, hdb, decide_eq_true_eq.mp hPbDb⟩
    copy_inCrop_valid := fun f hf _ _ hkind o db houts hdb inp hinp => by
      have ⟨⟨_, hIC⟩, _⟩ := hCopy hf hkind; simp only [houts, hdb] at hIC; have hEdge := list_all_mem hIC hinp
      refine ⟨fun hIn => by simpa [hIn] using hEdge, fun ib cb hfb hcb => ?_⟩
      by_cases hIn : inp.buffer ∈ spec.inputs
      · exact Or.inl (by simpa [hIn] using hEdge)
      · simp only [hIn, ↓reduceIte, hfb, hcb, Bool.or_eq_true] at hEdge
        exact hEdge.imp_right fun hDims d iv hd => by have hD := list_all_mem hDims (mem_zipIdx_iff.mpr hd); simp_b at hD; exact hD
    copy_srcBounds_len := fun f hf _ _ hkind => by
      have ⟨_, hPadB⟩ := hCopy hf hkind
      refine ⟨fun hPad srcInp padInp sb hinps hsb => ?_, fun hUnpad inp hinp sb hsb => by
          simp only [hUnpad, Bool.false_eq_true, ↓reduceIte, Bool.and_eq_true] at hPadB; have hI := list_all_mem hPadB.1 hinp; simp only [hsb, beq_iff_eq] at hI; exact hI⟩
      simp only [hPad, ↓reduceIte, hinps] at hPadB
      rcases houts : f.outputs with _ | ⟨o, _ | _⟩ <;> simp only [houts, Bool.false_eq_true, Bool.and_eq_true] at hPadB
      simp only [hsb, beq_iff_eq] at hPadB; exact hPadB.1.2
    order_nodup := (listNodupBool_iff _).mp hOrdNd, order_len := by simpa [beq_iff_eq] using hOrdLen
    order_mem := fun f hf => by simpa using list_all_mem hOrdMem (List.mem_map.mpr ⟨f, hf, rfl⟩)
    order_dep := fun f₁ _ f₂ hf₂ ⟨inp, hinp, hprod⟩ => by
      have h1 := list_all_mem (list_all_mem hOrdDep hf₂) hinp; simp only [hprod] at h1
      unopt h1 : idxOf? sched.order f₂.id => i₂, hi₂; unopt h1 : idxOf? sched.order f₁.id => i₁, hi₁; exact ⟨i₂, i₁, hi₂, hi₁, decide_eq_true_eq.mp h1⟩
    func_scopes_valid := hFScopes'
    storeAt_ext_zero := fun b hb hExt => by
      have h1 := list_all_mem hStoreB hb; have hcond : (b.sym ∈ spec.inputs || b.sym ∈ spec.outputs || b.constant.isSome) = true := by simp_b; tauto
      simp only [hcond, ↓reduceIte, beq_iff_eq] at h1; exact h1
    storeAt_internal_valid := fun b hb hNotIn hNotOut hNotC f hprod => by
      have h1 := list_all_mem hStoreB hb
      have hcond : (b.sym ∈ spec.inputs || b.sym ∈ spec.outputs || b.constant.isSome) = false := by cases hC : b.constant <;> simp [hC, hNotIn, hNotOut] at hNotC ⊢
      simp only [hcond, Bool.false_eq_true, ↓reduceIte, hprod, Bool.and_eq_true, decide_eq_true_eq] at h1
      refine ⟨h1.1.1, (hAncIff (hFScopes' f (List.mem_of_find?_eq_some hprod)).1).mp h1.1.2, fun g hg ⟨inp, hinp, hbuf⟩ => ?_⟩
      have h2 := list_all_mem h1.2 hg; have hany : g.inputs.any (fun i => i.buffer == b.sym) = true := List.any_eq_true.mpr ⟨inp, hinp, beq_iff_eq.mpr hbuf⟩
      simp only [hany, ↓reduceIte] at h2; exact (hAncIff (hFScopes' g hg).2.1).mp h2
    loopCrops_root := by cases h0 : sched.loopCrops 0 with | nil => rfl | cons _ _ => simp [h0] at hCrops0
    loopCrops_valid := fun r hr1 hrLt => by
      have ⟨⟨⟨hNE, hNd⟩, hAll⟩, _⟩ := hCrop hr1 hrLt
      refine ⟨List.isEmpty_eq_false_iff.mp (by simpa using hNE), (listNodupBool_iff _).mp hNd, fun buf d hmem => ?_⟩
      have h2 := list_all_mem hAll hmem; unopt h2 : spec.findProducer? buf => f, hprod; unopt h2 : spec.findBuffer? buf => b, hfb; simp_b at h2
      refine ⟨f, b, hprod, hfb, h2.1.1.1, (hAncIff (hFScopes' f (List.mem_of_find?_eq_some hprod)).2.1).mp h2.1.1.2, (hAncIff (hParLt hr1 hrLt)).mp h2.1.2,
        fun g hg ⟨inp, hinp, hbuf⟩ hAncG => by
          have h3 := list_all_mem h2.2 hg; have hany : g.inputs.any (fun i => i.buffer == buf) = true := List.any_eq_true.mpr ⟨inp, hinp, beq_iff_eq.mpr hbuf⟩
          simp [hany, (hAncIff (hFScopes' g hg).2.1).mpr hAncG] at h3⟩
    escaping_tiled := fun r hr1 hrLt f hf hAnc o ho hEsc => by
      have h2 := list_all_mem (hCrop hr1 hrLt).2 hf
      simp only [(hAncIff (hFScopes' f hf).2.1).mpr hAnc, Bool.not_true, Bool.false_eq_true, ↓reduceIte] at h2; have h3 := list_all_mem h2 ho
      have hEscB : (o.buffer ∈ spec.outputs || spec.funcs.any (fun g => g.inputs.any (fun inp => inp.buffer == o.buffer) && !spec.loops.isAncestor r (sched.computeAt g.id))) = true := by
        simp only [Bool.or_eq_true, decide_eq_true_eq, List.any_eq_true, Bool.and_eq_true, Bool.not_eq_true']
        exact hEsc.imp_right fun ⟨g, hg, ⟨inp, hinp, hbuf⟩, hNotAnc⟩ => ⟨g, hg, ⟨inp, hinp, beq_iff_eq.mpr hbuf⟩,
          by cases hgb : spec.loops.isAncestor r (sched.computeAt g.id) with | false => rfl | true => exact absurd ((hAncIff (hFScopes' g hg).2.1).mp hgb) hNotAnc⟩
      simp only [hEscB, ↓reduceIte, Bool.and_eq_true] at h3; obtain ⟨⟨_, d'⟩, hmem', hbeq⟩ := List.any_eq_true.mp h3.2
      exact ⟨(hAncIff (hParLt hr1 hrLt)).mp h3.1, d', beq_iff_eq.mp hbeq ▸ hmem'⟩
    loopFuncs_eq := fun r hr => beq_iff_eq.mp (hSc hr).1.1.1.1.1.1, childLoops_eq := fun r hr => beq_iff_eq.mp (hSc hr).1.1.1.1.1.2
    scopeItems_nodup := fun r hr => (listNodupBool_iff _).mp (hSc hr).1.1.1.1.2
    scopeItems_directFunc_iff := fun r hr f hf => by simpa [beq_iff_eq] using congrArg (· = true) (beq_iff_eq.mp (list_all_mem (hSc hr).1.1.1.2 hf))
    scopeItems_childLoop_iff := fun r hr c hc1 hcLt => by
      have h2 := beq_iff_eq.mp (list_all_mem (x := c - 1) (hSc hr).1.1.2 (List.mem_range.mpr (by unfold LoopNest.size at hcLt; omega)))
      rw [Nat.sub_add_cancel hc1] at h2; simpa [beq_iff_eq] using congrArg (· = true) h2
    scopeItems_sound := fun r hr it hit => by
      have h2 := list_all_mem (hSc hr).1.2 hit
      cases it with | directFunc _ => simpa [Bool.and_eq_true, List.mem_map, beq_iff_eq] using h2 | childLoop _ => simp_b at h2; exact ⟨h2.1.1, h2.1.2, h2.2⟩
    scopeItems_dep := fun r hr f₁ hf₁ f₂ hf₂ ⟨inp, hinp, hprod⟩ hAnc1 hAnc2 it₁ it₂ hit₁ hit₂ hne => by
      have h2 := list_all_mem (hSc hr).2 hf₂
      simp only [(hAncIff (hFScopes' f₂ hf₂).2.1).mpr hAnc2, Bool.not_true, Bool.false_eq_true, ↓reduceIte] at h2; have h3 := list_all_mem h2 hinp
      simp only [hprod, (hAncIff (hFScopes' f₁ hf₁).2.1).mpr hAnc1, Bool.not_true, Bool.false_eq_true, ↓reduceIte, hit₁, hit₂, beq_false_of_ne hne] at h3
      unopt h3 : idxOf? (sched.scopeItems r) it₁ => idx₁, hi₁; unopt h3 : idxOf? (sched.scopeItems r) it₂ => idx₂, hi₂
      exact ⟨idx₁, idx₂, hi₁, hi₂, decide_eq_true_eq.mp h3⟩
  }

/-- Main Stage 1 certification theorem: whenever `resolveSchedule spec = .ok sched`, all invariants in `ResolvedValid` hold. -/
theorem resolveSchedule_valid {spec : PipelineSpec} {sched : ResolvedSchedule}
    (h : resolveSchedule spec = .ok sched) : ResolvedValid spec sched := by
  unfold resolveSchedule validateResolved at h; peel_monad at h; obtain ⟨_, _, _, _, _, hval, rfl⟩ := h
  split at hval; · exact resolvedValidBool_imp_valid ‹_›
  · simp at hval

/-! ### Key Derived Freshness & Scope Lemmas -/

theorem resolved_loopVars_fresh {spec : PipelineSpec} {sched : ResolvedSchedule}
    (hv : ResolvedValid spec sched) {r : LoopRef} (hr1 : 1 ≤ r) (hrLt : r < spec.loops.size) :
    sched.baseVarId ≤ (sched.loopVar r).id ∧ (sched.loopVar r).id < sched.nextVarId := by
  rw [hv.loopVar_eq r hrLt, hv.baseVarId_eq, hv.nextVarId_eq]; exact ⟨Nat.add_le_add_left hr1 _, Nat.add_lt_add_left hrLt _⟩
theorem resolved_loopVars_inj {spec : PipelineSpec} {sched : ResolvedSchedule}
    (hv : ResolvedValid spec sched) {r₁ r₂ : LoopRef} (h1 : r₁ < spec.loops.size) (h2 : r₂ < spec.loops.size)
    (heq : sched.loopVar r₁ = sched.loopVar r₂) : r₁ = r₂ := by
  rw [hv.loopVar_eq r₁ h1, hv.loopVar_eq r₂ h2, Var.mk.injEq] at heq; exact Nat.add_left_cancel heq

theorem resolved_order_mem_iff {spec : PipelineSpec} {sched : ResolvedSchedule}
    (hv : ResolvedValid spec sched) (fid : FuncId) : fid ∈ sched.order ↔ ∃ f ∈ spec.funcs, f.id = fid := by
  refine ⟨fun hmem => ?_, fun ⟨f, hf, hEq⟩ => hEq ▸ hv.order_mem f hf⟩; by_contra hnot
  have hNodupLenLe : ∀ {l₁ l₂ : List FuncId}, l₁.Nodup → (∀ x ∈ l₁, x ∈ l₂) → l₁.length ≤ l₂.length := by
    intro l₁; induction l₁ with | nil => intro _ _ _; exact Nat.zero_le _ | cons a rest ih =>
      intro l₂ hnd hs; have ⟨hno, hndR⟩ := List.nodup_cons.mp hnd; have ha := hs a List.mem_cons_self
      have := ih hndR (l₂ := l₂.erase a) fun x hx => (List.mem_erase_of_ne (fun (h : x = a) => hno (h ▸ hx))).mpr (hs x (.tail _ hx))
      have := List.length_erase_of_mem ha; have := List.length_pos_of_mem ha; simp; omega
  have hle := hNodupLenLe (List.nodup_cons.mpr ⟨fun h => let ⟨f, hf, hEq⟩ := List.mem_map.mp h; hnot ⟨f, hf, hEq⟩, hv.func_ids_nodup⟩)
    (fun x hx => (List.mem_cons.mp hx).elim (· ▸ hmem) fun h => let ⟨f, hf, hEq⟩ := List.mem_map.mp h; hEq ▸ hv.order_mem f hf)
  simp [hv.order_len] at hle

theorem resolved_storeAt_encloses_computeAt {spec : PipelineSpec} {sched : ResolvedSchedule}
    (hv : ResolvedValid spec sched) {b : BufferExpr} (hb : b ∈ spec.buffers)
    {f : Func} (hprod : spec.findProducer? b.sym = some f) :
    spec.loops.Ancestor (sched.storeAt b.sym) (sched.computeAt f.id) := by
  have hfMem := List.mem_of_find?_eq_some hprod
  by_cases hExt : b.sym ∈ spec.inputs ∨ b.sym ∈ spec.outputs ∨ b.constant.isSome = true
  · exact hv.storeAt_ext_zero b hb hExt ▸ LoopNest.root_ancestor hv.tree_wf (hv.func_scopes_valid f hfMem).2.1
  · push Not at hExt
    have hCNone : b.constant.isNone = true := by cases hc : b.constant <;> simp [hc] at hExt ⊢
    exact .trans (hv.storeAt_internal_valid b hb hExt.1 hExt.2.1 hCNone f hprod).2.1 (hv.func_scopes_valid f hfMem).2.2

theorem resolved_scopeItemOf_exists {spec : PipelineSpec} {sched : ResolvedSchedule}
    (hv : ResolvedValid spec sched) {r : LoopRef} {f : Func} (hf : f ∈ spec.funcs)
    (hAnc : spec.loops.Ancestor r (sched.computeAt f.id)) :
    ∃ it, scopeItemOf spec.loops r (sched.computeAt f.id) f.id = some it ∧ it ∈ sched.scopeItems r := by
  have hcompLt := (hv.func_scopes_valid f hf).2.1; have hrLt := LoopNest.Ancestor_lt_size hv.tree_wf hcompLt hAnc
  unfold scopeItemOf; by_cases hEq : sched.computeAt f.id = r
  · exact ⟨.directFunc f.id, by simp [hEq], (hv.scopeItems_directFunc_iff r hrLt f hf).mpr hEq⟩
  · obtain ⟨c, hc, hc0, hcLt, hcp, _⟩ := LoopNest.directChildOf_exists hv.tree_wf hcompLt (Ne.symm hEq) hAnc
    exact ⟨.childLoop c, by simp [beq_false_of_ne hEq, hc], (hv.scopeItems_childLoop_iff r hrLt c (Nat.pos_of_ne_zero hc0) hcLt).mpr hcp⟩

end Slinky.Builder
