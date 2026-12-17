/-
Forest acyclicity, mapChildBoxToParent lemmas, affine copy-axis specs, and permutation/slice helpers.
-/

module

public import Slinky.Builder.Alias.Valid
public import Slinky.Builder.Analyze.RootBounds

@[expose] public section

namespace Slinky.Builder

/-! ### Section 8: Acyclicity, Transform Analysis & `aliasCopies_valid` Proofs -/

theorem proveBoxSubset_boxEvalCovers_any {fnEnv : PureExprEnv} {ρ : Env}
    {boxA boxB : BoxExpr}
    (hSA : BoxSafe (fun _ => True) boxA) (hSB : BoxSafe (fun _ => True) boxB)
    (hP : proveBoxSubset boxA boxB = true) :
    BoxEvalCovers fnEnv ρ boxA boxB := by
  intro eA eB hA hB c hcA d loB? hiB? hdB
  have hdLtB : d < boxB.length := by have := (List.getElem?_eq_some_iff.mp hdB).1; have := (evalPureBox_getElem?_ok hB).1; omega
  obtain ⟨oiB, hGetEB, hEvB⟩ := (evalPureBox_getElem?_ok hB).2 d boxB[d] (List.getElem?_eq_getElem hdLtB)
  rw [hdB, Option.some.injEq] at hGetEB; subst hGetEB
  have hSubD := List.all_eq_true.mp hP (boxB[d], d) (List.mem_iff_getElem.mpr ⟨d, by simp [hdLtB], by simp [List.getElem_zipIdx]⟩)
  cases hGA : boxA[d]? with
  | none =>
    simp only [hGA, Bool.and_eq_true, Option.isNone_iff_eq_none] at hSubD
    have hIvB := (evalPureInterval_iff fnEnv ρ boxB[d] loB? hiB?).mp hEvB
    rw [hSubD.1, hSubD.2] at hIvB; cases loB? <;> cases hiB? <;> simp [OptEndpointEval] at hIvB ⊢
  | some ivA =>
    simp only [hGA] at hSubD; obtain ⟨oiA, hGetEA, hEvA⟩ := (evalPureBox_getElem?_ok hA).2 d ivA hGA
    have hcD := hcA d oiA.1 oiA.2 hGetEA
    rcases proveIntervalSubset_sound (hSA _ (List.mem_of_getElem? hGA)) (hSB _ (List.getElem_mem hdLtB)) hSubD hEvA hEvB with
      ⟨loA, hiA, h1, h2, _⟩ | ⟨hLo, hHi⟩
    · have := le_trans (hcD.1 loA h1) (hcD.2 hiA h2); omega
    · exact ⟨fun _ h => let ⟨_, h1, h2⟩ := hLo _ h; le_trans h2 (hcD.1 _ h1),
             fun _ h => let ⟨_, h1, h2⟩ := hHi _ h; le_trans (hcD.2 _ h1) h2⟩

theorem proveBoxSubset_boxEvalCovers {fnEnv : PureExprEnv} {ρ : Env}
    {boxA boxB : BoxExpr}
    (hSA : BoxSafe (fun _ => True) boxA) (hSB : BoxSafe (fun _ => True) boxB)
    (hLen : boxB.length ≤ boxA.length)
    (hP : proveBoxSubset boxA boxB = true) :
    BoxEvalCovers fnEnv ρ boxA boxB :=
  let _ := hLen; proveBoxSubset_boxEvalCovers_any hSA hSB hP

theorem boxUnion_boxEvalCovers_left {fnEnv : PureExprEnv} {ρ : Env}
    {a b : BoxExpr} (hLen : a.length = b.length)
    (haB : isBoundedBox a = true) (hbB : isBoundedBox b = true)
    (haS : BoxSafe (fun _ => True) a) (hbS : BoxSafe (fun _ => True) b) :
    BoxEvalCovers fnEnv ρ a (boxUnion a b) := fun _ _ ha hu c hc => by
  obtain ⟨_, _, hva, _, hL, _⟩ := evalPureBox_boxUnion_inv hLen haB hbB haS hbS hu
  rw [ha, Except.ok.injEq] at hva; subst hva; exact hL c hc

theorem boxUnion_boxEvalCovers_right {fnEnv : PureExprEnv} {ρ : Env}
    {a b : BoxExpr} (hLen : a.length = b.length)
    (haB : isBoundedBox a = true) (hbB : isBoundedBox b = true)
    (haS : BoxSafe (fun _ => True) a) (hbS : BoxSafe (fun _ => True) b) :
    BoxEvalCovers fnEnv ρ b (boxUnion a b) := fun _ _ hb hu c hc => by
  obtain ⟨_, _, _, hvb, _, hR⟩ := evalPureBox_boxUnion_inv hLen haB hbB haS hbS hu
  rw [hb, Except.ok.injEq] at hvb; subst hvb; exact hR c hc

/-! #### Forest Graph & Acyclicity Lemmas -/

private theorem nodup_length_le_of_subset {α : Type} [BEq α] [LawfulBEq α] :
    ∀ {l₁ l₂ : List α}, l₁.Nodup → (∀ x ∈ l₁, x ∈ l₂) → l₁.length ≤ l₂.length
  | [], _, _, _ => Nat.zero_le _
  | a :: r, l₂, hnd, hsub => by
    simp only [List.nodup_cons] at hnd; have ha : a ∈ l₂ := hsub a List.mem_cons_self
    have h1 := nodup_length_le_of_subset hnd.2 (l₂ := l₂.erase a) fun x hx =>
      (List.mem_erase_of_ne (fun hEq : x = a => hnd.1 (hEq ▸ hx))).mpr (hsub x (List.mem_cons_of_mem _ hx))
    have := List.length_erase_of_mem ha; have := List.length_pos_of_mem ha; simp only [List.length_cons]; omega

private theorem mem_zipIdx_getElem? {α : Type} {xs : List α} {a : α} {k : Nat}
    (h : (a, k) ∈ xs.zipIdx) : k < xs.length ∧ xs[k]? = some a := by
  obtain ⟨i, hi, hgi⟩ := List.getElem_of_mem h
  simp only [List.length_zipIdx] at hi; rw [List.getElem_zipIdx, Prod.mk.injEq] at hgi
  rcases hgi with ⟨rfl, hEq⟩; simp at hEq; subst hEq; exact ⟨hi, List.getElem?_eq_getElem hi⟩

/-- Well-founded acyclicity witness for an `AliasForest`. -/
def ForestAcyclic (af : AliasForest) : Prop :=
  (af.parentOf.map Prod.fst).Nodup ∧
  ∃ rank : Var → Nat, ∀ c p tr, (c, p, tr) ∈ af.parentOf → rank p < rank c

theorem parentOf?_eq_some_iff {af : AliasForest} (hNd : (af.parentOf.map Prod.fst).Nodup)
    {c p : Var} {tr : AliasTransform} :
    af.parentOf? c = some (p, tr) ↔ (c, p, tr) ∈ af.parentOf := by
  simp only [AliasForest.parentOf?, Option.map_eq_some_iff, list_find?_eq_some_of_nodup_key hNd]
  exact ⟨fun ⟨⟨_, _, _⟩, ⟨hm, rfl⟩, rfl⟩ => hm, fun hm => ⟨(c, p, tr), ⟨hm, rfl⟩, rfl⟩⟩

theorem parentOf?_eq_none_iff {af : AliasForest} {c : Var} :
    af.parentOf? c = none ↔ ∀ p tr, (c, p, tr) ∉ af.parentOf := by
  simp only [AliasForest.parentOf?, Option.map_eq_none_iff, List.find?_eq_none, beq_iff_eq]
  exact ⟨fun h p tr hm => h (c, p, tr) hm rfl, fun h ⟨_, p, tr⟩ hm hEq => h p tr (hEq ▸ hm)⟩

theorem forest_path_bound {af : AliasForest} (hA : ForestAcyclic af) :
    ∀ (k : Nat) (v : Var), af.parentOf.length < k →
      ∃ n ≤ af.parentOf.length,
        af.findRootFuel k v = af.findRootFuel n v ∧
        af.parentOf? (af.findRootFuel n v) = none ∧
        af.aliasDepthFuel k v = af.aliasDepthFuel n v ∧
        af.aliasDepthFuel n v ≤ n := by
  rcases hA with ⟨hNd, rank, hRank⟩
  suffices ∀ (n : Nat) (v : Var) (seen : List Var),
      seen.Nodup → (∀ u ∈ seen, rank v < rank u) → (∀ u ∈ seen, u ∈ af.parentOf.map Prod.fst) →
      n + seen.length > af.parentOf.length →
      ∃ m ≤ af.parentOf.length - seen.length,
        af.findRootFuel n v = af.findRootFuel m v ∧ af.parentOf? (af.findRootFuel m v) = none ∧
        af.aliasDepthFuel n v = af.aliasDepthFuel m v ∧ af.aliasDepthFuel m v ≤ m from
    fun k v hk => by simpa using this k v [] List.nodup_nil (by simp) (by simp) (by simpa using hk)
  intro n; induction n with
  | zero => intro _ _ hNdS _ hSub hGt; have := nodup_length_le_of_subset hNdS hSub; simp only [List.length_map] at this; omega
  | succ n' ih =>
    intro v seen hNdS hRk hSub hGt
    cases hP : af.parentOf? v with
    | none => exact ⟨0, Nat.zero_le _, by simp [AliasForest.findRootFuel, AliasForest.aliasDepthFuel, hP]⟩
    | some pr =>
      rcases pr with ⟨p, tr⟩
      have hMem := (parentOf?_eq_some_iff hNd).mp hP; have hRkP := hRank v p tr hMem
      have hNdS' : (v :: seen).Nodup := List.nodup_cons.mpr ⟨fun hm => by have := hRk v hm; omega, hNdS⟩
      have hSub' : ∀ u ∈ v :: seen, u ∈ af.parentOf.map Prod.fst := fun u hu =>
        (List.mem_cons.mp hu).elim (· ▸ List.mem_map.mpr ⟨(v, p, tr), hMem, rfl⟩) (hSub u)
      obtain ⟨m, hmLe, hR, hRN, hD, hDLe⟩ := ih p (v :: seen) hNdS'
        (fun u hu => (List.mem_cons.mp hu).elim (· ▸ hRkP) (fun h => Nat.lt_trans hRkP (hRk u h))) hSub' (by simp; omega)
      have := nodup_length_le_of_subset hNdS' hSub'; simp only [List.length_map, List.length_cons] at this hmLe
      exact ⟨m + 1, by omega, by simp [AliasForest.findRootFuel, hP, hR], by simpa [AliasForest.findRootFuel, hP] using hRN,
        by simp [AliasForest.aliasDepthFuel, hP, hD], by simp [AliasForest.aliasDepthFuel, hP]; omega⟩

theorem findRootFuel_stable {af : AliasForest} :
    ∀ {m k : Nat} {v : Var},
      af.parentOf? (af.findRootFuel m v) = none →
      m ≤ k →
      af.findRootFuel k v = af.findRootFuel m v ∧
      af.aliasDepthFuel k v = af.aliasDepthFuel m v
  | 0, k, _, hNone, _ => by cases k <;> simp_all [AliasForest.findRootFuel, AliasForest.aliasDepthFuel]
  | _ + 1, 0, _, _, _ => by omega
  | _ + 1, _ + 1, v, hNone, hle => by
    cases hP : af.parentOf? v with
    | none => simp [AliasForest.findRootFuel, AliasForest.aliasDepthFuel, hP]
    | some _ =>
      simp only [AliasForest.findRootFuel, hP] at hNone
      obtain ⟨hR, hD⟩ := findRootFuel_stable hNone (Nat.le_of_succ_le_succ hle)
      simp [AliasForest.findRootFuel, AliasForest.aliasDepthFuel, hP, hR, hD]

private theorem chainIsDiagonalFuel_eq_of_root {af : AliasForest} :
    ∀ {m k₁ k₂ : Nat} {u : Var},
      af.parentOf? (af.findRootFuel m u) = none → m < k₁ → m < k₂ →
      af.chainIsDiagonalFuel k₁ u = af.chainIsDiagonalFuel k₂ u
  | _, 0, _, _, _, _, _ | _, _, 0, _, _, _, _ => by omega
  | 0, _ + 1, _ + 1, _, hN, _, _ => by simp_all [AliasForest.findRootFuel, AliasForest.chainIsDiagonalFuel]
  | m + 1, k₁ + 1, k₂ + 1, u, hN, hk1, hk2 => by
    cases hPu : af.parentOf? u with
    | none => simp [AliasForest.chainIsDiagonalFuel, hPu]
    | some pr =>
      simp only [AliasForest.findRootFuel, AliasForest.chainIsDiagonalFuel, hPu] at hN ⊢
      cases pr.2.emitKind <;> simp [chainIsDiagonalFuel_eq_of_root hN (Nat.lt_of_succ_lt_succ hk1) (Nat.lt_of_succ_lt_succ hk2)]

private theorem chainIsDiagonalFuel_stable {af : AliasForest} (hA : ForestAcyclic af)
    {k : Nat} (v : Var) (hk : af.parentOf.length < k) :
    af.chainIsDiagonalFuel k v = af.chainIsDiagonal v := by
  obtain ⟨_, _, _, hNone, _, _⟩ := forest_path_bound hA k v hk
  exact chainIsDiagonalFuel_eq_of_root hNone (by omega) (by omega)

theorem forestAcyclic_props {af : AliasForest} (hA : ForestAcyclic af) :
    (∀ v, af.parentOf? (af.findRoot v) = none) ∧
    (∀ c p tr, (c, p, tr) ∈ af.parentOf →
      af.findRoot c = af.findRoot p ∧ af.aliasDepth p < af.aliasDepth c) ∧
    (∀ k v, af.parentOf.length < k →
      af.findRootFuel k v = af.findRoot v ∧ af.aliasDepthFuel k v = af.aliasDepth v) := by
  have hStab : ∀ k v, af.parentOf.length < k →
      af.findRootFuel k v = af.findRoot v ∧ af.aliasDepthFuel k v = af.aliasDepth v := fun k v hk => by
    obtain ⟨m, hmLe, hR1, hNone, hD1, _⟩ := forest_path_bound hA k v hk
    have h2 := findRootFuel_stable hNone (Nat.le_trans hmLe (Nat.le_succ _))
    exact ⟨hR1.trans h2.1.symm, hD1.trans h2.2.symm⟩
  refine ⟨fun v => by obtain ⟨_, _, hR1, hNone, _, _⟩ := forest_path_bound hA _ v (Nat.lt_succ_self _); exact show af.parentOf? (af.findRootFuel _ v) = none by rw [hR1]; exact hNone,
    fun c p tr hMem => ?_, hStab⟩
  have hP := (parentOf?_eq_some_iff hA.1).mpr hMem
  have h2 := hStab (af.parentOf.length + 2) c (by omega)
  refine ⟨by rw [← h2.1]; simp only [AliasForest.findRootFuel, hP]; rfl, ?_⟩
  have h2d := h2.2; unfold AliasForest.aliasDepth at h2d ⊢; rw [← h2d]; simp only [AliasForest.aliasDepthFuel, hP]; omega

theorem findRoot_of_parentOf?_none {af : AliasForest} {v : Var}
    (h : af.parentOf? v = none) : af.findRoot v = v := by
  simp [AliasForest.findRoot, AliasForest.findRootFuel, h]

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
  have hRootChild := findRoot_of_parentOf?_none hUnal
  have hProps := forestAcyclic_props hA; rcases hA with ⟨hNd, rank, hRank⟩
  have hA' : ForestAcyclic af' := by
    refine ⟨List.nodup_cons.mpr ⟨fun hm => by obtain ⟨⟨_, p', tr'⟩, hM, rfl⟩ := List.mem_map.mp hm; exact (parentOf?_eq_none_iff.mp hUnal) p' tr' hM, hNd⟩,
      fun v => if af.findRoot v == child then rank v + (rank parent + 1) else rank v, fun c p t hMem => ?_⟩
    rcases List.mem_cons.mp hMem with hEq | hOld
    · rcases Prod.mk.inj hEq with ⟨rfl, h2⟩; rcases Prod.mk.inj h2 with ⟨rfl, rfl⟩
      have hParNe : (af.findRoot p == c) = false := beq_false_of_ne fun h => hDiff (hRootChild.trans h.symm)
      simp only [hRootChild, beq_self_eq_true, ↓reduceIte, hParNe, Bool.false_eq_true]; omega
    · dsimp only; rw [(hProps.2.1 c p t hOld).1]; have := hRank c p t hOld; split <;> omega
  have hProps' := forestAcyclic_props hA'
  have hStepUnch : ∀ (fuel : Nat) (v : Var), af.findRoot v ≠ child →
      af'.findRootFuel fuel v = af.findRootFuel fuel v ∧ af'.chainIsDiagonalFuel fuel v = af.chainIsDiagonalFuel fuel v :=
    let rec goUnch : ∀ fuel v, af.findRoot v ≠ child → _
      | 0, _, _ => ⟨rfl, rfl⟩
      | f + 1, v, hNe => by
        have hParEq : af'.parentOf? v = af.parentOf? v := by simp [af', AliasForest.parentOf?, beq_false_of_ne (fun h : child = v => hNe (h ▸ hRootChild))]
        cases hP : af.parentOf? v with
        | none => simp [AliasForest.findRootFuel, AliasForest.chainIsDiagonalFuel, hParEq, hP]
        | some pr =>
          obtain ⟨hR, hD⟩ := goUnch f pr.1 ((hProps.2.1 v pr.1 pr.2 ((parentOf?_eq_some_iff hNd).mp hP)).1 ▸ hNe)
          simp only [AliasForest.findRootFuel, AliasForest.chainIsDiagonalFuel, hParEq, hP, hR]; cases pr.2.emitKind <;> simp [hD]
    goUnch
  have hUnch : ∀ v, af.findRoot v ≠ child → af'.findRoot v = af.findRoot v ∧ af'.chainIsDiagonal v = af.chainIsDiagonal v := fun v hNe =>
    let hS := hStepUnch (af'.parentOf.length + 1) v hNe
    ⟨hS.1.trans (hProps.2.2 _ v (by dsimp [af']; omega)).1, hS.2.trans (chainIsDiagonalFuel_stable ⟨hNd, rank, hRank⟩ v (by dsimp [af']; omega))⟩
  have hSubtree : ∀ (fuel : Nat) (u : Var), af.findRootFuel fuel u = child → af'.findRoot u = af'.findRoot child :=
    let rec goSub : ∀ fuel u, af.findRootFuel fuel u = child → af'.findRoot u = af'.findRoot child
      | 0, _, h => by simpa [AliasForest.findRootFuel] using congrArg af'.findRoot h
      | f + 1, u, h => by
        simp only [AliasForest.findRootFuel] at h
        cases hPu : af.parentOf? u with
        | none => simp only [hPu] at h; rw [h]
        | some pr => simp only [hPu] at h; rw [(hProps'.2.1 u pr.1 pr.2 (List.mem_cons_of_mem _ ((parentOf?_eq_some_iff hNd).mp hPu))).1, goSub f pr.1 h]
    goSub
  refine ⟨hA', fun v => ?_, hUnch⟩
  by_cases hEq : af.findRoot v = child
  · simp only [hEq, beq_self_eq_true, ↓reduceIte]
    rw [hSubtree _ v hEq, (hProps'.2.1 child parent tr List.mem_cons_self).1, (hUnch parent (fun h => hDiff (hRootChild.trans h.symm))).1]
  · simp only [beq_false_of_ne hEq, Bool.false_eq_true, ↓reduceIte]; exact (hUnch v hEq).1

/-- `chainIsDiagonal` on a new edge `(child, parent, tr)` is `true` iff `parent`'s chain is
    diagonal and `tr.emitKind` is `.cropOnly` or `.shiftedMakeBuffer`. -/
theorem chainIsDiagonal_step {af : AliasForest} (hA : ForestAcyclic af)
    {c p : Var} {tr : AliasTransform} (hMem : (c, p, tr) ∈ af.parentOf) :
    af.chainIsDiagonal c =
      match tr.emitKind with
      | .cropOnly _ | .shiftedMakeBuffer _ _ => af.chainIsDiagonal p
      | .sliceView _ | .transposeView _ _ => false := by
  rw [← chainIsDiagonalFuel_stable hA c (by omega : af.parentOf.length < af.parentOf.length + 2)]
  simp only [AliasForest.chainIsDiagonalFuel, (parentOf?_eq_some_iff hA.1).mpr hMem]
  cases tr.emitKind <;> rfl

/-! #### `mapChildBoxToParent` Structural & Evaluation Lemmas -/

private theorem mem_mapChildBoxToParent_go {childBox : BoxExpr} :
    ∀ {n ci : Nat} {sl : List (Option Expr)} {iv : IntervalExpr},
      iv ∈ mapChildBoxToParent.go childBox n sl ci →
      (∃ j, (sl.length ≤ n → j + sl.countP Option.isSome < ci + n) ∧ iv = childBox.getD j IntervalExpr.all) ∨
      (∃ se, some se ∈ sl ∧ iv = IntervalExpr.point se)
  | 0, _, _, _, hiv => by simp [mapChildBoxToParent.go] at hiv
  | _ + 1, ci, sl, _, hiv => by
    rcases sl with _ | ⟨e?, rest⟩
    · simp only [mapChildBoxToParent.go, List.mem_cons] at hiv
      exact hiv.elim (fun h => Or.inl ⟨ci, fun _ => by simp, h⟩) fun hR =>
        (mem_mapChildBoxToParent_go hR).imp (fun ⟨j, hj, h⟩ => ⟨j, fun _ => by have := hj (Nat.zero_le _); simp at this ⊢; omega, h⟩) (fun ⟨_, hm, _⟩ => by simp at hm)
    · rcases e? with _ | se <;> simp only [mapChildBoxToParent.go, List.mem_cons] at hiv <;>
        refine hiv.elim (fun h => ?_) fun hR => (mem_mapChildBoxToParent_go hR).imp (fun ⟨j, hj, h⟩ => ⟨j, fun hle => by have := hj (by simp at hle; omega); simp; omega, h⟩) (fun ⟨s, hm, h⟩ => ⟨s, List.mem_cons_of_mem _ hm, h⟩)
      · exact Or.inl ⟨ci, fun hle => by have := List.countP_le_length (l := rest) (p := Option.isSome); simp at hle ⊢; omega, h⟩
      · exact Or.inr ⟨se, List.mem_cons_self, h⟩

theorem mapChildBoxToParent_length (tr : AliasTransform) (childBox : BoxExpr) (parentRank : Nat)
    (hLen : match tr.emitKind with | .cropOnly _ => parentRank ≤ childBox.length | _ => True) :
    (mapChildBoxToParent tr childBox parentRank).length = parentRank := by
  unfold mapChildBoxToParent
  cases hk : tr.emitKind with
  | cropOnly _ => rw [hk] at hLen; simp [hLen]
  | sliceView slices =>
    let rec go : ∀ n ci sl, (mapChildBoxToParent.go childBox n sl ci).length = n
      | 0, _, _ => rfl
      | _ + 1, ci, sl => by rcases sl with _ | ⟨_ | _, _⟩ <;> simp [mapChildBoxToParent.go, go]
    exact go parentRank 0 slices
  | transposeView _ _ | shiftedMakeBuffer _ _ => simp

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
    rw [List.getD_eq_getElem?_getD]; cases h : childBox[ci]? with
    | none => exact ⟨fun _ hm => by simp [IntervalExpr.all] at hm, fun _ hm => by simp [IntervalExpr.all] at hm⟩
    | some _ => exact hCB _ (List.mem_of_getElem? h)
  have hConst0 : ExprSafe P (.const 0) := ⟨rfl, rfl, fun _ h => by simp [exprMentionsVar] at h⟩
  have hPtSafe : ∀ {e}, ExprSafe P e → IntervalSafe P (IntervalExpr.point e) := fun h =>
    ⟨fun _ he => by simp [IntervalExpr.point] at he; subst he; exact h, fun _ he => by simp [IntervalExpr.point] at he; subst he; exact h⟩
  unfold mapChildBoxToParent; cases hk : tr.emitKind with
  | cropOnly _ => exact fun _ hiv => hCB _ (List.mem_of_mem_take hiv)
  | sliceView _ =>
    rw [hk] at hEq; subst hEq; intro _ hiv
    exact (mem_mapChildBoxToParent_go hiv).elim (fun ⟨_, _, h⟩ => h ▸ hGetSafe _) (fun ⟨_, hse, h⟩ => h ▸ hPtSafe (hSl _ hse _ rfl))
  | transposeView _ _ =>
    intro _ hiv; simp only [List.mem_map, List.mem_range] at hiv; rcases hiv with ⟨_, _, rfl⟩
    split; · exact hGetSafe _
    · exact hPtSafe hConst0
  | shiftedMakeBuffer _ _ =>
    rw [hk] at hEq; subst hEq; intro _ hiv; simp only [List.mem_map, List.mem_range] at hiv; rcases hiv with ⟨pd, _, rfl⟩
    apply shiftIntervalExpr_safe (hGetSafe pd); rw [List.getD_eq_getElem?_getD]
    cases h : tr.offsets[pd]? with | none => exact hConst0 | some _ => exact hOff _ (List.mem_of_getElem? h)

theorem mapChildBoxToParent_bounded {tr : AliasTransform} {childBox : BoxExpr} {parentRank : Nat}
    (hBnd : isBoundedBox childBox = true)
    (hRanks : match tr.emitKind with
      | .cropOnly _ => parentRank ≤ childBox.length
      | .sliceView sl => sl.length ≤ parentRank ∧ parentRank ≤ childBox.length + sl.countP Option.isSome
      | .transposeView perm _ => ∀ pd < parentRank, ∀ cd,
          (perm.zipIdx).find? (fun (p?, _) => p? == some pd) = some (some pd, cd) → cd < childBox.length
      | .shiftedMakeBuffer _ _ => parentRank ≤ childBox.length) :
    isBoundedBox (mapChildBoxToParent tr childBox parentRank) = true := by
  have hGetBnd : ∀ ci, ci < childBox.length → isBoundedInterval (childBox.getD ci IntervalExpr.all) = true := fun ci hci => by
    rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hci, Option.getD_some]; exact List.all_eq_true.mp hBnd _ (List.getElem_mem hci)
  unfold mapChildBoxToParent isBoundedBox; rw [List.all_eq_true]; cases hk : tr.emitKind with
  | cropOnly _ => exact fun iv hiv => List.all_eq_true.mp hBnd iv (List.mem_of_mem_take hiv)
  | sliceView _ =>
    rw [hk] at hRanks; intro _ hiv
    exact (mem_mapChildBoxToParent_go hiv).elim (fun ⟨j, hj, h⟩ => h ▸ hGetBnd j (by have := hj hRanks.1; omega)) (fun ⟨_, _, h⟩ => by simp [h, IntervalExpr.point, isBoundedInterval])
  | transposeView perm _ =>
    rw [hk] at hRanks; intro _ hiv; simp only [List.mem_map, List.mem_range] at hiv; rcases hiv with ⟨pd, hpd, rfl⟩
    cases hF : (perm.zipIdx).find? (fun (p?, _) => p? == some pd) with
    | none => simp [IntervalExpr.point, isBoundedInterval]
    | some pair =>
      have hBeq := List.find?_some hF; rcases pair with ⟨p?, cd⟩; simp only [beq_iff_eq] at hBeq; subst p?; exact hGetBnd cd (hRanks pd hpd cd hF)
  | shiftedMakeBuffer _ _ =>
    rw [hk] at hRanks; intro _ hiv; simp only [List.mem_map, List.mem_range] at hiv; rcases hiv with ⟨pd, hpd, rfl⟩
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
  obtain ⟨_, hMapC⟩ := evalPureBox_getElem?_ok hEvChild; apply evalPureBox_of_getElem?_ok; intro d iv hd; unfold mapChildBoxToParent at hd
  cases hk : tr.emitKind with
  | sliceView sl => exact absurd hk (hNoSlice sl)
  | cropOnly _ =>
    rw [hk] at hd hRanks
    have hdLt : d < parentRank := by have := (List.getElem?_eq_some_iff.mp hd).1; rw [List.length_take] at this; omega
    rw [List.getElem?_take_of_lt hdLt] at hd; exact let ⟨oi, _, hEv⟩ := hMapC d iv hd; ⟨oi, hEv⟩
  | transposeView perm _ =>
    rw [hk] at hd hRanks; have hdLt : d < parentRank := by have := (List.getElem?_eq_some_iff.mp hd).1; simp at this; exact this
    rw [List.getElem?_map, List.getElem?_range hdLt, Option.map_some, Option.some.injEq] at hd; subst iv
    cases hF : (perm.zipIdx).find? (fun (p?, _) => p? == some d) with
    | none => exact ⟨(some 0, some 0), by simp [IntervalExpr.point, evalPureInterval, evalPureInt_const, Except.map, bind, Except.bind]⟩
    | some pair =>
      have hBeq := List.find?_some hF; rcases pair with ⟨p?, cd⟩; simp only [beq_iff_eq] at hBeq; subst p?; have hcd := hRanks d hdLt cd hF
      obtain ⟨oi, _, hEv⟩ := hMapC cd childBox[cd] (List.getElem?_eq_getElem hcd)
      exact ⟨oi, by simpa [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hcd] using hEv⟩
  | shiftedMakeBuffer _ _ =>
    rw [hk] at hd hRanks; obtain ⟨hLeC, rfl, hLeO, hPureO⟩ := hRanks
    have hdLt : d < parentRank := by have := (List.getElem?_eq_some_iff.mp hd).1; simp at this; exact this
    rw [List.getElem?_map, List.getElem?_range hdLt, Option.map_some, Option.some.injEq] at hd; subst iv
    obtain ⟨_, _, hEvI⟩ := hMapC d childBox[d] (List.getElem?_eq_getElem (by omega)); obtain ⟨hLenO, hAllO⟩ := list_mapM_except_ok_iff.mp hEvOffs
    have hEvO := hAllO d tr.offsets[d] offVals[d] (List.getElem?_eq_getElem (by omega)) (List.getElem?_eq_getElem (by omega))
    simp only [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem (by omega : d < childBox.length), List.getElem?_eq_getElem (by omega : d < tr.offsets.length), Option.getD_some]
    exact ⟨_, shiftIntervalExpr_eval hEvI hEvO (hPureO _ (List.getElem_mem (by omega)))⟩

theorem evalPureBox_boxUnion_ok {fnEnv : PureExprEnv} {ρ : Env} {a b : BoxExpr}
    {ea eb : List (Option Int × Option Int)}
    (hLen : a.length = b.length)
    (hSa : BoxSafe (fun _ => True) a) (hSb : BoxSafe (fun _ => True) b)
    (hEva : evalPureBox fnEnv ρ a = .ok ea) (hEvb : evalPureBox fnEnv ρ b = .ok eb) :
    ∃ eu, evalPureBox fnEnv ρ (boxUnion a b) = .ok eu := by
  obtain ⟨_, hMa⟩ := evalPureBox_getElem?_ok hEva; obtain ⟨_, hMb⟩ := evalPureBox_getElem?_ok hEvb
  apply evalPureBox_of_getElem?_ok; intro d iv hd; unfold boxUnion at hd; rw [hLen, Nat.max_self] at hd
  have hdLt : d < b.length := by have := (List.getElem?_eq_some_iff.mp hd).1; simp at this; exact this
  have hdA : d < a.length := hLen.symm ▸ hdLt
  rw [List.getElem?_map, List.getElem?_range hdLt, Option.map_some, Option.some.injEq,
    List.getElem?_eq_getElem hdA, List.getElem?_eq_getElem hdLt] at hd; subst iv
  obtain ⟨_, _, hEa⟩ := hMa d a[d] (List.getElem?_eq_getElem hdA)
  obtain ⟨_, _, hEb⟩ := hMb d b[d] (List.getElem?_eq_getElem hdLt)
  exact ⟨_, evalPureInterval_emptyAwareIntervalUnion (hSa _ (List.getElem_mem hdA)) (hSb _ (List.getElem_mem hdLt)) hEa hEb⟩

/-! #### `analyzeAffineCopyAxes`, `buildForwardTransform`, `buildBackwardTransform` Specs -/

theorem mapM_option_eq_some_iff {α β : Type} {f : α → Option β} {xs : List α} {ys : List β} :
    xs.mapM f = some ys ↔
      xs.length = ys.length ∧ ∀ (i : Nat) (a : α) (b : β), xs[i]? = some a → ys[i]? = some b → f a = some b := by
  rw [list_mapM_option_eq_some_iff, eq_comm]

theorem eraseDups_length_le {α : Type} [BEq α] :
    ∀ (l : List α), l.eraseDups.length ≤ l.length
  | [] => by simp
  | a :: rest => by
    rw [List.eraseDups_cons]; have := eraseDups_length_le (rest.filter (fun b => !b == a))
    have := List.length_filter_le (fun b => !b == a) rest; simp only [List.length_cons]; omega
termination_by l => l.length
decreasing_by exact Nat.lt_succ_of_le (List.length_filter_le _ _)

theorem nodup_of_eraseDups_length_eq {α : Type} [BEq α] [LawfulBEq α] :
    ∀ {xs : List α}, xs.eraseDups.length = xs.length → xs.Nodup
  | [], _ => List.nodup_nil
  | x :: rest, h => by
    rw [List.eraseDups_cons] at h; simp only [List.length_cons, Nat.add_right_cancel_iff] at h
    have := eraseDups_length_le (rest.filter (fun y => !(y == x))); have := List.length_filter_le (fun y => !(y == x)) rest
    have hAll := List.length_filter_eq_length_iff.mp (show (rest.filter (fun y => !(y == x))).length = rest.length by omega)
    rw [List.filter_eq_self.mpr hAll] at h
    exact List.nodup_cons.mpr ⟨fun hx => by simpa using hAll x hx, nodup_of_eraseDups_length_eq h⟩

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
  split at h <;> [cases h; rename_i hLenNe]; simp_bool at hLenNe; simp only at h
  split at h <;> [cases h; rename_i ps hMap]
  split at h <;> [rename_i hOk; cases h]; simp only [Option.some.injEq] at h; subst h; simp_bool at hOk
  obtain ⟨hPLen0, hPAll⟩ := mapM_option_eq_some_iff.mp hMap; simp only [List.length_zipIdx] at hPLen0
  refine ⟨by omega, hPLen0.symm, hOk.2, nodup_of_eraseDups_length_eq (by simpa using hOk.1), fun dst_d dv sd off hDv hPr => ?_⟩
  have hItem := hPAll dst_d (dv, dst_d) (sd, off) (by rw [List.getElem?_zipIdx]; simp [hDv]) hPr; dsimp only at hItem
  split at hItem <;> [rename_i sd' off' hHits; cases hItem]
  split at hItem <;> [rename_i hLt; cases hItem]; simp only [Option.some.injEq, Prod.mk.injEq] at hItem; rcases hItem with ⟨rfl, rfl⟩
  obtain ⟨⟨iv, sd0⟩, hMemZip, hF⟩ := List.mem_filterMap.mp (show (sd', off') ∈ _ by rw [hHits]; exact List.mem_cons_self)
  obtain ⟨_, hIvEq⟩ := mem_zipIdx_getElem? hMemZip
  cases hMin : iv.min with | none => simp [hMin] at hF | some lo =>
  cases hMax : iv.max with | none => simp [hMin, hMax] at hF | some hi =>
  simp only [hMin, hMax] at hF
  split at hF <;> [rename_i hCond; cases hF]; simp_bool at hCond
  obtain ⟨off0, hEx, hEqP⟩ := Option.map_eq_some_iff.mp hF; rcases Prod.mk.inj hEqP with ⟨rfl, rfl⟩
  exact ⟨hLt, iv, lo, hi, hIvEq, hMin, hMax, exprBeq_eq_true_imp hCond.1, hEx⟩

/-- Bijection surjectivity on `{0 .. n - 1}`: a `Nodup` list of length `n` with all elements `< n`
    contains every `k < n`. -/
theorem mem_of_nodup_lt_length {n : Nat} {xs : List Nat}
    (hNd : xs.Nodup) (hLen : xs.length = n) (hLt : ∀ x ∈ xs, x < n) :
    ∀ k < n, k ∈ xs := by
  intro k hk; by_contra hNot
  have hLe := nodup_length_le_of_subset hNd (l₂ := (List.range n).erase k) fun x hx =>
    (List.mem_erase_of_ne (fun hEq : x = k => hNot (hEq ▸ hx))).mpr (List.mem_range.mpr (hLt x hx))
  have hELen := List.length_erase_of_mem (List.mem_range.mpr hk); simp only [List.length_range] at hELen; omega

/-- Helper: `dropSlicedCoords` is identity when all entries are `none`. -/
theorem dropSlicedCoords_of_all_none_alias :
    ∀ {slices : List (Option Expr)} (c : Coord),
      slices.all Option.isNone = true →
      dropSlicedCoords slices c = c := fun {slices} c hAll =>
  let rec go : ∀ (off : Nat) (xs : List Int),
      (xs.zipIdx off).filterMap (fun (x, d) => match slices[d]? with | some (some _) => none | _ => some x) = xs
    | _, [] => rfl
    | off, x :: rest => by
      simp only [List.zipIdx_cons, List.filterMap_cons]
      cases hGet : slices[off]? with
      | none => simp [go (off + 1) rest]
      | some o => cases o with | none => simp [go (off + 1) rest] | some _ => have := List.all_eq_true.mp hAll _ (List.mem_of_getElem? hGet); simp at this
  go 0 c

theorem dropSlicedCoords_nil_eq (c : Coord) : dropSlicedCoords [] c = c :=
  dropSlicedCoords_of_all_none_alias c rfl

private theorem dropSlicedCoords_shift (hd : Option Expr) (eRest : List (Option Expr)) :
    ∀ (k : Nat) (ys : List Int),
      (ys.zipIdx (k + 1)).filterMap (fun (y, d) => match (hd :: eRest)[d]? with | some (some _) => none | _ => some y) =
      (ys.zipIdx k).filterMap (fun (y, d) => match eRest[d]? with | some (some _) => none | _ => some y)
  | _, [] => rfl
  | k, y :: yr => by
    simp only [List.zipIdx_cons, List.filterMap_cons, List.getElem?_cons_succ]
    rcases eRest[k]? with _ | (_ | _) <;> simp [dropSlicedCoords_shift hd eRest (k + 1) yr]

theorem dropSlicedCoords_cons_none (eRest : List (Option Expr)) (x : Int) (xs : Coord) :
    dropSlicedCoords (none :: eRest) (x :: xs) = x :: dropSlicedCoords eRest xs := by
  simp only [dropSlicedCoords, List.zipIdx_cons, List.filterMap_cons, List.getElem?_cons_zero, Nat.zero_add]
  exact congrArg (x :: ·) (dropSlicedCoords_shift none eRest 0 xs)

theorem dropSlicedCoords_cons_some (e : Expr) (eRest : List (Option Expr)) (x : Int) (xs : Coord) :
    dropSlicedCoords (some e :: eRest) (x :: xs) = dropSlicedCoords eRest xs := by
  simp only [dropSlicedCoords, List.zipIdx_cons, List.filterMap_cons, List.getElem?_cons_zero, Nat.zero_add]
  exact dropSlicedCoords_shift (some e) eRest 0 xs

private theorem map_range_succ_shift (c : Coord) (ci m : Nat) :
    c.getD ci 0 :: (List.range m).map (fun k => c.getD (ci + 1 + k) 0) =
    (List.range (m + 1)).map (fun k => c.getD (ci + k) 0) := by
  rw [List.range_succ_eq_map, List.map_cons, List.map_map]; congr 1
  exact List.map_congr_left fun k _ => congrArg (c.getD · 0) (by omega)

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
      slE.length = slV.length → slE.length ≤ n → (∀ d, (slE[d]?.bind id).isSome = (slV[d]?.bind id).isSome) →
      dropSlicedCoords slE (evalEdgeMap.ins c n slV ci) = (List.range (n - slE.countP Option.isSome)).map (fun k => c.getD (ci + k) 0) by
    have h1 := this parentRank 0 slices sliceVals hLenS hSlLe hSomeMatch
    rw [show parentRank - slices.countP Option.isSome = srcRank by omega] at h1; simpa using h1
  intro n; induction n with
  | zero => intro _ slE slV _ _ _; cases slE <;> cases slV <;> simp_all [evalEdgeMap.ins, dropSlicedCoords]
  | succ n' ih =>
    intro ci slE slV hL hLe hM
    rcases slE with _ | ⟨e?, eRest⟩
    · obtain rfl : slV = [] := List.eq_nil_of_length_eq_zero (by simpa using hL.symm)
      have hR := ih (ci + 1) [] [] rfl (Nat.zero_le _) (by simp)
      simp only [evalEdgeMap.ins, List.countP_nil, Nat.sub_zero, dropSlicedCoords_nil_eq] at hR ⊢; rw [hR]; exact map_range_succ_shift c ci n'
    · rcases slV with _ | ⟨v?, vRest⟩; · simp at hL
      have hM0 := hM 0; simp only [List.getElem?_cons_zero, Option.bind_some] at hM0
      have hMRest : ∀ d, (eRest[d]?.bind id).isSome = (vRest[d]?.bind id).isSome := fun d => by simpa using hM (d + 1)
      rcases e? with _ | e <;> rcases v? with _ | v <;> try (simp at hM0; done)
      · simp only [evalEdgeMap.ins, dropSlicedCoords_cons_none, List.countP_cons, Option.isSome_none, Bool.false_eq_true, ↓reduceIte, Nat.add_zero]
        rw [ih (ci + 1) eRest vRest (by simpa using hL) (by simp at hLe; omega) hMRest]
        have := Nat.le_trans (List.countP_le_length (l := eRest) (p := Option.isSome)) (by simp at hLe; omega : eRest.length ≤ n')
        rw [show n' + 1 - eRest.countP Option.isSome = (n' - eRest.countP Option.isSome) + 1 by omega]; exact map_range_succ_shift c ci _
      · simp only [evalEdgeMap.ins, dropSlicedCoords_cons_some, List.countP_cons, Option.isSome_some, ↓reduceIte]
        rw [ih ci eRest vRest (by simpa using hL) (by simp at hLe; omega) hMRest,
          show n' + 1 - (eRest.countP Option.isSome + 1) = n' - eRest.countP Option.isSome by omega]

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
      slE.length = slV.length → slE.length ≤ n → (∀ d, (slE[d]?.bind id).isSome = (slV[d]?.bind id).isSome) →
      (∀ d v, slV[d]? = some (some v) → cOut.getD d 0 = v) →
      (∀ k < n - slE.countP Option.isSome, cSrc.getD (ci + k) 0 = (dropSlicedCoords slE cOut).getD k 0) →
      evalEdgeMap.ins cSrc n slV ci = (List.range n).map (fun d => cOut.getD d 0) from
    this parentRank 0 slices sliceVals cP hLenS hSlLe hSomeMatch hMatch (fun k hk => by simpa using hSrcAg k hk)
  intro n; induction n with
  | zero => intros; rfl
  | succ n' ih =>
    intro ci slE slV cOut hL hLe hM hMat hAg
    have hTail : ∀ k, cOut.tail.getD k 0 = cOut.getD (k + 1) 0 := fun k => by cases cOut <;> rfl
    have hConcl : ∀ h0 t, h0 = cOut.getD 0 0 → t = (List.range n').map (fun d => cOut.tail.getD d 0) →
        h0 :: t = (List.range (n' + 1)).map (fun d => cOut.getD d 0) := fun _ _ hh ht => by
      rw [hh, ht, List.range_succ_eq_map, List.map_cons, List.map_map]; congr 1; exact List.map_congr_left fun k _ => hTail k
    rcases slE with _ | ⟨e?, eRest⟩
    · obtain rfl : slV = [] := List.eq_nil_of_length_eq_zero (by simpa using hL.symm)
      refine hConcl _ _ (by simpa [dropSlicedCoords_nil_eq] using hAg 0 (by simp))
        (ih (ci + 1) [] [] cOut.tail rfl (Nat.zero_le _) (by simp) (by simp) fun k hk => by
          have := hAg (k + 1) (by simp at hk ⊢; omega); rw [show ci + (k + 1) = ci + 1 + k by omega] at this; simpa [dropSlicedCoords_nil_eq, hTail] using this)
    · rcases slV with _ | ⟨v?, vRest⟩; · simp at hL
      have hM0 := hM 0; simp only [List.getElem?_cons_zero, Option.bind_some] at hM0
      have hMRest : ∀ d, (eRest[d]?.bind id).isSome = (vRest[d]?.bind id).isSome := fun d => by simpa using hM (d + 1)
      have hMatRest : ∀ d v, vRest[d]? = some (some v) → cOut.tail.getD d 0 = v := fun d v hdv => (hTail d).trans (hMat (d + 1) v (by simpa using hdv))
      rcases e? with _ | e <;> rcases v? with _ | v <;> try (simp at hM0; done)
      · have hD0 : (dropSlicedCoords (none :: eRest) cOut).getD 0 0 = cOut.getD 0 0 ∧
            ∀ k, (dropSlicedCoords (none :: eRest) cOut).getD (k + 1) 0 = (dropSlicedCoords eRest cOut.tail).getD k 0 := by
          cases cOut with | nil => simp [dropSlicedCoords] | cons _ _ => simp [dropSlicedCoords_cons_none]
        have := Nat.le_trans (List.countP_le_length (l := eRest) (p := Option.isSome)) (by simp at hLe; omega : eRest.length ≤ n')
        refine hConcl _ _ (by have := hAg 0 (by simp; omega); rw [Nat.add_zero] at this; exact this.trans hD0.1)
          (ih (ci + 1) eRest vRest cOut.tail (by simpa using hL) (by simp at hLe; omega) hMRest hMatRest fun k hk => by
            have := hAg (k + 1) (by simp; omega); rwa [show ci + (k + 1) = ci + 1 + k by omega, hD0.2 k] at this)
      · have hD0 : ∀ k, (dropSlicedCoords (some e :: eRest) cOut).getD k 0 = (dropSlicedCoords eRest cOut.tail).getD k 0 := by
          cases cOut with | nil => simp [dropSlicedCoords] | cons _ _ => simp [dropSlicedCoords_cons_some]
        refine hConcl _ _ (hMat 0 v rfl).symm (ih ci eRest vRest cOut.tail (by simpa using hL) (by simp at hLe; omega) hMRest hMatRest fun k hk => by
          have := hAg k (by simp; omega); rwa [hD0 k] at this)

theorem evalEdgeMap_length (tr : AliasTransform) (parentRank : Nat)
    (offVals : List Int) (sliceVals : List (Option Int)) (c : Coord) :
    (evalEdgeMap tr parentRank offVals sliceVals c).length = parentRank := by
  unfold evalEdgeMap; cases tr.emitKind with
  | cropOnly _ | transposeView _ _ | shiftedMakeBuffer _ _ => simp
  | sliceView _ =>
    let rec go : ∀ n ci sv, (evalEdgeMap.ins c n sv ci).length = n
      | 0, _, _ => rfl
      | _ + 1, ci, sv => by rcases sv with _ | ⟨_ | _, _⟩ <;> simp [evalEdgeMap.ins, go]
    exact go parentRank 0 sliceVals

/-- Helper: `mapM` over `List` with `Except` characterized by index-wise evaluation. -/
theorem mapM_except_eq_ok_iff {α β ε : Type} {f : α → Except ε β} {xs : List α} {ys : List β} :
    xs.mapM f = .ok ys ↔
      xs.length = ys.length ∧ ∀ (i : Nat) (a : α) (b : β), xs[i]? = some a → ys[i]? = some b → f a = .ok b := by
  rw [list_mapM_except_ok_iff, eq_comm]

/-! #### `simpNegOff`, `unslicedDim`, `isBijectivePerm`, `isIdentityPerm` Helpers -/

theorem simpNegOff_eval_inv {fnEnv : PureExprEnv} {ρ : Env} {e : Expr} {vNeg : Int}
    (hp : isPureExpr e = true)
    (h : evalPureInt fnEnv ρ (simpNegOff e) = .ok vNeg) :
    evalPureInt fnEnv ρ e = .ok (-vNeg) := by
  unfold simpNegOff at h; split at h
  · rename_i k; rw [evalPureInt_const, Except.ok.injEq] at h; subst vNeg; simpa using evalPureInt_const fnEnv ρ k
  · simpa [evalIntBinOp] using evalPureInt_binOp (op := .sub) (Bool.and_eq_true _ _ |>.mp hp).2 (evalPureInt_const fnEnv ρ 0) h
  · obtain ⟨v0, ve, hv0, hve, hEq⟩ := evalPureInt_binOp_inv (Or.inr (Or.inl rfl)) hp (by simpa [Expr.sub] using h)
    rw [evalPureInt_const, Except.ok.injEq] at hv0; subst hv0
    simp only [evalIntBinOp] at hEq; rwa [show ve = -vNeg by omega] at hve

theorem unslicedDim_of_all_none {slices : List (Option Expr)}
    (hAll : slices.all Option.isNone = true) (d : Nat) :
    unslicedDim slices d = d :=
  let rec go : ∀ (ps : List (Option Expr × Nat)) (acc : Nat), (∀ p ∈ ps, p.1.isNone = true) →
      ps.foldl (fun od (s?, sliceD) => if sliceD ≤ od && s?.isSome then od + 1 else od) acc = acc
    | [], _, _ => rfl
    | ⟨none, _⟩ :: rest, acc, hall => by simpa [List.foldl_cons] using go rest acc fun p hp => hall p (List.mem_cons_of_mem _ hp)
    | ⟨some _, _⟩ :: _, _, hall => by have := hall _ List.mem_cons_self; simp at this
  go slices.zipIdx d fun p hp => List.all_eq_true.mp hAll _ (List.mem_of_getElem? (mem_zipIdx_getElem? hp).2)

theorem unslicedDim_strictMono (slices : List (Option Expr)) {d₁ d₂ : Nat} (h : d₁ < d₂) :
    unslicedDim slices d₁ < unslicedDim slices d₂ :=
  let rec go : ∀ (ps : List (Option Expr × Nat)) (a b : Nat), a < b →
      ps.foldl (fun od (s?, sliceD) => if sliceD ≤ od && s?.isSome then od + 1 else od) a <
      ps.foldl (fun od (s?, sliceD) => if sliceD ≤ od && s?.isSome then od + 1 else od) b
    | [], _, _, h => h
    | ⟨none, _⟩ :: rest, a, b, hab => by simpa [List.foldl_cons] using go rest a b hab
    | ⟨some _, _⟩ :: rest, a, b, hab => by
      simp only [List.foldl_cons, Option.isSome_some, Bool.and_true, decide_eq_true_eq]; apply go; split <;> split <;> omega
  go slices.zipIdx d₁ d₂ h

theorem unslicedDim_injective (slices : List (Option Expr)) {d₁ d₂ : Nat}
    (h : unslicedDim slices d₁ = unslicedDim slices d₂) : d₁ = d₂ := by
  by_contra hne; rcases Nat.lt_or_gt_of_ne hne with h' | h' <;> have := unslicedDim_strictMono slices h' <;> omega

theorem isIdentityPerm_spec {rank : Nat} {perm : List (Option Nat)}
    (h : isIdentityPerm rank perm = true) :
    perm.length = rank ∧ ∀ d < rank, perm[d]? = some (some d) := by
  obtain rfl : perm = (List.range rank).map some := beq_iff_eq.mp h
  exact ⟨by simp, fun d hd => by rw [List.getElem?_map, List.getElem?_range hd]; rfl⟩

theorem filterMap_id_length_eq_imp_all_some {α : Type} :
    ∀ {xs : List (Option α)},
      (xs.filterMap id).length = xs.length →
      ∀ (i : Nat), i < xs.length → ∃ a, xs[i]? = some (some a)
  | [], _, _, hi => by simp at hi
  | none :: rest, hLen, _, _ => by
    rw [List.filterMap_cons_none rfl, List.length_cons] at hLen; have := List.length_filterMap_le id rest; omega
  | some a :: _, _, 0, _ => ⟨a, rfl⟩
  | some _ :: _, hLen, i + 1, hi => by
    simp only [List.filterMap_cons, id, List.length_cons, Nat.add_right_cancel_iff] at hLen hi
    simpa using filterMap_id_length_eq_imp_all_some hLen i (by omega)

theorem filterMap_id_getElem?_of_all_some {α : Type} :
    ∀ {xs : List (Option α)},
      (∀ i < xs.length, ∃ a, xs[i]? = some (some a)) →
      ∀ (i : Nat) (a : α), xs[i]? = some (some a) ↔ (xs.filterMap id)[i]? = some a
  | [], _, _, _ | some _ :: _, _, 0, _ => by simp
  | none :: _, hAll, _, _ => by obtain ⟨_, ha⟩ := hAll 0 (by simp); simp at ha
  | some _ :: _, hAll, i + 1, a => by
    simp only [List.filterMap_cons, id, List.getElem?_cons_succ]
    exact filterMap_id_getElem?_of_all_some (fun j hj => by simpa using hAll (j + 1) (by simp; omega)) i a

theorem isBijectivePerm_spec {rank : Nat} {perm : List (Option Nat)}
    (h : isBijectivePerm rank perm = true) :
    perm.length = rank ∧
    (∀ i < rank, ∃ k < rank, perm[i]? = some (some k)) ∧
    (∀ (i j k : Nat), perm[i]? = some (some k) → perm[j]? = some (some k) → i = j) ∧
    (∀ k < rank, ∃ i < rank, perm[i]? = some (some k)) := by
  unfold isBijectivePerm at h; simp_bool at h; simp only [List.all_eq_true, decide_eq_true_eq] at h
  rcases h with ⟨hPLen, ⟨hFLen, hFLt⟩, hFErase⟩
  have hAllSome := filterMap_id_length_eq_imp_all_some (hFLen.trans hPLen.symm)
  have hGetEquiv := filterMap_id_getElem?_of_all_some hAllSome
  have hNd := nodup_of_eraseDups_length_eq (hFErase.trans hFLen.symm)
  refine ⟨hPLen, fun i hi => let ⟨k, hk⟩ := hAllSome i (by omega); ⟨k, hFLt k (List.mem_of_getElem? ((hGetEquiv i k).mp hk)), hk⟩,
    fun i j k hi hj => nodup_getElem?_inj hNd ((hGetEquiv i k).mp hi) ((hGetEquiv j k).mp hj), fun k hk => ?_⟩
  obtain ⟨i, hi, hgi⟩ := List.getElem_of_mem (mem_of_nodup_lt_length hNd hFLen hFLt k hk)
  exact ⟨i, by omega, (hGetEquiv i k).mpr (by rw [List.getElem?_eq_getElem hi, hgi])⟩

theorem isBijectivePerm_find? {rank : Nat} {perm : List (Option Nat)}
    (hBij : isBijectivePerm rank perm = true) {cd pd : Nat}
    (hAt : perm[cd]? = some (some pd)) :
    (perm.zipIdx).find? (fun (p?, _) => p? == some pd) = some (some pd, cd) := by
  obtain ⟨_, _, hInj, _⟩ := isBijectivePerm_spec hBij
  have hCdLt : cd < perm.length := (List.getElem?_eq_some_iff.mp hAt).1
  cases hF : (perm.zipIdx).find? (fun (p?, _) => p? == some pd) with
  | none =>
    have h3 := List.getElem?_eq_getElem hCdLt; rw [hAt, Option.some.injEq] at h3
    have := List.find?_eq_none.mp hF (some pd, cd) (List.mem_iff_getElem.mpr ⟨cd, by simpa using hCdLt, by simp [List.getElem_zipIdx, h3]⟩); simp at this
  | some pr =>
    have hBeq := List.find?_some hF; rcases pr with ⟨p?, cd'⟩; simp only [beq_iff_eq] at hBeq; subst p?
    have hEq := hInj cd' cd pd (mem_zipIdx_getElem? (List.mem_of_find?_eq_some hF)).2 hAt; subst hEq; rfl

theorem mapM_optExpr_isSome_match {fnEnv : PureExprEnv} {ρ : Env}
    {slices : List (Option Expr)} {sliceVals : List (Option Int)}
    (hMap : slices.mapM (fun s? => match s? with
      | none => (Except.ok none : Except EvalError (Option Int))
      | some e => (evalPureInt fnEnv ρ e).map some) = Except.ok sliceVals) :
    slices.length = sliceVals.length ∧
    ∀ (d : Nat), (slices[d]?.bind id).isSome = (sliceVals[d]?.bind id).isSome := by
  obtain ⟨hLen, hAll⟩ := mapM_except_eq_ok_iff.mp hMap; refine ⟨hLen, fun d => ?_⟩
  by_cases hd : d < slices.length
  · have hItem := hAll d slices[d] sliceVals[d] (List.getElem?_eq_getElem hd) (List.getElem?_eq_getElem (by omega))
    rw [List.getElem?_eq_getElem hd, List.getElem?_eq_getElem (by omega), Option.bind_some, Option.bind_some]
    cases hs : slices[d] with
    | none => simp only [hs, Except.ok.injEq] at hItem; rw [← hItem]; rfl
    | some e => simp only [hs, except_map_eq_ok] at hItem; obtain ⟨_, _, hEq⟩ := hItem; rw [← hEq]; rfl
  · rw [List.getElem?_eq_none (by omega), List.getElem?_eq_none (by omega)]; rfl

theorem evalPureInt_of_isConstZero {fnEnv : PureExprEnv} {ρ : Env} {e : Expr} {v : Int}
    (h0 : isConstZero e = true) (hv : evalPureInt fnEnv ρ e = .ok v) : v = 0 := by
  rw [isConstZero_eq_iff.mp h0, evalPureInt_const, Except.ok.injEq] at hv; exact hv.symm

section AffineCopyHelpers

variable {fnEnv : PureExprEnv} {ρ : Env} {P : Var → Prop}
variable {srcRank dstRank : Nat} {oDims : List Var} {bounds : BoxExpr} {pairs : List (Nat × Expr)}

private theorem and_use_left {A B : Prop} (hA : A) (hB : A → B) : A ∧ B := ⟨hA, hB hA⟩

private theorem if_none_eq_some {c : Prop} [Decidable c] {α : Type*} {e : Option α} {a : α}
    (h : (if c then none else e) = some a) : ¬ c ∧ e = some a := by split at h <;> [cases h; exact ⟨‹_›, h⟩]
private theorem if_else_none_eq_some {c : Prop} [Decidable c] {α : Type*} {e : Option α} {a : α}
    (h : (if c then e else none) = some a) : c ∧ e = some a := by split at h <;> [exact ⟨‹_›, h⟩; cases h]
private theorem if_some_eq_some {c : Prop} [Decidable c] {α : Type*} {x : α} {e : Option α} {a : α}
    (h : (if c then some x else e) = some a) : (c ∧ a = x) ∨ (¬ c ∧ e = some a) := by
  split at h <;> [exact Or.inl ⟨‹_›, (Option.some.inj h).symm⟩; exact Or.inr ⟨‹_›, h⟩]
private theorem copyHeader_eq_some {α : Type*} {k : FuncKind} {outs : List FuncOutput} {inp? : Option SanitizedFuncInput}
    {f : Option CopyOpId → Bool → FuncOutput → SanitizedFuncInput → Option α} {r : α}
    (h : (match k, outs, inp? with | .copy copyOp isPadded, [o], some sinp => f copyOp isPadded o sinp | _, _, _ => none) = some r) :
    ∃ copyOp isPadded o sinp, k = .copy copyOp isPadded ∧ outs = [o] ∧ inp? = some sinp ∧ f copyOp isPadded o sinp = some r := by
  rcases k with _ | ⟨copyOp, isPadded⟩ <;> [cases h; rcases outs with _ | ⟨o, _ | ⟨_, _⟩⟩ <;> [cases h; (cases inp? <;> [cases h; exact ⟨copyOp, isPadded, o, _, rfl, rfl, rfl, h⟩]); cases h]]

private theorem list_mapM_except_exists {α β ε : Type} {f : α → Except ε β} :
    ∀ {xs : List α}, (∀ x ∈ xs, ∃ y, f x = .ok y) → ∃ ys, xs.mapM f = .ok ys
  | [], _ => ⟨[], rfl⟩
  | x :: xr, h =>
    let ⟨y, hy⟩ := h x List.mem_cons_self; let ⟨yr, hyr⟩ := list_mapM_except_exists fun a ha => h a (List.mem_cons_of_mem _ ha)
    ⟨y :: yr, by simp [hy, hyr, bind, Except.bind, pure, Except.pure]⟩

private theorem all_isNone_of_not_any_isSome {α : Type} {xs : List (Option α)} (h : xs.any Option.isSome ≠ true) :
    xs.all Option.isNone = true := List.all_eq_true.mpr fun | none, _ => rfl | some x, hx => absurd (List.any_eq_true.mpr ⟨some x, hx, rfl⟩) h

private theorem offVals_getD_eq_zero {offs : List Expr} {offVals : List Int}
    (hOffM : offs.mapM (evalPureInt fnEnv ρ) = .ok offVals) (hAll0 : offs.all isConstZero = true) {i : Nat} : offVals.getD i 0 = 0 := by
  obtain ⟨hLen, hAll⟩ := list_mapM_except_ok_iff.mp hOffM; rw [List.getD_eq_getElem?_getD]
  by_cases hi : i < offVals.length
  · rw [List.getElem?_eq_getElem hi, Option.getD_some]
    exact evalPureInt_of_isConstZero (List.all_eq_true.mp hAll0 _ (List.getElem_mem (by omega)))
      (hAll i offs[i] offVals[i] (List.getElem?_eq_getElem (by omega)) (List.getElem?_eq_getElem hi))
  · rw [List.getElem?_eq_none (Nat.le_of_not_lt hi)]; rfl

private theorem exprSafe_of_optListSafe :
    ∀ {xs : List (Option Expr)} {e : Expr},
      (isPureExprOptList xs = true ∧ exprHasNoBufFieldOptList xs = true ∧
        ∀ v, exprMentionsVarOptList v xs = true → P v) → some e ∈ xs → ExprSafe P e
  | [], _, _, hm => by cases hm
  | none :: xr, _, h, hm => exprSafe_of_optListSafe (xs := xr) h ((List.mem_cons.mp hm).resolve_left (by simp))
  | some _ :: _, _, ⟨hp, hnb, hmv⟩, hm => by
    simp only [isPureExprOptList, exprHasNoBufFieldOptList, Bool.and_eq_true] at hp hnb
    rcases List.mem_cons.mp hm with hEq | hR
    · cases hEq; exact ⟨hp.1, hnb.1, fun v hv => hmv v (by simp [exprMentionsVarOptList, hv])⟩
    · exact exprSafe_of_optListSafe ⟨hp.2, hnb.2, fun v hv => hmv v (by simp [exprMentionsVarOptList, hv])⟩ hR

private theorem affineAxis_pair_info (hAn : analyzeAffineCopyAxes srcRank oDims bounds = some pairs)
    (hBoundsSafe : BoxSafe P bounds) {dst_d sd : Nat} {off : Expr} (hPr : pairs[dst_d]? = some (sd, off)) :
    sd < srcRank ∧ ExprSafe P off ∧
    (oDims.Nodup → ∀ (fnEnv : PureExprEnv) (ρ : Env) (c : Coord) (v : Int), evalPureInt fnEnv ρ off = .ok v →
      ∃ iv e, bounds[sd]? = some iv ∧ iv.min = some e ∧
        evalPureInt fnEnv (bindOutputCoords ρ oDims c) e = .ok (c.getD dst_d 0 + v)) := by
  obtain ⟨_, hPLenD, _, _, hPAll⟩ := analyzeAffineCopyAxes_spec hAn
  have hLtO : dst_d < oDims.length := by have := (List.getElem?_eq_some_iff.mp hPr).1; omega
  obtain ⟨hSdLt, iv, lo, _, hIvGet, hMin, _, _, hEx⟩ := hPAll dst_d oDims[dst_d] sd off (List.getElem?_eq_getElem hLtO) hPr
  have hLoSafe := (hBoundsSafe iv (List.mem_of_getElem? hIvGet)).1 lo hMin
  have hP := extractUnitShift?_props hEx
  have hS := hP.2.2 _ ⟨hLoSafe.1, hLoSafe.2.1, fun w hw => Or.inl (hLoSafe.2.2 w hw)⟩
  exact ⟨hSdLt, ⟨hS.1, hS.2.1, fun v hv => hLoSafe.2.2 v (hP.2.1 v hv)⟩,
    fun hNd fnEnv ρ c v hv => ⟨iv, lo, hIvGet, hMin, (extractUnitShift?_eval hNd (List.getElem?_eq_getElem hLtO) hLoSafe.1 hLoSafe.2.1 hEx).1 v hv⟩⟩

private theorem affineAxis_surj (hAn : analyzeAffineCopyAxes srcRank oDims bounds = some pairs)
    {sd : Nat} (hsd : sd < srcRank) : ∃ dst_d < pairs.length, ∃ off, pairs[dst_d]? = some (sd, off) := by
  obtain ⟨_, hPLenD, hPLenS, hPFsNd, hPAll⟩ := analyzeAffineCopyAxes_spec hAn
  have hFstLt : ∀ x ∈ pairs.map Prod.fst, x < srcRank := fun x hx => by
    obtain ⟨⟨s, o'⟩, hmp, rfl⟩ := List.mem_map.mp hx; obtain ⟨i, hi, hgi⟩ := List.getElem_of_mem hmp
    exact (hPAll i oDims[i] s o' (List.getElem?_eq_getElem (by omega)) (by rw [List.getElem?_eq_getElem hi, hgi])).1
  obtain ⟨⟨s, off⟩, hmp, hEq⟩ := List.mem_map.mp (mem_of_nodup_lt_length hPFsNd (by simp [hPLenS]) hFstLt sd hsd)
  dsimp only at hEq; subst hEq; obtain ⟨dst_d, hLt, hGet⟩ := List.getElem_of_mem hmp
  exact ⟨dst_d, hLt, off, by rw [List.getElem?_eq_getElem hLt, hGet]⟩

private theorem affineAxis_evalOff_ok {spec : PipelineSpec} {fp : FoldedPipeline}
    (hfv : FoldedValid spec fp) {sf : SanitizedFunc} {sinp : SanitizedFuncInput} {o : FuncOutput} {dstNode : BufferNode}
    (hSf : sf ∈ fp.base.sanFuncs) (hOuts : sf.orig.outputs = [o]) (hDst : fp.base.findNode? o.buffer = some dstNode)
    (hBoundsSafe : BoxSafe P sinp.bounds) (hAn : analyzeAffineCopyAxes srcRank o.dims sinp.bounds = some pairs)
    {outBox : Box} {inOptBox : List (Option Int × Option Int)}
    (hOBLen : ∀ ob, spec.findBuffer? o.buffer = some ob → outBox.length = ob.dims.length)
    (hEvIB : evalFuncInputBounds fnEnv ρ sf.toFunc sinp.toFuncInput [outBox] = .ok inOptBox)
    {dst_d sd : Nat} {off : Expr} (hPr : pairs[dst_d]? = some (sd, off))
    (hOdLt : unslicedDim sinp.outputSlice dst_d < dstNode.expr.dims.length) : ∃ v : Int, evalPureInt fnEnv ρ off = .ok v := by
  have ha := hfv.base_valid; have hv := ha.resolved_valid
  obtain ⟨bo, hfbo, _⟩ := hv.funcs_outputs_valid sf.orig (ha.sanFuncs_props sf hSf).orig_mem o (by rw [hOuts]; simp)
  have hboM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbo
  have hOutLen : outBox.length = dstNode.expr.dims.length := by rw [(ha.nodeValid hboM.1 (hboM.2 ▸ hDst)).expr_eq]; exact hOBLen bo hfbo
  obtain ⟨_, hPLenD, _, _, hPAll⟩ := analyzeAffineCopyAxes_spec hAn
  have hLtO : dst_d < o.dims.length := by have := (List.getElem?_eq_some_iff.mp hPr).1; omega
  obtain ⟨_, iv, lo, _, hIvGet, hMin, _, _, hEx⟩ := hPAll dst_d o.dims[dst_d] sd off (List.getElem?_eq_getElem hLtO) hPr
  have hLoSafe := (hBoundsSafe iv (List.mem_of_getElem? hIvGet)).1 lo hMin
  have hDB := collectOutputDimBounds_single_props (f := sf.toFunc) (o := o) hOuts sinp.outputSlice outBox
  exact extractUnitShift?_evalExprBounds_ok (hDB.2 dst_d o.dims[dst_d] (List.getElem?_eq_getElem hLtO) (hOutLen.symm ▸ hOdLt))
    hDB.1 hLoSafe.1 hLoSafe.2.1 hEx (evalFuncInputBounds_min_ok hEvIB hIvGet hMin)

private theorem invPairs_spec {slices : List (Option Expr)} {invPairs : List (Nat × Expr)}
    (hInv : (List.range srcRank).mapM (fun sd =>
      match (pairs.zipIdx).find? (fun ((s, _), _) => s == sd) with
      | some ((_, off), dst_d) => let od := unslicedDim slices dst_d; if od < dstRank then some (od, simpNegOff off) else none
      | none => none) = some invPairs) :
    invPairs.length = srcRank ∧
    (∀ sd < srcRank, ∃ dst_d < pairs.length, ∃ off,
      pairs[dst_d]? = some (sd, off) ∧ invPairs[sd]? = some (unslicedDim slices dst_d, simpNegOff off) ∧
      unslicedDim slices dst_d < dstRank) ∧
    (∀ offE ∈ invPairs.map Prod.snd, ∃ sd dst_d off,
      pairs[dst_d]? = some (sd, off) ∧ offE = simpNegOff off ∧ unslicedDim slices dst_d < dstRank) := by
  obtain ⟨hLen, hAll⟩ := mapM_option_eq_some_iff.mp hInv; simp only [List.length_range] at hLen
  refine ⟨hLen.symm, and_use_left (fun sd hsd => by
    have hItem := hAll sd sd invPairs[sd] (List.getElem?_range hsd) (List.getElem?_eq_getElem (by omega)); dsimp only at hItem
    cases hFind : (pairs.zipIdx).find? (fun ((s, _), _) => s == sd) with | none => simp only [hFind] at hItem; cases hItem | some hit =>
    have hBeq := List.find?_some hFind; rcases hit with ⟨⟨s, off⟩, dst_d⟩; simp only [beq_iff_eq] at hBeq; subst s
    obtain ⟨hk', hPk⟩ := mem_zipIdx_getElem? (List.mem_of_find?_eq_some hFind)
    simp only [hFind] at hItem; obtain ⟨hOdLt, hItem⟩ := if_else_none_eq_some hItem; simp only [Option.some.injEq] at hItem
    exact ⟨dst_d, hk', off, hPk, by rw [List.getElem?_eq_getElem (by omega), ← hItem], hOdLt⟩) fun hSpec offE hm => by
      obtain ⟨⟨_, _⟩, hmp, rfl⟩ := List.mem_map.mp hm; obtain ⟨sd, hsd, hGet⟩ := List.getElem_of_mem hmp
      obtain ⟨dst_d, _, off, hPr, hAt, hOdLt⟩ := hSpec sd (by omega)
      rw [List.getElem?_eq_getElem hsd, hGet, Option.some.injEq, Prod.mk.injEq] at hAt; exact ⟨sd, dst_d, off, hPr, hAt.2, hOdLt⟩⟩

private theorem affineAxis_eval_bwd {slices : List (Option Expr)} {invPairs : List (Nat × Expr)} {offVals : List Int}
    (hAn : analyzeAffineCopyAxes srcRank oDims bounds = some pairs) (hBoundsSafe : BoxSafe P bounds) (hODimsNd : oDims.Nodup)
    (hOffM : (invPairs.map Prod.snd).mapM (evalPureInt fnEnv ρ) = .ok offVals) (cUnsl : Coord)
    {sd dst_d : Nat} {off : Expr} (hPr : pairs[dst_d]? = some (sd, off))
    (hInvAt : invPairs[sd]? = some (unslicedDim slices dst_d, simpNegOff off)) :
    ∃ iv e, bounds[sd]? = some iv ∧ iv.min = some e ∧
      evalPureInt fnEnv (bindOutputCoords ρ oDims cUnsl) e = .ok (cUnsl.getD dst_d 0 + (-offVals.getD sd 0)) := by
  obtain ⟨_, hOffSafe0, hEvFn⟩ := affineAxis_pair_info hAn hBoundsSafe hPr; obtain ⟨hOLen, hOAll⟩ := list_mapM_except_ok_iff.mp hOffM
  have hOvLt : sd < offVals.length := by have := (List.getElem?_eq_some_iff.mp hInvAt).1; simp at hOLen; omega
  have hOffPosEv := simpNegOff_eval_inv hOffSafe0.1 (hOAll sd (simpNegOff off) offVals[sd] (by rw [List.getElem?_map, hInvAt]; rfl) (List.getElem?_eq_getElem hOvLt))
  simpa [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hOvLt] using hEvFn hODimsNd fnEnv ρ cUnsl (-offVals[sd]) hOffPosEv

private theorem idPerm_invPairs_eq {slices : List (Option Expr)} {invPairs : List (Nat × Expr)} {sd dst_d : Nat} {off : Expr}
    (hSdLt : sd < srcRank) (hAN : slices.all Option.isNone = true)
    (hId : isIdentityPerm srcRank (invPairs.map (fun p => some p.1)) = true)
    (hInvAt : invPairs[sd]? = some (unslicedDim slices dst_d, simpNegOff off)) : dst_d = sd := by
  have hAt := (isIdentityPerm_spec hId).2 sd hSdLt; rw [List.getElem?_map, hInvAt, unslicedDim_of_all_none hAN] at hAt; simpa using hAt

private theorem copyFunc_input_props {spec : PipelineSpec} {fp : FoldedPipeline}
    (hfv : FoldedValid spec fp) {sf : SanitizedFunc} {inputIdx : Nat} {sinp : SanitizedFuncInput} {o : FuncOutput}
    (hSf : sf ∈ fp.base.sanFuncs) (hOuts : sf.orig.outputs = [o]) (hInp : sf.inputs[inputIdx]? = some sinp) :
    BoxSafe (OkVarAtScope spec fp.base.resolved fp.base.sanitizer 0) sinp.bounds ∧
    (isPureExprOptList sinp.outputSlice = true ∧ exprHasNoBufFieldOptList sinp.outputSlice = true ∧
      ∀ v, exprMentionsVarOptList v sinp.outputSlice = true → OkVarAtScope spec fp.base.resolved fp.base.sanitizer 0 v) ∧
    o.dims.Nodup := by
  have hSfP := hfv.base_valid.sanFuncs_props sf hSf
  have hIdxLt : inputIdx < sf.orig.inputs.length := by have := (List.getElem?_eq_some_iff.mp hInp).1; have := hSfP.inputs_len; omega
  have hInpP := hSfP.inputProps inputIdx sinp sf.orig.inputs[inputIdx] hInp (List.getElem?_eq_getElem hIdxLt)
  obtain ⟨_, _, hNd, _⟩ := hfv.base_valid.resolved_valid.funcs_outputs_valid sf.orig hSfP.orig_mem o (by rw [hOuts]; exact List.mem_cons_self)
  exact ⟨hInpP.bounds_safe, hInpP.outputSlice_safe, hNd⟩

end AffineCopyHelpers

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
  unfold buildForwardTransform at hBuild
  obtain ⟨copyOp, isPadded, o, sinp, hk, hOuts, hInp, hBuild⟩ := copyHeader_eq_some hBuild
  obtain ⟨hMulti, hBuild⟩ := if_none_eq_some hBuild; obtain ⟨hSl, hBuild⟩ := if_none_eq_some hBuild
  obtain ⟨hOC, hBuild⟩ := if_none_eq_some hBuild
  cases hSrc : fp.base.findNode? sinp.orig.buffer with | none => simp only [hSrc] at hBuild; cases hBuild | some srcNode =>
  cases hDst : fp.base.findNode? o.buffer with | none => simp only [hSrc, hDst] at hBuild; cases hBuild | some dstNode =>
  simp only [hSrc, hDst] at hBuild
  obtain ⟨hRankBad, hBuild⟩ := if_none_eq_some hBuild; simp_bool at hRankBad
  cases hAn : analyzeAffineCopyAxes srcNode.expr.dims.length o.dims sinp.bounds with | none => simp only [hAn] at hBuild; cases hBuild | some pairs =>
  simp only [hAn, Option.map_eq_some_iff] at hBuild; rcases hBuild with ⟨ek, hEk, rfl⟩
  obtain ⟨hSBLen, hPLenD, hPLenS, _, _⟩ := analyzeAffineCopyAxes_spec hAn
  obtain ⟨hBoundsSafe, _, hODimsNd⟩ := copyFunc_input_props hfv hSf hOuts hInp
  have hSlAllNone := all_isNone_of_not_any_isSome hSl
  refine ⟨srcNode, dstNode, sinp, o, copyOp, hSrc, hDst, hk, hOuts, hInp, rfl, rfl, rfl, rfl,
    fun hp => by dsimp only at hp; cases h0 : decide (sf.inputs.length > 1) <;> simp [hp, h0] at hMulti ⊢,
    hSlAllNone, by cases h0 : sinp.outputCrop.all isUnconstrainedInterval <;> simp [h0] at hOC ⊢, rfl,
    by simp [hPLenD]; omega, by simp [hPLenD]; omega, by simp, fun off hm => by
      obtain ⟨⟨_, _⟩, hmp, rfl⟩ := List.mem_map.mp hm; obtain ⟨dst_d, hLt, hGet⟩ := List.getElem_of_mem hmp
      exact (affineAxis_pair_info hAn hBoundsSafe (by rw [List.getElem?_eq_getElem hLt, hGet])).2.1,
    and_use_left (by
      rcases if_some_eq_some hEk with ⟨hC1, rfl⟩ | ⟨_, hEk⟩
      · simp_bool at hC1
        exact ⟨by omega, hC1.1.1, hC1.1.2, hC1.2, fun h rn hRn => by simp only [hRn] at h; exact Bool.or_eq_true _ _ |>.mp h⟩
      · rcases if_some_eq_some hEk with ⟨hC2, rfl⟩ | ⟨_, hEk⟩
        · simp_bool at hC2
          exact ⟨hC2.1.1.2, rfl, by omega, hC2.2, hC2.1.1.1.2, hC2.1.2, fun h rn hRn => by simp only [hRn] at h; exact Bool.or_eq_true _ _ |>.mp h⟩
        · cases hRn : fp.base.findNode? (af.findRoot srcNode.sym) with | none => simp only [hRn, Bool.and_false, Bool.false_and, Bool.false_eq_true, ↓reduceIte] at hEk; cases hEk | some rn =>
          simp only [hRn] at hEk
          obtain ⟨hC3, hEk⟩ := if_else_none_eq_some hEk; simp_bool at hC3
          obtain ⟨hFoldOffOk, hEk⟩ := if_else_none_eq_some hEk
          rcases if_some_eq_some hEk with ⟨hC4, rfl⟩ | ⟨_, hEk⟩
          · simp_bool at hC4; exact ⟨by omega, hC3.1.1, hC4.1, hC4.2, fun h => by cases h⟩
          · cases hEk
            refine ⟨rfl, rfl, by omega, hC3.1.1, ⟨rn, rfl, hC3.1.2.1.1, hC3.1.2.1.2, hC3.1.2.2⟩, hC3.2, fun d hd => ?_⟩
            refine ⟨by simp [List.getD_eq_getElem?_getD, List.getElem?_range hd], fun hInhT => ?_⟩
            have hAll := List.all_eq_true.mp hFoldOffOk d (List.mem_range.mpr hd); simp_bool at hAll; rw [hInhT] at hAll; exact hAll.resolve_left (by decide)) fun hEmitSpec => ⟨?_, ?_⟩⟩
  · intro fnEnv ρ offVals sliceVals hOffM c
    rw [mapM_except_eq_ok_iff]; refine ⟨by rw [evalEdgeMap_length]; exact hSBLen, fun sd iv v hIv hV => ?_⟩
    have hSdLt : sd < srcNode.expr.dims.length := by have := (List.getElem?_eq_some_iff.mp hIv).1; omega
    obtain ⟨dst_d, hDstLt, off, hPr⟩ := affineAxis_surj hAn hSdLt
    obtain ⟨hOLen, hOAll⟩ := list_mapM_except_ok_iff.mp hOffM; have hOvLt : dst_d < offVals.length := by simp at hOLen; omega
    have hOffEv := hOAll dst_d off offVals[dst_d] (by rw [List.getElem?_map, hPr]; rfl) (List.getElem?_eq_getElem hOvLt)
    obtain ⟨iv', lo, hIv', hMin, hEv⟩ := (affineAxis_pair_info hAn hBoundsSafe hPr).2.2 hODimsNd fnEnv ρ c offVals[dst_d] hOffEv
    rw [hIv, Option.some.injEq] at hIv'; subst iv'; rw [hMin]; dsimp only; rw [hEv, Except.ok.injEq]; dsimp only at hEmitSpec
    cases ek with
    | sliceView _ => exact hEmitSpec.elim
    | cropOnly _ =>
      have hIdAt := (isIdentityPerm_spec hEmitSpec.2.1).2 dst_d (by omega); rw [List.getElem?_map, hPr] at hIdAt; simp at hIdAt; subst dst_d
      have h0 := offVals_getD_eq_zero hOffM hEmitSpec.2.2.1 (i := sd)
      simp only [evalEdgeMap, List.getElem?_map, List.getElem?_range hSdLt, Option.map_some, Option.some.injEq] at hV
      simp only [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hOvLt, Option.getD_some] at h0; omega
    | transposeView perm _ =>
      obtain ⟨_, rfl, _, hBij, hAll0, _, _⟩ := hEmitSpec; have h0 := offVals_getD_eq_zero hOffM hAll0 (i := dst_d)
      simp only [evalEdgeMap, List.getElem?_map, List.getElem?_range hSdLt, Option.map_some,
        isBijectivePerm_find? hBij (by rw [List.getElem?_map, hPr]; rfl), Option.some.injEq] at hV
      simp only [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hOvLt, Option.getD_some] at h0; omega
    | shiftedMakeBuffer _ _ =>
      have hIdAt := (isIdentityPerm_spec hEmitSpec.2.2.2.1).2 dst_d (by omega); rw [List.getElem?_map, hPr] at hIdAt; simp at hIdAt; subst dst_d
      simp only [evalEdgeMap, List.getElem?_map, List.getElem?_range hSdLt, Option.map_some, Option.some.injEq] at hV
      rw [← hV]; simp [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hOvLt]
  · intro fnEnv ρ outBox inOptBox hOBLen hEvIB
    apply list_mapM_except_exists; intro _ hoff
    obtain ⟨⟨_, _⟩, hMemP, rfl⟩ := List.mem_map.mp hoff; obtain ⟨dst_d, hDstLt, hPr⟩ := List.getElem_of_mem hMemP
    exact affineAxis_evalOff_ok hfv hSf hOuts hDst hBoundsSafe hAn hOBLen hEvIB
      (by rw [List.getElem?_eq_getElem hDstLt, hPr]) (by rw [unslicedDim_of_all_none hSlAllNone]; omega)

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
  unfold buildBackwardTransform at hBuild
  obtain ⟨copyOp, isPadded, o, sinp, hk, hOuts, hInp, hBuild⟩ := copyHeader_eq_some hBuild
  cases hSrc : fp.base.findNode? sinp.orig.buffer with | none => simp only [hSrc] at hBuild; cases hBuild | some srcNode =>
  cases hDst : fp.base.findNode? o.buffer with | none => simp only [hSrc, hDst] at hBuild; cases hBuild | some dstNode =>
  simp only [hSrc, hDst] at hBuild
  obtain ⟨hODBad, hBuild⟩ := if_none_eq_some hBuild; simp_bool at hODBad
  obtain ⟨hSlBad, hBuild⟩ := if_none_eq_some hBuild; obtain ⟨hNoSlBad, hBuild⟩ := if_none_eq_some hBuild
  cases hAn : analyzeAffineCopyAxes srcNode.expr.dims.length o.dims sinp.bounds with | none => simp only [hAn] at hBuild; cases hBuild | some pairs =>
  simp only [hAn] at hBuild; split at hBuild <;> [cases hBuild; rename_i invPairs hInv]
  simp only [Option.map_eq_some_iff] at hBuild; rcases hBuild with ⟨ek, hEk, rfl⟩
  obtain ⟨hSBLen, hPLenD, hPLenS, _, _⟩ := analyzeAffineCopyAxes_spec hAn; obtain ⟨hInvLen, hInvSpec, hInvMem⟩ := invPairs_spec hInv
  obtain ⟨hBoundsSafe, hOSSafe, hODimsNd⟩ := copyFunc_input_props hfv hSf hOuts hInp
  refine ⟨srcNode, dstNode, sinp, o, copyOp, hSrc, hDst, hk, hOuts, hInp, rfl, rfl, rfl, rfl, rfl,
    by simp [hInvLen], by simp [hInvLen], by simp, fun off hm => by
      obtain ⟨_, _, _, hPr, rfl, _⟩ := hInvMem off hm; exact simpNegOff_safe (affineAxis_pair_info hAn hBoundsSafe hPr).2.1,
    fun _ hs? _ he => exprSafe_of_optListSafe hOSSafe (he ▸ hs?), and_use_left (by
      by_cases hHasSl : sinp.outputSlice.any Option.isSome = true
      · simp only [hHasSl, ↓reduceIte] at hEk hSlBad; simp only [Bool.true_and, Bool.or_eq_true, bne_iff_ne, not_or, Decidable.not_not] at hSlBad
        obtain ⟨hCond, hEk⟩ := if_else_none_eq_some hEk; cases hEk
        simp only [Bool.and_eq_true, List.all_eq_true, List.mem_range, beq_iff_eq, decide_eq_true_eq] at hCond
        exact ⟨by cases isPadded <;> simp at hSlBad ⊢, rfl, hCond.2, hSlBad.1, List.all_eq_true.mpr hCond.1.2, hCond.1.1⟩
      · simp only [hHasSl, Bool.false_eq_true, ↓reduceIte] at hEk
        have hAllNone := all_isNone_of_not_any_isSome hHasSl
        have hRankEq : srcNode.expr.dims.length = dstNode.expr.dims.length := by
          cases h0 : sinp.outputSlice.any Option.isSome <;> simp [h0] at hHasSl hNoSlBad ⊢; exact hNoSlBad
        rcases if_some_eq_some hEk with ⟨hC1, rfl⟩ | ⟨_, hEk⟩
        · simp_bool at hC1; exact ⟨rfl, hAllNone, hRankEq, hRankEq ▸ hC1.1, hC1.2⟩
        · rcases if_some_eq_some hEk with ⟨hC2, rfl⟩ | ⟨_, hEk⟩
          · simp_bool at hC2; exact ⟨rfl, hAllNone, hC2.1.2, rfl, hRankEq, hRankEq ▸ hC2.2, hC2.1.1.2⟩
          · cases hRn : fp.base.findNode? (af.findRoot dstNode.sym) with | none => simp only [hRn, Bool.and_false, Bool.false_and, Bool.false_eq_true, ↓reduceIte] at hEk; cases hEk | some rn =>
            simp only [hRn] at hEk; obtain ⟨hC3, hEk⟩ := if_else_none_eq_some hEk; cases hEk; simp_bool at hC3
            exact ⟨rfl, rfl, hAllNone, hRankEq, hRankEq ▸ hC3.1.1, ⟨rn, rfl, hC3.1.2.1.1, hC3.1.2.1.2, hC3.1.2.2⟩, hC3.2, fun d hd => by simp [List.getD_eq_getElem?_getD, hd]⟩)
    fun hEmitSpec => ⟨?_, ?_⟩⟩
  · intro fnEnv ρ offVals sliceVals hOffM hSlM; dsimp only at hEmitSpec; constructor
    · intro c; rw [mapM_except_eq_ok_iff]; refine ⟨by simp [hSBLen], fun sd iv v hIv hV => ?_⟩
      have hSdLt : sd < srcNode.expr.dims.length := by have := (List.getElem?_eq_some_iff.mp hIv).1; omega
      simp only [List.getElem?_map, List.getElem?_range hSdLt, Option.map_some, Option.some.injEq] at hV; subst v
      obtain ⟨dst_d, _, off, hPr, hInvAt, hOdLt⟩ := hInvSpec sd hSdLt
      obtain ⟨iv', lo, hIv', hMin, hEv⟩ := affineAxis_eval_bwd hAn hBoundsSafe hODimsNd hOffM _ hPr hInvAt
      rw [hIv, Option.some.injEq] at hIv'; subst iv'; rw [hMin]; dsimp only; rw [hEv, Except.ok.injEq]
      cases ek with
      | sliceView _ =>
        obtain ⟨_, rfl, hSlLe, hRankAdd, hAll0, hPerm⟩ := hEmitSpec; obtain ⟨hLenS, hMatchS⟩ := mapM_optExpr_isSome_match hSlM
        have := unslicedDim_injective sinp.outputSlice (by simpa [hInvAt] using hPerm sd hSdLt); subst dst_d
        rw [evalEdgeMap, dropSlicedCoords_evalEdgeMap_sliceView hLenS hMatchS hRankAdd hSlLe c, offVals_getD_eq_zero hOffM hAll0]
        simp only [List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_range hSdLt, Option.map_some, Option.getD_some]; omega
      | cropOnly _ =>
        obtain ⟨_, hAN, hRankEq, hId, hAll0⟩ := hEmitSpec; have := idPerm_invPairs_eq hSdLt hAN hId hInvAt; subst dst_d
        rw [dropSlicedCoords_of_all_none_alias _ hAN, offVals_getD_eq_zero hOffM hAll0]
        simp only [evalEdgeMap, List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_range (by omega : sd < dstNode.expr.dims.length), Option.map_some, Option.getD_some]; omega
      | transposeView perm _ =>
        obtain ⟨_, hAN, _, rfl, _, hBij, hAll0⟩ := hEmitSpec; rw [unslicedDim_of_all_none hAN] at hInvAt hOdLt
        rw [dropSlicedCoords_of_all_none_alias _ hAN, offVals_getD_eq_zero hOffM hAll0]
        simp only [evalEdgeMap, List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_range hOdLt, Option.map_some,
          isBijectivePerm_find? hBij (by rw [List.getElem?_map, hInvAt]; rfl), Option.getD_some]; omega
      | shiftedMakeBuffer _ _ =>
        obtain ⟨_, _, hAN, hRankEq, hId, _, _, _⟩ := hEmitSpec; have := idPerm_invPairs_eq hSdLt hAN hId hInvAt; subst dst_d
        rw [dropSlicedCoords_of_all_none_alias _ hAN]
        simp only [evalEdgeMap, List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_range (by omega : sd < dstNode.expr.dims.length), Option.map_some, Option.getD_some]; omega
    · intro cP cSrc hSliceMat hSrcEv; obtain ⟨hSrcLen, hSrcAll⟩ := mapM_except_eq_ok_iff.mp hSrcEv
      have hCSrcAt : ∀ {sd dst_d off}, pairs[dst_d]? = some (sd, off) → invPairs[sd]? = some (unslicedDim sinp.outputSlice dst_d, simpNegOff off) →
          cSrc.getD sd 0 = (dropSlicedCoords sinp.outputSlice cP).getD dst_d 0 + (-offVals.getD sd 0) := fun {sd _ _} hPr hInvAt => by
        obtain ⟨iv', lo, hIv', hMin, hEv⟩ := affineAxis_eval_bwd hAn hBoundsSafe hODimsNd hOffM (dropSlicedCoords sinp.outputSlice cP) hPr hInvAt
        have hSdC : sd < cSrc.length := by have := (List.getElem?_eq_some_iff.mp hIv').1; omega
        have hAt := hSrcAll sd iv' cSrc[sd] hIv' (List.getElem?_eq_getElem hSdC)
        rw [hMin] at hAt; dsimp only at hAt; rw [hEv, Except.ok.injEq] at hAt; simpa [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hSdC] using hAt.symm
      cases ek with
      | sliceView _ =>
        obtain ⟨_, rfl, hSlLe, hRankAdd, hAll0, hPerm⟩ := hEmitSpec; obtain ⟨hLenS, hMatchS⟩ := mapM_optExpr_isSome_match hSlM
        refine evalEdgeMap_ins_of_dropSlicedCoords hLenS hMatchS hSlLe hSliceMat fun sd hsd => ?_
        have hSdLt : sd < srcNode.expr.dims.length := by dsimp only at hsd; omega
        obtain ⟨dst_d, _, _, hPr, hInvAt, _⟩ := hInvSpec sd hSdLt
        have := unslicedDim_injective sinp.outputSlice (by simpa [hInvAt] using hPerm sd hSdLt); subst dst_d
        dsimp only; rw [hCSrcAt hPr hInvAt, offVals_getD_eq_zero hOffM hAll0]; omega
      | cropOnly _ =>
        obtain ⟨_, hAN, hRankEq, hId, hAll0⟩ := hEmitSpec; refine List.map_congr_left fun sd hsd => ?_
        have hSdLt : sd < srcNode.expr.dims.length := hRankEq.symm ▸ List.mem_range.mp hsd
        obtain ⟨dst_d, _, _, hPr, hInvAt, _⟩ := hInvSpec sd hSdLt; have := idPerm_invPairs_eq hSdLt hAN hId hInvAt; subst dst_d
        rw [hCSrcAt hPr hInvAt, dropSlicedCoords_of_all_none_alias _ hAN, offVals_getD_eq_zero hOffM hAll0]; omega
      | transposeView perm _ =>
        obtain ⟨_, hAN, _, rfl, hRankEq, hBij, hAll0⟩ := hEmitSpec; refine List.map_congr_left fun pd hpd => ?_
        obtain ⟨sd, hsd, hPermAt⟩ := (isBijectivePerm_spec hBij).2.2.2 pd (hRankEq.symm ▸ List.mem_range.mp hpd)
        obtain ⟨dst_d, _, _, hPr, hInvAt, _⟩ := hInvSpec sd hsd
        rw [isBijectivePerm_find? hBij hPermAt]; dsimp only; rw [List.getElem?_map, hInvAt, unslicedDim_of_all_none hAN] at hPermAt; simp at hPermAt; subst pd
        rw [hCSrcAt hPr hInvAt, dropSlicedCoords_of_all_none_alias _ hAN, offVals_getD_eq_zero hOffM hAll0]; omega
      | shiftedMakeBuffer _ _ =>
        obtain ⟨_, _, hAN, hRankEq, hId, _, _, _⟩ := hEmitSpec; refine List.map_congr_left fun sd hsd => ?_
        have hSdLt : sd < srcNode.expr.dims.length := hRankEq.symm ▸ List.mem_range.mp hsd
        obtain ⟨dst_d, _, _, hPr, hInvAt, _⟩ := hInvSpec sd hSdLt; have := idPerm_invPairs_eq hSdLt hAN hId hInvAt; subst dst_d
        rw [hCSrcAt hPr hInvAt, dropSlicedCoords_of_all_none_alias _ hAN]; omega
  · intro fnEnv ρ outBox inOptBox hOBLen hEvIB
    apply list_mapM_except_exists; intro _ hoffE
    obtain ⟨_, _, _, hPr, rfl, hOdLt⟩ := hInvMem _ hoffE
    obtain ⟨v, hvE⟩ := affineAxis_evalOff_ok hfv hSf hOuts hDst hBoundsSafe hAn hOBLen hEvIB hPr hOdLt
    exact ⟨-v, simpNegOff_eval hvE (affineAxis_pair_info hAn hBoundsSafe hPr).2.1.1⟩

theorem findNode?_basic {spec : PipelineSpec} {fp : FoldedPipeline}
    (hfv : FoldedValid spec fp) {sym : Var} {n : BufferNode}
    (hFind : fp.base.findNode? sym = some n) :
    FoundNodeInfo spec fp.base sym n :=
  hfv.base_valid.findNode?_info hFind

theorem boxSafe_to_true {P : Var → Prop} {bx : BoxExpr} (h : BoxSafe P bx) :
    BoxSafe (fun _ => True) bx := fun iv hiv =>
  let h1 := h iv hiv; ⟨fun e he => ⟨(h1.1 e he).1, (h1.1 e he).2.1, fun _ _ => trivial⟩, fun e he => ⟨(h1.2 e he).1, (h1.2 e he).2.1, fun _ _ => trivial⟩⟩

theorem findNode?_storeAt_lt {spec : PipelineSpec} {fp : FoldedPipeline}
    (hfv : FoldedValid spec fp) {sym : Var} {n : BufferNode}
    (hFind : fp.base.findNode? sym = some n)
    (hUsed : n.isInput = true ∨ n.isOutput = true ∨ n.isConstant = true ∨ (spec.findProducer? sym).isSome = true) :
    n.storeAt < spec.loops.size ∧
    ∃ origBox, fp.rawBoundsAt n.storeAt sym = some origBox ∧
      origBox.length = n.expr.dims.length ∧
      BoxSafe (OkVarAtFoldScope fp n.storeAt) origBox ∧
      (sym ∉ spec.inputs → isBoundedBox origBox = true) := by
  have hv := hfv.base_valid.resolved_valid; have hInfo := findNode?_basic hfv hFind
  have hbMem := hInfo.expr_mem; have hbSym := hInfo.expr_sym_eq
  have hStLt : n.storeAt < spec.loops.size := by
    rw [hInfo.storeAt_eq]
    by_cases hExt : n.expr.sym ∈ spec.inputs ∨ n.expr.sym ∈ spec.outputs ∨ n.expr.constant.isSome = true
    · rw [← hbSym, hv.storeAt_ext_zero n.expr hbMem hExt]; exact Nat.zero_lt_succ _
    · push Not at hExt
      rcases hUsed with hI | hO | hC | hP
      · exact absurd (hbSym ▸ decide_eq_true_eq.mp (hInfo.isInput_eq ▸ hI)) hExt.1
      · exact absurd (hbSym ▸ decide_eq_true_eq.mp (hInfo.isOutput_eq ▸ hO)) hExt.2.1
      · exact absurd (hInfo.isConstant_eq ▸ hC) hExt.2.2
      · obtain ⟨f, hf⟩ := Option.isSome_iff_exists.mp hP
        rw [← hbSym]; exact (hv.storeAt_internal_valid n.expr hbMem hExt.1 hExt.2.1 (by cases h0 : n.expr.constant <;> simp [h0] at hExt ⊢) f (hbSym ▸ hf)).1
  obtain ⟨rawB, _, hRaw, _, hLen, _, hSafe, _, hBnd⟩ := hfv.bounds_complete n.storeAt hStLt n.expr hbMem
  rw [hbSym] at hRaw hBnd; exact ⟨hStLt, rawB, hRaw, hLen, hSafe, fun hni => (hBnd hni).1⟩

theorem okVarAtScope_zero_to_foldScope {spec : PipelineSpec} {fp : FoldedPipeline}
    (hfv : FoldedValid spec fp) {r : LoopRef} (hr : r < spec.loops.size) {v : Var}
    (hv : OkVarAtScope spec fp.base.resolved fp.base.sanitizer 0 v) :
    OkVarAtFoldScope fp r v :=
  okVarAtFoldScope_mono hfv.base_valid.spec_eq
    (LoopNest.root_ancestor hfv.base_valid.resolved_valid.tree_wf hr)
    (Or.inl (hfv.base_valid.spec_eq.symm ▸ hv))

end Slinky.Builder
