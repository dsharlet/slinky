/-
PhiExtExcept, TryAliasInv, and tryAliasTarget soundness & completeness.
-/

module

public import Slinky.Builder.InPlace.RedexWrapper

@[expose] public section

namespace Slinky.Builder

/-! #### 4.5 `PhiExtExcept`, `TryAliasInv`, and `tryAliasTarget` Verification -/

/-- Extension of `φ` to `φ'` that removes `idA` from the domain (`φ' idA = none`), preserves all
    other existing bindings of `φ`, and maps any newly introduced bindings strictly into fresh
    allocations (`≥ hOpt.allocs.length` / `≥ hOrig.allocs.length`). -/
def PhiExtExcept (idA : AllocId) (hOpt hOrig : Heap) (φ φ' : AllocId → Option AllocId) : Prop :=
  φ' idA = none ∧
  (∀ id1 id2, id1 ≠ idA → φ id1 = some id2 → φ' id1 = some id2) ∧
  (∀ id1 id2, φ' id1 = some id2 →
    (id1 ≠ idA ∧ φ id1 = some id2) ∨
    (hOpt.allocs.length ≤ id1.id ∧ hOrig.allocs.length ≤ id2.id))

theorem heap_freeIfAlive_get?_ne (h : Heap) {id target : AllocId} (hne : id ≠ target) :
    (h.freeIfAlive target).get? id = h.get? id := by
  unfold Heap.freeIfAlive Heap.get?
  cases h.allocs[target.id]? with
  | none => rfl
  | some _ => dsimp only; split; exact List.getElem?_set_ne (Ne.symm fun heq => hne (by var_omega)); rfl

theorem heap_freeIfAlive_length (h : Heap) (target : AllocId) :
    (h.freeIfAlive target).allocs.length = h.allocs.length := by
  unfold Heap.freeIfAlive; cases h.allocs[target.id]? with | none => rfl | some _ => dsimp only; split <;> simp

private theorem phiDrop_eq_some {idA id1 id2 : AllocId} {φ' : AllocId → Option AllocId}
    (h : (if id1 == idA then none else φ' id1) = some id2) : id1 ≠ idA ∧ φ' id1 = some id2 := by
  split at h; · cases h
  · rename_i hN; simp_bool at hN; exact ⟨hN, h⟩

private theorem not_mem_of_any_false {α : Type} {xs : List α} {p : α → Bool}
    (h : xs.any p = false) {x : α} (hp : p x = true) : x ∉ xs := fun hm => by
  have := List.any_eq_true.mpr ⟨x, hm, hp⟩; rw [this] at h; cases h

/-- Exiting the rewritten `allocate symB` scope drops `idA` from `φ'`, clears the cell-agreement
    mask back to `True`, frees `idB` on the original heap, and establishes `PhiExtExcept idA`. -/
theorem stateRel_drop_idA_free_idB {n₀ : Nat} {idA idB : AllocId}
    {φ φ' : AllocId → Option AllocId} {mask' : AllocId → Coord → Prop}
    {stOpt stOrig stOrig1 stOpt' stOrig' : RuntimeState}
    (hSt' : StateRel n₀ φ' mask' stOpt' stOrig')
    (hMask' : ∀ id, id ≠ idA → ∀ k, mask' id k)
    (hExt : PhiExt stOpt.heap stOrig1.heap (fun id => if id == idA then some idB else φ id) φ')
    (hN0LeOrig : n₀ ≤ stOrig.heap.allocs.length)
    (hIdBEq : idB.id = stOrig.heap.allocs.length)
    (hOrig1Len : stOrig.heap.allocs.length ≤ stOrig1.heap.allocs.length) :
    let φDrop : AllocId → Option AllocId := fun id => if id == idA then none else φ' id
    StateRel n₀ φDrop (fun _ _ => True) stOpt' { stOrig' with heap := stOrig'.heap.freeIfAlive idB } ∧
    PhiExtExcept idA stOpt.heap stOrig.heap φ φDrop := by
  have hφA : φ' idA = some idB := hExt.1 idA idB (by simp)
  dsimp only
  refine ⟨hSt'.withHeapOrig {
    n0_le_opt := hSt'.1.n0_le_opt, n0_le_orig := by rw [heap_freeIfAlive_length]; exact hSt'.1.n0_le_orig
    init_fixed := fun id hid => by
      obtain ⟨h1, _, h3⟩ := hSt'.1.init_fixed id hid
      have hNeA : id ≠ idA := fun hEq => by subst hEq; have := congrArg AllocId.id (Option.some.inj (hφA.symm.trans h1)); omega
      exact ⟨by simp [beq_false_of_ne hNeA, h1], fun _ => trivial,
        by rw [heap_freeIfAlive_get?_ne _ (fun hEq => by rw [hEq] at hid; omega)]; exact h3⟩
    dom_lt := fun id1 id2 hφ => by
      have hD := hSt'.1.dom_lt id1 id2 (phiDrop_eq_some hφ).2; exact ⟨hD.1, by rw [heap_freeIfAlive_length]; exact hD.2⟩
    inj := fun i1 j1 i2 h1 h2 => hSt'.1.inj i1 j1 i2 (phiDrop_eq_some h1).2 (phiDrop_eq_some h2).2
    mask_fresh := fun _ _ _ => trivial
    alloc_rel := fun id1 id2 a1 a2 hφ hG1 hG2 => by
      obtain ⟨hA, hφ'⟩ := phiDrop_eq_some hφ
      rw [heap_freeIfAlive_get?_ne _ (fun hEq => hA (hSt'.1.inj id1 idA idB (by rwa [← hEq]) hφA))] at hG2
      obtain ⟨hComp, hCells⟩ := hSt'.1.alloc_rel id1 id2 a1 a2 hφ' hG1 hG2
      exact ⟨hComp, fun hAl k _ => hCells hAl k (hMask' id1 hA k)⟩
  }, ⟨by simp, fun id1 id2 hNeA hφ => by
      simp only [beq_false_of_ne hNeA, Bool.false_eq_true, ↓reduceIte]
      exact hExt.1 id1 id2 (by simp [beq_false_of_ne hNeA, hφ]),
    fun id1 id2 hφ => by
      obtain ⟨hA, hφ'⟩ := phiDrop_eq_some hφ
      rcases hExt.2 id1 id2 hφ' with hOld | ⟨hGe1, hGe2⟩
      · simp only [beq_false_of_ne hA, Bool.false_eq_true, ↓reduceIte] at hOld; exact Or.inl ⟨hA, hOld⟩
      · exact Or.inr ⟨hGe1, Nat.le_trans hOrig1Len hGe2⟩⟩⟩

/-- Exiting the outer rewritten `allocate symA` scope frees both `idA` (opt) and `idAOrig` (orig)
    and upgrades `PhiExtExcept idA` back to a full `PhiExt`. -/
theorem stateRel_outer_alloc_drop {n₀ : Nat} {idA idAOrig : AllocId}
    {φ0 φ' : AllocId → Option AllocId}
    {st0Opt st0Orig st1Opt st1Orig stBodyOpt stBodyOrig : RuntimeState}
    (hSt0 : StateRel n₀ φ0 (fun _ _ => True) st0Opt st0Orig)
    (hStBody : StateRel n₀ φ' (fun _ _ => True) stBodyOpt stBodyOrig)
    (hExt : PhiExtExcept idA st1Opt.heap st1Orig.heap
      (fun id => if id == idA then some idAOrig else φ0 id) φ')
    (hIdAEq : idA.id = st0Opt.heap.allocs.length)
    (hIdAOrigEq : idAOrig.id = st0Orig.heap.allocs.length)
    (h1OptLen : st1Opt.heap.allocs.length = st0Opt.heap.allocs.length + 1)
    (h1OrigLen : st1Orig.heap.allocs.length = st0Orig.heap.allocs.length + 1) :
    StateRel n₀ φ' (fun _ _ => True)
      { stBodyOpt with heap := stBodyOpt.heap.freeIfAlive idA }
      { stBodyOrig with heap := stBodyOrig.heap.freeIfAlive idAOrig } ∧
    PhiExt st0Opt.heap st0Orig.heap φ0 φ' := by
  have hNoRangeAOrig : ∀ id1, φ' id1 ≠ some idAOrig := fun id1 hEq => by
    rcases hExt.2.2 id1 idAOrig hEq with ⟨hNeA, h1⟩ | ⟨_, _⟩
    · simp only [beq_false_of_ne hNeA, Bool.false_eq_true, ↓reduceIte] at h1
      have := (hSt0.1.dom_lt id1 idAOrig h1).2; omega
    · omega
  refine ⟨hStBody.withHeaps {
    n0_le_opt := by rw [heap_freeIfAlive_length]; exact hStBody.1.n0_le_opt
    n0_le_orig := by rw [heap_freeIfAlive_length]; exact hStBody.1.n0_le_orig
    init_fixed := fun id hid => by
      obtain ⟨h1, _, h3⟩ := hStBody.1.init_fixed id hid
      exact ⟨h1, fun _ => trivial, by
        rw [heap_freeIfAlive_get?_ne _ (fun hEq => by rw [hEq] at hid; have := hSt0.1.n0_le_opt; omega),
            heap_freeIfAlive_get?_ne _ (fun hEq => by rw [hEq] at hid; have := hSt0.1.n0_le_orig; omega)]
        exact h3⟩
    dom_lt := fun id1 id2 hφ => by
      have hD := hStBody.1.dom_lt id1 id2 hφ
      exact ⟨by rw [heap_freeIfAlive_length]; exact hD.1, by rw [heap_freeIfAlive_length]; exact hD.2⟩
    inj := hStBody.1.inj, mask_fresh := fun _ _ _ => trivial
    alloc_rel := fun id1 id2 a1 a2 hφ hG1 hG2 => by
      have hNeA : id1 ≠ idA := fun hEq => by rw [hEq, hExt.1] at hφ; cases hφ
      have hNeAO : id2 ≠ idAOrig := fun hEq => hNoRangeAOrig id1 (hEq ▸ hφ)
      rw [heap_freeIfAlive_get?_ne _ hNeA] at hG1; rw [heap_freeIfAlive_get?_ne _ hNeAO] at hG2
      exact hStBody.1.alloc_rel id1 id2 a1 a2 hφ hG1 hG2
  }, ⟨fun id1 id2 hφ => by
      have hNeA : id1 ≠ idA := fun hEq => by have := (hSt0.1.dom_lt id1 id2 hφ).1; rw [hEq] at this; omega
      exact hExt.2.1 id1 id2 hNeA (by simp [beq_false_of_ne hNeA, hφ]),
    fun id1 id2 hφ => by
      rcases hExt.2.2 id1 id2 hφ with ⟨hNeA, h1⟩ | ⟨_, _⟩
      · simp only [beq_false_of_ne hNeA, Bool.false_eq_true, ↓reduceIte] at h1; exact Or.inl h1
      · exact Or.inr ⟨by omega, by omega⟩⟩⟩

/-! ##### Pure `evalDimExpr` Characterization & `dimExprListEquiv` -/

private def PureOptIntOk (fnEnv : PureExprEnv) (env : Env) (defV v : Int) : Option Expr → Prop
  | none => v = defV | some e => evalPureInt fnEnv env e = .ok v

private theorem evalOptIntExpr_ok_iff_pure {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {env : Env} {st st' : RuntimeState} {e? : Option Expr} {defV v : Int} (hp : isPureOptExpr e? = true) :
    evalOptIntExpr fnEnv td env st e? defV = .ok (v, st') ↔ PureOptIntOk fnEnv env defV v e? ∧ st' = st := by
  cases e? with | none => simp [evalOptIntExpr, PureOptIntOk, eq_comm] | some _ => exact evalIntExpr_ok_iff_evalPureInt_ok hp

private theorem evalIntervalExpr_ok_iff_pure {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {env : Env} {st st' : RuntimeState} {iv : IntervalExpr} {ival : Interval} (hp : isPureIntervalExpr iv = true) :
    evalIntervalExpr fnEnv td env st iv = .ok (ival, st') ↔
      evalPureInterval fnEnv env iv = .ok (some ival.min, some ival.max) ∧ st' = st := by
  rcases iv with ⟨min?, max?⟩; rcases ival with ⟨lo, hi⟩
  match min?, max? with
  | none, _ | _, none => simp [evalIntervalExpr, evalPureInterval_iff, OptEndpointEval]
  | some _, some _ =>
    simp only [isPureIntervalExpr, isPureOptExpr, Bool.and_eq_true] at hp
    simp only [evalIntervalExpr, evalPureInterval_iff, OptEndpointEval, bind_except_eq_ok, Prod.exists,
      evalIntExpr_ok_iff_evalPureInt_ok hp.1, evalIntExpr_ok_iff_evalPureInt_ok hp.2,
      Except.ok.injEq, Prod.mk.injEq, Interval.mk.injEq]
    constructor
    · rintro ⟨_, _, ⟨h1, rfl⟩, _, _, ⟨h2, rfl⟩, ⟨rfl, rfl⟩, rfl⟩; exact ⟨⟨h1, h2⟩, rfl⟩
    · rintro ⟨⟨h1, h2⟩, rfl⟩; exact ⟨lo, _, ⟨h1, rfl⟩, hi, _, ⟨h2, rfl⟩, ⟨rfl, rfl⟩, rfl⟩

private theorem evalDimExpr_ok_iff_pure {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {env : Env} {st st' : RuntimeState} {de : DimExpr} {ds df : Int} {dv : DimVal} (hp : isPureDimExpr de = true) :
    evalDimExpr fnEnv td env st de ds df = .ok (dv, st') ↔
      evalPureInterval fnEnv env de.bounds = .ok (some dv.min, some dv.max) ∧
      PureOptIntOk fnEnv env ds dv.stride de.stride ∧
      PureOptIntOk fnEnv env df dv.foldFactor de.foldFactor ∧ st' = st := by
  rcases de with ⟨iv, str?, fl?⟩; rcases dv with ⟨lo, hi, sv, fv⟩
  simp only [isPureDimExpr, Bool.and_eq_true] at hp
  simp only [evalDimExpr, bind_except_eq_ok, Prod.exists, evalIntervalExpr_ok_iff_pure hp.1.1,
    evalOptIntExpr_ok_iff_pure hp.1.2, evalOptIntExpr_ok_iff_pure hp.2, Except.ok.injEq, Prod.mk.injEq, DimVal.mk.injEq]
  constructor
  · rintro ⟨⟨_, _⟩, _, ⟨hB, rfl⟩, _, _, ⟨hS, rfl⟩, _, _, ⟨hF, rfl⟩, ⟨rfl, rfl, rfl, rfl⟩, rfl⟩; exact ⟨hB, hS, hF, rfl⟩
  · rintro ⟨hB, hS, hF, rfl⟩; exact ⟨⟨lo, hi⟩, _, ⟨hB, rfl⟩, sv, _, ⟨hS, rfl⟩, fv, _, ⟨hF, rfl⟩, ⟨rfl, rfl, rfl, rfl⟩, rfl⟩

theorem evalDimExpr_state_indep (fnEnv : PureExprEnv) (td : TaskId → Bool)
    {env : Env} {st1 st2 : RuntimeState} {de : DimExpr} {ds df : Int} {dv : DimVal}
    (hP : isPureDimExpr de = true)
    (hEv : evalDimExpr fnEnv td env st1 de ds df = .ok (dv, st1)) :
    evalDimExpr fnEnv td env st2 de ds df = .ok (dv, st2) :=
  let ⟨hB, hS, hF, _⟩ := (evalDimExpr_ok_iff_pure hP).mp hEv; (evalDimExpr_ok_iff_pure hP).mpr ⟨hB, hS, hF, rfl⟩

theorem evalDimExprs_state_indep (fnEnv : PureExprEnv) (td : TaskId → Bool)
    {env : Env} {st1 st2 : RuntimeState} {dims : List DimExpr} {ds df : Int} {vals : List DimVal}
    (hP : dims.all isPureDimExpr = true)
    (hEv : evalDimExprs fnEnv td env st1 dims ds df = .ok (vals, st1)) :
    evalDimExprs fnEnv td env st2 dims ds df = .ok (vals, st2) := by
  unfold evalDimExprs at hEv ⊢
  suffices ∀ (xs : List DimExpr) (acc : List DimVal), xs.all isPureDimExpr = true →
      xs.foldlM (fun (acc, s) d => do let (dv, s') ← evalDimExpr fnEnv td env s d ds df; .ok (acc ++ [dv], s')) (acc, st1) = .ok (vals, st1) →
      xs.foldlM (fun (acc, s) d => do let (dv, s') ← evalDimExpr fnEnv td env s d ds df; .ok (acc ++ [dv], s')) (acc, st2) = .ok (vals, st2) from
    this dims [] hP hEv
  intro xs; induction xs with
  | nil => intro acc _ h; simp only [List.foldlM_nil, pure, Except.pure, Except.ok.injEq, Prod.mk.injEq] at h ⊢; exact ⟨h.1, trivial⟩
  | cons d rest ih =>
    intro acc hp h; simp only [List.all_cons, Bool.and_eq_true] at hp
    simp only [List.foldlM_cons, bind_except_eq_ok, Except.ok.injEq, Prod.mk.injEq, Prod.exists] at h ⊢
    rcases h with ⟨_, _, ⟨dv0, s1, hd, rfl, rfl⟩, hrest⟩
    have hEq := ((evalDimExpr_ok_iff_pure hp.1).mp hd).2.2.2; subst s1
    exact ⟨acc ++ [dv0], st2, ⟨dv0, st2, evalDimExpr_state_indep fnEnv td hp.1 hd, rfl, rfl⟩, ih _ hp.2 hrest⟩

theorem evalDimExprs_stride_one_of_isNone {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {env : Env} {st : RuntimeState} {dims : List DimExpr} {vals : List DimVal}
    (hP : dims.all isPureDimExpr = true)
    (hNone : dims.all (fun d => d.stride.isNone) = true)
    (hEv : evalDimExprs fnEnv td env st dims 1 DimVal.unfolded = .ok (vals, st)) :
    ∀ dv ∈ vals, dv.stride = 1 := by
  obtain ⟨hLen, hGet⟩ := evalDimExprs_getElem? fnEnv td env st (List.all_eq_true.mp hP) hEv
  intro dv hdv; obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hdv; have hiD : i < dims.length := hLen ▸ hi
  have hS := ((evalDimExpr_ok_iff_pure ((List.all_eq_true.mp hP) dims[i] (List.getElem_mem hiD))).mp
    (hGet i dims[i] vals[i] (List.getElem?_eq_getElem hiD) (List.getElem?_eq_getElem hi))).2.1
  have hStrN : dims[i].stride.isNone = true := (List.all_eq_true.mp hNone) dims[i] (List.getElem_mem hiD)
  cases h : dims[i].stride <;> simp [h, PureOptIntOk] at hStrN hS; exact hS

private theorem isSelfEmptyGuard?_pure_endpoints {iv : IntervalExpr} {lo hi : Expr}
    (hp : isPureIntervalExpr iv = true) (hM : isSelfEmptyGuard? iv = some (lo, hi)) :
    isPureExpr lo = true ∧ isPureExpr hi = true ∧
    iv = ⟨some (.select (.binOp .lt hi lo) (.const 1) lo), some (.select (.binOp .lt hi lo) (.const 0) hi)⟩ := by
  unfold isSelfEmptyGuard? at hM; rcases iv with ⟨min?, max?⟩; dsimp only at hM
  split at hM; swap; · cases hM
  split at hM; swap; · cases hM
  rename_i hEqs; simp_bool at hEqs
  have := exprBeq_eq_true_imp hEqs.1.1.1; have := exprBeq_eq_true_imp hEqs.1.1.2
  have := exprBeq_eq_true_imp hEqs.1.2; have := exprBeq_eq_true_imp hEqs.2
  peel_monad at hM; rcases hM with ⟨rfl, rfl⟩; subst_vars
  simp only [isPureIntervalExpr, isPureOptExpr, isPureExpr, Bool.and_eq_true] at hp; exact ⟨hp.1.2, hp.2.2, rfl⟩

private theorem evalPureExpr_lt_inv {fnEnv : PureExprEnv} {env : Env} {a b : Expr} {vc : RuntimeVal}
    (hpb : isPureExpr b = true) (h : evalPureExpr fnEnv env (.binOp .lt a b) = .ok vc) :
    ∃ va vb : Int, evalPureInt fnEnv env a = .ok va ∧ evalPureInt fnEnv env b = .ok vb ∧
      vc = .int (evalIntBinOp .lt va vb) := by
  unfold evalPureExpr at h; simp only [evalExpr, slinky_inv, Prod.exists] at h
  rcases h with ⟨_, _, ⟨rva, _, ha', _, _, hb', hBin⟩, rfl⟩
  rw [evalExpr_eq_evalPureExpr hpb] at hb'; peel_monad at hb'; rcases hb' with ⟨rvb', hpb', rfl, _⟩
  cases rva <;> cases rvb' <;> simp [evalBinOp] at hBin
  exact ⟨_, _, by unfold evalPureInt evalPureExpr; rw [ha']; rfl, by unfold evalPureInt; rw [hpb']; rfl, hBin.1.symm⟩

private theorem evalPureInt_selfGuard_pair {fnEnv : PureExprEnv} {env : Env}
    {lo hi : Expr} (hPLo : isPureExpr lo = true) (hPHi : isPureExpr hi = true) {vLo vHi : Int} :
    (evalPureInt fnEnv env (.select (.binOp .lt hi lo) (.const 1) lo) = .ok vLo ∧
     evalPureInt fnEnv env (.select (.binOp .lt hi lo) (.const 0) hi) = .ok vHi) ↔
    ∃ a b : Int, evalPureInt fnEnv env lo = .ok a ∧ evalPureInt fnEnv env hi = .ok b ∧
      vLo = (if b < a then 1 else a) ∧ vHi = (if b < a then 0 else b) := by
  constructor
  · rintro ⟨h1, h2⟩
    obtain ⟨vc1, hvc1, hBr1⟩ := evalPureInt_select_cond_inv rfl hPLo h1
    obtain ⟨vc2, hvc2, hBr2⟩ := evalPureInt_select_cond_inv rfl hPHi h2
    rw [hvc1, Except.ok.injEq] at hvc2; subst vc2
    obtain ⟨b, a, hb, ha, rfl⟩ := evalPureExpr_lt_inv hPLo hvc1
    refine ⟨a, b, ha, hb, ?_⟩
    by_cases hlt : b < a
    · have hTr : (RuntimeVal.int (evalIntBinOp .lt b a)).isTruthy = true := by simp [RuntimeVal.isTruthy, evalIntBinOp, ofBool, hlt]
      rcases hBr1 with ⟨_, h1'⟩ | ⟨hF, _⟩ <;> [skip; simp [hTr] at hF]
      rcases hBr2 with ⟨_, h2'⟩ | ⟨hF, _⟩ <;> [skip; simp [hTr] at hF]
      rw [evalPureInt_const] at h1' h2'; cases h1'; cases h2'; simp [hlt]
    · have hFl : (RuntimeVal.int (evalIntBinOp .lt b a)).isTruthy = false := by simp [RuntimeVal.isTruthy, evalIntBinOp, ofBool, hlt]
      rcases hBr1 with ⟨hT, _⟩ | ⟨_, h1'⟩ <;> [simp [hFl] at hT; skip]
      rcases hBr2 with ⟨hT, _⟩ | ⟨_, h2'⟩ <;> [simp [hFl] at hT; skip]
      rw [ha, Except.ok.injEq] at h1'; rw [hb, Except.ok.injEq] at h2'; subst h1'; subst h2'; simp [hlt]
  · rintro ⟨a, b, ha, hb, rfl, rfl⟩
    have hLt := evalPureInt_binOp (op := .lt) hPLo hb ha
    have hS1 := evalPureInt_select (c := .binOp .lt hi lo) (t := .const 1) (f := lo) rfl hPLo hLt
    have hS2 := evalPureInt_select (c := .binOp .lt hi lo) (t := .const 0) (f := hi) rfl hPHi hLt
    by_cases hlt : b < a <;> simp [evalIntBinOp, ofBool, hlt, evalPureInt_const, ha, hb] at hS1 hS2 ⊢ <;> exact ⟨hS1, hS2⟩

private theorem evalPureInterval_stripIdemEmptyGuard {fnEnv : PureExprEnv} {env : Env} :
    ∀ (fuel : Nat) {iv : IntervalExpr} {oi : Option Int × Option Int},
      isPureIntervalExpr iv = true →
      (evalPureInterval fnEnv env iv = .ok oi ↔
       evalPureInterval fnEnv env (stripIdemEmptyGuardAux fuel iv) = .ok oi) ∧
      isPureIntervalExpr (stripIdemEmptyGuardAux fuel iv) = true
  | 0, _, _, hp => ⟨Iff.rfl, hp⟩
  | fuel + 1, iv, oi, hp => by
    unfold stripIdemEmptyGuardAux
    cases hM1 : isSelfEmptyGuard? iv with
    | none => exact ⟨Iff.rfl, hp⟩
    | some p1 =>
      rcases p1 with ⟨lo1, hi1⟩; dsimp only
      obtain ⟨hPLo1, hPHi1, hIvEq⟩ := isSelfEmptyGuard?_pure_endpoints hp hM1
      have hp1 : isPureIntervalExpr ⟨some lo1, some hi1⟩ = true := by simp [isPureIntervalExpr, isPureOptExpr, hPLo1, hPHi1]
      cases hM2 : isSelfEmptyGuard? ⟨some lo1, some hi1⟩ with
      | none => exact ⟨Iff.rfl, hp⟩
      | some p2 =>
        rcases p2 with ⟨lo2, hi2⟩
        obtain ⟨hPLo2, hPHi2, hIv1Eq⟩ := isSelfEmptyGuard?_pure_endpoints hp1 hM2
        obtain ⟨hIH, hpIH⟩ := evalPureInterval_stripIdemEmptyGuard fuel (iv := ⟨some lo1, some hi1⟩) (oi := oi) hp1
        refine ⟨Iff.trans ?_ hIH, hpIH⟩
        rcases oi with ⟨lo?, hi?⟩; rw [evalPureInterval_iff, evalPureInterval_iff, hIvEq]
        cases lo? <;> cases hi? <;> simp [OptEndpointEval]
        have hIdem : ∀ {a b : Int}, evalPureInt fnEnv env lo1 = .ok a → evalPureInt fnEnv env hi1 = .ok b →
            (if b < a then 1 else a) = a ∧ (if b < a then 0 else b) = b := fun ha hb => by
          rw [Option.some.inj (congrArg IntervalExpr.min hIv1Eq)] at ha
          rw [Option.some.inj (congrArg IntervalExpr.max hIv1Eq)] at hb
          obtain ⟨x, y, _, _, rfl, rfl⟩ := (evalPureInt_selfGuard_pair hPLo2 hPHi2).mp ⟨ha, hb⟩
          by_cases h : y < x <;> simp [h]
        rw [evalPureInt_selfGuard_pair hPLo1 hPHi1]
        constructor
        · rintro ⟨_, _, ha, hb, rfl, rfl⟩; obtain ⟨h1, h2⟩ := hIdem ha hb; rw [h1, h2]; exact ⟨ha, hb⟩
        · rintro ⟨ha, hb⟩; obtain ⟨h1, h2⟩ := hIdem ha hb; exact ⟨_, _, ha, hb, h1.symm, h2.symm⟩

private theorem evalDimExpr_of_dimExprEquiv {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {env : Env} {st : RuntimeState} {dB dA : DimExpr} {defStride defFold : Int} {dv : DimVal} {st' : RuntimeState}
    (hpB : isPureDimExpr dB = true) (hpA : isPureDimExpr dA = true) (hEq : dimExprEquiv dB dA = true) :
    evalDimExpr fnEnv td env st dB defStride defFold = .ok (dv, st') ↔
    evalDimExpr fnEnv td env st dA defStride defFold = .ok (dv, st') := by
  simp only [dimExprEquiv, intervalExprEquiv, Bool.and_eq_true] at hEq
  rw [evalDimExpr_ok_iff_pure hpB, evalDimExpr_ok_iff_pure hpA, optExprBeq_eq_true_imp hEq.1.2, optExprBeq_eq_true_imp hEq.2]
  simp only [isPureDimExpr, Bool.and_eq_true] at hpB hpA
  have h1 := (evalPureInterval_stripIdemEmptyGuard 16 (fnEnv := fnEnv) (env := env) (iv := dB.bounds) (oi := (some dv.min, some dv.max)) hpB.1.1).1
  have h2 := (evalPureInterval_stripIdemEmptyGuard 16 (fnEnv := fnEnv) (env := env) (iv := dA.bounds) (oi := (some dv.min, some dv.max)) hpA.1.1).1
  rw [h1, intervalExprBeq_eq_true_imp hEq.1.1, ← h2]

theorem evalDimExprs_of_dimExprListEquiv {fnEnv : PureExprEnv} {td : TaskId → Bool} {env : Env}
    {dimsB dimsA : List DimExpr} {st : RuntimeState} {defStride defFold : Int}
    {rawDims : List DimVal} {st' : RuntimeState}
    (hpB : dimsB.all isPureDimExpr = true)
    (hpA : dimsA.all isPureDimExpr = true)
    (hEq : dimExprListEquiv dimsB dimsA = true) :
    evalDimExprs fnEnv td env st dimsB defStride defFold = .ok (rawDims, st') ↔
    evalDimExprs fnEnv td env st dimsA defStride defFold = .ok (rawDims, st') := by
  unfold evalDimExprs
  suffices ∀ (xs ys : List DimExpr) (acc : List DimVal) (s : RuntimeState),
      xs.all isPureDimExpr = true → ys.all isPureDimExpr = true → dimExprListEquiv xs ys = true →
      (xs.foldlM (fun p d => do let (dv, s') ← evalDimExpr fnEnv td env p.2 d defStride defFold; .ok (p.1 ++ [dv], s')) (acc, s) = .ok (rawDims, st') ↔
       ys.foldlM (fun p d => do let (dv, s') ← evalDimExpr fnEnv td env p.2 d defStride defFold; .ok (p.1 ++ [dv], s')) (acc, s) = .ok (rawDims, st')) from
    this dimsB dimsA [] st hpB hpA hEq
  intro xs; induction xs with
  | nil => intro ys _ _ _ _ h; cases ys <;> [exact Iff.rfl; simp [dimExprListEquiv] at h]
  | cons dB rB ih =>
    intro ys acc s hB hA h; cases ys with
    | nil => simp [dimExprListEquiv] at h
    | cons dA rA =>
      simp only [List.all_cons, dimExprListEquiv, Bool.and_eq_true] at hB hA h
      simp only [List.foldlM_cons, bind_except_eq_ok, Except.ok.injEq, Prod.mk.injEq, Prod.exists]
      exact exists₂_congr fun _ _ => and_congr
        (exists₂_congr fun _ _ => and_congr (evalDimExpr_of_dimExprEquiv hB.1 hA.1 h.1) Iff.rfl)
        (ih rA _ _ hB.2 hA.2 h.2)

/-- Unpack `checkInPlaceCompat = some kind` into its exact semantic obligations. -/
theorem checkInPlaceCompat_inv {storageA storageB : MemoryType} {esA esB : Expr}
    {dimsA dimsB : List DimExpr} {shadowed : List Var} {kind : InPlaceKind}
    (h : checkInPlaceCompat storageA esA dimsA storageB esB dimsB shadowed = some kind) :
    storageA = storageB ∧ esA = esB ∧
    isPureExpr esA = true ∧ dimsA.all isPureDimExpr = true ∧ dimsB.all isPureDimExpr = true ∧
    exprMentionsAnyVar shadowed esA = false ∧
    dimsA.any (dimExprMentionsAny shadowed) = false ∧
    dimsB.any (dimExprMentionsAny shadowed) = false ∧
    match kind with
    | .clone => dimsA.all (fun d => d.stride.isNone) = true ∧ dimExprListEquiv dimsB dimsA = true
    | .crop bounds =>
      bounds = dimsB.map (·.bounds) ∧ dimsA.length = dimsB.length ∧
      (∀ i < dimsA.length, ∀ dA dB, dimsA[i]? = some dA → dimsB[i]? = some dB → checkDimCropCompat dA dB = true) := by
  unfold checkInPlaceCompat at h; split at h; swap; · cases h
  rename_i hPre; simp_bool at hPre
  rcases hPre with ⟨⟨⟨⟨⟨⟨⟨hSt, hEsB⟩, hPEs⟩, hPDA⟩, hPDB⟩, hShEs⟩, hShDA⟩, hShDB⟩
  refine ⟨hSt, exprBeq_eq_true_imp hEsB, hPEs, hPDA, hPDB, hShEs, hShDA, hShDB, ?_⟩
  split at h
  · rename_i hCl; peel_monad at h; subst kind; simp_bool at hCl; exact hCl
  · split at h; swap; · cases h
    rename_i hCr; peel_monad at h; subst kind; simp_bool at hCr
    refine ⟨rfl, hCr.1, fun i hi dA dB hdA hdB => ?_⟩
    have hZipLt : i < (dimsA.zip dimsB).length := by rw [List.length_zip, hCr.1, Nat.min_self]; exact hCr.1 ▸ hi
    have hGet : (dimsA.zip dimsB)[i] = (dA, dB) := by
      rw [List.getElem_zip]
      exact Prod.ext (Option.some.inj ((List.getElem?_eq_getElem hi).symm.trans hdA))
        (Option.some.inj ((List.getElem?_eq_getElem (hCr.1 ▸ hi)).symm.trans hdB))
    exact (List.all_eq_true.mp hCr.2) (dA, dB) (hGet ▸ List.getElem_mem hZipLt)

/-! ##### `TryAliasInv` & Frame Combinators -/

/-- Invariant carried along the wrapper chain inside `allocate symA storageA esA dimsA` while
    `tryAliasTarget` searches for a same-scope `allocate symB` to eliminate. -/
structure TryAliasInv (fnEnv : PureExprEnv) (n₀ : Nat)
    (symA : Var) (storageA : MemoryType) (esA : Expr) (dimsA : List DimExpr)
    (idA idAOrig : AllocId) (bufAOpt bufAOrig : BufferVal)
    (esValA : Int) (rawDimsA : List DimVal)
    (envAOpt envAOrig : Env) (aliasesA shadowed : List Var)
    (φ : AllocId → Option AllocId) (stOpt stOrig : RuntimeState)
    (envOpt envOrig : Env) : Prop where
  st_rel : StateRel n₀ φ (fun _ _ => True) stOpt stOrig
  env_rel : EnvRel n₀ φ (fun _ _ => True) [] stOpt.heap envOpt envOrig
  n0_le_idA : n₀ ≤ idA.id
  phi_idA : φ idA = some idAOrig
  symA_in_shadowed : symA ∈ shadowed
  bufA_opt_val : bufAOpt = BufferVal.mk (.alloc idA) esValA (dropTrailingBroadcasts rawDimsA)
    (CoordMap.identity (dropTrailingBroadcasts rawDimsA).length)
  bufA_orig_val : bufAOrig = BufferVal.mk (.alloc idAOrig) esValA (dropTrailingBroadcasts rawDimsA)
    (CoordMap.identity (dropTrailingBroadcasts rawDimsA).length)
  esA_ge : esValA ≥ 0
  dimsA_ok : (dropTrailingBroadcasts rawDimsA).all (fun d => decide (d.allocExtent ≥ 0)) = true
  allocA_live : ∃ aA, stOpt.heap.get? idA = some aA ∧ aA.alive = true ∧
    aA.dims = dropTrailingBroadcasts rawDimsA ∧ aA.elemSize = esValA ∧ aA.storage = storageA
  esA_eval_opt : ∀ st, evalIntExpr fnEnv (fun _ => true) envAOpt st esA = .ok (esValA, st)
  dimsA_eval_opt : ∀ st, evalDimExprs fnEnv (fun _ => true) envAOpt st dimsA 1 DimVal.unfolded = .ok (rawDimsA, st)
  esA_eval_orig : ∀ st, evalIntExpr fnEnv (fun _ => true) envAOrig st esA = .ok (esValA, st)
  dimsA_eval_orig : ∀ st, evalDimExprs fnEnv (fun _ => true) envAOrig st dimsA 1 DimVal.unfolded = .ok (rawDimsA, st)
  env_symA : envOpt symA = some (.buf bufAOpt) ∧ envOrig symA = some (.buf bufAOrig)
  unshadowed_eq : ∀ v, v ∉ shadowed → envOpt v = envAOpt v ∧ envOrig v = envAOrig v
  idA_tracked : ∀ v rv, envOpt v = some rv → ValHasAllocId idA rv → v ∈ aliasesA

section TryAliasInvCombinators

variable {fnEnv : PureExprEnv} {n₀ : Nat} {symA : Var} {storageA : MemoryType} {esA : Expr}
  {dimsA : List DimExpr} {idA idAOrig : AllocId} {bufAOpt bufAOrig : BufferVal}
  {esValA : Int} {rawDimsA : List DimVal} {envAOpt envAOrig envOpt envOrig : Env}
  {aliasesA shadowed : List Var} {φ : AllocId → Option AllocId} {stOpt stOrig : RuntimeState}

local notation "Inv" => TryAliasInv fnEnv n₀ symA storageA esA dimsA idA idAOrig bufAOpt bufAOrig
  esValA rawDimsA envAOpt envAOrig

/-- Transport `TryAliasInv` across a metadata-preserving state/bijection step. -/
theorem TryAliasInv.withState (hInv : Inv aliasesA shadowed φ stOpt stOrig envOpt envOrig)
    {φ' : AllocId → Option AllocId} {stOpt' stOrig' : RuntimeState}
    (hSt' : StateRel n₀ φ' (fun _ _ => True) stOpt' stOrig')
    (hExt : PhiExt stOpt.heap stOrig.heap φ φ') (hM1 : HeapMetaPreserved stOpt.heap stOpt'.heap) :
    Inv aliasesA shadowed φ' stOpt' stOrig' envOpt envOrig where
  st_rel := hSt'; env_rel := envRel_of_step hInv.st_rel.1.n0_le_opt hInv.st_rel.1.mask_fresh hExt hM1 hInv.env_rel
  n0_le_idA := hInv.n0_le_idA; phi_idA := hExt.1 idA idAOrig hInv.phi_idA
  symA_in_shadowed := hInv.symA_in_shadowed; bufA_opt_val := hInv.bufA_opt_val
  bufA_orig_val := hInv.bufA_orig_val; esA_ge := hInv.esA_ge; dimsA_ok := hInv.dimsA_ok
  allocA_live := by
    obtain ⟨aA, hGA, hAlA, hDA, hEA, hSA⟩ := hInv.allocA_live
    obtain ⟨aA', hGA', hDA', hEA', hSA', hAlA'⟩ := hM1 idA aA hGA
    exact ⟨aA', hGA', hAlA'.trans hAlA, hDA'.trans hDA, hEA'.trans hEA, hSA'.trans hSA⟩
  esA_eval_opt := hInv.esA_eval_opt; dimsA_eval_opt := hInv.dimsA_eval_opt
  esA_eval_orig := hInv.esA_eval_orig; dimsA_eval_orig := hInv.dimsA_eval_orig
  env_symA := hInv.env_symA; unshadowed_eq := hInv.unshadowed_eq; idA_tracked := hInv.idA_tracked

/-- Frame combinator replacing environments and alias/shadow sets on `TryAliasInv`. -/
theorem TryAliasInv.withEnv (hInv : Inv aliasesA shadowed φ stOpt stOrig envOpt envOrig)
    {aliasesA' shadowed' : List Var} {envOpt' envOrig' : Env}
    (hEnv : EnvRel n₀ φ (fun _ _ => True) [] stOpt.heap envOpt' envOrig')
    (hSymASh : symA ∈ shadowed') (hEnvA : envOpt' symA = some (.buf bufAOpt) ∧ envOrig' symA = some (.buf bufAOrig))
    (hUnsh : ∀ v, v ∉ shadowed' → envOpt' v = envAOpt v ∧ envOrig' v = envAOrig v)
    (hIdA : ∀ v rv, envOpt' v = some rv → ValHasAllocId idA rv → v ∈ aliasesA') :
    Inv aliasesA' shadowed' φ stOpt stOrig envOpt' envOrig' where
  st_rel := hInv.st_rel; env_rel := hEnv; n0_le_idA := hInv.n0_le_idA; phi_idA := hInv.phi_idA
  symA_in_shadowed := hSymASh; bufA_opt_val := hInv.bufA_opt_val; bufA_orig_val := hInv.bufA_orig_val
  esA_ge := hInv.esA_ge; dimsA_ok := hInv.dimsA_ok; allocA_live := hInv.allocA_live
  esA_eval_opt := hInv.esA_eval_opt; dimsA_eval_opt := hInv.dimsA_eval_opt
  esA_eval_orig := hInv.esA_eval_orig; dimsA_eval_orig := hInv.dimsA_eval_orig
  env_symA := hEnvA; unshadowed_eq := hUnsh; idA_tracked := hIdA

/-- Bind any related buffer pair `sym ≠ symA` on both environments with a caller-supplied alias set. -/
theorem TryAliasInv.setBuf (hInv : Inv aliasesA shadowed φ stOpt stOrig envOpt envOrig)
    {sym : Var} {bOpt bOrig : BufferVal} {aliasesA' : List Var}
    (hSymNeA : sym ≠ symA) (hRel : BufRel φ bOpt bOrig) (hRange : BufCoordMapInRange bOpt)
    (hInitLive : ∀ id a, bOpt.backing = .alloc id → id.id < n₀ → stOpt.heap.get? id = some a → a.alive = true)
    (hIdA : ∀ v rv, (envOpt.set sym (.buf bOpt)) v = some rv → ValHasAllocId idA rv → v ∈ aliasesA') :
    Inv aliasesA' (sym :: shadowed) φ stOpt stOrig (envOpt.set sym (.buf bOpt)) (envOrig.set sym (.buf bOrig)) :=
  hInv.withEnv
    (by simpa using envRel_set_buf_unmasked hInv.env_rel sym hRel (fun _ _ _ => trivial) hRange hInitLive)
    (List.mem_cons_of_mem _ hInv.symA_in_shadowed)
    (by rw [Env.set_ne _ _ (Ne.symm hSymNeA), Env.set_ne _ _ (Ne.symm hSymNeA)]; exact hInv.env_symA)
    (fun v hv => by
      have hNe : v ≠ sym := fun h => hv (h ▸ List.mem_cons_self)
      rw [Env.set_ne _ _ hNe, Env.set_ne _ _ hNe]; exact hInv.unshadowed_eq v (fun hm => hv (List.mem_cons_of_mem _ hm)))
    hIdA

/-- Bind a fresh non-`idA` buffer variable `sym ≠ symA` on both environments. -/
theorem TryAliasInv.setFreshBuf (hInv : Inv aliasesA shadowed φ stOpt stOrig envOpt envOrig)
    {sym : Var} {bOpt bOrig : BufferVal}
    (hSymNeA : sym ≠ symA) (hRel : BufRel φ bOpt bOrig) (hRange : BufCoordMapInRange bOpt)
    (hInitLive : ∀ id a, bOpt.backing = .alloc id → id.id < n₀ → stOpt.heap.get? id = some a → a.alive = true)
    (hNoIdA : ¬ ValHasAllocId idA (.buf bOpt)) :
    Inv (aliasesA.filter (· != sym)) (sym :: shadowed) φ stOpt stOrig (envOpt.set sym (.buf bOpt)) (envOrig.set sym (.buf bOrig)) :=
  hInv.setBuf hSymNeA hRel hRange hInitLive fun v rv hv hHas => by
    by_cases hvs : v = sym
    · subst v; rw [Env.set_same, Option.some.injEq] at hv; subst rv; exact absurd hHas hNoIdA
    · rw [Env.set_ne _ _ hvs] at hv; exact List.mem_filter.mpr ⟨hInv.idA_tracked v rv hv hHas, bne_iff_ne.mpr hvs⟩

theorem TryAliasInv.lookupBuf_opt (hInv : Inv aliasesA shadowed φ stOpt stOrig envOpt envOrig)
    {v : Var} {bOpt : BufferVal} (hL : envOpt.lookupBuf v = some bOpt) :
    ∃ bOrig, envOrig.lookupBuf v = some bOrig ∧ BufRel φ bOpt bOrig ∧ BufCoordMapInRange bOpt := by
  have hLR := envRel_lookupBuf hInv.env_rel v; rw [hL] at hLR
  cases h2 : envOrig.lookupBuf v <;> rw [h2] at hLR; · cases hLR
  exact ⟨_, rfl, hLR.1, hLR.2.2.1⟩

theorem TryAliasInv.lookupBuf_orig (hInv : Inv aliasesA shadowed φ stOpt stOrig envOpt envOrig)
    {v : Var} {bOrig : BufferVal} (hL : envOrig.lookupBuf v = some bOrig) :
    ∃ bOpt, envOpt.lookupBuf v = some bOpt ∧ BufRel φ bOpt bOrig ∧ BufCoordMapInRange bOpt := by
  have hLR := envRel_lookupBuf hInv.env_rel v; rw [hL] at hLR
  cases h1 : envOpt.lookupBuf v <;> rw [h1] at hLR; · cases hLR
  exact ⟨_, rfl, hLR.1, hLR.2.2.1⟩

theorem TryAliasInv.lookupBuf_symA (hInv : Inv aliasesA shadowed φ stOpt stOrig envOpt envOrig) :
    envOpt.lookupBuf symA = some bufAOpt := env_lookupBuf_eq_some_iff.mpr hInv.env_symA.1

theorem TryAliasInv.evalEsA (hInv : Inv aliasesA shadowed φ stOpt stOrig envOpt envOrig)
    (hSh : exprMentionsAnyVar shadowed esA = false) :
    evalIntExpr fnEnv (fun _ => true) envOpt stOpt esA = .ok (esValA, stOpt) ∧
    evalIntExpr fnEnv (fun _ => true) envOrig stOrig esA = .ok (esValA, stOrig) :=
  ⟨by rw [evalIntExpr_env_congr_mentions _ _ stOpt (env₂ := envAOpt) fun v hv => (hInv.unshadowed_eq v (not_mem_of_any_false hSh hv)).1]; exact hInv.esA_eval_opt stOpt,
   by rw [evalIntExpr_env_congr_mentions _ _ stOrig (env₂ := envAOrig) fun v hv => (hInv.unshadowed_eq v (not_mem_of_any_false hSh hv)).2]; exact hInv.esA_eval_orig stOrig⟩

theorem TryAliasInv.evalDimsA (hInv : Inv aliasesA shadowed φ stOpt stOrig envOpt envOrig)
    (hSh : dimsA.any (dimExprMentionsAny shadowed) = false) :
    evalDimExprs fnEnv (fun _ => true) envOpt stOpt dimsA 1 DimVal.unfolded = .ok (rawDimsA, stOpt) ∧
    evalDimExprs fnEnv (fun _ => true) envOrig stOrig dimsA 1 DimVal.unfolded = .ok (rawDimsA, stOrig) := by
  have hN : ∀ v, dimsA.any (dimExprMentionsVar v) = true → v ∉ shadowed := fun v hv hm => by
    obtain ⟨de, hde, hdv⟩ := List.any_eq_true.mp hv; exact not_mem_of_any_false hSh (List.any_eq_true.mpr ⟨v, hm, hdv⟩) hde
  exact ⟨by rw [evalDimExprs_env_congr_mentions _ _ stOpt 1 DimVal.unfolded (env₂ := envAOpt) fun v hv => (hInv.unshadowed_eq v (hN v hv)).1]; exact hInv.dimsA_eval_opt stOpt,
         by rw [evalDimExprs_env_congr_mentions _ _ stOrig 1 DimVal.unfolded (env₂ := envAOrig) fun v hv => (hInv.unshadowed_eq v (hN v hv)).2]; exact hInv.dimsA_eval_orig stOrig⟩

private theorem TryAliasInv.allocStep (hInv : Inv aliasesA shadowed φ stOpt stOrig envOpt envOrig)
    {symB : Var} {dims : List DimVal} {es : Int} {storage : MemoryType}
    {idX idXOrig : AllocId} {bXOpt bXOrig : BufferVal} {hXOpt hXOrig : Heap}
    (hSymBNeA : symB ≠ symA)
    (hAllocOpt : stOpt.heap.alloc dims es storage = (idX, bXOpt, hXOpt))
    (hAllocOrig : stOrig.heap.alloc dims es storage = (idXOrig, bXOrig, hXOrig)) :
    idX ≠ idA ∧ idX.id = stOpt.heap.allocs.length ∧ idXOrig.id = stOrig.heap.allocs.length ∧
    HeapMetaPreserved stOpt.heap hXOpt ∧ HeapMetaPreserved stOrig.heap hXOrig ∧
    Inv (aliasesA.filter (· != symB)) (symB :: shadowed) (fun id => if id == idX then some idXOrig else φ id)
      { stOpt with heap := hXOpt } { stOrig with heap := hXOrig } (envOpt.set symB (.buf bXOpt)) (envOrig.set symB (.buf bXOrig)) := by
  have hAS := heapRel_alloc_sync hInv.st_rel.1 dims es storage; rw [hAllocOpt, hAllocOrig] at hAS
  rcases hAS with ⟨hHAlloc, hExtAlloc, hM1Alloc, hM2Alloc, hBufRel, _⟩
  have hRangeX : BufCoordMapInRange bXOpt := by have h := bufCoordMapInRange_alloc stOpt.heap dims es storage; rw [hAllocOpt] at h; exact h
  unfold Heap.alloc at hAllocOpt hAllocOrig; simp only [Prod.mk.injEq] at hAllocOpt hAllocOrig
  rcases hAllocOpt with ⟨rfl, rfl, rfl⟩; rcases hAllocOrig with ⟨rfl, rfl, rfl⟩
  have hIdALt := (hInv.st_rel.1.dom_lt idA idAOrig hInv.phi_idA).1
  have hNeA : ⟨stOpt.heap.allocs.length⟩ ≠ idA := fun h => by have := congrArg AllocId.id h; dsimp only at this; omega
  exact ⟨hNeA, rfl, rfl, hM1Alloc, hM2Alloc,
    (hInv.withState (hInv.st_rel.withHeaps hHAlloc) hExtAlloc hM1Alloc).setFreshBuf hSymBNeA hBufRel hRangeX
      (fun id _ hBk hLt _ => by simp only [BufBacking.alloc.injEq] at hBk; subst id; dsimp only at hLt; have := hInv.st_rel.1.n0_le_opt; omega)
      (by simp only [ValHasAllocId, BufBacking.alloc.injEq]; exact hNeA)⟩

private theorem TryAliasInv.allocExit (hInv : Inv aliasesA shadowed φ stOpt stOrig envOpt envOrig)
    {idX idXOrig : AllocId} {hXOpt hXOrig : Heap} {φ' : AllocId → Option AllocId} {stBodyOpt stBodyOrig : RuntimeState}
    (hNeA : idX ≠ idA) (hIdXVal : idX.id = stOpt.heap.allocs.length) (hIdXOrigVal : idXOrig.id = stOrig.heap.allocs.length)
    (hM1Alloc : HeapMetaPreserved stOpt.heap hXOpt) (hM2Alloc : HeapMetaPreserved stOrig.heap hXOrig)
    (hStBody : StateRel n₀ φ' (fun _ _ => True) stBodyOpt stBodyOrig)
    (hExtBody : PhiExtExcept idA hXOpt hXOrig (fun id => if id == idX then some idXOrig else φ id) φ')
    (hM1Body : HeapMetaPreserved hXOpt stBodyOpt.heap) (hM2Body : HeapMetaPreserved hXOrig stBodyOrig.heap) :
    StateRel n₀ φ' (fun _ _ => True)
      { stBodyOpt with heap := stBodyOpt.heap.freeIfAlive idX } { stBodyOrig with heap := stBodyOrig.heap.freeIfAlive idXOrig } ∧
    PhiExtExcept idA stOpt.heap stOrig.heap φ φ' ∧
    HeapMetaPreserved stOpt.heap (stBodyOpt.heap.freeIfAlive idX) ∧
    HeapMetaPreserved stOrig.heap (stBodyOrig.heap.freeIfAlive idXOrig) := by
  have hHFree := heapRel_freeIfAlive_sync hStBody.1 (hExtBody.2.1 idX idXOrig hNeA (by simp)) (by rw [hIdXVal]; exact hInv.st_rel.1.n0_le_opt)
  refine ⟨hStBody.withHeaps hHFree, ⟨hExtBody.1, fun id1 id2 hNe hφ => ?_, fun id1 id2 hφ => ?_⟩,
    heapMetaPreserved_freeIfAlive_of_ge (heapMetaPreserved_trans hM1Alloc hM1Body) (by rw [hIdXVal]),
    heapMetaPreserved_freeIfAlive_of_ge (heapMetaPreserved_trans hM2Alloc hM2Body) (by rw [hIdXOrigVal])⟩
  · have hNeX : id1 ≠ idX := fun h => by have := (hInv.st_rel.1.dom_lt id1 id2 hφ).1; rw [h, hIdXVal] at this; omega
    exact hExtBody.2.1 id1 id2 hNe (by simp [beq_false_of_ne hNeX, hφ])
  · rcases hExtBody.2.2 id1 id2 hφ with ⟨hNe, h1⟩ | ⟨hGe1, hGe2⟩
    · by_cases hX : id1 = idX
      · subst id1; simp only [beq_self_eq_true, ↓reduceIte, Option.some.injEq] at h1; subst id2; exact Or.inr ⟨by rw [hIdXVal], by rw [hIdXOrigVal]⟩
      · simp only [beq_false_of_ne hX, Bool.false_eq_true, ↓reduceIte] at h1; exact Or.inl ⟨hNe, h1⟩
    · exact Or.inr ⟨Nat.le_trans (heapMetaPreserved_length_le hM1Alloc) hGe1, Nat.le_trans (heapMetaPreserved_length_le hM2Alloc) hGe2⟩

private theorem TryAliasInv.makeBufferStep (hInv : Inv aliasesA shadowed φ stOpt stOrig envOpt envOrig)
    {sym : Var} {baseE? : Option Expr} {baseOpt? : Option RuntimeVal} {esV : Int}
    {dimsV : List DimVal} {bufOpt bufOrig : BufferVal}
    (hSymNeA : sym ≠ symA) (hBaseNA : optExprMentionsAny aliasesA baseE? = false) (hPBase : isPureOptExpr baseE? = true)
    (hBaseOpt : OptBaseEval fnEnv (fun _ => true) envOpt stOpt stOpt baseE? baseOpt?)
    (hBuildOpt : buildMakeBufferVal baseOpt? esV dimsV = .ok bufOpt) (hMR : BufRel φ bufOpt bufOrig)
    (hBaseProps : ∀ (p : BufPtr), baseOpt? = some (.ptr (some p)) →
      (∀ id, p.backing = .alloc id → ∀ (_ : Coord), True) ∧
      (∀ id a, p.backing = .alloc id → id.id < n₀ → stOpt.heap.get? id = some a → a.alive = true)) :
    Inv (aliasesA.filter (· != sym)) (sym :: shadowed) φ stOpt stOrig (envOpt.set sym (.buf bufOpt)) (envOrig.set sym (.buf bufOrig)) :=
  hInv.setFreshBuf hSymNeA hMR (bufCoordMapInRange_makeBuffer hBuildOpt)
    (fun id a hBk hLt hG => by
      rcases backing_of_makeBuffer hBuildOpt with hN | ⟨p, hp, hEqB⟩
      · rw [hN] at hBk; cases hBk
      · exact (hBaseProps p hp).2 id a (hEqB ▸ hBk) hLt hG)
    (fun hHas => by
      rcases backing_of_makeBuffer hBuildOpt with hN | ⟨p, hp, hEqB⟩
      · simp only [ValHasAllocId, hN] at hHas; cases hHas
      · cases baseE? with
        | none => rw [hBaseOpt.1] at hp; cases hp
        | some be =>
          rcases hBaseOpt with ⟨bv, hbv, hEq⟩; rw [hEq, Option.some.injEq] at hp; subst bv
          exact evalExpr_noAllocId fnEnv (fun _ => true) idA be envOpt stOpt stOpt (.ptr (some p)) hPBase
            (fun u rvu hu hm hId => not_mem_of_any_false hBaseNA hm (hInv.idA_tracked u rvu hu hId)) hbv (hEqB.symm.trans hHas))

private theorem TryAliasInv.letStep (hInv : Inv aliasesA shadowed φ stOpt stOrig envOpt envOrig)
    {lets : List (Var × Expr)} {envOpt₁ envOrig₁ : Env}
    (hPLets : isPureExprLets lets = true) (hNoSymA : lets.any (fun p => p.1 == symA) = false)
    (hNoMA : exprLetsMentionsAny aliasesA lets = false)
    (hLetsOpt : evalLetExprBindings fnEnv (fun _ => true) envOpt stOpt lets = .ok (envOpt₁, stOpt))
    (hLetsOrig : evalLetExprBindings fnEnv (fun _ => true) envOrig stOrig lets = .ok (envOrig₁, stOrig)) :
    Inv (aliasesA.filter (fun v => !varIn (lets.map Prod.fst) v)) (lets.map Prod.fst ++ shadowed) φ stOpt stOrig envOpt₁ envOrig₁ := by
  have hE1 := envRel_applyLetEnv false hPLets (by rfl) hInv.env_rel hLetsOpt hLetsOrig
  simp only [applyLetEnv, Bool.false_eq_true, ↓reduceIte, List.filter_nil] at hE1
  refine hInv.withEnv hE1 (List.mem_append_right _ hInv.symA_in_shadowed) ?_ ?_ ?_
  · rw [evalLetExprBindings_preserves_unmentioned _ _ lets _ _ _ _ symA hNoSymA hLetsOpt,
        evalLetExprBindings_preserves_unmentioned _ _ lets _ _ _ _ symA hNoSymA hLetsOrig]; exact hInv.env_symA
  · intro v hv
    have hNotL : lets.any (fun p => p.1 == v) = false :=
      List.any_eq_false.mpr fun p hp hEq => hv (List.mem_append_left _ (List.mem_map.mpr ⟨p, hp, beq_iff_eq.mp hEq⟩))
    rw [evalLetExprBindings_preserves_unmentioned _ _ lets _ _ _ _ v hNotL hLetsOpt,
        evalLetExprBindings_preserves_unmentioned _ _ lets _ _ _ _ v hNotL hLetsOrig]
    exact hInv.unshadowed_eq v (fun hm => hv (List.mem_append_right _ hm))
  · intro v rv hv hHas
    rcases evalLetExprBindings_noAllocId _ _ idA lets envOpt stOpt envOpt₁ stOpt hPLets
      (fun u rvu hu hm hId => not_mem_of_any_false hNoMA hm (hInv.idA_tracked u rvu hu hId)) hLetsOpt v rv hv with hN | ⟨hNotL, hOld⟩
    · exact absurd hHas hN
    · refine List.mem_filter.mpr ⟨hInv.idA_tracked v rv hOld hHas, ?_⟩
      simp_bool; rw [varIn_eq_false]; intro hm; obtain ⟨p, hp, hpv⟩ := List.mem_map.mp hm
      exact (List.any_eq_false.mp hNotL) p hp (beq_iff_eq.mpr hpv)

end TryAliasInvCombinators

theorem tryAliasInv_set_view {fnEnv : PureExprEnv} {n₀ : Nat}
    {symA : Var} {storageA : MemoryType} {esA : Expr} {dimsA : List DimExpr}
    {idA idAOrig : AllocId} {bufAOpt bufAOrig srcOpt srcOrig bOpt bOrig : BufferVal}
    {esValA : Int} {rawDimsA : List DimVal}
    {envAOpt envAOrig envOpt envOrig : Env}
    {aliasesA shadowed : List Var} {sym src : Var}
    {φ : AllocId → Option AllocId} {stOpt stOrig : RuntimeState}
    (hInv : TryAliasInv fnEnv n₀ symA storageA esA dimsA idA idAOrig bufAOpt bufAOrig esValA rawDimsA
      envAOpt envAOrig aliasesA shadowed φ stOpt stOrig envOpt envOrig)
    (hSymNeA : sym ≠ symA)
    (hLOpt : envOpt.lookupBuf src = some srcOpt)
    (hLOrig : envOrig.lookupBuf src = some srcOrig)
    (hRel : BufRel φ bOpt bOrig)
    (hBkOpt : ∀ id, bOpt.backing = .alloc id → srcOpt.backing = .alloc id)
    (hRange : BufCoordMapInRange bOpt) :
    TryAliasInv fnEnv n₀ symA storageA esA dimsA idA idAOrig bufAOpt bufAOrig esValA rawDimsA
      envAOpt envAOrig
      (if varIn aliasesA src then sym :: aliasesA.filter (· != sym) else aliasesA.filter (· != sym))
      (sym :: shadowed) φ stOpt stOrig (envOpt.set sym (.buf bOpt)) (envOrig.set sym (.buf bOrig)) := by
  have hLR := envRel_lookupBuf hInv.env_rel src; rw [hLOpt, hLOrig] at hLR
  exact hInv.setBuf hSymNeA hRel hRange (fun id a hBk hLt hG => hLR.2.2.2 id a (hBkOpt id hBk) hLt hG) fun v rv hv hHas => by
    by_cases hvs : v = sym
    · subst v; rw [Env.set_same, Option.some.injEq] at hv; subst rv
      simp [varIn_eq_true.mpr (hInv.idA_tracked src (.buf srcOpt) (lookupBuf_eq_env hLOpt) (hBkOpt idA hHas))]
    · rw [Env.set_ne _ _ hvs] at hv
      have hFilt : v ∈ aliasesA.filter (· != sym) := List.mem_filter.mpr ⟨hInv.idA_tracked v rv hv hHas, bne_iff_ne.mpr hvs⟩
      split <;> [exact List.mem_cons_of_mem _ hFilt; exact hFilt]

/-- Shared helper constructing `Phase1Inv` at a direct `.clone` or `.crop` hit inside `tryAliasTarget`. -/
theorem phase1Inv_of_direct_hit {fnEnv : PureExprEnv} {n₀ : Nat}
    {symA symB : Var} {storageA : MemoryType} {esA : Expr} {dimsA : List DimExpr}
    {idA idAOrig idB : AllocId} {bufAOpt bufAOrig bufBOpt bufBOrig : BufferVal}
    {esValA : Int} {rawDimsA : List DimVal} {dimsBVal : List DimVal}
    {envAOpt envAOrig envOpt envOrig : Env} {aliasesA shadowed : List Var}
    {φ : AllocId → Option AllocId} {stOpt stOrig : RuntimeState} {hNewOrig : Heap}
    (hInv : TryAliasInv fnEnv n₀ symA storageA esA dimsA idA idAOrig bufAOpt bufAOrig esValA rawDimsA
      envAOpt envAOrig aliasesA shadowed φ stOpt stOrig envOpt envOrig)
    (hSymBNotA : symB ∉ aliasesA)
    (hAllocB : stOrig.heap.alloc dimsBVal esValA storageA = (idB, bufBOrig, hNewOrig))
    (hBkOpt : bufBOpt.backing = .alloc idA)
    (hMeta : bufBOpt.elemSize = bufBOrig.elemSize ∧
      bufBOpt.dims = bufBOrig.dims ∧ bufBOpt.coordMap = bufBOrig.coordMap)
    (hRange : BufCoordMapInRange bufBOpt)
    (hNb : ∀ d ∈ bufBOpt.dims, d.stride ≠ 0)
    (hDimsCompat : dropTrailingBroadcasts rawDimsA = dimsBVal ∨
      ((dropTrailingBroadcasts rawDimsA).length = dimsBVal.length ∧
       (∀ d ∈ dropTrailingBroadcasts rawDimsA, d.stride ≠ 0 ∧ d.foldFactor ≤ 0) ∧
       (∀ d ∈ dimsBVal, d.stride ≠ 0 ∧ d.foldFactor ≤ 0))) :
    idB.id = stOrig.heap.allocs.length ∧
    HeapMetaPreserved stOrig.heap hNewOrig ∧
    Phase1Inv n₀ idA idAOrig idB bufBOpt bufBOrig aliasesA [symB] φ
      stOpt { stOrig with heap := hNewOrig }
      (envOpt.set symB (.buf bufBOpt)) (envOrig.set symB (.buf bufBOrig)) := by
  have hP1 := Phase1Inv.ofFreshAllocB hInv.st_rel hInv.env_rel hInv.n0_le_idA hInv.phi_idA hAllocB
    (by obtain ⟨aA, hGA, hAlA, hDA, hEA, hSA⟩ := hInv.allocA_live; exact ⟨aA, hGA, hAlA, hEA, hSA, hAlA, hDA ▸ hDimsCompat⟩)
    hBkOpt hMeta hRange hNb hSymBNotA hInv.idA_tracked
  unfold Heap.alloc at hAllocB; simp only [Prod.mk.injEq] at hAllocB; rcases hAllocB with ⟨rfl, _, rfl⟩
  exact ⟨rfl, fun id a hG =>
    ⟨a, by unfold Heap.get?; rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hG).1]; exact hG, rfl, rfl, rfl, rfl⟩, hP1⟩

/-! ##### Shared Transport & Direct-Hit Glue Helpers -/

/-- Transport a pure `eval*_rel` hypothesis from opt to orig or orig to opt, substituting equalities. -/
local macro "transport_eval " hRel:term ", " hEv:ident " => " hOut:ident : tactic =>
  `(tactic| (
    have hRel__ := $hRel
    rw [$hEv:ident] at hRel__
    split at hRel__ <;> [skip; (rename_i hA__ hB__; first | cases hA__ | cases hB__); cases hRel__]
    rename_i hA__ hB__
    rcases hRel__ with ⟨hV__, hS1__, hS2__⟩
    first
    | (simp only [Except.ok.injEq, Prod.mk.injEq] at hA__; rcases hA__ with ⟨hE1__, hE2__⟩
       rw [← hV__, ← hE1__, hS2__] at hB__; have hSt__ := (hE2__.trans hS1__).symm; try subst hSt__
       have $hOut:ident := hB__)
    | (simp only [Except.ok.injEq, Prod.mk.injEq] at hB__; rcases hB__ with ⟨hE1__, hE2__⟩
       rw [hV__, ← hE1__, hS1__] at hA__; have hSt__ := (hE2__.trans hS2__).symm; try subst hSt__
       have $hOut:ident := hA__)))

private theorem option_ite_map_eq_some {α β : Type} {c : Bool} {x : Option α} {f : α → β} {y : β}
    (h : (if c then none else x.map f) = some y) : c = false ∧ ∃ a, x = some a ∧ f a = y := by
  cases c with
  | false => simp only [Bool.false_eq_true, ↓reduceIte, Option.map_eq_some_iff] at h; exact ⟨rfl, h⟩
  | true => simp at h

private theorem tryAlias_ne_inv {sym symA : Var} {x : Option Stmt} {f : Stmt → Stmt} {s' : Stmt}
    (h : (if sym == symA then none else x.map f) = some s') : sym ≠ symA ∧ ∃ a, x = some a ∧ f a = s' := by
  obtain ⟨hF, hM⟩ := option_ite_map_eq_some h; exact ⟨beq_eq_false_iff_ne.mp hF, hM⟩

private theorem backing_eq_or_none_imp {b src : BufferVal} (h : b.backing = src.backing ∨ b.backing = .none) :
    ∀ id, b.backing = .alloc id → src.backing = .alloc id :=
  fun _ hBk => h.elim (· ▸ hBk) (fun hN => by rw [hN] at hBk; cases hBk)

private theorem tryAliasTarget_allocate_inv {symA symB : Var} {storageA storageB : MemoryType}
    {esA esB : Expr} {dimsA dimsB : List DimExpr} {aliasesA shadowed : List Var} {bodyB s' : Stmt}
    (h : tryAliasTarget symA storageA esA dimsA aliasesA shadowed (.allocate symB storageB esB dimsB bodyB) = some s') :
    (symB ∉ aliasesA ∧ checkBodyBForInPlace aliasesA [symB] bodyB = true ∧
      ((checkInPlaceCompat storageA esA dimsA storageB esB dimsB shadowed = some .clone ∧ s' = .cloneBuffer symB symA bodyB) ∨
       (∃ bounds, checkInPlaceCompat storageA esA dimsA storageB esB dimsB shadowed = some (.crop bounds) ∧
        s' = .cropBuffer symB symA bounds bodyB))) ∨
    (symB ≠ symA ∧ ∃ bodyB',
      tryAliasTarget symA storageA esA dimsA (aliasesA.filter (· != symB)) (symB :: shadowed) bodyB = some bodyB' ∧
      s' = .allocate symB storageB esB dimsB bodyB') := by
  unfold tryAliasTarget at h; dsimp only at h
  split at h
  · rename_i s0 hDir; peel_monad at h; subst s'; split at hDir; swap; · cases hDir
    rename_i hNotIn; simp_bool at hNotIn
    cases hComp : checkInPlaceCompat storageA esA dimsA storageB esB dimsB shadowed with
    | none => rw [hComp] at hDir; cases hDir
    | some kind =>
      rw [hComp] at hDir; cases kind with
      | clone => dsimp only at hDir; split at hDir <;> [skip; cases hDir]; peel_monad at hDir; exact Or.inl ⟨varIn_eq_false.mp hNotIn.1, ‹_›, Or.inl ⟨rfl, hDir.symm⟩⟩
      | crop bounds => dsimp only at hDir; split at hDir <;> [skip; cases hDir]; peel_monad at hDir; exact Or.inl ⟨varIn_eq_false.mp hNotIn.1, ‹_›, Or.inr ⟨bounds, rfl, hDir.symm⟩⟩
  · obtain ⟨hNe, bodyB', hTryB, hEq⟩ := tryAlias_ne_inv h; exact Or.inr ⟨hNe, bodyB', hTryB, hEq.symm⟩

private theorem checkDimCropCompat_shape {dimsA dimsB : List DimExpr} (hLenEq : dimsA.length = dimsB.length)
    (hDimCompat : ∀ i < dimsA.length, ∀ dA dB, dimsA[i]? = some dA → dimsB[i]? = some dB → checkDimCropCompat dA dB = true) :
    ∀ dB ∈ dimsB, dB.stride.isNone = true ∧ dB.foldFactor.isNone = true ∧
      dB.bounds.min.isSome = true ∧ dB.bounds.max.isSome = true := fun dB hdB => by
  obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hdB; have hiA : i < dimsA.length := hLenEq.symm ▸ hi
  have hC := hDimCompat i hiA dimsA[i] dimsB[i] (List.getElem?_eq_getElem hiA) (List.getElem?_eq_getElem hi)
  unfold checkDimCropCompat at hC; simp_bool at hC; rcases hC with ⟨⟨⟨⟨_, _⟩, hStrB⟩, hFlB⟩, hM⟩
  cases h1 : dimsA[i].bounds.min <;> cases h2 : dimsA[i].bounds.max <;>
    cases h3 : dimsB[i].bounds.min <;> cases h4 : dimsB[i].bounds.max <;>
    (try simp only [h1, h2, h3, h4] at hM; exact ⟨hStrB, hFlB, rfl, rfl⟩) <;>
    (simp only [h1, h2, h3, h4] at hM; cases hM)

section DirectHitHelpers

variable {fnEnv : PureExprEnv} {n₀ : Nat} {symA symB : Var} {storageA : MemoryType} {esA : Expr}
  {dimsA dimsB : List DimExpr} {idA idAOrig idB : AllocId} {bufAOpt bufAOrig bufBOrig : BufferVal}
  {esValA : Int} {rawDimsA rawDimsB : List DimVal} {envAOpt envAOrig envOpt envOrig : Env}
  {aliasesA shadowed : List Var} {φ : AllocId → Option AllocId} {stOpt stOrig : RuntimeState} {hNewOrig : Heap}

local notation "Inv" => TryAliasInv fnEnv n₀ symA storageA esA dimsA idA idAOrig bufAOpt bufAOrig esValA rawDimsA envAOpt envAOrig

private theorem direct_clone_phase1 (hInv : Inv aliasesA shadowed φ stOpt stOrig envOpt envOrig)
    (hSymBNotA : symB ∉ aliasesA) (hPDA : dimsA.all isPureDimExpr = true) (hStrNone : dimsA.all (fun d => d.stride.isNone) = true)
    (hDAOpt : evalDimExprs fnEnv (fun _ => true) envOpt stOpt dimsA 1 DimVal.unfolded = .ok (rawDimsA, stOpt))
    (hAllocOrig : stOrig.heap.alloc (dropTrailingBroadcasts rawDimsA) esValA storageA = (idB, bufBOrig, hNewOrig)) :
    idB.id = stOrig.heap.allocs.length ∧ HeapMetaPreserved stOrig.heap hNewOrig ∧
    Phase1Inv n₀ idA idAOrig idB bufAOpt bufBOrig aliasesA [symB] φ
      stOpt { stOrig with heap := hNewOrig } (envOpt.set symB (.buf bufAOpt)) (envOrig.set symB (.buf bufBOrig)) := by
  have hStrOne := evalDimExprs_stride_one_of_isNone hPDA hStrNone hDAOpt
  have hDropEq := dropTrailingBroadcasts_of_all_nonzero (fun d hd => by rw [hStrOne d hd]; omega)
  have hB2 : bufBOrig = BufferVal.mk (.alloc idB) esValA (dropTrailingBroadcasts rawDimsA) (CoordMap.identity (dropTrailingBroadcasts rawDimsA).length) := by
    unfold Heap.alloc at hAllocOrig; simp only [Prod.mk.injEq] at hAllocOrig; rcases hAllocOrig with ⟨rfl, rfl, _⟩; rfl
  exact phase1Inv_of_direct_hit hInv hSymBNotA hAllocOrig (by rw [hInv.bufA_opt_val]) (by rw [hInv.bufA_opt_val, hB2]; exact ⟨rfl, rfl, rfl⟩)
    (hInv.env_rel.range_ok symA bufAOpt hInv.env_symA.1) (by rw [hInv.bufA_opt_val, hDropEq]; intro d hd; rw [hStrOne d hd]; omega) (Or.inl rfl)

private theorem direct_crop_phase1 (hInv : Inv aliasesA shadowed φ stOpt stOrig envOpt envOrig)
    (hSymBNotA : symB ∉ aliasesA) (hPDA : dimsA.all isPureDimExpr = true) (hPDB : dimsB.all isPureDimExpr = true)
    (hLenEq : dimsA.length = dimsB.length)
    (hDimCompat : ∀ i < dimsA.length, ∀ dA dB, dimsA[i]? = some dA → dimsB[i]? = some dB → checkDimCropCompat dA dB = true)
    (hDAOpt : evalDimExprs fnEnv (fun _ => true) envOpt stOpt dimsA 1 DimVal.unfolded = .ok (rawDimsA, stOpt))
    (hDBOpt : evalDimExprs fnEnv (fun _ => true) envOpt stOpt dimsB 1 DimVal.unfolded = .ok (rawDimsB, stOpt))
    (hAllocOrig : stOrig.heap.alloc (dropTrailingBroadcasts rawDimsB) esValA storageA = (idB, bufBOrig, hNewOrig)) :
    let evBnds := rawDimsB.map (fun d => (some d.min, some d.max))
    (dropTrailingBroadcasts rawDimsB).all (fun d => decide (d.allocExtent ≥ 0)) = true ∧
    idB.id = stOrig.heap.allocs.length ∧ HeapMetaPreserved stOrig.heap hNewOrig ∧
    Phase1Inv n₀ idA idAOrig idB (bufAOpt.cropBuffer evBnds) bufBOrig aliasesA [symB] φ
      stOpt { stOrig with heap := hNewOrig } (envOpt.set symB (.buf (bufAOpt.cropBuffer evBnds))) (envOrig.set symB (.buf bufBOrig)) := by
  obtain ⟨hLenA, hGetA⟩ := evalDimExprs_getElem? fnEnv (fun _ => true) envOpt stOpt (List.all_eq_true.mp hPDA) hDAOpt
  obtain ⟨hLenB, hGetB⟩ := evalDimExprs_getElem? fnEnv (fun _ => true) envOpt stOpt (List.all_eq_true.mp hPDB) hDBOpt
  have hSubIdx : ∀ (i : Nat) (dA dB : DimVal), rawDimsA[i]? = some dA → rawDimsB[i]? = some dB →
      dA.stride = 1 ∧ dA.foldFactor = DimVal.unfolded ∧ dB.stride = 1 ∧ dB.foldFactor = DimVal.unfolded ∧
      dA.min ≤ dB.min ∧ dB.min ≤ dB.max ∧ dB.max ≤ dA.max := fun i dA dB hdA hdB => by
    have hiA : i < dimsA.length := hLenA ▸ (List.getElem?_eq_some_iff.mp hdA).1; have hiB : i < dimsB.length := hLenEq ▸ hiA
    exact checkDimCropCompat_eval ((List.all_eq_true.mp hPDA) dimsA[i] (List.getElem_mem hiA)) ((List.all_eq_true.mp hPDB) dimsB[i] (List.getElem_mem hiB))
      (hDimCompat i hiA dimsA[i] dimsB[i] (List.getElem?_eq_getElem hiA) (List.getElem?_eq_getElem hiB))
      (hGetA i dimsA[i] dA (List.getElem?_eq_getElem hiA) hdA) (hGetB i dimsB[i] dB (List.getElem?_eq_getElem hiB) hdB)
  have hPropsA : ∀ d ∈ rawDimsA, d.stride = 1 ∧ d.foldFactor = DimVal.unfolded := fun d hd => by
    obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hd
    have hS := hSubIdx i _ _ (List.getElem?_eq_getElem hi) (List.getElem?_eq_getElem (by omega)); exact ⟨hS.1, hS.2.1⟩
  have hPropsB : ∀ d ∈ rawDimsB, d.stride = 1 ∧ d.foldFactor = DimVal.unfolded ∧ d.min ≤ d.max := fun d hd => by
    obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hd
    have hS := hSubIdx i _ _ (List.getElem?_eq_getElem (by omega)) (List.getElem?_eq_getElem hi); exact ⟨hS.2.2.1, hS.2.2.2.1, hS.2.2.2.2.2.1⟩
  have hDropA := dropTrailingBroadcasts_of_all_nonzero (fun d hd => by have := (hPropsA d hd).1; omega)
  have hDropB := dropTrailingBroadcasts_of_all_nonzero (fun d hd => by have := (hPropsB d hd).1; omega)
  have hDimsBOk : (dropTrailingBroadcasts rawDimsB).all (fun d => decide (d.allocExtent ≥ 0)) = true := by
    rw [hDropB, List.all_eq_true]; intro d hd; obtain ⟨_, hF, hLe⟩ := hPropsB d hd
    simp only [DimVal.allocExtent, DimVal.extent, hF, DimVal.unfolded, decide_eq_true_eq]; omega
  set evBnds := rawDimsB.map (fun d => (some d.min, some d.max))
  have hCropEq : bufAOpt.cropBuffer evBnds = { bufAOpt with dims := rawDimsB } :=
    cropBuffer_of_subbox (by rw [hInv.bufA_opt_val, hDropA]; dsimp only; omega) fun i dA dB hdA hdB => by
      rw [hInv.bufA_opt_val, hDropA] at hdA; have hS := hSubIdx i dA dB hdA hdB; exact ⟨by omega, by omega, hS.2.2.2.2.1, hS.2.2.2.2.2.1, hS.2.2.2.2.2.2⟩
  have hB2 : bufBOrig = BufferVal.mk (.alloc idB) esValA (dropTrailingBroadcasts rawDimsB) (CoordMap.identity (dropTrailingBroadcasts rawDimsB).length) := by
    unfold Heap.alloc at hAllocOrig; simp only [Prod.mk.injEq] at hAllocOrig; rcases hAllocOrig with ⟨rfl, rfl, _⟩; rfl
  refine ⟨hDimsBOk, phase1Inv_of_direct_hit hInv hSymBNotA hAllocOrig (by rw [hCropEq, hInv.bufA_opt_val])
    (by rw [hCropEq, hInv.bufA_opt_val, hDropA, hB2, hDropB]; exact ⟨rfl, rfl, by rw [show rawDimsA.length = rawDimsB.length by omega]⟩)
    (bufCoordMapInRange_cropBuffer (hInv.env_rel.range_ok symA bufAOpt hInv.env_symA.1) evBnds)
    (by rw [hCropEq]; intro d hd; have := (hPropsB d hd).1; omega)
    (Or.inr (by rw [hDropA, hDropB]; exact ⟨by omega,
      fun d hd => by obtain ⟨h1, h2⟩ := hPropsA d hd; exact ⟨by omega, by rw [h2, DimVal.unfolded]; omega⟩,
      fun d hd => by obtain ⟨h1, h2, _⟩ := hPropsB d hd; exact ⟨by omega, by rw [h2, DimVal.unfolded]; omega⟩⟩))⟩

private theorem direct_hit_finish {φ' : AllocId → Option AllocId} {mask' : AllocId → Coord → Prop}
    {stBodyOpt stBodyOrig : RuntimeState} (hInv : Inv aliasesA shadowed φ stOpt stOrig envOpt envOrig)
    (hIdBEq : idB.id = stOrig.heap.allocs.length) (hMOrigAlloc : HeapMetaPreserved stOrig.heap hNewOrig)
    (hStBody : StateRel n₀ φ' mask' stBodyOpt stBodyOrig) (hMask' : ∀ id, id ≠ idA → ∀ k, mask' id k)
    (hExtBody : PhiExt stOpt.heap hNewOrig (fun id => if id == idA then some idB else φ id) φ')
    (hM2Body : HeapMetaPreserved hNewOrig stBodyOrig.heap) :
    let φDrop : AllocId → Option AllocId := fun id => if id == idA then none else φ' id
    StateRel n₀ φDrop (fun _ _ => True) stBodyOpt { stBodyOrig with heap := stBodyOrig.heap.freeIfAlive idB } ∧
    PhiExtExcept idA stOpt.heap stOrig.heap φ φDrop ∧ HeapMetaPreserved stOrig.heap (stBodyOrig.heap.freeIfAlive idB) :=
  let ⟨hStDrop, hExtDrop⟩ := stateRel_drop_idA_free_idB (stOrig1 := { stOrig with heap := hNewOrig })
    hStBody hMask' hExtBody hInv.st_rel.1.n0_le_orig hIdBEq (heapMetaPreserved_length_le hMOrigAlloc)
  ⟨hStDrop, hExtDrop, heapMetaPreserved_freeIfAlive_of_ge (heapMetaPreserved_trans hMOrigAlloc hM2Body) (by rw [hIdBEq])⟩

end DirectHitHelpers

local macro "sz_lt" : tactic =>
  `(tactic| (simp only [Stmt.allocate.sizeOf_spec, Stmt.makeBuffer.sizeOf_spec, Stmt.cloneBuffer.sizeOf_spec,
      Stmt.cropBuffer.sizeOf_spec, Stmt.cropDim.sizeOf_spec, Stmt.sliceBuffer.sizeOf_spec,
      Stmt.sliceDim.sizeOf_spec, Stmt.transpose.sizeOf_spec, Stmt.letStmt.sizeOf_spec]; omega))

/-! ##### `tryAliasTarget` Soundness and Completeness -/

theorem tryAliasTarget_sound_to_spec {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv}
    (hRef : RefinesSound rtEnv opEnv spec) {n₀ : Nat}
    {symA : Var} {storageA : MemoryType} {esA : Expr} {dimsA : List DimExpr}
    {idA idAOrig : AllocId} {bufAOpt bufAOrig : BufferVal}
    {esValA : Int} {rawDimsA : List DimVal} {envAOpt envAOrig : Env} :
    ∀ {s s' : Stmt} {aliasesA shadowed : List Var} {φ : AllocId → Option AllocId}
      {stOpt stOrig stOpt' : RuntimeState} {envOpt envOrig : Env},
      stmtIsPureSeq s = true →
      AllCallsInSpec spec s →
      tryAliasTarget symA storageA esA dimsA aliasesA shadowed s = some s' →
      TryAliasInv rtEnv.exprFns n₀ symA storageA esA dimsA idA idAOrig bufAOpt bufAOrig esValA rawDimsA
        envAOpt envAOrig aliasesA shadowed φ stOpt stOrig envOpt envOrig →
      EvalStmt rtEnv envOpt stOpt s' (.ok stOpt') →
      ∃ (φ' : AllocId → Option AllocId) (stOrig' : RuntimeState),
        EvalStmt (rtEnvSpec opEnv) envOrig stOrig s (.ok stOrig') ∧
        StateRel n₀ φ' (fun _ _ => True) stOpt' stOrig' ∧
        PhiExtExcept idA stOpt.heap stOrig.heap φ φ' ∧
        HeapMetaPreserved stOpt.heap stOpt'.heap ∧
        HeapMetaPreserved stOrig.heap stOrig'.heap := by
  have hFn : (rtEnvSpec opEnv).exprFns = rtEnv.exprFns := hRef.exprFns_eq.symm
  intro s
  induction hN : sizeOf s using Nat.strong_induction_on generalizing s with
  | ind n ih =>
  intro s' aliasesA shadowed φ stOpt stOrig stOpt' envOpt envOrig hP hCalls hTry hInv hEv
  cases s with
  | allocate symB storageB esB dimsB bodyB =>
    rw [stmtIsPureSeq_allocate] at hP; simp_bool at hP
    rcases tryAliasTarget_allocate_inv hTry with ⟨hSymBNotA, hChkB, hDir⟩ | ⟨hSymBNeA, bodyB', hTryB, rfl⟩
    · rcases hDir with ⟨hComp, rfl⟩ | ⟨bounds, hComp, rfl⟩
      · obtain ⟨rfl, rfl, _, hPDA, hPDB, hShEs, hShDA, _, hStrNone, hDimsBEquiv⟩ := checkInPlaceCompat_inv hComp
        obtain ⟨_, hEsOrig⟩ := hInv.evalEsA hShEs; obtain ⟨hDAOpt, hDAOrig⟩ := hInv.evalDimsA hShDA
        cases hEv with | cloneBuffer hLOpt hBodyOpt =>
          have hSrcEq := Option.some.inj (hLOpt.symm.trans hInv.lookupBuf_symA); subst hSrcEq
          rcases hAllocOrig : stOrig.heap.alloc (dropTrailingBroadcasts rawDimsA) esValA storageA with ⟨idB, bufBOrig, hNewOrig⟩
          obtain ⟨hIdBEq, hMOrigAlloc, hP1⟩ := direct_clone_phase1 hInv hSymBNotA hPDA hStrNone hDAOpt hAllocOrig
          obtain ⟨φ', mask', stBodyOrig, hBodyOrig, hStBody, hMask', hExtBody, hM1Body, hM2Body⟩ :=
            checkBodyBForInPlace_sound_to_spec hRef hP.2 hCalls hChkB hP1 hBodyOpt
          obtain ⟨hStDrop, hExtDrop, hM2All⟩ := direct_hit_finish hInv hIdBEq hMOrigAlloc hStBody hMask' hExtBody hM2Body
          exact ⟨_, _, .allocate_ok (by rw [hFn]; exact hEsOrig)
            (by rw [hFn]; exact (evalDimExprs_of_dimExprListEquiv hPDB hPDA hDimsBEquiv).mpr hDAOrig)
            hInv.esA_ge hInv.dimsA_ok hAllocOrig hBodyOrig, hStDrop, hExtDrop, hM1Body, hM2All⟩
      · obtain ⟨rfl, rfl, _, hPDA, hPDB, hShEs, hShDA, _, rfl, hLenEq, hDimCompat⟩ := checkInPlaceCompat_inv hComp
        obtain ⟨_, hEsOrig⟩ := hInv.evalEsA hShEs; obtain ⟨hDAOpt, _⟩ := hInv.evalDimsA hShDA
        cases hEv with | cropBuffer hLOpt hEvBndOpt hBodyOpt =>
          have hSrcEq := Option.some.inj (hLOpt.symm.trans hInv.lookupBuf_symA); subst hSrcEq
          have hPBnd : (dimsB.map (·.bounds)).all isPureIntervalExpr = true := List.all_eq_true.mpr fun iv hiv => by
            obtain ⟨de, hde, rfl⟩ := List.mem_map.mp hiv
            have hp := (List.all_eq_true.mp hPDB) de hde; simp only [isPureDimExpr, Bool.and_eq_true] at hp; exact hp.1.1
          transport_eval evalOptIntervalList_rel rtEnv.exprFns (fun _ => true) (stOpt := stOpt) (stOrig := stOrig) hPBnd hInv.env_rel.val_rel, hEvBndOpt => _hBndOrig
          obtain ⟨rawDimsB, hDBOpt, rfl, _⟩ := evalDimExprs_of_evalOptIntervalList_crop _ _ envOpt stOpt
            (checkDimCropCompat_shape hLenEq hDimCompat) (List.all_eq_true.mp hPDB) hEvBndOpt
          transport_eval evalDimExprs_rel rtEnv.exprFns (fun _ => true) (stOpt := stOpt) (stOrig := stOrig) 1 DimVal.unfolded hPDB hInv.env_rel.val_rel, hDBOpt => hDBOrig
          rcases hAllocOrig : stOrig.heap.alloc (dropTrailingBroadcasts rawDimsB) esValA storageA with ⟨idB, bufBOrig, hNewOrig⟩
          obtain ⟨hDimsBOk, hIdBEq, hMOrigAlloc, hP1⟩ := direct_crop_phase1 hInv hSymBNotA hPDA hPDB hLenEq hDimCompat hDAOpt hDBOpt hAllocOrig
          obtain ⟨φ', mask', stBodyOrig, hBodyOrig, hStBody, hMask', hExtBody, hM1Body, hM2Body⟩ :=
            checkBodyBForInPlace_sound_to_spec hRef hP.2 hCalls hChkB hP1 hBodyOpt
          obtain ⟨hStDrop, hExtDrop, hM2All⟩ := direct_hit_finish hInv hIdBEq hMOrigAlloc hStBody hMask' hExtBody hM2Body
          exact ⟨_, _, .allocate_ok (by rw [hFn]; exact hEsOrig) (by rw [hFn]; exact hDBOrig)
            hInv.esA_ge hDimsBOk hAllocOrig hBodyOrig, hStDrop, hExtDrop, hM1Body, hM2All⟩
    · generalize hOutEq : EvalOutcome.ok stOpt' = outAll at hEv
      cases hEv with
      | allocate_fail _ _ _ => cases hOutEq
      | allocate_ok hEsOpt hDimsOpt hEsGe hDimsOk hAllocOpt hBodyOpt =>
        rename_i _ _ esV rawDims _ _ _ outBody
        cases outBody with
        | failed _ _ => simp [EvalOutcome.freeOnExit] at hOutEq
        | ok stBodyOpt =>
          simp only [EvalOutcome.freeOnExit, EvalOutcome.ok.injEq] at hOutEq; subst stOpt'
          transport_eval evalIntExpr_rel rtEnv.exprFns (fun _ => true) (stOpt := stOpt) (stOrig := stOrig) hP.1.1 hInv.env_rel.val_rel, hEsOpt => hEsOrig
          transport_eval evalDimExprs_rel rtEnv.exprFns (fun _ => true) (stOpt := stOpt) (stOrig := stOrig) 1 DimVal.unfolded hP.1.2 hInv.env_rel.val_rel, hDimsOpt => hDOrig
          rcases hAllocOrig : stOrig.heap.alloc (dropTrailingBroadcasts rawDims) esV storageB with ⟨idXOrig, bXOrig, hXOrig⟩
          obtain ⟨hNeA, hIdXVal, hIdXOrigVal, hM1Alloc, hM2Alloc, hInv1⟩ := hInv.allocStep hSymBNeA hAllocOpt hAllocOrig
          obtain ⟨φ', stBodyOrig, hBodyOrig, hStBody, hExtBody, hM1Body, hM2Body⟩ := ih _ (by rw [← hN]; sz_lt) rfl hP.2 hCalls hTryB hInv1 hBodyOpt
          obtain ⟨hStFree, hExtAll, hM1All, hM2All⟩ := hInv.allocExit hNeA hIdXVal hIdXOrigVal hM1Alloc hM2Alloc hStBody hExtBody hM1Body hM2Body
          exact ⟨φ', _, .allocate_ok (by rw [hFn]; exact hEsOrig) (by rw [hFn]; exact hDOrig)
            hEsGe hDimsOk hAllocOrig hBodyOrig, hStFree, hExtAll, hM1All, hM2All⟩
  | makeBuffer sym baseE? esE? dims body =>
    rw [stmtIsPureSeq_makeBuffer] at hP; simp_bool at hP
    obtain ⟨hBad, body', hTryB, rfl⟩ := option_ite_map_eq_some hTry; simp_bool at hBad
    cases hEv with | makeBuffer_ok hEsOpt hBaseOpt hDimsOpt hBuildOpt hValOpt hBodyOpt =>
      rename_i _ st2Opt _ esV baseOpt? rawDims _
      transport_eval evalOptIntExpr_rel rtEnv.exprFns (fun _ => true) (stOpt := stOpt) (stOrig := stOrig) 0 hP.1.1.2 hInv.env_rel.val_rel, hEsOpt => hEsOrig
      obtain ⟨baseOrig?, hSt2Eq, hBaseOrig, hBaseRel, hBaseProps⟩ :=
        basePair_sound (stOrig := stOrig) rtEnv.exprFns (fun _ => true) hInv.env_rel baseE? baseOpt?
          hP.1.1.1 (by cases baseE? <;> rfl) (by cases baseE? <;> exact hBaseOpt)
      subst st2Opt
      transport_eval evalDimExprs_rel rtEnv.exprFns (fun _ => true) (stOpt := stOpt) (stOrig := stOrig) 1 DimVal.unfolded hP.1.2 hInv.env_rel.val_rel, hDimsOpt => hDOrig
      have hMR := buildMakeBufferVal_rel (φ := φ) (baseOpt? := baseOpt?) (baseOrig? := baseOrig?) esV rawDims (by cases baseOpt? <;> cases baseOrig? <;> exact hBaseRel)
      rw [hBuildOpt] at hMR; cases hBuildOrig : buildMakeBufferVal baseOrig? esV rawDims with
      | error _ => rw [hBuildOrig] at hMR; cases hMR
      | ok bufOrig =>
        rw [hBuildOrig] at hMR
        have hValOrig : bufOrig.validate = true := by unfold BufferVal.validate at hValOpt ⊢; rw [← hMR.1, ← hMR.2.1]; exact hValOpt
        have hInv1 := hInv.makeBufferStep hBad.1 hBad.2 hP.1.1.1 (by cases baseE? <;> exact hBaseOpt) hBuildOpt hMR hBaseProps
        obtain ⟨φ', stOrig', hBodyOrig, hRest⟩ := ih _ (by rw [← hN]; sz_lt) rfl hP.2 hCalls hTryB hInv1 hBodyOpt
        refine ⟨φ', stOrig', .makeBuffer_ok (by rw [hFn]; exact hEsOrig) ?_ (by rw [hFn]; exact hDOrig) hBuildOrig hValOrig hBodyOrig, hRest⟩
        cases baseE? with | none => exact hBaseOrig | some _ => rcases hBaseOrig with ⟨bv, hbv, hEq⟩; exact ⟨bv, by rw [hFn]; exact hbv, hEq⟩
  | cloneBuffer sym src body =>
    rw [stmtIsPureSeq_cloneBuffer] at hP; obtain ⟨hNe, body', hTryB, rfl⟩ := tryAlias_ne_inv hTry
    cases hEv with | cloneBuffer hLOpt hBodyOpt =>
      obtain ⟨_, hLOrig, hRel, hRng⟩ := hInv.lookupBuf_opt hLOpt
      obtain ⟨φ', stOrig', hBodyOrig, hRest⟩ := ih _ (by rw [← hN]; sz_lt) rfl hP hCalls hTryB
        (tryAliasInv_set_view hInv hNe hLOpt hLOrig (bufRel_clone hRel) (fun _ h => h) hRng) hBodyOpt
      exact ⟨φ', stOrig', .cloneBuffer hLOrig hBodyOrig, hRest⟩
  | cropBuffer sym src bounds body =>
    rw [stmtIsPureSeq_cropBuffer] at hP; simp_bool at hP; obtain ⟨hNe, body', hTryB, rfl⟩ := tryAlias_ne_inv hTry
    cases hEv with | cropBuffer hLOpt hBndOpt hBodyOpt =>
      transport_eval evalOptIntervalList_rel rtEnv.exprFns (fun _ => true) (stOpt := stOpt) (stOrig := stOrig) hP.1 hInv.env_rel.val_rel, hBndOpt => hBndOrig
      obtain ⟨_, hLOrig, hRel, hRng⟩ := hInv.lookupBuf_opt hLOpt
      obtain ⟨φ', stOrig', hBodyOrig, hRest⟩ := ih _ (by rw [← hN]; sz_lt) rfl hP.2 hCalls hTryB
        (tryAliasInv_set_view hInv hNe hLOpt hLOrig (bufRel_cropBuffer hRel _)
          (backing_eq_or_none_imp (backing_of_cropBuffer _ _)) (bufCoordMapInRange_cropBuffer hRng _)) hBodyOpt
      exact ⟨φ', stOrig', .cropBuffer hLOrig (by rw [hFn]; exact hBndOrig) hBodyOrig, hRest⟩
  | cropDim sym src dim bounds body =>
    rw [stmtIsPureSeq_cropDim] at hP; simp_bool at hP; obtain ⟨hNe, body', hTryB, rfl⟩ := tryAlias_ne_inv hTry
    cases hEv with | cropDim hLOpt hIvOpt hBodyOpt =>
      rename_i _ srcOpt _; obtain ⟨srcOrig, hLOrig, hRel, hRng⟩ := hInv.lookupBuf_opt hLOpt
      have hDimEq : srcOpt.dim dim = srcOrig.dim dim := by simp [BufferVal.dim, hRel.2.1]
      transport_eval evalIntervalExprWithDefault_rel rtEnv.exprFns (fun _ => true) (stOpt := stOpt) (stOrig := stOrig) (srcOpt.dim dim).bounds hP.1 hInv.env_rel.val_rel, hIvOpt => hIvOrig
      obtain ⟨φ', stOrig', hBodyOrig, hRest⟩ := ih _ (by rw [← hN]; sz_lt) rfl hP.2 hCalls hTryB
        (tryAliasInv_set_view hInv hNe hLOpt hLOrig (bufRel_cropDim hRel dim _ _)
          (backing_eq_or_none_imp (backing_of_cropDim _ dim _ _)) (bufCoordMapInRange_cropDim hRng dim _ _)) hBodyOpt
      exact ⟨φ', stOrig', .cropDim hLOrig (by rw [hFn, ← hDimEq]; exact hIvOrig) hBodyOrig, hRest⟩
  | sliceBuffer sym src atCoords body =>
    rw [stmtIsPureSeq_sliceBuffer] at hP; simp_bool at hP; obtain ⟨hNe, body', hTryB, rfl⟩ := tryAlias_ne_inv hTry
    cases hEv with | sliceBuffer hLOpt hAtOpt hBodyOpt =>
      transport_eval evalOptIntExprList_rel rtEnv.exprFns (fun _ => true) atCoords _ _ stOpt stOrig hP.1 hInv.env_rel.val_rel, hAtOpt => hAtOrig
      obtain ⟨_, hLOrig, hRel, hRng⟩ := hInv.lookupBuf_opt hLOpt
      obtain ⟨φ', stOrig', hBodyOrig, hRest⟩ := ih _ (by rw [← hN]; sz_lt) rfl hP.2 hCalls hTryB
        (tryAliasInv_set_view hInv hNe hLOpt hLOrig (bufRel_sliceBuffer hRel _)
          (backing_eq_or_none_imp (backing_of_sliceBuffer _ _)) (bufCoordMapInRange_sliceBuffer hRng _)) hBodyOpt
      exact ⟨φ', stOrig', .sliceBuffer hLOrig (by rw [hFn]; exact hAtOrig) hBodyOrig, hRest⟩
  | sliceDim sym src dim atCoord body =>
    rw [stmtIsPureSeq_sliceDim] at hP; simp_bool at hP; obtain ⟨hNe, body', hTryB, rfl⟩ := tryAlias_ne_inv hTry
    cases hEv with | sliceDim hLOpt hAtOpt hBodyOpt =>
      transport_eval evalIntExpr_rel rtEnv.exprFns (fun _ => true) (stOpt := stOpt) (stOrig := stOrig) hP.1 hInv.env_rel.val_rel, hAtOpt => hAtOrig
      obtain ⟨_, hLOrig, hRel, hRng⟩ := hInv.lookupBuf_opt hLOpt
      obtain ⟨φ', stOrig', hBodyOrig, hRest⟩ := ih _ (by rw [← hN]; sz_lt) rfl hP.2 hCalls hTryB
        (tryAliasInv_set_view hInv hNe hLOpt hLOrig (bufRel_sliceDim hRel dim _)
          (backing_eq_or_none_imp (backing_of_sliceDim _ dim _)) (bufCoordMapInRange_sliceDim hRng dim _)) hBodyOpt
      exact ⟨φ', stOrig', .sliceDim hLOrig (by rw [hFn]; exact hAtOrig) hBodyOrig, hRest⟩
  | transpose sym src perm body =>
    rw [stmtIsPureSeq_transpose] at hP; obtain ⟨hNe, body', hTryB, rfl⟩ := tryAlias_ne_inv hTry
    cases hEv with | transpose hLOpt hBodyOpt =>
      obtain ⟨_, hLOrig, hRel, _⟩ := hInv.lookupBuf_opt hLOpt
      obtain ⟨φ', stOrig', hBodyOrig, hRest⟩ := ih _ (by rw [← hN]; sz_lt) rfl hP hCalls hTryB
        (tryAliasInv_set_view hInv hNe hLOpt hLOrig (bufRel_transpose hRel perm) (fun _ h => h) (bufCoordMapInRange_transpose _ perm)) hBodyOpt
      exact ⟨φ', stOrig', .transpose hLOrig hBodyOrig, hRest⟩
  | letStmt lets body isCl isCo maxS =>
    rw [stmtIsPureSeq_let] at hP; simp_bool at hP
    obtain ⟨hBad, body', hTryB, rfl⟩ := option_ite_map_eq_some hTry; simp_bool at hBad; rcases hBad with ⟨⟨rfl, hNoSymA⟩, hNoMA⟩
    cases hEv with | let_stmt hLetsOpt hBodyOpt =>
      simp only [applyLetEnv, Bool.false_eq_true, ↓reduceIte] at hBodyOpt
      have hLR := evalLetExprBindings_rel rtEnv.exprFns (fun _ => true) lets envOpt envOrig stOpt stOrig hP.1 hInv.env_rel.val_rel
      rw [hLetsOpt] at hLR; cases hLetsOrig : evalLetExprBindings rtEnv.exprFns (fun _ => true) envOrig stOrig lets with
      | error _ => rw [hLetsOrig] at hLR; cases hLR
      | ok pO =>
        rcases pO with ⟨_, _⟩; rw [hLetsOrig] at hLR; rcases hLR with ⟨_, rfl, rfl⟩
        obtain ⟨φ', stOrig', hBodyOrig, hRest⟩ := ih _ (by rw [← hN]; sz_lt) rfl hP.2 hCalls hTryB
          (hInv.letStep hP.1 hNoSymA hNoMA hLetsOpt hLetsOrig) hBodyOpt
        exact ⟨φ', stOrig', .let_stmt (by rw [hFn]; exact hLetsOrig) (by simpa [applyLetEnv] using hBodyOrig), hRest⟩
  | _ => simp only [tryAliasTarget] at hTry; cases hTry

theorem tryAliasTarget_complete {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv}
    (hRef : rtEnv.Refines opEnv spec) {n₀ : Nat}
    {symA : Var} {storageA : MemoryType} {esA : Expr} {dimsA : List DimExpr}
    {idA idAOrig : AllocId} {bufAOpt bufAOrig : BufferVal}
    {esValA : Int} {rawDimsA : List DimVal} {envAOpt envAOrig : Env} :
    ∀ {s s' : Stmt} {aliasesA shadowed : List Var} {φ : AllocId → Option AllocId}
      {stOpt stOrig stOrig' : RuntimeState} {envOpt envOrig : Env},
      stmtIsPureSeq s = true →
      tryAliasTarget symA storageA esA dimsA aliasesA shadowed s = some s' →
      TryAliasInv rtEnv.exprFns n₀ symA storageA esA dimsA idA idAOrig bufAOpt bufAOrig esValA rawDimsA
        envAOpt envAOrig aliasesA shadowed φ stOpt stOrig envOpt envOrig →
      EvalStmtValid opEnv spec rtEnv envOrig stOrig s (.ok stOrig') →
      ∃ (φ' : AllocId → Option AllocId) (stOpt' : RuntimeState),
        EvalStmtValid opEnv spec rtEnv envOpt stOpt s' (.ok stOpt') ∧
        StateRel n₀ φ' (fun _ _ => True) stOpt' stOrig' ∧
        PhiExtExcept idA stOpt.heap stOrig.heap φ φ' ∧
        HeapMetaPreserved stOpt.heap stOpt'.heap ∧
        HeapMetaPreserved stOrig.heap stOrig'.heap := by
  intro s
  induction hN : sizeOf s using Nat.strong_induction_on generalizing s with
  | ind n ih =>
  intro s' aliasesA shadowed φ stOpt stOrig stOrig' envOpt envOrig hP hTry hInv hEv
  cases s with
  | allocate symB storageB esB dimsB bodyB =>
    rw [stmtIsPureSeq_allocate] at hP; simp_bool at hP
    generalize hOutEq : EvalOutcome.ok stOrig' = outAll at hEv
    cases hEv with
    | allocate_ok hEsOrig hDimsOrig hEsGe hDimsOk hAllocOrig hBodyOrig =>
      rename_i st1Orig st2Orig esVB rawDimsB idB bufBOrig hNewOrig outBody
      cases outBody with
      | failed _ _ => simp [EvalOutcome.freeOnExit] at hOutEq
      | ok stBodyOrig =>
        simp only [EvalOutcome.freeOnExit, EvalOutcome.ok.injEq] at hOutEq; subst stOrig'
        rcases tryAliasTarget_allocate_inv hTry with ⟨hSymBNotA, hChkB, hDir⟩ | ⟨hSymBNeA, bodyB', hTryB, rfl⟩
        · rcases hDir with ⟨hComp, rfl⟩ | ⟨bounds, hComp, rfl⟩
          · obtain ⟨rfl, rfl, _, hPDA, hPDB, hShEs, hShDA, _, hStrNone, hDimsBEquiv⟩ := checkInPlaceCompat_inv hComp
            have hEsP := hEsOrig.symm.trans (hInv.evalEsA hShEs).2; peel_monad at hEsP; rcases hEsP with ⟨_, _⟩; subst esVB; subst st1Orig
            obtain ⟨hDAOpt, hDAOrig⟩ := hInv.evalDimsA hShDA
            have hDP := ((evalDimExprs_of_dimExprListEquiv hPDB hPDA hDimsBEquiv).mp hDimsOrig).symm.trans hDAOrig
            peel_monad at hDP; rcases hDP with ⟨_, _⟩; subst rawDimsB; subst st2Orig
            obtain ⟨hIdBEq, hMOrigAlloc, hP1⟩ := direct_clone_phase1 hInv hSymBNotA hPDA hStrNone hDAOpt hAllocOrig
            obtain ⟨φ', mask', stBodyOpt, hBodyOpt, hStBody, hMask', hExtBody, hM1Body, hM2Body⟩ :=
              checkBodyBForInPlace_complete hRef hP.2 hChkB hP1 hBodyOrig
            obtain ⟨hStDrop, hExtDrop, hM2All⟩ := direct_hit_finish hInv hIdBEq hMOrigAlloc hStBody hMask' hExtBody hM2Body
            exact ⟨_, stBodyOpt, .cloneBuffer hInv.lookupBuf_symA hBodyOpt, hStDrop, hExtDrop, hM1Body, hM2All⟩
          · obtain ⟨rfl, rfl, _, hPDA, hPDB, hShEs, hShDA, _, rfl, hLenEq, hDimCompat⟩ := checkInPlaceCompat_inv hComp
            have hEsP := hEsOrig.symm.trans (hInv.evalEsA hShEs).2; peel_monad at hEsP; rcases hEsP with ⟨_, _⟩; subst esVB; subst st1Orig
            obtain ⟨hDAOpt, _⟩ := hInv.evalDimsA hShDA
            transport_eval evalDimExprs_rel rtEnv.exprFns (fun _ => true) (stOpt := stOpt) (stOrig := stOrig) 1 DimVal.unfolded hPDB hInv.env_rel.val_rel, hDimsOrig => hDBOpt
            obtain ⟨hEvBndOpt, _⟩ := evalOptIntervalList_of_evalDimExprs_crop _ _ envOpt stOpt
              (checkDimCropCompat_shape hLenEq hDimCompat) hDBOpt (List.all_eq_true.mp hPDB)
            obtain ⟨_, hIdBEq, hMOrigAlloc, hP1⟩ := direct_crop_phase1 hInv hSymBNotA hPDA hPDB hLenEq hDimCompat hDAOpt hDBOpt hAllocOrig
            obtain ⟨φ', mask', stBodyOpt, hBodyOpt, hStBody, hMask', hExtBody, hM1Body, hM2Body⟩ :=
              checkBodyBForInPlace_complete hRef hP.2 hChkB hP1 hBodyOrig
            obtain ⟨hStDrop, hExtDrop, hM2All⟩ := direct_hit_finish hInv hIdBEq hMOrigAlloc hStBody hMask' hExtBody hM2Body
            exact ⟨_, stBodyOpt, .cropBuffer hInv.lookupBuf_symA hEvBndOpt hBodyOpt, hStDrop, hExtDrop, hM1Body, hM2All⟩
        · transport_eval evalIntExpr_rel rtEnv.exprFns (fun _ => true) (stOpt := stOpt) (stOrig := stOrig) hP.1.1 hInv.env_rel.val_rel, hEsOrig => hEsOpt
          transport_eval evalDimExprs_rel rtEnv.exprFns (fun _ => true) (stOpt := stOpt) (stOrig := stOrig) 1 DimVal.unfolded hP.1.2 hInv.env_rel.val_rel, hDimsOrig => hDOpt
          rcases hAllocOpt : stOpt.heap.alloc (dropTrailingBroadcasts rawDimsB) esVB storageB with ⟨idX, bXOpt, hXOpt⟩
          obtain ⟨hNeA, hIdXVal, hIdXOrigVal, hM1Alloc, hM2Alloc, hInv1⟩ := hInv.allocStep hSymBNeA hAllocOpt hAllocOrig
          obtain ⟨φ', stBodyOpt, hBodyOpt, hStBody, hExtBody, hM1Body, hM2Body⟩ := ih _ (by rw [← hN]; sz_lt) rfl hP.2 hTryB hInv1 hBodyOrig
          obtain ⟨hStFree, hExtAll, hM1All, hM2All⟩ := hInv.allocExit hNeA hIdXVal hIdXOrigVal hM1Alloc hM2Alloc hStBody hExtBody hM1Body hM2Body
          exact ⟨φ', _, .allocate_ok hEsOpt hDOpt hEsGe hDimsOk hAllocOpt hBodyOpt, hStFree, hExtAll, hM1All, hM2All⟩
  | makeBuffer sym baseE? esE? dims body =>
    rw [stmtIsPureSeq_makeBuffer] at hP; simp_bool at hP
    obtain ⟨hBad, body', hTryB, rfl⟩ := option_ite_map_eq_some hTry; simp_bool at hBad
    cases hEv with | makeBuffer_ok hEsOrig hBaseOrig hDimsOrig hBuildOrig hValOrig hBodyOrig =>
      rename_i _ st2Orig _ esV baseOrig? rawDims _
      transport_eval evalOptIntExpr_rel rtEnv.exprFns (fun _ => true) (stOpt := stOpt) (stOrig := stOrig) 0 hP.1.1.2 hInv.env_rel.val_rel, hEsOrig => hEsOpt
      obtain ⟨baseOpt?, hSt2Eq, hBaseOpt, hBaseRel, hBaseProps⟩ :=
        basePair_complete (stOrig := stOrig) rtEnv.exprFns (fun _ => true) hInv.env_rel baseE? baseOrig?
          hP.1.1.1 (by cases baseE? <;> rfl) (by cases baseE? <;> exact hBaseOrig)
      subst st2Orig
      transport_eval evalDimExprs_rel rtEnv.exprFns (fun _ => true) (stOpt := stOpt) (stOrig := stOrig) 1 DimVal.unfolded hP.1.2 hInv.env_rel.val_rel, hDimsOrig => hDOpt
      have hMR := buildMakeBufferVal_rel (φ := φ) (baseOpt? := baseOpt?) (baseOrig? := baseOrig?) esV rawDims (by cases baseOpt? <;> cases baseOrig? <;> exact hBaseRel)
      rw [hBuildOrig] at hMR; cases hBuildOpt : buildMakeBufferVal baseOpt? esV rawDims with
      | error _ => rw [hBuildOpt] at hMR; cases hMR
      | ok bufOpt =>
        rw [hBuildOpt] at hMR
        have hValOpt : bufOpt.validate = true := by unfold BufferVal.validate at hValOrig ⊢; rw [hMR.1, hMR.2.1]; exact hValOrig
        have hInv1 := hInv.makeBufferStep hBad.1 hBad.2 hP.1.1.1 hBaseOpt hBuildOpt hMR hBaseProps
        obtain ⟨φ', stOpt', hBodyOpt, hRest⟩ := ih _ (by rw [← hN]; sz_lt) rfl hP.2 hTryB hInv1 hBodyOrig
        exact ⟨φ', stOpt', .makeBuffer_ok hEsOpt (by cases baseE? <;> exact hBaseOpt) hDOpt hBuildOpt hValOpt hBodyOpt, hRest⟩
  | cloneBuffer sym src body =>
    rw [stmtIsPureSeq_cloneBuffer] at hP; obtain ⟨hNe, body', hTryB, rfl⟩ := tryAlias_ne_inv hTry
    cases hEv with | cloneBuffer hLOrig hBodyOrig =>
      obtain ⟨_, hLOpt, hRel, hRng⟩ := hInv.lookupBuf_orig hLOrig
      obtain ⟨φ', stOpt', hBodyOpt, hRest⟩ := ih _ (by rw [← hN]; sz_lt) rfl hP hTryB
        (tryAliasInv_set_view hInv hNe hLOpt hLOrig (bufRel_clone hRel) (fun _ h => h) hRng) hBodyOrig
      exact ⟨φ', stOpt', .cloneBuffer hLOpt hBodyOpt, hRest⟩
  | cropBuffer sym src bounds body =>
    rw [stmtIsPureSeq_cropBuffer] at hP; simp_bool at hP; obtain ⟨hNe, body', hTryB, rfl⟩ := tryAlias_ne_inv hTry
    cases hEv with | cropBuffer hLOrig hBndOrig hBodyOrig =>
      transport_eval evalOptIntervalList_rel rtEnv.exprFns (fun _ => true) (stOpt := stOpt) (stOrig := stOrig) hP.1 hInv.env_rel.val_rel, hBndOrig => hBndOpt
      obtain ⟨_, hLOpt, hRel, hRng⟩ := hInv.lookupBuf_orig hLOrig
      obtain ⟨φ', stOpt', hBodyOpt, hRest⟩ := ih _ (by rw [← hN]; sz_lt) rfl hP.2 hTryB
        (tryAliasInv_set_view hInv hNe hLOpt hLOrig (bufRel_cropBuffer hRel _)
          (backing_eq_or_none_imp (backing_of_cropBuffer _ _)) (bufCoordMapInRange_cropBuffer hRng _)) hBodyOrig
      exact ⟨φ', stOpt', .cropBuffer hLOpt hBndOpt hBodyOpt, hRest⟩
  | cropDim sym src dim bounds body =>
    rw [stmtIsPureSeq_cropDim] at hP; simp_bool at hP; obtain ⟨hNe, body', hTryB, rfl⟩ := tryAlias_ne_inv hTry
    cases hEv with | cropDim hLOrig hIvOrig hBodyOrig =>
      rename_i _ srcOrig _; obtain ⟨srcOpt, hLOpt, hRel, hRng⟩ := hInv.lookupBuf_orig hLOrig
      have hDimEq : srcOpt.dim dim = srcOrig.dim dim := by simp [BufferVal.dim, hRel.2.1]
      transport_eval evalIntervalExprWithDefault_rel rtEnv.exprFns (fun _ => true) (stOpt := stOpt) (stOrig := stOrig) (srcOrig.dim dim).bounds hP.1 hInv.env_rel.val_rel, hIvOrig => hIvOpt
      obtain ⟨φ', stOpt', hBodyOpt, hRest⟩ := ih _ (by rw [← hN]; sz_lt) rfl hP.2 hTryB
        (tryAliasInv_set_view hInv hNe hLOpt hLOrig (bufRel_cropDim hRel dim _ _)
          (backing_eq_or_none_imp (backing_of_cropDim _ dim _ _)) (bufCoordMapInRange_cropDim hRng dim _ _)) hBodyOrig
      exact ⟨φ', stOpt', .cropDim hLOpt (by rw [hDimEq]; exact hIvOpt) hBodyOpt, hRest⟩
  | sliceBuffer sym src atCoords body =>
    rw [stmtIsPureSeq_sliceBuffer] at hP; simp_bool at hP; obtain ⟨hNe, body', hTryB, rfl⟩ := tryAlias_ne_inv hTry
    cases hEv with | sliceBuffer hLOrig hAtOrig hBodyOrig =>
      transport_eval evalOptIntExprList_rel rtEnv.exprFns (fun _ => true) atCoords _ _ stOpt stOrig hP.1 hInv.env_rel.val_rel, hAtOrig => hAtOpt
      obtain ⟨_, hLOpt, hRel, hRng⟩ := hInv.lookupBuf_orig hLOrig
      obtain ⟨φ', stOpt', hBodyOpt, hRest⟩ := ih _ (by rw [← hN]; sz_lt) rfl hP.2 hTryB
        (tryAliasInv_set_view hInv hNe hLOpt hLOrig (bufRel_sliceBuffer hRel _)
          (backing_eq_or_none_imp (backing_of_sliceBuffer _ _)) (bufCoordMapInRange_sliceBuffer hRng _)) hBodyOrig
      exact ⟨φ', stOpt', .sliceBuffer hLOpt hAtOpt hBodyOpt, hRest⟩
  | sliceDim sym src dim atCoord body =>
    rw [stmtIsPureSeq_sliceDim] at hP; simp_bool at hP; obtain ⟨hNe, body', hTryB, rfl⟩ := tryAlias_ne_inv hTry
    cases hEv with | sliceDim hLOrig hAtOrig hBodyOrig =>
      transport_eval evalIntExpr_rel rtEnv.exprFns (fun _ => true) (stOpt := stOpt) (stOrig := stOrig) hP.1 hInv.env_rel.val_rel, hAtOrig => hAtOpt
      obtain ⟨_, hLOpt, hRel, hRng⟩ := hInv.lookupBuf_orig hLOrig
      obtain ⟨φ', stOpt', hBodyOpt, hRest⟩ := ih _ (by rw [← hN]; sz_lt) rfl hP.2 hTryB
        (tryAliasInv_set_view hInv hNe hLOpt hLOrig (bufRel_sliceDim hRel dim _)
          (backing_eq_or_none_imp (backing_of_sliceDim _ dim _)) (bufCoordMapInRange_sliceDim hRng dim _)) hBodyOrig
      exact ⟨φ', stOpt', .sliceDim hLOpt hAtOpt hBodyOpt, hRest⟩
  | transpose sym src perm body =>
    rw [stmtIsPureSeq_transpose] at hP; obtain ⟨hNe, body', hTryB, rfl⟩ := tryAlias_ne_inv hTry
    cases hEv with | transpose hLOrig hBodyOrig =>
      obtain ⟨_, hLOpt, hRel, _⟩ := hInv.lookupBuf_orig hLOrig
      obtain ⟨φ', stOpt', hBodyOpt, hRest⟩ := ih _ (by rw [← hN]; sz_lt) rfl hP hTryB
        (tryAliasInv_set_view hInv hNe hLOpt hLOrig (bufRel_transpose hRel perm) (fun _ h => h) (bufCoordMapInRange_transpose _ perm)) hBodyOrig
      exact ⟨φ', stOpt', .transpose hLOpt hBodyOpt, hRest⟩
  | letStmt lets body isCl isCo maxS =>
    rw [stmtIsPureSeq_let] at hP; simp_bool at hP
    obtain ⟨hBad, body', hTryB, rfl⟩ := option_ite_map_eq_some hTry; simp_bool at hBad; rcases hBad with ⟨⟨rfl, hNoSymA⟩, hNoMA⟩
    cases hEv with | let_stmt hLetsOrig hBodyOrig =>
      simp only [applyLetEnv, Bool.false_eq_true, ↓reduceIte] at hBodyOrig
      have hLR := evalLetExprBindings_rel rtEnv.exprFns (fun _ => true) lets envOpt envOrig stOpt stOrig hP.1 hInv.env_rel.val_rel
      rw [hLetsOrig] at hLR; cases hLetsOpt : evalLetExprBindings rtEnv.exprFns (fun _ => true) envOpt stOpt lets with
      | error _ => rw [hLetsOpt] at hLR; cases hLR
      | ok pO =>
        rcases pO with ⟨_, _⟩; rw [hLetsOpt] at hLR; rcases hLR with ⟨_, rfl, rfl⟩
        obtain ⟨φ', stOpt', hBodyOpt, hRest⟩ := ih _ (by rw [← hN]; sz_lt) rfl hP.2 hTryB
          (hInv.letStep hP.1 hNoSymA hNoMA hLetsOpt hLetsOrig) hBodyOrig
        exact ⟨φ', stOpt', .let_stmt hLetsOpt (by simpa [applyLetEnv] using hBodyOpt), hRest⟩
  | _ => simp only [tryAliasTarget] at hTry; cases hTry

end Slinky.Builder
