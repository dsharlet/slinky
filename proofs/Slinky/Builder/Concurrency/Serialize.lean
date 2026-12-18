/-
Trace serialization for a parallel loop via dynamic worker-ownership bubble sort (`inversions`
induction) + `swap_adjacent_steps` + `noFailTrace_embed`.

Given an adjacent-inversion disjointness oracle `InvSwapOracle`, any `NoFailTrace` spanning
`step_loop_parallel` → `τ_mid` → `ret_joinLoop` (from a singleton root task running a closure-free
parallel loop) is serialized into a `step_loop_serial` + `m` embedded worker traces +
`ret_loopNext_nil`, preserving `shared` up to an allocation permutation fixing pre-existing
allocations and strictly decreasing `parCount` by 1.
-/

module

public import Slinky.Builder.Concurrency.Commute

@[expose] public section

namespace Slinky.Builder

/-! ### Section 1: Composition of `IdPerm` Renamings -/

theorem allocPermFixesGe_mono {N N' : Nat} {πA : IdPerm AllocId}
    (hFix : AllocPermFixesGe N πA) (hLe : N ≤ N') : AllocPermFixesGe N' πA :=
  fun id hGe => hFix id (Nat.le_trans hLe hGe)

theorem taskPermFixesGe_mono {T T' : Nat} {πT : IdPerm TaskId}
    (hFix : TaskPermFixesGe T πT) (hLe : T ≤ T') : TaskPermFixesGe T' πT :=
  fun t hGe => hFix t (Nat.le_trans hLe hGe)

theorem allocPermFixesGe_comp {N : Nat} {πA₁ πA₂ : IdPerm AllocId}
    (h1 : AllocPermFixesGe N πA₁) (h2 : AllocPermFixesGe N πA₂) :
    AllocPermFixesGe N (πA₂.comp πA₁) :=
  fun id hGe => by simp only [IdPerm.comp, h1 id hGe, h2 id hGe]

theorem taskPermFixesGe_comp {T : Nat} {πT₁ πT₂ : IdPerm TaskId}
    (h1 : TaskPermFixesGe T πT₁) (h2 : TaskPermFixesGe T πT₂) :
    TaskPermFixesGe T (πT₂.comp πT₁) :=
  fun t hGe => by simp only [IdPerm.comp, h1 t hGe, h2 t hGe]

theorem renameBacking_comp (πA₁ πA₂ : IdPerm AllocId) (bk : BufBacking) :
    renameBacking πA₂ (renameBacking πA₁ bk) = renameBacking (πA₂.comp πA₁) bk := by
  cases bk <;> rfl

theorem renameBufPtr_comp (πA₁ πA₂ : IdPerm AllocId) (p : BufPtr) :
    renameBufPtr πA₂ (renameBufPtr πA₁ p) = renameBufPtr (πA₂.comp πA₁) p := by
  rcases p with ⟨bk, c⟩; simp [renameBufPtr, renameBacking_comp]

theorem renameBuf_comp (πA₁ πA₂ : IdPerm AllocId) (b : BufferVal) :
    renameBuf πA₂ (renameBuf πA₁ b) = renameBuf (πA₂.comp πA₁) b := by
  rcases b with ⟨bk, es, ds, cm⟩; simp [renameBuf, renameBacking_comp]

theorem renameVal_comp (πA₁ πA₂ : IdPerm AllocId) (v : RuntimeVal) :
    renameVal πA₂ (renameVal πA₁ v) = renameVal (πA₂.comp πA₁) v := by
  cases v with
  | int _ | task _ => rfl
  | ptr op => cases op <;> simp [renameVal, renameBufPtr_comp]
  | buf b => simp [renameVal, renameBuf_comp]

theorem renameEnv_comp (πA₁ πA₂ : IdPerm AllocId) (e : Env) :
    renameEnv πA₂ (renameEnv πA₁ e) = renameEnv (πA₂.comp πA₁) e := by
  funext v; unfold renameEnv; cases e v <;> simp [renameVal_comp]

theorem renameHeap_comp {πA₁ πA₂ : IdPerm AllocId} {h : Heap}
    (hFix₂ : AllocPermFixesGe h.allocs.length πA₂) :
    renameHeap πA₂ (renameHeap πA₁ h) = renameHeap (πA₂.comp πA₁) h := by
  rcases h with ⟨allocs⟩
  refine heap_ext_of_get? (by simp [renameHeap]) (fun id a1 a2 hg1 hg2 => ?_)
  have hLt : id.id < allocs.length := by
    simp only [renameHeap, Heap.get?, List.getElem?_map] at hg2
    cases hr : (List.range allocs.length)[id.id]? with
    | none => rw [hr] at hg2; cases hg2
    | some _ => have := (List.getElem?_eq_some_iff.mp hr).1; simpa using this
  have hInv2Lt : (πA₂.invFun ⟨id.id⟩).id < allocs.length := hFix₂.inv_lt hLt
  simp only [renameHeap, Heap.get?, List.getElem?_map, List.length_map, List.length_range,
    List.getElem?_range hLt, Option.map_some, Option.some.injEq] at hg1 hg2
  rw [List.getElem?_range hInv2Lt, Option.map_some, Option.getD_some] at hg1
  have hInvEq : πA₁.invFun ⟨(πA₂.invFun ⟨id.id⟩).id⟩ = (πA₂.comp πA₁).invFun ⟨id.id⟩ := rfl
  rw [hInvEq] at hg1; rw [← hg1, ← hg2]

theorem renameSems_comp (πA₁ πA₂ : IdPerm AllocId) (s : Semaphores) :
    renameSems πA₂ (renameSems πA₁ s) = renameSems (πA₂.comp πA₁) s := by
  funext p; unfold renameSems
  rw [renameBufPtr_comp]
  have hSymm : πA₁.symm.comp πA₂.symm = (πA₂.comp πA₁).symm := rfl
  rw [hSymm]

theorem renameState_comp {πA₁ πA₂ : IdPerm AllocId} {st : RuntimeState}
    (hFix₂ : AllocPermFixesGe st.heap.allocs.length πA₂) :
    renameState πA₂ (renameState πA₁ st) = renameState (πA₂.comp πA₁) st := by
  rcases st with ⟨h, s, tr, nt⟩
  simp [renameState, renameHeap_comp hFix₂, renameSems_comp]

theorem renameKontFrame_comp (πA₁ πA₂ : IdPerm AllocId) (πT₁ πT₂ : IdPerm TaskId) (f : KontFrame) :
    renameKontFrame πA₂ πT₂ (renameKontFrame πA₁ πT₁ f) =
      renameKontFrame (πA₂.comp πA₁) (πT₂.comp πT₁) f := by
  cases f with
  | seq _ _ | restoreEnv _ | loopNext _ _ _ _ | freeOnExit _ _ | joinAsync _ _ =>
    simp [renameKontFrame, renameEnv_comp, IdPerm.comp]
  | joinLoop ch e =>
    simp [renameKontFrame, renameEnv_comp, List.map_map, Function.comp_def, IdPerm.comp]

theorem renameTaskStatus_comp (πA₁ πA₂ : IdPerm AllocId) (πT₁ πT₂ : IdPerm TaskId) (ts : TaskStatus) :
    renameTaskStatus πA₂ πT₂ (renameTaskStatus πA₁ πT₁ ts) =
      renameTaskStatus (πA₂.comp πA₁) (πT₂.comp πT₁) ts := by
  cases ts with
  | running _ _ _ | returnOk _ | unwindFail _ _ =>
    simp [renameTaskStatus, renameEnv_comp, List.map_map, Function.comp_def, renameKontFrame_comp]
  | done _ => rfl

theorem renameTasks_comp {πA₁ πA₂ : IdPerm AllocId} {πT₁ πT₂ : IdPerm TaskId} {ts : List TaskStatus}
    (hFixT₂ : TaskPermFixesGe ts.length πT₂) :
    renameTasks πA₂ πT₂ (renameTasks πA₁ πT₁ ts) = renameTasks (πA₂.comp πA₁) (πT₂.comp πT₁) ts := by
  refine List.ext_getElem (by simp [renameTasks]) (fun j hj1 hj2 => ?_)
  have hj : j < ts.length := by simp [renameTasks] at hj2; exact hj2
  have hInv2Lt : (πT₂.invFun ⟨j⟩).id < ts.length := hFixT₂.inv_lt hj
  simp only [renameTasks, List.getElem_map, List.getElem_range]
  rw [List.getElem?_map, List.getElem?_range hInv2Lt, Option.map_some, Option.getD_some,
    renameTaskStatus_comp]
  rfl

theorem renameConcState_comp {πA₁ πA₂ : IdPerm AllocId} {πT₁ πT₂ : IdPerm TaskId} {cs : ConcState}
    (hFixA₂ : AllocPermFixesGe cs.shared.heap.allocs.length πA₂)
    (hFixT₂ : TaskPermFixesGe cs.tasks.length πT₂) :
    renameConcState πA₂ πT₂ (renameConcState πA₁ πT₁ cs) =
      renameConcState (πA₂.comp πA₁) (πT₂.comp πT₁) cs := by
  rcases cs with ⟨ts, st⟩
  simp [renameConcState, renameTasks_comp hFixT₂, renameState_comp hFixA₂]

/-! ### Section 2: Dynamic Worker Ownership (`TraceOwned`) & Inversions -/

/-- Update worker ownership after a step by `tid` changing `tasks.length` from `oldLen` to `newLen`. -/
def updateOwner (owner : TaskId → Nat) (tid : TaskId) (oldLen newLen : Nat) : TaskId → Nat :=
  fun t => if oldLen ≤ t.id ∧ t.id < newLen then owner tid else owner t

/-- A `NoFailTrace` decorated with the dynamic worker key of each step and final ownership map. -/
inductive TraceOwned (opEnv : OpEnv) :
    (TaskId → Nat) → List (TaskId × Bool) → ConcState → ConcState → List Nat → (TaskId → Nat) → Prop where
  | nil (owner : TaskId → Nat) (cs : ConcState) :
      TraceOwned opEnv owner [] cs cs [] owner
  | cons {owner ownerFin : TaskId → Nat} {tid : TaskId} {isPar : Bool}
      {rest : List (TaskId × Bool)} {cs₀ cs₁ cs₂ : ConcState} {keys : List Nat} :
      NoFailStep opEnv tid isPar cs₀ cs₁ →
      TraceOwned opEnv (updateOwner owner tid cs₀.tasks.length cs₁.tasks.length) rest cs₁ cs₂ keys ownerFin →
      TraceOwned opEnv owner ((tid, isPar) :: rest) cs₀ cs₂ (owner tid :: keys) ownerFin

theorem TraceOwned.toTrace {opEnv : OpEnv} {owner ownerFin : TaskId → Nat}
    {steps : List (TaskId × Bool)} {cs₀ cs₁ : ConcState} {keys : List Nat}
    (h : TraceOwned opEnv owner steps cs₀ cs₁ keys ownerFin) :
    NoFailTrace opEnv steps cs₀ cs₁ := by
  induction h with
  | nil _ cs => exact .nil cs
  | cons hSt _ ih => exact .cons hSt ih

theorem TraceOwned.append {opEnv : OpEnv} {owner₀ owner₁ owner₂ : TaskId → Nat}
    {s₁ s₂ : List (TaskId × Bool)} {cs₀ cs₁ cs₂ : ConcState} {k₁ k₂ : List Nat}
    (h1 : TraceOwned opEnv owner₀ s₁ cs₀ cs₁ k₁ owner₁)
    (h2 : TraceOwned opEnv owner₁ s₂ cs₁ cs₂ k₂ owner₂) :
    TraceOwned opEnv owner₀ (s₁ ++ s₂) cs₀ cs₂ (k₁ ++ k₂) owner₂ := by
  induction h1 with
  | nil _ _ => exact h2
  | cons hSt _ ih => exact .cons hSt (ih h2)

theorem TraceOwned.ofTrace {opEnv : OpEnv} {steps : List (TaskId × Bool)} {cs₀ cs₁ : ConcState}
    (owner : TaskId → Nat) (hTr : NoFailTrace opEnv steps cs₀ cs₁) :
    ∃ keys ownerFin, TraceOwned opEnv owner steps cs₀ cs₁ keys ownerFin := by
  induction hTr generalizing owner with
  | nil cs => exact ⟨[], owner, .nil owner cs⟩
  | cons hSt _ ih =>
    obtain ⟨keys, ownerFin, hRest⟩ := ih (updateOwner owner _ _ _)
    exact ⟨_, ownerFin, .cons hSt hRest⟩

theorem traceOwned_lengths {opEnv : OpEnv} {owner ownerFin : TaskId → Nat}
    {steps : List (TaskId × Bool)} {cs₀ cs₁ : ConcState} {keys : List Nat}
    (hWf : ConcWf cs₀) (h : TraceOwned opEnv owner steps cs₀ cs₁ keys ownerFin) :
    cs₀.shared.heap.allocs.length ≤ cs₁.shared.heap.allocs.length ∧
    cs₀.tasks.length ≤ cs₁.tasks.length := by
  induction h with
  | nil _ _ => exact ⟨le_rfl, le_rfl⟩
  | cons hSt _ ih =>
    have hL := noFailStep_lengths hWf hSt
    have hR := ih (noFailStep_preserves_wf hWf hSt)
    exact ⟨Nat.le_trans hL.1 hR.1, Nat.le_trans hL.2.1 hR.2⟩

theorem traceOwned_owner_old {opEnv : OpEnv} {owner ownerFin : TaskId → Nat}
    {steps : List (TaskId × Bool)} {cs₀ cs₁ : ConcState} {keys : List Nat}
    (hWf : ConcWf cs₀) (h : TraceOwned opEnv owner steps cs₀ cs₁ keys ownerFin) :
    ∀ t : TaskId, t.id < cs₀.tasks.length → ownerFin t = owner t := by
  induction h with
  | nil _ _ => intro _ _; rfl
  | @cons owner _ tid _ _ csA csB _ _ hSt hRest ih =>
    intro t ht
    have hL := (noFailStep_lengths hWf hSt).2.1
    rw [ih (noFailStep_preserves_wf hWf hSt) t (Nat.lt_of_lt_of_le ht hL)]
    simp only [updateOwner, show ¬ (csA.tasks.length ≤ t.id ∧ t.id < csB.tasks.length) by omega, ↓reduceIte]

theorem traceOwned_equivariant {opEnv : OpEnv} {πA : IdPerm AllocId} {πT : IdPerm TaskId}
    {owner ownerFin owner' : TaskId → Nat} {steps : List (TaskId × Bool)}
    {cs₀ cs₁ : ConcState} {keys : List Nat}
    (hWf : ConcWf cs₀)
    (hFixA : AllocPermFixesGe cs₀.shared.heap.allocs.length πA)
    (hFixT : TaskPermFixesGe cs₀.tasks.length πT)
    (hOwnEq : ∀ t : TaskId, t.id < cs₀.tasks.length → owner' (πT.toFun t) = owner t)
    (hTr : TraceOwned opEnv owner steps cs₀ cs₁ keys ownerFin) :
    ∃ ownerFin',
      (∀ t : TaskId, t.id < cs₁.tasks.length → ownerFin' (πT.toFun t) = ownerFin t) ∧
      TraceOwned opEnv owner' (steps.map fun (t, b) => (πT.toFun t, b))
        (renameConcState πA πT cs₀) (renameConcState πA πT cs₁) keys ownerFin' := by
  induction hTr generalizing owner' with
  | nil _ cs => exact ⟨owner', hOwnEq, .nil owner' _⟩
  | @cons owner _ tid isPar rest csA csB csC keysR hSt hRest ih =>
    have hTidLt : tid.id < csA.tasks.length := noFailStep_tid_lt hSt
    have hL := noFailStep_lengths hWf hSt
    have hSt' := noFailStep_equivariant hWf hFixA hFixT hSt
    have hOwnTid : owner' (πT.toFun tid) = owner tid := hOwnEq tid hTidLt
    have hLenA : (renameConcState πA πT csA).tasks.length = csA.tasks.length := by simp [renameConcState, renameTasks]
    have hLenB : (renameConcState πA πT csB).tasks.length = csB.tasks.length := by simp [renameConcState, renameTasks]
    have hOwnEq' : ∀ t : TaskId, t.id < csB.tasks.length →
        updateOwner owner' (πT.toFun tid) (renameConcState πA πT csA).tasks.length
          (renameConcState πA πT csB).tasks.length (πT.toFun t) =
        updateOwner owner tid csA.tasks.length csB.tasks.length t := by
      intro t ht
      rw [hLenA, hLenB]
      unfold updateOwner
      by_cases hOld : t.id < csA.tasks.length
      · have hPtLt : (πT.toFun t).id < csA.tasks.length := hFixT.lt hOld
        simp only [show ¬ (csA.tasks.length ≤ (πT.toFun t).id ∧ (πT.toFun t).id < csB.tasks.length) by omega,
          show ¬ (csA.tasks.length ≤ t.id ∧ t.id < csB.tasks.length) by omega, ↓reduceIte]
        exact hOwnEq t hOld
      · have hFix : πT.toFun t = t := hFixT t (by omega)
        rw [hFix]
        have hIn : csA.tasks.length ≤ t.id ∧ t.id < csB.tasks.length := ⟨by omega, ht⟩
        simp only [hIn, and_self, ↓reduceIte, hOwnTid]
    obtain ⟨ownerFin', hFinEq, hRest'⟩ := ih (noFailStep_preserves_wf hWf hSt)
      (allocPermFixesGe_mono hFixA hL.1) (taskPermFixesGe_mono hFixT hL.2.1) hOwnEq'
    refine ⟨ownerFin', hFinEq, ?_⟩
    rw [List.map_cons, ← hOwnTid]
    exact .cons hSt' hRest'

theorem traceOwned_reowner {opEnv : OpEnv} {owner₁ owner₂ ownerFin₁ : TaskId → Nat}
    {steps : List (TaskId × Bool)} {cs₀ cs₁ : ConcState} {keys : List Nat}
    (hWf : ConcWf cs₀)
    (hEq : ∀ t : TaskId, t.id < cs₀.tasks.length → owner₂ t = owner₁ t)
    (hTr : TraceOwned opEnv owner₁ steps cs₀ cs₁ keys ownerFin₁) :
    ∃ ownerFin₂,
      (∀ t : TaskId, t.id < cs₁.tasks.length → ownerFin₂ t = ownerFin₁ t) ∧
      TraceOwned opEnv owner₂ steps cs₀ cs₁ keys ownerFin₂ := by
  have h := traceOwned_equivariant (πA := IdPerm.refl _) (πT := IdPerm.refl _) hWf
    (fun _ _ => rfl) (fun _ _ => rfl) (fun t ht => hEq t ht) hTr
  have hMapId : ∀ xs : List (TaskId × Bool), (xs.map fun (t, b) => ((IdPerm.refl TaskId).toFun t, b)) = xs := by
    intro xs; induction xs with
    | nil => rfl
    | cons p r ih => rcases p with ⟨_, _⟩; rw [List.map_cons, ih]; rfl
  rw [hMapId steps, renameConcState_refl, renameConcState_refl] at h
  exact h

/-- Number of inversions `(i < j, xs[i] > xs[j])` in a list of worker keys. -/
def inversions : List Nat → Nat
  | [] => 0
  | x :: xs => (xs.countP fun y => decide (y < x)) + inversions xs

theorem inversions_append_swap (pref suf : List Nat) {a b : Nat} (hGt : b < a) :
    inversions (pref ++ b :: a :: suf) + 1 = inversions (pref ++ a :: b :: suf) := by
  induction pref with
  | nil =>
    simp only [List.nil_append, inversions, List.countP_cons]
    have h1 : decide (b < a) = true := decide_eq_true hGt
    have h2 : decide (a < b) = false := decide_eq_false (by omega)
    rw [h1, h2]; simp only [Bool.false_eq_true, ↓reduceIte]; omega
  | cons x xs ih =>
    simp only [List.cons_append, inversions]
    have hCnt : (xs ++ b :: a :: suf).countP (fun y => decide (y < x)) =
        (xs ++ a :: b :: suf).countP (fun y => decide (y < x)) := by
      simp only [List.countP_append, List.countP_cons]; omega
    omega

theorem pairwise_le_of_inversions_zero {xs : List Nat} (h : inversions xs = 0) :
    List.Pairwise (· ≤ ·) xs := by
  induction xs with
  | nil => exact .nil
  | cons x rest ih =>
    simp only [inversions, Nat.add_eq_zero_iff] at h
    refine List.pairwise_cons.mpr ⟨fun y hy => ?_, ih h.2⟩
    by_contra hLt
    have hPos : 0 < rest.countP (fun z => decide (z < x)) :=
      List.countP_pos_iff.mpr ⟨y, hy, decide_eq_true (by omega)⟩
    omega

theorem exists_adjacent_inversion {xs : List Nat} (hPos : 0 < inversions xs) :
    ∃ pref a b suf, xs = pref ++ a :: b :: suf ∧ b < a := by
  induction xs with
  | nil => simp [inversions] at hPos
  | cons x rest ih =>
    cases rest with
    | nil => simp [inversions] at hPos
    | cons y tl =>
      by_cases hGt : y < x
      · exact ⟨[], x, y, tl, rfl, hGt⟩
      · by_cases hRest : 0 < inversions (y :: tl)
        · obtain ⟨pref, a, b, suf, hEq, hLt⟩ := ih hRest
          exact ⟨x :: pref, a, b, suf, by simp [hEq], hLt⟩
        · exfalso
          have hZ : inversions (y :: tl) = 0 := by omega
          have hPw := pairwise_le_of_inversions_zero hZ
          have hAllGe : ∀ z ∈ y :: tl, x ≤ z := fun z hz => by
            rcases List.mem_cons.mp hz with rfl | hTl
            · omega
            · have := (List.pairwise_cons.mp hPw).1 z hTl; omega
          have hCnt0 : (y :: tl).countP (fun z => decide (z < x)) = 0 :=
            List.countP_eq_zero.mpr fun z hz => by
              simp only [decide_eq_true_eq]; have := hAllGe z hz; omega
          change (y :: tl).countP (fun z => decide (z < x)) + inversions (y :: tl) > 0 at hPos
          rw [hCnt0, hZ] at hPos; omega

/-! ### Section 3: Bubble Sort of Interleaved Parallel Trace -/

/-- Adjacent-inversion disjointness oracle for any reachable non-root prefix from `csEnter`. -/
def InvSwapOracle (opEnv : OpEnv) (csEnter : ConcState) (owner₀ : TaskId → Nat) : Prop :=
  ∀ {prefSteps : List (TaskId × Bool)} {csA csB csC : ConcState}
    {prefKeys : List Nat} {ownerA : TaskId → Nat}
    {tid₁ tid₂ : TaskId} {isPar₁ isPar₂ : Bool},
    (∀ p ∈ prefSteps, p.1 ≠ ⟨0⟩) →
    tid₁ ≠ ⟨0⟩ →
    tid₂ ≠ ⟨0⟩ →
    TraceOwned opEnv owner₀ prefSteps csEnter csA prefKeys ownerA →
    NoFailStep opEnv tid₁ isPar₁ csA csB →
    NoFailStep opEnv tid₂ isPar₂ csB csC →
    ownerA tid₁ > updateOwner ownerA tid₁ csA.tasks.length csB.tasks.length tid₂ →
    ∃ fp₁ fp₂,
      StepHasFootprint opEnv tid₁ isPar₁ csA csB fp₁ ∧
      StepHasFootprint opEnv tid₂ isPar₂ csB csC fp₂ ∧
      StepDisjoint csA tid₁ tid₂ fp₁ fp₂

private theorem traceOwned_split_at_inversion {opEnv : OpEnv} {owner₀ ownerFin : TaskId → Nat}
    {steps : List (TaskId × Bool)} {csEnter csExit : ConcState} {keys pref suf : List Nat} {a b : Nat}
    (hTr : TraceOwned opEnv owner₀ steps csEnter csExit keys ownerFin)
    (hKeys : keys = pref ++ a :: b :: suf) :
    ∃ (prefSteps sufSteps : List (TaskId × Bool)) (tid₁ tid₂ : TaskId) (isPar₁ isPar₂ : Bool)
      (csA csB csC : ConcState) (ownerA : TaskId → Nat),
      steps = prefSteps ++ (tid₁, isPar₁) :: (tid₂, isPar₂) :: sufSteps ∧
      ownerA tid₁ = a ∧
      updateOwner ownerA tid₁ csA.tasks.length csB.tasks.length tid₂ = b ∧
      TraceOwned opEnv owner₀ prefSteps csEnter csA pref ownerA ∧
      NoFailStep opEnv tid₁ isPar₁ csA csB ∧
      NoFailStep opEnv tid₂ isPar₂ csB csC ∧
      TraceOwned opEnv
        (updateOwner (updateOwner ownerA tid₁ csA.tasks.length csB.tasks.length) tid₂ csB.tasks.length csC.tasks.length)
        sufSteps csC csExit suf ownerFin := by
  induction pref generalizing owner₀ steps csEnter keys with
  | nil =>
    cases hTr with
    | nil => simp at hKeys
    | cons hS1 hRest1 =>
      cases hRest1 with
      | nil => simp at hKeys
      | cons hS2 hRest2 =>
        simp only [List.nil_append, List.cons.injEq] at hKeys
        rcases hKeys with ⟨rfl, rfl, rfl⟩
        exact ⟨[], _, _, _, _, _, _, _, _, _, rfl, rfl, rfl, .nil _ _, hS1, hS2, hRest2⟩
  | cons k pk ih =>
    cases hTr with
    | nil => simp at hKeys
    | cons hS hRest =>
      simp only [List.cons_append, List.cons.injEq] at hKeys
      rcases hKeys with ⟨rfl, hRestKeys⟩
      obtain ⟨pS, sS, t1, t2, ip1, ip2, cA, cB, cC, oA, hStEq, hA, hB, hP, h1, h2, hSuf⟩ :=
        ih hRest hRestKeys
      exact ⟨_ :: pS, sS, t1, t2, ip1, ip2, cA, cB, cC, oA, by simp [hStEq], hA, hB, .cons hS hP, h1, h2, hSuf⟩

private theorem parCount_map_task (f : TaskId → TaskId) (steps : List (TaskId × Bool)) :
    parCount (steps.map fun (t, b) => (f t, b)) = parCount steps := by
  induction steps with
  | nil => rfl
  | cons p r ih =>
    rcases p with ⟨t, b⟩
    simp only [parCount, List.map_cons, List.countP_cons] at ih ⊢
    rw [ih]

/-- Result of sorting a parallel-loop trace by dynamic worker key. -/
structure BubbleSortResult (opEnv : OpEnv) (owner₀ : TaskId → Nat)
    (steps : List (TaskId × Bool)) (csEnter csExit : ConcState) : Prop where
  exists_sorted :
    ∃ (πA : IdPerm AllocId) (πT : IdPerm TaskId)
      (steps' : List (TaskId × Bool)) (keys' : List Nat) (ownerFin' : TaskId → Nat),
      TraceOwned opEnv owner₀ steps' csEnter (renameConcState πA πT csExit) keys' ownerFin' ∧
      List.Pairwise (· ≤ ·) keys' ∧
      parCount steps' = parCount steps ∧
      AllocPermFixesGe csExit.shared.heap.allocs.length πA ∧
      (∀ id : AllocId, id.id < csEnter.shared.heap.allocs.length → πA.toFun id = id) ∧
      TaskPermFixesGe csExit.tasks.length πT ∧
      (∀ t : TaskId, t.id < csEnter.tasks.length → πT.toFun t = t) ∧
      ((∀ p ∈ steps, p.1 ≠ ⟨0⟩) → ∀ p ∈ steps', p.1 ≠ ⟨0⟩)

private theorem bubble_sort_one_swap {opEnv : OpEnv} {owner₀ ownerFin : TaskId → Nat}
    {steps : List (TaskId × Bool)} {csEnter csExit : ConcState} {keys pref suf : List Nat} {a b : Nat}
    (hInv : ConcStepInv csEnter)
    (hOracle : InvSwapOracle opEnv csEnter owner₀)
    (hNo0 : ∀ p ∈ steps, p.1 ≠ ⟨0⟩)
    (hTr : TraceOwned opEnv owner₀ steps csEnter csExit keys ownerFin)
    (hKeys : keys = pref ++ a :: b :: suf) (hGt : b < a) :
    ∃ (πA : IdPerm AllocId) (πT : IdPerm TaskId)
      (steps' : List (TaskId × Bool)) (ownerFin' : TaskId → Nat),
      TraceOwned opEnv owner₀ steps' csEnter (renameConcState πA πT csExit) (pref ++ b :: a :: suf) ownerFin' ∧
      parCount steps' = parCount steps ∧
      AllocPermFixesGe csExit.shared.heap.allocs.length πA ∧
      (∀ id : AllocId, id.id < csEnter.shared.heap.allocs.length → πA.toFun id = id) ∧
      TaskPermFixesGe csExit.tasks.length πT ∧
      (∀ t : TaskId, t.id < csEnter.tasks.length → πT.toFun t = t) ∧
      (∀ p ∈ steps', p.1 ≠ ⟨0⟩) := by
  obtain ⟨pS, sS, t1, t2, ip1, ip2, cA, cB, cC, oA, hStEq, hA, hB, hPref, hS1, hS2, hSuf⟩ :=
    traceOwned_split_at_inversion hTr hKeys
  have hInvA : ConcStepInv cA := noFailTrace_preserves_stepInv hInv hPref.toTrace
  have hInvB : ConcStepInv cB := noFailStep_preserves_stepInv hInvA hS1
  have hInvC : ConcStepInv cC := noFailStep_preserves_stepInv hInvB hS2
  have hLenPref := traceOwned_lengths hInv.wf hPref
  have hLenSuf := traceOwned_lengths hInvC.wf hSuf
  have hNo0Pref : ∀ p ∈ pS, p.1 ≠ ⟨0⟩ := fun p hp => hNo0 p (hStEq ▸ List.mem_append_left _ hp)
  have hT1Ne0 : t1 ≠ ⟨0⟩ := hNo0 (t1, ip1) (hStEq ▸ List.mem_append_right _ List.mem_cons_self)
  have hT2Ne0 : t2 ≠ ⟨0⟩ := hNo0 (t2, ip2) (hStEq ▸ List.mem_append_right _ (List.mem_cons_of_mem _ List.mem_cons_self))
  obtain ⟨fp1, fp2, hK1, hK2, hDisj⟩ := hOracle hNo0Pref hT1Ne0 hT2Ne0 hPref hS1 hS2 (by omega)
  obtain ⟨⟨πA, πT, cB', cC', hS2', hS1', hRenC, hFixAC, hFixA0, hFixTC, hFixT0, hBlk⟩⟩ :=
    swap_adjacent_steps hInvA hK1 hK2 hDisj
  have hT1Lt : t1.id < cA.tasks.length := noFailStep_tid_lt hS1
  have hT2Lt : t2.id < cA.tasks.length := hDisj.tid2_old
  have hOA2 : oA t2 = b := by
    have h := hB
    simp only [updateOwner, show ¬ (cA.tasks.length ≤ t2.id ∧ t2.id < cB.tasks.length) by omega, ↓reduceIte] at h
    exact h
  have hL1 := (noFailStep_lengths hInvA.wf hS1).2.1
  have hL2 := (noFailStep_lengths hInvB.wf hS2).2.1
  have hL1' := (noFailStep_lengths hInvA.wf hS2').2.1
  have hL2' := (noFailStep_lengths (noFailStep_preserves_wf hInvA.wf hS2') hS1').2.1
  have hLenC' : cC'.tasks.length = cC.tasks.length := by rw [hRenC]; simp [renameConcState, renameTasks]
  have hOB'1 : updateOwner oA t2 cA.tasks.length cB'.tasks.length t1 = a := by
    simp only [updateOwner, show ¬ (cA.tasks.length ≤ t1.id ∧ t1.id < cB'.tasks.length) by omega, ↓reduceIte, hA]
  set oC' := updateOwner (updateOwner oA t2 cA.tasks.length cB'.tasks.length) t1 cB'.tasks.length cC'.tasks.length
  set oC := updateOwner (updateOwner oA t1 cA.tasks.length cB.tasks.length) t2 cB.tasks.length cC.tasks.length
  have hOwnEqC : ∀ t : TaskId, t.id < cC.tasks.length → oC' (πT.toFun t) = oC t := by
    intro t ht
    by_cases h0 : t.id < cA.tasks.length
    · have hPt := hFixT0 t h0
      simp only [oC', oC, updateOwner, hPt,
        show ¬ (cB'.tasks.length ≤ t.id ∧ t.id < cC'.tasks.length) by omega,
        show ¬ (cA.tasks.length ≤ t.id ∧ t.id < cB'.tasks.length) by omega,
        show ¬ (cB.tasks.length ≤ t.id ∧ t.id < cC.tasks.length) by omega,
        show ¬ (cA.tasks.length ≤ t.id ∧ t.id < cB.tasks.length) by omega, ↓reduceIte]
    · by_cases h1 : t.id < cB.tasks.length
      · have hMap := (hBlk t ht).1 ⟨by omega, h1⟩
        simp only [oC', oC, updateOwner, hMap, and_self, ↓reduceIte,
          show ¬ (cA.tasks.length ≤ t1.id ∧ t1.id < cB'.tasks.length) by omega,
          show ¬ (cB.tasks.length ≤ t.id ∧ t.id < cC.tasks.length) by omega,
          show cA.tasks.length ≤ t.id ∧ t.id < cB.tasks.length from ⟨by omega, h1⟩, hA]
      · have hMap := (hBlk t ht).2 ⟨by omega, ht⟩
        have hNotHi : ¬ (cB'.tasks.length ≤ (πT.toFun t).id ∧ (πT.toFun t).id < cC'.tasks.length) := by omega
        simp only [oC', oC, updateOwner, hNotHi, hMap, and_self, ↓reduceIte,
          show ¬ (cA.tasks.length ≤ t2.id ∧ t2.id < cB.tasks.length) by omega,
          show cB.tasks.length ≤ t.id ∧ t.id < cC.tasks.length from ⟨by omega, ht⟩, hOA2]
  obtain ⟨ownerFin', _, hSuf'⟩ := traceOwned_equivariant hInvC.wf hFixAC hFixTC hOwnEqC hSuf
  have hStepSwap : TraceOwned opEnv oA ((t2, ip2) :: (t1, ip1) :: sS.map fun (t, fl) => (πT.toFun t, fl))
      cA (renameConcState πA πT csExit) (b :: a :: suf) ownerFin' := by
    rw [← hOA2]
    refine .cons hS2' ?_
    rw [← hOB'1]
    refine .cons hS1' ?_
    have hOC'Eq : updateOwner (updateOwner oA t2 cA.tasks.length cB'.tasks.length) t1 cB'.tasks.length
        (renameConcState πA πT cC).tasks.length = oC' := by
      simp [oC', hRenC]
    rw [hRenC, hOC'Eq]; exact hSuf'
  refine ⟨πA, πT, pS ++ (t2, ip2) :: (t1, ip1) :: sS.map fun (t, fl) => (πT.toFun t, fl), ownerFin',
    hPref.append hStepSwap, ?_,
    allocPermFixesGe_mono hFixAC hLenSuf.1,
    fun id hLt => hFixA0 id (Nat.lt_of_lt_of_le hLt hLenPref.1),
    taskPermFixesGe_mono hFixTC hLenSuf.2,
    fun t hLt => hFixT0 t (Nat.lt_of_lt_of_le hLt hLenPref.2), ?_⟩
  · subst hStEq
    rw [parCount_append, parCount_append]
    simp only [parCount, List.countP_cons]
    have hM := parCount_map_task πT.toFun sS
    simp only [parCount] at hM; omega
  · intro p hp
    subst hStEq
    rcases List.mem_append.mp hp with hpP | hpS
    · exact hNo0 p (List.mem_append_left _ hpP)
    · rcases List.mem_cons.mp hpS with rfl | hpS1
      · exact hNo0 _ (List.mem_append_right _ (List.mem_cons_of_mem _ List.mem_cons_self))
      · rcases List.mem_cons.mp hpS1 with rfl | hpS2
        · exact hNo0 _ (List.mem_append_right _ List.mem_cons_self)
        · obtain ⟨⟨t, fl⟩, htMem, rfl⟩ := List.mem_map.mp hpS2
          have hTNe0 : t ≠ ⟨0⟩ := hNo0 (t, fl) (List.mem_append_right _ (List.mem_cons_of_mem _ (List.mem_cons_of_mem _ htMem)))
          intro hEq0
          have h0Lt : (TaskId.mk 0).id < cA.tasks.length := by
            have := hT1Lt; dsimp only; omega
          exact hTNe0 (πT.inj (hEq0.trans (hFixT0 ⟨0⟩ h0Lt).symm))

/-- Bubble-sort any non-root `NoFailTrace` from `csEnter` into ascending dynamic worker-key order. -/
theorem bubble_sort_mid_trace {opEnv : OpEnv} {owner₀ : TaskId → Nat}
    {steps : List (TaskId × Bool)} {csEnter csExit : ConcState}
    (hInv : ConcStepInv csEnter)
    (hOracle : InvSwapOracle opEnv csEnter owner₀)
    (hNo0 : ∀ p ∈ steps, p.1 ≠ ⟨0⟩)
    (hTr : NoFailTrace opEnv steps csEnter csExit) :
    BubbleSortResult opEnv owner₀ steps csEnter csExit := by
  obtain ⟨keys, ownerFin, hOwned⟩ := TraceOwned.ofTrace owner₀ hTr
  suffices ∀ (n : Nat) (steps : List (TaskId × Bool)) (csExit : ConcState)
      (keys : List Nat) (ownerFin : TaskId → Nat),
      inversions keys = n →
      (∀ p ∈ steps, p.1 ≠ ⟨0⟩) →
      TraceOwned opEnv owner₀ steps csEnter csExit keys ownerFin →
      BubbleSortResult opEnv owner₀ steps csEnter csExit from
    this (inversions keys) steps csExit keys ownerFin rfl hNo0 hOwned
  intro n; induction n using Nat.strong_induction_on with
  | ind n ih =>
    intro steps csExit keys ownerFin hInvN hNo0Cur hOwned
    by_cases hZero : n = 0
    · subst hZero
      exact ⟨⟨IdPerm.refl _, IdPerm.refl _, steps, keys, ownerFin,
        by simpa using hOwned, pairwise_le_of_inversions_zero hInvN, rfl,
        fun _ _ => rfl, fun _ _ => rfl, fun _ _ => rfl, fun _ _ => rfl, fun h => h⟩⟩
    · obtain ⟨pref, a, b, suf, hKeys, hGt⟩ := exists_adjacent_inversion (by rw [hInvN]; omega)
      obtain ⟨πA₁, πT₁, steps₁, ownerFin₁, hOwned₁, hPar₁, hFixA₁, hFixA0₁, hFixT₁, hFixT0₁, hNo0₁⟩ :=
        bubble_sort_one_swap hInv hOracle hNo0Cur hOwned hKeys hGt
      have hInvDrop : inversions (pref ++ b :: a :: suf) < n := by
        have hEq := inversions_append_swap pref suf hGt; rw [← hKeys, hInvN] at hEq; omega
      obtain ⟨⟨πA₂, πT₂, steps₂, keys₂, ownerFin₂, hOwned₂, hPw₂, hPar₂, hFixA₂, hFixA0₂, hFixT₂, hFixT0₂, hNo0₂⟩⟩ :=
        ih _ hInvDrop steps₁ (renameConcState πA₁ πT₁ csExit) (pref ++ b :: a :: suf) ownerFin₁ rfl hNo0₁ hOwned₁
      have hLenA : (renameConcState πA₁ πT₁ csExit).shared.heap.allocs.length = csExit.shared.heap.allocs.length := by
        simp [renameConcState, renameState]
      have hLenT : (renameConcState πA₁ πT₁ csExit).tasks.length = csExit.tasks.length := by
        simp [renameConcState, renameTasks]
      rw [hLenA] at hFixA₂; rw [hLenT] at hFixT₂
      rw [renameConcState_comp hFixA₂ hFixT₂] at hOwned₂
      exact ⟨⟨πA₂.comp πA₁, πT₂.comp πT₁, steps₂, keys₂, ownerFin₂, hOwned₂, hPw₂,
        hPar₂.trans hPar₁,
        allocPermFixesGe_comp hFixA₁ hFixA₂,
        fun id hLt => by simp only [IdPerm.comp, hFixA0₁ id hLt, hFixA0₂ id hLt],
        taskPermFixesGe_comp hFixT₁ hFixT₂,
        fun t hLt => by simp only [IdPerm.comp, hFixT0₁ t hLt, hFixT0₂ t hLt],
        fun _ => hNo0₂ hNo0₁⟩⟩

/-! ### Section 4: Spawn-Tree Invariant (`WorkerSpawnInv`) & All-Descendants-Done -/

/-- Tracks that all dynamically spawned tasks (`≥ T₀`) have parent `< child`, inherit worker
    ownership, and remain awaited by some active task `≥ 1` until reaching `.done 0`. -/
structure WorkerSpawnInv (T₀ : Nat) (owner : TaskId → Nat) (cs : ConcState) : Prop where
  t0_le : T₀ ≤ cs.tasks.length
  parent_lt_child : ∀ p ts ch env, 1 ≤ p → cs.tasks[p]? = some ts → .joinLoop ch env ∈ ts.kontOf →
    ∀ c ∈ ch, p < c.id ∧ T₀ ≤ c.id ∧ owner c = owner ⟨p⟩
  nonDone_waited : ∀ j, T₀ ≤ j → j < cs.tasks.length → cs.tasks[j]? ≠ some (.done 0) →
    ∃ p ts ch env, 1 ≤ p ∧ cs.tasks[p]? = some ts ∧ .joinLoop ch env ∈ ts.kontOf ∧ TaskId.mk j ∈ ch

theorem allDone_firstFailureCode_done_zero {cs : ConcState} {ch : List TaskId}
    (hAll : cs.allDone ch = true) (hFc : cs.firstFailureCode ch = 0) :
    ∀ c ∈ ch, cs.tasks[c.id]? = some (.done 0) := by
  intro c hc
  unfold ConcState.allDone at hAll
  have hDoneC : cs.isTaskDone c = true := List.all_eq_true.mp hAll c hc
  unfold ConcState.isTaskDone at hDoneC
  cases hAt : cs.tasks[c.id]? with
  | none => rw [hAt] at hDoneC; cases hDoneC
  | some ts =>
    rw [hAt] at hDoneC
    cases ts with
    | running _ _ _ | returnOk _ | unwindFail _ _ => cases hDoneC
    | done code =>
      suffices code = 0 by subst this; rfl
      by_contra hNe
      have hFold : ∀ (xs : List TaskId) (acc : Int),
          (acc ≠ 0 ∨ c ∈ xs) →
          xs.foldl (fun a t => if a != 0 then a else match cs.taskReturnCode? t with | some r => r | none => 0) acc ≠ 0 := by
        intro xs; induction xs with
        | nil => intro acc h; rcases h with hA | hM; exact hA; cases hM
        | cons x rest ih =>
          intro acc h; simp only [List.foldl_cons]
          by_cases hA : acc ≠ 0
          · have hBne : (acc != 0) = true := bne_iff_ne.mpr hA
            simp only [hBne, ↓reduceIte]; exact ih acc (Or.inl hA)
          · have hA0 : acc = 0 := Classical.not_not.mp hA
            subst hA0; simp only [bne_self_eq_false, Bool.false_eq_true, ↓reduceIte]
            rcases h with hAbs | hMem
            · exact False.elim (hAbs rfl)
            · rcases List.mem_cons.mp hMem with rfl | hInRest
              · simp only [ConcState.taskReturnCode?, hAt]; exact ih code (Or.inl hNe)
              · exact ih _ (Or.inr hInRest)
      exact hFold ch 0 (Or.inr hc) hFc

private theorem noFailStep_done_zero_stable {opEnv : OpEnv} {tid : TaskId} {isPar : Bool}
    {cs cs' : ConcState} (hStep : NoFailStep opEnv tid isPar cs cs')
    {j : Nat} (hD : cs.tasks[j]? = some (.done 0)) : cs'.tasks[j]? = some (.done 0) := by
  have hLt : j < cs.tasks.length := (List.getElem?_eq_some_iff.mp hD).1
  have hNe : j ≠ tid.id := by
    intro hEq; subst hEq
    exact noFailStep_tid_not_done hStep 0 hD
  exact (noFailStep_other_task hStep hNe hLt).trans hD

theorem noFailStep_preserves_workerSpawnInv {opEnv : OpEnv} {T₀ : Nat} {owner : TaskId → Nat}
    {tid : TaskId} {isPar : Bool} {cs cs' : ConcState}
    (hInv : ConcStepInv cs) (hSp : WorkerSpawnInv T₀ owner cs)
    (hStep : NoFailStep opEnv tid isPar cs cs') (hNe0 : tid ≠ ⟨0⟩) :
    WorkerSpawnInv T₀ (updateOwner owner tid cs.tasks.length cs'.tasks.length) cs' := by
  have hLen := (noFailStep_lengths hInv.wf hStep).2.1
  have hTidLt : tid.id < cs.tasks.length := noFailStep_tid_lt hStep
  have hTidPos : 1 ≤ tid.id := by
    have : tid.id ≠ 0 := fun h => hNe0 (by cases tid; simp_all)
    omega
  have hOwnOld : ∀ c : TaskId, c.id < cs.tasks.length →
      updateOwner owner tid cs.tasks.length cs'.tasks.length c = owner c := fun c hc => by
    simp only [updateOwner, show ¬ (cs.tasks.length ≤ c.id ∧ c.id < cs'.tasks.length) by omega, ↓reduceIte]
  have hParentOld : ∀ p ts ch env, 1 ≤ p → cs.tasks[p]? = some ts → .joinLoop ch env ∈ ts.kontOf →
      ∀ c ∈ ch, p < c.id ∧ T₀ ≤ c.id ∧
        updateOwner owner tid cs.tasks.length cs'.tasks.length c =
        updateOwner owner tid cs.tasks.length cs'.tasks.length ⟨p⟩ := by
    intro p ts ch env hp hAt hMem c hc
    have hP := hSp.parent_lt_child p ts ch env hp hAt hMem c hc
    have hTB := hInv.tasks_bound ts (List.mem_of_getElem? hAt)
    have hCLt : c.id < cs.tasks.length := by
      cases ts with
      | running _ _ k => exact (hTB.2 (.joinLoop ch env) hMem).1 c hc
      | returnOk k | unwindFail _ k => exact (hTB (.joinLoop ch env) hMem).1 c hc
      | done _ => cases hMem
    have hPLt : p < cs.tasks.length := (List.getElem?_eq_some_iff.mp hAt).1
    rw [hOwnOld c hCLt, hOwnOld ⟨p⟩ hPLt]; exact hP
  have hSameLen : cs'.tasks.length = cs.tasks.length →
      (∀ ts ch env, cs'.tasks[tid.id]? = some ts → .joinLoop ch env ∈ ts.kontOf →
        ∃ ts0, cs.tasks[tid.id]? = some ts0 ∧ .joinLoop ch env ∈ ts0.kontOf) →
      (∀ ts0 ch env, cs.tasks[tid.id]? = some ts0 → .joinLoop ch env ∈ ts0.kontOf →
        (∃ ts1, cs'.tasks[tid.id]? = some ts1 ∧ .joinLoop ch env ∈ ts1.kontOf) ∨
        (∀ c ∈ ch, cs.tasks[c.id]? = some (.done 0))) →
      WorkerSpawnInv T₀ (updateOwner owner tid cs.tasks.length cs'.tasks.length) cs' := by
    intro hEqL hSub hKeep
    refine ⟨by have := hSp.t0_le; omega, fun p ts ch env hp hAt hMem c hc => ?_, fun j hGe hLt hNd => ?_⟩
    · by_cases hEq : p = tid.id
      · subst hEq
        obtain ⟨ts0, hAt0, hMem0⟩ := hSub ts ch env hAt hMem
        exact hParentOld _ ts0 ch env hp hAt0 hMem0 c hc
      · have hPLt' : p < cs.tasks.length := by have := (List.getElem?_eq_some_iff.mp hAt).1; omega
        have hAt0 : cs.tasks[p]? = some ts := by rw [← noFailStep_other_task hStep hEq hPLt']; exact hAt
        exact hParentOld p ts ch env hp hAt0 hMem c hc
    · have hLt0 : j < cs.tasks.length := by omega
      have hNd0 : cs.tasks[j]? ≠ some (.done 0) := fun hD => hNd (noFailStep_done_zero_stable hStep hD)
      obtain ⟨p, ts0, ch, env, hp, hAt0, hMem0, hjCh⟩ := hSp.nonDone_waited j hGe hLt0 hNd0
      by_cases hEq : p = tid.id
      · subst hEq
        rcases hKeep ts0 ch env hAt0 hMem0 with ⟨ts1, hAt1, hMem1⟩ | hAll0
        · exact ⟨tid.id, ts1, ch, env, hp, hAt1, hMem1, hjCh⟩
        · exact False.elim (hNd0 (hAll0 ⟨j⟩ hjCh))
      · have hPLt0 : p < cs.tasks.length := (List.getElem?_eq_some_iff.mp hAt0).1
        refine ⟨p, ts0, ch, env, hp, ?_, hMem0, hjCh⟩
        rw [noFailStep_other_task hStep hEq hPLt0]; exact hAt0
  cases hStep with
  | @step_loop_parallel _ _ env k sym _ _ _ body _ _ _ iters _ _ sh₃ hAt _ _ _ _ _ _ =>
    refine ⟨by have := hSp.t0_le; omega, fun p ts ch sv hp hAt' hMem c hc => ?_, fun j hGe hLt hNd => ?_⟩
    · by_cases hEq : p = tid.id
      · subst hEq
        simp only [spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask] at hAt'
        rw [List.getElem?_set_self (by simp; omega)] at hAt'
        simp only [Option.some.injEq] at hAt'
        subst hAt'; simp only [TaskStatus.kontOf, List.mem_cons] at hMem
        rcases hMem with hNew | hOld
        · cases hNew
          obtain ⟨idx, hIdx, rfl⟩ := List.mem_map.mp hc
          rw [List.mem_range, List.length_map] at hIdx
          have hCLen : (spawnParallelLoop cs sh₃ tid env k sym body iters).tasks.length =
              cs.tasks.length + iters.length := by simp [spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask]
          refine ⟨by dsimp only; omega, by dsimp only; have := hSp.t0_le; omega, ?_⟩
          rw [hOwnOld ⟨tid.id⟩ hTidLt]
          simp only [updateOwner, hCLen, show cs.tasks.length ≤ cs.tasks.length + idx ∧ cs.tasks.length + idx < cs.tasks.length + iters.length by omega,
            and_self, ↓reduceIte]
        · exact hParentOld _ _ ch sv hp hAt hOld c hc
      · by_cases hOld : p < cs.tasks.length
        · have hAt0 : cs.tasks[p]? = some ts := by
            rw [← spawnParallelLoop_getElem?_old cs sh₃ hEq hOld env k sym body iters]; exact hAt'
          exact hParentOld p ts ch sv hp hAt0 hMem c hc
        · simp only [spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask] at hAt'
          rw [List.getElem?_set_ne (Ne.symm hEq), List.getElem?_append_right (by omega), List.getElem?_map] at hAt'
          cases hr : iters[p - cs.tasks.length]? with
          | none => rw [hr] at hAt'; cases hAt'
          | some _ => rw [hr] at hAt'; cases hAt'; cases hMem
    · by_cases hOld : j < cs.tasks.length
      · have hNd0 : cs.tasks[j]? ≠ some (.done 0) := fun hD =>
          hNd (by
            have hNeJ : j ≠ tid.id := fun h => by subst h; rw [hAt] at hD; cases hD
            rw [spawnParallelLoop_getElem?_old cs sh₃ hNeJ hOld]; exact hD)
        obtain ⟨p, ts0, ch, sv, hp, hAt0, hMem0, hjCh⟩ := hSp.nonDone_waited j hGe hOld hNd0
        by_cases hEq : p = tid.id
        · subst hEq
          rw [hAt, Option.some.injEq] at hAt0; subst hAt0
          refine ⟨tid.id, .returnOk (.joinLoop ((List.range iters.length).map fun idx => ⟨cs.tasks.length + idx⟩) env :: k),
            ch, sv, hp, ?_, List.mem_cons_of_mem _ hMem0, hjCh⟩
          simp only [spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask, List.length_map]
          exact List.getElem?_set_self (by simp; omega)
        · have hPLt : p < cs.tasks.length := (List.getElem?_eq_some_iff.mp hAt0).1
          refine ⟨p, ts0, ch, sv, hp, ?_, hMem0, hjCh⟩
          rw [spawnParallelLoop_getElem?_old cs sh₃ hEq hPLt]; exact hAt0
      · refine ⟨tid.id, .returnOk (.joinLoop ((List.range iters.length).map fun idx => ⟨cs.tasks.length + idx⟩) env :: k),
          (List.range iters.length).map fun idx => ⟨cs.tasks.length + idx⟩, env, hTidPos, ?_, ?_, ?_⟩
        · simp only [spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask, List.length_map]
          exact List.getElem?_set_self (by simp; omega)
        · exact List.mem_cons_self
        · simp only [spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask, List.length_set, List.length_append, List.length_map] at hLt
          refine List.mem_map.mpr ⟨j - cs.tasks.length, ?_, by congr 1; omega⟩
          rw [List.mem_range]; omega
  | ret_joinLoop hAt hAll hFc =>
    refine hSameLen (by simp [ConcState.setTask]) (fun ts ch sv hAt' hMem => ?_) (fun ts0 ch sv hAt0 hMem0 => ?_)
    · simp only [ConcState.setTask, List.getElem?_set_self hTidLt, Option.some.injEq] at hAt'
      subst hAt'; exact ⟨_, hAt, List.mem_cons_of_mem _ hMem⟩
    · rw [hAt, Option.some.injEq] at hAt0; subst hAt0
      rcases List.mem_cons.mp hMem0 with hEq | hTail
      · cases hEq; exact Or.inr (allDone_firstFailureCode_done_zero hAll hFc)
      · exact Or.inl ⟨_, List.getElem?_set_self hTidLt, hTail⟩
  | ret_done hAt =>
    refine hSameLen (by simp [ConcState.setTask])
      (fun ts ch sv hAt' hMem => by simp [ConcState.setTask, List.getElem?_set_self hTidLt] at hAt'; subst hAt'; cases hMem)
      (fun ts0 ch sv hAt0 hMem0 => by rw [hAt, Option.some.injEq] at hAt0; subst hAt0; cases hMem0)
  -- Same-continuation transitions:
  | step_nop hAt | step_call_ok hAt _ _ _ _ _ | step_copy hAt _ _ _ _ | step_check_pass hAt _ _ =>
    refine hSameLen (by simp [ConcState.setTask])
      (fun ts ch sv hAt' hMem => by simp [ConcState.setTask, List.getElem?_set_self hTidLt] at hAt'; subst hAt'; exact ⟨_, hAt, hMem⟩)
      (fun ts0 ch sv hAt0 hMem0 => by
        rw [hAt, Option.some.injEq] at hAt0; subst hAt0
        exact Or.inl ⟨_, List.getElem?_set_self hTidLt, hMem0⟩)
  -- Pop-non-join-frame transitions:
  | ret_seq_nil hAt | ret_restoreEnv hAt | ret_freeOnExit hAt | ret_loopNext_nil hAt =>
    refine hSameLen (by simp [ConcState.freeOnShared, ConcState.setTask])
      (fun ts ch sv hAt' hMem => by simp [ConcState.freeOnShared, ConcState.setTask, List.getElem?_set_self hTidLt] at hAt'; subst hAt'; exact ⟨_, hAt, List.mem_cons_of_mem _ hMem⟩)
      (fun ts0 ch sv hAt0 hMem0 => by
        rw [hAt, Option.some.injEq] at hAt0; subst hAt0
        rcases List.mem_cons.mp hMem0 with h1 | h2
        · cases h1
        · exact Or.inl ⟨_, List.getElem?_set_self hTidLt, h2⟩)
  -- Replace-head non-join frame transitions:
  | ret_seq_cons hAt | ret_loopNext_cons hAt =>
    refine hSameLen (by simp [ConcState.setTask])
      (fun ts ch sv hAt' hMem => by
        simp [ConcState.setTask, List.getElem?_set_self hTidLt] at hAt'; subst hAt'
        simp only [TaskStatus.kontOf] at hMem
        rcases List.mem_cons.mp hMem with h1 | h2
        · cases h1
        · exact ⟨_, hAt, List.mem_cons_of_mem _ h2⟩)
      (fun ts0 ch sv hAt0 hMem0 => by
        rw [hAt, Option.some.injEq] at hAt0; subst hAt0
        rcases List.mem_cons.mp hMem0 with h1 | h2
        · cases h1
        · exact Or.inl ⟨_, List.getElem?_set_self hTidLt, List.mem_cons_of_mem _ h2⟩)
  -- Push-non-join-frame transitions:
  | step_block hAt | step_let hAt _ | step_loop_serial hAt _ _ _ _ | step_allocate_ok hAt _ _ _ _ _
  | step_makeBuffer_ok hAt _ _ _ _ _ | step_cloneBuffer hAt _ | step_cropBuffer hAt _ _
  | step_cropDim hAt _ _ | step_sliceBuffer hAt _ _ | step_sliceDim hAt _ _ | step_transpose hAt _ =>
    refine hSameLen (by simp [ConcState.setTask])
      (fun ts ch sv hAt' hMem => by
        simp [ConcState.setTask, List.getElem?_set_self hTidLt] at hAt'; subst hAt'
        simp only [TaskStatus.kontOf] at hMem
        rcases List.mem_cons.mp hMem with h1 | h2
        · cases h1
        · exact ⟨_, hAt, h2⟩)
      (fun ts0 ch sv hAt0 hMem0 => by
        rw [hAt, Option.some.injEq] at hAt0; subst hAt0
        exact Or.inl ⟨_, List.getElem?_set_self hTidLt, List.mem_cons_of_mem _ hMem0⟩)

theorem traceOwned_preserves_workerSpawnInv {opEnv : OpEnv} {T₀ : Nat} {owner ownerFin : TaskId → Nat}
    {steps : List (TaskId × Bool)} {cs₀ cs₁ : ConcState} {keys : List Nat}
    (hInv : ConcStepInv cs₀) (hSp : WorkerSpawnInv T₀ owner cs₀)
    (hNo0 : ∀ p ∈ steps, p.1 ≠ ⟨0⟩)
    (hTr : TraceOwned opEnv owner steps cs₀ cs₁ keys ownerFin) :
    WorkerSpawnInv T₀ ownerFin cs₁ := by
  induction hTr with
  | nil _ _ => exact hSp
  | cons hSt _ ih =>
    exact ih (noFailStep_preserves_stepInv hInv hSt)
      (noFailStep_preserves_workerSpawnInv hInv hSp hSt (hNo0 _ List.mem_cons_self))
      (fun p hp => hNo0 p (List.mem_cons_of_mem _ hp))

/-- If worker `w`'s root task `1 + w` is `.done 0`, then EVERY descendant task `j ≥ 1 + m`
    owned by worker `w` is also `.done 0`. -/
theorem workerSpawnInv_all_descendants_done {m w : Nat} {owner : TaskId → Nat} {cs : ConcState}
    (hSp : WorkerSpawnInv (1 + m) owner cs)
    (hRootOwn : ∀ u, u < m → owner ⟨1 + u⟩ = u)
    (hRootDone : cs.tasks[1 + w]? = some (.done 0)) :
    ∀ j, 1 + m ≤ j → j < cs.tasks.length → owner ⟨j⟩ = w → cs.tasks[j]? = some (.done 0) := by
  intro j
  induction j using Nat.strong_induction_on with
  | ind j ih =>
    intro hGe hLt hOwn
    by_contra hNd
    obtain ⟨p, ts, ch, env, hpPos, hAtP, hMemP, hjCh⟩ := hSp.nonDone_waited j hGe hLt hNd
    have hP := hSp.parent_lt_child p ts ch env hpPos hAtP hMemP ⟨j⟩ hjCh
    have hPLt : p < cs.tasks.length := (List.getElem?_eq_some_iff.mp hAtP).1
    have hOwnP : owner ⟨p⟩ = w := hP.2.2.symm.trans hOwn
    by_cases hPRoot : p < 1 + m
    · have hU : p - 1 < m := by omega
      have hEqU : owner ⟨1 + (p - 1)⟩ = p - 1 := hRootOwn (p - 1) hU
      have hPEq : 1 + (p - 1) = p := by omega
      rw [hPEq, hOwnP] at hEqU
      have hP1W : p = 1 + w := by omega
      subst hP1W; rw [hRootDone, Option.some.injEq] at hAtP; subst hAtP; cases hMemP
    · have hPDone := ih p hP.1 (by omega) hPLt hOwnP
      rw [hPDone, Option.some.injEq] at hAtP; subst hAtP; cases hMemP

/-! ### Section 5: Serializing a Sorted Parallel-Loop Trace via `noFailTrace_embed` -/

private theorem traceOwned_split_eq {opEnv : OpEnv} {owner₀ ownerFin : TaskId → Nat}
    {steps : List (TaskId × Bool)} {cs₀ cs₂ : ConcState} {keys : List Nat} (w : Nat)
    (hPw : List.Pairwise (· ≤ ·) keys) (hGe : ∀ k ∈ keys, w ≤ k)
    (hTr : TraceOwned opEnv owner₀ steps cs₀ cs₂ keys ownerFin) :
    ∃ (stepsW stepsR : List (TaskId × Bool)) (cs₁ : ConcState)
      (keysW keysR : List Nat) (owner₁ : TaskId → Nat),
      steps = stepsW ++ stepsR ∧
      keys = keysW ++ keysR ∧
      (∀ k ∈ keysW, k = w) ∧
      List.Pairwise (· ≤ ·) keysR ∧
      (∀ k ∈ keysR, w + 1 ≤ k) ∧
      TraceOwned opEnv owner₀ stepsW cs₀ cs₁ keysW owner₁ ∧
      TraceOwned opEnv owner₁ stepsR cs₁ cs₂ keysR ownerFin := by
  induction hTr with
  | nil owner cs =>
    exact ⟨[], [], cs, [], [], owner, rfl, rfl, (fun _ h => by cases h), .nil, (fun _ h => by cases h), .nil _ _, .nil _ _⟩
  | @cons owner _ tid isPar rest csA csB csC keysT hSt hRest ih =>
    have hHdGe : w ≤ owner tid := hGe _ List.mem_cons_self
    have hPwCons := List.pairwise_cons.mp hPw
    by_cases hEqW : owner tid = w
    · obtain ⟨sW, sR, cs₁, kW, kR, o1, hSEq, hKEq, hAllW, hPwR, hGeR, hTrW, hTrR⟩ :=
        ih hPwCons.2 (fun k hk => hGe k (List.mem_cons_of_mem _ hk))
      exact ⟨(tid, isPar) :: sW, sR, cs₁, owner tid :: kW, kR, o1, by simp [hSEq], by simp [hKEq],
        fun k hk => (List.mem_cons.mp hk).elim (fun e => e ▸ hEqW) (hAllW k),
        hPwR, hGeR, .cons hSt hTrW, hTrR⟩
    · refine ⟨[], (tid, isPar) :: rest, csA, [], owner tid :: keysT, owner, rfl, rfl,
        (fun _ h => by cases h), hPw, fun k hk => ?_, .nil _ _, .cons hSt hRest⟩
      rcases List.mem_cons.mp hk with rfl | hInT
      · omega
      · have := hPwCons.1 k hInT; omega

private theorem traceOwned_spawned_lt_and_dom {opEnv : OpEnv} {m w T₁ : Nat}
    {owner ownerFin : TaskId → Nat} {steps : List (TaskId × Bool)} {cs₀ cs₁ : ConcState} {keys : List Nat}
    (hWf : ConcWf cs₀) (hT1 : cs₀.tasks.length = T₁) (hMLen : 1 + m ≤ T₁)
    (hNo0 : ∀ p ∈ steps, p.1 ≠ ⟨0⟩)
    (hAllW : ∀ k ∈ keys, k = w)
    (hRootOwn : ∀ u, u < m → owner ⟨1 + u⟩ = u)
    (hOldLt : ∀ j, 1 + m ≤ j → j < T₁ → owner ⟨j⟩ < w)
    (hTr : TraceOwned opEnv owner steps cs₀ cs₁ keys ownerFin) :
    (∀ p ∈ steps, p.1 = ⟨1 + w⟩ ∨ T₁ ≤ p.1.id) ∧
    (∀ j, T₁ ≤ j → j < cs₁.tasks.length → ownerFin ⟨j⟩ = w) ∧
    (∀ j, 1 + m ≤ j → j < cs₁.tasks.length → ownerFin ⟨j⟩ < w + 1) := by
  suffices ∀ {curOwner curFin : TaskId → Nat} {s : List (TaskId × Bool)} {cA cB : ConcState} {ks : List Nat},
      ConcWf cA → T₁ ≤ cA.tasks.length →
      (∀ p ∈ s, p.1 ≠ ⟨0⟩) → (∀ k ∈ ks, k = w) →
      (∀ u, u < m → curOwner ⟨1 + u⟩ = u) →
      (∀ j, 1 + m ≤ j → j < T₁ → curOwner ⟨j⟩ < w) →
      (∀ j, T₁ ≤ j → j < cA.tasks.length → curOwner ⟨j⟩ = w) →
      TraceOwned opEnv curOwner s cA cB ks curFin →
      (∀ p ∈ s, p.1 = ⟨1 + w⟩ ∨ T₁ ≤ p.1.id) ∧
      (∀ j, T₁ ≤ j → j < cB.tasks.length → curFin ⟨j⟩ = w) ∧
      (∀ j, 1 + m ≤ j → j < cB.tasks.length → curFin ⟨j⟩ < w + 1) by
    exact this hWf (by omega) hNo0 hAllW hRootOwn hOldLt (fun _ h1 h2 => by omega) hTr
  intro curOwner curFin s cA cB ks hWfA hT1A hN0 hKW hRO hOL hNew hT
  induction hT with
  | nil o c =>
    refine ⟨(fun _ h => by cases h), hNew, fun j h1 h2 => ?_⟩
    by_cases hLt : j < T₁
    · have := hOL j h1 hLt; omega
    · have := hNew j (by omega) h2; omega
  | @cons o oF tid isPar rest cA cB cC ksR hSt hR ih =>
    have hKW0 : o tid = w := hKW _ List.mem_cons_self
    have hN00 : tid ≠ ⟨0⟩ := hN0 _ List.mem_cons_self
    have hLen := (noFailStep_lengths hWfA hSt).2.1
    have hTidDom : tid = ⟨1 + w⟩ ∨ T₁ ≤ tid.id := by
      by_cases hGe : T₁ ≤ tid.id
      · exact Or.inr hGe
      · left
        by_cases hM : tid.id < 1 + m
        · have hPos : 1 ≤ tid.id := by
            have : tid.id ≠ 0 := fun h => hN00 (by cases tid; simp_all)
            omega
          have hEq := hRO (tid.id - 1) (by omega)
          have hIdEq : TaskId.mk (1 + (tid.id - 1)) = tid := by
            cases tid with | mk tidN => dsimp only at hPos ⊢; congr 1; omega
          rw [hIdEq, hKW0] at hEq
          cases tid with | mk tidN => dsimp only at hEq hPos; congr 1; omega
        · have := hOL tid.id (by omega) (by omega)
          have hEq : TaskId.mk tid.id = tid := by cases tid; rfl
          rw [hEq, hKW0] at this; omega
    have hRO' : ∀ u, u < m → updateOwner o tid cA.tasks.length cB.tasks.length ⟨1 + u⟩ = u := fun u hu => by
      simp only [updateOwner, show ¬ (cA.tasks.length ≤ 1 + u ∧ 1 + u < cB.tasks.length) by omega, ↓reduceIte]; exact hRO u hu
    have hOL' : ∀ j, 1 + m ≤ j → j < T₁ → updateOwner o tid cA.tasks.length cB.tasks.length ⟨j⟩ < w := fun j h1 h2 => by
      simp only [updateOwner, show ¬ (cA.tasks.length ≤ j ∧ j < cB.tasks.length) by omega, ↓reduceIte]; exact hOL j h1 h2
    have hNew' : ∀ j, T₁ ≤ j → j < cB.tasks.length → updateOwner o tid cA.tasks.length cB.tasks.length ⟨j⟩ = w := fun j h1 h2 => by
      unfold updateOwner
      by_cases hOld : j < cA.tasks.length
      · simp only [show ¬ (cA.tasks.length ≤ j ∧ j < cB.tasks.length) by omega, ↓reduceIte]; exact hNew j h1 hOld
      · simp only [show cA.tasks.length ≤ j ∧ j < cB.tasks.length from ⟨by omega, h2⟩, and_self, ↓reduceIte, hKW0]
    obtain ⟨hDomR, hNewR, hLtR⟩ := ih (noFailStep_preserves_wf hWfA hSt) (Nat.le_trans hT1A hLen)
      (fun p hp => hN0 p (List.mem_cons_of_mem _ hp))
      (fun k hk => hKW k (List.mem_cons_of_mem _ hk)) hRO' hOL' hNew'
    exact ⟨fun p hp => (List.mem_cons.mp hp).elim (fun e => e ▸ hTidDom) (hDomR p), hNewR, hLtR⟩

private theorem traceOwned_task_unchanged_of_owner_ne {opEnv : OpEnv} {owner ownerFin : TaskId → Nat}
    {steps : List (TaskId × Bool)} {cs₀ cs₁ : ConcState} {keys : List Nat} {j : Nat}
    (hWf : ConcWf cs₀) (hLt : j < cs₀.tasks.length)
    (hNe : ∀ k ∈ keys, k ≠ owner ⟨j⟩)
    (hTr : TraceOwned opEnv owner steps cs₀ cs₁ keys ownerFin) :
    cs₁.tasks[j]? = cs₀.tasks[j]? := by
  induction hTr with
  | nil _ _ => rfl
  | @cons o _ tid _ _ cA cB _ _ hSt _ ih =>
    have hTidNe : j ≠ tid.id := fun hEq => by
      have : TaskId.mk j = tid := by cases tid; simp_all
      exact hNe _ List.mem_cons_self (congrArg o this.symm)
    have hLen := (noFailStep_lengths hWf hSt).2.1
    have hOwnJ : updateOwner o tid cA.tasks.length cB.tasks.length ⟨j⟩ = o ⟨j⟩ := by
      simp only [updateOwner, show ¬ (cA.tasks.length ≤ j ∧ j < cB.tasks.length) by omega, ↓reduceIte]
    rw [ih (noFailStep_preserves_wf hWf hSt) (Nat.lt_of_lt_of_le hLt hLen)
      (fun k hk => by rw [hOwnJ]; exact hNe k (List.mem_cons_of_mem _ hk))]
    exact noFailStep_other_task hSt hTidNe hLt

/-- Result of serializing a single parallel loop (`step_loop_parallel` + `τ_mid` + `ret_joinLoop`). -/
structure SerializedLoopResult (opEnv : OpEnv) (csBefore csExit : ConcState)
    (k : List KontFrame) (midSteps : List (TaskId × Bool)) : Prop where
  exists_serial :
    ∃ (πA : IdPerm AllocId) (πT : IdPerm TaskId)
      (serSteps : List (TaskId × Bool)) (csSerEnd : ConcState),
      NoFailTrace opEnv serSteps csBefore csSerEnd ∧
      parCount serSteps = parCount midSteps ∧
      csSerEnd.shared = renameState πA csExit.shared ∧
      0 < csSerEnd.tasks.length ∧
      csSerEnd.tasks[0]? = some (.returnOk k) ∧
      (∀ j, 1 ≤ j → j < csSerEnd.tasks.length → csSerEnd.tasks[j]? = some (.done 0)) ∧
      (∀ j, 1 ≤ j → j < csExit.tasks.length → csExit.tasks[j]? = some (.done 0)) ∧
      AllocPermFixesGe csExit.shared.heap.allocs.length πA ∧
      (∀ id : AllocId, id.id < csBefore.shared.heap.allocs.length → πA.toFun id = id) ∧
      TaskPermFixesGe csExit.tasks.length πT ∧
      (∀ t : TaskId, t.id < csBefore.tasks.length → πT.toFun t = t)

private theorem serialize_workers_loop {opEnv : OpEnv} {sym : Var} {body : Stmt} {env : Env}
    {k : List KontFrame} {iters : List Int} {csExit' : ConcState}
    (hExitDone : ∀ u, u < iters.length → csExit'.tasks[1 + u]? = some (.done 0)) :
    ∀ (rem : Nat) (w : Nat), w + rem = iters.length →
      ∀ {csMid csSer : ConcState} {remSteps : List (TaskId × Bool)} {remKeys : List Nat}
        {ownerMid ownerFin : TaskId → Nat},
        ConcStepInv csMid →
        WorkerSpawnInv (1 + iters.length) ownerMid csMid →
        (∀ u, u < iters.length → ownerMid ⟨1 + u⟩ = u) →
        (∀ j, 1 + iters.length ≤ j → j < csMid.tasks.length → ownerMid ⟨j⟩ < w) →
        (∀ u (hu : u < iters.length), w ≤ u →
          csMid.tasks[1 + u]? = some (.running body (env.set sym (.int iters[u])) [])) →
        csSer.shared = csMid.shared →
        0 < csSer.tasks.length →
        csSer.tasks[0]? = some (.returnOk (.loopNext sym (iters.drop w) body env :: k)) →
        (∀ j, 1 ≤ j → j < csSer.tasks.length → csSer.tasks[j]? = some (.done 0)) →
        List.Pairwise (· ≤ ·) remKeys →
        (∀ key ∈ remKeys, w ≤ key) →
        (∀ p ∈ remSteps, p.1 ≠ ⟨0⟩) →
        TraceOwned opEnv ownerMid remSteps csMid csExit' remKeys ownerFin →
        ∃ (serSteps : List (TaskId × Bool)) (csSerFin : ConcState),
          NoFailTrace opEnv serSteps csSer csSerFin ∧
          parCount serSteps = parCount remSteps ∧
          csSerFin.shared = csExit'.shared ∧
          0 < csSerFin.tasks.length ∧
          csSerFin.tasks[0]? = some (.returnOk (.loopNext sym [] body env :: k)) ∧
          (∀ j, 1 ≤ j → j < csSerFin.tasks.length → csSerFin.tasks[j]? = some (.done 0)) := by
  intro rem; induction rem with
  | zero =>
    intro w hSum csMid csSer remSteps remKeys ownerMid ownerFin hInvM hSpM hRootOwn hOldLt _ hSh hLenS hRootS hDeadS _ hGeK hNo0 hTr
    cases hTr with
    | nil _ _ =>
      have hDrop : iters.drop w = [] := List.drop_eq_nil_of_le (by omega)
      rw [hDrop] at hRootS
      exact ⟨[], csSer, .nil csSer, rfl, hSh, hLenS, hRootS, hDeadS⟩
    | @cons _ _ tid _ _ _ _ _ _ hSt _ =>
      exfalso
      have hGe : w ≤ ownerMid tid := hGeK _ List.mem_cons_self
      have hTidLt : tid.id < csMid.tasks.length := noFailStep_tid_lt hSt
      have hNe0 : tid ≠ ⟨0⟩ := hNo0 _ List.mem_cons_self
      have hPos : 1 ≤ tid.id := by
        have : tid.id ≠ 0 := fun h => hNe0 (by cases tid; simp_all)
        omega
      by_cases hM : tid.id < 1 + iters.length
      · have hEq := hRootOwn (tid.id - 1) (by omega)
        have hTidEq : TaskId.mk (1 + (tid.id - 1)) = tid := by
          cases tid with | mk tidN => dsimp only at hPos ⊢; congr 1; omega
        rw [hTidEq] at hEq; omega
      · have := hOldLt tid.id (by omega) hTidLt
        have hTidEq : TaskId.mk tid.id = tid := by cases tid; rfl
        rw [hTidEq] at this; omega
  | succ rem' ih =>
    intro w hSum csMid csSer remSteps remKeys ownerMid ownerFin hInvM hSpM hRootOwn hOldLt hWorkers hSh hLenS hRootS hDeadS hPw hGeK hNo0 hTr
    have hwLt : w < iters.length := by omega
    obtain ⟨stepsW, stepsR, csMid', keysW, keysR, ownerMid', hSEq, _, hAllW, hPwR, hGeR, hTrW, hTrR⟩ :=
      traceOwned_split_eq w hPw hGeK hTr
    have hNo0W : ∀ p ∈ stepsW, p.1 ≠ ⟨0⟩ := fun p hp => hNo0 p (hSEq ▸ List.mem_append_left _ hp)
    have hNo0R : ∀ p ∈ stepsR, p.1 ≠ ⟨0⟩ := fun p hp => hNo0 p (hSEq ▸ List.mem_append_right _ hp)
    obtain ⟨hDomW, hNewOwnW, hOldLt'⟩ := traceOwned_spawned_lt_and_dom hInvM.wf rfl hSpM.t0_le hNo0W hAllW hRootOwn hOldLt hTrW
    -- Step 1: `ret_loopNext_cons` on `csSer`.
    have hDrop : iters.drop w = iters[w] :: iters.drop (w + 1) := List.drop_eq_getElem_cons hwLt
    rw [hDrop] at hRootS
    let kOuter := KontFrame.loopNext sym (iters.drop (w + 1)) body env :: k
    let csSerRun := csSer.setTask ⟨0⟩ (.running body (env.set sym (.int iters[w])) kOuter)
    have hStepCons : NoFailStep opEnv ⟨0⟩ false csSer csSerRun := .ret_loopNext_cons hRootS
    -- Step 2: Embed `stepsW` via `noFailTrace_embed`.
    have hEmbed0 : EmbedRel ⟨1 + w⟩ csMid.tasks.length csSer.tasks.length kOuter true csMid csSerRun :=
      { shared_eq := hSh
        w_lt := Nat.lt_of_lt_of_le (by dsimp only; omega) hSpM.t0_le
        t2_pos := hLenS
        t1_le := le_rfl
        len_eq := by simp [csSerRun, ConcState.setTask]
        root_rel := by
          rw [hWorkers w hwLt le_rfl]
          refine ⟨(fun _ _ h => by cases h), ?_⟩
          simp [csSerRun, ConcState.setTask, List.getElem?_set_self hLenS]
        dead_mid := fun j h1 h2 => by
          rw [show csSerRun.tasks[j]? = csSer.tasks[j]? by simp [csSerRun, ConcState.setTask, List.getElem?_set_ne (by omega : 0 ≠ j)]]
          exact hDeadS j h1 h2
        high_rel := fun d hd => by omega }
    obtain ⟨serStepsW, csSer', hSerTrW, hParW, hEmbed1⟩ :=
      noFailTrace_embed hInvM.wf hEmbed0 hDomW (fun h => by cases h) hTrW.toTrace
    -- Step 3: Re-establish invariants at `w + 1`.
    have hInvM' : ConcStepInv csMid' := noFailTrace_preserves_stepInv hInvM hTrW.toTrace
    have hSpM' : WorkerSpawnInv (1 + iters.length) ownerMid' csMid' :=
      traceOwned_preserves_workerSpawnInv hInvM hSpM hNo0W hTrW
    have hRootOwn' : ∀ u, u < iters.length → ownerMid' ⟨1 + u⟩ = u := fun u hu => by
      rw [traceOwned_owner_old hInvM.wf hTrW ⟨1 + u⟩ (Nat.lt_of_lt_of_le (by dsimp only; omega) hSpM.t0_le)]
      exact hRootOwn u hu
    have hDoneW : csMid'.tasks[1 + w]? = some (.done 0) := by
      have hUnch := traceOwned_task_unchanged_of_owner_ne (j := 1 + w) hInvM'.wf
        (Nat.lt_of_lt_of_le (by omega) hSpM'.t0_le)
        (fun key hk => by rw [hRootOwn' w hwLt]; have := hGeR key hk; omega) hTrR
      rw [← hUnch]; exact hExitDone w hwLt
    have hRootS' : csSer'.tasks[0]? = some (.returnOk kOuter) := by
      have hR := hEmbed1.root_rel; rw [hDoneW] at hR; simpa using hR
    have hDeadS' : ∀ j, 1 ≤ j → j < csSer'.tasks.length → csSer'.tasks[j]? = some (.done 0) := by
      intro j h1 h2
      by_cases hOld : j < csSer.tasks.length
      · exact hEmbed1.dead_mid j h1 hOld
      · have hd : j - csSer.tasks.length < csMid'.tasks.length - csMid.tasks.length := by
          have := hEmbed1.len_eq; omega
        have hHigh := (hEmbed1.high_rel (j - csSer.tasks.length) hd).1
        rw [show csSer.tasks.length + (j - csSer.tasks.length) = j by omega] at hHigh
        rw [hHigh]
        have hDoneDesc := workerSpawnInv_all_descendants_done hSpM' hRootOwn' hDoneW
          (csMid.tasks.length + (j - csSer.tasks.length))
          (by have := hSpM.t0_le; omega) (by omega)
          (hNewOwnW _ (by omega) (by omega))
        rw [hDoneDesc]; rfl
    have hWorkers' : ∀ u (hu : u < iters.length), w + 1 ≤ u →
        csMid'.tasks[1 + u]? = some (.running body (env.set sym (.int iters[u])) []) := fun u hu hGeU => by
      have hUnch := traceOwned_task_unchanged_of_owner_ne (j := 1 + u) hInvM.wf
        (Nat.lt_of_lt_of_le (by omega) hSpM.t0_le)
        (fun key hk => by rw [hAllW key hk, hRootOwn u hu]; omega) hTrW
      rw [hUnch]; exact hWorkers u hu (by omega)
    obtain ⟨serStepsR, csSerFin, hSerTrR, hParR, hShFin, hLenFin, hRootFin, hDeadFin⟩ :=
      ih (w + 1) (by omega) hInvM' hSpM' hRootOwn' hOldLt' hWorkers'
        hEmbed1.shared_eq (by rw [hEmbed1.len_eq]; omega) hRootS' hDeadS' hPwR hGeR hNo0R hTrR
    refine ⟨(⟨0⟩, false) :: (serStepsW ++ serStepsR), csSerFin,
      .cons hStepCons (hSerTrW.append hSerTrR), ?_, hShFin, hLenFin, hRootFin, hDeadFin⟩
    subst hSEq; simp only [parCount, List.countP_cons, List.countP_append, Bool.false_eq_true, ↓reduceIte] at hParW hParR ⊢
    omega

/-- Serialize a parallel loop (`step_loop_parallel` + `τ_mid` + `ret_joinLoop`) into a serial loop
    (`step_loop_serial` + `m` worker iterations + `ret_loopNext_nil`), strictly decreasing `parCount` by 1. -/
theorem serialize_parallel_loop_trace {opEnv : OpEnv} {sym : Var} {mwE : Expr}
    {bounds : IntervalExpr} {stepE? : Option Expr} {body : Stmt} {env : Env}
    {k : List KontFrame} {st₀ : RuntimeState}
    {mw step : Int} {iv : Interval} {iters : List Int} {sh₁ sh₂ sh₃ : RuntimeState}
    {midSteps : List (TaskId × Bool)} {csExit : ConcState}
    (hInvBefore : ConcStepInv ⟨[.running (.loop sym mwE bounds stepE? body) env k], st₀⟩)
    (hNoCl : isClosureStmt body = false)
    (hMw : evalIntExpr opEnv.exprFns (ConcState.mk [.running (.loop sym mwE bounds stepE? body) env k] st₀).isTaskDone env st₀ mwE = .ok (mw, sh₁))
    (hBnd : evalIntervalExpr opEnv.exprFns (ConcState.mk [.running (.loop sym mwE bounds stepE? body) env k] st₀).isTaskDone env sh₁ bounds = .ok (iv, sh₂))
    (hStp : evalOptIntExpr opEnv.exprFns (ConcState.mk [.running (.loop sym mwE bounds stepE? body) env k] st₀).isTaskDone env sh₂ stepE? 1 = .ok (step, sh₃))
    (hIt : loopIters iv step = some iters)
    (hMwGt : mw > 1) (hItGt : iters.length > 1)
    (hMid : NoFailTrace opEnv midSteps
      (spawnParallelLoop ⟨[.running (.loop sym mwE bounds stepE? body) env k], st₀⟩ sh₃ ⟨0⟩ env k sym body iters)
      csExit)
    (hMidNo0 : ∀ p ∈ midSteps, p.1 ≠ ⟨0⟩)
    (hAllDone : csExit.allDone ((List.range iters.length).map fun j => ⟨1 + j⟩) = true)
    (hFc : csExit.firstFailureCode ((List.range iters.length).map fun j => ⟨1 + j⟩) = 0)
    (hOracle : InvSwapOracle opEnv
      (spawnParallelLoop ⟨[.running (.loop sym mwE bounds stepE? body) env k], st₀⟩ sh₃ ⟨0⟩ env k sym body iters)
      (fun t => t.id - 1)) :
    SerializedLoopResult opEnv ⟨[.running (.loop sym mwE bounds stepE? body) env k], st₀⟩ csExit k midSteps := by
  let csBefore : ConcState := ⟨[.running (.loop sym mwE bounds stepE? body) env k], st₀⟩
  let csEnter := spawnParallelLoop csBefore sh₃ ⟨0⟩ env k sym body iters
  have hParStep : NoFailStep opEnv ⟨0⟩ true csBefore csEnter :=
    .step_loop_parallel (cs := csBefore) rfl hMw hBnd hStp hIt hMwGt hItGt
  have hInvEnter : ConcStepInv csEnter := noFailStep_preserves_stepInv hInvBefore hParStep
  -- First, check that `sh₃ = st₀` from sync-well-formedness.
  have hWf0 := hInvBefore.wf _ List.mem_cons_self
  simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hWf0
  have hSh1 : sh₁ = st₀ := (evalIntExpr_rel_ok hWf0.1.1.1.1 (envValRel_refl _) hMw).1
  subst sh₁
  have hSh2 : sh₂ = st₀ := (evalIntervalExpr_rel_ok hWf0.1.1.1.2 (envValRel_refl _) hBnd).1
  subst sh₂
  have hSh3 : sh₃ = st₀ := (evalOptIntExpr_rel_ok hWf0.1.1.2 (envValRel_refl _) hStp).1
  subst sh₃
  -- Second, prove all non-root tasks in `csExit` are `.done 0` (needed for `noFailTrace_shift_dead`).
  have hSpEnter : WorkerSpawnInv (1 + iters.length) (fun t => t.id - 1) csEnter := by
    refine ⟨by simp [csEnter, csBefore, spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask]; omega,
      fun p ts ch sv hp hAt hMem => ?_, fun j hGe hLt => by
        simp [csEnter, csBefore, spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask] at hLt; omega⟩
    simp only [csEnter, csBefore, spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask] at hAt
    rw [List.getElem?_set_ne (show 0 ≠ p by omega), List.getElem?_append_right (by simp; omega), List.getElem?_map] at hAt
    cases hr : iters[p - 1]? with
    | none => simp [hr] at hAt
    | some _ => simp [hr] at hAt; subst hAt; cases hMem
  have hExitRootsDone : ∀ u, u < iters.length → csExit.tasks[1 + u]? = some (.done 0) := fun u hu =>
    allDone_firstFailureCode_done_zero hAllDone hFc ⟨1 + u⟩ (List.mem_map.mpr ⟨u, List.mem_range.mpr hu, rfl⟩)
  have hExitAllDead : ∀ j, 1 ≤ j → j < csExit.tasks.length → csExit.tasks[j]? = some (.done 0) := by
    obtain ⟨_, ownerEx, hOwnEx⟩ := TraceOwned.ofTrace (fun t => t.id - 1) hMid
    have hSpEx := traceOwned_preserves_workerSpawnInv hInvEnter hSpEnter hMidNo0 hOwnEx
    have hRootOwnEx : ∀ u, u < iters.length → ownerEx ⟨1 + u⟩ = u := fun u hu => by
      rw [traceOwned_owner_old hInvEnter.wf hOwnEx ⟨1 + u⟩
        (by simp [csEnter, csBefore, spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask]; omega)]
      dsimp only; omega
    have hOwnLtM : ∀ j, 1 + iters.length ≤ j → j < csExit.tasks.length → ownerEx ⟨j⟩ < iters.length := by
      suffices ∀ {o oF : TaskId → Nat} {s : List (TaskId × Bool)} {cA cB : ConcState} {ks : List Nat},
          ConcWf cA → 1 + iters.length ≤ cA.tasks.length →
          (∀ p ∈ s, p.1 ≠ ⟨0⟩) → (∀ j, 1 ≤ j → j < cA.tasks.length → o ⟨j⟩ < iters.length) →
          TraceOwned opEnv o s cA cB ks oF → ∀ j, 1 ≤ j → j < cB.tasks.length → oF ⟨j⟩ < iters.length by
        intro j hGe hLt
        exact this hInvEnter.wf hSpEnter.t0_le hMidNo0
          (fun j h1 h2 => by simp [csEnter, csBefore, spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask] at h2; dsimp only; omega)
          hOwnEx j (by omega) hLt
      intro o oF s cA cB ks hWfA hLenA hN0 hLtA hT
      induction hT with
      | nil _ _ => exact hLtA
      | @cons o _ tid _ _ cA cB _ _ hSt _ ih =>
        have hTidLt := noFailStep_tid_lt hSt
        have hN00 := hN0 _ List.mem_cons_self
        have hTidPos : 1 ≤ tid.id := by
          have : tid.id ≠ 0 := fun h => hN00 (by cases tid; simp_all)
          omega
        have hLen := (noFailStep_lengths hWfA hSt).2.1
        refine ih (noFailStep_preserves_wf hWfA hSt) (Nat.le_trans hLenA hLen)
          (fun p hp => hN0 p (List.mem_cons_of_mem _ hp)) (fun j h1 h2 => ?_)
        unfold updateOwner
        by_cases hOld : j < cA.tasks.length
        · simp only [show ¬ (cA.tasks.length ≤ j ∧ j < cB.tasks.length) by omega, ↓reduceIte]; exact hLtA j h1 hOld
        · simp only [show cA.tasks.length ≤ j ∧ j < cB.tasks.length from ⟨by omega, h2⟩, and_self, ↓reduceIte]
          have hEqTid : TaskId.mk tid.id = tid := by cases tid; rfl
          rw [← hEqTid]; exact hLtA tid.id hTidPos hTidLt
    intro j h1 h2
    by_cases hR : j < 1 + iters.length
    · have := hExitRootsDone (j - 1) (by omega); simpa [show 1 + (j - 1) = j by omega] using this
    · have hw := hOwnLtM j (by omega) h2
      exact workerSpawnInv_all_descendants_done hSpEx hRootOwnEx (hExitRootsDone _ hw) j (by omega) h2 rfl
  -- Third, bubble-sort `hMid`.
  obtain ⟨⟨πA, πT, sortedSteps, sortedKeys, ownerFin', hSorted, hPw, hParSorted, hFixA, hFixA0, hFixT, hFixT0, hNo0Sorted⟩⟩ :=
    bubble_sort_mid_trace hInvEnter hOracle hMidNo0 hMid
  have hExitDone' : ∀ u, u < iters.length → (renameConcState πA πT csExit).tasks[1 + u]? = some (.done 0) := by
    intro u hu
    have hULt : (TaskId.mk (1 + u)).id < csEnter.tasks.length := by
      simp [csEnter, csBefore, spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask]; omega
    have hFixU : πT.toFun ⟨1 + u⟩ = ⟨1 + u⟩ := hFixT0 ⟨1 + u⟩ hULt
    have hAt : (renameConcState πA πT csExit).tasks[(πT.toFun ⟨1 + u⟩).id]? = some (.done 0) := by
      simp only [renameConcState, renameTasks_getElem? πA πT hFixT ⟨1 + u⟩, hExitRootsDone u hu, Option.map_some, renameTaskStatus]
    rw [hFixU] at hAt; exact hAt
  -- Fourth, run `step_loop_serial`, then `serialize_workers_loop`, then `ret_loopNext_nil`.
  let csSer0 : ConcState := csBefore.setTask ⟨0⟩ (.returnOk (.loopNext sym iters body env :: k))
  have hSerStep0 : NoFailStep opEnv ⟨0⟩ false csBefore csSer0 :=
    .step_loop_serial (cs := csBefore) rfl hMw hBnd hStp hIt
  have hWorkers0 : ∀ u (hu : u < iters.length), 0 ≤ u →
      csEnter.tasks[1 + u]? = some (.running body (env.set sym (.int iters[u])) []) := by
    intro u hu _
    simp only [csEnter, csBefore, spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask]
    rw [List.getElem?_set_ne (show 0 ≠ 1 + u by omega), List.getElem?_append_right (by simp)]
    simp only [List.length_singleton, show 1 + u - 1 = u by omega, List.getElem?_map,
      List.getElem?_eq_getElem hu, Option.map_some]
    have hInit : initWorkerTask env body (some sym) = (body, env) := by
      cases body with
      | letStmt _ _ isCl _ _ => cases isCl <;> simp [isClosureStmt, initWorkerTask] at hNoCl ⊢
      | _ => rfl
    simp [hInit]
  obtain ⟨serBodySteps, csSerPreNil, hSerBodyTr, hParBody, hShPreNil, hLenPreNil, hRootPreNil, hDeadPreNil⟩ :=
    serialize_workers_loop (k := k) (csSer := csSer0) hExitDone' iters.length 0 (Nat.zero_add _)
      hInvEnter hSpEnter (fun u _ => by dsimp only; omega)
      (fun j h1 h2 => by simp [csEnter, csBefore, spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask] at h2; omega)
      hWorkers0 rfl (by simp [csSer0, csBefore, ConcState.setTask])
      (by simp [csSer0, csBefore, ConcState.setTask])
      (fun j h1 h2 => by simp [csSer0, csBefore, ConcState.setTask] at h2; omega)
      hPw (fun _ _ => Nat.zero_le _) (hNo0Sorted hMidNo0) hSorted
  let csSerEnd := csSerPreNil.setTask ⟨0⟩ (.returnOk k)
  have hStepNil : NoFailStep opEnv ⟨0⟩ false csSerPreNil csSerEnd := .ret_loopNext_nil hRootPreNil
  refine ⟨⟨πA, πT, (⟨0⟩, false) :: (serBodySteps ++ [(⟨0⟩, false)]), csSerEnd,
    .cons hSerStep0 (hSerBodyTr.append (.cons hStepNil (.nil _))), ?_,
    hShPreNil, by simp [csSerEnd, ConcState.setTask, hLenPreNil],
    by simp [csSerEnd, ConcState.setTask, hLenPreNil],
    fun j h1 h2 => by
      simp only [csSerEnd, ConcState.setTask, List.length_set] at h2 ⊢
      rw [List.getElem?_set_ne (by omega : 0 ≠ j)]; exact hDeadPreNil j h1 h2,
    hExitAllDead, hFixA,
    fun id hLt => hFixA0 id hLt, hFixT,
    fun t hLt => hFixT0 t (Nat.lt_of_lt_of_le hLt (by simp [csEnter, csBefore, spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask]))⟩⟩
  simp only [parCount, List.countP_cons, List.countP_append, List.countP_nil, Bool.false_eq_true, ↓reduceIte] at hParBody hParSorted ⊢
  omega

end Slinky.Builder
