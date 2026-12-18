/-
Shared concurrent `NoFailTrace` simulation infrastructure (`ConcStateRel`, `LocalNoFailTrace`,
and generic lifting lemmas for `setTask`, `freeOnShared`, `spawnParallelLoop`, and full traces).

Used by `DeshadowConc`, `LiftConstantsConc`, `FuseSiblingsConc`, and `RemovePureDimsConc`.
-/

module

public import Slinky.Builder.Concurrency.NoFail

@[expose] public section

namespace Slinky.Builder

/-! ### Section 1: Generic Per-Task State Relation (`ConcStateRel`) -/

/-- A task relation `R` preserves `.done` status and return codes. -/
def TaskRelDonePres (R : TaskStatus → TaskStatus → Prop) : Prop :=
  (∀ a b, R a b → (match a with | .done _ => true | _ => false) = (match b with | .done _ => true | _ => false)) ∧
  (∀ a b, R a b → (match a with | .done c => some c | _ => none) = (match b with | .done c => some c | _ => none))

/-- Pointwise concurrent state relation parameterized by a task-level relation `R`. -/
structure ConcStateRel (R : TaskStatus → TaskStatus → Prop) (csOpt csOrig : ConcState) : Prop where
  shared_eq : csOpt.shared = csOrig.shared
  len_eq : csOpt.tasks.length = csOrig.tasks.length
  tasks_rel : ∀ (i : Nat) (tsOpt tsOrig : TaskStatus),
    csOpt.tasks[i]? = some tsOpt → csOrig.tasks[i]? = some tsOrig → R tsOpt tsOrig

theorem concStateRel_isTaskDone {R : TaskStatus → TaskStatus → Prop}
    (hPres : TaskRelDonePres R) {csOpt csOrig : ConcState} (hRel : ConcStateRel R csOpt csOrig) :
    csOpt.isTaskDone = csOrig.isTaskDone := by
  have hLen := hRel.len_eq
  funext tid
  unfold ConcState.isTaskDone
  cases h1 : csOpt.tasks[tid.id]? with
  | none =>
    have hge : csOpt.tasks.length ≤ tid.id := List.getElem?_eq_none_iff.mp h1
    have h2 : csOrig.tasks[tid.id]? = none := List.getElem?_eq_none (by omega)
    simp [h2]
  | some t1 =>
    have hlt : tid.id < csOpt.tasks.length := (List.getElem?_eq_some_iff.mp h1).1
    have ⟨t2, h2⟩ : ∃ t2, csOrig.tasks[tid.id]? = some t2 :=
      ⟨csOrig.tasks[tid.id]'(by omega), List.getElem?_eq_getElem (by omega)⟩
    simp only [h2]
    have hEq := hPres.1 t1 t2 (hRel.tasks_rel tid.id t1 t2 h1 h2)
    cases t1 <;> cases t2 <;> exact hEq

theorem concStateRel_allDone {R : TaskStatus → TaskStatus → Prop}
    (hPres : TaskRelDonePres R) {csOpt csOrig : ConcState} (hRel : ConcStateRel R csOpt csOrig)
    (children : List TaskId) : csOpt.allDone children = csOrig.allDone children := by
  simp [ConcState.allDone, concStateRel_isTaskDone hPres hRel]

theorem concStateRel_firstFailureCode {R : TaskStatus → TaskStatus → Prop}
    (hPres : TaskRelDonePres R) {csOpt csOrig : ConcState} (hRel : ConcStateRel R csOpt csOrig)
    (children : List TaskId) : csOpt.firstFailureCode children = csOrig.firstFailureCode children := by
  have hLen := hRel.len_eq
  have hRet : ∀ tid, csOpt.taskReturnCode? tid = csOrig.taskReturnCode? tid := by
    intro tid; unfold ConcState.taskReturnCode?
    cases h1 : csOpt.tasks[tid.id]? with
    | none =>
      have hge : csOpt.tasks.length ≤ tid.id := List.getElem?_eq_none_iff.mp h1
      have h2 : csOrig.tasks[tid.id]? = none := List.getElem?_eq_none (by omega)
      simp [h2]
    | some t1 =>
      have hlt : tid.id < csOpt.tasks.length := (List.getElem?_eq_some_iff.mp h1).1
      have ⟨t2, h2⟩ : ∃ t2, csOrig.tasks[tid.id]? = some t2 :=
        ⟨csOrig.tasks[tid.id]'(by omega), List.getElem?_eq_getElem (by omega)⟩
      simp only [h2]
      have hEq := hPres.2 t1 t2 (hRel.tasks_rel tid.id t1 t2 h1 h2)
      cases t1 <;> cases t2 <;> exact hEq
  unfold ConcState.firstFailureCode
  congr 1; funext acc tid; rw [hRet]

theorem concStateRel_get_orig {R : TaskStatus → TaskStatus → Prop} {csOpt csOrig : ConcState}
    (hRel : ConcStateRel R csOpt csOrig) {tid : TaskId} {tsOpt : TaskStatus}
    (hOpt : csOpt.tasks[tid.id]? = some tsOpt) :
    ∃ tsOrig, csOrig.tasks[tid.id]? = some tsOrig ∧ R tsOpt tsOrig := by
  have hlt : tid.id < csOpt.tasks.length := (List.getElem?_eq_some_iff.mp hOpt).1
  have hlt2 : tid.id < csOrig.tasks.length := by have := hRel.len_eq; omega
  exact ⟨csOrig.tasks[tid.id]'hlt2, List.getElem?_eq_getElem hlt2,
    hRel.tasks_rel tid.id tsOpt _ hOpt (List.getElem?_eq_getElem hlt2)⟩

theorem concStateRel_setTask {R : TaskStatus → TaskStatus → Prop} {csOpt csOrig : ConcState}
    (hRel : ConcStateRel R csOpt csOrig) (tid : TaskId) {tsOpt tsOrig : TaskStatus}
    (hT : R tsOpt tsOrig) {sh : RuntimeState} :
    ConcStateRel R { csOpt.setTask tid tsOpt with shared := sh }
                   { csOrig.setTask tid tsOrig with shared := sh } := by
  have hLen := hRel.len_eq
  refine ⟨rfl, by simp [ConcState.setTask, hLen], ?_⟩
  intro i a b ha hb
  simp only [ConcState.setTask, List.getElem?_set] at ha hb
  by_cases hEq : tid.id = i
  · subst hEq
    by_cases hLt : tid.id < csOpt.tasks.length
    · have hLt2 : tid.id < csOrig.tasks.length := by omega
      simp only [hLt, hLt2, ↓reduceIte, Option.some.injEq] at ha hb
      subst ha; subst hb; exact hT
    · have hGe2 : ¬ (tid.id < csOrig.tasks.length) := by omega
      simp only [hLt, hGe2, ↓reduceIte] at ha hb
      exact absurd ha (by simp)
  · simp only [hEq, ↓reduceIte] at ha hb
    exact hRel.tasks_rel i a b ha hb

theorem concStateRel_setTask_sameShared {R : TaskStatus → TaskStatus → Prop}
    {csOpt csOrig : ConcState} (hRel : ConcStateRel R csOpt csOrig) (tid : TaskId)
    {tsOpt tsOrig : TaskStatus} (hT : R tsOpt tsOrig) :
    ConcStateRel R (csOpt.setTask tid tsOpt) (csOrig.setTask tid tsOrig) := by
  have h := concStateRel_setTask hRel tid hT (sh := csOpt.shared)
  simpa [ConcState.setTask, hRel.shared_eq] using h

theorem concStateRel_freeOnShared {R : TaskStatus → TaskStatus → Prop}
    {csOpt csOrig : ConcState} (hRel : ConcStateRel R csOpt csOrig) (id : AllocId) :
    ConcStateRel R (csOpt.freeOnShared id) (csOrig.freeOnShared id) :=
  ⟨by simp [ConcState.freeOnShared, hRel.shared_eq], hRel.len_eq, hRel.tasks_rel⟩

theorem concStateRel_initWorkerTask_of_noClosures {env : Env} {s : Stmt} {ex? : Option Var}
    (h : stmtHasNoClosures s = true) : initWorkerTask env s ex? = (s, env) := by
  cases s with
  | letStmt _ _ isCl _ _ =>
    cases isCl with
    | true => simp [stmtHasNoClosures] at h
    | false => rfl
  | nop | callStmt _ _ _ _ _ | copyStmt _ _ _ _ _ _ | block _ | loop _ _ _ _ _
  | allocate _ _ _ _ _ | makeBuffer _ _ _ _ _ | cloneBuffer _ _ _ | cropBuffer _ _ _ _
  | cropDim _ _ _ _ _ | sliceBuffer _ _ _ _ | sliceDim _ _ _ _ _ | transpose _ _ _ _
  | async _ _ _ | check _ => rfl

theorem concStateRel_spawnParallelLoop {R : TaskStatus → TaskStatus → Prop}
    {csOpt csOrig : ConcState} {sh₃ : RuntimeState} {tid : TaskId}
    {envOpt envOrig : Env} {kOpt kOrig : List KontFrame}
    {symOpt symOrig : Var} {bodyOpt bodyOrig : Stmt} {iters : List Int}
    (hRel : ConcStateRel R csOpt csOrig)
    (hNCOpt : stmtHasNoClosures bodyOpt = true) (hNCOrig : stmtHasNoClosures bodyOrig = true)
    (hJoin : ∀ children, R (.returnOk (.joinLoop children envOpt :: kOpt))
                           (.returnOk (.joinLoop children envOrig :: kOrig)))
    (hChild : ∀ i, R (.running bodyOpt (envOpt.set symOpt (.int i)) [])
                     (.running bodyOrig (envOrig.set symOrig (.int i)) [])) :
    ConcStateRel R
      (spawnParallelLoop csOpt sh₃ tid envOpt kOpt symOpt bodyOpt iters)
      (spawnParallelLoop csOrig sh₃ tid envOrig kOrig symOrig bodyOrig iters) := by
  unfold spawnParallelLoop
  rw [concStateRel_initWorkerTask_of_noClosures hNCOpt, concStateRel_initWorkerTask_of_noClosures hNCOrig]
  simp only [ConcState.spawnTasks, hRel.len_eq, List.length_map]
  set childIds := (List.range iters.length).map fun k => (⟨csOrig.tasks.length + k⟩ : TaskId)
  set wOpt := iters.map fun i => TaskStatus.running bodyOpt (envOpt.set symOpt (.int i)) []
  set wOrig := iters.map fun i => TaskStatus.running bodyOrig (envOrig.set symOrig (.int i)) []
  have hAppRel : ConcStateRel R { shared := sh₃, tasks := csOpt.tasks ++ wOpt }
      { shared := sh₃, tasks := csOrig.tasks ++ wOrig } := by
    have hLen := hRel.len_eq
    refine ⟨rfl, by simp [hLen, wOpt, wOrig], ?_⟩
    intro i a b ha hb
    by_cases hi : i < csOpt.tasks.length
    · have hi2 : i < csOrig.tasks.length := by omega
      rw [List.getElem?_append_left hi] at ha
      rw [List.getElem?_append_left hi2] at hb
      exact hRel.tasks_rel i a b ha hb
    · rw [List.getElem?_append_right (by omega)] at ha
      rw [List.getElem?_append_right (by omega)] at hb
      rw [hLen] at ha
      simp only [wOpt, wOrig, List.getElem?_map] at ha hb
      cases hIt : iters[i - csOrig.tasks.length]? with
      | none => simp [hIt] at ha
      | some iv =>
        simp only [hIt, Option.map_some, Option.some.injEq] at ha hb
        subst ha; subst hb; exact hChild iv
  exact concStateRel_setTask_sameShared hAppRel tid (hJoin childIds)

/-! ### Section 2: Local Administrative Traces & Generic Trace Lifting -/

/-- Task `tid` transitions locally without altering `shared` or any other task. -/
def LocalNoFailTrace (opEnv : OpEnv) (tid : TaskId) (cs₀ cs₁ : ConcState) : Prop :=
  ∃ steps, NoFailTrace opEnv steps cs₀ cs₁ ∧
    cs₁.shared = cs₀.shared ∧
    cs₁.tasks.length = cs₀.tasks.length ∧
    ∀ j, j ≠ tid.id → cs₁.tasks[j]? = cs₀.tasks[j]?

theorem localNoFailTrace_refl (opEnv : OpEnv) (tid : TaskId) (cs : ConcState) :
    LocalNoFailTrace opEnv tid cs cs :=
  ⟨[], .nil cs, rfl, rfl, fun _ _ => rfl⟩

theorem localNoFailTrace_trans {opEnv : OpEnv} {tid : TaskId} {c0 c1 c2 : ConcState}
    (h1 : LocalNoFailTrace opEnv tid c0 c1) (h2 : LocalNoFailTrace opEnv tid c1 c2) :
    LocalNoFailTrace opEnv tid c0 c2 := by
  rcases h1 with ⟨s1, ht1, hsh1, hlen1, ho1⟩
  rcases h2 with ⟨s2, ht2, hsh2, hlen2, ho2⟩
  exact ⟨s1 ++ s2, ht1.append ht2, hsh2.trans hsh1, hlen2.trans hlen1,
    fun j hj => (ho2 j hj).trans (ho1 j hj)⟩

theorem localNoFailTrace_single_setTask {opEnv : OpEnv} {tid : TaskId} {cs : ConcState}
    {ts : TaskStatus} (hStep : NoFailStep opEnv tid false cs (cs.setTask tid ts)) :
    LocalNoFailTrace opEnv tid cs (cs.setTask tid ts) := by
  refine ⟨[(tid, false)], .single hStep, rfl, by simp [ConcState.setTask], ?_⟩
  intro j hj; simp [ConcState.setTask, Ne.symm hj]

theorem concSetTask_getElem?_self {cs : ConcState} {tid : TaskId} {ts ts0 : TaskStatus}
    (h : cs.tasks[tid.id]? = some ts0) : (cs.setTask tid ts).tasks[tid.id]? = some ts := by
  have hlt : tid.id < cs.tasks.length := (List.getElem?_eq_some_iff.mp h).1
  simp [ConcState.setTask, hlt]

theorem concSetTask_setTask (cs : ConcState) (tid : TaskId) (t1 t2 : TaskStatus) :
    (cs.setTask tid t1).setTask tid t2 = cs.setTask tid t2 := by
  simp [ConcState.setTask, List.set_set]

theorem concStateRel_of_localTrace_orig {R : TaskStatus → TaskStatus → Prop}
    {opEnv : OpEnv} {tid : TaskId} {csOpt csOrig csOrig' : ConcState} {tsOpt tsOrig' : TaskStatus}
    (hRel : ConcStateRel R csOpt csOrig) (hLoc : LocalNoFailTrace opEnv tid csOrig csOrig')
    (hAtOpt : csOpt.tasks[tid.id]? = some tsOpt) (hAtOrig : csOrig'.tasks[tid.id]? = some tsOrig')
    (hT : R tsOpt tsOrig') :
    ConcStateRel R csOpt csOrig' := by
  rcases hLoc with ⟨_, _, hsh, hlen, ho⟩
  refine ⟨hRel.shared_eq.trans hsh.symm, hRel.len_eq.trans hlen.symm, ?_⟩
  intro i a b ha hb
  by_cases hEq : i = tid.id
  · subst hEq
    rw [hAtOpt] at ha; injection ha with ha; subst ha
    rw [hAtOrig] at hb; injection hb with hb; subst hb
    exact hT
  · rw [ho i hEq] at hb; exact hRel.tasks_rel i a b ha hb

/-- Generic trace lifting theorem: lifts any single-step simulation into full `NoFailTrace`
    soundness preserving root `.done 0`, universal `.done 0`, and final `shared` state. -/
theorem concStateRel_noFailTrace_lift {R : TaskStatus → TaskStatus → Prop} {opEnv : OpEnv}
    (hDoneZero : ∀ b, R (.done 0) b → b = .done 0)
    (hStepSim : ∀ {tid isPar cOpt cOpt' cOrig},
      ConcStateRel R cOpt cOrig → NoFailStep opEnv tid isPar cOpt cOpt' →
      ∃ stps cOrig', NoFailTrace opEnv stps cOrig cOrig' ∧ ConcStateRel R cOpt' cOrig')
    {steps : List (TaskId × Bool)} {csOpt₀ csOrig₀ csF : ConcState}
    (hInit : ConcStateRel R csOpt₀ csOrig₀)
    (hTr : NoFailTrace opEnv steps csOpt₀ csF)
    (hDone : csF.tasks[0]? = some (.done 0)) :
    ∃ steps' csF',
      NoFailTrace opEnv steps' csOrig₀ csF' ∧
      csF'.tasks[0]? = some (.done 0) ∧
      ((∀ t ∈ csF.tasks, t = .done 0) → ∀ t ∈ csF'.tasks, t = .done 0) ∧
      csF'.shared = csF.shared := by
  have hSim : ∀ {stps cOpt cF cOrig},
      ConcStateRel R cOpt cOrig → NoFailTrace opEnv stps cOpt cF →
      ∃ stps' cF', NoFailTrace opEnv stps' cOrig cF' ∧ ConcStateRel R cF cF' := by
    intro stps cOpt cF cOrig hR hT
    induction hT generalizing cOrig with
    | nil _ => exact ⟨[], cOrig, .nil cOrig, hR⟩
    | cons hS _ ih =>
      obtain ⟨s1, cMid, hT1, hRMid⟩ := hStepSim hR hS
      obtain ⟨s2, cF', hT2, hRF⟩ := ih hRMid
      exact ⟨s1 ++ s2, cF', hT1.append hT2, hRF⟩
  obtain ⟨steps', csF', hTr', hRelF⟩ := hSim hInit hTr
  obtain ⟨ts0, hAt', hT0⟩ := concStateRel_get_orig hRelF (tid := ⟨0⟩) hDone
  have hEq0 : ts0 = .done 0 := hDoneZero ts0 hT0
  subst hEq0
  refine ⟨steps', csF', hTr', hAt', ?_, hRelF.shared_eq.symm⟩
  intro hAll t ht
  obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp ht
  have hiOpt : i < csF.tasks.length := by have := hRelF.len_eq; omega
  have hA : csF.tasks[i]? = some csF.tasks[i] := List.getElem?_eq_getElem hiOpt
  have hB : csF'.tasks[i]? = some csF'.tasks[i] := List.getElem?_eq_getElem hi
  rw [hAll _ (List.getElem_mem hiOpt)] at hA
  exact (hDoneZero _ (hRelF.tasks_rel i _ _ hA hB))

end Slinky.Builder
