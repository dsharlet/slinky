/-
Per-worker allocation ownership (`WorkerAllocInv`), fresh-semaphore ownership (`OnlySemVars` /
`WorkerOnlySemInv`), footprint-disjointness reduction (`stepDisjoint_of_outer_disj`),
bounds-local `callStmt` read footprints (`callReadLocality_of_respectsBounds`), and syntactic
sub-statement / spawn-tree helpers (`StmtSub`, `workerSpawnInv_all_descendants_done_of_no_join`).
-/

module

public import Slinky.Builder.Concurrency.Serialize
public import Slinky.Builder.Concurrency.Prefix
public import Slinky.Builder.Concurrency.SemReset

@[expose] public section

namespace Slinky.Builder

/-! ### Section 1: Dynamic Per-Worker Allocation Ownership (`WorkerAllocInv`) -/

def φOwned (N₀ w : Nat) (allocOwner : AllocId → Nat) : AllocId → Option AllocId :=
  fun id => if id.id < N₀ ∨ allocOwner id = w then some id else none

def EnvAllocsOwned (N₀ w : Nat) (allocOwner : AllocId → Nat) (e : Env) : Prop :=
  EnvValRel (φOwned N₀ w allocOwner) e e

def KontFrameAllocsOwned (N₀ w : Nat) (allocOwner : AllocId → Nat) : KontFrame → Prop
  | .seq _ e | .restoreEnv e | .loopNext _ _ _ e | .joinLoop _ e | .joinAsync _ e =>
      EnvAllocsOwned N₀ w allocOwner e
  | .freeOnExit id e =>
      N₀ ≤ id.id ∧ allocOwner id = w ∧ EnvAllocsOwned N₀ w allocOwner e

def TaskAllocsOwned (N₀ w : Nat) (allocOwner : AllocId → Nat) : TaskStatus → Prop
  | .running _ e k => EnvAllocsOwned N₀ w allocOwner e ∧ ∀ f ∈ k, KontFrameAllocsOwned N₀ w allocOwner f
  | .returnOk k | .unwindFail _ k => ∀ f ∈ k, KontFrameAllocsOwned N₀ w allocOwner f
  | .done _ => True

def updateAllocOwner (allocOwner : AllocId → Nat) (w oldLen newLen : Nat) : AllocId → Nat :=
  fun id => if oldLen ≤ id.id ∧ id.id < newLen then w else allocOwner id

/-- Every worker task `j ≥ 1` only references pre-loop allocations (`< N₀`) or allocations
    allocated by its own worker (`allocOwner id = owner ⟨j⟩`), and only frees its own `≥ N₀`
    allocations. -/
structure WorkerAllocInv (N₀ : Nat) (owner : TaskId → Nat) (allocOwner : AllocId → Nat)
    (cs : ConcState) : Prop where
  n0_le : N₀ ≤ cs.shared.heap.allocs.length
  tasks_owned : ∀ j ts, 1 ≤ j → cs.tasks[j]? = some ts →
    TaskAllocsOwned N₀ (owner ⟨j⟩) allocOwner ts

theorem envAllocsOwned_of_bound {N₀ w : Nat} {allocOwner : AllocId → Nat} {e : Env}
    (hB : EnvBound N₀ e) : EnvAllocsOwned N₀ w allocOwner e := by
  intro v; have hv := hB v
  cases he : e v with
  | none => simp
  | some rv =>
    simp only [he] at hv ⊢
    have hBk : ∀ {bk}, BackingRel (φBound N₀) bk bk → BackingRel (φOwned N₀ w allocOwner) bk bk := by
      intro bk hb; cases bk with
      | none | const _ => trivial
      | alloc id =>
        simp only [BackingRel, φBound, φOwned] at hb ⊢
        split at hb
        · rename_i hLt
          simp only [show id.id < N₀ ∨ allocOwner id = w from Or.inl hLt, ↓reduceIte]
        · cases hb
    cases rv with
    | int _ | task _ => trivial
    | ptr op => cases op with | none => trivial | some _ => exact ⟨rfl, hBk hv.2⟩
    | buf _ => exact ⟨rfl, rfl, rfl, hBk hv.2.2.2⟩

theorem envAllocsOwned_mono_agree {N₀ N w : Nat} {ao₁ ao₂ : AllocId → Nat} {e : Env}
    (hB : EnvBound N e) (hEq : ∀ id : AllocId, id.id < N → ao₂ id = ao₁ id)
    (hO : EnvAllocsOwned N₀ w ao₁ e) : EnvAllocsOwned N₀ w ao₂ e := by
  intro v; have hvO := hO v; have hvB := hB v
  cases he : e v with
  | none => simp
  | some rv =>
    simp only [he] at hvO hvB ⊢
    have hBk : ∀ {bk}, BackingRel (φBound N) bk bk → BackingRel (φOwned N₀ w ao₁) bk bk →
        BackingRel (φOwned N₀ w ao₂) bk bk := by
      intro bk hb ho; cases bk with
      | none | const _ => trivial
      | alloc id =>
        simp only [BackingRel, φBound, φOwned] at hb ho ⊢
        split at hb
        · split at ho
          · rename_i hLt hOr
            have hOr' : id.id < N₀ ∨ ao₂ id = w := hOr.imp_right (fun h => (hEq id hLt).trans h)
            simp only [hOr', ↓reduceIte]
          · cases ho
        · cases hb
    cases rv with
    | int _ | task _ => trivial
    | ptr op => cases op with | none => trivial | some _ => exact ⟨rfl, hBk hvB.2 hvO.2⟩
    | buf _ => exact ⟨rfl, rfl, rfl, hBk hvB.2.2.2 hvO.2.2.2⟩

theorem kontFrameAllocsOwned_mono_agree {N₀ N T w : Nat} {ao₁ ao₂ : AllocId → Nat} {f : KontFrame}
    (hB : KontFrameBound N T f) (hEq : ∀ id : AllocId, id.id < N → ao₂ id = ao₁ id)
    (hO : KontFrameAllocsOwned N₀ w ao₁ f) : KontFrameAllocsOwned N₀ w ao₂ f := by
  cases f with
  | seq _ _ | restoreEnv _ | loopNext _ _ _ _ => exact envAllocsOwned_mono_agree hB hEq hO
  | joinLoop _ _ | joinAsync _ _ => exact envAllocsOwned_mono_agree hB.2 hEq hO
  | freeOnExit id _ =>
    exact ⟨hO.1, (hEq id hB.1).trans hO.2.1, envAllocsOwned_mono_agree hB.2 hEq hO.2.2⟩

theorem taskAllocsOwned_mono_agree {N₀ N T w : Nat} {ao₁ ao₂ : AllocId → Nat} {ts : TaskStatus}
    (hB : TaskBound N T ts) (hEq : ∀ id : AllocId, id.id < N → ao₂ id = ao₁ id)
    (hO : TaskAllocsOwned N₀ w ao₁ ts) : TaskAllocsOwned N₀ w ao₂ ts := by
  cases ts with
  | running _ _ _ =>
    exact ⟨envAllocsOwned_mono_agree hB.1 hEq hO.1,
      fun f hf => kontFrameAllocsOwned_mono_agree (hB.2 f hf) hEq (hO.2 f hf)⟩
  | returnOk _ | unwindFail _ _ =>
    exact fun f hf => kontFrameAllocsOwned_mono_agree (hB f hf) hEq (hO f hf)
  | done _ => trivial

theorem envAllocsOwned_set_val {N₀ w : Nat} {ao : AllocId → Nat} {e : Env} {v : Var} {rv : RuntimeVal}
    (he : EnvAllocsOwned N₀ w ao e) (hr : ValRel (φOwned N₀ w ao) rv rv) :
    EnvAllocsOwned N₀ w ao (e.set v rv) := by
  intro u; by_cases h : u = v
  · subst h; simp [Env.set, hr]
  · simp [Env.set_ne _ _ h]; exact he u

theorem envAllocsOwned_lookupBuf {N₀ w : Nat} {ao : AllocId → Nat} {e : Env} {v : Var} {b : BufferVal}
    (he : EnvAllocsOwned N₀ w ao e) (hLk : e.lookupBuf v = some b) :
    ∀ id, b.backing = .alloc id → id.id < N₀ ∨ ao id = w := by
  intro id hBk; unfold Env.lookupBuf at hLk
  have hv := he v
  cases hEv : e v with
  | none => simp [hEv] at hLk
  | some rv =>
    simp only [hEv] at hLk hv
    cases rv with
    | buf b' =>
      simp only [Option.bind_some, RuntimeVal.asBuf?, Option.some.injEq] at hLk; subst hLk
      have hb := hv.2.2.2; rw [hBk] at hb; simp only [BackingRel, φOwned] at hb
      split at hb <;> [assumption; cases hb]
    | int _ | ptr _ | task _ => simp [RuntimeVal.asBuf?] at hLk

theorem envAllocsOwned_restrict {N₀ w : Nat} {ao : AllocId → Nat} {e : Env}
    (he : EnvAllocsOwned N₀ w ao e) (vs : List Var) : EnvAllocsOwned N₀ w ao (e.restrict vs) := fun u => by
  by_cases h : u ∈ vs <;> simp [Env.restrict, h]; exact he u

theorem envAllocsOwned_applyLetEnv {N₀ w : Nat} {ao : AllocId → Nat} {e : Env}
    (he : EnvAllocsOwned N₀ w ao e) (lets : List (Var × Expr)) (isCl : Bool) :
    EnvAllocsOwned N₀ w ao (applyLetEnv lets e isCl) := by
  unfold applyLetEnv; split; exact envAllocsOwned_restrict he _; exact he

theorem envAllocsOwned_set_buf_view {N₀ w : Nat} {ao : AllocId → Nat} {e : Env} {v : Var} {b b' : BufferVal}
    (he : EnvAllocsOwned N₀ w ao e)
    (hBk : ∀ id, b'.backing = .alloc id → b.backing = .alloc id)
    (hB : ∀ id, b.backing = .alloc id → id.id < N₀ ∨ ao id = w) :
    EnvAllocsOwned N₀ w ao (e.set v (.buf b')) := by
  refine envAllocsOwned_set_val he ⟨rfl, rfl, rfl, ?_⟩
  cases h : b'.backing with
  | none | const _ => trivial
  | alloc id => simp [BackingRel, φOwned, hB id (hBk id h)]

private theorem workerAllocInv_step_sameLen {N₀ : Nat} {owner : TaskId → Nat} {ao : AllocId → Nat}
    {tid : TaskId} {cs cs' : ConcState} {ts' : TaskStatus} {sh' : RuntimeState}
    (hAl : WorkerAllocInv N₀ owner ao cs) (hTidLt : tid.id < cs.tasks.length)
    (hEq : cs' = { cs.setTask tid ts' with shared := sh' })
    (hShLen : sh'.heap.allocs.length = cs.shared.heap.allocs.length)
    (hTs' : TaskAllocsOwned N₀ (owner tid) ao ts') :
    WorkerAllocInv N₀
      (updateOwner owner tid cs.tasks.length cs'.tasks.length)
      (updateAllocOwner ao (owner tid) cs.shared.heap.allocs.length cs'.shared.heap.allocs.length)
      cs' := by
  have hLenT : cs'.tasks.length = cs.tasks.length := by rw [hEq]; simp [ConcState.setTask]
  have hOwnEq : updateOwner owner tid cs.tasks.length cs'.tasks.length = owner := by
    funext t; simp only [updateOwner, hLenT, show ¬ (cs.tasks.length ≤ t.id ∧ t.id < cs.tasks.length) by omega, ↓reduceIte]
  have hAoEq : updateAllocOwner ao (owner tid) cs.shared.heap.allocs.length cs'.shared.heap.allocs.length = ao := by
    funext id; rw [hEq]; simp only [updateAllocOwner, hShLen, show ¬ (cs.shared.heap.allocs.length ≤ id.id ∧ id.id < cs.shared.heap.allocs.length) by omega, ↓reduceIte]
  rw [hOwnEq, hAoEq]
  refine ⟨by rw [hEq]; dsimp only; rw [hShLen]; exact hAl.n0_le, fun j ts hj hAt => ?_⟩
  rw [hEq] at hAt; simp only [ConcState.setTask] at hAt
  by_cases hjEq : j = tid.id
  · subst hjEq; rw [List.getElem?_set_self hTidLt, Option.some.injEq] at hAt; subst hAt
    simpa [show TaskId.mk tid.id = tid by cases tid; rfl] using hTs'
  · rw [List.getElem?_set_ne (Ne.symm hjEq)] at hAt
    exact hAl.tasks_owned j ts hj hAt

private theorem workerAllocInv_step_spawn {N₀ : Nat} {owner : TaskId → Nat} {ao : AllocId → Nat}
    {tid : TaskId} {cs : ConcState} {env : Env} {k : List KontFrame} {sym : Var}
    {mwE : Expr} {bounds : IntervalExpr} {stepE? : Option Expr} {body : Stmt}
    {iters : List Int} (hAl : WorkerAllocInv N₀ owner ao cs) (hTidLt : tid.id < cs.tasks.length)
    (hO : TaskAllocsOwned N₀ (owner tid) ao (.running (.loop sym mwE bounds stepE? body) env k)) :
    let cs' := spawnParallelLoop cs cs.shared tid env k sym body iters
    WorkerAllocInv N₀
      (updateOwner owner tid cs.tasks.length cs'.tasks.length)
      (updateAllocOwner ao (owner tid) cs.shared.heap.allocs.length cs'.shared.heap.allocs.length)
      cs' := by
  intro cs'
  have hAoEq : updateAllocOwner ao (owner tid) cs.shared.heap.allocs.length cs'.shared.heap.allocs.length = ao := by
    funext id; simp only [cs', spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask, updateAllocOwner,
      show ¬ (cs.shared.heap.allocs.length ≤ id.id ∧ id.id < cs.shared.heap.allocs.length) by omega, ↓reduceIte]
  rw [hAoEq]
  refine ⟨by simpa [cs', spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask] using hAl.n0_le, fun j ts hj hAt' => ?_⟩
  by_cases hjEq : j = tid.id
  · subst hjEq
    have hOwnSelf : updateOwner owner tid cs.tasks.length cs'.tasks.length ⟨tid.id⟩ = owner tid := by
      simp only [updateOwner, show ¬ (cs.tasks.length ≤ tid.id ∧ tid.id < cs'.tasks.length) by omega, ↓reduceIte]
    rw [hOwnSelf]
    simp only [cs', spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask] at hAt'
    rw [List.getElem?_set_self (by simp; omega), Option.some.injEq] at hAt'; subst hAt'
    exact fun f hf => (List.mem_cons.mp hf).elim (fun e => e ▸ hO.1) (hO.2 f)
  · by_cases hOld : j < cs.tasks.length
    · have hOwnOld : updateOwner owner tid cs.tasks.length cs'.tasks.length ⟨j⟩ = owner ⟨j⟩ := by
        simp only [updateOwner, show ¬ (cs.tasks.length ≤ j ∧ j < cs'.tasks.length) by omega, ↓reduceIte]
      rw [hOwnOld]
      simp only [cs', spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask] at hAt'
      rw [List.getElem?_set_ne (Ne.symm hjEq), List.getElem?_append_left hOld] at hAt'
      exact hAl.tasks_owned j ts hj hAt'
    · have hJLt := (List.getElem?_eq_some_iff.mp hAt').1
      have hOwnNew : updateOwner owner tid cs.tasks.length cs'.tasks.length ⟨j⟩ = owner tid := by
        simp only [updateOwner, show cs.tasks.length ≤ j ∧ j < cs'.tasks.length from ⟨by omega, hJLt⟩, and_self, ↓reduceIte]
      rw [hOwnNew]
      simp only [cs', spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask] at hAt'
      rw [List.getElem?_set_ne (Ne.symm hjEq), List.getElem?_append_right (by omega), List.getElem?_map] at hAt'
      cases hr : iters[j - cs.tasks.length]? with
      | none => rw [hr] at hAt'; cases hAt'
      | some _ =>
        rw [hr, Option.map_some, Option.some.injEq] at hAt'; subst hAt'
        have hWEnv : EnvAllocsOwned N₀ (owner tid) ao (initWorkerTask env body (some sym)).2 := by
          unfold initWorkerTask; cases body with
          | letStmt _ _ isCl _ _ => cases isCl <;> [exact hO.1; exact envAllocsOwned_restrict hO.1 _]
          | _ => exact hO.1
        exact ⟨envAllocsOwned_set_val hWEnv rfl, fun _ hm => by cases hm⟩

private theorem workerAllocInv_step_alloc {N₀ : Nat} {owner : TaskId → Nat} {ao : AllocId → Nat}
    {tid : TaskId} {cs : ConcState} {env : Env} {k : List KontFrame} {sym : Var} {stg : MemoryType}
    {esE : Expr} {dimEs : List DimExpr} {body : Stmt} {es : Int} {dims : List DimVal}
    (hInv : ConcStepInv cs) (hAl : WorkerAllocInv N₀ owner ao cs) (hTidLt : tid.id < cs.tasks.length)
    (hAt : cs.tasks[tid.id]? = some (.running (.allocate sym stg esE dimEs body) env k))
    (hO : TaskAllocsOwned N₀ (owner tid) ao (.running (.allocate sym stg esE dimEs body) env k)) :
    let (id, buf, h') := cs.shared.heap.alloc dims es stg
    let cs' := { cs.setTask tid (.running body (env.set sym (.buf buf)) (.freeOnExit id env :: k))
                 with shared := { cs.shared with heap := h' } }
    WorkerAllocInv N₀
      (updateOwner owner tid cs.tasks.length cs'.tasks.length)
      (updateAllocOwner ao (owner tid) cs.shared.heap.allocs.length cs'.shared.heap.allocs.length)
      cs' := by
  dsimp only [Heap.alloc]
  have hB := hInv.tasks_bound _ (List.mem_of_getElem? hAt)
  set ao' := updateAllocOwner ao (owner tid) cs.shared.heap.allocs.length (cs.shared.heap.allocs.length + 1)
  have hNewAo : ao' ⟨cs.shared.heap.allocs.length⟩ = owner tid := by simp [ao', updateAllocOwner]
  have hOldAo' : ∀ id : AllocId, id.id < cs.shared.heap.allocs.length → ao' id = ao id := fun id hLt => by
    simp only [ao', updateAllocOwner, show ¬ (cs.shared.heap.allocs.length ≤ id.id ∧ id.id < cs.shared.heap.allocs.length + 1) by omega, ↓reduceIte]
  refine ⟨by simp; have := hAl.n0_le; omega, fun j ts hj hAt' => ?_⟩
  simp only [ConcState.setTask, List.length_set, List.length_append, List.length_singleton] at hAt' ⊢
  have hOwnT : updateOwner owner tid cs.tasks.length cs.tasks.length ⟨j⟩ = owner ⟨j⟩ := by
    simp only [updateOwner, show ¬ (cs.tasks.length ≤ j ∧ j < cs.tasks.length) by omega, ↓reduceIte]
  rw [hOwnT]
  by_cases hjEq : j = tid.id
  · subst hjEq; rw [List.getElem?_set_self hTidLt, Option.some.injEq] at hAt'; subst hAt'
    have hTidEq : TaskId.mk tid.id = tid := by cases tid; rfl
    rw [hTidEq]
    refine ⟨envAllocsOwned_set_val (envAllocsOwned_mono_agree hB.1 hOldAo' hO.1)
      ⟨rfl, rfl, rfl, by
        simp only [BackingRel, φOwned, show updateAllocOwner ao (owner tid) cs.shared.heap.allocs.length (cs.shared.heap.allocs.length + 1) ⟨cs.shared.heap.allocs.length⟩ = owner tid from hNewAo, or_true, ↓reduceIte]⟩, fun f hf => ?_⟩
    rcases List.mem_cons.mp hf with rfl | hf'
    · exact ⟨hAl.n0_le, hNewAo, envAllocsOwned_mono_agree hB.1 hOldAo' hO.1⟩
    · exact kontFrameAllocsOwned_mono_agree (hB.2 f hf') hOldAo' (hO.2 f hf')
  · rw [List.getElem?_set_ne (Ne.symm hjEq)] at hAt'
    exact taskAllocsOwned_mono_agree (hInv.tasks_bound ts (List.mem_of_getElem? hAt')) hOldAo' (hAl.tasks_owned j ts hj hAt')

theorem noFailStep_preserves_workerAllocInv {opEnv : OpEnv} {N₀ : Nat}
    {owner : TaskId → Nat} {allocOwner : AllocId → Nat}
    {tid : TaskId} {isPar : Bool} {cs cs' : ConcState}
    (hInv : ConcStepInv cs) (hAl : WorkerAllocInv N₀ owner allocOwner cs)
    (hStep : NoFailStep opEnv tid isPar cs cs') (hNe0 : tid ≠ ⟨0⟩) :
    WorkerAllocInv N₀
      (updateOwner owner tid cs.tasks.length cs'.tasks.length)
      (updateAllocOwner allocOwner (owner tid) cs.shared.heap.allocs.length cs'.shared.heap.allocs.length)
      cs' := by
  have hTidLt : tid.id < cs.tasks.length := noFailStep_tid_lt hStep
  have hTidPos : 1 ≤ tid.id := by have : tid.id ≠ 0 := fun h => hNe0 (by cases tid; simp_all); omega
  have hWfAt : ∀ {ts}, cs.tasks[tid.id]? = some ts → ts.syncWellFormed = true :=
    fun h => hInv.wf _ (List.mem_of_getElem? h)
  have hOwnAt : ∀ {ts}, cs.tasks[tid.id]? = some ts → TaskAllocsOwned N₀ (owner tid) allocOwner ts := fun h =>
    (show owner ⟨tid.id⟩ = owner tid by cases tid; rfl) ▸ hAl.tasks_owned tid.id _ hTidPos h
  cases hStep with
  | ret_done hAt => exact workerAllocInv_step_sameLen hAl hTidLt rfl rfl trivial
  | ret_seq_nil hAt | ret_restoreEnv hAt | ret_loopNext_nil hAt | ret_joinLoop hAt _ _ =>
    exact workerAllocInv_step_sameLen hAl hTidLt rfl rfl (fun f hf => hOwnAt hAt f (List.mem_cons_of_mem _ hf))
  | ret_seq_cons hAt =>
    have hO := hOwnAt hAt; have hE : EnvAllocsOwned N₀ (owner tid) allocOwner _ := hO _ List.mem_cons_self
    exact workerAllocInv_step_sameLen hAl hTidLt rfl rfl ⟨hE, fun f hf =>
      (List.mem_cons.mp hf).elim (fun e => e ▸ hE) (fun hm => hO f (List.mem_cons_of_mem _ hm))⟩
  | @ret_freeOnExit _ _ id _ _ hAt =>
    exact workerAllocInv_step_sameLen (sh' := { cs.shared with heap := cs.shared.heap.freeIfAlive id })
      hAl hTidLt rfl (freeIfAlive_length _ _) (fun f hf => hOwnAt hAt f (List.mem_cons_of_mem _ hf))
  | ret_loopNext_cons hAt =>
    have hO := hOwnAt hAt; have hE : EnvAllocsOwned N₀ (owner tid) allocOwner _ := hO _ List.mem_cons_self
    exact workerAllocInv_step_sameLen hAl hTidLt rfl rfl ⟨envAllocsOwned_set_val hE rfl, fun f hf =>
      (List.mem_cons.mp hf).elim (fun e => e ▸ hE) (fun hm => hO f (List.mem_cons_of_mem _ hm))⟩
  | step_nop hAt => exact workerAllocInv_step_sameLen hAl hTidLt rfl rfl (hOwnAt hAt).2
  | step_block hAt =>
    have hO := hOwnAt hAt
    exact workerAllocInv_step_sameLen hAl hTidLt rfl rfl (fun f hf => (List.mem_cons.mp hf).elim (fun e => e ▸ hO.1) (hO.2 f))
  | step_call_ok hAt _ _ hSc _ hCb =>
    have hw := hWfAt hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    have hSh1 := (evalIntExprList_rel_ok hw.1 (envValRel_refl _) hSc).1; subst hSh1
    simp only [cbSpec] at hCb; split at hCb
    · exact workerAllocInv_step_sameLen hAl hTidLt rfl (Except.ok.inj hCb ▸ applySpecWrites_length _ _ _ _ _) (hOwnAt hAt).2
    · cases hCb
  | step_copy hAt _ _ _ hCopy =>
    have hw := hWfAt hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    exact workerAllocInv_step_sameLen hAl hTidLt rfl (execCopyStmt_allocs_length hw.1 hCopy) (hOwnAt hAt).2
  | step_check_pass hAt hEv _ =>
    have hw := hWfAt hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    exact workerAllocInv_step_sameLen hAl hTidLt rfl (congrArg (fun h : Heap => h.allocs.length) (evalSyncCheck_preserves_nonSems hw.1 hEv).1) (hOwnAt hAt).2
  | step_let hAt hLets =>
    have hw := hWfAt hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    have hO := hOwnAt hAt
    obtain ⟨hSh1, e2, hE2, hEv2⟩ := evalLetExprBindings_rel_ok hw.1.1 hO.1 hLets
    have hEq2 := hEv2 cs.shared; rw [hLets, Except.ok.injEq, Prod.mk.injEq] at hEq2; subst hSh1; cases hEq2.1
    exact workerAllocInv_step_sameLen hAl hTidLt rfl rfl ⟨envAllocsOwned_applyLetEnv hE2 _ _, fun f hf =>
      (List.mem_cons.mp hf).elim (fun e => e ▸ hO.1) (hO.2 f)⟩
  | step_loop_serial hAt hMw hBnd hStp _ =>
    have hw := hWfAt hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    have h1 := (evalIntExpr_rel_ok hw.1.1.1.1 (envValRel_refl _) hMw).1; subst h1
    have h2 := (evalIntervalExpr_rel_ok hw.1.1.1.2 (envValRel_refl _) hBnd).1; subst h2
    have h3 := (evalOptIntExpr_rel_ok hw.1.1.2 (envValRel_refl _) hStp).1; subst h3
    have hO := hOwnAt hAt
    exact workerAllocInv_step_sameLen hAl hTidLt rfl rfl (fun f hf => (List.mem_cons.mp hf).elim (fun e => e ▸ hO.1) (hO.2 f))
  | step_loop_parallel hAt hMw hBnd hStp _ _ _ =>
    have hw := hWfAt hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    have h1 := (evalIntExpr_rel_ok hw.1.1.1.1 (envValRel_refl _) hMw).1; subst h1
    have h2 := (evalIntervalExpr_rel_ok hw.1.1.1.2 (envValRel_refl _) hBnd).1; subst h2
    have h3 := (evalOptIntExpr_rel_ok hw.1.1.2 (envValRel_refl _) hStp).1; subst h3
    exact workerAllocInv_step_spawn hAl hTidLt (hOwnAt hAt)
  | @step_allocate_ok _ _ _ _ _ _ _ _ _ elemSize rawDims _ _ _ _ _ hAt hEs hDs _ _ hAlStep =>
    have hw := hWfAt hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    have h1 := (evalIntExpr_rel_ok hw.1.1.1 (envValRel_refl _) hEs).1; subst h1
    have h2 := (evalDimExprs_rel_ok hw.1.1.2 (envValRel_refl _) hDs).1; subst h2
    have hRes := workerAllocInv_step_alloc (es := elemSize) (dims := dropTrailingBroadcasts rawDims) hInv hAl hTidLt hAt (hOwnAt hAt)
    simpa [hAlStep] using hRes
  | @step_makeBuffer_ok _ _ env k sym baseE? _ _ body _ baseVal? _ buf _ sh₂ _ hAt hEs hBase hDs hBld _ =>
    have hw := hWfAt hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    have hO := hOwnAt hAt
    have h1 := (evalOptIntExpr_rel_ok hw.1.1.1.2 (envValRel_refl _) hEs).1; subst h1
    have hBaseB : sh₂ = cs.shared ∧ ∀ bv, baseVal? = some bv → ValRel (φOwned N₀ (owner tid) allocOwner) bv bv := by
      cases baseE? with
      | none => exact ⟨hBase.2, fun _ h => by rw [hBase.1] at h; cases h⟩
      | some be =>
        obtain ⟨bv, hEv, hEq⟩ := hBase
        obtain ⟨hS, bv2, hVR, hEv2⟩ := evalExpr_rel_ok hw.1.1.1.1 hO.1 hEv
        have hEq2 := hEv2 cs.shared; rw [hEv, Except.ok.injEq, Prod.mk.injEq] at hEq2; cases hEq2.1
        exact ⟨hS, fun _ h => by rw [hEq, Option.some.injEq] at h; subst h; exact hVR⟩
    rcases hBaseB with ⟨rfl, hBV⟩
    have h3 := (evalDimExprs_rel_ok hw.1.1.2 (envValRel_refl _) hDs).1; subst h3
    have hBufRel : ValRel (φOwned N₀ (owner tid) allocOwner) (.buf buf) (.buf buf) := by
      refine ⟨rfl, rfl, rfl, ?_⟩
      unfold buildMakeBufferVal at hBld
      cases hBOpt : baseVal? with
      | none => rw [hBOpt] at hBld; cases hBld; trivial
      | some bv =>
        rw [hBOpt] at hBld; have hVR := hBV bv hBOpt
        cases bv with
        | int n =>
          by_cases hn : n = 0
          · subst hn; cases hBld; trivial
          · simp [hn] at hBld
        | ptr op =>
          cases op with
          | none => cases hBld; trivial
          | some p => simp only [Except.ok.injEq] at hBld; subst hBld; exact hVR.2
        | buf _ | task _ => simp at hBld
    exact workerAllocInv_step_sameLen hAl hTidLt rfl rfl ⟨envAllocsOwned_set_val hO.1 hBufRel, fun f hf =>
      (List.mem_cons.mp hf).elim (fun e => e ▸ hO.1) (hO.2 f)⟩
  | step_cloneBuffer hAt hLk =>
    have hO := hOwnAt hAt
    exact workerAllocInv_step_sameLen hAl hTidLt rfl rfl ⟨envAllocsOwned_set_buf_view hO.1 (fun _ h => h) (envAllocsOwned_lookupBuf hO.1 hLk),
      fun f hf => (List.mem_cons.mp hf).elim (fun e => e ▸ hO.1) (hO.2 f)⟩
  | step_cropBuffer hAt hLk hEv =>
    have hw := hWfAt hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    have h1 := (evalOptIntervalList_rel_ok hw.1.1 (envValRel_refl _) hEv).1; subst h1; have hO := hOwnAt hAt
    exact workerAllocInv_step_sameLen hAl hTidLt rfl rfl ⟨envAllocsOwned_set_buf_view hO.1 (cropBuffer_backing_alloc _ _) (envAllocsOwned_lookupBuf hO.1 hLk),
      fun f hf => (List.mem_cons.mp hf).elim (fun e => e ▸ hO.1) (hO.2 f)⟩
  | step_cropDim hAt hLk hEv =>
    have hw := hWfAt hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    have h1 := (evalIntervalExprWithDefault_rel_ok hw.1.1 (envValRel_refl _) hEv).1; subst h1; have hO := hOwnAt hAt
    exact workerAllocInv_step_sameLen hAl hTidLt rfl rfl ⟨envAllocsOwned_set_buf_view hO.1 (cropDim_backing_alloc _ _ _ _) (envAllocsOwned_lookupBuf hO.1 hLk),
      fun f hf => (List.mem_cons.mp hf).elim (fun e => e ▸ hO.1) (hO.2 f)⟩
  | step_sliceBuffer hAt hLk hEv =>
    have hw := hWfAt hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    have h1 := (evalOptIntExprList_rel_ok hw.1.1 (envValRel_refl _) hEv).1; subst h1; have hO := hOwnAt hAt
    exact workerAllocInv_step_sameLen hAl hTidLt rfl rfl ⟨envAllocsOwned_set_buf_view hO.1 (sliceBuffer_backing_alloc _ _) (envAllocsOwned_lookupBuf hO.1 hLk),
      fun f hf => (List.mem_cons.mp hf).elim (fun e => e ▸ hO.1) (hO.2 f)⟩
  | step_sliceDim hAt hLk hEv =>
    have hw := hWfAt hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    have h1 := (evalIntExpr_rel_ok hw.1.1 (envValRel_refl _) hEv).1; subst h1; have hO := hOwnAt hAt
    exact workerAllocInv_step_sameLen hAl hTidLt rfl rfl ⟨envAllocsOwned_set_buf_view hO.1 (sliceDim_backing_alloc _ _ _) (envAllocsOwned_lookupBuf hO.1 hLk),
      fun f hf => (List.mem_cons.mp hf).elim (fun e => e ▸ hO.1) (hO.2 f)⟩
  | step_transpose hAt hLk =>
    have hO := hOwnAt hAt
    exact workerAllocInv_step_sameLen hAl hTidLt rfl rfl ⟨envAllocsOwned_set_buf_view hO.1 (fun _ h => by simpa [BufferVal.transpose] using h) (envAllocsOwned_lookupBuf hO.1 hLk),
      fun f hf => (List.mem_cons.mp hf).elim (fun e => e ▸ hO.1) (hO.2 f)⟩

theorem traceOwned_preserves_workerAllocInv {opEnv : OpEnv} {N₀ : Nat}
    {owner ownerFin : TaskId → Nat} {allocOwner : AllocId → Nat}
    {steps : List (TaskId × Bool)} {cs₀ cs₁ : ConcState} {keys : List Nat}
    (hInv : ConcStepInv cs₀) (hAl : WorkerAllocInv N₀ owner allocOwner cs₀)
    (hNo0 : ∀ p ∈ steps, p.1 ≠ ⟨0⟩)
    (hTr : TraceOwned opEnv owner steps cs₀ cs₁ keys ownerFin) :
    ∃ allocOwnerFin, WorkerAllocInv N₀ ownerFin allocOwnerFin cs₁ := by
  induction hTr generalizing allocOwner with
  | nil _ _ => exact ⟨allocOwner, hAl⟩
  | cons hSt _ ih =>
    exact ih (noFailStep_preserves_stepInv hInv hSt)
      (noFailStep_preserves_workerAllocInv hInv hAl hSt (hNo0 _ List.mem_cons_self))
      (fun p hp => hNo0 p (List.mem_cons_of_mem _ hp))

theorem workerAllocInv_of_enter {N₀ : Nat} {owner : TaskId → Nat} {csEnter : ConcState}
    (hInv : ConcStepInv csEnter) (hN0 : csEnter.shared.heap.allocs.length = N₀)
    (hEmptyK : ∀ j ts, 1 ≤ j → csEnter.tasks[j]? = some ts → ts.kontOf = []) :
    WorkerAllocInv N₀ owner (fun _ => 0) csEnter := by
  refine ⟨by omega, fun j ts hj hAt => ?_⟩
  have hB := hInv.tasks_bound ts (List.mem_of_getElem? hAt)
  have hK := hEmptyK j ts hj hAt
  cases ts with
  | running _ _ k =>
    simp only [TaskStatus.kontOf] at hK; subst hK
    exact ⟨envAllocsOwned_of_bound (hN0 ▸ hB.1), fun _ h => by cases h⟩
  | returnOk k | unwindFail _ k =>
    simp only [TaskStatus.kontOf] at hK; subst hK; exact fun _ h => by cases h
  | done _ => trivial

/-! ### Section 2: Fresh-Semaphore Ownership (`OnlySemVars` & `WorkerOnlySemInv`) -/

/-- Variable `v` in `env` currently holds a buffer backed by a worker-owned fresh allocation
    `id ≥ N₀` with `allocOwner id = w`. -/
def IsFreshAllocVar (N₀ w : Nat) (allocOwner : AllocId → Nat) (env : Env) (v : Var) : Prop :=
  ∃ b id, env.lookupBuf v = some b ∧ b.backing = .alloc id ∧ N₀ ≤ id.id ∧ allocOwner id = w

def semPtrOnlyVar (S : Var → Prop) : Expr → Prop
  | .intrinsic .bufferAt (some (.var v) :: _) => S v
  | _ => False

def semArgsOnlyVars (S : Var → Prop) : List (Option Expr) → Prop
  | [] => True
  | some e :: _ :: rest => semPtrOnlyVar S e ∧ semArgsOnlyVars S rest
  | _ => False

def checkOnlySemVars (S : Var → Prop) (cond : Expr) : Prop :=
  isPureExpr cond = true ∨
  match cond with
  | .intrinsic .semaphoreInit [some e, _] => semPtrOnlyVar S e
  | .intrinsic .semaphoreWait args => semArgsOnlyVars S args
  | .intrinsic .semaphoreSignal args => semArgsOnlyVars S args
  | _ => False

mutual
/-- Syntactic predicate ensuring every semaphore intrinsic inside `s` only accesses semaphore
    tables bound in `S` or freshly allocated by an enclosing `.allocate` inside `s`. -/
def OnlySemVars (S : Var → Prop) : Stmt → Prop
  | .nop | .callStmt _ _ _ _ _ | .copyStmt _ _ _ _ _ _ => True
  | .check cond => checkOnlySemVars S cond
  | .block xs => OnlySemVarsList S xs
  | .letStmt lets body isCl _ _ =>
      isCl = false ∧ OnlySemVars (fun v => v ∉ lets.map Prod.fst ∧ S v) body
  | .loop sym _ _ _ body => OnlySemVars (fun v => v ≠ sym ∧ S v) body
  | .allocate sym _ _ _ body => OnlySemVars (fun v => v = sym ∨ S v) body
  | .makeBuffer sym _ _ _ body | .cloneBuffer sym _ body | .cropBuffer sym _ _ body
  | .cropDim sym _ _ _ body | .sliceBuffer sym _ _ body | .sliceDim sym _ _ _ body
  | .transpose sym _ _ body => OnlySemVars (fun v => v ≠ sym ∧ S v) body
  | .async _ _ _ => False

def OnlySemVarsList (S : Var → Prop) : List Stmt → Prop
  | [] => True
  | s :: rest => OnlySemVars S s ∧ OnlySemVarsList S rest
end

theorem semPtrOnlyVar_mono {S₁ S₂ : Var → Prop} (hImp : ∀ v, S₁ v → S₂ v) {e : Expr}
    (h : semPtrOnlyVar S₁ e) : semPtrOnlyVar S₂ e := by
  unfold semPtrOnlyVar at h ⊢; split at h
  · exact hImp _ h
  · exact False.elim h

theorem semArgsOnlyVars_mono {S₁ S₂ : Var → Prop} (hImp : ∀ v, S₁ v → S₂ v) :
    ∀ {args : List (Option Expr)}, semArgsOnlyVars S₁ args → semArgsOnlyVars S₂ args
  | [], _ => trivial
  | some _ :: _ :: _, h => ⟨semPtrOnlyVar_mono hImp h.1, semArgsOnlyVars_mono hImp h.2⟩
  | [none], h | [some _], h | none :: _ :: _, h => False.elim h

theorem checkOnlySemVars_mono {S₁ S₂ : Var → Prop} (hImp : ∀ v, S₁ v → S₂ v) {cond : Expr}
    (h : checkOnlySemVars S₁ cond) : checkOnlySemVars S₂ cond := by
  unfold checkOnlySemVars at h ⊢
  rcases h with hp | hS
  · exact Or.inl hp
  · right; split at hS
    · exact semPtrOnlyVar_mono hImp hS
    · exact semArgsOnlyVars_mono hImp hS
    · exact semArgsOnlyVars_mono hImp hS
    · exact False.elim hS

theorem onlySemVars_mono :
    (∀ s {S₁ S₂ : Var → Prop}, (∀ v, S₁ v → S₂ v) → OnlySemVars S₁ s → OnlySemVars S₂ s) ∧
    (∀ xs {S₁ S₂ : Var → Prop}, (∀ v, S₁ v → S₂ v) → OnlySemVarsList S₁ xs → OnlySemVarsList S₂ xs) := by
  suffices ∀ n,
      (∀ s, sizeOf s ≤ n → ∀ {S₁ S₂ : Var → Prop}, (∀ v, S₁ v → S₂ v) → OnlySemVars S₁ s → OnlySemVars S₂ s) ∧
      (∀ xs, sizeOf xs ≤ n → ∀ {S₁ S₂ : Var → Prop}, (∀ v, S₁ v → S₂ v) → OnlySemVarsList S₁ xs → OnlySemVarsList S₂ xs) from
    ⟨fun s => (this (sizeOf s)).1 s le_rfl, fun xs => (this (sizeOf xs)).2 xs le_rfl⟩
  intro n; induction n using Nat.strong_induction_on with
  | ind n ih =>
    constructor
    · intro s hle S₁ S₂ hImp h
      cases s with
      | nop | callStmt _ _ _ _ _ | copyStmt _ _ _ _ _ _ | async _ _ _ => exact h
      | check _ => exact checkOnlySemVars_mono hImp h
      | block xs => exact (ih _ (by simp at hle; omega)).2 xs le_rfl hImp h
      | letStmt lets body _ _ _ =>
        exact ⟨h.1, (ih _ (by simp at hle; omega)).1 body le_rfl (fun v hv => ⟨hv.1, hImp v hv.2⟩) h.2⟩
      | loop sym _ _ _ body | makeBuffer sym _ _ _ body | cloneBuffer sym _ body
      | cropBuffer sym _ _ body | cropDim sym _ _ _ body | sliceBuffer sym _ _ body
      | sliceDim sym _ _ _ body | transpose sym _ _ body =>
        exact (ih _ (by simp at hle; omega)).1 body le_rfl (fun v hv => ⟨hv.1, hImp v hv.2⟩) h
      | allocate sym _ _ _ body =>
        exact (ih _ (by simp at hle; omega)).1 body le_rfl (fun v hv => hv.imp_right (hImp v)) h
    · intro xs hle S₁ S₂ hImp h
      cases xs with
      | nil => trivial
      | cons s rest =>
        exact ⟨(ih _ (by simp at hle; omega)).1 s le_rfl hImp h.1,
          (ih _ (by simp at hle; omega)).2 rest le_rfl hImp h.2⟩

theorem onlySemVarsList_iff {S : Var → Prop} :
    ∀ {xs : List Stmt}, OnlySemVarsList S xs ↔ ∀ s ∈ xs, OnlySemVars S s
  | [] => ⟨(fun _ _ h => nomatch h), (fun _ => trivial)⟩
  | _ :: _ => by simp only [OnlySemVarsList, onlySemVarsList_iff, List.mem_cons, forall_eq_or_imp]

theorem onlySemVars_of_pureSeq :
    (∀ s {S : Var → Prop}, stmtIsPureSeq s = true → stmtHasNoClosures s = true → OnlySemVars S s) ∧
    (∀ xs {S : Var → Prop}, stmtListIsPureSeq xs = true → stmtListHasNoClosures xs = true → OnlySemVarsList S xs) := by
  suffices ∀ n,
      (∀ s, sizeOf s ≤ n → ∀ {S : Var → Prop}, stmtIsPureSeq s = true → stmtHasNoClosures s = true → OnlySemVars S s) ∧
      (∀ xs, sizeOf xs ≤ n → ∀ {S : Var → Prop}, stmtListIsPureSeq xs = true → stmtListHasNoClosures xs = true → OnlySemVarsList S xs) from
    ⟨fun s => (this (sizeOf s)).1 s le_rfl, fun xs => (this (sizeOf xs)).2 xs le_rfl⟩
  intro n; induction n using Nat.strong_induction_on with
  | ind n ih =>
    constructor
    · intro s hle S hP hNC
      cases s with
      | nop | callStmt _ _ _ _ _ | copyStmt _ _ _ _ _ _ => trivial
      | check _ => exact Or.inl hP
      | async _ _ _ => simp [stmtIsPureSeq] at hP
      | block xs => exact (ih _ (by simp at hle; omega)).2 xs le_rfl hP hNC
      | letStmt _ body _ _ _ =>
        simp only [stmtIsPureSeq, stmtHasNoClosures, Bool.and_eq_true, Bool.not_eq_true'] at hP hNC
        exact ⟨hNC.1, (ih _ (by simp at hle; omega)).1 body le_rfl hP.2 hNC.2⟩
      | loop _ _ _ _ body | allocate _ _ _ _ body | makeBuffer _ _ _ _ body
      | cropBuffer _ _ _ body | cropDim _ _ _ _ body | sliceBuffer _ _ _ body | sliceDim _ _ _ _ body =>
        simp only [stmtIsPureSeq, Bool.and_eq_true] at hP
        exact (ih _ (by simp at hle; omega)).1 body le_rfl hP.2 hNC
      | cloneBuffer _ _ body | transpose _ _ _ body =>
        exact (ih _ (by simp at hle; omega)).1 body le_rfl hP hNC
    · intro xs hle S hP hNC
      cases xs with
      | nil => trivial
      | cons s rest =>
        simp only [stmtListIsPureSeq, stmtListHasNoClosures, Bool.and_eq_true] at hP hNC
        exact ⟨(ih _ (by simp at hle; omega)).1 s le_rfl hP.1 hNC.1,
          (ih _ (by simp at hle; omega)).2 rest le_rfl hP.2 hNC.2⟩

private theorem evalPureExpr_bufferAt_backing {fnEnv : PureExprEnv} {env : Env}
    {v : Var} {idxEs : List (Option Expr)} {b : BufferVal} {p : BufPtr}
    (hLk : env.lookupBuf v = some b)
    (hEv : evalPureExpr fnEnv env (.intrinsic .bufferAt (some (.var v) :: idxEs)) = .ok (.ptr (some p))) :
    p.backing = b.backing := by
  unfold evalPureExpr at hEv
  simp only [evalExpr, hLk, bind, Except.bind, Except.map] at hEv
  cases hIdx : evalOptIntExprList fnEnv (fun _ => false) env {} idxEs with
  | error _ => rw [hIdx] at hEv; cases hEv
  | ok pr =>
    rcases pr with ⟨coords, _⟩; rw [hIdx] at hEv; dsimp only at hEv
    cases hAt : b.bufferAt coords with
    | none => rw [hAt] at hEv; cases hEv
    | some p' =>
      rw [hAt] at hEv; simp only [Except.ok.injEq, RuntimeVal.ptr.injEq, Option.some.injEq] at hEv
      subst hEv
      unfold BufferVal.bufferAt at hAt
      split at hAt
      · cases hAt
      · dsimp only at hAt; split at hAt
        · cases hAt
        · cases hAt; rfl

theorem checkOnlySemVars_ptrs_fresh {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {N₀ N w : Nat} {ao : AllocId → Nat} {env : Env} {cond : Expr} {ptrs : List BufPtr}
    (hSync : isSyncCheckExpr cond = true) (hB : EnvBound N env)
    (hOnly : checkOnlySemVars (IsFreshAllocVar N₀ w ao env) cond)
    (hRel : SyncCheckPtrsRel fnEnv td env cond ptrs) :
    ∀ p ∈ ptrs, ∃ id, p.backing = .alloc id ∧ N₀ ≤ id.id ∧ id.id < N ∧ ao id = w := by
  rcases hRel with ⟨_, rfl⟩ | ⟨semE, cntE?, ptr, rfl, hEvS, rfl⟩ | ⟨fn, args, pairs, hFn, rfl, hPairs, rfl⟩
  · intro _ h; cases h
  · intro p hp; simp only [List.mem_singleton] at hp; subst hp
    rcases hOnly with hP | hS
    · simp [isPureExpr, isPureIntrinsic] at hP
    · cases semE with
      | intrinsic ifn iargs =>
        cases ifn with
        | bufferAt =>
          cases iargs with
          | nil => exact False.elim hS
          | cons a0 idxEs =>
            cases a0 with
            | none => exact False.elim hS
            | some e0 =>
              cases e0 with
              | var v =>
                obtain ⟨b, id, hLk, hBk, hGe, hOwn⟩ := hS
                exact ⟨id, (evalPureExpr_bufferAt_backing hLk hEvS).trans hBk, hGe,
                  envBound_lookupBuf hB hLk id hBk, hOwn⟩
              | _ => exact False.elim hS
        | _ => exact False.elim hS
      | _ => exact False.elim hS
  · rcases hOnly with hP | hS
    · rcases hFn with rfl | rfl <;> simp [isPureExpr, isPureIntrinsic] at hP
    · have hArgS : semArgsOnlyVars (IsFreshAllocVar N₀ w ao env) args := by
        rcases hFn with rfl | rfl <;> exact hS
      have hPureArgs : isPureExprOptList args = true := by
        rcases hFn with rfl | rfl <;>
          simp only [isSyncCheckExpr, isPureExpr, isPureIntrinsic, isSemIntrinsic, Bool.false_and, Bool.false_or, Bool.true_and] at hSync <;>
          exact hSync
      have hAux : ∀ (n : Nat) (xs : List (Option Expr)) (ps : List (BufPtr × Int)),
          xs.length ≤ n →
          isPureExprOptList xs = true →
          semArgsOnlyVars (IsFreshAllocVar N₀ w ao env) xs →
          evalSemPairs fnEnv td env {} fn xs = .ok (ps, {}) →
          ∀ p ∈ ps.map Prod.fst, ∃ id, p.backing = .alloc id ∧ N₀ ≤ id.id ∧ id.id < N ∧ ao id = w := by
        intro n; induction n with
        | zero =>
          intro xs ps hLen _ _ hEv
          cases xs with
          | nil =>
            simp only [evalSemPairs, Except.ok.injEq, Prod.mk.injEq] at hEv
            rw [← hEv.1]; intro _ h; cases h
          | cons _ _ => simp at hLen
        | succ n ih =>
          intro xs ps hLen hPX hA hEv
          cases xs with
          | nil =>
            simp only [evalSemPairs, Except.ok.injEq, Prod.mk.injEq] at hEv
            rw [← hEv.1]; intro _ h; cases h
          | cons a rest =>
            cases a with
            | none => simp [evalSemPairs] at hEv
            | some e =>
              cases rest with
              | nil => simp [evalSemPairs] at hEv
              | cons cntE? tl =>
                simp only [isPureExprOptList, Bool.and_eq_true] at hPX
                obtain ⟨hPtrV, hRestA⟩ := hA
                cases e with
                | intrinsic ifn iargs =>
                  cases ifn with
                  | bufferAt =>
                    cases iargs with
                    | nil => exact False.elim hPtrV
                    | cons a0 idxEs =>
                      cases a0 with
                      | none => exact False.elim hPtrV
                      | some e0 =>
                        cases e0 with
                        | var v =>
                          obtain ⟨b, id, hLk, hBk, hGe, hOwn⟩ := hPtrV
                          have hIdLt : id.id < N := envBound_lookupBuf hB hLk id hBk
                          simp only [evalSemPairs, bind, Except.bind] at hEv
                          cases hE1 : evalExpr fnEnv td env {} (.intrinsic .bufferAt (some (.var v) :: idxEs)) with
                          | error _ => rw [hE1] at hEv; cases hEv
                          | ok pr1 =>
                            rcases pr1 with ⟨rv1, st1⟩; rw [hE1] at hEv; dsimp only at hEv
                            obtain ⟨hPureE1, rfl⟩ := (evalExpr_of_pure_ok_iff hPX.1).mp hE1
                            cases rv1 with
                            | int _ | buf _ | task _ => cases hEv
                            | ptr op =>
                              cases op with
                              | none => cases hEv
                              | some p0 =>
                                dsimp only at hEv
                                have hBk0 : p0.backing = b.backing := evalPureExpr_bufferAt_backing hLk hPureE1
                                have hFinish : ∀ (cnt : Int), isPureExprOptList tl = true →
                                    (do let (more, st₃) ← evalSemPairs fnEnv td env {} fn tl; Except.ok ((p0, cnt) :: more, st₃)) =
                                      Except.ok (ps, {}) →
                                    ∀ p ∈ ps.map Prod.fst, ∃ id', p.backing = .alloc id' ∧ N₀ ≤ id'.id ∧ id'.id < N ∧ ao id' = w := by
                                  intro cnt hPTl hR
                                  cases hM : evalSemPairs fnEnv td env {} fn tl with
                                  | error _ => simp only [bind, Except.bind, hM] at hR; cases hR
                                  | ok prM =>
                                    rcases prM with ⟨more, st3⟩; simp only [bind, Except.bind, hM, Except.ok.injEq, Prod.mk.injEq] at hR
                                    rcases hR with ⟨rfl, rfl⟩
                                    intro p hp; rcases List.mem_cons.mp hp with rfl | hTl
                                    · exact ⟨id, hBk0.trans hBk, hGe, hIdLt, hOwn⟩
                                    · exact ih tl more (by simp at hLen; omega) hPTl hRestA hM p hTl
                                cases cntE? with
                                | none =>
                                  dsimp only at hEv
                                  exact hFinish 1 (by simpa [isPureExprOptList] using hPX.2) (by simpa [bind, Except.bind] using hEv)
                                | some ce =>
                                  dsimp only at hEv
                                  have hPC := hPX.2; simp only [isPureExprOptList, Bool.and_eq_true] at hPC
                                  cases hC : evalExpr fnEnv td env {} ce with
                                  | error _ => rw [hC] at hEv; cases hEv
                                  | ok prC =>
                                    rcases prC with ⟨cv, st2⟩; rw [hC] at hEv; dsimp only at hEv
                                    obtain ⟨_, rfl⟩ := (evalExpr_of_pure_ok_iff hPC.1).mp hC
                                    cases cv with
                                    | int n => dsimp only at hEv; exact hFinish n hPC.2 (by simpa [bind, Except.bind] using hEv)
                                    | _ => cases hEv
                        | _ => exact False.elim hPtrV
                  | _ => exact False.elim hPtrV
                | _ => exact False.elim hPtrV
      exact hAux args.length args pairs le_rfl hPureArgs hArgS (hPairs {})

/-! #### Continuation & Task Lifting of `OnlySemVars` -/

def KontFrameOnlySemVars (N₀ w : Nat) (ao : AllocId → Nat) : KontFrame → Prop
  | .seq stmts e => ∀ s ∈ stmts, OnlySemVars (IsFreshAllocVar N₀ w ao e) s
  | .loopNext sym _ body e => OnlySemVars (fun v => v ≠ sym ∧ IsFreshAllocVar N₀ w ao e v) body
  | .restoreEnv _ | .freeOnExit _ _ | .joinLoop _ _ | .joinAsync _ _ => True

def TaskOnlySemVars (N₀ w : Nat) (ao : AllocId → Nat) : TaskStatus → Prop
  | .running s e k => OnlySemVars (IsFreshAllocVar N₀ w ao e) s ∧ ∀ f ∈ k, KontFrameOnlySemVars N₀ w ao f
  | .returnOk k | .unwindFail _ k => ∀ f ∈ k, KontFrameOnlySemVars N₀ w ao f
  | .done _ => True

/-- Every worker task `j ≥ 1` only touches fresh worker-owned semaphores (`id ≥ N₀`). -/
structure WorkerOnlySemInv (N₀ : Nat) (owner : TaskId → Nat) (allocOwner : AllocId → Nat)
    (cs : ConcState) : Prop where
  tasks_onlySem : ∀ j ts, 1 ≤ j → cs.tasks[j]? = some ts →
    TaskOnlySemVars N₀ (owner ⟨j⟩) allocOwner ts

theorem isFreshAllocVar_mono_agree {N₀ N w : Nat} {ao₁ ao₂ : AllocId → Nat} {e : Env}
    (hB : EnvBound N e) (hEq : ∀ id : AllocId, id.id < N → ao₂ id = ao₁ id) :
    ∀ v, IsFreshAllocVar N₀ w ao₁ e v → IsFreshAllocVar N₀ w ao₂ e v := by
  rintro v ⟨b, id, hLk, hBk, hGe, hOwn⟩
  exact ⟨b, id, hLk, hBk, hGe, (hEq id (envBound_lookupBuf hB hLk id hBk)).trans hOwn⟩

theorem kontFrameOnlySemVars_mono_agree {N₀ N T w : Nat} {ao₁ ao₂ : AllocId → Nat} {f : KontFrame}
    (hB : KontFrameBound N T f) (hEq : ∀ id : AllocId, id.id < N → ao₂ id = ao₁ id)
    (hO : KontFrameOnlySemVars N₀ w ao₁ f) : KontFrameOnlySemVars N₀ w ao₂ f := by
  cases f with
  | seq _ _ => exact fun s hs => onlySemVars_mono.1 s (isFreshAllocVar_mono_agree hB hEq) (hO s hs)
  | loopNext _ _ body _ =>
    exact onlySemVars_mono.1 body (fun v ⟨hNe, hF⟩ => ⟨hNe, isFreshAllocVar_mono_agree hB hEq v hF⟩) hO
  | restoreEnv _ | freeOnExit _ _ | joinLoop _ _ | joinAsync _ _ => trivial

theorem taskOnlySemVars_mono_agree {N₀ N T w : Nat} {ao₁ ao₂ : AllocId → Nat} {ts : TaskStatus}
    (hB : TaskBound N T ts) (hEq : ∀ id : AllocId, id.id < N → ao₂ id = ao₁ id)
    (hO : TaskOnlySemVars N₀ w ao₁ ts) : TaskOnlySemVars N₀ w ao₂ ts := by
  cases ts with
  | running s _ _ =>
    exact ⟨onlySemVars_mono.1 s (isFreshAllocVar_mono_agree hB.1 hEq) hO.1,
      fun f hf => kontFrameOnlySemVars_mono_agree (hB.2 f hf) hEq (hO.2 f hf)⟩
  | returnOk _ | unwindFail _ _ =>
    exact fun f hf => kontFrameOnlySemVars_mono_agree (hB f hf) hEq (hO f hf)
  | done _ => trivial

theorem evalLetExprBindings_preserves_notMem {fnEnv : PureExprEnv} {td : TaskId → Bool} :
    ∀ {lets : List (Var × Expr)} {e e' : Env} {st st' : RuntimeState},
      evalLetExprBindings fnEnv td e st lets = .ok (e', st') →
      ∀ v, v ∉ lets.map Prod.fst → e' v = e v
  | [], _, _, _, _, h, _, _ => by simp only [evalLetExprBindings, Except.ok.injEq, Prod.mk.injEq] at h; rw [← h.1]
  | (x, ex) :: rest, e, e', st, st', h, v, hNot => by
    simp only [List.map_cons, List.mem_cons, not_or] at hNot
    simp only [evalLetExprBindings, bind, Except.bind] at h
    cases hEv : evalExpr fnEnv td e st ex with
    | error _ => rw [hEv] at h; cases h
    | ok pr =>
      rcases pr with ⟨rv, st1⟩; rw [hEv] at h; dsimp only at h
      exact (evalLetExprBindings_preserves_notMem h v hNot.2).trans (Env.set_ne e rv hNot.1)

/-- Single-step preservation of `TaskOnlySemVars` on the stepping task `tid` and any newly
    spawned child tasks (reused by both `WorkerOnlySemInv` and `WorkerStageInv`). -/
theorem noFailStep_preserves_taskOnlySemVars {opEnv : OpEnv} {N₀ : Nat}
    {w : Nat} {ao : AllocId → Nat} {tid : TaskId} {isPar : Bool} {cs cs' : ConcState} {ts : TaskStatus}
    (hInv : ConcStepInv cs) (hN0 : N₀ ≤ cs.shared.heap.allocs.length)
    (hAt : cs.tasks[tid.id]? = some ts) (hTS : TaskOnlySemVars N₀ w ao ts)
    (hStep : NoFailStep opEnv tid isPar cs cs') :
    let ao' := updateAllocOwner ao w cs.shared.heap.allocs.length cs'.shared.heap.allocs.length
    (∀ ts', cs'.tasks[tid.id]? = some ts' → TaskOnlySemVars N₀ w ao' ts') ∧
    (∀ j ts', cs.tasks.length ≤ j → cs'.tasks[j]? = some ts' → TaskOnlySemVars N₀ w ao' ts') := by
  have hTidLt : tid.id < cs.tasks.length := noFailStep_tid_lt hStep
  have hB := hInv.tasks_bound ts (List.mem_of_getElem? hAt)
  have hWf := hInv.wf ts (List.mem_of_getElem? hAt)
  have hSameLen : ∀ {ts' : TaskStatus} {sh' : RuntimeState},
      cs' = { cs.setTask tid ts' with shared := sh' } →
      sh'.heap.allocs.length = cs.shared.heap.allocs.length →
      TaskOnlySemVars N₀ w ao ts' →
      let ao' := updateAllocOwner ao w cs.shared.heap.allocs.length cs'.shared.heap.allocs.length
      (∀ t', cs'.tasks[tid.id]? = some t' → TaskOnlySemVars N₀ w ao' t') ∧
      (∀ j t', cs.tasks.length ≤ j → cs'.tasks[j]? = some t' → TaskOnlySemVars N₀ w ao' t') := by
    intro ts' sh' hEq hShLen hT'
    have hAoEq : updateAllocOwner ao w cs.shared.heap.allocs.length cs'.shared.heap.allocs.length = ao := by
      funext id; rw [hEq]; simp only [updateAllocOwner, hShLen, show ¬ (cs.shared.heap.allocs.length ≤ id.id ∧ id.id < cs.shared.heap.allocs.length) by omega, ↓reduceIte]
    rw [hAoEq]
    refine ⟨fun t' ht' => ?_, fun j t' hGe ht' => ?_⟩
    · rw [hEq] at ht'; simp only [ConcState.setTask, List.getElem?_set_self hTidLt, Option.some.injEq] at ht'
      exact ht' ▸ hT'
    · have hLt := (List.getElem?_eq_some_iff.mp ht').1; rw [hEq] at hLt; simp [ConcState.setTask] at hLt; omega
  have hSetEnv : ∀ {env : Env} {sym : Var} {rv : RuntimeVal} {body : Stmt} {k : List KontFrame},
      OnlySemVars (fun v => v ≠ sym ∧ IsFreshAllocVar N₀ w ao env v) body →
      (∀ f ∈ k, KontFrameOnlySemVars N₀ w ao f) →
      TaskOnlySemVars N₀ w ao (.running body (env.set sym rv) (.restoreEnv env :: k)) := by
    intro env sym rv body k hBody hK
    refine ⟨onlySemVars_mono.1 body (fun v ⟨hNe, b, id, hLk, hBk, hGe, hOwn⟩ =>
      ⟨b, id, by simp only [Env.lookupBuf, Env.set_ne env rv hNe]; exact hLk, hBk, hGe, hOwn⟩) hBody,
      fun f hf => (List.mem_cons.mp hf).elim (fun e => e ▸ trivial) (hK f)⟩
  cases hStep with
  | ret_done hA => rw [hA, Option.some.injEq] at hAt; subst hAt; exact hSameLen rfl rfl trivial
  | ret_seq_nil hA | ret_restoreEnv hA | ret_loopNext_nil hA | ret_joinLoop hA _ _ =>
    rw [hA, Option.some.injEq] at hAt; subst hAt
    exact hSameLen rfl rfl (fun f hf => hTS f (List.mem_cons_of_mem _ hf))
  | ret_seq_cons hA =>
    rw [hA, Option.some.injEq] at hAt; subst hAt
    have hSeq : ∀ s ∈ _ :: _, OnlySemVars (IsFreshAllocVar N₀ w ao _) s := hTS _ List.mem_cons_self
    exact hSameLen rfl rfl ⟨hSeq _ List.mem_cons_self, fun f hf =>
      (List.mem_cons.mp hf).elim
        (fun e => e ▸ fun s hs => hSeq s (List.mem_cons_of_mem _ hs))
        (fun hm => hTS f (List.mem_cons_of_mem _ hm))⟩
  | @ret_freeOnExit _ _ id _ _ hA =>
    rw [hA, Option.some.injEq] at hAt; subst hAt
    exact hSameLen (sh' := { cs.shared with heap := cs.shared.heap.freeIfAlive id })
      rfl (freeIfAlive_length _ _) (fun f hf => hTS f (List.mem_cons_of_mem _ hf))
  | ret_loopNext_cons hA =>
    rw [hA, Option.some.injEq] at hAt; subst hAt
    have hLN : OnlySemVars (fun v => v ≠ _ ∧ IsFreshAllocVar N₀ w ao _ v) _ := hTS _ List.mem_cons_self
    exact hSameLen rfl rfl
      ⟨onlySemVars_mono.1 _ (fun v ⟨hNe, b, id, hLk, hBk, hGe, hOwn⟩ =>
        ⟨b, id, by simp only [Env.lookupBuf, Env.set_ne _ _ hNe]; exact hLk, hBk, hGe, hOwn⟩) hLN,
       fun f hf => (List.mem_cons.mp hf).elim (fun e => e ▸ hLN) (fun hm => hTS f (List.mem_cons_of_mem _ hm))⟩
  | step_nop hA => rw [hA, Option.some.injEq] at hAt; subst hAt; exact hSameLen rfl rfl hTS.2
  | step_block hA =>
    rw [hA, Option.some.injEq] at hAt; subst hAt
    exact hSameLen rfl rfl (fun f hf =>
      (List.mem_cons.mp hf).elim (fun e => e ▸ onlySemVarsList_iff.mp hTS.1) (hTS.2 f))
  | step_call_ok hA _ _ hSc _ hCb =>
    rw [hA, Option.some.injEq] at hAt; subst hAt
    simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hWf
    have hSh1 := (evalIntExprList_rel_ok hWf.1 (envValRel_refl _) hSc).1; subst hSh1
    simp only [cbSpec] at hCb; split at hCb
    · exact hSameLen rfl (Except.ok.inj hCb ▸ applySpecWrites_length _ _ _ _ _) hTS.2
    · cases hCb
  | step_copy hA _ _ _ hCopy =>
    rw [hA, Option.some.injEq] at hAt; subst hAt
    simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hWf
    exact hSameLen rfl (execCopyStmt_allocs_length hWf.1 hCopy) hTS.2
  | step_check_pass hA hEv _ =>
    rw [hA, Option.some.injEq] at hAt; subst hAt
    simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hWf
    exact hSameLen rfl (congrArg (fun h : Heap => h.allocs.length) (evalSyncCheck_preserves_nonSems hWf.1 hEv).1) hTS.2
  | step_let hA hLets =>
    rw [hA, Option.some.injEq] at hAt; subst hAt
    simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hWf
    have hSh1 := (evalLetExprBindings_rel_ok hWf.1.1 (envValRel_refl _) hLets).1; subst hSh1
    rcases hTS with ⟨⟨hNoCl, hBody⟩, hK⟩; subst hNoCl
    refine hSameLen rfl rfl ⟨onlySemVars_mono.1 _ (fun v ⟨hNot, b, id, hLk, hBk, hGe, hOwn⟩ => ?_) hBody,
      fun f hf => (List.mem_cons.mp hf).elim (fun e => e ▸ trivial) (hK f)⟩
    refine ⟨b, id, ?_, hBk, hGe, hOwn⟩
    simp only [applyLetEnv, Bool.false_eq_true, ↓reduceIte, Env.lookupBuf,
      evalLetExprBindings_preserves_notMem hLets v hNot]
    exact hLk
  | step_loop_serial hA hMw hBnd hStp _ =>
    rw [hA, Option.some.injEq] at hAt; subst hAt
    simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hWf
    have h1 := (evalIntExpr_rel_ok hWf.1.1.1.1 (envValRel_refl _) hMw).1; subst h1
    have h2 := (evalIntervalExpr_rel_ok hWf.1.1.1.2 (envValRel_refl _) hBnd).1; subst h2
    have h3 := (evalOptIntExpr_rel_ok hWf.1.1.2 (envValRel_refl _) hStp).1; subst h3
    exact hSameLen rfl rfl (fun f hf => (List.mem_cons.mp hf).elim (fun e => e ▸ hTS.1) (hTS.2 f))
  | @step_loop_parallel _ _ env k sym _ _ _ body _ _ _ iters _ _ _ hA hMw hBnd hStp _ _ _ =>
    rw [hA, Option.some.injEq] at hAt; subst hAt
    simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hWf
    have h1 := (evalIntExpr_rel_ok hWf.1.1.1.1 (envValRel_refl _) hMw).1; subst h1
    have h2 := (evalIntervalExpr_rel_ok hWf.1.1.1.2 (envValRel_refl _) hBnd).1; subst h2
    have h3 := (evalOptIntExpr_rel_ok hWf.1.1.2 (envValRel_refl _) hStp).1; subst h3
    have hAoEq : updateAllocOwner ao w cs.shared.heap.allocs.length
        (spawnParallelLoop cs cs.shared tid env k sym body iters).shared.heap.allocs.length = ao := by
      funext id; simp only [spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask, updateAllocOwner,
        show ¬ (cs.shared.heap.allocs.length ≤ id.id ∧ id.id < cs.shared.heap.allocs.length) by omega, ↓reduceIte]
    rw [hAoEq]
    refine ⟨fun t' ht' => ?_, fun j t' hGe ht' => ?_⟩
    · simp only [spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask] at ht'
      rw [List.getElem?_set_self (by simp; omega), Option.some.injEq] at ht'; subst ht'
      exact fun f hf => (List.mem_cons.mp hf).elim (fun e => e ▸ trivial) (hTS.2 f)
    · simp only [spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask] at ht'
      rw [List.getElem?_set_ne (by omega : tid.id ≠ j), List.getElem?_append_right hGe, List.getElem?_map] at ht'
      cases hr : iters[j - cs.tasks.length]? with
      | none => rw [hr] at ht'; cases ht'
      | some iv =>
        rw [hr, Option.map_some, Option.some.injEq] at ht'; subst ht'
        have hInit : initWorkerTask env body (some sym) = (body, env) := by
          have hBodyS := hTS.1
          cases body with
          | letStmt _ _ isCl _ _ => simp only [OnlySemVars] at hBodyS; rcases hBodyS with ⟨rfl, _⟩; rfl
          | _ => rfl
        rw [hInit]
        exact ⟨onlySemVars_mono.1 body (fun v ⟨hNe, b, id, hLk, hBk, hGe', hOwn⟩ =>
          ⟨b, id, by simp only [Env.lookupBuf, Env.set_ne env _ hNe]; exact hLk, hBk, hGe', hOwn⟩) hTS.1,
          fun _ h => by cases h⟩
  | @step_allocate_ok _ _ env k sym _ _ _ body elemSize rawDims _ _ _ _ _ hA hEs hDs _ _ hAlStep =>
    rw [hA, Option.some.injEq] at hAt; subst hAt
    simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hWf
    have h1 := (evalIntExpr_rel_ok hWf.1.1.1 (envValRel_refl _) hEs).1; subst h1
    have h2 := (evalDimExprs_rel_ok hWf.1.1.2 (envValRel_refl _) hDs).1; subst h2
    simp only [Heap.alloc, Prod.mk.injEq] at hAlStep; rcases hAlStep with ⟨rfl, rfl, rfl⟩
    set ao' := updateAllocOwner ao w cs.shared.heap.allocs.length (cs.shared.heap.allocs.length + 1)
    have hOldAo' : ∀ id : AllocId, id.id < cs.shared.heap.allocs.length → ao' id = ao id := fun id hLt => by
      simp only [ao', updateAllocOwner, show ¬ (cs.shared.heap.allocs.length ≤ id.id ∧ id.id < cs.shared.heap.allocs.length + 1) by omega, ↓reduceIte]
    have hNewAo : ao' ⟨cs.shared.heap.allocs.length⟩ = w := by simp [ao', updateAllocOwner]
    let newBuf : BufferVal :=
      { backing := .alloc ⟨cs.shared.heap.allocs.length⟩, elemSize := elemSize,
        dims := dropTrailingBroadcasts rawDims, coordMap := CoordMap.identity (dropTrailingBroadcasts rawDims).length }
    refine ⟨fun t' ht' => ?_, fun j t' hGe ht' => ?_⟩
    · simp only [ConcState.setTask, List.getElem?_set_self hTidLt, Option.some.injEq] at ht'; subst ht'
      simp only [List.length_append, List.length_singleton]
      refine ⟨onlySemVars_mono.1 body (fun v hv => ?_) hTS.1, fun f hf =>
        (List.mem_cons.mp hf).elim (fun e => e ▸ trivial) (fun hf' => kontFrameOnlySemVars_mono_agree (hB.2 f hf') hOldAo' (hTS.2 f hf'))⟩
      rcases hv with rfl | hOld
      · exact ⟨newBuf, ⟨cs.shared.heap.allocs.length⟩, by simp [Env.lookupBuf, Env.set_same, RuntimeVal.asBuf?, newBuf], rfl, hN0, hNewAo⟩
      · by_cases hEq : v = sym
        · subst hEq
          exact ⟨newBuf, ⟨cs.shared.heap.allocs.length⟩, by simp [Env.lookupBuf, Env.set_same, RuntimeVal.asBuf?, newBuf], rfl, hN0, hNewAo⟩
        · obtain ⟨b, id, hLk, hBk, hGe', hOwn⟩ := isFreshAllocVar_mono_agree hB.1 hOldAo' v hOld
          exact ⟨b, id, by simp only [Env.lookupBuf, Env.set_ne env _ hEq]; exact hLk, hBk, hGe', hOwn⟩
    · have hLt := (List.getElem?_eq_some_iff.mp ht').1; simp [ConcState.setTask] at hLt; omega
  | @step_makeBuffer_ok _ _ _ _ _ baseE? _ _ _ _ _ _ _ _ sh₂ _ hA hEs hBase hDs _ _ =>
    rw [hA, Option.some.injEq] at hAt; subst hAt
    simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hWf
    have h1 := (evalOptIntExpr_rel_ok hWf.1.1.1.2 (envValRel_refl _) hEs).1; subst h1
    have h2 : sh₂ = cs.shared := by
      cases baseE? with
      | none => exact hBase.2
      | some be => obtain ⟨_, hEv, _⟩ := hBase; exact (evalExpr_rel_ok hWf.1.1.1.1 (envValRel_refl _) hEv).1
    subst h2
    have h3 := (evalDimExprs_rel_ok hWf.1.1.2 (envValRel_refl _) hDs).1; subst h3
    exact hSameLen rfl rfl (hSetEnv hTS.1 hTS.2)
  | step_cloneBuffer hA _ | step_transpose hA _ =>
    rw [hA, Option.some.injEq] at hAt; subst hAt; exact hSameLen rfl rfl (hSetEnv hTS.1 hTS.2)
  | step_cropBuffer hA _ hEv =>
    rw [hA, Option.some.injEq] at hAt; subst hAt
    simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hWf
    have h1 := (evalOptIntervalList_rel_ok hWf.1.1 (envValRel_refl _) hEv).1; subst h1
    exact hSameLen rfl rfl (hSetEnv hTS.1 hTS.2)
  | step_cropDim hA _ hEv =>
    rw [hA, Option.some.injEq] at hAt; subst hAt
    simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hWf
    have h1 := (evalIntervalExprWithDefault_rel_ok hWf.1.1 (envValRel_refl _) hEv).1; subst h1
    exact hSameLen rfl rfl (hSetEnv hTS.1 hTS.2)
  | step_sliceBuffer hA _ hEv =>
    rw [hA, Option.some.injEq] at hAt; subst hAt
    simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hWf
    have h1 := (evalOptIntExprList_rel_ok hWf.1.1 (envValRel_refl _) hEv).1; subst h1
    exact hSameLen rfl rfl (hSetEnv hTS.1 hTS.2)
  | step_sliceDim hA _ hEv =>
    rw [hA, Option.some.injEq] at hAt; subst hAt
    simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hWf
    have h1 := (evalIntExpr_rel_ok hWf.1.1 (envValRel_refl _) hEv).1; subst h1
    exact hSameLen rfl rfl (hSetEnv hTS.1 hTS.2)

theorem noFailStep_preserves_workerOnlySemInv {opEnv : OpEnv} {N₀ : Nat}
    {owner : TaskId → Nat} {ao : AllocId → Nat}
    {tid : TaskId} {isPar : Bool} {cs cs' : ConcState}
    (hInv : ConcStepInv cs) (hN0 : N₀ ≤ cs.shared.heap.allocs.length)
    (hOS : WorkerOnlySemInv N₀ owner ao cs)
    (hStep : NoFailStep opEnv tid isPar cs cs') (hNe0 : tid ≠ ⟨0⟩) :
    WorkerOnlySemInv N₀
      (updateOwner owner tid cs.tasks.length cs'.tasks.length)
      (updateAllocOwner ao (owner tid) cs.shared.heap.allocs.length cs'.shared.heap.allocs.length)
      cs' := by
  have hTidLt : tid.id < cs.tasks.length := noFailStep_tid_lt hStep
  have hTidPos : 1 ≤ tid.id := by have : tid.id ≠ 0 := fun h => hNe0 (by cases tid; simp_all); omega
  obtain ⟨ts0, hAt0⟩ : ∃ ts0, cs.tasks[tid.id]? = some ts0 := ⟨_, List.getElem?_eq_getElem hTidLt⟩
  have hOS0 : TaskOnlySemVars N₀ (owner tid) ao ts0 :=
    (show owner ⟨tid.id⟩ = owner tid by cases tid; rfl) ▸ hOS.tasks_onlySem tid.id ts0 hTidPos hAt0
  obtain ⟨hSelf, hNew⟩ := noFailStep_preserves_taskOnlySemVars hInv hN0 hAt0 hOS0 hStep
  have hOldAo : ∀ id : AllocId, id.id < cs.shared.heap.allocs.length →
      updateAllocOwner ao (owner tid) cs.shared.heap.allocs.length cs'.shared.heap.allocs.length id = ao id := fun id hLt => by
    simp only [updateAllocOwner, show ¬ (cs.shared.heap.allocs.length ≤ id.id ∧ id.id < cs'.shared.heap.allocs.length) by omega, ↓reduceIte]
  refine ⟨fun j ts hj hAt => ?_⟩
  by_cases hjEq : j = tid.id
  · subst hjEq
    have hOwnSelf : updateOwner owner tid cs.tasks.length cs'.tasks.length ⟨tid.id⟩ = owner tid := by
      simp only [updateOwner, show ¬ (cs.tasks.length ≤ tid.id ∧ tid.id < cs'.tasks.length) by omega, ↓reduceIte]
    rw [hOwnSelf]; exact hSelf ts hAt
  · by_cases hOld : j < cs.tasks.length
    · have hOwnOld : updateOwner owner tid cs.tasks.length cs'.tasks.length ⟨j⟩ = owner ⟨j⟩ := by
        simp only [updateOwner, show ¬ (cs.tasks.length ≤ j ∧ j < cs'.tasks.length) by omega, ↓reduceIte]
      rw [hOwnOld]
      have hAtOld : cs.tasks[j]? = some ts := by rw [← noFailStep_other_task hStep hjEq hOld]; exact hAt
      exact taskOnlySemVars_mono_agree (hInv.tasks_bound ts (List.mem_of_getElem? hAtOld)) hOldAo
        (hOS.tasks_onlySem j ts hj hAtOld)
    · have hJLt := (List.getElem?_eq_some_iff.mp hAt).1
      have hOwnNew : updateOwner owner tid cs.tasks.length cs'.tasks.length ⟨j⟩ = owner tid := by
        simp only [updateOwner, show cs.tasks.length ≤ j ∧ j < cs'.tasks.length from ⟨by omega, hJLt⟩, and_self, ↓reduceIte]
      rw [hOwnNew]; exact hNew j ts (by omega) hAt

theorem traceOwned_preserves_workerAllocAndOnlySemInv {opEnv : OpEnv} {N₀ : Nat}
    {owner ownerFin : TaskId → Nat} {ao : AllocId → Nat}
    {steps : List (TaskId × Bool)} {cs₀ cs₁ : ConcState} {keys : List Nat}
    (hInv : ConcStepInv cs₀) (hAl : WorkerAllocInv N₀ owner ao cs₀)
    (hOS : WorkerOnlySemInv N₀ owner ao cs₀)
    (hNo0 : ∀ p ∈ steps, p.1 ≠ ⟨0⟩)
    (hTr : TraceOwned opEnv owner steps cs₀ cs₁ keys ownerFin) :
    ∃ aoFin, WorkerAllocInv N₀ ownerFin aoFin cs₁ ∧ WorkerOnlySemInv N₀ ownerFin aoFin cs₁ := by
  induction hTr generalizing ao with
  | nil _ _ => exact ⟨ao, hAl, hOS⟩
  | cons hSt _ ih =>
    have hNe0 := hNo0 _ List.mem_cons_self
    exact ih (noFailStep_preserves_stepInv hInv hSt)
      (noFailStep_preserves_workerAllocInv hInv hAl hSt hNe0)
      (noFailStep_preserves_workerOnlySemInv hInv hAl.n0_le hOS hSt hNe0)
      (fun p hp => hNo0 p (List.mem_cons_of_mem _ hp))

theorem sem_disj_of_fresh_ptrs {N₀ N_A N_B w₁ w₂ : Nat} {aoA : AllocId → Nat}
    {ptrs₁ ptrs₂ : List BufPtr} (hNe : w₁ ≠ w₂)
    (hP1 : ∀ p ∈ ptrs₁, ∃ id, p.backing = .alloc id ∧ N₀ ≤ id.id ∧ id.id < N_A ∧ aoA id = w₁)
    (hP2 : ∀ p ∈ ptrs₂, ∃ id, p.backing = .alloc id ∧ N₀ ≤ id.id ∧
      updateAllocOwner aoA w₁ N_A N_B id = w₂) :
    ∀ p ∈ ptrs₁, p ∉ ptrs₂ := by
  intro p hp1 hp2
  obtain ⟨id1, hBk1, _, hLt1, hOwn1⟩ := hP1 p hp1
  obtain ⟨id2, hBk2, _, hOwn2⟩ := hP2 p hp2
  rw [hBk1, BufBacking.alloc.injEq] at hBk2; subst id2
  simp only [updateAllocOwner, show ¬ (N_A ≤ id1.id ∧ id1.id < N_B) by omega, ↓reduceIte] at hOwn2
  exact hNe (hOwn1.symm.trans hOwn2)

/-! ### Section 3: `StepFootprintOwned`, `stepDisjoint_of_outer_disj`, & `CallReadLocality` -/

/-- Ownership & bounds metadata tying a `StepFootprint` to its owning worker `w`. -/
structure StepFootprintOwned (N₀ w : Nat) (ao : AllocId → Nat) (N : Nat)
    (cs : ConcState) (tid : TaskId) (fp : StepFootprint) : Prop where
  l_lt : ∀ id, fp.L id → id.id < N
  l_owned : ∀ id, fp.L id → id.id < N₀ ∨ ao id = w
  r_sub_l : ∀ id key, fp.R (id, key) → fp.L id
  w_sub_l : ∀ id key, fp.W (id, key) → fp.L id
  free_ok : ∀ id, fp.freed? = some id → N₀ ≤ id.id ∧ id.id < N ∧ ao id = w
  join_ok : ∀ c ∈ fp.joinChildren, ∃ ch sv k, cs.tasks[tid.id]? = some (.returnOk (.joinLoop ch sv :: k)) ∧ c ∈ ch

theorem stepFootprintOwned_empty {N₀ w N : Nat} {ao : AllocId → Nat} {cs : ConcState} {tid : TaskId}
    {ptrs : List BufPtr} :
    StepFootprintOwned N₀ w ao N cs tid { StepFootprint.empty with semPtrs := ptrs } where
  l_lt _ h := False.elim h
  l_owned _ h := False.elim h
  r_sub_l _ _ h := False.elim h
  w_sub_l _ _ h := False.elim h
  free_ok _ h := by cases h
  join_ok _ h := by cases h

theorem stepFootprintOwned_other {N₀ w : Nat} {owner : TaskId → Nat} {ao : AllocId → Nat}
    {cs : ConcState} {tid : TaskId} {fp : StepFootprint}
    (hInv : ConcStepInv cs) (hAl : WorkerAllocInv N₀ owner ao cs)
    (hTidPos : 1 ≤ tid.id) (hOwn : owner tid = w)
    (hL : ∀ id, ¬ fp.L id) (hRW : ∀ p, ¬ fp.R p ∧ ¬ fp.W p)
    (hFree : ∀ id, fp.freed? = some id → ∃ sv k, cs.tasks[tid.id]? = some (.returnOk (.freeOnExit id sv :: k)))
    (hJoin : ∀ c ∈ fp.joinChildren, ∃ ch sv k, cs.tasks[tid.id]? = some (.returnOk (.joinLoop ch sv :: k)) ∧ c ∈ ch) :
    StepFootprintOwned N₀ w ao cs.shared.heap.allocs.length cs tid fp where
  l_lt id h := False.elim (hL id h)
  l_owned id h := False.elim (hL id h)
  r_sub_l id key h := False.elim ((hRW (id, key)).1 h)
  w_sub_l id key h := False.elim ((hRW (id, key)).2 h)
  free_ok id hf := by
    obtain ⟨sv, k, hAtF⟩ := hFree id hf
    have hB := hInv.tasks_bound _ (List.mem_of_getElem? hAtF) (.freeOnExit id sv) List.mem_cons_self
    have hO := hAl.tasks_owned tid.id _ hTidPos hAtF (.freeOnExit id sv) List.mem_cons_self
    have hEqW : owner ⟨tid.id⟩ = w := by simpa [show TaskId.mk tid.id = tid by cases tid; rfl] using hOwn
    exact ⟨hO.1, hB.1, hEqW ▸ hO.2.1⟩
  join_ok := hJoin

/-- Reduces all 15 fields of `StepDisjoint` to outer-only (`id.id < N₀`) R/W disjointness and
    semaphore disjointness. -/
theorem stepDisjoint_of_outer_disj {opEnv : OpEnv} {N₀ T₀ : Nat}
    {ownerA : TaskId → Nat} {aoA : AllocId → Nat}
    {tid₁ tid₂ : TaskId} {isPar₁ isPar₂ : Bool} {csA csB csC : ConcState}
    {fp₁ fp₂ : StepFootprint}
    (hInvA : ConcStepInv csA) (hSpA : WorkerSpawnInv T₀ ownerA csA) (hAlA : WorkerAllocInv N₀ ownerA aoA csA)
    (hT1Ne0 : tid₁ ≠ ⟨0⟩) (hT2Ne0 : tid₂ ≠ ⟨0⟩)
    (hStep1 : NoFailStep opEnv tid₁ isPar₁ csA csB) (hStep2 : NoFailStep opEnv tid₂ isPar₂ csB csC)
    (hGt : ownerA tid₁ > updateOwner ownerA tid₁ csA.tasks.length csB.tasks.length tid₂)
    (hOwn1 : StepFootprintOwned N₀ (ownerA tid₁) aoA csA.shared.heap.allocs.length csA tid₁ fp₁)
    (hOwn2 : StepFootprintOwned N₀ (updateOwner ownerA tid₁ csA.tasks.length csB.tasks.length tid₂)
      (updateAllocOwner aoA (ownerA tid₁) csA.shared.heap.allocs.length csB.shared.heap.allocs.length)
      csB.shared.heap.allocs.length csB tid₂ fp₂)
    (hOuterRW1 : ∀ id key, id.id < N₀ → fp₁.W (id, key) → ¬ fp₂.R (id, key) ∧ ¬ fp₂.W (id, key))
    (hOuterRW2 : ∀ id key, id.id < N₀ → fp₂.W (id, key) → ¬ fp₁.R (id, key) ∧ ¬ fp₁.W (id, key))
    (hSemDisj : ∀ p ∈ fp₁.semPtrs, p ∉ fp₂.semPtrs) :
    StepDisjoint csA tid₁ tid₂ fp₁ fp₂ := by
  have hInvB := noFailStep_preserves_stepInv hInvA hStep1
  have hSpB := noFailStep_preserves_workerSpawnInv hInvA hSpA hStep1 hT1Ne0
  have hT1Lt := noFailStep_tid_lt hStep1
  have hT2LtB := noFailStep_tid_lt hStep2
  have hT1Pos : 1 ≤ tid₁.id := by have : tid₁.id ≠ 0 := fun h => hT1Ne0 (by cases tid₁; simp_all); omega
  have hT2Pos : 1 ≤ tid₂.id := by have : tid₂.id ≠ 0 := fun h => hT2Ne0 (by cases tid₂; simp_all); omega
  set ownerB := updateOwner ownerA tid₁ csA.tasks.length csB.tasks.length
  set aoB := updateAllocOwner aoA (ownerA tid₁) csA.shared.heap.allocs.length csB.shared.heap.allocs.length
  have hT2Old : tid₂.id < csA.tasks.length := by
    by_contra hGe
    have hEq : ownerB tid₂ = ownerA tid₁ := by
      simp only [ownerB, updateOwner, show csA.tasks.length ≤ tid₂.id ∧ tid₂.id < csB.tasks.length from ⟨by omega, hT2LtB⟩, and_self, ↓reduceIte]
    omega
  have hOA2 : ownerA tid₂ = ownerB tid₂ := by
    simp only [ownerB, updateOwner, show ¬ (csA.tasks.length ≤ tid₂.id ∧ tid₂.id < csB.tasks.length) by omega, ↓reduceIte]
  have hOB1 : ownerB tid₁ = ownerA tid₁ := by
    simp only [ownerB, updateOwner, show ¬ (csA.tasks.length ≤ tid₁.id ∧ tid₁.id < csB.tasks.length) by omega, ↓reduceIte]
  have hNeTid : tid₁ ≠ tid₂ := fun h => by rw [h, hOA2] at hGt; omega
  have hWNe : ownerA tid₁ ≠ ownerB tid₂ := by omega
  have hL2Old : ∀ id, fp₂.L id → id.id < csA.shared.heap.allocs.length := fun id hL2 => by
    have hLtB := hOwn2.l_lt id hL2; by_contra hGe
    rcases hOwn2.l_owned id hL2 with hLt0 | hAo2
    · have := hAlA.n0_le; omega
    · simp only [aoB, updateAllocOwner, show csA.shared.heap.allocs.length ≤ id.id ∧ id.id < csB.shared.heap.allocs.length from ⟨by omega, hLtB⟩, and_self, ↓reduceIte] at hAo2
      exact hWNe hAo2
  have hF2Old : ∀ id, fp₂.freed? = some id → id.id < csA.shared.heap.allocs.length := fun id hf2 => by
    obtain ⟨_, hLtB, hAo2⟩ := hOwn2.free_ok id hf2; by_contra hGe
    simp only [aoB, updateAllocOwner, show csA.shared.heap.allocs.length ≤ id.id ∧ id.id < csB.shared.heap.allocs.length from ⟨by omega, hLtB⟩, and_self, ↓reduceIte] at hAo2
    exact hWNe hAo2
  have hAoOld : ∀ id : AllocId, id.id < csA.shared.heap.allocs.length → aoB id = aoA id := fun id hLt => by
    simp only [aoB, updateAllocOwner, show ¬ (csA.shared.heap.allocs.length ≤ id.id ∧ id.id < csB.shared.heap.allocs.length) by omega, ↓reduceIte]
  refine
    { tid_ne := hNeTid, tid2_old := hT2Old
      tid2_not_join1 := fun hMem => by
        obtain ⟨ch, sv, k, hAt, hc⟩ := hOwn1.join_ok tid₂ hMem
        have hEq := (hSpA.parent_lt_child tid₁.id _ ch sv hT1Pos hAt List.mem_cons_self tid₂ hc).2.2
        rw [show TaskId.mk tid₁.id = tid₁ by cases tid₁; rfl, hOA2] at hEq; exact hWNe hEq.symm
      tid1_not_join2 := fun hMem => by
        obtain ⟨ch, sv, k, hAt, hc⟩ := hOwn2.join_ok tid₁ hMem
        have hEq := (hSpB.parent_lt_child tid₂.id _ ch sv hT2Pos hAt List.mem_cons_self tid₁ hc).2.2
        rw [show TaskId.mk tid₂.id = tid₂ by cases tid₂; rfl, hOB1] at hEq; exact hWNe hEq
      join1_old := fun c hc => by
        obtain ⟨ch, sv, k, hAt, hMem⟩ := hOwn1.join_ok c hc
        exact (hInvA.tasks_bound _ (List.mem_of_getElem? hAt) (.joinLoop ch sv) List.mem_cons_self).1 c hMem
      join2_old := fun c hc => by
        obtain ⟨ch, sv, k, hAt, hMem⟩ := hOwn2.join_ok c hc
        have hLtB := (hInvB.tasks_bound _ (List.mem_of_getElem? hAt) (.joinLoop ch sv) List.mem_cons_self).1 c hMem
        have hOwnC := (hSpB.parent_lt_child tid₂.id _ ch sv hT2Pos hAt List.mem_cons_self c hMem).2.2
        rw [show TaskId.mk tid₂.id = tid₂ by cases tid₂; rfl] at hOwnC
        by_contra hGe
        have hEq : ownerB c = ownerA tid₁ := by
          simp only [ownerB, updateOwner, show csA.tasks.length ≤ c.id ∧ c.id < csB.tasks.length from ⟨by omega, hLtB⟩, and_self, ↓reduceIte]
        exact hWNe (hEq.symm.trans hOwnC)
      l1_old := hOwn1.l_lt, l2_old := hL2Old
      free1_old := fun id hf => (hOwn1.free_ok id hf).2.1, free2_old := hF2Old
      free1_disj := fun id hf1 => by
        obtain ⟨hGe1, hLt1, hAo1⟩ := hOwn1.free_ok id hf1
        refine ⟨fun hf2 => ?_, fun hL2 => ?_⟩
        · obtain ⟨_, _, hAo2⟩ := hOwn2.free_ok id hf2; rw [hAoOld id hLt1] at hAo2; exact hWNe (hAo1.symm.trans hAo2)
        · rcases hOwn2.l_owned id hL2 with hLt0 | hAo2
          · omega
          · rw [hAoOld id hLt1] at hAo2; exact hWNe (hAo1.symm.trans hAo2)
      free2_disj := fun id hf2 hL1 => by
        obtain ⟨hGe2, _, hAo2⟩ := hOwn2.free_ok id hf2
        rw [hAoOld id (hF2Old id hf2)] at hAo2
        rcases hOwn1.l_owned id hL1 with hLt0 | hAo1
        · omega
        · exact hWNe (hAo1.symm.trans hAo2)
      rw_disj1 := fun ⟨id, key⟩ hw1 => by
        by_cases hLt0 : id.id < N₀
        · exact hOuterRW1 id key hLt0 hw1
        · have hAo1 := (hOwn1.l_owned id (hOwn1.w_sub_l id key hw1)).resolve_left hLt0
          have hNoL2 : ¬ fp₂.L id := fun hL2 => by
            have hAo2 := (hOwn2.l_owned id hL2).resolve_left hLt0
            rw [hAoOld id (hL2Old id hL2)] at hAo2; exact hWNe (hAo1.symm.trans hAo2)
          exact ⟨fun hr2 => hNoL2 (hOwn2.r_sub_l id key hr2), fun hw2 => hNoL2 (hOwn2.w_sub_l id key hw2)⟩
      rw_disj2 := fun ⟨id, key⟩ hw2 => by
        by_cases hLt0 : id.id < N₀
        · exact hOuterRW2 id key hLt0 hw2
        · have hL2 := hOwn2.w_sub_l id key hw2
          have hAo2 : aoA id = ownerB tid₂ := by
            have h := (hOwn2.l_owned id hL2).resolve_left hLt0; rwa [hAoOld id (hL2Old id hL2)] at h
          have hNoL1 : ¬ fp₁.L id := fun hL1 => hWNe (((hOwn1.l_owned id hL1).resolve_left hLt0).symm.trans hAo2)
          exact ⟨fun hr1 => hNoL1 (hOwn1.r_sub_l id key hr1), fun hw1 => hNoL1 (hOwn1.w_sub_l id key hw1)⟩
      sem_disj := hSemDisj }

/-! #### Bounds-Local `callStmt` Read & Write Footprints -/

/-- Bounds-localized read footprint for a `callStmt` executing `f` under spec environment `ρ`:
    only physical cells within `evalPureBox fnEnv (bindOutputCoords ρ o.dims c) inp.bounds`
    for active output coordinates `c ∈ ob.ContainsCoord`. -/
def callReadCells (fnEnv : PureExprEnv) (f : Func) (ρ : Env)
    (inBufs outBufs : List BufferVal) (hRef : Heap) : PhysCell → Prop :=
  fun (id, key) =>
    ∃ (j : Nat) (ob : BufferVal) (o : FuncOutput) (c : Coord),
      outBufs[j]? = some ob ∧ f.outputs[j]? = some o ∧
      ob.isNull = false ∧ ob.isEmpty = false ∧ ob.ContainsCoord c ∧
      ∃ (i : Nat) (inp : FuncInput) (ib : BufferVal) (reqBox : List (Option Int × Option Int)),
        f.inputs[i]? = some inp ∧ inBufs[i]? = some ib ∧
        evalPureBox fnEnv (bindOutputCoords ρ o.dims c) inp.bounds = .ok reqBox ∧
        ib.backing = .alloc id ∧
        ∃ (cIn : Coord) (a0 : Alloc), MathBuf.CoordInOptBox reqBox cIn ∧ ib.ContainsCoord cIn ∧
          hRef.get? id = some a0 ∧ foldCoord a0.dims (ib.toAllocCoord cIn) = key

/-- Write footprint for a `callStmt` on `outBufs` relative to reference heap `hRef`. -/
def callWriteCells (outBufs : List BufferVal) (hRef : Heap) : PhysCell → Prop :=
  fun (id, key) => ∃ a0, hRef.get? id = some a0 ∧ CellInWrittenRegion outBufs id a0.dims key

theorem callReadCells_sub_live {fnEnv : PureExprEnv} {f : Func} {ρ : Env}
    {inBufs outBufs : List BufferVal} {hRef : Heap} :
    ∀ id key, callReadCells fnEnv f ρ inBufs outBufs hRef (id, key) → callLiveIds inBufs outBufs id := by
  rintro id key ⟨_, _, _, _, _, _, _, _, _, _, _, ib, _, _, hib, _, hBk, _⟩
  exact ⟨ib, List.mem_append_left _ (List.mem_of_getElem? hib), hBk⟩

theorem callWriteCells_sub_live {inBufs outBufs : List BufferVal} {hRef : Heap} :
    ∀ id key, callWriteCells outBufs hRef (id, key) → callLiveIds inBufs outBufs id := by
  rintro id key ⟨_, _, ob, hob, hBk, _⟩
  exact ⟨ob, List.mem_append_right _ hob, hBk⟩

theorem callReadLocality_of_respectsBounds {fnEnv : PureExprEnv} {opSpec : OpSpec}
    {f : Func} {ρ : Env} {scalars : List Int} {inBufs outBufs : List BufferVal}
    {hRef : Heap} {L : AllocId → Prop}
    (hRB : RespectsBounds fnEnv opSpec f ρ scalars)
    (hInLen : inBufs.length = f.inputs.length)
    (hOutLen : outBufs.length = f.outputs.length)
    (hLInOut : ∀ id, callLiveIds inBufs outBufs id → L id) :
    CallReadLocality opSpec inBufs outBufs scalars hRef
      (callReadCells fnEnv f ρ inBufs outBufs hRef) L := by
  intro h₁ h₂ hD1 hMeta hCells j ob c hOutJ hNN hNE hCont
  have hjLt : j < f.outputs.length := by have := (List.getElem?_eq_some_iff.mp hOutJ).1; omega
  obtain ⟨o, hFO⟩ : ∃ o, f.outputs[j]? = some o := ⟨_, List.getElem?_eq_getElem hjLt⟩
  refine hRB (inBufs.map (readMathBuf h₁)) (inBufs.map (readMathBuf h₂)) j o c hFO
    (by simp [hInLen]) (by simp [hInLen]) (fun i inp b₁ b₂ reqBox hFI hB1 hB2 hReq cIn hInReq => ?_)
  rw [List.getElem?_map, Option.map_eq_some_iff] at hB1 hB2
  obtain ⟨ib1, hib1, rfl⟩ := hB1; obtain ⟨ib2, hib2, rfl⟩ := hB2
  rw [hib1, Option.some.injEq] at hib2; subst ib2
  simp only [readMathBuf]; unfold Heap.readBuf
  cases hC : ib1.containsCoord cIn with
  | false => rfl
  | true =>
    simp only [Bool.not_true, Bool.false_eq_true, ↓reduceIte]
    cases hBk : ib1.backing with
    | none | const _ => rfl
    | alloc id =>
      have hLid : L id := hLInOut id ⟨ib1, List.mem_append_left _ (List.mem_of_getElem? hib1), hBk⟩
      rcases hMeta id hLid with ⟨g1, g2⟩ | ⟨a1, a2, g1, g2, hm⟩
      · simp [g1, g2]
      · simp only [g1, g2, hm.2.2.2]
        cases a2.alive with
        | false => rfl
        | true =>
          simp only [↓reduceIte, Alloc.read, hm.1]
          rcases hD1 id hLid with ⟨_, hN⟩ | ⟨a0, a1_, hRefG, g1_, hDims⟩
          · rw [g1] at hN; cases hN
          · rw [g1] at g1_; cases g1_
            rw [← hm.1, hDims]
            exact hCells id a1 a2 (foldCoord a0.dims (ib1.toAllocCoord cIn))
              ⟨j, ob, o, c, hOutJ, hFO, hNN, hNE, hCont, i, inp, ib1, reqBox, hFI, hib1, hReq, hBk,
                cIn, a0, hInReq, (containsCoord_iff ib1 cIn).mp hC, hRefG, rfl⟩ g1 g2

/-! ### Section 4: Syntactic Sub-Statement & Spawn-Tree Utilities -/

/-- Syntactic sub-statement relation (reflexive, transitive, closed under all `NoFailStep` bodies). -/
inductive StmtSub : Stmt → Stmt → Prop where
  | refl (s : Stmt) : StmtSub s s
  | block {s x xs} : x ∈ xs → StmtSub s x → StmtSub s (.block xs)
  | letStmt {s lets body isCl isC b} : StmtSub s body → StmtSub s (.letStmt lets body isCl isC b)
  | loop {s sym mw bnds stp body} : StmtSub s body → StmtSub s (.loop sym mw bnds stp body)
  | allocate {s sym stg es dims body} : StmtSub s body → StmtSub s (.allocate sym stg es dims body)
  | makeBuffer {s sym base es dims body} : StmtSub s body → StmtSub s (.makeBuffer sym base es dims body)
  | cloneBuffer {s sym src body} : StmtSub s body → StmtSub s (.cloneBuffer sym src body)
  | cropBuffer {s sym src bnds body} : StmtSub s body → StmtSub s (.cropBuffer sym src bnds body)
  | cropDim {s sym src d bnds body} : StmtSub s body → StmtSub s (.cropDim sym src d bnds body)
  | sliceBuffer {s sym src atC body} : StmtSub s body → StmtSub s (.sliceBuffer sym src atC body)
  | sliceDim {s sym src d atC body} : StmtSub s body → StmtSub s (.sliceDim sym src d atC body)
  | transpose {s sym src perm body} : StmtSub s body → StmtSub s (.transpose sym src perm body)

theorem StmtSub.trans {a b c : Stmt} (h1 : StmtSub a b) (h2 : StmtSub b c) : StmtSub a c := by
  induction h2 with
  | refl => exact h1
  | block hx _ ih => exact .block hx ih
  | letStmt _ ih => exact .letStmt ih
  | loop _ ih => exact .loop ih
  | allocate _ ih => exact .allocate ih
  | makeBuffer _ ih => exact .makeBuffer ih
  | cloneBuffer _ ih => exact .cloneBuffer ih
  | cropBuffer _ ih => exact .cropBuffer ih
  | cropDim _ ih => exact .cropDim ih
  | sliceBuffer _ ih => exact .sliceBuffer ih
  | sliceDim _ ih => exact .sliceDim ih
  | transpose _ ih => exact .transpose ih

def KontFrameSubOf (xs : List Stmt) : KontFrame → Prop
  | .seq stmts _ => ∀ s ∈ stmts, ∃ u ∈ xs, StmtSub s u
  | .loopNext _ _ body _ => ∃ u ∈ xs, StmtSub body u
  | .restoreEnv _ | .freeOnExit _ _ | .joinLoop _ _ | .joinAsync _ _ => True

def TaskSubOf (xs : List Stmt) : TaskStatus → Prop
  | .running s _ k => (∃ u ∈ xs, StmtSub s u) ∧ ∀ f ∈ k, KontFrameSubOf xs f
  | .returnOk k | .unwindFail _ k => ∀ f ∈ k, KontFrameSubOf xs f
  | .done _ => True

theorem noFailStep_preserves_taskSubOf {opEnv : OpEnv} {xs : List Stmt}
    {tid : TaskId} {isPar : Bool} {cs cs' : ConcState} {ts : TaskStatus}
    (hAt : cs.tasks[tid.id]? = some ts) (hSub : TaskSubOf xs ts)
    (hStep : NoFailStep opEnv tid isPar cs cs') :
    (∀ ts', cs'.tasks[tid.id]? = some ts' → TaskSubOf xs ts') ∧
    (∀ j ts', cs.tasks.length ≤ j → cs'.tasks[j]? = some ts' → TaskSubOf xs ts') := by
  have hTidLt : tid.id < cs.tasks.length := noFailStep_tid_lt hStep
  have hSame : ∀ {ts' : TaskStatus} {sh' : RuntimeState},
      cs' = { cs.setTask tid ts' with shared := sh' } → TaskSubOf xs ts' →
      (∀ t', cs'.tasks[tid.id]? = some t' → TaskSubOf xs t') ∧
      (∀ j t', cs.tasks.length ≤ j → cs'.tasks[j]? = some t' → TaskSubOf xs t') := by
    intro ts' sh' hEq hT'
    refine ⟨fun t' ht' => ?_, fun j t' hGe ht' => ?_⟩
    · rw [hEq] at ht'; simp only [ConcState.setTask, List.getElem?_set_self hTidLt, Option.some.injEq] at ht'
      exact ht' ▸ hT'
    · have hLt := (List.getElem?_eq_some_iff.mp ht').1; rw [hEq] at hLt; simp [ConcState.setTask] at hLt; omega
  cases hStep with
  | ret_done hA => rw [hA, Option.some.injEq] at hAt; subst hAt; exact hSame rfl trivial
  | ret_seq_nil hA | ret_restoreEnv hA | ret_freeOnExit hA | ret_loopNext_nil hA | ret_joinLoop hA _ _ =>
    rw [hA, Option.some.injEq] at hAt; subst hAt
    exact hSame rfl (fun f hf => hSub f (List.mem_cons_of_mem _ hf))
  | ret_seq_cons hA =>
    rw [hA, Option.some.injEq] at hAt; subst hAt
    have hSeq : ∀ s ∈ _ :: _, ∃ u ∈ xs, StmtSub s u := hSub _ List.mem_cons_self
    exact hSame rfl ⟨hSeq _ List.mem_cons_self, fun f hf =>
      (List.mem_cons.mp hf).elim (fun e => e ▸ fun s hs => hSeq s (List.mem_cons_of_mem _ hs))
        (fun hm => hSub f (List.mem_cons_of_mem _ hm))⟩
  | ret_loopNext_cons hA =>
    rw [hA, Option.some.injEq] at hAt; subst hAt
    have hLN : ∃ u ∈ xs, StmtSub _ u := hSub _ List.mem_cons_self
    exact hSame rfl ⟨hLN, fun f hf =>
      (List.mem_cons.mp hf).elim (fun e => e ▸ hLN) (fun hm => hSub f (List.mem_cons_of_mem _ hm))⟩
  | step_nop hA | step_call_ok hA _ _ _ _ _ | step_copy hA _ _ _ _ | step_check_pass hA _ _ =>
    rw [hA, Option.some.injEq] at hAt; subst hAt; exact hSame rfl hSub.2
  | step_block hA =>
    rw [hA, Option.some.injEq] at hAt; subst hAt
    obtain ⟨u, hu, hS⟩ := hSub.1
    exact hSame rfl (fun f hf =>
      (List.mem_cons.mp hf).elim (fun e => e ▸ fun x hx => ⟨u, hu, (StmtSub.block hx (.refl x)).trans hS⟩) (hSub.2 f))
  | step_loop_serial hA _ _ _ _ =>
    rw [hA, Option.some.injEq] at hAt; subst hAt
    obtain ⟨u, hu, hS⟩ := hSub.1
    exact hSame rfl (fun f hf =>
      (List.mem_cons.mp hf).elim (fun e => e ▸ ⟨u, hu, (StmtSub.loop (.refl _)).trans hS⟩) (hSub.2 f))
  | @step_loop_parallel _ _ env k sym _ _ _ body _ _ _ iters _ _ sh₃ hA _ _ _ _ _ _ =>
    rw [hA, Option.some.injEq] at hAt; subst hAt
    obtain ⟨u, hu, hS⟩ := hSub.1
    refine ⟨fun t' ht' => ?_, fun j t' hGe ht' => ?_⟩
    · simp only [spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask] at ht'
      rw [List.getElem?_set_self (by simp; omega), Option.some.injEq] at ht'; subst ht'
      exact fun f hf => (List.mem_cons.mp hf).elim (fun e => e ▸ trivial) (hSub.2 f)
    · simp only [spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask] at ht'
      rw [List.getElem?_set_ne (by omega : tid.id ≠ j), List.getElem?_append_right hGe, List.getElem?_map] at ht'
      cases hr : iters[j - cs.tasks.length]? with
      | none => rw [hr] at ht'; cases ht'
      | some iv =>
        rw [hr, Option.map_some, Option.some.injEq] at ht'; subst ht'
        have hBodySub : StmtSub (initWorkerTask env body (some sym)).1 body := by
          unfold initWorkerTask; cases body with
          | letStmt _ _ isCl _ _ => cases isCl <;> [exact .refl _; exact .letStmt (.refl _)]
          | _ => exact .refl _
        exact ⟨⟨u, hu, (hBodySub.trans (.loop (.refl _))).trans hS⟩, fun _ h => by cases h⟩
  | step_let hA _ =>
    rw [hA, Option.some.injEq] at hAt; subst hAt; obtain ⟨u, hu, hS⟩ := hSub.1
    exact hSame rfl ⟨⟨u, hu, (StmtSub.letStmt (.refl _)).trans hS⟩,
      fun f hf => (List.mem_cons.mp hf).elim (fun e => e ▸ trivial) (hSub.2 f)⟩
  | step_allocate_ok hA _ _ _ _ _ =>
    rw [hA, Option.some.injEq] at hAt; subst hAt; obtain ⟨u, hu, hS⟩ := hSub.1
    exact hSame rfl ⟨⟨u, hu, (StmtSub.allocate (.refl _)).trans hS⟩,
      fun f hf => (List.mem_cons.mp hf).elim (fun e => e ▸ trivial) (hSub.2 f)⟩
  | step_makeBuffer_ok hA _ _ _ _ _ =>
    rw [hA, Option.some.injEq] at hAt; subst hAt; obtain ⟨u, hu, hS⟩ := hSub.1
    exact hSame rfl ⟨⟨u, hu, (StmtSub.makeBuffer (.refl _)).trans hS⟩,
      fun f hf => (List.mem_cons.mp hf).elim (fun e => e ▸ trivial) (hSub.2 f)⟩
  | step_cloneBuffer hA _ =>
    rw [hA, Option.some.injEq] at hAt; subst hAt; obtain ⟨u, hu, hS⟩ := hSub.1
    exact hSame rfl ⟨⟨u, hu, (StmtSub.cloneBuffer (.refl _)).trans hS⟩,
      fun f hf => (List.mem_cons.mp hf).elim (fun e => e ▸ trivial) (hSub.2 f)⟩
  | step_cropBuffer hA _ _ =>
    rw [hA, Option.some.injEq] at hAt; subst hAt; obtain ⟨u, hu, hS⟩ := hSub.1
    exact hSame rfl ⟨⟨u, hu, (StmtSub.cropBuffer (.refl _)).trans hS⟩,
      fun f hf => (List.mem_cons.mp hf).elim (fun e => e ▸ trivial) (hSub.2 f)⟩
  | step_cropDim hA _ _ =>
    rw [hA, Option.some.injEq] at hAt; subst hAt; obtain ⟨u, hu, hS⟩ := hSub.1
    exact hSame rfl ⟨⟨u, hu, (StmtSub.cropDim (.refl _)).trans hS⟩,
      fun f hf => (List.mem_cons.mp hf).elim (fun e => e ▸ trivial) (hSub.2 f)⟩
  | step_sliceBuffer hA _ _ =>
    rw [hA, Option.some.injEq] at hAt; subst hAt; obtain ⟨u, hu, hS⟩ := hSub.1
    exact hSame rfl ⟨⟨u, hu, (StmtSub.sliceBuffer (.refl _)).trans hS⟩,
      fun f hf => (List.mem_cons.mp hf).elim (fun e => e ▸ trivial) (hSub.2 f)⟩
  | step_sliceDim hA _ _ =>
    rw [hA, Option.some.injEq] at hAt; subst hAt; obtain ⟨u, hu, hS⟩ := hSub.1
    exact hSame rfl ⟨⟨u, hu, (StmtSub.sliceDim (.refl _)).trans hS⟩,
      fun f hf => (List.mem_cons.mp hf).elim (fun e => e ▸ trivial) (hSub.2 f)⟩
  | step_transpose hA _ =>
    rw [hA, Option.some.injEq] at hAt; subst hAt; obtain ⟨u, hu, hS⟩ := hSub.1
    exact hSame rfl ⟨⟨u, hu, (StmtSub.transpose (.refl _)).trans hS⟩,
      fun f hf => (List.mem_cons.mp hf).elim (fun e => e ▸ trivial) (hSub.2 f)⟩

/-- If root task `1 + w` has no `.joinLoop` frame on its stack, every dynamically spawned
    descendant task `j ≥ 1 + m` owned by `w` is already `.done 0`. -/
theorem workerSpawnInv_all_descendants_done_of_no_join {m w : Nat} {owner : TaskId → Nat}
    {cs : ConcState} (hSp : WorkerSpawnInv (1 + m) owner cs)
    (hRootOwn : ∀ u, u < m → owner ⟨1 + u⟩ = u)
    (hNoJoin : ∀ ts, cs.tasks[1 + w]? = some ts → ∀ ch e, .joinLoop ch e ∉ ts.kontOf) :
    ∀ j, 1 + m ≤ j → j < cs.tasks.length → owner ⟨j⟩ = w → cs.tasks[j]? = some (.done 0) := by
  intro j; induction j using Nat.strong_induction_on with
  | ind j ih =>
    intro hGe hLt hOwn
    by_contra hNd
    obtain ⟨p, ts, ch, env, hpPos, hAtP, hMemP, hjCh⟩ := hSp.nonDone_waited j hGe hLt hNd
    have hP := hSp.parent_lt_child p ts ch env hpPos hAtP hMemP ⟨j⟩ hjCh
    have hPLt : p < cs.tasks.length := (List.getElem?_eq_some_iff.mp hAtP).1
    have hOwnP : owner ⟨p⟩ = w := hP.2.2.symm.trans hOwn
    by_cases hPRoot : p < 1 + m
    · have hU : p - 1 < m := by omega
      have hEqU := hRootOwn (p - 1) hU
      have hPEq : 1 + (p - 1) = p := by omega
      rw [hPEq, hOwnP] at hEqU
      have hP1W : p = 1 + w := by omega
      subst hP1W; exact hNoJoin ts hAtP ch env hMemP
    · have hPDone := ih p hP.1 (by omega) hPLt hOwnP
      rw [hPDone, Option.some.injEq] at hAtP; subst hAtP; cases hMemP

/-- Any `NoFailStep` executing a statement with `OnlySemVars (IsFreshAllocVar N₀ w ao env)`
    leaves every pre-loop semaphore (`id.id < N₀`) completely unchanged! -/
theorem noFailStep_sems_unchanged_of_onlySem {opEnv : OpEnv} {N₀ w : Nat} {ao : AllocId → Nat}
    {tid : TaskId} {isPar : Bool} {cs cs' : ConcState} {ts : TaskStatus}
    (hInv : ConcStepInv cs) (hAt : cs.tasks[tid.id]? = some ts)
    (hRun : ∀ s e k, ts = .running s e k → OnlySemVars (IsFreshAllocVar N₀ w ao e) s)
    (hStep : NoFailStep opEnv tid isPar cs cs') :
    ∀ p : BufPtr, ∀ id : AllocId, p.backing = .alloc id → id.id < N₀ → cs'.shared.sems p = cs.shared.sems p := by
  intro p id hpBk hLt0
  cases hStep with
  | @step_check_pass _ _ e' k' cond v sh₁ hA hEv _ =>
    rw [hA, Option.some.injEq] at hAt; subst hAt
    have hOS := hRun _ e' k' rfl
    have hWf := hInv.wf _ (List.mem_of_getElem? hA)
    simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hWf
    have hB := hInv.tasks_bound _ (List.mem_of_getElem? hA)
    have hPres := evalSyncCheck_preserves_nonSems hWf.1 hEv
    rcases hSh0 : cs.shared with ⟨h0, s0, tr0, nt0⟩
    rcases sh₁ with ⟨h1, s1, tr1, nt1⟩
    simp only [hSh0] at hPres hEv; rcases hPres with ⟨rfl, rfl, rfl⟩
    obtain ⟨ptrs, hRel, _, hSemS, hEval⟩ := evalSyncCheck_semStepSound hWf.1 hEv
    have hNotIn : p ∉ ptrs := fun hm => by
      obtain ⟨id', hBk', hGe', _, _⟩ := checkOnlySemVars_ptrs_fresh hWf.1 hB.1 hOS hRel p hm
      rw [hpBk, BufBacking.alloc.injEq] at hBk'; have := congrArg AllocId.id hBk'; omega
    simpa [hSh0] using hSemS.write_confined hEval p hNotIn
  | step_copy hA _ _ _ hCopy =>
    have hWf := hInv.wf _ (List.mem_of_getElem? hA); simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hWf
    exact congrFun (execCopyStmt_nonHeap_and_retarget hWf.1 hCopy).1.1 p
  | step_call_ok hA _ _ hSc _ _ =>
    have hWf := hInv.wf _ (List.mem_of_getElem? hA); simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hWf
    have hEq := (evalIntExprList_rel_ok hWf.1 (envValRel_refl _) hSc).1; subst hEq; rfl
  | step_let hA hLets =>
    have hWf := hInv.wf _ (List.mem_of_getElem? hA); simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hWf
    have hEq := (evalLetExprBindings_rel_ok hWf.1.1 (envValRel_refl _) hLets).1; subst hEq; rfl
  | step_loop_serial hA hMw hBnd hStp _ | step_loop_parallel hA hMw hBnd hStp _ _ _ =>
    have hWf := hInv.wf _ (List.mem_of_getElem? hA); simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hWf
    have h1 := (evalIntExpr_rel_ok hWf.1.1.1.1 (envValRel_refl _) hMw).1; subst h1
    have h2 := (evalIntervalExpr_rel_ok hWf.1.1.1.2 (envValRel_refl _) hBnd).1; subst h2
    have h3 := (evalOptIntExpr_rel_ok hWf.1.1.2 (envValRel_refl _) hStp).1; subst h3; rfl
  | step_allocate_ok hA hEs hDs _ _ _ =>
    have hWf := hInv.wf _ (List.mem_of_getElem? hA); simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hWf
    have h1 := (evalIntExpr_rel_ok hWf.1.1.1 (envValRel_refl _) hEs).1; subst h1
    have h2 := (evalDimExprs_rel_ok hWf.1.1.2 (envValRel_refl _) hDs).1; subst h2; rfl
  | @step_makeBuffer_ok _ _ _ _ _ baseE? _ _ _ _ _ _ _ _ sh₂ _ hA hEs hBase hDs _ _ =>
    have hWf := hInv.wf _ (List.mem_of_getElem? hA); simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hWf
    have h1 := (evalOptIntExpr_rel_ok hWf.1.1.1.2 (envValRel_refl _) hEs).1; subst h1
    have h2 : sh₂ = cs.shared := by
      cases baseE? with | none => exact hBase.2 | some be => obtain ⟨_, hE, _⟩ := hBase; exact (evalExpr_rel_ok hWf.1.1.1.1 (envValRel_refl _) hE).1
    subst h2
    have h3 := (evalDimExprs_rel_ok hWf.1.1.2 (envValRel_refl _) hDs).1; subst h3; rfl
  | step_cropBuffer hA _ hEv =>
    have hWf := hInv.wf _ (List.mem_of_getElem? hA); simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hWf
    have h1 := (evalOptIntervalList_rel_ok hWf.1.1 (envValRel_refl _) hEv).1; subst h1; rfl
  | step_cropDim hA _ hEv =>
    have hWf := hInv.wf _ (List.mem_of_getElem? hA); simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hWf
    have h1 := (evalIntervalExprWithDefault_rel_ok hWf.1.1 (envValRel_refl _) hEv).1; subst h1; rfl
  | step_sliceBuffer hA _ hEv =>
    have hWf := hInv.wf _ (List.mem_of_getElem? hA); simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hWf
    have h1 := (evalOptIntExprList_rel_ok hWf.1.1 (envValRel_refl _) hEv).1; subst h1; rfl
  | step_sliceDim hA _ hEv =>
    have hWf := hInv.wf _ (List.mem_of_getElem? hA); simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hWf
    have h1 := (evalIntExpr_rel_ok hWf.1.1 (envValRel_refl _) hEv).1; subst h1; rfl
  | step_nop _ | step_block _ | step_cloneBuffer _ _ | step_transpose _ _
  | ret_done _ | ret_seq_nil _ | ret_seq_cons _ | ret_restoreEnv _ | ret_freeOnExit _
  | ret_loopNext_nil _ | ret_loopNext_cons _ | ret_joinLoop _ _ _ => rfl

end Slinky.Builder
