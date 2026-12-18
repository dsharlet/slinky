/-
Machine step invariant (`ConcStepInv`: `ConcWf` + `EnvBound`/`TaskBound` + `SemsZeroGe`),
`StepFootprint`, 6-class `StepKind`, `StepDisjoint`, and `StepHasFootprint` constructors.
-/

module

public import Slinky.Builder.Concurrency.StepEffects

@[expose] public section

namespace Slinky.Builder

/-! ### Section 2: `ConcStepInv` (`ConcWf` + `AllocsBound` + `TasksBound` + `SemsZeroGe`) -/

def φBound (N : Nat) : AllocId → Option AllocId :=
  fun id => if id.id < N then some id else none

def EnvBound (N : Nat) (e : Env) : Prop := EnvValRel (φBound N) e e

def KontFrameBound (N T : Nat) : KontFrame → Prop
  | .seq _ e | .restoreEnv e | .loopNext _ _ _ e => EnvBound N e
  | .freeOnExit id e => id.id < N ∧ EnvBound N e
  | .joinLoop ch e => (∀ c ∈ ch, c.id < T) ∧ EnvBound N e
  | .joinAsync c e => c.id < T ∧ EnvBound N e

def TaskBound (N T : Nat) : TaskStatus → Prop
  | .running _ e k => EnvBound N e ∧ ∀ f ∈ k, KontFrameBound N T f
  | .returnOk k | .unwindFail _ k => ∀ f ∈ k, KontFrameBound N T f
  | .done _ => True

def SemsZeroGe (N : Nat) (sems : Semaphores) : Prop :=
  ∀ p id, p.backing = .alloc id → N ≤ id.id → sems p = 0

/-- Full machine invariant preserved by every `NoFailStep` and required by `swap_adjacent_steps`. -/
structure ConcStepInv (cs : ConcState) : Prop where
  wf : ConcWf cs
  tasks_bound : ∀ t ∈ cs.tasks, TaskBound cs.shared.heap.allocs.length cs.tasks.length t
  sems_zero_ge : SemsZeroGe cs.shared.heap.allocs.length cs.shared.sems

theorem envBound_mono {N N' : Nat} {e : Env} (hLe : N ≤ N') (h : EnvBound N e) : EnvBound N' e := by
  intro v; have hv := h v; cases he : e v with
  | none => simp
  | some rv =>
    simp only [he] at hv ⊢
    have hBk : ∀ {bk}, BackingRel (φBound N) bk bk → BackingRel (φBound N') bk bk := by
      intro bk hb; cases bk with
      | none | const _ => trivial
      | alloc id => simp only [BackingRel, φBound] at hb ⊢; split at hb <;> [simp [show id.id < N' by omega]; cases hb]
    cases rv with
    | int _ | task _ => trivial
    | ptr op => cases op with | none => trivial | some p => exact ⟨rfl, hBk hv.2⟩
    | buf b => exact ⟨rfl, rfl, rfl, hBk hv.2.2.2⟩

theorem kontFrameBound_mono {N N' T T' : Nat} {f : KontFrame}
    (hN : N ≤ N') (hT : T ≤ T') (h : KontFrameBound N T f) : KontFrameBound N' T' f := by
  cases f with
  | seq _ _ | restoreEnv _ | loopNext _ _ _ _ => exact envBound_mono hN h
  | freeOnExit _ _ => exact ⟨Nat.lt_of_lt_of_le h.1 hN, envBound_mono hN h.2⟩
  | joinLoop _ _ => exact ⟨fun c hc => Nat.lt_of_lt_of_le (h.1 c hc) hT, envBound_mono hN h.2⟩
  | joinAsync _ _ => exact ⟨Nat.lt_of_lt_of_le h.1 hT, envBound_mono hN h.2⟩

theorem taskBound_mono {N N' T T' : Nat} {ts : TaskStatus}
    (hN : N ≤ N') (hT : T ≤ T') (h : TaskBound N T ts) : TaskBound N' T' ts := by
  cases ts with
  | running _ _ _ => exact ⟨envBound_mono hN h.1, fun f hf => kontFrameBound_mono hN hT (h.2 f hf)⟩
  | returnOk _ | unwindFail _ _ => exact fun f hf => kontFrameBound_mono hN hT (h f hf)
  | done _ => trivial

theorem envBound_set_val {N : Nat} {e : Env} {v : Var} {rv : RuntimeVal}
    (he : EnvBound N e) (hr : ValRel (φBound N) rv rv) : EnvBound N (e.set v rv) := by
  intro w; by_cases h : w = v
  · subst h; simp [Env.set, hr]
  · simp [Env.set_ne _ _ h]; exact he w

theorem envBound_lookupBuf {N : Nat} {e : Env} {v : Var} {b : BufferVal}
    (he : EnvBound N e) (hLk : e.lookupBuf v = some b) :
    ∀ id, b.backing = .alloc id → id.id < N := by
  intro id hBk; unfold Env.lookupBuf at hLk
  have hv := he v; cases hEv : e v with
  | none => simp [hEv] at hLk
  | some rv =>
    simp only [hEv] at hLk hv
    cases rv with
    | buf b' =>
      simp only [Option.bind_some, RuntimeVal.asBuf?, Option.some.injEq] at hLk; subst hLk
      have hb := hv.2.2.2; rw [hBk] at hb; simp only [BackingRel, φBound] at hb
      split at hb <;> [assumption; cases hb]
    | int _ | ptr _ | task _ => simp [RuntimeVal.asBuf?] at hLk

theorem envBound_restrict {N : Nat} {e : Env} (he : EnvBound N e) (vs : List Var) :
    EnvBound N (e.restrict vs) := fun w => by
  by_cases h : w ∈ vs <;> simp [Env.restrict, h]; exact he w

theorem envBound_applyLetEnv {N : Nat} {e : Env} (he : EnvBound N e) (lets : List (Var × Expr)) (isCl : Bool) :
    EnvBound N (applyLetEnv lets e isCl) := by
  unfold applyLetEnv; split; exact envBound_restrict he _; exact he

theorem envBound_set_buf_view {N : Nat} {e : Env} {v : Var} {b b' : BufferVal}
    (he : EnvBound N e) (hBk : ∀ id, b'.backing = .alloc id → b.backing = .alloc id)
    (hB : ∀ id, b.backing = .alloc id → id.id < N) : EnvBound N (e.set v (.buf b')) := by
  refine envBound_set_val he ⟨rfl, rfl, rfl, ?_⟩
  cases h : b'.backing with
  | none | const _ => trivial
  | alloc id => simp [BackingRel, φBound, hB id (hBk id h)]

theorem cropDim_backing_alloc (b : BufferVal) (d : Nat) (lo hi : Int) (id : AllocId)
    (h : (b.cropDim d lo hi).backing = .alloc id) : b.backing = .alloc id := by
  unfold BufferVal.cropDim at h; split at h
  · dsimp only at h; split at h <;> [cases h; exact h]
  · exact h

theorem cropBuffer_backing_alloc (b : BufferVal) (bs : List (Option Int × Option Int)) (id : AllocId)
    (h : (b.cropBuffer bs).backing = .alloc id) : b.backing = .alloc id := by
  unfold BufferVal.cropBuffer at h
  suffices ∀ (xs : List ((Option Int × Option Int) × Nat)) (cur : BufferVal),
      (xs.foldl (fun c ((lo?, hi?), d) =>
        if lo?.isSome || hi?.isSome then c.cropDim d (lo?.getD (c.dim d).min) (hi?.getD (c.dim d).max) else c) cur).backing = .alloc id →
      cur.backing = .alloc id from this bs.zipIdx b h
  intro xs; induction xs with
  | nil => intro _ h0; exact h0
  | cons p rest ih =>
    intro cur h0; simp only [List.foldl_cons] at h0
    have h1 := ih _ h0; split at h1
    · exact cropDim_backing_alloc _ _ _ _ _ h1
    · exact h1

theorem sliceDim_backing_alloc (b : BufferVal) (d : Nat) (v : Int) (id : AllocId)
    (h : (b.sliceDim d v).backing = .alloc id) : b.backing = .alloc id := by
  unfold BufferVal.sliceDim at h; split at h
  · dsimp only at h; split at h <;> [exact h; cases h]
  · exact h

theorem sliceBuffer_backing_alloc (b : BufferVal) (vs : List (Option Int)) (id : AllocId)
    (h : (b.sliceBuffer vs).backing = .alloc id) : b.backing = .alloc id := by
  unfold BufferVal.sliceBuffer at h
  suffices ∀ (xs : List (Option Int × Nat)) (cur : BufferVal),
      (xs.foldl (fun c (at?, d) => match at? with | some v => c.sliceDim d v | none => c) cur).backing = .alloc id →
      cur.backing = .alloc id from this vs.zipIdx.reverse b h
  intro xs; induction xs with
  | nil => intro _ h0; exact h0
  | cons p rest ih =>
    intro cur h0; simp only [List.foldl_cons] at h0
    rcases p with ⟨_ | v, d⟩
    · exact ih _ h0
    · exact sliceDim_backing_alloc _ _ _ _ (ih _ h0)

theorem noFailStep_preserves_stepInv {opEnv : OpEnv} {tid : TaskId} {isPar : Bool}
    {cs cs' : ConcState} (hInv : ConcStepInv cs) (hStep : NoFailStep opEnv tid isPar cs cs') :
    ConcStepInv cs' := by
  have hWf' := noFailStep_preserves_wf hInv.wf hStep
  have hWfAt : ∀ {ts}, cs.tasks[tid.id]? = some ts → ts.syncWellFormed = true :=
    fun h => hInv.wf _ (List.mem_of_getElem? h)
  have hBdAt : ∀ {ts}, cs.tasks[tid.id]? = some ts →
      TaskBound cs.shared.heap.allocs.length cs.tasks.length ts :=
    fun h => hInv.tasks_bound _ (List.mem_of_getElem? h)
  have hSetBound : ∀ {ts' : TaskStatus} {sh' : RuntimeState},
      ConcWf { cs.setTask tid ts' with shared := sh' } →
      cs.shared.heap.allocs.length ≤ sh'.heap.allocs.length →
      TaskBound sh'.heap.allocs.length cs.tasks.length ts' →
      SemsZeroGe sh'.heap.allocs.length sh'.sems →
      ConcStepInv { cs.setTask tid ts' with shared := sh' } := by
    intro ts' sh' hWfS hNLe hTs' hSZ'
    refine ⟨hWfS, fun t ht => ?_, hSZ'⟩
    simp only [ConcState.setTask, List.length_set] at ht ⊢
    rcases mem_set_of_mem ht with rfl | hm
    · exact hTs'
    · exact taskBound_mono hNLe le_rfl (hInv.tasks_bound t hm)
  have hSemsMono : ∀ {N' : Nat}, cs.shared.heap.allocs.length ≤ N' → SemsZeroGe N' cs.shared.sems :=
    fun hLe p id hBk hGe => hInv.sems_zero_ge p id hBk (Nat.le_trans hLe hGe)
  cases hStep with
  | ret_done hAt => exact hSetBound hWf' le_rfl trivial hInv.sems_zero_ge
  | ret_seq_nil hAt | ret_restoreEnv hAt | ret_loopNext_nil hAt | ret_joinLoop hAt _ _ =>
    exact hSetBound hWf' le_rfl (fun f hf => hBdAt hAt f (List.mem_cons_of_mem _ hf)) hInv.sems_zero_ge
  | ret_seq_cons hAt =>
    have hB := hBdAt hAt
    have hE : EnvBound cs.shared.heap.allocs.length _ := hB _ List.mem_cons_self
    exact hSetBound hWf' le_rfl ⟨hE, fun f hf =>
      (List.mem_cons.mp hf).elim (fun e => e ▸ hE) (fun hm => hB f (List.mem_cons_of_mem _ hm))⟩ hInv.sems_zero_ge
  | @ret_freeOnExit _ _ id _ _ hAt =>
    have hB := hBdAt hAt
    have hFLen : (cs.shared.heap.freeIfAlive id).allocs.length = cs.shared.heap.allocs.length := freeIfAlive_length _ _
    exact hSetBound hWf' (by simp [ConcState.setTask, hFLen])
      (by simpa [ConcState.setTask, TaskBound, hFLen] using fun f hf => hB f (List.mem_cons_of_mem _ hf))
      (by simpa [ConcState.setTask, hFLen] using hInv.sems_zero_ge)
  | ret_loopNext_cons hAt =>
    have hB := hBdAt hAt
    have hE : EnvBound cs.shared.heap.allocs.length _ := hB _ List.mem_cons_self
    exact hSetBound hWf' le_rfl ⟨envBound_set_val hE rfl, fun f hf =>
      (List.mem_cons.mp hf).elim (fun e => e ▸ hE) (fun hm => hB f (List.mem_cons_of_mem _ hm))⟩ hInv.sems_zero_ge
  | step_nop hAt => exact hSetBound hWf' le_rfl (hBdAt hAt).2 hInv.sems_zero_ge
  | step_block hAt =>
    have hB := hBdAt hAt
    exact hSetBound hWf' le_rfl (fun f hf => (List.mem_cons.mp hf).elim (fun e => e ▸ hB.1) (hB.2 f)) hInv.sems_zero_ge
  | step_call_ok hAt _ _ hSc _ hCb =>
    have hw := hWfAt hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    have hSh1 := (evalIntExprList_rel_ok hw.1 (envValRel_refl _) hSc).1; subst hSh1
    simp only [cbSpec] at hCb
    split at hCb
    · have hCbLen := Except.ok.inj hCb ▸ applySpecWrites_length _ _ _ _ _
      exact hSetBound hWf' (by dsimp only; omega) (by simpa [TaskBound, hCbLen] using (hBdAt hAt).2) (by simpa [hCbLen] using hInv.sems_zero_ge)
    · cases hCb
  | @step_copy _ _ env _ _ _ _ srcX dstX _ srcBuf dstBuf padBuf? sh' hAt _ _ _ hCopy =>
    have hw := hWfAt hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    have hCopyLen := execCopyStmt_allocs_length hw.1 hCopy
    have h1 := execCopyStmt_with_sems (fnEnv := opEnv.exprFns) (td := cs.isTaskDone)
      (env := env) (st := cs.shared) (srcBuf := srcBuf) (dstBuf := dstBuf) (srcX := srcX) (dstX := dstX) (padBuf? := padBuf?) hw.1 cs.shared.sems
    rw [show { cs.shared with sems := cs.shared.sems } = cs.shared from rfl, hCopy] at h1
    simp only [Except.map, Except.ok.injEq] at h1
    have hS : sh'.sems = cs.shared.sems := by simpa using congrArg RuntimeState.sems h1
    exact hSetBound hWf' (by omega) (by simpa [TaskBound, hCopyLen] using (hBdAt hAt).2) (by simpa [hCopyLen, hS] using hInv.sems_zero_ge)
  | step_let hAt hLets =>
    have hw := hWfAt hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    have hB := hBdAt hAt
    obtain ⟨hSh1, e2, hE2, hEv2⟩ := evalLetExprBindings_rel_ok hw.1.1 hB.1 hLets
    have hEq2 := hEv2 cs.shared; rw [hLets, Except.ok.injEq, Prod.mk.injEq] at hEq2; subst hSh1; cases hEq2.1
    exact hSetBound hWf' le_rfl ⟨envBound_applyLetEnv hE2 _ _, fun f hf =>
      (List.mem_cons.mp hf).elim (fun e => e ▸ hB.1) (hB.2 f)⟩ hInv.sems_zero_ge
  | step_loop_serial hAt hMw hBnd hStp _ =>
    have hw := hWfAt hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    have h1 := (evalIntExpr_rel_ok hw.1.1.1.1 (envValRel_refl _) hMw).1; subst h1
    have h2 := (evalIntervalExpr_rel_ok hw.1.1.1.2 (envValRel_refl _) hBnd).1; subst h2
    have h3 := (evalOptIntExpr_rel_ok hw.1.1.2 (envValRel_refl _) hStp).1; subst h3
    have hB := hBdAt hAt
    exact hSetBound hWf' le_rfl (fun f hf => (List.mem_cons.mp hf).elim (fun e => e ▸ hB.1) (hB.2 f)) hInv.sems_zero_ge
  | @step_loop_parallel _ _ env k sym mwE bounds stepE? body mw step iv iters sh₁ sh₂ sh₃ hAt hMw hBnd hStp _ _ _ =>
    have hw := hWfAt hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    have h1 := (evalIntExpr_rel_ok hw.1.1.1.1 (envValRel_refl _) hMw).1; subst h1
    have h2 := (evalIntervalExpr_rel_ok hw.1.1.1.2 (envValRel_refl _) hBnd).1; subst h2
    have h3 := (evalOptIntExpr_rel_ok hw.1.1.2 (envValRel_refl _) hStp).1; subst h3
    have hB := hBdAt hAt
    refine ⟨hWf', fun t ht => ?_, hInv.sems_zero_ge⟩
    simp only [spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask, List.length_set, List.length_append, List.length_map] at ht ⊢
    rcases mem_set_of_mem ht with rfl | hMem
    · intro f hf; rcases List.mem_cons.mp hf with rfl | hf'
      · refine ⟨fun c hc => ?_, hB.1⟩
        obtain ⟨j, hj, rfl⟩ := List.mem_map.mp hc; rw [List.mem_range] at hj; dsimp only; omega
      · exact kontFrameBound_mono le_rfl (Nat.le_add_right _ _) (hB.2 f hf')
    · rcases List.mem_append.mp hMem with hOld | hNew
      · exact taskBound_mono le_rfl (Nat.le_add_right _ _) (hInv.tasks_bound t hOld)
      · obtain ⟨i, _, rfl⟩ := List.mem_map.mp hNew
        have hWEnv : EnvBound cs.shared.heap.allocs.length (initWorkerTask env body (some sym)).2 := by
          unfold initWorkerTask; cases body with
          | letStmt _ _ isCl _ _ => cases isCl <;> [exact hB.1; exact envBound_restrict hB.1 _]
          | _ => exact hB.1
        exact ⟨envBound_set_val hWEnv rfl, fun _ hm => by cases hm⟩
  | step_allocate_ok hAt hEs hDs _ _ hAl =>
    have hw := hWfAt hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    have h1 := (evalIntExpr_rel_ok hw.1.1.1 (envValRel_refl _) hEs).1; subst h1
    have h2 := (evalDimExprs_rel_ok hw.1.1.2 (envValRel_refl _) hDs).1; subst h2
    simp only [Heap.alloc, Prod.mk.injEq] at hAl; rcases hAl with ⟨rfl, rfl, rfl⟩
    have hB := hBdAt hAt
    refine hSetBound hWf' (by simp) ?_ (hSemsMono (by simp))
    refine ⟨envBound_set_val (envBound_mono (by simp) hB.1) ⟨rfl, rfl, rfl, by simp [BackingRel, φBound]⟩, fun f hf => ?_⟩
    rcases List.mem_cons.mp hf with rfl | hf'
    · exact ⟨by simp, envBound_mono (by simp) hB.1⟩
    · exact kontFrameBound_mono (by simp) le_rfl (hB.2 f hf')
  | @step_makeBuffer_ok _ _ env k sym baseE? esE? dimExprs body elemSize baseVal? rawDims buf sh₁ sh₂ sh₃ hAt hEs hBase hDs hBld _ =>
    have hw := hWfAt hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    have hB := hBdAt hAt
    have h1 := (evalOptIntExpr_rel_ok hw.1.1.1.2 (envValRel_refl _) hEs).1; subst h1
    have hBaseB : sh₂ = cs.shared ∧ ∀ bv, baseVal? = some bv → ValRel (φBound cs.shared.heap.allocs.length) bv bv := by
      cases baseE? with
      | none => exact ⟨hBase.2, fun _ h => by rw [hBase.1] at h; cases h⟩
      | some be =>
        obtain ⟨bv, hEv, hEq⟩ := hBase
        obtain ⟨hS, bv2, hVR, hEv2⟩ := evalExpr_rel_ok hw.1.1.1.1 hB.1 hEv
        have hEq2 := hEv2 cs.shared; rw [hEv, Except.ok.injEq, Prod.mk.injEq] at hEq2; cases hEq2.1
        exact ⟨hS, fun _ h => by rw [hEq, Option.some.injEq] at h; subst h; exact hVR⟩
    rcases hBaseB with ⟨rfl, hBV⟩
    have h3 := (evalDimExprs_rel_ok hw.1.1.2 (envValRel_refl _) hDs).1; subst h3
    have hBufRel : ValRel (φBound cs.shared.heap.allocs.length) (.buf buf) (.buf buf) := by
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
    exact hSetBound hWf' le_rfl ⟨envBound_set_val hB.1 hBufRel, fun f hf =>
      (List.mem_cons.mp hf).elim (fun e => e ▸ hB.1) (hB.2 f)⟩ hInv.sems_zero_ge
  | step_cloneBuffer hAt hLk =>
    have hB := hBdAt hAt
    exact hSetBound hWf' le_rfl ⟨envBound_set_buf_view hB.1 (fun _ h => h) (envBound_lookupBuf hB.1 hLk),
      fun f hf => (List.mem_cons.mp hf).elim (fun e => e ▸ hB.1) (hB.2 f)⟩ hInv.sems_zero_ge
  | step_cropBuffer hAt hLk hEv =>
    have hw := hWfAt hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    have h1 := (evalOptIntervalList_rel_ok hw.1.1 (envValRel_refl _) hEv).1; subst h1
    have hB := hBdAt hAt
    exact hSetBound hWf' le_rfl ⟨envBound_set_buf_view hB.1 (cropBuffer_backing_alloc _ _) (envBound_lookupBuf hB.1 hLk),
      fun f hf => (List.mem_cons.mp hf).elim (fun e => e ▸ hB.1) (hB.2 f)⟩ hInv.sems_zero_ge
  | step_cropDim hAt hLk hEv =>
    have hw := hWfAt hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    have h1 := (evalIntervalExprWithDefault_rel_ok hw.1.1 (envValRel_refl _) hEv).1; subst h1
    have hB := hBdAt hAt
    exact hSetBound hWf' le_rfl ⟨envBound_set_buf_view hB.1 (cropDim_backing_alloc _ _ _ _) (envBound_lookupBuf hB.1 hLk),
      fun f hf => (List.mem_cons.mp hf).elim (fun e => e ▸ hB.1) (hB.2 f)⟩ hInv.sems_zero_ge
  | step_sliceBuffer hAt hLk hEv =>
    have hw := hWfAt hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    have h1 := (evalOptIntExprList_rel_ok hw.1.1 (envValRel_refl _) hEv).1; subst h1
    have hB := hBdAt hAt
    exact hSetBound hWf' le_rfl ⟨envBound_set_buf_view hB.1 (sliceBuffer_backing_alloc _ _) (envBound_lookupBuf hB.1 hLk),
      fun f hf => (List.mem_cons.mp hf).elim (fun e => e ▸ hB.1) (hB.2 f)⟩ hInv.sems_zero_ge
  | step_sliceDim hAt hLk hEv =>
    have hw := hWfAt hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    have h1 := (evalIntExpr_rel_ok hw.1.1 (envValRel_refl _) hEv).1; subst h1
    have hB := hBdAt hAt
    exact hSetBound hWf' le_rfl ⟨envBound_set_buf_view hB.1 (sliceDim_backing_alloc _ _ _) (envBound_lookupBuf hB.1 hLk),
      fun f hf => (List.mem_cons.mp hf).elim (fun e => e ▸ hB.1) (hB.2 f)⟩ hInv.sems_zero_ge
  | step_transpose hAt hLk =>
    have hB := hBdAt hAt
    exact hSetBound hWf' le_rfl ⟨envBound_set_buf_view hB.1 (fun _ h => by simpa [BufferVal.transpose] using h) (envBound_lookupBuf hB.1 hLk),
      fun f hf => (List.mem_cons.mp hf).elim (fun e => e ▸ hB.1) (hB.2 f)⟩ hInv.sems_zero_ge
  | @step_check_pass _ _ env k cond v sh₁ hAt hEv _ =>
    have hw := hWfAt hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    have hB := hBdAt hAt
    have hPres := evalSyncCheck_preserves_nonSems hw.1 hEv
    rcases sh₁ with ⟨h1, s1, tr1, nt1⟩
    rcases hSh : cs.shared with ⟨h0, s0, tr0, nt0⟩
    simp only [hSh] at hPres hEv
    rcases hPres with ⟨rfl, rfl, rfl⟩
    obtain ⟨ptrs, _, hPtrBd, hSemS, hEval⟩ := evalSyncCheck_semStepSound hw.1 hEv
    refine hSetBound hWf' (by simp [hSh]) (by simpa [TaskBound, hSh] using hB.2) ?_
    intro p id hBk hGe
    dsimp only at hGe
    have hNotIn : p ∉ ptrs := fun hm => by
      have h1B : EnvBound h1.allocs.length env := by simpa [hSh] using hB.1
      have hLt := hPtrBd id ⟨p, hm, hBk⟩ (fun a => a.id < h1.allocs.length) h1B; omega
    dsimp only
    rw [hSemS.write_confined (fun h' tr' nt' => hEval h' tr' nt') p hNotIn]
    simpa [hSh] using hInv.sems_zero_ge p id hBk (by simpa [hSh] using hGe)

theorem noFailTrace_preserves_stepInv {opEnv : OpEnv} {steps : List (TaskId × Bool)}
    {cs cs' : ConcState} (hInv : ConcStepInv cs) (hTr : NoFailTrace opEnv steps cs cs') :
    ConcStepInv cs' := by
  induction hTr with
  | nil _ => exact hInv
  | cons hStep _ ih => exact ih (noFailStep_preserves_stepInv hInv hStep)

/-! #### `renameConcState` Fixpoint Lemmas on `ConcStepInv` -/

theorem renameEnv_eq_of_bound {N : Nat} {πA : IdPerm AllocId} {e : Env}
    (hFix : ∀ id : AllocId, id.id < N → πA.toFun id = id) (hB : EnvBound N e) :
    renameEnv πA e = e := by
  funext v; unfold renameEnv; have hv := hB v
  cases he : e v with
  | none => rfl
  | some rv =>
    simp only [he, Option.map_some, Option.some.injEq] at hv ⊢
    cases rv with
    | int _ | task _ => rfl
    | ptr op =>
      cases op with
      | none => rfl
      | some p =>
        rcases p with ⟨bk, c⟩; rcases hv with ⟨_, hBk⟩
        cases bk with
        | none | const _ => rfl
        | alloc id =>
          simp only [BackingRel, φBound] at hBk; split at hBk
          · simp [renameVal, renameBufPtr, renameBacking, hFix id ‹_›]
          · cases hBk
    | buf b =>
      rcases b with ⟨bk, es, ds, cm⟩; rcases hv with ⟨_, _, _, hBk⟩
      cases bk with
      | none | const _ => rfl
      | alloc id =>
        simp only [BackingRel, φBound] at hBk; split at hBk
        · simp [renameVal, renameBuf, renameBacking, hFix id ‹_›]
        · cases hBk

theorem renameKontFrame_eq_of_bound {N T : Nat} {πA : IdPerm AllocId} {πT : IdPerm TaskId} {f : KontFrame}
    (hFixA : ∀ id : AllocId, id.id < N → πA.toFun id = id)
    (hFixT : ∀ t : TaskId, t.id < T → πT.toFun t = t) (hB : KontFrameBound N T f) :
    renameKontFrame πA πT f = f := by
  cases f with
  | seq _ _ | restoreEnv _ | loopNext _ _ _ _ => simp [renameKontFrame, renameEnv_eq_of_bound hFixA hB]
  | freeOnExit id e => simp [renameKontFrame, hFixA id hB.1, renameEnv_eq_of_bound hFixA hB.2]
  | joinLoop ch e =>
    simp only [renameKontFrame, renameEnv_eq_of_bound hFixA hB.2, KontFrame.joinLoop.injEq, and_true]
    exact (List.map_congr_left fun c hc => hFixT c (hB.1 c hc)).trans (List.map_id _)
  | joinAsync c e => simp [renameKontFrame, hFixT c hB.1, renameEnv_eq_of_bound hFixA hB.2]

theorem renameTaskStatus_eq_of_bound {N T : Nat} {πA : IdPerm AllocId} {πT : IdPerm TaskId} {ts : TaskStatus}
    (hFixA : ∀ id : AllocId, id.id < N → πA.toFun id = id)
    (hFixT : ∀ t : TaskId, t.id < T → πT.toFun t = t) (hB : TaskBound N T ts) :
    renameTaskStatus πA πT ts = ts := by
  cases ts with
  | running _ _ _ =>
    simp only [renameTaskStatus, renameEnv_eq_of_bound hFixA hB.1, TaskStatus.running.injEq, true_and]
    exact (List.map_congr_left fun f hf => renameKontFrame_eq_of_bound hFixA hFixT (hB.2 f hf)).trans (List.map_id _)
  | returnOk _ =>
    simp only [renameTaskStatus, TaskStatus.returnOk.injEq]
    exact (List.map_congr_left fun f hf => renameKontFrame_eq_of_bound hFixA hFixT (hB f hf)).trans (List.map_id _)
  | unwindFail _ _ =>
    simp only [renameTaskStatus, TaskStatus.unwindFail.injEq, true_and]
    exact (List.map_congr_left fun f hf => renameKontFrame_eq_of_bound hFixA hFixT (hB f hf)).trans (List.map_id _)
  | done _ => rfl

theorem renameSems_swap_eq_of_zeroGe {N : Nat} {sems : Semaphores}
    (hSZ : SemsZeroGe N sems) :
    renameSems (IdPerm.swap ⟨N⟩ ⟨N + 1⟩) sems = sems := by
  funext p; rcases p with ⟨bk, c⟩; unfold renameSems renameBufPtr renameBacking
  cases bk with
  | none | const _ => rfl
  | alloc id =>
    by_cases h1 : id = ⟨N⟩
    · subst h1; simp only [IdPerm.symm, IdPerm.swap, ↓reduceIte]
      rw [hSZ ⟨.alloc ⟨N + 1⟩, c⟩ ⟨N + 1⟩ rfl (by dsimp only; omega),
          hSZ ⟨.alloc ⟨N⟩, c⟩ ⟨N⟩ rfl (by dsimp only; omega)]
    · by_cases h2 : id = ⟨N + 1⟩
      · subst h2; simp only [IdPerm.symm, IdPerm.swap, h1, ↓reduceIte]
        rw [hSZ ⟨.alloc ⟨N⟩, c⟩ ⟨N⟩ rfl (by dsimp only; omega),
            hSZ ⟨.alloc ⟨N + 1⟩, c⟩ ⟨N + 1⟩ rfl (by dsimp only; omega)]
      · simp [IdPerm.symm, IdPerm.swap, h1, h2]

theorem renameConcState_preserves_stepInv {πA : IdPerm AllocId} {πT : IdPerm TaskId} {cs : ConcState}
    (hInv : ConcStepInv cs)
    (hFixA : AllocPermFixesGe cs.shared.heap.allocs.length πA)
    (hFixT : TaskPermFixesGe cs.tasks.length πT) :
    ConcStepInv (renameConcState πA πT cs) := by
  have hWf' := renameConcState_wf πA πT hInv.wf
  have hLenA : (renameConcState πA πT cs).shared.heap.allocs.length = cs.shared.heap.allocs.length := by
    simp [renameConcState, renameState]
  have hLenT : (renameConcState πA πT cs).tasks.length = cs.tasks.length := by
    simp [renameConcState, renameTasks]
  have hEnvR : ∀ {e}, EnvBound cs.shared.heap.allocs.length e →
      EnvBound cs.shared.heap.allocs.length (renameEnv πA e) := by
    intro e hB v; have hv := hB v; unfold renameEnv
    cases he : e v with
    | none => simp
    | some rv =>
      simp only [he, Option.map_some] at hv ⊢
      have hBkR : ∀ {bk}, BackingRel (φBound cs.shared.heap.allocs.length) bk bk →
          BackingRel (φBound cs.shared.heap.allocs.length) (renameBacking πA bk) (renameBacking πA bk) := by
        intro bk hb; cases bk with
        | none | const _ => trivial
        | alloc id =>
          simp only [BackingRel, φBound] at hb; split at hb
          · simp [renameBacking, BackingRel, φBound, hFixA.lt ‹_›]
          · cases hb
      cases rv with
      | int _ | task _ => trivial
      | ptr op => cases op with | none => trivial | some p => exact ⟨rfl, hBkR hv.2⟩
      | buf b => exact ⟨rfl, rfl, rfl, hBkR hv.2.2.2⟩
  have hFrameR : ∀ {f}, KontFrameBound cs.shared.heap.allocs.length cs.tasks.length f →
      KontFrameBound cs.shared.heap.allocs.length cs.tasks.length (renameKontFrame πA πT f) := by
    intro f hB; cases f with
    | seq _ _ | restoreEnv _ | loopNext _ _ _ _ => exact hEnvR hB
    | freeOnExit id e => exact ⟨hFixA.lt hB.1, hEnvR hB.2⟩
    | joinLoop ch e =>
      refine ⟨fun c hc => ?_, hEnvR hB.2⟩
      obtain ⟨c0, hc0, rfl⟩ := List.mem_map.mp hc; exact hFixT.lt (hB.1 c0 hc0)
    | joinAsync c e => exact ⟨hFixT.lt hB.1, hEnvR hB.2⟩
  refine ⟨hWf', fun t ht => ?_, ?_⟩
  · rw [hLenA, hLenT]; simp only [renameConcState, renameTasks, List.mem_map] at ht
    obtain ⟨j, hj, rfl⟩ := ht; rw [List.mem_range] at hj
    have hInvLt := hFixT.inv_lt hj
    have hT0 := hInv.tasks_bound _ (List.getElem_mem hInvLt)
    rw [List.getElem?_eq_getElem hInvLt]
    cases hTk : cs.tasks[(πT.invFun ⟨j⟩).id] with
    | running _ _ _ =>
      rw [hTk] at hT0
      exact ⟨hEnvR hT0.1, fun f hf => by obtain ⟨f0, hf0, rfl⟩ := List.mem_map.mp hf; exact hFrameR (hT0.2 f0 hf0)⟩
    | returnOk _ | unwindFail _ _ =>
      rw [hTk] at hT0
      exact fun f hf => by obtain ⟨f0, hf0, rfl⟩ := List.mem_map.mp hf; exact hFrameR (hT0 f0 hf0)
    | done _ => trivial
  · rw [hLenA]; intro p id hBk hGe
    rcases p with ⟨bk, c⟩; cases hBk
    simp only [renameConcState, renameState, renameSems, renameBufPtr, renameBacking, IdPerm.symm, hFixA.inv_fixes hGe]
    exact hInv.sems_zero_ge ⟨.alloc id, c⟩ id rfl hGe

/-! ### Section 3: 6-Class `StepKind`, `StepFootprint`, `StepDisjoint`, and `swap_adjacent_steps` -/

structure StepFootprint where
  R : PhysCell → Prop
  W : PhysCell → Prop
  L : AllocId → Prop
  freed? : Option AllocId
  semPtrs : List BufPtr
  joinChildren : List TaskId

def StepFootprint.empty : StepFootprint where
  R := fun _ => False
  W := fun _ => False
  L := fun _ => False
  freed? := none
  semPtrs := []
  joinChildren := []

/-- Disjointness conditions enabling two adjacent `NoFailStep`s `(step₁ : cs₀ → cs₁, step₂ : cs₁ → cs₂)`
    to commute up to a local `(πA, πT)` permutation. -/
structure StepDisjoint (cs₀ : ConcState) (tid₁ tid₂ : TaskId)
    (fp₁ fp₂ : StepFootprint) : Prop where
  tid_ne : tid₁ ≠ tid₂
  tid2_old : tid₂.id < cs₀.tasks.length
  tid2_not_join1 : tid₂ ∉ fp₁.joinChildren
  tid1_not_join2 : tid₁ ∉ fp₂.joinChildren
  join1_old : ∀ c ∈ fp₁.joinChildren, c.id < cs₀.tasks.length
  join2_old : ∀ c ∈ fp₂.joinChildren, c.id < cs₀.tasks.length
  l1_old : ∀ id, fp₁.L id → id.id < cs₀.shared.heap.allocs.length
  l2_old : ∀ id, fp₂.L id → id.id < cs₀.shared.heap.allocs.length
  free1_old : ∀ id, fp₁.freed? = some id → id.id < cs₀.shared.heap.allocs.length
  free2_old : ∀ id, fp₂.freed? = some id → id.id < cs₀.shared.heap.allocs.length
  free1_disj : ∀ id, fp₁.freed? = some id → fp₂.freed? ≠ some id ∧ ¬ fp₂.L id
  free2_disj : ∀ id, fp₂.freed? = some id → ¬ fp₁.L id
  rw_disj1 : ∀ p, fp₁.W p → ¬ fp₂.R p ∧ ¬ fp₂.W p
  rw_disj2 : ∀ p, fp₂.W p → ¬ fp₁.R p ∧ ¬ fp₁.W p
  sem_disj : ∀ p ∈ fp₁.semPtrs, p ∉ fp₂.semPtrs

/-- Six-class orthogonal decomposition of any `NoFailStep` for concise `6 × 6` commutation. -/
inductive StepKind (opEnv : OpEnv) (tid : TaskId) (isPar : Bool)
    (cs cs' : ConcState) (fp : StepFootprint) : Prop where
  | pure (ts' : TaskStatus) :
      isPar = false →
      cs' = cs.setTask tid ts' →
      fp.freed? = none → fp.semPtrs = [] →
      (∀ id, ¬ fp.L id) → (∀ p, ¬ fp.R p ∧ ¬ fp.W p) →
      (∀ csB : ConcState, csB.tasks[tid.id]? = cs.tasks[tid.id]? →
        (∀ c ∈ fp.joinChildren, csB.isTaskDone c = cs.isTaskDone c ∧ csB.taskReturnCode? c = cs.taskReturnCode? c) →
        NoFailStep opEnv tid false csB (csB.setTask tid ts')) →
      StepKind opEnv tid isPar cs cs' fp
  | free (id : AllocId) (ts' : TaskStatus) :
      isPar = false →
      cs' = (cs.setTask tid ts').freeOnShared id →
      fp = { StepFootprint.empty with freed? := some id } →
      (∀ csB : ConcState, csB.tasks[tid.id]? = cs.tasks[tid.id]? →
        NoFailStep opEnv tid false csB ((csB.setTask tid ts').freeOnShared id)) →
      StepKind opEnv tid isPar cs cs' fp
  | alloc (dims : List DimVal) (es : Int) (stg : MemoryType)
      (sym : Var) (body : Stmt) (env : Env) (k : List KontFrame) :
      isPar = false →
      (let (id, buf, h') := cs.shared.heap.alloc dims es stg
       cs' = { cs.setTask tid (.running body (env.set sym (.buf buf)) (.freeOnExit id env :: k))
               with shared := { cs.shared with heap := h' } }) →
      fp = StepFootprint.empty →
      (∀ csB : ConcState, csB.tasks[tid.id]? = cs.tasks[tid.id]? →
        let (id, buf, h') := csB.shared.heap.alloc dims es stg
        NoFailStep opEnv tid false csB
          { csB.setTask tid (.running body (env.set sym (.buf buf)) (.freeOnExit id env :: k))
            with shared := { csB.shared with heap := h' } }) →
      StepKind opEnv tid isPar cs cs' fp
  | spawn (env : Env) (k : List KontFrame) (sym : Var) (body : Stmt) (iters : List Int) :
      isPar = true →
      cs' = spawnParallelLoop cs cs.shared tid env k sym body iters →
      fp = StepFootprint.empty →
      (∀ csB : ConcState, csB.tasks[tid.id]? = cs.tasks[tid.id]? →
        NoFailStep opEnv tid true csB (spawnParallelLoop csB csB.shared tid env k sym body iters)) →
      StepKind opEnv tid isPar cs cs' fp
  | sem (semStep : Semaphores → Semaphores → Prop) (ts' : TaskStatus) :
      isPar = false →
      SemStepSound semStep (fun p => p ∈ fp.semPtrs) →
      semStep cs.shared.sems cs'.shared.sems →
      cs' = { cs.setTask tid ts' with shared := { cs.shared with sems := cs'.shared.sems } } →
      fp.freed? = none → fp.joinChildren = [] →
      (∀ id, ¬ fp.L id) → (∀ p, ¬ fp.R p ∧ ¬ fp.W p) →
      (∀ (csB : ConcState) (s' : Semaphores),
        csB.tasks[tid.id]? = cs.tasks[tid.id]? → semStep csB.shared.sems s' →
        NoFailStep opEnv tid false csB { csB.setTask tid ts' with shared := { csB.shared with sems := s' } }) →
      StepKind opEnv tid isPar cs cs' fp
  | heapRW (hStep : Heap → Heap → Prop) (ts' : TaskStatus) :
      isPar = false →
      HeapStepSound hStep fp.R fp.W fp.L →
      hStep cs.shared.heap cs'.shared.heap →
      cs' = { cs.setTask tid ts' with shared := { cs.shared with heap := cs'.shared.heap } } →
      fp.freed? = none → fp.semPtrs = [] → fp.joinChildren = [] →
      (∀ (csB : ConcState) (h' : Heap),
        csB.tasks[tid.id]? = cs.tasks[tid.id]? → hStep csB.shared.heap h' →
        NoFailStep opEnv tid false csB { csB.setTask tid ts' with shared := { csB.shared with heap := h' } }) →
      StepKind opEnv tid isPar cs cs' fp

/-- Certified footprint for a single `NoFailStep`. -/
abbrev StepHasFootprint (opEnv : OpEnv) (tid : TaskId) (isPar : Bool)
    (cs cs' : ConcState) (fp : StepFootprint) : Prop :=
  StepKind opEnv tid isPar cs cs' fp

/-! #### Convenience Constructors for `StepHasFootprint` (used by `Footprint.lean`) -/

theorem stepHasFootprint_call {opEnv : OpEnv} {tid : TaskId} {cs : ConcState}
    {env : Env} {k : List KontFrame} {opId : OpId} {inSyms outSyms : List Var}
    {scalarExprs : List Expr} {attrs : CallAttrs} {inBufs outBufs : List BufferVal}
    {scalars : List Int} {sh₁ : RuntimeState} {opSpec : OpSpec} {h' : Heap}
    {R W : PhysCell → Prop} {L : AllocId → Prop}
    (hWf : ConcWf cs)
    (hAt : cs.tasks[tid.id]? = some (.running (.callStmt opId inSyms outSyms scalarExprs attrs) env k))
    (hIn : lookupBuffers env inSyms = .ok inBufs)
    (hOut : lookupBuffers env outSyms = .ok outBufs)
    (hSc : evalIntExprList opEnv.exprFns cs.isTaskDone env cs.shared scalarExprs = .ok (scalars, sh₁))
    (hOp : opEnv.ops opId = some opSpec)
    (hCb : cbSpec opSpec inBufs outBufs scalars sh₁.heap = .ok h')
    (hLoc : CallReadLocality opSpec inBufs outBufs scalars cs.shared.heap R L)
    (hRSub : ∀ id key, R (id, key) → L id) (hWSub : ∀ id key, W (id, key) → L id)
    (hLInOut : ∀ id, callLiveIds inBufs outBufs id → L id)
    (hWCov : ∀ id a key, cs.shared.heap.get? id = some a → CellInWrittenRegion outBufs id a.dims key → W (id, key)) :
    StepHasFootprint opEnv tid false cs
      { cs.setTask tid (.returnOk k) with shared := { sh₁ with heap := h' } }
      { R := R, W := W, L := L, freed? := none, semPtrs := [], joinChildren := [] } := by
  have hw := hWf _ (List.mem_of_getElem? hAt); simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
  obtain ⟨rfl, hScAll⟩ := evalIntExprList_rel_ok hw.1 (envValRel_refl _) hSc
  refine .heapRW _ (.returnOk k) rfl
    (cbSpec_heapStepSound hLoc hRSub hWSub hLInOut hWCov)
    ⟨heapDimsEqOn_refl L cs.shared.heap, hCb⟩ rfl rfl rfl rfl (fun csB hB' hAtB ⟨_, hCbB⟩ => ?_)
  have hScB := (evalIntExprList_td opEnv.exprFns csB.isTaskDone cs.isTaskDone hw.1).trans (hScAll csB.shared)
  exact .step_call_ok (hAtB.trans hAt) hIn hOut hScB hOp hCbB

private theorem execCopyStep_nonHeap_and_retarget {fnEnv : PureExprEnv} {td : TaskId → Bool} {env : Env}
    {srcBuf dstBuf : BufferVal} {srcX : List Expr} {dstX : List Var} {padBuf? : Option BufferVal}
    (hPure : isPureExprList srcX = true) {a b : RuntimeState} {c : Coord}
    (hStep : execCopyStep fnEnv td env srcBuf dstBuf srcX dstX padBuf? a c = .ok b) :
    (b.sems = a.sems ∧ b.trace = a.trace ∧ b.nextTraceToken = a.nextTraceToken) ∧
    (∀ s' tr' nt', execCopyStep fnEnv td env srcBuf dstBuf srcX dstX padBuf? ⟨a.heap, s', tr', nt'⟩ c =
      .ok ⟨b.heap, s', tr', nt'⟩) := by
  unfold execCopyStep at hStep ⊢
  simp only [bind, Except.bind] at hStep ⊢
  cases hEv : evalIntExprList fnEnv td (bindOutputCoords env dstX c) a srcX with
  | error _ => rw [hEv] at hStep; cases hStep
  | ok p =>
    rcases p with ⟨cSrc, a1⟩
    obtain ⟨rfl, hEvAll⟩ := evalIntExprList_rel_ok hPure (envValRel_refl _) hEv
    rw [hEv] at hStep; dsimp only at hStep
    by_cases hIn : (!srcBuf.isNull && srcBuf.containsCoord cSrc) = true
    · simp only [hIn, ↓reduceIte] at hStep
      cases hR : a1.heap.readBuf srcBuf cSrc with
      | none => simp only [hR] at hStep; cases hStep
      | some val =>
        simp only [hR] at hStep
        cases hW : a1.heap.writeBuf dstBuf c val with
        | none => simp only [hW] at hStep; cases hStep
        | some h2 =>
          simp only [hW] at hStep; cases hStep
          exact ⟨⟨rfl, rfl, rfl⟩, fun s' tr' nt' => by simp [hEvAll ⟨a1.heap, s', tr', nt'⟩, hIn, hR, hW]⟩
    · simp only [Bool.not_eq_true] at hIn
      simp only [hIn, Bool.false_eq_true, ↓reduceIte] at hStep
      cases padBuf? with
      | none =>
        cases hStep
        exact ⟨⟨rfl, rfl, rfl⟩, fun s' tr' nt' => by simp [hEvAll ⟨b.heap, s', tr', nt'⟩, hIn]⟩
      | some pb =>
        dsimp only at hStep
        by_cases hPIn : (!pb.isNull && pb.containsCoord c) = true
        · simp only [hPIn, ↓reduceIte] at hStep
          cases hR : a1.heap.readBuf pb c with
          | none => simp only [hR] at hStep; cases hStep
          | some val =>
            simp only [hR] at hStep
            cases hW : a1.heap.writeBuf dstBuf c val with
            | none => simp only [hW] at hStep; cases hStep
            | some h2 =>
              simp only [hW] at hStep; cases hStep
              exact ⟨⟨rfl, rfl, rfl⟩, fun s' tr' nt' => by simp [hEvAll ⟨a1.heap, s', tr', nt'⟩, hIn, hPIn, hR, hW]⟩
        · simp only [Bool.not_eq_true] at hPIn
          simp only [hPIn, Bool.false_eq_true, ↓reduceIte] at hStep; cases hStep

theorem execCopyStmt_nonHeap_and_retarget {fnEnv : PureExprEnv} {td : TaskId → Bool} {env : Env}
    {srcBuf dstBuf : BufferVal} {srcX : List Expr} {dstX : List Var} {padBuf? : Option BufferVal}
    (hPure : isPureExprList srcX = true) {stA stB : RuntimeState}
    (hCopy : execCopyStmt fnEnv td env stA srcBuf srcX dstBuf dstX padBuf? = .ok stB) :
    (stB.sems = stA.sems ∧ stB.trace = stA.trace ∧ stB.nextTraceToken = stA.nextTraceToken) ∧
    (∀ s' tr' nt', execCopyStmt fnEnv td env ⟨stA.heap, s', tr', nt'⟩ srcBuf srcX dstBuf dstX padBuf? =
      .ok ⟨stB.heap, s', tr', nt'⟩) := by
  by_cases hEmpty : (dstBuf.isEmpty || dstBuf.isNull) = true
  · simp only [execCopyStmt, hEmpty, ↓reduceIte] at hCopy ⊢
    cases hCopy; exact ⟨⟨rfl, rfl, rfl⟩, fun _ _ _ => rfl⟩
  · rw [execCopyStmt_eq_foldlM _ _ _ _ _ _ _ _ _ hEmpty] at hCopy
    suffices ∀ (coords : List Coord) (a b : RuntimeState),
        coords.foldlM (execCopyStep fnEnv td env srcBuf dstBuf srcX dstX padBuf?) a = .ok b →
        (b.sems = a.sems ∧ b.trace = a.trace ∧ b.nextTraceToken = a.nextTraceToken) ∧
        (∀ s' tr' nt', coords.foldlM (execCopyStep fnEnv td env srcBuf dstBuf srcX dstX padBuf?)
          ⟨a.heap, s', tr', nt'⟩ = .ok ⟨b.heap, s', tr', nt'⟩) by
      obtain ⟨h1, h2⟩ := this _ stA stB hCopy
      exact ⟨h1, fun s' tr' nt' => by rw [execCopyStmt_eq_foldlM _ _ _ _ _ _ _ _ _ hEmpty]; exact h2 s' tr' nt'⟩
    intro coords; induction coords with
    | nil => intro a b h0; cases h0; exact ⟨⟨rfl, rfl, rfl⟩, fun _ _ _ => rfl⟩
    | cons c rest ih =>
      intro a b h0; simp only [List.foldlM_cons, bind, Except.bind] at h0
      cases h1 : execCopyStep fnEnv td env srcBuf dstBuf srcX dstX padBuf? a c with
      | error _ => rw [h1] at h0; cases h0
      | ok aMid =>
        rw [h1] at h0
        obtain ⟨hMidEq, hStepRet⟩ := execCopyStep_nonHeap_and_retarget hPure h1
        obtain ⟨hB, hRestRet⟩ := ih aMid b h0
        refine ⟨⟨hB.1.trans hMidEq.1, hB.2.1.trans hMidEq.2.1, hB.2.2.trans hMidEq.2.2⟩, fun s' tr' nt' => ?_⟩
        simp only [List.foldlM_cons, bind, Except.bind, hStepRet s' tr' nt']
        exact hRestRet s' tr' nt'

theorem stepHasFootprint_copy {opEnv : OpEnv} {tid : TaskId} {cs : ConcState}
    {env : Env} {k : List KontFrame} {copyOpId : Option CopyOpId} {src dst : Var}
    {srcX : List Expr} {dstX : List Var} {pad? : Option Var}
    {srcBuf dstBuf : BufferVal} {padBuf? : Option BufferVal} {sh' : RuntimeState}
    (hWf : ConcWf cs)
    (hAt : cs.tasks[tid.id]? = some (.running (.copyStmt copyOpId src srcX dst dstX pad?) env k))
    (hSrc : env.lookupBuf src = some srcBuf) (hDst : env.lookupBuf dst = some dstBuf)
    (hPad : match (generalizing := false) pad? with | none => padBuf? = none | some pv => ∃ pb, env.lookupBuf pv = some pb ∧ padBuf? = some pb)
    (hCopy : execCopyStmt opEnv.exprFns cs.isTaskDone env cs.shared srcBuf srcX dstBuf dstX padBuf? = .ok sh') :
    StepHasFootprint opEnv tid false cs
      { cs.setTask tid (.returnOk k) with shared := sh' }
      { R := copyReadCells opEnv.exprFns env srcBuf srcX dstBuf dstX padBuf? cs.shared.heap
        W := copyWriteCells dstBuf cs.shared.heap
        L := copyLiveIds srcBuf dstBuf padBuf?
        freed? := none, semPtrs := [], joinChildren := [] } := by
  have hw := hWf _ (List.mem_of_getElem? hAt); simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
  obtain ⟨hCopyNonHeap, hRetarget⟩ := execCopyStmt_nonHeap_and_retarget hw.1 hCopy
  have hCopy0 := hRetarget Semaphores.empty [] 0
  rcases hSh : cs.shared with ⟨h0, s0, tr0, nt0⟩
  rcases sh' with ⟨h1, s1, tr1, nt1⟩
  simp only [hSh] at hCopyNonHeap hCopy0
  rcases hCopyNonHeap with ⟨rfl, rfl, rfl⟩
  refine .heapRW _ (.returnOk k) rfl
    (execCopyStmt_heapStepSound (fnEnv := opEnv.exprFns) (td := cs.isTaskDone) (env := env)
      (sems := Semaphores.empty) (hRef := h0) hw.1)
    (by simpa [hSh] using And.intro (heapDimsEqOn_refl _ h0) hCopy0)
    (by simp [hSh]) rfl rfl rfl (fun csB hB' hAtB ⟨_, hCB⟩ => ?_)
  have hCB1 := (execCopyStmt_nonHeap_and_retarget hw.1 hCB).2 csB.shared.sems csB.shared.trace csB.shared.nextTraceToken
  have hCB2 := (execCopyStmt_td opEnv.exprFns csB.isTaskDone cs.isTaskDone hw.1).trans hCB1
  exact .step_copy (hAtB.trans hAt) hSrc hDst hPad hCB2

theorem stepHasFootprint_check {opEnv : OpEnv} {tid : TaskId} {cs : ConcState}
    {env : Env} {k : List KontFrame} {cond : Expr} {v : RuntimeVal} {sh₁ : RuntimeState}
    (hWf : ConcWf cs)
    (hAt : cs.tasks[tid.id]? = some (.running (.check cond) env k))
    (hEv : evalExpr opEnv.exprFns cs.isTaskDone env cs.shared cond = .ok (v, sh₁))
    (hTr : v.isTruthy = true) :
    ∃ ptrs,
      SyncCheckPtrsRel opEnv.exprFns cs.isTaskDone env cond ptrs ∧
      (∀ id, (∃ p ∈ ptrs, p.backing = .alloc id) →
        ∀ (P : AllocId → Prop) [DecidablePred P],
          EnvValRel (fun a => if P a then some a else none) env env → P id) ∧
      StepHasFootprint opEnv tid false cs
        { cs.setTask tid (.returnOk k) with shared := sh₁ }
        { StepFootprint.empty with semPtrs := ptrs } := by
  have hw := hWf _ (List.mem_of_getElem? hAt); simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
  have hPres := evalSyncCheck_preserves_nonSems hw.1 hEv
  rcases hSh : cs.shared with ⟨h0, s0, tr0, nt0⟩
  rcases sh₁ with ⟨h1, s1, tr1, nt1⟩
  simp only [hSh] at hPres hEv
  rcases hPres with ⟨rfl, rfl, rfl⟩
  obtain ⟨ptrs, hPtrsRel, hPtrBd, hSemS, hEval⟩ := evalSyncCheck_semStepSound hw.1 hEv
  refine ⟨ptrs, hPtrsRel, hPtrBd, .sem _ (.returnOk k) rfl hSemS (by simpa [hSh] using hEval) (by simp [hSh]) rfl rfl
    (fun _ h => h) (fun _ => ⟨id, id⟩) (fun csB sB' hAtB hStepB => ?_)⟩
  rcases hShB : csB.shared with ⟨hB0, sB0, trB0, ntB0⟩
  simp only [hShB] at hStepB
  have hEvB := (evalSyncCheck_td opEnv.exprFns csB.isTaskDone cs.isTaskDone hw.1).trans (hStepB hB0 trB0 ntB0)
  exact .step_check_pass (hAtB.trans hAt) (by simpa [hShB] using hEvB) hTr

theorem stepHasFootprint_other {opEnv : OpEnv} {tid : TaskId} {isPar : Bool}
    {cs cs' : ConcState} (hWf : ConcWf cs) (hStep : NoFailStep opEnv tid isPar cs cs')
    (hNotCall : ∀ env k op ins outs sc attrs, cs.tasks[tid.id]? ≠ some (.running (.callStmt op ins outs sc attrs) env k))
    (hNotCopy : ∀ env k cid s sx d dx p, cs.tasks[tid.id]? ≠ some (.running (.copyStmt cid s sx d dx p) env k))
    (hNotCheck : ∀ env k cond, cs.tasks[tid.id]? ≠ some (.running (.check cond) env k)) :
    ∃ fp,
      (∀ id, ¬ fp.L id) ∧ (∀ p, ¬ fp.R p ∧ ¬ fp.W p) ∧ fp.semPtrs = [] ∧
      (∀ id, fp.freed? = some id → ∃ sv k, cs.tasks[tid.id]? = some (.returnOk (.freeOnExit id sv :: k))) ∧
      (∀ c ∈ fp.joinChildren, ∃ ch sv k, cs.tasks[tid.id]? = some (.returnOk (.joinLoop ch sv :: k)) ∧ c ∈ ch) ∧
      StepHasFootprint opEnv tid isPar cs cs' fp := by
  have hWfAt : ∀ {ts}, cs.tasks[tid.id]? = some ts → ts.syncWellFormed = true :=
    fun h => hWf _ (List.mem_of_getElem? h)
  cases hStep with
  | step_call_ok hAt _ _ _ _ _ => exact False.elim (hNotCall _ _ _ _ _ _ _ hAt)
  | step_copy hAt _ _ _ _ => exact False.elim (hNotCopy _ _ _ _ _ _ _ _ hAt)
  | step_check_pass hAt _ _ => exact False.elim (hNotCheck _ _ _ hAt)
  | ret_done hAt =>
    exact ⟨StepFootprint.empty, fun _ h => h, fun _ => ⟨id, id⟩, rfl, (fun _ h => by cases h), (fun _ h => by cases h),
      .pure _ rfl rfl rfl rfl (fun _ h => h) (fun _ => ⟨id, id⟩) (fun _ hB _ => .ret_done (hB.trans hAt))⟩
  | ret_seq_nil hAt =>
    exact ⟨StepFootprint.empty, fun _ h => h, fun _ => ⟨id, id⟩, rfl, (fun _ h => by cases h), (fun _ h => by cases h),
      .pure _ rfl rfl rfl rfl (fun _ h => h) (fun _ => ⟨id, id⟩) (fun _ hB _ => .ret_seq_nil (hB.trans hAt))⟩
  | ret_seq_cons hAt =>
    exact ⟨StepFootprint.empty, fun _ h => h, fun _ => ⟨id, id⟩, rfl, (fun _ h => by cases h), (fun _ h => by cases h),
      .pure _ rfl rfl rfl rfl (fun _ h => h) (fun _ => ⟨id, id⟩) (fun _ hB _ => .ret_seq_cons (hB.trans hAt))⟩
  | ret_restoreEnv hAt =>
    exact ⟨StepFootprint.empty, fun _ h => h, fun _ => ⟨id, id⟩, rfl, (fun _ h => by cases h), (fun _ h => by cases h),
      .pure _ rfl rfl rfl rfl (fun _ h => h) (fun _ => ⟨id, id⟩) (fun _ hB _ => .ret_restoreEnv (hB.trans hAt))⟩
  | ret_freeOnExit hAt =>
    exact ⟨{ StepFootprint.empty with freed? := some _ }, fun _ h => h, fun _ => ⟨id, id⟩, rfl,
      (fun _ h => by cases h; exact ⟨_, _, hAt⟩), (fun _ h => by cases h),
      .free _ _ rfl rfl rfl (fun _ hB => .ret_freeOnExit (hB.trans hAt))⟩
  | ret_loopNext_nil hAt =>
    exact ⟨StepFootprint.empty, fun _ h => h, fun _ => ⟨id, id⟩, rfl, (fun _ h => by cases h), (fun _ h => by cases h),
      .pure _ rfl rfl rfl rfl (fun _ h => h) (fun _ => ⟨id, id⟩) (fun _ hB _ => .ret_loopNext_nil (hB.trans hAt))⟩
  | ret_loopNext_cons hAt =>
    exact ⟨StepFootprint.empty, fun _ h => h, fun _ => ⟨id, id⟩, rfl, (fun _ h => by cases h), (fun _ h => by cases h),
      .pure _ rfl rfl rfl rfl (fun _ h => h) (fun _ => ⟨id, id⟩) (fun _ hB _ => .ret_loopNext_cons (hB.trans hAt))⟩
  | @ret_joinLoop _ _ ch sv k hAt hAll hFc =>
    refine ⟨{ StepFootprint.empty with joinChildren := ch }, fun _ h => h, fun _ => ⟨id, id⟩, rfl,
      (fun _ h => by cases h), (fun c hc => ⟨ch, sv, k, hAt, hc⟩),
      .pure _ rfl rfl rfl rfl (fun _ h => h) (fun _ => ⟨id, id⟩) (fun csB hB hChEq => ?_)⟩
    have hAllB : csB.allDone ch = true := by
      unfold ConcState.allDone at hAll ⊢; rw [List.all_eq_true] at hAll ⊢
      intro c hc; rw [(hChEq c hc).1]; exact hAll c hc
    have hFcB : csB.firstFailureCode ch = 0 := by
      rw [← hFc]; unfold ConcState.firstFailureCode
      suffices ∀ (xs : List TaskId) (acc : Int), (∀ c ∈ xs, csB.taskReturnCode? c = cs.taskReturnCode? c) →
          xs.foldl (fun a t => if a != 0 then a else match csB.taskReturnCode? t with | some c => c | none => 0) acc =
          xs.foldl (fun a t => if a != 0 then a else match cs.taskReturnCode? t with | some c => c | none => 0) acc from
        this ch 0 (fun c hc => (hChEq c hc).2)
      intro xs; induction xs with
      | nil => intro _ _; rfl
      | cons c r ih =>
        intro acc hEq; simp only [List.foldl_cons, hEq c List.mem_cons_self]
        exact ih _ (fun x hx => hEq x (List.mem_cons_of_mem _ hx))
    exact .ret_joinLoop (hB.trans hAt) hAllB hFcB
  | step_nop hAt =>
    exact ⟨StepFootprint.empty, fun _ h => h, fun _ => ⟨id, id⟩, rfl, (fun _ h => by cases h), (fun _ h => by cases h),
      .pure _ rfl rfl rfl rfl (fun _ h => h) (fun _ => ⟨id, id⟩) (fun _ hB _ => .step_nop (hB.trans hAt))⟩
  | step_block hAt =>
    exact ⟨StepFootprint.empty, fun _ h => h, fun _ => ⟨id, id⟩, rfl, (fun _ h => by cases h), (fun _ h => by cases h),
      .pure _ rfl rfl rfl rfl (fun _ h => h) (fun _ => ⟨id, id⟩) (fun _ hB _ => .step_block (hB.trans hAt))⟩
  | step_let hAt hLets =>
    have hw := hWfAt hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    obtain ⟨rfl, _, _, hAll⟩ := evalLetExprBindings_rel_ok hw.1.1 (envValRel_refl _) hLets
    have hEq := hAll cs.shared; rw [hLets, Except.ok.injEq, Prod.mk.injEq] at hEq; cases hEq.1
    exact ⟨StepFootprint.empty, fun _ h => h, fun _ => ⟨id, id⟩, rfl, (fun _ h => by cases h), (fun _ h => by cases h),
      .pure _ rfl rfl rfl rfl (fun _ h => h) (fun _ => ⟨id, id⟩) (fun csB hB _ =>
        .step_let (hB.trans hAt) ((evalLetExprBindings_td opEnv.exprFns csB.isTaskDone cs.isTaskDone hw.1.1).trans (hAll csB.shared)))⟩
  | step_loop_serial hAt hMw hBnd hStp hIt =>
    have hw := hWfAt hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    obtain ⟨rfl, hMwA⟩ := evalIntExpr_rel_ok hw.1.1.1.1 (envValRel_refl _) hMw
    obtain ⟨rfl, hBndA⟩ := evalIntervalExpr_rel_ok hw.1.1.1.2 (envValRel_refl _) hBnd
    obtain ⟨rfl, hStpA⟩ := evalOptIntExpr_rel_ok hw.1.1.2 (envValRel_refl _) hStp
    exact ⟨StepFootprint.empty, fun _ h => h, fun _ => ⟨id, id⟩, rfl, (fun _ h => by cases h), (fun _ h => by cases h),
      .pure _ rfl rfl rfl rfl (fun _ h => h) (fun _ => ⟨id, id⟩) (fun csB hB _ =>
        .step_loop_serial (hB.trans hAt)
          ((evalIntExpr_td opEnv.exprFns csB.isTaskDone cs.isTaskDone hw.1.1.1.1).trans (hMwA csB.shared))
          ((evalIntervalExpr_td opEnv.exprFns csB.isTaskDone cs.isTaskDone hw.1.1.1.2).trans (hBndA csB.shared))
          ((evalOptIntExpr_td opEnv.exprFns csB.isTaskDone cs.isTaskDone hw.1.1.2).trans (hStpA csB.shared)) hIt)⟩
  | step_loop_parallel hAt hMw hBnd hStp hIt hMwGt hItGt =>
    have hw := hWfAt hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    obtain ⟨rfl, hMwA⟩ := evalIntExpr_rel_ok hw.1.1.1.1 (envValRel_refl _) hMw
    obtain ⟨rfl, hBndA⟩ := evalIntervalExpr_rel_ok hw.1.1.1.2 (envValRel_refl _) hBnd
    obtain ⟨rfl, hStpA⟩ := evalOptIntExpr_rel_ok hw.1.1.2 (envValRel_refl _) hStp
    exact ⟨StepFootprint.empty, fun _ h => h, fun _ => ⟨id, id⟩, rfl, (fun _ h => by cases h), (fun _ h => by cases h),
      .spawn _ _ _ _ _ rfl rfl rfl (fun csB hB =>
        .step_loop_parallel (hB.trans hAt)
          ((evalIntExpr_td opEnv.exprFns csB.isTaskDone cs.isTaskDone hw.1.1.1.1).trans (hMwA csB.shared))
          ((evalIntervalExpr_td opEnv.exprFns csB.isTaskDone cs.isTaskDone hw.1.1.1.2).trans (hBndA csB.shared))
          ((evalOptIntExpr_td opEnv.exprFns csB.isTaskDone cs.isTaskDone hw.1.1.2).trans (hStpA csB.shared)) hIt hMwGt hItGt)⟩
  | step_allocate_ok hAt hEs hDs hGe hExt hAl =>
    have hw := hWfAt hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    obtain ⟨rfl, hEsA⟩ := evalIntExpr_rel_ok hw.1.1.1 (envValRel_refl _) hEs
    obtain ⟨rfl, hDsA⟩ := evalDimExprs_rel_ok hw.1.1.2 (envValRel_refl _) hDs
    exact ⟨StepFootprint.empty, fun _ h => h, fun _ => ⟨id, id⟩, rfl, (fun _ h => by cases h), (fun _ h => by cases h),
      .alloc _ _ _ _ _ _ _ rfl (by rw [hAl]) rfl (fun csB hB => by
        dsimp only
        exact .step_allocate_ok (hB.trans hAt)
          ((evalIntExpr_td opEnv.exprFns csB.isTaskDone cs.isTaskDone hw.1.1.1).trans (hEsA csB.shared))
          ((evalDimExprs_td opEnv.exprFns csB.isTaskDone cs.isTaskDone hw.1.1.2).trans (hDsA csB.shared)) hGe hExt rfl)⟩
  | @step_makeBuffer_ok _ _ env k sym baseE? esE? dimExprs body elemSize baseVal? rawDims buf sh₁ sh₂ sh₃ hAt hEs hBase hDs hBld hVal =>
    have hw := hWfAt hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    obtain ⟨rfl, hEsA⟩ := evalOptIntExpr_rel_ok hw.1.1.1.2 (envValRel_refl _) hEs
    have hBaseA : sh₂ = cs.shared ∧ ∀ csB : ConcState,
        match (generalizing := false) baseE? with
        | none => baseVal? = none ∧ csB.shared = csB.shared
        | some be => ∃ bv, evalExpr opEnv.exprFns csB.isTaskDone env csB.shared be = .ok (bv, csB.shared) ∧ baseVal? = some bv := by
      cases baseE? with
      | none => exact ⟨hBase.2, fun _ => ⟨hBase.1, rfl⟩⟩
      | some be =>
        obtain ⟨bv, hEv, hEq⟩ := hBase
        obtain ⟨rfl, bv2, _, hAll⟩ := evalExpr_rel_ok hw.1.1.1.1 (envValRel_refl _) hEv
        have hEq2 := hAll cs.shared; rw [hEv, Except.ok.injEq, Prod.mk.injEq] at hEq2; cases hEq2.1
        refine ⟨rfl, fun csB => ⟨bv, ?_, hEq⟩⟩
        rw [evalExpr_eq_evalPureExpr hw.1.1.1.1]
        have h1 := hAll csB.shared; rw [evalExpr_eq_evalPureExpr hw.1.1.1.1] at h1; exact h1
    rcases hBaseA with ⟨rfl, hBA⟩
    obtain ⟨rfl, hDsA⟩ := evalDimExprs_rel_ok hw.1.1.2 (envValRel_refl _) hDs
    exact ⟨StepFootprint.empty, fun _ h => h, fun _ => ⟨id, id⟩, rfl, (fun _ h => by cases h), (fun _ h => by cases h),
      .pure _ rfl rfl rfl rfl (fun _ h => h) (fun _ => ⟨id, id⟩) (fun csB hB _ =>
        .step_makeBuffer_ok (hB.trans hAt)
          ((evalOptIntExpr_td opEnv.exprFns csB.isTaskDone cs.isTaskDone hw.1.1.1.2).trans (hEsA csB.shared))
          (hBA csB)
          ((evalDimExprs_td opEnv.exprFns csB.isTaskDone cs.isTaskDone hw.1.1.2).trans (hDsA csB.shared)) hBld hVal)⟩
  | step_cloneBuffer hAt hLk =>
    exact ⟨StepFootprint.empty, fun _ h => h, fun _ => ⟨id, id⟩, rfl, (fun _ h => by cases h), (fun _ h => by cases h),
      .pure _ rfl rfl rfl rfl (fun _ h => h) (fun _ => ⟨id, id⟩) (fun _ hB _ => .step_cloneBuffer (hB.trans hAt) hLk)⟩
  | step_cropBuffer hAt hLk hEv =>
    have hw := hWfAt hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    obtain ⟨rfl, hEvA⟩ := evalOptIntervalList_rel_ok hw.1.1 (envValRel_refl _) hEv
    exact ⟨StepFootprint.empty, fun _ h => h, fun _ => ⟨id, id⟩, rfl, (fun _ h => by cases h), (fun _ h => by cases h),
      .pure _ rfl rfl rfl rfl (fun _ h => h) (fun _ => ⟨id, id⟩) (fun csB hB _ =>
        .step_cropBuffer (hB.trans hAt) hLk ((evalOptIntervalList_td opEnv.exprFns csB.isTaskDone cs.isTaskDone hw.1.1).trans (hEvA csB.shared)))⟩
  | step_cropDim hAt hLk hEv =>
    have hw := hWfAt hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    obtain ⟨rfl, hEvA⟩ := evalIntervalExprWithDefault_rel_ok hw.1.1 (envValRel_refl _) hEv
    exact ⟨StepFootprint.empty, fun _ h => h, fun _ => ⟨id, id⟩, rfl, (fun _ h => by cases h), (fun _ h => by cases h),
      .pure _ rfl rfl rfl rfl (fun _ h => h) (fun _ => ⟨id, id⟩) (fun csB hB _ =>
        .step_cropDim (hB.trans hAt) hLk ((evalIntervalExprWithDefault_td opEnv.exprFns csB.isTaskDone cs.isTaskDone hw.1.1).trans (hEvA csB.shared)))⟩
  | step_sliceBuffer hAt hLk hEv =>
    have hw := hWfAt hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    obtain ⟨rfl, hEvA⟩ := evalOptIntExprList_rel_ok hw.1.1 (envValRel_refl _) hEv
    exact ⟨StepFootprint.empty, fun _ h => h, fun _ => ⟨id, id⟩, rfl, (fun _ h => by cases h), (fun _ h => by cases h),
      .pure _ rfl rfl rfl rfl (fun _ h => h) (fun _ => ⟨id, id⟩) (fun csB hB _ =>
        .step_sliceBuffer (hB.trans hAt) hLk ((evalOptIntExprList_td opEnv.exprFns csB.isTaskDone cs.isTaskDone hw.1.1).trans (hEvA csB.shared)))⟩
  | step_sliceDim hAt hLk hEv =>
    have hw := hWfAt hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    obtain ⟨rfl, hEvA⟩ := evalIntExpr_rel_ok hw.1.1 (envValRel_refl _) hEv
    exact ⟨StepFootprint.empty, fun _ h => h, fun _ => ⟨id, id⟩, rfl, (fun _ h => by cases h), (fun _ h => by cases h),
      .pure _ rfl rfl rfl rfl (fun _ h => h) (fun _ => ⟨id, id⟩) (fun csB hB _ =>
        .step_sliceDim (hB.trans hAt) hLk ((evalIntExpr_td opEnv.exprFns csB.isTaskDone cs.isTaskDone hw.1.1).trans (hEvA csB.shared)))⟩
  | step_transpose hAt hLk =>
    exact ⟨StepFootprint.empty, fun _ h => h, fun _ => ⟨id, id⟩, rfl, (fun _ h => by cases h), (fun _ h => by cases h),
      .pure _ rfl rfl rfl rfl (fun _ h => h) (fun _ => ⟨id, id⟩) (fun _ hB _ => .step_transpose (hB.trans hAt) hLk)⟩

end Slinky.Builder
