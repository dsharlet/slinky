/-
Machine metadata & semaphore-mode setup for the concurrent adjacent-inversion disjointness oracle:
1. `OuterMetaInv` (outer `< N₀` allocation metadata stability) and `ConcCoordMapInRange`.
2. `OnlySemVars` extraction for data-parallel loops (`mode1_bodyOpt_onlySemVars`) and
   `PipeSemSpec` / `OuterWrapperStmt` / `WorkerStageInv` construction for pipelined loops
   (`mode2_pipeSemSpec`, `mode2_stage_idx_lt`).
-/

module

public import Slinky.Builder.Concurrency.PipeStage
public import Slinky.Builder.Concurrency.Prefix

@[expose] public section

namespace Slinky.Builder

/-! ### Section 1: `OuterMetaInv` & `ConcCoordMapInRange` -/

/-- Allocation metadata stability on all pre-loop outer allocations (`id.id < N₀`). -/
structure OuterMetaInv (N₀ : Nat) (h₀ h : Heap) : Prop where
  n0_le_h0 : N₀ ≤ h₀.allocs.length
  n0_le_h : N₀ ≤ h.allocs.length
  meta_eq : ∀ id : AllocId, id.id < N₀ → ∀ a₀, h₀.get? id = some a₀ →
    ∃ a, h.get? id = some a ∧ AllocMetaEq a₀ a

theorem outerMetaInv_refl {N₀ : Nat} {h : Heap} (hLe : N₀ ≤ h.allocs.length) :
    OuterMetaInv N₀ h h :=
  ⟨hLe, hLe, fun _ _ a₀ hg => ⟨a₀, hg, ⟨rfl, rfl, rfl, rfl⟩⟩⟩

theorem outerMetaInv_trans {N₀ : Nat} {h₀ h₁ h₂ : Heap}
    (h01 : OuterMetaInv N₀ h₀ h₁) (h12 : OuterMetaInv N₀ h₁ h₂) : OuterMetaInv N₀ h₀ h₂ :=
  ⟨h01.n0_le_h0, h12.n0_le_h, fun id hLt a₀ hg0 =>
    let ⟨a₁, hg1, hm1⟩ := h01.meta_eq id hLt a₀ hg0
    let ⟨a₂, hg2, hm2⟩ := h12.meta_eq id hLt a₁ hg1
    ⟨a₂, hg2, ⟨hm1.1.trans hm2.1, hm1.2.1.trans hm2.2.1, hm1.2.2.1.trans hm2.2.2.1, hm1.2.2.2.trans hm2.2.2.2⟩⟩⟩

private theorem writeBuf_preserves_outerMeta {h h' : Heap} {b : BufferVal} {coord : Coord} {v : Val} {N₀ : Nat}
    (hLe : N₀ ≤ h.allocs.length) (hW : h.writeBuf b coord v = some h') : OuterMetaInv N₀ h h' := by
  unfold Heap.writeBuf at hW
  split at hW; · cases hW
  cases hBk : b.backing with
  | none | const _ => simp [hBk] at hW
  | alloc id =>
    simp only [hBk] at hW
    cases hg : h.get? id with
    | none => simp [hg] at hW
    | some a =>
      simp only [hg] at hW; split at hW; swap; · cases hW
      simp only [Option.some.injEq] at hW; subst h'
      have hLtId := (List.getElem?_eq_some_iff.mp hg).1
      refine ⟨hLe, by simp [hLe], fun id' hLt' a₀ hg0 => ?_⟩
      by_cases hEq : id' = id
      · subst hEq; rw [hg, Option.some.injEq] at hg0; subst a₀
        exact ⟨a.write (b.toAllocCoord coord) v, by simp [Heap.get?, List.getElem?_set_self hLtId],
          ⟨rfl, rfl, rfl, rfl⟩⟩
      · have hNe : id.id ≠ id'.id := fun h => hEq (by cases id; cases id'; simp_all)
        exact ⟨a₀, by simpa [Heap.get?, List.getElem?_set_ne hNe] using hg0, ⟨rfl, rfl, rfl, rfl⟩⟩

private theorem execCopyStep_preserves_outerMeta {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {env : Env} {srcBuf dstBuf : BufferVal} {srcX : List Expr} {dstX : List Var}
    {padBuf? : Option BufferVal} {st st' : RuntimeState} {c : Coord} {N₀ : Nat}
    (hPure : isPureExprList srcX = true) (hN0 : N₀ ≤ st.heap.allocs.length)
    (hStep : execCopyStep fnEnv td env srcBuf dstBuf srcX dstX padBuf? st c = .ok st') :
    OuterMetaInv N₀ st.heap st'.heap := by
  unfold execCopyStep at hStep; simp only [bind, Except.bind] at hStep
  cases hEv : evalIntExprList fnEnv td (bindOutputCoords env dstX c) st srcX with
  | error _ => rw [hEv] at hStep; cases hStep
  | ok p =>
    rcases p with ⟨cSrc, st1⟩; rw [hEv] at hStep; dsimp only at hStep
    have hSt1 : st1 = st := (evalIntExprList_rel_ok hPure (envValRel_refl _) hEv).1; subst st1
    split at hStep
    · cases hR : st.heap.readBuf srcBuf cSrc with
      | none => simp [hR] at hStep
      | some val =>
        simp only [hR] at hStep
        cases hW : st.heap.writeBuf dstBuf c val with
        | none => simp [hW] at hStep
        | some h2 => simp only [hW, Except.ok.injEq] at hStep; subst st'; exact writeBuf_preserves_outerMeta hN0 hW
    · cases padBuf? with
      | none => simp only [Except.ok.injEq] at hStep; subst st'; exact outerMetaInv_refl hN0
      | some pb =>
        dsimp only at hStep; split at hStep
        · cases hR : st.heap.readBuf pb c with
          | none => simp [hR] at hStep
          | some val =>
            simp only [hR] at hStep
            cases hW : st.heap.writeBuf dstBuf c val with
            | none => simp [hW] at hStep
            | some h2 => simp only [hW, Except.ok.injEq] at hStep; subst st'; exact writeBuf_preserves_outerMeta hN0 hW
        · cases hStep

private theorem execCopyStmt_preserves_outerMeta {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {env : Env} {srcBuf dstBuf : BufferVal} {srcX : List Expr} {dstX : List Var}
    {padBuf? : Option BufferVal} {st st' : RuntimeState} {N₀ : Nat}
    (hPure : isPureExprList srcX = true) (hN0 : N₀ ≤ st.heap.allocs.length)
    (hCopy : execCopyStmt fnEnv td env st srcBuf srcX dstBuf dstX padBuf? = .ok st') :
    OuterMetaInv N₀ st.heap st'.heap := by
  by_cases hEmp : (dstBuf.isEmpty || dstBuf.isNull) = true
  · simp only [execCopyStmt, hEmp, ↓reduceIte, pure, Except.pure, Except.ok.injEq] at hCopy; subst st'; exact outerMetaInv_refl hN0
  · rw [execCopyStmt_eq_foldlM _ _ _ _ _ _ _ _ _ hEmp] at hCopy
    suffices ∀ (coords : List Coord) (a b : RuntimeState), N₀ ≤ a.heap.allocs.length →
        coords.foldlM (execCopyStep fnEnv td env srcBuf dstBuf srcX dstX padBuf?) a = .ok b →
        OuterMetaInv N₀ a.heap b.heap from this _ st st' hN0 hCopy
    intro coords; induction coords with
    | nil => intro a b hLe h; cases h; exact outerMetaInv_refl hLe
    | cons c rest ih =>
      intro a b hLe h; simp only [List.foldlM_cons, bind, Except.bind] at h
      cases h1 : execCopyStep fnEnv td env srcBuf dstBuf srcX dstX padBuf? a c with
      | error _ => rw [h1] at h; cases h
      | ok aMid =>
        rw [h1] at h
        have hM1 := execCopyStep_preserves_outerMeta hPure hLe h1
        exact outerMetaInv_trans hM1 (ih aMid b hM1.n0_le_h h)

theorem noFailStep_preserves_outerMetaInv {opEnv : OpEnv} {N₀ : Nat} {h₀ : Heap}
    {owner : TaskId → Nat} {ao : AllocId → Nat} {tid : TaskId} {isPar : Bool} {cs cs' : ConcState}
    (hInv : ConcStepInv cs) (hAl : WorkerAllocInv N₀ owner ao cs)
    (hOM : OuterMetaInv N₀ h₀ cs.shared.heap) (hNe0 : tid ≠ ⟨0⟩)
    (hStep : NoFailStep opEnv tid isPar cs cs') :
    OuterMetaInv N₀ h₀ cs'.shared.heap := by
  have hTidPos : 1 ≤ tid.id := by have : tid.id ≠ 0 := fun h => hNe0 (by cases tid; simp_all); omega
  have hWfAt : ∀ {ts}, cs.tasks[tid.id]? = some ts → ts.syncWellFormed = true :=
    fun h => hInv.wf _ (List.mem_of_getElem? h)
  cases hStep with
  | ret_done _ | ret_seq_nil _ | ret_seq_cons _ | ret_restoreEnv _ | ret_loopNext_nil _
  | ret_loopNext_cons _ | ret_joinLoop _ _ _ | step_nop _ | step_block _
  | step_cloneBuffer _ _ | step_transpose _ _ => exact hOM
  | @ret_freeOnExit _ _ id _ _ hAt =>
    have hGe : N₀ ≤ id.id := (hAl.tasks_owned tid.id _ hTidPos hAt (.freeOnExit id _) List.mem_cons_self).1
    refine ⟨hOM.n0_le_h0, by simp [ConcState.freeOnShared, ConcState.setTask, freeIfAlive_length, hOM.n0_le_h], fun id' hLt' a₀ hg0 => ?_⟩
    obtain ⟨a, hg, hm⟩ := hOM.meta_eq id' hLt' a₀ hg0
    have hNe : id' ≠ id := fun h => by subst h; omega
    exact ⟨a, by simpa [ConcState.freeOnShared, ConcState.setTask, freeIfAlive_get?_ne _ hNe] using hg, hm⟩
  | @step_call_ok _ _ _ _ _ _ _ _ _ _ outBufs _ _ _ hNew hAt _ _ hSc _ hCb =>
    have hw := hWfAt hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    have hSh1 := (evalIntExprList_rel_ok hw.1 (envValRel_refl _) hSc).1; subst hSh1
    have hPost := cbSpec_matchesSpec _ _ _ _ _ _ hCb
    have hLen : hNew.allocs.length = cs.shared.heap.allocs.length := by
      simp only [cbSpec] at hCb; split at hCb
      · rw [← Except.ok.inj hCb]; exact applySpecWrites_length _ _ _ _ _
      · cases hCb
    refine outerMetaInv_trans hOM ⟨hOM.n0_le_h, by have := hOM.n0_le_h; dsimp only; omega, fun id _ a hg => ?_⟩
    by_cases hMem : id ∈ outBufs.filterMap BufferVal.allocId?
    · obtain ⟨ob, hob, hBk⟩ : ∃ ob ∈ outBufs, ob.backing = .alloc id := by
        simp only [List.mem_filterMap, BufferVal.allocId?, BufBacking.allocId?] at hMem
        obtain ⟨ob, hob, hEq⟩ := hMem
        cases hB : ob.backing <;> simp [hB] at hEq; exact ⟨ob, hob, hEq ▸ hB⟩
      obtain ⟨a', hg', hd, he, hs, ha, _⟩ := hPost.2.1 ob id a hob hBk hg
      exact ⟨a', hg', ⟨hd.symm, he.symm, hs.symm, ha.symm⟩⟩
    · exact ⟨a, hPost.2.2 id a hMem hg, ⟨rfl, rfl, rfl, rfl⟩⟩
  | step_copy hAt _ _ _ hCopy =>
    have hw := hWfAt hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    exact outerMetaInv_trans hOM (execCopyStmt_preserves_outerMeta hw.1 hOM.n0_le_h hCopy)
  | step_let hAt hLets =>
    have hw := hWfAt hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    have h1 := (evalLetExprBindings_rel_ok hw.1.1 (envValRel_refl _) hLets).1; subst h1; exact hOM
  | step_loop_serial hAt hMw hBnd hStp _ | step_loop_parallel hAt hMw hBnd hStp _ _ _ =>
    have hw := hWfAt hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    have h1 := (evalIntExpr_rel_ok hw.1.1.1.1 (envValRel_refl _) hMw).1; subst h1
    have h2 := (evalIntervalExpr_rel_ok hw.1.1.1.2 (envValRel_refl _) hBnd).1; subst h2
    have h3 := (evalOptIntExpr_rel_ok hw.1.1.2 (envValRel_refl _) hStp).1; subst h3; exact hOM
  | step_allocate_ok hAt hEs hDs _ _ hAlloc =>
    have hw := hWfAt hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    have h1 := (evalIntExpr_rel_ok hw.1.1.1 (envValRel_refl _) hEs).1; subst h1
    have h2 := (evalDimExprs_rel_ok hw.1.1.2 (envValRel_refl _) hDs).1; subst h2
    simp only [Heap.alloc, Prod.mk.injEq] at hAlloc; rcases hAlloc with ⟨rfl, rfl, rfl⟩
    refine ⟨hOM.n0_le_h0, by simp; have := hOM.n0_le_h; omega, fun id hLt a₀ hg0 => ?_⟩
    obtain ⟨a, hg, hm⟩ := hOM.meta_eq id hLt a₀ hg0
    exact ⟨a, by simp only [Heap.get?, List.getElem?_append_left (Nat.lt_of_lt_of_le hLt hOM.n0_le_h)]; exact hg, hm⟩
  | @step_makeBuffer_ok _ _ _ _ _ baseE? _ _ _ _ _ _ _ _ sh₂ _ hAt hEs hBase hDs _ _ =>
    have hw := hWfAt hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    have h1 := (evalOptIntExpr_rel_ok hw.1.1.1.2 (envValRel_refl _) hEs).1; subst h1
    have h2 : sh₂ = cs.shared := by
      cases baseE? with
      | none => exact hBase.2
      | some _ => obtain ⟨_, hEv, _⟩ := hBase; exact (evalExpr_rel_ok hw.1.1.1.1 (envValRel_refl _) hEv).1
    subst h2
    have h3 := (evalDimExprs_rel_ok hw.1.1.2 (envValRel_refl _) hDs).1; subst h3; exact hOM
  | step_cropBuffer hAt _ hEv =>
    have hw := hWfAt hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    have h1 := (evalOptIntervalList_rel_ok hw.1.1 (envValRel_refl _) hEv).1; subst h1; exact hOM
  | step_cropDim hAt _ hEv =>
    have hw := hWfAt hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    have h1 := (evalIntervalExprWithDefault_rel_ok hw.1.1 (envValRel_refl _) hEv).1; subst h1; exact hOM
  | step_sliceBuffer hAt _ hEv =>
    have hw := hWfAt hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    have h1 := (evalOptIntExprList_rel_ok hw.1.1 (envValRel_refl _) hEv).1; subst h1; exact hOM
  | step_sliceDim hAt _ hEv =>
    have hw := hWfAt hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    have h1 := (evalIntExpr_rel_ok hw.1.1 (envValRel_refl _) hEv).1; subst h1; exact hOM
  | step_check_pass hAt hEv _ =>
    have hw := hWfAt hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    have hEq := (evalSyncCheck_preserves_nonSems hw.1 hEv).1
    simpa [hEq] using hOM

theorem traceOwned_preserves_outerMetaInv {opEnv : OpEnv} {N₀ : Nat} {h₀ : Heap}
    {owner ownerFin : TaskId → Nat} {ao : AllocId → Nat}
    {steps : List (TaskId × Bool)} {cs₀ cs₁ : ConcState} {keys : List Nat}
    (hInv : ConcStepInv cs₀) (hAl : WorkerAllocInv N₀ owner ao cs₀)
    (hOM : OuterMetaInv N₀ h₀ cs₀.shared.heap)
    (hNo0 : ∀ p ∈ steps, p.1 ≠ ⟨0⟩)
    (hTr : TraceOwned opEnv owner steps cs₀ cs₁ keys ownerFin) :
    OuterMetaInv N₀ h₀ cs₁.shared.heap := by
  induction hTr generalizing ao with
  | nil _ _ => exact hOM
  | cons hSt _ ih =>
    have hNe0 := hNo0 _ List.mem_cons_self
    exact ih (noFailStep_preserves_stepInv hInv hSt) (noFailStep_preserves_workerAllocInv hInv hAl hSt hNe0)
      (noFailStep_preserves_outerMetaInv hInv hAl hOM hNe0 hSt)
      (fun p hp => hNo0 p (List.mem_cons_of_mem _ hp))

/-- `EnvCoordMapInRange` lifted to continuation frames, tasks, and all worker tasks in a `ConcState`. -/
def KontFrameCoordMapInRange : KontFrame → Prop
  | .seq _ e | .restoreEnv e | .loopNext _ _ _ e | .freeOnExit _ e
  | .joinLoop _ e | .joinAsync _ e => EnvCoordMapInRange e

def TaskCoordMapInRange : TaskStatus → Prop
  | .running _ e k => EnvCoordMapInRange e ∧ ∀ f ∈ k, KontFrameCoordMapInRange f
  | .returnOk k | .unwindFail _ k => ∀ f ∈ k, KontFrameCoordMapInRange f
  | .done _ => True

def ConcCoordMapInRange (cs : ConcState) : Prop :=
  ∀ j ts, 1 ≤ j → cs.tasks[j]? = some ts → TaskCoordMapInRange ts

theorem noFailStep_preserves_concCoordMapInRange {opEnv : OpEnv} {tid : TaskId} {isPar : Bool}
    {cs cs' : ConcState} (hCM : ConcCoordMapInRange cs) (hNe0 : tid ≠ ⟨0⟩)
    (hStep : NoFailStep opEnv tid isPar cs cs') :
    ConcCoordMapInRange cs' := by
  have hTidLt := noFailStep_tid_lt hStep
  have hTidPos : 1 ≤ tid.id := by have : tid.id ≠ 0 := fun h => hNe0 (by cases tid; simp_all); omega
  have hSame : ∀ {ts' : TaskStatus} {sh' : RuntimeState},
      TaskCoordMapInRange ts' → ConcCoordMapInRange { cs.setTask tid ts' with shared := sh' } := by
    intro ts' sh' hT j ts hj hAt
    simp only [ConcState.setTask] at hAt
    by_cases hEq : j = tid.id
    · subst hEq; rw [List.getElem?_set_self hTidLt, Option.some.injEq] at hAt; subst hAt; exact hT
    · rw [List.getElem?_set_ne (Ne.symm hEq)] at hAt; exact hCM j ts hj hAt
  cases hStep with
  | ret_done _ => exact hSame trivial
  | ret_seq_nil hAt | ret_restoreEnv hAt | ret_freeOnExit hAt | ret_loopNext_nil hAt | ret_joinLoop hAt _ _ =>
    exact hSame fun f hf => hCM _ _ hTidPos hAt f (List.mem_cons_of_mem _ hf)
  | ret_seq_cons hAt =>
    have hT := hCM _ _ hTidPos hAt
    have hE : EnvCoordMapInRange _ := hT _ List.mem_cons_self
    exact hSame ⟨hE, fun f hf => (List.mem_cons.mp hf).elim (fun e => e ▸ hE) (fun hm => hT f (List.mem_cons_of_mem _ hm))⟩
  | ret_loopNext_cons hAt =>
    have hT := hCM _ _ hTidPos hAt
    have hE : EnvCoordMapInRange _ := hT _ List.mem_cons_self
    exact hSame ⟨envCoordMapInRange_set_nonBuf hE _ (fun _ h => by cases h),
      fun f hf => (List.mem_cons.mp hf).elim (fun e => e ▸ hE) (fun hm => hT f (List.mem_cons_of_mem _ hm))⟩
  | step_nop hAt | step_call_ok hAt _ _ _ _ _ | step_copy hAt _ _ _ _ | step_check_pass hAt _ _ =>
    exact hSame (hCM _ _ hTidPos hAt).2
  | step_block hAt | step_loop_serial hAt _ _ _ _ =>
    have hT := hCM _ _ hTidPos hAt
    exact hSame fun f hf => (List.mem_cons.mp hf).elim (fun e => e ▸ hT.1) (hT.2 f)
  | @step_let _ _ _ env₁ _ lets _ isCl _ _ _ hAt hLets =>
    have hT := hCM _ _ hTidPos hAt
    have hE1 := evalLetExprBindings_preserves_envCoordMapInRange _ _ _ _ _ _ _ hT.1 hLets
    have hAp : EnvCoordMapInRange (applyLetEnv lets env₁ isCl) := by
      unfold applyLetEnv
      cases isCl
      · exact hE1
      · exact envCoordMapInRange_restrict hE1 _
    exact hSame ⟨hAp, fun f hf => (List.mem_cons.mp hf).elim (fun e => e ▸ hT.1) (hT.2 f)⟩
  | @step_loop_parallel _ _ env k sym _ _ _ body _ _ _ iters _ _ _ hAt _ _ _ _ _ _ =>
    have hT := hCM _ _ hTidPos hAt
    intro j ts hj hAt'
    simp only [spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask] at hAt'
    by_cases hEq : j = tid.id
    · subst hEq; rw [List.getElem?_set_self (by simp; omega), Option.some.injEq] at hAt'; subst hAt'
      exact fun f hf => (List.mem_cons.mp hf).elim (fun e => e ▸ hT.1) (hT.2 f)
    · rw [List.getElem?_set_ne (Ne.symm hEq)] at hAt'
      by_cases hOld : j < cs.tasks.length
      · rw [List.getElem?_append_left hOld] at hAt'; exact hCM j ts hj hAt'
      · rw [List.getElem?_append_right (by omega), List.getElem?_map] at hAt'
        cases hr : iters[j - cs.tasks.length]? with
        | none => rw [hr] at hAt'; cases hAt'
        | some _ =>
          rw [hr, Option.map_some, Option.some.injEq] at hAt'; subst hAt'
          have hW : EnvCoordMapInRange (initWorkerTask env body (some sym)).2 := by
            unfold initWorkerTask; cases body with
            | letStmt _ _ isCl _ _ => cases isCl <;> [exact hT.1; exact envCoordMapInRange_restrict hT.1 _]
            | _ => exact hT.1
          exact ⟨envCoordMapInRange_set_nonBuf hW _ (fun _ h => by cases h), fun _ h => by cases h⟩
  | step_allocate_ok hAt _ _ _ _ hAl =>
    have hT := hCM _ _ hTidPos hAt
    simp only [Heap.alloc, Prod.mk.injEq] at hAl; rcases hAl with ⟨rfl, rfl, rfl⟩
    exact hSame ⟨envCoordMapInRange_set_buf hT.1 _ (bufCoordMapInRange_identity _),
      fun f hf => (List.mem_cons.mp hf).elim (fun e => e ▸ hT.1) (hT.2 f)⟩
  | step_makeBuffer_ok hAt _ _ _ hBld _ =>
    have hT := hCM _ _ hTidPos hAt
    exact hSame ⟨envCoordMapInRange_set_buf hT.1 _ (bufCoordMapInRange_makeBuffer hBld),
      fun f hf => (List.mem_cons.mp hf).elim (fun e => e ▸ hT.1) (hT.2 f)⟩
  | step_cloneBuffer hAt hLk =>
    have hT := hCM _ _ hTidPos hAt
    exact hSame ⟨envCoordMapInRange_set_buf hT.1 _ (envCoordMapInRange_lookupBuf hT.1 hLk),
      fun f hf => (List.mem_cons.mp hf).elim (fun e => e ▸ hT.1) (hT.2 f)⟩
  | step_cropBuffer hAt hLk _ =>
    have hT := hCM _ _ hTidPos hAt
    exact hSame ⟨envCoordMapInRange_set_buf hT.1 _ (bufCoordMapInRange_cropBuffer (envCoordMapInRange_lookupBuf hT.1 hLk) _),
      fun f hf => (List.mem_cons.mp hf).elim (fun e => e ▸ hT.1) (hT.2 f)⟩
  | step_cropDim hAt hLk _ =>
    have hT := hCM _ _ hTidPos hAt
    exact hSame ⟨envCoordMapInRange_set_buf hT.1 _ (bufCoordMapInRange_cropDim (envCoordMapInRange_lookupBuf hT.1 hLk) _ _ _),
      fun f hf => (List.mem_cons.mp hf).elim (fun e => e ▸ hT.1) (hT.2 f)⟩
  | step_sliceBuffer hAt hLk _ =>
    have hT := hCM _ _ hTidPos hAt
    exact hSame ⟨envCoordMapInRange_set_buf hT.1 _ (bufCoordMapInRange_sliceBuffer (envCoordMapInRange_lookupBuf hT.1 hLk) _),
      fun f hf => (List.mem_cons.mp hf).elim (fun e => e ▸ hT.1) (hT.2 f)⟩
  | step_sliceDim hAt hLk _ =>
    have hT := hCM _ _ hTidPos hAt
    exact hSame ⟨envCoordMapInRange_set_buf hT.1 _ (bufCoordMapInRange_sliceDim (envCoordMapInRange_lookupBuf hT.1 hLk) _ _),
      fun f hf => (List.mem_cons.mp hf).elim (fun e => e ▸ hT.1) (hT.2 f)⟩
  | step_transpose hAt _ =>
    have hT := hCM _ _ hTidPos hAt
    exact hSame ⟨envCoordMapInRange_set_buf hT.1 _ (bufCoordMapInRange_transpose _ _),
      fun f hf => (List.mem_cons.mp hf).elim (fun e => e ▸ hT.1) (hT.2 f)⟩

theorem traceOwned_preserves_concCoordMapInRange {opEnv : OpEnv}
    {owner ownerFin : TaskId → Nat} {steps : List (TaskId × Bool)} {cs₀ cs₁ : ConcState} {keys : List Nat}
    (hCM : ConcCoordMapInRange cs₀) (hNo0 : ∀ p ∈ steps, p.1 ≠ ⟨0⟩)
    (hTr : TraceOwned opEnv owner steps cs₀ cs₁ keys ownerFin) :
    ConcCoordMapInRange cs₁ := by
  induction hTr with
  | nil _ _ => exact hCM
  | cons hSt _ ih =>
    exact ih (noFailStep_preserves_concCoordMapInRange hCM (hNo0 _ List.mem_cons_self) hSt)
      (fun p hp => hNo0 p (List.mem_cons_of_mem _ hp))

/-! ### Section 2: `OnlySemVars` Extraction & Mode-2 `PipeSemSpec` / `WorkerStageInv` -/

private theorem onlySemVars_mkBlock {S : Var → Prop} {xs : List Stmt}
    (h : ∀ s ∈ xs, OnlySemVars S s) : OnlySemVars S (Stmt.mkBlock xs) := by
  unfold Stmt.mkBlock; dsimp only
  suffices ∀ flat : List Stmt, (∀ s ∈ flat, OnlySemVars S s) →
      OnlySemVars S (match flat with | [] => .nop | [s] => s | ys => .block ys) by
    refine this _ fun s hs => ?_
    obtain ⟨x, hx, hm⟩ := List.mem_flatMap.mp hs
    have hxO := h x hx
    cases x with
    | nop => simp at hm
    | block ys => exact onlySemVarsList_iff.mp hxO s hm
    | _ => simp only [List.mem_singleton] at hm; subst hm; exact hxO
  rintro (_ | ⟨a, _ | ⟨b, bs⟩⟩) hF
  · trivial
  · exact hF a List.mem_cons_self
  · exact onlySemVarsList_iff.mpr hF

private theorem onlySemVars_emitBufferDecl {al : AliasedPipeline} {S : Var → Prop}
    {n : BufferNode} {body : Stmt}
    (hNeSym : ¬ S n.sym)
    (hNeUnc : ∀ u, n.uncroppedSym = some u → ¬ S u)
    (hNeSh : ∀ sh, al.forest.sharedSym? n.sym = some sh → ¬ S sh)
    (hNeTmp : ∀ tmp, al.forest.viewTmpSym? n.sym = some tmp → ¬ S tmp)
    (hBody : OnlySemVars S body) : OnlySemVars S (emitBufferDecl al n body) := by
  have hWeak : ∀ {w : Var} {s : Stmt}, ¬ S w → OnlySemVars S s → OnlySemVars (fun v => v ≠ w ∧ S v) s :=
    fun hNw hs => onlySemVars_mono.1 _ (fun v hv => ⟨fun h => hNw (h ▸ hv), hv⟩) hs
  have hWithClone : OnlySemVars S (match n.uncroppedSym with | some u => .cloneBuffer u n.sym body | none => body) := by
    cases hU : n.uncroppedSym with
    | none => exact hBody
    | some u => simp only [OnlySemVars]; exact hWeak (hNeUnc u hU) hBody
  unfold emitBufferDecl; dsimp only
  cases hPar : al.forest.parentOf? n.sym with
  | none =>
    cases hSh : al.forest.sharedSym? n.sym with
    | none => simp only [OnlySemVars]; exact onlySemVars_mono.1 _ (fun _ h => Or.inr h) hWithClone
    | some sh =>
      have _ := hNeSh sh hSh
      simp only [OnlySemVars]
      exact onlySemVars_mono.1 _ (fun v hv => ⟨fun h => hNeSym (h ▸ hv), Or.inr hv⟩) hWithClone
  | some pr =>
    obtain ⟨_, tr⟩ := pr; dsimp only
    cases hK : tr.emitKind with
    | cropOnly nc =>
      cases nc <;> exact hWeak hNeSym hWithClone
    | sliceView _ =>
      cases hTmp : al.forest.viewTmpSym? n.sym with
      | none => exact hWeak hNeSym hWithClone
      | some tmp =>
        simp only [OnlySemVars]
        exact onlySemVars_mono.1 _ (fun v hv => ⟨fun h => hNeSym (h ▸ hv), fun h => hNeTmp tmp hTmp (h ▸ hv), hv⟩) hWithClone
    | transposeView _ nc =>
      cases nc with
      | true => simp only [↓reduceIte]; exact hWeak hNeSym hWithClone
      | false =>
        simp only [Bool.false_eq_true, ↓reduceIte]
        cases hTmp : al.forest.viewTmpSym? n.sym with
        | none => exact hWeak hNeSym hWithClone
        | some tmp =>
          simp only [OnlySemVars]
          exact onlySemVars_mono.1 _ (fun v hv => ⟨fun h => hNeSym (h ▸ hv), fun h => hNeTmp tmp hTmp (h ▸ hv), hv⟩) hWithClone
    | shiftedMakeBuffer _ _ => exact hWeak hNeSym hWithClone

theorem semVar_ne_bufOrAux {spec : PipelineSpec} {al : AliasedPipeline}
    (hal : AliasedValid spec al) {r : LoopRef} {sci : ScopeConcInfo} {v : Var}
    (hSci : al.folded.findScopeConc? r = some sci) (hv : v ∈ sci.semSym?.toList ++ sci.semInitVar?.toList) :
    (∀ b ∈ spec.buffers, b.sym ≠ v) ∧
    (∀ n ∈ al.ap.nodes, ∀ u, n.uncroppedSym = some u → u ≠ v) ∧
    (∀ w sh, al.forest.sharedSym? w = some sh → sh ≠ v) ∧
    (∀ w tmp, al.forest.viewTmpSym? w = some tmp → tmp ≠ v) ∧
    (∀ r' < spec.loops.size, al.ap.resolved.loopVar r' ≠ v) := by
  have hf := hal.folded_valid; have ha := hf.base_valid; have hv0 := ha.resolved_valid
  obtain ⟨hVGe, hVLt⟩ := hf.semVars_range sci (List.mem_of_find?_eq_some hSci) v hv
  refine ⟨fun b hb => ?_, fun n hn u hu => ?_, fun w sh hSh => ?_, fun w tmp hTmp => ?_, fun r' hr' => ?_⟩
  · have := (mem_buffers_sym_lt_nextVarId hv0 hb).2; have := ha.san_init; have := ha.san_wf.init_le; have := ha.san_next_le
    var_omega
  · have := (ha.uncropped_disjoint_hoisted n hn u hu).2.1; dsimp only [AliasedPipeline.ap] at *; var_omega
  · unfold AliasForest.sharedSym? at hSh; obtain ⟨⟨_, s'⟩, hF, hS⟩ := Option.map_eq_some_iff.mp hSh; dsimp only at hS; subst s'
    have := (hal.fresh_syms_range sh (List.mem_append_left _ (List.mem_map.mpr ⟨_, List.mem_of_find?_eq_some hF, rfl⟩))).1
    var_omega
  · unfold AliasForest.viewTmpSym? at hTmp; obtain ⟨⟨_, t'⟩, hF, hS⟩ := Option.map_eq_some_iff.mp hTmp; dsimp only at hS; subst t'
    have := (hal.fresh_syms_range tmp (List.mem_append_right _ (List.mem_map.mpr ⟨_, List.mem_of_find?_eq_some hF, rfl⟩))).1
    var_omega
  · have hLv := hv0.loopVar_eq r' hr'; have hNxt := hv0.nextVarId_eq
    have := ha.san_init; have := ha.san_wf.init_le; have := ha.san_next_le
    rw [hLv]; var_omega

private theorem onlySemVars_loopBodyWrappers {spec : PipelineSpec} {al : AliasedPipeline}
    (hal : AliasedValid spec al) {r : LoopRef} {sa : ScopeAnalysis} {S : Var → Prop}
    (hr1 : 1 ≤ r) (hr : r < spec.loops.size)
    (hNB : ∀ b ∈ spec.buffers, ¬ S b.sym)
    (hNU : ∀ n ∈ al.ap.nodes, ∀ u, n.uncroppedSym = some u → ¬ S u)
    (hNSh : ∀ w sh, al.forest.sharedSym? w = some sh → ¬ S sh)
    (hNTmp : ∀ w tmp, al.forest.viewTmpSym? w = some tmp → ¬ S tmp)
    {b : Stmt} (hb : OnlySemVars S b) :
    OnlySemVars S ((al.ap.resolved.loopCrops r).foldr (fun (buf, dim) acc =>
      .cropDim buf buf dim ⟨some (.var sa.loopVar), some (.sub (.add (.var sa.loopVar) sa.step) (.const 1))⟩ acc)
      (emitLoopCrops al r ((sortNodesByAliasDepth al.forest (scopeOwnedNodes al.ap r)).foldr (emitBufferDecl al) b))) := by
  have ha := hal.folded_valid.base_valid; have hv := ha.resolved_valid
  have hB1 : OnlySemVars S ((sortNodesByAliasDepth al.forest (scopeOwnedNodes al.ap r)).foldr (emitBufferDecl al) b) := by
    suffices ∀ ns : List BufferNode, (∀ n ∈ ns, n ∈ al.ap.nodes) →
        OnlySemVars S (ns.foldr (emitBufferDecl al) b) from this _ fun n hn => (mem_sortOwnedNodes_props hn).1
    intro ns; induction ns with
    | nil => intro _; exact hb
    | cons n _ ih =>
      intro hSub; have hnM := hSub n List.mem_cons_self
      obtain ⟨hbM, hbS, _⟩ := mem_nodes_spec_buf ha hnM
      exact onlySemVars_emitBufferDecl (hbS ▸ hNB n.expr hbM) (fun u hu => hNU n hnM u hu)
        (fun sh hsh => hNSh _ sh hsh) (fun tmp htmp => hNTmp _ tmp htmp)
        (ih fun m hm => hSub m (List.mem_cons_of_mem _ hm))
  have hB2 : OnlySemVars S (emitLoopCrops al r ((sortNodesByAliasDepth al.forest (scopeOwnedNodes al.ap r)).foldr (emitBufferDecl al) b)) := by
    unfold emitLoopCrops
    suffices ∀ ns : List BufferNode, (∀ n ∈ ns, n ∈ al.ap.nodes) →
        OnlySemVars S (ns.foldr (fun n acc => if al.isExtReadOnlyRoot n.sym then acc
          else match al.folded.curBoundsAt r n.sym with | some curBox => .cropBuffer n.sym n.sym curBox acc | none => acc)
          ((sortNodesByAliasDepth al.forest (scopeOwnedNodes al.ap r)).foldr (emitBufferDecl al) b)) from
      this _ fun n hn => (List.mem_filter.mp hn).1
    intro ns; induction ns with
    | nil => intro _; exact hB1
    | cons n _ ih =>
      intro hSub; simp only [List.foldr_cons]
      have hR := ih fun m hm => hSub m (List.mem_cons_of_mem _ hm)
      split; · exact hR
      · cases al.folded.curBoundsAt r n.sym with
        | none => exact hR
        | some _ =>
          obtain ⟨hbM, hbS, _⟩ := mem_nodes_spec_buf ha (hSub n List.mem_cons_self)
          simp only [OnlySemVars]
          exact onlySemVars_mono.1 _ (fun v hv' => ⟨fun h => (hbS ▸ hNB n.expr hbM) (h ▸ hv'), hv'⟩) hR
  suffices ∀ cs : List (Var × Nat), (∀ p ∈ cs, p ∈ al.ap.resolved.loopCrops r) →
      OnlySemVars S (cs.foldr (fun (buf, dim) acc =>
        .cropDim buf buf dim ⟨some (.var sa.loopVar), some (.sub (.add (.var sa.loopVar) sa.step) (.const 1))⟩ acc)
        (emitLoopCrops al r ((sortNodesByAliasDepth al.forest (scopeOwnedNodes al.ap r)).foldr (emitBufferDecl al) b))) from
    this _ fun _ h => h
  intro cs; induction cs with
  | nil => intro _; exact hB2
  | cons p _ ih =>
    intro hSub; simp only [List.foldr_cons]
    obtain ⟨_, b', _, hfb', _⟩ := (hv.loopCrops_valid r hr1 hr).2.2 p.1 p.2 (hSub p List.mem_cons_self)
    have hbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb'
    simp only [OnlySemVars]
    exact onlySemVars_mono.1 _ (fun v hv' => ⟨fun h => (hbM.2 ▸ hNB b' hbM.1) (h ▸ hv'), hv'⟩)
      (ih fun q hq => hSub q (List.mem_cons_of_mem _ hq))

theorem makeLoop_onlySemVars {spec : PipelineSpec} {al : AliasedPipeline}
    (hal : AliasedValid spec al) :
    ∀ (fuel : Nat) (r : LoopRef), r < spec.loops.size → OnlySemVars (fun _ => False) (makeLoop al fuel r) := by
  have hf := hal.folded_valid; have ha := hf.base_valid; have hv := ha.resolved_valid
  intro fuel; induction fuel with
  | zero => intro _ _; trivial
  | succ fuel ih =>
    intro r hr
    have hItemOS : ∀ it ∈ al.ap.resolved.scopeItems r,
        OnlySemVars (fun _ => False) (scopeItemFn al fuel it) := by
      intro it hit
      cases it with
      | directFunc fid =>
        simp only [scopeItemFn]
        cases hsf : al.ap.findSanFunc? fid with
        | none => trivial
        | some sf => exact onlySemVars_of_pureSeq.1 _ (emitFunc_isPureSeq hal (List.mem_of_find?_eq_some hsf)) stmtHasNoClosures_emitFunc
      | childLoop cr =>
        have hSnd := hv.scopeItems_sound r hr (.childLoop cr) hit
        exact ih cr hSnd.2.1
    unfold makeLoop; dsimp only
    by_cases hr0 : r = 0
    · simp only [hr0, beq_self_eq_true, ↓reduceIte]
      suffices ∀ ns : List BufferNode, OnlySemVars (fun _ => False)
          (ns.foldr (emitBufferDecl al) (Stmt.mkBlock ((al.ap.resolved.scopeItems 0).map (scopeItemFn al fuel)))) from this _
      intro ns; induction ns with
      | nil => exact onlySemVars_mkBlock fun s hs => let ⟨it, hit, hEq⟩ := List.mem_map.mp hs; hEq ▸ hItemOS it (hr0 ▸ hit)
      | cons _ _ ihN => exact onlySemVars_emitBufferDecl id (fun _ _ => id) (fun _ _ => id) (fun _ _ => id) ihN
    · have hBeq : (r == 0) = false := beq_false_of_ne hr0
      have hr1 : 1 ≤ r := Nat.pos_of_ne_zero hr0
      simp only [hBeq, Bool.false_eq_true, ↓reduceIte]
      obtain ⟨sa, sfi, sci, hFind, hSfi, hSci, hScCV⟩ := hf.scopeConcs_complete r hr1 hr
      simp only [hFind, hSfi, hSci]
      have hWrapRest : ∀ {ls : Stmt}, OnlySemVars (fun _ => False) ls →
          OnlySemVars (fun _ => False)
            (if isStaticPosConst sa.step then
               match sfi.origMinVar? with
               | some mv => .letStmt [(mv, sfi.loopBounds.min.getD (.const 0))] ls false false none | none => ls
             else Stmt.mkBlock [.check (.lt (.const 0) sa.step),
               match sfi.origMinVar? with
               | some mv => .letStmt [(mv, sfi.loopBounds.min.getD (.const 0))] ls false false none | none => ls]) := by
        intro ls hLS
        have hOMV : OnlySemVars (fun _ => False) (match sfi.origMinVar? with
            | some mv => .letStmt [(mv, sfi.loopBounds.min.getD (.const 0))] ls false false none | none => ls) := by
          cases sfi.origMinVar? with
          | none => exact hLS
          | some _ => exact ⟨rfl, onlySemVars_mono.1 _ (fun _ h => False.elim h) hLS⟩
        split; · exact hOMV
        · refine onlySemVars_mkBlock fun s hs => ?_
          simp only [List.mem_cons, List.not_mem_nil, or_false] at hs
          rcases hs with rfl | rfl
          · obtain ⟨_, _, hScV⟩ := ha.scopeValid_of_find hr1 hr hFind
            exact Or.inl (by simp [Expr.lt, isPureExpr, hScV.step_safe.1])
          · exact hOMV
      apply hWrapRest
      by_cases hS2 : 2 ≤ sci.syncStages
      · rcases hScCV.mode_trichotomy with hM | hM | ⟨_, _, hSLe, _, semSym, initVar, hSem, hInit, hNeVI⟩
        · omega
        · omega
        · obtain ⟨hNB, hNU, hNSh, hNTmp, hNLv⟩ := semVar_ne_bufOrAux hal hSci (v := semSym) (by simp [hSem])
          obtain ⟨_, _, hScV⟩ := ha.scopeValid_of_find hr1 hr hFind
          have hLvEq := hScV.loopVar_eq
          simp only [emitSyncBuffers, hS2, ↓reduceIte, hSem, hInit]
          refine onlySemVars_mkBlock fun s hs => ?_
          simp only [List.mem_append, List.mem_cons, List.not_mem_nil, or_false] at hs
          rcases hs with (h1 | h2) | rfl | rfl
          · obtain ⟨_, _, rfl⟩ := List.mem_map.mp h1; exact Or.inr (Or.inl rfl)
          · obtain ⟨_, _, rfl⟩ := List.mem_map.mp h2; exact Or.inr (Or.inl rfl)
          · change OnlySemVars (fun v => v ≠ initVar ∧ (v = semSym ∨ False)) _
            refine onlySemVars_mono.1 _ (fun v hv' => ⟨fun h => hv'.elim (fun h1 => hNeVI (h1.symm.trans h)) False.elim, hv'⟩) ?_
            refine onlySemVars_mkBlock fun u hu => ?_
            obtain ⟨_, _, rfl⟩ := List.mem_map.mp hu; exact Or.inr (Or.inl rfl)
          · change OnlySemVars (fun v => v ≠ sa.loopVar ∧ (v = semSym ∨ False)) _
            refine onlySemVars_mono.1 _ (fun v hv' => ⟨fun h => hv'.elim (fun h1 => hNLv r hr (hLvEq.symm.trans (h.symm.trans h1))) False.elim, hv'⟩) ?_
            refine onlySemVars_loopBodyWrappers hal hr1 hr
              (fun b hb h => h.elim (hNB b hb) id) (fun n hn u hu h => h.elim (hNU n hn u hu) id)
              (fun w sh hsh h => h.elim (hNSh w sh hsh) id) (fun w tmp htmp h => h.elim (hNTmp w tmp htmp) id) ?_
            refine onlySemVars_mkBlock fun stg hStg => ?_
            obtain ⟨⟨stgs, sIdx⟩, hMemZ, rfl⟩ := List.mem_map.mp hStg
            refine onlySemVars_mkBlock fun u hu => ?_
            simp only [List.mem_append, List.mem_cons, List.not_mem_nil, or_false] at hu
            rcases hu with (rfl | hInS) | rfl
            · right; dsimp only [checkOnlySemVars]; split <;> simp [semArgsOnlyVars, semPtrOnlyVar, semPtrExpr, Expr.bufferAt]
            · have hInFlat : u ∈ ((al.ap.resolved.scopeItems r).map (scopeItemFn al fuel)) := by
                have := partitionSyncStages_flatten (S := sci.syncStages) (stmts := (al.ap.resolved.scopeItems r).map (scopeItemFn al fuel)) (by omega)
                rw [← this]; exact List.mem_flatten.mpr ⟨stgs, mem_of_mem_zipIdx hMemZ, hInS⟩
              obtain ⟨it, hit, rfl⟩ := List.mem_map.mp hInFlat
              exact onlySemVars_mono.1 _ (fun _ h => False.elim h) (hItemOS it hit)
            · right; dsimp only [checkOnlySemVars]; split <;> simp [semArgsOnlyVars, semPtrOnlyVar, semPtrExpr, Expr.bufferAt]
      · simp only [emitSyncBuffers, hS2, ↓reduceIte]
        change OnlySemVars (fun v => v ≠ sa.loopVar ∧ False) _
        exact onlySemVars_mono.1 _ (fun _ h => False.elim h)
          (onlySemVars_loopBodyWrappers hal hr1 hr (fun _ _ => id) (fun _ _ _ _ => id) (fun _ _ _ => id) (fun _ _ _ => id)
            (onlySemVars_mkBlock fun s hs => let ⟨it, hit, hEq⟩ := List.mem_map.mp hs; hEq ▸ hItemOS it hit))

theorem lowerCopyStmt_onlySemVars (copyOp : Option CopyOpId) (src : Var) (srcX : List Expr)
    (dst : Var) : ∀ (dstX : List Var) (pad? : Option Var) (nxt : Nat) (S : Var → Prop),
    OnlySemVars S (lowerCopyStmt copyOp src srcX dst dstX pad? nxt).1
  | [], _, _, _ => by unfold lowerCopyStmt; split <;> trivial
  | _ :: restX, pad?, nxt, S => by
    rw [lowerCopyStmt]; split; · trivial
    dsimp only; split; · trivial
    cases pad? with
    | none => exact lowerCopyStmt_onlySemVars copyOp ⟨nxt⟩ srcX ⟨nxt + 1⟩ restX none (nxt + 2) _
    | some _ => exact lowerCopyStmt_onlySemVars copyOp ⟨nxt⟩ srcX ⟨nxt + 1⟩ restX (some ⟨nxt + 3⟩) (nxt + 4) _

theorem implementCopiesAux_onlySemVars :
    (∀ s nxt {S : Var → Prop}, OnlySemVars S s → OnlySemVars S (implementCopiesAux s nxt).1) ∧
    (∀ ss nxt {S : Var → Prop}, OnlySemVarsList S ss → OnlySemVarsList S (implementCopiesListAux ss nxt).1) := by
  suffices ∀ n,
      (∀ s, sizeOf s ≤ n → ∀ nxt {S : Var → Prop}, OnlySemVars S s → OnlySemVars S (implementCopiesAux s nxt).1) ∧
      (∀ ss, sizeOf ss ≤ n → ∀ nxt {S : Var → Prop}, OnlySemVarsList S ss → OnlySemVarsList S (implementCopiesListAux ss nxt).1) from
    ⟨fun s => (this (sizeOf s)).1 s le_rfl, fun ss => (this (sizeOf ss)).2 ss le_rfl⟩
  intro n; induction n using Nat.strong_induction_on with
  | ind n ih =>
    constructor
    · intro s hle nxt S h
      cases s with
      | nop | callStmt _ _ _ _ _ | check _ => exact h
      | async _ _ _ => exact False.elim h
      | copyStmt copyOp src srcX dst dstX pad? => exact lowerCopyStmt_onlySemVars copyOp src srcX dst dstX pad? nxt S
      | block ss => exact (ih _ (by simp at hle; omega)).2 ss le_rfl nxt h
      | letStmt _ body _ _ _ => exact ⟨h.1, (ih _ (by simp at hle; omega)).1 body le_rfl nxt h.2⟩
      | loop _ _ _ _ body | allocate _ _ _ _ body | makeBuffer _ _ _ _ body | cloneBuffer _ _ body
      | cropBuffer _ _ _ body | cropDim _ _ _ _ body | sliceBuffer _ _ _ body | sliceDim _ _ _ _ body
      | transpose _ _ _ body => exact (ih _ (by simp at hle; omega)).1 body le_rfl nxt h
    · intro ss hle nxt S h
      cases ss with
      | nil => trivial
      | cons s rest =>
        exact ⟨(ih _ (by simp at hle; omega)).1 s le_rfl nxt h.1,
               (ih _ (by simp at hle; omega)).2 rest le_rfl (implementCopiesAux s nxt).2 h.2⟩

theorem mode1_bodyOpt_onlySemVars {ctx : SimCtx} {sym : Var} {mwE : Expr} {bounds : IntervalExpr}
    {stepE? : Option Expr} {bodyOpt : Stmt} {envPre : Env} {stPre : RuntimeState}
    (pm : PrefixLoopMatch ctx sym mwE bounds stepE? bodyOpt envPre stPre)
    (hSync0 : pm.sci.syncStages = 0) :
    OnlySemVars (fun _ => False) bodyOpt := by
  rw [pm.hBodyOpt]
  refine implementCopiesAux_onlySemVars.1 pm.s1Body pm.nxtBody ?_
  rcases pm.hS1PureOrEq with hEq | hPure
  · rw [hEq, pm.hRawBodyEq]
    have hNot2 : ¬ (2 ≤ pm.sci.syncStages) := by omega
    simp only [hNot2, ↓reduceIte]
    refine onlySemVars_loopBodyWrappers ctx.hal pm.hr1 pm.hrLt (fun _ _ => id) (fun _ _ _ _ => id) (fun _ _ _ => id) (fun _ _ _ => id) ?_
    refine onlySemVars_mkBlock fun s hs => ?_
    obtain ⟨it, hit, rfl⟩ := List.mem_map.mp hs
    cases it with
    | directFunc fid =>
      simp only [scopeItemFn]
      cases hsf : ctx.ap.findSanFunc? fid with
      | none => trivial
      | some sf => exact onlySemVars_of_pureSeq.1 _ (emitFunc_isPureSeq ctx.hal (List.mem_of_find?_eq_some hsf)) stmtHasNoClosures_emitFunc
    | childLoop cr =>
      exact makeLoop_onlySemVars ctx.hal pm.fuel cr (ctx.ha.resolved_valid.scopeItems_sound pm.r pm.hrLt (.childLoop cr) hit).2.1
  · exact onlySemVars_of_pureSeq.1 _ hPure pm.hS1NoCl

/-! #### Mode 2: `PipeSemSpec`, `OuterWrapperStmt`, & `WorkerStageInv` Extraction -/

/-- Flattening helper matching `Stmt.mkBlock`'s single-level flattening of `.nop` and `.block`. -/
def flatStmtItem : Stmt → List Stmt
  | .nop => []
  | .block ys => ys
  | s => [s]

theorem mkBlock_eq_match_flat (xs : List Stmt) :
    Stmt.mkBlock xs = match xs.flatMap flatStmtItem with | [] => .nop | [s] => s | ys => .block ys := by
  unfold Stmt.mkBlock; rfl

/-- Syntactic relation: `rawU` came from flattening `s` (either `rawU = s` or `s = .block ys` and `rawU ∈ ys`). -/
def SubFlatItem (s rawU : Stmt) : Prop := rawU ∈ flatStmtItem s

theorem subFlatItem_stmtSub {s rawU : Stmt} (h : SubFlatItem s rawU) : StmtSub rawU s := by
  cases s with
  | nop => simp [SubFlatItem, flatStmtItem] at h
  | block ys => exact .block h (.refl _)
  | _ => simp only [SubFlatItem, flatStmtItem, List.mem_singleton] at h; subst h; exact .refl _

/-- Exact stage-threaded `implementCopiesListAux` metadata for a pipelined loop's `PipeSemSpec`. -/
structure Mode2PipeBundle {ctx : SimCtx} {sym : Var} {mwE : Expr} {bounds : IntervalExpr}
    {stepE? : Option Expr} {bodyOpt : Stmt} {envPre : Env} {stPre : RuntimeState}
    (pm : PrefixLoopMatch ctx sym mwE bounds stepE? bodyOpt envPre stPre)
    (pi : PipelinedLoopInfo ctx pm.r pm.sa pm.sfi pm.sci pm.live pm.rawLoopBody pm.s1Body envPre pm.loopEnvRaw stPre pm.stRaw)
    (iters : List Int) : Type where
  ps : PipeSemSpec
  hSemSym : ps.semSym = pi.semSym
  hSemId : ps.semId = pi.semId
  hS : ps.S = pm.sci.syncStages
  hM : ps.m = iters.length
  hKE : ps.kE = Expr.div (.sub (.var pm.sa.loopVar) (pm.sfi.loopBounds.min.getD (.const 0))) pm.sa.step
  hWrap : OuterWrapperStmt ps.semSym ps.kE (.block (ps.stagesFrom 0)) bodyOpt
  hStageItem : ∀ s < ps.S, ∀ u ∈ ps.stageStmts s,
    ∃ (idx : Nat) (it : ScopeItem) (rawU : Stmt) (nxtU : Nat),
      (ctx.ap.resolved.scopeItems pm.r)[idx]? = some it ∧
      (if s + 1 < ps.S then idx = s else ps.S - 1 ≤ idx) ∧
      SubFlatItem (scopeItemFn ctx.al pm.fuel it) rawU ∧
      u = (implementCopiesAux rawU nxtU).1 ∧ stmtMaxVarId rawU < nxtU
  hStageList : ∀ s < ps.S, ∃ (items : List ScopeItem) (nxtS : Nat),
    (if s + 1 < ps.S then
       ∃ it, (ctx.ap.resolved.scopeItems pm.r)[s]? = some it ∧ items = [it]
     else
       items = (ctx.ap.resolved.scopeItems pm.r).drop (ps.S - 1)) ∧
    ps.stageStmts s = (implementCopiesListAux ((items.map (scopeItemFn ctx.al pm.fuel)).flatMap flatStmtItem) nxtS).1 ∧
    stmtListMaxVarId ((items.map (scopeItemFn ctx.al pm.fuel)).flatMap flatStmtItem) < nxtS
  hStageEnv : ∀ (w : Nat) (hw : w < iters.length),
    StageEnvOk ps ctx.opEnv.exprFns w (envPre.set sym (.int iters[w]))
  hEnterInv : ∀ {k : List KontFrame},
    let csEnter := spawnParallelLoop ⟨[.running (.loop sym mwE bounds stepE? bodyOpt) envPre k], stPre⟩
      stPre ⟨0⟩ envPre k sym bodyOpt iters
    WorkerStageInv ps ctx.opEnv.exprFns stPre.heap.allocs.length (fun t => t.id - 1) (fun _ => 0) (fun _ => 0) csEnter

private theorem implementCopiesAux_preserves_outerWrapper {semSym : Var} {eK : Expr} :
    ∀ {s sIn : Stmt} (nxt : Nat),
      OuterWrapperStmt semSym eK sIn s →
      ∃ nxtIn, OuterWrapperStmt semSym eK (implementCopiesAux sIn nxtIn).1 (implementCopiesAux s nxt).1 ∧
        nxt ≤ nxtIn ∧ stmtMaxVarId sIn ≤ stmtMaxVarId s := by
  intro s sIn nxt hW
  induction hW generalizing nxt with
  | base => exact ⟨nxt, .base, le_rfl, le_rfl⟩
  | cropDim h1 h2 _ ih => obtain ⟨nI, hW', hLe, hM⟩ := ih nxt; exact ⟨nI, .cropDim h1 h2 hW', hLe, by simp only [stmtMaxVarId]; omega⟩
  | cloneBuffer h1 h2 _ ih => obtain ⟨nI, hW', hLe, hM⟩ := ih nxt; exact ⟨nI, .cloneBuffer h1 h2 hW', hLe, by simp only [stmtMaxVarId]; omega⟩
  | cropBuffer h1 h2 _ ih => obtain ⟨nI, hW', hLe, hM⟩ := ih nxt; exact ⟨nI, .cropBuffer h1 h2 hW', hLe, by simp only [stmtMaxVarId]; omega⟩
  | sliceBuffer h1 h2 _ ih => obtain ⟨nI, hW', hLe, hM⟩ := ih nxt; exact ⟨nI, .sliceBuffer h1 h2 hW', hLe, by simp only [stmtMaxVarId]; omega⟩
  | sliceDim h1 h2 _ ih => obtain ⟨nI, hW', hLe, hM⟩ := ih nxt; exact ⟨nI, .sliceDim h1 h2 hW', hLe, by simp only [stmtMaxVarId]; omega⟩
  | transpose h1 h2 _ ih => obtain ⟨nI, hW', hLe, hM⟩ := ih nxt; exact ⟨nI, .transpose h1 h2 hW', hLe, by simp only [stmtMaxVarId]; omega⟩
  | allocate h1 h2 _ ih => obtain ⟨nI, hW', hLe, hM⟩ := ih nxt; exact ⟨nI, .allocate h1 h2 hW', hLe, by simp only [stmtMaxVarId]; omega⟩
  | makeBuffer h1 h2 _ ih => obtain ⟨nI, hW', hLe, hM⟩ := ih nxt; exact ⟨nI, .makeBuffer h1 h2 hW', hLe, by simp only [stmtMaxVarId]; omega⟩

private theorem implementCopiesListAux_append (xs ys : List Stmt) (nxt : Nat) :
    implementCopiesListAux (xs ++ ys) nxt =
      let r1 := implementCopiesListAux xs nxt
      let r2 := implementCopiesListAux ys r1.2
      (r1.1 ++ r2.1, r2.2) := by
  induction xs generalizing nxt with
  | nil => simp [implementCopiesListAux]
  | cons x rest ih => simp only [List.cons_append, implementCopiesListAux, ih]

private theorem implementCopiesListAux_mem_spec :
    ∀ (xs : List Stmt) (nxt : Nat), stmtListMaxVarId xs < nxt →
      ∀ u ∈ (implementCopiesListAux xs nxt).1,
        ∃ rawU nxtU, rawU ∈ xs ∧ u = (implementCopiesAux rawU nxtU).1 ∧ stmtMaxVarId rawU < nxtU
  | [], _, _, _, h => by cases h
  | x :: rest, nxt, hLt, u, hu => by
    simp only [stmtListMaxVarId, Nat.max_lt] at hLt
    simp only [implementCopiesListAux, List.mem_cons] at hu
    rcases hu with rfl | hR
    · exact ⟨x, nxt, List.mem_cons_self, rfl, hLt.1⟩
    · have hGe := implementCopiesAux_nxt_ge x nxt
      obtain ⟨rawU, nxtU, hM, hEq, hLtU⟩ := implementCopiesListAux_mem_spec rest _ (by omega) u hR
      exact ⟨rawU, nxtU, List.mem_cons_of_mem _ hM, hEq, hLtU⟩

private theorem ancestor_zero {nest : LoopNest} (hwf : nest.TreeWellFormed) :
    ∀ {r : LoopRef}, r < nest.size → nest.Ancestor 0 r := by
  intro r; induction r using Nat.strong_induction_on with
  | ind r ih =>
    intro hr
    by_cases hr0 : r = 0
    · subst hr0; exact .refl _
    · have hp := LoopNest.parentOf_lt hwf hr0 hr
      exact .step hr0 (ih _ hp (Nat.lt_trans hp hr))

private theorem eval_kE_of_iter {ctx : SimCtx} {sym : Var} {mwE : Expr} {bounds : IntervalExpr}
    {stepE? : Option Expr} {bodyOpt : Stmt} {envPre : Env} {stPre : RuntimeState}
    (pm : PrefixLoopMatch ctx sym mwE bounds stepE? bodyOpt envPre stPre)
    (pi : PipelinedLoopInfo ctx pm.r pm.sa pm.sfi pm.sci pm.live pm.rawLoopBody pm.s1Body envPre pm.loopEnvRaw stPre pm.stRaw)
    {iv : Interval} {step : Int} {iters : List Int}
    (hBnd : evalPureInterval ctx.opEnv.exprFns envPre bounds = .ok (some iv.min, some iv.max))
    (hStp : evalPureInt ctx.opEnv.exprFns envPre pm.sa.step = .ok step)
    (hIt : loopIters iv step = some iters) {w : Nat} (hw : w < iters.length) :
    iv.min = pi.lbLo ∧ iv.max = pi.lbHi ∧ step = pi.stepVal ∧
    iters[w] = pi.lbLo + (w : Int) * pi.stepVal ∧
    (iters.length : Int) - 1 = slinkyDiv (pi.lbHi - pi.lbLo) pi.stepVal ∧
    evalPureInt ctx.opEnv.exprFns (envPre.set sym (.int iters[w]))
      (Expr.div (.sub (.var pm.sa.loopVar) (pm.sfi.loopBounds.min.getD (.const 0))) pm.sa.step) = .ok (w : Int) := by
  have hBndEq : Except.ok (some pi.lbLo, some pi.lbHi) = Except.ok (some iv.min, some iv.max) :=
    pi.hLB.symm.trans (by rw [← pi.hEnvEqRaw, ← pm.hBndEq]; exact hBnd)
  simp only [Except.ok.injEq, Prod.mk.injEq, Option.some.injEq] at hBndEq
  have hStpEq : Except.ok pi.stepVal = Except.ok step :=
    pi.hStp.symm.trans (by rw [← pi.hEnvEqRaw]; exact hStp)
  simp only [Except.ok.injEq] at hStpEq
  rcases hBndEq with ⟨hLoEq, hHiEq⟩
  have hPos : 0 < step := hStpEq ▸ pi.hPos
  unfold loopIters at hIt
  simp only [beq_false_of_ne (show step ≠ 0 by omega), hPos, ↓reduceIte, Bool.false_eq_true] at hIt
  by_cases hLe : iv.min ≤ iv.max
  · simp only [hLe, ↓reduceIte, Option.some.injEq] at hIt
    subst hIt
    have hDivNonneg : 0 ≤ (iv.max - iv.min) / step := Int.ediv_nonneg (by omega) (by omega)
    have hLen : (List.map (fun (k : Nat) => iv.min + (k : Int) * step)
        (List.range ((iv.max - iv.min) / step + 1).toNat)).length = ((iv.max - iv.min) / step + 1).toNat := by simp
    have hGet : (List.map (fun (k : Nat) => iv.min + (k : Int) * step)
        (List.range ((iv.max - iv.min) / step + 1).toNat))[w]'hw = iv.min + (w : Int) * step := by simp
    have hSlinkyDiv : slinkyDiv (pi.lbHi - pi.lbLo) pi.stepVal = (iv.max - iv.min) / step := by
      rw [hLoEq, hHiEq, hStpEq]; exact slinkyDiv_eq_ediv (iv.max - iv.min) (by omega)
    have hColEq : ((List.map (fun (k : Nat) => iv.min + (k : Int) * step)
        (List.range ((iv.max - iv.min) / step + 1).toNat)).length : Int) - 1 =
        slinkyDiv (pi.lbHi - pi.lbLo) pi.stepVal := by
      rw [hSlinkyDiv, hLen]; omega
    obtain ⟨_, _, hScV⟩ := ctx.ha.scopeValid_of_find pm.hr1 pm.hrLt pm.hFind
    have hSfV := ctx.hf.scopeFoldValid pm.hr1 pm.hrLt pm.hSfi
    have hSpec : ctx.fp.base.spec = ctx.spec := ctx.ha.spec_eq
    have hRNe0 : pm.r ≠ 0 := Nat.ne_of_gt pm.hr1
    have hpLt : ctx.spec.loops.parentOf pm.r < pm.r :=
      LoopNest.parentOf_lt ctx.ha.resolved_valid.tree_wf hRNe0 pm.hrLt
    have hParLt : ctx.spec.loops.parentOf pm.r < ctx.spec.loops.size := Nat.lt_trans hpLt pm.hrLt
    have hLvFresh := resolved_loopVars_fresh ctx.ha.resolved_valid pm.hr1 pm.hrLt
    have hNotLv : ∀ {e : Expr}, ExprSafe (OkVarAtFoldScope ctx.fp (ctx.spec.loops.parentOf pm.r)) e →
        exprMentionsVar pm.sa.loopVar e = false := by
      intro e hS; by_contra hT; simp only [Bool.not_eq_false] at hT
      have hLvEq := hScV.loopVar_eq
      rcases hS.2.2 pm.sa.loopVar hT with hOk | ⟨_, sfi', mv, _, _, hF', hO', hEq⟩
      · rcases hOk.2.2 with h1 | ⟨anc, _, haLt, haAnc, hEq⟩ | h3
        · rw [hLvEq] at h1; dsimp only [SimCtx.ap, SimCtx.fp, AliasedPipeline.ap] at *; omega
        · have haLt' : anc < ctx.spec.loops.size := hSpec ▸ haLt
          have hAncEq : anc = pm.r :=
            (resolved_loopVars_inj ctx.ha.resolved_valid pm.hrLt haLt' (hLvEq.symm.trans hEq)).symm
          subst hAncEq
          have haAnc' : ctx.spec.loops.Ancestor pm.r (ctx.spec.loops.parentOf pm.r) := hSpec ▸ haAnc
          exact Nat.not_le_of_lt hpLt (LoopNest.Ancestor_le ctx.ha.resolved_valid.tree_wf hParLt haAnc')
        · rw [hLvEq] at h3; dsimp only [SimCtx.ap, SimCtx.fp, AliasedPipeline.ap] at *; omega
      · have hR := (ctx.hf.origMinVars_range sfi' (List.mem_of_find?_eq_some hF') mv hO').1
        have := ctx.ha.san_init; have := ctx.ha.san_wf.init_le; have := ctx.ha.san_next_le
        rw [← hEq, hLvEq] at hR; dsimp only [SimCtx.ap, SimCtx.fp, AliasedPipeline.ap] at *; omega
    let valW : Int := (List.map (fun (k : Nat) => iv.min + (k : Int) * step)
      (List.range ((iv.max - iv.min) / step + 1).toNat))[w]'hw
    have hEvStepW : evalPureInt ctx.opEnv.exprFns (envPre.set sym (.int valW)) pm.sa.step = .ok pi.stepVal := by
      have hM := hNotLv (exprSafe_mono (fun v h => Or.inl (by
        have h1 := okVarAtScope_mono (ancestor_zero ctx.ha.resolved_valid.tree_wf hParLt) h
        simpa [hSpec] using h1)) hScV.step_safe)
      have hMSym : exprMentionsVar sym pm.sa.step = false :=
        (congrArg (fun x => exprMentionsVar x pm.sa.step) pm.hSymEq).trans hM
      have hC := evalExpr_env_congr_mentions ctx.opEnv.exprFns (fun _ => false) pm.sa.step
        (envPre.set sym (.int valW)) envPre {} fun v hv => Env.set_ne _ _ (fun h => by rw [h, hMSym] at hv; cases hv)
      rw [hStpEq]; simpa [evalPureInt, evalPureExpr, hC] using hStp
    have hMinPure : isPureExpr (pm.sfi.loopBounds.min.getD (.const 0)) = true := by
      cases hMin : pm.sfi.loopBounds.min with
      | none => rfl
      | some eMin => exact (hSfV.loopBounds_safe.1 eMin hMin).1
    have hEvMinW : evalPureInt ctx.opEnv.exprFns (envPre.set sym (.int valW))
        (pm.sfi.loopBounds.min.getD (.const 0)) = .ok pi.lbLo := by
      cases hMin : pm.sfi.loopBounds.min with
      | none => rw [pm.hBndEq, evalPureInterval_iff] at hBnd; simp [hMin, OptEndpointEval] at hBnd
      | some eMin =>
        rw [pm.hBndEq, evalPureInterval_iff] at hBnd
        have hEv0 : evalPureInt ctx.opEnv.exprFns envPre eMin = .ok pi.lbLo := by
          simpa [hMin, OptEndpointEval, hLoEq] using hBnd.1
        have hM := hNotLv (hSfV.loopBounds_safe.1 eMin hMin)
        have hMSym : exprMentionsVar sym eMin = false :=
          (congrArg (fun x => exprMentionsVar x eMin) pm.hSymEq).trans hM
        have hC := evalExpr_env_congr_mentions ctx.opEnv.exprFns (fun _ => false) eMin
          (envPre.set sym (.int valW)) envPre {} fun v hv => Env.set_ne _ _ (fun h => by rw [h, hMSym] at hv; cases hv)
        simpa [evalPureInt, evalPureExpr, hC] using hEv0
    have hLvSym : pm.sa.loopVar = sym := pm.hSymEq.symm
    have hEvLv : evalPureInt ctx.opEnv.exprFns (envPre.set sym (.int valW)) (.var pm.sa.loopVar) = .ok valW := by
      unfold evalPureInt evalPureExpr evalExpr; rw [hLvSym, Env.set_same]; rfl
    have hSub : evalPureInt ctx.opEnv.exprFns (envPre.set sym (.int valW))
        (.sub (.var pm.sa.loopVar) (pm.sfi.loopBounds.min.getD (.const 0))) = .ok ((w : Int) * pi.stepVal) := by
      simpa [Expr.sub, evalIntBinOp, valW, hGet, hLoEq, hStpEq] using evalPureInt_binOp (op := .sub) hMinPure hEvLv hEvMinW
    have hDiv := evalPureInt_binOp (op := .div) hScV.step_safe.1 hSub hEvStepW
    have hSimp : evalIntBinOp .div ((w : Int) * pi.stepVal) pi.stepVal = (w : Int) := by
      simp only [evalIntBinOp, slinkyDiv_eq_ediv _ (show pi.stepVal ≠ 0 by have := pi.hPos; omega)]
      exact Int.mul_ediv_cancel (w : Int) (by have := pi.hPos; omega)
    rw [hSimp] at hDiv
    exact ⟨hLoEq.symm, hHiEq.symm, hStpEq.symm, by rw [hGet, ← hLoEq, ← hStpEq], hColEq, hDiv⟩
  · simp only [hLe, ↓reduceIte, Option.some.injEq] at hIt; subst iters; simp at hw

private theorem rawLoopBody_outerWrapper {ctx : SimCtx} {sym : Var} {mwE : Expr} {bounds : IntervalExpr}
    {stepE? : Option Expr} {bodyOpt : Stmt} {envPre : Env} {stPre : RuntimeState}
    (pm : PrefixLoopMatch ctx sym mwE bounds stepE? bodyOpt envPre stPre)
    (pi : PipelinedLoopInfo ctx pm.r pm.sa pm.sfi pm.sci pm.live pm.rawLoopBody pm.s1Body envPre pm.loopEnvRaw stPre pm.stRaw)
    {inner : Stmt}
    (hInner : Stmt.mkBlock (((partitionSyncStages pm.sci.syncStages ((ctx.ap.resolved.scopeItems pm.r).map (scopeItemFn ctx.al pm.fuel))).zipIdx).map
      fun (stgs, s) => emitSyncStage pi.semSym pm.sa.loopVar (pm.sfi.loopBounds.min.getD (.const 0)) pm.sa.step pm.sci.syncStages s stgs) = inner) :
    OuterWrapperStmt pi.semSym
      (Expr.div (.sub (.var pm.sa.loopVar) (pm.sfi.loopBounds.min.getD (.const 0))) pm.sa.step)
      inner pm.rawLoopBody := by
  let kE := Expr.div (.sub (.var pm.sa.loopVar) (pm.sfi.loopBounds.min.getD (.const 0))) pm.sa.step
  have hSemRange := semVar_ne_bufOrAux ctx.hal pm.hSci (v := pi.semSym) (by simp [pi.hSem])
  obtain ⟨_, _, hScV⟩ := ctx.ha.scopeValid_of_find pm.hr1 pm.hrLt pm.hFind
  have hSfV := ctx.hf.scopeFoldValid pm.hr1 pm.hrLt pm.hSfi
  have hSpec : ctx.fp.base.spec = ctx.spec := ctx.ha.spec_eq
  have hLvEq := hScV.loopVar_eq
  have hLvFresh := resolved_loopVars_fresh ctx.ha.resolved_valid pm.hr1 pm.hrLt
  have hParLt : ctx.spec.loops.parentOf pm.r < ctx.spec.loops.size :=
    Nat.lt_trans (LoopNest.parentOf_lt ctx.ha.resolved_valid.tree_wf (Nat.ne_of_gt pm.hr1) pm.hrLt) pm.hrLt
  have hNoK : ∀ {v : Var}, v ≠ pm.sa.loopVar → ¬ OkVarAtFoldScope ctx.fp (ctx.spec.loops.parentOf pm.r) v →
      exprMentionsVar v kE = false := by
    intro v hNeLv hNotOk
    have hNotStep : exprMentionsVar v pm.sa.step = false := by
      by_contra hT; simp only [Bool.not_eq_false] at hT
      have h1 := okVarAtScope_mono (ancestor_zero ctx.ha.resolved_valid.tree_wf hParLt) (hScV.step_safe.2.2 v hT)
      exact hNotOk (Or.inl (by simpa [hSpec] using h1))
    have hNotMin : exprMentionsVar v (pm.sfi.loopBounds.min.getD (.const 0)) = false := by
      cases hM : pm.sfi.loopBounds.min with
      | none => rfl
      | some eMin =>
        by_contra hT; simp only [Bool.not_eq_false] at hT
        exact hNotOk ((hSfV.loopBounds_safe.1 eMin hM).2.2 v hT)
    simp [kE, Expr.div, Expr.sub, exprMentionsVar, beq_false_of_ne hNeLv, hNotStep, hNotMin]
  have hBufOk : ∀ b ∈ ctx.spec.buffers, b.sym ≠ pi.semSym ∧ exprMentionsVar b.sym kE = false := fun b hb => by
    have hBLt := (mem_buffers_sym_lt_nextVarId ctx.ha.resolved_valid hb).1
    have hNeLv : b.sym ≠ pm.sa.loopVar := by
      intro hEq
      have hId : b.sym.id = (ctx.ap.resolved.loopVar pm.r).id := congrArg Var.id (hEq.trans hLvEq)
      dsimp only [SimCtx.ap, SimCtx.fp, AliasedPipeline.ap] at *; omega
    have hNotOk : ¬ OkVarAtFoldScope ctx.fp (ctx.spec.loops.parentOf pm.r) b.sym := fun hOk => by
      rcases hOk with hS | ⟨_, sfi', _, _, _, hF', hO', hEq⟩
      · exact hS.2.1 (List.mem_map.mpr ⟨b, ctx.ha.spec_eq.symm ▸ hb, rfl⟩)
      · have := (ctx.hf.origMinVars_range sfi' (List.mem_of_find?_eq_some hF') _ hO').1
        have := (mem_buffers_sym_lt_nextVarId ctx.ha.resolved_valid hb).2
        have := ctx.ha.san_init; have := ctx.ha.san_wf.init_le; have := ctx.ha.san_next_le
        dsimp only [SimCtx.ap, SimCtx.fp, AliasedPipeline.ap] at *; rw [hEq] at *; omega
    exact ⟨hSemRange.1 b hb, hNoK hNeLv hNotOk⟩
  have hAuxOk : ∀ {v : Var}, ctx.ap.sanitizer.nextVarId ≤ v.id → v ≠ pi.semSym →
      (∀ sfi' ∈ ctx.fp.scopeFolds, ∀ mv, sfi'.origMinVar? = some mv → v ≠ mv) →
      v ≠ pi.semSym ∧ exprMentionsVar v kE = false := by
    intro v hGe hNeS hNeMv
    have hNeLv : v ≠ pm.sa.loopVar := by
      intro hEq
      have hId : v.id = (ctx.ap.resolved.loopVar pm.r).id := congrArg Var.id (hEq.trans hLvEq)
      have := ctx.ha.san_init; have := ctx.ha.san_wf.init_le
      dsimp only [SimCtx.ap, SimCtx.fp, AliasedPipeline.ap] at *; omega
    have hNotOk : ¬ OkVarAtFoldScope ctx.fp (ctx.spec.loops.parentOf pm.r) v := fun hOk => by
      rcases hOk with hS | ⟨_, sfi', mv, _, _, hF', hO', hEq⟩
      · have := hS.1; dsimp only [SimCtx.ap, SimCtx.fp, AliasedPipeline.ap] at *; omega
      · exact hNeMv sfi' (List.mem_of_find?_eq_some hF') mv hO' hEq
    exact ⟨hNeS, hNoK hNeLv hNotOk⟩
  have hW1 : OuterWrapperStmt pi.semSym kE inner
      ((sortNodesByAliasDepth ctx.al.forest (scopeOwnedNodes ctx.ap pm.r)).foldr (emitBufferDecl ctx.al) inner) := by
    suffices ∀ ns : List BufferNode, (∀ n ∈ ns, n ∈ ctx.ap.nodes) →
        OuterWrapperStmt pi.semSym kE inner (ns.foldr (emitBufferDecl ctx.al) inner) from
      this _ fun n hn => (mem_sortOwnedNodes_props hn).1
    intro ns; induction ns with
    | nil => intro _; exact .base
    | cons n rest ihN =>
      intro hSub; have hnM := hSub n List.mem_cons_self
      obtain ⟨hbM, hbS, _⟩ := mem_nodes_spec_buf ctx.ha hnM
      have ⟨hNS1, hNS2⟩ := hBufOk n.expr hbM; rw [hbS] at hNS1 hNS2
      have hRec := ihN fun m hm => hSub m (List.mem_cons_of_mem _ hm)
      rw [List.foldr_cons]
      generalize rest.foldr (emitBufferDecl ctx.al) inner = body at hRec ⊢
      have hWithClone : OuterWrapperStmt pi.semSym kE inner
          (match n.uncroppedSym with
           | some u => .cloneBuffer u n.sym body
           | none => body) := by
        cases hU : n.uncroppedSym with
        | none => exact hRec
        | some u =>
          have hUR := ctx.ha.uncropped_disjoint_hoisted n hnM u hU
          have hUOk := hAuxOk hUR.1 (hSemRange.2.1 n hnM u hU)
            (fun sfi' hs' mv hmv hEq => by have := (ctx.hf.origMinVars_range sfi' hs' mv hmv).1; rw [hEq] at hUR; dsimp only [SimCtx.ap, SimCtx.fp] at *; omega)
          exact .cloneBuffer hUOk.1 hUOk.2 hRec
      unfold emitBufferDecl; dsimp only
      cases hPar : ctx.al.forest.parentOf? n.sym with
      | none =>
        cases hSh : ctx.al.forest.sharedSym? n.sym with
        | none => exact .allocate hNS1 hNS2 hWithClone
        | some sh =>
          have hShNe := hSemRange.2.2.1 n.sym sh hSh
          unfold AliasForest.sharedSym? at hSh; obtain ⟨⟨_, s'⟩, hF, hS'⟩ := Option.map_eq_some_iff.mp hSh; dsimp only at hS'; subst s'
          have hShR := ctx.hal.fresh_syms_range sh (List.mem_append_left _ (List.mem_map.mpr ⟨_, List.mem_of_find?_eq_some hF, rfl⟩))
          have hShOk := hAuxOk (by have := ctx.ha.san_next_le; have := ctx.hf.nextVarId_ge; dsimp only [SimCtx.ap, SimCtx.fp] at *; omega) hShNe
            (fun sfi' hs' mv hmv hEq => by have := (ctx.hf.origMinVars_range sfi' hs' mv hmv).2; rw [hEq] at hShR; dsimp only [SimCtx.fp] at *; omega)
          exact .allocate hShOk.1 hShOk.2 (.cropBuffer hNS1 hNS2 hWithClone)
      | some pr =>
        rcases pr with ⟨_, tr⟩; dsimp only
        have hTmpOk : ∀ tmp, ctx.al.forest.viewTmpSym? n.sym = some tmp → tmp ≠ pi.semSym ∧ exprMentionsVar tmp kE = false := fun tmp hTmp => by
          have hTmpNe := hSemRange.2.2.2.1 n.sym tmp hTmp
          unfold AliasForest.viewTmpSym? at hTmp; obtain ⟨⟨_, t'⟩, hF, hS'⟩ := Option.map_eq_some_iff.mp hTmp; dsimp only at hS'; subst t'
          have hTR := ctx.hal.fresh_syms_range tmp (List.mem_append_right _ (List.mem_map.mpr ⟨_, List.mem_of_find?_eq_some hF, rfl⟩))
          exact hAuxOk (by have := ctx.ha.san_next_le; have := ctx.hf.nextVarId_ge; dsimp only [SimCtx.ap, SimCtx.fp] at *; omega) hTmpNe
            (fun sfi' hs' mv hmv hEq => by have := (ctx.hf.origMinVars_range sfi' hs' mv hmv).2; rw [hEq] at hTR; dsimp only [SimCtx.fp] at *; omega)
        cases tr.emitKind with
        | cropOnly nc => cases nc <;> [exact .cropBuffer hNS1 hNS2 hWithClone; exact .cloneBuffer hNS1 hNS2 hWithClone]
        | sliceView _ =>
          cases hTmp : ctx.al.forest.viewTmpSym? n.sym with
          | none => exact .sliceBuffer hNS1 hNS2 hWithClone
          | some tmp => exact .sliceBuffer (hTmpOk tmp hTmp).1 (hTmpOk tmp hTmp).2 (.cropBuffer hNS1 hNS2 hWithClone)
        | transposeView _ nc =>
          cases nc with
          | true => exact .transpose hNS1 hNS2 hWithClone
          | false =>
            cases hTmp : ctx.al.forest.viewTmpSym? n.sym with
            | none => exact .transpose hNS1 hNS2 hWithClone
            | some tmp => exact .transpose (hTmpOk tmp hTmp).1 (hTmpOk tmp hTmp).2 (.cropBuffer hNS1 hNS2 hWithClone)
        | shiftedMakeBuffer _ _ => exact .makeBuffer hNS1 hNS2 hWithClone
  let b1 := (sortNodesByAliasDepth ctx.al.forest (scopeOwnedNodes ctx.ap pm.r)).foldr (emitBufferDecl ctx.al) inner
  have hW2 : OuterWrapperStmt pi.semSym kE inner (emitLoopCrops ctx.al pm.r b1) := by
    unfold emitLoopCrops
    suffices ∀ ns : List BufferNode, (∀ n ∈ ns, n ∈ ctx.ap.nodes) →
        OuterWrapperStmt pi.semSym kE inner
          (ns.foldr (fun n acc => if ctx.al.isExtReadOnlyRoot n.sym then acc
            else match ctx.fp.curBoundsAt pm.r n.sym with | some curBox => .cropBuffer n.sym n.sym curBox acc | none => acc) b1) from
      this _ fun n hn => (List.mem_filter.mp hn).1
    intro ns; induction ns with
    | nil => intro _; exact hW1
    | cons n _ ihL =>
      intro hSub; simp only [List.foldr_cons]
      have hR := ihL fun m hm => hSub m (List.mem_cons_of_mem _ hm)
      split; · exact hR
      · cases ctx.fp.curBoundsAt pm.r n.sym with
        | none => exact hR
        | some _ =>
          obtain ⟨hbM, hbS, _⟩ := mem_nodes_spec_buf ctx.ha (hSub n List.mem_cons_self)
          have ⟨h1, h2⟩ := hBufOk n.expr hbM; rw [hbS] at h1 h2; exact .cropBuffer h1 h2 hR
  have hW3 : OuterWrapperStmt pi.semSym kE inner
      ((ctx.ap.resolved.loopCrops pm.r).foldr (fun (buf, dim) acc =>
        .cropDim buf buf dim ⟨some (.var pm.sa.loopVar), some (.sub (.add (.var pm.sa.loopVar) pm.sa.step) (.const 1))⟩ acc)
        (emitLoopCrops ctx.al pm.r b1)) := by
    suffices ∀ cs : List (Var × Nat), (∀ p ∈ cs, p ∈ ctx.ap.resolved.loopCrops pm.r) →
        OuterWrapperStmt pi.semSym kE inner
          (cs.foldr (fun (buf, dim) acc =>
            .cropDim buf buf dim ⟨some (.var pm.sa.loopVar), some (.sub (.add (.var pm.sa.loopVar) pm.sa.step) (.const 1))⟩ acc)
            (emitLoopCrops ctx.al pm.r b1)) from
      this _ fun _ h => h
    intro cs; induction cs with
    | nil => intro _; exact hW2
    | cons p _ ihC =>
      intro hSub; simp only [List.foldr_cons]
      obtain ⟨_, b', _, hfb', _⟩ := (ctx.ha.resolved_valid.loopCrops_valid pm.r pm.hr1 pm.hrLt).2.2 p.1 p.2 (hSub p List.mem_cons_self)
      have hbM := (findBuffer?_eq_some_iff ctx.ha.resolved_valid.buf_syms_nodup).mp hfb'
      have ⟨h1, h2⟩ := hBufOk b' hbM.1; rw [hbM.2] at h1 h2
      exact .cropDim h1 h2 (ihC fun q hq => hSub q (List.mem_cons_of_mem _ hq))
  have hRB := pm.hRawBodyEq
  simp only [pi.hS2, ↓reduceIte, pi.hSem, hInner] at hRB
  exact (congrArg (OuterWrapperStmt pi.semSym kE inner) hRB).mpr hW3

private theorem mode2_stageItem_spec {ctx : SimCtx} {sym : Var} {mwE : Expr} {bounds : IntervalExpr}
    {stepE? : Option Expr} {bodyOpt : Stmt} {envPre : Env} {stPre : RuntimeState}
    (pm : PrefixLoopMatch ctx sym mwE bounds stepE? bodyOpt envPre stPre)
    (pi : PipelinedLoopInfo ctx pm.r pm.sa pm.sfi pm.sci pm.live pm.rawLoopBody pm.s1Body envPre pm.loopEnvRaw stPre pm.stRaw)
    {nxtIn : Nat}
    (hRawLe : ∀ s < pm.sci.syncStages,
      stmtListMaxVarId (((partitionSyncStages pm.sci.syncStages
        ((ctx.ap.resolved.scopeItems pm.r).map (scopeItemFn ctx.al pm.fuel))).getD s []).flatMap flatStmtItem) <
      Nat.rec nxtIn (fun k acc => (implementCopiesListAux (((partitionSyncStages pm.sci.syncStages
        ((ctx.ap.resolved.scopeItems pm.r).map (scopeItemFn ctx.al pm.fuel))).getD k []).flatMap flatStmtItem) acc).2) s)
    {s : Nat} (hs : s < pm.sci.syncStages) {u : Stmt}
    (hu : u ∈ (implementCopiesListAux (((partitionSyncStages pm.sci.syncStages
      ((ctx.ap.resolved.scopeItems pm.r).map (scopeItemFn ctx.al pm.fuel))).getD s []).flatMap flatStmtItem)
      (Nat.rec nxtIn (fun k acc => (implementCopiesListAux (((partitionSyncStages pm.sci.syncStages
        ((ctx.ap.resolved.scopeItems pm.r).map (scopeItemFn ctx.al pm.fuel))).getD k []).flatMap flatStmtItem) acc).2) s)).1) :
    ∃ (idx : Nat) (it : ScopeItem) (rawU : Stmt) (nxtU : Nat),
      (ctx.ap.resolved.scopeItems pm.r)[idx]? = some it ∧
      (if s + 1 < pm.sci.syncStages then idx = s else pm.sci.syncStages - 1 ≤ idx) ∧
      SubFlatItem (scopeItemFn ctx.al pm.fuel it) rawU ∧
      u = (implementCopiesAux rawU nxtU).1 ∧ stmtMaxVarId rawU < nxtU := by
  let S := pm.sci.syncStages
  let itemStmts := (ctx.ap.resolved.scopeItems pm.r).map (scopeItemFn ctx.al pm.fuel)
  let rawParts := partitionSyncStages S itemStmts
  have hS2 := pi.hS2; have hSLe := pi.hSLe
  obtain ⟨rawU, nxtU, hRawMem, hUEq, hLtU⟩ := implementCopiesListAux_mem_spec _ _ (hRawLe s hs) u hu
  obtain ⟨itemSt, hItemMem, hSubF⟩ := List.mem_flatMap.mp hRawMem
  have hBeqS : (S == 0) = false := beq_false_of_ne (by omega)
  have hPartAt : rawParts.getD s [] =
      if s + 1 < S then [itemStmts[s]'(by simp [itemStmts]; omega)] else itemStmts.drop (S - 1) := by
    rw [List.getD_eq_getElem?_getD]; simp only [rawParts, partitionSyncStages, hBeqS, Bool.false_eq_true, ↓reduceIte]
    have hTakeL : ((itemStmts.take (S - 1)).map fun x => [x]).length = S - 1 := by simp [itemStmts]; omega
    by_cases hLt : s + 1 < S
    · rw [List.getElem?_append_left (by omega), List.getElem?_map, List.getElem?_take_of_lt (by omega),
        List.getElem?_eq_getElem (by simp [itemStmts]; omega)]; simp [hLt]
    · rw [List.getElem?_append_right (by omega), hTakeL, show s - (S - 1) = 0 by omega, List.getElem?_cons_zero]; simp [hLt]
  rw [hPartAt] at hItemMem
  by_cases hLt : s + 1 < S
  · simp only [hLt, ↓reduceIte, List.mem_singleton] at hItemMem
    have hSLt : s < (ctx.ap.resolved.scopeItems pm.r).length := by omega
    refine ⟨s, (ctx.ap.resolved.scopeItems pm.r)[s]'hSLt, rawU, nxtU, List.getElem?_eq_getElem hSLt, by simp [S, hLt], ?_, hUEq, hLtU⟩
    change rawU ∈ flatStmtItem _; simpa [hItemMem, itemStmts] using hSubF
  · simp only [hLt, ↓reduceIte] at hItemMem
    obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hItemMem; rw [List.getElem_drop] at hgk
    have hIdxLt : S - 1 + k < (ctx.ap.resolved.scopeItems pm.r).length := by simp only [List.length_drop, itemStmts, List.length_map] at hk; omega
    refine ⟨S - 1 + k, (ctx.ap.resolved.scopeItems pm.r)[S - 1 + k]'hIdxLt, rawU, nxtU,
      List.getElem?_eq_getElem hIdxLt, by simp [S, hLt], ?_, hUEq, hLtU⟩
    change rawU ∈ flatStmtItem _; simpa [← hgk, itemStmts] using hSubF

/-- Build `Mode2PipeBundle` (complete `PipeSemSpec`, `OuterWrapperStmt`, stage-item tracking,
    and initial `WorkerStageInv`) for any pipelined loop matched by `PrefixLoopMatch`. -/
theorem mode2_pipeSemSpec {ctx : SimCtx} {sym : Var} {mwE : Expr} {bounds : IntervalExpr}
    {stepE? : Option Expr} {bodyOpt : Stmt} {envPre : Env} {stPre : RuntimeState}
    (pm : PrefixLoopMatch ctx sym mwE bounds stepE? bodyOpt envPre stPre)
    (pi : PipelinedLoopInfo ctx pm.r pm.sa pm.sfi pm.sci pm.live pm.rawLoopBody pm.s1Body envPre pm.loopEnvRaw stPre pm.stRaw)
    {iv : Interval} {step : Int} {iters : List Int}
    (hBnd : evalPureInterval ctx.opEnv.exprFns envPre bounds = .ok (some iv.min, some iv.max))
    (hStp : evalPureInt ctx.opEnv.exprFns envPre pm.sa.step = .ok step)
    (hIt : loopIters iv step = some iters) (hItGt : iters.length > 1) :
    Nonempty (Mode2PipeBundle pm pi iters) := by
  let S := pm.sci.syncStages
  let kE := Expr.div (.sub (.var pm.sa.loopVar) (pm.sfi.loopBounds.min.getD (.const 0))) pm.sa.step
  let itemStmts := (ctx.ap.resolved.scopeItems pm.r).map (scopeItemFn ctx.al pm.fuel)
  let rawParts := partitionSyncStages S itemStmts
  let rawFlatStage (s : Nat) : List Stmt := (rawParts.getD s []).flatMap flatStmtItem
  let mkWait (s : Nat) : Stmt :=
    .check (.intrinsic .semaphoreWait
      (if s == 0 then
        [some (semPtrExpr pi.semSym (.const 0) (.sub kE (.const 1))), some (.const 1),
         some (semPtrExpr pi.semSym (.const (S : Int)) (.sub kE (.const (S : Int)))), some (.const 1)]
      else
        [some (semPtrExpr pi.semSym (.const (s : Int)) (.sub kE (.const 1))), some (.const 1)]))
  let mkSig (s : Nat) : Stmt :=
    .check (.intrinsic .semaphoreSignal
      (if s + 1 == S then
        [some (semPtrExpr pi.semSym (.const (s : Int)) kE), some (.const 1),
         some (semPtrExpr pi.semSym (.const (S : Int)) kE), some (.const 1)]
      else
        [some (semPtrExpr pi.semSym (.const (s : Int)) kE), some (.const 1)]))
  let rawSeg (s : Nat) : List Stmt := mkWait s :: rawFlatStage s ++ [mkSig s]
  let rawStagesFrom (s : Nat) : List Stmt := ((List.range (S - s)).map fun d => rawSeg (s + d)).flatten
  have hPartsLen : rawParts.length = S :=
    partitionSyncStages_length (by have := pi.hS2; omega) (by simp only [itemStmts, List.length_map, S]; exact pi.hSLe)
  have hInnerEq : Stmt.mkBlock ((rawParts.zipIdx).map fun (stgs, s) =>
      emitSyncStage pi.semSym pm.sa.loopVar (pm.sfi.loopBounds.min.getD (.const 0)) pm.sa.step S s stgs) =
      .block (rawStagesFrom 0) := by
    have hEach : ∀ (stgs : List Stmt) (s : Nat),
        emitSyncStage pi.semSym pm.sa.loopVar (pm.sfi.loopBounds.min.getD (.const 0)) pm.sa.step S s stgs =
        .block (mkWait s :: stgs.flatMap flatStmtItem ++ [mkSig s]) := by
      intro stgs s; unfold emitSyncStage; rw [mkBlock_eq_match_flat]
      have hFlat : ([mkWait s] ++ stgs ++ [mkSig s]).flatMap flatStmtItem =
          mkWait s :: (stgs.flatMap flatStmtItem ++ [mkSig s]) := by
        simp [flatStmtItem, mkWait, mkSig, List.flatMap_append]
      rw [hFlat]; cases stgs.flatMap flatStmtItem <;> rfl
    rw [mkBlock_eq_match_flat]
    have hFlatAll : (((rawParts.zipIdx).map fun (stgs, s) =>
        emitSyncStage pi.semSym pm.sa.loopVar (pm.sfi.loopBounds.min.getD (.const 0)) pm.sa.step S s stgs).flatMap flatStmtItem) =
        rawStagesFrom 0 := by
      rw [List.flatMap_map, List.flatMap_def]
      have hMapEq : (rawParts.zipIdx).map (fun x => flatStmtItem (emitSyncStage pi.semSym pm.sa.loopVar (pm.sfi.loopBounds.min.getD (.const 0)) pm.sa.step S x.2 x.1)) =
          (List.range S).map (fun s => rawSeg s) := by
        refine List.ext_getElem (by simp [hPartsLen]) fun i hi1 hi2 => ?_
        have hiS : i < S := by simpa using hi2
        have hiP : i < rawParts.length := hPartsLen ▸ hiS
        simp only [List.getElem_map, List.getElem_zipIdx, Nat.zero_add, List.getElem_range]
        rw [hEach, flatStmtItem]
        simp [rawSeg, rawFlatStage, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hiP]
      simpa [rawStagesFrom] using congrArg List.flatten hMapEq
    rw [hFlatAll]
    have hS0 : 0 < S := by have := pi.hS2; omega
    have hRawCons : rawStagesFrom 0 = mkWait 0 :: (rawFlatStage 0 ++ mkSig 0 :: rawStagesFrom 1) := by
      have hSub : S - 0 = (S - 1) + 1 := by omega
      unfold rawStagesFrom; rw [hSub, List.range_succ_eq_map, List.map_cons, List.flatten_cons, List.map_map]
      have hT : (List.range (S - 1)).map ((fun d => rawSeg (0 + d)) ∘ Nat.succ) =
          (List.range (S - 1)).map (fun d => rawSeg (1 + d)) :=
        List.map_congr_left fun d _ => by dsimp only [Function.comp_def]; congr 1; omega
      rw [hT]; simp [rawSeg, List.cons_append, List.append_assoc]
    rw [hRawCons]
    cases hL : rawFlatStage 0 ++ mkSig 0 :: rawStagesFrom 1 with
    | nil => have := congrArg List.length hL; simp at this
    | cons _ _ => rfl
  have hRawWrap := rawLoopBody_outerWrapper pm pi hInnerEq
  have hBodyEq : bodyOpt = (implementCopiesAux pm.rawLoopBody pm.nxtBody).1 :=
    pm.hBodyOpt.trans (congrArg (fun x => (implementCopiesAux x pm.nxtBody).1) pi.hS1EqRaw)
  have hNxtRaw : stmtMaxVarId pm.rawLoopBody < pm.nxtBody := pi.hS1EqRaw ▸ pm.hNxtLt
  let nxtIn : Nat := (implementCopiesAux_preserves_outerWrapper pm.nxtBody hRawWrap).choose
  have hNxtInSpec := (implementCopiesAux_preserves_outerWrapper pm.nxtBody hRawWrap).choose_spec
  let stageNxt : Nat → Nat := fun s =>
    Nat.rec nxtIn (fun k acc => (implementCopiesListAux (rawFlatStage k) acc).2) s
  let optStageStmts : Nat → List Stmt := fun s => (implementCopiesListAux (rawFlatStage s) (stageNxt s)).1
  have hPureKE : isPureExpr kE = true := by
    obtain ⟨_, _, hScV⟩ := ctx.ha.scopeValid_of_find pm.hr1 pm.hrLt pm.hFind
    have hSfV := ctx.hf.scopeFoldValid pm.hr1 pm.hrLt pm.hSfi
    have hMinP : isPureExpr (pm.sfi.loopBounds.min.getD (.const 0)) = true := by
      cases hM : pm.sfi.loopBounds.min with | none => rfl | some e => exact (hSfV.loopBounds_safe.1 e hM).1
    simp [kE, Expr.div, Expr.sub, isPureExpr, hMinP, hScV.step_safe.1]
  have hColEq : (iters.length : Int) - 1 = slinkyDiv (pi.lbHi - pi.lbLo) pi.stepVal :=
    (eval_kE_of_iter pm pi hBnd hStp hIt (show 0 < iters.length by omega)).2.2.2.2.1
  have hColMax : (iters.length : Int) - 1 ≤ max (slinkyDiv (pi.lbHi - pi.lbLo) pi.stepVal) (-1) := by
    rw [hColEq]; exact le_max_left _ _
  have hStageOS : ∀ s < S, ∀ u ∈ optStageStmts s, OnlySemVars (fun _ => False) u := by
    intro s hs u hu
    have hAllRaw : ∀ rU ∈ rawFlatStage s, OnlySemVars (fun _ => False) rU := by
      intro rU hrU
      obtain ⟨x, hxP, hrIn⟩ := List.mem_flatMap.mp hrU
      have hxIn : x ∈ itemStmts := by
        rw [← partitionSyncStages_flatten (S := S) (stmts := itemStmts) (by have := pi.hS2; omega)]
        refine List.mem_flatten.mpr ⟨rawParts.getD s [], ?_, hxP⟩
        rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem (hPartsLen ▸ hs)]; exact List.getElem_mem _
      obtain ⟨it, hit, rfl⟩ := List.mem_map.mp hxIn
      have hItOS : OnlySemVars (fun _ => False) (scopeItemFn ctx.al pm.fuel it) := by
        cases it with
        | directFunc fid =>
          simp only [scopeItemFn]
          cases hsf : ctx.ap.findSanFunc? fid with
          | none => trivial
          | some sf => exact onlySemVars_of_pureSeq.1 _ (emitFunc_isPureSeq ctx.hal (List.mem_of_find?_eq_some hsf)) stmtHasNoClosures_emitFunc
        | childLoop cr =>
          exact makeLoop_onlySemVars ctx.hal pm.fuel cr
            (ctx.ha.resolved_valid.scopeItems_sound pm.r pm.hrLt (.childLoop cr) hit).2.1
      cases hSIt : scopeItemFn ctx.al pm.fuel it with
      | nop => simp [hSIt, flatStmtItem] at hrIn
      | block ys => rw [hSIt] at hItOS hrIn; exact onlySemVarsList_iff.mp hItOS rU hrIn
      | _ => rw [hSIt] at hItOS hrIn; simp only [flatStmtItem, List.mem_singleton] at hrIn; subst hrIn; exact hItOS
    exact onlySemVarsList_iff.mp (implementCopiesAux_onlySemVars.2 _ _ (onlySemVarsList_iff.mpr hAllRaw)) u hu
  let ps : PipeSemSpec :=
    { semSym := pi.semSym, semId := pi.semId, kE := kE, S := S, m := iters.length
      colMaxVal := max (slinkyDiv (pi.lbHi - pi.lbLo) pi.stepVal) (-1)
      hPureKE := hPureKE, hS2 := pi.hS2, hM2 := hItGt, hColMax := hColMax
      stageStmts := optStageStmts, hStageOnlySem := hStageOS }
  have hImpStages : ∀ d ≤ S,
      implementCopiesListAux (rawStagesFrom (S - d)) (stageNxt (S - d)) =
      (ps.stagesFrom (S - d), stageNxt S) := by
    intro d; induction d with
    | zero => intro _; simp [rawStagesFrom, PipeSemSpec.stagesFrom, implementCopiesListAux, ps]
    | succ d' ih =>
      intro hd; set s := S - (d' + 1); have hsLt : s < S := by omega
      have hRawCons : rawStagesFrom s = mkWait s :: (rawFlatStage s ++ mkSig s :: rawStagesFrom (s + 1)) := by
        have hSub : S - s = (S - (s + 1)) + 1 := by omega
        unfold rawStagesFrom; rw [hSub, List.range_succ_eq_map, List.map_cons, List.flatten_cons, List.map_map]
        have hT : (List.range (S - (s + 1))).map ((fun k => rawSeg (s + k)) ∘ Nat.succ) =
            (List.range (S - (s + 1))).map (fun k => rawSeg (s + 1 + k)) :=
          List.map_congr_left fun k _ => by dsimp only [Function.comp_def]; congr 1; omega
        rw [hT]; simp [rawSeg, List.cons_append, List.append_assoc]
      rw [hRawCons, ps.stagesFrom_eq_cons hsLt]
      have hW0 : implementCopiesAux (mkWait s) (stageNxt s) = (mkWait s, stageNxt s) := rfl
      have hS0 : implementCopiesAux (mkSig s) (stageNxt (s + 1)) = (mkSig s, stageNxt (s + 1)) := rfl
      simp only [implementCopiesListAux, hW0, implementCopiesListAux_append]
      have hNxtSucc : (implementCopiesListAux (rawFlatStage s) (stageNxt s)).2 = stageNxt (s + 1) := rfl
      have hIH := ih (by omega); rw [show S - d' = s + 1 by omega] at hIH
      rw [hNxtSucc, hS0, hIH]; rfl
  have hImpInner : (implementCopiesAux (.block (rawStagesFrom 0)) nxtIn).1 = .block (ps.stagesFrom 0) := by
    have h0 := hImpStages S le_rfl; simp only [Nat.sub_self] at h0
    simp only [implementCopiesAux, show stageNxt 0 = nxtIn from rfl] at h0 ⊢; rw [h0]
  have hWrapOpt : OuterWrapperStmt ps.semSym ps.kE (.block (ps.stagesFrom 0)) bodyOpt := by
    rw [hBodyEq, ← hImpInner]; exact hNxtInSpec.1
  have hStageMax : ∀ s < S, stmtListMaxVarId (rawFlatStage s) < stageNxt s := by
    intro s hs
    have hNxtGe : nxtIn ≤ stageNxt s := by
      clear hs; induction s with | zero => exact le_rfl | succ k ih => exact Nat.le_trans ih (implementCopiesListAux_nxt_ge _ _)
    have hSub : ∀ a b : List Stmt, (∀ x ∈ a, x ∈ b) → stmtListMaxVarId a ≤ stmtListMaxVarId b := by
      intro a b hSub; induction a with
      | nil => exact Nat.zero_le _
      | cons x _ ihA =>
        have hxLe : ∀ y ys, y ∈ ys → stmtMaxVarId y ≤ stmtListMaxVarId ys := by
          intro y ys hy; induction ys with
          | nil => cases hy
          | cons _ _ ihZ =>
            simp only [stmtListMaxVarId]
            rcases List.mem_cons.mp hy with rfl | hM; · exact Nat.le_max_left _ _
            · exact Nat.le_trans (ihZ hM) (Nat.le_max_right _ _)
        exact Nat.max_le.mpr ⟨hxLe x b (hSub x List.mem_cons_self), ihA fun z hz => hSub z (List.mem_cons_of_mem _ hz)⟩
    have hRawLe : stmtListMaxVarId (rawFlatStage s) ≤ stmtListMaxVarId (rawStagesFrom 0) :=
      hSub _ _ fun x hx => List.mem_flatten.mpr ⟨rawSeg s, List.mem_map.mpr ⟨s, List.mem_range.mpr (by omega), by simp⟩, by simp [rawSeg, hx]⟩
    have hB : stmtListMaxVarId (rawStagesFrom 0) = stmtMaxVarId (.block (rawStagesFrom 0)) := rfl
    have hL1 := hNxtInSpec.2.1; have hL2 := hNxtInSpec.2.2; omega
  have hStageEnv : ∀ (w : Nat) (hw : w < iters.length), StageEnvOk ps ctx.opEnv.exprFns w (envPre.set sym (.int iters[w])) := by
    intro w hw
    have hSemRange := semVar_ne_bufOrAux ctx.hal pm.hSci (v := pi.semSym) (by simp [pi.hSem])
    obtain ⟨_, _, hScV⟩ := ctx.ha.scopeValid_of_find pm.hr1 pm.hrLt pm.hFind
    have hLvEq := hScV.loopVar_eq
    have hNeLv : pm.sa.loopVar ≠ pi.semSym := hLvEq ▸ hSemRange.2.2.2.2 pm.r pm.hrLt
    have hNeSym : sym ≠ pi.semSym := fun h => hNeLv (pm.hSymEq.symm.trans h)
    have hLk : (envPre.set sym (.int iters[w])).lookupBuf pi.semSym =
        some (mkSemBuf pi.semId S (max (slinkyDiv (pi.lbHi - pi.lbLo) pi.stepVal) (-1))) := by
      rw [Env.lookupBuf, Env.set_ne envPre _ hNeSym.symm]
      exact (congrArg (fun e : Env => e.lookupBuf pi.semSym) pi.hEnvEqRaw).trans pi.hLkSem
    exact ⟨hLk, (eval_kE_of_iter pm pi hBnd hStp hIt hw).2.2.2.2.2⟩
  have hStageList : ∀ s < ps.S, ∃ (items : List ScopeItem) (nxtS : Nat),
      (if s + 1 < ps.S then
         ∃ it, (ctx.ap.resolved.scopeItems pm.r)[s]? = some it ∧ items = [it]
       else
         items = (ctx.ap.resolved.scopeItems pm.r).drop (ps.S - 1)) ∧
      ps.stageStmts s = (implementCopiesListAux ((items.map (scopeItemFn ctx.al pm.fuel)).flatMap flatStmtItem) nxtS).1 ∧
      stmtListMaxVarId ((items.map (scopeItemFn ctx.al pm.fuel)).flatMap flatStmtItem) < nxtS := by
    intro s hs
    change s < S at hs
    have hS2 := pi.hS2; have hSLe := pi.hSLe
    have hBeqS : (S == 0) = false := beq_false_of_ne (by omega)
    have hPartAt : rawParts.getD s [] =
        if s + 1 < S then [itemStmts[s]'(by simp [itemStmts]; omega)] else itemStmts.drop (S - 1) := by
      rw [List.getD_eq_getElem?_getD]; simp only [rawParts, partitionSyncStages, hBeqS, Bool.false_eq_true, ↓reduceIte]
      have hTakeL : ((itemStmts.take (S - 1)).map fun x => [x]).length = S - 1 := by simp [itemStmts]; omega
      by_cases hLt : s + 1 < S
      · rw [List.getElem?_append_left (by omega), List.getElem?_map, List.getElem?_take_of_lt (by omega),
          List.getElem?_eq_getElem (by simp [itemStmts]; omega)]; simp [hLt]
      · rw [List.getElem?_append_right (by omega), hTakeL, show s - (S - 1) = 0 by omega, List.getElem?_cons_zero]; simp [hLt]
    by_cases hLt : s + 1 < S
    · have hSLt : s < (ctx.ap.resolved.scopeItems pm.r).length := by omega
      have hEqFlat : ([(ctx.ap.resolved.scopeItems pm.r)[s]'hSLt].map (scopeItemFn ctx.al pm.fuel)).flatMap flatStmtItem = rawFlatStage s := by
        dsimp only [rawFlatStage]; rw [hPartAt]; simp [hLt, itemStmts]
      refine ⟨[(ctx.ap.resolved.scopeItems pm.r)[s]'hSLt], stageNxt s, by simp [ps, S, hLt, List.getElem?_eq_getElem hSLt],
        by rw [hEqFlat], hEqFlat.symm ▸ hStageMax s hs⟩
    · have hEqFlat : (((ctx.ap.resolved.scopeItems pm.r).drop (S - 1)).map (scopeItemFn ctx.al pm.fuel)).flatMap flatStmtItem = rawFlatStage s := by
        dsimp only [rawFlatStage]; rw [hPartAt]; simp [hLt, itemStmts, List.map_drop]
      refine ⟨(ctx.ap.resolved.scopeItems pm.r).drop (S - 1), stageNxt s, by simp [ps, S, hLt],
        by rw [hEqFlat], hEqFlat.symm ▸ hStageMax s hs⟩
  refine ⟨{
    ps := ps, hSemSym := rfl, hSemId := rfl, hS := rfl, hM := rfl, hKE := rfl, hWrap := hWrapOpt,
    hStageItem := fun s hs u hu => mode2_stageItem_spec pm pi hStageMax hs hu,
    hStageList := hStageList,
    hStageEnv := hStageEnv, hEnterInv := fun {k} => ?_ }⟩
  have hNoCl : isClosureStmt bodyOpt = false := by
    have hNC : stmtHasNoClosures bodyOpt = true := pm.hBodyOpt ▸ implementCopies_hasNoClosures pm.hS1NoCl
    cases bodyOpt with
    | letStmt _ _ isCl _ _ => cases isCl <;> simp [stmtHasNoClosures, isClosureStmt] at hNC ⊢
    | _ => rfl
  have hSemIdEq : ps.semId.id + 1 = stPre.heap.allocs.length :=
    pi.hLenEq.trans (congrArg (fun st : RuntimeState => st.heap.allocs.length) pi.hStEqRaw).symm
  have hInitW : initWorkerTask envPre bodyOpt (some sym) = (bodyOpt, envPre) := by
    unfold initWorkerTask; cases bodyOpt with
    | letStmt _ _ isCl _ _ => cases isCl <;> simp [isClosureStmt] at hNoCl ⊢
    | _ => rfl
  have hWorkers : ∀ w, w < ps.m →
      (spawnParallelLoop ⟨[.running (.loop sym mwE bounds stepE? bodyOpt) envPre k], stPre⟩
        stPre ⟨0⟩ envPre k sym bodyOpt iters).tasks[1 + w]? =
      some (.running bodyOpt (envPre.set sym (.int (iters.getD w 0))) []) := by
    intro w hw
    have hw' : w < iters.length := hw
    simp only [spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask]
    rw [List.getElem?_set_ne (by omega), List.getElem?_append_right (by simp), List.length_singleton,
      Nat.add_sub_cancel_left, List.getElem?_map, List.getElem?_eq_getElem hw', Option.map_some,
      hInitW, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hw']; rfl
  have hEnvW : ∀ w, w < ps.m → StageEnvOk ps ctx.opEnv.exprFns w (envPre.set sym (.int (iters.getD w 0))) := by
    intro w hw
    have hw' : w < iters.length := hw
    rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hw']; exact hStageEnv w hw'
  have hSeq0 : SeqSemInv ps.semId ps.S ((ps.m : Int) - 1) 0 stPre.sems := by
    have hS0 : SeqSemInv pi.semId pm.sci.syncStages (slinkyDiv (pi.lbHi - pi.lbLo) pi.stepVal) 0 stPre.sems :=
      (congrArg (fun st : RuntimeState => SeqSemInv pi.semId pm.sci.syncStages
        (slinkyDiv (pi.lbHi - pi.lbLo) pi.stepVal) 0 st.sems) pi.hStEqRaw).mpr pi.hSeq0
    simpa [ps, S, hColEq] using hS0
  exact workerStageInv_of_enter hSemIdEq rfl
    (by simp [spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask, ps]; omega)
    hWorkers hWrapOpt hEnvW hSeq0

theorem mode2_stage_idx_lt {S s₁ s₂ idx₁ idx₂ : Nat}
    (hs12 : s₁ < s₂) (hs2 : s₂ < S)
    (h1 : if s₁ + 1 < S then idx₁ = s₁ else S - 1 ≤ idx₁)
    (h2 : if s₂ + 1 < S then idx₂ = s₂ else S - 1 ≤ idx₂) :
    idx₁ < idx₂ := by
  have h1Lt : s₁ + 1 < S := by omega
  simp only [h1Lt, ↓reduceIte] at h1
  split at h2 <;> omega

end Slinky.Builder
