/-
Top-level concurrent soundness proof for `buildPipeline`:
`Slinky.Builder.buildPipeline_concSound : Slinky.BuildPipelineConcSound Slinky.Builder.buildPipeline`.

Architecture:
1. Bound-based identity renaming (`renameKont_eq_of_bound`) & `parCount = 0` helpers
   (`noFailTrace_heap_len_mono`, `noFailTrace_par0_taskNoJoin`, `envBound_of_envInitOk`).
2. Single-step serialization (`serialize_one_parallel_loop`): splits at the first parallel loop
   via `split_first_parallel_loop`, unwinds its prefix via `noFailTrace_par0_to_prefixEval` +
   `prefixEval_preWrapPipe_parLoop`, derives `InvSwapOracle` via `prefixLoopMatch_invSwapOracle`,
   serializes via `serialize_parallel_loop_trace`, and glues the renamed suffix via
   `noFailTrace_equivariant` + `noFailTrace_shift_dead`, strictly decreasing `parCount`.
3. Strong induction on `parCount` (`noFailTrace_preWrapPipe_to_par0`).
4. Top-level assembly (`buildPipeline_concSound`): `wrapPipelineClosures_conc_sound` →
   `concEvalPipeline_to_noFailTrace` → `noFailTrace_preWrapPipe_empty_sems` →
   `noFailTrace_preWrapPipe_to_par0` → `singleTask_noFailTrace_to_evalStmt` →
   `buildPipeline_sound_of_refinesSound` → `transfer_post_of_initHeapEq`.
-/

module

public import Slinky.Builder.Concurrency.Oracle
public import Slinky.Builder.Concurrency.SemReset
public import Slinky.Builder.StmtOpt.TopLevel

@[expose] public section

namespace Slinky.Builder

/-! ### Section 1: Renaming, Heap-Length Monotonicity, & `parCount = 0` Helpers -/

private theorem renameKont_eq_of_bound {N T : Nat} {πA : IdPerm AllocId} {πT : IdPerm TaskId} :
    ∀ {k : List KontFrame}, (∀ f ∈ k, KontFrameBound N T f) →
    (∀ id : AllocId, id.id < N → πA.toFun id = id) →
    (∀ t : TaskId, t.id < T → πT.toFun t = t) →
    k.map (renameKontFrame πA πT) = k
  | [], _, _, _ => rfl
  | f :: rest, hB, hFixA, hFixT => by
    simp only [List.map_cons,
      renameKontFrame_eq_of_bound hFixA hFixT (hB f List.mem_cons_self),
      renameKont_eq_of_bound (fun g hg => hB g (List.mem_cons_of_mem _ hg)) hFixA hFixT]

private theorem envBound_of_envInitOk {h : Heap} {e : Env} (hInit : EnvInitOk h e) :
    EnvBound h.allocs.length e := by
  intro v; cases hEv : e v with
  | none => trivial
  | some rv =>
    have hLive := (hInit v rv hEv).1
    cases rv with
    | int _ | task _ => trivial
    | ptr op =>
      cases op with
      | none => trivial
      | some p =>
        refine ⟨rfl, ?_⟩
        cases hBk : p.backing with
        | none | const _ => trivial
        | alloc id =>
          have hL := hLive id (by simp [ValHasAllocId, hBk])
          unfold Heap.isLive at hL
          cases hg : h.get? id with
          | none => simp [hg] at hL
          | some _ => simp [BackingRel, φBound, (List.getElem?_eq_some_iff.mp hg).1]
    | buf b =>
      refine ⟨rfl, rfl, rfl, ?_⟩
      cases hBk : b.backing with
      | none | const _ => trivial
      | alloc id =>
        have hL := hLive id (by simp [ValHasAllocId, hBk])
        unfold Heap.isLive at hL
        cases hg : h.get? id with
        | none => simp [hg] at hL
        | some _ => simp [BackingRel, φBound, (List.getElem?_eq_some_iff.mp hg).1]

private theorem noFailTrace_heap_len_mono {opEnv : OpEnv} {steps : List (TaskId × Bool)}
    {cs₀ cs₁ : ConcState} (hWf : ConcWf cs₀) (hTr : NoFailTrace opEnv steps cs₀ cs₁) :
    cs₀.shared.heap.allocs.length ≤ cs₁.shared.heap.allocs.length := by
  induction hTr with
  | nil _ => exact Nat.le_refl _
  | cons hStep _ ih =>
    exact Nat.le_trans (noFailStep_lengths hWf hStep).1 (ih (noFailStep_preserves_wf hWf hStep))

private theorem noFailStep_nonPar_taskNoJoin {opEnv : OpEnv} {tid : TaskId} {cs cs' : ConcState}
    (hLen : cs.tasks.length = 1)
    (hNJ : ∀ ts, cs.tasks[0]? = some ts → TaskNoJoin ts)
    (hStep : NoFailStep opEnv tid false cs cs') :
    ∀ ts', cs'.tasks[0]? = some ts' → TaskNoJoin ts' := by
  have h0 : ∀ ts, cs.tasks[tid.id]? = some ts → tid = ⟨0⟩ ∧ TaskNoJoin ts := fun ts hAt => by
    have hLt := (List.getElem?_eq_some_iff.mp hAt).1
    have hTid0 : tid = ⟨0⟩ := by cases tid; simp only [TaskId.mk.injEq]; dsimp only at hLt; omega
    rw [hTid0] at hAt; exact ⟨hTid0, hNJ ts hAt⟩
  have hPush : ∀ {f₀ : KontFrame} {k : List KontFrame},
      (∀ ch sv, f₀ ≠ .joinLoop ch sv) → (∀ f ∈ k, ∀ ch sv, f ≠ .joinLoop ch sv) →
      ∀ f ∈ f₀ :: k, ∀ ch sv, f ≠ .joinLoop ch sv := fun hNe hK f hf ch sv =>
    (List.mem_cons.mp hf).elim (fun h => h ▸ hNe ch sv) (fun hm => hK f hm ch sv)
  cases hStep with
  | ret_done hAt | ret_seq_nil hAt | ret_seq_cons hAt | ret_restoreEnv hAt | ret_freeOnExit hAt
  | ret_loopNext_nil hAt | ret_loopNext_cons hAt | ret_joinLoop hAt _ _
  | step_nop hAt | step_block hAt | step_let hAt _ | step_loop_serial hAt _ _ _ _
  | step_allocate_ok hAt _ _ _ _ _ | step_makeBuffer_ok hAt _ _ _ _ _
  | step_cloneBuffer hAt _ | step_cropBuffer hAt _ _ | step_cropDim hAt _ _
  | step_sliceBuffer hAt _ _ | step_sliceDim hAt _ _ | step_transpose hAt _
  | step_call_ok hAt _ _ _ _ _ | step_copy hAt _ _ _ _ | step_check_pass hAt _ _ =>
    obtain ⟨rfl, hNJ0⟩ := h0 _ hAt
    intro ts' hAt'
    simp only [ConcState.setTask, ConcState.freeOnShared,
      List.getElem?_set_self (show 0 < cs.tasks.length by omega), Option.some.injEq] at hAt'
    subst ts'
    simp only [TaskNoJoin, TaskStatus.kontOf] at hNJ0 ⊢
    first
    | exact hNJ0
    | exact fun f hf => hNJ0 f (List.mem_cons_of_mem _ hf)
    | exact hPush (by simp) hNJ0
    | exact hPush (by simp) (fun f hf => hNJ0 f (List.mem_cons_of_mem _ hf))

private theorem noFailTrace_par0_taskNoJoin {opEnv : OpEnv} {steps : List (TaskId × Bool)}
    {cs₀ cs₁ : ConcState} (hLen : cs₀.tasks.length = 1) (hPar0 : parCount steps = 0)
    (hNJ : ∀ ts, cs₀.tasks[0]? = some ts → TaskNoJoin ts)
    (hTr : NoFailTrace opEnv steps cs₀ cs₁) :
    ∀ ts, cs₁.tasks[0]? = some ts → TaskNoJoin ts := by
  induction hTr with
  | nil _ => exact hNJ
  | @cons tid isPar rest csA csB csC hStep _ ih =>
    simp only [parCount, List.countP_cons] at hPar0
    have hF : isPar = false := by cases isPar <;> simp at hPar0 ⊢
    subst hF
    have hLenB : csB.tasks.length = 1 := by
      cases hStep <;> simp [ConcState.setTask, ConcState.freeOnShared, hLen]
    exact ih hLenB (by simpa [parCount] using hPar0) (noFailStep_nonPar_taskNoJoin hLen hNJ hStep)

/-! ### Section 2: Single Parallel-Loop Serialization Reduction -/

private theorem serialize_one_parallel_loop {spec : PipelineSpec} {al : AliasedPipeline}
    (hal : AliasedValid spec al) {opEnv : OpEnv}
    (hRefSpec : RefinesSound (rtEnvSpec opEnv) opEnv spec)
    {argVals : List Int} {inBufs outBufs : List BufferVal} {st₀ : RuntimeState}
    (hExt : ExternalInputsValid opEnv spec argVals inBufs outBufs st₀.heap)
    {steps : List (TaskId × Bool)} {csEnd : ConcState} :
    let rawBody := (emitRawPipeline al).body
    let s1 := if spec.options.noAliasBuffers then rawBody else aliasInPlace rawBody
    let nextId := max (al.nextVarId + 3 + spec.outputs.length) (stmtMaxVarId s1 + 1)
    let body := implementCopies s1 nextId
    let initEnv := setupPipelineEnv (emitRawPipeline al) argVals inBufs outBufs
    let stInit : RuntimeState := { st₀ with sems := Semaphores.empty }
    NoFailTrace opEnv steps ⟨[.running body initEnv []], stInit⟩ csEnd →
    csEnd.tasks[0]? = some (.done 0) →
    (∀ t ∈ csEnd.tasks, t = .done 0) →
    0 < parCount steps →
    ∃ (steps' : List (TaskId × Bool)) (csEnd' : ConcState),
      NoFailTrace opEnv steps' ⟨[.running body initEnv []], stInit⟩ csEnd' ∧
      parCount steps' < parCount steps ∧
      csEnd'.tasks[0]? = some (.done 0) ∧
      (∀ t ∈ csEnd'.tasks, t = .done 0) ∧
      ∀ id : AllocId, id.id < st₀.heap.allocs.length →
        csEnd'.shared.heap.get? id = csEnd.shared.heap.get? id := by
  intro rawBody s1 nextId body initEnv stInit hTr hEnd0 hAllDone hParPos
  have hPWP := preWrapPipe_props hal
  obtain ⟨hInitOk, _⟩ := setupPipelineEnv_initOk hal hExt
  have hInv0 : ConcStepInv ⟨[.running body initEnv []], stInit⟩ :=
    { wf := fun t ht => by
        simp only [List.mem_singleton] at ht; subst ht
        simp only [TaskStatus.syncWellFormed, List.all_nil, Bool.and_true]
        exact hPWP.syncWF
      tasks_bound := fun t ht => by
        simp only [List.mem_singleton] at ht; subst ht
        exact ⟨envBound_of_envInitOk hInitOk, fun _ h => by cases h⟩
      sems_zero_ge := fun _ _ _ _ => rfl }
  obtain ⟨sp⟩ := split_first_parallel_loop (by simp) hEnd0 hParPos hTr
  rcases hPreMk : sp.csPre with ⟨tsPre, shPre⟩
  have hTsPre : tsPre = [.running (.loop sp.sym sp.maxWorkers sp.bounds sp.stepE? sp.body) sp.env sp.k] := by
    have := sp.csPre_tasks; rw [hPreMk] at this; exact this
  subst tsPre
  have hTrPre : NoFailTrace opEnv sp.stepsPre ⟨[.running body initEnv []], stInit⟩
      ⟨[.running (.loop sp.sym sp.maxWorkers sp.bounds sp.stepE? sp.body) sp.env sp.k], shPre⟩ := hPreMk ▸ sp.trPre
  have hInvPre := noFailTrace_preserves_stepInv hInv0 hTrPre
  have hNJPre : ∀ f ∈ sp.k, ∀ ch sv, f ≠ .joinLoop ch sv :=
    noFailTrace_par0_taskNoJoin (by simp) sp.pre_par0
      (fun ts hAt => by simp at hAt; subst hAt; intro _ h; cases h) hTrPre
      (.running (.loop sp.sym sp.maxWorkers sp.bounds sp.stepE? sp.body) sp.env sp.k) rfl
  have hMwNe : sp.maxWorkers ≠ Stmt.loopSerial := by
    intro hEq
    have hMw := sp.hMw; rw [hEq, Stmt.loopSerial] at hMw
    simp only [evalIntExpr, evalExpr] at hMw
    injection hMw with hP; injection hP with h1 _
    have := sp.hMwGt; omega
  have hPreEval := noFailTrace_par0_to_prefixEval hPWP.syncWF sp.pre_par0 hTrPre
  obtain ⟨ctx, _, _, hOp, _, _, _, _, _, ⟨pm⟩⟩ :=
    prefixEval_preWrapPipe_parLoop hal hRefSpec (st₀ := stInit) hExt hMwNe hPreEval
  have hMw0 := hPreMk ▸ sp.hMw
  have hBnd0 := hPreMk ▸ sp.hBnd
  have hStp0 := hPreMk ▸ sp.hStp
  have hOracle : InvSwapOracle opEnv
      (spawnParallelLoop ⟨[.running (.loop sp.sym sp.maxWorkers sp.bounds sp.stepE? sp.body) sp.env sp.k], shPre⟩
        sp.sh₃ ⟨0⟩ sp.env sp.k sp.sym sp.body sp.iters) (fun t => t.id - 1) := by
    have hMwC : evalIntExpr ctx.opEnv.exprFns
        (ConcState.mk [.running (.loop sp.sym sp.maxWorkers sp.bounds sp.stepE? sp.body) sp.env sp.k] shPre).isTaskDone
        sp.env shPre sp.maxWorkers = .ok (sp.mw, sp.sh₁) := by rw [hOp]; exact hMw0
    have hBndC : evalIntervalExpr ctx.opEnv.exprFns
        (ConcState.mk [.running (.loop sp.sym sp.maxWorkers sp.bounds sp.stepE? sp.body) sp.env sp.k] shPre).isTaskDone
        sp.env sp.sh₁ sp.bounds = .ok (sp.iv, sp.sh₂) := by rw [hOp]; exact hBnd0
    have hStpC : evalOptIntExpr ctx.opEnv.exprFns
        (ConcState.mk [.running (.loop sp.sym sp.maxWorkers sp.bounds sp.stepE? sp.body) sp.env sp.k] shPre).isTaskDone
        sp.env sp.sh₂ sp.stepE? 1 = .ok (sp.step, sp.sh₃) := by rw [hOp]; exact hStp0
    have hO : InvSwapOracle ctx.opEnv
        (spawnParallelLoop ⟨[.running (.loop sp.sym sp.maxWorkers sp.bounds sp.stepE? sp.body) sp.env sp.k], shPre⟩
          sp.sh₃ ⟨0⟩ sp.env sp.k sp.sym sp.body sp.iters) (fun t => t.id - 1) :=
      @prefixLoopMatch_invSwapOracle _ _ _ _ _ _ _ _ pm sp.k sp.mw sp.step sp.iv sp.iters sp.sh₁ sp.sh₂ sp.sh₃
        hInvPre hMwC hBndC hStpC sp.hIt sp.hMwGt sp.hItGt
    rwa [hOp] at hO
  have hNoCl : isClosureStmt sp.body = false := by
    have hNC : stmtHasNoClosures sp.body = true := pm.hBodyOpt ▸ implementCopies_hasNoClosures pm.hS1NoCl
    cases hB : sp.body with
    | letStmt _ _ isCl _ _ =>
      rw [hB] at hNC; cases isCl <;> simp [stmtHasNoClosures, isClosureStmt] at hNC ⊢
    | _ => rfl
  let csBefore : ConcState := ⟨[.running (.loop sp.sym sp.maxWorkers sp.bounds sp.stepE? sp.body) sp.env sp.k], shPre⟩
  have hTrMid : NoFailTrace opEnv sp.midSteps
      (spawnParallelLoop csBefore sp.sh₃ ⟨0⟩ sp.env sp.k sp.sym sp.body sp.iters) sp.csExit := by
    have h := sp.trMid; rw [hPreMk] at h; exact h
  obtain ⟨πA, πT, serSteps, csSerEnd, hSerTr, hSerPar, hSerSh, hSerLen, hSerRoot, hSerDead,
      hExitDead, hFixA, hFixA0, hFixT, hFixT0⟩ :=
    (serialize_parallel_loop_trace hInvPre hNoCl hMw0 hBnd0 hStp0 sp.hIt sp.hMwGt sp.hItGt
      hTrMid sp.mid_no0 sp.hAllDone sp.hFc hOracle).exists_serial
  -- Establish `ConcWf` at `csAfterJoin := sp.csExit.setTask ⟨0⟩ (.returnOk sp.k)` and rename `sp.trPost`.
  have hParStep : NoFailStep opEnv ⟨0⟩ true csBefore
      (spawnParallelLoop csBefore sp.sh₃ ⟨0⟩ sp.env sp.k sp.sym sp.body sp.iters) :=
    .step_loop_parallel (cs := csBefore) (tid := ⟨0⟩) rfl hMw0 hBnd0 hStp0 sp.hIt sp.hMwGt sp.hItGt
  have hWfEnter := noFailStep_preserves_wf hInvPre.wf hParStep
  have hWfExit := noFailTrace_preserves_wf hWfEnter hTrMid
  have hSpawn0 : (spawnParallelLoop csBefore sp.sh₃ ⟨0⟩ sp.env sp.k sp.sym sp.body sp.iters).tasks[0]? =
      some (.returnOk (.joinLoop ((List.range sp.iters.length).map fun j => ⟨1 + j⟩) sp.env :: sp.k)) := by
    simp [csBefore, spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask]
  have hExit0 : sp.csExit.tasks[0]? =
      some (.returnOk (.joinLoop ((List.range sp.iters.length).map fun j => ⟨1 + j⟩) sp.env :: sp.k)) := by
    have hPres : ∀ {s : List (TaskId × Bool)} {cA cB : ConcState},
        NoFailTrace opEnv s cA cB → (∀ p ∈ s, p.1 ≠ ⟨0⟩) → cB.tasks[0]? = cA.tasks[0]? := by
      intro s cA cB hT; induction hT with
      | nil _ => intro _; rfl
      | @cons t _ _ c1 c2 _ hS _ ih =>
        intro hN
        have hNe : t ≠ ⟨0⟩ := hN _ List.mem_cons_self
        have hNeId : t.id ≠ 0 := fun h => hNe (by cases t; simp_all)
        have hStepEq : c2.tasks[0]? = c1.tasks[0]? := by
          cases hS with
          | step_loop_parallel hA _ _ _ _ _ _ =>
            have hPos : 0 < c1.tasks.length := by have := (List.getElem?_eq_some_iff.mp hA).1; omega
            simp only [spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask]
            rw [List.getElem?_set_ne hNeId, List.getElem?_append_left hPos]
          | ret_freeOnExit _ => simp only [ConcState.freeOnShared, ConcState.setTask]; exact List.getElem?_set_ne hNeId
          | _ => simp only [ConcState.setTask]; exact List.getElem?_set_ne hNeId
        exact (ih fun p hp => hN p (List.mem_cons_of_mem _ hp)).trans hStepEq
    exact (hPres hTrMid sp.mid_no0).trans hSpawn0
  have hWfPost : ConcWf (sp.csExit.setTask ⟨0⟩ (.returnOk sp.k)) :=
    noFailStep_preserves_wf (opEnv := opEnv) hWfExit (.ret_joinLoop hExit0 sp.hAllDone sp.hFc)
  have hFixAPost : AllocPermFixesGe (sp.csExit.setTask ⟨0⟩ (.returnOk sp.k)).shared.heap.allocs.length πA := hFixA
  have hFixTPost : TaskPermFixesGe (sp.csExit.setTask ⟨0⟩ (.returnOk sp.k)).tasks.length πT := by
    simpa [ConcState.setTask] using hFixT
  have hPostRen := noFailTrace_equivariant hWfPost hFixAPost hFixTPost sp.trPost
  have hFixTZero : πT.toFun ⟨0⟩ = ⟨0⟩ := hFixT0 ⟨0⟩ (by simp)
  have hKontEq : sp.k.map (renameKontFrame πA πT) = sp.k :=
    renameKont_eq_of_bound (hInvPre.tasks_bound _ List.mem_cons_self).2 hFixA0 hFixT0
  have hExitPos : 0 < sp.csExit.tasks.length := (List.getElem?_eq_some_iff.mp hExit0).1
  have hRenRoot : (renameConcState πA πT (sp.csExit.setTask ⟨0⟩ (.returnOk sp.k))).tasks[0]? = some (.returnOk sp.k) := by
    have h0 := renameTasks_getElem? (ts := (sp.csExit.setTask ⟨0⟩ (.returnOk sp.k)).tasks) πA πT hFixTPost ⟨0⟩
    rw [hFixTZero] at h0; dsimp only at h0
    simp only [renameConcState]; rw [h0]
    simp only [ConcState.setTask, List.getElem?_set_self hExitPos, Option.map_some, renameTaskStatus, hKontEq]
  have hRenDead : ∀ j, 1 ≤ j → j < (renameConcState πA πT (sp.csExit.setTask ⟨0⟩ (.returnOk sp.k))).tasks.length →
      (renameConcState πA πT (sp.csExit.setTask ⟨0⟩ (.returnOk sp.k))).tasks[j]? = some (.done 0) := by
    intro j hj1 hjLt
    simp only [renameConcState, renameTasks_length, ConcState.setTask, List.length_set] at hjLt
    have hAt := renameTasks_getElem?_inv (ts := (sp.csExit.setTask ⟨0⟩ (.returnOk sp.k)).tasks) πA πT hFixTPost ⟨j⟩
    simp only [renameConcState]
    rw [hAt]
    have hInvLt : (πT.invFun ⟨j⟩).id < sp.csExit.tasks.length := hFixT.inv_lt hjLt
    have hInvNe0 : (πT.invFun ⟨j⟩).id ≠ 0 := by
      intro hEq0
      have hEq : πT.invFun ⟨j⟩ = ⟨0⟩ := by cases h : πT.invFun ⟨j⟩; simp_all
      have hJ0 := congrArg πT.toFun hEq; rw [πT.right_inv, hFixTZero] at hJ0
      injection hJ0; omega
    simp only [ConcState.setTask, List.getElem?_set_ne (Ne.symm hInvNe0),
      hExitDead (πT.invFun ⟨j⟩).id (by omega) hInvLt, Option.map_some, renameTaskStatus]
  obtain ⟨postSteps₂, csEnd', hPost₂, hParPost₂, hShEnd', hDoneEnd'⟩ :=
    noFailTrace_shift_dead (renameConcState_wf πA πT hWfPost) hSerSh
      (by simp [renameConcState, ConcState.setTask, hExitPos]) hSerLen
      (hRenRoot.trans hSerRoot.symm)
      (fun ts hAt => by
        rw [hRenRoot, Option.some.injEq] at hAt; subst ts
        exact ⟨(fun _ _ h => by cases h), (fun f hf => hNJPre f hf)⟩)
      hRenDead hSerDead hPostRen
  have hRenAllDone : ∀ t ∈ (renameConcState πA πT csEnd).tasks, t = .done 0 := by
    intro t ht
    simp only [renameConcState, renameTasks, List.mem_map] at ht
    obtain ⟨i, hi, rfl⟩ := ht
    have hLt := List.mem_range.mp hi
    have hInvLt : (πT.invFun ⟨i⟩).id < csEnd.tasks.length :=
      (hFixT.mono (by have hTrLen : ∀ {s : List (TaskId × Bool)} {cA cB : ConcState},
                          ConcWf cA → NoFailTrace opEnv s cA cB → cA.tasks.length ≤ cB.tasks.length := by
                        intro s cA cB hW hT; induction hT with
                        | nil _ => exact Nat.le_refl _
                        | cons hS _ ih => exact Nat.le_trans (noFailStep_lengths hW hS).2.1 (ih (noFailStep_preserves_wf hW hS))
                      exact Nat.le_trans (by simp [ConcState.setTask]) (hTrLen hWfPost sp.trPost))).inv_lt hLt
    have hAt := List.getElem?_eq_getElem hInvLt
    have hEqD := hAllDone _ (List.getElem_mem hInvLt)
    simp [hAt, hEqD, renameTaskStatus]
  obtain ⟨hEnd0', hAllDone'⟩ := hDoneEnd' hRenAllDone
  refine ⟨sp.stepsPre ++ serSteps ++ postSteps₂, csEnd',
    (hTrPre.append hSerTr).append hPost₂, ?_, hEnd0', hAllDone', ?_⟩
  · have hParLt := sp.par_lt
    rw [parCount_map_tid] at hParPost₂
    simp only [parCount, List.countP_append] at hParPost₂ hSerPar hParLt ⊢
    have hPre0 : sp.stepsPre.countP Prod.snd = 0 := sp.pre_par0
    omega
  · intro id hIdLt0
    have hLePre := noFailTrace_heap_len_mono hInv0.wf hTrPre
    have hLeEnd := noFailTrace_heap_len_mono hWfPost sp.trPost
    have hFixAEnd : AllocPermFixesGe csEnd.shared.heap.allocs.length πA := hFixA.mono hLeEnd
    have hFixId : πA.toFun id = id := hFixA0 id (Nat.lt_of_lt_of_le hIdLt0 hLePre)
    have hInvId : πA.invFun id = id := by
      have := congrArg πA.invFun hFixId; rw [πA.left_inv] at this; exact this.symm
    rw [hShEnd']
    simp only [renameConcState, renameState]
    rw [renameHeap_get?_inv πA hFixAEnd id, hInvId]

/-! ### Section 3: Strong Induction on `parCount` & Top-Level `buildPipeline_concSound` -/

private theorem noFailTrace_preWrapPipe_to_par0 {spec : PipelineSpec} {al : AliasedPipeline}
    (hal : AliasedValid spec al) {opEnv : OpEnv}
    (hRefSpec : RefinesSound (rtEnvSpec opEnv) opEnv spec)
    {argVals : List Int} {inBufs outBufs : List BufferVal} {st₀ : RuntimeState}
    (hExt : ExternalInputsValid opEnv spec argVals inBufs outBufs st₀.heap) :
    let rawBody := (emitRawPipeline al).body
    let s1 := if spec.options.noAliasBuffers then rawBody else aliasInPlace rawBody
    let nextId := max (al.nextVarId + 3 + spec.outputs.length) (stmtMaxVarId s1 + 1)
    let body := implementCopies s1 nextId
    let initEnv := setupPipelineEnv (emitRawPipeline al) argVals inBufs outBufs
    let stInit : RuntimeState := { st₀ with sems := Semaphores.empty }
    ∀ (n : Nat) (steps : List (TaskId × Bool)) (csEnd : ConcState),
      parCount steps = n →
      NoFailTrace opEnv steps ⟨[.running body initEnv []], stInit⟩ csEnd →
      csEnd.tasks[0]? = some (.done 0) →
      (∀ t ∈ csEnd.tasks, t = .done 0) →
      ∃ (steps0 : List (TaskId × Bool)) (csEnd0 : ConcState),
        NoFailTrace opEnv steps0 ⟨[.running body initEnv []], stInit⟩ csEnd0 ∧
        parCount steps0 = 0 ∧
        csEnd0.tasks[0]? = some (.done 0) ∧
        ∀ id : AllocId, id.id < st₀.heap.allocs.length →
          csEnd0.shared.heap.get? id = csEnd.shared.heap.get? id := by
  intro rawBody s1 nextId body initEnv stInit n
  induction n using Nat.strong_induction_on with
  | ind n ih =>
    intro steps csEnd hN hTr hEnd0 hAllDone
    cases n with
    | zero => exact ⟨steps, csEnd, hTr, hN, hEnd0, fun _ _ => rfl⟩
    | succ m =>
      obtain ⟨steps', csEnd', hTr', hParLt, hEnd0', hAllDone', hHeapEq1⟩ :=
        serialize_one_parallel_loop hal hRefSpec hExt hTr hEnd0 hAllDone (by omega)
      obtain ⟨steps0, csEnd0, hTr0, hPar0, hEnd00, hHeapEq2⟩ :=
        ih (parCount steps') (by omega) steps' csEnd' rfl hTr' hEnd0' hAllDone'
      exact ⟨steps0, csEnd0, hTr0, hPar0, hEnd00, fun id hLt =>
        (hHeapEq2 id hLt).trans (hHeapEq1 id hLt)⟩

private theorem setupPipelineEnv_outputs_nonBroadcast {opEnv : OpEnv} {spec : PipelineSpec}
    {al : AliasedPipeline} (hal : AliasedValid spec al)
    {argVals : List Int} {inBufs outBufs : List BufferVal} {h₀ : Heap}
    (hExt : ExternalInputsValid opEnv spec argVals inBufs outBufs h₀) :
    NonBroadcastEnvOk (setupPipelineEnv (emitRawPipeline al) argVals inBufs outBufs)
      (NonBroadcastEnv.ofVars (emitRawPipeline al).outputs) := by
  have hSpecAl : al.ap.spec = spec := hal.folded_valid.base_valid.spec_eq
  have hOutLk := (setupPipelineEnv_lookupBuf_in_out (argVals := argVals) hal hExt.2.1 hExt.2.2.1).2
  intro v hv
  simp only [NonBroadcastEnv.ofVars, emitRawPipeline, hSpecAl, decide_eq_true_eq] at hv
  obtain ⟨j, hj, rfl⟩ := List.getElem_of_mem hv
  have hjO : j < outBufs.length := by have := hExt.2.2.1; omega
  exact ⟨outBufs[j], hOutLk j _ _ (List.getElem?_eq_getElem hj) (List.getElem?_eq_getElem hjO),
    hExt.2.2.2.2.2.2.1 outBufs[j] (List.getElem_mem hjO)⟩

private theorem setupPipelineEnv_with_body (p : Pipeline) (b : Stmt)
    (argVals : List Int) (inBufs outBufs : List BufferVal) :
    setupPipelineEnv { p with body := b } argVals inBufs outBufs =
      setupPipelineEnv p argVals inBufs outBufs := rfl

private theorem initConcPipeline_with_body (p : Pipeline) (b : Stmt)
    (argVals : List Int) (inBufs outBufs : List BufferVal) (st : RuntimeState) (sems : Semaphores) :
    { initConcPipeline { p with body := b } argVals inBufs outBufs st with
        shared := { st with sems := sems } } =
      { tasks := [.running b (setupPipelineEnv p argVals inBufs outBufs) []],
        shared := { st with sems := sems } } := rfl

private theorem optPipe_concSound {spec : PipelineSpec} {al : AliasedPipeline}
    (hal : AliasedValid spec al)
    {opEnv : OpEnv} {rtEnv : RuntimeOpEnv} (hRef : rtEnv.Refines opEnv spec)
    {argVals : List Int} {inBufs outBufs : List BufferVal} {st₀ st₁ : RuntimeState}
    (hExt : ExternalInputsValid opEnv spec argVals inBufs outBufs st₀.heap) :
    let rawPipe := emitRawPipeline al
    let s1 := if spec.options.noAliasBuffers then rawPipe.body else aliasInPlace rawPipe.body
    let nextId := max (al.nextVarId + 3 + spec.outputs.length) (stmtMaxVarId s1 + 1)
    let s2 := implementCopies s1 nextId
    let s3 := optimizeStmt (rawPipe.args ++ rawPipe.inputs ++ rawPipe.outputs) rawPipe.outputs s2
    ConcEvalPipeline rtEnv { rawPipe with body := s3 } argVals inBufs outBufs st₀ (.ok st₁) →
    OutputsMatchFunctional opEnv spec argVals inBufs outBufs st₀.heap st₁.heap ∧
    HeapFrame outBufs st₀.heap st₁.heap := by
  intro rawPipe s1 nextId s2 s3 hConcOpt
  have hPWP := preWrapPipe_props hal
  have hSyncWF : stmtSyncWellFormed s2 = true := hPWP.syncWF
  have hNoCl : stmtHasNoClosures s2 = true := hPWP.noClosures
  have hAllC : AllCallsInSpec spec s2 := hPWP.allCalls
  obtain ⟨hInitOk, _⟩ := setupPipelineEnv_initOk hal hExt
  have hInitOk3 : EnvInitOk st₀.heap (setupPipelineEnv { rawPipe with body := s3 } argVals inBufs outBufs) := by
    rw [setupPipelineEnv_with_body]; exact hInitOk
  have hRefS := refinesSound_of_refines hRef
  obtain ⟨semsSpec₀, stepsOpt, csEndOpt, hTrOpt, hRootOpt, hAllDoneOpt, hHeapEq1⟩ :=
    concEvalPipeline_to_noFailTrace_free (pipe := { rawPipe with body := s3 }) hRefS
      (optimizeStmt_syncFreeWellFormed hSyncWF)
      (optimizeStmt_freeVarsBound hSyncWF)
      (optimizeStmt_allCallsInSpec hAllC) hInitOk3 hConcOpt
  rw [initConcPipeline_with_body] at hTrOpt
  obtain ⟨steps, csEndSpec, hTrSpec, hRootSpec, hAllDoneSpec, hHeapEqOpt⟩ :=
    optimizeStmt_noFail_sound (sh := { st₀ with sems := semsSpec₀ })
      (opEnvShiftSpec_of_refines hRef) hSyncWF hNoCl
      hAllC (envAllocLt_of_envInitOk hInitOk)
      (setupPipelineEnv_outputs_nonBroadcast hal hExt) hTrOpt hRootOpt
  have hAllDoneSpec' : ∀ t ∈ csEndSpec.tasks, t = .done 0 := hAllDoneSpec hAllDoneOpt
  obtain ⟨semsEnd', hTrEmpty⟩ := noFailTrace_preWrapPipe_empty_sems hal hTrSpec
  have hRefSpec := rtEnvSpec_refinesSound hRefS
  obtain ⟨steps0, csEnd0, hTr0, hPar0, hRoot0, hHeapEq2⟩ :=
    noFailTrace_preWrapPipe_to_par0 hal hRefSpec hExt (parCount steps) steps
      { csEndSpec with shared := { csEndSpec.shared with sems := semsEnd' } }
      rfl hTrEmpty hRootSpec hAllDoneSpec'
  have hLen0 : csEnd0.tasks.length = 1 := (noFailTrace_par0_singleton rfl hPar0 hTr0).2
  have hEnd0Eq : csEnd0 = ⟨[.done 0], csEnd0.shared⟩ := by
    cases hC : csEnd0 with
    | mk ts sh =>
      rw [hC] at hLen0 hRoot0
      cases ts with
      | nil => simp at hLen0
      | cons t rest =>
        cases rest with
        | cons _ _ => simp at hLen0
        | nil => simp at hRoot0; subst t; rfl
  have hEvStmt : EvalStmt (rtEnvSpec opEnv)
      (setupPipelineEnv (emitRawPipeline al) argVals inBufs outBufs)
      { st₀ with sems := Semaphores.empty } s2 (.ok csEnd0.shared) :=
    singleTask_noFailTrace_to_evalStmt hSyncWF hPar0 (hEnd0Eq ▸ hTr0)
  obtain ⟨hMatch0, hFrame0⟩ := preWrapPipe_sound_of_refinesSound hal hRefSpec
    (st₀ := { st₀ with sems := Semaphores.empty }) hExt hEvStmt
  exact transfer_post_of_initHeapEq hExt.2.2.2.2.1
    (fun id hLt => (hHeapEq1 id hLt).symm.trans ((hHeapEqOpt id hLt).symm.trans (hHeapEq2 id hLt).symm))
    hMatch0 hFrame0

/-- **Main Concurrent Soundness Theorem (`buildPipeline_concSound`)**:
    every terminating concurrent execution (`ConcEvalPipeline ... (.ok st₁)`) of
    `buildPipeline spec` computes the exact functional outputs of `spec` and preserves `HeapFrame`. -/
theorem buildPipeline_concSound : BuildPipelineConcSound buildPipeline := by
  intro spec pipe _hWF hBuild opEnv rtEnv hRef argVals inBufs outBufs st₀ st₁ hExt hConc
  obtain ⟨_, _, _, al, _, _, _, _, _, _, _, hal, rfl⟩ := buildPipeline_ok_inv hBuild
  have hPWP := preWrapPipe_props hal
  have hConcOpt := wrapPipelineClosures_conc_sound (optimizeStmt_hasNoClosures hPWP.noClosures) hConc
  exact optPipe_concSound hal hRef hExt hConcOpt

/-- **Main Sequential Soundness Theorem (`buildPipeline_sound`)**: every succeeding sequential
    execution of `buildPipeline spec` matches `EvalFuncGraph` and satisfies `HeapFrame`. -/
theorem buildPipeline_sound : BuildPipelineSound buildPipeline := by
  intro spec pipe _hWF hBuild opEnv rtEnv hRef argVals inBufs outBufs st₀ st₁ hExt hEvalPipe
  obtain ⟨_, _, _, al, _, _, _, _, _, _, _, hal, rfl⟩ := buildPipeline_ok_inv hBuild
  have hPWP := preWrapPipe_props hal
  have hEvalOpt := wrapPipelineClosures_evalPipeline_iff.mp hEvalPipe
  have hConcOpt := evalPipeline_to_concEvalPipeline_of_syncFree
    (optimizeStmt_syncFreeWellFormed hPWP.syncWF)
    (optimizeStmt_hasNoClosures hPWP.noClosures) hEvalOpt
  exact optPipe_concSound hal hRef hExt hConcOpt

/-- **Main Sequential Completeness Theorem (`buildPipeline_complete`)**: under `ExternalInputsValid`
    and `FunctionalInputsSufficient`, `buildPipeline spec` evaluates to `.ok st₁` matching
    `EvalFuncGraph` and preserving `HeapFrame`. -/
theorem buildPipeline_complete : BuildPipelineComplete buildPipeline := by
  intro spec pipe hWF hBuild opEnv rtEnv hRef argVals inBufs outBufs st₀ hExt hSuff
  obtain ⟨_, _, _, al, _, hAna, hSlide, hAlias, _, _, _, hal, rfl⟩ := buildPipeline_ok_inv hBuild
  obtain ⟨hInitOk, hCoordRange⟩ := setupPipelineEnv_initOk hal hExt
  have hPWP := preWrapPipe_props hal
  set rawPipe := emitRawPipeline al
  set s1 := if spec.options.noAliasBuffers then rawPipe.body else aliasInPlace rawPipe.body
  set nextId := max (al.nextVarId + 3 + spec.outputs.length) (stmtMaxVarId s1 + 1)
  set s2 := implementCopies s1 nextId
  have hAllS2 : ∀ sems₀, ∃ st₂, EvalStmt (rtEnvValid opEnv spec rtEnv)
      (setupPipelineEnv rawPipe argVals inBufs outBufs) { st₀ with sems := sems₀ } s2 (.ok st₂) := by
    intro sems₀
    obtain ⟨stRaw, hEvRawValid⟩ :=
      emitRawPipeline_complete hAna hSlide hAlias hal hRef (st₀ := { st₀ with sems := sems₀ }) hExt hSuff
    obtain ⟨st₁, hEvS1⟩ : ∃ st₁, EvalStmt (rtEnvValid opEnv spec rtEnv)
        (setupPipelineEnv rawPipe argVals inBufs outBufs) { st₀ with sems := sems₀ } s1 (.ok st₁) := by
      by_cases hNoAlias : spec.options.noAliasBuffers = true
      · exact ⟨stRaw, by simpa [s1, hNoAlias] using hEvRawValid.toRtEnvValid⟩
      · simp only [s1, hNoAlias, Bool.false_eq_true, ↓reduceIte]
        cases hPureSeq : stmtIsPureSeq rawPipe.body with
        | false =>
          unfold aliasInPlace; simp only [hPureSeq, Bool.false_eq_true, ↓reduceIte]
          exact ⟨stRaw, hEvRawValid.toRtEnvValid⟩
        | true =>
          obtain ⟨stOpt, hEvOptValid, _, _, _, _⟩ :=
            aliasInPlace_complete (st₀ := { st₀ with sems := sems₀ }) hRef hPureSeq hInitOk hEvRawValid
          exact ⟨stOpt, hEvOptValid.toRtEnvValid⟩
    exact ⟨st₁, implementCopies_complete hCoordRange (startVarId := nextId) (by omega) hEvS1⟩
  obtain ⟨st₁, hEvS3⟩ := optimizeStmt_complete hRef hPWP.syncWF hPWP.noClosures hPWP.allCalls
    (envAllocLt_of_envInitOk hInitOk) (setupPipelineEnv_outputs_nonBroadcast hal hExt) hAllS2
  have hSpecAl : al.ap.spec = spec := hal.folded_valid.base_valid.spec_eq
  have hEvalOpt : EvalPipeline rtEnv
      { rawPipe with body := optimizeStmt (rawPipe.args ++ rawPipe.inputs ++ rawPipe.outputs) rawPipe.outputs s2 }
      argVals inBufs outBufs st₀ (.ok st₁) :=
    ⟨by simp [rawPipe, emitRawPipeline, hSpecAl, hExt.1],
     by simp [rawPipe, emitRawPipeline, hSpecAl, hExt.2.1],
     by simp [rawPipe, emitRawPipeline, hSpecAl, hExt.2.2.1], hEvS3⟩
  have hEvalPipe := wrapPipelineClosures_evalPipeline_iff.mpr hEvalOpt
  obtain ⟨hMatch, hFrame⟩ :=
    buildPipeline_sound spec _ hWF hBuild opEnv rtEnv hRef argVals inBufs outBufs st₀ st₁ hExt hEvalPipe
  exact ⟨st₁, hEvalPipe, hMatch, hFrame⟩

/-- Completeness of `buildPipelineNoChecks`: under `ExternalInputsValid` and
    `FunctionalInputsSufficient`, the check-stripped pipeline succeeds with matching outputs
    and `HeapFrame`. -/
theorem buildPipelineNoChecks_complete : BuildPipelineComplete buildPipelineNoChecks := by
  intro spec pipe hWF hBuild opEnv rtEnv hRef argVals inBufs outBufs st₀ hExt hSuff
  obtain ⟨sched, ap, fp, al, hRes, hAna, hSlide, hAlias, _, _, _, _, rfl⟩ :=
    buildPipelineNoChecks_ok_inv hBuild
  have hBuildChecked : buildPipeline spec =
      .ok (optimizePipeline spec (al.nextVarId + 3 + spec.outputs.length) (emitRawPipeline al)) := by
    simp [buildPipeline, hRes, hAna, hSlide, hAlias, bind, Except.bind]
  obtain ⟨st₁, hEvalChecked, hMatch, hFrame⟩ :=
    buildPipeline_complete spec _ hWF hBuildChecked opEnv rtEnv hRef argVals inBufs outBufs st₀ hExt hSuff
  have hEvalOpt := wrapPipelineClosures_evalPipeline_iff.mp hEvalChecked
  have hEvalNC : EvalPipeline rtEnv
      (optimizePipelineNoChecks spec (al.nextVarId + 3 + spec.outputs.length) (emitRawPipeline al))
      argVals inBufs outBufs st₀ (.ok st₁) := by
    unfold optimizePipelineNoChecks
    exact wrapPipelineClosures_evalPipeline_iff.mpr
      ⟨hEvalOpt.1, hEvalOpt.2.1, hEvalOpt.2.2.1, removeChecks_complete hEvalOpt.2.2.2⟩
  exact ⟨st₁, hEvalNC, hMatch, hFrame⟩

/-- Conditional soundness of `buildPipelineNoChecks`: under `ExternalInputsValid` and
    `FunctionalInputsSufficient`, any succeeding execution of `buildPipelineNoChecks spec`
    produces the exact same final state as `buildPipeline spec` and satisfies
    `OutputsMatchFunctional` and `HeapFrame`. -/
theorem buildPipelineNoChecks_sound_of_sufficient {spec : PipelineSpec} {pipe : Pipeline}
    (hWF : spec.WellFormed) (hBuild : buildPipelineNoChecks spec = .ok pipe)
    {opEnv : OpEnv} {rtEnv : RuntimeOpEnv} (hRef : rtEnv.Refines opEnv spec)
    {argVals : List Int} {inBufs outBufs : List BufferVal} {st₀ st₁ : RuntimeState}
    (hExt : ExternalInputsValid opEnv spec argVals inBufs outBufs st₀.heap)
    (hSuff : FunctionalInputsSufficient opEnv spec argVals inBufs outBufs st₀.heap)
    (hEvalNC : EvalPipeline rtEnv pipe argVals inBufs outBufs st₀ (.ok st₁)) :
    OutputsMatchFunctional opEnv spec argVals inBufs outBufs st₀.heap st₁.heap ∧
    HeapFrame outBufs st₀.heap st₁.heap := by
  obtain ⟨sched, ap, fp, al, hRes, hAna, hSlide, hAlias, _, _, _, _, rfl⟩ :=
    buildPipelineNoChecks_ok_inv hBuild
  have hBuildChecked : buildPipeline spec =
      .ok (optimizePipeline spec (al.nextVarId + 3 + spec.outputs.length) (emitRawPipeline al)) := by
    simp [buildPipeline, hRes, hAna, hSlide, hAlias, bind, Except.bind]
  obtain ⟨stOrig, hEvalChecked, hMatch, hFrame⟩ :=
    buildPipeline_complete spec _ hWF hBuildChecked opEnv rtEnv hRef argVals inBufs outBufs st₀ hExt hSuff
  have hOptOrig := wrapPipelineClosures_evalPipeline_iff.mp hEvalChecked
  have hOptNC := wrapPipelineClosures_evalPipeline_iff.mp hEvalNC
  have hEq : st₁ = stOrig := removeChecks_sound_of_eval_ok hOptOrig.2.2.2 hOptNC.2.2.2
  subst hEq
  exact ⟨hMatch, hFrame⟩

end Slinky.Builder
