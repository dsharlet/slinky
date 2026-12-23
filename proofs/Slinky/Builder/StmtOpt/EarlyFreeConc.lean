/-
Concurrent `NoFailTrace` soundness of `insertEarlyFree` (`insertEarlyFree_noFail_sound`).

Uses `EfConcHeap` / `EfConcShared` (`EarlyFreeConcInv.lean`) and `OrigTreeInv` +
`allocChildChain_no_other_task_has_id` (`EarlyFreeTreeInv.lean`) to prove a backward
lockstep-plus-stutter simulation from `insertEarlyFree s` to `s` under `rtEnvSpec opEnv`.
-/

module

public import Slinky.Builder.StmtOpt.EarlyFreeTreeInv

@[expose] public section

namespace Slinky.Builder

/-! ### Section 1: Continuation, Task, and State Simulation Relations -/

/-- Stack frames strictly above `.freeOnExit idF saved` that execute after `free(sym)` runs:
    only `.restoreEnv` and `.seq` frames whose remaining statements avoid `idF`. -/
inductive EfAfterFreeKont (idF : AllocId) : List KontFrame → List KontFrame → Prop where
  | nil : EfAfterFreeKont idF [] []
  | restoreEnv {k1 k2 : List KontFrame} {e : Env} :
      EfAfterFreeKont idF k1 k2 →
      EfAfterFreeKont idF (.restoreEnv e :: k1) (.restoreEnv e :: k2)
  | seq_after {k1 k2 : List KontFrame} {rest : List Stmt} {e : Env} :
      EfAfterFreeKont idF k1 k2 →
      EnvAvoidsDeadList (fun x => x = idF) e rest →
      stmtListSyncWellFormed rest = true →
      stmtListHasNoClosures rest = true →
      EfAfterFreeKont idF (.seq (insertEarlyFreeList rest) e :: k1) (.seq rest e :: k2)

/-- Continuation-stack relation between `csOpt` (`insertEarlyFree`) and `csOrig`. -/
inductive EfKontRel (n₀ : Nat) (dead : AllocId → Prop) : List KontFrame → List KontFrame → Prop where
  | nil : EfKontRel n₀ dead [] []
  | seq_plain {k1 k2 : List KontFrame} {rest : List Stmt} {e : Env} :
      stmtListSyncWellFormed rest = true →
      stmtListHasNoClosures rest = true →
      EfKontRel n₀ dead k1 k2 →
      EfKontRel n₀ dead (.seq (insertEarlyFreeList rest) e :: k1) (.seq rest e :: k2)
  | restoreEnv {k1 k2 : List KontFrame} {e : Env} :
      EfKontRel n₀ dead k1 k2 →
      EfKontRel n₀ dead (.restoreEnv e :: k1) (.restoreEnv e :: k2)
  | freeOnExit {k1 k2 : List KontFrame} {id : AllocId} {e : Env} :
      EfKontRel n₀ dead k1 k2 →
      EfKontRel n₀ dead (.freeOnExit id e :: k1) (.freeOnExit id e :: k2)
  | loopNext {k1 k2 : List KontFrame} {sym : Var} {iters : List Int} {body : Stmt} {e : Env} :
      stmtSyncWellFormed body = true →
      stmtHasNoClosures body = true →
      EfKontRel n₀ dead k1 k2 →
      EfKontRel n₀ dead (.loopNext sym iters (insertEarlyFree body) e :: k1)
        (.loopNext sym iters body e :: k2)
  | joinLoop {k1 k2 : List KontFrame} {chs : List TaskId} {e : Env} :
      EfKontRel n₀ dead k1 k2 →
      EfKontRel n₀ dead (.joinLoop chs e :: k1) (.joinLoop chs e :: k2)
  | seq_search {k1 k2 kTop1 kTop2 : List KontFrame} {rest : List Stmt} {sym : Var}
      {names : List Var} {vis : Bool} {e : Env} {idF : AllocId} {saved : Env} {bSym : BufferVal} :
      EfKontRel n₀ dead k1 k2 →
      EfAfterFreeKont idF kTop1 kTop2 →
      (insertFreeList sym names vis (insertEarlyFreeList rest)).2 = .inserted →
      stmtListSyncWellFormed rest = true →
      stmtListHasNoClosures rest = true →
      sym ∈ names → n₀ ≤ idF.id → ¬ dead idF →
      e.lookupBuf sym = some bSym → bSym.backing = .alloc idF →
      EnvIdsInNames idF e names →
      EfKontRel n₀ dead
        (.seq (insertFreeList sym names vis (insertEarlyFreeList rest)).1 e ::
          kTop1 ++ .freeOnExit idF saved :: k1)
        (.seq rest e :: kTop2 ++ .freeOnExit idF saved :: k2)
  | pending_free {k1 k2 kTop1 kTop2 : List KontFrame} {sym : Var} {e : Env}
      {idF : AllocId} {saved : Env} {bSym : BufferVal} :
      EfKontRel n₀ dead k1 k2 →
      EfAfterFreeKont idF kTop1 kTop2 →
      n₀ ≤ idF.id → ¬ dead idF →
      e.lookupBuf sym = some bSym → bSym.backing = .alloc idF →
      EfKontRel n₀ dead
        (.seq [freeCheckStmt sym] e :: kTop1 ++ .freeOnExit idF saved :: k1)
        (kTop2 ++ .freeOnExit idF saved :: k2)
  | pending_free_nil {k1 k2 : List KontFrame} {e : Env} :
      EfKontRel n₀ dead k1 k2 →
      EfKontRel n₀ dead (.seq [] e :: k1) k2

/-- Per-task simulation relation between `csOpt` and `csOrig`. -/
inductive EfTaskRel (n₀ : Nat) (dead : AllocId → Prop) : TaskStatus → TaskStatus → Prop where
  | done (c : Int) : EfTaskRel n₀ dead (.done c) (.done c)
  | returnOk {k1 k2 : List KontFrame} :
      EfKontRel n₀ dead k1 k2 → EfTaskRel n₀ dead (.returnOk k1) (.returnOk k2)
  | running_plain {s : Stmt} {e : Env} {k1 k2 : List KontFrame} :
      stmtSyncWellFormed s = true →
      stmtHasNoClosures s = true →
      EfKontRel n₀ dead k1 k2 →
      EfTaskRel n₀ dead (.running (insertEarlyFree s) e k1) (.running s e k2)
  | running_search {s : Stmt} {e : Env} {k1 k2 kTop1 kTop2 : List KontFrame}
      {sym : Var} {names : List Var} {vis : Bool} {idF : AllocId} {saved : Env} {bSym : BufferVal} :
      (insertFreeAux sym names vis (insertEarlyFree s)).2 = .inserted →
      stmtSyncWellFormed s = true →
      stmtHasNoClosures s = true →
      sym ∈ names → n₀ ≤ idF.id → ¬ dead idF →
      e.lookupBuf sym = some bSym → bSym.backing = .alloc idF →
      EnvIdsInNames idF e names →
      EfAfterFreeKont idF kTop1 kTop2 →
      EfKontRel n₀ dead k1 k2 →
      EfTaskRel n₀ dead
        (.running (insertFreeAux sym names vis (insertEarlyFree s)).1 e
          (kTop1 ++ .freeOnExit idF saved :: k1))
        (.running s e (kTop2 ++ .freeOnExit idF saved :: k2))
  | returnOk_pending_wrap {s : Stmt} {e : Env} {k1 k2 kTop1 kTop2 : List KontFrame}
      {sym : Var} {idF : AllocId} {saved : Env} {bSym : BufferVal} :
      stmtSyncWellFormed s = true →
      stmtHasNoClosures s = true →
      n₀ ≤ idF.id → ¬ dead idF →
      e.lookupBuf sym = some bSym → bSym.backing = .alloc idF →
      EfAfterFreeKont idF kTop1 kTop2 →
      EfKontRel n₀ dead k1 k2 →
      EfTaskRel n₀ dead
        (.returnOk (.seq [insertEarlyFree s, freeCheckStmt sym] e ::
          kTop1 ++ .freeOnExit idF saved :: k1))
        (.running s e (kTop2 ++ .freeOnExit idF saved :: k2))
  | running_free_check {e : Env} {k1 k2 kTop1 kTop2 : List KontFrame}
      {sym : Var} {idF : AllocId} {saved : Env} {bSym : BufferVal} :
      n₀ ≤ idF.id → ¬ dead idF →
      e.lookupBuf sym = some bSym → bSym.backing = .alloc idF →
      EfAfterFreeKont idF kTop1 kTop2 →
      EfKontRel n₀ dead k1 k2 →
      EfTaskRel n₀ dead
        (.running (freeCheckStmt sym) e (.seq [] e :: kTop1 ++ .freeOnExit idF saved :: k1))
        (.returnOk (kTop2 ++ .freeOnExit idF saved :: k2))

/-- Full concurrent state simulation invariant for `insertEarlyFree`. -/
structure EfConcRel (n₀ : Nat) (dead : AllocId → Prop) (csOpt csOrig : ConcState) : Prop where
  shared_rel : EfConcShared n₀ dead csOpt.shared csOrig.shared
  len_eq : csOpt.tasks.length = csOrig.tasks.length
  tasks_rel : ∀ (i : Nat) (ts1 ts2 : TaskStatus),
    csOpt.tasks[i]? = some ts1 → csOrig.tasks[i]? = some ts2 → EfTaskRel n₀ dead ts1 ts2
  orig_wf : ∀ (i : Nat) (ts : TaskStatus), csOrig.tasks[i]? = some ts → ts.syncWellFormed = true
  orig_tree : OrigTreeInv csOrig
  orig_avoids : ∀ (i : Nat) (ts : TaskStatus), csOrig.tasks[i]? = some ts → TaskAvoidsDead dead ts

/-! ### Section 2: Utility Lemmas on `EfAfterFreeKont`, `EfKontRel`, `EfTaskRel`, `EfConcRel` -/

private theorem efAfterFreeKont_noJoin {idF : AllocId} {k1 k2 : List KontFrame}
    (h : EfAfterFreeKont idF k1 k2) : ∀ chs e, .joinLoop chs e ∉ k2 := by
  induction h with
  | nil => intro _ _ hm; cases hm
  | restoreEnv _ ih | seq_after _ _ _ _ ih =>
    intro chs e hm; rcases List.mem_cons.mp hm with hC | htl
    · cases hC
    · exact ih chs e htl

private theorem efAfterFreeKont_avoidsId {idF : AllocId} {k1 k2 : List KontFrame}
    (h : EfAfterFreeKont idF k1 k2) : ∀ f ∈ k2, FrameAvoidsDead (fun x => x = idF) f := by
  induction h with
  | nil => intro _ hm; cases hm
  | restoreEnv _ ih =>
    intro f hf
    exact (List.mem_cons.mp hf).elim (fun h => h ▸ trivial) (ih f)
  | seq_after _ hAv _ _ ih =>
    intro f hf
    exact (List.mem_cons.mp hf).elim (fun h => h ▸ hAv) (ih f)

private theorem efAfterFreeKont_to_kontRel {n₀ : Nat} {dead : AllocId → Prop} {idF : AllocId}
    {kTop1 kTop2 k1 k2 : List KontFrame} (hTop : EfAfterFreeKont idF kTop1 kTop2)
    (hK : EfKontRel n₀ dead k1 k2) : EfKontRel n₀ dead (kTop1 ++ k1) (kTop2 ++ k2) := by
  induction hTop with
  | nil => exact hK
  | restoreEnv _ ih => exact .restoreEnv ih
  | seq_after _ _ hWf hNC ih => exact .seq_plain hWf hNC ih

private theorem kontFreeIds_mem_of_append_bot {kTop kBot : List KontFrame} {id : AllocId}
    {saved : Env} {x : AllocId} (hx : x ∈ KontFreeIds kBot) :
    x ∈ KontFreeIds (kTop ++ .freeOnExit id saved :: kBot) := by
  induction kTop with
  | nil => exact List.mem_cons_of_mem _ hx
  | cons f rest ih =>
    cases f <;> simp only [List.cons_append, KontFreeIds]
    all_goals try exact ih
    exact List.mem_cons_of_mem _ ih

private theorem efKontRel_dead_change {n₀ : Nat} {d1 d2 : AllocId → Prop} {k1 k2 : List KontFrame}
    (hImp : ∀ id, id ∈ KontFreeIds k2 → d2 id → d1 id) (hK : EfKontRel n₀ d1 k1 k2) :
    EfKontRel n₀ d2 k1 k2 := by
  induction hK with
  | nil => exact .nil
  | seq_plain hWf hNC _ ih => exact .seq_plain hWf hNC (ih hImp)
  | restoreEnv _ ih => exact .restoreEnv (ih hImp)
  | freeOnExit _ ih => exact .freeOnExit (ih fun id hid => hImp id (List.mem_cons_of_mem _ hid))
  | loopNext hWf hNC _ ih => exact .loopNext hWf hNC (ih hImp)
  | joinLoop _ ih => exact .joinLoop (ih hImp)
  | pending_free_nil _ ih => exact .pending_free_nil (ih hImp)
  | seq_search _ hTop hSt hWf hNC hSym hGe hNd hLk hBk hIn ih =>
    exact .seq_search (ih fun id hid => hImp id (kontFreeIds_mem_of_append_bot hid)) hTop hSt
      hWf hNC hSym hGe (fun hd2 => hNd (hImp _ kontFreeIds_mem_of_append hd2)) hLk hBk hIn
  | pending_free _ hTop hGe hNd hLk hBk ih =>
    exact .pending_free (ih fun id hid => hImp id (kontFreeIds_mem_of_append_bot hid)) hTop
      hGe (fun hd2 => hNd (hImp _ kontFreeIds_mem_of_append hd2)) hLk hBk

private theorem efTaskRel_dead_change {n₀ : Nat} {d1 d2 : AllocId → Prop} {ts1 ts2 : TaskStatus}
    (hImp : ∀ id, id ∈ TaskFreeIds ts2 → d2 id → d1 id) (hT : EfTaskRel n₀ d1 ts1 ts2) :
    EfTaskRel n₀ d2 ts1 ts2 := by
  cases hT with
  | done c => exact .done c
  | returnOk hK => exact .returnOk (efKontRel_dead_change hImp hK)
  | running_plain hWf hNC hK => exact .running_plain hWf hNC (efKontRel_dead_change hImp hK)
  | running_search hSt hWf hNC hSym hGe hNd hLk hBk hIn hTop hK =>
    exact .running_search hSt hWf hNC hSym hGe (fun hd2 => hNd (hImp _ kontFreeIds_mem_of_append hd2))
      hLk hBk hIn hTop (efKontRel_dead_change (fun id hid => hImp id (kontFreeIds_mem_of_append_bot hid)) hK)
  | returnOk_pending_wrap hWf hNC hGe hNd hLk hBk hTop hK =>
    exact .returnOk_pending_wrap hWf hNC hGe (fun hd2 => hNd (hImp _ kontFreeIds_mem_of_append hd2))
      hLk hBk hTop (efKontRel_dead_change (fun id hid => hImp id (kontFreeIds_mem_of_append_bot hid)) hK)
  | running_free_check hGe hNd hLk hBk hTop hK =>
    exact .running_free_check hGe (fun hd2 => hNd (hImp _ kontFreeIds_mem_of_append hd2))
      hLk hBk hTop (efKontRel_dead_change (fun id hid => hImp id (kontFreeIds_mem_of_append_bot hid)) hK)

private theorem efConcRel_isTaskDone {n₀ : Nat} {dead : AllocId → Prop} {csOpt csOrig : ConcState}
    (hRel : EfConcRel n₀ dead csOpt csOrig) : csOpt.isTaskDone = csOrig.isTaskDone := by
  have hLen := hRel.len_eq; funext tid; unfold ConcState.isTaskDone
  cases h1 : csOpt.tasks[tid.id]? with
  | none =>
    have hge := List.getElem?_eq_none_iff.mp h1
    simp [List.getElem?_eq_none (show csOrig.tasks.length ≤ tid.id by omega)]
  | some t1 =>
    have hlt2 : tid.id < csOrig.tasks.length := by have := (List.getElem?_eq_some_iff.mp h1).1; omega
    have h2 : csOrig.tasks[tid.id]? = some (csOrig.tasks[tid.id]'hlt2) := List.getElem?_eq_getElem hlt2
    generalize csOrig.tasks[tid.id]'hlt2 = t2 at h2
    rw [h2]; cases hRel.tasks_rel tid.id t1 t2 h1 h2 <;> rfl

private theorem efConcRel_allDone {n₀ : Nat} {dead : AllocId → Prop} {csOpt csOrig : ConcState}
    (hRel : EfConcRel n₀ dead csOpt csOrig) (chs : List TaskId) :
    csOpt.allDone chs = csOrig.allDone chs := by
  simp [ConcState.allDone, efConcRel_isTaskDone hRel]

private theorem efConcRel_firstFailureCode {n₀ : Nat} {dead : AllocId → Prop}
    {csOpt csOrig : ConcState} (hRel : EfConcRel n₀ dead csOpt csOrig) (chs : List TaskId) :
    csOpt.firstFailureCode chs = csOrig.firstFailureCode chs := by
  have hLen := hRel.len_eq
  have hRet : ∀ tid, csOpt.taskReturnCode? tid = csOrig.taskReturnCode? tid := by
    intro tid; unfold ConcState.taskReturnCode?
    cases h1 : csOpt.tasks[tid.id]? with
    | none =>
      have hge := List.getElem?_eq_none_iff.mp h1
      simp [List.getElem?_eq_none (show csOrig.tasks.length ≤ tid.id by omega)]
    | some t1 =>
      have hlt2 : tid.id < csOrig.tasks.length := by have := (List.getElem?_eq_some_iff.mp h1).1; omega
      have h2 : csOrig.tasks[tid.id]? = some (csOrig.tasks[tid.id]'hlt2) := List.getElem?_eq_getElem hlt2
      generalize csOrig.tasks[tid.id]'hlt2 = t2 at h2
      rw [h2]; cases hRel.tasks_rel tid.id t1 t2 h1 h2 <;> rfl
  unfold ConcState.firstFailureCode; congr 1; funext acc tid; rw [hRet]

private theorem efConcRel_get_orig {n₀ : Nat} {dead : AllocId → Prop} {csOpt csOrig : ConcState}
    (hRel : EfConcRel n₀ dead csOpt csOrig) {tid : TaskId} {tsOpt : TaskStatus}
    (hOpt : csOpt.tasks[tid.id]? = some tsOpt) :
    ∃ tsOrig, csOrig.tasks[tid.id]? = some tsOrig ∧ EfTaskRel n₀ dead tsOpt tsOrig := by
  have hlt2 : tid.id < csOrig.tasks.length := by
    have := (List.getElem?_eq_some_iff.mp hOpt).1; have := hRel.len_eq; omega
  exact ⟨csOrig.tasks[tid.id]'hlt2, List.getElem?_eq_getElem hlt2,
    hRel.tasks_rel tid.id tsOpt _ hOpt (List.getElem?_eq_getElem hlt2)⟩

private theorem lookupBuffers_mem_var {e : Env} :
    ∀ {syms : List Var} {bs : List BufferVal}, lookupBuffers e syms = .ok bs →
      ∀ b ∈ bs, ∃ v ∈ syms, e.lookupBuf v = some b
  | [], bs, h => by
    simp only [lookupBuffers, List.mapM_nil, pure, Except.pure, Except.ok.injEq] at h; subst h
    intro _ hm; cases hm
  | s :: rest, bs, h => by
    simp only [lookupBuffers, List.mapM_cons, bind, Except.bind] at h
    cases hLk : e.lookupBuf s with
    | none => rw [hLk] at h; cases h
    | some b0 =>
      rw [hLk] at h; dsimp only at h
      cases hR : lookupBuffers e rest with
      | error _ => unfold lookupBuffers at hR; rw [hR] at h; cases h
      | ok r =>
        have hR' := hR; unfold lookupBuffers at hR'; rw [hR'] at h
        simp only [pure, Except.pure, Except.ok.injEq] at h; subst h
        intro b hb; rcases List.mem_cons.mp hb with rfl | htl
        · exact ⟨s, List.mem_cons_self, hLk⟩
        · obtain ⟨v, hv, hLv⟩ := lookupBuffers_mem_var hR b htl
          exact ⟨v, List.mem_cons_of_mem _ hv, hLv⟩

private theorem noFailStep_preserves_syncWellFormed {opEnv : OpEnv} {tid : TaskId} {isPar : Bool}
    {cs cs' : ConcState}
    (hWf : ∀ (i : Nat) (ts : TaskStatus), cs.tasks[i]? = some ts → ts.syncWellFormed = true)
    (hStep : NoFailStep opEnv tid isPar cs cs') :
    ∀ (i : Nat) (ts : TaskStatus), cs'.tasks[i]? = some ts → ts.syncWellFormed = true := by
  have hSet : ∀ {tsNew : TaskStatus} {sh' : RuntimeState}, tsNew.syncWellFormed = true →
      ∀ (i : Nat) (ts : TaskStatus), ({ cs.setTask tid tsNew with shared := sh' } : ConcState).tasks[i]? = some ts → ts.syncWellFormed = true := by
    intro tsNew sh' hT i ts hAt; simp only [ConcState.setTask, List.getElem?_set] at hAt
    by_cases hE : tid.id = i
    · subst hE; simp only [↓reduceIte] at hAt; split at hAt
      · simp only [Option.some.injEq] at hAt; subst hAt; exact hT
      · cases hAt
    · simp only [hE, ↓reduceIte] at hAt; exact hWf i ts hAt
  cases hStep with
  | ret_done _ => exact hSet rfl
  | ret_seq_nil hAt | ret_restoreEnv hAt | ret_freeOnExit hAt | ret_loopNext_nil hAt | ret_joinLoop hAt _ _ =>
    have hw := hWf _ _ hAt; simp only [TaskStatus.syncWellFormed, List.all_cons, Bool.and_eq_true] at hw
    exact hSet hw.2
  | ret_seq_cons hAt =>
    have hw := hWf _ _ hAt
    simp only [TaskStatus.syncWellFormed, List.all_cons, KontFrame.syncWellFormed, stmtListSyncWellFormed, Bool.and_eq_true] at hw
    exact hSet (by simp [TaskStatus.syncWellFormed, KontFrame.syncWellFormed, hw])
  | ret_loopNext_cons hAt =>
    have hw := hWf _ _ hAt
    simp only [TaskStatus.syncWellFormed, List.all_cons, KontFrame.syncWellFormed, Bool.and_eq_true] at hw
    exact hSet (by simp [TaskStatus.syncWellFormed, KontFrame.syncWellFormed, hw])
  | step_nop hAt | step_call_ok hAt _ _ _ _ _ | step_copy hAt _ _ _ _ | step_check_pass hAt _ _ =>
    have hw := hWf _ _ hAt; simp only [TaskStatus.syncWellFormed, Bool.and_eq_true] at hw
    exact hSet hw.2
  | step_block hAt =>
    have hw := hWf _ _ hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    exact hSet (by simp [TaskStatus.syncWellFormed, KontFrame.syncWellFormed, hw])
  | step_let hAt _ | step_loop_serial hAt _ _ _ _ | step_allocate_ok hAt _ _ _ _ _
  | step_makeBuffer_ok hAt _ _ _ _ _ | step_cropBuffer hAt _ _ | step_cropDim hAt _ _
  | step_sliceBuffer hAt _ _ | step_sliceDim hAt _ _ =>
    have hw := hWf _ _ hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    exact hSet (by simp [TaskStatus.syncWellFormed, KontFrame.syncWellFormed, hw])
  | step_cloneBuffer hAt _ | step_transpose hAt _ =>
    have hw := hWf _ _ hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    exact hSet (by simp [TaskStatus.syncWellFormed, KontFrame.syncWellFormed, hw])
  | @step_loop_parallel _ _ env k sym _ _ _ body _ _ _ iters _ _ _ hAt _ _ _ _ _ _ =>
    have hw := hWf _ _ hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    have hInitWf : stmtSyncWellFormed (initWorkerTask env body (some sym)).1 = true := by
      unfold initWorkerTask; cases body with
      | letStmt _ _ isCl _ _ => cases isCl <;> [exact hw.1.2; exact (Bool.and_eq_true _ _ |>.mp hw.1.2).2]
      | _ => exact hw.1.2
    intro i ts hAtI
    simp only [spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask, List.getElem?_set] at hAtI
    by_cases hE : tid.id = i
    · subst hE; simp only [↓reduceIte] at hAtI; split at hAtI
      · simp only [Option.some.injEq] at hAtI; subst hAtI
        simp [TaskStatus.syncWellFormed, KontFrame.syncWellFormed, hw.2]
      · cases hAtI
    · simp only [hE, ↓reduceIte] at hAtI
      by_cases hlt : i < cs.tasks.length
      · rw [List.getElem?_append_left hlt] at hAtI; exact hWf i ts hAtI
      · rw [List.getElem?_append_right (by omega), List.getElem?_map] at hAtI
        cases hIt : iters[i - cs.tasks.length]? with
        | none => simp [hIt] at hAtI
        | some _ =>
          simp only [hIt, Option.map_some, Option.some.injEq] at hAtI; subst hAtI
          simp [TaskStatus.syncWellFormed, hInitWf]

private theorem noFailStep_preserves_avoids {opEnv : OpEnv} {dead : AllocId → Prop}
    {tid : TaskId} {isPar : Bool} {cs cs' : ConcState}
    (hWf : ∀ (i : Nat) (ts : TaskStatus), cs.tasks[i]? = some ts → ts.syncWellFormed = true)
    (hAv : ∀ (i : Nat) (ts : TaskStatus), cs.tasks[i]? = some ts → TaskAvoidsDead dead ts)
    (hDeadLt : ∀ d, dead d → d.id < cs.shared.heap.allocs.length)
    (hNC : ∀ s e k, cs.tasks[tid.id]? = some (.running s e k) → stmtHasNoClosures s = true)
    (hStep : NoFailStep opEnv tid isPar cs cs') :
    ∀ (i : Nat) (ts : TaskStatus), cs'.tasks[i]? = some ts → TaskAvoidsDead dead ts := by
  have hSet : ∀ {tsNew : TaskStatus} {sh' : RuntimeState}, TaskAvoidsDead dead tsNew →
      ∀ (i : Nat) (ts : TaskStatus), ({ cs.setTask tid tsNew with shared := sh' } : ConcState).tasks[i]? = some ts → TaskAvoidsDead dead ts := by
    intro tsNew sh' hT i ts hAt; simp only [ConcState.setTask, List.getElem?_set] at hAt
    by_cases hE : tid.id = i
    · subst hE; simp only [↓reduceIte] at hAt; split at hAt
      · simp only [Option.some.injEq] at hAt; subst hAt; exact hT
      · cases hAt
    · simp only [hE, ↓reduceIte] at hAt; exact hAv i ts hAt
  cases hStep with
  | ret_done _ => exact hSet trivial
  | ret_seq_nil hAt | ret_restoreEnv hAt | ret_freeOnExit hAt | ret_loopNext_nil hAt | ret_joinLoop hAt _ _ =>
    have ha := hAv _ _ hAt; exact hSet fun f hf => ha f (List.mem_cons_of_mem _ hf)
  | ret_seq_cons hAt =>
    have ha := hAv _ _ hAt
    have hHd : EnvAvoidsDeadList dead _ (_ :: _) := ha _ List.mem_cons_self
    refine hSet ⟨fun v rv hv hd => (Bool.or_eq_false_iff.mp (hHd v rv hv hd)).1, fun f hf => ?_⟩
    rcases List.mem_cons.mp hf with rfl | htl
    · exact fun v rv hv hd => (Bool.or_eq_false_iff.mp (hHd v rv hv hd)).2
    · exact ha f (List.mem_cons_of_mem _ htl)
  | ret_loopNext_cons hAt =>
    have ha := hAv _ _ hAt
    have hHd : EnvAvoidsDead dead _ _ := ha _ List.mem_cons_self
    refine hSet ⟨envAvoidsDead_set hHd (fun _ _ h => by simp [ValHasAllocId] at h), fun f hf => ?_⟩
    rcases List.mem_cons.mp hf with rfl | htl
    · exact hHd
    · exact ha f (List.mem_cons_of_mem _ htl)
  | step_nop hAt | step_call_ok hAt _ _ _ _ _ | step_copy hAt _ _ _ _ | step_check_pass hAt _ _ =>
    exact hSet (hAv _ _ hAt).2
  | step_block hAt =>
    have ha := hAv _ _ hAt
    exact hSet fun f hf => (List.mem_cons.mp hf).elim (fun h => h ▸ ha.1) (fun h => ha.2 f h)
  | @step_let _ _ env env₁ k lets body isCl _ _ sh₁ hAt hLets =>
    have hw := hWf _ _ hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    have hnc := hNC _ _ _ hAt; simp only [stmtHasNoClosures, Bool.and_eq_true, Bool.not_eq_true'] at hnc
    have ha := hAv _ _ hAt
    have hAvB : EnvAvoidsDead dead (applyLetEnv lets env₁ isCl) body := by
      rw [hnc.1]; simp only [applyLetEnv, Bool.false_eq_true, ↓reduceIte]
      intro v rv hv ⟨d, hd, hHas⟩
      have hNotLets : ∀ u rvu, env u = some rvu → exprMentionsVarLets u lets = true → ¬ ValHasAllocId d rvu := by
        intro u rvu hu hM hId
        have hF := ha.1 u rvu hu ⟨d, hd, hId⟩; simp only [stmtMentionsVar, Bool.or_eq_false_iff] at hF
        have hAny : ∀ ls, exprMentionsVarLets u ls = true → ls.any (fun (w, e) => w == u || exprMentionsVar u e) = true := by
          intro ls; induction ls with
          | nil => intro hm; simp [exprMentionsVarLets] at hm
          | cons p rs ihl =>
            intro hm; simp only [exprMentionsVarLets, Bool.or_eq_true] at hm
            simp only [List.any_cons, Bool.or_eq_true]; exact hm.elim (fun h1 => Or.inl (Or.inr h1)) (fun h2 => Or.inr (ihl h2))
        simp [hAny lets hM] at hF
      rcases evalLetExprBindings_noAllocId opEnv.exprFns cs.isTaskDone d lets env cs.shared env₁ sh₁ hw.1.1 hNotLets hLets v rv hv with hN | ⟨_, hOld⟩
      · exact absurd hHas hN
      · exact (Bool.or_eq_false_iff.mp (ha.1 v rv hOld ⟨d, hd, hHas⟩)).2
    exact hSet ⟨hAvB, fun f hf => (List.mem_cons.mp hf).elim (fun h => h ▸ trivial) (fun h => ha.2 f h)⟩
  | step_loop_serial hAt _ _ _ _ =>
    have ha := hAv _ _ hAt
    exact hSet fun f hf => (List.mem_cons.mp hf).elim
      (fun h => h ▸ fun v rv hv hd => (Bool.or_eq_false_iff.mp (ha.1 v rv hv hd)).2) (fun h => ha.2 f h)
  | @step_loop_parallel _ _ env k sym _ _ _ body _ _ _ iters _ _ _ hAt _ _ _ _ _ _ =>
    have ha := hAv _ _ hAt; have hnc := hNC _ _ _ hAt; simp only [stmtHasNoClosures] at hnc
    intro i ts hAtI
    simp only [spawnParallelLoop, concStateRel_initWorkerTask_of_noClosures hnc,
      ConcState.spawnTasks, ConcState.setTask, List.getElem?_set] at hAtI
    by_cases hE : tid.id = i
    · subst hE; simp only [↓reduceIte] at hAtI; split at hAtI
      · simp only [Option.some.injEq] at hAtI; subst hAtI
        exact fun f hf => (List.mem_cons.mp hf).elim (fun h => h ▸ trivial) (fun h => ha.2 f h)
      · cases hAtI
    · simp only [hE, ↓reduceIte] at hAtI
      by_cases hlt : i < cs.tasks.length
      · rw [List.getElem?_append_left hlt] at hAtI; exact hAv i ts hAtI
      · rw [List.getElem?_append_right (by omega), List.getElem?_map] at hAtI
        cases hIt : iters[i - cs.tasks.length]? with
        | none => simp [hIt] at hAtI
        | some iv =>
          simp only [hIt, Option.map_some, Option.some.injEq] at hAtI; subst hAtI
          exact ⟨envAvoidsDead_set (fun v rv hv hd => (Bool.or_eq_false_iff.mp (ha.1 v rv hv hd)).2)
            (fun _ _ h => by simp [ValHasAllocId] at h), fun _ hm => by cases hm⟩
  | @step_allocate_ok _ _ env k sym storage _ _ body _ rawDims idN bufN _ sh₁ sh₂ hAt hEs hDs _ _ hAlc =>
    have hw := hWf _ _ hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    have ha := hAv _ _ hAt
    obtain ⟨h1, _⟩ := pure_eval_eq_st (fun a b => evalIntExpr_of_isPure (st₁ := a) (st₂ := b) hw.1.1.1) hEs; subst h1
    obtain ⟨h2, _⟩ := pure_eval_eq_st (fun a b => evalDimExprs_of_isPure (st₁ := a) (st₂ := b) hw.1.1.2) hDs; subst h2
    have hNew : ∀ d, dead d → ¬ ValHasAllocId d (.buf bufN) := fun d hd hHas => by
      unfold Heap.alloc at hAlc; simp only [Prod.mk.injEq] at hAlc
      rw [← hAlc.2.1] at hHas; simp only [ValHasAllocId, BufBacking.alloc.injEq] at hHas
      have := hDeadLt d hd; rw [← hHas] at this; exact Nat.lt_irrefl _ this
    exact hSet ⟨envAvoidsDead_set (fun v rv hv hd => (Bool.or_eq_false_iff.mp (ha.1 v rv hv hd)).2) hNew,
      fun f hf => (List.mem_cons.mp hf).elim (fun h => h ▸ trivial) (fun h => ha.2 f h)⟩
  | @step_makeBuffer_ok _ _ env k sym baseE? _ _ body _ baseVal? _ buf sh₁ sh₂ _ hAt _ hBase _ hMk _ =>
    have hw := hWf _ _ hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    have ha := hAv _ _ hAt
    have hNew : ∀ d, dead d → ¬ ValHasAllocId d (.buf buf) := fun d hd hHas => by
      obtain ⟨bv, hBv, hId⟩ := buildMakeBufferVal_alloc_ef hMk hHas
      cases baseE? with
      | none => rw [hBase.1] at hBv; cases hBv
      | some be =>
        obtain ⟨bv0, hEvB, hEq⟩ := hBase; rw [hEq, Option.some.injEq] at hBv; subst hBv
        exact evalExpr_noAllocId opEnv.exprFns cs.isTaskDone d be env sh₁ sh₂ bv0 hw.1.1.1.1
          (fun u rvu hu hM hU => by have hF := ha.1 u rvu hu ⟨d, hd, hU⟩; simp [stmtMentionsVar, hM] at hF) hEvB hId
    exact hSet ⟨envAvoidsDead_set (fun v rv hv hd => (Bool.or_eq_false_iff.mp (ha.1 v rv hv hd)).2) hNew,
      fun f hf => (List.mem_cons.mp hf).elim (fun h => h ▸ trivial) (fun h => ha.2 f h)⟩
  | step_cloneBuffer hAt hLk | step_transpose hAt hLk =>
    have ha := hAv _ _ hAt
    exact hSet ⟨envAvoidsDead_set (fun v rv hv hd => (Bool.or_eq_false_iff.mp (ha.1 v rv hv hd)).2)
      (fun d hd hHas => by have hF := ha.1 _ (.buf _) (env_eq_some_buf_of_lookupBuf hLk) ⟨d, hd, hHas⟩; simp [stmtMentionsVar] at hF),
      fun f hf => (List.mem_cons.mp hf).elim (fun h => h ▸ trivial) (fun h => ha.2 f h)⟩
  | step_cropBuffer hAt hLk _ =>
    have ha := hAv _ _ hAt
    exact hSet ⟨envAvoidsDead_set (fun v rv hv hd => (Bool.or_eq_false_iff.mp (ha.1 v rv hv hd)).2)
      (fun d hd hHas => by have hF := ha.1 _ (.buf _) (env_eq_some_buf_of_lookupBuf hLk) ⟨d, hd, cropBuffer_backing_alloc_ef hHas⟩; simp [stmtMentionsVar] at hF),
      fun f hf => (List.mem_cons.mp hf).elim (fun h => h ▸ trivial) (fun h => ha.2 f h)⟩
  | step_cropDim hAt hLk _ =>
    have ha := hAv _ _ hAt
    exact hSet ⟨envAvoidsDead_set (fun v rv hv hd => (Bool.or_eq_false_iff.mp (ha.1 v rv hv hd)).2)
      (fun d hd hHas => by have hF := ha.1 _ (.buf _) (env_eq_some_buf_of_lookupBuf hLk) ⟨d, hd, cropDim_backing_alloc_ef hHas⟩; simp [stmtMentionsVar] at hF),
      fun f hf => (List.mem_cons.mp hf).elim (fun h => h ▸ trivial) (fun h => ha.2 f h)⟩
  | step_sliceBuffer hAt hLk _ =>
    have ha := hAv _ _ hAt
    exact hSet ⟨envAvoidsDead_set (fun v rv hv hd => (Bool.or_eq_false_iff.mp (ha.1 v rv hv hd)).2)
      (fun d hd hHas => by have hF := ha.1 _ (.buf _) (env_eq_some_buf_of_lookupBuf hLk) ⟨d, hd, sliceBuffer_backing_alloc_ef hHas⟩; simp [stmtMentionsVar] at hF),
      fun f hf => (List.mem_cons.mp hf).elim (fun h => h ▸ trivial) (fun h => ha.2 f h)⟩
  | step_sliceDim hAt hLk _ =>
    have ha := hAv _ _ hAt
    exact hSet ⟨envAvoidsDead_set (fun v rv hv hd => (Bool.or_eq_false_iff.mp (ha.1 v rv hv hd)).2)
      (fun d hd hHas => by have hF := ha.1 _ (.buf _) (env_eq_some_buf_of_lookupBuf hLk) ⟨d, hd, sliceDim_backing_alloc_ef hHas⟩; simp [stmtMentionsVar] at hF),
      fun f hf => (List.mem_cons.mp hf).elim (fun h => h ▸ trivial) (fun h => ha.2 f h)⟩

private theorem efConcRel_lockstep_setTask {opEnv : OpEnv} {n₀ : Nat} {dead : AllocId → Prop}
    {csOpt csOrig : ConcState} {tid : TaskId} {tsOpt' tsOrig' : TaskStatus}
    {shOpt' shOrig' : RuntimeState}
    (hRel : EfConcRel n₀ dead csOpt csOrig)
    (hStepOrig : NoFailStep opEnv tid false csOrig { csOrig.setTask tid tsOrig' with shared := shOrig' })
    (hNC : ∀ s e k, csOrig.tasks[tid.id]? = some (.running s e k) → stmtHasNoClosures s = true)
    (hSh' : EfConcShared n₀ dead shOpt' shOrig')
    (hT' : EfTaskRel n₀ dead tsOpt' tsOrig') :
    EfConcRel n₀ dead { csOpt.setTask tid tsOpt' with shared := shOpt' }
      { csOrig.setTask tid tsOrig' with shared := shOrig' } := by
  have hLen := hRel.len_eq
  refine ⟨hSh', by simp [ConcState.setTask, hLen], fun i a b ha hb => ?_,
    noFailStep_preserves_syncWellFormed hRel.orig_wf hStepOrig,
    origTreeInv_step hRel.orig_tree hRel.orig_wf hStepOrig,
    noFailStep_preserves_avoids hRel.orig_wf hRel.orig_avoids
      (fun d hd => hRel.shared_rel.heap_rel.len_eq ▸ hRel.shared_rel.heap_rel.dead_lt d hd) hNC hStepOrig⟩
  simp only [ConcState.setTask, List.getElem?_set] at ha hb
  by_cases hE : tid.id = i
  · subst hE
    by_cases hlt : tid.id < csOpt.tasks.length
    · have hlt2 : tid.id < csOrig.tasks.length := by omega
      simp only [hlt, hlt2, ↓reduceIte, Option.some.injEq] at ha hb; subst ha; subst hb; exact hT'
    · simp only [hlt, ↓reduceIte] at ha; cases ha
  · simp only [hE, ↓reduceIte] at ha hb; exact hRel.tasks_rel i a b ha hb

private theorem efConcRel_opt_stutter {n₀ : Nat} {dead : AllocId → Prop}
    {csOpt csOrig : ConcState} {tid : TaskId} {tsOpt' tsOrig : TaskStatus}
    (hRel : EfConcRel n₀ dead csOpt csOrig)
    (hOrig : csOrig.tasks[tid.id]? = some tsOrig)
    (hT' : EfTaskRel n₀ dead tsOpt' tsOrig) :
    EfConcRel n₀ dead (csOpt.setTask tid tsOpt') csOrig := by
  have hLen := hRel.len_eq
  refine ⟨hRel.shared_rel, by simp [ConcState.setTask, hLen], fun i a b ha hb => ?_,
    hRel.orig_wf, hRel.orig_tree, hRel.orig_avoids⟩
  simp only [ConcState.setTask, List.getElem?_set] at ha
  by_cases hE : tid.id = i
  · subst hE; have hlt : tid.id < csOpt.tasks.length := by have := (List.getElem?_eq_some_iff.mp hOrig).1; omega
    simp only [hlt, ↓reduceIte, Option.some.injEq] at ha; subst ha
    rw [hOrig, Option.some.injEq] at hb; subst hb; exact hT'
  · simp only [hE, ↓reduceIte] at ha; exact hRel.tasks_rel i a b ha hb

/-! ### Section 3: Step Simulation Helpers (`running_plain`, `running_search`, `returnOk`, `free_check`) -/

private abbrev EfStepRes (opEnv : OpEnv) (n₀ : Nat) (csOpt' csOrig : ConcState) : Prop :=
  ∃ dead' steps' csOrig', NoFailTrace opEnv steps' csOrig csOrig' ∧ EfConcRel n₀ dead' csOpt' csOrig'

private theorem efConc_makeBuffer_origStep {opEnv : OpEnv} {n₀ : Nat} {dead : AllocId → Prop}
    {csOpt csOrig : ConcState} {tid : TaskId} {sym : Var} {base? es? : Option Expr}
    {dims : List DimExpr} {body : Stmt} {e : Env} {k2 : List KontFrame}
    {elemSize : Int} {baseVal? : Option RuntimeVal} {rawDims : List DimVal} {buf : BufferVal}
    {sh₁ sh₂ sh₃ : RuntimeState}
    (hRel : EfConcRel n₀ dead csOpt csOrig)
    (hOrig : csOrig.tasks[tid.id]? = some (.running (.makeBuffer sym base? es? dims body) e k2))
    (hPure : isPureOptExpr base? = true ∧ isPureOptExpr es? = true ∧ dims.all isPureDimExpr = true)
    (hEs : evalOptIntExpr opEnv.exprFns csOpt.isTaskDone e csOpt.shared es? 0 = .ok (elemSize, sh₁))
    (hBase : match (generalizing := false) base? with
      | none => baseVal? = none ∧ sh₂ = sh₁
      | some be => ∃ bv, evalExpr opEnv.exprFns csOpt.isTaskDone e sh₁ be = .ok (bv, sh₂) ∧ baseVal? = some bv)
    (hDs : evalDimExprs opEnv.exprFns csOpt.isTaskDone e sh₂ dims = .ok (rawDims, sh₃))
    (hMk : buildMakeBufferVal baseVal? elemSize rawDims = .ok buf) (hVal : buf.validate = true) :
    sh₁ = csOpt.shared ∧ sh₂ = csOpt.shared ∧ sh₃ = csOpt.shared ∧
    NoFailStep opEnv tid false csOrig
      (csOrig.setTask tid (.running body (e.set sym (.buf buf)) (.restoreEnv e :: k2))) := by
  have hDoneEq := efConcRel_isTaskDone hRel
  obtain ⟨rfl, hEs2⟩ := pure_eval_eq_st (fun a b => evalOptIntExpr_of_isPure (st₁ := a) (st₂ := b) hPure.2.1) hEs
  have hBase2 : (match (generalizing := false) base? with
      | none => baseVal? = none ∧ csOrig.shared = csOrig.shared
      | some be => ∃ bv, evalExpr opEnv.exprFns csOrig.isTaskDone e csOrig.shared be = .ok (bv, csOrig.shared) ∧ baseVal? = some bv) ∧ sh₂ = csOpt.shared := by
    cases base? with
    | none => exact ⟨⟨hBase.1, rfl⟩, hBase.2⟩
    | some be =>
      obtain ⟨bv, hEv, hEq⟩ := hBase
      obtain ⟨hStEq, hEv2⟩ := pure_eval_eq_st (fun a b => evalExpr_of_isPure _ _ _ _ a b be hPure.1) hEv
      exact ⟨⟨bv, hDoneEq ▸ hEv2 csOrig.shared, hEq⟩, hStEq.symm⟩
  rcases hBase2 with ⟨hBaseOrig, rfl⟩
  obtain ⟨rfl, hDs2⟩ := pure_eval_eq_st (fun a b => evalDimExprs_of_isPure (st₁ := a) (st₂ := b) hPure.2.2) hDs
  exact ⟨rfl, rfl, rfl, .step_makeBuffer_ok hOrig (hDoneEq ▸ hEs2 csOrig.shared) hBaseOrig (hDoneEq ▸ hDs2 csOrig.shared) hMk hVal⟩

section EfStepPlain

variable {opEnv : OpEnv} {n₀ : Nat} {dead : AllocId → Prop}
  {csOpt csOpt' csOrig : ConcState} {tid : TaskId} {isPar : Bool}
  {e : Env} {k1 k2 : List KontFrame}
  (hRel : EfConcRel n₀ dead csOpt csOrig) (hK : EfKontRel n₀ dead k1 k2)
  (hStep : NoFailStep opEnv tid isPar csOpt csOpt')
include hRel hK hStep

private theorem efConcStep_plain_call {opId : OpId} {ins outs : List Var} {sc : List Expr} {attrs : CallAttrs}
    (hOpt : csOpt.tasks[tid.id]? = some (.running (insertEarlyFree (.callStmt opId ins outs sc attrs)) e k1))
    (hOrig : csOrig.tasks[tid.id]? = some (.running (.callStmt opId ins outs sc attrs) e k2))
    (hWf : stmtSyncWellFormed (.callStmt opId ins outs sc attrs) = true)
    (hNC : stmtHasNoClosures (.callStmt opId ins outs sc attrs) = true) :
    EfStepRes opEnv n₀ csOpt' csOrig := by
  have hNC0 : ∀ s' e' k', csOrig.tasks[tid.id]? = some (.running s' e' k') → stmtHasNoClosures s' = true := by
    intro s' e' k' h; rw [hOrig, Option.some.injEq] at h; cases h; exact hNC
  have hDoneEq := efConcRel_isTaskDone hRel
  have hAv := (hRel.orig_avoids _ _ hOrig).1
  simp only [stmtSyncWellFormed] at hWf
  cases hStep with
  | @step_call_ok _ _ _ _ _ _ _ _ _ inBufs outBufs _ _ _ _ hAt hIn hOut hSc hOp hCb =>
    rw [hOpt] at hAt; cases hAt
    obtain ⟨rfl, hSc2⟩ := pure_eval_eq_st (fun a b => evalIntExprList_of_isPure _ _ _ _ a b sc hWf) hSc
    have hBufsNd : ∀ {vs : List Var} {bs : List BufferVal}, lookupBuffers e vs = .ok bs →
        (∀ v ∈ vs, stmtMentionsVar v (.callStmt opId ins outs sc attrs) = true) →
        ∀ b ∈ bs, ∀ id, b.backing = .alloc id → ¬ dead id := fun hLkB hMem b hb id hBk hd => by
      obtain ⟨v, hv, hLk⟩ := lookupBuffers_mem_var hLkB b hb
      have hF := hAv v (.buf b) (env_eq_some_buf_of_lookupBuf hLk) ⟨id, hd, hBk⟩
      rw [hMem v hv] at hF; cases hF
    have hInNd := hBufsNd hIn fun v hv => by simp [stmtMentionsVar, hv]
    have hOutNd := hBufsNd hOut fun v hv => by simp [stmtMentionsVar, hv]
    obtain ⟨hOrig', hCbOrig, hH'⟩ := efConcHeap_cbSpec hRel.shared_rel.heap_rel hInNd hOutNd hCb
    have hS : NoFailStep opEnv tid false csOrig
        { csOrig.setTask tid (.returnOk k2) with shared := { csOrig.shared with heap := hOrig' } } :=
      .step_call_ok hOrig hIn hOut (hDoneEq ▸ hSc2 csOrig.shared) hOp hCbOrig
    exact ⟨dead, _, _, .single hS, efConcRel_lockstep_setTask hRel hS hNC0
      ⟨hH', hRel.shared_rel.sems_eq, hRel.shared_rel.trace_eq, hRel.shared_rel.token_eq⟩ (.returnOk hK)⟩
  | _ => simp [insertEarlyFree, hOpt] at *

private theorem efConcStep_plain_copy {cid : Option CopyOpId} {src : Var} {srcX : List Expr}
    {dst : Var} {dstX : List Var} {pad? : Option Var}
    (hOpt : csOpt.tasks[tid.id]? = some (.running (insertEarlyFree (.copyStmt cid src srcX dst dstX pad?)) e k1))
    (hOrig : csOrig.tasks[tid.id]? = some (.running (.copyStmt cid src srcX dst dstX pad?) e k2))
    (hWf : stmtSyncWellFormed (.copyStmt cid src srcX dst dstX pad?) = true)
    (hNC : stmtHasNoClosures (.copyStmt cid src srcX dst dstX pad?) = true) :
    EfStepRes opEnv n₀ csOpt' csOrig := by
  have hNC0 : ∀ s' e' k', csOrig.tasks[tid.id]? = some (.running s' e' k') → stmtHasNoClosures s' = true := by
    intro s' e' k' h; rw [hOrig, Option.some.injEq] at h; cases h; exact hNC
  have hDoneEq := efConcRel_isTaskDone hRel
  have hAv := (hRel.orig_avoids _ _ hOrig).1
  simp only [stmtSyncWellFormed] at hWf
  cases hStep with
  | @step_copy _ _ _ _ _ _ _ _ _ _ srcBuf dstBuf padBuf? _ hAt hSrc hDst hPad hCopy =>
    rw [hOpt] at hAt; cases hAt
    have hSrcNd : ∀ id, srcBuf.backing = .alloc id → ¬ dead id := fun id hBk hd => by
      have hF := hAv src (.buf srcBuf) (env_eq_some_buf_of_lookupBuf hSrc) ⟨id, hd, hBk⟩; simp [stmtMentionsVar] at hF
    have hDstNd : ∀ id, dstBuf.backing = .alloc id → ¬ dead id := fun id hBk hd => by
      have hF := hAv dst (.buf dstBuf) (env_eq_some_buf_of_lookupBuf hDst) ⟨id, hd, hBk⟩; simp [stmtMentionsVar] at hF
    have hPadNd : ∀ pb, padBuf? = some pb → ∀ id, pb.backing = .alloc id → ¬ dead id := fun pb hP id hBk hd => by
      cases pad? with
      | none => rw [hPad] at hP; cases hP
      | some pv =>
        obtain ⟨pb0, hLk, hEq⟩ := hPad; rw [hEq, Option.some.injEq] at hP; subst hP
        have hF := hAv pv (.buf pb0) (env_eq_some_buf_of_lookupBuf hLk) ⟨id, hd, hBk⟩; simp [stmtMentionsVar] at hF
    obtain ⟨shOrig', hCopyOrig, hSh'⟩ := efConcShared_copy hWf hRel.shared_rel hSrcNd hDstNd hPadNd hCopy
    have hS : NoFailStep opEnv tid false csOrig { csOrig.setTask tid (.returnOk k2) with shared := shOrig' } :=
      .step_copy hOrig hSrc hDst hPad (hDoneEq ▸ hCopyOrig)
    exact ⟨dead, _, _, .single hS, efConcRel_lockstep_setTask hRel hS hNC0 hSh' (.returnOk hK)⟩
  | _ => simp [insertEarlyFree, hOpt] at *

private theorem efConcStep_plain_loop {sym : Var} {mw : Expr} {bounds : IntervalExpr}
    {stepE? : Option Expr} {body : Stmt}
    (hOpt : csOpt.tasks[tid.id]? = some (.running (insertEarlyFree (.loop sym mw bounds stepE? body)) e k1))
    (hOrig : csOrig.tasks[tid.id]? = some (.running (.loop sym mw bounds stepE? body) e k2))
    (hWf : stmtSyncWellFormed (.loop sym mw bounds stepE? body) = true)
    (hNC : stmtHasNoClosures (.loop sym mw bounds stepE? body) = true) :
    EfStepRes opEnv n₀ csOpt' csOrig := by
  have hNC0 : ∀ s' e' k', csOrig.tasks[tid.id]? = some (.running s' e' k') → stmtHasNoClosures s' = true := by
    intro s' e' k' h; rw [hOrig, Option.some.injEq] at h; cases h; exact hNC
  have hDoneEq := efConcRel_isTaskDone hRel
  simp only [stmtSyncWellFormed, stmtHasNoClosures, Bool.and_eq_true] at hWf hNC
  cases hStep with
  | step_loop_serial hAt hMw hBnd hStp hIt =>
    rw [hOpt] at hAt; cases hAt
    obtain ⟨rfl, hMw2⟩ := pure_eval_eq_st (fun a b => evalIntExpr_of_isPure (st₁ := a) (st₂ := b) hWf.1.1.1) hMw
    obtain ⟨rfl, hBnd2⟩ := pure_eval_eq_st (fun a b => evalIntervalExpr_of_isPure (st₁ := a) (st₂ := b) hWf.1.1.2) hBnd
    obtain ⟨rfl, hStp2⟩ := pure_eval_eq_st (fun a b => evalOptIntExpr_of_isPure (st₁ := a) (st₂ := b) hWf.1.2) hStp
    have hS := NoFailStep.step_loop_serial (opEnv := opEnv) hOrig
      (hDoneEq ▸ hMw2 csOrig.shared) (hDoneEq ▸ hBnd2 csOrig.shared) (hDoneEq ▸ hStp2 csOrig.shared) hIt
    exact ⟨dead, _, _, .single hS, efConcRel_lockstep_setTask hRel hS hNC0 hRel.shared_rel (.returnOk (.loopNext hWf.2 hNC hK))⟩
  | @step_loop_parallel _ _ _ _ _ _ _ _ _ _ _ _ iters _ _ _ hAt hMw hBnd hStp hIt hMwGt hItGt =>
    rw [hOpt] at hAt; cases hAt
    obtain ⟨rfl, hMw2⟩ := pure_eval_eq_st (fun a b => evalIntExpr_of_isPure (st₁ := a) (st₂ := b) hWf.1.1.1) hMw
    obtain ⟨rfl, hBnd2⟩ := pure_eval_eq_st (fun a b => evalIntervalExpr_of_isPure (st₁ := a) (st₂ := b) hWf.1.1.2) hBnd
    obtain ⟨rfl, hStp2⟩ := pure_eval_eq_st (fun a b => evalOptIntExpr_of_isPure (st₁ := a) (st₂ := b) hWf.1.2) hStp
    have hS : NoFailStep opEnv tid true csOrig (spawnParallelLoop csOrig csOrig.shared tid e k2 sym body iters) :=
      .step_loop_parallel hOrig (hDoneEq ▸ hMw2 csOrig.shared) (hDoneEq ▸ hBnd2 csOrig.shared)
        (hDoneEq ▸ hStp2 csOrig.shared) hIt hMwGt hItGt
    have hLen := hRel.len_eq
    refine ⟨dead, _, _, .single hS, ⟨hRel.shared_rel, by simp [spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask, hLen],
      fun i a b ha hb => ?_,
      noFailStep_preserves_syncWellFormed hRel.orig_wf hS,
      origTreeInv_step hRel.orig_tree hRel.orig_wf hS,
      noFailStep_preserves_avoids hRel.orig_wf hRel.orig_avoids
        (fun d hd => hRel.shared_rel.heap_rel.len_eq ▸ hRel.shared_rel.heap_rel.dead_lt d hd) hNC0 hS⟩⟩
    simp only [spawnParallelLoop, concStateRel_initWorkerTask_of_noClosures (insertEarlyFree_hasNoClosures hNC),
      concStateRel_initWorkerTask_of_noClosures hNC, ConcState.spawnTasks, ConcState.setTask, List.getElem?_set, hLen] at ha hb
    by_cases hE : tid.id = i
    · subst hE
      have hlt2 : tid.id < csOrig.tasks.length + iters.length := by have := (List.getElem?_eq_some_iff.mp hOrig).1; omega
      simp only [List.length_append, List.length_map, hLen, hlt2, ↓reduceIte, Option.some.injEq] at ha hb
      subst ha; subst hb; exact .returnOk (.joinLoop hK)
    · simp only [hE, ↓reduceIte] at ha hb
      by_cases hlt : i < csOpt.tasks.length
      · have hlt2 : i < csOrig.tasks.length := by omega
        rw [List.getElem?_append_left hlt] at ha; rw [List.getElem?_append_left hlt2] at hb
        exact hRel.tasks_rel i a b ha hb
      · rw [List.getElem?_append_right (by omega), List.getElem?_map, hLen] at ha
        rw [List.getElem?_append_right (by omega), List.getElem?_map] at hb
        cases hIv : iters[i - csOrig.tasks.length]? with
        | none => simp [hIv] at ha
        | some iv => simp only [hIv, Option.map_some, Option.some.injEq] at ha hb; subst ha; subst hb; exact .running_plain hWf.2 hNC .nil
  | _ => simp [insertEarlyFree, hOpt] at *

private theorem efConcStep_plain_allocate {sym : Var} {storage : MemoryType}
    {es : Expr} {dims : List DimExpr} {body : Stmt}
    (hOpt : csOpt.tasks[tid.id]? = some (.running (insertEarlyFree (.allocate sym storage es dims body)) e k1))
    (hOrig : csOrig.tasks[tid.id]? = some (.running (.allocate sym storage es dims body) e k2))
    (hWf : stmtSyncWellFormed (.allocate sym storage es dims body) = true)
    (hNC : stmtHasNoClosures (.allocate sym storage es dims body) = true) :
    EfStepRes opEnv n₀ csOpt' csOrig := by
  have hNC0 : ∀ s' e' k', csOrig.tasks[tid.id]? = some (.running s' e' k') → stmtHasNoClosures s' = true := by
    intro s' e' k' h; rw [hOrig, Option.some.injEq] at h; cases h; exact hNC
  have hDoneEq := efConcRel_isTaskDone hRel
  simp only [stmtSyncWellFormed, stmtHasNoClosures, Bool.and_eq_true] at hWf hNC
  cases hStep with
  | @step_allocate_ok _ _ _ _ _ _ _ _ _ elemSize rawDims id1 buf1 hAlc1 sh₁ sh₂ hAt hEs hDs hGe hAl hAlc =>
    rw [hOpt] at hAt; cases hAt
    obtain ⟨rfl, hEs2⟩ := pure_eval_eq_st (fun a b => evalIntExpr_of_isPure (st₁ := a) (st₂ := b) hWf.1.1) hEs
    obtain ⟨rfl, hDs2⟩ := pure_eval_eq_st (fun a b => evalDimExprs_of_isPure (st₁ := a) (st₂ := b) hWf.1.2) hDs
    obtain ⟨hIdEq, hBufEq, hH', hGeNew, hNdNew, hIdLen⟩ :=
      efConcHeap_alloc_sync hRel.shared_rel.heap_rel (dropTrailingBroadcasts rawDims) elemSize storage
    rw [hAlc] at hIdEq hBufEq hH' hGeNew hNdNew hIdLen; dsimp only at hIdEq hBufEq hH' hGeNew hNdNew hIdLen
    rcases hAlc2 : csOrig.shared.heap.alloc (dropTrailingBroadcasts rawDims) elemSize storage with ⟨id2, buf2, hAlcOrigH⟩
    rw [hAlc2] at hIdEq hBufEq hH'; dsimp only at hIdEq hBufEq hH'; subst id2; subst buf2
    have hS := NoFailStep.step_allocate_ok (opEnv := opEnv) hOrig
      (hDoneEq ▸ hEs2 csOrig.shared) (hDoneEq ▸ hDs2 csOrig.shared) hGe hAl hAlc2
    have hSh' : EfConcShared n₀ dead { csOpt.shared with heap := hAlc1 } { csOrig.shared with heap := hAlcOrigH } :=
      ⟨hH', hRel.shared_rel.sems_eq, hRel.shared_rel.trace_eq, hRel.shared_rel.token_eq⟩
    cases storage with
    | automatic | stack =>
      exact ⟨dead, _, _, .single hS, efConcRel_lockstep_setTask hRel hS hNC0 hSh' (.running_plain hWf.2 hNC (.freeOnExit hK))⟩
    | heap =>
      cases hRes : insertFreeAux sym [sym] false (insertEarlyFree body) with
      | mk body' stB =>
        cases stB with
        | notFound =>
          have hEqB : body' = insertEarlyFree body :=
            ((insertFreeAux_status_specs.1 (insertEarlyFree body) sym [sym] false).1 (by rw [hRes])).1 ▸ congrArg Prod.fst hRes.symm
          exact ⟨dead, _, _, .single hS, efConcRel_lockstep_setTask hRel hS hNC0 hSh'
            (by simpa [insertFreeIntoAllocate, hRes, hEqB] using EfTaskRel.running_plain hWf.2 hNC (.freeOnExit hK))⟩
        | foundNotInserted =>
          have hEqB : body' = insertEarlyFree body :=
            ((insertFreeAux_status_specs.1 (insertEarlyFree body) sym [sym] false).2 (by rw [hRes])) ▸ congrArg Prod.fst hRes.symm
          exact ⟨dead, _, _, .single hS, efConcRel_lockstep_setTask hRel hS hNC0 hSh'
            (by simpa [insertFreeIntoAllocate, hRes, hEqB] using EfTaskRel.running_plain hWf.2 hNC (.freeOnExit hK))⟩
        | inserted =>
          have hBk1 : buf1.backing = .alloc id1 := by
            unfold Heap.alloc at hAlc; simp only [Prod.mk.injEq] at hAlc; rw [← hAlc.2.1, ← hAlc.1]
          have hLk1 : (e.set sym (.buf buf1)).lookupBuf sym = some buf1 := by simp [Env.lookupBuf, Env.set, RuntimeVal.asBuf?]
          have hIn1 : EnvIdsInNames id1 (e.set sym (.buf buf1)) [sym] := by
            intro v rv hv hHas; by_cases hEq : v = sym
            · subst hEq; exact List.mem_cons_self
            · simp only [Env.set, beq_false_of_ne hEq, Bool.false_eq_true, ↓reduceIte] at hv
              have hGeLen : csOrig.shared.heap.allocs.length ≤ id1.id := by
                simp only [hIdLen, hRel.shared_rel.heap_rel.len_eq]; exact le_rfl
              exact absurd ⟨v, rv, hv, hHas⟩ (envHasId_false_of_allocLt (hRel.orig_tree.alloc_lt _ _ hOrig).1 hGeLen)
          have hRes1 : insertFreeIntoAllocate sym (insertEarlyFree body) = (insertFreeAux sym [sym] false (insertEarlyFree body)).1 := rfl
          exact ⟨dead, _, _, .single hS, efConcRel_lockstep_setTask hRel hS hNC0 hSh'
            (hRes1 ▸ EfTaskRel.running_search (kTop1 := []) (kTop2 := []) (congrArg Prod.snd hRes) hWf.2 hNC
              List.mem_cons_self hGeNew hNdNew hLk1 hBk1 hIn1 .nil hK)⟩
  | _ => simp [insertEarlyFree, hOpt] at *

end EfStepPlain

private theorem efConcStep_running_plain {opEnv : OpEnv} {n₀ : Nat} {dead : AllocId → Prop}
    {csOpt csOpt' csOrig : ConcState} {tid : TaskId} {isPar : Bool}
    {s : Stmt} {e : Env} {k1 k2 : List KontFrame}
    (hRel : EfConcRel n₀ dead csOpt csOrig)
    (hOpt : csOpt.tasks[tid.id]? = some (.running (insertEarlyFree s) e k1))
    (hOrig : csOrig.tasks[tid.id]? = some (.running s e k2))
    (hWf : stmtSyncWellFormed s = true) (hNC : stmtHasNoClosures s = true)
    (hK : EfKontRel n₀ dead k1 k2)
    (hStep : NoFailStep opEnv tid isPar csOpt csOpt') :
    EfStepRes opEnv n₀ csOpt' csOrig := by
  have hNC0 : ∀ s' e' k', csOrig.tasks[tid.id]? = some (.running s' e' k') → stmtHasNoClosures s' = true := by
    intro s' e' k' h; rw [hOrig, Option.some.injEq] at h; cases h; exact hNC
  have hDoneEq := efConcRel_isTaskDone hRel
  cases s with
  | nop =>
    cases hStep with
    | step_nop hAt =>
      rw [hOpt] at hAt; cases hAt
      have hS : NoFailStep opEnv tid false csOrig (csOrig.setTask tid (.returnOk k2)) := .step_nop hOrig
      exact ⟨dead, _, _, .single hS, efConcRel_lockstep_setTask hRel hS hNC0 hRel.shared_rel (.returnOk hK)⟩
    | _ => simp [insertEarlyFree, hOpt] at *
  | callStmt _ _ _ _ _ => exact efConcStep_plain_call hRel hK hStep hOpt hOrig hWf hNC
  | copyStmt _ _ _ _ _ _ => exact efConcStep_plain_copy hRel hK hStep hOpt hOrig hWf hNC
  | letStmt lets body isCl isCo maxS =>
    simp only [stmtSyncWellFormed, stmtHasNoClosures, Bool.and_eq_true, Bool.not_eq_true'] at hWf hNC
    cases hStep with
    | step_let hAt hLets =>
      rw [hOpt] at hAt; cases hAt
      obtain ⟨rfl, hLets2⟩ := pure_eval_eq_st (fun a b => evalLetExprBindings_of_isPure _ _ _ _ a b lets hWf.1) hLets
      have hS := NoFailStep.step_let (opEnv := opEnv) hOrig (hDoneEq ▸ hLets2 csOrig.shared)
      exact ⟨dead, _, _, .single hS, efConcRel_lockstep_setTask hRel hS hNC0 hRel.shared_rel (.running_plain hWf.2 hNC.2 (.restoreEnv hK))⟩
    | _ => simp [insertEarlyFree, hOpt] at *
  | block ss =>
    cases hStep with
    | step_block hAt =>
      rw [hOpt] at hAt; cases hAt
      have hS : NoFailStep opEnv tid false csOrig (csOrig.setTask tid (.returnOk (.seq ss e :: k2))) := .step_block hOrig
      exact ⟨dead, _, _, .single hS, efConcRel_lockstep_setTask hRel hS hNC0 hRel.shared_rel (.returnOk (.seq_plain hWf hNC hK))⟩
    | _ => simp [insertEarlyFree, hOpt] at *
  | loop _ _ _ _ _ => exact efConcStep_plain_loop hRel hK hStep hOpt hOrig hWf hNC
  | allocate _ _ _ _ _ => exact efConcStep_plain_allocate hRel hK hStep hOpt hOrig hWf hNC
  | makeBuffer sym base? es? dims body =>
    simp only [stmtSyncWellFormed, stmtHasNoClosures, Bool.and_eq_true] at hWf hNC
    cases hStep with
    | step_makeBuffer_ok hAt hEs hBase hDs hMk hVal =>
      rw [hOpt] at hAt; cases hAt
      obtain ⟨rfl, rfl, rfl, hS⟩ := efConc_makeBuffer_origStep hRel hOrig ⟨hWf.1.1.1, hWf.1.1.2, hWf.1.2⟩ hEs hBase hDs hMk hVal
      exact ⟨dead, _, _, .single hS, efConcRel_lockstep_setTask hRel hS hNC0 hRel.shared_rel (.running_plain hWf.2 hNC (.restoreEnv hK))⟩
    | _ => simp [insertEarlyFree, hOpt] at *
  | cloneBuffer sym src body =>
    cases hStep with
    | step_cloneBuffer hAt hLk =>
      rw [hOpt] at hAt; cases hAt
      have hS : NoFailStep opEnv tid false csOrig _ := .step_cloneBuffer hOrig hLk
      exact ⟨dead, _, _, .single hS, efConcRel_lockstep_setTask hRel hS hNC0 hRel.shared_rel (.running_plain hWf hNC (.restoreEnv hK))⟩
    | _ => simp [insertEarlyFree, hOpt] at *
  | cropBuffer sym src bounds body =>
    simp only [stmtSyncWellFormed, stmtHasNoClosures, Bool.and_eq_true] at hWf hNC
    cases hStep with
    | step_cropBuffer hAt hLk hEv =>
      rw [hOpt] at hAt; cases hAt
      obtain ⟨rfl, hEv2⟩ := pure_eval_eq_st (fun a b => evalOptIntervalList_of_isPure (st₁ := a) (st₂ := b) hWf.1) hEv
      have hS := NoFailStep.step_cropBuffer (opEnv := opEnv) hOrig hLk (hDoneEq ▸ hEv2 csOrig.shared)
      exact ⟨dead, _, _, .single hS, efConcRel_lockstep_setTask hRel hS hNC0 hRel.shared_rel (.running_plain hWf.2 hNC (.restoreEnv hK))⟩
    | _ => simp [insertEarlyFree, hOpt] at *
  | cropDim sym src d bounds body =>
    simp only [stmtSyncWellFormed, stmtHasNoClosures, Bool.and_eq_true] at hWf hNC
    cases hStep with
    | step_cropDim hAt hLk hEv =>
      rw [hOpt] at hAt; cases hAt
      obtain ⟨rfl, hEv2⟩ := pure_eval_eq_st (fun a b => evalIntervalExprWithDefault_of_isPure (st₁ := a) (st₂ := b) hWf.1) hEv
      have hS := NoFailStep.step_cropDim (opEnv := opEnv) hOrig hLk (hDoneEq ▸ hEv2 csOrig.shared)
      exact ⟨dead, _, _, .single hS, efConcRel_lockstep_setTask hRel hS hNC0 hRel.shared_rel (.running_plain hWf.2 hNC (.restoreEnv hK))⟩
    | _ => simp [insertEarlyFree, hOpt] at *
  | sliceBuffer sym src atC body =>
    simp only [stmtSyncWellFormed, stmtHasNoClosures, Bool.and_eq_true] at hWf hNC
    cases hStep with
    | step_sliceBuffer hAt hLk hEv =>
      rw [hOpt] at hAt; cases hAt
      obtain ⟨rfl, hEv2⟩ := pure_eval_eq_st (fun a b => evalOptIntExprList_of_isPure _ _ _ _ a b atC hWf.1) hEv
      have hS := NoFailStep.step_sliceBuffer (opEnv := opEnv) hOrig hLk (hDoneEq ▸ hEv2 csOrig.shared)
      exact ⟨dead, _, _, .single hS, efConcRel_lockstep_setTask hRel hS hNC0 hRel.shared_rel (.running_plain hWf.2 hNC (.restoreEnv hK))⟩
    | _ => simp [insertEarlyFree, hOpt] at *
  | sliceDim sym src d atC body =>
    simp only [stmtSyncWellFormed, stmtHasNoClosures, Bool.and_eq_true] at hWf hNC
    cases hStep with
    | step_sliceDim hAt hLk hEv =>
      rw [hOpt] at hAt; cases hAt
      obtain ⟨rfl, hEv2⟩ := pure_eval_eq_st (fun a b => evalIntExpr_of_isPure (st₁ := a) (st₂ := b) hWf.1) hEv
      have hS := NoFailStep.step_sliceDim (opEnv := opEnv) hOrig hLk (hDoneEq ▸ hEv2 csOrig.shared)
      exact ⟨dead, _, _, .single hS, efConcRel_lockstep_setTask hRel hS hNC0 hRel.shared_rel (.running_plain hWf.2 hNC (.restoreEnv hK))⟩
    | _ => simp [insertEarlyFree, hOpt] at *
  | transpose sym src dims body =>
    cases hStep with
    | step_transpose hAt hLk =>
      rw [hOpt] at hAt; cases hAt
      have hS : NoFailStep opEnv tid false csOrig _ := .step_transpose hOrig hLk
      exact ⟨dead, _, _, .single hS, efConcRel_lockstep_setTask hRel hS hNC0 hRel.shared_rel (.running_plain hWf hNC (.restoreEnv hK))⟩
    | _ => simp [insertEarlyFree, hOpt] at *
  | async _ _ _ => simp [stmtSyncWellFormed] at hWf
  | check cond =>
    simp only [stmtSyncWellFormed] at hWf
    cases hStep with
    | step_check_pass hAt hEv hTr =>
      rw [hOpt] at hAt; cases hAt
      obtain ⟨hHeapEq, hEvOrig⟩ := evalExpr_syncCheck_heap_irrel hWf hRel.shared_rel.sems_eq
        hRel.shared_rel.trace_eq hRel.shared_rel.token_eq hEv
      have hS := NoFailStep.step_check_pass (opEnv := opEnv) hOrig (hDoneEq ▸ hEvOrig) hTr
      exact ⟨dead, _, _, .single hS, efConcRel_lockstep_setTask hRel hS hNC0
        ⟨hHeapEq ▸ hRel.shared_rel.heap_rel, rfl, rfl, rfl⟩ (.returnOk hK)⟩
    | _ => simp [insertEarlyFree, hOpt] at *

private theorem efStep_search_wrap {opEnv : OpEnv} {n₀ : Nat} {dead : AllocId → Prop}
    {csOpt csOpt' csOrig : ConcState} {tid : TaskId} {isPar : Bool}
    {s : Stmt} {e : Env} {k1 k2 kTop1 kTop2 : List KontFrame}
    {sym : Var} {idF : AllocId} {saved : Env} {bSym : BufferVal}
    (hRel : EfConcRel n₀ dead csOpt csOrig)
    (hOpt : csOpt.tasks[tid.id]? = some (.running (.block [insertEarlyFree s, freeCheckStmt sym]) e
      (kTop1 ++ .freeOnExit idF saved :: k1)))
    (hOrig : csOrig.tasks[tid.id]? = some (.running s e (kTop2 ++ .freeOnExit idF saved :: k2)))
    (hWf : stmtSyncWellFormed s = true) (hNC : stmtHasNoClosures s = true)
    (hGe : n₀ ≤ idF.id) (hNd : ¬ dead idF)
    (hLk : e.lookupBuf sym = some bSym) (hBk : bSym.backing = .alloc idF)
    (hTop : EfAfterFreeKont idF kTop1 kTop2) (hK : EfKontRel n₀ dead k1 k2)
    (hStep : NoFailStep opEnv tid isPar csOpt csOpt') :
    EfStepRes opEnv n₀ csOpt' csOrig := by
  cases hStep with
  | step_block hAt =>
    rw [hOpt] at hAt; cases hAt
    exact ⟨dead, [], csOrig, .nil csOrig,
      efConcRel_opt_stutter hRel hOrig (.returnOk_pending_wrap hWf hNC hGe hNd hLk hBk hTop hK)⟩
  | _ => simp [hOpt] at *

private theorem insertFreeTerminal_inserted_fst {sym : Var} {names : List Var} {vis : Bool} {s : Stmt}
    (h : (insertFreeTerminal sym names vis s).2 = .inserted) :
    (insertFreeTerminal sym names vis s).1 = .block [s, freeCheckStmt sym] := by
  unfold insertFreeTerminal at h ⊢
  cases hm : stmtMentionsAny names s with
  | false => simp [hm] at h
  | true => cases vis <;> simp [hm] at h ⊢

private theorem ef_stOut_inserted {hdrUses : Bool} {stB : FreeInsertStatus}
    (h : (if hdrUses && stB == .notFound then .foundNotInserted else stB) = .inserted) :
    stB = .inserted := by
  cases hdrUses <;> cases stB <;> simp at h ⊢

private theorem not_mem_of_contains_false {x : Var} {xs : List Var}
    (hNC : xs.contains x = false) : x ∉ xs := fun hM => by
  have hT : xs.contains x = true := List.elem_eq_true_of_mem hM
  rw [hNC] at hT; cases hT

private theorem ne_of_mem_not_contains {x y : Var} {xs : List Var}
    (hM : x ∈ xs) (hNC : xs.contains y = false) : x ≠ y := fun hEq =>
  not_mem_of_contains_false hNC (hEq ▸ hM)

section EfStepSearch

variable {opEnv : OpEnv} {n₀ : Nat} {dead : AllocId → Prop}
  {csOpt csOpt' csOrig : ConcState} {tid : TaskId} {isPar : Bool}
  {s : Stmt} {e : Env} {k1 k2 kTop1 kTop2 : List KontFrame}
  {sym : Var} {names : List Var} {vis : Bool} {idF : AllocId} {saved : Env} {bSym : BufferVal}
  (hRel : EfConcRel n₀ dead csOpt csOrig)
  (hOpt : csOpt.tasks[tid.id]? = some (.running (insertFreeAux sym names vis (insertEarlyFree s)).1 e
    (kTop1 ++ .freeOnExit idF saved :: k1)))
  (hOrig : csOrig.tasks[tid.id]? = some (.running s e (kTop2 ++ .freeOnExit idF saved :: k2)))
  (hSt : (insertFreeAux sym names vis (insertEarlyFree s)).2 = .inserted)
  (hWf : stmtSyncWellFormed s = true) (hNC : stmtHasNoClosures s = true)
  (hSym : sym ∈ names) (hGe : n₀ ≤ idF.id) (hNd : ¬ dead idF)
  (hLk : e.lookupBuf sym = some bSym) (hBk : bSym.backing = .alloc idF)
  (hIn : EnvIdsInNames idF e names) (hTop : EfAfterFreeKont idF kTop1 kTop2)
  (hK : EfKontRel n₀ dead k1 k2) (hStep : NoFailStep opEnv tid isPar csOpt csOpt')
include hRel hOpt hOrig hSt hWf hNC hSym hGe hNd hLk hBk hIn hTop hK hStep

private theorem efStep_search_view (symV : Var) (hdrUses : Bool) (body : Stmt) (mk : Stmt → Stmt)
    (hWfB : stmtSyncWellFormed body = true) (hNCB : stmtHasNoClosures body = true)
    (hEqAux : insertFreeAux sym names vis (insertEarlyFree s) =
      if names.contains symV then insertFreeTerminal sym names vis (insertEarlyFree s)
      else if hdrUses && vis then (.block [insertEarlyFree s, freeCheckStmt sym], .inserted)
      else
        let names' := if hdrUses then symV :: names else names
        let (body', stB) := insertFreeAux sym names' vis (insertEarlyFree body)
        let stOut := if hdrUses && stB == .notFound then .foundNotInserted else stB
        (mk body', stOut))
    (hBodyStep :
      let names' := if hdrUses then symV :: names else names
      csOpt.tasks[tid.id]? = some (.running (mk (insertFreeAux sym names' vis (insertEarlyFree body)).1) e
        (kTop1 ++ .freeOnExit idF saved :: k1)) →
      ∃ buf',
        csOpt' = csOpt.setTask tid (.running (insertFreeAux sym names' vis (insertEarlyFree body)).1
          (e.set symV (.buf buf')) (.restoreEnv e :: kTop1 ++ .freeOnExit idF saved :: k1)) ∧
        NoFailStep opEnv tid false csOrig
          (csOrig.setTask tid (.running body (e.set symV (.buf buf')) (.restoreEnv e :: kTop2 ++ .freeOnExit idF saved :: k2))) ∧
        (hdrUses = false → ¬ ValHasAllocId idF (.buf buf'))) :
    EfStepRes opEnv n₀ csOpt' csOrig := by
  rw [hEqAux] at hOpt hSt
  cases hSh : names.contains symV with
  | true =>
    simp only [hSh, ↓reduceIte] at hOpt hSt; rw [insertFreeTerminal_inserted_fst hSt] at hOpt
    exact efStep_search_wrap hRel hOpt hOrig hWf hNC hGe hNd hLk hBk hTop hK hStep
  | false =>
    simp only [hSh, Bool.false_eq_true, ↓reduceIte] at hOpt hSt
    cases hHV : (hdrUses && vis) with
    | true =>
      simp only [hHV, ↓reduceIte] at hOpt
      exact efStep_search_wrap hRel hOpt hOrig hWf hNC hGe hNd hLk hBk hTop hK hStep
    | false =>
      simp only [hHV, Bool.false_eq_true, ↓reduceIte] at hOpt hSt
      have hStB := ef_stOut_inserted hSt
      obtain ⟨buf', hOptEq, hS, hNoId⟩ := hBodyStep hOpt
      subst hOptEq
      have hNC0 : ∀ s' e' k', csOrig.tasks[tid.id]? = some (.running s' e' k') → stmtHasNoClosures s' = true := by
        intro s' e' k' h; rw [hOrig, Option.some.injEq] at h; cases h; exact hNC
      have hLk' : (e.set symV (.buf buf')).lookupBuf sym = some bSym := by
        simpa [Env.lookupBuf, Env.set, beq_false_of_ne (ne_of_mem_not_contains hSym hSh)] using hLk
      have hSym' : sym ∈ (if hdrUses then symV :: names else names) := by
        cases hdrUses <;> [exact hSym; exact List.mem_cons_of_mem _ hSym]
      have hIn' : EnvIdsInNames idF (e.set symV (.buf buf')) (if hdrUses then symV :: names else names) := by
        cases hdrUses with
        | true => exact envIdsInNames_set_cons hIn symV (.buf buf')
        | false => exact envIdsInNames_set_noId hIn (hNoId rfl)
      exact ⟨dead, _, _, .single hS, efConcRel_lockstep_setTask hRel hS hNC0 hRel.shared_rel
        (.running_search hStB hWfB hNCB hSym' hGe hNd hLk' hBk hIn' (.restoreEnv hTop) hK)⟩

private theorem efConcStep_running_search :
    EfStepRes opEnv n₀ csOpt' csOrig := by
  have hNC0 : ∀ s' e' k', csOrig.tasks[tid.id]? = some (.running s' e' k') → stmtHasNoClosures s' = true := by
    intro s' e' k' h; rw [hOrig, Option.some.injEq] at h; cases h; exact hNC
  have hDoneEq := efConcRel_isTaskDone hRel
  have hTerm : insertFreeAux sym names vis (insertEarlyFree s) = insertFreeTerminal sym names vis (insertEarlyFree s) →
      EfStepRes opEnv n₀ csOpt' csOrig := fun hEqT => by
    rw [hEqT] at hOpt hSt; rw [insertFreeTerminal_inserted_fst hSt] at hOpt
    exact efStep_search_wrap hRel hOpt hOrig hWf hNC hGe hNd hLk hBk hTop hK hStep
  cases s with
  | nop | callStmt _ _ _ _ _ | copyStmt _ _ _ _ _ _ | letStmt _ _ _ _ _
  | loop _ _ _ _ _ | allocate _ _ _ _ _ | check _ => exact hTerm rfl
  | async _ _ _ => simp [stmtSyncWellFormed] at hWf
  | block ss =>
    simp only [insertEarlyFree, insertFreeAux] at hOpt hSt
    cases hStep with
    | step_block hAt =>
      rw [hOpt] at hAt; cases hAt
      have hS : NoFailStep opEnv tid false csOrig _ := .step_block hOrig
      exact ⟨dead, _, _, .single hS, efConcRel_lockstep_setTask hRel hS hNC0 hRel.shared_rel
        (.returnOk (.seq_search hK hTop hSt hWf hNC hSym hGe hNd hLk hBk hIn))⟩
    | _ => simp [hOpt] at *
  | makeBuffer symV base? es? dims body =>
    have hWf' : (isPureOptExpr base? = true ∧ isPureOptExpr es? = true ∧ dims.all isPureDimExpr = true) ∧ stmtSyncWellFormed body = true := by
      simp only [stmtSyncWellFormed, Bool.and_eq_true] at hWf; exact ⟨⟨hWf.1.1.1, hWf.1.1.2, hWf.1.2⟩, hWf.2⟩
    refine efStep_search_view hRel hOpt hOrig hSt hWf hNC hSym hGe hNd hLk hBk hIn hTop hK hStep
      symV _ body (.makeBuffer symV base? es? dims) hWf'.2 hNC rfl fun hOpt' => ?_
    cases hStep with
    | @step_makeBuffer_ok _ _ _ _ _ _ _ _ _ _ baseVal? _ buf _ _ _ hAt hEs hBase hDs hMk hVal =>
      rw [hOpt'] at hAt; cases hAt
      obtain ⟨rfl, rfl, rfl, hS⟩ := efConc_makeBuffer_origStep hRel hOrig hWf'.1 hEs hBase hDs hMk hVal
      refine ⟨buf, rfl, hS, fun hHU hHas => ?_⟩
      have hBaseNo : optExprMentionsAny names base? = false := by simp only [Bool.or_eq_false_iff] at hHU; exact hHU.1.1
      obtain ⟨bv, hBv, hId⟩ := buildMakeBufferVal_alloc_ef hMk hHas
      cases base? with
      | none => rw [hBase.1] at hBv; cases hBv
      | some be =>
        obtain ⟨bv0, hEv, hEq⟩ := hBase; rw [hEq, Option.some.injEq] at hBv; subst hBv
        exact evalExpr_noAllocId opEnv.exprFns csOpt.isTaskDone idF be e csOpt.shared csOpt.shared bv0 hWf'.1.1
          (fun u rvu hu hM hU => by have hF := optExprMentionsAny_false_iff.mp hBaseNo u (hIn u rvu hu hU); simp [hM] at hF) hEv hId
    | _ => simp [hOpt'] at *
  | cloneBuffer symV src body =>
    refine efStep_search_view hRel hOpt hOrig hSt hWf hNC hSym hGe hNd hLk hBk hIn hTop hK hStep
      symV _ body (.cloneBuffer symV src) hWf hNC rfl fun hOpt' => ?_
    cases hStep with
    | @step_cloneBuffer _ _ _ _ _ _ _ srcBuf hAt hLkS =>
      rw [hOpt'] at hAt; cases hAt
      exact ⟨srcBuf.clone, rfl, .step_cloneBuffer hOrig hLkS, fun hNCs hHas =>
        not_mem_of_contains_false hNCs (hIn src _ (env_eq_some_buf_of_lookupBuf hLkS) hHas)⟩
    | _ => simp [hOpt'] at *
  | cropBuffer symV src bounds body =>
    have hWf' := Bool.and_eq_true _ _ |>.mp hWf
    refine efStep_search_view hRel hOpt hOrig hSt hWf hNC hSym hGe hNd hLk hBk hIn hTop hK hStep
      symV _ body (.cropBuffer symV src bounds) hWf'.2 hNC rfl fun hOpt' => ?_
    cases hStep with
    | @step_cropBuffer _ _ _ _ _ _ _ _ srcBuf evalBounds _ hAt hLkS hEv =>
      rw [hOpt'] at hAt; cases hAt
      obtain ⟨rfl, hEv2⟩ := pure_eval_eq_st (fun a b => evalOptIntervalList_of_isPure (st₁ := a) (st₂ := b) hWf'.1) hEv
      exact ⟨_, rfl, .step_cropBuffer hOrig hLkS (hDoneEq ▸ hEv2 csOrig.shared), fun hHU hHas =>
        not_mem_of_contains_false (Bool.or_eq_false_iff.mp hHU).1 (hIn src _ (env_eq_some_buf_of_lookupBuf hLkS) (cropBuffer_backing_alloc_ef hHas))⟩
    | _ => simp [hOpt'] at *
  | cropDim symV src d bounds body =>
    have hWf' := Bool.and_eq_true _ _ |>.mp hWf
    refine efStep_search_view hRel hOpt hOrig hSt hWf hNC hSym hGe hNd hLk hBk hIn hTop hK hStep
      symV _ body (.cropDim symV src d bounds) hWf'.2 hNC rfl fun hOpt' => ?_
    cases hStep with
    | @step_cropDim _ _ _ _ _ _ _ _ _ srcBuf iv _ hAt hLkS hEv =>
      rw [hOpt'] at hAt; cases hAt
      obtain ⟨rfl, hEv2⟩ := pure_eval_eq_st (fun a b => evalIntervalExprWithDefault_of_isPure (st₁ := a) (st₂ := b) hWf'.1) hEv
      exact ⟨_, rfl, .step_cropDim hOrig hLkS (hDoneEq ▸ hEv2 csOrig.shared), fun hHU hHas =>
        not_mem_of_contains_false (Bool.or_eq_false_iff.mp hHU).1 (hIn src _ (env_eq_some_buf_of_lookupBuf hLkS) (cropDim_backing_alloc_ef hHas))⟩
    | _ => simp [hOpt'] at *
  | sliceBuffer symV src atC body =>
    have hWf' := Bool.and_eq_true _ _ |>.mp hWf
    refine efStep_search_view hRel hOpt hOrig hSt hWf hNC hSym hGe hNd hLk hBk hIn hTop hK hStep
      symV _ body (.sliceBuffer symV src atC) hWf'.2 hNC rfl fun hOpt' => ?_
    cases hStep with
    | @step_sliceBuffer _ _ _ _ _ _ _ _ srcBuf vals _ hAt hLkS hEv =>
      rw [hOpt'] at hAt; cases hAt
      obtain ⟨rfl, hEv2⟩ := pure_eval_eq_st (fun a b => evalOptIntExprList_of_isPure _ _ _ _ a b atC hWf'.1) hEv
      exact ⟨_, rfl, .step_sliceBuffer hOrig hLkS (hDoneEq ▸ hEv2 csOrig.shared), fun hHU hHas =>
        not_mem_of_contains_false (Bool.or_eq_false_iff.mp hHU).1 (hIn src _ (env_eq_some_buf_of_lookupBuf hLkS) (sliceBuffer_backing_alloc_ef hHas))⟩
    | _ => simp [hOpt'] at *
  | sliceDim symV src d atC body =>
    have hWf' := Bool.and_eq_true _ _ |>.mp hWf
    refine efStep_search_view hRel hOpt hOrig hSt hWf hNC hSym hGe hNd hLk hBk hIn hTop hK hStep
      symV _ body (.sliceDim symV src d atC) hWf'.2 hNC rfl fun hOpt' => ?_
    cases hStep with
    | @step_sliceDim _ _ _ _ _ _ _ _ _ srcBuf atVal _ hAt hLkS hEv =>
      rw [hOpt'] at hAt; cases hAt
      obtain ⟨rfl, hEv2⟩ := pure_eval_eq_st (fun a b => evalIntExpr_of_isPure (st₁ := a) (st₂ := b) hWf'.1) hEv
      exact ⟨_, rfl, .step_sliceDim hOrig hLkS (hDoneEq ▸ hEv2 csOrig.shared), fun hHU hHas =>
        not_mem_of_contains_false (Bool.or_eq_false_iff.mp hHU).1 (hIn src _ (env_eq_some_buf_of_lookupBuf hLkS) (sliceDim_backing_alloc_ef hHas))⟩
    | _ => simp [hOpt'] at *
  | transpose symV src dims body =>
    refine efStep_search_view hRel hOpt hOrig hSt hWf hNC hSym hGe hNd hLk hBk hIn hTop hK hStep
      symV _ body (.transpose symV src dims) hWf hNC rfl fun hOpt' => ?_
    cases hStep with
    | @step_transpose _ _ _ _ _ _ _ _ srcBuf hAt hLkS =>
      rw [hOpt'] at hAt; cases hAt
      exact ⟨srcBuf.transpose dims, rfl, .step_transpose hOrig hLkS, fun hNCs hHas =>
        not_mem_of_contains_false hNCs (hIn src _ (env_eq_some_buf_of_lookupBuf hLkS) hHas)⟩
    | _ => simp [hOpt'] at *

end EfStepSearch

private theorem efConcStep_returnOk {opEnv : OpEnv} {n₀ : Nat} {dead : AllocId → Prop}
    {csOpt csOpt' csOrig : ConcState} {tid : TaskId} {isPar : Bool} {k1 k2 : List KontFrame}
    (hRel : EfConcRel n₀ dead csOpt csOrig)
    (hOpt : csOpt.tasks[tid.id]? = some (.returnOk k1))
    (hOrig : csOrig.tasks[tid.id]? = some (.returnOk k2))
    (hK : EfKontRel n₀ dead k1 k2)
    (hStep : NoFailStep opEnv tid isPar csOpt csOpt') :
    ∃ dead' steps' csOrig', NoFailTrace opEnv steps' csOrig csOrig' ∧ EfConcRel n₀ dead' csOpt' csOrig' := by
  have hNC0 : ∀ s' e' k', csOrig.tasks[tid.id]? = some (.running s' e' k') → stmtHasNoClosures s' = true := by
    intro _ _ _ h; rw [hOrig] at h; cases h
  cases hK with
  | nil =>
    cases hStep with
    | ret_done hAt =>
      rw [hOpt] at hAt; cases hAt
      have hS : NoFailStep opEnv tid false csOrig (csOrig.setTask tid (.done 0)) := .ret_done hOrig
      exact ⟨dead, _, _, .single hS, efConcRel_lockstep_setTask hRel hS hNC0 hRel.shared_rel (.done 0)⟩
    | _ => simp [hOpt] at *
  | @seq_plain k1' k2' rest e hWf hNC hKr =>
    cases rest with
    | nil =>
      cases hStep with
      | ret_seq_nil hAt =>
        rw [hOpt] at hAt; cases hAt
        have hS : NoFailStep opEnv tid false csOrig (csOrig.setTask tid (.returnOk k2')) := .ret_seq_nil hOrig
        exact ⟨dead, _, _, .single hS, efConcRel_lockstep_setTask hRel hS hNC0 hRel.shared_rel (.returnOk hKr)⟩
      | _ => simp [insertEarlyFreeList, hOpt] at *
    | cons s tail =>
      simp only [stmtListSyncWellFormed, stmtListHasNoClosures, Bool.and_eq_true] at hWf hNC
      cases hStep with
      | ret_seq_cons hAt =>
        rw [hOpt] at hAt; cases hAt
        have hS : NoFailStep opEnv tid false csOrig _ := .ret_seq_cons hOrig
        exact ⟨dead, _, _, .single hS, efConcRel_lockstep_setTask hRel hS hNC0 hRel.shared_rel
          (.running_plain hWf.1 hNC.1 (.seq_plain hWf.2 hNC.2 hKr))⟩
      | _ => simp [insertEarlyFreeList, hOpt] at *
  | restoreEnv hKr =>
    cases hStep with
    | ret_restoreEnv hAt =>
      rw [hOpt] at hAt; cases hAt
      have hS : NoFailStep opEnv tid false csOrig _ := .ret_restoreEnv hOrig
      exact ⟨dead, _, _, .single hS, efConcRel_lockstep_setTask hRel hS hNC0 hRel.shared_rel (.returnOk hKr)⟩
    | _ => simp [hOpt] at *
  | @freeOnExit k1' k2' id saved hKr =>
    cases hStep with
    | ret_freeOnExit hAt =>
      rw [hOpt] at hAt; cases hAt
      have hS : NoFailStep opEnv tid false csOrig ((csOrig.setTask tid (.returnOk k2')).freeOnShared id) :=
        .ret_freeOnExit hOrig
      let dead' : AllocId → Prop := fun x => dead x ∧ x ≠ id
      have hSh' : EfConcShared n₀ dead' ((csOpt.setTask tid (.returnOk k1')).freeOnShared id).shared
          ((csOrig.setTask tid (.returnOk k2')).freeOnShared id).shared :=
        ⟨efConcHeap_freeIfAlive_sync hRel.shared_rel.heap_rel,
          hRel.shared_rel.sems_eq, hRel.shared_rel.trace_eq, hRel.shared_rel.token_eq⟩
      have hLen := hRel.len_eq
      refine ⟨dead', _, _, .single hS, ⟨hSh', by simp [ConcState.freeOnShared, ConcState.setTask, hLen],
        fun i a b ha hb => ?_,
        noFailStep_preserves_syncWellFormed hRel.orig_wf hS,
        origTreeInv_step hRel.orig_tree hRel.orig_wf hS,
        fun i ts hi => taskAvoidsDead_mono (fun _ h => h.1)
          (noFailStep_preserves_avoids hRel.orig_wf hRel.orig_avoids
            (fun d hd => hRel.shared_rel.heap_rel.len_eq ▸ hRel.shared_rel.heap_rel.dead_lt d hd) hNC0 hS i ts hi)⟩⟩
      simp only [ConcState.freeOnShared, ConcState.setTask, List.getElem?_set] at ha hb
      by_cases hE : tid.id = i
      · subst hE
        have hlt1 : tid.id < csOpt.tasks.length := (List.getElem?_eq_some_iff.mp hOpt).1
        have hlt2 : tid.id < csOrig.tasks.length := by omega
        simp only [hlt1, hlt2, ↓reduceIte, Option.some.injEq] at ha hb; subst ha; subst hb
        exact .returnOk (efKontRel_dead_change (fun _ _ h => h.1) hKr)
      · simp only [hE, ↓reduceIte] at ha hb
        exact efTaskRel_dead_change (fun _ _ h => h.1) (hRel.tasks_rel i a b ha hb)
    | _ => simp [hOpt] at *
  | @loopNext k1' k2' sym iters body saved hWf hNC hKr =>
    cases iters with
    | nil =>
      cases hStep with
      | ret_loopNext_nil hAt =>
        rw [hOpt] at hAt; cases hAt
        have hS : NoFailStep opEnv tid false csOrig _ := .ret_loopNext_nil hOrig
        exact ⟨dead, _, _, .single hS, efConcRel_lockstep_setTask hRel hS hNC0 hRel.shared_rel (.returnOk hKr)⟩
      | _ => simp [hOpt] at *
    | cons iv rest =>
      cases hStep with
      | ret_loopNext_cons hAt =>
        rw [hOpt] at hAt; cases hAt
        have hS : NoFailStep opEnv tid false csOrig _ := .ret_loopNext_cons hOrig
        exact ⟨dead, _, _, .single hS, efConcRel_lockstep_setTask hRel hS hNC0 hRel.shared_rel
          (.running_plain hWf hNC (.loopNext hWf hNC hKr))⟩
      | _ => simp [hOpt] at *
  | joinLoop hKr =>
    cases hStep with
    | ret_joinLoop hAt hAll hZero =>
      rw [hOpt] at hAt; cases hAt
      have hS : NoFailStep opEnv tid false csOrig _ :=
        .ret_joinLoop hOrig (efConcRel_allDone hRel _ ▸ hAll) (efConcRel_firstFailureCode hRel _ ▸ hZero)
      exact ⟨dead, _, _, .single hS, efConcRel_lockstep_setTask hRel hS hNC0 hRel.shared_rel (.returnOk hKr)⟩
    | _ => simp [hOpt] at *
  | @seq_search k1' k2' kTop1 kTop2 rest sym names vis e idF saved bSym hKr hTop hSt hWf hNC hSym hGe hNd hLk hBk hIn =>
    cases rest with
    | nil => simp [insertEarlyFreeList, insertFreeList] at hSt
    | cons s tail =>
      simp only [stmtListSyncWellFormed, stmtListHasNoClosures, Bool.and_eq_true] at hWf hNC
      simp only [insertEarlyFreeList, insertFreeList] at hOpt hSt
      cases hTail : insertFreeList sym names vis (insertEarlyFreeList tail) with
      | mk tail' stT =>
        rw [hTail] at hOpt hSt
        cases stT with
        | foundNotInserted => simp at hSt
        | inserted =>
          simp only at hOpt hSt
          cases hStep with
          | ret_seq_cons hAt =>
            rw [hOpt] at hAt; cases hAt
            have hS : NoFailStep opEnv tid false csOrig _ := .ret_seq_cons hOrig
            have hTail1 : (insertFreeList sym names vis (insertEarlyFreeList tail)).1 = tail' :=
              congrArg Prod.fst hTail
            have hTail2 : (insertFreeList sym names vis (insertEarlyFreeList tail)).2 = .inserted :=
              congrArg Prod.snd hTail
            exact ⟨dead, _, _, .single hS, efConcRel_lockstep_setTask hRel hS hNC0 hRel.shared_rel
              (.running_plain hWf.1 hNC.1 (hTail1 ▸
                EfKontRel.seq_search hKr hTop hTail2 hWf.2 hNC.2 hSym hGe hNd hLk hBk hIn))⟩
          | _ => simp [hOpt] at *
        | notFound =>
          simp only at hOpt hSt
          obtain ⟨hTailEq, hTailNoM⟩ :=
            (insertFreeAux_status_specs.2 (insertEarlyFreeList tail) sym names vis).1 (by rw [hTail])
          have hTailEq' : tail' = insertEarlyFreeList tail := by rw [← hTailEq, hTail]
          have hAvTail : EnvAvoidsDeadList (fun x => x = idF) e tail := by
            intro v rv hv ⟨d, hd, hHas⟩; dsimp only at hd; subst hd
            exact insertEarlyFreeList_mentionsVar_false (stmtListMentionsAny_false_iff.mp hTailNoM v (hIn v rv hv hHas))
          cases hStep with
          | ret_seq_cons hAt =>
            rw [hOpt] at hAt; cases hAt
            have hS : NoFailStep opEnv tid false csOrig _ := .ret_seq_cons hOrig
            exact ⟨dead, _, _, .single hS, efConcRel_lockstep_setTask hRel hS hNC0 hRel.shared_rel
              (by
                simpa [hTailEq'] using
                  (EfTaskRel.running_search hSt hWf.1 hNC.1 hSym hGe hNd hLk hBk hIn
                    (.seq_after hTop hAvTail hWf.2 hNC.2) hKr))⟩
          | _ => simp [hOpt] at *
  | @pending_free k1' k2' kTop1 kTop2 sym e idF saved bSym hKr hTop hGe hNd hLk hBk =>
    cases hStep with
    | ret_seq_cons hAt =>
      rw [hOpt] at hAt; cases hAt
      exact ⟨dead, [], csOrig, .nil csOrig,
        efConcRel_opt_stutter hRel hOrig (.running_free_check hGe hNd hLk hBk hTop hKr)⟩
    | _ => simp [hOpt] at *
  | pending_free_nil hKr =>
    cases hStep with
    | ret_seq_nil hAt =>
      rw [hOpt] at hAt; cases hAt
      exact ⟨dead, [], csOrig, .nil csOrig, efConcRel_opt_stutter hRel hOrig (.returnOk hKr)⟩
    | _ => simp [hOpt] at *

private theorem efConcStep_free_check {opEnv : OpEnv} {n₀ : Nat} {dead : AllocId → Prop}
    {csOpt csOpt' csOrig : ConcState} {tid : TaskId} {isPar : Bool}
    {e : Env} {k1 k2 kTop1 kTop2 : List KontFrame}
    {sym : Var} {idF : AllocId} {saved : Env} {bSym : BufferVal}
    (hRel : EfConcRel n₀ dead csOpt csOrig)
    (hOpt : csOpt.tasks[tid.id]? = some (.running (freeCheckStmt sym) e
      (.seq [] e :: kTop1 ++ .freeOnExit idF saved :: k1)))
    (hOrig : csOrig.tasks[tid.id]? = some (.returnOk (kTop2 ++ .freeOnExit idF saved :: k2)))
    (hGe : n₀ ≤ idF.id) (_hNd : ¬ dead idF)
    (hLk : e.lookupBuf sym = some bSym) (hBk : bSym.backing = .alloc idF)
    (hTop : EfAfterFreeKont idF kTop1 kTop2) (hK : EfKontRel n₀ dead k1 k2)
    (hStep : NoFailStep opEnv tid isPar csOpt csOpt') :
    ∃ dead' steps' csOrig', NoFailTrace opEnv steps' csOrig csOrig' ∧ EfConcRel n₀ dead' csOpt' csOrig' := by
  cases hStep with
  | @step_check_pass _ _ _ _ _ v sh₁ hAt hEv _ =>
    rw [hOpt] at hAt; cases hAt
    simp only [evalExpr, hLk, hBk] at hEv
    cases hFree : csOpt.shared.heap.free idF with
    | none => rw [hFree] at hEv; cases hEv
    | some hOpt' =>
      rw [hFree] at hEv; simp only [Except.ok.injEq, Prod.mk.injEq] at hEv
      rcases hEv with ⟨rfl, rfl⟩
      let dead' : AllocId → Prop := fun x => dead x ∨ x = idF
      have hSh' : EfConcShared n₀ dead' { csOpt.shared with heap := hOpt' } csOrig.shared :=
        ⟨efConcHeap_earlyFree hRel.shared_rel.heap_rel hGe hFree,
          hRel.shared_rel.sems_eq, hRel.shared_rel.trace_eq, hRel.shared_rel.token_eq⟩
      have hFB := kontFreeBoundLt_append_right (hRel.orig_tree.free_bound tid.id _ hOrig)
      have hNotInK2 : idF ∉ KontFreeIds k2 := fun hm =>
        Nat.lt_irrefl _ (kontFreeIds_lt_of_allocLt hFB.2.1 idF hm)
      have hLen := hRel.len_eq
      refine ⟨dead', [], csOrig, .nil csOrig, ⟨hSh', by simp [ConcState.setTask, hLen], ?_,
        hRel.orig_wf, hRel.orig_tree, ?_⟩⟩
      · intro i a b ha hb
        simp only [ConcState.setTask, List.getElem?_set] at ha
        by_cases hE : tid.id = i
        · subst hE
          have hlt1 : tid.id < csOpt.tasks.length := (List.getElem?_eq_some_iff.mp hOpt).1
          simp only [hlt1, ↓reduceIte, Option.some.injEq] at ha; subst ha
          rw [hOrig, Option.some.injEq] at hb; subst hb
          have hK' : EfKontRel n₀ dead' k1 k2 :=
            efKontRel_dead_change (fun x hx hd => hd.resolve_right (fun hEq => hNotInK2 (hEq ▸ hx))) hK
          exact .returnOk (.pending_free_nil (efAfterFreeKont_to_kontRel hTop (.freeOnExit hK')))
        · simp only [hE, ↓reduceIte] at ha
          have hNotInB : idF ∉ TaskFreeIds b := fun hm =>
            hE (hRel.orig_tree.free_disjoint i tid.id b _ idF hb hOrig hm kontFreeIds_mem_of_append).symm
          exact efTaskRel_dead_change (fun x hx hd => hd.resolve_right (fun hEq => hNotInB (hEq ▸ hx)))
            (hRel.tasks_rel i a b ha hb)
      · intro j tsJ hAtJ
        refine taskAvoidsDead_or (hRel.orig_avoids j tsJ hAtJ) ?_
        by_cases hE : j = tid.id
        · subst hE; rw [hOrig, Option.some.injEq] at hAtJ; subst hAtJ
          intro f hf
          rcases List.mem_append.mp hf with hInTop | hInBot
          · exact efAfterFreeKont_avoidsId hTop f hInTop
          · rcases List.mem_cons.mp hInBot with rfl | hInK2
            · trivial
            · exact frameAvoidsDead_of_not_hasId (frameHasId_false_of_allocLt (hFB.2.1 f hInK2) le_rfl)
        · exact taskAvoidsDead_of_not_hasId
            (allocChildChain_no_other_task_has_id hRel.orig_tree hOrig rfl (efAfterFreeKont_noJoin hTop) j tsJ hE hAtJ)
  | _ => simp [freeCheckStmt, hOpt] at *

/-! ### Section 4: Single-Step Dispatch & Top-Level `insertEarlyFree_noFail_sound` -/

private theorem efConcStep_sim {opEnv : OpEnv} {n₀ : Nat} {dead : AllocId → Prop}
    {csOpt csOpt' csOrig : ConcState} {tid : TaskId} {isPar : Bool}
    (hRel : EfConcRel n₀ dead csOpt csOrig)
    (hStep : NoFailStep opEnv tid isPar csOpt csOpt') :
    ∃ dead' steps' csOrig', NoFailTrace opEnv steps' csOrig csOrig' ∧ EfConcRel n₀ dead' csOpt' csOrig' := by
  have hEx : ∃ tsOpt, csOpt.tasks[tid.id]? = some tsOpt := by
    cases hStep <;> exact ⟨_, by assumption⟩
  obtain ⟨tsOpt, hOpt⟩ := hEx
  obtain ⟨tsOrig, hOrig, hTRel⟩ := efConcRel_get_orig hRel hOpt
  cases hTRel with
  | done _ => cases hStep <;> simp [hOpt] at *
  | returnOk hK => exact efConcStep_returnOk hRel hOpt hOrig hK hStep
  | running_plain hWf hNC hK => exact efConcStep_running_plain hRel hOpt hOrig hWf hNC hK hStep
  | running_search hSt hWf hNC hSym hGe hNd hLk hBk hIn hTop hK =>
    exact efConcStep_running_search hRel hOpt hOrig hSt hWf hNC hSym hGe hNd hLk hBk hIn hTop hK hStep
  | returnOk_pending_wrap hWf hNC hGe hNd hLk hBk hTop hK =>
    cases hStep with
    | ret_seq_cons hAt =>
      rw [hOpt] at hAt; cases hAt
      exact ⟨dead, [], csOrig, .nil csOrig,
        efConcRel_opt_stutter hRel hOrig (.running_plain hWf hNC (.pending_free hK hTop hGe hNd hLk hBk))⟩
    | _ => simp [hOpt] at *
  | running_free_check hGe hNd hLk hBk hTop hK =>
    exact efConcStep_free_check hRel hOpt hOrig hGe hNd hLk hBk hTop hK hStep

/-- Main concurrent soundness theorem for `insertEarlyFree`: any successful `NoFailTrace` of
    `insertEarlyFree s` simulates back to a `NoFailTrace` of `s` with identical heap contents
    on all initial allocations `< sh.heap.allocs.length`. -/
theorem insertEarlyFree_noFail_sound {opEnv : OpEnv} {s : Stmt} {env : Env} {sh : RuntimeState}
    {steps : List (TaskId × Bool)} {csF : ConcState}
    (hWf : stmtSyncWellFormed s = true) (hNC : stmtHasNoClosures s = true)
    (hELt : EnvAllocLt sh.heap.allocs.length env)
    (hTr : NoFailTrace opEnv steps { shared := sh, tasks := [.running (insertEarlyFree s) env []] } csF)
    (hDone : csF.tasks[0]? = some (.done 0)) :
    ∃ steps' csF',
      NoFailTrace opEnv steps' { shared := sh, tasks := [.running s env []] } csF' ∧
      csF'.tasks[0]? = some (.done 0) ∧
      ((∀ t ∈ csF.tasks, t = .done 0) → ∀ t ∈ csF'.tasks, t = .done 0) ∧
      ∀ id : AllocId, id.id < sh.heap.allocs.length →
        csF'.shared.heap.get? id = csF.shared.heap.get? id := by
  have hInit : EfConcRel sh.heap.allocs.length (fun _ => False)
      { shared := sh, tasks := [.running (insertEarlyFree s) env []] }
      { shared := sh, tasks := [.running s env []] } := by
    refine ⟨⟨efConcHeap_init sh.heap, rfl, rfl, rfl⟩, rfl, fun i a b ha hb => ?_,
      fun i ts hi => ?_, origTreeInv_init hELt, fun i ts hi => ?_⟩
    · cases i with
      | zero => simp at ha hb; subst ha; subst hb; exact .running_plain hWf hNC .nil
      | succ _ => simp at ha
    · cases i with
      | zero => simp at hi; subst hi; simp [TaskStatus.syncWellFormed, hWf]
      | succ _ => simp at hi
    · cases i with
      | zero => simp at hi; subst hi; exact ⟨fun _ _ _ ⟨_, hF, _⟩ => hF.elim, fun _ hm => by cases hm⟩
      | succ _ => simp at hi
  have hLift : ∀ {stps c1 c2}, NoFailTrace opEnv stps c1 c2 →
      ∀ {dead c1Orig}, EfConcRel sh.heap.allocs.length dead c1 c1Orig →
      ∃ dead' stps' c2Orig, NoFailTrace opEnv stps' c1Orig c2Orig ∧
        EfConcRel sh.heap.allocs.length dead' c2 c2Orig := by
    intro stps c1 c2 hT; induction hT with
    | nil _ => intro dead c1Orig hR; exact ⟨dead, [], c1Orig, .nil c1Orig, hR⟩
    | cons hStep _ ih =>
      intro dead c1Orig hR
      obtain ⟨dead1, s1, cMidOrig, hTr1, hR1⟩ := efConcStep_sim hR hStep
      obtain ⟨dead2, s2, c2Orig, hTr2, hR2⟩ := ih hR1
      exact ⟨dead2, s1 ++ s2, c2Orig, hTr1.append hTr2, hR2⟩
  obtain ⟨deadF, steps', csF', hTr', hRelF⟩ := hLift hTr hInit
  obtain ⟨ts0, hAt0, hT0⟩ := efConcRel_get_orig hRelF (tid := ⟨0⟩) hDone
  have hDone' : csF'.tasks[0]? = some (.done 0) := by cases hT0; exact hAt0
  have hAllDone : (∀ t ∈ csF.tasks, t = .done 0) → ∀ t ∈ csF'.tasks, t = .done 0 := by
    intro hAll t ht
    obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem ht
    have hi1 : i < csF.tasks.length := hRelF.len_eq ▸ hi
    have h1 : csF.tasks[i]? = some (.done 0) := by rw [List.getElem?_eq_getElem hi1, hAll _ (List.getElem_mem hi1)]
    have hR := hRelF.tasks_rel i _ _ h1 (List.getElem?_eq_getElem hi)
    generalize csF'.tasks[i]'hi = t2 at hR ⊢
    cases hR; rfl
  exact ⟨steps', csF', hTr', hDone', hAllDone, fun id hlt => (hRelF.shared_rel.heap_rel.init_eq id hlt).symm⟩

end Slinky.Builder
