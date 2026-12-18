/-
Adjacent-step commutation (`swap_adjacent_steps`) across all 6 orthogonal `StepKind` classes
using `IdPerm.refl`, `IdPerm.swap`, and `IdPerm.taskBlockSwap`.
-/

module

public import Slinky.Builder.Concurrency.StepInv

@[expose] public section

namespace Slinky.Builder

/-! ### `IdPerm.refl` Identity Lemmas -/

theorem renameBacking_refl (bk : BufBacking) : renameBacking (IdPerm.refl _) bk = bk := by
  cases bk <;> rfl

theorem renameBufPtr_refl (p : BufPtr) : renameBufPtr (IdPerm.refl _) p = p := by
  rcases p with ⟨bk, c⟩; simp [renameBufPtr, renameBacking_refl]

theorem renameBuf_refl (b : BufferVal) : renameBuf (IdPerm.refl _) b = b := by
  rcases b with ⟨bk, es, ds, cm⟩; simp [renameBuf, renameBacking_refl]

theorem renameVal_refl (v : RuntimeVal) : renameVal (IdPerm.refl _) v = v := by
  cases v with
  | int _ | task _ => rfl
  | ptr op => cases op <;> simp [renameVal, renameBufPtr_refl]
  | buf b => simp [renameVal, renameBuf_refl]

@[simp] theorem renameEnv_refl (e : Env) : renameEnv (IdPerm.refl _) e = e := by
  funext v; unfold renameEnv; cases e v <;> simp [renameVal_refl]

theorem renameHeap_refl (h : Heap) : renameHeap (IdPerm.refl _) h = h := by
  rcases h with ⟨allocs⟩
  refine heap_ext_of_get? (by simp [renameHeap]) (fun id a1 a2 hg1 hg2 => ?_)
  have hLt : id.id < allocs.length := by
    simp only [renameHeap, Heap.get?, List.getElem?_map] at hg1
    cases hr : (List.range allocs.length)[id.id]? with
    | none => rw [hr] at hg1; cases hg1
    | some _ => exact (List.getElem?_eq_some_iff.mp hr).1 |> fun h => by simpa using h
  simp only [renameHeap, Heap.get?, List.getElem?_map, List.getElem?_range hLt,
    Option.map_some, Option.some.injEq] at hg1
  change allocs[id.id]? = some a2 at hg2
  dsimp only [IdPerm.refl, _root_.id] at hg1; rw [hg2] at hg1; exact hg1.symm

theorem renameSems_refl (s : Semaphores) : renameSems (IdPerm.refl _) s = s := by
  funext p; unfold renameSems
  have hSymm : (IdPerm.refl AllocId).symm = IdPerm.refl AllocId := rfl
  rw [hSymm, renameBufPtr_refl]

@[simp] theorem renameState_refl (st : RuntimeState) : renameState (IdPerm.refl _) st = st := by
  rcases st with ⟨h, s, tr, nt⟩
  simp [renameState, renameHeap_refl, renameSems_refl]

@[simp] theorem renameKontFrame_refl (f : KontFrame) : renameKontFrame (IdPerm.refl _) (IdPerm.refl _) f = f := by
  cases f with
  | seq _ _ | restoreEnv _ | loopNext _ _ _ _ => simp [renameKontFrame]
  | freeOnExit _ _ | joinAsync _ _ => simp only [renameKontFrame, renameEnv_refl]; rfl
  | joinLoop ch e =>
    simp only [renameKontFrame, renameEnv_refl, KontFrame.joinLoop.injEq, and_true]
    exact (List.map_congr_left fun _ _ => rfl).trans (List.map_id _)

theorem renameTaskStatus_refl (ts : TaskStatus) : renameTaskStatus (IdPerm.refl _) (IdPerm.refl _) ts = ts := by
  have hMap : ∀ k : List KontFrame, k.map (renameKontFrame (IdPerm.refl _) (IdPerm.refl _)) = k := fun k =>
    (List.map_congr_left fun f _ => renameKontFrame_refl f).trans (List.map_id _)
  cases ts with
  | running _ _ _ | returnOk _ | unwindFail _ _ => simp [renameTaskStatus, renameEnv_refl, hMap]
  | done _ => rfl

@[simp] theorem renameTasks_refl (ts : List TaskStatus) : renameTasks (IdPerm.refl _) (IdPerm.refl _) ts = ts := by
  refine List.ext_getElem (by simp [renameTasks]) (fun j hj1 hj2 => ?_)
  simp only [renameTasks, List.getElem_map, List.getElem_range]
  change (ts[j]?.getD (.done 0) |> renameTaskStatus (IdPerm.refl _) (IdPerm.refl _)) = ts[j]
  rw [List.getElem?_eq_getElem hj2, Option.getD_some, renameTaskStatus_refl]

@[simp] theorem renameConcState_refl (cs : ConcState) :
    renameConcState (IdPerm.refl _) (IdPerm.refl _) cs = cs := by
  rcases cs with ⟨ts, st⟩; simp [renameConcState]

/-! ### Low-Level Task & State Commutation Helpers -/

private theorem setTask_comm (cs : ConcState) {t₁ t₂ : TaskId} (hNe : t₁ ≠ t₂) (ts₁ ts₂ : TaskStatus) :
    (cs.setTask t₁ ts₁).setTask t₂ ts₂ = (cs.setTask t₂ ts₂).setTask t₁ ts₁ := by
  have hIdNe : t₁.id ≠ t₂.id := fun h => hNe (by cases t₁; cases t₂; simp_all)
  simp only [ConcState.setTask, List.set_comm _ _ hIdNe]

private theorem spawnParallelLoop_setTask_comm (cs : ConcState) (sh : RuntimeState)
    {t₁ t₂ : TaskId} (hNe : t₁ ≠ t₂) (hLt₂ : t₂.id < cs.tasks.length)
    (env : Env) (k : List KontFrame) (sym : Var) (body : Stmt) (iters : List Int) (ts₂ : TaskStatus) :
    (spawnParallelLoop cs sh t₁ env k sym body iters).setTask t₂ ts₂ =
      spawnParallelLoop (cs.setTask t₂ ts₂) sh t₁ env k sym body iters := by
  have hIdNe : t₁.id ≠ t₂.id := fun h => hNe (by cases t₁; cases t₂; simp_all)
  simp only [spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask, List.length_set]
  congr 1
  rw [List.set_comm _ _ hIdNe, List.set_append_left _ _ hLt₂]

private theorem task_done_eq_of_getElem?_eq {cs₁ cs₂ : ConcState} {c : TaskId}
    (h : cs₁.tasks[c.id]? = cs₂.tasks[c.id]?) :
    cs₁.isTaskDone c = cs₂.isTaskDone c ∧ cs₁.taskReturnCode? c = cs₂.taskReturnCode? c := by
  simp [ConcState.isTaskDone, ConcState.taskReturnCode?, h]

theorem spawnParallelLoop_getElem?_old (cs : ConcState) (sh : RuntimeState)
    {t₁ : TaskId} {j : Nat} (hNe : j ≠ t₁.id) (hLt : j < cs.tasks.length)
    (env : Env) (k : List KontFrame) (sym : Var) (body : Stmt) (iters : List Int) :
    (spawnParallelLoop cs sh t₁ env k sym body iters).tasks[j]? = cs.tasks[j]? := by
  simp [spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask,
    List.getElem?_set_ne (Ne.symm hNe), List.getElem?_append_left hLt]

theorem noFailStep_tid_lt {opEnv : OpEnv} {tid : TaskId} {isPar : Bool} {cs cs' : ConcState}
    (hSt : NoFailStep opEnv tid isPar cs cs') : tid.id < cs.tasks.length := by
  cases hSt with
  | ret_done hA | ret_seq_nil hA | ret_seq_cons hA | ret_restoreEnv hA | ret_freeOnExit hA
  | ret_loopNext_nil hA | ret_loopNext_cons hA | ret_joinLoop hA _ _ | step_nop hA | step_block hA
  | step_call_ok hA _ _ _ _ _ | step_copy hA _ _ _ _ | step_let hA _ | step_loop_serial hA _ _ _ _
  | step_loop_parallel hA _ _ _ _ _ _ | step_allocate_ok hA _ _ _ _ _ | step_makeBuffer_ok hA _ _ _ _ _
  | step_cloneBuffer hA _ | step_cropBuffer hA _ _ | step_cropDim hA _ _
  | step_sliceBuffer hA _ _ | step_sliceDim hA _ _ | step_transpose hA _ | step_check_pass hA _ _ =>
    exact (List.getElem?_eq_some_iff.mp hA).1

private theorem swap_alloc_alloc_state {cs₀ : ConcState} (hInv₀ : ConcStepInv cs₀)
    {tid₁ tid₂ : TaskId} (hNe : tid₁ ≠ tid₂) (hLt₁ : tid₁.id < cs₀.tasks.length) (hLt₂ : tid₂.id < cs₀.tasks.length)
    (dims₁ dims₂ : List DimVal) (es₁ es₂ : Int) (stg₁ stg₂ : MemoryType)
    (sym₁ sym₂ : Var) (body₁ body₂ : Stmt) (env₁ env₂ : Env) (k₁ k₂ : List KontFrame)
    (hB₁ : EnvBound cs₀.shared.heap.allocs.length env₁ ∧ ∀ f ∈ k₁, KontFrameBound cs₀.shared.heap.allocs.length cs₀.tasks.length f)
    (hB₂ : EnvBound cs₀.shared.heap.allocs.length env₂ ∧ ∀ f ∈ k₂, KontFrameBound cs₀.shared.heap.allocs.length cs₀.tasks.length f) :
    let N := cs₀.shared.heap.allocs.length
    let (id₁, b₁, h₁) := cs₀.shared.heap.alloc dims₁ es₁ stg₁
    let (id₂, b₂, h₁₂) := h₁.alloc dims₂ es₂ stg₂
    let cs₁₂ : ConcState :=
      { (cs₀.setTask tid₁ (.running body₁ (env₁.set sym₁ (.buf b₁)) (.freeOnExit id₁ env₁ :: k₁))).setTask
          tid₂ (.running body₂ (env₂.set sym₂ (.buf b₂)) (.freeOnExit id₂ env₂ :: k₂))
        with shared := { cs₀.shared with heap := h₁₂ } }
    let (id₂', b₂', h₂) := cs₀.shared.heap.alloc dims₂ es₂ stg₂
    let (id₁', b₁', h₂₁) := h₂.alloc dims₁ es₁ stg₁
    let cs₂₁ : ConcState :=
      { (cs₀.setTask tid₂ (.running body₂ (env₂.set sym₂ (.buf b₂')) (.freeOnExit id₂' env₂ :: k₂))).setTask
          tid₁ (.running body₁ (env₁.set sym₁ (.buf b₁')) (.freeOnExit id₁' env₁ :: k₁))
        with shared := { cs₀.shared with heap := h₂₁ } }
    cs₂₁ = renameConcState (IdPerm.swap ⟨N⟩ ⟨N + 1⟩) (IdPerm.refl _) cs₁₂ := by
  intro N
  set πA : IdPerm AllocId := IdPerm.swap ⟨N⟩ ⟨N + 1⟩
  have hFixA : ∀ id : AllocId, id.id < N → πA.toFun id = id := fun id hLt =>
    IdPerm.swap_outside (fun h => by rw [h] at hLt; exact Nat.lt_irrefl _ hLt)
      (fun h => by rw [h] at hLt; dsimp only at hLt; omega)
  have hFixT : ∀ t : TaskId, t.id < cs₀.tasks.length → (IdPerm.refl TaskId).toFun t = t := fun _ _ => rfl
  have hIdNe : tid₁.id ≠ tid₂.id := fun h => hNe (by cases tid₁; cases tid₂; simp_all)
  dsimp only [Heap.alloc]
  have hLen1 : (cs₀.shared.heap.allocs ++ [Alloc.empty dims₁ es₁ stg₁]).length = N + 1 := by simp [N]
  have hLen2 : (cs₀.shared.heap.allocs ++ [Alloc.empty dims₂ es₂ stg₂]).length = N + 1 := by simp [N]
  rw [hLen1, hLen2]
  have hHeapEq : (⟨(cs₀.shared.heap.allocs ++ [Alloc.empty dims₂ es₂ stg₂]) ++ [Alloc.empty dims₁ es₁ stg₁]⟩ : Heap) =
      renameHeap πA ⟨(cs₀.shared.heap.allocs ++ [Alloc.empty dims₁ es₁ stg₁]) ++ [Alloc.empty dims₂ es₂ stg₂]⟩ := by
    refine heap_ext_of_get? (by simp [renameHeap]) (fun id a1 a2 hg1 hg2 => ?_)
    have hLt : id.id < N + 2 := by
      have h1 := (List.getElem?_eq_some_iff.mp hg1).1; simp at h1; omega
    have hLtR : id.id < ((cs₀.shared.heap.allocs ++ [Alloc.empty dims₁ es₁ stg₁]) ++ [Alloc.empty dims₂ es₂ stg₂]).length := by
      simp; omega
    simp only [renameHeap, Heap.get?, List.getElem?_map, List.getElem?_range hLtR,
      Option.map_some, Option.some.injEq] at hg2
    simp only [Heap.get?] at hg1
    by_cases hOld : id.id < N
    · have hInvEq : πA.invFun ⟨id.id⟩ = id := hFixA id hOld
      have hG2 : ((cs₀.shared.heap.allocs ++ [Alloc.empty dims₁ es₁ stg₁]) ++ [Alloc.empty dims₂ es₂ stg₂])[id.id]? =
          cs₀.shared.heap.allocs[id.id]? := by
        rw [List.getElem?_append_left (by simp; omega), List.getElem?_append_left hOld]
      have hG1 : ((cs₀.shared.heap.allocs ++ [Alloc.empty dims₂ es₂ stg₂]) ++ [Alloc.empty dims₁ es₁ stg₁])[id.id]? =
          cs₀.shared.heap.allocs[id.id]? := by
        rw [List.getElem?_append_left (by simp; omega), List.getElem?_append_left hOld]
      rw [hInvEq, hG2] at hg2; rw [hG1] at hg1
      rw [hg1, Option.getD_some] at hg2; exact hg2
    · by_cases hEqN : id.id = N
      · have hId : id = ⟨N⟩ := by cases id; simp_all
        subst hId; dsimp only at hg1 hg2
        have hInvEq : πA.invFun ⟨N⟩ = ⟨N + 1⟩ := by simp [πA, IdPerm.swap]
        rw [hInvEq, List.getElem?_append_right (by simp [N])] at hg2
        simp only [hLen1, Nat.sub_self, List.getElem?_cons_zero, Option.getD_some] at hg2
        rw [List.getElem?_append_left (by simp [N]), List.getElem?_append_right (by simp [N])] at hg1
        simp only [show N - cs₀.shared.heap.allocs.length = 0 by omega, List.getElem?_cons_zero, Option.some.injEq] at hg1
        rw [← hg1, ← hg2]
      · have hId : id = ⟨N + 1⟩ := by cases id; simp_all; omega
        subst hId; dsimp only at hg1 hg2
        have hInvEq : πA.invFun ⟨N + 1⟩ = ⟨N⟩ := by simp [πA, IdPerm.swap]
        rw [hInvEq, List.getElem?_append_left (by simp [N]), List.getElem?_append_right (by simp [N])] at hg2
        simp only [show N - cs₀.shared.heap.allocs.length = 0 by omega, List.getElem?_cons_zero, Option.getD_some] at hg2
        rw [List.getElem?_append_right (by simp [N])] at hg1
        simp only [hLen2, Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hg1
        rw [← hg1, ← hg2]
  have hSemsEq : cs₀.shared.sems = renameSems πA cs₀.shared.sems := (renameSems_swap_eq_of_zeroGe hInv₀.sems_zero_ge).symm
  have hConcExt : ∀ (a b : ConcState), a.tasks = b.tasks → a.shared = b.shared → a = b :=
    fun ⟨_, _⟩ ⟨_, _⟩ h1 h2 => by cases h1; cases h2; rfl
  have hRtExt : ∀ (a b : RuntimeState), a.heap = b.heap → a.sems = b.sems →
      a.trace = b.trace → a.nextTraceToken = b.nextTraceToken → a = b :=
    fun ⟨_, _, _, _⟩ ⟨_, _, _, _⟩ h1 h2 h3 h4 => by cases h1; cases h2; cases h3; cases h4; rfl
  apply hConcExt _ _ ?_ ?_
  · simp only [renameConcState, ConcState.setTask]
    refine List.ext_getElem (by simp [renameTasks]) (fun j hj1 hj2 => ?_)
    have hj0 : j < cs₀.tasks.length := by simp at hj1; exact hj1
    simp only [renameTasks, List.getElem_map, List.getElem_range]
    have hInvJ : ((IdPerm.refl TaskId).invFun ⟨j⟩).id = j := rfl
    rw [hInvJ, List.getElem?_eq_getElem (by simp; exact hj0), Option.getD_some]
    by_cases h1 : j = tid₁.id
    · subst h1
      simp only [List.getElem_set_self, List.getElem_set_ne (Ne.symm hIdNe)]
      have hkMap : k₁.map (renameKontFrame πA (IdPerm.refl TaskId)) = k₁ :=
        (List.map_congr_left fun f hf => renameKontFrame_eq_of_bound hFixA hFixT (hB₁.2 f hf)).trans (List.map_id _)
      simp only [renameTaskStatus, renameEnv_set, renameEnv_eq_of_bound hFixA hB₁.1, renameVal, renameBuf,
        renameBacking, List.map_cons, renameKontFrame,
        show πA.toFun ⟨cs₀.shared.heap.allocs.length⟩ = ⟨N + 1⟩ by simp [πA, IdPerm.swap, N], hkMap]
    · by_cases h2 : j = tid₂.id
      · subst h2
        simp only [List.getElem_set_ne (Ne.symm h1), List.getElem_set_self]
        have hkMap : k₂.map (renameKontFrame πA (IdPerm.refl TaskId)) = k₂ :=
          (List.map_congr_left fun f hf => renameKontFrame_eq_of_bound hFixA hFixT (hB₂.2 f hf)).trans (List.map_id _)
        simp only [renameTaskStatus, renameEnv_set, renameEnv_eq_of_bound hFixA hB₂.1, renameVal, renameBuf,
          renameBacking, List.map_cons, renameKontFrame,
          show πA.toFun ⟨N + 1⟩ = ⟨cs₀.shared.heap.allocs.length⟩ by simp [πA, IdPerm.swap, N], hkMap]
      · rw [List.getElem_set_ne (Ne.symm h1), List.getElem_set_ne (Ne.symm h2),
          List.getElem_set_ne (Ne.symm h2), List.getElem_set_ne (Ne.symm h1)]
        exact (renameTaskStatus_eq_of_bound hFixA hFixT (hInv₀.tasks_bound _ (List.getElem_mem hj0))).symm
  · exact hRtExt _ _ hHeapEq hSemsEq rfl rfl

private theorem swap_spawn_spawn_state {cs₀ : ConcState} (hInv₀ : ConcStepInv cs₀)
    {tid₁ tid₂ : TaskId} (hNe : tid₁ ≠ tid₂) (hLt₁ : tid₁.id < cs₀.tasks.length) (hLt₂ : tid₂.id < cs₀.tasks.length)
    (env₁ env₂ : Env) (k₁ k₂ : List KontFrame) (sym₁ sym₂ : Var) (body₁ body₂ : Stmt) (iters₁ iters₂ : List Int)
    (hB₁ : ∀ f ∈ k₁, KontFrameBound cs₀.shared.heap.allocs.length cs₀.tasks.length f)
    (hB₂ : ∀ f ∈ k₂, KontFrameBound cs₀.shared.heap.allocs.length cs₀.tasks.length f) :
    let T := cs₀.tasks.length
    let cs₁ := spawnParallelLoop cs₀ cs₀.shared tid₁ env₁ k₁ sym₁ body₁ iters₁
    let cs₁₂ := spawnParallelLoop cs₁ cs₁.shared tid₂ env₂ k₂ sym₂ body₂ iters₂
    let cs₁' := spawnParallelLoop cs₀ cs₀.shared tid₂ env₂ k₂ sym₂ body₂ iters₂
    let cs₂₁ := spawnParallelLoop cs₁' cs₁'.shared tid₁ env₁ k₁ sym₁ body₁ iters₁
    cs₂₁ = renameConcState (IdPerm.refl _) (IdPerm.taskBlockSwap T iters₁.length iters₂.length) cs₁₂ := by
  intro T
  set m₁ := iters₁.length
  set m₂ := iters₂.length
  set πT := IdPerm.taskBlockSwap T m₁ m₂
  have hFixA : ∀ id : AllocId, id.id < cs₀.shared.heap.allocs.length → (IdPerm.refl AllocId).toFun id = id := fun _ _ => rfl
  have hFixT : ∀ t : TaskId, t.id < T → πT.toFun t = t := fun t h => IdPerm.taskBlockSwap_lt h
  have hIdNe : tid₁.id ≠ tid₂.id := fun h => hNe (by cases tid₁; cases tid₂; simp_all)
  have hSh1 : (spawnParallelLoop cs₀ cs₀.shared tid₁ env₁ k₁ sym₁ body₁ iters₁).shared = cs₀.shared := rfl
  have hSh2 : (spawnParallelLoop cs₀ cs₀.shared tid₂ env₂ k₂ sym₂ body₂ iters₂).shared = cs₀.shared := rfl
  have hLenL : (spawnParallelLoop (spawnParallelLoop cs₀ cs₀.shared tid₂ env₂ k₂ sym₂ body₂ iters₂)
      cs₀.shared tid₁ env₁ k₁ sym₁ body₁ iters₁).tasks.length = T + m₂ + m₁ := by
    simp [spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask, T, m₁, m₂]
  have hLenR : (spawnParallelLoop (spawnParallelLoop cs₀ cs₀.shared tid₁ env₁ k₁ sym₁ body₁ iters₁)
      cs₀.shared tid₂ env₂ k₂ sym₂ body₂ iters₂).tasks.length = T + m₁ + m₂ := by
    simp [spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask, T, m₁, m₂]
  have hConcExt : ∀ (a b : ConcState), a.tasks = b.tasks → a.shared = b.shared → a = b :=
    fun ⟨_, _⟩ ⟨_, _⟩ h1 h2 => by cases h1; cases h2; rfl
  dsimp only
  rw [hSh1, hSh2]
  apply hConcExt _ _ ?_ (by simp [renameConcState, spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask])
  dsimp only [renameConcState]
  refine List.ext_getElem (by rw [renameTasks_length, hLenL, hLenR]; omega) (fun j hjL hjR => ?_)
  have hjTot : j < T + m₁ + m₂ := by rw [renameTasks_length, hLenR] at hjR; exact hjR
  simp only [renameTasks, List.getElem_map, List.getElem_range]
  have hFixTInv : ∀ (k : Nat), k < T → (πT.invFun ⟨k⟩).id = k := fun k hk => by
    simp only [πT, IdPerm.taskBlockSwap, IdPerm.natBlockSwap]; split_ifs <;> omega
  by_cases hjOld : j < T
  · rw [hFixTInv j hjOld, List.getElem?_eq_getElem (by rw [hLenR]; omega), Option.getD_some]
    by_cases h1 : j = tid₁.id
    · subst h1
      simp only [spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask]
      rw [List.getElem_set_self (by simp; omega), List.getElem_set_ne (Ne.symm hIdNe),
        List.getElem_append_left (by simp; omega), List.getElem_set_self (by simp; omega)]
      have hkMap : k₁.map (renameKontFrame (IdPerm.refl AllocId) πT) = k₁ :=
        (List.map_congr_left fun f hf => renameKontFrame_eq_of_bound hFixA hFixT (hB₁ f hf)).trans (List.map_id _)
      simp only [renameTaskStatus, List.map_cons, renameKontFrame, renameEnv_refl, hkMap,
        TaskStatus.returnOk.injEq, List.cons.injEq, KontFrame.joinLoop.injEq, and_true]
      rw [List.map_map]; apply List.map_congr_left; intro idx hidx
      rw [List.mem_range, List.length_map] at hidx
      simp only [Function.comp_apply, πT, IdPerm.taskBlockSwap, IdPerm.natBlockSwap,
        List.length_set, List.length_append, List.length_map, T, m₁, m₂]
      have : cs₀.tasks.length ≤ cs₀.tasks.length + idx ∧ cs₀.tasks.length + idx < cs₀.tasks.length + iters₁.length := by omega
      simp only [this, and_self, ↓reduceIte]; congr 1; omega
    · by_cases h2 : j = tid₂.id
      · subst h2
        simp only [spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask]
        rw [List.getElem_set_ne (Ne.symm h1), List.getElem_append_left (by simp; omega),
          List.getElem_set_self (by simp; omega), List.getElem_set_self (by simp; omega)]
        have hkMap : k₂.map (renameKontFrame (IdPerm.refl AllocId) πT) = k₂ :=
          (List.map_congr_left fun f hf => renameKontFrame_eq_of_bound hFixA hFixT (hB₂ f hf)).trans (List.map_id _)
        simp only [renameTaskStatus, List.map_cons, renameKontFrame, renameEnv_refl, hkMap,
          TaskStatus.returnOk.injEq, List.cons.injEq, KontFrame.joinLoop.injEq, and_true]
        rw [List.map_map]; apply List.map_congr_left; intro idx hidx
        rw [List.mem_range, List.length_map] at hidx
        simp only [Function.comp_apply, πT, IdPerm.taskBlockSwap, IdPerm.natBlockSwap,
          List.length_set, List.length_append, List.length_map, T, m₁, m₂]
        have hNot1 : ¬ (cs₀.tasks.length ≤ cs₀.tasks.length + iters₁.length + idx ∧
            cs₀.tasks.length + iters₁.length + idx < cs₀.tasks.length + iters₁.length) := by omega
        have hIn2 : cs₀.tasks.length + iters₁.length ≤ cs₀.tasks.length + iters₁.length + idx ∧
            cs₀.tasks.length + iters₁.length + idx < cs₀.tasks.length + iters₁.length + iters₂.length := by omega
        simp only [hNot1, hIn2, and_self, ↓reduceIte]; congr 1; omega
      · simp only [spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask]
        rw [List.getElem_set_ne (Ne.symm h1), List.getElem_append_left (by simp; omega),
          List.getElem_set_ne (Ne.symm h2), List.getElem_append_left hjOld,
          List.getElem_set_ne (Ne.symm h2), List.getElem_append_left (by simp; omega),
          List.getElem_set_ne (Ne.symm h1), List.getElem_append_left hjOld]
        exact (renameTaskStatus_eq_of_bound hFixA hFixT (hInv₀.tasks_bound _ (List.getElem_mem hjOld))).symm
  · by_cases hjM2 : j < T + m₂
    · have hInvEq : (πT.invFun ⟨j⟩).id = j + m₁ := by
        simp only [πT, IdPerm.taskBlockSwap, IdPerm.natBlockSwap]; split_ifs <;> omega
      rw [hInvEq, List.getElem?_eq_getElem (by rw [hLenR]; omega), Option.getD_some]
      simp only [spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask]
      rw [List.getElem_set_ne (show tid₁.id ≠ j by omega),
        List.getElem_append_left (by simp; omega),
        List.getElem_set_ne (show tid₂.id ≠ j by omega),
        List.getElem_append_right (by omega),
        List.getElem_set_ne (show tid₂.id ≠ j + m₁ by omega),
        List.getElem_append_right (by simp; omega)]
      simp only [List.length_set, List.length_append, List.length_map,
        show j + m₁ - (cs₀.tasks.length + iters₁.length) = j - cs₀.tasks.length by omega,
        List.getElem_map, renameTaskStatus, renameEnv_refl, List.map_nil]
    · have hInvEq : (πT.invFun ⟨j⟩).id = j - m₂ := by
        simp only [πT, IdPerm.taskBlockSwap, IdPerm.natBlockSwap]; split_ifs <;> omega
      rw [hInvEq, List.getElem?_eq_getElem (by rw [hLenR]; omega), Option.getD_some]
      simp only [spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask]
      rw [List.getElem_set_ne (show tid₁.id ≠ j by omega),
        List.getElem_append_right (by simp; omega),
        List.getElem_set_ne (show tid₂.id ≠ j - m₂ by omega),
        List.getElem_append_left (by simp; omega),
        List.getElem_set_ne (show tid₁.id ≠ j - m₂ by omega),
        List.getElem_append_right (by omega)]
      simp only [List.length_set, List.length_append, List.length_map,
        show j - m₂ - cs₀.tasks.length = j - (cs₀.tasks.length + iters₂.length) by omega,
        List.getElem_map, renameTaskStatus, renameEnv_refl, List.map_nil]

/-! ### Named Result Structure & Per-Class Swap Helpers -/

/-- Structured witness returned by `swap_adjacent_steps`. -/
structure SwapResult (opEnv : OpEnv) (tid₁ tid₂ : TaskId) (isPar₁ isPar₂ : Bool)
    (cs₀ cs₁ cs₂ : ConcState) : Prop where
  exists_witness :
    ∃ (πA : IdPerm AllocId) (πT : IdPerm TaskId) (cs₁' cs₂' : ConcState),
      NoFailStep opEnv tid₂ isPar₂ cs₀ cs₁' ∧
      NoFailStep opEnv tid₁ isPar₁ cs₁' cs₂' ∧
      cs₂' = renameConcState πA πT cs₂ ∧
      AllocPermFixesGe cs₂.shared.heap.allocs.length πA ∧
      (∀ id : AllocId, id.id < cs₀.shared.heap.allocs.length → πA.toFun id = id) ∧
      TaskPermFixesGe cs₂.tasks.length πT ∧
      (∀ t : TaskId, t.id < cs₀.tasks.length → πT.toFun t = t) ∧
      (∀ t : TaskId, t.id < cs₂.tasks.length →
        (cs₀.tasks.length ≤ t.id ∧ t.id < cs₁.tasks.length →
          cs₁'.tasks.length ≤ (πT.toFun t).id ∧ (πT.toFun t).id < cs₂'.tasks.length) ∧
        (cs₁.tasks.length ≤ t.id ∧ t.id < cs₂.tasks.length →
          cs₀.tasks.length ≤ (πT.toFun t).id ∧ (πT.toFun t).id < cs₁'.tasks.length))

private theorem swapResult_refl_noSpawn1 {opEnv : OpEnv} {tid₁ tid₂ : TaskId} {isPar₁ isPar₂ : Bool}
    {cs₀ cs₁ cs₂ cs₁' : ConcState}
    (hS2 : NoFailStep opEnv tid₂ isPar₂ cs₀ cs₁')
    (hS1 : NoFailStep opEnv tid₁ isPar₁ cs₁' cs₂)
    (hLen1 : cs₁.tasks.length = cs₀.tasks.length)
    (hLen1' : cs₁'.tasks.length = cs₂.tasks.length) :
    SwapResult opEnv tid₁ tid₂ isPar₁ isPar₂ cs₀ cs₁ cs₂ :=
  ⟨⟨IdPerm.refl _, IdPerm.refl _, cs₁', cs₂, hS2, hS1,
    (renameConcState_refl cs₂).symm, fun _ _ => rfl, fun _ _ => rfl, fun _ _ => rfl, fun _ _ => rfl,
    fun t _ => ⟨fun h => by omega, fun h => by dsimp [IdPerm.refl]; omega⟩⟩⟩

private theorem swapResult_refl_noSpawn2 {opEnv : OpEnv} {tid₁ tid₂ : TaskId} {isPar₁ isPar₂ : Bool}
    {cs₀ cs₁ cs₂ cs₁' : ConcState}
    (hS2 : NoFailStep opEnv tid₂ isPar₂ cs₀ cs₁')
    (hS1 : NoFailStep opEnv tid₁ isPar₁ cs₁' cs₂)
    (hLen2 : cs₂.tasks.length = cs₁.tasks.length)
    (hLen1' : cs₁'.tasks.length = cs₀.tasks.length) :
    SwapResult opEnv tid₁ tid₂ isPar₁ isPar₂ cs₀ cs₁ cs₂ :=
  ⟨⟨IdPerm.refl _, IdPerm.refl _, cs₁', cs₂, hS2, hS1,
    (renameConcState_refl cs₂).symm, fun _ _ => rfl, fun _ _ => rfl, fun _ _ => rfl, fun _ _ => rfl,
    fun t _ => ⟨fun h => by dsimp [IdPerm.refl]; omega, fun h => by omega⟩⟩⟩

private theorem step_alloc_env_bound {opEnv : OpEnv} {tid : TaskId} {cs : ConcState}
    {dims : List DimVal} {es : Int} {stg : MemoryType} {sym : Var} {body : Stmt} {env : Env} {k : List KontFrame}
    (hInv : ConcStepInv cs)
    (hSt : NoFailStep opEnv tid false cs
      (let (id, buf, h') := cs.shared.heap.alloc dims es stg
       { cs.setTask tid (.running body (env.set sym (.buf buf)) (.freeOnExit id env :: k))
         with shared := { cs.shared with heap := h' } })) :
    EnvBound cs.shared.heap.allocs.length env ∧ ∀ f ∈ k, KontFrameBound cs.shared.heap.allocs.length cs.tasks.length f := by
  have hLt := noFailStep_tid_lt hSt
  generalize hEq : (let (id, buf, h') := cs.shared.heap.alloc dims es stg
    { cs.setTask tid (.running body (env.set sym (.buf buf)) (.freeOnExit id env :: k))
      with shared := { cs.shared with heap := h' } } : ConcState) = cs' at hSt
  have hTk : cs'.tasks[tid.id]? = some (.running body (env.set sym (.buf (cs.shared.heap.alloc dims es stg).2.1))
      (.freeOnExit (cs.shared.heap.alloc dims es stg).1 env :: k)) := by
    rw [← hEq]; simp [ConcState.setTask, hLt]
  cases hSt with
  | step_allocate_ok hAt _ _ _ _ _ =>
    simp only [ConcState.setTask, List.getElem?_set_self hLt, Option.some.injEq,
      TaskStatus.running.injEq, List.cons.injEq, KontFrame.freeOnExit.injEq] at hTk
    rcases hTk with ⟨_, _, ⟨_, rfl⟩, rfl⟩
    exact hInv.tasks_bound _ (List.mem_of_getElem? hAt)
  | ret_done _ | ret_seq_nil _ | ret_seq_cons _ | ret_restoreEnv _ | ret_freeOnExit _
  | ret_loopNext_nil _ | ret_loopNext_cons _ | ret_joinLoop _ _ _ | step_nop _ | step_block _
  | step_call_ok _ _ _ _ _ _ | step_copy _ _ _ _ _ | step_let _ _ | step_loop_serial _ _ _ _ _
  | step_makeBuffer_ok _ _ _ _ _ _ | step_cloneBuffer _ _ | step_cropBuffer _ _ _
  | step_cropDim _ _ _ | step_sliceBuffer _ _ _ | step_sliceDim _ _ _ | step_transpose _ _
  | step_check_pass _ _ _ =>
    simp [ConcState.setTask, ConcState.freeOnShared, hLt] at hTk

private theorem step_spawn_kont_bound {opEnv : OpEnv} {tid : TaskId} {cs : ConcState}
    {env : Env} {k : List KontFrame} {sym : Var} {body : Stmt} {iters : List Int}
    (hInv : ConcStepInv cs)
    (hSt : NoFailStep opEnv tid true cs (spawnParallelLoop cs cs.shared tid env k sym body iters)) :
    ∀ f ∈ k, KontFrameBound cs.shared.heap.allocs.length cs.tasks.length f := by
  have hLt := noFailStep_tid_lt hSt
  generalize hEq : spawnParallelLoop cs cs.shared tid env k sym body iters = cs' at hSt
  have hTk : cs'.tasks[tid.id]? = some (.returnOk
      (.joinLoop ((List.range iters.length).map fun j => ⟨cs.tasks.length + j⟩) env :: k)) := by
    rw [← hEq]
    simp only [spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask, List.length_map]
    rw [List.getElem?_set_self (by simp; omega)]
  cases hSt with
  | step_loop_parallel hAt _ _ _ _ _ _ =>
    simp only [spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask] at hTk
    rw [List.getElem?_set_self (by simp; omega)] at hTk
    simp only [Option.some.injEq, TaskStatus.returnOk.injEq, List.cons.injEq] at hTk
    rcases hTk with ⟨_, rfl⟩
    exact (hInv.tasks_bound _ (List.mem_of_getElem? hAt)).2

private structure SwapCtx (tid₁ tid₂ : TaskId) (cs₀ cs₁ : ConcState) (fp₁ fp₂ : StepFootprint) : Prop where
  idNe : tid₁.id ≠ tid₂.id
  tid1Lt : tid₁.id < cs₀.tasks.length
  at2_0 : cs₀.tasks[tid₂.id]? = cs₁.tasks[tid₂.id]?
  ch2_0 : ∀ c ∈ fp₂.joinChildren,
    cs₀.isTaskDone c = cs₁.isTaskDone c ∧ cs₀.taskReturnCode? c = cs₁.taskReturnCode? c
  ch1_set : ∀ (ts₂ : TaskStatus) (sh : RuntimeState) (c : TaskId), c ∈ fp₁.joinChildren →
    ({ cs₀.setTask tid₂ ts₂ with shared := sh }).isTaskDone c = cs₀.isTaskDone c ∧
    ({ cs₀.setTask tid₂ ts₂ with shared := sh }).taskReturnCode? c = cs₀.taskReturnCode? c
  ch1_spawn : ∀ (env : Env) (k : List KontFrame) (sym : Var) (body : Stmt) (iters : List Int) (c : TaskId),
    c ∈ fp₁.joinChildren →
    (spawnParallelLoop cs₀ cs₀.shared tid₂ env k sym body iters).isTaskDone c = cs₀.isTaskDone c ∧
    (spawnParallelLoop cs₀ cs₀.shared tid₂ env k sym body iters).taskReturnCode? c = cs₀.taskReturnCode? c

private theorem swap_pure_left {opEnv : OpEnv} {tid₁ tid₂ : TaskId} {isPar₂ : Bool}
    {cs₀ cs₂ : ConcState} {fp₁ fp₂ : StepFootprint} {ts₁' : TaskStatus}
    (hDisj : StepDisjoint cs₀ tid₁ tid₂ fp₁ fp₂)
    (hCtx : SwapCtx tid₁ tid₂ cs₀ (cs₀.setTask tid₁ ts₁') fp₁ fp₂)
    (hStep1 : ∀ csB : ConcState, csB.tasks[tid₁.id]? = cs₀.tasks[tid₁.id]? →
      (∀ c ∈ fp₁.joinChildren, csB.isTaskDone c = cs₀.isTaskDone c ∧ csB.taskReturnCode? c = cs₀.taskReturnCode? c) →
      NoFailStep opEnv tid₁ false csB (csB.setTask tid₁ ts₁'))
    (hK₂ : StepHasFootprint opEnv tid₂ isPar₂ (cs₀.setTask tid₁ ts₁') cs₂ fp₂) :
    SwapResult opEnv tid₁ tid₂ false isPar₂ cs₀ (cs₀.setTask tid₁ ts₁') cs₂ := by
  cases hK₂ with
  | pure ts₂' hP2 hEq2 _ _ _ _ hStep2 =>
    subst hP2 hEq2
    let cs₁' := cs₀.setTask tid₂ ts₂'
    have hS2 := hStep2 cs₀ hCtx.at2_0 hCtx.ch2_0
    have hS1 := hStep1 cs₁' (by simp [cs₁', ConcState.setTask, List.getElem?_set_ne (Ne.symm hCtx.idNe)]) (hCtx.ch1_set ts₂' _)
    rw [setTask_comm cs₀ hDisj.tid_ne ts₁' ts₂']
    exact swapResult_refl_noSpawn1 hS2 hS1 (by simp [ConcState.setTask]) (by simp [ConcState.setTask])
  | free fid ts₂' hP2 hEq2 _ hStep2 =>
    subst hP2 hEq2
    let cs₁' := (cs₀.setTask tid₂ ts₂').freeOnShared fid
    have hS2 := hStep2 cs₀ hCtx.at2_0
    have hS1 := hStep1 cs₁' (by simp [cs₁', ConcState.freeOnShared, ConcState.setTask, List.getElem?_set_ne (Ne.symm hCtx.idNe)]) (hCtx.ch1_set ts₂' _)
    have hComm : cs₁'.setTask tid₁ ts₁' = ((cs₀.setTask tid₁ ts₁').setTask tid₂ ts₂').freeOnShared fid := by
      simp [cs₁', ConcState.freeOnShared, ConcState.setTask, List.set_comm _ _ hCtx.idNe]
    exact swapResult_refl_noSpawn1 hS2 (hComm ▸ hS1) (by simp [ConcState.setTask])
      (by simp [ConcState.freeOnShared, ConcState.setTask])
  | alloc dims es stg sym body env k hP2 hEq2 _ hStep2 =>
    subst hP2 hEq2
    let ts₂' := TaskStatus.running body (env.set sym (.buf (cs₀.shared.heap.alloc dims es stg).2.1))
      (.freeOnExit (cs₀.shared.heap.alloc dims es stg).1 env :: k)
    let cs₁' : ConcState := { cs₀.setTask tid₂ ts₂' with shared := { cs₀.shared with heap := (cs₀.shared.heap.alloc dims es stg).2.2 } }
    have hS2 := hStep2 cs₀ hCtx.at2_0
    have hS1 := hStep1 cs₁' (by simp [cs₁', ConcState.setTask, List.getElem?_set_ne (Ne.symm hCtx.idNe)]) (hCtx.ch1_set ts₂' _)
    have hComm : cs₁'.setTask tid₁ ts₁' =
        { (cs₀.setTask tid₁ ts₁').setTask tid₂ ts₂' with shared := { cs₀.shared with heap := (cs₀.shared.heap.alloc dims es stg).2.2 } } := by
      simp [cs₁', ConcState.setTask, List.set_comm _ _ hCtx.idNe]
    exact swapResult_refl_noSpawn1 hS2 (hComm ▸ hS1) (by simp [ConcState.setTask]) (by simp [ConcState.setTask])
  | spawn env k sym body iters hP2 hEq2 _ hStep2 =>
    subst hP2 hEq2
    let cs₁' := spawnParallelLoop cs₀ cs₀.shared tid₂ env k sym body iters
    have hS2 := hStep2 cs₀ hCtx.at2_0
    have hS1 := hStep1 cs₁' (spawnParallelLoop_getElem?_old _ _ hCtx.idNe hCtx.tid1Lt _ _ _ _ _) (hCtx.ch1_spawn _ _ _ _ _)
    have hComm := spawnParallelLoop_setTask_comm cs₀ cs₀.shared (Ne.symm hDisj.tid_ne) hCtx.tid1Lt env k sym body iters ts₁'
    exact swapResult_refl_noSpawn1 hS2 (hComm ▸ hS1) (by simp [ConcState.setTask])
      (by simp [spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask])
  | sem _ ts₂' hP2 _ hSem2 hEq2 _ _ _ _ hStep2 =>
    subst hP2
    let cs₁' : ConcState := { cs₀.setTask tid₂ ts₂' with shared := { cs₀.shared with sems := cs₂.shared.sems } }
    have hS2 := hStep2 cs₀ cs₂.shared.sems hCtx.at2_0 hSem2
    have hS1 := hStep1 cs₁' (by simp [cs₁', ConcState.setTask, List.getElem?_set_ne (Ne.symm hCtx.idNe)]) (hCtx.ch1_set ts₂' _)
    have hComm : cs₁'.setTask tid₁ ts₁' = cs₂ := by
      rw [hEq2]; simp [cs₁', ConcState.setTask, List.set_comm _ _ hCtx.idNe]
    exact swapResult_refl_noSpawn1 hS2 (hComm ▸ hS1) (by simp [ConcState.setTask])
      (by rw [hEq2]; simp [ConcState.setTask])
  | heapRW _ ts₂' hP2 _ hH2 hEq2 _ _ _ hStep2 =>
    subst hP2
    let cs₁' : ConcState := { cs₀.setTask tid₂ ts₂' with shared := { cs₀.shared with heap := cs₂.shared.heap } }
    have hS2 := hStep2 cs₀ cs₂.shared.heap hCtx.at2_0 hH2
    have hS1 := hStep1 cs₁' (by simp [cs₁', ConcState.setTask, List.getElem?_set_ne (Ne.symm hCtx.idNe)]) (hCtx.ch1_set ts₂' _)
    have hComm : cs₁'.setTask tid₁ ts₁' = cs₂ := by
      rw [hEq2]; simp [cs₁', ConcState.setTask, List.set_comm _ _ hCtx.idNe]
    exact swapResult_refl_noSpawn1 hS2 (hComm ▸ hS1) (by simp [ConcState.setTask])
      (by rw [hEq2]; simp [ConcState.setTask])

private theorem swap_free_left {opEnv : OpEnv} {tid₁ tid₂ : TaskId} {isPar₂ : Bool}
    {cs₀ cs₂ : ConcState} {fp₂ : StepFootprint} {fid₁ : AllocId} {ts₁' : TaskStatus}
    (hDisj : StepDisjoint cs₀ tid₁ tid₂ { StepFootprint.empty with freed? := some fid₁ } fp₂)
    (hCtx : SwapCtx tid₁ tid₂ cs₀ ((cs₀.setTask tid₁ ts₁').freeOnShared fid₁)
      { StepFootprint.empty with freed? := some fid₁ } fp₂)
    (hStep1 : ∀ csB : ConcState, csB.tasks[tid₁.id]? = cs₀.tasks[tid₁.id]? →
      NoFailStep opEnv tid₁ false csB ((csB.setTask tid₁ ts₁').freeOnShared fid₁))
    (hK₂ : StepHasFootprint opEnv tid₂ isPar₂ ((cs₀.setTask tid₁ ts₁').freeOnShared fid₁) cs₂ fp₂) :
    SwapResult opEnv tid₁ tid₂ false isPar₂ cs₀ ((cs₀.setTask tid₁ ts₁').freeOnShared fid₁) cs₂ := by
  have hFid1Lt : fid₁.id < cs₀.shared.heap.allocs.length := hDisj.free1_old fid₁ rfl
  have hNotL2 : ¬ fp₂.L fid₁ := (hDisj.free1_disj fid₁ rfl).2
  cases hK₂ with
  | pure ts₂' hP2 hEq2 _ _ _ _ hStep2 =>
    subst hP2 hEq2
    let cs₁' := cs₀.setTask tid₂ ts₂'
    have hS2 := hStep2 cs₀ hCtx.at2_0 hCtx.ch2_0
    have hS1 := hStep1 cs₁' (by simp [cs₁', ConcState.setTask, List.getElem?_set_ne (Ne.symm hCtx.idNe)])
    have hComm : (cs₁'.setTask tid₁ ts₁').freeOnShared fid₁ =
        ((cs₀.setTask tid₁ ts₁').freeOnShared fid₁).setTask tid₂ ts₂' := by
      simp [cs₁', ConcState.freeOnShared, ConcState.setTask, List.set_comm _ _ hCtx.idNe]
    exact swapResult_refl_noSpawn1 hS2 (hComm ▸ hS1) (by simp [ConcState.freeOnShared, ConcState.setTask])
      (by simp [ConcState.freeOnShared, ConcState.setTask])
  | free fid₂ ts₂' hP2 hEq2 _ hStep2 =>
    subst hP2 hEq2
    let cs₁' := (cs₀.setTask tid₂ ts₂').freeOnShared fid₂
    have hS2 := hStep2 cs₀ hCtx.at2_0
    have hS1 := hStep1 cs₁' (by simp [cs₁', ConcState.freeOnShared, ConcState.setTask, List.getElem?_set_ne (Ne.symm hCtx.idNe)])
    have hComm : (cs₁'.setTask tid₁ ts₁').freeOnShared fid₁ =
        (((cs₀.setTask tid₁ ts₁').freeOnShared fid₁).setTask tid₂ ts₂').freeOnShared fid₂ := by
      simp [cs₁', ConcState.freeOnShared, ConcState.setTask, List.set_comm _ _ hCtx.idNe, freeIfAlive_comm]
    exact swapResult_refl_noSpawn1 hS2 (hComm ▸ hS1) (by simp [ConcState.freeOnShared, ConcState.setTask])
      (by simp [ConcState.freeOnShared, ConcState.setTask])
  | alloc dims es stg sym body env k hP2 hEq2 _ hStep2 =>
    subst hP2 hEq2
    let ts₂' := TaskStatus.running body (env.set sym (.buf (cs₀.shared.heap.alloc dims es stg).2.1))
      (.freeOnExit (cs₀.shared.heap.alloc dims es stg).1 env :: k)
    let cs₁' : ConcState := { cs₀.setTask tid₂ ts₂' with shared := { cs₀.shared with heap := (cs₀.shared.heap.alloc dims es stg).2.2 } }
    have hS2 := hStep2 cs₀ hCtx.at2_0
    have hS1 := hStep1 cs₁' (by simp [cs₁', ConcState.setTask, List.getElem?_set_ne (Ne.symm hCtx.idNe)])
    have hAlComm := freeIfAlive_alloc_comm cs₀.shared.heap hFid1Lt dims es stg
    have hComm : (cs₁'.setTask tid₁ ts₁').freeOnShared fid₁ =
        { ((cs₀.setTask tid₁ ts₁').freeOnShared fid₁).setTask tid₂
            (.running body (env.set sym (.buf ((cs₀.shared.heap.freeIfAlive fid₁).alloc dims es stg).2.1))
              (.freeOnExit ((cs₀.shared.heap.freeIfAlive fid₁).alloc dims es stg).1 env :: k))
          with shared := { cs₀.shared with heap := ((cs₀.shared.heap.freeIfAlive fid₁).alloc dims es stg).2.2 } } := by
      dsimp only [cs₁', ts₂'] at hAlComm ⊢; rw [hAlComm]
      simp [ConcState.freeOnShared, ConcState.setTask, List.set_comm _ _ hCtx.idNe]
    exact swapResult_refl_noSpawn1 hS2 (hComm ▸ hS1) (by simp [ConcState.freeOnShared, ConcState.setTask])
      (by simp [ConcState.freeOnShared, ConcState.setTask])
  | spawn env k sym body iters hP2 hEq2 _ hStep2 =>
    subst hP2 hEq2
    let cs₁' := spawnParallelLoop cs₀ cs₀.shared tid₂ env k sym body iters
    have hS2 := hStep2 cs₀ hCtx.at2_0
    have hS1 := hStep1 cs₁' (spawnParallelLoop_getElem?_old _ _ hCtx.idNe hCtx.tid1Lt _ _ _ _ _)
    have hComm : (cs₁'.setTask tid₁ ts₁').freeOnShared fid₁ =
        spawnParallelLoop ((cs₀.setTask tid₁ ts₁').freeOnShared fid₁)
          ((cs₀.setTask tid₁ ts₁').freeOnShared fid₁).shared tid₂ env k sym body iters := by
      have h := spawnParallelLoop_setTask_comm cs₀ ((cs₀.setTask tid₁ ts₁').freeOnShared fid₁).shared
        (Ne.symm hDisj.tid_ne) hCtx.tid1Lt env k sym body iters ts₁'
      simpa [cs₁', ConcState.freeOnShared, spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask] using h
    exact swapResult_refl_noSpawn1 hS2 (hComm ▸ hS1) (by simp [ConcState.freeOnShared, ConcState.setTask])
      (by simp [spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask, ConcState.freeOnShared])
  | sem _ ts₂' hP2 _ hSem2 hEq2 _ _ _ _ hStep2 =>
    subst hP2
    let cs₁' : ConcState := { cs₀.setTask tid₂ ts₂' with shared := { cs₀.shared with sems := cs₂.shared.sems } }
    have hS2 := hStep2 cs₀ cs₂.shared.sems hCtx.at2_0 hSem2
    have hS1 := hStep1 cs₁' (by simp [cs₁', ConcState.setTask, List.getElem?_set_ne (Ne.symm hCtx.idNe)])
    have hComm : (cs₁'.setTask tid₁ ts₁').freeOnShared fid₁ = cs₂ := by
      rw [hEq2]; simp [cs₁', ConcState.freeOnShared, ConcState.setTask, List.set_comm _ _ hCtx.idNe]
    exact swapResult_refl_noSpawn1 hS2 (hComm ▸ hS1) (by simp [ConcState.freeOnShared, ConcState.setTask])
      (by rw [hEq2]; simp [ConcState.freeOnShared, ConcState.setTask])
  | heapRW _ ts₂' hP2 hHS2 hH2 hEq2 _ _ _ hStep2 =>
    subst hP2
    obtain ⟨h₁', hH2', hFreeEq⟩ := heapStepSound_commute_free_rl hHS2 hNotL2 hH2
    let cs₁' : ConcState := { cs₀.setTask tid₂ ts₂' with shared := { cs₀.shared with heap := h₁' } }
    have hS2 := hStep2 cs₀ h₁' hCtx.at2_0 hH2'
    have hS1 := hStep1 cs₁' (by simp [cs₁', ConcState.setTask, List.getElem?_set_ne (Ne.symm hCtx.idNe)])
    have hComm : (cs₁'.setTask tid₁ ts₁').freeOnShared fid₁ = cs₂ := by
      rw [hEq2]; simp [cs₁', ConcState.freeOnShared, ConcState.setTask, List.set_comm _ _ hCtx.idNe, hFreeEq]
    exact swapResult_refl_noSpawn1 hS2 (hComm ▸ hS1) (by simp [ConcState.freeOnShared, ConcState.setTask])
      (by rw [hEq2]; simp [ConcState.freeOnShared, ConcState.setTask])

private theorem swap_alloc_left {opEnv : OpEnv} {tid₁ tid₂ : TaskId} {isPar₂ : Bool}
    {cs₀ cs₂ : ConcState} {fp₂ : StepFootprint}
    {dims₁ : List DimVal} {es₁ : Int} {stg₁ : MemoryType} {sym₁ : Var} {body₁ : Stmt} {env₁ : Env} {k₁ : List KontFrame}
    (hInv₀ : ConcStepInv cs₀)
    (hDisj : StepDisjoint cs₀ tid₁ tid₂ StepFootprint.empty fp₂)
    (hCtx : SwapCtx tid₁ tid₂ cs₀
      (let (id, buf, h') := cs₀.shared.heap.alloc dims₁ es₁ stg₁
       { cs₀.setTask tid₁ (.running body₁ (env₁.set sym₁ (.buf buf)) (.freeOnExit id env₁ :: k₁))
         with shared := { cs₀.shared with heap := h' } })
      StepFootprint.empty fp₂)
    (hStep1 : ∀ csB : ConcState, csB.tasks[tid₁.id]? = cs₀.tasks[tid₁.id]? →
      let (id, buf, h') := csB.shared.heap.alloc dims₁ es₁ stg₁
      NoFailStep opEnv tid₁ false csB
        { csB.setTask tid₁ (.running body₁ (env₁.set sym₁ (.buf buf)) (.freeOnExit id env₁ :: k₁))
          with shared := { csB.shared with heap := h' } })
    (hK₂ : StepHasFootprint opEnv tid₂ isPar₂
      (let (id, buf, h') := cs₀.shared.heap.alloc dims₁ es₁ stg₁
       { cs₀.setTask tid₁ (.running body₁ (env₁.set sym₁ (.buf buf)) (.freeOnExit id env₁ :: k₁))
         with shared := { cs₀.shared with heap := h' } }) cs₂ fp₂) :
    SwapResult opEnv tid₁ tid₂ false isPar₂ cs₀
      (let (id, buf, h') := cs₀.shared.heap.alloc dims₁ es₁ stg₁
       { cs₀.setTask tid₁ (.running body₁ (env₁.set sym₁ (.buf buf)) (.freeOnExit id env₁ :: k₁))
         with shared := { cs₀.shared with heap := h' } }) cs₂ := by
  let ts₁' := TaskStatus.running body₁ (env₁.set sym₁ (.buf (cs₀.shared.heap.alloc dims₁ es₁ stg₁).2.1))
    (.freeOnExit (cs₀.shared.heap.alloc dims₁ es₁ stg₁).1 env₁ :: k₁)
  cases hK₂ with
  | pure ts₂' hP2 hEq2 _ _ _ _ hStep2 =>
    subst hP2 hEq2
    let cs₁' := cs₀.setTask tid₂ ts₂'
    have hS2 := hStep2 cs₀ hCtx.at2_0 hCtx.ch2_0
    have hS1 := hStep1 cs₁' (by simp [cs₁', ConcState.setTask, List.getElem?_set_ne (Ne.symm hCtx.idNe)])
    have hComm : { cs₁'.setTask tid₁ ts₁' with shared := { cs₀.shared with heap := (cs₀.shared.heap.alloc dims₁ es₁ stg₁).2.2 } } =
        ({ cs₀.setTask tid₁ ts₁' with shared := { cs₀.shared with heap := (cs₀.shared.heap.alloc dims₁ es₁ stg₁).2.2 } }).setTask tid₂ ts₂' := by
      simp [cs₁', ConcState.setTask, List.set_comm _ _ hCtx.idNe]
    exact swapResult_refl_noSpawn1 hS2 (hComm ▸ hS1) (by simp [ConcState.setTask]) (by simp [ConcState.setTask])
  | free fid₂ ts₂' hP2 hEq2 hFp2 hStep2 =>
    subst hP2 hEq2 hFp2
    have hFid2Lt : fid₂.id < cs₀.shared.heap.allocs.length := hDisj.free2_old fid₂ rfl
    let cs₁' := (cs₀.setTask tid₂ ts₂').freeOnShared fid₂
    have hS2 := hStep2 cs₀ hCtx.at2_0
    have hS1 := hStep1 cs₁' (by simp [cs₁', ConcState.freeOnShared, ConcState.setTask, List.getElem?_set_ne (Ne.symm hCtx.idNe)])
    have hAlComm := freeIfAlive_alloc_comm cs₀.shared.heap hFid2Lt dims₁ es₁ stg₁
    have hComm : { cs₁'.setTask tid₁
          (.running body₁ (env₁.set sym₁ (.buf ((cs₀.shared.heap.freeIfAlive fid₂).alloc dims₁ es₁ stg₁).2.1))
            (.freeOnExit ((cs₀.shared.heap.freeIfAlive fid₂).alloc dims₁ es₁ stg₁).1 env₁ :: k₁))
        with shared := { cs₁'.shared with heap := ((cs₀.shared.heap.freeIfAlive fid₂).alloc dims₁ es₁ stg₁).2.2 } } =
        (({ cs₀.setTask tid₁ ts₁' with shared := { cs₀.shared with heap := (cs₀.shared.heap.alloc dims₁ es₁ stg₁).2.2 } }).setTask tid₂ ts₂').freeOnShared fid₂ := by
      dsimp only [cs₁', ts₁'] at hAlComm ⊢; rw [hAlComm]
      simp [ConcState.freeOnShared, ConcState.setTask, List.set_comm _ _ hCtx.idNe]
    exact swapResult_refl_noSpawn1 hS2 (hComm ▸ hS1) (by simp [ConcState.setTask])
      (by simp [ConcState.freeOnShared, ConcState.setTask])
  | alloc dims₂ es₂ stg₂ sym₂ body₂ env₂ k₂ hP2 hEq2 _ hStep2 =>
    subst hP2 hEq2
    let ts₂' := TaskStatus.running body₂ (env₂.set sym₂ (.buf (cs₀.shared.heap.alloc dims₂ es₂ stg₂).2.1))
      (.freeOnExit (cs₀.shared.heap.alloc dims₂ es₂ stg₂).1 env₂ :: k₂)
    let cs₁' : ConcState := { cs₀.setTask tid₂ ts₂' with shared := { cs₀.shared with heap := (cs₀.shared.heap.alloc dims₂ es₂ stg₂).2.2 } }
    have hS2 := hStep2 cs₀ hCtx.at2_0
    have hS1 := hStep1 cs₁' (by simp [cs₁', ConcState.setTask, List.getElem?_set_ne (Ne.symm hCtx.idNe)])
    have hB1 := step_alloc_env_bound hInv₀ (hStep1 cs₀ rfl)
    have hB2 := step_alloc_env_bound hInv₀ hS2
    have hRen := swap_alloc_alloc_state hInv₀ hDisj.tid_ne hCtx.tid1Lt hDisj.tid2_old
      dims₁ dims₂ es₁ es₂ stg₁ stg₂ sym₁ sym₂ body₁ body₂ env₁ env₂ k₁ k₂ hB1 hB2
    set N := cs₀.shared.heap.allocs.length
    refine ⟨⟨IdPerm.swap ⟨N⟩ ⟨N + 1⟩, IdPerm.refl _, cs₁', _, hS2, hS1, ?_, ?_, ?_, fun _ _ => rfl, fun _ _ => rfl, ?_⟩⟩
    · simpa [cs₁', ts₂', ConcState.setTask, Heap.alloc] using hRen
    · intro id hGe
      simp only [Heap.alloc, List.length_append, List.length_singleton] at hGe
      exact IdPerm.swap_outside (fun h => by rw [h] at hGe; dsimp only at hGe; omega)
        (fun h => by rw [h] at hGe; dsimp only at hGe; omega)
    · intro id hLt
      exact IdPerm.swap_outside (fun h => by rw [h] at hLt; dsimp only at hLt; omega)
        (fun h => by rw [h] at hLt; dsimp only at hLt; omega)
    · intro t _; simp [cs₁', ConcState.setTask]
  | spawn env k sym body iters hP2 hEq2 _ hStep2 =>
    subst hP2 hEq2
    let cs₁' := spawnParallelLoop cs₀ cs₀.shared tid₂ env k sym body iters
    have hS2 := hStep2 cs₀ hCtx.at2_0
    have hS1 := hStep1 cs₁' (spawnParallelLoop_getElem?_old _ _ hCtx.idNe hCtx.tid1Lt _ _ _ _ _)
    have hComm : { cs₁'.setTask tid₁ ts₁' with shared := { cs₁'.shared with heap := (cs₀.shared.heap.alloc dims₁ es₁ stg₁).2.2 } } =
        spawnParallelLoop
          { cs₀.setTask tid₁ ts₁' with shared := { cs₀.shared with heap := (cs₀.shared.heap.alloc dims₁ es₁ stg₁).2.2 } }
          { cs₀.shared with heap := (cs₀.shared.heap.alloc dims₁ es₁ stg₁).2.2 } tid₂ env k sym body iters := by
      have h := spawnParallelLoop_setTask_comm cs₀ { cs₀.shared with heap := (cs₀.shared.heap.alloc dims₁ es₁ stg₁).2.2 }
        (Ne.symm hDisj.tid_ne) hCtx.tid1Lt env k sym body iters ts₁'
      simpa [cs₁', ts₁', spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask] using h
    exact swapResult_refl_noSpawn1 hS2 (by simpa [cs₁', ts₁'] using hComm ▸ hS1) (by simp [ConcState.setTask])
      (by simp [spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask])
  | sem _ ts₂' hP2 _ hSem2 hEq2 _ _ _ _ hStep2 =>
    subst hP2
    let cs₁' : ConcState := { cs₀.setTask tid₂ ts₂' with shared := { cs₀.shared with sems := cs₂.shared.sems } }
    have hS2 := hStep2 cs₀ cs₂.shared.sems hCtx.at2_0 hSem2
    have hS1 := hStep1 cs₁' (by simp [cs₁', ConcState.setTask, List.getElem?_set_ne (Ne.symm hCtx.idNe)])
    have hComm : { cs₁'.setTask tid₁ ts₁' with shared := { cs₁'.shared with heap := (cs₀.shared.heap.alloc dims₁ es₁ stg₁).2.2 } } = cs₂ := by
      rw [hEq2]; simp [cs₁', ts₁', ConcState.setTask, List.set_comm _ _ hCtx.idNe]
    exact swapResult_refl_noSpawn1 hS2 (by simpa [cs₁', ts₁'] using hComm ▸ hS1) (by simp [ConcState.setTask])
      (by rw [hEq2]; simp [ConcState.setTask])
  | heapRW _ ts₂' hP2 hHS2 hH2 hEq2 _ _ _ hStep2 =>
    subst hP2
    obtain ⟨h₁', hH2', hAlEq⟩ := heapStepSound_commute_alloc_rl hHS2 hDisj.l2_old dims₁ es₁ stg₁ hH2
    let cs₁' : ConcState := { cs₀.setTask tid₂ ts₂' with shared := { cs₀.shared with heap := h₁' } }
    have hS2 := hStep2 cs₀ h₁' hCtx.at2_0 hH2'
    have hS1 := hStep1 cs₁' (by simp [cs₁', ConcState.setTask, List.getElem?_set_ne (Ne.symm hCtx.idNe)])
    have hComm : { cs₁'.setTask tid₁
          (.running body₁ (env₁.set sym₁ (.buf (h₁'.alloc dims₁ es₁ stg₁).2.1))
            (.freeOnExit (h₁'.alloc dims₁ es₁ stg₁).1 env₁ :: k₁))
        with shared := { cs₁'.shared with heap := (h₁'.alloc dims₁ es₁ stg₁).2.2 } } = cs₂ := by
      dsimp only [cs₁'] at hAlEq ⊢; rw [hAlEq, hEq2]; simp [ConcState.setTask, List.set_comm _ _ hCtx.idNe]
    exact swapResult_refl_noSpawn1 hS2 (hComm ▸ hS1) (by simp [ConcState.setTask])
      (by rw [hEq2]; simp [ConcState.setTask])

private theorem swap_spawn_left {opEnv : OpEnv} {tid₁ tid₂ : TaskId} {isPar₂ : Bool}
    {cs₀ cs₂ : ConcState} {fp₂ : StepFootprint}
    {env₁ : Env} {k₁ : List KontFrame} {sym₁ : Var} {body₁ : Stmt} {iters₁ : List Int}
    (hInv₀ : ConcStepInv cs₀)
    (hDisj : StepDisjoint cs₀ tid₁ tid₂ StepFootprint.empty fp₂)
    (hCtx : SwapCtx tid₁ tid₂ cs₀ (spawnParallelLoop cs₀ cs₀.shared tid₁ env₁ k₁ sym₁ body₁ iters₁)
      StepFootprint.empty fp₂)
    (hStep1 : ∀ csB : ConcState, csB.tasks[tid₁.id]? = cs₀.tasks[tid₁.id]? →
      NoFailStep opEnv tid₁ true csB (spawnParallelLoop csB csB.shared tid₁ env₁ k₁ sym₁ body₁ iters₁))
    (hK₂ : StepHasFootprint opEnv tid₂ isPar₂ (spawnParallelLoop cs₀ cs₀.shared tid₁ env₁ k₁ sym₁ body₁ iters₁) cs₂ fp₂) :
    SwapResult opEnv tid₁ tid₂ true isPar₂ cs₀ (spawnParallelLoop cs₀ cs₀.shared tid₁ env₁ k₁ sym₁ body₁ iters₁) cs₂ := by
  cases hK₂ with
  | pure ts₂' hP2 hEq2 _ _ _ _ hStep2 =>
    subst hP2 hEq2
    let cs₁' := cs₀.setTask tid₂ ts₂'
    have hS2 := hStep2 cs₀ hCtx.at2_0 hCtx.ch2_0
    have hS1 := hStep1 cs₁' (by simp [cs₁', ConcState.setTask, List.getElem?_set_ne (Ne.symm hCtx.idNe)])
    have hComm := (spawnParallelLoop_setTask_comm cs₀ cs₀.shared hDisj.tid_ne hDisj.tid2_old env₁ k₁ sym₁ body₁ iters₁ ts₂').symm
    exact swapResult_refl_noSpawn2 hS2 (hComm ▸ hS1) (by simp [ConcState.setTask]) (by simp [ConcState.setTask])
  | free fid₂ ts₂' hP2 hEq2 _ hStep2 =>
    subst hP2 hEq2
    let cs₁' := (cs₀.setTask tid₂ ts₂').freeOnShared fid₂
    have hS2 := hStep2 cs₀ hCtx.at2_0
    have hS1 := hStep1 cs₁' (by simp [cs₁', ConcState.freeOnShared, ConcState.setTask, List.getElem?_set_ne (Ne.symm hCtx.idNe)])
    have hComm : spawnParallelLoop cs₁' cs₁'.shared tid₁ env₁ k₁ sym₁ body₁ iters₁ =
        ((spawnParallelLoop cs₀ cs₀.shared tid₁ env₁ k₁ sym₁ body₁ iters₁).setTask tid₂ ts₂').freeOnShared fid₂ := by
      have h := (spawnParallelLoop_setTask_comm cs₀ cs₁'.shared hDisj.tid_ne hDisj.tid2_old env₁ k₁ sym₁ body₁ iters₁ ts₂').symm
      simpa [cs₁', ConcState.freeOnShared, spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask] using h
    exact swapResult_refl_noSpawn2 hS2 (hComm ▸ hS1)
      (by simp [ConcState.freeOnShared, ConcState.setTask]) (by simp [ConcState.freeOnShared, ConcState.setTask])
  | alloc dims₂ es₂ stg₂ sym₂ body₂ env₂ k₂ hP2 hEq2 _ hStep2 =>
    subst hP2 hEq2
    let ts₂' := TaskStatus.running body₂ (env₂.set sym₂ (.buf (cs₀.shared.heap.alloc dims₂ es₂ stg₂).2.1))
      (.freeOnExit (cs₀.shared.heap.alloc dims₂ es₂ stg₂).1 env₂ :: k₂)
    let cs₁' : ConcState := { cs₀.setTask tid₂ ts₂' with shared := { cs₀.shared with heap := (cs₀.shared.heap.alloc dims₂ es₂ stg₂).2.2 } }
    have hS2 := hStep2 cs₀ hCtx.at2_0
    have hS1 := hStep1 cs₁' (by simp [cs₁', ConcState.setTask, List.getElem?_set_ne (Ne.symm hCtx.idNe)])
    have hComm : spawnParallelLoop cs₁' cs₁'.shared tid₁ env₁ k₁ sym₁ body₁ iters₁ =
        { (spawnParallelLoop cs₀ cs₀.shared tid₁ env₁ k₁ sym₁ body₁ iters₁).setTask tid₂ ts₂' with shared := cs₁'.shared } := by
      have h := (spawnParallelLoop_setTask_comm cs₀ cs₁'.shared hDisj.tid_ne hDisj.tid2_old env₁ k₁ sym₁ body₁ iters₁ ts₂').symm
      simpa [cs₁', ts₂', spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask] using h
    exact swapResult_refl_noSpawn2 hS2 (by simpa [cs₁', ts₂'] using hComm ▸ hS1)
      (by simp [ConcState.setTask]) (by simp [ConcState.setTask])
  | spawn env₂ k₂ sym₂ body₂ iters₂ hP2 hEq2 _ hStep2 =>
    subst hP2 hEq2
    let cs₁' := spawnParallelLoop cs₀ cs₀.shared tid₂ env₂ k₂ sym₂ body₂ iters₂
    have hS2 := hStep2 cs₀ hCtx.at2_0
    have hS1 := hStep1 cs₁' (spawnParallelLoop_getElem?_old _ _ hCtx.idNe hCtx.tid1Lt _ _ _ _ _)
    have hB1 := step_spawn_kont_bound hInv₀ (hStep1 cs₀ rfl)
    have hB2 := step_spawn_kont_bound hInv₀ hS2
    have hRen := swap_spawn_spawn_state hInv₀ hDisj.tid_ne hCtx.tid1Lt hDisj.tid2_old
      env₁ env₂ k₁ k₂ sym₁ sym₂ body₁ body₂ iters₁ iters₂ hB1 hB2
    set T := cs₀.tasks.length
    set m₁ := iters₁.length
    set m₂ := iters₂.length
    refine ⟨⟨IdPerm.refl _, IdPerm.taskBlockSwap T m₁ m₂, cs₁', _, hS2, hS1, hRen, fun _ _ => rfl, fun _ _ => rfl, ?_, ?_, ?_⟩⟩
    · intro t hGe
      simp only [spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask, List.length_set, List.length_append, List.length_map] at hGe
      cases t with | mk tid =>
      dsimp only at hGe
      simp only [IdPerm.taskBlockSwap, IdPerm.natBlockSwap, TaskId.mk.injEq]
      have h1 : ¬ (T ≤ tid ∧ tid < T + m₁) := by omega
      have h2 : ¬ (T + m₁ ≤ tid ∧ tid < T + m₁ + m₂) := by omega
      simp [h1, h2]
    · intro t hLt; exact IdPerm.taskBlockSwap_lt hLt
    · intro t _; simp only [cs₁', spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask,
        List.length_set, List.length_append, List.length_map, IdPerm.taskBlockSwap, IdPerm.natBlockSwap]
      constructor
      · rintro ⟨hA, hB⟩
        have h1 : T ≤ t.id ∧ t.id < T + m₁ := ⟨hA, hB⟩
        simp only [h1, and_self, ↓reduceIte]; omega
      · rintro ⟨hA, hB⟩
        have h1 : ¬ (T ≤ t.id ∧ t.id < T + m₁) := by omega
        have h2 : T + m₁ ≤ t.id ∧ t.id < T + m₁ + m₂ := ⟨hA, hB⟩
        simp only [h1, h2, and_self, ↓reduceIte]; omega
  | sem _ ts₂' hP2 _ hSem2 hEq2 _ _ _ _ hStep2 =>
    subst hP2
    let cs₁' : ConcState := { cs₀.setTask tid₂ ts₂' with shared := { cs₀.shared with sems := cs₂.shared.sems } }
    have hS2 := hStep2 cs₀ cs₂.shared.sems hCtx.at2_0 hSem2
    have hS1 := hStep1 cs₁' (by simp [cs₁', ConcState.setTask, List.getElem?_set_ne (Ne.symm hCtx.idNe)])
    have hComm : spawnParallelLoop cs₁' cs₁'.shared tid₁ env₁ k₁ sym₁ body₁ iters₁ = cs₂ := by
      have h := (spawnParallelLoop_setTask_comm cs₀ cs₁'.shared hDisj.tid_ne hDisj.tid2_old env₁ k₁ sym₁ body₁ iters₁ ts₂').symm
      rw [hEq2]; simpa [cs₁', spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask] using h
    exact swapResult_refl_noSpawn2 hS2 (hComm ▸ hS1) (by rw [hEq2]; simp [ConcState.setTask]) (by simp [ConcState.setTask])
  | heapRW _ ts₂' hP2 _ hH2 hEq2 _ _ _ hStep2 =>
    subst hP2
    let cs₁' : ConcState := { cs₀.setTask tid₂ ts₂' with shared := { cs₀.shared with heap := cs₂.shared.heap } }
    have hS2 := hStep2 cs₀ cs₂.shared.heap hCtx.at2_0 hH2
    have hS1 := hStep1 cs₁' (by simp [cs₁', ConcState.setTask, List.getElem?_set_ne (Ne.symm hCtx.idNe)])
    have hComm : spawnParallelLoop cs₁' cs₁'.shared tid₁ env₁ k₁ sym₁ body₁ iters₁ = cs₂ := by
      have h := (spawnParallelLoop_setTask_comm cs₀ cs₁'.shared hDisj.tid_ne hDisj.tid2_old env₁ k₁ sym₁ body₁ iters₁ ts₂').symm
      rw [hEq2]; simpa [cs₁', spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask] using h
    exact swapResult_refl_noSpawn2 hS2 (hComm ▸ hS1) (by rw [hEq2]; simp [ConcState.setTask]) (by simp [ConcState.setTask])

private theorem swap_sem_left {opEnv : OpEnv} {tid₁ tid₂ : TaskId} {isPar₂ : Bool}
    {cs₀ cs₁ cs₂ : ConcState} {fp₁ fp₂ : StepFootprint}
    {semStep1 : Semaphores → Semaphores → Prop} {ts₁' : TaskStatus}
    (hDisj : StepDisjoint cs₀ tid₁ tid₂ fp₁ fp₂)
    (hCtx : SwapCtx tid₁ tid₂ cs₀ cs₁ fp₁ fp₂)
    (hSS1 : SemStepSound semStep1 (fun p => p ∈ fp₁.semPtrs))
    (hSem1 : semStep1 cs₀.shared.sems cs₁.shared.sems)
    (hEq1 : cs₁ = { cs₀.setTask tid₁ ts₁' with shared := { cs₀.shared with sems := cs₁.shared.sems } })
    (hStep1 : ∀ (csB : ConcState) (s' : Semaphores),
      csB.tasks[tid₁.id]? = cs₀.tasks[tid₁.id]? → semStep1 csB.shared.sems s' →
      NoFailStep opEnv tid₁ false csB { csB.setTask tid₁ ts₁' with shared := { csB.shared with sems := s' } })
    (hK₂ : StepHasFootprint opEnv tid₂ isPar₂ cs₁ cs₂ fp₂) :
    SwapResult opEnv tid₁ tid₂ false isPar₂ cs₀ cs₁ cs₂ := by
  have hEq1Sh : cs₁.shared.heap = cs₀.shared.heap := by rw [hEq1]
  have hLen1T : cs₁.tasks.length = cs₀.tasks.length := by rw [hEq1]; simp [ConcState.setTask]
  cases hK₂ with
  | pure ts₂' hP2 hEq2 _ _ _ _ hStep2 =>
    subst hP2 hEq2
    let cs₁' := cs₀.setTask tid₂ ts₂'
    have hS2 := hStep2 cs₀ hCtx.at2_0 hCtx.ch2_0
    have hS1 := hStep1 cs₁' cs₁.shared.sems (by simp [cs₁', ConcState.setTask, List.getElem?_set_ne (Ne.symm hCtx.idNe)]) hSem1
    have hComm : { cs₁'.setTask tid₁ ts₁' with shared := { cs₁'.shared with sems := cs₁.shared.sems } } = cs₁.setTask tid₂ ts₂' := by
      rw [hEq1]; simp [cs₁', ConcState.setTask, List.set_comm _ _ hCtx.idNe]
    exact swapResult_refl_noSpawn1 hS2 (hComm ▸ hS1) hLen1T (by rw [hEq1]; simp [ConcState.setTask])
  | free fid₂ ts₂' hP2 hEq2 _ hStep2 =>
    subst hP2 hEq2
    let cs₁' := (cs₀.setTask tid₂ ts₂').freeOnShared fid₂
    have hS2 := hStep2 cs₀ hCtx.at2_0
    have hS1 := hStep1 cs₁' cs₁.shared.sems (by simp [cs₁', ConcState.freeOnShared, ConcState.setTask, List.getElem?_set_ne (Ne.symm hCtx.idNe)]) hSem1
    have hComm : { cs₁'.setTask tid₁ ts₁' with shared := { cs₁'.shared with sems := cs₁.shared.sems } } =
        (cs₁.setTask tid₂ ts₂').freeOnShared fid₂ := by
      rw [hEq1]; simp [cs₁', ConcState.freeOnShared, ConcState.setTask, List.set_comm _ _ hCtx.idNe]
    exact swapResult_refl_noSpawn1 hS2 (hComm ▸ hS1) hLen1T
      (by rw [hEq1]; simp [ConcState.freeOnShared, ConcState.setTask])
  | alloc dims₂ es₂ stg₂ sym₂ body₂ env₂ k₂ hP2 hEq2 _ hStep2 =>
    subst hP2 hEq2
    let ts₂' := TaskStatus.running body₂ (env₂.set sym₂ (.buf (cs₀.shared.heap.alloc dims₂ es₂ stg₂).2.1))
      (.freeOnExit (cs₀.shared.heap.alloc dims₂ es₂ stg₂).1 env₂ :: k₂)
    let cs₁' : ConcState := { cs₀.setTask tid₂ ts₂' with shared := { cs₀.shared with heap := (cs₀.shared.heap.alloc dims₂ es₂ stg₂).2.2 } }
    have hS2 := hStep2 cs₀ hCtx.at2_0
    have hS1 := hStep1 cs₁' cs₁.shared.sems (by simp [cs₁', ConcState.setTask, List.getElem?_set_ne (Ne.symm hCtx.idNe)]) hSem1
    have hComm : { cs₁'.setTask tid₁ ts₁' with shared := { cs₁'.shared with sems := cs₁.shared.sems } } =
        { cs₁.setTask tid₂ (.running body₂ (env₂.set sym₂ (.buf (cs₁.shared.heap.alloc dims₂ es₂ stg₂).2.1))
            (.freeOnExit (cs₁.shared.heap.alloc dims₂ es₂ stg₂).1 env₂ :: k₂))
          with shared := { cs₁.shared with heap := (cs₁.shared.heap.alloc dims₂ es₂ stg₂).2.2 } } := by
      rw [hEq1]; simp [cs₁', ts₂', ConcState.setTask, List.set_comm _ _ hCtx.idNe]
    exact swapResult_refl_noSpawn1 hS2 (hComm ▸ hS1) hLen1T (by rw [hEq1]; simp [ConcState.setTask])
  | spawn env₂ k₂ sym₂ body₂ iters₂ hP2 hEq2 _ hStep2 =>
    subst hP2 hEq2
    let cs₁' := spawnParallelLoop cs₀ cs₀.shared tid₂ env₂ k₂ sym₂ body₂ iters₂
    have hS2 := hStep2 cs₀ hCtx.at2_0
    have hS1 := hStep1 cs₁' cs₁.shared.sems (spawnParallelLoop_getElem?_old _ _ hCtx.idNe hCtx.tid1Lt _ _ _ _ _) hSem1
    have hComm : { cs₁'.setTask tid₁ ts₁' with shared := { cs₁'.shared with sems := cs₁.shared.sems } } =
        spawnParallelLoop cs₁ cs₁.shared tid₂ env₂ k₂ sym₂ body₂ iters₂ := by
      have h := spawnParallelLoop_setTask_comm cs₀ { cs₀.shared with sems := cs₁.shared.sems }
        (Ne.symm hDisj.tid_ne) hCtx.tid1Lt env₂ k₂ sym₂ body₂ iters₂ ts₁'
      rw [hEq1]; simpa [cs₁', spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask] using h
    exact swapResult_refl_noSpawn1 hS2 (hComm ▸ hS1) hLen1T
      (by rw [hEq1]; simp [spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask])
  | sem _ ts₂' hP2 hSS2 hSem2 hEq2 _ _ _ _ hStep2 =>
    subst hP2
    obtain ⟨s₁', hSem2', hSem1'⟩ := semStepSound_commute hSS1 hSS2 hDisj.sem_disj hSem1 hSem2
    let cs₁' : ConcState := { cs₀.setTask tid₂ ts₂' with shared := { cs₀.shared with sems := s₁' } }
    have hS2 := hStep2 cs₀ s₁' hCtx.at2_0 hSem2'
    have hS1 := hStep1 cs₁' cs₂.shared.sems (by simp [cs₁', ConcState.setTask, List.getElem?_set_ne (Ne.symm hCtx.idNe)]) hSem1'
    have hComm : { cs₁'.setTask tid₁ ts₁' with shared := { cs₁'.shared with sems := cs₂.shared.sems } } = cs₂ := by
      rw [hEq2, hEq1]; simp [cs₁', ConcState.setTask, List.set_comm _ _ hCtx.idNe]
    exact swapResult_refl_noSpawn1 hS2 (hComm ▸ hS1) hLen1T (by rw [hEq2, hEq1]; simp [ConcState.setTask])
  | heapRW _ ts₂' hP2 _ hH2 hEq2 _ _ _ hStep2 =>
    subst hP2
    let cs₁' : ConcState := { cs₀.setTask tid₂ ts₂' with shared := { cs₀.shared with heap := cs₂.shared.heap } }
    have hS2 := hStep2 cs₀ cs₂.shared.heap hCtx.at2_0 (hEq1Sh ▸ hH2)
    have hS1 := hStep1 cs₁' cs₁.shared.sems (by simp [cs₁', ConcState.setTask, List.getElem?_set_ne (Ne.symm hCtx.idNe)]) hSem1
    have hComm : { cs₁'.setTask tid₁ ts₁' with shared := { cs₁'.shared with sems := cs₁.shared.sems } } = cs₂ := by
      rw [hEq2, hEq1]; simp [cs₁', ConcState.setTask, List.set_comm _ _ hCtx.idNe]
    exact swapResult_refl_noSpawn1 hS2 (hComm ▸ hS1) hLen1T (by rw [hEq2, hEq1]; simp [ConcState.setTask])

private theorem swap_heapRW_left {opEnv : OpEnv} {tid₁ tid₂ : TaskId} {isPar₂ : Bool}
    {cs₀ cs₁ cs₂ : ConcState} {fp₁ fp₂ : StepFootprint}
    {hStep1Rel : Heap → Heap → Prop} {ts₁' : TaskStatus}
    (hDisj : StepDisjoint cs₀ tid₁ tid₂ fp₁ fp₂)
    (hCtx : SwapCtx tid₁ tid₂ cs₀ cs₁ fp₁ fp₂)
    (hHS1 : HeapStepSound hStep1Rel fp₁.R fp₁.W fp₁.L)
    (hH1 : hStep1Rel cs₀.shared.heap cs₁.shared.heap)
    (hEq1 : cs₁ = { cs₀.setTask tid₁ ts₁' with shared := { cs₀.shared with heap := cs₁.shared.heap } })
    (hStep1 : ∀ (csB : ConcState) (h' : Heap),
      csB.tasks[tid₁.id]? = cs₀.tasks[tid₁.id]? → hStep1Rel csB.shared.heap h' →
      NoFailStep opEnv tid₁ false csB { csB.setTask tid₁ ts₁' with shared := { csB.shared with heap := h' } })
    (hK₂ : StepHasFootprint opEnv tid₂ isPar₂ cs₁ cs₂ fp₂) :
    SwapResult opEnv tid₁ tid₂ false isPar₂ cs₀ cs₁ cs₂ := by
  have hEq1Sems : cs₁.shared.sems = cs₀.shared.sems := by rw [hEq1]
  have hLen1T : cs₁.tasks.length = cs₀.tasks.length := by rw [hEq1]; simp [ConcState.setTask]
  cases hK₂ with
  | pure ts₂' hP2 hEq2 _ _ _ _ hStep2 =>
    subst hP2 hEq2
    let cs₁' := cs₀.setTask tid₂ ts₂'
    have hS2 := hStep2 cs₀ hCtx.at2_0 hCtx.ch2_0
    have hS1 := hStep1 cs₁' cs₁.shared.heap (by simp [cs₁', ConcState.setTask, List.getElem?_set_ne (Ne.symm hCtx.idNe)]) hH1
    have hComm : { cs₁'.setTask tid₁ ts₁' with shared := { cs₁'.shared with heap := cs₁.shared.heap } } = cs₁.setTask tid₂ ts₂' := by
      rw [hEq1]; simp [cs₁', ConcState.setTask, List.set_comm _ _ hCtx.idNe]
    exact swapResult_refl_noSpawn1 hS2 (hComm ▸ hS1) hLen1T (by rw [hEq1]; simp [ConcState.setTask])
  | free fid₂ ts₂' hP2 hEq2 hFp2 hStep2 =>
    subst hP2 hEq2 hFp2
    let cs₁' := (cs₀.setTask tid₂ ts₂').freeOnShared fid₂
    have hS2 := hStep2 cs₀ hCtx.at2_0
    have hH1' := heapStepSound_commute_free_lr hHS1 (hDisj.free2_disj fid₂ rfl) hH1
    have hS1 := hStep1 cs₁' (cs₁.shared.heap.freeIfAlive fid₂)
      (by simp [cs₁', ConcState.freeOnShared, ConcState.setTask, List.getElem?_set_ne (Ne.symm hCtx.idNe)]) hH1'
    have hComm : { cs₁'.setTask tid₁ ts₁' with shared := { cs₁'.shared with heap := cs₁.shared.heap.freeIfAlive fid₂ } } =
        (cs₁.setTask tid₂ ts₂').freeOnShared fid₂ := by
      rw [hEq1]; simp [cs₁', ConcState.freeOnShared, ConcState.setTask, List.set_comm _ _ hCtx.idNe]
    exact swapResult_refl_noSpawn1 hS2 (hComm ▸ hS1) hLen1T
      (by rw [hEq1]; simp [ConcState.freeOnShared, ConcState.setTask])
  | alloc dims₂ es₂ stg₂ sym₂ body₂ env₂ k₂ hP2 hEq2 _ hStep2 =>
    subst hP2 hEq2
    let ts₂' := TaskStatus.running body₂ (env₂.set sym₂ (.buf (cs₀.shared.heap.alloc dims₂ es₂ stg₂).2.1))
      (.freeOnExit (cs₀.shared.heap.alloc dims₂ es₂ stg₂).1 env₂ :: k₂)
    let cs₁' : ConcState := { cs₀.setTask tid₂ ts₂' with shared := { cs₀.shared with heap := (cs₀.shared.heap.alloc dims₂ es₂ stg₂).2.2 } }
    have hS2 := hStep2 cs₀ hCtx.at2_0
    obtain ⟨hIdEq, hBufEq, hH1'⟩ := heapStepSound_commute_alloc_lr hHS1 hH1 hDisj.l1_old dims₂ es₂ stg₂
    have hLenEq : cs₁.shared.heap.allocs.length = cs₀.shared.heap.allocs.length := by
      simpa [Heap.alloc] using (congrArg AllocId.id hIdEq).symm
    have hS1 := hStep1 cs₁' (cs₁.shared.heap.alloc dims₂ es₂ stg₂).2.2
      (by simp [cs₁', ConcState.setTask, List.getElem?_set_ne (Ne.symm hCtx.idNe)]) hH1'
    have hComm : { cs₁'.setTask tid₁ ts₁' with shared := { cs₁'.shared with heap := (cs₁.shared.heap.alloc dims₂ es₂ stg₂).2.2 } } =
        { cs₁.setTask tid₂ (.running body₂ (env₂.set sym₂ (.buf (cs₁.shared.heap.alloc dims₂ es₂ stg₂).2.1))
            (.freeOnExit (cs₁.shared.heap.alloc dims₂ es₂ stg₂).1 env₂ :: k₂))
          with shared := { cs₁.shared with heap := (cs₁.shared.heap.alloc dims₂ es₂ stg₂).2.2 } } := by
      dsimp only [cs₁', ts₂', Heap.alloc]; rw [hLenEq, hEq1]; simp [ConcState.setTask, List.set_comm _ _ hCtx.idNe]
    exact swapResult_refl_noSpawn1 hS2 (hComm ▸ hS1) hLen1T (by rw [hEq1]; simp [ConcState.setTask])
  | spawn env₂ k₂ sym₂ body₂ iters₂ hP2 hEq2 _ hStep2 =>
    subst hP2 hEq2
    let cs₁' := spawnParallelLoop cs₀ cs₀.shared tid₂ env₂ k₂ sym₂ body₂ iters₂
    have hS2 := hStep2 cs₀ hCtx.at2_0
    have hS1 := hStep1 cs₁' cs₁.shared.heap (spawnParallelLoop_getElem?_old _ _ hCtx.idNe hCtx.tid1Lt _ _ _ _ _) hH1
    have hComm : { cs₁'.setTask tid₁ ts₁' with shared := { cs₁'.shared with heap := cs₁.shared.heap } } =
        spawnParallelLoop cs₁ cs₁.shared tid₂ env₂ k₂ sym₂ body₂ iters₂ := by
      have h := spawnParallelLoop_setTask_comm cs₀ { cs₀.shared with heap := cs₁.shared.heap }
        (Ne.symm hDisj.tid_ne) hCtx.tid1Lt env₂ k₂ sym₂ body₂ iters₂ ts₁'
      rw [hEq1]; simpa [cs₁', spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask] using h
    exact swapResult_refl_noSpawn1 hS2 (hComm ▸ hS1) hLen1T
      (by rw [hEq1]; simp [spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask])
  | sem _ ts₂' hP2 _ hSem2 hEq2 _ _ _ _ hStep2 =>
    subst hP2
    let cs₁' : ConcState := { cs₀.setTask tid₂ ts₂' with shared := { cs₀.shared with sems := cs₂.shared.sems } }
    have hS2 := hStep2 cs₀ cs₂.shared.sems hCtx.at2_0 (hEq1Sems ▸ hSem2)
    have hS1 := hStep1 cs₁' cs₁.shared.heap (by simp [cs₁', ConcState.setTask, List.getElem?_set_ne (Ne.symm hCtx.idNe)]) hH1
    have hComm : { cs₁'.setTask tid₁ ts₁' with shared := { cs₁'.shared with heap := cs₁.shared.heap } } = cs₂ := by
      rw [hEq2, hEq1]; simp [cs₁', ConcState.setTask, List.set_comm _ _ hCtx.idNe]
    exact swapResult_refl_noSpawn1 hS2 (hComm ▸ hS1) hLen1T (by rw [hEq2, hEq1]; simp [ConcState.setTask])
  | heapRW _ ts₂' hP2 hHS2 hH2 hEq2 _ _ _ hStep2 =>
    subst hP2
    obtain ⟨h₁', hH2', hH1'⟩ := heapStepSound_commute hHS1 hHS2 hDisj.rw_disj1 hDisj.rw_disj2 hH1 hH2
    let cs₁' : ConcState := { cs₀.setTask tid₂ ts₂' with shared := { cs₀.shared with heap := h₁' } }
    have hS2 := hStep2 cs₀ h₁' hCtx.at2_0 hH2'
    have hS1 := hStep1 cs₁' cs₂.shared.heap (by simp [cs₁', ConcState.setTask, List.getElem?_set_ne (Ne.symm hCtx.idNe)]) hH1'
    have hComm : { cs₁'.setTask tid₁ ts₁' with shared := { cs₁'.shared with heap := cs₂.shared.heap } } = cs₂ := by
      rw [hEq2, hEq1]; simp [cs₁', ConcState.setTask, List.set_comm _ _ hCtx.idNe]
    exact swapResult_refl_noSpawn1 hS2 (hComm ▸ hS1) hLen1T (by rw [hEq2, hEq1]; simp [ConcState.setTask])

/-! ### Main Adjacent-Step Commutation Theorem -/

/-- Adjacent-step commutation theorem: any two adjacent disjoint `NoFailStep`s swap cleanly up to
    a local `(πA, πT)` permutation (`IdPerm.refl`, `IdPerm.swap`, or `IdPerm.taskBlockSwap`) that
    fixes all pre-existing `AllocId`s `< cs₀.shared.heap.allocs.length` and `TaskId`s `< cs₀.tasks.length`. -/
theorem swap_adjacent_steps {opEnv : OpEnv} {tid₁ tid₂ : TaskId} {isPar₁ isPar₂ : Bool}
    {cs₀ cs₁ cs₂ : ConcState} {fp₁ fp₂ : StepFootprint}
    (hInv₀ : ConcStepInv cs₀)
    (hK₁ : StepHasFootprint opEnv tid₁ isPar₁ cs₀ cs₁ fp₁)
    (hK₂ : StepHasFootprint opEnv tid₂ isPar₂ cs₁ cs₂ fp₂)
    (hDisj : StepDisjoint cs₀ tid₁ tid₂ fp₁ fp₂) :
    SwapResult opEnv tid₁ tid₂ isPar₁ isPar₂ cs₀ cs₁ cs₂ := by
  have hIdNe : tid₁.id ≠ tid₂.id := fun h => hDisj.tid_ne (by cases tid₁; cases tid₂; simp_all)
  have hTid1Lt : tid₁.id < cs₀.tasks.length := by
    cases hK₁ with
    | pure _ _ _ _ _ _ _ hS => exact noFailStep_tid_lt (hS cs₀ rfl (fun _ _ => ⟨rfl, rfl⟩))
    | free _ _ _ _ _ hS => exact noFailStep_tid_lt (hS cs₀ rfl)
    | alloc _ _ _ _ _ _ _ _ _ _ hS => exact noFailStep_tid_lt (hS cs₀ rfl)
    | spawn _ _ _ _ _ _ _ _ hS => exact noFailStep_tid_lt (hS cs₀ rfl)
    | sem _ _ _ _ hSem _ _ _ _ _ hS => exact noFailStep_tid_lt (hS cs₀ _ rfl hSem)
    | heapRW _ _ _ _ hH _ _ _ _ hS => exact noFailStep_tid_lt (hS cs₀ _ rfl hH)
  have hAt2_0 : cs₀.tasks[tid₂.id]? = cs₁.tasks[tid₂.id]? := by
    cases hK₁ with
    | pure _ _ hEq _ _ _ _ _ | free _ _ _ hEq _ _ | alloc _ _ _ _ _ _ _ _ hEq _ _ | sem _ _ _ _ _ hEq _ _ _ _ _ | heapRW _ _ _ _ _ hEq _ _ _ _ =>
      rw [hEq]; simp [ConcState.setTask, ConcState.freeOnShared, List.getElem?_set_ne hIdNe]
    | spawn _ _ _ _ _ _ hEq _ _ =>
      rw [hEq, spawnParallelLoop_getElem?_old _ _ (Ne.symm hIdNe) hDisj.tid2_old]
  have hCh2_0 : ∀ c ∈ fp₂.joinChildren,
      cs₀.isTaskDone c = cs₁.isTaskDone c ∧ cs₀.taskReturnCode? c = cs₁.taskReturnCode? c := by
    intro c hc
    have hNeC : c.id ≠ tid₁.id := fun h => hDisj.tid1_not_join2 (by
      have : tid₁ = c := by cases tid₁; cases c; simp_all
      exact this ▸ hc)
    apply task_done_eq_of_getElem?_eq
    cases hK₁ with
    | pure _ _ hEq _ _ _ _ _ | free _ _ _ hEq _ _ | alloc _ _ _ _ _ _ _ _ hEq _ _ | sem _ _ _ _ _ hEq _ _ _ _ _ | heapRW _ _ _ _ _ hEq _ _ _ _ =>
      rw [hEq]; simp [ConcState.setTask, ConcState.freeOnShared, List.getElem?_set_ne (Ne.symm hNeC)]
    | spawn _ _ _ _ _ _ hEq _ _ =>
      rw [hEq, spawnParallelLoop_getElem?_old _ _ hNeC (hDisj.join2_old c hc)]
  have hCh1_set : ∀ (ts₂ : TaskStatus) (sh : RuntimeState) (c : TaskId), c ∈ fp₁.joinChildren →
      ({ cs₀.setTask tid₂ ts₂ with shared := sh }).isTaskDone c = cs₀.isTaskDone c ∧
      ({ cs₀.setTask tid₂ ts₂ with shared := sh }).taskReturnCode? c = cs₀.taskReturnCode? c := by
    intro ts₂ sh c hc
    have hNeC : tid₂.id ≠ c.id := fun h => hDisj.tid2_not_join1 (by
      have : tid₂ = c := by cases tid₂; cases c; simp_all
      exact this ▸ hc)
    exact task_done_eq_of_getElem?_eq (by simp [ConcState.setTask, List.getElem?_set_ne hNeC])
  have hCh1_spawn : ∀ (env : Env) (k : List KontFrame) (sym : Var) (body : Stmt) (iters : List Int) (c : TaskId),
      c ∈ fp₁.joinChildren →
      (spawnParallelLoop cs₀ cs₀.shared tid₂ env k sym body iters).isTaskDone c = cs₀.isTaskDone c ∧
      (spawnParallelLoop cs₀ cs₀.shared tid₂ env k sym body iters).taskReturnCode? c = cs₀.taskReturnCode? c := by
    intro env k sym body iters c hc
    have hNeC : c.id ≠ tid₂.id := fun h => hDisj.tid2_not_join1 (by
      have : tid₂ = c := by cases tid₂; cases c; simp_all
      exact this ▸ hc)
    exact task_done_eq_of_getElem?_eq (spawnParallelLoop_getElem?_old _ _ hNeC (hDisj.join1_old c hc) _ _ _ _ _)
  let hCtx : SwapCtx tid₁ tid₂ cs₀ cs₁ fp₁ fp₂ := ⟨hIdNe, hTid1Lt, hAt2_0, hCh2_0, hCh1_set, hCh1_spawn⟩
  cases hK₁ with
  | pure _ hP1 hEq1 _ _ _ _ hStep1 => subst hP1 hEq1; exact swap_pure_left hDisj hCtx hStep1 hK₂
  | free _ _ hP1 hEq1 hFp1 hStep1 => subst hP1 hEq1 hFp1; exact swap_free_left hDisj hCtx hStep1 hK₂
  | alloc _ _ _ _ _ _ _ hP1 hEq1 hFp1 hStep1 => subst hP1 hEq1 hFp1; exact swap_alloc_left hInv₀ hDisj hCtx hStep1 hK₂
  | spawn _ _ _ _ _ hP1 hEq1 hFp1 hStep1 => subst hP1 hEq1 hFp1; exact swap_spawn_left hInv₀ hDisj hCtx hStep1 hK₂
  | sem _ _ hP1 hSS1 hSem1 hEq1 _ _ _ _ hStep1 => subst hP1; exact swap_sem_left hDisj hCtx hSS1 hSem1 hEq1 hStep1 hK₂
  | heapRW _ _ hP1 hHS1 hH1 hEq1 _ _ _ hStep1 => subst hP1; exact swap_heapRW_left hDisj hCtx hHS1 hH1 hEq1 hStep1 hK₂

end Slinky.Builder
