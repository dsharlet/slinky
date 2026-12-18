/-
Worker-subtree embedding / dead-task shifting (`noFailTrace_embed`, `noFailTrace_embed_worker`,
`noFailTrace_shift_dead`) and zero-parallel-loop collapse to `EvalStmt (rtEnvSpec opEnv)`
(`singleTask_noFailTrace_to_evalStmt`).
-/

module

public import Slinky.Builder.Concurrency.Equiv

@[expose] public section

namespace Slinky.Builder

/-! ### Section 1: Worker-Subtree Embedding & Dead-Task Shifting -/

def shiftTid (T₁ T₂ : Nat) (t : TaskId) : TaskId := ⟨T₂ + (t.id - T₁)⟩

def shiftFrame (T₁ T₂ : Nat) : KontFrame → KontFrame
  | .joinLoop ch e => .joinLoop (ch.map (shiftTid T₁ T₂)) e
  | .joinAsync ch e => .joinAsync (shiftTid T₁ T₂ ch) e
  | f => f

def shiftTask (T₁ T₂ : Nat) : TaskStatus → TaskStatus
  | .running s e k => .running s e (k.map (shiftFrame T₁ T₂))
  | .returnOk k => .returnOk (k.map (shiftFrame T₁ T₂))
  | .unwindFail c k => .unwindFail c (k.map (shiftFrame T₁ T₂))
  | .done c => .done c

def KontChildrenGe (T₁ : Nat) (k : List KontFrame) : Prop :=
  ∀ ch sv, .joinLoop ch sv ∈ k → ∀ c ∈ ch, T₁ ≤ c.id

/-- Relation embedding an active worker subtree rooted at `wRoot` (plus newly spawned tasks `≥ T₁`)
    into task `0` of `cs₂` with outer continuation `kOuter` (and newly spawned tasks `≥ T₂`). -/
structure EmbedRel (wRoot : TaskId) (T₁ T₂ : Nat) (kOuter : List KontFrame)
    (stopAtReturnOk : Bool) (cs₁ cs₂ : ConcState) : Prop where
  shared_eq : cs₂.shared = cs₁.shared
  w_lt : wRoot.id < T₁
  t2_pos : 0 < T₂
  t1_le : T₁ ≤ cs₁.tasks.length
  len_eq : cs₂.tasks.length = T₂ + (cs₁.tasks.length - T₁)
  root_rel : match cs₁.tasks[wRoot.id]? with
    | some (.running s e k) =>
        KontChildrenGe T₁ k ∧ cs₂.tasks[0]? = some (.running s e (k.map (shiftFrame T₁ T₂) ++ kOuter))
    | some (.returnOk k) =>
        KontChildrenGe T₁ k ∧ cs₂.tasks[0]? = some (.returnOk (k.map (shiftFrame T₁ T₂) ++ kOuter))
    | some (.done c) =>
        cs₂.tasks[0]? = some (if stopAtReturnOk then .returnOk kOuter else .done c)
    | _ => False
  dead_mid : ∀ j, 1 ≤ j → j < T₂ → cs₂.tasks[j]? = some (.done 0)
  high_rel : ∀ d, d < cs₁.tasks.length - T₁ →
    cs₂.tasks[T₂ + d]? = (cs₁.tasks[T₁ + d]?).map (shiftTask T₁ T₂) ∧
    ∀ ts, cs₁.tasks[T₁ + d]? = some ts → KontChildrenGe T₁ ts.kontOf

private theorem embedRel_allDone {wRoot : TaskId} {T₁ T₂ : Nat} {kOuter : List KontFrame}
    {stop : Bool} {cs₁ cs₂ : ConcState} (hE : EmbedRel wRoot T₁ T₂ kOuter stop cs₁ cs₂)
    {ch : List TaskId} (hGe : ∀ c ∈ ch, T₁ ≤ c.id) :
    cs₂.allDone (ch.map (shiftTid T₁ T₂)) = cs₁.allDone ch := by
  unfold ConcState.allDone; rw [List.all_map]
  induction ch with
  | nil => rfl
  | cons c rest ih =>
    simp only [List.all_cons]
    have hcGe := hGe c List.mem_cons_self
    have hHd : cs₂.isTaskDone (shiftTid T₁ T₂ c) = cs₁.isTaskDone c := by
      unfold ConcState.isTaskDone shiftTid; dsimp only
      by_cases hLt : c.id < cs₁.tasks.length
      · have hd : c.id - T₁ < cs₁.tasks.length - T₁ := by omega
        have hEq := (hE.high_rel (c.id - T₁) hd).1
        rw [show T₁ + (c.id - T₁) = c.id by omega] at hEq; rw [hEq]
        cases cs₁.tasks[c.id]? with | none => rfl | some ts => cases ts <;> rfl
      · have := hE.t1_le; rw [List.getElem?_eq_none (by rw [hE.len_eq]; omega), List.getElem?_eq_none (by omega)]
    simp only [Function.comp_apply, hHd, ih (fun x hx => hGe x (List.mem_cons_of_mem _ hx))]

private theorem embedRel_firstFailureCode {wRoot : TaskId} {T₁ T₂ : Nat} {kOuter : List KontFrame}
    {stop : Bool} {cs₁ cs₂ : ConcState} (hE : EmbedRel wRoot T₁ T₂ kOuter stop cs₁ cs₂)
    {ch : List TaskId} (hGe : ∀ c ∈ ch, T₁ ≤ c.id) :
    cs₂.firstFailureCode (ch.map (shiftTid T₁ T₂)) = cs₁.firstFailureCode ch := by
  unfold ConcState.firstFailureCode; rw [List.foldl_map]
  suffices ∀ (xs : List TaskId) (acc : Int), (∀ c ∈ xs, T₁ ≤ c.id) →
      xs.foldl (fun a t => if a != 0 then a else match cs₂.taskReturnCode? (shiftTid T₁ T₂ t) with | some c => c | none => 0) acc =
      xs.foldl (fun a t => if a != 0 then a else match cs₁.taskReturnCode? t with | some c => c | none => 0) acc from
    this ch 0 hGe
  intro xs; induction xs with
  | nil => intro _ _; rfl
  | cons c rest ih =>
    intro acc hG; simp only [List.foldl_cons]
    have hcGe := hG c List.mem_cons_self
    have hRC : cs₂.taskReturnCode? (shiftTid T₁ T₂ c) = cs₁.taskReturnCode? c := by
      unfold ConcState.taskReturnCode? shiftTid; dsimp only
      by_cases hLt : c.id < cs₁.tasks.length
      · have hd : c.id - T₁ < cs₁.tasks.length - T₁ := by omega
        have hEq := (hE.high_rel (c.id - T₁) hd).1
        rw [show T₁ + (c.id - T₁) = c.id by omega] at hEq; rw [hEq]
        cases cs₁.tasks[c.id]? with | none => rfl | some ts => cases ts <;> rfl
      · have := hE.t1_le; rw [List.getElem?_eq_none (by rw [hE.len_eq]; omega), List.getElem?_eq_none (by omega)]
    rw [hRC]; exact ih _ (fun x hx => hG x (List.mem_cons_of_mem _ hx))

private theorem embedRel_setRoot {wRoot : TaskId} {T₁ T₂ : Nat} {kOuter : List KontFrame}
    {stop : Bool} {cs₁ cs₂ : ConcState} (hE : EmbedRel wRoot T₁ T₂ kOuter stop cs₁ cs₂)
    {ts₁ ts₂ : TaskStatus} {sh : RuntimeState}
    (hRoot : match ts₁ with
      | .running s e k => KontChildrenGe T₁ k ∧ ts₂ = .running s e (k.map (shiftFrame T₁ T₂) ++ kOuter)
      | .returnOk k => KontChildrenGe T₁ k ∧ ts₂ = .returnOk (k.map (shiftFrame T₁ T₂) ++ kOuter)
      | .done c => ts₂ = if stop then .returnOk kOuter else .done c
      | _ => False) :
    EmbedRel wRoot T₁ T₂ kOuter stop
      { cs₁.setTask wRoot ts₁ with shared := sh } { cs₂.setTask ⟨0⟩ ts₂ with shared := sh } where
  shared_eq := rfl
  w_lt := hE.w_lt
  t2_pos := hE.t2_pos
  t1_le := by simpa [ConcState.setTask] using hE.t1_le
  len_eq := by simpa [ConcState.setTask] using hE.len_eq
  root_rel := by
    simp only [ConcState.setTask, List.getElem?_set_self (Nat.lt_of_lt_of_le hE.w_lt hE.t1_le),
      List.getElem?_set_self (show 0 < cs₂.tasks.length by rw [hE.len_eq]; have := hE.t2_pos; omega)]
    cases ts₁ with
    | running _ _ _ | returnOk _ => exact ⟨hRoot.1, congrArg some hRoot.2⟩
    | done _ => exact congrArg some hRoot
    | unwindFail _ _ => exact hRoot
  dead_mid j hj1 hj2 := by
    simp only [ConcState.setTask, List.getElem?_set_ne (show (0 : Nat) ≠ j by omega)]
    exact hE.dead_mid j hj1 hj2
  high_rel d hd := by
    simp only [ConcState.setTask, List.length_set] at hd ⊢
    rw [List.getElem?_set_ne (show (0 : Nat) ≠ T₂ + d by have := hE.t2_pos; omega),
      List.getElem?_set_ne (show wRoot.id ≠ T₁ + d by have := hE.w_lt; omega)]
    exact hE.high_rel d hd

private theorem embedRel_setHigh {wRoot : TaskId} {T₁ T₂ : Nat} {kOuter : List KontFrame}
    {stop : Bool} {cs₁ cs₂ : ConcState} (hE : EmbedRel wRoot T₁ T₂ kOuter stop cs₁ cs₂)
    {tid : TaskId} (hGe : T₁ ≤ tid.id) (hLt : tid.id < cs₁.tasks.length)
    {ts₁ : TaskStatus} {sh : RuntimeState} (hCh : KontChildrenGe T₁ ts₁.kontOf) :
    EmbedRel wRoot T₁ T₂ kOuter stop
      { cs₁.setTask tid ts₁ with shared := sh }
      { cs₂.setTask (shiftTid T₁ T₂ tid) (shiftTask T₁ T₂ ts₁) with shared := sh } where
  shared_eq := rfl
  w_lt := hE.w_lt
  t2_pos := hE.t2_pos
  t1_le := by simpa [ConcState.setTask] using hE.t1_le
  len_eq := by simpa [ConcState.setTask] using hE.len_eq
  root_rel := by
    simp only [ConcState.setTask, shiftTid]
    rw [List.getElem?_set_ne (show tid.id ≠ wRoot.id by have := hE.w_lt; omega),
      List.getElem?_set_ne (show T₂ + (tid.id - T₁) ≠ 0 by have := hE.t2_pos; omega)]
    exact hE.root_rel
  dead_mid j hj1 hj2 := by
    simp only [ConcState.setTask, shiftTid, List.getElem?_set_ne (show T₂ + (tid.id - T₁) ≠ j by omega)]
    exact hE.dead_mid j hj1 hj2
  high_rel d hd := by
    simp only [ConcState.setTask, List.length_set, shiftTid] at hd ⊢
    by_cases hEq : d = tid.id - T₁
    · subst hEq
      have h1 : T₁ + (tid.id - T₁) = tid.id := by omega
      rw [h1, List.getElem?_set_self hLt, List.getElem?_set_self (by rw [hE.len_eq]; omega)]
      exact ⟨rfl, fun ts h => by cases h; exact hCh⟩
    · rw [List.getElem?_set_ne (show T₂ + (tid.id - T₁) ≠ T₂ + d by omega),
        List.getElem?_set_ne (show tid.id ≠ T₁ + d by omega)]
      exact hE.high_rel d hd

private theorem embedRel_step_one {opEnv : OpEnv} {wRoot : TaskId} {T₁ T₂ : Nat}
    {kOuter : List KontFrame} {stop : Bool} {tid : TaskId} {isPar : Bool}
    {cs₁ cs₁' cs₂ : ConcState}
    (hWf : ConcWf cs₁) (hE : EmbedRel wRoot T₁ T₂ kOuter stop cs₁ cs₂)
    (hDom : tid = wRoot ∨ T₁ ≤ tid.id)
    (hStop : stop = false → kOuter = [])
    (hStep : NoFailStep opEnv tid isPar cs₁ cs₁') :
    ∃ (steps₂ : List (TaskId × Bool)) (cs₂' : ConcState),
      NoFailTrace opEnv steps₂ cs₂ cs₂' ∧
      parCount steps₂ = (if isPar then 1 else 0) ∧
      EmbedRel wRoot T₁ T₂ kOuter stop cs₁' cs₂' := by
  have hWfAt : ∀ {ts}, cs₁.tasks[tid.id]? = some ts → ts.syncWellFormed = true :=
    fun hAt => hWf _ (List.mem_of_getElem? hAt)
  have hShEq := hE.shared_eq
  let tid₂ : TaskId := if tid == wRoot then ⟨0⟩ else shiftTid T₁ T₂ tid
  let kSuf : List KontFrame := if tid == wRoot then kOuter else []
  have hAtMap : ∀ {ts}, cs₁.tasks[tid.id]? = some ts →
      KontChildrenGe T₁ ts.kontOf ∧
      match ts with
      | .running s e k => cs₂.tasks[tid₂.id]? = some (.running s e (k.map (shiftFrame T₁ T₂) ++ kSuf))
      | .returnOk k => cs₂.tasks[tid₂.id]? = some (.returnOk (k.map (shiftFrame T₁ T₂) ++ kSuf))
      | _ => True := by
    intro ts hAt
    rcases hDom with rfl | hGe
    · have hR := hE.root_rel; rw [hAt] at hR
      simp only [tid₂, kSuf, beq_self_eq_true, ↓reduceIte]
      cases ts with
      | running _ _ _ => exact hR
      | returnOk _ => exact hR
      | done _ => exact ⟨(fun _ _ h => by cases h), trivial⟩
      | unwindFail _ _ => exact False.elim hR
    · have hNe : (tid == wRoot) = false := by
        simp only [beq_eq_false_iff_ne]; intro heq; subst heq; have := hE.w_lt; omega
      simp only [tid₂, kSuf, hNe, Bool.false_eq_true, ↓reduceIte, List.append_nil]
      have hLt := (List.getElem?_eq_some_iff.mp hAt).1
      have hd : tid.id - T₁ < cs₁.tasks.length - T₁ := by omega
      obtain ⟨hHigh, hCh⟩ := hE.high_rel (tid.id - T₁) hd
      rw [show T₁ + (tid.id - T₁) = tid.id by omega, hAt] at hHigh hCh
      refine ⟨hCh ts rfl, ?_⟩
      cases ts with
      | running _ _ _ | returnOk _ => simpa [shiftTask, shiftTid] using hHigh
      | done _ | unwindFail _ _ => trivial
  have hFinishRun : ∀ {s' : Stmt} {e' : Env} {k' : List KontFrame} {sh : RuntimeState},
      KontChildrenGe T₁ k' → tid.id < cs₁.tasks.length →
      EmbedRel wRoot T₁ T₂ kOuter stop
        { cs₁.setTask tid (.running s' e' k') with shared := sh }
        { cs₂.setTask tid₂ (.running s' e' (k'.map (shiftFrame T₁ T₂) ++ kSuf)) with shared := sh } := by
    intro s' e' k' sh hCh' hLt
    rcases hDom with rfl | hGe
    · simp only [tid₂, kSuf, beq_self_eq_true, ↓reduceIte]
      exact embedRel_setRoot hE (ts₁ := .running s' e' k') ⟨hCh', rfl⟩
    · have hNe : (tid == wRoot) = false := by
        simp only [beq_eq_false_iff_ne]; intro heq; subst heq; have := hE.w_lt; omega
      simp only [tid₂, kSuf, hNe, Bool.false_eq_true, ↓reduceIte, List.append_nil]
      exact embedRel_setHigh hE hGe hLt (ts₁ := .running s' e' k') hCh'
  have hFinishRetOk : ∀ {k' : List KontFrame} {sh : RuntimeState},
      KontChildrenGe T₁ k' → tid.id < cs₁.tasks.length →
      EmbedRel wRoot T₁ T₂ kOuter stop
        { cs₁.setTask tid (.returnOk k') with shared := sh }
        { cs₂.setTask tid₂ (.returnOk (k'.map (shiftFrame T₁ T₂) ++ kSuf)) with shared := sh } := by
    intro k' sh hCh' hLt
    rcases hDom with rfl | hGe
    · simp only [tid₂, kSuf, beq_self_eq_true, ↓reduceIte]
      exact embedRel_setRoot hE (ts₁ := .returnOk k') ⟨hCh', rfl⟩
    · have hNe : (tid == wRoot) = false := by
        simp only [beq_eq_false_iff_ne]; intro heq; subst heq; have := hE.w_lt; omega
      simp only [tid₂, kSuf, hNe, Bool.false_eq_true, ↓reduceIte, List.append_nil]
      exact embedRel_setHigh hE hGe hLt (ts₁ := .returnOk k') hCh'
  have hTail : ∀ {f : KontFrame} {k : List KontFrame}, KontChildrenGe T₁ (f :: k) → KontChildrenGe T₁ k :=
    fun h ch sv hm => h ch sv (List.mem_cons_of_mem _ hm)
  have hPushNonJoin : ∀ (f : KontFrame) {k : List KontFrame},
      (∀ ch sv, f ≠ .joinLoop ch sv) → KontChildrenGe T₁ k → KontChildrenGe T₁ (f :: k) := by
    intro f k hNe h ch sv hm
    exact (List.mem_cons.mp hm).elim (fun e => False.elim (hNe ch sv e.symm)) (h ch sv)
  cases hStep with
  | ret_done hAt =>
    obtain ⟨_, hAt2⟩ := hAtMap hAt
    rcases hDom with rfl | hGe
    · simp only [tid₂, kSuf, beq_self_eq_true, ↓reduceIte, List.map_nil, List.nil_append] at hAt2
      cases stop with
      | true =>
        refine ⟨[], cs₂, .nil _, rfl, ?_⟩
        refine ⟨hE.shared_eq, hE.w_lt, hE.t2_pos, by simpa [ConcState.setTask] using hE.t1_le,
          by simpa [ConcState.setTask] using hE.len_eq, ?_, hE.dead_mid, ?_⟩
        · simp only [ConcState.setTask, List.getElem?_set_self (List.getElem?_eq_some_iff.mp hAt).1]; exact hAt2
        · intro d hd; simp only [ConcState.setTask, List.length_set] at hd ⊢
          rw [List.getElem?_set_ne (show tid.id ≠ T₁ + d by have := hE.w_lt; omega)]; exact hE.high_rel d hd
      | false =>
        have hkE := hStop rfl; subst hkE
        exact ⟨[(⟨0⟩, false)], cs₂.setTask ⟨0⟩ (.done 0), .single (.ret_done hAt2), rfl,
          by simpa [ConcState.setTask, hShEq] using embedRel_setRoot hE (sh := cs₁.shared) (ts₁ := .done 0) (ts₂ := .done 0) rfl⟩
    · have hNe : (tid == wRoot) = false := by
        simp only [beq_eq_false_iff_ne]; intro heq; subst heq; have := hE.w_lt; omega
      simp only [tid₂, kSuf, hNe, Bool.false_eq_true, ↓reduceIte, List.map_nil, List.nil_append] at hAt2
      exact ⟨[(shiftTid T₁ T₂ tid, false)], cs₂.setTask (shiftTid T₁ T₂ tid) (.done 0),
        .single (.ret_done hAt2), rfl,
        by simpa [ConcState.setTask, hShEq, shiftTask] using
          embedRel_setHigh hE hGe (List.getElem?_eq_some_iff.mp hAt).1 (sh := cs₁.shared) (ts₁ := .done 0) (fun _ _ h => by cases h)⟩
  | ret_seq_nil hAt =>
    obtain ⟨hCh, hAt2⟩ := hAtMap hAt
    exact ⟨[(tid₂, false)], _, .single (.ret_seq_nil hAt2), rfl,
      by simpa [ConcState.setTask, hShEq] using
        hFinishRetOk (sh := cs₁.shared) (hTail hCh) (List.getElem?_eq_some_iff.mp hAt).1⟩
  | ret_seq_cons hAt =>
    obtain ⟨hCh, hAt2⟩ := hAtMap hAt
    exact ⟨[(tid₂, false)], _, .single (.ret_seq_cons hAt2), rfl,
      by simpa [ConcState.setTask, hShEq, shiftFrame] using
        hFinishRun (sh := cs₁.shared) (hPushNonJoin _ (by simp) (hTail hCh)) (List.getElem?_eq_some_iff.mp hAt).1⟩
  | ret_restoreEnv hAt =>
    obtain ⟨hCh, hAt2⟩ := hAtMap hAt
    exact ⟨[(tid₂, false)], _, .single (.ret_restoreEnv hAt2), rfl,
      by simpa [ConcState.setTask, hShEq] using
        hFinishRetOk (sh := cs₁.shared) (hTail hCh) (List.getElem?_eq_some_iff.mp hAt).1⟩
  | ret_freeOnExit hAt =>
    obtain ⟨hCh, hAt2⟩ := hAtMap hAt
    exact ⟨[(tid₂, false)], _, .single (.ret_freeOnExit hAt2), rfl, by
      simpa [ConcState.freeOnShared, ConcState.setTask, hShEq] using
        hFinishRetOk (sh := { cs₁.shared with heap := cs₁.shared.heap.freeIfAlive _ })
          (hTail hCh) (List.getElem?_eq_some_iff.mp hAt).1⟩
  | ret_loopNext_nil hAt =>
    obtain ⟨hCh, hAt2⟩ := hAtMap hAt
    exact ⟨[(tid₂, false)], _, .single (.ret_loopNext_nil hAt2), rfl,
      by simpa [ConcState.setTask, hShEq] using
        hFinishRetOk (sh := cs₁.shared) (hTail hCh) (List.getElem?_eq_some_iff.mp hAt).1⟩
  | ret_loopNext_cons hAt =>
    obtain ⟨hCh, hAt2⟩ := hAtMap hAt
    exact ⟨[(tid₂, false)], _, .single (.ret_loopNext_cons hAt2), rfl,
      by simpa [ConcState.setTask, hShEq, shiftFrame] using
        hFinishRun (sh := cs₁.shared) (hPushNonJoin _ (by simp) (hTail hCh)) (List.getElem?_eq_some_iff.mp hAt).1⟩
  | ret_joinLoop hAt hAll hFc =>
    obtain ⟨hCh, hAt2⟩ := hAtMap hAt
    have hGeCh := hCh _ _ List.mem_cons_self
    exact ⟨[(tid₂, false)], _,
      .single (.ret_joinLoop hAt2 ((embedRel_allDone hE hGeCh).trans hAll) ((embedRel_firstFailureCode hE hGeCh).trans hFc)), rfl,
      by simpa [ConcState.setTask, hShEq] using
        hFinishRetOk (sh := cs₁.shared) (hTail hCh) (List.getElem?_eq_some_iff.mp hAt).1⟩
  | step_nop hAt =>
    obtain ⟨hCh, hAt2⟩ := hAtMap hAt
    exact ⟨[(tid₂, false)], _, .single (.step_nop hAt2), rfl,
      by simpa [ConcState.setTask, hShEq, TaskStatus.kontOf] using
        hFinishRetOk (sh := cs₁.shared) hCh (List.getElem?_eq_some_iff.mp hAt).1⟩
  | step_block hAt =>
    obtain ⟨hCh, hAt2⟩ := hAtMap hAt
    exact ⟨[(tid₂, false)], _, .single (.step_block hAt2), rfl,
      by simpa [ConcState.setTask, hShEq, shiftFrame, TaskStatus.kontOf] using
        hFinishRetOk (sh := cs₁.shared) (hPushNonJoin _ (by simp) hCh) (List.getElem?_eq_some_iff.mp hAt).1⟩
  | step_call_ok hAt hIn hOut hSc hOp hCb =>
    obtain ⟨hCh, hAt2⟩ := hAtMap hAt
    have hw := hWfAt hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    have hSc2 := (evalIntExprList_td opEnv.exprFns cs₂.isTaskDone cs₁.isTaskDone hw.1).trans (hShEq ▸ hSc)
    exact ⟨[(tid₂, false)], _, .single (.step_call_ok hAt2 hIn hOut hSc2 hOp hCb), rfl,
      hFinishRetOk hCh (List.getElem?_eq_some_iff.mp hAt).1⟩
  | step_copy hAt hSrc hDst hPad hCopy =>
    obtain ⟨hCh, hAt2⟩ := hAtMap hAt
    have hw := hWfAt hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    have hCopy2 := (execCopyStmt_td opEnv.exprFns cs₂.isTaskDone cs₁.isTaskDone hw.1).trans (hShEq ▸ hCopy)
    exact ⟨[(tid₂, false)], _, .single (.step_copy hAt2 hSrc hDst hPad hCopy2), rfl,
      hFinishRetOk hCh (List.getElem?_eq_some_iff.mp hAt).1⟩
  | step_let hAt hLets =>
    obtain ⟨hCh, hAt2⟩ := hAtMap hAt
    have hw := hWfAt hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    have hLets2 := (evalLetExprBindings_td opEnv.exprFns cs₂.isTaskDone cs₁.isTaskDone hw.1.1).trans (hShEq ▸ hLets)
    exact ⟨[(tid₂, false)], _, .single (.step_let hAt2 hLets2), rfl,
      by simpa [shiftFrame, TaskStatus.kontOf] using
        hFinishRun (hPushNonJoin _ (by simp) hCh) (List.getElem?_eq_some_iff.mp hAt).1⟩
  | step_loop_serial hAt hMw hBnd hStp hIt =>
    obtain ⟨hCh, hAt2⟩ := hAtMap hAt
    have hw := hWfAt hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    exact ⟨[(tid₂, false)], _, .single (.step_loop_serial hAt2
        ((evalIntExpr_td opEnv.exprFns cs₂.isTaskDone cs₁.isTaskDone hw.1.1.1.1).trans (hShEq ▸ hMw))
        ((evalIntervalExpr_td opEnv.exprFns cs₂.isTaskDone cs₁.isTaskDone hw.1.1.1.2).trans hBnd)
        ((evalOptIntExpr_td opEnv.exprFns cs₂.isTaskDone cs₁.isTaskDone hw.1.1.2).trans hStp) hIt), rfl,
      by simpa [shiftFrame, TaskStatus.kontOf] using
        hFinishRetOk (hPushNonJoin _ (by simp) hCh) (List.getElem?_eq_some_iff.mp hAt).1⟩
  | @step_loop_parallel _ _ env k sym mwE bounds stepE? body mw step iv iters sh₁ sh₂ sh₃ hAt hMw hBnd hStp hIt hMwGt hItGt =>
    obtain ⟨hCh, hAt2⟩ := hAtMap hAt
    have hw := hWfAt hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    have hT1Le := hE.t1_le; have hWLt := hE.w_lt; have hT2Pos := hE.t2_pos; have hLenEq := hE.len_eq
    refine ⟨[(tid₂, true)], spawnParallelLoop cs₂ sh₃ tid₂ env (k.map (shiftFrame T₁ T₂) ++ kSuf) sym body iters,
      .single (.step_loop_parallel hAt2
        ((evalIntExpr_td opEnv.exprFns cs₂.isTaskDone cs₁.isTaskDone hw.1.1.1.1).trans (hShEq ▸ hMw))
        ((evalIntervalExpr_td opEnv.exprFns cs₂.isTaskDone cs₁.isTaskDone hw.1.1.1.2).trans hBnd)
        ((evalOptIntExpr_td opEnv.exprFns cs₂.isTaskDone cs₁.isTaskDone hw.1.1.2).trans hStp) hIt hMwGt hItGt),
      rfl, ?_⟩
    have hChNew : KontChildrenGe T₁ (.joinLoop ((List.range iters.length).map fun j => ⟨cs₁.tasks.length + j⟩) env :: k) := by
      intro ch sv hm; rcases List.mem_cons.mp hm with hEq | hT
      · cases hEq; intro c hc; obtain ⟨j, _, rfl⟩ := List.mem_map.mp hc; dsimp only; omega
      · exact hCh ch sv hT
    have hChMap : ((List.range iters.length).map fun j => TaskId.mk (cs₂.tasks.length + j)) =
        ((List.range iters.length).map fun j => TaskId.mk (cs₁.tasks.length + j)).map (shiftTid T₁ T₂) := by
      rw [List.map_map]; apply List.map_congr_left; intro j _
      simp only [Function.comp_apply, shiftTid, hLenEq]; congr 1; omega
    have hLt := (List.getElem?_eq_some_iff.mp hAt).1
    refine ⟨rfl, hWLt, hT2Pos, by simp [spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask]; omega,
      by simp [spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask, hLenEq]; omega,
      ?_, ?_, ?_⟩
    · simp only [spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask, List.length_map]
      rcases hDom with rfl | hGe
      · simp only [tid₂, kSuf, beq_self_eq_true, ↓reduceIte]
        rw [List.getElem?_set_self (by simp; omega), List.getElem?_set_self (by simp [hLenEq]; omega)]
        exact ⟨hChNew, by simp [shiftFrame, hChMap]⟩
      · have hNe : (tid == wRoot) = false := by
          simp only [beq_eq_false_iff_ne]; intro heq; subst heq; omega
        simp only [tid₂, hNe, Bool.false_eq_true, ↓reduceIte, shiftTid]
        rw [List.getElem?_set_ne (show tid.id ≠ wRoot.id by omega),
          List.getElem?_set_ne (show T₂ + (tid.id - T₁) ≠ 0 by omega),
          List.getElem?_append_left (Nat.lt_of_lt_of_le hWLt hT1Le),
          List.getElem?_append_left (by rw [hLenEq]; omega)]
        exact hE.root_rel
    · intro j hj1 hj2; simp only [spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask]
      have hNeJ : tid₂.id ≠ j := by
        rcases hDom with rfl | hGe
        · simp [tid₂]; omega
        · have hNe : (tid == wRoot) = false := by
            simp only [beq_eq_false_iff_ne]; intro heq; subst heq; omega
          simp [tid₂, hNe, shiftTid]; omega
      rw [List.getElem?_set_ne hNeJ, List.getElem?_append_left (by rw [hLenEq]; omega)]
      exact hE.dead_mid j hj1 hj2
    · intro d hd
      simp only [spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask, List.length_set, List.length_append, List.length_map] at hd ⊢
      by_cases hOld : d < cs₁.tasks.length - T₁
      · by_cases hEq : T₁ + d = tid.id
        · have hGe : T₁ ≤ tid.id := by omega
          have hNe : (tid == wRoot) = false := by
            simp only [beq_eq_false_iff_ne]; intro heq; subst heq; omega
          have hTid2 : tid₂.id = T₂ + d := by simp [tid₂, hNe, shiftTid]; omega
          rw [hEq, hTid2, List.getElem?_set_self (by simp [hLenEq]; omega), List.getElem?_set_self (by simp; omega)]
          exact ⟨by simp [shiftTask, shiftFrame, kSuf, hNe, hChMap], fun _ h => by cases h; exact hChNew⟩
        · have hNe2 : tid₂.id ≠ T₂ + d := by
            rcases hDom with rfl | hGe
            · simp [tid₂]; omega
            · have hNe : (tid == wRoot) = false := by
                simp only [beq_eq_false_iff_ne]; intro heq; subst heq; omega
              simp [tid₂, hNe, shiftTid]; omega
          rw [List.getElem?_set_ne hNe2, List.getElem?_set_ne (Ne.symm hEq),
            List.getElem?_append_left (by rw [hLenEq]; omega), List.getElem?_append_left (by omega)]
          exact hE.high_rel d hOld
      · have hNe1 : tid.id ≠ T₁ + d := by omega
        have hNe2 : tid₂.id ≠ T₂ + d := by
          rcases hDom with rfl | hGe
          · simp [tid₂]; omega
          · have hNe : (tid == wRoot) = false := by
              simp only [beq_eq_false_iff_ne]; intro heq; subst heq; omega
            simp [tid₂, hNe, shiftTid]; omega
        rw [List.getElem?_set_ne hNe2, List.getElem?_set_ne hNe1,
          List.getElem?_append_right (by rw [hLenEq]; omega), List.getElem?_append_right (by omega)]
        have hIdxEq : T₂ + d - cs₂.tasks.length = T₁ + d - cs₁.tasks.length := by rw [hLenEq]; omega
        rw [hIdxEq, List.getElem?_map]
        cases iters[T₁ + d - cs₁.tasks.length]? with
        | none => exact ⟨rfl, fun _ h => by cases h⟩
        | some i => exact ⟨by simp [shiftTask], fun _ h => by cases h; exact fun _ _ hm => by cases hm⟩
  | step_allocate_ok hAt hEs hDs hGe hExt hAl =>
    obtain ⟨hCh, hAt2⟩ := hAtMap hAt
    have hw := hWfAt hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    exact ⟨[(tid₂, false)], _, .single (.step_allocate_ok hAt2
        ((evalIntExpr_td opEnv.exprFns cs₂.isTaskDone cs₁.isTaskDone hw.1.1.1).trans (hShEq ▸ hEs))
        ((evalDimExprs_td opEnv.exprFns cs₂.isTaskDone cs₁.isTaskDone hw.1.1.2).trans hDs) hGe hExt hAl), rfl,
      by simpa [shiftFrame, TaskStatus.kontOf] using
        hFinishRun (hPushNonJoin _ (by simp) hCh) (List.getElem?_eq_some_iff.mp hAt).1⟩
  | @step_makeBuffer_ok _ _ env k sym baseE? esE? dimExprs body elemSize baseVal? rawDims buf sh₁ sh₂ sh₃ hAt hEs hBase hDs hBld hVal =>
    obtain ⟨hCh, hAt2⟩ := hAtMap hAt
    have hw := hWfAt hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    have hBase2 : match (generalizing := false) baseE? with
        | none => baseVal? = none ∧ sh₂ = sh₁
        | some be => ∃ bv, evalExpr opEnv.exprFns cs₂.isTaskDone env sh₁ be = .ok (bv, sh₂) ∧ baseVal? = some bv := by
      cases baseE? with
      | none => exact hBase
      | some be =>
        obtain ⟨bv, hEv, hEq⟩ := hBase
        refine ⟨bv, ?_, hEq⟩
        rw [evalExpr_eq_evalPureExpr hw.1.1.1.1]
        rw [evalExpr_eq_evalPureExpr hw.1.1.1.1] at hEv; exact hEv
    exact ⟨[(tid₂, false)], _, .single (.step_makeBuffer_ok hAt2
        ((evalOptIntExpr_td opEnv.exprFns cs₂.isTaskDone cs₁.isTaskDone hw.1.1.1.2).trans (hShEq ▸ hEs))
        hBase2
        ((evalDimExprs_td opEnv.exprFns cs₂.isTaskDone cs₁.isTaskDone hw.1.1.2).trans hDs) hBld hVal), rfl,
      by simpa [shiftFrame, TaskStatus.kontOf] using
        hFinishRun (hPushNonJoin _ (by simp) hCh) (List.getElem?_eq_some_iff.mp hAt).1⟩
  | step_cloneBuffer hAt hLk =>
    obtain ⟨hCh, hAt2⟩ := hAtMap hAt
    exact ⟨[(tid₂, false)], _, .single (.step_cloneBuffer hAt2 hLk), rfl,
      by simpa [ConcState.setTask, hShEq, shiftFrame, TaskStatus.kontOf] using
        hFinishRun (sh := cs₁.shared) (hPushNonJoin _ (by simp) hCh) (List.getElem?_eq_some_iff.mp hAt).1⟩
  | step_cropBuffer hAt hLk hEv =>
    obtain ⟨hCh, hAt2⟩ := hAtMap hAt
    have hw := hWfAt hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    exact ⟨[(tid₂, false)], _, .single (.step_cropBuffer hAt2 hLk
        ((evalOptIntervalList_td opEnv.exprFns cs₂.isTaskDone cs₁.isTaskDone hw.1.1).trans (hShEq ▸ hEv))), rfl,
      by simpa [shiftFrame, TaskStatus.kontOf] using
        hFinishRun (hPushNonJoin _ (by simp) hCh) (List.getElem?_eq_some_iff.mp hAt).1⟩
  | step_cropDim hAt hLk hEv =>
    obtain ⟨hCh, hAt2⟩ := hAtMap hAt
    have hw := hWfAt hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    exact ⟨[(tid₂, false)], _, .single (.step_cropDim hAt2 hLk
        ((evalIntervalExprWithDefault_td opEnv.exprFns cs₂.isTaskDone cs₁.isTaskDone hw.1.1).trans (hShEq ▸ hEv))), rfl,
      by simpa [shiftFrame, TaskStatus.kontOf] using
        hFinishRun (hPushNonJoin _ (by simp) hCh) (List.getElem?_eq_some_iff.mp hAt).1⟩
  | step_sliceBuffer hAt hLk hEv =>
    obtain ⟨hCh, hAt2⟩ := hAtMap hAt
    have hw := hWfAt hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    have hEv2 := (evalOptIntExprList_td opEnv.exprFns cs₂.isTaskDone cs₁.isTaskDone hw.1.1).trans (hShEq ▸ hEv)
    exact ⟨[(tid₂, false)], _, .single (.step_sliceBuffer hAt2 hLk hEv2), rfl,
      by simpa [shiftFrame, TaskStatus.kontOf] using
        hFinishRun (hPushNonJoin _ (by simp) hCh) (List.getElem?_eq_some_iff.mp hAt).1⟩
  | step_sliceDim hAt hLk hEv =>
    obtain ⟨hCh, hAt2⟩ := hAtMap hAt
    have hw := hWfAt hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    exact ⟨[(tid₂, false)], _, .single (.step_sliceDim hAt2 hLk
        ((evalIntExpr_td opEnv.exprFns cs₂.isTaskDone cs₁.isTaskDone hw.1.1).trans (hShEq ▸ hEv))), rfl,
      by simpa [shiftFrame, TaskStatus.kontOf] using
        hFinishRun (hPushNonJoin _ (by simp) hCh) (List.getElem?_eq_some_iff.mp hAt).1⟩
  | step_transpose hAt hLk =>
    obtain ⟨hCh, hAt2⟩ := hAtMap hAt
    exact ⟨[(tid₂, false)], _, .single (.step_transpose hAt2 hLk), rfl,
      by simpa [ConcState.setTask, hShEq, shiftFrame, TaskStatus.kontOf] using
        hFinishRun (sh := cs₁.shared) (hPushNonJoin _ (by simp) hCh) (List.getElem?_eq_some_iff.mp hAt).1⟩
  | step_check_pass hAt hEv hTr =>
    obtain ⟨hCh, hAt2⟩ := hAtMap hAt
    have hw := hWfAt hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    exact ⟨[(tid₂, false)], _, .single (.step_check_pass hAt2
        ((evalSyncCheck_td opEnv.exprFns cs₂.isTaskDone cs₁.isTaskDone hw.1).trans (hShEq ▸ hEv)) hTr), rfl,
      hFinishRetOk hCh (List.getElem?_eq_some_iff.mp hAt).1⟩

/-- Multi-step embedding / dead-task shifting theorem: preserves `shared` and `parCount` exactly. -/
theorem noFailTrace_embed {opEnv : OpEnv} {wRoot : TaskId} {T₁ T₂ : Nat}
    {kOuter : List KontFrame} {stop : Bool} {steps : List (TaskId × Bool)}
    {cs₁ cs₁' cs₂ : ConcState}
    (hWf : ConcWf cs₁) (hE : EmbedRel wRoot T₁ T₂ kOuter stop cs₁ cs₂)
    (hDom : ∀ p ∈ steps, p.1 = wRoot ∨ T₁ ≤ p.1.id)
    (hStop : stop = false → kOuter = [])
    (hTr : NoFailTrace opEnv steps cs₁ cs₁') :
    ∃ (steps₂ : List (TaskId × Bool)) (cs₂' : ConcState),
      NoFailTrace opEnv steps₂ cs₂ cs₂' ∧
      parCount steps₂ = parCount steps ∧
      EmbedRel wRoot T₁ T₂ kOuter stop cs₁' cs₂' := by
  induction hTr generalizing cs₂ with
  | nil _ => exact ⟨[], cs₂, .nil _, rfl, hE⟩
  | @cons tid isPar csA csB csC rest hStep hRest ih =>
    obtain ⟨s2, cs2B, hTr2, hPc2, hEB⟩ := embedRel_step_one hWf hE
      (hDom (tid, isPar) List.mem_cons_self) hStop hStep
    obtain ⟨sRest, cs2C, hTrRest, hPcRest, hEC⟩ := ih (noFailStep_preserves_wf hWf hStep) hEB
      (fun p hp => hDom p (List.mem_cons_of_mem _ hp))
    refine ⟨s2 ++ sRest, cs2C, hTr2.append hTrRest, ?_, hEC⟩
    rw [parCount_append, hPc2, hPcRest]
    cases isPar with
    | true => simp [parCount]; omega
    | false => simp [parCount]

theorem noFailStep_tid_not_done {opEnv : OpEnv} {tid : TaskId} {isPar : Bool} {cs cs' : ConcState}
    (hSt : NoFailStep opEnv tid isPar cs cs') (c : Int) : cs.tasks[tid.id]? ≠ some (.done c) := by
  intro hDone
  cases hSt with
  | ret_done hAt | ret_seq_nil hAt | ret_seq_cons hAt | ret_restoreEnv hAt | ret_freeOnExit hAt
  | ret_loopNext_nil hAt | ret_loopNext_cons hAt | ret_joinLoop hAt _ _ | step_nop hAt | step_block hAt
  | step_call_ok hAt _ _ _ _ _ | step_copy hAt _ _ _ _ | step_let hAt _ | step_loop_serial hAt _ _ _ _
  | step_loop_parallel hAt _ _ _ _ _ _ | step_allocate_ok hAt _ _ _ _ _ | step_makeBuffer_ok hAt _ _ _ _ _
  | step_cloneBuffer hAt _ | step_cropBuffer hAt _ _ | step_cropDim hAt _ _
  | step_sliceBuffer hAt _ _ | step_sliceDim hAt _ _ | step_transpose hAt _ | step_check_pass hAt _ _ =>
    rw [hDone] at hAt; cases hAt

theorem noFailStep_other_task {opEnv : OpEnv} {tid : TaskId} {isPar : Bool} {cs cs' : ConcState}
    (hSt : NoFailStep opEnv tid isPar cs cs') {j : Nat} (hNe : j ≠ tid.id) (hLt : j < cs.tasks.length) :
    cs'.tasks[j]? = cs.tasks[j]? := by
  cases hSt <;>
    simp [ConcState.setTask, ConcState.freeOnShared, spawnParallelLoop, ConcState.spawnTasks,
      List.getElem?_set_ne (Ne.symm hNe), List.getElem?_append_left hLt]

def TaskNoJoin (ts : TaskStatus) : Prop :=
  ∀ f ∈ ts.kontOf, ∀ ch sv, f ≠ .joinLoop ch sv

/-- Every non-zero dead task (`1 ≤ j < T₁`) in `cs` can be replaced by any list of dead `.done 0`
    tasks (`1 ≤ j < T₂`) without changing `shared` or `parCount`, provided task `0` has no
    `joinLoop` frames. -/
theorem noFailTrace_shift_dead {opEnv : OpEnv} {steps : List (TaskId × Bool)}
    {cs₁ cs₁' cs₂ : ConcState}
    (hWf : ConcWf cs₁) (hSh : cs₂.shared = cs₁.shared)
    (hLen1 : 0 < cs₁.tasks.length) (hLen2 : 0 < cs₂.tasks.length)
    (hRoot1 : cs₁.tasks[0]? = cs₂.tasks[0]?)
    (hNoJoin0 : ∀ ts, cs₁.tasks[0]? = some ts → (∀ c k, ts ≠ .unwindFail c k) ∧ TaskNoJoin ts)
    (hDead1 : ∀ j, 1 ≤ j → j < cs₁.tasks.length → cs₁.tasks[j]? = some (.done 0))
    (hDead2 : ∀ j, 1 ≤ j → j < cs₂.tasks.length → cs₂.tasks[j]? = some (.done 0))
    (hTr : NoFailTrace opEnv steps cs₁ cs₁') :
    ∃ (steps₂ : List (TaskId × Bool)) (cs₂' : ConcState),
      NoFailTrace opEnv steps₂ cs₂ cs₂' ∧
      parCount steps₂ = parCount steps ∧
      cs₂'.shared = cs₁'.shared ∧
      ((∀ t ∈ cs₁'.tasks, t = .done 0) → cs₂'.tasks[0]? = some (.done 0) ∧ ∀ t ∈ cs₂'.tasks, t = .done 0) := by
  have hDom : ∀ {s : List (TaskId × Bool)} {csA csB : ConcState},
      NoFailTrace opEnv s csA csB →
      ConcWf csA →
      cs₁.tasks.length ≤ csA.tasks.length →
      (∀ j, 1 ≤ j → j < cs₁.tasks.length → csA.tasks[j]? = some (.done 0)) →
      ∀ p ∈ s, p.1 = ⟨0⟩ ∨ cs₁.tasks.length ≤ p.1.id := by
    intro s csA csB hT; induction hT with
    | nil _ => intro _ _ _ _ hm; cases hm
    | @cons tid isPar cA cB _ rest hSt _ ih =>
      intro hWfA hLA hDA p hp
      have hTidOk : tid = ⟨0⟩ ∨ cs₁.tasks.length ≤ tid.id := by
        by_cases h0 : tid.id = 0
        · left; cases tid; simp_all
        · by_cases hGe : cs₁.tasks.length ≤ tid.id
          · exact Or.inr hGe
          · exact False.elim (noFailStep_tid_not_done hSt 0 (hDA tid.id (by omega) (by omega)))
      rcases List.mem_cons.mp hp with rfl | hMem
      · exact hTidOk
      · apply ih (noFailStep_preserves_wf hWfA hSt)
        · have := (noFailStep_lengths hWfA hSt).2; omega
        · intro j hj1 hjLt
          have hNe : j ≠ tid.id := by
            rcases hTidOk with rfl | hG
            · show j ≠ 0; omega
            · omega
          rw [noFailStep_other_task hSt hNe (Nat.lt_of_lt_of_le hjLt hLA)]
          exact hDA j hj1 hjLt
        · exact hMem
  have hE0 : EmbedRel ⟨0⟩ cs₁.tasks.length cs₂.tasks.length [] false cs₁ cs₂ := by
    refine ⟨hSh, hLen1, hLen2, le_rfl, by simp, ?_, hDead2, fun d hd => by omega⟩
    cases h0 : cs₁.tasks[0]? with
    | none => exact absurd (List.getElem?_eq_none_iff.mp h0) (by omega)
    | some ts =>
      obtain ⟨hNoUnw, hNJ⟩ := hNoJoin0 ts h0
      have hWf0 := hWf ts (List.mem_of_getElem? h0)
      have hEq2 : cs₂.tasks[0]? = some ts := hRoot1.symm.trans h0
      have hMapId : ∀ (k : List KontFrame), k.all KontFrame.syncWellFormed = true →
          (∀ f ∈ k, ∀ ch sv, f ≠ .joinLoop ch sv) →
          k.map (shiftFrame cs₁.tasks.length cs₂.tasks.length) = k := by
        intro k hwK hnjK; induction k with
        | nil => rfl
        | cons f rest ihk =>
          simp only [List.all_cons, Bool.and_eq_true] at hwK
          have hRest := ihk hwK.2 (fun f' hf' => hnjK f' (List.mem_cons_of_mem _ hf'))
          simp only [List.map_cons, hRest]
          cases f with
          | seq _ _ | restoreEnv _ | freeOnExit _ _ | loopNext _ _ _ _ => rfl
          | joinLoop ch sv => exact False.elim (hnjK _ List.mem_cons_self ch sv rfl)
          | joinAsync _ _ => simp [KontFrame.syncWellFormed] at hwK
      have hChEmpty : ∀ (k : List KontFrame), (∀ f ∈ k, ∀ ch sv, f ≠ .joinLoop ch sv) →
          KontChildrenGe cs₁.tasks.length k :=
        fun k hnjK ch sv hm => False.elim (hnjK _ hm ch sv rfl)
      cases ts with
      | running s e k =>
        simp only [TaskStatus.syncWellFormed, Bool.and_eq_true] at hWf0
        exact ⟨hChEmpty k hNJ, by rw [hEq2, List.append_nil, hMapId k hWf0.2 hNJ]⟩
      | returnOk k =>
        simp only [TaskStatus.syncWellFormed] at hWf0
        exact ⟨hChEmpty k hNJ, by rw [hEq2, List.append_nil, hMapId k hWf0 hNJ]⟩
      | done c => exact hEq2
      | unwindFail c k => exact False.elim (hNoUnw c k rfl)
  obtain ⟨steps₂, cs₂', hTr2, hPc2, hE'⟩ := noFailTrace_embed hWf hE0 (hDom hTr hWf le_rfl hDead1) (fun _ => rfl) hTr
  refine ⟨steps₂, cs₂', hTr2, hPc2, hE'.shared_eq, fun hAll0 => ?_⟩
  have h0Done : cs₁'.tasks[0]? = some (.done 0) := by
    have h0Lt : 0 < cs₁'.tasks.length := Nat.lt_of_lt_of_le hLen1 hE'.t1_le
    rw [List.getElem?_eq_getElem h0Lt, hAll0 _ (List.getElem_mem h0Lt)]
  have hR' := hE'.root_rel; rw [h0Done] at hR'; dsimp only at hR'
  refine ⟨hR', fun t ht => ?_⟩
  obtain ⟨j, hj, rfl⟩ := List.getElem_of_mem ht
  have hAt : cs₂'.tasks[j]? = some (.done 0) := by
    by_cases hj0 : j = 0
    · subst hj0; exact hR'
    · by_cases hjMid : j < cs₂.tasks.length
      · exact hE'.dead_mid j (by omega) hjMid
      · have hd : j - cs₂.tasks.length < cs₁'.tasks.length - cs₁.tasks.length := by rw [hE'.len_eq] at hj; omega
        have hHi := (hE'.high_rel (j - cs₂.tasks.length) hd).1
        rw [show cs₂.tasks.length + (j - cs₂.tasks.length) = j by omega] at hHi
        have h1Lt : cs₁.tasks.length + (j - cs₂.tasks.length) < cs₁'.tasks.length := by omega
        rw [List.getElem?_eq_getElem h1Lt, hAll0 _ (List.getElem_mem h1Lt)] at hHi
        exact hHi
  rw [List.getElem?_eq_getElem hj, Option.some.injEq] at hAt; exact hAt

/-! ### Section 2: Zero-Parallel-Loop Collapse to Sequential `EvalStmt` -/

/-- Big-step continuation semantics for a single-task `NoFailTrace` with zero parallel loops. -/
def EvalKont (opEnv : OpEnv) : List KontFrame → RuntimeState → RuntimeState → Prop
  | [], st, stEnd => stEnd = st
  | .seq rest env :: k, st, stEnd =>
      ∃ st', EvalStmts (rtEnvSpec opEnv) env st rest (.ok st') ∧ EvalKont opEnv k st' stEnd
  | .restoreEnv _ :: k, st, stEnd => EvalKont opEnv k st stEnd
  | .freeOnExit id _ :: k, st, stEnd =>
      EvalKont opEnv k { st with heap := st.heap.freeIfAlive id } stEnd
  | .loopNext sym iters body env :: k, st, stEnd =>
      ∃ st', EvalLoopIters (rtEnvSpec opEnv) env st sym body iters (.ok st') ∧ EvalKont opEnv k st' stEnd
  | .joinLoop _ _ :: _, _, _ => False
  | .joinAsync _ _ :: _, _, _ => False

def EvalTask (opEnv : OpEnv) (ts : TaskStatus) (st stEnd : RuntimeState) : Prop :=
  match ts with
  | .running s env k => ∃ st', EvalStmt (rtEnvSpec opEnv) env st s (.ok st') ∧ EvalKont opEnv k st' stEnd
  | .returnOk k => EvalKont opEnv k st stEnd
  | .done 0 => stEnd = st
  | _ => False

private theorem noFailStep_singleton_back {opEnv : OpEnv} {tid : TaskId}
    {ts : TaskStatus} {st stEnd : RuntimeState} {cs' : ConcState}
    (hWf : ts.syncWellFormed = true) (hNoJ : TaskNoJoin ts)
    (hStep : NoFailStep opEnv tid false ⟨[ts], st⟩ cs') :
    ∃ ts' st', cs' = ⟨[ts'], st'⟩ ∧ ts'.syncWellFormed = true ∧ TaskNoJoin ts' ∧
      (EvalTask opEnv ts' st' stEnd → EvalTask opEnv ts st stEnd) := by
  have hTid0 : ∀ {x}, ([ts] : List TaskStatus)[tid.id]? = some x → tid = ⟨0⟩ ∧ x = ts := by
    intro x hAt; cases tid with | mk i =>
    cases i with
    | zero => simp only [List.getElem?_cons_zero, Option.some.injEq] at hAt; exact ⟨rfl, hAt.symm⟩
    | succ _ => simp at hAt
  have hNJ_tail : ∀ {f k}, TaskNoJoin (.returnOk (f :: k)) → ∀ ts', ts'.kontOf = k → TaskNoJoin ts' :=
    fun h ts' hk f' hf' => h f' (hk ▸ List.mem_cons_of_mem _ hf')
  have hNJ_push : ∀ {f : KontFrame} {k : List KontFrame},
      (∀ ch sv, f ≠ KontFrame.joinLoop ch sv) → (∀ f' ∈ k, ∀ ch sv, f' ≠ KontFrame.joinLoop ch sv) →
      ∀ f' ∈ (f :: k), ∀ ch sv, f' ≠ KontFrame.joinLoop ch sv :=
    fun hNe h f' hf' => (List.mem_cons.mp hf').elim (fun e ch sv => e ▸ hNe ch sv) (h f')
  have hWfConc : ConcWf ⟨[ts], st⟩ := fun t ht => by simp only [List.mem_singleton] at ht; subst ht; exact hWf
  have hWf' := noFailStep_preserves_wf hWfConc hStep
  have hOpSpec : ∀ {opId opSpec}, opEnv.ops opId = some opSpec → (rtEnvSpec opEnv).ops opId = some (cbSpec opSpec) :=
    fun h => by simp [rtEnvSpec, h]
  cases hStep with
  | ret_done hAt =>
    obtain ⟨rfl, rfl⟩ := hTid0 hAt
    exact ⟨.done 0, st, rfl, rfl, (fun _ h => by cases h), fun h => h⟩
  | ret_seq_nil hAt =>
    obtain ⟨rfl, rfl⟩ := hTid0 hAt
    refine ⟨_, st, rfl, hWf' _ List.mem_cons_self, hNJ_tail hNoJ _ rfl, fun h => ⟨st, .nil _ _, h⟩⟩
  | ret_seq_cons hAt =>
    obtain ⟨rfl, rfl⟩ := hTid0 hAt
    refine ⟨_, st, rfl, hWf' _ List.mem_cons_self, hNJ_push (by simp) (fun f hf => hNoJ f (List.mem_cons_of_mem _ hf)), ?_⟩
    rintro ⟨st₁, hS, st₂, hRest, hK⟩; exact ⟨st₂, .cons_ok hS hRest, hK⟩
  | ret_restoreEnv hAt =>
    obtain ⟨rfl, rfl⟩ := hTid0 hAt
    exact ⟨_, st, rfl, hWf' _ List.mem_cons_self, hNJ_tail hNoJ _ rfl, fun h => h⟩
  | ret_freeOnExit hAt =>
    obtain ⟨rfl, rfl⟩ := hTid0 hAt
    exact ⟨_, _, rfl, hWf' _ List.mem_cons_self, hNJ_tail hNoJ _ rfl, fun h => h⟩
  | ret_loopNext_nil hAt =>
    obtain ⟨rfl, rfl⟩ := hTid0 hAt
    exact ⟨_, st, rfl, hWf' _ List.mem_cons_self, hNJ_tail hNoJ _ rfl, fun h => ⟨st, .nil _ _ _ _, h⟩⟩
  | ret_loopNext_cons hAt =>
    obtain ⟨rfl, rfl⟩ := hTid0 hAt
    refine ⟨_, st, rfl, hWf' _ List.mem_cons_self, hNJ_push (by simp) (fun f hf => hNoJ f (List.mem_cons_of_mem _ hf)), ?_⟩
    rintro ⟨st₁, hBody, st₂, hRest, hK⟩; exact ⟨st₂, .cons_ok hBody hRest, hK⟩
  | ret_joinLoop hAt _ _ =>
    obtain ⟨rfl, rfl⟩ := hTid0 hAt; exact False.elim (hNoJ _ List.mem_cons_self _ _ rfl)
  | step_nop hAt =>
    obtain ⟨rfl, rfl⟩ := hTid0 hAt
    exact ⟨_, st, rfl, hWf' _ List.mem_cons_self, hNoJ, fun h => ⟨st, .nop _ _, h⟩⟩
  | step_block hAt =>
    obtain ⟨rfl, rfl⟩ := hTid0 hAt
    refine ⟨_, st, rfl, hWf' _ List.mem_cons_self, hNJ_push (by simp) hNoJ, ?_⟩
    rintro ⟨st₁, hSs, hK⟩; exact ⟨st₁, .block hSs, hK⟩
  | step_call_ok hAt hIn hOut hSc hOp hCb =>
    obtain ⟨rfl, rfl⟩ := hTid0 hAt
    simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hWf
    have hSc2 := (evalIntExprList_td opEnv.exprFns (fun _ => true) _ hWf.1).trans hSc
    exact ⟨_, _, rfl, hWf' _ List.mem_cons_self, hNoJ, fun h => ⟨_, .call_ok hIn hOut hSc2 (hOpSpec hOp) hCb, h⟩⟩
  | step_copy hAt hSrc hDst hPad hCopy =>
    obtain ⟨rfl, rfl⟩ := hTid0 hAt
    simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hWf
    have hCopy2 := (execCopyStmt_td opEnv.exprFns (fun _ => true) _ hWf.1).trans hCopy
    exact ⟨_, _, rfl, hWf' _ List.mem_cons_self, hNoJ, fun h => ⟨_, .copy_ok hSrc hDst hPad hCopy2, h⟩⟩
  | step_let hAt hLets =>
    obtain ⟨rfl, rfl⟩ := hTid0 hAt
    simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hWf
    have hLets2 := (evalLetExprBindings_td opEnv.exprFns (fun _ => true) _ hWf.1.1).trans hLets
    refine ⟨_, _, rfl, hWf' _ List.mem_cons_self, hNJ_push (by simp) hNoJ, ?_⟩
    rintro ⟨st₁, hB, hK⟩; exact ⟨st₁, .let_stmt hLets2 hB, hK⟩
  | step_loop_serial hAt hMw hBnd hStp hIt =>
    obtain ⟨rfl, rfl⟩ := hTid0 hAt
    simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hWf
    refine ⟨_, _, rfl, hWf' _ List.mem_cons_self, hNJ_push (by simp) hNoJ, ?_⟩
    rintro ⟨st₁, hL, hK⟩
    exact ⟨st₁, .loop
      ((evalIntExpr_td opEnv.exprFns (fun _ => true) _ hWf.1.1.1.1).trans hMw)
      ((evalIntervalExpr_td opEnv.exprFns (fun _ => true) _ hWf.1.1.1.2).trans hBnd)
      ((evalOptIntExpr_td opEnv.exprFns (fun _ => true) _ hWf.1.1.2).trans hStp) hIt hL, hK⟩
  | step_allocate_ok hAt hEs hDs hGe hExt hAl =>
    obtain ⟨rfl, rfl⟩ := hTid0 hAt
    simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hWf
    refine ⟨_, _, rfl, hWf' _ List.mem_cons_self, hNJ_push (by simp) hNoJ, ?_⟩
    rintro ⟨st₁, hB, hK⟩
    exact ⟨{ st₁ with heap := st₁.heap.freeIfAlive _ },
      .allocate_ok
        ((evalIntExpr_td opEnv.exprFns (fun _ => true) _ hWf.1.1.1).trans hEs)
        ((evalDimExprs_td opEnv.exprFns (fun _ => true) _ hWf.1.1.2).trans hDs) hGe hExt hAl hB, hK⟩
  | @step_makeBuffer_ok _ _ env k sym baseE? esE? dimExprs body elemSize baseVal? rawDims buf sh₁ sh₂ sh₃ hAt hEs hBase hDs hBld hVal =>
    obtain ⟨rfl, rfl⟩ := hTid0 hAt
    simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hWf
    have hBase2 : match (generalizing := false) baseE? with
        | none => baseVal? = none ∧ sh₂ = sh₁
        | some be => ∃ bv, evalExpr (rtEnvSpec opEnv).exprFns (fun _ => true) env sh₁ be = .ok (bv, sh₂) ∧ baseVal? = some bv := by
      cases baseE? with
      | none => exact hBase
      | some be =>
        obtain ⟨bv, hEv, hEq⟩ := hBase
        refine ⟨bv, ?_, hEq⟩
        rw [rtEnvSpec, evalExpr_eq_evalPureExpr hWf.1.1.1.1]
        rw [evalExpr_eq_evalPureExpr hWf.1.1.1.1] at hEv; exact hEv
    refine ⟨_, _, rfl, hWf' _ List.mem_cons_self, hNJ_push (by simp) hNoJ, ?_⟩
    rintro ⟨st₁, hB, hK⟩
    exact ⟨st₁, .makeBuffer_ok
      ((evalOptIntExpr_td opEnv.exprFns (fun _ => true) _ hWf.1.1.1.2).trans hEs) hBase2
      ((evalDimExprs_td opEnv.exprFns (fun _ => true) _ hWf.1.1.2).trans hDs) hBld hVal hB, hK⟩
  | step_cloneBuffer hAt hLk =>
    obtain ⟨rfl, rfl⟩ := hTid0 hAt
    refine ⟨_, st, rfl, hWf' _ List.mem_cons_self, hNJ_push (by simp) hNoJ, ?_⟩
    rintro ⟨st₁, hB, hK⟩; exact ⟨st₁, .cloneBuffer hLk hB, hK⟩
  | step_cropBuffer hAt hLk hEv =>
    obtain ⟨rfl, rfl⟩ := hTid0 hAt
    simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hWf
    refine ⟨_, _, rfl, hWf' _ List.mem_cons_self, hNJ_push (by simp) hNoJ, ?_⟩
    rintro ⟨st₁, hB, hK⟩
    exact ⟨st₁, .cropBuffer hLk ((evalOptIntervalList_td opEnv.exprFns (fun _ => true) _ hWf.1.1).trans hEv) hB, hK⟩
  | step_cropDim hAt hLk hEv =>
    obtain ⟨rfl, rfl⟩ := hTid0 hAt
    simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hWf
    refine ⟨_, _, rfl, hWf' _ List.mem_cons_self, hNJ_push (by simp) hNoJ, ?_⟩
    rintro ⟨st₁, hB, hK⟩
    exact ⟨st₁, .cropDim hLk ((evalIntervalExprWithDefault_td opEnv.exprFns (fun _ => true) _ hWf.1.1).trans hEv) hB, hK⟩
  | step_sliceBuffer hAt hLk hEv =>
    obtain ⟨rfl, rfl⟩ := hTid0 hAt
    simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hWf
    have hEv2 := (evalOptIntExprList_td opEnv.exprFns (fun _ => true) _ hWf.1.1).trans hEv
    refine ⟨_, _, rfl, hWf' _ List.mem_cons_self, hNJ_push (by simp) hNoJ, ?_⟩
    rintro ⟨st₁, hB, hK⟩; exact ⟨st₁, .sliceBuffer hLk hEv2 hB, hK⟩
  | step_sliceDim hAt hLk hEv =>
    obtain ⟨rfl, rfl⟩ := hTid0 hAt
    simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hWf
    refine ⟨_, _, rfl, hWf' _ List.mem_cons_self, hNJ_push (by simp) hNoJ, ?_⟩
    rintro ⟨st₁, hB, hK⟩
    exact ⟨st₁, .sliceDim hLk ((evalIntExpr_td opEnv.exprFns (fun _ => true) _ hWf.1.1).trans hEv) hB, hK⟩
  | step_transpose hAt hLk =>
    obtain ⟨rfl, rfl⟩ := hTid0 hAt
    refine ⟨_, st, rfl, hWf' _ List.mem_cons_self, hNJ_push (by simp) hNoJ, ?_⟩
    rintro ⟨st₁, hB, hK⟩; exact ⟨st₁, .transpose hLk hB, hK⟩
  | step_check_pass hAt hEv hTr =>
    obtain ⟨rfl, rfl⟩ := hTid0 hAt
    simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hWf
    exact ⟨_, _, rfl, hWf' _ List.mem_cons_self, hNoJ,
      fun h => ⟨_, .check_pass ((evalSyncCheck_td opEnv.exprFns (fun _ => true) _ hWf.1).trans hEv) hTr, h⟩⟩

/-- Any zero-parallel-loop `NoFailTrace` on a single task collapses directly to `EvalStmt (rtEnvSpec opEnv)`. -/
theorem singleTask_noFailTrace_to_evalStmt {opEnv : OpEnv} {steps : List (TaskId × Bool)}
    {s : Stmt} {env : Env} {st₀ st₁ : RuntimeState}
    (hWf : stmtSyncWellFormed s = true) (hPar0 : parCount steps = 0)
    (hTr : NoFailTrace opEnv steps ⟨[.running s env []], st₀⟩ ⟨[.done 0], st₁⟩) :
    EvalStmt (rtEnvSpec opEnv) env st₀ s (.ok st₁) := by
  have hAux : ∀ {s : List (TaskId × Bool)} {cs csEnd : ConcState}, NoFailTrace opEnv s cs csEnd →
      csEnd = ⟨[.done 0], st₁⟩ →
      ∀ {ts st}, cs = ⟨[ts], st⟩ → ts.syncWellFormed = true → TaskNoJoin ts → parCount s = 0 →
      EvalTask opEnv ts st st₁ := by
    intro s cs csEnd hT
    induction hT with
    | nil _ => intro hEnd ts st hEq _ _ _; rw [hEq] at hEnd; cases hEnd; rfl
    | @cons tid isPar csA csB _ rest hStep _ ih =>
      intro hEnd ts st hEq hW hNJ hP0; subst hEq
      cases isPar with
      | true => simp [parCount] at hP0
      | false =>
        simp only [parCount] at hP0
        obtain ⟨ts', st', rfl, hW', hNJ', hBack⟩ := noFailStep_singleton_back hW hNJ hStep
        exact hBack (ih hEnd rfl hW' hNJ' hP0)
  obtain ⟨st', hEval, rfl⟩ := hAux hTr rfl rfl (by simp [TaskStatus.syncWellFormed, hWf]) (fun _ h => by cases h) hPar0
  exact hEval

end Slinky.Builder
