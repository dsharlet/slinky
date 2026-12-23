/-
Global allocation-scoping and parallel-join task-tree invariant (`OrigTreeInv`) for `csOrig`.

Proves:
- `origTreeInv_init`: initial single-task state satisfies `OrigTreeInv`
- `origTreeInv_step`: every sync-well-formed `NoFailStep` preserves `OrigTreeInv`
- `allocChildChain_no_other_task_has_id`: 6-line strong-induction isolation theorem showing
  that whenever `owner`'s stack above `.freeOnExit id _` contains no `.joinLoop` frame,
  zero other tasks hold any reference to `id`.
-/

module

public import Slinky.Builder.StmtOpt.EarlyFreeConcInv

@[expose] public section

namespace Slinky.Builder

/-! ### Section 1: Predicates, `OrigTreeInv`, and Isolation Theorem -/

def EnvHasId (id : AllocId) (e : Env) : Prop :=
  ∃ v rv, e v = some rv ∧ ValHasAllocId id rv

def FrameHasId (id : AllocId) : KontFrame → Prop
  | .seq _ e | .loopNext _ _ _ e | .joinLoop _ e => EnvHasId id e
  | .restoreEnv _ | .freeOnExit _ _ | .joinAsync _ _ => False

def TaskHasId (id : AllocId) : TaskStatus → Prop
  | .running _ e k => EnvHasId id e ∨ ∃ f ∈ k, FrameHasId id f
  | .returnOk k => ∃ f ∈ k, FrameHasId id f
  | .done _ | .unwindFail _ _ => False

def FrameAllocLt (n : Nat) : KontFrame → Prop
  | .seq _ e | .restoreEnv e | .loopNext _ _ _ e | .joinLoop _ e | .joinAsync _ e => EnvAllocLt n e
  | .freeOnExit id e => id.id < n ∧ EnvAllocLt n e

def KontAllocLt (n : Nat) (k : List KontFrame) : Prop :=
  ∀ f ∈ k, FrameAllocLt n f

def TaskAllocLt (n : Nat) : TaskStatus → Prop
  | .running _ e k => EnvAllocLt n e ∧ KontAllocLt n k
  | .returnOk k => KontAllocLt n k
  | .done _ | .unwindFail _ _ => True

def KontFreeBoundLt : List KontFrame → Prop
  | [] => True
  | .freeOnExit id e :: rest => EnvAllocLt id.id e ∧ KontAllocLt id.id rest ∧ KontFreeBoundLt rest
  | _ :: rest => KontFreeBoundLt rest

def TaskFreeBoundLt : TaskStatus → Prop
  | .running _ _ k | .returnOk k => KontFreeBoundLt k
  | .done _ | .unwindFail _ _ => True

def KontFreeIds : List KontFrame → List AllocId
  | [] => []
  | .freeOnExit id _ :: rest => id :: KontFreeIds rest
  | _ :: rest => KontFreeIds rest

def TaskFreeIds : TaskStatus → List AllocId
  | .running _ _ k | .returnOk k => KontFreeIds k
  | .done _ | .unwindFail _ _ => []

def TaskStack : TaskStatus → Option (List KontFrame)
  | .running _ _ k | .returnOk k => some k
  | .done _ | .unwindFail _ _ => none

def HasJoinChild (k : List KontFrame) (child : TaskId) : Prop :=
  ∃ chs e, .joinLoop chs e ∈ k ∧ child ∈ chs

def TaskHasJoinWithId (id : AllocId) (ts : TaskStatus) (child : TaskId) : Prop :=
  ∃ k chs e, TaskStack ts = some k ∧ .joinLoop chs e ∈ k ∧ child ∈ chs ∧ EnvHasId id e

def FrameAvoidsDead (dead : AllocId → Prop) : KontFrame → Prop
  | .seq rest e => EnvAvoidsDeadList dead e rest
  | .loopNext _ _ body e => EnvAvoidsDead dead e body
  | .restoreEnv _ | .freeOnExit _ _ | .joinLoop _ _ | .joinAsync _ _ => True

def TaskAvoidsDead (dead : AllocId → Prop) : TaskStatus → Prop
  | .running s e k => EnvAvoidsDead dead e s ∧ ∀ f ∈ k, FrameAvoidsDead dead f
  | .returnOk k => ∀ f ∈ k, FrameAvoidsDead dead f
  | .done _ | .unwindFail _ _ => True

/-- Global allocation-scoping and task-tree invariant maintained on `csOrig`. -/
structure OrigTreeInv (cs : ConcState) : Prop where
  alloc_lt : ∀ (i : Nat) (ts : TaskStatus), cs.tasks[i]? = some ts → TaskAllocLt cs.shared.heap.allocs.length ts
  free_bound : ∀ (i : Nat) (ts : TaskStatus), cs.tasks[i]? = some ts → TaskFreeBoundLt ts
  free_disjoint : ∀ (i j : Nat) (tsI tsJ : TaskStatus) (id : AllocId),
    cs.tasks[i]? = some tsI → cs.tasks[j]? = some tsJ →
    id ∈ TaskFreeIds tsI → id ∈ TaskFreeIds tsJ → i = j
  join_lt : ∀ (i : Nat) (ts : TaskStatus) k chs e c,
    cs.tasks[i]? = some ts → TaskStack ts = some k → .joinLoop chs e ∈ k → c ∈ chs →
    i < c.id ∧ c.id < cs.tasks.length
  child_chain : ∀ (owner : Nat) (tsO : TaskStatus) kTop id saved kBot,
    cs.tasks[owner]? = some tsO → TaskStack tsO = some (kTop ++ .freeOnExit id saved :: kBot) →
    ∀ (j : Nat) (tsJ : TaskStatus), j ≠ owner → cs.tasks[j]? = some tsJ → TaskHasId id tsJ →
    ∃ p < j, (p = owner ∧ HasJoinChild kTop ⟨j⟩) ∨
      (p ≠ owner ∧ ∃ tsP, cs.tasks[p]? = some tsP ∧ TaskHasJoinWithId id tsP ⟨j⟩)

theorem envHasId_false_of_allocLt {n : Nat} {id : AllocId} {e : Env}
    (hLt : EnvAllocLt n e) (hGe : n ≤ id.id) : ¬ EnvHasId id e := fun ⟨v, rv, hv, hHas⟩ => by
  have h := hLt v rv hv
  cases rv with
  | int _ | task _ => cases hHas
  | buf _ => have := h id hHas; omega
  | ptr op => cases op with | none => cases hHas | some _ => have := h id hHas; omega

theorem frameHasId_false_of_allocLt {n : Nat} {id : AllocId} {f : KontFrame}
    (hLt : FrameAllocLt n f) (hGe : n ≤ id.id) : ¬ FrameHasId id f := by
  cases f <;> simp only [FrameHasId, FrameAllocLt] at hLt ⊢
  · exact envHasId_false_of_allocLt hLt hGe
  · exact False.elim
  · exact False.elim
  · exact envHasId_false_of_allocLt hLt hGe
  · exact envHasId_false_of_allocLt hLt hGe
  · exact False.elim

theorem taskHasId_false_of_allocLt {n : Nat} {id : AllocId} {ts : TaskStatus}
    (hLt : TaskAllocLt n ts) (hGe : n ≤ id.id) : ¬ TaskHasId id ts := by
  cases ts with
  | done _ | unwindFail _ _ => exact False.elim
  | returnOk k => intro ⟨f, hf, hHas⟩; exact frameHasId_false_of_allocLt (hLt f hf) hGe hHas
  | running _ e k =>
    rintro (hE | ⟨f, hf, hHas⟩)
    · exact envHasId_false_of_allocLt hLt.1 hGe hE
    · exact frameHasId_false_of_allocLt (hLt.2 f hf) hGe hHas

theorem taskHasId_of_joinWithId {id : AllocId} {ts : TaskStatus} {c : TaskId}
    (h : TaskHasJoinWithId id ts c) : TaskHasId id ts := by
  obtain ⟨k, chs, e, hStk, hMem, _, hE⟩ := h
  cases ts with
  | running _ _ _ => simp only [TaskStack, Option.some.injEq] at hStk; subst hStk; exact Or.inr ⟨.joinLoop chs e, hMem, hE⟩
  | returnOk _ => simp only [TaskStack, Option.some.injEq] at hStk; subst hStk; exact ⟨.joinLoop chs e, hMem, hE⟩
  | done _ | unwindFail _ _ => simp [TaskStack] at hStk

/-- Core 6-line concurrency isolation theorem: when `owner`'s stack above `.freeOnExit id _`
    contains no `.joinLoop` frame, NO other task `j ≠ owner` holds any reference to `id`. -/
theorem allocChildChain_no_other_task_has_id {cs : ConcState} (hInv : OrigTreeInv cs)
    {owner : Nat} {tsO : TaskStatus} {kTop kBot : List KontFrame} {id : AllocId} {saved : Env}
    (hAtO : cs.tasks[owner]? = some tsO) (hStkO : TaskStack tsO = some (kTop ++ .freeOnExit id saved :: kBot))
    (hNoJoin : ∀ chs e, .joinLoop chs e ∉ kTop) :
    ∀ j tsJ, j ≠ owner → cs.tasks[j]? = some tsJ → ¬ TaskHasId id tsJ := by
  intro j; induction j using Nat.strong_induction_on with
  | ind j ih =>
    intro tsJ hNe hAtJ hHasJ
    obtain ⟨p, hlt, hCase⟩ := hInv.child_chain owner tsO kTop id saved kBot hAtO hStkO j tsJ hNe hAtJ hHasJ
    rcases hCase with ⟨rfl, chs, e, hMem, _⟩ | ⟨hpNe, tsP, hAtP, hJoin⟩
    · exact hNoJoin chs e hMem
    · exact ih p hlt tsP hpNe hAtP (taskHasId_of_joinWithId hJoin)

theorem taskAvoidsDead_of_not_hasId {id : AllocId} {ts : TaskStatus}
    (h : ¬ TaskHasId id ts) : TaskAvoidsDead (fun x => x = id) ts := by
  cases ts with
  | done _ | unwindFail _ _ => trivial
  | returnOk k =>
    intro f hf; cases f <;> try trivial
    all_goals (intro v rv hv ⟨d, hd, hHas⟩; dsimp only at hd; subst hd; exact False.elim (h ⟨_, hf, v, rv, hv, hHas⟩))
  | running s e k =>
    refine ⟨fun v rv hv ⟨d, hd, hHas⟩ => by dsimp only at hd; subst hd; exact False.elim (h (Or.inl ⟨v, rv, hv, hHas⟩)), fun f hf => ?_⟩
    cases f <;> try trivial
    all_goals (intro v rv hv ⟨d, hd, hHas⟩; dsimp only at hd; subst hd; exact False.elim (h (Or.inr ⟨_, hf, v, rv, hv, hHas⟩)))

theorem frameAvoidsDead_of_not_hasId {id : AllocId} {f : KontFrame}
    (h : ¬ FrameHasId id f) : FrameAvoidsDead (fun x => x = id) f := by
  cases f <;> try trivial
  all_goals (intro v rv hv ⟨d, hd, hHas⟩; dsimp only at hd; subst hd; exact False.elim (h ⟨v, rv, hv, hHas⟩))

theorem taskAvoidsDead_or {d1 d2 : AllocId → Prop} {ts : TaskStatus}
    (h1 : TaskAvoidsDead d1 ts) (h2 : TaskAvoidsDead d2 ts) :
    TaskAvoidsDead (fun x => d1 x ∨ d2 x) ts := by
  have hF : ∀ f, FrameAvoidsDead d1 f → FrameAvoidsDead d2 f → FrameAvoidsDead (fun x => d1 x ∨ d2 x) f := by
    intro f hf1 hf2; cases f <;> try trivial
    · intro v rv hv ⟨d, hd, hHas⟩; exact hd.elim (fun h => hf1 v rv hv ⟨d, h, hHas⟩) (fun h => hf2 v rv hv ⟨d, h, hHas⟩)
    · intro v rv hv ⟨d, hd, hHas⟩; exact hd.elim (fun h => hf1 v rv hv ⟨d, h, hHas⟩) (fun h => hf2 v rv hv ⟨d, h, hHas⟩)
  cases ts with
  | done _ | unwindFail _ _ => trivial
  | returnOk k => exact fun f hf => hF f (h1 f hf) (h2 f hf)
  | running s e k =>
    exact ⟨fun v rv hv ⟨d, hd, hHas⟩ => hd.elim (fun h => h1.1 v rv hv ⟨d, h, hHas⟩) (fun h => h2.1 v rv hv ⟨d, h, hHas⟩),
      fun f hf => hF f (h1.2 f hf) (h2.2 f hf)⟩

theorem taskAvoidsDead_mono {d1 d2 : AllocId → Prop} {ts : TaskStatus}
    (hSub : ∀ x, d2 x → d1 x) (h : TaskAvoidsDead d1 ts) : TaskAvoidsDead d2 ts := by
  have hF : ∀ f, FrameAvoidsDead d1 f → FrameAvoidsDead d2 f := by
    intro f hf; cases f <;> try trivial
    · exact fun v rv hv ⟨d, hd, hHas⟩ => hf v rv hv ⟨d, hSub d hd, hHas⟩
    · exact fun v rv hv ⟨d, hd, hHas⟩ => hf v rv hv ⟨d, hSub d hd, hHas⟩
  cases ts with
  | done _ | unwindFail _ _ => trivial
  | returnOk k => exact fun f hf => hF f (h f hf)
  | running s e k =>
    exact ⟨fun v rv hv ⟨d, hd, hHas⟩ => h.1 v rv hv ⟨d, hSub d hd, hHas⟩, fun f hf => hF f (h.2 f hf)⟩

theorem kontFreeBoundLt_append_right {kTop kBot : List KontFrame} {id : AllocId} {saved : Env}
    (h : KontFreeBoundLt (kTop ++ .freeOnExit id saved :: kBot)) :
    EnvAllocLt id.id saved ∧ KontAllocLt id.id kBot ∧ KontFreeBoundLt kBot := by
  induction kTop with
  | nil => exact h
  | cons f rest ih =>
    cases f with
    | freeOnExit _ _ => exact ih h.2.2
    | _ => exact ih h

theorem kontFreeIds_mem_of_append {kTop kBot : List KontFrame} {id : AllocId} {saved : Env} :
    id ∈ KontFreeIds (kTop ++ .freeOnExit id saved :: kBot) := by
  induction kTop with
  | nil => exact List.mem_cons_self
  | cons f rest ih =>
    cases f <;> simp only [List.cons_append, KontFreeIds]
    all_goals try exact ih
    exact List.mem_cons_of_mem _ ih

theorem kontFreeIds_lt_of_allocLt {n : Nat} {k : List KontFrame} (h : KontAllocLt n k) :
    ∀ id ∈ KontFreeIds k, id.id < n := by
  induction k with
  | nil => intro _ hm; cases hm
  | cons f rest ih =>
    have hf := h f List.mem_cons_self
    have hr := ih (fun g hg => h g (List.mem_cons_of_mem _ hg))
    cases f with
    | freeOnExit id _ =>
      intro x hm; rcases List.mem_cons.mp hm with rfl | htl
      · exact hf.1
      · exact hr x htl
    | _ => exact hr

theorem kontFreeIds_nodup_of_freeBound {k : List KontFrame} (h : KontFreeBoundLt k) :
    (KontFreeIds k).Nodup := by
  induction k with
  | nil => exact List.nodup_nil
  | cons f rest ih =>
    cases f with
    | freeOnExit id _ =>
      simp only [KontFreeIds, List.nodup_cons]
      exact ⟨fun hm => by have := kontFreeIds_lt_of_allocLt h.2.1 id hm; omega, ih h.2.2⟩
    | _ => exact ih h

theorem origTreeInv_init {s : Stmt} {env₀ : Env} {sh₀ : RuntimeState}
    (hELt : EnvAllocLt sh₀.heap.allocs.length env₀) :
    OrigTreeInv { shared := sh₀, tasks := [.running s env₀ []] } where
  alloc_lt i ts h := by
    cases i with
    | zero => simp at h; subst h; exact ⟨hELt, fun _ hm => by cases hm⟩
    | succ _ => simp at h
  free_bound i ts h := by
    cases i with
    | zero => simp at h; subst h; trivial
    | succ _ => simp at h
  free_disjoint i j tsI tsJ id hi hj hmI _ := by
    cases i with
    | zero => simp at hi; subst hi; cases hmI
    | succ _ => simp at hi
  join_lt i ts k chs e c hi hStk hMem _ := by
    cases i with
    | zero => simp at hi; subst hi; simp [TaskStack] at hStk; subst hStk; cases hMem
    | succ _ => simp at hi
  child_chain owner tsO kTop id saved kBot hO hStk := by
    cases owner with
    | zero => simp at hO; subst hO; simp [TaskStack] at hStk
    | succ _ => simp at hO

theorem frameAllocLt_mono {n₁ n₂ : Nat} (hle : n₁ ≤ n₂) {f : KontFrame} (h : FrameAllocLt n₁ f) :
    FrameAllocLt n₂ f := by
  cases f with
  | freeOnExit _ _ => exact ⟨lt_of_lt_of_le h.1 hle, envAllocLt_mono hle h.2⟩
  | seq _ _ | restoreEnv _ | loopNext _ _ _ _ | joinLoop _ _ | joinAsync _ _ =>
    exact envAllocLt_mono hle h

theorem taskAllocLt_mono {n₁ n₂ : Nat} (hle : n₁ ≤ n₂) {ts : TaskStatus} (h : TaskAllocLt n₁ ts) :
    TaskAllocLt n₂ ts := by
  cases ts with
  | done _ | unwindFail _ _ => trivial
  | returnOk k => exact fun f hf => frameAllocLt_mono hle (h f hf)
  | running _ e k => exact ⟨envAllocLt_mono hle h.1, fun f hf => frameAllocLt_mono hle (h.2 f hf)⟩

/-! ### Section 2: Heap Monotonicity, `TaskHasId` & `TaskAllocLt` Preservation -/

private theorem noFailStep_heap_len_ge {opEnv : OpEnv} {tid : TaskId} {isPar : Bool}
    {cs cs' : ConcState} (hWf : ∀ (i : Nat) (ts : TaskStatus), cs.tasks[i]? = some ts → ts.syncWellFormed = true)
    (hStep : NoFailStep opEnv tid isPar cs cs') :
    cs.shared.heap.allocs.length ≤ cs'.shared.heap.allocs.length := by
  cases hStep with
  | ret_done _ | ret_seq_nil _ | ret_seq_cons _ | ret_restoreEnv _
  | ret_loopNext_nil _ | ret_loopNext_cons _ | ret_joinLoop _ _ _
  | step_nop _ | step_block _ | step_cloneBuffer _ _ | step_transpose _ _ => exact le_rfl
  | @ret_freeOnExit _ _ idF _ _ _ =>
    simp only [ConcState.freeOnShared, ConcState.setTask]
    unfold Heap.freeIfAlive; cases cs.shared.heap.allocs[idF.id]? with | none => exact le_rfl | some a => dsimp only; split <;> simp
  | step_call_ok hAt _ _ hSc _ hCb =>
    have hw := hWf _ _ hAt; simp only [TaskStatus.syncWellFormed, Bool.and_eq_true, stmtSyncWellFormed] at hw
    obtain ⟨rfl, _⟩ := pure_eval_eq_st (fun a b => evalIntExprList_of_isPure _ _ _ _ a b _ hw.1) hSc
    simp only [cbSpec] at hCb; split at hCb; swap; · cases hCb
    simp only [Except.ok.injEq] at hCb; subst hCb; simp [applySpecWrites_length]
  | @step_copy _ _ env k copyOpId src dst srcX dstX pad? srcBuf dstBuf padBuf? sh' hAt _ _ _ hCopy =>
    have hw := hWf _ _ hAt; simp only [TaskStatus.syncWellFormed, Bool.and_eq_true, stmtSyncWellFormed] at hw
    have hWrLen : ∀ (h h' : Heap) b c v, h.writeBuf b c v = some h' → h'.allocs.length = h.allocs.length := by
      intro h h' b c v hW; unfold Heap.writeBuf at hW; split at hW; · cases hW
      cases hb : b.backing <;> simp only [hb] at hW <;> try cases hW
      rename_i idW; cases hg : h.get? idW <;> simp only [hg] at hW <;> try cases hW
      split at hW; swap; · cases hW
      simp only [Option.some.injEq] at hW; subst hW; simp
    let cStep := fun curSt c => do
      let (cSrc, st₁) ← evalIntExprList opEnv.exprFns cs.isTaskDone (bindOutputCoords env dstX c) curSt srcX
      if !srcBuf.isNull && srcBuf.containsCoord cSrc then
        match st₁.heap.readBuf srcBuf cSrc with
        | some v => match st₁.heap.writeBuf dstBuf c v with | some h' => .ok { st₁ with heap := h' } | none => .error .outOfBounds
        | none => .error .outOfBounds
      else match padBuf? with
        | some pb =>
          if !pb.isNull && pb.containsCoord c then
            (match st₁.heap.readBuf pb c with
            | some v => match st₁.heap.writeBuf dstBuf c v with | some h' => .ok { st₁ with heap := h' } | none => .error .outOfBounds
            | none => .error .outOfBounds)
          else .error .outOfBounds
        | none => .ok st₁
    have hStepLen : ∀ c s1 s2, cStep s1 c = .ok s2 → s1.heap.allocs.length = s2.heap.allocs.length := by
      intro c s1 s2 h; simp only [cStep, bind, Except.bind] at h
      cases hE : evalIntExprList opEnv.exprFns cs.isTaskDone (bindOutputCoords env dstX c) s1 srcX with
      | error _ => rw [hE] at h; cases h
      | ok q =>
        rcases q with ⟨cSrc, sM⟩; rw [hE] at h; dsimp only at h
        obtain ⟨hEqM, _⟩ := pure_eval_eq_st (fun a b => evalIntExprList_of_isPure _ _ _ _ a b srcX hw.1) hE; subst sM
        cases hCond : (!srcBuf.isNull && srcBuf.containsCoord cSrc) with
        | true =>
          simp only [hCond, ↓reduceIte] at h
          cases hR : s1.heap.readBuf srcBuf cSrc <;> rw [hR] at h <;> [cases h; dsimp only at h]
          cases hW : s1.heap.writeBuf dstBuf c _ <;> rw [hW] at h <;> [cases h; (simp only [Except.ok.injEq] at h; subst h)]
          exact (hWrLen _ _ _ _ _ hW).symm
        | false =>
          simp only [hCond, Bool.false_eq_true, ↓reduceIte] at h
          cases padBuf? with
          | none => simp only [Except.ok.injEq] at h; subst h; rfl
          | some pb =>
            dsimp only at h
            cases hCondP : (!pb.isNull && pb.containsCoord c) with
            | false => simp only [hCondP, Bool.false_eq_true, ↓reduceIte] at h; cases h
            | true =>
              simp only [hCondP, ↓reduceIte] at h
              cases hR : s1.heap.readBuf pb c <;> rw [hR] at h <;> [cases h; dsimp only at h]
              cases hW : s1.heap.writeBuf dstBuf c _ <;> rw [hW] at h <;> [cases h; (simp only [Except.ok.injEq] at h; subst h)]
              exact (hWrLen _ _ _ _ _ hW).symm
    unfold execCopyStmt at hCopy; split at hCopy
    · simp only [pure, Except.pure, Except.ok.injEq] at hCopy; rw [← hCopy]
    · suffices ∀ (l : List Coord) (s1 s2 : RuntimeState), l.foldlM cStep s1 = .ok s2 → s1.heap.allocs.length = s2.heap.allocs.length from
        le_of_eq (this (Box.allCoords dstBuf.domain) cs.shared sh' hCopy)
      intro l; induction l with
      | nil => intro s1 s2 h; simp only [List.foldlM_nil, pure, Except.pure, Except.ok.injEq] at h; subst h; rfl
      | cons c rs ih =>
        intro s1 s2 h; simp only [List.foldlM_cons, bind, Except.bind] at h
        cases h1 : cStep s1 c <;> rw [h1] at h <;> [cases h; dsimp only at h]
        exact (hStepLen c s1 _ h1).trans (ih _ s2 h)
  | step_let hAt hLets =>
    have hw := hWf _ _ hAt; simp only [TaskStatus.syncWellFormed, Bool.and_eq_true, stmtSyncWellFormed] at hw
    obtain ⟨hEq, _⟩ := pure_eval_eq_st (fun a b => evalLetExprBindings_of_isPure _ _ _ _ a b _ hw.1.1) hLets
    rw [← hEq]
  | step_loop_serial hAt hMw hBnd hStp _ =>
    have hw := hWf _ _ hAt; simp only [TaskStatus.syncWellFormed, Bool.and_eq_true, stmtSyncWellFormed] at hw
    obtain ⟨h1, _⟩ := pure_eval_eq_st (fun a b => evalIntExpr_of_isPure (st₁ := a) (st₂ := b) hw.1.1.1.1) hMw; subst h1
    obtain ⟨h2, _⟩ := pure_eval_eq_st (fun a b => evalIntervalExpr_of_isPure (st₁ := a) (st₂ := b) hw.1.1.1.2) hBnd; subst h2
    obtain ⟨h3, _⟩ := pure_eval_eq_st (fun a b => evalOptIntExpr_of_isPure (st₁ := a) (st₂ := b) hw.1.1.2) hStp; subst h3
    exact le_rfl
  | step_loop_parallel hAt hMw hBnd hStp _ _ _ =>
    have hw := hWf _ _ hAt; simp only [TaskStatus.syncWellFormed, Bool.and_eq_true, stmtSyncWellFormed] at hw
    obtain ⟨h1, _⟩ := pure_eval_eq_st (fun a b => evalIntExpr_of_isPure (st₁ := a) (st₂ := b) hw.1.1.1.1) hMw; subst h1
    obtain ⟨h2, _⟩ := pure_eval_eq_st (fun a b => evalIntervalExpr_of_isPure (st₁ := a) (st₂ := b) hw.1.1.1.2) hBnd; subst h2
    obtain ⟨h3, _⟩ := pure_eval_eq_st (fun a b => evalOptIntExpr_of_isPure (st₁ := a) (st₂ := b) hw.1.1.2) hStp; subst h3
    simp [spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask]
  | step_allocate_ok hAt hEs hDs _ _ hAlc =>
    have hw := hWf _ _ hAt; simp only [TaskStatus.syncWellFormed, Bool.and_eq_true, stmtSyncWellFormed] at hw
    obtain ⟨h1, _⟩ := pure_eval_eq_st (fun a b => evalIntExpr_of_isPure (st₁ := a) (st₂ := b) hw.1.1.1) hEs; subst h1
    obtain ⟨h2, _⟩ := pure_eval_eq_st (fun a b => evalDimExprs_of_isPure (st₁ := a) (st₂ := b) hw.1.1.2) hDs; subst h2
    unfold Heap.alloc at hAlc; simp only [Prod.mk.injEq] at hAlc; dsimp only; rw [← hAlc.2.2]; simp
  | @step_makeBuffer_ok _ _ env k sym baseE? elemSizeE? dimExprs body elemSize baseVal? rawDims buf sh₁ sh₂ sh₃ hAt hEs hBase hDs _ _ =>
    have hw := hWf _ _ hAt; simp only [TaskStatus.syncWellFormed, Bool.and_eq_true, stmtSyncWellFormed] at hw
    obtain ⟨h1, _⟩ := pure_eval_eq_st (fun a b => evalOptIntExpr_of_isPure (st₁ := a) (st₂ := b) hw.1.1.1.2) hEs; subst h1
    have h2 : sh₂ = cs.shared := by
      cases baseE? with
      | none => exact hBase.2
      | some be => obtain ⟨_, hEv, _⟩ := hBase; exact (pure_eval_eq_st (fun a b => evalExpr_of_isPure _ _ _ _ a b be hw.1.1.1.1) hEv).1.symm
    subst h2
    obtain ⟨h3, _⟩ := pure_eval_eq_st (fun a b => evalDimExprs_of_isPure (st₁ := a) (st₂ := b) hw.1.1.2) hDs; subst h3
    exact le_rfl
  | step_cropBuffer hAt _ hEv =>
    have hw := hWf _ _ hAt; simp only [TaskStatus.syncWellFormed, Bool.and_eq_true, stmtSyncWellFormed] at hw
    obtain ⟨h1, _⟩ := pure_eval_eq_st (fun a b => evalOptIntervalList_of_isPure (st₁ := a) (st₂ := b) hw.1.1) hEv; subst h1; exact le_rfl
  | step_cropDim hAt _ hEv =>
    have hw := hWf _ _ hAt; simp only [TaskStatus.syncWellFormed, Bool.and_eq_true, stmtSyncWellFormed] at hw
    obtain ⟨h1, _⟩ := pure_eval_eq_st (fun a b => evalIntervalExprWithDefault_of_isPure (st₁ := a) (st₂ := b) hw.1.1) hEv; subst h1; exact le_rfl
  | step_sliceBuffer hAt _ hEv =>
    have hw := hWf _ _ hAt; simp only [TaskStatus.syncWellFormed, Bool.and_eq_true, stmtSyncWellFormed] at hw
    obtain ⟨h1, _⟩ := pure_eval_eq_st (fun a b => evalOptIntExprList_of_isPure _ _ _ _ a b _ hw.1.1) hEv; subst h1; exact le_rfl
  | step_sliceDim hAt _ hEv =>
    have hw := hWf _ _ hAt; simp only [TaskStatus.syncWellFormed, Bool.and_eq_true, stmtSyncWellFormed] at hw
    obtain ⟨h1, _⟩ := pure_eval_eq_st (fun a b => evalIntExpr_of_isPure (st₁ := a) (st₂ := b) hw.1.1) hEv; subst h1; exact le_rfl
  | step_check_pass hAt hEv _ =>
    have hw := hWf _ _ hAt; simp only [TaskStatus.syncWellFormed, Bool.and_eq_true, stmtSyncWellFormed] at hw
    have hEq := (evalExpr_syncCheck_heap_irrel hw.1 rfl rfl rfl hEv).1
    dsimp only; rw [hEq]

private theorem task_step_preserves_not_hasId {opEnv : OpEnv} {tid : TaskId} {isPar : Bool}
    {cs cs' : ConcState} {id : AllocId}
    (hWf : ∀ (i : Nat) (ts : TaskStatus), cs.tasks[i]? = some ts → ts.syncWellFormed = true)
    (hLtId : id.id < cs.shared.heap.allocs.length)
    (hStep : NoFailStep opEnv tid isPar cs cs') :
    ∀ {tsOld tsNew}, cs.tasks[tid.id]? = some tsOld → cs'.tasks[tid.id]? = some tsNew →
      TaskHasId id tsNew → TaskHasId id tsOld := by
  intro tsOld tsNew hOld hNew hHas
  have hAtSelf : ∀ {tsX shX}, cs' = { cs.setTask tid tsX with shared := shX } → tsNew = tsX := fun hEq => by
    subst hEq; have hlt := (List.getElem?_eq_some_iff.mp hOld).1
    simp only [ConcState.setTask, List.getElem?_set_self hlt, Option.some.injEq] at hNew; exact hNew.symm
  cases hStep with
  | ret_done hAt => rw [hAtSelf rfl] at hHas; exact hHas.elim
  | ret_seq_nil hAt | ret_restoreEnv hAt | ret_loopNext_nil hAt | ret_joinLoop hAt _ _ =>
    rw [hAt, Option.some.injEq] at hOld; subst hOld; rw [hAtSelf rfl] at hHas
    obtain ⟨f, hf, hF⟩ := hHas; exact ⟨f, List.mem_cons_of_mem _ hf, hF⟩
  | @ret_freeOnExit _ _ _ _ k hAt =>
    rw [hAt, Option.some.injEq] at hOld; subst hOld
    have hEq : tsNew = .returnOk k := by
      have hlt := (List.getElem?_eq_some_iff.mp hAt).1
      simp only [ConcState.freeOnShared, ConcState.setTask, List.getElem?_set_self hlt, Option.some.injEq] at hNew
      exact hNew.symm
    rw [hEq] at hHas; obtain ⟨f, hf, hF⟩ := hHas; exact ⟨f, List.mem_cons_of_mem _ hf, hF⟩
  | ret_seq_cons hAt =>
    rw [hAt, Option.some.injEq] at hOld; subst hOld; rw [hAtSelf rfl] at hHas
    rcases hHas with hE | ⟨f, hf, hF⟩
    · exact ⟨_, List.mem_cons_self, hE⟩
    · rcases List.mem_cons.mp hf with rfl | htl
      · exact ⟨_, List.mem_cons_self, hF⟩
      · exact ⟨f, List.mem_cons_of_mem _ htl, hF⟩
  | @ret_loopNext_cons _ _ sym i rest body saved k hAt =>
    rw [hAt, Option.some.injEq] at hOld; subst hOld; rw [hAtSelf rfl] at hHas
    rcases hHas with ⟨v, rv, hv, hV⟩ | ⟨f, hf, hF⟩
    · by_cases hEq : v = sym
      · subst hEq; simp [Env.set] at hv; subst hv; cases hV
      · simp [Env.set, hEq] at hv; exact ⟨_, List.mem_cons_self, v, rv, hv, hV⟩
    · rcases List.mem_cons.mp hf with rfl | htl
      · exact ⟨_, List.mem_cons_self, hF⟩
      · exact ⟨f, List.mem_cons_of_mem _ htl, hF⟩
  | step_nop hAt | step_call_ok hAt _ _ _ _ _ | step_copy hAt _ _ _ _ | step_check_pass hAt _ _ =>
    rw [hAt, Option.some.injEq] at hOld; subst hOld; rw [hAtSelf rfl] at hHas
    exact Or.inr hHas
  | step_block hAt | step_loop_serial hAt _ _ _ _ =>
    rw [hAt, Option.some.injEq] at hOld; subst hOld; rw [hAtSelf rfl] at hHas
    obtain ⟨f, hf, hF⟩ := hHas; rcases List.mem_cons.mp hf with rfl | htl
    · exact Or.inl hF
    · exact Or.inr ⟨f, htl, hF⟩
  | @step_loop_parallel _ _ env k _ _ _ _ _ _ _ _ iters _ _ _ hAt _ _ _ _ _ _ =>
    rw [hAt, Option.some.injEq] at hOld; subst hOld
    have hlt := (List.getElem?_eq_some_iff.mp hAt).1
    have hEq : tsNew = .returnOk (.joinLoop ((List.range iters.length).map fun m => ⟨cs.tasks.length + m⟩) env :: k) := by
      simp only [spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask, List.length_map] at hNew
      rw [List.getElem?_set_self (by simp; omega), Option.some.injEq] at hNew; exact hNew.symm
    rw [hEq] at hHas; obtain ⟨f, hf, hF⟩ := hHas; rcases List.mem_cons.mp hf with rfl | htl
    · exact Or.inl hF
    · exact Or.inr ⟨f, htl, hF⟩
  | @step_let _ _ env env₁ k lets body isCl isCo maxS sh₁ hAt hLets =>
    rw [hAt, Option.some.injEq] at hOld; subst hOld; rw [hAtSelf rfl] at hHas
    have hw := hWf _ _ hAt; simp only [TaskStatus.syncWellFormed, Bool.and_eq_true, stmtSyncWellFormed] at hw
    rcases hHas with ⟨v, rv, hv, hV⟩ | ⟨f, hf, hF⟩
    · by_contra hNot
      have hNoE : ¬ EnvHasId id env := fun h => hNot (Or.inl h)
      have hv1 : env₁ v = some rv := by
        unfold applyLetEnv at hv; split at hv
        · simp only [Env.restrict] at hv; split at hv; exact hv; cases hv
        · exact hv
      rcases evalLetExprBindings_noAllocId opEnv.exprFns cs.isTaskDone id lets env cs.shared env₁ sh₁ hw.1.1
        (fun u rvu hu _ hId => hNoE ⟨u, rvu, hu, hId⟩) hLets v rv hv1 with hN | ⟨_, hO⟩
      · exact hN hV
      · exact hNoE ⟨v, rv, hO, hV⟩
    · rcases List.mem_cons.mp hf with rfl | htl
      · cases hF
      · exact Or.inr ⟨f, htl, hF⟩
  | @step_allocate_ok _ _ env k sym storage elemSizeE dimExprs body elemSize rawDims idN bufN hAlloc sh₁ sh₂ hAt hEs hDs _ _ hAlc =>
    rw [hAt, Option.some.injEq] at hOld; subst hOld; rw [hAtSelf rfl] at hHas
    have hw := hWf _ _ hAt; simp only [TaskStatus.syncWellFormed, Bool.and_eq_true, stmtSyncWellFormed] at hw
    obtain ⟨h1, _⟩ := pure_eval_eq_st (fun a b => evalIntExpr_of_isPure (st₁ := a) (st₂ := b) hw.1.1.1) hEs; subst h1
    obtain ⟨h2, _⟩ := pure_eval_eq_st (fun a b => evalDimExprs_of_isPure (st₁ := a) (st₂ := b) hw.1.1.2) hDs; subst h2
    rcases hHas with ⟨v, rv, hv, hV⟩ | ⟨f, hf, hF⟩
    · by_cases hEq : v = sym
      · subst hEq; simp only [Env.set, beq_self_eq_true, ↓reduceIte, Option.some.injEq] at hv; subst hv
        unfold Heap.alloc at hAlc; simp only [Prod.mk.injEq] at hAlc
        rw [← hAlc.2.1] at hV; simp only [ValHasAllocId, BufBacking.alloc.injEq] at hV
        rw [← hV] at hLtId; dsimp only at hLtId; omega
      · simp only [Env.set, beq_false_of_ne hEq, Bool.false_eq_true, ↓reduceIte] at hv
        exact Or.inl ⟨v, rv, hv, hV⟩
    · rcases List.mem_cons.mp hf with rfl | htl
      · cases hF
      · exact Or.inr ⟨f, htl, hF⟩
  | @step_makeBuffer_ok _ _ env k sym baseE? elemSizeE? dimExprs body elemSize baseVal? rawDims buf sh₁ sh₂ sh₃ hAt hEs hBase hDs hMk _ =>
    rw [hAt, Option.some.injEq] at hOld; subst hOld; rw [hAtSelf rfl] at hHas
    have hw := hWf _ _ hAt; simp only [TaskStatus.syncWellFormed, Bool.and_eq_true, stmtSyncWellFormed] at hw
    rcases hHas with ⟨v, rv, hv, hV⟩ | ⟨f, hf, hF⟩
    · by_cases hEq : v = sym
      · subst hEq; simp only [Env.set, beq_self_eq_true, ↓reduceIte, Option.some.injEq] at hv; subst hv
        obtain ⟨bv, hBv, hHasBv⟩ := buildMakeBufferVal_alloc_ef hMk hV
        cases baseE? with
        | none => rw [hBase.1] at hBv; cases hBv
        | some be =>
          obtain ⟨bv0, hEv0, hEq0⟩ := hBase; rw [hEq0, Option.some.injEq] at hBv; subst hBv
          by_contra hNot
          exact evalExpr_noAllocId opEnv.exprFns cs.isTaskDone id be env sh₁ sh₂ bv0 hw.1.1.1.1
            (fun u rvu hu _ hId => hNot (Or.inl ⟨u, rvu, hu, hId⟩)) hEv0 hHasBv
      · simp only [Env.set, beq_false_of_ne hEq, Bool.false_eq_true, ↓reduceIte] at hv
        exact Or.inl ⟨v, rv, hv, hV⟩
    · rcases List.mem_cons.mp hf with rfl | htl
      · cases hF
      · exact Or.inr ⟨f, htl, hF⟩
  | @step_cloneBuffer _ _ _ _ sym _ _ _ hAt hLk
  | @step_cropBuffer _ _ _ _ sym _ _ _ _ _ _ hAt hLk _
  | @step_cropDim _ _ _ _ sym _ _ _ _ _ _ _ hAt hLk _
  | @step_sliceBuffer _ _ _ _ sym _ _ _ _ _ _ hAt hLk _
  | @step_sliceDim _ _ _ _ sym _ _ _ _ _ _ _ hAt hLk _
  | @step_transpose _ _ _ _ sym _ _ _ _ hAt hLk =>
    rw [hAt, Option.some.injEq] at hOld; subst hOld; rw [hAtSelf rfl] at hHas
    rcases hHas with ⟨v, rv, hv, hV⟩ | ⟨f, hf, hF⟩
    · by_cases hEq : v = sym
      · subst hEq; simp only [Env.set, beq_self_eq_true, ↓reduceIte, Option.some.injEq] at hv; subst hv
        refine Or.inl ⟨_, _, env_eq_some_buf_of_lookupBuf hLk, ?_⟩
        first
        | exact hV
        | exact cropBuffer_backing_alloc_ef hV
        | exact cropDim_backing_alloc_ef hV
        | exact sliceBuffer_backing_alloc_ef hV
        | exact sliceDim_backing_alloc_ef hV
      · simp only [Env.set, beq_false_of_ne hEq, Bool.false_eq_true, ↓reduceIte] at hv
        exact Or.inl ⟨v, rv, hv, hV⟩
    · rcases List.mem_cons.mp hf with rfl | htl
      · cases hF
      · exact Or.inr ⟨f, htl, hF⟩

private theorem origTreeInv_step_alloc_lt {opEnv : OpEnv} {tid : TaskId} {isPar : Bool}
    {cs cs' : ConcState} (hInv : OrigTreeInv cs)
    (hWf : ∀ (i : Nat) (ts : TaskStatus), cs.tasks[i]? = some ts → ts.syncWellFormed = true)
    (hStep : NoFailStep opEnv tid isPar cs cs') :
    ∀ (i : Nat) (ts : TaskStatus), cs'.tasks[i]? = some ts → TaskAllocLt cs'.shared.heap.allocs.length ts := by
  have hLenGe := noFailStep_heap_len_ge hWf hStep
  have hSet : ∀ {tsX shX}, cs' = { cs.setTask tid tsX with shared := shX } →
      TaskAllocLt cs'.shared.heap.allocs.length tsX →
      ∀ (i : Nat) (ts : TaskStatus), cs'.tasks[i]? = some ts → TaskAllocLt cs'.shared.heap.allocs.length ts := by
    intro tsX shX hEq hTs i ts hi
    subst hEq; simp only [ConcState.setTask, List.getElem?_set] at hi
    by_cases hE : tid.id = i
    · subst hE; by_cases hlt : tid.id < cs.tasks.length
      · simp only [hlt, ↓reduceIte, Option.some.injEq] at hi; subst hi; exact hTs
      · simp only [hlt, ↓reduceIte] at hi; cases hi
    · simp only [hE, ↓reduceIte] at hi; exact taskAllocLt_mono hLenGe (hInv.alloc_lt i ts hi)
  cases hStep with
  | ret_done _ => exact hSet rfl trivial
  | ret_seq_nil hAt | ret_restoreEnv hAt | ret_loopNext_nil hAt | ret_joinLoop hAt _ _ =>
    have hOld := taskAllocLt_mono hLenGe (hInv.alloc_lt _ _ hAt)
    exact hSet rfl (fun f hf => hOld f (List.mem_cons_of_mem _ hf))
  | @ret_freeOnExit _ _ idF _ k hAt =>
    have hOld := taskAllocLt_mono hLenGe (hInv.alloc_lt _ _ hAt)
    have hEq : (cs.setTask tid (.returnOk k)).freeOnShared idF =
        { cs.setTask tid (.returnOk k) with shared := { cs.shared with heap := cs.shared.heap.freeIfAlive idF } } := rfl
    exact hSet hEq (fun f hf => hOld f (List.mem_cons_of_mem _ hf))
  | ret_seq_cons hAt =>
    have hOld := taskAllocLt_mono hLenGe (hInv.alloc_lt _ _ hAt)
    have hHead : EnvAllocLt _ _ := hOld _ List.mem_cons_self
    exact hSet rfl ⟨hHead, fun f hf => by
      rcases List.mem_cons.mp hf with rfl | htl
      · exact hHead
      · exact hOld f (List.mem_cons_of_mem _ htl)⟩
  | ret_loopNext_cons hAt =>
    have hOld := taskAllocLt_mono hLenGe (hInv.alloc_lt _ _ hAt)
    have hHead : EnvAllocLt _ _ := hOld _ List.mem_cons_self
    exact hSet rfl ⟨envAllocLt_set_val_ef hHead trivial, fun f hf => by
      rcases List.mem_cons.mp hf with rfl | htl
      · exact hHead
      · exact hOld f (List.mem_cons_of_mem _ htl)⟩
  | step_nop hAt | step_call_ok hAt _ _ _ _ _ | step_copy hAt _ _ _ _ | step_check_pass hAt _ _ =>
    exact hSet rfl (taskAllocLt_mono hLenGe (hInv.alloc_lt _ _ hAt)).2
  | step_block hAt | step_loop_serial hAt _ _ _ _ =>
    have hOld := taskAllocLt_mono hLenGe (hInv.alloc_lt _ _ hAt)
    exact hSet rfl (fun f hf => by rcases List.mem_cons.mp hf with rfl | htl; exact hOld.1; exact hOld.2 f htl)
  | @step_loop_parallel _ _ env k sym maxW bnd stp body mw stepV iv iters sh₁ sh₂ sh₃ hAt _ _ _ _ _ _ =>
    have hOld := taskAllocLt_mono hLenGe (hInv.alloc_lt _ _ hAt)
    intro i ts hi
    simp only [spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask, List.getElem?_set] at hi
    by_cases hE : tid.id = i
    · subst hE; by_cases hlt : tid.id < (cs.tasks ++ iters.map fun iv0 =>
          let (wBody, wEnv) := initWorkerTask env body (some sym); TaskStatus.running wBody (wEnv.set sym (.int iv0)) []).length
      · simp only [hlt, ↓reduceIte, Option.some.injEq] at hi; subst hi
        exact fun f hf => by rcases List.mem_cons.mp hf with rfl | htl; exact hOld.1; exact hOld.2 f htl
      · simp only [hlt, ↓reduceIte] at hi; cases hi
    · simp only [hE, ↓reduceIte] at hi
      by_cases hlt : i < cs.tasks.length
      · rw [List.getElem?_append_left hlt] at hi; exact taskAllocLt_mono hLenGe (hInv.alloc_lt i ts hi)
      · rw [List.getElem?_append_right (by omega), List.getElem?_map] at hi
        cases hm : iters[i - cs.tasks.length]? with
        | none => simp [hm] at hi
        | some iv0 =>
          simp only [hm, Option.map_some, Option.some.injEq] at hi; subst hi
          have hInitW : ∀ e0 s0 ex?, EnvAllocLt sh₃.heap.allocs.length e0 → EnvAllocLt sh₃.heap.allocs.length (initWorkerTask e0 s0 ex?).2 := by
            intro e0 s0 ex? hE0; cases s0 <;> try exact hE0
            rename_i ls _ isCl _ _; cases isCl <;> try exact hE0
            intro w r hr; simp only [initWorkerTask, Env.restrict] at hr; split at hr; exact hE0 w r hr; cases hr
          exact ⟨envAllocLt_set_val_ef (hInitW env body (some sym) hOld.1) trivial, fun _ h => by cases h⟩
  | @step_let _ _ env env₁ k lets body isCl isCo maxS sh₁ hAt hLets =>
    have hw := hWf _ _ hAt; simp only [TaskStatus.syncWellFormed, Bool.and_eq_true, stmtSyncWellFormed] at hw
    have hOld := taskAllocLt_mono hLenGe (hInv.alloc_lt _ _ hAt)
    obtain ⟨h1, _⟩ := pure_eval_eq_st (fun a b => evalLetExprBindings_of_isPure _ _ _ _ a b _ hw.1.1) hLets; subst h1
    have hLetsTrue : evalLetExprBindings opEnv.exprFns (fun _ => true) env cs.shared lets = .ok (env₁, cs.shared) := by
      rw [evalLetExprBindings_of_isPure _ (fun _ => true) cs.isTaskDone env cs.shared cs.shared lets hw.1.1, hLets]; rfl
    have hL1 := envAllocLt_evalLets_ef lets hw.1.1 hOld.1 hLetsTrue
    have hApp : EnvAllocLt cs.shared.heap.allocs.length (applyLetEnv lets env₁ isCl) := by
      unfold applyLetEnv; split
      · intro w r hr; simp only [Env.restrict] at hr; split at hr; exact hL1 w r hr; cases hr
      · exact hL1
    exact hSet rfl ⟨hApp, fun f hf => by rcases List.mem_cons.mp hf with rfl | htl; exact hOld.1; exact hOld.2 f htl⟩
  | @step_allocate_ok _ _ env k sym storage elemSizeE dimExprs body elemSize rawDims idN bufN hAlloc sh₁ sh₂ hAt hEs hDs _ _ hAlc =>
    have hw := hWf _ _ hAt; simp only [TaskStatus.syncWellFormed, Bool.and_eq_true, stmtSyncWellFormed] at hw
    obtain ⟨h1, _⟩ := pure_eval_eq_st (fun a b => evalIntExpr_of_isPure (st₁ := a) (st₂ := b) hw.1.1.1) hEs; subst h1
    obtain ⟨h2, _⟩ := pure_eval_eq_st (fun a b => evalDimExprs_of_isPure (st₁ := a) (st₂ := b) hw.1.1.2) hDs; subst h2
    have hOld := taskAllocLt_mono hLenGe (hInv.alloc_lt _ _ hAt)
    unfold Heap.alloc at hAlc; simp only [Prod.mk.injEq] at hAlc
    have hIdLt : idN.id < hAlloc.allocs.length := by rw [← hAlc.1, ← hAlc.2.2]; simp
    have hBufLt : ValAllocLt hAlloc.allocs.length (.buf bufN) := fun id hBk => by
      rw [← hAlc.2.1] at hBk; simp only [BufBacking.alloc.injEq] at hBk; subst hBk; rw [← hAlc.2.2]; simp
    exact hSet rfl ⟨envAllocLt_set_val_ef hOld.1 hBufLt, fun f hf => by
      rcases List.mem_cons.mp hf with rfl | htl; exact ⟨hIdLt, hOld.1⟩; exact hOld.2 f htl⟩
  | @step_makeBuffer_ok _ _ env k sym baseE? elemSizeE? dimExprs body elemSize baseVal? rawDims buf sh₁ sh₂ sh₃ hAt hEs hBase hDs hMk _ =>
    have hw := hWf _ _ hAt; simp only [TaskStatus.syncWellFormed, Bool.and_eq_true, stmtSyncWellFormed] at hw
    obtain ⟨h1, _⟩ := pure_eval_eq_st (fun a b => evalOptIntExpr_of_isPure (st₁ := a) (st₂ := b) hw.1.1.1.2) hEs; subst h1
    have hOld := taskAllocLt_mono hLenGe (hInv.alloc_lt _ _ hAt)
    have hBufLt : ValAllocLt _ (.buf buf) := fun id hBk => by
      obtain ⟨bv, hBv, hHas⟩ := buildMakeBufferVal_alloc_ef hMk hBk
      cases baseE? with
      | none => rw [hBase.1] at hBv; cases hBv
      | some be =>
        obtain ⟨bv0, hEv0, hEq0⟩ := hBase; rw [hEq0, Option.some.injEq] at hBv; subst hBv
        have hEvTrue : evalExpr opEnv.exprFns (fun _ => true) env sh₂ be = .ok (bv0, sh₂) := by
          rw [evalExpr_of_isPure _ (fun _ => true) cs.isTaskDone env sh₂ cs.shared be hw.1.1.1.1, hEv0]; rfl
        have hLt := evalExpr_allocLt be hw.1.1.1.1 hOld.1 hEvTrue
        cases bv0 with
        | ptr op => cases op with | none => cases hHas | some _ => exact hLt id hHas
        | buf _ => exact hLt id hHas
        | int _ | task _ => simp [ValHasAllocId] at hHas
    exact hSet rfl ⟨envAllocLt_set_val_ef hOld.1 hBufLt, fun f hf => by
      rcases List.mem_cons.mp hf with rfl | htl; exact hOld.1; exact hOld.2 f htl⟩
  | step_cloneBuffer hAt hLk | step_cropBuffer hAt hLk _ | step_cropDim hAt hLk _
  | step_sliceBuffer hAt hLk _ | step_sliceDim hAt hLk _ | step_transpose hAt hLk =>
    have hOld := taskAllocLt_mono hLenGe (hInv.alloc_lt _ _ hAt)
    refine hSet rfl ⟨envAllocLt_set_val_ef hOld.1 (fun id hBk => envAllocLt_lookupBuf_ef hOld.1 hLk id ?_), fun f hf => by
      rcases List.mem_cons.mp hf with rfl | htl; exact hOld.1; exact hOld.2 f htl⟩
    first
    | exact hBk
    | exact cropBuffer_backing_alloc_ef hBk
    | exact cropDim_backing_alloc_ef hBk
    | exact sliceBuffer_backing_alloc_ef hBk
    | exact sliceDim_backing_alloc_ef hBk

/-! ### Section 3: `free_bound`, `free_disjoint`, `join_lt`, and `child_chain` Preservation -/

private theorem origTreeInv_step_free_and_join {opEnv : OpEnv} {tid : TaskId} {isPar : Bool}
    {cs cs' : ConcState} (hInv : OrigTreeInv cs)
    (hWf : ∀ (i : Nat) (ts : TaskStatus), cs.tasks[i]? = some ts → ts.syncWellFormed = true)
    (hStep : NoFailStep opEnv tid isPar cs cs') :
    (∀ (i : Nat) (ts : TaskStatus), cs'.tasks[i]? = some ts → TaskFreeBoundLt ts) ∧
    (∀ (i j : Nat) (tsI tsJ : TaskStatus) (id : AllocId),
      cs'.tasks[i]? = some tsI → cs'.tasks[j]? = some tsJ →
      id ∈ TaskFreeIds tsI → id ∈ TaskFreeIds tsJ → i = j) ∧
    (∀ (i : Nat) (ts : TaskStatus) k chs e c,
      cs'.tasks[i]? = some ts → TaskStack ts = some k → .joinLoop chs e ∈ k → c ∈ chs →
      i < c.id ∧ c.id < cs'.tasks.length) := by
  have hSameLen : ∀ {tsX shX}, cs' = { cs.setTask tid tsX with shared := shX } →
      TaskFreeBoundLt tsX →
      (∀ id ∈ TaskFreeIds tsX, ∃ tsOld, cs.tasks[tid.id]? = some tsOld ∧ (id ∈ TaskFreeIds tsOld ∨ id.id = cs.shared.heap.allocs.length)) →
      (∀ k chs e c, TaskStack tsX = some k → .joinLoop chs e ∈ k → c ∈ chs →
        ∃ tsOld kOld, cs.tasks[tid.id]? = some tsOld ∧ TaskStack tsOld = some kOld ∧ .joinLoop chs e ∈ kOld) →
      (∀ (i : Nat) (ts : TaskStatus), cs'.tasks[i]? = some ts → TaskFreeBoundLt ts) ∧
      (∀ (i j : Nat) (tsI tsJ : TaskStatus) (id : AllocId),
        cs'.tasks[i]? = some tsI → cs'.tasks[j]? = some tsJ →
        id ∈ TaskFreeIds tsI → id ∈ TaskFreeIds tsJ → i = j) ∧
      (∀ (i : Nat) (ts : TaskStatus) k chs e c,
        cs'.tasks[i]? = some ts → TaskStack ts = some k → .joinLoop chs e ∈ k → c ∈ chs →
        i < c.id ∧ c.id < cs'.tasks.length) := by
    intro tsX shX hEq hFB hIds hJn; subst hEq
    refine ⟨fun i ts hi => ?_, fun i j tsI tsJ id hi hj hmI hmJ => ?_, fun i ts k chs e c hi hStk hMem hc => ?_⟩
    · simp only [ConcState.setTask, List.getElem?_set] at hi
      by_cases hE : tid.id = i
      · subst hE; by_cases hlt : tid.id < cs.tasks.length
        · simp only [hlt, ↓reduceIte, Option.some.injEq] at hi; subst hi; exact hFB
        · simp only [hlt, ↓reduceIte] at hi; cases hi
      · simp only [hE, ↓reduceIte] at hi; exact hInv.free_bound i ts hi
    · simp only [ConcState.setTask, List.getElem?_set] at hi hj
      by_cases hEi : tid.id = i <;> by_cases hEj : tid.id = j
      · omega
      · subst hEi; by_cases hlt : tid.id < cs.tasks.length
        swap; · simp only [hlt, ↓reduceIte] at hi; cases hi
        simp only [hlt, ↓reduceIte, Option.some.injEq] at hi; subst hi
        simp only [hEj, ↓reduceIte] at hj
        obtain ⟨tsOld, hOld, hOr⟩ := hIds id hmI
        rcases hOr with hInOld | hFresh
        · exact hInv.free_disjoint tid.id j tsOld tsJ id hOld hj hInOld hmJ
        · have hLtJ : id.id < cs.shared.heap.allocs.length := by
            have hA := hInv.alloc_lt j tsJ hj
            cases tsJ with
            | done _ | unwindFail _ _ => cases hmJ
            | returnOk k => exact kontFreeIds_lt_of_allocLt hA id hmJ
            | running _ _ k => exact kontFreeIds_lt_of_allocLt hA.2 id hmJ
          omega
      · subst hEj; by_cases hlt : tid.id < cs.tasks.length
        swap; · simp only [hlt, ↓reduceIte] at hj; cases hj
        simp only [hlt, ↓reduceIte, Option.some.injEq] at hj; subst hj
        simp only [hEi, ↓reduceIte] at hi
        obtain ⟨tsOld, hOld, hOr⟩ := hIds id hmJ
        rcases hOr with hInOld | hFresh
        · exact hInv.free_disjoint i tid.id tsI tsOld id hi hOld hmI hInOld
        · have hLtI : id.id < cs.shared.heap.allocs.length := by
            have hA := hInv.alloc_lt i tsI hi
            cases tsI with
            | done _ | unwindFail _ _ => cases hmI
            | returnOk k => exact kontFreeIds_lt_of_allocLt hA id hmI
            | running _ _ k => exact kontFreeIds_lt_of_allocLt hA.2 id hmI
          omega
      · simp only [hEi, hEj, ↓reduceIte] at hi hj
        exact hInv.free_disjoint i j tsI tsJ id hi hj hmI hmJ
    · simp only [ConcState.setTask, List.getElem?_set, List.length_set] at hi ⊢
      by_cases hE : tid.id = i
      · subst hE; by_cases hlt : tid.id < cs.tasks.length
        swap; · simp only [hlt, ↓reduceIte] at hi; cases hi
        simp only [hlt, ↓reduceIte, Option.some.injEq] at hi; subst hi
        obtain ⟨tsOld, kOld, hOld, hStkO, hMemO⟩ := hJn k chs e c hStk hMem hc
        exact hInv.join_lt tid.id tsOld kOld chs e c hOld hStkO hMemO hc
      · simp only [hE, ↓reduceIte] at hi
        exact hInv.join_lt i ts k chs e c hi hStk hMem hc
  cases hStep with
  | ret_done _ =>
    exact hSameLen rfl trivial (fun _ h => by cases h) (fun _ _ _ _ h => by simp [TaskStack] at h)
  | ret_seq_nil hAt | ret_restoreEnv hAt | ret_loopNext_nil hAt | ret_joinLoop hAt _ _ =>
    have hFB0 := hInv.free_bound _ _ hAt
    exact hSameLen rfl hFB0
      (fun _ hm => ⟨_, hAt, Or.inl hm⟩)
      (fun _ _ _ _ hStk hMem _ => by simp only [TaskStack, Option.some.injEq] at hStk; subst hStk; exact ⟨_, _, hAt, rfl, List.mem_cons_of_mem _ hMem⟩)
  | @ret_freeOnExit _ _ idF _ k hAt =>
    have hFB0 := hInv.free_bound _ _ hAt
    have hEq : (cs.setTask tid (.returnOk k)).freeOnShared idF =
        { cs.setTask tid (.returnOk k) with shared := { cs.shared with heap := cs.shared.heap.freeIfAlive idF } } := rfl
    exact hSameLen hEq hFB0.2.2
      (fun _ hm => ⟨_, hAt, Or.inl (List.mem_cons_of_mem _ hm)⟩)
      (fun _ _ _ _ hStk hMem _ => by simp only [TaskStack, Option.some.injEq] at hStk; subst hStk; exact ⟨_, _, hAt, rfl, List.mem_cons_of_mem _ hMem⟩)
  | ret_seq_cons hAt | ret_loopNext_cons hAt =>
    have hFB0 := hInv.free_bound _ _ hAt
    exact hSameLen rfl hFB0
      (fun _ hm => ⟨_, hAt, Or.inl hm⟩)
      (fun _ _ _ _ hStk hMem _ => by
        simp only [TaskStack, Option.some.injEq] at hStk; subst hStk
        rcases List.mem_cons.mp hMem with hC | htl
        · cases hC
        · exact ⟨_, _, hAt, rfl, List.mem_cons_of_mem _ htl⟩)
  | step_nop hAt | step_call_ok hAt _ _ _ _ _ | step_copy hAt _ _ _ _ | step_check_pass hAt _ _ =>
    have hFB0 := hInv.free_bound _ _ hAt
    exact hSameLen rfl hFB0
      (fun _ hm => ⟨_, hAt, Or.inl hm⟩)
      (fun _ _ _ _ hStk hMem _ => by simp only [TaskStack, Option.some.injEq] at hStk; subst hStk; exact ⟨_, _, hAt, rfl, hMem⟩)
  | step_block hAt | step_loop_serial hAt _ _ _ _ | step_let hAt _ | step_makeBuffer_ok hAt _ _ _ _ _
  | step_cloneBuffer hAt _ | step_cropBuffer hAt _ _ | step_cropDim hAt _ _
  | step_sliceBuffer hAt _ _ | step_sliceDim hAt _ _ | step_transpose hAt _ =>
    have hFB0 := hInv.free_bound _ _ hAt
    exact hSameLen rfl hFB0
      (fun _ hm => ⟨_, hAt, Or.inl hm⟩)
      (fun _ _ _ _ hStk hMem _ => by
        simp only [TaskStack, Option.some.injEq] at hStk; subst hStk
        rcases List.mem_cons.mp hMem with hC | htl
        · cases hC
        · exact ⟨_, _, hAt, rfl, htl⟩)
  | @step_allocate_ok _ _ env k sym storage elemSizeE dimExprs body elemSize rawDims idN bufN hAlloc sh₁ sh₂ hAt hEs hDs _ _ hAlc =>
    have hw := hWf _ _ hAt; simp only [TaskStatus.syncWellFormed, Bool.and_eq_true, stmtSyncWellFormed] at hw
    obtain ⟨h1, _⟩ := pure_eval_eq_st (fun a b => evalIntExpr_of_isPure (st₁ := a) (st₂ := b) hw.1.1.1) hEs; subst h1
    obtain ⟨h2, _⟩ := pure_eval_eq_st (fun a b => evalDimExprs_of_isPure (st₁ := a) (st₂ := b) hw.1.1.2) hDs; subst h2
    have hIdEq : idN = (⟨cs.shared.heap.allocs.length⟩ : AllocId) := by
      unfold Heap.alloc at hAlc; simp only [Prod.mk.injEq] at hAlc; exact hAlc.1.symm
    have hOldA := hInv.alloc_lt _ _ hAt
    have hFB0 := hInv.free_bound _ _ hAt
    refine hSameLen rfl ⟨by rw [hIdEq]; exact hOldA.1, by rw [hIdEq]; exact hOldA.2, hFB0⟩
      (fun x hm => by
        rcases List.mem_cons.mp hm with rfl | htl
        · exact ⟨_, hAt, Or.inr (congrArg AllocId.id hIdEq)⟩
        · exact ⟨_, hAt, Or.inl htl⟩)
      (fun _ _ _ _ hStk hMem _ => by
        simp only [TaskStack, Option.some.injEq] at hStk; subst hStk
        rcases List.mem_cons.mp hMem with hC | htl
        · cases hC
        · exact ⟨_, _, hAt, rfl, htl⟩)
  | @step_loop_parallel _ _ env k sym maxW bnd stp body mw stepV iv iters sh₁ sh₂ sh₃ hAt _ _ _ _ _ _ =>
    have hTidLt := (List.getElem?_eq_some_iff.mp hAt).1
    have hAtNew : ∀ (i : Nat) (ts : TaskStatus),
        (spawnParallelLoop cs sh₃ tid env k sym body iters).tasks[i]? = some ts →
        (i = tid.id ∧ ts = .returnOk (.joinLoop ((List.range iters.length).map fun m => ⟨cs.tasks.length + m⟩) env :: k)) ∨
        (i < cs.tasks.length ∧ i ≠ tid.id ∧ cs.tasks[i]? = some ts) ∨
        (cs.tasks.length ≤ i ∧ ∃ s0 e0, ts = .running s0 e0 []) := by
      intro i ts hi
      simp only [spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask, List.getElem?_set, List.length_map] at hi
      by_cases hE : tid.id = i
      · subst hE
        have hlt : tid.id < (cs.tasks ++ iters.map fun iv0 =>
            let (wBody, wEnv) := initWorkerTask env body (some sym); TaskStatus.running wBody (wEnv.set sym (.int iv0)) []).length := by
          simp; omega
        simp only [hlt, ↓reduceIte, Option.some.injEq] at hi; exact Or.inl ⟨rfl, hi.symm⟩
      · simp only [hE, ↓reduceIte] at hi
        by_cases hlt : i < cs.tasks.length
        · rw [List.getElem?_append_left hlt] at hi; exact Or.inr (Or.inl ⟨hlt, Ne.symm hE, hi⟩)
        · rw [List.getElem?_append_right (by omega), List.getElem?_map] at hi
          cases hm : iters[i - cs.tasks.length]? with
          | none => simp [hm] at hi
          | some _ => simp only [hm, Option.map_some, Option.some.injEq] at hi; exact Or.inr (Or.inr ⟨by omega, _, _, hi.symm⟩)
    refine ⟨fun i ts hi => ?_, fun i j tsI tsJ id hi hj hmI hmJ => ?_, fun i ts k0 chs e c hi hStk hMem hc => ?_⟩
    · rcases hAtNew i ts hi with ⟨_, rfl⟩ | ⟨_, _, hOld⟩ | ⟨_, _, _, rfl⟩
      · have hFB0 := hInv.free_bound _ _ hAt; exact hFB0
      · exact hInv.free_bound i ts hOld
      · trivial
    · rcases hAtNew i tsI hi with ⟨rfl, rfl⟩ | ⟨_, _, hOldI⟩ | ⟨_, _, _, rfl⟩
      · rcases hAtNew j tsJ hj with ⟨rfl, _⟩ | ⟨_, _, hOldJ⟩ | ⟨_, _, _, rfl⟩
        · rfl
        · exact hInv.free_disjoint _ _ _ _ id hAt hOldJ hmI hmJ
        · cases hmJ
      · rcases hAtNew j tsJ hj with ⟨rfl, rfl⟩ | ⟨_, _, hOldJ⟩ | ⟨_, _, _, rfl⟩
        · exact hInv.free_disjoint _ _ _ _ id hOldI hAt hmI hmJ
        · exact hInv.free_disjoint _ _ _ _ id hOldI hOldJ hmI hmJ
        · cases hmJ
      · cases hmI
    · rcases hAtNew i ts hi with ⟨rfl, rfl⟩ | ⟨_, _, hOld⟩ | ⟨_, _, _, rfl⟩
      · simp only [TaskStack, Option.some.injEq] at hStk; subst hStk
        rcases List.mem_cons.mp hMem with hEqJ | htl
        · cases hEqJ; obtain ⟨m, hm, rfl⟩ := List.mem_map.mp hc
          rw [List.mem_range] at hm
          simp only [spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask, List.length_set, List.length_append, List.length_map]
          exact ⟨by omega, by omega⟩
        · obtain ⟨h1, h2⟩ := hInv.join_lt _ _ _ _ _ c hAt rfl htl hc
          simp only [spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask, List.length_set, List.length_append]
          exact ⟨h1, by omega⟩
      · obtain ⟨h1, h2⟩ := hInv.join_lt i ts k0 chs e c hOld hStk hMem hc
        simp only [spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask, List.length_set, List.length_append]
        exact ⟨h1, by omega⟩
      · simp only [TaskStack, Option.some.injEq] at hStk; subst hStk; cases hMem

private theorem step_preserves_joinWithId {opEnv : OpEnv} {tid : TaskId} {isPar : Bool}
    {cs cs' : ConcState} (hStep : NoFailStep opEnv tid isPar cs cs')
    {p : Nat} {tsP : TaskStatus} {id' : AllocId} {c : TaskId}
    (hAtP : cs.tasks[p]? = some tsP) (hJoin : TaskHasJoinWithId id' tsP c)
    (hChildHas : ∃ tsC, cs.tasks[c.id]? = some tsC ∧ TaskHasId id' tsC) :
    ∃ tsP', cs'.tasks[p]? = some tsP' ∧ TaskHasJoinWithId id' tsP' c := by
  obtain ⟨kP, chs, eP, hStkP, hMemP, hc, hEP⟩ := hJoin
  obtain ⟨tsC, hAtC, hHasC⟩ := hChildHas
  by_cases hEqP : p = tid.id
  · subst hEqP
    cases hStep with
    | ret_done hAt => rw [hAt, Option.some.injEq] at hAtP; subst hAtP; simp [TaskStack] at hStkP; subst hStkP; cases hMemP
    | ret_joinLoop hAt hAll _ =>
      rw [hAt, Option.some.injEq] at hAtP; subst hAtP; simp only [TaskStack, Option.some.injEq] at hStkP; subst hStkP
      rcases List.mem_cons.mp hMemP with hEqJ | htl
      · cases hEqJ; have hDone := List.all_eq_true.mp hAll c hc
        unfold ConcState.isTaskDone at hDone; rw [hAtC] at hDone
        cases tsC <;> simp at hDone; cases hHasC
      · exact ⟨_, concSetTask_getElem?_self hAt, _, chs, eP, rfl, htl, hc, hEP⟩
    | ret_seq_nil hAt | ret_restoreEnv hAt | ret_loopNext_nil hAt =>
      rw [hAt, Option.some.injEq] at hAtP; subst hAtP; simp only [TaskStack, Option.some.injEq] at hStkP; subst hStkP
      rcases List.mem_cons.mp hMemP with hC | htl
      · cases hC
      · exact ⟨_, concSetTask_getElem?_self hAt, _, chs, eP, rfl, htl, hc, hEP⟩
    | @ret_freeOnExit _ _ idF _ k hAt =>
      rw [hAt, Option.some.injEq] at hAtP; subst hAtP; simp only [TaskStack, Option.some.injEq] at hStkP; subst hStkP
      rcases List.mem_cons.mp hMemP with hC | htl
      · cases hC
      · have hSelf : ((cs.setTask tid (.returnOk k)).freeOnShared idF).tasks[tid.id]? = some (.returnOk k) := by
          exact concSetTask_getElem?_self hAt
        exact ⟨_, hSelf, _, chs, eP, rfl, htl, hc, hEP⟩
    | ret_seq_cons hAt | ret_loopNext_cons hAt =>
      rw [hAt, Option.some.injEq] at hAtP; subst hAtP; simp only [TaskStack, Option.some.injEq] at hStkP; subst hStkP
      rcases List.mem_cons.mp hMemP with hC | htl
      · cases hC
      · exact ⟨_, concSetTask_getElem?_self hAt, _, chs, eP, rfl, List.mem_cons_of_mem _ htl, hc, hEP⟩
    | step_nop hAt | step_call_ok hAt _ _ _ _ _ | step_copy hAt _ _ _ _ | step_check_pass hAt _ _ =>
      rw [hAt, Option.some.injEq] at hAtP; subst hAtP; simp only [TaskStack, Option.some.injEq] at hStkP; subst hStkP
      exact ⟨_, concSetTask_getElem?_self hAt, _, chs, eP, rfl, hMemP, hc, hEP⟩
    | step_block hAt | step_loop_serial hAt _ _ _ _ | step_let hAt _ | step_allocate_ok hAt _ _ _ _ _
    | step_makeBuffer_ok hAt _ _ _ _ _ | step_cloneBuffer hAt _ | step_cropBuffer hAt _ _
    | step_cropDim hAt _ _ | step_sliceBuffer hAt _ _ | step_sliceDim hAt _ _ | step_transpose hAt _ =>
      rw [hAt, Option.some.injEq] at hAtP; subst hAtP; simp only [TaskStack, Option.some.injEq] at hStkP; subst hStkP
      exact ⟨_, concSetTask_getElem?_self hAt, _, chs, eP, rfl, List.mem_cons_of_mem _ hMemP, hc, hEP⟩
    | @step_loop_parallel _ _ env k sym _ _ _ body _ _ _ iters _ _ sh₃ hAt _ _ _ _ _ _ =>
      rw [hAt, Option.some.injEq] at hAtP; subst hAtP; simp only [TaskStack, Option.some.injEq] at hStkP; subst hStkP
      have hlt := (List.getElem?_eq_some_iff.mp hAt).1
      have hSelf : (spawnParallelLoop cs sh₃ tid env k sym body iters).tasks[tid.id]? =
          some (.returnOk (.joinLoop ((List.range iters.length).map fun m => ⟨cs.tasks.length + m⟩) env :: k)) := by
        simp [spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask, Nat.lt_of_lt_of_le hlt (Nat.le_add_right _ _)]
      exact ⟨_, hSelf, _, chs, eP, rfl, List.mem_cons_of_mem _ hMemP, hc, hEP⟩
  · have hSame : cs'.tasks[p]? = cs.tasks[p]? := by
      cases hStep <;> try (simp [ConcState.freeOnShared, ConcState.setTask, Ne.symm hEqP])
      simp only [spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask, List.getElem?_set, Ne.symm hEqP, ↓reduceIte]
      exact List.getElem?_append_left (List.getElem?_eq_some_iff.mp hAtP).1
    exact ⟨tsP, hSame ▸ hAtP, kP, chs, eP, hStkP, hMemP, hc, hEP⟩

private abbrev ChildChainPost (cs' : ConcState) (owner : Nat) (kTop : List KontFrame)
    (id : AllocId) (j : Nat) : Prop :=
  ∃ p < j, (p = owner ∧ HasJoinChild kTop ⟨j⟩) ∨
    (p ≠ owner ∧ ∃ tsP, cs'.tasks[p]? = some tsP ∧ TaskHasJoinWithId id tsP ⟨j⟩)

section ChildChain

variable {opEnv : OpEnv} {tid : TaskId} {isPar : Bool} {cs cs' : ConcState}

private theorem childChain_id_lt_of_old (hInv : OrigTreeInv cs) {owner : Nat} {tsO0 : TaskStatus}
    {kTop0 kBot : List KontFrame} {id : AllocId} {saved : Env}
    (hAtO0 : cs.tasks[owner]? = some tsO0)
    (hStkO0 : TaskStack tsO0 = some (kTop0 ++ .freeOnExit id saved :: kBot)) :
    id.id < cs.shared.heap.allocs.length := by
  have hA := hInv.alloc_lt owner tsO0 hAtO0
  have hK : KontAllocLt cs.shared.heap.allocs.length (kTop0 ++ .freeOnExit id saved :: kBot) := by
    cases tsO0 with
    | running _ _ _ => simp only [TaskStack, Option.some.injEq] at hStkO0; subst hStkO0; exact hA.2
    | returnOk _ => simp only [TaskStack, Option.some.injEq] at hStkO0; subst hStkO0; exact hA
    | done _ | unwindFail _ _ => simp [TaskStack] at hStkO0
  exact (hK (.freeOnExit id saved) (by simp)).1

private theorem childChain_lift_old (hInv : OrigTreeInv cs) (hStep : NoFailStep opEnv tid isPar cs cs')
    {owner j : Nat} {tsO0 : TaskStatus} {kTop kTop0 kBot : List KontFrame} {id : AllocId} {saved : Env}
    (hNe : j ≠ owner) (hAtO0 : cs.tasks[owner]? = some tsO0)
    (hStkO0 : TaskStack tsO0 = some (kTop0 ++ .freeOnExit id saved :: kBot))
    (hTopPres : ∀ c, HasJoinChild kTop0 c → (∃ tsC, cs.tasks[c.id]? = some tsC ∧ TaskHasId id tsC) → HasJoinChild kTop c)
    (hJ0 : ∃ tsJ0, cs.tasks[j]? = some tsJ0 ∧ TaskHasId id tsJ0) :
    ChildChainPost cs' owner kTop id j := by
  obtain ⟨tsJ0, hAtJ0, hHasJ0⟩ := hJ0
  obtain ⟨p, hpLt, hCase⟩ := hInv.child_chain owner tsO0 kTop0 id saved kBot hAtO0 hStkO0 j tsJ0 hNe hAtJ0 hHasJ0
  refine ⟨p, hpLt, ?_⟩
  rcases hCase with ⟨rfl, hJn⟩ | ⟨hpNe, tsP, hAtP, hJn⟩
  · exact Or.inl ⟨rfl, hTopPres ⟨j⟩ hJn ⟨tsJ0, hAtJ0, hHasJ0⟩⟩
  · obtain ⟨tsP', hAtP', hJn'⟩ := step_preserves_joinWithId hStep hAtP hJn ⟨tsJ0, hAtJ0, hHasJ0⟩
    exact Or.inr ⟨hpNe, tsP', hAtP', hJn'⟩

private theorem origTreeInv_step_child_chain_parallel (hInv : OrigTreeInv cs)
    (hWf : ∀ (i : Nat) (ts : TaskStatus), cs.tasks[i]? = some ts → ts.syncWellFormed = true)
    {env : Env} {k : List KontFrame} {sym : Var} {maxW : Expr} {bnd : IntervalExpr}
    {stp : Option Expr} {body : Stmt} {iters : List Int} {sh₃ : RuntimeState}
    (hAt : cs.tasks[tid.id]? = some (.running (.loop sym maxW bnd stp body) env k))
    (hParStep : NoFailStep opEnv tid true cs (spawnParallelLoop cs sh₃ tid env k sym body iters))
    {owner j : Nat} {tsO tsJ : TaskStatus} {kTop kBot : List KontFrame} {id : AllocId} {saved : Env}
    (hAtO : (spawnParallelLoop cs sh₃ tid env k sym body iters).tasks[owner]? = some tsO)
    (hStkO : TaskStack tsO = some (kTop ++ .freeOnExit id saved :: kBot))
    (hNe : j ≠ owner)
    (hAtJ : (spawnParallelLoop cs sh₃ tid env k sym body iters).tasks[j]? = some tsJ)
    (hHasJ : TaskHasId id tsJ) :
    ChildChainPost (spawnParallelLoop cs sh₃ tid env k sym body iters) owner kTop id j := by
  have hTidLt := (List.getElem?_eq_some_iff.mp hAt).1
  have hAtO0 : ∃ tsO0 kTop0, cs.tasks[owner]? = some tsO0 ∧
      TaskStack tsO0 = some (kTop0 ++ .freeOnExit id saved :: kBot) ∧
      (∀ c, HasJoinChild kTop0 c → HasJoinChild kTop c) ∧
      (owner = tid.id → ∀ c ∈ (List.range iters.length).map (fun m => (⟨cs.tasks.length + m⟩ : TaskId)), HasJoinChild kTop c) := by
    simp only [spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask, List.getElem?_set, List.length_map] at hAtO
    by_cases hE : tid.id = owner
    · subst hE
      have hltLen : tid.id < (cs.tasks ++ iters.map fun iv0 =>
          let (wBody, wEnv) := initWorkerTask env body (some sym); TaskStatus.running wBody (wEnv.set sym (.int iv0)) []).length := by
        simp; omega
      simp only [↓reduceIte, hltLen, Option.some.injEq] at hAtO; subst hAtO
      simp only [TaskStack, Option.some.injEq] at hStkO
      cases kTop with
      | nil => simp at hStkO
      | cons f rest =>
        simp only [List.cons_append, List.cons.injEq] at hStkO; rcases hStkO with ⟨rfl, rfl⟩
        exact ⟨_, rest, hAt, rfl, fun _ ⟨chs, e, hm, hc⟩ => ⟨chs, e, List.mem_cons_of_mem _ hm, hc⟩,
          fun _ c hc => ⟨_, _, List.mem_cons_self, hc⟩⟩
    · simp only [hE, ↓reduceIte] at hAtO
      by_cases hlt : owner < cs.tasks.length
      · rw [List.getElem?_append_left hlt] at hAtO
        exact ⟨tsO, kTop, hAtO, hStkO, fun _ h => h, fun e => absurd e.symm hE⟩
      · rw [List.getElem?_append_right (by omega), List.getElem?_map] at hAtO
        cases hm : iters[owner - cs.tasks.length]? with
        | none => simp [hm] at hAtO
        | some _ => simp only [hm, Option.map_some, Option.some.injEq] at hAtO; subst hAtO; simp [TaskStack] at hStkO
  obtain ⟨tsO0, kTop0, hO0, hStk0, hPresTop, hOwnerNew⟩ := hAtO0
  have hIdLt := childChain_id_lt_of_old hInv hO0 hStk0
  by_cases hJOld : j < cs.tasks.length
  · have hJ0 : ∃ tsJ0, cs.tasks[j]? = some tsJ0 ∧ TaskHasId id tsJ0 := by
      by_cases hEj : j = tid.id
      · subst hEj; exact ⟨_, hAt, task_step_preserves_not_hasId hWf hIdLt hParStep hAt hAtJ hHasJ⟩
      · simp only [spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask, List.getElem?_set,
          Ne.symm hEj, ↓reduceIte, List.getElem?_append_left hJOld] at hAtJ
        exact ⟨tsJ, hAtJ, hHasJ⟩
    exact childChain_lift_old hInv hParStep hNe hO0 hStk0 (fun c h _ => hPresTop c h) hJ0
  · have hNeT : tid.id ≠ j := by omega
    simp only [spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask, List.getElem?_set,
      hNeT, ↓reduceIte, List.getElem?_append_right (Nat.le_of_not_lt hJOld), List.getElem?_map] at hAtJ
    cases hm : iters[j - cs.tasks.length]? with
    | none => simp [hm] at hAtJ
    | some iv0 =>
      have hMemCh : (⟨j⟩ : TaskId) ∈ (List.range iters.length).map (fun m => (⟨cs.tasks.length + m⟩ : TaskId)) :=
        List.mem_map.mpr ⟨j - cs.tasks.length, List.mem_range.mpr (List.getElem?_eq_some_iff.mp hm).1, congrArg TaskId.mk (by omega)⟩
      simp only [hm, Option.map_some, Option.some.injEq] at hAtJ; subst hAtJ
      have hEnvTid : EnvHasId id env := by
        have hSubE : ∀ e0 s0 ex?, EnvHasId id (initWorkerTask e0 s0 ex?).2 → EnvHasId id e0 := by
          intro e0 s0 ex? ⟨v, rv, hv, hV⟩; cases s0 <;> try exact ⟨v, rv, hv, hV⟩
          rename_i ls _ isCl _ _; cases isCl <;> try exact ⟨v, rv, hv, hV⟩
          simp only [initWorkerTask, Env.restrict] at hv; split at hv; exact ⟨v, rv, hv, hV⟩; cases hv
        rcases hHasJ with ⟨v, rv, hv, hV⟩ | ⟨_, hf, _⟩
        · apply hSubE env body (some sym)
          by_cases hEq : v = sym
          · subst hEq; simp [Env.set] at hv; subst hv; cases hV
          · simp [Env.set, hEq] at hv; exact ⟨v, rv, hv, hV⟩
        · cases hf
      refine ⟨tid.id, by omega, ?_⟩
      by_cases hET : tid.id = owner
      · exact Or.inl ⟨hET, hOwnerNew hET.symm ⟨j⟩ hMemCh⟩
      · have hSelf : (spawnParallelLoop cs sh₃ tid env k sym body iters).tasks[tid.id]? =
            some (.returnOk (.joinLoop ((List.range iters.length).map fun m => ⟨cs.tasks.length + m⟩) env :: k)) := by
          simp [spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask, Nat.lt_of_lt_of_le hTidLt (Nat.le_add_right _ _)]
        exact Or.inr ⟨hET, _, hSelf, _, _, _, rfl, List.mem_cons_self, hMemCh, hEnvTid⟩

private theorem origTreeInv_step_child_chain (hInv : OrigTreeInv cs)
    (hWf : ∀ (i : Nat) (ts : TaskStatus), cs.tasks[i]? = some ts → ts.syncWellFormed = true)
    (hStep : NoFailStep opEnv tid isPar cs cs') :
    ∀ (owner : Nat) (tsO : TaskStatus) kTop id saved kBot,
      cs'.tasks[owner]? = some tsO → TaskStack tsO = some (kTop ++ .freeOnExit id saved :: kBot) →
      ∀ (j : Nat) (tsJ : TaskStatus), j ≠ owner → cs'.tasks[j]? = some tsJ → TaskHasId id tsJ →
      ChildChainPost cs' owner kTop id j := by
  intro owner tsO kTop id saved kBot hAtO hStkO j tsJ hNe hAtJ hHasJ
  have hLift := fun {tsO0 kTop0} =>
    childChain_lift_old hInv hStep (tsO0 := tsO0) (kTop := kTop) (kTop0 := kTop0) (kBot := kBot) (id := id) (saved := saved) hNe
  have hSame : ∀ {tsX shX}, cs' = { cs.setTask tid tsX with shared := shX } →
      id.id < cs.shared.heap.allocs.length → ∃ tsJ0, cs.tasks[j]? = some tsJ0 ∧ TaskHasId id tsJ0 := by
    intro tsX shX hEq hIdLt
    by_cases hEj : j = tid.id
    · subst hEj
      have hlt : tid.id < cs.tasks.length := by
        rw [hEq] at hAtJ; have := (List.getElem?_eq_some_iff.mp hAtJ).1; simp [ConcState.setTask] at this; exact this
      exact ⟨cs.tasks[tid.id]'hlt, List.getElem?_eq_getElem hlt,
        task_step_preserves_not_hasId hWf hIdLt hStep (List.getElem?_eq_getElem hlt) hAtJ hHasJ⟩
    · rw [hEq] at hAtJ; simp only [ConcState.setTask, List.getElem?_set, Ne.symm hEj, ↓reduceIte] at hAtJ
      exact ⟨tsJ, hAtJ, hHasJ⟩
  have hNonPar : ∀ {tsX shX}, cs' = { cs.setTask tid tsX with shared := shX } → owner ≠ tid.id →
      ChildChainPost cs' owner kTop id j := fun hEq hNeO => by
    have hAtO0 : cs.tasks[owner]? = some tsO := by
      rw [hEq] at hAtO; simp only [ConcState.setTask, List.getElem?_set, Ne.symm hNeO, ↓reduceIte] at hAtO; exact hAtO
    exact hLift hAtO0 hStkO (fun _ h _ => h) (hSame hEq (childChain_id_lt_of_old hInv hAtO0 hStkO))
  have hPopNonJoin : ∀ {shX} {f0 : KontFrame},
      cs' = { cs.setTask tid (.returnOk (kTop ++ .freeOnExit id saved :: kBot)) with shared := shX } →
      owner = tid.id → cs.tasks[tid.id]? = some (.returnOk (f0 :: kTop ++ .freeOnExit id saved :: kBot)) →
      (∀ chs e, f0 ≠ .joinLoop chs e) → ChildChainPost cs' owner kTop id j := by
    intro shX f0 hEq hEO hAt0 hNoJ; subst hEO
    exact hLift hAt0 (kTop0 := f0 :: kTop) rfl
      (fun _ ⟨chs, e, hm, hc⟩ _ => by rcases List.mem_cons.mp hm with hC | htl; exact absurd hC.symm (hNoJ chs e); exact ⟨chs, e, htl, hc⟩)
      (hSame hEq (childChain_id_lt_of_old hInv hAt0 (kTop0 := f0 :: kTop) rfl))
  have hReplNonJoin : ∀ {f0 f1 : KontFrame} {s1 : Stmt} {e1 : Env} {k1 : List KontFrame},
      cs' = cs.setTask tid (.running s1 e1 (f1 :: k1)) → owner = tid.id →
      cs.tasks[tid.id]? = some (.returnOk (f0 :: k1)) →
      (∀ chs e, f0 ≠ .joinLoop chs e) → (∀ id' s', f1 ≠ .freeOnExit id' s') →
      ChildChainPost cs' owner kTop id j := by
    intro f0 f1 s1 e1 k1 hEq hEO hAt0 hNoJ hNoF; subst hEO
    rw [hEq, concSetTask_getElem?_self hAt0, Option.some.injEq] at hAtO; subst hAtO
    simp only [TaskStack, Option.some.injEq] at hStkO
    cases kTop with
    | nil => simp only [List.nil_append, List.cons.injEq] at hStkO; exact absurd hStkO.1 (hNoF id saved)
    | cons f rest =>
      simp only [List.cons_append, List.cons.injEq] at hStkO; rcases hStkO with ⟨rfl, rfl⟩
      exact hLift hAt0 (kTop0 := f0 :: rest) rfl
        (fun _ ⟨chs, e, hm, hc⟩ _ => by rcases List.mem_cons.mp hm with hC | htl; exact absurd hC.symm (hNoJ chs e); exact ⟨chs, e, List.mem_cons_of_mem _ htl, hc⟩)
        (hSame hEq (childChain_id_lt_of_old hInv hAt0 (kTop0 := f0 :: rest) rfl))
  cases hStep with
  | ret_done hAt =>
    by_cases hE : owner = tid.id
    · subst hE; rw [concSetTask_getElem?_self hAt, Option.some.injEq] at hAtO; subst hAtO; simp [TaskStack] at hStkO
    · exact hNonPar rfl hE
  | ret_seq_nil hAt | ret_restoreEnv hAt | ret_loopNext_nil hAt =>
    by_cases hE : owner = tid.id
    · subst hE; rw [concSetTask_getElem?_self hAt, Option.some.injEq] at hAtO; subst hAtO
      simp only [TaskStack, Option.some.injEq] at hStkO; subst hStkO
      exact hPopNonJoin rfl rfl hAt (fun _ _ h => by cases h)
    · exact hNonPar rfl hE
  | @ret_freeOnExit _ _ idF savedF k hAt =>
    have hEq : (cs.setTask tid (.returnOk k)).freeOnShared idF =
        { cs.setTask tid (.returnOk k) with shared := { cs.shared with heap := cs.shared.heap.freeIfAlive idF } } := rfl
    by_cases hE : owner = tid.id
    · subst hE; rw [hEq, concSetTask_getElem?_self hAt, Option.some.injEq] at hAtO; subst hAtO
      simp only [TaskStack, Option.some.injEq] at hStkO; subst hStkO
      exact hPopNonJoin hEq rfl hAt (fun _ _ h => by cases h)
    · exact hNonPar hEq hE
  | @ret_joinLoop _ _ chs0 saved0 _ hAt hAll _ =>
    by_cases hE : owner = tid.id
    · subst hE; rw [concSetTask_getElem?_self hAt, Option.some.injEq] at hAtO; subst hAtO
      simp only [TaskStack, Option.some.injEq] at hStkO; subst hStkO
      have hStk0 : TaskStack (.returnOk (.joinLoop chs0 saved0 :: kTop ++ .freeOnExit id saved :: kBot)) =
          some ((.joinLoop chs0 saved0 :: kTop) ++ .freeOnExit id saved :: kBot) := rfl
      exact hLift hAt hStk0
        (fun c ⟨chs, e, hm, hc⟩ ⟨tsC, hAtC, hHasC⟩ => by
          rcases List.mem_cons.mp hm with hEqJ | htl
          · cases hEqJ; have hDone := List.all_eq_true.mp hAll c hc
            unfold ConcState.isTaskDone at hDone; rw [hAtC] at hDone
            cases tsC <;> simp at hDone; cases hHasC
          · exact ⟨chs, e, htl, hc⟩)
        (hSame rfl (childChain_id_lt_of_old hInv hAt hStk0))
    · exact hNonPar rfl hE
  | ret_seq_cons hAt | ret_loopNext_cons hAt =>
    by_cases hE : owner = tid.id
    · exact hReplNonJoin rfl hE hAt (fun _ _ h => by cases h) (fun _ _ h => by cases h)
    · exact hNonPar rfl hE
  | step_nop hAt | step_call_ok hAt _ _ _ _ _ | step_copy hAt _ _ _ _ | step_check_pass hAt _ _ =>
    by_cases hE : owner = tid.id
    · subst hE; rw [concSetTask_getElem?_self hAt, Option.some.injEq] at hAtO; subst hAtO
      simp only [TaskStack, Option.some.injEq] at hStkO; subst hStkO
      exact hLift hAt rfl (fun _ h _ => h) (hSame rfl (childChain_id_lt_of_old hInv hAt rfl))
    · exact hNonPar rfl hE
  | step_block hAt | step_loop_serial hAt _ _ _ _ | step_let hAt _ | step_makeBuffer_ok hAt _ _ _ _ _
  | step_cloneBuffer hAt _ | step_cropBuffer hAt _ _ | step_cropDim hAt _ _
  | step_sliceBuffer hAt _ _ | step_sliceDim hAt _ _ | step_transpose hAt _ =>
    by_cases hE : owner = tid.id
    · subst hE; rw [concSetTask_getElem?_self hAt, Option.some.injEq] at hAtO; subst hAtO
      simp only [TaskStack, Option.some.injEq] at hStkO
      cases kTop with
      | nil => simp at hStkO
      | cons f rest =>
        simp only [List.cons_append, List.cons.injEq] at hStkO; rcases hStkO with ⟨rfl, rfl⟩
        exact hLift hAt rfl (fun _ ⟨chs, e, hm, hc⟩ _ => ⟨chs, e, List.mem_cons_of_mem _ hm, hc⟩)
          (hSame rfl (childChain_id_lt_of_old hInv hAt rfl))
    · exact hNonPar rfl hE
  | @step_allocate_ok _ _ env k sym storage elemSizeE dimExprs body elemSize rawDims idN bufN hAlloc sh₁ sh₂ hAt hEs hDs _ _ hAlc =>
    have hw := hWf _ _ hAt; simp only [TaskStatus.syncWellFormed, Bool.and_eq_true, stmtSyncWellFormed] at hw
    obtain ⟨h1, _⟩ := pure_eval_eq_st (fun a b => evalIntExpr_of_isPure (st₁ := a) (st₂ := b) hw.1.1.1) hEs; subst h1
    obtain ⟨h2, _⟩ := pure_eval_eq_st (fun a b => evalDimExprs_of_isPure (st₁ := a) (st₂ := b) hw.1.1.2) hDs; subst h2
    by_cases hE : owner = tid.id
    · subst hE; rw [concSetTask_getElem?_self hAt, Option.some.injEq] at hAtO; subst hAtO
      simp only [TaskStack, Option.some.injEq] at hStkO
      cases kTop with
      | nil =>
        simp only [List.nil_append, List.cons.injEq, KontFrame.freeOnExit.injEq] at hStkO
        rcases hStkO with ⟨⟨hIdEq0, _⟩, _⟩; subst hIdEq0
        have hIdEq : idN = ⟨cs.shared.heap.allocs.length⟩ := by
          unfold Heap.alloc at hAlc; simp only [Prod.mk.injEq] at hAlc; exact hAlc.1.symm
        simp only [ConcState.setTask, List.getElem?_set, Ne.symm hNe, ↓reduceIte] at hAtJ
        exact absurd hHasJ (taskHasId_false_of_allocLt (hInv.alloc_lt j tsJ hAtJ) (by rw [hIdEq]))
      | cons f rest =>
        simp only [List.cons_append, List.cons.injEq] at hStkO; rcases hStkO with ⟨rfl, rfl⟩
        exact hLift hAt rfl (fun _ ⟨chs, e, hm, hc⟩ _ => ⟨chs, e, List.mem_cons_of_mem _ hm, hc⟩)
          (hSame rfl (childChain_id_lt_of_old hInv hAt rfl))
    · exact hNonPar rfl hE
  | step_loop_parallel hAt hMw hBnd hStp hIt hMwGt hItGt =>
    exact origTreeInv_step_child_chain_parallel hInv hWf hAt
      (.step_loop_parallel hAt hMw hBnd hStp hIt hMwGt hItGt) hAtO hStkO hNe hAtJ hHasJ

end ChildChain

/-- `OrigTreeInv` is preserved by every sync-well-formed `NoFailStep`. -/
theorem origTreeInv_step {opEnv : OpEnv} {tid : TaskId} {isPar : Bool}
    {cs cs' : ConcState} (hInv : OrigTreeInv cs)
    (hWf : ∀ (i : Nat) (ts : TaskStatus), cs.tasks[i]? = some ts → ts.syncWellFormed = true)
    (hStep : NoFailStep opEnv tid isPar cs cs') :
    OrigTreeInv cs' :=
  let ⟨hFB, hDisj, hJoin⟩ := origTreeInv_step_free_and_join hInv hWf hStep
  ⟨origTreeInv_step_alloc_lt hInv hWf hStep, hFB, hDisj, hJoin,
    origTreeInv_step_child_chain hInv hWf hStep⟩

end Slinky.Builder
