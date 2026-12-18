/-
Task-status independence, `NoFailStep` invariants (`ConcWf`, length monotonicity), and
`IdPerm` equivariance of `NoFailStep` and `NoFailTrace`.
-/

module

public import Slinky.Builder.Concurrency.SpecEnv

@[expose] public section

namespace Slinky.Builder

/-! ### Section 1: Task-Status Independence & `NoFailStep` Invariants -/

section TdIndep

theorem envValRel_refl (e : Env) : EnvValRel (fun id => some id) e e := fun v => by
  cases e v with
  | none => trivial
  | some rv =>
    cases rv with
    | int _ | task _ => rfl
    | ptr p =>
      cases p with
      | none => trivial
      | some bp => refine ⟨rfl, ?_⟩; cases bp.backing <;> simp [BackingRel]
    | buf b =>
      refine ⟨rfl, rfl, rfl, ?_⟩; cases b.backing <;> simp [BackingRel]

theorem evalIntExprList_pure_state_eq {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {env : Env} {st st' : RuntimeState} {es : List Expr} {vals : List Int}
    (hP : isPureExprList es = true)
    (hEv : evalIntExprList fnEnv td env st es = .ok (vals, st')) : st' = st :=
  (evalIntExprList_rel_ok hP (envValRel_refl env) hEv).1

theorem evalIntExprList_td (fnEnv : PureExprEnv) (td₁ td₂ : TaskId → Bool)
    {env : Env} {st : RuntimeState} {es : List Expr} (hP : isPureExprList es = true) :
    evalIntExprList fnEnv td₁ env st es = evalIntExprList fnEnv td₂ env st es := by
  rw [evalIntExprList_of_isPure fnEnv td₁ td₂ env st st es hP]
  cases h : evalIntExprList fnEnv td₂ env st es with
  | error _ => rfl
  | ok p =>
    rcases p with ⟨vs, s'⟩
    have hs := evalIntExprList_pure_state_eq hP h; subst hs; rfl

theorem evalOptIntExprList_td (fnEnv : PureExprEnv) (td₁ td₂ : TaskId → Bool)
    {env : Env} {st : RuntimeState} {es : List (Option Expr)} (hP : isPureExprOptList es = true) :
    evalOptIntExprList fnEnv td₁ env st es = evalOptIntExprList fnEnv td₂ env st es := by
  rw [evalOptIntExprList_of_isPure fnEnv td₁ td₂ env st st es hP]
  cases h : evalOptIntExprList fnEnv td₂ env st es with
  | error _ => rfl
  | ok p =>
    rcases p with ⟨vs, s'⟩
    have hs := (evalOptIntExprList_rel_ok hP (envValRel_refl env) h).1; subst hs; rfl

theorem evalLetExprBindings_td (fnEnv : PureExprEnv) (td₁ td₂ : TaskId → Bool)
    {env : Env} {st : RuntimeState} {lets : List (Var × Expr)} (hP : isPureExprLets lets = true) :
    evalLetExprBindings fnEnv td₁ env st lets = evalLetExprBindings fnEnv td₂ env st lets := by
  rw [evalLetExprBindings_of_isPure fnEnv td₁ td₂ env st st lets hP]
  cases h : evalLetExprBindings fnEnv td₂ env st lets with
  | error _ => rfl
  | ok p =>
    rcases p with ⟨e', s'⟩
    have hs := (evalLetExprBindings_rel_ok hP (envValRel_refl env) h).1; subst hs; rfl

theorem evalIntExpr_td (fnEnv : PureExprEnv) (td₁ td₂ : TaskId → Bool)
    {env : Env} {st : RuntimeState} {e : Expr} (hP : isPureExpr e = true) :
    evalIntExpr fnEnv td₁ env st e = evalIntExpr fnEnv td₂ env st e := by
  simp only [evalIntExpr, evalExpr_eq_evalPureExpr hP]

theorem evalOptIntExpr_td (fnEnv : PureExprEnv) (td₁ td₂ : TaskId → Bool)
    {env : Env} {st : RuntimeState} {oe : Option Expr} {defV : Int} (hP : isPureOptExpr oe = true) :
    evalOptIntExpr fnEnv td₁ env st oe defV = evalOptIntExpr fnEnv td₂ env st oe defV := by
  cases oe with
  | none => rfl
  | some e => exact evalIntExpr_td fnEnv td₁ td₂ hP

theorem evalIntervalExpr_td (fnEnv : PureExprEnv) (td₁ td₂ : TaskId → Bool)
    {env : Env} {st : RuntimeState} {iv : IntervalExpr} (hP : isPureIntervalExpr iv = true) :
    evalIntervalExpr fnEnv td₁ env st iv = evalIntervalExpr fnEnv td₂ env st iv := by
  unfold isPureIntervalExpr at hP; simp only [Bool.and_eq_true] at hP
  unfold evalIntervalExpr
  cases hMin : iv.min with
  | none => rfl
  | some lo =>
    cases hMax : iv.max with
    | none => rfl
    | some hi =>
      simp only [hMin, hMax, isPureOptExpr] at hP
      simp only [bind, Except.bind, evalIntExpr_td fnEnv td₁ td₂ hP.1]
      cases evalIntExpr fnEnv td₂ env st lo with
      | error _ => rfl
      | ok _ => simp only [evalIntExpr_td fnEnv td₁ td₂ hP.2]

theorem evalIntervalExprWithDefault_td (fnEnv : PureExprEnv) (td₁ td₂ : TaskId → Bool)
    {env : Env} {st : RuntimeState} {iv : IntervalExpr} {defIv : Interval}
    (hP : isPureIntervalExpr iv = true) :
    evalIntervalExprWithDefault fnEnv td₁ env st iv defIv =
      evalIntervalExprWithDefault fnEnv td₂ env st iv defIv := by
  unfold isPureIntervalExpr at hP; simp only [Bool.and_eq_true] at hP
  unfold evalIntervalExprWithDefault
  simp only [bind, Except.bind, evalOptIntExpr_td fnEnv td₁ td₂ hP.1]
  cases evalOptIntExpr fnEnv td₂ env st iv.min defIv.min with
  | error _ => rfl
  | ok _ => simp only [evalOptIntExpr_td fnEnv td₁ td₂ hP.2]

theorem evalOptIntervalExpr_td (fnEnv : PureExprEnv) (td₁ td₂ : TaskId → Bool)
    {env : Env} {st : RuntimeState} {iv : IntervalExpr} (hP : isPureIntervalExpr iv = true) :
    evalOptIntervalExpr fnEnv td₁ env st iv = evalOptIntervalExpr fnEnv td₂ env st iv := by
  unfold isPureIntervalExpr at hP; simp only [Bool.and_eq_true] at hP
  unfold evalOptIntervalExpr
  cases hMin : iv.min <;> cases hMax : iv.max <;>
    simp only [hMin, hMax, isPureOptExpr, bind, Except.bind] at hP ⊢
  · rw [evalIntExpr_td fnEnv td₁ td₂ hP.2]
  · rw [evalIntExpr_td fnEnv td₁ td₂ hP.1]
  · rw [evalIntExpr_td fnEnv td₁ td₂ hP.1]
    cases evalIntExpr fnEnv td₂ env st _ with
    | error _ => rfl
    | ok _ => simp only [evalIntExpr_td fnEnv td₁ td₂ hP.2]

theorem evalOptIntervalList_td (fnEnv : PureExprEnv) (td₁ td₂ : TaskId → Bool)
    {env : Env} {st : RuntimeState} :
    ∀ {bs : List IntervalExpr}, bs.all isPureIntervalExpr = true →
      evalOptIntervalList fnEnv td₁ env st bs = evalOptIntervalList fnEnv td₂ env st bs := by
  intro bs hP; unfold evalOptIntervalList
  suffices ∀ (xs : List IntervalExpr) (acc : List (Option Int × Option Int)) (s : RuntimeState),
      xs.all isPureIntervalExpr = true →
      xs.foldlM (fun (a, cur) iv => do let (pair, s') ← evalOptIntervalExpr fnEnv td₁ env cur iv; .ok (a ++ [pair], s')) (acc, s) =
      xs.foldlM (fun (a, cur) iv => do let (pair, s') ← evalOptIntervalExpr fnEnv td₂ env cur iv; .ok (a ++ [pair], s')) (acc, s) from
    this bs [] st hP
  intro xs; induction xs with
  | nil => intro _ _ _; rfl
  | cons iv rest ih =>
    intro acc s hAll; simp only [List.all_cons, Bool.and_eq_true] at hAll
    simp only [List.foldlM_cons, bind, Except.bind, evalOptIntervalExpr_td fnEnv td₁ td₂ hAll.1]
    cases evalOptIntervalExpr fnEnv td₂ env s iv with
    | error _ => rfl
    | ok p => exact ih _ _ hAll.2

theorem evalDimExpr_td (fnEnv : PureExprEnv) (td₁ td₂ : TaskId → Bool)
    {env : Env} {st : RuntimeState} {d : DimExpr} {defS defF : Int} (hP : isPureDimExpr d = true) :
    evalDimExpr fnEnv td₁ env st d defS defF = evalDimExpr fnEnv td₂ env st d defS defF := by
  unfold isPureDimExpr at hP; simp only [Bool.and_eq_true] at hP
  unfold evalDimExpr
  simp only [bind, Except.bind, evalIntervalExpr_td fnEnv td₁ td₂ hP.1.1]
  cases evalIntervalExpr fnEnv td₂ env st d.bounds with
  | error _ => rfl
  | ok p1 =>
    simp only [evalOptIntExpr_td fnEnv td₁ td₂ hP.1.2]
    cases evalOptIntExpr fnEnv td₂ env p1.2 d.stride defS with
    | error _ => rfl
    | ok p2 => simp only [evalOptIntExpr_td fnEnv td₁ td₂ hP.2]

theorem evalDimExprs_td (fnEnv : PureExprEnv) (td₁ td₂ : TaskId → Bool)
    {env : Env} {st : RuntimeState} {defS defF : Int} :
    ∀ {ds : List DimExpr}, ds.all isPureDimExpr = true →
      evalDimExprs fnEnv td₁ env st ds defS defF = evalDimExprs fnEnv td₂ env st ds defS defF := by
  intro ds hP; unfold evalDimExprs
  suffices ∀ (xs : List DimExpr) (acc : List DimVal) (s : RuntimeState),
      xs.all isPureDimExpr = true →
      xs.foldlM (fun (a, cur) d => do let (dv, s') ← evalDimExpr fnEnv td₁ env cur d defS defF; .ok (a ++ [dv], s')) (acc, s) =
      xs.foldlM (fun (a, cur) d => do let (dv, s') ← evalDimExpr fnEnv td₂ env cur d defS defF; .ok (a ++ [dv], s')) (acc, s) from
    this ds [] st hP
  intro xs; induction xs with
  | nil => intro _ _ _; rfl
  | cons d rest ih =>
    intro acc s hAll; simp only [List.all_cons, Bool.and_eq_true] at hAll
    simp only [List.foldlM_cons, bind, Except.bind, evalDimExpr_td fnEnv td₁ td₂ hAll.1]
    cases evalDimExpr fnEnv td₂ env s d defS defF with
    | error _ => rfl
    | ok p => exact ih _ _ hAll.2

theorem evalSemPairs_td (fnEnv : PureExprEnv) (td₁ td₂ : TaskId → Bool)
    {env : Env} {st : RuntimeState} (fn : Intrinsic) :
    ∀ {args : List (Option Expr)}, isPureExprOptList args = true →
      evalSemPairs fnEnv td₁ env st fn args = evalSemPairs fnEnv td₂ env st fn args
  | [], _ => by simp [evalSemPairs]
  | [some _], _ => by simp [evalSemPairs]
  | none :: rest, _ => by cases rest <;> simp [evalSemPairs]
  | some semE :: cntE? :: rest, hP => by
    simp only [isPureExprOptList, Bool.and_eq_true] at hP
    simp only [evalSemPairs, bind, Except.bind, evalExpr_eq_evalPureExpr hP.1]
    cases evalPureExpr fnEnv env semE with
    | error _ => rfl
    | ok sv =>
      cases sv with
      | ptr op =>
        cases op with
        | none => rfl
        | some bp =>
          cases cntE? with
          | none =>
            simp only [isPureExprOptList] at hP
            simp only [Except.map, evalSemPairs_td fnEnv td₁ td₂ fn hP.2]
          | some ce =>
            simp only [isPureExprOptList, Bool.and_eq_true] at hP
            simp only [Except.map, evalExpr_eq_evalPureExpr hP.2.1]
            cases evalPureExpr fnEnv env ce with
            | error _ => rfl
            | ok cv =>
              cases cv with
              | int _ => simp only [evalSemPairs_td fnEnv td₁ td₂ fn hP.2.2]
              | _ => rfl
      | _ => rfl

theorem evalSyncCheck_td (fnEnv : PureExprEnv) (td₁ td₂ : TaskId → Bool)
    {env : Env} {st : RuntimeState} {cond : Expr} (hSync : isSyncCheckExpr cond = true) :
    evalExpr fnEnv td₁ env st cond = evalExpr fnEnv td₂ env st cond := by
  unfold isSyncCheckExpr at hSync; simp only [Bool.or_eq_true] at hSync
  rcases hSync with hPure | hSem
  · simp only [evalExpr_eq_evalPureExpr hPure]
  · cases cond with
    | intrinsic fn args =>
      simp only [Bool.and_eq_true] at hSem
      cases fn with
      | semaphoreInit =>
        cases args with
        | nil => simp [evalExpr]
        | cons a1 rest1 =>
          cases a1 with
          | none => simp [evalExpr]
          | some semE =>
            cases rest1 with
            | nil => simp [evalExpr]
            | cons cntE? rest2 =>
              cases rest2 with
              | cons _ _ => simp [evalExpr]
              | nil =>
                simp only [isPureExprOptList, Bool.and_eq_true] at hSem
                simp only [evalExpr, bind, Except.bind, evalExpr_eq_evalPureExpr hSem.2.1]
                cases evalPureExpr fnEnv env semE with
                | error _ => rfl
                | ok sv =>
                  cases sv with
                  | ptr op =>
                    cases op with
                    | none => rfl
                    | some bp =>
                      cases cntE? with
                      | none => rfl
                      | some ce =>
                        simp only [isPureExprOptList, Bool.and_true] at hSem
                        simp only [Except.map, evalExpr_eq_evalPureExpr hSem.2.2]
                  | _ => rfl
      | semaphoreSignal =>
        simp only [evalExpr, bind, Except.bind, evalSemPairs_td fnEnv td₁ td₂ .semaphoreSignal hSem.2]
      | semaphoreWait =>
        simp only [evalExpr, bind, Except.bind, evalSemPairs_td fnEnv td₁ td₂ .semaphoreWait hSem.2]
      | _ => simp [isSemIntrinsic] at hSem
    | _ => simp at hSem

/-- Single-coordinate step function of `execCopyStmt`, factored for reuse. -/
def execCopyStep (fnEnv : PureExprEnv) (td : TaskId → Bool) (env : Env)
    (srcBuf dstBuf : BufferVal) (srcX : List Expr) (dstX : List Var)
    (padBuf? : Option BufferVal) (curSt : RuntimeState) (c : Coord) : Except EvalError RuntimeState := do
  let envC := bindOutputCoords env dstX c
  let (cSrc, st₁) ← evalIntExprList fnEnv td envC curSt srcX
  if !srcBuf.isNull && srcBuf.containsCoord cSrc then
    match st₁.heap.readBuf srcBuf cSrc with
    | some v =>
      match st₁.heap.writeBuf dstBuf c v with
      | some h' => .ok { st₁ with heap := h' }
      | none => .error .outOfBounds
    | none => .error .outOfBounds
  else
    match padBuf? with
    | some padBuf =>
      if !padBuf.isNull && padBuf.containsCoord c then
        match st₁.heap.readBuf padBuf c with
        | some v =>
          match st₁.heap.writeBuf dstBuf c v with
          | some h' => .ok { st₁ with heap := h' }
          | none => .error .outOfBounds
        | none => .error .outOfBounds
      else .error .outOfBounds
    | none => .ok st₁

theorem execCopyStmt_eq_foldlM (fnEnv : PureExprEnv) (td : TaskId → Bool) (env : Env)
    (st : RuntimeState) (srcBuf dstBuf : BufferVal) (srcX : List Expr) (dstX : List Var)
    (padBuf? : Option BufferVal) (hNot : ¬ (dstBuf.isEmpty || dstBuf.isNull) = true) :
    execCopyStmt fnEnv td env st srcBuf srcX dstBuf dstX padBuf? =
      (Box.allCoords dstBuf.domain).foldlM (execCopyStep fnEnv td env srcBuf dstBuf srcX dstX padBuf?) st := by
  unfold execCopyStmt; simp only [hNot]; rfl

theorem execCopyStmt_td (fnEnv : PureExprEnv) (td₁ td₂ : TaskId → Bool)
    {env : Env} {st : RuntimeState} {srcBuf dstBuf : BufferVal} {srcX : List Expr}
    {dstX : List Var} {padBuf? : Option BufferVal} (hP : isPureExprList srcX = true) :
    execCopyStmt fnEnv td₁ env st srcBuf srcX dstBuf dstX padBuf? =
      execCopyStmt fnEnv td₂ env st srcBuf srcX dstBuf dstX padBuf? := by
  by_cases hEmpty : (dstBuf.isEmpty || dstBuf.isNull) = true
  · simp [execCopyStmt, hEmpty]
  · rw [execCopyStmt_eq_foldlM _ _ _ _ _ _ _ _ _ hEmpty, execCopyStmt_eq_foldlM _ _ _ _ _ _ _ _ _ hEmpty]
    have hStepEq : ∀ s c, execCopyStep fnEnv td₁ env srcBuf dstBuf srcX dstX padBuf? s c =
        execCopyStep fnEnv td₂ env srcBuf dstBuf srcX dstX padBuf? s c := fun s c => by
      unfold execCopyStep; dsimp only; rw [evalIntExprList_td fnEnv td₁ td₂ hP]
    suffices ∀ (cs : List Coord) (s : RuntimeState),
        cs.foldlM (execCopyStep fnEnv td₁ env srcBuf dstBuf srcX dstX padBuf?) s =
        cs.foldlM (execCopyStep fnEnv td₂ env srcBuf dstBuf srcX dstX padBuf?) s from this _ st
    intro cs; induction cs with
    | nil => intro _; rfl
    | cons c rest ih =>
      intro s; simp only [List.foldlM_cons, bind, Except.bind, hStepEq s c]
      cases execCopyStep fnEnv td₂ env srcBuf dstBuf srcX dstX padBuf? s c with
      | error _ => rfl
      | ok s' => exact ih s'

theorem heap_writeBuf_allocs_length {h h' : Heap} {b : BufferVal} {c : Coord} {v : Val}
    (hw : h.writeBuf b c v = some h') : h'.allocs.length = h.allocs.length := by
  unfold Heap.writeBuf at hw; split at hw
  · cases hw
  · cases hb : b.backing with
    | none | const _ => simp [hb] at hw
    | alloc id =>
      simp only [hb] at hw
      cases hg : h.get? id with
      | none => simp [hg] at hw
      | some a =>
        simp only [hg] at hw; split at hw
        · simp only [Option.some.injEq] at hw; subst hw; simp
        · cases hw

theorem execCopyStmt_allocs_length {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {env : Env} {st st' : RuntimeState} {srcBuf dstBuf : BufferVal} {srcX : List Expr}
    {dstX : List Var} {padBuf? : Option BufferVal} (hP : isPureExprList srcX = true)
    (hCopy : execCopyStmt fnEnv td env st srcBuf srcX dstBuf dstX padBuf? = .ok st') :
    st'.heap.allocs.length = st.heap.allocs.length := by
  by_cases hEmpty : (dstBuf.isEmpty || dstBuf.isNull) = true
  · simp only [execCopyStmt, hEmpty, ↓reduceIte] at hCopy; cases hCopy; rfl
  · rw [execCopyStmt_eq_foldlM _ _ _ _ _ _ _ _ _ hEmpty] at hCopy
    have hStepLen : ∀ s₀ c s₁, execCopyStep fnEnv td env srcBuf dstBuf srcX dstX padBuf? s₀ c = .ok s₁ →
        s₁.heap.allocs.length = s₀.heap.allocs.length := by
      intro s₀ c s₁ hs; unfold execCopyStep at hs; simp only [bind, Except.bind] at hs
      cases hEv : evalIntExprList fnEnv td (bindOutputCoords env dstX c) s₀ srcX with
      | error _ => rw [hEv] at hs; cases hs
      | ok pr =>
        rcases pr with ⟨sc, sA⟩; rw [hEv] at hs; dsimp only at hs
        have hEqA := evalIntExprList_pure_state_eq hP hEv; subst sA
        split at hs
        · cases hr : s₀.heap.readBuf srcBuf sc with
          | none => simp [hr] at hs
          | some v =>
            simp only [hr] at hs
            cases hw : s₀.heap.writeBuf dstBuf c v with
            | none => simp [hw] at hs
            | some h' => simp only [hw, Except.ok.injEq] at hs; subst hs; exact heap_writeBuf_allocs_length hw
        · cases hPad : padBuf? with
          | none => simp only [hPad, Except.ok.injEq] at hs; subst hs; rfl
          | some pb =>
            simp only [hPad] at hs; split at hs
            · cases hr : s₀.heap.readBuf pb c with
              | none => simp [hr] at hs
              | some v =>
                simp only [hr] at hs
                cases hw : s₀.heap.writeBuf dstBuf c v with
                | none => simp [hw] at hs
                | some h' => simp only [hw, Except.ok.injEq] at hs; subst hs; exact heap_writeBuf_allocs_length hw
            · cases hs
    suffices ∀ (cs : List Coord) (s₀ s₁ : RuntimeState),
        cs.foldlM (execCopyStep fnEnv td env srcBuf dstBuf srcX dstX padBuf?) s₀ = .ok s₁ →
        s₁.heap.allocs.length = s₀.heap.allocs.length from this _ st st' hCopy
    intro cs; induction cs with
    | nil => intro s₀ s₁ h; simp only [List.foldlM_nil, pure, Except.pure, Except.ok.injEq] at h; subst h; rfl
    | cons c rest ih =>
      intro s₀ s₁ h; simp only [List.foldlM_cons, bind, Except.bind] at h
      cases hs : execCopyStep fnEnv td env srcBuf dstBuf srcX dstX padBuf? s₀ c with
      | error _ => rw [hs] at h; cases h
      | ok sA => rw [hs] at h; exact (ih sA s₁ h).trans (hStepLen s₀ c sA hs)

/-- All tasks in `cs` satisfy `TaskStatus.syncWellFormed`. -/
def ConcWf (cs : ConcState) : Prop :=
  ∀ t ∈ cs.tasks, t.syncWellFormed = true

theorem mem_set_of_mem {α : Type} {xs : List α} {i : Nat} {v x : α}
    (h : x ∈ xs.set i v) : x = v ∨ x ∈ xs := by
  obtain ⟨j, hj, rfl⟩ := List.getElem_of_mem h
  by_cases heq : j = i
  · left; subst heq; simp [List.getElem_set_self]
  · right; rw [List.getElem_set_ne (Ne.symm heq)]; exact List.getElem_mem (by simpa using hj)

theorem noFailStep_preserves_wf {opEnv : OpEnv} {tid : TaskId} {isPar : Bool}
    {cs cs' : ConcState} (hWf : ConcWf cs) (hStep : NoFailStep opEnv tid isPar cs cs') :
    ConcWf cs' := by
  have hAtWf : ∀ {ts}, cs.tasks[tid.id]? = some ts → ts.syncWellFormed = true := fun hAt =>
    hWf _ (List.mem_of_getElem? hAt)
  have hSet : ∀ {ts'}, ts'.syncWellFormed = true → ∀ t ∈ (cs.setTask tid ts').tasks, t.syncWellFormed = true :=
    fun hts' t ht => (mem_set_of_mem ht).elim (· ▸ hts') (hWf t)
  cases hStep with
  | ret_done hAt => exact hSet rfl
  | step_nop hAt | step_call_ok hAt _ _ _ _ _ | step_copy hAt _ _ _ _ | step_check_pass hAt _ _ =>
    have hw := hAtWf hAt; simp only [TaskStatus.syncWellFormed, Bool.and_eq_true] at hw; exact hSet hw.2
  | ret_seq_nil hAt | ret_restoreEnv hAt | ret_freeOnExit hAt | ret_loopNext_nil hAt | ret_joinLoop hAt _ _ =>
    have hw := hAtWf hAt; simp only [TaskStatus.syncWellFormed, List.all_cons, Bool.and_eq_true] at hw
    exact hSet hw.2
  | ret_seq_cons hAt =>
    have hw := hAtWf hAt
    simp only [TaskStatus.syncWellFormed, List.all_cons, KontFrame.syncWellFormed,
      stmtListSyncWellFormed, Bool.and_eq_true] at hw
    exact hSet (by simp [TaskStatus.syncWellFormed, KontFrame.syncWellFormed, hw.1.1, hw.1.2, hw.2])
  | ret_loopNext_cons hAt =>
    have hw := hAtWf hAt
    simp only [TaskStatus.syncWellFormed, List.all_cons, KontFrame.syncWellFormed, Bool.and_eq_true] at hw
    exact hSet (by simp [TaskStatus.syncWellFormed, KontFrame.syncWellFormed, hw.1, hw.2])
  | step_block hAt =>
    have hw := hAtWf hAt
    simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    exact hSet (by simp [TaskStatus.syncWellFormed, KontFrame.syncWellFormed, hw.1, hw.2])
  | step_let hAt _ =>
    have hw := hAtWf hAt
    simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    exact hSet (by simp [TaskStatus.syncWellFormed, KontFrame.syncWellFormed, hw.1.2, hw.2])
  | step_loop_serial hAt _ _ _ _ =>
    have hw := hAtWf hAt
    simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    exact hSet (by simp [TaskStatus.syncWellFormed, KontFrame.syncWellFormed, hw.1.2, hw.2])
  | @step_loop_parallel _ _ _ _ _ _ _ _ body _ _ _ _ _ _ _ hAt _ _ _ _ _ _ =>
    have hw := hAtWf hAt
    simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    intro t ht; unfold spawnParallelLoop ConcState.spawnTasks ConcState.setTask at ht; dsimp only at ht
    rcases mem_set_of_mem ht with rfl | hm
    · simp [TaskStatus.syncWellFormed, KontFrame.syncWellFormed, hw.2]
    · rcases List.mem_append.mp hm with hmOld | hmW
      · exact hWf t hmOld
      · obtain ⟨i, _, rfl⟩ := List.mem_map.mp hmW
        simp only [TaskStatus.syncWellFormed, List.all_nil, Bool.and_true]
        unfold initWorkerTask; cases body with
        | letStmt lets inner isCl _ _ =>
          cases isCl with
          | false => exact hw.1.2
          | true => simp only [stmtSyncWellFormed, Bool.and_eq_true] at hw; exact hw.1.2.2
        | _ => exact hw.1.2
  | step_allocate_ok hAt _ _ _ _ _ | step_makeBuffer_ok hAt _ _ _ _ _ =>
    have hw := hAtWf hAt
    simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    exact hSet (by simp [TaskStatus.syncWellFormed, KontFrame.syncWellFormed, hw.1.2, hw.2])
  | step_cloneBuffer hAt _ | step_transpose hAt _ =>
    have hw := hAtWf hAt
    simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    exact hSet (by simp [TaskStatus.syncWellFormed, KontFrame.syncWellFormed, hw.1, hw.2])
  | step_cropBuffer hAt _ _ | step_cropDim hAt _ _ | step_sliceBuffer hAt _ _ | step_sliceDim hAt _ _ =>
    have hw := hAtWf hAt
    simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    exact hSet (by simp [TaskStatus.syncWellFormed, KontFrame.syncWellFormed, hw.1.2, hw.2])

theorem noFailTrace_preserves_wf {opEnv : OpEnv} {steps : List (TaskId × Bool)} {cs cs' : ConcState}
    (hWf : ConcWf cs) (hTr : NoFailTrace opEnv steps cs cs') : ConcWf cs' := by
  induction hTr with
  | nil _ => exact hWf
  | cons hStep _ ih => exact ih (noFailStep_preserves_wf hWf hStep)

theorem noFailStep_lengths {opEnv : OpEnv} {tid : TaskId} {isPar : Bool} {cs cs' : ConcState}
    (hWf : ConcWf cs) (hStep : NoFailStep opEnv tid isPar cs cs') :
    cs.shared.heap.allocs.length ≤ cs'.shared.heap.allocs.length ∧
    cs.tasks.length ≤ cs'.tasks.length ∧
    (isPar = false → cs'.tasks.length = cs.tasks.length) := by
  have hAtWf : ∀ {ts}, cs.tasks[tid.id]? = some ts → ts.syncWellFormed = true := fun hAt =>
    hWf _ (List.mem_of_getElem? hAt)
  cases hStep with
  | ret_done _ | ret_seq_nil _ | ret_seq_cons _ | ret_restoreEnv _
  | ret_loopNext_nil _ | ret_loopNext_cons _ | ret_joinLoop _ _ _
  | step_nop _ | step_block _ | step_cloneBuffer _ _ | step_transpose _ _ =>
    exact ⟨le_rfl, by simp [ConcState.setTask], fun _ => by simp [ConcState.setTask]⟩
  | ret_freeOnExit _ =>
    refine ⟨?_, by simp [ConcState.freeOnShared, ConcState.setTask], fun _ => by simp [ConcState.freeOnShared, ConcState.setTask]⟩
    unfold ConcState.freeOnShared ConcState.setTask Heap.freeIfAlive; dsimp only
    split <;> [ (split <;> simp); exact le_rfl ]
  | @step_call_ok _ _ _ _ _ _ _ _ _ _ _ _ _ _ h' hAt _ _ hSc _ hCb =>
    have hw := hAtWf hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    have hS1 := evalIntExprList_pure_state_eq hw.1 hSc; subst hS1
    have hLen : h'.allocs.length = cs.shared.heap.allocs.length := by
      unfold cbSpec at hCb; dsimp only at hCb; split at hCb
      · rw [← Except.ok.inj hCb, applySpecWrites_length]
      · cases hCb
    exact ⟨by simp [hLen], by simp [ConcState.setTask], fun _ => by simp [ConcState.setTask]⟩
  | step_copy hAt _ _ _ hCopy =>
    have hw := hAtWf hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    have hLen := execCopyStmt_allocs_length hw.1 hCopy
    exact ⟨by simp [hLen], by simp [ConcState.setTask], fun _ => by simp [ConcState.setTask]⟩
  | step_let hAt hLets =>
    have hw := hAtWf hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    have hS1 := (evalLetExprBindings_rel_ok hw.1.1 (envValRel_refl _) hLets).1; subst hS1
    exact ⟨le_rfl, by simp [ConcState.setTask], fun _ => by simp [ConcState.setTask]⟩
  | step_loop_serial hAt hMw hBnd hStp _ =>
    have hw := hAtWf hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    have h1 := ((evalIntExpr_ok_iff_evalPureInt_ok hw.1.1.1.1).mp hMw).2; subst h1
    have h2 := (evalIntervalExpr_rel_ok hw.1.1.1.2 (envValRel_refl _) hBnd).1; subst h2
    have h3 := (evalOptIntExpr_rel_ok hw.1.1.2 (envValRel_refl _) hStp).1; subst h3
    exact ⟨le_rfl, by simp [ConcState.setTask], fun _ => by simp [ConcState.setTask]⟩
  | step_loop_parallel hAt hMw hBnd hStp _ _ _ =>
    have hw := hAtWf hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    have h1 := ((evalIntExpr_ok_iff_evalPureInt_ok hw.1.1.1.1).mp hMw).2; subst h1
    have h2 := (evalIntervalExpr_rel_ok hw.1.1.1.2 (envValRel_refl _) hBnd).1; subst h2
    have h3 := (evalOptIntExpr_rel_ok hw.1.1.2 (envValRel_refl _) hStp).1; subst h3
    exact ⟨le_rfl, by simp [spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask], fun h => by cases h⟩
  | @step_allocate_ok _ _ _ _ _ _ _ _ _ _ _ _ _ hAlloc _ _ hAt hEs hDs _ _ hAl =>
    have hw := hAtWf hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    have h1 := ((evalIntExpr_ok_iff_evalPureInt_ok hw.1.1.1).mp hEs).2; subst h1
    have h2 := (evalDimExprs_rel_ok hw.1.1.2 (envValRel_refl _) hDs).1; subst h2
    have hAlEq : hAlloc.allocs.length = cs.shared.heap.allocs.length + 1 := by
      have := congrArg (fun x => x.2.2.allocs.length) hAl; simp [Heap.alloc] at this; exact this.symm
    exact ⟨by simp [hAlEq], by simp [ConcState.setTask], fun _ => by simp [ConcState.setTask]⟩
  | @step_makeBuffer_ok _ _ _ _ _ baseE? _ _ _ _ _ _ _ _ sh₂ _ hAt hEs hBase hDs _ _ =>
    have hw := hAtWf hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    have h1 := (evalOptIntExpr_rel_ok hw.1.1.1.2 (envValRel_refl _) hEs).1; subst h1
    have h2 : sh₂ = cs.shared := by
      cases baseE? with
      | none => exact hBase.2
      | some be => obtain ⟨_, hEv, _⟩ := hBase; exact (evalExpr_rel_ok hw.1.1.1.1 (envValRel_refl _) hEv).1
    subst h2
    have h3 := (evalDimExprs_rel_ok hw.1.1.2 (envValRel_refl _) hDs).1; subst h3
    exact ⟨le_rfl, by simp [ConcState.setTask], fun _ => by simp [ConcState.setTask]⟩
  | step_cropBuffer hAt _ hEv =>
    have hw := hAtWf hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    have h1 := (evalOptIntervalList_rel_ok hw.1.1 (envValRel_refl _) hEv).1; subst h1
    exact ⟨le_rfl, by simp [ConcState.setTask], fun _ => by simp [ConcState.setTask]⟩
  | step_cropDim hAt _ hEv =>
    have hw := hAtWf hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    have h1 := (evalIntervalExprWithDefault_rel_ok hw.1.1 (envValRel_refl _) hEv).1; subst h1
    exact ⟨le_rfl, by simp [ConcState.setTask], fun _ => by simp [ConcState.setTask]⟩
  | step_sliceBuffer hAt _ hEv =>
    have hw := hAtWf hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    have h1 := (evalOptIntExprList_rel_ok hw.1.1 (envValRel_refl _) hEv).1; subst h1
    exact ⟨le_rfl, by simp [ConcState.setTask], fun _ => by simp [ConcState.setTask]⟩
  | step_sliceDim hAt _ hEv =>
    have hw := hAtWf hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    have h1 := ((evalIntExpr_ok_iff_evalPureInt_ok hw.1.1).mp hEv).2; subst h1
    exact ⟨le_rfl, by simp [ConcState.setTask], fun _ => by simp [ConcState.setTask]⟩
  | step_check_pass hAt hEv _ =>
    have hw := hAtWf hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    have hPres := evalSyncCheck_preserves_nonSems hw.1 hEv
    exact ⟨by simp [hPres.1], by simp [ConcState.setTask], fun _ => by simp [ConcState.setTask]⟩

end TdIndep

/-! ### Section 2: `IdPerm` Renaming & Equivariance -/

def AllocPermFixesGe (n : Nat) (πA : IdPerm AllocId) : Prop :=
  ∀ id : AllocId, n ≤ id.id → πA.toFun id = id

def TaskPermFixesGe (n : Nat) (πT : IdPerm TaskId) : Prop :=
  ∀ t : TaskId, n ≤ t.id → πT.toFun t = t

theorem AllocPermFixesGe.mono {n₁ n₂ : Nat} {πA : IdPerm AllocId}
    (hle : n₁ ≤ n₂) (h : AllocPermFixesGe n₁ πA) : AllocPermFixesGe n₂ πA :=
  fun id hid => h id (Nat.le_trans hle hid)

theorem TaskPermFixesGe.mono {n₁ n₂ : Nat} {πT : IdPerm TaskId}
    (hle : n₁ ≤ n₂) (h : TaskPermFixesGe n₁ πT) : TaskPermFixesGe n₂ πT :=
  fun t ht => h t (Nat.le_trans hle ht)

theorem AllocPermFixesGe.lt {n : Nat} {πA : IdPerm AllocId}
    (hFix : AllocPermFixesGe n πA) {id : AllocId} (hlt : id.id < n) : (πA.toFun id).id < n := by
  by_contra hGe
  have hEq : πA.toFun (πA.toFun id) = πA.toFun id := hFix _ (Nat.le_of_not_lt hGe)
  have hId := congrArg AllocId.id (πA.inj hEq); omega

theorem AllocPermFixesGe.inv_fixes {n : Nat} {πA : IdPerm AllocId}
    (hFix : AllocPermFixesGe n πA) {id : AllocId} (hge : n ≤ id.id) : πA.invFun id = id := by
  have h1 := congrArg πA.invFun (hFix id hge); simp only [πA.left_inv] at h1; exact h1.symm

theorem AllocPermFixesGe.inv_lt {n : Nat} {πA : IdPerm AllocId}
    (hFix : AllocPermFixesGe n πA) {id : AllocId} (hlt : id.id < n) : (πA.invFun id).id < n := by
  by_contra hGe
  have h1 := hFix (πA.invFun id) (Nat.le_of_not_lt hGe)
  rw [πA.right_inv] at h1
  have hId := congrArg AllocId.id h1; omega

theorem TaskPermFixesGe.lt {n : Nat} {πT : IdPerm TaskId}
    (hFix : TaskPermFixesGe n πT) {t : TaskId} (hlt : t.id < n) : (πT.toFun t).id < n := by
  by_contra hGe
  have hEq : πT.toFun (πT.toFun t) = πT.toFun t := hFix _ (Nat.le_of_not_lt hGe)
  have hId := congrArg TaskId.id (πT.inj hEq); omega

theorem TaskPermFixesGe.inv_fixes {n : Nat} {πT : IdPerm TaskId}
    (hFix : TaskPermFixesGe n πT) {t : TaskId} (hge : n ≤ t.id) : πT.invFun t = t := by
  have h1 := congrArg πT.invFun (hFix t hge); simp only [πT.left_inv] at h1; exact h1.symm

theorem TaskPermFixesGe.inv_lt {n : Nat} {πT : IdPerm TaskId}
    (hFix : TaskPermFixesGe n πT) {t : TaskId} (hlt : t.id < n) : (πT.invFun t).id < n := by
  by_contra hGe
  have h1 := hFix (πT.invFun t) (Nat.le_of_not_lt hGe)
  rw [πT.right_inv] at h1
  have hId := congrArg TaskId.id h1; omega

def renameBacking (πA : IdPerm AllocId) : BufBacking → BufBacking
  | .alloc id => .alloc (πA.toFun id)
  | b => b

def renameBufPtr (πA : IdPerm AllocId) (p : BufPtr) : BufPtr :=
  { p with backing := renameBacking πA p.backing }

def renameBuf (πA : IdPerm AllocId) (b : BufferVal) : BufferVal :=
  { b with backing := renameBacking πA b.backing }

def renameVal (πA : IdPerm AllocId) : RuntimeVal → RuntimeVal
  | .int n => .int n
  | .ptr none => .ptr none
  | .ptr (some p) => .ptr (some (renameBufPtr πA p))
  | .buf b => .buf (renameBuf πA b)
  | .task t => .task t

def renameEnv (πA : IdPerm AllocId) (e : Env) : Env :=
  fun v => (e v).map (renameVal πA)

def renameKontFrame (πA : IdPerm AllocId) (πT : IdPerm TaskId) : KontFrame → KontFrame
  | .seq rest e => .seq rest (renameEnv πA e)
  | .restoreEnv e => .restoreEnv (renameEnv πA e)
  | .freeOnExit id e => .freeOnExit (πA.toFun id) (renameEnv πA e)
  | .loopNext sym iters body e => .loopNext sym iters body (renameEnv πA e)
  | .joinLoop ch e => .joinLoop (ch.map πT.toFun) (renameEnv πA e)
  | .joinAsync ch e => .joinAsync (πT.toFun ch) (renameEnv πA e)

def renameTaskStatus (πA : IdPerm AllocId) (πT : IdPerm TaskId) : TaskStatus → TaskStatus
  | .running s e k => .running s (renameEnv πA e) (k.map (renameKontFrame πA πT))
  | .returnOk k => .returnOk (k.map (renameKontFrame πA πT))
  | .unwindFail c k => .unwindFail c (k.map (renameKontFrame πA πT))
  | .done c => .done c

def renameHeap (πA : IdPerm AllocId) (h : Heap) : Heap :=
  ⟨(List.range h.allocs.length).map fun i => h.allocs[(πA.invFun ⟨i⟩).id]?.getD (Alloc.empty [] 0)⟩

def renameSems (πA : IdPerm AllocId) (s : Semaphores) : Semaphores :=
  fun p => s (renameBufPtr πA.symm p)

def renameState (πA : IdPerm AllocId) (st : RuntimeState) : RuntimeState :=
  { st with heap := renameHeap πA st.heap, sems := renameSems πA st.sems }

def renameTasks (πA : IdPerm AllocId) (πT : IdPerm TaskId) (ts : List TaskStatus) : List TaskStatus :=
  (List.range ts.length).map fun i =>
    renameTaskStatus πA πT (ts[(πT.invFun ⟨i⟩).id]?.getD (.done 0))

def renameConcState (πA : IdPerm AllocId) (πT : IdPerm TaskId) (cs : ConcState) : ConcState :=
  { tasks := renameTasks πA πT cs.tasks, shared := renameState πA cs.shared }

section RenameLemmas
variable (πA : IdPerm AllocId) (πT : IdPerm TaskId)

@[simp] theorem renameBacking_symm (bk : BufBacking) :
    renameBacking πA.symm (renameBacking πA bk) = bk := by
  cases bk <;> simp [renameBacking, IdPerm.symm, πA.left_inv]

@[simp] theorem renameBufPtr_symm (p : BufPtr) :
    renameBufPtr πA.symm (renameBufPtr πA p) = p := by
  cases p; simp [renameBufPtr]

theorem valRel_renameVal (rv : RuntimeVal) :
    ValRel (fun id => some (πA.toFun id)) rv (renameVal πA rv) := by
  cases rv with
  | int _ | task _ => rfl
  | ptr op =>
    cases op with
    | none => trivial
    | some p => refine ⟨rfl, ?_⟩; cases hB : p.backing <;> simp [renameBufPtr, renameBacking, BackingRel, hB]
  | buf b => refine ⟨rfl, rfl, rfl, ?_⟩; cases hB : b.backing <;> simp [renameBuf, renameBacking, BackingRel, hB]

theorem envValRel_renameEnv (e : Env) :
    EnvValRel (fun id => some (πA.toFun id)) e (renameEnv πA e) := fun v => by
  unfold renameEnv; cases e v with
  | none => trivial
  | some rv => exact valRel_renameVal πA rv

theorem valRel_renameVal_eq {rv₁ rv₂ : RuntimeVal}
    (h : ValRel (fun id => some (πA.toFun id)) rv₁ rv₂) : rv₂ = renameVal πA rv₁ := by
  cases rv₁ with
  | int n1 => cases rv₂ <;> simp [ValRel, renameVal] at h ⊢; exact h.symm
  | task t1 => cases rv₂ <;> simp [ValRel, renameVal] at h ⊢; exact h.symm
  | ptr op1 =>
    cases rv₂ <;> simp [ValRel, renameVal] at h ⊢
    rename_i op2
    cases op1 with
    | none => cases op2 <;> simp at h ⊢
    | some p1 =>
      cases op2 with
      | none => cases h
      | some p2 =>
        rcases p1 with ⟨bk1, c1⟩; rcases p2 with ⟨bk2, c2⟩
        rcases h with ⟨hC, hBk⟩; simp only [renameBufPtr]
        refine congrArg (RuntimeVal.ptr ∘ Option.some) (BufPtr.mk.injEq .. |>.mpr ⟨?_, hC.symm⟩)
        cases bk1 <;> cases bk2 <;> simp [BackingRel, renameBacking] at hBk ⊢
        · exact hBk.symm
        · exact hBk.symm
  | buf b1 =>
    cases rv₂ <;> simp [ValRel, renameVal] at h ⊢
    rename_i b2
    rcases b1 with ⟨bk1, es1, d1, cm1⟩; rcases b2 with ⟨bk2, es2, d2, cm2⟩
    rcases h with ⟨hEs, hD, hCm, hBk⟩; simp only [renameBuf, BufferVal.mk.injEq]
    refine ⟨?_, hEs.symm, hD.symm, hCm.symm⟩
    cases bk1 <;> cases bk2 <;> simp [BackingRel, renameBacking] at hBk ⊢ <;> exact hBk.symm

theorem envValRel_renameEnv_eq {e₁ e₂ : Env}
    (h : EnvValRel (fun id => some (πA.toFun id)) e₁ e₂) : e₂ = renameEnv πA e₁ := by
  funext v; specialize h v; unfold renameEnv
  cases h1 : e₁ v <;> cases h2 : e₂ v <;> simp [h1, h2] at h ⊢
  exact valRel_renameVal_eq πA h

theorem renameEnv_set (e : Env) (v : Var) (rv : RuntimeVal) :
    renameEnv πA (e.set v rv) = (renameEnv πA e).set v (renameVal πA rv) := by
  funext w; by_cases h : w = v
  · subst h; simp [renameEnv, Env.set_same]
  · simp [renameEnv, Env.set_ne _ _ h]

theorem renameEnv_restrict (e : Env) (vs : List Var) :
    renameEnv πA (e.restrict vs) = (renameEnv πA e).restrict vs := by
  funext w; by_cases h : w ∈ vs <;> simp [renameEnv, Env.restrict, h]

theorem renameEnv_applyLetEnv (lets : List (Var × Expr)) (e : Env) (isCl : Bool) :
    renameEnv πA (applyLetEnv lets e isCl) = applyLetEnv lets (renameEnv πA e) isCl := by
  unfold applyLetEnv; split; exact renameEnv_restrict πA e _; rfl

theorem renameEnv_lookupBuf (e : Env) (v : Var) :
    (renameEnv πA e).lookupBuf v = (e.lookupBuf v).map (renameBuf πA) := by
  unfold Env.lookupBuf renameEnv; cases e v with
  | none => rfl
  | some rv =>
    cases rv with
    | ptr p => cases p <;> rfl
    | int _ | buf _ | task _ => simp [RuntimeVal.asBuf?, renameVal]

theorem renameEnv_lookupBuffers (e : Env) :
    ∀ vs, lookupBuffers (renameEnv πA e) vs = (lookupBuffers e vs).map (List.map (renameBuf πA))
  | [] => rfl
  | v :: rest => by
    have hCons : ∀ (e0 : Env), lookupBuffers e0 (v :: rest) =
        (match e0.lookupBuf v with | some b => .ok b | none => .error (.unboundVar v)) >>=
        fun b => (lookupBuffers e0 rest).map (b :: ·) := fun e0 => by
      unfold lookupBuffers; simp only [List.mapM_cons, bind, Except.bind, pure, Except.pure]
      cases e0.lookupBuf v with
      | none => rfl
      | some b =>
        cases rest.mapM (fun w => match e0.lookupBuf w with
          | some b => Except.ok b | none => Except.error (EvalError.unboundVar w)) <;> rfl
    rw [hCons (renameEnv πA e), hCons e, renameEnv_lookupBuf, renameEnv_lookupBuffers e rest]
    cases e.lookupBuf v with
    | none => rfl
    | some b => cases lookupBuffers e rest <;> rfl

theorem renameEnv_bindOutputCoords (e : Env) (vs : List Var) (cs : List Int) :
    renameEnv πA (bindOutputCoords e vs cs) = bindOutputCoords (renameEnv πA e) vs cs := by
  unfold bindOutputCoords
  suffices ∀ (xs : List (Var × Nat)) (cur : Env),
      renameEnv πA (xs.foldl (fun acc (v, i) => acc.set v (.int (cs.getD i 0))) cur) =
      xs.foldl (fun acc (v, i) => acc.set v (.int (cs.getD i 0))) (renameEnv πA cur) from
    this vs.zipIdx e
  intro xs; induction xs with
  | nil => intro _; rfl
  | cons p rest ih =>
    intro cur; rcases p with ⟨v, i⟩
    simp only [List.foldl_cons]
    have hSet := renameEnv_set πA cur v (.int (cs.getD i 0))
    simp only [renameVal] at hSet
    rw [← hSet]; exact ih _

theorem renameEnv_initWorkerTask (e : Env) (s : Stmt) (ex? : Option Var) :
    initWorkerTask (renameEnv πA e) s ex? =
      ((initWorkerTask e s ex?).1, renameEnv πA (initWorkerTask e s ex?).2) := by
  unfold initWorkerTask; cases s with
  | letStmt lets inner isCl _ _ => cases isCl <;> simp [renameEnv_restrict]
  | _ => rfl

theorem renameBuf_clone (b : BufferVal) : (renameBuf πA b).clone = renameBuf πA b.clone := rfl

theorem renameBuf_cropDim (b : BufferVal) (d : Nat) (lo hi : Int) :
    (renameBuf πA b).cropDim d lo hi = renameBuf πA (b.cropDim d lo hi) := by
  unfold BufferVal.cropDim renameBuf; dsimp only
  split
  · dsimp only; split <;> rfl
  · rfl

theorem renameBuf_cropBuffer (b : BufferVal) (bs : List (Option Int × Option Int)) :
    (renameBuf πA b).cropBuffer bs = renameBuf πA (b.cropBuffer bs) := by
  unfold BufferVal.cropBuffer
  suffices ∀ (xs : List ((Option Int × Option Int) × Nat)) (cur : BufferVal),
      xs.foldl (fun c ((lo?, hi?), d) => if lo?.isSome || hi?.isSome then c.cropDim d (lo?.getD (c.dim d).min) (hi?.getD (c.dim d).max) else c) (renameBuf πA cur) =
      renameBuf πA (xs.foldl (fun c ((lo?, hi?), d) => if lo?.isSome || hi?.isSome then c.cropDim d (lo?.getD (c.dim d).min) (hi?.getD (c.dim d).max) else c) cur) from
    this bs.zipIdx b
  intro xs; induction xs with
  | nil => intro _; rfl
  | cons p rest ih =>
    intro cur; rcases p with ⟨⟨lo?, hi?⟩, d⟩; simp only [List.foldl_cons]
    split
    · have hDim : (renameBuf πA cur).dim d = cur.dim d := rfl
      rw [hDim, renameBuf_cropDim]; exact ih _
    · exact ih cur

theorem renameBuf_sliceDim (b : BufferVal) (d : Nat) (atV : Int) :
    (renameBuf πA b).sliceDim d atV = renameBuf πA (b.sliceDim d atV) := by
  unfold BufferVal.sliceDim renameBuf; dsimp only
  split
  · dsimp only; split <;> rfl
  · rfl

theorem renameBuf_sliceBuffer (b : BufferVal) (vs : List (Option Int)) :
    (renameBuf πA b).sliceBuffer vs = renameBuf πA (b.sliceBuffer vs) := by
  unfold BufferVal.sliceBuffer
  suffices ∀ (xs : List (Option Int × Nat)) (cur : BufferVal),
      xs.foldl (fun c (at?, d) => match at? with | some v => c.sliceDim d v | none => c) (renameBuf πA cur) =
      renameBuf πA (xs.foldl (fun c (at?, d) => match at? with | some v => c.sliceDim d v | none => c) cur) from
    this vs.zipIdx.reverse b
  intro xs; induction xs with
  | nil => intro _; rfl
  | cons p rest ih =>
    intro cur; rcases p with ⟨_ | v, d⟩
    · exact ih cur
    · simp only [List.foldl_cons, renameBuf_sliceDim]; exact ih _

theorem renameBuf_transpose (b : BufferVal) (ds : List (Option Nat)) :
    (renameBuf πA b).transpose ds = renameBuf πA (b.transpose ds) := rfl

theorem renameBuf_validate (b : BufferVal) : (renameBuf πA b).validate = b.validate := rfl

theorem buildMakeBufferVal_rename (baseVal? : Option RuntimeVal) (es : Int) (rawDims : List DimVal) :
    buildMakeBufferVal (baseVal?.map (renameVal πA)) es rawDims =
      (buildMakeBufferVal baseVal? es rawDims).map (renameBuf πA) := by
  unfold buildMakeBufferVal
  cases baseVal? with
  | none => rfl
  | some rv =>
    cases rv with
    | int n => by_cases hn : n = 0 <;> simp [hn, renameVal, renameBuf, renameBacking, Except.map]
    | ptr op => cases op <;> simp [renameVal, renameBuf, renameBufPtr, renameBacking, Except.map]
    | buf _ | task _ => rfl

@[simp] theorem renameHeap_length (h : Heap) : (renameHeap πA h).allocs.length = h.allocs.length := by
  simp [renameHeap]

theorem renameHeap_get? {h : Heap} (hFix : AllocPermFixesGe h.allocs.length πA) (id : AllocId) :
    (renameHeap πA h).get? (πA.toFun id) = h.get? id := by
  unfold renameHeap Heap.get?
  by_cases hLt : id.id < h.allocs.length
  · have hLt' : (πA.toFun id).id < h.allocs.length := hFix.lt hLt
    simp only [List.getElem?_map, List.getElem?_range hLt', Option.map_some, πA.left_inv,
      List.getElem?_eq_getElem hLt, Option.getD_some]
  · have hGe : h.allocs.length ≤ id.id := Nat.le_of_not_lt hLt
    rw [hFix id hGe, List.getElem?_eq_none (by simp [hGe]), List.getElem?_eq_none hGe]

theorem renameHeap_get?_inv {h : Heap} (hFix : AllocPermFixesGe h.allocs.length πA) (id : AllocId) :
    (renameHeap πA h).get? id = h.get? (πA.invFun id) := by
  have := renameHeap_get? πA hFix (πA.invFun id); rwa [πA.right_inv] at this

theorem renameHeap_ext {h₁ h₂ : Heap}
    (hGet : ∀ id : AllocId, h₁.get? id = h₂.get? id) : h₁ = h₂ := by
  cases h₁ with | mk a1 => cases h₂ with | mk a2 =>
  congr 1; apply List.ext_getElem?; intro i; exact hGet ⟨i⟩

theorem renameHeap_alloc {h : Heap} (hFix : AllocPermFixesGe h.allocs.length πA)
    (dims : List DimVal) (es : Int) (st : MemoryType) :
    let (id, buf, h') := h.alloc dims es st
    (renameHeap πA h).alloc dims es st = (πA.toFun id, renameBuf πA buf, renameHeap πA h') := by
  have hFixId : πA.toFun ⟨h.allocs.length⟩ = ⟨h.allocs.length⟩ := hFix ⟨h.allocs.length⟩ le_rfl
  simp only [Heap.alloc, renameHeap_length]
  refine Prod.ext hFixId.symm (Prod.ext (by simp [renameBuf, renameBacking, hFixId]) ?_)
  apply renameHeap_ext; intro id
  have hFix' : AllocPermFixesGe (h.allocs ++ [Alloc.empty dims es st]).length πA := hFix.mono (by simp)
  rw [renameHeap_get?_inv πA hFix']
  unfold Heap.get?
  by_cases hLt : id.id < h.allocs.length
  · have hInvLt : (πA.invFun id).id < h.allocs.length := hFix.inv_lt hLt
    rw [List.getElem?_append_left (by simp [hLt]), List.getElem?_append_left hInvLt]
    exact renameHeap_get?_inv πA hFix id
  · by_cases hEq : id.id = h.allocs.length
    · have hIdEq : id = ⟨h.allocs.length⟩ := by cases id; simp_all
      subst hIdEq
      have hInvEq : πA.invFun ⟨h.allocs.length⟩ = ⟨h.allocs.length⟩ := hFix.inv_fixes le_rfl
      simp [hInvEq, renameHeap]
    · have hInvEq : πA.invFun id = id := hFix.inv_fixes (by omega)
      rw [hInvEq, List.getElem?_eq_none (by simp; omega), List.getElem?_eq_none (by simp; omega)]

private theorem allocId_eq_of_id_eq {a b : AllocId} (h : a.id = b.id) : a = b := by
  cases a; cases b; cases h; rfl

theorem renameHeap_freeIfAlive {h : Heap} (hFix : AllocPermFixesGe h.allocs.length πA) (id : AllocId) :
    (renameHeap πA h).freeIfAlive (πA.toFun id) = renameHeap πA (h.freeIfAlive id) := by
  have hLenFree : (h.freeIfAlive id).allocs.length = h.allocs.length := by
    unfold Heap.freeIfAlive; cases h.allocs[id.id]? with
    | none => rfl
    | some a => cases hAl : a.alive <;> simp [hAl]
  have hFix' : AllocPermFixesGe (h.freeIfAlive id).allocs.length πA := hLenFree ▸ hFix
  apply renameHeap_ext; intro q
  rw [renameHeap_get?_inv πA hFix']
  have hGetId : (renameHeap πA h).allocs[(πA.toFun id).id]? = h.allocs[id.id]? := renameHeap_get? πA hFix id
  unfold Heap.freeIfAlive Heap.get?
  rw [hGetId]
  cases hg : h.allocs[id.id]? with
  | none => exact renameHeap_get?_inv πA hFix q
  | some a =>
    cases hAl : a.alive with
    | false => simp only [hAl, Bool.false_eq_true, ↓reduceIte]; exact renameHeap_get?_inv πA hFix q
    | true =>
      simp only [hAl, ↓reduceIte]
      by_cases hEq : q = πA.toFun id
      · subst hEq
        have hLt : id.id < h.allocs.length := (List.getElem?_eq_some_iff.mp hg).1
        rw [πA.left_inv, List.getElem?_set_self (by simp [hFix.lt hLt]), List.getElem?_set_self hLt]
      · have hNe1 : (πA.toFun id).id ≠ q.id := fun e => hEq (allocId_eq_of_id_eq e.symm)
        have hNe2 : id.id ≠ (πA.invFun q).id := fun e => hEq (by rw [allocId_eq_of_id_eq e, πA.right_inv])
        rw [List.getElem?_set_ne hNe1, List.getElem?_set_ne hNe2]
        exact renameHeap_get?_inv πA hFix q

theorem renameHeap_readBuf {h : Heap} (hFix : AllocPermFixesGe h.allocs.length πA)
    (b : BufferVal) (c : Coord) :
    (renameHeap πA h).readBuf (renameBuf πA b) c = h.readBuf b c := by
  unfold Heap.readBuf
  have hCont : (renameBuf πA b).containsCoord c = b.containsCoord c := rfl
  have hAC : (renameBuf πA b).toAllocCoord c = b.toAllocCoord c := rfl
  rw [hCont, hAC]
  by_cases hc : (!b.containsCoord c) = true
  · simp [hc]
  · simp only [hc, renameBuf]
    cases b.backing with
    | none | const _ => rfl
    | alloc id => simp only [renameBacking, renameHeap_get? πA hFix]

theorem renameHeap_readMathBuf {h : Heap} (hFix : AllocPermFixesGe h.allocs.length πA) (b : BufferVal) :
    readMathBuf (renameHeap πA h) (renameBuf πA b) = readMathBuf h b := by
  unfold readMathBuf
  simp only [BufferVal.rank, renameBuf]; congr 1; funext c; exact renameHeap_readBuf πA hFix b c

theorem renameHeap_writeBuf {h : Heap} (hFix : AllocPermFixesGe h.allocs.length πA)
    (b : BufferVal) (c : Coord) (v : Val) :
    (renameHeap πA h).writeBuf (renameBuf πA b) c v = (h.writeBuf b c v).map (renameHeap πA) := by
  unfold Heap.writeBuf
  have hCont : (renameBuf πA b).containsCoord c = b.containsCoord c := rfl
  have hAC : (renameBuf πA b).toAllocCoord c = b.toAllocCoord c := rfl
  rw [hCont, hAC]
  by_cases hc : (!b.containsCoord c) = true
  · simp [hc]
  · simp only [hc, Bool.false_eq_true, ↓reduceIte, renameBuf]
    cases b.backing with
    | none | const _ => rfl
    | alloc id =>
      simp only [renameBacking, renameHeap_get? πA hFix]
      cases hg : h.get? id with
      | none => rfl
      | some a =>
        cases hAl : a.alive with
        | false => simp [hAl]
        | true =>
          simp only [hAl, ↓reduceIte, Option.map_some, Option.some.injEq]
          have hFix' : AllocPermFixesGe (h.allocs.set id.id (a.write (b.toAllocCoord c) v)).length πA := by
            simpa using hFix
          apply renameHeap_ext; intro q
          rw [renameHeap_get?_inv πA hFix']; unfold Heap.get?
          by_cases hEq : q = πA.toFun id
          · subst hEq
            have hLt : id.id < h.allocs.length := (List.getElem?_eq_some_iff.mp hg).1
            rw [πA.left_inv, List.getElem?_set_self (by simp [hFix.lt hLt]), List.getElem?_set_self hLt]
          · have hNe1 : (πA.toFun id).id ≠ q.id := fun e => hEq (allocId_eq_of_id_eq e.symm)
            have hNe2 : id.id ≠ (πA.invFun q).id := fun e => hEq (by rw [allocId_eq_of_id_eq e, πA.right_inv])
            rw [List.getElem?_set_ne hNe1, List.getElem?_set_ne hNe2]
            exact renameHeap_get?_inv πA hFix q

theorem cbSpec_rename {opSpec : OpSpec} {inBufs outBufs : List BufferVal} {scalars : List Int}
    {h h' : Heap} (hFix : AllocPermFixesGe h.allocs.length πA)
    (hCb : cbSpec opSpec inBufs outBufs scalars h = .ok h') :
    cbSpec opSpec (inBufs.map (renameBuf πA)) (outBufs.map (renameBuf πA)) scalars (renameHeap πA h) =
      .ok (renameHeap πA h') := by
  unfold cbSpec at hCb ⊢; dsimp only at hCb ⊢
  split at hCb
  · rename_i hPost
    simp only [Except.ok.injEq] at hCb; subst hCb
    set h1' := applySpecWrites opSpec inBufs outBufs scalars h
    set h2' := applySpecWrites opSpec (inBufs.map (renameBuf πA)) (outBufs.map (renameBuf πA)) scalars (renameHeap πA h)
    have hInMath : (inBufs.map (renameBuf πA)).map (readMathBuf (renameHeap πA h)) = inBufs.map (readMathBuf h) := by
      rw [List.map_map]; apply List.map_congr_left; intro b _; exact renameHeap_readMathBuf πA hFix b
    have hFix1' : AllocPermFixesGe h1'.allocs.length πA := by simpa [h1', applySpecWrites_length] using hFix
    have hEqHeaps : h2' = renameHeap πA h1' := by
      apply renameHeap_ext; intro q
      rw [renameHeap_get?_inv πA hFix1']
      simp only [h1', h2', applySpecWrites_get?, renameHeap_get?_inv πA hFix]
      cases hg : h.get? (πA.invFun q) with
      | none => rfl
      | some a =>
        simp only [Option.map_some, Option.some.injEq]
        cases hAl : a.alive with
        | false => simp
        | true =>
          simp only [↓reduceIte]; congr 1; funext key
          classical
          have hIff : (∃ (j : Nat) (ob : BufferVal) (c : Coord), (outBufs.map (renameBuf πA))[j]? = some ob ∧
              ob.backing = .alloc q ∧ ob.isEmpty = false ∧ ob.ContainsCoord c ∧
              foldCoord a.dims (ob.toAllocCoord c) = key) ↔
            (∃ (j : Nat) (ob : BufferVal) (c : Coord), outBufs[j]? = some ob ∧
              ob.backing = .alloc (πA.invFun q) ∧ ob.isEmpty = false ∧ ob.ContainsCoord c ∧
              foldCoord a.dims (ob.toAllocCoord c) = key) := by
            constructor
            · rintro ⟨j, ob', c, hj, hBk, hNe, hCc, hFold⟩
              rw [List.getElem?_map] at hj
              cases ho : outBufs[j]? with
              | none => simp [ho] at hj
              | some ob =>
                simp only [ho, Option.map_some, Option.some.injEq] at hj; subst ob'
                refine ⟨j, ob, c, ho, ?_, hNe, hCc, hFold⟩
                cases hB : ob.backing <;> simp [renameBuf, renameBacking, hB] at hBk
                rw [← hBk, πA.left_inv]
            · rintro ⟨j, ob, c, hj, hBk, hNe, hCc, hFold⟩
              refine ⟨j, renameBuf πA ob, c, by simp [hj], by simp [renameBuf, renameBacking, hBk, πA.right_inv],
                hNe, hCc, hFold⟩
          by_cases h1 : ∃ (j : Nat) (ob : BufferVal) (c : Coord), outBufs[j]? = some ob ∧ ob.backing = .alloc (πA.invFun q) ∧
              ob.isEmpty = false ∧ ob.ContainsCoord c ∧ foldCoord a.dims (ob.toAllocCoord c) = key
          · have h2 := hIff.mpr h1
            simp only [h1, h2, ↓reduceDIte, hInMath]
            suffices ∀ (j₂ : Nat) (ob₂' : BufferVal) (c₂ : Coord),
                (outBufs.map (renameBuf πA))[j₂]? = some ob₂' →
                ob₂'.backing = .alloc q → ob₂'.isEmpty = false → ob₂'.ContainsCoord c₂ →
                foldCoord a.dims (ob₂'.toAllocCoord c₂) = key →
                opSpec scalars (inBufs.map (readMathBuf h)) j₂ c₂ =
                opSpec scalars (inBufs.map (readMathBuf h)) h1.choose h1.choose_spec.choose_spec.choose by
              obtain ⟨hj₂, hBk₂, hNe₂, hCc₂, hFold₂⟩ := h2.choose_spec.choose_spec.choose_spec
              exact this _ _ _ hj₂ hBk₂ hNe₂ hCc₂ hFold₂
            intro j₂ ob₂' c₂ hj₂ hBk₂ hNe₂ hCc₂ hFold₂
            simp only [List.getElem?_map, Option.map_eq_some_iff] at hj₂
            obtain ⟨ob₂, ho₂, rfl⟩ := hj₂
            have hBk₂' : ob₂.backing = .alloc (πA.invFun q) := by
              cases hB : ob₂.backing <;> simp [renameBuf, renameBacking, hB] at hBk₂
              rw [← hBk₂, πA.left_inv]
            have hPostRead := hPost.1 j₂ ob₂ ho₂ (by simp [BufferVal.isNull, BufBacking.isNone, hBk₂']) hNe₂ c₂ hCc₂
            have hDirectRead : h1'.readBuf ob₂ c₂ =
                opSpec scalars (inBufs.map (readMathBuf h)) h1.choose h1.choose_spec.choose_spec.choose := by
              unfold Heap.readBuf
              have hCont : ob₂.containsCoord c₂ = true := by
                unfold BufferVal.containsCoord; rw [List.all_eq_true]
                intro ⟨d, i⟩ hm; rw [List.mem_iff_getElem?] at hm; obtain ⟨idx, hIdx⟩ := hm
                simp only [List.getElem?_zipIdx, Option.map_eq_some_iff] at hIdx
                obtain ⟨d', hd', hEq⟩ := hIdx; rcases hEq with ⟨rfl, rfl⟩
                simpa [DimVal.contains, DimVal.Contains, Interval.contains, Interval.Contains] using hCc₂ idx d hd'
              simp only [hCont, Bool.not_true, Bool.false_eq_true, ↓reduceIte, hBk₂']
              change foldCoord a.dims (ob₂.toAllocCoord c₂) = key at hFold₂
              simp only [h1', applySpecWrites_get?, hg, Option.map_some, hAl, ↓reduceIte, Alloc.read, hFold₂, h1, ↓reduceDIte]
            exact hPostRead.symm.trans hDirectRead
          · have h2 : ¬ ∃ (j : Nat) (ob : BufferVal) (c : Coord), (outBufs.map (renameBuf πA))[j]? = some ob ∧
                ob.backing = .alloc q ∧ ob.isEmpty = false ∧ ob.ContainsCoord c ∧
                foldCoord a.dims (ob.toAllocCoord c) = key := mt hIff.mp h1
            simp only [h1, h2, ↓reduceDIte]
    have hPost2 : CallbackPost opSpec (inBufs.map (renameBuf πA)) (outBufs.map (renameBuf πA)) scalars (renameHeap πA h) h2' := by
      rw [hEqHeaps]
      refine ⟨?_, ?_, ?_⟩
      · intro j ob' hj' hNn' hNe' c hCc
        rw [List.getElem?_map] at hj'
        cases ho : outBufs[j]? with
        | none => simp [ho] at hj'
        | some ob =>
          simp only [ho, Option.map_some, Option.some.injEq] at hj'; subst ob'
          rw [renameHeap_readBuf πA hFix1' ob c, hInMath]
          have hNn : ob.isNull = false := by
            cases hB : ob.backing <;> simp [BufferVal.isNull, renameBuf, renameBacking, hB] at hNn' ⊢ <;> exact hNn'
          exact hPost.1 j ob ho hNn hNe' c hCc
      · intro ob' id' a hMem' hBk' hGet'
        obtain ⟨ob, hMem, rfl⟩ := List.mem_map.mp hMem'
        have hBk : ob.backing = .alloc (πA.invFun id') := by
          cases hB : ob.backing <;> simp [renameBuf, renameBacking, hB] at hBk'; rw [← hBk', πA.left_inv]
        rw [renameHeap_get?_inv πA hFix] at hGet'
        obtain ⟨a', hGet1', hD, hEs, hSt, hAl, hUnw⟩ := hPost.2.1 ob (πA.invFun id') a hMem hBk hGet'
        refine ⟨a', by rwa [renameHeap_get?_inv πA hFix1'], hD, hEs, hSt, hAl, fun key hNotW => hUnw key fun hW => hNotW ?_⟩
        obtain ⟨ob0, hM0, hBk0, hNe0, c0, hCc0, hF0⟩ := hW
        exact ⟨renameBuf πA ob0, List.mem_map_of_mem hM0, by simp [renameBuf, renameBacking, hBk0, πA.right_inv], hNe0, c0, hCc0, hF0⟩
      · intro id' a hNotIn hGet'
        rw [renameHeap_get?_inv πA hFix] at hGet'
        rw [renameHeap_get?_inv πA hFix1']
        apply hPost.2.2 (πA.invFun id') a _ hGet'
        intro hIn; apply hNotIn
        rw [List.mem_filterMap] at hIn ⊢
        obtain ⟨ob, hMob, hAid⟩ := hIn
        refine ⟨renameBuf πA ob, List.mem_map_of_mem hMob, ?_⟩
        cases hB : ob.backing <;> simp [BufferVal.allocId?, BufBacking.allocId?, renameBuf, renameBacking, hB] at hAid ⊢
        rw [hAid, πA.right_inv]
    split
    · exact congrArg Except.ok hEqHeaps
    · exact False.elim (‹¬ _› hPost2)
  · cases hCb

theorem execCopyStmt_rename {fnEnv : PureExprEnv} {td₁ td₂ : TaskId → Bool}
    {env : Env} {st st' : RuntimeState} {srcBuf dstBuf : BufferVal} {srcX : List Expr}
    {dstX : List Var} {padBuf? : Option BufferVal}
    (hP : isPureExprList srcX = true) (hFix : AllocPermFixesGe st.heap.allocs.length πA)
    (hCopy : execCopyStmt fnEnv td₁ env st srcBuf srcX dstBuf dstX padBuf? = .ok st') :
    execCopyStmt fnEnv td₂ (renameEnv πA env) (renameState πA st)
      (renameBuf πA srcBuf) srcX (renameBuf πA dstBuf) dstX (padBuf?.map (renameBuf πA)) =
      .ok (renameState πA st') := by
  have hNullEmpty : ((renameBuf πA dstBuf).isEmpty || (renameBuf πA dstBuf).isNull) = (dstBuf.isEmpty || dstBuf.isNull) := by
    cases hB : dstBuf.backing <;> simp [BufferVal.isNull, BufferVal.isEmpty, BufBacking.isNone, renameBuf, renameBacking, hB]
  by_cases hEmpty : (dstBuf.isEmpty || dstBuf.isNull) = true
  · simp only [execCopyStmt, hNullEmpty, hEmpty, ↓reduceIte] at hCopy ⊢; cases hCopy; rfl
  · have hNotR : ¬ ((renameBuf πA dstBuf).isEmpty || (renameBuf πA dstBuf).isNull) = true := hNullEmpty.symm ▸ hEmpty
    rw [execCopyStmt_eq_foldlM _ _ _ _ _ _ _ _ _ hEmpty] at hCopy
    rw [execCopyStmt_eq_foldlM _ _ _ _ _ _ _ _ _ hNotR]
    have hDom : (renameBuf πA dstBuf).domain = dstBuf.domain := rfl
    rw [hDom]
    have hStepRename : ∀ s₀ c s₁, AllocPermFixesGe s₀.heap.allocs.length πA →
        execCopyStep fnEnv td₁ env srcBuf dstBuf srcX dstX padBuf? s₀ c = .ok s₁ →
        execCopyStep fnEnv td₂ (renameEnv πA env) (renameBuf πA srcBuf) (renameBuf πA dstBuf)
          srcX dstX (padBuf?.map (renameBuf πA)) (renameState πA s₀) c = .ok (renameState πA s₁) ∧
        AllocPermFixesGe s₁.heap.allocs.length πA := by
      intro s₀ c s₁ hF hs; unfold execCopyStep at hs ⊢; simp only [bind, Except.bind] at hs ⊢
      cases hEv1 : evalIntExprList fnEnv td₁ (bindOutputCoords env dstX c) s₀ srcX with
      | error _ => rw [hEv1] at hs; cases hs
      | ok pr =>
        rcases pr with ⟨sc, sA⟩; rw [hEv1] at hs; dsimp only at hs
        have hV : EnvValRel (fun id => some (πA.toFun id)) (bindOutputCoords env dstX c)
            (bindOutputCoords (renameEnv πA env) dstX c) := by
          rw [← renameEnv_bindOutputCoords πA env dstX c]; exact envValRel_renameEnv πA _
        obtain ⟨hSA, hEv2All⟩ := evalIntExprList_rel_ok hP hV hEv1; subst sA
        have hEv2 := (evalIntExprList_td fnEnv td₂ td₁ hP).trans (hEv2All (renameState πA s₀))
        rw [hEv2]; dsimp only
        have hSrcNull : (renameBuf πA srcBuf).isNull = srcBuf.isNull := by
          cases hB : srcBuf.backing <;> simp [BufferVal.isNull, BufBacking.isNone, renameBuf, renameBacking, hB]
        have hSrcCont : (renameBuf πA srcBuf).containsCoord sc = srcBuf.containsCoord sc := rfl
        rw [hSrcNull, hSrcCont]
        split at hs
        · rename_i hCond; simp only [hCond, ↓reduceIte, renameState, renameHeap_readBuf πA hF]
          cases hr : s₀.heap.readBuf srcBuf sc with
          | none => simp [hr] at hs
          | some v =>
            simp only [hr] at hs; dsimp only; rw [renameHeap_writeBuf πA hF]
            cases hw : s₀.heap.writeBuf dstBuf c v with
            | none => simp [hw] at hs
            | some h' =>
              simp only [hw, Except.ok.injEq, Option.map_some] at hs ⊢; subst hs
              exact ⟨rfl, (heap_writeBuf_allocs_length hw) ▸ hF⟩
        · rename_i hCond; simp only [hCond, Bool.false_eq_true, ↓reduceIte]
          cases hPad : padBuf? with
          | none => simp only [hPad, Option.map_none, Except.ok.injEq] at hs ⊢; subst hs; exact ⟨rfl, hF⟩
          | some pb =>
            simp only [hPad, Option.map_some] at hs ⊢
            have hPbNull : (renameBuf πA pb).isNull = pb.isNull := by
              cases hB : pb.backing <;> simp [BufferVal.isNull, BufBacking.isNone, renameBuf, renameBacking, hB]
            have hPbCont : (renameBuf πA pb).containsCoord c = pb.containsCoord c := rfl
            rw [hPbNull, hPbCont]
            split at hs
            · rename_i hPC; simp only [hPC, ↓reduceIte, renameState, renameHeap_readBuf πA hF]
              cases hr : s₀.heap.readBuf pb c with
              | none => simp [hr] at hs
              | some v =>
                simp only [hr] at hs; dsimp only; rw [renameHeap_writeBuf πA hF]
                cases hw : s₀.heap.writeBuf dstBuf c v with
                | none => simp [hw] at hs
                | some h' =>
                  simp only [hw, Except.ok.injEq, Option.map_some] at hs ⊢; subst hs
                  exact ⟨rfl, (heap_writeBuf_allocs_length hw) ▸ hF⟩
            · cases hs
    suffices ∀ (cs : List Coord) (s₀ s₁ : RuntimeState), AllocPermFixesGe s₀.heap.allocs.length πA →
        cs.foldlM (execCopyStep fnEnv td₁ env srcBuf dstBuf srcX dstX padBuf?) s₀ = .ok s₁ →
        cs.foldlM (execCopyStep fnEnv td₂ (renameEnv πA env) (renameBuf πA srcBuf) (renameBuf πA dstBuf)
          srcX dstX (padBuf?.map (renameBuf πA))) (renameState πA s₀) = .ok (renameState πA s₁) from
      this _ st st' hFix hCopy
    intro cs; induction cs with
    | nil => intro s₀ s₁ _ h; simp only [List.foldlM_nil, pure, Except.pure, Except.ok.injEq] at h; subst h; rfl
    | cons c rest ih =>
      intro s₀ s₁ hF h; simp only [List.foldlM_cons, bind, Except.bind] at h ⊢
      cases hs : execCopyStep fnEnv td₁ env srcBuf dstBuf srcX dstX padBuf? s₀ c with
      | error _ => rw [hs] at h; cases h
      | ok sA =>
        rw [hs] at h; obtain ⟨hSR, hFA⟩ := hStepRename s₀ c sA hF hs
        rw [hSR]; exact ih sA s₁ hFA h

theorem semsRel_renameSems (s : Semaphores) :
    SemsRel (fun id => some (πA.toFun id)) s (renameSems πA s) := fun p₁ p₂ hp => by
  rcases p₁ with ⟨bk1, c1⟩; rcases p₂ with ⟨bk2, c2⟩; rcases hp with ⟨rfl, hBk⟩
  unfold renameSems renameBufPtr; congr 1
  simp only [BufPtr.mk.injEq, and_true]
  cases bk1 <;> cases bk2 <;> simp [BackingRel, renameBacking, IdPerm.symm] at hBk ⊢
  · rw [← hBk, πA.left_inv]
  · exact hBk

theorem semsRel_renameSems_eq {s₁ s₂ : Semaphores}
    (h : SemsRel (fun id => some (πA.toFun id)) s₁ s₂) : s₂ = renameSems πA s₁ := by
  funext p; rcases p with ⟨bk, c⟩; unfold renameSems
  have hp : PtrRel (fun id => some (πA.toFun id)) (renameBufPtr πA.symm ⟨bk, c⟩) ⟨bk, c⟩ := by
    refine ⟨rfl, ?_⟩
    cases bk <;> simp [renameBufPtr, renameBacking, IdPerm.symm, BackingRel, πA.right_inv]
  exact (h _ _ hp).symm

@[simp] theorem renameTasks_length (ts : List TaskStatus) : (renameTasks πA πT ts).length = ts.length := by
  simp [renameTasks]

theorem renameTasks_getElem? {ts : List TaskStatus} (hFixT : TaskPermFixesGe ts.length πT) (tid : TaskId) :
    (renameTasks πA πT ts)[(πT.toFun tid).id]? = (ts[tid.id]?).map (renameTaskStatus πA πT) := by
  unfold renameTasks
  by_cases hLt : tid.id < ts.length
  · have hLt' : (πT.toFun tid).id < ts.length := hFixT.lt hLt
    simp only [List.getElem?_map, List.getElem?_range hLt', Option.map_some, πT.left_inv,
      List.getElem?_eq_getElem hLt, Option.getD_some]
  · have hGe : ts.length ≤ tid.id := Nat.le_of_not_lt hLt
    rw [hFixT tid hGe, List.getElem?_eq_none (by simp [hGe]), List.getElem?_eq_none hGe]; rfl

theorem renameTasks_getElem?_inv {ts : List TaskStatus} (hFixT : TaskPermFixesGe ts.length πT) (tid : TaskId) :
    (renameTasks πA πT ts)[tid.id]? = (ts[(πT.invFun tid).id]?).map (renameTaskStatus πA πT) := by
  have := renameTasks_getElem? πA πT hFixT (πT.invFun tid); rwa [πT.right_inv] at this

theorem renameTasks_set {ts : List TaskStatus} (hFixT : TaskPermFixesGe ts.length πT)
    (tid : TaskId) (st : TaskStatus) :
    (renameTasks πA πT ts).set (πT.toFun tid).id (renameTaskStatus πA πT st) =
      renameTasks πA πT (ts.set tid.id st) := by
  apply List.ext_getElem?; intro i
  have hFixT' : TaskPermFixesGe (ts.set tid.id st).length πT := by simpa using hFixT
  rw [renameTasks_getElem?_inv πA πT hFixT' ⟨i⟩]
  by_cases hEq : i = (πT.toFun tid).id
  · subst hEq
    have hInv : πT.invFun ⟨(πT.toFun tid).id⟩ = tid := πT.left_inv tid
    by_cases hLt : tid.id < ts.length
    · rw [List.getElem?_set_self (by simp [hFixT.lt hLt]), hInv, List.getElem?_set_self hLt]; rfl
    · have hGe : ts.length ≤ tid.id := Nat.le_of_not_lt hLt
      rw [hInv, List.getElem?_eq_none (by simp [hFixT tid hGe, hGe]),
        List.getElem?_eq_none (by simp [hGe])]; rfl
  · have hNe1 : (πT.toFun tid).id ≠ i := Ne.symm hEq
    have hNe2 : tid.id ≠ (πT.invFun ⟨i⟩).id := fun e => hEq (by
      have h1 : tid = πT.invFun ⟨i⟩ := by
        cases hT : tid; cases hI : πT.invFun ⟨i⟩; rw [hT, hI] at e; simp at e; subst e; rfl
      rw [h1, πT.right_inv])
    rw [List.getElem?_set_ne hNe1, List.getElem?_set_ne hNe2]
    exact renameTasks_getElem?_inv πA πT hFixT ⟨i⟩

theorem renameTasks_append {ts ws : List TaskStatus} (hFixT : TaskPermFixesGe ts.length πT) :
    renameTasks πA πT (ts ++ ws) = renameTasks πA πT ts ++ ws.map (renameTaskStatus πA πT) := by
  apply List.ext_getElem?; intro i
  have hFixT' : TaskPermFixesGe (ts ++ ws).length πT := hFixT.mono (by simp)
  rw [renameTasks_getElem?_inv πA πT hFixT' ⟨i⟩]
  by_cases hLt : i < ts.length
  · have hInvLt : (πT.invFun ⟨i⟩).id < ts.length := hFixT.inv_lt hLt
    rw [List.getElem?_append_left hInvLt, List.getElem?_append_left (by simp [hLt])]
    exact (renameTasks_getElem?_inv πA πT hFixT ⟨i⟩).symm
  · have hGe : ts.length ≤ i := Nat.le_of_not_lt hLt
    have hInv : πT.invFun ⟨i⟩ = ⟨i⟩ := hFixT.inv_fixes hGe
    rw [hInv, List.getElem?_append_right hGe, List.getElem?_append_right (by simp [hGe]),
      renameTasks_length, List.getElem?_map]

theorem renameConcState_allDone {cs : ConcState} (hFixT : TaskPermFixesGe cs.tasks.length πT)
    (ch : List TaskId) :
    (renameConcState πA πT cs).allDone (ch.map πT.toFun) = cs.allDone ch := by
  unfold ConcState.allDone; rw [List.all_map]; congr 1; funext t
  simp only [Function.comp_apply, ConcState.isTaskDone, renameConcState]
  rw [renameTasks_getElem? πA πT hFixT t]
  cases cs.tasks[t.id]? with
  | none => rfl
  | some ts => cases ts <;> rfl

theorem renameConcState_firstFailureCode {cs : ConcState} (hFixT : TaskPermFixesGe cs.tasks.length πT)
    (ch : List TaskId) :
    (renameConcState πA πT cs).firstFailureCode (ch.map πT.toFun) = cs.firstFailureCode ch := by
  unfold ConcState.firstFailureCode; rw [List.foldl_map]
  suffices ∀ (xs : List TaskId) (acc : Int),
      xs.foldl (fun a t => if a != 0 then a else match (renameConcState πA πT cs).taskReturnCode? (πT.toFun t) with | some c => c | none => 0) acc =
      xs.foldl (fun a t => if a != 0 then a else match cs.taskReturnCode? t with | some c => c | none => 0) acc from
    this ch 0
  intro xs; induction xs with
  | nil => intro _; rfl
  | cons t rest ih =>
    intro acc; simp only [List.foldl_cons]
    have hRC : (renameConcState πA πT cs).taskReturnCode? (πT.toFun t) = cs.taskReturnCode? t := by
      unfold ConcState.taskReturnCode? renameConcState; dsimp only
      rw [renameTasks_getElem? πA πT hFixT t]
      cases cs.tasks[t.id]? with | none => rfl | some ts => cases ts <;> rfl
    rw [hRC]; exact ih _

theorem renameConcState_spawnParallelLoop {cs : ConcState} {sh₃ : RuntimeState}
    (hFixT : TaskPermFixesGe cs.tasks.length πT)
    (tid : TaskId) (env : Env) (k : List KontFrame) (sym : Var) (body : Stmt) (iters : List Int) :
    spawnParallelLoop (renameConcState πA πT cs) (renameState πA sh₃)
      (πT.toFun tid) (renameEnv πA env) (k.map (renameKontFrame πA πT)) sym body iters =
      renameConcState πA πT (spawnParallelLoop cs sh₃ tid env k sym body iters) := by
  unfold spawnParallelLoop ConcState.spawnTasks ConcState.setTask renameConcState
  dsimp only
  have hChEq : (List.range iters.length).map (fun j => TaskId.mk (cs.tasks.length + j)) =
      ((List.range iters.length).map (fun j => TaskId.mk (cs.tasks.length + j))).map πT.toFun := by
    rw [List.map_map]; apply List.map_congr_left; intro j _
    exact (hFixT ⟨cs.tasks.length + j⟩ (Nat.le_add_right _ _)).symm
  have hWorkersEq : (iters.map fun i => TaskStatus.running (initWorkerTask (renameEnv πA env) body (some sym)).1
      ((initWorkerTask (renameEnv πA env) body (some sym)).2.set sym (.int i)) []) =
      (iters.map fun i => TaskStatus.running (initWorkerTask env body (some sym)).1
        ((initWorkerTask env body (some sym)).2.set sym (.int i)) []).map (renameTaskStatus πA πT) := by
    rw [List.map_map]; apply List.map_congr_left; intro i _
    simp only [Function.comp_apply, renameTaskStatus, renameEnv_initWorkerTask, renameEnv_set,
      renameVal, List.map_nil]
  have hFixApp : TaskPermFixesGe (cs.tasks ++ iters.map fun i =>
      TaskStatus.running (initWorkerTask env body (some sym)).1
        ((initWorkerTask env body (some sym)).2.set sym (.int i)) []).length πT := hFixT.mono (by simp)
  congr 1
  simp only [renameTasks_length, List.length_map]
  rw [hWorkersEq, ← renameTasks_append πA πT hFixT]
  have hSet := renameTasks_set πA πT hFixApp tid
    (.returnOk (.joinLoop ((List.range iters.length).map fun j => TaskId.mk (cs.tasks.length + j)) env :: k))
  simp only [renameTaskStatus, renameKontFrame, List.map_cons] at hSet
  conv_lhs => rw [hChEq]
  exact hSet

theorem renameConcState_setTask {cs : ConcState} (hFixT : TaskPermFixesGe cs.tasks.length πT)
    (tid : TaskId) (ts : TaskStatus) (sh : RuntimeState) :
    { (renameConcState πA πT cs).setTask (πT.toFun tid) (renameTaskStatus πA πT ts) with shared := renameState πA sh } =
      renameConcState πA πT { cs.setTask tid ts with shared := sh } := by
  simp only [ConcState.setTask, renameConcState, renameTasks_set πA πT hFixT]

theorem renameConcState_wf {cs : ConcState} (hWf : ConcWf cs) :
    ConcWf (renameConcState πA πT cs) := by
  intro t ht
  unfold renameConcState renameTasks at ht; dsimp only at ht
  obtain ⟨i, _, rfl⟩ := List.mem_map.mp ht
  have hTS : ∀ ts : TaskStatus, ts.syncWellFormed = true → (renameTaskStatus πA πT ts).syncWellFormed = true := by
    intro ts hts
    have hKF : ∀ f : KontFrame, f.syncWellFormed = true → (renameKontFrame πA πT f).syncWellFormed = true := by
      intro f hf; cases f <;> exact hf
    cases ts with
    | running s e k =>
      simp only [renameTaskStatus, TaskStatus.syncWellFormed, Bool.and_eq_true, List.all_eq_true] at hts ⊢
      exact ⟨hts.1, fun f hf => by obtain ⟨f0, hf0, rfl⟩ := List.mem_map.mp hf; exact hKF f0 (hts.2 f0 hf0)⟩
    | returnOk k =>
      simp only [renameTaskStatus, TaskStatus.syncWellFormed, List.all_eq_true] at hts ⊢
      exact fun f hf => by obtain ⟨f0, hf0, rfl⟩ := List.mem_map.mp hf; exact hKF f0 (hts f0 hf0)
    | unwindFail _ k =>
      simp only [renameTaskStatus, TaskStatus.syncWellFormed, List.all_eq_true] at hts ⊢
      exact fun f hf => by obtain ⟨f0, hf0, rfl⟩ := List.mem_map.mp hf; exact hKF f0 (hts f0 hf0)
    | done _ => rfl
  apply hTS
  cases hg : cs.tasks[(πT.invFun ⟨i⟩).id]? with
  | none => rfl
  | some ts => exact hWf ts (List.mem_of_getElem? hg)

end RenameLemmas

/-- Every `NoFailStep` is strictly equivariant under `(πA, πT)` fixing future IDs. -/
theorem noFailStep_equivariant {opEnv : OpEnv} {πA : IdPerm AllocId} {πT : IdPerm TaskId}
    {tid : TaskId} {isPar : Bool} {cs cs' : ConcState}
    (hWf : ConcWf cs)
    (hFixA : AllocPermFixesGe cs.shared.heap.allocs.length πA)
    (hFixT : TaskPermFixesGe cs.tasks.length πT)
    (hStep : NoFailStep opEnv tid isPar cs cs') :
    NoFailStep opEnv (πT.toFun tid) isPar (renameConcState πA πT cs) (renameConcState πA πT cs') := by
  set csR := renameConcState πA πT cs
  have hAtR : ∀ {ts}, cs.tasks[tid.id]? = some ts → csR.tasks[(πT.toFun tid).id]? = some (renameTaskStatus πA πT ts) :=
    fun hAt => by simp only [csR, renameConcState, renameTasks_getElem? πA πT hFixT tid, hAt, Option.map_some]
  have hWfAt : ∀ {ts}, cs.tasks[tid.id]? = some ts → ts.syncWellFormed = true :=
    fun hAt => hWf _ (List.mem_of_getElem? hAt)
  have hSetEq : ∀ ts, csR.setTask (πT.toFun tid) (renameTaskStatus πA πT ts) =
      renameConcState πA πT (cs.setTask tid ts) := fun ts => by
    simp only [csR, ConcState.setTask, renameConcState, renameTasks_set πA πT hFixT]
  cases hStep with
  | ret_done hAt => rw [← hSetEq]; exact .ret_done (hAtR hAt)
  | ret_seq_nil hAt => rw [← hSetEq]; exact .ret_seq_nil (hAtR hAt)
  | ret_seq_cons hAt => rw [← hSetEq]; exact .ret_seq_cons (hAtR hAt)
  | ret_restoreEnv hAt => rw [← hSetEq]; exact .ret_restoreEnv (hAtR hAt)
  | ret_freeOnExit hAt =>
    rename_i id saved k
    have hEq : (csR.setTask (πT.toFun tid) (renameTaskStatus πA πT (.returnOk k))).freeOnShared (πA.toFun id) =
        renameConcState πA πT ((cs.setTask tid (.returnOk k)).freeOnShared id) := by
      simp only [ConcState.freeOnShared, hSetEq, renameConcState, renameState]
      congr 2; exact renameHeap_freeIfAlive πA hFixA id
    rw [← hEq]; exact .ret_freeOnExit (hAtR hAt)
  | ret_loopNext_nil hAt => rw [← hSetEq]; exact .ret_loopNext_nil (hAtR hAt)
  | ret_loopNext_cons hAt =>
    rename_i sym i rest body saved k
    have hS : renameTaskStatus πA πT (.running body (saved.set sym (.int i)) (.loopNext sym rest body saved :: k)) =
        .running body ((renameEnv πA saved).set sym (.int i)) (.loopNext sym rest body (renameEnv πA saved) :: k.map (renameKontFrame πA πT)) := by
      simp [renameTaskStatus, renameKontFrame, renameEnv_set, renameVal]
    rw [← hSetEq, hS]; exact .ret_loopNext_cons (hAtR hAt)
  | ret_joinLoop hAt hAll hFc =>
    rw [← hSetEq]
    exact .ret_joinLoop (hAtR hAt)
      ((renameConcState_allDone πA πT hFixT _).trans hAll)
      ((renameConcState_firstFailureCode πA πT hFixT _).trans hFc)
  | step_nop hAt => rw [← hSetEq]; exact .step_nop (hAtR hAt)
  | step_block hAt => rw [← hSetEq]; exact .step_block (hAtR hAt)
  | step_call_ok hAt hIn hOut hSc hOp hCb =>
    rename_i env k opId inSyms outSyms scalarExprs attrs inBufs outBufs scalars sh₁ opSpec h'
    have hw := hWfAt hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    obtain ⟨hS1, hSc2⟩ := evalIntExprList_rel_ok hw.1 (envValRel_renameEnv πA env) hSc; subst hS1
    have hScR := (evalIntExprList_td opEnv.exprFns csR.isTaskDone cs.isTaskDone hw.1).trans (hSc2 csR.shared)
    have hInR : lookupBuffers (renameEnv πA env) inSyms = .ok (inBufs.map (renameBuf πA)) := by
      rw [renameEnv_lookupBuffers, hIn]; rfl
    have hOutR : lookupBuffers (renameEnv πA env) outSyms = .ok (outBufs.map (renameBuf πA)) := by
      rw [renameEnv_lookupBuffers, hOut]; rfl
    have hCbR := cbSpec_rename πA hFixA hCb
    rw [← renameConcState_setTask πA πT hFixT tid (.returnOk k) { cs.shared with heap := h' }]
    exact .step_call_ok (hAtR hAt) hInR hOutR hScR hOp hCbR
  | step_copy hAt hSrc hDst hPad hCopy =>
    rename_i env k copyOpId src dst srcX dstX pad? srcBuf dstBuf padBuf? sh'
    have hw := hWfAt hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    have hSrcR : (renameEnv πA env).lookupBuf src = some (renameBuf πA srcBuf) := by rw [renameEnv_lookupBuf, hSrc]; rfl
    have hDstR : (renameEnv πA env).lookupBuf dst = some (renameBuf πA dstBuf) := by rw [renameEnv_lookupBuf, hDst]; rfl
    have hPadR : match (generalizing := false) pad? with
        | none => padBuf?.map (renameBuf πA) = none
        | some pv => ∃ pb, (renameEnv πA env).lookupBuf pv = some pb ∧ padBuf?.map (renameBuf πA) = some pb := by
      cases pad? with
      | none => rw [hPad]; rfl
      | some pv => obtain ⟨pb, hPb, rfl⟩ := hPad; exact ⟨renameBuf πA pb, by rw [renameEnv_lookupBuf, hPb]; rfl, rfl⟩
    have hCopyR := execCopyStmt_rename πA (td₂ := csR.isTaskDone) hw.1 hFixA hCopy
    rw [← renameConcState_setTask πA πT hFixT tid (.returnOk k) sh']
    exact .step_copy (hAtR hAt) hSrcR hDstR hPadR hCopyR
  | step_let hAt hLets =>
    rename_i env env₁ k lets body isCl isCo maxS sh₁
    have hw := hWfAt hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    obtain ⟨hS1, e₂', hV', hL2⟩ := evalLetExprBindings_rel_ok hw.1.1 (envValRel_renameEnv πA env) hLets; subst hS1
    have hE2Eq := envValRel_renameEnv_eq πA hV'; subst hE2Eq
    have hL2R := (evalLetExprBindings_td opEnv.exprFns csR.isTaskDone cs.isTaskDone hw.1.1).trans (hL2 csR.shared)
    rw [← renameConcState_setTask πA πT hFixT tid (.running body (applyLetEnv lets env₁ isCl) (.restoreEnv env :: k)) cs.shared]
    simpa [csR, renameConcState, renameTaskStatus, renameKontFrame, renameEnv_applyLetEnv] using NoFailStep.step_let (hAtR hAt) hL2R
  | step_loop_serial hAt hMw hBnd hStp hIt =>
    rename_i env k sym mwE bounds stepE? body mw step iv iters sh₁ sh₂ sh₃
    have hw := hWfAt hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    obtain ⟨h1, hMw2⟩ := evalIntExpr_rel_ok hw.1.1.1.1 (envValRel_renameEnv πA env) hMw; subst h1
    obtain ⟨h2, hB2⟩ := evalIntervalExpr_rel_ok hw.1.1.1.2 (envValRel_renameEnv πA env) hBnd; subst h2
    obtain ⟨h3, hS2⟩ := evalOptIntExpr_rel_ok hw.1.1.2 (envValRel_renameEnv πA env) hStp; subst h3
    rw [← renameConcState_setTask πA πT hFixT tid (.returnOk (.loopNext sym iters body env :: k)) cs.shared]
    exact .step_loop_serial (hAtR hAt)
      ((evalIntExpr_td opEnv.exprFns csR.isTaskDone cs.isTaskDone hw.1.1.1.1).trans (hMw2 csR.shared))
      ((evalIntervalExpr_td opEnv.exprFns csR.isTaskDone cs.isTaskDone hw.1.1.1.2).trans (hB2 csR.shared))
      ((evalOptIntExpr_td opEnv.exprFns csR.isTaskDone cs.isTaskDone hw.1.1.2).trans (hS2 csR.shared)) hIt
  | step_loop_parallel hAt hMw hBnd hStp hIt hMwGt hItGt =>
    rename_i env k sym mwE bounds stepE? body mw step iv iters sh₁ sh₂ sh₃
    have hw := hWfAt hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    obtain ⟨h1, hMw2⟩ := evalIntExpr_rel_ok hw.1.1.1.1 (envValRel_renameEnv πA env) hMw; subst h1
    obtain ⟨h2, hB2⟩ := evalIntervalExpr_rel_ok hw.1.1.1.2 (envValRel_renameEnv πA env) hBnd; subst h2
    obtain ⟨h3, hS2⟩ := evalOptIntExpr_rel_ok hw.1.1.2 (envValRel_renameEnv πA env) hStp; subst h3
    rw [← renameConcState_spawnParallelLoop πA πT hFixT tid env k sym body iters]
    exact .step_loop_parallel (hAtR hAt)
      ((evalIntExpr_td opEnv.exprFns csR.isTaskDone cs.isTaskDone hw.1.1.1.1).trans (hMw2 csR.shared))
      ((evalIntervalExpr_td opEnv.exprFns csR.isTaskDone cs.isTaskDone hw.1.1.1.2).trans (hB2 csR.shared))
      ((evalOptIntExpr_td opEnv.exprFns csR.isTaskDone cs.isTaskDone hw.1.1.2).trans (hS2 csR.shared)) hIt hMwGt hItGt
  | step_allocate_ok hAt hEs hDs hGe hExt hAl =>
    rename_i env k sym storage esE dimExprs body elemSize rawDims id buf hAlloc sh₁ sh₂
    have hw := hWfAt hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    obtain ⟨h1, hEs2⟩ := evalIntExpr_rel_ok hw.1.1.1 (envValRel_renameEnv πA env) hEs; subst h1
    obtain ⟨h2, hDs2⟩ := evalDimExprs_rel_ok hw.1.1.2 (envValRel_renameEnv πA env) hDs; subst h2
    have hAlR := renameHeap_alloc πA hFixA (dropTrailingBroadcasts rawDims) elemSize storage
    rw [hAl] at hAlR
    rw [← renameConcState_setTask πA πT hFixT tid
      (.running body (env.set sym (.buf buf)) (.freeOnExit id env :: k)) { cs.shared with heap := hAlloc }]
    simpa [csR, renameConcState, renameState, renameTaskStatus, renameKontFrame, renameEnv_set, renameVal] using
      NoFailStep.step_allocate_ok (hAtR hAt)
        ((evalIntExpr_td opEnv.exprFns csR.isTaskDone cs.isTaskDone hw.1.1.1).trans (hEs2 csR.shared))
        ((evalDimExprs_td opEnv.exprFns csR.isTaskDone cs.isTaskDone hw.1.1.2).trans (hDs2 csR.shared))
        hGe hExt hAlR
  | step_makeBuffer_ok hAt hEs hBase hDs hBld hVal =>
    rename_i env k sym baseE? esE? dimExprs body elemSize baseVal? rawDims buf sh₁ sh₂ sh₃
    have hw := hWfAt hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    obtain ⟨h1, hEs2⟩ := evalOptIntExpr_rel_ok hw.1.1.1.2 (envValRel_renameEnv πA env) hEs; subst h1
    obtain ⟨hS2Eq, hBaseR⟩ : sh₂ = cs.shared ∧
        (match (generalizing := false) baseE? with
          | none => baseVal?.map (renameVal πA) = none ∧ csR.shared = csR.shared
          | some be => ∃ bv, evalExpr opEnv.exprFns csR.isTaskDone (renameEnv πA env) csR.shared be = .ok (bv, csR.shared) ∧
              baseVal?.map (renameVal πA) = some bv) := by
      cases baseE? with
      | none => rcases hBase with ⟨hB, hS2⟩; subst hB; exact ⟨hS2, rfl, rfl⟩
      | some be =>
        obtain ⟨bv, hEv, hB⟩ := hBase; subst hB
        obtain ⟨hS2, bv2, hVR, hEv2⟩ := evalExpr_rel_ok hw.1.1.1.1 (envValRel_renameEnv πA env) hEv
        have hBv2 := valRel_renameVal_eq πA hVR; subst hBv2
        refine ⟨hS2, renameVal πA bv, ?_, rfl⟩
        rw [evalExpr_of_isPure opEnv.exprFns csR.isTaskDone cs.isTaskDone _ csR.shared csR.shared _ hw.1.1.1.1, hEv2 csR.shared]; rfl
    subst hS2Eq
    obtain ⟨h3, hDs2⟩ := evalDimExprs_rel_ok hw.1.1.2 (envValRel_renameEnv πA env) hDs; subst h3
    have hBldR : buildMakeBufferVal (baseVal?.map (renameVal πA)) elemSize rawDims = .ok (renameBuf πA buf) := by
      rw [buildMakeBufferVal_rename, hBld]; rfl
    rw [← renameConcState_setTask πA πT hFixT tid (.running body (env.set sym (.buf buf)) (.restoreEnv env :: k)) cs.shared]
    simpa [csR, renameConcState, renameTaskStatus, renameKontFrame, renameEnv_set, renameVal] using
      NoFailStep.step_makeBuffer_ok (hAtR hAt)
        ((evalOptIntExpr_td opEnv.exprFns csR.isTaskDone cs.isTaskDone hw.1.1.1.2).trans (hEs2 csR.shared))
        hBaseR
        ((evalDimExprs_td opEnv.exprFns csR.isTaskDone cs.isTaskDone hw.1.1.2).trans (hDs2 csR.shared))
        hBldR (by simpa [renameBuf_validate] using hVal)
  | step_cloneBuffer hAt hLk =>
    rename_i env k sym src body srcBuf
    have hLkR : (renameEnv πA env).lookupBuf src = some (renameBuf πA srcBuf) := by rw [renameEnv_lookupBuf, hLk]; rfl
    rw [← hSetEq]
    simpa [renameTaskStatus, renameKontFrame, renameEnv_set, renameVal, renameBuf_clone] using
      NoFailStep.step_cloneBuffer (opEnv := opEnv) (hAtR hAt) hLkR
  | step_cropBuffer hAt hLk hEv =>
    rename_i env k sym src bounds body srcBuf evalBounds sh₁
    have hw := hWfAt hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    obtain ⟨h1, hEv2⟩ := evalOptIntervalList_rel_ok hw.1.1 (envValRel_renameEnv πA env) hEv; subst h1
    have hLkR : (renameEnv πA env).lookupBuf src = some (renameBuf πA srcBuf) := by rw [renameEnv_lookupBuf, hLk]; rfl
    rw [← renameConcState_setTask πA πT hFixT tid
      (.running body (env.set sym (.buf (srcBuf.cropBuffer evalBounds))) (.restoreEnv env :: k)) cs.shared]
    simpa [csR, renameConcState, renameTaskStatus, renameKontFrame, renameEnv_set, renameVal, renameBuf_cropBuffer] using
      NoFailStep.step_cropBuffer (hAtR hAt) hLkR
        ((evalOptIntervalList_td opEnv.exprFns csR.isTaskDone cs.isTaskDone hw.1.1).trans (hEv2 csR.shared))
  | step_cropDim hAt hLk hEv =>
    rename_i env k sym src dim bounds body srcBuf iv sh₁
    have hw := hWfAt hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    obtain ⟨h1, hEv2⟩ := evalIntervalExprWithDefault_rel_ok hw.1.1 (envValRel_renameEnv πA env) hEv; subst h1
    have hLkR : (renameEnv πA env).lookupBuf src = some (renameBuf πA srcBuf) := by rw [renameEnv_lookupBuf, hLk]; rfl
    rw [← renameConcState_setTask πA πT hFixT tid
      (.running body (env.set sym (.buf (srcBuf.cropDim dim iv.min iv.max))) (.restoreEnv env :: k)) cs.shared]
    simpa [csR, renameConcState, renameTaskStatus, renameKontFrame, renameEnv_set, renameVal, renameBuf_cropDim] using
      NoFailStep.step_cropDim (hAtR hAt) hLkR
        ((evalIntervalExprWithDefault_td opEnv.exprFns csR.isTaskDone cs.isTaskDone hw.1.1).trans (hEv2 csR.shared))
  | step_sliceBuffer hAt hLk hEv =>
    rename_i env k sym src atCoords body srcBuf vals sh₁
    have hw := hWfAt hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    obtain ⟨h1, hEv2⟩ := evalOptIntExprList_rel_ok hw.1.1 (envValRel_renameEnv πA env) hEv; subst h1
    have hLkR : (renameEnv πA env).lookupBuf src = some (renameBuf πA srcBuf) := by rw [renameEnv_lookupBuf, hLk]; rfl
    have hEvR := (evalOptIntExprList_td opEnv.exprFns csR.isTaskDone cs.isTaskDone hw.1.1).trans (hEv2 csR.shared)
    rw [← renameConcState_setTask πA πT hFixT tid
      (.running body (env.set sym (.buf (srcBuf.sliceBuffer vals))) (.restoreEnv env :: k)) cs.shared]
    simpa [csR, renameConcState, renameTaskStatus, renameKontFrame, renameEnv_set, renameVal, renameBuf_sliceBuffer] using
      NoFailStep.step_sliceBuffer (hAtR hAt) hLkR hEvR
  | step_sliceDim hAt hLk hEv =>
    rename_i env k sym src dim atCoord body srcBuf atVal sh₁
    have hw := hWfAt hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    obtain ⟨h1, hEv2⟩ := evalIntExpr_rel_ok hw.1.1 (envValRel_renameEnv πA env) hEv; subst h1
    have hLkR : (renameEnv πA env).lookupBuf src = some (renameBuf πA srcBuf) := by rw [renameEnv_lookupBuf, hLk]; rfl
    rw [← renameConcState_setTask πA πT hFixT tid
      (.running body (env.set sym (.buf (srcBuf.sliceDim dim atVal))) (.restoreEnv env :: k)) cs.shared]
    simpa [csR, renameConcState, renameTaskStatus, renameKontFrame, renameEnv_set, renameVal, renameBuf_sliceDim] using
      NoFailStep.step_sliceDim (hAtR hAt) hLkR
        ((evalIntExpr_td opEnv.exprFns csR.isTaskDone cs.isTaskDone hw.1.1).trans (hEv2 csR.shared))
  | step_transpose hAt hLk =>
    rename_i env k sym src dims body srcBuf
    have hLkR : (renameEnv πA env).lookupBuf src = some (renameBuf πA srcBuf) := by rw [renameEnv_lookupBuf, hLk]; rfl
    rw [← hSetEq]
    simpa [renameTaskStatus, renameKontFrame, renameEnv_set, renameVal, renameBuf_transpose] using
      NoFailStep.step_transpose (opEnv := opEnv) (hAtR hAt) hLkR
  | step_check_pass hAt hEv hTr =>
    rename_i env k cond v sh₁
    have hw := hWfAt hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hw
    have hInj : ∀ i1 j1 i2, (some (πA.toFun i1) = some i2) → (some (πA.toFun j1) = some i2) → i1 = j1 :=
      fun _ _ _ h1 h2 => πA.inj (Option.some.inj (h1.trans h2.symm))
    obtain ⟨v2, st2', hEv2, hTr2, hHp1, hHp2, hTr1, hTr2Eq, hTk1, hTk2, hS'⟩ :=
      evalSyncCheck_rel opEnv.exprFns cs.isTaskDone (st₂ := csR.shared) hw.1
        (fun _ _ h => h) hInj (semsRel_renameSems πA cs.shared.sems) (envValRel_renameEnv πA env) hEv hTr
    have hSemsEq : st2'.sems = renameSems πA sh₁.sems := semsRel_renameSems_eq πA hS'
    have hSt2Eq : st2' = renameState πA sh₁ := by
      cases st2'; cases sh₁; cases cs.shared
      simp only [csR, renameConcState, renameState] at hHp1 hHp2 hTr1 hTr2Eq hTk1 hTk2 hSemsEq ⊢
      subst hHp1 hHp2 hTr1 hTr2Eq hTk1 hTk2 hSemsEq; rfl
    rw [← renameConcState_setTask πA πT hFixT tid (.returnOk k) sh₁, ← hSt2Eq]
    exact .step_check_pass (hAtR hAt) ((evalSyncCheck_td opEnv.exprFns csR.isTaskDone cs.isTaskDone hw.1).trans hEv2) hTr2

theorem parCount_map_tid (f : TaskId → TaskId) :
    ∀ steps : List (TaskId × Bool), parCount (steps.map fun (t, b) => (f t, b)) = parCount steps
  | [] => rfl
  | (_, true) :: rest => by simp only [List.map_cons, parCount, List.countP_cons]; exact congrArg (· + 1) (parCount_map_tid f rest)
  | (_, false) :: rest => by simp only [List.map_cons, parCount, List.countP_cons]; exact parCount_map_tid f rest

/-- Multi-step equivariance of `NoFailTrace` under fixed `(πA, πT)` (same `parCount`). -/
theorem noFailTrace_equivariant {opEnv : OpEnv} {πA : IdPerm AllocId} {πT : IdPerm TaskId}
    {steps : List (TaskId × Bool)} {cs cs' : ConcState}
    (hWf : ConcWf cs)
    (hFixA : AllocPermFixesGe cs.shared.heap.allocs.length πA)
    (hFixT : TaskPermFixesGe cs.tasks.length πT)
    (hTr : NoFailTrace opEnv steps cs cs') :
    NoFailTrace opEnv (steps.map fun (t, b) => (πT.toFun t, b))
      (renameConcState πA πT cs) (renameConcState πA πT cs') := by
  induction hTr with
  | nil _ => exact .nil _
  | cons hStep _ ih =>
    have hLen := noFailStep_lengths hWf hStep
    exact .cons (noFailStep_equivariant hWf hFixA hFixT hStep)
      (ih (noFailStep_preserves_wf hWf hStep) (hFixA.mono hLen.1) (hFixT.mono hLen.2.1))

end Slinky.Builder
