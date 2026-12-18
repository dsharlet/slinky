/-
Concurrent `NoFailTrace` soundness proof for `removePureDims`.

Proves:
- `removePureDims_syncWellFormed`: `removePureDims` preserves `stmtSyncWellFormed`.
- `removePureDims_noFail_sound`: every succeeding `NoFailTrace` of `removePureDims nbVars s`
  simulates a succeeding `NoFailTrace` of `s` with the exact same final `shared` state and
  universal `.done 0` status, using `ConcSim.lean` and `RemovePureDimsSlice.lean`.
-/

module

public import Slinky.Builder.StmtOpt.RemovePureDimsSlice
public import Slinky.Builder.StmtOpt.ConcSim

@[expose] public section

namespace Slinky.Builder

/-! ### Section 1: `stmtSyncWellFormed` Preservation -/

theorem wrapSliceDims_syncWellFormed (o : Var) (ds : List Nat) (body : Stmt) :
    stmtSyncWellFormed (wrapSliceDims o ds body) = stmtSyncWellFormed body := by
  unfold wrapSliceDims
  induction ds generalizing body with
  | nil => rfl
  | cons d rest ih =>
    simpa [List.foldl_cons, stmtSyncWellFormed, isPureExpr] using
      ih (.sliceDim o o d (.bufField o (.min d)) body)

theorem wrapCallSlices_syncWellFormed (slices : List (Var × List Nat)) (call : Stmt) :
    stmtSyncWellFormed (wrapCallSlices slices call) = stmtSyncWellFormed call := by
  unfold wrapCallSlices
  induction slices with
  | nil => rfl
  | cons p rest ih => simp [List.foldr_cons, wrapSliceDims_syncWellFormed, ih]

theorem removePureDimsAux_syncWellFormed_all :
    (∀ (s : Stmt) (uenv : UnitDimsEnv) (nb : NonBroadcastEnv),
      stmtSyncWellFormed s = true → stmtSyncWellFormed (removePureDimsAux uenv nb s) = true) ∧
    (∀ (ss : List Stmt) (uenv : UnitDimsEnv) (nb : NonBroadcastEnv),
      stmtListSyncWellFormed ss = true → stmtListSyncWellFormed (removePureDimsList uenv nb ss) = true) := by
  suffices h : ∀ n : Nat,
      (∀ (s : Stmt), sizeOf s ≤ n → ∀ uenv nb,
        stmtSyncWellFormed s = true → stmtSyncWellFormed (removePureDimsAux uenv nb s) = true) ∧
      (∀ (ss : List Stmt), sizeOf ss ≤ n → ∀ uenv nb,
        stmtListSyncWellFormed ss = true → stmtListSyncWellFormed (removePureDimsList uenv nb ss) = true) by
    exact ⟨fun s => (h (sizeOf s)).1 s le_rfl, fun ss => (h (sizeOf ss)).2 ss le_rfl⟩
  intro n; induction n using Nat.strong_induction_on with
  | ind n ih =>
    constructor
    · intro s hle uenv nb hWf; cases s with
      | nop | copyStmt _ _ _ _ _ _ | check _ | async _ _ _ => exact hWf
      | callStmt _ _ _ _ _ =>
        simpa [removePureDimsAux, wrapCallSlices_syncWellFormed] using hWf
      | letStmt lets body isCl _ _ =>
        cases isCl with
        | true => exact hWf
        | false =>
          simp only [removePureDimsAux, Bool.false_eq_true, ↓reduceIte, stmtSyncWellFormed, Bool.and_eq_true] at hWf ⊢
          exact ⟨hWf.1, (ih _ (by simp at hle; omega)).1 body le_rfl _ _ hWf.2⟩
      | block ss => exact (ih _ (by simp at hle; omega)).2 ss le_rfl uenv nb hWf
      | loop _ _ _ _ body | allocate _ _ _ _ body | makeBuffer _ _ _ _ body =>
        simp only [removePureDimsAux, stmtSyncWellFormed, Bool.and_eq_true] at hWf ⊢
        exact ⟨hWf.1, (ih _ (by simp at hle; omega)).1 body le_rfl _ _ hWf.2⟩
      | cropBuffer _ _ _ body | cropDim _ _ _ _ body
      | sliceBuffer _ _ _ body | sliceDim _ _ _ _ body =>
        simp only [removePureDimsAux, stmtSyncWellFormed, Bool.and_eq_true] at hWf ⊢
        exact ⟨hWf.1, (ih _ (by simp at hle; omega)).1 body le_rfl _ _ hWf.2⟩
      | cloneBuffer _ _ body | transpose _ _ _ body =>
        exact (ih _ (by simp at hle; omega)).1 body le_rfl _ _ hWf
    · intro ss hle uenv nb hWf; cases ss with
      | nil => exact hWf
      | cons s rest =>
        simp only [removePureDimsList, stmtListSyncWellFormed, Bool.and_eq_true] at hWf ⊢
        exact ⟨(ih _ (by simp at hle; omega)).1 s le_rfl uenv nb hWf.1,
          (ih _ (by simp at hle; omega)).2 rest le_rfl uenv nb hWf.2⟩

theorem removePureDims_syncWellFormed {nbVars : List Var} {s : Stmt}
    (h : stmtSyncWellFormed s = true) :
    stmtSyncWellFormed (removePureDims nbVars s) = true :=
  removePureDimsAux_syncWellFormed_all.1 s _ _ h

/-! ### Section 2: Concurrent Simulation Relations (`RpdKontRel`, `RpdTaskRel`) -/

section RpdConcSim

/-- Shift-invariance specification extracted from `RuntimeOpEnv.Refines`. -/
def OpEnvShiftSpec (opEnv : OpEnv) (spec : PipelineSpec) : Prop :=
  ∀ f ∈ spec.funcs, ∀ opId sc attrs,
    f.kind = .call opId sc attrs →
    ∀ mr, attrs.minRank = some mr →
      ∃ opSpec, opEnv.ops opId = some opSpec ∧ ShiftInvariantAbove mr opSpec

/-- Continuation stack relation for `removePureDims`: mirrors standard frames while carrying
    `UnitDimsEnvOk` / `NonBroadcastEnvOk`, plus `skip_restoreEnv_opt` for extra `.restoreEnv`
    frames pushed by `wrapCallSlices`'s `.sliceDim` wrappers. -/
inductive RpdKontRel (spec : PipelineSpec) : List KontFrame → List KontFrame → Prop where
  | nil : RpdKontRel spec [] []
  | seq {ss : List Stmt} {env : Env} {uenv : UnitDimsEnv} {nb : NonBroadcastEnv}
      {kOpt kOrig : List KontFrame} :
      UnitDimsEnvOk env uenv →
      NonBroadcastEnvOk env nb →
      stmtListHasNoClosures ss = true →
      AllCallsInSpecList spec ss →
      RpdKontRel spec kOpt kOrig →
      RpdKontRel spec
        (.seq (removePureDimsList uenv nb ss) env :: kOpt)
        (.seq ss env :: kOrig)
  | restoreEnv {env : Env} {kOpt kOrig : List KontFrame} :
      RpdKontRel spec kOpt kOrig →
      RpdKontRel spec (.restoreEnv env :: kOpt) (.restoreEnv env :: kOrig)
  | skip_restoreEnv_opt {env : Env} {kOpt kOrig : List KontFrame} :
      RpdKontRel spec kOpt kOrig →
      RpdKontRel spec (.restoreEnv env :: kOpt) kOrig
  | freeOnExit {id : AllocId} {env : Env} {kOpt kOrig : List KontFrame} :
      RpdKontRel spec kOpt kOrig →
      RpdKontRel spec (.freeOnExit id env :: kOpt) (.freeOnExit id env :: kOrig)
  | loopNext {sym : Var} {iters : List Int} {body : Stmt} {saved : Env}
      {uenv : UnitDimsEnv} {nb : NonBroadcastEnv} {kOpt kOrig : List KontFrame} :
      UnitDimsEnvOk saved uenv →
      NonBroadcastEnvOk saved nb →
      stmtHasNoClosures body = true →
      AllCallsInSpec spec body →
      RpdKontRel spec kOpt kOrig →
      RpdKontRel spec
        (.loopNext sym iters (removePureDimsAux (uenv.clear sym) (nb.clear sym) body) saved :: kOpt)
        (.loopNext sym iters body saved :: kOrig)
  | joinLoop {children : List TaskId} {saved : Env} {kOpt kOrig : List KontFrame} :
      RpdKontRel spec kOpt kOrig →
      RpdKontRel spec (.joinLoop children saved :: kOpt) (.joinLoop children saved :: kOrig)

/-- Per-task relation for `removePureDims`. -/
inductive RpdTaskRel (spec : PipelineSpec) : TaskStatus → TaskStatus → Prop where
  | running {s : Stmt} {env : Env} {uenv : UnitDimsEnv} {nb : NonBroadcastEnv}
      {kOpt kOrig : List KontFrame} :
      UnitDimsEnvOk env uenv →
      NonBroadcastEnvOk env nb →
      stmtHasNoClosures s = true →
      AllCallsInSpec spec s →
      RpdKontRel spec kOpt kOrig →
      RpdTaskRel spec
        (.running (removePureDimsAux uenv nb s) env kOpt)
        (.running s env kOrig)
  | running_call_wrap {opId : OpId} {inSyms outSyms : List Var} {sc : List Expr} {attrs : CallAttrs}
      {mr : Nat} {origEnv curEnv : Env} {flat : List (Var × Nat)} {kOpt kOrig : List KontFrame} :
      attrs.minRank = some mr →
      AllCallsInSpec spec (.callStmt opId inSyms outSyms sc attrs) →
      FlatSliceInv mr inSyms outSyms sc origEnv curEnv flat →
      RpdKontRel spec kOpt kOrig →
      RpdTaskRel spec
        (.running (wrapFlatSlices flat (.callStmt opId inSyms outSyms sc attrs)) curEnv kOpt)
        (.running (.callStmt opId inSyms outSyms sc attrs) origEnv kOrig)
  | returnOk {kOpt kOrig : List KontFrame} :
      RpdKontRel spec kOpt kOrig →
      RpdTaskRel spec (.returnOk kOpt) (.returnOk kOrig)
  | done {code : Int} :
      RpdTaskRel spec (.done code) (.done code)

private theorem rpdTaskRel_donePres (spec : PipelineSpec) : TaskRelDonePres (RpdTaskRel spec) := by
  constructor <;> (intro a b h; cases h <;> rfl)

private theorem rpdTaskRel_done_zero {spec : PipelineSpec} {b : TaskStatus}
    (h : RpdTaskRel spec (.done 0) b) : b = .done 0 := by
  cases h; rfl

private theorem buildMakeBufferVal_dims {baseVal? : Option RuntimeVal} {es : Int}
    {rawDims : List DimVal} {buf : BufferVal}
    (h : buildMakeBufferVal baseVal? es rawDims = .ok buf) :
    buf.dims = dropTrailingBroadcasts rawDims := by
  unfold buildMakeBufferVal at h
  cases baseVal? with
  | none => injection h with h; subst h; rfl
  | some v =>
    cases v with
    | int n =>
      cases n with
      | ofNat k =>
        cases k with
        | zero => injection h with h; subst h; rfl
        | succ _ => cases h
      | negSucc _ => cases h
    | ptr p? =>
      cases p? with
      | none => injection h with h; subst h; rfl
      | some _ => injection h with h; subst h; rfl
    | buf _ | task _ => cases h

/-! ### Section 3: Step Simulation Helpers -/

private theorem concStateRel_setTask_opt {R : TaskStatus → TaskStatus → Prop}
    {csOpt csOrig : ConcState} {tid : TaskId} {tsOpt tsOpt' tsOrig : TaskStatus}
    (hRel : ConcStateRel R csOpt csOrig) (hAtOpt : csOpt.tasks[tid.id]? = some tsOpt)
    (hAtOrig : csOrig.tasks[tid.id]? = some tsOrig) (hT : R tsOpt' tsOrig) :
    ConcStateRel R (csOpt.setTask tid tsOpt') csOrig := by
  have hLen := hRel.len_eq
  refine ⟨hRel.shared_eq, by simp [ConcState.setTask, hLen], ?_⟩
  intro i a b ha hb
  simp only [ConcState.setTask, List.getElem?_set] at ha
  by_cases hEqI : tid.id = i
  · subst hEqI
    have hLt : tid.id < csOpt.tasks.length := (List.getElem?_eq_some_iff.mp hAtOpt).1
    simp only [hLt, ↓reduceIte, Option.some.injEq] at ha; subst ha
    rw [hAtOrig, Option.some.injEq] at hb; subst hb
    exact hT
  · simp only [hEqI, ↓reduceIte] at ha
    exact hRel.tasks_rel i a b ha hb

private theorem rpdStep_sim_returnOk {opEnv : OpEnv} {spec : PipelineSpec}
    {tid : TaskId} {isPar : Bool} {csOpt csOpt' csOrig : ConcState} {kOpt kOrig : List KontFrame}
    (hRel : ConcStateRel (RpdTaskRel spec) csOpt csOrig)
    (hAtOrig : csOrig.tasks[tid.id]? = some (.returnOk kOrig))
    (hK : RpdKontRel spec kOpt kOrig)
    (hAtOpt : csOpt.tasks[tid.id]? = some (.returnOk kOpt))
    (hStep : NoFailStep opEnv tid isPar csOpt csOpt') :
    ∃ stps cOrig', NoFailTrace opEnv stps csOrig cOrig' ∧ ConcStateRel (RpdTaskRel spec) csOpt' cOrig' := by
  have hDone := concStateRel_isTaskDone (rpdTaskRel_donePres spec) hRel
  have hAllD := concStateRel_allDone (rpdTaskRel_donePres spec) hRel
  have hFirst := concStateRel_firstFailureCode (rpdTaskRel_donePres spec) hRel
  cases hStep with
  | ret_done hA =>
    rw [hAtOpt] at hA; cases hA; cases hK
    exact ⟨[(tid, false)], _, .single (.ret_done hAtOrig), concStateRel_setTask_sameShared hRel tid .done⟩
  | ret_seq_nil hA =>
    rw [hAtOpt] at hA
    cases hK with
    | seq hU hNb hNc hC hRest =>
      rename_i ss _ _ _ _ _
      cases ss with
      | nil =>
        cases hA
        exact ⟨[(tid, false)], _, .single (.ret_seq_nil hAtOrig),
          concStateRel_setTask_sameShared hRel tid (.returnOk hRest)⟩
      | cons _ _ => simp [removePureDimsList] at hA
    | _ => cases hA
  | ret_seq_cons hA =>
    rw [hAtOpt] at hA
    cases hK with
    | seq hU hNb hNc hC hRest =>
      rename_i ss _ _ _ _ _
      cases ss with
      | nil => simp [removePureDimsList] at hA
      | cons s rest =>
        simp only [removePureDimsList] at hA; cases hA
        simp only [stmtListHasNoClosures, Bool.and_eq_true] at hNc
        exact ⟨[(tid, false)], _, .single (.ret_seq_cons hAtOrig),
          concStateRel_setTask_sameShared hRel tid
            (.running hU hNb hNc.1 hC.1 (.seq hU hNb hNc.2 hC.2 hRest))⟩
    | _ => cases hA
  | ret_restoreEnv hA =>
    rw [hAtOpt] at hA; cases hA
    cases hK with
    | restoreEnv hRest =>
      exact ⟨[(tid, false)], _, .single (.ret_restoreEnv hAtOrig),
        concStateRel_setTask_sameShared hRel tid (.returnOk hRest)⟩
    | skip_restoreEnv_opt hRest =>
      exact ⟨[], csOrig, .nil csOrig, concStateRel_setTask_opt hRel hAtOpt hAtOrig (.returnOk hRest)⟩
  | ret_freeOnExit hA =>
    rw [hAtOpt] at hA; cases hA
    cases hK with
    | freeOnExit hRest =>
      exact ⟨[(tid, false)], _, .single (.ret_freeOnExit hAtOrig),
        concStateRel_freeOnShared (concStateRel_setTask_sameShared hRel tid (.returnOk hRest)) _⟩
  | ret_loopNext_nil hA =>
    rw [hAtOpt] at hA; cases hA
    cases hK with
    | loopNext _ _ _ _ hRest =>
      exact ⟨[(tid, false)], _, .single (.ret_loopNext_nil hAtOrig),
        concStateRel_setTask_sameShared hRel tid (.returnOk hRest)⟩
  | ret_loopNext_cons hA =>
    rw [hAtOpt] at hA; cases hA
    cases hK with
    | loopNext hU hNb hNc hC hRest =>
      exact ⟨[(tid, false)], _, .single (.ret_loopNext_cons hAtOrig),
        concStateRel_setTask_sameShared hRel tid
          (.running (unitDimsEnvOk_clear hU _ _) (nonBroadcastEnvOk_clear hNb _ _) hNc hC
            (.loopNext hU hNb hNc hC hRest))⟩
  | ret_joinLoop hA hAD hFF =>
    rw [hAtOpt] at hA; cases hA
    cases hK with
    | joinLoop hRest =>
      rw [hAllD] at hAD; rw [hFirst] at hFF
      exact ⟨[(tid, false)], _, .single (.ret_joinLoop hAtOrig hAD hFF),
        concStateRel_setTask_sameShared hRel tid (.returnOk hRest)⟩
  | step_nop hA | step_block hA | step_call_ok hA _ _ _ _ _ | step_copy hA _ _ _ _
  | step_let hA _ | step_loop_serial hA _ _ _ _ | step_loop_parallel hA _ _ _ _ _ _
  | step_allocate_ok hA _ _ _ _ _ | step_makeBuffer_ok hA _ _ _ _ _
  | step_cloneBuffer hA _ | step_cropBuffer hA _ _ | step_cropDim hA _ _
  | step_sliceBuffer hA _ _ | step_sliceDim hA _ _ | step_transpose hA _ | step_check_pass hA _ _ =>
    rw [hAtOpt] at hA; cases hA

private theorem rpdStep_sim_call_wrap {opEnv : OpEnv} {spec : PipelineSpec}
    (hShiftSpec : OpEnvShiftSpec opEnv spec)
    {tid : TaskId} {isPar : Bool} {csOpt csOpt' csOrig : ConcState}
    {opId : OpId} {inSyms outSyms : List Var} {sc : List Expr} {attrs : CallAttrs}
    {mr : Nat} {origEnv curEnv : Env} {flat : List (Var × Nat)} {kOpt kOrig : List KontFrame}
    (hRel : ConcStateRel (RpdTaskRel spec) csOpt csOrig)
    (hAtOrig : csOrig.tasks[tid.id]? = some (.running (.callStmt opId inSyms outSyms sc attrs) origEnv kOrig))
    (hMr : attrs.minRank = some mr)
    (hCalls : AllCallsInSpec spec (.callStmt opId inSyms outSyms sc attrs))
    (hInv : FlatSliceInv mr inSyms outSyms sc origEnv curEnv flat)
    (hK : RpdKontRel spec kOpt kOrig)
    (hAtOpt : csOpt.tasks[tid.id]? =
      some (.running (wrapFlatSlices flat (.callStmt opId inSyms outSyms sc attrs)) curEnv kOpt))
    (hStep : NoFailStep opEnv tid isPar csOpt csOpt') :
    ∃ stps cOrig', NoFailTrace opEnv stps csOrig cOrig' ∧ ConcStateRel (RpdTaskRel spec) csOpt' cOrig' := by
  have hDone := concStateRel_isTaskDone (rpdTaskRel_donePres spec) hRel
  have hSh := hRel.shared_eq
  cases flat with
  | nil =>
    simp only [wrapFlatSlices] at hAtOpt
    cases hStep with
    | step_call_ok hA hIn hOut hSc hOp hCb =>
      rw [hAtOpt] at hA; cases hA
      rw [lookupBuffers_agree hInv.in_agree] at hIn
      obtain ⟨outOrig, hOutOrig, hSl⟩ := lookupBuffers_sliceRelList_to_orig hInv.out_rel hOut
      rw [hDone, hSh, evalIntExprList_agreeOn_freeVars hInv.sc_agree] at hSc
      obtain ⟨f, hf, scF, hKind⟩ := hCalls
      obtain ⟨opSpec', hOp', hShift⟩ := hShiftSpec f hf opId scF attrs hKind mr hMr
      rw [hOp, Option.some.injEq] at hOp'; subst hOp'
      have hCbOrig := cbSpec_of_sliceRelList hShift hSl hCb
      exact ⟨[(tid, false)], _, .single (.step_call_ok hAtOrig hIn hOutOrig hSc hOp hCbOrig),
        concStateRel_setTask hRel tid (.returnOk hK)⟩
    | ret_done hA | ret_seq_nil hA | ret_seq_cons hA | ret_restoreEnv hA | ret_freeOnExit hA
    | ret_loopNext_nil hA | ret_loopNext_cons hA | ret_joinLoop hA _ _ | step_nop hA | step_block hA
    | step_copy hA _ _ _ _ | step_let hA _ | step_loop_serial hA _ _ _ _
    | step_loop_parallel hA _ _ _ _ _ _ | step_allocate_ok hA _ _ _ _ _
    | step_makeBuffer_ok hA _ _ _ _ _ | step_cloneBuffer hA _ | step_cropBuffer hA _ _
    | step_cropDim hA _ _ | step_sliceBuffer hA _ _ | step_sliceDim hA _ _
    | step_transpose hA _ | step_check_pass hA _ _ =>
      rw [hAtOpt] at hA; cases hA
  | cons p rest =>
    rcases p with ⟨o, d⟩
    simp only [wrapFlatSlices] at hAtOpt
    cases hStep with
    | step_sliceDim hA hLk hEv =>
      rw [hAtOpt] at hA; cases hA
      simp only [evalIntExpr, evalExpr, evalBufField, hLk, bind, Except.bind,
        Except.ok.injEq, Prod.mk.injEq] at hEv
      rcases hEv with ⟨rfl, rfl⟩
      have hInv' := flatSliceInv_step hInv hLk
      exact ⟨[], csOrig, .nil csOrig,
        concStateRel_setTask_opt hRel hAtOpt hAtOrig (.running_call_wrap hMr hCalls hInv' (.skip_restoreEnv_opt hK))⟩
    | ret_done hA | ret_seq_nil hA | ret_seq_cons hA | ret_restoreEnv hA | ret_freeOnExit hA
    | ret_loopNext_nil hA | ret_loopNext_cons hA | ret_joinLoop hA _ _ | step_nop hA | step_block hA
    | step_call_ok hA _ _ _ _ _ | step_copy hA _ _ _ _ | step_let hA _
    | step_loop_serial hA _ _ _ _ | step_loop_parallel hA _ _ _ _ _ _
    | step_allocate_ok hA _ _ _ _ _ | step_makeBuffer_ok hA _ _ _ _ _
    | step_cloneBuffer hA _ | step_cropBuffer hA _ _ | step_cropDim hA _ _
    | step_sliceBuffer hA _ _ | step_transpose hA _ | step_check_pass hA _ _ =>
      rw [hAtOpt] at hA; cases hA

private theorem rpdStep_sim_running_view {opEnv : OpEnv} {spec : PipelineSpec}
    {tid : TaskId} {isPar : Bool} {csOpt csOpt' csOrig : ConcState}
    {s : Stmt} {env : Env} {uenv : UnitDimsEnv} {nb : NonBroadcastEnv} {kOpt kOrig : List KontFrame}
    (hRel : ConcStateRel (RpdTaskRel spec) csOpt csOrig)
    (hAtOrig : csOrig.tasks[tid.id]? = some (.running s env kOrig))
    (hU : UnitDimsEnvOk env uenv) (hNb : NonBroadcastEnvOk env nb)
    (hNc : stmtHasNoClosures s = true) (hCalls : AllCallsInSpec spec s)
    (hK : RpdKontRel spec kOpt kOrig)
    (hAtOpt : csOpt.tasks[tid.id]? = some (.running (removePureDimsAux uenv nb s) env kOpt))
    (hStep : NoFailStep opEnv tid isPar csOpt csOpt')
    (hView : (∃ sym st es dims body, s = .allocate sym st es dims body) ∨
             (∃ sym b? es? dims body, s = .makeBuffer sym b? es? dims body) ∨
             (∃ sym src body, s = .cloneBuffer sym src body) ∨
             (∃ sym src bounds body, s = .cropBuffer sym src bounds body) ∨
             (∃ sym src dim bounds body, s = .cropDim sym src dim bounds body) ∨
             (∃ sym src atC body, s = .sliceBuffer sym src atC body) ∨
             (∃ sym src dim atC body, s = .sliceDim sym src dim atC body) ∨
             (∃ sym src dims body, s = .transpose sym src dims body)) :
    ∃ stps cOrig', NoFailTrace opEnv stps csOrig cOrig' ∧ ConcStateRel (RpdTaskRel spec) csOpt' cOrig' := by
  have hDone := concStateRel_isTaskDone (rpdTaskRel_donePres spec) hRel
  have hSh := hRel.shared_eq
  rcases hView with ⟨sym, st, es, dims, body, rfl⟩ | ⟨sym, b?, es?, dims, body, rfl⟩ |
      ⟨sym, src, body, rfl⟩ | ⟨sym, src, bounds, body, rfl⟩ | ⟨sym, src, dim, bounds, body, rfl⟩ |
      ⟨sym, src, atC, body, rfl⟩ | ⟨sym, src, dim, atC, body, rfl⟩ | ⟨sym, src, dims, body, rfl⟩
  · simp only [stmtHasNoClosures, AllCallsInSpec] at hNc hCalls
    cases hStep with
    | @step_allocate_ok _ _ _ _ _ _ _ _ _ _ rawDims _ buf _ _ _ hA hEs hDs hGe hAll hAlc =>
      rw [hAtOpt] at hA; cases hA
      have hBufDims : buf.dims = dropTrailingBroadcasts rawDims := by
        have this := hAlc; unfold Heap.alloc at this; simp only [Prod.mk.injEq] at this; rw [← this.2.1]
      rw [hDone, hSh] at hEs; rw [hDone] at hDs
      have hU' := unitDimsEnvOk_set hU sym buf (pointDimIndices dims) (unitDimProp_of_pointDimIndices hDs hBufDims)
      have hNb' := nonBroadcastEnvOk_set hNb sym buf (dims.all dimHasNonZeroStride)
        (nonBroadcastProp_of_evalDimExprs hDs hBufDims)
      exact ⟨[(tid, false)], _, .single (.step_allocate_ok hAtOrig hEs hDs hGe hAll hAlc),
        concStateRel_setTask hRel tid (.running hU' hNb' hNc hCalls (.freeOnExit hK))⟩
    | _ => rw [hAtOpt] at *; cases ‹_›
  · simp only [stmtHasNoClosures, AllCallsInSpec] at hNc hCalls
    cases hStep with
    | @step_makeBuffer_ok _ _ _ _ _ _ _ _ _ _ _ rawDims buf _ _ _ hA hEs hB hDs hMk hVal =>
      rw [hAtOpt] at hA; cases hA
      rw [hDone, hSh] at hEs; rw [hDone] at hB hDs
      have hBufDims := buildMakeBufferVal_dims hMk
      have hU' := unitDimsEnvOk_set hU sym buf (pointDimIndices dims) (unitDimProp_of_pointDimIndices hDs hBufDims)
      have hNb' := nonBroadcastEnvOk_set hNb sym buf (dims.all dimHasNonZeroStride)
        (nonBroadcastProp_of_evalDimExprs hDs hBufDims)
      exact ⟨[(tid, false)], _, .single (.step_makeBuffer_ok hAtOrig hEs hB hDs hMk hVal),
        concStateRel_setTask hRel tid (.running hU' hNb' hNc hCalls (.restoreEnv hK))⟩
    | _ => rw [hAtOpt] at *; cases ‹_›
  · simp only [stmtHasNoClosures, AllCallsInSpec] at hNc hCalls
    cases hStep with
    | @step_cloneBuffer _ _ _ _ _ _ _ srcBuf hA hLk =>
      rw [hAtOpt] at hA; cases hA
      have hU' := unitDimsEnvOk_set hU sym srcBuf.clone (uenv src) fun d hd => by
        obtain ⟨b', hb', hu⟩ := hU src d hd; rw [hLk, Option.some.injEq] at hb'; subst hb'; exact hu
      have hNb' := nonBroadcastEnvOk_set hNb sym srcBuf.clone (nb src) fun hf => by
        obtain ⟨b', hb', hnb⟩ := hNb src hf; rw [hLk, Option.some.injEq] at hb'; subst hb'; exact hnb
      exact ⟨[(tid, false)], _, .single (.step_cloneBuffer hAtOrig hLk),
        concStateRel_setTask_sameShared hRel tid (.running hU' hNb' hNc hCalls (.restoreEnv hK))⟩
    | _ => rw [hAtOpt] at *; cases ‹_›
  · simp only [stmtHasNoClosures, AllCallsInSpec] at hNc hCalls
    cases hStep with
    | @step_cropBuffer _ _ _ _ _ _ _ _ srcBuf evalBounds _ hA hLk hEv =>
      rw [hAtOpt] at hA; cases hA
      rw [hDone, hSh] at hEv
      have hU' := unitDimsEnvOk_set hU sym (srcBuf.cropBuffer evalBounds) _ (unitDimProp_cropBuffer_step hLk hU hNb hEv)
      have hNb' := nonBroadcastEnvOk_set hNb sym (srcBuf.cropBuffer evalBounds) (nb src) fun hf => by
        obtain ⟨b', hb', hnb⟩ := hNb src hf; rw [hLk, Option.some.injEq] at hb'; subst hb'
        exact nonBroadcastProp_cropBuffer hnb
      exact ⟨[(tid, false)], _, .single (.step_cropBuffer hAtOrig hLk hEv),
        concStateRel_setTask hRel tid (.running hU' hNb' hNc hCalls (.restoreEnv hK))⟩
    | _ => rw [hAtOpt] at *; cases ‹_›
  · simp only [stmtHasNoClosures, AllCallsInSpec] at hNc hCalls
    cases hStep with
    | @step_cropDim _ _ _ _ _ _ _ _ _ srcBuf iv _ hA hLk hEv =>
      rw [hAtOpt] at hA; cases hA
      rw [hDone, hSh] at hEv
      have hU' := unitDimsEnvOk_set hU sym (srcBuf.cropDim dim iv.min iv.max) _ (unitDimProp_cropDim_step hLk hU hNb hEv)
      have hNb' := nonBroadcastEnvOk_set hNb sym (srcBuf.cropDim dim iv.min iv.max) (nb src) fun hf => by
        obtain ⟨b', hb', hnb⟩ := hNb src hf; rw [hLk, Option.some.injEq] at hb'; subst hb'
        exact nonBroadcastProp_cropDim hnb
      exact ⟨[(tid, false)], _, .single (.step_cropDim hAtOrig hLk hEv),
        concStateRel_setTask hRel tid (.running hU' hNb' hNc hCalls (.restoreEnv hK))⟩
    | _ => rw [hAtOpt] at *; cases ‹_›
  · simp only [stmtHasNoClosures, AllCallsInSpec] at hNc hCalls
    cases hStep with
    | @step_sliceBuffer _ _ _ _ _ _ _ _ srcBuf vals _ hA hLk hEv =>
      rw [hAtOpt] at hA; cases hA
      rw [hDone, hSh] at hEv
      have hU' := unitDimsEnvOk_clear hU sym (.buf (srcBuf.sliceBuffer vals))
      have hNb' := nonBroadcastEnvOk_set hNb sym (srcBuf.sliceBuffer vals) (nb src) fun hf => by
        obtain ⟨b', hb', hnb⟩ := hNb src hf; rw [hLk, Option.some.injEq] at hb'; subst hb'
        exact nonBroadcastProp_sliceBuffer hnb
      exact ⟨[(tid, false)], _, .single (.step_sliceBuffer hAtOrig hLk hEv),
        concStateRel_setTask hRel tid (.running hU' hNb' hNc hCalls (.restoreEnv hK))⟩
    | _ => rw [hAtOpt] at *; cases ‹_›
  · simp only [stmtHasNoClosures, AllCallsInSpec] at hNc hCalls
    cases hStep with
    | @step_sliceDim _ _ _ _ _ _ _ _ _ srcBuf atVal _ hA hLk hEv =>
      rw [hAtOpt] at hA; cases hA
      rw [hDone, hSh] at hEv
      have hU' := unitDimsEnvOk_set hU sym (srcBuf.sliceDim dim atVal) ((uenv src).filter (· < dim)) fun d hd => by
        simp only [List.mem_filter, decide_eq_true_eq] at hd
        obtain ⟨b', hb', hu⟩ := hU src d hd.1; rw [hLk, Option.some.injEq] at hb'; subst hb'
        exact unitDimProp_sliceDim_lt hd.2 hu
      have hNb' := nonBroadcastEnvOk_set hNb sym (srcBuf.sliceDim dim atVal) (nb src) fun hf => by
        obtain ⟨b', hb', hnb⟩ := hNb src hf; rw [hLk, Option.some.injEq] at hb'; subst hb'
        exact nonBroadcastProp_sliceDim hnb
      exact ⟨[(tid, false)], _, .single (.step_sliceDim hAtOrig hLk hEv),
        concStateRel_setTask hRel tid (.running hU' hNb' hNc hCalls (.restoreEnv hK))⟩
    | _ => rw [hAtOpt] at *; cases ‹_›
  · simp only [stmtHasNoClosures, AllCallsInSpec] at hNc hCalls
    cases hStep with
    | @step_transpose _ _ _ _ _ _ _ _ srcBuf hA hLk =>
      rw [hAtOpt] at hA; cases hA
      exact ⟨[(tid, false)], _, .single (.step_transpose hAtOrig hLk),
        concStateRel_setTask_sameShared hRel tid
          (.running (unitDimsEnvOk_clear hU sym (.buf (srcBuf.transpose dims)))
            (nonBroadcastEnvOk_clear hNb sym (.buf (srcBuf.transpose dims))) hNc hCalls (.restoreEnv hK))⟩
    | _ => rw [hAtOpt] at *; cases ‹_›

private theorem rpdStep_sim_running {opEnv : OpEnv} {spec : PipelineSpec}
    (hShiftSpec : OpEnvShiftSpec opEnv spec)
    {tid : TaskId} {isPar : Bool} {csOpt csOpt' csOrig : ConcState}
    {s : Stmt} {env : Env} {uenv : UnitDimsEnv} {nb : NonBroadcastEnv} {kOpt kOrig : List KontFrame}
    (hRel : ConcStateRel (RpdTaskRel spec) csOpt csOrig)
    (hAtOrig : csOrig.tasks[tid.id]? = some (.running s env kOrig))
    (hU : UnitDimsEnvOk env uenv) (hNb : NonBroadcastEnvOk env nb)
    (hNc : stmtHasNoClosures s = true) (hCalls : AllCallsInSpec spec s)
    (hK : RpdKontRel spec kOpt kOrig)
    (hAtOpt : csOpt.tasks[tid.id]? = some (.running (removePureDimsAux uenv nb s) env kOpt))
    (hStep : NoFailStep opEnv tid isPar csOpt csOpt') :
    ∃ stps cOrig', NoFailTrace opEnv stps csOrig cOrig' ∧ ConcStateRel (RpdTaskRel spec) csOpt' cOrig' := by
  have hDone := concStateRel_isTaskDone (rpdTaskRel_donePres spec) hRel
  have hSh := hRel.shared_eq
  cases s with
  | allocate sym st es dims body =>
    exact rpdStep_sim_running_view hRel hAtOrig hU hNb hNc hCalls hK hAtOpt hStep (Or.inl ⟨_, _, _, _, _, rfl⟩)
  | makeBuffer sym b? es? dims body =>
    exact rpdStep_sim_running_view hRel hAtOrig hU hNb hNc hCalls hK hAtOpt hStep (Or.inr (Or.inl ⟨_, _, _, _, _, rfl⟩))
  | cloneBuffer sym src body =>
    exact rpdStep_sim_running_view hRel hAtOrig hU hNb hNc hCalls hK hAtOpt hStep (Or.inr (Or.inr (Or.inl ⟨_, _, _, rfl⟩)))
  | cropBuffer sym src bounds body =>
    exact rpdStep_sim_running_view hRel hAtOrig hU hNb hNc hCalls hK hAtOpt hStep (Or.inr (Or.inr (Or.inr (Or.inl ⟨_, _, _, _, rfl⟩))))
  | cropDim sym src dim bounds body =>
    exact rpdStep_sim_running_view hRel hAtOrig hU hNb hNc hCalls hK hAtOpt hStep (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨_, _, _, _, _, rfl⟩)))))
  | sliceBuffer sym src atC body =>
    exact rpdStep_sim_running_view hRel hAtOrig hU hNb hNc hCalls hK hAtOpt hStep (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨_, _, _, _, rfl⟩))))))
  | sliceDim sym src dim atC body =>
    exact rpdStep_sim_running_view hRel hAtOrig hU hNb hNc hCalls hK hAtOpt hStep (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨_, _, _, _, _, rfl⟩)))))))
  | transpose sym src dims body =>
    exact rpdStep_sim_running_view hRel hAtOrig hU hNb hNc hCalls hK hAtOpt hStep (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr ⟨_, _, _, _, rfl⟩)))))))
  | nop =>
    cases hStep with
    | step_nop hA =>
      rw [hAtOpt] at hA; cases hA
      exact ⟨[(tid, false)], _, .single (.step_nop hAtOrig), concStateRel_setTask_sameShared hRel tid (.returnOk hK)⟩
    | _ => rw [hAtOpt] at *; cases ‹_›
  | block ss =>
    cases hStep with
    | step_block hA =>
      rw [hAtOpt] at hA; cases hA
      exact ⟨[(tid, false)], _, .single (.step_block hAtOrig),
        concStateRel_setTask_sameShared hRel tid (.returnOk (.seq hU hNb hNc hCalls hK))⟩
    | _ => rw [hAtOpt] at *; cases ‹_›
  | callStmt opId inSyms outSyms sc attrs =>
    simp only [removePureDimsAux, wrapCallSlices_eq_wrapFlatSlices] at hAtOpt
    cases hMr : attrs.minRank with
    | none =>
      simp only [callPureSlices, hMr, flattenSlices, wrapFlatSlices] at hAtOpt
      cases hStep with
      | step_call_ok hA hIn hOut hSc hOp hCb =>
        rw [hAtOpt] at hA; cases hA
        rw [hDone, hSh] at hSc
        exact ⟨[(tid, false)], _, .single (.step_call_ok hAtOrig hIn hOut hSc hOp hCb),
          concStateRel_setTask hRel tid (.returnOk hK)⟩
      | _ => rw [hAtOpt] at *; cases ‹_›
    | some mr =>
      exact rpdStep_sim_call_wrap hShiftSpec hRel hAtOrig hMr hCalls (flatSliceInv_init hU hMr) hK hAtOpt hStep
  | copyStmt cid src srcX dst dstX pad? =>
    cases hStep with
    | step_copy hA hS hD hP hEx =>
      rw [hAtOpt] at hA; cases hA
      rw [hDone, hSh] at hEx
      exact ⟨[(tid, false)], _, .single (.step_copy hAtOrig hS hD hP hEx),
        concStateRel_setTask hRel tid (.returnOk hK)⟩
    | _ => rw [hAtOpt] at *; cases ‹_›
  | letStmt lets body isCl isCo maxS =>
    cases isCl with
    | true => simp [stmtHasNoClosures] at hNc
    | false =>
      simp only [removePureDimsAux, Bool.false_eq_true, ↓reduceIte] at hAtOpt
      simp only [stmtHasNoClosures, AllCallsInSpec] at hNc hCalls
      cases hStep with
      | step_let hA hEv =>
        rw [hAtOpt] at hA; cases hA
        rw [hDone, hSh] at hEv
        have hU' := unitDimsEnvOk_clearList_evalLets hU hEv
        have hNb' := nonBroadcastEnvOk_clearList_evalLets hNb hEv
        exact ⟨[(tid, false)], _, .single (.step_let hAtOrig hEv),
          concStateRel_setTask hRel tid (.running hU' hNb' hNc hCalls (.restoreEnv hK))⟩
      | _ => rw [hAtOpt] at *; cases ‹_›
  | loop sym mw bounds step? body =>
    simp only [stmtHasNoClosures, AllCallsInSpec] at hNc hCalls
    cases hStep with
    | step_loop_serial hA h1 h2 h3 hIt =>
      rw [hAtOpt] at hA; cases hA
      rw [hDone, hSh] at h1; rw [hDone] at h2 h3
      exact ⟨[(tid, false)], _, .single (.step_loop_serial hAtOrig h1 h2 h3 hIt),
        concStateRel_setTask hRel tid (.returnOk (.loopNext hU hNb hNc hCalls hK))⟩
    | step_loop_parallel hA h1 h2 h3 hIt hMw hLen =>
      rw [hAtOpt] at hA; cases hA
      rw [hDone, hSh] at h1; rw [hDone] at h2 h3
      have hNcOpt : stmtHasNoClosures (removePureDimsAux (uenv.clear sym) (nb.clear sym) body) = true :=
        ((removePureDimsAux_props_all spec).1 body _ _).1 hNc
      exact ⟨[(tid, true)], _, .single (.step_loop_parallel hAtOrig h1 h2 h3 hIt hMw hLen),
        concStateRel_spawnParallelLoop hRel hNcOpt hNc
          (fun _ => .returnOk (.joinLoop hK))
          (fun i => .running (unitDimsEnvOk_clear hU sym (.int i)) (nonBroadcastEnvOk_clear hNb sym (.int i)) hNc hCalls .nil)⟩
    | _ => rw [hAtOpt] at *; cases ‹_›
  | async _ _ _ =>
    cases hStep <;> (rw [hAtOpt] at *; cases ‹_›)
  | check cond =>
    cases hStep with
    | step_check_pass hA hEv hNz =>
      rw [hAtOpt] at hA; cases hA
      rw [hDone, hSh] at hEv
      exact ⟨[(tid, false)], _, .single (.step_check_pass hAtOrig hEv hNz),
        concStateRel_setTask hRel tid (.returnOk hK)⟩
    | _ => rw [hAtOpt] at *; cases ‹_›

private theorem rpdStep_sim {opEnv : OpEnv} {spec : PipelineSpec}
    (hShiftSpec : OpEnvShiftSpec opEnv spec)
    {tid : TaskId} {isPar : Bool} {csOpt csOpt' csOrig : ConcState}
    (hRel : ConcStateRel (RpdTaskRel spec) csOpt csOrig)
    (hStep : NoFailStep opEnv tid isPar csOpt csOpt') :
    ∃ stps cOrig', NoFailTrace opEnv stps csOrig cOrig' ∧ ConcStateRel (RpdTaskRel spec) csOpt' cOrig' := by
  have ⟨tsOpt, hAtOpt⟩ : ∃ tsOpt, csOpt.tasks[tid.id]? = some tsOpt := by
    cases hStep <;> exact ⟨_, ‹_›⟩
  obtain ⟨tsOrig, hAtOrig, hTRel⟩ := concStateRel_get_orig hRel hAtOpt
  cases hTRel with
  | running hU hNb hNc hC hK =>
    exact rpdStep_sim_running hShiftSpec hRel hAtOrig hU hNb hNc hC hK hAtOpt hStep
  | running_call_wrap hMr hC hInv hK =>
    exact rpdStep_sim_call_wrap hShiftSpec hRel hAtOrig hMr hC hInv hK hAtOpt hStep
  | returnOk hK =>
    exact rpdStep_sim_returnOk hRel hAtOrig hK hAtOpt hStep
  | done =>
    cases hStep <;> (rw [hAtOpt] at *; cases ‹_›)

/-! ### Section 4: Top-Level `removePureDims_noFail_sound` -/

/-- Concurrent soundness of `removePureDims`: any succeeding `NoFailTrace` of `removePureDims nbVars s`
    simulates a succeeding `NoFailTrace` of `s` with the exact same final `shared` state. -/
theorem removePureDims_noFail_sound {opEnv : OpEnv} {spec : PipelineSpec}
    (hShiftSpec : OpEnvShiftSpec opEnv spec)
    {nbVars : List Var} {s : Stmt} {env : Env} {sh : RuntimeState}
    {steps : List (TaskId × Bool)} {csF : ConcState}
    (hNbOk : NonBroadcastEnvOk env (NonBroadcastEnv.ofVars nbVars))
    (hNC : stmtHasNoClosures s = true)
    (hCalls : AllCallsInSpec spec s)
    (hTr : NoFailTrace opEnv steps { shared := sh, tasks := [.running (removePureDims nbVars s) env []] } csF)
    (hDone : csF.tasks[0]? = some (.done 0)) :
    ∃ steps' csF',
      NoFailTrace opEnv steps' { shared := sh, tasks := [.running s env []] } csF' ∧
      csF'.tasks[0]? = some (.done 0) ∧
      ((∀ t ∈ csF.tasks, t = .done 0) → ∀ t ∈ csF'.tasks, t = .done 0) ∧
      csF'.shared = csF.shared := by
  have hInit : ConcStateRel (RpdTaskRel spec)
      { shared := sh, tasks := [.running (removePureDims nbVars s) env []] }
      { shared := sh, tasks := [.running s env []] } := by
    refine ⟨rfl, rfl, ?_⟩
    intro i a b ha hb
    cases i with
    | zero =>
      simp only [List.getElem?_cons_zero, Option.some.injEq] at ha hb
      subst ha; subst hb
      exact .running (unitDimsEnvOk_empty env) hNbOk hNC hCalls .nil
    | succ _ => simp at ha
  exact concStateRel_noFailTrace_lift (fun _ => rpdTaskRel_done_zero) (rpdStep_sim hShiftSpec) hInit hTr hDone

end RpdConcSim

end Slinky.Builder
