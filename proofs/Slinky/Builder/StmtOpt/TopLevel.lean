/-
Top-level composition of Layer 6 statement optimization proofs (`optimizeStmt`):
- `optimizeStmt_syncFreeWellFormed` & `optimizeStmt_freeVarsBound`
- `optimizeStmt_noFail_sound` (concurrent `NoFailTrace` soundness peeling all 7 passes)
- `optimizeStmt_complete` (sequential completeness chaining all 7 passes)
- `evalPipeline_to_concEvalPipeline_of_syncFree` (sequential-to-concurrent embedding for
  sync-free, closure-free pipelines, enabling `buildPipeline_sound` directly from
  `buildPipeline_concSound`).
-/

module

public import Slinky.Builder.StmtOpt.Pipeline
public import Slinky.Builder.Simplify.StmtConc
public import Slinky.Builder.StmtOpt.DeshadowConc
public import Slinky.Builder.StmtOpt.LiftConstantsConc
public import Slinky.Builder.StmtOpt.FuseSiblingsConc
public import Slinky.Builder.StmtOpt.RemovePureDimsConc
public import Slinky.Builder.StmtOpt.RemovePureDimsComplete
public import Slinky.Builder.StmtOpt.EarlyFreeProof
public import Slinky.Builder.StmtOpt.EarlyFreeConc

@[expose] public section

namespace Slinky.Builder

/-! ### Section 1: Structural & Precondition Adapters for `optimizeStmt` -/

theorem opEnvShiftSpec_of_refines {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv}
    (hRef : rtEnv.Refines opEnv spec) : OpEnvShiftSpec opEnv spec := by
  intro f hf opId sc attrs hKind mr hMr
  obtain ⟨opSpec, _, hOp, _, _, _, _, hShift⟩ := hRef.ops_refine f hf opId sc attrs hKind
  exact ⟨opSpec, hOp, hShift mr hMr⟩

theorem envAllocLt_of_envInitOk {h : Heap} {env : Env} (hInit : EnvInitOk h env) :
    EnvAllocLt h.allocs.length env := by
  intro v rv hv
  have hLv := (hInit v rv hv).1
  cases rv with
  | int _ | task _ => trivial
  | buf b =>
    intro id hBk
    have hL := hLv id (by simpa [ValHasAllocId] using hBk)
    unfold Heap.isLive at hL
    cases hg : h.get? id with
    | none => simp [hg] at hL
    | some _ => exact (List.getElem?_eq_some_iff.mp hg).1
  | ptr op =>
    cases op with
    | none => trivial
    | some p =>
      intro id hBk
      have hL := hLv id (by simpa [ValHasAllocId] using hBk)
      unfold Heap.isLive at hL
      cases hg : h.get? id with
      | none => simp [hg] at hL
      | some _ => exact (List.getElem?_eq_some_iff.mp hg).1

private theorem optimizeStmt_preEarlyFree_syncWF {extSyms outSyms : List Var} {s : Stmt}
    (hWf : stmtSyncWellFormed s = true) :
    stmtSyncWellFormed (simplifyStmt {} (fuseSiblings (removePureDims outSyms
      (simplifyStmt {} (liftConstants (deshadow s extSyms)))))) = true :=
  simplifyStmt_syncWellFormed {} <|
  fuseSiblings_syncWellFormed <|
  removePureDims_syncWellFormed <|
  simplifyStmt_syncWellFormed {} <|
  liftConstants_syncWellFormed <|
  deshadow_syncWellFormed hWf

theorem optimizeStmt_syncFreeWellFormed {extSyms outSyms : List Var} {s : Stmt}
    (hWf : stmtSyncWellFormed s = true) :
    stmtSyncFreeWellFormed (optimizeStmt extSyms outSyms s) = true :=
  insertEarlyFree_syncFreeWellFormed (optimizeStmt_preEarlyFree_syncWF hWf)

theorem optimizeStmt_freeVarsBound {extSyms outSyms : List Var} {s : Stmt}
    (hWf : stmtSyncWellFormed s = true) :
    stmtFreeVarsBound [] (optimizeStmt extSyms outSyms s) = true :=
  insertEarlyFree_freeVarsBound (optimizeStmt_preEarlyFree_syncWF hWf)

/-! ### Section 2: Concurrent `NoFailTrace` Soundness & Sequential Completeness of `optimizeStmt` -/

/-- Concurrent `NoFailTrace` soundness of the full 7-pass `optimizeStmt` pipeline:
    any terminating `NoFailTrace` of `optimizeStmt extSyms outSyms s` simulates back to a
    `NoFailTrace` of `s` preserving all initial heap allocations `< sh.heap.allocs.length`. -/
theorem optimizeStmt_noFail_sound {opEnv : OpEnv} {spec : PipelineSpec}
    (hShiftSpec : OpEnvShiftSpec opEnv spec)
    {extSyms outSyms : List Var} {s : Stmt} {env : Env} {sh : RuntimeState}
    {steps : List (TaskId × Bool)} {csF : ConcState}
    (hWf : stmtSyncWellFormed s = true) (hNC : stmtHasNoClosures s = true)
    (hCalls : AllCallsInSpec spec s)
    (hELt : EnvAllocLt sh.heap.allocs.length env)
    (hNbOk : NonBroadcastEnvOk env (NonBroadcastEnv.ofVars outSyms))
    (hTr : NoFailTrace opEnv steps { shared := sh, tasks := [.running (optimizeStmt extSyms outSyms s) env []] } csF)
    (hDone : csF.tasks[0]? = some (.done 0)) :
    ∃ steps' csF',
      NoFailTrace opEnv steps' { shared := sh, tasks := [.running s env []] } csF' ∧
      csF'.tasks[0]? = some (.done 0) ∧
      ((∀ t ∈ csF.tasks, t = .done 0) → ∀ t ∈ csF'.tasks, t = .done 0) ∧
      ∀ id : AllocId, id.id < sh.heap.allocs.length →
        csF'.shared.heap.get? id = csF.shared.heap.get? id := by
  unfold optimizeStmt at hTr; dsimp only at hTr
  set s1 := deshadow s extSyms
  set s2 := liftConstants s1
  set s3 := simplifyStmt {} s2
  set s4 := removePureDims outSyms s3
  set s5 := fuseSiblings s4
  set s6 := simplifyStmt {} s5
  have hNC1 : stmtHasNoClosures s1 = true := deshadow_hasNoClosures hNC
  have hNC2 : stmtHasNoClosures s2 = true := liftConstants_hasNoClosures hNC1
  have hNC3 : stmtHasNoClosures s3 = true := simplifyStmt_hasNoClosures {} hNC2
  have hNC4 : stmtHasNoClosures s4 = true := removePureDims_hasNoClosures hNC3
  have hNC5 : stmtHasNoClosures s5 = true := fuseSiblings_hasNoClosures hNC4
  have hNC6 : stmtHasNoClosures s6 = true := simplifyStmt_hasNoClosures {} hNC5
  have hWf6 : stmtSyncWellFormed s6 = true := optimizeStmt_preEarlyFree_syncWF hWf
  have hCalls3 : AllCallsInSpec spec s3 :=
    simplifyStmt_allCallsInSpec {} (liftConstants_allCallsInSpec.mpr ((deshadow_allCallsInSpec spec).mpr hCalls))
  have hUniq1 : StmtBindersUnique extSyms s1 := deshadow_bindersUnique hNC
  obtain ⟨st6, c6, hTr6, hD6, hAll6, hHeap6⟩ :=
    insertEarlyFree_noFail_sound hWf6 hNC6 hELt hTr hDone
  obtain ⟨st5, c5, hTr5, hD5, hAll5, hSh5⟩ :=
    simplifyStmt_noFail_sound (intBufEnvOk_empty env) hNC5 hTr6 hD6
  obtain ⟨st4, c4, hTr4, hD4, hAll4, hSh4⟩ :=
    fuseSiblings_noFail_sound hNC4 hTr5 hD5
  obtain ⟨st3, c3, hTr3, hD3, hAll3, hSh3⟩ :=
    removePureDims_noFail_sound hShiftSpec hNbOk hNC3 hCalls3 hTr4 hD4
  obtain ⟨st2, c2, hTr2, hD2, hAll2, hSh2⟩ :=
    simplifyStmt_noFail_sound (intBufEnvOk_empty env) hNC2 hTr3 hD3
  obtain ⟨st1, c1, hTr1, hD1, hAll1, hSh1⟩ :=
    liftConstants_noFail_sound hNC1 hUniq1 hTr2 hD2
  obtain ⟨st0, c0, hTr0, hD0, hAll0, hSh0⟩ :=
    deshadow_noFail_sound hNC hTr1 hD1
  refine ⟨st0, c0, hTr0, hD0,
    fun h => hAll0 (hAll1 (hAll2 (hAll3 (hAll4 (hAll5 (hAll6 h)))))),
    fun id hlt => ?_⟩
  rw [hSh0, hSh1, hSh2, hSh3, hSh4, hSh5]
  exact hHeap6 id hlt

/-- Sequential completeness of the full 7-pass `optimizeStmt` pipeline: given universal-`sems`
    termination of `s` under `rtEnvValid opEnv spec rtEnv`, `optimizeStmt extSyms outSyms s`
    terminates under `rtEnv`. -/
theorem optimizeStmt_complete {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv}
    (hRef : rtEnv.Refines opEnv spec)
    {extSyms outSyms : List Var} {s : Stmt} {env : Env} {st₀ : RuntimeState}
    (hWf : stmtSyncWellFormed s = true) (hNC : stmtHasNoClosures s = true)
    (hCalls : AllCallsInSpec spec s)
    (hELt : EnvAllocLt st₀.heap.allocs.length env)
    (hNbOk : NonBroadcastEnvOk env (NonBroadcastEnv.ofVars outSyms))
    (hAll : ∀ sems₀, ∃ st₁, EvalStmt (rtEnvValid opEnv spec rtEnv) env { st₀ with sems := sems₀ } s (.ok st₁)) :
    ∃ st₂, EvalStmt rtEnv env st₀ (optimizeStmt extSyms outSyms s) (.ok st₂) := by
  unfold optimizeStmt; dsimp only
  set s1 := deshadow s extSyms
  set s2 := liftConstants s1
  set s3 := simplifyStmt {} s2
  set s4 := removePureDims outSyms s3
  set s5 := fuseSiblings s4
  set s6 := simplifyStmt {} s5
  have hNC1 : stmtHasNoClosures s1 = true := deshadow_hasNoClosures hNC
  have hNC2 : stmtHasNoClosures s2 = true := liftConstants_hasNoClosures hNC1
  have hNC3 : stmtHasNoClosures s3 = true := simplifyStmt_hasNoClosures {} hNC2
  have hNC4 : stmtHasNoClosures s4 = true := removePureDims_hasNoClosures hNC3
  have hNC5 : stmtHasNoClosures s5 = true := fuseSiblings_hasNoClosures hNC4
  have hNC6 : stmtHasNoClosures s6 = true := simplifyStmt_hasNoClosures {} hNC5
  have hWf3 : stmtSyncWellFormed s3 = true :=
    simplifyStmt_syncWellFormed {} (liftConstants_syncWellFormed (deshadow_syncWellFormed hWf))
  have hWf6 : stmtSyncWellFormed s6 = true := optimizeStmt_preEarlyFree_syncWF hWf
  have hCalls3 : AllCallsInSpec spec s3 :=
    simplifyStmt_allCallsInSpec {} (liftConstants_allCallsInSpec.mpr ((deshadow_allCallsInSpec spec).mpr hCalls))
  have hUniq1 : StmtBindersUnique extSyms s1 := deshadow_bindersUnique hNC
  have hAll3 : ∀ sems₀, ∃ st₁, EvalStmt (rtEnvValid opEnv spec rtEnv) env { st₀ with sems := sems₀ } s3 (.ok st₁) := by
    intro sems₀
    obtain ⟨st₁, hEv⟩ := hAll sems₀
    have h1 := (deshadow_evalStmt_iff (extSyms := extSyms) hNC).mpr hEv
    have h2 := (liftConstants_evalStmt_iff hNC1 hUniq1).mpr h1
    exact ⟨st₁, (simplifyStmt_evalStmt_iff (intBufEnvOk_empty env)).mpr h2⟩
  have hAll6 : ∀ sems₀, ∃ st₁, EvalStmt (rtEnvValid opEnv spec rtEnv) env { st₀ with sems := sems₀ } s6 (.ok st₁) := by
    intro sems₀
    obtain ⟨st₄, hEv4⟩ :=
      removePureDims_complete hRef (st₀ := { st₀ with sems := sems₀ }) hWf3 hNC3 hCalls3 hELt hNbOk
        (fun sems' => hAll3 sems')
    have h5 := (fuseSiblings_evalStmt_iff hNC4).mpr hEv4
    exact ⟨st₄, (simplifyStmt_evalStmt_iff (intBufEnvOk_empty env)).mpr h5⟩
  exact insertEarlyFree_complete hRef hWf6 hNC6 hELt hAll6

/-! ### Section 3: Sequential-to-Concurrent Embedding for Sync-Free Pipelines -/

private theorem pure_td_eq {α : Type} {f : (TaskId → Bool) → RuntimeState → Except EvalError (α × RuntimeState)}
    {td₁ : TaskId → Bool} {st st₁ : RuntimeState} {x : α}
    (hPure : ∀ tA tB sA sB, f tA sA = (f tB sB).map (fun (v, _) => (v, sA)))
    (h : f td₁ st = .ok (x, st₁)) :
    st = st₁ ∧ ∀ td₂, f td₂ st = .ok (x, st) := by
  have hSelf := hPure td₁ td₁ st st; rw [h] at hSelf
  simp only [Except.map, Except.ok.injEq, Prod.mk.injEq] at hSelf
  refine ⟨hSelf.2.symm, fun td₂ => ?_⟩
  have hOther := hPure td₂ td₁ st st; rw [h] at hOther; exact hOther

private theorem evalExpr_pure_td_eq {fnEnv : PureExprEnv} {td₁ td₂ : TaskId → Bool}
    {env : Env} {st : RuntimeState} {e : Expr} (hP : isPureExpr e = true) :
    evalExpr fnEnv td₁ env st e = evalExpr fnEnv td₂ env st e := by
  have h1 := evalExpr_of_isPure fnEnv td₁ td₂ env st st e hP
  have h2 := evalExpr_of_isPure fnEnv td₂ td₂ env st st e hP
  cases hEq : evalExpr fnEnv td₂ env st e with
  | error _ => rw [hEq] at h1; exact h1
  | ok p =>
    rcases p with ⟨v, s'⟩
    rw [hEq] at h1 h2; simp only [Except.map, Except.ok.injEq, Prod.mk.injEq] at h1 h2
    rw [h1, h2.2]

private theorem evalSemPairs_td_eq {fnEnv : PureExprEnv} {td₁ td₂ : TaskId → Bool}
    {env : Env} {st : RuntimeState} {fn : Intrinsic} :
    ∀ (args : List (Option Expr)), isPureExprOptList args = true →
      evalSemPairs fnEnv td₁ env st fn args = evalSemPairs fnEnv td₂ env st fn args := by
  intro args hP
  suffices ∀ m (xs : List (Option Expr)), xs.length ≤ m → isPureExprOptList xs = true →
      evalSemPairs fnEnv td₁ env st fn xs = evalSemPairs fnEnv td₂ env st fn xs from
    this args.length args le_rfl hP
  intro m; induction m with
  | zero => intro xs hl _; cases xs with | nil => simp [evalSemPairs] | cons _ _ => simp at hl
  | succ m ih =>
    intro xs hl hPx
    cases xs with
    | nil => simp [evalSemPairs]
    | cons a rest =>
      cases a with | none => simp [evalSemPairs] | some semE =>
      cases rest with | nil => simp [evalSemPairs] | cons cnt? tail =>
      simp only [isPureExprOptList, Bool.and_eq_true] at hPx
      simp only [evalSemPairs, bind, Except.bind, evalExpr_pure_td_eq (td₁ := td₁) (td₂ := td₂) hPx.1]
      cases hS : evalExpr fnEnv td₂ env st semE with
      | error _ => rfl
      | ok p =>
        rcases p with ⟨sv, s1⟩
        obtain ⟨rfl, _⟩ := pure_td_eq (fun tA tB sA sB => evalExpr_of_isPure fnEnv tA tB env sA sB semE hPx.1) hS
        cases sv with
        | ptr op =>
          cases op with
          | none => rfl
          | some _ =>
            cases cnt? with
            | none =>
              simp only [isPureExprOptList] at hPx
              dsimp only; rw [ih tail (by simp at hl; omega) hPx.2]
            | some ce =>
              simp only [isPureExprOptList, Bool.and_eq_true] at hPx
              dsimp only; rw [evalExpr_pure_td_eq (td₁ := td₁) (td₂ := td₂) hPx.2.1]
              cases hC : evalExpr fnEnv td₂ env st ce with
              | error _ => rfl
              | ok pc =>
                rcases pc with ⟨cv, s2⟩
                obtain ⟨rfl, _⟩ := pure_td_eq (fun tA tB sA sB => evalExpr_of_isPure fnEnv tA tB env sA sB ce hPx.2.1) hC
                cases cv with
                | int _ => dsimp only; rw [ih tail (by simp at hl; omega) hPx.2.2]
                | buf _ | ptr _ | task _ => rfl
        | int _ | buf _ | task _ => rfl

private theorem evalExpr_syncFree_td_eq {fnEnv : PureExprEnv} {td₁ td₂ : TaskId → Bool}
    {env : Env} {st : RuntimeState} {e : Expr} (hWf : isSyncOrFreeCheckExpr e = true) :
    evalExpr fnEnv td₁ env st e = evalExpr fnEnv td₂ env st e := by
  simp only [isSyncOrFreeCheckExpr, isSyncCheckExpr, Bool.or_eq_true] at hWf
  rcases hWf with (hP | hSem) | hFree
  · exact evalExpr_pure_td_eq hP
  · cases e with
    | intrinsic fn args =>
      simp only [Bool.and_eq_true] at hSem
      cases fn with
      | semaphoreInit =>
        cases args with | nil => simp [evalExpr] | cons a r1 =>
        cases a with | none => simp [evalExpr] | some semE =>
        cases r1 with | nil => simp [evalExpr] | cons cnt? r2 =>
        cases r2 with | cons _ _ => simp [evalExpr] | nil =>
        simp only [isPureExprOptList, Bool.and_eq_true] at hSem
        simp only [evalExpr, bind, Except.bind, evalExpr_pure_td_eq (td₁ := td₁) (td₂ := td₂) hSem.2.1]
        cases hS : evalExpr fnEnv td₂ env st semE with
        | error _ => rfl
        | ok p =>
          rcases p with ⟨sv, s1⟩
          obtain ⟨rfl, _⟩ := pure_td_eq (fun tA tB sA sB => evalExpr_of_isPure fnEnv tA tB env sA sB semE hSem.2.1) hS
          cases sv with
          | ptr op =>
            cases op with
            | none => rfl
            | some _ =>
              cases cnt? with
              | none => rfl
              | some ce =>
                simp only [isPureExprOptList, Bool.and_eq_true] at hSem
                dsimp only; rw [evalExpr_pure_td_eq (td₁ := td₁) (td₂ := td₂) hSem.2.2.1]
          | int _ | buf _ | task _ => rfl
      | semaphoreSignal =>
        simp only [evalExpr, bind, Except.bind, evalSemPairs_td_eq (td₁ := td₁) (td₂ := td₂) args hSem.2]
      | semaphoreWait =>
        simp only [evalExpr, bind, Except.bind, evalSemPairs_td_eq (td₁ := td₁) (td₂ := td₂) args hSem.2]
      | _ => simp [isSemIntrinsic] at hSem
    | _ => simp at hSem
  · cases e with
    | intrinsic fn args =>
      cases fn <;> try simp at hFree
      cases args with | nil => simp at hFree | cons a r1 =>
      cases a with | none => simp at hFree | some e0 =>
      cases e0 <;> try simp at hFree
      cases r1 with | cons _ _ => simp at hFree | nil => simp [evalExpr]
    | _ => simp at hFree

private theorem execCopyStmt_td_eq {fnEnv : PureExprEnv} {td₁ td₂ : TaskId → Bool}
    {env : Env} {st : RuntimeState} {srcBuf dstBuf : BufferVal} {padBuf? : Option BufferVal}
    {srcX : List Expr} {dstX : List Var} (hP : isPureExprList srcX = true) :
    execCopyStmt fnEnv td₁ env st srcBuf srcX dstBuf dstX padBuf? =
      execCopyStmt fnEnv td₂ env st srcBuf srcX dstBuf dstX padBuf? := by
  unfold execCopyStmt; split; · rfl
  refine congrArg (fun f => List.foldlM f st (Box.allCoords dstBuf.domain)) ?_
  funext curSt c; dsimp only [bind, Except.bind]
  have h1 := evalIntExprList_of_isPure fnEnv td₁ td₂ (bindOutputCoords env dstX c) curSt curSt srcX hP
  have h2 := evalIntExprList_of_isPure fnEnv td₂ td₂ (bindOutputCoords env dstX c) curSt curSt srcX hP
  cases hEq : evalIntExprList fnEnv td₂ (bindOutputCoords env dstX c) curSt srcX with
  | error _ => rw [hEq] at h1; rw [h1]; rfl
  | ok p =>
    rcases p with ⟨cSrc, s'⟩
    rw [hEq] at h1 h2; simp only [Except.map, Except.ok.injEq, Prod.mk.injEq] at h1 h2
    rw [h1, h2.2]

private theorem setTask_mid (pre suf : List TaskStatus) (t t' : TaskStatus) (sh : RuntimeState) :
    ({ tasks := pre ++ t :: suf, shared := sh } : ConcState).setTask ⟨pre.length⟩ t' =
      { tasks := pre ++ t' :: suf, shared := sh } := by
  simp [ConcState.setTask, List.set_append_right]

private theorem getElem?_mid (pre suf : List TaskStatus) (t : TaskStatus) :
    (pre ++ t :: suf)[pre.length]? = some t := by
  simp

private abbrev ConcStepsDone (rtEnv : RuntimeOpEnv) (pre suf : List TaskStatus)
    (t : TaskStatus) (k : List KontFrame) (st st₁ : RuntimeState) : Prop :=
  ∃ extra : List TaskStatus, (∀ u ∈ extra, u = .done 0) ∧
    ConcSteps rtEnv ⟨pre ++ t :: suf, st⟩ ⟨pre ++ .returnOk k :: suf ++ extra, st₁⟩

private theorem concStepsDone_single {rtEnv : RuntimeOpEnv} {pre suf : List TaskStatus}
    {t : TaskStatus} {k : List KontFrame} {st st₁ : RuntimeState}
    (h : ConcStep rtEnv ⟨pre ++ t :: suf, st⟩
      { ({ tasks := pre ++ t :: suf, shared := st } : ConcState).setTask ⟨pre.length⟩ (.returnOk k) with shared := st₁ }) :
    ConcStepsDone rtEnv pre suf t k st st₁ := by
  rw [setTask_mid] at h; exact ⟨[], (fun _ hu => by cases hu), by simpa using Relation.ReflTransGen.single h⟩

private theorem concStepsDone_restoreEnv {rtEnv : RuntimeOpEnv} {pre suf : List TaskStatus}
    {s body : Stmt} {env env' : Env} {k : List KontFrame} {st st₁ : RuntimeState}
    (h1 : ConcStep rtEnv ⟨pre ++ .running s env k :: suf, st⟩
      (({ tasks := pre ++ .running s env k :: suf, shared := st } : ConcState).setTask ⟨pre.length⟩
        (.running body env' (.restoreEnv env :: k))))
    (h2 : ConcStepsDone rtEnv pre suf (.running body env' (.restoreEnv env :: k)) (.restoreEnv env :: k) st st₁) :
    ConcStepsDone rtEnv pre suf (.running s env k) k st st₁ := by
  rw [setTask_mid] at h1
  obtain ⟨extra, hEx, hBody⟩ := h2
  have h3 : ConcStep rtEnv ⟨pre ++ .returnOk (.restoreEnv env :: k) :: (suf ++ extra), st₁⟩ _ :=
    .ret_restoreEnv (tid := ⟨pre.length⟩) (getElem?_mid pre (suf ++ extra) _)
  rw [setTask_mid] at h3
  exact ⟨extra, hEx, ((Relation.ReflTransGen.single h1).trans hBody).trans
    (by simpa [List.cons_append] using Relation.ReflTransGen.single h3)⟩

section EvalToConcCases
variable {rtEnv : RuntimeOpEnv} {env : Env} {st st₁ : RuntimeState}
  (pre suf : List TaskStatus) (k : List KontFrame)

private theorem evalLoop_to_concSteps_par {sym : Var} {mw : Expr} {bounds : IntervalExpr}
    {stepE? : Option Expr} {body : Stmt} {mwV stepV : Int} {iv : Interval} {iters : List Int}
    (hNC : stmtHasNoClosures body = true)
    (hMw : evalIntExpr rtEnv.exprFns ({ tasks := pre ++ .running (.loop sym mw bounds stepE? body) env k :: suf, shared := st } : ConcState).isTaskDone env st mw = .ok (mwV, st))
    (hBnd : evalIntervalExpr rtEnv.exprFns ({ tasks := pre ++ .running (.loop sym mw bounds stepE? body) env k :: suf, shared := st } : ConcState).isTaskDone env st bounds = .ok (iv, st))
    (hStp : evalOptIntExpr rtEnv.exprFns ({ tasks := pre ++ .running (.loop sym mw bounds stepE? body) env k :: suf, shared := st } : ConcState).isTaskDone env st stepE? 1 = .ok (stepV, st))
    (hIt : loopIters iv stepV = some iters) (hMwGt : mwV > 1) (hItGt : iters.length > 1)
    (hBodySim : ∀ {i : Int} {s0 s1 : RuntimeState}, EvalStmt rtEnv (env.set sym (.int i)) s0 body (.ok s1) →
      ∀ (preW sufW : List TaskStatus), ConcStepsDone rtEnv preW sufW (.running body (env.set sym (.int i)) []) [] s0 s1)
    (hL : EvalLoopIters rtEnv env st sym body iters (.ok st₁)) :
    ConcStepsDone rtEnv pre suf (.running (.loop sym mw bounds stepE? body) env k) k st st₁ := by
  have h1 : ConcStep rtEnv ⟨pre ++ .running (.loop sym mw bounds stepE? body) env k :: suf, st⟩ _ :=
    .step_loop_parallel (tid := ⟨pre.length⟩) (getElem?_mid pre suf _) hMw hBnd hStp hIt hMwGt hItGt
  simp only [spawnParallelLoop, concStateRel_initWorkerTask_of_noClosures hNC, ConcState.spawnTasks] at h1
  set chs := (List.range iters.length).map fun m => (⟨(pre ++ .running (.loop sym mw bounds stepE? body) env k :: suf).length + m⟩ : TaskId)
  set workers := iters.map fun iv => TaskStatus.running body (env.set sym (.int iv)) []
  have hSetW : ({ tasks := (pre ++ .running (.loop sym mw bounds stepE? body) env k :: suf) ++ workers, shared := st } : ConcState).setTask
      ⟨pre.length⟩ (.returnOk (.joinLoop chs env :: k)) =
      { tasks := pre ++ .returnOk (.joinLoop chs env :: k) :: (suf ++ workers), shared := st } := by
    have hEq : (pre ++ .running (.loop sym mw bounds stepE? body) env k :: suf) ++ workers =
        pre ++ .running (.loop sym mw bounds stepE? body) env k :: (suf ++ workers) := by simp [List.append_assoc]
    rw [hEq, setTask_mid]
  have hChs : (List.range workers.length).map
      (fun k_1 => (⟨(pre ++ .running (.loop sym mw bounds stepE? body) env k :: suf).length + k_1⟩ : TaskId)) = chs := by
    simp [chs, workers]
  rw [hChs, hSetW] at h1
  have hRunWorkers : ∀ (its : List Int) {s0 s1} (preW sufW : List TaskStatus),
      EvalLoopIters rtEnv env s0 sym body its (.ok s1) →
      ∃ extra : List TaskStatus, (∀ t ∈ extra, t = .done 0) ∧
        ConcSteps rtEnv ⟨preW ++ (its.map fun iv => .running body (env.set sym (.int iv)) []) ++ sufW, s0⟩
          ⟨preW ++ List.replicate its.length (.done 0) ++ sufW ++ extra, s1⟩ := by
    intro its; induction its with
    | nil =>
      intro s0 s1 preW sufW hl; cases hl
      exact ⟨[], (fun _ h => by cases h), by simpa using Relation.ReflTransGen.refl⟩
    | cons iv rest ihW =>
      intro s0 s1 preW sufW hl; cases hl with | cons_ok hA hB =>
        rename_i sMid
        let wRest := rest.map fun x => TaskStatus.running body (env.set sym (.int x)) []
        obtain ⟨e1, he1, hBody⟩ := hBodySim hA preW (wRest ++ sufW)
        have hDn : ConcStep rtEnv ⟨preW ++ .returnOk [] :: (wRest ++ sufW ++ e1), sMid⟩ _ :=
          .ret_done (tid := ⟨preW.length⟩) (getElem?_mid preW (wRest ++ sufW ++ e1) _)
        rw [setTask_mid] at hDn
        obtain ⟨e2, he2, hTail⟩ := ihW (preW ++ [.done 0]) (sufW ++ e1) hB
        refine ⟨e1 ++ e2, fun t ht => (List.mem_append.mp ht).elim (he1 t) (he2 t), ?_⟩
        have hStepA : ConcSteps rtEnv
            ⟨preW ++ (.running body (env.set sym (.int iv)) [] :: wRest) ++ sufW, s0⟩
            ⟨(preW ++ [.done 0]) ++ wRest ++ (sufW ++ e1), sMid⟩ := by
          have := hBody.trans (by simpa [List.append_assoc, List.cons_append] using Relation.ReflTransGen.single hDn)
          simpa [List.append_assoc, List.cons_append] using this
        have hAll := hStepA.trans hTail
        simpa [List.replicate_succ, List.append_assoc, List.cons_append] using hAll
  obtain ⟨eW, heW, hW⟩ := hRunWorkers iters (pre ++ .returnOk (.joinLoop chs env :: k) :: suf) [] hL
  set csAfterW : ConcState :=
    { tasks := pre ++ .returnOk (.joinLoop chs env :: k) :: suf ++ List.replicate iters.length (.done 0) ++ eW, shared := st₁ }
  have hChildDone : ∀ c ∈ chs, csAfterW.tasks[c.id]? = some (.done 0) := by
    intro c hc; obtain ⟨m, hm, rfl⟩ := List.mem_map.mp hc
    have hmLt : m < iters.length := List.mem_range.mp hm
    have hLen0 : (pre ++ .returnOk (.joinLoop chs env :: k) :: suf).length =
        (pre ++ .running (.loop sym mw bounds stepE? body) env k :: suf).length := by simp
    have hEqT : csAfterW.tasks = (pre ++ .returnOk (.joinLoop chs env :: k) :: suf) ++
        List.replicate iters.length (.done 0) ++ eW := by simp [csAfterW, List.append_assoc]
    dsimp only
    rw [hEqT, ← hLen0, List.getElem?_append_left (by simp; omega),
      List.getElem?_append_right (by omega), Nat.add_sub_cancel_left]; simp [hmLt]
  have hJoinAll : csAfterW.allDone chs = true := by
    rw [ConcState.allDone, List.all_eq_true]; intro c hc
    simp [ConcState.isTaskDone, hChildDone c hc]
  have hJoinFc : csAfterW.firstFailureCode chs = 0 := by
    unfold ConcState.firstFailureCode
    suffices ∀ xs : List TaskId, (∀ c ∈ xs, csAfterW.taskReturnCode? c = some 0) →
        xs.foldl (fun acc tid => if acc != 0 then acc else match csAfterW.taskReturnCode? tid with | some c => c | none => 0) 0 = 0 from
      this chs fun c hc => by simp [ConcState.taskReturnCode?, hChildDone c hc]
    intro xs; induction xs with
    | nil => intro _; rfl
    | cons x rest ihF =>
      intro hZ; simp only [List.foldl_cons, bne_self_eq_false, Bool.false_eq_true, ↓reduceIte,
        hZ x List.mem_cons_self]
      exact ihF fun c hc => hZ c (List.mem_cons_of_mem _ hc)
  have hJoinStep : ConcStep rtEnv csAfterW
      ⟨pre ++ .returnOk k :: (suf ++ (List.replicate iters.length (.done 0) ++ eW)), st₁⟩ := by
    have hEqA : csAfterW.tasks = pre ++ .returnOk (.joinLoop chs env :: k) :: (suf ++ (List.replicate iters.length (.done 0) ++ eW)) := by
      simp [csAfterW, List.append_assoc]
    have hAtJ : csAfterW.tasks[pre.length]? = some (.returnOk (.joinLoop chs env :: k)) := by
      rw [hEqA]; exact getElem?_mid pre _ _
    have hs := ConcStep.ret_joinLoop (rtEnv := rtEnv) (tid := ⟨pre.length⟩) hAtJ hJoinAll
    simp only [hJoinFc, beq_self_eq_true, ↓reduceIte] at hs
    have hSetJ : csAfterW.setTask ⟨pre.length⟩ (.returnOk k) =
        ⟨pre ++ .returnOk k :: (suf ++ (List.replicate iters.length (.done 0) ++ eW)), st₁⟩ := by
      have hMk : csAfterW = { tasks := pre ++ .returnOk (.joinLoop chs env :: k) :: (suf ++ (List.replicate iters.length (.done 0) ++ eW)), shared := st₁ } := by
        cases hC : csAfterW; simp [csAfterW] at hC; rcases hC with ⟨rfl, rfl⟩; simp
      rw [hMk, setTask_mid]
    rwa [hSetJ] at hs
  refine ⟨List.replicate iters.length (.done 0) ++ eW, fun t ht => ?_, ?_⟩
  · exact (List.mem_append.mp ht).elim List.eq_of_mem_replicate (heW t)
  · have hW' : ConcSteps rtEnv
        ⟨pre ++ .returnOk (.joinLoop chs env :: k) :: (suf ++ workers), st⟩ csAfterW := by
      simpa [csAfterW, workers, List.cons_append] using hW
    simpa [List.cons_append] using ((Relation.ReflTransGen.single h1).trans hW').trans (Relation.ReflTransGen.single hJoinStep)

private theorem evalLoop_to_concSteps_case {sym : Var} {mw : Expr} {bounds : IntervalExpr}
    {stepE? : Option Expr} {body : Stmt}
    (hWf : stmtSyncFreeWellFormed (.loop sym mw bounds stepE? body) = true)
    (hNC : stmtHasNoClosures body = true)
    (hEv : EvalStmt rtEnv env st (.loop sym mw bounds stepE? body) (.ok st₁))
    (hBodySim : ∀ {i : Int} {s0 s1 : RuntimeState}, EvalStmt rtEnv (env.set sym (.int i)) s0 body (.ok s1) →
      ∀ (preW sufW : List TaskStatus) (kW : List KontFrame),
        ConcStepsDone rtEnv preW sufW (.running body (env.set sym (.int i)) kW) kW s0 s1) :
    ConcStepsDone rtEnv pre suf (.running (.loop sym mw bounds stepE? body) env k) k st st₁ := by
  simp only [stmtSyncFreeWellFormed, Bool.and_eq_true] at hWf
  cases hEv with | @loop _ _ _ _ _ _ _ _ _ _ mwV stepV iv iters _ hMw hBnd hStp hIt hL =>
    obtain ⟨rfl, hMw2⟩ := pure_td_eq (fun tA tB sA sB => evalIntExpr_of_isPure (td₁ := tA) (td₂ := tB) (st₁ := sA) (st₂ := sB) hWf.1.1.1) hMw
    obtain ⟨rfl, hBnd2⟩ := pure_td_eq (fun tA tB sA sB => evalIntervalExpr_of_isPure (td₁ := tA) (td₂ := tB) (st₁ := sA) (st₂ := sB) hWf.1.1.2) hBnd
    obtain ⟨rfl, hStp2⟩ := pure_td_eq (fun tA tB sA sB => evalOptIntExpr_of_isPure (td₁ := tA) (td₂ := tB) (st₁ := sA) (st₂ := sB) hWf.1.2) hStp
    by_cases hSer : mwV ≤ 1 ∨ iters.length ≤ 1
    · have h1 : ConcStep rtEnv ⟨pre ++ .running (.loop sym mw bounds stepE? body) env k :: suf, st⟩ _ :=
        .step_loop_serial (tid := ⟨pre.length⟩) (getElem?_mid pre suf _) (hMw2 _) (hBnd2 _) (hStp2 _) hIt hSer
      rw [setTask_mid] at h1
      suffices ∀ (its : List Int) {s0 s1} (suf0 : List TaskStatus),
          EvalLoopIters rtEnv env s0 sym body its (.ok s1) →
          ConcStepsDone rtEnv pre suf0 (.returnOk (.loopNext sym its body env :: k)) k s0 s1 by
        obtain ⟨extra, hEx, h2⟩ := this iters suf hL
        exact ⟨extra, hEx, (Relation.ReflTransGen.single h1).trans h2⟩
      intro its; induction its with
      | nil =>
        intro s0 s1 suf0 hl; cases hl
        exact concStepsDone_single (.ret_loopNext_nil (tid := ⟨pre.length⟩) (getElem?_mid pre suf0 _))
      | cons i rest ihI =>
        intro s0 s1 suf0 hl; cases hl with | cons_ok hA hB =>
          have ha : ConcStep rtEnv ⟨pre ++ .returnOk (.loopNext sym (i :: rest) body env :: k) :: suf0, s0⟩ _ :=
            .ret_loopNext_cons (tid := ⟨pre.length⟩) (getElem?_mid pre suf0 _)
          rw [setTask_mid] at ha
          obtain ⟨e1, he1, hb⟩ := hBodySim hA pre suf0 (.loopNext sym rest body env :: k)
          obtain ⟨e2, he2, hc⟩ := ihI (suf0 ++ e1) hB
          refine ⟨e1 ++ e2, fun t ht => (List.mem_append.mp ht).elim (he1 t) (he2 t), ?_⟩
          have hAll := ((Relation.ReflTransGen.single ha).trans hb).trans (by simpa [List.cons_append] using hc)
          simpa [List.append_assoc] using hAll
    · exact evalLoop_to_concSteps_par pre suf k hNC (hMw2 _) (hBnd2 _) (hStp2 _) hIt (by omega) (by omega)
        (fun hA preW sufW => hBodySim hA preW sufW []) hL

end EvalToConcCases

private theorem evalStmt_to_concSteps_all {rtEnv : RuntimeOpEnv} :
    ∀ n : Nat,
      (∀ s : Stmt, sizeOf s ≤ n → stmtSyncFreeWellFormed s = true → stmtHasNoClosures s = true →
        ∀ {env st st₁}, EvalStmt rtEnv env st s (.ok st₁) →
        ∀ (pre suf : List TaskStatus) (k : List KontFrame),
          ConcStepsDone rtEnv pre suf (.running s env k) k st st₁) ∧
      (∀ ss : List Stmt, sizeOf ss ≤ n → stmtListSyncFreeWellFormed ss = true →
        stmtListHasNoClosures ss = true →
        ∀ {env st st₁}, EvalStmts rtEnv env st ss (.ok st₁) →
        ∀ (pre suf : List TaskStatus) (k : List KontFrame),
          ConcStepsDone rtEnv pre suf (.returnOk (.seq ss env :: k)) k st st₁) := by
  intro n; induction n using Nat.strong_induction_on with
  | ind n ih =>
    constructor
    · intro s hle hWf hNC env st st₁ hEv pre suf k
      cases s with
      | nop =>
        cases hEv; exact concStepsDone_single (.step_nop (tid := ⟨pre.length⟩) (getElem?_mid pre suf _))
      | callStmt opId ins outs sc attrs =>
        simp only [stmtSyncFreeWellFormed] at hWf
        cases hEv with | call_ok hIn hOut hSc hOp hCb =>
          obtain ⟨rfl, hSc2⟩ := pure_td_eq (fun tA tB sA sB => evalIntExprList_of_isPure rtEnv.exprFns tA tB env sA sB sc hWf) hSc
          exact concStepsDone_single (.step_call_ok (tid := ⟨pre.length⟩) (getElem?_mid pre suf _) hIn hOut (hSc2 _) hOp hCb)
      | copyStmt cid src srcX dst dstX pad? =>
        simp only [stmtSyncFreeWellFormed] at hWf
        cases hEv with | copy_ok hSrc hDst hPad hCp =>
          exact concStepsDone_single (.step_copy (tid := ⟨pre.length⟩) (getElem?_mid pre suf _) hSrc hDst hPad
            ((execCopyStmt_td_eq hWf).symm ▸ hCp))
      | letStmt lets body isCl isCo maxS =>
        simp only [stmtSyncFreeWellFormed, stmtHasNoClosures, Bool.and_eq_true] at hWf hNC
        cases hEv with | let_stmt hL hB =>
          obtain ⟨rfl, hL2⟩ := pure_td_eq (fun tA tB sA sB => evalLetExprBindings_of_isPure rtEnv.exprFns tA tB env sA sB lets hWf.1) hL
          exact concStepsDone_restoreEnv (.step_let (tid := ⟨pre.length⟩) (getElem?_mid pre suf _) (hL2 _))
            ((ih _ (by simp at hle; omega)).1 body le_rfl hWf.2 hNC.2 hB pre suf _)
      | block ss =>
        cases hEv with | block hSs =>
          have h1 : ConcStep rtEnv ⟨pre ++ .running (.block ss) env k :: suf, st⟩ _ :=
            .step_block (tid := ⟨pre.length⟩) (getElem?_mid pre suf _)
          rw [setTask_mid] at h1
          obtain ⟨extra, hEx, h2⟩ := (ih _ (by simp at hle; omega)).2 ss le_rfl hWf hNC hSs pre suf k
          exact ⟨extra, hEx, (Relation.ReflTransGen.single h1).trans h2⟩
      | loop sym mw bounds stepE? body =>
        exact evalLoop_to_concSteps_case pre suf k hWf hNC hEv fun hA preW sufW kW =>
          (ih _ (by simp at hle; omega)).1 body le_rfl ((Bool.and_eq_true _ _).mp hWf).2 hNC hA preW sufW kW
      | allocate sym storage es dims body =>
        simp only [stmtSyncFreeWellFormed, stmtHasNoClosures, Bool.and_eq_true] at hWf hNC
        generalize hOut : EvalOutcome.ok st₁ = out at hEv
        cases hEv with
        | allocate_fail _ _ _ => simp at hOut
        | @allocate_ok _ _ _ _ _ _ _ _ _ _ _ allocId _ _ outB hEs hDs hGe hAl hAlc hB =>
          cases outB with
          | failed _ _ => simp [EvalOutcome.freeOnExit] at hOut
          | ok stB =>
            simp only [EvalOutcome.freeOnExit, EvalOutcome.ok.injEq] at hOut; subst hOut
            obtain ⟨rfl, hEs2⟩ := pure_td_eq (fun tA tB sA sB => evalIntExpr_of_isPure (td₁ := tA) (td₂ := tB) (st₁ := sA) (st₂ := sB) hWf.1.1) hEs
            obtain ⟨rfl, hDs2⟩ := pure_td_eq (fun tA tB sA sB => evalDimExprs_of_isPure (td₁ := tA) (td₂ := tB) (st₁ := sA) (st₂ := sB) hWf.1.2) hDs
            have h1 : ConcStep rtEnv ⟨pre ++ .running (.allocate sym storage es dims body) env k :: suf, st⟩ _ :=
              .step_allocate_ok (tid := ⟨pre.length⟩) (getElem?_mid pre suf _) (hEs2 _) (hDs2 _) hGe hAl hAlc
            rw [setTask_mid] at h1
            obtain ⟨extra, hEx, h2⟩ := (ih _ (by simp at hle; omega)).1 body le_rfl hWf.2 hNC hB pre suf (.freeOnExit allocId env :: k)
            have h3 : ConcStep rtEnv ⟨pre ++ .returnOk (.freeOnExit allocId env :: k) :: (suf ++ extra), stB⟩ _ :=
              .ret_freeOnExit (tid := ⟨pre.length⟩) (getElem?_mid pre (suf ++ extra) _)
            rw [setTask_mid] at h3
            exact ⟨extra, hEx, ((Relation.ReflTransGen.single h1).trans h2).trans
              (by simpa [ConcState.freeOnShared, List.cons_append] using Relation.ReflTransGen.single h3)⟩
      | makeBuffer sym base? es? dims body =>
        simp only [stmtSyncFreeWellFormed, stmtHasNoClosures, Bool.and_eq_true] at hWf hNC
        cases hEv with
        | @makeBuffer_ok _ _ _ st₂ _ _ _ _ _ _ _ baseVal? _ buf _ hEs hBase hDs hMk hVal hB =>
          obtain ⟨rfl, hEs2⟩ := pure_td_eq (fun tA tB sA sB => evalOptIntExpr_of_isPure (td₁ := tA) (td₂ := tB) (st₁ := sA) (st₂ := sB) hWf.1.1.2) hEs
          have hBase2 : (match (generalizing := false) base? with
              | none => baseVal? = none ∧ st = st
              | some be => ∃ bv, evalExpr rtEnv.exprFns ({ tasks := pre ++ .running (.makeBuffer sym base? es? dims body) env k :: suf, shared := st } : ConcState).isTaskDone env st be = .ok (bv, st) ∧ baseVal? = some bv) ∧ st = st₂ := by
            cases base? with
            | none => exact ⟨⟨hBase.1, rfl⟩, hBase.2.symm⟩
            | some be =>
              obtain ⟨bv, hEvB, hEq⟩ := hBase
              obtain ⟨hStEq, hEvB2⟩ := pure_td_eq (fun tA tB sA sB => evalExpr_of_isPure rtEnv.exprFns tA tB env sA sB be hWf.1.1.1) hEvB
              exact ⟨⟨bv, hEvB2 _, hEq⟩, hStEq⟩
          rcases hBase2 with ⟨hBaseC, rfl⟩
          obtain ⟨rfl, hDs2⟩ := pure_td_eq (fun tA tB sA sB => evalDimExprs_of_isPure (td₁ := tA) (td₂ := tB) (st₁ := sA) (st₂ := sB) hWf.1.2) hDs
          exact concStepsDone_restoreEnv
            (.step_makeBuffer_ok (tid := ⟨pre.length⟩) (getElem?_mid pre suf _) (hEs2 _) hBaseC (hDs2 _) hMk hVal)
            ((ih _ (by simp at hle; omega)).1 body le_rfl hWf.2 hNC hB pre suf _)
      | cloneBuffer sym src body =>
        cases hEv with | cloneBuffer hLk hB =>
          exact concStepsDone_restoreEnv (.step_cloneBuffer (tid := ⟨pre.length⟩) (getElem?_mid pre suf _) hLk)
            ((ih _ (by simp at hle; omega)).1 body le_rfl hWf hNC hB pre suf _)
      | cropBuffer sym src bounds body =>
        simp only [stmtSyncFreeWellFormed, stmtHasNoClosures, Bool.and_eq_true] at hWf hNC
        cases hEv with | cropBuffer hLk hEvB hB =>
          obtain ⟨rfl, hEvB2⟩ := pure_td_eq (fun tA tB sA sB => evalOptIntervalList_of_isPure (td₁ := tA) (td₂ := tB) (st₁ := sA) (st₂ := sB) hWf.1) hEvB
          exact concStepsDone_restoreEnv (.step_cropBuffer (tid := ⟨pre.length⟩) (getElem?_mid pre suf _) hLk (hEvB2 _))
            ((ih _ (by simp at hle; omega)).1 body le_rfl hWf.2 hNC hB pre suf _)
      | cropDim sym src d bounds body =>
        simp only [stmtSyncFreeWellFormed, stmtHasNoClosures, Bool.and_eq_true] at hWf hNC
        cases hEv with | cropDim hLk hEvB hB =>
          obtain ⟨rfl, hEvB2⟩ := pure_td_eq (fun tA tB sA sB => evalIntervalExprWithDefault_of_isPure (td₁ := tA) (td₂ := tB) (st₁ := sA) (st₂ := sB) hWf.1) hEvB
          exact concStepsDone_restoreEnv (.step_cropDim (tid := ⟨pre.length⟩) (getElem?_mid pre suf _) hLk (hEvB2 _))
            ((ih _ (by simp at hle; omega)).1 body le_rfl hWf.2 hNC hB pre suf _)
      | sliceBuffer sym src atC body =>
        simp only [stmtSyncFreeWellFormed, stmtHasNoClosures, Bool.and_eq_true] at hWf hNC
        cases hEv with | sliceBuffer hLk hEvA hB =>
          obtain ⟨rfl, hEvA2⟩ := pure_td_eq (fun tA tB sA sB => evalOptIntExprList_of_isPure rtEnv.exprFns tA tB env sA sB atC hWf.1) hEvA
          exact concStepsDone_restoreEnv (.step_sliceBuffer (tid := ⟨pre.length⟩) (getElem?_mid pre suf _) hLk (hEvA2 _))
            ((ih _ (by simp at hle; omega)).1 body le_rfl hWf.2 hNC hB pre suf _)
      | sliceDim sym src d atC body =>
        simp only [stmtSyncFreeWellFormed, stmtHasNoClosures, Bool.and_eq_true] at hWf hNC
        cases hEv with | sliceDim hLk hEvA hB =>
          obtain ⟨rfl, hEvA2⟩ := pure_td_eq (fun tA tB sA sB => evalIntExpr_of_isPure (td₁ := tA) (td₂ := tB) (st₁ := sA) (st₂ := sB) hWf.1) hEvA
          exact concStepsDone_restoreEnv (.step_sliceDim (tid := ⟨pre.length⟩) (getElem?_mid pre suf _) hLk (hEvA2 _))
            ((ih _ (by simp at hle; omega)).1 body le_rfl hWf.2 hNC hB pre suf _)
      | transpose sym src dims body =>
        cases hEv with | transpose hLk hB =>
          exact concStepsDone_restoreEnv (.step_transpose (tid := ⟨pre.length⟩) (getElem?_mid pre suf _) hLk)
            ((ih _ (by simp at hle; omega)).1 body le_rfl hWf hNC hB pre suf _)
      | async _ _ _ => simp [stmtSyncFreeWellFormed] at hWf
      | check cond =>
        simp only [stmtSyncFreeWellFormed] at hWf
        cases hEv with | check_pass hEvC hTr =>
          exact concStepsDone_single (.step_check_pass (tid := ⟨pre.length⟩) (getElem?_mid pre suf _)
            ((evalExpr_syncFree_td_eq hWf).symm ▸ hEvC) hTr)
    · intro ss hle hWf hNC env st st₁ hEv pre suf k
      cases ss with
      | nil =>
        cases hEv; exact concStepsDone_single (.ret_seq_nil (tid := ⟨pre.length⟩) (getElem?_mid pre suf _))
      | cons s rest =>
        simp only [stmtListSyncFreeWellFormed, stmtListHasNoClosures, Bool.and_eq_true] at hWf hNC
        cases hEv with | cons_ok hA hB =>
          have h1 : ConcStep rtEnv ⟨pre ++ .returnOk (.seq (s :: rest) env :: k) :: suf, st⟩ _ :=
            .ret_seq_cons (tid := ⟨pre.length⟩) (getElem?_mid pre suf _)
          rw [setTask_mid] at h1
          obtain ⟨e1, he1, h2⟩ := (ih _ (by simp at hle; omega)).1 s le_rfl hWf.1 hNC.1 hA pre suf (.seq rest env :: k)
          obtain ⟨e2, he2, h3⟩ := (ih _ (by simp at hle; omega)).2 rest le_rfl hWf.2 hNC.2 hB pre (suf ++ e1) k
          refine ⟨e1 ++ e2, fun t ht => (List.mem_append.mp ht).elim (he1 t) (he2 t), ?_⟩
          have hAll := ((Relation.ReflTransGen.single h1).trans h2).trans (by simpa [List.cons_append] using h3)
          simpa [List.append_assoc] using hAll

/-- Any succeeding sequential execution of a sync-free, closure-free pipeline embeds into
    `ConcEvalPipeline` with the exact same final `RuntimeState`. -/
theorem evalPipeline_to_concEvalPipeline_of_syncFree {rtEnv : RuntimeOpEnv} {pipe : Pipeline}
    (hWf : stmtSyncFreeWellFormed pipe.body = true) (hNC : stmtHasNoClosures pipe.body = true)
    {argVals : List Int} {inBufs outBufs : List BufferVal} {st₀ st₁ : RuntimeState}
    (hEval : EvalPipeline rtEnv pipe argVals inBufs outBufs st₀ (.ok st₁)) :
    ConcEvalPipeline rtEnv pipe argVals inBufs outBufs st₀ (.ok st₁) := by
  obtain ⟨hArgs, hIns, hOuts, hStmt⟩ := hEval
  obtain ⟨extra, hEx, hSteps⟩ :=
    (evalStmt_to_concSteps_all (sizeOf pipe.body)).1 pipe.body le_rfl hWf hNC hStmt [] [] []
  have hSteps0 : ConcSteps rtEnv (initConcPipeline pipe argVals inBufs outBufs st₀) ⟨.returnOk [] :: extra, st₁⟩ := by
    simpa [initConcPipeline] using hSteps
  have hDone : ConcStep rtEnv ⟨.returnOk [] :: extra, st₁⟩ ⟨.done 0 :: extra, st₁⟩ := by
    have h := ConcStep.ret_done (rtEnv := rtEnv) (cs := ⟨.returnOk [] :: extra, st₁⟩) (tid := ⟨0⟩) rfl
    simpa [ConcState.setTask] using h
  refine ⟨hArgs, hIns, hOuts, ⟨.done 0 :: extra, st₁⟩, 0, hSteps0.trans (.single hDone),
    rfl, fun t ht => (List.mem_cons.mp ht).elim (fun h => ⟨0, h⟩) (fun hm => ⟨0, hEx t hm⟩), rfl⟩

end Slinky.Builder
