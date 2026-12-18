/-
Big-step prefix execution (`PrefixEval`), zero-parallel-loop trace collapse to `PrefixEval`
(`noFailTrace_par0_to_prefixEval`), environment congruence / allocation-ID-bound / `mkBlock`
invariants, and unwinding `implementCopies` (`prefixEval_implementCopies_parLoop`).
-/

module

public import Slinky.Builder.Concurrency.PreWrapProps
public import Slinky.Builder.Concurrency.Embed

@[expose] public section

namespace Slinky.Builder

/-! ### Section 1: Big-Step `PrefixEval` & Trace Collapse -/

/-- Big-step prefix execution under `rtEnv` reaching a target sub-statement `target` at
    `(envT, stT)` while executing `s` from `(env, st)` (without entering `Stmt.async`). -/
inductive PrefixEval (rtEnv : RuntimeOpEnv) (target : Stmt) (envT : Env) (stT : RuntimeState) :
    Stmt → Env → RuntimeState → Prop where
  | here : PrefixEval rtEnv target envT stT target envT stT
  | block {stmts pre : List Stmt} {s : Stmt} {post : List Stmt} {env : Env} {st st₁ : RuntimeState} :
      stmts = pre ++ s :: post →
      EvalStmts rtEnv env st pre (.ok st₁) →
      PrefixEval rtEnv target envT stT s env st₁ →
      PrefixEval rtEnv target envT stT (.block stmts) env st
  | let_stmt {lets : List (Var × Expr)} {body : Stmt} {isCl isCo : Bool} {maxS : Option Nat}
      {env env₁ : Env} {st st₁ : RuntimeState} :
      evalLetExprBindings rtEnv.exprFns (fun _ => true) env st lets = .ok (env₁, st₁) →
      PrefixEval rtEnv target envT stT body (applyLetEnv lets env₁ isCl) st₁ →
      PrefixEval rtEnv target envT stT (.letStmt lets body isCl isCo maxS) env st
  | loop {sym : Var} {mwE : Expr} {bounds : IntervalExpr} {stepE? : Option Expr} {body : Stmt}
      {env : Env} {st st₁ st₂ st₃ st₄ : RuntimeState} {mw step : Int} {iv : Interval}
      {itersPre : List Int} {iterCur : Int} {itersPost : List Int} :
      evalIntExpr rtEnv.exprFns (fun _ => true) env st mwE = .ok (mw, st₁) →
      evalIntervalExpr rtEnv.exprFns (fun _ => true) env st₁ bounds = .ok (iv, st₂) →
      evalOptIntExpr rtEnv.exprFns (fun _ => true) env st₂ stepE? 1 = .ok (step, st₃) →
      loopIters iv step = some (itersPre ++ iterCur :: itersPost) →
      EvalLoopIters rtEnv env st₃ sym body itersPre (.ok st₄) →
      PrefixEval rtEnv target envT stT body (env.set sym (.int iterCur)) st₄ →
      PrefixEval rtEnv target envT stT (.loop sym mwE bounds stepE? body) env st
  | allocate {sym : Var} {storage : MemoryType} {esE : Expr} {dimExprs : List DimExpr} {body : Stmt}
      {env : Env} {st st₁ st₂ : RuntimeState} {elemSize : Int} {rawDims : List DimVal}
      {id : AllocId} {buf : BufferVal} {hAlloc : Heap} :
      evalIntExpr rtEnv.exprFns (fun _ => true) env st esE = .ok (elemSize, st₁) →
      evalDimExprs rtEnv.exprFns (fun _ => true) env st₁ dimExprs 1 DimVal.unfolded = .ok (rawDims, st₂) →
      elemSize ≥ 0 →
      (dropTrailingBroadcasts rawDims).all (fun d => d.allocExtent ≥ 0) = true →
      st₂.heap.alloc (dropTrailingBroadcasts rawDims) elemSize storage = (id, buf, hAlloc) →
      PrefixEval rtEnv target envT stT body (env.set sym (.buf buf)) { st₂ with heap := hAlloc } →
      PrefixEval rtEnv target envT stT (.allocate sym storage esE dimExprs body) env st
  | makeBuffer {sym : Var} {baseE? esE? : Option Expr} {dimExprs : List DimExpr} {body : Stmt}
      {env : Env} {st st₁ st₂ st₃ : RuntimeState} {elemSize : Int}
      {baseVal? : Option RuntimeVal} {rawDims : List DimVal} {buf : BufferVal} :
      evalOptIntExpr rtEnv.exprFns (fun _ => true) env st esE? 0 = .ok (elemSize, st₁) →
      (match baseE? with
        | none => baseVal? = none ∧ st₂ = st₁
        | some be => ∃ bv, evalExpr rtEnv.exprFns (fun _ => true) env st₁ be = .ok (bv, st₂) ∧ baseVal? = some bv) →
      evalDimExprs rtEnv.exprFns (fun _ => true) env st₂ dimExprs 1 DimVal.unfolded = .ok (rawDims, st₃) →
      buildMakeBufferVal baseVal? elemSize rawDims = .ok buf →
      buf.validate = true →
      PrefixEval rtEnv target envT stT body (env.set sym (.buf buf)) st₃ →
      PrefixEval rtEnv target envT stT (.makeBuffer sym baseE? esE? dimExprs body) env st
  | cloneBuffer {sym src : Var} {body : Stmt} {env : Env} {st : RuntimeState} {srcBuf : BufferVal} :
      env.lookupBuf src = some srcBuf →
      PrefixEval rtEnv target envT stT body (env.set sym (.buf srcBuf.clone)) st →
      PrefixEval rtEnv target envT stT (.cloneBuffer sym src body) env st
  | cropBuffer {sym src : Var} {bounds : BoxExpr} {body : Stmt}
      {env : Env} {st st₁ : RuntimeState} {srcBuf : BufferVal} {evalBounds : List (Option Int × Option Int)} :
      env.lookupBuf src = some srcBuf →
      evalOptIntervalList rtEnv.exprFns (fun _ => true) env st bounds = .ok (evalBounds, st₁) →
      PrefixEval rtEnv target envT stT body (env.set sym (.buf (srcBuf.cropBuffer evalBounds))) st₁ →
      PrefixEval rtEnv target envT stT (.cropBuffer sym src bounds body) env st
  | cropDim {sym src : Var} {dim : Nat} {bounds : IntervalExpr} {body : Stmt}
      {env : Env} {st st₁ : RuntimeState} {srcBuf : BufferVal} {iv : Interval} :
      env.lookupBuf src = some srcBuf →
      evalIntervalExprWithDefault rtEnv.exprFns (fun _ => true) env st bounds (srcBuf.dim dim).bounds = .ok (iv, st₁) →
      PrefixEval rtEnv target envT stT body (env.set sym (.buf (srcBuf.cropDim dim iv.min iv.max))) st₁ →
      PrefixEval rtEnv target envT stT (.cropDim sym src dim bounds body) env st
  | sliceBuffer {sym src : Var} {atCoords : List (Option Expr)} {body : Stmt}
      {env : Env} {st st₁ : RuntimeState} {srcBuf : BufferVal} {vals : List (Option Int)} :
      env.lookupBuf src = some srcBuf →
      evalOptIntExprList rtEnv.exprFns (fun _ => true) env st atCoords = .ok (vals, st₁) →
      PrefixEval rtEnv target envT stT body (env.set sym (.buf (srcBuf.sliceBuffer vals))) st₁ →
      PrefixEval rtEnv target envT stT (.sliceBuffer sym src atCoords body) env st
  | sliceDim {sym src : Var} {dim : Nat} {atCoord : Expr} {body : Stmt}
      {env : Env} {st st₁ : RuntimeState} {srcBuf : BufferVal} {val : Int} :
      env.lookupBuf src = some srcBuf →
      evalIntExpr rtEnv.exprFns (fun _ => true) env st atCoord = .ok (val, st₁) →
      PrefixEval rtEnv target envT stT body (env.set sym (.buf (srcBuf.sliceDim dim val))) st₁ →
      PrefixEval rtEnv target envT stT (.sliceDim sym src dim atCoord body) env st
  | transpose {sym src : Var} {dims : List (Option Nat)} {body : Stmt}
      {env : Env} {st : RuntimeState} {srcBuf : BufferVal} :
      env.lookupBuf src = some srcBuf →
      PrefixEval rtEnv target envT stT body (env.set sym (.buf (srcBuf.transpose dims))) st →
      PrefixEval rtEnv target envT stT (.transpose sym src dims body) env st

/-- Continuation semantics for reaching `(target, envT, stT)` along a single-task `parCount = 0` trace. -/
def PrefixKont (opEnv : OpEnv) (target : Stmt) (envT : Env) (stT : RuntimeState) :
    List KontFrame → RuntimeState → Prop
  | [], _ => False
  | .seq rest env :: k, st =>
      (∃ pre s post st₁, rest = pre ++ s :: post ∧
        EvalStmts (rtEnvSpec opEnv) env st pre (.ok st₁) ∧
        PrefixEval (rtEnvSpec opEnv) target envT stT s env st₁) ∨
      (∃ st₁, EvalStmts (rtEnvSpec opEnv) env st rest (.ok st₁) ∧
        PrefixKont opEnv target envT stT k st₁)
  | .restoreEnv _ :: k, st => PrefixKont opEnv target envT stT k st
  | .freeOnExit id _ :: k, st =>
      PrefixKont opEnv target envT stT k { st with heap := st.heap.freeIfAlive id }
  | .loopNext sym iters body env :: k, st =>
      (∃ pre cur post st₁, iters = pre ++ cur :: post ∧
        EvalLoopIters (rtEnvSpec opEnv) env st sym body pre (.ok st₁) ∧
        PrefixEval (rtEnvSpec opEnv) target envT stT body (env.set sym (.int cur)) st₁) ∨
      (∃ st₁, EvalLoopIters (rtEnvSpec opEnv) env st sym body iters (.ok st₁) ∧
        PrefixKont opEnv target envT stT k st₁)
  | .joinLoop _ _ :: _, _ => False
  | .joinAsync _ _ :: _, _ => False

def PrefixTask (opEnv : OpEnv) (target : Stmt) (envT : Env) (stT : RuntimeState)
    (ts : TaskStatus) (st : RuntimeState) : Prop :=
  match ts with
  | .running s env k =>
      PrefixEval (rtEnvSpec opEnv) target envT stT s env st ∨
      (∃ st₁, EvalStmt (rtEnvSpec opEnv) env st s (.ok st₁) ∧ PrefixKont opEnv target envT stT k st₁)
  | .returnOk k => PrefixKont opEnv target envT stT k st
  | _ => False

private theorem noFailStep_singleton_prefix_back {opEnv : OpEnv} {tid : TaskId}
    {target : Stmt} {envT : Env} {stT : RuntimeState}
    {ts : TaskStatus} {st : RuntimeState} {cs' : ConcState}
    (hWf : ts.syncWellFormed = true) (hNoJ : TaskNoJoin ts)
    (hStep : NoFailStep opEnv tid false ⟨[ts], st⟩ cs') :
    ∃ ts' st', cs' = ⟨[ts'], st'⟩ ∧ ts'.syncWellFormed = true ∧ TaskNoJoin ts' ∧
      (PrefixTask opEnv target envT stT ts' st' → PrefixTask opEnv target envT stT ts st) := by
  have hTid0 : ∀ {x}, ([ts] : List TaskStatus)[tid.id]? = some x → tid = ⟨0⟩ ∧ x = ts := by
    intro x hAt; cases tid with | mk i => cases i with
    | zero => simp only [List.getElem?_cons_zero, Option.some.injEq] at hAt; exact ⟨rfl, hAt.symm⟩
    | succ _ => simp at hAt
  have hNJ_tail : ∀ {f k}, TaskNoJoin (.returnOk (f :: k)) → ∀ ts', ts'.kontOf = k → TaskNoJoin ts' :=
    fun h ts' hk f' hf' => h f' (hk ▸ List.mem_cons_of_mem _ hf')
  have hNJ_push : ∀ {f : KontFrame} {k : List KontFrame},
      (∀ ch sv, f ≠ .joinLoop ch sv) → (∀ f' ∈ k, ∀ ch sv, f' ≠ .joinLoop ch sv) →
      ∀ f' ∈ (f :: k), ∀ ch sv, f' ≠ .joinLoop ch sv :=
    fun hNe h f' hf' => (List.mem_cons.mp hf').elim (fun e ch sv => e ▸ hNe ch sv) (h f')
  have hWf' := noFailStep_preserves_wf (fun t ht => by simp only [List.mem_singleton] at ht; subst ht; exact hWf) hStep
  have hOpSpec : ∀ {opId opSpec}, opEnv.ops opId = some opSpec → (rtEnvSpec opEnv).ops opId = some (cbSpec opSpec) :=
    fun h => by simp [rtEnvSpec, h]
  cases hStep with
  | ret_done hAt =>
    obtain ⟨rfl, rfl⟩ := hTid0 hAt
    exact ⟨.done 0, st, rfl, rfl, (fun _ h => by cases h), False.elim⟩
  | ret_seq_nil hAt =>
    obtain ⟨rfl, rfl⟩ := hTid0 hAt
    exact ⟨_, st, rfl, hWf' _ List.mem_cons_self, hNJ_tail hNoJ _ rfl, fun hK => Or.inr ⟨st, .nil _ _, hK⟩⟩
  | ret_seq_cons hAt =>
    obtain ⟨rfl, rfl⟩ := hTid0 hAt
    refine ⟨_, st, rfl, hWf' _ List.mem_cons_self, hNJ_push (by simp) (fun f hf => hNoJ f (List.mem_cons_of_mem _ hf)), ?_⟩
    rintro (hP | ⟨st₁, hS, (⟨pre, s', post, st₂, hEq, hPre, hP'⟩ | ⟨st₂, hRest, hK⟩)⟩)
    · exact Or.inl ⟨[], _, _, st, rfl, .nil _ _, hP⟩
    · exact Or.inl ⟨_ :: pre, s', post, st₂, by simp [hEq], .cons_ok hS hPre, hP'⟩
    · exact Or.inr ⟨st₂, .cons_ok hS hRest, hK⟩
  | ret_restoreEnv hAt =>
    obtain ⟨rfl, rfl⟩ := hTid0 hAt
    exact ⟨_, st, rfl, hWf' _ List.mem_cons_self, hNJ_tail hNoJ _ rfl, id⟩
  | ret_freeOnExit hAt =>
    obtain ⟨rfl, rfl⟩ := hTid0 hAt
    exact ⟨_, _, rfl, hWf' _ List.mem_cons_self, hNJ_tail hNoJ _ rfl, id⟩
  | ret_loopNext_nil hAt =>
    obtain ⟨rfl, rfl⟩ := hTid0 hAt
    exact ⟨_, st, rfl, hWf' _ List.mem_cons_self, hNJ_tail hNoJ _ rfl, fun hK => Or.inr ⟨st, .nil _ _ _ _, hK⟩⟩
  | ret_loopNext_cons hAt =>
    obtain ⟨rfl, rfl⟩ := hTid0 hAt
    refine ⟨_, st, rfl, hWf' _ List.mem_cons_self, hNJ_push (by simp) (fun f hf => hNoJ f (List.mem_cons_of_mem _ hf)), ?_⟩
    rintro (hP | ⟨st₁, hB, (⟨pre, cur, post, st₂, hEq, hPre, hP'⟩ | ⟨st₂, hRest, hK⟩)⟩)
    · exact Or.inl ⟨[], _, _, st, rfl, .nil _ _ _ _, hP⟩
    · exact Or.inl ⟨_ :: pre, cur, post, st₂, by simp [hEq], .cons_ok hB hPre, hP'⟩
    · exact Or.inr ⟨st₂, .cons_ok hB hRest, hK⟩
  | ret_joinLoop hAt _ _ =>
    obtain ⟨rfl, rfl⟩ := hTid0 hAt; exact False.elim (hNoJ _ List.mem_cons_self _ _ rfl)
  | step_nop hAt =>
    obtain ⟨rfl, rfl⟩ := hTid0 hAt
    exact ⟨_, st, rfl, hWf' _ List.mem_cons_self, hNoJ, fun hK => Or.inr ⟨st, .nop _ _, hK⟩⟩
  | step_block hAt =>
    obtain ⟨rfl, rfl⟩ := hTid0 hAt
    refine ⟨_, st, rfl, hWf' _ List.mem_cons_self, hNJ_push (by simp) hNoJ, ?_⟩
    rintro (⟨pre, s, post, st₁, hEq, hPre, hP⟩ | ⟨st₁, hSs, hK⟩)
    · exact Or.inl (.block hEq hPre hP)
    · exact Or.inr ⟨st₁, .block hSs, hK⟩
  | step_call_ok hAt hIn hOut hSc hOp hCb =>
    obtain ⟨rfl, rfl⟩ := hTid0 hAt
    simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hWf
    have hSc2 := (evalIntExprList_td opEnv.exprFns (fun _ => true) _ hWf.1).trans hSc
    exact ⟨_, _, rfl, hWf' _ List.mem_cons_self, hNoJ, fun hK => Or.inr ⟨_, .call_ok hIn hOut hSc2 (hOpSpec hOp) hCb, hK⟩⟩
  | step_copy hAt hSrc hDst hPad hCopy =>
    obtain ⟨rfl, rfl⟩ := hTid0 hAt
    simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hWf
    have hCopy2 := (execCopyStmt_td opEnv.exprFns (fun _ => true) _ hWf.1).trans hCopy
    exact ⟨_, _, rfl, hWf' _ List.mem_cons_self, hNoJ, fun hK => Or.inr ⟨_, .copy_ok hSrc hDst hPad hCopy2, hK⟩⟩
  | step_let hAt hLets =>
    obtain ⟨rfl, rfl⟩ := hTid0 hAt
    simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hWf
    have hLets2 := (evalLetExprBindings_td opEnv.exprFns (fun _ => true) _ hWf.1.1).trans hLets
    refine ⟨_, _, rfl, hWf' _ List.mem_cons_self, hNJ_push (by simp) hNoJ, ?_⟩
    rintro (hP | ⟨st₁, hB, hK⟩) <;> [exact Or.inl (.let_stmt hLets2 hP); exact Or.inr ⟨st₁, .let_stmt hLets2 hB, hK⟩]
  | step_loop_serial hAt hMw hBnd hStp hIt =>
    obtain ⟨rfl, rfl⟩ := hTid0 hAt
    simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hWf
    have hMw2 := (evalIntExpr_td opEnv.exprFns (fun _ => true) _ hWf.1.1.1.1).trans hMw
    have hBnd2 := (evalIntervalExpr_td opEnv.exprFns (fun _ => true) _ hWf.1.1.1.2).trans hBnd
    have hStp2 := (evalOptIntExpr_td opEnv.exprFns (fun _ => true) _ hWf.1.1.2).trans hStp
    refine ⟨_, _, rfl, hWf' _ List.mem_cons_self, hNJ_push (by simp) hNoJ, ?_⟩
    rintro (⟨pre, cur, post, st₄, hEq, hPre, hP⟩ | ⟨st₄, hL, hK⟩)
    · exact Or.inl (.loop hMw2 hBnd2 hStp2 (hEq ▸ hIt) hPre hP)
    · exact Or.inr ⟨st₄, .loop hMw2 hBnd2 hStp2 hIt hL, hK⟩
  | step_allocate_ok hAt hEs hDs hGe hExt hAl =>
    obtain ⟨rfl, rfl⟩ := hTid0 hAt
    simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hWf
    have hEs2 := (evalIntExpr_td opEnv.exprFns (fun _ => true) _ hWf.1.1.1).trans hEs
    have hDs2 := (evalDimExprs_td opEnv.exprFns (fun _ => true) _ hWf.1.1.2).trans hDs
    refine ⟨_, _, rfl, hWf' _ List.mem_cons_self, hNJ_push (by simp) hNoJ, ?_⟩
    rintro (hP | ⟨st₁, hB, hK⟩)
    · exact Or.inl (.allocate hEs2 hDs2 hGe hExt hAl hP)
    · exact Or.inr ⟨{ st₁ with heap := st₁.heap.freeIfAlive _ }, .allocate_ok hEs2 hDs2 hGe hExt hAl hB, hK⟩
  | @step_makeBuffer_ok _ _ env k sym baseE? esE? dimExprs body elemSize baseVal? rawDims buf sh₁ sh₂ sh₃ hAt hEs hBase hDs hBld hVal =>
    obtain ⟨rfl, rfl⟩ := hTid0 hAt
    simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hWf
    have hEs2 := (evalOptIntExpr_td opEnv.exprFns (fun _ => true) _ hWf.1.1.1.2).trans hEs
    have hDs2 := (evalDimExprs_td opEnv.exprFns (fun _ => true) _ hWf.1.1.2).trans hDs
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
    rintro (hP | ⟨st₁, hB, hK⟩) <;>
      [exact Or.inl (.makeBuffer hEs2 hBase2 hDs2 hBld hVal hP); exact Or.inr ⟨st₁, .makeBuffer_ok hEs2 hBase2 hDs2 hBld hVal hB, hK⟩]
  | step_cloneBuffer hAt hLk =>
    obtain ⟨rfl, rfl⟩ := hTid0 hAt
    refine ⟨_, st, rfl, hWf' _ List.mem_cons_self, hNJ_push (by simp) hNoJ, ?_⟩
    rintro (hP | ⟨st₁, hB, hK⟩) <;> [exact Or.inl (.cloneBuffer hLk hP); exact Or.inr ⟨st₁, .cloneBuffer hLk hB, hK⟩]
  | step_cropBuffer hAt hLk hEv =>
    obtain ⟨rfl, rfl⟩ := hTid0 hAt
    simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hWf
    have hEv2 := (evalOptIntervalList_td opEnv.exprFns (fun _ => true) _ hWf.1.1).trans hEv
    refine ⟨_, _, rfl, hWf' _ List.mem_cons_self, hNJ_push (by simp) hNoJ, ?_⟩
    rintro (hP | ⟨st₁, hB, hK⟩) <;> [exact Or.inl (.cropBuffer hLk hEv2 hP); exact Or.inr ⟨st₁, .cropBuffer hLk hEv2 hB, hK⟩]
  | step_cropDim hAt hLk hEv =>
    obtain ⟨rfl, rfl⟩ := hTid0 hAt
    simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hWf
    have hEv2 := (evalIntervalExprWithDefault_td opEnv.exprFns (fun _ => true) _ hWf.1.1).trans hEv
    refine ⟨_, _, rfl, hWf' _ List.mem_cons_self, hNJ_push (by simp) hNoJ, ?_⟩
    rintro (hP | ⟨st₁, hB, hK⟩) <;> [exact Or.inl (.cropDim hLk hEv2 hP); exact Or.inr ⟨st₁, .cropDim hLk hEv2 hB, hK⟩]
  | step_sliceBuffer hAt hLk hEv =>
    obtain ⟨rfl, rfl⟩ := hTid0 hAt
    simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hWf
    have hEv2 := (evalOptIntExprList_td opEnv.exprFns (fun _ => true) _ hWf.1.1).trans hEv
    refine ⟨_, _, rfl, hWf' _ List.mem_cons_self, hNJ_push (by simp) hNoJ, ?_⟩
    rintro (hP | ⟨st₁, hB, hK⟩) <;> [exact Or.inl (.sliceBuffer hLk hEv2 hP); exact Or.inr ⟨st₁, .sliceBuffer hLk hEv2 hB, hK⟩]
  | step_sliceDim hAt hLk hEv =>
    obtain ⟨rfl, rfl⟩ := hTid0 hAt
    simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hWf
    have hEv2 := (evalIntExpr_td opEnv.exprFns (fun _ => true) _ hWf.1.1).trans hEv
    refine ⟨_, _, rfl, hWf' _ List.mem_cons_self, hNJ_push (by simp) hNoJ, ?_⟩
    rintro (hP | ⟨st₁, hB, hK⟩) <;> [exact Or.inl (.sliceDim hLk hEv2 hP); exact Or.inr ⟨st₁, .sliceDim hLk hEv2 hB, hK⟩]
  | step_transpose hAt hLk =>
    obtain ⟨rfl, rfl⟩ := hTid0 hAt
    refine ⟨_, st, rfl, hWf' _ List.mem_cons_self, hNJ_push (by simp) hNoJ, ?_⟩
    rintro (hP | ⟨st₁, hB, hK⟩) <;> [exact Or.inl (.transpose hLk hP); exact Or.inr ⟨st₁, .transpose hLk hB, hK⟩]
  | step_check_pass hAt hEv hTr =>
    obtain ⟨rfl, rfl⟩ := hTid0 hAt
    simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hWf
    exact ⟨_, _, rfl, hWf' _ List.mem_cons_self, hNoJ,
      fun hK => Or.inr ⟨_, .check_pass ((evalSyncCheck_td opEnv.exprFns (fun _ => true) _ hWf.1).trans hEv) hTr, hK⟩⟩

/-- Any zero-parallel-loop `NoFailTrace` from the root task to `.running target envT kT`
    collapses directly into a big-step `PrefixEval (rtEnvSpec opEnv)` derivation. -/
theorem noFailTrace_par0_to_prefixEval {opEnv : OpEnv} {steps : List (TaskId × Bool)}
    {s target : Stmt} {env envT : Env} {kT : List KontFrame} {st₀ stT : RuntimeState}
    (hWf : stmtSyncWellFormed s = true) (hPar0 : parCount steps = 0)
    (hTr : NoFailTrace opEnv steps ⟨[.running s env []], st₀⟩ ⟨[.running target envT kT], stT⟩) :
    PrefixEval (rtEnvSpec opEnv) target envT stT s env st₀ := by
  have hAux : ∀ {ss : List (TaskId × Bool)} {cs csEnd : ConcState}, NoFailTrace opEnv ss cs csEnd →
      csEnd = ⟨[.running target envT kT], stT⟩ →
      ∀ {ts st}, cs = ⟨[ts], st⟩ → ts.syncWellFormed = true → TaskNoJoin ts → parCount ss = 0 →
      PrefixTask opEnv target envT stT ts st := by
    intro ss cs csEnd hT
    induction hT with
    | nil _ => intro hEnd ts st hEq _ _ _; rw [hEq] at hEnd; cases hEnd; exact Or.inl .here
    | @cons tid isPar csA csB _ rest hStep _ ih =>
      intro hEnd ts st hEq hW hNJ hP0; subst hEq
      cases isPar with
      | true => simp [parCount] at hP0
      | false =>
        simp only [parCount] at hP0
        obtain ⟨ts', st', rfl, hW', hNJ', hBack⟩ := noFailStep_singleton_prefix_back hW hNJ hStep
        exact hBack (ih hEnd rfl hW' hNJ' hP0)
  rcases hAux hTr rfl rfl (by simp [TaskStatus.syncWellFormed, hWf]) (fun _ h => by cases h) hPar0 with hP | ⟨_, _, hF⟩
  · exact hP
  · cases hF

/-! ### Section 2: Structural, Congruence, Range, `EnvIdsLt`, & `mkBlock` Lemmas -/

theorem stmtListMentionsVar_append_cons (v : Var) (pre : List Stmt) (s : Stmt) (post : List Stmt)
    (h : stmtMentionsVar v s = true) :
    stmtListMentionsVar v (pre ++ s :: post) = true := by
  induction pre with
  | nil => simp [stmtListMentionsVar, h]
  | cons _ _ ih => simp [stmtListMentionsVar, ih]

theorem stmtListIsPureSeq_append {xs ys : List Stmt} :
    stmtListIsPureSeq (xs ++ ys) = (stmtListIsPureSeq xs && stmtListIsPureSeq ys) := by
  induction xs with
  | nil => simp [stmtListIsPureSeq]
  | cons _ _ ih => simp [stmtListIsPureSeq, ih, Bool.and_assoc]

theorem allCallsInSpecList_append {spec : PipelineSpec} {xs ys : List Stmt} :
    AllCallsInSpecList spec (xs ++ ys) ↔ AllCallsInSpecList spec xs ∧ AllCallsInSpecList spec ys := by
  induction xs with
  | nil => simp [AllCallsInSpecList]
  | cons _ _ ih => simp [AllCallsInSpecList, ih, and_assoc]

theorem stmtListNoMaskEscape_append {tr : List Var} {xs ys : List Stmt} :
    stmtListNoMaskEscape tr (xs ++ ys) = (stmtListNoMaskEscape tr xs && stmtListNoMaskEscape tr ys) := by
  induction xs with
  | nil => simp [stmtListNoMaskEscape]
  | cons _ _ ih => simp [stmtListNoMaskEscape, ih, Bool.and_assoc]

theorem prefixEval_mentions_sub {rtEnv : RuntimeOpEnv} {target : Stmt} {envT : Env} {stT : RuntimeState}
    {s : Stmt} {env : Env} {st : RuntimeState}
    (hP : PrefixEval rtEnv target envT stT s env st) :
    ∀ v, stmtMentionsVar v target = true → stmtMentionsVar v s = true := by
  induction hP with
  | here => intro _ hv; exact hv
  | block hEq _ _ ih => intro v hv; rw [stmtMentionsVar_block, hEq]; exact stmtListMentionsVar_append_cons v _ _ _ (ih v hv)
  | let_stmt _ _ ih => intro v hv; simp [stmtMentionsVar_let, ih v hv]
  | loop _ _ _ _ _ _ ih => intro v hv; simp [stmtMentionsVar_loop, ih v hv]
  | allocate _ _ _ _ _ _ ih => intro v hv; simp [stmtMentionsVar_allocate, ih v hv]
  | makeBuffer _ _ _ _ _ _ ih => intro v hv; simp [stmtMentionsVar_makeBuffer, ih v hv]
  | cloneBuffer _ _ ih => intro v hv; simp [stmtMentionsVar_cloneBuffer, ih v hv]
  | cropBuffer _ _ _ ih => intro v hv; simp [stmtMentionsVar_cropBuffer, ih v hv]
  | cropDim _ _ _ ih => intro v hv; simp [stmtMentionsVar_cropDim, ih v hv]
  | sliceBuffer _ _ _ ih => intro v hv; simp [stmtMentionsVar_sliceBuffer, ih v hv]
  | sliceDim _ _ _ ih => intro v hv; simp [stmtMentionsVar_sliceDim, ih v hv]
  | transpose _ _ ih => intro v hv; simp [stmtMentionsVar_transpose, ih v hv]

private theorem env_set_congr' {env₁ env₂ : Env} {sym : Var} {val : RuntimeVal} {v : Var}
    (h : v ≠ sym → env₁ v = env₂ v) : (env₁.set sym val) v = (env₂.set sym val) v := by
  by_cases hvs : v = sym
  · subst hvs; simp [Env.set_same]
  · rw [Env.set_ne _ _ hvs, Env.set_ne _ _ hvs]; exact h hvs

private theorem env_lookupBuf_eq_of {env₁ env₂ : Env} {v : Var} {b : BufferVal}
    (hEq : env₁ v = env₂ v) (hL : env₁.lookupBuf v = some b) : env₂.lookupBuf v = some b := by
  unfold Env.lookupBuf at hL ⊢; rwa [← hEq]

/-- Environment congruence for `PrefixEval` on pure-sequential statements. -/
theorem prefixEval_env_congr_mentions {rtEnv : RuntimeOpEnv} {target : Stmt} {envT : Env} {stT : RuntimeState}
    {s : Stmt} {env₁ env₂ : Env} {st : RuntimeState}
    (hPure : stmtIsPureSeq s = true)
    (hAg : ∀ v, stmtMentionsVar v s = true → env₁ v = env₂ v)
    (hP : PrefixEval rtEnv target envT stT s env₁ st) :
    ∃ envT', PrefixEval rtEnv target envT' stT s env₂ st ∧
      ∀ v, stmtMentionsVar v target = true → envT v = envT' v := by
  induction hP generalizing env₂ with
  | here => exact ⟨env₂, .here, hAg⟩
  | @block stmts pre s₀ post env st st₁ hEq hPre hSub ih =>
    subst hEq
    rw [stmtIsPureSeq_block, stmtListIsPureSeq_append, stmtListIsPureSeq, Bool.and_eq_true, Bool.and_eq_true] at hPure
    have hPre2 := evalStmts_env_congr_mentions hPure.1
      (fun v hv => hAg v (by rw [stmtMentionsVar_block]; exact stmtListMentionsVar_append_left v pre _ hv)) hPre
    obtain ⟨envT', hSub2, hAgT⟩ := ih hPure.2.1
      (fun v hv => hAg v (by rw [stmtMentionsVar_block]; exact stmtListMentionsVar_append_cons v pre s₀ post hv))
    exact ⟨envT', .block rfl hPre2 hSub2, hAgT⟩
  | @let_stmt lets body isCl isCo maxS env env₁' st st₁ hLets hSub ih =>
    rw [stmtIsPureSeq_let, Bool.and_eq_true] at hPure
    obtain ⟨env₂', hL2, hEq2⟩ := evalLetExprBindings_env_congr_full rtEnv.exprFns (fun _ => true) lets env env₂ st st₁ env₁'
      (fun v hv => hAg v (by rw [stmtMentionsVar_let]; simp [exprMentionsVarLets_imp_any v lets hv])) hLets
    have hAgBody : ∀ v, stmtMentionsVar v body = true → applyLetEnv lets env₁' isCl v = applyLetEnv lets env₂' isCl v := by
      intro v hv; cases isCl with
      | false => exact hEq2 v (Or.inr (hAg v (by simp [stmtMentionsVar_let, hv])))
      | true =>
        simp only [applyLetEnv, ↓reduceIte, Env.restrict]; split
        · rename_i hM; obtain ⟨p, hp, rfl⟩ := List.mem_map.mp hM
          exact hEq2 _ (Or.inl (List.any_eq_true.mpr ⟨p, hp, beq_self_eq_true _⟩))
        · rfl
    obtain ⟨envT', hSub2, hAgT⟩ := ih hPure.2 hAgBody
    exact ⟨envT', .let_stmt hL2 hSub2, hAgT⟩
  | @loop sym mwE bounds stepE? body env st st₁ st₂ st₃ st₄ mw step iv itPre cur itPost hMw hBnd hStp hIt hPre hSub ih =>
    rw [stmtIsPureSeq_loop] at hPure; simp_bool at hPure
    have hMw2 : evalIntExpr rtEnv.exprFns (fun _ => true) env₂ st mwE = .ok (mw, st₁) := by
      rw [← evalIntExpr_env_congr_mentions _ _ _ fun v hv => hAg v (by simp [stmtMentionsVar_loop, hv])]; exact hMw
    have hBnd2 : evalIntervalExpr rtEnv.exprFns (fun _ => true) env₂ st₁ bounds = .ok (iv, st₂) := by
      rw [← evalIntervalExpr_env_congr_mentions _ _ _ fun v hv => hAg v (by simp [stmtMentionsVar_loop, hv])]; exact hBnd
    have hStp2 : evalOptIntExpr rtEnv.exprFns (fun _ => true) env₂ st₂ stepE? 1 = .ok (step, st₃) := by
      rw [← evalOptIntExpr_env_congr_mentions _ _ _ 1 fun v hv =>
        hAg v (by rw [stmtMentionsVar_loop]; cases stepE? <;> simp at hv ⊢; exact Or.inl (Or.inr hv))]; exact hStp
    have hAgB : ∀ v, stmtMentionsVar v body = true → env v = env₂ v := fun v hv => hAg v (by simp [stmtMentionsVar_loop, hv])
    have hPre2 := evalLoopIters_env_congr_mentions hPure.2 hAgB hPre
    obtain ⟨envT', hSub2, hAgT⟩ := ih hPure.2 (fun v hv => env_set_congr' fun _ => hAgB v hv)
    exact ⟨envT', .loop hMw2 hBnd2 hStp2 hIt hPre2 hSub2, hAgT⟩
  | @allocate sym storage esE dimExprs body env st st₁ st₂ elemSize rawDims id buf hAlloc hEs hDs hGe hExt hAl hSub ih =>
    rw [stmtIsPureSeq_allocate] at hPure; simp_bool at hPure
    have hEs2 : evalIntExpr rtEnv.exprFns (fun _ => true) env₂ st esE = .ok (elemSize, st₁) := by
      rw [← evalIntExpr_env_congr_mentions _ _ _ fun v hv => hAg v (by simp [stmtMentionsVar_allocate, hv])]; exact hEs
    have hDs2 : evalDimExprs rtEnv.exprFns (fun _ => true) env₂ st₁ dimExprs 1 DimVal.unfolded = .ok (rawDims, st₂) := by
      rw [← evalDimExprs_env_congr_mentions _ _ _ 1 DimVal.unfolded fun v hv => hAg v (by simp [stmtMentionsVar_allocate, hv])]; exact hDs
    obtain ⟨envT', hSub2, hAgT⟩ := ih hPure.2 (fun v hv => env_set_congr' fun _ => hAg v (by simp [stmtMentionsVar_allocate, hv]))
    exact ⟨envT', .allocate hEs2 hDs2 hGe hExt hAl hSub2, hAgT⟩
  | @makeBuffer sym baseE? esE? dimExprs body env st st₁ st₂ st₃ elemSize baseVal? rawDims buf hEs hBase hDs hBld hVal hSub ih =>
    rw [stmtIsPureSeq_makeBuffer] at hPure; simp_bool at hPure
    have hEs2 : evalOptIntExpr rtEnv.exprFns (fun _ => true) env₂ st esE? 0 = .ok (elemSize, st₁) := by
      rw [← evalOptIntExpr_env_congr_mentions _ _ _ 0 fun v hv =>
        hAg v (by cases esE? with | none => cases hv | some _ => simp [stmtMentionsVar_makeBuffer, hv])]; exact hEs
    have hBase2 : match (generalizing := false) baseE? with
        | none => baseVal? = none ∧ st₂ = st₁
        | some be => ∃ bv, evalExpr rtEnv.exprFns (fun _ => true) env₂ st₁ be = .ok (bv, st₂) ∧ baseVal? = some bv := by
      cases baseE? with
      | none => exact hBase
      | some be =>
        rcases hBase with ⟨bv, hBv, hEq⟩
        exact ⟨bv, by rw [← evalExpr_env_congr_mentions _ _ be env env₂ st₁ fun v hv => hAg v (by simp [stmtMentionsVar_makeBuffer, hv])]; exact hBv, hEq⟩
    have hDs2 : evalDimExprs rtEnv.exprFns (fun _ => true) env₂ st₂ dimExprs 1 DimVal.unfolded = .ok (rawDims, st₃) := by
      rw [← evalDimExprs_env_congr_mentions _ _ _ 1 DimVal.unfolded fun v hv => hAg v (by simp [stmtMentionsVar_makeBuffer, hv])]; exact hDs
    obtain ⟨envT', hSub2, hAgT⟩ := ih hPure.2 (fun v hv => env_set_congr' fun _ => hAg v (by simp [stmtMentionsVar_makeBuffer, hv]))
    exact ⟨envT', .makeBuffer hEs2 hBase2 hDs2 hBld hVal hSub2, hAgT⟩
  | cloneBuffer hL _ ih =>
    obtain ⟨envT', hSub2, hAgT⟩ := ih hPure (fun v hv => env_set_congr' fun _ => hAg v (by simp [stmtMentionsVar_cloneBuffer, hv]))
    exact ⟨envT', .cloneBuffer (env_lookupBuf_eq_of (hAg _ (by simp [stmtMentionsVar_cloneBuffer])) hL) hSub2, hAgT⟩
  | cropBuffer hL hEv _ ih =>
    rw [stmtIsPureSeq_cropBuffer, Bool.and_eq_true] at hPure
    have hEv2 := (evalOptIntervalList_env_congr_mentions rtEnv.exprFns (fun _ => true) _
      (fun v hv => hAg v (by simp [stmtMentionsVar_cropBuffer, hv]))).symm.trans hEv
    obtain ⟨envT', hSub2, hAgT⟩ := ih hPure.2 (fun v hv => env_set_congr' fun _ => hAg v (by simp [stmtMentionsVar_cropBuffer, hv]))
    exact ⟨envT', .cropBuffer (env_lookupBuf_eq_of (hAg _ (by simp [stmtMentionsVar_cropBuffer])) hL) hEv2 hSub2, hAgT⟩
  | cropDim hL hEv _ ih =>
    rw [stmtIsPureSeq_cropDim, Bool.and_eq_true] at hPure
    have hEv2 := (evalIntervalExprWithDefault_env_congr_mentions rtEnv.exprFns (fun _ => true) _ _
      (fun v hv => hAg v (by simp [stmtMentionsVar_cropDim, hv]))).symm.trans hEv
    obtain ⟨envT', hSub2, hAgT⟩ := ih hPure.2 (fun v hv => env_set_congr' fun _ => hAg v (by simp [stmtMentionsVar_cropDim, hv]))
    exact ⟨envT', .cropDim (env_lookupBuf_eq_of (hAg _ (by simp [stmtMentionsVar_cropDim])) hL) hEv2 hSub2, hAgT⟩
  | sliceBuffer hL hEv _ ih =>
    rw [stmtIsPureSeq_sliceBuffer, Bool.and_eq_true] at hPure
    have hEv2 := (evalOptIntExprList_env_congr_mentions rtEnv.exprFns (fun _ => true) _ _ _ _
      (fun v hv => hAg v (by simp [stmtMentionsVar_sliceBuffer, hv]))).symm.trans hEv
    obtain ⟨envT', hSub2, hAgT⟩ := ih hPure.2 (fun v hv => env_set_congr' fun _ => hAg v (by simp [stmtMentionsVar_sliceBuffer, hv]))
    exact ⟨envT', .sliceBuffer (env_lookupBuf_eq_of (hAg _ (by simp [stmtMentionsVar_sliceBuffer])) hL) hEv2 hSub2, hAgT⟩
  | sliceDim hL hEv _ ih =>
    rw [stmtIsPureSeq_sliceDim, Bool.and_eq_true] at hPure
    have hEv2 := (evalIntExpr_env_congr_mentions rtEnv.exprFns (fun _ => true) _
      (fun v hv => hAg v (by simp [stmtMentionsVar_sliceDim, hv]))).symm.trans hEv
    obtain ⟨envT', hSub2, hAgT⟩ := ih hPure.2 (fun v hv => env_set_congr' fun _ => hAg v (by simp [stmtMentionsVar_sliceDim, hv]))
    exact ⟨envT', .sliceDim (env_lookupBuf_eq_of (hAg _ (by simp [stmtMentionsVar_sliceDim])) hL) hEv2 hSub2, hAgT⟩
  | transpose hL _ ih =>
    obtain ⟨envT', hSub2, hAgT⟩ := ih hPure (fun v hv => env_set_congr' fun _ => hAg v (by simp [stmtMentionsVar_transpose, hv]))
    exact ⟨envT', .transpose (env_lookupBuf_eq_of (hAg _ (by simp [stmtMentionsVar_transpose])) hL) hSub2, hAgT⟩
where
  stmtListMentionsVar_append_left (v : Var) : ∀ (xs ys : List Stmt),
      stmtListMentionsVar v xs = true → stmtListMentionsVar v (xs ++ ys) = true
    | [], _, h => by cases h
    | _ :: _, _, h => by
      simp only [List.cons_append, stmtListMentionsVar, Bool.or_eq_true] at h ⊢
      exact h.imp id (stmtListMentionsVar_append_left v _ _)

theorem prefixEval_preserves_envCoordMapInRange {rtEnv : RuntimeOpEnv} {target : Stmt} {envT : Env} {stT : RuntimeState}
    {s : Stmt} {env : Env} {st : RuntimeState}
    (hR : EnvCoordMapInRange env) (hP : PrefixEval rtEnv target envT stT s env st) :
    EnvCoordMapInRange envT := by
  induction hP with
  | here => exact hR
  | block _ _ _ ih => exact ih hR
  | @let_stmt lets _ isCl _ _ _ _ _ _ hL _ ih =>
    have hR1 := evalLetExprBindings_preserves_envCoordMapInRange _ _ lets _ _ _ _ hR hL
    exact ih (by unfold applyLetEnv; split; exact envCoordMapInRange_restrict hR1 _; exact hR1)
  | loop _ _ _ _ _ _ ih => exact ih (envCoordMapInRange_set_nonBuf hR _ fun _ h => by cases h)
  | @allocate sym storage _ _ _ _ _ _ st₂ elemSize rawDims _ buf _ _ _ _ _ hAl _ ih =>
    have hBR : BufCoordMapInRange buf := by
      have := bufCoordMapInRange_alloc st₂.heap (dropTrailingBroadcasts rawDims) elemSize storage
      rw [hAl] at this; exact this
    exact ih (envCoordMapInRange_set_buf hR sym hBR)
  | makeBuffer _ _ _ hBld _ _ ih => exact ih (envCoordMapInRange_set_buf hR _ (bufCoordMapInRange_makeBuffer hBld))
  | cloneBuffer hL _ ih => exact ih (envCoordMapInRange_set_buf hR _ (by simpa [BufferVal.clone] using envCoordMapInRange_lookupBuf hR hL))
  | cropBuffer hL _ _ ih => exact ih (envCoordMapInRange_set_buf hR _ (bufCoordMapInRange_cropBuffer (envCoordMapInRange_lookupBuf hR hL) _))
  | cropDim hL _ _ ih => exact ih (envCoordMapInRange_set_buf hR _ (bufCoordMapInRange_cropDim (envCoordMapInRange_lookupBuf hR hL) _ _ _))
  | sliceBuffer hL _ _ ih => exact ih (envCoordMapInRange_set_buf hR _ (bufCoordMapInRange_sliceBuffer (envCoordMapInRange_lookupBuf hR hL) _))
  | sliceDim hL _ _ ih => exact ih (envCoordMapInRange_set_buf hR _ (bufCoordMapInRange_sliceDim (envCoordMapInRange_lookupBuf hR hL) _ _))
  | transpose _ _ ih => exact ih (envCoordMapInRange_set_buf hR _ (bufCoordMapInRange_transpose _ _))

/-! #### Shared Pure-Expression State Preservation & `EnvIdsLt` -/

section PureStateHelpers

variable {fnEnv : PureExprEnv} {td : TaskId → Bool}

private theorem evalExpr_pure_st {env : Env} {st st' : RuntimeState} {e : Expr} {rv : RuntimeVal}
    (hp : isPureExpr e = true) (h : evalExpr fnEnv td env st e = .ok (rv, st')) : st' = st := by
  rw [evalExpr_eq_evalPureExpr hp] at h; peel_monad at h; rcases h with ⟨_, _, _, hS⟩; exact hS.symm

private theorem evalOptIntExpr_pure_st {env : Env} {st st' : RuntimeState} {e? : Option Expr} {d v : Int}
    (hp : isPureOptExpr e? = true) (h : evalOptIntExpr fnEnv td env st e? d = .ok (v, st')) : st' = st := by
  cases e? with
  | none => simp only [evalOptIntExpr, Except.ok.injEq, Prod.mk.injEq] at h; exact h.2.symm
  | some _ => exact ((evalIntExpr_ok_iff_evalPureInt_ok hp).mp h).2

private theorem evalIntervalExpr_pure_st {env : Env} {st st' : RuntimeState} {iv : IntervalExpr} {v : Interval}
    (hp : isPureIntervalExpr iv = true) (h : evalIntervalExpr fnEnv td env st iv = .ok (v, st')) : st' = st := by
  rcases iv with ⟨lo?, hi?⟩; cases lo? <;> cases hi? <;> simp only [evalIntervalExpr, bind, Except.bind] at h <;> try cases h
  rename_i eLo eHi; simp only [isPureIntervalExpr, isPureOptExpr, Bool.and_eq_true] at hp
  split_ok h : evalIntExpr fnEnv td env st eLo => ⟨_, s1⟩, h1
  have := ((evalIntExpr_ok_iff_evalPureInt_ok hp.1).mp h1).2; subst s1
  split_ok h : evalIntExpr fnEnv td env st eHi => ⟨_, s2⟩, h2
  have := ((evalIntExpr_ok_iff_evalPureInt_ok hp.2).mp h2).2; subst s2
  peel_monad at h; exact h.2.symm

private theorem evalIntervalExprWithDefault_pure_st {env : Env} {st st' : RuntimeState}
    {iv : IntervalExpr} {d v : Interval}
    (hp : isPureIntervalExpr iv = true) (h : evalIntervalExprWithDefault fnEnv td env st iv d = .ok (v, st')) : st' = st := by
  rcases iv with ⟨lo?, hi?⟩; simp only [isPureIntervalExpr, Bool.and_eq_true] at hp
  unfold evalIntervalExprWithDefault at h; simp only [bind, Except.bind] at h
  split_ok h : evalOptIntExpr fnEnv td env st lo? d.min => ⟨_, s1⟩, h1
  have := evalOptIntExpr_pure_st hp.1 h1; subst s1
  split_ok h : evalOptIntExpr fnEnv td env st hi? d.max => ⟨_, s2⟩, h2
  have := evalOptIntExpr_pure_st hp.2 h2; subst s2
  peel_monad at h; exact h.2.symm

private theorem evalOptIntervalExpr_pure_st {env : Env} {st st' : RuntimeState}
    {iv : IntervalExpr} {p : Option Int × Option Int}
    (hp : isPureIntervalExpr iv = true) (h : evalOptIntervalExpr fnEnv td env st iv = .ok (p, st')) : st' = st := by
  rcases iv with ⟨lo?, hi?⟩; simp only [isPureIntervalExpr, Bool.and_eq_true] at hp
  unfold evalOptIntervalExpr at h; simp only [bind, Except.bind] at h
  cases lo? with
  | none =>
    cases hi? with
    | none => peel_monad at h; exact h.2.symm
    | some eHi =>
      dsimp only at h; split_ok h : evalIntExpr fnEnv td env st eHi => ⟨_, s1⟩, h1
      have := ((evalIntExpr_ok_iff_evalPureInt_ok hp.2).mp h1).2; subst s1
      peel_monad at h; exact h.2.symm
  | some eLo =>
    dsimp only at h; split_ok h : evalIntExpr fnEnv td env st eLo => ⟨_, s1⟩, h1
    have := ((evalIntExpr_ok_iff_evalPureInt_ok hp.1).mp h1).2; subst s1
    cases hi? with
    | none => peel_monad at h; exact h.2.symm
    | some eHi =>
      dsimp only at h; split_ok h : evalIntExpr fnEnv td env st eHi => ⟨_, s2⟩, h2
      have := ((evalIntExpr_ok_iff_evalPureInt_ok hp.2).mp h2).2; subst s2
      peel_monad at h; exact h.2.symm

private theorem evalOptIntervalList_pure_st {env : Env} {st st' : RuntimeState}
    {bs : BoxExpr} {vs : List (Option Int × Option Int)}
    (hp : bs.all isPureIntervalExpr = true) (h : evalOptIntervalList fnEnv td env st bs = .ok (vs, st')) : st' = st := by
  unfold evalOptIntervalList at h
  suffices ∀ (xs : BoxExpr) (acc : List (Option Int × Option Int)) (s : RuntimeState),
      xs.all isPureIntervalExpr = true →
      xs.foldlM (fun (a, s0) iv => do let (p, s1) ← evalOptIntervalExpr fnEnv td env s0 iv; .ok (a ++ [p], s1)) (acc, s) = .ok (vs, st') →
      st' = s from this bs [] st hp h
  intro xs; induction xs with
  | nil => intro _ s _ h0; simp only [List.foldlM_nil, pure, Except.pure, Except.ok.injEq, Prod.mk.injEq] at h0; exact h0.2.symm
  | cons iv rest ih =>
    intro acc s hp0 h0; simp only [List.all_cons, Bool.and_eq_true] at hp0
    simp only [List.foldlM_cons, bind, Except.bind] at h0
    split_ok h0 : evalOptIntervalExpr fnEnv td env s iv => ⟨p, s1⟩, h1
    have := evalOptIntervalExpr_pure_st hp0.1 h1; subst s1; exact ih _ s hp0.2 h0

private theorem evalIntExprList_pure_st :
    ∀ {es : List Expr} {env : Env} {st st' : RuntimeState} {vs : List Int},
      isPureExprList es = true → evalIntExprList fnEnv td env st es = .ok (vs, st') → st' = st
  | [], _, _, _, _, _, h => by simp only [evalIntExprList, Except.ok.injEq, Prod.mk.injEq] at h; exact h.2.symm
  | e :: rest, env, st, st', vs, hp, h => by
    simp only [isPureExprList, Bool.and_eq_true] at hp
    simp only [evalIntExprList, bind, Except.bind] at h
    split_ok h : evalExpr fnEnv td env st e => ⟨rv, s1⟩, h1
    have := evalExpr_pure_st hp.1 h1; subst s1
    cases rv <;> simp at h
    split_ok h : evalIntExprList fnEnv td env st rest => ⟨vr, s2⟩, h2
    peel_monad at h; exact h.2.symm.trans (evalIntExprList_pure_st hp.2 h2)

private theorem evalDimExprs_pure_st {env : Env} {st st' : RuntimeState}
    {dims : List DimExpr} {ds df : Int} {vs : List DimVal}
    (hp : dims.all isPureDimExpr = true) (h : evalDimExprs fnEnv td env st dims ds df = .ok (vs, st')) : st' = st := by
  unfold evalDimExprs at h
  suffices ∀ (xs : List DimExpr) (acc : List DimVal) (s : RuntimeState), xs.all isPureDimExpr = true →
      xs.foldlM (fun (a, s0) d => do let (dv, s1) ← evalDimExpr fnEnv td env s0 d ds df; .ok (a ++ [dv], s1)) (acc, s) = .ok (vs, st') → st' = s from
    this dims [] st hp h
  intro xs; induction xs with
  | nil => intro _ s _ h0; simp only [List.foldlM_nil, pure, Except.pure, Except.ok.injEq, Prod.mk.injEq] at h0; exact h0.2.symm
  | cons d rest ih =>
    intro acc s hp0 h0; simp only [List.all_cons, Bool.and_eq_true] at hp0
    simp only [List.foldlM_cons, bind, Except.bind] at h0
    split_ok h0 : evalDimExpr fnEnv td env s d ds df => ⟨dv, s1⟩, hd
    have hS1 : s1 = s := by
      rcases d with ⟨b, str?, fl?⟩; simp only [isPureDimExpr, Bool.and_eq_true] at hp0
      unfold evalDimExpr at hd; simp only [bind, Except.bind] at hd
      split_ok hd : evalIntervalExpr fnEnv td env s b => ⟨_, sa⟩, ha
      have := evalIntervalExpr_pure_st hp0.1.1.1 ha; subst sa
      split_ok hd : evalOptIntExpr fnEnv td env s str? ds => ⟨_, sb⟩, hb
      have := evalOptIntExpr_pure_st hp0.1.1.2 hb; subst sb
      split_ok hd : evalOptIntExpr fnEnv td env s fl? df => ⟨_, sc⟩, hc
      have := evalOptIntExpr_pure_st hp0.1.2 hc; subst sc
      peel_monad at hd; exact hd.2.symm
    subst s1; exact ih _ s hp0.2 h0

private theorem evalLetExprBindings_pure_st :
    ∀ {ls : List (Var × Expr)} {env env' : Env} {st st' : RuntimeState},
      isPureExprLets ls = true → evalLetExprBindings fnEnv td env st ls = .ok (env', st') → st' = st
  | [], _, _, _, _, _, h => by simp only [evalLetExprBindings, Except.ok.injEq, Prod.mk.injEq] at h; exact h.2.symm
  | (w, e) :: rest, env, env', st, st', hp, h => by
    simp only [isPureExprLets, Bool.and_eq_true] at hp
    simp only [evalLetExprBindings, bind, Except.bind] at h
    split_ok h : evalExpr fnEnv td env st e => ⟨v, s1⟩, he
    have := evalExpr_pure_st hp.1 he; subst s1
    exact evalLetExprBindings_pure_st hp.2 h

private theorem evalSemPairs_pure_st (fn : Intrinsic) :
    ∀ {args : List (Option Expr)} {env : Env} {st st' : RuntimeState} {pairs : List (BufPtr × Int)},
      isPureExprOptList args = true → evalSemPairs fnEnv td env st fn args = .ok (pairs, st') → st' = st
  | [], _, _, _, _, _, h => by simp only [evalSemPairs, Except.ok.injEq, Prod.mk.injEq] at h; exact h.2.symm
  | some semE :: countE? :: rest, env, st, st', pairs, hp, h => by
    simp only [isPureExprOptList, Bool.and_eq_true] at hp
    simp only [evalSemPairs, bind, Except.bind] at h
    split_ok h : evalExpr fnEnv td env st semE => ⟨sv, s1⟩, h1
    have := evalExpr_pure_st hp.1 h1; subst s1
    cases sv with
    | ptr p? =>
      cases p? with
      | none => simp at h
      | some p =>
        cases countE? with
        | none =>
          simp only [isPureExprOptList] at hp
          dsimp only at h
          split_ok h : evalSemPairs fnEnv td env st fn rest => ⟨more, s3⟩, h3
          peel_monad at h; exact h.2.symm.trans (evalSemPairs_pure_st fn hp.2 h3)
        | some ce =>
          simp only [isPureExprOptList, Bool.and_eq_true] at hp
          dsimp only at h
          split_ok h : evalExpr fnEnv td env st ce => ⟨cv, s2⟩, h2
          have := evalExpr_pure_st hp.2.1 h2; subst s2
          cases cv with
          | int _ =>
            dsimp only at h
            split_ok h : evalSemPairs fnEnv td env st fn rest => ⟨more, s3⟩, h3
            peel_monad at h; exact h.2.symm.trans (evalSemPairs_pure_st fn hp.2.2 h3)
          | _ => simp at h
    | _ => simp at h
  | none :: _, _, _, _, _, _, h => by simp [evalSemPairs] at h
  | [some _], _, _, _, _, _, h => by simp [evalSemPairs] at h

theorem evalSyncCheck_heap_eq {env : Env} {st st' : RuntimeState} {e : Expr} {rv : RuntimeVal}
    (hSync : isSyncCheckExpr e = true) (hEv : evalExpr fnEnv td env st e = .ok (rv, st')) :
    st'.heap = st.heap := by
  unfold isSyncCheckExpr at hSync; simp_bool at hSync
  rcases hSync with hPure | hSem
  · exact congrArg RuntimeState.heap (evalExpr_pure_st hPure hEv)
  · cases e with
    | intrinsic fn args =>
      simp only [Bool.and_eq_true] at hSem
      cases fn <;> simp [isSemIntrinsic] at hSem
      · rcases args with _ | ⟨_ | semE, _ | ⟨cntE?, _ | _⟩⟩ <;> simp [evalExpr] at hEv
        simp only [isPureExprOptList, Bool.and_eq_true] at hSem
        simp only [bind, Except.bind] at hEv
        split_ok hEv : evalExpr fnEnv td env st semE => ⟨sv, s1⟩, h1
        have := evalExpr_pure_st hSem.1 h1; subst s1
        cases sv with
        | ptr p? =>
          cases p? with
          | none => simp at hEv
          | some p =>
            cases cntE? with
            | none => simp only [Except.ok.injEq, Prod.mk.injEq] at hEv; rw [← hEv.2]
            | some ce =>
              simp only [isPureExprOptList, Bool.and_eq_true] at hSem
              dsimp only at hEv
              split_ok hEv : evalExpr fnEnv td env st ce => ⟨cv, s2⟩, h2
              have := evalExpr_pure_st hSem.2.1 h2; subst s2
              cases cv with
              | int _ => simp only [Except.ok.injEq, Prod.mk.injEq] at hEv; rw [← hEv.2]
              | _ => simp at hEv
        | _ => simp at hEv
      · simp only [evalExpr, bind, Except.bind] at hEv
        split_ok hEv : evalSemPairs fnEnv td env st .semaphoreSignal args => ⟨pairs, s1⟩, h1
        have := evalSemPairs_pure_st .semaphoreSignal hSem h1; subst s1
        peel_monad at hEv; rw [← hEv.2]
      · simp only [evalExpr, bind, Except.bind] at hEv
        split_ok hEv : evalSemPairs fnEnv td env st .semaphoreWait args => ⟨pairs, s1⟩, h1
        have := evalSemPairs_pure_st .semaphoreWait hSem h1; subst s1
        split at hEv <;> simp at hEv; rw [← hEv.2]
    | _ => cases hSem

private theorem execCopyStmt_heap_len_eq {env : Env} {st st' : RuntimeState}
    {srcBuf dstBuf : BufferVal} {srcX : List Expr} {dstX : List Var} {padBuf? : Option BufferVal}
    (hPure : isPureExprList srcX = true)
    (hExec : execCopyStmt fnEnv td env st srcBuf srcX dstBuf dstX padBuf? = .ok st') :
    st'.heap.allocs.length = st.heap.allocs.length := by
  have hWrite : ∀ {h h' : Heap} {b : BufferVal} {c : Coord} {v : Val},
      h.writeBuf b c v = some h' → h'.allocs.length = h.allocs.length := by
    intro h h' b c v hw; unfold Heap.writeBuf at hw; split at hw
    · cases hw
    · cases hBk : b.backing with
      | none | const _ => simp [hBk] at hw
      | alloc id =>
        simp only [hBk] at hw; cases hG : h.get? id with
        | none => simp [hG] at hw
        | some a => simp only [hG] at hw; split at hw <;> [ (cases hw; simp); cases hw ]
  unfold execCopyStmt at hExec; dsimp only at hExec
  split at hExec
  · simp only [pure, Except.pure, Except.ok.injEq] at hExec; rw [← hExec]
  · let stepFn : RuntimeState → Coord → Except EvalError RuntimeState := fun curSt c => do
      let (sc, st₁) ← evalIntExprList fnEnv td (bindOutputCoords env dstX c) curSt srcX
      if (!srcBuf.isNull && srcBuf.containsCoord sc) = true then
        match st₁.heap.readBuf srcBuf sc with
        | some v => match st₁.heap.writeBuf dstBuf c v with | some h' => .ok { st₁ with heap := h' } | none => .error .outOfBounds
        | none => .error .outOfBounds
      else match padBuf? with
        | some padBuf =>
          if (!padBuf.isNull && padBuf.containsCoord c) = true then
            match st₁.heap.readBuf padBuf c with
            | some v => match st₁.heap.writeBuf dstBuf c v with | some h' => .ok { st₁ with heap := h' } | none => .error .outOfBounds
            | none => .error .outOfBounds
          else .error .outOfBounds
        | none => .ok st₁
    have hStepLen : ∀ (s s' : RuntimeState) (c : Coord), stepFn s c = .ok s' → s'.heap.allocs.length = s.heap.allocs.length := by
      intro s s' c hStep; simp only [stepFn, bind, Except.bind] at hStep
      split_ok hStep : evalIntExprList fnEnv td (bindOutputCoords env dstX c) s srcX => ⟨sc, s1⟩, hSc
      have := evalIntExprList_pure_st hPure hSc; subst s1
      split at hStep
      · cases hR : s.heap.readBuf srcBuf sc with
        | none => simp [hR] at hStep
        | some v =>
          simp only [hR] at hStep
          cases hW : s.heap.writeBuf dstBuf c v with
          | none => simp [hW] at hStep
          | some h' => simp only [hW, Except.ok.injEq] at hStep; rw [← hStep]; exact hWrite hW
      · cases padBuf? with
        | none => simp only [Except.ok.injEq] at hStep; rw [← hStep]
        | some pb =>
          simp only at hStep; split at hStep; swap; · cases hStep
          cases hR : s.heap.readBuf pb c with
          | none => simp [hR] at hStep
          | some v =>
            simp only [hR] at hStep
            cases hW : s.heap.writeBuf dstBuf c v with
            | none => simp [hW] at hStep
            | some h' => simp only [hW, Except.ok.injEq] at hStep; rw [← hStep]; exact hWrite hW
    suffices ∀ (cs : List Coord) (s : RuntimeState), cs.foldlM stepFn s = .ok st' → st'.heap.allocs.length = s.heap.allocs.length from
      this _ st hExec
    intro cs; induction cs with
    | nil => intro s h; simp only [List.foldlM_nil, pure, Except.pure, Except.ok.injEq] at h; rw [← h]
    | cons c rest ih =>
      intro s h; simp only [List.foldlM_cons, bind, Except.bind] at h
      cases h1 : stepFn s c with
      | error _ => simp [h1] at h
      | ok sNext => simp only [h1] at h; exact (ih sNext h).trans (hStepLen s sNext c h1)

end PureStateHelpers

/-- Every allocation ID referenced by any value in `env` is strictly below `n`. -/
def EnvIdsLt (n : Nat) (env : Env) : Prop :=
  ∀ v rv, env v = some rv → ∀ id, ValHasAllocId id rv → id.id < n

theorem envIdsLt_mono {m n : Nat} {env : Env} (hLe : m ≤ n) (h : EnvIdsLt m env) : EnvIdsLt n env :=
  fun v rv hv id hid => Nat.lt_of_lt_of_le (h v rv hv id hid) hLe

theorem envIdsLt_of_envInitOk {h : Heap} {env : Env} (hInit : EnvInitOk h env) :
    EnvIdsLt h.allocs.length env := by
  intro v rv hv id hid
  have hLive := (hInit v rv hv).1 id hid
  unfold Heap.isLive at hLive
  cases hG : h.get? id with
  | none => rw [hG] at hLive; cases hLive
  | some _ => exact (List.getElem?_eq_some_iff.mp hG).1

private theorem evalLoopIters_heap_len_le_aux {rtEnv : RuntimeOpEnv} {sym : Var} {body : Stmt} {env : Env}
    (ihBody : ∀ {i : Int} {st st' : RuntimeState},
      EvalStmt rtEnv (env.set sym (.int i)) st body (.ok st') → st.heap.allocs.length ≤ st'.heap.allocs.length) :
    ∀ {iters : List Int} {st st' : RuntimeState},
      EvalLoopIters rtEnv env st sym body iters (.ok st') → st.heap.allocs.length ≤ st'.heap.allocs.length
  | [], _, _, h => by cases h; exact le_rfl
  | _ :: _, _, _, h => by
    cases h with | cons_ok hIt hRest => exact Nat.le_trans (ihBody hIt) (evalLoopIters_heap_len_le_aux ihBody hRest)

private theorem evalStmt_rtEnvSpec_heap_len_le {opEnv : OpEnv} :
    ∀ {s : Stmt} {env : Env} {st st' : RuntimeState},
      stmtSyncWellFormed s = true →
      EvalStmt (rtEnvSpec opEnv) env st s (.ok st') → st.heap.allocs.length ≤ st'.heap.allocs.length := by
  suffices ∀ n,
      (∀ s, sizeOf s ≤ n → ∀ env st st', stmtSyncWellFormed s = true →
        EvalStmt (rtEnvSpec opEnv) env st s (.ok st') → st.heap.allocs.length ≤ st'.heap.allocs.length) ∧
      (∀ ss, sizeOf ss ≤ n → ∀ env st st', stmtListSyncWellFormed ss = true →
        EvalStmts (rtEnvSpec opEnv) env st ss (.ok st') → st.heap.allocs.length ≤ st'.heap.allocs.length) by
    intro s env st st' hWf hEv; exact (this (sizeOf s)).1 s le_rfl env st st' hWf hEv
  intro n; induction n using Nat.strong_induction_on with
  | ind n ih =>
    constructor
    · intro s hle env st st' hWf hEv
      generalize hOut : EvalOutcome.ok st' = out at hEv
      cases hEv with
      | nop => cases hOut; exact le_rfl
      | call_ok _ _ hSc hOp hCb =>
        cases hOut
        have hS1 := evalIntExprList_pure_st hWf hSc; subst hS1
        simp only [rtEnvSpec, Option.map_eq_some_iff] at hOp; rcases hOp with ⟨opSpec, _, rfl⟩
        unfold cbSpec at hCb; dsimp only at hCb; split at hCb
        · cases hCb; exact Nat.le_of_eq (applySpecWrites_length ..).symm
        · cases hCb
      | copy_ok _ _ _ hCopy => cases hOut; exact Nat.le_of_eq (execCopyStmt_heap_len_eq hWf hCopy).symm
      | let_stmt hL hB =>
        cases hOut; simp only [stmtSyncWellFormed, Bool.and_eq_true] at hWf
        have hS1 := evalLetExprBindings_pure_st hWf.1 hL; subst hS1
        exact (ih _ (by simp at hle; omega)).1 _ le_rfl _ _ _ hWf.2 hB
      | block hBs => cases hOut; exact (ih _ (by simp at hle; omega)).2 _ le_rfl _ _ _ hWf hBs
      | loop hMw hBnd hStp _ hL =>
        cases hOut; simp only [stmtSyncWellFormed, Bool.and_eq_true] at hWf
        have := ((evalIntExpr_ok_iff_evalPureInt_ok hWf.1.1.1).mp hMw).2; subst this
        have := evalIntervalExpr_pure_st hWf.1.1.2 hBnd; subst this
        have := evalOptIntExpr_pure_st hWf.1.2 hStp; subst this
        exact evalLoopIters_heap_len_le_aux (fun hIt => (ih _ (by simp at hle; omega)).1 _ le_rfl _ _ _ hWf.2 hIt) hL
      | allocate_fail => cases hOut
      | @allocate_ok _ _ st₁ st₂ _ _ _ _ _ _ _ _ _ _ outB hEs hDs _ _ hAl hB =>
        cases outB with
        | failed _ _ => simp [EvalOutcome.freeOnExit] at hOut
        | ok stB =>
          simp only [EvalOutcome.freeOnExit, EvalOutcome.ok.injEq] at hOut; subst st'
          simp only [stmtSyncWellFormed, Bool.and_eq_true] at hWf
          have := ((evalIntExpr_ok_iff_evalPureInt_ok hWf.1.1).mp hEs).2; subst st₁
          have := evalDimExprs_pure_st hWf.1.2 hDs; subst st₂
          have hStep := (ih _ (by simp at hle; omega)).1 _ le_rfl _ _ _ hWf.2 hB
          unfold Heap.alloc at hAl; simp only [Prod.mk.injEq] at hAl; rcases hAl with ⟨rfl, rfl, rfl⟩
          simp only [heap_freeIfAlive_length, List.length_append, List.length_singleton] at hStep ⊢; omega
      | makeBuffer_fail => cases hOut
      | @makeBuffer_ok _ _ st₁ st₂ st₃ _ baseE? _ _ _ _ _ _ _ _ hEs hBase hDs _ _ hB =>
        cases hOut; simp only [stmtSyncWellFormed, Bool.and_eq_true] at hWf
        have := evalOptIntExpr_pure_st hWf.1.1.2 hEs; subst st₁
        have hS2 : st₂ = st := by
          cases baseE? with
          | none => exact hBase.2
          | some _ => rcases hBase with ⟨_, hEv, _⟩; exact evalExpr_pure_st hWf.1.1.1 hEv
        subst st₂; have := evalDimExprs_pure_st hWf.1.2 hDs; subst st₃
        exact (ih _ (by simp at hle; omega)).1 _ le_rfl _ _ _ hWf.2 hB
      | cloneBuffer hL hB => cases hOut; rename_i b _; exact (ih (sizeOf b) (by simp only [Stmt.cloneBuffer.sizeOf_spec] at hle; omega)).1 b le_rfl _ _ _ hWf hB
      | cropBuffer _ hEv hB =>
        cases hOut; simp only [stmtSyncWellFormed, Bool.and_eq_true] at hWf
        have := evalOptIntervalList_pure_st hWf.1 hEv; subst this
        exact (ih _ (by simp at hle; omega)).1 _ le_rfl _ _ _ hWf.2 hB
      | cropDim _ hEv hB =>
        cases hOut; simp only [stmtSyncWellFormed, Bool.and_eq_true] at hWf
        have := evalIntervalExprWithDefault_pure_st hWf.1 hEv; subst this
        exact (ih _ (by simp at hle; omega)).1 _ le_rfl _ _ _ hWf.2 hB
      | sliceBuffer _ hEv hB =>
        cases hOut; simp only [stmtSyncWellFormed, Bool.and_eq_true] at hWf
        have := ((evalOptIntExprList_of_pure_ok_iff hWf.1).mp hEv).2; subst this
        exact (ih _ (by simp at hle; omega)).1 _ le_rfl _ _ _ hWf.2 hB
      | sliceDim _ hEv hB =>
        cases hOut; simp only [stmtSyncWellFormed, Bool.and_eq_true] at hWf
        have := ((evalIntExpr_ok_iff_evalPureInt_ok hWf.1).mp hEv).2; subst this
        exact (ih _ (by simp at hle; omega)).1 _ le_rfl _ _ _ hWf.2 hB
      | transpose hL hB => cases hOut; rename_i b _; exact (ih (sizeOf b) (by simp only [Stmt.transpose.sizeOf_spec] at hle; omega)).1 b le_rfl _ _ _ hWf hB
      | async_seq _ _ => simp [stmtSyncWellFormed] at hWf
      | check_pass hEv _ => cases hOut; exact Nat.le_of_eq (congrArg (fun h => h.allocs.length) (evalSyncCheck_heap_eq hWf hEv).symm)
      | check_fail => cases hOut
      | call_fail => cases hOut
    · intro ss hle env st st' hWf hEv
      cases hEv with
      | nil => exact le_rfl
      | cons_ok h1 h2 =>
        simp only [stmtListSyncWellFormed, Bool.and_eq_true] at hWf
        exact Nat.le_trans
          ((ih _ (by simp at hle; omega)).1 _ le_rfl _ _ _ hWf.1 h1)
          ((ih _ (by simp at hle; omega)).2 _ le_rfl _ _ _ hWf.2 h2)

private theorem evalStmts_rtEnvSpec_heap_len_le {opEnv : OpEnv} :
    ∀ {ss : List Stmt} {env : Env} {st st' : RuntimeState},
      stmtListSyncWellFormed ss = true →
      EvalStmts (rtEnvSpec opEnv) env st ss (.ok st') → st.heap.allocs.length ≤ st'.heap.allocs.length
  | [], _, _, _, _, h => by cases h; exact le_rfl
  | _ :: _, _, _, _, hWf, h => by
    simp only [stmtListSyncWellFormed, Bool.and_eq_true] at hWf
    cases h with | cons_ok h1 h2 =>
      exact Nat.le_trans (evalStmt_rtEnvSpec_heap_len_le hWf.1 h1) (evalStmts_rtEnvSpec_heap_len_le hWf.2 h2)

/-- `PrefixEval` on a sync-well-formed statement preserves `EnvIdsLt` and monotonically grows `heap.allocs.length`. -/
theorem prefixEval_preserves_envIdsLt {opEnv : OpEnv} {target : Stmt} {envT : Env} {stT : RuntimeState}
    {s : Stmt} {env : Env} {st : RuntimeState}
    (hWf : stmtSyncWellFormed s = true) (hIds : EnvIdsLt st.heap.allocs.length env)
    (hP : PrefixEval (rtEnvSpec opEnv) target envT stT s env st) :
    EnvIdsLt stT.heap.allocs.length envT ∧ st.heap.allocs.length ≤ stT.heap.allocs.length := by
  have hSetBuf : ∀ {n : Nat} {e : Env} {sym : Var} {b : BufferVal},
      EnvIdsLt n e → (∀ id, b.backing = .alloc id → id.id < n) → EnvIdsLt n (e.set sym (.buf b)) := by
    intro n e sym b hE hB v rv hv id hid
    by_cases hvs : v = sym
    · subst v; rw [Env.set_same, Option.some.injEq] at hv; subst rv; exact hB id hid
    · rw [Env.set_ne _ _ hvs] at hv; exact hE v rv hv id hid
  have hSetView : ∀ {n : Nat} {e : Env} {sym src : Var} {srcBuf b : BufferVal},
      EnvIdsLt n e → e.lookupBuf src = some srcBuf → (b.backing = srcBuf.backing ∨ b.backing = .none) →
      EnvIdsLt n (e.set sym (.buf b)) := fun {_ e _ src srcBuf _} hE hL hBk =>
    hSetBuf hE fun id hid => hE src (.buf srcBuf) (env_eq_some_buf_of_lookupBuf hL) id
      (hBk.elim (·.symm.trans hid) fun hN => by rw [hN] at hid; cases hid)
  induction hP with
  | here => exact ⟨hIds, le_rfl⟩
  | @block _ pre s₀ post _ _ _ hEq hPre _ ih =>
    subst hEq; rw [stmtSyncWellFormed, stmtListSyncWellFormed_iff] at hWf
    have hPreWf : stmtListSyncWellFormed pre = true := stmtListSyncWellFormed_iff.mpr fun x hx => hWf x (by simp [hx])
    have hLen := evalStmts_rtEnvSpec_heap_len_le hPreWf hPre
    obtain ⟨h1, h2⟩ := ih (hWf s₀ (by simp)) (envIdsLt_mono hLen hIds)
    exact ⟨h1, Nat.le_trans hLen h2⟩
  | @let_stmt lets _ isCl _ _ env env₁ st st₁ hL _ ih =>
    simp only [stmtSyncWellFormed, Bool.and_eq_true] at hWf
    have hS1 := evalLetExprBindings_pure_st hWf.1 hL; subst st₁
    have hIds1 : EnvIdsLt st.heap.allocs.length env₁ := fun v rv hv id hid => by
      by_contra hGe; simp only [Nat.not_lt] at hGe
      rcases evalLetExprBindings_noAllocId _ _ id lets env st env₁ st hWf.1
        (fun u rvu hu _ hId => Nat.not_lt.mpr hGe (hIds u rvu hu id hId)) hL v rv hv with hNo | ⟨_, hOld⟩
      · exact hNo hid
      · exact Nat.not_lt.mpr hGe (hIds v rv hOld id hid)
    have hIds2 : EnvIdsLt st.heap.allocs.length (applyLetEnv lets env₁ isCl) := fun v rv hv id hid => by
      unfold applyLetEnv at hv; split at hv
      · unfold Env.restrict at hv; split at hv; exact hIds1 v rv hv id hid; cases hv
      · exact hIds1 v rv hv id hid
    exact ih hWf.2 hIds2
  | @loop symL _ _ _ _ env st st₁ st₂ st₃ st₄ _ _ _ _ cur _ hMw hBnd hStp _ hPre _ ih =>
    simp only [stmtSyncWellFormed, Bool.and_eq_true] at hWf
    have := ((evalIntExpr_ok_iff_evalPureInt_ok hWf.1.1.1).mp hMw).2; subst st₁
    have := evalIntervalExpr_pure_st hWf.1.1.2 hBnd; subst st₂
    have := evalOptIntExpr_pure_st hWf.1.2 hStp; subst st₃
    have hPreLen : st.heap.allocs.length ≤ st₄.heap.allocs.length :=
      evalLoopIters_heap_len_le_aux (fun hIt => evalStmt_rtEnvSpec_heap_len_le hWf.2 hIt) hPre
    have hIds' : EnvIdsLt st₄.heap.allocs.length (env.set symL (.int cur)) := fun v rv hv id hid => by
      by_cases hvs : v = symL
      · subst hvs; rw [Env.set_same, Option.some.injEq] at hv; subst rv; cases hid
      · rw [Env.set_ne _ _ hvs] at hv; exact envIdsLt_mono hPreLen hIds v rv hv id hid
    obtain ⟨h1, h2⟩ := ih hWf.2 hIds'
    exact ⟨h1, Nat.le_trans hPreLen h2⟩
  | @allocate sym storage _ _ _ env st st₁ st₂ elemSize rawDims id buf hAlloc hEs hDs _ _ hAl _ ih =>
    simp only [stmtSyncWellFormed, Bool.and_eq_true] at hWf
    have := ((evalIntExpr_ok_iff_evalPureInt_ok hWf.1.1).mp hEs).2; subst st₁
    have := evalDimExprs_pure_st hWf.1.2 hDs; subst st₂
    unfold Heap.alloc at hAl; simp only [Prod.mk.injEq] at hAl; rcases hAl with ⟨rfl, rfl, rfl⟩
    have hLen1 : st.heap.allocs.length ≤ ({ st with heap := ⟨st.heap.allocs ++ [Alloc.empty (dropTrailingBroadcasts rawDims) elemSize storage]⟩ } : RuntimeState).heap.allocs.length := by simp
    obtain ⟨h1, h2⟩ := ih hWf.2 (hSetBuf (envIdsLt_mono hLen1 hIds) fun id' hBk => by cases hBk; simp)
    exact ⟨h1, Nat.le_trans hLen1 h2⟩
  | @makeBuffer sym baseE? _ _ _ env st st₁ st₂ st₃ _ _ _ buf hEs hBase hDs hBld _ _ ih =>
    simp only [stmtSyncWellFormed, Bool.and_eq_true] at hWf
    have := evalOptIntExpr_pure_st hWf.1.1.2 hEs; subst st₁
    have hS2 : st₂ = st := by
      cases baseE? with
      | none => exact hBase.2
      | some _ => rcases hBase with ⟨_, hEv, _⟩; exact evalExpr_pure_st hWf.1.1.1 hEv
    subst st₂; have := evalDimExprs_pure_st hWf.1.2 hDs; subst st₃
    have hBufLt : ∀ id, buf.backing = .alloc id → id.id < st.heap.allocs.length := fun id hBk => by
      by_contra hGe; simp only [Nat.not_lt] at hGe
      rcases backing_of_makeBuffer hBld with hN | ⟨p, hp, hEqB⟩
      · rw [hN] at hBk; cases hBk
      · cases baseE? with
        | none => rw [hBase.1] at hp; cases hp
        | some be =>
          rcases hBase with ⟨bv, hBv, hEq⟩; rw [hEq, Option.some.injEq] at hp; subst bv
          exact evalExpr_noAllocId _ _ id be env st st (.ptr (some p)) hWf.1.1.1
            (fun u rvu hu _ hId => Nat.not_lt.mpr hGe (hIds u rvu hu id hId)) hBv (hEqB.symm.trans hBk)
    exact ih hWf.2 (hSetBuf hIds hBufLt)
  | cloneBuffer hL _ ih => exact ih hWf (hSetView hIds hL (Or.inl rfl))
  | cropBuffer hL hEv _ ih =>
    simp only [stmtSyncWellFormed, Bool.and_eq_true] at hWf
    have := evalOptIntervalList_pure_st hWf.1 hEv; subst this
    exact ih hWf.2 (hSetView hIds hL (backing_of_cropBuffer _ _))
  | cropDim hL hEv _ ih =>
    simp only [stmtSyncWellFormed, Bool.and_eq_true] at hWf
    have := evalIntervalExprWithDefault_pure_st hWf.1 hEv; subst this
    exact ih hWf.2 (hSetView hIds hL (backing_of_cropDim _ _ _ _))
  | sliceBuffer hL hEv _ ih =>
    simp only [stmtSyncWellFormed, Bool.and_eq_true] at hWf
    have := ((evalOptIntExprList_of_pure_ok_iff hWf.1).mp hEv).2; subst this
    exact ih hWf.2 (hSetView hIds hL (backing_of_sliceBuffer _ _))
  | sliceDim hL hEv _ ih =>
    simp only [stmtSyncWellFormed, Bool.and_eq_true] at hWf
    have := ((evalIntExpr_ok_iff_evalPureInt_ok hWf.1).mp hEv).2; subst this
    exact ih hWf.2 (hSetView hIds hL (backing_of_sliceDim _ _ _))
  | transpose hL _ ih => exact ih hWf (hSetView hIds hL (Or.inl rfl))

theorem evalStmts_append_inv {rtEnv : RuntimeOpEnv} {env : Env} :
    ∀ {xs ys : List Stmt} {st st₂ : RuntimeState},
      EvalStmts rtEnv env st (xs ++ ys) (.ok st₂) →
      ∃ st₁, EvalStmts rtEnv env st xs (.ok st₁) ∧ EvalStmts rtEnv env st₁ ys (.ok st₂)
  | [], _, st, _, h => ⟨st, .nil _ _, h⟩
  | _ :: _, _, _, _, h => by
    cases h with | cons_ok h1 h2 =>
      obtain ⟨st₁, hX, hY⟩ := evalStmts_append_inv h2
      exact ⟨st₁, .cons_ok h1 hX, hY⟩

/-- Invert `PrefixEval` on `Stmt.mkBlock xs` when `target` is neither `.nop` nor `.block`. -/
theorem prefixEval_mkBlock {rtEnv : RuntimeOpEnv} {target : Stmt} {envT : Env} {stT : RuntimeState}
    {xs : List Stmt} {env : Env} {st : RuntimeState}
    (hNotNop : target ≠ .nop) (hNotBlock : ∀ ys, target ≠ .block ys)
    (hP : PrefixEval rtEnv target envT stT (Stmt.mkBlock xs) env st) :
    ∃ pre s post st₁, xs = pre ++ s :: post ∧
      EvalStmts rtEnv env st pre (.ok st₁) ∧
      PrefixEval rtEnv target envT stT s env st₁ := by
  let flat := xs.flatMap fun
    | .nop => []
    | .block ys => ys
    | s => [s]
  have hFlat : ∃ preF sF postF st₁, flat = preF ++ sF :: postF ∧
      EvalStmts rtEnv env st preF (.ok st₁) ∧ PrefixEval rtEnv target envT stT sF env st₁ := by
    unfold Stmt.mkBlock at hP
    change PrefixEval rtEnv target envT stT (match flat with | [] => .nop | [s] => s | ys => .block ys) env st at hP
    cases hF : flat with
    | nil => rw [hF] at hP; cases hP; exact absurd rfl hNotNop
    | cons a rs =>
      cases rs with
      | nil => rw [hF] at hP; exact ⟨[], a, [], st, rfl, .nil _ _, hP⟩
      | cons b bs =>
        rw [hF] at hP; cases hP with
        | here => exact absurd rfl (hNotBlock _)
        | block hEq hPre hSub => exact ⟨_, _, _, _, hEq, hPre, hSub⟩
  clear hP; rcases hFlat with ⟨preF, sF, postF, st₁, hEq, hPre, hSub⟩
  suffices ∀ (zs : List Stmt) (preF postF : List Stmt) (st st₁ : RuntimeState),
      (zs.flatMap fun | .nop => [] | .block ys => ys | s => [s]) = preF ++ sF :: postF →
      EvalStmts rtEnv env st preF (.ok st₁) → PrefixEval rtEnv target envT stT sF env st₁ →
      ∃ pre s post stX, zs = pre ++ s :: post ∧ EvalStmts rtEnv env st pre (.ok stX) ∧
        PrefixEval rtEnv target envT stT s env stX from
    this xs preF postF st st₁ hEq hPre hSub
  intro zs; induction zs with
  | nil => intro preF _ _ _ h; cases preF <;> simp at h
  | cons x rest ih =>
    intro preF postF st st₁ hEq hPre hSub
    cases x with
    | nop =>
      simp only [List.flatMap_cons, List.nil_append] at hEq
      obtain ⟨pre, s, post, stX, rfl, hP0, hS0⟩ := ih preF postF st st₁ hEq hPre hSub
      exact ⟨.nop :: pre, s, post, stX, rfl, .cons_ok (.nop _ _) hP0, hS0⟩
    | block ys =>
      simp only [List.flatMap_cons] at hEq
      rcases List.append_eq_append_iff.mp hEq with ⟨t, rfl, hRestEq⟩ | ⟨t, hYsEq, hTail⟩
      · obtain ⟨stY, hYs, hT⟩ := evalStmts_append_inv hPre
        obtain ⟨pre, s, post, stX, rfl, hP0, hS0⟩ := ih t postF stY st₁ hRestEq hT hSub
        exact ⟨.block ys :: pre, s, post, stX, rfl, .cons_ok (.block hYs) hP0, hS0⟩
      · cases t with
        | nil =>
          simp only [List.append_nil, List.nil_append] at hYsEq hTail; subst ys
          obtain ⟨pre, s, post, stX, rfl, hP0, hS0⟩ := ih [] postF st₁ st₁ hTail.symm (.nil _ _) hSub
          exact ⟨.block preF :: pre, s, post, stX, rfl, .cons_ok (.block hPre) hP0, hS0⟩
        | cons hd tl =>
          simp only [List.cons_append, List.cons.injEq] at hTail; rcases hTail with ⟨rfl, _⟩
          exact ⟨[], .block ys, rest, st, rfl, .nil _ _, .block hYsEq hPre hSub⟩
    | _ =>
      simp only [List.flatMap_cons, List.singleton_append] at hEq
      cases preF with
      | nil =>
        simp only [List.nil_append, List.cons.injEq] at hEq; rcases hEq with ⟨rfl, rfl⟩
        cases hPre; exact ⟨[], _, rest, st, rfl, .nil _ _, hSub⟩
      | cons hd preRest =>
        simp only [List.cons_append, List.cons.injEq] at hEq; rcases hEq with ⟨rfl, hRestEq⟩
        cases hPre with | cons_ok hX hPreRest =>
          obtain ⟨pre, s, post, stX, rfl, hP0, hS0⟩ := ih preRest postF _ st₁ hRestEq hPreRest hSub
          exact ⟨_ :: pre, s, post, stX, rfl, .cons_ok hX hP0, hS0⟩

/-! ### Section 3: Unwinding `implementCopies` -/

theorem prefixEval_lowerCopyStmt_ne_par {rtEnv : RuntimeOpEnv}
    {sym : Var} {mwE : Expr} {bounds : IntervalExpr} {stepE? : Option Expr} {bodyT : Stmt}
    {envT : Env} {stT : RuntimeState}
    (hMwNe : mwE ≠ Stmt.loopSerial) :
    ∀ (dstX : List Var) (copyOp : Option CopyOpId) (src : Var) (srcX : List Expr) (dst : Var)
      (pad? : Option Var) (nxt : Nat) (env : Env) (st : RuntimeState),
      PrefixEval rtEnv (.loop sym mwE bounds stepE? bodyT) envT stT
        (lowerCopyStmt copyOp src srcX dst dstX pad? nxt).1 env st → False
  | [], copyOp, src, srcX, dst, pad?, nxt, env, st, hP => by
    rw [lowerCopyStmt.eq_def] at hP; split at hP <;> cases hP
  | d0 :: restX, copyOp, src, srcX, dst, pad?, nxt, env, st, hP => by
    rw [lowerCopyStmt.eq_def] at hP
    split at hP; · cases hP
    dsimp only at hP; split at hP; · cases hP
    cases pad? with
    | none =>
      cases hP with | cloneBuffer _ hL =>
        cases hL with
        | here => exact hMwNe rfl
        | loop _ _ _ _ _ hS =>
          cases hS with | sliceDim _ _ hRec =>
            exact prefixEval_lowerCopyStmt_ne_par hMwNe restX copyOp ⟨nxt⟩ srcX ⟨nxt + 1⟩ none (nxt + 2) _ _ hRec
    | some _ =>
      cases hP with | cloneBuffer _ hC2 =>
        cases hC2 with | cloneBuffer _ hL =>
          cases hL with
          | here => exact hMwNe rfl
          | loop _ _ _ _ _ hS1 =>
            cases hS1 with | sliceDim _ _ hS2 =>
              cases hS2 with | sliceDim _ _ hRec =>
                exact prefixEval_lowerCopyStmt_ne_par hMwNe restX copyOp ⟨nxt⟩ srcX ⟨nxt + 1⟩ (some ⟨nxt + 3⟩) (nxt + 4) _ _ hRec

private theorem evalLoopIters_implementCopiesAux_mp {rtEnv : RuntimeOpEnv}
    {sym : Var} {body : Stmt} {nxt : Nat} {env : Env}
    (hR : EnvCoordMapInRange env) (hBnd : stmtMaxVarId body < nxt) :
    ∀ {iters : List Int} {st st' : RuntimeState},
      EvalLoopIters rtEnv env st sym (implementCopiesAux body nxt).1 iters (.ok st') →
      EvalLoopIters rtEnv env st sym body iters (.ok st')
  | [], _, _, h => by cases h; exact .nil _ _ _ _
  | _ :: _, _, _, h => by
    cases h with | cons_ok hIt hRest =>
      exact .cons_ok ((implementCopiesAux_iff body nxt _ _ _ (envCoordMapInRange_set_nonBuf hR sym fun _ h => by cases h) hBnd).mp hIt)
        (evalLoopIters_implementCopiesAux_mp hR hBnd hRest)

private theorem implementCopiesListAux_split :
    ∀ (ss : List Stmt) (nxt : Nat) (pre' : List Stmt) (s' : Stmt) (post' : List Stmt),
      (implementCopiesListAux ss nxt).1 = pre' ++ s' :: post' →
      ∃ pre s post nxtS, ss = pre ++ s :: post ∧
        pre' = (implementCopiesListAux pre nxt).1 ∧
        nxtS = (implementCopiesListAux pre nxt).2 ∧
        s' = (implementCopiesAux s nxtS).1
  | [], _, pre', _, _, h => by cases pre' <;> simp [implementCopiesListAux] at h
  | x :: xs, nxt, pre', s', post', h => by
    simp only [implementCopiesListAux] at h
    cases pre' with
    | nil =>
      simp only [List.nil_append, List.cons.injEq] at h
      exact ⟨[], x, xs, nxt, rfl, rfl, rfl, h.1.symm⟩
    | cons y preRest =>
      simp only [List.cons_append, List.cons.injEq] at h
      obtain ⟨pre, s, post, nxtS, rfl, hPre, hNxt, hS⟩ := implementCopiesListAux_split xs (implementCopiesAux x nxt).2 preRest s' post' h.2
      exact ⟨x :: pre, s, post, nxtS, rfl, by simp [implementCopiesListAux, h.1, hPre], by simp [implementCopiesListAux, hNxt], hS⟩

private theorem stmtListMaxVarId_append_cons (pre : List Stmt) (s : Stmt) (post : List Stmt) :
    stmtListMaxVarId pre ≤ stmtListMaxVarId (pre ++ s :: post) ∧
    stmtMaxVarId s ≤ stmtListMaxVarId (pre ++ s :: post) := by
  induction pre with
  | nil => simp [stmtListMaxVarId]
  | cons x rest ih =>
    simp only [List.cons_append, stmtListMaxVarId]
    exact ⟨Nat.max_le.mpr ⟨Nat.le_max_left _ _, Nat.le_trans ih.1 (Nat.le_max_right _ _)⟩,
           Nat.le_trans ih.2 (Nat.le_max_right _ _)⟩

/-- Unwind `PrefixEval` through `implementCopiesAux` for any non-serial loop target. -/
theorem prefixEval_implementCopiesAux_parLoop {rtEnv : RuntimeOpEnv}
    {sym : Var} {mwE : Expr} {bounds : IntervalExpr} {stepE? : Option Expr} {bodyT : Stmt}
    {envT : Env} {stT : RuntimeState}
    (hMwNe : mwE ≠ Stmt.loopSerial) :
    ∀ (s : Stmt) (nxt : Nat) (env : Env) (st : RuntimeState),
      EnvCoordMapInRange env → stmtMaxVarId s < nxt →
      PrefixEval rtEnv (.loop sym mwE bounds stepE? bodyT) envT stT (implementCopiesAux s nxt).1 env st →
      ∃ (rawBody : Stmt) (nxtB : Nat),
        bodyT = (implementCopiesAux rawBody nxtB).1 ∧
        stmtMaxVarId rawBody < nxtB ∧
        PrefixEval rtEnv (.loop sym mwE bounds stepE? rawBody) envT stT s env st := by
  suffices ∀ n (s : Stmt), sizeOf s ≤ n → ∀ nxt env st,
      EnvCoordMapInRange env → stmtMaxVarId s < nxt →
      PrefixEval rtEnv (.loop sym mwE bounds stepE? bodyT) envT stT (implementCopiesAux s nxt).1 env st →
      ∃ rawBody nxtB, bodyT = (implementCopiesAux rawBody nxtB).1 ∧ stmtMaxVarId rawBody < nxtB ∧
        PrefixEval rtEnv (.loop sym mwE bounds stepE? rawBody) envT stT s env st from
    fun s => this (sizeOf s) s le_rfl
  intro n; induction n using Nat.strong_induction_on with
  | ind n ih =>
    intro s hle nxt env st hR hLt hP
    match s with
    | .nop | .callStmt .. | .check _ | .async .. => cases hP
    | .copyStmt copyOp src srcX dst dstX pad? =>
      exact False.elim (prefixEval_lowerCopyStmt_ne_par hMwNe dstX copyOp src srcX dst pad? nxt env st hP)
    | .block ss =>
      cases hP with | block hEq hPre hSub =>
        obtain ⟨pre, s₀, post, nxtS, rfl, rfl, rfl, rfl⟩ := implementCopiesListAux_split ss nxt _ _ _ hEq
        have ⟨hPreLe, hS0Le⟩ := stmtListMaxVarId_append_cons pre s₀ post
        have hPreLt : stmtListMaxVarId pre < nxt := Nat.lt_of_le_of_lt hPreLe hLt
        have hS0Lt : stmtMaxVarId s₀ < (implementCopiesListAux pre nxt).2 :=
          Nat.lt_of_le_of_lt hS0Le (Nat.lt_of_lt_of_le hLt (implementCopiesListAux_nxt_ge pre nxt))
        have hPreOrig := (implementCopiesListAux_iff pre nxt env st _ hR hPreLt).mp hPre
        have hSz : sizeOf s₀ < n := by
          have := List.sizeOf_lt_of_mem (a := s₀) (as := pre ++ s₀ :: post) (by simp)
          simp only [Stmt.block.sizeOf_spec] at hle; omega
        obtain ⟨rawBody, nxtB, hBEq, hBLt, hS0Orig⟩ := ih _ hSz s₀ le_rfl _ env _ hR hS0Lt hSub
        exact ⟨rawBody, nxtB, hBEq, hBLt, .block rfl hPreOrig hS0Orig⟩
    | .letStmt lets body isCl isCo maxS =>
      cases hP with | @let_stmt _ _ _ _ _ _ env₁ _ _ hL hSub =>
        have hR1 := evalLetExprBindings_preserves_envCoordMapInRange _ _ lets env st _ _ hR hL
        have hR2 : EnvCoordMapInRange (applyLetEnv lets env₁ isCl) := by unfold applyLetEnv; split; exact envCoordMapInRange_restrict hR1 _; exact hR1
        obtain ⟨rawBody, nxtB, hBEq, hBLt, hBOrig⟩ := ih _ (by simp at hle; omega) body le_rfl nxt _ _ hR2 (by simp [stmtMaxVarId] at hLt; omega) hSub
        exact ⟨rawBody, nxtB, hBEq, hBLt, .let_stmt hL hBOrig⟩
    | .loop sym' mwE' bounds' stepE?' body' =>
      have hBLt : stmtMaxVarId body' < nxt := by simp [stmtMaxVarId] at hLt; omega
      cases hP with
      | here => exact ⟨body', nxt, rfl, hBLt, .here⟩
      | loop hMw hBnd hStp hIt hPre hSub =>
        have hPreOrig := evalLoopIters_implementCopiesAux_mp hR hBLt hPre
        obtain ⟨rawBody, nxtB, hBEq, hBLt2, hBOrig⟩ := ih _ (by simp at hle; omega) body' le_rfl nxt _ _
          (envCoordMapInRange_set_nonBuf hR sym' fun _ h => by cases h) hBLt hSub
        exact ⟨rawBody, nxtB, hBEq, hBLt2, .loop hMw hBnd hStp hIt hPreOrig hBOrig⟩
    | .allocate sym' storage esE dims body =>
      cases hP with | allocate hEs hDs hGe hExt hAl hSub =>
        rename_i st₂ elemSize rawDims _ b _
        have hBR : BufCoordMapInRange b := by
          have := bufCoordMapInRange_alloc st₂.heap (dropTrailingBroadcasts rawDims) elemSize storage
          rw [hAl] at this; exact this
        obtain ⟨rawBody, nxtB, hBEq, hBLt, hBOrig⟩ := ih _ (by simp at hle; omega) body le_rfl nxt _ _
          (envCoordMapInRange_set_buf hR sym' hBR) (by simp [stmtMaxVarId] at hLt; omega) hSub
        exact ⟨rawBody, nxtB, hBEq, hBLt, .allocate hEs hDs hGe hExt hAl hBOrig⟩
    | .makeBuffer sym' baseE? esE? dims body =>
      cases hP with | makeBuffer hEs hBase hDs hBld hVal hSub =>
        obtain ⟨rawBody, nxtB, hBEq, hBLt, hBOrig⟩ := ih _ (by simp at hle; omega) body le_rfl nxt _ _
          (envCoordMapInRange_set_buf hR sym' (bufCoordMapInRange_makeBuffer hBld)) (by simp [stmtMaxVarId] at hLt; omega) hSub
        exact ⟨rawBody, nxtB, hBEq, hBLt, .makeBuffer hEs hBase hDs hBld hVal hBOrig⟩
    | .cloneBuffer sym' src body =>
      cases hP with | cloneBuffer hL hSub =>
        obtain ⟨rawBody, nxtB, hBEq, hBLt, hBOrig⟩ := ih _ (by simp at hle; omega) body le_rfl nxt _ _
          (envCoordMapInRange_set_buf hR sym' (by simpa [BufferVal.clone] using envCoordMapInRange_lookupBuf hR hL)) (by simp [stmtMaxVarId] at hLt; omega) hSub
        exact ⟨rawBody, nxtB, hBEq, hBLt, .cloneBuffer hL hBOrig⟩
    | .cropBuffer sym' src bnds body =>
      cases hP with | cropBuffer hL hEv hSub =>
        obtain ⟨rawBody, nxtB, hBEq, hBLt, hBOrig⟩ := ih _ (by simp at hle; omega) body le_rfl nxt _ _
          (envCoordMapInRange_set_buf hR sym' (bufCoordMapInRange_cropBuffer (envCoordMapInRange_lookupBuf hR hL) _)) (by simp [stmtMaxVarId] at hLt; omega) hSub
        exact ⟨rawBody, nxtB, hBEq, hBLt, .cropBuffer hL hEv hBOrig⟩
    | .cropDim sym' src dim bnds body =>
      cases hP with | cropDim hL hEv hSub =>
        obtain ⟨rawBody, nxtB, hBEq, hBLt, hBOrig⟩ := ih _ (by simp at hle; omega) body le_rfl nxt _ _
          (envCoordMapInRange_set_buf hR sym' (bufCoordMapInRange_cropDim (envCoordMapInRange_lookupBuf hR hL) _ _ _)) (by simp [stmtMaxVarId] at hLt; omega) hSub
        exact ⟨rawBody, nxtB, hBEq, hBLt, .cropDim hL hEv hBOrig⟩
    | .sliceBuffer sym' src atC body =>
      cases hP with | sliceBuffer hL hEv hSub =>
        obtain ⟨rawBody, nxtB, hBEq, hBLt, hBOrig⟩ := ih _ (by simp at hle; omega) body le_rfl nxt _ _
          (envCoordMapInRange_set_buf hR sym' (bufCoordMapInRange_sliceBuffer (envCoordMapInRange_lookupBuf hR hL) _)) (by simp [stmtMaxVarId] at hLt; omega) hSub
        exact ⟨rawBody, nxtB, hBEq, hBLt, .sliceBuffer hL hEv hBOrig⟩
    | .sliceDim sym' src dim atC body =>
      cases hP with | sliceDim hL hEv hSub =>
        obtain ⟨rawBody, nxtB, hBEq, hBLt, hBOrig⟩ := ih _ (by simp at hle; omega) body le_rfl nxt _ _
          (envCoordMapInRange_set_buf hR sym' (bufCoordMapInRange_sliceDim (envCoordMapInRange_lookupBuf hR hL) _ _)) (by simp [stmtMaxVarId] at hLt; omega) hSub
        exact ⟨rawBody, nxtB, hBEq, hBLt, .sliceDim hL hEv hBOrig⟩
    | .transpose sym' src perm body =>
      cases hP with | transpose hL hSub =>
        obtain ⟨rawBody, nxtB, hBEq, hBLt, hBOrig⟩ := ih _ (by simp at hle; omega) body le_rfl nxt _ _
          (envCoordMapInRange_set_buf hR sym' (bufCoordMapInRange_transpose _ _)) (by simp [stmtMaxVarId] at hLt; omega) hSub
        exact ⟨rawBody, nxtB, hBEq, hBLt, .transpose hL hBOrig⟩

theorem prefixEval_implementCopies_parLoop {rtEnv : RuntimeOpEnv}
    {sym : Var} {mwE : Expr} {bounds : IntervalExpr} {stepE? : Option Expr} {bodyT : Stmt}
    {envT : Env} {stT : RuntimeState} {s : Stmt} {startVarId : Nat} {env : Env} {st : RuntimeState}
    (hMwNe : mwE ≠ Stmt.loopSerial) (hR : EnvCoordMapInRange env) (hBnd : stmtMaxVarId s < startVarId)
    (hP : PrefixEval rtEnv (.loop sym mwE bounds stepE? bodyT) envT stT (implementCopies s startVarId) env st) :
    ∃ (rawBody : Stmt) (nxtB : Nat),
      bodyT = (implementCopiesAux rawBody nxtB).1 ∧
      stmtMaxVarId rawBody < nxtB ∧
      PrefixEval rtEnv (.loop sym mwE bounds stepE? rawBody) envT stT s env st :=
  prefixEval_implementCopiesAux_parLoop hMwNe s startVarId env st hR hBnd hP

end Slinky.Builder
