/-
Env congruence, eraseVars, clone/crop compatibility, Phase1Inv, and checkStmtsForInPlace.
-/

module

public import Slinky.Builder.InPlace.LockstepEval

@[expose] public section

namespace Slinky.Builder

/-! ### Section 4: Redex 2-Phase Bisimulation (`checkStmtsForInPlace`, `checkBodyBForInPlace`, `tryAliasTarget`) -/

/-! #### 4.1 Environment Congruence, `eraseVars`, and Empty-Tracked Mask Escape -/

theorem stmtMentionsVar_call (v : Var) (opId : OpId) (ins outs : List Var) (scalars : List Expr) (attrs : CallAttrs) :
    stmtMentionsVar v (.callStmt opId ins outs scalars attrs) = (ins.any (· == v) || outs.any (· == v) || exprMentionsVarList v scalars) := rfl
theorem stmtMentionsVar_copy (v : Var) (copyOp : Option CopyOpId) (src : Var) (srcX : List Expr)
    (dst : Var) (dstX : List Var) (pad? : Option Var) :
    stmtMentionsVar v (.copyStmt copyOp src srcX dst dstX pad?) =
      ((src == v) || exprMentionsVarList v srcX || (dst == v) || dstX.any (· == v) ||
       (match pad? with | some p => p == v | none => false)) := rfl
theorem stmtMentionsVar_let (v : Var) (lets : List (Var × Expr)) (body : Stmt) (isCl isCo : Bool) (maxS : Option Nat) :
    stmtMentionsVar v (.letStmt lets body isCl isCo maxS) = (lets.any (fun (w, e) => w == v || exprMentionsVar v e) || stmtMentionsVar v body) := rfl
theorem stmtMentionsVar_block (v : Var) (stmts : List Stmt) :
    stmtMentionsVar v (.block stmts) = stmtListMentionsVar v stmts := rfl
theorem stmtMentionsVar_loop (v sym : Var) (mw : Expr) (bounds : IntervalExpr) (step? : Option Expr) (body : Stmt) :
    stmtMentionsVar v (.loop sym mw bounds step? body) =
      ((sym == v) || exprMentionsVar v mw || intervalMentionsVar v bounds ||
       (match step? with | some e => exprMentionsVar v e | none => false) || stmtMentionsVar v body) := rfl
theorem stmtMentionsVar_allocate (v sym : Var) (st : MemoryType) (es : Expr) (dims : List DimExpr) (body : Stmt) :
    stmtMentionsVar v (.allocate sym st es dims body) = ((sym == v) || exprMentionsVar v es || dims.any (dimExprMentionsVar v) || stmtMentionsVar v body) := rfl
theorem stmtMentionsVar_makeBuffer (v sym : Var) (base? es? : Option Expr) (dims : List DimExpr) (body : Stmt) :
    stmtMentionsVar v (.makeBuffer sym base? es? dims body) =
      ((sym == v) || (match base? with | some e => exprMentionsVar v e | none => false) ||
       (match es? with | some e => exprMentionsVar v e | none => false) || dims.any (dimExprMentionsVar v) || stmtMentionsVar v body) := rfl
theorem stmtMentionsVar_cloneBuffer (v sym src : Var) (body : Stmt) :
    stmtMentionsVar v (.cloneBuffer sym src body) = ((sym == v) || (src == v) || stmtMentionsVar v body) := rfl
theorem stmtMentionsVar_cropBuffer (v sym src : Var) (bounds : BoxExpr) (body : Stmt) :
    stmtMentionsVar v (.cropBuffer sym src bounds body) = ((sym == v) || (src == v) || bounds.any (intervalMentionsVar v) || stmtMentionsVar v body) := rfl
theorem stmtMentionsVar_cropDim (v sym src : Var) (dim : Nat) (bounds : IntervalExpr) (body : Stmt) :
    stmtMentionsVar v (.cropDim sym src dim bounds body) = ((sym == v) || (src == v) || intervalMentionsVar v bounds || stmtMentionsVar v body) := rfl
theorem stmtMentionsVar_sliceBuffer (v sym src : Var) (atCoords : List (Option Expr)) (body : Stmt) :
    stmtMentionsVar v (.sliceBuffer sym src atCoords body) = ((sym == v) || (src == v) || exprMentionsVarOptList v atCoords || stmtMentionsVar v body) := rfl
theorem stmtMentionsVar_sliceDim (v sym src : Var) (dim : Nat) (atCoord : Expr) (body : Stmt) :
    stmtMentionsVar v (.sliceDim sym src dim atCoord body) = ((sym == v) || (src == v) || exprMentionsVar v atCoord || stmtMentionsVar v body) := rfl
theorem stmtMentionsVar_transpose (v sym src : Var) (perm : List (Option Nat)) (body : Stmt) :
    stmtMentionsVar v (.transpose sym src perm body) = ((sym == v) || (src == v) || stmtMentionsVar v body) := rfl
theorem stmtMentionsVar_check (v : Var) (cond : Expr) :
    stmtMentionsVar v (.check cond) = exprMentionsVar v cond := rfl
theorem stmtListMentionsVar_cons (v : Var) (s : Stmt) (rest : List Stmt) :
    stmtListMentionsVar v (s :: rest) = (stmtMentionsVar v s || stmtListMentionsVar v rest) := rfl

theorem exprMentionsVarLets_imp_any (v : Var) :
    ∀ (lets : List (Var × Expr)), exprMentionsVarLets v lets = true →
      lets.any (fun (w, e) => w == v || exprMentionsVar v e) = true
  | [], h => by simp [exprMentionsVarLets] at h
  | (_, _) :: rest, h => by simp only [exprMentionsVarLets, List.any_cons] at h ⊢; simp_bool at h ⊢; exact h.imp Or.inr (exprMentionsVarLets_imp_any v rest)

private theorem except_bind_congr {α β : Type} {x₁ x₂ : Except EvalError α} {f₁ f₂ : α → Except EvalError β}
    (hx : x₁ = x₂) (hf : ∀ a, f₁ a = f₂ a) : (x₁ >>= f₁) = (x₂ >>= f₂) := by subst hx; cases x₁ <;> [rfl; exact hf _]

private theorem foldlM_snoc_congr {α β : Type} {f₁ f₂ : RuntimeState → α → Except EvalError (β × RuntimeState)} :
    ∀ (xs : List α) (acc : List β) (s : RuntimeState), (∀ x ∈ xs, ∀ s', f₁ s' x = f₂ s' x) →
      xs.foldlM (fun (acc, s) x => do let (y, s') ← f₁ s x; .ok (acc ++ [y], s')) (acc, s) =
      xs.foldlM (fun (acc, s) x => do let (y, s') ← f₂ s x; .ok (acc ++ [y], s')) (acc, s)
  | [], _, _, _ => rfl
  | x :: rest, acc, s, h => by
    simp only [List.foldlM_cons, bind, Except.bind, h x List.mem_cons_self]
    cases f₂ s x with | error _ => rfl | ok _ => exact foldlM_snoc_congr rest _ _ fun y hy => h y (List.mem_cons_of_mem _ hy)

private theorem env_set_congr {env₁ env₂ : Env} {sym : Var} {val : RuntimeVal} {v : Var}
    (h : v ≠ sym → env₁ v = env₂ v) : (env₁.set sym val) v = (env₂.set sym val) v := by
  by_cases hvs : v = sym <;> [(subst hvs; simp [Env.set_same]); (rw [Env.set_ne _ _ hvs, Env.set_ne _ _ hvs]; exact h hvs)]

private theorem env_lookupBuf_of_eq {env₁ env₂ : Env} {v : Var} {b : BufferVal}
    (hEq : env₁ v = env₂ v) (hL : env₁.lookupBuf v = some b) : env₂.lookupBuf v = some b := by unfold Env.lookupBuf at hL ⊢; rwa [← hEq]

section ExprEnvCongr
variable (fnEnv : PureExprEnv) (td : TaskId → Bool)

theorem evalIntExpr_env_congr_mentions {e : Expr} {env₁ env₂ : Env} (st : RuntimeState)
    (h : ∀ v, exprMentionsVar v e = true → env₁ v = env₂ v) :
    evalIntExpr fnEnv td env₁ st e = evalIntExpr fnEnv td env₂ st e := by
  unfold evalIntExpr; rw [evalExpr_env_congr_mentions fnEnv td e env₁ env₂ st h]

theorem evalOptIntExpr_env_congr_mentions {e? : Option Expr} {env₁ env₂ : Env} (st : RuntimeState) (defVal : Int)
    (h : ∀ v, (match e? with | some e => exprMentionsVar v e | none => false) = true → env₁ v = env₂ v) :
    evalOptIntExpr fnEnv td env₁ st e? defVal = evalOptIntExpr fnEnv td env₂ st e? defVal := by
  cases e? with | none => rfl | some _ => exact evalIntExpr_env_congr_mentions fnEnv td st h

theorem evalIntervalExpr_env_congr_mentions {iv : IntervalExpr} {env₁ env₂ : Env} (st : RuntimeState)
    (h : ∀ v, intervalMentionsVar v iv = true → env₁ v = env₂ v) :
    evalIntervalExpr fnEnv td env₁ st iv = evalIntervalExpr fnEnv td env₂ st iv := by
  rcases iv with ⟨min?, max?⟩; unfold evalIntervalExpr; cases min? <;> cases max? <;> try rfl
  exact except_bind_congr (evalIntExpr_env_congr_mentions fnEnv td st fun v hv => h v (by simp [intervalMentionsVar, hv]))
    fun ⟨_, s1⟩ => except_bind_congr (evalIntExpr_env_congr_mentions fnEnv td s1 fun v hv => h v (by simp [intervalMentionsVar, hv])) fun _ => rfl

theorem evalIntervalExprWithDefault_env_congr_mentions {iv : IntervalExpr} {env₁ env₂ : Env} (st : RuntimeState) (defIv : Interval)
    (h : ∀ v, intervalMentionsVar v iv = true → env₁ v = env₂ v) :
    evalIntervalExprWithDefault fnEnv td env₁ st iv defIv = evalIntervalExprWithDefault fnEnv td env₂ st iv defIv := by
  rcases iv with ⟨min?, max?⟩; unfold evalIntervalExprWithDefault
  exact except_bind_congr (evalOptIntExpr_env_congr_mentions fnEnv td st defIv.min fun v hv => h v (by cases min? <;> simp [intervalMentionsVar] at hv ⊢; exact Or.inl hv))
    fun ⟨_, s1⟩ => except_bind_congr (evalOptIntExpr_env_congr_mentions fnEnv td s1 defIv.max fun v hv => h v (by cases max? <;> simp [intervalMentionsVar] at hv ⊢; exact Or.inr hv)) fun _ => rfl

theorem evalOptIntervalExpr_env_congr_mentions {iv : IntervalExpr} {env₁ env₂ : Env} (st : RuntimeState)
    (h : ∀ v, intervalMentionsVar v iv = true → env₁ v = env₂ v) :
    evalOptIntervalExpr fnEnv td env₁ st iv = evalOptIntervalExpr fnEnv td env₂ st iv := by
  rcases iv with ⟨min?, max?⟩; unfold evalOptIntervalExpr; simp only [bind, Except.bind]
  cases min? with
  | none => cases max? with | none => rfl | some _ => dsimp only; rw [evalIntExpr_env_congr_mentions fnEnv td st fun v hv => h v (by simp [intervalMentionsVar, hv])]
  | some lo =>
    dsimp only; rw [evalIntExpr_env_congr_mentions fnEnv td st fun v hv => h v (by simp [intervalMentionsVar, hv])]
    cases evalIntExpr fnEnv td env₂ st lo with
    | error _ => rfl
    | ok p => cases max? with | none => rfl | some _ => dsimp only; rw [evalIntExpr_env_congr_mentions fnEnv td p.2 fun v hv => h v (by simp [intervalMentionsVar, hv])]

theorem evalOptIntervalList_env_congr_mentions {bounds : BoxExpr} {env₁ env₂ : Env} (st : RuntimeState)
    (h : ∀ v, bounds.any (intervalMentionsVar v) = true → env₁ v = env₂ v) :
    evalOptIntervalList fnEnv td env₁ st bounds = evalOptIntervalList fnEnv td env₂ st bounds :=
  foldlM_snoc_congr bounds [] st fun _ hx s' => evalOptIntervalExpr_env_congr_mentions fnEnv td s' fun v hv => h v (List.any_eq_true.mpr ⟨_, hx, hv⟩)

theorem evalDimExpr_env_congr_mentions {de : DimExpr} {env₁ env₂ : Env} (st : RuntimeState) (ds df : Int)
    (h : ∀ v, dimExprMentionsVar v de = true → env₁ v = env₂ v) :
    evalDimExpr fnEnv td env₁ st de ds df = evalDimExpr fnEnv td env₂ st de ds df := by
  rcases de with ⟨b, str?, fl?⟩; unfold evalDimExpr
  exact except_bind_congr (evalIntervalExpr_env_congr_mentions fnEnv td st fun v hv => h v (by simp [dimExprMentionsVar, hv]))
    fun ⟨_, s1⟩ => except_bind_congr (evalOptIntExpr_env_congr_mentions fnEnv td s1 ds fun v hv => h v (by cases str? <;> simp [dimExprMentionsVar] at hv ⊢; exact Or.inl (Or.inr hv)))
      fun ⟨_, s2⟩ => except_bind_congr (evalOptIntExpr_env_congr_mentions fnEnv td s2 df fun v hv => h v (by cases fl? <;> simp [dimExprMentionsVar] at hv ⊢; exact Or.inr hv)) fun _ => rfl

theorem evalDimExprs_env_congr_mentions {dims : List DimExpr} {env₁ env₂ : Env} (st : RuntimeState) (ds df : Int)
    (h : ∀ v, dims.any (dimExprMentionsVar v) = true → env₁ v = env₂ v) :
    evalDimExprs fnEnv td env₁ st dims ds df = evalDimExprs fnEnv td env₂ st dims ds df :=
  foldlM_snoc_congr dims [] st fun _ hx s' => evalDimExpr_env_congr_mentions fnEnv td s' ds df fun v hv => h v (List.any_eq_true.mpr ⟨_, hx, hv⟩)

theorem lookupBuffers_env_congr {env₁ env₂ : Env} {syms : List Var}
    (h : ∀ v, syms.any (· == v) = true → env₁ v = env₂ v) :
    lookupBuffers env₁ syms = lookupBuffers env₂ syms :=
  lookupBuffers_env_congr_shared fun v hv => by unfold Env.lookupBuf; rw [h v (List.any_eq_true.mpr ⟨v, hv, by simp⟩)]

theorem evalLetExprBindings_env_congr_full :
    ∀ (lets : List (Var × Expr)) (env₁ env₂ : Env) (st st' : RuntimeState) (env₁' : Env),
      (∀ v, exprMentionsVarLets v lets = true → env₁ v = env₂ v) →
      evalLetExprBindings fnEnv td env₁ st lets = .ok (env₁', st') →
      ∃ env₂', evalLetExprBindings fnEnv td env₂ st lets = .ok (env₂', st') ∧
        (∀ v, (lets.any (fun p => p.1 == v) = true ∨ env₁ v = env₂ v) → env₁' v = env₂' v)
  | [], _, env₂, _, _, _, _, h => by
    simp only [evalLetExprBindings] at h; peel_monad at h; rcases h with ⟨rfl, rfl⟩
    exact ⟨env₂, by simp [evalLetExprBindings], fun _ hv => hv.elim (by simp) id⟩
  | (w, e) :: rest, env₁, env₂, st, st', env₁', hAg, h => by
    simp only [evalLetExprBindings] at h ⊢
    rw [evalExpr_env_congr_mentions fnEnv td e env₁ env₂ st fun v hv => hAg v (by simp [exprMentionsVarLets, hv])] at h
    split_ok h : evalExpr fnEnv td env₂ st e => ⟨val, st₁⟩, he; simp only [he, bind, Except.bind]
    obtain ⟨env₂', hEv2, hEq2⟩ := evalLetExprBindings_env_congr_full rest (env₁.set w val) (env₂.set w val) st₁ st' env₁'
      (fun v hv => env_set_congr fun _ => hAg v (by simp [exprMentionsVarLets, hv])) h
    refine ⟨env₂', hEv2, fun v hv => hEq2 v ?_⟩
    simp only [List.any_cons] at hv; simp_bool at hv
    rcases hv with (rfl | hIn) | hEq <;> [exact Or.inr (by simp [Env.set_same]); exact Or.inl hIn; exact Or.inr (env_set_congr fun _ => hEq)]
end ExprEnvCongr

/- Shared premise transport helpers for `EvalStmt` and `EvalStmtValid` congruence. -/
section StmtCongrHelpers
local macro "ag_from" hAg:ident "," rwL:term : term => `(fun v hv => $hAg v (by simp only [$rwL:term, hv, Bool.or_true, Bool.true_or]))
local macro "ag_set" hAg:ident "," rwL:term : term => `(fun v hv => env_set_congr fun _ => $hAg v (by simp only [$rwL:term, hv, Bool.or_true, Bool.true_or]))
local macro "lkp_eq" hAg:ident "," rwL:term "," hL:ident : term => `(env_lookupBuf_of_eq ($hAg _ (by simp only [$rwL:term, beq_self_eq_true, Bool.or_true, Bool.true_or])) $hL)

private theorem congr_call_pre {fnEnv : PureExprEnv} {opId : OpId} {ins outs : List Var} {scalars : List Expr} {attrs : CallAttrs}
    {env₁ env₂ : Env} {st st1 : RuntimeState} {inB outB : List BufferVal} {scV : List Int}
    (hAg : ∀ v, stmtMentionsVar v (.callStmt opId ins outs scalars attrs) = true → env₁ v = env₂ v)
    (hIn : lookupBuffers env₁ ins = .ok inB) (hOut : lookupBuffers env₁ outs = .ok outB)
    (hSc : evalIntExprList fnEnv (fun _ => true) env₁ st scalars = .ok (scV, st1)) :
    lookupBuffers env₂ ins = .ok inB ∧ lookupBuffers env₂ outs = .ok outB ∧
    evalIntExprList fnEnv (fun _ => true) env₂ st scalars = .ok (scV, st1) :=
  ⟨by rw [← lookupBuffers_env_congr (ag_from hAg, stmtMentionsVar_call)]; exact hIn,
   by rw [← lookupBuffers_env_congr (ag_from hAg, stmtMentionsVar_call)]; exact hOut,
   by rw [← evalIntExprList_env_congr_mentions fnEnv (fun _ => true) scalars env₁ env₂ st (ag_from hAg, stmtMentionsVar_call)]; exact hSc⟩

private theorem congr_copy_pre {fnEnv : PureExprEnv} {copyOp : Option CopyOpId} {src : Var} {srcX : List Expr}
    {dst : Var} {dstX : List Var} {pad? : Option Var} {env₁ env₂ : Env} {st st' : RuntimeState}
    {sBuf dBuf : BufferVal} {padBuf? : Option BufferVal}
    (hS : env₁.lookupBuf src = some sBuf) (hD : env₁.lookupBuf dst = some dBuf)
    (hPad : match (generalizing := false) pad? with | none => padBuf? = none | some pv => ∃ pb, env₁.lookupBuf pv = some pb ∧ padBuf? = some pb)
    (hExec : execCopyStmt fnEnv (fun _ => true) env₁ st sBuf srcX dBuf dstX padBuf? = .ok st')
    (hAg : ∀ v, stmtMentionsVar v (.copyStmt copyOp src srcX dst dstX pad?) = true → env₁ v = env₂ v) :
    env₂.lookupBuf src = some sBuf ∧ env₂.lookupBuf dst = some dBuf ∧
    (match (generalizing := false) pad? with | none => padBuf? = none | some pv => ∃ pb, env₂.lookupBuf pv = some pb ∧ padBuf? = some pb) ∧
    execCopyStmt fnEnv (fun _ => true) env₂ st sBuf srcX dBuf dstX padBuf? = .ok st' := by
  refine ⟨lkp_eq hAg, stmtMentionsVar_copy, hS, lkp_eq hAg, stmtMentionsVar_copy, hD, ?_,
    execCopyStmt_env_congr fnEnv (fun _ => true) _ _ srcX _ dstX _ (ag_from hAg, stmtMentionsVar_copy) ▸ hExec⟩
  cases pad? with | none => exact hPad | some _ => rcases hPad with ⟨pb, hpb, hEq⟩; exact ⟨pb, lkp_eq hAg, stmtMentionsVar_copy, hpb, hEq⟩

private theorem congr_let_pre {fnEnv : PureExprEnv} {lets : List (Var × Expr)} {body : Stmt} {isCl isCo : Bool} {maxS : Option Nat}
    {env₁ env₂ env₁' : Env} {st st1 : RuntimeState}
    (hAg : ∀ v, stmtMentionsVar v (.letStmt lets body isCl isCo maxS) = true → env₁ v = env₂ v)
    (hLets : evalLetExprBindings fnEnv (fun _ => true) env₁ st lets = .ok (env₁', st1)) :
    ∃ env₂', evalLetExprBindings fnEnv (fun _ => true) env₂ st lets = .ok (env₂', st1) ∧
      ∀ v, stmtMentionsVar v body = true → applyLetEnv lets env₁' isCl v = applyLetEnv lets env₂' isCl v := by
  obtain ⟨env₂', hL2, hEq2⟩ := evalLetExprBindings_env_congr_full fnEnv (fun _ => true) lets env₁ env₂ st st1 env₁'
    (fun v hv => hAg v (by rw [stmtMentionsVar_let]; simp [exprMentionsVarLets_imp_any v lets hv])) hLets
  refine ⟨env₂', hL2, fun v hv => ?_⟩
  cases isCl with
  | false => exact hEq2 v (Or.inr (hAg v (by simp only [stmtMentionsVar_let, hv, Bool.or_true])))
  | true =>
    simp only [applyLetEnv, ↓reduceIte, Env.restrict]; split
    · rename_i hM; obtain ⟨p, hp, rfl⟩ := List.mem_map.mp hM
      exact hEq2 _ (Or.inl (List.any_eq_true.mpr ⟨p, hp, beq_self_eq_true _⟩))
    · rfl

private theorem congr_loop_pre {fnEnv : PureExprEnv} {sym : Var} {mw : Expr} {bounds : IntervalExpr} {step? : Option Expr} {body : Stmt}
    {env₁ env₂ : Env} {st st1 st2 st3 : RuntimeState} {mwV stpV : Int} {bndV : Interval}
    (hAg : ∀ v, stmtMentionsVar v (.loop sym mw bounds step? body) = true → env₁ v = env₂ v)
    (hMw : evalIntExpr fnEnv (fun _ => true) env₁ st mw = .ok (mwV, st1))
    (hBnd : evalIntervalExpr fnEnv (fun _ => true) env₁ st1 bounds = .ok (bndV, st2))
    (hStp : evalOptIntExpr fnEnv (fun _ => true) env₁ st2 step? 1 = .ok (stpV, st3)) :
    evalIntExpr fnEnv (fun _ => true) env₂ st mw = .ok (mwV, st1) ∧
    evalIntervalExpr fnEnv (fun _ => true) env₂ st1 bounds = .ok (bndV, st2) ∧
    evalOptIntExpr fnEnv (fun _ => true) env₂ st2 step? 1 = .ok (stpV, st3) ∧
    ∀ v, stmtMentionsVar v body = true → env₁ v = env₂ v :=
  ⟨by rw [← evalIntExpr_env_congr_mentions fnEnv (fun _ => true) _ (ag_from hAg, stmtMentionsVar_loop)]; exact hMw,
   by rw [← evalIntervalExpr_env_congr_mentions fnEnv (fun _ => true) _ (ag_from hAg, stmtMentionsVar_loop)]; exact hBnd,
   by rw [← evalOptIntExpr_env_congr_mentions fnEnv (fun _ => true) _ 1
        (fun v hv => hAg v (by rw [stmtMentionsVar_loop]; cases step? <;> simp at hv ⊢; exact Or.inl (Or.inr hv)))]; exact hStp,
   ag_from hAg, stmtMentionsVar_loop⟩

private theorem congr_alloc_pre {fnEnv : PureExprEnv} {sym : Var} {storage : MemoryType} {es : Expr} {dims : List DimExpr} {body : Stmt}
    {env₁ env₂ : Env} {st st1 st2 : RuntimeState} {esV : Int} {rawDims : List DimVal} {val : RuntimeVal}
    (hAg : ∀ v, stmtMentionsVar v (.allocate sym storage es dims body) = true → env₁ v = env₂ v)
    (hEs : evalIntExpr fnEnv (fun _ => true) env₁ st es = .ok (esV, st1))
    (hDims : evalDimExprs fnEnv (fun _ => true) env₁ st1 dims 1 DimVal.unfolded = .ok (rawDims, st2)) :
    evalIntExpr fnEnv (fun _ => true) env₂ st es = .ok (esV, st1) ∧
    evalDimExprs fnEnv (fun _ => true) env₂ st1 dims 1 DimVal.unfolded = .ok (rawDims, st2) ∧
    ∀ v, stmtMentionsVar v body = true → (env₁.set sym val) v = (env₂.set sym val) v :=
  ⟨by rw [← evalIntExpr_env_congr_mentions fnEnv (fun _ => true) _ (ag_from hAg, stmtMentionsVar_allocate)]; exact hEs,
   by rw [← evalDimExprs_env_congr_mentions fnEnv (fun _ => true) _ 1 DimVal.unfolded (ag_from hAg, stmtMentionsVar_allocate)]; exact hDims,
   ag_set hAg, stmtMentionsVar_allocate⟩

private theorem congr_makeBuf_pre {fnEnv : PureExprEnv} {sym : Var} {base? es? : Option Expr} {dims : List DimExpr} {body : Stmt}
    {env₁ env₂ : Env} {st st1 st2 st3 : RuntimeState} {esV : Int} {baseVal? : Option RuntimeVal} {rawDims : List DimVal} {val : RuntimeVal}
    (hEs : evalOptIntExpr fnEnv (fun _ => true) env₁ st es? 0 = .ok (esV, st1))
    (hBase : match (generalizing := false) base? with | none => baseVal? = none ∧ st2 = st1 | some be => ∃ bv, evalExpr fnEnv (fun _ => true) env₁ st1 be = .ok (bv, st2) ∧ baseVal? = some bv)
    (hDims : evalDimExprs fnEnv (fun _ => true) env₁ st2 dims 1 DimVal.unfolded = .ok (rawDims, st3))
    (hAg : ∀ v, stmtMentionsVar v (.makeBuffer sym base? es? dims body) = true → env₁ v = env₂ v) :
    evalOptIntExpr fnEnv (fun _ => true) env₂ st es? 0 = .ok (esV, st1) ∧
    (match (generalizing := false) base? with | none => baseVal? = none ∧ st2 = st1 | some be => ∃ bv, evalExpr fnEnv (fun _ => true) env₂ st1 be = .ok (bv, st2) ∧ baseVal? = some bv) ∧
    evalDimExprs fnEnv (fun _ => true) env₂ st2 dims 1 DimVal.unfolded = .ok (rawDims, st3) ∧
    ∀ v, stmtMentionsVar v body = true → (env₁.set sym val) v = (env₂.set sym val) v := by
  refine ⟨by rw [← evalOptIntExpr_env_congr_mentions fnEnv (fun _ => true) st 0
    (fun v hv => hAg v (by cases es? with | none => cases hv | some _ => simp only [stmtMentionsVar_makeBuffer, hv, Bool.or_true, Bool.true_or]))]; exact hEs,
    ?_, by rw [← evalDimExprs_env_congr_mentions fnEnv (fun _ => true) st2 1 DimVal.unfolded (ag_from hAg, stmtMentionsVar_makeBuffer)]; exact hDims,
    ag_set hAg, stmtMentionsVar_makeBuffer⟩
  cases base? with | none => exact hBase | some be =>
    rcases hBase with ⟨bv, hBv, hEq⟩
    exact ⟨bv, by rw [← evalExpr_env_congr_mentions fnEnv (fun _ => true) be env₁ env₂ st1 (ag_from hAg, stmtMentionsVar_makeBuffer)]; exact hBv, hEq⟩

private theorem evalLoopIters_env_congr_aux {rtEnv : RuntimeOpEnv} {sym : Var} {body : Stmt}
    (ih : ∀ {env₁ env₂ : Env} {st st' : RuntimeState},
      (∀ v, stmtMentionsVar v body = true → env₁ v = env₂ v) →
      EvalStmt rtEnv env₁ st body (.ok st') → EvalStmt rtEnv env₂ st body (.ok st')) :
    ∀ {iters : List Int} {env₁ env₂ : Env} {st st' : RuntimeState},
      (∀ v, stmtMentionsVar v body = true → env₁ v = env₂ v) →
      EvalLoopIters rtEnv env₁ st sym body iters (.ok st') → EvalLoopIters rtEnv env₂ st sym body iters (.ok st')
  | [], _, env₂, _, _, _, hEv => by cases hEv; exact .nil env₂ _ sym body
  | _ :: _, _, _, _, _, hAg, hEv => by cases hEv with | cons_ok h1 h2 => exact .cons_ok (ih (fun v hv => env_set_congr fun _ => hAg v hv) h1) (evalLoopIters_env_congr_aux ih hAg h2)

private theorem evalLoopItersValid_env_congr_aux {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv} {sym : Var} {body : Stmt}
    (ih : ∀ {env₁ env₂ : Env} {st st' : RuntimeState},
      (∀ v, stmtMentionsVar v body = true → env₁ v = env₂ v) →
      EvalStmtValid opEnv spec rtEnv env₁ st body (.ok st') → EvalStmtValid opEnv spec rtEnv env₂ st body (.ok st')) :
    ∀ {iters : List Int} {env₁ env₂ : Env} {st st' : RuntimeState},
      (∀ v, stmtMentionsVar v body = true → env₁ v = env₂ v) →
      EvalLoopItersValid opEnv spec rtEnv env₁ st sym body iters (.ok st') → EvalLoopItersValid opEnv spec rtEnv env₂ st sym body iters (.ok st')
  | [], _, env₂, _, _, _, hEv => by cases hEv; exact .nil env₂ _ sym body
  | _ :: _, _, _, _, _, hAg, hEv => by cases hEv with | cons_ok h1 h2 => exact .cons_ok (ih (fun v hv => env_set_congr fun _ => hAg v hv) h1) (evalLoopItersValid_env_congr_aux ih hAg h2)

/- Mutual environment congruence for `EvalStmt` (pure-sequential `.ok` evaluations). -/
mutual
theorem evalStmt_env_congr_mentions {rtEnv : RuntimeOpEnv} {s : Stmt} {env₁ env₂ : Env} {st st' : RuntimeState}
    (hP : stmtIsPureSeq s = true) (hAg : ∀ v, stmtMentionsVar v s = true → env₁ v = env₂ v)
    (hEv : EvalStmt rtEnv env₁ st s (.ok st')) : EvalStmt rtEnv env₂ st s (.ok st') := by
  match s with
  | .nop => cases hEv; exact .nop _ _
  | .callStmt .. => cases hEv with | call_ok h1 h2 h3 h4 h5 => obtain ⟨h1, h2, h3⟩ := congr_call_pre hAg h1 h2 h3; exact .call_ok h1 h2 h3 h4 h5
  | .copyStmt .. => cases hEv with | copy_ok h1 h2 h3 h4 => obtain ⟨h1, h2, h3, h4⟩ := congr_copy_pre h1 h2 h3 h4 hAg; exact .copy_ok h1 h2 h3 h4
  | .letStmt .. => rw [stmtIsPureSeq_let, Bool.and_eq_true] at hP; cases hEv with | let_stmt h1 h2 => obtain ⟨_, h1, hEq⟩ := congr_let_pre hAg h1; exact .let_stmt h1 (evalStmt_env_congr_mentions hP.2 hEq h2)
  | .block _ => cases hEv with | block h1 => exact .block (evalStmts_env_congr_mentions hP hAg h1)
  | .loop .. => rw [stmtIsPureSeq_loop, Bool.and_eq_true] at hP; cases hEv with | loop h1 h2 h3 h4 h5 => obtain ⟨h1, h2, h3, hAg'⟩ := congr_loop_pre hAg h1 h2 h3; exact .loop h1 h2 h3 h4 (evalLoopIters_env_congr_aux (evalStmt_env_congr_mentions hP.2) hAg' h5)
  | .allocate .. =>
    rw [stmtIsPureSeq_allocate, Bool.and_eq_true] at hP; generalize hOut : EvalOutcome.ok st' = out at hEv
    cases hEv with | allocate_fail => cases hOut | allocate_ok h1 h2 h3 h4 h5 h6 =>
      rename_i outB; cases outB with | failed _ _ => cases hOut | ok _ =>
        simp only [EvalOutcome.freeOnExit, EvalOutcome.ok.injEq] at hOut; subst st'
        obtain ⟨h1, h2, hAg'⟩ := congr_alloc_pre hAg h1 h2; exact .allocate_ok h1 h2 h3 h4 h5 (evalStmt_env_congr_mentions hP.2 hAg' h6)
  | .makeBuffer .. => rw [stmtIsPureSeq_makeBuffer, Bool.and_eq_true] at hP; cases hEv with | makeBuffer_ok h1 h2 h3 h4 h5 h6 => obtain ⟨h1, h2, h3, hAg'⟩ := congr_makeBuf_pre h1 h2 h3 hAg; exact .makeBuffer_ok h1 h2 h3 h4 h5 (evalStmt_env_congr_mentions hP.2 hAg' h6)
  | .cloneBuffer .. => cases hEv with | cloneBuffer h1 h2 => exact .cloneBuffer (lkp_eq hAg, stmtMentionsVar_cloneBuffer, h1) (evalStmt_env_congr_mentions hP (ag_set hAg, stmtMentionsVar_cloneBuffer) h2)
  | .cropBuffer .. => rw [stmtIsPureSeq_cropBuffer, Bool.and_eq_true] at hP; cases hEv with | cropBuffer h1 h2 h3 => exact .cropBuffer (lkp_eq hAg, stmtMentionsVar_cropBuffer, h1) (by rw [← evalOptIntervalList_env_congr_mentions rtEnv.exprFns (fun _ => true) _ (ag_from hAg, stmtMentionsVar_cropBuffer)]; exact h2) (evalStmt_env_congr_mentions hP.2 (ag_set hAg, stmtMentionsVar_cropBuffer) h3)
  | .cropDim .. => rw [stmtIsPureSeq_cropDim, Bool.and_eq_true] at hP; cases hEv with | cropDim h1 h2 h3 => exact .cropDim (lkp_eq hAg, stmtMentionsVar_cropDim, h1) (by rw [← evalIntervalExprWithDefault_env_congr_mentions rtEnv.exprFns (fun _ => true) _ _ (ag_from hAg, stmtMentionsVar_cropDim)]; exact h2) (evalStmt_env_congr_mentions hP.2 (ag_set hAg, stmtMentionsVar_cropDim) h3)
  | .sliceBuffer _ _ atC _ => rw [stmtIsPureSeq_sliceBuffer, Bool.and_eq_true] at hP; cases hEv with | sliceBuffer h1 h2 h3 => exact .sliceBuffer (lkp_eq hAg, stmtMentionsVar_sliceBuffer, h1) (by rw [← evalOptIntExprList_env_congr_mentions rtEnv.exprFns (fun _ => true) atC env₁ env₂ _ (ag_from hAg, stmtMentionsVar_sliceBuffer)]; exact h2) (evalStmt_env_congr_mentions hP.2 (ag_set hAg, stmtMentionsVar_sliceBuffer) h3)
  | .sliceDim .. => rw [stmtIsPureSeq_sliceDim, Bool.and_eq_true] at hP; cases hEv with | sliceDim h1 h2 h3 => exact .sliceDim (lkp_eq hAg, stmtMentionsVar_sliceDim, h1) (by rw [← evalIntExpr_env_congr_mentions rtEnv.exprFns (fun _ => true) _ (ag_from hAg, stmtMentionsVar_sliceDim)]; exact h2) (evalStmt_env_congr_mentions hP.2 (ag_set hAg, stmtMentionsVar_sliceDim) h3)
  | .transpose .. => cases hEv with | transpose h1 h2 => exact .transpose (lkp_eq hAg, stmtMentionsVar_transpose, h1) (evalStmt_env_congr_mentions hP (ag_set hAg, stmtMentionsVar_transpose) h2)
  | .async .. => simp [stmtIsPureSeq] at hP
  | .check c => cases hEv with | check_pass h1 h2 => exact .check_pass (by rw [← evalExpr_env_congr_mentions rtEnv.exprFns (fun _ => true) c env₁ env₂ _ hAg]; exact h1) h2
termination_by structural s

theorem evalStmts_env_congr_mentions {rtEnv : RuntimeOpEnv} {ss : List Stmt} {env₁ env₂ : Env} {st st' : RuntimeState}
    (hP : stmtListIsPureSeq ss = true) (hAg : ∀ v, stmtListMentionsVar v ss = true → env₁ v = env₂ v)
    (hEv : EvalStmts rtEnv env₁ st ss (.ok st')) : EvalStmts rtEnv env₂ st ss (.ok st') := by
  match ss with
  | [] => cases hEv; exact .nil env₂ _
  | _ :: _ =>
    simp only [stmtListIsPureSeq, Bool.and_eq_true] at hP
    cases hEv with | cons_ok h1 h2 => exact .cons_ok (evalStmt_env_congr_mentions hP.1 (ag_from hAg, stmtListMentionsVar_cons) h1) (evalStmts_env_congr_mentions hP.2 (ag_from hAg, stmtListMentionsVar_cons) h2)
termination_by structural ss
end

theorem evalLoopIters_env_congr_mentions {rtEnv : RuntimeOpEnv}
    {sym : Var} {body : Stmt} {iters : List Int} {env₁ env₂ : Env} {st st' : RuntimeState}
    (hP : stmtIsPureSeq body = true) (hAg : ∀ v, stmtMentionsVar v body = true → env₁ v = env₂ v)
    (hEv : EvalLoopIters rtEnv env₁ st sym body iters (.ok st')) : EvalLoopIters rtEnv env₂ st sym body iters (.ok st') :=
  evalLoopIters_env_congr_aux (evalStmt_env_congr_mentions hP) hAg hEv

/- Mutual environment congruence for `EvalStmtValid` (pure-sequential `.ok` evaluations). -/
mutual
theorem evalStmtValid_env_congr_mentions {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv}
    {s : Stmt} {env₁ env₂ : Env} {st st' : RuntimeState}
    (hP : stmtIsPureSeq s = true) (hAg : ∀ v, stmtMentionsVar v s = true → env₁ v = env₂ v)
    (hEv : EvalStmtValid opEnv spec rtEnv env₁ st s (.ok st')) : EvalStmtValid opEnv spec rtEnv env₂ st s (.ok st') := by
  match s with
  | .nop => cases hEv; exact .nop _ _
  | .callStmt .. => cases hEv with | call_ok h1 h2 h3 h4 h5 h6 => obtain ⟨h1, h2, h3⟩ := congr_call_pre hAg h1 h2 h3; exact .call_ok h1 h2 h3 h4 h5 h6
  | .copyStmt .. => cases hEv with | copy_ok h1 h2 h3 h4 => obtain ⟨h1, h2, h3, h4⟩ := congr_copy_pre h1 h2 h3 h4 hAg; exact .copy_ok h1 h2 h3 h4
  | .letStmt .. => rw [stmtIsPureSeq_let, Bool.and_eq_true] at hP; cases hEv with | let_stmt h1 h2 => obtain ⟨_, h1, hEq⟩ := congr_let_pre hAg h1; exact .let_stmt h1 (evalStmtValid_env_congr_mentions hP.2 hEq h2)
  | .block _ => cases hEv with | block h1 => exact .block (evalStmtsValid_env_congr_mentions hP hAg h1)
  | .loop .. => rw [stmtIsPureSeq_loop, Bool.and_eq_true] at hP; cases hEv with | loop h1 h2 h3 h4 h5 => obtain ⟨h1, h2, h3, hAg'⟩ := congr_loop_pre hAg h1 h2 h3; exact .loop h1 h2 h3 h4 (evalLoopItersValid_env_congr_aux (evalStmtValid_env_congr_mentions hP.2) hAg' h5)
  | .allocate .. =>
    rw [stmtIsPureSeq_allocate, Bool.and_eq_true] at hP; generalize hOut : EvalOutcome.ok st' = out at hEv
    cases hEv with | allocate_ok h1 h2 h3 h4 h5 h6 =>
      rename_i outB; cases outB with | failed _ _ => cases hOut | ok _ =>
        simp only [EvalOutcome.freeOnExit, EvalOutcome.ok.injEq] at hOut; subst st'
        obtain ⟨h1, h2, hAg'⟩ := congr_alloc_pre hAg h1 h2; exact .allocate_ok h1 h2 h3 h4 h5 (evalStmtValid_env_congr_mentions hP.2 hAg' h6)
  | .makeBuffer .. => rw [stmtIsPureSeq_makeBuffer, Bool.and_eq_true] at hP; cases hEv with | makeBuffer_ok h1 h2 h3 h4 h5 h6 => obtain ⟨h1, h2, h3, hAg'⟩ := congr_makeBuf_pre h1 h2 h3 hAg; exact .makeBuffer_ok h1 h2 h3 h4 h5 (evalStmtValid_env_congr_mentions hP.2 hAg' h6)
  | .cloneBuffer .. => cases hEv with | cloneBuffer h1 h2 => exact .cloneBuffer (lkp_eq hAg, stmtMentionsVar_cloneBuffer, h1) (evalStmtValid_env_congr_mentions hP (ag_set hAg, stmtMentionsVar_cloneBuffer) h2)
  | .cropBuffer .. => rw [stmtIsPureSeq_cropBuffer, Bool.and_eq_true] at hP; cases hEv with | cropBuffer h1 h2 h3 => exact .cropBuffer (lkp_eq hAg, stmtMentionsVar_cropBuffer, h1) (by rw [← evalOptIntervalList_env_congr_mentions rtEnv.exprFns (fun _ => true) _ (ag_from hAg, stmtMentionsVar_cropBuffer)]; exact h2) (evalStmtValid_env_congr_mentions hP.2 (ag_set hAg, stmtMentionsVar_cropBuffer) h3)
  | .cropDim .. => rw [stmtIsPureSeq_cropDim, Bool.and_eq_true] at hP; cases hEv with | cropDim h1 h2 h3 => exact .cropDim (lkp_eq hAg, stmtMentionsVar_cropDim, h1) (by rw [← evalIntervalExprWithDefault_env_congr_mentions rtEnv.exprFns (fun _ => true) _ _ (ag_from hAg, stmtMentionsVar_cropDim)]; exact h2) (evalStmtValid_env_congr_mentions hP.2 (ag_set hAg, stmtMentionsVar_cropDim) h3)
  | .sliceBuffer _ _ atC _ => rw [stmtIsPureSeq_sliceBuffer, Bool.and_eq_true] at hP; cases hEv with | sliceBuffer h1 h2 h3 => exact .sliceBuffer (lkp_eq hAg, stmtMentionsVar_sliceBuffer, h1) (by rw [← evalOptIntExprList_env_congr_mentions rtEnv.exprFns (fun _ => true) atC env₁ env₂ _ (ag_from hAg, stmtMentionsVar_sliceBuffer)]; exact h2) (evalStmtValid_env_congr_mentions hP.2 (ag_set hAg, stmtMentionsVar_sliceBuffer) h3)
  | .sliceDim .. => rw [stmtIsPureSeq_sliceDim, Bool.and_eq_true] at hP; cases hEv with | sliceDim h1 h2 h3 => exact .sliceDim (lkp_eq hAg, stmtMentionsVar_sliceDim, h1) (by rw [← evalIntExpr_env_congr_mentions rtEnv.exprFns (fun _ => true) _ (ag_from hAg, stmtMentionsVar_sliceDim)]; exact h2) (evalStmtValid_env_congr_mentions hP.2 (ag_set hAg, stmtMentionsVar_sliceDim) h3)
  | .transpose .. => cases hEv with | transpose h1 h2 => exact .transpose (lkp_eq hAg, stmtMentionsVar_transpose, h1) (evalStmtValid_env_congr_mentions hP (ag_set hAg, stmtMentionsVar_transpose) h2)
  | .async .. => simp [stmtIsPureSeq] at hP
  | .check c => cases hEv with | check_ok h1 h2 => exact .check_ok (by rw [← evalExpr_env_congr_mentions rtEnv.exprFns (fun _ => true) c env₁ env₂ _ hAg]; exact h1) h2
termination_by structural s

theorem evalStmtsValid_env_congr_mentions {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv}
    {ss : List Stmt} {env₁ env₂ : Env} {st st' : RuntimeState}
    (hP : stmtListIsPureSeq ss = true) (hAg : ∀ v, stmtListMentionsVar v ss = true → env₁ v = env₂ v)
    (hEv : EvalStmtsValid opEnv spec rtEnv env₁ st ss (.ok st')) : EvalStmtsValid opEnv spec rtEnv env₂ st ss (.ok st') := by
  match ss with
  | [] => cases hEv; exact .nil env₂ _
  | _ :: _ =>
    simp only [stmtListIsPureSeq, Bool.and_eq_true] at hP
    cases hEv with | cons_ok h1 h2 => exact .cons_ok (evalStmtValid_env_congr_mentions hP.1 (ag_from hAg, stmtListMentionsVar_cons) h1) (evalStmtsValid_env_congr_mentions hP.2 (ag_from hAg, stmtListMentionsVar_cons) h2)
termination_by structural ss
end

theorem evalLoopItersValid_env_congr_mentions {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv}
    {sym : Var} {body : Stmt} {iters : List Int} {env₁ env₂ : Env} {st st' : RuntimeState}
    (hP : stmtIsPureSeq body = true) (hAg : ∀ v, stmtMentionsVar v body = true → env₁ v = env₂ v)
    (hEv : EvalLoopItersValid opEnv spec rtEnv env₁ st sym body iters (.ok st')) : EvalLoopItersValid opEnv spec rtEnv env₂ st sym body iters (.ok st') :=
  evalLoopItersValid_env_congr_aux (evalStmtValid_env_congr_mentions hP) hAg hEv
end StmtCongrHelpers

/-- Erase all bindings of variables in `vs` from `env`. -/
def eraseVars (vs : List Var) (env : Env) : Env := fun v => if varIn vs v then none else env v
theorem eraseVars_eq_self {vs : List Var} {env : Env} {v : Var} (h : v ∉ vs) : eraseVars vs env v = env v := by
  unfold eraseVars; rw [varIn_eq_false.mpr h]; rfl
theorem eraseVars_eq_none {vs : List Var} {env : Env} {v : Var} (h : v ∈ vs) : eraseVars vs env v = none := by
  unfold eraseVars; rw [varIn_eq_true.mpr h]; rfl
private theorem eraseVars_eq_of_any_false {vs : List Var} {env : Env} {p : Var → Bool}
    (h : vs.any p = false) {v : Var} (hv : p v = true) : env v = eraseVars vs env v :=
  (eraseVars_eq_self fun hm => by have := List.any_eq_true.mpr ⟨v, hm, hv⟩; rw [this] at h; cases h).symm
theorem eraseVars_eq_of_not_mentions {vs : List Var} {env : Env} {s : Stmt} (hNM : stmtMentionsAny vs s = false) :
    ∀ v, stmtMentionsVar v s = true → env v = eraseVars vs env v := fun _ => eraseVars_eq_of_any_false hNM
theorem eraseVars_eq_of_not_mentions_list {vs : List Var} {env : Env} {ss : List Stmt} (hNM : stmtListMentionsAny vs ss = false) :
    ∀ v, stmtListMentionsVar v ss = true → env v = eraseVars vs env v := fun _ => eraseVars_eq_of_any_false hNM

mutual
theorem stmtNoMaskEscape_nil_of_pureSeq (s : Stmt) (hP : stmtIsPureSeq s = true) : stmtNoMaskEscape [] s = true := by
  match s with
  | .nop | .callStmt .. | .copyStmt .. | .check _ => rfl
  | .async .. => simp [stmtIsPureSeq] at hP
  | .block ss => exact stmtListNoMaskEscape_nil_of_pureSeq ss hP
  | .letStmt lets body isCl _ _ =>
    rw [stmtIsPureSeq_let, Bool.and_eq_true] at hP; rw [stmtNoMaskEscape_let]
    have hF : (if isCl then ([] : List Var) else [].filter (fun v => !lets.any (fun p => p.1 == v))) = [] := by cases isCl <;> rfl
    rw [show exprLetsMentionsAny [] lets = false from rfl, hF]; exact stmtNoMaskEscape_nil_of_pureSeq body hP.2
  | .makeBuffer _ base? _ _ body =>
    rw [stmtIsPureSeq_makeBuffer, Bool.and_eq_true] at hP; rw [stmtNoMaskEscape_makeBuffer]
    rw [show optExprMentionsAny [] base? = false by cases base? <;> rfl]; exact stmtNoMaskEscape_nil_of_pureSeq body hP.2
  | .cloneBuffer _ _ body => rw [stmtIsPureSeq_cloneBuffer] at hP; rw [stmtNoMaskEscape_cloneBuffer]; exact stmtNoMaskEscape_nil_of_pureSeq body hP
  | .transpose _ _ _ body => rw [stmtIsPureSeq_transpose] at hP; rw [stmtNoMaskEscape_transpose]; exact stmtNoMaskEscape_nil_of_pureSeq body hP
  | .loop _ _ _ _ body => rw [stmtIsPureSeq_loop, Bool.and_eq_true] at hP; rw [stmtNoMaskEscape_loop]; exact stmtNoMaskEscape_nil_of_pureSeq body hP.2
  | .allocate _ _ _ _ body => rw [stmtIsPureSeq_allocate, Bool.and_eq_true] at hP; rw [stmtNoMaskEscape_allocate]; exact stmtNoMaskEscape_nil_of_pureSeq body hP.2
  | .cropBuffer _ _ _ body => rw [stmtIsPureSeq_cropBuffer, Bool.and_eq_true] at hP; rw [stmtNoMaskEscape_cropBuffer]; exact stmtNoMaskEscape_nil_of_pureSeq body hP.2
  | .cropDim _ _ _ _ body => rw [stmtIsPureSeq_cropDim, Bool.and_eq_true] at hP; rw [stmtNoMaskEscape_cropDim]; exact stmtNoMaskEscape_nil_of_pureSeq body hP.2
  | .sliceBuffer _ _ _ body => rw [stmtIsPureSeq_sliceBuffer, Bool.and_eq_true] at hP; rw [stmtNoMaskEscape_sliceBuffer]; exact stmtNoMaskEscape_nil_of_pureSeq body hP.2
  | .sliceDim _ _ _ _ body => rw [stmtIsPureSeq_sliceDim, Bool.and_eq_true] at hP; rw [stmtNoMaskEscape_sliceDim]; exact stmtNoMaskEscape_nil_of_pureSeq body hP.2
termination_by structural s

theorem stmtListNoMaskEscape_nil_of_pureSeq (ss : List Stmt) (hP : stmtListIsPureSeq ss = true) : stmtListNoMaskEscape [] ss = true := by
  match ss with
  | [] => rfl
  | s :: rest =>
    simp only [stmtListIsPureSeq, stmtListNoMaskEscape, Bool.and_eq_true] at hP ⊢
    exact ⟨stmtNoMaskEscape_nil_of_pureSeq s hP.1, stmtListNoMaskEscape_nil_of_pureSeq rest hP.2⟩
termination_by structural ss
end

/-! #### 4.2 `.clone` / `.crop` Compatibility Lemmas -/

theorem cropBuffer_of_subbox {b : BufferVal} {rawDimsB : List DimVal}
    (hLen : b.dims.length = rawDimsB.length)
    (hSub : ∀ (i : Nat) (dA dB : DimVal), b.dims[i]? = some dA → rawDimsB[i]? = some dB →
      dA.stride = dB.stride ∧ dA.foldFactor = dB.foldFactor ∧ dA.min ≤ dB.min ∧ dB.min ≤ dB.max ∧ dB.max ≤ dA.max) :
    b.cropBuffer (rawDimsB.map fun d => (some d.min, some d.max)) = { b with dims := rawDimsB } := by
  unfold BufferVal.cropBuffer
  have hAux : ∀ (k : Nat) (curDims ds : List DimVal),
      curDims.length = b.dims.length → k + ds.length = rawDimsB.length →
      (∀ i < k, curDims[i]? = rawDimsB[i]?) → (∀ i, k ≤ i → curDims[i]? = b.dims[i]?) →
      (∀ j < ds.length, ds[j]? = rawDimsB[k + j]?) →
      ((ds.map fun d => (some d.min, some d.max)).zipIdx k).foldl
        (fun cur ((lo?, hi?), d) => if lo?.isSome || hi?.isSome then let old := cur.dim d; cur.cropDim d (lo?.getD old.min) (hi?.getD old.max) else cur)
        { b with dims := curDims } = { b with dims := rawDimsB } := by
    intro k curDims ds; induction ds generalizing k curDims with
    | nil =>
      intro hCL hKL hPre _ _; simp only [List.length_nil, Nat.add_zero] at hKL
      simp only [List.map_nil, List.zipIdx_nil, List.foldl_nil]; congr 1; apply List.ext_getElem?; intro i
      by_cases hi : i < rawDimsB.length <;> [exact hPre i (by omega); rw [List.getElem?_eq_none (by omega), List.getElem?_eq_none (by omega)]]
    | cons d rest ih =>
      intro hCL hKL hPre hPost hDs; simp only [List.length_cons] at hKL
      simp only [List.map_cons, List.zipIdx_cons, List.foldl_cons, Option.isSome_some, Bool.or_self, ↓reduceIte, Option.getD_some]
      have hkLt : k < curDims.length := by omega
      have hdEq : rawDimsB[k]? = some d := by simpa using (hDs 0 (by simp)).symm
      have haEq : b.dims[k]? = some b.dims[k] := List.getElem?_eq_getElem (by omega)
      have hcurK : curDims[k] = b.dims[k] := Option.some.inj ((List.getElem?_eq_getElem hkLt).symm.trans ((hPost k (Nat.le_refl k)).trans haEq))
      obtain ⟨hStr, hFld, hMin, hMid, hMax⟩ := hSub k b.dims[k] d haEq hdEq
      have hStep : ({ b with dims := curDims } : BufferVal).cropDim k d.min d.max = { b with dims := curDims.set k d } := by
        unfold BufferVal.cropDim; simp only [hkLt, ↓reduceDIte, hcurK]
        have hDimEq : DimVal.mk d.min d.max b.dims[k].stride b.dims[k].foldFactor = d := by cases d; dsimp only at hStr hFld ⊢; rw [hStr, hFld]
        simp only [show max d.min b.dims[k].min = d.min by omega, show min d.max b.dims[k].max = d.max by omega,
          show ¬ (d.max < d.min) by omega, ↓reduceIte, hDimEq]
      rw [hStep]
      exact ih (k + 1) (curDims.set k d) (by simp [hCL]) (by omega)
        (fun i hi => by by_cases hik : i = k <;> [(subst hik; rw [List.getElem?_set_self hkLt, hdEq]); (rw [List.getElem?_set_ne (Ne.symm hik)]; exact hPre i (by omega))])
        (fun i hi => by rw [List.getElem?_set_ne (by omega)]; exact hPost i (by omega))
        (fun j hj => by simpa [Nat.add_assoc, Nat.add_comm 1 j] using hDs (j + 1) (by simp; omega))
  exact hAux 0 b.dims rawDimsB rfl (by omega) (fun _ hi => by omega) (fun _ _ => rfl) (fun _ _ => by rw [Nat.zero_add])

private theorem foldlM_snoc_pure_ok_iff {α β : Type} {f : RuntimeState → α → Except EvalError (β × RuntimeState)}
    {st : RuntimeState} :
    ∀ {xs : List α} {ys : List β}, (∀ x ∈ xs, ∀ y s', f st x = .ok (y, s') → s' = st) →
      (xs.foldlM (fun (acc, s) x => do let (y, s') ← f s x; .ok (acc ++ [y], s')) ([], st) = .ok (ys, st) ↔
        ys.length = xs.length ∧ ∀ (i : Nat) (x : α) (y : β), xs[i]? = some x → ys[i]? = some y → f st x = .ok (y, st)) := by
  have hAux : ∀ (xs : List α) (acc ys : List β), (∀ x ∈ xs, ∀ y s', f st x = .ok (y, s') → s' = st) →
      (xs.foldlM (fun (acc, s) x => do let (y, s') ← f s x; .ok (acc ++ [y], s')) (acc, st) = .ok (ys, st) ↔
        ∃ tail, ys = acc ++ tail ∧ tail.length = xs.length ∧ ∀ (i : Nat) (x : α) (y : β), xs[i]? = some x → tail[i]? = some y → f st x = .ok (y, st)) := by
    intro xs; induction xs with
    | nil =>
      intro acc ys _; simp only [List.foldlM_nil, pure, Except.pure, Except.ok.injEq, Prod.mk.injEq, and_true]
      exact ⟨fun h => ⟨[], by simp [h], rfl, fun _ _ _ h => by simp at h⟩, fun ⟨t, _, hL, _⟩ => by cases t <;> simp_all⟩
    | cons x rest ih =>
      intro acc ys hP; simp only [List.foldlM_cons, bind_except_eq_ok, Except.ok.injEq, Prod.mk.injEq, Prod.exists]
      constructor
      · rintro ⟨_, _, ⟨y0, s1, hfx, rfl, rfl⟩, hR⟩
        have := hP x List.mem_cons_self y0 s1 hfx; subst s1
        obtain ⟨t', hEq, hLen, hGet⟩ := (ih (acc ++ [y0]) ys fun a ha => hP a (List.mem_cons_of_mem _ ha)).mp hR
        refine ⟨y0 :: t', by simpa using hEq, by simp [hLen], fun i a b ha hb => ?_⟩
        cases i with | zero => simp at ha hb; subst ha; subst hb; exact hfx | succ i' => exact hGet i' a b ha hb
      · rintro ⟨t, hEq, hLen, hGet⟩; cases t with | nil => simp at hLen | cons y0 t' =>
          exact ⟨acc ++ [y0], st, ⟨y0, st, hGet 0 x y0 rfl rfl, rfl, rfl⟩,
            (ih (acc ++ [y0]) ys fun a ha => hP a (List.mem_cons_of_mem _ ha)).mpr
              ⟨t', by simpa using hEq, by simpa using hLen, fun i a b ha hb => hGet (i + 1) a b ha hb⟩⟩
  intro xs ys hP; rw [hAux xs [] ys hP]
  exact ⟨fun ⟨_, hEq, hL, hG⟩ => by simp at hEq; subst ys; exact ⟨hL, hG⟩, fun ⟨hL, hG⟩ => ⟨ys, by simp, hL, hG⟩⟩

private theorem evalDimExpr_crop_ok_iff {fnEnv : PureExprEnv} {td : TaskId → Bool} {env : Env}
    {st st' : RuntimeState} {loE hiE : Expr} {dv : DimVal} (hPLo : isPureExpr loE = true) (hPHi : isPureExpr hiE = true) :
    evalDimExpr fnEnv td env st ⟨⟨some loE, some hiE⟩, none, none⟩ 1 DimVal.unfolded = .ok (dv, st') ↔
      evalPureInt fnEnv env loE = .ok dv.min ∧ evalPureInt fnEnv env hiE = .ok dv.max ∧
      dv.stride = 1 ∧ dv.foldFactor = DimVal.unfolded ∧ st' = st := by
  rcases dv with ⟨lo, hi, s, f⟩
  simp only [evalDimExpr, evalIntervalExpr, evalOptIntExpr, bind_except_eq_ok, Prod.exists,
    evalIntExpr_ok_iff_evalPureInt_ok hPLo, evalIntExpr_ok_iff_evalPureInt_ok hPHi, Except.ok.injEq, Prod.mk.injEq, DimVal.mk.injEq]
  constructor
  · rintro ⟨_, _, ⟨_, _, ⟨h1, hs1⟩, _, _, ⟨h2, hs2⟩, rfl, hs3⟩, _, _, ⟨rfl, hs4⟩, _, _, ⟨rfl, hs5⟩, ⟨rfl, rfl, rfl, rfl⟩, hs6⟩
    subst_vars; exact ⟨h1, h2, rfl, rfl, rfl⟩
  · rintro ⟨h1, h2, rfl, rfl, rfl⟩
    exact ⟨⟨lo, hi⟩, _, ⟨lo, _, ⟨h1, rfl⟩, hi, _, ⟨h2, rfl⟩, rfl, rfl⟩, 1, _, ⟨rfl, rfl⟩, DimVal.unfolded, _, ⟨rfl, rfl⟩, ⟨rfl, rfl, rfl, rfl⟩, rfl⟩

private theorem evalOptIntervalExpr_crop_ok_iff {fnEnv : PureExprEnv} {td : TaskId → Bool} {env : Env}
    {st st' : RuntimeState} {loE hiE : Expr} {pair : Option Int × Option Int} (hPLo : isPureExpr loE = true) (hPHi : isPureExpr hiE = true) :
    evalOptIntervalExpr fnEnv td env st ⟨some loE, some hiE⟩ = .ok (pair, st') ↔
      ∃ lo hi, evalPureInt fnEnv env loE = .ok lo ∧ evalPureInt fnEnv env hiE = .ok hi ∧ pair = (some lo, some hi) ∧ st' = st := by
  unfold evalOptIntervalExpr; simp only [bind, Except.bind]; constructor
  · intro h
    split_ok h : evalIntExpr fnEnv td env st loE => ⟨lo, s1⟩, h1; obtain ⟨hp1, hS1⟩ := (evalIntExpr_ok_iff_evalPureInt_ok hPLo).mp h1; subst s1
    split_ok h : evalIntExpr fnEnv td env st hiE => ⟨hi, s2⟩, h2; obtain ⟨hp2, hS2⟩ := (evalIntExpr_ok_iff_evalPureInt_ok hPHi).mp h2; subst s2
    peel_monad at h; exact ⟨lo, hi, hp1, hp2, h.1.symm, h.2.symm⟩
  · rintro ⟨lo, hi, h1, h2, rfl, rfl⟩; simp only [(evalIntExpr_ok_iff_evalPureInt_ok hPLo).mpr ⟨h1, rfl⟩, (evalIntExpr_ok_iff_evalPureInt_ok hPHi).mpr ⟨h2, rfl⟩]

private theorem evalOptIntExpr_pure_st {fnEnv : PureExprEnv} {td : TaskId → Bool} {env : Env} {st st' : RuntimeState}
    {e? : Option Expr} {defV v : Int} (hp : isPureOptExpr e? = true) (h : evalOptIntExpr fnEnv td env st e? defV = .ok (v, st')) : st' = st := by
  cases e? with | none => unfold evalOptIntExpr at h; peel_monad at h; exact h.2.symm | some _ => exact ((evalIntExpr_ok_iff_evalPureInt_ok hp).mp h).2

private theorem evalDimExpr_pure_st {fnEnv : PureExprEnv} {td : TaskId → Bool} {env : Env} {st st' : RuntimeState}
    {d : DimExpr} {ds df : Int} {dv : DimVal} (hp : isPureDimExpr d = true) (h : evalDimExpr fnEnv td env st d ds df = .ok (dv, st')) : st' = st := by
  rcases d with ⟨⟨min?, max?⟩, str?, fl?⟩; simp only [isPureDimExpr, isPureIntervalExpr, isPureOptExpr] at hp; simp_bool at hp
  unfold evalDimExpr evalIntervalExpr at h; cases min? <;> cases max? <;> simp only [bind, Except.bind] at h <;> try cases h
  rename_i loE hiE
  split_ok h : evalIntExpr fnEnv td env st loE => ⟨_, s1⟩, h1; have := ((evalIntExpr_ok_iff_evalPureInt_ok hp.1.1.1).mp h1).2; subst s1
  split_ok h : evalIntExpr fnEnv td env st hiE => ⟨_, s2⟩, h2; have := ((evalIntExpr_ok_iff_evalPureInt_ok hp.1.1.2).mp h2).2; subst s2
  split_ok h : evalOptIntExpr fnEnv td env st str? ds => ⟨_, s3⟩, h3; have := evalOptIntExpr_pure_st hp.1.2 h3; subst s3
  split_ok h : evalOptIntExpr fnEnv td env st fl? df => ⟨_, s4⟩, h4; peel_monad at h; rw [← h.2]; exact evalOptIntExpr_pure_st hp.2 h4

private theorem crop_dim_shape {d : DimExpr}
    (hSh : d.stride.isNone = true ∧ d.foldFactor.isNone = true ∧ d.bounds.min.isSome = true ∧ d.bounds.max.isSome = true) (hP : isPureDimExpr d = true) :
    ∃ loE hiE, d = ⟨⟨some loE, some hiE⟩, none, none⟩ ∧ isPureExpr loE = true ∧ isPureExpr hiE = true := by
  rcases d with ⟨⟨min?, max?⟩, str?, fl?⟩
  cases str? <;> [skip; simp at hSh]; cases fl? <;> [skip; simp at hSh]; cases min? <;> [simp at hSh; skip]; cases max? <;> [simp at hSh; skip]
  simp only [isPureDimExpr, isPureIntervalExpr, isPureOptExpr] at hP; simp_bool at hP; exact ⟨_, _, rfl, hP.1.1.1, hP.1.1.2⟩

private theorem evalOptIntervalExpr_crop_pure_st {fnEnv : PureExprEnv} {td : TaskId → Bool} {env : Env} {st : RuntimeState}
    {dimsB : List DimExpr} (hSh : ∀ dB ∈ dimsB, dB.stride.isNone = true ∧ dB.foldFactor.isNone = true ∧ dB.bounds.min.isSome = true ∧ dB.bounds.max.isSome = true)
    (hP : ∀ dB ∈ dimsB, isPureDimExpr dB = true) :
    ∀ iv ∈ dimsB.map (·.bounds), ∀ p s', evalOptIntervalExpr fnEnv td env st iv = .ok (p, s') → s' = st := by
  intro iv hiv _ _ hIv; obtain ⟨dB, hdB, rfl⟩ := List.mem_map.mp hiv
  obtain ⟨_, _, rfl, hPL, hPH⟩ := crop_dim_shape (hSh _ hdB) (hP _ hdB)
  obtain ⟨_, _, _, _, _, hSt⟩ := (evalOptIntervalExpr_crop_ok_iff hPL hPH).mp hIv; exact hSt

theorem evalOptIntervalList_of_evalDimExprs_crop (fnEnv : PureExprEnv) (td : TaskId → Bool) (env : Env) (st : RuntimeState) :
    ∀ {dimsB : List DimExpr} {rawDimsB : List DimVal},
      (∀ dB ∈ dimsB, dB.stride.isNone = true ∧ dB.foldFactor.isNone = true ∧ dB.bounds.min.isSome = true ∧ dB.bounds.max.isSome = true) →
      evalDimExprs fnEnv td env st dimsB 1 DimVal.unfolded = .ok (rawDimsB, st) →
      (∀ dB ∈ dimsB, isPureDimExpr dB = true) →
      evalOptIntervalList fnEnv td env st (dimsB.map (·.bounds)) = .ok (rawDimsB.map (fun d => (some d.min, some d.max)), st) ∧
      (∀ d ∈ rawDimsB, d.stride = 1 ∧ d.foldFactor = DimVal.unfolded) := by
  intro dimsB rawDimsB hSh hEv hP; unfold evalDimExprs at hEv; unfold evalOptIntervalList
  obtain ⟨hLen, hGet⟩ := (foldlM_snoc_pure_ok_iff (f := fun s d => evalDimExpr fnEnv td env s d 1 DimVal.unfolded) fun d hd _ _ => evalDimExpr_pure_st (hP d hd)).mp hEv
  have hElem : ∀ (i : Nat) (dB : DimExpr) (dv : DimVal), dimsB[i]? = some dB → rawDimsB[i]? = some dv →
      dv.stride = 1 ∧ dv.foldFactor = DimVal.unfolded ∧ evalOptIntervalExpr fnEnv td env st dB.bounds = .ok ((some dv.min, some dv.max), st) := by
    intro i dB dv hd hdv; have hm := List.mem_of_getElem? hd
    obtain ⟨_, _, rfl, hPL, hPH⟩ := crop_dim_shape (hSh _ hm) (hP _ hm)
    obtain ⟨h1, h2, hS, hF, _⟩ := (evalDimExpr_crop_ok_iff hPL hPH).mp (hGet i _ dv hd hdv)
    exact ⟨hS, hF, (evalOptIntervalExpr_crop_ok_iff hPL hPH).mpr ⟨dv.min, dv.max, h1, h2, rfl, rfl⟩⟩
  refine ⟨(foldlM_snoc_pure_ok_iff (evalOptIntervalExpr_crop_pure_st hSh hP)).mpr ⟨by simp [hLen], fun i iv pair hiv hp => ?_⟩, fun dv hdv => ?_⟩
  · rw [List.getElem?_map] at hiv hp; cases hd : dimsB[i]? with | none => simp [hd] at hiv | some dB =>
      cases hdv : rawDimsB[i]? with | none => simp [hdv] at hp | some dv =>
        simp only [hd, hdv, Option.map_some, Option.some.injEq] at hiv hp; subst iv; subst pair; exact (hElem i dB dv hd hdv).2.2
  · obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hdv
    have h := hElem i (dimsB[i]'(hLen ▸ hi)) rawDimsB[i] (List.getElem?_eq_getElem _) (List.getElem?_eq_getElem hi); exact ⟨h.1, h.2.1⟩

theorem evalDimExprs_of_evalOptIntervalList_crop (fnEnv : PureExprEnv) (td : TaskId → Bool) (env : Env) (st : RuntimeState) :
    ∀ {dimsB : List DimExpr} {evBnds : List (Option Int × Option Int)},
      (∀ dB ∈ dimsB, dB.stride.isNone = true ∧ dB.foldFactor.isNone = true ∧ dB.bounds.min.isSome = true ∧ dB.bounds.max.isSome = true) →
      (∀ dB ∈ dimsB, isPureDimExpr dB = true) →
      evalOptIntervalList fnEnv td env st (dimsB.map (·.bounds)) = .ok (evBnds, st) →
      ∃ rawDimsB : List DimVal, evalDimExprs fnEnv td env st dimsB 1 DimVal.unfolded = .ok (rawDimsB, st) ∧
        evBnds = rawDimsB.map (fun d => (some d.min, some d.max)) ∧ (∀ d ∈ rawDimsB, d.stride = 1 ∧ d.foldFactor = DimVal.unfolded) := by
  intro dimsB evBnds hSh hP hEv; unfold evalOptIntervalList at hEv; unfold evalDimExprs
  obtain ⟨hLen, hGet⟩ := (foldlM_snoc_pure_ok_iff (evalOptIntervalExpr_crop_pure_st hSh hP)).mp hEv; simp only [List.length_map] at hLen
  let rawDimsB := evBnds.map fun p => DimVal.mk (p.1.getD 0) (p.2.getD 0) 1 DimVal.unfolded
  have hPair : ∀ (i : Nat) (dB : DimExpr) (p : Option Int × Option Int), dimsB[i]? = some dB → evBnds[i]? = some p →
      ∃ lo hi, p = (some lo, some hi) ∧ evalDimExpr fnEnv td env st dB 1 DimVal.unfolded = .ok (⟨lo, hi, 1, DimVal.unfolded⟩, st) := by
    intro i dB p hd hp; have hm := List.mem_of_getElem? hd
    obtain ⟨_, _, rfl, hPL, hPH⟩ := crop_dim_shape (hSh _ hm) (hP _ hm)
    obtain ⟨lo, hi, h1, h2, hEq, _⟩ := (evalOptIntervalExpr_crop_ok_iff hPL hPH).mp (hGet i _ p (by simp [List.getElem?_map, hd]) hp)
    exact ⟨lo, hi, hEq, (evalDimExpr_crop_ok_iff hPL hPH).mpr ⟨h1, h2, rfl, rfl, rfl⟩⟩
  refine ⟨rawDimsB, (foldlM_snoc_pure_ok_iff (f := fun s d => evalDimExpr fnEnv td env s d 1 DimVal.unfolded) fun d hd _ _ => evalDimExpr_pure_st (hP d hd)).mpr
    ⟨by simp [rawDimsB, hLen], fun i dB dv hd hdv => ?_⟩, ?_, fun d hd => by obtain ⟨_, _, rfl⟩ := List.mem_map.mp hd; exact ⟨rfl, rfl⟩⟩
  · rw [List.getElem?_map] at hdv; cases hp : evBnds[i]? with | none => simp [hp] at hdv | some p =>
      simp only [hp, Option.map_some, Option.some.injEq] at hdv; obtain ⟨_, _, rfl, hDim⟩ := hPair i dB p hd hp; simpa [← hdv] using hDim
  · apply List.ext_getElem?; intro i; simp only [rawDimsB, List.getElem?_map]
    cases hp : evBnds[i]? with | none => rfl | some p =>
      have hi : i < dimsB.length := hLen ▸ (List.getElem?_eq_some_iff.mp hp).1
      obtain ⟨_, _, rfl, _⟩ := hPair i dimsB[i] p (List.getElem?_eq_getElem hi) hp; rfl

theorem evalDimExprs_getElem? (fnEnv : PureExprEnv) (td : TaskId → Bool) (env : Env) (st : RuntimeState) :
    ∀ {dims : List DimExpr} {vals : List DimVal}, (∀ d ∈ dims, isPureDimExpr d = true) →
      evalDimExprs fnEnv td env st dims 1 DimVal.unfolded = .ok (vals, st) →
      vals.length = dims.length ∧ ∀ (i : Nat) (de : DimExpr) (dv : DimVal),
        dims[i]? = some de → vals[i]? = some dv → evalDimExpr fnEnv td env st de 1 DimVal.unfolded = .ok (dv, st) :=
  fun hP hEv => by unfold evalDimExprs at hEv; exact (foldlM_snoc_pure_ok_iff (f := fun s d => evalDimExpr fnEnv td env s d 1 DimVal.unfolded) fun d hd _ _ => evalDimExpr_pure_st (hP d hd)).mp hEv

theorem checkDimCropCompat_eval {fnEnv : PureExprEnv} {td : TaskId → Bool} {env : Env} {st : RuntimeState}
    {dA dB : DimExpr} {vA vB : DimVal} (hPA : isPureDimExpr dA = true) (hPB : isPureDimExpr dB = true)
    (hC : checkDimCropCompat dA dB = true)
    (hEvA : evalDimExpr fnEnv td env st dA 1 DimVal.unfolded = .ok (vA, st))
    (hEvB : evalDimExpr fnEnv td env st dB 1 DimVal.unfolded = .ok (vB, st)) :
    vA.stride = 1 ∧ vA.foldFactor = DimVal.unfolded ∧ vB.stride = 1 ∧ vB.foldFactor = DimVal.unfolded ∧
    vA.min ≤ vB.min ∧ vB.min ≤ vB.max ∧ vB.max ≤ vA.max := by
  rcases dA with ⟨⟨minA?, maxA?⟩, strA?, flA?⟩; rcases dB with ⟨⟨minB?, maxB?⟩, strB?, flB?⟩; unfold checkDimCropCompat at hC
  cases strA? <;> [skip; simp at hC]; cases flA? <;> [skip; simp at hC]; cases strB? <;> [skip; simp at hC]; cases flB? <;> [skip; simp at hC]
  cases minA? <;> [simp at hC; skip]; cases maxA? <;> [simp at hC; skip]; cases minB? <;> [simp at hC; skip]; cases maxB? <;> [simp at hC; skip]
  simp only [Option.isNone_none, Bool.true_and] at hC; simp_bool at hC
  simp only [isPureDimExpr, isPureIntervalExpr, isPureOptExpr] at hPA hPB; simp_bool at hPA hPB
  obtain ⟨hp1, hp2, hSA, hFA, _⟩ := (evalDimExpr_crop_ok_iff hPA.1.1.1 hPA.1.1.2).mp hEvA
  obtain ⟨hp3, hp4, hSB, hFB, _⟩ := (evalDimExpr_crop_ok_iff hPB.1.1.1 hPB.1.1.2).mp hEvB
  exact ⟨hSA, hFA, hSB, hFB, proveLe_sound hPA.1.1.1 hPB.1.1.1 hC.1.1 hp1 hp3,
    proveLe_sound hPB.1.1.1 hPB.1.1.2 hC.2 hp3 hp4, proveLe_sound hPB.1.1.2 hPA.1.1.2 hC.1.2 hp4 hp2⟩

/-! #### 4.3 `StateRel` & `Phase1Inv` Frame Combinators and Target Block (`checkStmtsForInPlace`) -/

section StateRelCombinators
variable {n₀ : Nat} {φ φ' : AllocId → Option AllocId}
  {mask mask' : AllocId → Coord → Prop} {tracked : List Var} {stOpt stOrig : RuntimeState}

/-- Transport `StateRel` across heap updates preserving non-heap runtime state fields. -/
theorem StateRel.withHeaps {hOpt' hOrig' : Heap} (hSt : StateRel n₀ φ mask stOpt stOrig) (hH : HeapRel n₀ φ' mask' hOpt' hOrig') :
    StateRel n₀ φ' mask' { stOpt with heap := hOpt' } { stOrig with heap := hOrig' } := ⟨hH, hSt.2.1, hSt.2.2.1, hSt.2.2.2⟩
/-- Transport `StateRel` across an opt-side heap update preserving non-heap state fields. -/
theorem StateRel.withHeapOpt {hOpt' : Heap} (hSt : StateRel n₀ φ mask stOpt stOrig) (hH : HeapRel n₀ φ' mask' hOpt' stOrig.heap) :
    StateRel n₀ φ' mask' { stOpt with heap := hOpt' } stOrig := ⟨hH, hSt.2.1, hSt.2.2.1, hSt.2.2.2⟩
/-- Transport `StateRel` across an orig-side heap update preserving non-heap state fields. -/
theorem StateRel.withHeapOrig {hOrig' : Heap} (hSt : StateRel n₀ φ mask stOpt stOrig) (hH : HeapRel n₀ φ' mask' stOpt.heap hOrig') :
    StateRel n₀ φ' mask' stOpt { stOrig with heap := hOrig' } := ⟨hH, hSt.2.1, hSt.2.2.1, hSt.2.2.2⟩

/-- Transport `StateRel` across a fresh untouched allocation on the original heap. -/
theorem StateRel.allocOrig {dims : List DimVal} {es : Int} {storage : MemoryType}
    {idNew : AllocId} {bufNew : BufferVal} {hNewOrig : Heap}
    (hSt : StateRel n₀ φ mask stOpt stOrig) (hAlloc : stOrig.heap.alloc dims es storage = (idNew, bufNew, hNewOrig)) :
    StateRel n₀ φ mask stOpt { stOrig with heap := hNewOrig } := by
  simp only [Heap.alloc, Prod.mk.injEq] at hAlloc; rcases hAlloc with ⟨_, _, rfl⟩
  exact hSt.withHeapOrig {
    n0_le_opt := hSt.1.n0_le_opt, n0_le_orig := Nat.le_trans hSt.1.n0_le_orig (by simp)
    init_fixed := fun id hid => by obtain ⟨h1, h2, h3⟩ := hSt.1.init_fixed id hid; exact ⟨h1, h2, by unfold Heap.get?; rw [List.getElem?_append_left (Nat.lt_of_lt_of_le hid hSt.1.n0_le_orig)]; exact h3⟩
    dom_lt := fun id1 id2 hφ => let hD := hSt.1.dom_lt id1 id2 hφ; ⟨hD.1, Nat.lt_of_lt_of_le hD.2 (by simp)⟩
    inj := hSt.1.inj, mask_fresh := hSt.1.mask_fresh
    alloc_rel := fun id1 id2 a1 a2 hφ hG1 hG2 => by unfold Heap.get? at hG2; rw [List.getElem?_append_left (hSt.1.dom_lt id1 id2 hφ).2] at hG2; exact hSt.1.alloc_rel id1 id2 a1 a2 hφ hG1 hG2
  }

private theorem valRel_hasAllocId_opt {id1 : AllocId} {r1 r2 : RuntimeVal}
    (hVR : ValRel φ r1 r2) (hHas : ValHasAllocId id1 r1) : ∃ id2, φ id1 = some id2 := by
  cases r1 <;> cases r2 <;> simp only [ValRel, ValHasAllocId] at hVR hHas
  · rename_i _ b2; have hBk := hVR.2.2.2; rw [hHas] at hBk; cases h : b2.backing <;> simp [h, BackingRel] at hBk; exact ⟨_, hBk⟩
  · rename_i p1 p2; cases p1 <;> [cases hHas; cases p2 <;> [cases hVR; (rename_i q2; have hBk := hVR.2; rw [hHas] at hBk; cases h : q2.backing <;> simp [h, BackingRel] at hBk; exact ⟨_, hBk⟩)]]

private theorem valRel_hasAllocId_orig {id2 : AllocId} {r1 r2 : RuntimeVal}
    (hVR : ValRel φ r1 r2) (hHas : ValHasAllocId id2 r2) : ∃ id1, φ id1 = some id2 := by
  cases r1 <;> cases r2 <;> simp only [ValRel, ValHasAllocId] at hVR hHas
  · rename_i b1 _; have hBk := hVR.2.2.2; rw [hHas] at hBk; cases h : b1.backing <;> simp [h, BackingRel] at hBk; exact ⟨_, hBk⟩
  · rename_i p1 p2; cases p2 <;> [cases hHas; cases p1 <;> [cases hVR; (rename_i q1; have hBk := hVR.2; rw [hHas] at hBk; cases h : q1.backing <;> simp [h, BackingRel] at hBk; exact ⟨_, hBk⟩)]]

/-- Any fresh opt-side allocation id (`≥ stOpt.heap.allocs.length`) is absent from `envOpt`. -/
theorem StateRel.freshIdOpt_absent {envOpt envOrig : Env}
    (hSt : StateRel n₀ φ mask stOpt stOrig) (hE : EnvRel n₀ φ mask tracked stOpt.heap envOpt envOrig)
    {idOpt : AllocId} (hGe : stOpt.heap.allocs.length ≤ idOpt.id) : ∀ v rv, envOpt v = some rv → ¬ ValHasAllocId idOpt rv := by
  intro v rv hv hHas; have hVR := hE.val_rel v; rw [hv] at hVR
  cases h2 : envOrig v <;> rw [h2] at hVR <;> [exact hVR.elim; (obtain ⟨_, hφ⟩ := valRel_hasAllocId_opt hVR hHas; have := (hSt.1.dom_lt _ _ hφ).1; omega)]

/-- Any fresh orig-side allocation id (`≥ stOrig.heap.allocs.length`) is absent from `envOrig`. -/
theorem StateRel.freshIdOrig_absent {envOpt envOrig : Env}
    (hSt : StateRel n₀ φ mask stOpt stOrig) (hE : EnvRel n₀ φ mask tracked stOpt.heap envOpt envOrig)
    {idOrig : AllocId} (hGe : stOrig.heap.allocs.length ≤ idOrig.id) : ∀ v rv, envOrig v = some rv → ¬ ValHasAllocId idOrig rv := by
  intro v rv hv hHas; have hVR := hE.val_rel v; rw [hv] at hVR
  cases h1 : envOpt v <;> rw [h1] at hVR <;> [exact hVR.elim; (obtain ⟨_, hφ⟩ := valRel_hasAllocId_orig hVR hHas; have := (hSt.1.dom_lt _ _ hφ).2; omega)]
end StateRelCombinators

private theorem eraseVars_set_of_not_mem_local {ws : List Var} {env : Env} {sym : Var} {rv : RuntimeVal}
    (h : sym ∉ ws) : eraseVars ws (env.set sym rv) = (eraseVars ws env).set sym rv := by
  funext v; unfold eraseVars; by_cases hvs : v = sym <;> [(subst v; simp [varIn_eq_false.mpr h, Env.set_same]); simp [Env.set_ne _ _ hvs]]

private theorem eraseVars_set_of_mem_cons_local {ws : List Var} {env : Env} {sym : Var} {rv : RuntimeVal} :
    eraseVars (sym :: ws.filter (· != sym)) (env.set sym rv) = eraseVars (sym :: ws) env := by
  funext v; unfold eraseVars; by_cases hvs : v = sym
  · subst v; simp [varIn_eq_true]
  · simp only [Env.set_ne _ _ hvs, show varIn (sym :: ws.filter (· != sym)) v = varIn (sym :: ws) v from Bool.eq_iff_iff.mpr (by simp [varIn_eq_true, List.mem_filter, hvs])]

private theorem envRel_eraseVars_cons {n₀ : Nat} {φ : AllocId → Option AllocId}
    {mask : AllocId → Coord → Prop} {tracked : List Var} {hOpt : Heap} {envOpt envOrig : Env} {ws : List Var} (sym : Var)
    (hE : EnvRel n₀ φ mask tracked hOpt (eraseVars ws envOpt) (eraseVars ws envOrig)) :
    EnvRel n₀ φ mask tracked hOpt (eraseVars (sym :: ws) envOpt) (eraseVars (sym :: ws) envOrig) := by
  have hLift : ∀ {v rv}, eraseVars (sym :: ws) envOpt v = some rv → eraseVars ws envOpt v = some rv := fun {v _} hv => by
    by_cases hmem : v ∈ sym :: ws <;> [(rw [eraseVars_eq_none hmem] at hv; cases hv); (rw [eraseVars_eq_self hmem] at hv; rwa [eraseVars_eq_self fun h => hmem (List.mem_cons_of_mem _ h)])]
  refine ⟨fun v => ?_, fun v b hv => hE.mask_ok v b (hLift hv), fun v rv hv => hE.tracked_ok v rv (hLift hv),
    fun v b hv => hE.range_ok v b (hLift hv), fun v rv id a hv => hE.init_live v rv id a (hLift hv)⟩
  by_cases hmem : v ∈ sym :: ws
  · rw [eraseVars_eq_none hmem, eraseVars_eq_none hmem]; trivial
  · have hNot : v ∉ ws := fun h => hmem (List.mem_cons_of_mem _ h)
    rw [eraseVars_eq_self hmem, eraseVars_eq_self hmem]; have hv := hE.val_rel v; rwa [eraseVars_eq_self hNot, eraseVars_eq_self hNot] at hv

/-- Phase-1 bisimulation invariant inside the rewritten `allocate symB` scope before the
    in-place transition `callStmt` executes. -/
structure Phase1Inv (n₀ : Nat) (idA idAOrig idB : AllocId)
    (bufBOpt bufBOrig : BufferVal) (aliasesA aliasesB : List Var)
    (φ : AllocId → Option AllocId) (stOpt stOrig : RuntimeState) (envOpt envOrig : Env) : Prop where
  st_rel : StateRel n₀ φ (fun _ _ => True) stOpt stOrig
  n0_le_idA : n₀ ≤ idA.id
  n0_le_idB : n₀ ≤ idB.id
  phi_idA : φ idA = some idAOrig
  idB_lt : idB.id < stOrig.heap.allocs.length
  idB_fresh_range : ∀ i1, φ i1 ≠ some idB
  compat_AB : ∃ aA aB, stOpt.heap.get? idA = some aA ∧ stOrig.heap.get? idB = some aB ∧ aA.alive = true ∧ aB.alive = true ∧ AllocCompat aA aB
  bufB_opt_bk : bufBOpt.backing = .alloc idA
  bufB_orig_bk : bufBOrig.backing = .alloc idB
  bufB_meta : bufBOpt.elemSize = bufBOrig.elemSize ∧ bufBOpt.dims = bufBOrig.dims ∧ bufBOpt.coordMap = bufBOrig.coordMap
  bufB_range : BufCoordMapInRange bufBOpt
  bufB_nb : ∀ d ∈ bufBOpt.dims, d.stride ≠ 0
  disj_AB : ∀ v, v ∈ aliasesA → v ∉ aliasesB
  aliasesB_eq : ∀ v, v ∈ aliasesB → envOpt v = some (.buf bufBOpt) ∧ envOrig v = some (.buf bufBOrig)
  env_noB_rel : EnvRel n₀ φ (fun _ _ => True) [] stOpt.heap (eraseVars aliasesB envOpt) (eraseVars aliasesB envOrig)
  idA_tracked : ∀ v rv, envOpt v = some rv → ValHasAllocId idA rv → v ∈ aliasesA ∨ v ∈ aliasesB
  idB_absent : ∀ v rv, envOrig v = some rv → ValHasAllocId idB rv → v ∈ aliasesB

theorem buf_isEmpty_false_of_contains {b : BufferVal} {c : Coord} (hNb : ∀ d ∈ b.dims, d.stride ≠ 0) (hc : b.ContainsCoord c) : b.isEmpty = false := by
  unfold BufferVal.isEmpty; rw [List.any_eq_false]; intro d hd; obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hd
  have hCi := hc i b.dims[i] (List.getElem?_eq_getElem hi); have hStr := hNb b.dims[i] (List.getElem_mem hi)
  simp only [DimVal.isEmpty, decide_eq_true_eq]; rcases hCi with h0 | ⟨_, _⟩ <;> [exact absurd h0 hStr; omega]

private theorem mem_zipIdx_of_getElem? {xs : List Var} {i : Nat} {v : Var} (h : xs[i]? = some v) : (v, i) ∈ xs.zipIdx := by
  have hiLt : i < xs.length := (List.getElem?_eq_some_iff.mp h).1
  have hEq : xs.zipIdx[i]'(by simpa using hiLt) = (v, i) := by
    rw [List.getElem_zipIdx, Nat.zero_add, Prod.mk.injEq]; exact ⟨Option.some.inj ((List.getElem?_eq_getElem hiLt).symm.trans h), rfl⟩
  exact hEq ▸ List.getElem_mem _

theorem checkCallForInPlace_inv {aliasesA aliasesB inSyms outSyms : List Var} {attrs : CallAttrs}
    (h : checkCallForInPlace aliasesA aliasesB inSyms outSyms attrs = true) :
    (∀ v ∈ outSyms, v ∉ aliasesA) ∧ (∀ v ∈ inSyms, v ∉ aliasesB) ∧
    (∃ j0 vB, outSyms[j0]? = some vB ∧ vB ∈ aliasesB ∧
      (∀ (j : Nat) (v : Var), outSyms[j]? = some v → v ∈ aliasesB → j = j0) ∧
      (∀ (i : Nat) (v : Var), inSyms[i]? = some v → v ∈ aliasesA → attrs.allowsInPlace j0 i inSyms.length = true)) := by
  unfold checkCallForInPlace at h; simp_bool at h; rcases h with ⟨⟨⟨hOutNoA, hInNoB⟩, _⟩, hMatch⟩
  cases hFilt : (outSyms.zipIdx).filter (fun (v, _) => varIn aliasesB v) with
  | nil => rw [hFilt] at hMatch; cases hMatch
  | cons hd tl => cases tl with | cons _ _ => rw [hFilt] at hMatch; cases hMatch | nil =>
      rcases hd with ⟨vB, j0⟩; rw [hFilt] at hMatch; dsimp only at hMatch
      obtain ⟨hInZip, hvB⟩ := List.mem_filter.mp (hFilt ▸ List.mem_cons_self)
      have hj0 : outSyms[j0]? = some vB := by
        obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hInZip; rw [List.getElem_zipIdx, Prod.mk.injEq] at hgk
        have : k = j0 := by simpa using hgk.2
        subst k; rw [List.getElem?_eq_getElem (by simpa using hk), hgk.1]
      refine ⟨fun v hv => varIn_eq_false.mp (Bool.eq_false_iff.mpr (List.any_eq_false.mp hOutNoA v hv)),
        fun v hv => varIn_eq_false.mp (Bool.eq_false_iff.mpr (List.any_eq_false.mp hInNoB v hv)),
        j0, vB, hj0, varIn_eq_true.mp hvB, fun j v hj hv => ?_, fun i v hi hv => ?_⟩
      · have hFMem : (v, j) ∈ (outSyms.zipIdx).filter (fun (v, _) => varIn aliasesB v) := List.mem_filter.mpr ⟨mem_zipIdx_of_getElem? hj, varIn_eq_true.mpr hv⟩
        rw [hFilt, List.mem_singleton, Prod.mk.injEq] at hFMem; exact hFMem.2
      · simpa [varIn_eq_true.mpr hv] using List.all_eq_true.mp hMatch (v, i) (mem_zipIdx_of_getElem? hi)

theorem lookupBuffers_cons_ok {env : Env} {w : Var} {rest : List Var} {bufs : List BufferVal}
    (h : lookupBuffers env (w :: rest) = .ok bufs) :
    ∃ bw brest, env.lookupBuf w = some bw ∧ lookupBuffers env rest = .ok brest ∧ bufs = bw :: brest := by
  rw [lookupBuffers_cons_map] at h
  cases hw : env.lookupBuf w with | none => simp [hw] at h | some bw =>
    rw [hw] at h; peel_monad at h; rcases h with ⟨brest, hr, rfl⟩; exact ⟨bw, brest, rfl, hr, rfl⟩

theorem lookupBuffers_cons_mk {env : Env} {w : Var} {rest : List Var} {bw : BufferVal} {brest : List BufferVal}
    (hw : env.lookupBuf w = some bw) (hr : lookupBuffers env rest = .ok brest) :
    lookupBuffers env (w :: rest) = .ok (bw :: brest) := by rw [lookupBuffers_cons, hw, hr]

theorem lookupBuffers_getElem? {env : Env} :
    ∀ {syms : List Var} {bufs : List BufferVal}, lookupBuffers env syms = .ok bufs →
      bufs.length = syms.length ∧ ∀ (i : Nat) (v : Var) (b : BufferVal), syms[i]? = some v → bufs[i]? = some b → env.lookupBuf v = some b :=
  lookupBuffers_ok_getElem?

private theorem backingRel_remap_ne {φ : AllocId → Option AllocId} {idA idB : AllocId}
    {bk1 bk2 : BufBacking} (hBk : BackingRel φ bk1 bk2) (hNe : bk1 ≠ .alloc idA) :
    BackingRel (fun id => if id == idA then some idB else φ id) bk1 bk2 := by
  cases bk1 <;> cases bk2 <;> simp only [BackingRel] at hBk ⊢
  · rename_i id1 _; have hNeId : id1 ≠ idA := fun h => hNe (by rw [h]); simp [beq_false_of_ne hNeId, hBk]
  · exact hBk

private theorem valRel_remap_ne {φ : AllocId → Option AllocId} {idA idB : AllocId}
    {r1 r2 : RuntimeVal} (hVR : ValRel φ r1 r2) (hNotA : ¬ ValHasAllocId idA r1) :
    ValRel (fun id => if id == idA then some idB else φ id) r1 r2 := by
  cases r1 <;> cases r2 <;> simp only [ValRel, ValHasAllocId] at hVR hNotA ⊢
  · exact hVR
  · exact ⟨hVR.1, hVR.2.1, hVR.2.2.1, backingRel_remap_ne hVR.2.2.2 hNotA⟩
  · rename_i p1 p2; cases p1 <;> cases p2 <;> simp only at hVR hNotA ⊢; exact ⟨hVR.1, backingRel_remap_ne hVR.2 hNotA⟩
  · exact hVR

private theorem lookupBuf_eraseVars_eq_self {ws : List Var} {env : Env} {v : Var} (h : v ∉ ws) :
    (eraseVars ws env).lookupBuf v = env.lookupBuf v := by simp [Env.lookupBuf, eraseVars_eq_self h]

section Phase1Combinators
variable {n₀ : Nat} {idA idAOrig idB : AllocId}
  {bufBOpt bufBOrig bOpt bOrig : BufferVal}
  {aliasesA aliasesB aliasesA' aliasesB' : List Var} {sym symB v : Var}
  {φ φ' : AllocId → Option AllocId}
  {stOpt stOrig stOpt' stOrig' : RuntimeState} {hNewOrig : Heap}
  {envOpt envOrig envOpt' envOrig' : Env}

/-- Transport `Phase1Inv` across a metadata-preserving state/bijection step while keeping environments and alias sets fixed. -/
theorem Phase1Inv.withState
    (hInv : Phase1Inv n₀ idA idAOrig idB bufBOpt bufBOrig aliasesA aliasesB φ stOpt stOrig envOpt envOrig)
    (hSt' : StateRel n₀ φ' (fun _ _ => True) stOpt' stOrig') (hExt : PhiExt stOpt.heap stOrig.heap φ φ')
    (hM1 : HeapMetaPreserved stOpt.heap stOpt'.heap) (hM2 : HeapMetaPreserved stOrig.heap stOrig'.heap) :
    Phase1Inv n₀ idA idAOrig idB bufBOpt bufBOrig aliasesA aliasesB φ' stOpt' stOrig' envOpt envOrig where
  st_rel := hSt'; n0_le_idA := hInv.n0_le_idA; n0_le_idB := hInv.n0_le_idB; phi_idA := hExt.1 idA idAOrig hInv.phi_idA
  idB_lt := Nat.lt_of_lt_of_le hInv.idB_lt (heapMetaPreserved_length_le hM2)
  idB_fresh_range := fun i1 hEq => (hExt.2 i1 idB hEq).elim (hInv.idB_fresh_range i1) (fun _ => by have := hInv.idB_lt; omega)
  compat_AB := by
    obtain ⟨aA, aB, hGA, hGB, hAlA, hAlB, hComp⟩ := hInv.compat_AB
    obtain ⟨aA', hGA', hDA, hEA, hSA, hAlA'⟩ := hM1 idA aA hGA; obtain ⟨aB', hGB', hDB, hEB, hSB, hAlB'⟩ := hM2 idB aB hGB
    exact ⟨aA', aB', hGA', hGB', hAlA'.trans hAlA, hAlB'.trans hAlB, by rw [hEA, hEB]; exact hComp.1,
      by rw [hSA, hSB]; exact hComp.2.1, by rw [hAlA', hAlB']; exact hComp.2.2.1, by rw [hDA, hDB]; exact hComp.2.2.2⟩
  bufB_opt_bk := hInv.bufB_opt_bk; bufB_orig_bk := hInv.bufB_orig_bk; bufB_meta := hInv.bufB_meta
  bufB_range := hInv.bufB_range; bufB_nb := hInv.bufB_nb; disj_AB := hInv.disj_AB; aliasesB_eq := hInv.aliasesB_eq
  env_noB_rel := envRel_of_step hInv.st_rel.1.n0_le_opt hInv.st_rel.1.mask_fresh hExt hM1 hInv.env_noB_rel
  idA_tracked := hInv.idA_tracked; idB_absent := hInv.idB_absent

theorem phase1Inv_of_before_step
    (hInv : Phase1Inv n₀ idA idAOrig idB bufBOpt bufBOrig aliasesA aliasesB φ stOpt stOrig envOpt envOrig)
    (hSt' : StateRel n₀ φ' (fun _ _ => True) stOpt' stOrig') (hExt : PhiExt stOpt.heap stOrig.heap φ φ')
    (hM1 : HeapMetaPreserved stOpt.heap stOpt'.heap) (hM2 : HeapMetaPreserved stOrig.heap stOrig'.heap) :
    Phase1Inv n₀ idA idAOrig idB bufBOpt bufBOrig aliasesA aliasesB φ' stOpt' stOrig' envOpt envOrig :=
  hInv.withState hSt' hExt hM1 hM2

/-- General frame combinator replacing environments and alias lists on `Phase1Inv` while preserving all 12 static/state/heap fields automatically. -/
theorem Phase1Inv.withEnvAliases
    (hInv : Phase1Inv n₀ idA idAOrig idB bufBOpt bufBOrig aliasesA aliasesB φ stOpt stOrig envOpt envOrig)
    (hDisj : ∀ v, v ∈ aliasesA' → v ∉ aliasesB')
    (hAliasesB : ∀ v, v ∈ aliasesB' → envOpt' v = some (.buf bufBOpt) ∧ envOrig' v = some (.buf bufBOrig))
    (hEnvNoB : EnvRel n₀ φ (fun _ _ => True) [] stOpt.heap (eraseVars aliasesB' envOpt') (eraseVars aliasesB' envOrig'))
    (hIdA : ∀ v rv, envOpt' v = some rv → ValHasAllocId idA rv → v ∈ aliasesA' ∨ v ∈ aliasesB')
    (hIdB : ∀ v rv, envOrig' v = some rv → ValHasAllocId idB rv → v ∈ aliasesB') :
    Phase1Inv n₀ idA idAOrig idB bufBOpt bufBOrig aliasesA' aliasesB' φ stOpt stOrig envOpt' envOrig' :=
  ⟨hInv.st_rel, hInv.n0_le_idA, hInv.n0_le_idB, hInv.phi_idA, hInv.idB_lt, hInv.idB_fresh_range, hInv.compat_AB,
   hInv.bufB_opt_bk, hInv.bufB_orig_bk, hInv.bufB_meta, hInv.bufB_range, hInv.bufB_nb, hDisj, hAliasesB, hEnvNoB, hIdA, hIdB⟩

/-- Transport `Phase1Inv` across environment updates that agree on `aliasesB` and preserve `EnvRel` (modulo `aliasesB`) and tracking of `idA`/`idB`. -/
theorem Phase1Inv.withEnv
    (hInv : Phase1Inv n₀ idA idAOrig idB bufBOpt bufBOrig aliasesA aliasesB φ stOpt stOrig envOpt envOrig)
    (hAgreeB : ∀ v ∈ aliasesB, envOpt' v = envOpt v ∧ envOrig' v = envOrig v)
    (hEnvNoB : EnvRel n₀ φ (fun _ _ => True) [] stOpt.heap (eraseVars aliasesB envOpt') (eraseVars aliasesB envOrig'))
    (hIdA : ∀ v rv, envOpt' v = some rv → ValHasAllocId idA rv → v ∈ aliasesA ∨ v ∈ aliasesB)
    (hIdB : ∀ v rv, envOrig' v = some rv → ValHasAllocId idB rv → v ∈ aliasesB) :
    Phase1Inv n₀ idA idAOrig idB bufBOpt bufBOrig aliasesA aliasesB φ stOpt stOrig envOpt' envOrig' :=
  hInv.withEnvAliases hInv.disj_AB (fun v hv => by obtain ⟨h1, h2⟩ := hAgreeB v hv; rw [h1, h2]; exact hInv.aliasesB_eq v hv) hEnvNoB hIdA hIdB

/-- Bind a fresh non-`A`, non-`B` buffer variable `sym ∉ aliasesB` on both environments. -/
theorem Phase1Inv.setFreshBuf
    (hInv : Phase1Inv n₀ idA idAOrig idB bufBOpt bufBOrig aliasesA aliasesB φ stOpt stOrig envOpt envOrig)
    (hSymNotB : sym ∉ aliasesB) (hRel : BufRel φ bOpt bOrig) (hRange : BufCoordMapInRange bOpt)
    (hInitLive : ∀ id a, bOpt.backing = .alloc id → id.id < n₀ → stOpt.heap.get? id = some a → a.alive = true)
    (hNoIdA : bOpt.backing ≠ .alloc idA) (hNoIdB : bOrig.backing ≠ .alloc idB) :
    Phase1Inv n₀ idA idAOrig idB bufBOpt bufBOrig aliasesA aliasesB φ stOpt stOrig (envOpt.set sym (.buf bOpt)) (envOrig.set sym (.buf bOrig)) :=
  hInv.withEnv (fun v hv => let hNe : v ≠ sym := fun h => hSymNotB (h ▸ hv); ⟨Env.set_ne _ _ hNe, Env.set_ne _ _ hNe⟩)
    (by rw [eraseVars_set_of_not_mem_local hSymNotB, eraseVars_set_of_not_mem_local hSymNotB]; exact envRel_set_buf_unmasked hInv.env_noB_rel sym hRel (fun _ _ _ => trivial) hRange hInitLive)
    (fun v rv hv hHas => by by_cases hvs : v = sym <;> [(subst v; rw [Env.set_same, Option.some.injEq] at hv; subst rv; exact absurd hHas hNoIdA); (rw [Env.set_ne _ _ hvs] at hv; exact hInv.idA_tracked v rv hv hHas)])
    (fun v rv hv hHas => by by_cases hvs : v = sym <;> [(subst v; rw [Env.set_same, Option.some.injEq] at hv; subst rv; exact absurd hHas hNoIdB); (rw [Env.set_ne _ _ hvs] at hv; exact hInv.idB_absent v rv hv hHas)])

/-- Bind a new alias of `A` (`sym ∉ aliasesB`) to related non-`idB` buffers, updating `aliasesA`. -/
theorem Phase1Inv.setAliasA
    (hInv : Phase1Inv n₀ idA idAOrig idB bufBOpt bufBOrig aliasesA aliasesB φ stOpt stOrig envOpt envOrig)
    (hSymNotB : sym ∉ aliasesB) (hRel : BufRel φ bOpt bOrig) (hRange : BufCoordMapInRange bOpt)
    (hInitLive : ∀ id a, bOpt.backing = .alloc id → id.id < n₀ → stOpt.heap.get? id = some a → a.alive = true) (hNoIdB : bOrig.backing ≠ .alloc idB) :
    Phase1Inv n₀ idA idAOrig idB bufBOpt bufBOrig (sym :: aliasesA.filter (· != sym)) aliasesB φ stOpt stOrig (envOpt.set sym (.buf bOpt)) (envOrig.set sym (.buf bOrig)) :=
  hInv.withEnvAliases (fun v hv => (List.mem_cons.mp hv).elim (· ▸ hSymNotB) fun hf => hInv.disj_AB v (List.mem_filter.mp hf).1)
    (fun v hv => by have hNe : v ≠ sym := fun h => hSymNotB (h ▸ hv); rw [Env.set_ne _ _ hNe, Env.set_ne _ _ hNe]; exact hInv.aliasesB_eq v hv)
    (by rw [eraseVars_set_of_not_mem_local hSymNotB, eraseVars_set_of_not_mem_local hSymNotB]; exact envRel_set_buf_unmasked hInv.env_noB_rel sym hRel (fun _ _ _ => trivial) hRange hInitLive)
    (fun v rv hv hHas => by by_cases hvs : v = sym <;> [(subst v; exact Or.inl List.mem_cons_self); (rw [Env.set_ne _ _ hvs] at hv; exact (hInv.idA_tracked v rv hv hHas).imp (fun h => List.mem_cons_of_mem _ (List.mem_filter.mpr ⟨h, bne_iff_ne.mpr hvs⟩)) id)])
    (fun v rv hv hHas => by by_cases hvs : v = sym <;> [(subst v; rw [Env.set_same, Option.some.injEq] at hv; subst rv; exact absurd hHas hNoIdB); (rw [Env.set_ne _ _ hvs] at hv; exact hInv.idB_absent v rv hv hHas)])

/-- Bind a new alias of `B` (`sym ∉ aliasesA`) to `bufBOpt`/`bufBOrig`, updating `aliasesB`. -/
theorem Phase1Inv.setAliasB
    (hInv : Phase1Inv n₀ idA idAOrig idB bufBOpt bufBOrig aliasesA aliasesB φ stOpt stOrig envOpt envOrig) (hSymNotA : sym ∉ aliasesA) :
    Phase1Inv n₀ idA idAOrig idB bufBOpt bufBOrig aliasesA (sym :: aliasesB.filter (· != sym)) φ stOpt stOrig (envOpt.set sym (.buf bufBOpt)) (envOrig.set sym (.buf bufBOrig)) :=
  hInv.withEnvAliases (fun v hv hm => (List.mem_cons.mp hm).elim (fun h => hSymNotA (h ▸ hv)) fun hf => hInv.disj_AB v hv (List.mem_filter.mp hf).1)
    (fun v hv => by by_cases hvs : v = sym <;> [(subst v; simp [Env.set_same]); (rw [Env.set_ne _ _ hvs, Env.set_ne _ _ hvs]; exact hInv.aliasesB_eq v (List.mem_filter.mp ((List.mem_cons.mp hv).resolve_left hvs)).1)])
    (by rw [eraseVars_set_of_mem_cons_local, eraseVars_set_of_mem_cons_local]; exact envRel_eraseVars_cons sym hInv.env_noB_rel)
    (fun v rv hv hHas => by by_cases hvs : v = sym <;> [(subst v; exact Or.inr List.mem_cons_self); (rw [Env.set_ne _ _ hvs] at hv; exact (hInv.idA_tracked v rv hv hHas).imp id fun h => List.mem_cons_of_mem _ (List.mem_filter.mpr ⟨h, bne_iff_ne.mpr hvs⟩))])
    (fun v rv hv hHas => by by_cases hvs : v = sym <;> [(subst v; exact List.mem_cons_self); (rw [Env.set_ne _ _ hvs] at hv; exact List.mem_cons_of_mem _ (List.mem_filter.mpr ⟨hInv.idB_absent v rv hv hHas, bne_iff_ne.mpr hvs⟩))])

/-- Initialize `Phase1Inv` when entering a rewritten `allocate symB` backed by `idA` on opt and a fresh orig-side allocation `idB`. -/
theorem Phase1Inv.ofFreshAllocB {dimsBVal : List DimVal} {esVal : Int} {storage : MemoryType}
    (hSt : StateRel n₀ φ (fun _ _ => True) stOpt stOrig) (hEnv : EnvRel n₀ φ (fun _ _ => True) [] stOpt.heap envOpt envOrig)
    (hN0LeA : n₀ ≤ idA.id) (hPhiA : φ idA = some idAOrig) (hAllocB : stOrig.heap.alloc dimsBVal esVal storage = (idB, bufBOrig, hNewOrig))
    (hCompatAB : ∃ aA, stOpt.heap.get? idA = some aA ∧ aA.alive = true ∧ AllocCompat aA (Alloc.empty dimsBVal esVal storage))
    (hBkOpt : bufBOpt.backing = .alloc idA) (hMeta : bufBOpt.elemSize = bufBOrig.elemSize ∧ bufBOpt.dims = bufBOrig.dims ∧ bufBOpt.coordMap = bufBOrig.coordMap)
    (hRange : BufCoordMapInRange bufBOpt) (hNb : ∀ d ∈ bufBOpt.dims, d.stride ≠ 0)
    (hSymBNotA : symB ∉ aliasesA) (hIdATracked : ∀ v rv, envOpt v = some rv → ValHasAllocId idA rv → v ∈ aliasesA) :
    Phase1Inv n₀ idA idAOrig idB bufBOpt bufBOrig aliasesA [symB] φ stOpt { stOrig with heap := hNewOrig } (envOpt.set symB (.buf bufBOpt)) (envOrig.set symB (.buf bufBOrig)) := by
  have hSt' := hSt.allocOrig hAllocB; simp only [Heap.alloc, Prod.mk.injEq] at hAllocB; rcases hAllocB with ⟨rfl, rfl, rfl⟩
  exact {
    st_rel := hSt', n0_le_idA := hN0LeA, n0_le_idB := hSt.1.n0_le_orig, phi_idA := hPhiA, idB_lt := by simp
    idB_fresh_range := fun i1 hEq => by have := (hSt.1.dom_lt i1 _ hEq).2; dsimp only at this; omega
    compat_AB := by obtain ⟨aA, hGA, hAlA, hComp⟩ := hCompatAB; exact ⟨aA, Alloc.empty dimsBVal esVal storage, hGA, by unfold Heap.get?; simp, hAlA, rfl, hComp⟩
    bufB_opt_bk := hBkOpt, bufB_orig_bk := rfl, bufB_meta := hMeta, bufB_range := hRange, bufB_nb := hNb
    disj_AB := fun v hv hm => by rw [List.mem_singleton] at hm; subst v; exact hSymBNotA hv
    aliasesB_eq := fun v hv => by rw [List.mem_singleton] at hv; subst v; simp [Env.set_same]
    env_noB_rel := by
      have hEr : ∀ (env : Env) (rv : RuntimeVal), eraseVars [symB] (env.set symB rv) = eraseVars [symB] env := fun env rv => by simpa using eraseVars_set_of_mem_cons_local (ws := []) (env := env) (sym := symB) (rv := rv)
      rw [hEr, hEr]; exact envRel_eraseVars_cons symB hEnv
    idA_tracked := fun v rv hv hHas => by by_cases hvs : v = symB <;> [(subst v; exact Or.inr List.mem_cons_self); (rw [Env.set_ne _ _ hvs] at hv; exact Or.inl (hIdATracked v rv hv hHas))]
    idB_absent := fun v rv hv hHas => by by_cases hvs : v = symB <;> [(subst v; exact List.mem_cons_self); (rw [Env.set_ne _ _ hvs] at hv; exact absurd hHas (hSt.freshIdOrig_absent hEnv (Nat.le_refl _) v rv hv))]
  }

/-- Look up a non-`B` buffer variable from `envOpt` into `envOrig` under `Phase1Inv`. -/
theorem Phase1Inv.lookupBuf_opt
    (hInv : Phase1Inv n₀ idA idAOrig idB bufBOpt bufBOrig aliasesA aliasesB φ stOpt stOrig envOpt envOrig)
    (hNotB : v ∉ aliasesB) (hOpt : envOpt.lookupBuf v = some bOpt) :
    ∃ bOrig, envOrig.lookupBuf v = some bOrig ∧ BufRel φ bOpt bOrig ∧ BufCoordMapInRange bOpt ∧
      (∀ id a, bOpt.backing = .alloc id → id.id < n₀ → stOpt.heap.get? id = some a → a.alive = true) := by
  have hLR := envRel_lookupBuf hInv.env_noB_rel v; rw [lookupBuf_eraseVars_eq_self hNotB, lookupBuf_eraseVars_eq_self hNotB, hOpt] at hLR
  cases hOrig : envOrig.lookupBuf v with | none => simp [hOrig] at hLR | some bOrig => rw [hOrig] at hLR; exact ⟨bOrig, rfl, hLR.1, hLR.2.2.1, hLR.2.2.2⟩

/-- Look up a non-`B` buffer variable from `envOrig` into `envOpt` under `Phase1Inv`. -/
theorem Phase1Inv.lookupBuf_orig
    (hInv : Phase1Inv n₀ idA idAOrig idB bufBOpt bufBOrig aliasesA aliasesB φ stOpt stOrig envOpt envOrig)
    (hNotB : v ∉ aliasesB) (hOrig : envOrig.lookupBuf v = some bOrig) :
    ∃ bOpt, envOpt.lookupBuf v = some bOpt ∧ BufRel φ bOpt bOrig ∧ BufCoordMapInRange bOpt ∧
      (∀ id a, bOpt.backing = .alloc id → id.id < n₀ → stOpt.heap.get? id = some a → a.alive = true) := by
  have hLR := envRel_lookupBuf hInv.env_noB_rel v; rw [lookupBuf_eraseVars_eq_self hNotB, lookupBuf_eraseVars_eq_self hNotB, hOrig] at hLR
  cases hOpt : envOpt.lookupBuf v with | none => simp [hOpt] at hLR | some bOpt => rw [hOpt] at hLR; exact ⟨bOpt, rfl, hLR.1, hLR.2.2.1, hLR.2.2.2⟩

/-- Lift `lookupBuffers` from `envOpt` to `envOrig` under `Phase1Inv` (handling both `aliasesB` and non-`B` vars). -/
theorem Phase1Inv.lookupBuffers_orig_of_opt
    (hInv : Phase1Inv n₀ idA idAOrig idB bufBOpt bufBOrig aliasesA aliasesB φ stOpt stOrig envOpt envOrig) :
    ∀ {syms : List Var} {bs : List BufferVal}, lookupBuffers envOpt syms = .ok bs → ∃ bs', lookupBuffers envOrig syms = .ok bs'
  | [], _, _ => ⟨[], rfl⟩
  | w :: _, _, hL => by
    obtain ⟨_, _, hLw, hLr, rfl⟩ := lookupBuffers_cons_ok hL; obtain ⟨_, hLr'⟩ := hInv.lookupBuffers_orig_of_opt hLr
    by_cases hMemB : w ∈ aliasesB
    · exact ⟨_, lookupBuffers_cons_mk (env_lookupBuf_eq_some_iff.mpr (hInv.aliasesB_eq w hMemB).2) hLr'⟩
    · obtain ⟨_, hLw2, _⟩ := hInv.lookupBuf_opt hMemB hLw; exact ⟨_, lookupBuffers_cons_mk hLw2 hLr'⟩

/-- Lift `lookupBuffers` from `envOrig` to `envOpt` under `Phase1Inv` (handling both `aliasesB` and non-`B` vars). -/
theorem Phase1Inv.lookupBuffers_opt_of_orig
    (hInv : Phase1Inv n₀ idA idAOrig idB bufBOpt bufBOrig aliasesA aliasesB φ stOpt stOrig envOpt envOrig) :
    ∀ {syms : List Var} {bs : List BufferVal}, lookupBuffers envOrig syms = .ok bs → ∃ bs', lookupBuffers envOpt syms = .ok bs'
  | [], _, _ => ⟨[], rfl⟩
  | w :: _, _, hL => by
    obtain ⟨_, _, hLw, hLr, rfl⟩ := lookupBuffers_cons_ok hL; obtain ⟨_, hLr'⟩ := hInv.lookupBuffers_opt_of_orig hLr
    by_cases hMemB : w ∈ aliasesB
    · exact ⟨_, lookupBuffers_cons_mk (env_lookupBuf_eq_some_iff.mpr (hInv.aliasesB_eq w hMemB).1) hLr'⟩
    · obtain ⟨_, hLw1, _⟩ := hInv.lookupBuf_orig hMemB hLw; exact ⟨_, lookupBuffers_cons_mk hLw1 hLr'⟩

/-- Input/output buffer relations and initial-allocation liveness for the in-place transition call. -/
theorem phase1_transition_bufs_rel {inSyms outSyms : List Var} {inBufsOpt inBufsOrig outBufsOpt outBufsOrig : List BufferVal}
    (hInv : Phase1Inv n₀ idA idAOrig idB bufBOpt bufBOrig aliasesA aliasesB φ stOpt stOrig envOpt envOrig)
    (hOutNoA : ∀ v ∈ outSyms, v ∉ aliasesA) (hInNoB : ∀ v ∈ inSyms, v ∉ aliasesB)
    (hInOpt : lookupBuffers envOpt inSyms = .ok inBufsOpt) (hInOrig : lookupBuffers envOrig inSyms = .ok inBufsOrig)
    (hOutOpt : lookupBuffers envOpt outSyms = .ok outBufsOpt) (hOutOrig : lookupBuffers envOrig outSyms = .ok outBufsOrig) :
    let φOut : AllocId → Option AllocId := fun id => if id == idA then some idB else φ id
    inBufsOpt.length = inBufsOrig.length ∧
    (∀ (i : Nat) b1 b2, inBufsOpt[i]? = some b1 → inBufsOrig[i]? = some b2 → BufRel φ b1 b2 ∧ BufMaskOk (fun _ _ => True) stOpt.heap b1) ∧
    outBufsOpt.length = outBufsOrig.length ∧
    (∀ (j : Nat) b1 b2, outBufsOpt[j]? = some b1 → outBufsOrig[j]? = some b2 → BufRel φOut b1 b2) ∧
    (∀ ob ∈ outBufsOpt, ∀ id a, ob.backing = .alloc id → id.id < n₀ → stOpt.heap.get? id = some a → a.alive = true) := by
  obtain ⟨hInLen1, hInGet1⟩ := lookupBuffers_getElem? hInOpt; obtain ⟨hInLen2, hInGet2⟩ := lookupBuffers_getElem? hInOrig
  obtain ⟨hOutLen1, hOutGet1⟩ := lookupBuffers_getElem? hOutOpt; obtain ⟨hOutLen2, hOutGet2⟩ := lookupBuffers_getElem? hOutOrig
  refine ⟨hInLen1.trans hInLen2.symm, ?_, hOutLen1.trans hOutLen2.symm, ?_, ?_⟩
  · intro i b1 b2 hb1 hb2; have hiLt : i < inSyms.length := hInLen1 ▸ (List.getElem?_eq_some_iff.mp hb1).1
    have hSym := List.getElem?_eq_getElem hiLt
    obtain ⟨b2', hL2', hRel, _⟩ := hInv.lookupBuf_opt (hInNoB _ (List.getElem_mem hiLt)) (hInGet1 i _ b1 hSym hb1)
    have : b2 = b2' := Option.some.inj ((hInGet2 i _ b2 hSym hb2).symm.trans hL2'); subst b2; exact ⟨hRel, fun _ _ _ _ _ _ => trivial⟩
  · intro j b1 b2 hb1 hb2; have hjLt : j < outSyms.length := hOutLen1 ▸ (List.getElem?_eq_some_iff.mp hb1).1
    have hSym := List.getElem?_eq_getElem hjLt
    by_cases hMemB : outSyms[j] ∈ aliasesB
    · obtain ⟨hE1, hE2⟩ := hInv.aliasesB_eq _ hMemB
      have : b1 = bufBOpt := Option.some.inj ((hOutGet1 j _ b1 hSym hb1).symm.trans (env_lookupBuf_eq_some_iff.mpr hE1))
      have : b2 = bufBOrig := Option.some.inj ((hOutGet2 j _ b2 hSym hb2).symm.trans (env_lookupBuf_eq_some_iff.mpr hE2))
      subst b1; subst b2; exact ⟨hInv.bufB_meta.1, hInv.bufB_meta.2.1, hInv.bufB_meta.2.2, by rw [hInv.bufB_opt_bk, hInv.bufB_orig_bk]; simp [BackingRel]⟩
    · obtain ⟨b2', hL2', hRel, _⟩ := hInv.lookupBuf_opt hMemB (hOutGet1 j _ b1 hSym hb1)
      have : b2 = b2' := Option.some.inj ((hOutGet2 j _ b2 hSym hb2).symm.trans hL2'); subst b2
      exact ⟨hRel.1, hRel.2.1, hRel.2.2.1, backingRel_remap_ne hRel.2.2.2 fun hBk =>
        (hInv.idA_tracked _ (.buf b1) (env_eq_some_buf_of_lookupBuf (hOutGet1 j _ b1 hSym hb1)) hBk).elim (hOutNoA _ (List.getElem_mem hjLt)) hMemB⟩
  · intro ob hobMem id a hBk hLt hG; obtain ⟨j, hj, rfl⟩ := List.getElem_of_mem hobMem
    have hL1 := hOutGet1 j _ _ (List.getElem?_eq_getElem (hOutLen1 ▸ hj)) (List.getElem?_eq_getElem hj)
    have hNotB : outSyms[j]'(hOutLen1 ▸ hj) ∉ aliasesB := fun hMemB => by
      have hEq : outBufsOpt[j] = bufBOpt := Option.some.inj (hL1.symm.trans (env_lookupBuf_eq_some_iff.mpr (hInv.aliasesB_eq _ hMemB).1))
      rw [hEq, hInv.bufB_opt_bk, BufBacking.alloc.injEq] at hBk; have := hInv.n0_le_idA; subst id; omega
    exact hInv.env_noB_rel.init_live _ (.buf _) id a (by rw [eraseVars_eq_self hNotB]; exact env_eq_some_buf_of_lookupBuf hL1) hBk hLt hG

/-- Bijection and mask invariants on the remapped `φOut` / `maskOut` for the in-place transition call. -/
theorem phase1_transition_phi_mask {outBufsOpt : List BufferVal} {aA aB : Alloc}
    (hInv : Phase1Inv n₀ idA idAOrig idB bufBOpt bufBOrig aliasesA aliasesB φ stOpt stOrig envOpt envOrig)
    (hGA : stOpt.heap.get? idA = some aA) (hGB : stOrig.heap.get? idB = some aB) :
    let φOut : AllocId → Option AllocId := fun id => if id == idA then some idB else φ id
    let maskOut : AllocId → Coord → Prop := fun id k => if id == idA then CellInWrittenRegion outBufsOpt idA aA.dims k else True
    (∀ id : AllocId, id.id < n₀ → φOut id = some id ∧ (∀ k, maskOut id k)) ∧
    (∀ id1 id2, φOut id1 = some id2 → id1.id < stOpt.heap.allocs.length ∧ id2.id < stOrig.heap.allocs.length) ∧
    (∀ i1 j1 i2, φOut i1 = some i2 → φOut j1 = some i2 → i1 = j1) ∧
    (∀ id : AllocId, stOpt.heap.allocs.length ≤ id.id → ∀ k, maskOut id k) ∧
    (∀ id1 id2 a1 a2, φOut id1 = some id2 → stOpt.heap.get? id1 = some a1 → stOrig.heap.get? id2 = some a2 →
      AllocCompat a1 a2 ∧ (a1.alive = true → ∀ k, maskOut id1 k → ¬ CellInWrittenRegion outBufsOpt id1 a1.dims k → a1.cells k = a2.cells k)) := by
  have hIdALt := (hInv.st_rel.1.dom_lt idA idAOrig hInv.phi_idA).1
  obtain ⟨aA0, aB0, hGA0, hGB0, _, _, hCompAB0⟩ := hInv.compat_AB
  have := Option.some.inj (hGA0.symm.trans hGA); have := Option.some.inj (hGB0.symm.trans hGB); subst aA0; subst aB0
  refine ⟨fun id hid => by have hNeA : id ≠ idA := fun h => (by subst id; have := hInv.n0_le_idA; omega); exact ⟨by simp [beq_false_of_ne hNeA, (hInv.st_rel.1.init_fixed id hid).1], fun _ => by simp [beq_false_of_ne hNeA]⟩,
    fun id1 id2 hφ => by by_cases hA : id1 = idA <;> [(subst id1; simp only [beq_self_eq_true, ↓reduceIte, Option.some.injEq] at hφ; subst id2; exact ⟨hIdALt, hInv.idB_lt⟩); (simp only [beq_false_of_ne hA, Bool.false_eq_true, ↓reduceIte] at hφ; exact hInv.st_rel.1.dom_lt id1 id2 hφ)],
    fun i1 j1 i2 h1 h2 => by
      by_cases hA1 : i1 = idA <;> by_cases hA2 : j1 = idA
      · exact hA1.trans hA2.symm
      · subst i1; simp only [beq_self_eq_true, ↓reduceIte, Option.some.injEq] at h1; subst i2; simp only [beq_false_of_ne hA2, Bool.false_eq_true, ↓reduceIte] at h2; exact absurd h2 (hInv.idB_fresh_range j1)
      · subst j1; simp only [beq_self_eq_true, ↓reduceIte, Option.some.injEq] at h2; subst i2; simp only [beq_false_of_ne hA1, Bool.false_eq_true, ↓reduceIte] at h1; exact absurd h1 (hInv.idB_fresh_range i1)
      · simp only [beq_false_of_ne hA1, beq_false_of_ne hA2, Bool.false_eq_true, ↓reduceIte] at h1 h2; exact hInv.st_rel.1.inj i1 j1 i2 h1 h2,
    fun id hGe _ => by simp [beq_false_of_ne (show id ≠ idA from fun h => by subst id; omega)],
    fun id1 id2 a1 a2 hφ hG1 hG2 => by
      by_cases hA : id1 = idA
      · subst id1; simp only [beq_self_eq_true, ↓reduceIte, Option.some.injEq] at hφ; subst id2
        have := Option.some.inj (hG1.symm.trans hGA); have := Option.some.inj (hG2.symm.trans hGB); subst a1; subst a2
        exact ⟨hCompAB0, fun _ _ hk hNotW => absurd (by simpa using hk) hNotW⟩
      · simp only [beq_false_of_ne hA, Bool.false_eq_true, ↓reduceIte] at hφ
        obtain ⟨hComp, hCells⟩ := hInv.st_rel.1.alloc_rel id1 id2 a1 a2 hφ hG1 hG2; exact ⟨hComp, fun hAl k _ _ => hCells hAl k trivial⟩⟩

/-- Post-call Phase-2 `EnvRel` (with `aliasesA` erased and `aliasesB` tracked under `maskOut`). -/
theorem phase1_transition_phase2_envRel {outBufsOpt : List BufferVal} {aA : Alloc}
    (hInv : Phase1Inv n₀ idA idAOrig idB bufBOpt bufBOrig aliasesA aliasesB φ stOpt stOrig envOpt envOrig)
    (hGA : stOpt.heap.get? idA = some aA) (hBufBOut : bufBOpt ∈ outBufsOpt)
    {hOpt' : Heap} (hMetaOpt : HeapMetaPreserved stOpt.heap hOpt') :
    EnvRel n₀ (fun id => if id == idA then some idB else φ id)
      (fun id k => if id == idA then CellInWrittenRegion outBufsOpt idA aA.dims k else True)
      aliasesB hOpt' (eraseVars aliasesA envOpt) (eraseVars aliasesA envOrig) := by
  have hUn : ∀ {v rv}, eraseVars aliasesA envOpt v = some rv → v ∉ aliasesA ∧ envOpt v = some rv := fun {v _} hv => by
    by_cases hInA : v ∈ aliasesA <;> [(rw [eraseVars_eq_none hInA] at hv; cases hv); (rw [eraseVars_eq_self hInA] at hv; exact ⟨hInA, hv⟩)]
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · intro v; by_cases hInA : v ∈ aliasesA
    · rw [eraseVars_eq_none hInA, eraseVars_eq_none hInA]; trivial
    · rw [eraseVars_eq_self hInA, eraseVars_eq_self hInA]; by_cases hInB : v ∈ aliasesB
      · obtain ⟨hE1, hE2⟩ := hInv.aliasesB_eq v hInB; rw [hE1, hE2]
        exact ⟨hInv.bufB_meta.1, hInv.bufB_meta.2.1, hInv.bufB_meta.2.2, by rw [hInv.bufB_opt_bk, hInv.bufB_orig_bk]; simp [BackingRel]⟩
      · have hVR := hInv.env_noB_rel.val_rel v; rw [eraseVars_eq_self hInB, eraseVars_eq_self hInB] at hVR
        cases hv1 : envOpt v <;> cases hv2 : envOrig v <;> simp only [hv1, hv2] at hVR ⊢
        exact valRel_remap_ne hVR fun hHas => (hInv.idA_tracked v _ hv1 hHas).elim hInA hInB
  · intro v b hv id a hBk hG' c hc; by_cases hIdA : id = idA
    · subst id; simp only [beq_self_eq_true, ↓reduceIte]
      obtain ⟨hInA, hv'⟩ := hUn hv; have hInB := (hInv.idA_tracked v (.buf b) hv' hBk).resolve_left hInA
      have : b = bufBOpt := by have := hv'.symm.trans (hInv.aliasesB_eq v hInB).1; simp at this; exact this
      subst b; obtain ⟨_, hGA', hDA', _⟩ := hMetaOpt idA aA hGA; have := Option.some.inj (hG'.symm.trans hGA'); subst a; rw [hDA']
      exact ⟨bufBOpt, hBufBOut, hInv.bufB_opt_bk, buf_isEmpty_false_of_contains hInv.bufB_nb hc, c, hc, rfl⟩
    · simp [beq_false_of_ne hIdA]
  · intro v rv hv hNotB id hHas _; obtain ⟨hInA, hv'⟩ := hUn hv
    exact by simp [beq_false_of_ne (show id ≠ idA from fun h => (hInv.idA_tracked v rv hv' (h ▸ hHas)).elim hInA hNotB)]
  · intro v b hv; obtain ⟨_, hv'⟩ := hUn hv; by_cases hInB : v ∈ aliasesB
    · have := hv'.symm.trans (hInv.aliasesB_eq v hInB).1; simp at this; subst b; exact hInv.bufB_range
    · exact hInv.env_noB_rel.range_ok v b (by rw [eraseVars_eq_self hInB]; exact hv')
  · intro v rv id a hv hHas hLt hG'; obtain ⟨_, hv'⟩ := hUn hv
    have hNotB : v ∉ aliasesB := fun hInB => by
      have : rv = .buf bufBOpt := Option.some.inj (hv'.symm.trans (hInv.aliasesB_eq v hInB).1)
      subst rv; simp only [ValHasAllocId, hInv.bufB_opt_bk, BufBacking.alloc.injEq] at hHas; have := hInv.n0_le_idA; subst id; omega
    have hLt0 := Nat.lt_of_lt_of_le hLt hInv.st_rel.1.n0_le_opt
    have hG0 : stOpt.heap.get? id = some (stOpt.heap.allocs[id.id]'hLt0) := List.getElem?_eq_getElem hLt0
    obtain ⟨_, hGa', _, _, _, hAl'⟩ := hMetaOpt id _ hG0; have := Option.some.inj (hG'.symm.trans hGa'); subst a; rw [hAl']
    exact hInv.env_noB_rel.init_live v rv id _ (by rw [eraseVars_eq_self hNotB]; exact hv') hHas hLt hG0

/-- Shared setup for the in-place transition `callStmt`: establishes all hypotheses of
    `cbSpec_step_of_rel` / `cb_valid_step_of_rel` and constructs the Phase-2 `EnvRel` after the call. -/
theorem phase1_transition_setup {inSyms outSyms : List Var} {attrs : CallAttrs}
    {inBufsOpt inBufsOrig outBufsOpt outBufsOrig : List BufferVal} {aA aB : Alloc}
    (hInv : Phase1Inv n₀ idA idAOrig idB bufBOpt bufBOrig aliasesA aliasesB φ stOpt stOrig envOpt envOrig)
    (hGA : stOpt.heap.get? idA = some aA) (hGB : stOrig.heap.get? idB = some aB)
    (hCheck : checkCallForInPlace aliasesA aliasesB inSyms outSyms attrs = true)
    (hInOpt : lookupBuffers envOpt inSyms = .ok inBufsOpt) (hInOrig : lookupBuffers envOrig inSyms = .ok inBufsOrig)
    (hOutOpt : lookupBuffers envOpt outSyms = .ok outBufsOpt) (hOutOrig : lookupBuffers envOrig outSyms = .ok outBufsOrig) :
    let φOut : AllocId → Option AllocId := fun id => if id == idA then some idB else φ id
    let maskOut : AllocId → Coord → Prop := fun id k => if id == idA then CellInWrittenRegion outBufsOpt idA aA.dims k else True
    inBufsOpt.length = inBufsOrig.length ∧
    (∀ (i : Nat) b1 b2, inBufsOpt[i]? = some b1 → inBufsOrig[i]? = some b2 → BufRel φ b1 b2 ∧ BufMaskOk (fun _ _ => True) stOpt.heap b1) ∧
    outBufsOpt.length = outBufsOrig.length ∧
    (∀ (j : Nat) b1 b2, outBufsOpt[j]? = some b1 → outBufsOrig[j]? = some b2 → BufRel φOut b1 b2) ∧
    (∀ ob ∈ outBufsOpt, ∀ id a, ob.backing = .alloc id → id.id < n₀ → stOpt.heap.get? id = some a → a.alive = true) ∧
    (∀ id : AllocId, id.id < n₀ → φOut id = some id ∧ (∀ k, maskOut id k)) ∧
    (∀ id1 id2, φOut id1 = some id2 → id1.id < stOpt.heap.allocs.length ∧ id2.id < stOrig.heap.allocs.length) ∧
    (∀ i1 j1 i2, φOut i1 = some i2 → φOut j1 = some i2 → i1 = j1) ∧
    (∀ id : AllocId, stOpt.heap.allocs.length ≤ id.id → ∀ k, maskOut id k) ∧
    (∀ id1 id2 a1 a2, φOut id1 = some id2 → stOpt.heap.get? id1 = some a1 → stOrig.heap.get? id2 = some a2 →
      AllocCompat a1 a2 ∧ (a1.alive = true → ∀ k, maskOut id1 k → ¬ CellInWrittenRegion outBufsOpt id1 a1.dims k → a1.cells k = a2.cells k)) ∧
    (∀ hOpt', HeapMetaPreserved stOpt.heap hOpt' → EnvRel n₀ φOut maskOut aliasesB hOpt' (eraseVars aliasesA envOpt) (eraseVars aliasesA envOrig)) := by
  obtain ⟨hOutNoA, hInNoB, j0, vB, hj0, hvBMem, _, _⟩ := checkCallForInPlace_inv hCheck
  obtain ⟨hOutLen1, hOutGet1⟩ := lookupBuffers_getElem? hOutOpt
  have hBufBOut : bufBOpt ∈ outBufsOpt := by
    have hjLt' : j0 < outBufsOpt.length := hOutLen1.symm ▸ (List.getElem?_eq_some_iff.mp hj0).1
    have hL := hOutGet1 j0 vB outBufsOpt[j0] hj0 (List.getElem?_eq_getElem hjLt')
    exact List.mem_of_getElem? (by rw [List.getElem?_eq_getElem hjLt', Option.some.inj (hL.symm.trans (env_lookupBuf_eq_some_iff.mpr (hInv.aliasesB_eq vB hvBMem).1))])
  obtain ⟨h1, h2, h3, h4, h5⟩ := phase1_transition_bufs_rel hInv hOutNoA hInNoB hInOpt hInOrig hOutOpt hOutOrig
  obtain ⟨h6, h7, h8, h9, h10⟩ := phase1_transition_phi_mask (outBufsOpt := outBufsOpt) hInv hGA hGB
  exact ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, fun _ => phase1_transition_phase2_envRel hInv hGA hBufBOut⟩

private theorem phase1_scalars_sync {fnEnv : PureExprEnv} {td : TaskId → Bool} {scalars : List Expr}
    (hInv : Phase1Inv n₀ idA idAOrig idB bufBOpt bufBOrig aliasesA aliasesB φ stOpt stOrig envOpt envOrig)
    (hP : isPureExprList scalars = true) (hNoBSc : exprListMentionsAny aliasesB scalars = false) :
    (∀ {sc st1}, evalIntExprList fnEnv td envOpt stOpt scalars = .ok (sc, st1) → st1 = stOpt ∧ evalIntExprList fnEnv td envOrig stOrig scalars = .ok (sc, stOrig)) ∧
    (∀ {sc st1}, evalIntExprList fnEnv td envOrig stOrig scalars = .ok (sc, st1) → st1 = stOrig ∧ evalIntExprList fnEnv td envOpt stOpt scalars = .ok (sc, stOpt)) := by
  have hC : ∀ env st, evalIntExprList fnEnv td env st scalars = evalIntExprList fnEnv td (eraseVars aliasesB env) st scalars :=
    fun env st => evalIntExprList_env_congr_mentions fnEnv td scalars env (eraseVars aliasesB env) st fun _ => eraseVars_eq_of_any_false hNoBSc
  have hR := evalIntExprList_rel fnEnv td scalars (eraseVars aliasesB envOpt) (eraseVars aliasesB envOrig) stOpt stOrig hP hInv.env_noB_rel.val_rel
  rw [hC envOpt stOpt, hC envOrig stOrig]
  cases h1 : evalIntExprList fnEnv td (eraseVars aliasesB envOpt) stOpt scalars <;>
    cases h2 : evalIntExprList fnEnv td (eraseVars aliasesB envOrig) stOrig scalars <;> rw [h1, h2] at hR
  · exact ⟨by rintro _ _ ⟨⟩, by rintro _ _ ⟨⟩⟩
  · cases hR
  · cases hR
  · rename_i p1 p2; rcases p1 with ⟨_, _⟩; rcases p2 with ⟨_, _⟩; obtain ⟨rfl, rfl, rfl⟩ := hR
    exact ⟨fun h => by peel_monad at h; rcases h with ⟨rfl, rfl⟩; exact ⟨rfl, rfl⟩,
           fun h => by peel_monad at h; rcases h with ⟨rfl, rfl⟩; exact ⟨rfl, rfl⟩⟩
end Phase1Combinators

private theorem phiExt_remap_idA {hOpt hOrig : Heap} {idA idB : AllocId} {φ φ₁ : AllocId → Option AllocId} (hExt : PhiExt hOpt hOrig φ φ₁) :
    PhiExt hOpt hOrig (fun id => if id == idA then some idB else φ id) (fun id => if id == idA then some idB else φ₁ id) :=
  ⟨fun id1 id2 h1 => by by_cases hA : id1 = idA <;> [(subst hA; simpa using h1); (simp only [beq_false_of_ne hA, Bool.false_eq_true, ↓reduceIte] at h1 ⊢; exact hExt.1 id1 id2 h1)],
   fun id1 id2 h2 => by by_cases hA : id1 = idA <;> [(subst hA; simp only [beq_self_eq_true, ↓reduceIte, Option.some.injEq] at h2; subst h2; exact Or.inl (by simp)); (simp only [beq_false_of_ne hA, Bool.false_eq_true, ↓reduceIte] at h2 ⊢; exact hExt.2 id1 id2 h2)]⟩

private theorem phiExt_of_meta_step {hOpt hOrig hOpt₁ hOrig₁ : Heap} {φ φ' : AllocId → Option AllocId}
    (hM1 : HeapMetaPreserved hOpt hOpt₁) (hM2 : HeapMetaPreserved hOrig hOrig₁) (hExt : PhiExt hOpt₁ hOrig₁ φ φ') : PhiExt hOpt hOrig φ φ' :=
  ⟨hExt.1, fun id1 id2 h2 => (hExt.2 id1 id2 h2).elim Or.inl fun ⟨h1, h2'⟩ => Or.inr ⟨Nat.le_trans (heapMetaPreserved_length_le hM1) h1, Nat.le_trans (heapMetaPreserved_length_le hM2) h2'⟩⟩

section CheckStmts
variable {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv}

theorem phase1_call_sound (hRef : RefinesSound rtEnv opEnv spec) {n₀ : Nat}
    {idA idAOrig idB : AllocId} {bufBOpt bufBOrig : BufferVal} {aliasesA aliasesB : List Var} {φ : AllocId → Option AllocId}
    {stOpt stOrig stOpt' : RuntimeState} {envOpt envOrig : Env} {opId : OpId} {inSyms outSyms : List Var} {scalars : List Expr} {attrs : CallAttrs}
    (hInv : Phase1Inv n₀ idA idAOrig idB bufBOpt bufBOrig aliasesA aliasesB φ stOpt stOrig envOpt envOrig)
    (hP : isPureExprList scalars = true) (hCalls : AllCallsInSpec spec (.callStmt opId inSyms outSyms scalars attrs))
    (hCheck : checkCallForInPlace aliasesA aliasesB inSyms outSyms attrs = true) (hNoBSc : exprListMentionsAny aliasesB scalars = false)
    (hEv : EvalStmt rtEnv envOpt stOpt (.callStmt opId inSyms outSyms scalars attrs) (.ok stOpt')) :
    ∃ (maskOut : AllocId → Coord → Prop) (stOrig' : RuntimeState),
      EvalStmt (rtEnvSpec opEnv) envOrig stOrig (.callStmt opId inSyms outSyms scalars attrs) (.ok stOrig') ∧
      StateRel n₀ (fun id => if id == idA then some idB else φ id) maskOut stOpt' stOrig' ∧ (∀ id, id ≠ idA → ∀ k, maskOut id k) ∧
      EnvRel n₀ (fun id => if id == idA then some idB else φ id) maskOut aliasesB stOpt'.heap (eraseVars aliasesA envOpt) (eraseVars aliasesA envOrig) ∧
      HeapMetaPreserved stOpt.heap stOpt'.heap ∧ HeapMetaPreserved stOrig.heap stOrig'.heap := by
  cases hEv with | call_ok hInOpt hOutOpt hScOpt hOpOpt hCbOpt =>
    rename_i _ _ _ _ cbOpt hOpt'; obtain ⟨f, hfMem, se, hk⟩ := hCalls
    obtain ⟨opSpec, cbSpec0, hOpSpec, hRtOp, hMatch, _, _⟩ := hRef.ops_refine f hfMem opId se attrs hk
    have : cbOpt = cbSpec0 := Option.some.inj (hOpOpt.symm.trans hRtOp); subst cbOpt
    obtain ⟨_, hInOrig⟩ := hInv.lookupBuffers_orig_of_opt hInOpt; obtain ⟨_, hOutOrig⟩ := hInv.lookupBuffers_orig_of_opt hOutOpt
    obtain ⟨rfl, hScOrig⟩ := (phase1_scalars_sync hInv hP hNoBSc).1 hScOpt; obtain ⟨_, _, hGA, hGB, _, _, _⟩ := hInv.compat_AB
    obtain ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, hMkEnv2⟩ := phase1_transition_setup hInv hGA hGB hCheck hInOpt hInOrig hOutOpt hOutOrig
    obtain ⟨hOrig', hCbOrig, hH', hM1, hM2⟩ := cbSpec_step_of_rel hInv.st_rel.1 hMatch hCbOpt h1 h2 h3 h4 h5 h6 h7 h8 h9 h10
    have hFn : (rtEnvSpec opEnv).exprFns = rtEnv.exprFns := hRef.exprFns_eq.symm
    exact ⟨_, { stOrig with heap := hOrig' }, .call_ok hInOrig hOutOrig (by rw [hFn]; exact hScOrig) (by simp [rtEnvSpec, hOpSpec]) hCbOrig,
      hInv.st_rel.withHeaps hH', fun id hNe _ => by simp [beq_false_of_ne hNe], hMkEnv2 hOpt' hM1, hM1, hM2⟩

theorem phase1_call_complete (hRef : rtEnv.Refines opEnv spec) {n₀ : Nat}
    {idA idAOrig idB : AllocId} {bufBOpt bufBOrig : BufferVal} {aliasesA aliasesB : List Var} {φ : AllocId → Option AllocId}
    {stOpt stOrig stOrig' : RuntimeState} {envOpt envOrig : Env} {opId : OpId} {inSyms outSyms : List Var} {scalars : List Expr} {attrs : CallAttrs}
    (hInv : Phase1Inv n₀ idA idAOrig idB bufBOpt bufBOrig aliasesA aliasesB φ stOpt stOrig envOpt envOrig)
    (hP : isPureExprList scalars = true) (hCheck : checkCallForInPlace aliasesA aliasesB inSyms outSyms attrs = true)
    (hNoBSc : exprListMentionsAny aliasesB scalars = false)
    (hEv : EvalStmtValid opEnv spec rtEnv envOrig stOrig (.callStmt opId inSyms outSyms scalars attrs) (.ok stOrig')) :
    ∃ (maskOut : AllocId → Coord → Prop) (stOpt' : RuntimeState),
      EvalStmtValid opEnv spec rtEnv envOpt stOpt (.callStmt opId inSyms outSyms scalars attrs) (.ok stOpt') ∧
      StateRel n₀ (fun id => if id == idA then some idB else φ id) maskOut stOpt' stOrig' ∧ (∀ id, id ≠ idA → ∀ k, maskOut id k) ∧
      EnvRel n₀ (fun id => if id == idA then some idB else φ id) maskOut aliasesB stOpt'.heap (eraseVars aliasesA envOpt) (eraseVars aliasesA envOrig) ∧
      HeapMetaPreserved stOpt.heap stOpt'.heap ∧ HeapMetaPreserved stOrig.heap stOrig'.heap := by
  cases hEv with | call_ok hInOrig hOutOrig hScOrig hOpOrig hCbOrig hVal =>
    rename_i _ inBufsOrig outBufsOrig _ cbOrig _
    obtain ⟨f, hfMem, se, opSpec, hk, hOpSpec, hValOrig, hDefOrig⟩ := hVal
    obtain ⟨opSpec', cb', hOp', hRt', hMatch, hTotal, _, _⟩ := hRef.ops_refine f hfMem opId se attrs hk
    have := Option.some.inj (hOp'.symm.trans hOpSpec); have := Option.some.inj (hRt'.symm.trans hOpOrig); subst opSpec'; subst cb'
    obtain ⟨hOutNoA, hInNoB, j0, _, _, _, hUniqB, hAllowsA⟩ := checkCallForInPlace_inv hCheck
    obtain ⟨inBufsOpt, hInOpt⟩ := hInv.lookupBuffers_opt_of_orig hInOrig; obtain ⟨outBufsOpt, hOutOpt⟩ := hInv.lookupBuffers_opt_of_orig hOutOrig
    obtain ⟨rfl, hScOpt⟩ := (phase1_scalars_sync hInv hP hNoBSc).2 hScOrig; obtain ⟨_, _, hGA, hGB, _, _, _⟩ := hInv.compat_AB
    obtain ⟨hInLen, hInRel, hOutLen, hOutRel, hOutIL, h6, h7, h8, h9, h10, hMkEnv2⟩ := phase1_transition_setup hInv hGA hGB hCheck hInOpt hInOrig hOutOpt hOutOrig
    obtain ⟨hInLenS, hInL1⟩ := lookupBuffers_getElem? hInOpt; obtain ⟨hOutLenS, hOutL1⟩ := lookupBuffers_getElem? hOutOpt
    have hInPlaceOk : ∀ (i j : Nat) (ib ob : BufferVal) (id : AllocId), inBufsOpt[i]? = some ib → outBufsOpt[j]? = some ob →
        ib.isEmpty = false → ob.isEmpty = false → ib.backing = .alloc id → ob.backing = .alloc id → attrs.allowsInPlace j i f.inputs.length = true := by
      intro i j ib ob id hi hj hibNe hobNe hibBk hobBk; by_cases hIdA : id = idA
      · subst id; have hiLt : i < inSyms.length := hInLenS ▸ (List.getElem?_eq_some_iff.mp hi).1
        have hjLt : j < outSyms.length := hOutLenS ▸ (List.getElem?_eq_some_iff.mp hj).1
        have hInA := (hInv.idA_tracked _ (.buf ib) (env_eq_some_buf_of_lookupBuf (hInL1 i _ ib (List.getElem?_eq_getElem hiLt) hi)) hibBk).resolve_right (hInNoB _ (List.getElem_mem hiLt))
        have hOutB := (hInv.idA_tracked _ (.buf ob) (env_eq_some_buf_of_lookupBuf (hOutL1 j _ ob (List.getElem?_eq_getElem hjLt) hj)) hobBk).resolve_left (hOutNoA _ (List.getElem_mem hjLt))
        have := hUniqB j _ (List.getElem?_eq_getElem hjLt) hOutB; subst j
        rw [show f.inputs.length = inSyms.length by rw [← hInLenS, hInLen, hValOrig.1]]; exact hAllowsA i _ (List.getElem?_eq_getElem hiLt) hInA
      · have hiLt : i < inBufsOrig.length := hInLen ▸ (List.getElem?_eq_some_iff.mp hi).1
        have hjLt : j < outBufsOrig.length := hOutLen ▸ (List.getElem?_eq_some_iff.mp hj).1
        obtain ⟨hBi, _⟩ := hInRel i ib _ hi (List.getElem?_eq_getElem hiLt); have hBo := hOutRel j ob _ hj (List.getElem?_eq_getElem hjLt)
        have hBki := hBi.2.2.2; rw [hibBk] at hBki; cases h2i : inBufsOrig[i].backing <;> simp [h2i, BackingRel] at hBki
        have hBko := hBo.2.2.2; rw [hobBk] at hBko; cases h2o : outBufsOrig[j].backing <;> simp [h2o, BackingRel, beq_false_of_ne hIdA] at hBko
        rename_i id2i id2o; have : id2i = id2o := Option.some.inj (hBki.symm.trans hBko); subst id2o
        exact hValOrig.2.2.2.2.2.2 i j _ _ id2i (List.getElem?_eq_getElem hiLt) (List.getElem?_eq_getElem hjLt)
          ((bufRel_isEmpty hBi).symm.trans hibNe) ((bufRel_isEmpty hBo).symm.trans hobNe) h2i h2o
    obtain ⟨hOpt', hCbOpt, hValOpt, hDefOpt, hH', hM1, hM2⟩ := cb_valid_step_of_rel hInv.st_rel.1 hMatch hTotal hCbOrig hValOrig hDefOrig hInLen hInRel hOutLen hOutRel hInPlaceOk hOutIL h6 h7 h8 h9 h10
    exact ⟨_, { stOpt with heap := hOpt' }, .call_ok hInOpt hOutOpt hScOpt hOpOrig hCbOpt ⟨f, hfMem, se, opSpec, hk, hOpSpec, hValOpt, hDefOpt⟩,
      hInv.st_rel.withHeaps hH', fun id hNe _ => by simp [beq_false_of_ne hNe], hMkEnv2 hOpt' hM1, hM1, hM2⟩

private theorem checkStmtsForInPlace_cons_cases {aliasesA aliasesB : List Var} {s : Stmt} {rest : List Stmt}
    (h : checkStmtsForInPlace aliasesA aliasesB (s :: rest) = true) :
    (∃ opId inSyms outSyms scalars attrs, s = .callStmt opId inSyms outSyms scalars attrs ∧ checkCallForInPlace aliasesA aliasesB inSyms outSyms attrs = true ∧
      exprListMentionsAny aliasesB scalars = false ∧ stmtListMentionsAny aliasesA rest = false ∧ stmtListNoMaskEscape aliasesB rest = true) ∨
    (stmtMentionsAny aliasesB s = false ∧ checkStmtsForInPlace aliasesA aliasesB rest = true) := by
  unfold checkStmtsForInPlace at h; cases s with
  | callStmt opId inSyms outSyms scalars attrs =>
    dsimp only at h; split at h
    · rename_i hHit; simp_bool at hHit; exact Or.inl ⟨opId, inSyms, outSyms, scalars, attrs, rfl, hHit.1.1.1, hHit.1.1.2, hHit.1.2, hHit.2⟩
    · split at h <;> [(rename_i hN; simp_bool at hN; exact Or.inr ⟨hN, h⟩); cases h]
  | _ => dsimp only at h; split at h <;> [(rename_i hN; simp_bool at hN; exact Or.inr ⟨hN, h⟩); cases h]

theorem checkStmtsForInPlace_sound_to_spec (hRef : RefinesSound rtEnv opEnv spec) {n₀ : Nat}
    {idA idAOrig idB : AllocId} {bufBOpt bufBOrig : BufferVal} {aliasesA aliasesB : List Var} :
    ∀ {stmts : List Stmt} {φ : AllocId → Option AllocId} {stOpt stOrig stOpt' : RuntimeState} {envOpt envOrig : Env},
      stmtListIsPureSeq stmts = true → AllCallsInSpecList spec stmts → checkStmtsForInPlace aliasesA aliasesB stmts = true →
      Phase1Inv n₀ idA idAOrig idB bufBOpt bufBOrig aliasesA aliasesB φ stOpt stOrig envOpt envOrig →
      EvalStmts rtEnv envOpt stOpt stmts (.ok stOpt') →
      ∃ (φ' : AllocId → Option AllocId) (mask' : AllocId → Coord → Prop) (stOrig' : RuntimeState),
        EvalStmts (rtEnvSpec opEnv) envOrig stOrig stmts (.ok stOrig') ∧ StateRel n₀ φ' mask' stOpt' stOrig' ∧ (∀ id, id ≠ idA → ∀ k, mask' id k) ∧
        PhiExt stOpt.heap stOrig.heap (fun id => if id == idA then some idB else φ id) φ' ∧
        HeapMetaPreserved stOpt.heap stOpt'.heap ∧ HeapMetaPreserved stOrig.heap stOrig'.heap
  | [], _, _, _, _, _, _, _, _, hChk, _, _ => by simp [checkStmtsForInPlace] at hChk
  | s :: rest, _, _, _, _, _, _, hP, ⟨hCallS, hCallRest⟩, hChk, hInv, hEv => by
    simp only [stmtListIsPureSeq, Bool.and_eq_true] at hP
    cases hEv with | cons_ok hEvS hEvRest =>
      rcases checkStmtsForInPlace_cons_cases hChk with ⟨_, _, _, _, _, rfl, hChkCall, hNoBSc, hNoARest, hNoEscRest⟩ | ⟨hNMB, hChkRest⟩
      · obtain ⟨mask₁, _, hCallOrig, hSt₁, hMask₁, hEnvAfter, hM1Opt, hM1Orig⟩ := phase1_call_sound hRef hInv hP.1 hCallS hChkCall hNoBSc hEvS
        obtain ⟨φ₂, stOrig', hRestOrigEr, hSt₂, hExt₂, hM2Opt, hM2Orig⟩ := evalStmts_lockstep_sound_to_spec hRef hP.2 hCallRest hNoEscRest hSt₁ hEnvAfter
          (evalStmts_env_congr_mentions hP.2 (eraseVars_eq_of_not_mentions_list hNoARest) hEvRest)
        exact ⟨φ₂, mask₁, stOrig', .cons_ok hCallOrig (evalStmts_env_congr_mentions hP.2 (fun v hv => (eraseVars_eq_of_not_mentions_list hNoARest v hv).symm) hRestOrigEr),
          hSt₂, hMask₁, phiExt_of_meta_step hM1Opt hM1Orig hExt₂, heapMetaPreserved_trans hM1Opt hM2Opt, heapMetaPreserved_trans hM1Orig hM2Orig⟩
      · obtain ⟨φ₁, _, hEvSOrigEr, hSt₁, hExt₁, hM1Opt, hM1Orig⟩ := evalStmt_lockstep_sound_to_spec hRef hP.1 hCallS (stmtNoMaskEscape_nil_of_pureSeq s hP.1)
          hInv.st_rel hInv.env_noB_rel (evalStmt_env_congr_mentions hP.1 (eraseVars_eq_of_not_mentions hNMB) hEvS)
        obtain ⟨φ₂, mask₂, stOrig', hEvRestOrig, hSt₂, hMask₂, hExt₂, hM2Opt, hM2Orig⟩ := checkStmtsForInPlace_sound_to_spec hRef hP.2 hCallRest hChkRest (phase1Inv_of_before_step hInv hSt₁ hExt₁ hM1Opt hM1Orig) hEvRest
        exact ⟨φ₂, mask₂, stOrig', .cons_ok (evalStmt_env_congr_mentions hP.1 (fun v hv => (eraseVars_eq_of_not_mentions hNMB v hv).symm) hEvSOrigEr) hEvRestOrig,
          hSt₂, hMask₂, phiExt_trans (heapMetaPreserved_length_le hM1Opt) (heapMetaPreserved_length_le hM1Orig) (phiExt_remap_idA hExt₁) hExt₂,
          heapMetaPreserved_trans hM1Opt hM2Opt, heapMetaPreserved_trans hM1Orig hM2Orig⟩

theorem checkStmtsForInPlace_complete (hRef : rtEnv.Refines opEnv spec) {n₀ : Nat}
    {idA idAOrig idB : AllocId} {bufBOpt bufBOrig : BufferVal} {aliasesA aliasesB : List Var} :
    ∀ {stmts : List Stmt} {φ : AllocId → Option AllocId} {stOpt stOrig stOrig' : RuntimeState} {envOpt envOrig : Env},
      stmtListIsPureSeq stmts = true → checkStmtsForInPlace aliasesA aliasesB stmts = true →
      Phase1Inv n₀ idA idAOrig idB bufBOpt bufBOrig aliasesA aliasesB φ stOpt stOrig envOpt envOrig →
      EvalStmtsValid opEnv spec rtEnv envOrig stOrig stmts (.ok stOrig') →
      ∃ (φ' : AllocId → Option AllocId) (mask' : AllocId → Coord → Prop) (stOpt' : RuntimeState),
        EvalStmtsValid opEnv spec rtEnv envOpt stOpt stmts (.ok stOpt') ∧ StateRel n₀ φ' mask' stOpt' stOrig' ∧ (∀ id, id ≠ idA → ∀ k, mask' id k) ∧
        PhiExt stOpt.heap stOrig.heap (fun id => if id == idA then some idB else φ id) φ' ∧
        HeapMetaPreserved stOpt.heap stOpt'.heap ∧ HeapMetaPreserved stOrig.heap stOrig'.heap
  | [], _, _, _, _, _, _, _, hChk, _, _ => by simp [checkStmtsForInPlace] at hChk
  | s :: rest, _, _, _, _, _, _, hP, hChk, hInv, hEv => by
    simp only [stmtListIsPureSeq, Bool.and_eq_true] at hP
    cases hEv with | cons_ok hEvS hEvRest =>
      rcases checkStmtsForInPlace_cons_cases hChk with ⟨_, _, _, _, _, rfl, hChkCall, hNoBSc, hNoARest, hNoEscRest⟩ | ⟨hNMB, hChkRest⟩
      · obtain ⟨mask₁, _, hCallOpt, hSt₁, hMask₁, hEnvAfter, hM1Opt, hM1Orig⟩ := phase1_call_complete hRef hInv hP.1 hChkCall hNoBSc hEvS
        obtain ⟨φ₂, stOpt', hRestOptEr, hSt₂, hExt₂, hM2Opt, hM2Orig⟩ := evalStmtsValid_lockstep_complete hRef hP.2 hNoEscRest hSt₁ hEnvAfter
          (evalStmtsValid_env_congr_mentions hP.2 (eraseVars_eq_of_not_mentions_list hNoARest) hEvRest)
        exact ⟨φ₂, mask₁, stOpt', .cons_ok hCallOpt (evalStmtsValid_env_congr_mentions hP.2 (fun v hv => (eraseVars_eq_of_not_mentions_list hNoARest v hv).symm) hRestOptEr),
          hSt₂, hMask₁, phiExt_of_meta_step hM1Opt hM1Orig hExt₂, heapMetaPreserved_trans hM1Opt hM2Opt, heapMetaPreserved_trans hM1Orig hM2Orig⟩
      · obtain ⟨φ₁, _, hEvSOptEr, hSt₁, hExt₁, hM1Opt, hM1Orig⟩ := evalStmtValid_lockstep_complete hRef hP.1 (stmtNoMaskEscape_nil_of_pureSeq s hP.1)
          hInv.st_rel hInv.env_noB_rel (evalStmtValid_env_congr_mentions hP.1 (eraseVars_eq_of_not_mentions hNMB) hEvS)
        obtain ⟨φ₂, mask₂, stOpt', hEvRestOpt, hSt₂, hMask₂, hExt₂, hM2Opt, hM2Orig⟩ := checkStmtsForInPlace_complete hRef hP.2 hChkRest (phase1Inv_of_before_step hInv hSt₁ hExt₁ hM1Opt hM1Orig) hEvRest
        exact ⟨φ₂, mask₂, stOpt', .cons_ok (evalStmtValid_env_congr_mentions hP.1 (fun v hv => (eraseVars_eq_of_not_mentions hNMB v hv).symm) hEvSOptEr) hEvRestOpt,
          hSt₂, hMask₂, phiExt_trans (heapMetaPreserved_length_le hM1Opt) (heapMetaPreserved_length_le hM1Orig) (phiExt_remap_idA hExt₁) hExt₂,
          heapMetaPreserved_trans hM1Opt hM2Opt, heapMetaPreserved_trans hM1Orig hM2Orig⟩
end CheckStmts

end Slinky.Builder
