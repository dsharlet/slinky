/-
Concurrent soundness (`fuseSiblings_noFail_sound`) and `stmtSyncWellFormed` preservation
(`fuseSiblings_syncWellFormed`) for `fuseSiblings`.

Architecture:
1. Prove `fuseSiblings_syncWellFormed` by structural induction + `fuseAdjacent`.
2. Decompose `fuseSiblings s` into a finite sequence of atomic single-pair fusion steps
   `Relation.ReflTransGen OneFuseStep s (fuseSiblings s)`.
3. For a single `OneFuseStep sOrig sOpt`, prove `oneFuseStep_noFail_sound` via `ConcStateRel`
   using `PureView.EvalOk` (for pure view re-evaluation on the second sibling) and `SubstKontRel`
   (reusing `SubstVar.lean`'s `RenTargets` lemmas for `substVarStmt sym₂ sym₁ b₂`).
4. Lift `oneFuseStep_noFail_sound` along `Relation.ReflTransGen OneFuseStep` in ~10 lines.
-/

module

public import Slinky.Builder.StmtOpt.FuseSiblings
public import Slinky.Builder.StmtOpt.ConcSim
public import Slinky.Builder.StmtOpt.DeshadowConc

@[expose] public section

namespace Slinky.Builder

/-! ### Section 1: `stmtSyncWellFormed` Preservation -/

theorem substVarStmtAux_syncWellFormed_all :
    (∀ (s : Stmt) (ren : VarRen), stmtSyncWellFormed s = true →
      stmtSyncWellFormed (substVarStmtAux ren s) = true) ∧
    (∀ (ss : List Stmt) (ren : VarRen), stmtListSyncWellFormed ss = true →
      stmtListSyncWellFormed (substVarStmtListAux ren ss) = true) := by
  suffices h : ∀ n : Nat,
      (∀ (s : Stmt), sizeOf s ≤ n → ∀ ren, stmtSyncWellFormed s = true →
        stmtSyncWellFormed (substVarStmtAux ren s) = true) ∧
      (∀ (ss : List Stmt), sizeOf ss ≤ n → ∀ ren, stmtListSyncWellFormed ss = true →
        stmtListSyncWellFormed (substVarStmtListAux ren ss) = true) by
    exact ⟨fun s => (h (sizeOf s)).1 s le_rfl, fun ss => (h (sizeOf ss)).2 ss le_rfl⟩
  intro n; induction n using Nat.strong_induction_on with
  | ind n ih =>
    constructor
    · intro s hle ren hW; cases s with
      | nop => exact hW
      | callStmt _ _ _ sc _ =>
        simpa [substVarStmtAux, stmtSyncWellFormed, renameExpr_isPure_all.2.2.2] using hW
      | copyStmt _ _ srcX _ _ _ =>
        simpa [substVarStmtAux, stmtSyncWellFormed, renameExpr_isPure_all.2.2.2] using hW
      | check cond => exact renameExpr_isSyncCheck ren hW
      | async _ _ _ => simp [stmtSyncWellFormed] at hW
      | letStmt lets body isCl _ _ =>
        cases isCl with
        | true => simpa [substVarStmtAux] using hW
        | false =>
          simp only [stmtSyncWellFormed, Bool.and_eq_true] at hW
          simp only [substVarStmtAux, Bool.false_eq_true, ↓reduceIte, stmtSyncWellFormed, Bool.and_eq_true,
            renameExpr_isPure_all.2.1]
          exact ⟨hW.1, (ih _ (by simp at hle; omega)).1 body le_rfl _ hW.2⟩
      | block ss => exact (ih _ (by simp at hle; omega)).2 ss le_rfl ren hW
      | loop _ mw bounds step? body =>
        simp only [stmtSyncWellFormed, Bool.and_eq_true] at hW
        simp only [substVarStmtAux, stmtSyncWellFormed, Bool.and_eq_true, renameExpr_isPure_all.1,
          renameIntervalExpr_isPure, renameOptExpr_isPure]
        exact ⟨hW.1, (ih _ (by simp at hle; omega)).1 body le_rfl _ hW.2⟩
      | allocate _ _ es dims body =>
        simp only [stmtSyncWellFormed, Bool.and_eq_true] at hW
        simp only [substVarStmtAux, stmtSyncWellFormed, Bool.and_eq_true, renameExpr_isPure_all.1,
          renameDimExprs, List.all_map]
        exact ⟨⟨hW.1.1, by simpa [Function.comp, renameDimExpr_isPure] using hW.1.2⟩,
          (ih _ (by simp at hle; omega)).1 body le_rfl _ hW.2⟩
      | makeBuffer _ base? es? dims body =>
        simp only [stmtSyncWellFormed, Bool.and_eq_true] at hW
        simp only [substVarStmtAux, stmtSyncWellFormed, Bool.and_eq_true, renameOptExpr_isPure,
          renameDimExprs, List.all_map]
        exact ⟨⟨hW.1.1, by simpa [Function.comp, renameDimExpr_isPure] using hW.1.2⟩,
          (ih _ (by simp at hle; omega)).1 body le_rfl _ hW.2⟩
      | cloneBuffer _ _ body | transpose _ _ _ body =>
        exact (ih _ (by simp at hle; omega)).1 body le_rfl _ hW
      | cropBuffer _ _ bounds body =>
        simp only [stmtSyncWellFormed, Bool.and_eq_true] at hW
        simp only [substVarStmtAux, stmtSyncWellFormed, Bool.and_eq_true, renameBoxExpr, List.all_map]
        exact ⟨by simpa [Function.comp, renameIntervalExpr_isPure] using hW.1,
          (ih _ (by simp at hle; omega)).1 body le_rfl _ hW.2⟩
      | cropDim _ _ _ bounds body =>
        simp only [stmtSyncWellFormed, Bool.and_eq_true] at hW
        simp only [substVarStmtAux, stmtSyncWellFormed, Bool.and_eq_true, renameIntervalExpr_isPure]
        exact ⟨hW.1, (ih _ (by simp at hle; omega)).1 body le_rfl _ hW.2⟩
      | sliceBuffer _ _ atCoords body =>
        simp only [stmtSyncWellFormed, Bool.and_eq_true] at hW
        simp only [substVarStmtAux, stmtSyncWellFormed, Bool.and_eq_true, renameExpr_isPure_all.2.2.1]
        exact ⟨hW.1, (ih _ (by simp at hle; omega)).1 body le_rfl _ hW.2⟩
      | sliceDim _ _ _ atCoord body =>
        simp only [stmtSyncWellFormed, Bool.and_eq_true] at hW
        simp only [substVarStmtAux, stmtSyncWellFormed, Bool.and_eq_true, renameExpr_isPure_all.1]
        exact ⟨hW.1, (ih _ (by simp at hle; omega)).1 body le_rfl _ hW.2⟩
    · intro ss hle ren hW; cases ss with
      | nil => rfl
      | cons s rest =>
        simp only [stmtListSyncWellFormed, Bool.and_eq_true] at hW
        simp only [substVarStmtListAux, stmtListSyncWellFormed, Bool.and_eq_true]
        exact ⟨(ih _ (by simp at hle; omega)).1 s le_rfl ren hW.1,
          (ih _ (by simp at hle; omega)).2 rest le_rfl ren hW.2⟩

theorem substVarStmt_syncWellFormed {oldV newV : Var} {s : Stmt}
    (hW : stmtSyncWellFormed s = true) : stmtSyncWellFormed (substVarStmt oldV newV s) = true := by
  unfold substVarStmt; split
  · exact hW
  · exact substVarStmtAux_syncWellFormed_all.1 s _ hW

theorem fusePair_syncWellFormed {s1 s2 fused : Stmt} (hF : fusePair s1 s2 = some fused)
    (h1 : stmtSyncWellFormed s1 = true) (h2 : stmtSyncWellFormed s2 = true) :
    stmtSyncWellFormed fused = true := by
  cases s1 <;> cases s2 <;> simp only [fusePair, reduceCtorEq] at hF
  all_goals
    split at hF <;> [injection hF with hF; contradiction]
    subst hF
    simp only [stmtSyncWellFormed, stmtListSyncWellFormed, Bool.and_true, Bool.and_eq_true] at h1 h2 ⊢
  · exact ⟨h1.1, h1.2, substVarStmt_syncWellFormed h2.2⟩
  · exact ⟨h1, substVarStmt_syncWellFormed h2⟩
  · exact ⟨h1.1, h1.2, substVarStmt_syncWellFormed h2.2⟩
  · exact ⟨h1.1, h1.2, substVarStmt_syncWellFormed h2.2⟩
  · exact ⟨h1.1, h1.2, substVarStmt_syncWellFormed h2.2⟩
  · exact ⟨h1.1, h1.2, substVarStmt_syncWellFormed h2.2⟩
  · exact ⟨h1, substVarStmt_syncWellFormed h2⟩

theorem fuseAdjacent_syncWellFormed :
    ∀ (ss : List Stmt), stmtListSyncWellFormed ss = true → stmtListSyncWellFormed (fuseAdjacent ss) = true
  | [], h => by simpa [fuseAdjacent] using h
  | [_], h => by simpa [fuseAdjacent] using h
  | s1 :: s2 :: rest, h => by
    simp only [stmtListSyncWellFormed, Bool.and_eq_true] at h
    unfold fuseAdjacent
    cases hF : fusePair s1 s2 with
    | none =>
      simp only [stmtListSyncWellFormed, Bool.and_eq_true]
      exact ⟨h.1, fuseAdjacent_syncWellFormed (s2 :: rest) (by simp [stmtListSyncWellFormed, h.2])⟩
    | some fused =>
      exact fuseAdjacent_syncWellFormed (fused :: rest)
        (by simp [stmtListSyncWellFormed, fusePair_syncWellFormed hF h.1 h.2.1, h.2.2])
termination_by ss => ss.length

theorem fuseSiblings_syncWellFormed_all :
    (∀ s : Stmt, stmtSyncWellFormed s = true → stmtSyncWellFormed (fuseSiblings s) = true) ∧
    (∀ ss : List Stmt, stmtListSyncWellFormed ss = true → stmtListSyncWellFormed (fuseSiblingsList ss) = true) := by
  suffices h : ∀ n : Nat,
      (∀ s : Stmt, sizeOf s ≤ n → stmtSyncWellFormed s = true → stmtSyncWellFormed (fuseSiblings s) = true) ∧
      (∀ ss : List Stmt, sizeOf ss ≤ n → stmtListSyncWellFormed ss = true → stmtListSyncWellFormed (fuseSiblingsList ss) = true) by
    exact ⟨fun s => (h (sizeOf s)).1 s le_rfl, fun ss => (h (sizeOf ss)).2 ss le_rfl⟩
  intro n; induction n using Nat.strong_induction_on with
  | ind n ih =>
    constructor
    · intro s hle hW; cases s with
      | nop | callStmt _ _ _ _ _ | copyStmt _ _ _ _ _ _ | check _ => exact hW
      | async _ _ _ => simp [stmtSyncWellFormed] at hW
      | letStmt _ body isCl _ _ =>
        cases isCl with
        | true => exact hW
        | false =>
          simp only [stmtSyncWellFormed, Bool.and_eq_true] at hW
          simp only [fuseSiblings, Bool.false_eq_true, ↓reduceIte, stmtSyncWellFormed, Bool.and_eq_true]
          exact ⟨hW.1, (ih _ (by simp at hle; omega)).1 body le_rfl hW.2⟩
      | block ss => exact fuseAdjacent_syncWellFormed _ ((ih _ (by simp at hle; omega)).2 ss le_rfl hW)
      | loop _ _ _ _ body | allocate _ _ _ _ body | makeBuffer _ _ _ _ body
      | cropBuffer _ _ _ body | cropDim _ _ _ _ body | sliceBuffer _ _ _ body | sliceDim _ _ _ _ body =>
        simp only [stmtSyncWellFormed, Bool.and_eq_true] at hW
        simp only [fuseSiblings, stmtSyncWellFormed, Bool.and_eq_true]
        exact ⟨hW.1, (ih _ (by simp at hle; omega)).1 body le_rfl hW.2⟩
      | cloneBuffer _ _ body | transpose _ _ _ body =>
        exact (ih _ (by simp at hle; omega)).1 body le_rfl hW
    · intro ss hle hW; cases ss with
      | nil => rfl
      | cons s rest =>
        simp only [stmtListSyncWellFormed, Bool.and_eq_true] at hW
        simp only [fuseSiblingsList, stmtListSyncWellFormed, Bool.and_eq_true]
        exact ⟨(ih _ (by simp at hle; omega)).1 s le_rfl hW.1,
          (ih _ (by simp at hle; omega)).2 rest le_rfl hW.2⟩

theorem fuseSiblings_syncWellFormed {s : Stmt} (h : stmtSyncWellFormed s = true) :
    stmtSyncWellFormed (fuseSiblings s) = true :=
  fuseSiblings_syncWellFormed_all.1 s h

/-! ### Section 2: Uniform Pure View Descriptor (`PureView`) -/

/-- Uniform descriptor for the 7 pure buffer-view statement constructors fused by `fusePair`. -/
inductive PureView where
  | makeBuffer (base? es? : Option Expr) (dims : List DimExpr)
  | cloneBuffer (src : Var)
  | cropBuffer (src : Var) (bounds : BoxExpr)
  | cropDim (src : Var) (dim : Nat) (bounds : IntervalExpr)
  | sliceBuffer (src : Var) (atCoords : List (Option Expr))
  | sliceDim (src : Var) (dim : Nat) (atCoord : Expr)
  | transpose (src : Var) (dims : List (Option Nat))

def PureView.wrap : PureView → Var → Stmt → Stmt
  | .makeBuffer base? es? dims, sym, body => .makeBuffer sym base? es? dims body
  | .cloneBuffer src, sym, body => .cloneBuffer sym src body
  | .cropBuffer src bounds, sym, body => .cropBuffer sym src bounds body
  | .cropDim src dim bounds, sym, body => .cropDim sym src dim bounds body
  | .sliceBuffer src atCoords, sym, body => .sliceBuffer sym src atCoords body
  | .sliceDim src dim atCoord, sym, body => .sliceDim sym src dim atCoord body
  | .transpose src dims, sym, body => .transpose sym src dims body

def PureView.isPure : PureView → Bool
  | .makeBuffer base? es? dims => isPureOptExpr base? && isPureOptExpr es? && dims.all isPureDimExpr
  | .cloneBuffer _ => true
  | .cropBuffer _ bounds => bounds.all isPureIntervalExpr
  | .cropDim _ _ bounds => isPureIntervalExpr bounds
  | .sliceBuffer _ atCoords => isPureExprOptList atCoords
  | .sliceDim _ _ atCoord => isPureExpr atCoord
  | .transpose _ _ => true

/-- Semantic pure-view witness: in any concurrent state `cs`, executing `v.wrap sym body` in `env`
    takes 1 `NoFailStep` to `body` with `env.set sym (.buf buf)` without mutating `cs.shared`. -/
def PureView.EvalOk (v : PureView) (opEnv : OpEnv) (env : Env) (buf : BufferVal) : Prop :=
  ∀ (cs : ConcState) (tid : TaskId) (sym : Var) (body : Stmt) (k : List KontFrame),
    cs.tasks[tid.id]? = some (.running (v.wrap sym body) env k) →
    NoFailStep opEnv tid false cs (cs.setTask tid (.running body (env.set sym (.buf buf)) (.restoreEnv env :: k)))

/-- Unpack a successful `fusePair s1 s2 = some fused` into a `PureView` triple. -/
theorem fusePair_unpack {s1 s2 fused : Stmt} (hF : fusePair s1 s2 = some fused) :
    ∃ (v : PureView) (sym₁ sym₂ : Var) (b₁ b₂ : Stmt),
      v.isPure = true ∧ canFuseSym sym₁ sym₂ b₂ = true ∧
      s1 = v.wrap sym₁ b₁ ∧ s2 = v.wrap sym₂ b₂ ∧
      fused = v.wrap sym₁ (.block [b₁, substVarStmt sym₂ sym₁ b₂]) := by
  cases s1 <;> cases s2 <;> simp only [fusePair, reduceCtorEq] at hF
  case makeBuffer.makeBuffer =>
    split at hF <;> [injection hF with hF; contradiction]; subst hF
    rename_i hC; simp only [Bool.and_eq_true, optExprEq_iff, dimExprListEq_iff] at hC
    rcases hC with ⟨⟨⟨⟨⟨⟨rfl, rfl⟩, rfl⟩, hPB⟩, hPE⟩, hPD⟩, hCS⟩
    exact ⟨.makeBuffer _ _ _, _, _, _, _, by simp [PureView.isPure, hPB, hPE, hPD], hCS, rfl, rfl, rfl⟩
  case cloneBuffer.cloneBuffer =>
    split at hF <;> [injection hF with hF; contradiction]; subst hF
    rename_i hC; simp only [Bool.and_eq_true, beq_iff_eq] at hC; rcases hC with ⟨rfl, hCS⟩
    exact ⟨.cloneBuffer _, _, _, _, _, rfl, hCS, rfl, rfl, rfl⟩
  case cropBuffer.cropBuffer =>
    split at hF <;> [injection hF with hF; contradiction]; subst hF
    rename_i hC; simp only [Bool.and_eq_true, beq_iff_eq, boxExprEq_iff] at hC; rcases hC with ⟨⟨⟨rfl, rfl⟩, hP⟩, hCS⟩
    exact ⟨.cropBuffer _ _, _, _, _, _, hP, hCS, rfl, rfl, rfl⟩
  case cropDim.cropDim =>
    split at hF <;> [injection hF with hF; contradiction]; subst hF
    rename_i hC; simp only [Bool.and_eq_true, beq_iff_eq, intervalExprEq_iff] at hC; rcases hC with ⟨⟨⟨⟨rfl, rfl⟩, rfl⟩, hP⟩, hCS⟩
    exact ⟨.cropDim _ _ _, _, _, _, _, hP, hCS, rfl, rfl, rfl⟩
  case sliceBuffer.sliceBuffer =>
    split at hF <;> [injection hF with hF; contradiction]; subst hF
    rename_i hC; simp only [Bool.and_eq_true, beq_iff_eq, optExprListEq_iff] at hC; rcases hC with ⟨⟨⟨rfl, rfl⟩, hP⟩, hCS⟩
    exact ⟨.sliceBuffer _ _, _, _, _, _, hP, hCS, rfl, rfl, rfl⟩
  case sliceDim.sliceDim =>
    split at hF <;> [injection hF with hF; contradiction]; subst hF
    rename_i hC; simp only [Bool.and_eq_true, beq_iff_eq, exprEq_iff] at hC; rcases hC with ⟨⟨⟨⟨rfl, rfl⟩, rfl⟩, hP⟩, hCS⟩
    exact ⟨.sliceDim _ _ _, _, _, _, _, hP, hCS, rfl, rfl, rfl⟩
  case transpose.transpose =>
    split at hF <;> [injection hF with hF; contradiction]; subst hF
    rename_i hC; simp only [Bool.and_eq_true, beq_iff_eq] at hC; rcases hC with ⟨⟨rfl, rfl⟩, hCS⟩
    exact ⟨.transpose _ _, _, _, _, _, rfl, hCS, rfl, rfl, rfl⟩

private def MakeBufferBaseConcOk (opEnv : OpEnv) (td : TaskId → Bool) (env : Env)
    (sh1 sh2 : RuntimeState) (base? : Option Expr) (bv? : Option RuntimeVal) : Prop :=
  match base? with
  | none => bv? = none ∧ sh2 = sh1
  | some be => ∃ bv, evalExpr opEnv.exprFns td env sh1 be = .ok (bv, sh2) ∧ bv? = some bv

private theorem makeBufferBaseConcOk_pure {opEnv : OpEnv} {td : TaskId → Bool} {env : Env}
    {sh1 sh2 : RuntimeState} {base? : Option Expr} {bv? : Option RuntimeVal}
    (hP : isPureOptExpr base? = true)
    (h : MakeBufferBaseConcOk opEnv td env sh1 sh2 base? bv?) :
    sh2 = sh1 ∧ ∀ (c : ConcState), MakeBufferBaseConcOk opEnv c.isTaskDone env c.shared c.shared base? bv? := by
  cases base? with
  | none => exact ⟨h.2, fun _ => ⟨h.1, rfl⟩⟩
  | some be =>
    rcases h with ⟨bv, hbv, hEq⟩
    exact ⟨eval_pure_ok_st_eq (evalExpr_of_isPure _ _ _ _ _ _ be hP) hbv,
      fun c => ⟨bv, eval_pure_ok_transfer (evalExpr_of_isPure _ _ _ _ _ _ be hP) hbv, hEq⟩⟩

/-- Any `NoFailStep` executing a pure view `v.wrap sym body` preserves `cs.shared` and produces
    a state-independent `PureView.EvalOk` witness for the resulting buffer `buf`. -/
theorem pureView_step_extract {opEnv : OpEnv} {v : PureView} {sym : Var} {body : Stmt}
    {env : Env} {k : List KontFrame} {tid : TaskId} {isPar : Bool} {cs cs' : ConcState}
    (hP : v.isPure = true)
    (hAt : cs.tasks[tid.id]? = some (.running (v.wrap sym body) env k))
    (hStep : NoFailStep opEnv tid isPar cs cs') :
    ∃ buf : BufferVal,
      isPar = false ∧
      cs' = cs.setTask tid (.running body (env.set sym (.buf buf)) (.restoreEnv env :: k)) ∧
      v.EvalOk opEnv env buf := by
  cases v with
  | makeBuffer base? es? dims =>
    simp only [PureView.isPure, Bool.and_eq_true] at hP
    simp only [PureView.wrap] at hAt
    cases hStep with
    | step_makeBuffer_ok hAt' h1 h2 h3 h4 h5 =>
      rw [hAt] at hAt'; cases hAt'
      have hs1 := eval_pure_ok_st_eq (evalOptIntExpr_of_isPure (td₂ := cs.isTaskDone) (st₂ := cs.shared) hP.1.2) h1
      subst hs1
      obtain ⟨hs2, h2Rep⟩ := makeBufferBaseConcOk_pure hP.1.1 h2
      subst hs2
      have hs3 := eval_pure_ok_st_eq (evalDimExprs_of_isPure (td₂ := cs.isTaskDone) (st₂ := cs.shared) hP.2) h3
      subst hs3
      refine ⟨_, rfl, rfl, fun c t sy bd kk hA => ?_⟩
      exact .step_makeBuffer_ok hA
        (eval_pure_ok_transfer (evalOptIntExpr_of_isPure (td₁ := c.isTaskDone) (st₁ := c.shared) hP.1.2) h1)
        (h2Rep c)
        (eval_pure_ok_transfer (evalDimExprs_of_isPure (td₁ := c.isTaskDone) (st₁ := c.shared) hP.2) h3)
        h4 h5
    | _ => simp [hAt] at *
  | cloneBuffer src =>
    simp only [PureView.wrap] at hAt
    cases hStep with
    | step_cloneBuffer hAt' hs =>
      rw [hAt] at hAt'; cases hAt'
      exact ⟨_, rfl, rfl, fun c t sy bd kk hA => .step_cloneBuffer hA hs⟩
    | _ => simp [hAt] at *
  | cropBuffer src bounds =>
    simp only [PureView.wrap] at hAt
    cases hStep with
    | step_cropBuffer hAt' hs hb =>
      rw [hAt] at hAt'; cases hAt'
      have hs1 := eval_pure_ok_st_eq (evalOptIntervalList_of_isPure (td₂ := cs.isTaskDone) (st₂ := cs.shared) hP) hb
      subst hs1
      exact ⟨_, rfl, rfl, fun c t sy bd kk hA =>
        .step_cropBuffer hA hs (eval_pure_ok_transfer (evalOptIntervalList_of_isPure (td₁ := c.isTaskDone) (st₁ := c.shared) hP) hb)⟩
    | _ => simp [hAt] at *
  | cropDim src dim bounds =>
    simp only [PureView.wrap] at hAt
    cases hStep with
    | step_cropDim hAt' hs hb =>
      rw [hAt] at hAt'; cases hAt'
      have hs1 := eval_pure_ok_st_eq (evalIntervalExprWithDefault_of_isPure (td₂ := cs.isTaskDone) (st₂ := cs.shared) hP) hb
      subst hs1
      exact ⟨_, rfl, rfl, fun c t sy bd kk hA =>
        .step_cropDim hA hs (eval_pure_ok_transfer (evalIntervalExprWithDefault_of_isPure (td₁ := c.isTaskDone) (st₁ := c.shared) hP) hb)⟩
    | _ => simp [hAt] at *
  | sliceBuffer src atCoords =>
    simp only [PureView.wrap] at hAt
    cases hStep with
    | step_sliceBuffer hAt' hs hb =>
      rw [hAt] at hAt'; cases hAt'
      have hs1 := eval_pure_ok_st_eq (evalOptIntExprList_of_isPure _ cs.isTaskDone cs.isTaskDone env cs.shared cs.shared _ hP) hb
      subst hs1
      exact ⟨_, rfl, rfl, fun c t sy bd kk hA =>
        .step_sliceBuffer hA hs (eval_pure_ok_transfer (evalOptIntExprList_of_isPure _ c.isTaskDone cs.isTaskDone env c.shared _ _ hP) hb)⟩
    | _ => simp [hAt] at *
  | sliceDim src dim atCoord =>
    simp only [PureView.wrap] at hAt
    cases hStep with
    | step_sliceDim hAt' hs hb =>
      rw [hAt] at hAt'; cases hAt'
      have hs1 := eval_pure_ok_st_eq (evalIntExpr_of_isPure (td₂ := cs.isTaskDone) (st₂ := cs.shared) hP) hb
      subst hs1
      exact ⟨_, rfl, rfl, fun c t sy bd kk hA =>
        .step_sliceDim hA hs (eval_pure_ok_transfer (evalIntExpr_of_isPure (td₁ := c.isTaskDone) (st₁ := c.shared) hP) hb)⟩
    | _ => simp [hAt] at *
  | transpose src dims =>
    simp only [PureView.wrap] at hAt
    cases hStep with
    | step_transpose hAt' hs =>
      rw [hAt] at hAt'; cases hAt'
      exact ⟨_, rfl, rfl, fun c t sy bd kk hA => .step_transpose hA hs⟩
    | _ => simp [hAt] at *

/-! ### Section 3: Decomposition of `fuseSiblings` into Atomic `OneFuseStep`s -/

mutual

/-- Single-redex sibling fusion anywhere inside a `Stmt`. -/
inductive OneFuseStep : Stmt → Stmt → Prop where
  | block {ss1 ss2} : OneFuseListStep ss1 ss2 → OneFuseStep (.block ss1) (.block ss2)
  | letStmt {lets b1 b2 isCo maxS} :
      OneFuseStep b1 b2 → OneFuseStep (.letStmt lets b1 false isCo maxS) (.letStmt lets b2 false isCo maxS)
  | loop {sym mw bounds step? b1 b2} :
      OneFuseStep b1 b2 → OneFuseStep (.loop sym mw bounds step? b1) (.loop sym mw bounds step? b2)
  | allocate {sym st es dims b1 b2} :
      OneFuseStep b1 b2 → OneFuseStep (.allocate sym st es dims b1) (.allocate sym st es dims b2)
  | makeBuffer {sym base? es? dims b1 b2} :
      OneFuseStep b1 b2 → OneFuseStep (.makeBuffer sym base? es? dims b1) (.makeBuffer sym base? es? dims b2)
  | cloneBuffer {sym src b1 b2} :
      OneFuseStep b1 b2 → OneFuseStep (.cloneBuffer sym src b1) (.cloneBuffer sym src b2)
  | cropBuffer {sym src bounds b1 b2} :
      OneFuseStep b1 b2 → OneFuseStep (.cropBuffer sym src bounds b1) (.cropBuffer sym src bounds b2)
  | cropDim {sym src dim bounds b1 b2} :
      OneFuseStep b1 b2 → OneFuseStep (.cropDim sym src dim bounds b1) (.cropDim sym src dim bounds b2)
  | sliceBuffer {sym src atCoords b1 b2} :
      OneFuseStep b1 b2 → OneFuseStep (.sliceBuffer sym src atCoords b1) (.sliceBuffer sym src atCoords b2)
  | sliceDim {sym src dim atCoord b1 b2} :
      OneFuseStep b1 b2 → OneFuseStep (.sliceDim sym src dim atCoord b1) (.sliceDim sym src dim atCoord b2)
  | transpose {sym src dims b1 b2} :
      OneFuseStep b1 b2 → OneFuseStep (.transpose sym src dims b1) (.transpose sym src dims b2)
  | async_task {sym? t1 t2 body} :
      OneFuseStep t1 t2 → OneFuseStep (.async sym? t1 body) (.async sym? t2 body)
  | async_body {sym? task b1 b2} :
      OneFuseStep b1 b2 → OneFuseStep (.async sym? task b1) (.async sym? task b2)

/-- Single-redex sibling fusion inside a `List Stmt`. -/
inductive OneFuseListStep : List Stmt → List Stmt → Prop where
  | fuse_head {s1 s2 fused rest} :
      fusePair s1 s2 = some fused → OneFuseListStep (s1 :: s2 :: rest) (fused :: rest)
  | step_head {s1 s2 rest} :
      OneFuseStep s1 s2 → OneFuseListStep (s1 :: rest) (s2 :: rest)
  | step_tail {s r1 r2} :
      OneFuseListStep r1 r2 → OneFuseListStep (s :: r1) (s :: r2)

end

mutual

private theorem oneFuseStep_hasNoClosures :
    ∀ {s1 s2}, OneFuseStep s1 s2 → stmtHasNoClosures s1 = true → stmtHasNoClosures s2 = true
  | _, _, .block hl, hnc => oneFuseListStep_hasNoClosures hl hnc
  | _, _, .letStmt hb, hnc => by simp only [stmtHasNoClosures] at hnc ⊢; exact oneFuseStep_hasNoClosures hb (by simpa using hnc)
  | _, _, .loop hb, hnc => by simp only [stmtHasNoClosures] at hnc ⊢; exact oneFuseStep_hasNoClosures hb hnc
  | _, _, .allocate hb, hnc => by simp only [stmtHasNoClosures] at hnc ⊢; exact oneFuseStep_hasNoClosures hb hnc
  | _, _, .makeBuffer hb, hnc => by simp only [stmtHasNoClosures] at hnc ⊢; exact oneFuseStep_hasNoClosures hb hnc
  | _, _, .cloneBuffer hb, hnc => by simp only [stmtHasNoClosures] at hnc ⊢; exact oneFuseStep_hasNoClosures hb hnc
  | _, _, .cropBuffer hb, hnc => by simp only [stmtHasNoClosures] at hnc ⊢; exact oneFuseStep_hasNoClosures hb hnc
  | _, _, .cropDim hb, hnc => by simp only [stmtHasNoClosures] at hnc ⊢; exact oneFuseStep_hasNoClosures hb hnc
  | _, _, .sliceBuffer hb, hnc => by simp only [stmtHasNoClosures] at hnc ⊢; exact oneFuseStep_hasNoClosures hb hnc
  | _, _, .sliceDim hb, hnc => by simp only [stmtHasNoClosures] at hnc ⊢; exact oneFuseStep_hasNoClosures hb hnc
  | _, _, .transpose hb, hnc => by simp only [stmtHasNoClosures] at hnc ⊢; exact oneFuseStep_hasNoClosures hb hnc
  | _, _, .async_task ht, hnc => by
    simp only [stmtHasNoClosures, Bool.and_eq_true] at hnc ⊢; exact ⟨oneFuseStep_hasNoClosures ht hnc.1, hnc.2⟩
  | _, _, .async_body hb, hnc => by
    simp only [stmtHasNoClosures, Bool.and_eq_true] at hnc ⊢; exact ⟨hnc.1, oneFuseStep_hasNoClosures hb hnc.2⟩

private theorem oneFuseListStep_hasNoClosures :
    ∀ {ss1 ss2}, OneFuseListStep ss1 ss2 → stmtListHasNoClosures ss1 = true → stmtListHasNoClosures ss2 = true
  | _, _, .fuse_head hF, hnc => by
    simp only [stmtListHasNoClosures, Bool.and_eq_true] at hnc ⊢
    exact ⟨fusePair_hasNoClosures hF hnc.1 hnc.2.1, hnc.2.2⟩
  | _, _, .step_head hs, hnc => by
    simp only [stmtListHasNoClosures, Bool.and_eq_true] at hnc ⊢
    exact ⟨oneFuseStep_hasNoClosures hs hnc.1, hnc.2⟩
  | _, _, .step_tail ht, hnc => by
    simp only [stmtListHasNoClosures, Bool.and_eq_true] at hnc ⊢
    exact ⟨hnc.1, oneFuseListStep_hasNoClosures ht hnc.2⟩

end

private theorem reflTransGen_map {α β : Type _} {R : α → α → Prop} {S : β → β → Prop}
    (f : α → β) (hf : ∀ {a b}, R a b → S (f a) (f b)) {a b : α}
    (h : Relation.ReflTransGen R a b) : Relation.ReflTransGen S (f a) (f b) := by
  induction h with
  | refl => exact .refl
  | tail _ hStep ih => exact ih.tail (hf hStep)

private theorem fuseAdjacent_reflTransGen :
    ∀ ss : List Stmt, Relation.ReflTransGen OneFuseListStep ss (fuseAdjacent ss)
  | [] => by simp [fuseAdjacent]; exact .refl
  | [s] => by simp [fuseAdjacent]; exact .refl
  | s1 :: s2 :: rest => by
    unfold fuseAdjacent
    cases hF : fusePair s1 s2 with
    | none => exact reflTransGen_map (s1 :: ·) OneFuseListStep.step_tail (fuseAdjacent_reflTransGen (s2 :: rest))
    | some fused =>
      exact Relation.ReflTransGen.head (.fuse_head hF) (fuseAdjacent_reflTransGen (fused :: rest))
termination_by ss => ss.length

theorem fuseSiblings_reflTransGen_all :
    (∀ s : Stmt, Relation.ReflTransGen OneFuseStep s (fuseSiblings s)) ∧
    (∀ ss : List Stmt, Relation.ReflTransGen OneFuseListStep ss (fuseSiblingsList ss)) := by
  suffices h : ∀ n : Nat,
      (∀ s : Stmt, sizeOf s ≤ n → Relation.ReflTransGen OneFuseStep s (fuseSiblings s)) ∧
      (∀ ss : List Stmt, sizeOf ss ≤ n → Relation.ReflTransGen OneFuseListStep ss (fuseSiblingsList ss)) by
    exact ⟨fun s => (h (sizeOf s)).1 s le_rfl, fun ss => (h (sizeOf ss)).2 ss le_rfl⟩
  intro n; induction n using Nat.strong_induction_on with
  | ind n ih =>
    constructor
    · intro s hle; cases s with
      | nop | callStmt _ _ _ _ _ | copyStmt _ _ _ _ _ _ | check _ => exact .refl
      | letStmt lets body isCl isCo maxS =>
        cases isCl with
        | true => exact .refl
        | false =>
          exact reflTransGen_map (Stmt.letStmt lets · false isCo maxS) OneFuseStep.letStmt
            ((ih _ (by simp at hle; omega)).1 body le_rfl)
      | block ss =>
        exact (reflTransGen_map Stmt.block OneFuseStep.block ((ih _ (by simp at hle; omega)).2 ss le_rfl)).trans
          (reflTransGen_map Stmt.block OneFuseStep.block (fuseAdjacent_reflTransGen (fuseSiblingsList ss)))
      | loop sym mw b st body =>
        exact reflTransGen_map (Stmt.loop sym mw b st) OneFuseStep.loop ((ih _ (by simp at hle; omega)).1 body le_rfl)
      | allocate sym st es dims body =>
        exact reflTransGen_map (Stmt.allocate sym st es dims) OneFuseStep.allocate ((ih _ (by simp at hle; omega)).1 body le_rfl)
      | makeBuffer sym base? es? dims body =>
        exact reflTransGen_map (Stmt.makeBuffer sym base? es? dims) OneFuseStep.makeBuffer ((ih _ (by simp at hle; omega)).1 body le_rfl)
      | cloneBuffer sym src body =>
        exact reflTransGen_map (Stmt.cloneBuffer sym src) OneFuseStep.cloneBuffer ((ih _ (by simp at hle; omega)).1 body le_rfl)
      | cropBuffer sym src b body =>
        exact reflTransGen_map (Stmt.cropBuffer sym src b) OneFuseStep.cropBuffer ((ih _ (by simp at hle; omega)).1 body le_rfl)
      | cropDim sym src d b body =>
        exact reflTransGen_map (Stmt.cropDim sym src d b) OneFuseStep.cropDim ((ih _ (by simp at hle; omega)).1 body le_rfl)
      | sliceBuffer sym src a body =>
        exact reflTransGen_map (Stmt.sliceBuffer sym src a) OneFuseStep.sliceBuffer ((ih _ (by simp at hle; omega)).1 body le_rfl)
      | sliceDim sym src d a body =>
        exact reflTransGen_map (Stmt.sliceDim sym src d a) OneFuseStep.sliceDim ((ih _ (by simp at hle; omega)).1 body le_rfl)
      | transpose sym src d body =>
        exact reflTransGen_map (Stmt.transpose sym src d) OneFuseStep.transpose ((ih _ (by simp at hle; omega)).1 body le_rfl)
      | async sym? task body =>
        exact (reflTransGen_map (fun t => Stmt.async sym? t body) OneFuseStep.async_task
            ((ih _ (by simp at hle; omega)).1 task le_rfl)).trans
          (reflTransGen_map (Stmt.async sym? (fuseSiblings task)) OneFuseStep.async_body
            ((ih _ (by simp at hle; omega)).1 body le_rfl))
    · intro ss hle; cases ss with
      | nil => exact .refl
      | cons s rest =>
        exact (reflTransGen_map (· :: rest) OneFuseListStep.step_head ((ih _ (by simp at hle; omega)).1 s le_rfl)).trans
          (reflTransGen_map (fuseSiblings s :: ·) OneFuseListStep.step_tail ((ih _ (by simp at hle; omega)).2 rest le_rfl))

/-! ### Section 4: Single-Redex Concurrent Simulation Relation -/

/-- Continuation correspondence for `substVarStmtAux` with an arbitrary base continuation relation. -/
inductive SubstKontRel (newV : Var) (KBase : List KontFrame → List KontFrame → Prop) :
    List KontFrame → List KontFrame → Prop where
  | base {kOpt kOrig} : KBase kOpt kOrig → SubstKontRel newV KBase kOpt kOrig
  | seq {ren ss envOpt envOrig kOpt kOrig} :
      stmtListHasNoClosures ss = true →
      RenTargets newV ren →
      stmtListHasVar newV ss = false →
      EnvRenRel (stmtListFreeVars ss) ren envOpt envOrig →
      SubstKontRel newV KBase kOpt kOrig →
      SubstKontRel newV KBase (.seq (substVarStmtListAux ren ss) envOpt :: kOpt) (.seq ss envOrig :: kOrig)
  | restoreEnv {sOpt sOrig kOpt kOrig} :
      SubstKontRel newV KBase kOpt kOrig →
      SubstKontRel newV KBase (.restoreEnv sOpt :: kOpt) (.restoreEnv sOrig :: kOrig)
  | freeOnExit {id sOpt sOrig kOpt kOrig} :
      SubstKontRel newV KBase kOpt kOrig →
      SubstKontRel newV KBase (.freeOnExit id sOpt :: kOpt) (.freeOnExit id sOrig :: kOrig)
  | loopNext {ren sym iters body sOpt sOrig kOpt kOrig} :
      stmtHasNoClosures body = true →
      RenTargets newV ren →
      sym ≠ newV →
      stmtHasVar newV body = false →
      EnvRenRel ((stmtFreeVars body).filter (· != sym)) ren sOpt sOrig →
      SubstKontRel newV KBase kOpt kOrig →
      SubstKontRel newV KBase
        (.loopNext sym iters (substVarStmtAux (ren.set sym sym) body) sOpt :: kOpt)
        (.loopNext sym iters body sOrig :: kOrig)
  | joinLoop {children sOpt sOrig kOpt kOrig} :
      SubstKontRel newV KBase kOpt kOrig →
      SubstKontRel newV KBase (.joinLoop children sOpt :: kOpt) (.joinLoop children sOrig :: kOrig)

/-- Continuation correspondence for a single `OneFuseStep` redex. -/
inductive OneFuseKontRel (opEnv : OpEnv) : List KontFrame → List KontFrame → Prop where
  | same (k : List KontFrame) : OneFuseKontRel opEnv k k
  | seq_list {ssOrig ssOpt env kOpt kOrig} :
      OneFuseListStep ssOrig ssOpt →
      stmtListHasNoClosures ssOrig = true →
      OneFuseKontRel opEnv kOpt kOrig →
      OneFuseKontRel opEnv (.seq ssOpt env :: kOpt) (.seq ssOrig env :: kOrig)
  | seq_same {ss env kOpt kOrig} :
      stmtListHasNoClosures ss = true →
      OneFuseKontRel opEnv kOpt kOrig →
      OneFuseKontRel opEnv (.seq ss env :: kOpt) (.seq ss env :: kOrig)
  | restoreEnv {sOpt sOrig kOpt kOrig} :
      OneFuseKontRel opEnv kOpt kOrig →
      OneFuseKontRel opEnv (.restoreEnv sOpt :: kOpt) (.restoreEnv sOrig :: kOrig)
  | freeOnExit {id sOpt sOrig kOpt kOrig} :
      OneFuseKontRel opEnv kOpt kOrig →
      OneFuseKontRel opEnv (.freeOnExit id sOpt :: kOpt) (.freeOnExit id sOrig :: kOrig)
  | loopNext_step {sym iters bOrig bOpt env kOpt kOrig} :
      OneFuseStep bOrig bOpt →
      stmtHasNoClosures bOrig = true →
      OneFuseKontRel opEnv kOpt kOrig →
      OneFuseKontRel opEnv (.loopNext sym iters bOpt env :: kOpt) (.loopNext sym iters bOrig env :: kOrig)
  | loopNext_same {sym iters body env kOpt kOrig} :
      stmtHasNoClosures body = true →
      OneFuseKontRel opEnv kOpt kOrig →
      OneFuseKontRel opEnv (.loopNext sym iters body env :: kOpt) (.loopNext sym iters body env :: kOrig)
  | joinLoop {children sOpt sOrig kOpt kOrig} :
      OneFuseKontRel opEnv kOpt kOrig →
      OneFuseKontRel opEnv (.joinLoop children sOpt :: kOpt) (.joinLoop children sOrig :: kOrig)
  | skip_empty_seq_opt {env kOpt kOrig} :
      OneFuseKontRel opEnv kOpt kOrig →
      OneFuseKontRel opEnv (.seq [] env :: kOpt) kOrig
  | fused_b2 {v : PureView} {sym₁ sym₂ b₂ env buf rest kOpt kOrig} :
      v.EvalOk opEnv env buf →
      canFuseSym sym₁ sym₂ b₂ = true →
      stmtHasNoClosures b₂ = true →
      stmtListHasNoClosures rest = true →
      OneFuseKontRel opEnv kOpt kOrig →
      OneFuseKontRel opEnv
        (.seq [substVarStmt sym₂ sym₁ b₂] (env.set sym₁ (.buf buf)) :: .restoreEnv env :: .seq rest env :: kOpt)
        (.restoreEnv env :: .seq (v.wrap sym₂ b₂ :: rest) env :: kOrig)

/-- Per-task correspondence for a single `OneFuseStep` redex. -/
inductive OneFuseTaskRel (opEnv : OpEnv) : TaskStatus → TaskStatus → Prop where
  | same (t : TaskStatus) : OneFuseTaskRel opEnv t t
  | in_same {s env kOpt kOrig} :
      stmtHasNoClosures s = true →
      OneFuseKontRel opEnv kOpt kOrig →
      OneFuseTaskRel opEnv (.running s env kOpt) (.running s env kOrig)
  | ctx {sOrig sOpt env kOpt kOrig} :
      OneFuseStep sOrig sOpt →
      stmtHasNoClosures sOrig = true →
      OneFuseKontRel opEnv kOpt kOrig →
      OneFuseTaskRel opEnv (.running sOpt env kOpt) (.running sOrig env kOrig)
  | enter_redex {v : PureView} {sym₁ sym₂ b₁ b₂ env rest kOpt kOrig} :
      v.isPure = true →
      canFuseSym sym₁ sym₂ b₂ = true →
      stmtHasNoClosures b₁ = true →
      stmtHasNoClosures b₂ = true →
      stmtListHasNoClosures rest = true →
      OneFuseKontRel opEnv kOpt kOrig →
      OneFuseTaskRel opEnv
        (.running (v.wrap sym₁ (.block [b₁, substVarStmt sym₂ sym₁ b₂])) env (.seq rest env :: kOpt))
        (.running (v.wrap sym₁ b₁) env (.seq (v.wrap sym₂ b₂ :: rest) env :: kOrig))
  | redex_block {v : PureView} {sym₁ sym₂ b₁ b₂ env buf rest kOpt kOrig} :
      v.EvalOk opEnv env buf →
      canFuseSym sym₁ sym₂ b₂ = true →
      stmtHasNoClosures b₁ = true →
      stmtHasNoClosures b₂ = true →
      stmtListHasNoClosures rest = true →
      OneFuseKontRel opEnv kOpt kOrig →
      OneFuseTaskRel opEnv
        (.running (.block [b₁, substVarStmt sym₂ sym₁ b₂]) (env.set sym₁ (.buf buf)) (.restoreEnv env :: .seq rest env :: kOpt))
        (.running b₁ (env.set sym₁ (.buf buf)) (.restoreEnv env :: .seq (v.wrap sym₂ b₂ :: rest) env :: kOrig))
  | redex_seq {v : PureView} {sym₁ sym₂ b₁ b₂ env buf rest kOpt kOrig} :
      v.EvalOk opEnv env buf →
      canFuseSym sym₁ sym₂ b₂ = true →
      stmtHasNoClosures b₁ = true →
      stmtHasNoClosures b₂ = true →
      stmtListHasNoClosures rest = true →
      OneFuseKontRel opEnv kOpt kOrig →
      OneFuseTaskRel opEnv
        (.returnOk (.seq [b₁, substVarStmt sym₂ sym₁ b₂] (env.set sym₁ (.buf buf)) :: .restoreEnv env :: .seq rest env :: kOpt))
        (.running b₁ (env.set sym₁ (.buf buf)) (.restoreEnv env :: .seq (v.wrap sym₂ b₂ :: rest) env :: kOrig))
  | in_subst {newV ren s envOpt envOrig kOpt kOrig} :
      RenTargets newV ren →
      stmtHasVar newV s = false →
      stmtHasNoClosures s = true →
      EnvRenRel (stmtFreeVars s) ren envOpt envOrig →
      SubstKontRel newV (OneFuseKontRel opEnv) kOpt kOrig →
      OneFuseTaskRel opEnv (.running (substVarStmtAux ren s) envOpt kOpt) (.running s envOrig kOrig)
  | returnOk_subst {newV kOpt kOrig} :
      SubstKontRel newV (OneFuseKontRel opEnv) kOpt kOrig →
      OneFuseTaskRel opEnv (.returnOk kOpt) (.returnOk kOrig)
  | returnOk {kOpt kOrig} :
      OneFuseKontRel opEnv kOpt kOrig →
      OneFuseTaskRel opEnv (.returnOk kOpt) (.returnOk kOrig)
  | done (code : Int) :
      OneFuseTaskRel opEnv (.done code) (.done code)

private theorem oneFuseTaskRel_donePres (opEnv : OpEnv) : TaskRelDonePres (OneFuseTaskRel opEnv) :=
  ⟨fun _ _ h => by cases h <;> rfl, fun _ _ h => by cases h <;> rfl⟩

/-! ### Section 5: Single-Step Simulation Proofs -/

section OneFuseStepSim
variable {opEnv : OpEnv}

/-- Generic transfer: when task `tid` is literally identical in `csOpt` and `csOrig` under a
    reflexive, done-preserving `ConcStateRel R`, any `NoFailStep` transfers 1-to-1 to `csOrig`. -/
private theorem noFailStep_same_task {R : TaskStatus → TaskStatus → Prop}
    (hPres : TaskRelDonePres R) (hRefl : ∀ t, R t t)
    {tid : TaskId} {isPar : Bool} {csOpt csOpt' csOrig : ConcState} {t : TaskStatus}
    (hRel : ConcStateRel R csOpt csOrig)
    (hOpt : csOpt.tasks[tid.id]? = some t) (hOrig : csOrig.tasks[tid.id]? = some t)
    (hStep : NoFailStep opEnv tid isPar csOpt csOpt') :
    ∃ csOrig', NoFailStep opEnv tid isPar csOrig csOrig' ∧ ConcStateRel R csOpt' csOrig' := by
  have hSh := hRel.shared_eq
  have hTD := concStateRel_isTaskDone hPres hRel
  have hAD := concStateRel_allDone hPres hRel
  have hFF := concStateRel_firstFailureCode hPres hRel
  cases hStep with
  | ret_done hAt => rw [hOpt] at hAt; injection hAt with hEq; subst hEq; exact ⟨_, .ret_done hOrig, concStateRel_setTask_sameShared hRel tid (hRefl _)⟩
  | ret_seq_nil hAt => rw [hOpt] at hAt; injection hAt with hEq; subst hEq; exact ⟨_, .ret_seq_nil hOrig, concStateRel_setTask_sameShared hRel tid (hRefl _)⟩
  | ret_seq_cons hAt => rw [hOpt] at hAt; injection hAt with hEq; subst hEq; exact ⟨_, .ret_seq_cons hOrig, concStateRel_setTask_sameShared hRel tid (hRefl _)⟩
  | ret_restoreEnv hAt => rw [hOpt] at hAt; injection hAt with hEq; subst hEq; exact ⟨_, .ret_restoreEnv hOrig, concStateRel_setTask_sameShared hRel tid (hRefl _)⟩
  | ret_freeOnExit hAt => rw [hOpt] at hAt; injection hAt with hEq; subst hEq; exact ⟨_, .ret_freeOnExit hOrig, concStateRel_freeOnShared (concStateRel_setTask_sameShared hRel tid (hRefl _)) _⟩
  | ret_loopNext_nil hAt => rw [hOpt] at hAt; injection hAt with hEq; subst hEq; exact ⟨_, .ret_loopNext_nil hOrig, concStateRel_setTask_sameShared hRel tid (hRefl _)⟩
  | ret_loopNext_cons hAt => rw [hOpt] at hAt; injection hAt with hEq; subst hEq; exact ⟨_, .ret_loopNext_cons hOrig, concStateRel_setTask_sameShared hRel tid (hRefl _)⟩
  | ret_joinLoop hAt h1 h2 =>
    rw [hOpt] at hAt; injection hAt with hEq; subst hEq; rw [hAD] at h1; rw [hFF] at h2
    exact ⟨_, .ret_joinLoop hOrig h1 h2, concStateRel_setTask_sameShared hRel tid (hRefl _)⟩
  | step_nop hAt => rw [hOpt] at hAt; injection hAt with hEq; subst hEq; exact ⟨_, .step_nop hOrig, concStateRel_setTask_sameShared hRel tid (hRefl _)⟩
  | step_block hAt => rw [hOpt] at hAt; injection hAt with hEq; subst hEq; exact ⟨_, .step_block hOrig, concStateRel_setTask_sameShared hRel tid (hRefl _)⟩
  | step_call_ok hAt h1 h2 h3 h4 h5 =>
    rw [hOpt] at hAt; injection hAt with hEq; subst hEq; rw [hTD, hSh] at h3
    exact ⟨_, .step_call_ok hOrig h1 h2 h3 h4 h5, concStateRel_setTask hRel tid (hRefl _)⟩
  | step_copy hAt h1 h2 h3 h4 =>
    rw [hOpt] at hAt; injection hAt with hEq; subst hEq; rw [hTD, hSh] at h4
    exact ⟨_, .step_copy hOrig h1 h2 h3 h4, concStateRel_setTask hRel tid (hRefl _)⟩
  | step_let hAt h1 =>
    rw [hOpt] at hAt; injection hAt with hEq; subst hEq; rw [hTD, hSh] at h1
    exact ⟨_, .step_let hOrig h1, concStateRel_setTask hRel tid (hRefl _)⟩
  | step_loop_serial hAt h1 h2 h3 h4 =>
    rw [hOpt] at hAt; injection hAt with hEq; subst hEq; rw [hTD, hSh] at h1; rw [hTD] at h2 h3
    exact ⟨_, .step_loop_serial hOrig h1 h2 h3 h4, concStateRel_setTask hRel tid (hRefl _)⟩
  | @step_loop_parallel _ _ env k sym _ _ _ body _ _ _ iters _ _ sh₃ hAt h1 h2 h3 h4 h5 h6 =>
    rw [hOpt] at hAt; injection hAt with hEq; subst hEq; rw [hTD, hSh] at h1; rw [hTD] at h2 h3
    refine ⟨_, .step_loop_parallel hOrig h1 h2 h3 h4 h5 h6, ?_⟩
    unfold spawnParallelLoop; simp only [ConcState.spawnTasks, hRel.len_eq, List.length_map]
    let w := iters.map fun i => TaskStatus.running (initWorkerTask env body (some sym)).1
      ((initWorkerTask env body (some sym)).2.set sym (.int i)) []
    have hApp : ConcStateRel R { tasks := csOpt.tasks ++ w, shared := sh₃ }
        { tasks := csOrig.tasks ++ w, shared := sh₃ } := by
      refine ⟨rfl, by simp [hRel.len_eq], ?_⟩
      intro i a b ha hb
      by_cases hi : i < csOpt.tasks.length
      · rw [List.getElem?_append_left hi] at ha
        rw [List.getElem?_append_left (by rw [← hRel.len_eq]; exact hi)] at hb
        exact hRel.tasks_rel i a b ha hb
      · rw [List.getElem?_append_right (by omega)] at ha
        rw [List.getElem?_append_right (by rw [← hRel.len_eq]; omega)] at hb
        rw [hRel.len_eq] at ha; rw [ha] at hb; injection hb with hEq'; subst hEq'; exact hRefl _
    exact concStateRel_setTask_sameShared hApp tid (hRefl _)
  | step_allocate_ok hAt h1 h2 h3 h4 h5 =>
    rw [hOpt] at hAt; injection hAt with hEq; subst hEq; rw [hTD, hSh] at h1; rw [hTD] at h2
    exact ⟨_, .step_allocate_ok hOrig h1 h2 h3 h4 h5, concStateRel_setTask hRel tid (hRefl _)⟩
  | step_makeBuffer_ok hAt h1 h2 h3 h4 h5 =>
    rw [hOpt] at hAt; injection hAt with hEq; subst hEq; rw [hTD, hSh] at h1; rw [hTD] at h2 h3
    exact ⟨_, .step_makeBuffer_ok hOrig h1 h2 h3 h4 h5, concStateRel_setTask hRel tid (hRefl _)⟩
  | step_cloneBuffer hAt h1 => rw [hOpt] at hAt; injection hAt with hEq; subst hEq; exact ⟨_, .step_cloneBuffer hOrig h1, concStateRel_setTask_sameShared hRel tid (hRefl _)⟩
  | step_cropBuffer hAt h1 h2 =>
    rw [hOpt] at hAt; injection hAt with hEq; subst hEq; rw [hTD, hSh] at h2
    exact ⟨_, .step_cropBuffer hOrig h1 h2, concStateRel_setTask hRel tid (hRefl _)⟩
  | step_cropDim hAt h1 h2 =>
    rw [hOpt] at hAt; injection hAt with hEq; subst hEq; rw [hTD, hSh] at h2
    exact ⟨_, .step_cropDim hOrig h1 h2, concStateRel_setTask hRel tid (hRefl _)⟩
  | step_sliceBuffer hAt h1 h2 =>
    rw [hOpt] at hAt; injection hAt with hEq; subst hEq; rw [hTD, hSh] at h2
    exact ⟨_, .step_sliceBuffer hOrig h1 h2, concStateRel_setTask hRel tid (hRefl _)⟩
  | step_sliceDim hAt h1 h2 =>
    rw [hOpt] at hAt; injection hAt with hEq; subst hEq; rw [hTD, hSh] at h2
    exact ⟨_, .step_sliceDim hOrig h1 h2, concStateRel_setTask hRel tid (hRefl _)⟩
  | step_transpose hAt h1 => rw [hOpt] at hAt; injection hAt with hEq; subst hEq; exact ⟨_, .step_transpose hOrig h1, concStateRel_setTask_sameShared hRel tid (hRefl _)⟩
  | step_check_pass hAt h1 h2 =>
    rw [hOpt] at hAt; injection hAt with hEq; subst hEq; rw [hTD, hSh] at h1
    exact ⟨_, .step_check_pass hOrig h1 h2, concStateRel_setTask hRel tid (hRefl _)⟩

/-- Simulation for `OneFuseTaskRel.in_same`: identical `s` and `env`, differing only in continuation. -/
private theorem oneFuseStep_in_same {tid : TaskId} {isPar : Bool}
    {csOpt csOpt' csOrig : ConcState} {s : Stmt} {env : Env} {kOpt kOrig : List KontFrame}
    (hRel : ConcStateRel (OneFuseTaskRel opEnv) csOpt csOrig)
    (hOpt : csOpt.tasks[tid.id]? = some (.running s env kOpt))
    (hOrig : csOrig.tasks[tid.id]? = some (.running s env kOrig))
    (hNC : stmtHasNoClosures s = true) (hK : OneFuseKontRel opEnv kOpt kOrig)
    (hStep : NoFailStep opEnv tid isPar csOpt csOpt') :
    ∃ stps csOrig', NoFailTrace opEnv stps csOrig csOrig' ∧ ConcStateRel (OneFuseTaskRel opEnv) csOpt' csOrig' := by
  have hSh := hRel.shared_eq
  have hTD := concStateRel_isTaskDone (oneFuseTaskRel_donePres opEnv) hRel
  cases hStep with
  | step_nop hAt =>
    rw [hOpt] at hAt; cases hAt
    exact ⟨[(tid, false)], _, .single (.step_nop hOrig), concStateRel_setTask_sameShared hRel tid (.returnOk hK)⟩
  | step_block hAt =>
    rw [hOpt] at hAt; cases hAt
    exact ⟨[(tid, false)], _, .single (.step_block hOrig),
      concStateRel_setTask_sameShared hRel tid (.returnOk (.seq_same hNC hK))⟩
  | step_call_ok hAt h1 h2 h3 h4 h5 =>
    rw [hOpt] at hAt; cases hAt; rw [hTD, hSh] at h3
    exact ⟨[(tid, false)], _, .single (.step_call_ok hOrig h1 h2 h3 h4 h5),
      concStateRel_setTask hRel tid (.returnOk hK)⟩
  | step_copy hAt h1 h2 h3 h4 =>
    rw [hOpt] at hAt; cases hAt; rw [hTD, hSh] at h4
    exact ⟨[(tid, false)], _, .single (.step_copy hOrig h1 h2 h3 h4),
      concStateRel_setTask hRel tid (.returnOk hK)⟩
  | step_let hAt h1 =>
    rw [hOpt] at hAt; cases hAt; rw [hTD, hSh] at h1
    simp only [stmtHasNoClosures, Bool.and_eq_true, Bool.not_eq_true'] at hNC
    exact ⟨[(tid, false)], _, .single (.step_let hOrig h1),
      concStateRel_setTask hRel tid (.in_same hNC.2 (.restoreEnv hK))⟩
  | step_loop_serial hAt h1 h2 h3 h4 =>
    rw [hOpt] at hAt; cases hAt; rw [hTD, hSh] at h1; rw [hTD] at h2 h3; simp only [stmtHasNoClosures] at hNC
    exact ⟨[(tid, false)], _, .single (.step_loop_serial hOrig h1 h2 h3 h4),
      concStateRel_setTask hRel tid (.returnOk (.loopNext_same hNC hK))⟩
  | step_loop_parallel hAt h1 h2 h3 h4 h5 h6 =>
    rw [hOpt] at hAt; cases hAt; rw [hTD, hSh] at h1; rw [hTD] at h2 h3; simp only [stmtHasNoClosures] at hNC
    exact ⟨[(tid, true)], _, .single (.step_loop_parallel hOrig h1 h2 h3 h4 h5 h6),
      concStateRel_spawnParallelLoop hRel hNC hNC (fun _ => .returnOk (.joinLoop hK)) (fun _ => .same _)⟩
  | step_allocate_ok hAt h1 h2 h3 h4 h5 =>
    rw [hOpt] at hAt; cases hAt; rw [hTD, hSh] at h1; rw [hTD] at h2; simp only [stmtHasNoClosures] at hNC
    exact ⟨[(tid, false)], _, .single (.step_allocate_ok hOrig h1 h2 h3 h4 h5),
      concStateRel_setTask hRel tid (.in_same hNC (.freeOnExit hK))⟩
  | step_makeBuffer_ok hAt h1 h2 h3 h4 h5 =>
    rw [hOpt] at hAt; cases hAt; rw [hTD, hSh] at h1; rw [hTD] at h2 h3; simp only [stmtHasNoClosures] at hNC
    exact ⟨[(tid, false)], _, .single (.step_makeBuffer_ok hOrig h1 h2 h3 h4 h5),
      concStateRel_setTask hRel tid (.in_same hNC (.restoreEnv hK))⟩
  | step_cloneBuffer hAt h1 =>
    rw [hOpt] at hAt; cases hAt; simp only [stmtHasNoClosures] at hNC
    exact ⟨[(tid, false)], _, .single (.step_cloneBuffer hOrig h1),
      concStateRel_setTask_sameShared hRel tid (.in_same hNC (.restoreEnv hK))⟩
  | step_cropBuffer hAt h1 h2 =>
    rw [hOpt] at hAt; cases hAt; rw [hTD, hSh] at h2; simp only [stmtHasNoClosures] at hNC
    exact ⟨[(tid, false)], _, .single (.step_cropBuffer hOrig h1 h2),
      concStateRel_setTask hRel tid (.in_same hNC (.restoreEnv hK))⟩
  | step_cropDim hAt h1 h2 =>
    rw [hOpt] at hAt; cases hAt; rw [hTD, hSh] at h2; simp only [stmtHasNoClosures] at hNC
    exact ⟨[(tid, false)], _, .single (.step_cropDim hOrig h1 h2),
      concStateRel_setTask hRel tid (.in_same hNC (.restoreEnv hK))⟩
  | step_sliceBuffer hAt h1 h2 =>
    rw [hOpt] at hAt; cases hAt; rw [hTD, hSh] at h2; simp only [stmtHasNoClosures] at hNC
    exact ⟨[(tid, false)], _, .single (.step_sliceBuffer hOrig h1 h2),
      concStateRel_setTask hRel tid (.in_same hNC (.restoreEnv hK))⟩
  | step_sliceDim hAt h1 h2 =>
    rw [hOpt] at hAt; cases hAt; rw [hTD, hSh] at h2; simp only [stmtHasNoClosures] at hNC
    exact ⟨[(tid, false)], _, .single (.step_sliceDim hOrig h1 h2),
      concStateRel_setTask hRel tid (.in_same hNC (.restoreEnv hK))⟩
  | step_transpose hAt h1 =>
    rw [hOpt] at hAt; cases hAt; simp only [stmtHasNoClosures] at hNC
    exact ⟨[(tid, false)], _, .single (.step_transpose hOrig h1),
      concStateRel_setTask_sameShared hRel tid (.in_same hNC (.restoreEnv hK))⟩
  | step_check_pass hAt h1 h2 =>
    rw [hOpt] at hAt; cases hAt; rw [hTD, hSh] at h1
    exact ⟨[(tid, false)], _, .single (.step_check_pass hOrig h1 h2),
      concStateRel_setTask hRel tid (.returnOk hK)⟩
  | _ => simp [hOpt] at *

/-- Simulation for `OneFuseTaskRel.ctx`: single `OneFuseStep` inside a statement constructor. -/
private theorem oneFuseStep_ctx {tid : TaskId} {isPar : Bool}
    {csOpt csOpt' csOrig : ConcState} {sOrig sOpt : Stmt} {env : Env} {kOpt kOrig : List KontFrame}
    (hRel : ConcStateRel (OneFuseTaskRel opEnv) csOpt csOrig)
    (hOpt : csOpt.tasks[tid.id]? = some (.running sOpt env kOpt))
    (hOrig : csOrig.tasks[tid.id]? = some (.running sOrig env kOrig))
    (hF : OneFuseStep sOrig sOpt) (hNC : stmtHasNoClosures sOrig = true)
    (hK : OneFuseKontRel opEnv kOpt kOrig)
    (hStep : NoFailStep opEnv tid isPar csOpt csOpt') :
    ∃ stps csOrig', NoFailTrace opEnv stps csOrig csOrig' ∧ ConcStateRel (OneFuseTaskRel opEnv) csOpt' csOrig' := by
  have hSh := hRel.shared_eq
  have hTD := concStateRel_isTaskDone (oneFuseTaskRel_donePres opEnv) hRel
  cases hF with
  | block hl =>
    cases hStep with
    | step_block hAt =>
      rw [hOpt] at hAt; cases hAt
      exact ⟨[(tid, false)], _, .single (.step_block hOrig),
        concStateRel_setTask_sameShared hRel tid (.returnOk (.seq_list hl hNC hK))⟩
    | _ => simp [hOpt] at *
  | letStmt hb =>
    cases hStep with
    | step_let hAt h1 =>
      rw [hOpt] at hAt; cases hAt
      rw [hTD, hSh] at h1; simp only [stmtHasNoClosures, Bool.not_false, Bool.true_and] at hNC
      exact ⟨[(tid, false)], _, .single (.step_let hOrig h1),
        concStateRel_setTask hRel tid (.ctx hb hNC (.restoreEnv hK))⟩
    | _ => simp [hOpt] at *
  | loop hb =>
    cases hStep with
    | step_loop_serial hAt h1 h2 h3 h4 =>
      rw [hOpt] at hAt; cases hAt; rw [hTD, hSh] at h1; rw [hTD] at h2 h3
      exact ⟨[(tid, false)], _, .single (.step_loop_serial hOrig h1 h2 h3 h4),
        concStateRel_setTask hRel tid (.returnOk (.loopNext_step hb hNC hK))⟩
    | step_loop_parallel hAt h1 h2 h3 h4 h5 h6 =>
      rw [hOpt] at hAt; cases hAt; rw [hTD, hSh] at h1; rw [hTD] at h2 h3
      exact ⟨[(tid, true)], _, .single (.step_loop_parallel hOrig h1 h2 h3 h4 h5 h6),
        concStateRel_spawnParallelLoop hRel (oneFuseStep_hasNoClosures hb hNC) hNC
          (fun _ => .returnOk (.joinLoop hK)) (fun _ => .ctx hb hNC (.same []))⟩
    | _ => simp [hOpt] at *
  | allocate hb =>
    cases hStep with
    | step_allocate_ok hAt h1 h2 h3 h4 h5 =>
      rw [hOpt] at hAt; cases hAt; rw [hTD, hSh] at h1; rw [hTD] at h2
      exact ⟨[(tid, false)], _, .single (.step_allocate_ok hOrig h1 h2 h3 h4 h5),
        concStateRel_setTask hRel tid (.ctx hb hNC (.freeOnExit hK))⟩
    | _ => simp [hOpt] at *
  | makeBuffer hb =>
    cases hStep with
    | step_makeBuffer_ok hAt h1 h2 h3 h4 h5 =>
      rw [hOpt] at hAt; cases hAt; rw [hTD, hSh] at h1; rw [hTD] at h2 h3
      exact ⟨[(tid, false)], _, .single (.step_makeBuffer_ok hOrig h1 h2 h3 h4 h5),
        concStateRel_setTask hRel tid (.ctx hb hNC (.restoreEnv hK))⟩
    | _ => simp [hOpt] at *
  | cloneBuffer hb =>
    cases hStep with
    | step_cloneBuffer hAt h1 =>
      rw [hOpt] at hAt; cases hAt
      exact ⟨[(tid, false)], _, .single (.step_cloneBuffer hOrig h1),
        concStateRel_setTask_sameShared hRel tid (.ctx hb hNC (.restoreEnv hK))⟩
    | _ => simp [hOpt] at *
  | cropBuffer hb =>
    cases hStep with
    | step_cropBuffer hAt h1 h2 =>
      rw [hOpt] at hAt; cases hAt; rw [hTD, hSh] at h2
      exact ⟨[(tid, false)], _, .single (.step_cropBuffer hOrig h1 h2),
        concStateRel_setTask hRel tid (.ctx hb hNC (.restoreEnv hK))⟩
    | _ => simp [hOpt] at *
  | cropDim hb =>
    cases hStep with
    | step_cropDim hAt h1 h2 =>
      rw [hOpt] at hAt; cases hAt; rw [hTD, hSh] at h2
      exact ⟨[(tid, false)], _, .single (.step_cropDim hOrig h1 h2),
        concStateRel_setTask hRel tid (.ctx hb hNC (.restoreEnv hK))⟩
    | _ => simp [hOpt] at *
  | sliceBuffer hb =>
    cases hStep with
    | step_sliceBuffer hAt h1 h2 =>
      rw [hOpt] at hAt; cases hAt; rw [hTD, hSh] at h2
      exact ⟨[(tid, false)], _, .single (.step_sliceBuffer hOrig h1 h2),
        concStateRel_setTask hRel tid (.ctx hb hNC (.restoreEnv hK))⟩
    | _ => simp [hOpt] at *
  | sliceDim hb =>
    cases hStep with
    | step_sliceDim hAt h1 h2 =>
      rw [hOpt] at hAt; cases hAt; rw [hTD, hSh] at h2
      exact ⟨[(tid, false)], _, .single (.step_sliceDim hOrig h1 h2),
        concStateRel_setTask hRel tid (.ctx hb hNC (.restoreEnv hK))⟩
    | _ => simp [hOpt] at *
  | transpose hb =>
    cases hStep with
    | step_transpose hAt h1 =>
      rw [hOpt] at hAt; cases hAt
      exact ⟨[(tid, false)], _, .single (.step_transpose hOrig h1),
        concStateRel_setTask_sameShared hRel tid (.ctx hb hNC (.restoreEnv hK))⟩
    | _ => simp [hOpt] at *
  | async_task _ | async_body _ => cases hStep <;> simp [hOpt] at *

/-- Updating only task `tid` on the `opt` side (0 steps on `orig`). -/
private theorem concStateRel_setTask_opt_only {R : TaskStatus → TaskStatus → Prop}
    {csOpt csOrig : ConcState} {tid : TaskId} {tsOpt' tsOrig : TaskStatus}
    (hRel : ConcStateRel R csOpt csOrig)
    (hOrig : csOrig.tasks[tid.id]? = some tsOrig) (hT : R tsOpt' tsOrig) :
    ConcStateRel R (csOpt.setTask tid tsOpt') csOrig := by
  have hLen := hRel.len_eq
  refine ⟨hRel.shared_eq, by simp [ConcState.setTask, hLen], ?_⟩
  intro i a b ha hb
  simp only [ConcState.setTask, List.getElem?_set] at ha
  by_cases hEq : tid.id = i
  · subst hEq
    have hlt : tid.id < csOpt.tasks.length := by have := (List.getElem?_eq_some_iff.mp hOrig).1; omega
    simp only [hlt, ↓reduceIte, Option.some.injEq] at ha; subst ha
    rw [hOrig] at hb; injection hb with hb; subst hb; exact hT
  · simp only [hEq, ↓reduceIte] at ha; exact hRel.tasks_rel i a b ha hb

/-- Simulation for `OneFuseTaskRel.returnOk`. -/
private theorem oneFuseStep_returnOk {tid : TaskId} {isPar : Bool}
    {csOpt csOpt' csOrig : ConcState} {kOpt kOrig : List KontFrame}
    (hRel : ConcStateRel (OneFuseTaskRel opEnv) csOpt csOrig)
    (hOpt : csOpt.tasks[tid.id]? = some (.returnOk kOpt))
    (hOrig : csOrig.tasks[tid.id]? = some (.returnOk kOrig))
    (hK : OneFuseKontRel opEnv kOpt kOrig)
    (hStep : NoFailStep opEnv tid isPar csOpt csOpt') :
    ∃ stps csOrig', NoFailTrace opEnv stps csOrig csOrig' ∧ ConcStateRel (OneFuseTaskRel opEnv) csOpt' csOrig' := by
  cases hK with
  | same k =>
    obtain ⟨csOrig', hs', hRel'⟩ := noFailStep_same_task (oneFuseTaskRel_donePres opEnv) OneFuseTaskRel.same hRel hOpt hOrig hStep
    exact ⟨[(tid, isPar)], csOrig', .single hs', hRel'⟩
  | skip_empty_seq_opt hK' =>
    cases hStep with
    | ret_seq_nil hAt =>
      rw [hOpt] at hAt; cases hAt
      exact ⟨[], csOrig, .nil csOrig, concStateRel_setTask_opt_only hRel hOrig (.returnOk hK')⟩
    | _ => simp [hOpt] at *
  | @fused_b2 v sym₁ sym₂ b₂ env buf rest kOptRest kOrigRest hView hCS hNC2 hNCRest hK' =>
    cases hStep with
    | ret_seq_cons hAt =>
      rw [hOpt] at hAt; cases hAt
      let c1 := csOrig.setTask tid (.returnOk (.seq (v.wrap sym₂ b₂ :: rest) env :: kOrigRest))
      have hs1 : NoFailStep opEnv tid false csOrig c1 := .ret_restoreEnv hOrig
      have ha1 : c1.tasks[tid.id]? = some (.returnOk (.seq (v.wrap sym₂ b₂ :: rest) env :: kOrigRest)) := concSetTask_getElem?_self hOrig
      let c2 := c1.setTask tid (.running (v.wrap sym₂ b₂) env (.seq rest env :: kOrigRest))
      have hs2 : NoFailStep opEnv tid false c1 c2 := .ret_seq_cons ha1
      have ha2 : c2.tasks[tid.id]? = some (.running (v.wrap sym₂ b₂) env (.seq rest env :: kOrigRest)) := concSetTask_getElem?_self ha1
      let c3 := c2.setTask tid (.running b₂ (env.set sym₂ (.buf buf)) (.restoreEnv env :: .seq rest env :: kOrigRest))
      have hs3 : NoFailStep opEnv tid false c2 c3 := hView c2 tid sym₂ b₂ (.seq rest env :: kOrigRest) ha2
      have hTr : NoFailTrace opEnv [(tid, false), (tid, false), (tid, false)] csOrig c3 :=
        .cons hs1 (.cons hs2 (.single hs3))
      have hc3Eq : c3 = csOrig.setTask tid (.running b₂ (env.set sym₂ (.buf buf)) (.restoreEnv env :: .seq rest env :: kOrigRest)) := by
        simp [c3, c2, c1, concSetTask_setTask]
      have hKBase : OneFuseKontRel opEnv (.seq [] (env.set sym₁ (.buf buf)) :: .restoreEnv env :: .seq rest env :: kOptRest)
          (.restoreEnv env :: .seq rest env :: kOrigRest) := .skip_empty_seq_opt (.restoreEnv (.seq_same hNCRest hK'))
      unfold substVarStmt
      by_cases hEqSym : sym₂ = sym₁
      · subst hEqSym; simp only [beq_self_eq_true, ↓reduceIte]
        exact ⟨_, c3, hTr, by rw [hc3Eq]; exact concStateRel_setTask_sameShared hRel tid (.in_same hNC2 hKBase)⟩
      · simp only [beq_false_of_ne hEqSym, Bool.false_eq_true, ↓reduceIte]
        have hNo : stmtHasVar sym₁ b₂ = false := (canFuseSym_spec hCS).resolve_left hEqSym
        have hNotFV : sym₁ ∉ stmtFreeVars b₂ := not_mem_stmtFreeVars_of_mentionsAnyVar_false.1 b₂ hNo
        have hER : EnvRenRel (stmtFreeVars b₂) (VarRen.set id sym₂ sym₁) (env.set sym₁ (.buf buf)) (env.set sym₂ (.buf buf)) := by
          intro x hx
          by_cases hxo : x = sym₂
          · subst hxo; simp [VarRen.set, Env.set]
          · have hxn : x ≠ sym₁ := fun heq => hNotFV (heq ▸ hx)
            rw [VarRen.set_ne id sym₁ hxo]; simp [Env.set, hxo, hxn]
        exact ⟨_, c3, hTr, by
          rw [hc3Eq]
          exact concStateRel_setTask_sameShared hRel tid (.in_subst (renTargets_id_set sym₂ sym₁) hNo hNC2 hER (.base hKBase))⟩
    | _ => simp [hOpt] at *
  | seq_list hl hNC hK' =>
    cases hl with
    | fuse_head hF =>
      cases hStep with
      | ret_seq_cons hAt =>
        rw [hOpt] at hAt; cases hAt
        obtain ⟨v, sym₁, sym₂, b₁, b₂, hP, hCS, rfl, rfl, rfl⟩ := fusePair_unpack hF
        simp only [stmtListHasNoClosures, Bool.and_eq_true] at hNC
        have hNC1 : stmtHasNoClosures b₁ = true := by cases v <;> exact hNC.1
        have hNC2 : stmtHasNoClosures b₂ = true := by cases v <;> exact hNC.2.1
        exact ⟨[(tid, false)], _, .single (.ret_seq_cons hOrig),
          concStateRel_setTask_sameShared hRel tid (.enter_redex hP hCS hNC1 hNC2 hNC.2.2 hK')⟩
      | _ => simp [hOpt] at *
    | step_head hs =>
      cases hStep with
      | ret_seq_cons hAt =>
        rw [hOpt] at hAt; cases hAt
        simp only [stmtListHasNoClosures, Bool.and_eq_true] at hNC
        exact ⟨[(tid, false)], _, .single (.ret_seq_cons hOrig),
          concStateRel_setTask_sameShared hRel tid (.ctx hs hNC.1 (.seq_same hNC.2 hK'))⟩
      | _ => simp [hOpt] at *
    | step_tail htl =>
      cases hStep with
      | ret_seq_cons hAt =>
        rw [hOpt] at hAt; cases hAt
        simp only [stmtListHasNoClosures, Bool.and_eq_true] at hNC
        exact ⟨[(tid, false)], _, .single (.ret_seq_cons hOrig),
          concStateRel_setTask_sameShared hRel tid (.in_same hNC.1 (.seq_list htl hNC.2 hK'))⟩
      | _ => simp [hOpt] at *
  | seq_same hNC hK' =>
    cases hStep with
    | ret_seq_nil hAt =>
      rw [hOpt] at hAt; cases hAt
      exact ⟨[(tid, false)], _, .single (.ret_seq_nil hOrig), concStateRel_setTask_sameShared hRel tid (.returnOk hK')⟩
    | ret_seq_cons hAt =>
      rw [hOpt] at hAt; cases hAt
      simp only [stmtListHasNoClosures, Bool.and_eq_true] at hNC
      exact ⟨[(tid, false)], _, .single (.ret_seq_cons hOrig),
        concStateRel_setTask_sameShared hRel tid (.in_same hNC.1 (.seq_same hNC.2 hK'))⟩
    | _ => simp [hOpt] at *
  | restoreEnv hK' =>
    cases hStep with
    | ret_restoreEnv hAt =>
      rw [hOpt] at hAt; cases hAt
      exact ⟨[(tid, false)], _, .single (.ret_restoreEnv hOrig), concStateRel_setTask_sameShared hRel tid (.returnOk hK')⟩
    | _ => simp [hOpt] at *
  | freeOnExit hK' =>
    cases hStep with
    | ret_freeOnExit hAt =>
      rw [hOpt] at hAt; cases hAt
      exact ⟨[(tid, false)], _, .single (.ret_freeOnExit hOrig),
        concStateRel_freeOnShared (concStateRel_setTask_sameShared hRel tid (.returnOk hK')) _⟩
    | _ => simp [hOpt] at *
  | loopNext_step hb hNC hK' =>
    cases hStep with
    | ret_loopNext_nil hAt =>
      rw [hOpt] at hAt; cases hAt
      exact ⟨[(tid, false)], _, .single (.ret_loopNext_nil hOrig), concStateRel_setTask_sameShared hRel tid (.returnOk hK')⟩
    | ret_loopNext_cons hAt =>
      rw [hOpt] at hAt; cases hAt
      exact ⟨[(tid, false)], _, .single (.ret_loopNext_cons hOrig),
        concStateRel_setTask_sameShared hRel tid (.ctx hb hNC (.loopNext_step hb hNC hK'))⟩
    | _ => simp [hOpt] at *
  | loopNext_same hNC hK' =>
    cases hStep with
    | ret_loopNext_nil hAt =>
      rw [hOpt] at hAt; cases hAt
      exact ⟨[(tid, false)], _, .single (.ret_loopNext_nil hOrig), concStateRel_setTask_sameShared hRel tid (.returnOk hK')⟩
    | ret_loopNext_cons hAt =>
      rw [hOpt] at hAt; cases hAt
      exact ⟨[(tid, false)], _, .single (.ret_loopNext_cons hOrig),
        concStateRel_setTask_sameShared hRel tid (.in_same hNC (.loopNext_same hNC hK'))⟩
    | _ => simp [hOpt] at *
  | joinLoop hK' =>
    cases hStep with
    | ret_joinLoop hAt h1 h2 =>
      rw [hOpt] at hAt; cases hAt
      rw [concStateRel_allDone (oneFuseTaskRel_donePres opEnv) hRel] at h1
      rw [concStateRel_firstFailureCode (oneFuseTaskRel_donePres opEnv) hRel] at h2
      exact ⟨[(tid, false)], _, .single (.ret_joinLoop hOrig h1 h2), concStateRel_setTask_sameShared hRel tid (.returnOk hK')⟩
    | _ => simp [hOpt] at *

/-- Helper for `in_subst` view statements binding a single buffer variable `sym`. -/
private theorem subst_bind_env {newV sym : Var} {ren : VarRen} {body : Stmt} {envOpt envOrig : Env}
    (hT : RenTargets newV ren) (hNe : sym ≠ newV)
    (hER : EnvRenRel ((stmtFreeVars body).filter (· != sym)) ren envOpt envOrig) (val : RuntimeVal) :
    EnvRenRel (stmtFreeVars body) (ren.set sym sym) (envOpt.set sym val) (envOrig.set sym val) :=
  envRenRel_set_fresh (fun _ _ hne => renTargets_fresh hT hNe hne) hER

/-- Simulation for `OneFuseTaskRel.returnOk_subst`. -/
private theorem oneFuseStep_returnOk_subst {tid : TaskId} {isPar : Bool}
    {csOpt csOpt' csOrig : ConcState} {newV : Var} {kOpt kOrig : List KontFrame}
    (hRel : ConcStateRel (OneFuseTaskRel opEnv) csOpt csOrig)
    (hOpt : csOpt.tasks[tid.id]? = some (.returnOk kOpt))
    (hOrig : csOrig.tasks[tid.id]? = some (.returnOk kOrig))
    (hK : SubstKontRel newV (OneFuseKontRel opEnv) kOpt kOrig)
    (hStep : NoFailStep opEnv tid isPar csOpt csOpt') :
    ∃ stps csOrig', NoFailTrace opEnv stps csOrig csOrig' ∧ ConcStateRel (OneFuseTaskRel opEnv) csOpt' csOrig' := by
  cases hK with
  | base hB => exact oneFuseStep_returnOk hRel hOpt hOrig hB hStep
  | @seq _ ss _ _ _ _ hNC hT hNo hER hK' =>
    cases hStep with
    | ret_seq_nil hAt =>
      rw [hOpt] at hAt
      simp only [Option.some.injEq, TaskStatus.returnOk.injEq, List.cons.injEq, KontFrame.seq.injEq] at hAt
      rcases hAt with ⟨⟨hL, rfl⟩, rfl⟩
      cases ss with
      | nil => exact ⟨[(tid, false)], _, .single (.ret_seq_nil hOrig), concStateRel_setTask_sameShared hRel tid (.returnOk_subst hK')⟩
      | cons _ _ => simp [substVarStmtListAux] at hL
    | ret_seq_cons hAt =>
      rw [hOpt] at hAt
      simp only [Option.some.injEq, TaskStatus.returnOk.injEq, List.cons.injEq, KontFrame.seq.injEq] at hAt
      rcases hAt with ⟨⟨hL, rfl⟩, rfl⟩
      cases ss with
      | nil => simp [substVarStmtListAux] at hL
      | cons s1 rest =>
        simp only [substVarStmtListAux, List.cons.injEq] at hL; rcases hL with ⟨rfl, rfl⟩
        simp only [stmtListHasNoClosures, Bool.and_eq_true] at hNC
        simp only [stmtListHasVar, Bool.or_eq_false_iff] at hNo
        simp only [stmtListFreeVars] at hER
        exact ⟨[(tid, false)], _, .single (.ret_seq_cons hOrig),
          concStateRel_setTask_sameShared hRel tid (.in_subst hT hNo.1 hNC.1 (envRenRel_append_left hER)
            (.seq hNC.2 hT hNo.2 (envRenRel_append_right hER) hK'))⟩
    | _ => simp [hOpt] at *
  | restoreEnv hK' =>
    cases hStep with
    | ret_restoreEnv hAt =>
      rw [hOpt] at hAt; cases hAt
      exact ⟨[(tid, false)], _, .single (.ret_restoreEnv hOrig), concStateRel_setTask_sameShared hRel tid (.returnOk_subst hK')⟩
    | _ => simp [hOpt] at *
  | freeOnExit hK' =>
    cases hStep with
    | ret_freeOnExit hAt =>
      rw [hOpt] at hAt; cases hAt
      exact ⟨[(tid, false)], _, .single (.ret_freeOnExit hOrig),
        concStateRel_freeOnShared (concStateRel_setTask_sameShared hRel tid (.returnOk_subst hK')) _⟩
    | _ => simp [hOpt] at *
  | loopNext hNC hT hNe hNo hER hK' =>
    cases hStep with
    | ret_loopNext_nil hAt =>
      rw [hOpt] at hAt; cases hAt
      exact ⟨[(tid, false)], _, .single (.ret_loopNext_nil hOrig), concStateRel_setTask_sameShared hRel tid (.returnOk_subst hK')⟩
    | ret_loopNext_cons hAt =>
      rw [hOpt] at hAt; cases hAt
      exact ⟨[(tid, false)], _, .single (.ret_loopNext_cons hOrig),
        concStateRel_setTask_sameShared hRel tid (.in_subst (renTargets_set_self hT _) hNo hNC
          (subst_bind_env hT hNe hER (.int _)) (.loopNext hNC hT hNe hNo hER hK'))⟩
    | _ => simp [hOpt] at *
  | joinLoop hK' =>
    cases hStep with
    | ret_joinLoop hAt h1 h2 =>
      rw [hOpt] at hAt; cases hAt
      rw [concStateRel_allDone (oneFuseTaskRel_donePres opEnv) hRel] at h1
      rw [concStateRel_firstFailureCode (oneFuseTaskRel_donePres opEnv) hRel] at h2
      exact ⟨[(tid, false)], _, .single (.ret_joinLoop hOrig h1 h2), concStateRel_setTask_sameShared hRel tid (.returnOk_subst hK')⟩
    | _ => simp [hOpt] at *

/-- Buffer-view cases of `oneFuseStep_in_subst`. -/
private theorem oneFuseStep_in_subst_view {tid : TaskId} {isPar : Bool}
    {csOpt csOpt' csOrig : ConcState} {newV : Var} {ren : VarRen} {s : Stmt}
    {envOpt envOrig : Env} {kOpt kOrig : List KontFrame}
    (hRel : ConcStateRel (OneFuseTaskRel opEnv) csOpt csOrig)
    (hOpt : csOpt.tasks[tid.id]? = some (.running (substVarStmtAux ren s) envOpt kOpt))
    (hOrig : csOrig.tasks[tid.id]? = some (.running s envOrig kOrig))
    (hT : RenTargets newV ren) (hNo : stmtHasVar newV s = false) (hNC : stmtHasNoClosures s = true)
    (hER : EnvRenRel (stmtFreeVars s) ren envOpt envOrig)
    (hK : SubstKontRel newV (OneFuseKontRel opEnv) kOpt kOrig)
    (hStep : NoFailStep opEnv tid isPar csOpt csOpt')
    (hView : match s with
      | .allocate .. | .makeBuffer .. | .cloneBuffer .. | .cropBuffer ..
      | .cropDim .. | .sliceBuffer .. | .sliceDim .. | .transpose .. => True
      | _ => False) :
    ∃ stps csOrig', NoFailTrace opEnv stps csOrig csOrig' ∧ ConcStateRel (OneFuseTaskRel opEnv) csOpt' csOrig' := by
  have hSh := hRel.shared_eq
  have hTD := concStateRel_isTaskDone (oneFuseTaskRel_donePres opEnv) hRel
  cases s with
  | allocate sym storage es dims body =>
    simp only [substVarStmtAux] at hOpt; simp only [stmtHasNoClosures] at hNC
    simp only [stmtHasVar, Bool.or_eq_false_iff, beq_eq_false_iff_ne] at hNo; simp only [stmtFreeVars] at hER
    cases hStep with
    | step_allocate_ok hAt h1 h2 h3 h4 h5 =>
      rw [hOpt] at hAt; cases hAt; rw [hTD, hSh] at h1; rw [hTD] at h2
      have h1' := (evalIntExpr_renTargets_okEq hT hNo.1.1.2 (envRenRel_append_left (envRenRel_append_left hER))).ok_iff _ |>.mp h1
      have h2' := (evalDimExprs_renTargets_okEq hT hNo.1.2 (envRenRel_append_right (envRenRel_append_left hER))).ok_iff _ |>.mp h2
      exact ⟨[(tid, false)], _, .single (.step_allocate_ok hOrig h1' h2' h3 h4 h5),
        concStateRel_setTask hRel tid (.in_subst (renTargets_set_self hT sym) hNo.2 hNC
          (subst_bind_env hT hNo.1.1.1 (envRenRel_append_right hER) (.buf _)) (.freeOnExit hK))⟩
    | _ => simp [hOpt] at *
  | makeBuffer sym base? es? dims body =>
    simp only [substVarStmtAux] at hOpt; simp only [stmtHasNoClosures] at hNC
    simp only [stmtHasVar, Bool.or_eq_false_iff, beq_eq_false_iff_ne] at hNo; simp only [stmtFreeVars] at hER
    cases hStep with
    | step_makeBuffer_ok hAt h1 h2 h3 h4 h5 =>
      rw [hOpt] at hAt; cases hAt; rw [hTD, hSh] at h1; rw [hTD] at h2 h3
      have h1' := (evalOptIntExpr_renTargets_okEq hT hNo.1.1.2 (envRenRel_append_right (envRenRel_append_left (envRenRel_append_left hER)))).ok_iff _ |>.mp h1
      have h3' := (evalDimExprs_renTargets_okEq hT hNo.1.2 (envRenRel_append_right (envRenRel_append_left hER))).ok_iff _ |>.mp h3
      exact ⟨[(tid, false)], _, .single (.step_makeBuffer_ok hOrig h1'
        (by
          cases base? with
          | none => exact h2
          | some be =>
            rcases h2 with ⟨bv, hbv, hEq⟩
            exact ⟨bv, (evalExpr_renTargets_okEq hT hNo.1.1.1.2
              (envRenRel_append_left (envRenRel_append_left (envRenRel_append_left hER)))).ok_iff _ |>.mp hbv, hEq⟩)
        h3' h4 h5),
        concStateRel_setTask hRel tid (.in_subst (renTargets_set_self hT sym) hNo.2 hNC
          (subst_bind_env hT hNo.1.1.1.1 (envRenRel_append_right hER) (.buf _)) (.restoreEnv hK))⟩
    | _ => simp [hOpt] at *
  | cloneBuffer sym src body =>
    simp only [substVarStmtAux] at hOpt; simp only [stmtHasNoClosures] at hNC
    simp only [stmtHasVar, Bool.or_eq_false_iff, beq_eq_false_iff_ne] at hNo; simp only [stmtFreeVars] at hER
    cases hStep with
    | step_cloneBuffer hAt h1 =>
      rw [hOpt] at hAt; cases hAt
      have hEs : envOpt (ren src) = envOrig src := hER src (by simp)
      rw [Env.lookupBuf, hEs] at h1
      exact ⟨[(tid, false)], _, .single (.step_cloneBuffer hOrig h1),
        concStateRel_setTask_sameShared hRel tid (.in_subst (renTargets_set_self hT sym) hNo.2 hNC
          (subst_bind_env hT hNo.1.1 (envRenRel_mono (fun v hv => by simp [hv]) hER) (.buf _)) (.restoreEnv hK))⟩
    | _ => simp [hOpt] at *
  | cropBuffer sym src bounds body =>
    simp only [substVarStmtAux] at hOpt; simp only [stmtHasNoClosures] at hNC
    simp only [stmtHasVar, Bool.or_eq_false_iff, beq_eq_false_iff_ne] at hNo; simp only [stmtFreeVars] at hER
    cases hStep with
    | step_cropBuffer hAt h1 h2 =>
      rw [hOpt] at hAt; cases hAt
      have hEs : envOpt (ren src) = envOrig src := hER src (by simp)
      rw [Env.lookupBuf, hEs] at h1; rw [hTD, hSh] at h2
      have h2' := (evalOptIntervalList_renTargets_okEq hT hNo.1.2
        (envRenRel_mono (fun v hv => by simp [hv]) hER)).ok_iff _ |>.mp h2
      exact ⟨[(tid, false)], _, .single (.step_cropBuffer hOrig h1 h2'),
        concStateRel_setTask hRel tid (.in_subst (renTargets_set_self hT sym) hNo.2 hNC
          (subst_bind_env hT hNo.1.1.1 (envRenRel_mono (fun v hv => by simp [hv]) hER) (.buf _)) (.restoreEnv hK))⟩
    | _ => simp [hOpt] at *
  | cropDim sym src dim bounds body =>
    simp only [substVarStmtAux] at hOpt; simp only [stmtHasNoClosures] at hNC
    simp only [stmtHasVar, Bool.or_eq_false_iff, beq_eq_false_iff_ne] at hNo; simp only [stmtFreeVars] at hER
    cases hStep with
    | step_cropDim hAt h1 h2 =>
      rw [hOpt] at hAt; cases hAt
      have hEs : envOpt (ren src) = envOrig src := hER src (by simp)
      rw [Env.lookupBuf, hEs] at h1; rw [hTD, hSh] at h2
      have h2' := (evalIntervalExprWithDefault_renTargets_okEq hT hNo.1.2
        (envRenRel_mono (fun v hv => by simp [hv]) hER)).ok_iff _ |>.mp h2
      exact ⟨[(tid, false)], _, .single (.step_cropDim hOrig h1 h2'),
        concStateRel_setTask hRel tid (.in_subst (renTargets_set_self hT sym) hNo.2 hNC
          (subst_bind_env hT hNo.1.1.1 (envRenRel_mono (fun v hv => by simp [hv]) hER) (.buf _)) (.restoreEnv hK))⟩
    | _ => simp [hOpt] at *
  | sliceBuffer sym src atCoords body =>
    simp only [substVarStmtAux] at hOpt; simp only [stmtHasNoClosures] at hNC
    simp only [stmtHasVar, Bool.or_eq_false_iff, beq_eq_false_iff_ne] at hNo; simp only [stmtFreeVars] at hER
    cases hStep with
    | step_sliceBuffer hAt h1 h2 =>
      rw [hOpt] at hAt; cases hAt
      have hEs : envOpt (ren src) = envOrig src := hER src (by simp)
      rw [Env.lookupBuf, hEs] at h1; rw [hTD, hSh] at h2
      have h2' := (evalOptIntExprList_renTargets_okEq hT hNo.1.2
        (envRenRel_mono (fun v hv => by simp [hv]) hER)).ok_iff _ |>.mp h2
      exact ⟨[(tid, false)], _, .single (.step_sliceBuffer hOrig h1 h2'),
        concStateRel_setTask hRel tid (.in_subst (renTargets_set_self hT sym) hNo.2 hNC
          (subst_bind_env hT hNo.1.1.1 (envRenRel_mono (fun v hv => by simp [hv]) hER) (.buf _)) (.restoreEnv hK))⟩
    | _ => simp [hOpt] at *
  | sliceDim sym src dim atCoord body =>
    simp only [substVarStmtAux] at hOpt; simp only [stmtHasNoClosures] at hNC
    simp only [stmtHasVar, Bool.or_eq_false_iff, beq_eq_false_iff_ne] at hNo; simp only [stmtFreeVars] at hER
    cases hStep with
    | step_sliceDim hAt h1 h2 =>
      rw [hOpt] at hAt; cases hAt
      have hEs : envOpt (ren src) = envOrig src := hER src (by simp)
      rw [Env.lookupBuf, hEs] at h1; rw [hTD, hSh] at h2
      have h2' := (evalIntExpr_renTargets_okEq hT hNo.1.2
        (envRenRel_mono (fun v hv => by simp [hv]) hER)).ok_iff _ |>.mp h2
      exact ⟨[(tid, false)], _, .single (.step_sliceDim hOrig h1 h2'),
        concStateRel_setTask hRel tid (.in_subst (renTargets_set_self hT sym) hNo.2 hNC
          (subst_bind_env hT hNo.1.1.1 (envRenRel_mono (fun v hv => by simp [hv]) hER) (.buf _)) (.restoreEnv hK))⟩
    | _ => simp [hOpt] at *
  | transpose sym src dims body =>
    simp only [substVarStmtAux] at hOpt; simp only [stmtHasNoClosures] at hNC
    simp only [stmtHasVar, Bool.or_eq_false_iff, beq_eq_false_iff_ne] at hNo; simp only [stmtFreeVars] at hER
    cases hStep with
    | step_transpose hAt h1 =>
      rw [hOpt] at hAt; cases hAt
      have hEs : envOpt (ren src) = envOrig src := hER src (by simp)
      rw [Env.lookupBuf, hEs] at h1
      exact ⟨[(tid, false)], _, .single (.step_transpose hOrig h1),
        concStateRel_setTask_sameShared hRel tid (.in_subst (renTargets_set_self hT sym) hNo.2 hNC
          (subst_bind_env hT hNo.1.1 (envRenRel_mono (fun v hv => by simp [hv]) hER) (.buf _)) (.restoreEnv hK))⟩
    | _ => simp [hOpt] at *
  | _ => cases hView

/-- Simulation for `OneFuseTaskRel.in_subst` (lockstep `substVarStmtAux` execution). -/
private theorem oneFuseStep_in_subst {tid : TaskId} {isPar : Bool}
    {csOpt csOpt' csOrig : ConcState} {newV : Var} {ren : VarRen} {s : Stmt}
    {envOpt envOrig : Env} {kOpt kOrig : List KontFrame}
    (hRel : ConcStateRel (OneFuseTaskRel opEnv) csOpt csOrig)
    (hOpt : csOpt.tasks[tid.id]? = some (.running (substVarStmtAux ren s) envOpt kOpt))
    (hOrig : csOrig.tasks[tid.id]? = some (.running s envOrig kOrig))
    (hT : RenTargets newV ren) (hNo : stmtHasVar newV s = false) (hNC : stmtHasNoClosures s = true)
    (hER : EnvRenRel (stmtFreeVars s) ren envOpt envOrig)
    (hK : SubstKontRel newV (OneFuseKontRel opEnv) kOpt kOrig)
    (hStep : NoFailStep opEnv tid isPar csOpt csOpt') :
    ∃ stps csOrig', NoFailTrace opEnv stps csOrig csOrig' ∧ ConcStateRel (OneFuseTaskRel opEnv) csOpt' csOrig' := by
  have hSh := hRel.shared_eq
  have hTD := concStateRel_isTaskDone (oneFuseTaskRel_donePres opEnv) hRel
  cases s with
  | nop =>
    simp only [substVarStmtAux] at hOpt
    cases hStep with
    | step_nop hAt =>
      rw [hOpt] at hAt; cases hAt
      exact ⟨[(tid, false)], _, .single (.step_nop hOrig), concStateRel_setTask_sameShared hRel tid (.returnOk_subst hK)⟩
    | _ => simp [hOpt] at *
  | block ss =>
    simp only [substVarStmtAux] at hOpt
    cases hStep with
    | step_block hAt =>
      rw [hOpt] at hAt; cases hAt
      exact ⟨[(tid, false)], _, .single (.step_block hOrig),
        concStateRel_setTask_sameShared hRel tid (.returnOk_subst (.seq hNC hT hNo hER hK))⟩
    | _ => simp [hOpt] at *
  | callStmt opId ins outs sc attrs =>
    simp only [substVarStmtAux] at hOpt
    cases hStep with
    | step_call_ok hAt h1 h2 h3 h4 h5 =>
      rw [hOpt] at hAt; cases hAt
      simp only [stmtHasVar, Bool.or_eq_false_iff] at hNo; simp only [stmtFreeVars] at hER
      have h1' := (lookupBuffers_map_ren_okEq (envRenRel_append_left (envRenRel_append_left hER))).ok_iff _ |>.mp h1
      have h2' := (lookupBuffers_map_ren_okEq (envRenRel_append_right (envRenRel_append_left hER))).ok_iff _ |>.mp h2
      rw [hTD, hSh] at h3
      have h3' := (evalIntExprList_renTargets_okEq hT hNo.2 (envRenRel_append_right hER)).ok_iff _ |>.mp h3
      exact ⟨[(tid, false)], _, .single (.step_call_ok hOrig h1' h2' h3' h4 h5),
        concStateRel_setTask hRel tid (.returnOk_subst hK)⟩
    | _ => simp [hOpt] at *
  | copyStmt cid src srcX dst dstX pad? =>
    simp only [substVarStmtAux] at hOpt
    cases hStep with
    | step_copy hAt h1 h2 h3 h4 =>
      rw [hOpt] at hAt; cases hAt
      simp only [stmtHasVar, Bool.or_eq_false_iff] at hNo; simp only [stmtFreeVars] at hER
      have hE1 : envOpt (ren src) = envOrig src := hER src (by simp)
      have hE2 : envOpt (ren dst) = envOrig dst := hER dst (by simp)
      rw [Env.lookupBuf, hE1] at h1; rw [Env.lookupBuf, hE2] at h2
      rw [hTD, hSh] at h4
      have h4' := (execCopyStmt_renTargets_okEq hT hNo.1.2 hNo.2
        (envRenRel_mono (fun v hv => by simp [hv]) hER)).ok_iff _ |>.mp h4
      exact ⟨[(tid, false)], _, .single (.step_copy hOrig h1 h2
        (by
          cases pad? with
          | none => exact h3
          | some pv =>
            rcases h3 with ⟨pb, hpb, hEq⟩
            have hEp : envOpt (ren pv) = envOrig pv := hER pv (by simp)
            rw [Env.lookupBuf, hEp] at hpb; exact ⟨pb, hpb, hEq⟩)
        h4'),
        concStateRel_setTask hRel tid (.returnOk_subst hK)⟩
    | _ => simp [hOpt] at *
  | letStmt lets body isCl isCo maxS =>
    cases isCl with
    | true => simp [stmtHasNoClosures] at hNC
    | false =>
      simp only [substVarStmtAux, Bool.false_eq_true, ↓reduceIte] at hOpt
      cases hStep with
      | step_let hAt h1 =>
        rw [hOpt] at hAt; cases hAt
        simp only [stmtHasNoClosures, Bool.not_false, Bool.true_and] at hNC
        simp only [stmtHasVar, Bool.or_eq_false_iff] at hNo
        rw [hTD, hSh] at h1
        have hL := evalLetExprBindings_renTargets (fnEnv := opEnv.exprFns) (td := csOrig.isTaskDone)
          (st := csOrig.shared) (bodyFVs := stmtFreeVars body) hT hNo.1 hER
        dsimp only at hL; rw [h1] at hL
        cases h2 : evalLetExprBindings opEnv.exprFns csOrig.isTaskDone envOrig csOrig.shared lets with
        | error _ => rw [h2] at hL; cases hL
        | ok q =>
          rcases q with ⟨e2', sh2⟩; rw [h2] at hL; rcases hL with ⟨rfl, hT', hER'⟩
          exact ⟨[(tid, false)], _, .single (.step_let hOrig h2),
            concStateRel_setTask hRel tid (.in_subst hT' hNo.2 hNC hER' (.restoreEnv hK))⟩
      | _ => simp [hOpt] at *
  | loop sym mw bounds step? body =>
    simp only [substVarStmtAux] at hOpt; simp only [stmtHasNoClosures] at hNC
    simp only [stmtHasVar, Bool.or_eq_false_iff, beq_eq_false_iff_ne] at hNo
    simp only [stmtFreeVars] at hER
    cases hStep with
    | step_loop_serial hAt h1 h2 h3 h4 =>
      rw [hOpt] at hAt; cases hAt; rw [hTD, hSh] at h1; rw [hTD] at h2 h3
      have h1' := (evalIntExpr_renTargets_okEq hT hNo.1.1.1.2 (envRenRel_append_left (envRenRel_append_left (envRenRel_append_left hER)))).ok_iff _ |>.mp h1
      have h2' := (evalIntervalExpr_renTargets_okEq hT hNo.1.1.2 (envRenRel_append_right (envRenRel_append_left (envRenRel_append_left hER)))).ok_iff _ |>.mp h2
      have h3' := (evalOptIntExpr_renTargets_okEq hT hNo.1.2 (envRenRel_append_right (envRenRel_append_left hER))).ok_iff _ |>.mp h3
      exact ⟨[(tid, false)], _, .single (.step_loop_serial hOrig h1' h2' h3' h4),
        concStateRel_setTask hRel tid (.returnOk_subst (.loopNext hNC hT hNo.1.1.1.1 hNo.2 (envRenRel_append_right hER) hK))⟩
    | step_loop_parallel hAt h1 h2 h3 h4 h5 h6 =>
      rw [hOpt] at hAt; cases hAt; rw [hTD, hSh] at h1; rw [hTD] at h2 h3
      have h1' := (evalIntExpr_renTargets_okEq hT hNo.1.1.1.2 (envRenRel_append_left (envRenRel_append_left (envRenRel_append_left hER)))).ok_iff _ |>.mp h1
      have h2' := (evalIntervalExpr_renTargets_okEq hT hNo.1.1.2 (envRenRel_append_right (envRenRel_append_left (envRenRel_append_left hER)))).ok_iff _ |>.mp h2
      have h3' := (evalOptIntExpr_renTargets_okEq hT hNo.1.2 (envRenRel_append_right (envRenRel_append_left hER))).ok_iff _ |>.mp h3
      have hNC' := ((substVarStmtAux_props_all { inputs := [], outputs := [], buffers := [], funcs := [] }).1 body (ren.set sym sym)).1 hNC
      exact ⟨[(tid, true)], _, .single (.step_loop_parallel hOrig h1' h2' h3' h4 h5 h6),
        concStateRel_spawnParallelLoop hRel hNC' hNC (fun _ => .returnOk_subst (.joinLoop hK))
          (fun i => .in_subst (renTargets_set_self hT sym) hNo.2 hNC
            (subst_bind_env hT hNo.1.1.1.1 (envRenRel_append_right hER) (.int i)) (.base (.same [])))⟩
    | _ => simp [hOpt] at *
  | allocate _ _ _ _ _ | makeBuffer _ _ _ _ _ | cloneBuffer _ _ _ | cropBuffer _ _ _ _
  | cropDim _ _ _ _ _ | sliceBuffer _ _ _ _ | sliceDim _ _ _ _ _ | transpose _ _ _ _ =>
    exact oneFuseStep_in_subst_view hRel hOpt hOrig hT hNo hNC hER hK hStep trivial
  | async _ _ _ => simp only [substVarStmtAux] at hOpt; cases hStep <;> simp [hOpt] at *
  | check cond =>
    simp only [substVarStmtAux] at hOpt
    cases hStep with
    | step_check_pass hAt h1 h2 =>
      rw [hOpt] at hAt; cases hAt; rw [hTD, hSh] at h1
      have h1' := (evalExpr_renTargets_okEq hT hNo hER).ok_iff _ |>.mp h1
      exact ⟨[(tid, false)], _, .single (.step_check_pass hOrig h1' h2),
        concStateRel_setTask hRel tid (.returnOk_subst hK)⟩
    | _ => simp [hOpt] at *

/-- Full single-step simulation for `OneFuseTaskRel`. -/
private theorem oneFuseStep_sim {tid : TaskId} {isPar : Bool} {csOpt csOpt' csOrig : ConcState}
    (hRel : ConcStateRel (OneFuseTaskRel opEnv) csOpt csOrig)
    (hStep : NoFailStep opEnv tid isPar csOpt csOpt') :
    ∃ stps csOrig', NoFailTrace opEnv stps csOrig csOrig' ∧ ConcStateRel (OneFuseTaskRel opEnv) csOpt' csOrig' := by
  have hAtOpt : ∃ tOpt, csOpt.tasks[tid.id]? = some tOpt := by
    cases hStep <;> exact ⟨_, by assumption⟩
  rcases hAtOpt with ⟨tOpt, hOpt⟩
  obtain ⟨tOrig, hOrig, hT⟩ := concStateRel_get_orig hRel hOpt
  cases hT with
  | same t =>
    obtain ⟨csOrig', hs', hRel'⟩ := noFailStep_same_task (oneFuseTaskRel_donePres opEnv) OneFuseTaskRel.same hRel hOpt hOrig hStep
    exact ⟨[(tid, isPar)], csOrig', .single hs', hRel'⟩
  | in_same hNC hK => exact oneFuseStep_in_same hRel hOpt hOrig hNC hK hStep
  | ctx hF hNC hK => exact oneFuseStep_ctx hRel hOpt hOrig hF hNC hK hStep
  | enter_redex hP hCS hNC1 hNC2 hNCRest hK =>
    obtain ⟨buf, rfl, rfl, hView⟩ := pureView_step_extract hP hOpt hStep
    have hsOrig := hView csOrig tid _ _ _ hOrig
    exact ⟨[(tid, false)], _, .single hsOrig,
      concStateRel_setTask_sameShared hRel tid (.redex_block hView hCS hNC1 hNC2 hNCRest hK)⟩
  | redex_block hView hCS hNC1 hNC2 hNCRest hK =>
    cases hStep with
    | step_block hAt =>
      rw [hOpt] at hAt; cases hAt
      exact ⟨[], csOrig, .nil csOrig,
        concStateRel_setTask_opt_only hRel hOrig (.redex_seq hView hCS hNC1 hNC2 hNCRest hK)⟩
    | _ => simp [hOpt] at *
  | redex_seq hView hCS hNC1 hNC2 hNCRest hK =>
    cases hStep with
    | ret_seq_cons hAt =>
      rw [hOpt] at hAt; cases hAt
      exact ⟨[], csOrig, .nil csOrig,
        concStateRel_setTask_opt_only hRel hOrig (.in_same hNC1 (.fused_b2 hView hCS hNC2 hNCRest hK))⟩
    | _ => simp [hOpt] at *
  | in_subst hT hNo hNC hER hK => exact oneFuseStep_in_subst hRel hOpt hOrig hT hNo hNC hER hK hStep
  | returnOk_subst hK => exact oneFuseStep_returnOk_subst hRel hOpt hOrig hK hStep
  | returnOk hK => exact oneFuseStep_returnOk hRel hOpt hOrig hK hStep
  | done _ => cases hStep <;> simp [hOpt] at *

/-- Concurrent `NoFailTrace` soundness for a single `OneFuseStep`. -/
private theorem oneFuseStep_noFail_sound {sOrig sOpt : Stmt} {env : Env} {sh : RuntimeState}
    {steps : List (TaskId × Bool)} {csF : ConcState}
    (hF : OneFuseStep sOrig sOpt) (hNC : stmtHasNoClosures sOrig = true)
    (hTr : NoFailTrace opEnv steps { shared := sh, tasks := [.running sOpt env []] } csF)
    (hDone : csF.tasks[0]? = some (.done 0)) :
    ∃ steps' csF',
      NoFailTrace opEnv steps' { shared := sh, tasks := [.running sOrig env []] } csF' ∧
      csF'.tasks[0]? = some (.done 0) ∧
      ((∀ t ∈ csF.tasks, t = .done 0) → ∀ t ∈ csF'.tasks, t = .done 0) ∧
      csF'.shared = csF.shared := by
  have hInit : ConcStateRel (OneFuseTaskRel opEnv)
      { shared := sh, tasks := [.running sOpt env []] }
      { shared := sh, tasks := [.running sOrig env []] } := by
    refine ⟨rfl, rfl, ?_⟩
    intro i a b ha hb
    cases i with
    | zero =>
      simp only [List.getElem?_cons_zero, Option.some.injEq] at ha hb; subst ha; subst hb
      exact .ctx hF hNC (.same [])
    | succ _ => simp at ha
  exact concStateRel_noFailTrace_lift (fun _ h => by cases h <;> rfl) oneFuseStep_sim hInit hTr hDone

/-! ### Section 6: Top-Level `fuseSiblings_noFail_sound` -/

/-- Main concurrent soundness theorem for `fuseSiblings`: any successful `NoFailTrace` of
    `fuseSiblings s` simulates back to a `NoFailTrace` of `s` with identical final `shared` state. -/
theorem fuseSiblings_noFail_sound {s : Stmt} {env : Env} {sh : RuntimeState}
    {steps : List (TaskId × Bool)} {csF : ConcState}
    (hNC : stmtHasNoClosures s = true)
    (hTr : NoFailTrace opEnv steps { shared := sh, tasks := [.running (fuseSiblings s) env []] } csF)
    (hDone : csF.tasks[0]? = some (.done 0)) :
    ∃ steps' csF',
      NoFailTrace opEnv steps' { shared := sh, tasks := [.running s env []] } csF' ∧
      csF'.tasks[0]? = some (.done 0) ∧
      ((∀ t ∈ csF.tasks, t = .done 0) → ∀ t ∈ csF'.tasks, t = .done 0) ∧
      csF'.shared = csF.shared := by
  have hChain := fuseSiblings_reflTransGen_all.1 s
  have hLift : ∀ {s1 s2}, Relation.ReflTransGen OneFuseStep s1 s2 → stmtHasNoClosures s1 = true →
      ∀ {stps cF}, NoFailTrace opEnv stps { shared := sh, tasks := [.running s2 env []] } cF →
      cF.tasks[0]? = some (.done 0) →
      ∃ stps' cF',
        NoFailTrace opEnv stps' { shared := sh, tasks := [.running s1 env []] } cF' ∧
        cF'.tasks[0]? = some (.done 0) ∧
        ((∀ t ∈ cF.tasks, t = .done 0) → ∀ t ∈ cF'.tasks, t = .done 0) ∧
        cF'.shared = cF.shared := by
    intro s1 s2 hR
    induction hR with
    | refl => intro _ stps cF hT hD; exact ⟨stps, cF, hT, hD, id, rfl⟩
    | @tail b c hRest hLast ih =>
      intro hNC1 stps cF hT hD
      have hNCb : stmtHasNoClosures b = true := by
        clear ih hLast hT hD
        induction hRest with
        | refl => exact hNC1
        | tail _ hs ih2 => exact oneFuseStep_hasNoClosures hs ih2
      obtain ⟨sMid, cMid, hTrMid, hDoneMid, hAllMid, hShMid⟩ := oneFuseStep_noFail_sound hLast hNCb hT hD
      obtain ⟨sOut, cOut, hTrOut, hDoneOut, hAllOut, hShOut⟩ := ih hNC1 hTrMid hDoneMid
      exact ⟨sOut, cOut, hTrOut, hDoneOut, fun hAll => hAllOut (hAllMid hAll), hShOut.trans hShMid⟩
  exact hLift hChain hNC hTr hDone

end OneFuseStepSim

end Slinky.Builder
