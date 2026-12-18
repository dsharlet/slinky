/-
Concurrent soundness (`simplifyStmt_noFail_sound`) and `stmtSyncWellFormed` preservation
(`simplifyStmt_syncWellFormed`) for `simplifyStmt`.

Proves a lockstep-up-to-administrative-steps backward simulation on `NoFailTrace opEnv`:
any failure-free concurrent execution of `simplifyStmt te s` terminating with root task
`.done 0` and final shared state `shF` is simulated by a failure-free concurrent execution
of `s` terminating with root task `.done 0` and the exact same final shared state `shF`.
-/

module

public import Slinky.Builder.Simplify.Stmt
public import Slinky.Builder.Concurrency.NoFail

@[expose] public section

namespace Slinky.Builder

/-! ### Section 1: `isSyncCheckExpr` & `stmtSyncWellFormed` Preservation -/

theorem simplifyExpr_isSyncCheck (te : TypeEnv) {e : Expr} (h : isSyncCheckExpr e = true) :
    isSyncCheckExpr (simplifyExpr te e) = true := by
  simp only [isSyncCheckExpr, Bool.or_eq_true] at h ⊢
  rcases h with hPure | hSem
  · exact Or.inl (simplifyExpr_isPure te hPure)
  · cases e with
    | intrinsic fn args =>
      simp only [Bool.and_eq_true] at hSem
      have hArgs := simplifyOptExprList_isPure te hSem.2
      cases fn <;> try exact absurd hSem.1 (by decide)
      all_goals
        exact Or.inr (by simp [simplifyExpr, simplifyIntrinsic, isSemIntrinsic, hArgs])
    | _ => simp at hSem

private theorem stmtListSyncWellFormed_append {xs ys : List Stmt} :
    stmtListSyncWellFormed (xs ++ ys) = (stmtListSyncWellFormed xs && stmtListSyncWellFormed ys) := by
  induction xs with
  | nil => simp [stmtListSyncWellFormed]
  | cons x xs ih => simp [stmtListSyncWellFormed, ih, Bool.and_assoc]

private theorem stmtSyncWellFormed_blockOf {ss : List Stmt} (h : stmtListSyncWellFormed ss = true) :
    stmtSyncWellFormed (blockOf ss) = true := by
  match ss with
  | [] => rfl
  | [s] => simpa [blockOf, stmtListSyncWellFormed] using h
  | s1 :: s2 :: rest => exact h

private theorem stmtListSyncWellFormed_pushSimpStmt {s : Stmt} {acc : List Stmt}
    (hs : stmtSyncWellFormed s = true) (ha : stmtListSyncWellFormed acc = true) :
    stmtListSyncWellFormed (pushSimpStmt s acc) = true := by
  cases s with
  | nop => exact ha
  | block ss => simp only [pushSimpStmt, stmtListSyncWellFormed_append, ha, Bool.and_true]; exact hs
  | callStmt _ _ _ _ _ | copyStmt _ _ _ _ _ _ | letStmt _ _ _ _ _ | loop _ _ _ _ _
  | allocate _ _ _ _ _ | makeBuffer _ _ _ _ _ | cloneBuffer _ _ _ | cropBuffer _ _ _ _
  | cropDim _ _ _ _ _ | sliceBuffer _ _ _ _ | sliceDim _ _ _ _ _ | transpose _ _ _ _
  | async _ _ _ | check _ => simp [pushSimpStmt, stmtListSyncWellFormed, hs, ha]

theorem simplifyStmt_syncWellFormed_all :
    ∀ n : Nat,
      (∀ (te : TypeEnv) (s : Stmt), sizeOf s ≤ n →
        stmtSyncWellFormed s = true → stmtSyncWellFormed (simplifyStmt te s) = true) ∧
      (∀ (te : TypeEnv) (ss : List Stmt), sizeOf ss ≤ n →
        stmtListSyncWellFormed ss = true → stmtListSyncWellFormed (simplifyStmtList te ss) = true) := by
  intro n
  induction n using Nat.strong_induction_on with
  | ind n ih =>
    constructor
    · intro te s hle h
      cases s with
      | nop => rfl
      | async _ _ _ => simp [stmtSyncWellFormed] at h
      | callStmt _ _ _ sc _ => exact simplifyExprList_isPure te h
      | copyStmt _ _ srcX _ dstX _ => exact simplifyExprList_isPure _ h
      | check cond =>
        have hC := simplifyExpr_isSyncCheck te h
        simp only [simplifyStmt]; split
        · split <;> [rfl; exact hC]
        · exact hC
      | letStmt lets body isCl isCo maxS =>
        simp only [stmtSyncWellFormed, Bool.and_eq_true] at h
        have hB := (ih (sizeOf body) (by simp at hle; omega)).1
          (if isCl then {} else (simplifyExprLets te lets).2) body le_rfl h.2
        simp only [simplifyStmt]; split
        · exact hB
        · simp [stmtSyncWellFormed, simplifyExprLets_isPure te h.1, hB]
      | block ss =>
        exact stmtSyncWellFormed_blockOf ((ih (sizeOf ss) (by simp at hle; omega)).2 te ss le_rfl h)
      | loop sym mw bounds step? body =>
        simp only [stmtSyncWellFormed, Bool.and_eq_true] at h
        have hB := (ih (sizeOf body) (by simp at hle; omega)).1 (te.bindInt sym) body le_rfl h.2
        simp only [simplifyStmt]; split
        · rfl
        · simp [stmtSyncWellFormed, simplifyExpr_isPure te h.1.1.1,
            simplifyIntervalExpr_isPure te h.1.1.2, simplifyOptExpr_isPure te h.1.2, hB]
      | allocate sym _ elemSize dims body =>
        simp only [stmtSyncWellFormed, Bool.and_eq_true] at h
        have hD : (dims.map (simplifyDimExpr te)).all isPureDimExpr = true := by
          simp only [List.all_map, List.all_eq_true] at h ⊢
          intro d hd; exact simplifyDimExpr_isPure te (h.1.2 d hd)
        have hB := (ih (sizeOf body) (by simp at hle; omega)).1 (te.bindBuf sym) body le_rfl h.2
        simp [simplifyStmt, stmtSyncWellFormed, simplifyExpr_isPure te h.1.1, hD, hB]
      | makeBuffer sym base? elemSize? dims body =>
        simp only [stmtSyncWellFormed, Bool.and_eq_true] at h
        have hD : (dims.map (simplifyDimExpr te)).all isPureDimExpr = true := by
          simp only [List.all_map, List.all_eq_true] at h ⊢
          intro d hd; exact simplifyDimExpr_isPure te (h.1.2 d hd)
        have hB := (ih (sizeOf body) (by simp at hle; omega)).1 (te.bindBuf sym) body le_rfl h.2
        simp [simplifyStmt, stmtSyncWellFormed, simplifyOptExpr_isPure te h.1.1.1,
          simplifyOptExpr_isPure te h.1.1.2, hD, hB]
      | cloneBuffer sym _ body | transpose sym _ _ body =>
        exact (ih (sizeOf body) (by simp at hle; omega)).1 (te.bindBuf sym) body le_rfl h
      | cropBuffer sym _ bounds body =>
        simp only [stmtSyncWellFormed, Bool.and_eq_true] at h
        have hC : (bounds.map (simplifyIntervalExpr te)).all isPureIntervalExpr = true := by
          simp only [List.all_map, List.all_eq_true] at h ⊢
          intro iv hiv; exact simplifyIntervalExpr_isPure te (h.1 iv hiv)
        have hB := (ih (sizeOf body) (by simp at hle; omega)).1 (te.bindBuf sym) body le_rfl h.2
        simp [simplifyStmt, stmtSyncWellFormed, hC, hB]
      | cropDim sym _ _ bounds body =>
        simp only [stmtSyncWellFormed, Bool.and_eq_true] at h
        have hB := (ih (sizeOf body) (by simp at hle; omega)).1 (te.bindBuf sym) body le_rfl h.2
        simp [simplifyStmt, stmtSyncWellFormed, simplifyIntervalExpr_isPure te h.1, hB]
      | sliceBuffer sym _ atCoords body =>
        simp only [stmtSyncWellFormed, Bool.and_eq_true] at h
        have hB := (ih (sizeOf body) (by simp at hle; omega)).1 (te.bindBuf sym) body le_rfl h.2
        simp [simplifyStmt, stmtSyncWellFormed, simplifyOptExprList_isPure te h.1, hB]
      | sliceDim sym _ _ atCoord body =>
        simp only [stmtSyncWellFormed, Bool.and_eq_true] at h
        have hB := (ih (sizeOf body) (by simp at hle; omega)).1 (te.bindBuf sym) body le_rfl h.2
        simp [simplifyStmt, stmtSyncWellFormed, simplifyExpr_isPure te h.1, hB]
    · intro te ss hle h
      cases ss with
      | nil => rfl
      | cons s rest =>
        simp only [stmtListSyncWellFormed, Bool.and_eq_true] at h
        exact stmtListSyncWellFormed_pushSimpStmt
          ((ih (sizeOf s) (by simp at hle; omega)).1 te s le_rfl h.1)
          ((ih (sizeOf rest) (by simp at hle; omega)).2 te rest le_rfl h.2)

theorem simplifyStmt_syncWellFormed (te : TypeEnv) {s : Stmt}
    (h : stmtSyncWellFormed s = true) : stmtSyncWellFormed (simplifyStmt te s) = true :=
  (simplifyStmt_syncWellFormed_all (sizeOf s)).1 te s le_rfl h

/-! ### Section 2: Concurrent Simulation Relation (`SimpKontRel`, `SimpTaskRel`, `SimpStateRel`) -/

/-- Continuation-stack correspondence up to flattened blocks, dropped `.nop`s, and dropped
    empty non-closure `letStmt` `.restoreEnv` frames. -/
inductive SimpKontRel : List KontFrame → List KontFrame → Prop where
  | nil : SimpKontRel [] []
  | seq_nil_opt {env kOpt kOrig} :
      SimpKontRel kOpt kOrig →
      SimpKontRel (.seq [] env :: kOpt) kOrig
  | seq_append {te env ss1Orig ss2Opt kOpt kOrig} :
      IntBufEnvOk te env →
      stmtListHasNoClosures ss1Orig = true →
      SimpKontRel (.seq ss2Opt env :: kOpt) kOrig →
      SimpKontRel (.seq (simplifyStmtList te ss1Orig ++ ss2Opt) env :: kOpt)
                  (.seq ss1Orig env :: kOrig)
  | seq_empty_orig {te env ssOrig kOpt kOrig} :
      IntBufEnvOk te env →
      stmtListHasNoClosures ssOrig = true →
      simplifyStmtList te ssOrig = [] →
      SimpKontRel kOpt kOrig →
      SimpKontRel kOpt (.seq ssOrig env :: kOrig)
  | restoreEnv_both {saved kOpt kOrig} :
      SimpKontRel kOpt kOrig →
      SimpKontRel (.restoreEnv saved :: kOpt) (.restoreEnv saved :: kOrig)
  | restoreEnv_orig {saved kOpt kOrig} :
      SimpKontRel kOpt kOrig →
      SimpKontRel kOpt (.restoreEnv saved :: kOrig)
  | freeOnExit {id saved kOpt kOrig} :
      SimpKontRel kOpt kOrig →
      SimpKontRel (.freeOnExit id saved :: kOpt) (.freeOnExit id saved :: kOrig)
  | loopNext {te sym iters bodyOrig saved kOpt kOrig} :
      IntBufEnvOk te saved →
      stmtHasNoClosures bodyOrig = true →
      SimpKontRel kOpt kOrig →
      SimpKontRel (.loopNext sym iters (simplifyStmt (te.bindInt sym) bodyOrig) saved :: kOpt)
                  (.loopNext sym iters bodyOrig saved :: kOrig)
  | joinLoop {children saved kOpt kOrig} :
      SimpKontRel kOpt kOrig →
      SimpKontRel (.joinLoop children saved :: kOpt) (.joinLoop children saved :: kOrig)

/-- Per-task state correspondence between simplified and original concurrent machines. -/
inductive SimpTaskRel : TaskStatus → TaskStatus → Prop where
  | running {te sOrig env kOpt kOrig} :
      IntBufEnvOk te env →
      stmtHasNoClosures sOrig = true →
      SimpKontRel kOpt kOrig →
      SimpTaskRel (.running (simplifyStmt te sOrig) env kOpt) (.running sOrig env kOrig)
  | returnOk {kOpt kOrig} :
      SimpKontRel kOpt kOrig →
      SimpTaskRel (.returnOk kOpt) (.returnOk kOrig)
  | done (code : Int) :
      SimpTaskRel (.done code) (.done code)

/-- Full concurrent machine state correspondence (identical shared state, task IDs, and done bits). -/
structure SimpStateRel (csOpt csOrig : ConcState) : Prop where
  shared_eq : csOpt.shared = csOrig.shared
  len_eq : csOpt.tasks.length = csOrig.tasks.length
  tasks_rel : ∀ (i : Nat) (tsOpt tsOrig : TaskStatus),
    csOpt.tasks[i]? = some tsOpt → csOrig.tasks[i]? = some tsOrig → SimpTaskRel tsOpt tsOrig

private theorem simpStateRel_isTaskDone {csOpt csOrig : ConcState} (hRel : SimpStateRel csOpt csOrig) :
    csOpt.isTaskDone = csOrig.isTaskDone := by
  have hLen := hRel.len_eq
  funext tid
  unfold ConcState.isTaskDone
  cases h1 : csOpt.tasks[tid.id]? with
  | none =>
    have hge : csOpt.tasks.length ≤ tid.id := List.getElem?_eq_none_iff.mp h1
    have h2 : csOrig.tasks[tid.id]? = none := List.getElem?_eq_none (by omega)
    simp [h2]
  | some t1 =>
    have hlt : tid.id < csOpt.tasks.length := List.getElem?_eq_some_iff.mp h1 |>.1
    have ⟨t2, h2⟩ : ∃ t2, csOrig.tasks[tid.id]? = some t2 :=
      ⟨csOrig.tasks[tid.id]'(by omega), List.getElem?_eq_getElem (by omega)⟩
    simp only [h2]
    cases hRel.tasks_rel tid.id t1 t2 h1 h2 <;> rfl

private theorem simpStateRel_allDone {csOpt csOrig : ConcState} (hRel : SimpStateRel csOpt csOrig)
    (children : List TaskId) : csOpt.allDone children = csOrig.allDone children := by
  simp [ConcState.allDone, simpStateRel_isTaskDone hRel]

private theorem simpStateRel_firstFailureCode {csOpt csOrig : ConcState} (hRel : SimpStateRel csOpt csOrig)
    (children : List TaskId) : csOpt.firstFailureCode children = csOrig.firstFailureCode children := by
  have hLen := hRel.len_eq
  have hRet : ∀ tid, csOpt.taskReturnCode? tid = csOrig.taskReturnCode? tid := by
    intro tid; unfold ConcState.taskReturnCode?
    cases h1 : csOpt.tasks[tid.id]? with
    | none =>
      have hge : csOpt.tasks.length ≤ tid.id := List.getElem?_eq_none_iff.mp h1
      have h2 : csOrig.tasks[tid.id]? = none := List.getElem?_eq_none (by omega)
      simp [h2]
    | some t1 =>
      have hlt : tid.id < csOpt.tasks.length := List.getElem?_eq_some_iff.mp h1 |>.1
      have ⟨t2, h2⟩ : ∃ t2, csOrig.tasks[tid.id]? = some t2 :=
        ⟨csOrig.tasks[tid.id]'(by omega), List.getElem?_eq_getElem (by omega)⟩
      simp only [h2]
      cases hRel.tasks_rel tid.id t1 t2 h1 h2 <;> rfl
  unfold ConcState.firstFailureCode
  congr 1; funext acc tid; rw [hRet]

private theorem simpStateRel_setTask {csOpt csOrig : ConcState} (hRel : SimpStateRel csOpt csOrig)
    (tid : TaskId) {tsOpt tsOrig : TaskStatus} (hT : SimpTaskRel tsOpt tsOrig)
    {sh : RuntimeState} :
    SimpStateRel { csOpt.setTask tid tsOpt with shared := sh }
                 { csOrig.setTask tid tsOrig with shared := sh } := by
  have hLen := hRel.len_eq
  refine ⟨rfl, by simp [ConcState.setTask, hLen], ?_⟩
  intro i a b ha hb
  simp only [ConcState.setTask, List.getElem?_set] at ha hb
  by_cases hEq : tid.id = i
  · subst hEq
    by_cases hLt : tid.id < csOpt.tasks.length
    · have hLt2 : tid.id < csOrig.tasks.length := by omega
      simp only [hLt, hLt2, ↓reduceIte, Option.some.injEq] at ha hb
      subst ha; subst hb; exact hT
    · have hGe2 : ¬ (tid.id < csOrig.tasks.length) := by omega
      simp only [hLt, hGe2, ↓reduceIte] at ha hb
      exact absurd ha (by simp)
  · simp only [hEq, ↓reduceIte] at ha hb
    exact hRel.tasks_rel i a b ha hb

private theorem simpStateRel_setTask_sameShared {csOpt csOrig : ConcState}
    (hRel : SimpStateRel csOpt csOrig) (tid : TaskId) {tsOpt tsOrig : TaskStatus}
    (hT : SimpTaskRel tsOpt tsOrig) :
    SimpStateRel (csOpt.setTask tid tsOpt) (csOrig.setTask tid tsOrig) := by
  have h := simpStateRel_setTask hRel tid hT (sh := csOpt.shared)
  simpa [ConcState.setTask, hRel.shared_eq] using h

private theorem initWorkerTask_of_noClosures {env : Env} {s : Stmt} {ex? : Option Var}
    (h : stmtHasNoClosures s = true) : initWorkerTask env s ex? = (s, env) := by
  cases s with
  | letStmt lets body isCl isCo maxS =>
    cases isCl with
    | true => simp [stmtHasNoClosures] at h
    | false => rfl
  | nop | callStmt _ _ _ _ _ | copyStmt _ _ _ _ _ _ | block _ | loop _ _ _ _ _
  | allocate _ _ _ _ _ | makeBuffer _ _ _ _ _ | cloneBuffer _ _ _ | cropBuffer _ _ _ _
  | cropDim _ _ _ _ _ | sliceBuffer _ _ _ _ | sliceDim _ _ _ _ _ | transpose _ _ _ _
  | async _ _ _ | check _ => rfl

/-! ### Section 3: Administrative Silent-Drain Lemmas (Lemmas A & B) -/

/-- Helper: task `tid` transitions solely by itself without modifying `shared` or any other task. -/
private def LocalNoFailTrace (opEnv : OpEnv) (tid : TaskId) (cs₀ cs₁ : ConcState) : Prop :=
  ∃ steps, NoFailTrace opEnv steps cs₀ cs₁ ∧
    cs₁.shared = cs₀.shared ∧
    cs₁.tasks.length = cs₀.tasks.length ∧
    ∀ j, j ≠ tid.id → cs₁.tasks[j]? = cs₀.tasks[j]?

private theorem localTrace_refl (opEnv : OpEnv) (tid : TaskId) (cs : ConcState) :
    LocalNoFailTrace opEnv tid cs cs :=
  ⟨[], .nil cs, rfl, rfl, fun _ _ => rfl⟩

private theorem localTrace_trans {opEnv : OpEnv} {tid : TaskId} {c0 c1 c2 : ConcState}
    (h1 : LocalNoFailTrace opEnv tid c0 c1) (h2 : LocalNoFailTrace opEnv tid c1 c2) :
    LocalNoFailTrace opEnv tid c0 c2 := by
  rcases h1 with ⟨s1, ht1, hsh1, hlen1, ho1⟩
  rcases h2 with ⟨s2, ht2, hsh2, hlen2, ho2⟩
  exact ⟨s1 ++ s2, ht1.append ht2, hsh2.trans hsh1, hlen2.trans hlen1,
    fun j hj => (ho2 j hj).trans (ho1 j hj)⟩

private theorem localTrace_single_setTask {opEnv : OpEnv} {tid : TaskId} {cs : ConcState}
    {ts : TaskStatus} (hStep : NoFailStep opEnv tid false cs (cs.setTask tid ts)) :
    LocalNoFailTrace opEnv tid cs (cs.setTask tid ts) := by
  refine ⟨[(tid, false)], .single hStep, rfl, by simp [ConcState.setTask], ?_⟩
  intro j hj
  simp [ConcState.setTask, Ne.symm hj]

private theorem setTask_getElem?_self {cs : ConcState} {tid : TaskId} {ts ts0 : TaskStatus}
    (h : cs.tasks[tid.id]? = some ts0) : (cs.setTask tid ts).tasks[tid.id]? = some ts := by
  have hlt : tid.id < cs.tasks.length := (List.getElem?_eq_some_iff.mp h).1
  simp [ConcState.setTask, hlt]

private theorem setTask_setTask (cs : ConcState) (tid : TaskId) (t1 t2 : TaskStatus) :
    (cs.setTask tid t1).setTask tid t2 = cs.setTask tid t2 := by
  simp [ConcState.setTask, List.set_set]

private theorem localTrace_eq_setTask {opEnv : OpEnv} {tid : TaskId} {c0 c1 : ConcState}
    {ts : TaskStatus} (hLoc : LocalNoFailTrace opEnv tid c0 c1)
    (hAt : c1.tasks[tid.id]? = some ts) :
    c1 = c0.setTask tid ts := by
  rcases hLoc with ⟨_, _, hsh, hlen, ho⟩
  have hlt : tid.id < c0.tasks.length := by
    have := (List.getElem?_eq_some_iff.mp hAt).1; omega
  cases c0 with | mk t0 sh0 =>
  cases c1 with | mk t1 sh1 =>
  simp only [ConcState.setTask] at hsh hlen hAt ho ⊢
  subst hsh; congr 1
  apply List.ext_getElem (by simp [hlen])
  intro i hi1 hi2
  have hOpt : t1[i]? = (t0.set tid.id ts)[i]? := by
    by_cases hEq : i = tid.id
    · subst hEq; simp [hlt, hAt]
    · simp [Ne.symm hEq, ho i hEq]
  have h1 := List.getElem?_eq_getElem hi1
  have h2 := List.getElem?_eq_getElem hi2
  rw [h1, h2] at hOpt; exact Option.some.inj hOpt

private theorem localTrace_refl_setTask (opEnv : OpEnv) {tid : TaskId} {cs : ConcState}
    {ts : TaskStatus} (hAt : cs.tasks[tid.id]? = some ts) :
    LocalNoFailTrace opEnv tid cs (cs.setTask tid ts) := by
  have hEq : cs = cs.setTask tid ts := localTrace_eq_setTask (localTrace_refl opEnv tid cs) hAt
  rw [← hEq]; exact localTrace_refl opEnv tid cs

/-- Structural normal form of `simplifyStmt` / `simplifyStmtList`:
    `simplifyStmt` never emits `.block []` or `.block [_]`, and `simplifyStmtList` never
    contains `.nop` or `.block _`. -/
private theorem simplifyStmt_norm_all :
    ∀ n : Nat,
      (∀ (te : TypeEnv) (s : Stmt), sizeOf s ≤ n →
        ∀ bs, simplifyStmt te s = .block bs →
          2 ≤ bs.length ∧ ∀ x ∈ bs, x ≠ .nop ∧ ∀ ys, x ≠ .block ys) ∧
      (∀ (te : TypeEnv) (ss : List Stmt), sizeOf ss ≤ n →
        ∀ x ∈ simplifyStmtList te ss, x ≠ .nop ∧ ∀ ys, x ≠ .block ys) := by
  intro n
  induction n using Nat.strong_induction_on with
  | ind n ih =>
    constructor
    · intro te s hle bs hEq
      cases s with
      | nop | callStmt _ _ _ _ _ | copyStmt _ _ _ _ _ _ | allocate _ _ _ _ _ | makeBuffer _ _ _ _ _
      | cloneBuffer _ _ _ | cropBuffer _ _ _ _ | cropDim _ _ _ _ _ | sliceBuffer _ _ _ _
      | sliceDim _ _ _ _ _ | transpose _ _ _ _ | async _ _ _ => simp [simplifyStmt] at hEq
      | check cond =>
        simp only [simplifyStmt] at hEq
        split at hEq
        · split at hEq <;> cases hEq
        · cases hEq
      | letStmt lets body isCl isCo maxS =>
        simp only [simplifyStmt] at hEq
        split at hEq
        · exact (ih (sizeOf body) (by simp at hle; omega)).1 _ body le_rfl bs hEq
        · cases hEq
      | loop sym mw bounds step? body =>
        simp only [simplifyStmt] at hEq
        split at hEq <;> cases hEq
      | block ss =>
        simp only [simplifyStmt] at hEq
        have hList := (ih (sizeOf ss) (by simp at hle; omega)).2 te ss le_rfl
        match hL : simplifyStmtList te ss with
        | [] => simp [hL, blockOf] at hEq
        | [s1] =>
          simp only [hL, blockOf] at hEq
          have hMem := hList s1 (by rw [hL]; simp)
          exact absurd hEq (hMem.2 bs)
        | s1 :: s2 :: rest =>
          simp only [hL, blockOf, Stmt.block.injEq] at hEq
          subst hEq
          exact ⟨by simp, fun x hx => hList x (by rw [hL]; exact hx)⟩
    · intro te ss hle x hx
      cases ss with
      | nil => simp [simplifyStmtList] at hx
      | cons s rest =>
        simp only [simplifyStmtList] at hx
        have hRest := (ih (sizeOf rest) (by simp at hle; omega)).2 te rest le_rfl
        cases hS : simplifyStmt te s with
        | nop => simp only [hS, pushSimpStmt] at hx; exact hRest x hx
        | block bs =>
          simp only [hS, pushSimpStmt, List.mem_append] at hx
          rcases hx with hx1 | hx2
          · exact ((ih (sizeOf s) (by simp at hle; omega)).1 te s le_rfl bs hS).2 x hx1
          · exact hRest x hx2
        | callStmt _ _ _ _ _ | copyStmt _ _ _ _ _ _ | letStmt _ _ _ _ _ | loop _ _ _ _ _
        | allocate _ _ _ _ _ | makeBuffer _ _ _ _ _ | cloneBuffer _ _ _ | cropBuffer _ _ _ _
        | cropDim _ _ _ _ _ | sliceBuffer _ _ _ _ | sliceDim _ _ _ _ _ | transpose _ _ _ _
        | async _ _ _ | check _ =>
          simp only [hS, pushSimpStmt, List.mem_cons] at hx
          rcases hx with rfl | hx2
          · exact ⟨(fun h => by cases h), (fun ys h => by cases h)⟩
          · exact hRest x hx2

private theorem simplifyStmt_block_len_ge_two {te : TypeEnv} {s : Stmt} {bs : List Stmt}
    (h : simplifyStmt te s = .block bs) : 2 ≤ bs.length :=
  ((simplifyStmt_norm_all (sizeOf s)).1 te s le_rfl bs h).1

private theorem simplifyStmtList_no_nop {te : TypeEnv} {ss : List Stmt} {x : Stmt}
    (hx : x ∈ simplifyStmtList te ss) : x ≠ .nop ∧ ∀ ys, x ≠ .block ys :=
  (simplifyStmt_norm_all (sizeOf ss)).2 te ss le_rfl x hx

/-- Lemma A: any statement (or list) that simplifies to `.nop` (or `[]`) executes silently to
    `.returnOk` in the original concurrent machine without touching `shared` or any other task. -/
private theorem drain_empty_all (opEnv : OpEnv) :
    ∀ n : Nat,
      (∀ (te : TypeEnv) (s : Stmt) (env : Env) (k : List KontFrame) (cs : ConcState) (tid : TaskId),
        sizeOf s ≤ n → IntBufEnvOk te env → simplifyStmt te s = .nop →
        cs.tasks[tid.id]? = some (.running s env k) →
        LocalNoFailTrace opEnv tid cs (cs.setTask tid (.returnOk k))) ∧
      (∀ (te : TypeEnv) (ss : List Stmt) (env : Env) (k : List KontFrame) (cs : ConcState) (tid : TaskId),
        sizeOf ss ≤ n → IntBufEnvOk te env → simplifyStmtList te ss = [] →
        cs.tasks[tid.id]? = some (.returnOk (.seq ss env :: k)) →
        LocalNoFailTrace opEnv tid cs (cs.setTask tid (.returnOk k))) := by
  intro n
  induction n using Nat.strong_induction_on with
  | ind n ih =>
    constructor
    · intro te s env k cs tid hle hOk hNop hTask
      cases s with
      | nop => exact localTrace_single_setTask (NoFailStep.step_nop hTask)
      | callStmt _ _ _ _ _ | copyStmt _ _ _ _ _ _ | allocate _ _ _ _ _ | makeBuffer _ _ _ _ _
      | cloneBuffer _ _ _ | cropBuffer _ _ _ _ | cropDim _ _ _ _ _ | sliceBuffer _ _ _ _
      | sliceDim _ _ _ _ _ | transpose _ _ _ _ | async _ _ _ => simp [simplifyStmt] at hNop
      | check cond =>
        simp only [simplifyStmt] at hNop
        cases hEq : simplifyExpr te cond with
        | const c =>
          rw [hEq] at hNop
          by_cases hNz : (c != 0) = true
          · have hEv := simplifyExpr_evalExpr_eq hOk opEnv.exprFns cs.isTaskDone cs.shared cond
            rw [hEq] at hEv
            have hStep : NoFailStep opEnv tid false cs (cs.setTask tid (.returnOk k)) := by
              have := NoFailStep.step_check_pass (opEnv := opEnv) hTask (v := .int c) (sh₁ := cs.shared)
                (by rw [← hEv]; simp [evalExpr]) (by simp [RuntimeVal.isTruthy, hNz])
              simpa [ConcState.setTask] using this
            exact localTrace_single_setTask hStep
          · simp [hNz] at hNop
        | _ => rw [hEq] at hNop; exact nomatch hNop
      | letStmt lets body isCl isCo maxS =>
        simp only [simplifyStmt] at hNop
        by_cases hDrop : (!isCl && (simplifyExprLets te lets).1.isEmpty) = true
        · simp only [hDrop, ↓reduceIte] at hNop
          have hEmpty : (simplifyExprLets te lets).1.isEmpty = lets.isEmpty := by
            cases lets with | nil => rfl | cons p _ => rcases p with ⟨_, _⟩; rfl
          simp only [Bool.and_eq_true, Bool.not_eq_true', hEmpty] at hDrop
          have hNil : lets = [] := List.isEmpty_iff.mp hDrop.2
          subst hNil; rcases hDrop with ⟨rfl, _⟩
          simp only [simplifyExprLets, Bool.false_eq_true, ↓reduceIte] at hNop
          have hStep1 : NoFailStep opEnv tid false cs
              (cs.setTask tid (.running body env (.restoreEnv env :: k))) := by
            have := NoFailStep.step_let (opEnv := opEnv) hTask (env₁ := env) (sh₁ := cs.shared)
              (by simp [evalLetExprBindings])
            simpa [applyLetEnv, ConcState.setTask] using this
          have hLoc1 := localTrace_single_setTask hStep1
          have hLoc2 := (ih (sizeOf body) (by simp at hle; omega)).1 te body env (.restoreEnv env :: k)
            (cs.setTask tid (.running body env (.restoreEnv env :: k))) tid le_rfl hOk hNop
            (setTask_getElem?_self hTask)
          rw [setTask_setTask] at hLoc2
          have hStep3 : NoFailStep opEnv tid false (cs.setTask tid (.returnOk (.restoreEnv env :: k)))
              ((cs.setTask tid (.returnOk (.restoreEnv env :: k))).setTask tid (.returnOk k)) :=
            NoFailStep.ret_restoreEnv (setTask_getElem?_self hTask)
          have hLoc3 := localTrace_single_setTask hStep3
          rw [setTask_setTask] at hLoc3
          exact localTrace_trans (localTrace_trans hLoc1 hLoc2) hLoc3
        · simp [hDrop] at hNop
      | block ss =>
        simp only [simplifyStmt] at hNop
        have hNil : simplifyStmtList te ss = [] := by
          cases hL : simplifyStmtList te ss with
          | nil => rfl
          | cons s1 r1 =>
            cases r1 with
            | nil =>
              simp only [hL, blockOf] at hNop
              exact absurd hNop (simplifyStmtList_no_nop (by rw [hL]; simp)).1
            | cons _ _ => simp [hL, blockOf] at hNop
        have hStep1 := localTrace_single_setTask (NoFailStep.step_block (opEnv := opEnv) hTask)
        have hLoc2 := (ih (sizeOf ss) (by simp at hle; omega)).2 te ss env k
          (cs.setTask tid (.returnOk (.seq ss env :: k))) tid le_rfl hOk hNil
          (setTask_getElem?_self hTask)
        rw [setTask_setTask] at hLoc2
        exact localTrace_trans hStep1 hLoc2
      | loop sym mw bounds step? body =>
        simp only [simplifyStmt] at hNop
        by_cases hE : isEmptyConstLoop (simplifyExpr te mw) (simplifyIntervalExpr te bounds) (simplifyOptExpr te step?) = true
        · obtain ⟨mwV, stpV, iv, h1, h2, h3, hIt⟩ :=
            isEmptyConstLoop_eval (fnEnv := opEnv.exprFns) (td := cs.isTaskDone) (env := env) (st := cs.shared) hE
          rw [show evalIntExpr opEnv.exprFns cs.isTaskDone env cs.shared (simplifyExpr te mw) =
              evalIntExpr opEnv.exprFns cs.isTaskDone env cs.shared mw by simp [evalIntExpr, simplifyExpr_evalExpr_eq hOk]] at h1
          rw [simplifyIntervalExpr_eval_eq hOk] at h2
          rw [simplifyOptExpr_eval_eq hOk] at h3
          have hStep1 : NoFailStep opEnv tid false cs
              (cs.setTask tid (.returnOk (.loopNext sym [] body env :: k))) := by
            have := NoFailStep.step_loop_serial (opEnv := opEnv) hTask h1 h2 h3 hIt
            simpa [ConcState.setTask] using this
          have hLoc1 := localTrace_single_setTask hStep1
          have hStep2 : NoFailStep opEnv tid false
              (cs.setTask tid (.returnOk (.loopNext sym [] body env :: k)))
              ((cs.setTask tid (.returnOk (.loopNext sym [] body env :: k))).setTask tid (.returnOk k)) :=
            NoFailStep.ret_loopNext_nil (setTask_getElem?_self hTask)
          have hLoc2 := localTrace_single_setTask hStep2
          rw [setTask_setTask] at hLoc2
          exact localTrace_trans hLoc1 hLoc2
        · simp [hE] at hNop
    · intro te ss env k cs tid hle hOk hNil hTask
      cases ss with
      | nil => exact localTrace_single_setTask (NoFailStep.ret_seq_nil hTask)
      | cons s rest =>
        simp only [simplifyStmtList] at hNil
        have ⟨hS, hR⟩ : simplifyStmt te s = .nop ∧ simplifyStmtList te rest = [] := by
          cases h1 : simplifyStmt te s with
          | nop => exact ⟨rfl, by simpa [h1, pushSimpStmt] using hNil⟩
          | block bs =>
            have hge := simplifyStmt_block_len_ge_two h1
            simp only [h1, pushSimpStmt, List.append_eq_nil_iff] at hNil
            have : bs.length = 0 := by simp [hNil.1]
            omega
          | callStmt _ _ _ _ _ | copyStmt _ _ _ _ _ _ | letStmt _ _ _ _ _ | loop _ _ _ _ _
          | allocate _ _ _ _ _ | makeBuffer _ _ _ _ _ | cloneBuffer _ _ _ | cropBuffer _ _ _ _
          | cropDim _ _ _ _ _ | sliceBuffer _ _ _ _ | sliceDim _ _ _ _ _ | transpose _ _ _ _
          | async _ _ _ | check _ => simp [h1, pushSimpStmt] at hNil
        have hLoc1 := localTrace_single_setTask (NoFailStep.ret_seq_cons (opEnv := opEnv) hTask)
        have hLoc2 := (ih (sizeOf s) (by simp at hle; omega)).1 te s env (.seq rest env :: k)
          (cs.setTask tid (.running s env (.seq rest env :: k))) tid le_rfl hOk hS
          (setTask_getElem?_self hTask)
        rw [setTask_setTask] at hLoc2
        have hLoc3 := (ih (sizeOf rest) (by simp at hle; omega)).2 te rest env k
          (cs.setTask tid (.returnOk (.seq rest env :: k))) tid le_rfl hOk hR
          (setTask_getElem?_self hTask)
        rw [setTask_setTask] at hLoc3
        exact localTrace_trans (localTrace_trans hLoc1 hLoc2) hLoc3

private theorem drain_empty_stmt {opEnv : OpEnv} {te : TypeEnv} {s : Stmt} {env : Env}
    {k : List KontFrame} {cs : ConcState} {tid : TaskId}
    (hOk : IntBufEnvOk te env) (hNop : simplifyStmt te s = .nop)
    (hTask : cs.tasks[tid.id]? = some (.running s env k)) :
    LocalNoFailTrace opEnv tid cs (cs.setTask tid (.returnOk k)) :=
  (drain_empty_all opEnv (sizeOf s)).1 te s env k cs tid le_rfl hOk hNop hTask

private theorem drain_empty_seq {opEnv : OpEnv} {te : TypeEnv} {ss : List Stmt} {env : Env}
    {k : List KontFrame} {cs : ConcState} {tid : TaskId}
    (hOk : IntBufEnvOk te env) (hNil : simplifyStmtList te ss = [])
    (hTask : cs.tasks[tid.id]? = some (.returnOk (.seq ss env :: k))) :
    LocalNoFailTrace opEnv tid cs (cs.setTask tid (.returnOk k)) :=
  (drain_empty_all opEnv (sizeOf ss)).2 te ss env k cs tid le_rfl hOk hNil hTask

/-- Lemma B1: when `simplifyStmt te s = .block ssOpt`, peel outer empty `letStmt`s silently
    until reaching `.returnOk (.seq ssOrig env :: kOrig')` with `simplifyStmtList te ssOrig = ssOpt`
    and `sizeOf ssOrig < sizeOf s`. -/
private theorem unwrap_stmt_block {opEnv : OpEnv} {te : TypeEnv} {s : Stmt} {env : Env}
    {ssOpt : List Stmt} {kOpt kOrig : List KontFrame} {cs : ConcState} {tid : TaskId}
    (_hOk : IntBufEnvOk te env) (hNoCl : stmtHasNoClosures s = true)
    (hBlk : simplifyStmt te s = .block ssOpt) (hK : SimpKontRel kOpt kOrig)
    (hTask : cs.tasks[tid.id]? = some (.running s env kOrig)) :
    ∃ ssOrig kOrig',
      sizeOf ssOrig < sizeOf s ∧
      LocalNoFailTrace opEnv tid cs (cs.setTask tid (.returnOk (.seq ssOrig env :: kOrig'))) ∧
      simplifyStmtList te ssOrig = ssOpt ∧
      stmtListHasNoClosures ssOrig = true ∧
      SimpKontRel kOpt kOrig' := by
  suffices ∀ n (s : Stmt) (kOrig : List KontFrame) (cs : ConcState),
      sizeOf s ≤ n → stmtHasNoClosures s = true → simplifyStmt te s = .block ssOpt →
      SimpKontRel kOpt kOrig → cs.tasks[tid.id]? = some (.running s env kOrig) →
      ∃ ssOrig kOrig',
        sizeOf ssOrig < sizeOf s ∧
        LocalNoFailTrace opEnv tid cs (cs.setTask tid (.returnOk (.seq ssOrig env :: kOrig'))) ∧
        simplifyStmtList te ssOrig = ssOpt ∧
        stmtListHasNoClosures ssOrig = true ∧
        SimpKontRel kOpt kOrig' from
    this (sizeOf s) s kOrig cs le_rfl hNoCl hBlk hK hTask
  intro n; induction n using Nat.strong_induction_on with
  | ind n ih =>
    intro s kOrig cs hle hNoCl hBlk hK hTask
    cases s with
    | block ss =>
      simp only [simplifyStmt] at hBlk
      have hEq : simplifyStmtList te ss = ssOpt := by
        match hL : simplifyStmtList te ss with
        | [] => simp [hL, blockOf] at hBlk
        | [s1] =>
          simp only [hL, blockOf] at hBlk
          exact absurd hBlk ((simplifyStmtList_no_nop (by rw [hL]; simp)).2 ssOpt)
        | s1 :: s2 :: rest => simp [hL, blockOf] at hBlk; exact hBlk
      exact ⟨ss, kOrig, by simp, localTrace_single_setTask (NoFailStep.step_block hTask), hEq, hNoCl, hK⟩
    | letStmt lets body isCl isCo maxS =>
      simp only [simplifyStmt] at hBlk
      by_cases hDrop : (!isCl && (simplifyExprLets te lets).1.isEmpty) = true
      · simp only [hDrop, ↓reduceIte] at hBlk
        have hEmpty : (simplifyExprLets te lets).1.isEmpty = lets.isEmpty := by
          cases lets with | nil => rfl | cons p _ => rcases p with ⟨_, _⟩; rfl
        simp only [Bool.and_eq_true, Bool.not_eq_true', hEmpty] at hDrop
        have hNil : lets = [] := List.isEmpty_iff.mp hDrop.2
        subst hNil; rcases hDrop with ⟨rfl, _⟩
        simp only [simplifyExprLets, Bool.false_eq_true, ↓reduceIte] at hBlk
        simp only [stmtHasNoClosures, Bool.not_false, Bool.true_and] at hNoCl
        have hStep1 : NoFailStep opEnv tid false cs
            (cs.setTask tid (.running body env (.restoreEnv env :: kOrig))) := by
          have := NoFailStep.step_let (opEnv := opEnv) hTask (env₁ := env) (sh₁ := cs.shared)
            (by simp [evalLetExprBindings])
          simpa [applyLetEnv, ConcState.setTask] using this
        have hLoc1 := localTrace_single_setTask hStep1
        obtain ⟨ssOrig, kOrig', hSz, hLoc2, hEq, hNoCl', hK'⟩ :=
          ih (sizeOf body) (by simp at hle; omega) body (.restoreEnv env :: kOrig)
            (cs.setTask tid (.running body env (.restoreEnv env :: kOrig))) le_rfl hNoCl hBlk
            (.restoreEnv_orig hK) (setTask_getElem?_self hTask)
        rw [setTask_setTask] at hLoc2
        exact ⟨ssOrig, kOrig', by simp; omega, localTrace_trans hLoc1 hLoc2, hEq, hNoCl', hK'⟩
      · simp [hDrop] at hBlk
    | nop | callStmt _ _ _ _ _ | copyStmt _ _ _ _ _ _ | allocate _ _ _ _ _
    | makeBuffer _ _ _ _ _ | cloneBuffer _ _ _ | cropBuffer _ _ _ _ | cropDim _ _ _ _ _
    | sliceBuffer _ _ _ _ | sliceDim _ _ _ _ _ | transpose _ _ _ _ | async _ _ _ =>
      simp [simplifyStmt] at hBlk
    | loop _ _ _ _ _ =>
      simp only [simplifyStmt] at hBlk; split at hBlk <;> cases hBlk
    | check cond =>
      simp only [simplifyStmt] at hBlk
      split at hBlk
      · split at hBlk <;> cases hBlk
      · cases hBlk

/-- Helper: split a non-empty `simplifyStmtList te ss = sOpt :: restOpt` by draining `.nop`
    prefixes and descending through flattened `.block`s until reaching a concrete `sOrig` with
    `simplifyStmt te sOrig = sOpt`. -/
private theorem step_seq_cons_orig {opEnv : OpEnv} {te : TypeEnv} {ss : List Stmt} {env : Env}
    {sOpt : Stmt} {restOpt ss2Opt : List Stmt} {kOpt kOrig : List KontFrame}
    {cs : ConcState} {tid : TaskId}
    (hOk : IntBufEnvOk te env) (hNoCl : stmtListHasNoClosures ss = true)
    (hEq : simplifyStmtList te ss = sOpt :: restOpt)
    (hK : SimpKontRel (.seq ss2Opt env :: kOpt) kOrig)
    (hTask : cs.tasks[tid.id]? = some (.returnOk (.seq ss env :: kOrig))) :
    ∃ sOrig kOrig',
      sizeOf sOrig < sizeOf ss ∧
      LocalNoFailTrace opEnv tid cs (cs.setTask tid (.running sOrig env kOrig')) ∧
      simplifyStmt te sOrig = sOpt ∧
      stmtHasNoClosures sOrig = true ∧
      SimpKontRel (.seq (restOpt ++ ss2Opt) env :: kOpt) kOrig' := by
  suffices ∀ n (ss : List Stmt) (restOpt ss2Opt : List Stmt) (kOrig : List KontFrame) (cs : ConcState),
      sizeOf ss ≤ n → stmtListHasNoClosures ss = true →
      simplifyStmtList te ss = sOpt :: restOpt →
      SimpKontRel (.seq ss2Opt env :: kOpt) kOrig →
      cs.tasks[tid.id]? = some (.returnOk (.seq ss env :: kOrig)) →
      ∃ sOrig kOrig',
        sizeOf sOrig < sizeOf ss ∧
        LocalNoFailTrace opEnv tid cs (cs.setTask tid (.running sOrig env kOrig')) ∧
        simplifyStmt te sOrig = sOpt ∧
        stmtHasNoClosures sOrig = true ∧
        SimpKontRel (.seq (restOpt ++ ss2Opt) env :: kOpt) kOrig' from
    this (sizeOf ss) ss restOpt ss2Opt kOrig cs le_rfl hNoCl hEq hK hTask
  intro n; induction n using Nat.strong_induction_on with
  | ind n ih =>
    intro ss restOpt ss2Opt kOrig cs hle hNoCl hEq hK hTask
    cases ss with
    | nil => simp [simplifyStmtList] at hEq
    | cons s rest =>
      simp only [stmtListHasNoClosures, Bool.and_eq_true] at hNoCl
      simp only [simplifyStmtList] at hEq
      have hLoc1 := localTrace_single_setTask (NoFailStep.ret_seq_cons (opEnv := opEnv) hTask)
      cases hS : simplifyStmt te s with
      | nop =>
        simp only [hS, pushSimpStmt] at hEq
        have hDrain := drain_empty_stmt (opEnv := opEnv) hOk hS
          (setTask_getElem?_self (ts := .running s env (.seq rest env :: kOrig)) hTask)
        rw [setTask_setTask] at hDrain
        obtain ⟨sOrig, kOrig', hSz, hLoc3, hS', hNC', hK'⟩ :=
          ih (sizeOf rest) (by simp at hle; omega) rest restOpt ss2Opt kOrig
            (cs.setTask tid (.returnOk (.seq rest env :: kOrig))) le_rfl hNoCl.2 hEq hK
            (setTask_getElem?_self (ts := .returnOk (.seq rest env :: kOrig)) hTask)
        rw [setTask_setTask] at hLoc3
        exact ⟨sOrig, kOrig', by simp; omega,
          localTrace_trans (localTrace_trans hLoc1 hDrain) hLoc3, hS', hNC', hK'⟩
      | block bs =>
        simp only [hS, pushSimpStmt] at hEq
        have hge := simplifyStmt_block_len_ge_two hS
        cases bs with
        | nil => simp at hge
        | cons b1 brest =>
          simp only [List.cons_append, List.cons.injEq] at hEq
          rcases hEq with ⟨rfl, rfl⟩
          have hKNext : SimpKontRel (.seq (simplifyStmtList te rest ++ ss2Opt) env :: kOpt)
              (.seq rest env :: kOrig) :=
            SimpKontRel.seq_append hOk hNoCl.2 hK
          obtain ⟨ssInner, kInner, hSzInner, hUnwrap, hInnerEq, hInnerNC, hKInner⟩ :=
            unwrap_stmt_block (opEnv := opEnv) hOk hNoCl.1 hS hKNext (setTask_getElem?_self hTask)
          rw [setTask_setTask] at hUnwrap
          obtain ⟨sOrig, kOrig', hSz2, hLoc3, hS', hNC', hK'⟩ :=
            ih (sizeOf ssInner) (by simp at hle; omega) ssInner brest
              (simplifyStmtList te rest ++ ss2Opt) kInner
              (cs.setTask tid (.returnOk (.seq ssInner env :: kInner))) le_rfl hInnerNC
              hInnerEq hKInner (setTask_getElem?_self hTask)
          rw [setTask_setTask] at hLoc3
          rw [← List.append_assoc] at hK'
          exact ⟨sOrig, kOrig', by simp; omega,
            localTrace_trans (localTrace_trans hLoc1 hUnwrap) hLoc3, hS', hNC', hK'⟩
      | callStmt _ _ _ _ _ | copyStmt _ _ _ _ _ _ | letStmt _ _ _ _ _ | loop _ _ _ _ _
      | allocate _ _ _ _ _ | makeBuffer _ _ _ _ _ | cloneBuffer _ _ _ | cropBuffer _ _ _ _
      | cropDim _ _ _ _ _ | sliceBuffer _ _ _ _ | sliceDim _ _ _ _ _ | transpose _ _ _ _
      | async _ _ _ | check _ =>
        simp only [hS, pushSimpStmt, List.cons.injEq] at hEq
        rcases hEq with ⟨rfl, rfl⟩
        exact ⟨s, .seq rest env :: kOrig, by simp; omega, hLoc1, hS, hNoCl.1,
          SimpKontRel.seq_append hOk hNoCl.2 hK⟩

/-- Variant of `step_seq_cons_orig` for singleton block `[sOpt]` without an outer `.seq` frame. -/
private theorem step_singleton_seq_orig {opEnv : OpEnv} {te : TypeEnv} {ss : List Stmt} {env : Env}
    {sOpt : Stmt} {kOpt kOrig : List KontFrame} {cs : ConcState} {tid : TaskId}
    (hOk : IntBufEnvOk te env) (hNoCl : stmtListHasNoClosures ss = true)
    (hEq : simplifyStmtList te ss = [sOpt]) (hK : SimpKontRel kOpt kOrig)
    (hTask : cs.tasks[tid.id]? = some (.returnOk (.seq ss env :: kOrig))) :
    ∃ sOrig kOrig',
      sizeOf sOrig < sizeOf ss ∧
      LocalNoFailTrace opEnv tid cs (cs.setTask tid (.running sOrig env kOrig')) ∧
      simplifyStmt te sOrig = sOpt ∧
      stmtHasNoClosures sOrig = true ∧
      SimpKontRel kOpt kOrig' := by
  suffices ∀ n (ss : List Stmt) (kOrig : List KontFrame) (cs : ConcState),
      sizeOf ss ≤ n → stmtListHasNoClosures ss = true →
      simplifyStmtList te ss = [sOpt] → SimpKontRel kOpt kOrig →
      cs.tasks[tid.id]? = some (.returnOk (.seq ss env :: kOrig)) →
      ∃ sOrig kOrig',
        sizeOf sOrig < sizeOf ss ∧
        LocalNoFailTrace opEnv tid cs (cs.setTask tid (.running sOrig env kOrig')) ∧
        simplifyStmt te sOrig = sOpt ∧
        stmtHasNoClosures sOrig = true ∧
        SimpKontRel kOpt kOrig' from
    this (sizeOf ss) ss kOrig cs le_rfl hNoCl hEq hK hTask
  intro n; induction n using Nat.strong_induction_on with
  | ind n ih =>
    intro ss kOrig cs hle hNoCl hEq hK hTask
    cases ss with
    | nil => simp [simplifyStmtList] at hEq
    | cons s rest =>
      simp only [stmtListHasNoClosures, Bool.and_eq_true] at hNoCl
      simp only [simplifyStmtList] at hEq
      have hLoc1 := localTrace_single_setTask (NoFailStep.ret_seq_cons (opEnv := opEnv) hTask)
      cases hS : simplifyStmt te s with
      | nop =>
        simp only [hS, pushSimpStmt] at hEq
        have hDrain := drain_empty_stmt (opEnv := opEnv) hOk hS
          (setTask_getElem?_self (ts := .running s env (.seq rest env :: kOrig)) hTask)
        rw [setTask_setTask] at hDrain
        obtain ⟨sOrig, kOrig', hSz, hLoc3, hS', hNC', hK'⟩ :=
          ih (sizeOf rest) (by simp at hle; omega) rest kOrig
            (cs.setTask tid (.returnOk (.seq rest env :: kOrig))) le_rfl hNoCl.2 hEq hK
            (setTask_getElem?_self (ts := .returnOk (.seq rest env :: kOrig)) hTask)
        rw [setTask_setTask] at hLoc3
        exact ⟨sOrig, kOrig', by simp; omega,
          localTrace_trans (localTrace_trans hLoc1 hDrain) hLoc3, hS', hNC', hK'⟩
      | block bs =>
        have hge := simplifyStmt_block_len_ge_two hS
        simp only [hS, pushSimpStmt] at hEq
        have hLen : (bs ++ simplifyStmtList te rest).length = 1 := by simp [hEq]
        simp only [List.length_append] at hLen; omega
      | callStmt _ _ _ _ _ | copyStmt _ _ _ _ _ _ | letStmt _ _ _ _ _ | loop _ _ _ _ _
      | allocate _ _ _ _ _ | makeBuffer _ _ _ _ _ | cloneBuffer _ _ _ | cropBuffer _ _ _ _
      | cropDim _ _ _ _ _ | sliceBuffer _ _ _ _ | sliceDim _ _ _ _ _ | transpose _ _ _ _
      | async _ _ _ | check _ =>
        simp only [hS, pushSimpStmt, List.cons.injEq] at hEq
        rcases hEq with ⟨rfl, hRestNil⟩
        exact ⟨s, .seq rest env :: kOrig, by simp; omega, hLoc1, hS, hNoCl.1,
          SimpKontRel.seq_empty_orig hOk hNoCl.2 hRestNil hK⟩

/-- Whether `s` is NOT an eliminated empty `letStmt` and NOT a `.block`. -/
private def isDirectSimpStmt (te : TypeEnv) : Stmt → Prop
  | .block _ => False
  | .letStmt lets _ isCl _ _ => !(!isCl && (simplifyExprLets te lets).1.isEmpty)
  | _ => True

/-- Lemma B2: when `simplifyStmt te s = sOpt` with `sOpt ≠ .nop` and `∀ bs, sOpt ≠ .block bs`,
    peel outer dropped empty `letStmt`s and singleton `.block`s silently until reaching a direct
    statement `sOrig` whose top-level constructor matches `sOpt`. -/
private theorem unwrap_stmt_direct {opEnv : OpEnv} {te : TypeEnv} {s sOpt : Stmt} {env : Env}
    {kOpt kOrig : List KontFrame} {cs : ConcState} {tid : TaskId}
    (hOk : IntBufEnvOk te env) (hNoCl : stmtHasNoClosures s = true)
    (hEq : simplifyStmt te s = sOpt) (hNotNop : sOpt ≠ .nop) (hNotBlk : ∀ bs, sOpt ≠ .block bs)
    (hK : SimpKontRel kOpt kOrig) (hTask : cs.tasks[tid.id]? = some (.running s env kOrig)) :
    ∃ sOrig kOrig',
      LocalNoFailTrace opEnv tid cs (cs.setTask tid (.running sOrig env kOrig')) ∧
      isDirectSimpStmt te sOrig ∧
      simplifyStmt te sOrig = sOpt ∧
      stmtHasNoClosures sOrig = true ∧
      SimpKontRel kOpt kOrig' := by
  suffices ∀ n (s : Stmt) (kOrig : List KontFrame) (cs : ConcState),
      sizeOf s ≤ n → stmtHasNoClosures s = true → simplifyStmt te s = sOpt →
      SimpKontRel kOpt kOrig → cs.tasks[tid.id]? = some (.running s env kOrig) →
      ∃ sOrig kOrig',
        LocalNoFailTrace opEnv tid cs (cs.setTask tid (.running sOrig env kOrig')) ∧
        isDirectSimpStmt te sOrig ∧
        simplifyStmt te sOrig = sOpt ∧
        stmtHasNoClosures sOrig = true ∧
        SimpKontRel kOpt kOrig' from
    this (sizeOf s) s kOrig cs le_rfl hNoCl hEq hK hTask
  intro n; induction n using Nat.strong_induction_on with
  | ind n ih =>
    intro s kOrig cs hle hNoCl hEq hK hTask
    cases s with
    | block ss =>
      simp only [simplifyStmt] at hEq
      match hL : simplifyStmtList te ss with
      | [] => simp [hL, blockOf] at hEq; exact absurd hEq.symm hNotNop
      | [s1] =>
        simp only [hL, blockOf] at hEq; subst hEq
        have hStep1 := localTrace_single_setTask (NoFailStep.step_block (opEnv := opEnv) hTask)
        obtain ⟨sMid, kMid, hSz, hLoc2, hSMid, hNCMid, hKMid⟩ :=
          step_singleton_seq_orig (opEnv := opEnv) hOk hNoCl hL hK (setTask_getElem?_self hTask)
        rw [setTask_setTask] at hLoc2
        obtain ⟨sOrig, kOrig', hLoc3, hDir, hS', hNC', hK'⟩ :=
          ih (sizeOf sMid) (by simp at hle; omega) sMid kMid
            (cs.setTask tid (.running sMid env kMid)) le_rfl hNCMid hSMid hKMid
            (setTask_getElem?_self hTask)
        rw [setTask_setTask] at hLoc3
        exact ⟨sOrig, kOrig', localTrace_trans (localTrace_trans hStep1 hLoc2) hLoc3, hDir, hS', hNC', hK'⟩
      | s1 :: s2 :: rest =>
        simp only [hL, blockOf] at hEq; exact absurd hEq.symm (hNotBlk _)
    | letStmt lets body isCl isCo maxS =>
      simp only [simplifyStmt] at hEq
      by_cases hDrop : (!isCl && (simplifyExprLets te lets).1.isEmpty) = true
      · simp only [hDrop, ↓reduceIte] at hEq
        have hEmpty : (simplifyExprLets te lets).1.isEmpty = lets.isEmpty := by
          cases lets with | nil => rfl | cons p _ => rcases p with ⟨_, _⟩; rfl
        simp only [Bool.and_eq_true, Bool.not_eq_true', hEmpty] at hDrop
        have hNil : lets = [] := List.isEmpty_iff.mp hDrop.2
        subst hNil; rcases hDrop with ⟨rfl, _⟩
        simp only [simplifyExprLets, Bool.false_eq_true, ↓reduceIte] at hEq
        simp only [stmtHasNoClosures, Bool.not_false, Bool.true_and] at hNoCl
        have hStep1 : NoFailStep opEnv tid false cs
            (cs.setTask tid (.running body env (.restoreEnv env :: kOrig))) := by
          have := NoFailStep.step_let (opEnv := opEnv) hTask (env₁ := env) (sh₁ := cs.shared)
            (by simp [evalLetExprBindings])
          simpa [applyLetEnv, ConcState.setTask] using this
        have hLoc1 := localTrace_single_setTask hStep1
        obtain ⟨sOrig, kOrig', hLoc2, hDir, hS', hNC', hK'⟩ :=
          ih (sizeOf body) (by simp at hle; omega) body (.restoreEnv env :: kOrig)
            (cs.setTask tid (.running body env (.restoreEnv env :: kOrig))) le_rfl hNoCl hEq
            (.restoreEnv_orig hK) (setTask_getElem?_self hTask)
        rw [setTask_setTask] at hLoc2
        exact ⟨sOrig, kOrig', localTrace_trans hLoc1 hLoc2, hDir, hS', hNC', hK'⟩
      · refine ⟨.letStmt lets body isCl isCo maxS, kOrig, localTrace_refl_setTask opEnv hTask,
          by simp [isDirectSimpStmt, hDrop], by simpa [simplifyStmt] using hEq, hNoCl, hK⟩
    | nop => exact ⟨.nop, kOrig, localTrace_refl_setTask opEnv hTask, trivial, hEq, hNoCl, hK⟩
    | callStmt _ _ _ _ _ => exact ⟨_, kOrig, localTrace_refl_setTask opEnv hTask, trivial, hEq, hNoCl, hK⟩
    | copyStmt _ _ _ _ _ _ => exact ⟨_, kOrig, localTrace_refl_setTask opEnv hTask, trivial, hEq, hNoCl, hK⟩
    | loop _ _ _ _ _ => exact ⟨_, kOrig, localTrace_refl_setTask opEnv hTask, trivial, hEq, hNoCl, hK⟩
    | allocate _ _ _ _ _ => exact ⟨_, kOrig, localTrace_refl_setTask opEnv hTask, trivial, hEq, hNoCl, hK⟩
    | makeBuffer _ _ _ _ _ => exact ⟨_, kOrig, localTrace_refl_setTask opEnv hTask, trivial, hEq, hNoCl, hK⟩
    | cloneBuffer _ _ _ => exact ⟨_, kOrig, localTrace_refl_setTask opEnv hTask, trivial, hEq, hNoCl, hK⟩
    | cropBuffer _ _ _ _ => exact ⟨_, kOrig, localTrace_refl_setTask opEnv hTask, trivial, hEq, hNoCl, hK⟩
    | cropDim _ _ _ _ _ => exact ⟨_, kOrig, localTrace_refl_setTask opEnv hTask, trivial, hEq, hNoCl, hK⟩
    | sliceBuffer _ _ _ _ => exact ⟨_, kOrig, localTrace_refl_setTask opEnv hTask, trivial, hEq, hNoCl, hK⟩
    | sliceDim _ _ _ _ _ => exact ⟨_, kOrig, localTrace_refl_setTask opEnv hTask, trivial, hEq, hNoCl, hK⟩
    | transpose _ _ _ _ => exact ⟨_, kOrig, localTrace_refl_setTask opEnv hTask, trivial, hEq, hNoCl, hK⟩
    | async _ _ _ => exact ⟨_, kOrig, localTrace_refl_setTask opEnv hTask, trivial, hEq, hNoCl, hK⟩
    | check _ => exact ⟨_, kOrig, localTrace_refl_setTask opEnv hTask, trivial, hEq, hNoCl, hK⟩

/-! ### Section 4: Continuation-Head Drain & Single-Step Simulation -/

private def KontHeadShape (kOpt kOrig' : List KontFrame) : Prop :=
  match kOpt with
  | [] => kOrig' = []
  | .restoreEnv saved :: restOpt =>
    ∃ restOrig, kOrig' = .restoreEnv saved :: restOrig ∧ SimpKontRel restOpt restOrig
  | .freeOnExit id saved :: restOpt =>
    ∃ restOrig, kOrig' = .freeOnExit id saved :: restOrig ∧ SimpKontRel restOpt restOrig
  | .loopNext sym iters bodyOpt saved :: restOpt =>
    ∃ te bodyOrig restOrig, kOrig' = .loopNext sym iters bodyOrig saved :: restOrig ∧
      IntBufEnvOk te saved ∧ stmtHasNoClosures bodyOrig = true ∧
      bodyOpt = simplifyStmt (te.bindInt sym) bodyOrig ∧ SimpKontRel restOpt restOrig
  | .joinLoop children saved :: restOpt =>
    ∃ restOrig, kOrig' = .joinLoop children saved :: restOrig ∧ SimpKontRel restOpt restOrig
  | .seq _ _ :: _ => True
  | .joinAsync _ _ :: _ => False

/-- Drain trailing `seq_empty_orig` and `restoreEnv_orig` wrapper frames from `kOrig`. -/
private theorem drain_orig_wrappers {opEnv : OpEnv} {kOpt kOrig : List KontFrame}
    {cs : ConcState} {tid : TaskId} (hK : SimpKontRel kOpt kOrig)
    (hTask : cs.tasks[tid.id]? = some (.returnOk kOrig)) :
    ∃ kOrig', LocalNoFailTrace opEnv tid cs (cs.setTask tid (.returnOk kOrig')) ∧
      SimpKontRel kOpt kOrig' ∧ KontHeadShape kOpt kOrig' := by
  induction hK generalizing cs with
  | nil => exact ⟨[], localTrace_refl_setTask opEnv hTask, .nil, rfl⟩
  | seq_nil_opt hK' => exact ⟨_, localTrace_refl_setTask opEnv hTask, .seq_nil_opt hK', trivial⟩
  | seq_append hOk hNC hK' => exact ⟨_, localTrace_refl_setTask opEnv hTask, .seq_append hOk hNC hK', trivial⟩
  | seq_empty_orig hOk hNC hNil hK' ih =>
    have hD := drain_empty_seq (opEnv := opEnv) hOk hNil hTask
    obtain ⟨kOrig', hLoc2, hK2, hShape⟩ := ih (setTask_getElem?_self hTask)
    rw [setTask_setTask] at hLoc2
    exact ⟨kOrig', localTrace_trans hD hLoc2, hK2, hShape⟩
  | restoreEnv_both hK' => exact ⟨_, localTrace_refl_setTask opEnv hTask, .restoreEnv_both hK', ⟨_, rfl, hK'⟩⟩
  | restoreEnv_orig hK' ih =>
    have hD := localTrace_single_setTask (NoFailStep.ret_restoreEnv (opEnv := opEnv) hTask)
    obtain ⟨kOrig', hLoc2, hK2, hShape⟩ := ih (setTask_getElem?_self hTask)
    rw [setTask_setTask] at hLoc2
    exact ⟨kOrig', localTrace_trans hD hLoc2, hK2, hShape⟩
  | freeOnExit hK' => exact ⟨_, localTrace_refl_setTask opEnv hTask, .freeOnExit hK', ⟨_, rfl, hK'⟩⟩
  | loopNext hOk hNC hK' =>
    exact ⟨_, localTrace_refl_setTask opEnv hTask, .loopNext hOk hNC hK', ⟨_, _, _, rfl, hOk, hNC, rfl, hK'⟩⟩
  | joinLoop hK' => exact ⟨_, localTrace_refl_setTask opEnv hTask, .joinLoop hK', ⟨_, rfl, hK'⟩⟩

/-- Drain a `.seq [] env :: kOpt` frame on the original side. -/
private theorem drain_seq_nil_kont {opEnv : OpEnv} {env : Env} {kOpt kOrig : List KontFrame}
    {cs : ConcState} {tid : TaskId} (hK : SimpKontRel (.seq [] env :: kOpt) kOrig)
    (hTask : cs.tasks[tid.id]? = some (.returnOk kOrig)) :
    ∃ kOrig', LocalNoFailTrace opEnv tid cs (cs.setTask tid (.returnOk kOrig')) ∧
      SimpKontRel kOpt kOrig' := by
  generalize hEq : (KontFrame.seq [] env :: kOpt) = kA at hK
  induction hK generalizing cs with
  | nil | restoreEnv_both _ | freeOnExit _ | loopNext _ _ _ | joinLoop _ => cases hEq
  | seq_nil_opt hK' =>
    injection hEq with _ hR; subst hR
    have hSelf : cs = cs.setTask tid (.returnOk _) :=
      (localTrace_eq_setTask (localTrace_refl opEnv tid cs) hTask)
    refine ⟨_, ?_, hK'⟩
    rw [← hSelf]; exact localTrace_refl opEnv tid cs
  | seq_append hOk _ hK' ih =>
    injection hEq with hF hR; injection hF with hNil hEnv; subst hEnv; subst hR
    have hApp := List.append_eq_nil_iff.mp hNil.symm
    have hD1 := drain_empty_seq (opEnv := opEnv) hOk hApp.1 hTask
    obtain ⟨kOrig', hD2, hK2⟩ := ih (setTask_getElem?_self (ts := .returnOk _) hTask) (by rw [hApp.2])
    rw [setTask_setTask] at hD2
    exact ⟨kOrig', localTrace_trans hD1 hD2, hK2⟩
  | seq_empty_orig hOk _ hNil _ ih =>
    have hD1 := drain_empty_seq (opEnv := opEnv) hOk hNil hTask
    obtain ⟨kOrig', hD2, hK2⟩ := ih (setTask_getElem?_self (ts := .returnOk _) hTask) hEq
    rw [setTask_setTask] at hD2
    exact ⟨kOrig', localTrace_trans hD1 hD2, hK2⟩
  | restoreEnv_orig _ ih =>
    have hD1 := localTrace_single_setTask (NoFailStep.ret_restoreEnv (opEnv := opEnv) hTask)
    obtain ⟨kOrig', hD2, hK2⟩ := ih (setTask_getElem?_self (ts := .returnOk _) hTask) hEq
    rw [setTask_setTask] at hD2
    exact ⟨kOrig', localTrace_trans hD1 hD2, hK2⟩

/-- Step a `.seq (sOpt :: restOpt) env :: kOpt` frame on the original side to `.running sOrig env kOrig'`. -/
private theorem step_seq_cons_kont {opEnv : OpEnv} {sOpt : Stmt} {restOpt : List Stmt} {env : Env}
    {kOpt kOrig : List KontFrame} {cs : ConcState} {tid : TaskId}
    (hK : SimpKontRel (.seq (sOpt :: restOpt) env :: kOpt) kOrig)
    (hTask : cs.tasks[tid.id]? = some (.returnOk kOrig)) :
    ∃ te sOrig kOrig',
      LocalNoFailTrace opEnv tid cs (cs.setTask tid (.running sOrig env kOrig')) ∧
      IntBufEnvOk te env ∧
      stmtHasNoClosures sOrig = true ∧
      simplifyStmt te sOrig = sOpt ∧
      SimpKontRel (.seq restOpt env :: kOpt) kOrig' := by
  generalize hEq : (KontFrame.seq (sOpt :: restOpt) env :: kOpt) = kA at hK
  induction hK generalizing cs sOpt restOpt with
  | nil | seq_nil_opt _ | restoreEnv_both _ | freeOnExit _ | loopNext _ _ _ | joinLoop _ => cases hEq
  | seq_append hOk hNC hK' ih =>
    rename_i te _ ss1Orig ss2Opt _ kOrigRest
    injection hEq with hF hR; injection hF with hApp hEnv; subst hEnv; subst hR
    cases hL1 : simplifyStmtList te ss1Orig with
    | nil =>
      rw [hL1, List.nil_append] at hApp
      have hD1 := drain_empty_seq (opEnv := opEnv) hOk hL1 hTask
      obtain ⟨te', sOrig, kOrig', hD2, hOk', hNC', hS', hK2⟩ :=
        ih (setTask_getElem?_self (ts := .returnOk kOrigRest) hTask) (by rw [hApp])
      rw [setTask_setTask] at hD2
      exact ⟨te', sOrig, kOrig', localTrace_trans hD1 hD2, hOk', hNC', hS', hK2⟩
    | cons b1 brest =>
      rw [hL1, List.cons_append] at hApp
      injection hApp with hHead hTail; subst hHead; subst hTail
      obtain ⟨sOrig, kOrig', _, hD, hS', hNC', hK2⟩ :=
        step_seq_cons_orig (opEnv := opEnv) hOk hNC hL1 hK' hTask
      exact ⟨te, sOrig, kOrig', hD, hOk, hNC', hS', hK2⟩
  | seq_empty_orig hOk _ hNil _ ih =>
    have hD1 := drain_empty_seq (opEnv := opEnv) hOk hNil hTask
    obtain ⟨te', sOrig, kOrig', hD2, hOk', hNC', hS', hK2⟩ :=
      ih (setTask_getElem?_self (ts := .returnOk _) hTask) hEq
    rw [setTask_setTask] at hD2
    exact ⟨te', sOrig, kOrig', localTrace_trans hD1 hD2, hOk', hNC', hS', hK2⟩
  | restoreEnv_orig _ ih =>
    have hD1 := localTrace_single_setTask (NoFailStep.ret_restoreEnv (opEnv := opEnv) hTask)
    obtain ⟨te', sOrig, kOrig', hD2, hOk', hNC', hS', hK2⟩ :=
      ih (setTask_getElem?_self (ts := .returnOk _) hTask) hEq
    rw [setTask_setTask] at hD2
    exact ⟨te', sOrig, kOrig', localTrace_trans hD1 hD2, hOk', hNC', hS', hK2⟩

private theorem simpStateRel_of_localTrace_orig {opEnv : OpEnv} {tid : TaskId}
    {csOpt csOrig csOrig' : ConcState} {tsOpt tsOrig' : TaskStatus}
    (hRel : SimpStateRel csOpt csOrig)
    (hLoc : LocalNoFailTrace opEnv tid csOrig csOrig')
    (hAtOpt : csOpt.tasks[tid.id]? = some tsOpt)
    (hAtOrig : csOrig'.tasks[tid.id]? = some tsOrig')
    (hT : SimpTaskRel tsOpt tsOrig') :
    SimpStateRel csOpt csOrig' := by
  rcases hLoc with ⟨_, _, hsh, hlen, ho⟩
  refine ⟨hRel.shared_eq.trans hsh.symm, hRel.len_eq.trans hlen.symm, ?_⟩
  intro i a b ha hb
  by_cases hEq : i = tid.id
  · subst hEq
    rw [hAtOpt] at ha; injection ha with ha; subst ha
    rw [hAtOrig] at hb; injection hb with hb; subst hb
    exact hT
  · rw [ho i hEq] at hb
    exact hRel.tasks_rel i a b ha hb

private theorem simpStateRel_spawnParallelLoop {csOpt csOrig : ConcState} {sh₃ : RuntimeState}
    {tid : TaskId} {te : TypeEnv} {env : Env} {kOpt kOrig : List KontFrame}
    {sym : Var} {body : Stmt} {iters : List Int}
    (hRel : SimpStateRel csOpt csOrig) (hOk : IntBufEnvOk te env)
    (hNC : stmtHasNoClosures body = true) (hK : SimpKontRel kOpt kOrig) :
    SimpStateRel
      (spawnParallelLoop csOpt sh₃ tid env kOpt sym (simplifyStmt (te.bindInt sym) body) iters)
      (spawnParallelLoop csOrig sh₃ tid env kOrig sym body iters) := by
  have hNC' := simplifyStmt_hasNoClosures (te.bindInt sym) hNC
  unfold spawnParallelLoop
  rw [initWorkerTask_of_noClosures hNC', initWorkerTask_of_noClosures hNC]
  simp only [ConcState.spawnTasks, hRel.len_eq, List.length_map]
  set childIds := (List.range iters.length).map fun k => (⟨csOrig.tasks.length + k⟩ : TaskId)
  set wOpt := iters.map fun i => TaskStatus.running (simplifyStmt (te.bindInt sym) body) (env.set sym (.int i)) []
  set wOrig := iters.map fun i => TaskStatus.running body (env.set sym (.int i)) []
  have hAppRel : SimpStateRel { shared := sh₃, tasks := csOpt.tasks ++ wOpt }
      { shared := sh₃, tasks := csOrig.tasks ++ wOrig } := by
    have hLen := hRel.len_eq
    refine ⟨rfl, by simp [hLen, wOpt, wOrig], ?_⟩
    intro i a b ha hb
    by_cases hi : i < csOpt.tasks.length
    · have hi2 : i < csOrig.tasks.length := by omega
      rw [List.getElem?_append_left hi] at ha
      rw [List.getElem?_append_left hi2] at hb
      exact hRel.tasks_rel i a b ha hb
    · have hi2 : ¬ (i < csOrig.tasks.length) := by omega
      rw [List.getElem?_append_right (by omega)] at ha
      rw [List.getElem?_append_right (by omega)] at hb
      rw [hLen] at ha
      simp only [wOpt, wOrig, List.getElem?_map] at ha hb
      cases hIt : iters[i - csOrig.tasks.length]? with
      | none => simp [hIt] at ha
      | some iv =>
        simp only [hIt, Option.map_some, Option.some.injEq] at ha hb
        subst ha; subst hb
        exact SimpTaskRel.running (intBufEnvOk_bindInt hOk sym iv) hNC SimpKontRel.nil
  exact simpStateRel_setTask_sameShared hAppRel tid (SimpTaskRel.returnOk (SimpKontRel.joinLoop hK))

private theorem simplifyIntExpr_eval_eq {te : TypeEnv} {env : Env} (hOk : IntBufEnvOk te env)
    {fnEnv : PureExprEnv} {td : TaskId → Bool} {st : RuntimeState} {e : Expr} :
    evalIntExpr fnEnv td env st (simplifyExpr te e) = evalIntExpr fnEnv td env st e := by
  simp [evalIntExpr, simplifyExpr_evalExpr_eq hOk]

section SimpRunningDirect
variable {opEnv : OpEnv} {tid : TaskId} {isPar : Bool}
  {csOpt csOpt' csOrig : ConcState} {te : TypeEnv} {env : Env}
  {kOpt kOrig : List KontFrame}
  (hRel : SimpStateRel csOpt csOrig) (hOk : IntBufEnvOk te env) (hK : SimpKontRel kOpt kOrig)
  (hStep : NoFailStep opEnv tid isPar csOpt csOpt')
include hRel hOk hK hStep

private theorem simpStep_running_loop {sym : Var} {mw : Expr} {bounds : IntervalExpr}
    {step? : Option Expr} {body : Stmt} (hNC : stmtHasNoClosures body = true)
    (hOpt : csOpt.tasks[tid.id]? = some (.running (simplifyStmt te (.loop sym mw bounds step? body)) env kOpt))
    (hOrig : csOrig.tasks[tid.id]? = some (.running (.loop sym mw bounds step? body) env kOrig)) :
    ∃ steps csOrig', NoFailTrace opEnv steps csOrig csOrig' ∧ SimpStateRel csOpt' csOrig' := by
  have hDone := simpStateRel_isTaskDone hRel; have hSh := hRel.shared_eq
  simp only [simplifyStmt] at hOpt
  by_cases hE : isEmptyConstLoop (simplifyExpr te mw) (simplifyIntervalExpr te bounds) (simplifyOptExpr te step?) = true
  · simp only [hE, ↓reduceIte] at hOpt
    cases hStep with
    | step_nop hAt =>
      rw [hOpt] at hAt; cases hAt
      rcases drain_empty_stmt (opEnv := opEnv) hOk (by simp [simplifyStmt, hE]) hOrig with ⟨steps, hTr, _, _, _⟩
      exact ⟨steps, _, hTr, simpStateRel_setTask_sameShared hRel tid (.returnOk hK)⟩
    | _ => simp_all
  · simp only [hE, Bool.false_eq_true, ↓reduceIte] at hOpt
    cases hStep with
    | step_loop_serial hAt h1 h2 h3 h4 =>
      rw [hOpt] at hAt; cases hAt
      rw [hDone, hSh, simplifyIntExpr_eval_eq hOk] at h1
      rw [hDone, simplifyIntervalExpr_eval_eq hOk] at h2; rw [hDone, simplifyOptExpr_eval_eq hOk] at h3
      exact ⟨[(tid, false)], _, .single (NoFailStep.step_loop_serial hOrig h1 h2 h3 h4),
        simpStateRel_setTask hRel tid (.returnOk (.loopNext hOk hNC hK))⟩
    | step_loop_parallel hAt h1 h2 h3 h4 h5 h6 =>
      rw [hOpt] at hAt; cases hAt
      rw [hDone, hSh, simplifyIntExpr_eval_eq hOk] at h1
      rw [hDone, simplifyIntervalExpr_eval_eq hOk] at h2; rw [hDone, simplifyOptExpr_eval_eq hOk] at h3
      exact ⟨[(tid, true)], _, .single (NoFailStep.step_loop_parallel hOrig h1 h2 h3 h4 h5 h6),
        simpStateRel_spawnParallelLoop hRel hOk hNC hK⟩
    | _ => simp_all

private theorem simpStep_running_makeBuffer {sym : Var} {base? elemSize? : Option Expr}
    {dims : List DimExpr} {body : Stmt} (hNC : stmtHasNoClosures body = true)
    (hOpt : csOpt.tasks[tid.id]? = some (.running (simplifyStmt te (.makeBuffer sym base? elemSize? dims body)) env kOpt))
    (hOrig : csOrig.tasks[tid.id]? = some (.running (.makeBuffer sym base? elemSize? dims body) env kOrig)) :
    ∃ steps csOrig', NoFailTrace opEnv steps csOrig csOrig' ∧ SimpStateRel csOpt' csOrig' := by
  have hDone := simpStateRel_isTaskDone hRel
  simp only [simplifyStmt] at hOpt
  cases hStep with
  | step_makeBuffer_ok hAt h1 h2 h3 h4 h5 =>
    rw [hOpt] at hAt; cases hAt
    rw [hDone, hRel.shared_eq, simplifyOptExpr_eval_eq hOk] at h1
    rw [hDone, simplifyDimExprs_eval_eq hOk] at h3
    exact ⟨[(tid, false)], _, .single (NoFailStep.step_makeBuffer_ok hOrig h1
      (by cases base? with
        | none => exact h2
        | some be => rcases h2 with ⟨bv, hbv, hEqB⟩; rw [hDone, simplifyExpr_evalExpr_eq hOk] at hbv; exact ⟨bv, hbv, hEqB⟩)
      h3 h4 h5),
      simpStateRel_setTask hRel tid (.running (intBufEnvOk_bindBuf hOk sym _) hNC (.restoreEnv_both hK))⟩
  | _ => simp_all

private theorem simpStep_running_check {cond : Expr}
    (hOpt : csOpt.tasks[tid.id]? = some (.running (simplifyStmt te (.check cond)) env kOpt))
    (hOrig : csOrig.tasks[tid.id]? = some (.running (.check cond) env kOrig)) :
    ∃ steps csOrig', NoFailTrace opEnv steps csOrig csOrig' ∧ SimpStateRel csOpt' csOrig' := by
  have hPass : ∀ e', evalExpr opEnv.exprFns csOrig.isTaskDone env csOrig.shared e' =
      evalExpr opEnv.exprFns csOrig.isTaskDone env csOrig.shared cond →
      csOpt.tasks[tid.id]? = some (.running (.check e') env kOpt) →
      ∃ steps csOrig', NoFailTrace opEnv steps csOrig csOrig' ∧ SimpStateRel csOpt' csOrig' := by
    intro e' hEv hAtOpt; clear hOpt
    cases hStep with
    | step_check_pass hAt h1 h2 =>
      rw [hAtOpt] at hAt; cases hAt
      rw [simpStateRel_isTaskDone hRel, hRel.shared_eq, hEv] at h1
      exact ⟨[(tid, false)], _, .single (NoFailStep.step_check_pass hOrig h1 h2),
        simpStateRel_setTask hRel tid (.returnOk hK)⟩
    | _ => simp_all
  simp only [simplifyStmt] at hOpt
  cases hC : simplifyExpr te cond with
  | const c =>
    rw [hC] at hOpt
    by_cases hNz : (c != 0) = true
    · simp only [hNz, ↓reduceIte] at hOpt
      cases hStep with
      | step_nop hAt =>
        rw [hOpt] at hAt; cases hAt
        rcases drain_empty_stmt (opEnv := opEnv) hOk (by simp [simplifyStmt, hC, hNz]) hOrig with ⟨steps, hTr, _, _, _⟩
        exact ⟨steps, _, hTr, simpStateRel_setTask_sameShared hRel tid (.returnOk hK)⟩
      | _ => simp_all
    · simp only [hNz, Bool.false_eq_true, ↓reduceIte] at hOpt
      exact hPass _ (by rw [← hC, simplifyExpr_evalExpr_eq hOk]) hOpt
  | var _ | bufField _ _ | constBuf _ | letE _ _ | binOp _ _ _ | not _
  | select _ _ _ | intrinsic _ _ | call _ _ =>
    rw [hC] at hOpt; dsimp only at hOpt
    exact hPass _ (by rw [← hC, simplifyExpr_evalExpr_eq hOk]) hOpt

end SimpRunningDirect

private theorem simpStep_running_direct {opEnv : OpEnv} {tid : TaskId} {isPar : Bool}
    {csOpt csOpt' csOrig : ConcState} {te : TypeEnv} {sOrig sOpt : Stmt} {env : Env}
    {kOpt kOrig : List KontFrame}
    (hRel : SimpStateRel csOpt csOrig) (hOk : IntBufEnvOk te env)
    (hNC : stmtHasNoClosures sOrig = true) (hDir : isDirectSimpStmt te sOrig)
    (hEq : simplifyStmt te sOrig = sOpt) (hK : SimpKontRel kOpt kOrig)
    (hOpt : csOpt.tasks[tid.id]? = some (.running sOpt env kOpt))
    (hOrig : csOrig.tasks[tid.id]? = some (.running sOrig env kOrig))
    (hStep : NoFailStep opEnv tid isPar csOpt csOpt') :
    ∃ steps csOrig', NoFailTrace opEnv steps csOrig csOrig' ∧ SimpStateRel csOpt' csOrig' := by
  subst hEq
  have hDone := simpStateRel_isTaskDone hRel
  have hSh := hRel.shared_eq
  cases sOrig with
  | block _ => exact False.elim hDir
  | nop =>
    simp only [simplifyStmt] at hOpt
    cases hStep with
    | step_nop hAt =>
      rw [hOpt] at hAt; cases hAt
      exact ⟨[(tid, false)], csOrig.setTask tid (.returnOk kOrig),
        .single (NoFailStep.step_nop hOrig), simpStateRel_setTask_sameShared hRel tid (.returnOk hK)⟩
    | _ => simp_all
  | callStmt opId inSyms outSyms sc attrs =>
    simp only [simplifyStmt] at hOpt
    cases hStep with
    | step_call_ok hAt h1 h2 h3 h4 h5 =>
      rw [hOpt] at hAt; cases hAt
      rw [hDone, hSh, simplifyExprList_eval_eq hOk] at h3
      exact ⟨[(tid, false)], _, .single (NoFailStep.step_call_ok hOrig h1 h2 h3 h4 h5),
        simpStateRel_setTask hRel tid (.returnOk hK)⟩
    | _ => simp_all
  | copyStmt cid src srcX dst dstX pad? =>
    simp only [simplifyStmt] at hOpt
    cases hStep with
    | step_copy hAt h1 h2 h3 h4 =>
      rw [hOpt] at hAt; cases hAt
      rw [hDone, hSh, simplifyExprList_execCopyStmt_eq hOk] at h4
      exact ⟨[(tid, false)], _, .single (NoFailStep.step_copy hOrig h1 h2 h3 h4),
        simpStateRel_setTask hRel tid (.returnOk hK)⟩
    | _ => simp_all
  | letStmt lets body isCl isCo maxS =>
    simp only [isDirectSimpStmt, Bool.not_eq_true'] at hDir
    simp only [simplifyStmt, hDir, Bool.false_eq_true, ↓reduceIte] at hOpt
    cases hStep with
    | step_let hAt hL =>
      rw [hOpt] at hAt; cases hAt
      simp only [stmtHasNoClosures, Bool.and_eq_true, Bool.not_eq_true'] at hNC
      rcases hNC with ⟨rfl, hNCB⟩
      rw [hDone, hSh, simplifyExprLets_eval_eq hOk] at hL
      have hOk' := simplifyExprLets_intBufEnvOk hOk hL
      refine ⟨[(tid, false)], _, .single (NoFailStep.step_let hOrig hL), ?_⟩
      simp only [applyLetEnv, Bool.false_eq_true, ↓reduceIte]
      exact simpStateRel_setTask hRel tid (.running hOk' hNCB (.restoreEnv_both hK))
    | _ => simp_all
  | loop sym mw bounds step? body =>
    simp only [stmtHasNoClosures] at hNC
    exact simpStep_running_loop hRel hOk hK hStep hNC hOpt hOrig
  | allocate sym storage elemSize dims body =>
    simp only [simplifyStmt] at hOpt; simp only [stmtHasNoClosures] at hNC
    cases hStep with
    | step_allocate_ok hAt h1 h2 h3 h4 h5 =>
      rw [hOpt] at hAt; cases hAt
      rw [hDone, hSh, simplifyIntExpr_eval_eq hOk] at h1
      rw [hDone, simplifyDimExprs_eval_eq hOk] at h2
      exact ⟨[(tid, false)], _, .single (NoFailStep.step_allocate_ok hOrig h1 h2 h3 h4 h5),
        simpStateRel_setTask hRel tid (.running (intBufEnvOk_bindBuf hOk sym _) hNC (.freeOnExit hK))⟩
    | _ => simp_all
  | makeBuffer sym base? elemSize? dims body =>
    simp only [stmtHasNoClosures] at hNC
    exact simpStep_running_makeBuffer hRel hOk hK hStep hNC hOpt hOrig
  | cloneBuffer sym src body =>
    simp only [simplifyStmt] at hOpt
    cases hStep with
    | step_cloneBuffer hAt h1 =>
      rw [hOpt] at hAt; cases hAt
      exact ⟨[(tid, false)], _, .single (NoFailStep.step_cloneBuffer hOrig h1),
        simpStateRel_setTask_sameShared hRel tid (.running (intBufEnvOk_bindBuf hOk sym _) hNC (.restoreEnv_both hK))⟩
    | _ => simp_all
  | cropBuffer sym src bounds body =>
    simp only [simplifyStmt] at hOpt; simp only [stmtHasNoClosures] at hNC
    cases hStep with
    | step_cropBuffer hAt h1 h2 =>
      rw [hOpt] at hAt; cases hAt
      rw [hDone, hSh, simplifyOptIntervalList_eval_eq hOk] at h2
      exact ⟨[(tid, false)], _, .single (NoFailStep.step_cropBuffer hOrig h1 h2),
        simpStateRel_setTask hRel tid (.running (intBufEnvOk_bindBuf hOk sym _) hNC (.restoreEnv_both hK))⟩
    | _ => simp_all
  | cropDim sym src dim bounds body =>
    simp only [simplifyStmt] at hOpt; simp only [stmtHasNoClosures] at hNC
    cases hStep with
    | step_cropDim hAt h1 h2 =>
      rw [hOpt] at hAt; cases hAt
      rw [hDone, hSh, simplifyIntervalExpr_evalWithDefault_eq hOk] at h2
      exact ⟨[(tid, false)], _, .single (NoFailStep.step_cropDim hOrig h1 h2),
        simpStateRel_setTask hRel tid (.running (intBufEnvOk_bindBuf hOk sym _) hNC (.restoreEnv_both hK))⟩
    | _ => simp_all
  | sliceBuffer sym src atCoords body =>
    simp only [simplifyStmt] at hOpt; simp only [stmtHasNoClosures] at hNC
    cases hStep with
    | step_sliceBuffer hAt h1 h2 =>
      rw [hOpt] at hAt; cases hAt
      rw [hDone, hSh, simplifyOptExprList_eval_eq hOk] at h2
      exact ⟨[(tid, false)], _, .single (NoFailStep.step_sliceBuffer hOrig h1 h2),
        simpStateRel_setTask hRel tid (.running (intBufEnvOk_bindBuf hOk sym _) hNC (.restoreEnv_both hK))⟩
    | _ => simp_all
  | sliceDim sym src dim atCoord body =>
    simp only [simplifyStmt] at hOpt; simp only [stmtHasNoClosures] at hNC
    cases hStep with
    | step_sliceDim hAt h1 h2 =>
      rw [hOpt] at hAt; cases hAt
      rw [hDone, hSh, simplifyIntExpr_eval_eq hOk] at h2
      exact ⟨[(tid, false)], _, .single (NoFailStep.step_sliceDim hOrig h1 h2),
        simpStateRel_setTask hRel tid (.running (intBufEnvOk_bindBuf hOk sym _) hNC (.restoreEnv_both hK))⟩
    | _ => simp_all
  | transpose sym src dims body =>
    simp only [simplifyStmt] at hOpt
    cases hStep with
    | step_transpose hAt h1 =>
      rw [hOpt] at hAt; cases hAt
      exact ⟨[(tid, false)], _, .single (NoFailStep.step_transpose hOrig h1),
        simpStateRel_setTask_sameShared hRel tid (.running (intBufEnvOk_bindBuf hOk sym _) hNC (.restoreEnv_both hK))⟩
    | _ => simp_all
  | async sym? task body =>
    simp only [simplifyStmt] at hOpt; cases hStep <;> simp_all
  | check cond =>
    exact simpStep_running_check hRel hOk hK hStep hOpt hOrig

/-- Single-step backward concurrent simulation for `simplifyStmt`. -/
private theorem simpStep_sim {opEnv : OpEnv} {tid : TaskId} {isPar : Bool}
    {csOpt csOpt' csOrig : ConcState}
    (hRel : SimpStateRel csOpt csOrig)
    (hStep : NoFailStep opEnv tid isPar csOpt csOpt') :
    ∃ steps csOrig', NoFailTrace opEnv steps csOrig csOrig' ∧ SimpStateRel csOpt' csOrig' := by
  have hLen := hRel.len_eq
  have hTaskEx : ∃ tsOpt tsOrig, csOpt.tasks[tid.id]? = some tsOpt ∧
      csOrig.tasks[tid.id]? = some tsOrig ∧ SimpTaskRel tsOpt tsOrig := by
    have h1 : ∃ tsOpt, csOpt.tasks[tid.id]? = some tsOpt := by
      cases hStep <;> exact ⟨_, ‹_›⟩
    rcases h1 with ⟨tsOpt, hOpt⟩
    have hlt : tid.id < csOpt.tasks.length := (List.getElem?_eq_some_iff.mp hOpt).1
    have hOrig : csOrig.tasks[tid.id]? = some (csOrig.tasks[tid.id]'(by omega)) :=
      List.getElem?_eq_getElem (by omega)
    exact ⟨tsOpt, _, hOpt, hOrig, hRel.tasks_rel tid.id _ _ hOpt hOrig⟩
  rcases hTaskEx with ⟨tsOpt, tsOrig, hOpt, hOrig, hT⟩
  cases hT with
  | done c =>
    cases hStep <;> simp_all
  | running hOk hNC hK =>
    rename_i te sOrig env kOpt kOrig
    cases hS : simplifyStmt te sOrig with
    | nop =>
      rw [hS] at hOpt
      cases hStep with
      | step_nop hAt =>
        rw [hOpt] at hAt; injection hAt with hAt; injection hAt with _ _ hk; subst hk
        have hLoc := drain_empty_stmt (opEnv := opEnv) hOk hS hOrig
        rcases hLoc with ⟨steps, hTr, _, _, _⟩
        exact ⟨steps, _, hTr, simpStateRel_setTask_sameShared hRel tid (.returnOk hK)⟩
      | _ => simp_all
    | block ssOpt =>
      rw [hS] at hOpt
      cases hStep with
      | step_block hAt =>
        rw [hOpt] at hAt; injection hAt with hAt; injection hAt with hSt hEnv hk
        cases hSt; subst hEnv; subst hk
        obtain ⟨ssOrig, kOrig', _, hLoc, hEqL, hNCL, hK'⟩ :=
          unwrap_stmt_block (opEnv := opEnv) hOk hNC hS hK hOrig
        rcases hLoc with ⟨steps, hTr, _, _, _⟩
        have hKNew : SimpKontRel (.seq ssOpt env :: kOpt) (.seq ssOrig env :: kOrig') := by
          have := SimpKontRel.seq_append hOk hNCL (SimpKontRel.seq_nil_opt (env := env) hK')
          simpa [hEqL] using this
        exact ⟨steps, _, hTr, simpStateRel_setTask_sameShared hRel tid (.returnOk hKNew)⟩
      | _ => simp_all
    | callStmt _ _ _ _ _ | copyStmt _ _ _ _ _ _ | letStmt _ _ _ _ _ | loop _ _ _ _ _
    | allocate _ _ _ _ _ | makeBuffer _ _ _ _ _ | cloneBuffer _ _ _ | cropBuffer _ _ _ _
    | cropDim _ _ _ _ _ | sliceBuffer _ _ _ _ | sliceDim _ _ _ _ _ | transpose _ _ _ _
    | async _ _ _ | check _ =>
      rw [hS] at hOpt
      obtain ⟨sMid, kMid, hLoc, hDir, hSMid, hNCMid, hKMid⟩ :=
        unwrap_stmt_direct (opEnv := opEnv) hOk hNC hS (by intro h; cases h) (fun _ h => by cases h) hK hOrig
      have hRelMid : SimpStateRel csOpt (csOrig.setTask tid (.running sMid env kMid)) :=
        simpStateRel_of_localTrace_orig hRel hLoc hOpt (setTask_getElem?_self hOrig)
          (by rw [← hSMid]; exact SimpTaskRel.running hOk hNCMid hKMid)
      obtain ⟨steps2, csOrig', hTr2, hRel'⟩ :=
        simpStep_running_direct hRelMid hOk hNCMid hDir hSMid hKMid hOpt (setTask_getElem?_self hOrig) hStep
      rcases hLoc with ⟨steps1, hTr1, _, _, _⟩
      exact ⟨steps1 ++ steps2, csOrig', hTr1.append hTr2, hRel'⟩
  | returnOk hK =>
    rename_i kOpt kOrig
    cases hStep with
    | ret_done hAt =>
      rw [hOpt] at hAt; injection hAt with hAt; injection hAt with hk; subst hk
      obtain ⟨kOrig', hLoc, _, hNil⟩ := drain_orig_wrappers (opEnv := opEnv) hK hOrig
      subst hNil
      rcases hLoc with ⟨steps1, hTr1, _, _, _⟩
      have hStep2 := NoFailStep.ret_done (opEnv := opEnv) (setTask_getElem?_self hOrig)
      rw [setTask_setTask] at hStep2
      exact ⟨steps1 ++ [(tid, false)], _, hTr1.append (.single hStep2),
        simpStateRel_setTask_sameShared hRel tid (.done 0)⟩
    | ret_seq_nil hAt =>
      rw [hOpt] at hAt; injection hAt with hAt; injection hAt with hk; subst hk
      obtain ⟨kOrig', hLoc, hK'⟩ := drain_seq_nil_kont (opEnv := opEnv) hK hOrig
      rcases hLoc with ⟨steps1, hTr1, _, _, _⟩
      exact ⟨steps1, _, hTr1, simpStateRel_setTask_sameShared hRel tid (.returnOk hK')⟩
    | ret_seq_cons hAt =>
      rw [hOpt] at hAt; injection hAt with hAt; injection hAt with hk; subst hk
      obtain ⟨te, sOrig, kOrig', hLoc, hOk, hNC, hS, hK'⟩ :=
        step_seq_cons_kont (opEnv := opEnv) hK hOrig
      rcases hLoc with ⟨steps1, hTr1, _, _, _⟩
      exact ⟨steps1, _, hTr1,
        simpStateRel_setTask_sameShared hRel tid (by rw [← hS]; exact .running hOk hNC hK')⟩
    | ret_restoreEnv hAt =>
      rename_i saved _
      rw [hOpt] at hAt; injection hAt with hAt; injection hAt with hk; subst hk
      obtain ⟨kOrig', hLoc, _, restOrig, rfl, hK'⟩ := drain_orig_wrappers (opEnv := opEnv) hK hOrig
      rcases hLoc with ⟨steps1, hTr1, _, _, _⟩
      have hStep2 := NoFailStep.ret_restoreEnv (opEnv := opEnv)
        (setTask_getElem?_self (ts := .returnOk (.restoreEnv saved :: restOrig)) hOrig)
      rw [setTask_setTask] at hStep2
      exact ⟨steps1 ++ [(tid, false)], _, hTr1.append (.single hStep2),
        simpStateRel_setTask_sameShared hRel tid (.returnOk hK')⟩
    | ret_freeOnExit hAt =>
      rename_i aid saved _
      rw [hOpt] at hAt; injection hAt with hAt; injection hAt with hk; subst hk
      obtain ⟨kOrig', hLoc, _, restOrig, rfl, hK'⟩ := drain_orig_wrappers (opEnv := opEnv) hK hOrig
      rcases hLoc with ⟨steps1, hTr1, _, _, _⟩
      have hStep2 := NoFailStep.ret_freeOnExit (opEnv := opEnv)
        (setTask_getElem?_self (ts := .returnOk (.freeOnExit aid saved :: restOrig)) hOrig)
      rw [setTask_setTask] at hStep2
      refine ⟨steps1 ++ [(tid, false)], _, hTr1.append (.single hStep2), ?_⟩
      have hR := simpStateRel_setTask hRel tid (.returnOk hK')
        (sh := { csOpt.shared with heap := csOpt.shared.heap.freeIfAlive aid })
      simpa [ConcState.freeOnShared, ConcState.setTask, hRel.shared_eq] using hR
    | ret_loopNext_nil hAt =>
      rename_i sym bodyOpt saved _
      rw [hOpt] at hAt; injection hAt with hAt; injection hAt with hk; subst hk
      obtain ⟨kOrig', hLoc, _, te, bodyOrig, restOrig, rfl, _, _, _, hK'⟩ :=
        drain_orig_wrappers (opEnv := opEnv) hK hOrig
      rcases hLoc with ⟨steps1, hTr1, _, _, _⟩
      have hStep2 := NoFailStep.ret_loopNext_nil (opEnv := opEnv)
        (setTask_getElem?_self (ts := .returnOk (.loopNext sym [] bodyOrig saved :: restOrig)) hOrig)
      rw [setTask_setTask] at hStep2
      exact ⟨steps1 ++ [(tid, false)], _, hTr1.append (.single hStep2),
        simpStateRel_setTask_sameShared hRel tid (.returnOk hK')⟩
    | ret_loopNext_cons hAt =>
      rename_i sym i restIters bodyOpt saved _
      rw [hOpt] at hAt; injection hAt with hAt; injection hAt with hk; subst hk
      obtain ⟨kOrig', hLoc, _, te, bodyOrig, restOrig, rfl, hOk, hNC, hBodyEq, hK'⟩ :=
        drain_orig_wrappers (opEnv := opEnv) hK hOrig
      subst hBodyEq
      rcases hLoc with ⟨steps1, hTr1, _, _, _⟩
      have hStep2 := NoFailStep.ret_loopNext_cons (opEnv := opEnv)
        (setTask_getElem?_self (ts := .returnOk (.loopNext sym (i :: restIters) bodyOrig saved :: restOrig)) hOrig)
      rw [setTask_setTask] at hStep2
      exact ⟨steps1 ++ [(tid, false)], _, hTr1.append (.single hStep2),
        simpStateRel_setTask_sameShared hRel tid
          (.running (intBufEnvOk_bindInt hOk sym i) hNC (.loopNext hOk hNC hK'))⟩
    | ret_joinLoop hAt hAll hZero =>
      rename_i children saved _
      rw [hOpt] at hAt; injection hAt with hAt; injection hAt with hk; subst hk
      obtain ⟨kOrig', hLoc, _, restOrig, rfl, hK'⟩ := drain_orig_wrappers (opEnv := opEnv) hK hOrig
      have hRelMid : SimpStateRel csOpt (csOrig.setTask tid (.returnOk (.joinLoop children saved :: restOrig))) :=
        simpStateRel_of_localTrace_orig hRel hLoc hOpt
          (setTask_getElem?_self (ts := .returnOk (.joinLoop children saved :: restOrig)) hOrig)
          (.returnOk (.joinLoop hK'))
      rw [simpStateRel_allDone hRelMid] at hAll
      rw [simpStateRel_firstFailureCode hRelMid] at hZero
      rcases hLoc with ⟨steps1, hTr1, _, _, _⟩
      have hStep2 := NoFailStep.ret_joinLoop (opEnv := opEnv)
        (setTask_getElem?_self (ts := .returnOk (.joinLoop children saved :: restOrig)) hOrig) hAll hZero
      rw [setTask_setTask] at hStep2
      exact ⟨steps1 ++ [(tid, false)], _, hTr1.append (.single hStep2),
        simpStateRel_setTask_sameShared hRel tid (.returnOk hK')⟩
    | _ => simp_all

/-! ### Section 5: Top-Level Concurrent Soundness for `simplifyStmt` -/

/-- Backward concurrent trace simulation for `simplifyStmt`: any failure-free concurrent trace
    of `simplifyStmt te s` terminating with root task `.done 0` is simulated by a failure-free
    concurrent trace of `s` reaching `.done 0` with identical final `shared` state. -/
theorem simplifyStmt_noFail_sound {opEnv : OpEnv} {te : TypeEnv} {s : Stmt} {env : Env}
    {st₀ : RuntimeState} {steps : List (TaskId × Bool)} {csF : ConcState}
    (hOk : IntBufEnvOk te env) (hNoCl : stmtHasNoClosures s = true)
    (hTr : NoFailTrace opEnv steps { tasks := [.running (simplifyStmt te s) env []], shared := st₀ } csF)
    (hDone : csF.tasks[0]? = some (.done 0)) :
    ∃ steps' csF',
      NoFailTrace opEnv steps' { tasks := [.running s env []], shared := st₀ } csF' ∧
      csF'.tasks[0]? = some (.done 0) ∧
      ((∀ t ∈ csF.tasks, t = .done 0) → ∀ t ∈ csF'.tasks, t = .done 0) ∧
      csF'.shared = csF.shared := by
  have hInit : SimpStateRel { tasks := [.running (simplifyStmt te s) env []], shared := st₀ }
      { tasks := [.running s env []], shared := st₀ } := by
    refine ⟨rfl, rfl, ?_⟩
    intro i a b ha hb
    cases i with
    | zero =>
      simp only [List.getElem?_cons_zero, Option.some.injEq] at ha hb
      subst ha; subst hb
      exact SimpTaskRel.running hOk hNoCl SimpKontRel.nil
    | succ k => simp at ha
  have hSim : ∀ {stps cOpt cF cOrig},
      SimpStateRel cOpt cOrig → NoFailTrace opEnv stps cOpt cF →
      ∃ stps' cF', NoFailTrace opEnv stps' cOrig cF' ∧ SimpStateRel cF cF' := by
    intro stps cOpt cF cOrig hR hT
    induction hT generalizing cOrig with
    | nil _ => exact ⟨[], cOrig, .nil cOrig, hR⟩
    | cons hS _ ih =>
      obtain ⟨s1, cMid, hT1, hRMid⟩ := simpStep_sim hR hS
      obtain ⟨s2, cF', hT2, hRF⟩ := ih hRMid
      exact ⟨s1 ++ s2, cF', hT1.append hT2, hRF⟩
  obtain ⟨steps', csF', hTr', hRelF⟩ := hSim hInit hTr
  have hlt : 0 < csF'.tasks.length := by
    have := (List.getElem?_eq_some_iff.mp hDone).1; have := hRelF.len_eq; omega
  have ⟨ts0, hAt'⟩ : ∃ ts0, csF'.tasks[0]? = some ts0 := ⟨_, List.getElem?_eq_getElem hlt⟩
  have hT0 := hRelF.tasks_rel 0 _ _ hDone hAt'
  cases hT0
  refine ⟨steps', csF', hTr', hAt', ?_, hRelF.shared_eq.symm⟩
  intro hAll t ht
  obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp ht
  have hiOpt : i < csF.tasks.length := by have := hRelF.len_eq; omega
  have hA : csF.tasks[i]? = some csF.tasks[i] := List.getElem?_eq_getElem hiOpt
  have hB : csF'.tasks[i]? = some csF'.tasks[i] := List.getElem?_eq_getElem hi
  rw [hAll _ (List.getElem_mem hiOpt)] at hA
  have hRelI := hRelF.tasks_rel i _ _ hA hB
  generalize csF'.tasks[i] = tCur at hRelI ⊢
  cases hRelI; rfl

end Slinky.Builder
