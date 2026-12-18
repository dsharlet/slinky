/-
Concurrent soundness (`liftConstants_noFail_sound`) and `stmtSyncWellFormed` preservation
(`liftConstants_syncWellFormed`) for `liftConstants`.

Uses a backward simulation on `NoFailTrace opEnv` built on `ConcStateRel`, handling both
the root hoisted `let_stmt` (`restoreEnv_opt`) and emptied inner constant-only `let_stmt`s
(`restoreEnv_orig`).
-/

module

public import Slinky.Builder.StmtOpt.LiftConstants
public import Slinky.Builder.StmtOpt.ConcSim

@[expose] public section

namespace Slinky.Builder

/-! ### Section 1: `stmtSyncWellFormed` Preservation -/

private theorem isPureExpr_of_isConstExpr {e : Expr} (h : isConstExpr e = true) :
    isPureExpr e = true := by
  cases e <;> simp [isConstExpr, isPureExpr] at h ⊢

private theorem partitionConstLets_isPure {lets : List (Var × Expr)}
    (h : isPureExprLets lets = true) :
    isPureExprLets (partitionConstLets lets).1 = true ∧
    isPureExprLets (partitionConstLets lets).2 = true := by
  induction lets with
  | nil => exact ⟨rfl, rfl⟩
  | cons p rest ih =>
    rcases p with ⟨v, e⟩
    simp only [isPureExprLets, Bool.and_eq_true] at h
    obtain ⟨h1, h2⟩ := ih h.2
    simp only [partitionConstLets]
    split
    · exact ⟨by simp [isPureExprLets, h.1, h1], h2⟩
    · exact ⟨h1, by simp [isPureExprLets, h.1, h2]⟩

private theorem isPureExprLets_append {l1 l2 : List (Var × Expr)} :
    isPureExprLets (l1 ++ l2) = (isPureExprLets l1 && isPureExprLets l2) := by
  induction l1 with
  | nil => simp [isPureExprLets]
  | cons p rest ih => simp [isPureExprLets, ih, Bool.and_assoc]

theorem stripConsts_syncWellFormed_all :
    ∀ n : Nat,
      (∀ (s : Stmt), sizeOf s ≤ n → stmtSyncWellFormed s = true →
        stmtSyncWellFormed (stripConsts s).1 = true ∧ isPureExprLets (stripConsts s).2 = true) ∧
      (∀ (ss : List Stmt), sizeOf ss ≤ n → stmtListSyncWellFormed ss = true →
        stmtListSyncWellFormed (stripConstsList ss).1 = true ∧ isPureExprLets (stripConstsList ss).2 = true) := by
  intro n; induction n using Nat.strong_induction_on with
  | ind n ih =>
    constructor
    · intro s hle hW
      cases s with
      | nop | callStmt _ _ _ _ _ | copyStmt _ _ _ _ _ _ | check _ => exact ⟨hW, rfl⟩
      | async _ _ _ => simp [stmtSyncWellFormed] at hW
      | letStmt lets body isCl isCo maxS =>
        cases isCl with
        | true => exact ⟨hW, rfl⟩
        | false =>
          simp only [stmtSyncWellFormed, Bool.and_eq_true] at hW
          obtain ⟨hPC, hPR⟩ := partitionConstLets_isPure hW.1
          obtain ⟨hBW, hBL⟩ := (ih _ (by simp at hle; omega)).1 body le_rfl hW.2
          simp only [stripConsts, Bool.false_eq_true, ↓reduceIte, isPureExprLets_append, hPC, hBL, Bool.and_self]
          split
          · exact ⟨hBW, trivial⟩
          · exact ⟨by simp [stmtSyncWellFormed, hPR, hBW], trivial⟩
      | block ss => exact (ih _ (by simp at hle; omega)).2 ss le_rfl hW
      | loop _ _ _ _ body | allocate _ _ _ _ body | makeBuffer _ _ _ _ body
      | cropBuffer _ _ _ body | cropDim _ _ _ _ body | sliceBuffer _ _ _ body | sliceDim _ _ _ _ body =>
        simp only [stmtSyncWellFormed, Bool.and_eq_true] at hW
        obtain ⟨hBW, hBL⟩ := (ih _ (by simp at hle; omega)).1 body le_rfl hW.2
        exact ⟨by simp [stripConsts, stmtSyncWellFormed, hW.1, hBW], hBL⟩
      | cloneBuffer _ _ body | transpose _ _ _ body =>
        exact (ih _ (by simp at hle; omega)).1 body le_rfl hW
    · intro ss hle hW
      cases ss with
      | nil => exact ⟨rfl, rfl⟩
      | cons s rest =>
        simp only [stmtListSyncWellFormed, Bool.and_eq_true] at hW
        obtain ⟨hSW, hSL⟩ := (ih _ (by simp at hle; omega)).1 s le_rfl hW.1
        obtain ⟨hRW, hRL⟩ := (ih _ (by simp at hle; omega)).2 rest le_rfl hW.2
        exact ⟨by simp [stripConstsList, stmtListSyncWellFormed, hSW, hRW],
          by simp [stripConstsList, isPureExprLets_append, hSL, hRL]⟩

theorem liftConstants_syncWellFormed {s : Stmt} (h : stmtSyncWellFormed s = true) :
    stmtSyncWellFormed (liftConstants s) = true := by
  unfold liftConstants; dsimp only
  split
  · exact h
  · obtain ⟨hB, hL⟩ := (stripConsts_syncWellFormed_all (sizeOf s)).1 s le_rfl h
    simp [stmtSyncWellFormed, hB, hL]

/-! ### Section 2: Concurrent Simulation Relation for `liftConstants` -/

/-- Continuation correspondence allowing extra `.restoreEnv` frames on `kOrig` (from dropped
    constant-only inner `let_stmt`s) and on `kOpt` (from the root hoisted `let_stmt`). -/
inductive LiftKontRel (allConsts : List (Var × Expr)) : List KontFrame → List KontFrame → Prop where
  | nil : LiftKontRel allConsts [] []
  | seq {ss envOpt envOrig kOpt kOrig} :
      stmtListHasNoClosures ss = true →
      (stmtListBinders ss).Nodup →
      (∀ p ∈ (stripConstsList ss).2, p ∈ allConsts) →
      (∀ v ∈ stmtListBinders (stripConstsList ss).1, v ∉ allConsts.map Prod.fst) →
      ConstEnvOk allConsts envOpt →
      EnvAgreeOn (stmtListFreeVars ss) envOpt envOrig →
      LiftKontRel allConsts kOpt kOrig →
      LiftKontRel allConsts (.seq (stripConstsList ss).1 envOpt :: kOpt) (.seq ss envOrig :: kOrig)
  | restoreEnv_both {savedOpt savedOrig kOpt kOrig} :
      LiftKontRel allConsts kOpt kOrig →
      LiftKontRel allConsts (.restoreEnv savedOpt :: kOpt) (.restoreEnv savedOrig :: kOrig)
  | restoreEnv_orig {savedOrig kOpt kOrig} :
      LiftKontRel allConsts kOpt kOrig →
      LiftKontRel allConsts kOpt (.restoreEnv savedOrig :: kOrig)
  | restoreEnv_opt {savedOpt kOpt kOrig} :
      LiftKontRel allConsts kOpt kOrig →
      LiftKontRel allConsts (.restoreEnv savedOpt :: kOpt) kOrig
  | freeOnExit {id savedOpt savedOrig kOpt kOrig} :
      LiftKontRel allConsts kOpt kOrig →
      LiftKontRel allConsts (.freeOnExit id savedOpt :: kOpt) (.freeOnExit id savedOrig :: kOrig)
  | loopNext {sym iters body savedOpt savedOrig kOpt kOrig} :
      stmtHasNoClosures body = true →
      (stmtBinders body).Nodup →
      (∀ p ∈ (stripConsts body).2, p ∈ allConsts) →
      sym ∉ allConsts.map Prod.fst →
      (∀ v ∈ stmtBinders (stripConsts body).1, v ∉ allConsts.map Prod.fst) →
      ConstEnvOk allConsts savedOpt →
      EnvAgreeOn ((stmtFreeVars body).filter (· != sym)) savedOpt savedOrig →
      LiftKontRel allConsts kOpt kOrig →
      LiftKontRel allConsts
        (.loopNext sym iters (stripConsts body).1 savedOpt :: kOpt)
        (.loopNext sym iters body savedOrig :: kOrig)
  | joinLoop {children savedOpt savedOrig kOpt kOrig} :
      LiftKontRel allConsts kOpt kOrig →
      LiftKontRel allConsts (.joinLoop children savedOpt :: kOpt) (.joinLoop children savedOrig :: kOrig)

/-- Per-task state correspondence for `liftConstants`. -/
inductive LiftTaskRel (allConsts : List (Var × Expr)) : TaskStatus → TaskStatus → Prop where
  | running {sOrig envOpt envOrig kOpt kOrig} :
      stmtHasNoClosures sOrig = true →
      (stmtBinders sOrig).Nodup →
      (∀ p ∈ (stripConsts sOrig).2, p ∈ allConsts) →
      (∀ v ∈ stmtBinders (stripConsts sOrig).1, v ∉ allConsts.map Prod.fst) →
      ConstEnvOk allConsts envOpt →
      EnvAgreeOn (stmtFreeVars sOrig) envOpt envOrig →
      LiftKontRel allConsts kOpt kOrig →
      LiftTaskRel allConsts (.running (stripConsts sOrig).1 envOpt kOpt) (.running sOrig envOrig kOrig)
  | returnOk {kOpt kOrig} :
      LiftKontRel allConsts kOpt kOrig →
      LiftTaskRel allConsts (.returnOk kOpt) (.returnOk kOrig)
  | done (code : Int) :
      LiftTaskRel allConsts (.done code) (.done code)

private theorem liftTaskRel_donePres (allConsts : List (Var × Expr)) :
    TaskRelDonePres (LiftTaskRel allConsts) :=
  ⟨fun _ _ h => by cases h <;> rfl, fun _ _ h => by cases h <;> rfl⟩

/-! ### Section 3: Administrative Drain Lemmas -/

section LiftStepSim
variable {opEnv : OpEnv} {allConsts : List (Var × Expr)}

private def isDroppedLet : Stmt → Bool
  | .letStmt lets _ false _ _ => (partitionConstLets lets).2.isEmpty
  | _ => false

/-- Peel all leading `restoreEnv_orig` frames on `csOrig` when `kOpt` pops `.restoreEnv`. -/
private theorem drain_orig_for_restoreEnv {tid : TaskId} {csOrig : ConcState}
    {savedOpt : Env} {kOpt' kOrig : List KontFrame}
    (hK : LiftKontRel allConsts (.restoreEnv savedOpt :: kOpt') kOrig)
    (hOrig : csOrig.tasks[tid.id]? = some (.returnOk kOrig)) :
    ∃ csOrig' kOrig', LocalNoFailTrace opEnv tid csOrig csOrig' ∧
      csOrig'.tasks[tid.id]? = some (.returnOk kOrig') ∧
      LiftKontRel allConsts kOpt' kOrig' := by
  generalize hEq : (KontFrame.restoreEnv savedOpt :: kOpt') = kOpt at hK
  induction hK generalizing csOrig with
  | restoreEnv_both hK' =>
    injection hEq with _ hk; subst hk
    exact ⟨csOrig.setTask tid (.returnOk _), _,
      localNoFailTrace_single_setTask (.ret_restoreEnv hOrig),
      concSetTask_getElem?_self hOrig, hK'⟩
  | restoreEnv_opt hK' =>
    injection hEq with _ hk; subst hk
    exact ⟨csOrig, _, localNoFailTrace_refl opEnv tid csOrig, hOrig, hK'⟩
  | restoreEnv_orig _ ih =>
    have hD1 := localNoFailTrace_single_setTask (NoFailStep.ret_restoreEnv (opEnv := opEnv) hOrig)
    obtain ⟨c2, k2, hD2, hAt2, hK2⟩ := ih (concSetTask_getElem?_self hOrig) hEq
    exact ⟨c2, k2, localNoFailTrace_trans hD1 hD2, hAt2, hK2⟩
  | _ => simp at hEq

/-- Peel all leading `restoreEnv_orig` frames on `csOrig` when `kOpt` does NOT start with `.restoreEnv`. -/
private def NonRestoreHead : List KontFrame → Prop
  | .restoreEnv _ :: _ => False
  | _ => True

private theorem drain_orig_nonRestore {tid : TaskId} {csOrig : ConcState}
    {kOpt kOrig : List KontFrame}
    (hK : LiftKontRel allConsts kOpt kOrig) (hHead : NonRestoreHead kOpt)
    (hOrig : csOrig.tasks[tid.id]? = some (.returnOk kOrig)) :
    ∃ csOrig' kOrig', LocalNoFailTrace opEnv tid csOrig csOrig' ∧
      csOrig'.tasks[tid.id]? = some (.returnOk kOrig') ∧
      LiftKontRel allConsts kOpt kOrig' ∧
      NonRestoreHead kOrig' := by
  induction hK generalizing csOrig with
  | restoreEnv_both _ | restoreEnv_opt _ => exact False.elim hHead
  | restoreEnv_orig _ ih =>
    have hD1 := localNoFailTrace_single_setTask (NoFailStep.ret_restoreEnv (opEnv := opEnv) hOrig)
    obtain ⟨c2, k2, hD2, hAt2, hK2, hH2⟩ := ih hHead (concSetTask_getElem?_self hOrig)
    exact ⟨c2, k2, localNoFailTrace_trans hD1 hD2, hAt2, hK2, hH2⟩
  | nil => exact ⟨csOrig, [], localNoFailTrace_refl opEnv tid csOrig, hOrig, .nil, trivial⟩
  | seq h1 h2 h3 h4 h5 h6 h7 =>
    exact ⟨csOrig, _, localNoFailTrace_refl opEnv tid csOrig, hOrig, .seq h1 h2 h3 h4 h5 h6 h7, trivial⟩
  | freeOnExit h1 =>
    exact ⟨csOrig, _, localNoFailTrace_refl opEnv tid csOrig, hOrig, .freeOnExit h1, trivial⟩
  | loopNext h1 h2 h3 h4 h5 h6 h7 h8 =>
    exact ⟨csOrig, _, localNoFailTrace_refl opEnv tid csOrig, hOrig, .loopNext h1 h2 h3 h4 h5 h6 h7 h8, trivial⟩
  | joinLoop h1 =>
    exact ⟨csOrig, _, localNoFailTrace_refl opEnv tid csOrig, hOrig, .joinLoop h1, trivial⟩

/-- Step `csOrig` past any chain of emptied constant-only `let_stmt`s until `isDroppedLet sOrig' = false`. -/
private theorem drain_orig_dropped_lets {tid : TaskId} {csOrig : ConcState}
    {sOrig : Stmt} {envOpt envOrig : Env} {kOpt kOrig : List KontFrame}
    (hOrig : csOrig.tasks[tid.id]? = some (.running sOrig envOrig kOrig))
    (hNC : stmtHasNoClosures sOrig = true) (hNd : (stmtBinders sOrig).Nodup)
    (hSub : ∀ p ∈ (stripConsts sOrig).2, p ∈ allConsts)
    (hDisj : ∀ v ∈ stmtBinders (stripConsts sOrig).1, v ∉ allConsts.map Prod.fst)
    (hConst : ConstEnvOk allConsts envOpt)
    (hAg : EnvAgreeOn (stmtFreeVars sOrig) envOpt envOrig)
    (hK : LiftKontRel allConsts kOpt kOrig) :
    ∃ csOrig' sOrig' envOrig' kOrig',
      LocalNoFailTrace opEnv tid csOrig csOrig' ∧
      csOrig'.tasks[tid.id]? = some (.running sOrig' envOrig' kOrig') ∧
      (stripConsts sOrig').1 = (stripConsts sOrig).1 ∧
      isDroppedLet sOrig' = false ∧
      stmtHasNoClosures sOrig' = true ∧ (stmtBinders sOrig').Nodup ∧
      (∀ p ∈ (stripConsts sOrig').2, p ∈ allConsts) ∧
      (∀ v ∈ stmtBinders (stripConsts sOrig').1, v ∉ allConsts.map Prod.fst) ∧
      EnvAgreeOn (stmtFreeVars sOrig') envOpt envOrig' ∧
      LiftKontRel allConsts kOpt kOrig' := by
  suffices ∀ n : Nat, ∀ sOrig csOrig envOrig kOrig, sizeOf sOrig ≤ n →
      csOrig.tasks[tid.id]? = some (.running sOrig envOrig kOrig) →
      stmtHasNoClosures sOrig = true → (stmtBinders sOrig).Nodup →
      (∀ p ∈ (stripConsts sOrig).2, p ∈ allConsts) →
      (∀ v ∈ stmtBinders (stripConsts sOrig).1, v ∉ allConsts.map Prod.fst) →
      EnvAgreeOn (stmtFreeVars sOrig) envOpt envOrig → LiftKontRel allConsts kOpt kOrig →
      ∃ csOrig' sOrig' envOrig' kOrig',
        LocalNoFailTrace opEnv tid csOrig csOrig' ∧
        csOrig'.tasks[tid.id]? = some (.running sOrig' envOrig' kOrig') ∧
        (stripConsts sOrig').1 = (stripConsts sOrig).1 ∧ isDroppedLet sOrig' = false ∧
        stmtHasNoClosures sOrig' = true ∧ (stmtBinders sOrig').Nodup ∧
        (∀ p ∈ (stripConsts sOrig').2, p ∈ allConsts) ∧
        (∀ v ∈ stmtBinders (stripConsts sOrig').1, v ∉ allConsts.map Prod.fst) ∧
        EnvAgreeOn (stmtFreeVars sOrig') envOpt envOrig' ∧ LiftKontRel allConsts kOpt kOrig' by
    exact this (sizeOf sOrig) sOrig csOrig envOrig kOrig le_rfl hOrig hNC hNd hSub hDisj hAg hK
  intro n; induction n using Nat.strong_induction_on with
  | ind n ih =>
    intro sOrig csOrig envOrig kOrig hle hOrig hNC hNd hSub hDisj hAg hK
    cases hDr : isDroppedLet sOrig with
    | false =>
      exact ⟨csOrig, sOrig, envOrig, kOrig, localNoFailTrace_refl opEnv tid csOrig,
        hOrig, rfl, hDr, hNC, hNd, hSub, hDisj, hAg, hK⟩
    | true =>
      cases sOrig with
      | letStmt lets body isCl isCo maxS =>
        cases isCl with
        | true => simp [isDroppedLet] at hDr
        | false =>
          simp only [isDroppedLet] at hDr
          have hRemNil : (partitionConstLets lets).2 = [] := List.isEmpty_iff.mp hDr
          simp only [stmtHasNoClosures, Bool.not_false, Bool.true_and] at hNC
          simp only [stmtBinders] at hNd
          have hNdL := (List.nodup_append.mp hNd).1
          have hNdB := (List.nodup_append.mp hNd).2.1
          simp only [stmtFreeVars, Bool.false_eq_true, ↓reduceIte] at hAg
          simp only [stripConsts, Bool.false_eq_true, ↓reduceIte, hDr] at hSub hDisj ⊢
          have hSubC : ∀ p ∈ (partitionConstLets lets).1, p ∈ allConsts := fun p hp => hSub p (List.mem_append_left _ hp)
          have hSubB : ∀ p ∈ (stripConsts body).2, p ∈ allConsts := fun p hp => hSub p (List.mem_append_right _ hp)
          have hPart := partitionConstLets_eval (fnEnv := opEnv.exprFns) (td := csOrig.isTaskDone)
            (allConsts := allConsts) (bodyFVs := stmtFreeVars body) (st := csOrig.shared)
            hNdL hSubC (by simp [hRemNil]) hConst hAg
          rw [hRemNil] at hPart
          obtain ⟨envOrig', hEvOrig, _, hAgB⟩ := hPart.1 (envOpt' := envOpt) (st₁ := csOrig.shared) (by simp [evalLetExprBindings])
          have hStep1 : NoFailStep opEnv tid false csOrig
              (csOrig.setTask tid (.running body envOrig' (.restoreEnv envOrig :: kOrig))) := by
            have hS := NoFailStep.step_let (opEnv := opEnv) hOrig hEvOrig
            simpa [applyLetEnv, ConcState.setTask] using hS
          have hD1 := localNoFailTrace_single_setTask hStep1
          obtain ⟨c2, s2, e2, k2, hD2, hAt2, hEq2, hDr2, hNC2, hNd2, hSub2, hDisj2, hAg2, hK2⟩ :=
            ih (sizeOf body) (by simp at hle; omega) body _ envOrig' (.restoreEnv envOrig :: kOrig) le_rfl
              (concSetTask_getElem?_self hOrig) hNC hNdB hSubB hDisj hAgB (.restoreEnv_orig hK)
          exact ⟨c2, s2, e2, k2, localNoFailTrace_trans hD1 hD2, hAt2, hEq2, hDr2, hNC2, hNd2, hSub2, hDisj2, hAg2, hK2⟩
      | _ => simp [isDroppedLet] at hDr

/-! ### Section 4: Single-Step Backward Simulation -/

private theorem liftStep_returnOk {tid : TaskId} {isPar : Bool}
    {csOpt csOpt' csOrig : ConcState} {kOpt kOrig : List KontFrame}
    (hRel : ConcStateRel (LiftTaskRel allConsts) csOpt csOrig)
    (hOpt : csOpt.tasks[tid.id]? = some (.returnOk kOpt))
    (hOrig : csOrig.tasks[tid.id]? = some (.returnOk kOrig))
    (hK : LiftKontRel allConsts kOpt kOrig)
    (hStep : NoFailStep opEnv tid isPar csOpt csOpt') :
    ∃ stps csOrig', NoFailTrace opEnv stps csOrig csOrig' ∧
      ConcStateRel (LiftTaskRel allConsts) csOpt' csOrig' := by
  cases hStep with
  | ret_restoreEnv hAt =>
    rw [hOpt] at hAt; injection hAt with hAt; injection hAt with hk; subst hk
    obtain ⟨cMid, kOrig', hLoc, hAtMid, hK'⟩ := drain_orig_for_restoreEnv (opEnv := opEnv) hK hOrig
    rcases hLoc with ⟨stps, hTr, hsh, hlen, ho⟩
    refine ⟨stps, cMid, hTr, hRel.shared_eq.trans hsh.symm, by simp [ConcState.setTask, hRel.len_eq, hlen], fun i a b ha hb => ?_⟩
    by_cases hi : i = tid.id
    · subst hi
      rw [concSetTask_getElem?_self hOpt] at ha; injection ha with ha; subst ha
      rw [hAtMid] at hb; injection hb with hb; subst hb; exact .returnOk hK'
    · simp only [ConcState.setTask, List.getElem?_set, Ne.symm hi, ↓reduceIte] at ha
      rw [ho i hi] at hb; exact hRel.tasks_rel i a b ha hb
  | ret_done hAt =>
    rw [hOpt] at hAt; injection hAt with hAt; injection hAt with hk; subst hk
    obtain ⟨cMid, kOrig', hLoc, hAtMid, hK', hNR⟩ := drain_orig_nonRestore (opEnv := opEnv) hK trivial hOrig
    cases hK' with
    | nil =>
      have hRelMid := concStateRel_of_localTrace_orig hRel hLoc hOpt hAtMid (.returnOk .nil)
      rcases hLoc with ⟨stps, hTr, _, _, _⟩
      exact ⟨stps ++ [(tid, false)], _, hTr.append (.single (.ret_done hAtMid)),
        concStateRel_setTask_sameShared hRelMid tid (.done 0)⟩
    | restoreEnv_orig _ => exact False.elim hNR
  | ret_seq_nil hAt =>
    rw [hOpt] at hAt; injection hAt with hAt; injection hAt with hk
    generalize hKeq : KontFrame.seq [] _ :: _ = kOpt at hk hK; subst hk
    obtain ⟨cMid, kOrig', hLoc, hAtMid, hK', hNR⟩ := drain_orig_nonRestore (opEnv := opEnv) hK (by rw [← hKeq]; trivial) hOrig
    cases hK' with
    | seq h1 h2 h3 h4 h5 h6 hK2 =>
      rename_i ss envOpt envOrig kOpt' kOrig'
      injection hKeq with hF hTail; injection hF with hSs hEnv; subst hEnv; subst hTail
      cases ss with
      | nil =>
        have hRelMid := concStateRel_of_localTrace_orig hRel hLoc hOpt hAtMid (.returnOk (.seq h1 h2 h3 h4 h5 h6 hK2))
        rcases hLoc with ⟨stps, hTr, _, _, _⟩
        exact ⟨stps ++ [(tid, false)], _, hTr.append (.single (.ret_seq_nil hAtMid)),
          concStateRel_setTask_sameShared hRelMid tid (.returnOk hK2)⟩
      | cons _ _ => simp [stripConstsList] at hSs
    | restoreEnv_orig _ => exact False.elim hNR
    | _ => simp at hKeq
  | ret_seq_cons hAt =>
    rw [hOpt] at hAt; injection hAt with hAt; injection hAt with hk
    generalize hKeq : KontFrame.seq (_ :: _) _ :: _ = kOpt at hk hK; subst hk
    obtain ⟨cMid, kOrig', hLoc, hAtMid, hK', hNR⟩ := drain_orig_nonRestore (opEnv := opEnv) hK (by rw [← hKeq]; trivial) hOrig
    cases hK' with
    | seq hNC hNd hSub hDisj hC hAg hK2 =>
      rename_i ss envOpt envOrig kOpt' kOrig'
      injection hKeq with hF hTail; injection hF with hSs hEnv; subst hEnv; subst hTail
      cases ss with
      | nil => simp [stripConstsList] at hSs
      | cons s rest =>
        simp only [stripConstsList, List.cons.injEq] at hSs; rcases hSs with ⟨rfl, rfl⟩
        have hRelMid := concStateRel_of_localTrace_orig hRel hLoc hOpt hAtMid
          (.returnOk (.seq hNC hNd hSub hDisj hC hAg hK2))
        simp only [stmtListHasNoClosures, Bool.and_eq_true] at hNC
        simp only [stmtListBinders] at hNd
        have hNdS := (List.nodup_append.mp hNd).1; have hNdR := (List.nodup_append.mp hNd).2.1
        simp only [stripConstsList, stmtListBinders] at hSub hDisj; simp only [stmtListFreeVars] at hAg
        rcases hLoc with ⟨stps, hTr, _, _, _⟩
        exact ⟨stps ++ [(tid, false)], _, hTr.append (.single (.ret_seq_cons hAtMid)),
          concStateRel_setTask_sameShared hRelMid tid
            (.running hNC.1 hNdS (fun p hp => hSub p (List.mem_append_left _ hp))
              (fun v hv => hDisj v (List.mem_append_left _ hv)) hC (envAgreeOn_append_left hAg)
              (.seq hNC.2 hNdR (fun p hp => hSub p (List.mem_append_right _ hp))
                (fun v hv => hDisj v (List.mem_append_right _ hv)) hC (envAgreeOn_append_right hAg) hK2))⟩
    | restoreEnv_orig _ => exact False.elim hNR
    | _ => simp at hKeq
  | ret_freeOnExit hAt =>
    rw [hOpt] at hAt; injection hAt with hAt; injection hAt with hk; subst hk
    obtain ⟨cMid, kOrig', hLoc, hAtMid, hK', hNR⟩ := drain_orig_nonRestore (opEnv := opEnv) hK trivial hOrig
    cases hK' with
    | freeOnExit hK2 =>
      have hRelMid := concStateRel_of_localTrace_orig hRel hLoc hOpt hAtMid (.returnOk (.freeOnExit hK2))
      rcases hLoc with ⟨stps, hTr, _, _, _⟩
      exact ⟨stps ++ [(tid, false)], _, hTr.append (.single (.ret_freeOnExit hAtMid)),
        concStateRel_freeOnShared (concStateRel_setTask_sameShared hRelMid tid (.returnOk hK2)) _⟩
    | restoreEnv_orig _ => exact False.elim hNR
  | ret_loopNext_nil hAt =>
    rw [hOpt] at hAt; injection hAt with hAt; injection hAt with hk; subst hk
    obtain ⟨cMid, kOrig', hLoc, hAtMid, hK', hNR⟩ := drain_orig_nonRestore (opEnv := opEnv) hK trivial hOrig
    cases hK' with
    | loopNext h1 h2 h3 h4 h5 h6 h7 hK2 =>
      have hRelMid := concStateRel_of_localTrace_orig hRel hLoc hOpt hAtMid (.returnOk (.loopNext h1 h2 h3 h4 h5 h6 h7 hK2))
      rcases hLoc with ⟨stps, hTr, _, _, _⟩
      exact ⟨stps ++ [(tid, false)], _, hTr.append (.single (.ret_loopNext_nil hAtMid)),
        concStateRel_setTask_sameShared hRelMid tid (.returnOk hK2)⟩
    | restoreEnv_orig _ => exact False.elim hNR
  | ret_loopNext_cons hAt =>
    rw [hOpt] at hAt; injection hAt with hAt; injection hAt with hk; subst hk
    obtain ⟨cMid, kOrig', hLoc, hAtMid, hK', hNR⟩ := drain_orig_nonRestore (opEnv := opEnv) hK trivial hOrig
    cases hK' with
    | loopNext h1 h2 h3 h4 h5 h6 h7 hK2 =>
      have hRelMid := concStateRel_of_localTrace_orig hRel hLoc hOpt hAtMid (.returnOk (.loopNext h1 h2 h3 h4 h5 h6 h7 hK2))
      rcases hLoc with ⟨stps, hTr, _, _, _⟩
      exact ⟨stps ++ [(tid, false)], _, hTr.append (.single (.ret_loopNext_cons hAtMid)),
        concStateRel_setTask_sameShared hRelMid tid
          (.running h1 h2 h3 h5 (constEnvOk_set h4 h6) (envAgreeOn_set _ _ h7)
            (.loopNext h1 h2 h3 h4 h5 h6 h7 hK2))⟩
    | restoreEnv_orig _ => exact False.elim hNR
  | ret_joinLoop hAt hAll hZero =>
    rw [hOpt] at hAt; injection hAt with hAt; injection hAt with hk; subst hk
    obtain ⟨cMid, kOrig', hLoc, hAtMid, hK', hNR⟩ := drain_orig_nonRestore (opEnv := opEnv) hK trivial hOrig
    cases hK' with
    | joinLoop hK2 =>
      have hRelMid := concStateRel_of_localTrace_orig hRel hLoc hOpt hAtMid (.returnOk (.joinLoop hK2))
      rw [concStateRel_allDone (liftTaskRel_donePres allConsts) hRelMid] at hAll
      rw [concStateRel_firstFailureCode (liftTaskRel_donePres allConsts) hRelMid] at hZero
      rcases hLoc with ⟨stps, hTr, _, _, _⟩
      exact ⟨stps ++ [(tid, false)], _, hTr.append (.single (.ret_joinLoop hAtMid hAll hZero)),
        concStateRel_setTask_sameShared hRelMid tid (.returnOk hK2)⟩
    | restoreEnv_orig _ => exact False.elim hNR
  | _ => simp_all

private theorem liftStep_running_views {tid : TaskId} {isPar : Bool}
    {csOpt csOpt' csOrig : ConcState} {sOrig : Stmt} {envOpt envOrig : Env} {kOpt kOrig : List KontFrame}
    (hRel : ConcStateRel (LiftTaskRel allConsts) csOpt csOrig)
    (hOpt : csOpt.tasks[tid.id]? = some (.running (stripConsts sOrig).1 envOpt kOpt))
    (hOrig : csOrig.tasks[tid.id]? = some (.running sOrig envOrig kOrig))
    (hNC : stmtHasNoClosures sOrig = true) (hNd : (stmtBinders sOrig).Nodup)
    (hSub : ∀ p ∈ (stripConsts sOrig).2, p ∈ allConsts)
    (hDisj : ∀ v ∈ stmtBinders (stripConsts sOrig).1, v ∉ allConsts.map Prod.fst)
    (hConst : ConstEnvOk allConsts envOpt)
    (hAg : EnvAgreeOn (stmtFreeVars sOrig) envOpt envOrig)
    (hK : LiftKontRel allConsts kOpt kOrig)
    (hStep : NoFailStep opEnv tid isPar csOpt csOpt')
    (hIsView : match sOrig with
      | .makeBuffer _ _ _ _ _ | .cloneBuffer _ _ _ | .cropBuffer _ _ _ _
      | .cropDim _ _ _ _ _ | .sliceBuffer _ _ _ _ | .sliceDim _ _ _ _ _ | .transpose _ _ _ _ => True
      | _ => False) :
    ∃ stps csOrig', NoFailTrace opEnv stps csOrig csOrig' ∧
      ConcStateRel (LiftTaskRel allConsts) csOpt' csOrig' := by
  have hDone := concStateRel_isTaskDone (liftTaskRel_donePres allConsts) hRel
  have hSh := hRel.shared_eq
  cases sOrig with
  | makeBuffer sym base? es? dims body =>
    simp only [stmtHasNoClosures] at hNC
    have hNdB : (stmtBinders body).Nodup := (List.nodup_cons.mp hNd).2
    simp only [stripConsts, stmtBinders] at hSub hDisj hOpt; simp only [stmtFreeVars] at hAg
    cases hStep with
    | step_makeBuffer_ok hAt h1 h2 h3 h4 h5 =>
      rw [hOpt] at hAt; injection hAt with hAt; injection hAt with hSt he hk; cases hSt; subst he; subst hk
      rw [hDone, hSh, evalOptIntExpr_agreeOn_freeVars (envAgreeOn_append_right (envAgreeOn_append_left (envAgreeOn_append_left hAg)))] at h1
      rw [hDone, evalDimExprs_agreeOn_freeVars (envAgreeOn_append_right (envAgreeOn_append_left hAg))] at h3
      cases base? with
      | none =>
        exact ⟨[(tid, false)], _, .single (.step_makeBuffer_ok hOrig h1 h2 h3 h4 h5),
          concStateRel_setTask hRel tid (.running hNC hNdB hSub (fun v hv => hDisj v (List.mem_cons_of_mem _ hv))
            (constEnvOk_set (hDisj sym List.mem_cons_self) hConst) (envAgreeOn_set sym _ (envAgreeOn_append_right hAg)) (.restoreEnv_both hK))⟩
      | some be =>
        rcases h2 with ⟨bv, hbv, rfl⟩
        rw [hDone, evalExpr_agreeOn_freeVars (envAgreeOn_append_left (envAgreeOn_append_left (envAgreeOn_append_left hAg)))] at hbv
        exact ⟨[(tid, false)], _, .single (.step_makeBuffer_ok hOrig h1 ⟨bv, hbv, rfl⟩ h3 h4 h5),
          concStateRel_setTask hRel tid (.running hNC hNdB hSub (fun v hv => hDisj v (List.mem_cons_of_mem _ hv))
            (constEnvOk_set (hDisj sym List.mem_cons_self) hConst) (envAgreeOn_set sym _ (envAgreeOn_append_right hAg)) (.restoreEnv_both hK))⟩
    | _ => simp_all
  | cloneBuffer sym src body =>
    simp only [stmtHasNoClosures] at hNC
    simp only [stmtBinders, List.nodup_cons] at hNd; simp only [stripConsts, stmtBinders] at hSub hDisj hOpt; simp only [stmtFreeVars] at hAg
    cases hStep with
    | step_cloneBuffer hAt h1 =>
      rw [hOpt] at hAt; injection hAt with hAt; injection hAt with hSt he hk; cases hSt; subst he; subst hk
      rw [Env.lookupBuf, hAg src List.mem_cons_self] at h1
      exact ⟨[(tid, false)], _, .single (.step_cloneBuffer hOrig h1),
        concStateRel_setTask_sameShared hRel tid (.running hNC hNd.2 hSub (fun v hv => hDisj v (List.mem_cons_of_mem _ hv))
          (constEnvOk_set (hDisj sym List.mem_cons_self) hConst) (envAgreeOn_set sym _ (fun x hx => hAg x (List.mem_cons_of_mem _ hx))) (.restoreEnv_both hK))⟩
    | _ => simp_all
  | cropBuffer sym src bounds body =>
    simp only [stmtHasNoClosures] at hNC
    simp only [stmtBinders, List.nodup_cons] at hNd; simp only [stripConsts, stmtBinders] at hSub hDisj hOpt; simp only [stmtFreeVars] at hAg
    have hAgT : EnvAgreeOn (intervalListFreeVars bounds ++ (stmtFreeVars body).filter (· != sym)) envOpt envOrig := fun x hx => hAg x (List.mem_cons_of_mem _ hx)
    cases hStep with
    | step_cropBuffer hAt h1 h2 =>
      rw [hOpt] at hAt; injection hAt with hAt; injection hAt with hSt he hk; cases hSt; subst he; subst hk
      rw [Env.lookupBuf, hAg src List.mem_cons_self] at h1
      rw [hDone, hSh, evalOptIntervalList_agreeOn_freeVars (envAgreeOn_append_left hAgT)] at h2
      exact ⟨[(tid, false)], _, .single (.step_cropBuffer hOrig h1 h2),
        concStateRel_setTask hRel tid (.running hNC hNd.2 hSub (fun v hv => hDisj v (List.mem_cons_of_mem _ hv))
          (constEnvOk_set (hDisj sym List.mem_cons_self) hConst) (envAgreeOn_set sym _ (envAgreeOn_append_right hAgT)) (.restoreEnv_both hK))⟩
    | _ => simp_all
  | cropDim sym src dim bounds body =>
    simp only [stmtHasNoClosures] at hNC
    simp only [stmtBinders, List.nodup_cons] at hNd; simp only [stripConsts, stmtBinders] at hSub hDisj hOpt; simp only [stmtFreeVars] at hAg
    have hAgT : EnvAgreeOn (intervalFreeVars bounds ++ (stmtFreeVars body).filter (· != sym)) envOpt envOrig := fun x hx => hAg x (List.mem_cons_of_mem _ hx)
    cases hStep with
    | step_cropDim hAt h1 h2 =>
      rw [hOpt] at hAt; injection hAt with hAt; injection hAt with hSt he hk; cases hSt; subst he; subst hk
      rw [Env.lookupBuf, hAg src List.mem_cons_self] at h1
      rw [hDone, hSh, evalIntervalExprWithDefault_agreeOn_freeVars (envAgreeOn_append_left hAgT)] at h2
      exact ⟨[(tid, false)], _, .single (.step_cropDim hOrig h1 h2),
        concStateRel_setTask hRel tid (.running hNC hNd.2 hSub (fun v hv => hDisj v (List.mem_cons_of_mem _ hv))
          (constEnvOk_set (hDisj sym List.mem_cons_self) hConst) (envAgreeOn_set sym _ (envAgreeOn_append_right hAgT)) (.restoreEnv_both hK))⟩
    | _ => simp_all
  | sliceBuffer sym src atCoords body =>
    simp only [stmtHasNoClosures] at hNC
    simp only [stmtBinders, List.nodup_cons] at hNd; simp only [stripConsts, stmtBinders] at hSub hDisj hOpt; simp only [stmtFreeVars] at hAg
    have hAgT : EnvAgreeOn (exprOptListFreeVars atCoords ++ (stmtFreeVars body).filter (· != sym)) envOpt envOrig := fun x hx => hAg x (List.mem_cons_of_mem _ hx)
    cases hStep with
    | step_sliceBuffer hAt h1 h2 =>
      rw [hOpt] at hAt; injection hAt with hAt; injection hAt with hSt he hk; cases hSt; subst he; subst hk
      rw [Env.lookupBuf, hAg src List.mem_cons_self] at h1
      rw [hDone, hSh, evalOptIntExprList_agreeOn_freeVars (envAgreeOn_append_left hAgT)] at h2
      exact ⟨[(tid, false)], _, .single (.step_sliceBuffer hOrig h1 h2),
        concStateRel_setTask hRel tid (.running hNC hNd.2 hSub (fun v hv => hDisj v (List.mem_cons_of_mem _ hv))
          (constEnvOk_set (hDisj sym List.mem_cons_self) hConst) (envAgreeOn_set sym _ (envAgreeOn_append_right hAgT)) (.restoreEnv_both hK))⟩
    | _ => simp_all
  | sliceDim sym src dim atCoord body =>
    simp only [stmtHasNoClosures] at hNC
    simp only [stmtBinders, List.nodup_cons] at hNd; simp only [stripConsts, stmtBinders] at hSub hDisj hOpt; simp only [stmtFreeVars] at hAg
    have hAgT : EnvAgreeOn (exprFreeVars atCoord ++ (stmtFreeVars body).filter (· != sym)) envOpt envOrig := fun x hx => hAg x (List.mem_cons_of_mem _ hx)
    cases hStep with
    | step_sliceDim hAt h1 h2 =>
      rw [hOpt] at hAt; injection hAt with hAt; injection hAt with hSt he hk; cases hSt; subst he; subst hk
      rw [Env.lookupBuf, hAg src List.mem_cons_self] at h1
      rw [hDone, hSh, evalIntExpr_agreeOn_freeVars (envAgreeOn_append_left hAgT)] at h2
      exact ⟨[(tid, false)], _, .single (.step_sliceDim hOrig h1 h2),
        concStateRel_setTask hRel tid (.running hNC hNd.2 hSub (fun v hv => hDisj v (List.mem_cons_of_mem _ hv))
          (constEnvOk_set (hDisj sym List.mem_cons_self) hConst) (envAgreeOn_set sym _ (envAgreeOn_append_right hAgT)) (.restoreEnv_both hK))⟩
    | _ => simp_all
  | transpose sym src dims body =>
    simp only [stmtHasNoClosures] at hNC
    simp only [stmtBinders, List.nodup_cons] at hNd; simp only [stripConsts, stmtBinders] at hSub hDisj hOpt; simp only [stmtFreeVars] at hAg
    cases hStep with
    | step_transpose hAt h1 =>
      rw [hOpt] at hAt; injection hAt with hAt; injection hAt with hSt he hk; cases hSt; subst he; subst hk
      rw [Env.lookupBuf, hAg src List.mem_cons_self] at h1
      exact ⟨[(tid, false)], _, .single (.step_transpose hOrig h1),
        concStateRel_setTask_sameShared hRel tid (.running hNC hNd.2 hSub (fun v hv => hDisj v (List.mem_cons_of_mem _ hv))
          (constEnvOk_set (hDisj sym List.mem_cons_self) hConst) (envAgreeOn_set sym _ (fun x hx => hAg x (List.mem_cons_of_mem _ hx))) (.restoreEnv_both hK))⟩
    | _ => simp_all
  | _ => exact False.elim hIsView

private theorem liftStep_running_direct {tid : TaskId} {isPar : Bool}
    {csOpt csOpt' csOrig : ConcState} {sOrig : Stmt} {envOpt envOrig : Env} {kOpt kOrig : List KontFrame}
    (hRel : ConcStateRel (LiftTaskRel allConsts) csOpt csOrig)
    (hOpt : csOpt.tasks[tid.id]? = some (.running (stripConsts sOrig).1 envOpt kOpt))
    (hOrig : csOrig.tasks[tid.id]? = some (.running sOrig envOrig kOrig))
    (hNotDrop : isDroppedLet sOrig = false)
    (hNC : stmtHasNoClosures sOrig = true) (hNd : (stmtBinders sOrig).Nodup)
    (hSub : ∀ p ∈ (stripConsts sOrig).2, p ∈ allConsts)
    (hDisj : ∀ v ∈ stmtBinders (stripConsts sOrig).1, v ∉ allConsts.map Prod.fst)
    (hConst : ConstEnvOk allConsts envOpt)
    (hAg : EnvAgreeOn (stmtFreeVars sOrig) envOpt envOrig)
    (hK : LiftKontRel allConsts kOpt kOrig)
    (hStep : NoFailStep opEnv tid isPar csOpt csOpt') :
    ∃ stps csOrig', NoFailTrace opEnv stps csOrig csOrig' ∧
      ConcStateRel (LiftTaskRel allConsts) csOpt' csOrig' := by
  have hDone := concStateRel_isTaskDone (liftTaskRel_donePres allConsts) hRel
  have hSh := hRel.shared_eq
  cases sOrig with
  | nop =>
    cases hStep with
    | step_nop hAt =>
      simp only [stripConsts] at hOpt; rw [hOpt] at hAt; injection hAt with hAt; injection hAt with _ _ hk; subst hk
      exact ⟨[(tid, false)], _, .single (.step_nop hOrig), concStateRel_setTask_sameShared hRel tid (.returnOk hK)⟩
    | _ => simp_all [stripConsts]
  | callStmt opId ins outs scalars attrs =>
    simp only [stmtFreeVars] at hAg
    cases hStep with
    | step_call_ok hAt h1 h2 h3 h4 h5 =>
      simp only [stripConsts] at hOpt; rw [hOpt] at hAt; injection hAt with hAt; injection hAt with hSt he hk; cases hSt; subst he; subst hk
      rw [lookupBuffers_agreeOn (envAgreeOn_append_left (envAgreeOn_append_left hAg))] at h1
      rw [lookupBuffers_agreeOn (envAgreeOn_append_right (envAgreeOn_append_left hAg))] at h2
      rw [hDone, hSh, evalIntExprList_agreeOn_freeVars (envAgreeOn_append_right hAg)] at h3
      exact ⟨[(tid, false)], _, .single (.step_call_ok hOrig h1 h2 h3 h4 h5), concStateRel_setTask hRel tid (.returnOk hK)⟩
    | _ => simp_all [stripConsts]
  | copyStmt copyOp src srcX dstV dstX pad? =>
    simp only [stmtFreeVars] at hAg
    cases hStep with
    | step_copy hAt h1 h2 h3 h4 =>
      simp only [stripConsts] at hOpt; rw [hOpt] at hAt; injection hAt with hAt; injection hAt with hSt he hk; cases hSt; subst he; subst hk
      rw [Env.lookupBuf, hAg src (by simp)] at h1
      rw [Env.lookupBuf, hAg dstV (by simp)] at h2
      rw [hDone, hSh, execCopyStmt_agreeOn_freeVars (envAgreeOn_append_right hAg)] at h4
      cases pad? with
      | none =>
        exact ⟨[(tid, false)], _, .single (.step_copy hOrig h1 h2 h3 h4), concStateRel_setTask hRel tid (.returnOk hK)⟩
      | some pv =>
        rcases h3 with ⟨pb, hpb, rfl⟩
        rw [Env.lookupBuf, hAg pv (by simp)] at hpb
        exact ⟨[(tid, false)], _, .single (.step_copy hOrig h1 h2 ⟨pb, hpb, rfl⟩ h4), concStateRel_setTask hRel tid (.returnOk hK)⟩
    | _ => simp_all [stripConsts]
  | letStmt lets body isCl isCo maxS =>
    cases isCl with
    | true => simp [stmtHasNoClosures] at hNC
    | false =>
      simp only [isDroppedLet] at hNotDrop
      simp only [stmtHasNoClosures, Bool.not_false, Bool.true_and] at hNC
      simp only [stmtBinders] at hNd; have hNdL := (List.nodup_append.mp hNd).1; have hNdB := (List.nodup_append.mp hNd).2.1
      simp only [stmtFreeVars, Bool.false_eq_true, ↓reduceIte] at hAg
      simp only [stripConsts, Bool.false_eq_true, ↓reduceIte, hNotDrop, stmtBinders] at hSub hDisj hOpt
      cases hStep with
      | step_let hAt h1 =>
        rw [hOpt] at hAt; injection hAt with hAt; injection hAt with hSt he hk; cases hSt; subst he; subst hk
        rw [hDone, hSh] at h1
        have hPart := partitionConstLets_eval (fnEnv := opEnv.exprFns) (td := csOrig.isTaskDone)
          (allConsts := allConsts) (bodyFVs := stmtFreeVars body) (st := csOrig.shared)
          hNdL (fun p hp => hSub p (List.mem_append_left _ hp)) (fun v hv => hDisj v (List.mem_append_left _ hv)) hConst hAg
        obtain ⟨envOrig', hEvOrig, hCB, hAgB⟩ := hPart.1 h1
        refine ⟨[(tid, false)], _, .single (.step_let hOrig hEvOrig), ?_⟩
        simp only [applyLetEnv, Bool.false_eq_true, ↓reduceIte]
        exact concStateRel_setTask hRel tid (.running hNC hNdB (fun p hp => hSub p (List.mem_append_right _ hp))
          (fun v hv => hDisj v (List.mem_append_right _ hv)) hCB hAgB (.restoreEnv_both hK))
      | _ => simp_all
  | block ss =>
    cases hStep with
    | step_block hAt =>
      simp only [stripConsts] at hOpt; rw [hOpt] at hAt; injection hAt with hAt; injection hAt with hSt he hk; cases hSt; subst he; subst hk
      exact ⟨[(tid, false)], _, .single (.step_block hOrig),
        concStateRel_setTask_sameShared hRel tid (.returnOk (.seq hNC hNd hSub hDisj hConst hAg hK))⟩
    | _ => simp_all [stripConsts]
  | loop sym mw bounds step? body =>
    simp only [stmtHasNoClosures] at hNC
    simp only [stmtBinders, List.nodup_cons] at hNd; simp only [stripConsts, stmtBinders] at hSub hDisj hOpt; simp only [stmtFreeVars] at hAg
    cases hStep with
    | step_loop_serial hAt h1 h2 h3 h4 =>
      rw [hOpt] at hAt; injection hAt with hAt; injection hAt with hSt he hk; cases hSt; subst he; subst hk
      rw [hDone, hSh, evalIntExpr_agreeOn_freeVars (envAgreeOn_append_left (envAgreeOn_append_left (envAgreeOn_append_left hAg)))] at h1
      rw [hDone, evalIntervalExpr_agreeOn_freeVars (envAgreeOn_append_right (envAgreeOn_append_left (envAgreeOn_append_left hAg)))] at h2
      rw [hDone, evalOptIntExpr_agreeOn_freeVars (envAgreeOn_append_right (envAgreeOn_append_left hAg))] at h3
      exact ⟨[(tid, false)], _, .single (.step_loop_serial hOrig h1 h2 h3 h4),
        concStateRel_setTask hRel tid (.returnOk (.loopNext hNC hNd.2 hSub (hDisj sym List.mem_cons_self)
          (fun v hv => hDisj v (List.mem_cons_of_mem _ hv)) hConst (envAgreeOn_append_right hAg) hK))⟩
    | step_loop_parallel hAt h1 h2 h3 h4 h5 h6 =>
      rw [hOpt] at hAt; injection hAt with hAt; injection hAt with hSt he hk; cases hSt; subst he; subst hk
      rw [hDone, hSh, evalIntExpr_agreeOn_freeVars (envAgreeOn_append_left (envAgreeOn_append_left (envAgreeOn_append_left hAg)))] at h1
      rw [hDone, evalIntervalExpr_agreeOn_freeVars (envAgreeOn_append_right (envAgreeOn_append_left (envAgreeOn_append_left hAg)))] at h2
      rw [hDone, evalOptIntExpr_agreeOn_freeVars (envAgreeOn_append_right (envAgreeOn_append_left hAg))] at h3
      have hNCOpt := ((stripConsts_props_all { inputs := [], outputs := [], buffers := [], funcs := [] }).1 body).2.1 hNC
      exact ⟨[(tid, true)], _, .single (.step_loop_parallel hOrig h1 h2 h3 h4 h5 h6),
        concStateRel_spawnParallelLoop hRel hNCOpt hNC (fun _ => .returnOk (.joinLoop hK))
          (fun i => .running hNC hNd.2 hSub (fun v hv => hDisj v (List.mem_cons_of_mem _ hv))
            (constEnvOk_set (hDisj sym List.mem_cons_self) hConst) (envAgreeOn_set sym (.int i) (envAgreeOn_append_right hAg)) .nil)⟩
    | _ => simp_all
  | allocate sym storage es dims body =>
    simp only [stmtHasNoClosures] at hNC
    simp only [stmtBinders, List.nodup_cons] at hNd; simp only [stripConsts, stmtBinders] at hSub hDisj hOpt; simp only [stmtFreeVars] at hAg
    cases hStep with
    | step_allocate_ok hAt h1 h2 h3 h4 h5 =>
      rw [hOpt] at hAt; injection hAt with hAt; injection hAt with hSt he hk; cases hSt; subst he; subst hk
      rw [hDone, hSh, evalIntExpr_agreeOn_freeVars (envAgreeOn_append_left (envAgreeOn_append_left hAg))] at h1
      rw [hDone, evalDimExprs_agreeOn_freeVars (envAgreeOn_append_right (envAgreeOn_append_left hAg))] at h2
      exact ⟨[(tid, false)], _, .single (.step_allocate_ok hOrig h1 h2 h3 h4 h5),
        concStateRel_setTask hRel tid (.running hNC hNd.2 hSub (fun v hv => hDisj v (List.mem_cons_of_mem _ hv))
          (constEnvOk_set (hDisj sym List.mem_cons_self) hConst) (envAgreeOn_set sym _ (envAgreeOn_append_right hAg)) (.freeOnExit hK))⟩
    | _ => simp_all
  | makeBuffer _ _ _ _ _ | cloneBuffer _ _ _ | cropBuffer _ _ _ _
  | cropDim _ _ _ _ _ | sliceBuffer _ _ _ _ | sliceDim _ _ _ _ _ | transpose _ _ _ _ =>
    exact liftStep_running_views hRel hOpt hOrig hNC hNd hSub hDisj hConst hAg hK hStep trivial
  | async _ _ _ => simp only [stripConsts] at hOpt; cases hStep <;> simp_all
  | check cond =>
    cases hStep with
    | step_check_pass hAt h1 h2 =>
      simp only [stripConsts] at hOpt; rw [hOpt] at hAt; injection hAt with hAt; injection hAt with hSt he hk; cases hSt; subst he; subst hk
      rw [hDone, hSh, evalExpr_agreeOn_freeVars hAg] at h1
      exact ⟨[(tid, false)], _, .single (.step_check_pass hOrig h1 h2), concStateRel_setTask hRel tid (.returnOk hK)⟩
    | _ => simp_all [stripConsts]

private theorem liftStep_sim {tid : TaskId} {isPar : Bool} {csOpt csOpt' csOrig : ConcState}
    (hRel : ConcStateRel (LiftTaskRel allConsts) csOpt csOrig)
    (hStep : NoFailStep opEnv tid isPar csOpt csOpt') :
    ∃ stps csOrig', NoFailTrace opEnv stps csOrig csOrig' ∧
      ConcStateRel (LiftTaskRel allConsts) csOpt' csOrig' := by
  have hAtOpt : ∃ tsOpt, csOpt.tasks[tid.id]? = some tsOpt := by cases hStep <;> exact ⟨_, ‹_›⟩
  obtain ⟨tsOpt, hOpt⟩ := hAtOpt
  obtain ⟨tsOrig, hOrig, hTR⟩ := concStateRel_get_orig hRel hOpt
  cases hTR with
  | done _ => cases hStep <;> simp_all
  | returnOk hK => exact liftStep_returnOk hRel hOpt hOrig hK hStep
  | running hNC hNd hSub hDisj hConst hAg hK =>
    obtain ⟨cMid, sMid, eMid, kMid, hLoc, hAtMid, hEqS, hDr, hNC2, hNd2, hSub2, hDisj2, hAg2, hK2⟩ :=
      drain_orig_dropped_lets (opEnv := opEnv) hOrig hNC hNd hSub hDisj hConst hAg hK
    rw [← hEqS] at hOpt
    have hRelMid := concStateRel_of_localTrace_orig hRel hLoc hOpt hAtMid
      (.running hNC2 hNd2 hSub2 hDisj2 hConst hAg2 hK2)
    obtain ⟨stps2, cFinal, hTr2, hRelF⟩ :=
      liftStep_running_direct hRelMid hOpt hAtMid hDr hNC2 hNd2 hSub2 hDisj2 hConst hAg2 hK2 hStep
    rcases hLoc with ⟨stps1, hTr1, _, _, _⟩
    exact ⟨stps1 ++ stps2, cFinal, hTr1.append hTr2, hRelF⟩

end LiftStepSim

/-! ### Section 5: Top-Level Concurrent Soundness for `liftConstants` -/

theorem liftConstants_noFail_sound {opEnv : OpEnv} {s : Stmt} {extSyms : List Var} {env : Env}
    {st₀ : RuntimeState} {steps : List (TaskId × Bool)} {csF : ConcState}
    (hNoCl : stmtHasNoClosures s = true)
    (hUniq : StmtBindersUnique extSyms s)
    (hTr : NoFailTrace opEnv steps { tasks := [.running (liftConstants s) env []], shared := st₀ } csF)
    (hDone : csF.tasks[0]? = some (.done 0)) :
    ∃ steps' csF',
      NoFailTrace opEnv steps' { tasks := [.running s env []], shared := st₀ } csF' ∧
      csF'.tasks[0]? = some (.done 0) ∧
      ((∀ t ∈ csF.tasks, t = .done 0) → ∀ t ∈ csF'.tasks, t = .done 0) ∧
      csF'.shared = csF.shared := by
  unfold liftConstants at hTr; dsimp only at hTr
  cases hEmp : (stripConsts s).2.isEmpty with
  | true =>
    simp only [hEmp, ↓reduceIte] at hTr
    exact ⟨steps, csF, hTr, hDone, id, rfl⟩
  | false =>
    simp only [hEmp, Bool.false_eq_true, ↓reduceIte] at hTr
    cases hTr with
    | nil _ => simp at hDone
    | cons hFirst hRest =>
      rename_i tid _ _ _
      cases tid with | mk tidId =>
      cases tidId with
      | succ k =>
        exfalso; cases hFirst <;> simp at *
      | zero =>
        cases hFirst with
        | step_let hAt hEv =>
          simp only [List.getElem?_cons_zero, Option.some.injEq, TaskStatus.running.injEq] at hAt
          rcases hAt with ⟨hSt, rfl, rfl⟩; cases hSt
          have hProps := ((stripConsts_props_all { inputs := [], outputs := [], buffers := [], funcs := [] }).1 s).1
          obtain ⟨envOpt, hEvC, hConst, hPres⟩ :=
            evalLetExprBindings_consts (fnEnv := opEnv.exprFns) (td := ({ tasks := _, shared := st₀ } : ConcState).isTaskDone)
              (env := env) (st := st₀) hProps.lifted_const (hProps.lifted_nodup hUniq.nodup)
          rw [hEvC] at hEv; injection hEv with hEv; injection hEv with hEnvEq hStEq; subst hEnvEq; subst hStEq
          simp only [applyLetEnv, Bool.false_eq_true, ↓reduceIte, ConcState.setTask, List.set_cons_zero] at hRest
          have hAg : EnvAgreeOn (stmtFreeVars s) envOpt env := fun x hx =>
            hPres x fun hm => hUniq.disj_fvs x (hProps.lifted_sub x hm) hx
          have hInit : ConcStateRel (LiftTaskRel (stripConsts s).2)
              { tasks := [.running (stripConsts s).1 envOpt [.restoreEnv env]], shared := st₀ }
              { tasks := [.running s env []], shared := st₀ } := by
            refine ⟨rfl, rfl, fun i a b ha hb => ?_⟩
            cases i with
            | zero =>
              simp only [List.getElem?_cons_zero, Option.some.injEq] at ha hb; subst ha; subst hb
              exact .running hNoCl hUniq.nodup (fun _ hp => hp) (hProps.out_disj_lifted hUniq.nodup)
                hConst hAg (.restoreEnv_opt .nil)
            | succ _ => simp at ha
          exact concStateRel_noFailTrace_lift (fun _ h => by cases h; rfl) liftStep_sim hInit hRest hDone
        | _ => simp_all

end Slinky.Builder
