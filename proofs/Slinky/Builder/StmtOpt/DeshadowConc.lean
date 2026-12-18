/-
Concurrent soundness (`deshadow_noFail_sound`) and `stmtSyncWellFormed` preservation
(`deshadow_syncWellFormed`) for `deshadow`.

Uses a 1-to-1 lockstep backward simulation on `NoFailTrace opEnv` built on `ConcStateRel`.
-/

module

public import Slinky.Builder.StmtOpt.Deshadow
public import Slinky.Builder.StmtOpt.ConcSim

@[expose] public section

namespace Slinky.Builder

/-! ### Section 1: `stmtSyncWellFormed` Preservation -/

theorem renameExpr_isPure_all :
    (∀ (e : Expr) (ren : VarRen), isPureExpr (renameExpr ren e) = isPureExpr e) ∧
    (∀ (lets : List (Var × Expr)) (ren : VarRen), isPureExprLets (renameExprLets ren lets).1 = isPureExprLets lets) ∧
    (∀ (es : List (Option Expr)) (ren : VarRen), isPureExprOptList (renameExprOptList ren es) = isPureExprOptList es) ∧
    (∀ (es : List Expr) (ren : VarRen), isPureExprList (renameExprList ren es) = isPureExprList es) := by
  suffices h : ∀ n : Nat,
      (∀ (e : Expr), sizeOf e ≤ n → ∀ ren, isPureExpr (renameExpr ren e) = isPureExpr e) ∧
      (∀ (ls : List (Var × Expr)), sizeOf ls ≤ n → ∀ ren, isPureExprLets (renameExprLets ren ls).1 = isPureExprLets ls) ∧
      (∀ (es : List (Option Expr)), sizeOf es ≤ n → ∀ ren, isPureExprOptList (renameExprOptList ren es) = isPureExprOptList es) ∧
      (∀ (es : List Expr), sizeOf es ≤ n → ∀ ren, isPureExprList (renameExprList ren es) = isPureExprList es) by
    exact ⟨fun e => (h (sizeOf e)).1 e le_rfl, fun ls => (h (sizeOf ls)).2.1 ls le_rfl,
      fun es => (h (sizeOf es)).2.2.1 es le_rfl, fun es => (h (sizeOf es)).2.2.2 es le_rfl⟩
  intro n; induction n using Nat.strong_induction_on with
  | ind n ih =>
    refine ⟨?_, ?_, ?_, ?_⟩
    · intro e hle ren; cases e with
      | var _ | bufField _ _ | const _ | constBuf _ => rfl
      | letE lets body =>
        have h1 := (ih _ (by simp at hle; omega)).2.1 lets le_rfl ren
        have h2 := (ih _ (by simp at hle; omega)).1 body le_rfl (renameExprLets ren lets).2
        simp only [renameExpr, isPureExpr, h1, h2]
      | binOp _ a b =>
        have h1 := (ih _ (by simp at hle; omega)).1 a le_rfl ren
        have h2 := (ih _ (by simp at hle; omega)).1 b le_rfl ren
        simp only [renameExpr, isPureExpr, h1, h2]
      | not a =>
        have h1 := (ih _ (by simp at hle; omega)).1 a le_rfl ren
        simp only [renameExpr, isPureExpr, h1]
      | select c t f =>
        have h1 := (ih _ (by simp at hle; omega)).1 c le_rfl ren
        have h2 := (ih _ (by simp at hle; omega)).1 t le_rfl ren
        have h3 := (ih _ (by simp at hle; omega)).1 f le_rfl ren
        simp only [renameExpr, isPureExpr, h1, h2, h3]
      | intrinsic fn args =>
        have h1 := (ih _ (by simp at hle; omega)).2.2.1 args le_rfl ren
        simp only [renameExpr, isPureExpr, h1]
      | call _ args =>
        have h1 := (ih _ (by simp at hle; omega)).2.2.2 args le_rfl ren
        simp only [renameExpr, isPureExpr, h1]
    · intro ls hle ren; cases ls with
      | nil => rfl
      | cons p rest =>
        rcases p with ⟨v, e⟩
        have h1 := (ih _ (by simp at hle; omega)).1 e le_rfl ren
        have h2 := (ih _ (by simp at hle; omega)).2.1 rest le_rfl (ren.set v v)
        simp only [renameExprLets, isPureExprLets, h1, h2]
    · intro es hle ren; cases es with
      | nil => rfl
      | cons o rest =>
        cases o with
        | none =>
          have h1 := (ih _ (by simp at hle; omega)).2.2.1 rest le_rfl ren
          simp only [renameExprOptList, isPureExprOptList, h1]
        | some e =>
          have h1 := (ih _ (by simp at hle; omega)).1 e le_rfl ren
          have h2 := (ih _ (by simp at hle; omega)).2.2.1 rest le_rfl ren
          simp only [renameExprOptList, isPureExprOptList, h1, h2]
    · intro es hle ren; cases es with
      | nil => rfl
      | cons e rest =>
        have h1 := (ih _ (by simp at hle; omega)).1 e le_rfl ren
        have h2 := (ih _ (by simp at hle; omega)).2.2.2 rest le_rfl ren
        simp only [renameExprList, isPureExprList, h1, h2]

theorem renameOptExpr_isPure (ren : VarRen) (o : Option Expr) :
    isPureOptExpr (renameOptExpr ren o) = isPureOptExpr o := by
  cases o with | none => rfl | some e => exact renameExpr_isPure_all.1 e ren

theorem renameIntervalExpr_isPure (ren : VarRen) (iv : IntervalExpr) :
    isPureIntervalExpr (renameIntervalExpr ren iv) = isPureIntervalExpr iv := by
  simp [renameIntervalExpr, isPureIntervalExpr, renameOptExpr_isPure]

theorem renameDimExpr_isPure (ren : VarRen) (d : DimExpr) :
    isPureDimExpr (renameDimExpr ren d) = isPureDimExpr d := by
  simp [renameDimExpr, isPureDimExpr, renameIntervalExpr_isPure, renameOptExpr_isPure]

theorem renameExpr_isSyncCheck (ren : VarRen) {e : Expr} (h : isSyncCheckExpr e = true) :
    isSyncCheckExpr (renameExpr ren e) = true := by
  simp only [isSyncCheckExpr, Bool.or_eq_true] at h ⊢
  rcases h with hP | hS
  · exact Or.inl (by rw [renameExpr_isPure_all.1]; exact hP)
  · cases e with
    | intrinsic fn args =>
      simp only [renameExpr, renameExpr_isPure_all.2.2.1] at hS ⊢; exact Or.inr hS
    | _ => simp at hS

private theorem deshadowLetBindings_isPure :
    ∀ (lets : List (Var × Expr)) (ren : VarRen) (st : DeshadowSt),
      isPureExprLets lets = true → isPureExprLets (deshadowLetBindings ren st lets).1 = true
  | [], _, _, _ => rfl
  | (v, e) :: rest, ren, st, h => by
    simp only [isPureExprLets, Bool.and_eq_true] at h
    simp only [deshadowLetBindings, isPureExprLets, Bool.and_eq_true, renameExpr_isPure_all.1]
    exact ⟨h.1, deshadowLetBindings_isPure rest _ _ h.2⟩

theorem deshadow_syncWellFormed {s : Stmt} {extSyms : List Var}
    (h : stmtSyncWellFormed s = true) : stmtSyncWellFormed (deshadow s extSyms) = true := by
  suffices ∀ n : Nat,
      (∀ (s : Stmt), sizeOf s ≤ n → ∀ ren st, stmtSyncWellFormed s = true →
        stmtSyncWellFormed (deshadowAux ren st s).1 = true) ∧
      (∀ (ss : List Stmt), sizeOf ss ≤ n → ∀ ren st, stmtListSyncWellFormed ss = true →
        stmtListSyncWellFormed (deshadowListAux ren st ss).1 = true) by
    exact (this (sizeOf s)).1 s le_rfl _ _ h
  intro n; induction n using Nat.strong_induction_on with
  | ind n ih =>
    constructor
    · intro s hle ren st hW
      cases s with
      | nop => rfl
      | async _ _ _ => simp [stmtSyncWellFormed] at hW
      | callStmt _ _ _ sc _ => simpa [deshadowAux, stmtSyncWellFormed, renameExpr_isPure_all.2.2.2] using hW
      | copyStmt _ _ srcX _ dstX _ => simpa [deshadowAux, stmtSyncWellFormed, renameExpr_isPure_all.2.2.2] using hW
      | check cond => exact renameExpr_isSyncCheck ren hW
      | letStmt lets body isCl isCo maxS =>
        cases isCl with
        | true => exact hW
        | false =>
          simp only [stmtSyncWellFormed, Bool.and_eq_true] at hW
          simp only [deshadowAux, Bool.false_eq_true, ↓reduceIte, stmtSyncWellFormed, Bool.and_eq_true]
          exact ⟨deshadowLetBindings_isPure lets ren st hW.1,
            (ih _ (by simp at hle; omega)).1 body le_rfl _ _ hW.2⟩
      | block ss => exact (ih _ (by simp at hle; omega)).2 ss le_rfl ren st hW
      | loop sym mw bounds step? body =>
        simp only [stmtSyncWellFormed, Bool.and_eq_true] at hW
        simp only [deshadowAux, stmtSyncWellFormed, Bool.and_eq_true, renameExpr_isPure_all.1,
          renameIntervalExpr_isPure, renameOptExpr_isPure]
        exact ⟨hW.1, (ih _ (by simp at hle; omega)).1 body le_rfl _ _ hW.2⟩
      | allocate sym _ es dims body =>
        simp only [stmtSyncWellFormed, Bool.and_eq_true] at hW
        simp only [deshadowAux, stmtSyncWellFormed, Bool.and_eq_true, renameExpr_isPure_all.1,
          renameDimExprs, List.all_map]
        exact ⟨⟨hW.1.1, by simpa [Function.comp, renameDimExpr_isPure] using hW.1.2⟩,
          (ih _ (by simp at hle; omega)).1 body le_rfl _ _ hW.2⟩
      | makeBuffer sym base? es? dims body =>
        simp only [stmtSyncWellFormed, Bool.and_eq_true] at hW
        simp only [deshadowAux, stmtSyncWellFormed, Bool.and_eq_true, renameOptExpr_isPure,
          renameDimExprs, List.all_map]
        exact ⟨⟨hW.1.1, by simpa [Function.comp, renameDimExpr_isPure] using hW.1.2⟩,
          (ih _ (by simp at hle; omega)).1 body le_rfl _ _ hW.2⟩
      | cloneBuffer _ _ body | transpose _ _ _ body =>
        exact (ih _ (by simp at hle; omega)).1 body le_rfl _ _ hW
      | cropBuffer _ _ bounds body =>
        simp only [stmtSyncWellFormed, Bool.and_eq_true] at hW
        simp only [deshadowAux, stmtSyncWellFormed, Bool.and_eq_true, renameBoxExpr, List.all_map]
        exact ⟨by simpa [Function.comp, renameIntervalExpr_isPure] using hW.1,
          (ih _ (by simp at hle; omega)).1 body le_rfl _ _ hW.2⟩
      | cropDim _ _ _ bounds body =>
        simp only [stmtSyncWellFormed, Bool.and_eq_true] at hW
        simp only [deshadowAux, stmtSyncWellFormed, Bool.and_eq_true, renameIntervalExpr_isPure]
        exact ⟨hW.1, (ih _ (by simp at hle; omega)).1 body le_rfl _ _ hW.2⟩
      | sliceBuffer _ _ atCoords body =>
        simp only [stmtSyncWellFormed, Bool.and_eq_true] at hW
        simp only [deshadowAux, stmtSyncWellFormed, Bool.and_eq_true, renameExpr_isPure_all.2.2.1]
        exact ⟨hW.1, (ih _ (by simp at hle; omega)).1 body le_rfl _ _ hW.2⟩
      | sliceDim _ _ _ atCoord body =>
        simp only [stmtSyncWellFormed, Bool.and_eq_true] at hW
        simp only [deshadowAux, stmtSyncWellFormed, Bool.and_eq_true, renameExpr_isPure_all.1]
        exact ⟨hW.1, (ih _ (by simp at hle; omega)).1 body le_rfl _ _ hW.2⟩
    · intro ss hle ren st hW
      cases ss with
      | nil => rfl
      | cons s rest =>
        simp only [stmtListSyncWellFormed, Bool.and_eq_true] at hW
        simp only [deshadowListAux, stmtListSyncWellFormed, Bool.and_eq_true]
        exact ⟨(ih _ (by simp at hle; omega)).1 s le_rfl _ _ hW.1,
          (ih _ (by simp at hle; omega)).2 rest le_rfl _ _ hW.2⟩

/-! ### Section 2: Lockstep Concurrent Simulation Relation -/

/-- Continuation correspondence between deshadowed and original concurrent tasks. -/
inductive DeshadowKontRel (baseId : Nat) : List KontFrame → List KontFrame → Prop where
  | nil : DeshadowKontRel baseId [] []
  | seq {ren dst ss envOpt envOrig kOpt kOrig} :
      stmtListHasNoClosures ss = true →
      stmtListMaxVarId ss < baseId →
      DeshadowPre baseId ren dst (stmtListFreeVars ss) →
      EnvRenRel (stmtListFreeVars ss) ren envOpt envOrig →
      DeshadowKontRel baseId kOpt kOrig →
      DeshadowKontRel baseId
        (.seq (deshadowListAux ren dst ss).1 envOpt :: kOpt)
        (.seq ss envOrig :: kOrig)
  | restoreEnv {savedOpt savedOrig kOpt kOrig} :
      DeshadowKontRel baseId kOpt kOrig →
      DeshadowKontRel baseId (.restoreEnv savedOpt :: kOpt) (.restoreEnv savedOrig :: kOrig)
  | freeOnExit {id savedOpt savedOrig kOpt kOrig} :
      DeshadowKontRel baseId kOpt kOrig →
      DeshadowKontRel baseId (.freeOnExit id savedOpt :: kOpt) (.freeOnExit id savedOrig :: kOrig)
  | loopNext {ren dst sym iters body savedOpt savedOrig kOpt kOrig} :
      stmtHasNoClosures body = true →
      sym.id < baseId →
      stmtMaxVarId body < baseId →
      DeshadowPre baseId ren dst ((stmtFreeVars body).filter (· != sym)) →
      EnvRenRel ((stmtFreeVars body).filter (· != sym)) ren savedOpt savedOrig →
      DeshadowKontRel baseId kOpt kOrig →
      DeshadowKontRel baseId
        (.loopNext (allocBinder dst sym).1 iters
          (deshadowAux (ren.set sym (allocBinder dst sym).1) (allocBinder dst sym).2 body).1 savedOpt :: kOpt)
        (.loopNext sym iters body savedOrig :: kOrig)
  | joinLoop {children savedOpt savedOrig kOpt kOrig} :
      DeshadowKontRel baseId kOpt kOrig →
      DeshadowKontRel baseId (.joinLoop children savedOpt :: kOpt) (.joinLoop children savedOrig :: kOrig)

/-- Per-task state correspondence for `deshadow`. -/
inductive DeshadowTaskRel (baseId : Nat) : TaskStatus → TaskStatus → Prop where
  | running {ren dst sOrig envOpt envOrig kOpt kOrig} :
      stmtHasNoClosures sOrig = true →
      stmtMaxVarId sOrig < baseId →
      DeshadowPre baseId ren dst (stmtFreeVars sOrig) →
      EnvRenRel (stmtFreeVars sOrig) ren envOpt envOrig →
      DeshadowKontRel baseId kOpt kOrig →
      DeshadowTaskRel baseId (.running (deshadowAux ren dst sOrig).1 envOpt kOpt) (.running sOrig envOrig kOrig)
  | returnOk {kOpt kOrig} :
      DeshadowKontRel baseId kOpt kOrig →
      DeshadowTaskRel baseId (.returnOk kOpt) (.returnOk kOrig)
  | done (code : Int) :
      DeshadowTaskRel baseId (.done code) (.done code)

private theorem deshadowTaskRel_donePres (baseId : Nat) : TaskRelDonePres (DeshadowTaskRel baseId) :=
  ⟨fun _ _ h => by cases h <;> rfl, fun _ _ h => by cases h <;> rfl⟩

/-! ### Section 3: Single-Step Lockstep Simulation -/

section DeshadowStepSim
variable {opEnv : OpEnv} {baseId : Nat}

private theorem deshadowStep_returnOk {tid : TaskId} {isPar : Bool}
    {csOpt csOpt' csOrig : ConcState} {kOpt kOrig : List KontFrame}
    (hRel : ConcStateRel (DeshadowTaskRel baseId) csOpt csOrig)
    (hOpt : csOpt.tasks[tid.id]? = some (.returnOk kOpt))
    (hOrig : csOrig.tasks[tid.id]? = some (.returnOk kOrig))
    (hK : DeshadowKontRel baseId kOpt kOrig)
    (hStep : NoFailStep opEnv tid isPar csOpt csOpt') :
    ∃ stps csOrig', NoFailTrace opEnv stps csOrig csOrig' ∧
      ConcStateRel (DeshadowTaskRel baseId) csOpt' csOrig' := by
  cases hStep with
  | ret_done hAt =>
    rw [hOpt] at hAt; injection hAt with hAt; injection hAt with hk; subst hk; cases hK
    exact ⟨[(tid, false)], _, .single (.ret_done hOrig),
      concStateRel_setTask_sameShared hRel tid (.done 0)⟩
  | ret_seq_nil hAt =>
    rename_i env k
    rw [hOpt] at hAt; injection hAt with hAt; injection hAt with hk
    generalize hKeq : KontFrame.seq [] env :: k = kOpt at hk hK; subst hk
    cases hK with
    | seq h1 h2 h3 h4 hK' =>
      rename_i ren dst ss envOpt envOrig kOpt' kOrig'
      injection hKeq with hF hTail; injection hF with hSs _; subst hTail
      cases ss with
      | nil =>
        exact ⟨[(tid, false)], _, .single (.ret_seq_nil hOrig),
          concStateRel_setTask_sameShared hRel tid (.returnOk hK')⟩
      | cons _ _ => simp [deshadowListAux] at hSs
    | _ => simp at hKeq
  | ret_seq_cons hAt =>
    rename_i sHead sRest env k
    rw [hOpt] at hAt; injection hAt with hAt; injection hAt with hk
    generalize hKeq : KontFrame.seq (sHead :: sRest) env :: k = kOpt at hk hK; subst hk
    cases hK with
    | seq hNC hLt hPre hER hK' =>
      rename_i ren dst ss envOpt envOrig kOpt' kOrig'
      injection hKeq with hF hTail; injection hF with hSs hEnv; subst hEnv; subst hTail
      cases ss with
      | nil => simp [deshadowListAux] at hSs
      | cons s rest =>
        simp only [deshadowListAux, List.cons.injEq] at hSs; rcases hSs with ⟨rfl, rfl⟩
        simp only [stmtListHasNoClosures, Bool.and_eq_true] at hNC
        simp only [stmtListMaxVarId, Nat.max_lt] at hLt
        simp only [stmtListFreeVars] at hPre hER
        have hPreS : DeshadowPre baseId ren dst (stmtFreeVars s) :=
          ⟨hPre.base_le, hPre.seen_lt, hPre.ren_safe, fun x hx => hPre.fvs_seen x (List.mem_append_left _ hx)⟩
        have hPS := ((deshadowAux_props_all baseId).1 s hNC.1 hLt.1 hPreS).1
        have hPreR : DeshadowPre baseId ren (deshadowAux ren dst s).2 (stmtListFreeVars rest) :=
          ⟨Nat.le_trans hPre.base_le hPS.nextId_le, hPS.seen_lt, hPre.ren_safe,
            fun x hx => hPS.seen_sub _ (hPre.fvs_seen x (List.mem_append_right _ hx))⟩
        exact ⟨[(tid, false)], _, .single (.ret_seq_cons hOrig),
          concStateRel_setTask_sameShared hRel tid
            (.running hNC.1 hLt.1 hPreS (envRenRel_append_left hER)
              (.seq hNC.2 hLt.2 hPreR (envRenRel_append_right hER) hK'))⟩
    | _ => simp at hKeq
  | ret_restoreEnv hAt =>
    rw [hOpt] at hAt; injection hAt with hAt; injection hAt with hk; subst hk; cases hK with
    | restoreEnv hK' =>
      exact ⟨[(tid, false)], _, .single (.ret_restoreEnv hOrig),
        concStateRel_setTask_sameShared hRel tid (.returnOk hK')⟩
  | ret_freeOnExit hAt =>
    rw [hOpt] at hAt; injection hAt with hAt; injection hAt with hk; subst hk; cases hK with
    | freeOnExit hK' =>
      exact ⟨[(tid, false)], _, .single (.ret_freeOnExit hOrig),
        concStateRel_freeOnShared (concStateRel_setTask_sameShared hRel tid (.returnOk hK')) _⟩
  | ret_loopNext_nil hAt =>
    rw [hOpt] at hAt; injection hAt with hAt; injection hAt with hk; subst hk; cases hK with
    | loopNext _ _ _ _ _ hK' =>
      exact ⟨[(tid, false)], _, .single (.ret_loopNext_nil hOrig),
        concStateRel_setTask_sameShared hRel tid (.returnOk hK')⟩
  | ret_loopNext_cons hAt =>
    rw [hOpt] at hAt; injection hAt with hAt; injection hAt with hk; subst hk; cases hK with
    | loopNext hNC hLtS hLtB hPre hER hK' =>
      have hBS := deshadow_bindStep hPre hLtS hER
      exact ⟨[(tid, false)], _, .single (.ret_loopNext_cons hOrig),
        concStateRel_setTask_sameShared hRel tid
          (.running hNC hLtB hBS.1 (hBS.2 _) (.loopNext hNC hLtS hLtB hPre hER hK'))⟩
  | ret_joinLoop hAt hAll hZero =>
    rw [hOpt] at hAt; injection hAt with hAt; injection hAt with hk; subst hk; cases hK with
    | joinLoop hK' =>
      rw [concStateRel_allDone (deshadowTaskRel_donePres baseId) hRel] at hAll
      rw [concStateRel_firstFailureCode (deshadowTaskRel_donePres baseId) hRel] at hZero
      exact ⟨[(tid, false)], _, .single (.ret_joinLoop hOrig hAll hZero),
        concStateRel_setTask_sameShared hRel tid (.returnOk hK')⟩
  | _ => simp_all

private theorem deshadowStep_running_views {tid : TaskId} {isPar : Bool}
    {csOpt csOpt' csOrig : ConcState} {ren : VarRen} {dst : DeshadowSt} {sOrig : Stmt}
    {envOpt envOrig : Env} {kOpt kOrig : List KontFrame}
    (hRel : ConcStateRel (DeshadowTaskRel baseId) csOpt csOrig)
    (hOpt : csOpt.tasks[tid.id]? = some (.running (deshadowAux ren dst sOrig).1 envOpt kOpt))
    (hOrig : csOrig.tasks[tid.id]? = some (.running sOrig envOrig kOrig))
    (hNC : stmtHasNoClosures sOrig = true) (hLt : stmtMaxVarId sOrig < baseId)
    (hPre : DeshadowPre baseId ren dst (stmtFreeVars sOrig))
    (hER : EnvRenRel (stmtFreeVars sOrig) ren envOpt envOrig)
    (hK : DeshadowKontRel baseId kOpt kOrig)
    (hStep : NoFailStep opEnv tid isPar csOpt csOpt')
    (hIsView : match sOrig with
      | .makeBuffer _ _ _ _ _ | .cloneBuffer _ _ _ | .cropBuffer _ _ _ _
      | .cropDim _ _ _ _ _ | .sliceBuffer _ _ _ _ | .sliceDim _ _ _ _ _ | .transpose _ _ _ _ => True
      | _ => False) :
    ∃ stps csOrig', NoFailTrace opEnv stps csOrig csOrig' ∧
      ConcStateRel (DeshadowTaskRel baseId) csOpt' csOrig' := by
  have hDone := concStateRel_isTaskDone (deshadowTaskRel_donePres baseId) hRel
  have hSh := hRel.shared_eq
  cases sOrig with
  | makeBuffer sym base? es? dims body =>
    simp only [stmtHasNoClosures] at hNC
    simp only [stmtMaxVarId, Nat.max_lt] at hLt; simp only [stmtFreeVars] at hPre hER
    have hInitLt := Nat.lt_of_le_of_lt (foldl_max_ge dimExprMaxVarId dims _) hLt.1
    simp only [Nat.max_lt] at hInitLt
    have hBS := deshadow_bindStep ⟨hPre.base_le, hPre.seen_lt, hPre.ren_safe, fun x hx => hPre.fvs_seen x (List.mem_append_right _ hx)⟩
      hInitLt.1 (envRenRel_append_right hER)
    cases hStep with
    | step_makeBuffer_ok hAt h1 h2 h3 h4 h5 =>
      simp only [deshadowAux] at hOpt; rw [hOpt] at hAt; injection hAt with hAt; injection hAt with hSt he hk; cases hSt; subst he; subst hk
      rw [hDone, hSh] at h1; rw [hDone] at h2 h3
      have h1' := (evalOptIntExpr_renameOptExpr_okEq (fnEnv := opEnv.exprFns) (td := csOrig.isTaskDone) (st := csOrig.shared) hPre.ren_safe hInitLt.2.2 (envRenRel_append_right (envRenRel_append_left (envRenRel_append_left hER)))).ok_iff _ |>.mp h1
      have h3' := (evalDimExprs_renameDimExprs_okEq (fnEnv := opEnv.exprFns) (td := csOrig.isTaskDone) hPre.ren_safe (deshadow_dimExprs_lt hLt.1) (envRenRel_append_right (envRenRel_append_left hER))).ok_iff _ |>.mp h3
      cases base? with
      | none =>
        exact ⟨[(tid, false)], _, .single (.step_makeBuffer_ok hOrig h1' h2 h3' h4 h5),
          concStateRel_setTask hRel tid (.running hNC hLt.2 hBS.1 (hBS.2 _) (.restoreEnv hK))⟩
      | some be =>
        rcases h2 with ⟨bv, hbv, rfl⟩
        have hbv' := (evalExpr_renameExpr_okEq (fnEnv := opEnv.exprFns) (td := csOrig.isTaskDone) hPre.ren_safe hInitLt.2.1 (envRenRel_append_left (envRenRel_append_left (envRenRel_append_left hER)))).ok_iff _ |>.mp hbv
        exact ⟨[(tid, false)], _, .single (.step_makeBuffer_ok hOrig h1' ⟨bv, hbv', rfl⟩ h3' h4 h5),
          concStateRel_setTask hRel tid (.running hNC hLt.2 hBS.1 (hBS.2 _) (.restoreEnv hK))⟩
    | _ => simp_all [deshadowAux]
  | cloneBuffer sym src body =>
    simp only [stmtHasNoClosures] at hNC
    simp only [stmtMaxVarId, Nat.max_lt] at hLt; simp only [stmtFreeVars] at hPre hER
    have hBS := deshadow_bindStep ⟨hPre.base_le, hPre.seen_lt, hPre.ren_safe, fun x hx => hPre.fvs_seen x (List.mem_cons_of_mem _ hx)⟩
      hLt.1.1 (fun x hx => hER x (List.mem_cons_of_mem _ hx))
    cases hStep with
    | step_cloneBuffer hAt h1 =>
      simp only [deshadowAux] at hOpt; rw [hOpt] at hAt; injection hAt with hAt; injection hAt with hSt he hk; cases hSt; subst he; subst hk
      rw [Env.lookupBuf, hER src List.mem_cons_self] at h1
      exact ⟨[(tid, false)], _, .single (.step_cloneBuffer hOrig h1),
        concStateRel_setTask_sameShared hRel tid (.running hNC hLt.2 hBS.1 (hBS.2 _) (.restoreEnv hK))⟩
    | _ => simp_all [deshadowAux]
  | cropBuffer sym src bounds body =>
    simp only [stmtHasNoClosures] at hNC
    simp only [stmtMaxVarId, Nat.max_lt] at hLt; simp only [stmtFreeVars] at hPre hER
    have hERt : EnvRenRel (intervalListFreeVars bounds ++ (stmtFreeVars body).filter (· != sym)) ren envOpt envOrig :=
      fun x hx => hER x (List.mem_cons_of_mem _ hx)
    have hBS := deshadow_bindStep ⟨hPre.base_le, hPre.seen_lt, hPre.ren_safe, fun x hx => hPre.fvs_seen x (List.mem_cons_of_mem _ (List.mem_append_right _ hx))⟩
      hLt.1.1 (envRenRel_append_right hERt)
    cases hStep with
    | step_cropBuffer hAt h1 h2 =>
      simp only [deshadowAux] at hOpt; rw [hOpt] at hAt; injection hAt with hAt; injection hAt with hSt he hk; cases hSt; subst he; subst hk
      rw [hDone, hSh] at h2
      rw [Env.lookupBuf, hER src List.mem_cons_self] at h1
      have h2' := (evalOptIntervalList_renameBoxExpr_okEq (fnEnv := opEnv.exprFns) (td := csOrig.isTaskDone) (st := csOrig.shared) hPre.ren_safe (deshadow_boxExpr_lt hLt.2.1) (envRenRel_append_left hERt)).ok_iff _ |>.mp h2
      exact ⟨[(tid, false)], _, .single (.step_cropBuffer hOrig h1 h2'),
        concStateRel_setTask hRel tid (.running hNC hLt.2.2 hBS.1 (hBS.2 _) (.restoreEnv hK))⟩
    | _ => simp_all [deshadowAux]
  | cropDim sym src dim bounds body =>
    simp only [stmtHasNoClosures] at hNC
    simp only [stmtMaxVarId, Nat.max_lt] at hLt; simp only [stmtFreeVars] at hPre hER
    have hERt : EnvRenRel (intervalFreeVars bounds ++ (stmtFreeVars body).filter (· != sym)) ren envOpt envOrig :=
      fun x hx => hER x (List.mem_cons_of_mem _ hx)
    have hBS := deshadow_bindStep ⟨hPre.base_le, hPre.seen_lt, hPre.ren_safe, fun x hx => hPre.fvs_seen x (List.mem_cons_of_mem _ (List.mem_append_right _ hx))⟩
      hLt.1.1 (envRenRel_append_right hERt)
    cases hStep with
    | step_cropDim hAt h1 h2 =>
      simp only [deshadowAux] at hOpt; rw [hOpt] at hAt; injection hAt with hAt; injection hAt with hSt he hk; cases hSt; subst he; subst hk
      rw [hDone, hSh] at h2
      rw [Env.lookupBuf, hER src List.mem_cons_self] at h1
      have h2' := (evalIntervalExprWithDefault_renameIntervalExpr_okEq (fnEnv := opEnv.exprFns) (td := csOrig.isTaskDone) (st := csOrig.shared) hPre.ren_safe hLt.2.1 (envRenRel_append_left hERt)).ok_iff _ |>.mp h2
      exact ⟨[(tid, false)], _, .single (.step_cropDim hOrig h1 h2'),
        concStateRel_setTask hRel tid (.running hNC hLt.2.2 hBS.1 (hBS.2 _) (.restoreEnv hK))⟩
    | _ => simp_all [deshadowAux]
  | sliceBuffer sym src atCoords body =>
    simp only [stmtHasNoClosures] at hNC
    simp only [stmtMaxVarId, Nat.max_lt] at hLt; simp only [stmtFreeVars] at hPre hER
    have hInitLt := Nat.lt_of_le_of_lt (foldl_max_ge optExprMaxVarId atCoords _) hLt.1
    simp only [Nat.max_lt] at hInitLt
    have hERt : EnvRenRel (exprOptListFreeVars atCoords ++ (stmtFreeVars body).filter (· != sym)) ren envOpt envOrig :=
      fun x hx => hER x (List.mem_cons_of_mem _ hx)
    have hBS := deshadow_bindStep ⟨hPre.base_le, hPre.seen_lt, hPre.ren_safe, fun x hx => hPre.fvs_seen x (List.mem_cons_of_mem _ (List.mem_append_right _ hx))⟩
      hInitLt.1 (envRenRel_append_right hERt)
    cases hStep with
    | step_sliceBuffer hAt h1 h2 =>
      simp only [deshadowAux] at hOpt; rw [hOpt] at hAt; injection hAt with hAt; injection hAt with hSt he hk; cases hSt; subst he; subst hk
      rw [hDone, hSh] at h2
      rw [Env.lookupBuf, hER src List.mem_cons_self] at h1
      have h2' := (evalOptIntExprList_renameExprOptList_okEq (fnEnv := opEnv.exprFns) (td := csOrig.isTaskDone) (st := csOrig.shared) hPre.ren_safe (deshadow_optList_lt hLt.1) (envRenRel_append_left hERt)).ok_iff _ |>.mp h2
      exact ⟨[(tid, false)], _, .single (.step_sliceBuffer hOrig h1 h2'),
        concStateRel_setTask hRel tid (.running hNC hLt.2 hBS.1 (hBS.2 _) (.restoreEnv hK))⟩
    | _ => simp_all [deshadowAux]
  | sliceDim sym src dim atCoord body =>
    simp only [stmtHasNoClosures] at hNC
    simp only [stmtMaxVarId, Nat.max_lt] at hLt; simp only [stmtFreeVars] at hPre hER
    have hERt : EnvRenRel (exprFreeVars atCoord ++ (stmtFreeVars body).filter (· != sym)) ren envOpt envOrig :=
      fun x hx => hER x (List.mem_cons_of_mem _ hx)
    have hBS := deshadow_bindStep ⟨hPre.base_le, hPre.seen_lt, hPre.ren_safe, fun x hx => hPre.fvs_seen x (List.mem_cons_of_mem _ (List.mem_append_right _ hx))⟩
      hLt.1.1 (envRenRel_append_right hERt)
    cases hStep with
    | step_sliceDim hAt h1 h2 =>
      simp only [deshadowAux] at hOpt; rw [hOpt] at hAt; injection hAt with hAt; injection hAt with hSt he hk; cases hSt; subst he; subst hk
      rw [hDone, hSh] at h2
      rw [Env.lookupBuf, hER src List.mem_cons_self] at h1
      have h2' := (evalIntExpr_renameExpr_okEq (fnEnv := opEnv.exprFns) (td := csOrig.isTaskDone) (st := csOrig.shared) hPre.ren_safe hLt.2.1 (envRenRel_append_left hERt)).ok_iff _ |>.mp h2
      exact ⟨[(tid, false)], _, .single (.step_sliceDim hOrig h1 h2'),
        concStateRel_setTask hRel tid (.running hNC hLt.2.2 hBS.1 (hBS.2 _) (.restoreEnv hK))⟩
    | _ => simp_all [deshadowAux]
  | transpose sym src dims body =>
    simp only [stmtHasNoClosures] at hNC
    simp only [stmtMaxVarId, Nat.max_lt] at hLt; simp only [stmtFreeVars] at hPre hER
    have hBS := deshadow_bindStep ⟨hPre.base_le, hPre.seen_lt, hPre.ren_safe, fun x hx => hPre.fvs_seen x (List.mem_cons_of_mem _ hx)⟩
      hLt.1.1 (fun x hx => hER x (List.mem_cons_of_mem _ hx))
    cases hStep with
    | step_transpose hAt h1 =>
      simp only [deshadowAux] at hOpt; rw [hOpt] at hAt; injection hAt with hAt; injection hAt with hSt he hk; cases hSt; subst he; subst hk
      rw [Env.lookupBuf, hER src List.mem_cons_self] at h1
      exact ⟨[(tid, false)], _, .single (.step_transpose hOrig h1),
        concStateRel_setTask_sameShared hRel tid (.running hNC hLt.2 hBS.1 (hBS.2 _) (.restoreEnv hK))⟩
    | _ => simp_all [deshadowAux]
  | _ => exact False.elim hIsView

private theorem deshadowStep_running {tid : TaskId} {isPar : Bool}
    {csOpt csOpt' csOrig : ConcState} {ren : VarRen} {dst : DeshadowSt} {sOrig : Stmt}
    {envOpt envOrig : Env} {kOpt kOrig : List KontFrame}
    (hRel : ConcStateRel (DeshadowTaskRel baseId) csOpt csOrig)
    (hOpt : csOpt.tasks[tid.id]? = some (.running (deshadowAux ren dst sOrig).1 envOpt kOpt))
    (hOrig : csOrig.tasks[tid.id]? = some (.running sOrig envOrig kOrig))
    (hNC : stmtHasNoClosures sOrig = true) (hLt : stmtMaxVarId sOrig < baseId)
    (hPre : DeshadowPre baseId ren dst (stmtFreeVars sOrig))
    (hER : EnvRenRel (stmtFreeVars sOrig) ren envOpt envOrig)
    (hK : DeshadowKontRel baseId kOpt kOrig)
    (hStep : NoFailStep opEnv tid isPar csOpt csOpt') :
    ∃ stps csOrig', NoFailTrace opEnv stps csOrig csOrig' ∧
      ConcStateRel (DeshadowTaskRel baseId) csOpt' csOrig' := by
  have hDone := concStateRel_isTaskDone (deshadowTaskRel_donePres baseId) hRel
  have hSh := hRel.shared_eq
  cases sOrig with
  | nop =>
    cases hStep with
    | step_nop hAt =>
      simp only [deshadowAux] at hOpt; rw [hOpt] at hAt; injection hAt with hAt; injection hAt with _ _ hk; subst hk
      exact ⟨[(tid, false)], _, .single (.step_nop hOrig), concStateRel_setTask_sameShared hRel tid (.returnOk hK)⟩
    | _ => simp_all [deshadowAux]
  | callStmt opId ins outs scalars attrs =>
    simp only [stmtMaxVarId, Nat.max_lt] at hLt; simp only [stmtFreeVars] at hER
    cases hStep with
    | step_call_ok hAt h1 h2 h3 h4 h5 =>
      simp only [deshadowAux] at hOpt; rw [hOpt] at hAt; injection hAt with hAt; injection hAt with hSt he hk; cases hSt; subst he; subst hk
      rw [hDone, hSh] at h3
      have h1' := (lookupBuffers_map_ren_okEq (envRenRel_append_left (envRenRel_append_left hER))).ok_iff _ |>.mp h1
      have h2' := (lookupBuffers_map_ren_okEq (envRenRel_append_right (envRenRel_append_left hER))).ok_iff _ |>.mp h2
      have h3' := (evalIntExprList_renameExprList_okEq (fnEnv := opEnv.exprFns) (td := csOrig.isTaskDone) (st := csOrig.shared) hPre.ren_safe hLt.2 (envRenRel_append_right hER)).ok_iff _ |>.mp h3
      exact ⟨[(tid, false)], _, .single (.step_call_ok hOrig h1' h2' h3' h4 h5),
        concStateRel_setTask hRel tid (.returnOk hK)⟩
    | _ => simp_all [deshadowAux]
  | copyStmt copyOp src srcX dstV dstX pad? =>
    simp only [stmtMaxVarId, Nat.max_lt] at hLt; simp only [stmtFreeVars] at hER
    have hDstLt : ∀ d ∈ dstX, d.id < baseId := fun d hd =>
      Nat.lt_of_le_of_lt (Nat.le_trans (foldl_max_mem Var.id dstX (max src.id dstV.id) hd) (by cases pad? <;> simp)) hLt.1
    cases hStep with
    | step_copy hAt h1 h2 h3 h4 =>
      simp only [deshadowAux] at hOpt; rw [hOpt] at hAt; injection hAt with hAt; injection hAt with hSt he hk; cases hSt; subst he; subst hk
      rw [hDone, hSh] at h4
      rw [Env.lookupBuf, hER src (by simp)] at h1
      rw [Env.lookupBuf, hER dstV (by simp)] at h2
      have h4' := (execCopyStmt_rename_okEq (fnEnv := opEnv.exprFns) (td := csOrig.isTaskDone) (st := csOrig.shared) hPre.ren_safe hLt.2 hDstLt (envRenRel_append_right hER)).ok_iff _ |>.mp h4
      cases pad? with
      | none =>
        exact ⟨[(tid, false)], _, .single (.step_copy hOrig h1 h2 h3 h4'),
          concStateRel_setTask hRel tid (.returnOk hK)⟩
      | some pv =>
        rcases h3 with ⟨pb, hpb, rfl⟩
        rw [Env.lookupBuf, hER pv (by simp)] at hpb
        exact ⟨[(tid, false)], _, .single (.step_copy hOrig h1 h2 ⟨pb, hpb, rfl⟩ h4'),
          concStateRel_setTask hRel tid (.returnOk hK)⟩
    | _ => simp_all [deshadowAux]
  | letStmt lets body isCl isCo maxS =>
    cases isCl with
    | true => simp [stmtHasNoClosures] at hNC
    | false =>
      simp only [stmtHasNoClosures, Bool.not_false, Bool.true_and] at hNC
      simp only [stmtMaxVarId, Nat.max_lt] at hLt; simp only [stmtFreeVars, Bool.false_eq_true, ↓reduceIte] at hPre hER
      have hLetsLt : ∀ p ∈ lets, p.1.id < baseId ∧ exprMaxVarId p.2 < baseId := fun p hp => by
        have h := Nat.lt_of_le_of_lt (foldl_max_mem (fun p : Var × Expr => max p.1.id (exprMaxVarId p.2)) lets 0 hp) hLt.1
        exact Nat.max_lt.mp h
      cases hStep with
      | step_let hAt h1 =>
        simp only [deshadowAux, Bool.false_eq_true, ↓reduceIte] at hOpt
        rw [hOpt] at hAt; injection hAt with hAt; injection hAt with hSt he hk; cases hSt; subst he; subst hk
        rw [hDone, hSh] at h1
        have hEv := deshadowLetBindings_eval (fnEnv := opEnv.exprFns) (td := csOrig.isTaskDone) (st := csOrig.shared)
          lets (stmtFreeVars body) hPre hLetsLt hER
        dsimp only at hEv; rw [h1] at hEv
        cases h2 : evalLetExprBindings opEnv.exprFns csOrig.isTaskDone envOrig csOrig.shared lets with
        | error _ => simp [h2] at hEv
        | ok q =>
          simp only [h2] at hEv; rcases hEv with ⟨rfl, hPreB, hERB⟩
          refine ⟨[(tid, false)], _, .single (.step_let hOrig h2), ?_⟩
          simp only [applyLetEnv, Bool.false_eq_true, ↓reduceIte]
          exact concStateRel_setTask hRel tid (.running hNC hLt.2 hPreB hERB (.restoreEnv hK))
      | _ => simp_all [deshadowAux]
  | block ss =>
    cases hStep with
    | step_block hAt =>
      simp only [deshadowAux] at hOpt; rw [hOpt] at hAt; injection hAt with hAt; injection hAt with hSt he hk; cases hSt; subst he; subst hk
      exact ⟨[(tid, false)], _, .single (.step_block hOrig),
        concStateRel_setTask_sameShared hRel tid (.returnOk (.seq hNC hLt hPre hER hK))⟩
    | _ => simp_all [deshadowAux]
  | loop sym mw bounds step? body =>
    simp only [stmtHasNoClosures] at hNC
    simp only [stmtMaxVarId, Nat.max_lt] at hLt; simp only [stmtFreeVars] at hPre hER
    have hPreB0 : DeshadowPre baseId ren dst ((stmtFreeVars body).filter (· != sym)) :=
      ⟨hPre.base_le, hPre.seen_lt, hPre.ren_safe, fun x hx => hPre.fvs_seen x (List.mem_append_right _ hx)⟩
    have hERB0 : EnvRenRel ((stmtFreeVars body).filter (· != sym)) ren envOpt envOrig := envRenRel_append_right hER
    cases hStep with
    | step_loop_serial hAt h1 h2 h3 h4 =>
      simp only [deshadowAux] at hOpt; rw [hOpt] at hAt; injection hAt with hAt; injection hAt with hSt he hk; cases hSt; subst he; subst hk
      rw [hDone, hSh] at h1; rw [hDone] at h2 h3
      have h1' := (evalIntExpr_renameExpr_okEq (fnEnv := opEnv.exprFns) (td := csOrig.isTaskDone) (st := csOrig.shared) hPre.ren_safe hLt.1.1.1.2 (envRenRel_append_left (envRenRel_append_left (envRenRel_append_left hER)))).ok_iff _ |>.mp h1
      have h2' := (evalIntervalExpr_renameIntervalExpr_okEq (fnEnv := opEnv.exprFns) (td := csOrig.isTaskDone) hPre.ren_safe hLt.1.1.2 (envRenRel_append_right (envRenRel_append_left (envRenRel_append_left hER)))).ok_iff _ |>.mp h2
      have h3' := (evalOptIntExpr_renameOptExpr_okEq (fnEnv := opEnv.exprFns) (td := csOrig.isTaskDone) hPre.ren_safe hLt.1.2 (envRenRel_append_right (envRenRel_append_left hER))).ok_iff _ |>.mp h3
      exact ⟨[(tid, false)], _, .single (.step_loop_serial hOrig h1' h2' h3' h4),
        concStateRel_setTask hRel tid (.returnOk (.loopNext hNC hLt.1.1.1.1 hLt.2 hPreB0 hERB0 hK))⟩
    | step_loop_parallel hAt h1 h2 h3 h4 h5 h6 =>
      simp only [deshadowAux] at hOpt; rw [hOpt] at hAt; injection hAt with hAt; injection hAt with hSt he hk; cases hSt; subst he; subst hk
      rw [hDone, hSh] at h1; rw [hDone] at h2 h3
      have h1' := (evalIntExpr_renameExpr_okEq (fnEnv := opEnv.exprFns) (td := csOrig.isTaskDone) (st := csOrig.shared) hPre.ren_safe hLt.1.1.1.2 (envRenRel_append_left (envRenRel_append_left (envRenRel_append_left hER)))).ok_iff _ |>.mp h1
      have h2' := (evalIntervalExpr_renameIntervalExpr_okEq (fnEnv := opEnv.exprFns) (td := csOrig.isTaskDone) hPre.ren_safe hLt.1.1.2 (envRenRel_append_right (envRenRel_append_left (envRenRel_append_left hER)))).ok_iff _ |>.mp h2
      have h3' := (evalOptIntExpr_renameOptExpr_okEq (fnEnv := opEnv.exprFns) (td := csOrig.isTaskDone) hPre.ren_safe hLt.1.2 (envRenRel_append_right (envRenRel_append_left hER))).ok_iff _ |>.mp h3
      have hBS := deshadow_bindStep hPreB0 hLt.1.1.1.1 hERB0
      have hNCOpt := ((deshadowAux_props_all baseId).1 body hNC hLt.2 hBS.1).2
      exact ⟨[(tid, true)], _, .single (.step_loop_parallel hOrig h1' h2' h3' h4 h5 h6),
        concStateRel_spawnParallelLoop hRel hNCOpt hNC (fun _ => .returnOk (.joinLoop hK))
          (fun i => .running hNC hLt.2 hBS.1 (hBS.2 (.int i)) .nil)⟩
    | _ => simp_all [deshadowAux]
  | allocate sym storage es dims body =>
    simp only [stmtHasNoClosures] at hNC
    simp only [stmtMaxVarId, Nat.max_lt] at hLt; simp only [stmtFreeVars] at hPre hER
    have hInitLt := Nat.lt_of_le_of_lt (foldl_max_ge dimExprMaxVarId dims _) hLt.1
    simp only [Nat.max_lt] at hInitLt
    have hBS := deshadow_bindStep ⟨hPre.base_le, hPre.seen_lt, hPre.ren_safe, fun x hx => hPre.fvs_seen x (List.mem_append_right _ hx)⟩
      hInitLt.1 (envRenRel_append_right hER)
    cases hStep with
    | step_allocate_ok hAt h1 h2 h3 h4 h5 =>
      simp only [deshadowAux] at hOpt; rw [hOpt] at hAt; injection hAt with hAt; injection hAt with hSt he hk; cases hSt; subst he; subst hk
      rw [hDone, hSh] at h1; rw [hDone] at h2
      have h1' := (evalIntExpr_renameExpr_okEq (fnEnv := opEnv.exprFns) (td := csOrig.isTaskDone) (st := csOrig.shared) hPre.ren_safe hInitLt.2 (envRenRel_append_left (envRenRel_append_left hER))).ok_iff _ |>.mp h1
      have h2' := (evalDimExprs_renameDimExprs_okEq (fnEnv := opEnv.exprFns) (td := csOrig.isTaskDone) hPre.ren_safe (deshadow_dimExprs_lt hLt.1) (envRenRel_append_right (envRenRel_append_left hER))).ok_iff _ |>.mp h2
      exact ⟨[(tid, false)], _, .single (.step_allocate_ok hOrig h1' h2' h3 h4 h5),
        concStateRel_setTask hRel tid (.running hNC hLt.2 hBS.1 (hBS.2 _) (.freeOnExit hK))⟩
    | _ => simp_all [deshadowAux]
  | makeBuffer _ _ _ _ _ | cloneBuffer _ _ _ | cropBuffer _ _ _ _
  | cropDim _ _ _ _ _ | sliceBuffer _ _ _ _ | sliceDim _ _ _ _ _ | transpose _ _ _ _ =>
    exact deshadowStep_running_views hRel hOpt hOrig hNC hLt hPre hER hK hStep trivial
  | async sym? task body =>
    cases sym? <;> simp only [deshadowAux] at hOpt <;> cases hStep <;> simp_all
  | check cond =>
    cases hStep with
    | step_check_pass hAt h1 h2 =>
      simp only [deshadowAux] at hOpt; rw [hOpt] at hAt; injection hAt with hAt; injection hAt with hSt he hk; cases hSt; subst he; subst hk
      rw [hDone, hSh] at h1
      have h1' := (evalExpr_renameExpr_okEq (fnEnv := opEnv.exprFns) (td := csOrig.isTaskDone) (st := csOrig.shared) hPre.ren_safe hLt hER).ok_iff _ |>.mp h1
      exact ⟨[(tid, false)], _, .single (.step_check_pass hOrig h1' h2),
        concStateRel_setTask hRel tid (.returnOk hK)⟩
    | _ => simp_all [deshadowAux]

private theorem deshadowStep_sim {tid : TaskId} {isPar : Bool} {csOpt csOpt' csOrig : ConcState}
    (hRel : ConcStateRel (DeshadowTaskRel baseId) csOpt csOrig)
    (hStep : NoFailStep opEnv tid isPar csOpt csOpt') :
    ∃ stps csOrig', NoFailTrace opEnv stps csOrig csOrig' ∧
      ConcStateRel (DeshadowTaskRel baseId) csOpt' csOrig' := by
  have hAtOpt : ∃ tsOpt, csOpt.tasks[tid.id]? = some tsOpt := by cases hStep <;> exact ⟨_, ‹_›⟩
  obtain ⟨tsOpt, hOpt⟩ := hAtOpt
  obtain ⟨tsOrig, hOrig, hTR⟩ := concStateRel_get_orig hRel hOpt
  cases hTR with
  | done c => cases hStep <;> simp_all
  | returnOk hK => exact deshadowStep_returnOk hRel hOpt hOrig hK hStep
  | running hNC hLt hPre hER hK => exact deshadowStep_running hRel hOpt hOrig hNC hLt hPre hER hK hStep

end DeshadowStepSim

/-! ### Section 4: Top-Level Concurrent Soundness for `deshadow` -/

theorem deshadow_noFail_sound {opEnv : OpEnv} {s : Stmt} {extSyms : List Var} {env : Env}
    {st₀ : RuntimeState} {steps : List (TaskId × Bool)} {csF : ConcState}
    (hNoCl : stmtHasNoClosures s = true)
    (hTr : NoFailTrace opEnv steps { tasks := [.running (deshadow s extSyms) env []], shared := st₀ } csF)
    (hDone : csF.tasks[0]? = some (.done 0)) :
    ∃ steps' csF',
      NoFailTrace opEnv steps' { tasks := [.running s env []], shared := st₀ } csF' ∧
      csF'.tasks[0]? = some (.done 0) ∧
      ((∀ t ∈ csF.tasks, t = .done 0) → ∀ t ∈ csF'.tasks, t = .done 0) ∧
      csF'.shared = csF.shared := by
  unfold deshadow at hTr
  set initSeen := extSyms ++ stmtFreeVars s
  set baseId := max (initSeen.foldl (fun acc v => max acc v.id) 0) (stmtMaxVarId s) + 1
  have hPre : DeshadowPre baseId id { seen := initSeen, nextId := baseId } (stmtFreeVars s) :=
    ⟨Nat.le_refl _, fun v hv => Nat.lt_succ_of_le (Nat.le_trans (foldl_max_mem Var.id initSeen 0 hv) (Nat.le_max_left _ _)),
      renSafe_id baseId, fun v hv => List.mem_append_right _ hv⟩
  have hInit : ConcStateRel (DeshadowTaskRel baseId)
      { tasks := [.running (deshadowAux id { seen := initSeen, nextId := baseId } s).1 env []], shared := st₀ }
      { tasks := [.running s env []], shared := st₀ } := by
    refine ⟨rfl, rfl, fun i a b ha hb => ?_⟩
    cases i with
    | zero =>
      simp only [List.getElem?_cons_zero, Option.some.injEq] at ha hb; subst ha; subst hb
      exact .running hNoCl (Nat.lt_succ_of_le (Nat.le_max_right _ _)) hPre (fun _ _ => rfl) .nil
    | succ _ => simp at ha
  exact concStateRel_noFailTrace_lift (fun _ h => by cases h; rfl) deshadowStep_sim hInit hTr hDone

end Slinky.Builder
