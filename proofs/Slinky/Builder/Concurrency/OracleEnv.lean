/-
`.returnOk` dispatch, Mode-1/Mode-2 `WorkerOuterTaskInv` preservation, trace lifting,
and loop-entry initialization for the concurrent swap oracle.
-/

module

public import Slinky.Builder.Concurrency.OracleStepChild

@[expose] public section

namespace Slinky.Builder

/-! ### Section 1: `.returnOk` Dispatch (`step_returnOk`) & `seqPipeAfterWait` Resolution -/

private theorem list_split_first_pred {α : Type _} {P : α → Prop} {a b c d : List α} {x y : α}
    (hEq : a ++ x :: b = c ++ y :: d)
    (ha : ∀ u ∈ a, P u) (hc : ∀ u ∈ c, P u) (hx : ¬ P x) (hy : ¬ P y) : x = y := by
  induction a generalizing c with
  | nil =>
    cases c with
    | nil => exact (List.cons.inj hEq).1
    | cons c0 _ => exact False.elim (hx ((List.cons.inj hEq).1 ▸ hc c0 List.mem_cons_self))
  | cons a0 aRest ih =>
    cases c with
    | nil => exact False.elim (hy ((List.cons.inj hEq).1.symm ▸ ha a0 List.mem_cons_self))
    | cons c0 cRest =>
      exact ih (List.cons.inj hEq).2 (fun u hu => ha u (List.mem_cons_of_mem _ hu))
        (fun u hu => hc u (List.mem_cons_of_mem _ hu))

private theorem phase_eq_of_returnOk_afterWait {ps : PipeSemSpec} {fnEnv : PureExprEnv} {N₀ : Nat}
    {owner : TaskId → Nat} {ao : AllocId → Nat} {phase : Nat → Nat} {cs : ConcState}
    {tid : TaskId} {s : Nat} {env : Env} {kRest : List KontFrame}
    (hSt : WorkerStageInv ps fnEnv N₀ owner ao phase cs)
    (hTid1 : 1 ≤ tid.id) (hs : s < ps.S)
    (hLkSem : env.lookupBuf ps.semSym = some (mkSemBuf ps.semId ps.S ps.colMaxVal))
    (hAt : cs.tasks[tid.id]? = some (.returnOk (.seq (ps.stageStmts s ++ ps.sigStmt s :: ps.stagesFrom (s + 1)) env :: kRest))) :
    phase (owner tid) = 2 * s + 1 := by
  have hTidLt : tid.id < cs.tasks.length := (List.getElem?_eq_some_iff.mp hAt).1
  have hNotOS_sig : ∀ stg, ¬ OnlySemVars (fun _ => False) (ps.sigStmt stg) := fun stg h => by
    unfold PipeSemSpec.sigStmt OnlySemVars checkOnlySemVars at h
    rcases h with hP | hS
    · simp [isPureExpr, isPureIntrinsic] at hP
    · dsimp only at hS; split at hS <;> simp [semArgsOnlyVars, semPtrOnlyVar, semPtrExpr, Expr.bufferAt] at hS
  have hNotOS_wait : ∀ stg, ¬ OnlySemVars (fun _ => False) (ps.waitStmt stg) := fun stg h => by
    unfold PipeSemSpec.waitStmt OnlySemVars checkOnlySemVars at h
    rcases h with hP | hS
    · simp [isPureExpr, isPureIntrinsic] at hP
    · dsimp only at hS; split at hS <;> simp [semArgsOnlyVars, semPtrOnlyVar, semPtrExpr, Expr.bufferAt] at hS
  by_cases hDesc : 1 + ps.m ≤ tid.id
  · obtain ⟨_, _, _, hOS, _⟩ := hSt.desc_stage tid.id _ hDesc hAt (by intro h; cases h)
    have hK0 := hOS _ List.mem_cons_self
    have hSigOS := hK0 (ps.sigStmt s) (by simp)
    exact False.elim (not_onlySemVars_sigStmt hSt.sem_id_eq hLkSem hSigOS)
  · have hOwnEq : owner tid = tid.id - 1 := by
      have hU := hSt.root_own (tid.id - 1) (by omega)
      have hId : TaskId.mk (1 + (tid.id - 1)) = tid := by cases tid; dsimp only at *; congr 1; omega
      rw [hId] at hU; exact hU
    have hwLt : owner tid < ps.m := by omega
    obtain ⟨ts0, hAt0, hRP⟩ := hSt.root_phase (owner tid) hwLt
    have hTidEq : 1 + owner tid = tid.id := by omega
    rw [hTidEq, hAt, Option.some.injEq] at hAt0
    obtain ⟨ph, ts', hPhEq, hTsEq, hRP⟩ : ∃ ph ts', phase (owner tid) = ph ∧
        TaskStatus.returnOk (.seq (ps.stageStmts s ++ ps.sigStmt s :: ps.stagesFrom (s + 1)) env :: kRest) = ts' ∧
        WorkerRootPhase ps fnEnv N₀ (owner tid) ao ph ts' := ⟨_, ts0, rfl, hAt0, hRP⟩
    cases hRP with
    | @beforeWait s' _ _ hs' _ _ =>
      have hSeqEq : ps.stageStmts s ++ ps.sigStmt s :: ps.stagesFrom (s + 1) = ps.stagesFrom s' :=
        (KontFrame.seq.inj (List.cons.inj (TaskStatus.returnOk.inj hTsEq)).1).1
      rw [ps.stagesFrom_eq_cons hs'] at hSeqEq
      have hWEq := list_split_first_pred (a := ps.stageStmts s) (c := []) hSeqEq
        (ps.hStageOnlySem s hs) (fun _ h => by cases h) (hNotOS_sig s) (hNotOS_wait s')
      exact False.elim (PipeSemSpec.waitStmt_ne_sigStmt hWEq.symm)
    | @inStageRet s' envBody kInner kWrap restBody hs' _ _ hRestSub hKInner =>
      have hKEq := TaskStatus.returnOk.inj hTsEq
      cases kInner with
      | cons f0 kInRest =>
        have hF0 : f0 = .seq (ps.stageStmts s ++ ps.sigStmt s :: ps.stagesFrom (s + 1)) env :=
          (List.cons.inj hKEq).1.symm
        have hOS0 := (hKInner f0 List.mem_cons_self).1
        rw [hF0] at hOS0
        exact False.elim (not_onlySemVars_sigStmt hSt.sem_id_eq hLkSem (hOS0 (ps.sigStmt s) (by simp)))
      | nil =>
        have hSeqEq : ps.stageStmts s ++ ps.sigStmt s :: ps.stagesFrom (s + 1) =
            restBody ++ ps.sigStmt s' :: ps.stagesFrom (s' + 1) :=
          (KontFrame.seq.inj (List.cons.inj hKEq).1).1
        have hSigEq := list_split_first_pred hSeqEq (ps.hStageOnlySem s hs)
          (fun u hu => ps.hStageOnlySem s' hs' u (hRestSub u hu)) (hNotOS_sig s) (hNotOS_sig s')
        have hSEq : s = s' := PipeSemSpec.sigStmt_inj hSigEq
        omega
    | afterStagesSeq _ =>
      have hSeqEq := (KontFrame.seq.inj (List.cons.inj (TaskStatus.returnOk.inj hTsEq)).1).1
      have := congrArg List.length hSeqEq; simp at this
    | afterStagesWrap hWrap =>
      rcases hWrap _ (TaskStatus.returnOk.inj hTsEq ▸ List.mem_cons_self) with ⟨_, h⟩ | ⟨_, _, h⟩ <;> cases h
    | wrapper _ _ _ | atWait _ _ _ | inStageRun _ _ _ _ _ _ _ | atSig _ _ _ | finished => cases hTsEq

private theorem pipeStage_decompose {oc : OracleLoopCtx} {ps : PipeSemSpec} {s : Nat}
    (hPipe : oc.pipe? = some ps) (hs : s < ps.S) :
    ps.stageStmts s = [] ∨
    ∃ (rawStage : List Stmt) (nxtS : Nat) (tag : StageTag oc),
      tag.ps = ps ∧ tag.s = s ∧
      ps.stageStmts s = (implementCopiesListAux rawStage nxtS).1 ∧
      RawFlatSeq oc oc.rRoot oc.fuelRoot (some tag) rawStage ∧
      stmtListMaxVarId rawStage < nxtS ∧
      (∀ v, stmtListMentionsVar v rawStage = true →
        stmtMentionsVar v (scopeBody0 oc oc.rRoot oc.fuelRoot oc.saRoot oc.sfiRoot) = true) := by
  obtain ⟨items, nxtS, hItSpec, hStgEq, hNxtS⟩ := oc.hPipeStage ps hPipe s hs
  set rawStage := (items.map (scopeItemFn oc.ctx.al oc.fuelRoot)).flatMap flatStmtItem
  cases hIt : items with
  | nil =>
    left; rw [hStgEq]; simp [rawStage, hIt, implementCopiesListAux]
  | cons it0 itRest =>
    right
    have hTagEx : ∃ tag : StageTag oc, tag.ps = ps ∧ tag.s = s ∧
        ∀ it ∈ items, it ∈ oc.ctx.ap.resolved.scopeItems oc.rRoot ∧
          ∃ topIdx, (oc.ctx.ap.resolved.scopeItems oc.rRoot)[topIdx]? = some it ∧
            (if s + 1 < ps.S then topIdx = s else ps.S - 1 ≤ topIdx) := by
      by_cases hLt : s + 1 < ps.S
      · simp only [hLt, ↓reduceIte] at hItSpec
        obtain ⟨it, hAtIt, hEqIt⟩ := hItSpec
        let tag : StageTag oc := ⟨ps, hPipe, s, hs, s, it, hAtIt, by simp [hLt]⟩
        refine ⟨tag, rfl, rfl, fun x hx => ?_⟩
        rw [hEqIt, List.mem_singleton] at hx; subst x
        exact ⟨List.mem_of_getElem? hAtIt, s, hAtIt, by simp [hLt]⟩
      · simp only [hLt, ↓reduceIte] at hItSpec
        have hAt0 : (oc.ctx.ap.resolved.scopeItems oc.rRoot)[ps.S - 1]? = some it0 := by
          have hDrop0 : ((oc.ctx.ap.resolved.scopeItems oc.rRoot).drop (ps.S - 1))[0]? = some it0 := by
            rw [← hItSpec, hIt]; rfl
          rwa [List.getElem?_drop, Nat.add_zero] at hDrop0
        let tag : StageTag oc := ⟨ps, hPipe, s, hs, ps.S - 1, it0, hAt0, by simp [hLt]⟩
        refine ⟨tag, rfl, rfl, fun x hx => ?_⟩
        rw [hItSpec] at hx
        obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hx
        rw [List.getElem_drop] at hgk
        have hkLt : ps.S - 1 + k < (oc.ctx.ap.resolved.scopeItems oc.rRoot).length := by
          simp only [List.length_drop] at hk; omega
        exact ⟨List.mem_of_mem_drop hx, ps.S - 1 + k, by rw [List.getElem?_eq_getElem hkLt, hgk], by simp [hLt]⟩
    obtain ⟨tag, hTagPs, hTagS, hItemsOk⟩ := hTagEx
    have hRawFlat : RawFlatSeq oc oc.rRoot oc.fuelRoot (some tag) rawStage :=
      rawFlatSeq_of_scopeItems oc.hRootLt oc.hRootFuel (fun _ => rfl) fun it hit => by
        obtain ⟨hM, topIdx, hAtTop, hRng⟩ := hItemsOk it hit
        refine ⟨hM, fun tag' ht' => ?_⟩
        injection ht' with htEq; subst tag'
        exact .inr ⟨topIdx, hAtTop, hTagPs ▸ hTagS ▸ hRng⟩
    exact ⟨rawStage, nxtS, tag, hTagPs, hTagS, hStgEq, hRawFlat, hNxtS,
      fun v hv => stmtListMentionsVar_pipeStage (fun it hit => (hItemsOk it hit).1) hv⟩

private theorem step_returnOk_seq_inStage {oc : OracleLoopCtx} {envRawRoot env envRaw : Env}
    {phaseW? : Option Nat} {ps : PipeSemSpec} {s : Nat} {rawStage : List Stmt} {nxtStage : Nat}
    {tag : StageTag oc} {x : Stmt} {rest : List Stmt} {kRest : List KontFrame}
    (hPipe : oc.pipe? = some ps) (hsLt : s < ps.S) (hTagPs : tag.ps = ps) (hTagS : tag.s = s)
    (hPhEq : phaseW? = some (2 * s + 1))
    (hLkSem : env.lookupBuf ps.semSym = some (mkSemBuf ps.semId ps.S ps.colMaxVal))
    (hRawFlat : RawFlatSeq oc oc.rRoot oc.fuelRoot (some tag) rawStage)
    (hNxtStage : stmtListMaxVarId rawStage < nxtStage)
    (hMentStage : ∀ v, stmtListMentionsVar v rawStage = true →
      stmtMentionsVar v (scopeBody0 oc oc.rRoot oc.fuelRoot oc.saRoot oc.sfiRoot) = true)
    (hEnv : ScopeEnvInv oc envRawRoot oc.rRoot oc.fuelRoot env envRaw (fun _ => none) [] [] []
      (stmtMentionsVar · (scopeBody0 oc oc.rRoot oc.fuelRoot oc.saRoot oc.sfiRoot)))
    (hRestOk : ∀ f ∈ kRest, KontFrameOuterOk oc envRawRoot phaseW? f)
    (hEq : (implementCopiesListAux rawStage nxtStage).1 ++ ps.sigStmt s :: ps.stagesFrom (s + 1) = x :: rest) :
    TaskOuterInv oc envRawRoot phaseW? (.running x env (.seq rest env :: kRest)) := by
  cases hRawFlat with
  | nil =>
    simp only [implementCopiesListAux, List.nil_append, List.cons.injEq] at hEq
    rcases hEq with ⟨rfl, rfl⟩
    have hTailIndep : KontFramePhaseIndep oc envRawRoot (.seq (ps.stagesFrom (s + 1)) env) :=
      fun _ => .seqPipeStages hPipe (Nat.succ_le_of_lt hsLt) hLkSem hEnv
    exact .inr ⟨⟨none, ⟨(fun _ h => by cases h), .pipeSig hPipe hsLt hLkSem⟩⟩,
      fun f hf => (List.mem_cons.mp hf).elim (fun e => e ▸ hTailIndep phaseW?) (hRestOk f),
      fun _ _ _ _ _ _ _ hK => (List.cons.inj hK).1 ▸ hTailIndep⟩
  | @deadCheck c saC rawRest hc1 hcLt hSaC hNotPos =>
    simp only [implementCopiesListAux, implementCopiesAux, List.cons_append, List.cons.injEq] at hEq
    rcases hEq with ⟨rfl, _⟩
    exact .inl (deadStmt_of_stepCheck hEnv.hSc hc1 hcLt hSaC
      (fun v hv => hMentStage v (by simp [stmtListMentionsVar, stmtMentionsVar, hv])) hNotPos)
  | @cons r0 rawRest tagElem? hTagE hEl hRestFlat =>
    simp only [implementCopiesListAux, List.cons_append, List.cons.injEq] at hEq
    rcases hEq with ⟨rfl, rfl⟩
    simp only [stmtListMaxVarId, Nat.max_lt] at hNxtStage
    have hTagEPh : ∀ tE, tagElem? = some tE → phaseW? = some (2 * tE.s + 1) := fun tE ht => by
      obtain ⟨t, ht', hSEq⟩ := hTagE tE ht; injection ht' with htEq; subst t; rw [hSEq, hTagS, hPhEq]
    have hSpec0 := execStmtSpec_of_rawScopeElem hEl (sameOuterStmt_refl.1 r0 (fun _ => none)) hNxtStage.1
      (hEnv.mono fun v hv => hMentStage v (by simp [stmtListMentionsVar, hv]))
    have hTailOk : KontFrameOuterOk oc envRawRoot phaseW?
        (.seq ((implementCopiesListAux rawRest (implementCopiesAux r0 nxtStage).2).1 ++ ps.sigStmt s :: ps.stagesFrom (s + 1)) env) :=
      .seqPipeInStage hPipe hsLt hTagPs hTagS hPhEq hLkSem hRestFlat
        (by have := implementCopiesAux_nxt_ge r0 nxtStage; omega)
        (fun v hv => hMentStage v (by simp [stmtListMentionsVar, hv])) hEnv
    exact .inr ⟨⟨tagElem?, ⟨hTagEPh, hSpec0⟩⟩,
      fun f hf => (List.mem_cons.mp hf).elim (fun e => e ▸ hTailOk) (hRestOk f),
      fun ps' s' _ _ hP' hs' hSigEq _ => False.elim (notPipeSig_of_rawScopeElem hEl (sameOuterStmt_refl.1 r0 (fun _ => none)) ps' s' hP' hs' hSigEq)⟩

private theorem step_returnOk_seq {oc : OracleLoopCtx} {envRawRoot env : Env}
    {owner : TaskId → Nat} {phaseW? : Option Nat} {x : Stmt} {rest : List Stmt}
    {tid : TaskId} {cs : ConcState} {kRest : List KontFrame}
    (hStage : ∀ ps, oc.pipe? = some ps → ∃ ao phase, phaseW? = some (phase (owner tid)) ∧
      WorkerStageInv ps oc.ctx.opEnv.exprFns oc.N₀ owner ao phase cs)
    (hTid1 : 1 ≤ tid.id)
    (hAt : cs.tasks[tid.id]? = some (.returnOk (.seq (x :: rest) env :: kRest)))
    (hK0 : KontFrameOuterOk oc envRawRoot phaseW? (.seq (x :: rest) env))
    (hRestOk : ∀ f ∈ kRest, KontFrameOuterOk oc envRawRoot phaseW? f) :
    TaskOuterInv oc envRawRoot phaseW? (.running x env (.seq rest env :: kRest)) := by
  generalize hFr : KontFrame.seq (x :: rest) env = fr at hK0
  cases hK0 with
  | cleanup hC => rcases hC with ⟨_, h⟩ | ⟨_, _, h⟩ | ⟨_, _, h⟩ | ⟨_, _, h⟩ <;> rw [← hFr] at h <;> cases h
  | loopNextNoHeap _ | loopNextSpec _ _ => cases hFr
  | seqNoHeap hAll =>
    rcases KontFrame.seq.inj hFr with ⟨hEq, rfl⟩; subst hEq
    simp only [List.all_cons, Bool.and_eq_true] at hAll
    have hTailIndep : KontFramePhaseIndep oc envRawRoot (.seq rest env) := fun _ => .seqNoHeap hAll.2
    exact .inr ⟨⟨none, ⟨(fun _ h => by cases h), .noHeap hAll.1⟩⟩,
      fun f hf => (List.mem_cons.mp hf).elim (fun e => e ▸ hTailIndep phaseW?) (hRestOk f),
      fun _ _ _ _ _ _ _ hK => (List.cons.inj hK).1 ▸ hTailIndep⟩
  | seqDead hD _ =>
    rcases KontFrame.seq.inj hFr with ⟨hEq, rfl⟩; rcases List.cons.inj hEq with ⟨rfl, rfl⟩
    exact .inl hD
  | @seqItems _ _ _ _ _ _ _ _ nxtI hPh hFlat hSOList hNxt hEnv =>
    rcases KontFrame.seq.inj hFr with ⟨hEq, rfl⟩
    cases hFlat with
    | nil => cases hSOList; simp [implementCopiesListAux] at hEq
    | @deadCheck c saC rawRest hc1 hcLt hSaC hNotPos =>
      cases hSOList with
      | cons hSO0 _ =>
        cases hSO0
        simp only [implementCopiesListAux, implementCopiesAux, List.cons.injEq] at hEq
        rcases hEq with ⟨rfl, _⟩
        exact .inl (deadStmt_of_stepCheck hEnv.hSc hc1 hcLt hSaC
          (fun v hv => by simp [stmtListMentionsVar, stmtMentionsVar, hv]) hNotPos)
    | @cons r0 rawRest tagElem? hTagE hEl hRestFlat =>
      cases hSOList with
      | cons hSO0 hSORest =>
        rename_i s0 sRest
        simp only [implementCopiesListAux, List.cons.injEq] at hEq
        rcases hEq with ⟨rfl, rfl⟩
        simp only [stmtListMaxVarId, Nat.max_lt] at hNxt
        have hTagEPh : ∀ tE, tagElem? = some tE → phaseW? = some (2 * tE.s + 1) := fun tE ht =>
          let ⟨tag, ht0, hSEq⟩ := hTagE tE ht; hSEq ▸ hPh tag ht0
        have hSpec0 := execStmtSpec_of_rawScopeElem hEl hSO0 hNxt.1
          (hEnv.mono fun v hv => by simp [stmtListMentionsVar, hv])
        have hTailOk : KontFrameOuterOk oc envRawRoot phaseW?
            (.seq (implementCopiesListAux sRest (implementCopiesAux s0 nxtI).2).1 env) :=
          .seqItems hPh hRestFlat hSORest (by have := implementCopiesAux_nxt_ge s0 nxtI; omega)
            (hEnv.mono fun v hv => by simp [stmtListMentionsVar, hv])
        exact .inr ⟨⟨tagElem?, ⟨hTagEPh, hSpec0⟩⟩,
          fun f hf => (List.mem_cons.mp hf).elim (fun e => e ▸ hTailOk) (hRestOk f),
          fun ps' s' _ _ hP' hs' hSigEq _ => False.elim (notPipeSig_of_rawScopeElem hEl hSO0 ps' s' hP' hs' hSigEq)⟩
  | @seqSyncInitTail tag? rCur fuel fuelC c saC sfiC env0 envRaw loc initOpt rawLoop s1Loop nxtLoop
      hPh hInitP hF hM hc1 hcLt hPar hSaC hSfiC hStp hTag hCPhase hSOLoop hNxtLoop hEnv =>
    rcases KontFrame.seq.inj hFr with ⟨hEq, rfl⟩
    cases initOpt with
    | nil =>
      simp only [List.nil_append, List.cons.injEq] at hEq; rcases hEq with ⟨rfl, rfl⟩
      have hTailIndep : KontFramePhaseIndep oc envRawRoot (.seq [] env) := fun _ => .seqNoHeap rfl
      exact .inr ⟨⟨tag?, ⟨hPh, .childPre hF hM hc1 hcLt hPar hSaC hSfiC hStp hTag hCPhase hSOLoop hNxtLoop hEnv⟩⟩,
        fun f hf => (List.mem_cons.mp hf).elim (fun e => e ▸ hTailIndep phaseW?) (hRestOk f),
        fun _ _ _ _ _ _ _ hK => (List.cons.inj hK).1 ▸ hTailIndep⟩
    | cons u uRest =>
      simp only [List.cons_append, List.cons.injEq] at hEq; rcases hEq with ⟨rfl, rfl⟩
      obtain ⟨hNHu, hNSu⟩ := hInitP x List.mem_cons_self
      have hTailOk : KontFrameOuterOk oc envRawRoot phaseW? (.seq (uRest ++ [(implementCopiesAux s1Loop nxtLoop).1]) env) :=
        .seqSyncInitTail hPh (fun y hy => hInitP y (List.mem_cons_of_mem _ hy))
          hF hM hc1 hcLt hPar hSaC hSfiC hStp hTag hCPhase hSOLoop hNxtLoop hEnv
      exact .inr ⟨⟨none, ⟨(fun _ h => by cases h), .noHeap hNHu⟩⟩,
        fun f hf => (List.mem_cons.mp hf).elim (fun e => e ▸ hTailOk) (hRestOk f),
        fun ps' s' _ _ hP' hs' hSigEq _ => False.elim (hNSu ps' s' hP' hs' hSigEq)⟩
  | @seqPipeStages ps s env0 envRaw hPipe hsLe hLkSem hEnv =>
    rcases KontFrame.seq.inj hFr with ⟨hEq, rfl⟩
    have hsLt : s < ps.S := by
      by_contra hGe; have hEqS : s = ps.S := by omega
      rw [hEqS, ps.stagesFrom_end] at hEq; cases hEq
    rw [ps.stagesFrom_eq_cons hsLt, List.cons.injEq] at hEq; rcases hEq with ⟨rfl, rfl⟩
    have hTailOk : KontFrameOuterOk oc envRawRoot phaseW?
        (.seq (ps.stageStmts s ++ ps.sigStmt s :: ps.stagesFrom (s + 1)) env) :=
      .seqPipeAfterWait hPipe hsLt hLkSem hEnv
    exact .inr ⟨⟨none, ⟨(fun _ h => by cases h), .pipeWait hPipe hsLt hLkSem⟩⟩,
      fun f hf => (List.mem_cons.mp hf).elim (fun e => e ▸ hTailOk) (hRestOk f),
      fun ps' s' _ _ hP' _ hSigEq _ => by
        rw [hPipe, Option.some.injEq] at hP'; subst ps'; exact False.elim (PipeSemSpec.waitStmt_ne_sigStmt hSigEq)⟩
  | @seqPipeAfterWait ps s env0 envRaw hPipe hsLt hLkSem hEnv =>
    rcases KontFrame.seq.inj hFr with ⟨hEq, rfl⟩
    obtain ⟨ao, phase, hPhW, hSt⟩ := hStage ps hPipe
    have hPhS : phase (owner tid) = 2 * s + 1 :=
      phase_eq_of_returnOk_afterWait hSt hTid1 hsLt hLkSem (hEq ▸ hAt)
    have hPhEq : phaseW? = some (2 * s + 1) := hPhW.trans (congrArg some hPhS)
    rcases pipeStage_decompose hPipe hsLt with hEmp | ⟨rawStage, nxtS, tag, hTP, hTS, hStgEq, hRF, hNxtS, hMS⟩
    · rw [hEmp, List.nil_append, List.cons.injEq] at hEq; rcases hEq with ⟨rfl, rfl⟩
      have hTailIndep : KontFramePhaseIndep oc envRawRoot (.seq (ps.stagesFrom (s + 1)) env) :=
        fun _ => .seqPipeStages hPipe (Nat.succ_le_of_lt hsLt) hLkSem hEnv
      exact .inr ⟨⟨none, ⟨(fun _ h => by cases h), .pipeSig hPipe hsLt hLkSem⟩⟩,
        fun f hf => (List.mem_cons.mp hf).elim (fun e => e ▸ hTailIndep phaseW?) (hRestOk f),
        fun _ _ _ _ _ _ _ hK => (List.cons.inj hK).1 ▸ hTailIndep⟩
    · rw [hStgEq] at hEq
      exact step_returnOk_seq_inStage hPipe hsLt hTP hTS hPhEq hLkSem hRF hNxtS hMS hEnv hRestOk hEq.symm
  | seqPipeInStage hPipe hsLt hTagPs hTagS hPhEq hLkSem hRawFlat hNxtStage hMentStage hEnv =>
    rcases KontFrame.seq.inj hFr with ⟨hEq, rfl⟩
    exact step_returnOk_seq_inStage hPipe hsLt hTagPs hTagS hPhEq hLkSem hRawFlat hNxtStage hMentStage hEnv hRestOk hEq.symm
  | @seqPipeAtSig ps s env0 envRaw hPipe hsLt _ hLkSem hEnv =>
    rcases KontFrame.seq.inj hFr with ⟨hEq, rfl⟩; rcases List.cons.inj hEq with ⟨rfl, rfl⟩
    have hTailIndep : KontFramePhaseIndep oc envRawRoot (.seq (ps.stagesFrom (s + 1)) env) :=
      fun _ => .seqPipeStages hPipe (Nat.succ_le_of_lt hsLt) hLkSem hEnv
    exact .inr ⟨⟨none, ⟨(fun _ h => by cases h), .pipeSig hPipe hsLt hLkSem⟩⟩,
      fun f hf => (List.mem_cons.mp hf).elim (fun e => e ▸ hTailIndep phaseW?) (hRestOk f),
      fun _ _ _ _ _ _ _ hK => (List.cons.inj hK).1 ▸ hTailIndep⟩

private theorem step_returnOk {oc : OracleLoopCtx} {envRawRoot : Env}
    {owner : TaskId → Nat} {phaseW? : Option Nat} {k : List KontFrame}
    {tid : TaskId} {isPar : Bool} {cs cs' : ConcState}
    (hStage : ∀ ps, oc.pipe? = some ps → ∃ ao phase, phaseW? = some (phase (owner tid)) ∧
      WorkerStageInv ps oc.ctx.opEnv.exprFns oc.N₀ owner ao phase cs)
    (hTid1 : 1 ≤ tid.id)
    (hAt : cs.tasks[tid.id]? = some (.returnOk k))
    (hK : ∀ f ∈ k, KontFrameOuterOk oc envRawRoot phaseW? f)
    (hStep : NoFailStep oc.ctx.opEnv tid isPar cs cs') :
    cs'.tasks.length = cs.tasks.length ∧
    (∀ j, j ≠ tid.id → j < cs.tasks.length → cs'.tasks[j]? = cs.tasks[j]?) ∧
    (∀ ts', cs'.tasks[tid.id]? = some ts' → TaskOuterInv oc envRawRoot phaseW? ts') := by
  have hTidLt : tid.id < cs.tasks.length := (List.getElem?_eq_some_iff.mp hAt).1
  have hSet : ∀ {ts' : TaskStatus} {sh' : RuntimeState},
      TaskOuterInv oc envRawRoot phaseW? ts' →
      ({ cs.setTask tid ts' with shared := sh' } : ConcState).tasks.length = cs.tasks.length ∧
      (∀ j, j ≠ tid.id → j < cs.tasks.length → ({ cs.setTask tid ts' with shared := sh' } : ConcState).tasks[j]? = cs.tasks[j]?) ∧
      (∀ ts'', ({ cs.setTask tid ts' with shared := sh' } : ConcState).tasks[tid.id]? = some ts'' → TaskOuterInv oc envRawRoot phaseW? ts'') := by
    intro ts' sh' hT
    refine ⟨by simp [ConcState.setTask], fun j hNe _ => by simp [ConcState.setTask, List.getElem?_set_ne (Ne.symm hNe)], fun ts'' hA => ?_⟩
    simp only [ConcState.setTask, List.getElem?_set_self hTidLt, Option.some.injEq] at hA; exact hA ▸ hT
  cases hStep with
  | ret_done hA => rw [hA, Option.some.injEq] at hAt; cases hAt; exact hSet (sh' := cs.shared) trivial
  | ret_seq_nil hA | ret_restoreEnv hA | ret_loopNext_nil hA | ret_joinLoop hA _ _ =>
    rw [hA, Option.some.injEq] at hAt; cases hAt
    exact hSet (sh' := cs.shared) fun f hf => hK f (List.mem_cons_of_mem _ hf)
  | ret_freeOnExit hA =>
    rw [hA, Option.some.injEq] at hAt; cases hAt
    exact hSet fun f hf => hK f (List.mem_cons_of_mem _ hf)
  | ret_seq_cons hA =>
    rw [hA, Option.some.injEq] at hAt; cases hAt
    exact hSet (sh' := cs.shared) (step_returnOk_seq hStage hTid1 hA (hK _ List.mem_cons_self)
      fun f hf => hK f (List.mem_cons_of_mem _ hf))
  | ret_loopNext_cons hA =>
    rw [hA, Option.some.injEq] at hAt; cases hAt
    have hK0 := hK _ List.mem_cons_self
    have hRestOk : ∀ f ∈ _, KontFrameOuterOk oc envRawRoot phaseW? f := fun f hf => hK f (List.mem_cons_of_mem _ hf)
    refine hSet (sh' := cs.shared) ?_
    generalize hFr : KontFrame.loopNext _ (_ :: _) _ _ = fr at hK0
    cases hK0 with
    | loopNextNoHeap hNH =>
      rcases KontFrame.loopNext.inj hFr with ⟨rfl, rfl, rfl, rfl⟩
      exact .inr ⟨⟨none, ⟨(fun _ h => by cases h), .noHeap hNH⟩⟩,
        fun f hf => (List.mem_cons.mp hf).elim (fun e => e ▸ .loopNextNoHeap hNH) (hRestOk f),
        fun _ _ _ _ _ _ _ hK => by cases hK⟩
    | loopNextSpec hPh hAll =>
      rcases KontFrame.loopNext.inj hFr with ⟨rfl, rfl, rfl, rfl⟩
      exact .inr ⟨⟨_, ⟨hPh, hAll _ List.mem_cons_self⟩⟩,
        fun f hf => (List.mem_cons.mp hf).elim
          (fun e => e ▸ .loopNextSpec hPh fun y hy => hAll y (List.mem_cons_of_mem _ hy)) (hRestOk f),
        fun _ _ _ _ _ _ _ hK => by cases hK⟩
    | cleanup hC => rcases hC with ⟨_, h⟩ | ⟨_, _, h⟩ | ⟨_, _, h⟩ | ⟨_, _, h⟩ <;> rw [← hFr] at h <;> cases h
    | _ => cases hFr
  | _ => simp only [hAt, Option.some.injEq, reduceCtorEq] at *

/-! ### Section 2: `WorkerOuterTaskInv` Preservation, Traces, & Loop-Entry Initialization -/

private theorem noFailStep_preserves_workerOuterTaskInv_samePhase {oc : OracleLoopCtx}
    {envRawOf : Nat → Env} {owner : TaskId → Nat} {phase? : Option (Nat → Nat)}
    {tid : TaskId} {isPar : Bool} {cs cs' : ConcState}
    (hOT : WorkerOuterTaskInv oc envRawOf owner phase? cs)
    (hNotWait : ∀ ps s env k, oc.pipe? = some ps → s < ps.S →
      cs.tasks[tid.id]? = some (.running (ps.waitStmt s) env k) →
      env.lookupBuf ps.semSym = some (mkSemBuf ps.semId ps.S ps.colMaxVal) → False)
    (hNotSig : ∀ ps s env k, oc.pipe? = some ps → s < ps.S →
      cs.tasks[tid.id]? = some (.running (ps.sigStmt s) env k) →
      env.lookupBuf ps.semSym = some (mkSemBuf ps.semId ps.S ps.colMaxVal) → False)
    (hStage : ∀ ps, oc.pipe? = some ps → ∃ ao phase, phase? = some phase ∧
      WorkerStageInv ps oc.ctx.opEnv.exprFns oc.N₀ owner ao phase cs)
    (hNe0 : tid ≠ ⟨0⟩) (hN0Le : oc.N₀ ≤ cs.shared.heap.allocs.length) (hCM : ConcCoordMapInRange cs)
    (hStep : NoFailStep oc.ctx.opEnv tid isPar cs cs') :
    WorkerOuterTaskInv oc envRawOf (updateOwner owner tid cs.tasks.length cs'.tasks.length) phase? cs' := by
  have hTidLt := noFailStep_tid_lt hStep
  have hTid1 : 1 ≤ tid.id := by have : tid.id ≠ 0 := fun h => hNe0 (by cases tid; simp_all); omega
  obtain ⟨ts, hAt⟩ : ∃ ts, cs.tasks[tid.id]? = some ts := ⟨cs.tasks[tid.id]'hTidLt, List.getElem?_eq_getElem hTidLt⟩
  have hT := hOT tid.id ts hTid1 hAt
  have hOwnTid : owner ⟨tid.id⟩ = owner tid := by cases tid; rfl
  rw [hOwnTid] at hT
  have hUpdLt : ∀ j < cs.tasks.length, updateOwner owner tid cs.tasks.length cs'.tasks.length ⟨j⟩ = owner ⟨j⟩ :=
    fun j hj => by unfold updateOwner; simp [show ¬ (cs.tasks.length ≤ j ∧ j < cs'.tasks.length) by omega]
  have hUpdGe : ∀ j, cs.tasks.length ≤ j → j < cs'.tasks.length →
      updateOwner owner tid cs.tasks.length cs'.tasks.length ⟨j⟩ = owner tid :=
    fun j h1 h2 => by unfold updateOwner; simp [h1, h2]
  cases ts with
  | running stmt env k =>
    rcases hT with hDead | ⟨⟨tag?, hTagPh, hSpec⟩, hK, _⟩
    · exact False.elim (hDead tid isPar cs cs' k hAt hStep)
    · have hPost := step_execStmtSpec hSpec hTagPh
        (fun ps s hP hs hEq hLk => hNotWait ps s env k hP hs (hEq ▸ hAt) hLk)
        (fun ps s hP hs hEq hLk => hNotSig ps s env k hP hs (hEq ▸ hAt) hLk)
        hTid1 hN0Le hCM hAt hStep
      intro j ts' hj hAt'
      have hJLt' := (List.getElem?_eq_some_iff.mp hAt').1
      by_cases hJOld : j < cs.tasks.length
      · rw [hUpdLt j hJOld]
        by_cases hJEq : j = tid.id
        · subst hJEq; rw [hOwnTid]
          have hSelf := hPost.2.2.1 ts' hAt'
          cases ts' with
          | running s' env' k' =>
            exact .inr ⟨hSelf.1, fun f hf => (hSelf.2.1 f hf).elim (hK f) id,
              fun _ _ _ _ _ _ _ hKEq => False.elim (hSelf.2.2 _ _ _ hKEq)⟩
          | returnOk k' => exact fun f hf => (hSelf f hf).elim (hK f) id
          | unwindFail _ _ | done _ => exact False.elim hSelf
        · rw [hPost.2.1 j hJEq hJOld] at hAt'; exact hOT j ts' hj hAt'
      · rw [hUpdGe j (by omega) hJLt']
        obtain ⟨s', env', tag', rfl, hTagPh', hSpec'⟩ := hPost.2.2.2 j ts' (by omega) hAt'
        exact .inr ⟨⟨tag', ⟨hTagPh', hSpec'⟩⟩, (fun _ h => by cases h), (fun _ _ _ _ _ _ _ h => by cases h)⟩
  | returnOk k =>
    have hStageW : ∀ ps, oc.pipe? = some ps → ∃ ao phase,
        (phase?.map fun ph => ph (owner tid)) = some (phase (owner tid)) ∧
        WorkerStageInv ps oc.ctx.opEnv.exprFns oc.N₀ owner ao phase cs := fun ps hP =>
      let ⟨ao, phase, hPh, hSt⟩ := hStage ps hP; ⟨ao, phase, by simp [hPh], hSt⟩
    obtain ⟨hLenEq, hOther, hSelf⟩ := step_returnOk hStageW hTid1 hAt hT hStep
    intro j ts' hj hAt'
    have hJLt : j < cs.tasks.length := by have := (List.getElem?_eq_some_iff.mp hAt').1; omega
    rw [hUpdLt j hJLt]
    by_cases hJEq : j = tid.id
    · subst hJEq; rw [hOwnTid]; exact hSelf ts' hAt'
    · rw [hOther j hJEq hJLt] at hAt'; exact hOT j ts' hj hAt'
  | unwindFail _ _ => exact False.elim hT
  | done _ => cases hStep <;> rename_i hA <;> (rw [hA, Option.some.injEq] at hAt; cases hAt)

/-- Single-step preservation of `WorkerOuterTaskInv` for both Mode 1 (`oc.pipe? = none`) and
    Mode 2 (`oc.pipe? = some ps` with `WorkerStageInv` and `PhaseStepRel`). -/
theorem noFailStep_preserves_workerOuterTaskInv {oc : OracleLoopCtx} {envRawOf : Nat → Env}
    {owner : TaskId → Nat} {phase? phase'? : Option (Nat → Nat)}
    {tid : TaskId} {isPar : Bool} {cs cs' : ConcState}
    (hOT : WorkerOuterTaskInv oc envRawOf owner phase? cs)
    (hMode : (oc.pipe? = none ∧ phase? = none ∧ phase'? = none) ∨
      (∃ ps ao ao' phase phase', oc.pipe? = some ps ∧ phase? = some phase ∧ phase'? = some phase' ∧
        WorkerStageInv ps oc.ctx.opEnv.exprFns oc.N₀ owner ao phase cs ∧
        WorkerStageInv ps oc.ctx.opEnv.exprFns oc.N₀
          (updateOwner owner tid cs.tasks.length cs'.tasks.length) ao' phase' cs' ∧
        PhaseStepRel ps owner tid cs phase phase'))
    (hNe0 : tid ≠ ⟨0⟩) (hN0Le : oc.N₀ ≤ cs.shared.heap.allocs.length) (hCM : ConcCoordMapInRange cs)
    (hStep : NoFailStep oc.ctx.opEnv tid isPar cs cs') :
    WorkerOuterTaskInv oc envRawOf (updateOwner owner tid cs.tasks.length cs'.tasks.length) phase'? cs' := by
  have hTidLt := noFailStep_tid_lt hStep
  have hTid1 : 1 ≤ tid.id := by have : tid.id ≠ 0 := fun h => hNe0 (by cases tid; simp_all); omega
  rcases hMode with ⟨hPipeNone, rfl, rfl⟩ | ⟨ps, ao, ao', phase, phase', hPipe, rfl, rfl, hSt, hSt', hPhRel⟩
  · exact noFailStep_preserves_workerOuterTaskInv_samePhase hOT
      (fun _ _ _ _ h => by rw [hPipeNone] at h; cases h)
      (fun _ _ _ _ h => by rw [hPipeNone] at h; cases h)
      (fun _ h => by rw [hPipeNone] at h; cases h) hNe0 hN0Le hCM hStep
  · cases hPhRel with
    | unchanged hNoW hNoS =>
      exact noFailStep_preserves_workerOuterTaskInv_samePhase hOT
        (fun ps' s env k hP hs hAt hLk => by rw [hPipe, Option.some.injEq] at hP; subst ps'; exact hNoW s env k hs hAt hLk)
        (fun ps' s env k hP hs hAt hLk => by rw [hPipe, Option.some.injEq] at hP; subst ps'; exact hNoS s env k hs hAt hLk)
        (fun ps' hP => by rw [hPipe, Option.some.injEq] at hP; subst ps'; exact ⟨ao, phase, rfl, hSt⟩) hNe0 hN0Le hCM hStep
    | @wait s envBody kWrap hs hTidEq hPhEq hAtW hDescDone =>
      have hAtW0 := hAtW; unfold PipeSemSpec.waitStmt at hAtW
      cases hStep with
      | step_check_pass hA hEv hTr =>
        rw [hA, Option.some.injEq] at hAtW; cases hAtW
        have hT := hOT tid.id _ hTid1 hAtW0
        rw [show owner ⟨tid.id⟩ = owner tid by cases tid; rfl] at hT
        rcases hT with hDead | ⟨_, hK, _⟩
        · exact False.elim (hDead tid false cs _ _ hAtW0 (NoFailStep.step_check_pass hA hEv hTr))
        · intro j ts' hj hAt'
          simp only [ConcState.setTask] at hAt' ⊢
          have hJLt : j < cs.tasks.length := by have := (List.getElem?_eq_some_iff.mp hAt').1; simpa using this
          have hUpd : updateOwner owner tid cs.tasks.length (cs.tasks.set tid.id
              (.returnOk (.seq (ps.stageStmts s ++ ps.sigStmt s :: ps.stagesFrom (s + 1)) envBody :: kWrap))).length ⟨j⟩ = owner ⟨j⟩ := by
            unfold updateOwner; simp [show ¬ (cs.tasks.length ≤ j ∧ j < cs.tasks.length) by omega]
          rw [hUpd]
          by_cases hJEq : j = tid.id
          · subst hJEq; rw [List.getElem?_set_self hTidLt, Option.some.injEq] at hAt'; subst ts'
            rw [show owner ⟨tid.id⟩ = owner tid by cases tid; rfl]
            simp only [Option.map_some, ↓reduceIte]
            intro f hf
            have hfEven : KontFrameOuterOk oc (envRawOf (owner tid)) (some (2 * s)) f := by
              simpa [hPhEq] using hK f hf
            exact kontFrameOuterOk_even_phaseIndep hfEven (some (2 * s + 1))
          · rw [List.getElem?_set_ne (Ne.symm hJEq)] at hAt'
            by_cases hOwnEq : owner ⟨j⟩ = owner tid
            · have hJGe : 1 + ps.m ≤ j := by
                by_contra hLt
                have hRO := hSt.root_own (j - 1) (by omega)
                rw [show TaskId.mk (1 + (j - 1)) = ⟨j⟩ by congr 1; omega] at hRO; omega
              rw [hDescDone j hJGe hJLt hOwnEq, Option.some.injEq] at hAt'; subst ts'; trivial
            · simpa [hOwnEq] using hOT j ts' hj hAt'
      | _ => simp only [hAtW, Option.some.injEq, TaskStatus.running.injEq, reduceCtorEq, false_and] at *
    | @sig s envBody kWrap hs hTidEq hPhEq hAtS hDescDone =>
      have hAtS0 := hAtS; unfold PipeSemSpec.sigStmt at hAtS
      cases hStep with
      | step_check_pass hA hEv hTr =>
        rw [hA, Option.some.injEq] at hAtS; cases hAtS
        have hT := hOT tid.id _ hTid1 hAtS0
        rw [show owner ⟨tid.id⟩ = owner tid by cases tid; rfl] at hT
        rcases hT with hDead | ⟨_, _, hSigIndep⟩
        · exact False.elim (hDead tid false cs _ _ hAtS0 (NoFailStep.step_check_pass hA hEv hTr))
        · have hWrapClean : OnlyCleanupKont kWrap := by
            have hwLt : owner tid < ps.m := by
              have := hSt.owner_lt_m tid.id hTid1 hTidLt; rwa [show TaskId.mk tid.id = tid by cases tid; rfl] at this
            obtain ⟨ts0, hAt0, hRP⟩ := hSt'.root_phase (owner tid) hwLt
            rw [← hTidEq] at hAt0
            simp only [ConcState.setTask, List.getElem?_set_self hTidLt, Option.some.injEq] at hAt0
            simp only [↓reduceIte] at hRP
            obtain ⟨ph, ts', hPhE, hTsE, hRP⟩ : ∃ ph ts', 2 * s + 2 = ph ∧
                TaskStatus.returnOk (.seq (ps.stagesFrom (s + 1)) envBody :: kWrap) = ts' ∧
                WorkerRootPhase ps oc.ctx.opEnv.exprFns oc.N₀ (owner tid) ao' ph ts' := ⟨_, ts0, rfl, hAt0, hRP⟩
            cases hRP with
            | beforeWait _ _ hCl => exact (List.cons.inj (TaskStatus.returnOk.inj hTsE)).2 ▸ hCl
            | afterStagesSeq hCl => exact (List.cons.inj (TaskStatus.returnOk.inj hTsE)).2 ▸ hCl
            | afterStagesWrap hCl =>
              rcases hCl _ (TaskStatus.returnOk.inj hTsE ▸ List.mem_cons_self) with ⟨_, h⟩ | ⟨_, _, h⟩ <;> cases h
            | inStageRet _ _ _ _ _ => omega
            | wrapper _ _ _ | atWait _ _ _ | inStageRun _ _ _ _ _ _ _ | atSig _ _ _ | finished => cases hTsE
          have hHeadIndep := hSigIndep ps s envBody kWrap hPipe hs rfl rfl
          intro j ts' hj hAt'
          simp only [ConcState.setTask] at hAt' ⊢
          have hJLt : j < cs.tasks.length := by have := (List.getElem?_eq_some_iff.mp hAt').1; simpa using this
          have hUpd : updateOwner owner tid cs.tasks.length (cs.tasks.set tid.id
              (.returnOk (.seq (ps.stagesFrom (s + 1)) envBody :: kWrap))).length ⟨j⟩ = owner ⟨j⟩ := by
            unfold updateOwner; simp [show ¬ (cs.tasks.length ≤ j ∧ j < cs.tasks.length) by omega]
          rw [hUpd]
          by_cases hJEq : j = tid.id
          · subst hJEq; rw [List.getElem?_set_self hTidLt, Option.some.injEq] at hAt'; subst ts'
            rw [show owner ⟨tid.id⟩ = owner tid by cases tid; rfl]
            simp only [Option.map_some, ↓reduceIte]
            intro f hf
            rcases List.mem_cons.mp hf with rfl | hInW
            · exact hHeadIndep (some (2 * s + 2))
            · exact .cleanup ((hWrapClean f hInW).elim .inl (fun h => .inr (.inl h)))
          · rw [List.getElem?_set_ne (Ne.symm hJEq)] at hAt'
            by_cases hOwnEq : owner ⟨j⟩ = owner tid
            · have hJGe : 1 + ps.m ≤ j := by
                by_contra hLt
                have hRO := hSt.root_own (j - 1) (by omega)
                rw [show TaskId.mk (1 + (j - 1)) = ⟨j⟩ by congr 1; omega] at hRO; omega
              rw [hDescDone j hJGe hJLt hOwnEq, Option.some.injEq] at hAt'; subst ts'; trivial
            · simpa [hOwnEq] using hOT j ts' hj hAt'
      | _ => simp only [hAtS, Option.some.injEq, TaskStatus.running.injEq, reduceCtorEq, false_and] at *

/-- Trace preservation of `WorkerOuterTaskInv` for Mode 1 (`oc.pipe? = none`). -/
theorem traceOwned_preserves_workerOuterTaskInv_mode1 {oc : OracleLoopCtx} {envRawOf : Nat → Env}
    {owner ownerFin : TaskId → Nat} {ao : AllocId → Nat}
    {steps : List (TaskId × Bool)} {cs₀ cs₁ : ConcState} {keys : List Nat}
    (hPipeNone : oc.pipe? = none)
    (hInv : ConcStepInv cs₀) (hAl : WorkerAllocInv oc.N₀ owner ao cs₀)
    (hOM : OuterMetaInv oc.N₀ cs₀.shared.heap cs₀.shared.heap)
    (hCM : ConcCoordMapInRange cs₀)
    (hOT : WorkerOuterTaskInv oc envRawOf owner none cs₀)
    (hNo0 : ∀ p ∈ steps, p.1 ≠ ⟨0⟩)
    (hTr : TraceOwned oc.ctx.opEnv owner steps cs₀ cs₁ keys ownerFin) :
    WorkerOuterTaskInv oc envRawOf ownerFin none cs₁ := by
  have hAux : ∀ {h₀ : Heap} {owner ownerFin : TaskId → Nat} {ao : AllocId → Nat}
      {steps : List (TaskId × Bool)} {cs₀ cs₁ : ConcState} {keys : List Nat},
      ConcStepInv cs₀ → WorkerAllocInv oc.N₀ owner ao cs₀ → OuterMetaInv oc.N₀ h₀ cs₀.shared.heap →
      ConcCoordMapInRange cs₀ → WorkerOuterTaskInv oc envRawOf owner none cs₀ →
      (∀ p ∈ steps, p.1 ≠ ⟨0⟩) → TraceOwned oc.ctx.opEnv owner steps cs₀ cs₁ keys ownerFin →
      WorkerOuterTaskInv oc envRawOf ownerFin none cs₁ := by
    intro h₀ owner ownerFin ao steps cs₀ cs₁ keys hI hA hO hC hT hN hTr'
    induction hTr' generalizing ao with
    | nil _ _ => exact hT
    | cons hSt _ ih =>
      have hNe0 := hN _ List.mem_cons_self
      exact ih (noFailStep_preserves_stepInv hI hSt) (noFailStep_preserves_workerAllocInv hI hA hSt hNe0)
        (noFailStep_preserves_outerMetaInv hI hA hO hNe0 hSt)
        (noFailStep_preserves_concCoordMapInRange hC hNe0 hSt)
        (noFailStep_preserves_workerOuterTaskInv hT (.inl ⟨hPipeNone, rfl, rfl⟩) hNe0 hO.n0_le_h hC hSt)
        (fun p hp => hN p (List.mem_cons_of_mem _ hp))
  exact hAux hInv hAl hOM hCM hOT hNo0 hTr

/-- Trace preservation of `WorkerOuterTaskInv` together with `WorkerStageInv` for Mode 2 (`oc.pipe? = some ps`). -/
theorem traceOwned_preserves_workerOuterTaskInv_mode2 {oc : OracleLoopCtx} {envRawOf : Nat → Env}
    {ps : PipeSemSpec} {owner ownerFin : TaskId → Nat} {ao : AllocId → Nat} {phase : Nat → Nat}
    {steps : List (TaskId × Bool)} {cs₀ cs₁ : ConcState} {keys : List Nat}
    (hPipe : oc.pipe? = some ps)
    (hInv : ConcStepInv cs₀) (hSp : WorkerSpawnInv (1 + ps.m) owner cs₀)
    (hSt : WorkerStageInv ps oc.ctx.opEnv.exprFns oc.N₀ owner ao phase cs₀)
    (hCM : ConcCoordMapInRange cs₀)
    (hOT : WorkerOuterTaskInv oc envRawOf owner (some phase) cs₀)
    (hNo0 : ∀ p ∈ steps, p.1 ≠ ⟨0⟩)
    (hTr : TraceOwned oc.ctx.opEnv owner steps cs₀ cs₁ keys ownerFin) :
    ∃ aoFin phaseFin,
      WorkerStageInv ps oc.ctx.opEnv.exprFns oc.N₀ ownerFin aoFin phaseFin cs₁ ∧
      WorkerOuterTaskInv oc envRawOf ownerFin (some phaseFin) cs₁ := by
  induction hTr generalizing ao phase with
  | nil _ _ => exact ⟨ao, phase, hSt, hOT⟩
  | cons hStep _ ih =>
    have hNe0 := hNo0 _ List.mem_cons_self
    obtain ⟨phase', hSt', hPhRel⟩ := noFailStep_preserves_workerStageInv hInv hSp hSt hStep hNe0
    exact ih (noFailStep_preserves_stepInv hInv hStep) (noFailStep_preserves_workerSpawnInv hInv hSp hStep hNe0) hSt'
      (noFailStep_preserves_concCoordMapInRange hCM hNe0 hStep)
      (noFailStep_preserves_workerOuterTaskInv hOT (.inr ⟨ps, ao, _, phase, phase', hPipe, rfl, rfl, hSt, hSt', hPhRel⟩)
        hNe0 hSt.n0_le hCM hStep)
      (fun p hp => hNo0 p (List.mem_cons_of_mem _ hp))

/-- Construct `OracleLoopCtx` for a Mode-1 data-parallel loop. -/
def mkOracleLoopCtx_mode1 {ctx : SimCtx} {sym : Var} {mwE : Expr} {bounds : IntervalExpr}
    {stepE? : Option Expr} {bodyOpt : Stmt} {envPre : Env} {stPre : RuntimeState}
    (pm : PrefixLoopMatch ctx sym mwE bounds stepE? bodyOpt envPre stPre) : OracleLoopCtx where
  ctx := ctx
  N₀ := stPre.heap.allocs.length
  φ := pm.φ
  live := pm.live
  stRaw := pm.stRaw
  rRoot := pm.r
  fuelRoot := pm.fuel
  saRoot := pm.sa
  sfiRoot := pm.sfi
  hSaRoot := pm.hFind
  hSfiRoot := pm.hSfi
  pipe? := none
  hPipeStage := fun _ h => by cases h
  hPipeSems := fun _ h => by cases h
  hPipeSemSym := fun _ h => by cases h
  hRoot1 := pm.hr1
  hRootLt := pm.hrLt
  hRootFuel := pm.hFuel

/-- Construct `OracleLoopCtx` for a Mode-2 pipelined loop. -/
def mkOracleLoopCtx_mode2 {ctx : SimCtx} {sym : Var} {mwE : Expr} {bounds : IntervalExpr}
    {stepE? : Option Expr} {bodyOpt : Stmt} {envPre : Env} {stPre : RuntimeState}
    (pm : PrefixLoopMatch ctx sym mwE bounds stepE? bodyOpt envPre stPre)
    (pi : PipelinedLoopInfo ctx pm.r pm.sa pm.sfi pm.sci pm.live pm.rawLoopBody pm.s1Body envPre pm.loopEnvRaw stPre pm.stRaw)
    {iters : List Int} (mb : Mode2PipeBundle pm pi iters) : OracleLoopCtx where
  ctx := ctx
  N₀ := stPre.heap.allocs.length
  φ := pm.φ
  live := pm.live
  stRaw := pm.stRaw
  rRoot := pm.r
  fuelRoot := pm.fuel
  saRoot := pm.sa
  sfiRoot := pm.sfi
  hSaRoot := pm.hFind
  hSfiRoot := pm.hSfi
  pipe? := some mb.ps
  hPipeStage := fun ps h => by injection h with hEq; subst ps; exact mb.hStageList
  hPipeSems := fun ps h => by
    injection h with hEq; subst ps
    rw [mb.hSemId]; exact pi.hLenEq.trans (congrArg (fun st : RuntimeState => st.heap.allocs.length) pi.hStEqRaw).symm
  hPipeSemSym := fun ps h => by
    injection h with hEq; subst ps; exact ⟨pm.sci, pm.hSci, mb.hSemSym ▸ pi.hSem⟩
  hRoot1 := pm.hr1
  hRootLt := pm.hrLt
  hRootFuel := pm.hFuel

theorem prefixLoopMatch_eval_lb_step_raw {ctx : SimCtx} {sym : Var} {mwE : Expr}
    {bounds : IntervalExpr} {stepE? : Option Expr} {bodyOpt : Stmt} {envPre : Env} {stPre : RuntimeState}
    (pm : PrefixLoopMatch ctx sym mwE bounds stepE? bodyOpt envPre stPre)
    {iv : Interval} {step : Int}
    (hBnd : evalPureInterval ctx.opEnv.exprFns envPre bounds = .ok (some iv.min, some iv.max))
    (hStp : evalPureInt ctx.opEnv.exprFns envPre pm.sa.step = .ok step) :
    evalPureInterval ctx.opEnv.exprFns pm.loopEnvRaw pm.sfi.loopBounds = .ok (some iv.min, some iv.max) ∧
    evalPureInt ctx.opEnv.exprFns pm.loopEnvRaw pm.sa.step = .ok step := by
  obtain ⟨_, _, hScV⟩ := ctx.ha.scopeValid_of_find pm.hr1 pm.hrLt pm.hFind
  have hSfV := ctx.hf.scopeFoldValid pm.hr1 pm.hrLt pm.hSfi
  have hLB' : evalIntervalExpr ctx.opEnv.exprFns (fun _ => false) envPre {} pm.sfi.loopBounds = .ok (iv, {}) := by
    rw [pm.hBndEq] at hBnd
    have h1 := (evalPureInterval_iff ..).mp hBnd
    unfold evalIntervalExpr
    cases hMin : pm.sfi.loopBounds.min with
    | none => simp [hMin, OptEndpointEval] at h1
    | some eLo =>
      cases hMax : pm.sfi.loopBounds.max with
      | none => simp [hMax, OptEndpointEval] at h1
      | some eHi =>
        simp only [hMin, hMax, OptEndpointEval] at h1
        have hLoP := (hSfV.loopBounds_safe.1 eLo hMin).1
        have hHiP := (hSfV.loopBounds_safe.2 eHi hMax).1
        have hEvLo : evalIntExpr ctx.opEnv.exprFns (fun _ => false) envPre {} eLo = .ok (iv.min, {}) := by
          unfold evalIntExpr; rw [evalExpr_eq_evalPureExpr hLoP, evalPureInt_eq_ok_iff.mp h1.1]; rfl
        have hEvHi : evalIntExpr ctx.opEnv.exprFns (fun _ => false) envPre {} eHi = .ok (iv.max, {}) := by
          unfold evalIntExpr; rw [evalExpr_eq_evalPureExpr hHiP, evalPureInt_eq_ok_iff.mp h1.2]; rfl
        simp [hEvLo, hEvHi, bind, Except.bind]
  have hStp' : evalIntExpr ctx.opEnv.exprFns (fun _ => false) envPre {} pm.sa.step = .ok (step, {}) := by
    unfold evalIntExpr; rw [evalExpr_eq_evalPureExpr hScV.step_safe.1, evalPureInt_eq_ok_iff.mp hStp]; rfl
  have hLBSafeT : IntervalSafe (fun _ => True) pm.sfi.loopBounds :=
    ⟨fun e he => ⟨(hSfV.loopBounds_safe.1 e he).1, (hSfV.loopBounds_safe.1 e he).2.1, fun _ _ => trivial⟩,
     fun e he => ⟨(hSfV.loopBounds_safe.2 e he).1, (hSfV.loopBounds_safe.2 e he).2.1, fun _ _ => trivial⟩⟩
  refine ⟨(evalIntervalExpr_of_valRelOpt hLBSafeT (fun v hv => pm.hOuterMap.val_rel v (by simp [stmtMentionsVar, pm.hBndEq, hv])) hLB').2,
    (evalIntExpr_of_valRelOpt hScV.step_safe.1 (fun v hv => pm.hOuterMap.val_rel v (by simp [stmtMentionsVar, pm.hStpEq, hv])) hStp').2⟩

/-- Initialize `WorkerOuterTaskInv` on `csEnter` for a Mode-1 data-parallel loop. -/
theorem workerOuterTaskInv_of_enter_mode1 {ctx : SimCtx} {sym : Var} {mwE : Expr}
    {bounds : IntervalExpr} {stepE? : Option Expr} {bodyOpt : Stmt} {envPre : Env} {stPre : RuntimeState}
    (pm : PrefixLoopMatch ctx sym mwE bounds stepE? bodyOpt envPre stPre)
    {iv : Interval} {step : Int} {iters : List Int} {k : List KontFrame}
    (hBnd : evalPureInterval ctx.opEnv.exprFns envPre bounds = .ok (some iv.min, some iv.max))
    (hStp : evalPureInt ctx.opEnv.exprFns envPre pm.sa.step = .ok step) :
    let oc := mkOracleLoopCtx_mode1 pm
    let csEnter := spawnParallelLoop ⟨[.running (.loop sym mwE bounds stepE? bodyOpt) envPre k], stPre⟩
      stPre ⟨0⟩ envPre k sym bodyOpt iters
    WorkerOuterTaskInv oc (fun w => pm.loopEnvRaw.set sym (.int (iters.getD w 0))) (fun t => t.id - 1) none csEnter := by
  dsimp only
  obtain ⟨hLB_raw, hStep_raw⟩ := prefixLoopMatch_eval_lb_step_raw pm hBnd hStp
  have hNoCl : isClosureStmt bodyOpt = false := by
    have hNC : stmtHasNoClosures bodyOpt = true := pm.hBodyOpt ▸ implementCopies_hasNoClosures pm.hS1NoCl
    cases bodyOpt with
    | letStmt _ _ isCl _ _ => cases isCl <;> simp [stmtHasNoClosures, isClosureStmt] at hNC ⊢
    | _ => rfl
  have hInitW : initWorkerTask envPre bodyOpt (some sym) = (bodyOpt, envPre) := by
    unfold initWorkerTask; cases bodyOpt with
    | letStmt _ _ isCl _ _ => cases isCl <;> simp [isClosureStmt] at hNoCl ⊢
    | _ => rfl
  have hRawEq : pm.rawLoopBody =
      (ctx.ap.resolved.loopCrops pm.r).foldr (fun (buf, dim) acc =>
          .cropDim buf buf dim ⟨some (.var pm.sa.loopVar), some (.sub (.add (.var pm.sa.loopVar) pm.sa.step) (.const 1))⟩ acc)
        (emitLoopCrops ctx.al pm.r
          ((sortNodesByAliasDepth ctx.al.forest (scopeOwnedNodes ctx.ap pm.r)).foldr (emitBufferDecl ctx.al)
            (scopeBody0 (mkOracleLoopCtx_mode1 pm) pm.r pm.fuel pm.sa pm.sfi))) := by
    unfold scopeBody0; dsimp only [mkOracleLoopCtx_mode1]; rw [pm.hSci]; exact pm.hRawBodyEq
  intro j ts hj hAt
  simp only [spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask] at hAt
  rw [List.getElem?_set_ne (by omega), List.getElem?_append_right (by simp; omega), List.length_singleton,
    List.getElem?_map] at hAt
  obtain ⟨x, hxAt, hTsEq⟩ := Option.map_eq_some_iff.mp hAt
  rw [hInitW] at hTsEq; subst ts
  have hGetD : iters.getD (j - 1) 0 = x := by rw [List.getD_eq_getElem?_getD, hxAt]; rfl
  dsimp only
  rw [hGetD]
  have hEnv : ScopeEnvInv (mkOracleLoopCtx_mode1 pm) (pm.loopEnvRaw.set sym (.int x)) pm.r pm.fuel
      (envPre.set sym (.int x)) (pm.loopEnvRaw.set sym (.int x)) (fun _ => none)
      (ctx.ap.resolved.loopCrops pm.r) (loopCropNodes ctx.ap pm.r)
      (sortNodesByAliasDepth ctx.al.forest (scopeOwnedNodes ctx.ap pm.r)) (stmtMentionsVar · pm.s1Body) :=
    { hr1 := pm.hr1, hrLt := pm.hrLt, hFuel := pm.hFuel
      hSc := ScopeScalarEnvOk.of_enter pm hLB_raw hStep_raw
      hBuf := ScopeBufEnvOk.of_enter pm hLB_raw
      hLoc := localLocPairOk_empty _ _ _ _
      hRootCrops := rootCropsEvalOk_of_enter (mkOracleLoopCtx_mode1 pm) (pm.loopEnvRaw.set sym (.int x))
      hOwnedRaw := ownedRawEvalOk_of_enter (mkOracleLoopCtx_mode1 pm) (pm.loopEnvRaw.set sym (.int x)) }
  have hSpecW : ExecStmtSpec (mkOracleLoopCtx_mode1 pm) (pm.loopEnvRaw.set sym (.int x)) none bodyOpt (envPre.set sym (.int x)) :=
    Eq.mpr (congrArg (fun s => ExecStmtSpec (mkOracleLoopCtx_mode1 pm) (pm.loopEnvRaw.set sym (.int x)) none s (envPre.set sym (.int x))) pm.hBodyOpt)
      (.loopCrops false pm.hFind pm.hSfi (List.suffix_refl _) (fun h => by cases h)
        (fun _ => ⟨fun h => by simp [mkOracleLoopCtx_mode1] at h, ⟨fun h => by simp [mkOracleLoopCtx_mode1] at h, fun _ h => by cases h⟩⟩)
        hRawEq (inPlaceBodySteps_sameOuter pm.hInPlace) pm.hNxtLt hEnv)
  exact .inr ⟨⟨none, ⟨(fun _ h => by cases h), hSpecW⟩⟩,
    (fun _ h => by cases h), (fun _ _ _ _ _ _ _ h => by cases h)⟩

/-- Initialize `WorkerOuterTaskInv` on `csEnter` for a Mode-2 pipelined loop. -/
theorem workerOuterTaskInv_of_enter_mode2 {ctx : SimCtx} {sym : Var} {mwE : Expr}
    {bounds : IntervalExpr} {stepE? : Option Expr} {bodyOpt : Stmt} {envPre : Env} {stPre : RuntimeState}
    (pm : PrefixLoopMatch ctx sym mwE bounds stepE? bodyOpt envPre stPre)
    (pi : PipelinedLoopInfo ctx pm.r pm.sa pm.sfi pm.sci pm.live pm.rawLoopBody pm.s1Body envPre pm.loopEnvRaw stPre pm.stRaw)
    {iv : Interval} {step : Int} {iters : List Int} {k : List KontFrame}
    (mb : Mode2PipeBundle pm pi iters)
    (hBnd : evalPureInterval ctx.opEnv.exprFns envPre bounds = .ok (some iv.min, some iv.max))
    (hStp : evalPureInt ctx.opEnv.exprFns envPre pm.sa.step = .ok step) :
    let oc := mkOracleLoopCtx_mode2 pm pi mb
    let csEnter := spawnParallelLoop ⟨[.running (.loop sym mwE bounds stepE? bodyOpt) envPre k], stPre⟩
      stPre ⟨0⟩ envPre k sym bodyOpt iters
    WorkerOuterTaskInv oc (fun w => pm.loopEnvRaw.set sym (.int (iters.getD w 0)))
      (fun t => t.id - 1) (some (fun _ => 0)) csEnter := by
  dsimp only
  let oc := mkOracleLoopCtx_mode2 pm pi mb
  obtain ⟨hLB_raw, hStep_raw⟩ := prefixLoopMatch_eval_lb_step_raw pm hBnd hStp
  have hNoCl : isClosureStmt bodyOpt = false := by
    have hNC : stmtHasNoClosures bodyOpt = true := pm.hBodyOpt ▸ implementCopies_hasNoClosures pm.hS1NoCl
    cases bodyOpt with
    | letStmt _ _ isCl _ _ => cases isCl <;> simp [stmtHasNoClosures, isClosureStmt] at hNC ⊢
    | _ => rfl
  have hInitW : initWorkerTask envPre bodyOpt (some sym) = (bodyOpt, envPre) := by
    unfold initWorkerTask; cases bodyOpt with
    | letStmt _ _ isCl _ _ => cases isCl <;> simp [isClosureStmt] at hNoCl ⊢
    | _ => rfl
  have hRawEq : pm.rawLoopBody =
      (ctx.ap.resolved.loopCrops pm.r).foldr (fun (buf, dim) acc =>
          .cropDim buf buf dim ⟨some (.var pm.sa.loopVar), some (.sub (.add (.var pm.sa.loopVar) pm.sa.step) (.const 1))⟩ acc)
        (emitLoopCrops ctx.al pm.r
          ((sortNodesByAliasDepth ctx.al.forest (scopeOwnedNodes ctx.ap pm.r)).foldr (emitBufferDecl ctx.al)
            (scopeBody0 oc pm.r pm.fuel pm.sa pm.sfi))) := by
    unfold scopeBody0; dsimp only [oc, mkOracleLoopCtx_mode2]; rw [pm.hSci]; exact pm.hRawBodyEq
  have hImpBody0 : (implementCopiesAux (scopeBody0 oc pm.r pm.fuel pm.sa pm.sfi) pm.nxtBody).1 = .block (mb.ps.stagesFrom 0) := by
    obtain ⟨rawInner, hBlk⟩ := scopeBody0_is_block_of_pipe (oc := oc) pm.hSci pi.hS2 pi.hSLe pi.hSem
    change scopeBody0 oc pm.r pm.fuel pm.sa pm.sfi = .block rawInner at hBlk
    have hRawW : IsWrapperStep (.block rawInner) pm.rawLoopBody := by
      rw [hRawEq, ← hBlk]; exact isWrapperStep_loopBody
    have hOptW : OuterWrapperStmt mb.ps.semSym mb.ps.kE (.block (mb.ps.stagesFrom 0)) (implementCopiesAux pm.rawLoopBody pm.nxtBody).1 := by
      rw [← pi.hS1EqRaw, ← pm.hBodyOpt]; exact mb.hWrap
    rw [hBlk]; exact isWrapperStep_outerWrapper_implementCopies hRawW hOptW
  intro j ts hj hAt
  simp only [spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask] at hAt
  rw [List.getElem?_set_ne (by omega), List.getElem?_append_right (by simp; omega), List.length_singleton,
    List.getElem?_map] at hAt
  obtain ⟨x, hxAt, hTsEq⟩ := Option.map_eq_some_iff.mp hAt
  rw [hInitW] at hTsEq; subst ts
  have hwLt : j - 1 < iters.length := (List.getElem?_eq_some_iff.mp hxAt).1
  have hXEq : iters[j - 1]'hwLt = x := Option.some.inj ((List.getElem?_eq_getElem hwLt).symm.trans hxAt)
  have hGetD : iters.getD (j - 1) 0 = x := by rw [List.getD_eq_getElem?_getD, hxAt]; rfl
  have hLkSem : (envPre.set sym (.int x)).lookupBuf mb.ps.semSym =
      some (mkSemBuf mb.ps.semId mb.ps.S mb.ps.colMaxVal) := by
    rw [← hXEq]; exact (mb.hStageEnv (j - 1) hwLt).1
  dsimp only
  rw [hGetD]
  have hEnv : ScopeEnvInv oc (pm.loopEnvRaw.set sym (.int x)) pm.r pm.fuel
      (envPre.set sym (.int x)) (pm.loopEnvRaw.set sym (.int x)) (fun _ => none)
      (ctx.ap.resolved.loopCrops pm.r) (loopCropNodes ctx.ap pm.r)
      (sortNodesByAliasDepth ctx.al.forest (scopeOwnedNodes ctx.ap pm.r)) (stmtMentionsVar · pm.s1Body) :=
    { hr1 := pm.hr1, hrLt := pm.hrLt, hFuel := pm.hFuel
      hSc := ScopeScalarEnvOk.of_enter pm hLB_raw hStep_raw
      hBuf := ScopeBufEnvOk.of_enter pm hLB_raw
      hLoc := localLocPairOk_empty _ _ _ _
      hRootCrops := rootCropsEvalOk_of_enter oc (pm.loopEnvRaw.set sym (.int x))
      hOwnedRaw := ownedRawEvalOk_of_enter oc (pm.loopEnvRaw.set sym (.int x)) }
  have hSpecW : ExecStmtSpec oc (pm.loopEnvRaw.set sym (.int x)) none bodyOpt (envPre.set sym (.int x)) :=
    Eq.mpr (congrArg (fun s => ExecStmtSpec oc (pm.loopEnvRaw.set sym (.int x)) none s (envPre.set sym (.int x))) pm.hBodyOpt)
      (.loopCrops true pm.hFind pm.hSfi (List.suffix_refl _)
        (fun _ => ⟨rfl, rfl, rfl, mb.ps, rfl, hLkSem, hImpBody0, pi.hS1EqRaw⟩)
        (fun h => by cases h) hRawEq (inPlaceBodySteps_sameOuter pm.hInPlace) pm.hNxtLt hEnv)
  exact .inr ⟨⟨none, ⟨(fun _ h => by cases h), hSpecW⟩⟩,
    (fun _ h => by cases h), (fun _ _ _ _ _ _ _ h => by cases h)⟩

end Slinky.Builder
