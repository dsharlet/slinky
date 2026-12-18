/-
Closed-form pipelined semaphore and stage-causality invariant (`WorkerStageInv`) for
`2 ≤ sci.syncStages` synchronized parallel loops.

Proves:
- `noFailStep_preserves_workerStageInv` / `traceOwned_preserves_workerStageInv`
- `workerStageInv_of_enter` (from `SeqSemInv ... 0`)
- `workerStageInv_sem_disj`: automatic semaphore disjointness for every adjacent inversion `w₁ > w₂`
- `workerStageInv_rw_stage_order`: stage ordering (`s₁ < s₂`) and backpressure window (`w₁ - w₂ < S`)
  for any two adjacent heap R/W steps `(w₁ > w₂)`
-/

module

public import Slinky.Builder.Concurrency.Footprint

@[expose] public section

namespace Slinky.Builder

/-! ### Section 1: `OuterWrapperStmt`, `PipeSemSpec`, `semFormula`, & `WorkerStageInv` -/

/-- Scope-wrapper statements (`loopCrops` / `emitLoopCrops` / `emitBufferDecl`) around `inner`
    that never bind `semSym` or any variable mentioned in `kE`. -/
inductive OuterWrapperStmt (semSym : Var) (kE : Expr) (inner : Stmt) : Stmt → Prop where
  | base : OuterWrapperStmt semSym kE inner inner
  | cropDim {sym src d bnds body} :
      sym ≠ semSym → exprMentionsVar sym kE = false →
      OuterWrapperStmt semSym kE inner body →
      OuterWrapperStmt semSym kE inner (.cropDim sym src d bnds body)
  | cloneBuffer {sym src body} :
      sym ≠ semSym → exprMentionsVar sym kE = false →
      OuterWrapperStmt semSym kE inner body →
      OuterWrapperStmt semSym kE inner (.cloneBuffer sym src body)
  | cropBuffer {sym src bnds body} :
      sym ≠ semSym → exprMentionsVar sym kE = false →
      OuterWrapperStmt semSym kE inner body →
      OuterWrapperStmt semSym kE inner (.cropBuffer sym src bnds body)
  | sliceBuffer {sym src atC body} :
      sym ≠ semSym → exprMentionsVar sym kE = false →
      OuterWrapperStmt semSym kE inner body →
      OuterWrapperStmt semSym kE inner (.sliceBuffer sym src atC body)
  | sliceDim {sym src d atC body} :
      sym ≠ semSym → exprMentionsVar sym kE = false →
      OuterWrapperStmt semSym kE inner body →
      OuterWrapperStmt semSym kE inner (.sliceDim sym src d atC body)
  | transpose {sym src perm body} :
      sym ≠ semSym → exprMentionsVar sym kE = false →
      OuterWrapperStmt semSym kE inner body →
      OuterWrapperStmt semSym kE inner (.transpose sym src perm body)
  | allocate {sym stg es dims body} :
      sym ≠ semSym → exprMentionsVar sym kE = false →
      OuterWrapperStmt semSym kE inner body →
      OuterWrapperStmt semSym kE inner (.allocate sym stg es dims body)
  | makeBuffer {sym base? es? dims body} :
      sym ≠ semSym → exprMentionsVar sym kE = false →
      OuterWrapperStmt semSym kE inner body →
      OuterWrapperStmt semSym kE inner (.makeBuffer sym base? es? dims body)

/-- Specification of a pipelined loop's 2D semaphore table and stage partition. -/
structure PipeSemSpec where
  semSym : Var
  semId : AllocId
  kE : Expr
  S : Nat
  m : Nat
  colMaxVal : Int
  hPureKE : isPureExpr kE = true
  hS2 : 2 ≤ S
  hM2 : 2 ≤ m
  hColMax : (m : Int) - 1 ≤ colMaxVal
  stageStmts : Nat → List Stmt
  hStageOnlySem : ∀ s < S, ∀ u ∈ stageStmts s, OnlySemVars (fun _ => False) u

def PipeSemSpec.waitStmt (ps : PipeSemSpec) (s : Nat) : Stmt :=
  let args : List (Option Expr) :=
    if s == 0 then
      [some (semPtrExpr ps.semSym (.const 0) (.sub ps.kE (.const 1))), some (.const 1),
       some (semPtrExpr ps.semSym (.const (ps.S : Int)) (.sub ps.kE (.const (ps.S : Int)))), some (.const 1)]
    else
      [some (semPtrExpr ps.semSym (.const (s : Int)) (.sub ps.kE (.const 1))), some (.const 1)]
  .check (.intrinsic .semaphoreWait args)

def PipeSemSpec.sigStmt (ps : PipeSemSpec) (s : Nat) : Stmt :=
  let args : List (Option Expr) :=
    if s + 1 == ps.S then
      [some (semPtrExpr ps.semSym (.const (s : Int)) ps.kE), some (.const 1),
       some (semPtrExpr ps.semSym (.const (ps.S : Int)) ps.kE), some (.const 1)]
    else
      [some (semPtrExpr ps.semSym (.const (s : Int)) ps.kE), some (.const 1)]
  .check (.intrinsic .semaphoreSignal args)

def PipeSemSpec.stageSeg (ps : PipeSemSpec) (s : Nat) : List Stmt :=
  ps.waitStmt s :: ps.stageStmts s ++ [ps.sigStmt s]

def PipeSemSpec.stagesFrom (ps : PipeSemSpec) (s : Nat) : List Stmt :=
  ((List.range (ps.S - s)).map fun d => ps.stageSeg (s + d)).flatten

theorem PipeSemSpec.stagesFrom_eq_cons (ps : PipeSemSpec) {s : Nat} (hs : s < ps.S) :
    ps.stagesFrom s = ps.waitStmt s :: (ps.stageStmts s ++ ps.sigStmt s :: ps.stagesFrom (s + 1)) := by
  have hSub : ps.S - s = (ps.S - (s + 1)) + 1 := by omega
  unfold PipeSemSpec.stagesFrom
  rw [hSub, List.range_succ_eq_map, List.map_cons, List.flatten_cons, List.map_map]
  have hTail : (List.range (ps.S - (s + 1))).map ((fun d => ps.stageSeg (s + d)) ∘ Nat.succ) =
      (List.range (ps.S - (s + 1))).map (fun d => ps.stageSeg (s + 1 + d)) :=
    List.map_congr_left fun d _ => by dsimp only [Function.comp_def]; congr 1; omega
  rw [hTail]; simp [PipeSemSpec.stageSeg, List.cons_append, List.append_assoc]

theorem PipeSemSpec.stagesFrom_end (ps : PipeSemSpec) : ps.stagesFrom ps.S = [] := by
  simp [PipeSemSpec.stagesFrom]

theorem PipeSemSpec.waitStmt_inj {ps : PipeSemSpec} {s₁ s₂ : Nat}
    (h : ps.waitStmt s₁ = ps.waitStmt s₂) : s₁ = s₂ := by
  unfold PipeSemSpec.waitStmt at h
  by_cases h1 : s₁ = 0 <;> by_cases h2 : s₂ = 0
  · omega
  · simp [h1, beq_false_of_ne h2] at h
  · simp [h2, beq_false_of_ne h1] at h
  · simp [beq_false_of_ne h1, beq_false_of_ne h2, semPtrExpr, Expr.bufferAt] at h; omega

theorem PipeSemSpec.sigStmt_inj {ps : PipeSemSpec} {s₁ s₂ : Nat}
    (h : ps.sigStmt s₁ = ps.sigStmt s₂) : s₁ = s₂ := by
  unfold PipeSemSpec.sigStmt at h
  by_cases h1 : s₁ + 1 = ps.S <;> by_cases h2 : s₂ + 1 = ps.S
  · omega
  · simp [beq_iff_eq.mpr h1, beq_false_of_ne h2] at h
  · simp [beq_iff_eq.mpr h2, beq_false_of_ne h1] at h
  · simp [beq_false_of_ne h1, beq_false_of_ne h2, semPtrExpr, Expr.bufferAt] at h; omega

theorem PipeSemSpec.waitStmt_ne_sigStmt {ps : PipeSemSpec} {s₁ s₂ : Nat} :
    ps.waitStmt s₁ ≠ ps.sigStmt s₂ := by
  intro h; unfold PipeSemSpec.waitStmt PipeSemSpec.sigStmt at h; cases h

theorem not_onlySemVars_waitStmt {ps : PipeSemSpec} {N₀ w s : Nat} {ao : AllocId → Nat} {env : Env}
    (hSemId : ps.semId.id + 1 = N₀)
    (hLk : env.lookupBuf ps.semSym = some (mkSemBuf ps.semId ps.S ps.colMaxVal))
    (hOS : OnlySemVars (IsFreshAllocVar N₀ w ao env) (ps.waitStmt s)) : False := by
  have hF : IsFreshAllocVar N₀ w ao env ps.semSym := by
    unfold PipeSemSpec.waitStmt OnlySemVars checkOnlySemVars at hOS
    rcases hOS with hP | hS
    · simp [isPureExpr, isPureIntrinsic] at hP
    · dsimp only at hS; split at hS <;> simp only [semArgsOnlyVars, semPtrOnlyVar, semPtrExpr, Expr.bufferAt] at hS <;> exact hS.1
  obtain ⟨b, id, hLk', hBk, hGe, _⟩ := hF
  rw [hLk, Option.some.injEq] at hLk'; subst b; simp [mkSemBuf] at hBk; subst id; omega

theorem not_onlySemVars_sigStmt {ps : PipeSemSpec} {N₀ w s : Nat} {ao : AllocId → Nat} {env : Env}
    (hSemId : ps.semId.id + 1 = N₀)
    (hLk : env.lookupBuf ps.semSym = some (mkSemBuf ps.semId ps.S ps.colMaxVal))
    (hOS : OnlySemVars (IsFreshAllocVar N₀ w ao env) (ps.sigStmt s)) : False := by
  have hF : IsFreshAllocVar N₀ w ao env ps.semSym := by
    unfold PipeSemSpec.sigStmt OnlySemVars checkOnlySemVars at hOS
    rcases hOS with hP | hS
    · simp [isPureExpr, isPureIntrinsic] at hP
    · dsimp only at hS; split at hS <;> simp only [semArgsOnlyVars, semPtrOnlyVar, semPtrExpr, Expr.bufferAt] at hS <;> exact hS.1
  obtain ⟨b, id, hLk', hBk, hGe, _⟩ := hF
  rw [hLk, Option.some.injEq] at hLk'; subst b; simp [mkSemBuf] at hBk; subst id; omega

/-- Valid `(row, col)` cells initialized and tracked in the 2D pipelined semaphore table. -/
def SemTableCell (ps : PipeSemSpec) (row col : Int) : Prop :=
  (0 ≤ row ∧ row < (ps.S : Int) ∧ -1 ≤ col ∧ col < (ps.m : Int)) ∨
  (row = (ps.S : Int) ∧ -(ps.S : Int) ≤ col ∧ col < (ps.m : Int))

/-- Closed-form semaphore count for table entry `(row, col)` given each worker's phase in `0..2*S`. -/
def semFormula (ps : PipeSemSpec) (phase : Nat → Nat) (row col : Int) : Int :=
  if 0 ≤ row ∧ row < (ps.S : Int) then
    let s := row.toNat
    if 0 ≤ col ∧ col < (ps.m : Int) then
      let c := col.toNat
      (if 2 * s + 2 ≤ phase c then 1 else 0) -
        (if c + 1 < ps.m ∧ 2 * s + 1 ≤ phase (c + 1) then 1 else 0)
    else if col = -1 then
      1 - (if 2 * s + 1 ≤ phase 0 then 1 else 0)
    else 0
  else if row = (ps.S : Int) then
    if 0 ≤ col ∧ col < (ps.m : Int) then
      let c := col.toNat
      (if 2 * ps.S ≤ phase c then 1 else 0) -
        (if c + ps.S < ps.m ∧ 1 ≤ phase (c + ps.S) then 1 else 0)
    else if -(ps.S : Int) ≤ col ∧ col < 0 then
      1 - (if (col + (ps.S : Int)).toNat < ps.m ∧ 1 ≤ phase (col + (ps.S : Int)).toNat then 1 else 0)
    else 0
  else 0

def OnlyCleanupKont (k : List KontFrame) : Prop :=
  ∀ f ∈ k, (∃ e, f = .restoreEnv e) ∨ (∃ id e, f = .freeOnExit id e)

theorem onlyCleanupKont_no_join {k : List KontFrame} (h : OnlyCleanupKont k) :
    ∀ ch e, .joinLoop ch e ∉ k := fun ch e hm => by
  rcases h _ hm with ⟨_, hc⟩ | ⟨_, _, hc⟩ <;> cases hc

def StageEnvOk (ps : PipeSemSpec) (fnEnv : PureExprEnv) (w : Nat) (e : Env) : Prop :=
  e.lookupBuf ps.semSym = some (mkSemBuf ps.semId ps.S ps.colMaxVal) ∧
  evalPureInt fnEnv e ps.kE = .ok (w : Int)

theorem stageEnvOk_set {ps : PipeSemSpec} {fnEnv : PureExprEnv} {w : Nat} {e : Env}
    {sym : Var} {rv : RuntimeVal} (h : StageEnvOk ps fnEnv w e)
    (hNe : sym ≠ ps.semSym) (hNotM : exprMentionsVar sym ps.kE = false) :
    StageEnvOk ps fnEnv w (e.set sym rv) := by
  refine ⟨by simp only [Env.lookupBuf, Env.set_ne e rv hNe.symm]; exact h.1, ?_⟩
  have hC := evalExpr_env_congr_mentions fnEnv (fun _ => false) ps.kE (e.set sym rv) e {} fun v hv => by
    have hVNe : v ≠ sym := fun hEq => by subst hEq; rw [hNotM] at hv; cases hv
    exact Env.set_ne e rv hVNe
  simpa [evalPureInt, evalPureExpr, hC] using h.2

/-- Exact control-state characterization of worker `w`'s root task `1 + w` at phase `ph ∈ 0..2*S`. -/
inductive WorkerRootPhase (ps : PipeSemSpec) (fnEnv : PureExprEnv) (N₀ w : Nat)
    (ao : AllocId → Nat) : Nat → TaskStatus → Prop where
  | wrapper {s : Stmt} {env : Env} {kWrap : List KontFrame} :
      OuterWrapperStmt ps.semSym ps.kE (.block (ps.stagesFrom 0)) s →
      StageEnvOk ps fnEnv w env → OnlyCleanupKont kWrap →
      WorkerRootPhase ps fnEnv N₀ w ao 0 (.running s env kWrap)
  | beforeWait {s : Nat} {envBody : Env} {kWrap : List KontFrame} :
      s < ps.S → StageEnvOk ps fnEnv w envBody → OnlyCleanupKont kWrap →
      WorkerRootPhase ps fnEnv N₀ w ao (2 * s)
        (.returnOk (.seq (ps.stagesFrom s) envBody :: kWrap))
  | atWait {s : Nat} {envBody : Env} {kWrap : List KontFrame} :
      s < ps.S → StageEnvOk ps fnEnv w envBody → OnlyCleanupKont kWrap →
      WorkerRootPhase ps fnEnv N₀ w ao (2 * s)
        (.running (ps.waitStmt s) envBody
          (.seq (ps.stageStmts s ++ ps.sigStmt s :: ps.stagesFrom (s + 1)) envBody :: kWrap))
  | inStageRun {s : Nat} {curStmt : Stmt} {curEnv envBody : Env}
      {kInner kWrap : List KontFrame} {restBody : List Stmt} :
      s < ps.S → StageEnvOk ps fnEnv w envBody → OnlyCleanupKont kWrap →
      (∀ u ∈ restBody, u ∈ ps.stageStmts s) →
      OnlySemVars (IsFreshAllocVar N₀ w ao curEnv) curStmt →
      (∃ u ∈ ps.stageStmts s, StmtSub curStmt u) →
      (∀ f ∈ kInner, KontFrameOnlySemVars N₀ w ao f ∧ KontFrameSubOf (ps.stageStmts s) f) →
      WorkerRootPhase ps fnEnv N₀ w ao (2 * s + 1)
        (.running curStmt curEnv
          (kInner ++ .seq (restBody ++ ps.sigStmt s :: ps.stagesFrom (s + 1)) envBody :: kWrap))
  | inStageRet {s : Nat} {envBody : Env} {kInner kWrap : List KontFrame} {restBody : List Stmt} :
      s < ps.S → StageEnvOk ps fnEnv w envBody → OnlyCleanupKont kWrap →
      (∀ u ∈ restBody, u ∈ ps.stageStmts s) →
      (∀ f ∈ kInner, KontFrameOnlySemVars N₀ w ao f ∧ KontFrameSubOf (ps.stageStmts s) f) →
      WorkerRootPhase ps fnEnv N₀ w ao (2 * s + 1)
        (.returnOk (kInner ++ .seq (restBody ++ ps.sigStmt s :: ps.stagesFrom (s + 1)) envBody :: kWrap))
  | atSig {s : Nat} {envBody : Env} {kWrap : List KontFrame} :
      s < ps.S → StageEnvOk ps fnEnv w envBody → OnlyCleanupKont kWrap →
      WorkerRootPhase ps fnEnv N₀ w ao (2 * s + 1)
        (.running (ps.sigStmt s) envBody (.seq (ps.stagesFrom (s + 1)) envBody :: kWrap))
  | afterStagesSeq {envBody : Env} {kWrap : List KontFrame} :
      OnlyCleanupKont kWrap →
      WorkerRootPhase ps fnEnv N₀ w ao (2 * ps.S) (.returnOk (.seq [] envBody :: kWrap))
  | afterStagesWrap {kWrap : List KontFrame} :
      OnlyCleanupKont kWrap →
      WorkerRootPhase ps fnEnv N₀ w ao (2 * ps.S) (.returnOk kWrap)
  | finished :
      WorkerRootPhase ps fnEnv N₀ w ao (2 * ps.S) (.done 0)

/-- Full pipelined semaphore & stage-causality invariant for a `2 ≤ S` synchronized parallel loop. -/
structure WorkerStageInv (ps : PipeSemSpec) (fnEnv : PureExprEnv) (N₀ : Nat)
    (owner : TaskId → Nat) (ao : AllocId → Nat) (phase : Nat → Nat) (cs : ConcState) : Prop where
  sem_id_eq : ps.semId.id + 1 = N₀
  n0_le : N₀ ≤ cs.shared.heap.allocs.length
  root_own : ∀ w, w < ps.m → owner ⟨1 + w⟩ = w
  owner_lt_m : ∀ j, 1 ≤ j → j < cs.tasks.length → owner ⟨j⟩ < ps.m
  phase_le : ∀ w, w < ps.m → phase w ≤ 2 * ps.S
  root_phase : ∀ w, w < ps.m → ∃ ts, cs.tasks[1 + w]? = some ts ∧
    WorkerRootPhase ps fnEnv N₀ w ao (phase w) ts
  desc_stage : ∀ j ts, 1 + ps.m ≤ j → cs.tasks[j]? = some ts → ts ≠ .done 0 →
    ∃ s < ps.S, phase (owner ⟨j⟩) = 2 * s + 1 ∧
      TaskOnlySemVars N₀ (owner ⟨j⟩) ao ts ∧ TaskSubOf (ps.stageStmts s) ts
  sems_formula : ∀ row col : Int, SemTableCell ps row col →
    cs.shared.sems ⟨.alloc ps.semId, [row, col]⟩ = semFormula ps phase row col
  stage_mono : ∀ w₁ w₂ s, w₂ < w₁ → w₁ < ps.m → s < ps.S →
    2 * s + 1 ≤ phase w₁ → 2 * s + 2 ≤ phase w₂
  bp_mono : ∀ w₁ w₂, w₂ + ps.S ≤ w₁ → w₁ < ps.m →
    1 ≤ phase w₁ → 2 * ps.S ≤ phase w₂

private theorem workerRootPhase_mono_agree {ps : PipeSemSpec} {fnEnv : PureExprEnv}
    {N₀ N T w ph : Nat} {ao₁ ao₂ : AllocId → Nat} {ts : TaskStatus}
    (hB : TaskBound N T ts) (hEq : ∀ id : AllocId, id.id < N → ao₂ id = ao₁ id)
    (hP : WorkerRootPhase ps fnEnv N₀ w ao₁ ph ts) :
    WorkerRootPhase ps fnEnv N₀ w ao₂ ph ts := by
  cases hP with
  | wrapper hW hE hK => exact .wrapper hW hE hK
  | beforeWait hs hE hK => exact .beforeWait hs hE hK
  | atWait hs hE hK => exact .atWait hs hE hK
  | inStageRun hs hE hK hR hOS hSub hKI =>
    exact .inStageRun hs hE hK hR
      (onlySemVars_mono.1 _ (isFreshAllocVar_mono_agree hB.1 hEq) hOS) hSub
      (fun f hf => ⟨kontFrameOnlySemVars_mono_agree (hB.2 f (List.mem_append_left _ hf)) hEq (hKI f hf).1, (hKI f hf).2⟩)
  | inStageRet hs hE hK hR hKI =>
    exact .inStageRet hs hE hK hR
      (fun f hf => ⟨kontFrameOnlySemVars_mono_agree (hB f (List.mem_append_left _ hf)) hEq (hKI f hf).1, (hKI f hf).2⟩)
  | atSig hs hE hK => exact .atSig hs hE hK
  | afterStagesSeq hK => exact .afterStagesSeq hK
  | afterStagesWrap hK => exact .afterStagesWrap hK
  | finished => exact .finished

/-! ### Section 2: Exact Evaluation & Pointer Lists of `waitStmt` and `sigStmt` -/

private theorem eval_waitStmt_ok {ps : PipeSemSpec} {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {env : Env} {st st' : RuntimeState} {w s : Nat} {v : RuntimeVal}
    (hs : s < ps.S) (hw : w < ps.m) (hEnv : StageEnvOk ps fnEnv w env)
    (hEv : evalExpr fnEnv td env st (match ps.waitStmt s with | .check c => c | _ => .const 0) = .ok (v, st')) :
    (s = 0 →
      st.sems ⟨.alloc ps.semId, [0, (w : Int) - 1]⟩ ≥ 1 ∧
      st.sems ⟨.alloc ps.semId, [(ps.S : Int), (w : Int) - (ps.S : Int)]⟩ ≥ 1 ∧
      st' = { st with sems := ((st.sems.add ⟨.alloc ps.semId, [0, (w : Int) - 1]⟩ (-1)).add ⟨.alloc ps.semId, [(ps.S : Int), (w : Int) - (ps.S : Int)]⟩ (-1)) }) ∧
    (s ≠ 0 →
      st.sems ⟨.alloc ps.semId, [(s : Int), (w : Int) - 1]⟩ ≥ 1 ∧
      st' = { st with sems := st.sems.add ⟨.alloc ps.semId, [(s : Int), (w : Int) - 1]⟩ (-1) }) := by
  have hS2 := ps.hS2; have hCol := ps.hColMax
  have hP1 : evalExpr fnEnv td env st (semPtrExpr ps.semSym (.const (s : Int)) (.sub ps.kE (.const 1))) =
      .ok (.ptr (some ⟨.alloc ps.semId, [(s : Int), (w : Int) - 1]⟩), st) := by
    have hSub : evalPureInt fnEnv env (.sub ps.kE (.const 1)) = .ok ((w : Int) - 1) :=
      evalPureInt_binOp (op := .sub) rfl hEnv.2 (evalPureInt_const_sync fnEnv env 1)
    exact eval_semPtrExpr_ok hEnv.1 rfl (by simp [Expr.sub, isPureExpr, ps.hPureKE])
      (evalPureInt_const_sync fnEnv env (s : Int)) hSub (by omega) (by omega) (by omega) (by omega)
  constructor
  · intro hs0; subst hs0; simp only [Nat.cast_zero] at hP1
    have hP2 : evalExpr fnEnv td env st (semPtrExpr ps.semSym (.const (ps.S : Int)) (.sub ps.kE (.const (ps.S : Int)))) =
        .ok (.ptr (some ⟨.alloc ps.semId, [(ps.S : Int), (w : Int) - (ps.S : Int)]⟩), st) := by
      have hSub : evalPureInt fnEnv env (.sub ps.kE (.const (ps.S : Int))) = .ok ((w : Int) - (ps.S : Int)) :=
        evalPureInt_binOp (op := .sub) rfl hEnv.2 (evalPureInt_const_sync fnEnv env (ps.S : Int))
      exact eval_semPtrExpr_ok hEnv.1 rfl (by simp [Expr.sub, isPureExpr, ps.hPureKE])
        (evalPureInt_const_sync fnEnv env (ps.S : Int)) hSub (by omega) (by omega) (by omega) (by omega)
    simp only [PipeSemSpec.waitStmt, beq_self_eq_true, ↓reduceIte, evalExpr, evalSemPairs, bind, Except.bind,
      hP1, hP2] at hEv
    split at hEv
    · rename_i hAll
      simp only [List.all_cons, List.all_nil, Bool.and_true, Bool.and_eq_true, decide_eq_true_eq] at hAll
      simp only [Except.ok.injEq, Prod.mk.injEq, List.foldl_cons, List.foldl_nil] at hEv
      exact ⟨hAll.1, hAll.2, hEv.2.symm⟩
    · cases hEv
  · intro hsNe
    have hBeq : (s == 0) = false := beq_false_of_ne hsNe
    simp only [PipeSemSpec.waitStmt, hBeq, Bool.false_eq_true, ↓reduceIte, evalExpr, evalSemPairs, bind, Except.bind, hP1] at hEv
    split at hEv
    · rename_i hAll
      simp only [List.all_cons, List.all_nil, Bool.and_true, decide_eq_true_eq] at hAll
      simp only [Except.ok.injEq, Prod.mk.injEq, List.foldl_cons, List.foldl_nil] at hEv
      exact ⟨hAll, hEv.2.symm⟩
    · cases hEv

private theorem eval_sigStmt_ok {ps : PipeSemSpec} {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {env : Env} {st st' : RuntimeState} {w s : Nat} {v : RuntimeVal}
    (hs : s < ps.S) (hw : w < ps.m) (hEnv : StageEnvOk ps fnEnv w env)
    (hEv : evalExpr fnEnv td env st (match ps.sigStmt s with | .check c => c | _ => .const 0) = .ok (v, st')) :
    (s + 1 = ps.S →
      st' = { st with sems := ((st.sems.add ⟨.alloc ps.semId, [(s : Int), (w : Int)]⟩ 1).add ⟨.alloc ps.semId, [(ps.S : Int), (w : Int)]⟩ 1) }) ∧
    (s + 1 ≠ ps.S →
      st' = { st with sems := st.sems.add ⟨.alloc ps.semId, [(s : Int), (w : Int)]⟩ 1 }) := by
  have hS2 := ps.hS2; have hCol := ps.hColMax
  have hP1 : evalExpr fnEnv td env st (semPtrExpr ps.semSym (.const (s : Int)) ps.kE) =
      .ok (.ptr (some ⟨.alloc ps.semId, [(s : Int), (w : Int)]⟩), st) :=
    eval_semPtrExpr_ok hEnv.1 rfl ps.hPureKE (evalPureInt_const_sync fnEnv env (s : Int)) hEnv.2
      (by omega) (by omega) (by omega) (by omega)
  constructor
  · intro hsLast
    have hP2 : evalExpr fnEnv td env st (semPtrExpr ps.semSym (.const (ps.S : Int)) ps.kE) =
        .ok (.ptr (some ⟨.alloc ps.semId, [(ps.S : Int), (w : Int)]⟩), st) :=
      eval_semPtrExpr_ok hEnv.1 rfl ps.hPureKE (evalPureInt_const_sync fnEnv env (ps.S : Int)) hEnv.2
        (by omega) (by omega) (by omega) (by omega)
    have hBeq : (s + 1 == ps.S) = true := beq_iff_eq.mpr hsLast
    simp only [PipeSemSpec.sigStmt, hBeq, ↓reduceIte, evalExpr, evalSemPairs, bind, Except.bind, hP1, hP2,
      Except.ok.injEq, Prod.mk.injEq, List.foldl_cons, List.foldl_nil] at hEv
    exact hEv.2.symm
  · intro hsNotLast
    have hBeq : (s + 1 == ps.S) = false := beq_false_of_ne hsNotLast
    simp only [PipeSemSpec.sigStmt, hBeq, Bool.false_eq_true, ↓reduceIte, evalExpr, evalSemPairs, bind, Except.bind, hP1,
      Except.ok.injEq, Prod.mk.injEq, List.foldl_cons, List.foldl_nil] at hEv
    exact hEv.2.symm

private theorem waitStmt_ptrs {ps : PipeSemSpec} {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {env : Env} {w s : Nat} {ptrs : List BufPtr}
    (hs : s < ps.S) (hw : w < ps.m) (hEnv : StageEnvOk ps fnEnv w env)
    (hRel : SyncCheckPtrsRel fnEnv td env (match ps.waitStmt s with | .check c => c | _ => .const 0) ptrs) :
    ptrs = if s = 0 then
        [⟨.alloc ps.semId, [0, (w : Int) - 1]⟩, ⟨.alloc ps.semId, [(ps.S : Int), (w : Int) - (ps.S : Int)]⟩]
      else [⟨.alloc ps.semId, [(s : Int), (w : Int) - 1]⟩] := by
  have hS2 := ps.hS2; have hCol := ps.hColMax
  have hP1 : evalExpr fnEnv td env {} (semPtrExpr ps.semSym (.const (s : Int)) (.sub ps.kE (.const 1))) =
      .ok (.ptr (some ⟨.alloc ps.semId, [(s : Int), (w : Int) - 1]⟩), {}) := by
    have hSub : evalPureInt fnEnv env (.sub ps.kE (.const 1)) = .ok ((w : Int) - 1) :=
      evalPureInt_binOp (op := .sub) rfl hEnv.2 (evalPureInt_const_sync fnEnv env 1)
    exact eval_semPtrExpr_ok hEnv.1 rfl (by simp [Expr.sub, isPureExpr, ps.hPureKE])
      (evalPureInt_const_sync fnEnv env (s : Int)) hSub (by omega) (by omega) (by omega) (by omega)
  rcases hRel with ⟨hP, _⟩ | ⟨_, _, _, hEq, _, _⟩ | ⟨fn, args, pairs, _, hEq, hPairs, rfl⟩
  · simp [PipeSemSpec.waitStmt, isPureExpr, isPureIntrinsic] at hP
  · simp [PipeSemSpec.waitStmt] at hEq
  · have hP0 := hPairs {}
    by_cases hs0 : s = 0
    · subst hs0; simp only [Nat.cast_zero] at hP1
      have hP2 : evalExpr fnEnv td env {} (semPtrExpr ps.semSym (.const (ps.S : Int)) (.sub ps.kE (.const (ps.S : Int)))) =
          .ok (.ptr (some ⟨.alloc ps.semId, [(ps.S : Int), (w : Int) - (ps.S : Int)]⟩), {}) := by
        have hSub : evalPureInt fnEnv env (.sub ps.kE (.const (ps.S : Int))) = .ok ((w : Int) - (ps.S : Int)) :=
          evalPureInt_binOp (op := .sub) rfl hEnv.2 (evalPureInt_const_sync fnEnv env (ps.S : Int))
        exact eval_semPtrExpr_ok hEnv.1 rfl (by simp [Expr.sub, isPureExpr, ps.hPureKE])
          (evalPureInt_const_sync fnEnv env (ps.S : Int)) hSub (by omega) (by omega) (by omega) (by omega)
      simp only [PipeSemSpec.waitStmt, beq_self_eq_true, ↓reduceIte, Expr.intrinsic.injEq] at hEq
      rcases hEq with ⟨rfl, rfl⟩
      simp only [evalSemPairs, bind, Except.bind, hP1, hP2, evalExpr,
        Except.ok.injEq, Prod.mk.injEq] at hP0
      rw [← hP0.1]; simp
    · have hBeq : (s == 0) = false := beq_false_of_ne hs0
      simp only [PipeSemSpec.waitStmt, hBeq, Bool.false_eq_true, ↓reduceIte, Expr.intrinsic.injEq] at hEq
      rcases hEq with ⟨rfl, rfl⟩
      simp only [evalSemPairs, bind, Except.bind, hP1, evalExpr, Except.ok.injEq, Prod.mk.injEq] at hP0
      rw [← hP0.1]; simp [hs0]

private theorem sigStmt_ptrs {ps : PipeSemSpec} {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {env : Env} {w s : Nat} {ptrs : List BufPtr}
    (hs : s < ps.S) (hw : w < ps.m) (hEnv : StageEnvOk ps fnEnv w env)
    (hRel : SyncCheckPtrsRel fnEnv td env (match ps.sigStmt s with | .check c => c | _ => .const 0) ptrs) :
    ptrs = if s + 1 = ps.S then
        [⟨.alloc ps.semId, [(s : Int), (w : Int)]⟩, ⟨.alloc ps.semId, [(ps.S : Int), (w : Int)]⟩]
      else [⟨.alloc ps.semId, [(s : Int), (w : Int)]⟩] := by
  have hS2 := ps.hS2; have hCol := ps.hColMax
  have hP1 : evalExpr fnEnv td env {} (semPtrExpr ps.semSym (.const (s : Int)) ps.kE) =
      .ok (.ptr (some ⟨.alloc ps.semId, [(s : Int), (w : Int)]⟩), {}) :=
    eval_semPtrExpr_ok hEnv.1 rfl ps.hPureKE (evalPureInt_const_sync fnEnv env (s : Int)) hEnv.2
      (by omega) (by omega) (by omega) (by omega)
  rcases hRel with ⟨hP, _⟩ | ⟨_, _, _, hEq, _, _⟩ | ⟨fn, args, pairs, _, hEq, hPairs, rfl⟩
  · simp [PipeSemSpec.sigStmt, isPureExpr, isPureIntrinsic] at hP
  · simp [PipeSemSpec.sigStmt] at hEq
  · have hP0 := hPairs {}
    by_cases hsLast : s + 1 = ps.S
    · have hP2 : evalExpr fnEnv td env {} (semPtrExpr ps.semSym (.const (ps.S : Int)) ps.kE) =
          .ok (.ptr (some ⟨.alloc ps.semId, [(ps.S : Int), (w : Int)]⟩), {}) :=
        eval_semPtrExpr_ok hEnv.1 rfl ps.hPureKE (evalPureInt_const_sync fnEnv env (ps.S : Int)) hEnv.2
          (by omega) (by omega) (by omega) (by omega)
      have hBeq : (s + 1 == ps.S) = true := beq_iff_eq.mpr hsLast
      simp only [PipeSemSpec.sigStmt, hBeq, ↓reduceIte, Expr.intrinsic.injEq] at hEq
      rcases hEq with ⟨rfl, rfl⟩
      simp only [evalSemPairs, bind, Except.bind, hP1, hP2, evalExpr, Except.ok.injEq, Prod.mk.injEq] at hP0
      rw [← hP0.1]; simp [hsLast]
    · have hBeq : (s + 1 == ps.S) = false := beq_false_of_ne hsLast
      simp only [PipeSemSpec.sigStmt, hBeq, Bool.false_eq_true, ↓reduceIte, Expr.intrinsic.injEq] at hEq
      rcases hEq with ⟨rfl, rfl⟩
      simp only [evalSemPairs, bind, Except.bind, hP1, evalExpr, Except.ok.injEq, Prod.mk.injEq] at hP0
      rw [← hP0.1]; simp [hsLast]

/-! ### Section 3: Closed-Form Semaphore Formula Updates (`wait` and `signal`) -/

private theorem semFormula_after_wait_rowLt {ps : PipeSemSpec} {phase : Nat → Nat} {sems : Semaphores}
    {w s : Nat} {row col : Int} (hw : w < ps.m) (hs : s < ps.S) (hPhW : phase w = 2 * s)
    (hr0 : 0 ≤ row) (hR : row < (ps.S : Int)) (hcM1 : -1 ≤ col) (hcm : col < (ps.m : Int))
    (hBase : sems ⟨.alloc ps.semId, [row, col]⟩ = semFormula ps phase row col) :
    let phase' : Nat → Nat := fun u => if u = w then 2 * s + 1 else phase u
    let sems' : Semaphores :=
      if s = 0 then (sems.add ⟨.alloc ps.semId, [0, (w : Int) - 1]⟩ (-1)).add
                      ⟨.alloc ps.semId, [(ps.S : Int), (w : Int) - (ps.S : Int)]⟩ (-1)
      else sems.add ⟨.alloc ps.semId, [(s : Int), (w : Int) - 1]⟩ (-1)
    sems' ⟨.alloc ps.semId, [row, col]⟩ = semFormula ps phase' row col := by
  dsimp only
  have hNeP2 : (⟨.alloc ps.semId, [row, col]⟩ == (⟨.alloc ps.semId, [(ps.S : Int), (w : Int) - (ps.S : Int)]⟩ : BufPtr)) = false := by
    simp only [beq_eq_false_iff_ne, ne_eq, BufPtr.mk.injEq, List.cons.injEq]; omega
  have hEvalS : (if s = 0 then (sems.add ⟨.alloc ps.semId, [0, (w : Int) - 1]⟩ (-1)).add
        ⟨.alloc ps.semId, [(ps.S : Int), (w : Int) - (ps.S : Int)]⟩ (-1)
      else sems.add ⟨.alloc ps.semId, [(s : Int), (w : Int) - 1]⟩ (-1)) ⟨.alloc ps.semId, [row, col]⟩ =
      (sems.add ⟨.alloc ps.semId, [(s : Int), (w : Int) - 1]⟩ (-1)) ⟨.alloc ps.semId, [row, col]⟩ := by
    split
    · rename_i hs0; subst hs0; simp [Semaphores.add, hNeP2]
    · rfl
  rw [hEvalS]; simp only [Semaphores.add, hBase, semFormula, show 0 ≤ row ∧ row < (ps.S : Int) from ⟨hr0, hR⟩, and_self, ↓reduceIte]
  by_cases hc : 0 ≤ col
  · simp only [show 0 ≤ col ∧ col < (ps.m : Int) from ⟨hc, hcm⟩, and_self, ↓reduceIte]
    by_cases hEq : row = (s : Int) ∧ col = (w : Int) - 1
    · rcases hEq with ⟨rfl, rfl⟩
      have hWPos : 0 < w := by omega
      simp only [beq_self_eq_true, ↓reduceIte, Int.toNat_natCast, show ((w : Int) - 1).toNat = w - 1 by omega,
        show w - 1 ≠ w by omega, show w - 1 + 1 = w by omega, hw, hPhW,
        show ¬ (2 * s + 1 ≤ 2 * s) by omega, show 2 * s + 1 ≤ 2 * s + 1 by omega, and_false, and_true]
      omega
    · have hNe1 : (⟨.alloc ps.semId, [row, col]⟩ == (⟨.alloc ps.semId, [(s : Int), (w : Int) - 1]⟩ : BufPtr)) = false := by
        simp only [beq_eq_false_iff_ne, ne_eq, BufPtr.mk.injEq, List.cons.injEq, and_true, true_and]; exact hEq
      simp only [hNe1, Bool.false_eq_true, ↓reduceIte]
      have h1 : (2 * row.toNat + 2 ≤ if col.toNat = w then 2 * s + 1 else phase col.toNat) ↔ 2 * row.toNat + 2 ≤ phase col.toNat := by
        split
        · rename_i hC; rw [hC, hPhW]; omega
        · rfl
      have h2 : (col.toNat + 1 < ps.m ∧ 2 * row.toNat + 1 ≤ if col.toNat + 1 = w then 2 * s + 1 else phase (col.toNat + 1)) ↔
          (col.toNat + 1 < ps.m ∧ 2 * row.toNat + 1 ≤ phase (col.toNat + 1)) := by
        by_cases hCw : col.toNat + 1 = w
        · simp only [hCw, ↓reduceIte, hPhW]
          have hRowNe : row.toNat ≠ s := fun h0 => hEq (by omega)
          constructor <;> intro ⟨hA, hB⟩ <;> omega
        · simp only [hCw, ↓reduceIte]
      simp only [h1, h2]
  · have hColEq : col = -1 := by omega
    subst hColEq
    simp only [show ¬ (0 ≤ (-1 : Int) ∧ (-1 : Int) < (ps.m : Int)) by omega, ↓reduceIte]
    by_cases hEq : row = (s : Int) ∧ w = 0
    · rcases hEq with ⟨rfl, rfl⟩
      simp [hPhW]
    · have hNe1 : (⟨.alloc ps.semId, [row, -1]⟩ == (⟨.alloc ps.semId, [(s : Int), (w : Int) - 1]⟩ : BufPtr)) = false := by
        simp only [beq_eq_false_iff_ne, ne_eq, BufPtr.mk.injEq, List.cons.injEq, and_true, true_and]; omega
      simp only [hNe1, Bool.false_eq_true, ↓reduceIte]
      by_cases hw0 : 0 = w
      · subst hw0; simp only [↓reduceIte, hPhW]
        have hRowNe : row.toNat ≠ s := fun h0 => hEq (by omega)
        have hIff : (2 * row.toNat + 1 ≤ 2 * s + 1) ↔ (2 * row.toNat + 1 ≤ 2 * s) := by omega
        simp only [hIff]
      · simp only [hw0, ↓reduceIte]

private theorem semFormula_after_wait_rowS {ps : PipeSemSpec} {phase : Nat → Nat} {sems : Semaphores}
    {w s : Nat} {col : Int} (hw : w < ps.m) (hs : s < ps.S) (hPhW : phase w = 2 * s)
    (hc0 : -(ps.S : Int) ≤ col) (hcm : col < (ps.m : Int))
    (hBase : sems ⟨.alloc ps.semId, [(ps.S : Int), col]⟩ = semFormula ps phase (ps.S : Int) col) :
    let phase' : Nat → Nat := fun u => if u = w then 2 * s + 1 else phase u
    let sems' : Semaphores :=
      if s = 0 then (sems.add ⟨.alloc ps.semId, [0, (w : Int) - 1]⟩ (-1)).add
                      ⟨.alloc ps.semId, [(ps.S : Int), (w : Int) - (ps.S : Int)]⟩ (-1)
      else sems.add ⟨.alloc ps.semId, [(s : Int), (w : Int) - 1]⟩ (-1)
    sems' ⟨.alloc ps.semId, [(ps.S : Int), col]⟩ = semFormula ps phase' (ps.S : Int) col := by
  have hS2 := ps.hS2; dsimp only
  have hNeP1 : (⟨.alloc ps.semId, [(ps.S : Int), col]⟩ == (⟨.alloc ps.semId, [(s : Int), (w : Int) - 1]⟩ : BufPtr)) = false := by
    simp only [beq_eq_false_iff_ne, ne_eq, BufPtr.mk.injEq, List.cons.injEq]; omega
  by_cases hs0 : s = 0
  · subst hs0
    simp only [↓reduceIte, Semaphores.add, hBase, semFormula, show ¬ (0 ≤ (ps.S : Int) ∧ (ps.S : Int) < (ps.S : Int)) by omega]
    by_cases hEqP2 : col = (w : Int) - (ps.S : Int)
    · subst hEqP2
      have hNe0 : (⟨.alloc ps.semId, [(ps.S : Int), (w : Int) - (ps.S : Int)]⟩ == (⟨.alloc ps.semId, [0, (w : Int) - 1]⟩ : BufPtr)) = false := by
        simp only [beq_eq_false_iff_ne, ne_eq, BufPtr.mk.injEq, List.cons.injEq]; omega
      simp only [beq_self_eq_true, ↓reduceIte, hNe0, Bool.false_eq_true]
      by_cases hwGe : ps.S ≤ w
      · simp only [show 0 ≤ (w : Int) - (ps.S : Int) ∧ (w : Int) - (ps.S : Int) < (ps.m : Int) by omega,
          and_self, ↓reduceIte, show ((w : Int) - (ps.S : Int)).toNat = w - ps.S by omega,
          show w - ps.S ≠ w by omega, show w - ps.S + ps.S = w by omega, hw, hPhW,
          show ¬ (1 ≤ 2 * 0) by omega, show 1 ≤ 2 * 0 + 1 by omega, and_false]
        omega
      · simp only [show ¬ (0 ≤ (w : Int) - (ps.S : Int) ∧ (w : Int) - (ps.S : Int) < (ps.m : Int)) by omega,
          show -(ps.S : Int) ≤ (w : Int) - (ps.S : Int) ∧ (w : Int) - (ps.S : Int) < 0 by omega,
          and_self, ↓reduceIte, show ((w : Int) - (ps.S : Int) + (ps.S : Int)).toNat = w by omega, hw, hPhW,
          show ¬ (1 ≤ 2 * 0) by omega, show 1 ≤ 2 * 0 + 1 by omega, and_false]
        omega
    · have hNe2 : (⟨.alloc ps.semId, [(ps.S : Int), col]⟩ == (⟨.alloc ps.semId, [(ps.S : Int), (w : Int) - (ps.S : Int)]⟩ : BufPtr)) = false := by
        simp only [beq_eq_false_iff_ne, ne_eq, BufPtr.mk.injEq, List.cons.injEq, and_true, true_and]; exact hEqP2
      have hNe0 : (⟨.alloc ps.semId, [(ps.S : Int), col]⟩ == (⟨.alloc ps.semId, [0, (w : Int) - 1]⟩ : BufPtr)) = false := by
        simpa using hNeP1
      simp only [hNe2, hNe0, Bool.false_eq_true, ↓reduceIte]
      by_cases hc : 0 ≤ col
      · simp only [show 0 ≤ col ∧ col < (ps.m : Int) from ⟨hc, hcm⟩, and_self, ↓reduceIte]
        have h1 : (2 * ps.S ≤ if col.toNat = w then 1 else phase col.toNat) ↔ 2 * ps.S ≤ phase col.toNat := by
          split
          · rename_i hC; rw [hC, hPhW]; omega
          · rfl
        have hNeW : col.toNat + ps.S ≠ w := by omega
        simp only [hNeW, ↓reduceIte, Nat.mul_zero, Nat.zero_add, h1]
      · simp only [show ¬ (0 ≤ col ∧ col < (ps.m : Int)) by omega,
          show -(ps.S : Int) ≤ col ∧ col < 0 from ⟨hc0, by omega⟩, and_self, ↓reduceIte]
        have hNeW : (col + (ps.S : Int)).toNat ≠ w := by omega
        simp only [hNeW, ↓reduceIte]
  · simp only [hs0, ↓reduceIte, Semaphores.add, hNeP1, Bool.false_eq_true, hBase,
      semFormula, show ¬ (0 ≤ (ps.S : Int) ∧ (ps.S : Int) < (ps.S : Int)) by omega]
    by_cases hc : 0 ≤ col
    · simp only [show 0 ≤ col ∧ col < (ps.m : Int) from ⟨hc, hcm⟩, and_self, ↓reduceIte]
      have h1 : (2 * ps.S ≤ if col.toNat = w then 2 * s + 1 else phase col.toNat) ↔ 2 * ps.S ≤ phase col.toNat := by
        split
        · rename_i hC; rw [hC, hPhW]; omega
        · rfl
      have h2 : (col.toNat + ps.S < ps.m ∧ 1 ≤ if col.toNat + ps.S = w then 2 * s + 1 else phase (col.toNat + ps.S)) ↔
          (col.toNat + ps.S < ps.m ∧ 1 ≤ phase (col.toNat + ps.S)) := by
        split
        · rename_i hC; rw [hC, hPhW]; constructor <;> intro ⟨hA, hB⟩ <;> omega
        · rfl
      simp only [h1, h2]
    · simp only [show ¬ (0 ≤ col ∧ col < (ps.m : Int)) by omega,
        show -(ps.S : Int) ≤ col ∧ col < 0 from ⟨hc0, by omega⟩, and_self, ↓reduceIte]
      have h2 : ((col + (ps.S : Int)).toNat < ps.m ∧ 1 ≤ if (col + (ps.S : Int)).toNat = w then 2 * s + 1 else phase (col + (ps.S : Int)).toNat) ↔
          ((col + (ps.S : Int)).toNat < ps.m ∧ 1 ≤ phase (col + (ps.S : Int)).toNat) := by
        split
        · rename_i hC; rw [hC, hPhW]; constructor <;> intro ⟨hA, hB⟩ <;> omega
        · rfl
      simp only [h2]

private theorem semFormula_after_wait {ps : PipeSemSpec} {phase : Nat → Nat} {sems : Semaphores}
    {w s : Nat} (hw : w < ps.m) (hs : s < ps.S) (hPhW : phase w = 2 * s)
    (hForm : ∀ row col : Int, SemTableCell ps row col →
      sems ⟨.alloc ps.semId, [row, col]⟩ = semFormula ps phase row col)
    (hStageMono : ∀ w₁ w₂ r, w₂ < w₁ → w₁ < ps.m → r < ps.S → 2 * r + 1 ≤ phase w₁ → 2 * r + 2 ≤ phase w₂)
    (hBpMono : ∀ w₁ w₂, w₂ + ps.S ≤ w₁ → w₁ < ps.m → 1 ≤ phase w₁ → 2 * ps.S ≤ phase w₂)
    (hR1 : sems ⟨.alloc ps.semId, [(s : Int), (w : Int) - 1]⟩ ≥ 1)
    (hR2 : s = 0 → sems ⟨.alloc ps.semId, [(ps.S : Int), (w : Int) - (ps.S : Int)]⟩ ≥ 1) :
    let phase' : Nat → Nat := fun u => if u = w then 2 * s + 1 else phase u
    let sems' : Semaphores :=
      if s = 0 then (sems.add ⟨.alloc ps.semId, [0, (w : Int) - 1]⟩ (-1)).add
                      ⟨.alloc ps.semId, [(ps.S : Int), (w : Int) - (ps.S : Int)]⟩ (-1)
      else sems.add ⟨.alloc ps.semId, [(s : Int), (w : Int) - 1]⟩ (-1)
    (∀ row col : Int, SemTableCell ps row col →
      sems' ⟨.alloc ps.semId, [row, col]⟩ = semFormula ps phase' row col) ∧
    (∀ w₁ w₂ r, w₂ < w₁ → w₁ < ps.m → r < ps.S → 2 * r + 1 ≤ phase' w₁ → 2 * r + 2 ≤ phase' w₂) ∧
    (∀ w₁ w₂, w₂ + ps.S ≤ w₁ → w₁ < ps.m → 1 ≤ phase' w₁ → 2 * ps.S ≤ phase' w₂) := by
  have hS2 := ps.hS2
  have hPrev : 0 < w → 2 * s + 2 ≤ phase (w - 1) := fun hwPos => by
    have hF := hForm (s : Int) ((w : Int) - 1) (Or.inl ⟨by omega, by omega, by omega, by omega⟩)
    rw [hF] at hR1
    simp only [semFormula, show 0 ≤ (s : Int) ∧ (s : Int) < (ps.S : Int) by omega, and_self, ↓reduceIte,
      show 0 ≤ (w : Int) - 1 ∧ (w : Int) - 1 < (ps.m : Int) by omega, Int.toNat_natCast,
      show ((w : Int) - 1).toNat = w - 1 by omega, show w - 1 + 1 = w by omega, hw, hPhW,
      show ¬ (2 * s + 1 ≤ 2 * s) by omega, and_false, Int.sub_zero] at hR1
    split at hR1 <;> omega
  have hBpPrev : s = 0 → ps.S ≤ w → 2 * ps.S ≤ phase (w - ps.S) := fun hs0 hwGe => by
    have hR := hR2 hs0
    have hF := hForm (ps.S : Int) ((w : Int) - (ps.S : Int)) (Or.inr ⟨rfl, by omega, by omega⟩)
    rw [hF] at hR
    simp only [semFormula, show ¬ (0 ≤ (ps.S : Int) ∧ (ps.S : Int) < (ps.S : Int)) by omega, ↓reduceIte,
      show 0 ≤ (w : Int) - (ps.S : Int) ∧ (w : Int) - (ps.S : Int) < (ps.m : Int) by omega, and_self,
      show ((w : Int) - (ps.S : Int)).toNat = w - ps.S by omega, show w - ps.S + ps.S = w by omega,
      hw, hPhW, hs0, show ¬ (1 ≤ 2 * 0) by omega, and_false, Int.sub_zero] at hR
    split at hR <;> omega
  refine ⟨fun row col hCell => ?_, fun w₁ w₂ r hLt h1m hrS hGe => ?_, fun w₁ w₂ hLe h1m hGe => ?_⟩
  · rcases hCell with ⟨hr0, hR, hcM1, hcm⟩ | ⟨rfl, hc0, hcm⟩
    · exact semFormula_after_wait_rowLt hw hs hPhW hr0 hR hcM1 hcm (hForm row col (Or.inl ⟨hr0, hR, hcM1, hcm⟩))
    · exact semFormula_after_wait_rowS hw hs hPhW hc0 hcm (hForm _ col (Or.inr ⟨rfl, hc0, hcm⟩))
  · dsimp only at hGe ⊢
    by_cases h1 : w₁ = w
    · subst w₁; simp only [↓reduceIte, show w₂ ≠ w by omega] at hGe ⊢
      by_cases hrEq : r = s
      · subst hrEq; have hP := hPrev (by omega)
        by_cases hW2 : w₂ = w - 1
        · subst hW2; exact hP
        · exact hStageMono (w - 1) w₂ r (by omega) (by omega) hrS (by omega)
      · exact hStageMono w w₂ r hLt h1m hrS (by rw [hPhW]; omega)
    · simp only [h1, ↓reduceIte] at hGe
      have hOld := hStageMono w₁ w₂ r hLt h1m hrS hGe
      by_cases h2 : w₂ = w
      · subst w₂; simp only [↓reduceIte]; rw [hPhW] at hOld; omega
      · simp only [h2, ↓reduceIte]; exact hOld
  · dsimp only at hGe ⊢
    by_cases h1 : w₁ = w
    · subst w₁; simp only [↓reduceIte, show w₂ ≠ w by omega] at hGe ⊢
      by_cases hs0 : s = 0
      · have hP := hBpPrev hs0 (by omega)
        by_cases hW2 : w₂ = w - ps.S
        · subst hW2; exact hP
        · have hSM := hStageMono (w - ps.S) w₂ (ps.S - 1) (by omega) (by omega) (by omega) (by omega); omega
      · exact hBpMono w w₂ hLe h1m (by rw [hPhW]; omega)
    · simp only [h1, ↓reduceIte] at hGe
      have hOld := hBpMono w₁ w₂ hLe h1m hGe
      by_cases h2 : w₂ = w
      · subst w₂; simp only [↓reduceIte]; rw [hPhW] at hOld; omega
      · simp only [h2, ↓reduceIte]; exact hOld

private theorem semFormula_after_sig {ps : PipeSemSpec} {phase : Nat → Nat} {sems : Semaphores}
    {w s : Nat} (hw : w < ps.m) (hs : s < ps.S) (hPhW : phase w = 2 * s + 1)
    (hForm : ∀ row col : Int, SemTableCell ps row col →
      sems ⟨.alloc ps.semId, [row, col]⟩ = semFormula ps phase row col)
    (hStageMono : ∀ w₁ w₂ r, w₂ < w₁ → w₁ < ps.m → r < ps.S → 2 * r + 1 ≤ phase w₁ → 2 * r + 2 ≤ phase w₂)
    (hBpMono : ∀ w₁ w₂, w₂ + ps.S ≤ w₁ → w₁ < ps.m → 1 ≤ phase w₁ → 2 * ps.S ≤ phase w₂) :
    let phase' : Nat → Nat := fun u => if u = w then 2 * s + 2 else phase u
    let sems' : Semaphores :=
      if s + 1 = ps.S then (sems.add ⟨.alloc ps.semId, [(s : Int), (w : Int)]⟩ 1).add
                             ⟨.alloc ps.semId, [(ps.S : Int), (w : Int)]⟩ 1
      else sems.add ⟨.alloc ps.semId, [(s : Int), (w : Int)]⟩ 1
    (∀ row col : Int, SemTableCell ps row col →
      sems' ⟨.alloc ps.semId, [row, col]⟩ = semFormula ps phase' row col) ∧
    (∀ w₁ w₂ r, w₂ < w₁ → w₁ < ps.m → r < ps.S → 2 * r + 1 ≤ phase' w₁ → 2 * r + 2 ≤ phase' w₂) ∧
    (∀ w₁ w₂, w₂ + ps.S ≤ w₁ → w₁ < ps.m → 1 ≤ phase' w₁ → 2 * ps.S ≤ phase' w₂) := by
  have hS2 := ps.hS2
  refine ⟨fun row col hCell => ?_, fun w₁ w₂ r hLt h1m hrS hGe => ?_, fun w₁ w₂ hLe h1m hGe => ?_⟩
  · have hBase := hForm row col hCell
    rcases hCell with ⟨hr0, hR, hcM1, hcm⟩ | ⟨rfl, hc0, hcm⟩
    · have hNeP2 : (⟨.alloc ps.semId, [row, col]⟩ == (⟨.alloc ps.semId, [(ps.S : Int), (w : Int)]⟩ : BufPtr)) = false := by
        simp only [beq_eq_false_iff_ne, ne_eq, BufPtr.mk.injEq, List.cons.injEq]; omega
      have hEvalS : (if s + 1 = ps.S then (sems.add ⟨.alloc ps.semId, [(s : Int), (w : Int)]⟩ 1).add
            ⟨.alloc ps.semId, [(ps.S : Int), (w : Int)]⟩ 1 else sems.add ⟨.alloc ps.semId, [(s : Int), (w : Int)]⟩ 1)
            ⟨.alloc ps.semId, [row, col]⟩ =
          (sems.add ⟨.alloc ps.semId, [(s : Int), (w : Int)]⟩ 1) ⟨.alloc ps.semId, [row, col]⟩ := by
        split <;> [simp [Semaphores.add, hNeP2]; rfl]
      rw [hEvalS]; simp only [Semaphores.add, hBase, semFormula, show 0 ≤ row ∧ row < (ps.S : Int) from ⟨hr0, hR⟩, and_self, ↓reduceIte]
      by_cases hc : 0 ≤ col
      · simp only [show 0 ≤ col ∧ col < (ps.m : Int) from ⟨hc, hcm⟩, and_self, ↓reduceIte]
        by_cases hEq : row = (s : Int) ∧ col = (w : Int)
        · rcases hEq with ⟨rfl, rfl⟩
          simp only [beq_self_eq_true, ↓reduceIte, Int.toNat_natCast, show w + 1 ≠ w by omega, hPhW,
            show ¬ (2 * s + 2 ≤ 2 * s + 1) by omega, show 2 * s + 2 ≤ 2 * s + 2 by omega]
          omega
        · have hNe1 : (⟨.alloc ps.semId, [row, col]⟩ == (⟨.alloc ps.semId, [(s : Int), (w : Int)]⟩ : BufPtr)) = false := by
            simp only [beq_eq_false_iff_ne, ne_eq, BufPtr.mk.injEq, List.cons.injEq, and_true, true_and]; exact hEq
          simp only [hNe1, Bool.false_eq_true, ↓reduceIte]
          have h1 : (2 * row.toNat + 2 ≤ if col.toNat = w then 2 * s + 2 else phase col.toNat) ↔ 2 * row.toNat + 2 ≤ phase col.toNat := by
            by_cases hCw : col.toNat = w
            · simp only [hCw, ↓reduceIte, hPhW]; have : row.toNat ≠ s := fun h0 => hEq (by omega); omega
            · simp only [hCw, ↓reduceIte]
          have h2 : (col.toNat + 1 < ps.m ∧ 2 * row.toNat + 1 ≤ if col.toNat + 1 = w then 2 * s + 2 else phase (col.toNat + 1)) ↔
              (col.toNat + 1 < ps.m ∧ 2 * row.toNat + 1 ≤ phase (col.toNat + 1)) := by
            by_cases hCw : col.toNat + 1 = w
            · simp only [hCw, ↓reduceIte, hPhW]; constructor <;> intro ⟨hA, hB⟩ <;> omega
            · simp only [hCw, ↓reduceIte]
          simp only [h1, h2]
      · have hColEq : col = -1 := by omega
        subst hColEq
        have hNe1 : (⟨.alloc ps.semId, [row, -1]⟩ == (⟨.alloc ps.semId, [(s : Int), (w : Int)]⟩ : BufPtr)) = false := by
          simp only [beq_eq_false_iff_ne, ne_eq, BufPtr.mk.injEq, List.cons.injEq, and_true, true_and]; omega
        simp only [hNe1, Bool.false_eq_true, show ¬ (0 ≤ (-1 : Int) ∧ (-1 : Int) < (ps.m : Int)) by omega, ↓reduceIte]
        by_cases hw0 : 0 = w
        · subst hw0; simp only [↓reduceIte, hPhW]
          have hIff : (2 * row.toNat + 1 ≤ 2 * s + 2) ↔ (2 * row.toNat + 1 ≤ 2 * s + 1) := by omega
          simp only [hIff]
        · simp only [hw0, ↓reduceIte]
    · have hNe1 : (⟨.alloc ps.semId, [(ps.S : Int), col]⟩ == (⟨.alloc ps.semId, [(s : Int), (w : Int)]⟩ : BufPtr)) = false := by
        simp only [beq_eq_false_iff_ne, ne_eq, BufPtr.mk.injEq, List.cons.injEq]; omega
      simp only [semFormula, show ¬ (0 ≤ (ps.S : Int) ∧ (ps.S : Int) < (ps.S : Int)) by omega, ↓reduceIte]
      by_cases hc : 0 ≤ col
      · simp only [show 0 ≤ col ∧ col < (ps.m : Int) from ⟨hc, hcm⟩, and_self, ↓reduceIte]
        have h2 : (col.toNat + ps.S < ps.m ∧ 1 ≤ if col.toNat + ps.S = w then 2 * s + 2 else phase (col.toNat + ps.S)) ↔
            (col.toNat + ps.S < ps.m ∧ 1 ≤ phase (col.toNat + ps.S)) := by
          by_cases hCw : col.toNat + ps.S = w
          · simp only [hCw, ↓reduceIte, hPhW]; constructor <;> intro ⟨hA, hB⟩ <;> omega
          · simp only [hCw, ↓reduceIte]
        by_cases hsLast : s + 1 = ps.S
        · simp only [hsLast, ↓reduceIte, Semaphores.add, hBase, hNe1, Bool.false_eq_true,
            semFormula, show ¬ (0 ≤ (ps.S : Int) ∧ (ps.S : Int) < (ps.S : Int)) by omega,
            show 0 ≤ col ∧ col < (ps.m : Int) from ⟨hc, hcm⟩, and_self]
          by_cases hColW : col = (w : Int)
          · subst hColW; simp only [Int.toNat_natCast] at h2
            simp only [beq_self_eq_true, ↓reduceIte, Int.toNat_natCast, hPhW, h2,
              show ¬ (2 * ps.S ≤ 2 * s + 1) by omega, show 2 * ps.S ≤ 2 * s + 2 by omega]
            omega
          · have hNe2 : (⟨.alloc ps.semId, [(ps.S : Int), col]⟩ == (⟨.alloc ps.semId, [(ps.S : Int), (w : Int)]⟩ : BufPtr)) = false := by
              simp only [beq_eq_false_iff_ne, ne_eq, BufPtr.mk.injEq, List.cons.injEq, and_true, true_and]; exact hColW
            have hColNe : col.toNat ≠ w := by omega
            simp only [hNe2, hColNe, Bool.false_eq_true, ↓reduceIte, h2]
        · simp only [hsLast, ↓reduceIte, Semaphores.add, hBase, hNe1, Bool.false_eq_true,
            semFormula, show ¬ (0 ≤ (ps.S : Int) ∧ (ps.S : Int) < (ps.S : Int)) by omega,
            show 0 ≤ col ∧ col < (ps.m : Int) from ⟨hc, hcm⟩, and_self, h2]
          have h1 : (2 * ps.S ≤ if col.toNat = w then 2 * s + 2 else phase col.toNat) ↔ 2 * ps.S ≤ phase col.toNat := by
            by_cases hCw : col.toNat = w
            · simp only [hCw, ↓reduceIte, hPhW]; omega
            · simp only [hCw, ↓reduceIte]
          simp only [h1]
      · simp only [show ¬ (0 ≤ col ∧ col < (ps.m : Int)) by omega,
          show -(ps.S : Int) ≤ col ∧ col < 0 from ⟨hc0, by omega⟩, and_self, ↓reduceIte]
        have hNe2 : (⟨.alloc ps.semId, [(ps.S : Int), col]⟩ == (⟨.alloc ps.semId, [(ps.S : Int), (w : Int)]⟩ : BufPtr)) = false := by
          simp only [beq_eq_false_iff_ne, ne_eq, BufPtr.mk.injEq, List.cons.injEq, and_true, true_and]; omega
        have hSemsEq : (if s + 1 = ps.S then (sems.add ⟨.alloc ps.semId, [(s : Int), (w : Int)]⟩ 1).add
              ⟨.alloc ps.semId, [(ps.S : Int), (w : Int)]⟩ 1 else sems.add ⟨.alloc ps.semId, [(s : Int), (w : Int)]⟩ 1)
              ⟨.alloc ps.semId, [(ps.S : Int), col]⟩ = sems ⟨.alloc ps.semId, [(ps.S : Int), col]⟩ := by
          split <;> simp [Semaphores.add, hNe1, hNe2]
        rw [hSemsEq, hBase]
        simp only [semFormula, show ¬ (0 ≤ (ps.S : Int) ∧ (ps.S : Int) < (ps.S : Int)) by omega,
          show ¬ (0 ≤ col ∧ col < (ps.m : Int)) by omega,
          show -(ps.S : Int) ≤ col ∧ col < 0 from ⟨hc0, by omega⟩, and_self, ↓reduceIte]
        have h2 : ((col + (ps.S : Int)).toNat < ps.m ∧ 1 ≤ if (col + (ps.S : Int)).toNat = w then 2 * s + 2 else phase (col + (ps.S : Int)).toNat) ↔
            ((col + (ps.S : Int)).toNat < ps.m ∧ 1 ≤ phase (col + (ps.S : Int)).toNat) := by
          by_cases hCw : (col + (ps.S : Int)).toNat = w
          · simp only [hCw, ↓reduceIte, hPhW]; constructor <;> intro ⟨hA, hB⟩ <;> omega
          · simp only [hCw, ↓reduceIte]
        simp only [h2]
  · dsimp only at hGe ⊢
    have hGeOld : 2 * r + 1 ≤ phase w₁ := by
      by_cases h1 : w₁ = w
      · subst h1; simp only [↓reduceIte] at hGe; rw [hPhW]; omega
      · simpa [h1] using hGe
    have hOld := hStageMono w₁ w₂ r hLt h1m hrS hGeOld
    by_cases h2 : w₂ = w
    · subst h2; simp only [↓reduceIte]; rw [hPhW] at hOld; omega
    · simp only [h2, ↓reduceIte]; exact hOld
  · dsimp only at hGe ⊢
    have hGeOld : 1 ≤ phase w₁ := by
      by_cases h1 : w₁ = w
      · subst h1; rw [hPhW]; omega
      · simpa [h1] using hGe
    have hOld := hBpMono w₁ w₂ hLe h1m hGeOld
    by_cases h2 : w₂ = w
    · subst h2; simp only [↓reduceIte]; rw [hPhW] at hOld; omega
    · simp only [h2, ↓reduceIte]; exact hOld

/-! ### Section 4: Preservation Helpers & `noFailStep_preserves_workerStageInv` -/

private theorem inner_stage_running_step {opEnv : OpEnv} {ps : PipeSemSpec} {N₀ w s : Nat}
    {ao : AllocId → Nat} {tid : TaskId} {isPar : Bool} {cs cs' : ConcState}
    {curStmt : Stmt} {curEnv envBody : Env} {kInner kWrap : List KontFrame} {restBody : List Stmt}
    (hInv : ConcStepInv cs) (hN0 : N₀ ≤ cs.shared.heap.allocs.length)
    (hSemLt : ps.semId.id + 1 = N₀) (hs : s < ps.S)
    (hEnvB : StageEnvOk ps opEnv.exprFns w envBody) (hWrap : OnlyCleanupKont kWrap)
    (hRest : ∀ u ∈ restBody, u ∈ ps.stageStmts s)
    (hAt : cs.tasks[tid.id]? = some (.running curStmt curEnv
      (kInner ++ .seq (restBody ++ ps.sigStmt s :: ps.stagesFrom (s + 1)) envBody :: kWrap)))
    (hOS : OnlySemVars (IsFreshAllocVar N₀ w ao curEnv) curStmt)
    (hSub : ∃ u ∈ ps.stageStmts s, StmtSub curStmt u)
    (hKI : ∀ f ∈ kInner, KontFrameOnlySemVars N₀ w ao f ∧ KontFrameSubOf (ps.stageStmts s) f)
    (hStep : NoFailStep opEnv tid isPar cs cs') :
    let ao' := updateAllocOwner ao w cs.shared.heap.allocs.length cs'.shared.heap.allocs.length
    (∀ p : BufPtr, p.backing = .alloc ps.semId → cs'.shared.sems p = cs.shared.sems p) ∧
    (∀ ts', cs'.tasks[tid.id]? = some ts' → WorkerRootPhase ps opEnv.exprFns N₀ w ao' (2 * s + 1) ts') ∧
    (∀ j ts', cs.tasks.length ≤ j → cs'.tasks[j]? = some ts' →
      TaskOnlySemVars N₀ w ao' ts' ∧ TaskSubOf (ps.stageStmts s) ts') := by
  have hTidLt : tid.id < cs.tasks.length := noFailStep_tid_lt hStep
  have hB := hInv.tasks_bound _ (List.mem_of_getElem? hAt)
  have hWf := hInv.wf _ (List.mem_of_getElem? hAt)
  set ao' := updateAllocOwner ao w cs.shared.heap.allocs.length cs'.shared.heap.allocs.length
  have hOldAo : ∀ id : AllocId, id.id < cs.shared.heap.allocs.length → ao' id = ao id := fun id hLt => by
    simp only [ao', updateAllocOwner, show ¬ (cs.shared.heap.allocs.length ≤ id.id ∧ id.id < cs'.shared.heap.allocs.length) by omega, ↓reduceIte]
  have hKIO : ∀ f ∈ kInner, KontFrameOnlySemVars N₀ w ao' f ∧ KontFrameSubOf (ps.stageStmts s) f := fun f hf =>
    ⟨kontFrameOnlySemVars_mono_agree (hB.2 f (List.mem_append_left _ hf)) hOldAo (hKI f hf).1, (hKI f hf).2⟩
  have hSemsUnch : ∀ p : BufPtr, p.backing = .alloc ps.semId → cs'.shared.sems p = cs.shared.sems p := fun p hp =>
    noFailStep_sems_unchanged_of_onlySem hInv hAt (fun _ _ _ h => by cases h; exact hOS) hStep p ps.semId hp (by omega)
  have hNoSpawn : cs'.tasks.length = cs.tasks.length →
      ∀ j ts', cs.tasks.length ≤ j → cs'.tasks[j]? = some ts' →
        TaskOnlySemVars N₀ w ao' ts' ∧ TaskSubOf (ps.stageStmts s) ts' := fun hL j ts' hGe hAt' => by
    have := (List.getElem?_eq_some_iff.mp hAt').1; omega
  have hSetBufView : ∀ {sym : Var} {body : Stmt} {rv : RuntimeVal} {sh' : RuntimeState},
      cs' = { cs.setTask tid (.running body (curEnv.set sym rv) (.restoreEnv curEnv :: (kInner ++ .seq (restBody ++ ps.sigStmt s :: ps.stagesFrom (s + 1)) envBody :: kWrap))) with shared := sh' } →
      OnlySemVars (fun v => v ≠ sym ∧ IsFreshAllocVar N₀ w ao curEnv v) body →
      StmtSub body curStmt →
      (∀ ts', cs'.tasks[tid.id]? = some ts' → WorkerRootPhase ps opEnv.exprFns N₀ w ao' (2 * s + 1) ts') ∧
      (∀ j ts', cs.tasks.length ≤ j → cs'.tasks[j]? = some ts' →
        TaskOnlySemVars N₀ w ao' ts' ∧ TaskSubOf (ps.stageStmts s) ts') := by
    intro sym body rv sh' hEq hBodyOS hBodySub
    refine ⟨fun ts' hAt' => ?_, hNoSpawn (by rw [hEq]; simp [ConcState.setTask])⟩
    rw [hEq] at hAt'; simp only [ConcState.setTask, List.getElem?_set_self hTidLt, Option.some.injEq] at hAt'; subst hAt'
    obtain ⟨u, hu, hSu⟩ := hSub
    have hBOS' : OnlySemVars (IsFreshAllocVar N₀ w ao' (curEnv.set sym rv)) body :=
      onlySemVars_mono.1 body (fun v ⟨hNe, hF⟩ => by
        obtain ⟨b, id, hLk, hBk, hGe, hOwn⟩ := isFreshAllocVar_mono_agree hB.1 hOldAo v hF
        exact ⟨b, id, by simp only [Env.lookupBuf, Env.set_ne curEnv rv hNe]; exact hLk, hBk, hGe, hOwn⟩) hBodyOS
    exact .inStageRun (kInner := .restoreEnv curEnv :: kInner) hs hEnvB hWrap hRest hBOS'
      ⟨u, hu, hBodySub.trans hSu⟩ (fun f hf => (List.mem_cons.mp hf).elim (fun e => e ▸ ⟨trivial, trivial⟩) (hKIO f))
  refine ⟨hSemsUnch, ?_⟩
  cases hStep with
  | ret_done hA | ret_seq_nil hA | ret_seq_cons hA | ret_restoreEnv hA | ret_freeOnExit hA
  | ret_loopNext_nil hA | ret_loopNext_cons hA | ret_joinLoop hA _ _ =>
    rw [hA] at hAt; cases hAt
  | step_nop hA | step_call_ok hA _ _ _ _ _ | step_copy hA _ _ _ _ | step_check_pass hA _ _ =>
    rw [hA, Option.some.injEq] at hAt; cases hAt
    refine ⟨fun ts' hAt' => ?_, hNoSpawn (by simp [ConcState.setTask])⟩
    simp only [ConcState.setTask, List.getElem?_set_self hTidLt, Option.some.injEq] at hAt'; subst hAt'
    exact .inStageRet hs hEnvB hWrap hRest hKIO
  | step_block hA =>
    rw [hA, Option.some.injEq] at hAt; cases hAt; obtain ⟨u, hu, hSu⟩ := hSub
    refine ⟨fun ts' hAt' => ?_, hNoSpawn (by simp [ConcState.setTask])⟩
    simp only [ConcState.setTask, List.getElem?_set_self hTidLt, Option.some.injEq] at hAt'; subst hAt'
    exact .inStageRet (kInner := .seq _ curEnv :: kInner) hs hEnvB hWrap hRest fun f hf =>
      (List.mem_cons.mp hf).elim
        (fun e => e ▸ ⟨fun x hx => onlySemVars_mono.1 x (isFreshAllocVar_mono_agree hB.1 hOldAo) (onlySemVarsList_iff.mp hOS x hx),
          fun x hx => ⟨u, hu, (StmtSub.block hx (.refl x)).trans hSu⟩⟩) (hKIO f)
  | step_loop_serial hA _ _ _ _ =>
    rw [hA, Option.some.injEq] at hAt; cases hAt; obtain ⟨u, hu, hSu⟩ := hSub
    refine ⟨fun ts' hAt' => ?_, hNoSpawn (by simp [ConcState.setTask])⟩
    simp only [ConcState.setTask, List.getElem?_set_self hTidLt, Option.some.injEq] at hAt'; subst hAt'
    exact .inStageRet (kInner := .loopNext _ _ _ curEnv :: kInner) hs hEnvB hWrap hRest fun f hf =>
      (List.mem_cons.mp hf).elim
        (fun e => e ▸ ⟨onlySemVars_mono.1 _ (fun v ⟨h1, h2⟩ => ⟨h1, isFreshAllocVar_mono_agree hB.1 hOldAo v h2⟩) hOS,
          ⟨u, hu, (StmtSub.loop (.refl _)).trans hSu⟩⟩) (hKIO f)
  | @step_loop_parallel _ _ _ _ sym' _ _ _ body' _ _ _ iters' _ _ sh₃ hA hMw hBnd hStp _ _ _ =>
    rw [hA, Option.some.injEq] at hAt; cases hAt
    simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hWf
    have h1 := (evalIntExpr_rel_ok hWf.1.1.1.1 (envValRel_refl _) hMw).1; subst h1
    have h2 := (evalIntervalExpr_rel_ok hWf.1.1.1.2 (envValRel_refl _) hBnd).1; subst h2
    have h3 := (evalOptIntExpr_rel_ok hWf.1.1.2 (envValRel_refl _) hStp).1; subst h3
    obtain ⟨u, hu, hSu⟩ := hSub
    have hAoEq : ao' = ao := by
      funext id; simp only [ao', spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask, updateAllocOwner,
        show ¬ (cs.shared.heap.allocs.length ≤ id.id ∧ id.id < cs.shared.heap.allocs.length) by omega, ↓reduceIte]
    refine ⟨fun ts' hAt' => ?_, fun j ts' hGe hAt' => ?_⟩
    · simp only [spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask] at hAt'
      rw [List.getElem?_set_self (by simp; omega), Option.some.injEq] at hAt'; subst hAt'
      exact .inStageRet (kInner := .joinLoop _ curEnv :: kInner) hs hEnvB hWrap hRest fun f hf =>
        (List.mem_cons.mp hf).elim (fun e => e ▸ ⟨trivial, trivial⟩) (hKIO f)
    · rw [hAoEq]
      simp only [spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask] at hAt'
      rw [List.getElem?_set_ne (by omega : tid.id ≠ j), List.getElem?_append_right hGe, List.getElem?_map] at hAt'
      cases hr : iters'[j - cs.tasks.length]? with
      | none => rw [hr] at hAt'; cases hAt'
      | some iv =>
        rw [hr, Option.map_some, Option.some.injEq] at hAt'; subst hAt'
        have hInit : initWorkerTask curEnv body' (some sym') = (body', curEnv) := by
          cases body' with
          | letStmt _ _ isCl _ _ => simp only [OnlySemVars] at hOS; rcases hOS with ⟨rfl, _⟩; rfl
          | _ => rfl
        rw [hInit]
        exact ⟨⟨onlySemVars_mono.1 body' (fun v ⟨hNe, b, id, hLk, hBk, hGe', hOwn⟩ =>
            ⟨b, id, by simp only [Env.lookupBuf, Env.set_ne curEnv _ hNe]; exact hLk, hBk, hGe', hOwn⟩) hOS,
            fun _ h => by cases h⟩,
          ⟨⟨u, hu, (StmtSub.loop (.refl _)).trans hSu⟩, fun _ h => by cases h⟩⟩
  | step_let hA hLets =>
    rw [hA, Option.some.injEq] at hAt; cases hAt; rcases hOS with ⟨hNoCl, hBodyOS⟩; subst hNoCl
    obtain ⟨u, hu, hSu⟩ := hSub
    refine ⟨fun ts' hAt' => ?_, hNoSpawn (by simp [ConcState.setTask])⟩
    simp only [ConcState.setTask, List.getElem?_set_self hTidLt, Option.some.injEq] at hAt'; subst hAt'
    refine .inStageRun (kInner := .restoreEnv curEnv :: kInner) hs hEnvB hWrap hRest
      (onlySemVars_mono.1 _ (fun v ⟨hNot, hF⟩ => ?_) hBodyOS)
      ⟨u, hu, (StmtSub.letStmt (.refl _)).trans hSu⟩
      (fun f hf => (List.mem_cons.mp hf).elim (fun e => e ▸ ⟨trivial, trivial⟩) (hKIO f))
    obtain ⟨b, id, hLk, hBk, hGe, hOwn⟩ := isFreshAllocVar_mono_agree hB.1 hOldAo v hF
    exact ⟨b, id, by simp only [applyLetEnv, Bool.false_eq_true, ↓reduceIte, Env.lookupBuf,
      evalLetExprBindings_preserves_notMem hLets v hNot]; exact hLk, hBk, hGe, hOwn⟩
  | @step_allocate_ok _ _ _ _ sym' _ _ _ body' elemSize rawDims _ _ _ _ _ hA hEs hDs _ _ hAlStep =>
    rw [hA, Option.some.injEq] at hAt; cases hAt
    simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hWf
    have h1 := (evalIntExpr_rel_ok hWf.1.1.1 (envValRel_refl _) hEs).1; subst h1
    have h2 := (evalDimExprs_rel_ok hWf.1.1.2 (envValRel_refl _) hDs).1; subst h2
    simp only [Heap.alloc, Prod.mk.injEq] at hAlStep; rcases hAlStep with ⟨rfl, rfl, rfl⟩
    obtain ⟨u, hu, hSu⟩ := hSub
    let newBuf : BufferVal :=
      { backing := .alloc ⟨cs.shared.heap.allocs.length⟩, elemSize := elemSize,
        dims := dropTrailingBroadcasts rawDims, coordMap := CoordMap.identity (dropTrailingBroadcasts rawDims).length }
    have hNewAo : ao' ⟨cs.shared.heap.allocs.length⟩ = w := by simp [ao', updateAllocOwner]
    refine ⟨fun ts' hAt' => ?_, hNoSpawn (by simp [ConcState.setTask])⟩
    simp only [ConcState.setTask, List.getElem?_set_self hTidLt, Option.some.injEq] at hAt'; subst hAt'
    refine .inStageRun (kInner := .freeOnExit ⟨cs.shared.heap.allocs.length⟩ curEnv :: kInner) hs hEnvB hWrap hRest
      (onlySemVars_mono.1 body' (fun v hv => ?_) hOS)
      ⟨u, hu, (StmtSub.allocate (.refl _)).trans hSu⟩
      (fun f hf => (List.mem_cons.mp hf).elim (fun e => e ▸ ⟨trivial, trivial⟩) (hKIO f))
    rcases hv with rfl | hOld
    · exact ⟨newBuf, ⟨cs.shared.heap.allocs.length⟩, by simp [Env.lookupBuf, Env.set_same, RuntimeVal.asBuf?, newBuf], rfl, hN0, hNewAo⟩
    · by_cases hEq : v = sym'
      · subst hEq
        exact ⟨newBuf, ⟨cs.shared.heap.allocs.length⟩, by simp [Env.lookupBuf, Env.set_same, RuntimeVal.asBuf?, newBuf], rfl, hN0, hNewAo⟩
      · obtain ⟨b, id, hLk, hBk, hGe, hOwn⟩ := isFreshAllocVar_mono_agree hB.1 hOldAo v hOld
        exact ⟨b, id, by simp only [Env.lookupBuf, Env.set_ne curEnv _ hEq]; exact hLk, hBk, hGe, hOwn⟩
  | step_makeBuffer_ok hA _ _ _ _ _ => rw [hA, Option.some.injEq] at hAt; cases hAt; exact hSetBufView rfl hOS (.makeBuffer (.refl _))
  | step_cloneBuffer hA _ => rw [hA, Option.some.injEq] at hAt; cases hAt; exact hSetBufView rfl hOS (.cloneBuffer (.refl _))
  | step_cropBuffer hA _ _ => rw [hA, Option.some.injEq] at hAt; cases hAt; exact hSetBufView rfl hOS (.cropBuffer (.refl _))
  | step_cropDim hA _ _ => rw [hA, Option.some.injEq] at hAt; cases hAt; exact hSetBufView rfl hOS (.cropDim (.refl _))
  | step_sliceBuffer hA _ _ => rw [hA, Option.some.injEq] at hAt; cases hAt; exact hSetBufView rfl hOS (.sliceBuffer (.refl _))
  | step_sliceDim hA _ _ => rw [hA, Option.some.injEq] at hAt; cases hAt; exact hSetBufView rfl hOS (.sliceDim (.refl _))
  | step_transpose hA _ => rw [hA, Option.some.injEq] at hAt; cases hAt; exact hSetBufView rfl hOS (.transpose (.refl _))

private theorem inner_stage_return_step {opEnv : OpEnv} {ps : PipeSemSpec} {N₀ w s : Nat}
    {ao : AllocId → Nat} {tid : TaskId} {isPar : Bool} {cs cs' : ConcState}
    {envBody : Env} {kInner kWrap : List KontFrame} {restBody : List Stmt}
    (hs : s < ps.S) (hEnvB : StageEnvOk ps opEnv.exprFns w envBody) (hWrap : OnlyCleanupKont kWrap)
    (hRest : ∀ u ∈ restBody, u ∈ ps.stageStmts s)
    (hAt : cs.tasks[tid.id]? = some (.returnOk
      (kInner ++ .seq (restBody ++ ps.sigStmt s :: ps.stagesFrom (s + 1)) envBody :: kWrap)))
    (hKI : ∀ f ∈ kInner, KontFrameOnlySemVars N₀ w ao f ∧ KontFrameSubOf (ps.stageStmts s) f)
    (hStep : NoFailStep opEnv tid isPar cs cs') :
    let ao' := updateAllocOwner ao w cs.shared.heap.allocs.length cs'.shared.heap.allocs.length
    (∀ p : BufPtr, p.backing = .alloc ps.semId → cs'.shared.sems p = cs.shared.sems p) ∧
    (∀ ts', cs'.tasks[tid.id]? = some ts' → WorkerRootPhase ps opEnv.exprFns N₀ w ao' (2 * s + 1) ts') ∧
    (∀ j ts', cs.tasks.length ≤ j → cs'.tasks[j]? = some ts' →
      TaskOnlySemVars N₀ w ao' ts' ∧ TaskSubOf (ps.stageStmts s) ts') := by
  have hTidLt : tid.id < cs.tasks.length := noFailStep_tid_lt hStep
  have hRetProps :
      (∀ p : BufPtr, p.backing = .alloc ps.semId → cs'.shared.sems p = cs.shared.sems p) ∧
      cs'.shared.heap.allocs.length = cs.shared.heap.allocs.length ∧
      cs'.tasks.length = cs.tasks.length := by
    cases hStep with
    | ret_done _ | ret_seq_nil _ | ret_seq_cons _ | ret_restoreEnv _ | ret_loopNext_nil _ | ret_loopNext_cons _ | ret_joinLoop _ _ _ =>
      exact ⟨fun _ _ => rfl, rfl, by simp [ConcState.setTask]⟩
    | ret_freeOnExit _ =>
      exact ⟨fun _ _ => rfl, freeIfAlive_length _ _, by simp [ConcState.freeOnShared, ConcState.setTask]⟩
    | step_nop hA | step_block hA | step_call_ok hA _ _ _ _ _ | step_copy hA _ _ _ _
    | step_let hA _ | step_loop_serial hA _ _ _ _ | step_loop_parallel hA _ _ _ _ _ _
    | step_allocate_ok hA _ _ _ _ _ | step_makeBuffer_ok hA _ _ _ _ _ | step_cloneBuffer hA _
    | step_cropBuffer hA _ _ | step_cropDim hA _ _ | step_sliceBuffer hA _ _ | step_sliceDim hA _ _
    | step_transpose hA _ | step_check_pass hA _ _ => rw [hA] at hAt; cases hAt
  have hAoEq : updateAllocOwner ao w cs.shared.heap.allocs.length cs'.shared.heap.allocs.length = ao := by
    funext id; simp only [updateAllocOwner, hRetProps.2.1,
      show ¬ (cs.shared.heap.allocs.length ≤ id.id ∧ id.id < cs.shared.heap.allocs.length) by omega, ↓reduceIte]
  refine ⟨hRetProps.1, fun ts' hAt' => ?_, fun j ts' hGe hAt' => by have := (List.getElem?_eq_some_iff.mp hAt').1; omega⟩
  rw [hAoEq]
  cases kInner with
  | nil =>
    simp only [List.nil_append] at hAt
    cases restBody with
    | nil =>
      simp only [List.nil_append] at hAt
      cases hStep with
      | ret_seq_cons hA =>
        rw [hA, Option.some.injEq] at hAt; cases hAt
        simp only [ConcState.setTask, List.getElem?_set_self hTidLt, Option.some.injEq] at hAt'; subst hAt'
        exact .atSig hs hEnvB hWrap
      | _ => simp [hAt] at *
    | cons u rest' =>
      simp only [List.cons_append] at hAt
      cases hStep with
      | ret_seq_cons hA =>
        rw [hA, Option.some.injEq] at hAt; cases hAt
        simp only [ConcState.setTask, List.getElem?_set_self hTidLt, Option.some.injEq] at hAt'; subst hAt'
        have huMem : u ∈ ps.stageStmts s := hRest u List.mem_cons_self
        exact .inStageRun (kInner := []) hs hEnvB hWrap
          (fun x hx => hRest x (List.mem_cons_of_mem _ hx))
          (onlySemVars_mono.1 u (fun _ h => False.elim h) (ps.hStageOnlySem s hs u huMem))
          ⟨u, huMem, .refl u⟩ (fun _ h => by cases h)
      | _ => simp [hAt] at *
  | cons f0 kRest =>
    simp only [List.cons_append] at hAt
    have hf0 := hKI f0 List.mem_cons_self
    have hkR : ∀ f ∈ kRest, KontFrameOnlySemVars N₀ w ao f ∧ KontFrameSubOf (ps.stageStmts s) f :=
      fun f hf => hKI f (List.mem_cons_of_mem _ hf)
    cases hStep with
    | ret_seq_nil hA | ret_restoreEnv hA | ret_freeOnExit hA | ret_loopNext_nil hA | ret_joinLoop hA _ _ =>
      rw [hA, Option.some.injEq] at hAt; cases hAt
      simp only [ConcState.setTask, ConcState.freeOnShared, List.getElem?_set_self hTidLt, Option.some.injEq] at hAt'; subst hAt'
      exact .inStageRet hs hEnvB hWrap hRest hkR
    | ret_seq_cons hA =>
      rw [hA, Option.some.injEq] at hAt; cases hAt
      simp only [ConcState.setTask, List.getElem?_set_self hTidLt, Option.some.injEq] at hAt'; subst hAt'
      exact .inStageRun (kInner := .seq _ _ :: kRest) hs hEnvB hWrap hRest
        (hf0.1 _ List.mem_cons_self) (hf0.2 _ List.mem_cons_self)
        (fun f hf => (List.mem_cons.mp hf).elim
          (fun e => e ▸ ⟨fun x hx => hf0.1 x (List.mem_cons_of_mem _ hx), fun x hx => hf0.2 x (List.mem_cons_of_mem _ hx)⟩)
          (hkR f))
    | ret_loopNext_cons hA =>
      rw [hA, Option.some.injEq] at hAt; cases hAt
      simp only [ConcState.setTask, List.getElem?_set_self hTidLt, Option.some.injEq] at hAt'; subst hAt'
      exact .inStageRun (kInner := .loopNext _ _ _ _ :: kRest) hs hEnvB hWrap hRest
        (onlySemVars_mono.1 _ (fun v ⟨hNe, b, id, hLk, hBk, hGe, hOwn⟩ =>
          ⟨b, id, by simp only [Env.lookupBuf, Env.set_ne _ _ hNe]; exact hLk, hBk, hGe, hOwn⟩) hf0.1)
        hf0.2 (fun f hf => (List.mem_cons.mp hf).elim (fun e => e ▸ hf0) (hkR f))
    | _ => simp [hAt] at *

private theorem wrapper_root_step {opEnv : OpEnv} {ps : PipeSemSpec} {N₀ w : Nat}
    {ao : AllocId → Nat} {tid : TaskId} {isPar : Bool} {cs cs' : ConcState}
    {s : Stmt} {env : Env} {kWrap : List KontFrame}
    (hInv : ConcStepInv cs)
    (hAt : cs.tasks[tid.id]? = some (.running s env kWrap))
    (hWrapS : OuterWrapperStmt ps.semSym ps.kE (.block (ps.stagesFrom 0)) s)
    (hEnvW : StageEnvOk ps opEnv.exprFns w env) (hWrapK : OnlyCleanupKont kWrap)
    (hStep : NoFailStep opEnv tid isPar cs cs') :
    let ao' := updateAllocOwner ao w cs.shared.heap.allocs.length cs'.shared.heap.allocs.length
    (∀ p : BufPtr, p.backing = .alloc ps.semId → cs'.shared.sems p = cs.shared.sems p) ∧
    cs'.tasks.length = cs.tasks.length ∧
    (∀ ts', cs'.tasks[tid.id]? = some ts' → WorkerRootPhase ps opEnv.exprFns N₀ w ao' 0 ts') := by
  have hTidLt : tid.id < cs.tasks.length := noFailStep_tid_lt hStep
  have hWf := hInv.wf _ (List.mem_of_getElem? hAt)
  have hFinish : ∀ {sym : Var} {rv : RuntimeVal} {inner : Stmt} {f : KontFrame} {sh' : RuntimeState},
      sym ≠ ps.semSym → exprMentionsVar sym ps.kE = false →
      OuterWrapperStmt ps.semSym ps.kE (.block (ps.stagesFrom 0)) inner →
      ((∃ e, f = .restoreEnv e) ∨ (∃ id e, f = .freeOnExit id e)) →
      cs' = { cs.setTask tid (.running inner (env.set sym rv) (f :: kWrap)) with shared := sh' } →
      sh'.sems = cs.shared.sems →
      (∀ p : BufPtr, p.backing = .alloc ps.semId → cs'.shared.sems p = cs.shared.sems p) ∧
      cs'.tasks.length = cs.tasks.length ∧
      (∀ ts', cs'.tasks[tid.id]? = some ts' →
        WorkerRootPhase ps opEnv.exprFns N₀ w (updateAllocOwner ao w cs.shared.heap.allocs.length cs'.shared.heap.allocs.length) 0 ts') := by
    intro sym rv inner f sh' hNe hNotM hInner hf hEq hSems
    refine ⟨fun _ _ => by rw [hEq]; exact congrFun hSems _, by rw [hEq]; simp [ConcState.setTask], fun ts' hAt' => ?_⟩
    rw [hEq] at hAt'; simp only [ConcState.setTask, List.getElem?_set_self hTidLt, Option.some.injEq] at hAt'; subst hAt'
    exact .wrapper hInner (stageEnvOk_set hEnvW hNe hNotM) (fun x hx => (List.mem_cons.mp hx).elim (fun e => e ▸ hf) (hWrapK x))
  cases hWrapS with
  | base =>
    cases hStep with
    | step_block hA =>
      rw [hA, Option.some.injEq] at hAt; cases hAt
      refine ⟨fun _ _ => rfl, by simp [ConcState.setTask], fun ts' hAt' => ?_⟩
      simp only [ConcState.setTask, List.getElem?_set_self hTidLt, Option.some.injEq] at hAt'; subst hAt'
      exact .beforeWait (s := 0) (by have := ps.hS2; omega) hEnvW hWrapK
    | _ => simp [hAt] at *
  | cropDim hNe hNotM hInner =>
    cases hStep with
    | step_cropDim hA _ hEv =>
      rw [hA, Option.some.injEq] at hAt; cases hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hWf
      exact hFinish hNe hNotM hInner (Or.inl ⟨_, rfl⟩) rfl (by rw [(evalIntervalExprWithDefault_rel_ok hWf.1.1 (envValRel_refl _) hEv).1])
    | _ => simp [hAt] at *
  | cloneBuffer hNe hNotM hInner =>
    cases hStep with
    | step_cloneBuffer hA _ => rw [hA, Option.some.injEq] at hAt; cases hAt; exact hFinish hNe hNotM hInner (Or.inl ⟨_, rfl⟩) rfl rfl
    | _ => simp [hAt] at *
  | cropBuffer hNe hNotM hInner =>
    cases hStep with
    | step_cropBuffer hA _ hEv =>
      rw [hA, Option.some.injEq] at hAt; cases hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hWf
      exact hFinish hNe hNotM hInner (Or.inl ⟨_, rfl⟩) rfl (by rw [(evalOptIntervalList_rel_ok hWf.1.1 (envValRel_refl _) hEv).1])
    | _ => simp [hAt] at *
  | sliceBuffer hNe hNotM hInner =>
    cases hStep with
    | step_sliceBuffer hA _ hEv =>
      rw [hA, Option.some.injEq] at hAt; cases hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hWf
      exact hFinish hNe hNotM hInner (Or.inl ⟨_, rfl⟩) rfl (by rw [(evalOptIntExprList_rel_ok hWf.1.1 (envValRel_refl _) hEv).1])
    | _ => simp [hAt] at *
  | sliceDim hNe hNotM hInner =>
    cases hStep with
    | step_sliceDim hA _ hEv =>
      rw [hA, Option.some.injEq] at hAt; cases hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hWf
      exact hFinish hNe hNotM hInner (Or.inl ⟨_, rfl⟩) rfl (by rw [(evalIntExpr_rel_ok hWf.1.1 (envValRel_refl _) hEv).1])
    | _ => simp [hAt] at *
  | transpose hNe hNotM hInner =>
    cases hStep with
    | step_transpose hA _ => rw [hA, Option.some.injEq] at hAt; cases hAt; exact hFinish hNe hNotM hInner (Or.inl ⟨_, rfl⟩) rfl rfl
    | _ => simp [hAt] at *
  | allocate hNe hNotM hInner =>
    cases hStep with
    | step_allocate_ok hA hEs hDs _ _ _ =>
      rw [hA, Option.some.injEq] at hAt; cases hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hWf
      have h1 := (evalIntExpr_rel_ok hWf.1.1.1 (envValRel_refl _) hEs).1; subst h1
      have h2 := (evalDimExprs_rel_ok hWf.1.1.2 (envValRel_refl _) hDs).1; subst h2
      exact hFinish hNe hNotM hInner (Or.inr ⟨_, _, rfl⟩) rfl rfl
    | _ => simp [hAt] at *
  | @makeBuffer _ baseE? _ _ _ hNe hNotM hInner =>
    cases hStep with
    | @step_makeBuffer_ok _ _ _ _ _ _ _ _ _ _ _ _ _ _ sh₂ _ hA hEs hBase hDs _ _ =>
      rw [hA, Option.some.injEq] at hAt; cases hAt; simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hWf
      have h1 := (evalOptIntExpr_rel_ok hWf.1.1.1.2 (envValRel_refl _) hEs).1; subst h1
      have h2 : sh₂ = cs.shared := by
        cases baseE? with | none => exact hBase.2 | some be => obtain ⟨_, hE, _⟩ := hBase; exact (evalExpr_rel_ok hWf.1.1.1.1 (envValRel_refl _) hE).1
      subst h2; have h3 := (evalDimExprs_rel_ok hWf.1.1.2 (envValRel_refl _) hDs).1; subst h3
      exact hFinish hNe hNotM hInner (Or.inl ⟨_, rfl⟩) rfl rfl
    | _ => simp [hAt] at *

/-- Exact phase transition induced by a single worker `NoFailStep`. -/
inductive PhaseStepRel (ps : PipeSemSpec) (owner : TaskId → Nat) (tid : TaskId) (cs : ConcState)
    (phase : Nat → Nat) : (Nat → Nat) → Prop where
  | unchanged :
      (∀ s env k, s < ps.S → cs.tasks[tid.id]? = some (.running (ps.waitStmt s) env k) →
        env.lookupBuf ps.semSym = some (mkSemBuf ps.semId ps.S ps.colMaxVal) → False) →
      (∀ s env k, s < ps.S → cs.tasks[tid.id]? = some (.running (ps.sigStmt s) env k) →
        env.lookupBuf ps.semSym = some (mkSemBuf ps.semId ps.S ps.colMaxVal) → False) →
      PhaseStepRel ps owner tid cs phase phase
  | wait {s : Nat} {envBody : Env} {kWrap : List KontFrame} :
      s < ps.S → tid.id = 1 + owner tid → phase (owner tid) = 2 * s →
      cs.tasks[tid.id]? = some (.running (ps.waitStmt s) envBody
        (.seq (ps.stageStmts s ++ ps.sigStmt s :: ps.stagesFrom (s + 1)) envBody :: kWrap)) →
      (∀ j, 1 + ps.m ≤ j → j < cs.tasks.length → owner ⟨j⟩ = owner tid → cs.tasks[j]? = some (.done 0)) →
      PhaseStepRel ps owner tid cs phase (fun u => if u = owner tid then 2 * s + 1 else phase u)
  | sig {s : Nat} {envBody : Env} {kWrap : List KontFrame} :
      s < ps.S → tid.id = 1 + owner tid → phase (owner tid) = 2 * s + 1 →
      cs.tasks[tid.id]? = some (.running (ps.sigStmt s) envBody (.seq (ps.stagesFrom (s + 1)) envBody :: kWrap)) →
      (∀ j, 1 + ps.m ≤ j → j < cs.tasks.length → owner ⟨j⟩ = owner tid → cs.tasks[j]? = some (.done 0)) →
      PhaseStepRel ps owner tid cs phase (fun u => if u = owner tid then 2 * s + 2 else phase u)

theorem PhaseStepRel.other_eq {ps : PipeSemSpec} {owner : TaskId → Nat} {tid : TaskId}
    {cs : ConcState} {phase phase' : Nat → Nat}
    (h : PhaseStepRel ps owner tid cs phase phase') {u : Nat} (hu : u ≠ owner tid) :
    phase' u = phase u := by
  cases h <;> simp [hu]

theorem PhaseStepRel.self_le {ps : PipeSemSpec} {owner : TaskId → Nat} {tid : TaskId}
    {cs : ConcState} {phase phase' : Nat → Nat}
    (h : PhaseStepRel ps owner tid cs phase phase') :
    phase (owner tid) ≤ phase' (owner tid) := by
  cases h with
  | unchanged _ _ => exact le_rfl
  | wait _ _ hPh _ _ | sig _ _ hPh _ _ => simp [hPh]

private theorem atWait_root_step {opEnv : OpEnv} {ps : PipeSemSpec} {N₀ w s : Nat}
    {owner : TaskId → Nat} {ao : AllocId → Nat} {phase : Nat → Nat}
    {tid : TaskId} {isPar : Bool} {cs cs' : ConcState} {envBody : Env} {kWrap : List KontFrame}
    (hSp : WorkerSpawnInv (1 + ps.m) owner cs)
    (hSt : WorkerStageInv ps opEnv.exprFns N₀ owner ao phase cs)
    (hwLt : w < ps.m) (hs : s < ps.S) (hTidEqW : tid.id = 1 + w) (hOwnW : owner tid = w)
    (hPhEq : phase w = 2 * s) (hEnvB : StageEnvOk ps opEnv.exprFns w envBody) (hWrapK : OnlyCleanupKont kWrap)
    (hAt0 : cs.tasks[tid.id]? = some (.running (ps.waitStmt s) envBody
      (.seq (ps.stageStmts s ++ ps.sigStmt s :: ps.stagesFrom (s + 1)) envBody :: kWrap)))
    (hStep : NoFailStep opEnv tid isPar cs cs') :
    ∃ phase',
      WorkerStageInv ps opEnv.exprFns N₀
        (updateOwner owner tid cs.tasks.length cs'.tasks.length)
        (updateAllocOwner ao w cs.shared.heap.allocs.length cs'.shared.heap.allocs.length)
        phase' cs' ∧
      PhaseStepRel ps owner tid cs phase phase' := by
  have hTidLt : tid.id < cs.tasks.length := noFailStep_tid_lt hStep
  have hDescDone := workerSpawnInv_all_descendants_done_of_no_join hSp hSt.root_own fun ts hA ch e hm => by
    rw [← hTidEqW, hAt0, Option.some.injEq] at hA; subst hA
    rcases List.mem_cons.mp hm with h1 | h2
    · cases h1
    · exact onlyCleanupKont_no_join hWrapK ch e h2
  cases hStep with
  | @step_check_pass _ _ e' k' cond v sh₁ hA hEv hTr =>
    rw [hA, Option.some.injEq] at hAt0
    have hCondEq : .check cond = ps.waitStmt s := (TaskStatus.running.inj hAt0).1
    have hEqE : e' = envBody := (TaskStatus.running.inj hAt0).2.1
    have hEqK : k' = .seq (ps.stageStmts s ++ ps.sigStmt s :: ps.stagesFrom (s + 1)) envBody :: kWrap := (TaskStatus.running.inj hAt0).2.2
    subst hEqE hEqK
    have hCondC : cond = (match ps.waitStmt s with | .check c => c | _ => .const 0) := by rw [← hCondEq]
    rw [hCondC] at hEv
    obtain ⟨hW0, hWNz⟩ := eval_waitStmt_ok hs hwLt hEnvB hEv
    have hR1 : cs.shared.sems ⟨.alloc ps.semId, [(s : Int), (w : Int) - 1]⟩ ≥ 1 := by
      by_cases hs0 : s = 0
      · subst hs0; exact (hW0 rfl).1
      · exact (hWNz hs0).1
    have hSh1Eq : sh₁ = { cs.shared with sems :=
        (if s = 0 then ((cs.shared.sems.add ⟨.alloc ps.semId, [0, (w : Int) - 1]⟩ (-1)).add ⟨.alloc ps.semId, [(ps.S : Int), (w : Int) - (ps.S : Int)]⟩ (-1))
        else (cs.shared.sems.add ⟨.alloc ps.semId, [(s : Int), (w : Int) - 1]⟩ (-1))) } := by
      by_cases hs0 : s = 0
      · simp only [hs0, ↓reduceIte]; exact (hW0 hs0).2.2
      · simp only [hs0, ↓reduceIte]; exact (hWNz hs0).2
    obtain ⟨hForm', hSM', hBM'⟩ := semFormula_after_wait hwLt hs hPhEq hSt.sems_formula hSt.stage_mono hSt.bp_mono hR1 (fun hs0 => (hW0 hs0).2.1)
    let phase' : Nat → Nat := fun u => if u = w then 2 * s + 1 else phase u
    have hAoEq : updateAllocOwner ao w cs.shared.heap.allocs.length sh₁.heap.allocs.length = ao := by
      funext id; simp only [updateAllocOwner, hSh1Eq,
        show ¬ (cs.shared.heap.allocs.length ≤ id.id ∧ id.id < cs.shared.heap.allocs.length) by omega, ↓reduceIte]
    have hOwnEq : ∀ ts, updateOwner owner tid cs.tasks.length (cs.setTask tid ts).tasks.length = owner := fun ts => by
      funext t; simp only [updateOwner, ConcState.setTask, List.length_set,
        show ¬ (cs.tasks.length ≤ t.id ∧ t.id < cs.tasks.length) by omega, ↓reduceIte]
    refine ⟨phase', ?_, ?_⟩
    swap
    · have hRel := PhaseStepRel.wait (ps := ps) (owner := owner) (tid := tid) (cs := cs) (phase := phase)
        hs (hOwnW.symm ▸ hTidEqW) (hOwnW.symm ▸ hPhEq) (hCondEq ▸ hA) (hOwnW.symm ▸ hDescDone)
      simpa [phase', hOwnW] using hRel
    rw [hOwnEq _, hAoEq]
    refine ⟨hSt.sem_id_eq, by rw [hSh1Eq]; exact hSt.n0_le, hSt.root_own,
      fun j h1 h2 => hSt.owner_lt_m j h1 (by simp [ConcState.setTask] at h2; exact h2),
      fun u hu => if h : u = w then by simp [phase', h]; omega else by simp [phase', h]; exact hSt.phase_le u hu,
      fun u hu => ?_, fun j ts' hj hAt' hNd => ?_,
      fun row col hCell => by rw [hSh1Eq]; exact hForm' row col hCell, hSM', hBM'⟩
    · by_cases huW : u = w
      · subst huW; simp only [phase', ↓reduceIte]
        exact ⟨.returnOk (.seq (ps.stageStmts s ++ ps.sigStmt s :: ps.stagesFrom (s + 1)) e' :: kWrap),
          by rw [← hTidEqW]; simp [ConcState.setTask, List.getElem?_set_self hTidLt],
          .inStageRet (kInner := []) hs hEnvB hWrapK (fun _ h => h) (fun _ h => by cases h)⟩
      · simp only [phase', huW, ↓reduceIte]
        obtain ⟨ts, hAt, hRP⟩ := hSt.root_phase u hu
        exact ⟨ts, by simp [ConcState.setTask, List.getElem?_set_ne (by omega : tid.id ≠ 1 + u), hAt], hRP⟩
    · have hJLt : j < cs.tasks.length := by have := (List.getElem?_eq_some_iff.mp hAt').1; simp [ConcState.setTask] at this; exact this
      have hAtOld : cs.tasks[j]? = some ts' := by
        rw [← noFailStep_other_task (.step_check_pass hA (by rwa [hCondC]) hTr) (by omega) hJLt]; exact hAt'
      have hOwnNeW : owner ⟨j⟩ ≠ w := fun hEq => hNd (by rw [hDescDone j hj hJLt hEq, Option.some.injEq] at hAtOld; exact hAtOld.symm)
      simp only [phase', hOwnNeW, ↓reduceIte]; exact hSt.desc_stage j ts' hj hAtOld hNd
  | _ => simp [hAt0, PipeSemSpec.waitStmt] at *

private theorem atSig_root_step {opEnv : OpEnv} {ps : PipeSemSpec} {N₀ w s : Nat}
    {owner : TaskId → Nat} {ao : AllocId → Nat} {phase : Nat → Nat}
    {tid : TaskId} {isPar : Bool} {cs cs' : ConcState} {envBody : Env} {kWrap : List KontFrame}
    (hSp : WorkerSpawnInv (1 + ps.m) owner cs)
    (hSt : WorkerStageInv ps opEnv.exprFns N₀ owner ao phase cs)
    (hwLt : w < ps.m) (hs : s < ps.S) (hTidEqW : tid.id = 1 + w) (hOwnW : owner tid = w)
    (hPhEq : phase w = 2 * s + 1) (hEnvB : StageEnvOk ps opEnv.exprFns w envBody) (hWrapK : OnlyCleanupKont kWrap)
    (hAt0 : cs.tasks[tid.id]? = some (.running (ps.sigStmt s) envBody (.seq (ps.stagesFrom (s + 1)) envBody :: kWrap)))
    (hStep : NoFailStep opEnv tid isPar cs cs') :
    ∃ phase',
      WorkerStageInv ps opEnv.exprFns N₀
        (updateOwner owner tid cs.tasks.length cs'.tasks.length)
        (updateAllocOwner ao w cs.shared.heap.allocs.length cs'.shared.heap.allocs.length)
        phase' cs' ∧
      PhaseStepRel ps owner tid cs phase phase' := by
  have hTidLt : tid.id < cs.tasks.length := noFailStep_tid_lt hStep
  have hDescDone := workerSpawnInv_all_descendants_done_of_no_join hSp hSt.root_own fun ts hA ch e hm => by
    rw [← hTidEqW, hAt0, Option.some.injEq] at hA; subst hA
    rcases List.mem_cons.mp hm with h1 | h2
    · cases h1
    · exact onlyCleanupKont_no_join hWrapK ch e h2
  cases hStep with
  | @step_check_pass _ _ e' k' cond v sh₁ hA hEv hTr =>
    rw [hA, Option.some.injEq] at hAt0
    have hCondEq : .check cond = ps.sigStmt s := (TaskStatus.running.inj hAt0).1
    have hEqE : e' = envBody := (TaskStatus.running.inj hAt0).2.1
    have hEqK : k' = .seq (ps.stagesFrom (s + 1)) envBody :: kWrap := (TaskStatus.running.inj hAt0).2.2
    subst hEqE hEqK
    have hCondC : cond = (match ps.sigStmt s with | .check c => c | _ => .const 0) := by rw [← hCondEq]
    rw [hCondC] at hEv
    obtain ⟨hSLast, hSNotLast⟩ := eval_sigStmt_ok hs hwLt hEnvB hEv
    have hSh1Eq : sh₁ = { cs.shared with sems :=
        (if s + 1 = ps.S then ((cs.shared.sems.add ⟨.alloc ps.semId, [(s : Int), (w : Int)]⟩ 1).add ⟨.alloc ps.semId, [(ps.S : Int), (w : Int)]⟩ 1)
        else (cs.shared.sems.add ⟨.alloc ps.semId, [(s : Int), (w : Int)]⟩ 1)) } := by
      by_cases hL : s + 1 = ps.S
      · simp only [hL, ↓reduceIte]; exact hSLast hL
      · simp only [hL, ↓reduceIte]; exact hSNotLast hL
    obtain ⟨hForm', hSM', hBM'⟩ := semFormula_after_sig hwLt hs hPhEq hSt.sems_formula hSt.stage_mono hSt.bp_mono
    let phase' : Nat → Nat := fun u => if u = w then 2 * s + 2 else phase u
    have hAoEq : updateAllocOwner ao w cs.shared.heap.allocs.length sh₁.heap.allocs.length = ao := by
      funext id; simp only [updateAllocOwner, hSh1Eq,
        show ¬ (cs.shared.heap.allocs.length ≤ id.id ∧ id.id < cs.shared.heap.allocs.length) by omega, ↓reduceIte]
    have hOwnEq : ∀ ts, updateOwner owner tid cs.tasks.length (cs.setTask tid ts).tasks.length = owner := fun ts => by
      funext t; simp only [updateOwner, ConcState.setTask, List.length_set,
        show ¬ (cs.tasks.length ≤ t.id ∧ t.id < cs.tasks.length) by omega, ↓reduceIte]
    refine ⟨phase', ?_, ?_⟩
    swap
    · have hRel := PhaseStepRel.sig (ps := ps) (owner := owner) (tid := tid) (cs := cs) (phase := phase)
        hs (hOwnW.symm ▸ hTidEqW) (hOwnW.symm ▸ hPhEq) (hCondEq ▸ hA) (hOwnW.symm ▸ hDescDone)
      simpa [phase', hOwnW] using hRel
    rw [hOwnEq _, hAoEq]
    refine ⟨hSt.sem_id_eq, by rw [hSh1Eq]; exact hSt.n0_le, hSt.root_own,
      fun j h1 h2 => hSt.owner_lt_m j h1 (by simp [ConcState.setTask] at h2; exact h2),
      fun u hu => if h : u = w then by simp [phase', h]; omega else by simp [phase', h]; exact hSt.phase_le u hu,
      fun u hu => ?_, fun j ts' hj hAt' hNd => ?_,
      fun row col hCell => by rw [hSh1Eq]; exact hForm' row col hCell, hSM', hBM'⟩
    · by_cases huW : u = w
      · subst huW; simp only [phase', ↓reduceIte]
        refine ⟨.returnOk (.seq (ps.stagesFrom (s + 1)) e' :: kWrap),
          by rw [← hTidEqW]; simp [ConcState.setTask, List.getElem?_set_self hTidLt], ?_⟩
        by_cases hLast : s + 1 = ps.S
        · rw [hLast, ps.stagesFrom_end, show 2 * s + 2 = 2 * ps.S by omega]; exact .afterStagesSeq hWrapK
        · rw [show 2 * s + 2 = 2 * (s + 1) by omega]; exact .beforeWait (by omega) hEnvB hWrapK
      · simp only [phase', huW, ↓reduceIte]
        obtain ⟨ts, hAt, hRP⟩ := hSt.root_phase u hu
        exact ⟨ts, by simp [ConcState.setTask, List.getElem?_set_ne (by omega : tid.id ≠ 1 + u), hAt], hRP⟩
    · have hJLt : j < cs.tasks.length := by have := (List.getElem?_eq_some_iff.mp hAt').1; simp [ConcState.setTask] at this; exact this
      have hAtOld : cs.tasks[j]? = some ts' := by
        rw [← noFailStep_other_task (.step_check_pass hA (by rwa [hCondC]) hTr) (by omega) hJLt]; exact hAt'
      have hOwnNeW : owner ⟨j⟩ ≠ w := fun hEq => hNd (by rw [hDescDone j hj hJLt hEq, Option.some.injEq] at hAtOld; exact hAtOld.symm)
      simp only [phase', hOwnNeW, ↓reduceIte]; exact hSt.desc_stage j ts' hj hAtOld hNd
  | _ => simp [hAt0, PipeSemSpec.sigStmt] at *

/-- Step preservation for `WorkerStageInv` under any non-root `NoFailStep`. -/
theorem noFailStep_preserves_workerStageInv {opEnv : OpEnv} {ps : PipeSemSpec} {N₀ : Nat}
    {owner : TaskId → Nat} {ao : AllocId → Nat} {phase : Nat → Nat}
    {tid : TaskId} {isPar : Bool} {cs cs' : ConcState}
    (hInv : ConcStepInv cs) (hSp : WorkerSpawnInv (1 + ps.m) owner cs)
    (hSt : WorkerStageInv ps opEnv.exprFns N₀ owner ao phase cs)
    (hStep : NoFailStep opEnv tid isPar cs cs') (hNe0 : tid ≠ ⟨0⟩) :
    ∃ phase',
      WorkerStageInv ps opEnv.exprFns N₀
        (updateOwner owner tid cs.tasks.length cs'.tasks.length)
        (updateAllocOwner ao (owner tid) cs.shared.heap.allocs.length cs'.shared.heap.allocs.length)
        phase' cs' ∧
      PhaseStepRel ps owner tid cs phase phase' := by
  have hTidLt : tid.id < cs.tasks.length := noFailStep_tid_lt hStep
  have hTidPos : 1 ≤ tid.id := by have : tid.id ≠ 0 := fun h => hNe0 (by cases tid; simp_all); omega
  have hLen := noFailStep_lengths hInv.wf hStep
  set owner' := updateOwner owner tid cs.tasks.length cs'.tasks.length
  set ao' := updateAllocOwner ao (owner tid) cs.shared.heap.allocs.length cs'.shared.heap.allocs.length
  set w := owner tid
  have hwLt : w < ps.m := by
    have := hSt.owner_lt_m tid.id hTidPos hTidLt; rwa [show TaskId.mk tid.id = tid by cases tid; rfl] at this
  have hRootOwn' : ∀ u, u < ps.m → owner' ⟨1 + u⟩ = u := fun u hu => by
    have hLt : 1 + u < cs.tasks.length := Nat.lt_of_lt_of_le (by omega) hSp.t0_le
    simp only [owner', updateOwner, show ¬ (cs.tasks.length ≤ 1 + u ∧ 1 + u < cs'.tasks.length) by omega, ↓reduceIte]
    exact hSt.root_own u hu
  have hOwnerLtM' : ∀ j, 1 ≤ j → j < cs'.tasks.length → owner' ⟨j⟩ < ps.m := fun j hj hJLt => by
    unfold owner' updateOwner
    by_cases hOld : j < cs.tasks.length
    · simp only [show ¬ (cs.tasks.length ≤ j ∧ j < cs'.tasks.length) by omega, ↓reduceIte]; exact hSt.owner_lt_m j hj hOld
    · simp only [show cs.tasks.length ≤ j ∧ j < cs'.tasks.length from ⟨by omega, hJLt⟩, and_self, ↓reduceIte]; exact hwLt
  have hOldAo : ∀ id : AllocId, id.id < cs.shared.heap.allocs.length → ao' id = ao id := fun id hLt => by
    simp only [ao', updateAllocOwner, show ¬ (cs.shared.heap.allocs.length ≤ id.id ∧ id.id < cs'.shared.heap.allocs.length) by omega, ↓reduceIte]
  have hOtherRoot : ∀ u, u < ps.m → 1 + u ≠ tid.id →
      ∃ ts, cs'.tasks[1 + u]? = some ts ∧ WorkerRootPhase ps opEnv.exprFns N₀ u ao' (phase u) ts := by
    intro u hu hNe; obtain ⟨ts, hAt, hRP⟩ := hSt.root_phase u hu
    have hLt := (List.getElem?_eq_some_iff.mp hAt).1
    exact ⟨ts, (noFailStep_other_task hStep hNe hLt).trans hAt,
      workerRootPhase_mono_agree (hInv.tasks_bound ts (List.mem_of_getElem? hAt)) hOldAo hRP⟩
  -- Case 1: Descendant task `tid.id ≥ 1 + ps.m`.
  by_cases hDesc : 1 + ps.m ≤ tid.id
  · obtain ⟨ts0, hAt0⟩ : ∃ ts0, cs.tasks[tid.id]? = some ts0 := ⟨_, List.getElem?_eq_getElem hTidLt⟩
    have hNotDone0 : ts0 ≠ .done 0 := fun hD => noFailStep_tid_not_done hStep 0 (hD ▸ hAt0)
    obtain ⟨s, hs, hPhW, hOS0, hSub0⟩ := hSt.desc_stage tid.id ts0 hDesc hAt0 hNotDone0
    have hOwnEq : owner ⟨tid.id⟩ = w := by cases tid; rfl
    rw [hOwnEq] at hPhW hOS0
    obtain ⟨hSelfOS, hNewOS⟩ := noFailStep_preserves_taskOnlySemVars hInv hSt.n0_le hAt0 hOS0 hStep
    obtain ⟨hSelfSub, hNewSub⟩ := noFailStep_preserves_taskSubOf hAt0 hSub0 hStep
    have hSemsUnch : ∀ p : BufPtr, p.backing = .alloc ps.semId → cs'.shared.sems p = cs.shared.sems p := fun p hp =>
      noFailStep_sems_unchanged_of_onlySem hInv hAt0 (fun _ _ _ h => by subst h; exact hOS0.1) hStep p ps.semId hp (by have := hSt.sem_id_eq; omega)
    refine ⟨phase, ⟨hSt.sem_id_eq, Nat.le_trans hSt.n0_le hLen.1, hRootOwn', hOwnerLtM', hSt.phase_le,
      fun u hu => hOtherRoot u hu (by omega), fun j ts' hj hAt' hNd => ?_,
      fun row col hCell => (hSemsUnch _ rfl).trans (hSt.sems_formula row col hCell),
      hSt.stage_mono, hSt.bp_mono⟩, .unchanged
        (fun s' env k _ hAtW hLk => by rw [hAtW, Option.some.injEq] at hAt0; subst ts0; exact not_onlySemVars_waitStmt hSt.sem_id_eq hLk hOS0.1)
        (fun s' env k _ hAtS hLk => by rw [hAtS, Option.some.injEq] at hAt0; subst ts0; exact not_onlySemVars_sigStmt hSt.sem_id_eq hLk hOS0.1)⟩
    by_cases hjEq : j = tid.id
    · subst hjEq
      have hOwnJ : owner' ⟨tid.id⟩ = w := by
        simp only [owner', updateOwner, show ¬ (cs.tasks.length ≤ tid.id ∧ tid.id < cs'.tasks.length) by omega, ↓reduceIte]; exact hOwnEq
      rw [hOwnJ]; exact ⟨s, hs, hPhW, hSelfOS ts' hAt', hSelfSub ts' hAt'⟩
    · by_cases hOld : j < cs.tasks.length
      · have hOwnJ : owner' ⟨j⟩ = owner ⟨j⟩ := by
          simp only [owner', updateOwner, show ¬ (cs.tasks.length ≤ j ∧ j < cs'.tasks.length) by omega, ↓reduceIte]
        rw [hOwnJ]
        have hAtOld : cs.tasks[j]? = some ts' := by rw [← noFailStep_other_task hStep hjEq hOld]; exact hAt'
        obtain ⟨s', hs', hPh', hOS', hSub'⟩ := hSt.desc_stage j ts' hj hAtOld hNd
        exact ⟨s', hs', hPh', taskOnlySemVars_mono_agree (hInv.tasks_bound ts' (List.mem_of_getElem? hAtOld)) hOldAo hOS', hSub'⟩
      · have hJLt := (List.getElem?_eq_some_iff.mp hAt').1
        have hOwnJ : owner' ⟨j⟩ = w := by
          simp only [owner', updateOwner, show cs.tasks.length ≤ j ∧ j < cs'.tasks.length from ⟨by omega, hJLt⟩, and_self, ↓reduceIte]; rfl
        rw [hOwnJ]; exact ⟨s, hs, hPhW, hNewOS j ts' (by omega) hAt', hNewSub j ts' (by omega) hAt'⟩
  -- Case 2: Root task `tid = ⟨1 + w⟩`.
  · have hTidEqW : tid.id = 1 + w := by
      have hEq := hSt.root_own (tid.id - 1) (by omega)
      have hId : TaskId.mk (1 + (tid.id - 1)) = tid := by cases tid; dsimp only at *; congr 1; omega
      rw [hId] at hEq; omega
    obtain ⟨ts0, hAt0, hRP0⟩ := hSt.root_phase w hwLt
    rw [← hTidEqW] at hAt0
    have hSamePhase :
        (∀ s env k, s < ps.S → cs.tasks[tid.id]? = some (.running (ps.waitStmt s) env k) →
          env.lookupBuf ps.semSym = some (mkSemBuf ps.semId ps.S ps.colMaxVal) → False) →
        (∀ s env k, s < ps.S → cs.tasks[tid.id]? = some (.running (ps.sigStmt s) env k) →
          env.lookupBuf ps.semSym = some (mkSemBuf ps.semId ps.S ps.colMaxVal) → False) →
        (∀ p : BufPtr, p.backing = .alloc ps.semId → cs'.shared.sems p = cs.shared.sems p) →
        (∀ ts', cs'.tasks[tid.id]? = some ts' → WorkerRootPhase ps opEnv.exprFns N₀ w ao' (phase w) ts') →
        (∀ j ts', cs.tasks.length ≤ j → cs'.tasks[j]? = some ts' →
          ∃ s < ps.S, phase w = 2 * s + 1 ∧ TaskOnlySemVars N₀ w ao' ts' ∧ TaskSubOf (ps.stageStmts s) ts') →
        ∃ phase', WorkerStageInv ps opEnv.exprFns N₀ owner' ao' phase' cs' ∧
          PhaseStepRel ps owner tid cs phase phase' := by
      intro hNW hNS hSU hRP' hNewD
      refine ⟨phase, ⟨hSt.sem_id_eq, Nat.le_trans hSt.n0_le hLen.1, hRootOwn', hOwnerLtM', hSt.phase_le,
        fun u hu => by
          by_cases huW : u = w
          · subst huW
            obtain ⟨ts', hAt'⟩ : ∃ ts', cs'.tasks[tid.id]? = some ts' := ⟨_, List.getElem?_eq_getElem (by omega)⟩
            exact ⟨ts', hTidEqW ▸ hAt', hRP' ts' hAt'⟩
          · exact hOtherRoot u hu (by omega),
        fun j ts' hj hAt' hNd => ?_,
        fun row col hCell => (hSU _ rfl).trans (hSt.sems_formula row col hCell),
        hSt.stage_mono, hSt.bp_mono⟩, .unchanged hNW hNS⟩
      by_cases hOld : j < cs.tasks.length
      · have hOwnJ : owner' ⟨j⟩ = owner ⟨j⟩ := by
          simp only [owner', updateOwner, show ¬ (cs.tasks.length ≤ j ∧ j < cs'.tasks.length) by omega, ↓reduceIte]
        rw [hOwnJ]
        have hAtOld : cs.tasks[j]? = some ts' := by rw [← noFailStep_other_task hStep (by omega) hOld]; exact hAt'
        obtain ⟨s', hs', hPh', hOS', hSub'⟩ := hSt.desc_stage j ts' hj hAtOld hNd
        exact ⟨s', hs', hPh', taskOnlySemVars_mono_agree (hInv.tasks_bound ts' (List.mem_of_getElem? hAtOld)) hOldAo hOS', hSub'⟩
      · have hJLt := (List.getElem?_eq_some_iff.mp hAt').1
        have hOwnJ : owner' ⟨j⟩ = w := by
          simp only [owner', updateOwner, show cs.tasks.length ≤ j ∧ j < cs'.tasks.length from ⟨by omega, hJLt⟩, and_self, ↓reduceIte]; rfl
        rw [hOwnJ]; exact hNewD j ts' (by omega) hAt'
    obtain ⟨ph, hPhEq, hRP0⟩ : ∃ ph, phase w = ph ∧ WorkerRootPhase ps opEnv.exprFns N₀ w ao ph ts0 :=
      ⟨phase w, rfl, hRP0⟩
    cases hRP0 with
    | wrapper hWrapS hEnvW hWrapK =>
      obtain ⟨hSU, hLenT, hRP'⟩ := wrapper_root_step hInv hAt0 hWrapS hEnvW hWrapK hStep
      exact hSamePhase
        (fun s' _ _ _ hAtW _ => by rw [hAtW, Option.some.injEq] at hAt0; cases hAt0; cases hWrapS)
        (fun s' _ _ _ hAtS _ => by rw [hAtS, Option.some.injEq] at hAt0; cases hAt0; cases hWrapS)
        hSU (by rw [hPhEq]; exact hRP') (fun j _ hGe hAt' => by have := (List.getElem?_eq_some_iff.mp hAt').1; omega)
    | @beforeWait s envBody kWrap hs hEnvB hWrapK =>
      rw [ps.stagesFrom_eq_cons hs] at hAt0
      cases hStep with
      | ret_seq_cons hA =>
        rw [hA, Option.some.injEq] at hAt0; cases hAt0
        exact hSamePhase
          (fun _ _ _ _ hAtW _ => by rw [hA] at hAtW; cases hAtW)
          (fun _ _ _ _ hAtS _ => by rw [hA] at hAtS; cases hAtS)
          (fun _ _ => rfl) (fun ts' hAt' => by
          simp only [ConcState.setTask, List.getElem?_set_self hTidLt, Option.some.injEq] at hAt'; subst hAt'
          rw [hPhEq]; exact .atWait hs hEnvB hWrapK)
          (fun j _ hGe hAt' => by have := (List.getElem?_eq_some_iff.mp hAt').1; simp [ConcState.setTask] at this; omega)
      | _ => simp [hAt0] at *
    | @atWait s envBody kWrap hs hEnvB hWrapK =>
      exact atWait_root_step hSp hSt hwLt hs hTidEqW rfl hPhEq hEnvB hWrapK hAt0 hStep
    | @inStageRun s curStmt curEnv envBody kInner kWrap restBody hs hEnvB hWrapK hRest hOS hSub hKI =>
      obtain ⟨hSU, hSelfRP, hNewDesc⟩ := inner_stage_running_step hInv hSt.n0_le hSt.sem_id_eq hs hEnvB hWrapK hRest hAt0 hOS hSub hKI hStep
      exact hSamePhase
        (fun s' _ _ _ hAtW hLk => by rw [hAtW, Option.some.injEq] at hAt0; cases hAt0; exact not_onlySemVars_waitStmt hSt.sem_id_eq hLk hOS)
        (fun s' _ _ _ hAtS hLk => by rw [hAtS, Option.some.injEq] at hAt0; cases hAt0; exact not_onlySemVars_sigStmt hSt.sem_id_eq hLk hOS)
        hSU (by rw [hPhEq]; exact hSelfRP) (fun j ts' hGe hAt' => let ⟨h1, h2⟩ := hNewDesc j ts' hGe hAt'; ⟨s, hs, hPhEq, h1, h2⟩)
    | @inStageRet s envBody kInner kWrap restBody hs hEnvB hWrapK hRest hKI =>
      obtain ⟨hSU, hSelfRP, hNewDesc⟩ := inner_stage_return_step hs hEnvB hWrapK hRest hAt0 hKI hStep
      exact hSamePhase
        (fun _ _ _ _ hAtW _ => by rw [hAtW] at hAt0; cases hAt0)
        (fun _ _ _ _ hAtS _ => by rw [hAtS] at hAt0; cases hAt0)
        hSU (by rw [hPhEq]; exact hSelfRP) (fun j ts' hGe hAt' => let ⟨h1, h2⟩ := hNewDesc j ts' hGe hAt'; ⟨s, hs, hPhEq, h1, h2⟩)
    | @atSig s envBody kWrap hs hEnvB hWrapK =>
      exact atSig_root_step hSp hSt hwLt hs hTidEqW rfl hPhEq hEnvB hWrapK hAt0 hStep
    | @afterStagesSeq envBody kWrap hWrapK =>
      cases hStep with
      | ret_seq_nil hA =>
        rw [hA, Option.some.injEq] at hAt0; cases hAt0
        exact hSamePhase
          (fun _ _ _ _ hAtW _ => by rw [hA] at hAtW; cases hAtW)
          (fun _ _ _ _ hAtS _ => by rw [hA] at hAtS; cases hAtS)
          (fun _ _ => rfl) (fun ts' hAt' => by
          simp only [ConcState.setTask, List.getElem?_set_self hTidLt, Option.some.injEq] at hAt'; subst hAt'
          rw [hPhEq]; exact .afterStagesWrap hWrapK)
          (fun j _ hGe hAt' => by have := (List.getElem?_eq_some_iff.mp hAt').1; simp [ConcState.setTask] at this; omega)
      | _ => simp [hAt0] at *
    | @afterStagesWrap kWrap hWrapK =>
      cases kWrap with
      | nil =>
        cases hStep with
        | ret_done hA =>
          rw [hA, Option.some.injEq] at hAt0; cases hAt0
          exact hSamePhase
            (fun _ _ _ _ hAtW _ => by rw [hA] at hAtW; cases hAtW)
            (fun _ _ _ _ hAtS _ => by rw [hA] at hAtS; cases hAtS)
            (fun _ _ => rfl) (fun ts' hAt' => by
            simp only [ConcState.setTask, List.getElem?_set_self hTidLt, Option.some.injEq] at hAt'; subst hAt'
            rw [hPhEq]; exact .finished)
            (fun j _ hGe hAt' => by have := (List.getElem?_eq_some_iff.mp hAt').1; simp [ConcState.setTask] at this; omega)
        | _ => simp [hAt0] at *
      | cons f0 kRest =>
        have hkR : OnlyCleanupKont kRest := fun f hf => hWrapK f (List.mem_cons_of_mem _ hf)
        rcases hWrapK f0 List.mem_cons_self with ⟨e0, rfl⟩ | ⟨id0, e0, rfl⟩
        · cases hStep with
          | ret_restoreEnv hA =>
            rw [hA, Option.some.injEq] at hAt0; cases hAt0
            exact hSamePhase
              (fun _ _ _ _ hAtW _ => by rw [hA] at hAtW; cases hAtW)
              (fun _ _ _ _ hAtS _ => by rw [hA] at hAtS; cases hAtS)
              (fun _ _ => rfl) (fun ts' hAt' => by
              simp only [ConcState.setTask, List.getElem?_set_self hTidLt, Option.some.injEq] at hAt'; subst hAt'
              rw [hPhEq]; exact .afterStagesWrap hkR)
              (fun j _ hGe hAt' => by have := (List.getElem?_eq_some_iff.mp hAt').1; simp [ConcState.setTask] at this; omega)
          | _ => simp [hAt0] at *
        · cases hStep with
          | ret_freeOnExit hA =>
            rw [hA, Option.some.injEq] at hAt0; cases hAt0
            exact hSamePhase
              (fun _ _ _ _ hAtW _ => by rw [hA] at hAtW; cases hAtW)
              (fun _ _ _ _ hAtS _ => by rw [hA] at hAtS; cases hAtS)
              (fun _ _ => rfl) (fun ts' hAt' => by
              simp only [ConcState.freeOnShared, ConcState.setTask, List.getElem?_set_self hTidLt, Option.some.injEq] at hAt'; subst hAt'
              rw [hPhEq]; exact .afterStagesWrap hkR)
              (fun j _ hGe hAt' => by have := (List.getElem?_eq_some_iff.mp hAt').1; simp [ConcState.freeOnShared, ConcState.setTask] at this; omega)
          | _ => simp [hAt0] at *
    | finished =>
      exact False.elim (noFailStep_tid_not_done hStep 0 hAt0)

theorem traceOwned_preserves_workerStageInv {opEnv : OpEnv} {ps : PipeSemSpec} {N₀ : Nat}
    {owner ownerFin : TaskId → Nat} {ao : AllocId → Nat} {phase : Nat → Nat}
    {steps : List (TaskId × Bool)} {cs₀ cs₁ : ConcState} {keys : List Nat}
    (hInv : ConcStepInv cs₀) (hSp : WorkerSpawnInv (1 + ps.m) owner cs₀)
    (hAl : WorkerAllocInv N₀ owner ao cs₀)
    (hSt : WorkerStageInv ps opEnv.exprFns N₀ owner ao phase cs₀)
    (hNo0 : ∀ p ∈ steps, p.1 ≠ ⟨0⟩)
    (hTr : TraceOwned opEnv owner steps cs₀ cs₁ keys ownerFin) :
    ∃ aoFin phaseFin,
      WorkerAllocInv N₀ ownerFin aoFin cs₁ ∧
      WorkerStageInv ps opEnv.exprFns N₀ ownerFin aoFin phaseFin cs₁ := by
  induction hTr generalizing ao phase with
  | nil _ _ => exact ⟨ao, phase, hAl, hSt⟩
  | cons hStep _ ih =>
    have hNe0 := hNo0 _ List.mem_cons_self
    obtain ⟨phase', hSt', _⟩ := noFailStep_preserves_workerStageInv hInv hSp hSt hStep hNe0
    exact ih (noFailStep_preserves_stepInv hInv hStep)
      (noFailStep_preserves_workerSpawnInv hInv hSp hStep hNe0)
      (noFailStep_preserves_workerAllocInv hInv hAl hStep hNe0) hSt'
      (fun p hp => hNo0 p (List.mem_cons_of_mem _ hp))

theorem workerStageInv_of_enter {ps : PipeSemSpec} {fnEnv : PureExprEnv} {N₀ : Nat}
    {csEnter : ConcState} {bodyOpt : Stmt} {envPre : Env} {lv : Var} {iters : List Int}
    (hSemId : ps.semId.id + 1 = N₀) (hN0 : csEnter.shared.heap.allocs.length = N₀)
    (hTasksLen : csEnter.tasks.length = 1 + ps.m)
    (hWorkers : ∀ w, w < ps.m →
      csEnter.tasks[1 + w]? = some (.running bodyOpt (envPre.set lv (.int (iters.getD w 0))) []))
    (hWrap : OuterWrapperStmt ps.semSym ps.kE (.block (ps.stagesFrom 0)) bodyOpt)
    (hEnvW : ∀ w, w < ps.m → StageEnvOk ps fnEnv w (envPre.set lv (.int (iters.getD w 0))))
    (hSeq0 : SeqSemInv ps.semId ps.S ((ps.m : Int) - 1) 0 csEnter.shared.sems) :
    WorkerStageInv ps fnEnv N₀ (fun t => t.id - 1) (fun _ => 0) (fun _ => 0) csEnter := by
  have hS2 := ps.hS2
  refine
    { sem_id_eq := hSemId, n0_le := by omega
      root_own := fun w _ => by dsimp only; omega
      owner_lt_m := fun j h1 h2 => by dsimp only; omega
      phase_le := fun _ _ => Nat.zero_le _
      root_phase := fun w hw => ⟨_, hWorkers w hw, .wrapper hWrap (hEnvW w hw) (fun _ h => by cases h)⟩
      desc_stage := fun j _ hj hAt _ => by have := (List.getElem?_eq_some_iff.mp hAt).1; omega
      sems_formula := fun row col hCell => ?_
      stage_mono := fun _ _ _ _ _ _ hGe => by omega
      bp_mono := fun _ _ _ _ hGe => by omega }
  unfold semFormula
  rcases hCell with ⟨hr0, hR, hcM1, hcm⟩ | ⟨rfl, hc0, hcm⟩
  · simp only [show 0 ≤ row ∧ row < (ps.S : Int) from ⟨hr0, hR⟩, and_self, ↓reduceIte]
    by_cases hc : 0 ≤ col
    · simp only [show 0 ≤ col ∧ col < (ps.m : Int) from ⟨hc, hcm⟩, and_self, ↓reduceIte]
      have hZ := hSeq0.future_zero row.toNat (by omega) col (by omega) (by omega)
      have hRowCast : (row.toNat : Int) = row := by omega
      rw [hRowCast] at hZ; simp [hZ]
    · have hColEq : col = -1 := by omega
      subst hColEq
      simp only [show ¬ (0 ≤ (-1 : Int) ∧ (-1 : Int) < (ps.m : Int)) by omega, ↓reduceIte]
      have hSr := hSeq0.stages_ready row.toNat (by omega)
      have hRowCast : (row.toNat : Int) = row := by omega
      rw [hRowCast] at hSr; simpa using hSr
  · simp only [show ¬ (0 ≤ (ps.S : Int) ∧ (ps.S : Int) < (ps.S : Int)) by omega, ↓reduceIte]
    by_cases hc : 0 ≤ col
    · simp only [show 0 ≤ col ∧ col < (ps.m : Int) from ⟨hc, hcm⟩, and_self, ↓reduceIte]
      have hZ := hSeq0.future_zero ps.S le_rfl col (by omega) (by omega)
      simp [hZ, show ¬ (2 * ps.S ≤ 0) by omega]
    · simp only [show ¬ (0 ≤ col ∧ col < (ps.m : Int)) by omega,
        show -(ps.S : Int) ≤ col ∧ col < 0 from ⟨hc0, by omega⟩, and_self, ↓reduceIte]
      have hBp := hSeq0.bp_ready col (by omega) (by omega)
      simpa using hBp

/-! ### Section 5: Consequences of `WorkerStageInv` (`sem_disj` & Stage Causality) -/

/-- Classifies the semaphore pointers of any step under `WorkerStageInv`: either all fresh (`≥ N₀`,
    owned by `w`), or the exact `waitStmt s` / `sigStmt s` pointers on `ps.semId`. -/
theorem workerStageInv_step_sem_cases {opEnv : OpEnv} {ps : PipeSemSpec} {N₀ : Nat}
    {owner : TaskId → Nat} {ao : AllocId → Nat} {phase : Nat → Nat}
    {tid : TaskId} {cs : ConcState} {fp : StepFootprint}
    (hInv : ConcStepInv cs) (hSt : WorkerStageInv ps opEnv.exprFns N₀ owner ao phase cs)
    (hNe0 : tid ≠ ⟨0⟩)
    (hFpSem : ∀ p ∈ fp.semPtrs, ∃ env k cond, cs.tasks[tid.id]? = some (.running (.check cond) env k) ∧
      SyncCheckPtrsRel opEnv.exprFns cs.isTaskDone env cond fp.semPtrs) :
    (∀ p ∈ fp.semPtrs, ∃ id, p.backing = .alloc id ∧ N₀ ≤ id.id ∧ id.id < cs.shared.heap.allocs.length ∧ ao id = owner tid) ∨
    (∃ s < ps.S, phase (owner tid) = 2 * s ∧
      fp.semPtrs = if s = 0 then
          [⟨.alloc ps.semId, [0, (owner tid : Int) - 1]⟩, ⟨.alloc ps.semId, [(ps.S : Int), (owner tid : Int) - (ps.S : Int)]⟩]
        else [⟨.alloc ps.semId, [(s : Int), (owner tid : Int) - 1]⟩]) ∨
    (∃ s < ps.S, phase (owner tid) = 2 * s + 1 ∧
      fp.semPtrs = if s + 1 = ps.S then
          [⟨.alloc ps.semId, [(s : Int), (owner tid : Int)]⟩, ⟨.alloc ps.semId, [(ps.S : Int), (owner tid : Int)]⟩]
        else [⟨.alloc ps.semId, [(s : Int), (owner tid : Int)]⟩]) := by
  by_cases hEmp : fp.semPtrs = []
  · left; rw [hEmp]; intro _ h; cases h
  · obtain ⟨p0, hp0⟩ : ∃ p0, p0 ∈ fp.semPtrs := by
      cases h : fp.semPtrs with | nil => exact absurd h hEmp | cons a _ => exact ⟨a, List.mem_cons_self⟩
    obtain ⟨env, k, cond, hAt, hRel⟩ := hFpSem p0 hp0
    have hTidLt := (List.getElem?_eq_some_iff.mp hAt).1
    have hTidPos : 1 ≤ tid.id := by have : tid.id ≠ 0 := fun h => hNe0 (by cases tid; simp_all); omega
    have hB := hInv.tasks_bound _ (List.mem_of_getElem? hAt)
    have hWf := hInv.wf _ (List.mem_of_getElem? hAt)
    simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hWf
    have hwLt : owner tid < ps.m := by
      have := hSt.owner_lt_m tid.id hTidPos hTidLt; rwa [show TaskId.mk tid.id = tid by cases tid; rfl] at this
    by_cases hDesc : 1 + ps.m ≤ tid.id
    · obtain ⟨_, _, _, hOS, _⟩ := hSt.desc_stage tid.id _ hDesc hAt (by intro h; cases h)
      have hOwnEq : owner ⟨tid.id⟩ = owner tid := by cases tid; rfl
      rw [hOwnEq] at hOS
      exact Or.inl (checkOnlySemVars_ptrs_fresh hWf.1 hB.1 hOS.1 hRel)
    · have hTidEqW : tid.id = 1 + owner tid := by
        have hEq := hSt.root_own (tid.id - 1) (by omega)
        have hId : TaskId.mk (1 + (tid.id - 1)) = tid := by cases tid; dsimp only at *; congr 1; omega
        rw [hId] at hEq; omega
      obtain ⟨ts0, hAt0, hRP⟩ := hSt.root_phase (owner tid) hwLt
      rw [← hTidEqW, hAt, Option.some.injEq] at hAt0
      obtain ⟨ph, ts', hPhEq, hTsEq, hRP⟩ : ∃ ph ts', phase (owner tid) = ph ∧
          TaskStatus.running (.check cond) env k = ts' ∧
          WorkerRootPhase ps opEnv.exprFns N₀ (owner tid) ao ph ts' :=
        ⟨phase (owner tid), ts0, rfl, hAt0, hRP⟩
      cases hRP with
      | wrapper hW _ _ =>
        have hS := (TaskStatus.running.inj hTsEq).1
        rw [← hS] at hW; cases hW
      | @atWait s _ _ hs hEnvB _ =>
        right; left
        have hCondEq : cond = (match ps.waitStmt s with | .check c => c | _ => .const 0) := by
          have h1 : Stmt.check cond = ps.waitStmt s := (TaskStatus.running.inj hTsEq).1
          rw [← h1]
        have hEnvEq : env = _ := (TaskStatus.running.inj hTsEq).2.1
        rw [hEnvEq] at hRel
        exact ⟨s, hs, hPhEq, waitStmt_ptrs hs hwLt hEnvB (hCondEq ▸ hRel)⟩
      | @inStageRun s _ _ _ _ _ _ _ _ _ _ hOS _ _ =>
        rcases TaskStatus.running.inj hTsEq with ⟨hS, hE, _⟩
        rw [← hS, ← hE] at hOS
        exact Or.inl (checkOnlySemVars_ptrs_fresh hWf.1 hB.1 hOS hRel)
      | @atSig s _ _ hs hEnvB _ =>
        right; right
        have hCondEq : cond = (match ps.sigStmt s with | .check c => c | _ => .const 0) := by
          have h1 : Stmt.check cond = ps.sigStmt s := (TaskStatus.running.inj hTsEq).1
          rw [← h1]
        have hEnvEq : env = _ := (TaskStatus.running.inj hTsEq).2.1
        rw [hEnvEq] at hRel
        exact ⟨s, hs, hPhEq, sigStmt_ptrs hs hwLt hEnvB (hCondEq ▸ hRel)⟩
      | beforeWait _ _ _ | inStageRet _ _ _ _ _ | afterStagesSeq _ | afterStagesWrap _ | finished => cases hTsEq

/-- Automatic semaphore disjointness for ANY adjacent inversion `(w₁ > w₂)` under `WorkerStageInv`! -/
theorem workerStageInv_sem_disj {opEnv : OpEnv} {ps : PipeSemSpec} {N₀ : Nat}
    {ownerA : TaskId → Nat} {aoA : AllocId → Nat} {phaseA : Nat → Nat}
    {tid₁ tid₂ : TaskId} {isPar₁ isPar₂ : Bool} {csA csB csC : ConcState}
    {fp₁ fp₂ : StepFootprint}
    (hInvA : ConcStepInv csA) (hSpA : WorkerSpawnInv (1 + ps.m) ownerA csA)
    (hStA : WorkerStageInv ps opEnv.exprFns N₀ ownerA aoA phaseA csA)
    (hT1Ne0 : tid₁ ≠ ⟨0⟩) (hT2Ne0 : tid₂ ≠ ⟨0⟩)
    (hStep1 : NoFailStep opEnv tid₁ isPar₁ csA csB)
    (hStep2 : NoFailStep opEnv tid₂ isPar₂ csB csC)
    (hGt : ownerA tid₁ > updateOwner ownerA tid₁ csA.tasks.length csB.tasks.length tid₂)
    (hFp1 : ∀ p ∈ fp₁.semPtrs, ∃ env k cond, csA.tasks[tid₁.id]? = some (.running (.check cond) env k) ∧
      SyncCheckPtrsRel opEnv.exprFns csA.isTaskDone env cond fp₁.semPtrs)
    (hFp2 : ∀ p ∈ fp₂.semPtrs, ∃ env k cond, csB.tasks[tid₂.id]? = some (.running (.check cond) env k) ∧
      SyncCheckPtrsRel opEnv.exprFns csB.isTaskDone env cond fp₂.semPtrs) :
    ∀ p ∈ fp₁.semPtrs, p ∉ fp₂.semPtrs := by
  have hInvB := noFailStep_preserves_stepInv hInvA hStep1
  obtain ⟨phaseB, hStB, hPhRel⟩ := noFailStep_preserves_workerStageInv hInvA hSpA hStA hStep1 hT1Ne0
  have hPhSelf := hPhRel.self_le
  set w₁ := ownerA tid₁
  set ownerB := updateOwner ownerA tid₁ csA.tasks.length csB.tasks.length
  set w₂ := ownerB tid₂
  have hT1Lt := noFailStep_tid_lt hStep1
  have hT2LtB := noFailStep_tid_lt hStep2
  have hT1Pos : 1 ≤ tid₁.id := by have : tid₁.id ≠ 0 := fun h => hT1Ne0 (by cases tid₁; simp_all); omega
  have hT2Pos : 1 ≤ tid₂.id := by have : tid₂.id ≠ 0 := fun h => hT2Ne0 (by cases tid₂; simp_all); omega
  have hw1Lt : w₁ < ps.m := by
    have := hStA.owner_lt_m tid₁.id hT1Pos hT1Lt; rwa [show TaskId.mk tid₁.id = tid₁ by cases tid₁; rfl] at this
  have hSemLt := hStA.sem_id_eq
  have hC1 := workerStageInv_step_sem_cases hInvA hStA hT1Ne0 hFp1
  have hC2 := workerStageInv_step_sem_cases hInvB hStB hT2Ne0 hFp2
  have hFreshNeSem : ∀ {p : BufPtr} {id : AllocId}, p.backing = .alloc id → N₀ ≤ id.id →
      p.backing ≠ .alloc ps.semId := fun hBk hGe hEq => by rw [hBk, BufBacking.alloc.injEq] at hEq; have := congrArg AllocId.id hEq; omega
  have hFreshDisj : ∀ {ps1 ps2 : List BufPtr},
      (∀ p ∈ ps1, ∃ id, p.backing = .alloc id ∧ N₀ ≤ id.id) →
      (∀ p ∈ ps2, p.backing = .alloc ps.semId) → ∀ p ∈ ps1, p ∉ ps2 := fun h1 h2 p hp1 hp2 =>
    let ⟨_, hBk, hGe⟩ := h1 p hp1; hFreshNeSem hBk hGe (h2 p hp2)
  have hSemList : ∀ {c : Prop} [Decidable c] {a b d : BufPtr},
      a.backing = .alloc ps.semId → b.backing = .alloc ps.semId → d.backing = .alloc ps.semId →
      ∀ p ∈ (if c then [a, b] else [d]), p.backing = .alloc ps.semId := by
    intro c _ a b d ha hb hd p hp
    split at hp <;> simp only [List.mem_cons, List.not_mem_nil, or_false] at hp
    · rcases hp with rfl | rfl <;> assumption
    · subst hp; exact hd
  rcases hC1 with hF1 | ⟨s₁, hs1, hPh1, hEq1⟩ | ⟨s₁, hs1, hPh1, hEq1⟩
  · rcases hC2 with hF2 | ⟨_, _, _, hEq2⟩ | ⟨_, _, _, hEq2⟩
    · exact sem_disj_of_fresh_ptrs (by omega) hF1 (fun p hp => let ⟨id, h1, h2, _, h3⟩ := hF2 p hp; ⟨id, h1, h2, h3⟩)
    · exact hFreshDisj (fun p hp => let ⟨id, h1, h2, _⟩ := hF1 p hp; ⟨id, h1, h2⟩) (by rw [hEq2]; exact hSemList rfl rfl rfl)
    · exact hFreshDisj (fun p hp => let ⟨id, h1, h2, _⟩ := hF1 p hp; ⟨id, h1, h2⟩) (by rw [hEq2]; exact hSemList rfl rfl rfl)
  · have hPh1B : 2 * s₁ + 1 ≤ phaseB w₁ := by
      obtain ⟨p0, hp0⟩ : ∃ p0, p0 ∈ fp₁.semPtrs := by rw [hEq1]; split <;> exact ⟨_, List.mem_cons_self⟩
      obtain ⟨env1, k1, cond1, hAt1, _⟩ := hFp1 p0 hp0
      have hAtB1 : csB.tasks[tid₁.id]? = some (.returnOk k1) := by
        cases hStep1 with
        | step_check_pass hA _ _ =>
          rw [hA, Option.some.injEq] at hAt1; cases hAt1; simp [ConcState.setTask, List.getElem?_set_self hT1Lt]
        | _ => simp [hAt1] at *
      have hTid1W : tid₁.id = 1 + w₁ := by
        by_contra hNe
        have hGe : 1 + ps.m ≤ tid₁.id := by
          by_contra hLt
          have hU := hStA.root_own (tid₁.id - 1) (by omega)
          have hId : TaskId.mk (1 + (tid₁.id - 1)) = tid₁ := by cases tid₁; dsimp only at *; congr 1; omega
          rw [hId] at hU; omega
        obtain ⟨_, _, hOdd, _, _⟩ := hStA.desc_stage tid₁.id _ hGe hAt1 (by intro h; cases h)
        rw [show ownerA ⟨tid₁.id⟩ = w₁ by cases tid₁; rfl, hPh1] at hOdd; omega
      have hSeq1 : ∃ envB kW, k1 = .seq (ps.stageStmts s₁ ++ ps.sigStmt s₁ :: ps.stagesFrom (s₁ + 1)) envB :: kW := by
        obtain ⟨tsA, hAtA, hRPA⟩ := hStA.root_phase w₁ hw1Lt
        rw [← hTid1W, hAt1, Option.some.injEq] at hAtA
        obtain ⟨phA, tsA', hPhA, hTsA, hRPA⟩ : ∃ phA tsA', phaseA w₁ = phA ∧
            TaskStatus.running (.check cond1) env1 k1 = tsA' ∧
            WorkerRootPhase ps opEnv.exprFns N₀ w₁ aoA phA tsA' := ⟨_, tsA, rfl, hAtA, hRPA⟩
        cases hRPA with
        | wrapper hW _ _ => rw [← (TaskStatus.running.inj hTsA).1] at hW; cases hW
        | @atWait s' _ _ _ _ _ =>
          have hEqS : s' = s₁ := by change phaseA w₁ = 2 * s₁ at hPh1; omega
          subst hEqS; exact ⟨_, _, (TaskStatus.running.inj hTsA).2.2⟩
        | inStageRun _ _ _ _ _ _ _ => change phaseA w₁ = 2 * s₁ at hPh1; omega
        | atSig _ _ _ => change phaseA w₁ = 2 * s₁ at hPh1; omega
        | beforeWait _ _ _ | inStageRet _ _ _ _ _ | afterStagesSeq _ | afterStagesWrap _ | finished => cases hTsA
      obtain ⟨envB, kW, rfl⟩ := hSeq1
      obtain ⟨tsB, hAtB, hRPB⟩ := hStB.root_phase w₁ hw1Lt
      rw [← hTid1W, hAtB1, Option.some.injEq] at hAtB
      obtain ⟨phB, tsB', hPhB, hTsB, hRPB⟩ : ∃ phB tsB', phaseB w₁ = phB ∧
          TaskStatus.returnOk (.seq (ps.stageStmts s₁ ++ ps.sigStmt s₁ :: ps.stagesFrom (s₁ + 1)) envB :: kW) = tsB' ∧
          WorkerRootPhase ps opEnv.exprFns N₀ w₁ _ phB tsB' := ⟨_, tsB, rfl, hAtB, hRPB⟩
      cases hRPB with
      | @beforeWait s' _ _ hs' _ _ =>
        have hEqSeq := TaskStatus.returnOk.inj hTsB
        have hPh1' : phaseA w₁ = 2 * s₁ := hPh1
        by_cases hGtS : s₁ < s'
        · omega
        · have hEqS : s' = s₁ := by omega
          subst s'
          have hL : (ps.stageStmts s₁ ++ ps.sigStmt s₁ :: ps.stagesFrom (s₁ + 1)).length = (ps.stagesFrom s₁).length := by
            have := (List.cons.inj hEqSeq).1; exact congrArg List.length (KontFrame.seq.inj this).1
          rw [ps.stagesFrom_eq_cons hs1] at hL; simp at hL
      | inStageRet _ _ _ _ _ => have : phaseA w₁ = 2 * s₁ := hPh1; omega
      | afterStagesSeq _ => have : phaseA w₁ = 2 * s₁ := hPh1; omega
      | afterStagesWrap _ => have : phaseA w₁ = 2 * s₁ := hPh1; omega
      | wrapper _ _ _ | atWait _ _ _ | inStageRun _ _ _ _ _ _ _ | atSig _ _ _ | finished => cases hTsB
    rcases hC2 with hF2 | ⟨s₂, hs2, _, hEq2⟩ | ⟨s₂, hs2, hPh2, hEq2⟩
    · intro p hp1 hp2
      exact hFreshDisj (fun q hq => let ⟨id, h1, h2, _⟩ := hF2 q hq; ⟨id, h1, h2⟩) (by rw [hEq1]; exact hSemList rfl rfl rfl) p hp2 hp1
    · intro p hp1 hp2; rw [hEq1] at hp1; rw [hEq2] at hp2
      split at hp1 <;> split at hp2 <;> simp only [List.mem_cons, List.not_mem_nil, or_false] at hp1 hp2
      · rcases hp1 with rfl | rfl <;> rcases hp2 with h | h <;> simp only [BufPtr.mk.injEq, List.cons.injEq] at h <;> omega
      · rcases hp1 with rfl | rfl <;> simp only [BufPtr.mk.injEq, List.cons.injEq] at hp2 <;> omega
      · subst hp1; rcases hp2 with h | h <;> simp only [BufPtr.mk.injEq, List.cons.injEq] at h <;> omega
      · subst hp1; simp only [BufPtr.mk.injEq, List.cons.injEq] at hp2; omega
    · have hPh2' : phaseB w₂ = 2 * s₂ + 1 := hPh2
      intro p hp1 hp2; rw [hEq1] at hp1; rw [hEq2] at hp2
      split at hp1 <;> split at hp2 <;> simp only [List.mem_cons, List.not_mem_nil, or_false] at hp1 hp2
      · rcases hp1 with rfl | rfl <;> rcases hp2 with h | h <;> simp only [BufPtr.mk.injEq, List.cons.injEq] at h
        · have hSM := hStB.stage_mono w₁ w₂ 0 hGt hw1Lt (by have := ps.hS2; omega) (by omega); omega
        · omega
        · omega
        · have hBM := hStB.bp_mono w₁ w₂ (by omega) hw1Lt (by omega); omega
      · rcases hp1 with rfl | rfl <;> simp only [BufPtr.mk.injEq, List.cons.injEq] at hp2
        · have hSM := hStB.stage_mono w₁ w₂ 0 hGt hw1Lt (by have := ps.hS2; omega) (by omega); omega
        · omega
      · subst hp1; rcases hp2 with h | h <;> simp only [BufPtr.mk.injEq, List.cons.injEq] at h
        · have hEqS : s₁ = s₂ := (by omega)
          have hSM := hStB.stage_mono w₁ w₂ s₁ hGt hw1Lt hs1 hPh1B; omega
        · omega
      · subst hp1; simp only [BufPtr.mk.injEq, List.cons.injEq] at hp2
        have hEqS : s₁ = s₂ := (by omega)
        have hSM := hStB.stage_mono w₁ w₂ s₁ hGt hw1Lt hs1 hPh1B; omega
  · rcases hC2 with hF2 | ⟨s₂, _, _, hEq2⟩ | ⟨s₂, _, _, hEq2⟩
    · intro p hp1 hp2
      exact hFreshDisj (fun q hq => let ⟨id, h1, h2, _⟩ := hF2 q hq; ⟨id, h1, h2⟩) (by rw [hEq1]; exact hSemList rfl rfl rfl) p hp2 hp1
    · intro p hp1 hp2; rw [hEq1] at hp1; rw [hEq2] at hp2
      split at hp1 <;> split at hp2 <;> simp only [List.mem_cons, List.not_mem_nil, or_false] at hp1 hp2
      · rcases hp1 with rfl | rfl <;> rcases hp2 with h | h <;> simp only [BufPtr.mk.injEq, List.cons.injEq] at h <;> omega
      · rcases hp1 with rfl | rfl <;> simp only [BufPtr.mk.injEq, List.cons.injEq] at hp2 <;> omega
      · subst hp1; rcases hp2 with h | h <;> simp only [BufPtr.mk.injEq, List.cons.injEq] at h <;> omega
      · subst hp1; simp only [BufPtr.mk.injEq, List.cons.injEq] at hp2; omega
    · intro p hp1 hp2; rw [hEq1] at hp1; rw [hEq2] at hp2
      split at hp1 <;> split at hp2 <;> simp only [List.mem_cons, List.not_mem_nil, or_false] at hp1 hp2
      · rcases hp1 with rfl | rfl <;> rcases hp2 with h | h <;> simp only [BufPtr.mk.injEq, List.cons.injEq] at h <;> omega
      · rcases hp1 with rfl | rfl <;> simp only [BufPtr.mk.injEq, List.cons.injEq] at hp2 <;> omega
      · subst hp1; rcases hp2 with h | h <;> simp only [BufPtr.mk.injEq, List.cons.injEq] at h <;> omega
      · subst hp1; simp only [BufPtr.mk.injEq, List.cons.injEq] at hp2; omega

/-- Extracts the stage index `s < ps.S` and syntactic parent `u ∈ ps.stageStmts s` of any
    active `.callStmt` or `.copyStmt` executed by a worker under `WorkerStageInv`. -/
theorem workerStageInv_active_rw_stage_single {ps : PipeSemSpec} {fnEnv : PureExprEnv} {N₀ : Nat}
    {owner : TaskId → Nat} {ao : AllocId → Nat} {phase : Nat → Nat}
    {cs : ConcState} {tid : TaskId} {stmt : Stmt} {env : Env} {k : List KontFrame}
    (hSt : WorkerStageInv ps fnEnv N₀ owner ao phase cs) (hNe0 : tid ≠ ⟨0⟩)
    (hAt : cs.tasks[tid.id]? = some (.running stmt env k))
    (hRW : (∃ op ins outs sc a, stmt = .callStmt op ins outs sc a) ∨
           (∃ cid s sx d dx p, stmt = .copyStmt cid s sx d dx p)) :
    ∃ s < ps.S, owner tid < ps.m ∧ phase (owner tid) = 2 * s + 1 ∧
      ∃ u ∈ ps.stageStmts s, StmtSub stmt u := by
  have hTidLt := (List.getElem?_eq_some_iff.mp hAt).1
  have hTidPos : 1 ≤ tid.id := by have : tid.id ≠ 0 := fun h => hNe0 (by cases tid; simp_all); omega
  have hwLt : owner tid < ps.m := by
    have := hSt.owner_lt_m tid.id hTidPos hTidLt; rwa [show TaskId.mk tid.id = tid by cases tid; rfl] at this
  by_cases hDesc : 1 + ps.m ≤ tid.id
  · obtain ⟨s, hs, hPh, _, hSub⟩ := hSt.desc_stage tid.id _ hDesc hAt (by intro h; cases h)
    rw [show owner ⟨tid.id⟩ = owner tid by cases tid; rfl] at hPh
    exact ⟨s, hs, hwLt, hPh, hSub.1⟩
  · have hTidEqW : tid.id = 1 + owner tid := by
      have hU := hSt.root_own (tid.id - 1) (by omega)
      have hId : TaskId.mk (1 + (tid.id - 1)) = tid := by cases tid; dsimp only at *; congr 1; omega
      rw [hId] at hU; omega
    obtain ⟨ts0, hAt0, hRP⟩ := hSt.root_phase (owner tid) hwLt
    rw [← hTidEqW, hAt, Option.some.injEq] at hAt0
    obtain ⟨ph, ts', hPhEq, hTsEq, hRP⟩ : ∃ ph ts', phase (owner tid) = ph ∧
        TaskStatus.running stmt env k = ts' ∧
        WorkerRootPhase ps fnEnv N₀ (owner tid) ao ph ts' := ⟨_, ts0, rfl, hAt0, hRP⟩
    cases hRP with
    | wrapper hW _ _ =>
      rw [← (TaskStatus.running.inj hTsEq).1] at hW
      cases hW <;> rcases hRW with ⟨_, _, _, _, _, h⟩ | ⟨_, _, _, _, _, _, h⟩ <;> cases h
    | atWait _ _ _ =>
      have hS := (TaskStatus.running.inj hTsEq).1
      rcases hRW with ⟨_, _, _, _, _, h⟩ | ⟨_, _, _, _, _, _, h⟩ <;> rw [h] at hS <;> simp [PipeSemSpec.waitStmt] at hS
    | atSig _ _ _ =>
      have hS := (TaskStatus.running.inj hTsEq).1
      rcases hRW with ⟨_, _, _, _, _, h⟩ | ⟨_, _, _, _, _, _, h⟩ <;> rw [h] at hS <;> simp [PipeSemSpec.sigStmt] at hS
    | @inStageRun s _ _ _ _ _ _ hs _ _ _ _ hSub _ =>
      rw [← (TaskStatus.running.inj hTsEq).1] at hSub
      exact ⟨s, hs, hwLt, hPhEq, hSub⟩
    | beforeWait _ _ _ | inStageRet _ _ _ _ _ | afterStagesSeq _ | afterStagesWrap _ | finished => cases hTsEq

/-- Stage causality & backpressure window for two adjacent heap R/W steps `(w₁ > w₂)` under
    `WorkerStageInv`: guarantees `s₁ < s₂` and `w₁ - w₂ < ps.S`! -/
theorem workerStageInv_rw_stage_order {opEnv : OpEnv} {ps : PipeSemSpec} {N₀ : Nat}
    {ownerA : TaskId → Nat} {aoA : AllocId → Nat} {phaseA : Nat → Nat}
    {tid₁ tid₂ : TaskId} {isPar₁ isPar₂ : Bool} {csA csB csC : ConcState}
    {stmt₁ stmt₂ : Stmt} {env₁ env₂ : Env} {k₁ k₂ : List KontFrame}
    (hInvA : ConcStepInv csA) (hSpA : WorkerSpawnInv (1 + ps.m) ownerA csA)
    (hStA : WorkerStageInv ps opEnv.exprFns N₀ ownerA aoA phaseA csA)
    (hT1Ne0 : tid₁ ≠ ⟨0⟩) (hT2Ne0 : tid₂ ≠ ⟨0⟩)
    (hStep1 : NoFailStep opEnv tid₁ isPar₁ csA csB)
    (_hStep2 : NoFailStep opEnv tid₂ isPar₂ csB csC)
    (hGt : ownerA tid₁ > updateOwner ownerA tid₁ csA.tasks.length csB.tasks.length tid₂)
    (hAt1 : csA.tasks[tid₁.id]? = some (.running stmt₁ env₁ k₁))
    (hAt2 : csB.tasks[tid₂.id]? = some (.running stmt₂ env₂ k₂))
    (hRW1 : (∃ op ins outs sc a, stmt₁ = .callStmt op ins outs sc a) ∨
            (∃ cid s sx d dx p, stmt₁ = .copyStmt cid s sx d dx p))
    (hRW2 : (∃ op ins outs sc a, stmt₂ = .callStmt op ins outs sc a) ∨
            (∃ cid s sx d dx p, stmt₂ = .copyStmt cid s sx d dx p)) :
    ∃ s₁ s₂, s₁ < s₂ ∧ s₂ < ps.S ∧
      ownerA tid₁ < ps.m ∧
      updateOwner ownerA tid₁ csA.tasks.length csB.tasks.length tid₂ < ps.m ∧
      ownerA tid₁ - updateOwner ownerA tid₁ csA.tasks.length csB.tasks.length tid₂ < ps.S ∧
      (∃ u₁ ∈ ps.stageStmts s₁, StmtSub stmt₁ u₁) ∧
      (∃ u₂ ∈ ps.stageStmts s₂, StmtSub stmt₂ u₂) := by
  obtain ⟨s₁, hs1, hw1Lt, hPh1, hu1⟩ := workerStageInv_active_rw_stage_single hStA hT1Ne0 hAt1 hRW1
  obtain ⟨phaseB, hStB, hPhRel⟩ := noFailStep_preserves_workerStageInv hInvA hSpA hStA hStep1 hT1Ne0
  have hPh1Le := hPhRel.self_le
  obtain ⟨s₂, hs2, hw2Lt, hPh2, hu2⟩ := workerStageInv_active_rw_stage_single hStB hT2Ne0 hAt2 hRW2
  have hSM := hStB.stage_mono (ownerA tid₁) (updateOwner ownerA tid₁ csA.tasks.length csB.tasks.length tid₂)
    s₁ hGt hw1Lt hs1 (by omega)
  have hWin : ownerA tid₁ - updateOwner ownerA tid₁ csA.tasks.length csB.tasks.length tid₂ < ps.S := by
    by_contra hGe
    have hBM := hStB.bp_mono (ownerA tid₁) (updateOwner ownerA tid₁ csA.tasks.length csB.tasks.length tid₂)
      (by omega) hw1Lt (by omega)
    omega
  exact ⟨s₁, s₂, by omega, hs2, hw1Lt, hw2Lt, hWin, hu1, hu2⟩

end Slinky.Builder
