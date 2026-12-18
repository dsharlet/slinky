/-
Verified pure-check elimination pass (`removeChecks`), mirroring Slinky's `no_checks` /
`remove_checks` option (`slinky/builder/optimizations.cc` / `slinky/builder/pipeline.cc`).

Replaces `.check cond` with `.nop` whenever `isPureExpr cond = true`, leaving semaphore
synchronization checks (`semaphore_init`, `semaphore_signal`, `semaphore_wait`) and early-free
checks (`free(sym)`) untouched.

Proves (kept below `Emit.lean` in the import DAG):
- `removeChecks_hasNoClosures`
- `removeChecks_allCallsInSpec`
- `removeChecks_complete`: if `s` succeeds with `st₁`, then `removeChecks s` succeeds with `st₁`.
- `removeChecks_sound_of_eval_ok`: if `s` succeeds with `stOrig` and `removeChecks s` succeeds
  with `stOpt`, then `stOpt = stOrig` (combining with `buildPipeline_complete` yields
  `buildPipelineNoChecks_sound_of_sufficient`).
-/

module

public import Slinky.Builder.StmtOpt.EarlyFree

@[expose] public section

namespace Slinky.Builder

/-! ### Section 1: Pass Definition & Structural Preservation -/

mutual

/-- Strip all pure assertion checks (`isPureExpr cond = true`), preserving effectful checks
    (semaphores and early frees). -/
def removeChecks : Stmt → Stmt
  | .nop => .nop
  | .callStmt opId ins outs sc attrs => .callStmt opId ins outs sc attrs
  | .copyStmt cid src srcX dst dstX pad? => .copyStmt cid src srcX dst dstX pad?
  | .letStmt lets body isCl isCo maxS => .letStmt lets (removeChecks body) isCl isCo maxS
  | .block ss => .block (removeChecksList ss)
  | .loop sym mw bounds step? body => .loop sym mw bounds step? (removeChecks body)
  | .allocate sym storage es dims body => .allocate sym storage es dims (removeChecks body)
  | .makeBuffer sym base? es? dims body => .makeBuffer sym base? es? dims (removeChecks body)
  | .cloneBuffer sym src body => .cloneBuffer sym src (removeChecks body)
  | .cropBuffer sym src bounds body => .cropBuffer sym src bounds (removeChecks body)
  | .cropDim sym src d bounds body => .cropDim sym src d bounds (removeChecks body)
  | .sliceBuffer sym src atC body => .sliceBuffer sym src atC (removeChecks body)
  | .sliceDim sym src d atC body => .sliceDim sym src d atC (removeChecks body)
  | .transpose sym src dims body => .transpose sym src dims (removeChecks body)
  | .async sym task body => .async sym (removeChecks task) (removeChecks body)
  | .check cond => if isPureExpr cond then .nop else .check cond

def removeChecksList : List Stmt → List Stmt
  | [] => []
  | s :: rest => removeChecks s :: removeChecksList rest

end

theorem removeChecks_hasNoClosures {s : Stmt} (h : stmtHasNoClosures s = true) :
    stmtHasNoClosures (removeChecks s) = true := by
  suffices ∀ n,
      (∀ s, sizeOf s ≤ n → stmtHasNoClosures s = true → stmtHasNoClosures (removeChecks s) = true) ∧
      (∀ ss, sizeOf ss ≤ n → stmtListHasNoClosures ss = true → stmtListHasNoClosures (removeChecksList ss) = true) from
    (this (sizeOf s)).1 s le_rfl h
  intro n; induction n using Nat.strong_induction_on with
  | ind n ih =>
    constructor
    · intro s hle h
      cases s with
      | nop | callStmt _ _ _ _ _ | copyStmt _ _ _ _ _ _ => exact h
      | check cond => simp only [removeChecks]; split <;> rfl
      | block ss => exact (ih _ (by simp at hle; omega)).2 ss le_rfl h
      | letStmt _ body _ _ _ =>
        simp only [removeChecks, stmtHasNoClosures, Bool.and_eq_true] at h ⊢
        exact ⟨h.1, (ih _ (by simp at hle; omega)).1 body le_rfl h.2⟩
      | loop _ _ _ _ body | allocate _ _ _ _ body | makeBuffer _ _ _ _ body | cloneBuffer _ _ body
      | cropBuffer _ _ _ body | cropDim _ _ _ _ body | sliceBuffer _ _ _ body | sliceDim _ _ _ _ body
      | transpose _ _ _ body =>
        exact (ih _ (by simp at hle; omega)).1 body le_rfl h
      | async _ task body =>
        simp only [removeChecks, stmtHasNoClosures, Bool.and_eq_true] at h ⊢
        exact ⟨(ih _ (by simp at hle; omega)).1 task le_rfl h.1, (ih _ (by simp at hle; omega)).1 body le_rfl h.2⟩
    · intro ss hle h
      cases ss with
      | nil => rfl
      | cons s rest =>
        simp only [removeChecksList, stmtListHasNoClosures, Bool.and_eq_true] at h ⊢
        exact ⟨(ih _ (by simp at hle; omega)).1 s le_rfl h.1, (ih _ (by simp at hle; omega)).2 rest le_rfl h.2⟩

theorem removeChecks_allCallsInSpec {spec : PipelineSpec} {s : Stmt}
    (h : AllCallsInSpec spec s) : AllCallsInSpec spec (removeChecks s) := by
  suffices ∀ n,
      (∀ s, sizeOf s ≤ n → AllCallsInSpec spec s → AllCallsInSpec spec (removeChecks s)) ∧
      (∀ ss, sizeOf ss ≤ n → AllCallsInSpecList spec ss → AllCallsInSpecList spec (removeChecksList ss)) from
    (this (sizeOf s)).1 s le_rfl h
  intro n; induction n using Nat.strong_induction_on with
  | ind n ih =>
    constructor
    · intro s hle h
      cases s with
      | nop | callStmt _ _ _ _ _ | copyStmt _ _ _ _ _ _ => exact h
      | check cond => simp only [removeChecks]; split <;> trivial
      | block ss => exact (ih _ (by simp at hle; omega)).2 ss le_rfl h
      | letStmt _ body _ _ _ | loop _ _ _ _ body | allocate _ _ _ _ body | makeBuffer _ _ _ _ body
      | cloneBuffer _ _ body | cropBuffer _ _ _ body | cropDim _ _ _ _ body
      | sliceBuffer _ _ _ body | sliceDim _ _ _ _ body | transpose _ _ _ body =>
        exact (ih _ (by simp at hle; omega)).1 body le_rfl h
      | async _ task body =>
        exact ⟨(ih _ (by simp at hle; omega)).1 task le_rfl h.1, (ih _ (by simp at hle; omega)).1 body le_rfl h.2⟩
    · intro ss hle h
      cases ss with
      | nil => trivial
      | cons s rest =>
        exact ⟨(ih _ (by simp at hle; omega)).1 s le_rfl h.1, (ih _ (by simp at hle; omega)).2 rest le_rfl h.2⟩

/-! ### Section 2: Completeness & Soundness Under Successful Checked Execution -/

private theorem pure_evalExpr_st_eq {fnEnv : PureExprEnv} {td : TaskId → Bool} {env : Env}
    {st st₁ : RuntimeState} {e : Expr} {v : RuntimeVal}
    (hP : isPureExpr e = true) (hEv : evalExpr fnEnv td env st e = .ok (v, st₁)) :
    st₁ = st := by
  have h := evalExpr_of_isPure fnEnv td td env st st e hP
  rw [hEv] at h
  simp only [Except.map, Except.ok.injEq, Prod.mk.injEq] at h
  exact h.2

/-- Completeness of `removeChecks`: any successful evaluation of `s` also succeeds under
    `removeChecks s` with the exact same final `RuntimeState`. -/
theorem removeChecks_complete {rtEnv : RuntimeOpEnv} {env : Env} {st st₁ : RuntimeState} {s : Stmt}
    (hEv : EvalStmt rtEnv env st s (.ok st₁)) :
    EvalStmt rtEnv env st (removeChecks s) (.ok st₁) := by
  suffices ∀ n,
      (∀ s : Stmt, sizeOf s ≤ n → ∀ {env st st₁},
        EvalStmt rtEnv env st s (.ok st₁) → EvalStmt rtEnv env st (removeChecks s) (.ok st₁)) ∧
      (∀ ss : List Stmt, sizeOf ss ≤ n → ∀ {env st st₁},
        EvalStmts rtEnv env st ss (.ok st₁) → EvalStmts rtEnv env st (removeChecksList ss) (.ok st₁)) from
    (this (sizeOf s)).1 s le_rfl hEv
  intro n; induction n using Nat.strong_induction_on with
  | ind n ih =>
    constructor
    · intro s hle env st st₁ h
      cases s with
      | nop | callStmt _ _ _ _ _ | copyStmt _ _ _ _ _ _ => exact h
      | letStmt lets body isCl isCo maxS =>
        cases h with | let_stmt hL hB =>
          exact .let_stmt hL ((ih _ (by simp at hle; omega)).1 body le_rfl hB)
      | block ss =>
        cases h with | block hSs =>
          exact .block ((ih _ (by simp at hle; omega)).2 ss le_rfl hSs)
      | loop sym mw bounds step? body =>
        cases h with | loop hMw hBnd hStp hIt hL =>
          rename_i iters
          have hLoop : ∀ (its : List Int) {s0 s1},
              EvalLoopIters rtEnv env s0 sym body its (.ok s1) →
              EvalLoopIters rtEnv env s0 sym (removeChecks body) its (.ok s1) := by
            intro its; induction its with
            | nil => intro s0 s1 hl; cases hl; exact .nil _ _ _ _
            | cons i rest ihI =>
              intro s0 s1 hl; cases hl with
              | cons_ok h1 h2 => exact .cons_ok ((ih _ (by simp at hle; omega)).1 body le_rfl h1) (ihI h2)
          exact .loop hMw hBnd hStp hIt (hLoop iters hL)
      | allocate sym storage es dims body =>
        generalize hOut : EvalOutcome.ok st₁ = out at h
        cases h with
        | @allocate_ok _ _ _ _ _ _ _ _ _ _ _ _ _ _ outB hEs hDs hGe hAl hAlc hB =>
          cases outB with
          | failed _ _ => simp [EvalOutcome.freeOnExit] at hOut
          | ok stB =>
            simp only [EvalOutcome.freeOnExit, EvalOutcome.ok.injEq] at hOut; subst hOut
            exact .allocate_ok hEs hDs hGe hAl hAlc ((ih _ (by simp at hle; omega)).1 body le_rfl hB)
        | allocate_fail _ _ _ => simp at hOut
      | makeBuffer sym base? es? dims body =>
        cases h with | makeBuffer_ok hEs hBase hDs hMk hVal hB =>
          exact .makeBuffer_ok hEs hBase hDs hMk hVal ((ih _ (by simp at hle; omega)).1 body le_rfl hB)
      | cloneBuffer sym src body =>
        cases h with | cloneBuffer hLk hB =>
          exact .cloneBuffer hLk ((ih _ (by simp at hle; omega)).1 body le_rfl hB)
      | cropBuffer sym src bounds body =>
        cases h with | cropBuffer hLk hEvB hB =>
          exact .cropBuffer hLk hEvB ((ih _ (by simp at hle; omega)).1 body le_rfl hB)
      | cropDim sym src d bounds body =>
        cases h with | cropDim hLk hEvB hB =>
          exact .cropDim hLk hEvB ((ih _ (by simp at hle; omega)).1 body le_rfl hB)
      | sliceBuffer sym src atC body =>
        cases h with | sliceBuffer hLk hEvA hB =>
          exact .sliceBuffer hLk hEvA ((ih _ (by simp at hle; omega)).1 body le_rfl hB)
      | sliceDim sym src d atC body =>
        cases h with | sliceDim hLk hEvA hB =>
          exact .sliceDim hLk hEvA ((ih _ (by simp at hle; omega)).1 body le_rfl hB)
      | transpose sym src dims body =>
        cases h with | transpose hLk hB =>
          exact .transpose hLk ((ih _ (by simp at hle; omega)).1 body le_rfl hB)
      | async sym task body =>
        generalize hOut : EvalOutcome.ok st₁ = out at h
        cases h with | @async_seq _ _ _ _ _ outTask outBody hT hB =>
          cases outTask with
          | failed _ _ => simp [EvalOutcome.combineAsync] at hOut
          | ok stT =>
            simp only [EvalOutcome.combineAsync] at hOut; subst hOut
            exact .async_seq ((ih _ (by simp at hle; omega)).1 task le_rfl hT)
              ((ih _ (by simp at hle; omega)).1 body le_rfl hB)
      | check cond =>
        simp only [removeChecks]
        cases hP : isPureExpr cond with
        | false => exact h
        | true =>
          cases h with | check_pass hEvC _ =>
            rw [pure_evalExpr_st_eq hP hEvC]; exact .nop _ _
    · intro ss hle env st st₁ h
      cases ss with
      | nil => cases h; exact .nil _ _
      | cons s rest =>
        cases h with | cons_ok h1 h2 =>
          exact .cons_ok ((ih _ (by simp at hle; omega)).1 s le_rfl h1)
            ((ih _ (by simp at hle; omega)).2 rest le_rfl h2)

/-- Soundness of `removeChecks` under a valid checked run: whenever `s` succeeds with `stOrig`
    and `removeChecks s` succeeds with `stOpt`, both produce the exact same final `RuntimeState`. -/
theorem removeChecks_sound_of_eval_ok {rtEnv : RuntimeOpEnv} {env : Env}
    {st stOrig stOpt : RuntimeState} {s : Stmt}
    (hOrig : EvalStmt rtEnv env st s (.ok stOrig))
    (hOpt : EvalStmt rtEnv env st (removeChecks s) (.ok stOpt)) :
    stOpt = stOrig := by
  suffices ∀ n,
      (∀ s : Stmt, sizeOf s ≤ n → ∀ {env st stOrig stOpt},
        EvalStmt rtEnv env st s (.ok stOrig) →
        EvalStmt rtEnv env st (removeChecks s) (.ok stOpt) → stOpt = stOrig) ∧
      (∀ ss : List Stmt, sizeOf ss ≤ n → ∀ {env st stOrig stOpt},
        EvalStmts rtEnv env st ss (.ok stOrig) →
        EvalStmts rtEnv env st (removeChecksList ss) (.ok stOpt) → stOpt = stOrig) from
    (this (sizeOf s)).1 s le_rfl hOrig hOpt
  intro n; induction n using Nat.strong_induction_on with
  | ind n ih =>
    constructor
    · intro s hle env st stOrig stOpt h1 h2
      cases s with
      | nop => cases h1; cases h2; rfl
      | callStmt opId ins outs sc attrs =>
        cases h1 with | call_ok hIn1 hOut1 hSc1 hOp1 hCb1 =>
        cases h2 with | call_ok hIn2 hOut2 hSc2 hOp2 hCb2 =>
          rw [hIn1, Except.ok.injEq] at hIn2; subst hIn2
          rw [hOut1, Except.ok.injEq] at hOut2; subst hOut2
          rw [hSc1, Except.ok.injEq, Prod.mk.injEq] at hSc2; rcases hSc2 with ⟨rfl, rfl⟩
          rw [hOp1, Option.some.injEq] at hOp2; subst hOp2
          rw [hCb1, Except.ok.injEq] at hCb2; subst hCb2; rfl
      | copyStmt cid src srcX dst dstX pad? =>
        cases h1 with | copy_ok hSrc1 hDst1 hPad1 hCp1 =>
        cases h2 with | copy_ok hSrc2 hDst2 hPad2 hCp2 =>
          rename_i _ _ padBuf1? _ _ padBuf2?
          rw [hSrc1, Option.some.injEq] at hSrc2; subst hSrc2
          rw [hDst1, Option.some.injEq] at hDst2; subst hDst2
          have hPadEq : padBuf2? = padBuf1? := by
            cases pad? with
            | none => exact hPad2.trans hPad1.symm
            | some pv =>
              obtain ⟨p1, hl1, rfl⟩ := hPad1; obtain ⟨p2, hl2, rfl⟩ := hPad2
              rw [hl1, Option.some.injEq] at hl2; subst hl2; rfl
          rw [hPadEq] at hCp2; rw [hCp1, Except.ok.injEq] at hCp2; exact hCp2.symm
      | letStmt lets body isCl isCo maxS =>
        cases h1 with | let_stmt hL1 hB1 =>
        cases h2 with | let_stmt hL2 hB2 =>
          rw [hL1, Except.ok.injEq, Prod.mk.injEq] at hL2; rcases hL2 with ⟨rfl, rfl⟩
          exact (ih _ (by simp at hle; omega)).1 body le_rfl hB1 hB2
      | block ss =>
        cases h1 with | block hSs1 =>
        cases h2 with | block hSs2 =>
          exact (ih _ (by simp at hle; omega)).2 ss le_rfl hSs1 hSs2
      | loop sym mw bounds step? body =>
        cases h1 with | loop hMw1 hBnd1 hStp1 hIt1 hL1 =>
        cases h2 with | loop hMw2 hBnd2 hStp2 hIt2 hL2 =>
          rw [hMw1, Except.ok.injEq, Prod.mk.injEq] at hMw2; rcases hMw2 with ⟨rfl, rfl⟩
          rw [hBnd1, Except.ok.injEq, Prod.mk.injEq] at hBnd2; rcases hBnd2 with ⟨rfl, rfl⟩
          rw [hStp1, Except.ok.injEq, Prod.mk.injEq] at hStp2; rcases hStp2 with ⟨rfl, rfl⟩
          rw [hIt1, Option.some.injEq] at hIt2; subst hIt2
          rename_i iters
          suffices ∀ (its : List Int) {s0 sA sB},
              EvalLoopIters rtEnv env s0 sym body its (.ok sA) →
              EvalLoopIters rtEnv env s0 sym (removeChecks body) its (.ok sB) → sB = sA from
            this iters hL1 hL2
          intro its; induction its with
          | nil => intro _ _ _ ha hb; cases ha; cases hb; rfl
          | cons i rest ihI =>
            intro _ _ _ ha hb
            cases ha with | cons_ok ha1 ha2 =>
            cases hb with | cons_ok hb1 hb2 =>
              have hEq := (ih _ (by simp at hle; omega)).1 body le_rfl ha1 hb1
              subst hEq; exact ihI ha2 hb2
      | allocate sym storage es dims body =>
        generalize hO1 : EvalOutcome.ok stOrig = o1 at h1
        generalize hO2 : EvalOutcome.ok stOpt = o2 at h2
        cases h1 with
        | allocate_fail _ _ _ => simp at hO1
        | @allocate_ok _ _ _ _ _ _ _ _ _ _ _ _ _ _ out1 hEs1 hDs1 _ _ hAlc1 hB1 =>
          cases h2 with
          | allocate_fail _ _ _ => simp at hO2
          | @allocate_ok _ _ _ _ _ _ _ _ _ _ _ _ _ _ out2 hEs2 hDs2 _ _ hAlc2 hB2 =>
            cases out1 with | failed _ _ => simp [EvalOutcome.freeOnExit] at hO1 | ok stB1 =>
            cases out2 with | failed _ _ => simp [EvalOutcome.freeOnExit] at hO2 | ok stB2 =>
            simp only [EvalOutcome.freeOnExit, EvalOutcome.ok.injEq] at hO1 hO2; subst hO1; subst hO2
            rw [hEs1, Except.ok.injEq, Prod.mk.injEq] at hEs2; rcases hEs2 with ⟨rfl, rfl⟩
            rw [hDs1, Except.ok.injEq, Prod.mk.injEq] at hDs2; rcases hDs2 with ⟨rfl, rfl⟩
            rw [hAlc1, Prod.mk.injEq, Prod.mk.injEq] at hAlc2; rcases hAlc2 with ⟨rfl, rfl, rfl⟩
            have hEq := (ih _ (by simp at hle; omega)).1 body le_rfl hB1 hB2
            rw [hEq]
      | makeBuffer sym base? es? dims body =>
        cases h1 with | @makeBuffer_ok _ _ _ sh₂1 _ _ _ _ _ _ _ baseVal1? _ _ _ hEs1 hBase1 hDs1 hMk1 _ hB1 =>
        cases h2 with | @makeBuffer_ok _ _ _ sh₂2 _ _ _ _ _ _ _ baseVal2? _ _ _ hEs2 hBase2 hDs2 hMk2 _ hB2 =>
          rw [hEs1, Except.ok.injEq, Prod.mk.injEq] at hEs2; rcases hEs2 with ⟨rfl, rfl⟩
          have hBEq : baseVal2? = baseVal1? ∧ sh₂2 = sh₂1 := by
            cases base? with
            | none => exact ⟨hBase2.1.trans hBase1.1.symm, hBase2.2.trans hBase1.2.symm⟩
            | some be =>
              obtain ⟨bv1, he1, rfl⟩ := hBase1; obtain ⟨bv2, he2, rfl⟩ := hBase2
              rw [he1, Except.ok.injEq, Prod.mk.injEq] at he2; rcases he2 with ⟨rfl, rfl⟩; exact ⟨rfl, rfl⟩
          rcases hBEq with ⟨rfl, rfl⟩
          rw [hDs1, Except.ok.injEq, Prod.mk.injEq] at hDs2; rcases hDs2 with ⟨rfl, rfl⟩
          rw [hMk1, Except.ok.injEq] at hMk2; subst hMk2
          exact (ih _ (by simp at hle; omega)).1 body le_rfl hB1 hB2
      | cloneBuffer sym src body =>
        cases h1 with | cloneBuffer hLk1 hB1 =>
        cases h2 with | cloneBuffer hLk2 hB2 =>
          rw [hLk1, Option.some.injEq] at hLk2; subst hLk2
          exact (ih _ (by simp at hle; omega)).1 body le_rfl hB1 hB2
      | cropBuffer sym src bounds body =>
        cases h1 with | cropBuffer hLk1 hEv1 hB1 =>
        cases h2 with | cropBuffer hLk2 hEv2 hB2 =>
          rw [hLk1, Option.some.injEq] at hLk2; subst hLk2
          rw [hEv1, Except.ok.injEq, Prod.mk.injEq] at hEv2; rcases hEv2 with ⟨rfl, rfl⟩
          exact (ih _ (by simp at hle; omega)).1 body le_rfl hB1 hB2
      | cropDim sym src d bounds body =>
        cases h1 with | cropDim hLk1 hEv1 hB1 =>
        cases h2 with | cropDim hLk2 hEv2 hB2 =>
          rw [hLk1, Option.some.injEq] at hLk2; subst hLk2
          rw [hEv1, Except.ok.injEq, Prod.mk.injEq] at hEv2; rcases hEv2 with ⟨rfl, rfl⟩
          exact (ih _ (by simp at hle; omega)).1 body le_rfl hB1 hB2
      | sliceBuffer sym src atC body =>
        cases h1 with | sliceBuffer hLk1 hEv1 hB1 =>
        cases h2 with | sliceBuffer hLk2 hEv2 hB2 =>
          rw [hLk1, Option.some.injEq] at hLk2; subst hLk2
          rw [hEv1, Except.ok.injEq, Prod.mk.injEq] at hEv2; rcases hEv2 with ⟨rfl, rfl⟩
          exact (ih _ (by simp at hle; omega)).1 body le_rfl hB1 hB2
      | sliceDim sym src d atC body =>
        cases h1 with | sliceDim hLk1 hEv1 hB1 =>
        cases h2 with | sliceDim hLk2 hEv2 hB2 =>
          rw [hLk1, Option.some.injEq] at hLk2; subst hLk2
          rw [hEv1, Except.ok.injEq, Prod.mk.injEq] at hEv2; rcases hEv2 with ⟨rfl, rfl⟩
          exact (ih _ (by simp at hle; omega)).1 body le_rfl hB1 hB2
      | transpose sym src dims body =>
        cases h1 with | transpose hLk1 hB1 =>
        cases h2 with | transpose hLk2 hB2 =>
          rw [hLk1, Option.some.injEq] at hLk2; subst hLk2
          exact (ih _ (by simp at hle; omega)).1 body le_rfl hB1 hB2
      | async sym task body =>
        generalize hO1 : EvalOutcome.ok stOrig = o1 at h1
        generalize hO2 : EvalOutcome.ok stOpt = o2 at h2
        cases h1 with | @async_seq _ _ _ _ _ outT1 outB1 hT1 hB1 =>
        cases h2 with | @async_seq _ _ _ _ _ outT2 outB2 hT2 hB2 =>
          cases outT1 with | failed _ _ => simp [EvalOutcome.combineAsync] at hO1 | ok stT1 =>
          cases outT2 with | failed _ _ => simp [EvalOutcome.combineAsync] at hO2 | ok stT2 =>
          simp only [EvalOutcome.combineAsync] at hO1 hO2; subst hO1; subst hO2
          have hEq := (ih _ (by simp at hle; omega)).1 task le_rfl hT1 hT2
          subst hEq; exact (ih _ (by simp at hle; omega)).1 body le_rfl hB1 hB2
      | check cond =>
        simp only [removeChecks] at h2
        cases hP : isPureExpr cond with
        | true =>
          simp only [hP, ↓reduceIte] at h2
          cases h1 with | check_pass hEv1 _ =>
          cases h2; exact (pure_evalExpr_st_eq hP hEv1).symm
        | false =>
          simp only [hP, Bool.false_eq_true, ↓reduceIte] at h2
          cases h1 with | check_pass hEv1 _ =>
          cases h2 with | check_pass hEv2 _ =>
            rw [hEv1, Except.ok.injEq, Prod.mk.injEq] at hEv2; exact hEv2.2.symm
    · intro ss hle env st stOrig stOpt h1 h2
      cases ss with
      | nil => cases h1; cases h2; rfl
      | cons s rest =>
        cases h1 with | cons_ok ha1 ha2 =>
        cases h2 with | cons_ok hb1 hb2 =>
          have hEq := (ih _ (by simp at hle; omega)).1 s le_rfl ha1 hb1
          subst hEq; exact (ih _ (by simp at hle; omega)).2 rest le_rfl ha2 hb2

end Slinky.Builder
