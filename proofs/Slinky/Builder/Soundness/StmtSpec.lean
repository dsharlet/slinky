/-
Unified Hoare-triple abstraction (`StmtSpec`) and generic statement combinators
for combined soundness and (under `CompleteCtx`) completeness proofs.
-/

module

public import Slinky.Builder.Soundness.SimInv

@[expose] public section

namespace Slinky.Builder

/-! ### `StmtSpec`: Combined Soundness & Completeness Hoare Triple -/

/-- Lift `EvalStmtsValid` across `Stmt.mkBlock` (mirroring `evalStmt_mkBlock_iff.mpr`). -/
theorem evalStmtValid_mkBlock_of_evalStmtsValid {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv}
    {env : Env} {st : RuntimeState} {out : EvalOutcome} :
    ∀ (xs : List Stmt), EvalStmtsValid opEnv spec rtEnv env st xs out →
      EvalStmtValid opEnv spec rtEnv env st (Stmt.mkBlock xs) out := by
  have hFlat : ∀ (ys : List Stmt) (env0 : Env) (st0 : RuntimeState) (out0 : EvalOutcome),
      EvalStmtsValid opEnv spec rtEnv env0 st0 ys out0 →
      EvalStmtsValid opEnv spec rtEnv env0 st0
        (ys.flatMap fun s => match s with | .nop => [] | .block zs => zs | s => [s]) out0 := by
    intro ys
    induction ys with
    | nil => intro env0 st0 out0 h; exact h
    | cons s rest ih =>
      intro env0 st0 out0 h
      have hApp : ∀ (as bs : List Stmt) (e : Env) (s0 s1 : RuntimeState) (o : EvalOutcome),
          EvalStmtsValid opEnv spec rtEnv e s0 as (.ok s1) →
          EvalStmtsValid opEnv spec rtEnv e s1 bs o →
          EvalStmtsValid opEnv spec rtEnv e s0 (as ++ bs) o := by
        intro as; induction as with
        | nil => intro bs e s0 s1 o h1 h2; cases h1; exact h2
        | cons a ar ihA =>
          intro bs e s0 s1 o h1 h2
          cases h1 with | cons_ok ha hr => exact EvalStmtsValid.cons_ok ha (ihA bs e _ s1 o hr h2)
      cases h with
      | cons_ok hs hr =>
        have hRest := ih env0 _ out0 hr
        cases s with
        | nop => cases hs; exact hRest
        | block zs =>
          cases hs with | block hzs =>
          simpa [List.flatMap_cons] using hApp zs _ env0 st0 _ out0 hzs hRest
        | callStmt _ _ _ _ _ | copyStmt _ _ _ _ _ _ | letStmt _ _ _ _ _
        | loop _ _ _ _ _ | allocate _ _ _ _ _ | makeBuffer _ _ _ _ _
        | cloneBuffer _ _ _ | cropBuffer _ _ _ _ | cropDim _ _ _ _ _
        | sliceBuffer _ _ _ _ | sliceDim _ _ _ _ _ | transpose _ _ _ _
        | check _ | async _ _ _ =>
          exact EvalStmtsValid.cons_ok hs hRest
  have hMk : ∀ (flat : List Stmt), EvalStmtsValid opEnv spec rtEnv env st flat out →
      EvalStmtValid opEnv spec rtEnv env st
        (match flat with | [] => .nop | [s] => s | xs => .block xs) out := by
    intro flat hF
    cases flat with
    | nil => cases hF; exact EvalStmtValid.nop env st
    | cons a rest =>
      cases rest with
      | nil =>
        cases hF with
        | cons_ok ha hr => cases hr; exact ha
      | cons b rs =>
        exact EvalStmtValid.block hF
  intro xs hXs
  exact hMk _ (hFlat xs env st out hXs)

/-- Combined partial-soundness and (under `CompleteCtx`) total-progress Hoare triple for `stmt`.
    `sound` does NOT depend on `CompleteCtx`, preserving unconditional soundness. -/
structure StmtSpec (ctx : SimCtx) (env : Env) (st : RuntimeState) (stmt : Stmt)
    (Post : RuntimeState → Prop) : Prop where
  sound : ∀ st', EvalStmt ctx.rtEnv env st stmt (.ok st') → Post st'
  complete : CompleteCtx ctx →
    ∃ st', EvalStmtValid ctx.opEnv ctx.spec ctx.rtEnv env st stmt (.ok st')

/-- Under `CompleteCtx`, `StmtSpec` yields a terminating `EvalStmtValid` execution whose
    final state satisfies `Post`. -/
theorem StmtSpec.complete_post {ctx : SimCtx} {env : Env} {st : RuntimeState}
    {stmt : Stmt} {Post : RuntimeState → Prop}
    (h : StmtSpec ctx env st stmt Post) (cctx : CompleteCtx ctx) :
    ∃ st', EvalStmtValid ctx.opEnv ctx.spec ctx.rtEnv env st stmt (.ok st') ∧ Post st' := by
  obtain ⟨st', hv⟩ := h.complete cctx
  exact ⟨st', hv, h.sound st' hv.toEvalStmt⟩

/-- Postcondition weakening (rule of consequence). -/
theorem StmtSpec.conseq {ctx : SimCtx} {env : Env} {st : RuntimeState}
    {stmt : Stmt} {P Q : RuntimeState → Prop}
    (h : StmtSpec ctx env st stmt P) (hImp : ∀ st', P st' → Q st') :
    StmtSpec ctx env st stmt Q where
  sound := fun st' hEv => hImp st' (h.sound st' hEv)
  complete := h.complete

/-- Hoare triple for `.nop`. -/
theorem StmtSpec.nop {ctx : SimCtx} {env : Env} {st : RuntimeState}
    {Post : RuntimeState → Prop} (hPost : Post st) :
    StmtSpec ctx env st .nop Post where
  sound := fun st' hEv => by cases hEv; exact hPost
  complete := fun _ => ⟨st, EvalStmtValid.nop env st⟩

/-- Sequential composition of two statements under `Stmt.mkBlock [s₁, s₂]`. -/
theorem StmtSpec.seq {ctx : SimCtx} {env : Env} {st : RuntimeState}
    {s₁ s₂ : Stmt} {Mid Post : RuntimeState → Prop}
    (h₁ : StmtSpec ctx env st s₁ Mid)
    (h₂ : ∀ st₁, Mid st₁ → StmtSpec ctx env st₁ s₂ Post) :
    StmtSpec ctx env st (Stmt.mkBlock [s₁, s₂]) Post where
  sound := fun st' hEv => by
    rw [evalStmt_mkBlock_iff] at hEv
    cases hEv with
    | cons_ok hEv1 hRest =>
      cases hRest with
      | cons_ok hEv2 hNil =>
        cases hNil
        exact (h₂ _ (h₁.sound _ hEv1)).sound st' hEv2
  complete := fun cctx => by
    obtain ⟨st₁, hv1, hMid⟩ := h₁.complete_post cctx
    obtain ⟨st₂, hv2⟩ := (h₂ st₁ hMid).complete cctx
    exact ⟨st₂, evalStmtValid_mkBlock_of_evalStmtsValid [s₁, s₂]
      (EvalStmtsValid.cons_ok hv1 (EvalStmtsValid.cons_ok hv2 (EvalStmtsValid.nil env st₂)))⟩

/-- Sequential composition over a list of statements (`Stmt.mkBlock stmts`) using a
    list-indexed invariant `Inv : List Stmt → RuntimeState → Prop`. -/
theorem StmtSpec.listBlock {ctx : SimCtx} {env : Env}
    (Inv : List Stmt → RuntimeState → Prop) :
    ∀ {stmts : List Stmt} {st : RuntimeState},
      Inv stmts st →
      (∀ s rest stCur, Inv (s :: rest) stCur →
        StmtSpec ctx env stCur s (Inv rest)) →
      StmtSpec ctx env st (Stmt.mkBlock stmts) (Inv []) := by
  have hList : ∀ (stmts : List Stmt) (st : RuntimeState),
      Inv stmts st →
      (∀ s rest stCur, Inv (s :: rest) stCur → StmtSpec ctx env stCur s (Inv rest)) →
      (∀ st', EvalStmts ctx.rtEnv env st stmts (.ok st') → Inv [] st') ∧
      (CompleteCtx ctx → ∃ st', EvalStmtsValid ctx.opEnv ctx.spec ctx.rtEnv env st stmts (.ok st')) := by
    intro stmts
    induction stmts with
    | nil =>
      intro st hInv _
      exact ⟨fun st' hEv => by cases hEv; exact hInv, fun _ => ⟨st, EvalStmtsValid.nil env st⟩⟩
    | cons s rest ih =>
      intro st hInv hStep
      have hS := hStep s rest st hInv
      constructor
      · intro st' hEv
        cases hEv with
        | cons_ok hEv1 hEvR =>
          exact (ih _ (hS.sound _ hEv1) hStep).1 st' hEvR
      · intro cctx
        obtain ⟨st₁, hv1, hInv1⟩ := hS.complete_post cctx
        obtain ⟨st₂, hvR⟩ := (ih st₁ hInv1 hStep).2 cctx
        exact ⟨st₂, EvalStmtsValid.cons_ok hv1 hvR⟩
  intro stmts st hInv hStep
  have hL := hList stmts st hInv hStep
  exact
    { sound := fun st' hEv => hL.1 st' (evalStmt_mkBlock_iff.mp hEv)
      complete := fun cctx => by
        obtain ⟨st', hv⟩ := hL.2 cctx
        exact ⟨st', evalStmtValid_mkBlock_of_evalStmtsValid stmts hv⟩ }

/-- Hoare triple for a single pure `letStmt` binding (`Stmt.mkLet sym e body`). -/
theorem StmtSpec.letBind {ctx : SimCtx} {env : Env} {st : RuntimeState}
    {sym : Var} {e : Expr} {body : Stmt} {isConst : Bool} {Post : RuntimeState → Prop}
    (hp : isPureExpr e = true)
    (hVal : ∀ val, evalPureExpr ctx.opEnv.exprFns env e = .ok val →
      StmtSpec ctx (env.set sym val) st body Post)
    (hValComplete : CompleteCtx ctx → ∃ val, evalPureExpr ctx.opEnv.exprFns env e = .ok val) :
    StmtSpec ctx env st (.letStmt [(sym, e)] body false isConst none) Post where
  sound := fun st' hEv => by
    cases hEv with
    | let_stmt hLet hBody =>
      simp only [evalLetExprBindings] at hLet
      cases hE : evalExpr ctx.rtEnv.exprFns (fun _ => true) env st e with
      | error _ => simp [hE, bind, Except.bind] at hLet
      | ok p =>
        rcases p with ⟨val, st1⟩
        simp only [hE, bind, Except.bind, Except.ok.injEq, Prod.mk.injEq] at hLet
        rcases hLet with ⟨rfl, rfl⟩
        rw [ctx.hRef.exprFns_eq] at hE
        obtain ⟨hPure, rfl⟩ := (evalExpr_of_pure_ok_iff hp).mp hE
        exact (hVal val hPure).sound st' (by simpa [applyLetEnv] using hBody)
  complete := fun cctx => by
    obtain ⟨val, hPure⟩ := hValComplete cctx
    have hE : evalExpr ctx.rtEnv.exprFns (fun _ => true) env st e = .ok (val, st) := by
      rw [ctx.hRef.exprFns_eq]; exact (evalExpr_of_pure_ok_iff hp).mpr ⟨hPure, rfl⟩
    have hLet : evalLetExprBindings ctx.rtEnv.exprFns (fun _ => true) env st [(sym, e)] = .ok (env.set sym val, st) := by
      simp [evalLetExprBindings, hE, bind, Except.bind]
    obtain ⟨st', hvBody⟩ := (hVal val hPure).complete cctx
    exact ⟨st', EvalStmtValid.let_stmt hLet (by simpa [applyLetEnv] using hvBody)⟩

/-- Pure evaluation predicate for an optional loop step expression (`none` defaults to `1`). -/
def OptStepEval (fnEnv : PureExprEnv) (env : Env) (stepE? : Option Expr) (step : Int) : Prop :=
  match stepE? with
  | none => step = 1
  | some e => evalPureInt fnEnv env e = .ok step

/-- Hoare triple for a pure-header `.loop sym maxWorkers bounds stepE? body` via a
    remaining-iterations invariant `Inv : List Int → RuntimeState → Prop`. -/
theorem StmtSpec.forLoop {ctx : SimCtx} {env : Env} {st : RuntimeState}
    {sym : Var} {maxWorkers : Expr} {bounds : IntervalExpr} {stepE? : Option Expr} {body : Stmt}
    {Post : RuntimeState → Prop}
    (hpMW : isPureExpr maxWorkers = true)
    (hpBnd : ∀ e, (bounds.min = some e ∨ bounds.max = some e) → isPureExpr e = true)
    (hpStep : ∀ e, stepE? = some e → isPureExpr e = true)
    (hBody : ∀ (mw step : Int) (iv : Interval) (iters : List Int),
      evalPureInt ctx.opEnv.exprFns env maxWorkers = .ok mw →
      evalPureInterval ctx.opEnv.exprFns env bounds = .ok (some iv.min, some iv.max) →
      OptStepEval ctx.opEnv.exprFns env stepE? step →
      loopIters iv step = some iters →
      ∃ Inv : List Int → RuntimeState → Prop,
        Inv iters st ∧
        (∀ st', Inv [] st' → Post st') ∧
        (∀ i rest stCur, Inv (i :: rest) stCur →
          StmtSpec ctx (env.set sym (.int i)) stCur body (Inv rest)))
    (hHdrComplete : CompleteCtx ctx →
      ∃ (mw step : Int) (iv : Interval) (iters : List Int),
        evalPureInt ctx.opEnv.exprFns env maxWorkers = .ok mw ∧
        evalPureInterval ctx.opEnv.exprFns env bounds = .ok (some iv.min, some iv.max) ∧
        OptStepEval ctx.opEnv.exprFns env stepE? step ∧
        loopIters iv step = some iters) :
    StmtSpec ctx env st (.loop sym maxWorkers bounds stepE? body) Post := by
  have hIters : ∀ (Inv : List Int → RuntimeState → Prop) (iters : List Int) (st0 : RuntimeState),
      Inv iters st0 →
      (∀ i rest stCur, Inv (i :: rest) stCur →
        StmtSpec ctx (env.set sym (.int i)) stCur body (Inv rest)) →
      (∀ st', EvalLoopIters ctx.rtEnv env st0 sym body iters (.ok st') → Inv [] st') ∧
      (CompleteCtx ctx → ∃ st', EvalLoopItersValid ctx.opEnv ctx.spec ctx.rtEnv env st0 sym body iters (.ok st')) := by
    intro Inv iters
    induction iters with
    | nil =>
      intro st0 hInv _
      exact ⟨fun st' hEv => by cases hEv; exact hInv,
             fun _ => ⟨st0, EvalLoopItersValid.nil env st0 sym body⟩⟩
    | cons i rest ih =>
      intro st0 hInv hStep
      have hS := hStep i rest st0 hInv
      constructor
      · intro st' hEv
        cases hEv with
        | cons_ok hB hR => exact (ih _ (hS.sound _ hB) hStep).1 st' hR
      · intro cctx
        obtain ⟨st₁, hvB, hInv1⟩ := hS.complete_post cctx
        obtain ⟨st₂, hvR⟩ := (ih st₁ hInv1 hStep).2 cctx
        exact ⟨st₂, EvalLoopItersValid.cons_ok hvB hvR⟩
  have hEvalIv : ∀ (s0 s1 : RuntimeState) (iv : Interval),
      evalIntervalExpr ctx.rtEnv.exprFns (fun _ => true) env s0 bounds = .ok (iv, s1) ↔
      (evalPureInterval ctx.opEnv.exprFns env bounds = .ok (some iv.min, some iv.max) ∧ s1 = s0) := by
    intro s0 s1 iv
    unfold evalIntervalExpr evalPureInterval
    rw [ctx.hRef.exprFns_eq]
    rcases bounds with ⟨lo?, hi?⟩
    dsimp only at hpBnd ⊢
    cases lo? with
    | none =>
      cases hi? with
      | none => simp [bind, Except.bind]
      | some eMax =>
        constructor
        · intro h; cases h
        · rintro ⟨hP, _⟩
          cases h2 : evalPureInt ctx.opEnv.exprFns env eMax <;> simp [h2, bind, Except.bind, Except.map] at hP
    | some eMin =>
      cases hi? with
      | none =>
        constructor
        · intro h; cases h
        · rintro ⟨hP, _⟩
          cases h1 : evalPureInt ctx.opEnv.exprFns env eMin <;> simp [h1, bind, Except.bind, Except.map] at hP
      | some eMax =>
        have hp1 := hpBnd eMin (Or.inl rfl)
        have hp2 := hpBnd eMax (Or.inr rfl)
        constructor
        · intro h
          simp only [bind, Except.bind] at h
          cases h1 : evalIntExpr ctx.opEnv.exprFns (fun _ => true) env s0 eMin with
          | error _ => simp [h1] at h
          | ok p1 =>
            rcases p1 with ⟨lo, sLo⟩
            obtain ⟨hP1, hEq1⟩ := (evalIntExpr_of_pure_ok_iff hp1).mp h1
            subst sLo
            simp only [h1] at h
            cases h2 : evalIntExpr ctx.opEnv.exprFns (fun _ => true) env s0 eMax with
            | error _ => simp [h2] at h
            | ok p2 =>
              rcases p2 with ⟨hi, sHi⟩
              obtain ⟨hP2, hEq2⟩ := (evalIntExpr_of_pure_ok_iff hp2).mp h2
              subst sHi
              simp only [h2, Except.ok.injEq, Prod.mk.injEq] at h
              rcases h with ⟨hIv, rfl⟩; subst hIv
              simp [hP1, hP2, bind, Except.bind, Except.map]
        · rintro ⟨hP, rfl⟩
          simp only [bind, Except.bind] at hP ⊢
          cases h1 : evalPureInt ctx.opEnv.exprFns env eMin with
          | error _ => simp [h1, Except.map] at hP
          | ok lo =>
            simp only [h1, Except.map] at hP
            cases h2 : evalPureInt ctx.opEnv.exprFns env eMax with
            | error _ => simp [h2] at hP
            | ok hi =>
              simp only [h2, Except.ok.injEq, Prod.mk.injEq, Option.some.injEq] at hP
              rcases iv with ⟨lo', hi'⟩
              dsimp only at hP; rcases hP with ⟨rfl, rfl⟩
              have hE1 : evalIntExpr ctx.opEnv.exprFns (fun _ => true) env s1 eMin = .ok (lo, s1) :=
                (evalIntExpr_of_pure_ok_iff hp1).mpr ⟨h1, rfl⟩
              have hE2 : evalIntExpr ctx.opEnv.exprFns (fun _ => true) env s1 eMax = .ok (hi, s1) :=
                (evalIntExpr_of_pure_ok_iff hp2).mpr ⟨h2, rfl⟩
              simp [hE1, hE2]
  have hEvalStep : ∀ (s0 s1 : RuntimeState) (step : Int),
      evalOptIntExpr ctx.rtEnv.exprFns (fun _ => true) env s0 stepE? 1 = .ok (step, s1) ↔
      (OptStepEval ctx.opEnv.exprFns env stepE? step ∧ s1 = s0) := by
    intro s0 s1 step
    unfold evalOptIntExpr OptStepEval
    rw [ctx.hRef.exprFns_eq]
    cases hS : stepE? with
    | none => simp [eq_comm]
    | some e => exact evalIntExpr_of_pure_ok_iff (hpStep e hS)
  refine ⟨fun st' hEv => ?_, fun cctx => ?_⟩
  · cases hEv with
    | loop hMW hIv hStp hLI hRun =>
      rw [ctx.hRef.exprFns_eq] at hMW
      obtain ⟨hPMW, rfl⟩ := (evalIntExpr_of_pure_ok_iff hpMW).mp hMW
      obtain ⟨hPIv, rfl⟩ := (hEvalIv ..).mp hIv
      obtain ⟨hPStp, rfl⟩ := (hEvalStep ..).mp hStp
      obtain ⟨Inv, hInit, hFin, hStep⟩ := hBody _ _ _ _ hPMW hPIv hPStp hLI
      exact hFin st' ((hIters Inv _ _ hInit hStep).1 st' hRun)
  · obtain ⟨mw, step, iv, iters, hPMW, hPIv, hPStp, hLI⟩ := hHdrComplete cctx
    obtain ⟨Inv, hInit, _, hStep⟩ := hBody mw step iv iters hPMW hPIv hPStp hLI
    obtain ⟨st', hvRun⟩ := (hIters Inv iters st hInit hStep).2 cctx
    have hMW : evalIntExpr ctx.rtEnv.exprFns (fun _ => true) env st maxWorkers = .ok (mw, st) := by
      rw [ctx.hRef.exprFns_eq]; exact (evalIntExpr_of_pure_ok_iff hpMW).mpr ⟨hPMW, rfl⟩
    have hIv : evalIntervalExpr ctx.rtEnv.exprFns (fun _ => true) env st bounds = .ok (iv, st) :=
      (hEvalIv st st iv).mpr ⟨hPIv, rfl⟩
    have hStp : evalOptIntExpr ctx.rtEnv.exprFns (fun _ => true) env st stepE? 1 = .ok (step, st) :=
      (hEvalStep st st step).mpr ⟨hPStp, rfl⟩
    exact ⟨st', EvalStmtValid.loop hMW hIv hStp hLI hvRun⟩

end Slinky.Builder
