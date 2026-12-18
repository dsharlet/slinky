/-
Shared sequential completeness infrastructure:
1. `rtEnvValid`: wraps an arbitrary `RuntimeOpEnv` with the `EvalStmtValid` precondition
   so prior passes transport `EvalStmtValid` without modification.
2. `evalStmt_det`: determinism of sequential `EvalStmt` / `EvalStmts` / `EvalLoopIters`.
3. `SemInitStep` / `EvalStmtSemInit` / `evalStmt_to_semInit`: converts universal-`sems`
   `EvalStmt` success into a derivation recording that every `semaphoreWait` reads only
   semaphore pointers initialized by an earlier `semaphoreInit`.
4. `SemsRelInit`, `ValAllocLt`, `EnvAllocLt`, `InitSemsLt`, and `evalExpr_allocLt`.
-/

module

public import Slinky.Builder.StmtOpt.RemovePureDimsSlice
public import Slinky.Builder.Concurrency.SpecEnv

@[expose] public section

namespace Slinky.Builder

/-! ### Section 1: `rtEnvValid` Adapter & Determinism of `EvalStmt` -/

/-- Validated runtime environment wrapping every callback of `rtEnv` with a classical guard
    enforcing the `EvalStmtValid` precondition (`ValidCallArgs` and `opSpec` definedness). -/
noncomputable def rtEnvValid (opEnv : OpEnv) (spec : PipelineSpec) (rtEnv : RuntimeOpEnv) :
    RuntimeOpEnv where
  exprFns := rtEnv.exprFns
  ops opId :=
    match rtEnv.ops opId with
    | none => none
    | some cb =>
      some fun inBufs outBufs scalars h =>
        letI := Classical.propDecidable
        if ∃ f ∈ spec.funcs, ∃ se attrs opSpec,
            f.kind = .call opId se attrs ∧ opEnv.ops opId = some opSpec ∧
            ValidCallArgs f attrs inBufs outBufs h ∧
            (∀ (j : Nat) (ob : BufferVal), outBufs[j]? = some ob → ob.isNull = false → ob.isEmpty = false →
              ∀ c : Coord, ob.ContainsCoord c → (opSpec scalars (inBufs.map (readMathBuf h)) j c).isSome)
        then cb inBufs outBufs scalars h
        else .error (-999)

mutual
theorem EvalStmtValid.toRtEnvValid {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv}
    {env : Env} {st : RuntimeState} {s : Stmt} {out : EvalOutcome} :
    EvalStmtValid opEnv spec rtEnv env st s out → EvalStmt (rtEnvValid opEnv spec rtEnv) env st s out
  | .nop env st => .nop env st
  | @EvalStmtValid.call_ok _ _ _ env st st₁ opId inSyms outSyms sc attrs inBufs outBufs scalars cb h'
      hIn hOut hSc hOp hCb hValid => by
    obtain ⟨f, hf, se, opSpec, hKind, hOpSpec, hVArgs, hDef⟩ := hValid
    refine .call_ok hIn hOut hSc (by simp only [rtEnvValid, hOp]; rfl) ?_
    let := Classical.propDecidable
    have hCond : ∃ f' ∈ spec.funcs, ∃ se' attrs' opSpec',
        f'.kind = .call opId se' attrs' ∧ opEnv.ops opId = some opSpec' ∧
        ValidCallArgs f' attrs' inBufs outBufs st₁.heap ∧
        (∀ (j : Nat) (ob : BufferVal), outBufs[j]? = some ob → ob.isNull = false → ob.isEmpty = false →
          ∀ c : Coord, ob.ContainsCoord c → (opSpec' scalars (inBufs.map (readMathBuf st₁.heap)) j c).isSome) :=
      ⟨f, hf, se, attrs, opSpec, hKind, hOpSpec, hVArgs, hDef⟩
    simp only [hCond, ↓reduceIte]; exact hCb
  | .copy_ok h1 h2 h3 h4 => .copy_ok h1 h2 h3 h4
  | .let_stmt h1 h2 => .let_stmt h1 h2.toRtEnvValid
  | .block h => .block h.toRtEnvValid
  | .loop h1 h2 h3 h4 h5 => .loop h1 h2 h3 h4 h5.toRtEnvValid
  | .allocate_ok h1 h2 h3 h4 h5 h6 => .allocate_ok h1 h2 h3 h4 h5 h6.toRtEnvValid
  | .makeBuffer_ok h1 h2 h3 h4 h5 h6 => .makeBuffer_ok h1 h2 h3 h4 h5 h6.toRtEnvValid
  | .cloneBuffer h1 h2 => .cloneBuffer h1 h2.toRtEnvValid
  | .cropBuffer h1 h2 h3 => .cropBuffer h1 h2 h3.toRtEnvValid
  | .cropDim h1 h2 h3 => .cropDim h1 h2 h3.toRtEnvValid
  | .sliceBuffer h1 h2 h3 => .sliceBuffer h1 h2 h3.toRtEnvValid
  | .sliceDim h1 h2 h3 => .sliceDim h1 h2 h3.toRtEnvValid
  | .transpose h1 h2 => .transpose h1 h2.toRtEnvValid
  | .check_ok h1 h2 => .check_pass h1 h2

theorem EvalStmtsValid.toRtEnvValid {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv}
    {env : Env} {st : RuntimeState} {ss : List Stmt} {out : EvalOutcome} :
    EvalStmtsValid opEnv spec rtEnv env st ss out → EvalStmts (rtEnvValid opEnv spec rtEnv) env st ss out
  | .nil env st => .nil env st
  | .cons_ok h1 h2 => .cons_ok h1.toRtEnvValid h2.toRtEnvValid

theorem EvalLoopItersValid.toRtEnvValid {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv}
    {env : Env} {st : RuntimeState} {sym : Var} {body : Stmt} {iters : List Int} {out : EvalOutcome} :
    EvalLoopItersValid opEnv spec rtEnv env st sym body iters out →
    EvalLoopIters (rtEnvValid opEnv spec rtEnv) env st sym body iters out
  | .nil env st sym body => .nil env st sym body
  | .cons_ok h1 h2 => .cons_ok h1.toRtEnvValid h2.toRtEnvValid
end

theorem rtEnvValid_call_ok_spec {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv}
    {opId : OpId} {cbV : RuntimeCallback} {inBufs outBufs : List BufferVal}
    {scalars : List Int} {h h' : Heap}
    (hOp : (rtEnvValid opEnv spec rtEnv).ops opId = some cbV)
    (hCb : cbV inBufs outBufs scalars h = .ok h') :
    ∃ cb, rtEnv.ops opId = some cb ∧ cb inBufs outBufs scalars h = .ok h' ∧
      ∃ f ∈ spec.funcs, ∃ se attrs opSpec,
        f.kind = .call opId se attrs ∧ opEnv.ops opId = some opSpec ∧
        ValidCallArgs f attrs inBufs outBufs h ∧
        (∀ (j : Nat) (ob : BufferVal), outBufs[j]? = some ob → ob.isNull = false → ob.isEmpty = false →
          ∀ c : Coord, ob.ContainsCoord c → (opSpec scalars (inBufs.map (readMathBuf h)) j c).isSome) := by
  unfold rtEnvValid at hOp; dsimp only at hOp
  cases hRt : rtEnv.ops opId with
  | none => rw [hRt] at hOp; cases hOp
  | some cb =>
    rw [hRt, Option.some.injEq] at hOp; subst hOp
    dsimp only at hCb; split at hCb
    · exact ⟨cb, rfl, hCb, ‹_›⟩
    · cases hCb

section EvalDet
variable {rtEnv : RuntimeOpEnv}

private theorem evalMakeBufferBase_det {env : Env} {st0 : RuntimeState} {base? : Option Expr}
    {bv1 bv2 : Option RuntimeVal} {s1 s2 : RuntimeState}
    (ha : match (generalizing := false) base? with | none => bv1 = none ∧ s1 = st0 | some be => ∃ v, evalExpr rtEnv.exprFns (fun _ => true) env st0 be = .ok (v, s1) ∧ bv1 = some v)
    (hb : match (generalizing := false) base? with | none => bv2 = none ∧ s2 = st0 | some be => ∃ v, evalExpr rtEnv.exprFns (fun _ => true) env st0 be = .ok (v, s2) ∧ bv2 = some v) :
    bv1 = bv2 ∧ s1 = s2 := by
  cases base? with
  | none => rcases ha with ⟨rfl, rfl⟩; rcases hb with ⟨rfl, rfl⟩; exact ⟨rfl, rfl⟩
  | some _ =>
    obtain ⟨v1, h1, rfl⟩ := ha; obtain ⟨v2, h2, rfl⟩ := hb
    rw [h1, Except.ok.injEq, Prod.mk.injEq] at h2; rcases h2 with ⟨rfl, rfl⟩; exact ⟨rfl, rfl⟩

private theorem evalStmt_det_all :
    ∀ m : Nat,
      (∀ s : Stmt, sizeOf s ≤ m → ∀ {env st out₁ out₂},
        EvalStmt rtEnv env st s out₁ → EvalStmt rtEnv env st s out₂ → out₁ = out₂) ∧
      (∀ ss : List Stmt, sizeOf ss ≤ m → ∀ {env st out₁ out₂},
        EvalStmts rtEnv env st ss out₁ → EvalStmts rtEnv env st ss out₂ → out₁ = out₂) := by
  intro m; induction m using Nat.strong_induction_on with
  | ind m ih =>
    constructor
    · intro s hle env st out₁ out₂ h₁ h₂
      cases s with
      | nop => cases h₁; cases h₂; rfl
      | callStmt _ _ _ _ _ =>
        cases h₁ with
        | call_ok hIn1 hOut1 hSc1 hOp1 hCb1 =>
          cases h₂ with
          | call_ok hIn2 hOut2 hSc2 hOp2 hCb2 =>
            rw [hIn1, Except.ok.injEq] at hIn2; subst hIn2; rw [hOut1, Except.ok.injEq] at hOut2; subst hOut2
            rw [hSc1, Except.ok.injEq, Prod.mk.injEq] at hSc2; rcases hSc2 with ⟨rfl, rfl⟩
            rw [hOp1, Option.some.injEq] at hOp2; subst hOp2; rw [hCb1, Except.ok.injEq] at hCb2; subst hCb2; rfl
          | call_fail hIn2 hOut2 hSc2 hOp2 hCb2 _ =>
            rw [hIn1, Except.ok.injEq] at hIn2; subst hIn2; rw [hOut1, Except.ok.injEq] at hOut2; subst hOut2
            rw [hSc1, Except.ok.injEq, Prod.mk.injEq] at hSc2; rcases hSc2 with ⟨rfl, rfl⟩
            rw [hOp1, Option.some.injEq] at hOp2; subst hOp2; rw [hCb1] at hCb2; cases hCb2
        | call_fail hIn1 hOut1 hSc1 hOp1 hCb1 _ =>
          cases h₂ with
          | call_ok hIn2 hOut2 hSc2 hOp2 hCb2 =>
            rw [hIn1, Except.ok.injEq] at hIn2; subst hIn2; rw [hOut1, Except.ok.injEq] at hOut2; subst hOut2
            rw [hSc1, Except.ok.injEq, Prod.mk.injEq] at hSc2; rcases hSc2 with ⟨rfl, rfl⟩
            rw [hOp1, Option.some.injEq] at hOp2; subst hOp2; rw [hCb1] at hCb2; cases hCb2
          | call_fail hIn2 hOut2 hSc2 hOp2 hCb2 _ =>
            rw [hIn1, Except.ok.injEq] at hIn2; subst hIn2; rw [hOut1, Except.ok.injEq] at hOut2; subst hOut2
            rw [hSc1, Except.ok.injEq, Prod.mk.injEq] at hSc2; rcases hSc2 with ⟨rfl, rfl⟩
            rw [hOp1, Option.some.injEq] at hOp2; subst hOp2; rw [hCb1, Except.error.injEq] at hCb2; subst hCb2; rfl
      | copyStmt _ _ _ _ _ pad? =>
        cases h₁ with | copy_ok h1 h2 h3 h4 =>
          cases h₂ with | copy_ok g1 g2 g3 g4 =>
            rw [h1, Option.some.injEq] at g1; subst g1; rw [h2, Option.some.injEq] at g2; subst g2
            cases pad? with
            | none => subst h3; subst g3; rw [h4, Except.ok.injEq] at g4; subst g4; rfl
            | some pv =>
              obtain ⟨p1, hp1, rfl⟩ := h3; obtain ⟨p2, hp2, rfl⟩ := g3
              rw [hp1, Option.some.injEq] at hp2; subst hp2; rw [h4, Except.ok.injEq] at g4; subst g4; rfl
      | letStmt _ body _ _ _ =>
        cases h₁ with | let_stmt h1 hB1 => cases h₂ with | let_stmt g1 gB2 =>
          rw [h1, Except.ok.injEq, Prod.mk.injEq] at g1; rcases g1 with ⟨rfl, rfl⟩
          exact (ih _ (by simp at hle; omega)).1 body le_rfl hB1 gB2
      | block ss =>
        cases h₁ with | block hB1 => cases h₂ with | block hB2 =>
          exact (ih _ (by simp at hle; omega)).2 ss le_rfl hB1 hB2
      | loop sym _ _ _ body =>
        have ihB : ∀ {e s o1 o2}, EvalStmt rtEnv e s body o1 → EvalStmt rtEnv e s body o2 → o1 = o2 :=
          fun hA hB => (ih _ (by simp at hle; omega)).1 body le_rfl hA hB
        cases h₁ with | loop h1 h2 h3 h4 h5 => cases h₂ with | loop g1 g2 g3 g4 g5 =>
          rw [h1, Except.ok.injEq, Prod.mk.injEq] at g1; rcases g1 with ⟨rfl, rfl⟩
          rw [h2, Except.ok.injEq, Prod.mk.injEq] at g2; rcases g2 with ⟨rfl, rfl⟩
          rw [h3, Except.ok.injEq, Prod.mk.injEq] at g3; rcases g3 with ⟨rfl, rfl⟩
          rw [h4, Option.some.injEq] at g4; subst g4
          rename_i st1 st2 st3 _ _ _ iters
          clear h1 h2 h3 h4
          induction iters generalizing st3 with
          | nil => cases h5; cases g5; rfl
          | cons i rest ihI =>
            cases h5 with
            | cons_ok ha1 hb1 => cases g5 with
              | cons_ok ha2 hb2 => have hE := ihB ha1 ha2; injection hE with hS; subst hS; exact ihI hb1 hb2
              | cons_fail ha2 => have hE := ihB ha1 ha2; cases hE
            | cons_fail ha1 => cases g5 with
              | cons_ok ha2 _ => have hE := ihB ha1 ha2; cases hE
              | cons_fail ha2 => exact ihB ha1 ha2
      | allocate _ _ _ _ body =>
        have ihB : ∀ {e s o1 o2}, EvalStmt rtEnv e s body o1 → EvalStmt rtEnv e s body o2 → o1 = o2 :=
          fun hA hB => (ih _ (by simp at hle; omega)).1 body le_rfl hA hB
        cases h₁ with
        | allocate_ok h1 h2 h3 h4 h5 h6 => cases h₂ with
          | allocate_ok g1 g2 _ _ g5 g6 =>
            rw [h1, Except.ok.injEq, Prod.mk.injEq] at g1; rcases g1 with ⟨rfl, rfl⟩
            rw [h2, Except.ok.injEq, Prod.mk.injEq] at g2; rcases g2 with ⟨rfl, rfl⟩
            rw [h5, Prod.mk.injEq, Prod.mk.injEq] at g5; rcases g5 with ⟨rfl, rfl, rfl⟩; rw [ihB h6 g6]
          | allocate_fail g1 g2 g3 =>
            rw [h1, Except.ok.injEq, Prod.mk.injEq] at g1; rcases g1 with ⟨rfl, rfl⟩
            rw [h2, Except.ok.injEq, Prod.mk.injEq] at g2; rcases g2 with ⟨rfl, rfl⟩
            rcases g3 with hLt | hF <;> [omega; (rw [h4] at hF; cases hF)]
        | allocate_fail h1 h2 h3 => cases h₂ with
          | allocate_ok g1 g2 g3 g4 _ _ =>
            rw [h1, Except.ok.injEq, Prod.mk.injEq] at g1; rcases g1 with ⟨rfl, rfl⟩
            rw [h2, Except.ok.injEq, Prod.mk.injEq] at g2; rcases g2 with ⟨rfl, rfl⟩
            rcases h3 with hLt | hF <;> [omega; (rw [g4] at hF; cases hF)]
          | allocate_fail g1 g2 _ =>
            rw [h1, Except.ok.injEq, Prod.mk.injEq] at g1; rcases g1 with ⟨rfl, rfl⟩
            rw [h2, Except.ok.injEq, Prod.mk.injEq] at g2; rcases g2 with ⟨rfl, rfl⟩; rfl
      | makeBuffer _ base? _ _ body =>
        have ihB : ∀ {e s o1 o2}, EvalStmt rtEnv e s body o1 → EvalStmt rtEnv e s body o2 → o1 = o2 :=
          fun hA hB => (ih _ (by simp at hle; omega)).1 body le_rfl hA hB
        cases h₁ with
        | makeBuffer_ok h1 h2 h3 h4 h5 h6 => cases h₂ with
          | makeBuffer_ok g1 g2 g3 g4 _ g6 =>
            rw [h1, Except.ok.injEq, Prod.mk.injEq] at g1; rcases g1 with ⟨rfl, rfl⟩
            obtain ⟨rfl, rfl⟩ := evalMakeBufferBase_det h2 g2
            rw [h3, Except.ok.injEq, Prod.mk.injEq] at g3; rcases g3 with ⟨rfl, rfl⟩
            rw [h4, Except.ok.injEq] at g4; subst g4; exact ihB h6 g6
          | makeBuffer_fail g1 g2 g3 g4 g5 =>
            rw [h1, Except.ok.injEq, Prod.mk.injEq] at g1; rcases g1 with ⟨rfl, rfl⟩
            obtain ⟨rfl, rfl⟩ := evalMakeBufferBase_det h2 g2
            rw [h3, Except.ok.injEq, Prod.mk.injEq] at g3; rcases g3 with ⟨rfl, rfl⟩
            rw [h4, Except.ok.injEq] at g4; subst g4; rw [h5] at g5; cases g5
        | makeBuffer_fail h1 h2 h3 h4 h5 => cases h₂ with
          | makeBuffer_ok g1 g2 g3 g4 g5 _ =>
            rw [h1, Except.ok.injEq, Prod.mk.injEq] at g1; rcases g1 with ⟨rfl, rfl⟩
            obtain ⟨rfl, rfl⟩ := evalMakeBufferBase_det h2 g2
            rw [h3, Except.ok.injEq, Prod.mk.injEq] at g3; rcases g3 with ⟨rfl, rfl⟩
            rw [h4, Except.ok.injEq] at g4; subst g4; rw [h5] at g5; cases g5
          | makeBuffer_fail g1 g2 g3 _ _ =>
            rw [h1, Except.ok.injEq, Prod.mk.injEq] at g1; rcases g1 with ⟨rfl, rfl⟩
            obtain ⟨rfl, rfl⟩ := evalMakeBufferBase_det h2 g2
            rw [h3, Except.ok.injEq, Prod.mk.injEq] at g3; rcases g3 with ⟨rfl, rfl⟩; rfl
      | cloneBuffer _ _ body =>
        cases h₁ with | cloneBuffer h1 h2 => cases h₂ with | cloneBuffer g1 g2 =>
          rw [h1, Option.some.injEq] at g1; subst g1; exact (ih _ (by simp at hle; omega)).1 body le_rfl h2 g2
      | cropBuffer _ _ _ body =>
        cases h₁ with | cropBuffer h1 h2 h3 => cases h₂ with | cropBuffer g1 g2 g3 =>
          rw [h1, Option.some.injEq] at g1; subst g1; rw [h2, Except.ok.injEq, Prod.mk.injEq] at g2; rcases g2 with ⟨rfl, rfl⟩
          exact (ih _ (by simp at hle; omega)).1 body le_rfl h3 g3
      | cropDim _ _ _ _ body =>
        cases h₁ with | cropDim h1 h2 h3 => cases h₂ with | cropDim g1 g2 g3 =>
          rw [h1, Option.some.injEq] at g1; subst g1; rw [h2, Except.ok.injEq, Prod.mk.injEq] at g2; rcases g2 with ⟨rfl, rfl⟩
          exact (ih _ (by simp at hle; omega)).1 body le_rfl h3 g3
      | sliceBuffer _ _ _ body =>
        cases h₁ with | sliceBuffer h1 h2 h3 => cases h₂ with | sliceBuffer g1 g2 g3 =>
          rw [h1, Option.some.injEq] at g1; subst g1; rw [h2, Except.ok.injEq, Prod.mk.injEq] at g2; rcases g2 with ⟨rfl, rfl⟩
          exact (ih _ (by simp at hle; omega)).1 body le_rfl h3 g3
      | sliceDim _ _ _ _ body =>
        cases h₁ with | sliceDim h1 h2 h3 => cases h₂ with | sliceDim g1 g2 g3 =>
          rw [h1, Option.some.injEq] at g1; subst g1; rw [h2, Except.ok.injEq, Prod.mk.injEq] at g2; rcases g2 with ⟨rfl, rfl⟩
          exact (ih _ (by simp at hle; omega)).1 body le_rfl h3 g3
      | transpose _ _ _ body =>
        cases h₁ with | transpose h1 h2 => cases h₂ with | transpose g1 g2 =>
          rw [h1, Option.some.injEq] at g1; subst g1; exact (ih _ (by simp at hle; omega)).1 body le_rfl h2 g2
      | async _ task body =>
        cases h₁ with | async_seq h1 h2 => cases h₂ with | async_seq g1 g2 =>
          have hT := (ih _ (by simp at hle; omega)).1 task le_rfl h1 g1; subst hT
          rw [(ih _ (by simp at hle; omega)).1 body le_rfl h2 g2]
      | check _ =>
        cases h₁ with
        | check_pass h1 h2 => cases h₂ with
          | check_pass g1 _ => rw [h1, Except.ok.injEq, Prod.mk.injEq] at g1; rcases g1 with ⟨rfl, rfl⟩; rfl
          | check_fail g1 g2 => rw [h1, Except.ok.injEq, Prod.mk.injEq] at g1; rcases g1 with ⟨rfl, rfl⟩; rw [h2] at g2; cases g2
        | check_fail h1 h2 => cases h₂ with
          | check_pass g1 g2 => rw [h1, Except.ok.injEq, Prod.mk.injEq] at g1; rcases g1 with ⟨rfl, rfl⟩; rw [h2] at g2; cases g2
          | check_fail g1 _ => rw [h1, Except.ok.injEq, Prod.mk.injEq] at g1; rcases g1 with ⟨rfl, rfl⟩; rfl
    · intro ss hle env st out₁ out₂ h₁ h₂
      cases ss with
      | nil => cases h₁; cases h₂; rfl
      | cons s rest =>
        cases h₁ with
        | cons_ok ha1 hb1 => cases h₂ with
          | cons_ok ha2 hb2 =>
            have hE := (ih _ (by simp at hle; omega)).1 s le_rfl ha1 ha2
            injection hE with hSt; subst hSt
            exact (ih _ (by simp at hle; omega)).2 rest le_rfl hb1 hb2
          | cons_fail ha2 => have hE := (ih _ (by simp at hle; omega)).1 s le_rfl ha1 ha2; cases hE
        | cons_fail ha1 => cases h₂ with
          | cons_ok ha2 _ => have hE := (ih _ (by simp at hle; omega)).1 s le_rfl ha1 ha2; cases hE
          | cons_fail ha2 => exact (ih _ (by simp at hle; omega)).1 s le_rfl ha1 ha2

/-- Determinism of `EvalStmt` for any fixed `rtEnv`. -/
theorem evalStmt_det {env : Env} {st : RuntimeState} {s : Stmt} {out₁ out₂ : EvalOutcome}
    (h₁ : EvalStmt rtEnv env st s out₁) (h₂ : EvalStmt rtEnv env st s out₂) : out₁ = out₂ :=
  (evalStmt_det_all (sizeOf s)).1 s le_rfl h₁ h₂

end EvalDet

/-! ### Section 2: `EvalStmtSemInit` & `evalStmt_to_semInit` -/

/-- Exact check-step semaphore initialization specification for `isSyncCheckExpr cond = true`. -/
inductive SemInitStep (fnEnv : PureExprEnv) (env : Env) (st : RuntimeState)
    (initSems : BufPtr → Prop) : Expr → RuntimeState → (BufPtr → Prop) → Prop where
  | pure {cond : Expr} {v : RuntimeVal} :
      isPureExpr cond = true →
      evalExpr fnEnv (fun _ => true) env st cond = .ok (v, st) →
      v.isTruthy = true →
      SemInitStep fnEnv env st initSems cond st initSems
  | semInit {semE : Expr} {cntE? : Option Expr} {p : BufPtr} {cnt : Int} :
      isPureExpr semE = true →
      isPureOptExpr cntE? = true →
      evalExpr fnEnv (fun _ => true) env st semE = .ok (.ptr (some p), st) →
      evalOptIntExpr fnEnv (fun _ => true) env st cntE? 0 = .ok (cnt, st) →
      SemInitStep fnEnv env st initSems
        (.intrinsic .semaphoreInit [some semE, cntE?])
        { st with sems := st.sems.set p cnt }
        (fun q => initSems q ∨ q = p)
  | semSignal {args : List (Option Expr)} {pairs : List (BufPtr × Int)} :
      isPureExprOptList args = true →
      evalSemPairs fnEnv (fun _ => true) env st .semaphoreSignal args = .ok (pairs, st) →
      SemInitStep fnEnv env st initSems
        (.intrinsic .semaphoreSignal args)
        { st with sems := pairs.foldl (fun s (p, c) => s.add p c) st.sems }
        initSems
  | semWait {args : List (Option Expr)} {pairs : List (BufPtr × Int)} :
      isPureExprOptList args = true →
      evalSemPairs fnEnv (fun _ => true) env st .semaphoreWait args = .ok (pairs, st) →
      (∀ p c, (p, c) ∈ pairs → initSems p) →
      pairs.all (fun (p, c) => st.sems p ≥ c) = true →
      SemInitStep fnEnv env st initSems
        (.intrinsic .semaphoreWait args)
        { st with sems := pairs.foldl (fun s (p, c) => s.add p (-c)) st.sems }
        initSems

mutual
/-- Succeeding `EvalStmt` derivation (closure-free, async-free) tracking `initSems` so every
    `semaphoreWait` is witnessed to read only initialized semaphore pointers. -/
inductive EvalStmtSemInit (rtEnv : RuntimeOpEnv) :
    Env → RuntimeState → (BufPtr → Prop) → Stmt → RuntimeState → (BufPtr → Prop) → Prop where
  | nop (env : Env) (st : RuntimeState) (I : BufPtr → Prop) :
      EvalStmtSemInit rtEnv env st I .nop st I
  | call_ok {env st I opId ins outs sc attrs inBufs outBufs scalars cb h'} :
      lookupBuffers env ins = .ok inBufs →
      lookupBuffers env outs = .ok outBufs →
      evalIntExprList rtEnv.exprFns (fun _ => true) env st sc = .ok (scalars, st) →
      rtEnv.ops opId = some cb →
      cb inBufs outBufs scalars st.heap = .ok h' →
      EvalStmtSemInit rtEnv env st I (.callStmt opId ins outs sc attrs) { st with heap := h' } I
  | copy_ok {env st st' I cid src srcX dst dstX pad? srcBuf dstBuf padBuf?} :
      env.lookupBuf src = some srcBuf →
      env.lookupBuf dst = some dstBuf →
      (match pad? with | none => padBuf? = none | some pv => ∃ pb, env.lookupBuf pv = some pb ∧ padBuf? = some pb) →
      execCopyStmt rtEnv.exprFns (fun _ => true) env st srcBuf srcX dstBuf dstX padBuf? = .ok st' →
      EvalStmtSemInit rtEnv env st I (.copyStmt cid src srcX dst dstX pad?) st' I
  | let_stmt {env env₁ st st' I I' lets body isCo maxS} :
      evalLetExprBindings rtEnv.exprFns (fun _ => true) env st lets = .ok (env₁, st) →
      EvalStmtSemInit rtEnv env₁ st I body st' I' →
      EvalStmtSemInit rtEnv env st I (.letStmt lets body false isCo maxS) st' I'
  | block {env st st' I I' ss} :
      EvalStmtsSemInit rtEnv env st I ss st' I' →
      EvalStmtSemInit rtEnv env st I (.block ss) st' I'
  | loop {env st st' I I' sym mw bounds step? body mwV stepV iv iters} :
      evalIntExpr rtEnv.exprFns (fun _ => true) env st mw = .ok (mwV, st) →
      evalIntervalExpr rtEnv.exprFns (fun _ => true) env st bounds = .ok (iv, st) →
      evalOptIntExpr rtEnv.exprFns (fun _ => true) env st step? 1 = .ok (stepV, st) →
      loopIters iv stepV = some iters →
      EvalLoopItersSemInit rtEnv env st I sym body iters st' I' →
      EvalStmtSemInit rtEnv env st I (.loop sym mw bounds step? body) st' I'
  | allocate_ok {env st stB I I' sym storage es dims body elemSize rawDims id buf hAlloc} :
      evalIntExpr rtEnv.exprFns (fun _ => true) env st es = .ok (elemSize, st) →
      evalDimExprs rtEnv.exprFns (fun _ => true) env st dims 1 DimVal.unfolded = .ok (rawDims, st) →
      elemSize ≥ 0 →
      (dropTrailingBroadcasts rawDims).all (fun d => d.allocExtent ≥ 0) = true →
      st.heap.alloc (dropTrailingBroadcasts rawDims) elemSize storage = (id, buf, hAlloc) →
      EvalStmtSemInit rtEnv (env.set sym (.buf buf)) { st with heap := hAlloc } I body stB I' →
      EvalStmtSemInit rtEnv env st I (.allocate sym storage es dims body)
        { stB with heap := stB.heap.freeIfAlive id } I'
  | makeBuffer_ok {env st st' I I' sym base? es? dims body elemSize baseVal? rawDims buf} :
      evalOptIntExpr rtEnv.exprFns (fun _ => true) env st es? 0 = .ok (elemSize, st) →
      (match base? with | none => baseVal? = none | some be => ∃ bv, evalExpr rtEnv.exprFns (fun _ => true) env st be = .ok (bv, st) ∧ baseVal? = some bv) →
      evalDimExprs rtEnv.exprFns (fun _ => true) env st dims 1 DimVal.unfolded = .ok (rawDims, st) →
      buildMakeBufferVal baseVal? elemSize rawDims = .ok buf →
      buf.validate = true →
      EvalStmtSemInit rtEnv (env.set sym (.buf buf)) st I body st' I' →
      EvalStmtSemInit rtEnv env st I (.makeBuffer sym base? es? dims body) st' I'
  | cloneBuffer {env st st' I I' sym src body srcBuf} :
      env.lookupBuf src = some srcBuf →
      EvalStmtSemInit rtEnv (env.set sym (.buf srcBuf.clone)) st I body st' I' →
      EvalStmtSemInit rtEnv env st I (.cloneBuffer sym src body) st' I'
  | cropBuffer {env st st' I I' sym src bounds body srcBuf evalBounds} :
      env.lookupBuf src = some srcBuf →
      evalOptIntervalList rtEnv.exprFns (fun _ => true) env st bounds = .ok (evalBounds, st) →
      EvalStmtSemInit rtEnv (env.set sym (.buf (srcBuf.cropBuffer evalBounds))) st I body st' I' →
      EvalStmtSemInit rtEnv env st I (.cropBuffer sym src bounds body) st' I'
  | cropDim {env st st' I I' sym src dim bounds body srcBuf iv} :
      env.lookupBuf src = some srcBuf →
      evalIntervalExprWithDefault rtEnv.exprFns (fun _ => true) env st bounds (srcBuf.dim dim).bounds = .ok (iv, st) →
      EvalStmtSemInit rtEnv (env.set sym (.buf (srcBuf.cropDim dim iv.min iv.max))) st I body st' I' →
      EvalStmtSemInit rtEnv env st I (.cropDim sym src dim bounds body) st' I'
  | sliceBuffer {env st st' I I' sym src atC body srcBuf vals} :
      env.lookupBuf src = some srcBuf →
      evalOptIntExprList rtEnv.exprFns (fun _ => true) env st atC = .ok (vals, st) →
      EvalStmtSemInit rtEnv (env.set sym (.buf (srcBuf.sliceBuffer vals))) st I body st' I' →
      EvalStmtSemInit rtEnv env st I (.sliceBuffer sym src atC body) st' I'
  | sliceDim {env st st' I I' sym src dim atC body srcBuf atVal} :
      env.lookupBuf src = some srcBuf →
      evalIntExpr rtEnv.exprFns (fun _ => true) env st atC = .ok (atVal, st) →
      EvalStmtSemInit rtEnv (env.set sym (.buf (srcBuf.sliceDim dim atVal))) st I body st' I' →
      EvalStmtSemInit rtEnv env st I (.sliceDim sym src dim atC body) st' I'
  | transpose {env st st' I I' sym src dims body srcBuf} :
      env.lookupBuf src = some srcBuf →
      EvalStmtSemInit rtEnv (env.set sym (.buf (srcBuf.transpose dims))) st I body st' I' →
      EvalStmtSemInit rtEnv env st I (.transpose sym src dims body) st' I'
  | check_ok {env st st' I I' cond} :
      SemInitStep rtEnv.exprFns env st I cond st' I' →
      EvalStmtSemInit rtEnv env st I (.check cond) st' I'

inductive EvalStmtsSemInit (rtEnv : RuntimeOpEnv) :
    Env → RuntimeState → (BufPtr → Prop) → List Stmt → RuntimeState → (BufPtr → Prop) → Prop where
  | nil (env : Env) (st : RuntimeState) (I : BufPtr → Prop) :
      EvalStmtsSemInit rtEnv env st I [] st I
  | cons {env st st₁ st₂ I I₁ I₂ s rest} :
      EvalStmtSemInit rtEnv env st I s st₁ I₁ →
      EvalStmtsSemInit rtEnv env st₁ I₁ rest st₂ I₂ →
      EvalStmtsSemInit rtEnv env st I (s :: rest) st₂ I₂

inductive EvalLoopItersSemInit (rtEnv : RuntimeOpEnv) :
    Env → RuntimeState → (BufPtr → Prop) → Var → Stmt → List Int → RuntimeState → (BufPtr → Prop) → Prop where
  | nil (env : Env) (st : RuntimeState) (I : BufPtr → Prop) (sym : Var) (body : Stmt) :
      EvalLoopItersSemInit rtEnv env st I sym body [] st I
  | cons {env st st₁ st₂ I I₁ I₂ sym body i rest} :
      EvalStmtSemInit rtEnv (env.set sym (.int i)) st I body st₁ I₁ →
      EvalLoopItersSemInit rtEnv env st₁ I₁ sym body rest st₂ I₂ →
      EvalLoopItersSemInit rtEnv env st I sym body (i :: rest) st₂ I₂
end

theorem pure_eval_eq_st {α : Type} {st st' : RuntimeState} {a : α}
    {f : RuntimeState → Except EvalError (α × RuntimeState)}
    (hPure : ∀ s₁ s₂, f s₁ = (f s₂).map fun (v, _) => (v, s₁))
    (hEv : f st = .ok (a, st')) :
    st = st' ∧ ∀ s₂, f s₂ = .ok (a, s₂) := by
  have h1 := hPure st st; rw [hEv] at h1; simp only [Except.map, Except.ok.injEq, Prod.mk.injEq] at h1
  exact ⟨h1.2.symm, fun s₂ => by rw [hPure s₂ st, hEv]; rfl⟩

private noncomputable def patchSems (I : BufPtr → Prop) (sRef sAlt : Semaphores) (delta : BufPtr → Int) : Semaphores :=
  fun p => letI := Classical.propDecidable; if I p then sRef p else sAlt p + delta p

private theorem foldl_sems_add_apply (sign : Int) :
    ∀ (ps : List (BufPtr × Int)) (s : Semaphores) (q : BufPtr),
      (ps.foldl (fun acc (p, c) => acc.add p (sign * c)) s) q =
        s q + ps.foldl (fun acc (p, c) => if q == p then acc + sign * c else acc) 0
  | [], s, q => by simp
  | (p, c) :: rest, s, q => by
    simp only [List.foldl_cons, foldl_sems_add_apply sign rest]
    have hShift : ∀ (xs : List (BufPtr × Int)) (a b : Int),
        xs.foldl (fun acc (p, c) => if q == p then acc + sign * c else acc) (a + b) =
        a + xs.foldl (fun acc (p, c) => if q == p then acc + sign * c else acc) b := by
      intro xs; induction xs with
      | nil => intros; rfl
      | cons r rs ih =>
        intro a b; rcases r with ⟨p', c'⟩; simp only [List.foldl_cons]
        by_cases hqp : q = p'
        · subst hqp; simp only [beq_self_eq_true, ↓reduceIte, Int.add_assoc]; exact ih a _
        · simp only [beq_false_of_ne hqp, Bool.false_eq_true, ↓reduceIte]; exact ih a b
    by_cases hEq : q = p
    · subst hEq; simp only [Semaphores.add, beq_self_eq_true, ↓reduceIte, Int.zero_add]
      have hS := hShift rest (sign * c) 0; simp only [Int.add_zero] at hS
      rw [hS, Int.add_assoc]
    · simp only [Semaphores.add, beq_false_of_ne hEq, Bool.false_eq_true, ↓reduceIte]

private theorem evalSemPairs_pure_transfer {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {env : Env} {st₁ st₂ : RuntimeState} {fn : Intrinsic} {args : List (Option Expr)}
    {pairs : List (BufPtr × Int)} {st₁' : RuntimeState}
    (hP : isPureExprOptList args = true)
    (hEv : evalSemPairs fnEnv td env st₁ fn args = .ok (pairs, st₁')) :
    st₁ = st₁' ∧ evalSemPairs fnEnv td env st₂ fn args = .ok (pairs, st₂) := by
  suffices hAll : ∀ n : Nat, ∀ args : List (Option Expr), args.length ≤ n →
      ∀ {st₁ st₁' pairs}, isPureExprOptList args = true →
      evalSemPairs fnEnv td env st₁ fn args = .ok (pairs, st₁') →
      st₁ = st₁' ∧ evalSemPairs fnEnv td env st₂ fn args = .ok (pairs, st₂) from
    hAll args.length args le_rfl hP hEv
  intro n; induction n using Nat.strong_induction_on with
  | ind n ih =>
    intro args hle st₁ st₁' pairs hP hEv
    cases args with
    | nil =>
      simp only [evalSemPairs, Except.ok.injEq, Prod.mk.injEq] at hEv; rcases hEv with ⟨rfl, rfl⟩
      exact ⟨rfl, by simp [evalSemPairs]⟩
    | cons a rest =>
      cases a with
      | none => simp [evalSemPairs] at hEv
      | some semE =>
        cases rest with
        | nil => simp [evalSemPairs] at hEv
        | cons cntE? tail =>
          simp only [isPureExprOptList, Bool.and_eq_true] at hP
          simp only [evalSemPairs, bind, Except.bind] at hEv ⊢
          cases h1 : evalExpr fnEnv td env st₁ semE with
          | error _ => rw [h1] at hEv; cases hEv
          | ok q1 =>
            rcases q1 with ⟨sv, s1⟩; rw [h1] at hEv; dsimp only at hEv
            obtain ⟨rfl, h1T⟩ := pure_eval_eq_st (fun a b => evalExpr_of_isPure fnEnv td td env a b semE hP.1) h1
            rw [h1T st₂]; dsimp only
            cases sv with
            | ptr op =>
              cases op with
              | none => cases hEv
              | some bp =>
                dsimp only at hEv ⊢
                cases cntE? with
                | none =>
                  dsimp only at hEv ⊢
                  simp only [isPureExprOptList] at hP
                  cases hM : evalSemPairs fnEnv td env st₁ fn tail with
                  | error _ => rw [hM] at hEv; cases hEv
                  | ok qm =>
                    rcases qm with ⟨ms, sm⟩; rw [hM] at hEv; simp only [Except.ok.injEq, Prod.mk.injEq] at hEv
                    rcases hEv with ⟨rfl, rfl⟩
                    obtain ⟨rfl, hM'⟩ := ih tail.length (by simp at hle; omega) tail le_rfl hP.2 hM
                    rw [hM']; exact ⟨rfl, rfl⟩
                | some ce =>
                  dsimp only at hEv ⊢; simp only [isPureExprOptList, Bool.and_eq_true] at hP
                  cases hC : evalExpr fnEnv td env st₁ ce with
                  | error _ => rw [hC] at hEv; cases hEv
                  | ok qc =>
                    rcases qc with ⟨cv, sc⟩; rw [hC] at hEv; dsimp only at hEv
                    obtain ⟨rfl, hCT⟩ := pure_eval_eq_st (fun a b => evalExpr_of_isPure fnEnv td td env a b ce hP.2.1) hC
                    rw [hCT st₂]; dsimp only
                    cases cv with
                    | int cnt =>
                      dsimp only at hEv ⊢
                      cases hM : evalSemPairs fnEnv td env st₁ fn tail with
                      | error _ => rw [hM] at hEv; cases hEv
                      | ok qm =>
                        rcases qm with ⟨ms, sm⟩; rw [hM] at hEv; simp only [Except.ok.injEq, Prod.mk.injEq] at hEv
                        rcases hEv with ⟨rfl, rfl⟩
                        obtain ⟨rfl, hM'⟩ := ih tail.length (by simp at hle; omega) tail le_rfl hP.2.2 hM
                        rw [hM']; exact ⟨rfl, rfl⟩
                    | _ => cases hEv
            | _ => cases hEv

private theorem evalCheck_to_semInit {rtEnv : RuntimeOpEnv} {env : Env} {st st₁ : RuntimeState}
    {cond : Expr} {v : RuntimeVal} {I : BufPtr → Prop}
    (hSync : isSyncCheckExpr cond = true)
    (hEv : evalExpr rtEnv.exprFns (fun _ => true) env st cond = .ok (v, st₁))
    (hTr : v.isTruthy = true)
    (hAll : ∀ sems', (∀ p, I p → sems' p = st.sems p) →
      ∃ st₁', EvalStmt rtEnv env { st with sems := sems' } (.check cond) (.ok st₁')) :
    ∃ (I' : BufPtr → Prop) (delta : BufPtr → Int),
      SemInitStep rtEnv.exprFns env st I cond st₁ I' ∧ (∀ p, I p → I' p) ∧
      (∀ sems', (∀ p, I p → sems' p = st.sems p) →
        EvalStmt rtEnv env { st with sems := sems' } (.check cond)
          (.ok { st₁ with sems := patchSems I' st₁.sems sems' delta })) := by
  unfold isSyncCheckExpr at hSync; simp only [Bool.or_eq_true] at hSync
  rcases hSync with hPure | hSem
  · obtain ⟨rfl, hT⟩ := pure_eval_eq_st (fun a b => evalExpr_of_isPure _ _ _ env a b cond hPure) hEv
    refine ⟨I, fun _ => 0, .pure hPure hEv hTr, fun _ h => h, fun sems' hAg => ?_⟩
    have hZ : patchSems I st.sems sems' (fun _ => 0) = sems' := by
      funext p; by_cases hp : I p <;> simp [patchSems, hp, hAg]
    rw [hZ]; exact .check_pass (hT _) hTr
  · cases cond with
    | intrinsic fn args =>
      simp only [Bool.and_eq_true] at hSem
      cases fn with
      | semaphoreInit =>
        rcases args with _ | ⟨_ | semE, _ | ⟨cntE?, _ | _⟩⟩ <;> try (simp [evalExpr] at hEv; done)
        simp only [isPureExprOptList, Bool.and_eq_true] at hSem; simp only [evalExpr, bind, Except.bind] at hEv
        cases hS : evalExpr rtEnv.exprFns (fun _ => true) env st semE with
        | error _ => rw [hS] at hEv; cases hEv
        | ok qs =>
          rcases qs with ⟨sv, s1⟩; rw [hS] at hEv; dsimp only at hEv
          obtain ⟨rfl, hST⟩ := pure_eval_eq_st (fun a b => evalExpr_of_isPure _ _ _ env a b semE hSem.2.1) hS
          cases sv with
          | ptr op =>
            cases op with
            | none => cases hEv
            | some p =>
              dsimp only at hEv
              have ⟨cnt, hCntOk, hSt1Eq, hCntPure⟩ :
                  ∃ cnt, evalOptIntExpr rtEnv.exprFns (fun _ => true) env st cntE? 0 = .ok (cnt, st) ∧
                    st₁ = { st with sems := st.sems.set p cnt } ∧ isPureOptExpr cntE? = true := by
                cases cntE? with
                | none => simp only [Except.ok.injEq, Prod.mk.injEq] at hEv; rcases hEv with ⟨_, rfl⟩; exact ⟨0, rfl, rfl, rfl⟩
                | some ce =>
                  dsimp only at hEv
                  simp only [isPureExprOptList, Bool.and_true] at hSem
                  cases hC : evalExpr rtEnv.exprFns (fun _ => true) env st ce with
                  | error _ => rw [hC] at hEv; cases hEv
                  | ok qc =>
                    rcases qc with ⟨cv, sc⟩; rw [hC] at hEv; dsimp only at hEv
                    obtain ⟨rfl, _⟩ := pure_eval_eq_st (fun a b => evalExpr_of_isPure _ _ _ env a b ce hSem.2.2) hC
                    cases cv with
                    | int n =>
                      simp only [Except.ok.injEq, Prod.mk.injEq] at hEv; rcases hEv with ⟨_, rfl⟩
                      exact ⟨n, by simp [evalOptIntExpr, evalIntExpr, bind, Except.bind, hC], rfl, hSem.2.2⟩
                    | _ => cases hEv
              subst hSt1Eq
              refine ⟨fun q => I q ∨ q = p, fun _ => 0, .semInit hSem.2.1 hCntPure hS hCntOk, fun _ => Or.inl, fun sems' hAg => ?_⟩
              have hEv' : evalExpr rtEnv.exprFns (fun _ => true) env { st with sems := sems' }
                  (.intrinsic .semaphoreInit [some semE, cntE?]) = .ok (.int 1, { st with sems := sems'.set p cnt }) := by
                simp only [evalExpr, bind, Except.bind, hST { st with sems := sems' }]
                cases cntE? with
                | none => simp [evalOptIntExpr] at hCntOk; subst hCntOk; rfl
                | some ce =>
                  simp only [evalOptIntExpr, evalIntExpr, bind, Except.bind] at hCntOk
                  cases hC : evalExpr rtEnv.exprFns (fun _ => true) env st ce with
                  | error _ => rw [hC] at hCntOk; cases hCntOk
                  | ok qc =>
                    rcases qc with ⟨cv, sc⟩; rw [hC] at hCntOk
                    obtain ⟨rfl, hCT⟩ := pure_eval_eq_st (fun a b => evalExpr_of_isPure _ _ _ env a b ce hCntPure) hC
                    cases cv with
                    | int n =>
                      simp only [Except.ok.injEq, Prod.mk.injEq] at hCntOk; rcases hCntOk with ⟨rfl, _⟩
                      simp [hCT { st with sems := sems' }]
                    | _ => cases hCntOk
              have hSemsEq : patchSems (fun q => I q ∨ q = p) (st.sems.set p cnt) sems' (fun _ => 0) = sems'.set p cnt := by
                funext q; simp only [patchSems, Semaphores.set, beq_iff_eq, Int.add_zero]
                by_cases hqp : q = p
                · subst hqp; simp
                · by_cases hI : I q <;> simp [hqp, hI, hAg]
              rw [hSemsEq]; exact .check_pass hEv' rfl
          | _ => cases hEv
      | semaphoreSignal =>
        simp only [evalExpr, bind, Except.bind] at hEv
        cases hPs : evalSemPairs rtEnv.exprFns (fun _ => true) env st .semaphoreSignal args with
        | error _ => rw [hPs] at hEv; cases hEv
        | ok qp =>
          rcases qp with ⟨pairs, s1⟩; rw [hPs] at hEv; simp only [Except.ok.injEq, Prod.mk.injEq] at hEv; rcases hEv with ⟨_, rfl⟩
          obtain ⟨rfl, _⟩ := evalSemPairs_pure_transfer (st₂ := st) hSem.2 hPs
          let delta : BufPtr → Int := fun q => pairs.foldl (fun acc (p, c) => if q == p then acc + 1 * c else acc) 0
          refine ⟨I, delta, .semSignal hSem.2 hPs, fun _ h => h, fun sems' hAg => ?_⟩
          have ⟨_, hPs'⟩ := evalSemPairs_pure_transfer (st₂ := { st with sems := sems' }) hSem.2 hPs
          have hEv' : evalExpr rtEnv.exprFns (fun _ => true) env { st with sems := sems' } (.intrinsic .semaphoreSignal args) =
              .ok (.int 1, { st with sems := pairs.foldl (fun s (p, c) => s.add p c) sems' }) := by
            simp [evalExpr, bind, Except.bind, hPs']
          have hSemsEq : patchSems I (pairs.foldl (fun s (p, c) => s.add p c) st.sems) sems' delta =
              pairs.foldl (fun s (p, c) => s.add p c) sems' := by
            funext q
            have hF1 := foldl_sems_add_apply 1 pairs st.sems q
            have hF2 := foldl_sems_add_apply 1 pairs sems' q
            simp only [Int.one_mul] at hF1 hF2
            by_cases hq : I q
            · simp only [patchSems, hq, ↓reduceIte, hF1, hF2, hAg q hq]
            · simp only [patchSems, hq, ↓reduceIte, delta, hF2, Int.one_mul]
          rw [hSemsEq]; exact .check_pass hEv' rfl
      | semaphoreWait =>
        simp only [evalExpr, bind, Except.bind] at hEv
        cases hPs : evalSemPairs rtEnv.exprFns (fun _ => true) env st .semaphoreWait args with
        | error _ => rw [hPs] at hEv; cases hEv
        | ok qp =>
          rcases qp with ⟨pairs, s1⟩; rw [hPs] at hEv; dsimp only at hEv
          obtain ⟨rfl, _⟩ := evalSemPairs_pure_transfer (st₂ := st) hSem.2 hPs
          split at hEv
          · rename_i hAllGe
            simp only [Except.ok.injEq, Prod.mk.injEq] at hEv; rcases hEv with ⟨_, rfl⟩
            have hInitAll : ∀ p c, (p, c) ∈ pairs → I p := by
              intro p c hMem; by_contra hNotI
              let semsBad := st.sems.set p (c - 1)
              have hAgBad : ∀ q, I q → semsBad q = st.sems q := fun q hq => by
                have hNe : q ≠ p := fun h => hNotI (h ▸ hq)
                simp [semsBad, Semaphores.set, hNe]
              obtain ⟨stBad, hEvalBad⟩ := hAll semsBad hAgBad
              cases hEvalBad with
              | check_pass hEvBad _ =>
                simp only [evalExpr, bind, Except.bind] at hEvBad
                have ⟨_, hPsBad⟩ := evalSemPairs_pure_transfer (st₂ := { st with sems := semsBad }) hSem.2 hPs
                rw [hPsBad] at hEvBad; dsimp only at hEvBad
                split at hEvBad
                · rename_i hGeBad
                  have hPC := List.all_eq_true.mp hGeBad (p, c) hMem
                  simp only [decide_eq_true_eq, semsBad, Semaphores.set, beq_self_eq_true, ↓reduceIte] at hPC; omega
                · cases hEvBad
            refine ⟨I, fun _ => 0, .semWait hSem.2 hPs hInitAll hAllGe, fun _ h => h, fun sems' hAg => ?_⟩
            have ⟨_, hPs'⟩ := evalSemPairs_pure_transfer (st₂ := { st with sems := sems' }) hSem.2 hPs
            have hAllGe' : pairs.all (fun (p, c) => decide (sems' p ≥ c)) = true := by
              rw [List.all_eq_true]; intro pc hpc
              have hOrig := List.all_eq_true.mp hAllGe pc hpc
              rcases pc with ⟨p, c⟩; dsimp only at hOrig ⊢
              rw [hAg p (hInitAll p c hpc)]; exact hOrig
            have hEv' : evalExpr rtEnv.exprFns (fun _ => true) env { st with sems := sems' } (.intrinsic .semaphoreWait args) =
                .ok (.int 1, { st with sems := pairs.foldl (fun s (p, c) => s.add p (-c)) sems' }) := by
              simp [evalExpr, bind, Except.bind, hPs', hAllGe']
            have hSemsEq : patchSems I (pairs.foldl (fun s (p, c) => s.add p (-c)) st.sems) sems' (fun _ => 0) =
                pairs.foldl (fun s (p, c) => s.add p (-c)) sems' := by
              funext q
              have hF1 := foldl_sems_add_apply (-1) pairs st.sems q
              have hF2 := foldl_sems_add_apply (-1) pairs sems' q
              simp only [Int.neg_mul, Int.one_mul] at hF1 hF2
              simp only [patchSems, Int.add_zero, hF1, hF2]
              split
              · rw [hAg q ‹_›]
              · rename_i hNotI
                have hZero : ∀ (xs : List (BufPtr × Int)), (∀ p c, (p, c) ∈ xs → I p) →
                    xs.foldl (fun acc (p, c) => if q == p then acc + -c else acc) 0 = 0 := by
                  intro xs; induction xs with
                  | nil => intro _; rfl
                  | cons r rs ih =>
                    intro hIn; rcases r with ⟨p, c⟩
                    have hNe : q ≠ p := fun h => hNotI (h ▸ hIn p c List.mem_cons_self)
                    simp only [List.foldl_cons, beq_false_of_ne hNe, Bool.false_eq_true, ↓reduceIte]
                    exact ih fun p' c' hm => hIn p' c' (List.mem_cons_of_mem _ hm)
                rw [hZero pairs hInitAll, Int.add_zero]
            rw [hSemsEq]; exact .check_pass hEv' rfl
          · cases hEv
      | _ => simp [isSemIntrinsic] at hSem
    | _ => simp at hSem

private theorem patchSems_zero (I : BufPtr → Prop) (stA : RuntimeState) (sems' : Semaphores)
    (hAg : ∀ p, I p → sems' p = stA.sems p) :
    patchSems I stA.sems sems' (fun _ => 0) = sems' := by
  funext p; by_cases hp : I p <;> simp [patchSems, hp, hAg]

section SemInitProof
variable {rtEnv : RuntimeOpEnv}

private abbrev SemInitRes (P : RuntimeState → (BufPtr → Prop) → Prop)
    (Q : Semaphores → RuntimeState → Prop) (st st₁ : RuntimeState) (I : BufPtr → Prop) : Prop :=
  ∃ (I' : BufPtr → Prop) (delta : BufPtr → Int),
    P st₁ I' ∧ (∀ p, I p → I' p) ∧
    (∀ sems', (∀ p, I p → sems' p = st.sems p) →
      Q sems' { st₁ with sems := patchSems I' st₁.sems sems' delta })

private abbrev SemInitStmtIH (rtEnv : RuntimeOpEnv) (body : Stmt) : Prop :=
  ∀ {e s s1} (IA : BufPtr → Prop),
    EvalStmt rtEnv e s body (.ok s1) →
    (∀ sems', (∀ p, IA p → sems' p = s.sems p) →
      ∃ s1', EvalStmt rtEnv e { s with sems := sems' } body (.ok s1')) →
    SemInitRes (EvalStmtSemInit rtEnv e s IA body)
      (fun sems' st' => EvalStmt rtEnv e { s with sems := sems' } body (.ok st')) s s1 IA

private theorem semInitRes_seq
    {env₁ : Env} {st stM st₂ : RuntimeState} {I : BufPtr → Prop} {s₁ : Stmt}
    {P₂ : (BufPtr → Prop) → RuntimeState → (BufPtr → Prop) → Prop}
    {Q₂ : RuntimeState → RuntimeState → Prop}
    {P₁₂ : RuntimeState → (BufPtr → Prop) → Prop}
    {Q₁₂ : Semaphores → RuntimeState → Prop}
    (hStep1 : SemInitRes (EvalStmtSemInit rtEnv env₁ st I s₁)
        (fun sems' st' => EvalStmt rtEnv env₁ { st with sems := sems' } s₁ (.ok st')) st stM I)
    (hSplit : ∀ sems', (∀ p, I p → sems' p = st.sems p) →
        ∃ stM' st', EvalStmt rtEnv env₁ { st with sems := sems' } s₁ (.ok stM') ∧ Q₂ stM' st')
    (hStep2 : ∀ I₁, (∀ p, I p → I₁ p) →
        (∀ semsM', (∀ p, I₁ p → semsM' p = stM.sems p) → ∃ st', Q₂ { stM with sems := semsM' } st') →
        SemInitRes (P₂ I₁) (fun semsM' st' => Q₂ { stM with sems := semsM' } st') stM st₂ I₁)
    (hBuildP : ∀ {I₁ I₂}, EvalStmtSemInit rtEnv env₁ st I s₁ stM I₁ → P₂ I₁ st₂ I₂ → P₁₂ st₂ I₂)
    (hBuildQ : ∀ {sems' stM' st'}, EvalStmt rtEnv env₁ { st with sems := sems' } s₁ (.ok stM') →
        Q₂ stM' st' → Q₁₂ sems' st') :
    SemInitRes P₁₂ Q₁₂ st st₂ I := by
  obtain ⟨I₁, d₁, hSem1, hMono1, hRec1⟩ := hStep1
  have hAll2 : ∀ semsM', (∀ p, I₁ p → semsM' p = stM.sems p) →
      ∃ st', Q₂ { stM with sems := semsM' } st' := by
    intro semsM' hAgM
    let sems0' : Semaphores := fun p => letI := Classical.propDecidable; if I p then st.sems p else semsM' p - d₁ p
    have hAg0 : ∀ p, I p → sems0' p = st.sems p := fun p hp => by simp [sems0', hp]
    have hRun1 := hRec1 sems0' hAg0
    have hEqM : patchSems I₁ stM.sems sems0' d₁ = semsM' := by
      funext p; simp only [patchSems, sems0']; by_cases hI1 : I₁ p
      · simp only [hI1, ↓reduceIte]; exact (hAgM p hI1).symm
      · have hNotI : ¬ I p := fun hi => hI1 (hMono1 p hi); simp only [hI1, hNotI, ↓reduceIte]; omega
    rw [hEqM] at hRun1; obtain ⟨stM', st', g1, g2⟩ := hSplit sems0' hAg0
    have hEq := evalStmt_det hRun1 g1; injection hEq with hSt; subst hSt; exact ⟨st', g2⟩
  obtain ⟨I₂, d₂, hSem2, hMono2, hRec2⟩ := hStep2 I₁ hMono1 hAll2
  refine ⟨I₂, fun p => d₁ p + d₂ p, hBuildP hSem1 hSem2, fun p hp => hMono2 p (hMono1 p hp), fun sems' hAg => ?_⟩
  have hR1 := hRec1 sems' hAg
  have hR2 := hRec2 (patchSems I₁ stM.sems sems' d₁) (fun p hp => by simp [patchSems, hp])
  have hEqF : patchSems I₂ st₂.sems (patchSems I₁ stM.sems sems' d₁) d₂ = patchSems I₂ st₂.sems sems' (fun p => d₁ p + d₂ p) := by
    funext p; simp only [patchSems]; by_cases hI2 : I₂ p
    · simp [hI2]
    · have hNotI1 : ¬ I₁ p := fun h => hI2 (hMono2 p h); simp only [hI2, hNotI1, ↓reduceIte]; omega
  rw [hEqF] at hR2; exact hBuildQ hR1 hR2

private theorem evalLoopIters_to_semInit {env : Env} {sym : Var} {body : Stmt}
    (ihB : SemInitStmtIH rtEnv body) :
    ∀ (its : List Int) {stA stB : RuntimeState} (IA : BufPtr → Prop),
      EvalLoopIters rtEnv env stA sym body its (.ok stB) →
      (∀ sems', (∀ p, IA p → sems' p = stA.sems p) →
        ∃ st₁', EvalLoopIters rtEnv env { stA with sems := sems' } sym body its (.ok st₁')) →
      SemInitRes (EvalLoopItersSemInit rtEnv env stA IA sym body its)
        (fun sems' st' => EvalLoopIters rtEnv env { stA with sems := sems' } sym body its (.ok st')) stA stB IA
  | [], stA, _, IA, hLI, _ => by
    cases hLI
    exact ⟨IA, fun _ => 0, .nil env stA IA sym body, fun _ h => h, fun sems' hAg => by
      rw [patchSems_zero IA stA sems' hAg]; exact .nil _ _ _ _⟩
  | i :: rest, _, _, IA, hLI, hAllI => by
    cases hLI with | cons_ok h1 h2 =>
      exact semInitRes_seq
        (ihB IA h1 fun sems' hAg => by obtain ⟨_, hEv'⟩ := hAllI sems' hAg; cases hEv' with | cons_ok g1 _ => exact ⟨_, g1⟩)
        (fun sems' hAg => by obtain ⟨st', hEv'⟩ := hAllI sems' hAg; cases hEv' with | cons_ok g1 g2 => exact ⟨_, st', g1, g2⟩)
        (fun I₁ _ hAll2 => evalLoopIters_to_semInit ihB rest I₁ h2 hAll2)
        (fun hS1 hS2 => .cons hS1 hS2) (fun hR1 hR2 => .cons_ok hR1 hR2)

private theorem evalAllocate_to_semInit {env : Env} {st st₁ : RuntimeState} {I : BufPtr → Prop}
    {sym : Var} {storage : MemoryType} {esE : Expr} {dimEs : List DimExpr} {body : Stmt}
    (hEv : EvalStmt rtEnv env st (.allocate sym storage esE dimEs body) (.ok st₁))
    (hWf : stmtSyncWellFormed (.allocate sym storage esE dimEs body) = true)
    (hAll : ∀ sems', (∀ p, I p → sems' p = st.sems p) →
      ∃ st₁', EvalStmt rtEnv env { st with sems := sems' } (.allocate sym storage esE dimEs body) (.ok st₁'))
    (ihB : SemInitStmtIH rtEnv body) :
    SemInitRes (EvalStmtSemInit rtEnv env st I (.allocate sym storage esE dimEs body))
      (fun sems' st' => EvalStmt rtEnv env { st with sems := sems' } (.allocate sym storage esE dimEs body) (.ok st')) st st₁ I := by
  simp only [stmtSyncWellFormed, Bool.and_eq_true] at hWf
  generalize hOutEq : EvalOutcome.ok st₁ = outA at hEv
  cases hEv with
  | allocate_fail _ _ _ => cases hOutEq
  | allocate_ok hEs hDs hGe hAl hAlc hBody =>
    rename_i _ _ _ _ idA bufA hAlloc outB
    obtain ⟨rfl, hEsT⟩ := pure_eval_eq_st (fun a b => evalIntExpr_of_isPure (st₁ := a) (st₂ := b) hWf.1.1) hEs
    obtain ⟨rfl, hDsT⟩ := pure_eval_eq_st (fun a b => evalDimExprs_of_isPure (st₁ := a) (st₂ := b) hWf.1.2) hDs
    cases outB with
    | failed _ _ => simp [EvalOutcome.freeOnExit] at hOutEq
    | ok stB =>
      simp only [EvalOutcome.freeOnExit, EvalOutcome.ok.injEq] at hOutEq; subst hOutEq
      have hAllB : ∀ sems', (∀ p, I p → sems' p = st.sems p) →
          ∃ stB', EvalStmt rtEnv (env.set sym (.buf bufA)) { st with heap := hAlloc, sems := sems' } body (.ok stB') := by
        intro sems' hAg; obtain ⟨st', hEv'⟩ := hAll sems' hAg
        generalize hO' : EvalOutcome.ok st' = out' at hEv'
        cases hEv' with
        | allocate_ok g1 g2 g3 g4 g5 g6 =>
          rename_i outB'
          rw [hEsT, Except.ok.injEq, Prod.mk.injEq] at g1; rcases g1 with ⟨rfl, rfl⟩
          rw [hDsT, Except.ok.injEq, Prod.mk.injEq] at g2; rcases g2 with ⟨rfl, rfl⟩
          rw [hAlc, Prod.mk.injEq, Prod.mk.injEq] at g5; rcases g5 with ⟨rfl, rfl, rfl⟩
          cases outB' with | ok stB' => exact ⟨stB', g6⟩ | failed _ _ => simp [EvalOutcome.freeOnExit] at hO'
        | allocate_fail g1 g2 g3 =>
          rw [hEsT, Except.ok.injEq, Prod.mk.injEq] at g1; rcases g1 with ⟨rfl, rfl⟩
          rw [hDsT, Except.ok.injEq, Prod.mk.injEq] at g2; rcases g2 with ⟨rfl, rfl⟩
          rcases g3 with hLt | hF <;> [omega; (rw [hAl] at hF; cases hF)]
      obtain ⟨I', delta, hSemB, hMono, hRec⟩ := ihB I hBody hAllB
      exact ⟨I', delta, .allocate_ok hEs hDs hGe hAl hAlc hSemB, hMono,
        fun sems' hAg => .allocate_ok (hEsT { st with sems := sems' }) (hDsT { st with sems := sems' }) hGe hAl hAlc (hRec sems' hAg)⟩

private theorem evalMakeBuffer_to_semInit {env : Env} {st st₁ : RuntimeState} {I : BufPtr → Prop}
    {sym : Var} {base? es? : Option Expr} {dimEs : List DimExpr} {body : Stmt}
    (hEv : EvalStmt rtEnv env st (.makeBuffer sym base? es? dimEs body) (.ok st₁))
    (hWf : stmtSyncWellFormed (.makeBuffer sym base? es? dimEs body) = true)
    (hAll : ∀ sems', (∀ p, I p → sems' p = st.sems p) →
      ∃ st₁', EvalStmt rtEnv env { st with sems := sems' } (.makeBuffer sym base? es? dimEs body) (.ok st₁'))
    (ihB : SemInitStmtIH rtEnv body) :
    SemInitRes (EvalStmtSemInit rtEnv env st I (.makeBuffer sym base? es? dimEs body))
      (fun sems' st' => EvalStmt rtEnv env { st with sems := sems' } (.makeBuffer sym base? es? dimEs body) (.ok st')) st st₁ I := by
  simp only [stmtSyncWellFormed, Bool.and_eq_true] at hWf
  cases hEv with | makeBuffer_ok hEs hBase hDs hMk hVal hBody =>
    rename_i st1' st2' _ _ baseVal? _ bufA
    obtain ⟨rfl, hEsT⟩ := pure_eval_eq_st (fun a b => evalOptIntExpr_of_isPure (st₁ := a) (st₂ := b) hWf.1.1.2) hEs
    have hBaseInfo : st = st2' ∧
        (match (generalizing := false) base? with | none => baseVal? = none | some be => ∃ bv, evalExpr rtEnv.exprFns (fun _ => true) env st be = .ok (bv, st) ∧ baseVal? = some bv) ∧
        (∀ s2, match (generalizing := false) base? with | none => baseVal? = none ∧ s2 = s2 | some be => ∃ bv, evalExpr rtEnv.exprFns (fun _ => true) env s2 be = .ok (bv, s2) ∧ baseVal? = some bv) ∧
        (∀ {s2 bv2 s2'}, (match (generalizing := false) base? with | none => bv2 = none ∧ s2' = s2 | some be => ∃ bv, evalExpr rtEnv.exprFns (fun _ => true) env s2 be = .ok (bv, s2') ∧ bv2 = some bv) → bv2 = baseVal? ∧ s2' = s2) := by
      cases base? with
      | none =>
        rcases hBase with ⟨rfl, rfl⟩
        exact ⟨rfl, rfl, fun _ => ⟨rfl, rfl⟩, fun h => h⟩
      | some be =>
        obtain ⟨bv, he, rfl⟩ := hBase
        obtain ⟨rfl, heT⟩ := pure_eval_eq_st (fun a b => evalExpr_of_isPure _ _ _ env a b be hWf.1.1.1) he
        refine ⟨rfl, ⟨bv, he, rfl⟩, fun s2 => ⟨bv, heT s2, rfl⟩, fun {s2 bv2 s2'} h => ?_⟩
        obtain ⟨v2, he2, rfl⟩ := h; rw [heT s2, Except.ok.injEq, Prod.mk.injEq] at he2; rcases he2 with ⟨rfl, rfl⟩; exact ⟨rfl, rfl⟩
    obtain ⟨rfl, hBaseSem, hBaseT, hBaseUniq⟩ := hBaseInfo
    obtain ⟨rfl, hDsT⟩ := pure_eval_eq_st (fun a b => evalDimExprs_of_isPure (st₁ := a) (st₂ := b) hWf.1.2) hDs
    have hAllB : ∀ sems', (∀ p, I p → sems' p = st.sems p) →
        ∃ st₁', EvalStmt rtEnv (env.set sym (.buf bufA)) { st with sems := sems' } body (.ok st₁') := by
      intro sems' hAg; obtain ⟨st', hEv'⟩ := hAll sems' hAg
      cases hEv' with | makeBuffer_ok g1 g2 g3 g4 _ g6 =>
        rw [hEsT, Except.ok.injEq, Prod.mk.injEq] at g1; rcases g1 with ⟨rfl, rfl⟩
        obtain ⟨rfl, rfl⟩ := hBaseUniq g2
        rw [hDsT, Except.ok.injEq, Prod.mk.injEq] at g3; rcases g3 with ⟨rfl, rfl⟩
        rw [hMk, Except.ok.injEq] at g4; subst g4; exact ⟨st', g6⟩
    obtain ⟨I', delta, hSemB, hMono, hRec⟩ := ihB I hBody hAllB
    exact ⟨I', delta, .makeBuffer_ok hEs hBaseSem hDs hMk hVal hSemB, hMono,
      fun sems' hAg => .makeBuffer_ok (hEsT _) (hBaseT _) (hDsT _) hMk hVal (hRec sems' hAg)⟩

private theorem evalStmt_to_semInit_all :
    ∀ m : Nat,
      (∀ s : Stmt, sizeOf s ≤ m →
        stmtSyncWellFormed s = true → stmtHasNoClosures s = true → SemInitStmtIH rtEnv s) ∧
      (∀ ss : List Stmt, sizeOf ss ≤ m →
        ∀ {env st st₁} (I : BufPtr → Prop),
          EvalStmts rtEnv env st ss (.ok st₁) →
          stmtListSyncWellFormed ss = true → stmtListHasNoClosures ss = true →
          (∀ sems', (∀ p, I p → sems' p = st.sems p) →
            ∃ st₁', EvalStmts rtEnv env { st with sems := sems' } ss (.ok st₁')) →
          SemInitRes (EvalStmtsSemInit rtEnv env st I ss)
            (fun sems' st' => EvalStmts rtEnv env { st with sems := sems' } ss (.ok st')) st st₁ I) := by
  intro m; induction m using Nat.strong_induction_on with
  | ind m ih =>
    constructor
    · intro s hle hWf hNc env st st₁ I hEv hAll
      cases s with
      | nop =>
        cases hEv
        exact ⟨I, fun _ => 0, .nop env st I, fun _ h => h, fun sems' hAg => by rw [patchSems_zero I st sems' hAg]; exact .nop _ _⟩
      | callStmt _ _ _ _ _ =>
        cases hEv with | call_ok hIn hOutB hSc hOp hCb =>
          obtain ⟨rfl, hScT⟩ := pure_eval_eq_st (fun a b => evalIntExprList_of_isPure _ _ _ env a b _ hWf) hSc
          refine ⟨I, fun _ => 0, .call_ok hIn hOutB hSc hOp hCb, fun _ h => h, fun sems' hAg => ?_⟩
          rw [patchSems_zero I st sems' hAg]; exact .call_ok hIn hOutB (hScT _) hOp hCb
      | copyStmt cid src srcX dst dstX pad? =>
        cases hEv with | copy_ok hS hD hP hEx =>
          rename_i srcBuf dstBuf padBuf?
          have hSemsEq : st₁.sems = st.sems := by
            have h1 := execCopyStmt_with_sems (fnEnv := rtEnv.exprFns) (td := fun _ => true)
              (env := env) (st := st) (srcBuf := srcBuf) (dstBuf := dstBuf) (dstX := dstX) (padBuf? := padBuf?) hWf st.sems
            rw [show { st with sems := st.sems } = st from rfl, hEx] at h1
            simp only [Except.map, Except.ok.injEq] at h1; simpa using congrArg RuntimeState.sems h1
          refine ⟨I, fun _ => 0, .copy_ok hS hD hP hEx, fun _ h => h, fun sems' hAg => ?_⟩
          have hEx' : execCopyStmt rtEnv.exprFns (fun _ => true) env { st with sems := sems' } srcBuf srcX dstBuf dstX padBuf? =
              .ok { st₁ with sems := sems' } := by rw [execCopyStmt_with_sems hWf sems', hEx]; rfl
          rw [show patchSems I st₁.sems sems' (fun _ => 0) = sems' from hSemsEq ▸ patchSems_zero I st sems' hAg]
          exact .copy_ok hS hD hP hEx'
      | letStmt lets body isCl isC ms =>
        cases isCl with
        | true => simp [stmtHasNoClosures] at hNc
        | false =>
          simp only [stmtSyncWellFormed, stmtHasNoClosures, Bool.not_false, Bool.true_and, Bool.and_eq_true] at hWf hNc
          cases hEv with | let_stmt hLets hBody =>
            rename_i env₁ _
            obtain ⟨rfl, hLetsT⟩ := pure_eval_eq_st (fun a b => evalLetExprBindings_of_isPure _ _ _ env a b lets hWf.1) hLets
            simp only [applyLetEnv, Bool.false_eq_true, ↓reduceIte] at hBody
            have hAllB : ∀ sems', (∀ p, I p → sems' p = st.sems p) → ∃ st₁', EvalStmt rtEnv env₁ { st with sems := sems' } body (.ok st₁') := by
              intro sems' hAg; obtain ⟨st', hEv'⟩ := hAll sems' hAg
              cases hEv' with | let_stmt hL' hB' => rw [hLetsT, Except.ok.injEq, Prod.mk.injEq] at hL'; rcases hL' with ⟨rfl, rfl⟩; exact ⟨st', hB'⟩
            obtain ⟨I', delta, hSemB, hMono, hRec⟩ := (ih _ (by simp at hle; omega)).1 body le_rfl hWf.2 hNc I hBody hAllB
            exact ⟨I', delta, .let_stmt hLets hSemB, hMono, fun sems' hAg => .let_stmt (hLetsT _) (hRec sems' hAg)⟩
      | block ss =>
        cases hEv with | block hSs =>
          obtain ⟨I', delta, hSem, hMono, hRec⟩ := (ih _ (by simp at hle; omega)).2 ss le_rfl I hSs hWf hNc (fun sems' hAg => by
            obtain ⟨st', hEv'⟩ := hAll sems' hAg; cases hEv' with | block h' => exact ⟨st', h'⟩)
          exact ⟨I', delta, .block hSem, hMono, fun sems' hAg => .block (hRec sems' hAg)⟩
      | loop sym mw bounds stepE? body =>
        simp only [stmtSyncWellFormed, Bool.and_eq_true] at hWf; simp only [stmtHasNoClosures] at hNc
        cases hEv with | loop hMw hBnd hStp hIt hL =>
          rename_i _ _ _ _ _ _ iters
          obtain ⟨rfl, hMwT⟩ := pure_eval_eq_st (fun a b => evalIntExpr_of_isPure (st₁ := a) (st₂ := b) hWf.1.1.1) hMw
          obtain ⟨rfl, hBndT⟩ := pure_eval_eq_st (fun a b => evalIntervalExpr_of_isPure (st₁ := a) (st₂ := b) hWf.1.1.2) hBnd
          obtain ⟨rfl, hStpT⟩ := pure_eval_eq_st (fun a b => evalOptIntExpr_of_isPure (st₁ := a) (st₂ := b) hWf.1.2) hStp
          have hAllL : ∀ sems', (∀ p, I p → sems' p = st.sems p) → ∃ st₁', EvalLoopIters rtEnv env { st with sems := sems' } sym body iters (.ok st₁') := by
            intro sems' hAg; obtain ⟨st', hEv'⟩ := hAll sems' hAg
            cases hEv' with | loop g1 g2 g3 g4 g5 =>
              rw [hMwT, Except.ok.injEq, Prod.mk.injEq] at g1; rcases g1 with ⟨rfl, rfl⟩
              rw [hBndT, Except.ok.injEq, Prod.mk.injEq] at g2; rcases g2 with ⟨rfl, rfl⟩
              rw [hStpT, Except.ok.injEq, Prod.mk.injEq] at g3; rcases g3 with ⟨rfl, rfl⟩
              rw [hIt, Option.some.injEq] at g4; subst g4; exact ⟨st', g5⟩
          obtain ⟨I', delta, hSem, hMono, hRec⟩ := evalLoopIters_to_semInit
            ((ih _ (by simp at hle; omega)).1 body le_rfl hWf.2 hNc) iters I hL hAllL
          exact ⟨I', delta, .loop hMw hBnd hStp hIt hSem, hMono, fun sems' hAg => .loop (hMwT _) (hBndT _) (hStpT _) hIt (hRec sems' hAg)⟩
      | allocate sym storage esE dimEs body =>
        exact evalAllocate_to_semInit hEv hWf hAll
          ((ih _ (by simp at hle; omega)).1 body le_rfl (by simp only [stmtSyncWellFormed, Bool.and_eq_true] at hWf; exact hWf.2) hNc)
      | makeBuffer sym base? es? dimEs body =>
        exact evalMakeBuffer_to_semInit hEv hWf hAll
          ((ih _ (by simp at hle; omega)).1 body le_rfl (by simp only [stmtSyncWellFormed, Bool.and_eq_true] at hWf; exact hWf.2) hNc)
      | cloneBuffer sym src body =>
        cases hEv with | cloneBuffer hLk hBody =>
          obtain ⟨I', delta, hSemB, hMono, hRec⟩ := (ih _ (by simp at hle; omega)).1 body le_rfl hWf hNc I hBody (fun sems' hAg => by
            obtain ⟨st', hEv'⟩ := hAll sems' hAg; cases hEv' with | cloneBuffer g1 g2 => rw [hLk, Option.some.injEq] at g1; subst g1; exact ⟨st', g2⟩)
          exact ⟨I', delta, .cloneBuffer hLk hSemB, hMono, fun sems' hAg => .cloneBuffer hLk (hRec sems' hAg)⟩
      | cropBuffer sym src bounds body =>
        simp only [stmtSyncWellFormed, Bool.and_eq_true] at hWf
        cases hEv with | cropBuffer hLk hEvB hBody =>
          obtain ⟨rfl, hEvT⟩ := pure_eval_eq_st (fun a b => evalOptIntervalList_of_isPure (st₁ := a) (st₂ := b) hWf.1) hEvB
          obtain ⟨I', delta, hSemB, hMono, hRec⟩ := (ih _ (by simp at hle; omega)).1 body le_rfl hWf.2 hNc I hBody (fun sems' hAg => by
            obtain ⟨st', hEv'⟩ := hAll sems' hAg
            cases hEv' with | cropBuffer g1 g2 g3 => rw [hLk, Option.some.injEq] at g1; subst g1; rw [hEvT, Except.ok.injEq, Prod.mk.injEq] at g2; rcases g2 with ⟨rfl, rfl⟩; exact ⟨st', g3⟩)
          exact ⟨I', delta, .cropBuffer hLk hEvB hSemB, hMono, fun sems' hAg => .cropBuffer hLk (hEvT _) (hRec sems' hAg)⟩
      | cropDim sym src dim bounds body =>
        simp only [stmtSyncWellFormed, Bool.and_eq_true] at hWf
        cases hEv with | cropDim hLk hEvB hBody =>
          obtain ⟨rfl, hEvT⟩ := pure_eval_eq_st (fun a b => evalIntervalExprWithDefault_of_isPure (st₁ := a) (st₂ := b) hWf.1) hEvB
          obtain ⟨I', delta, hSemB, hMono, hRec⟩ := (ih _ (by simp at hle; omega)).1 body le_rfl hWf.2 hNc I hBody (fun sems' hAg => by
            obtain ⟨st', hEv'⟩ := hAll sems' hAg
            cases hEv' with | cropDim g1 g2 g3 => rw [hLk, Option.some.injEq] at g1; subst g1; rw [hEvT, Except.ok.injEq, Prod.mk.injEq] at g2; rcases g2 with ⟨rfl, rfl⟩; exact ⟨st', g3⟩)
          exact ⟨I', delta, .cropDim hLk hEvB hSemB, hMono, fun sems' hAg => .cropDim hLk (hEvT _) (hRec sems' hAg)⟩
      | sliceBuffer sym src atC body =>
        simp only [stmtSyncWellFormed, Bool.and_eq_true] at hWf
        cases hEv with | sliceBuffer hLk hEvB hBody =>
          obtain ⟨rfl, hEvT⟩ := pure_eval_eq_st (fun a b => evalOptIntExprList_of_isPure _ _ _ env a b _ hWf.1) hEvB
          obtain ⟨I', delta, hSemB, hMono, hRec⟩ := (ih _ (by simp at hle; omega)).1 body le_rfl hWf.2 hNc I hBody (fun sems' hAg => by
            obtain ⟨st', hEv'⟩ := hAll sems' hAg
            cases hEv' with | sliceBuffer g1 g2 g3 => rw [hLk, Option.some.injEq] at g1; subst g1; rw [hEvT, Except.ok.injEq, Prod.mk.injEq] at g2; rcases g2 with ⟨rfl, rfl⟩; exact ⟨st', g3⟩)
          exact ⟨I', delta, .sliceBuffer hLk hEvB hSemB, hMono, fun sems' hAg => .sliceBuffer hLk (hEvT _) (hRec sems' hAg)⟩
      | sliceDim sym src dim atC body =>
        simp only [stmtSyncWellFormed, Bool.and_eq_true] at hWf
        cases hEv with | sliceDim hLk hEvB hBody =>
          obtain ⟨rfl, hEvT⟩ := pure_eval_eq_st (fun a b => evalIntExpr_of_isPure (st₁ := a) (st₂ := b) hWf.1) hEvB
          obtain ⟨I', delta, hSemB, hMono, hRec⟩ := (ih _ (by simp at hle; omega)).1 body le_rfl hWf.2 hNc I hBody (fun sems' hAg => by
            obtain ⟨st', hEv'⟩ := hAll sems' hAg
            cases hEv' with | sliceDim g1 g2 g3 => rw [hLk, Option.some.injEq] at g1; subst g1; rw [hEvT, Except.ok.injEq, Prod.mk.injEq] at g2; rcases g2 with ⟨rfl, rfl⟩; exact ⟨st', g3⟩)
          exact ⟨I', delta, .sliceDim hLk hEvB hSemB, hMono, fun sems' hAg => .sliceDim hLk (hEvT _) (hRec sems' hAg)⟩
      | transpose sym src dims body =>
        cases hEv with | transpose hLk hBody =>
          obtain ⟨I', delta, hSemB, hMono, hRec⟩ := (ih _ (by simp at hle; omega)).1 body le_rfl hWf hNc I hBody (fun sems' hAg => by
            obtain ⟨st', hEv'⟩ := hAll sems' hAg; cases hEv' with | transpose g1 g2 => rw [hLk, Option.some.injEq] at g1; subst g1; exact ⟨st', g2⟩)
          exact ⟨I', delta, .transpose hLk hSemB, hMono, fun sems' hAg => .transpose hLk (hRec sems' hAg)⟩
      | async _ _ _ => simp [stmtSyncWellFormed] at hWf
      | check _ =>
        cases hEv with | check_pass hEvC hTr =>
          obtain ⟨I', delta, hStep, hMono, hRec⟩ := evalCheck_to_semInit hWf hEvC hTr hAll
          exact ⟨I', delta, .check_ok hStep, hMono, hRec⟩
    · intro ss hle env st st₁ I hEv hWf hNc hAll
      cases ss with
      | nil =>
        cases hEv
        exact ⟨I, fun _ => 0, .nil env st I, fun _ h => h, fun sems' hAg => by rw [patchSems_zero I st sems' hAg]; exact .nil _ _⟩
      | cons s rest =>
        simp only [stmtListSyncWellFormed, stmtListHasNoClosures, Bool.and_eq_true] at hWf hNc
        cases hEv with | cons_ok h1 h2 =>
          exact semInitRes_seq
            ((ih _ (by simp at hle; omega)).1 s le_rfl hWf.1 hNc.1 I h1 fun sems' hAg => by
              obtain ⟨_, hEv'⟩ := hAll sems' hAg; cases hEv' with | cons_ok g1 _ => exact ⟨_, g1⟩)
            (fun sems' hAg => by obtain ⟨st', hEv'⟩ := hAll sems' hAg; cases hEv' with | cons_ok g1 g2 => exact ⟨_, st', g1, g2⟩)
            (fun I₁ _ hAll2 => (ih _ (by simp at hle; omega)).2 rest le_rfl I₁ h2 hWf.2 hNc.2 hAll2)
            (fun hS1 hS2 => .cons hS1 hS2) (fun hR1 hR2 => .cons_ok hR1 hR2)

end SemInitProof

/-- Public entry point converting universal-`sems` `EvalStmt` success into `EvalStmtSemInit`. -/
theorem evalStmt_to_semInit {rtEnv : RuntimeOpEnv} {env : Env} {st₀ : RuntimeState} {s : Stmt}
    (hWf : stmtSyncWellFormed s = true) (hNC : stmtHasNoClosures s = true)
    (hAll : ∀ sems₀, ∃ st₁, EvalStmt rtEnv env { st₀ with sems := sems₀ } s (.ok st₁)) :
    ∃ st₁ I', EvalStmtSemInit rtEnv env st₀ (fun _ => False) s st₁ I' := by
  obtain ⟨st₁, hEv₀⟩ := hAll st₀.sems
  obtain ⟨I', _, hSem, _, _⟩ := (evalStmt_to_semInit_all (sizeOf s)).1 s le_rfl hWf hNC (fun _ => False) hEv₀ (fun sems' _ => hAll sems')
  exact ⟨st₁, I', hSem⟩

/-! ### Section 3: `SemsRelInit`, `EnvAllocLt`, and `evalExpr_allocLt` -/

/-- Semaphore agreement restricted to initialized pointers `I pOrig`. -/
def SemsRelInit (φ : AllocId → Option AllocId) (I : BufPtr → Prop) (sOpt sOrig : Semaphores) : Prop :=
  ∀ pOpt pOrig, PtrRel φ pOpt pOrig → I pOrig → sOpt pOpt = sOrig pOrig

/-- Every alloc ID inside `rv` is `< n`. -/
def ValAllocLt (n : Nat) : RuntimeVal → Prop
  | .buf b => ∀ id, b.backing = .alloc id → id.id < n
  | .ptr (some p) => ∀ id, p.backing = .alloc id → id.id < n
  | _ => True

def EnvAllocLt (n : Nat) (env : Env) : Prop :=
  ∀ v rv, env v = some rv → ValAllocLt n rv

def InitSemsLt (n : Nat) (I : BufPtr → Prop) : Prop :=
  ∀ p id, I p → p.backing = .alloc id → id.id < n

theorem envAllocLt_mono {n m : Nat} {env : Env} (hle : n ≤ m) (h : EnvAllocLt n env) : EnvAllocLt m env := by
  intro v rv hv; have hV := h v rv hv
  cases rv with
  | buf b => intro id hbk; exact Nat.lt_of_lt_of_le (hV id hbk) hle
  | ptr op => cases op with | none => trivial | some p => intro id hbk; exact Nat.lt_of_lt_of_le (hV id hbk) hle
  | _ => trivial

theorem initSemsLt_mono {n m : Nat} {I : BufPtr → Prop} (hle : n ≤ m) (h : InitSemsLt n I) : InitSemsLt m I :=
  fun p id hp hbk => Nat.lt_of_lt_of_le (h p id hp hbk) hle

theorem evalExpr_allocLt {fnEnv : PureExprEnv} {td : TaskId → Bool} {n : Nat} :
    ∀ (e : Expr) {env : Env} {st st' : RuntimeState} {rv : RuntimeVal},
      isPureExpr e = true → EnvAllocLt n env →
      evalExpr fnEnv td env st e = .ok (rv, st') → ValAllocLt n rv := by
  intro e
  suffices hAll : ∀ m : Nat,
      (∀ e : Expr, sizeOf e ≤ m → ∀ {env st st' rv}, isPureExpr e = true → EnvAllocLt n env →
        evalExpr fnEnv td env st e = .ok (rv, st') → ValAllocLt n rv) ∧
      (∀ ls : List (Var × Expr), sizeOf ls ≤ m → ∀ {env env' st st'}, isPureExprLets ls = true → EnvAllocLt n env →
        evalLetExprBindings fnEnv td env st ls = .ok (env', st') → EnvAllocLt n env') by
    intro env st st' rv; exact (hAll (sizeOf e)).1 e le_rfl
  intro m; induction m using Nat.strong_induction_on with
  | ind m ih =>
    constructor
    · intro e hle env st st' rv hP hE hEv
      cases e with
      | var sym =>
        simp only [evalExpr] at hEv; cases hL : env sym with
        | none => rw [hL] at hEv; cases hEv
        | some v => rw [hL] at hEv; simp only [Except.ok.injEq, Prod.mk.injEq] at hEv; rcases hEv with ⟨rfl, _⟩; exact hE sym v hL
      | const _ => simp only [evalExpr, Except.ok.injEq, Prod.mk.injEq] at hEv; rcases hEv with ⟨rfl, _⟩; trivial
      | constBuf cb =>
        simp only [evalExpr, Except.ok.injEq, Prod.mk.injEq] at hEv; rcases hEv with ⟨rfl, _⟩
        simp [ValAllocLt, BufferVal.ofConst]
      | bufField sym _ =>
        simp only [evalExpr] at hEv; cases hL : env.lookupBuf sym with
        | none => rw [hL] at hEv; cases hEv
        | some _ => rw [hL] at hEv; simp only [Except.ok.injEq, Prod.mk.injEq] at hEv; rcases hEv with ⟨rfl, _⟩; trivial
      | letE lets body =>
        simp only [isPureExpr, Bool.and_eq_true] at hP; simp only [evalExpr, bind, Except.bind] at hEv
        cases hL : evalLetExprBindings fnEnv td env st lets with
        | error _ => rw [hL] at hEv; cases hEv
        | ok q =>
          rw [hL] at hEv; dsimp only at hEv
          have hE' := (ih _ (by simp at hle; omega)).2 lets le_rfl hP.1 hE hL
          exact (ih _ (by simp at hle; omega)).1 body le_rfl hP.2 hE' hEv
      | binOp op a b =>
        simp only [evalExpr, bind, Except.bind] at hEv
        cases h1 : evalExpr fnEnv td env st a with
        | error _ => rw [h1] at hEv; cases hEv
        | ok q1 =>
          rw [h1] at hEv; dsimp only at hEv
          cases h2 : evalExpr fnEnv td env q1.2 b with
          | error _ => rw [h2] at hEv; cases hEv
          | ok q2 =>
            rw [h2] at hEv; dsimp only at hEv
            cases hOp : evalBinOp op q1.1 q2.1 with
            | error _ => rw [hOp] at hEv; cases hEv
            | ok res =>
              rw [hOp] at hEv; simp only [Except.ok.injEq, Prod.mk.injEq] at hEv; rcases hEv with ⟨rfl, _⟩
              unfold evalBinOp at hOp
              split at hOp <;> cases hOp <;> trivial
      | not a =>
        simp only [evalExpr, bind, Except.bind] at hEv
        cases h1 : evalExpr fnEnv td env st a with
        | error _ => rw [h1] at hEv; cases hEv
        | ok q1 => rw [h1] at hEv; simp only [Except.ok.injEq, Prod.mk.injEq] at hEv; rcases hEv with ⟨rfl, _⟩; trivial
      | select c t f =>
        simp only [isPureExpr, Bool.and_eq_true] at hP; simp only [evalExpr, bind, Except.bind] at hEv
        cases h1 : evalExpr fnEnv td env st c with
        | error _ => rw [h1] at hEv; cases hEv
        | ok q1 =>
          rw [h1] at hEv; dsimp only at hEv; split at hEv
          · exact (ih _ (by simp at hle; omega)).1 t le_rfl hP.1.2 hE hEv
          · exact (ih _ (by simp at hle; omega)).1 f le_rfl hP.2 hE hEv
      | call fn args =>
        simp only [evalExpr, bind, Except.bind] at hEv
        cases h1 : evalIntExprList fnEnv td env st args with
        | error _ => rw [h1] at hEv; cases hEv
        | ok q1 =>
          rw [h1] at hEv; dsimp only at hEv
          cases hRes : fnEnv fn q1.1 with
          | none => rw [hRes] at hEv; cases hEv
          | some res => rw [hRes] at hEv; simp only [Except.ok.injEq, Prod.mk.injEq] at hEv; rcases hEv with ⟨rfl, _⟩; trivial
      | intrinsic fn args =>
        simp only [isPureExpr, Bool.and_eq_true] at hP
        cases fn with
        | abs =>
          rcases args with _ | ⟨_ | e1, _ | _⟩ <;> try (simp [evalExpr] at hEv; done)
          simp only [evalExpr, bind, Except.bind] at hEv
          cases h1 : evalExpr fnEnv td env st e1 with
          | error _ => rw [h1] at hEv; cases hEv
          | ok q1 =>
            rw [h1] at hEv; dsimp only at hEv
            cases hQv : q1.1 with
            | int k => rw [hQv] at hEv; simp only [Except.ok.injEq, Prod.mk.injEq] at hEv; rcases hEv with ⟨rfl, _⟩; trivial
            | _ => rw [hQv] at hEv; cases hEv
        | andThen | orElse =>
          have hSC : ∀ (isA : Bool) (xs : List (Option Expr)) (s s' : RuntimeState) (v : RuntimeVal),
              evalShortCircuit fnEnv td env s isA xs = .ok (v, s') → ∃ k, v = .int k := by
            intro isA xs; induction xs with
            | nil => intro s s' v h; simp only [evalShortCircuit, Except.ok.injEq, Prod.mk.injEq] at h; exact ⟨_, h.1.symm⟩
            | cons o rs ihs =>
              intro s s' v h; cases o with
              | none => simp [evalShortCircuit] at h
              | some e1 =>
                simp only [evalShortCircuit, bind, Except.bind] at h
                cases h1 : evalExpr fnEnv td env s e1 with
                | error _ => rw [h1] at h; cases h
                | ok q1 =>
                  rw [h1] at h; dsimp only at h; split at h
                  · simp only [Except.ok.injEq, Prod.mk.injEq] at h; exact ⟨_, h.1.symm⟩
                  · split at h
                    · simp only [Except.ok.injEq, Prod.mk.injEq] at h; exact ⟨_, h.1.symm⟩
                    · exact ihs q1.2 s' v h
          simp only [evalExpr] at hEv
          obtain ⟨k, rfl⟩ := hSC _ args st st' rv hEv; trivial
        | bufferAt =>
          rcases args with _ | ⟨_ | symE, rest⟩ <;> try simp [evalExpr] at hEv
          cases symE with
          | var sym =>
            simp only [evalExpr, bind, Except.bind] at hEv
            cases hLk : env.lookupBuf sym with
            | none => rw [hLk] at hEv; cases hEv
            | some b =>
              rw [hLk] at hEv
              cases hC : evalOptIntExprList fnEnv td env st rest with
              | error _ => rw [hC] at hEv; cases hEv
              | ok qc =>
                rw [hC] at hEv; simp only [Except.ok.injEq, Prod.mk.injEq] at hEv; rcases hEv with ⟨rfl, _⟩
                have hValB : ValAllocLt n (.buf b) := by
                  unfold Env.lookupBuf at hLk; cases hv : env sym with
                  | none => simp [hv] at hLk
                  | some r => rw [hv] at hLk; cases r <;> simp [RuntimeVal.asBuf?] at hLk; subst hLk; exact hE sym _ hv
                unfold BufferVal.bufferAt; split
                · trivial
                · dsimp only; split
                  · trivial
                  · intro id hbk; exact hValB id hbk
          | _ => simp [evalExpr] at hEv
        | bufferSizeBytes | validateBuffer =>
          rcases args with _ | ⟨_ | symE, _ | _⟩ <;> try simp [evalExpr] at hEv
          cases symE with
          | var sym =>
            simp only [evalExpr] at hEv
            cases hLk : env.lookupBuf sym <;>
              (rw [hLk] at hEv; simp only [Except.ok.injEq, Prod.mk.injEq] at hEv; rcases hEv with ⟨rfl, _⟩; trivial)
          | _ => simp [evalExpr] at hEv
        | _ => simp [isPureIntrinsic] at hP
    · intro ls hle env env' st st' hP hE hEv
      cases ls with
      | nil => simp only [evalLetExprBindings, Except.ok.injEq, Prod.mk.injEq] at hEv; rcases hEv with ⟨rfl, _⟩; exact hE
      | cons p rest =>
        rcases p with ⟨v, e⟩; simp only [isPureExprLets, Bool.and_eq_true] at hP
        simp only [evalLetExprBindings, bind, Except.bind] at hEv
        cases h1 : evalExpr fnEnv td env st e with
        | error _ => rw [h1] at hEv; cases hEv
        | ok q =>
          rw [h1] at hEv; dsimp only at hEv
          have hVal := (ih _ (by simp at hle; omega)).1 e le_rfl hP.1 hE h1
          have hE1 : EnvAllocLt n (env.set v q.1) := fun w rw hw => by
            simp only [Env.set] at hw; by_cases hEq : w = v
            · subst hEq; simp only [beq_self_eq_true, ↓reduceIte, Option.some.injEq] at hw; subst hw; exact hVal
            · simp only [beq_false_of_ne hEq, Bool.false_eq_true, ↓reduceIte] at hw; exact hE w rw hw
          exact (ih _ (by simp at hle; omega)).2 rest le_rfl hP.2 hE1 hEv

end Slinky.Builder
