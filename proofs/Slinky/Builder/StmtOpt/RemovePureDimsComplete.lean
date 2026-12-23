/-
Sequential completeness proof for `removePureDims` (`removePureDims_complete`).

Structure:
1. `RpdCompState` invariant & reverse-direction pure-evaluation transport (`orig → opt`).
2. `SemInitStep`, `execCopyStmt`, `CallbackTotalOnValid`, and `wrapFlatSlices` transport
   across `HeapRel` and `SliceRelList`.
3. `EnvAllocLt` view helpers & main completeness induction (`removePureDimsAux_complete_all`
   and top-level `removePureDims_complete`).
-/

module

public import Slinky.Builder.StmtOpt.SemInit
public import Slinky.Builder.StmtOpt.RemovePureDimsSlice

@[expose] public section

namespace Slinky.Builder

/-! ### Section 1: State Invariant & Reverse-Direction Pure Evaluation -/

/-- Full state bisimulation invariant for `removePureDims_complete`. -/
structure RpdCompState (n₀ : Nat) (φ : AllocId → Option AllocId) (I : BufPtr → Prop)
    (stOpt stOrig : RuntimeState) : Prop where
  heap_rel : HeapRel n₀ φ (fun _ _ => True) stOpt.heap stOrig.heap
  sems_rel : SemsRelInit φ I stOpt.sems stOrig.sems
  init_lt : InitSemsLt stOrig.heap.allocs.length I
  trace_eq : stOpt.trace = stOrig.trace
  token_eq : stOpt.nextTraceToken = stOrig.nextTraceToken

section PureRev
variable {φ : AllocId → Option AllocId} {fnEnv : PureExprEnv} {td : TaskId → Bool} {eOpt eOrig : Env}

private theorem evalIntExpr_rel_rev {stOpt stOrig : RuntimeState} {e : Expr} {x : Int}
    (hP : isPureExpr e = true) (hV : EnvValRel φ eOpt eOrig)
    (hEv : evalIntExpr fnEnv td eOrig stOrig e = .ok (x, stOrig)) :
    evalIntExpr fnEnv td eOpt stOpt e = .ok (x, stOpt) := by
  have hR := evalIntExpr_rel fnEnv td hP hV (stOpt := stOpt) (stOrig := stOrig); rw [hEv] at hR
  cases h1 : evalIntExpr fnEnv td eOpt stOpt e <;> rw [h1] at hR <;> [cases hR; (rcases hR with ⟨rfl, rfl, _⟩; rfl)]

private theorem evalOptIntExpr_rel_rev {stOpt stOrig : RuntimeState} {oe : Option Expr} {defV x : Int}
    (hP : isPureOptExpr oe = true) (hV : EnvValRel φ eOpt eOrig)
    (hEv : evalOptIntExpr fnEnv td eOrig stOrig oe defV = .ok (x, stOrig)) :
    evalOptIntExpr fnEnv td eOpt stOpt oe defV = .ok (x, stOpt) := by
  have hR := evalOptIntExpr_rel fnEnv td defV hP hV (stOpt := stOpt) (stOrig := stOrig); rw [hEv] at hR
  cases h1 : evalOptIntExpr fnEnv td eOpt stOpt oe defV <;> rw [h1] at hR <;> [cases hR; (rcases hR with ⟨rfl, rfl, _⟩; rfl)]

private theorem evalIntervalExpr_rel_rev {stOpt stOrig : RuntimeState} {ivE : IntervalExpr} {iv : Interval}
    (hP : isPureIntervalExpr ivE = true) (hV : EnvValRel φ eOpt eOrig)
    (hEv : evalIntervalExpr fnEnv td eOrig stOrig ivE = .ok (iv, stOrig)) :
    evalIntervalExpr fnEnv td eOpt stOpt ivE = .ok (iv, stOpt) := by
  have hR := evalIntervalExpr_rel fnEnv td hP hV (stOpt := stOpt) (stOrig := stOrig); rw [hEv] at hR
  cases h1 : evalIntervalExpr fnEnv td eOpt stOpt ivE <;> rw [h1] at hR <;> [cases hR; (rcases hR with ⟨rfl, rfl, _⟩; rfl)]

private theorem evalIntervalExprWithDefault_rel_rev {stOpt stOrig : RuntimeState} {ivE : IntervalExpr}
    {defIv iv : Interval} (hP : isPureIntervalExpr ivE = true) (hV : EnvValRel φ eOpt eOrig)
    (hEv : evalIntervalExprWithDefault fnEnv td eOrig stOrig ivE defIv = .ok (iv, stOrig)) :
    evalIntervalExprWithDefault fnEnv td eOpt stOpt ivE defIv = .ok (iv, stOpt) := by
  have hR := evalIntervalExprWithDefault_rel fnEnv td defIv hP hV (stOpt := stOpt) (stOrig := stOrig)
  rw [hEv] at hR
  cases h1 : evalIntervalExprWithDefault fnEnv td eOpt stOpt ivE defIv <;> rw [h1] at hR <;>
    [cases hR; (rcases hR with ⟨rfl, rfl, _⟩; rfl)]

private theorem evalOptIntervalList_rel_rev {stOpt stOrig : RuntimeState} {bs : List IntervalExpr}
    {vals : List (Option Int × Option Int)} (hP : bs.all isPureIntervalExpr = true)
    (hV : EnvValRel φ eOpt eOrig) (hEv : evalOptIntervalList fnEnv td eOrig stOrig bs = .ok (vals, stOrig)) :
    evalOptIntervalList fnEnv td eOpt stOpt bs = .ok (vals, stOpt) := by
  have hR := evalOptIntervalList_rel fnEnv td hP hV (stOpt := stOpt) (stOrig := stOrig); rw [hEv] at hR
  cases h1 : evalOptIntervalList fnEnv td eOpt stOpt bs <;> rw [h1] at hR <;> [cases hR; (rcases hR with ⟨rfl, rfl, _⟩; rfl)]

private theorem evalOptIntExprList_rel_rev {stOpt stOrig : RuntimeState} {es : List (Option Expr)}
    {vals : List (Option Int)} (hP : isPureExprOptList es = true) (hV : EnvValRel φ eOpt eOrig)
    (hEv : evalOptIntExprList fnEnv td eOrig stOrig es = .ok (vals, stOrig)) :
    evalOptIntExprList fnEnv td eOpt stOpt es = .ok (vals, stOpt) := by
  have hR := evalOptIntExprList_rel fnEnv td es eOpt eOrig stOpt stOrig hP hV; rw [hEv] at hR
  cases h1 : evalOptIntExprList fnEnv td eOpt stOpt es <;> rw [h1] at hR <;> [cases hR; (rcases hR with ⟨rfl, rfl, _⟩; rfl)]

private theorem evalIntExprList_rel_rev {stOpt stOrig : RuntimeState} {es : List Expr} {vals : List Int}
    (hP : isPureExprList es = true) (hV : EnvValRel φ eOpt eOrig)
    (hEv : evalIntExprList fnEnv td eOrig stOrig es = .ok (vals, stOrig)) :
    evalIntExprList fnEnv td eOpt stOpt es = .ok (vals, stOpt) := by
  have hR := evalIntExprList_rel fnEnv td es eOpt eOrig stOpt stOrig hP hV; rw [hEv] at hR
  cases h1 : evalIntExprList fnEnv td eOpt stOpt es <;> rw [h1] at hR <;> [cases hR; (rcases hR with ⟨rfl, rfl, _⟩; rfl)]

private theorem evalDimExprs_rel_rev {stOpt stOrig : RuntimeState} {ds : List DimExpr} {defS defF : Int}
    {vals : List DimVal} (hP : ds.all isPureDimExpr = true) (hV : EnvValRel φ eOpt eOrig)
    (hEv : evalDimExprs fnEnv td eOrig stOrig ds defS defF = .ok (vals, stOrig)) :
    evalDimExprs fnEnv td eOpt stOpt ds defS defF = .ok (vals, stOpt) := by
  have hR := evalDimExprs_rel fnEnv td defS defF hP hV (stOpt := stOpt) (stOrig := stOrig); rw [hEv] at hR
  cases h1 : evalDimExprs fnEnv td eOpt stOpt ds defS defF <;> rw [h1] at hR <;> [cases hR; (rcases hR with ⟨rfl, rfl, _⟩; rfl)]

private theorem evalExpr_rel_rev {stOpt stOrig : RuntimeState} {e : Expr} {rvOrig : RuntimeVal}
    (hP : isPureExpr e = true) (hV : EnvValRel φ eOpt eOrig)
    (hEv : evalExpr fnEnv td eOrig stOrig e = .ok (rvOrig, stOrig)) :
    ∃ rvOpt, ValRel φ rvOpt rvOrig ∧ evalExpr fnEnv td eOpt stOpt e = .ok (rvOpt, stOpt) := by
  have hR := evalExpr_rel fnEnv td e eOpt eOrig stOpt stOrig hP hV; rw [hEv] at hR
  cases h1 : evalExpr fnEnv td eOpt stOpt e with
  | error _ => rw [h1] at hR; cases hR
  | ok q1 => rw [h1] at hR; rcases hR with ⟨hVR, rfl, _⟩; exact ⟨q1.1, hVR, rfl⟩

private theorem evalLetExprBindings_rel_rev {stOpt stOrig : RuntimeState} {lets : List (Var × Expr)}
    {eOrig' : Env} (hP : isPureExprLets lets = true) (hV : EnvValRel φ eOpt eOrig)
    (hEv : evalLetExprBindings fnEnv td eOrig stOrig lets = .ok (eOrig', stOrig)) :
    ∃ eOpt', EnvValRel φ eOpt' eOrig' ∧ evalLetExprBindings fnEnv td eOpt stOpt lets = .ok (eOpt', stOpt) := by
  have hR := evalLetExprBindings_rel fnEnv td lets eOpt eOrig stOpt stOrig hP hV; rw [hEv] at hR
  cases h1 : evalLetExprBindings fnEnv td eOpt stOpt lets with
  | error _ => rw [h1] at hR; cases hR
  | ok q1 => rw [h1] at hR; rcases hR with ⟨hVR, rfl, _⟩; exact ⟨q1.1, hVR, rfl⟩

private theorem evalSemPairs_rel_rev {stOpt stOrig : RuntimeState} {fn : Intrinsic} :
    ∀ (args : List (Option Expr)), isPureExprOptList args = true → EnvValRel φ eOpt eOrig →
      ∀ pairsOrig, evalSemPairs fnEnv td eOrig stOrig fn args = .ok (pairsOrig, stOrig) →
        ∃ pairsOpt, evalSemPairs fnEnv td eOpt stOpt fn args = .ok (pairsOpt, stOpt) ∧
          List.Forall₂ (fun a b => PtrRel φ a.1 b.1 ∧ a.2 = b.2) pairsOpt pairsOrig
  | [], _, _, pairsOrig, hEv => by
    simp only [evalSemPairs, Except.ok.injEq, Prod.mk.injEq] at hEv; rcases hEv with ⟨rfl, _⟩
    exact ⟨[], by simp [evalSemPairs], .nil⟩
  | [some _], _, _, _, hEv => by simp [evalSemPairs] at hEv
  | none :: _, _, _, _, hEv => by simp [evalSemPairs] at hEv
  | some semE :: cntE? :: rest, hP, hV, pairsOrig, hEv => by
    simp only [isPureExprOptList, Bool.and_eq_true] at hP
    simp only [evalSemPairs, bind, Except.bind] at hEv ⊢
    cases hS : evalExpr fnEnv td eOrig stOrig semE with
    | error _ => rw [hS] at hEv; cases hEv
    | ok qs =>
      rcases qs with ⟨sv, s1⟩; rw [hS] at hEv; dsimp only at hEv
      obtain ⟨rfl, _⟩ := pure_eval_eq_st (fun a b => evalExpr_of_isPure _ _ _ eOrig a b semE hP.1) hS
      obtain ⟨svOpt, hSvR, hSOpt⟩ := evalExpr_rel_rev hP.1 hV hS
      rw [hSOpt]; dsimp only
      cases sv with
      | ptr op =>
        cases op with
        | none => cases hEv
        | some bpOrig =>
          cases svOpt with
          | ptr opOpt =>
            cases opOpt with
            | none => cases hSvR
            | some bpOpt =>
              dsimp only at hEv ⊢
              cases cntE? with
              | none =>
                dsimp only at hEv ⊢; simp only [isPureExprOptList] at hP
                cases hM : evalSemPairs fnEnv td eOrig stOrig fn rest with
                | error _ => rw [hM] at hEv; cases hEv
                | ok qm =>
                  rw [hM] at hEv; simp only [Except.ok.injEq, Prod.mk.injEq] at hEv; rcases hEv with ⟨rfl, rfl⟩
                  obtain ⟨mOpt, hMOpt, hRelM⟩ := evalSemPairs_rel_rev rest hP.2 hV qm.1 hM
                  rw [hMOpt]; exact ⟨(bpOpt, 1) :: mOpt, rfl, .cons ⟨hSvR, rfl⟩ hRelM⟩
              | some ce =>
                dsimp only at hEv ⊢; simp only [isPureExprOptList, Bool.and_eq_true] at hP
                cases hC : evalExpr fnEnv td eOrig stOrig ce with
                | error _ => rw [hC] at hEv; cases hEv
                | ok qc =>
                  rcases qc with ⟨cv, s2⟩; rw [hC] at hEv; dsimp only at hEv
                  obtain ⟨rfl, _⟩ := pure_eval_eq_st (fun a b => evalExpr_of_isPure _ _ _ eOrig a b ce hP.2.1) hC
                  obtain ⟨cvOpt, hCvR, hCOpt⟩ := evalExpr_rel_rev hP.2.1 hV hC
                  rw [hCOpt]; dsimp only
                  cases cv with
                  | int cnt =>
                    cases cvOpt with
                    | int cntOpt =>
                      simp only [ValRel] at hCvR; subst hCvR; dsimp only at hEv ⊢
                      cases hM : evalSemPairs fnEnv td eOrig stOrig fn rest with
                      | error _ => rw [hM] at hEv; cases hEv
                      | ok qm =>
                        rw [hM] at hEv; simp only [Except.ok.injEq, Prod.mk.injEq] at hEv; rcases hEv with ⟨rfl, rfl⟩
                        obtain ⟨mOpt, hMOpt, hRelM⟩ := evalSemPairs_rel_rev rest hP.2.2 hV qm.1 hM
                        rw [hMOpt]; exact ⟨(bpOpt, cntOpt) :: mOpt, rfl, .cons ⟨hSvR, rfl⟩ hRelM⟩
                    | _ => cases hCvR
                  | _ => cases hEv
          | _ => cases hSvR
      | _ => cases hEv

private theorem envValRel_set {v : Var} {rOpt rOrig : RuntimeVal}
    (hV : EnvValRel φ eOpt eOrig) (hR : ValRel φ rOpt rOrig) :
    EnvValRel φ (eOpt.set v rOpt) (eOrig.set v rOrig) := by
  intro w; simp only [Env.set]; by_cases hEq : w = v
  · subst hEq; simp [hR]
  · simp only [beq_false_of_ne hEq, Bool.false_eq_true, ↓reduceIte]; exact hV w

private theorem envValRel_set_buf {v : Var} {bOpt bOrig : BufferVal}
    (hV : EnvValRel φ eOpt eOrig) (hR : BufRel φ bOpt bOrig) :
    EnvValRel φ (eOpt.set v (.buf bOpt)) (eOrig.set v (.buf bOrig)) :=
  envValRel_set hV hR

private theorem envValRel_set_int {v : Var} (x : Int) (hV : EnvValRel φ eOpt eOrig) :
    EnvValRel φ (eOpt.set v (.int x)) (eOrig.set v (.int x)) :=
  envValRel_set hV rfl

private theorem envValRel_lookupBuf (hV : EnvValRel φ eOpt eOrig) {v : Var} {bOrig : BufferVal}
    (hLk : eOrig.lookupBuf v = some bOrig) :
    ∃ bOpt, eOpt.lookupBuf v = some bOpt ∧ BufRel φ bOpt bOrig := by
  have hv := hV v; unfold Env.lookupBuf at hLk ⊢
  cases h2 : eOrig v with
  | none => simp [h2] at hLk
  | some r2 =>
    rw [h2] at hLk hv; cases r2 <;> simp [RuntimeVal.asBuf?] at hLk; subst hLk
    cases h1 : eOpt v with
    | none => rw [h1] at hv; cases hv
    | some r1 => rw [h1] at hv; cases r1 <;> simp [ValRel] at hv; exact ⟨_, rfl, hv⟩

private theorem lookupBuffers_rel_rev (hV : EnvValRel φ eOpt eOrig) :
    ∀ {syms : List Var} {bsOrig : List BufferVal},
      lookupBuffers eOrig syms = .ok bsOrig →
      ∃ bsOpt, lookupBuffers eOpt syms = .ok bsOpt ∧ bsOpt.length = bsOrig.length ∧
        ∀ (i : Nat) b1 b2, bsOpt[i]? = some b1 → bsOrig[i]? = some b2 → BufRel φ b1 b2
  | [], bsOrig, hLk => by
    simp only [lookupBuffers, List.mapM_nil, pure, Except.pure, Except.ok.injEq] at hLk
    subst hLk; exact ⟨[], rfl, rfl, fun _ _ _ h => by cases h⟩
  | v :: rest, bsOrig, hLk => by
    simp only [lookupBuffers, List.mapM_cons, bind, Except.bind] at hLk ⊢
    cases hLv : eOrig.lookupBuf v with
    | none => rw [hLv] at hLk; cases hLk
    | some bOrig =>
      rw [hLv] at hLk; dsimp only at hLk
      obtain ⟨bOpt, hOptV, hBr⟩ := envValRel_lookupBuf hV hLv
      cases hRest : lookupBuffers eOrig rest with
      | error _ => unfold lookupBuffers at hRest; rw [hRest] at hLk; cases hLk
      | ok tailOrig =>
        have hRest' := hRest; unfold lookupBuffers at hRest'; rw [hRest'] at hLk
        simp only [pure, Except.pure, Except.ok.injEq] at hLk; subst hLk
        obtain ⟨tailOpt, hTailOpt, hLen, hAt⟩ := lookupBuffers_rel_rev hV hRest
        unfold lookupBuffers at hTailOpt; rw [hOptV, hTailOpt]
        refine ⟨bOpt :: tailOpt, rfl, by simp [hLen], ?_⟩
        intro i a b ha hb; cases i with
        | zero => simp only [List.getElem?_cons_zero, Option.some.injEq] at ha hb; subst ha; subst hb; exact hBr
        | succ k => exact hAt k a b ha hb

end PureRev

/-! ### Section 2: `SemInitStep`, `execCopyStmt`, Callback, and `wrapFlatSlices` Transport -/

private theorem ptrRel_eq_iff {φ : AllocId → Option AllocId}
    (hInj : ∀ i1 j1 i2, φ i1 = some i2 → φ j1 = some i2 → i1 = j1)
    {p₁ p₂ q₁ q₂ : BufPtr} (hp : PtrRel φ p₁ p₂) (hq : PtrRel φ q₁ q₂) :
    q₁ = p₁ ↔ q₂ = p₂ := by
  rcases p₁ with ⟨bk1, co1⟩; rcases p₂ with ⟨bk2, co2⟩
  rcases q₁ with ⟨bk3, co3⟩; rcases q₂ with ⟨bk4, co4⟩
  simp only [PtrRel, BufPtr.mk.injEq] at hp hq ⊢
  constructor
  · rintro ⟨rfl, rfl⟩; refine ⟨?_, hq.1.symm.trans hp.1⟩
    cases bk3 <;> cases bk2 <;> cases bk4 <;> simp [BackingRel] at hp hq ⊢
    · exact Option.some.inj (hq.2.symm.trans hp.2)
    · exact hq.2.symm.trans hp.2
  · rintro ⟨rfl, rfl⟩; refine ⟨?_, hq.1.trans hp.1.symm⟩
    cases bk1 <;> cases bk4 <;> cases bk3 <;> simp [BackingRel] at hp hq ⊢
    · exact hInj _ _ _ hq.2 hp.2
    · exact hq.2.trans hp.2.symm

private theorem semsRelInit_foldl_add {φ : AllocId → Option AllocId} {I : BufPtr → Prop}
    (hInj : ∀ i1 j1 i2, φ i1 = some i2 → φ j1 = some i2 → i1 = j1) (sign : Int) :
    ∀ {psOpt psOrig : List (BufPtr × Int)} {sOpt sOrig : Semaphores},
      List.Forall₂ (fun a b => PtrRel φ a.1 b.1 ∧ a.2 = b.2) psOpt psOrig →
      SemsRelInit φ I sOpt sOrig →
      SemsRelInit φ I (psOpt.foldl (fun s (p, c) => s.add p (sign * c)) sOpt)
                      (psOrig.foldl (fun s (p, c) => s.add p (sign * c)) sOrig)
  | [], [], _, _, .nil, hS => hS
  | (p1, c1) :: _, (p2, c2) :: _, s1, s2, .cons ⟨hp, hc⟩ hr, hS => by
    subst hc; simp only [List.foldl_cons]
    refine semsRelInit_foldl_add hInj sign hr fun q1 q2 hq hIq => ?_
    have hIff := ptrRel_eq_iff hInj hp hq
    simp only [Semaphores.add, beq_iff_eq]
    by_cases h1 : q1 = p1
    · have h2 : q2 = p2 := hIff.mp h1; simp only [h1, h2, ↓reduceIte]; rw [← h1, ← h2, hS q1 q2 hq hIq]
    · simp only [h1, mt hIff.mpr h1, ↓reduceIte, hS q1 q2 hq hIq]

private theorem semInitStep_heap_eq {fnEnv : PureExprEnv} {env : Env} {st st' : RuntimeState}
    {I I' : BufPtr → Prop} {cond : Expr} (h : SemInitStep fnEnv env st I cond st' I') :
    st'.heap = st.heap := by
  cases h <;> rfl

private theorem semInitStep_rel {n₀ : Nat} {φ : AllocId → Option AllocId} {fnEnv : PureExprEnv}
    {eOpt eOrig : Env} {stOpt stOrig stOrig' : RuntimeState} {I I' : BufPtr → Prop} {cond : Expr}
    (hSt : RpdCompState n₀ φ I stOpt stOrig) (hV : EnvValRel φ eOpt eOrig)
    (hEOrigLt : EnvAllocLt stOrig.heap.allocs.length eOrig)
    (hStep : SemInitStep fnEnv eOrig stOrig I cond stOrig' I') :
    ∃ vOpt stOpt', evalExpr fnEnv (fun _ => true) eOpt stOpt cond = .ok (vOpt, stOpt') ∧
      vOpt.isTruthy = true ∧ RpdCompState n₀ φ I' stOpt' stOrig' := by
  cases hStep with
  | pure hP hEv hTr =>
    obtain ⟨vOpt, hVR, hEvOpt⟩ := evalExpr_rel_rev hP hV hEv
    exact ⟨vOpt, stOpt, hEvOpt, (valRel_isTruthy hVR).trans hTr, hSt⟩
  | semInit hPs hPc hEvS hEvC =>
    rename_i semE cntE? pOrig cnt
    obtain ⟨svOpt, hSvR, hSOpt⟩ := evalExpr_rel_rev (stOpt := stOpt) hPs hV hEvS
    cases svOpt with
    | ptr opOpt =>
      cases opOpt with
      | none => cases hSvR
      | some pOpt =>
        have hCOpt := evalOptIntExpr_rel_rev (stOpt := stOpt) hPc hV hEvC
        have hEvOpt : evalExpr fnEnv (fun _ => true) eOpt stOpt (.intrinsic .semaphoreInit [some semE, cntE?]) =
            .ok (.int 1, { stOpt with sems := stOpt.sems.set pOpt cnt }) := by
          simp only [evalExpr, bind, Except.bind, hSOpt]
          cases cntE? with
          | none => simp [evalOptIntExpr] at hCOpt; subst hCOpt; rfl
          | some ce =>
            simp only [evalOptIntExpr, evalIntExpr, bind, Except.bind] at hCOpt
            cases hC : evalExpr fnEnv (fun _ => true) eOpt stOpt ce with
            | error _ => rw [hC] at hCOpt; cases hCOpt
            | ok qc =>
              rcases qc with ⟨cv, sc⟩; rw [hC] at hCOpt
              cases cv with
              | int n => simp only [Except.ok.injEq, Prod.mk.injEq] at hCOpt; rcases hCOpt with ⟨rfl, rfl⟩; simp [hC]
              | _ => cases hCOpt
        have hPLt : ∀ id, pOrig.backing = .alloc id → id.id < stOrig.heap.allocs.length :=
          evalExpr_allocLt semE hPs hEOrigLt hEvS
        refine ⟨.int 1, { stOpt with sems := stOpt.sems.set pOpt cnt }, hEvOpt, rfl,
          ⟨hSt.heap_rel, ?_, ?_, hSt.trace_eq, hSt.token_eq⟩⟩
        · intro qOpt qOrig hq hIq
          have hIff := ptrRel_eq_iff hSt.heap_rel.inj hSvR hq
          simp only [Semaphores.set, beq_iff_eq]
          rcases hIq with hOld | rfl
          · by_cases h1 : qOpt = pOpt
            · simp [h1, hIff.mp h1]
            · simp [h1, mt hIff.mpr h1, hSt.sems_rel qOpt qOrig hq hOld]
          · simp [hIff.mpr rfl]
        · intro q id hq hbk; rcases hq with hOld | rfl
          · exact hSt.init_lt q id hOld hbk
          · exact hPLt id hbk
    | _ => cases hSvR
  | semSignal hP hPs =>
    obtain ⟨psOpt, hPsOpt, hRel⟩ := evalSemPairs_rel_rev (stOpt := stOpt) _ hP hV _ hPs
    refine ⟨.int 1, { stOpt with sems := psOpt.foldl (fun s (p, c) => s.add p c) stOpt.sems },
      by simp [evalExpr, bind, Except.bind, hPsOpt], rfl,
      ⟨hSt.heap_rel, ?_, hSt.init_lt, hSt.trace_eq, hSt.token_eq⟩⟩
    have hS := semsRelInit_foldl_add hSt.heap_rel.inj 1 hRel hSt.sems_rel
    simpa [Int.one_mul] using hS
  | semWait hP hPs hInitAll hAllGe =>
    rename_i args pairs
    obtain ⟨psOpt, hPsOpt, hRel⟩ := evalSemPairs_rel_rev (stOpt := stOpt) args hP hV pairs hPs
    have hAllGeOpt : psOpt.all (fun (p, c) => decide (stOpt.sems p ≥ c)) = true := by
      rw [List.all_eq_true]; intro pc hpc
      have ⟨pc2, hpc2, hPr, hEqC⟩ : ∃ b ∈ pairs, PtrRel φ pc.1 b.1 ∧ pc.2 = b.2 := by
        suffices ∀ (l1 l2 : List (BufPtr × Int)), List.Forall₂ (fun a b => PtrRel φ a.1 b.1 ∧ a.2 = b.2) l1 l2 →
            ∀ x ∈ l1, ∃ b ∈ l2, PtrRel φ x.1 b.1 ∧ x.2 = b.2 from this psOpt pairs hRel pc hpc
        intro l1 l2 hF; induction hF with
        | nil => intro _ hx; cases hx
        | cons hhd _ ih =>
          intro x hx; rcases List.mem_cons.mp hx with rfl | hT
          · exact ⟨_, List.mem_cons_self, hhd.1, hhd.2⟩
          · obtain ⟨b, hb, h1, h2⟩ := ih x hT; exact ⟨b, List.mem_cons_of_mem _ hb, h1, h2⟩
      have hGe2 := List.all_eq_true.mp hAllGe pc2 hpc2
      rcases pc with ⟨p, c⟩; dsimp only at hPr hEqC ⊢
      rw [hSt.sems_rel p pc2.1 hPr (hInitAll pc2.1 pc2.2 hpc2), hEqC]; exact hGe2
    refine ⟨.int 1, { stOpt with sems := psOpt.foldl (fun s (p, c) => s.add p (-c)) stOpt.sems },
      by simp [evalExpr, bind, Except.bind, hPsOpt, hAllGeOpt], rfl,
      ⟨hSt.heap_rel, ?_, hSt.init_lt, hSt.trace_eq, hSt.token_eq⟩⟩
    have hS := semsRelInit_foldl_add hSt.heap_rel.inj (-1) hRel hSt.sems_rel
    simpa [Int.neg_mul, Int.one_mul] using hS

private theorem heapMetaPreserved_len_le {h h' : Heap} (hm : HeapMetaPreserved h h') :
    h.allocs.length ≤ h'.allocs.length := by
  by_contra hGt; have hLt : h'.allocs.length < h.allocs.length := by omega
  obtain ⟨_, ha', _⟩ := hm ⟨h'.allocs.length⟩ _ (List.getElem?_eq_getElem hLt)
  have := (List.getElem?_eq_some_iff.mp ha').1; dsimp only at this; omega

private def OptBufRel (φ : AllocId → Option AllocId) : Option BufferVal → Option BufferVal → Prop
  | none, none => True
  | some p1, some p2 => BufRel φ p1 p2
  | _, _ => False

private theorem execCopyStmt_rel_rpd {n₀ : Nat} {φ : AllocId → Option AllocId} {I : BufPtr → Prop}
    {fnEnv : PureExprEnv} {eOpt eOrig : Env} {stOpt stOrig stOrig' : RuntimeState}
    {srcOpt srcOrig dstOpt dstOrig : BufferVal} {srcX : List Expr} {dstX : List Var}
    {padOpt? padOrig? : Option BufferVal}
    (hP : isPureExprList srcX = true) (hSt : RpdCompState n₀ φ I stOpt stOrig) (hV : EnvValRel φ eOpt eOrig)
    (hSrc : BufRel φ srcOpt srcOrig) (hDst : BufRel φ dstOpt dstOrig)
    (hPad : OptBufRel φ padOpt? padOrig?)
    (hCopy : execCopyStmt fnEnv (fun _ => true) eOrig stOrig srcOrig srcX dstOrig dstX padOrig? = .ok stOrig') :
    ∃ stOpt', execCopyStmt fnEnv (fun _ => true) eOpt stOpt srcOpt srcX dstOpt dstX padOpt? = .ok stOpt' ∧
      RpdCompState n₀ φ I stOpt' stOrig' ∧
      stOrig.heap.allocs.length ≤ stOrig'.heap.allocs.length := by
  unfold execCopyStmt at hCopy ⊢
  rw [bufRel_isEmpty hDst, bufRel_isNull hDst]
  by_cases hSkip : (dstOrig.isEmpty || dstOrig.isNull) = true
  · simp only [hSkip, ↓reduceIte, pure, Except.pure, Except.ok.injEq] at hCopy ⊢
    subst hCopy; exact ⟨stOpt, rfl, hSt, le_rfl⟩
  · simp only [hSkip, Bool.false_eq_true, ↓reduceIte,
      show dstOpt.domain = dstOrig.domain by simp [BufferVal.domain, hDst.2.1]] at hCopy ⊢
    have hMask : ∀ (h : Heap) (b : BufferVal), BufMaskOk (fun _ _ => True) h b := fun _ _ _ _ _ _ _ _ => trivial
    suffices ∀ (cs : List Coord) (s1 s2 s2' : RuntimeState),
        RpdCompState n₀ φ I s1 s2 →
        cs.foldlM (fun curSt c => do
          let (cSrc, st₁) ← evalIntExprList fnEnv (fun _ => true) (bindOutputCoords eOrig dstX c) curSt srcX
          if !srcOrig.isNull && srcOrig.containsCoord cSrc then
            match st₁.heap.readBuf srcOrig cSrc with
            | some v => match st₁.heap.writeBuf dstOrig c v with | some h' => .ok { st₁ with heap := h' } | none => .error .outOfBounds
            | none => .error .outOfBounds
          else match padOrig? with
            | some pb =>
              if !pb.isNull && pb.containsCoord c then
                match st₁.heap.readBuf pb c with
                | some v => match st₁.heap.writeBuf dstOrig c v with | some h' => .ok { st₁ with heap := h' } | none => .error .outOfBounds
                | none => .error .outOfBounds
              else .error .outOfBounds
            | none => .ok st₁) s2 = .ok s2' →
        ∃ s1', cs.foldlM (fun curSt c => do
          let (cSrc, st₁) ← evalIntExprList fnEnv (fun _ => true) (bindOutputCoords eOpt dstX c) curSt srcX
          if !srcOpt.isNull && srcOpt.containsCoord cSrc then
            match st₁.heap.readBuf srcOpt cSrc with
            | some v => match st₁.heap.writeBuf dstOpt c v with | some h' => .ok { st₁ with heap := h' } | none => .error .outOfBounds
            | none => .error .outOfBounds
          else match padOpt? with
            | some pb =>
              if !pb.isNull && pb.containsCoord c then
                match st₁.heap.readBuf pb c with
                | some v => match st₁.heap.writeBuf dstOpt c v with | some h' => .ok { st₁ with heap := h' } | none => .error .outOfBounds
                | none => .error .outOfBounds
              else .error .outOfBounds
            | none => .ok st₁) s1 = .ok s1' ∧ RpdCompState n₀ φ I s1' s2' ∧ s2.heap.allocs.length ≤ s2'.heap.allocs.length from
      this (Box.allCoords dstOrig.domain) stOpt stOrig stOrig' hSt hCopy
    intro cs; induction cs with
    | nil => intro s1 s2 s2' hS h; simp only [List.foldlM_nil, pure, Except.pure, Except.ok.injEq] at h; subst h; exact ⟨s1, rfl, hS, le_rfl⟩
    | cons c rest ih =>
      intro s1 s2 s2' hS h; simp only [List.foldlM_cons, bind, Except.bind] at h ⊢
      have hVC : EnvValRel φ (bindOutputCoords eOpt dstX c) (bindOutputCoords eOrig dstX c) := by
        clear h ih
        suffices ∀ (xs : List Var) (k : Nat) (a b : Env), EnvValRel φ a b →
            EnvValRel φ (xs.zipIdx k |>.foldl (fun e (v, i) => e.set v (.int (c.getD i 0))) a)
                        (xs.zipIdx k |>.foldl (fun e (v, i) => e.set v (.int (c.getD i 0))) b) from this dstX 0 eOpt eOrig hV
        intro xs; induction xs with
        | nil => intros; exact ‹_›
        | cons x xs ihx => intro k a b hab; simp only [List.zipIdx_cons, List.foldl_cons]; exact ihx _ _ _ (envValRel_set_int _ hab)
      cases hSc : evalIntExprList fnEnv (fun _ => true) (bindOutputCoords eOrig dstX c) s2 srcX with
      | error _ => rw [hSc] at h; cases h
      | ok qs =>
        rcases qs with ⟨cSrc, sMid⟩; rw [hSc] at h; dsimp only at h
        obtain ⟨rfl, _⟩ := pure_eval_eq_st (fun a b => evalIntExprList_of_isPure _ _ _ _ a b srcX hP) hSc
        rw [evalIntExprList_rel_rev hP hVC hSc]; dsimp only
        have hWriteStep : ∀ {s1 s2 s2Mid : RuntimeState} (hS : RpdCompState n₀ φ I s1 s2) {r1 r2 : BufferVal} (cR : Coord),
            BufRel φ r1 r2 →
            (match s2.heap.readBuf r2 cR with
             | some v => match s2.heap.writeBuf dstOrig c v with | some h' => Except.ok { s2 with heap := h' } | none => Except.error EvalError.outOfBounds
             | none => Except.error EvalError.outOfBounds) = Except.ok s2Mid →
            ∃ s1Mid, (match s1.heap.readBuf r1 cR with
             | some v => match s1.heap.writeBuf dstOpt c v with | some h' => Except.ok { s1 with heap := h' } | none => Except.error EvalError.outOfBounds
             | none => Except.error EvalError.outOfBounds) = Except.ok s1Mid ∧ RpdCompState n₀ φ I s1Mid s2Mid ∧ s2.heap.allocs.length ≤ s2Mid.heap.allocs.length := by
          intro s1 s2 s2Mid hS r1 r2 cR hR hW
          rw [bufRel_readBuf hS.heap_rel hR (hMask _ _) cR]
          cases hRd : s2.heap.readBuf r2 cR with
          | none => rw [hRd] at hW; cases hW
          | some v =>
            rw [hRd] at hW; dsimp only at hW ⊢
            have hWB := bufRel_writeBuf hS.heap_rel hDst c v
            cases hW2 : s2.heap.writeBuf dstOrig c v with
            | none => rw [hW2] at hW; cases hW
            | some h2' =>
              rw [hW2, Except.ok.injEq] at hW; subst hW; rw [hW2] at hWB
              cases hW1 : s1.heap.writeBuf dstOpt c v with
              | none => rw [hW1] at hWB; cases hWB
              | some h1' =>
                rw [hW1] at hWB; rcases hWB with ⟨hH', _, hMeta2⟩
                have hLen2 : s2.heap.allocs.length ≤ h2'.allocs.length := Nat.le_of_eq hMeta2.1.symm
                exact ⟨{ s1 with heap := h1' }, rfl, ⟨hH', hS.sems_rel, initSemsLt_mono hLen2 hS.init_lt, hS.trace_eq, hS.token_eq⟩, hLen2⟩
        have hStepEq : ∀ {s1 s2 s2M : RuntimeState} (hS : RpdCompState n₀ φ I s1 s2),
            (if (!srcOrig.isNull && srcOrig.containsCoord cSrc) = true then
               match s2.heap.readBuf srcOrig cSrc with
               | some v => match s2.heap.writeBuf dstOrig c v with | some h' => Except.ok { s2 with heap := h' } | none => Except.error EvalError.outOfBounds
               | none => Except.error EvalError.outOfBounds
             else
               match padOrig? with
               | some pb =>
                 if (!pb.isNull && pb.containsCoord c) = true then
                   match s2.heap.readBuf pb c with
                   | some v => match s2.heap.writeBuf dstOrig c v with | some h' => Except.ok { s2 with heap := h' } | none => Except.error EvalError.outOfBounds
                   | none => Except.error EvalError.outOfBounds
                 else Except.error EvalError.outOfBounds
               | none => Except.ok s2) = Except.ok s2M →
            ∃ s1M,
              (if (!srcOpt.isNull && srcOpt.containsCoord cSrc) = true then
                 match s1.heap.readBuf srcOpt cSrc with
                 | some v => match s1.heap.writeBuf dstOpt c v with | some h' => Except.ok { s1 with heap := h' } | none => Except.error EvalError.outOfBounds
                 | none => Except.error EvalError.outOfBounds
               else
                 match padOpt? with
                 | some pb =>
                   if (!pb.isNull && pb.containsCoord c) = true then
                     match s1.heap.readBuf pb c with
                     | some v => match s1.heap.writeBuf dstOpt c v with | some h' => Except.ok { s1 with heap := h' } | none => Except.error EvalError.outOfBounds
                     | none => Except.error EvalError.outOfBounds
                   else Except.error EvalError.outOfBounds
                 | none => Except.ok s1) = Except.ok s1M ∧
              RpdCompState n₀ φ I s1M s2M ∧ s2.heap.allocs.length ≤ s2M.heap.allocs.length := by
          intro s1 s2 s2M hS hStep
          rw [bufRel_isNull hSrc, bufRel_containsCoord hSrc]
          by_cases hIn : (!srcOrig.isNull && srcOrig.containsCoord cSrc) = true
          · simp only [hIn, ↓reduceIte] at hStep ⊢; exact hWriteStep hS cSrc hSrc hStep
          · simp only [hIn, Bool.false_eq_true, ↓reduceIte] at hStep ⊢
            cases padOpt? with
            | none =>
              cases padOrig? with
              | none => simp only [Except.ok.injEq] at hStep; subst hStep; exact ⟨s1, rfl, hS, le_rfl⟩
              | some _ => cases hPad
            | some p1 =>
              cases padOrig? with
              | none => cases hPad
              | some p2 =>
                dsimp only at hStep ⊢
                rw [bufRel_isNull hPad, bufRel_containsCoord hPad]
                by_cases hInP : (!p2.isNull && p2.containsCoord c) = true
                · simp only [hInP, ↓reduceIte] at hStep ⊢; exact hWriteStep hS c hPad hStep
                · simp only [hInP, Bool.false_eq_true, ↓reduceIte] at hStep; cases hStep
        cases hCur : (if (!srcOrig.isNull && srcOrig.containsCoord cSrc) = true then
            match s2.heap.readBuf srcOrig cSrc with
            | some v => match s2.heap.writeBuf dstOrig c v with | some h' => Except.ok { s2 with heap := h' } | none => Except.error EvalError.outOfBounds
            | none => Except.error EvalError.outOfBounds
          else
            match padOrig? with
            | some pb =>
              if (!pb.isNull && pb.containsCoord c) = true then
                match s2.heap.readBuf pb c with
                | some v => match s2.heap.writeBuf dstOrig c v with | some h' => Except.ok { s2 with heap := h' } | none => Except.error EvalError.outOfBounds
                | none => Except.error EvalError.outOfBounds
              else Except.error EvalError.outOfBounds
            | none => Except.ok s2) with
        | error _ => rw [hCur] at h; cases h
        | ok s2M =>
          rw [hCur] at h; dsimp only at h
          obtain ⟨s1M, hCur1, hSM, hLen1⟩ := hStepEq hS hCur
          rw [hCur1]; dsimp only
          obtain ⟨s1', hR, hSF, hLen2⟩ := ih s1M s2M s2' hSM h
          exact ⟨s1', hR, hSF, le_trans hLen1 hLen2⟩

private theorem heapRel_of_callbackPost_full {n₀ : Nat} {φ : AllocId → Option AllocId}
    {opSpec : OpSpec} {inBufsOpt inBufsOrig outBufsMid outBufsOrig : List BufferVal}
    {scalars : List Int} {hOpt hOpt' hOrig hOrig' : Heap}
    (hH : HeapRel n₀ φ (fun _ _ => True) hOpt hOrig)
    (hInMathEq : inBufsOpt.map (readMathBuf hOpt) = inBufsOrig.map (readMathBuf hOrig))
    (hOutLen : outBufsMid.length = outBufsOrig.length)
    (hOutRel : ∀ (j : Nat) b1 b2, outBufsMid[j]? = some b1 → outBufsOrig[j]? = some b2 → BufRel φ b1 b2)
    (hOutLiveOpt : ∀ ob ∈ outBufsMid, ∀ id, ob.backing = .alloc id → hOpt.isLive id = true)
    (hOutLiveOrig : ∀ ob ∈ outBufsOrig, ∀ id, ob.backing = .alloc id → hOrig.isLive id = true)
    (hPostOpt : CallbackPost opSpec inBufsOpt outBufsMid scalars hOpt hOpt')
    (hPostOrig : CallbackPost opSpec inBufsOrig outBufsOrig scalars hOrig hOrig') :
    HeapRel n₀ φ (fun _ _ => True) hOpt' hOrig' ∧
    hOpt.allocs.length ≤ hOpt'.allocs.length ∧ hOrig.allocs.length ≤ hOrig'.allocs.length := by
  have hLenPres : ∀ {bs : List BufferVal} {h h' : Heap} {inBs : List BufferVal},
      CallbackPost opSpec inBs bs scalars h h' → h.allocs.length ≤ h'.allocs.length := by
    intro bs h h' inBs hP
    by_contra hGt; have hLt : h'.allocs.length < h.allocs.length := by omega
    have hg : h.get? ⟨h'.allocs.length⟩ = some h.allocs[h'.allocs.length] := List.getElem?_eq_getElem hLt
    by_cases hMem : (⟨h'.allocs.length⟩ : AllocId) ∈ bs.filterMap BufferVal.allocId?
    · rw [List.mem_filterMap] at hMem; obtain ⟨ob, hob, hId⟩ := hMem
      have hBk : ob.backing = .alloc ⟨h'.allocs.length⟩ := by cases hb : ob.backing <;> simp [BufferVal.allocId?, BufBacking.allocId?, hb] at hId; subst hId; rfl
      obtain ⟨a', ha', _⟩ := hP.2.1 ob ⟨h'.allocs.length⟩ _ hob hBk hg
      have := (List.getElem?_eq_some_iff.mp ha').1; dsimp only at this; omega
    · have ha' := hP.2.2 ⟨h'.allocs.length⟩ _ hMem hg
      have := (List.getElem?_eq_some_iff.mp ha').1; dsimp only at this; omega
  have hL1 := hLenPres hPostOpt; have hL2 := hLenPres hPostOrig
  have hGetPres : ∀ {bs : List BufferVal} {h h' : Heap} {inBs : List BufferVal},
      CallbackPost opSpec inBs bs scalars h h' → ∀ id a, h.get? id = some a →
      ∃ a', h'.get? id = some a' ∧ a'.dims = a.dims ∧ a'.elemSize = a.elemSize ∧
        a'.storage = a.storage ∧ a'.alive = a.alive ∧
        (∀ key, ¬ CellInWrittenRegion bs id a.dims key → a'.cells key = a.cells key) := by
    intro bs h h' inBs hP id a hg
    by_cases hMem : id ∈ bs.filterMap BufferVal.allocId?
    · rw [List.mem_filterMap] at hMem; obtain ⟨ob, hob, hId⟩ := hMem
      have hBk : ob.backing = .alloc id := by cases hb : ob.backing <;> simp [BufferVal.allocId?, BufBacking.allocId?, hb] at hId; subst hId; rfl
      exact hP.2.1 ob id a hob hBk hg
    · exact ⟨a, hP.2.2 id a hMem hg, rfl, rfl, rfl, rfl, fun _ _ => rfl⟩
  have hCellPair : ∀ {id1 id2 : AllocId} {a1 a2 a1' a2' : Alloc},
      φ id1 = some id2 → hOpt.get? id1 = some a1 → hOrig.get? id2 = some a2 →
      hOpt'.get? id1 = some a1' → hOrig'.get? id2 = some a2' →
      AllocCompat a1' a2' ∧ (a1'.alive = true → ∀ key, a1'.cells key = a2'.cells key) := by
    intro id1 id2 a1 a2 a1' a2' hφ hg1 hg2 hg1' hg2'
    obtain ⟨hComp, hCells⟩ := hH.alloc_rel id1 id2 a1 a2 hφ hg1 hg2
    obtain ⟨b1, hb1, hd1, he1, hs1, hal1, hfr1⟩ := hGetPres hPostOpt id1 a1 hg1
    obtain ⟨b2, hb2, hd2, he2, hs2, hal2, hfr2⟩ := hGetPres hPostOrig id2 a2 hg2
    rw [hg1', Option.some.injEq] at hb1; subst hb1; rw [hg2', Option.some.injEq] at hb2; subst hb2
    have hComp' : AllocCompat a1' a2' := by
      refine ⟨he1.trans (hComp.1.trans he2.symm), hs1.trans (hComp.2.1.trans hs2.symm), hal1.trans (hComp.2.2.1.trans hal2.symm), ?_⟩
      rw [hd1, hd2]; exact hComp.2.2.2
    refine ⟨hComp', fun hAl1' key => ?_⟩
    have hAl1 : a1.alive = true := hal1 ▸ hAl1'
    have hAl2' : a2'.alive = true := hComp'.2.2.1 ▸ hAl1'
    by_cases hW1 : CellInWrittenRegion outBufsMid id1 a1.dims key
    · obtain ⟨ob1, hob1, hbk1, hne1, c, hc1, hkey1⟩ := hW1
      obtain ⟨j, hj, rfl⟩ := List.getElem_of_mem hob1
      have hj2 : j < outBufsOrig.length := hOutLen ▸ hj
      have hBr := hOutRel j _ _ (List.getElem?_eq_getElem hj) (List.getElem?_eq_getElem hj2)
      have hbk2 : outBufsOrig[j].backing = .alloc id2 := by
        have hB := hBr.2.2.2; cases hb2 : outBufsOrig[j].backing <;> simp [hbk1, hb2, BackingRel] at hB
        exact congrArg BufBacking.alloc (Option.some.inj (hB.symm.trans hφ))
      have hRead1 := hPostOpt.1 j _ (List.getElem?_eq_getElem hj) (by simp [BufferVal.isNull, BufBacking.isNone, hbk1]) hne1 c hc1
      have hRead2 := hPostOrig.1 j _ (List.getElem?_eq_getElem hj2) (by simp [BufferVal.isNull, BufBacking.isNone, hbk2])
        ((bufRel_isEmpty hBr).symm.trans hne1) c ((bufRel_ContainsCoord_iff hBr c).mp hc1)
      have hEqOp : hOpt'.readBuf outBufsMid[j] c = hOrig'.readBuf outBufsOrig[j] c := by rw [hRead1, hRead2, hInMathEq]
      unfold Heap.readBuf at hEqOp
      have hCont1 : outBufsMid[j].containsCoord c = true := (containsCoord_iff _ _).mpr hc1
      have hCont2 : outBufsOrig[j].containsCoord c = true := (bufRel_containsCoord hBr c).symm.trans hCont1
      simp only [hCont1, hCont2, Bool.not_true, Bool.false_eq_true, ↓reduceIte, hbk1, hbk2, hg1', hg2', hAl1', hAl2', Alloc.read] at hEqOp
      rw [hd1, hd2, allocCompat_foldCoord_eq hComp, ← bufRel_toAllocCoord hBr c] at hEqOp
      rwa [← hkey1, allocCompat_foldCoord_eq hComp]
    · have hW2 : ¬ CellInWrittenRegion outBufsOrig id2 a2.dims key := fun ⟨ob2, hob2, hbk2, hne2, c, hc2, hkey2⟩ => by
        obtain ⟨j, hj2, rfl⟩ := List.getElem_of_mem hob2
        have hj1 : j < outBufsMid.length := hOutLen.symm ▸ hj2
        have hBr := hOutRel j _ _ (List.getElem?_eq_getElem hj1) (List.getElem?_eq_getElem hj2)
        have hbk1 : outBufsMid[j].backing = .alloc id1 := by
          have hB := hBr.2.2.2; cases hb1 : outBufsMid[j].backing <;> simp [hb1, hbk2, BackingRel] at hB
          exact congrArg BufBacking.alloc (hH.inj _ _ _ hB hφ)
        exact hW1 ⟨outBufsMid[j], List.getElem_mem hj1, hbk1, (bufRel_isEmpty hBr).trans hne2, c,
          (bufRel_ContainsCoord_iff hBr c).mpr hc2, by rw [allocCompat_foldCoord_eq hComp, bufRel_toAllocCoord hBr c]; exact hkey2⟩
      rw [hfr1 key hW1, hfr2 key hW2, hCells hAl1 key trivial]
  refine ⟨⟨le_trans hH.n0_le_opt hL1, le_trans hH.n0_le_orig hL2, ?_,
    fun i1 i2 hφ => let ⟨a, b⟩ := hH.dom_lt i1 i2 hφ; ⟨lt_of_lt_of_le a hL1, lt_of_lt_of_le b hL2⟩,
    hH.inj, fun _ _ _ => trivial, fun i1 i2 a1' a2' hφ hg1' hg2' => ?_⟩, hL1, hL2⟩
  · intro id hid
    obtain ⟨hφ, _, hG⟩ := hH.init_fixed id hid
    refine ⟨hφ, fun _ => trivial, ?_⟩
    have hLt1 := lt_of_lt_of_le hid hH.n0_le_opt
    have hg1 : hOpt.get? id = some hOpt.allocs[id.id] := List.getElem?_eq_getElem hLt1
    have hg2 : hOrig.get? id = some hOpt.allocs[id.id] := hG.symm.trans hg1
    obtain ⟨a1', hg1', hd1, he1, hs1, hal1, _⟩ := hGetPres hPostOpt id _ hg1
    obtain ⟨a2', hg2', hd2, he2, hs2, hal2, _⟩ := hGetPres hPostOrig id _ hg2
    rw [hg1', hg2', Option.some.injEq]
    obtain ⟨_, hCellEq⟩ := hCellPair hφ hg1 hg2 hg1' hg2'
    rcases a1' with ⟨d1, e1, s1, al1, c1⟩; rcases a2' with ⟨d2, e2, s2, al2, c2⟩
    dsimp only at hd1 he1 hs1 hal1 hd2 he2 hs2 hal2 hCellEq
    have hD : d1 = d2 := hd1.trans hd2.symm; have hE : e1 = e2 := he1.trans he2.symm
    have hS : s1 = s2 := hs1.trans hs2.symm; have hA : al1 = al2 := hal1.trans hal2.symm
    subst hD; subst hE; subst hS; subst hA
    congr 1; funext key
    cases hAl : al1 with
    | true => exact hCellEq hAl key
    | false =>
      have hNotIn1 : id ∉ outBufsMid.filterMap BufferVal.allocId? := fun hm => by
        rw [List.mem_filterMap] at hm; obtain ⟨ob, hob, hId⟩ := hm
        have hBk : ob.backing = .alloc id := by cases hb : ob.backing <;> simp [BufferVal.allocId?, BufBacking.allocId?, hb] at hId; subst hId; rfl
        have hLv := hOutLiveOpt ob hob id hBk; simp [Heap.isLive, hg1, ← hal1, hAl] at hLv
      have hNotIn2 : id ∉ outBufsOrig.filterMap BufferVal.allocId? := fun hm => by
        rw [List.mem_filterMap] at hm; obtain ⟨ob, hob, hId⟩ := hm
        have hBk : ob.backing = .alloc id := by cases hb : ob.backing <;> simp [BufferVal.allocId?, BufBacking.allocId?, hb] at hId; subst hId; rfl
        have hLv := hOutLiveOrig ob hob id hBk; simp [Heap.isLive, hg2, ← hal2, hAl] at hLv
      have hEq1 := hPostOpt.2.2 id _ hNotIn1 hg1; rw [hg1', Option.some.injEq] at hEq1
      have hEq2 := hPostOrig.2.2 id _ hNotIn2 hg2; rw [hg2', Option.some.injEq] at hEq2
      exact congrFun (congrArg Alloc.cells (hEq1.trans hEq2.symm)) key
  · obtain ⟨hLt1, hLt2⟩ := hH.dom_lt i1 i2 hφ
    have hg1 : hOpt.get? i1 = some hOpt.allocs[i1.id] := List.getElem?_eq_getElem hLt1
    have hg2 : hOrig.get? i2 = some hOrig.allocs[i2.id] := List.getElem?_eq_getElem hLt2
    obtain ⟨hC, hCells⟩ := hCellPair hφ hg1 hg2 hg1' hg2'
    exact ⟨hC, fun hAl key _ => hCells hAl key⟩

private theorem cb_slice_complete {n₀ : Nat} {φ : AllocId → Option AllocId}
    {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv}
    {opId : OpId} {cbV : RuntimeCallback} {inBufsOpt inBufsOrig outBufsMid outBufsOpt outBufsOrig : List BufferVal}
    {scalars : List Int} {hOpt hOrig hOrig' : Heap}
    (hRef : rtEnv.Refines opEnv spec)
    (hH : HeapRel n₀ φ (fun _ _ => True) hOpt hOrig)
    (hOpV : (rtEnvValid opEnv spec rtEnv).ops opId = some cbV)
    (hCbOrig : cbV inBufsOrig outBufsOrig scalars hOrig = .ok hOrig')
    (hInLen : inBufsOpt.length = inBufsOrig.length)
    (hInRel : ∀ (i : Nat) b1 b2, inBufsOpt[i]? = some b1 → inBufsOrig[i]? = some b2 → BufRel φ b1 b2)
    (hOutLen : outBufsMid.length = outBufsOrig.length)
    (hOutRel : ∀ (j : Nat) b1 b2, outBufsMid[j]? = some b1 → outBufsOrig[j]? = some b2 → BufRel φ b1 b2)
    (hSlice : outBufsOpt = outBufsMid ∨ ∃ mr, (∃ f ∈ spec.funcs, ∃ se attrs, f.kind = .call opId se attrs ∧ attrs.minRank = some mr) ∧ SliceRelList mr outBufsMid outBufsOpt) :
    ∃ hOpt', cbV inBufsOpt outBufsOpt scalars hOpt = .ok hOpt' ∧
      HeapRel n₀ φ (fun _ _ => True) hOpt' hOrig' ∧
      hOpt.allocs.length ≤ hOpt'.allocs.length ∧ hOrig.allocs.length ≤ hOrig'.allocs.length := by
  obtain ⟨cb, hOpRt, hCbOrigRt, f, hf, se, attrs, opSpec, hKind, hOpSpec, hValOrig, hDefOrig⟩ :=
    rtEnvValid_call_ok_spec hOpV hCbOrig
  have hCbVEq : cbV = fun inBs outBs sc h =>
      letI := Classical.propDecidable
      if ∃ f ∈ spec.funcs, ∃ se attrs opSpec,
          f.kind = .call opId se attrs ∧ opEnv.ops opId = some opSpec ∧
          ValidCallArgs f attrs inBs outBs h ∧
          (∀ (j : Nat) (ob : BufferVal), outBs[j]? = some ob → ob.isNull = false → ob.isEmpty = false →
            ∀ c : Coord, ob.ContainsCoord c → (opSpec sc (inBs.map (readMathBuf h)) j c).isSome)
      then cb inBs outBs sc h
      else .error (-999) := by
    simp only [rtEnvValid, hOpRt, Option.some.injEq] at hOpV; exact hOpV.symm
  obtain ⟨opSpec', cb', hOpSpec', hOpRt', hMatch, hTotal, _, _⟩ := hRef.ops_refine f hf opId se attrs hKind
  rw [hOpSpec, Option.some.injEq] at hOpSpec'; subst hOpSpec'
  rw [hOpRt, Option.some.injEq] at hOpRt'; subst hOpRt'
  have hInMathEq : inBufsOpt.map (readMathBuf hOpt) = inBufsOrig.map (readMathBuf hOrig) := by
    apply List.ext_getElem?; intro i; simp only [List.getElem?_map]
    by_cases hi : i < inBufsOpt.length
    · have hi' : i < inBufsOrig.length := hInLen ▸ hi
      rw [List.getElem?_eq_getElem hi, List.getElem?_eq_getElem hi']
      simp only [Option.map_some, Option.some.injEq]
      exact bufRel_readMathBuf hH (hInRel i _ _ (List.getElem?_eq_getElem hi) (List.getElem?_eq_getElem hi')) (fun _ _ _ _ _ _ => trivial)
    · rw [List.getElem?_eq_none (by omega), List.getElem?_eq_none (by omega)]; rfl
  have hLiveOfRel : ∀ (bs1 bs2 : List BufferVal), bs1.length = bs2.length →
      (∀ i b1 b2, bs1[i]? = some b1 → bs2[i]? = some b2 → BufRel φ b1 b2) →
      (∀ b ∈ bs2, ∀ id, b.backing = .alloc id → hOrig.isLive id = true) →
      ∀ b ∈ bs1, ∀ id, b.backing = .alloc id → hOpt.isLive id = true := fun bs1 bs2 hL hR hLv b hb id1 hBk1 => by
    obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hb; have hi' := hL ▸ hi
    have hBr := hR i _ _ (List.getElem?_eq_getElem hi) (List.getElem?_eq_getElem hi')
    have hB := hBr.2.2.2; cases hBk2 : bs2[i].backing <;> simp [hBk1, hBk2, BackingRel] at hB
    rename_i id2
    obtain ⟨hLt1, hLt2⟩ := hH.dom_lt id1 id2 hB
    have hG1 : hOpt.get? id1 = some hOpt.allocs[id1.id] := List.getElem?_eq_getElem hLt1
    have hG2 : hOrig.get? id2 = some hOrig.allocs[id2.id] := List.getElem?_eq_getElem hLt2
    have hLv2 := hLv _ (List.getElem_mem hi') id2 hBk2
    unfold Heap.isLive at hLv2 ⊢; simp [hG1, hG2, (hH.alloc_rel id1 id2 _ _ hB hG1 hG2).1.2.2.1] at hLv2 ⊢; exact hLv2
  have hValMid : ValidCallArgs f attrs inBufsOpt outBufsMid hOpt := by
    rcases hValOrig with ⟨hIL, hOL, hInL, hOutL, hNSA, hOutDisj, hInOut⟩
    refine ⟨hInLen.trans hIL, hOutLen.trans hOL, hLiveOfRel _ _ hInLen hInRel hInL, hLiveOfRel _ _ hOutLen hOutRel hOutL, ?_, ?_, ?_⟩
    · intro b hb; obtain ⟨j, hj, rfl⟩ := List.getElem_of_mem hb; have hj' := hOutLen ▸ hj
      simpa [NonSelfAliased, (hOutRel j _ _ (List.getElem?_eq_getElem hj) (List.getElem?_eq_getElem hj')).2.1] using hNSA _ (List.getElem_mem hj')
    · intro j1 j2 o1 o2 id1 hne hj1 hj2 hNe1 hNe2 hBk1 hBk2
      have hlt1 : j1 < outBufsOrig.length := hOutLen ▸ (List.getElem?_eq_some_iff.mp hj1).1
      have hlt2 : j2 < outBufsOrig.length := hOutLen ▸ (List.getElem?_eq_some_iff.mp hj2).1
      have hB1 := hOutRel j1 _ _ hj1 (List.getElem?_eq_getElem hlt1); have hB2 := hOutRel j2 _ _ hj2 (List.getElem?_eq_getElem hlt2)
      have hb1 := hB1.2.2.2; have hb2 := hB2.2.2.2
      cases h1 : outBufsOrig[j1].backing <;> simp [hBk1, h1, BackingRel] at hb1
      cases h2 : outBufsOrig[j2].backing <;> simp [hBk2, h2, BackingRel] at hb2
      cases Option.some.inj (hb1.symm.trans hb2)
      exact hOutDisj j1 j2 _ _ _ hne (List.getElem?_eq_getElem hlt1) (List.getElem?_eq_getElem hlt2)
        ((bufRel_isEmpty hB1).symm.trans hNe1) ((bufRel_isEmpty hB2).symm.trans hNe2) h1 h2
    · intro i j ib ob id1 hi hj hNeI hNeO hBkI hBkO
      have hlt1 : i < inBufsOrig.length := hInLen ▸ (List.getElem?_eq_some_iff.mp hi).1
      have hlt2 : j < outBufsOrig.length := hOutLen ▸ (List.getElem?_eq_some_iff.mp hj).1
      have hB1 := hInRel i _ _ hi (List.getElem?_eq_getElem hlt1); have hB2 := hOutRel j _ _ hj (List.getElem?_eq_getElem hlt2)
      have hb1 := hB1.2.2.2; have hb2 := hB2.2.2.2
      cases h1 : inBufsOrig[i].backing <;> simp [hBkI, h1, BackingRel] at hb1
      cases h2 : outBufsOrig[j].backing <;> simp [hBkO, h2, BackingRel] at hb2
      cases Option.some.inj (hb1.symm.trans hb2)
      exact hInOut i j _ _ _ (List.getElem?_eq_getElem hlt1) (List.getElem?_eq_getElem hlt2)
        ((bufRel_isEmpty hB1).symm.trans hNeI) ((bufRel_isEmpty hB2).symm.trans hNeO) h1 h2
  have hDefMid : ∀ (j : Nat) (ob : BufferVal), outBufsMid[j]? = some ob → ob.isNull = false → ob.isEmpty = false →
      ∀ c : Coord, ob.ContainsCoord c → (opSpec scalars (inBufsOpt.map (readMathBuf hOpt)) j c).isSome := fun j ob1 hj1 hNull1 hNe1 c hC1 => by
    rw [hInMathEq]; have hj' : j < outBufsOrig.length := hOutLen ▸ (List.getElem?_eq_some_iff.mp hj1).1
    have hB := hOutRel j _ _ hj1 (List.getElem?_eq_getElem hj')
    exact hDefOrig j _ (List.getElem?_eq_getElem hj') ((bufRel_isNull hB).symm.trans hNull1)
      ((bufRel_isEmpty hB).symm.trans hNe1) c ((bufRel_ContainsCoord_iff hB c).mp hC1)
  have hPostOrig := hMatch inBufsOrig outBufsOrig scalars hOrig hOrig' hCbOrigRt
  rcases hSlice with rfl | ⟨mr, ⟨f2, hf2, se2, attrs2, hKind2, hMr2⟩, hSl⟩
  · obtain ⟨hOpt', hCbOpt⟩ := hTotal inBufsOpt outBufsOpt scalars hOpt hValMid hDefMid
    obtain ⟨hH', hL1, hL2⟩ := heapRel_of_callbackPost_full hH hInMathEq hOutLen hOutRel
      hValMid.2.2.2.1 hValOrig.2.2.2.1 (hMatch _ _ _ _ _ hCbOpt) hPostOrig
    have hCbVOpt : cbV inBufsOpt outBufsOpt scalars hOpt = .ok hOpt' := by
      rw [hCbVEq]; let := Classical.propDecidable
      have hCond : ∃ f' ∈ spec.funcs, ∃ se' attrs' opSpec',
          f'.kind = .call opId se' attrs' ∧ opEnv.ops opId = some opSpec' ∧
          ValidCallArgs f' attrs' inBufsOpt outBufsOpt hOpt ∧
          (∀ (j : Nat) (ob : BufferVal), outBufsOpt[j]? = some ob → ob.isNull = false → ob.isEmpty = false →
            ∀ c : Coord, ob.ContainsCoord c → (opSpec' scalars (inBufsOpt.map (readMathBuf hOpt)) j c).isSome) :=
        ⟨f, hf, se, attrs, opSpec, hKind, hOpSpec, hValMid, hDefMid⟩
      simp only [hCond, ↓reduceIte]; exact hCbOpt
    exact ⟨hOpt', hCbVOpt, hH', hL1, hL2⟩
  · obtain ⟨opSpec2, _, hOpSpec2, _, _, _, _, hShift2⟩ := hRef.ops_refine f2 hf2 opId se2 attrs2 hKind2
    rw [hOpSpec, Option.some.injEq] at hOpSpec2; subst hOpSpec2
    have hShift := hShift2 mr hMr2
    have hValOpt := validCallArgs_of_sliceRelList hSl hValMid
    have hDefOpt := opSpec_def_of_sliceRelList hShift hSl hDefMid
    obtain ⟨hOpt', hCbOpt⟩ := hTotal inBufsOpt outBufsOpt scalars hOpt hValOpt hDefOpt
    have hPostMid := (callbackPost_of_sliceRelList hShift hSl).mp (hMatch _ _ _ _ _ hCbOpt)
    obtain ⟨hH', hL1, hL2⟩ := heapRel_of_callbackPost_full hH hInMathEq hOutLen hOutRel
      hValMid.2.2.2.1 hValOrig.2.2.2.1 hPostMid hPostOrig
    have hCbVOpt : cbV inBufsOpt outBufsOpt scalars hOpt = .ok hOpt' := by
      rw [hCbVEq]; let := Classical.propDecidable
      have hCond : ∃ f' ∈ spec.funcs, ∃ se' attrs' opSpec',
          f'.kind = .call opId se' attrs' ∧ opEnv.ops opId = some opSpec' ∧
          ValidCallArgs f' attrs' inBufsOpt outBufsOpt hOpt ∧
          (∀ (j : Nat) (ob : BufferVal), outBufsOpt[j]? = some ob → ob.isNull = false → ob.isEmpty = false →
            ∀ c : Coord, ob.ContainsCoord c → (opSpec' scalars (inBufsOpt.map (readMathBuf hOpt)) j c).isSome) :=
        ⟨f, hf, se, attrs, opSpec, hKind, hOpSpec, hValOpt, hDefOpt⟩
      simp only [hCond, ↓reduceIte]; exact hCbOpt
    exact ⟨hOpt', hCbVOpt, hH', hL1, hL2⟩

private theorem evalStmt_wrapFlatSlices {rtEnv : RuntimeOpEnv} {mr : Nat}
    {opId : OpId} {inSyms outSyms : List Var} {sc : List Expr} {attrs : CallAttrs}
    {origEnv : Env} {st : RuntimeState} {scalars : List Int} {inBufs outMid : List BufferVal}
    {cb : RuntimeCallback}
    (hIn : lookupBuffers origEnv inSyms = .ok inBufs)
    (hSc : evalIntExprList rtEnv.exprFns (fun _ => true) origEnv st sc = .ok (scalars, st))
    (hOp : rtEnv.ops opId = some cb)
    (hOutOrig : lookupBuffers origEnv outSyms = .ok outMid) :
    ∀ (flat : List (Var × Nat)) (curEnv : Env),
      FlatSliceInv mr inSyms outSyms sc origEnv curEnv flat →
      (∀ outOpt, SliceRelList mr outMid outOpt → ∃ h', cb inBufs outOpt scalars st.heap = .ok h') →
      ∃ h' outOpt, SliceRelList mr outMid outOpt ∧ cb inBufs outOpt scalars st.heap = .ok h' ∧
        EvalStmt rtEnv curEnv st (wrapFlatSlices flat (.callStmt opId inSyms outSyms sc attrs)) (.ok { st with heap := h' })
  | [], curEnv, hInv, hCbAll => by
    obtain ⟨outOpt, hOutOpt, hSl⟩ := lookupBuffers_sliceRelList_to_opt hInv.out_rel hOutOrig
    obtain ⟨h', hCb⟩ := hCbAll outOpt hSl
    have hIn' : lookupBuffers curEnv inSyms = .ok inBufs := by rw [lookupBuffers_agree hInv.in_agree]; exact hIn
    have hSc' : evalIntExprList rtEnv.exprFns (fun _ => true) curEnv st sc = .ok (scalars, st) := by
      rw [evalIntExprList_agreeOn_freeVars hInv.sc_agree]; exact hSc
    exact ⟨h', outOpt, hSl, hCb, .call_ok hIn' hOutOpt hSc' hOp hCb⟩
  | (o, d) :: rest, curEnv, hInv, hCbAll => by
    obtain ⟨_, _, _, _, bC, hLk, _⟩ := hInv.flat_ok (o, d) List.mem_cons_self
    have hEvAt : evalIntExpr rtEnv.exprFns (fun _ => true) curEnv st (.bufField o (.min d)) = .ok ((bC.dim d).min, st) := by
      simp [evalIntExpr, evalExpr, evalBufField, bind, Except.bind, hLk]
    have hInv' := flatSliceInv_step hInv hLk
    obtain ⟨h', outOpt, hSl, hCb, hEvalRest⟩ :=
      evalStmt_wrapFlatSlices hIn hSc hOp hOutOrig rest _ hInv' hCbAll
    exact ⟨h', outOpt, hSl, hCb, .sliceDim hLk hEvAt hEvalRest⟩

/-! ### Section 3: `EnvAllocLt` View Helpers & Main Completeness Induction -/

private theorem envAllocLt_set_val {n : Nat} {env : Env} {v : Var} {rv : RuntimeVal}
    (hE : EnvAllocLt n env) (hV : ValAllocLt n rv) : EnvAllocLt n (env.set v rv) := by
  intro w r hw; simp only [Env.set] at hw; by_cases hEq : w = v
  · subst hEq; simp only [beq_self_eq_true, ↓reduceIte, Option.some.injEq] at hw; subst hw; exact hV
  · simp only [beq_false_of_ne hEq, Bool.false_eq_true, ↓reduceIte] at hw; exact hE w r hw

private theorem envAllocLt_lookupBuf {n : Nat} {env : Env} {src : Var} {b : BufferVal}
    (hE : EnvAllocLt n env) (hLk : env.lookupBuf src = some b) :
    ∀ id, b.backing = .alloc id → id.id < n := by
  unfold Env.lookupBuf at hLk; cases hv : env src with
  | none => simp [hv] at hLk
  | some r => rw [hv] at hLk; cases r <;> simp [RuntimeVal.asBuf?] at hLk; subst hLk; exact hE src _ hv

private theorem cropDim_backing_alloc {b : BufferVal} {d : Nat} {lo hi : Int} {id : AllocId}
    (h : (b.cropDim d lo hi).backing = .alloc id) : b.backing = .alloc id := by
  unfold BufferVal.cropDim at h
  split at h
  · dsimp only at h; split at h
    · cases h
    · exact h
  · exact h

private theorem cropBuffer_backing_alloc {b : BufferVal} {bs : List (Option Int × Option Int)} {id : AllocId}
    (h : (b.cropBuffer bs).backing = .alloc id) : b.backing = .alloc id := by
  unfold BufferVal.cropBuffer at h
  suffices ∀ (xs : List ((Option Int × Option Int) × Nat)) (cur : BufferVal),
      (xs.foldl (fun c ((lo?, hi?), i) =>
        if lo?.isSome || hi?.isSome then c.cropDim i (lo?.getD (c.dim i).min) (hi?.getD (c.dim i).max) else c) cur).backing = .alloc id →
      cur.backing = .alloc id from this bs.zipIdx b h
  intro xs; induction xs with
  | nil => exact fun _ hc => hc
  | cons p rs ih =>
    intro cur hc; rcases p with ⟨⟨lo?, hi?⟩, i⟩; simp only [List.foldl_cons] at hc
    have h1 := ih _ hc; split at h1
    · exact cropDim_backing_alloc h1
    · exact h1

private theorem sliceDim_backing_alloc {b : BufferVal} {d : Nat} {atV : Int} {id : AllocId}
    (h : (b.sliceDim d atV).backing = .alloc id) : b.backing = .alloc id := by
  unfold BufferVal.sliceDim at h
  split at h
  · dsimp only at h; split at h
    · exact h
    · cases h
  · exact h

private theorem sliceBuffer_backing_alloc {b : BufferVal} {vs : List (Option Int)} {id : AllocId}
    (h : (b.sliceBuffer vs).backing = .alloc id) : b.backing = .alloc id := by
  unfold BufferVal.sliceBuffer at h
  suffices ∀ (xs : List (Option Int × Nat)) (cur : BufferVal),
      (xs.foldl (fun c (a?, d) => match a? with | some v => c.sliceDim d v | none => c) cur).backing = .alloc id →
      cur.backing = .alloc id from this vs.zipIdx.reverse b h
  intro xs; induction xs with
  | nil => exact fun _ hc => hc
  | cons p rs ih =>
    intro cur hc; rcases p with ⟨a?, d⟩; simp only [List.foldl_cons] at hc
    have h1 := ih _ hc; cases a? with
    | none => exact h1
    | some v => exact sliceDim_backing_alloc h1

private theorem envAllocLt_evalLets {fnEnv : PureExprEnv} {n : Nat} {st : RuntimeState} :
    ∀ (ls : List (Var × Expr)) {e e' : Env},
      isPureExprLets ls = true → EnvAllocLt n e →
      evalLetExprBindings fnEnv (fun _ => true) e st ls = .ok (e', st) →
      EnvAllocLt n e'
  | [], e, e', _, hE, h => by
    simp only [evalLetExprBindings, Except.ok.injEq, Prod.mk.injEq] at h; rcases h with ⟨rfl, _⟩; exact hE
  | (v, ex) :: rest, e, e', hP, hE, h => by
    simp only [isPureExprLets, Bool.and_eq_true] at hP
    simp only [evalLetExprBindings, bind, Except.bind] at h
    cases h1 : evalExpr fnEnv (fun _ => true) e st ex with
    | error _ => rw [h1] at h; cases h
    | ok q =>
      rcases q with ⟨rv, s1⟩; rw [h1] at h; dsimp only at h
      obtain ⟨rfl, _⟩ := pure_eval_eq_st (fun a b => evalExpr_of_isPure _ _ _ e a b ex hP.1) h1
      exact envAllocLt_evalLets rest hP.2 (envAllocLt_set_val hE (evalExpr_allocLt ex hP.1 hE h1)) h

private theorem alloc_extend_semsRelInit {φ : AllocId → Option AllocId} {I : BufPtr → Prop}
    {hOpt hOrig : Heap} {sOpt sOrig : Semaphores}
    (hS : SemsRelInit φ I sOpt sOrig) (hLt : InitSemsLt hOrig.allocs.length I) :
    let id1 : AllocId := ⟨hOpt.allocs.length⟩
    let id2 : AllocId := ⟨hOrig.allocs.length⟩
    let φ' : AllocId → Option AllocId := fun id => if id == id1 then some id2 else φ id
    SemsRelInit φ' I sOpt sOrig := by
  intro id1 id2 φ' p1 p2 hp hI
  refine hS p1 p2 ⟨hp.1, ?_⟩ hI
  have hB := hp.2
  cases hb1 : p1.backing <;> cases hb2 : p2.backing <;> simp [BackingRel, hb1, hb2] at hB ⊢
  · rename_i i1 i2; simp only [φ'] at hB
    by_cases hEq : i1 = id1
    · subst hEq; simp only [beq_self_eq_true, ↓reduceIte, Option.some.injEq] at hB
      have hFail := hLt p2 i2 hI hb2; rw [← hB] at hFail; exact absurd hFail (Nat.lt_irrefl _)
    · simpa [hEq] using hB
  · exact hB

private theorem envValRel_of_phiExt {φ φ' : AllocId → Option AllocId} {eOpt eOrig : Env}
    (hSub : ∀ i1 i2, φ i1 = some i2 → φ' i1 = some i2) (hV : EnvValRel φ eOpt eOrig) :
    EnvValRel φ' eOpt eOrig := by
  intro v; have hv := hV v
  cases h1 : eOpt v with
  | none => cases h2 : eOrig v with | none => trivial | some _ => rw [h1, h2] at hv; exact hv
  | some r1 =>
    cases h2 : eOrig v with
    | none => rw [h1, h2] at hv; exact hv
    | some r2 =>
      rw [h1, h2] at hv
      cases r1 <;> cases r2 <;> simp [ValRel] at hv ⊢
      · exact hv
      · rename_i b1 b2; refine ⟨hv.1, hv.2.1, hv.2.2.1, ?_⟩
        have hbk := hv.2.2.2
        cases hb1 : b1.backing <;> cases hb2 : b2.backing <;> rw [hb1, hb2] at hbk <;> simp only [BackingRel] at hbk ⊢
        · exact hSub _ _ hbk
        · exact hbk
      · rename_i op1 op2
        cases op1 with
        | none => cases op2 with | none => trivial | some _ => cases hv
        | some p1 =>
          cases op2 with
          | none => cases hv
          | some p2 =>
            refine ⟨hv.1, ?_⟩
            have hbk := hv.2
            cases hb1 : p1.backing <;> cases hb2 : p2.backing <;> rw [hb1, hb2] at hbk <;> simp only [BackingRel] at hbk ⊢
            · exact hSub _ _ hbk
            · exact hbk
      · exact hv

private theorem heapAlloc_dims {h : Heap} {ds : List DimVal} {es : Int} {st : MemoryType}
    {id : AllocId} {buf : BufferVal} {h' : Heap} (hA : h.alloc ds es st = (id, buf, h')) :
    buf.dims = ds := by
  unfold Heap.alloc at hA; simp only [Prod.mk.injEq] at hA; rw [← hA.2.1]

private theorem buildMakeBufferVal_dims_c {baseVal? : Option RuntimeVal} {es : Int}
    {rawDims : List DimVal} {buf : BufferVal} (h : buildMakeBufferVal baseVal? es rawDims = .ok buf) :
    buf.dims = dropTrailingBroadcasts rawDims := by
  unfold buildMakeBufferVal at h
  cases baseVal? with
  | none => injection h with h; subst h; rfl
  | some v =>
    cases v with
    | int n => cases n with | ofNat k => (cases k with | zero => injection h with h; subst h; rfl | succ _ => cases h) | negSucc _ => cases h
    | ptr p? => cases p? with | none => injection h with h; subst h; rfl | some _ => injection h with h; subst h; rfl
    | buf _ | task _ => cases h

private theorem buildMakeBufferVal_allocLt {n : Nat} {baseVal? : Option RuntimeVal} {es : Int}
    {rawDims : List DimVal} {buf : BufferVal}
    (hBase : match baseVal? with | none => True | some rv => ValAllocLt n rv)
    (hMk : buildMakeBufferVal baseVal? es rawDims = .ok buf) : ValAllocLt n (.buf buf) := by
  intro id hbk; unfold buildMakeBufferVal at hMk
  cases baseVal? with
  | none => injection hMk with hM; rw [← hM] at hbk; cases hbk
  | some bv =>
    cases bv with
    | int k => cases k with | ofNat m => (cases m with | zero => injection hMk with hM; rw [← hM] at hbk; cases hbk | succ _ => cases hMk) | negSucc _ => cases hMk
    | ptr p? => cases p? with | none => injection hMk with hM; rw [← hM] at hbk; cases hbk | some p => injection hMk with hM; rw [← hM] at hbk; exact hBase id hbk
    | buf _ | task _ => cases hMk

section RpdComplete
variable {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv} {n₀ : Nat}

private abbrev RpdRes (E : RuntimeState → Prop) (n₀ : Nat) (φ : AllocId → Option AllocId)
    (I' : BufPtr → Prop) (stOrig stOrig' : RuntimeState) : Prop :=
  ∃ stOpt' φ', E stOpt' ∧ RpdCompState n₀ φ' I' stOpt' stOrig' ∧
    (∀ i1 i2, φ i1 = some i2 → φ' i1 = some i2) ∧
    stOrig.heap.allocs.length ≤ stOrig'.heap.allocs.length

private abbrev RpdStmtIH (opEnv : OpEnv) (spec : PipelineSpec) (rtEnv : RuntimeOpEnv)
    (n₀ : Nat) (body : Stmt) : Prop :=
  ∀ {eOrig stOrig I stOrig' I'},
    EvalStmtSemInit (rtEnvValid opEnv spec rtEnv) eOrig stOrig I body stOrig' I' →
    EnvAllocLt stOrig.heap.allocs.length eOrig →
    ∀ {φ eOpt stOpt uenv nb},
      RpdCompState n₀ φ I stOpt stOrig → EnvValRel φ eOpt eOrig →
      UnitDimsEnvOk eOpt uenv → NonBroadcastEnvOk eOpt nb →
      RpdRes (fun stOpt' => EvalStmt (rtEnvValid opEnv spec rtEnv) eOpt stOpt (removePureDimsAux uenv nb body) (.ok stOpt'))
        n₀ φ I' stOrig stOrig'

private theorem nonBroadcastEnvOk_set_of_lookup {eOpt : Env} {nb : NonBroadcastEnv}
    {sym src : Var} {srcOpt bNew : BufferVal}
    (hNb : NonBroadcastEnvOk eOpt nb) (hLk : eOpt.lookupBuf src = some srcOpt)
    (hPres : NonBroadcastProp srcOpt → NonBroadcastProp bNew) :
    NonBroadcastEnvOk (eOpt.set sym (.buf bNew)) (nb.set sym (nb src)) :=
  nonBroadcastEnvOk_set hNb sym bNew (nb src) fun hf => by
    obtain ⟨b', hb', hnb⟩ := hNb src hf; rw [hLk, Option.some.injEq] at hb'; subst hb'; exact hPres hnb

section RpdStmtStep
variable {φ : AllocId → Option AllocId} {I I' : BufPtr → Prop}
variable {eOpt eOrig : Env} {stOpt stOrig : RuntimeState} {uenv : UnitDimsEnv} {nb : NonBroadcastEnv}

private theorem removePureDims_call_complete (hRef : rtEnv.Refines opEnv spec)
    {opId : OpId} {ins outs : List Var} {sc : List Expr} {attrs : CallAttrs}
    {inBufsOrig outBufsOrig : List BufferVal} {scalars : List Int} {cbV : RuntimeCallback} {hOrig' : Heap}
    (hIn : lookupBuffers eOrig ins = .ok inBufsOrig) (hOut : lookupBuffers eOrig outs = .ok outBufsOrig)
    (hSc : evalIntExprList (rtEnvValid opEnv spec rtEnv).exprFns (fun _ => true) eOrig stOrig sc = .ok (scalars, stOrig))
    (hOp : (rtEnvValid opEnv spec rtEnv).ops opId = some cbV)
    (hCb : cbV inBufsOrig outBufsOrig scalars stOrig.heap = .ok hOrig')
    (hWf : isPureExprList sc = true) (hCalls : AllCallsInSpec spec (.callStmt opId ins outs sc attrs))
    (hSt : RpdCompState n₀ φ I stOpt stOrig) (hV : EnvValRel φ eOpt eOrig) (hU : UnitDimsEnvOk eOpt uenv) :
    RpdRes (fun stOpt' => EvalStmt (rtEnvValid opEnv spec rtEnv) eOpt stOpt
      (removePureDimsAux uenv nb (.callStmt opId ins outs sc attrs)) (.ok stOpt'))
      n₀ φ I stOrig { stOrig with heap := hOrig' } := by
  obtain ⟨inBufsOpt, hInOpt, hInLen, hInRel⟩ := lookupBuffers_rel_rev hV hIn
  obtain ⟨outBufsMid, hOutMid, hOutLen, hOutRel⟩ := lookupBuffers_rel_rev hV hOut
  have hScOpt := evalIntExprList_rel_rev (stOpt := stOpt) hWf hV hSc
  simp only [removePureDimsAux, wrapCallSlices_eq_wrapFlatSlices]
  cases hMr : attrs.minRank with
  | none =>
    simp only [callPureSlices, hMr, flattenSlices, wrapFlatSlices]
    obtain ⟨hOpt', hCbOpt, hH', _, hL2⟩ :=
      cb_slice_complete hRef hSt.heap_rel hOp hCb hInLen hInRel hOutLen hOutRel (Or.inl rfl)
    exact ⟨{ stOpt with heap := hOpt' }, φ, .call_ok hInOpt hOutMid hScOpt hOp hCbOpt,
      ⟨hH', hSt.sems_rel, initSemsLt_mono hL2 hSt.init_lt, hSt.trace_eq, hSt.token_eq⟩, fun _ _ h => h, hL2⟩
  | some mr =>
    obtain ⟨f2, hf2, se2, hKind2⟩ := hCalls
    have hCbAll : ∀ outOpt, SliceRelList mr outBufsMid outOpt →
        ∃ hOpt', cbV inBufsOpt outOpt scalars stOpt.heap = .ok hOpt' ∧
          HeapRel n₀ φ (fun _ _ => True) hOpt' hOrig' ∧
          stOpt.heap.allocs.length ≤ hOpt'.allocs.length ∧ stOrig.heap.allocs.length ≤ hOrig'.allocs.length :=
      fun outOpt hSl => cb_slice_complete hRef hSt.heap_rel hOp hCb hInLen hInRel hOutLen hOutRel
        (Or.inr ⟨mr, ⟨f2, hf2, se2, attrs, hKind2, hMr⟩, hSl⟩)
    have hCbWrap : ∀ outOpt, SliceRelList mr outBufsMid outOpt → ∃ h', cbV inBufsOpt outOpt scalars stOpt.heap = .ok h' :=
      fun outOpt hSl => by obtain ⟨h', hCb', _⟩ := hCbAll outOpt hSl; exact ⟨h', hCb'⟩
    obtain ⟨hOpt', outOpt, hSl, hCbOpt, hEvalOpt⟩ :=
      evalStmt_wrapFlatSlices (rtEnv := rtEnvValid opEnv spec rtEnv) hInOpt hScOpt hOp hOutMid _ eOpt (flatSliceInv_init hU hMr) hCbWrap
    obtain ⟨hOpt'', hCb'', hH', _, hL2'⟩ := hCbAll outOpt hSl
    rw [hCbOpt, Except.ok.injEq] at hCb''; subst hCb''
    exact ⟨{ stOpt with heap := hOpt' }, φ, hEvalOpt,
      ⟨hH', hSt.sems_rel, initSemsLt_mono hL2' hSt.init_lt, hSt.trace_eq, hSt.token_eq⟩, fun _ _ h => h, hL2'⟩

private theorem removePureDims_copy_complete {cid : Option CopyOpId} {src dst : Var} {srcX : List Expr} {dstX : List Var}
    {pad? : Option Var} {srcBuf dstBuf : BufferVal} {padBuf? : Option BufferVal} {stOrig' : RuntimeState}
    (hS : eOrig.lookupBuf src = some srcBuf) (hD : eOrig.lookupBuf dst = some dstBuf)
    (hP : match (generalizing := false) pad? with | none => padBuf? = none | some pv => ∃ pb, eOrig.lookupBuf pv = some pb ∧ padBuf? = some pb)
    (hEx : execCopyStmt (rtEnvValid opEnv spec rtEnv).exprFns (fun _ => true) eOrig stOrig srcBuf srcX dstBuf dstX padBuf? = .ok stOrig')
    (hWf : isPureExprList srcX = true) (hSt : RpdCompState n₀ φ I stOpt stOrig) (hV : EnvValRel φ eOpt eOrig) :
    RpdRes (fun stOpt' => EvalStmt (rtEnvValid opEnv spec rtEnv) eOpt stOpt
      (removePureDimsAux uenv nb (.copyStmt cid src srcX dst dstX pad?)) (.ok stOpt'))
      n₀ φ I stOrig stOrig' := by
  obtain ⟨srcOpt, hSOpt, hSrcR⟩ := envValRel_lookupBuf hV hS
  obtain ⟨dstOpt, hDOpt, hDstR⟩ := envValRel_lookupBuf hV hD
  obtain ⟨padOpt?, hPOpt, hPadR⟩ : ∃ padOpt?,
      (match (generalizing := false) pad? with | none => padOpt? = none | some pv => ∃ pb, eOpt.lookupBuf pv = some pb ∧ padOpt? = some pb) ∧
      OptBufRel φ padOpt? padBuf? := by
    cases pad? with
    | none => subst hP; exact ⟨none, rfl, trivial⟩
    | some pv =>
      obtain ⟨pb2, hLk2, rfl⟩ := hP; obtain ⟨pb1, hLk1, hBr⟩ := envValRel_lookupBuf hV hLk2
      exact ⟨some pb1, ⟨pb1, hLk1, rfl⟩, hBr⟩
  obtain ⟨stOpt', hExOpt, hSt', hLen⟩ := execCopyStmt_rel_rpd hWf hSt hV hSrcR hDstR hPadR hEx
  exact ⟨stOpt', φ, .copy_ok hSOpt hDOpt hPOpt hExOpt, hSt', fun _ _ h => h, hLen⟩

private theorem removePureDims_allocate_complete {stB : RuntimeState}
    {sym : Var} {storage : MemoryType} {es : Expr} {dims : List DimExpr} {body : Stmt}
    {elemSize : Int} {rawDims : List DimVal} {idOrig : AllocId} {bufOrig : BufferVal} {hAllocOrig : Heap}
    (hEs : evalIntExpr (rtEnvValid opEnv spec rtEnv).exprFns (fun _ => true) eOrig stOrig es = .ok (elemSize, stOrig))
    (hDs : evalDimExprs (rtEnvValid opEnv spec rtEnv).exprFns (fun _ => true) eOrig stOrig dims 1 DimVal.unfolded = .ok (rawDims, stOrig))
    (hGe : elemSize ≥ 0) (hAl : (dropTrailingBroadcasts rawDims).all (fun d => d.allocExtent ≥ 0) = true)
    (hAlc : stOrig.heap.alloc (dropTrailingBroadcasts rawDims) elemSize storage = (idOrig, bufOrig, hAllocOrig))
    (hBody : EvalStmtSemInit (rtEnvValid opEnv spec rtEnv) (eOrig.set sym (.buf bufOrig)) { stOrig with heap := hAllocOrig } I body stB I')
    (hWf : isPureExpr es = true ∧ dims.all isPureDimExpr = true) (hELt : EnvAllocLt stOrig.heap.allocs.length eOrig)
    (hSt : RpdCompState n₀ φ I stOpt stOrig) (hV : EnvValRel φ eOpt eOrig)
    (hU : UnitDimsEnvOk eOpt uenv) (hNb : NonBroadcastEnvOk eOpt nb)
    (ihB : RpdStmtIH opEnv spec rtEnv n₀ body) :
    RpdRes (fun stOpt' => EvalStmt (rtEnvValid opEnv spec rtEnv) eOpt stOpt
      (removePureDimsAux uenv nb (.allocate sym storage es dims body)) (.ok stOpt'))
      n₀ φ I' stOrig { stB with heap := stB.heap.freeIfAlive idOrig } := by
  have hEsOpt := evalIntExpr_rel_rev (stOpt := stOpt) hWf.1 hV hEs
  have hDsOpt := evalDimExprs_rel_rev (stOpt := stOpt) hWf.2 hV hDs
  obtain ⟨hH1, hExt, _, hMetaOrig, hBufR, _⟩ := heapRel_alloc_sync hSt.heap_rel (dropTrailingBroadcasts rawDims) elemSize storage
  let rOpt := stOpt.heap.alloc (dropTrailingBroadcasts rawDims) elemSize storage
  have hOptAlc : stOpt.heap.alloc (dropTrailingBroadcasts rawDims) elemSize storage = (rOpt.1, rOpt.2.1, rOpt.2.2) := rfl
  rw [hAlc] at hH1 hExt hMetaOrig hBufR
  have hId2 : idOrig = ⟨stOrig.heap.allocs.length⟩ := by unfold Heap.alloc at hAlc; simp only [Prod.mk.injEq] at hAlc; exact hAlc.1.symm
  have hLenOrig := heapMetaPreserved_len_le hMetaOrig
  have hSt1 : RpdCompState n₀ (fun id => if id == rOpt.1 then some idOrig else φ id) I
      { stOpt with heap := rOpt.2.2 } { stOrig with heap := hAllocOrig } :=
    ⟨hH1, hId2 ▸ alloc_extend_semsRelInit hSt.sems_rel hSt.init_lt, initSemsLt_mono hLenOrig hSt.init_lt, hSt.trace_eq, hSt.token_eq⟩
  have hBufOrigLt : ValAllocLt hAllocOrig.allocs.length (.buf bufOrig) := fun id hbk => by
    unfold Heap.alloc at hAlc; simp only [Prod.mk.injEq] at hAlc
    rw [← hAlc.2.1] at hbk; simp only [BufBacking.alloc.injEq] at hbk; subst hbk; rw [← hAlc.2.2]; simp
  have hBufDims := heapAlloc_dims hOptAlc
  obtain ⟨stOptB, φ', hEvalB, hStB, hSub1, hLenB⟩ :=
    ihB hBody (envAllocLt_set_val (envAllocLt_mono hLenOrig hELt) hBufOrigLt)
      hSt1 (envValRel_set_buf (envValRel_of_phiExt hExt.1 hV) hBufR)
      (unitDimsEnvOk_set hU sym rOpt.2.1 _ (unitDimProp_of_pointDimIndices hDsOpt hBufDims))
      (nonBroadcastEnvOk_set hNb sym rOpt.2.1 _ (nonBroadcastProp_of_evalDimExprs hDsOpt hBufDims))
  have hHFree := heapRel_freeIfAlive_sync hStB.heap_rel (hSub1 rOpt.1 idOrig (by simp)) hSt.heap_rel.n0_le_opt
  have hFreeLen : ∀ (h : Heap) (id : AllocId), (h.freeIfAlive id).allocs.length = h.allocs.length := fun h id => by
    unfold Heap.freeIfAlive; cases h.allocs[id.id]? with | none => rfl | some a => dsimp only; split <;> simp
  refine ⟨{ stOptB with heap := stOptB.heap.freeIfAlive rOpt.1 }, φ',
    EvalStmt.allocate_ok (rtEnv := rtEnvValid opEnv spec rtEnv) hEsOpt hDsOpt hGe hAl hOptAlc hEvalB,
    ⟨hHFree, hStB.sems_rel, by rw [hFreeLen]; exact hStB.init_lt, hStB.trace_eq, hStB.token_eq⟩,
    fun i1 i2 hi => hSub1 i1 i2 (hExt.1 i1 i2 hi), by dsimp only; rw [hFreeLen]; exact le_trans hLenOrig hLenB⟩

private theorem removePureDims_makeBuffer_complete {stOrig' : RuntimeState}
    {sym : Var} {base? es? : Option Expr} {dims : List DimExpr} {body : Stmt}
    {elemSize : Int} {baseValOrig? : Option RuntimeVal} {rawDims : List DimVal} {bufOrig : BufferVal}
    (hEs : evalOptIntExpr (rtEnvValid opEnv spec rtEnv).exprFns (fun _ => true) eOrig stOrig es? 0 = .ok (elemSize, stOrig))
    (hBase : match (generalizing := false) base? with | none => baseValOrig? = none | some be => ∃ bv, evalExpr (rtEnvValid opEnv spec rtEnv).exprFns (fun _ => true) eOrig stOrig be = .ok (bv, stOrig) ∧ baseValOrig? = some bv)
    (hDs : evalDimExprs (rtEnvValid opEnv spec rtEnv).exprFns (fun _ => true) eOrig stOrig dims 1 DimVal.unfolded = .ok (rawDims, stOrig))
    (hMk : buildMakeBufferVal baseValOrig? elemSize rawDims = .ok bufOrig) (hVal : bufOrig.validate = true)
    (hBody : EvalStmtSemInit (rtEnvValid opEnv spec rtEnv) (eOrig.set sym (.buf bufOrig)) stOrig I body stOrig' I')
    (hWf : (isPureOptExpr base? = true ∧ isPureOptExpr es? = true) ∧ dims.all isPureDimExpr = true)
    (hELt : EnvAllocLt stOrig.heap.allocs.length eOrig)
    (hSt : RpdCompState n₀ φ I stOpt stOrig) (hV : EnvValRel φ eOpt eOrig)
    (hU : UnitDimsEnvOk eOpt uenv) (hNb : NonBroadcastEnvOk eOpt nb)
    (ihB : RpdStmtIH opEnv spec rtEnv n₀ body) :
    RpdRes (fun stOpt' => EvalStmt (rtEnvValid opEnv spec rtEnv) eOpt stOpt
      (removePureDimsAux uenv nb (.makeBuffer sym base? es? dims body)) (.ok stOpt'))
      n₀ φ I' stOrig stOrig' := by
  have hEsOpt := evalOptIntExpr_rel_rev (stOpt := stOpt) hWf.1.2 hV hEs
  have hDsOpt := evalDimExprs_rel_rev (stOpt := stOpt) hWf.2 hV hDs
  obtain ⟨baseValOpt?, bufOpt, hBaseOpt, hMkOpt, hValOpt, hMkR, hOrigLt⟩ :
      ∃ baseValOpt? bufOpt,
        (match (generalizing := false) base? with | none => baseValOpt? = none ∧ stOpt = stOpt | some be => ∃ bv, evalExpr (rtEnvValid opEnv spec rtEnv).exprFns (fun _ => true) eOpt stOpt be = .ok (bv, stOpt) ∧ baseValOpt? = some bv) ∧
        buildMakeBufferVal baseValOpt? elemSize rawDims = .ok bufOpt ∧ bufOpt.validate = true ∧
        BufRel φ bufOpt bufOrig ∧ ValAllocLt stOrig.heap.allocs.length (.buf bufOrig) := by
    cases base? with
    | none =>
      subst hBase
      have hR := buildMakeBufferVal_rel (φ := φ) (baseOpt? := none) (baseOrig? := none) elemSize rawDims trivial; rw [hMk] at hR
      exact ⟨none, bufOrig, ⟨rfl, rfl⟩, hMk, hVal, hR, buildMakeBufferVal_allocLt trivial hMk⟩
    | some be =>
      obtain ⟨bv2, he2, rfl⟩ := hBase
      obtain ⟨bv1, hVR, he1⟩ := evalExpr_rel_rev (stOpt := stOpt) hWf.1.1 hV he2
      have hR := buildMakeBufferVal_rel (φ := φ) (baseOpt? := some bv1) (baseOrig? := some bv2) elemSize rawDims hVR; rw [hMk] at hR
      cases hMO : buildMakeBufferVal (some bv1) elemSize rawDims with
      | error _ => rw [hMO] at hR; cases hR
      | ok bufOpt =>
        rw [hMO] at hR
        exact ⟨some bv1, bufOpt, ⟨bv1, he1, rfl⟩, hMO, by unfold BufferVal.validate at hVal ⊢; rwa [hR.1, hR.2.1],
          hR, buildMakeBufferVal_allocLt (evalExpr_allocLt be hWf.1.1 hELt he2) hMk⟩
  have hBufDims := buildMakeBufferVal_dims_c hMkOpt
  obtain ⟨stOpt', φ', hEvalB, hSt', hSub, hLen⟩ :=
    ihB hBody (envAllocLt_set_val hELt hOrigLt) hSt (envValRel_set_buf hV hMkR)
      (unitDimsEnvOk_set hU sym bufOpt _ (unitDimProp_of_pointDimIndices hDsOpt hBufDims))
      (nonBroadcastEnvOk_set hNb sym bufOpt _ (nonBroadcastProp_of_evalDimExprs hDsOpt hBufDims))
  exact ⟨stOpt', φ', .makeBuffer_ok hEsOpt hBaseOpt hDsOpt hMkOpt hValOpt hEvalB, hSt', hSub, hLen⟩

end RpdStmtStep

private theorem removePureDims_loopIters_complete {sym : Var} {body : Stmt}
    {eOrig eOpt : Env} {uenv : UnitDimsEnv} {nb : NonBroadcastEnv}
    (hU : UnitDimsEnvOk eOpt uenv) (hNb : NonBroadcastEnvOk eOpt nb)
    (ihB : RpdStmtIH opEnv spec rtEnv n₀ body) :
    ∀ (its : List Int) {sO sO' : RuntimeState} {IA IA' : BufPtr → Prop},
      EvalLoopItersSemInit (rtEnvValid opEnv spec rtEnv) eOrig sO IA sym body its sO' IA' →
      EnvAllocLt sO.heap.allocs.length eOrig →
      ∀ {φA sOp}, RpdCompState n₀ φA IA sOp sO → EnvValRel φA eOpt eOrig →
        RpdRes (fun sOp' => EvalLoopIters (rtEnvValid opEnv spec rtEnv) eOpt sOp sym
          (removePureDimsAux (uenv.clear sym) (nb.clear sym) body) its (.ok sOp')) n₀ φA IA' sO sO'
  | [], _, _, _, _, hLI, _, _, _, hSA, _ => by
    cases hLI; exact ⟨_, _, .nil _ _ _ _, hSA, fun _ _ h => h, le_rfl⟩
  | i :: rest, _, _, _, _, hLI, hEL, _, _, hSA, hVA => by
    cases hLI with | cons h1 h2 =>
      obtain ⟨sOp1, φ1, hE1, hS1, hSub1, hLen1⟩ :=
        ihB h1 (envAllocLt_set_val hEL trivial) hSA (envValRel_set_int i hVA)
          (unitDimsEnvOk_clear hU sym (.int i)) (nonBroadcastEnvOk_clear hNb sym (.int i))
      obtain ⟨sOp2, φ2, hE2, hS2, hSub2, hLen2⟩ :=
        removePureDims_loopIters_complete hU hNb ihB rest h2 (envAllocLt_mono hLen1 hEL) hS1 (envValRel_of_phiExt hSub1 hVA)
      exact ⟨sOp2, φ2, .cons_ok hE1 hE2, hS2, fun i1 i2 hi => hSub2 i1 i2 (hSub1 i1 i2 hi), le_trans hLen1 hLen2⟩

private theorem removePureDimsAux_complete_all (hRef : rtEnv.Refines opEnv spec) :
    ∀ m : Nat,
      (∀ s : Stmt, sizeOf s ≤ m →
        stmtSyncWellFormed s = true → AllCallsInSpec spec s → RpdStmtIH opEnv spec rtEnv n₀ s) ∧
      (∀ ss : List Stmt, sizeOf ss ≤ m →
        ∀ {eOrig stOrig I stOrig' I'},
          EvalStmtsSemInit (rtEnvValid opEnv spec rtEnv) eOrig stOrig I ss stOrig' I' →
          stmtListSyncWellFormed ss = true → AllCallsInSpecList spec ss →
          EnvAllocLt stOrig.heap.allocs.length eOrig →
          ∀ {φ eOpt stOpt uenv nb},
            RpdCompState n₀ φ I stOpt stOrig → EnvValRel φ eOpt eOrig →
            UnitDimsEnvOk eOpt uenv → NonBroadcastEnvOk eOpt nb →
            RpdRes (fun stOpt' => EvalStmts (rtEnvValid opEnv spec rtEnv) eOpt stOpt (removePureDimsList uenv nb ss) (.ok stOpt'))
              n₀ φ I' stOrig stOrig') := by
  intro m; induction m using Nat.strong_induction_on with
  | ind m ih =>
    constructor
    · intro s hle hWf hCalls eOrig stOrig I stOrig' I' hEv hELt φ eOpt stOpt uenv nb hSt hV hU hNb
      cases s with
      | nop => cases hEv; exact ⟨stOpt, φ, .nop _ _, hSt, fun _ _ h => h, le_rfl⟩
      | callStmt opId ins outs sc attrs =>
        cases hEv with | call_ok hIn hOut hSc hOp hCb =>
          exact removePureDims_call_complete hRef hIn hOut hSc hOp hCb hWf hCalls hSt hV hU
      | copyStmt cid src srcX dst dstX pad? =>
        cases hEv with | copy_ok hS hD hP hEx =>
          exact removePureDims_copy_complete hS hD hP hEx hWf hSt hV
      | letStmt lets body isCl isC ms =>
        simp only [stmtSyncWellFormed, Bool.and_eq_true] at hWf
        cases hEv with | let_stmt hLets hBody =>
          obtain ⟨eOpt₁, hV₁, hLetsOpt⟩ := evalLetExprBindings_rel_rev (stOpt := stOpt) hWf.1 hV hLets
          obtain ⟨stOpt', φ', hEvalB, hSt', hSub, hLen⟩ :=
            (ih _ (by simp at hle; omega)).1 body le_rfl hWf.2 hCalls hBody (envAllocLt_evalLets _ hWf.1 hELt hLets)
              hSt hV₁ (unitDimsEnvOk_clearList_evalLets hU hLetsOpt) (nonBroadcastEnvOk_clearList_evalLets hNb hLetsOpt)
          exact ⟨stOpt', φ', .let_stmt hLetsOpt hEvalB, hSt', hSub, hLen⟩
      | block ss =>
        cases hEv with | block hSs =>
          obtain ⟨stOpt', φ', hEvalSs, hSt', hSub, hLen⟩ :=
            (ih _ (by simp at hle; omega)).2 ss le_rfl hSs hWf hCalls hELt hSt hV hU hNb
          exact ⟨stOpt', φ', .block hEvalSs, hSt', hSub, hLen⟩
      | loop sym mw bounds stepE? body =>
        simp only [stmtSyncWellFormed, Bool.and_eq_true] at hWf
        cases hEv with | loop hMw hBnd hStp hIt hL =>
          obtain ⟨stOpt', φ', hEvalL, hSt', hSub, hLen⟩ :=
            removePureDims_loopIters_complete hU hNb ((ih _ (by simp at hle; omega)).1 body le_rfl hWf.2 hCalls) _ hL hELt hSt hV
          exact ⟨stOpt', φ', .loop (evalIntExpr_rel_rev (stOpt := stOpt) hWf.1.1.1 hV hMw)
            (evalIntervalExpr_rel_rev (stOpt := stOpt) hWf.1.1.2 hV hBnd)
            (evalOptIntExpr_rel_rev (stOpt := stOpt) hWf.1.2 hV hStp) hIt hEvalL, hSt', hSub, hLen⟩
      | allocate sym storage es dims body =>
        simp only [stmtSyncWellFormed, Bool.and_eq_true] at hWf
        cases hEv with | allocate_ok hEs hDs hGe hAl hAlc hBody =>
          exact removePureDims_allocate_complete hEs hDs hGe hAl hAlc hBody hWf.1 hELt hSt hV hU hNb
            ((ih _ (by simp at hle; omega)).1 body le_rfl hWf.2 hCalls)
      | makeBuffer sym base? es? dims body =>
        simp only [stmtSyncWellFormed, Bool.and_eq_true] at hWf
        cases hEv with | makeBuffer_ok hEs hBase hDs hMk hVal hBody =>
          exact removePureDims_makeBuffer_complete hEs hBase hDs hMk hVal hBody hWf.1 hELt hSt hV hU hNb
            ((ih _ (by simp at hle; omega)).1 body le_rfl hWf.2 hCalls)
      | cloneBuffer sym src body =>
        cases hEv with | cloneBuffer hLk hBody =>
          obtain ⟨srcOpt, hLkOpt, hBr⟩ := envValRel_lookupBuf hV hLk
          have hU1 := unitDimsEnvOk_set hU sym srcOpt.clone (uenv src) fun d hd => by
            obtain ⟨b', hb', hu⟩ := hU src d hd; rw [hLkOpt, Option.some.injEq] at hb'; subst hb'; exact hu
          obtain ⟨stOpt', φ', hEvalB, hSt', hSub, hLen⟩ :=
            (ih _ (by simp at hle; omega)).1 body le_rfl hWf hCalls hBody
              (envAllocLt_set_val hELt (envAllocLt_lookupBuf hELt hLk)) hSt (envValRel_set_buf hV (bufRel_clone hBr))
              hU1 (nonBroadcastEnvOk_set_of_lookup hNb hLkOpt id)
          exact ⟨stOpt', φ', .cloneBuffer hLkOpt hEvalB, hSt', hSub, hLen⟩
      | cropBuffer sym src bounds body =>
        simp only [stmtSyncWellFormed, Bool.and_eq_true] at hWf
        cases hEv with | cropBuffer hLk hEvB hBody =>
          rename_i _ evalBounds
          obtain ⟨srcOpt, hLkOpt, hBr⟩ := envValRel_lookupBuf hV hLk
          have hEvOpt := evalOptIntervalList_rel_rev (stOpt := stOpt) hWf.1 hV hEvB
          obtain ⟨stOpt', φ', hEvalB, hSt', hSub, hLen⟩ :=
            (ih _ (by simp at hle; omega)).1 body le_rfl hWf.2 hCalls hBody
              (envAllocLt_set_val hELt fun id hbk => envAllocLt_lookupBuf hELt hLk id (cropBuffer_backing_alloc hbk))
              hSt (envValRel_set_buf hV (bufRel_cropBuffer hBr evalBounds))
              (unitDimsEnvOk_set hU sym _ _ (unitDimProp_cropBuffer_step hLkOpt hU hNb hEvOpt))
              (nonBroadcastEnvOk_set_of_lookup hNb hLkOpt nonBroadcastProp_cropBuffer)
          exact ⟨stOpt', φ', .cropBuffer hLkOpt hEvOpt hEvalB, hSt', hSub, hLen⟩
      | cropDim sym src dim bounds body =>
        simp only [stmtSyncWellFormed, Bool.and_eq_true] at hWf
        cases hEv with | cropDim hLk hEvB hBody =>
          rename_i srcBuf iv
          obtain ⟨srcOpt, hLkOpt, hBr⟩ := envValRel_lookupBuf hV hLk
          have hEvOpt : evalIntervalExprWithDefault rtEnv.exprFns (fun _ => true) eOpt stOpt bounds (srcOpt.dim dim).bounds = .ok (iv, stOpt) := by
            rw [show (srcOpt.dim dim).bounds = (srcBuf.dim dim).bounds by simp [BufferVal.dim, hBr.2.1]]
            exact evalIntervalExprWithDefault_rel_rev (stOpt := stOpt) hWf.1 hV hEvB
          obtain ⟨stOpt', φ', hEvalB, hSt', hSub, hLen⟩ :=
            (ih _ (by simp at hle; omega)).1 body le_rfl hWf.2 hCalls hBody
              (envAllocLt_set_val hELt fun id hbk => envAllocLt_lookupBuf hELt hLk id (cropDim_backing_alloc hbk))
              hSt (envValRel_set_buf hV (bufRel_cropDim hBr dim iv.min iv.max))
              (unitDimsEnvOk_set hU sym _ _ (unitDimProp_cropDim_step hLkOpt hU hNb hEvOpt))
              (nonBroadcastEnvOk_set_of_lookup hNb hLkOpt nonBroadcastProp_cropDim)
          exact ⟨stOpt', φ', .cropDim hLkOpt hEvOpt hEvalB, hSt', hSub, hLen⟩
      | sliceBuffer sym src atC body =>
        simp only [stmtSyncWellFormed, Bool.and_eq_true] at hWf
        cases hEv with | sliceBuffer hLk hEvB hBody =>
          rename_i _ vals
          obtain ⟨srcOpt, hLkOpt, hBr⟩ := envValRel_lookupBuf hV hLk
          have hEvOpt := evalOptIntExprList_rel_rev (stOpt := stOpt) hWf.1 hV hEvB
          obtain ⟨stOpt', φ', hEvalB, hSt', hSub, hLen⟩ :=
            (ih _ (by simp at hle; omega)).1 body le_rfl hWf.2 hCalls hBody
              (envAllocLt_set_val hELt fun id hbk => envAllocLt_lookupBuf hELt hLk id (sliceBuffer_backing_alloc hbk))
              hSt (envValRel_set_buf hV (bufRel_sliceBuffer hBr vals)) (unitDimsEnvOk_clear hU sym _)
              (nonBroadcastEnvOk_set_of_lookup hNb hLkOpt nonBroadcastProp_sliceBuffer)
          exact ⟨stOpt', φ', .sliceBuffer hLkOpt hEvOpt hEvalB, hSt', hSub, hLen⟩
      | sliceDim sym src dim atC body =>
        simp only [stmtSyncWellFormed, Bool.and_eq_true] at hWf
        cases hEv with | sliceDim hLk hEvB hBody =>
          rename_i _ atVal
          obtain ⟨srcOpt, hLkOpt, hBr⟩ := envValRel_lookupBuf hV hLk
          have hEvOpt := evalIntExpr_rel_rev (stOpt := stOpt) hWf.1 hV hEvB
          have hU1 := unitDimsEnvOk_set hU sym (srcOpt.sliceDim dim atVal) ((uenv src).filter (· < dim)) fun d hd => by
            simp only [List.mem_filter, decide_eq_true_eq] at hd
            obtain ⟨b', hb', hu⟩ := hU src d hd.1; rw [hLkOpt, Option.some.injEq] at hb'; subst hb'; exact unitDimProp_sliceDim_lt hd.2 hu
          obtain ⟨stOpt', φ', hEvalB, hSt', hSub, hLen⟩ :=
            (ih _ (by simp at hle; omega)).1 body le_rfl hWf.2 hCalls hBody
              (envAllocLt_set_val hELt fun id hbk => envAllocLt_lookupBuf hELt hLk id (sliceDim_backing_alloc hbk))
              hSt (envValRel_set_buf hV (bufRel_sliceDim hBr dim atVal)) hU1
              (nonBroadcastEnvOk_set_of_lookup hNb hLkOpt nonBroadcastProp_sliceDim)
          exact ⟨stOpt', φ', .sliceDim hLkOpt hEvOpt hEvalB, hSt', hSub, hLen⟩
      | transpose sym src dims body =>
        cases hEv with | transpose hLk hBody =>
          obtain ⟨srcOpt, hLkOpt, hBr⟩ := envValRel_lookupBuf hV hLk
          obtain ⟨stOpt', φ', hEvalB, hSt', hSub, hLen⟩ :=
            (ih _ (by simp at hle; omega)).1 body le_rfl hWf hCalls hBody
              (envAllocLt_set_val hELt fun id hbk => envAllocLt_lookupBuf hELt hLk id hbk)
              hSt (envValRel_set_buf hV (bufRel_transpose hBr dims))
              (unitDimsEnvOk_clear hU sym _) (nonBroadcastEnvOk_clear hNb sym _)
          exact ⟨stOpt', φ', .transpose hLkOpt hEvalB, hSt', hSub, hLen⟩
      | async _ _ _ => cases hEv
      | check _ =>
        cases hEv with | check_ok hStep =>
          obtain ⟨vOpt, stOpt', hEvOpt, hTrOpt, hSt'⟩ := semInitStep_rel hSt hV hELt hStep
          exact ⟨stOpt', φ, .check_pass hEvOpt hTrOpt, hSt', fun _ _ h => h, by rw [semInitStep_heap_eq hStep]⟩
    · intro ss hle eOrig stOrig I stOrig' I' hEv hWf hCalls hELt φ eOpt stOpt uenv nb hSt hV hU hNb
      cases ss with
      | nil => cases hEv; exact ⟨stOpt, φ, .nil _ _, hSt, fun _ _ h => h, le_rfl⟩
      | cons s rest =>
        simp only [stmtListSyncWellFormed, Bool.and_eq_true] at hWf
        cases hEv with | cons h1 h2 =>
          obtain ⟨stOpt1, φ1, hE1, hSt1, hSub1, hLen1⟩ :=
            (ih _ (by simp at hle; omega)).1 s le_rfl hWf.1 hCalls.1 h1 hELt hSt hV hU hNb
          obtain ⟨stOpt2, φ2, hE2, hSt2, hSub2, hLen2⟩ :=
            (ih _ (by simp at hle; omega)).2 rest le_rfl h2 hWf.2 hCalls.2 (envAllocLt_mono hLen1 hELt)
              hSt1 (envValRel_of_phiExt hSub1 hV) hU hNb
          exact ⟨stOpt2, φ2, .cons_ok hE1 hE2, hSt2, fun i1 i2 hi => hSub2 i1 i2 (hSub1 i1 i2 hi), le_trans hLen1 hLen2⟩

end RpdComplete

/-- Top-level sequential completeness of `removePureDims`: given universal-`sems` termination
    of `s` under `rtEnvValid opEnv spec rtEnv`, `removePureDims nbVars s` terminates under
    `rtEnvValid opEnv spec rtEnv`. -/
theorem removePureDims_complete {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv}
    (hRef : rtEnv.Refines opEnv spec)
    {nbVars : List Var} {s : Stmt} {env : Env} {st₀ : RuntimeState}
    (hWf : stmtSyncWellFormed s = true) (hNC : stmtHasNoClosures s = true)
    (hCalls : AllCallsInSpec spec s)
    (hELt : EnvAllocLt st₀.heap.allocs.length env)
    (hNbOk : NonBroadcastEnvOk env (NonBroadcastEnv.ofVars nbVars))
    (hAll : ∀ sems₀, ∃ st₁, EvalStmt (rtEnvValid opEnv spec rtEnv) env { st₀ with sems := sems₀ } s (.ok st₁)) :
    ∃ st₂, EvalStmt (rtEnvValid opEnv spec rtEnv) env st₀ (removePureDims nbVars s) (.ok st₂) := by
  obtain ⟨_, _, hSemInit⟩ := evalStmt_to_semInit hWf hNC hAll
  let φ₀ : AllocId → Option AllocId := fun id => if id.id < st₀.heap.allocs.length then some id else none
  have hSt₀ : RpdCompState st₀.heap.allocs.length φ₀ (fun _ => False) st₀ st₀ :=
    ⟨heapRel_init st₀.heap, fun _ _ _ h => h.elim, fun _ _ h => h.elim, rfl, rfl⟩
  have hV₀ : EnvValRel φ₀ env env := by
    intro v; cases hv : env v with
    | none => trivial
    | some rv =>
      have hLt := hELt v rv hv
      cases rv with
      | int _ | task _ => rfl
      | ptr op =>
        cases op with
        | none => trivial
        | some p =>
          refine ⟨rfl, ?_⟩
          cases hbk : p.backing with
          | none => trivial
          | const _ => rfl
          | alloc id => simp only [BackingRel, φ₀]; simp [hLt id hbk]
      | buf b =>
        refine ⟨rfl, rfl, rfl, ?_⟩
        cases hbk : b.backing with
        | none => trivial
        | const _ => rfl
        | alloc id => simp only [BackingRel, φ₀]; simp [hLt id hbk]
  obtain ⟨st₂, _, hEvalOpt, _, _, _⟩ :=
    (removePureDimsAux_complete_all hRef (sizeOf s)).1 s le_rfl hWf hCalls hSemInit hELt hSt₀ hV₀ (unitDimsEnvOk_empty env) hNbOk
  exact ⟨st₂, hEvalOpt⟩

end Slinky.Builder
