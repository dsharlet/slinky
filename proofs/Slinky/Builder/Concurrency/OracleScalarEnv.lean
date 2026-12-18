/-
Scalar environment and local-allocation invariants for the concurrent swap oracle:
1. `ValRelOpt`, `maskEnv`, and pure-expression transfer lemmas (`env → envRaw`), plus
   `LocalLocPairOk` tracking `InPlaceBodySteps` local allocations against ghost `envRaw`.
2. `ScopeScalarEnvOk`: ghost scalar environment `envRaw` invariant across nested scopes,
   `origMinVar` bindings, and child loops.
-/

module

public import Slinky.Builder.Concurrency.OracleChain

@[expose] public section

namespace Slinky.Builder

/-! ### Section 1: `ValRelOpt`, `maskEnv`, & `LocalLocPairOk` -/

/-- Optional `ValRel` between two environment lookups. -/
def ValRelOpt (φ : AllocId → Option AllocId) : Option RuntimeVal → Option RuntimeVal → Prop
  | none, none => True
  | some r₁, some r₂ => ValRel φ r₁ r₂
  | _, _ => False

theorem valRelOpt_int (φ : AllocId → Option AllocId) (n : Int) :
    ValRelOpt φ (some (.int n)) (some (.int n)) := rfl

theorem valRelOpt_none (φ : AllocId → Option AllocId) : ValRelOpt φ none none := trivial

/-- Mask an environment outside a boolean predicate `P` so `EnvValRel` holds globally. -/
def maskEnv (P : Var → Bool) (e : Env) : Env :=
  fun v => if P v then e v else none

theorem maskEnv_envValRel {φ : AllocId → Option AllocId} {P : Var → Bool} {e₁ e₂ : Env}
    (h : ∀ v, P v = true → ValRelOpt φ (e₁ v) (e₂ v)) :
    EnvValRel φ (maskEnv P e₁) (maskEnv P e₂) := by
  intro v; unfold maskEnv
  cases hP : P v with
  | false => simp
  | true => simp only [↓reduceIte]; exact h v hP

private theorem evalIntExpr_maskEnv {fnEnv : PureExprEnv} {td : TaskId → Bool} {P : Var → Bool}
    {env : Env} {st : RuntimeState} {e : Expr}
    (hSub : ∀ v, exprMentionsVar v e = true → P v = true) :
    evalIntExpr fnEnv td env st e = evalIntExpr fnEnv td (maskEnv P env) st e := by
  unfold evalIntExpr
  rw [evalExpr_env_congr_mentions (fnEnv := fnEnv) (taskDone := td) e env (maskEnv P env) st
    fun v hv => by simp [maskEnv, hSub v hv]]

private theorem evalOptIntExpr_maskEnv {fnEnv : PureExprEnv} {td : TaskId → Bool} {P : Var → Bool}
    {env : Env} {st : RuntimeState} {e? : Option Expr} {dflt : Int}
    (hSub : ∀ e, e? = some e → ∀ v, exprMentionsVar v e = true → P v = true) :
    evalOptIntExpr fnEnv td env st e? dflt = evalOptIntExpr fnEnv td (maskEnv P env) st e? dflt := by
  cases e? with
  | none => rfl
  | some e => exact evalIntExpr_maskEnv (hSub e rfl)

private theorem evalIntervalExpr_maskEnv {fnEnv : PureExprEnv} {td : TaskId → Bool} {P : Var → Bool}
    {env : Env} {st : RuntimeState} {iv : IntervalExpr}
    (hSub : ∀ v, intervalMentionsVar v iv = true → P v = true) :
    evalIntervalExpr fnEnv td env st iv = evalIntervalExpr fnEnv td (maskEnv P env) st iv := by
  rcases iv with ⟨lo?, hi?⟩; unfold evalIntervalExpr; dsimp only
  cases lo? with
  | none => rfl
  | some lo =>
    cases hi? with
    | none => rfl
    | some hi =>
      dsimp only
      rw [evalIntExpr_maskEnv (P := P) fun v hv => hSub v (by simp [intervalMentionsVar, hv])]
      cases evalIntExpr fnEnv td (maskEnv P env) st lo with
      | error _ => rfl
      | ok p =>
        dsimp only [bind, Except.bind]
        rw [evalIntExpr_maskEnv (P := P) fun v hv => hSub v (by simp [intervalMentionsVar, hv])]

private theorem evalIntervalExprWithDefault_maskEnv {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {P : Var → Bool} {env : Env} {st : RuntimeState} {iv : IntervalExpr} {defIv : Interval}
    (hSub : ∀ v, intervalMentionsVar v iv = true → P v = true) :
    evalIntervalExprWithDefault fnEnv td env st iv defIv =
      evalIntervalExprWithDefault fnEnv td (maskEnv P env) st iv defIv := by
  rcases iv with ⟨lo?, hi?⟩; unfold evalIntervalExprWithDefault; dsimp only
  rw [evalOptIntExpr_maskEnv (P := P) fun e he v hv => hSub v (by simp [intervalMentionsVar, he, hv])]
  cases evalOptIntExpr fnEnv td (maskEnv P env) st lo? defIv.min with
  | error _ => rfl
  | ok p =>
    dsimp only [bind, Except.bind]
    rw [evalOptIntExpr_maskEnv (P := P) fun e he v hv => hSub v (by simp [intervalMentionsVar, he, hv])]

private theorem evalOptIntervalList_maskEnv {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {P : Var → Bool} {env : Env} {st : RuntimeState} {box : BoxExpr}
    (hSub : ∀ v, box.any (intervalMentionsVar v) = true → P v = true) :
    evalOptIntervalList fnEnv td env st box = evalOptIntervalList fnEnv td (maskEnv P env) st box := by
  unfold evalOptIntervalList
  suffices ∀ (xs : BoxExpr) (acc : List (Option Int × Option Int)) (s : RuntimeState),
      (∀ v, xs.any (intervalMentionsVar v) = true → P v = true) →
      xs.foldlM (fun p iv => do let (oi, s') ← evalOptIntervalExpr fnEnv td env p.2 iv; .ok (p.1 ++ [oi], s')) (acc, s) =
      xs.foldlM (fun p iv => do let (oi, s') ← evalOptIntervalExpr fnEnv td (maskEnv P env) p.2 iv; .ok (p.1 ++ [oi], s')) (acc, s) from
    this box [] st hSub
  intro xs; induction xs with
  | nil => intro _ _ _; rfl
  | cons iv rest ih =>
    intro acc s hS; simp only [List.foldlM_cons]
    have hIv : evalOptIntervalExpr fnEnv td env s iv = evalOptIntervalExpr fnEnv td (maskEnv P env) s iv := by
      rcases iv with ⟨lo?, hi?⟩; unfold evalOptIntervalExpr; dsimp only
      cases lo? with
      | none =>
        cases hi? with
        | none => rfl
        | some hi =>
          dsimp only [bind, Except.bind]
          rw [evalIntExpr_maskEnv (P := P) fun v hv => hS v (List.any_eq_true.mpr ⟨_, List.mem_cons_self, by simp [intervalMentionsVar, hv]⟩)]
      | some lo =>
        dsimp only
        rw [evalIntExpr_maskEnv (P := P) fun v hv => hS v (List.any_eq_true.mpr ⟨_, List.mem_cons_self, by simp [intervalMentionsVar, hv]⟩)]
        cases evalIntExpr fnEnv td (maskEnv P env) s lo with
        | error _ => rfl
        | ok p =>
          cases hi? with
          | none => rfl
          | some hi =>
            dsimp only [bind, Except.bind]
            rw [evalIntExpr_maskEnv (P := P) fun v hv => hS v (List.any_eq_true.mpr ⟨_, List.mem_cons_self, by simp [intervalMentionsVar, hv]⟩)]
    rw [hIv]
    cases evalOptIntervalExpr fnEnv td (maskEnv P env) s iv with
    | error _ => rfl
    | ok p => exact ih _ _ fun v hv => hS v (by simp [hv])

private theorem evalOptIntExprList_maskEnv {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {P : Var → Bool} {env : Env} {st : RuntimeState} :
    ∀ {xs : List (Option Expr)},
      (∀ v, exprMentionsVarOptList v xs = true → P v = true) →
      evalOptIntExprList fnEnv td env st xs = evalOptIntExprList fnEnv td (maskEnv P env) st xs
  | [], _ => by simp [evalOptIntExprList]
  | none :: rest, hS => by
    simp only [evalOptIntExprList, bind, Except.bind]
    rw [evalOptIntExprList_maskEnv (xs := rest) fun v hv => hS v (by simpa [exprMentionsVarOptList] using hv)]
  | some e :: rest, hS => by
    simp only [evalOptIntExprList]
    rw [evalExpr_env_congr_mentions (fnEnv := fnEnv) (taskDone := td) e env (maskEnv P env) st
      fun v hv => by simp [maskEnv, hS v (by simp [exprMentionsVarOptList, hv])]]
    cases hE : evalExpr fnEnv td (maskEnv P env) st e with
    | error _ => rfl
    | ok p =>
      rcases p with ⟨rv, s1⟩; dsimp only [bind, Except.bind]
      cases rv with
      | int _ =>
        dsimp only
        rw [evalOptIntExprList_maskEnv (xs := rest) fun v hv => hS v (by simp [exprMentionsVarOptList, hv])]
      | buf _ | ptr _ | task _ => rfl

private theorem evalDimExpr_pure_td_indep {fnEnv : PureExprEnv} {td₁ td₂ : TaskId → Bool}
    {env : Env} {st : RuntimeState} {d : DimExpr} {ds df : Int} {dv : DimVal} {st' : RuntimeState}
    (hp : isPureDimExpr d = true)
    (h : evalDimExpr fnEnv td₁ env st d ds df = .ok (dv, st')) :
    st' = st ∧ evalDimExpr fnEnv td₂ env st d ds df = .ok (dv, st) := by
  simp only [isPureDimExpr, Bool.and_eq_true] at hp
  unfold evalDimExpr at h ⊢
  cases hB : evalIntervalExpr fnEnv td₁ env st d.bounds with
  | error _ => rw [hB] at h; cases h
  | ok p1 =>
    rcases p1 with ⟨iv, s1⟩; rw [hB] at h; dsimp only [bind, Except.bind] at h
    have hB2 : s1 = st ∧ evalIntervalExpr fnEnv td₂ env st d.bounds = .ok (iv, st) := by
      rcases d with ⟨⟨lo?, hi?⟩, _, _⟩; simp only [isPureIntervalExpr, isPureOptExpr, Bool.and_eq_true] at hp
      unfold evalIntervalExpr at hB ⊢; dsimp only at hB ⊢
      cases lo? with
      | none => cases hB
      | some lo =>
        cases hi? with
        | none => cases hB
        | some hi =>
          dsimp only [bind, Except.bind] at hB ⊢
          cases h1 : evalIntExpr fnEnv td₁ env st lo with
          | error _ => rw [h1] at hB; cases hB
          | ok q1 =>
            rcases q1 with ⟨vLo, t1⟩; rw [h1] at hB; dsimp only at hB
            obtain ⟨hLoP, ht1⟩ := (evalIntExpr_of_pure_ok_iff hp.1.1.1).mp h1
            cases ht1
            cases h2 : evalIntExpr fnEnv td₁ env st hi with
            | error _ => rw [h2] at hB; cases hB
            | ok q2 =>
              rcases q2 with ⟨vHi, t2⟩; rw [h2] at hB; dsimp only at hB
              obtain ⟨hHiP, ht2⟩ := (evalIntExpr_of_pure_ok_iff hp.1.1.2).mp h2
              cases ht2
              simp only [Except.ok.injEq, Prod.mk.injEq] at hB; rcases hB with ⟨rfl, rfl⟩
              rw [(evalIntExpr_of_pure_ok_iff hp.1.1.1).mpr ⟨hLoP, rfl⟩]
              dsimp only
              rw [(evalIntExpr_of_pure_ok_iff hp.1.1.2).mpr ⟨hHiP, rfl⟩]
              exact ⟨rfl, rfl⟩
    rcases hB2 with ⟨hs1, hB2⟩; rw [hs1] at h; rw [hB2]; dsimp only [bind, Except.bind]
    have hOpt : ∀ {oe : Option Expr} {dflt v : Int} {s' : RuntimeState},
        isPureOptExpr oe = true → evalOptIntExpr fnEnv td₁ env st oe dflt = .ok (v, s') →
        s' = st ∧ evalOptIntExpr fnEnv td₂ env st oe dflt = .ok (v, st) := by
      intro oe dflt v s' hpo ho
      cases oe with
      | none => simp only [evalOptIntExpr, Except.ok.injEq, Prod.mk.injEq] at ho ⊢; exact ⟨ho.2.symm, ho.1, trivial⟩
      | some e =>
        obtain ⟨hP, hs'⟩ := (evalIntExpr_of_pure_ok_iff hpo).mp ho
        exact ⟨hs', hs' ▸ (evalIntExpr_of_pure_ok_iff hpo).mpr ⟨hP, rfl⟩⟩
    cases hS : evalOptIntExpr fnEnv td₁ env st d.stride ds with
    | error _ => rw [hS] at h; cases h
    | ok p2 =>
      rcases p2 with ⟨sv, s2⟩; rw [hS] at h; dsimp only at h
      obtain ⟨hs2, hS2⟩ := hOpt hp.1.2 hS; rw [hs2] at h; rw [hS2]; dsimp only
      cases hF : evalOptIntExpr fnEnv td₁ env st d.foldFactor df with
      | error _ => rw [hF] at h; cases h
      | ok p3 =>
        rcases p3 with ⟨fv, s3⟩; rw [hF] at h; dsimp only at h
        obtain ⟨hs3, hF2⟩ := hOpt hp.2 hF; rw [hs3] at h; rw [hF2]; dsimp only
        simp only [Except.ok.injEq, Prod.mk.injEq] at h; rcases h with ⟨rfl, rfl⟩
        exact ⟨rfl, rfl⟩

private theorem evalDimExprs_td_indep {fnEnv : PureExprEnv} {td₁ td₂ : TaskId → Bool}
    {env : Env} {st : RuntimeState} {dims : List DimExpr} {ds df : Int} {vals : List DimVal}
    (hp : dims.all isPureDimExpr = true)
    (h : evalDimExprs fnEnv td₁ env st dims ds df = .ok (vals, st)) :
    evalDimExprs fnEnv td₂ env st dims ds df = .ok (vals, st) := by
  unfold evalDimExprs at h ⊢
  suffices ∀ (xs : List DimExpr) (acc : List DimVal), xs.all isPureDimExpr = true →
      xs.foldlM (fun p d => do let (dv, s') ← evalDimExpr fnEnv td₁ env p.2 d ds df; .ok (p.1 ++ [dv], s')) (acc, st) = .ok (vals, st) →
      xs.foldlM (fun p d => do let (dv, s') ← evalDimExpr fnEnv td₂ env p.2 d ds df; .ok (p.1 ++ [dv], s')) (acc, st) = .ok (vals, st) from
    this dims [] hp h
  intro xs; induction xs with
  | nil => intro _ _ h0; exact h0
  | cons d rest ih =>
    intro acc hP h0; simp only [List.all_cons, Bool.and_eq_true] at hP
    simp only [List.foldlM_cons, bind_except_eq_ok, Except.ok.injEq, Prod.mk.injEq, Prod.exists] at h0 ⊢
    rcases h0 with ⟨_, _, ⟨dv0, s1, hd, rfl, rfl⟩, hrest⟩
    obtain ⟨hs1, hd2⟩ := evalDimExpr_pure_td_indep (td₂ := td₂) hP.1 hd; rw [hs1] at hrest
    exact ⟨acc ++ [dv0], st, ⟨dv0, st, hd2, rfl, rfl⟩, ih _ hP.2 hrest⟩

theorem evalExpr_of_valRelOpt {φ : AllocId → Option AllocId} {fnEnv : PureExprEnv}
    {td : TaskId → Bool} {env envRaw : Env} {st st' : RuntimeState} {e : Expr} {rv : RuntimeVal}
    (hp : isPureExpr e = true)
    (hRel : ∀ v, exprMentionsVar v e = true → ValRelOpt φ (env v) (envRaw v))
    (hEv : evalExpr fnEnv td env st e = .ok (rv, st')) :
    st' = st ∧ ∃ rvRaw, ValRel φ rv rvRaw ∧ evalPureExpr fnEnv envRaw e = .ok rvRaw := by
  let P : Var → Bool := fun v => exprMentionsVar v e
  have h1 : evalExpr fnEnv td (maskEnv P env) st e = .ok (rv, st') := by
    rw [← evalExpr_env_congr_mentions (fnEnv := fnEnv) (taskDone := td) e env (maskEnv P env) st
      fun v hv => by simp [maskEnv, P, hv]]
    exact hEv
  obtain ⟨rfl, rvRaw, hVR, hEv2⟩ := evalExpr_rel_ok hp (maskEnv_envValRel hRel) h1
  have h2 := hEv2 {}
  rw [← evalExpr_env_congr_mentions (fnEnv := fnEnv) (taskDone := td) e envRaw (maskEnv P envRaw) {}
    fun v hv => by simp [maskEnv, P, hv]] at h2
  exact ⟨rfl, rvRaw, hVR, ((evalExpr_of_pure_ok_iff hp).mp h2).1⟩

theorem evalIntExpr_of_valRelOpt {φ : AllocId → Option AllocId} {fnEnv : PureExprEnv}
    {td : TaskId → Bool} {env envRaw : Env} {st st' : RuntimeState} {e : Expr} {n : Int}
    (hp : isPureExpr e = true)
    (hRel : ∀ v, exprMentionsVar v e = true → ValRelOpt φ (env v) (envRaw v))
    (hEv : evalIntExpr fnEnv td env st e = .ok (n, st')) :
    st' = st ∧ evalPureInt fnEnv envRaw e = .ok n := by
  let P : Var → Bool := fun v => exprMentionsVar v e
  have h1 : evalIntExpr fnEnv td (maskEnv P env) st e = .ok (n, st') := by
    rw [← evalIntExpr_maskEnv (P := P) fun _ h => h]; exact hEv
  obtain ⟨rfl, hEv2⟩ := evalIntExpr_rel_ok hp (maskEnv_envValRel hRel) h1
  have h2 := hEv2 {}
  rw [← evalIntExpr_maskEnv (P := P) fun _ h => h] at h2
  exact ⟨rfl, ((evalIntExpr_of_pure_ok_iff hp).mp h2).1⟩

theorem evalIntervalExpr_of_valRelOpt {φ : AllocId → Option AllocId} {fnEnv : PureExprEnv}
    {td : TaskId → Bool} {env envRaw : Env} {st st' : RuntimeState} {iv : IntervalExpr} {cIv : Interval}
    (hSafe : IntervalSafe (fun _ => True) iv)
    (hRel : ∀ v, intervalMentionsVar v iv = true → ValRelOpt φ (env v) (envRaw v))
    (hEv : evalIntervalExpr fnEnv td env st iv = .ok (cIv, st')) :
    st' = st ∧ evalPureInterval fnEnv envRaw iv = .ok (some cIv.min, some cIv.max) := by
  let P : Var → Bool := fun v => intervalMentionsVar v iv
  have hp : isPureIntervalExpr iv = true := by
    rcases iv with ⟨lo?, hi?⟩; simp only [isPureIntervalExpr, Bool.and_eq_true]
    exact ⟨by cases lo? with | none => rfl | some e => exact (hSafe.1 e rfl).1,
           by cases hi? with | none => rfl | some e => exact (hSafe.2 e rfl).1⟩
  have h1 : evalIntervalExpr fnEnv td (maskEnv P env) st iv = .ok (cIv, st') := by
    rw [← evalIntervalExpr_maskEnv (P := P) fun _ h => h]; exact hEv
  obtain ⟨rfl, hEv2⟩ := evalIntervalExpr_rel_ok hp (maskEnv_envValRel hRel) h1
  have h2 := hEv2 {}
  rw [← evalIntervalExpr_maskEnv (P := P) fun _ h => h] at h2
  exact ⟨rfl, ((evalIntervalExpr_of_pure_ok_iff hSafe).mp h2).1⟩

theorem evalIntervalExprWithDefault_of_valRelOpt {φ : AllocId → Option AllocId}
    {fnEnv : PureExprEnv} {td : TaskId → Bool} {env envRaw : Env} {st st' : RuntimeState}
    {iv : IntervalExpr} {defIv cIv : Interval}
    (hSafe : IntervalSafe (fun _ => True) iv) (hBnd : isBoundedInterval iv = true)
    (hRel : ∀ v, intervalMentionsVar v iv = true → ValRelOpt φ (env v) (envRaw v))
    (hEv : evalIntervalExprWithDefault fnEnv td env st iv defIv = .ok (cIv, st')) :
    st' = st ∧ evalPureInterval fnEnv envRaw iv = .ok (some cIv.min, some cIv.max) := by
  let P : Var → Bool := fun v => intervalMentionsVar v iv
  have hp : isPureIntervalExpr iv = true := by
    rcases iv with ⟨lo?, hi?⟩; simp only [isPureIntervalExpr, Bool.and_eq_true]
    exact ⟨by cases lo? with | none => rfl | some e => exact (hSafe.1 e rfl).1,
           by cases hi? with | none => rfl | some e => exact (hSafe.2 e rfl).1⟩
  have h1 : evalIntervalExprWithDefault fnEnv td (maskEnv P env) st iv defIv = .ok (cIv, st') := by
    rw [← evalIntervalExprWithDefault_maskEnv (P := P) fun _ h => h]; exact hEv
  obtain ⟨rfl, hEv2⟩ := evalIntervalExprWithDefault_rel_ok hp (maskEnv_envValRel hRel) h1
  have h2 := hEv2 {}
  rw [← evalIntervalExprWithDefault_maskEnv (P := P) fun _ h => h] at h2
  rcases iv with ⟨lo?, hi?⟩; simp only [isBoundedInterval, Bool.and_eq_true] at hBnd
  cases lo? with | none => simp at hBnd | some lo =>
  cases hi? with | none => simp at hBnd | some hi =>
  unfold evalIntervalExprWithDefault at h2; simp only [evalOptIntExpr, bind, Except.bind] at h2
  cases hA : evalIntExpr fnEnv td envRaw {} lo with
  | error _ => rw [hA] at h2; cases h2
  | ok pA =>
    rcases pA with ⟨vLo, s1⟩; rw [hA] at h2; dsimp only at h2
    obtain ⟨hLoP, rfl⟩ := (evalIntExpr_of_pure_ok_iff (hSafe.1 lo rfl).1).mp hA
    cases hB : evalIntExpr fnEnv td envRaw {} hi with
    | error _ => rw [hB] at h2; cases h2
    | ok pB =>
      rcases pB with ⟨vHi, s2⟩; rw [hB] at h2; dsimp only at h2
      obtain ⟨hHiP, rfl⟩ := (evalIntExpr_of_pure_ok_iff (hSafe.2 hi rfl).1).mp hB
      simp only [Except.ok.injEq, Prod.mk.injEq] at h2; rcases h2 with ⟨rfl, _⟩
      exact ⟨rfl, by simp [evalPureInterval, hLoP, hHiP, Except.map, bind, Except.bind]⟩

theorem evalOptIntervalList_of_valRelOpt {φ : AllocId → Option AllocId} {fnEnv : PureExprEnv}
    {td : TaskId → Bool} {env envRaw : Env} {st st' : RuntimeState}
    {box : BoxExpr} {eBox : List (Option Int × Option Int)}
    (hSafe : BoxSafe (fun _ => True) box)
    (hRel : ∀ v, box.any (intervalMentionsVar v) = true → ValRelOpt φ (env v) (envRaw v))
    (hEv : evalOptIntervalList fnEnv td env st box = .ok (eBox, st')) :
    st' = st ∧ evalPureBox fnEnv envRaw box = .ok eBox := by
  let P : Var → Bool := fun v => box.any (intervalMentionsVar v)
  have hp : box.all isPureIntervalExpr = true := List.all_eq_true.mpr fun iv hiv => by
    have hI := hSafe iv hiv; rcases iv with ⟨lo?, hi?⟩; simp only [isPureIntervalExpr, Bool.and_eq_true]
    exact ⟨by cases lo? with | none => rfl | some e => exact (hI.1 e rfl).1,
           by cases hi? with | none => rfl | some e => exact (hI.2 e rfl).1⟩
  have h1 : evalOptIntervalList fnEnv td (maskEnv P env) st box = .ok (eBox, st') := by
    rw [← evalOptIntervalList_maskEnv (P := P) fun _ h => h]; exact hEv
  obtain ⟨rfl, hEv2⟩ := evalOptIntervalList_rel_ok hp (maskEnv_envValRel hRel) h1
  have h2 := hEv2 {}
  rw [← evalOptIntervalList_maskEnv (P := P) fun _ h => h] at h2
  exact ⟨rfl, ((evalOptIntervalList_of_pure_ok_iff hSafe).mp h2).1⟩

theorem evalOptIntExprList_of_valRelOpt {φ : AllocId → Option AllocId} {fnEnv : PureExprEnv}
    {td : TaskId → Bool} {env envRaw : Env} {st st' : RuntimeState}
    {xs : List (Option Expr)} {vals : List (Option Int)}
    (hp : isPureExprOptList xs = true)
    (hRel : ∀ v, exprMentionsVarOptList v xs = true → ValRelOpt φ (env v) (envRaw v))
    (hEv : evalOptIntExprList fnEnv td env st xs = .ok (vals, st')) :
    st' = st ∧ evalOptIntExprList fnEnv (fun _ => false) envRaw {} xs = .ok (vals, {}) := by
  let P : Var → Bool := fun v => exprMentionsVarOptList v xs
  have h1 : evalOptIntExprList fnEnv td (maskEnv P env) st xs = .ok (vals, st') := by
    rw [← evalOptIntExprList_maskEnv (P := P) fun _ h => h]; exact hEv
  obtain ⟨rfl, hEv2⟩ := evalOptIntExprList_rel_ok hp (maskEnv_envValRel hRel) h1
  have h2 := hEv2 {}
  rw [← evalOptIntExprList_maskEnv (P := P) fun _ h => h] at h2
  exact ⟨rfl, ((evalOptIntExprList_of_pure_ok_iff hp).mp h2).1⟩

theorem evalDimExprs_of_valRelOpt {φ : AllocId → Option AllocId} {fnEnv : PureExprEnv}
    {td : TaskId → Bool} {env envRaw : Env} {st st' : RuntimeState}
    {ds : List DimExpr} {vals : List DimVal}
    (hp : ds.all isPureDimExpr = true)
    (hRel : ∀ v, ds.any (dimExprMentionsVar v) = true → ValRelOpt φ (env v) (envRaw v))
    (hEv : evalDimExprs fnEnv td env st ds 1 DimVal.unfolded = .ok (vals, st')) :
    st' = st ∧ evalDimExprs fnEnv (fun _ => false) envRaw {} ds 1 DimVal.unfolded = .ok (vals, {}) := by
  let P : Var → Bool := fun v => ds.any (dimExprMentionsVar v)
  have h1 : evalDimExprs fnEnv td (maskEnv P env) st ds 1 DimVal.unfolded = .ok (vals, st') := by
    rw [evalDimExprs_env_congr_mentions fnEnv td st 1 DimVal.unfolded (env₂ := env)
      fun v hv => by simp [maskEnv, P, hv]]
    exact hEv
  obtain ⟨rfl, hEv2⟩ := evalDimExprs_rel_ok hp (maskEnv_envValRel hRel) h1
  have h2 := hEv2 {}
  rw [evalDimExprs_env_congr_mentions fnEnv td {} 1 DimVal.unfolded (env₂ := envRaw)
    fun v hv => by simp [maskEnv, hv]] at h2
  exact ⟨rfl, evalDimExprs_td_indep hp h2⟩

/-- Runtime invariant on tracked worker-local allocations in `loc`, pairing `env` buffer lookups
    with pure dimension evaluation in ghost scalar environment `envRaw`. -/
def LocalLocPairOk (N₀ : Nat) (fnEnv : PureExprEnv) (loc : LocalAllocMap) (env envRaw : Env) : Prop :=
  ∀ (v : Var) (dims : List DimExpr), loc v = some dims →
    ∃ (b : BufferVal) (rawDims : List DimVal),
      env.lookupBuf v = some b ∧
      (∀ id, b.backing = .alloc id → N₀ ≤ id.id) ∧
      NonBroadcast b ∧ b.rank = dims.length ∧ CoordMapInRange b ∧
      evalDimExprs fnEnv (fun _ => false) envRaw {} dims 1 DimVal.unfolded = .ok (rawDims, {}) ∧
      (∀ c : Coord, b.ContainsCoord c → ∀ d (dv : DimVal), rawDims[d]? = some dv → dv.contains (c.getD d 0) = true)

theorem localLocPairOk_empty (N₀ : Nat) (fnEnv : PureExprEnv) (env envRaw : Env) :
    LocalLocPairOk N₀ fnEnv (fun _ => none) env envRaw := fun _ _ h => by cases h

theorem localLocPairOk_kill_env {N₀ : Nat} {fnEnv : PureExprEnv} {loc : LocalAllocMap} {env envRaw : Env}
    (hOk : LocalLocPairOk N₀ fnEnv loc env envRaw) (w : Var) (val : RuntimeVal) :
    LocalLocPairOk N₀ fnEnv (killLoc w loc) (env.set w val) envRaw := by
  intro v dims hK; unfold killLoc at hK
  by_cases hvw : v = w
  · simp [hvw] at hK
  · simp only [beq_false_of_ne hvw, Bool.false_eq_true, ↓reduceIte] at hK
    cases hL : loc v with
    | none => rw [hL] at hK; cases hK
    | some dims' =>
      rw [hL] at hK; dsimp only at hK
      cases hM : dims'.any (dimExprMentionsVar w) with
      | true => rw [hM] at hK; cases hK
      | false =>
        rw [hM] at hK; injection hK with hEq; subst dims'
        obtain ⟨b, rawDims, hLk, hBk, hNb, hRk, hCM, hEv, hDom⟩ := hOk v dims hL
        exact ⟨b, rawDims, by rw [Env.lookupBuf, Env.set_ne env _ hvw]; exact hLk, hBk, hNb, hRk, hCM, hEv, hDom⟩

theorem localLocPairOk_kill_both {N₀ : Nat} {fnEnv : PureExprEnv} {loc : LocalAllocMap} {env envRaw : Env}
    (hOk : LocalLocPairOk N₀ fnEnv loc env envRaw) (w : Var) (val valRaw : RuntimeVal) :
    LocalLocPairOk N₀ fnEnv (killLoc w loc) (env.set w val) (envRaw.set w valRaw) := by
  intro v dims hK; unfold killLoc at hK
  by_cases hvw : v = w
  · simp [hvw] at hK
  · simp only [beq_false_of_ne hvw, Bool.false_eq_true, ↓reduceIte] at hK
    cases hL : loc v with
    | none => rw [hL] at hK; cases hK
    | some dims' =>
      rw [hL] at hK; dsimp only at hK
      cases hM : dims'.any (dimExprMentionsVar w) with
      | true => rw [hM] at hK; cases hK
      | false =>
        rw [hM] at hK; injection hK with hEq; subst dims'
        obtain ⟨b, rawDims, hLk, hBk, hNb, hRk, hCM, hEv, hDom⟩ := hOk v dims hL
        have hEv' : evalDimExprs fnEnv (fun _ => false) (envRaw.set w valRaw) {} dims 1 DimVal.unfolded = .ok (rawDims, {}) := by
          rw [evalDimExprs_env_congr_mentions fnEnv (fun _ => false) {} 1 DimVal.unfolded (env₂ := envRaw)
            fun u hu => Env.set_ne envRaw _ (fun h => by rw [h, hM] at hu; cases hu)]
          exact hEv
        exact ⟨b, rawDims, by rw [Env.lookupBuf, Env.set_ne env _ hvw]; exact hLk, hBk, hNb, hRk, hCM, hEv', hDom⟩

theorem localLocPairOk_killList_both {N₀ : Nat} {fnEnv : PureExprEnv} {loc : LocalAllocMap}
    {env env' envRaw envRaw' : Env} {ws : List Var}
    (hOk : LocalLocPairOk N₀ fnEnv loc env envRaw)
    (hAg : ∀ v, v ∉ ws → env' v = env v)
    (hAgR : ∀ v, v ∉ ws → envRaw' v = envRaw v) :
    LocalLocPairOk N₀ fnEnv (killLocList ws loc) env' envRaw' := by
  have hKillSpec : ∀ {ws' : List Var} {v : Var} {dims : List DimExpr},
      killLocList ws' loc v = some dims →
      v ∉ ws' ∧ loc v = some dims ∧ ∀ w ∈ ws', dims.any (dimExprMentionsVar w) = false := by
    intro ws'; induction ws' with
    | nil => intro _ _ h; exact ⟨by simp, h, fun _ h => by cases h⟩
    | cons w rest ih =>
      intro v dims h; rw [killLocList, List.foldr_cons] at h
      change killLoc w (killLocList rest loc) v = some dims at h; unfold killLoc at h
      by_cases hvw : v = w
      · simp [hvw] at h
      · simp only [beq_false_of_ne hvw, Bool.false_eq_true, ↓reduceIte] at h
        cases hR : killLocList rest loc v with
        | none => rw [hR] at h; cases h
        | some dims' =>
          rw [hR] at h; dsimp only at h
          cases hM : dims'.any (dimExprMentionsVar w) with
          | true => rw [hM] at h; cases h
          | false =>
            rw [hM] at h; injection h with hEq; subst dims'
            obtain ⟨hNM, hL, hNoM⟩ := ih hR
            exact ⟨fun h => (List.mem_cons.mp h).elim hvw hNM, hL,
              fun u hu => (List.mem_cons.mp hu).elim (fun e => e ▸ hM) (hNoM u)⟩
  intro v dims hK
  obtain ⟨hNM, hL, hNoM⟩ := hKillSpec hK
  obtain ⟨b, rawDims, hLk, hBk, hNb, hRk, hCM, hEv, hDom⟩ := hOk v dims hL
  have hEv' : evalDimExprs fnEnv (fun _ => false) envRaw' {} dims 1 DimVal.unfolded = .ok (rawDims, {}) := by
    rw [evalDimExprs_env_congr_mentions fnEnv (fun _ => false) {} 1 DimVal.unfolded (env₂ := envRaw)
      fun u hu => hAgR u (fun hIn => by rw [hNoM u hIn] at hu; cases hu)]
    exact hEv
  exact ⟨b, rawDims, by rw [Env.lookupBuf, hAg v hNM]; exact hLk, hBk, hNb, hRk, hCM, hEv', hDom⟩

theorem localLocPairOk_add_env {N₀ : Nat} {fnEnv : PureExprEnv} {loc : LocalAllocMap} {env envRaw : Env}
    (hOk : LocalLocPairOk N₀ fnEnv loc env envRaw) (sym : Var) (dims : List DimExpr) (b : BufferVal)
    (hBk : ∀ id, b.backing = .alloc id → N₀ ≤ id.id)
    (hNb : NonBroadcast b) (hRk : b.rank = dims.length) (hCM : CoordMapInRange b)
    (hSelf : dims.all (fun d => d.stride.isNone) = true → dims.all isPureDimExpr = true →
      dims.any (dimExprMentionsVar sym) = false →
      ∃ rawDims : List DimVal,
        evalDimExprs fnEnv (fun _ => false) envRaw {} dims 1 DimVal.unfolded = .ok (rawDims, {}) ∧
        ∀ c : Coord, b.ContainsCoord c → ∀ d (dv : DimVal), rawDims[d]? = some dv → dv.contains (c.getD d 0) = true) :
    LocalLocPairOk N₀ fnEnv (addLoc sym dims loc) (env.set sym (.buf b)) envRaw := by
  unfold addLoc; split
  · rename_i hCond; simp only [Bool.and_eq_true, Bool.not_eq_true'] at hCond
    intro v dimsV hA
    by_cases hvs : v = sym
    · subst hvs; simp only [beq_self_eq_true, ↓reduceIte, Option.some.injEq] at hA; subst hA
      obtain ⟨rawDims, hEv, hDom⟩ := hSelf hCond.1.1 hCond.1.2 hCond.2
      exact ⟨b, rawDims, by simp [Env.lookupBuf, Env.set_same, RuntimeVal.asBuf?], hBk, hNb, hRk, hCM, hEv, hDom⟩
    · simp only [beq_false_of_ne hvs, Bool.false_eq_true, ↓reduceIte] at hA
      exact localLocPairOk_kill_env hOk sym (.buf b) v dimsV hA
  · exact localLocPairOk_kill_env hOk sym (.buf b)

/-! ### Section 2: `ScopeScalarEnvOk` -/

/-- Root `0` is an ancestor of every valid loop ref `r < nest.size`. -/
theorem loopNest_ancestor_zero {nest : LoopNest} (hwf : nest.TreeWellFormed) :
    ∀ {r : LoopRef}, r < nest.size → nest.Ancestor 0 r := by
  intro r; induction r using Nat.strong_induction_on with
  | ind r ih =>
    intro hr; by_cases hr0 : r = 0
    · subst hr0; exact .refl 0
    · have hParLt := LoopNest.parentOf_lt hwf hr0 hr
      exact .step hr0 (ih _ hParLt (Nat.lt_trans hParLt hr))

/-- Helper: in any list with `(xs.filterMap f).Nodup`, two indices mapping to `some w` are equal. -/
theorem nodup_filterMap_idx_eq {α β : Type _} {f : α → Option β} {w : β} :
    ∀ (xs : List α), (xs.filterMap f).Nodup →
      ∀ (i j : Nat) (hi : i < xs.length) (hj : j < xs.length),
        f xs[i] = some w → f xs[j] = some w → i = j
  | [], _, _, _, hi, _, _, _ => absurd hi (Nat.not_lt_zero _)
  | x :: rest, hnd, i, j, hi, hj, hxi, hxj => by
    cases hx : f x with
    | none =>
      rw [List.filterMap_cons_none hx] at hnd
      cases i with
      | zero => simp [hx] at hxi
      | succ i' =>
        cases j with
        | zero => simp [hx] at hxj
        | succ j' => exact congrArg Nat.succ (nodup_filterMap_idx_eq rest hnd i' j' (by simpa using hi) (by simpa using hj) hxi hxj)
    | some y =>
      rw [List.filterMap_cons_some hx, List.nodup_cons] at hnd
      cases i with
      | zero =>
        cases j with
        | zero => rfl
        | succ j' =>
          simp only [List.getElem_cons_zero] at hxi; rw [hx, Option.some.injEq] at hxi; subst y
          have hj' : j' < rest.length := by simpa using hj
          exact False.elim (hnd.1 (List.mem_filterMap.mpr ⟨rest[j'], List.getElem_mem hj', hxj⟩))
      | succ i' =>
        cases j with
        | zero =>
          simp only [List.getElem_cons_zero] at hxj; rw [hx, Option.some.injEq] at hxj; subst y
          have hi' : i' < rest.length := by simpa using hi
          exact False.elim (hnd.1 (List.mem_filterMap.mpr ⟨rest[i'], List.getElem_mem hi', hxi⟩))
        | succ j' => exact congrArg Nat.succ (nodup_filterMap_idx_eq rest hnd.2 i' j' (by simpa using hi) (by simpa using hj) hxi hxj)

/-- Ghost scalar environment invariant at scope `rCur` (descendant of parallel loop `rRoot`):
    `envRaw` holds all scope/ancestor/hoisted scalar values and agrees with `env` via `ValRelOpt φ`
    on every variable accepted by mention predicate `M`. -/
structure ScopeScalarEnvOk (ctx : SimCtx) (φ : AllocId → Option AllocId)
    (rRoot : LoopRef) (envRawRoot : Env) (rCur : LoopRef)
    (env envRaw : Env) (M : Var → Bool) : Prop where
  hrCur : rCur < ctx.spec.loops.size
  hAncRoot : ctx.spec.loops.Ancestor rRoot rCur
  hFoldInt : FoldIntEnv ctx.fp rCur envRaw
  hAg0 : ∀ v, OkVarAtScope ctx.spec ctx.ap.resolved ctx.ap.sanitizer 0 v → envRaw v = ctx.sanEnv v
  hAncLV : AncLoopEnvOk ctx.spec ctx.fp ctx.opEnv.exprFns rCur envRaw
  hHoist : ∀ p ∈ ctx.ap.hoistedScalars,
    ∃ val : Int, evalPureInt ctx.opEnv.exprFns ctx.sanEnv p.2 = .ok val ∧ envRaw p.1 = some (.int val)
  hAgRoot : ∀ v, OkVarAtFoldScope ctx.fp rRoot v → envRaw v = envRawRoot v
  hValAg : ∀ v, M v = true → OkVarAtFoldScope ctx.fp rCur v → ValRelOpt φ (env v) (envRaw v)
  hHoistAg : ∀ p ∈ ctx.ap.hoistedScalars, M p.1 = true →
    ∀ n : Int, envRaw p.1 = some (.int n) → env p.1 = some (.int n)

theorem ScopeScalarEnvOk.mono {ctx : SimCtx} {φ : AllocId → Option AllocId}
    {rRoot rCur : LoopRef} {envRawRoot env envRaw : Env} {M M' : Var → Bool}
    (h : ScopeScalarEnvOk ctx φ rRoot envRawRoot rCur env envRaw M)
    (hSub : ∀ v, M' v = true → M v = true) :
    ScopeScalarEnvOk ctx φ rRoot envRawRoot rCur env envRaw M' where
  hrCur := h.hrCur
  hAncRoot := h.hAncRoot
  hFoldInt := h.hFoldInt
  hAg0 := h.hAg0
  hAncLV := h.hAncLV
  hHoist := h.hHoist
  hAgRoot := h.hAgRoot
  hValAg v hM' hOk := h.hValAg v (hSub v hM') hOk
  hHoistAg p hp hM' n hR := h.hHoistAg p hp (hSub p.1 hM') n hR

theorem ScopeScalarEnvOk.set_env_disj {ctx : SimCtx} {φ : AllocId → Option AllocId}
    {rRoot rCur : LoopRef} {envRawRoot env envRaw : Env} {M : Var → Bool}
    (h : ScopeScalarEnvOk ctx φ rRoot envRawRoot rCur env envRaw M)
    {w : Var} (val : RuntimeVal)
    (hNotOk : ∀ v, OkVarAtFoldScope ctx.fp rCur v → v ≠ w)
    (hNotHoist : ∀ p ∈ ctx.ap.hoistedScalars, p.1 ≠ w) :
    ScopeScalarEnvOk ctx φ rRoot envRawRoot rCur (env.set w val) envRaw M where
  hrCur := h.hrCur
  hAncRoot := h.hAncRoot
  hFoldInt := h.hFoldInt
  hAg0 := h.hAg0
  hAncLV := h.hAncLV
  hHoist := h.hHoist
  hAgRoot := h.hAgRoot
  hValAg v hM hOk := by rw [Env.set_ne env val (hNotOk v hOk)]; exact h.hValAg v hM hOk
  hHoistAg p hp hM n hR := by rw [Env.set_ne env val (hNotHoist p hp)]; exact h.hHoistAg p hp hM n hR

theorem ScopeScalarEnvOk.evalInt_to_raw {ctx : SimCtx} {φ : AllocId → Option AllocId}
    {rRoot rCur : LoopRef} {envRawRoot env envRaw : Env} {M : Var → Bool}
    (h : ScopeScalarEnvOk ctx φ rRoot envRawRoot rCur env envRaw M)
    {td : TaskId → Bool} {st st' : RuntimeState} {e : Expr} {n : Int}
    (hSafe : ExprSafe (OkVarAtFoldScope ctx.fp rCur) e)
    (hM : ∀ v, exprMentionsVar v e = true → M v = true)
    (hEv : evalIntExpr ctx.opEnv.exprFns td env st e = .ok (n, st')) :
    st' = st ∧ evalPureInt ctx.opEnv.exprFns envRaw e = .ok n :=
  evalIntExpr_of_valRelOpt hSafe.1 (fun v hv => h.hValAg v (hM v hv) (hSafe.2.2 v hv)) hEv

theorem ScopeScalarEnvOk.evalInterval_to_raw {ctx : SimCtx} {φ : AllocId → Option AllocId}
    {rRoot rCur : LoopRef} {envRawRoot env envRaw : Env} {M : Var → Bool}
    (h : ScopeScalarEnvOk ctx φ rRoot envRawRoot rCur env envRaw M)
    {td : TaskId → Bool} {st st' : RuntimeState} {iv : IntervalExpr} {cIv : Interval}
    (hSafe : IntervalSafe (OkVarAtFoldScope ctx.fp rCur) iv)
    (hM : ∀ v, intervalMentionsVar v iv = true → M v = true)
    (hEv : evalIntervalExpr ctx.opEnv.exprFns td env st iv = .ok (cIv, st')) :
    st' = st ∧ evalPureInterval ctx.opEnv.exprFns envRaw iv = .ok (some cIv.min, some cIv.max) := by
  have hSafeT : IntervalSafe (fun _ => True) iv :=
    ⟨fun e he => ⟨(hSafe.1 e he).1, (hSafe.1 e he).2.1, fun _ _ => trivial⟩,
     fun e he => ⟨(hSafe.2 e he).1, (hSafe.2 e he).2.1, fun _ _ => trivial⟩⟩
  refine evalIntervalExpr_of_valRelOpt hSafeT (fun v hv => h.hValAg v (hM v hv) ?_) hEv
  rcases iv with ⟨lo?, hi?⟩; simp only [intervalMentionsVar, Bool.or_eq_true] at hv
  rcases hv with h1 | h2
  · cases lo? with | none => simp at h1 | some e => exact (hSafe.1 e rfl).2.2 v h1
  · cases hi? with | none => simp at h2 | some e => exact (hSafe.2 e rfl).2.2 v h2

theorem ScopeScalarEnvOk.evalOptIntervalList_to_raw {ctx : SimCtx} {φ : AllocId → Option AllocId}
    {rRoot rCur : LoopRef} {envRawRoot env envRaw : Env} {M : Var → Bool}
    (h : ScopeScalarEnvOk ctx φ rRoot envRawRoot rCur env envRaw M)
    {td : TaskId → Bool} {st st' : RuntimeState} {box : BoxExpr} {eBox : List (Option Int × Option Int)}
    (hSafe : BoxSafe (OkVarAtFoldScope ctx.fp rCur) box)
    (hM : ∀ v, box.any (intervalMentionsVar v) = true → M v = true)
    (hEv : evalOptIntervalList ctx.opEnv.exprFns td env st box = .ok (eBox, st')) :
    st' = st ∧ evalPureBox ctx.opEnv.exprFns envRaw box = .ok eBox := by
  refine evalOptIntervalList_of_valRelOpt (boxSafe_true_of_foldScope hSafe) (fun v hv => h.hValAg v (hM v hv) ?_) hEv
  obtain ⟨iv, hiv, hIvM⟩ := List.any_eq_true.mp hv
  have hI := hSafe iv hiv; rcases iv with ⟨lo?, hi?⟩; simp only [intervalMentionsVar, Bool.or_eq_true] at hIvM
  rcases hIvM with h1 | h2
  · cases lo? with | none => simp at h1 | some e => exact (hI.1 e rfl).2.2 v h1
  · cases hi? with | none => simp at h2 | some e => exact (hI.2 e rfl).2.2 v h2

theorem ScopeScalarEnvOk.evalExpr_to_raw {ctx : SimCtx} {φ : AllocId → Option AllocId}
    {rRoot rCur : LoopRef} {envRawRoot env envRaw : Env} {M : Var → Bool}
    (h : ScopeScalarEnvOk ctx φ rRoot envRawRoot rCur env envRaw M)
    {td : TaskId → Bool} {st st' : RuntimeState} {e : Expr} {rv : RuntimeVal}
    (hSafe : ExprSafe (OkVarAtFoldScope ctx.fp rCur) e)
    (hM : ∀ v, exprMentionsVar v e = true → M v = true)
    (hEv : evalExpr ctx.opEnv.exprFns td env st e = .ok (rv, st')) :
    st' = st ∧ ∃ rvRaw, ValRel φ rv rvRaw ∧ evalPureExpr ctx.opEnv.exprFns envRaw e = .ok rvRaw :=
  evalExpr_of_valRelOpt hSafe.1 (fun v hv => h.hValAg v (hM v hv) (hSafe.2.2 v hv)) hEv

private theorem origMinVar_not_okVar_parent {ctx : SimCtx} {c : LoopRef} {sfiC : ScopeFoldInfo}
    {mv : Var} (hc1 : 1 ≤ c) (hcLt : c < ctx.spec.loops.size)
    (hSfiC : ctx.fp.findScopeFold? c = some sfiC) (hMv : sfiC.origMinVar? = some mv) :
    (∀ v, OkVarAtFoldScope ctx.fp (ctx.spec.loops.parentOf c) v → v ≠ mv) ∧
    (∀ p ∈ ctx.ap.hoistedScalars, p.1 ≠ mv) := by
  have hv := ctx.ha.resolved_valid
  have hParLt := LoopNest.parentOf_lt hv.tree_wf (Nat.ne_of_gt hc1) hcLt
  obtain ⟨hGeAp, _⟩ := ctx.hf.origMinVars_range sfiC (List.mem_of_find?_eq_some hSfiC) mv hMv
  change ctx.ap.nextVarId ≤ mv.id at hGeAp
  have hSanLe := ctx.ha.san_next_le
  refine ⟨fun v hvOk hEq => ?_, fun p hp hEq => ?_⟩
  · subst hEq
    rcases hvOk with hBase | ⟨a, sfiA, mv', ha1, haAnc, hFindA, hOmvA, hEqV⟩
    · have : v.id < ctx.ap.sanitizer.nextVarId := hBase.1; omega
    · have haAnc' : ctx.spec.loops.Ancestor a (ctx.spec.loops.parentOf c) := ctx.ha.spec_eq ▸ haAnc
      have hParLe : a ≤ ctx.spec.loops.parentOf c := LoopNest.Ancestor_le hv.tree_wf (Nat.lt_trans hParLt hcLt) haAnc'
      have hNeAC : a ≠ c := Nat.ne_of_lt (Nat.lt_of_le_of_lt hParLe hParLt)
      have hSfiNe : sfiA ≠ sfiC := fun h => by
        have h1 := (ctx.hf.scopeFoldValid ha1 (Nat.lt_of_le_of_lt hParLe (Nat.lt_trans hParLt hcLt)) hFindA).ref_eq
        have h2 := (ctx.hf.scopeFoldValid hc1 hcLt hSfiC).ref_eq
        rw [h] at h1; exact hNeAC (h1.symm.trans h2)
      obtain ⟨iA, hiA, hgA⟩ := List.getElem_of_mem (List.mem_of_find?_eq_some hFindA)
      obtain ⟨iC, hiC, hgC⟩ := List.getElem_of_mem (List.mem_of_find?_eq_some hSfiC)
      have hEqIdx := nodup_filterMap_idx_eq ctx.fp.scopeFolds ctx.hf.origMinVars_nodup iA iC hiA hiC
        (by rw [hgA, hOmvA, ← hEqV]) (by rw [hgC, hMv])
      subst hEqIdx; exact hSfiNe (hgA.symm.trans hgC)
  · have := (ctx.ha.hoisted_ids_range p hp).2.1; rw [hEq] at this; omega

private theorem okVar_of_arg {ctx : SimCtx} {r : LoopRef} (hr : r < ctx.spec.loops.size)
    {v : Var} (hvA : v ∈ ctx.spec.args) : OkVarAtFoldScope ctx.fp r v := by
  have hv := ctx.ha.resolved_valid
  refine .inl (okVarAtScope_mono (ctx.ha.spec_eq.symm ▸ loopNest_ancestor_zero hv.tree_wf hr) ?_)
  have h1 : v.id < ctx.ap.resolved.baseVarId := by rw [hv.baseVarId_eq]; have := mem_args_le_specMaxVarId hvA; omega
  have h2 : ctx.ap.resolved.baseVarId ≤ ctx.ap.resolved.nextVarId := by
    rw [hv.baseVarId_eq, hv.nextVarId_eq]; unfold LoopNest.size; omega
  have h3 := ctx.ha.san_init; have h4 := ctx.ha.san_wf.init_le
  exact ⟨by change v.id < ctx.ap.sanitizer.nextVarId; omega,
    fun hm => by obtain ⟨b, hb, rfl⟩ := List.mem_map.mp hm; exact (hv.buffers_disjoint_args_lets b (ctx.ha.spec_eq ▸ hb)).1 hvA,
    .inl h1⟩

private theorem okVar_of_repl {ctx : SimCtx} {r : LoopRef} (hr : r < ctx.spec.loops.size)
    {p : Var × Expr} (hp : p ∈ ctx.ap.sanitizer.replacements) : OkVarAtFoldScope ctx.fp r p.1 := by
  have hv := ctx.ha.resolved_valid
  refine .inl (okVarAtScope_mono (ctx.ha.spec_eq.symm ▸ loopNest_ancestor_zero hv.tree_wf hr) ?_)
  exact okVarAtScope_of_sanitized ctx.ha.san_wf ctx.ha.san_init (ctx.ha.san_wf.repl_bounds p hp).2.1
    (fun hm => by
      obtain ⟨b, hb, hEq⟩ := List.mem_map.mp hm
      have := (mem_buffers_sym_lt_nextVarId hv (ctx.ha.spec_eq ▸ hb)).2
      have := ctx.ha.san_init; have := (ctx.ha.san_wf.repl_bounds p hp).1
      rw [← hEq] at this; omega)
    (.inr ⟨p.2, hp⟩)

private theorem okVar_of_ancLoopVar {ctx : SimCtx} {r a : LoopRef} (hr : r < ctx.spec.loops.size)
    (ha1 : 1 ≤ a) (hAnc : ctx.spec.loops.Ancestor a r) :
    OkVarAtFoldScope ctx.fp r (ctx.ap.resolved.loopVar a) := by
  have hv := ctx.ha.resolved_valid
  have haLt := LoopNest.Ancestor_lt_size hv.tree_wf hr hAnc
  have hFr := resolved_loopVars_fresh hv ha1 haLt
  have h3 := ctx.ha.san_init; have h4 := ctx.ha.san_wf.init_le
  exact .inl ⟨by change (ctx.ap.resolved.loopVar a).id < ctx.ap.sanitizer.nextVarId; omega,
    fun hm => by
      obtain ⟨b, hb, hEq⟩ := List.mem_map.mp hm
      have := (mem_buffers_sym_lt_nextVarId hv (ctx.ha.spec_eq ▸ hb)).1
      rw [hEq] at this; omega,
    .inr (.inl ⟨a, ha1, ctx.ha.spec_eq.symm ▸ haLt, ctx.ha.spec_eq.symm ▸ hAnc, rfl⟩)⟩

/-- Bind a child loop's `origMinVar` in both `env` and `envRaw` while remaining at parent scope `rCur`. -/
theorem ScopeScalarEnvOk.bind_origMinVar {ctx : SimCtx} {φ : AllocId → Option AllocId}
    {rRoot rCur c : LoopRef} {sfiC : ScopeFoldInfo} {mv : Var}
    {envRawRoot env envRaw : Env} {M : Var → Bool} {val valRaw : RuntimeVal}
    (h : ScopeScalarEnvOk ctx φ rRoot envRawRoot rCur env envRaw M)
    (hc1 : 1 ≤ c) (hcLt : c < ctx.spec.loops.size) (hPar : ctx.spec.loops.parentOf c = rCur)
    (hSfiC : ctx.fp.findScopeFold? c = some sfiC) (hMv : sfiC.origMinVar? = some mv)
    (_hVR : ValRel φ val valRaw) :
    ScopeScalarEnvOk ctx φ rRoot envRawRoot rCur (env.set mv val) (envRaw.set mv valRaw) M := by
  have hv := ctx.ha.resolved_valid
  obtain ⟨hNotOk, hNotHoist⟩ := origMinVar_not_okVar_parent hc1 hcLt hSfiC hMv
  rw [hPar] at hNotOk
  have hAgOk : ∀ v, OkVarAtFoldScope ctx.fp rCur v → (envRaw.set mv valRaw) v = envRaw v :=
    fun v hvOk => Env.set_ne envRaw valRaw (hNotOk v hvOk)
  have hNe0 : ∀ v, OkVarAtScope ctx.spec ctx.ap.resolved ctx.ap.sanitizer 0 v → v ≠ mv := fun v hv0 =>
    hNotOk v (.inl (okVarAtScope_mono (ctx.ha.spec_eq.symm ▸ loopNest_ancestor_zero hv.tree_wf h.hrCur) (ctx.ha.spec_eq.symm ▸ hv0)))
  refine
    { hrCur := h.hrCur, hAncRoot := h.hAncRoot
      hFoldInt := ⟨fun v hvA hnl => by rw [hAgOk v (okVar_of_arg h.hrCur (ctx.ha.spec_eq ▸ hvA))]; exact h.hFoldInt.1 v hvA hnl,
        fun p hp => by rw [hAgOk p.1 (okVar_of_repl h.hrCur hp)]; exact h.hFoldInt.2.1 p hp,
        fun a ha1 hAnc => by rw [hAgOk _ (okVar_of_ancLoopVar h.hrCur ha1 (ctx.ha.spec_eq ▸ hAnc))]; exact h.hFoldInt.2.2.1 a ha1 hAnc,
        fun a sfiA mvA ha1 hAnc hFA hOA => by rw [hAgOk mvA (.inr ⟨a, sfiA, mvA, ha1, hAnc, hFA, hOA, rfl⟩)]; exact h.hFoldInt.2.2.2 a sfiA mvA ha1 hAnc hFA hOA⟩
      hAg0 := fun v hv0 => (Env.set_ne envRaw valRaw (hNe0 v hv0)).trans (h.hAg0 v hv0)
      hAncLV := fun a ha1 hAnc => by
        have haLt := LoopNest.Ancestor_lt_size hv.tree_wf h.hrCur hAnc
        obtain ⟨hLv, hStp, hLB⟩ := h.hAncLV a ha1 hAnc
        refine ⟨by rw [hAgOk _ (okVar_of_ancLoopVar h.hrCur ha1 hAnc)]; exact hLv, fun sa hsa => ?_, fun sfiA hsfiA => ?_⟩
        · obtain ⟨stp, hEv, hPos⟩ := hStp sa hsa
          obtain ⟨_, _, hScV⟩ := ctx.ha.scopeValid_of_find ha1 haLt hsa
          have hSafe : ExprSafe (OkVarAtFoldScope ctx.fp rCur) sa.step :=
            exprSafe_mono (fun _ hv0 => Or.inl (okVarAtScope_mono (ctx.ha.spec_eq.symm ▸ loopNest_ancestor_zero hv.tree_wf h.hrCur) (ctx.ha.spec_eq.symm ▸ hv0))) hScV.step_safe
          exact ⟨stp, (evalPureInt_agreeOn_foldScope hSafe hAgOk).trans hEv, hPos⟩
        · obtain ⟨lo, hi, hEv, hMvA⟩ := hLB sfiA hsfiA
          have hSFV := ctx.hf.scopeFoldValid ha1 haLt hsfiA
          have hParAnc : ctx.spec.loops.Ancestor (ctx.spec.loops.parentOf a) rCur := .trans (.step (Nat.ne_of_gt ha1) (.refl _)) hAnc
          have hSafe : IntervalSafe (OkVarAtFoldScope ctx.fp rCur) sfiA.loopBounds :=
            ⟨fun e he => exprSafe_mono (fun _ hv' => okVarAtFoldScope_mono ctx.ha.spec_eq hParAnc hv') (hSFV.loopBounds_safe.1 e he),
             fun e he => exprSafe_mono (fun _ hv' => okVarAtFoldScope_mono ctx.ha.spec_eq hParAnc hv') (hSFV.loopBounds_safe.2 e he)⟩
          exact ⟨lo, hi, (evalPureInterval_agreeOn_foldScope hSafe hAgOk).trans hEv, fun mvA hOA =>
            (hAgOk mvA (.inr ⟨a, sfiA, mvA, ha1, ctx.ha.spec_eq.symm ▸ hAnc, hsfiA, hOA, rfl⟩)).trans (hMvA mvA hOA)⟩
      hHoist := fun p hp => let ⟨val, h1, h2⟩ := h.hHoist p hp; ⟨val, h1, by rw [Env.set_ne envRaw valRaw (hNotHoist p hp)]; exact h2⟩
      hAgRoot := fun v hvR => (hAgOk v (okVarAtFoldScope_mono ctx.ha.spec_eq h.hAncRoot hvR)).trans (h.hAgRoot v hvR)
      hValAg := fun v hM hvOk => by rw [Env.set_ne env val (hNotOk v hvOk), Env.set_ne envRaw valRaw (hNotOk v hvOk)]; exact h.hValAg v hM hvOk
      hHoistAg := fun p hp hM n hR => by
        rw [Env.set_ne envRaw valRaw (hNotHoist p hp)] at hR
        rw [Env.set_ne env val (hNotHoist p hp)]; exact h.hHoistAg p hp hM n hR }

/-- Enter a child loop `c` (`parentOf c = rCur`) binding `saC.loopVar` to `.int iterVal` in both
    `env` and `envRaw`. -/
theorem ScopeScalarEnvOk.enter_child {ctx : SimCtx} {φ : AllocId → Option AllocId}
    {rRoot rCur c : LoopRef} {saC : ScopeAnalysis} {sfiC : ScopeFoldInfo}
    {envRawRoot env envRaw : Env} {M MBody : Var → Bool} {stepVal lbLo lbHi iterVal : Int}
    (h : ScopeScalarEnvOk ctx φ rRoot envRawRoot rCur env envRaw M)
    (hc1 : 1 ≤ c) (hcLt : c < ctx.spec.loops.size) (hPar : ctx.spec.loops.parentOf c = rCur)
    (hSaC : ctx.ap.findScope? c = some saC) (hSfiC : ctx.fp.findScopeFold? c = some sfiC)
    (hStep : evalPureInt ctx.opEnv.exprFns envRaw saC.step = .ok stepVal) (hStepPos : 0 < stepVal)
    (hLB : evalPureInterval ctx.opEnv.exprFns envRaw sfiC.loopBounds = .ok (some lbLo, some lbHi))
    (hOmv : ∀ mv, sfiC.origMinVar? = some mv → (MBody mv = true → env mv = some (.int lbLo)) ∧ envRaw mv = some (.int lbLo))
    (hSub : ∀ v, MBody v = true → M v = true) :
    ScopeScalarEnvOk ctx φ rRoot envRawRoot c (env.set saC.loopVar (.int iterVal)) (envRaw.set saC.loopVar (.int iterVal)) MBody := by
  have hv := ctx.ha.resolved_valid
  obtain ⟨_, _, hScV⟩ := ctx.ha.scopeValid_of_find hc1 hcLt hSaC
  have hLvEq : saC.loopVar = ctx.ap.resolved.loopVar c := hScV.loopVar_eq
  have hParLt := LoopNest.parentOf_lt hv.tree_wf (Nat.ne_of_gt hc1) hcLt
  have hAncParC : ctx.spec.loops.Ancestor rCur c := hPar ▸ .step (Nat.ne_of_gt hc1) (.refl _)
  have hNotOkPar : ∀ v, OkVarAtFoldScope ctx.fp rCur v → v ≠ saC.loopVar := fun v hvOk hEq => by
    subst hEq; rw [hLvEq] at hvOk
    have hFr := resolved_loopVars_fresh hv hc1 hcLt
    rcases hvOk with hBase | ⟨a, sfiA, mv, _, _, hFA, hOA, hEqV⟩
    · rcases hBase.2.2 with h1 | ⟨anc, ha1, haLt, haAnc, hEqL⟩ | h3
      · dsimp only [SimCtx.ap, SimCtx.fp] at *; omega
      · have hEqA := resolved_loopVars_inj hv hcLt (ctx.ha.spec_eq ▸ haLt) hEqL
        subst hEqA; rw [hPar] at hParLt
        exact Nat.not_lt_of_le (LoopNest.Ancestor_le hv.tree_wf h.hrCur (ctx.ha.spec_eq ▸ haAnc)) hParLt
      · dsimp only [SimCtx.ap, SimCtx.fp] at *; omega
    · have hGe := (ctx.hf.origMinVars_range sfiA (List.mem_of_find?_eq_some hFA) mv hOA).1
      have h1 := ctx.ha.san_init; have h2 := ctx.ha.san_wf.init_le; have h3 := ctx.ha.san_next_le
      rw [← hEqV] at hGe; dsimp only [SimCtx.ap, SimCtx.fp] at *; omega
  have hNotHoist : ∀ p ∈ ctx.ap.hoistedScalars, p.1 ≠ saC.loopVar := fun p hp hEq => by
    have h1 := (ctx.ha.hoisted_ids_range p hp).1; have h2 := (resolved_loopVars_fresh hv hc1 hcLt).2
    have h3 := ctx.ha.san_init; have h4 := ctx.ha.san_wf.init_le; rw [hEq, hLvEq] at h1; omega
  have hAgPar : ∀ v, OkVarAtFoldScope ctx.fp rCur v → (envRaw.set saC.loopVar (.int iterVal)) v = envRaw v :=
    fun v hvOk => Env.set_ne envRaw _ (hNotOkPar v hvOk)
  have hAncC_cases : ∀ a, ctx.spec.loops.Ancestor a c → a = c ∨ ctx.spec.loops.Ancestor a rCur := fun a hA => by
    by_cases hEq : a = c
    · exact .inl hEq
    · exact .inr (hPar ▸ (LoopNest.Ancestor_parentOf_of_ne hEq hA).2)
  have hNeMvLv : ∀ mv, sfiC.origMinVar? = some mv → mv ≠ saC.loopVar := fun mv hOA hEq => by
    have hGe := (ctx.hf.origMinVars_range sfiC (List.mem_of_find?_eq_some hSfiC) mv hOA).1
    have hFr := (resolved_loopVars_fresh hv hc1 hcLt).2
    have h1 := ctx.ha.san_init; have h2 := ctx.ha.san_wf.init_le; have h3 := ctx.ha.san_next_le
    rw [hEq, hLvEq] at hGe; dsimp only [SimCtx.ap, SimCtx.fp] at *; omega
  refine
    { hrCur := hcLt, hAncRoot := .trans h.hAncRoot hAncParC
      hFoldInt := ?_, hAg0 := fun v hv0 => (hAgPar v (.inl (okVarAtScope_mono (ctx.ha.spec_eq.symm ▸ loopNest_ancestor_zero hv.tree_wf h.hrCur) (ctx.ha.spec_eq.symm ▸ hv0)))).trans (h.hAg0 v hv0)
      hAncLV := ?_
      hHoist := fun p hp => let ⟨val, h1, h2⟩ := h.hHoist p hp; ⟨val, h1, by rw [Env.set_ne envRaw _ (hNotHoist p hp)]; exact h2⟩
      hAgRoot := fun v hvR => (hAgPar v (okVarAtFoldScope_mono ctx.ha.spec_eq h.hAncRoot hvR)).trans (h.hAgRoot v hvR)
      hValAg := fun v hM hvOk => ?_
      hHoistAg := fun p hp hM n hR => by
        rw [Env.set_ne envRaw _ (hNotHoist p hp)] at hR
        rw [Env.set_ne env _ (hNotHoist p hp)]; exact h.hHoistAg p hp (hSub p.1 hM) n hR }
  · refine ⟨fun v hvA hnl => by rw [hAgPar v (okVar_of_arg h.hrCur (ctx.ha.spec_eq ▸ hvA))]; exact h.hFoldInt.1 v hvA hnl,
      fun p hp => by rw [hAgPar p.1 (okVar_of_repl h.hrCur hp)]; exact h.hFoldInt.2.1 p hp,
      fun a ha1 hAnc => ?_, fun a sfiA mvA ha1 hAnc hFA hOA => ?_⟩
    · rcases hAncC_cases a (ctx.ha.spec_eq ▸ hAnc) with rfl | hAncP
      · exact ⟨iterVal, by rw [← hLvEq, Env.set_same]⟩
      · rw [hAgPar _ (okVar_of_ancLoopVar h.hrCur ha1 hAncP)]; exact h.hFoldInt.2.2.1 a ha1 (ctx.ha.spec_eq.symm ▸ hAncP)
    · rcases hAncC_cases a (ctx.ha.spec_eq ▸ hAnc) with rfl | hAncP
      · rw [hSfiC, Option.some.injEq] at hFA; subst sfiA
        exact ⟨lbLo, by rw [Env.set_ne envRaw _ (hNeMvLv mvA hOA)]; exact (hOmv mvA hOA).2⟩
      · rw [hAgPar mvA (.inr ⟨a, sfiA, mvA, ha1, ctx.ha.spec_eq.symm ▸ hAncP, hFA, hOA, rfl⟩)]
        exact h.hFoldInt.2.2.2 a sfiA mvA ha1 (ctx.ha.spec_eq.symm ▸ hAncP) hFA hOA
  · intro a ha1 hAnc
    rcases hAncC_cases a hAnc with rfl | hAncP
    · refine ⟨⟨iterVal, by rw [← hLvEq, Env.set_same]⟩, fun sa hsa => ?_, fun sfiA hsfiA => ?_⟩
      · rw [hSaC, Option.some.injEq] at hsa; subst sa
        have hStpS : ExprSafe (OkVarAtFoldScope ctx.fp rCur) saC.step :=
          exprSafe_mono (fun _ hv0 => Or.inl (okVarAtScope_mono (ctx.ha.spec_eq.symm ▸ loopNest_ancestor_zero hv.tree_wf h.hrCur) (ctx.ha.spec_eq.symm ▸ hv0))) hScV.step_safe
        exact ⟨stepVal, (evalPureInt_agreeOn_foldScope hStpS hAgPar).trans hStep, hStepPos⟩
      · rw [hSfiC, Option.some.injEq] at hsfiA; subst sfiA
        have hSFV := ctx.hf.scopeFoldValid hc1 hcLt hSfiC
        have hLBS := hPar ▸ hSFV.loopBounds_safe
        refine ⟨lbLo, lbHi, (evalPureInterval_agreeOn_foldScope hLBS hAgPar).trans hLB, fun mvA hOA => ?_⟩
        rw [Env.set_ne envRaw _ (hNeMvLv mvA hOA)]; exact (hOmv mvA hOA).2
    · have haLt := LoopNest.Ancestor_lt_size hv.tree_wf h.hrCur hAncP
      obtain ⟨hLv, hStp, hLB'⟩ := h.hAncLV a ha1 hAncP
      refine ⟨by rw [hAgPar _ (okVar_of_ancLoopVar h.hrCur ha1 hAncP)]; exact hLv, fun sa hsa => ?_, fun sfiA hsfiA => ?_⟩
      · obtain ⟨stp, hEv, hPos⟩ := hStp sa hsa
        obtain ⟨_, _, hScA⟩ := ctx.ha.scopeValid_of_find ha1 haLt hsa
        have hStpS : ExprSafe (OkVarAtFoldScope ctx.fp rCur) sa.step :=
          exprSafe_mono (fun _ hv0 => Or.inl (okVarAtScope_mono (ctx.ha.spec_eq.symm ▸ loopNest_ancestor_zero hv.tree_wf h.hrCur) (ctx.ha.spec_eq.symm ▸ hv0))) hScA.step_safe
        exact ⟨stp, (evalPureInt_agreeOn_foldScope hStpS hAgPar).trans hEv, hPos⟩
      · obtain ⟨lo, hi, hEv, hMvA⟩ := hLB' sfiA hsfiA
        have hSFV := ctx.hf.scopeFoldValid ha1 haLt hsfiA
        have hParAnc : ctx.spec.loops.Ancestor (ctx.spec.loops.parentOf a) rCur := .trans (.step (Nat.ne_of_gt ha1) (.refl _)) hAncP
        have hLBS : IntervalSafe (OkVarAtFoldScope ctx.fp rCur) sfiA.loopBounds :=
          ⟨fun e he => exprSafe_mono (fun _ hv' => okVarAtFoldScope_mono ctx.ha.spec_eq hParAnc hv') (hSFV.loopBounds_safe.1 e he),
           fun e he => exprSafe_mono (fun _ hv' => okVarAtFoldScope_mono ctx.ha.spec_eq hParAnc hv') (hSFV.loopBounds_safe.2 e he)⟩
        exact ⟨lo, hi, (evalPureInterval_agreeOn_foldScope hLBS hAgPar).trans hEv, fun mvA hOA =>
          (hAgPar mvA (.inr ⟨a, sfiA, mvA, ha1, ctx.ha.spec_eq.symm ▸ hAncP, hsfiA, hOA, rfl⟩)).trans (hMvA mvA hOA)⟩
  · by_cases hEq : v = saC.loopVar
    · subst hEq; simp only [Env.set_same]; exact valRelOpt_int φ iterVal
    · rw [Env.set_ne env _ hEq, Env.set_ne envRaw _ hEq]
      rcases hvOk with hBase | ⟨a, sfiA, mvA, ha1, hAncA, hFA, hOA, rfl⟩
      · rcases hBase.2.2 with h1 | ⟨anc, ha1, haLt, haAnc, hEqL⟩ | h3
        · exact h.hValAg v (hSub v hM) (.inl ⟨hBase.1, hBase.2.1, .inl h1⟩)
        · rcases hAncC_cases anc (ctx.ha.spec_eq ▸ haAnc) with rfl | hAncP
          · exact absurd (hEqL.trans hLvEq.symm) hEq
          · exact h.hValAg v (hSub v hM) (.inl ⟨hBase.1, hBase.2.1, .inr (.inl ⟨anc, ha1, haLt, ctx.ha.spec_eq.symm ▸ hAncP, hEqL⟩)⟩)
        · exact h.hValAg v (hSub v hM) (.inl ⟨hBase.1, hBase.2.1, .inr (.inr h3)⟩)
      · rcases hAncC_cases a (ctx.ha.spec_eq ▸ hAncA) with rfl | hAncP
        · rw [hSfiC, Option.some.injEq] at hFA; subst sfiA
          obtain ⟨hE, hR⟩ := hOmv v hOA; rw [hE hM, hR]; exact valRelOpt_int φ lbLo
        · exact h.hValAg v (hSub v hM) (.inr ⟨a, sfiA, v, ha1, ctx.ha.spec_eq.symm ▸ hAncP, hFA, hOA, rfl⟩)

/-- Initialize `ScopeScalarEnvOk` at the parallel loop root `pm.r` for worker iteration `iterVal`. -/
theorem ScopeScalarEnvOk.of_enter {ctx : SimCtx} {sym : Var} {mwE : Expr} {bounds : IntervalExpr}
    {stepE? : Option Expr} {bodyOpt : Stmt} {envPre : Env} {stPre : RuntimeState}
    (pm : PrefixLoopMatch ctx sym mwE bounds stepE? bodyOpt envPre stPre)
    {iv : Interval} {stepVal iterVal : Int}
    (hLB : evalPureInterval ctx.opEnv.exprFns pm.loopEnvRaw pm.sfi.loopBounds = .ok (some iv.min, some iv.max))
    (hStep : evalPureInt ctx.opEnv.exprFns pm.loopEnvRaw pm.sa.step = .ok stepVal) :
    let envW := envPre.set sym (.int iterVal)
    let envRawW := pm.loopEnvRaw.set sym (.int iterVal)
    ScopeScalarEnvOk ctx pm.φ pm.r envRawW pm.r envW envRawW (stmtMentionsVar · pm.s1Body) := by
  have hv := ctx.ha.resolved_valid
  obtain ⟨hSimPar, hOmvRaw⟩ := pm.hInvLoopOfLB iv hLB
  have hStepPos := pm.hStepPos stepVal hStep
  have hParLt := LoopNest.parentOf_lt hv.tree_wf (Nat.ne_of_gt pm.hr1) pm.hrLt
  have hParSc : ScopeScalarEnvOk ctx pm.φ (ctx.spec.loops.parentOf pm.r) pm.loopEnvRaw
      (ctx.spec.loops.parentOf pm.r) envPre pm.loopEnvRaw
      (stmtMentionsVar · (.loop sym mwE bounds stepE? pm.s1Body)) :=
    { hrCur := Nat.lt_trans hParLt pm.hrLt, hAncRoot := .refl _
      hFoldInt := hSimPar.foldIntEnv, hAg0 := hSimPar.hAg0, hAncLV := hSimPar.hAncLV
      hHoist := hSimPar.hHoist, hAgRoot := fun _ _ => rfl
      hValAg := fun v hM _ => pm.hOuterMap.val_rel v hM
      hHoistAg := fun p _ hM n hR => by
        have hVR := pm.hOuterMap.val_rel p.1 hM; rw [hR] at hVR
        cases hE : envPre p.1 with
        | none => rw [hE] at hVR; exact False.elim hVR
        | some r1 =>
          rw [hE] at hVR; dsimp only [ValRel] at hVR
          cases r1 with
          | int m => rw [hVR]
          | buf _ | ptr _ | task _ => exact False.elim hVR }
  have hOmvBoth : ∀ mv, pm.sfi.origMinVar? = some mv →
      (stmtMentionsVar mv pm.s1Body = true → envPre mv = some (.int iv.min)) ∧
      pm.loopEnvRaw mv = some (.int iv.min) := fun mv hmv => by
    have hR := hOmvRaw mv hmv
    refine ⟨fun hM => ?_, hR⟩
    have hVR := pm.hOuterMap.val_rel mv (by simp [stmtMentionsVar, hM])
    rw [hR] at hVR
    cases hE : envPre mv with
    | none => rw [hE] at hVR; exact False.elim hVR
    | some r1 =>
      rw [hE] at hVR; dsimp only [ValRel] at hVR
      cases r1 with
      | int m => rw [hVR]
      | buf _ | ptr _ | task _ => exact False.elim hVR
  have hSc := hParSc.enter_child (iterVal := iterVal) pm.hr1 pm.hrLt rfl pm.hFind pm.hSfi hStep hStepPos hLB hOmvBoth
    (fun v hv => by simp [stmtMentionsVar, hv])
  dsimp only; rw [← pm.hSymEq] at hSc
  exact { hSc with hAncRoot := .refl _, hAgRoot := fun _ _ => rfl }

end Slinky.Builder
