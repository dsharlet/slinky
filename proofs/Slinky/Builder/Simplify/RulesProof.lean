/-
Exact evaluation preservation (`simplifyExpr_evalExpr_eq`), purity preservation
(`simplifyExpr_isPure`), and `isSyncCheckExpr` preservation (`simplifyExpr_isSyncCheck`)
for the bottom-up expression and metadata simplifier (`Slinky/Builder/Simplify/Rules.lean`).
-/

module

public import Slinky.Builder.Simplify.RewriteProof
public import Slinky.Builder.InPlace.Defs

@[expose] public section

namespace Slinky.Builder

/-! ### Section 1: Single-Node Evaluation Preservation -/

private theorem simplifyBinOp_eval {te : TypeEnv} {env : Env} (hOk : IntBufEnvOk te env)
    (fnEnv : PureExprEnv) (td : TaskId → Bool) (st : RuntimeState) (op : BinOp) (a b : Expr) :
    evalExpr fnEnv td env st (simplifyBinOp te op a b) =
      evalExpr fnEnv td env st (.binOp op a b) := by
  unfold simplifyBinOp
  split
  · rename_i hT; simp only [Bool.and_eq_true] at hT
    have hRhs : evalExpr fnEnv td env st (.binOp op a b) =
        .ok (.int (evalIntBinOp op (evalTotalInt env a) (evalTotalInt env b)), st) :=
      evalExpr_eq_evalTotalInt hOk fnEnv td st (.binOp op a b) (by simp [isTotalIntExpr, hT.1, hT.2])
    rw [hRhs]
    cases op with
    | add =>
      obtain ⟨ht, hv⟩ := rewriteAdd_props hT.1 hT.2
      rw [evalExpr_eq_evalTotalInt hOk fnEnv td st _ ht, hv]; rfl
    | sub =>
      obtain ⟨ht, hv⟩ := rewriteSub_props hT.1 hT.2
      rw [evalExpr_eq_evalTotalInt hOk fnEnv td st _ ht, hv]; rfl
    | mul =>
      obtain ⟨ht, hv⟩ := rewriteMul_props hT.1 hT.2
      rw [evalExpr_eq_evalTotalInt hOk fnEnv td st _ ht, hv]; rfl
    | div =>
      obtain ⟨ht, hv⟩ := rewriteDiv_props hT.1 hT.2
      rw [evalExpr_eq_evalTotalInt hOk fnEnv td st _ ht, hv]; rfl
    | mod =>
      obtain ⟨ht, hv⟩ := rewriteMod_props hT.1 hT.2
      rw [evalExpr_eq_evalTotalInt hOk fnEnv td st _ ht, hv]; rfl
    | min =>
      obtain ⟨ht, hv⟩ := rewriteMin_props hT.1 hT.2
      rw [evalExpr_eq_evalTotalInt hOk fnEnv td st _ ht, hv]; rfl
    | max =>
      obtain ⟨ht, hv⟩ := rewriteMax_props hT.1 hT.2
      rw [evalExpr_eq_evalTotalInt hOk fnEnv td st _ ht, hv]; rfl
    | lt =>
      obtain ⟨ht, hv⟩ := rewriteLt_props hT.1 hT.2
      rw [evalExpr_eq_evalTotalInt hOk fnEnv td st _ ht, hv]; rfl
    | le =>
      obtain ⟨ht, hv⟩ := rewriteLe_props hT.1 hT.2
      rw [evalExpr_eq_evalTotalInt hOk fnEnv td st _ ht, hv]; rfl
    | eq =>
      obtain ⟨ht, hv⟩ := rewriteEq_props hT.1 hT.2
      rw [evalExpr_eq_evalTotalInt hOk fnEnv td st _ ht, hv]; rfl
    | ne =>
      obtain ⟨ht, hv⟩ := rewriteNe_props hT.1 hT.2
      rw [evalExpr_eq_evalTotalInt hOk fnEnv td st _ ht, hv]; rfl
    | and =>
      obtain ⟨ht, hv⟩ := rewriteAnd_props hT.1 hT.2
      rw [evalExpr_eq_evalTotalInt hOk fnEnv td st _ ht, hv]; rfl
    | or =>
      obtain ⟨ht, hv⟩ := rewriteOr_props hT.1 hT.2
      rw [evalExpr_eq_evalTotalInt hOk fnEnv td st _ ht, hv]; rfl
  · rfl

private theorem simplifyNot_eval {te : TypeEnv} {env : Env} (hOk : IntBufEnvOk te env)
    (fnEnv : PureExprEnv) (td : TaskId → Bool) (st : RuntimeState) (a : Expr) :
    evalExpr fnEnv td env st (simplifyNot te a) = evalExpr fnEnv td env st (.not a) := by
  unfold simplifyNot
  split
  · rename_i hT
    obtain ⟨ht, hv⟩ := rewriteNot_props hT
    rw [evalExpr_eq_evalTotalInt hOk fnEnv td st _ ht, hv,
        evalExpr_eq_evalTotalInt hOk fnEnv td st (.not a) hT]; rfl
  · rfl

private theorem simplifySelect_eval {te : TypeEnv} {env : Env} (hOk : IntBufEnvOk te env)
    (fnEnv : PureExprEnv) (td : TaskId → Bool) (st : RuntimeState) (c t f : Expr) :
    evalExpr fnEnv td env st (simplifySelect te c t f) =
      evalExpr fnEnv td env st (.select c t f) := by
  unfold simplifySelect
  split
  · rename_i hT; simp only [Bool.and_eq_true] at hT
    obtain ⟨ht, hv⟩ := rewriteSelect_props hT.1.1 hT.1.2 hT.2
    rw [evalExpr_eq_evalTotalInt hOk fnEnv td st _ ht, hv,
        evalExpr_eq_evalTotalInt hOk fnEnv td st (.select c t f)
          (by simp [isTotalIntExpr, hT.1.1, hT.1.2, hT.2])]; rfl
  · rfl

private theorem simplifyIntrinsic_eval {te : TypeEnv} {env : Env} (hOk : IntBufEnvOk te env)
    (fnEnv : PureExprEnv) (td : TaskId → Bool) (st : RuntimeState)
    (fn : Intrinsic) (args : List (Option Expr)) :
    evalExpr fnEnv td env st (simplifyIntrinsic te fn args) =
      evalExpr fnEnv td env st (.intrinsic fn args) := by
  unfold simplifyIntrinsic
  split
  · rename_i a
    split
    · rename_i hT
      obtain ⟨ht, hv⟩ := rewriteAbs_props hT
      rw [evalExpr_eq_evalTotalInt hOk fnEnv td st _ ht, hv,
          evalExpr_eq_evalTotalInt hOk fnEnv td st (.intrinsic .abs [some a]) hT]; rfl
    · rfl
  · rename_i a b
    split
    · rename_i hT; simp only [Bool.and_eq_true] at hT
      obtain ⟨ht, hv⟩ := rewriteAndThen_props hT.1 hT.2
      rw [evalExpr_eq_evalTotalInt hOk fnEnv td st _ ht, hv,
          evalExpr_eq_evalTotalInt hOk fnEnv td st (.intrinsic .andThen [some a, some b])
            (by simp [isTotalIntExpr, hT.1, hT.2])]; rfl
    · rfl
  · rename_i a b
    split
    · rename_i hT; simp only [Bool.and_eq_true] at hT
      obtain ⟨ht, hv⟩ := rewriteOrElse_props hT.1 hT.2
      rw [evalExpr_eq_evalTotalInt hOk fnEnv td st _ ht, hv,
          evalExpr_eq_evalTotalInt hOk fnEnv td st (.intrinsic .orElse [some a, some b])
            (by simp [isTotalIntExpr, hT.1, hT.2])]; rfl
    · rfl
  · rfl

private theorem intBufEnvOk_updateForLet {te : TypeEnv} {env : Env} (hOk : IntBufEnvOk te env)
    {fnEnv : PureExprEnv} {td : TaskId → Bool} {st st₁ : RuntimeState} {v : Var} {e : Expr} {val : RuntimeVal}
    (hEv : evalExpr fnEnv td env st e = .ok (val, st₁)) :
    IntBufEnvOk (updateTypeEnvForLet te v e) (env.set v val) := by
  unfold updateTypeEnvForLet
  split
  · rename_i hT
    have hE := evalExpr_eq_evalTotalInt hOk fnEnv td st e hT
    rw [hEv] at hE; injection hE with hP; injection hP with hV _
    subst hV; exact intBufEnvOk_bindInt hOk v _
  · split
    · simp [evalExpr] at hEv; rcases hEv with ⟨rfl, _⟩
      exact intBufEnvOk_bindBuf hOk v _
    · exact intBufEnvOk_bindUnknown hOk v val

/-! ### Section 2: Intrinsic Argument-List Congruence Helpers -/

private theorem evalShortCircuit_congr {fnEnv : PureExprEnv} {td : TaskId → Bool} {env : Env}
    {isAnd : Bool} {xs ys : List (Option Expr)} {st : RuntimeState}
    (hLen : xs.length = ys.length)
    (hElem : ∀ (i : Nat) (hx : i < xs.length) (hy : i < ys.length),
      match xs[i], ys[i] with
      | none, none => True
      | some a, some b => ∀ s, evalExpr fnEnv td env s a = evalExpr fnEnv td env s b
      | _, _ => False) :
    evalShortCircuit fnEnv td env st isAnd xs = evalShortCircuit fnEnv td env st isAnd ys := by
  induction xs generalizing ys st with
  | nil => cases ys with | nil => rfl | cons _ _ => cases hLen
  | cons x xs ih =>
    cases ys with
    | nil => cases hLen
    | cons y ys =>
      have h0 := hElem 0 (Nat.zero_lt_succ _) (Nat.zero_lt_succ _)
      have hRest : ∀ i (hx : i < xs.length) (hy : i < ys.length),
          match xs[i], ys[i] with
          | none, none => True
          | some a, some b => ∀ s, evalExpr fnEnv td env s a = evalExpr fnEnv td env s b
          | _, _ => False :=
        fun i hx hy => hElem (i + 1) (Nat.succ_lt_succ hx) (Nat.succ_lt_succ hy)
      simp only [List.length_cons, Nat.succ.injEq] at hLen
      cases x <;> cases y <;> simp at h0
      · simp [evalShortCircuit]
      · simp only [evalShortCircuit, h0 st, bind, Except.bind]
        cases evalExpr fnEnv td env st _ with
        | error _ => rfl
        | ok p =>
          dsimp only; split
          · rfl
          · split
            · rfl
            · exact ih hLen hRest

private theorem evalOptIntExprList_congr {fnEnv : PureExprEnv} {td : TaskId → Bool} {env : Env}
    {xs ys : List (Option Expr)} {st : RuntimeState}
    (hLen : xs.length = ys.length)
    (hElem : ∀ (i : Nat) (hx : i < xs.length) (hy : i < ys.length),
      match xs[i], ys[i] with
      | none, none => True
      | some a, some b => ∀ s, evalExpr fnEnv td env s a = evalExpr fnEnv td env s b
      | _, _ => False) :
    evalOptIntExprList fnEnv td env st xs = evalOptIntExprList fnEnv td env st ys := by
  induction xs generalizing ys st with
  | nil => cases ys with | nil => rfl | cons _ _ => cases hLen
  | cons x xs ih =>
    cases ys with
    | nil => cases hLen
    | cons y ys =>
      have h0 := hElem 0 (Nat.zero_lt_succ _) (Nat.zero_lt_succ _)
      have hRest : ∀ i (hx : i < xs.length) (hy : i < ys.length),
          match xs[i], ys[i] with
          | none, none => True
          | some a, some b => ∀ s, evalExpr fnEnv td env s a = evalExpr fnEnv td env s b
          | _, _ => False :=
        fun i hx hy => hElem (i + 1) (Nat.succ_lt_succ hx) (Nat.succ_lt_succ hy)
      simp only [List.length_cons, Nat.succ.injEq] at hLen
      cases x <;> cases y <;> simp at h0
      · simp only [evalOptIntExprList, bind, Except.bind]
        rw [ih hLen hRest]
      · simp only [evalOptIntExprList, h0 st, bind, Except.bind]
        cases evalExpr fnEnv td env st _ with
        | error _ => rfl
        | ok p =>
          rcases p with ⟨rv, st'⟩
          cases rv <;> try rfl
          simp only [ih hLen hRest]

private theorem evalSemPairs_congr {fnEnv : PureExprEnv} {td : TaskId → Bool} {env : Env}
    {fn : Intrinsic} {xs ys : List (Option Expr)} {st : RuntimeState}
    (hLen : xs.length = ys.length)
    (hElem : ∀ (i : Nat) (hx : i < xs.length) (hy : i < ys.length),
      match xs[i], ys[i] with
      | none, none => True
      | some a, some b => ∀ s, evalExpr fnEnv td env s a = evalExpr fnEnv td env s b
      | _, _ => False) :
    evalSemPairs fnEnv td env st fn xs = evalSemPairs fnEnv td env st fn ys := by
  suffices ∀ n (xs ys : List (Option Expr)) (st : RuntimeState),
      xs.length ≤ n → xs.length = ys.length →
      (∀ (i : Nat) (hx : i < xs.length) (hy : i < ys.length),
        match xs[i], ys[i] with
        | none, none => True
        | some a, some b => ∀ s, evalExpr fnEnv td env s a = evalExpr fnEnv td env s b
        | _, _ => False) →
      evalSemPairs fnEnv td env st fn xs = evalSemPairs fnEnv td env st fn ys from
    this xs.length xs ys st le_rfl hLen hElem
  intro n; induction n using Nat.strong_induction_on with
  | ind n ih =>
    intro xs ys st hle hLen hElem
    cases xs with
    | nil => cases ys with | nil => rfl | cons _ _ => cases hLen
    | cons x1 xs1 =>
      cases ys with
      | nil => cases hLen
      | cons y1 ys1 =>
        cases xs1 with
        | nil =>
          cases ys1 with
          | nil => simp [evalSemPairs]
          | cons _ _ => cases hLen
        | cons x2 xs2 =>
          cases ys1 with
          | nil => cases hLen
          | cons y2 ys2 =>
            have h0 := hElem 0 (by simp) (by simp)
            have h1 := hElem 1 (by simp) (by simp)
            have hRest : ∀ i (hx : i < xs2.length) (hy : i < ys2.length),
                match xs2[i], ys2[i] with
                | none, none => True
                | some a, some b => ∀ s, evalExpr fnEnv td env s a = evalExpr fnEnv td env s b
                | _, _ => False :=
              fun i hx hy => hElem (i + 2) (by simp; omega) (by simp; omega)
            have hLen2 : xs2.length = ys2.length := by simp at hLen; omega
            have hlt : xs2.length < n := by simp at hle; omega
            cases x1 <;> cases y1 <;> simp at h0
            · cases x2 <;> cases y2 <;> simp at h1 <;> simp [evalSemPairs]
            · cases x2 <;> cases y2 <;> simp at h1
              · simp only [evalSemPairs, h0 st, bind, Except.bind]
                cases evalExpr fnEnv td env st _ with
                | error _ => rfl
                | ok p =>
                  rcases p with ⟨rv, st'⟩
                  cases rv with
                  | ptr op => cases op with | none => rfl | some _ => simp only [ih _ hlt xs2 ys2 st' le_rfl hLen2 hRest]
                  | int _ | buf _ | task _ => rfl
              · simp only [evalSemPairs, h0 st, bind, Except.bind]
                cases evalExpr fnEnv td env st _ with
                | error _ => rfl
                | ok p =>
                  rcases p with ⟨rv, st'⟩
                  cases rv with
                  | ptr op =>
                    cases op with
                    | none => rfl
                    | some _ =>
                      simp only [h1 st']
                      cases evalExpr fnEnv td env st' _ with
                      | error _ => rfl
                      | ok q =>
                        rcases q with ⟨rv2, st2⟩
                        cases rv2 with
                        | int _ => simp only [ih _ hlt xs2 ys2 st2 le_rfl hLen2 hRest]
                        | buf _ | ptr _ | task _ => rfl
                  | int _ | buf _ | task _ => rfl

private theorem evalWaitForArgs_congr {fnEnv : PureExprEnv} {td : TaskId → Bool} {env : Env}
    {xs ys : List (Option Expr)} {st : RuntimeState}
    (hLen : xs.length = ys.length)
    (hElem : ∀ (i : Nat) (hx : i < xs.length) (hy : i < ys.length),
      match xs[i], ys[i] with
      | none, none => True
      | some a, some b => ∀ s, evalExpr fnEnv td env s a = evalExpr fnEnv td env s b
      | _, _ => False) :
    evalWaitForArgs fnEnv td env st xs = evalWaitForArgs fnEnv td env st ys := by
  induction xs generalizing ys st with
  | nil => cases ys with | nil => rfl | cons _ _ => cases hLen
  | cons x xs ih =>
    cases ys with
    | nil => cases hLen
    | cons y ys =>
      have h0 := hElem 0 (Nat.zero_lt_succ _) (Nat.zero_lt_succ _)
      have hRest : ∀ i (hx : i < xs.length) (hy : i < ys.length),
          match xs[i], ys[i] with
          | none, none => True
          | some a, some b => ∀ s, evalExpr fnEnv td env s a = evalExpr fnEnv td env s b
          | _, _ => False :=
        fun i hx hy => hElem (i + 1) (Nat.succ_lt_succ hx) (Nat.succ_lt_succ hy)
      simp only [List.length_cons, Nat.succ.injEq] at hLen
      cases x <;> cases y <;> simp at h0
      · simp [evalWaitForArgs]
      · simp only [evalWaitForArgs, h0 st, bind, Except.bind]
        cases evalExpr fnEnv td env st _ with
        | error _ => rfl
        | ok p =>
          rcases p with ⟨rv, st'⟩
          cases rv with
          | task tid =>
            dsimp only; split
            · simp only [ih hLen hRest]
            · rfl
          | int _ | buf _ | ptr _ => simp [ih hLen hRest]

private theorem evalIntrinsic_optList_congr {fnEnv : PureExprEnv} {td : TaskId → Bool} {env : Env}
    {st : RuntimeState} (te : TypeEnv) (fn : Intrinsic) (args : List (Option Expr))
    (hNotBuf : fn ≠ .bufferAt ∧ fn ≠ .bufferSizeBytes ∧ fn ≠ .validateBuffer ∧ fn ≠ .free)
    (hArgs : ∀ (i : Nat) (h1 : i < (simplifyOptExprList te args).length) (h2 : i < args.length),
      match (simplifyOptExprList te args)[i], args[i] with
      | none, none => True
      | some a, some b => ∀ s, evalExpr fnEnv td env s a = evalExpr fnEnv td env s b
      | _, _ => False)
    (hLen : (simplifyOptExprList te args).length = args.length) :
    evalExpr fnEnv td env st (.intrinsic fn (simplifyOptExprList te args)) =
      evalExpr fnEnv td env st (.intrinsic fn args) := by
  cases fn with
  | bufferAt => exact absurd rfl hNotBuf.1
  | bufferSizeBytes => exact absurd rfl hNotBuf.2.1
  | validateBuffer => exact absurd rfl hNotBuf.2.2.1
  | free => exact absurd rfl hNotBuf.2.2.2
  | abs =>
    cases args with
    | nil => rfl
    | cons a1 rest =>
      cases rest with
      | nil =>
        cases a1 with
        | none => rfl
        | some e =>
          have h0 := hArgs 0 (by simp [simplifyOptExprList]) (by simp)
          simp only [simplifyOptExprList, List.getElem_cons_zero] at h0
          simp only [simplifyOptExprList, evalExpr, h0 st]
      | cons a2 _ => cases a1 <;> cases a2 <;> simp [simplifyOptExprList, evalExpr]
  | andThen =>
    simp only [evalExpr]; exact evalShortCircuit_congr hLen hArgs
  | orElse =>
    simp only [evalExpr]; exact evalShortCircuit_congr hLen hArgs
  | traceBegin =>
    cases args with
    | nil => rfl
    | cons a1 rest =>
      cases rest with
      | nil =>
        cases a1 with
        | none => rfl
        | some e =>
          have h0 := hArgs 0 (by simp [simplifyOptExprList]) (by simp)
          simp only [simplifyOptExprList, List.getElem_cons_zero] at h0
          simp only [simplifyOptExprList, evalExpr, h0 st]
      | cons a2 _ => cases a1 <;> cases a2 <;> simp [simplifyOptExprList, evalExpr]
  | traceEnd =>
    cases args with
    | nil => rfl
    | cons a1 rest =>
      cases rest with
      | nil =>
        cases a1 with
        | none => rfl
        | some e =>
          have h0 := hArgs 0 (by simp [simplifyOptExprList]) (by simp)
          simp only [simplifyOptExprList, List.getElem_cons_zero] at h0
          simp only [simplifyOptExprList, evalExpr, h0 st]
      | cons a2 _ => cases a1 <;> cases a2 <;> simp [simplifyOptExprList, evalExpr]
  | semaphoreInit =>
    cases args with
    | nil => rfl
    | cons a1 rest =>
      cases rest with
      | nil => cases a1 <;> simp [simplifyOptExprList, evalExpr]
      | cons a2 rest2 =>
        cases rest2 with
        | nil =>
          cases a1 with
          | none => cases a2 <;> simp [simplifyOptExprList, evalExpr]
          | some e1 =>
            have h0 := hArgs 0 (by simp [simplifyOptExprList]) (by simp)
            simp only [simplifyOptExprList, List.getElem_cons_zero] at h0
            cases a2 with
            | none => simp [simplifyOptExprList, evalExpr, h0 st]
            | some e2 =>
              have h1 := hArgs 1 (by simp [simplifyOptExprList]) (by simp)
              simp only [simplifyOptExprList, List.getElem_cons_succ, List.getElem_cons_zero] at h1
              simp only [simplifyOptExprList, evalExpr, h0 st, bind, Except.bind]
              cases evalExpr fnEnv td env st e1 with
              | error _ => rfl
              | ok p =>
                rcases p with ⟨rv, st'⟩
                cases rv with
                | ptr op => cases op with | none => rfl | some _ => simp [h1 st']
                | int _ | buf _ | task _ => rfl
        | cons a3 _ => cases a1 <;> cases a2 <;> cases a3 <;> simp [simplifyOptExprList, evalExpr]
  | semaphoreSignal =>
    simp only [evalExpr]; rw [evalSemPairs_congr hLen hArgs]
  | semaphoreWait =>
    simp only [evalExpr]; rw [evalSemPairs_congr hLen hArgs]
  | waitFor =>
    cases args with
    | nil => rfl
    | cons a1 rest =>
      have hW := evalWaitForArgs_congr (st := st) hLen hArgs
      cases a1 with
      | none =>
        simp only [simplifyOptExprList] at hW ⊢
        simp only [evalExpr, hW]
      | some e1 =>
        simp only [simplifyOptExprList] at hW ⊢
        simp only [evalExpr, hW]

/-! ### Section 3: Main Evaluation Preservation Theorems -/

private theorem simplifyOptExprList_length (te : TypeEnv) (args : List (Option Expr)) :
    (simplifyOptExprList te args).length = args.length := by
  induction args with
  | nil => rfl
  | cons a rest ih => cases a <;> simp [simplifyOptExprList, ih]

private theorem simplifyExpr_eval_all (fnEnv : PureExprEnv) (td : TaskId → Bool) :
    ∀ n : Nat,
      (∀ (te : TypeEnv) (env : Env) (st : RuntimeState) (e : Expr),
        sizeOf e ≤ n → IntBufEnvOk te env →
        evalExpr fnEnv td env st (simplifyExpr te e) = evalExpr fnEnv td env st e) ∧
      (∀ (te : TypeEnv) (env : Env) (st : RuntimeState) (lets : List (Var × Expr)),
        sizeOf lets ≤ n → IntBufEnvOk te env →
        evalLetExprBindings fnEnv td env st (simplifyExprLets te lets).1 =
          evalLetExprBindings fnEnv td env st lets ∧
        (∀ env' st', evalLetExprBindings fnEnv td env st lets = .ok (env', st') →
          IntBufEnvOk (simplifyExprLets te lets).2 env')) ∧
      (∀ (te : TypeEnv) (env : Env) (st : RuntimeState) (es : List Expr),
        sizeOf es ≤ n → IntBufEnvOk te env →
        evalIntExprList fnEnv td env st (simplifyExprList te es) =
          evalIntExprList fnEnv td env st es) ∧
      (∀ (te : TypeEnv) (env : Env) (args : List (Option Expr)),
        sizeOf args ≤ n → IntBufEnvOk te env →
        ∀ (i : Nat) (h1 : i < (simplifyOptExprList te args).length) (h2 : i < args.length),
          match (simplifyOptExprList te args)[i], args[i] with
          | none, none => True
          | some a, some b => ∀ s, evalExpr fnEnv td env s a = evalExpr fnEnv td env s b
          | _, _ => False) := by
  intro n
  induction n using Nat.strong_induction_on with
  | ind n ih =>
    refine ⟨?_, ?_, ?_, ?_⟩
    · intro te env st e hle hOk
      cases e with
      | var _ | bufField _ _ | const _ | constBuf _ => rfl
      | letE lets body =>
        have hLets := (ih (sizeOf lets) (by simp at hle; omega)).2.1 te env st lets le_rfl hOk
        simp only [simplifyExpr, evalExpr, bind, Except.bind, hLets.1]
        cases hEv : evalLetExprBindings fnEnv td env st lets with
        | error _ => rfl
        | ok p =>
          have hOk' := hLets.2 p.1 p.2 hEv
          exact (ih (sizeOf body) (by simp at hle; omega)).1 _ p.1 p.2 body le_rfl hOk'
      | binOp op a b =>
        have ha := (ih (sizeOf a) (by simp at hle; omega)).1 te env st a le_rfl hOk
        simp only [simplifyExpr, simplifyBinOp_eval hOk]
        simp only [evalExpr, ha, bind, Except.bind]
        cases evalExpr fnEnv td env st a with
        | error _ => rfl
        | ok p =>
          rcases p with ⟨va, st₁⟩
          have hb := (ih (sizeOf b) (by simp at hle; omega)).1 te env st₁ b le_rfl hOk
          simp only [hb]
      | not a =>
        have ha := (ih (sizeOf a) (by simp at hle; omega)).1 te env st a le_rfl hOk
        simp only [simplifyExpr, simplifyNot_eval hOk, evalExpr, ha]
      | select c t f =>
        have hc := (ih (sizeOf c) (by simp at hle; omega)).1 te env st c le_rfl hOk
        simp only [simplifyExpr, simplifySelect_eval hOk, evalExpr, hc, bind, Except.bind]
        cases evalExpr fnEnv td env st c with
        | error _ => rfl
        | ok p =>
          dsimp only; split
          · exact (ih (sizeOf t) (by simp at hle; omega)).1 te env p.2 t le_rfl hOk
          · exact (ih (sizeOf f) (by simp at hle; omega)).1 te env p.2 f le_rfl hOk
      | intrinsic fn args =>
        cases fn with
        | bufferAt =>
          cases args with
          | nil => rfl
          | cons a1 rest =>
            cases a1 with
            | none => rfl
            | some e1 =>
              cases e1 with
              | var sym =>
                simp only [simplifyExpr, evalExpr]
                cases env.lookupBuf sym with
                | none => rfl
                | some b =>
                  have hR := (ih (sizeOf rest) (by simp at hle; omega)).2.2.2 te env rest le_rfl hOk
                  rw [evalOptIntExprList_congr (simplifyOptExprList_length te rest) hR]
              | _ => rfl
        | bufferSizeBytes | validateBuffer | free => rfl
        | abs | andThen | orElse | traceBegin | traceEnd
        | semaphoreInit | semaphoreSignal | semaphoreWait | waitFor =>
          simp only [simplifyExpr, simplifyIntrinsic_eval hOk]
          have hArgs := (ih (sizeOf args) (by simp at hle; omega)).2.2.2 te env args le_rfl hOk
          exact evalIntrinsic_optList_congr te _ args (by decide) hArgs (simplifyOptExprList_length te args)
      | call fnId args =>
        have hArgs := (ih (sizeOf args) (by simp at hle; omega)).2.2.1 te env st args le_rfl hOk
        simp only [simplifyExpr, evalExpr, hArgs]
    · intro te env st lets hle hOk
      cases lets with
      | nil => exact ⟨rfl, fun _ _ h => by simp [evalLetExprBindings] at h; rcases h with ⟨rfl, rfl⟩; exact hOk⟩
      | cons p rest =>
        rcases p with ⟨v, e⟩
        have he := (ih (sizeOf e) (by simp at hle; omega)).1 te env st e le_rfl hOk
        simp only [simplifyExprLets, evalLetExprBindings, he, bind, Except.bind]
        cases hEv : evalExpr fnEnv td env st e with
        | error _ =>
          exact ⟨rfl, fun _ _ h => by cases h⟩
        | ok q =>
          have he' : evalExpr fnEnv td env st (simplifyExpr te e) = .ok q := he.trans hEv
          have hOk1 := intBufEnvOk_updateForLet (v := v) hOk he'
          have hRest := (ih (sizeOf rest) (by simp at hle; omega)).2.1
            (updateTypeEnvForLet te v (simplifyExpr te e)) (env.set v q.1) q.2 rest le_rfl hOk1
          exact ⟨hRest.1, hRest.2⟩
    · intro te env st es hle hOk
      cases es with
      | nil => rfl
      | cons e rest =>
        have he := (ih (sizeOf e) (by simp at hle; omega)).1 te env st e le_rfl hOk
        simp only [simplifyExprList, evalIntExprList, he, bind, Except.bind]
        cases evalExpr fnEnv td env st e with
        | error _ => rfl
        | ok p =>
          rcases p with ⟨rv, st'⟩
          cases rv with
          | int _ =>
            simp only [(ih (sizeOf rest) (by simp at hle; omega)).2.2.1 te env st' rest le_rfl hOk]
          | buf _ | ptr _ | task _ => rfl
    · intro te env args hle hOk i h1 h2
      cases args with
      | nil => cases h2
      | cons a rest =>
        cases a with
        | none =>
          cases i with
          | zero => trivial
          | succ i =>
            exact (ih (sizeOf rest) (by simp at hle; omega)).2.2.2 te env rest le_rfl hOk
              i (by simpa [simplifyOptExprList] using Nat.lt_of_succ_lt_succ h1) (Nat.lt_of_succ_lt_succ h2)
        | some e =>
          cases i with
          | zero =>
            intro s
            exact (ih (sizeOf e) (by simp at hle; omega)).1 te env s e le_rfl hOk
          | succ i =>
            exact (ih (sizeOf rest) (by simp at hle; omega)).2.2.2 te env rest le_rfl hOk
              i (by simpa [simplifyOptExprList] using Nat.lt_of_succ_lt_succ h1) (Nat.lt_of_succ_lt_succ h2)

/-- Exact evaluation preservation for `simplifyExpr`. -/
theorem simplifyExpr_evalExpr_eq {te : TypeEnv} {env : Env} (hOk : IntBufEnvOk te env)
    (fnEnv : PureExprEnv) (td : TaskId → Bool) (st : RuntimeState) (e : Expr) :
    evalExpr fnEnv td env st (simplifyExpr te e) = evalExpr fnEnv td env st e :=
  (simplifyExpr_eval_all fnEnv td (sizeOf e)).1 te env st e le_rfl hOk

theorem simplifyExprLets_eval_eq {te : TypeEnv} {env : Env} (hOk : IntBufEnvOk te env)
    (fnEnv : PureExprEnv) (td : TaskId → Bool) (st : RuntimeState) (lets : List (Var × Expr)) :
    evalLetExprBindings fnEnv td env st (simplifyExprLets te lets).1 =
      evalLetExprBindings fnEnv td env st lets :=
  ((simplifyExpr_eval_all fnEnv td (sizeOf lets)).2.1 te env st lets le_rfl hOk).1

theorem simplifyExprLets_intBufEnvOk {te : TypeEnv} {env env' : Env} (hOk : IntBufEnvOk te env)
    {fnEnv : PureExprEnv} {td : TaskId → Bool} {st st' : RuntimeState} {lets : List (Var × Expr)}
    (hEv : evalLetExprBindings fnEnv td env st lets = .ok (env', st')) :
    IntBufEnvOk (simplifyExprLets te lets).2 env' :=
  ((simplifyExpr_eval_all fnEnv td (sizeOf lets)).2.1 te env st lets le_rfl hOk).2 env' st' hEv

theorem simplifyExprList_eval_eq {te : TypeEnv} {env : Env} (hOk : IntBufEnvOk te env)
    (fnEnv : PureExprEnv) (td : TaskId → Bool) (st : RuntimeState) (es : List Expr) :
    evalIntExprList fnEnv td env st (simplifyExprList te es) =
      evalIntExprList fnEnv td env st es :=
  (simplifyExpr_eval_all fnEnv td (sizeOf es)).2.2.1 te env st es le_rfl hOk

theorem simplifyOptExprList_eval_eq {te : TypeEnv} {env : Env} (hOk : IntBufEnvOk te env)
    (fnEnv : PureExprEnv) (td : TaskId → Bool) (st : RuntimeState) (args : List (Option Expr)) :
    evalOptIntExprList fnEnv td env st (simplifyOptExprList te args) =
      evalOptIntExprList fnEnv td env st args :=
  evalOptIntExprList_congr (simplifyOptExprList_length te args)
    ((simplifyExpr_eval_all fnEnv td (sizeOf args)).2.2.2 te env args le_rfl hOk)

theorem simplifyOptExpr_eval_eq {te : TypeEnv} {env : Env} (hOk : IntBufEnvOk te env)
    (fnEnv : PureExprEnv) (td : TaskId → Bool) (st : RuntimeState) (oe : Option Expr) (d : Int) :
    evalOptIntExpr fnEnv td env st (simplifyOptExpr te oe) d =
      evalOptIntExpr fnEnv td env st oe d := by
  cases oe with
  | none => rfl
  | some e => simp [simplifyOptExpr, evalOptIntExpr, evalIntExpr, simplifyExpr_evalExpr_eq hOk]

theorem simplifyIntervalExpr_eval_eq {te : TypeEnv} {env : Env} (hOk : IntBufEnvOk te env)
    (fnEnv : PureExprEnv) (td : TaskId → Bool) (st : RuntimeState) (iv : IntervalExpr) :
    evalIntervalExpr fnEnv td env st (simplifyIntervalExpr te iv) =
      evalIntervalExpr fnEnv td env st iv := by
  cases iv with
  | mk lo hi =>
    cases lo <;> cases hi <;> try rfl
    simp only [simplifyIntervalExpr, simplifyOptExpr, evalIntervalExpr, evalIntExpr,
      simplifyExpr_evalExpr_eq hOk]

theorem simplifyIntervalExpr_evalWithDefault_eq {te : TypeEnv} {env : Env} (hOk : IntBufEnvOk te env)
    (fnEnv : PureExprEnv) (td : TaskId → Bool) (st : RuntimeState) (iv : IntervalExpr) (defIv : Interval) :
    evalIntervalExprWithDefault fnEnv td env st (simplifyIntervalExpr te iv) defIv =
      evalIntervalExprWithDefault fnEnv td env st iv defIv := by
  simp only [simplifyIntervalExpr, evalIntervalExprWithDefault, simplifyOptExpr_eval_eq hOk]

theorem simplifyOptIntervalList_eval_eq {te : TypeEnv} {env : Env} (hOk : IntBufEnvOk te env)
    (fnEnv : PureExprEnv) (td : TaskId → Bool) (st : RuntimeState) (ivs : List IntervalExpr) :
    evalOptIntervalList fnEnv td env st (ivs.map (simplifyIntervalExpr te)) =
      evalOptIntervalList fnEnv td env st ivs := by
  unfold evalOptIntervalList
  suffices ∀ acc st',
      List.foldlM (fun (acc, s) iv => do
        let (v, s') ← evalOptIntervalExpr fnEnv td env s iv
        .ok (acc ++ [v], s')) (acc, st') (ivs.map (simplifyIntervalExpr te)) =
      List.foldlM (fun (acc, s) iv => do
        let (v, s') ← evalOptIntervalExpr fnEnv td env s iv
        .ok (acc ++ [v], s')) (acc, st') ivs from this [] st
  induction ivs with
  | nil => intro acc st'; rfl
  | cons iv rest ih =>
    intro acc st'
    simp only [List.map_cons, List.foldlM_cons, bind, Except.bind]
    have hIv : evalOptIntervalExpr fnEnv td env st' (simplifyIntervalExpr te iv) =
        evalOptIntervalExpr fnEnv td env st' iv := by
      cases iv with
      | mk lo hi =>
        simp only [simplifyIntervalExpr, evalOptIntervalExpr, bind, Except.bind]
        cases lo with
        | none =>
          cases hi with
          | none => rfl
          | some he => simp [simplifyOptExpr, evalIntExpr, simplifyExpr_evalExpr_eq hOk]
        | some le =>
          simp only [simplifyOptExpr, evalIntExpr, simplifyExpr_evalExpr_eq hOk, bind, Except.bind]
          cases evalExpr fnEnv td env st' le with
          | error _ => rfl
          | ok p =>
            rcases p with ⟨rv, st''⟩
            cases rv with
            | int _ =>
              cases hi with
              | none => rfl
              | some he => simp [simplifyExpr_evalExpr_eq hOk]
            | buf _ | ptr _ | task _ => rfl
    rw [hIv]
    cases evalOptIntervalExpr fnEnv td env st' iv with
    | error _ => rfl
    | ok p => exact ih _ p.2

theorem simplifyDimExprs_eval_eq {te : TypeEnv} {env : Env} (hOk : IntBufEnvOk te env)
    (fnEnv : PureExprEnv) (td : TaskId → Bool) (st : RuntimeState)
    (dims : List DimExpr) (ds df : Int) :
    evalDimExprs fnEnv td env st (dims.map (simplifyDimExpr te)) ds df =
      evalDimExprs fnEnv td env st dims ds df := by
  unfold evalDimExprs
  suffices ∀ acc st',
      List.foldlM (fun (acc, s) d => do
        let (dv, s') ← evalDimExpr fnEnv td env s d ds df
        .ok (acc ++ [dv], s')) (acc, st') (dims.map (simplifyDimExpr te)) =
      List.foldlM (fun (acc, s) d => do
        let (dv, s') ← evalDimExpr fnEnv td env s d ds df
        .ok (acc ++ [dv], s')) (acc, st') dims from this [] st
  induction dims with
  | nil => intro acc st'; rfl
  | cons d rest ih =>
    intro acc st'
    simp only [List.map_cons, List.foldlM_cons, bind, Except.bind]
    have hD : evalDimExpr fnEnv td env st' (simplifyDimExpr te d) ds df =
        evalDimExpr fnEnv td env st' d ds df := by
      simp only [simplifyDimExpr, evalDimExpr, simplifyIntervalExpr_eval_eq hOk,
        simplifyOptExpr_eval_eq hOk]
    rw [hD]
    cases evalDimExpr fnEnv td env st' d ds df with
    | error _ => rfl
    | ok p => exact ih _ p.2

/-! ### Section 4: Purity & `isSyncCheckExpr` Preservation -/

private theorem simplifyBinOp_isPure {te : TypeEnv} {op : BinOp} {a b : Expr}
    (ha : isPureExpr a = true) (hb : isPureExpr b = true) :
    isPureExpr (simplifyBinOp te op a b) = true := by
  unfold simplifyBinOp
  split
  · rename_i hT; simp only [Bool.and_eq_true] at hT
    cases op with
    | add => exact isTotalIntExpr_isPure te _ (rewriteAdd_props hT.1 hT.2).1
    | sub => exact isTotalIntExpr_isPure te _ (rewriteSub_props hT.1 hT.2).1
    | mul => exact isTotalIntExpr_isPure te _ (rewriteMul_props hT.1 hT.2).1
    | div => exact isTotalIntExpr_isPure te _ (rewriteDiv_props hT.1 hT.2).1
    | mod => exact isTotalIntExpr_isPure te _ (rewriteMod_props hT.1 hT.2).1
    | min => exact isTotalIntExpr_isPure te _ (rewriteMin_props hT.1 hT.2).1
    | max => exact isTotalIntExpr_isPure te _ (rewriteMax_props hT.1 hT.2).1
    | lt  => exact isTotalIntExpr_isPure te _ (rewriteLt_props hT.1 hT.2).1
    | le  => exact isTotalIntExpr_isPure te _ (rewriteLe_props hT.1 hT.2).1
    | eq  => exact isTotalIntExpr_isPure te _ (rewriteEq_props hT.1 hT.2).1
    | ne  => exact isTotalIntExpr_isPure te _ (rewriteNe_props hT.1 hT.2).1
    | and => exact isTotalIntExpr_isPure te _ (rewriteAnd_props hT.1 hT.2).1
    | or  => exact isTotalIntExpr_isPure te _ (rewriteOr_props hT.1 hT.2).1
  · simp [isPureExpr, ha, hb]

private theorem simplifyIntrinsic_isPure {te : TypeEnv} {fn : Intrinsic} {args : List (Option Expr)}
    (hFn : isPureIntrinsic fn = true) (hArgs : isPureExprOptList args = true) :
    isPureExpr (simplifyIntrinsic te fn args) = true := by
  unfold simplifyIntrinsic
  split
  · split
    · rename_i hT; exact isTotalIntExpr_isPure te _ (rewriteAbs_props hT).1
    · simp [isPureExpr, hFn, hArgs]
  · split
    · rename_i hT; simp only [Bool.and_eq_true] at hT
      exact isTotalIntExpr_isPure te _ (rewriteAndThen_props hT.1 hT.2).1
    · simp [isPureExpr, hFn, hArgs]
  · split
    · rename_i hT; simp only [Bool.and_eq_true] at hT
      exact isTotalIntExpr_isPure te _ (rewriteOrElse_props hT.1 hT.2).1
    · simp [isPureExpr, hFn, hArgs]
  · simp [isPureExpr, hFn, hArgs]

private theorem simplifyExpr_isPure_all :
    ∀ n : Nat,
      (∀ (te : TypeEnv) (e : Expr), sizeOf e ≤ n →
        isPureExpr e = true → isPureExpr (simplifyExpr te e) = true) ∧
      (∀ (te : TypeEnv) (lets : List (Var × Expr)), sizeOf lets ≤ n →
        isPureExprLets lets = true → isPureExprLets (simplifyExprLets te lets).1 = true) ∧
      (∀ (te : TypeEnv) (es : List Expr), sizeOf es ≤ n →
        isPureExprList es = true → isPureExprList (simplifyExprList te es) = true) ∧
      (∀ (te : TypeEnv) (args : List (Option Expr)), sizeOf args ≤ n →
        isPureExprOptList args = true → isPureExprOptList (simplifyOptExprList te args) = true) := by
  intro n
  induction n using Nat.strong_induction_on with
  | ind n ih =>
    refine ⟨?_, ?_, ?_, ?_⟩
    · intro te e hle hP
      cases e with
      | var _ | bufField _ _ | const _ | constBuf _ => exact hP
      | letE lets body =>
        simp only [isPureExpr, Bool.and_eq_true] at hP
        simp only [simplifyExpr, isPureExpr, Bool.and_eq_true]
        exact ⟨(ih (sizeOf lets) (by simp at hle; omega)).2.1 te lets le_rfl hP.1,
               (ih (sizeOf body) (by simp at hle; omega)).1 _ body le_rfl hP.2⟩
      | binOp op a b =>
        simp only [isPureExpr, Bool.and_eq_true] at hP
        exact simplifyBinOp_isPure
          ((ih (sizeOf a) (by simp at hle; omega)).1 te a le_rfl hP.1)
          ((ih (sizeOf b) (by simp at hle; omega)).1 te b le_rfl hP.2)
      | not a =>
        have ha := (ih (sizeOf a) (by simp at hle; omega)).1 te a le_rfl hP
        simp only [simplifyExpr, simplifyNot]
        split
        · rename_i hT; exact isTotalIntExpr_isPure te _ (rewriteNot_props hT).1
        · exact ha
      | select c t f =>
        simp only [isPureExpr, Bool.and_eq_true] at hP
        have hc := (ih (sizeOf c) (by simp at hle; omega)).1 te c le_rfl hP.1.1
        have ht := (ih (sizeOf t) (by simp at hle; omega)).1 te t le_rfl hP.1.2
        have hf := (ih (sizeOf f) (by simp at hle; omega)).1 te f le_rfl hP.2
        simp only [simplifyExpr, simplifySelect]
        split
        · rename_i hT; simp only [Bool.and_eq_true] at hT
          exact isTotalIntExpr_isPure te _ (rewriteSelect_props hT.1.1 hT.1.2 hT.2).1
        · simp [isPureExpr, hc, ht, hf]
      | intrinsic fn args =>
        simp only [isPureExpr, Bool.and_eq_true] at hP
        cases fn with
        | bufferAt =>
          cases args with
          | nil => exact by simp [simplifyExpr, isPureExpr, hP.1, hP.2]
          | cons a1 rest =>
            cases a1 with
            | none => exact by simp [simplifyExpr, isPureExpr, hP.1, hP.2]
            | some e1 =>
              cases e1 with
              | var sym =>
                simp only [isPureExprOptList, Bool.and_eq_true] at hP
                have hR := (ih (sizeOf rest) (by simp at hle; omega)).2.2.2 te rest le_rfl hP.2.2
                simp [simplifyExpr, isPureExpr, isPureExprOptList, hP.1, hR]
              | _ => exact by simp [simplifyExpr, isPureExpr, hP.1, hP.2]
        | bufferSizeBytes | validateBuffer | free =>
          exact by simp [simplifyExpr, isPureExpr, hP.1, hP.2]
        | abs | andThen | orElse | traceBegin | traceEnd
        | semaphoreInit | semaphoreSignal | semaphoreWait | waitFor =>
          have hArgs := (ih (sizeOf args) (by simp at hle; omega)).2.2.2 te args le_rfl hP.2
          exact simplifyIntrinsic_isPure (te := te) hP.1 hArgs
      | call fnId args =>
        exact (ih (sizeOf args) (by simp at hle; omega)).2.2.1 te args le_rfl hP
    · intro te lets hle hP
      cases lets with
      | nil => rfl
      | cons p rest =>
        rcases p with ⟨v, e⟩
        simp only [isPureExprLets, Bool.and_eq_true] at hP
        simp only [simplifyExprLets, isPureExprLets, Bool.and_eq_true]
        exact ⟨(ih (sizeOf e) (by simp at hle; omega)).1 te e le_rfl hP.1,
               (ih (sizeOf rest) (by simp at hle; omega)).2.1 _ rest le_rfl hP.2⟩
    · intro te es hle hP
      cases es with
      | nil => rfl
      | cons e rest =>
        simp only [isPureExprList, Bool.and_eq_true] at hP
        simp only [simplifyExprList, isPureExprList, Bool.and_eq_true]
        exact ⟨(ih (sizeOf e) (by simp at hle; omega)).1 te e le_rfl hP.1,
               (ih (sizeOf rest) (by simp at hle; omega)).2.2.1 te rest le_rfl hP.2⟩
    · intro te args hle hP
      cases args with
      | nil => rfl
      | cons a rest =>
        cases a with
        | none =>
          exact (ih (sizeOf rest) (by simp at hle; omega)).2.2.2 te rest le_rfl hP
        | some e =>
          simp only [isPureExprOptList, Bool.and_eq_true] at hP
          simp only [simplifyOptExprList, isPureExprOptList, Bool.and_eq_true]
          exact ⟨(ih (sizeOf e) (by simp at hle; omega)).1 te e le_rfl hP.1,
                 (ih (sizeOf rest) (by simp at hle; omega)).2.2.2 te rest le_rfl hP.2⟩

theorem simplifyExpr_isPure (te : TypeEnv) {e : Expr} (h : isPureExpr e = true) :
    isPureExpr (simplifyExpr te e) = true :=
  (simplifyExpr_isPure_all (sizeOf e)).1 te e le_rfl h

theorem simplifyExprLets_isPure (te : TypeEnv) {lets : List (Var × Expr)}
    (h : isPureExprLets lets = true) : isPureExprLets (simplifyExprLets te lets).1 = true :=
  (simplifyExpr_isPure_all (sizeOf lets)).2.1 te lets le_rfl h

theorem simplifyExprList_isPure (te : TypeEnv) {es : List Expr}
    (h : isPureExprList es = true) : isPureExprList (simplifyExprList te es) = true :=
  (simplifyExpr_isPure_all (sizeOf es)).2.2.1 te es le_rfl h

theorem simplifyOptExprList_isPure (te : TypeEnv) {args : List (Option Expr)}
    (h : isPureExprOptList args = true) : isPureExprOptList (simplifyOptExprList te args) = true :=
  (simplifyExpr_isPure_all (sizeOf args)).2.2.2 te args le_rfl h

theorem simplifyOptExpr_isPure (te : TypeEnv) {oe : Option Expr}
    (h : isPureOptExpr oe = true) : isPureOptExpr (simplifyOptExpr te oe) = true := by
  cases oe with | none => rfl | some e => exact simplifyExpr_isPure te h

theorem simplifyIntervalExpr_isPure (te : TypeEnv) {iv : IntervalExpr}
    (h : isPureIntervalExpr iv = true) : isPureIntervalExpr (simplifyIntervalExpr te iv) = true := by
  simp only [isPureIntervalExpr, simplifyIntervalExpr, Bool.and_eq_true] at h ⊢
  exact ⟨simplifyOptExpr_isPure te h.1, simplifyOptExpr_isPure te h.2⟩

theorem simplifyDimExpr_isPure (te : TypeEnv) {d : DimExpr}
    (h : isPureDimExpr d = true) : isPureDimExpr (simplifyDimExpr te d) = true := by
  simp only [isPureDimExpr, simplifyDimExpr, Bool.and_eq_true] at h ⊢
  exact ⟨⟨simplifyIntervalExpr_isPure te h.1.1, simplifyOptExpr_isPure te h.1.2⟩,
         simplifyOptExpr_isPure te h.2⟩

end Slinky.Builder
