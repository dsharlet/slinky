/-
Safe single-variable capture-avoiding substitution (`substVarStmt`) for `Stmt`, reusing
`renameExpr` from `RenameExpr.lean`.

Used by `fuseSiblings` to substitute `sym₂ ↦ sym₁` in the body of a fused sibling view
statement when `sym₁` does not occur anywhere (free or bound) in `b₂`.

Proves:
- `substVarStmt_hasNoClosures`
- `substVarStmt_allCallsInSpec`
- `evalExpr_renTargets_okEq` (+ all expression-wrapper variants)
- `substVarStmtAux_eval_iff_all` & `substVarStmt_evalStmt_iff`

Does NOT import `Slinky.Builder.Concurrency.NoFail` (kept below `Emit.lean` in the import DAG).
-/

module

public import Slinky.Builder.StmtOpt.RenameExpr
public import Slinky.Builder.Fresh

@[expose] public section

namespace Slinky.Builder

/-! ### Section 1: Target-Bounded Renaming & Occurrence Predicates -/

/-- A renaming `ren` maps every variable either to itself or to a single fresh target `newV`.
    Preserved automatically by `ren.set v v`, and avoids colliding with any binder `v ≠ newV`. -/
def RenTargets (newV : Var) (ren : VarRen) : Prop :=
  ∀ x, ren x = x ∨ ren x = newV

theorem renTargets_id (newV : Var) : RenTargets newV id := fun _ => Or.inl rfl

theorem renTargets_id_set (oldV newV : Var) : RenTargets newV (VarRen.set id oldV newV) := by
  intro x
  by_cases h : x = oldV
  · subst h; exact Or.inr (VarRen.set_self id x newV)
  · exact Or.inl (VarRen.set_ne id newV h)

theorem renTargets_set_self {newV : Var} {ren : VarRen} (h : RenTargets newV ren) (v : Var) :
    RenTargets newV (ren.set v v) := by
  intro x
  by_cases hx : x = v
  · subst hx; exact Or.inl (VarRen.set_self ren x x)
  · rw [VarRen.set_ne ren v hx]; exact h x

theorem renTargets_fresh {newV : Var} {ren : VarRen} (h : RenTargets newV ren)
    {v x : Var} (hne : v ≠ newV) (hxv : x ≠ v) : ren x ≠ v := by
  rcases h x with heq | heq
  · rw [heq]; exact hxv
  · rw [heq]; exact hne.symm

mutual

/-- Whether variable `v` occurs anywhere (free OR bound) inside an `Expr`. -/
def exprHasVar (v : Var) : Expr → Bool
  | .var sym | .bufField sym _ => sym == v
  | .const _ | .constBuf _ => false
  | .letE lets body => exprLetsHasVar v lets || exprHasVar v body
  | .binOp _ a b => exprHasVar v a || exprHasVar v b
  | .not a => exprHasVar v a
  | .select c t f => exprHasVar v c || exprHasVar v t || exprHasVar v f
  | .intrinsic _ args => exprOptListHasVar v args
  | .call _ args => exprListHasVar v args

def exprLetsHasVar (v : Var) : List (Var × Expr) → Bool
  | [] => false
  | (b, e) :: rest => (b == v) || exprHasVar v e || exprLetsHasVar v rest

def exprOptListHasVar (v : Var) : List (Option Expr) → Bool
  | [] => false
  | none :: rest => exprOptListHasVar v rest
  | some e :: rest => exprHasVar v e || exprOptListHasVar v rest

def exprListHasVar (v : Var) : List Expr → Bool
  | [] => false
  | e :: rest => exprHasVar v e || exprListHasVar v rest

end

def optExprHasVar (v : Var) : Option Expr → Bool
  | none => false
  | some e => exprHasVar v e

def intervalHasVar (v : Var) (iv : IntervalExpr) : Bool :=
  optExprHasVar v iv.min || optExprHasVar v iv.max

def dimExprHasVar (v : Var) (d : DimExpr) : Bool :=
  intervalHasVar v d.bounds || optExprHasVar v d.stride ||
    optExprHasVar v d.foldFactor

mutual

/-- Whether variable `v` occurs anywhere (free OR bound) inside a `Stmt`. -/
def stmtHasVar (v : Var) : Stmt → Bool
  | .nop => false
  | .callStmt _ ins outs sc _ => ins.any (· == v) || outs.any (· == v) || exprListHasVar v sc
  | .copyStmt _ src srcX dst dstX pad? =>
    (src == v) || (dst == v) || (pad?.any (· == v)) || dstX.any (· == v) || exprListHasVar v srcX
  | .letStmt lets body _ _ _ => exprLetsHasVar v lets || stmtHasVar v body
  | .block ss => stmtListHasVar v ss
  | .loop sym mw bounds step? body =>
    (sym == v) || exprHasVar v mw || intervalHasVar v bounds ||
      optExprHasVar v step? || stmtHasVar v body
  | .allocate sym _ es dims body =>
    (sym == v) || exprHasVar v es || dims.any (dimExprHasVar v) || stmtHasVar v body
  | .makeBuffer sym base? es? dims body =>
    (sym == v) || optExprHasVar v base? || optExprHasVar v es? ||
      dims.any (dimExprHasVar v) || stmtHasVar v body
  | .cloneBuffer sym src body | .transpose sym src _ body =>
    (sym == v) || (src == v) || stmtHasVar v body
  | .cropBuffer sym src bounds body =>
    (sym == v) || (src == v) || bounds.any (intervalHasVar v) || stmtHasVar v body
  | .cropDim sym src _ bounds body =>
    (sym == v) || (src == v) || intervalHasVar v bounds || stmtHasVar v body
  | .sliceBuffer sym src atCoords body =>
    (sym == v) || (src == v) || exprOptListHasVar v atCoords || stmtHasVar v body
  | .sliceDim sym src _ atCoord body =>
    (sym == v) || (src == v) || exprHasVar v atCoord || stmtHasVar v body
  | .async sym? task body =>
    (sym?.any (· == v)) || stmtHasVar v task || stmtHasVar v body
  | .check cond => exprHasVar v cond

def stmtListHasVar (v : Var) : List Stmt → Bool
  | [] => false
  | s :: rest => stmtHasVar v s || stmtListHasVar v rest

end

/-! ### Section 2: Variable Substitution on `Stmt` (`substVarStmt`) -/

mutual

/-- Apply a renaming `ren` to a non-closure `Stmt`, respecting statement-level binder shadowing. -/
def substVarStmtAux (ren : VarRen) : Stmt → Stmt
  | .nop => .nop
  | .callStmt opId ins outs sc attrs =>
    .callStmt opId (ins.map ren) (outs.map ren) (renameExprList ren sc) attrs
  | .copyStmt cid src srcX dst dstX pad? =>
    let srcRen := dstX.foldl (fun r v => r.set v v) ren
    .copyStmt cid (ren src) (renameExprList srcRen srcX) (ren dst) dstX (pad?.map ren)
  | .letStmt lets body isCl isCo maxS =>
    if isCl then .letStmt lets body true isCo maxS
    else
      let (lets', ren') := renameExprLets ren lets
      .letStmt lets' (substVarStmtAux ren' body) false isCo maxS
  | .block ss => .block (substVarStmtListAux ren ss)
  | .loop sym mw bounds step? body =>
    .loop sym (renameExpr ren mw) (renameIntervalExpr ren bounds) (renameOptExpr ren step?)
      (substVarStmtAux (ren.set sym sym) body)
  | .allocate sym storage es dims body =>
    .allocate sym storage (renameExpr ren es) (renameDimExprs ren dims) (substVarStmtAux (ren.set sym sym) body)
  | .makeBuffer sym base? es? dims body =>
    .makeBuffer sym (renameOptExpr ren base?) (renameOptExpr ren es?) (renameDimExprs ren dims)
      (substVarStmtAux (ren.set sym sym) body)
  | .cloneBuffer sym src body =>
    .cloneBuffer sym (ren src) (substVarStmtAux (ren.set sym sym) body)
  | .cropBuffer sym src bounds body =>
    .cropBuffer sym (ren src) (renameBoxExpr ren bounds) (substVarStmtAux (ren.set sym sym) body)
  | .cropDim sym src dim bounds body =>
    .cropDim sym (ren src) dim (renameIntervalExpr ren bounds) (substVarStmtAux (ren.set sym sym) body)
  | .sliceBuffer sym src atCoords body =>
    .sliceBuffer sym (ren src) (renameExprOptList ren atCoords) (substVarStmtAux (ren.set sym sym) body)
  | .sliceDim sym src dim atCoord body =>
    .sliceDim sym (ren src) dim (renameExpr ren atCoord) (substVarStmtAux (ren.set sym sym) body)
  | .transpose sym src dims body =>
    .transpose sym (ren src) dims (substVarStmtAux (ren.set sym sym) body)
  | .async sym? task body =>
    let bodyRen := match sym? with | none => ren | some v => ren.set v v
    .async sym? (substVarStmtAux ren task) (substVarStmtAux bodyRen body)
  | .check cond => .check (renameExpr ren cond)

def substVarStmtListAux (ren : VarRen) : List Stmt → List Stmt
  | [] => []
  | s :: rest => substVarStmtAux ren s :: substVarStmtListAux ren rest

end

/-- Substitute free occurrences of `oldV` with `newV` in `s`. -/
def substVarStmt (oldV newV : Var) (s : Stmt) : Stmt :=
  if oldV == newV then s else substVarStmtAux (VarRen.set id oldV newV) s

theorem substVarStmtAux_props_all (spec : PipelineSpec) :
    (∀ (s : Stmt) (ren : VarRen),
      (stmtHasNoClosures s = true → stmtHasNoClosures (substVarStmtAux ren s) = true) ∧
      (AllCallsInSpec spec (substVarStmtAux ren s) ↔ AllCallsInSpec spec s)) ∧
    (∀ (ss : List Stmt) (ren : VarRen),
      (stmtListHasNoClosures ss = true → stmtListHasNoClosures (substVarStmtListAux ren ss) = true) ∧
      (AllCallsInSpecList spec (substVarStmtListAux ren ss) ↔ AllCallsInSpecList spec ss)) := by
  suffices ∀ n : Nat,
      (∀ (s : Stmt), sizeOf s ≤ n → ∀ ren,
        (stmtHasNoClosures s = true → stmtHasNoClosures (substVarStmtAux ren s) = true) ∧
        (AllCallsInSpec spec (substVarStmtAux ren s) ↔ AllCallsInSpec spec s)) ∧
      (∀ (ss : List Stmt), sizeOf ss ≤ n → ∀ ren,
        (stmtListHasNoClosures ss = true → stmtListHasNoClosures (substVarStmtListAux ren ss) = true) ∧
        (AllCallsInSpecList spec (substVarStmtListAux ren ss) ↔ AllCallsInSpecList spec ss)) by
    exact ⟨fun s => (this (sizeOf s)).1 s le_rfl, fun ss => (this (sizeOf ss)).2 ss le_rfl⟩
  intro n; induction n using Nat.strong_induction_on with
  | ind n ih =>
    constructor
    · intro s hle ren; cases s with
      | nop | callStmt _ _ _ _ _ | copyStmt _ _ _ _ _ _ | check _ => exact ⟨fun h => h, Iff.rfl⟩
      | letStmt lets body isCl _ _ =>
        cases isCl with
        | true => exact ⟨fun h => h, Iff.rfl⟩
        | false =>
          have hB := (ih _ (by simp at hle; omega)).1 body le_rfl (renameExprLets ren lets).2
          exact ⟨fun h => by simpa [substVarStmtAux, stmtHasNoClosures] using hB.1 (by simpa [stmtHasNoClosures] using h),
            by simpa [substVarStmtAux, AllCallsInSpec] using hB.2⟩
      | block ss => exact (ih _ (by simp at hle; omega)).2 ss le_rfl ren
      | loop _ _ _ _ body | allocate _ _ _ _ body | makeBuffer _ _ _ _ body
      | cloneBuffer _ _ body | cropBuffer _ _ _ body | cropDim _ _ _ _ body
      | sliceBuffer _ _ _ body | sliceDim _ _ _ _ body | transpose _ _ _ body =>
        exact (ih _ (by simp at hle; omega)).1 body le_rfl _
      | async sym? task body =>
        have hT := (ih _ (by simp at hle; omega)).1 task le_rfl ren
        cases sym? with
        | none =>
          have hB := (ih _ (by simp at hle; omega)).1 body le_rfl ren
          exact ⟨fun h => by simp only [substVarStmtAux, stmtHasNoClosures, Bool.and_eq_true] at h ⊢; exact ⟨hT.1 h.1, hB.1 h.2⟩,
            and_congr hT.2 hB.2⟩
        | some v =>
          have hB := (ih _ (by simp at hle; omega)).1 body le_rfl (ren.set v v)
          exact ⟨fun h => by simp only [substVarStmtAux, stmtHasNoClosures, Bool.and_eq_true] at h ⊢; exact ⟨hT.1 h.1, hB.1 h.2⟩,
            and_congr hT.2 hB.2⟩
    · intro ss hle ren; cases ss with
      | nil => exact ⟨fun h => h, Iff.rfl⟩
      | cons s rest =>
        have h1 := (ih _ (by simp at hle; omega)).1 s le_rfl ren
        have h2 := (ih _ (by simp at hle; omega)).2 rest le_rfl ren
        exact ⟨fun h => by simp only [substVarStmtListAux, stmtListHasNoClosures, Bool.and_eq_true] at h ⊢; exact ⟨h1.1 h.1, h2.1 h.2⟩,
          and_congr h1.2 h2.2⟩

/-! ### Section 3: Expression Evaluation under `RenTargets` -/

section RenTargetsEval
variable {fnEnv : PureExprEnv} {td : TaskId → Bool} {newV : Var}

section Step
variable {n : Nat}
  (ih : ∀ (e : Expr), sizeOf e < n → ∀ {ren : VarRen} {e₁ e₂ : Env} {st : RuntimeState},
    RenTargets newV ren → exprHasVar newV e = false → EnvRenRel (exprFreeVars e) ren e₁ e₂ →
    ExceptOkEq (evalExpr fnEnv td e₁ st (renameExpr ren e)) (evalExpr fnEnv td e₂ st e))
include ih

private theorem evalLetExprBindings_renTargets_step {lets : List (Var × Expr)} {bodyFVs : List Var}
    {ren : VarRen} {e₁ e₂ : Env} {st : RuntimeState}
    (hle : sizeOf lets ≤ n) (hT : RenTargets newV ren) (hNo : exprLetsHasVar newV lets = false)
    (hRel : EnvRenRel (exprLetsFreeVars lets bodyFVs) ren e₁ e₂) :
    let (lets', ren') := renameExprLets ren lets
    match evalLetExprBindings fnEnv td e₁ st lets', evalLetExprBindings fnEnv td e₂ st lets with
    | .ok (e₁', st₁), .ok (e₂', st₂) => st₁ = st₂ ∧ RenTargets newV ren' ∧ EnvRenRel bodyFVs ren' e₁' e₂'
    | .error _, .error _ => True
    | _, _ => False := by
  induction lets generalizing ren e₁ e₂ st with
  | nil => simp only [renameExprLets, evalLetExprBindings]; exact ⟨trivial, hT, hRel⟩
  | cons p rest ihL =>
    rcases p with ⟨v, e⟩
    simp only [exprLetsHasVar, Bool.or_eq_false_iff, beq_eq_false_iff_ne] at hNo
    simp only [exprLetsFreeVars] at hRel; simp only [renameExprLets, evalLetExprBindings]
    have hE := ih e (by simp at hle; omega) (st := st) hT hNo.1.2 (envRenRel_append_left hRel)
    cases h1 : evalExpr fnEnv td e₁ st (renameExpr ren e) with
    | error _ => cases h2 : evalExpr fnEnv td e₂ st e with
      | error _ => simp [bind, Except.bind] | ok _ => simp [h1, h2, ExceptOkEq] at hE
    | ok q1 => cases h2 : evalExpr fnEnv td e₂ st e with
      | error _ => simp [h1, h2, ExceptOkEq] at hE
      | ok q2 =>
        simp only [h1, h2, ExceptOkEq] at hE; subst hE; simp only [bind, Except.bind]
        exact ihL (by simp at hle; omega) (renTargets_set_self hT v) hNo.2
          (envRenRel_set_fresh (fun x _ hxv => renTargets_fresh hT hNo.1.1 hxv) (envRenRel_append_right hRel))

private theorem evalIntExprList_renTargets_step {es : List Expr} {ren : VarRen} {e₁ e₂ : Env}
    {st : RuntimeState} (hle : sizeOf es ≤ n) (hT : RenTargets newV ren)
    (hNo : exprListHasVar newV es = false) (hRel : EnvRenRel (exprListFreeVars es) ren e₁ e₂) :
    ExceptOkEq (evalIntExprList fnEnv td e₁ st (renameExprList ren es)) (evalIntExprList fnEnv td e₂ st es) := by
  induction es generalizing st with
  | nil => simp [renameExprList, evalIntExprList, ExceptOkEq]
  | cons e rest ihL =>
    simp only [exprListHasVar, Bool.or_eq_false_iff] at hNo; simp only [exprListFreeVars] at hRel
    simp only [renameExprList, evalIntExprList]
    exact exceptOkEq_bind (ih e (by simp at hle; omega) hT hNo.1 (envRenRel_append_left hRel)) fun q => by
      cases q.1 with
      | int _ => exact exceptOkEq_bind (ihL (by simp at hle; omega) hNo.2 (envRenRel_append_right hRel)) fun _ => exceptOkEq_refl _
      | _ => exact exceptOkEq_refl _

private theorem evalOptIntExprList_renTargets_step {es : List (Option Expr)} {ren : VarRen} {e₁ e₂ : Env}
    {st : RuntimeState} (hle : sizeOf es ≤ n) (hT : RenTargets newV ren)
    (hNo : exprOptListHasVar newV es = false) (hRel : EnvRenRel (exprOptListFreeVars es) ren e₁ e₂) :
    ExceptOkEq (evalOptIntExprList fnEnv td e₁ st (renameExprOptList ren es)) (evalOptIntExprList fnEnv td e₂ st es) := by
  induction es generalizing st with
  | nil => simp [renameExprOptList, evalOptIntExprList, ExceptOkEq]
  | cons o rest ihL => cases o with
    | none =>
      simp only [renameExprOptList, evalOptIntExprList]
      exact exceptOkEq_bind (ihL (by simp at hle; omega) hNo hRel) fun _ => exceptOkEq_refl _
    | some e =>
      simp only [exprOptListHasVar, Bool.or_eq_false_iff] at hNo; simp only [exprOptListFreeVars] at hRel
      simp only [renameExprOptList, evalOptIntExprList]
      exact exceptOkEq_bind (ih e (by simp at hle; omega) hT hNo.1 (envRenRel_append_left hRel)) fun q => by
        cases q.1 with
        | int _ => exact exceptOkEq_bind (ihL (by simp at hle; omega) hNo.2 (envRenRel_append_right hRel)) fun _ => exceptOkEq_refl _
        | _ => exact exceptOkEq_refl _

private theorem evalShortCircuit_renTargets_step {isAnd : Bool} {es : List (Option Expr)} {ren : VarRen}
    {e₁ e₂ : Env} {st : RuntimeState} (hle : sizeOf es ≤ n) (hT : RenTargets newV ren)
    (hNo : exprOptListHasVar newV es = false) (hRel : EnvRenRel (exprOptListFreeVars es) ren e₁ e₂) :
    ExceptOkEq (evalShortCircuit fnEnv td e₁ st isAnd (renameExprOptList ren es)) (evalShortCircuit fnEnv td e₂ st isAnd es) := by
  induction es generalizing st with
  | nil => simp [renameExprOptList, evalShortCircuit, ExceptOkEq]
  | cons o rest ihL => cases o with
    | none => simp [renameExprOptList, evalShortCircuit, ExceptOkEq]
    | some e =>
      simp only [exprOptListHasVar, Bool.or_eq_false_iff] at hNo; simp only [exprOptListFreeVars] at hRel
      simp only [renameExprOptList, evalShortCircuit]
      exact exceptOkEq_bind (ih e (by simp at hle; omega) hT hNo.1 (envRenRel_append_left hRel)) fun q => by
        split
        · exact exceptOkEq_refl _
        · split
          · exact exceptOkEq_refl _
          · exact ihL (by simp at hle; omega) hNo.2 (envRenRel_append_right hRel)

private theorem evalSemPairs_renTargets_step {fn : Intrinsic} :
    ∀ (es : List (Option Expr)) {ren : VarRen} {e₁ e₂ : Env} {st : RuntimeState},
      sizeOf es ≤ n → RenTargets newV ren → exprOptListHasVar newV es = false →
      EnvRenRel (exprOptListFreeVars es) ren e₁ e₂ →
      ExceptOkEq (evalSemPairs fnEnv td e₁ st fn (renameExprOptList ren es)) (evalSemPairs fnEnv td e₂ st fn es)
  | [], _, _, _, _, _, _, _, _ => by simp [renameExprOptList, evalSemPairs, ExceptOkEq]
  | none :: _, _, _, _, _, _, _, _, _ => by simp [renameExprOptList, evalSemPairs, ExceptOkEq]
  | [some _], _, _, _, _, _, _, _, _ => by simp [renameExprOptList, evalSemPairs, ExceptOkEq]
  | some e1 :: none :: rest, ren, e₁, e₂, st, hle, hT, hNo, hRel => by
    simp only [exprOptListHasVar, Bool.or_eq_false_iff] at hNo; simp only [exprOptListFreeVars] at hRel
    rw [renameExprOptList, renameExprOptList, evalSemPairs, evalSemPairs]
    refine exceptOkEq_bind (ih e1 (by simp at hle; omega) hT hNo.1 (envRenRel_append_left hRel)) fun q1 => ?_
    dsimp only; cases q1.1 with
    | ptr p => cases p with
      | none => exact exceptOkEq_refl _
      | some bp =>
        dsimp only [bind, Except.bind]
        exact exceptOkEq_bind (evalSemPairs_renTargets_step rest (by simp at hle; omega) hT hNo.2 (envRenRel_append_right hRel)) fun _ => exceptOkEq_refl _
    | _ => exact exceptOkEq_refl _
  | some e1 :: some e2 :: rest, ren, e₁, e₂, st, hle, hT, hNo, hRel => by
    simp only [exprOptListHasVar, Bool.or_eq_false_iff] at hNo; simp only [exprOptListFreeVars] at hRel
    rw [renameExprOptList, renameExprOptList, evalSemPairs, evalSemPairs]
    refine exceptOkEq_bind (ih e1 (by simp at hle; omega) hT hNo.1 (envRenRel_append_left hRel)) fun q1 => ?_
    dsimp only; cases q1.1 with
    | ptr p => cases p with
      | none => exact exceptOkEq_refl _
      | some bp =>
        dsimp only [bind, Except.bind]
        refine exceptOkEq_bind (ih e2 (by simp at hle; omega) (st := q1.2) hT hNo.2.1 (envRenRel_append_left (envRenRel_append_right hRel))) fun q2 => ?_
        cases q2.1 with
        | int _ =>
          dsimp only [bind, Except.bind]
          exact exceptOkEq_bind (evalSemPairs_renTargets_step rest (by simp at hle; omega) hT hNo.2.2 (envRenRel_append_right (envRenRel_append_right hRel))) fun _ => exceptOkEq_refl _
        | _ => exact exceptOkEq_refl _
    | _ => exact exceptOkEq_refl _

private theorem evalWaitForArgs_renTargets_step {es : List (Option Expr)} {ren : VarRen} {e₁ e₂ : Env}
    {st : RuntimeState} (hle : sizeOf es ≤ n) (hT : RenTargets newV ren)
    (hNo : exprOptListHasVar newV es = false) (hRel : EnvRenRel (exprOptListFreeVars es) ren e₁ e₂) :
    ExceptOkEq (evalWaitForArgs fnEnv td e₁ st (renameExprOptList ren es)) (evalWaitForArgs fnEnv td e₂ st es) := by
  induction es generalizing st with
  | nil => simp [renameExprOptList, evalWaitForArgs, ExceptOkEq]
  | cons o rest ihL => cases o with
    | none => simp [renameExprOptList, evalWaitForArgs, ExceptOkEq]
    | some e =>
      simp only [exprOptListHasVar, Bool.or_eq_false_iff] at hNo; simp only [exprOptListFreeVars] at hRel
      rw [renameExprOptList, evalWaitForArgs, evalWaitForArgs]
      refine exceptOkEq_bind (ih e (by simp at hle; omega) hT hNo.1 (envRenRel_append_left hRel)) fun q => ?_
      rcases q with ⟨qv, qst⟩
      cases qv with
      | task tid =>
        dsimp only; split
        · exact exceptOkEq_bind (ihL (by simp at hle; omega) hNo.2 (envRenRel_append_right hRel)) fun _ => exceptOkEq_refl _
        · exact exceptOkEq_refl _
      | int k =>
        cases k with
        | ofNat m => cases m with
          | zero => exact exceptOkEq_bind (ihL (by simp at hle; omega) hNo.2 (envRenRel_append_right hRel)) fun _ => exceptOkEq_refl _
          | succ _ => exact exceptOkEq_refl _
        | negSucc _ => exact exceptOkEq_refl _
      | _ => exact exceptOkEq_refl _

private theorem evalIntrinsic_renTargets_step {fn : Intrinsic} {args : List (Option Expr)}
    {ren : VarRen} {e₁ e₂ : Env} {st : RuntimeState} (hle : sizeOf args ≤ n)
    (hT : RenTargets newV ren) (hNo : exprOptListHasVar newV args = false)
    (hRel : EnvRenRel (exprOptListFreeVars args) ren e₁ e₂) :
    ExceptOkEq (evalExpr fnEnv td e₁ st (renameExpr ren (.intrinsic fn args)))
               (evalExpr fnEnv td e₂ st (.intrinsic fn args)) := by
  cases fn with
  | abs | traceBegin | traceEnd =>
    cases args with
    | nil => simp [renameExpr, renameExprOptList, evalExpr, ExceptOkEq]
    | cons o r => cases o with
      | none => simp [renameExpr, renameExprOptList, evalExpr, ExceptOkEq]
      | some a => cases r with
        | nil =>
          simp only [exprOptListHasVar, Bool.or_false] at hNo
          simp only [exprOptListFreeVars, List.append_nil] at hRel
          simp only [renameExpr, renameExprOptList, evalExpr]
          exact exceptOkEq_bind (ih a (by simp at hle; omega) hT hNo hRel) fun _ => exceptOkEq_refl _
        | cons c _ => cases c <;> simp [renameExpr, renameExprOptList, evalExpr, ExceptOkEq]
  | andThen =>
    simp only [renameExpr, evalExpr]; exact evalShortCircuit_renTargets_step ih hle hT hNo hRel
  | orElse =>
    simp only [renameExpr, evalExpr]; exact evalShortCircuit_renTargets_step ih hle hT hNo hRel
  | bufferAt =>
    cases args with
    | nil => simp [renameExpr, renameExprOptList, evalExpr, ExceptOkEq]
    | cons o rest => cases o with
      | none => simp [renameExpr, renameExprOptList, evalExpr, ExceptOkEq]
      | some a => cases a with
        | var sym =>
          simp only [exprOptListHasVar, exprHasVar, Bool.or_eq_false_iff] at hNo
          simp only [exprOptListFreeVars, exprFreeVars] at hRel
          rw [renameExpr, renameExprOptList, renameExpr, evalExpr, evalExpr]
          simp only [Env.lookupBuf, hRel sym List.mem_cons_self]
          cases e₂ sym with
          | none => simp [ExceptOkEq]
          | some v => cases v with
            | buf b =>
              simp only [RuntimeVal.asBuf?]
              exact exceptOkEq_bind (evalOptIntExprList_renTargets_step ih (by simp at hle; omega) hT hNo.2 (fun x hx => hRel x (List.mem_cons_of_mem _ hx))) fun _ => exceptOkEq_refl _
            | _ => simp [RuntimeVal.asBuf?, ExceptOkEq]
        | _ => simp [renameExpr, renameExprOptList, evalExpr, ExceptOkEq]
  | bufferSizeBytes | validateBuffer | free =>
    cases args with
    | nil => simp [renameExpr, renameExprOptList, evalExpr, ExceptOkEq]
    | cons o r => cases o with
      | none => simp [renameExpr, renameExprOptList, evalExpr, ExceptOkEq]
      | some a => cases r with
        | nil => cases a with
          | var sym =>
            simp only [exprOptListFreeVars, exprFreeVars, List.append_nil] at hRel
            rw [renameExpr, renameExprOptList, renameExpr, renameExprOptList, evalExpr, evalExpr]
            simp only [Env.lookupBuf, hRel sym List.mem_cons_self]
            cases e₂ sym with | none => simp [ExceptOkEq] | some v => cases v with
              | buf _ => simp only [RuntimeVal.asBuf?]; exact exceptOkEq_refl _
              | _ => simp [RuntimeVal.asBuf?, ExceptOkEq]
          | _ => simp [renameExpr, renameExprOptList, evalExpr, ExceptOkEq]
        | cons c _ => cases c <;> simp [renameExpr, renameExprOptList, evalExpr, ExceptOkEq]
  | semaphoreInit =>
    cases args with
    | nil => simp [renameExpr, renameExprOptList, evalExpr, ExceptOkEq]
    | cons o1 r1 => cases o1 with
      | none => simp [renameExpr, renameExprOptList, evalExpr, ExceptOkEq]
      | some semE => cases r1 with
        | nil => simp [renameExpr, renameExprOptList, evalExpr, ExceptOkEq]
        | cons o2 r2 => cases r2 with
          | cons c _ => cases o2 <;> cases c <;> simp [renameExpr, renameExprOptList, evalExpr, ExceptOkEq]
          | nil => cases o2 with
            | none =>
              simp only [renameExpr, renameExprOptList, exprOptListHasVar, Bool.or_false,
                exprOptListFreeVars, List.append_nil, evalExpr] at hNo hRel ⊢
              exact exceptOkEq_bind (ih semE (by simp at hle; omega) hT hNo hRel) fun _ => exceptOkEq_refl _
            | some cE =>
              simp only [renameExpr, renameExprOptList, exprOptListHasVar, Bool.or_false,
                Bool.or_eq_false_iff, exprOptListFreeVars, List.append_nil, evalExpr] at hNo hRel ⊢
              refine exceptOkEq_bind (ih semE (by simp at hle; omega) hT hNo.1 (envRenRel_append_left hRel)) fun q => ?_
              cases q.1 with
              | ptr opt => cases opt with
                | none => exact exceptOkEq_refl _
                | some bp =>
                  dsimp only [bind, Except.bind]
                  exact exceptOkEq_bind (ih cE (by simp at hle; omega) (st := q.2) hT hNo.2 (envRenRel_append_right hRel)) fun _ => exceptOkEq_refl _
              | _ => exact exceptOkEq_refl _
  | semaphoreSignal | semaphoreWait =>
    simp only [renameExpr, evalExpr]
    exact exceptOkEq_bind (evalSemPairs_renTargets_step ih args hle hT hNo hRel) fun _ => exceptOkEq_refl _
  | waitFor =>
    cases args with
    | nil => simp [renameExpr, renameExprOptList, evalExpr, ExceptOkEq]
    | cons o r => cases o with
      | none => simp [renameExpr, renameExprOptList, evalExpr, evalWaitForArgs, bind, Except.bind, ExceptOkEq]
      | some a =>
        simp only [renameExpr, renameExprOptList, evalExpr]
        exact exceptOkEq_bind (evalWaitForArgs_renTargets_step ih hle (st := st) hT hNo hRel) fun _ => exceptOkEq_refl _

end Step

private theorem evalExpr_renTargets_aux :
    ∀ (n : Nat) (e : Expr), sizeOf e < n → ∀ {ren : VarRen} {e₁ e₂ : Env} {st : RuntimeState},
      RenTargets newV ren → exprHasVar newV e = false → EnvRenRel (exprFreeVars e) ren e₁ e₂ →
      ExceptOkEq (evalExpr fnEnv td e₁ st (renameExpr ren e)) (evalExpr fnEnv td e₂ st e)
  | 0, _, h, _, _, _, _, _, _, _ => by omega
  | n + 1, e, hle, ren, e₁, e₂, st, hT, hNo, hRel => by
    have ih := evalExpr_renTargets_aux n
    cases e with
    | var sym =>
      simp only [renameExpr, evalExpr, hRel sym List.mem_cons_self]
      cases e₂ sym <;> simp [ExceptOkEq]
    | bufField sym fld =>
      rw [renameExpr, evalExpr, evalExpr]
      simp only [Env.lookupBuf, hRel sym List.mem_cons_self]
      cases e₂ sym with | none => simp [ExceptOkEq] | some v => cases v <;> simp [RuntimeVal.asBuf?, ExceptOkEq]
    | const _ | constBuf _ => simp [renameExpr, evalExpr, ExceptOkEq]
    | letE lets body =>
      simp only [exprHasVar, Bool.or_eq_false_iff] at hNo
      simp only [renameExpr, evalExpr]
      have hL := evalLetExprBindings_renTargets_step ih (bodyFVs := exprFreeVars body) (st := st) (by simp at hle; omega) hT hNo.1 hRel
      dsimp only at hL
      cases h1 : evalLetExprBindings fnEnv td e₁ st (renameExprLets ren lets).1 with
      | error _ => cases h2 : evalLetExprBindings fnEnv td e₂ st lets with
        | error _ => simp [bind, Except.bind, ExceptOkEq] | ok _ => simp [h1, h2] at hL
      | ok p1 => cases h2 : evalLetExprBindings fnEnv td e₂ st lets with
        | error _ => simp [h1, h2] at hL
        | ok p2 =>
          simp only [h1, h2] at hL; rcases hL with ⟨hStEq, hT', hRel'⟩
          simp only [bind, Except.bind, hStEq]
          exact ih body (by simp at hle; omega) (e₁ := p1.1) (e₂ := p2.1) (st := p2.2) hT' hNo.2 hRel'
    | binOp op a b =>
      simp only [exprHasVar, Bool.or_eq_false_iff] at hNo; simp only [exprFreeVars] at hRel
      simp only [renameExpr, evalExpr]
      exact exceptOkEq_bind (ih a (by simp at hle; omega) hT hNo.1 (envRenRel_append_left hRel)) fun q =>
        exceptOkEq_bind (ih b (by simp at hle; omega) (st := q.2) hT hNo.2 (envRenRel_append_right hRel)) fun _ => exceptOkEq_refl _
    | not a =>
      simp only [renameExpr, evalExpr]
      exact exceptOkEq_bind (ih a (by simp at hle; omega) hT hNo hRel) fun _ => exceptOkEq_refl _
    | select c t f =>
      simp only [exprHasVar, Bool.or_eq_false_iff] at hNo; simp only [exprFreeVars] at hRel
      simp only [renameExpr, evalExpr]
      exact exceptOkEq_bind (ih c (by simp at hle; omega) hT hNo.1.1 (envRenRel_append_left (envRenRel_append_left hRel))) fun q => by
        split
        · exact ih t (by simp at hle; omega) (st := q.2) hT hNo.1.2 (envRenRel_append_right (envRenRel_append_left hRel))
        · exact ih f (by simp at hle; omega) (st := q.2) hT hNo.2 (envRenRel_append_right hRel)
    | call fn args =>
      simp only [renameExpr, evalExpr]
      exact exceptOkEq_bind (evalIntExprList_renTargets_step ih (by simp at hle; omega) hT hNo hRel) fun _ => exceptOkEq_refl _
    | intrinsic fn args =>
      exact evalIntrinsic_renTargets_step ih (by simp at hle; omega) hT hNo hRel

theorem evalExpr_renTargets_okEq {e : Expr} {ren : VarRen} {e₁ e₂ : Env} {st : RuntimeState}
    (hT : RenTargets newV ren) (hNo : exprHasVar newV e = false)
    (hRel : EnvRenRel (exprFreeVars e) ren e₁ e₂) :
    ExceptOkEq (evalExpr fnEnv td e₁ st (renameExpr ren e)) (evalExpr fnEnv td e₂ st e) :=
  evalExpr_renTargets_aux (sizeOf e + 1) e (Nat.lt_succ_self _) hT hNo hRel

theorem evalLetExprBindings_renTargets {lets : List (Var × Expr)} {bodyFVs : List Var}
    {ren : VarRen} {e₁ e₂ : Env} {st : RuntimeState}
    (hT : RenTargets newV ren) (hNo : exprLetsHasVar newV lets = false)
    (hRel : EnvRenRel (exprLetsFreeVars lets bodyFVs) ren e₁ e₂) :
    let (lets', ren') := renameExprLets ren lets
    match evalLetExprBindings fnEnv td e₁ st lets', evalLetExprBindings fnEnv td e₂ st lets with
    | .ok (e₁', st₁), .ok (e₂', st₂) => st₁ = st₂ ∧ RenTargets newV ren' ∧ EnvRenRel bodyFVs ren' e₁' e₂'
    | .error _, .error _ => True
    | _, _ => False :=
  evalLetExprBindings_renTargets_step (evalExpr_renTargets_aux (sizeOf lets)) le_rfl hT hNo hRel

theorem evalIntExpr_renTargets_okEq {e : Expr} {ren : VarRen} {e₁ e₂ : Env} {st : RuntimeState}
    (hT : RenTargets newV ren) (hNo : exprHasVar newV e = false)
    (hRel : EnvRenRel (exprFreeVars e) ren e₁ e₂) :
    ExceptOkEq (evalIntExpr fnEnv td e₁ st (renameExpr ren e)) (evalIntExpr fnEnv td e₂ st e) :=
  exceptOkEq_bind (evalExpr_renTargets_okEq hT hNo hRel) fun _ => exceptOkEq_refl _

theorem evalOptIntExpr_renTargets_okEq {o : Option Expr} {ren : VarRen} {e₁ e₂ : Env} {st : RuntimeState} {d : Int}
    (hT : RenTargets newV ren) (hNo : optExprHasVar newV o = false)
    (hRel : EnvRenRel (optExprFreeVars o) ren e₁ e₂) :
    ExceptOkEq (evalOptIntExpr fnEnv td e₁ st (renameOptExpr ren o) d) (evalOptIntExpr fnEnv td e₂ st o d) := by
  cases o with
  | none => exact exceptOkEq_refl _
  | some e => exact evalIntExpr_renTargets_okEq hT hNo hRel

theorem evalIntExprList_renTargets_okEq {es : List Expr} {ren : VarRen} {e₁ e₂ : Env} {st : RuntimeState}
    (hT : RenTargets newV ren) (hNo : exprListHasVar newV es = false)
    (hRel : EnvRenRel (exprListFreeVars es) ren e₁ e₂) :
    ExceptOkEq (evalIntExprList fnEnv td e₁ st (renameExprList ren es)) (evalIntExprList fnEnv td e₂ st es) :=
  evalIntExprList_renTargets_step (evalExpr_renTargets_aux (sizeOf es)) le_rfl hT hNo hRel

theorem evalOptIntExprList_renTargets_okEq {es : List (Option Expr)} {ren : VarRen} {e₁ e₂ : Env} {st : RuntimeState}
    (hT : RenTargets newV ren) (hNo : exprOptListHasVar newV es = false)
    (hRel : EnvRenRel (exprOptListFreeVars es) ren e₁ e₂) :
    ExceptOkEq (evalOptIntExprList fnEnv td e₁ st (renameExprOptList ren es)) (evalOptIntExprList fnEnv td e₂ st es) :=
  evalOptIntExprList_renTargets_step (evalExpr_renTargets_aux (sizeOf es)) le_rfl hT hNo hRel

theorem evalIntervalExpr_renTargets_okEq {iv : IntervalExpr} {ren : VarRen} {e₁ e₂ : Env} {st : RuntimeState}
    (hT : RenTargets newV ren) (hNo : intervalHasVar newV iv = false)
    (hRel : EnvRenRel (intervalFreeVars iv) ren e₁ e₂) :
    ExceptOkEq (evalIntervalExpr fnEnv td e₁ st (renameIntervalExpr ren iv)) (evalIntervalExpr fnEnv td e₂ st iv) := by
  simp only [intervalHasVar, Bool.or_eq_false_iff] at hNo; unfold intervalFreeVars at hRel
  rcases iv with ⟨_ | lo, _ | hi⟩ <;> try exact exceptOkEq_refl _
  exact exceptOkEq_bind (evalIntExpr_renTargets_okEq hT hNo.1 (envRenRel_append_left hRel)) fun q =>
    exceptOkEq_bind (evalIntExpr_renTargets_okEq (st := q.2) hT hNo.2 (envRenRel_append_right hRel)) fun _ => exceptOkEq_refl _

theorem evalIntervalExprWithDefault_renTargets_okEq {iv : IntervalExpr} {ren : VarRen} {e₁ e₂ : Env}
    {st : RuntimeState} {defIv : Interval}
    (hT : RenTargets newV ren) (hNo : intervalHasVar newV iv = false)
    (hRel : EnvRenRel (intervalFreeVars iv) ren e₁ e₂) :
    ExceptOkEq (evalIntervalExprWithDefault fnEnv td e₁ st (renameIntervalExpr ren iv) defIv)
               (evalIntervalExprWithDefault fnEnv td e₂ st iv defIv) := by
  simp only [intervalHasVar, Bool.or_eq_false_iff] at hNo; unfold intervalFreeVars at hRel
  exact exceptOkEq_bind (evalOptIntExpr_renTargets_okEq hT hNo.1 (envRenRel_append_left hRel)) fun q =>
    exceptOkEq_bind (evalOptIntExpr_renTargets_okEq (st := q.2) hT hNo.2 (envRenRel_append_right hRel)) fun _ => exceptOkEq_refl _

theorem evalOptIntervalList_renTargets_okEq {bs : BoxExpr} {ren : VarRen} {e₁ e₂ : Env} {st : RuntimeState}
    (hT : RenTargets newV ren) (hNo : bs.any (intervalHasVar newV) = false)
    (hRel : EnvRenRel (intervalListFreeVars bs) ren e₁ e₂) :
    ExceptOkEq (evalOptIntervalList fnEnv td e₁ st (renameBoxExpr ren bs))
               (evalOptIntervalList fnEnv td e₂ st bs) := by
  unfold evalOptIntervalList renameBoxExpr
  suffices ∀ (acc : List (Option Int × Option Int)) (s : RuntimeState),
      ExceptOkEq
        ((bs.map (renameIntervalExpr ren)).foldlM (fun (a, s) iv => do let (p, s') ← evalOptIntervalExpr fnEnv td e₁ s iv; .ok (a ++ [p], s')) (acc, s))
        (bs.foldlM (fun (a, s) iv => do let (p, s') ← evalOptIntervalExpr fnEnv td e₂ s iv; .ok (a ++ [p], s')) (acc, s)) from this [] st
  induction bs with
  | nil => intro _ _; exact exceptOkEq_refl _
  | cons b rest ih =>
    intro acc s
    simp only [List.any_cons, Bool.or_eq_false_iff] at hNo
    simp only [intervalListFreeVars, List.flatMap_cons] at hRel
    simp only [List.map_cons, List.foldlM_cons]
    have hOne : ExceptOkEq (evalOptIntervalExpr fnEnv td e₁ s (renameIntervalExpr ren b))
        (evalOptIntervalExpr fnEnv td e₂ s b) := by
      have hN := Bool.or_eq_false_iff.mp hNo.1
      have hR := envRenRel_append_left hRel
      unfold evalOptIntervalExpr renameIntervalExpr
      rcases b with ⟨_ | lo, _ | hi⟩
      · exact exceptOkEq_refl _
      · dsimp only [renameOptExpr, bind, Except.bind]
        exact exceptOkEq_bind (evalIntExpr_renTargets_okEq hT hN.2 (by simpa [intervalFreeVars, optExprFreeVars] using hR)) fun _ => exceptOkEq_refl _
      · dsimp only [renameOptExpr, bind, Except.bind]
        exact exceptOkEq_bind (evalIntExpr_renTargets_okEq hT hN.1 (by simpa [intervalFreeVars, optExprFreeVars] using hR)) fun _ => exceptOkEq_refl _
      · dsimp only [renameOptExpr, bind, Except.bind]
        exact exceptOkEq_bind (evalIntExpr_renTargets_okEq hT hN.1 (envRenRel_append_left hR)) fun q =>
          exceptOkEq_bind (evalIntExpr_renTargets_okEq (st := q.2) hT hN.2 (envRenRel_append_right hR)) fun _ => exceptOkEq_refl _
    exact exceptOkEq_bind (exceptOkEq_bind hOne fun _ => exceptOkEq_refl _) fun q => ih hNo.2 (envRenRel_append_right hRel) q.1 q.2

theorem evalDimExprs_renTargets_okEq {ds : List DimExpr} {ren : VarRen} {e₁ e₂ : Env}
    {st : RuntimeState} {defSt defFold : Int}
    (hT : RenTargets newV ren) (hNo : ds.any (dimExprHasVar newV) = false)
    (hRel : EnvRenRel (dimExprListFreeVars ds) ren e₁ e₂) :
    ExceptOkEq (evalDimExprs fnEnv td e₁ st (renameDimExprs ren ds) defSt defFold)
               (evalDimExprs fnEnv td e₂ st ds defSt defFold) := by
  unfold evalDimExprs renameDimExprs
  suffices ∀ (acc : List DimVal) (s : RuntimeState),
      ExceptOkEq
        ((ds.map (renameDimExpr ren)).foldlM (fun (a, s) d => do let (dv, s') ← evalDimExpr fnEnv td e₁ s d defSt defFold; .ok (a ++ [dv], s')) (acc, s))
        (ds.foldlM (fun (a, s) d => do let (dv, s') ← evalDimExpr fnEnv td e₂ s d defSt defFold; .ok (a ++ [dv], s')) (acc, s)) from this [] st
  induction ds with
  | nil => intro _ _; exact exceptOkEq_refl _
  | cons d rest ih =>
    intro acc s
    simp only [List.any_cons, Bool.or_eq_false_iff] at hNo
    simp only [dimExprListFreeVars, List.flatMap_cons] at hRel
    simp only [List.map_cons, List.foldlM_cons]
    have hD : ExceptOkEq (evalDimExpr fnEnv td e₁ s (renameDimExpr ren d) defSt defFold)
        (evalDimExpr fnEnv td e₂ s d defSt defFold) := by
      have hN := hNo.1; simp only [dimExprHasVar, Bool.or_eq_false_iff] at hN
      have hR := envRenRel_append_left hRel; unfold dimExprFreeVars at hR
      unfold evalDimExpr renameDimExpr
      exact exceptOkEq_bind (evalIntervalExpr_renTargets_okEq hT hN.1.1 (envRenRel_append_left (envRenRel_append_left hR))) fun q1 =>
        exceptOkEq_bind (evalOptIntExpr_renTargets_okEq (st := q1.2) hT hN.1.2 (envRenRel_append_right (envRenRel_append_left hR))) fun q2 =>
          exceptOkEq_bind (evalOptIntExpr_renTargets_okEq (st := q2.2) hT hN.2 (envRenRel_append_right hR)) fun _ => exceptOkEq_refl _
    exact exceptOkEq_bind (exceptOkEq_bind hD fun _ => exceptOkEq_refl _) fun q => ih hNo.2 (envRenRel_append_right hRel) q.1 q.2

theorem execCopyStmt_renTargets_okEq {srcBuf dstBuf : BufferVal} {padBuf? : Option BufferVal}
    {srcX : List Expr} {dstX : List Var} {ren : VarRen} {e₁ e₂ : Env} {st : RuntimeState}
    (hT : RenTargets newV ren) (hDstNo : dstX.any (· == newV) = false)
    (hSrcNo : exprListHasVar newV srcX = false)
    (hRel : EnvRenRel ((exprListFreeVars srcX).filter fun v => !(v ∈ dstX)) ren e₁ e₂) :
    ExceptOkEq
      (execCopyStmt fnEnv td e₁ st srcBuf (renameExprList (dstX.foldl (fun r v => r.set v v) ren) srcX) dstBuf dstX padBuf?)
      (execCopyStmt fnEnv td e₂ st srcBuf srcX dstBuf dstX padBuf?) := by
  have hFoldT : ∀ (ds : List Var) (r : VarRen), RenTargets newV r → RenTargets newV (ds.foldl (fun a v => a.set v v) r) := by
    intro ds; induction ds with | nil => exact fun _ h => h | cons d rs ih => exact fun r h => ih _ (renTargets_set_self h d)
  have hBind : ∀ c, EnvRenRel (exprListFreeVars srcX) (dstX.foldl (fun r v => r.set v v) ren)
      (bindOutputCoords e₁ dstX c) (bindOutputCoords e₂ dstX c) := by
    intro c
    suffices ∀ (ps : List (Var × Nat)) (r : VarRen) (a₁ a₂ : Env),
        RenTargets newV r → (ps.map Prod.fst).any (· == newV) = false →
        EnvRenRel ((exprListFreeVars srcX).filter fun v => !(v ∈ ps.map Prod.fst)) r a₁ a₂ →
        EnvRenRel (exprListFreeVars srcX) (ps.foldl (fun acc p => acc.set p.1 p.1) r)
          (ps.foldl (fun e (v, i) => e.set v (.int (c.getD i 0))) a₁)
          (ps.foldl (fun e (v, i) => e.set v (.int (c.getD i 0))) a₂) by
      have hZ : dstX.zipIdx.map Prod.fst = dstX := by
        suffices ∀ (xs : List Var) (k : Nat), (xs.zipIdx k).map Prod.fst = xs from this dstX 0
        intro xs; induction xs with | nil => intro _; rfl | cons _ rs ih => intro k; exact congrArg _ (ih (k + 1))
      have hF : dstX.zipIdx.foldl (fun acc p => acc.set p.1 p.1) ren = dstX.foldl (fun r v => r.set v v) ren := by
        suffices ∀ (xs : List Var) (k : Nat) (r : VarRen),
            (xs.zipIdx k).foldl (fun acc p => acc.set p.1 p.1) r = xs.foldl (fun acc v => acc.set v v) r from this dstX 0 ren
        intro xs; induction xs with | nil => intro _ _; rfl | cons x rs ih => intro k r; exact ih (k + 1) _
      rw [← hF]; exact this dstX.zipIdx ren e₁ e₂ hT (by rwa [hZ]) (by rwa [hZ])
    intro ps; induction ps with
    | nil => intro r a₁ a₂ _ _ hA; exact envRenRel_mono (fun x hx => List.mem_filter.mpr ⟨hx, by simp⟩) hA
    | cons p rest ih =>
      rcases p with ⟨d, idx⟩; intro r a₁ a₂ hTr hPNo hA
      simp only [List.map_cons, List.any_cons, Bool.or_eq_false_iff, beq_eq_false_iff_ne] at hPNo
      simp only [List.foldl_cons]
      refine ih _ _ _ (renTargets_set_self hTr d) hPNo.2
        (envRenRel_set_fresh (fun x _ hxd => renTargets_fresh hTr hPNo.1 hxd) (envRenRel_mono (fun x hx => ?_) hA))
      simp only [List.mem_filter, bne_iff_ne, Bool.not_eq_true', decide_eq_false_iff_not, List.map_cons, List.mem_cons, not_or] at hx ⊢
      exact ⟨hx.1.1, hx.2, hx.1.2⟩
  have hFoldM : ∀ (cs : List Coord) (f₁ f₂ : RuntimeState → Coord → Except EvalError RuntimeState) (s : RuntimeState),
      (∀ curSt c, ExceptOkEq (f₁ curSt c) (f₂ curSt c)) → ExceptOkEq (cs.foldlM f₁ s) (cs.foldlM f₂ s) := by
    intro cs; induction cs with
    | nil => intros; exact exceptOkEq_refl _
    | cons c rest ih => intro f₁ f₂ s hf; simp only [List.foldlM_cons]; exact exceptOkEq_bind (hf s c) fun s' => ih f₁ f₂ s' hf
  unfold execCopyStmt; dsimp only; split
  · exact exceptOkEq_refl _
  · exact hFoldM _ _ _ st fun curSt c =>
      exceptOkEq_bind (evalIntExprList_renTargets_okEq (hFoldT dstX ren hT) hSrcNo (hBind c)) fun _ => exceptOkEq_refl _

end RenTargetsEval

/-! ### Section 4: Bidirectional `EvalStmt` Equivalence for `substVarStmt` -/

section SubstVarEval
variable {rtEnv : RuntimeOpEnv} {newV : Var}

private theorem substVar_loopIters_iff {sym : Var} {body body' : Stmt}
    {envOpt envOrig : Env} {iters : List Int} {st : RuntimeState} {out : EvalOutcome}
    (hB : ∀ i s o, EvalStmt rtEnv (envOpt.set sym (.int i)) s body' o ↔ EvalStmt rtEnv (envOrig.set sym (.int i)) s body o) :
    EvalLoopIters rtEnv envOpt st sym body' iters out ↔ EvalLoopIters rtEnv envOrig st sym body iters out := by
  induction iters generalizing st with
  | nil => exact ⟨fun h => by cases h; exact .nil .., fun h => by cases h; exact .nil ..⟩
  | cons i rest ih =>
    exact ⟨fun h => by cases h with | cons_ok h1 h2 => exact .cons_ok ((hB i st _).mp h1) (ih.mp h2) | cons_fail h1 => exact .cons_fail ((hB i st _).mp h1),
           fun h => by cases h with | cons_ok h1 h2 => exact .cons_ok ((hB i st _).mpr h1) (ih.mpr h2) | cons_fail h1 => exact .cons_fail ((hB i st _).mpr h1)⟩

private theorem substVar_bindStep_eval {ren : VarRen} {envOpt envOrig : Env}
    {sym : Var} {body : Stmt} {extra : List Var}
    (hT : RenTargets newV ren) (hNe : sym ≠ newV)
    (hRel : EnvRenRel (extra ++ (stmtFreeVars body).filter (· != sym)) ren envOpt envOrig)
    (hBody : ∀ {ren' e₁ e₂ s o}, RenTargets newV ren' → EnvRenRel (stmtFreeVars body) ren' e₁ e₂ →
      (EvalStmt rtEnv e₁ s (substVarStmtAux ren' body) o ↔ EvalStmt rtEnv e₂ s body o)) :
    ∀ val s o,
      EvalStmt rtEnv (envOpt.set sym val) s (substVarStmtAux (ren.set sym sym) body) o ↔
      EvalStmt rtEnv (envOrig.set sym val) s body o := fun _ _ _ =>
  hBody (renTargets_set_self hT sym)
    (envRenRel_set_fresh (fun _ _ hxs => renTargets_fresh hT hNe hxs) (envRenRel_append_right hRel))

private theorem substVarStmtListAux_eval_step {n : Nat}
    (ih : ∀ (s : Stmt), sizeOf s < n → ∀ {ren envOpt envOrig st out},
      stmtHasNoClosures s = true → RenTargets newV ren → stmtHasVar newV s = false →
      EnvRenRel (stmtFreeVars s) ren envOpt envOrig →
      (EvalStmt rtEnv envOpt st (substVarStmtAux ren s) out ↔ EvalStmt rtEnv envOrig st s out))
    {ss : List Stmt} {ren : VarRen} {envOpt envOrig : Env} {st : RuntimeState} {out : EvalOutcome}
    (hle : sizeOf ss ≤ n) (hNC : stmtListHasNoClosures ss = true) (hT : RenTargets newV ren)
    (hNo : stmtListHasVar newV ss = false) (hRel : EnvRenRel (stmtListFreeVars ss) ren envOpt envOrig) :
    EvalStmts rtEnv envOpt st (substVarStmtListAux ren ss) out ↔ EvalStmts rtEnv envOrig st ss out := by
  induction ss generalizing st with
  | nil => exact ⟨fun h => by cases h; exact .nil .., fun h => by cases h; exact .nil ..⟩
  | cons s rest ihL =>
    simp only [stmtListHasNoClosures, Bool.and_eq_true] at hNC; simp only [stmtListHasVar, Bool.or_eq_false_iff] at hNo; simp only [stmtListFreeVars] at hRel
    have hS : ∀ o, EvalStmt rtEnv envOpt st (substVarStmtAux ren s) o ↔ EvalStmt rtEnv envOrig st s o := fun _ =>
      ih s (by simp at hle; omega) hNC.1 hT hNo.1 (envRenRel_append_left hRel)
    have hR : ∀ s0, EvalStmts rtEnv envOpt s0 (substVarStmtListAux ren rest) out ↔ EvalStmts rtEnv envOrig s0 rest out := fun _ =>
      ihL (by simp at hle; omega) hNC.2 hNo.2 (envRenRel_append_right hRel)
    exact ⟨fun h => by cases h with | cons_ok a b => exact .cons_ok ((hS _).mp a) ((hR _).mp b) | cons_fail a => exact .cons_fail ((hS _).mp a),
           fun h => by cases h with | cons_ok a b => exact .cons_ok ((hS _).mpr a) ((hR _).mpr b) | cons_fail a => exact .cons_fail ((hS _).mpr a)⟩

theorem substVarStmtAux_eval_iff_all :
    (∀ (s : Stmt) {ren : VarRen} {envOpt envOrig : Env} {st : RuntimeState} {out : EvalOutcome},
      stmtHasNoClosures s = true → RenTargets newV ren → stmtHasVar newV s = false →
      EnvRenRel (stmtFreeVars s) ren envOpt envOrig →
      (EvalStmt rtEnv envOpt st (substVarStmtAux ren s) out ↔ EvalStmt rtEnv envOrig st s out)) ∧
    (∀ (ss : List Stmt) {ren : VarRen} {envOpt envOrig : Env} {st : RuntimeState} {out : EvalOutcome},
      stmtListHasNoClosures ss = true → RenTargets newV ren → stmtListHasVar newV ss = false →
      EnvRenRel (stmtListFreeVars ss) ren envOpt envOrig →
      (EvalStmts rtEnv envOpt st (substVarStmtListAux ren ss) out ↔ EvalStmts rtEnv envOrig st ss out)) := by
  suffices h : ∀ (n : Nat) (s : Stmt), sizeOf s < n → ∀ {ren envOpt envOrig st out},
      stmtHasNoClosures s = true → RenTargets newV ren → stmtHasVar newV s = false →
      EnvRenRel (stmtFreeVars s) ren envOpt envOrig →
      (EvalStmt rtEnv envOpt st (substVarStmtAux ren s) out ↔ EvalStmt rtEnv envOrig st s out) by
    exact ⟨fun s => h (sizeOf s + 1) s (Nat.lt_succ_self _),
      fun ss => substVarStmtListAux_eval_step (h (sizeOf ss)) le_rfl⟩
  intro n; induction n with
  | zero => intro _ h; omega
  | succ n ih =>
    intro s hle ren envOpt envOrig st out hNC hT hNo hRel
    cases s with
    | nop => exact ⟨fun h => by cases h; exact .nop .., fun h => by cases h; exact .nop ..⟩
    | callStmt opId ins outs sc attrs =>
      simp only [stmtHasVar, Bool.or_eq_false_iff] at hNo; simp only [stmtFreeVars] at hRel
      have hIn := (lookupBuffers_map_ren_okEq (envRenRel_append_left (envRenRel_append_left hRel))).ok_iff
      have hOut := (lookupBuffers_map_ren_okEq (envRenRel_append_right (envRenRel_append_left hRel))).ok_iff
      have hSc := (evalIntExprList_renTargets_okEq (fnEnv := rtEnv.exprFns) (td := fun _ => true) (st := st) hT hNo.2 (envRenRel_append_right hRel)).ok_iff
      exact ⟨fun h => by cases h with | call_ok a b c d e => exact .call_ok ((hIn _).mp a) ((hOut _).mp b) ((hSc _).mp c) d e | call_fail a b c d e f => exact .call_fail ((hIn _).mp a) ((hOut _).mp b) ((hSc _).mp c) d e f,
             fun h => by cases h with | call_ok a b c d e => exact .call_ok ((hIn _).mpr a) ((hOut _).mpr b) ((hSc _).mpr c) d e | call_fail a b c d e f => exact .call_fail ((hIn _).mpr a) ((hOut _).mpr b) ((hSc _).mpr c) d e f⟩
    | copyStmt cid src srcX dst dstX pad? =>
      simp only [stmtHasVar, Bool.or_eq_false_iff] at hNo; simp only [stmtFreeVars] at hRel
      have hSrc : envOpt.lookupBuf (ren src) = envOrig.lookupBuf src := by simp only [Env.lookupBuf, hRel src (by simp)]
      have hDst : envOpt.lookupBuf (ren dst) = envOrig.lookupBuf dst := by simp only [Env.lookupBuf, hRel dst (by simp)]
      have hPad : ∀ pv, pad? = some pv → envOpt.lookupBuf (ren pv) = envOrig.lookupBuf pv := fun pv hp => by simp only [Env.lookupBuf, hRel pv (by simp [hp])]
      have hCp := fun sb db pb? => (execCopyStmt_renTargets_okEq (fnEnv := rtEnv.exprFns) (td := fun _ => true) (st := st) (srcBuf := sb) (dstBuf := db) (padBuf? := pb?) hT hNo.1.2 hNo.2 (envRenRel_append_right hRel)).ok_iff
      exact ⟨fun h => by cases h with | copy_ok hs hd hp he => refine .copy_ok (hSrc ▸ hs) (hDst ▸ hd) ?_ ((hCp _ _ _ _).mp he); cases pad? with | none => exact hp | some pv => rcases hp with ⟨pb, hpb, rfl⟩; exact ⟨pb, hPad pv rfl ▸ hpb, rfl⟩,
             fun h => by cases h with | copy_ok hs hd hp he => refine .copy_ok (hSrc.symm ▸ hs) (hDst.symm ▸ hd) ?_ ((hCp _ _ _ _).mpr he); cases pad? with | none => exact hp | some pv => rcases hp with ⟨pb, hpb, rfl⟩; exact ⟨pb, (hPad pv rfl).symm ▸ hpb, rfl⟩⟩
    | letStmt lets body isCl isCo maxS =>
      cases isCl with
      | true => simp [stmtHasNoClosures] at hNC
      | false =>
        simp only [stmtHasNoClosures, Bool.not_false, Bool.true_and] at hNC
        simp only [stmtHasVar, Bool.or_eq_false_iff] at hNo; simp only [stmtFreeVars, Bool.false_eq_true, ↓reduceIte] at hRel
        have hEv := evalLetExprBindings_renTargets (fnEnv := rtEnv.exprFns) (td := fun _ => true) (bodyFVs := stmtFreeVars body) (st := st) hT hNo.1 hRel
        simp only [substVarStmtAux, Bool.false_eq_true, ↓reduceIte]
        constructor
        · intro h; cases h with | let_stmt hL hB =>
          dsimp only at hEv; rw [hL] at hEv
          cases h2 : evalLetExprBindings rtEnv.exprFns (fun _ => true) envOrig st lets with
          | error _ => simp [h2] at hEv
          | ok q => simp only [h2] at hEv; rcases hEv with ⟨rfl, hT', hR'⟩; exact .let_stmt h2 ((ih body (by simp at hle; omega) hNC hT' hNo.2 hR').mp hB)
        · intro h; cases h with | let_stmt hL hB =>
          dsimp only at hEv; rw [hL] at hEv
          cases h1 : evalLetExprBindings rtEnv.exprFns (fun _ => true) envOpt st (renameExprLets ren lets).1 with
          | error _ => simp [h1] at hEv
          | ok q => simp only [h1] at hEv; rcases hEv with ⟨rfl, hT', hR'⟩; exact .let_stmt h1 ((ih body (by simp at hle; omega) hNC hT' hNo.2 hR').mpr hB)
    | block ss =>
      have hSS := substVarStmtListAux_eval_step ih (st := st) (out := out) (by simp at hle; omega) hNC hT hNo hRel
      exact ⟨fun h => by cases h with | block hs => exact .block (hSS.mp hs), fun h => by cases h with | block hs => exact .block (hSS.mpr hs)⟩
    | loop sym mw bounds step? body =>
      simp only [stmtHasVar, Bool.or_eq_false_iff, beq_eq_false_iff_ne] at hNo; simp only [stmtFreeVars] at hRel
      have hMw := (evalIntExpr_renTargets_okEq (fnEnv := rtEnv.exprFns) (td := fun _ => true) (st := st) hT hNo.1.1.1.2 (envRenRel_append_left (envRenRel_append_left (envRenRel_append_left hRel)))).ok_iff
      have hBd := fun s0 p => (evalIntervalExpr_renTargets_okEq (fnEnv := rtEnv.exprFns) (td := fun _ => true) (st := s0) hT hNo.1.1.2 (envRenRel_append_right (envRenRel_append_left (envRenRel_append_left hRel)))).ok_iff p
      have hSt := fun s0 d p => (evalOptIntExpr_renTargets_okEq (fnEnv := rtEnv.exprFns) (td := fun _ => true) (st := s0) (d := d) hT hNo.1.2 (envRenRel_append_right (envRenRel_append_left hRel))).ok_iff p
      have hIter := substVar_bindStep_eval hT hNo.1.1.1.1 hRel (fun hT' hR' => ih body (by simp at hle; omega) hNC hT' hNo.2 hR')
      exact ⟨fun h => by cases h with | loop a b c d e => exact .loop ((hMw _).mp a) ((hBd _ _).mp b) ((hSt _ _ _).mp c) d ((substVar_loopIters_iff (fun i => hIter (.int i))).mp e),
             fun h => by cases h with | loop a b c d e => exact .loop ((hMw _).mpr a) ((hBd _ _).mpr b) ((hSt _ _ _).mpr c) d ((substVar_loopIters_iff (fun i => hIter (.int i))).mpr e)⟩
    | allocate sym storage es dims body =>
      simp only [stmtHasVar, Bool.or_eq_false_iff, beq_eq_false_iff_ne] at hNo; simp only [stmtFreeVars] at hRel
      have hEs := (evalIntExpr_renTargets_okEq (fnEnv := rtEnv.exprFns) (td := fun _ => true) (st := st) hT hNo.1.1.2 (envRenRel_append_left (envRenRel_append_left hRel))).ok_iff
      have hDm := fun s0 ds df p => (evalDimExprs_renTargets_okEq (fnEnv := rtEnv.exprFns) (td := fun _ => true) (st := s0) (defSt := ds) (defFold := df) hT hNo.1.2 (envRenRel_append_right (envRenRel_append_left hRel))).ok_iff p
      have hBd := substVar_bindStep_eval hT hNo.1.1.1 hRel (fun hT' hR' => ih body (by simp at hle; omega) hNC hT' hNo.2 hR')
      exact ⟨fun h => by cases h with | allocate_ok a b c d e f => exact .allocate_ok ((hEs _).mp a) ((hDm _ _ _ _).mp b) c d e ((hBd _ _ _).mp f) | allocate_fail a b c => exact .allocate_fail ((hEs _).mp a) ((hDm _ _ _ _).mp b) c,
             fun h => by cases h with | allocate_ok a b c d e f => exact .allocate_ok ((hEs _).mpr a) ((hDm _ _ _ _).mpr b) c d e ((hBd _ _ _).mpr f) | allocate_fail a b c => exact .allocate_fail ((hEs _).mpr a) ((hDm _ _ _ _).mpr b) c⟩
    | makeBuffer sym base? es? dims body =>
      simp only [stmtHasVar, Bool.or_eq_false_iff, beq_eq_false_iff_ne] at hNo; simp only [stmtFreeVars] at hRel
      have hEs := fun s0 d p => (evalOptIntExpr_renTargets_okEq (fnEnv := rtEnv.exprFns) (td := fun _ => true) (st := s0) (d := d) hT hNo.1.1.2 (envRenRel_append_right (envRenRel_append_left (envRenRel_append_left hRel)))).ok_iff p
      have hDm := fun s0 ds df p => (evalDimExprs_renTargets_okEq (fnEnv := rtEnv.exprFns) (td := fun _ => true) (st := s0) (defSt := ds) (defFold := df) hT hNo.1.2 (envRenRel_append_right (envRenRel_append_left hRel))).ok_iff p
      have hBd := substVar_bindStep_eval hT hNo.1.1.1.1 hRel (fun hT' hR' => ih body (by simp at hle; omega) hNC hT' hNo.2 hR')
      cases base? with
      | none =>
        exact ⟨fun h => by cases h with | makeBuffer_ok a b c d e f => exact .makeBuffer_ok ((hEs _ _ _).mp a) b ((hDm _ _ _ _).mp c) d e ((hBd _ _ _).mp f) | makeBuffer_fail a b c d e => exact .makeBuffer_fail ((hEs _ _ _).mp a) b ((hDm _ _ _ _).mp c) d e,
               fun h => by cases h with | makeBuffer_ok a b c d e f => exact .makeBuffer_ok ((hEs _ _ _).mpr a) b ((hDm _ _ _ _).mpr c) d e ((hBd _ _ _).mpr f) | makeBuffer_fail a b c d e => exact .makeBuffer_fail ((hEs _ _ _).mpr a) b ((hDm _ _ _ _).mpr c) d e⟩
      | some be =>
        have hBe := fun s0 p => (evalExpr_renTargets_okEq (fnEnv := rtEnv.exprFns) (td := fun _ => true) (st := s0) hT hNo.1.1.1.2 (envRenRel_append_left (envRenRel_append_left (envRenRel_append_left hRel)))).ok_iff p
        exact ⟨fun h => by cases h with | makeBuffer_ok a b c d e f => rcases b with ⟨bv, hbv, rfl⟩; exact .makeBuffer_ok ((hEs _ _ _).mp a) ⟨bv, (hBe _ _).mp hbv, rfl⟩ ((hDm _ _ _ _).mp c) d e ((hBd _ _ _).mp f) | makeBuffer_fail a b c d e => rcases b with ⟨bv, hbv, rfl⟩; exact .makeBuffer_fail ((hEs _ _ _).mp a) ⟨bv, (hBe _ _).mp hbv, rfl⟩ ((hDm _ _ _ _).mp c) d e,
               fun h => by cases h with | makeBuffer_ok a b c d e f => rcases b with ⟨bv, hbv, rfl⟩; exact .makeBuffer_ok ((hEs _ _ _).mpr a) ⟨bv, (hBe _ _).mpr hbv, rfl⟩ ((hDm _ _ _ _).mpr c) d e ((hBd _ _ _).mpr f) | makeBuffer_fail a b c d e => rcases b with ⟨bv, hbv, rfl⟩; exact .makeBuffer_fail ((hEs _ _ _).mpr a) ⟨bv, (hBe _ _).mpr hbv, rfl⟩ ((hDm _ _ _ _).mpr c) d e⟩
    | cloneBuffer sym src body =>
      simp only [stmtHasVar, Bool.or_eq_false_iff, beq_eq_false_iff_ne] at hNo; simp only [stmtFreeVars] at hRel
      have hSrc : envOpt.lookupBuf (ren src) = envOrig.lookupBuf src := by simp only [Env.lookupBuf, hRel src List.mem_cons_self]
      have hBd := substVar_bindStep_eval (extra := [src]) hT hNo.1.1 hRel (fun hT' hR' => ih body (by simp at hle; omega) hNC hT' hNo.2 hR')
      exact ⟨fun h => by cases h with | cloneBuffer a b => exact .cloneBuffer (hSrc ▸ a) ((hBd _ _ _).mp b), fun h => by cases h with | cloneBuffer a b => exact .cloneBuffer (hSrc.symm ▸ a) ((hBd _ _ _).mpr b)⟩
    | cropBuffer sym src bounds body =>
      simp only [stmtHasVar, Bool.or_eq_false_iff, beq_eq_false_iff_ne] at hNo; simp only [stmtFreeVars] at hRel
      have hSrc : envOpt.lookupBuf (ren src) = envOrig.lookupBuf src := by simp only [Env.lookupBuf, hRel src List.mem_cons_self]
      have hEv := (evalOptIntervalList_renTargets_okEq (fnEnv := rtEnv.exprFns) (td := fun _ => true) (st := st) hT hNo.1.2 (fun x hx => hRel x (List.mem_cons_of_mem _ (List.mem_append_left _ hx)))).ok_iff
      have hBd := substVar_bindStep_eval (extra := src :: intervalListFreeVars bounds) hT hNo.1.1.1 hRel (fun hT' hR' => ih body (by simp at hle; omega) hNC hT' hNo.2 hR')
      exact ⟨fun h => by cases h with | cropBuffer a b c => exact .cropBuffer (hSrc ▸ a) ((hEv _).mp b) ((hBd _ _ _).mp c), fun h => by cases h with | cropBuffer a b c => exact .cropBuffer (hSrc.symm ▸ a) ((hEv _).mpr b) ((hBd _ _ _).mpr c)⟩
    | cropDim sym src dim bounds body =>
      simp only [stmtHasVar, Bool.or_eq_false_iff, beq_eq_false_iff_ne] at hNo; simp only [stmtFreeVars] at hRel
      have hSrc : envOpt.lookupBuf (ren src) = envOrig.lookupBuf src := by simp only [Env.lookupBuf, hRel src List.mem_cons_self]
      have hEv := fun defIv p => (evalIntervalExprWithDefault_renTargets_okEq (fnEnv := rtEnv.exprFns) (td := fun _ => true) (st := st) (defIv := defIv) hT hNo.1.2 (fun x hx => hRel x (List.mem_cons_of_mem _ (List.mem_append_left _ hx)))).ok_iff p
      have hBd := substVar_bindStep_eval (extra := src :: intervalFreeVars bounds) hT hNo.1.1.1 hRel (fun hT' hR' => ih body (by simp at hle; omega) hNC hT' hNo.2 hR')
      exact ⟨fun h => by cases h with | cropDim a b c => exact .cropDim (hSrc ▸ a) ((hEv _ _).mp b) ((hBd _ _ _).mp c), fun h => by cases h with | cropDim a b c => exact .cropDim (hSrc.symm ▸ a) ((hEv _ _).mpr b) ((hBd _ _ _).mpr c)⟩
    | sliceBuffer sym src atCoords body =>
      simp only [stmtHasVar, Bool.or_eq_false_iff, beq_eq_false_iff_ne] at hNo; simp only [stmtFreeVars] at hRel
      have hSrc : envOpt.lookupBuf (ren src) = envOrig.lookupBuf src := by simp only [Env.lookupBuf, hRel src List.mem_cons_self]
      have hEv := (evalOptIntExprList_renTargets_okEq (fnEnv := rtEnv.exprFns) (td := fun _ => true) (st := st) hT hNo.1.2 (fun x hx => hRel x (List.mem_cons_of_mem _ (List.mem_append_left _ hx)))).ok_iff
      have hBd := substVar_bindStep_eval (extra := src :: exprOptListFreeVars atCoords) hT hNo.1.1.1 hRel (fun hT' hR' => ih body (by simp at hle; omega) hNC hT' hNo.2 hR')
      exact ⟨fun h => by cases h with | sliceBuffer a b c => exact .sliceBuffer (hSrc ▸ a) ((hEv _).mp b) ((hBd _ _ _).mp c), fun h => by cases h with | sliceBuffer a b c => exact .sliceBuffer (hSrc.symm ▸ a) ((hEv _).mpr b) ((hBd _ _ _).mpr c)⟩
    | sliceDim sym src dim atCoord body =>
      simp only [stmtHasVar, Bool.or_eq_false_iff, beq_eq_false_iff_ne] at hNo; simp only [stmtFreeVars] at hRel
      have hSrc : envOpt.lookupBuf (ren src) = envOrig.lookupBuf src := by simp only [Env.lookupBuf, hRel src List.mem_cons_self]
      have hEv := (evalIntExpr_renTargets_okEq (fnEnv := rtEnv.exprFns) (td := fun _ => true) (st := st) hT hNo.1.2 (fun x hx => hRel x (List.mem_cons_of_mem _ (List.mem_append_left _ hx)))).ok_iff
      have hBd := substVar_bindStep_eval (extra := src :: exprFreeVars atCoord) hT hNo.1.1.1 hRel (fun hT' hR' => ih body (by simp at hle; omega) hNC hT' hNo.2 hR')
      exact ⟨fun h => by cases h with | sliceDim a b c => exact .sliceDim (hSrc ▸ a) ((hEv _).mp b) ((hBd _ _ _).mp c), fun h => by cases h with | sliceDim a b c => exact .sliceDim (hSrc.symm ▸ a) ((hEv _).mpr b) ((hBd _ _ _).mpr c)⟩
    | transpose sym src dims body =>
      simp only [stmtHasVar, Bool.or_eq_false_iff, beq_eq_false_iff_ne] at hNo; simp only [stmtFreeVars] at hRel
      have hSrc : envOpt.lookupBuf (ren src) = envOrig.lookupBuf src := by simp only [Env.lookupBuf, hRel src List.mem_cons_self]
      have hBd := substVar_bindStep_eval (extra := [src]) hT hNo.1.1 hRel (fun hT' hR' => ih body (by simp at hle; omega) hNC hT' hNo.2 hR')
      exact ⟨fun h => by cases h with | transpose a b => exact .transpose (hSrc ▸ a) ((hBd _ _ _).mp b), fun h => by cases h with | transpose a b => exact .transpose (hSrc.symm ▸ a) ((hBd _ _ _).mpr b)⟩
    | async sym? task body =>
      simp only [stmtHasNoClosures, Bool.and_eq_true] at hNC; simp only [stmtHasVar, Bool.or_eq_false_iff] at hNo; simp only [stmtFreeVars] at hRel
      have hTk : ∀ o, EvalStmt rtEnv envOpt st (substVarStmtAux ren task) o ↔ EvalStmt rtEnv envOrig st task o := fun _ =>
        ih task (by simp at hle; omega) hNC.1 hT hNo.1.2 (envRenRel_append_left hRel)
      cases sym? with
      | none =>
        have hBd : ∀ s0 o, EvalStmt rtEnv envOpt s0 (substVarStmtAux ren body) o ↔ EvalStmt rtEnv envOrig s0 body o := fun _ _ =>
          ih body (by simp at hle; omega) hNC.2 hT hNo.2 (envRenRel_append_right hRel)
        exact ⟨fun h => by cases h with | async_seq a b => exact .async_seq ((hTk _).mp a) ((hBd _ _).mp b), fun h => by cases h with | async_seq a b => exact .async_seq ((hTk _).mpr a) ((hBd _ _).mpr b)⟩
      | some v =>
        have hBd := substVar_bindStep_eval (extra := stmtFreeVars task) hT (by simpa [Option.any] using hNo.1.1) hRel (fun hT' hR' => ih body (by simp at hle; omega) hNC.2 hT' hNo.2 hR')
        exact ⟨fun h => by cases h with | async_seq a b => exact .async_seq ((hTk _).mp a) ((hBd _ _ _).mp b), fun h => by cases h with | async_seq a b => exact .async_seq ((hTk _).mpr a) ((hBd _ _ _).mpr b)⟩
    | check cond =>
      have hEv := (evalExpr_renTargets_okEq (fnEnv := rtEnv.exprFns) (td := fun _ => true) (st := st) hT hNo hRel).ok_iff
      exact ⟨fun h => by cases h with | check_pass a b => exact .check_pass ((hEv _).mp a) b | check_fail a b => exact .check_fail ((hEv _).mp a) b,
             fun h => by cases h with | check_pass a b => exact .check_pass ((hEv _).mpr a) b | check_fail a b => exact .check_fail ((hEv _).mpr a) b⟩

/-- `exprHasVar newV e = false` implies `newV ∉ exprFreeVars e`. -/
private theorem not_mem_exprFreeVars_of_mentionsAnyVar_false :
    ∀ n : Nat,
      (∀ e : Expr, sizeOf e ≤ n → ∀ v, exprHasVar v e = false → v ∉ exprFreeVars e) ∧
      (∀ ls : List (Var × Expr), sizeOf ls ≤ n → ∀ v bodyFVs, exprLetsHasVar v ls = false → v ∉ bodyFVs → v ∉ exprLetsFreeVars ls bodyFVs) ∧
      (∀ es : List (Option Expr), sizeOf es ≤ n → ∀ v, exprOptListHasVar v es = false → v ∉ exprOptListFreeVars es) ∧
      (∀ es : List Expr, sizeOf es ≤ n → ∀ v, exprListHasVar v es = false → v ∉ exprListFreeVars es) := by
  intro n; induction n using Nat.strong_induction_on with
  | ind n ih =>
    refine ⟨?_, ?_, ?_, ?_⟩
    · intro e hle v hNo; cases e with
      | var sym | bufField sym _ => simp [exprHasVar, exprFreeVars] at hNo ⊢; exact Ne.symm hNo
      | const _ | constBuf _ => simp [exprFreeVars]
      | letE lets body =>
        simp only [exprHasVar, Bool.or_eq_false_iff] at hNo
        exact (ih _ (by simp at hle; omega)).2.1 lets le_rfl v _ hNo.1 ((ih _ (by simp at hle; omega)).1 body le_rfl v hNo.2)
      | binOp _ a b =>
        simp only [exprHasVar, Bool.or_eq_false_iff] at hNo; simp only [exprFreeVars, List.mem_append, not_or]
        exact ⟨(ih _ (by simp at hle; omega)).1 a le_rfl v hNo.1, (ih _ (by simp at hle; omega)).1 b le_rfl v hNo.2⟩
      | not a => exact (ih _ (by simp at hle; omega)).1 a le_rfl v hNo
      | select c t f =>
        simp only [exprHasVar, Bool.or_eq_false_iff] at hNo; simp only [exprFreeVars, List.mem_append, not_or]
        exact ⟨⟨(ih _ (by simp at hle; omega)).1 c le_rfl v hNo.1.1, (ih _ (by simp at hle; omega)).1 t le_rfl v hNo.1.2⟩, (ih _ (by simp at hle; omega)).1 f le_rfl v hNo.2⟩
      | intrinsic _ args => exact (ih _ (by simp at hle; omega)).2.2.1 args le_rfl v hNo
      | call _ args => exact (ih _ (by simp at hle; omega)).2.2.2 args le_rfl v hNo
    · intro ls hle v bodyFVs hNo hB; cases ls with
      | nil => exact hB
      | cons p rest =>
        rcases p with ⟨b, e⟩; simp only [exprLetsHasVar, Bool.or_eq_false_iff] at hNo
        simp only [exprLetsFreeVars, List.mem_append, List.mem_filter, not_or]
        exact ⟨(ih _ (by simp at hle; omega)).1 e le_rfl v hNo.1.2,
          fun h => (ih _ (by simp at hle; omega)).2.1 rest le_rfl v bodyFVs hNo.2 hB h.1⟩
    · intro es hle v hNo; cases es with
      | nil => simp [exprOptListFreeVars]
      | cons o rest => cases o with
        | none => exact (ih _ (by simp at hle; omega)).2.2.1 rest le_rfl v hNo
        | some e =>
          simp only [exprOptListHasVar, Bool.or_eq_false_iff] at hNo; simp only [exprOptListFreeVars, List.mem_append, not_or]
          exact ⟨(ih _ (by simp at hle; omega)).1 e le_rfl v hNo.1, (ih _ (by simp at hle; omega)).2.2.1 rest le_rfl v hNo.2⟩
    · intro es hle v hNo; cases es with
      | nil => simp [exprListFreeVars]
      | cons e rest =>
        simp only [exprListHasVar, Bool.or_eq_false_iff] at hNo; simp only [exprListFreeVars, List.mem_append, not_or]
        exact ⟨(ih _ (by simp at hle; omega)).1 e le_rfl v hNo.1, (ih _ (by simp at hle; omega)).2.2.2 rest le_rfl v hNo.2⟩

theorem not_mem_stmtFreeVars_of_mentionsAnyVar_false {v : Var} :
    (∀ s : Stmt, stmtHasVar v s = false → v ∉ stmtFreeVars s) ∧
    (∀ ss : List Stmt, stmtListHasVar v ss = false → v ∉ stmtListFreeVars ss) := by
  have hOpt : ∀ o, optExprHasVar v o = false → v ∉ optExprFreeVars o := by
    intro o h; cases o with | none => simp [optExprFreeVars] | some e => exact (not_mem_exprFreeVars_of_mentionsAnyVar_false (sizeOf e)).1 e le_rfl v h
  have hIv : ∀ iv, intervalHasVar v iv = false → v ∉ intervalFreeVars iv := fun iv h => by
    simp only [intervalHasVar, Bool.or_eq_false_iff] at h; simp only [intervalFreeVars, List.mem_append, not_or]
    exact ⟨hOpt _ h.1, hOpt _ h.2⟩
  have hDm : ∀ ds, ds.any (dimExprHasVar v) = false → v ∉ dimExprListFreeVars ds := fun ds h hm => by
    simp only [dimExprListFreeVars, List.mem_flatMap] at hm; rcases hm with ⟨d, hd, hmd⟩
    have hnd : dimExprHasVar v d = false := Bool.eq_false_iff.mpr ((List.any_eq_false.mp h) d hd)
    simp only [dimExprHasVar, Bool.or_eq_false_iff] at hnd; simp only [dimExprFreeVars, List.mem_append] at hmd
    rcases hmd with (h1 | h2) | h3
    · exact hIv d.bounds hnd.1.1 h1
    · exact hOpt d.stride hnd.1.2 h2
    · exact hOpt d.foldFactor hnd.2 h3
  have hBx : ∀ bs, bs.any (intervalHasVar v) = false → v ∉ intervalListFreeVars bs := fun bs h hm => by
    simp only [intervalListFreeVars, List.mem_flatMap] at hm; rcases hm with ⟨iv, hiv, hmiv⟩
    exact hIv iv (Bool.eq_false_iff.mpr ((List.any_eq_false.mp h) iv hiv)) hmiv
  suffices ∀ n : Nat,
      (∀ s : Stmt, sizeOf s ≤ n → stmtHasVar v s = false → v ∉ stmtFreeVars s) ∧
      (∀ ss : List Stmt, sizeOf ss ≤ n → stmtListHasVar v ss = false → v ∉ stmtListFreeVars ss) by
    exact ⟨fun s => (this (sizeOf s)).1 s le_rfl, fun ss => (this (sizeOf ss)).2 ss le_rfl⟩
  intro n; induction n using Nat.strong_induction_on with
  | ind n ih =>
    constructor
    · intro s hle hNo; cases s with
      | nop => simp [stmtFreeVars]
      | callStmt _ ins outs sc _ =>
        simp only [stmtHasVar, Bool.or_eq_false_iff] at hNo; simp only [stmtFreeVars, List.mem_append, not_or]
        exact ⟨⟨fun h => by simpa using (List.any_eq_false.mp hNo.1.1) v h, fun h => by simpa using (List.any_eq_false.mp hNo.1.2) v h⟩,
          (not_mem_exprFreeVars_of_mentionsAnyVar_false _).2.2.2 sc le_rfl v hNo.2⟩
      | copyStmt _ src srcX dst dstX pad? =>
        simp only [stmtHasVar, Bool.or_eq_false_iff, beq_eq_false_iff_ne] at hNo; simp only [stmtFreeVars, List.mem_append, List.mem_cons, List.not_mem_nil, or_false, List.mem_filter, not_or]
        refine ⟨⟨⟨Ne.symm hNo.1.1.1.1, Ne.symm hNo.1.1.1.2⟩, fun hp => by cases pad? with | none => simp at hp | some p => simp at hp; subst hp; simpa using hNo.1.1.2⟩,
          fun h => (not_mem_exprFreeVars_of_mentionsAnyVar_false _).2.2.2 srcX le_rfl v hNo.2 h.1⟩
      | letStmt lets body isCl _ _ =>
        simp only [stmtHasVar, Bool.or_eq_false_iff] at hNo; simp only [stmtFreeVars]
        split
        · simp only [List.mem_append, not_or]
          refine ⟨(not_mem_exprFreeVars_of_mentionsAnyVar_false _).2.1 lets le_rfl v [] hNo.1 (by simp), fun hm => ?_⟩
          obtain ⟨⟨b, e⟩, hp, rfl⟩ := List.mem_map.mp hm
          have hLNo := hNo.1
          clear ih hle hNo hm; revert hp hLNo; induction lets with
          | nil => intro hp _; simp at hp
          | cons q rs ihL =>
            intro hp hLNo
            simp only [exprLetsHasVar, Bool.or_eq_false_iff, beq_eq_false_iff_ne] at hLNo
            rcases List.mem_cons.mp hp with hEq | hM
            · cases hEq; exact hLNo.1.1 rfl
            · exact ihL hM hLNo.2
        · exact (not_mem_exprFreeVars_of_mentionsAnyVar_false _).2.1 lets le_rfl v _ hNo.1 ((ih _ (by simp at hle; omega)).1 body le_rfl hNo.2)
      | block ss => exact (ih _ (by simp at hle; omega)).2 ss le_rfl hNo
      | loop sym mw bounds step? body =>
        simp only [stmtHasVar, Bool.or_eq_false_iff] at hNo; simp only [stmtFreeVars, List.mem_append, List.mem_filter, not_or]
        exact ⟨⟨⟨(not_mem_exprFreeVars_of_mentionsAnyVar_false _).1 mw le_rfl v hNo.1.1.1.2, hIv bounds hNo.1.1.2⟩, hOpt step? hNo.1.2⟩,
          fun h => (ih _ (by simp at hle; omega)).1 body le_rfl hNo.2 h.1⟩
      | allocate sym _ es dims body =>
        simp only [stmtHasVar, Bool.or_eq_false_iff] at hNo; simp only [stmtFreeVars, List.mem_append, List.mem_filter, not_or]
        exact ⟨⟨(not_mem_exprFreeVars_of_mentionsAnyVar_false _).1 es le_rfl v hNo.1.1.2, hDm dims hNo.1.2⟩,
          fun h => (ih _ (by simp at hle; omega)).1 body le_rfl hNo.2 h.1⟩
      | makeBuffer sym base? es? dims body =>
        simp only [stmtHasVar, Bool.or_eq_false_iff] at hNo; simp only [stmtFreeVars, List.mem_append, List.mem_filter, not_or]
        exact ⟨⟨⟨hOpt base? hNo.1.1.1.2, hOpt es? hNo.1.1.2⟩, hDm dims hNo.1.2⟩,
          fun h => (ih _ (by simp at hle; omega)).1 body le_rfl hNo.2 h.1⟩
      | cloneBuffer sym src body | transpose sym src _ body =>
        simp only [stmtHasVar, Bool.or_eq_false_iff, beq_eq_false_iff_ne] at hNo; simp only [stmtFreeVars, List.mem_cons, List.mem_filter, not_or]
        exact ⟨Ne.symm hNo.1.2, fun h => (ih _ (by simp at hle; omega)).1 body le_rfl hNo.2 h.1⟩
      | cropBuffer sym src bounds body =>
        simp only [stmtHasVar, Bool.or_eq_false_iff, beq_eq_false_iff_ne] at hNo; simp only [stmtFreeVars, List.mem_append, List.mem_cons, List.mem_filter, not_or]
        exact ⟨⟨Ne.symm hNo.1.1.2, hBx bounds hNo.1.2⟩, fun h => (ih _ (by simp at hle; omega)).1 body le_rfl hNo.2 h.1⟩
      | cropDim sym src _ bounds body =>
        simp only [stmtHasVar, Bool.or_eq_false_iff, beq_eq_false_iff_ne] at hNo; simp only [stmtFreeVars, List.mem_append, List.mem_cons, List.mem_filter, not_or]
        exact ⟨⟨Ne.symm hNo.1.1.2, hIv bounds hNo.1.2⟩, fun h => (ih _ (by simp at hle; omega)).1 body le_rfl hNo.2 h.1⟩
      | sliceBuffer sym src atCoords body =>
        simp only [stmtHasVar, Bool.or_eq_false_iff, beq_eq_false_iff_ne] at hNo; simp only [stmtFreeVars, List.mem_append, List.mem_cons, List.mem_filter, not_or]
        exact ⟨⟨Ne.symm hNo.1.1.2, (not_mem_exprFreeVars_of_mentionsAnyVar_false _).2.2.1 atCoords le_rfl v hNo.1.2⟩, fun h => (ih _ (by simp at hle; omega)).1 body le_rfl hNo.2 h.1⟩
      | sliceDim sym src _ atCoord body =>
        simp only [stmtHasVar, Bool.or_eq_false_iff, beq_eq_false_iff_ne] at hNo; simp only [stmtFreeVars, List.mem_append, List.mem_cons, List.mem_filter, not_or]
        exact ⟨⟨Ne.symm hNo.1.1.2, (not_mem_exprFreeVars_of_mentionsAnyVar_false _).1 atCoord le_rfl v hNo.1.2⟩, fun h => (ih _ (by simp at hle; omega)).1 body le_rfl hNo.2 h.1⟩
      | async sym? task body =>
        simp only [stmtHasVar, Bool.or_eq_false_iff] at hNo; simp only [stmtFreeVars, List.mem_append, not_or]
        refine ⟨(ih _ (by simp at hle; omega)).1 task le_rfl hNo.1.2, ?_⟩
        cases sym? with
        | none => exact (ih _ (by simp at hle; omega)).1 body le_rfl hNo.2
        | some u => simp only [List.mem_filter]; exact fun h => (ih _ (by simp at hle; omega)).1 body le_rfl hNo.2 h.1
      | check cond => exact (not_mem_exprFreeVars_of_mentionsAnyVar_false _).1 cond le_rfl v hNo
    · intro ss hle hNo; cases ss with
      | nil => simp [stmtListFreeVars]
      | cons s rest =>
        simp only [stmtListHasVar, Bool.or_eq_false_iff] at hNo; simp only [stmtListFreeVars, List.mem_append, not_or]
        exact ⟨(ih _ (by simp at hle; omega)).1 s le_rfl hNo.1, (ih _ (by simp at hle; omega)).2 rest le_rfl hNo.2⟩

/-- Top-level bidirectional `EvalStmt` equivalence for `substVarStmt oldV newV s`:
    executing `substVarStmt oldV newV s` with `env.set newV val` is equivalent to executing `s`
    with `env.set oldV val`, whenever `oldV = newV` or `newV` does not occur in `s`. -/
theorem substVarStmt_evalStmt_iff {oldV newV : Var} {env : Env} {val : RuntimeVal}
    {st : RuntimeState} {s : Stmt} {out : EvalOutcome}
    (hNC : stmtHasNoClosures s = true)
    (hSafe : oldV = newV ∨ stmtHasVar newV s = false) :
    EvalStmt rtEnv (env.set newV val) st (substVarStmt oldV newV s) out ↔
    EvalStmt rtEnv (env.set oldV val) st s out := by
  unfold substVarStmt
  by_cases hEq : oldV = newV
  · subst hEq; simp
  · simp only [beq_false_of_ne hEq, Bool.false_eq_true, ↓reduceIte]
    have hNo : stmtHasVar newV s = false := hSafe.resolve_left hEq
    have hNotFV : newV ∉ stmtFreeVars s := not_mem_stmtFreeVars_of_mentionsAnyVar_false.1 s hNo
    have hRel : EnvRenRel (stmtFreeVars s) (VarRen.set id oldV newV) (env.set newV val) (env.set oldV val) := by
      intro x hx
      by_cases hxo : x = oldV
      · subst hxo; simp [VarRen.set, Env.set]
      · have hxn : x ≠ newV := fun heq => hNotFV (heq ▸ hx)
        rw [VarRen.set_ne id newV hxo]; simp [Env.set, hxo, hxn]
    exact substVarStmtAux_eval_iff_all.1 s hNC (renTargets_id_set oldV newV) hNo hRel

end SubstVarEval

end Slinky.Builder
