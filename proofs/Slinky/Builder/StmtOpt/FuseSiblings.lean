/-
Verified adjacent sibling buffer-view fusion pass (`fuseSiblings`).

Mirrors C++ `sibling_fuser` (`slinky/builder/optimizations.cc`) for all pure buffer-view
constructors (`makeBuffer`, `cloneBuffer`, `cropBuffer`, `cropDim`, `sliceBuffer`, `sliceDim`,
`transpose`): fuses adjacent siblings with identical pure view parameters into a single view
wrapping `.block [b₁, substVarStmt sym₂ sym₁ b₂]`.

Proves:
- `fuseSiblings_hasNoClosures`
- `fuseSiblings_allCallsInSpec`
- `fuseSiblings_evalStmt_iff` (bidirectional `EvalStmt` equivalence)

Does NOT import `Slinky.Builder.Concurrency.NoFail` (kept below `Emit.lean` in the import DAG).
-/

module

public import Slinky.Builder.StmtOpt.SubstVar
public import Slinky.Builder.Simplify.Undef

@[expose] public section

namespace Slinky.Builder

/-! ### Section 1: Pure View-Expression State Independence -/

section PureEvalStIndep
variable {fnEnv : PureExprEnv} {td₁ td₂ : TaskId → Bool} {env : Env}

theorem evalIntExpr_of_isPure {st₁ st₂ : RuntimeState} {e : Expr} (hp : isPureExpr e = true) :
    evalIntExpr fnEnv td₁ env st₁ e = (evalIntExpr fnEnv td₂ env st₂ e).map (fun (n, _) => (n, st₁)) := by
  unfold evalIntExpr
  rw [evalExpr_of_isPure fnEnv td₁ td₂ env st₁ st₂ e hp]
  cases evalExpr fnEnv td₂ env st₂ e with
  | error _ => rfl
  | ok p => dsimp only [Except.map, bind, Except.bind]; cases p.1 <;> rfl

theorem evalOptIntExpr_of_isPure {st₁ st₂ : RuntimeState} {o : Option Expr} {d : Int}
    (hp : isPureOptExpr o = true) :
    evalOptIntExpr fnEnv td₁ env st₁ o d = (evalOptIntExpr fnEnv td₂ env st₂ o d).map (fun (n, _) => (n, st₁)) := by
  cases o with
  | none => rfl
  | some e => exact evalIntExpr_of_isPure hp

theorem evalIntervalExpr_of_isPure {st₁ st₂ : RuntimeState} {iv : IntervalExpr}
    (hp : isPureIntervalExpr iv = true) :
    evalIntervalExpr fnEnv td₁ env st₁ iv = (evalIntervalExpr fnEnv td₂ env st₂ iv).map (fun (i, _) => (i, st₁)) := by
  unfold evalIntervalExpr; simp only [isPureIntervalExpr, Bool.and_eq_true] at hp
  rcases iv with ⟨_ | lo, _ | hi⟩ <;> try rfl
  dsimp only [bind, Except.bind]
  rw [evalIntExpr_of_isPure (td₂ := td₂) (st₂ := st₂) hp.1]
  cases evalIntExpr fnEnv td₂ env st₂ lo with
  | error _ => rfl
  | ok p =>
    dsimp only [Except.map, bind, Except.bind]
    rw [evalIntExpr_of_isPure (td₂ := td₂) (st₂ := p.2) hp.2]
    cases evalIntExpr fnEnv td₂ env p.2 hi <;> rfl

theorem evalIntervalExprWithDefault_of_isPure {st₁ st₂ : RuntimeState} {iv : IntervalExpr} {defIv : Interval}
    (hp : isPureIntervalExpr iv = true) :
    evalIntervalExprWithDefault fnEnv td₁ env st₁ iv defIv =
      (evalIntervalExprWithDefault fnEnv td₂ env st₂ iv defIv).map (fun (i, _) => (i, st₁)) := by
  unfold evalIntervalExprWithDefault; simp only [isPureIntervalExpr, Bool.and_eq_true] at hp
  rw [evalOptIntExpr_of_isPure (td₂ := td₂) (st₂ := st₂) hp.1]
  cases evalOptIntExpr fnEnv td₂ env st₂ iv.min defIv.min with
  | error _ => rfl
  | ok p =>
    dsimp only [Except.map, bind, Except.bind]
    rw [evalOptIntExpr_of_isPure (td₂ := td₂) (st₂ := p.2) hp.2]
    cases evalOptIntExpr fnEnv td₂ env p.2 iv.max defIv.max <;> rfl

theorem evalOptIntervalExpr_of_isPure {st₁ st₂ : RuntimeState} {iv : IntervalExpr}
    (hp : isPureIntervalExpr iv = true) :
    evalOptIntervalExpr fnEnv td₁ env st₁ iv =
      (evalOptIntervalExpr fnEnv td₂ env st₂ iv).map (fun (p, _) => (p, st₁)) := by
  unfold evalOptIntervalExpr; simp only [isPureIntervalExpr, Bool.and_eq_true] at hp
  rcases iv with ⟨_ | lo, _ | hi⟩
  · rfl
  · dsimp only [bind, Except.bind]; rw [evalIntExpr_of_isPure (td₂ := td₂) (st₂ := st₂) hp.2]
    cases evalIntExpr fnEnv td₂ env st₂ hi <;> rfl
  · dsimp only [bind, Except.bind]; rw [evalIntExpr_of_isPure (td₂ := td₂) (st₂ := st₂) hp.1]
    cases evalIntExpr fnEnv td₂ env st₂ lo <;> rfl
  · dsimp only [bind, Except.bind]; rw [evalIntExpr_of_isPure (td₂ := td₂) (st₂ := st₂) hp.1]
    cases evalIntExpr fnEnv td₂ env st₂ lo with
    | error _ => rfl
    | ok p =>
      dsimp only [Except.map, bind, Except.bind]
      rw [evalIntExpr_of_isPure (td₂ := td₂) (st₂ := p.2) hp.2]
      cases evalIntExpr fnEnv td₂ env p.2 hi <;> rfl

theorem evalOptIntervalList_of_isPure {st₁ st₂ : RuntimeState} {bs : BoxExpr}
    (hp : bs.all isPureIntervalExpr = true) :
    evalOptIntervalList fnEnv td₁ env st₁ bs =
      (evalOptIntervalList fnEnv td₂ env st₂ bs).map (fun (r, _) => (r, st₁)) := by
  unfold evalOptIntervalList
  suffices ∀ (acc : List (Option Int × Option Int)) (s₁ s₂ : RuntimeState),
      bs.foldlM (fun (a, s) iv => do let (p, s') ← evalOptIntervalExpr fnEnv td₁ env s iv; .ok (a ++ [p], s')) (acc, s₁) =
      (bs.foldlM (fun (a, s) iv => do let (p, s') ← evalOptIntervalExpr fnEnv td₂ env s iv; .ok (a ++ [p], s')) (acc, s₂)).map
        (fun (r : List (Option Int × Option Int) × RuntimeState) => (r.1, s₁)) from
    this [] st₁ st₂
  induction bs with
  | nil => intro _ _ _; rfl
  | cons b rest ih =>
    intro acc s₁ s₂; simp only [List.all_cons, Bool.and_eq_true] at hp; simp only [List.foldlM_cons]
    rw [evalOptIntervalExpr_of_isPure (td₂ := td₂) (st₂ := s₂) hp.1]
    cases evalOptIntervalExpr fnEnv td₂ env s₂ b with
    | error _ => rfl
    | ok p => exact ih hp.2 (acc ++ [p.1]) s₁ p.2

theorem evalDimExpr_of_isPure {st₁ st₂ : RuntimeState} {d : DimExpr} {defSt defFold : Int}
    (hp : isPureDimExpr d = true) :
    evalDimExpr fnEnv td₁ env st₁ d defSt defFold =
      (evalDimExpr fnEnv td₂ env st₂ d defSt defFold).map (fun (dv, _) => (dv, st₁)) := by
  unfold evalDimExpr; simp only [isPureDimExpr, Bool.and_eq_true] at hp
  rw [evalIntervalExpr_of_isPure (td₂ := td₂) (st₂ := st₂) hp.1.1]
  cases evalIntervalExpr fnEnv td₂ env st₂ d.bounds with
  | error _ => rfl
  | ok q1 =>
    dsimp only [Except.map, bind, Except.bind]
    rw [evalOptIntExpr_of_isPure (td₂ := td₂) (st₂ := q1.2) hp.1.2]
    cases evalOptIntExpr fnEnv td₂ env q1.2 d.stride defSt with
    | error _ => rfl
    | ok q2 =>
      dsimp only [Except.map, bind, Except.bind]
      rw [evalOptIntExpr_of_isPure (td₂ := td₂) (st₂ := q2.2) hp.2]
      cases evalOptIntExpr fnEnv td₂ env q2.2 d.foldFactor defFold <;> rfl

theorem evalDimExprs_of_isPure {st₁ st₂ : RuntimeState} {ds : List DimExpr} {defSt defFold : Int}
    (hp : ds.all isPureDimExpr = true) :
    evalDimExprs fnEnv td₁ env st₁ ds defSt defFold =
      (evalDimExprs fnEnv td₂ env st₂ ds defSt defFold).map (fun (r, _) => (r, st₁)) := by
  unfold evalDimExprs
  suffices ∀ (acc : List DimVal) (s₁ s₂ : RuntimeState),
      ds.foldlM (fun (a, s) d => do let (dv, s') ← evalDimExpr fnEnv td₁ env s d defSt defFold; .ok (a ++ [dv], s')) (acc, s₁) =
      (ds.foldlM (fun (a, s) d => do let (dv, s') ← evalDimExpr fnEnv td₂ env s d defSt defFold; .ok (a ++ [dv], s')) (acc, s₂)).map
        (fun (r : List DimVal × RuntimeState) => (r.1, s₁)) from
    this [] st₁ st₂
  induction ds with
  | nil => intro _ _ _; rfl
  | cons d rest ih =>
    intro acc s₁ s₂; simp only [List.all_cons, Bool.and_eq_true] at hp; simp only [List.foldlM_cons]
    rw [evalDimExpr_of_isPure (td₂ := td₂) (st₂ := s₂) hp.1]
    cases evalDimExpr fnEnv td₂ env s₂ d defSt defFold with
    | error _ => rfl
    | ok p => exact ih hp.2 (acc ++ [p.1]) s₁ p.2

/-- Convenient `.ok` specialization for pure evaluators: result value is preserved across states
    and the input state is left untouched. -/
theorem eval_pure_ok_transfer {α : Type _} {x₁ x₂ : Except EvalError (α × RuntimeState)}
    {v : α} {s₁ s₂' : RuntimeState}
    (hEq : x₁ = x₂.map (fun (a, _) => (a, s₁))) (hOk : x₂ = .ok (v, s₂')) :
    x₁ = .ok (v, s₁) := by
  rw [hEq, hOk]; rfl

theorem eval_pure_ok_st_eq {α : Type _} {x : Except EvalError (α × RuntimeState)}
    {v : α} {s₁ s' : RuntimeState}
    (hEq : x = x.map (fun (a, _) => (a, s₁))) (hOk : x = .ok (v, s')) :
    s' = s₁ := by
  rw [hOk] at hEq; simp only [Except.map, Except.ok.injEq, Prod.mk.injEq] at hEq; exact hEq.2

end PureEvalStIndep

/-! ### Section 2: `fusePair`, `fuseAdjacent`, and `fuseSiblings` -/

/-- Whether `sym₂` in `b₂` can safely be substituted by `sym₁` when fusing two sibling views. -/
def canFuseSym (sym₁ sym₂ : Var) (b₂ : Stmt) : Bool :=
  (sym₁ == sym₂) || !stmtHasVar sym₁ b₂

theorem canFuseSym_spec {sym₁ sym₂ : Var} {b₂ : Stmt} (h : canFuseSym sym₁ sym₂ b₂ = true) :
    sym₂ = sym₁ ∨ stmtHasVar sym₁ b₂ = false := by
  unfold canFuseSym at h; simp only [Bool.or_eq_true, beq_iff_eq, Bool.not_eq_true'] at h
  exact h.imp Eq.symm id

/-- Decidable syntactic equality on `BoxExpr` (`List IntervalExpr`). -/
def boxExprEq : BoxExpr → BoxExpr → Bool
  | [], [] => true
  | a :: ar, b :: br => intervalExprEq a b && boxExprEq ar br
  | _, _ => false

theorem boxExprEq_iff : ∀ (a b : BoxExpr), boxExprEq a b = true ↔ a = b
  | [], [] => by simp [boxExprEq]
  | _ :: _, [] | [], _ :: _ => by simp [boxExprEq]
  | a :: ar, b :: br => by
    simp only [boxExprEq, Bool.and_eq_true, intervalExprEq_iff, boxExprEq_iff ar br, List.cons.injEq]

/-- Decidable syntactic equality on `List DimExpr`. -/
def dimExprListEq : List DimExpr → List DimExpr → Bool
  | [], [] => true
  | a :: ar, b :: br => dimExprEq a b && dimExprListEq ar br
  | _, _ => false

theorem dimExprListEq_iff : ∀ (a b : List DimExpr), dimExprListEq a b = true ↔ a = b
  | [], [] => by simp [dimExprListEq]
  | _ :: _, [] | [], _ :: _ => by simp [dimExprListEq]
  | a :: ar, b :: br => by
    simp only [dimExprListEq, Bool.and_eq_true, dimExprEq_iff, dimExprListEq_iff ar br, List.cons.injEq]

/-- Fuse two adjacent pure buffer-view statements with identical parameters into one. -/
def fusePair : Stmt → Stmt → Option Stmt
  | .makeBuffer sym₁ base₁ es₁ dims₁ b₁, .makeBuffer sym₂ base₂ es₂ dims₂ b₂ =>
    if optExprEq base₁ base₂ && optExprEq es₁ es₂ && dimExprListEq dims₁ dims₂ &&
        isPureOptExpr base₁ && isPureOptExpr es₁ && dims₁.all isPureDimExpr &&
        canFuseSym sym₁ sym₂ b₂ then
      some (.makeBuffer sym₁ base₁ es₁ dims₁ (.block [b₁, substVarStmt sym₂ sym₁ b₂]))
    else none
  | .cloneBuffer sym₁ src₁ b₁, .cloneBuffer sym₂ src₂ b₂ =>
    if src₁ == src₂ && canFuseSym sym₁ sym₂ b₂ then
      some (.cloneBuffer sym₁ src₁ (.block [b₁, substVarStmt sym₂ sym₁ b₂]))
    else none
  | .cropBuffer sym₁ src₁ bounds₁ b₁, .cropBuffer sym₂ src₂ bounds₂ b₂ =>
    if src₁ == src₂ && boxExprEq bounds₁ bounds₂ && bounds₁.all isPureIntervalExpr && canFuseSym sym₁ sym₂ b₂ then
      some (.cropBuffer sym₁ src₁ bounds₁ (.block [b₁, substVarStmt sym₂ sym₁ b₂]))
    else none
  | .cropDim sym₁ src₁ dim₁ bounds₁ b₁, .cropDim sym₂ src₂ dim₂ bounds₂ b₂ =>
    if src₁ == src₂ && dim₁ == dim₂ && intervalExprEq bounds₁ bounds₂ && isPureIntervalExpr bounds₁ && canFuseSym sym₁ sym₂ b₂ then
      some (.cropDim sym₁ src₁ dim₁ bounds₁ (.block [b₁, substVarStmt sym₂ sym₁ b₂]))
    else none
  | .sliceBuffer sym₁ src₁ at₁ b₁, .sliceBuffer sym₂ src₂ at₂ b₂ =>
    if src₁ == src₂ && optExprListEq at₁ at₂ && isPureExprOptList at₁ && canFuseSym sym₁ sym₂ b₂ then
      some (.sliceBuffer sym₁ src₁ at₁ (.block [b₁, substVarStmt sym₂ sym₁ b₂]))
    else none
  | .sliceDim sym₁ src₁ dim₁ at₁ b₁, .sliceDim sym₂ src₂ dim₂ at₂ b₂ =>
    if src₁ == src₂ && dim₁ == dim₂ && exprEq at₁ at₂ && isPureExpr at₁ && canFuseSym sym₁ sym₂ b₂ then
      some (.sliceDim sym₁ src₁ dim₁ at₁ (.block [b₁, substVarStmt sym₂ sym₁ b₂]))
    else none
  | .transpose sym₁ src₁ dims₁ b₁, .transpose sym₂ src₂ dims₂ b₂ =>
    if src₁ == src₂ && dims₁ == dims₂ && canFuseSym sym₁ sym₂ b₂ then
      some (.transpose sym₁ src₁ dims₁ (.block [b₁, substVarStmt sym₂ sym₁ b₂]))
    else none
  | _, _ => none

/-- Linear pass fusing adjacent fusible sibling views in a block list. -/
def fuseAdjacent : List Stmt → List Stmt
  | [] => []
  | [s] => [s]
  | s1 :: s2 :: rest =>
    match fusePair s1 s2 with
    | some fused => fuseAdjacent (fused :: rest)
    | none => s1 :: fuseAdjacent (s2 :: rest)
termination_by ss => ss.length

mutual

/-- Bottom-up sibling buffer-view fusion pass. -/
def fuseSiblings : Stmt → Stmt
  | .nop => .nop
  | .callStmt opId ins outs sc attrs => .callStmt opId ins outs sc attrs
  | .copyStmt cid src srcX dst dstX pad? => .copyStmt cid src srcX dst dstX pad?
  | .letStmt lets body isCl isCo maxS =>
    if isCl then .letStmt lets body true isCo maxS
    else .letStmt lets (fuseSiblings body) false isCo maxS
  | .block ss => .block (fuseAdjacent (fuseSiblingsList ss))
  | .loop sym mw bounds step? body => .loop sym mw bounds step? (fuseSiblings body)
  | .allocate sym storage es dims body => .allocate sym storage es dims (fuseSiblings body)
  | .makeBuffer sym base? es? dims body => .makeBuffer sym base? es? dims (fuseSiblings body)
  | .cloneBuffer sym src body => .cloneBuffer sym src (fuseSiblings body)
  | .cropBuffer sym src bounds body => .cropBuffer sym src bounds (fuseSiblings body)
  | .cropDim sym src dim bounds body => .cropDim sym src dim bounds (fuseSiblings body)
  | .sliceBuffer sym src atCoords body => .sliceBuffer sym src atCoords (fuseSiblings body)
  | .sliceDim sym src dim atCoord body => .sliceDim sym src dim atCoord (fuseSiblings body)
  | .transpose sym src dims body => .transpose sym src dims (fuseSiblings body)
  | .async sym? task body => .async sym? (fuseSiblings task) (fuseSiblings body)
  | .check cond => .check cond

def fuseSiblingsList : List Stmt → List Stmt
  | [] => []
  | s :: rest => fuseSiblings s :: fuseSiblingsList rest

end

/-! ### Section 3: Structural Preservation (`hasNoClosures`, `AllCallsInSpec`) -/

private theorem substVarStmt_hasNoClosures {oldV newV : Var} {s : Stmt}
    (h : stmtHasNoClosures s = true) : stmtHasNoClosures (substVarStmt oldV newV s) = true := by
  unfold substVarStmt; split
  · exact h
  · exact ((substVarStmtAux_props_all { inputs := [], outputs := [], buffers := [], funcs := [] }).1 s _).1 h

private theorem substVarStmt_allCallsInSpec {spec : PipelineSpec} {oldV newV : Var} {s : Stmt} :
    AllCallsInSpec spec (substVarStmt oldV newV s) ↔ AllCallsInSpec spec s := by
  unfold substVarStmt; split
  · exact Iff.rfl
  · exact ((substVarStmtAux_props_all spec).1 s _).2

theorem fusePair_hasNoClosures {s1 s2 fused : Stmt} (hF : fusePair s1 s2 = some fused)
    (h1 : stmtHasNoClosures s1 = true) (h2 : stmtHasNoClosures s2 = true) :
    stmtHasNoClosures fused = true := by
  cases s1 <;> cases s2 <;> simp only [fusePair, reduceCtorEq] at hF
  all_goals
    split at hF <;> [injection hF with hF; contradiction]
    subst hF
    simp only [stmtHasNoClosures, stmtListHasNoClosures, Bool.and_true, Bool.and_eq_true] at h1 h2 ⊢
    exact ⟨h1, substVarStmt_hasNoClosures h2⟩

theorem fusePair_allCallsInSpec {spec : PipelineSpec} {s1 s2 fused : Stmt}
    (hF : fusePair s1 s2 = some fused) :
    AllCallsInSpec spec fused ↔ AllCallsInSpec spec s1 ∧ AllCallsInSpec spec s2 := by
  cases s1 <;> cases s2 <;> simp only [fusePair, reduceCtorEq] at hF
  all_goals
    split at hF <;> [injection hF with hF; contradiction]
    subst hF
    simp [AllCallsInSpec, AllCallsInSpecList, substVarStmt_allCallsInSpec]

theorem fuseAdjacent_hasNoClosures :
    ∀ (ss : List Stmt), stmtListHasNoClosures ss = true → stmtListHasNoClosures (fuseAdjacent ss) = true
  | [], h => by simpa [fuseAdjacent] using h
  | [_], h => by simpa [fuseAdjacent] using h
  | s1 :: s2 :: rest, h => by
    simp only [stmtListHasNoClosures, Bool.and_eq_true] at h
    unfold fuseAdjacent
    cases hF : fusePair s1 s2 with
    | none =>
      simp only [stmtListHasNoClosures, Bool.and_eq_true]
      exact ⟨h.1, fuseAdjacent_hasNoClosures (s2 :: rest) (by simp [stmtListHasNoClosures, h.2])⟩
    | some fused =>
      exact fuseAdjacent_hasNoClosures (fused :: rest)
        (by simp [stmtListHasNoClosures, fusePair_hasNoClosures hF h.1 h.2.1, h.2.2])
termination_by ss => ss.length

theorem fuseAdjacent_allCallsInSpec (spec : PipelineSpec) :
    ∀ (ss : List Stmt), AllCallsInSpecList spec (fuseAdjacent ss) ↔ AllCallsInSpecList spec ss
  | [] => by simp [fuseAdjacent]
  | [_] => by simp [fuseAdjacent]
  | s1 :: s2 :: rest => by
    unfold fuseAdjacent
    cases hF : fusePair s1 s2 with
    | none =>
      simp only [AllCallsInSpecList]
      exact and_congr Iff.rfl (fuseAdjacent_allCallsInSpec spec (s2 :: rest))
    | some fused =>
      rw [fuseAdjacent_allCallsInSpec spec (fused :: rest)]
      simp only [AllCallsInSpecList, fusePair_allCallsInSpec hF, and_assoc]
termination_by ss => ss.length

theorem fuseSiblings_props_all (spec : PipelineSpec) :
    (∀ s : Stmt, (stmtHasNoClosures s = true → stmtHasNoClosures (fuseSiblings s) = true) ∧
      (AllCallsInSpec spec (fuseSiblings s) ↔ AllCallsInSpec spec s)) ∧
    (∀ ss : List Stmt, (stmtListHasNoClosures ss = true → stmtListHasNoClosures (fuseSiblingsList ss) = true) ∧
      (AllCallsInSpecList spec (fuseSiblingsList ss) ↔ AllCallsInSpecList spec ss)) := by
  suffices ∀ n : Nat,
      (∀ s : Stmt, sizeOf s ≤ n → (stmtHasNoClosures s = true → stmtHasNoClosures (fuseSiblings s) = true) ∧
        (AllCallsInSpec spec (fuseSiblings s) ↔ AllCallsInSpec spec s)) ∧
      (∀ ss : List Stmt, sizeOf ss ≤ n → (stmtListHasNoClosures ss = true → stmtListHasNoClosures (fuseSiblingsList ss) = true) ∧
        (AllCallsInSpecList spec (fuseSiblingsList ss) ↔ AllCallsInSpecList spec ss)) by
    exact ⟨fun s => (this (sizeOf s)).1 s le_rfl, fun ss => (this (sizeOf ss)).2 ss le_rfl⟩
  intro n; induction n using Nat.strong_induction_on with
  | ind n ih =>
    constructor
    · intro s hle; cases s with
      | nop | callStmt _ _ _ _ _ | copyStmt _ _ _ _ _ _ | check _ => exact ⟨fun h => h, Iff.rfl⟩
      | letStmt _ body isCl _ _ =>
        cases isCl with
        | true => exact ⟨fun h => h, Iff.rfl⟩
        | false =>
          have hB := (ih _ (by simp at hle; omega)).1 body le_rfl
          exact ⟨fun h => by simpa [fuseSiblings, stmtHasNoClosures] using hB.1 (by simpa [stmtHasNoClosures] using h),
            by simpa [fuseSiblings, AllCallsInSpec] using hB.2⟩
      | block ss =>
        have hS := (ih _ (by simp at hle; omega)).2 ss le_rfl
        exact ⟨fun h => fuseAdjacent_hasNoClosures _ (hS.1 h),
          (fuseAdjacent_allCallsInSpec spec _).trans hS.2⟩
      | loop _ _ _ _ body | allocate _ _ _ _ body | makeBuffer _ _ _ _ body
      | cloneBuffer _ _ body | cropBuffer _ _ _ body | cropDim _ _ _ _ body
      | sliceBuffer _ _ _ body | sliceDim _ _ _ _ body | transpose _ _ _ body =>
        exact (ih _ (by simp at hle; omega)).1 body le_rfl
      | async _ task body =>
        have hT := (ih _ (by simp at hle; omega)).1 task le_rfl
        have hB := (ih _ (by simp at hle; omega)).1 body le_rfl
        exact ⟨fun h => by simp only [fuseSiblings, stmtHasNoClosures, Bool.and_eq_true] at h ⊢; exact ⟨hT.1 h.1, hB.1 h.2⟩,
          and_congr hT.2 hB.2⟩
    · intro ss hle; cases ss with
      | nil => exact ⟨fun h => h, Iff.rfl⟩
      | cons s rest =>
        have h1 := (ih _ (by simp at hle; omega)).1 s le_rfl
        have h2 := (ih _ (by simp at hle; omega)).2 rest le_rfl
        exact ⟨fun h => by simp only [fuseSiblingsList, stmtListHasNoClosures, Bool.and_eq_true] at h ⊢; exact ⟨h1.1 h.1, h2.1 h.2⟩,
          and_congr h1.2 h2.2⟩

theorem fuseSiblings_hasNoClosures {s : Stmt} (h : stmtHasNoClosures s = true) :
    stmtHasNoClosures (fuseSiblings s) = true :=
  ((fuseSiblings_props_all { inputs := [], outputs := [], buffers := [], funcs := [] }).1 s).1 h

theorem fuseSiblings_allCallsInSpec {spec : PipelineSpec} {s : Stmt} :
    AllCallsInSpec spec (fuseSiblings s) ↔ AllCallsInSpec spec s :=
  ((fuseSiblings_props_all spec).1 s).2

/-! ### Section 4: Bidirectional Sequential Evaluation Equivalence -/

section FuseEval
variable {rtEnv : RuntimeOpEnv}

/-- Helper: `EvalStmt` of `.block [b1, b2]` equals sequential composition of `b1` then `b2`. -/
private theorem evalBlock2_iff {env : Env} {st : RuntimeState} {b1 b2 : Stmt} {out : EvalOutcome} :
    EvalStmt rtEnv env st (.block [b1, b2]) out ↔
    ((∃ st₁, EvalStmt rtEnv env st b1 (.ok st₁) ∧ EvalStmt rtEnv env st₁ b2 out) ∨
     (∃ c st₁, out = .failed c st₁ ∧ EvalStmt rtEnv env st b1 (.failed c st₁))) := by
  constructor
  · intro h; cases h with | block hS => cases hS with
    | cons_ok h1 hR => cases hR with
      | cons_ok h2 hN => cases hN; exact Or.inl ⟨_, h1, h2⟩
      | cons_fail h2 => exact Or.inl ⟨_, h1, h2⟩
    | cons_fail h1 => exact Or.inr ⟨_, _, rfl, h1⟩
  · rintro (⟨st₁, h1, h2⟩ | ⟨c, st₁, rfl, h1⟩)
    · cases out with
      | ok _ => exact .block (.cons_ok h1 (.cons_ok h2 (.nil ..)))
      | failed _ _ => exact .block (.cons_ok h1 (.cons_fail h2))
    · exact .block (.cons_fail h1)

/-- Helper: `EvalStmts` of `[s1, s2]` equals sequential composition of `s1` then `s2`. -/
private theorem evalStmts2_iff {env : Env} {st : RuntimeState} {s1 s2 : Stmt} {out : EvalOutcome} :
    EvalStmts rtEnv env st [s1, s2] out ↔
    ((∃ st₁, EvalStmt rtEnv env st s1 (.ok st₁) ∧ EvalStmt rtEnv env st₁ s2 out) ∨
     (∃ c st₁, out = .failed c st₁ ∧ EvalStmt rtEnv env st s1 (.failed c st₁))) := by
  constructor
  · intro h; cases h with
    | cons_ok h1 hR => cases hR with
      | cons_ok h2 hN => cases hN; exact Or.inl ⟨_, h1, h2⟩
      | cons_fail h2 => exact Or.inl ⟨_, h1, h2⟩
    | cons_fail h1 => exact Or.inr ⟨_, _, rfl, h1⟩
  · rintro (⟨st₁, h1, h2⟩ | ⟨c, st₁, rfl, h1⟩)
    · cases out with
      | ok _ => exact .cons_ok h1 (.cons_ok h2 (.nil ..))
      | failed _ _ => exact .cons_ok h1 (.cons_fail h2)
    · exact .cons_fail h1

/-- Abstract view-fusion equivalence: for any pure view constructor whose evaluation produces a
    unique buffer `buf` without mutating `st` (or fails with `.failed (-1) st`), fusing two
    identical adjacent views is semantically equivalent. -/
private theorem fuse_pure_view_iff {env : Env} {st : RuntimeState} {sym₁ sym₂ : Var}
    {b₁ b₂ : Stmt} {buf : BufferVal} {out : EvalOutcome}
    (hNC2 : stmtHasNoClosures b₂ = true) (hSafe : canFuseSym sym₁ sym₂ b₂ = true) :
    EvalStmt rtEnv (env.set sym₁ (.buf buf)) st (.block [b₁, substVarStmt sym₂ sym₁ b₂]) out ↔
    ((∃ st₁, EvalStmt rtEnv (env.set sym₁ (.buf buf)) st b₁ (.ok st₁) ∧
      EvalStmt rtEnv (env.set sym₂ (.buf buf)) st₁ b₂ out) ∨
     (∃ c st₁, out = .failed c st₁ ∧ EvalStmt rtEnv (env.set sym₁ (.buf buf)) st b₁ (.failed c st₁))) := by
  rw [evalBlock2_iff]
  constructor
  · rintro (⟨st₁, h1, h2⟩ | ⟨c, st₁, rfl, h1⟩)
    · exact Or.inl ⟨st₁, h1, (substVarStmt_evalStmt_iff hNC2 (canFuseSym_spec hSafe)).mp h2⟩
    · exact Or.inr ⟨c, st₁, rfl, h1⟩
  · rintro (⟨st₁, h1, h2⟩ | ⟨c, st₁, rfl, h1⟩)
    · exact Or.inl ⟨st₁, h1, (substVarStmt_evalStmt_iff hNC2 (canFuseSym_spec hSafe)).mpr h2⟩
    · exact Or.inr ⟨c, st₁, rfl, h1⟩

/-- Helper: base expression evaluation condition for `makeBuffer`, avoiding dependent `match` capture. -/
private def MakeBufferBaseOk (rtEnv : RuntimeOpEnv) (env : Env) (s0 s2 : RuntimeState)
    (base? : Option Expr) (bv? : Option RuntimeVal) : Prop :=
  match base? with
  | none => bv? = none ∧ s2 = s0
  | some be => ∃ bv, evalExpr rtEnv.exprFns (fun _ => true) env s0 be = .ok (bv, s2) ∧ bv? = some bv

private theorem makeBufferBaseOk_pure {rtEnv : RuntimeOpEnv} {env : Env} {s0 s2 : RuntimeState}
    {base? : Option Expr} {bv? : Option RuntimeVal} (hP : isPureOptExpr base? = true)
    (h : MakeBufferBaseOk rtEnv env s0 s2 base? bv?) :
    s2 = s0 ∧ ∀ s', MakeBufferBaseOk rtEnv env s' s' base? bv? := by
  cases base? with
  | none => exact ⟨h.2, fun _ => ⟨h.1, rfl⟩⟩
  | some be =>
    rcases h with ⟨bv, hbv, hEq⟩
    exact ⟨eval_pure_ok_st_eq (evalExpr_of_isPure _ _ _ _ _ _ be hP) hbv,
      fun s' => ⟨bv, eval_pure_ok_transfer (evalExpr_of_isPure _ _ _ _ _ _ be hP) hbv, hEq⟩⟩

private theorem makeBufferBaseOk_det {rtEnv : RuntimeOpEnv} {env : Env} {s0 s2 : RuntimeState}
    {base? : Option Expr} {bv1 bv2 : Option RuntimeVal}
    (ha : MakeBufferBaseOk rtEnv env s0 s0 base? bv1)
    (hb : MakeBufferBaseOk rtEnv env s0 s2 base? bv2) :
    bv2 = bv1 ∧ s2 = s0 := by
  cases base? with
  | none => exact ⟨hb.1.trans ha.1.symm, hb.2⟩
  | some be =>
    rcases ha with ⟨b1, hb1, rfl⟩; rcases hb with ⟨b2, hb2, rfl⟩
    rw [hb1] at hb2; cases hb2; exact ⟨rfl, rfl⟩

/-- Helper for `makeBuffer` fusion inside `fusePair_eval_iff`. -/
private theorem fusePair_makeBuffer_iff {env : Env} {st : RuntimeState} {sym₁ sym₂ : Var}
    {base? es? : Option Expr} {dims : List DimExpr} {b₁ b₂ : Stmt} {out : EvalOutcome}
    (hPBase : isPureOptExpr base? = true) (hPEs : isPureOptExpr es? = true)
    (hPDims : dims.all isPureDimExpr = true)
    (hNC2 : stmtHasNoClosures b₂ = true) (hSafe : canFuseSym sym₁ sym₂ b₂ = true) :
    EvalStmt rtEnv env st (.makeBuffer sym₁ base? es? dims (.block [b₁, substVarStmt sym₂ sym₁ b₂])) out ↔
    EvalStmts rtEnv env st [.makeBuffer sym₁ base? es? dims b₁, .makeBuffer sym₂ base? es? dims b₂] out := by
  rw [evalStmts2_iff]
  have hPureHead : ∀ {s0 s1 s2 s3 es bv? rds buf},
      evalOptIntExpr rtEnv.exprFns (fun _ => true) env s0 es? 0 = .ok (es, s1) →
      MakeBufferBaseOk rtEnv env s1 s2 base? bv? →
      evalDimExprs rtEnv.exprFns (fun _ => true) env s2 dims 1 DimVal.unfolded = .ok (rds, s3) →
      buildMakeBufferVal bv? es rds = .ok buf →
      s1 = s0 ∧ s2 = s0 ∧ s3 = s0 ∧ ∀ s',
        evalOptIntExpr rtEnv.exprFns (fun _ => true) env s' es? 0 = .ok (es, s') ∧
        MakeBufferBaseOk rtEnv env s' s' base? bv? ∧
        evalDimExprs rtEnv.exprFns (fun _ => true) env s' dims 1 DimVal.unfolded = .ok (rds, s') := by
    intro s0 s1 s2 s3 es bv? rds buf h1 h2 h3 _
    have hs1 : s1 = s0 := eval_pure_ok_st_eq (evalOptIntExpr_of_isPure (td₂ := fun _ => true) (st₂ := s0) hPEs) h1
    subst s1
    obtain ⟨hs2, hBaseRep⟩ := makeBufferBaseOk_pure hPBase h2
    subst s2
    have hs3 : s3 = s0 := eval_pure_ok_st_eq (evalDimExprs_of_isPure (td₂ := fun _ => true) (st₂ := s0) hPDims) h3
    subst s3
    exact ⟨rfl, rfl, rfl, fun s' => ⟨eval_pure_ok_transfer (evalOptIntExpr_of_isPure hPEs) h1,
      hBaseRep s', eval_pure_ok_transfer (evalDimExprs_of_isPure hPDims) h3⟩⟩
  constructor
  · intro h; cases h with
    | makeBuffer_fail h1 h2 h3 h4 h5 => exact Or.inr ⟨_, _, rfl, .makeBuffer_fail h1 h2 h3 h4 h5⟩
    | makeBuffer_ok h1 h2 h3 h4 h5 h6 =>
      obtain ⟨rfl, rfl, rfl, hRep⟩ := hPureHead h1 h2 h3 h4
      rcases (fuse_pure_view_iff hNC2 hSafe).mp h6 with ⟨st₁, hb1, hb2⟩ | ⟨c, st₁, rfl, hb1⟩
      · obtain ⟨h1', h2', h3'⟩ := hRep st₁
        exact Or.inl ⟨st₁, .makeBuffer_ok h1 h2 h3 h4 h5 hb1, .makeBuffer_ok h1' h2' h3' h4 h5 hb2⟩
      · exact Or.inr ⟨c, st₁, rfl, .makeBuffer_ok h1 h2 h3 h4 h5 hb1⟩
  · rintro (⟨st₁, hm1, hm2⟩ | ⟨c, st₁, rfl, hm1⟩)
    · cases hm1 with
      | makeBuffer_ok h1 h2 h3 h4 h5 hb1 =>
        obtain ⟨rfl, rfl, rfl, hRep⟩ := hPureHead h1 h2 h3 h4
        obtain ⟨h1', h2', h3'⟩ := hRep st₁
        cases hm2 with
        | makeBuffer_fail h1b h2b h3b h4b h5b =>
          rw [h1'] at h1b; injection h1b with h1b; injection h1b with hEs hSt1
          rw [← hSt1] at h2b
          obtain ⟨hBvEq, hStEq⟩ := makeBufferBaseOk_det h2' h2b
          rw [hBvEq, ← hEs] at h4b; rw [hStEq] at h3b
          rw [h3'] at h3b; injection h3b with h3b; injection h3b with hRds _
          rw [← hRds] at h4b; rw [h4] at h4b; cases h4b; simp [h5] at h5b
        | makeBuffer_ok h1b h2b h3b h4b h5b hb2 =>
          rw [h1'] at h1b; injection h1b with h1b; injection h1b with hEs hSt1
          rw [← hSt1] at h2b
          obtain ⟨hBvEq, hStEq⟩ := makeBufferBaseOk_det h2' h2b
          rw [hBvEq, ← hEs] at h4b; rw [hStEq] at h3b
          rw [h3'] at h3b; injection h3b with h3b; injection h3b with hRds hSt3
          rw [← hRds] at h4b; rw [h4] at h4b; cases h4b; rw [← hSt3] at hb2
          exact .makeBuffer_ok h1 h2 h3 h4 h5 ((fuse_pure_view_iff hNC2 hSafe).mpr (Or.inl ⟨st₁, hb1, hb2⟩))
    · cases hm1 with
      | makeBuffer_fail h1 h2 h3 h4 h5 => exact .makeBuffer_fail h1 h2 h3 h4 h5
      | makeBuffer_ok h1 h2 h3 h4 h5 hb1 =>
        exact .makeBuffer_ok h1 h2 h3 h4 h5 ((fuse_pure_view_iff hNC2 hSafe).mpr (Or.inr ⟨c, st₁, rfl, hb1⟩))

/-- Bidirectional evaluation equivalence for a single `fusePair` fusion step. -/
theorem fusePair_eval_iff {s1 s2 fused : Stmt} {env : Env} {st : RuntimeState} {out : EvalOutcome}
    (hF : fusePair s1 s2 = some fused) (hNC2 : stmtHasNoClosures s2 = true) :
    EvalStmt rtEnv env st fused out ↔ EvalStmts rtEnv env st [s1, s2] out := by
  cases s1 <;> cases s2 <;> simp only [fusePair, reduceCtorEq] at hF
  case makeBuffer.makeBuffer =>
    simp only [stmtHasNoClosures] at hNC2
    split at hF <;> [injection hF with hF; contradiction]; subst hF
    rename_i hCond; simp only [Bool.and_eq_true, optExprEq_iff, dimExprListEq_iff] at hCond
    rcases hCond with ⟨⟨⟨⟨⟨⟨rfl, rfl⟩, rfl⟩, hPB⟩, hPE⟩, hPD⟩, hCS⟩
    exact fusePair_makeBuffer_iff hPB hPE hPD hNC2 hCS
  case cloneBuffer.cloneBuffer =>
    simp only [stmtHasNoClosures] at hNC2
    split at hF <;> [injection hF with hF; contradiction]; subst hF
    rename_i hCond; simp only [Bool.and_eq_true, beq_iff_eq] at hCond; rcases hCond with ⟨rfl, hCS⟩
    rw [evalStmts2_iff]; constructor
    · intro h; cases h with | cloneBuffer hs hB =>
      rcases (fuse_pure_view_iff hNC2 hCS).mp hB with ⟨st₁, h1, h2⟩ | ⟨c, st₁, rfl, h1⟩
      · exact Or.inl ⟨st₁, .cloneBuffer hs h1, .cloneBuffer hs h2⟩
      · exact Or.inr ⟨c, st₁, rfl, .cloneBuffer hs h1⟩
    · rintro (⟨st₁, h1, h2⟩ | ⟨c, st₁, rfl, h1⟩)
      · cases h1 with | cloneBuffer hs1 hb1 => cases h2 with | cloneBuffer hs2 hb2 =>
        rw [hs1] at hs2; cases hs2
        exact .cloneBuffer hs1 ((fuse_pure_view_iff hNC2 hCS).mpr (Or.inl ⟨st₁, hb1, hb2⟩))
      · cases h1 with | cloneBuffer hs1 hb1 =>
        exact .cloneBuffer hs1 ((fuse_pure_view_iff hNC2 hCS).mpr (Or.inr ⟨c, st₁, rfl, hb1⟩))
  case cropBuffer.cropBuffer =>
    simp only [stmtHasNoClosures] at hNC2
    split at hF <;> [injection hF with hF; contradiction]; subst hF
    rename_i hCond; simp only [Bool.and_eq_true, beq_iff_eq, boxExprEq_iff] at hCond; rcases hCond with ⟨⟨⟨rfl, rfl⟩, hP⟩, hCS⟩
    rw [evalStmts2_iff]; constructor
    · intro h; cases h with | cropBuffer hs hb hB =>
      have hsEq := eval_pure_ok_st_eq (evalOptIntervalList_of_isPure (td₂ := fun _ => true) (st₂ := st) hP) hb; subst hsEq
      rcases (fuse_pure_view_iff hNC2 hCS).mp hB with ⟨st₁, h1, h2⟩ | ⟨c, st₁, rfl, h1⟩
      · exact Or.inl ⟨st₁, .cropBuffer hs hb h1, .cropBuffer hs (eval_pure_ok_transfer (evalOptIntervalList_of_isPure hP) hb) h2⟩
      · exact Or.inr ⟨c, st₁, rfl, .cropBuffer hs hb h1⟩
    · rintro (⟨st₁, h1, h2⟩ | ⟨c, st₁, rfl, h1⟩)
      · cases h1 with | cropBuffer hs1 hb1 hB1 => cases h2 with | cropBuffer hs2 hb2 hB2 =>
        rw [hs1] at hs2; cases hs2
        have hsEq := eval_pure_ok_st_eq (evalOptIntervalList_of_isPure (td₂ := fun _ => true) (st₂ := st) hP) hb1; subst hsEq
        have hb2' := eval_pure_ok_transfer (evalOptIntervalList_of_isPure (td₁ := fun _ => true) (st₁ := st₁) hP) hb1
        rw [hb2'] at hb2; cases hb2
        exact .cropBuffer hs1 hb1 ((fuse_pure_view_iff hNC2 hCS).mpr (Or.inl ⟨st₁, hB1, hB2⟩))
      · cases h1 with | cropBuffer hs1 hb1 hB1 =>
        exact .cropBuffer hs1 hb1 ((fuse_pure_view_iff hNC2 hCS).mpr (Or.inr ⟨c, st₁, rfl, hB1⟩))
  case cropDim.cropDim =>
    simp only [stmtHasNoClosures] at hNC2
    split at hF <;> [injection hF with hF; contradiction]; subst hF
    rename_i hCond; simp only [Bool.and_eq_true, beq_iff_eq, intervalExprEq_iff] at hCond; rcases hCond with ⟨⟨⟨⟨rfl, rfl⟩, rfl⟩, hP⟩, hCS⟩
    rw [evalStmts2_iff]; constructor
    · intro h; cases h with | cropDim hs hb hB =>
      have hsEq := eval_pure_ok_st_eq (evalIntervalExprWithDefault_of_isPure (td₂ := fun _ => true) (st₂ := st) hP) hb; subst hsEq
      rcases (fuse_pure_view_iff hNC2 hCS).mp hB with ⟨st₁, h1, h2⟩ | ⟨c, st₁, rfl, h1⟩
      · exact Or.inl ⟨st₁, .cropDim hs hb h1, .cropDim hs (eval_pure_ok_transfer (evalIntervalExprWithDefault_of_isPure hP) hb) h2⟩
      · exact Or.inr ⟨c, st₁, rfl, .cropDim hs hb h1⟩
    · rintro (⟨st₁, h1, h2⟩ | ⟨c, st₁, rfl, h1⟩)
      · cases h1 with | cropDim hs1 hb1 hB1 => cases h2 with | cropDim hs2 hb2 hB2 =>
        rw [hs1] at hs2; cases hs2
        have hsEq := eval_pure_ok_st_eq (evalIntervalExprWithDefault_of_isPure (td₂ := fun _ => true) (st₂ := st) hP) hb1; subst hsEq
        have hb2' := eval_pure_ok_transfer (evalIntervalExprWithDefault_of_isPure (td₁ := fun _ => true) (st₁ := st₁) hP) hb1
        rw [hb2'] at hb2; cases hb2
        exact .cropDim hs1 hb1 ((fuse_pure_view_iff hNC2 hCS).mpr (Or.inl ⟨st₁, hB1, hB2⟩))
      · cases h1 with | cropDim hs1 hb1 hB1 =>
        exact .cropDim hs1 hb1 ((fuse_pure_view_iff hNC2 hCS).mpr (Or.inr ⟨c, st₁, rfl, hB1⟩))
  case sliceBuffer.sliceBuffer =>
    simp only [stmtHasNoClosures] at hNC2
    split at hF <;> [injection hF with hF; contradiction]; subst hF
    rename_i hCond; simp only [Bool.and_eq_true, beq_iff_eq, optExprListEq_iff] at hCond; rcases hCond with ⟨⟨⟨rfl, rfl⟩, hP⟩, hCS⟩
    rw [evalStmts2_iff]; constructor
    · intro h; cases h with | sliceBuffer hs hb hB =>
      have hsEq := eval_pure_ok_st_eq (evalOptIntExprList_of_isPure _ _ _ env st st _ hP) hb; subst hsEq
      rcases (fuse_pure_view_iff hNC2 hCS).mp hB with ⟨st₁, h1, h2⟩ | ⟨c, st₁, rfl, h1⟩
      · exact Or.inl ⟨st₁, .sliceBuffer hs hb h1, .sliceBuffer hs (eval_pure_ok_transfer (evalOptIntExprList_of_isPure _ _ _ env st₁ _ _ hP) hb) h2⟩
      · exact Or.inr ⟨c, st₁, rfl, .sliceBuffer hs hb h1⟩
    · rintro (⟨st₁, h1, h2⟩ | ⟨c, st₁, rfl, h1⟩)
      · cases h1 with | sliceBuffer hs1 hb1 hB1 => cases h2 with | sliceBuffer hs2 hb2 hB2 =>
        rw [hs1] at hs2; cases hs2
        have hsEq := eval_pure_ok_st_eq (evalOptIntExprList_of_isPure _ _ _ env st st _ hP) hb1; subst hsEq
        have hb2' := eval_pure_ok_transfer (evalOptIntExprList_of_isPure _ (fun _ => true) _ env st₁ _ _ hP) hb1
        rw [hb2'] at hb2; cases hb2
        exact .sliceBuffer hs1 hb1 ((fuse_pure_view_iff hNC2 hCS).mpr (Or.inl ⟨st₁, hB1, hB2⟩))
      · cases h1 with | sliceBuffer hs1 hb1 hB1 =>
        exact .sliceBuffer hs1 hb1 ((fuse_pure_view_iff hNC2 hCS).mpr (Or.inr ⟨c, st₁, rfl, hB1⟩))
  case sliceDim.sliceDim =>
    simp only [stmtHasNoClosures] at hNC2
    split at hF <;> [injection hF with hF; contradiction]; subst hF
    rename_i hCond; simp only [Bool.and_eq_true, beq_iff_eq, exprEq_iff] at hCond; rcases hCond with ⟨⟨⟨⟨rfl, rfl⟩, rfl⟩, hP⟩, hCS⟩
    rw [evalStmts2_iff]; constructor
    · intro h; cases h with | sliceDim hs hb hB =>
      have hsEq := eval_pure_ok_st_eq (evalIntExpr_of_isPure (td₂ := fun _ => true) (st₂ := st) hP) hb; subst hsEq
      rcases (fuse_pure_view_iff hNC2 hCS).mp hB with ⟨st₁, h1, h2⟩ | ⟨c, st₁, rfl, h1⟩
      · exact Or.inl ⟨st₁, .sliceDim hs hb h1, .sliceDim hs (eval_pure_ok_transfer (evalIntExpr_of_isPure hP) hb) h2⟩
      · exact Or.inr ⟨c, st₁, rfl, .sliceDim hs hb h1⟩
    · rintro (⟨st₁, h1, h2⟩ | ⟨c, st₁, rfl, h1⟩)
      · cases h1 with | sliceDim hs1 hb1 hB1 => cases h2 with | sliceDim hs2 hb2 hB2 =>
        rw [hs1] at hs2; cases hs2
        have hsEq := eval_pure_ok_st_eq (evalIntExpr_of_isPure (td₂ := fun _ => true) (st₂ := st) hP) hb1; subst hsEq
        have hb2' := eval_pure_ok_transfer (evalIntExpr_of_isPure (td₁ := fun _ => true) (st₁ := st₁) hP) hb1
        rw [hb2'] at hb2; cases hb2
        exact .sliceDim hs1 hb1 ((fuse_pure_view_iff hNC2 hCS).mpr (Or.inl ⟨st₁, hB1, hB2⟩))
      · cases h1 with | sliceDim hs1 hb1 hB1 =>
        exact .sliceDim hs1 hb1 ((fuse_pure_view_iff hNC2 hCS).mpr (Or.inr ⟨c, st₁, rfl, hB1⟩))
  case transpose.transpose =>
    simp only [stmtHasNoClosures] at hNC2
    split at hF <;> [injection hF with hF; contradiction]; subst hF
    rename_i hCond; simp only [Bool.and_eq_true, beq_iff_eq] at hCond; rcases hCond with ⟨⟨rfl, rfl⟩, hCS⟩
    rw [evalStmts2_iff]; constructor
    · intro h; cases h with | transpose hs hB =>
      rcases (fuse_pure_view_iff hNC2 hCS).mp hB with ⟨st₁, h1, h2⟩ | ⟨c, st₁, rfl, h1⟩
      · exact Or.inl ⟨st₁, .transpose hs h1, .transpose hs h2⟩
      · exact Or.inr ⟨c, st₁, rfl, .transpose hs h1⟩
    · rintro (⟨st₁, h1, h2⟩ | ⟨c, st₁, rfl, h1⟩)
      · cases h1 with | transpose hs1 hb1 => cases h2 with | transpose hs2 hb2 =>
        rw [hs1] at hs2; cases hs2
        exact .transpose hs1 ((fuse_pure_view_iff hNC2 hCS).mpr (Or.inl ⟨st₁, hb1, hb2⟩))
      · cases h1 with | transpose hs1 hb1 =>
        exact .transpose hs1 ((fuse_pure_view_iff hNC2 hCS).mpr (Or.inr ⟨c, st₁, rfl, hb1⟩))

theorem fuseAdjacent_evalStmts_iff :
    ∀ (ss : List Stmt) {env : Env} {st : RuntimeState} {out : EvalOutcome},
      stmtListHasNoClosures ss = true →
      (EvalStmts rtEnv env st (fuseAdjacent ss) out ↔ EvalStmts rtEnv env st ss out)
  | [], _, _, _, _ => by simp [fuseAdjacent]
  | [_], _, _, _, _ => by simp [fuseAdjacent]
  | s1 :: s2 :: rest, env, st, out, hNC => by
    simp only [stmtListHasNoClosures, Bool.and_eq_true] at hNC
    unfold fuseAdjacent
    cases hF : fusePair s1 s2 with
    | none =>
      constructor
      · intro h; cases h with
        | cons_ok h1 hR => exact .cons_ok h1 ((fuseAdjacent_evalStmts_iff (s2 :: rest) (by simp [stmtListHasNoClosures, hNC.2])).mp hR)
        | cons_fail h1 => exact .cons_fail h1
      · intro h; cases h with
        | cons_ok h1 hR => exact .cons_ok h1 ((fuseAdjacent_evalStmts_iff (s2 :: rest) (by simp [stmtListHasNoClosures, hNC.2])).mpr hR)
        | cons_fail h1 => exact .cons_fail h1
    | some fused =>
      rw [fuseAdjacent_evalStmts_iff (fused :: rest) (by simp [stmtListHasNoClosures, fusePair_hasNoClosures hF hNC.1 hNC.2.1, hNC.2.2])]
      constructor
      · intro h; cases h with
        | cons_ok h1 hR =>
          rcases evalStmts2_iff.mp ((fusePair_eval_iff hF hNC.2.1).mp h1) with ⟨st₁, ha, hb⟩ | ⟨_, _, hEq, _⟩
          · exact .cons_ok ha (.cons_ok hb hR)
          · cases hEq
        | cons_fail h1 =>
          rcases evalStmts2_iff.mp ((fusePair_eval_iff hF hNC.2.1).mp h1) with ⟨st₁, ha, hb⟩ | ⟨c, st₁, hEq, ha⟩
          · exact .cons_ok ha (.cons_fail hb)
          · cases hEq; exact .cons_fail ha
      · intro h; cases h with
        | cons_ok ha hR => cases hR with
          | cons_ok hb hRest =>
            exact .cons_ok ((fusePair_eval_iff hF hNC.2.1).mpr (evalStmts2_iff.mpr (Or.inl ⟨_, ha, hb⟩))) hRest
          | cons_fail hb =>
            exact .cons_fail ((fusePair_eval_iff hF hNC.2.1).mpr (evalStmts2_iff.mpr (Or.inl ⟨_, ha, hb⟩)))
        | cons_fail ha =>
          exact .cons_fail ((fusePair_eval_iff hF hNC.2.1).mpr (evalStmts2_iff.mpr (Or.inr ⟨_, _, rfl, ha⟩)))
termination_by ss => ss.length

private theorem fuse_loopIters_iff {sym : Var} {body body' : Stmt} {env : Env}
    {iters : List Int} {st : RuntimeState} {out : EvalOutcome}
    (hB : ∀ i s o, EvalStmt rtEnv (env.set sym (.int i)) s body' o ↔ EvalStmt rtEnv (env.set sym (.int i)) s body o) :
    EvalLoopIters rtEnv env st sym body' iters out ↔ EvalLoopIters rtEnv env st sym body iters out := by
  induction iters generalizing st with
  | nil =>
    exact ⟨fun h => by cases h; exact .nil .., fun h => by cases h; exact .nil ..⟩
  | cons i rest ih =>
    exact ⟨fun h => by cases h with | cons_ok a b => exact .cons_ok ((hB i st _).mp a) (ih.mp b) | cons_fail a => exact .cons_fail ((hB i st _).mp a),
           fun h => by cases h with | cons_ok a b => exact .cons_ok ((hB i st _).mpr a) (ih.mpr b) | cons_fail a => exact .cons_fail ((hB i st _).mpr a)⟩

/-- Bidirectional sequential evaluation equivalence for `fuseSiblings`. -/
theorem fuseSiblings_eval_iff_all :
    (∀ (s : Stmt) {env : Env} {st : RuntimeState} {out : EvalOutcome},
      stmtHasNoClosures s = true →
      (EvalStmt rtEnv env st (fuseSiblings s) out ↔ EvalStmt rtEnv env st s out)) ∧
    (∀ (ss : List Stmt) {env : Env} {st : RuntimeState} {out : EvalOutcome},
      stmtListHasNoClosures ss = true →
      (EvalStmts rtEnv env st (fuseSiblingsList ss) out ↔ EvalStmts rtEnv env st ss out)) := by
  suffices h : ∀ n : Nat,
      (∀ (s : Stmt), sizeOf s ≤ n → ∀ {env st out}, stmtHasNoClosures s = true →
        (EvalStmt rtEnv env st (fuseSiblings s) out ↔ EvalStmt rtEnv env st s out)) ∧
      (∀ (ss : List Stmt), sizeOf ss ≤ n → ∀ {env st out}, stmtListHasNoClosures ss = true →
        (EvalStmts rtEnv env st (fuseSiblingsList ss) out ↔ EvalStmts rtEnv env st ss out)) by
    exact ⟨fun s => (h (sizeOf s)).1 s le_rfl, fun ss => (h (sizeOf ss)).2 ss le_rfl⟩
  intro n; induction n using Nat.strong_induction_on with
  | ind n ih =>
    constructor
    · intro s hle env st out hNC; cases s with
      | nop | callStmt _ _ _ _ _ | copyStmt _ _ _ _ _ _ | check _ => exact Iff.rfl
      | letStmt lets body isCl isCo maxS =>
        cases isCl with
        | true => simp [stmtHasNoClosures] at hNC
        | false =>
          simp only [stmtHasNoClosures, Bool.not_false, Bool.true_and] at hNC
          simp only [fuseSiblings, Bool.false_eq_true, ↓reduceIte]
          exact ⟨fun h => by cases h with | let_stmt a b => exact .let_stmt a (((ih _ (by simp at hle; omega)).1 body le_rfl hNC).mp b),
                 fun h => by cases h with | let_stmt a b => exact .let_stmt a (((ih _ (by simp at hle; omega)).1 body le_rfl hNC).mpr b)⟩
      | block ss =>
        have hLNC := ((fuseSiblings_props_all { inputs := [], outputs := [], buffers := [], funcs := [] }).2 ss).1 hNC
        have hAdj := fuseAdjacent_evalStmts_iff (rtEnv := rtEnv) (env := env) (st := st) (out := out) (fuseSiblingsList ss) hLNC
        have hRec := (ih _ (by simp at hle; omega)).2 ss le_rfl (env := env) (st := st) (out := out) hNC
        exact ⟨fun h => by cases h with | block hs => exact .block (hRec.mp (hAdj.mp hs)),
               fun h => by cases h with | block hs => exact .block (hAdj.mpr (hRec.mpr hs))⟩
      | loop sym mw bounds step? body =>
        have hB : ∀ i s0 o, EvalStmt rtEnv (env.set sym (.int i)) s0 (fuseSiblings body) o ↔
            EvalStmt rtEnv (env.set sym (.int i)) s0 body o :=
          fun i s0 o => (ih _ (by simp at hle; omega)).1 body le_rfl hNC
        exact ⟨fun h => by cases h with | loop a b c d e => exact .loop a b c d ((fuse_loopIters_iff hB).mp e),
               fun h => by cases h with | loop a b c d e => exact .loop a b c d ((fuse_loopIters_iff hB).mpr e)⟩
      | allocate _ _ _ _ body =>
        exact ⟨fun h => by cases h with | allocate_ok a b c d e f => exact .allocate_ok a b c d e (((ih _ (by simp at hle; omega)).1 body le_rfl hNC).mp f) | allocate_fail a b c => exact .allocate_fail a b c,
               fun h => by cases h with | allocate_ok a b c d e f => exact .allocate_ok a b c d e (((ih _ (by simp at hle; omega)).1 body le_rfl hNC).mpr f) | allocate_fail a b c => exact .allocate_fail a b c⟩
      | makeBuffer _ _ _ _ body =>
        exact ⟨fun h => by cases h with | makeBuffer_ok a b c d e f => exact .makeBuffer_ok a b c d e (((ih _ (by simp at hle; omega)).1 body le_rfl hNC).mp f) | makeBuffer_fail a b c d e => exact .makeBuffer_fail a b c d e,
               fun h => by cases h with | makeBuffer_ok a b c d e f => exact .makeBuffer_ok a b c d e (((ih _ (by simp at hle; omega)).1 body le_rfl hNC).mpr f) | makeBuffer_fail a b c d e => exact .makeBuffer_fail a b c d e⟩
      | cloneBuffer _ _ body =>
        exact ⟨fun h => by cases h with | cloneBuffer a b => exact .cloneBuffer a (((ih _ (by simp at hle; omega)).1 body le_rfl hNC).mp b),
               fun h => by cases h with | cloneBuffer a b => exact .cloneBuffer a (((ih _ (by simp at hle; omega)).1 body le_rfl hNC).mpr b)⟩
      | cropBuffer _ _ _ body =>
        exact ⟨fun h => by cases h with | cropBuffer a b c => exact .cropBuffer a b (((ih _ (by simp at hle; omega)).1 body le_rfl hNC).mp c),
               fun h => by cases h with | cropBuffer a b c => exact .cropBuffer a b (((ih _ (by simp at hle; omega)).1 body le_rfl hNC).mpr c)⟩
      | cropDim _ _ _ _ body =>
        exact ⟨fun h => by cases h with | cropDim a b c => exact .cropDim a b (((ih _ (by simp at hle; omega)).1 body le_rfl hNC).mp c),
               fun h => by cases h with | cropDim a b c => exact .cropDim a b (((ih _ (by simp at hle; omega)).1 body le_rfl hNC).mpr c)⟩
      | sliceBuffer _ _ _ body =>
        exact ⟨fun h => by cases h with | sliceBuffer a b c => exact .sliceBuffer a b (((ih _ (by simp at hle; omega)).1 body le_rfl hNC).mp c),
               fun h => by cases h with | sliceBuffer a b c => exact .sliceBuffer a b (((ih _ (by simp at hle; omega)).1 body le_rfl hNC).mpr c)⟩
      | sliceDim _ _ _ _ body =>
        exact ⟨fun h => by cases h with | sliceDim a b c => exact .sliceDim a b (((ih _ (by simp at hle; omega)).1 body le_rfl hNC).mp c),
               fun h => by cases h with | sliceDim a b c => exact .sliceDim a b (((ih _ (by simp at hle; omega)).1 body le_rfl hNC).mpr c)⟩
      | transpose _ _ _ body =>
        exact ⟨fun h => by cases h with | transpose a b => exact .transpose a (((ih _ (by simp at hle; omega)).1 body le_rfl hNC).mp b),
               fun h => by cases h with | transpose a b => exact .transpose a (((ih _ (by simp at hle; omega)).1 body le_rfl hNC).mpr b)⟩
      | async _ task body =>
        simp only [stmtHasNoClosures, Bool.and_eq_true] at hNC
        exact ⟨fun h => by cases h with | async_seq a b => exact .async_seq (((ih _ (by simp at hle; omega)).1 task le_rfl hNC.1).mp a) (((ih _ (by simp at hle; omega)).1 body le_rfl hNC.2).mp b),
               fun h => by cases h with | async_seq a b => exact .async_seq (((ih _ (by simp at hle; omega)).1 task le_rfl hNC.1).mpr a) (((ih _ (by simp at hle; omega)).1 body le_rfl hNC.2).mpr b)⟩
    · intro ss hle env st out hNC; cases ss with
      | nil => exact Iff.rfl
      | cons s rest =>
        simp only [stmtListHasNoClosures, Bool.and_eq_true] at hNC
        exact ⟨fun h => by cases h with | cons_ok a b => exact .cons_ok (((ih _ (by simp at hle; omega)).1 s le_rfl hNC.1).mp a) (((ih _ (by simp at hle; omega)).2 rest le_rfl hNC.2).mp b) | cons_fail a => exact .cons_fail (((ih _ (by simp at hle; omega)).1 s le_rfl hNC.1).mp a),
               fun h => by cases h with | cons_ok a b => exact .cons_ok (((ih _ (by simp at hle; omega)).1 s le_rfl hNC.1).mpr a) (((ih _ (by simp at hle; omega)).2 rest le_rfl hNC.2).mpr b) | cons_fail a => exact .cons_fail (((ih _ (by simp at hle; omega)).1 s le_rfl hNC.1).mpr a)⟩

theorem fuseSiblings_evalStmt_iff {env : Env} {st : RuntimeState} {s : Stmt} {out : EvalOutcome}
    (hNC : stmtHasNoClosures s = true) :
    EvalStmt rtEnv env st (fuseSiblings s) out ↔ EvalStmt rtEnv env st s out :=
  fuseSiblings_eval_iff_all.1 s hNC

end FuseEval

end Slinky.Builder
