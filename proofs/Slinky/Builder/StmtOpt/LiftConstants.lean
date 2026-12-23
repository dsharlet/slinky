/-
Verified constant-lifting pass (`liftConstants`).

Mirrors C++ `constant_lifter` (`slinky/builder/optimizations.cc`): walks non-closure `let_stmt`
nodes, lifts literal constant bindings (`.const _` and `.constBuf _`) to a single root
`let_stmt` with `isConst = true`, and removes emptied inner `let_stmt` wrappers.

Requires global binder uniqueness (`StmtBindersUnique`, established by `deshadow`), which
guarantees that lifted constant variables are pairwise distinct, disjoint from all remaining
binders, and disjoint from the free variables of the input statement.

Proves:
- `liftConstants_hasNoClosures`
- `liftConstants_allCallsInSpec`
- `liftConstants_evalStmt_iff` (bidirectional `EvalStmt` equivalence)

Does NOT import `Slinky.Builder.Concurrency.NoFail` (kept below `Emit.lean` in the import DAG).
-/

module

public import Slinky.Builder.StmtOpt.Deshadow

@[expose] public section

namespace Slinky.Builder

/-! ### Section 1: Constant Predicates & `liftConstants` Pass -/

/-- Whether an expression is a literal constant (`.const` or `.constBuf`). -/
def isConstExpr : Expr → Bool
  | .const _ | .constBuf _ => true
  | _ => false

/-- Evaluate a literal constant expression independent of `env` and `st`. -/
def evalConstExpr : Expr → Option RuntimeVal
  | .const c => some (.int c)
  | .constBuf cb => some (.buf (BufferVal.ofConst cb))
  | _ => none

theorem isConstExpr_iff_evalConstExpr {e : Expr} :
    isConstExpr e = true ↔ ∃ val, evalConstExpr e = some val := by
  cases e <;> simp [isConstExpr, evalConstExpr]

theorem evalExpr_of_evalConstExpr {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {env : Env} {st : RuntimeState} {e : Expr} {val : RuntimeVal}
    (h : evalConstExpr e = some val) :
    evalExpr fnEnv td env st e = .ok (val, st) := by
  cases e with
  | const c => simp [evalConstExpr] at h; subst h; simp [evalExpr]
  | constBuf cb => simp [evalConstExpr] at h; subst h; simp [evalExpr]
  | _ => simp [evalConstExpr] at h

/-- Partition `letStmt` bindings into `(constLets, remainingLets)` preserving relative order. -/
def partitionConstLets : List (Var × Expr) → List (Var × Expr) × List (Var × Expr)
  | [] => ([], [])
  | (v, e) :: rest =>
    let (cs, rem) := partitionConstLets rest
    if isConstExpr e then ((v, e) :: cs, rem) else (cs, (v, e) :: rem)

mutual

/-- Strip literal constant bindings from non-closure `letStmt`s, collecting them in order. -/
def stripConsts : Stmt → Stmt × List (Var × Expr)
  | .nop => (.nop, [])
  | .callStmt opId ins outs scalars attrs => (.callStmt opId ins outs scalars attrs, [])
  | .copyStmt copyOp src srcX dst dstX pad? => (.copyStmt copyOp src srcX dst dstX pad?, [])
  | .letStmt lets body isCl isCo maxS =>
    if isCl then (.letStmt lets body true isCo maxS, [])
    else
      let (cs, rem) := partitionConstLets lets
      let (body', bodyLifted) := stripConsts body
      let s' := if rem.isEmpty then body' else .letStmt rem body' false isCo maxS
      (s', cs ++ bodyLifted)
  | .block ss =>
    let (ss', lifted) := stripConstsList ss
    (.block ss', lifted)
  | .loop sym mw bounds step? body =>
    let (body', lifted) := stripConsts body
    (.loop sym mw bounds step? body', lifted)
  | .allocate sym storage es dims body =>
    let (body', lifted) := stripConsts body
    (.allocate sym storage es dims body', lifted)
  | .makeBuffer sym base? es? dims body =>
    let (body', lifted) := stripConsts body
    (.makeBuffer sym base? es? dims body', lifted)
  | .cloneBuffer sym src body =>
    let (body', lifted) := stripConsts body
    (.cloneBuffer sym src body', lifted)
  | .cropBuffer sym src bounds body =>
    let (body', lifted) := stripConsts body
    (.cropBuffer sym src bounds body', lifted)
  | .cropDim sym src dim bounds body =>
    let (body', lifted) := stripConsts body
    (.cropDim sym src dim bounds body', lifted)
  | .sliceBuffer sym src atCoords body =>
    let (body', lifted) := stripConsts body
    (.sliceBuffer sym src atCoords body', lifted)
  | .sliceDim sym src dim atCoord body =>
    let (body', lifted) := stripConsts body
    (.sliceDim sym src dim atCoord body', lifted)
  | .transpose sym src dims body =>
    let (body', lifted) := stripConsts body
    (.transpose sym src dims body', lifted)
  | .async sym? task body =>
    let (task', l1) := stripConsts task
    let (body', l2) := stripConsts body
    (.async sym? task' body', l1 ++ l2)
  | .check cond => (.check cond, [])

/-- Strip literal constant bindings across a list of statements. -/
def stripConstsList : List Stmt → List Stmt × List (Var × Expr)
  | [] => ([], [])
  | s :: rest =>
    let (s', l1) := stripConsts s
    let (rest', l2) := stripConstsList rest
    (s' :: rest', l1 ++ l2)

end

/-- Top-level constant-lifting pass: hoists all stripped literal constant `let_stmt` bindings
    into a single root `let_stmt` with `isConst = true`. -/
def liftConstants (s : Stmt) : Stmt :=
  let (body', lifted) := stripConsts s
  if lifted.isEmpty then s else .letStmt lifted body' false true none

/-! ### Section 2: Structural & Partition Properties -/

theorem partitionConstLets_isConst {lets : List (Var × Expr)} :
    ∀ p ∈ (partitionConstLets lets).1, isConstExpr p.2 = true := by
  induction lets with
  | nil => simp [partitionConstLets]
  | cons p rest ih =>
    rcases p with ⟨v, e⟩
    simp only [partitionConstLets]
    split
    · intro q hq; rcases List.mem_cons.mp hq with rfl | hq
      · assumption
      · exact ih q hq
    · exact ih

theorem partitionConstLets_sub_fst {lets : List (Var × Expr)} :
    (∀ v ∈ (partitionConstLets lets).1.map Prod.fst, v ∈ lets.map Prod.fst) ∧
    (∀ v ∈ (partitionConstLets lets).2.map Prod.fst, v ∈ lets.map Prod.fst) := by
  induction lets with
  | nil => simp [partitionConstLets]
  | cons p rest ih =>
    rcases p with ⟨v, e⟩
    simp only [partitionConstLets, List.map_cons]
    split
    · exact ⟨fun x hx => by
        rcases List.mem_cons.mp hx with rfl | hx
        · exact List.mem_cons_self
        · exact List.mem_cons_of_mem _ (ih.1 x hx),
        fun x hx => List.mem_cons_of_mem _ (ih.2 x hx)⟩
    · exact ⟨fun x hx => List.mem_cons_of_mem _ (ih.1 x hx),
        fun x hx => by
          rcases List.mem_cons.mp hx with rfl | hx
          · exact List.mem_cons_self
          · exact List.mem_cons_of_mem _ (ih.2 x hx)⟩

theorem partitionConstLets_nodup_and_disj {lets : List (Var × Expr)}
    (hNd : (lets.map Prod.fst).Nodup) :
    ((partitionConstLets lets).1.map Prod.fst).Nodup ∧
    ((partitionConstLets lets).2.map Prod.fst).Nodup ∧
    (∀ v ∈ (partitionConstLets lets).2.map Prod.fst, v ∉ (partitionConstLets lets).1.map Prod.fst) := by
  induction lets with
  | nil => simp [partitionConstLets]
  | cons p rest ih =>
    rcases p with ⟨v, e⟩
    simp only [List.map_cons, List.nodup_cons] at hNd
    obtain ⟨hNd1, hNd2, hDisj⟩ := ih hNd.2
    have hNotIn1 : v ∉ (partitionConstLets rest).1.map Prod.fst :=
      fun h => hNd.1 (partitionConstLets_sub_fst.1 v h)
    have hNotIn2 : v ∉ (partitionConstLets rest).2.map Prod.fst :=
      fun h => hNd.1 (partitionConstLets_sub_fst.2 v h)
    simp only [partitionConstLets]
    split
    · refine ⟨List.nodup_cons.mpr ⟨hNotIn1, hNd1⟩, hNd2, fun x hx hMem => ?_⟩
      rcases List.mem_cons.mp hMem with rfl | hMem
      · exact hNotIn2 hx
      · exact hDisj x hx hMem
    · refine ⟨hNd1, List.nodup_cons.mpr ⟨hNotIn2, hNd2⟩, fun x hx hMem => ?_⟩
      rcases List.mem_cons.mp hx with rfl | hx
      · exact hNotIn1 hMem
      · exact hDisj x hx hMem

/-- Structural postconditions of `stripConsts` / `stripConstsList`. -/
structure StripConstsProps (origBinders outBinders : List Var) (lifted : List (Var × Expr)) : Prop where
  lifted_const : ∀ p ∈ lifted, isConstExpr p.2 = true
  lifted_sub : ∀ v ∈ lifted.map Prod.fst, v ∈ origBinders
  out_sub : ∀ v ∈ outBinders, v ∈ origBinders
  lifted_nodup : origBinders.Nodup → (lifted.map Prod.fst).Nodup
  out_disj_lifted : origBinders.Nodup → ∀ v ∈ outBinders, v ∉ lifted.map Prod.fst

private theorem nodup_append_disj {α : Type _} {l₁ l₂ : List α} (h : (l₁ ++ l₂).Nodup) :
    l₁.Nodup ∧ l₂.Nodup ∧ (∀ x ∈ l₁, x ∉ l₂) := by
  have h' := List.nodup_append.mp h
  exact ⟨h'.1, h'.2.1, fun x hx hy => h'.2.2 x hx x hy rfl⟩

private theorem stripConstsProps_combine {ob1 ob2 o1 o2 : List Var} {l1 l2 : List (Var × Expr)}
    (p1 : StripConstsProps ob1 o1 l1) (p2 : StripConstsProps ob2 o2 l2) :
    StripConstsProps (ob1 ++ ob2) (o1 ++ o2) (l1 ++ l2) where
  lifted_const p hp := (List.mem_append.mp hp).elim (p1.lifted_const p) (p2.lifted_const p)
  lifted_sub v hv := by
    rw [List.map_append, List.mem_append] at hv
    exact hv.elim (fun h => List.mem_append_left _ (p1.lifted_sub v h))
      (fun h => List.mem_append_right _ (p2.lifted_sub v h))
  out_sub v hv :=
    (List.mem_append.mp hv).elim (fun h => List.mem_append_left _ (p1.out_sub v h))
      (fun h => List.mem_append_right _ (p2.out_sub v h))
  lifted_nodup hNd := by
    obtain ⟨hNd1, hNd2, hDisj⟩ := nodup_append_disj hNd
    rw [List.map_append]
    exact List.nodup_append.mpr ⟨p1.lifted_nodup hNd1, p2.lifted_nodup hNd2,
      fun a ha b hb hab => by subst hab; exact hDisj a (p1.lifted_sub a ha) (p2.lifted_sub a hb)⟩
  out_disj_lifted hNd v hv hMem := by
    obtain ⟨hNd1, hNd2, hDisj⟩ := nodup_append_disj hNd
    rw [List.map_append, List.mem_append] at hMem
    rcases List.mem_append.mp hv with h1 | h2
    · rcases hMem with hl1 | hl2
      · exact p1.out_disj_lifted hNd1 v h1 hl1
      · exact hDisj v (p1.out_sub v h1) (p2.lifted_sub v hl2)
    · rcases hMem with hl1 | hl2
      · exact hDisj v (p1.lifted_sub v hl1) (p2.out_sub v h2)
      · exact p2.out_disj_lifted hNd2 v h2 hl2

private theorem stripConstsProps_cons {sym : Var} {ob o : List Var} {l : List (Var × Expr)}
    (p : StripConstsProps ob o l) :
    StripConstsProps (sym :: ob) (sym :: o) l where
  lifted_const := p.lifted_const
  lifted_sub v hv := List.mem_cons_of_mem _ (p.lifted_sub v hv)
  out_sub v hv := by
    rcases List.mem_cons.mp hv with rfl | hv
    · exact List.mem_cons_self
    · exact List.mem_cons_of_mem _ (p.out_sub v hv)
  lifted_nodup hNd := p.lifted_nodup (List.nodup_cons.mp hNd).2
  out_disj_lifted hNd v hv hMem := by
    obtain ⟨hNotIn, hNd'⟩ := List.nodup_cons.mp hNd
    rcases List.mem_cons.mp hv with rfl | hv
    · exact hNotIn (p.lifted_sub v hMem)
    · exact p.out_disj_lifted hNd' v hv hMem

private theorem stripConstsProps_nil (ob : List Var) : StripConstsProps ob ob [] where
  lifted_const _ hp := by simp at hp
  lifted_sub _ hv := by simp at hv
  out_sub _ hv := hv
  lifted_nodup _ := List.nodup_nil
  out_disj_lifted _ _ _ h := by simp at h

theorem stripConsts_props_all (spec : PipelineSpec) :
    (∀ s : Stmt,
      StripConstsProps (stmtBinders s) (stmtBinders (stripConsts s).1) (stripConsts s).2 ∧
      (stmtHasNoClosures s = true → stmtHasNoClosures (stripConsts s).1 = true) ∧
      (AllCallsInSpec spec (stripConsts s).1 ↔ AllCallsInSpec spec s)) ∧
    (∀ ss : List Stmt,
      StripConstsProps (stmtListBinders ss) (stmtListBinders (stripConstsList ss).1) (stripConstsList ss).2 ∧
      (stmtListHasNoClosures ss = true → stmtListHasNoClosures (stripConstsList ss).1 = true) ∧
      (AllCallsInSpecList spec (stripConstsList ss).1 ↔ AllCallsInSpecList spec ss)) := by
  suffices h : ∀ (n : Nat),
      (∀ s : Stmt, sizeOf s ≤ n →
        StripConstsProps (stmtBinders s) (stmtBinders (stripConsts s).1) (stripConsts s).2 ∧
        (stmtHasNoClosures s = true → stmtHasNoClosures (stripConsts s).1 = true) ∧
        (AllCallsInSpec spec (stripConsts s).1 ↔ AllCallsInSpec spec s)) ∧
      (∀ ss : List Stmt, sizeOf ss ≤ n →
        StripConstsProps (stmtListBinders ss) (stmtListBinders (stripConstsList ss).1) (stripConstsList ss).2 ∧
        (stmtListHasNoClosures ss = true → stmtListHasNoClosures (stripConstsList ss).1 = true) ∧
        (AllCallsInSpecList spec (stripConstsList ss).1 ↔ AllCallsInSpecList spec ss)) by
    exact ⟨fun s => (h (sizeOf s)).1 s le_rfl, fun ss => (h (sizeOf ss)).2 ss le_rfl⟩
  intro n; induction n using Nat.strong_induction_on with
  | ind n ih =>
    constructor
    · intro s hle
      cases s with
      | nop | callStmt _ _ _ _ _ | copyStmt _ _ _ _ _ _ | check _ =>
        exact ⟨stripConstsProps_nil _, fun h => h, Iff.rfl⟩
      | letStmt lets body isCl isCo maxS =>
        cases isCl with
        | true => exact ⟨stripConstsProps_nil _, fun h => h, Iff.rfl⟩
        | false =>
          obtain ⟨hPB, hNCB, hACB⟩ := (ih _ (by simp at hle; omega)).1 body le_rfl
          have hPartProps : StripConstsProps (lets.map Prod.fst) ((partitionConstLets lets).2.map Prod.fst)
              (partitionConstLets lets).1 :=
            ⟨partitionConstLets_isConst, partitionConstLets_sub_fst.1, partitionConstLets_sub_fst.2,
              fun hNd => (partitionConstLets_nodup_and_disj hNd).1,
              fun hNd => (partitionConstLets_nodup_and_disj hNd).2.2⟩
          have hComb := stripConstsProps_combine hPartProps hPB
          simp only [stripConsts, Bool.false_eq_true, ↓reduceIte, stmtBinders, stmtHasNoClosures,
            Bool.not_false, Bool.true_and, AllCallsInSpec]
          split
          · rename_i hEmp
            have hRemNil : (partitionConstLets lets).2 = [] := List.isEmpty_iff.mp hEmp
            rw [hRemNil, List.map_nil, List.nil_append] at hComb
            exact ⟨hComb, hNCB, hACB⟩
          · exact ⟨hComb, hNCB, hACB⟩
      | block ss =>
        exact (ih _ (by simp at hle; omega)).2 ss le_rfl
      | loop _ _ _ _ body | allocate _ _ _ _ body | makeBuffer _ _ _ _ body
      | cloneBuffer _ _ body | cropBuffer _ _ _ body | cropDim _ _ _ _ body
      | sliceBuffer _ _ _ body | sliceDim _ _ _ _ body | transpose _ _ _ body =>
        obtain ⟨hPB, hNCB, hACB⟩ := (ih _ (by simp at hle; omega)).1 body le_rfl
        exact ⟨stripConstsProps_cons hPB, hNCB, hACB⟩
      | async sym? task body =>
        obtain ⟨hPT, hNCT, hACT⟩ := (ih _ (by simp at hle; omega)).1 task le_rfl
        obtain ⟨hPB, hNCB, hACB⟩ := (ih _ (by simp at hle; omega)).1 body le_rfl
        have hP2 : StripConstsProps (sym?.toList ++ stmtBinders body)
            (sym?.toList ++ stmtBinders (stripConsts body).1) (stripConsts body).2 := by
          cases sym? with
          | none => exact hPB
          | some v => exact stripConstsProps_cons hPB
        have hComb := stripConstsProps_combine hPT hP2
        simp only [← List.append_assoc] at hComb
        refine ⟨hComb, fun h => ?_, ?_⟩
        · simp only [stripConsts, stmtHasNoClosures, Bool.and_eq_true] at h ⊢
          exact ⟨hNCT h.1, hNCB h.2⟩
        · simp only [stripConsts, AllCallsInSpec]
          exact and_congr hACT hACB
    · intro ss hle
      cases ss with
      | nil => exact ⟨stripConstsProps_nil _, fun h => h, Iff.rfl⟩
      | cons s rest =>
        obtain ⟨hPS, hNCS, hACS⟩ := (ih _ (by simp at hle; omega)).1 s le_rfl
        obtain ⟨hPR, hNCR, hACR⟩ := (ih _ (by simp at hle; omega)).2 rest le_rfl
        refine ⟨stripConstsProps_combine hPS hPR, fun h => ?_, ?_⟩
        · simp only [stripConstsList, stmtListHasNoClosures, Bool.and_eq_true] at h ⊢
          exact ⟨hNCS h.1, hNCR h.2⟩
        · simp only [stripConstsList, AllCallsInSpecList]
          exact and_congr hACS hACR

theorem liftConstants_hasNoClosures {s : Stmt} (h : stmtHasNoClosures s = true) :
    stmtHasNoClosures (liftConstants s) = true := by
  unfold liftConstants; dsimp only
  split
  · exact h
  · simp only [stmtHasNoClosures, Bool.not_false, Bool.true_and]
    exact ((stripConsts_props_all { inputs := [], outputs := [], buffers := [], funcs := [] }).1 s).2.1 h

theorem liftConstants_allCallsInSpec {spec : PipelineSpec} {s : Stmt} :
    AllCallsInSpec spec (liftConstants s) ↔ AllCallsInSpec spec s := by
  unfold liftConstants; dsimp only
  split
  · exact Iff.rfl
  · exact ((stripConsts_props_all spec).1 s).2.2

/-! ### Section 3: Constant Environment Invariant & Let-Binding Evaluation -/

/-- Environment `env` binds every hoisted constant `(v, e) ∈ consts` to its constant value. -/
def ConstEnvOk (consts : List (Var × Expr)) (env : Env) : Prop :=
  ∀ v e, (v, e) ∈ consts → ∃ val, evalConstExpr e = some val ∧ env v = some val

theorem constEnvOk_mono {c1 c2 : List (Var × Expr)} {env : Env}
    (hSub : ∀ p ∈ c1, p ∈ c2) (h : ConstEnvOk c2 env) : ConstEnvOk c1 env :=
  fun v e hp => h v e (hSub (v, e) hp)

theorem constEnvOk_set {consts : List (Var × Expr)} {env : Env} {v : Var} {val : RuntimeVal}
    (hNotIn : v ∉ consts.map Prod.fst) (h : ConstEnvOk consts env) :
    ConstEnvOk consts (env.set v val) := by
  intro x e hx
  obtain ⟨vval, hEval, hEnv⟩ := h x e hx
  have hne : x ≠ v := fun heq => hNotIn (heq ▸ List.mem_map.mpr ⟨(x, e), hx, rfl⟩)
  exact ⟨vval, hEval, by simp [Env.set, hne, hEnv]⟩

/-- Evaluating a list of pure literal constant bindings always succeeds without mutating `st`,
    establishes `ConstEnvOk` when LHS variables are `Nodup`, and preserves `env` outside LHS vars. -/
theorem evalLetExprBindings_consts {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {consts : List (Var × Expr)} {env : Env} {st : RuntimeState}
    (hConst : ∀ p ∈ consts, isConstExpr p.2 = true)
    (hNd : (consts.map Prod.fst).Nodup) :
    ∃ env', evalLetExprBindings fnEnv td env st consts = .ok (env', st) ∧
      ConstEnvOk consts env' ∧
      (∀ x, x ∉ consts.map Prod.fst → env' x = env x) := by
  induction consts generalizing env with
  | nil => exact ⟨env, by simp [evalLetExprBindings], fun _ _ h => by simp at h, fun _ _ => rfl⟩
  | cons p rest ih =>
    rcases p with ⟨v, e⟩
    simp only [List.map_cons, List.nodup_cons] at hNd
    obtain ⟨val, hEval⟩ := isConstExpr_iff_evalConstExpr.mp (hConst (v, e) List.mem_cons_self)
    have hE := evalExpr_of_evalConstExpr (fnEnv := fnEnv) (td := td) (env := env) (st := st) hEval
    obtain ⟨env', hRest, hOk, hPres⟩ := ih (fun q hq => hConst q (List.mem_cons_of_mem _ hq)) hNd.2 (env := env.set v val)
    refine ⟨env', ?_, ?_, ?_⟩
    · simp only [evalLetExprBindings, hE, bind, Except.bind, hRest]
    · intro x ex hx
      rcases List.mem_cons.mp hx with hEq | hMem
      · cases hEq
        exact ⟨val, hEval, by rw [hPres v hNd.1]; simp [Env.set]⟩
      · exact hOk x ex hMem
    · intro x hx
      simp only [List.map_cons, List.mem_cons, not_or] at hx
      rw [hPres x hx.2]; simp [Env.set, hx.1]

/-- Key let-binding simulation lemma: evaluating `remLets` in `envOpt` (which already contains
    all lifted constants) produces the exact same `st₁` and agrees on `bodyFVs` with evaluating
    the full `lets` in `envOrig`, while preserving `ConstEnvOk allConsts`. -/
theorem partitionConstLets_eval {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {allConsts lets : List (Var × Expr)} {bodyFVs : List Var}
    {envOpt envOrig : Env} {st : RuntimeState}
    (hNd : (lets.map Prod.fst).Nodup)
    (hSub : ∀ p ∈ (partitionConstLets lets).1, p ∈ allConsts)
    (hDisj : ∀ v ∈ (partitionConstLets lets).2.map Prod.fst, v ∉ allConsts.map Prod.fst)
    (hConst : ConstEnvOk allConsts envOpt)
    (hAg : EnvAgreeOn (exprLetsFreeVars lets bodyFVs) envOpt envOrig) :
    (∀ {envOpt' : Env} {st₁ : RuntimeState},
      evalLetExprBindings fnEnv td envOpt st (partitionConstLets lets).2 = .ok (envOpt', st₁) →
      ∃ envOrig', evalLetExprBindings fnEnv td envOrig st lets = .ok (envOrig', st₁) ∧
        ConstEnvOk allConsts envOpt' ∧ EnvAgreeOn bodyFVs envOpt' envOrig') ∧
    (∀ {envOrig' : Env} {st₁ : RuntimeState},
      evalLetExprBindings fnEnv td envOrig st lets = .ok (envOrig', st₁) →
      ∃ envOpt', evalLetExprBindings fnEnv td envOpt st (partitionConstLets lets).2 = .ok (envOpt', st₁) ∧
        ConstEnvOk allConsts envOpt' ∧ EnvAgreeOn bodyFVs envOpt' envOrig') := by
  induction lets generalizing envOpt envOrig st with
  | nil =>
    simp only [partitionConstLets, evalLetExprBindings, exprLetsFreeVars] at hAg ⊢
    exact ⟨fun h => by cases h; exact ⟨envOrig, rfl, hConst, hAg⟩,
           fun h => by cases h; exact ⟨envOpt, rfl, hConst, hAg⟩⟩
  | cons p rest ih =>
    rcases p with ⟨v, e⟩
    simp only [List.map_cons, List.nodup_cons] at hNd
    simp only [exprLetsFreeVars] at hAg
    simp only [partitionConstLets] at hSub hDisj ⊢
    cases hIsC : isConstExpr e with
    | true =>
      simp only [hIsC, ↓reduceIte] at hSub hDisj ⊢
      obtain ⟨val, hEval, hEnvOpt⟩ := hConst v e (hSub (v, e) List.mem_cons_self)
      have hEOrig := evalExpr_of_evalConstExpr (fnEnv := fnEnv) (td := td) (env := envOrig) (st := st) hEval
      have hAgRest : EnvAgreeOn (exprLetsFreeVars rest bodyFVs) envOpt (envOrig.set v val) := by
        intro x hx
        by_cases hxv : x = v
        · subst hxv; simp [Env.set, hEnvOpt]
        · simp only [Env.set, beq_false_of_ne hxv]
          exact hAg x (List.mem_append_right _ (List.mem_filter.mpr ⟨hx, bne_iff_ne.mpr hxv⟩))
      have hIH := ih hNd.2 (fun q hq => hSub q (List.mem_cons_of_mem _ hq)) hDisj hConst hAgRest (st := st)
      refine ⟨fun hOpt => ?_, fun hOrig => ?_⟩
      · obtain ⟨envOrig', hOrig, hC', hA'⟩ := hIH.1 hOpt
        exact ⟨envOrig', by simp only [evalLetExprBindings, hEOrig, bind, Except.bind, hOrig], hC', hA'⟩
      · simp only [evalLetExprBindings, hEOrig, bind, Except.bind] at hOrig
        exact hIH.2 hOrig
    | false =>
      simp only [hIsC, Bool.false_eq_true, ↓reduceIte, List.map_cons] at hSub hDisj ⊢
      have hEvEq : evalExpr fnEnv td envOpt st e = evalExpr fnEnv td envOrig st e :=
        evalExpr_agreeOn_freeVars (envAgreeOn_append_left hAg)
      have hVNotAll : v ∉ allConsts.map Prod.fst := hDisj v List.mem_cons_self
      have hDisjRest : ∀ u ∈ (partitionConstLets rest).2.map Prod.fst, u ∉ allConsts.map Prod.fst :=
        fun u hu => hDisj u (List.mem_cons_of_mem _ hu)
      refine ⟨fun hOpt => ?_, fun hOrig => ?_⟩
      · simp only [evalLetExprBindings] at hOpt
        cases h1 : evalExpr fnEnv td envOpt st e with
        | error _ => simp [h1, bind, Except.bind] at hOpt
        | ok q =>
          simp only [h1, bind, Except.bind] at hOpt
          have h1' : evalExpr fnEnv td envOrig st e = .ok q := hEvEq ▸ h1
          have hIH := ih hNd.2 hSub hDisjRest (constEnvOk_set hVNotAll hConst)
            (envAgreeOn_set v q.1 (envAgreeOn_append_right hAg)) (st := q.2)
          obtain ⟨envOrig', hOrig, hC', hA'⟩ := hIH.1 hOpt
          exact ⟨envOrig', by simp only [evalLetExprBindings, h1', bind, Except.bind, hOrig], hC', hA'⟩
      · simp only [evalLetExprBindings] at hOrig
        cases h1 : evalExpr fnEnv td envOrig st e with
        | error _ => simp [h1, bind, Except.bind] at hOrig
        | ok q =>
          simp only [h1, bind, Except.bind] at hOrig
          have h1' : evalExpr fnEnv td envOpt st e = .ok q := hEvEq.symm ▸ h1
          have hIH := ih hNd.2 hSub hDisjRest (constEnvOk_set hVNotAll hConst)
            (envAgreeOn_set v q.1 (envAgreeOn_append_right hAg)) (st := q.2)
          obtain ⟨envOpt', hOpt, hC', hA'⟩ := hIH.2 hOrig
          exact ⟨envOpt', by simp only [evalLetExprBindings, h1', bind, Except.bind, hOpt], hC', hA'⟩

/-! ### Section 4: Bidirectional Sequential Evaluation Equivalence -/

section LiftEval

variable {rtEnv : RuntimeOpEnv} {allConsts : List (Var × Expr)}

/-- Helper for `EvalLoopIters` inside `stripConsts_eval_iff_all`. -/
private theorem lift_loopIters_iff {sym : Var} {body body' : Stmt}
    {envOpt envOrig : Env} {iters : List Int} {st : RuntimeState} {out : EvalOutcome}
    (hIter : ∀ (i : Int) (st0 : RuntimeState) (o : EvalOutcome),
      EvalStmt rtEnv (envOpt.set sym (.int i)) st0 body' o ↔
      EvalStmt rtEnv (envOrig.set sym (.int i)) st0 body o) :
    EvalLoopIters rtEnv envOpt st sym body' iters out ↔
    EvalLoopIters rtEnv envOrig st sym body iters out := by
  induction iters generalizing st out with
  | nil => exact ⟨fun h => by cases h; exact .nil .., fun h => by cases h; exact .nil ..⟩
  | cons i rest ih =>
    constructor
    · intro h; cases h with
      | cons_ok hB hR => exact .cons_ok ((hIter i _ _).mp hB) (ih.mp hR)
      | cons_fail hB => exact .cons_fail ((hIter i _ _).mp hB)
    · intro h; cases h with
      | cons_ok hB hR => exact .cons_ok ((hIter i _ _).mpr hB) (ih.mpr hR)
      | cons_fail hB => exact .cons_fail ((hIter i _ _).mpr hB)

/-- Helper for `letStmt` (non-closure) inside `stripConsts_eval_iff_all`. -/
private theorem lift_letStmt_iff {lets : List (Var × Expr)} {body : Stmt} {isCo : Bool}
    {maxS : Option Nat} {envOpt envOrig : Env} {st : RuntimeState} {out : EvalOutcome}
    (hNdL : (lets.map Prod.fst).Nodup)
    (hSubC : ∀ p ∈ (partitionConstLets lets).1, p ∈ allConsts)
    (hDisj : ∀ v ∈ stmtBinders (stripConsts (.letStmt lets body false isCo maxS)).1,
      v ∉ allConsts.map Prod.fst)
    (hConst : ConstEnvOk allConsts envOpt)
    (hAg : EnvAgreeOn (exprLetsFreeVars lets (stmtFreeVars body)) envOpt envOrig)
    (hIHB : ∀ {eOpt eOrig : Env} {st0 : RuntimeState},
      (∀ v ∈ stmtBinders (stripConsts body).1, v ∉ allConsts.map Prod.fst) →
      ConstEnvOk allConsts eOpt → EnvAgreeOn (stmtFreeVars body) eOpt eOrig →
      (EvalStmt rtEnv eOpt st0 (stripConsts body).1 out ↔ EvalStmt rtEnv eOrig st0 body out)) :
    EvalStmt rtEnv envOpt st (stripConsts (.letStmt lets body false isCo maxS)).1 out ↔
    EvalStmt rtEnv envOrig st (.letStmt lets body false isCo maxS) out := by
  simp only [stripConsts, Bool.false_eq_true, ↓reduceIte] at hDisj ⊢
  cases hEmp : (partitionConstLets lets).2.isEmpty with
  | true =>
    simp only [hEmp, ↓reduceIte] at hDisj ⊢
    have hRemNil : (partitionConstLets lets).2 = [] := List.isEmpty_iff.mp hEmp
    have hPart := partitionConstLets_eval (fnEnv := rtEnv.exprFns) (td := fun _ => true)
      (allConsts := allConsts) (bodyFVs := stmtFreeVars body) (st := st)
      hNdL hSubC (by simp [hRemNil]) hConst hAg
    rw [hRemNil] at hPart
    constructor
    · intro hOpt
      obtain ⟨envOrig', hEvOrig, _, hAgB⟩ := hPart.1 (envOpt' := envOpt) (st₁ := st) (by simp [evalLetExprBindings])
      exact .let_stmt hEvOrig ((hIHB hDisj hConst hAgB).mp hOpt)
    · intro hOrig; cases hOrig with
      | let_stmt hEvOrig hB =>
        obtain ⟨envOpt', hEvOpt, hCB, hAgB⟩ := hPart.2 hEvOrig
        simp only [evalLetExprBindings, Except.ok.injEq, Prod.mk.injEq] at hEvOpt
        rcases hEvOpt with ⟨rfl, rfl⟩
        exact (hIHB hDisj hCB hAgB).mpr hB
  | false =>
    simp only [hEmp, Bool.false_eq_true, ↓reduceIte, stmtBinders] at hDisj ⊢
    have hDisjR : ∀ v ∈ (partitionConstLets lets).2.map Prod.fst, v ∉ allConsts.map Prod.fst :=
      fun v hv => hDisj v (List.mem_append_left _ hv)
    have hDisjB : ∀ v ∈ stmtBinders (stripConsts body).1, v ∉ allConsts.map Prod.fst :=
      fun v hv => hDisj v (List.mem_append_right _ hv)
    have hPart := partitionConstLets_eval (fnEnv := rtEnv.exprFns) (td := fun _ => true)
      (allConsts := allConsts) (bodyFVs := stmtFreeVars body) (st := st)
      hNdL hSubC hDisjR hConst hAg
    constructor
    · intro hOpt; cases hOpt with
      | let_stmt hEvOpt hB =>
        obtain ⟨envOrig', hEvOrig, hCB, hAgB⟩ := hPart.1 hEvOpt
        exact .let_stmt hEvOrig ((hIHB hDisjB hCB hAgB).mp hB)
    · intro hOrig; cases hOrig with
      | let_stmt hEvOrig hB =>
        obtain ⟨envOpt', hEvOpt, hCB, hAgB⟩ := hPart.2 hEvOrig
        exact .let_stmt hEvOpt ((hIHB hDisjB hCB hAgB).mpr hB)

/-- Helper for `makeBuffer` inside `stripConsts_eval_iff_all`. -/
private theorem lift_makeBuffer_iff {sym : Var} {base? es? : Option Expr} {dims : List DimExpr}
    {body body' : Stmt} {envOpt envOrig : Env} {st : RuntimeState} {out : EvalOutcome}
    (hAg : EnvAgreeOn (optExprFreeVars base? ++ optExprFreeVars es? ++ dimExprListFreeVars dims) envOpt envOrig)
    (hBody : ∀ val st0, EvalStmt rtEnv (envOpt.set sym val) st0 body' out ↔
      EvalStmt rtEnv (envOrig.set sym val) st0 body out) :
    EvalStmt rtEnv envOpt st (.makeBuffer sym base? es? dims body') out ↔
    EvalStmt rtEnv envOrig st (.makeBuffer sym base? es? dims body) out := by
  have hEs : ∀ st0 d, evalOptIntExpr rtEnv.exprFns (fun _ => true) envOpt st0 es? d =
      evalOptIntExpr rtEnv.exprFns (fun _ => true) envOrig st0 es? d := fun _ _ =>
    evalOptIntExpr_agreeOn_freeVars (envAgreeOn_append_right (envAgreeOn_append_left hAg))
  have hDm : ∀ st0 ds df, evalDimExprs rtEnv.exprFns (fun _ => true) envOpt st0 dims ds df =
      evalDimExprs rtEnv.exprFns (fun _ => true) envOrig st0 dims ds df := fun _ _ _ =>
    evalDimExprs_agreeOn_freeVars (envAgreeOn_append_right hAg)
  cases base? with
  | none =>
    constructor
    · intro h; cases h with
      | makeBuffer_ok h1 h2 h3 h4 h5 h6 => exact .makeBuffer_ok (hEs _ _ ▸ h1) h2 (hDm _ _ _ ▸ h3) h4 h5 ((hBody _ _).mp h6)
      | makeBuffer_fail h1 h2 h3 h4 h5 => exact .makeBuffer_fail (hEs _ _ ▸ h1) h2 (hDm _ _ _ ▸ h3) h4 h5
    · intro h; cases h with
      | makeBuffer_ok h1 h2 h3 h4 h5 h6 => exact .makeBuffer_ok ((hEs _ _).symm ▸ h1) h2 ((hDm _ _ _).symm ▸ h3) h4 h5 ((hBody _ _).mpr h6)
      | makeBuffer_fail h1 h2 h3 h4 h5 => exact .makeBuffer_fail ((hEs _ _).symm ▸ h1) h2 ((hDm _ _ _).symm ▸ h3) h4 h5
  | some be =>
    have hBe : ∀ st0, evalExpr rtEnv.exprFns (fun _ => true) envOpt st0 be =
        evalExpr rtEnv.exprFns (fun _ => true) envOrig st0 be := fun _ =>
      evalExpr_agreeOn_freeVars (envAgreeOn_append_left (envAgreeOn_append_left hAg))
    constructor
    · intro h; cases h with
      | makeBuffer_ok h1 h2 h3 h4 h5 h6 =>
        rcases h2 with ⟨bv, hbv, rfl⟩
        exact .makeBuffer_ok (hEs _ _ ▸ h1) ⟨bv, hBe _ ▸ hbv, rfl⟩ (hDm _ _ _ ▸ h3) h4 h5 ((hBody _ _).mp h6)
      | makeBuffer_fail h1 h2 h3 h4 h5 =>
        rcases h2 with ⟨bv, hbv, rfl⟩
        exact .makeBuffer_fail (hEs _ _ ▸ h1) ⟨bv, hBe _ ▸ hbv, rfl⟩ (hDm _ _ _ ▸ h3) h4 h5
    · intro h; cases h with
      | makeBuffer_ok h1 h2 h3 h4 h5 h6 =>
        rcases h2 with ⟨bv, hbv, rfl⟩
        exact .makeBuffer_ok ((hEs _ _).symm ▸ h1) ⟨bv, (hBe _).symm ▸ hbv, rfl⟩ ((hDm _ _ _).symm ▸ h3) h4 h5 ((hBody _ _).mpr h6)
      | makeBuffer_fail h1 h2 h3 h4 h5 =>
        rcases h2 with ⟨bv, hbv, rfl⟩
        exact .makeBuffer_fail ((hEs _ _).symm ▸ h1) ⟨bv, (hBe _).symm ▸ hbv, rfl⟩ ((hDm _ _ _).symm ▸ h3) h4 h5

/-- Helper for `cropBuffer` / `cropDim` / `sliceBuffer` / `sliceDim` inside `stripConsts_eval_iff_all`. -/
private theorem lift_view_step {sym src : Var} {body : Stmt} {envOpt envOrig : Env}
    {extraFVs : List Var} {out : EvalOutcome}
    (hNd : (sym :: stmtBinders body).Nodup)
    (hDisj : ∀ v ∈ sym :: stmtBinders (stripConsts body).1, v ∉ allConsts.map Prod.fst)
    (hConst : ConstEnvOk allConsts envOpt)
    (hAg : EnvAgreeOn (src :: extraFVs ++ (stmtFreeVars body).filter (· != sym)) envOpt envOrig)
    (hIHB : ∀ val st0, (stmtBinders body).Nodup →
      (∀ v ∈ stmtBinders (stripConsts body).1, v ∉ allConsts.map Prod.fst) →
      ConstEnvOk allConsts (envOpt.set sym val) →
      EnvAgreeOn (stmtFreeVars body) (envOpt.set sym val) (envOrig.set sym val) →
      (EvalStmt rtEnv (envOpt.set sym val) st0 (stripConsts body).1 out ↔
       EvalStmt rtEnv (envOrig.set sym val) st0 body out)) :
    envOpt.lookupBuf src = envOrig.lookupBuf src ∧
    EnvAgreeOn extraFVs envOpt envOrig ∧
    (∀ val st0, EvalStmt rtEnv (envOpt.set sym val) st0 (stripConsts body).1 out ↔
      EvalStmt rtEnv (envOrig.set sym val) st0 body out) := by
  have hNd' := List.nodup_cons.mp hNd
  have hAgTail : EnvAgreeOn (extraFVs ++ (stmtFreeVars body).filter (· != sym)) envOpt envOrig :=
    fun x hx => hAg x (List.mem_cons_of_mem _ hx)
  refine ⟨by simp only [Env.lookupBuf, hAg src List.mem_cons_self], envAgreeOn_append_left hAgTail, fun val st0 =>
    hIHB val st0 hNd'.2 (fun v hv => hDisj v (List.mem_cons_of_mem _ hv))
      (constEnvOk_set (hDisj sym List.mem_cons_self) hConst)
      (envAgreeOn_set sym val (envAgreeOn_append_right hAgTail))⟩

/-- Core inductive bidirectional `EvalStmt` equivalence for `stripConsts` / `stripConstsList`. -/
theorem stripConsts_eval_iff_all :
    (∀ (s : Stmt) {envOpt envOrig : Env} {st : RuntimeState} {out : EvalOutcome},
      stmtHasNoClosures s = true →
      (stmtBinders s).Nodup →
      (∀ p ∈ (stripConsts s).2, p ∈ allConsts) →
      (∀ v ∈ stmtBinders (stripConsts s).1, v ∉ allConsts.map Prod.fst) →
      ConstEnvOk allConsts envOpt →
      EnvAgreeOn (stmtFreeVars s) envOpt envOrig →
      (EvalStmt rtEnv envOpt st (stripConsts s).1 out ↔ EvalStmt rtEnv envOrig st s out)) ∧
    (∀ (ss : List Stmt) {envOpt envOrig : Env} {st : RuntimeState} {out : EvalOutcome},
      stmtListHasNoClosures ss = true →
      (stmtListBinders ss).Nodup →
      (∀ p ∈ (stripConstsList ss).2, p ∈ allConsts) →
      (∀ v ∈ stmtListBinders (stripConstsList ss).1, v ∉ allConsts.map Prod.fst) →
      ConstEnvOk allConsts envOpt →
      EnvAgreeOn (stmtListFreeVars ss) envOpt envOrig →
      (EvalStmts rtEnv envOpt st (stripConstsList ss).1 out ↔ EvalStmts rtEnv envOrig st ss out)) := by
  suffices h : ∀ (n : Nat),
      (∀ (s : Stmt), sizeOf s ≤ n →
        ∀ {envOpt envOrig : Env} {st : RuntimeState} {out : EvalOutcome},
          stmtHasNoClosures s = true → (stmtBinders s).Nodup →
          (∀ p ∈ (stripConsts s).2, p ∈ allConsts) →
          (∀ v ∈ stmtBinders (stripConsts s).1, v ∉ allConsts.map Prod.fst) →
          ConstEnvOk allConsts envOpt → EnvAgreeOn (stmtFreeVars s) envOpt envOrig →
          (EvalStmt rtEnv envOpt st (stripConsts s).1 out ↔ EvalStmt rtEnv envOrig st s out)) ∧
      (∀ (ss : List Stmt), sizeOf ss ≤ n →
        ∀ {envOpt envOrig : Env} {st : RuntimeState} {out : EvalOutcome},
          stmtListHasNoClosures ss = true → (stmtListBinders ss).Nodup →
          (∀ p ∈ (stripConstsList ss).2, p ∈ allConsts) →
          (∀ v ∈ stmtListBinders (stripConstsList ss).1, v ∉ allConsts.map Prod.fst) →
          ConstEnvOk allConsts envOpt → EnvAgreeOn (stmtListFreeVars ss) envOpt envOrig →
          (EvalStmts rtEnv envOpt st (stripConstsList ss).1 out ↔ EvalStmts rtEnv envOrig st ss out)) by
    exact ⟨fun s => (h (sizeOf s)).1 s le_rfl, fun ss => (h (sizeOf ss)).2 ss le_rfl⟩
  intro n; induction n using Nat.strong_induction_on with
  | ind n ih =>
    constructor
    · intro s hle envOpt envOrig st out hNC hNd hSub hDisj hConst hAg
      cases s with
      | nop => exact ⟨fun h => by cases h; exact .nop .., fun h => by cases h; exact .nop ..⟩
      | callStmt opId ins outs scalars attrs =>
        simp only [stmtFreeVars] at hAg
        have hIn := lookupBuffers_agreeOn (envAgreeOn_append_left (envAgreeOn_append_left hAg))
        have hOut := lookupBuffers_agreeOn (envAgreeOn_append_right (envAgreeOn_append_left hAg))
        have hSc := evalIntExprList_agreeOn_freeVars (fnEnv := rtEnv.exprFns) (td := fun _ => true) (st := st) (envAgreeOn_append_right hAg)
        exact ⟨fun h => by cases h with
          | call_ok hi ho hs hcb hr => exact .call_ok (hIn ▸ hi) (hOut ▸ ho) (hSc ▸ hs) hcb hr
          | call_fail hi ho hs hcb hr hne => exact .call_fail (hIn ▸ hi) (hOut ▸ ho) (hSc ▸ hs) hcb hr hne,
          fun h => by cases h with
          | call_ok hi ho hs hcb hr => exact .call_ok (hIn.symm ▸ hi) (hOut.symm ▸ ho) (hSc.symm ▸ hs) hcb hr
          | call_fail hi ho hs hcb hr hne => exact .call_fail (hIn.symm ▸ hi) (hOut.symm ▸ ho) (hSc.symm ▸ hs) hcb hr hne⟩
      | copyStmt copyOp src srcX dst dstX pad? =>
        simp only [stmtFreeVars] at hAg
        have hSrc : envOpt.lookupBuf src = envOrig.lookupBuf src := by simp only [Env.lookupBuf, hAg src (by simp)]
        have hDst : envOpt.lookupBuf dst = envOrig.lookupBuf dst := by simp only [Env.lookupBuf, hAg dst (by simp)]
        have hPad : ∀ pv, pad? = some pv → envOpt.lookupBuf pv = envOrig.lookupBuf pv := fun pv hp => by simp only [Env.lookupBuf, hAg pv (by simp [hp])]
        have hCopy : ∀ sb db pb?, execCopyStmt rtEnv.exprFns (fun _ => true) envOpt st sb srcX db dstX pb? =
            execCopyStmt rtEnv.exprFns (fun _ => true) envOrig st sb srcX db dstX pb? := fun _ _ _ => execCopyStmt_agreeOn_freeVars (envAgreeOn_append_right hAg)
        constructor
        · intro h; cases h with | copy_ok hs hd hp he =>
          refine .copy_ok (hSrc ▸ hs) (hDst ▸ hd) ?_ (hCopy _ _ _ ▸ he)
          cases pad? with | none => exact hp | some pv => rcases hp with ⟨pb, hpb, rfl⟩; exact ⟨pb, hPad pv rfl ▸ hpb, rfl⟩
        · intro h; cases h with | copy_ok hs hd hp he =>
          refine .copy_ok (hSrc.symm ▸ hs) (hDst.symm ▸ hd) ?_ ((hCopy _ _ _).symm ▸ he)
          cases pad? with | none => exact hp | some pv => rcases hp with ⟨pb, hpb, rfl⟩; exact ⟨pb, (hPad pv rfl).symm ▸ hpb, rfl⟩
      | letStmt lets body isCl isCo maxS =>
        cases isCl with
        | true => simp [stmtHasNoClosures] at hNC
        | false =>
          simp only [stmtHasNoClosures, Bool.not_false, Bool.true_and] at hNC
          simp only [stmtBinders] at hNd; obtain ⟨hNdL, hNdB, _⟩ := nodup_append_disj hNd
          simp only [stmtFreeVars, Bool.false_eq_true, ↓reduceIte] at hAg; simp only [stripConsts, Bool.false_eq_true, ↓reduceIte] at hSub
          exact lift_letStmt_iff hNdL (fun p hp => hSub p (List.mem_append_left _ hp)) hDisj hConst hAg
            fun hDB hCB hAgB => (ih _ (by simp at hle; omega)).1 body le_rfl hNC hNdB
              (fun p hp => hSub p (List.mem_append_right _ hp)) hDB hCB hAgB
      | block ss =>
        have hSS := (ih _ (by simp at hle; omega)).2 ss le_rfl (st := st) (out := out) hNC hNd hSub hDisj hConst hAg
        exact ⟨fun h => by cases h with | block hS => exact .block (hSS.mp hS), fun h => by cases h with | block hS => exact .block (hSS.mpr hS)⟩
      | loop sym mw bounds step? body =>
        simp only [stmtBinders, List.nodup_cons] at hNd; simp only [stripConsts, stmtBinders] at hSub hDisj ⊢; simp only [stmtFreeVars] at hAg
        have hMw := evalIntExpr_agreeOn_freeVars (fnEnv := rtEnv.exprFns) (td := fun _ => true) (st := st) (envAgreeOn_append_left (envAgreeOn_append_left (envAgreeOn_append_left hAg)))
        have hBd : ∀ st0, evalIntervalExpr rtEnv.exprFns (fun _ => true) envOpt st0 bounds = evalIntervalExpr rtEnv.exprFns (fun _ => true) envOrig st0 bounds := fun _ => evalIntervalExpr_agreeOn_freeVars (envAgreeOn_append_right (envAgreeOn_append_left (envAgreeOn_append_left hAg)))
        have hSt : ∀ st0 d, evalOptIntExpr rtEnv.exprFns (fun _ => true) envOpt st0 step? d = evalOptIntExpr rtEnv.exprFns (fun _ => true) envOrig st0 step? d := fun _ _ => evalOptIntExpr_agreeOn_freeVars (envAgreeOn_append_right (envAgreeOn_append_left hAg))
        have hIter : ∀ i st0 o, EvalStmt rtEnv (envOpt.set sym (.int i)) st0 (stripConsts body).1 o ↔ EvalStmt rtEnv (envOrig.set sym (.int i)) st0 body o := fun i st0 o =>
          (ih _ (by simp at hle; omega)).1 body le_rfl hNC hNd.2 hSub (fun v hv => hDisj v (List.mem_cons_of_mem _ hv)) (constEnvOk_set (hDisj sym List.mem_cons_self) hConst) (envAgreeOn_set sym (.int i) (envAgreeOn_append_right hAg))
        exact ⟨fun h => by cases h with | loop h1 h2 h3 h4 h5 => exact .loop (hMw ▸ h1) (hBd _ ▸ h2) (hSt _ _ ▸ h3) h4 (lift_loopIters_iff hIter |>.mp h5),
               fun h => by cases h with | loop h1 h2 h3 h4 h5 => exact .loop (hMw.symm ▸ h1) ((hBd _).symm ▸ h2) ((hSt _ _).symm ▸ h3) h4 (lift_loopIters_iff hIter |>.mpr h5)⟩
      | allocate sym storage es dims body =>
        simp only [stmtBinders, List.nodup_cons] at hNd; simp only [stripConsts, stmtBinders] at hSub hDisj ⊢; simp only [stmtFreeVars] at hAg
        have hEs := evalIntExpr_agreeOn_freeVars (fnEnv := rtEnv.exprFns) (td := fun _ => true) (st := st) (envAgreeOn_append_left (envAgreeOn_append_left hAg))
        have hDm : ∀ st0 ds df, evalDimExprs rtEnv.exprFns (fun _ => true) envOpt st0 dims ds df = evalDimExprs rtEnv.exprFns (fun _ => true) envOrig st0 dims ds df := fun _ _ _ => evalDimExprs_agreeOn_freeVars (envAgreeOn_append_right (envAgreeOn_append_left hAg))
        have hBody : ∀ val st0 o, EvalStmt rtEnv (envOpt.set sym val) st0 (stripConsts body).1 o ↔ EvalStmt rtEnv (envOrig.set sym val) st0 body o := fun val st0 o =>
          (ih _ (by simp at hle; omega)).1 body le_rfl hNC hNd.2 hSub (fun v hv => hDisj v (List.mem_cons_of_mem _ hv)) (constEnvOk_set (hDisj sym List.mem_cons_self) hConst) (envAgreeOn_set sym val (envAgreeOn_append_right hAg))
        exact ⟨fun h => by cases h with | allocate_ok h1 h2 h3 h4 h5 h6 => exact .allocate_ok (hEs ▸ h1) (hDm _ _ _ ▸ h2) h3 h4 h5 ((hBody _ _ _).mp h6) | allocate_fail h1 h2 h3 => exact .allocate_fail (hEs ▸ h1) (hDm _ _ _ ▸ h2) h3,
               fun h => by cases h with | allocate_ok h1 h2 h3 h4 h5 h6 => exact .allocate_ok (hEs.symm ▸ h1) ((hDm _ _ _).symm ▸ h2) h3 h4 h5 ((hBody _ _ _).mpr h6) | allocate_fail h1 h2 h3 => exact .allocate_fail (hEs.symm ▸ h1) ((hDm _ _ _).symm ▸ h2) h3⟩
      | makeBuffer sym base? es? dims body =>
        simp only [stmtBinders, List.nodup_cons] at hNd; simp only [stripConsts, stmtBinders] at hSub hDisj ⊢; simp only [stmtFreeVars] at hAg
        exact lift_makeBuffer_iff (envAgreeOn_append_left hAg) fun val st0 =>
          (ih _ (by simp at hle; omega)).1 body le_rfl hNC hNd.2 hSub (fun v hv => hDisj v (List.mem_cons_of_mem _ hv)) (constEnvOk_set (hDisj sym List.mem_cons_self) hConst) (envAgreeOn_set sym val (envAgreeOn_append_right hAg))
      | cloneBuffer sym src body =>
        obtain ⟨hSrc, _, hBody⟩ := lift_view_step (extraFVs := []) (out := out) hNd hDisj hConst hAg fun _ _ h1 h2 h3 h4 => (ih _ (by simp at hle; omega)).1 body le_rfl hNC h1 hSub h2 h3 h4
        exact ⟨fun h => by cases h with | cloneBuffer hs hB => exact .cloneBuffer (hSrc ▸ hs) ((hBody _ _).mp hB),
               fun h => by cases h with | cloneBuffer hs hB => exact .cloneBuffer (hSrc.symm ▸ hs) ((hBody _ _).mpr hB)⟩
      | cropBuffer sym src bounds body =>
        obtain ⟨hSrc, hAgE, hBody⟩ := lift_view_step (out := out) hNd hDisj hConst hAg fun _ _ h1 h2 h3 h4 => (ih _ (by simp at hle; omega)).1 body le_rfl hNC h1 hSub h2 h3 h4
        have hBd := evalOptIntervalList_agreeOn_freeVars (fnEnv := rtEnv.exprFns) (td := fun _ => true) (st := st) hAgE
        exact ⟨fun h => by cases h with | cropBuffer hs hb hB => exact .cropBuffer (hSrc ▸ hs) (hBd ▸ hb) ((hBody _ _).mp hB),
               fun h => by cases h with | cropBuffer hs hb hB => exact .cropBuffer (hSrc.symm ▸ hs) (hBd.symm ▸ hb) ((hBody _ _).mpr hB)⟩
      | cropDim sym src dim bounds body =>
        obtain ⟨hSrc, hAgE, hBody⟩ := lift_view_step (out := out) hNd hDisj hConst hAg fun _ _ h1 h2 h3 h4 => (ih _ (by simp at hle; omega)).1 body le_rfl hNC h1 hSub h2 h3 h4
        have hBd : ∀ defIv, evalIntervalExprWithDefault rtEnv.exprFns (fun _ => true) envOpt st bounds defIv = evalIntervalExprWithDefault rtEnv.exprFns (fun _ => true) envOrig st bounds defIv := fun _ => evalIntervalExprWithDefault_agreeOn_freeVars hAgE
        exact ⟨fun h => by cases h with | cropDim hs hb hB => exact .cropDim (hSrc ▸ hs) (hBd _ ▸ hb) ((hBody _ _).mp hB),
               fun h => by cases h with | cropDim hs hb hB => exact .cropDim (hSrc.symm ▸ hs) ((hBd _).symm ▸ hb) ((hBody _ _).mpr hB)⟩
      | sliceBuffer sym src atCoords body =>
        obtain ⟨hSrc, hAgE, hBody⟩ := lift_view_step (out := out) hNd hDisj hConst hAg fun _ _ h1 h2 h3 h4 => (ih _ (by simp at hle; omega)).1 body le_rfl hNC h1 hSub h2 h3 h4
        have hAt := evalOptIntExprList_agreeOn_freeVars (fnEnv := rtEnv.exprFns) (td := fun _ => true) (st := st) hAgE
        exact ⟨fun h => by cases h with | sliceBuffer hs ha hB => exact .sliceBuffer (hSrc ▸ hs) (hAt ▸ ha) ((hBody _ _).mp hB),
               fun h => by cases h with | sliceBuffer hs ha hB => exact .sliceBuffer (hSrc.symm ▸ hs) (hAt.symm ▸ ha) ((hBody _ _).mpr hB)⟩
      | sliceDim sym src dim atCoord body =>
        obtain ⟨hSrc, hAgE, hBody⟩ := lift_view_step (out := out) hNd hDisj hConst hAg fun _ _ h1 h2 h3 h4 => (ih _ (by simp at hle; omega)).1 body le_rfl hNC h1 hSub h2 h3 h4
        have hAt := evalIntExpr_agreeOn_freeVars (fnEnv := rtEnv.exprFns) (td := fun _ => true) (st := st) hAgE
        exact ⟨fun h => by cases h with | sliceDim hs ha hB => exact .sliceDim (hSrc ▸ hs) (hAt ▸ ha) ((hBody _ _).mp hB),
               fun h => by cases h with | sliceDim hs ha hB => exact .sliceDim (hSrc.symm ▸ hs) (hAt.symm ▸ ha) ((hBody _ _).mpr hB)⟩
      | transpose sym src dims body =>
        obtain ⟨hSrc, _, hBody⟩ := lift_view_step (extraFVs := []) (out := out) hNd hDisj hConst hAg fun _ _ h1 h2 h3 h4 => (ih _ (by simp at hle; omega)).1 body le_rfl hNC h1 hSub h2 h3 h4
        exact ⟨fun h => by cases h with | transpose hs hB => exact .transpose (hSrc ▸ hs) ((hBody _ _).mp hB),
               fun h => by cases h with | transpose hs hB => exact .transpose (hSrc.symm ▸ hs) ((hBody _ _).mpr hB)⟩
      | async sym? task body =>
        simp only [stmtHasNoClosures, Bool.and_eq_true] at hNC
        simp only [stmtBinders] at hNd; simp only [stripConsts, stmtBinders] at hSub hDisj ⊢; simp only [stmtFreeVars] at hAg
        obtain ⟨hNdT, hNdRest, _⟩ := nodup_append_disj (by simpa [List.append_assoc] using hNd)
        have hTk : ∀ o, EvalStmt rtEnv envOpt st (stripConsts task).1 o ↔ EvalStmt rtEnv envOrig st task o := fun o =>
          (ih _ (by simp at hle; omega)).1 task le_rfl hNC.1 hNdT (fun p hp => hSub p (List.mem_append_left _ hp))
            (fun v hv => hDisj v (List.mem_append_left _ (List.mem_append_left _ hv))) hConst (envAgreeOn_append_left hAg)
        cases sym? with
        | none =>
          simp only [Option.toList_none, List.nil_append] at hNdRest
          have hBd : ∀ st0 o, EvalStmt rtEnv envOpt st0 (stripConsts body).1 o ↔ EvalStmt rtEnv envOrig st0 body o := fun st0 o =>
            (ih _ (by simp at hle; omega)).1 body le_rfl hNC.2 hNdRest (fun p hp => hSub p (List.mem_append_right _ hp))
              (fun v hv => hDisj v (List.mem_append_right _ hv)) hConst (envAgreeOn_append_right hAg)
          exact ⟨fun h => by cases h with | async_seq h1 h2 => exact .async_seq ((hTk _).mp h1) ((hBd _ _).mp h2),
                 fun h => by cases h with | async_seq h1 h2 => exact .async_seq ((hTk _).mpr h1) ((hBd _ _).mpr h2)⟩
        | some v =>
          simp only [Option.toList_some, List.cons_append, List.nil_append, List.nodup_cons] at hNdRest
          have hBd : ∀ val st0 o, EvalStmt rtEnv (envOpt.set v val) st0 (stripConsts body).1 o ↔ EvalStmt rtEnv (envOrig.set v val) st0 body o := fun val st0 o =>
            (ih _ (by simp at hle; omega)).1 body le_rfl hNC.2 hNdRest.2 (fun p hp => hSub p (List.mem_append_right _ hp))
              (fun u hu => hDisj u (List.mem_append_right _ hu)) (constEnvOk_set (hDisj v (List.mem_append_left _ (List.mem_append_right _ List.mem_cons_self))) hConst)
              (envAgreeOn_set v val (envAgreeOn_append_right hAg))
          exact ⟨fun h => by cases h with | async_seq h1 h2 => exact .async_seq ((hTk _).mp h1) ((hBd _ _ _).mp h2),
                 fun h => by cases h with | async_seq h1 h2 => exact .async_seq ((hTk _).mpr h1) ((hBd _ _ _).mpr h2)⟩
      | check cond =>
        have hEv := evalExpr_agreeOn_freeVars (fnEnv := rtEnv.exprFns) (td := fun _ => true) (st := st) hAg
        exact ⟨fun h => by cases h with | check_pass he ht => exact .check_pass (hEv ▸ he) ht | check_fail he hf => exact .check_fail (hEv ▸ he) hf,
               fun h => by cases h with | check_pass he ht => exact .check_pass (hEv.symm ▸ he) ht | check_fail he hf => exact .check_fail (hEv.symm ▸ he) hf⟩
    · intro ss hle envOpt envOrig st out hNC hNd hSub hDisj hConst hAg
      cases ss with
      | nil => exact ⟨fun h => by cases h; exact .nil .., fun h => by cases h; exact .nil ..⟩
      | cons s rest =>
        simp only [stmtListHasNoClosures, Bool.and_eq_true] at hNC
        simp only [stmtListBinders] at hNd; obtain ⟨hNdS, hNdR, _⟩ := nodup_append_disj hNd
        simp only [stripConstsList, stmtListBinders] at hSub hDisj ⊢; simp only [stmtListFreeVars] at hAg
        have hS : ∀ o, EvalStmt rtEnv envOpt st (stripConsts s).1 o ↔ EvalStmt rtEnv envOrig st s o := fun o =>
          (ih _ (by simp at hle; omega)).1 s le_rfl hNC.1 hNdS (fun p hp => hSub p (List.mem_append_left _ hp)) (fun v hv => hDisj v (List.mem_append_left _ hv)) hConst (envAgreeOn_append_left hAg)
        have hR : ∀ st0 o, EvalStmts rtEnv envOpt st0 (stripConstsList rest).1 o ↔ EvalStmts rtEnv envOrig st0 rest o := fun st0 o =>
          (ih _ (by simp at hle; omega)).2 rest le_rfl hNC.2 hNdR (fun p hp => hSub p (List.mem_append_right _ hp)) (fun v hv => hDisj v (List.mem_append_right _ hv)) hConst (envAgreeOn_append_right hAg)
        exact ⟨fun h => by cases h with | cons_ok h1 h2 => exact .cons_ok ((hS _).mp h1) ((hR _ _).mp h2) | cons_fail h1 => exact .cons_fail ((hS _).mp h1),
               fun h => by cases h with | cons_ok h1 h2 => exact .cons_ok ((hS _).mpr h1) ((hR _ _).mpr h2) | cons_fail h1 => exact .cons_fail ((hS _).mpr h1)⟩

end LiftEval

/-- Bidirectional sequential evaluation equivalence for `liftConstants`. -/
theorem liftConstants_evalStmt_iff {rtEnv : RuntimeOpEnv} {env : Env} {st : RuntimeState}
    {s : Stmt} {extSyms : List Var} {out : EvalOutcome}
    (hNC : stmtHasNoClosures s = true)
    (hUniq : StmtBindersUnique extSyms s) :
    EvalStmt rtEnv env st (liftConstants s) out ↔ EvalStmt rtEnv env st s out := by
  unfold liftConstants; dsimp only
  cases hEmp : (stripConsts s).2.isEmpty with
  | true => simp
  | false =>
    simp only [Bool.false_eq_true, ↓reduceIte]
    have hProps := ((stripConsts_props_all { inputs := [], outputs := [], buffers := [], funcs := [] }).1 s).1
    obtain ⟨envOpt, hEvLifted, hConst, hPres⟩ :=
      evalLetExprBindings_consts (fnEnv := rtEnv.exprFns) (td := fun _ => true)
        (env := env) (st := st) hProps.lifted_const (hProps.lifted_nodup hUniq.nodup)
    have hAg : EnvAgreeOn (stmtFreeVars s) envOpt env := fun x hx =>
      hPres x fun hm => hUniq.disj_fvs x (hProps.lifted_sub x hm) hx
    have hMain := stripConsts_eval_iff_all (rtEnv := rtEnv) (allConsts := (stripConsts s).2) |>.1 s
      (envOpt := envOpt) (envOrig := env) (st := st) (out := out)
      hNC hUniq.nodup (fun _ hp => hp) (hProps.out_disj_lifted hUniq.nodup) hConst hAg
    constructor
    · intro h; cases h with
      | let_stmt hEv hB =>
        rw [hEvLifted] at hEv; cases hEv
        exact hMain.mp hB
    · intro h
      exact .let_stmt hEvLifted (hMain.mpr h)

end Slinky.Builder
