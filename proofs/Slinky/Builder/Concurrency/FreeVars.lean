/-
Free-variable analysis, parallel-loop closure wrapping (`wrapParallelClosures`),
environment agreement (`EnvAgreeOn`), and expression evaluation agreement lemmas.
-/

module

public import Slinky.Output.Concurrent
public import Slinky.Builder.SlideFold.Defs
public import Slinky.Builder.InPlace.Defs

@[expose] public section

namespace Slinky.Builder

/-! ### Section 1: Exact Free-Variable Computation & Parallel-Loop Closure Wrapping -/

mutual

def exprFreeVars : Expr → List Var
  | .var sym | .bufField sym _ => [sym]
  | .const _ | .constBuf _ => []
  | .letE lets body => exprLetsFreeVars lets (exprFreeVars body)
  | .binOp _ a b => exprFreeVars a ++ exprFreeVars b
  | .not a => exprFreeVars a
  | .select c t f => exprFreeVars c ++ exprFreeVars t ++ exprFreeVars f
  | .intrinsic _ args => exprOptListFreeVars args
  | .call _ args => exprListFreeVars args

def exprListFreeVars : List Expr → List Var
  | [] => []
  | e :: rest => exprFreeVars e ++ exprListFreeVars rest

def exprOptListFreeVars : List (Option Expr) → List Var
  | [] => []
  | none :: rest => exprOptListFreeVars rest
  | some e :: rest => exprFreeVars e ++ exprOptListFreeVars rest

def exprLetsFreeVars : List (Var × Expr) → List Var → List Var
  | [], bodyFVs => bodyFVs
  | (v, e) :: rest, bodyFVs => exprFreeVars e ++ (exprLetsFreeVars rest bodyFVs).filter (· != v)

end

def optExprFreeVars : Option Expr → List Var
  | none => []
  | some e => exprFreeVars e

def intervalFreeVars (iv : IntervalExpr) : List Var :=
  optExprFreeVars iv.min ++ optExprFreeVars iv.max

def dimExprFreeVars (de : DimExpr) : List Var :=
  intervalFreeVars de.bounds ++ optExprFreeVars de.stride ++ optExprFreeVars de.foldFactor

def dimExprListFreeVars (ds : List DimExpr) : List Var :=
  ds.flatMap dimExprFreeVars

def intervalListFreeVars (bs : List IntervalExpr) : List Var :=
  bs.flatMap intervalFreeVars

mutual

def stmtFreeVars : Stmt → List Var
  | .nop => []
  | .callStmt _ ins outs scalars _ => ins ++ outs ++ exprListFreeVars scalars
  | .copyStmt _ src srcX dst dstX pad? =>
    [src, dst] ++ pad?.toList ++ (exprListFreeVars srcX).filter (fun v => !(v ∈ dstX))
  | .letStmt lets body isCl _ _ =>
    if isCl then exprLetsFreeVars lets [] ++ lets.map Prod.fst
    else exprLetsFreeVars lets (stmtFreeVars body)
  | .block stmts => stmtListFreeVars stmts
  | .loop sym mw bounds step? body =>
    exprFreeVars mw ++ intervalFreeVars bounds ++ optExprFreeVars step? ++
      (stmtFreeVars body).filter (· != sym)
  | .allocate sym _ es dims body =>
    exprFreeVars es ++ dimExprListFreeVars dims ++ (stmtFreeVars body).filter (· != sym)
  | .makeBuffer sym base? es? dims body =>
    optExprFreeVars base? ++ optExprFreeVars es? ++ dimExprListFreeVars dims ++
      (stmtFreeVars body).filter (· != sym)
  | .cloneBuffer sym src body => src :: (stmtFreeVars body).filter (· != sym)
  | .cropBuffer sym src bounds body =>
    src :: intervalListFreeVars bounds ++ (stmtFreeVars body).filter (· != sym)
  | .cropDim sym src _ bounds body =>
    src :: intervalFreeVars bounds ++ (stmtFreeVars body).filter (· != sym)
  | .sliceBuffer sym src atCoords body =>
    src :: exprOptListFreeVars atCoords ++ (stmtFreeVars body).filter (· != sym)
  | .sliceDim sym src _ atCoord body =>
    src :: exprFreeVars atCoord ++ (stmtFreeVars body).filter (· != sym)
  | .transpose sym src _ body => src :: (stmtFreeVars body).filter (· != sym)
  | .async sym? task body =>
    stmtFreeVars task ++
      match sym? with
      | some v => (stmtFreeVars body).filter (· != v)
      | none => stmtFreeVars body
  | .check cond => exprFreeVars cond

def stmtListFreeVars : List Stmt → List Var
  | [] => []
  | s :: rest => stmtFreeVars s ++ stmtListFreeVars rest

end

/-- Whether `s` is already a closure `let_stmt`. -/
def isClosureStmt : Stmt → Bool
  | .letStmt _ _ true _ _ => true
  | _ => false

/- Whether a `Stmt` contains no pre-existing closure `letStmt` (`isClosure = true`). -/
mutual

def stmtHasNoClosures : Stmt → Bool
  | .nop | .callStmt _ _ _ _ _ | .copyStmt _ _ _ _ _ _ | .check _ => true
  | .letStmt _ body isCl _ _ => !isCl && stmtHasNoClosures body
  | .block stmts => stmtListHasNoClosures stmts
  | .loop _ _ _ _ body | .allocate _ _ _ _ body | .makeBuffer _ _ _ _ body
  | .cloneBuffer _ _ body | .cropBuffer _ _ _ body | .cropDim _ _ _ _ body
  | .sliceBuffer _ _ _ body | .sliceDim _ _ _ _ body | .transpose _ _ _ body =>
    stmtHasNoClosures body
  | .async _ task body => stmtHasNoClosures task && stmtHasNoClosures body

def stmtListHasNoClosures : List Stmt → Bool
  | [] => true
  | s :: rest => stmtHasNoClosures s && stmtListHasNoClosures rest

end

/- Wrap the body of every non-static-serial `.loop` in a closure `letStmt` capturing all
   free variables of the body that are in `sym :: inScope`. -/
mutual

def wrapParallelClosures (inScope : List Var) : Stmt → Stmt
  | .nop => .nop
  | .callStmt opId ins outs scalars attrs => .callStmt opId ins outs scalars attrs
  | .copyStmt copyOp src srcX dst dstX pad? => .copyStmt copyOp src srcX dst dstX pad?
  | .letStmt lets body isCl isCo maxS =>
    let nextScope := if isCl then lets.map Prod.fst else lets.map Prod.fst ++ inScope
    .letStmt lets (wrapParallelClosures nextScope body) isCl isCo maxS
  | .block stmts => .block (wrapParallelClosuresList inScope stmts)
  | .loop sym mw bounds step? body =>
    let body' := wrapParallelClosures (sym :: inScope) body
    if isStaticSerial mw || isClosureStmt body then
      .loop sym mw bounds step? body'
    else
      let fvs := (stmtFreeVars body).eraseDups.filter (fun v => v ∈ sym :: inScope)
      let closure := Stmt.letStmt (fvs.map fun v => (v, .var v)) body' true false (some (stmtMaxVarId body'))
      .loop sym mw bounds step? closure
  | .allocate sym storage es dims body =>
    .allocate sym storage es dims (wrapParallelClosures (sym :: inScope) body)
  | .makeBuffer sym base? es? dims body =>
    .makeBuffer sym base? es? dims (wrapParallelClosures (sym :: inScope) body)
  | .cloneBuffer sym src body =>
    .cloneBuffer sym src (wrapParallelClosures (sym :: inScope) body)
  | .cropBuffer sym src bounds body =>
    .cropBuffer sym src bounds (wrapParallelClosures (sym :: inScope) body)
  | .cropDim sym src dim bounds body =>
    .cropDim sym src dim bounds (wrapParallelClosures (sym :: inScope) body)
  | .sliceBuffer sym src atCoords body =>
    .sliceBuffer sym src atCoords (wrapParallelClosures (sym :: inScope) body)
  | .sliceDim sym src dim atCoord body =>
    .sliceDim sym src dim atCoord (wrapParallelClosures (sym :: inScope) body)
  | .transpose sym src dims body =>
    .transpose sym src dims (wrapParallelClosures (sym :: inScope) body)
  | .async sym? task body =>
    .async sym? (wrapParallelClosures inScope task) (wrapParallelClosures (sym?.toList ++ inScope) body)
  | .check cond => .check cond

def wrapParallelClosuresList (inScope : List Var) : List Stmt → List Stmt
  | [] => []
  | s :: rest => wrapParallelClosures inScope s :: wrapParallelClosuresList inScope rest

end

/-- Wrap all parallel loops in a compiled `Pipeline` with closure `letStmt`s. -/
def wrapPipelineClosures (pipe : Pipeline) : Pipeline :=
  { pipe with body := wrapParallelClosures (pipe.args ++ pipe.inputs ++ pipe.outputs) pipe.body }

/-! ### Section 2: Environment Agreement & Domain Tracking -/

/-- Two environments agree on every variable in `vs`. -/
def EnvAgreeOn (vs : List Var) (e₁ e₂ : Env) : Prop :=
  ∀ v ∈ vs, e₁ v = e₂ v

/-- Exact domain invariant: `env` binds precisely the variables in `scope`. -/
def EnvDom (env : Env) (scope : List Var) : Prop :=
  ∀ v, (env v).isSome = true ↔ v ∈ scope

theorem envAgreeOn_mono {vs₁ vs₂ : List Var} {e₁ e₂ : Env}
    (hSub : ∀ v ∈ vs₁, v ∈ vs₂) (h : EnvAgreeOn vs₂ e₁ e₂) : EnvAgreeOn vs₁ e₁ e₂ :=
  fun v hv => h v (hSub v hv)

theorem envAgreeOn_symm {vs : List Var} {e₁ e₂ : Env} (h : EnvAgreeOn vs e₁ e₂) :
    EnvAgreeOn vs e₂ e₁ := fun v hv => (h v hv).symm

theorem envAgreeOn_append_left {vs₁ vs₂ : List Var} {e₁ e₂ : Env}
    (h : EnvAgreeOn (vs₁ ++ vs₂) e₁ e₂) : EnvAgreeOn vs₁ e₁ e₂ :=
  envAgreeOn_mono (fun _ hv => List.mem_append_left _ hv) h

theorem envAgreeOn_append_right {vs₁ vs₂ : List Var} {e₁ e₂ : Env}
    (h : EnvAgreeOn (vs₁ ++ vs₂) e₁ e₂) : EnvAgreeOn vs₂ e₁ e₂ :=
  envAgreeOn_mono (fun _ hv => List.mem_append_right _ hv) h

theorem envAgreeOn_set {vs : List Var} {e₁ e₂ : Env} (v : Var) (val : RuntimeVal)
    (h : EnvAgreeOn (vs.filter (· != v)) e₁ e₂) : EnvAgreeOn vs (e₁.set v val) (e₂.set v val) := by
  intro x hx
  by_cases hxv : x = v
  · subst hxv; simp [Env.set]
  · simp only [Env.set, beq_false_of_ne hxv]; exact h x (List.mem_filter.mpr ⟨hx, bne_iff_ne.mpr hxv⟩)

private theorem map_fst_zipIdx_eq {α : Type _} : ∀ (xs : List α) (k : Nat), (xs.zipIdx k).map Prod.fst = xs
  | [], _ => rfl
  | _ :: rest, k => congrArg (_ :: ·) (map_fst_zipIdx_eq rest (k + 1))

theorem envAgreeOn_bindOutputCoords {vs : List Var} {e₁ e₂ : Env} (dstX : List Var) (c : Coord)
    (h : EnvAgreeOn (vs.filter fun v => !(v ∈ dstX)) e₁ e₂) :
    EnvAgreeOn vs (bindOutputCoords e₁ dstX c) (bindOutputCoords e₂ dstX c) := by
  unfold bindOutputCoords
  suffices ∀ (ps : List (Var × Nat)) (a₁ a₂ : Env),
      EnvAgreeOn (vs.filter fun v => !(v ∈ ps.map Prod.fst)) a₁ a₂ →
      EnvAgreeOn vs (ps.foldl (fun e (v, i) => e.set v (.int (c.getD i 0))) a₁)
        (ps.foldl (fun e (v, i) => e.set v (.int (c.getD i 0))) a₂) by
    exact this dstX.zipIdx e₁ e₂ (by rwa [map_fst_zipIdx_eq])
  intro ps; induction ps with
  | nil => intro a₁ a₂ hA; exact envAgreeOn_mono (fun x hx => List.mem_filter.mpr ⟨hx, by simp⟩) hA
  | cons p rest ih =>
    rcases p with ⟨d, idx⟩; intro a₁ a₂ hA; simp only [List.foldl_cons]
    refine ih _ _ (envAgreeOn_set d (.int (c.getD idx 0)) ?_)
    refine envAgreeOn_mono (fun x hx => ?_) hA
    simp only [List.mem_filter, bne_iff_ne, Bool.not_eq_true', decide_eq_false_iff_not, List.map_cons, List.mem_cons, not_or] at hx ⊢
    exact ⟨hx.1.1, hx.2, hx.1.2⟩

theorem envDom_set {env : Env} {scope : List Var} (hD : EnvDom env scope) (v : Var) (val : RuntimeVal) :
    EnvDom (env.set v val) (v :: scope) := fun x => by
  by_cases hxv : x = v
  · subst hxv; simp [Env.set]
  · simp [Env.set, hxv, hD x]

theorem envDom_foldl_set {α : Type _} (f : α → RuntimeVal) :
    ∀ (ps : List (Var × α)) {env : Env} {scope : List Var},
      EnvDom env scope →
      EnvDom (ps.foldl (fun e (v, x) => e.set v (f x)) env) (ps.map Prod.fst ++ scope)
  | [], _, _, hD => hD
  | (v, y) :: rest, env, scope, hD => by
    simp only [List.foldl_cons, List.map_cons, List.cons_append]
    have h1 := envDom_foldl_set f rest (envDom_set hD v (f y))
    intro x; rw [h1 x]; simp [or_comm, or_assoc]

theorem envDom_empty : EnvDom Env.empty [] := fun _ => by simp [Env.empty]

theorem envDom_setupPipelineEnv (pipe : Pipeline) (argVals : List Int)
    (inBufs outBufs : List BufferVal)
    (hA : argVals.length = pipe.args.length) (hI : inBufs.length = pipe.inputs.length)
    (hO : outBufs.length = pipe.outputs.length) :
    EnvDom (setupPipelineEnv pipe argVals inBufs outBufs) (pipe.args ++ pipe.inputs ++ pipe.outputs) := by
  unfold setupPipelineEnv
  have h1 := envDom_foldl_set RuntimeVal.int (pipe.args.zip argVals) envDom_empty
  have h2 := envDom_foldl_set RuntimeVal.buf (pipe.inputs.zip inBufs) h1
  have h3 := envDom_foldl_set RuntimeVal.buf (pipe.outputs.zip outBufs) h2
  rw [List.map_fst_zip (by omega), List.map_fst_zip (by omega), List.map_fst_zip (by omega)] at h3
  intro x; rw [h3 x]; simp [or_comm, or_assoc]

theorem envDom_restrict_of_sub {env : Env} {scope captured : List Var}
    (hD : EnvDom env scope) (hSub : ∀ v ∈ captured, v ∈ scope) :
    EnvDom (env.restrict captured) captured := fun x => by
  unfold Env.restrict
  by_cases hx : x ∈ captured
  · simp [hx, (hD x).mpr (hSub x hx)]
  · simp [hx]

theorem restrict_agreeOn_of_envDom {env₁ env₂ : Env} {scope fvs vs : List Var}
    (hD : EnvDom env₂ scope) (hAg : EnvAgreeOn vs env₁ env₂)
    (hFvs : ∀ v ∈ vs, v ∈ scope → v ∈ fvs) :
    EnvAgreeOn vs (env₁.restrict fvs) env₂ := fun v hv => by
  unfold Env.restrict
  by_cases hMem : v ∈ scope
  · simp [hFvs v hv hMem, hAg v hv]
  · have hNone : env₂ v = none := Option.eq_none_iff_forall_ne_some.mpr fun _ h => hMem ((hD v).mp (by simp [h]))
    by_cases hF : v ∈ fvs
    · simp [hF, hAg v hv, hNone]
    · simp [hF, hNone]

theorem restrict_eq_of_agreeOn {vs : List Var} {e₁ e₂ : Env} (h : EnvAgreeOn vs e₁ e₂) :
    e₁.restrict vs = e₂.restrict vs := funext fun x => by
  unfold Env.restrict; split
  · exact h x ‹_›
  · rfl

/-! ### Section 3: Evaluation Agreement on Free Variables -/

section ExprAgree
variable {fnEnv : PureExprEnv} {td : TaskId → Bool}

private theorem evalExpr_agree_aux :
    (∀ (e : Expr) {e₁ e₂ : Env} {st : RuntimeState},
      EnvAgreeOn (exprFreeVars e) e₁ e₂ →
      evalExpr fnEnv td e₁ st e = evalExpr fnEnv td e₂ st e) ∧
    (∀ (lets : List (Var × Expr)) (bodyFVs : List Var) {e₁ e₂ : Env} {st : RuntimeState},
      EnvAgreeOn (exprLetsFreeVars lets bodyFVs) e₁ e₂ →
      match evalLetExprBindings fnEnv td e₁ st lets, evalLetExprBindings fnEnv td e₂ st lets with
      | .ok (e₁', st₁), .ok (e₂', st₂) => st₁ = st₂ ∧ EnvAgreeOn bodyFVs e₁' e₂'
      | .error err₁, .error err₂ => err₁ = err₂
      | _, _ => False) ∧
    (∀ (es : List Expr) {e₁ e₂ : Env} {st : RuntimeState},
      EnvAgreeOn (exprListFreeVars es) e₁ e₂ →
      evalIntExprList fnEnv td e₁ st es = evalIntExprList fnEnv td e₂ st es) ∧
    (∀ (es : List (Option Expr)) {e₁ e₂ : Env} {st : RuntimeState},
      EnvAgreeOn (exprOptListFreeVars es) e₁ e₂ →
      evalOptIntExprList fnEnv td e₁ st es = evalOptIntExprList fnEnv td e₂ st es) ∧
    (∀ (isAnd : Bool) (es : List (Option Expr)) {e₁ e₂ : Env} {st : RuntimeState},
      EnvAgreeOn (exprOptListFreeVars es) e₁ e₂ →
      evalShortCircuit fnEnv td e₁ st isAnd es = evalShortCircuit fnEnv td e₂ st isAnd es) ∧
    (∀ (fn : Intrinsic) (es : List (Option Expr)) {e₁ e₂ : Env} {st : RuntimeState},
      EnvAgreeOn (exprOptListFreeVars es) e₁ e₂ →
      evalSemPairs fnEnv td e₁ st fn es = evalSemPairs fnEnv td e₂ st fn es) ∧
    (∀ (es : List (Option Expr)) {e₁ e₂ : Env} {st : RuntimeState},
      EnvAgreeOn (exprOptListFreeVars es) e₁ e₂ →
      evalWaitForArgs fnEnv td e₁ st es = evalWaitForArgs fnEnv td e₂ st es) := by
  suffices h : ∀ (n : Nat),
      (∀ (e : Expr), sizeOf e ≤ n → ∀ {e₁ e₂ : Env} {st : RuntimeState},
        EnvAgreeOn (exprFreeVars e) e₁ e₂ → evalExpr fnEnv td e₁ st e = evalExpr fnEnv td e₂ st e) ∧
      (∀ (lets : List (Var × Expr)), sizeOf lets ≤ n → ∀ (bodyFVs : List Var) {e₁ e₂ : Env} {st : RuntimeState},
        EnvAgreeOn (exprLetsFreeVars lets bodyFVs) e₁ e₂ →
        match evalLetExprBindings fnEnv td e₁ st lets, evalLetExprBindings fnEnv td e₂ st lets with
        | .ok (e₁', st₁), .ok (e₂', st₂) => st₁ = st₂ ∧ EnvAgreeOn bodyFVs e₁' e₂'
        | .error err₁, .error err₂ => err₁ = err₂
        | _, _ => False) ∧
      (∀ (es : List Expr), sizeOf es ≤ n → ∀ {e₁ e₂ : Env} {st : RuntimeState},
        EnvAgreeOn (exprListFreeVars es) e₁ e₂ → evalIntExprList fnEnv td e₁ st es = evalIntExprList fnEnv td e₂ st es) ∧
      (∀ (es : List (Option Expr)), sizeOf es ≤ n → ∀ {e₁ e₂ : Env} {st : RuntimeState},
        EnvAgreeOn (exprOptListFreeVars es) e₁ e₂ → evalOptIntExprList fnEnv td e₁ st es = evalOptIntExprList fnEnv td e₂ st es) ∧
      (∀ (isAnd : Bool) (es : List (Option Expr)), sizeOf es ≤ n → ∀ {e₁ e₂ : Env} {st : RuntimeState},
        EnvAgreeOn (exprOptListFreeVars es) e₁ e₂ → evalShortCircuit fnEnv td e₁ st isAnd es = evalShortCircuit fnEnv td e₂ st isAnd es) ∧
      (∀ (fn : Intrinsic) (es : List (Option Expr)), sizeOf es ≤ n → ∀ {e₁ e₂ : Env} {st : RuntimeState},
        EnvAgreeOn (exprOptListFreeVars es) e₁ e₂ → evalSemPairs fnEnv td e₁ st fn es = evalSemPairs fnEnv td e₂ st fn es) ∧
      (∀ (es : List (Option Expr)), sizeOf es ≤ n → ∀ {e₁ e₂ : Env} {st : RuntimeState},
        EnvAgreeOn (exprOptListFreeVars es) e₁ e₂ → evalWaitForArgs fnEnv td e₁ st es = evalWaitForArgs fnEnv td e₂ st es) by
    exact ⟨fun e => (h (sizeOf e)).1 e le_rfl, fun lets => (h (sizeOf lets)).2.1 lets le_rfl,
      fun es => (h (sizeOf es)).2.2.1 es le_rfl, fun es => (h (sizeOf es)).2.2.2.1 es le_rfl,
      fun b es => (h (sizeOf es)).2.2.2.2.1 b es le_rfl, fun fn es => (h (sizeOf es)).2.2.2.2.2.1 fn es le_rfl,
      fun es => (h (sizeOf es)).2.2.2.2.2.2 es le_rfl⟩
  intro n; induction n using Nat.strong_induction_on with
  | ind n ih =>
    have ihE : ∀ (e : Expr), sizeOf e < n → ∀ {e₁ e₂ : Env} {st : RuntimeState},
        EnvAgreeOn (exprFreeVars e) e₁ e₂ → evalExpr fnEnv td e₁ st e = evalExpr fnEnv td e₂ st e := fun e hl => (ih _ hl).1 e le_rfl
    have ihL : ∀ (ls : List (Var × Expr)), sizeOf ls < n → ∀ (bodyFVs : List Var) {e₁ e₂ : Env} {st : RuntimeState},
        EnvAgreeOn (exprLetsFreeVars ls bodyFVs) e₁ e₂ →
        match evalLetExprBindings fnEnv td e₁ st ls, evalLetExprBindings fnEnv td e₂ st ls with
        | .ok (e₁', st₁), .ok (e₂', st₂) => st₁ = st₂ ∧ EnvAgreeOn bodyFVs e₁' e₂'
        | .error err₁, .error err₂ => err₁ = err₂
        | _, _ => False := fun ls hl => (ih _ hl).2.1 ls le_rfl
    have ihEL : ∀ (es : List Expr), sizeOf es < n → ∀ {e₁ e₂ : Env} {st : RuntimeState},
        EnvAgreeOn (exprListFreeVars es) e₁ e₂ → evalIntExprList fnEnv td e₁ st es = evalIntExprList fnEnv td e₂ st es := fun es hl => (ih _ hl).2.2.1 es le_rfl
    have ihOL : ∀ (es : List (Option Expr)), sizeOf es < n → ∀ {e₁ e₂ : Env} {st : RuntimeState},
        EnvAgreeOn (exprOptListFreeVars es) e₁ e₂ → evalOptIntExprList fnEnv td e₁ st es = evalOptIntExprList fnEnv td e₂ st es := fun es hl => (ih _ hl).2.2.2.1 es le_rfl
    have ihSC : ∀ (b : Bool) (es : List (Option Expr)), sizeOf es < n → ∀ {e₁ e₂ : Env} {st : RuntimeState},
        EnvAgreeOn (exprOptListFreeVars es) e₁ e₂ → evalShortCircuit fnEnv td e₁ st b es = evalShortCircuit fnEnv td e₂ st b es := fun b es hl => (ih _ hl).2.2.2.2.1 b es le_rfl
    have ihSP : ∀ (fn : Intrinsic) (es : List (Option Expr)), sizeOf es < n → ∀ {e₁ e₂ : Env} {st : RuntimeState},
        EnvAgreeOn (exprOptListFreeVars es) e₁ e₂ → evalSemPairs fnEnv td e₁ st fn es = evalSemPairs fnEnv td e₂ st fn es := fun fn es hl => (ih _ hl).2.2.2.2.2.1 fn es le_rfl
    have ihWF : ∀ (es : List (Option Expr)), sizeOf es < n → ∀ {e₁ e₂ : Env} {st : RuntimeState},
        EnvAgreeOn (exprOptListFreeVars es) e₁ e₂ → evalWaitForArgs fnEnv td e₁ st es = evalWaitForArgs fnEnv td e₂ st es := fun es hl => (ih _ hl).2.2.2.2.2.2 es le_rfl
    refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · intro e hle e₁ e₂ st hAg
      cases e with
      | var sym => simp [evalExpr, hAg sym (by simp [exprFreeVars])]
      | bufField sym fld => simp [evalExpr, Env.lookupBuf, hAg sym (by simp [exprFreeVars])]
      | const _ | constBuf _ => simp [evalExpr]
      | letE lets body =>
        rw [evalExpr, evalExpr]; dsimp only [exprFreeVars, bind, Except.bind] at hAg ⊢
        have hLets := ihL lets (by simp at hle; omega) (exprFreeVars body) (st := st) hAg
        cases h1 : evalLetExprBindings fnEnv td e₁ st lets <;> cases h2 : evalLetExprBindings fnEnv td e₂ st lets <;>
          simp [h1, h2] at hLets ⊢
        · exact hLets
        · rcases hLets with ⟨hst, hAg'⟩; rw [hst]; exact ihE body (by simp at hle; omega) hAg'
      | binOp op a b =>
        rw [evalExpr, evalExpr]; dsimp only [exprFreeVars, bind, Except.bind] at hAg ⊢
        rw [ihE a (by simp at hle; omega) (envAgreeOn_append_left hAg)]
        cases evalExpr fnEnv td e₂ st a with
        | error _ => rfl
        | ok p => dsimp only; rw [ihE b (by simp at hle; omega) (envAgreeOn_append_right hAg)]
      | not a => rw [evalExpr, evalExpr]; dsimp only [exprFreeVars, bind, Except.bind] at hAg ⊢; rw [ihE a (by simp at hle; omega) hAg]
      | select c t f =>
        rw [evalExpr, evalExpr]; dsimp only [exprFreeVars, bind, Except.bind] at hAg ⊢
        rw [ihE c (by simp at hle; omega) (envAgreeOn_append_left (envAgreeOn_append_left hAg))]
        cases evalExpr fnEnv td e₂ st c with
        | error _ => rfl
        | ok p =>
          dsimp only
          split_ifs
          · exact ihE t (by simp at hle; omega) (envAgreeOn_append_right (envAgreeOn_append_left hAg))
          · exact ihE f (by simp at hle; omega) (envAgreeOn_append_right hAg)
      | call fnId args => rw [evalExpr, evalExpr]; dsimp only [exprFreeVars, bind, Except.bind] at hAg ⊢; rw [ihEL args (by simp at hle; omega) hAg]
      | intrinsic fn args =>
        dsimp only [exprFreeVars] at hAg
        cases fn with
        | abs =>
          match args with
          | [some a] =>
            rw [evalExpr, evalExpr]; simp only [exprOptListFreeVars, List.append_nil] at hAg; dsimp only [bind, Except.bind]
            rw [ihE a (by simp at hle; omega) hAg]
          | [] | none :: _ | some _ :: _ :: _ => simp [evalExpr]
        | andThen => rw [evalExpr, evalExpr]; exact ihSC true args (by simp at hle; omega) hAg
        | orElse => rw [evalExpr, evalExpr]; exact ihSC false args (by simp at hle; omega) hAg
        | bufferAt =>
          match args with
          | some (.var sym) :: rest =>
            rw [evalExpr, evalExpr]; simp only [exprOptListFreeVars, exprFreeVars, List.singleton_append] at hAg; dsimp only [bind, Except.bind]
            simp only [Env.lookupBuf, hAg sym List.mem_cons_self]
            cases (e₂ sym).bind RuntimeVal.asBuf? with
            | none => rfl
            | some b => dsimp only; rw [ihOL rest (by simp at hle; omega) (fun v hv => hAg v (List.mem_cons_of_mem _ hv))]
          | [] | none :: _ | some (.bufField _ _) :: _ | some (.const _) :: _ | some (.constBuf _) :: _
          | some (.letE _ _) :: _ | some (.binOp _ _ _) :: _ | some (.not _) :: _ | some (.select _ _ _) :: _
          | some (.intrinsic _ _) :: _ | some (.call _ _) :: _ => simp [evalExpr]
        | bufferSizeBytes | validateBuffer | free =>
          match args with
          | [some (.var sym)] =>
            rw [evalExpr, evalExpr]; simp only [exprOptListFreeVars, exprFreeVars, List.append_nil] at hAg
            simp only [Env.lookupBuf, hAg sym List.mem_cons_self]
          | [] | none :: _ | some (.var _) :: _ :: _ | some (.bufField _ _) :: _ | some (.const _) :: _
          | some (.constBuf _) :: _ | some (.letE _ _) :: _ | some (.binOp _ _ _) :: _ | some (.not _) :: _
          | some (.select _ _ _) :: _ | some (.intrinsic _ _) :: _ | some (.call _ _) :: _ => simp [evalExpr]
        | traceBegin | traceEnd =>
          match args with
          | [some a] =>
            rw [evalExpr, evalExpr]; simp only [exprOptListFreeVars, List.append_nil] at hAg; dsimp only [bind, Except.bind]
            rw [ihE a (by simp at hle; omega) hAg]
          | [] | none :: _ | some _ :: _ :: _ => simp [evalExpr]
        | semaphoreInit =>
          match args with
          | [some semE, cnt?] =>
            rw [evalExpr, evalExpr]; simp only [exprOptListFreeVars] at hAg; dsimp only [bind, Except.bind]
            rw [ihE semE (by simp at hle; omega) (envAgreeOn_append_left hAg)]
            cases evalExpr fnEnv td e₂ st semE with
            | error _ => rfl
            | ok p => dsimp only; cases p.1 with
              | ptr opt => cases opt with
                | none => rfl
                | some ptr => dsimp only; cases cnt? with
                  | none => rfl
                  | some ce =>
                    dsimp only
                    rw [ihE ce (by simp at hle; omega) (envAgreeOn_mono (fun v hv => List.mem_append_right _ (List.mem_append_left _ hv)) hAg)]
              | _ => rfl
          | [] | none :: _ | [_] | some _ :: _ :: _ :: _ => simp [evalExpr]
        | semaphoreSignal => rw [evalExpr, evalExpr]; dsimp only [bind, Except.bind]; rw [ihSP .semaphoreSignal args (by simp at hle; omega) hAg]
        | semaphoreWait => rw [evalExpr, evalExpr]; dsimp only [bind, Except.bind]; rw [ihSP .semaphoreWait args (by simp at hle; omega) hAg]
        | waitFor =>
          cases args with
          | nil => simp [evalExpr]
          | cons a r => simp only [evalExpr, bind, Except.bind]; rw [ihWF (a :: r) (by simp at hle ⊢; omega) hAg]
    · intro lets hle bodyFVs e₁ e₂ st hAg
      cases lets with
      | nil => simp [evalLetExprBindings]; exact hAg
      | cons p rest =>
        rcases p with ⟨v, e⟩; rw [evalLetExprBindings, evalLetExprBindings]; dsimp only [exprLetsFreeVars, bind, Except.bind] at hAg ⊢
        rw [ihE e (by simp at hle; omega) (envAgreeOn_append_left hAg)]
        cases evalExpr fnEnv td e₂ st e with
        | error _ => rfl
        | ok q => dsimp only; exact ihL rest (by simp at hle; omega) bodyFVs (envAgreeOn_set v q.1 (envAgreeOn_append_right hAg))
    · intro es hle e₁ e₂ st hAg
      cases es with
      | nil => simp [evalIntExprList]
      | cons e rest =>
        rw [evalIntExprList, evalIntExprList]; dsimp only [exprListFreeVars, bind, Except.bind] at hAg ⊢
        rw [ihE e (by simp at hle; omega) (envAgreeOn_append_left hAg)]
        cases evalExpr fnEnv td e₂ st e with
        | error _ => rfl
        | ok q => dsimp only; cases q.1 with | int _ => rw [ihEL rest (by simp at hle; omega) (envAgreeOn_append_right hAg)] | _ => rfl
    · intro es hle e₁ e₂ st hAg
      cases es with
      | nil => simp [evalOptIntExprList]
      | cons e? rest =>
        cases e? with
        | none =>
          rw [evalOptIntExprList, evalOptIntExprList]; dsimp only [exprOptListFreeVars, bind, Except.bind] at hAg ⊢
          rw [ihOL rest (by simp at hle; omega) hAg]
        | some e =>
          rw [evalOptIntExprList, evalOptIntExprList]; dsimp only [exprOptListFreeVars, bind, Except.bind] at hAg ⊢
          rw [ihE e (by simp at hle; omega) (envAgreeOn_append_left hAg)]
          cases evalExpr fnEnv td e₂ st e with
          | error _ => rfl
          | ok q => dsimp only; cases q.1 with | int _ => rw [ihOL rest (by simp at hle; omega) (envAgreeOn_append_right hAg)] | _ => rfl
    · intro isAnd es hle e₁ e₂ st hAg
      cases es with
      | nil => simp [evalShortCircuit]
      | cons e? rest =>
        cases e? with
        | none => simp [evalShortCircuit]
        | some e =>
          rw [evalShortCircuit, evalShortCircuit]; dsimp only [exprOptListFreeVars, bind, Except.bind] at hAg ⊢
          rw [ihE e (by simp at hle; omega) (envAgreeOn_append_left hAg)]
          cases evalExpr fnEnv td e₂ st e with
          | error _ => rfl
          | ok q => dsimp only; split_ifs <;> first | rfl | exact ihSC isAnd rest (by simp at hle; omega) (envAgreeOn_append_right hAg)
    · intro fn es hle e₁ e₂ st hAg
      cases es with
      | nil => simp [evalSemPairs]
      | cons a rest => cases a with
        | none => simp [evalSemPairs]
        | some semE => cases rest with
          | nil => simp [evalSemPairs]
          | cons cnt? rest2 =>
            rw [evalSemPairs, evalSemPairs]; dsimp only [exprOptListFreeVars, bind, Except.bind] at hAg ⊢
            rw [ihE semE (by simp at hle; omega) (envAgreeOn_append_left hAg)]
            cases evalExpr fnEnv td e₂ st semE with
            | error _ => rfl
            | ok q => dsimp only; cases q.1 with
              | ptr opt => cases opt with
                | none => rfl
                | some ptr => dsimp only; cases cnt? with
                  | none =>
                    dsimp only [exprOptListFreeVars] at hAg ⊢
                    rw [ihSP fn rest2 (by simp at hle; omega) (envAgreeOn_append_right hAg)]
                  | some ce =>
                    dsimp only [exprOptListFreeVars] at hAg ⊢
                    rw [ihE ce (by simp at hle; omega) (envAgreeOn_append_left (envAgreeOn_append_right hAg))]
                    cases evalExpr fnEnv td e₂ q.2 ce with
                    | error _ => rfl
                    | ok r => dsimp only; cases r.1 with
                      | int _ => dsimp only; rw [ihSP fn rest2 (by simp at hle; omega) (envAgreeOn_append_right (envAgreeOn_append_right hAg))]
                      | _ => rfl
              | _ => rfl
    · intro es hle e₁ e₂ st hAg
      cases es with
      | nil => simp [evalWaitForArgs]
      | cons a rest => cases a with
        | none => simp [evalWaitForArgs]
        | some e =>
          rw [evalWaitForArgs, evalWaitForArgs]; dsimp only [exprOptListFreeVars, bind, Except.bind] at hAg ⊢
          rw [ihE e (by simp at hle; omega) (envAgreeOn_append_left hAg)]
          cases evalExpr fnEnv td e₂ st e with
          | error _ => rfl
          | ok q => dsimp only; cases q.1 with
            | task tid => rw [ihWF rest (by simp at hle; omega) (envAgreeOn_append_right hAg)]
            | int n => cases n with
              | ofNat k => cases k with
                | zero => rw [ihWF rest (by simp at hle; omega) (envAgreeOn_append_right hAg)]
                | succ _ => rfl
              | negSucc _ => rfl
            | _ => rfl

theorem evalExpr_agreeOn_freeVars {e : Expr} {e₁ e₂ : Env} {st : RuntimeState}
    (h : EnvAgreeOn (exprFreeVars e) e₁ e₂) :
    evalExpr fnEnv td e₁ st e = evalExpr fnEnv td e₂ st e := evalExpr_agree_aux.1 e h

theorem evalIntExpr_agreeOn_freeVars {e : Expr} {e₁ e₂ : Env} {st : RuntimeState}
    (h : EnvAgreeOn (exprFreeVars e) e₁ e₂) :
    evalIntExpr fnEnv td e₁ st e = evalIntExpr fnEnv td e₂ st e := by
  unfold evalIntExpr; rw [evalExpr_agreeOn_freeVars h]

theorem evalOptIntExpr_agreeOn_freeVars {e? : Option Expr} {e₁ e₂ : Env} {st : RuntimeState} {d : Int}
    (h : EnvAgreeOn (optExprFreeVars e?) e₁ e₂) :
    evalOptIntExpr fnEnv td e₁ st e? d = evalOptIntExpr fnEnv td e₂ st e? d := by
  cases e? with | none => rfl | some e => unfold evalOptIntExpr; exact evalIntExpr_agreeOn_freeVars h

theorem evalIntervalExpr_agreeOn_freeVars {iv : IntervalExpr} {e₁ e₂ : Env} {st : RuntimeState}
    (h : EnvAgreeOn (intervalFreeVars iv) e₁ e₂) :
    evalIntervalExpr fnEnv td e₁ st iv = evalIntervalExpr fnEnv td e₂ st iv := by
  unfold evalIntervalExpr; unfold intervalFreeVars at h
  rcases iv with ⟨_ | lo, _ | hi⟩ <;> try rfl
  simp only [optExprFreeVars] at h; dsimp only [bind, Except.bind]
  rw [evalIntExpr_agreeOn_freeVars (envAgreeOn_append_left h)]
  cases evalIntExpr fnEnv td e₂ st lo with
  | error _ => rfl | ok q => dsimp only; rw [evalIntExpr_agreeOn_freeVars (envAgreeOn_append_right h)]

theorem evalIntervalExprWithDefault_agreeOn_freeVars {iv : IntervalExpr} {e₁ e₂ : Env} {st : RuntimeState} {defIv : Interval}
    (h : EnvAgreeOn (intervalFreeVars iv) e₁ e₂) :
    evalIntervalExprWithDefault fnEnv td e₁ st iv defIv = evalIntervalExprWithDefault fnEnv td e₂ st iv defIv := by
  unfold evalIntervalExprWithDefault; unfold intervalFreeVars at h
  rw [evalOptIntExpr_agreeOn_freeVars (envAgreeOn_append_left h)]
  dsimp only [bind, Except.bind]
  cases evalOptIntExpr fnEnv td e₂ st iv.min defIv.min with
  | error _ => rfl | ok q => dsimp only; rw [evalOptIntExpr_agreeOn_freeVars (envAgreeOn_append_right h)]

theorem evalOptIntervalExpr_agreeOn_freeVars {iv : IntervalExpr} {e₁ e₂ : Env} {st : RuntimeState}
    (h : EnvAgreeOn (intervalFreeVars iv) e₁ e₂) :
    evalOptIntervalExpr fnEnv td e₁ st iv = evalOptIntervalExpr fnEnv td e₂ st iv := by
  unfold evalOptIntervalExpr; unfold intervalFreeVars at h
  rcases iv with ⟨lo?, hi?⟩
  cases lo? with
  | none =>
    cases hi? with
    | none => rfl
    | some hi =>
      simp only [optExprFreeVars, List.nil_append] at h
      dsimp only [bind, Except.bind]; rw [evalIntExpr_agreeOn_freeVars h]
  | some lo =>
    cases hi? with
    | none =>
      simp only [optExprFreeVars, List.append_nil] at h
      dsimp only [bind, Except.bind]; rw [evalIntExpr_agreeOn_freeVars h]
    | some hi =>
      simp only [optExprFreeVars] at h; dsimp only [bind, Except.bind]
      rw [evalIntExpr_agreeOn_freeVars (envAgreeOn_append_left h)]
      cases evalIntExpr fnEnv td e₂ st lo with
      | error _ => rfl | ok q => dsimp only; rw [evalIntExpr_agreeOn_freeVars (envAgreeOn_append_right h)]

theorem evalOptIntervalList_agreeOn_freeVars :
    ∀ {bs : List IntervalExpr} {e₁ e₂ : Env} {st : RuntimeState},
      EnvAgreeOn (intervalListFreeVars bs) e₁ e₂ →
      evalOptIntervalList fnEnv td e₁ st bs = evalOptIntervalList fnEnv td e₂ st bs := by
  intro bs e₁ e₂ st h
  suffices ∀ (acc : List (Option Int × Option Int)) (s : RuntimeState),
      bs.foldlM (fun (a, s) iv => do let (p, s') ← evalOptIntervalExpr fnEnv td e₁ s iv; .ok (a ++ [p], s')) (acc, s) =
      bs.foldlM (fun (a, s) iv => do let (p, s') ← evalOptIntervalExpr fnEnv td e₂ s iv; .ok (a ++ [p], s')) (acc, s) from this [] st
  induction bs with
  | nil => intro _ _; rfl
  | cons b rest ih =>
    intro acc s; simp only [List.foldlM_cons]; simp only [intervalListFreeVars, List.flatMap_cons] at h
    rw [evalOptIntervalExpr_agreeOn_freeVars (envAgreeOn_append_left h)]
    dsimp only [bind, Except.bind]
    cases evalOptIntervalExpr fnEnv td e₂ s b with
    | error _ => rfl | ok q => exact ih (envAgreeOn_append_right h) _ _

theorem evalDimExpr_agreeOn_freeVars {d : DimExpr} {e₁ e₂ : Env} {st : RuntimeState} {defSt defFold : Int}
    (h : EnvAgreeOn (dimExprFreeVars d) e₁ e₂) :
    evalDimExpr fnEnv td e₁ st d defSt defFold = evalDimExpr fnEnv td e₂ st d defSt defFold := by
  unfold evalDimExpr; unfold dimExprFreeVars at h
  rw [evalIntervalExpr_agreeOn_freeVars (envAgreeOn_append_left (envAgreeOn_append_left h))]
  dsimp only [bind, Except.bind]
  cases evalIntervalExpr fnEnv td e₂ st d.bounds with
  | error _ => rfl
  | ok q =>
    dsimp only; rw [evalOptIntExpr_agreeOn_freeVars (envAgreeOn_append_right (envAgreeOn_append_left h))]
    cases evalOptIntExpr fnEnv td e₂ q.2 d.stride defSt with
    | error _ => rfl | ok r => dsimp only; rw [evalOptIntExpr_agreeOn_freeVars (envAgreeOn_append_right h)]

theorem evalDimExprs_agreeOn_freeVars {ds : List DimExpr} {e₁ e₂ : Env} {st : RuntimeState} {defSt defFold : Int}
    (h : EnvAgreeOn (dimExprListFreeVars ds) e₁ e₂) :
    evalDimExprs fnEnv td e₁ st ds defSt defFold = evalDimExprs fnEnv td e₂ st ds defSt defFold := by
  unfold evalDimExprs
  suffices ∀ (acc : List DimVal) (s : RuntimeState),
      ds.foldlM (fun (a, s) d => do let (dv, s') ← evalDimExpr fnEnv td e₁ s d defSt defFold; .ok (a ++ [dv], s')) (acc, s) =
      ds.foldlM (fun (a, s) d => do let (dv, s') ← evalDimExpr fnEnv td e₂ s d defSt defFold; .ok (a ++ [dv], s')) (acc, s) from this [] st
  induction ds with
  | nil => intro _ _; rfl
  | cons d rest ih =>
    intro acc s; simp only [List.foldlM_cons]; simp only [dimExprListFreeVars, List.flatMap_cons] at h
    rw [evalDimExpr_agreeOn_freeVars (envAgreeOn_append_left h)]
    dsimp only [bind, Except.bind]
    cases evalDimExpr fnEnv td e₂ s d defSt defFold with
    | error _ => rfl | ok q => exact ih (envAgreeOn_append_right h) _ _

theorem evalIntExprList_agreeOn_freeVars {es : List Expr} {e₁ e₂ : Env} {st : RuntimeState}
    (h : EnvAgreeOn (exprListFreeVars es) e₁ e₂) :
    evalIntExprList fnEnv td e₁ st es = evalIntExprList fnEnv td e₂ st es := evalExpr_agree_aux.2.2.1 es h

theorem evalOptIntExprList_agreeOn_freeVars {es : List (Option Expr)} {e₁ e₂ : Env} {st : RuntimeState}
    (h : EnvAgreeOn (exprOptListFreeVars es) e₁ e₂) :
    evalOptIntExprList fnEnv td e₁ st es = evalOptIntExprList fnEnv td e₂ st es := evalExpr_agree_aux.2.2.2.1 es h

theorem evalLetExprBindings_agreeOn_freeVars {lets : List (Var × Expr)} {bodyFVs : List Var} {e₁ e₂ : Env} {st : RuntimeState}
    (h : EnvAgreeOn (exprLetsFreeVars lets bodyFVs) e₁ e₂) :
    ∀ {e₁' : Env} {st₁ : RuntimeState},
      evalLetExprBindings fnEnv td e₁ st lets = .ok (e₁', st₁) →
      ∃ e₂', evalLetExprBindings fnEnv td e₂ st lets = .ok (e₂', st₁) ∧ EnvAgreeOn bodyFVs e₁' e₂' := by
  intro e₁' st₁ h1
  have hM := evalExpr_agree_aux (fnEnv := fnEnv) (td := td) |>.2.1 lets bodyFVs (st := st) h
  rw [h1] at hM
  cases h2 : evalLetExprBindings fnEnv td e₂ st lets with
  | error _ => simp [h2] at hM
  | ok p => simp only [h2] at hM; exact ⟨p.1, hM.1 ▸ rfl, hM.2⟩

theorem evalLetExprBindings_dom {lets : List (Var × Expr)} {env env' : Env} {scope : List Var}
    {st st' : RuntimeState} (hD : EnvDom env scope)
    (hEv : evalLetExprBindings fnEnv td env st lets = .ok (env', st')) :
    EnvDom env' (lets.map Prod.fst ++ scope) := by
  induction lets generalizing env scope st with
  | nil => simp [evalLetExprBindings] at hEv; rcases hEv with ⟨rfl, rfl⟩; exact hD
  | cons p rest ih =>
    rcases p with ⟨v, e⟩; unfold evalLetExprBindings at hEv
    cases h1 : evalExpr fnEnv td env st e with
    | error _ => simp [h1, bind, Except.bind] at hEv
    | ok q =>
      simp only [h1, bind, Except.bind] at hEv
      have h2 := ih (envDom_set hD v q.1) hEv
      intro x; rw [h2 x]; simp [or_comm, or_assoc]

theorem lookupBuffers_agreeOn {syms : List Var} {e₁ e₂ : Env}
    (h : EnvAgreeOn syms e₁ e₂) : lookupBuffers e₁ syms = lookupBuffers e₂ syms := by
  induction syms with
  | nil => rfl
  | cons v rest ih =>
    have hRest := ih (fun x hx => h x (List.mem_cons_of_mem _ hx))
    simp only [lookupBuffers, List.mapM_cons, Env.lookupBuf] at hRest ⊢
    rw [h v List.mem_cons_self, hRest]

theorem execCopyStmt_agreeOn_freeVars {srcBuf dstBuf : BufferVal} {padBuf? : Option BufferVal}
    {srcX : List Expr} {dstX : List Var} {e₁ e₂ : Env} {st : RuntimeState}
    (h : EnvAgreeOn ((exprListFreeVars srcX).filter fun v => !(v ∈ dstX)) e₁ e₂) :
    execCopyStmt fnEnv td e₁ st srcBuf srcX dstBuf dstX padBuf? =
    execCopyStmt fnEnv td e₂ st srcBuf srcX dstBuf dstX padBuf? := by
  unfold execCopyStmt; dsimp only; split
  · rfl
  · congr 1; funext curSt c; rw [evalIntExprList_agreeOn_freeVars (envAgreeOn_bindOutputCoords dstX c h)]

/-- Evaluating identity closure bindings `(v, .var v)` leaves both `env` and `st` untouched
    when every `v ∈ fvs` is bound in `env`. -/
theorem evalLetExprBindings_identity_vars {fvs : List Var} {env : Env} {st : RuntimeState}
    (hBound : ∀ v ∈ fvs, (env v).isSome = true) :
    evalLetExprBindings fnEnv td env st (fvs.map fun v => (v, .var v)) = .ok (env, st) := by
  induction fvs with
  | nil => simp [evalLetExprBindings]
  | cons v rest ih =>
    simp only [List.map_cons]; unfold evalLetExprBindings evalExpr
    obtain ⟨val, hval⟩ := Option.isSome_iff_exists.mp (hBound v List.mem_cons_self)
    rw [hval]; dsimp only [bind, Except.bind]
    have hSetEq : env.set v val = env := funext fun x => by
      by_cases hxv : x = v
      · subst hxv; simp [Env.set, hval]
      · simp [Env.set, hxv]
    rw [hSetEq]; exact ih (fun x hx => hBound x (List.mem_cons_of_mem _ hx))

end ExprAgree

/-! ### Section 4: Structural Free-Variable & `AllCallsInSpec` Preservation -/

theorem exprLetsFreeVars_mem_bound {lets : List (Var × Expr)} {xs : List Var} {v : Var}
    (h : v ∈ exprLetsFreeVars lets xs) :
    v ∈ exprLetsFreeVars lets [] ∨ (v ∈ xs ∧ v ∉ lets.map Prod.fst) := by
  induction lets with
  | nil => exact Or.inr ⟨h, by simp⟩
  | cons p rest ih =>
    rcases p with ⟨x, e⟩
    simp only [exprLetsFreeVars, List.mem_append, List.mem_filter, bne_iff_ne, List.map_cons, List.mem_cons, not_or] at h ⊢
    rcases h with h1 | ⟨h2, hne⟩
    · exact Or.inl (Or.inl h1)
    · exact (ih h2).imp (fun hl => Or.inr ⟨hl, hne⟩) (fun ⟨hx, hnr⟩ => ⟨hx, hne, hnr⟩)

theorem wrapParallelClosures_allCallsInSpec (spec : PipelineSpec) :
    (∀ (s : Stmt) (inScope : List Var), AllCallsInSpec spec (wrapParallelClosures inScope s) ↔ AllCallsInSpec spec s) ∧
    (∀ (ss : List Stmt) (inScope : List Var), AllCallsInSpecList spec (wrapParallelClosuresList inScope ss) ↔ AllCallsInSpecList spec ss) := by
  suffices h : ∀ (n : Nat),
      (∀ (s : Stmt), sizeOf s ≤ n → ∀ (inScope : List Var), AllCallsInSpec spec (wrapParallelClosures inScope s) ↔ AllCallsInSpec spec s) ∧
      (∀ (ss : List Stmt), sizeOf ss ≤ n → ∀ (inScope : List Var), AllCallsInSpecList spec (wrapParallelClosuresList inScope ss) ↔ AllCallsInSpecList spec ss) by
    exact ⟨fun s => (h (sizeOf s)).1 s le_rfl, fun ss => (h (sizeOf ss)).2 ss le_rfl⟩
  intro n; induction n using Nat.strong_induction_on with
  | ind n ih =>
    constructor
    · intro s hle inScope
      cases s with
      | nop | callStmt _ _ _ _ _ | copyStmt _ _ _ _ _ _ | check _ => exact Iff.rfl
      | block stmts => exact (ih _ (by simp at hle; omega)).2 stmts le_rfl inScope
      | loop _ mw _ _ body =>
        unfold wrapParallelClosures; dsimp only; split <;> exact (ih _ (by simp at hle; omega)).1 body le_rfl _
      | letStmt _ body _ _ _ | allocate _ _ _ _ body | makeBuffer _ _ _ _ body | cloneBuffer _ _ body
      | cropBuffer _ _ _ body | cropDim _ _ _ _ body | sliceBuffer _ _ _ body
      | sliceDim _ _ _ _ body | transpose _ _ _ body =>
        exact (ih _ (by simp at hle; omega)).1 body le_rfl _
      | async _ task body =>
        exact and_congr ((ih _ (by simp at hle; omega)).1 task le_rfl _) ((ih _ (by simp at hle; omega)).1 body le_rfl _)
    · intro ss hle inScope
      cases ss with
      | nil => exact Iff.rfl
      | cons s rest => exact and_congr ((ih _ (by simp at hle; omega)).1 s le_rfl inScope) ((ih _ (by simp at hle; omega)).2 rest le_rfl inScope)

end Slinky.Builder
