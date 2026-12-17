/-
Verified post-emission copy lowering (`implementCopies`), mirroring `implement_copies` in
`slinky/builder/optimizations.cc`:
lowers non-pass-through dimensions of `Stmt.copyStmt` into explicit `cloneBuffer` + serial
`loop` + `sliceDim` nests in exact `Box.allCoords` order, leaving only canonical primitive
`copyStmt`s (`IsPrimitiveCopyStmt`).

Provides bidirectional `EvalStmt` equivalence (`implementCopies_sound`, `implementCopies_complete`),
canonicality (`implementCopies_primitive`), and `Stmt` variable analysis / congruence helpers
shared with `Slinky.Builder.InPlace`.
-/

module

public import Slinky.Core.Var
public import Slinky.Core.Arithmetic
public import Slinky.Core.Interval
public import Slinky.Core.Buffer
public import Slinky.Core.Expr
public import Slinky.Semantics.Memory
public import Slinky.Semantics.ExprEval
public import Slinky.Input.IR
public import Slinky.Input.Semantics
public import Slinky.Output.IR
public import Slinky.Output.Semantics
public import Slinky.Correctness
public import Slinky.Builder.Fresh
public import Slinky.Builder.Alias.Valid

@[expose] public section

namespace Slinky.Builder

/-! ### Section 1: `Stmt` Variable Analysis, Syntactic Equality & Congruence Lemmas -/

def intervalExprBeq (a b : IntervalExpr) : Bool :=
  optExprBeq a.min b.min && optExprBeq a.max b.max

def dimExprBeq (a b : DimExpr) : Bool :=
  intervalExprBeq a.bounds b.bounds &&
  optExprBeq a.stride b.stride &&
  optExprBeq a.foldFactor b.foldFactor

def dimExprListBeq : List DimExpr → List DimExpr → Bool
  | [], [] => true
  | a :: ar, b :: br => dimExprBeq a b && dimExprListBeq ar br
  | _, _ => false

theorem intervalExprBeq_eq_true_imp {a b : IntervalExpr} (h : intervalExprBeq a b = true) : a = b := by
  cases a; cases b; simp only [intervalExprBeq, Bool.and_eq_true] at h
  rw [optExprBeq_eq_true_imp h.1, optExprBeq_eq_true_imp h.2]

theorem dimExprBeq_eq_true_imp {a b : DimExpr} (h : dimExprBeq a b = true) : a = b := by
  cases a; cases b; simp only [dimExprBeq, Bool.and_eq_true] at h
  rw [intervalExprBeq_eq_true_imp h.1.1, optExprBeq_eq_true_imp h.1.2, optExprBeq_eq_true_imp h.2]

theorem dimExprListBeq_eq_true_imp : ∀ {a b : List DimExpr}, dimExprListBeq a b = true → a = b
  | [], [], _ => rfl
  | _ :: _, [], h | [], _ :: _, h => by simp [dimExprListBeq] at h
  | a :: ar, b :: br, h => by
    simp only [dimExprListBeq, Bool.and_eq_true] at h
    rw [dimExprBeq_eq_true_imp h.1, dimExprListBeq_eq_true_imp h.2]

def dimExprMentionsVar (v : Var) (de : DimExpr) : Bool :=
  intervalMentionsVar v de.bounds ||
  (match de.stride with | some e => exprMentionsVar v e | none => false) ||
  (match de.foldFactor with | some e => exprMentionsVar v e | none => false)

/- Sound syntactic check: whether `v` occurs anywhere (free or bound) in `s`. -/
mutual

def stmtMentionsVar (v : Var) : Stmt → Bool
  | .nop => false
  | .callStmt _ ins outs scalars _ =>
    ins.any (· == v) || outs.any (· == v) || exprMentionsVarList v scalars
  | .copyStmt _ src srcX dst dstX pad? =>
    (src == v) || exprMentionsVarList v srcX || (dst == v) || dstX.any (· == v) ||
    (match pad? with | some p => p == v | none => false)
  | .letStmt lets body _ _ _ =>
    lets.any (fun (w, e) => w == v || exprMentionsVar v e) || stmtMentionsVar v body
  | .block stmts => stmtListMentionsVar v stmts
  | .loop sym mw bounds step? body =>
    (sym == v) || exprMentionsVar v mw || intervalMentionsVar v bounds ||
    (match step? with | some e => exprMentionsVar v e | none => false) ||
    stmtMentionsVar v body
  | .allocate sym _ elemSize dims body =>
    (sym == v) || exprMentionsVar v elemSize || dims.any (dimExprMentionsVar v) ||
    stmtMentionsVar v body
  | .makeBuffer sym base? elemSize? dims body =>
    (sym == v) ||
    (match base? with | some e => exprMentionsVar v e | none => false) ||
    (match elemSize? with | some e => exprMentionsVar v e | none => false) ||
    dims.any (dimExprMentionsVar v) || stmtMentionsVar v body
  | .cloneBuffer sym src body => (sym == v) || (src == v) || stmtMentionsVar v body
  | .cropBuffer sym src bounds body =>
    (sym == v) || (src == v) || bounds.any (intervalMentionsVar v) || stmtMentionsVar v body
  | .cropDim sym src _ bounds body =>
    (sym == v) || (src == v) || intervalMentionsVar v bounds || stmtMentionsVar v body
  | .sliceBuffer sym src atCoords body =>
    (sym == v) || (src == v) || exprMentionsVarOptList v atCoords || stmtMentionsVar v body
  | .sliceDim sym src _ atCoord body =>
    (sym == v) || (src == v) || exprMentionsVar v atCoord || stmtMentionsVar v body
  | .transpose sym src _ body => (sym == v) || (src == v) || stmtMentionsVar v body
  | .async sym? task body =>
    (match sym? with | some w => w == v | none => false) ||
    stmtMentionsVar v task || stmtMentionsVar v body
  | .check cond => exprMentionsVar v cond

def stmtListMentionsVar (v : Var) : List Stmt → Bool
  | [] => false
  | s :: rest => stmtMentionsVar v s || stmtListMentionsVar v rest

end

/- Maximum `Var.id` occurring anywhere in a `Stmt` (used to guarantee freshness of newly
   allocated view symbols in `implementCopies`). -/
mutual

def stmtMaxVarId : Stmt → Nat
  | .nop => 0
  | .callStmt _ ins outs scalars _ =>
    let m1 := ins.foldl (fun acc v => max acc v.id) 0
    let m2 := outs.foldl (fun acc v => max acc v.id) m1
    max m2 (exprMaxVarIdList scalars)
  | .copyStmt _ src srcX dst dstX pad? =>
    let m1 := max src.id dst.id
    let m2 := dstX.foldl (fun acc v => max acc v.id) m1
    let m3 := match pad? with | some p => max m2 p.id | none => m2
    max m3 (exprMaxVarIdList srcX)
  | .letStmt lets body _ _ _ =>
    let m1 := lets.foldl (fun acc (w, e) => max acc (max w.id (exprMaxVarId e))) 0
    max m1 (stmtMaxVarId body)
  | .block stmts => stmtListMaxVarId stmts
  | .loop sym mw bounds step? body =>
    let m1 := max sym.id (exprMaxVarId mw)
    let m2 := max m1 (intervalExprMaxVarId bounds)
    let m3 := max m2 (optExprMaxVarId step?)
    max m3 (stmtMaxVarId body)
  | .allocate sym _ elemSize dims body =>
    let m1 := max sym.id (exprMaxVarId elemSize)
    let m2 := dims.foldl (fun acc de => max acc (dimExprMaxVarId de)) m1
    max m2 (stmtMaxVarId body)
  | .makeBuffer sym base? elemSize? dims body =>
    let m1 := max sym.id (max (optExprMaxVarId base?) (optExprMaxVarId elemSize?))
    let m2 := dims.foldl (fun acc de => max acc (dimExprMaxVarId de)) m1
    max m2 (stmtMaxVarId body)
  | .cloneBuffer sym src body => max (max sym.id src.id) (stmtMaxVarId body)
  | .cropBuffer sym src bounds body =>
    max (max sym.id src.id) (max (boxExprMaxVarId bounds) (stmtMaxVarId body))
  | .cropDim sym src _ bounds body =>
    max (max sym.id src.id) (max (intervalExprMaxVarId bounds) (stmtMaxVarId body))
  | .sliceBuffer sym src atCoords body =>
    let m1 := atCoords.foldl (fun acc o => max acc (optExprMaxVarId o)) (max sym.id src.id)
    max m1 (stmtMaxVarId body)
  | .sliceDim sym src _ atCoord body =>
    max (max sym.id src.id) (max (exprMaxVarId atCoord) (stmtMaxVarId body))
  | .transpose sym src _ body => max (max sym.id src.id) (stmtMaxVarId body)
  | .async sym? task body =>
    let m1 := match sym? with | some w => w.id | none => 0
    max m1 (max (stmtMaxVarId task) (stmtMaxVarId body))
  | .check cond => exprMaxVarId cond

def stmtListMaxVarId : List Stmt → Nat
  | [] => 0
  | s :: rest => max (stmtMaxVarId s) (stmtListMaxVarId rest)

end

/- Exact `evalExpr` congruence on arbitrary (possibly stateful) expressions: if `env₁` and `env₂`
   agree on every variable `v` with `exprMentionsVar v e = true`, then `evalExpr` returns the
   exact same result (and state). -/
section
variable (fnEnv : PureExprEnv) (taskDone : TaskId → Bool)

private abbrev ExprCongr (e : Expr) : Prop :=
  ∀ env₁ env₂ st, (∀ v, exprMentionsVar v e = true → env₁ v = env₂ v) →
    evalExpr fnEnv taskDone env₁ st e = evalExpr fnEnv taskDone env₂ st e

private abbrev OptCongr (es : List (Option Expr)) : Prop :=
  ∀ e, some e ∈ es → ExprCongr fnEnv taskDone e

private theorem evalLetExprBindings_congr_of :
    ∀ (lets : List (Var × Expr)), (∀ p ∈ lets, ExprCongr fnEnv taskDone p.2) →
    ∀ env₁ env₂ st, (∀ v, exprMentionsVarLets v lets = true → env₁ v = env₂ v) →
    ∀ (P : Var → Prop), (∀ v, P v → env₁ v = env₂ v) →
    match evalLetExprBindings fnEnv taskDone env₁ st lets, evalLetExprBindings fnEnv taskDone env₂ st lets with
    | .ok (e1', s1'), .ok (e2', s2') => s1' = s2' ∧ ∀ v, (P v ∨ v ∈ lets.map Prod.fst) → e1' v = e2' v
    | .error e1, .error e2 => e1 = e2
    | _, _ => False
  | [], _, _, _, _, _, _, hP => by simp [evalLetExprBindings]; exact hP
  | (w, e) :: rest, hEx, env₁, env₂, st, hAg, P, hP => by
    simp only [evalLetExprBindings, hEx (w, e) List.mem_cons_self env₁ env₂ st (fun v hv => hAg v (by simp [exprMentionsVarLets, hv]))]
    cases evalExpr fnEnv taskDone env₂ st e with
    | error _ => simp [bind, Except.bind]
    | ok p₁ =>
      simp only [bind, Except.bind]
      have hSet : ∀ (Q : Var → Prop), (∀ v, Q v → env₁ v = env₂ v) → ∀ v, (Q v ∨ v = w) → (env₁.set w p₁.1) v = (env₂.set w p₁.1) v := fun Q hQ v hv => by
        by_cases hvw : v = w <;> [(subst hvw; simp [Env.set_same]); (rw [Env.set_ne _ _ hvw, Env.set_ne _ _ hvw]; exact hQ v (hv.resolve_right hvw))]
      have hRest := evalLetExprBindings_congr_of rest (fun p hp => hEx p (List.mem_cons_of_mem _ hp)) (env₁.set w p₁.1) (env₂.set w p₁.1) p₁.2
        (fun v hv => hSet (fun u => exprMentionsVarLets u rest = true) (fun u hu => hAg u (by simp [exprMentionsVarLets, hu])) v (Or.inl hv))
        (fun v => P v ∨ v = w) (hSet P hP)
      cases h1 : evalLetExprBindings fnEnv taskDone (env₁.set w p₁.1) p₁.2 rest <;>
        cases h2 : evalLetExprBindings fnEnv taskDone (env₂.set w p₁.1) p₁.2 rest <;>
        simp only [h1, h2] at hRest ⊢ <;> first
          | exact hRest
          | exact ⟨hRest.1, fun v hv => hRest.2 v (by simp only [List.map_cons, List.mem_cons] at hv; rcases hv with h | rfl | h <;> [exact .inl (.inl h); exact .inl (.inr rfl); exact .inr h])⟩

private theorem evalIntExprList_congr_of :
    ∀ (es : List Expr), (∀ e ∈ es, ExprCongr fnEnv taskDone e) →
    ∀ env₁ env₂ st, (∀ v, exprMentionsVarList v es = true → env₁ v = env₂ v) →
    evalIntExprList fnEnv taskDone env₁ st es = evalIntExprList fnEnv taskDone env₂ st es
  | [], _, _, _, _, _ => by simp only [evalIntExprList]
  | e :: rest, hEx, env₁, env₂, st, hAg => by
    simp only [evalIntExprList, hEx e List.mem_cons_self env₁ env₂ st (fun v hv => hAg v (by simp [exprMentionsVarList, hv]))]
    cases evalExpr fnEnv taskDone env₂ st e with
    | error _ => simp only [bind, Except.bind]
    | ok p₁ =>
      simp only [bind, Except.bind]
      cases p₁.1 <;> first | rfl | simp only [evalIntExprList_congr_of rest
        (fun a ha => hEx a (List.mem_cons_of_mem _ ha)) env₁ env₂ p₁.2 (fun v hv => hAg v (by simp [exprMentionsVarList, hv]))]

private theorem evalOptIntExprList_congr_of :
    ∀ (es : List (Option Expr)), OptCongr fnEnv taskDone es →
    ∀ env₁ env₂ st, (∀ v, exprMentionsVarOptList v es = true → env₁ v = env₂ v) →
    evalOptIntExprList fnEnv taskDone env₁ st es = evalOptIntExprList fnEnv taskDone env₂ st es
  | [], _, _, _, _, _ => by simp only [evalOptIntExprList]
  | none :: rest, hEx, env₁, env₂, st, hAg => by
    simp only [evalOptIntExprList, bind, Except.bind, evalOptIntExprList_congr_of rest
      (fun a ha => hEx a (List.mem_cons_of_mem _ ha)) env₁ env₂ st (fun v hv => hAg v (by simpa [exprMentionsVarOptList] using hv))]
  | some e :: rest, hEx, env₁, env₂, st, hAg => by
    simp only [evalOptIntExprList, hEx e List.mem_cons_self env₁ env₂ st (fun v hv => hAg v (by simp [exprMentionsVarOptList, hv]))]
    cases evalExpr fnEnv taskDone env₂ st e with
    | error _ => simp only [bind, Except.bind]
    | ok p₁ =>
      simp only [bind, Except.bind]
      cases p₁.1 <;> first | rfl | simp only [evalOptIntExprList_congr_of rest
        (fun a ha => hEx a (List.mem_cons_of_mem _ ha)) env₁ env₂ p₁.2 (fun v hv => hAg v (by simp [exprMentionsVarOptList, hv]))]

private theorem evalShortCircuit_congr_of :
    ∀ (es : List (Option Expr)), OptCongr fnEnv taskDone es →
    ∀ isAnd env₁ env₂ st, (∀ v, exprMentionsVarOptList v es = true → env₁ v = env₂ v) →
    evalShortCircuit fnEnv taskDone env₁ st isAnd es = evalShortCircuit fnEnv taskDone env₂ st isAnd es
  | [], _, _, _, _, _, _ | none :: _, _, _, _, _, _, _ => by simp only [evalShortCircuit]
  | some e :: rest, hEx, isAnd, env₁, env₂, st, hAg => by
    simp only [evalShortCircuit, hEx e List.mem_cons_self env₁ env₂ st (fun v hv => hAg v (by simp [exprMentionsVarOptList, hv]))]
    cases evalExpr fnEnv taskDone env₂ st e with
    | error _ => simp only [bind, Except.bind]
    | ok p₁ =>
      simp only [bind, Except.bind]; split; · rfl
      split; · rfl
      exact evalShortCircuit_congr_of rest (fun a ha => hEx a (List.mem_cons_of_mem _ ha)) isAnd env₁ env₂ p₁.2 (fun v hv => hAg v (by simp [exprMentionsVarOptList, hv]))

private theorem evalSemPairs_congr_of (fn : Intrinsic) :
    ∀ (es : List (Option Expr)), OptCongr fnEnv taskDone es →
    ∀ env₁ env₂ st, (∀ v, exprMentionsVarOptList v es = true → env₁ v = env₂ v) →
    evalSemPairs fnEnv taskDone env₁ st fn es = evalSemPairs fnEnv taskDone env₂ st fn es
  | [], _, _, _, _, _ | none :: _, _, _, _, _, _ | [some _], _, _, _, _, _ => by simp only [evalSemPairs]
  | some semE :: countE? :: rest, hEx, env₁, env₂, st, hAg => by
    have hR := fun s => evalSemPairs_congr_of fn rest (fun a ha => hEx a (List.mem_cons_of_mem _ (List.mem_cons_of_mem _ ha))) env₁ env₂ s (fun v hv => hAg v (by cases countE? <;> simp [exprMentionsVarOptList, hv]))
    simp only [evalSemPairs, hEx semE List.mem_cons_self env₁ env₂ st (fun v hv => hAg v (by simp [exprMentionsVarOptList, hv]))]
    cases evalExpr fnEnv taskDone env₂ st semE with
    | error _ => simp only [bind, Except.bind]
    | ok p₁ =>
      simp only [bind, Except.bind]; rcases p₁ with ⟨_ | _ | (_ | _) | _, s₁⟩ <;> try rfl
      cases countE? with
      | none => simp only [hR s₁]
      | some ce =>
        simp only [hEx ce (List.mem_cons_of_mem _ List.mem_cons_self) env₁ env₂ s₁ (fun v hv => hAg v (by simp [exprMentionsVarOptList, hv]))]
        cases evalExpr fnEnv taskDone env₂ s₁ ce with | error _ => rfl | ok p₂ => rcases p₂ with ⟨_ | _ | _ | _, s₂⟩ <;> simp only [hR s₂]

private theorem evalWaitForArgs_congr_of :
    ∀ (es : List (Option Expr)), OptCongr fnEnv taskDone es →
    ∀ env₁ env₂ st, (∀ v, exprMentionsVarOptList v es = true → env₁ v = env₂ v) →
    evalWaitForArgs fnEnv taskDone env₁ st es = evalWaitForArgs fnEnv taskDone env₂ st es
  | [], _, _, _, _, _ | none :: _, _, _, _, _, _ => by simp only [evalWaitForArgs]
  | some e :: rest, hEx, env₁, env₂, st, hAg => by
    simp only [evalWaitForArgs, hEx e List.mem_cons_self env₁ env₂ st (fun v hv => hAg v (by simp [exprMentionsVarOptList, hv]))]
    cases evalExpr fnEnv taskDone env₂ st e with
    | error _ => simp only [bind, Except.bind]
    | ok p₁ =>
      simp only [bind, Except.bind]
      have hR := evalWaitForArgs_congr_of rest (fun a ha => hEx a (List.mem_cons_of_mem _ ha)) env₁ env₂ p₁.2 (fun v hv => hAg v (by simp [exprMentionsVarOptList, hv]))
      rcases p₁ with ⟨_ | _ | _ | tid, _⟩ <;> try rfl
      · rename_i n; cases n with | ofNat m => cases m <;> simp only [hR] | negSucc _ => rfl
      · by_cases hT : taskDone tid = true <;> simp only [hT, ↓reduceIte, hR]

private theorem evalExpr_intrinsic_congr (fn : Intrinsic) (args : List (Option Expr)) (env₁ env₂ : Env) (st : RuntimeState)
    (hOpt : ∀ v, exprMentionsVarOptList v args = true → env₁ v = env₂ v) (hEx : OptCongr fnEnv taskDone args) :
    evalExpr fnEnv taskDone env₁ st (.intrinsic fn args) = evalExpr fnEnv taskDone env₂ st (.intrinsic fn args) := by
  unfold evalExpr
  split <;> first
    | rfl
    | solve | rw [hEx _ List.mem_cons_self env₁ env₂ st (fun v hv => hOpt v (by simp [exprMentionsVarOptList, hv]))]
    | solve | rename_i sym; simp only [Env.lookupBuf, hOpt sym (by simp [exprMentionsVarOptList, exprMentionsVar])]
    | exact evalShortCircuit_congr_of fnEnv taskDone _ hEx _ env₁ env₂ st hOpt
    | solve | simp only [evalSemPairs_congr_of fnEnv taskDone _ _ hEx env₁ env₂ st hOpt]
    | solve | simp only [evalWaitForArgs_congr_of fnEnv taskDone _ hEx env₁ env₂ st hOpt]
    | solve | rename_i sym rest; simp only [Env.lookupBuf, hOpt sym (by simp [exprMentionsVarOptList, exprMentionsVar]),
        evalOptIntExprList_congr_of fnEnv taskDone rest (fun a ha => hEx a (List.mem_cons_of_mem _ ha)) env₁ env₂ st
          (fun v hv => hOpt v (by simp [exprMentionsVarOptList, hv]))]
    | (rename_i semE countE?; rw [hEx semE List.mem_cons_self env₁ env₂ st (fun v hv => hOpt v (by simp [exprMentionsVarOptList, hv]))]
       cases evalExpr fnEnv taskDone env₂ st semE with
       | error _ => rfl
       | ok p₁ =>
         simp only [bind, Except.bind]
         rcases p₁ with ⟨_ | _ | (_ | _) | _, s₁⟩ <;> first | rfl | cases countE? with
           | none => rfl
           | some ce => dsimp only; rw [hEx ce (List.mem_cons_of_mem _ List.mem_cons_self) env₁ env₂ s₁ (fun v hv => hOpt v (by simp [exprMentionsVarOptList, hv]))])

theorem evalExpr_env_congr_mentions :
    ∀ (e : Expr) (env₁ env₂ : Env) (st : RuntimeState),
      (∀ v, exprMentionsVar v e = true → env₁ v = env₂ v) →
      evalExpr fnEnv taskDone env₁ st e = evalExpr fnEnv taskDone env₂ st e
  | .var sym, _, _, _, hAg => by simp only [evalExpr, hAg sym (by simp [exprMentionsVar])]
  | .bufField sym _, _, _, _, hAg => by simp only [evalExpr, Env.lookupBuf, hAg sym (by simp [exprMentionsVar])]
  | .const _, _, _, _, _ | .constBuf _, _, _, _, _ => by simp only [evalExpr]
  | .letE lets body, env₁, env₂, st, hAg => by
    have hL := evalLetExprBindings_congr_of fnEnv taskDone lets (fun p hp => evalExpr_env_congr_mentions p.2)
      env₁ env₂ st (fun v hv => hAg v (by simp [exprMentionsVar, hv]))
      (fun v => exprMentionsVar v body = true) (fun v hv => hAg v (by simp [exprMentionsVar, hv]))
    simp only [evalExpr]
    cases h1 : evalLetExprBindings fnEnv taskDone env₁ st lets <;> cases h2 : evalLetExprBindings fnEnv taskDone env₂ st lets <;>
      simp only [h1, h2] at hL ⊢ <;> first | solve | rw [hL] | solve | cases hL | (simp only [bind, Except.bind, hL.1]; exact evalExpr_env_congr_mentions body _ _ _ (fun v hv => hL.2 v (Or.inl hv)))
  | .binOp _ a b, env₁, env₂, st, hAg => by
    simp only [evalExpr, evalExpr_env_congr_mentions a env₁ env₂ st (fun v hv => hAg v (by simp [exprMentionsVar, hv]))]
    cases evalExpr fnEnv taskDone env₂ st a with | error _ => rfl | ok p₁ => simp only [bind, Except.bind, evalExpr_env_congr_mentions b env₁ env₂ p₁.2 (fun v hv => hAg v (by simp [exprMentionsVar, hv]))]
  | .not a, env₁, env₂, st, hAg => by simp only [evalExpr, evalExpr_env_congr_mentions a env₁ env₂ st (fun v hv => hAg v (by simp [exprMentionsVar, hv]))]
  | .select c t f, env₁, env₂, st, hAg => by
    simp only [evalExpr, evalExpr_env_congr_mentions c env₁ env₂ st (fun v hv => hAg v (by simp [exprMentionsVar, hv]))]
    cases evalExpr fnEnv taskDone env₂ st c with
    | error _ => rfl
    | ok p₁ => simp only [bind, Except.bind]; split <;> exact evalExpr_env_congr_mentions _ env₁ env₂ p₁.2 (fun v hv => hAg v (by simp [exprMentionsVar, hv]))
  | .call _ args, env₁, env₂, st, hAg => by simp only [evalExpr, evalIntExprList_congr_of fnEnv taskDone args (fun a ha => evalExpr_env_congr_mentions a) env₁ env₂ st (fun v hv => hAg v (by simpa [exprMentionsVar] using hv))]
  | .intrinsic fn args, env₁, env₂, st, hAg => evalExpr_intrinsic_congr fnEnv taskDone fn args env₁ env₂ st (fun v hv => hAg v (by simpa [exprMentionsVar] using hv)) (fun a ha => evalExpr_env_congr_mentions a)
termination_by e => sizeOf e
decreasing_by
  all_goals (simp_wf; try omega)
  · have := List.sizeOf_lt_of_mem hp; cases p; simp at this ⊢; omega
  · have := List.sizeOf_lt_of_mem ha; omega
  · have := List.sizeOf_lt_of_mem ha; simp at this; omega

theorem evalLetExprBindings_env_congr_mentions :
    ∀ (lets : List (Var × Expr)) (env₁ env₂ : Env) (st : RuntimeState), (∀ v, exprMentionsVarLets v lets = true → env₁ v = env₂ v) →
      ∀ (P : Var → Prop), (∀ v, P v → env₁ v = env₂ v) →
      match evalLetExprBindings fnEnv taskDone env₁ st lets, evalLetExprBindings fnEnv taskDone env₂ st lets with
      | .ok (e1', s1'), .ok (e2', s2') => s1' = s2' ∧ ∀ v, (P v ∨ v ∈ lets.map Prod.fst) → e1' v = e2' v
      | .error e1, .error e2 => e1 = e2 | _, _ => False :=
  fun lets => evalLetExprBindings_congr_of fnEnv taskDone lets (fun p _ => evalExpr_env_congr_mentions fnEnv taskDone p.2)

theorem evalIntExprList_env_congr_mentions : ∀ (es : List Expr) (env₁ env₂ : Env) (st : RuntimeState),
    (∀ v, exprMentionsVarList v es = true → env₁ v = env₂ v) → evalIntExprList fnEnv taskDone env₁ st es = evalIntExprList fnEnv taskDone env₂ st es :=
  fun es => evalIntExprList_congr_of fnEnv taskDone es (fun e _ => evalExpr_env_congr_mentions fnEnv taskDone e)

theorem evalOptIntExprList_env_congr_mentions : ∀ (es : List (Option Expr)) (env₁ env₂ : Env) (st : RuntimeState),
    (∀ v, exprMentionsVarOptList v es = true → env₁ v = env₂ v) → evalOptIntExprList fnEnv taskDone env₁ st es = evalOptIntExprList fnEnv taskDone env₂ st es :=
  fun es => evalOptIntExprList_congr_of fnEnv taskDone es (fun e _ => evalExpr_env_congr_mentions fnEnv taskDone e)

theorem evalShortCircuit_env_congr_mentions : ∀ (es : List (Option Expr)) (isAnd : Bool) (env₁ env₂ : Env) (st : RuntimeState),
    (∀ v, exprMentionsVarOptList v es = true → env₁ v = env₂ v) → evalShortCircuit fnEnv taskDone env₁ st isAnd es = evalShortCircuit fnEnv taskDone env₂ st isAnd es :=
  fun es => evalShortCircuit_congr_of fnEnv taskDone es (fun e _ => evalExpr_env_congr_mentions fnEnv taskDone e)

theorem evalSemPairs_env_congr_mentions (fn : Intrinsic) : ∀ (es : List (Option Expr)) (env₁ env₂ : Env) (st : RuntimeState),
    (∀ v, exprMentionsVarOptList v es = true → env₁ v = env₂ v) → evalSemPairs fnEnv taskDone env₁ st fn es = evalSemPairs fnEnv taskDone env₂ st fn es :=
  fun es => evalSemPairs_congr_of fnEnv taskDone fn es (fun e _ => evalExpr_env_congr_mentions fnEnv taskDone e)

theorem evalWaitForArgs_env_congr_mentions : ∀ (es : List (Option Expr)) (env₁ env₂ : Env) (st : RuntimeState),
    (∀ v, exprMentionsVarOptList v es = true → env₁ v = env₂ v) → evalWaitForArgs fnEnv taskDone env₁ st es = evalWaitForArgs fnEnv taskDone env₂ st es :=
  fun es => evalWaitForArgs_congr_of fnEnv taskDone es (fun e _ => evalExpr_env_congr_mentions fnEnv taskDone e)

end

/-! ### Section 2: Verified Copy Lowering (`implementCopies`) -/

/-- Whether output dimension `d` of `dstX` is a pass-through (unit-stride single-dim affine or
    broadcast) dimension of `srcX` (`is_copy_dst_dim` in `slinky/builder/optimizations.cc`). -/
def isPassThroughDstDim (dstX : List Var) (srcX : List Expr) (d : Nat) : Bool :=
  match dstX[d]? with
  | none => true
  | some dv =>
    let mentioning := (srcX.zipIdx).filter fun (e, _) => exprMentionsVar dv e
    match mentioning with
    | [] => true  -- broadcast dimension
    | [(e, _)] => (extractUnitShift? dv dstX e).isSome
    | _ => false  -- diagonal / multi-use dimension

/-- Whether a `Stmt.copyStmt` has only pass-through dimensions (every `dstX[d]` is unit-stride
    affine or broadcast, and no `srcX` expression couples two distinct `dstX` variables). -/
def isPrimitiveCopyStmt (srcX : List Expr) (dstX : List Var) : Bool :=
  (List.range dstX.length).all (isPassThroughDstDim dstX srcX) &&
  srcX.all (fun e => (dstX.filter (fun v => exprMentionsVar v e)).length ≤ 1)

/- Prop-level predicate certifying that every `Stmt.copyStmt` inside `s` is canonical primitive. -/
mutual

def IsPrimitiveCopyStmt : Stmt → Prop
  | .nop | .callStmt _ _ _ _ _ | .check _ => True
  | .copyStmt _ _ srcX _ dstX _ => isPrimitiveCopyStmt srcX dstX = true
  | .letStmt _ body _ _ _ | .loop _ _ _ _ body | .allocate _ _ _ _ body
  | .makeBuffer _ _ _ _ body | .cloneBuffer _ _ body | .cropBuffer _ _ _ body
  | .cropDim _ _ _ _ body | .sliceBuffer _ _ _ body | .sliceDim _ _ _ _ body
  | .transpose _ _ _ body => IsPrimitiveCopyStmt body
  | .block stmts => IsPrimitiveCopyStmtList stmts
  | .async _ task body => IsPrimitiveCopyStmt task ∧ IsPrimitiveCopyStmt body

def IsPrimitiveCopyStmtList : List Stmt → Prop
  | [] => True
  | s :: rest => IsPrimitiveCopyStmt s ∧ IsPrimitiveCopyStmtList rest

end

/- Precondition on `Stmt.copyStmt` nodes: output dimension variables `dstX` do not shadow `src`,
   `dst`, or `pad?` (always satisfied by `Emit.lean`, since `o.dims` are disjoint from buffer syms). -/
mutual

def CopyDstVarsDisjoint : Stmt → Prop
  | .nop | .callStmt _ _ _ _ _ | .check _ => True
  | .copyStmt _ src _ dst dstX pad? =>
    ∀ dv ∈ dstX, dv ≠ src ∧ dv ≠ dst ∧ pad? ≠ some dv
  | .letStmt _ body _ _ _ | .loop _ _ _ _ body | .allocate _ _ _ _ body
  | .makeBuffer _ _ _ _ body | .cloneBuffer _ _ body | .cropBuffer _ _ _ body
  | .cropDim _ _ _ _ body | .sliceBuffer _ _ _ body | .sliceDim _ _ _ _ body
  | .transpose _ _ _ body => CopyDstVarsDisjoint body
  | .block stmts => CopyDstVarsDisjointList stmts
  | .async _ task body => CopyDstVarsDisjoint task ∧ CopyDstVarsDisjoint body

def CopyDstVarsDisjointList : List Stmt → Prop
  | [] => True
  | s :: rest => CopyDstVarsDisjoint s ∧ CopyDstVarsDisjointList rest

end

/-- Lower a single `Stmt.copyStmt` by repeatedly peeling dim `0` into `cloneBuffer` + serial
    `loop` + `sliceDim` until the remaining inner `copyStmt` satisfies `isPrimitiveCopyStmt`.
    Peeling dim `0` matches the exact iteration order of `Box.allCoords`. -/
def lowerCopyStmt (copyOp : Option CopyOpId) (src : Var) (srcX : List Expr)
    (dst : Var) (dstX : List Var) (pad? : Option Var) (nxt : Nat) : Stmt × Nat :=
  if isPrimitiveCopyStmt srcX dstX then
    (.copyStmt copyOp src srcX dst dstX pad?, nxt)
  else
    match dstX with
    | [] => (.copyStmt copyOp src srcX dst [] pad?, nxt)
    | d0 :: restX =>
      if d0 == src || d0 == dst || pad? == some d0 then
        (.copyStmt copyOp src srcX dst (d0 :: restX) pad?, nxt)
      else
        let srcTmp : Var := ⟨nxt⟩
        let dstTmp : Var := ⟨nxt + 1⟩
        let bounds0 : IntervalExpr :=
          ⟨some (.bufField dst (.min 0)), some (.bufField dst (.max 0))⟩
        match pad? with
        | none =>
          let (inner, nxt') := lowerCopyStmt copyOp srcTmp srcX dstTmp restX none (nxt + 2)
          let loopStmt := Stmt.loop d0 Stmt.loopSerial bounds0 (some (.const 1))
            (.sliceDim dstTmp dst 0 (.var d0) inner)
          (.cloneBuffer srcTmp src loopStmt, nxt')
        | some pv =>
          let padTmp : Var := ⟨nxt + 2⟩
          let padSliceTmp : Var := ⟨nxt + 3⟩
          let (inner, nxt') := lowerCopyStmt copyOp srcTmp srcX dstTmp restX (some padSliceTmp) (nxt + 4)
          let loopStmt := Stmt.loop d0 Stmt.loopSerial bounds0 (some (.const 1))
            (.sliceDim dstTmp dst 0 (.var d0)
              (.sliceDim padSliceTmp padTmp 0 (.var d0) inner))
          (.cloneBuffer srcTmp src (.cloneBuffer padTmp pv loopStmt), nxt')
termination_by dstX.length

/- Recursively lower every non-primitive `Stmt.copyStmt` in `s`, allocating fresh temporary
   view variables starting at `nxt`. -/
mutual

def implementCopiesAux : Stmt → Nat → Stmt × Nat
  | .nop, nxt => (.nop, nxt)
  | .callStmt opId ins outs scalars attrs, nxt => (.callStmt opId ins outs scalars attrs, nxt)
  | .copyStmt copyOp src srcX dst dstX pad?, nxt =>
    lowerCopyStmt copyOp src srcX dst dstX pad? nxt
  | .letStmt lets body isCl isCo maxS, nxt =>
    let (body', nxt') := implementCopiesAux body nxt
    (.letStmt lets body' isCl isCo maxS, nxt')
  | .block stmts, nxt =>
    let (stmts', nxt') := implementCopiesListAux stmts nxt
    (.block stmts', nxt')
  | .loop sym mw bounds step? body, nxt =>
    let (body', nxt') := implementCopiesAux body nxt
    (.loop sym mw bounds step? body', nxt')
  | .allocate sym storage es dims body, nxt =>
    let (body', nxt') := implementCopiesAux body nxt
    (.allocate sym storage es dims body', nxt')
  | .makeBuffer sym base? es? dims body, nxt =>
    let (body', nxt') := implementCopiesAux body nxt
    (.makeBuffer sym base? es? dims body', nxt')
  | .cloneBuffer sym src body, nxt =>
    let (body', nxt') := implementCopiesAux body nxt
    (.cloneBuffer sym src body', nxt')
  | .cropBuffer sym src bounds body, nxt =>
    let (body', nxt') := implementCopiesAux body nxt
    (.cropBuffer sym src bounds body', nxt')
  | .cropDim sym src dim bounds body, nxt =>
    let (body', nxt') := implementCopiesAux body nxt
    (.cropDim sym src dim bounds body', nxt')
  | .sliceBuffer sym src atCoords body, nxt =>
    let (body', nxt') := implementCopiesAux body nxt
    (.sliceBuffer sym src atCoords body', nxt')
  | .sliceDim sym src dim atCoord body, nxt =>
    let (body', nxt') := implementCopiesAux body nxt
    (.sliceDim sym src dim atCoord body', nxt')
  | .transpose sym src dims body, nxt =>
    let (body', nxt') := implementCopiesAux body nxt
    (.transpose sym src dims body', nxt')
  | .async sym? task body, nxt =>
    let (task', nxt₁) := implementCopiesAux task nxt
    let (body', nxt₂) := implementCopiesAux body nxt₁
    (.async sym? task' body', nxt₂)
  | .check cond, nxt => (.check cond, nxt)

def implementCopiesListAux : List Stmt → Nat → List Stmt × Nat
  | [], nxt => ([], nxt)
  | s :: rest, nxt =>
    let (s', nxt₁) := implementCopiesAux s nxt
    let (rest', nxt₂) := implementCopiesListAux rest nxt₁
    (s' :: rest', nxt₂)

end

/-- Top-level verified copy-lowering pass (`implement_copies` in `slinky/builder/optimizations.cc`). -/
def implementCopies (s : Stmt) (startVarId : Nat) : Stmt :=
  (implementCopiesAux s startVarId).1

/-! #### Proofs for `implementCopies` -/

theorem lowerCopyStmt_nxt_ge (copyOp : Option CopyOpId) (src : Var) (srcX : List Expr)
    (dst : Var) (dstX : List Var) (pad? : Option Var) (nxt : Nat) :
    nxt ≤ (lowerCopyStmt copyOp src srcX dst dstX pad? nxt).2 := by
  unfold lowerCopyStmt; split; · exact Nat.le_refl _
  split; · exact Nat.le_refl _
  rename_i d0 restX _; split; · exact Nat.le_refl _
  split
  · exact Nat.le_trans (by omega) (lowerCopyStmt_nxt_ge copyOp ⟨nxt⟩ srcX ⟨nxt + 1⟩ restX none (nxt + 2))
  · exact Nat.le_trans (by omega) (lowerCopyStmt_nxt_ge copyOp ⟨nxt⟩ srcX ⟨nxt + 1⟩ restX (some ⟨nxt + 3⟩) (nxt + 4))
termination_by dstX.length

mutual
theorem implementCopiesAux_nxt_ge : ∀ (s : Stmt) (nxt : Nat), nxt ≤ (implementCopiesAux s nxt).2
  | .nop, _ | .callStmt _ _ _ _ _, _ | .check _, _ => Nat.le_refl _
  | .copyStmt copyOp src srcX dst dstX pad?, nxt => lowerCopyStmt_nxt_ge copyOp src srcX dst dstX pad? nxt
  | .letStmt _ body _ _ _, nxt | .loop _ _ _ _ body, nxt | .allocate _ _ _ _ body, nxt
  | .makeBuffer _ _ _ _ body, nxt | .cloneBuffer _ _ body, nxt | .cropBuffer _ _ _ body, nxt
  | .cropDim _ _ _ _ body, nxt | .sliceBuffer _ _ _ body, nxt | .sliceDim _ _ _ _ body, nxt
  | .transpose _ _ _ body, nxt => implementCopiesAux_nxt_ge body nxt
  | .block stmts, nxt => implementCopiesListAux_nxt_ge stmts nxt
  | .async _ task body, nxt => Nat.le_trans (implementCopiesAux_nxt_ge task nxt) (implementCopiesAux_nxt_ge body _)

theorem implementCopiesListAux_nxt_ge : ∀ (ss : List Stmt) (nxt : Nat), nxt ≤ (implementCopiesListAux ss nxt).2
  | [], _ => Nat.le_refl _
  | s :: rest, nxt => Nat.le_trans (implementCopiesAux_nxt_ge s nxt) (implementCopiesListAux_nxt_ge rest _)
end

/-- Every buffer stored in `env` has all `coordMap` axis terms strictly below its `rank`. -/
def BufCoordMapInRange (b : BufferVal) : Prop :=
  ∀ ae ∈ b.coordMap, ∀ p ∈ ae.terms, p.1 < b.rank

def EnvCoordMapInRange (env : Env) : Prop :=
  ∀ v b, env v = some (.buf b) → BufCoordMapInRange b

theorem bufCoordMapInRange_identity (rank : Nat) :
    ∀ ae ∈ CoordMap.identity rank, ∀ p ∈ ae.terms, p.1 < rank := fun _ hae _ hp => by
  rcases List.mem_map.mp hae with ⟨_, hd, rfl⟩; simp only [AxisExpr.var, List.mem_singleton] at hp; subst hp; exact List.mem_range.mp hd

theorem bufCoordMapInRange_ofConst (cb : ConstBuffer) : BufCoordMapInRange (BufferVal.ofConst cb) := bufCoordMapInRange_identity cb.dims.length
theorem bufCoordMapInRange_alloc (h : Heap) (dims : List DimVal) (es : Int) (st : MemoryType) : BufCoordMapInRange (h.alloc dims es st).2.1 := bufCoordMapInRange_identity dims.length
theorem bufCoordMapInRange_cropDim {b : BufferVal} (hb : BufCoordMapInRange b) (d : Nat) (lo hi : Int) : BufCoordMapInRange (b.cropDim d lo hi) := fun ae hae p hp => by
  rw [BufferVal.cropDim_rank, BufferVal.cropDim_coordMap] at *; exact hb ae hae p hp

private theorem foldl_preserves {α β : Type _} (P : α → Prop) (f : α → β → α) :
    ∀ (xs : List β) (a : α), P a → (∀ b ∈ xs, ∀ s, P s → P (f s b)) → P (xs.foldl f a)
  | [], _, ha, _ => ha
  | x :: xs, a, ha, hf => foldl_preserves P f xs (f a x) (hf x List.mem_cons_self a ha) (fun b hb => hf b (List.mem_cons_of_mem _ hb))

theorem bufCoordMapInRange_cropBuffer {b : BufferVal} (hb : BufCoordMapInRange b) (bounds : List (Option Int × Option Int)) :
    BufCoordMapInRange (b.cropBuffer bounds) :=
  foldl_preserves BufCoordMapInRange _ bounds.zipIdx b hb fun ⟨⟨_, _⟩, d⟩ _ _ h => by dsimp only; split; exact bufCoordMapInRange_cropDim h d _ _; exact h

theorem bufCoordMapInRange_sliceDim {b : BufferVal} (hb : BufCoordMapInRange b) (d : Nat) (atVal : Int) :
    BufCoordMapInRange (b.sliceDim d atVal) := by
  unfold BufferVal.sliceDim; split
  · rename_i hd; intro _ hae p hp; rcases List.mem_map.mp hae with ⟨ae0, hae0, rfl⟩
    have hLt := foldl_preserves (fun acc : AxisExpr => ∀ q ∈ acc.terms, q.1 < b.dims.length - 1) _ ae0.terms ⟨ae0.offset, []⟩ (by simp)
      (fun ⟨k, s⟩ hMem _ hAcc => by
        have hkLt : k < b.dims.length := hb ae0 hae0 (k, s) hMem
        dsimp only; split
        · exact hAcc
        · split <;> (intro x hx; rcases List.mem_append.mp hx with h1 | h2 <;> [exact hAcc x h1; (simp only [List.mem_singleton] at h2; subst h2; dsimp only; simp_bool at *; omega)])) p hp
    show p.1 < (b.dims.eraseIdx d).length; rw [List.length_eraseIdx_of_lt hd]; exact hLt
  · exact hb

theorem bufCoordMapInRange_sliceBuffer {b : BufferVal} (hb : BufCoordMapInRange b) (atCoords : List (Option Int)) :
    BufCoordMapInRange (b.sliceBuffer atCoords) :=
  foldl_preserves BufCoordMapInRange _ atCoords.zipIdx.reverse b hb fun ⟨at?, d⟩ _ _ h => by cases at? with | none => exact h | some v => exact bufCoordMapInRange_sliceDim h d v

theorem bufCoordMapInRange_transpose (b : BufferVal) (perm : List (Option Nat)) : BufCoordMapInRange (b.transpose perm) := by
  unfold BufferVal.transpose; intro _ hae p hp; rcases List.mem_map.mp hae with ⟨ae0, _, rfl⟩
  let finalDims := dropTrailingBroadcasts (perm.map fun p => match p with | some idx => b.dim idx | none => DimVal.broadcast)
  exact foldl_preserves (fun acc : AxisExpr => ∀ q ∈ acc.terms, q.1 < finalDims.length) _ ae0.terms ⟨ae0.offset, []⟩ (by simp) (fun ⟨_, _⟩ _ _ hAcc => by
    dsimp only; split; exact hAcc
    intro x hx; rcases List.mem_append.mp hx with h1 | h2; exact hAcc x h1
    obtain ⟨⟨_, newIdx⟩, hMemZip, hF⟩ := List.mem_filterMap.mp h2
    split at hF; · simp only [Option.some.injEq] at hF; subst x; obtain ⟨i, hi, hgi⟩ := List.getElem_of_mem hMemZip
                   rw [List.getElem_zipIdx, Prod.mk.injEq] at hgi; simp only [List.length_zipIdx, List.length_take, Nat.lt_min] at hi
                   exact (by simpa using hgi.2.symm : newIdx = i) ▸ hi.1
    cases hF) p hp

theorem bufCoordMapInRange_makeBuffer {baseVal? : Option RuntimeVal} {es : Int} {dims : List DimVal} {buf : BufferVal}
    (h : buildMakeBufferVal baseVal? es dims = .ok buf) : BufCoordMapInRange buf := by
  unfold buildMakeBufferVal at h
  split at h <;> first
    | (simp only [Except.ok.injEq] at h; subst buf; exact bufCoordMapInRange_identity _)
    | (cases h; done)
    | (simp only [Except.ok.injEq] at h; subst buf; intro _ hae _ hp; rcases List.mem_map.mp hae with ⟨⟨_, d⟩, _, rfl⟩
       by_cases hd : d < (dropTrailingBroadcasts dims).length
       · simp only [hd, ↓reduceIte] at hp; split at hp; simp [AxisExpr.const] at hp
         split at hp <;> (simp only [AxisExpr.var, List.mem_singleton] at hp; subst hp; exact hd)
       · simp [hd, AxisExpr.const] at hp)

theorem envCoordMapInRange_set_nonBuf {env : Env} (h : EnvCoordMapInRange env) (v : Var) {rv : RuntimeVal} (hNotBuf : ∀ b, rv ≠ .buf b) :
    EnvCoordMapInRange (env.set v rv) := fun w b hw => by
  by_cases hvw : w = v <;> [(subst hvw; simp [Env.set_same] at hw; exact absurd hw (hNotBuf b)); (rw [Env.set_ne _ _ hvw] at hw; exact h w b hw)]
theorem envCoordMapInRange_set_buf {env : Env} (h : EnvCoordMapInRange env) (v : Var) {b : BufferVal} (hb : BufCoordMapInRange b) :
    EnvCoordMapInRange (env.set v (.buf b)) := fun w b' hw => by
  by_cases hvw : w = v <;> [(subst hvw; simp [Env.set_same] at hw; subst hw; exact hb); (rw [Env.set_ne _ _ hvw] at hw; exact h w b' hw)]
theorem envCoordMapInRange_restrict {env : Env} (h : EnvCoordMapInRange env) (vars : List Var) : EnvCoordMapInRange (env.restrict vars) := fun w b hw => by
  unfold Env.restrict at hw; split at hw; exact h w b hw; cases hw
theorem envCoordMapInRange_lookupBuf {env : Env} (h : EnvCoordMapInRange env) {v : Var} {b : BufferVal} (hL : env.lookupBuf v = some b) :
    BufCoordMapInRange b := h v b (env_lookupBuf_eq_some_iff.mp hL)

section
variable (fnEnv : PureExprEnv) (taskDone : TaskId → Bool)

theorem evalShortCircuit_returns_int : ∀ (es : List (Option Expr)) (isAnd : Bool) (env : Env) (st : RuntimeState) (rv : RuntimeVal) (st' : RuntimeState),
    evalShortCircuit fnEnv taskDone env st isAnd es = .ok (rv, st') → ∃ n : Int, rv = .int n
  | [], _, _, _, _, _, hEv => by simp [evalShortCircuit] at hEv; exact ⟨_, hEv.1.symm⟩
  | none :: _, _, _, _, _, _, hEv => by simp [evalShortCircuit] at hEv
  | some _ :: rest, isAnd, env, _, rv, st', hEv => by
    simp only [evalShortCircuit] at hEv; peel_monad at hEv; rcases hEv with ⟨⟨_, s⟩, _, hEv⟩
    split at hEv; · peel_monad at hEv; exact ⟨0, hEv.1.symm⟩
    split at hEv; · peel_monad at hEv; exact ⟨1, hEv.1.symm⟩
    exact evalShortCircuit_returns_int rest isAnd env s rv st' hEv

private theorem evalBinOp_ne_buf (op : BinOp) (a b : RuntimeVal) (bv : BufferVal) : evalBinOp op a b ≠ .ok (.buf bv) := by
  intro h; unfold evalBinOp at h; split at h <;> simp at h

private theorem evalExpr_intrinsic_ne_buf (fn : Intrinsic) (args : List (Option Expr)) (env : Env) (st st' : RuntimeState) (b : BufferVal) :
    evalExpr fnEnv taskDone env st (.intrinsic fn args) ≠ .ok (.buf b, st') := by
  intro hEv; unfold evalExpr at hEv
  split at hEv <;> first
    | (obtain ⟨_, hc⟩ := evalShortCircuit_returns_int fnEnv taskDone _ _ env st _ _ hEv; cases hc)
    | repeat (first | (solve | simp only [Except.ok.injEq, Prod.mk.injEq, reduceCtorEq, false_and] at hEv) | (peel_monad at hEv; rcases hEv with ⟨_, _, hEv⟩) | split at hEv)

private theorem evalLetExprBindings_preserves_of :
    ∀ (lets : List (Var × Expr)),
      (∀ p ∈ lets, ∀ env st st' rv, EnvCoordMapInRange env → evalExpr fnEnv taskDone env st p.2 = .ok (rv, st') → ∀ b, rv = .buf b → BufCoordMapInRange b) →
      ∀ env st env' st', EnvCoordMapInRange env → evalLetExprBindings fnEnv taskDone env st lets = .ok (env', st') → EnvCoordMapInRange env'
  | [], _, _, _, _, _, hEnv, hEv => by simp only [evalLetExprBindings, Except.ok.injEq, Prod.mk.injEq] at hEv; exact hEv.1 ▸ hEnv
  | (v, e) :: rest, hEx, env, st, env', st', hEnv, hEv => by
    simp only [evalLetExprBindings] at hEv; peel_monad at hEv; rcases hEv with ⟨⟨rv, s⟩, he, hEv⟩
    have hEnv1 : EnvCoordMapInRange (env.set v rv) := by
      cases rv with | buf b => exact envCoordMapInRange_set_buf hEnv v (hEx (v, e) List.mem_cons_self env st s (.buf b) hEnv he b rfl) | _ => exact envCoordMapInRange_set_nonBuf hEnv v (fun _ hc => by cases hc)
    exact evalLetExprBindings_preserves_of rest (fun p hp => hEx p (List.mem_cons_of_mem _ hp)) _ s env' st' hEnv1 hEv

theorem evalExpr_preserves_bufCoordMapInRange :
    ∀ (e : Expr) (env : Env) (st st' : RuntimeState) (rv : RuntimeVal),
      EnvCoordMapInRange env → evalExpr fnEnv taskDone env st e = .ok (rv, st') → ∀ b, rv = .buf b → BufCoordMapInRange b
  | .var sym, env, _, _, _, hEnv, hEv, b, hEq => by
    subst hEq; simp only [evalExpr] at hEv; cases hv : env sym with | none => simp [hv] at hEv | some _ => simp only [hv, Except.ok.injEq, Prod.mk.injEq] at hEv; exact hEnv sym b (hEv.1 ▸ hv)
  | .constBuf cb, _, _, _, _, _, hEv, _, hEq => by subst hEq; simp only [evalExpr, Except.ok.injEq, Prod.mk.injEq, RuntimeVal.buf.injEq] at hEv; exact hEv.1 ▸ bufCoordMapInRange_ofConst cb
  | .letE lets body, env, st, st', rv, hEnv, hEv, b, hEq => by
    simp only [evalExpr] at hEv; peel_monad at hEv; rcases hEv with ⟨⟨e1, s1⟩, hL, hEv⟩
    exact evalExpr_preserves_bufCoordMapInRange body e1 s1 st' rv (evalLetExprBindings_preserves_of fnEnv taskDone lets (fun p hp => evalExpr_preserves_bufCoordMapInRange p.2) env st e1 s1 hEnv hL) hEv b hEq
  | .select _ t f, env, _, st', rv, hEnv, hEv, b, hEq => by
    simp only [evalExpr] at hEv; peel_monad at hEv; rcases hEv with ⟨⟨_, s1⟩, _, hEv⟩
    split at hEv <;> exact evalExpr_preserves_bufCoordMapInRange _ env s1 st' rv hEnv hEv b hEq
  | .bufField _ _, _, _, _, _, _, hEv, _, hEq => by subst hEq; simp only [evalExpr] at hEv; split at hEv <;> simp at hEv
  | .const _, _, _, _, _, _, hEv, _, hEq => by subst hEq; simp [evalExpr] at hEv
  | .binOp op _ _, _, _, _, _, _, hEv, b, hEq => by subst hEq; simp only [evalExpr] at hEv; peel_monad at hEv; rcases hEv with ⟨⟨v1, _⟩, _, ⟨v2, _⟩, _, _, hOp, hEq, _⟩; exact absurd (hEq ▸ hOp) (evalBinOp_ne_buf op v1 v2 b)
  | .not _, _, _, _, _, _, hEv, _, hEq => by subst hEq; simp only [evalExpr] at hEv; peel_monad at hEv; rcases hEv with ⟨_, _, hEv, _⟩; cases hEv
  | .call _ _, _, _, _, _, _, hEv, _, hEq => by subst hEq; simp only [evalExpr] at hEv; peel_monad at hEv; rcases hEv with ⟨_, _, hEv⟩; split at hEv <;> simp at hEv
  | .intrinsic fn args, env, st, st', _, _, hEv, b, hEq => by subst hEq; exact absurd hEv (evalExpr_intrinsic_ne_buf fnEnv taskDone fn args env st st' b)
termination_by e => sizeOf e
decreasing_by
  all_goals (simp_wf; try omega)
  have := List.sizeOf_lt_of_mem hp; cases p; simp at this ⊢; omega

theorem evalLetExprBindings_preserves_envCoordMapInRange :
    ∀ (lets : List (Var × Expr)) (env : Env) (st : RuntimeState) (env' : Env) (st' : RuntimeState),
      EnvCoordMapInRange env → evalLetExprBindings fnEnv taskDone env st lets = .ok (env', st') → EnvCoordMapInRange env' :=
  fun lets => evalLetExprBindings_preserves_of fnEnv taskDone lets (fun p _ => evalExpr_preserves_bufCoordMapInRange fnEnv taskDone p.2)

end

/-! #### Exact Dim-0 Slicing & `execCopyStmt` Peeling Lemmas -/

theorem axisExpr_sliceDim0_eval (ae : AxisExpr) (x : Int) (xs : Coord) : (ae.sliceDim 0 x).eval xs = ae.eval (x :: xs) := by
  unfold AxisExpr.sliceDim AxisExpr.eval
  have hFoldAdd : ∀ (l : List (Nat × Int)) (f : Nat × Int → Int) (z : Int), l.foldl (fun a p => a + f p) z = z + l.foldl (fun a p => a + f p) 0 := by
    intro l f; induction l with | nil => intro _; simp | cons hd tl ih => intro z; simp only [List.foldl_cons, Int.zero_add]; rw [ih (z + f hd), ih (f hd), Int.add_assoc]
  suffices ∀ (ts : List (Nat × Int)) (acc : AxisExpr),
      let r := ts.foldl (fun acc (k, s) => if k == 0 then { acc with offset := acc.offset + s * x } else if k > 0 then { acc with terms := acc.terms ++ [(k - 1, s)] } else { acc with terms := acc.terms ++ [(k, s)] }) acc
      r.offset + r.terms.foldl (fun a (d, s) => a + s * xs.getD d 0) 0 =
        acc.offset + acc.terms.foldl (fun a (d, s) => a + s * xs.getD d 0) 0 + ts.foldl (fun a (d, s) => a + s * (x :: xs).getD d 0) 0 by
    simpa [Int.add_assoc] using this ae.terms ⟨ae.offset, []⟩
  intro ts; induction ts with
  | nil => intro _; simp
  | cons hd tl ih =>
    intro acc; rcases hd with ⟨k, s⟩; simp only [List.foldl_cons]; rw [ih]
    cases k with
    | zero =>
      simp only [beq_self_eq_true, ↓reduceIte, List.getD_eq_getElem?_getD, List.getElem?_cons_zero, Option.getD_some, Int.zero_add]
      rw [hFoldAdd tl (fun p => p.2 * (x :: xs)[p.1]?.getD 0) (s * x)]; omega
    | succ k' =>
      simp only [beq_false_of_ne (Nat.succ_ne_zero k'), Bool.false_eq_true, ↓reduceIte, Nat.succ_pos k', Nat.add_sub_cancel,
        List.foldl_append, List.foldl_cons, List.foldl_nil, List.getD_eq_getElem?_getD, List.getElem?_cons_succ, Int.zero_add]
      rw [hFoldAdd tl (fun p => p.2 * (x :: xs)[p.1]?.getD 0) (s * xs[k']?.getD 0)]; omega

theorem sliceDim0_toAllocCoord {b : BufferVal} (hRange : BufCoordMapInRange b) (x : Int) (xs : Coord) :
    (b.sliceDim 0 x).toAllocCoord xs = b.toAllocCoord (x :: xs) := by
  unfold BufferVal.sliceDim BufferVal.toAllocCoord; split
  · simp only [CoordMap.eval, CoordMap.sliceDim, List.map_map]; exact List.map_congr_left fun ae _ => axisExpr_sliceDim0_eval ae x xs
  · rename_i hNotLt; have hRank0 : b.rank = 0 := by unfold BufferVal.rank; omega
    refine List.map_congr_left fun ae hae => ?_
    have hNil : ae.terms = [] := by cases ht : ae.terms with | nil => rfl | cons p _ => have := hRange ae hae p (by rw [ht]; exact List.mem_cons_self); omega
    simp [AxisExpr.eval, hNil]

theorem sliceDim0_containsCoord_and_backing {b : BufferVal} (x : Int) (xs : Coord) :
    (!(b.sliceDim 0 x).isNull && (b.sliceDim 0 x).containsCoord xs) = (!b.isNull && b.containsCoord (x :: xs)) := by
  unfold BufferVal.sliceDim BufferVal.isNull BufferVal.containsCoord
  cases hDims : b.dims with
  | nil => simp [hDims]
  | cons d0 rest =>
    simp only [List.length_cons, Nat.zero_lt_succ, ↓reduceDIte, List.getElem_cons_zero, List.eraseIdx_cons_zero]
    have hTail : ∀ (k : Nat) (ds : List DimVal), (ds.zipIdx (k + 1)).all (fun p => p.1.contains ((x :: xs)[p.2]?.getD 0)) = (ds.zipIdx k).all (fun p => p.1.contains (xs[p.2]?.getD 0)) := by
      intro k ds; induction ds generalizing k with | nil => rfl | cons _ _ ih => simp only [List.zipIdx_cons, List.all_cons, List.getElem?_cons_succ, ih (k + 1)]
    have hZ : ((d0 :: rest).zipIdx).all (fun p => p.1.contains ((x :: xs).getD p.2 0)) = (d0.contains x && (rest.zipIdx).all (fun p => p.1.contains (xs.getD p.2 0))) := by
      simp only [List.zipIdx_cons, List.all_cons, List.getD_eq_getElem?_getD, List.getElem?_cons_zero, Option.getD_some, Nat.zero_add]; exact congrArg (d0.contains x && ·) (hTail 0 rest)
    rw [hZ]; by_cases hC0 : d0.contains x = true <;> simp [hC0, BufBacking.isNone]

private theorem sliceDim0_access_cases {b : BufferVal} (hRange : BufCoordMapInRange b) (x : Int) (xs : Coord) :
    ((b.sliceDim 0 x).containsCoord xs = true ∧ b.containsCoord (x :: xs) = true ∧ (b.sliceDim 0 x).backing = b.backing ∧ (b.sliceDim 0 x).toAllocCoord xs = b.toAllocCoord (x :: xs)) ∨
    (((b.sliceDim 0 x).containsCoord xs = false ∨ (b.sliceDim 0 x).backing = .none) ∧ (b.containsCoord (x :: xs) = false ∨ b.backing = .none)) := by
  have hCB := sliceDim0_containsCoord_and_backing (b := b) x xs
  by_cases hOk : (!b.isNull && b.containsCoord (x :: xs)) = true
  · rw [hOk] at hCB; simp_bool at hOk hCB; refine Or.inl ⟨hCB.2, hOk.2, ?_, sliceDim0_toAllocCoord hRange x xs⟩
    have hN := hCB.1; unfold BufferVal.isNull at hN; unfold BufferVal.sliceDim at hN ⊢
    split; · by_cases hC0 : b.dims[0].contains x = true <;> [simp [hC0]; (exfalso; simp [*, BufBacking.isNone] at hN)]
    · rfl
  · rw [Bool.not_eq_true] at hOk; rw [hOk] at hCB
    have hInv : ∀ (b' : BufferVal) (c : Coord), (!b'.isNull && b'.containsCoord c) = false → b'.containsCoord c = false ∨ b'.backing = .none := fun b' c hF => by
      simp_bool at hF; rcases hF with hN | hC
      · right; unfold BufferVal.isNull BufBacking.isNone at hN; cases hb : b'.backing <;> simp [hb] at hN ⊢
      · exact Or.inl hC
    exact Or.inr ⟨hInv _ _ hCB, hInv _ _ hOk⟩

theorem sliceDim0_readBuf (h : Heap) {b : BufferVal} (hRange : BufCoordMapInRange b) (x : Int) (xs : Coord) :
    h.readBuf (b.sliceDim 0 x) xs = h.readBuf b (x :: xs) := by
  rcases sliceDim0_access_cases hRange x xs with ⟨h1, h2, h3, h4⟩ | ⟨h1, h2⟩
  · simp [Heap.readBuf, h1, h2, h3, h4]
  · rcases h1 with h1 | h1 <;> rcases h2 with h2 | h2 <;> simp [Heap.readBuf, h1, h2]
theorem sliceDim0_writeBuf (h : Heap) {b : BufferVal} (hRange : BufCoordMapInRange b) (x : Int) (xs : Coord) (v : Val) :
    h.writeBuf (b.sliceDim 0 x) xs v = h.writeBuf b (x :: xs) v := by
  rcases sliceDim0_access_cases hRange x xs with ⟨h1, h2, h3, h4⟩ | ⟨h1, h2⟩
  · simp [Heap.writeBuf, h1, h2, h3, h4]
  · rcases h1 with h1 | h1 <;> rcases h2 with h2 | h2 <;> simp [Heap.writeBuf, h1, h2]

private theorem bindOutputCoords_zipIdx_shift (c₁ c₂ : Coord) (h : ∀ i, c₁[i + 1]?.getD 0 = c₂[i]?.getD 0) :
    ∀ (k : Nat) (vs : List Var) (e : Env),
      (vs.zipIdx (k + 1)).foldl (fun acc (v, i) => acc.set v (.int (c₁[i]?.getD 0))) e =
      (vs.zipIdx k).foldl (fun acc (v, i) => acc.set v (.int (c₂[i]?.getD 0))) e
  | _, [], _ => rfl
  | k, _ :: vr, _ => by simp only [List.zipIdx_cons, List.foldl_cons, h k]; exact bindOutputCoords_zipIdx_shift c₁ c₂ h (k + 1) vr _

theorem bindOutputCoords_cons_cons (env : Env) (d0 : Var) (restX : List Var) (x : Int) (xs : Coord) :
    bindOutputCoords env (d0 :: restX) (x :: xs) = bindOutputCoords (env.set d0 (.int x)) restX xs := by
  unfold bindOutputCoords; simp only [List.zipIdx_cons, List.foldl_cons, List.getD_eq_getElem?_getD, List.getElem?_cons_zero, Option.getD_some, Nat.zero_add]
  exact bindOutputCoords_zipIdx_shift (x :: xs) xs (fun _ => rfl) 0 restX _
theorem bindOutputCoords_cons_nil (env : Env) (d0 : Var) (restX : List Var) :
    bindOutputCoords env (d0 :: restX) [] = bindOutputCoords (env.set d0 (.int 0)) restX [] := by
  unfold bindOutputCoords; simp only [List.zipIdx_cons, List.foldl_cons, List.getD_eq_getElem?_getD, List.getElem?_nil, Option.getD_none, Nat.zero_add]
  exact bindOutputCoords_zipIdx_shift [] [] (fun _ => rfl) 0 restX _

theorem loopIters_step1_eq_elements (iv : Interval) : loopIters iv 1 = some iv.elements := by
  unfold loopIters Interval.elements; simp only [beq_iff_eq, Int.one_ne_zero, ↓reduceIte, Int.zero_lt_one, Int.ediv_one, Int.mul_one]; by_cases hle : iv.min ≤ iv.max <;> simp [hle]

theorem foldlM_flatMap_except {α β σ ε : Type} (g : σ → β → Except ε σ) (f : α → List β) :
    ∀ (xs : List α) (s : σ), (xs.flatMap f).foldlM g s = xs.foldlM (fun cur a => (f a).foldlM g cur) s
  | [], _ => rfl
  | a :: rest, s => by simp only [List.flatMap_cons, List.foldlM_append, List.foldlM_cons, bind, Except.bind]; cases (f a).foldlM g s with | error _ => rfl | ok s1 => exact foldlM_flatMap_except g f rest s1
theorem foldlM_map_except {α β σ ε : Type} (g : σ → β → Except ε σ) (f : α → β) :
    ∀ (xs : List α) (s : σ), (xs.map f).foldlM g s = xs.foldlM (fun cur a => g cur (f a)) s
  | [], _ => rfl
  | a :: rest, s => by simp only [List.map_cons, List.foldlM_cons, bind, Except.bind]; cases g s (f a) with | error _ => rfl | ok s1 => exact foldlM_map_except g f rest s1
theorem foldlM_congr_except {α σ ε : Type} {f g : σ → α → Except ε σ} :
    ∀ (xs : List α) (s : σ), (∀ a ∈ xs, ∀ cur, f cur a = g cur a) → xs.foldlM f s = xs.foldlM g s
  | [], _, _ => rfl
  | a :: rest, s, hEq => by simp only [List.foldlM_cons, bind, Except.bind, hEq a List.mem_cons_self s]; cases g s a with | error _ => rfl | ok s1 => exact foldlM_congr_except rest s1 (fun b hb => hEq b (List.mem_cons_of_mem _ hb))
private theorem foldlM_eq_ok_self {α σ ε : Type} {f : σ → α → Except ε σ} :
    ∀ (xs : List α) (s : σ), (∀ a ∈ xs, f s a = .ok s) → xs.foldlM f s = .ok s
  | [], _, _ => rfl
  | a :: rest, s, h => by simp only [List.foldlM_cons, bind, Except.bind, h a List.mem_cons_self]; exact foldlM_eq_ok_self rest s (fun b hb => h b (List.mem_cons_of_mem _ hb))

theorem evalLoopIters_of_step {rtEnv : RuntimeOpEnv} {env : Env} {sym : Var} {body : Stmt}
    {stepF : RuntimeState → Int → Except EvalError RuntimeState}
    (hBody : ∀ (i : Int) (curSt : RuntimeState) (out : EvalOutcome),
      EvalStmt rtEnv (env.set sym (.int i)) curSt body out ↔ ∃ nextSt, stepF curSt i = .ok nextSt ∧ out = .ok nextSt) :
    ∀ (iters : List Int) (st : RuntimeState) (out : EvalOutcome),
      EvalLoopIters rtEnv env st sym body iters out ↔ ∃ st', iters.foldlM stepF st = .ok st' ∧ out = .ok st'
  | [], st, out => ⟨fun | .nil .. => ⟨st, rfl, rfl⟩, fun ⟨_, hF, hO⟩ => by simp only [List.foldlM_nil] at hF; peel_monad at hF; subst hF; subst hO; exact .nil ..⟩
  | i :: rest, st, out => by
    constructor
    · intro h; cases h with
      | cons_ok h1 h2 =>
        obtain ⟨st1, hS, hEq⟩ := (hBody i st _).mp h1; injection hEq with hSt; rw [hSt] at h2
        obtain ⟨st', hF, hO⟩ := (evalLoopIters_of_step hBody rest st1 out).mp h2
        exact ⟨st', by simp [List.foldlM_cons, bind, Except.bind, hS, hF], hO⟩
      | cons_fail h1 => obtain ⟨_, _, hEq⟩ := (hBody i st _).mp h1; cases hEq
    · rintro ⟨st', hF, rfl⟩; simp only [List.foldlM_cons] at hF; peel_monad at hF; rcases hF with ⟨st1, hS, hF⟩
      exact .cons_ok ((hBody i st _).mpr ⟨st1, hS, rfl⟩) ((evalLoopIters_of_step hBody rest st1 _).mpr ⟨st', hF, rfl⟩)

/-- Single coordinate step of `execCopyStmt`, factored out for clean congruence and dim-0 peeling proofs. -/
def copyCoordStep (fnEnv : PureExprEnv) (taskDone : TaskId → Bool)
    (env : Env) (src : BufferVal) (srcX : List Expr)
    (dst : BufferVal) (dstX : List Var) (pad? : Option BufferVal)
    (curSt : RuntimeState) (c : Coord) : Except EvalError RuntimeState := do
  let envC := bindOutputCoords env dstX c
  let (cSrc, st₁) ← evalIntExprList fnEnv taskDone envC curSt srcX
  if !src.isNull && src.containsCoord cSrc then
    match st₁.heap.readBuf src cSrc with
    | some v =>
      match st₁.heap.writeBuf dst c v with
      | some h' => .ok { st₁ with heap := h' }
      | none => .error .outOfBounds
    | none => .error .outOfBounds
  else
    match pad? with
    | some padBuf =>
      if !padBuf.isNull && padBuf.containsCoord c then
        match st₁.heap.readBuf padBuf c with
        | some v =>
          match st₁.heap.writeBuf dst c v with
          | some h' => .ok { st₁ with heap := h' }
          | none => .error .outOfBounds
        | none => .error .outOfBounds
      else .error .outOfBounds
    | none => .ok st₁

theorem execCopyStmt_eq_copyCoordStep (fnEnv : PureExprEnv) (taskDone : TaskId → Bool)
    (env : Env) (st : RuntimeState) (src : BufferVal) (srcX : List Expr) (dst : BufferVal)
    (dstX : List Var) (pad? : Option BufferVal) :
    execCopyStmt fnEnv taskDone env st src srcX dst dstX pad? =
      if dst.isEmpty || dst.isNull then .ok st
      else (Box.allCoords dst.domain).foldlM (copyCoordStep fnEnv taskDone env src srcX dst dstX pad?) st := rfl

theorem bindOutputCoords_env_congr {env₁ env₂ : Env} {dstX : List Var} {c : Coord} {v : Var} (h : env₁ v = env₂ v) :
    bindOutputCoords env₁ dstX c v = bindOutputCoords env₂ dstX c v := by
  unfold bindOutputCoords
  suffices ∀ (ps : List (Var × Nat)) (e1 e2 : Env), e1 v = e2 v → ps.foldl (fun acc (w, i) => acc.set w (.int (c.getD i 0))) e1 v = ps.foldl (fun acc (w, i) => acc.set w (.int (c.getD i 0))) e2 v from this dstX.zipIdx env₁ env₂ h
  intro ps; induction ps with
  | nil => intro _ _ h0; exact h0
  | cons hd _ ih => intro _ _ h0; rcases hd with ⟨w, _⟩; simp only [List.foldl_cons]; exact ih _ _ (by by_cases hvw : v = w <;> [(subst hvw; simp [Env.set_same]); (rw [Env.set_ne _ _ hvw, Env.set_ne _ _ hvw]; exact h0)])

theorem execCopyStmt_env_congr (fnEnv : PureExprEnv) (taskDone : TaskId → Bool)
    {env₁ env₂ : Env} (st : RuntimeState) (src : BufferVal) (srcX : List Expr) (dst : BufferVal)
    (dstX : List Var) (pad? : Option BufferVal) (hAg : ∀ v, exprMentionsVarList v srcX = true → env₁ v = env₂ v) :
    execCopyStmt fnEnv taskDone env₁ st src srcX dst dstX pad? = execCopyStmt fnEnv taskDone env₂ st src srcX dst dstX pad? := by
  simp only [execCopyStmt_eq_copyCoordStep]; split; rfl
  refine foldlM_congr_except _ st fun c _ curSt => ?_
  unfold copyCoordStep; dsimp only; rw [evalIntExprList_env_congr_mentions fnEnv taskDone srcX _ _ curSt (fun v hv => bindOutputCoords_env_congr (hAg v hv))]

private theorem getD_singleton_zero (d : Nat) : ([0] : Coord).getD d 0 = ([] : Coord).getD d 0 := by cases d <;> rfl
private theorem containsCoord_singleton_zero (b : BufferVal) : b.containsCoord [0] = b.containsCoord [] := by simp only [BufferVal.containsCoord, getD_singleton_zero]
private theorem toAllocCoord_singleton_zero (b : BufferVal) : b.toAllocCoord [0] = b.toAllocCoord [] := by simp only [BufferVal.toAllocCoord, CoordMap.eval, AxisExpr.eval, getD_singleton_zero]

theorem copyCoordStep_sliceDim0 (fnEnv : PureExprEnv) (taskDone : TaskId → Bool)
    {env envLoop : Env} {srcBuf dstBuf : BufferVal} {srcX : List Expr}
    {d0 : Var} {restX : List Var} {padBuf? : Option BufferVal}
    (hDstR : BufCoordMapInRange dstBuf) (hPadR : ∀ pb, padBuf? = some pb → BufCoordMapInRange pb)
    (hEnvLoop : ∀ v, exprMentionsVarList v srcX = true → envLoop v = env v)
    (x : Int) (xs : Coord) (curSt : RuntimeState) (hRank0 : dstBuf.dims = [] → x = 0 ∧ xs = []) :
    copyCoordStep fnEnv taskDone (envLoop.set d0 (.int x))
      srcBuf srcX (dstBuf.sliceDim 0 x) restX (padBuf?.map (fun pb => pb.sliceDim 0 x)) curSt xs =
    copyCoordStep fnEnv taskDone env
      srcBuf srcX dstBuf (d0 :: restX) padBuf? curSt (if dstBuf.dims.isEmpty then [] else x :: xs) := by
  unfold copyCoordStep; dsimp only
  have hCoord : ∀ {α : Type} (f : Coord → α), f [0] = f [] → f (x :: xs) = f (if dstBuf.dims.isEmpty then [] else x :: xs) := fun f hf => by
    cases hD : dstBuf.dims with | cons _ _ => rfl | nil => obtain ⟨rfl, rfl⟩ := hRank0 hD; exact hf
  have hSetEq : ∀ v, exprMentionsVarList v srcX = true → (envLoop.set d0 (.int x)) v = (env.set d0 (.int x)) v := fun v hv => by
    by_cases hvd : v = d0 <;> [(subst hvd; simp [Env.set_same]); (rw [Env.set_ne _ _ hvd, Env.set_ne _ _ hvd]; exact hEnvLoop v hv)]
  have hEnvC : ∀ v, exprMentionsVarList v srcX = true → bindOutputCoords (envLoop.set d0 (.int x)) restX xs v =
      bindOutputCoords env (d0 :: restX) (if dstBuf.dims.isEmpty then [] else x :: xs) v := fun v hv => by
    cases hD : dstBuf.dims with
    | nil => obtain ⟨rfl, rfl⟩ := hRank0 hD; simpa [bindOutputCoords_cons_nil] using bindOutputCoords_env_congr (hSetEq v hv)
    | cons _ _ => simpa [bindOutputCoords_cons_cons] using bindOutputCoords_env_congr (hSetEq v hv)
  rw [evalIntExprList_env_congr_mentions fnEnv taskDone srcX _ _ curSt hEnvC]
  cases evalIntExprList fnEnv taskDone _ curSt srcX with
  | error _ => simp only [bind, Except.bind]
  | ok p₁ =>
    simp only [bind, Except.bind]
    have hWriteEq : ∀ v, p₁.2.heap.writeBuf (dstBuf.sliceDim 0 x) xs v = p₁.2.heap.writeBuf dstBuf (if dstBuf.dims.isEmpty then [] else x :: xs) v := fun v =>
      (sliceDim0_writeBuf p₁.2.heap hDstR x xs v).trans (hCoord (fun c => p₁.2.heap.writeBuf dstBuf c v) (by simp only [Heap.writeBuf, containsCoord_singleton_zero, toAllocCoord_singleton_zero]))
    split
    · cases p₁.2.heap.readBuf srcBuf p₁.1 with | none => rfl | some v => simp only [hWriteEq v]
    · cases hP : padBuf? with
      | none => rfl
      | some pb =>
        simp only [Option.map_some]
        have hPadCB := (sliceDim0_containsCoord_and_backing (b := pb) x xs).trans (hCoord (fun c => !pb.isNull && pb.containsCoord c) (by simp [containsCoord_singleton_zero]))
        have hPadRead := (sliceDim0_readBuf p₁.2.heap (hPadR pb hP) x xs).trans (hCoord (p₁.2.heap.readBuf pb) (by simp [Heap.readBuf, containsCoord_singleton_zero, toAllocCoord_singleton_zero]))
        rw [hPadCB]
        by_cases hIn : (!pb.isNull && pb.containsCoord (if dstBuf.dims.isEmpty then [] else x :: xs)) = true
        · simp only [hIn, ↓reduceIte, hPadRead]; cases p₁.2.heap.readBuf pb _ with | none => rfl | some v => simp only [hWriteEq v]
        · rw [ite_eq_right hIn, ite_eq_right hIn]

theorem execCopyStmt_peelDim0 (fnEnv : PureExprEnv) (taskDone : TaskId → Bool)
    {env envLoop : Env} (st : RuntimeState) {srcBuf dstBuf : BufferVal} {srcX : List Expr}
    {d0 : Var} {restX : List Var} {padBuf? : Option BufferVal}
    (hDstR : BufCoordMapInRange dstBuf) (hPadR : ∀ pb, padBuf? = some pb → BufCoordMapInRange pb)
    (hEnvLoop : ∀ v, exprMentionsVarList v srcX = true → envLoop v = env v) :
    ((dstBuf.dim 0).bounds.elements.foldlM (fun curSt x =>
      execCopyStmt fnEnv taskDone (envLoop.set d0 (.int x)) curSt srcBuf srcX
        (dstBuf.sliceDim 0 x) restX (padBuf?.map (fun pb => pb.sliceDim 0 x))) st) =
    execCopyStmt fnEnv taskDone env st srcBuf srcX dstBuf (d0 :: restX) padBuf? := by
  cases hDims : dstBuf.dims with
  | nil =>
    have hEl0 : (dstBuf.dim 0).bounds.elements = [0] := by simp [BufferVal.dim, hDims]; decide
    have hSl0 : dstBuf.sliceDim 0 0 = dstBuf := by unfold BufferVal.sliceDim; simp [hDims]
    simp only [hEl0, List.foldlM_cons, List.foldlM_nil, execCopyStmt_eq_copyCoordStep, hSl0, bind, Except.bind, pure, Except.pure]
    by_cases hSkip : (dstBuf.isEmpty || dstBuf.isNull) = true
    · simp [hSkip]
    · simp only [hSkip, Bool.false_eq_true, ↓reduceIte, BufferVal.domain, hDims, List.map_nil, Box.allCoords, List.foldlM_cons, List.foldlM_nil, bind, Except.bind, pure, Except.pure]
      have hOne := copyCoordStep_sliceDim0 fnEnv taskDone (srcBuf := srcBuf) (dstBuf := dstBuf) (d0 := d0) (restX := restX) hDstR hPadR hEnvLoop 0 [] st (fun _ => ⟨rfl, rfl⟩)
      simp only [hSl0, hDims, List.isEmpty_nil, ↓reduceIte] at hOne; rw [hOne]; cases copyCoordStep fnEnv taskDone env srcBuf srcX dstBuf (d0 :: restX) padBuf? st [] <;> rfl
  | cons d0Val restDims =>
    rw [show dstBuf.dim 0 = d0Val by simp [BufferVal.dim, hDims]]
    by_cases hSkip : (dstBuf.isEmpty || dstBuf.isNull) = true
    · rw [execCopyStmt_eq_copyCoordStep]; simp only [hSkip, ↓reduceIte]
      by_cases hD0Empty : d0Val.isEmpty = true
      · have hNotLe : ¬ (d0Val.min ≤ d0Val.max) := by unfold DimVal.isEmpty at hD0Empty; simp_bool at hD0Empty; omega
        simp [Interval.elements, DimVal.bounds, hNotLe]; rfl
      · refine foldlM_eq_ok_self _ st fun x _ => ?_
        have hSlSkip : ((dstBuf.sliceDim 0 x).isEmpty || (dstBuf.sliceDim 0 x).isNull) = true := by
          simp_bool at hSkip ⊢; rcases hSkip with hEmp | hNull
          · left; unfold BufferVal.isEmpty at hEmp ⊢; rw [hDims, List.any_cons, Bool.or_eq_true] at hEmp; unfold BufferVal.sliceDim; simp [hDims, hEmp.resolve_left hD0Empty]
          · right; unfold BufferVal.isNull at hNull ⊢; unfold BufferVal.sliceDim; simp only [hDims, List.length_cons, Nat.zero_lt_succ, ↓reduceDIte, List.getElem_cons_zero]; split; exact hNull; rfl
        simp [execCopyStmt_eq_copyCoordStep, hSlSkip]
    · have ⟨hNotEmp, hNotNull⟩ := Bool.or_eq_false_iff.mp (Bool.eq_false_iff.mpr hSkip)
      rw [execCopyStmt_eq_copyCoordStep]
      simp only [hNotEmp, hNotNull, Bool.or_self, Bool.false_eq_true, ↓reduceIte, BufferVal.domain, hDims, List.map_cons, Box.allCoords, foldlM_flatMap_except]
      refine foldlM_congr_except _ st fun x hx curSt => ?_
      have hxD0 : d0Val.contains x = true := by rw [DimVal.contains_iff]; exact Or.inr ((Interval.mem_elements_iff _ _).mp hx)
      have hSlNotEmp : (dstBuf.sliceDim 0 x).isEmpty = false := by unfold BufferVal.isEmpty at hNotEmp ⊢; rw [hDims, List.any_cons, Bool.or_eq_false_iff] at hNotEmp; unfold BufferVal.sliceDim; simp [hDims, hNotEmp.2]
      have hSlNotNull : (dstBuf.sliceDim 0 x).isNull = false := by unfold BufferVal.isNull at hNotNull ⊢; unfold BufferVal.sliceDim; simp only [hDims, List.length_cons, Nat.zero_lt_succ, ↓reduceDIte, List.getElem_cons_zero, hxD0, ↓reduceIte]; exact hNotNull
      rw [execCopyStmt_eq_copyCoordStep, foldlM_map_except, show (dstBuf.sliceDim 0 x).domain = restDims.map DimVal.bounds by unfold BufferVal.domain BufferVal.sliceDim; simp [hDims]]
      simp only [hSlNotEmp, hSlNotNull, Bool.or_self, Bool.false_eq_true, ↓reduceIte]
      refine foldlM_congr_except _ curSt fun c _ s0 => ?_
      simpa [hDims] using copyCoordStep_sliceDim0 fnEnv taskDone (srcBuf := srcBuf) (dstBuf := dstBuf) (d0 := d0) (restX := restX) hDstR hPadR hEnvLoop x c s0 (fun h => by rw [hDims] at h; cases h)

/-! #### Reusable `EvalStmt` Inversion & Congruence Helpers -/

local macro "by_iff " e:term " using " h:term : tactic => `(tactic| first | exact ($e).mp $h | exact ($e).mpr $h)

private theorem evalStmt_cloneBuffer_iff {rtEnv : RuntimeOpEnv} {env : Env} {st : RuntimeState} {sym src : Var} {body : Stmt} {out : EvalOutcome} :
    EvalStmt rtEnv env st (.cloneBuffer sym src body) out ↔ ∃ b, env.lookupBuf src = some b ∧ EvalStmt rtEnv (env.set sym (.buf b.clone)) st body out :=
  ⟨fun | .cloneBuffer h hB => ⟨_, h, hB⟩, fun ⟨_, h, hB⟩ => .cloneBuffer h hB⟩

private theorem evalStmt_sliceDim_var_iff {rtEnv : RuntimeOpEnv} {env : Env} {st : RuntimeState} {sym src v : Var} {d : Nat} {i : Int} {b : BufferVal} {body : Stmt} {out : EvalOutcome}
    (hSrc : env.lookupBuf src = some b) (hV : env v = some (.int i)) :
    EvalStmt rtEnv env st (.sliceDim sym src d (.var v) body) out ↔ EvalStmt rtEnv (env.set sym (.buf (b.sliceDim d i))) st body out := by
  have hAt : evalIntExpr rtEnv.exprFns (fun _ => true) env st (.var v) = .ok (i, st) := by simp [evalIntExpr, evalExpr, hV, bind, Except.bind]
  exact ⟨(fun | .sliceDim h1 h2 hB => by rw [hSrc, Option.some.injEq] at h1; subst h1; rw [hAt] at h2; peel_monad at h2; rcases h2 with ⟨rfl, rfl⟩; exact hB), .sliceDim hSrc hAt⟩

private theorem evalStmt_copy_iff {rtEnv : RuntimeOpEnv} {env : Env} {st : RuntimeState} {copyOp : Option CopyOpId} {src dst : Var} {srcX : List Expr} {dstX : List Var} {pad? : Option Var}
    {srcBuf dstBuf : BufferVal} {padBuf? : Option BufferVal} {out : EvalOutcome} (hSrc : env.lookupBuf src = some srcBuf) (hDst : env.lookupBuf dst = some dstBuf)
    (hPad : match pad? with | none => padBuf? = none | some pv => ∃ pb, env.lookupBuf pv = some pb ∧ padBuf? = some pb) :
    EvalStmt rtEnv env st (.copyStmt copyOp src srcX dst dstX pad?) out ↔
    ∃ st', execCopyStmt rtEnv.exprFns (fun _ => true) env st srcBuf srcX dstBuf dstX padBuf? = .ok st' ∧ out = .ok st' := by
  constructor
  · intro h; cases h with | copy_ok hS hD hP hEx =>
    rw [hSrc, Option.some.injEq] at hS; subst hS; rw [hDst, Option.some.injEq] at hD; subst hD
    cases pad? with
    | none => simp only at hP hPad; subst hP; subst hPad; exact ⟨_, hEx, rfl⟩
    | some _ => rcases hP with ⟨_, hL1, rfl⟩; rcases hPad with ⟨_, hL2, rfl⟩; rw [hL2, Option.some.injEq] at hL1; subst hL1; exact ⟨_, hEx, rfl⟩
  · rintro ⟨_, hEx, rfl⟩; exact .copy_ok hSrc hDst hPad hEx

private theorem evalStmt_loopDim0_iff {rtEnv : RuntimeOpEnv} {env : Env} {st : RuntimeState} {dst d0 : Var} {body : Stmt}
    {stepF : BufferVal → RuntimeState → Int → Except EvalError RuntimeState}
    (hBody : ∀ dstBuf, env.lookupBuf dst = some dstBuf → ∀ i curSt o, EvalStmt rtEnv (env.set d0 (.int i)) curSt body o ↔ ∃ nextSt, stepF dstBuf curSt i = .ok nextSt ∧ o = .ok nextSt) (out : EvalOutcome) :
    EvalStmt rtEnv env st (.loop d0 Stmt.loopSerial ⟨some (.bufField dst (.min 0)), some (.bufField dst (.max 0))⟩ (some (.const 1)) body) out ↔
    ∃ dstBuf st', env.lookupBuf dst = some dstBuf ∧ (dstBuf.dim 0).bounds.elements.foldlM (stepF dstBuf) st = .ok st' ∧ out = .ok st' := by
  have hMw : evalIntExpr rtEnv.exprFns (fun _ => true) env st Stmt.loopSerial = .ok (1, st) := by simp [evalIntExpr, evalExpr, Stmt.loopSerial, bind, Except.bind]
  have hStep : evalOptIntExpr rtEnv.exprFns (fun _ => true) env st (some (.const 1)) 1 = .ok (1, st) := by simp [evalOptIntExpr, evalIntExpr, evalExpr, bind, Except.bind]
  constructor
  · intro h; cases h with | loop h1 h2 h3 h4 h5 =>
    rw [hMw] at h1; peel_monad at h1; rcases h1 with ⟨rfl, rfl⟩
    simp only [evalIntervalExpr, evalIntExpr, evalExpr, bind, Except.bind] at h2
    cases hDst : env.lookupBuf dst with
    | none => simp [hDst] at h2
    | some dstBuf =>
      simp only [hDst, evalBufField, Except.ok.injEq, Prod.mk.injEq] at h2; rcases h2 with ⟨rfl, rfl⟩
      rw [hStep] at h3; peel_monad at h3; rcases h3 with ⟨rfl, rfl⟩; rw [loopIters_step1_eq_elements, Option.some.injEq] at h4; subst h4
      obtain ⟨st', hFold, rfl⟩ := (evalLoopIters_of_step (hBody dstBuf hDst) _ st out).mp h5; exact ⟨dstBuf, st', rfl, hFold, rfl⟩
  · rintro ⟨dstBuf, st', hDst, hFold, rfl⟩
    exact .loop hMw (by simp [evalIntervalExpr, evalIntExpr, evalExpr, hDst, evalBufField, DimVal.bounds, bind, Except.bind]) hStep (loopIters_step1_eq_elements _) ((evalLoopIters_of_step (hBody dstBuf hDst) _ st _).mpr ⟨st', hFold, rfl⟩)

private theorem evalLoopIters_congr {rtEnv : RuntimeOpEnv} {env : Env} {sym : Var} {b₁ b₂ : Stmt}
    (hB : ∀ i s o, EvalStmt rtEnv (env.set sym (.int i)) s b₁ o ↔ EvalStmt rtEnv (env.set sym (.int i)) s b₂ o) :
    ∀ iters s o, EvalLoopIters rtEnv env s sym b₁ iters o ↔ EvalLoopIters rtEnv env s sym b₂ iters o
  | [], _, _ => ⟨fun | .nil .. => .nil .., fun | .nil .. => .nil ..⟩
  | i :: ir, s, o => by constructor <;> (intro h; cases h with | cons_ok h1 h2 => exact .cons_ok (by by_iff hB i s _ using h1) (by by_iff evalLoopIters_congr hB ir _ o using h2) | cons_fail h1 => exact .cons_fail (by by_iff hB i s _ using h1))
private theorem evalStmt_cloneBuffer_congr {rtEnv : RuntimeOpEnv} {env : Env} {st : RuntimeState} {sym src : Var} {b₁ b₂ : Stmt} {out : EvalOutcome}
    (hB : ∀ buf, env.lookupBuf src = some buf → (EvalStmt rtEnv (env.set sym (.buf buf.clone)) st b₁ out ↔ EvalStmt rtEnv (env.set sym (.buf buf.clone)) st b₂ out)) :
    EvalStmt rtEnv env st (.cloneBuffer sym src b₁) out ↔ EvalStmt rtEnv env st (.cloneBuffer sym src b₂) out := by simp only [evalStmt_cloneBuffer_iff]; exact exists_congr fun b => and_congr_right (hB b)
private theorem evalStmt_loop_congr {rtEnv : RuntimeOpEnv} {env : Env} {st : RuntimeState} {sym : Var} {mw : Expr} {bounds : IntervalExpr} {step? : Option Expr} {b₁ b₂ : Stmt} {out : EvalOutcome}
    (hB : ∀ i s o, EvalStmt rtEnv (env.set sym (.int i)) s b₁ o ↔ EvalStmt rtEnv (env.set sym (.int i)) s b₂ o) :
    EvalStmt rtEnv env st (.loop sym mw bounds step? b₁) out ↔ EvalStmt rtEnv env st (.loop sym mw bounds step? b₂) out := by
  constructor <;> (intro h; cases h with | loop h1 h2 h3 h4 h5 => exact .loop h1 h2 h3 h4 (by by_iff evalLoopIters_congr hB _ _ out using h5))
private theorem evalStmt_sliceDim_congr {rtEnv : RuntimeOpEnv} {env : Env} {st : RuntimeState} {sym src : Var} {d : Nat} {atE : Expr} {b₁ b₂ : Stmt} {out : EvalOutcome}
    (hB : ∀ buf atVal st₁, env.lookupBuf src = some buf → (EvalStmt rtEnv (env.set sym (.buf (buf.sliceDim d atVal))) st₁ b₁ out ↔ EvalStmt rtEnv (env.set sym (.buf (buf.sliceDim d atVal))) st₁ b₂ out)) :
    EvalStmt rtEnv env st (.sliceDim sym src d atE b₁) out ↔ EvalStmt rtEnv env st (.sliceDim sym src d atE b₂) out := by
  constructor <;> (intro h; cases h with | sliceDim h1 h2 h3 => exact .sliceDim h1 h2 (by by_iff hB _ _ _ h1 using h3))

/-- Single-step equivalence for peeling dim `0` of a `copyStmt` (both unpadded and padded). -/
theorem peelCopyDim0_iff {rtEnv : RuntimeOpEnv} {env : Env} {st : RuntimeState}
    {copyOp : Option CopyOpId} {src dst d0 : Var} {srcX : List Expr} {restX : List Var}
    {pad? : Option Var} {srcTmp dstTmp padTmp padSliceTmp : Var}
    (hEnvRange : EnvCoordMapInRange env)
    (hD0Ne : d0 ≠ src ∧ d0 ≠ dst ∧ pad? ≠ some d0)
    (hFresh : ∀ w ∈ [srcTmp, dstTmp, padTmp, padSliceTmp],
      w ≠ src ∧ w ≠ dst ∧ w ≠ d0 ∧ pad? ≠ some w ∧ w ∉ restX ∧ exprMentionsVarList w srcX = false)
    (hFreshDistinct : [srcTmp, dstTmp, padTmp, padSliceTmp].Nodup)
    (out : EvalOutcome) :
    let bounds0 : IntervalExpr :=
      ⟨some (.bufField dst (.min 0)), some (.bufField dst (.max 0))⟩
    let lowered : Stmt :=
      match pad? with
      | none =>
        .cloneBuffer srcTmp src
          (.loop d0 Stmt.loopSerial bounds0 (some (.const 1))
            (.sliceDim dstTmp dst 0 (.var d0)
              (.copyStmt copyOp srcTmp srcX dstTmp restX none)))
      | some pv =>
        .cloneBuffer srcTmp src
          (.cloneBuffer padTmp pv
            (.loop d0 Stmt.loopSerial bounds0 (some (.const 1))
              (.sliceDim dstTmp dst 0 (.var d0)
                (.sliceDim padSliceTmp padTmp 0 (.var d0)
                  (.copyStmt copyOp srcTmp srcX dstTmp restX (some padSliceTmp))))))
    EvalStmt rtEnv env st lowered out ↔
    EvalStmt rtEnv env st (.copyStmt copyOp src srcX dst (d0 :: restX) pad?) out := by
  dsimp only
  have ⟨_, hD0D, _⟩ := hD0Ne
  have ⟨_, hSTD, hSTD0, hSTP, _, hSTM⟩ := hFresh srcTmp (by simp)
  have ⟨_, _, hDTD0, _, _, hDTM⟩ := hFresh dstTmp (by simp)
  have ⟨_, hPTD, hPTD0, _, _, hPTM⟩ := hFresh padTmp (by simp)
  have ⟨_, _, _, _, _, hPSTM⟩ := hFresh padSliceTmp (by simp)
  simp only [List.nodup_cons, List.mem_cons, List.not_mem_nil, or_false, not_or] at hFreshDistinct
  have ⟨⟨hSTDT, hSTPT, hSTPST⟩, ⟨hDTPT, hDTPST⟩, _, _⟩ := hFreshDistinct
  have hNotMent : ∀ w, exprMentionsVarList w srcX = false → ∀ v, exprMentionsVarList v srcX = true → v ≠ w := fun w hw v hv hEq => by rw [hEq, hw] at hv; cases hv
  have hLoopCore : ∀ (envLoop : Env) (srcBuf : BufferVal) (padBuf? : Option BufferVal) (body : Stmt),
      envLoop.lookupBuf dst = env.lookupBuf dst → (∀ pb, padBuf? = some pb → BufCoordMapInRange pb) →
      (∀ v, exprMentionsVarList v srcX = true → envLoop v = env v) →
      (∀ dstBuf, envLoop.lookupBuf dst = some dstBuf → ∀ i curSt o,
        EvalStmt rtEnv (envLoop.set d0 (.int i)) curSt body o ↔
        ∃ nextSt, execCopyStmt rtEnv.exprFns (fun _ => true) (envLoop.set d0 (.int i)) curSt srcBuf srcX (dstBuf.sliceDim 0 i) restX (padBuf?.map (·.sliceDim 0 i)) = .ok nextSt ∧ o = .ok nextSt) →
      (EvalStmt rtEnv envLoop st (.loop d0 Stmt.loopSerial ⟨some (.bufField dst (.min 0)), some (.bufField dst (.max 0))⟩ (some (.const 1)) body) out ↔
       ∃ dstBuf st', env.lookupBuf dst = some dstBuf ∧ execCopyStmt rtEnv.exprFns (fun _ => true) env st srcBuf srcX dstBuf (d0 :: restX) padBuf? = .ok st' ∧ out = .ok st') := by
    intro envLoop srcBuf padBuf? body hDstEq hPadR hEnvL hBody
    rw [evalStmt_loopDim0_iff hBody]; refine exists_congr fun dstBuf => exists_congr fun st' => ?_
    rw [hDstEq]; refine and_congr_right fun hDst => and_congr_left fun _ => ?_
    rw [execCopyStmt_peelDim0 rtEnv.exprFns (fun _ => true) st (envCoordMapInRange_lookupBuf hEnvRange hDst) hPadR hEnvL]
  cases pad? with
  | none =>
    rw [evalStmt_cloneBuffer_iff]
    refine (exists_congr fun srcBuf => and_congr_right fun _ => hLoopCore _ srcBuf none _
      (env_lookupBuf_set_ne _ _ (Ne.symm hSTD)) (by simp) (fun v hv => Env.set_ne _ _ (hNotMent _ hSTM v hv))
      fun dstBuf hDst1 i curSt o => by
        rw [evalStmt_sliceDim_var_iff (b := dstBuf) (by rw [env_lookupBuf_set_ne _ _ (Ne.symm hD0D)]; exact hDst1) (Env.set_same ..),
          evalStmt_copy_iff (srcBuf := srcBuf) (dstBuf := dstBuf.sliceDim 0 i) (padBuf? := none)
            (by rw [env_lookupBuf_set_ne _ _ hSTDT, env_lookupBuf_set_ne _ _ hSTD0, env_lookupBuf_set_same]; rfl) (env_lookupBuf_set_same ..) rfl,
          execCopyStmt_env_congr _ _ curSt _ _ _ _ _ (fun v hv => Env.set_ne _ _ (hNotMent _ hDTM v hv))]; rfl).trans
      ⟨fun ⟨_, hS, _, _, hD, hEx, hO⟩ => hO ▸ .copy_ok hS hD rfl hEx, fun | .copy_ok hS hD hP hEx => by dsimp only at hP; subst hP; exact ⟨_, hS, _, _, hD, hEx, rfl⟩⟩
  | some pv =>
    have hSTNeP : srcTmp ≠ pv := fun hEq => hSTP (congrArg some hEq.symm)
    rw [evalStmt_cloneBuffer_iff]
    refine (exists_congr fun srcBuf => and_congr_right fun _ => (evalStmt_cloneBuffer_iff).trans (exists_congr fun padBuf =>
      (and_congr_right fun hPad => hLoopCore _ srcBuf (some padBuf) _
        (by rw [env_lookupBuf_set_ne _ _ (Ne.symm hPTD), env_lookupBuf_set_ne _ _ (Ne.symm hSTD)])
        (fun _ hp => by cases hp; rw [env_lookupBuf_set_ne _ _ (Ne.symm hSTNeP)] at hPad; exact envCoordMapInRange_lookupBuf hEnvRange hPad)
        (fun v hv => by rw [Env.set_ne _ _ (hNotMent _ hPTM v hv), Env.set_ne _ _ (hNotMent _ hSTM v hv)])
        (fun dstBuf hDst2 i curSt o => by
          rw [evalStmt_sliceDim_var_iff (b := dstBuf) (by rw [env_lookupBuf_set_ne _ _ (Ne.symm hD0D)]; exact hDst2) (Env.set_same ..),
            evalStmt_sliceDim_var_iff (b := padBuf) (by rw [env_lookupBuf_set_ne _ _ (Ne.symm hDTPT), env_lookupBuf_set_ne _ _ hPTD0, env_lookupBuf_set_same]; rfl) (by rw [Env.set_ne _ _ (Ne.symm hDTD0), Env.set_same]),
            evalStmt_copy_iff (pad? := some padSliceTmp) (srcBuf := srcBuf) (dstBuf := dstBuf.sliceDim 0 i) (padBuf? := some (padBuf.sliceDim 0 i))
              (by rw [env_lookupBuf_set_ne _ _ hSTPST, env_lookupBuf_set_ne _ _ hSTDT, env_lookupBuf_set_ne _ _ hSTD0, env_lookupBuf_set_ne _ _ hSTPT, env_lookupBuf_set_same]; rfl)
              (by rw [env_lookupBuf_set_ne _ _ hDTPST, env_lookupBuf_set_same]) ⟨_, env_lookupBuf_set_same .., rfl⟩,
            execCopyStmt_env_congr _ _ curSt _ _ _ _ _ fun v hv => by rw [Env.set_ne _ _ (hNotMent _ hPSTM v hv), Env.set_ne _ _ (hNotMent _ hDTM v hv)]]; rfl)).trans
      (and_congr_left' (by rw [env_lookupBuf_set_ne _ _ (Ne.symm hSTNeP)])))).trans
      ⟨fun ⟨_, hS, _, hP, _, _, hD, hEx, hO⟩ => hO ▸ .copy_ok hS hD ⟨_, hP, rfl⟩ hEx, fun | .copy_ok hS hD hP hEx => by rcases hP with ⟨_, hP, rfl⟩; exact ⟨_, hS, _, hP, _, _, hD, hEx, rfl⟩⟩

private theorem copyStmt_var_bounds {src dst : Var} {srcX : List Expr} {dstX : List Var} {pad? : Option Var}
    {copyOp : Option CopyOpId} {nxt : Nat} (hLt : stmtMaxVarId (.copyStmt copyOp src srcX dst dstX pad?) < nxt) :
    src.id < nxt ∧ dst.id < nxt ∧ (∀ p, pad? = some p → p.id < nxt) ∧ (∀ v ∈ dstX, v.id < nxt) ∧ exprMaxVarIdList srcX < nxt := by
  unfold stmtMaxVarId at hLt; dsimp only at hLt
  have hFold : ∀ (xs : List Var) (m0 : Nat), m0 ≤ xs.foldl (fun acc v => max acc v.id) m0 ∧ ∀ v ∈ xs, v.id ≤ xs.foldl (fun acc w => max acc w.id) m0 := by
    intro xs; induction xs with
    | nil => intro _; exact ⟨Nat.le_refl _, by simp⟩
    | cons x xr ih => intro m0; have ⟨h1, h2⟩ := ih (max m0 x.id); exact ⟨Nat.le_trans (Nat.le_max_left _ _) h1, fun v hv => by rcases List.mem_cons.mp hv with rfl | hr; exact Nat.le_trans (Nat.le_max_right _ _) h1; exact h2 v hr⟩
  have ⟨hM1, hM2⟩ := hFold dstX (max src.id dst.id)
  cases pad? <;> dsimp only at hLt
  · exact ⟨by omega, by omega, by simp, fun v hv => by have := hM2 v hv; omega, by omega⟩
  · exact ⟨by omega, by omega, fun _ hp => by cases hp; omega, fun v hv => by have := hM2 v hv; omega, by omega⟩

/-- Inductive proof that `lowerCopyStmt` is an exact bidirectional `EvalStmt` equivalence whenever
    `nxt` is strictly above all variable IDs in the `copyStmt`. -/
theorem lowerCopyStmt_iff {rtEnv : RuntimeOpEnv} (copyOp : Option CopyOpId)
    (src : Var) (srcX : List Expr) (dst : Var) (dstX : List Var) (pad? : Option Var) (nxt : Nat)
    (hBound : src.id < nxt ∧ dst.id < nxt ∧ (∀ p, pad? = some p → p.id < nxt) ∧ (∀ v ∈ dstX, v.id < nxt) ∧ exprMaxVarIdList srcX < nxt)
    (env : Env) (st : RuntimeState) (out : EvalOutcome) (hEnvRange : EnvCoordMapInRange env) :
    EvalStmt rtEnv env st (lowerCopyStmt copyOp src srcX dst dstX pad? nxt).1 out ↔ EvalStmt rtEnv env st (.copyStmt copyOp src srcX dst dstX pad?) out := by
  unfold lowerCopyStmt; split; exact Iff.rfl; split; exact Iff.rfl; rename_i d0 restX _; split; exact Iff.rfl
  rename_i hD0Ok; simp_bool at hD0Ok; simp only [not_or] at hD0Ok
  have hD0Lt : d0.id < nxt := hBound.2.2.2.1 d0 List.mem_cons_self
  have hFresh : ∀ w ∈ ([⟨nxt⟩, ⟨nxt + 1⟩, ⟨nxt + 2⟩, ⟨nxt + 3⟩] : List Var),
      w ≠ src ∧ w ≠ dst ∧ w ≠ d0 ∧ pad? ≠ some w ∧ w ∉ restX ∧ exprMentionsVarList w srcX = false := by
    intro w hw; simp only [List.mem_cons, List.not_mem_nil, or_false] at hw
    have hGe : nxt ≤ w.id := by rcases hw with rfl | rfl | rfl | rfl <;> dsimp <;> omega
    exact ⟨by var_omega, by var_omega, by var_omega, fun h => by have := hBound.2.2.1 _ h; omega, fun hm => by have := hBound.2.2.2.1 w (List.mem_cons_of_mem _ hm); omega,
      by cases h0 : exprMentionsVarList w srcX with | false => rfl | true => have := exprMentionsVarList_le_maxVarId w srcX h0; omega⟩
  have hNd : ([⟨nxt⟩, ⟨nxt + 1⟩, ⟨nxt + 2⟩, ⟨nxt + 3⟩] : List Var).Nodup := by simp only [List.nodup_cons, List.mem_cons, List.not_mem_nil, or_false, not_or, List.nodup_nil, and_true, not_false_eq_true, Var.mk.injEq]; omega
  have hPeel := peelCopyDim0_iff (rtEnv := rtEnv) (st := st) (copyOp := copyOp) (srcTmp := ⟨nxt⟩) (dstTmp := ⟨nxt + 1⟩) (padTmp := ⟨nxt + 2⟩) (padSliceTmp := ⟨nxt + 3⟩) hEnvRange ⟨hD0Ok.1.1, hD0Ok.1.2, hD0Ok.2⟩ hFresh hNd out
  have hCloneR : ∀ {e : Env} {u v : Var} {b : BufferVal}, EnvCoordMapInRange e → e.lookupBuf u = some b →
      EnvCoordMapInRange (e.set v (.buf b.clone)) := fun hR hL =>
    envCoordMapInRange_set_buf hR _ (by simpa [BufferVal.clone] using envCoordMapInRange_lookupBuf hR hL)
  have hSliceR : ∀ {e : Env} {u v : Var} {b : BufferVal} {x : Int}, EnvCoordMapInRange e → e.lookupBuf u = some b →
      EnvCoordMapInRange (e.set v (.buf (b.sliceDim 0 x))) := fun hR hL =>
    envCoordMapInRange_set_buf hR _ (bufCoordMapInRange_sliceDim (envCoordMapInRange_lookupBuf hR hL) 0 _)
  cases pad? with
  | none =>
    dsimp only at hPeel; rw [← hPeel]
    exact evalStmt_cloneBuffer_congr fun _ hS => evalStmt_loop_congr fun _ _ o => evalStmt_sliceDim_congr fun _ _ _ hD =>
      lowerCopyStmt_iff copyOp ⟨nxt⟩ srcX ⟨nxt + 1⟩ restX none (nxt + 2)
        ⟨by simp, by simp, by simp, fun v hv => Nat.lt_trans (hBound.2.2.2.1 v (List.mem_cons_of_mem _ hv)) (by omega), by omega⟩ _ _ o
        (hSliceR (envCoordMapInRange_set_nonBuf (hCloneR hEnvRange hS) d0 (fun _ h => by cases h)) hD)
  | some _ =>
    dsimp only at hPeel; rw [← hPeel]
    exact evalStmt_cloneBuffer_congr fun _ hS => evalStmt_cloneBuffer_congr fun _ hP => evalStmt_loop_congr fun _ _ o =>
      evalStmt_sliceDim_congr fun _ _ _ hD => evalStmt_sliceDim_congr fun _ _ _ hPS =>
        lowerCopyStmt_iff copyOp ⟨nxt⟩ srcX ⟨nxt + 1⟩ restX (some ⟨nxt + 3⟩) (nxt + 4)
          ⟨by simp, by simp, fun p hp => by cases hp; simp, fun v hv => Nat.lt_trans (hBound.2.2.2.1 v (List.mem_cons_of_mem _ hv)) (by omega), by omega⟩ _ _ o
          (hSliceR (hSliceR (envCoordMapInRange_set_nonBuf (hCloneR (hCloneR hEnvRange hS) hP) d0 (fun _ h => by cases h)) hD) hPS)
termination_by dstX.length

local macro "body_lt" : tactic => `(tactic| (simp only [stmtMaxVarId] at *; omega))

mutual
theorem implementCopiesAux_iff {rtEnv : RuntimeOpEnv} :
    ∀ (s : Stmt) (nxt : Nat) (env : Env) (st : RuntimeState) (out : EvalOutcome),
      EnvCoordMapInRange env → stmtMaxVarId s < nxt → (EvalStmt rtEnv env st (implementCopiesAux s nxt).1 out ↔ EvalStmt rtEnv env st s out)
  | .nop, _, _, _, _, _, _ | .callStmt _ _ _ _ _, _, _, _, _, _, _ | .check _, _, _, _, _, _, _ => Iff.rfl
  | .copyStmt copyOp src srcX dst dstX pad?, nxt, env, st, out, hR, hLt =>
    lowerCopyStmt_iff copyOp src srcX dst dstX pad? nxt (copyStmt_var_bounds hLt) env st out hR
  | .letStmt lets body isCl _ _, nxt, env, st, out, hR, hLt => by
    constructor <;> (intro h; cases h with | let_stmt hL hB =>
      rename_i env₁ _; have hR1 := evalLetExprBindings_preserves_envCoordMapInRange _ _ lets env st _ _ hR hL
      have hR2 : EnvCoordMapInRange (applyLetEnv lets env₁ isCl) := by unfold applyLetEnv; split; exact envCoordMapInRange_restrict hR1 _; exact hR1
      exact .let_stmt hL (by by_iff (implementCopiesAux_iff body nxt _ _ out hR2 (by body_lt)) using hB))
  | .block stmts, nxt, env, st, out, hR, hLt => by
    constructor <;> (intro h; cases h with | block hBs => exact .block (by by_iff implementCopiesListAux_iff stmts nxt env st out hR hLt using hBs))
  | .loop sym _ _ _ body, nxt, env, st, out, hR, hLt =>
    evalStmt_loop_congr fun i s o => implementCopiesAux_iff body nxt (env.set sym (.int i)) s o
      (envCoordMapInRange_set_nonBuf hR sym (fun _ h => by cases h)) (by body_lt)
  | .allocate sym storage _ _ body, nxt, env, st, out, hR, hLt => by
    constructor <;> (intro h; cases h with
      | allocate_ok h1 h2 h3 h4 h5 hB =>
        rename_i _ st₂ elemSize rawDims _ buf _ _
        have hBR : BufCoordMapInRange buf := by have := bufCoordMapInRange_alloc st₂.heap (dropTrailingBroadcasts rawDims) elemSize storage; rw [h5] at this; exact this
        exact .allocate_ok h1 h2 h3 h4 h5 (by by_iff (implementCopiesAux_iff body nxt _ _ _ (envCoordMapInRange_set_buf hR sym hBR) (by body_lt)) using hB)
      | allocate_fail h1 h2 h3 => exact .allocate_fail h1 h2 h3)
  | .makeBuffer sym _ _ _ body, nxt, env, st, out, hR, hLt => by
    constructor <;> (intro h; cases h with
      | makeBuffer_ok h1 h2 h3 h4 h5 hB =>
        exact .makeBuffer_ok h1 h2 h3 h4 h5
          (by by_iff (implementCopiesAux_iff body nxt _ _ _ (envCoordMapInRange_set_buf hR sym (bufCoordMapInRange_makeBuffer h4)) (by body_lt)) using hB)
      | makeBuffer_fail h1 h2 h3 h4 h5 => exact .makeBuffer_fail h1 h2 h3 h4 h5)
  | .cloneBuffer sym _ body, nxt, env, st, out, hR, hLt =>
    evalStmt_cloneBuffer_congr fun _ hS => implementCopiesAux_iff body nxt _ st out
      (envCoordMapInRange_set_buf hR sym (by simpa [BufferVal.clone] using envCoordMapInRange_lookupBuf hR hS)) (by body_lt)
  | .cropBuffer sym _ _ body, nxt, env, st, out, hR, hLt => by
    constructor <;> (intro h; cases h with | cropBuffer hS hEv hB =>
      exact .cropBuffer hS hEv (by by_iff (implementCopiesAux_iff body nxt _ _ _
        (envCoordMapInRange_set_buf hR sym (bufCoordMapInRange_cropBuffer (envCoordMapInRange_lookupBuf hR hS) _)) (by body_lt)) using hB))
  | .cropDim sym _ _ _ body, nxt, env, st, out, hR, hLt => by
    constructor <;> (intro h; cases h with | cropDim hS hEv hB =>
      exact .cropDim hS hEv (by by_iff (implementCopiesAux_iff body nxt _ _ _
        (envCoordMapInRange_set_buf hR sym (bufCoordMapInRange_cropDim (envCoordMapInRange_lookupBuf hR hS) _ _ _)) (by body_lt)) using hB))
  | .sliceBuffer sym _ _ body, nxt, env, st, out, hR, hLt => by
    constructor <;> (intro h; cases h with | sliceBuffer hS hEv hB =>
      exact .sliceBuffer hS hEv (by by_iff (implementCopiesAux_iff body nxt _ _ _
        (envCoordMapInRange_set_buf hR sym (bufCoordMapInRange_sliceBuffer (envCoordMapInRange_lookupBuf hR hS) _)) (by body_lt)) using hB))
  | .sliceDim sym _ _ _ body, nxt, env, st, out, hR, hLt =>
    evalStmt_sliceDim_congr fun _ _ _ hS => implementCopiesAux_iff body nxt _ _ out
      (envCoordMapInRange_set_buf hR sym (bufCoordMapInRange_sliceDim (envCoordMapInRange_lookupBuf hR hS) _ _)) (by body_lt)
  | .transpose sym _ _ body, nxt, env, st, out, hR, hLt => by
    constructor <;> (intro h; cases h with | transpose hS hB =>
      exact .transpose hS (by by_iff (implementCopiesAux_iff body nxt _ _ _
        (envCoordMapInRange_set_buf hR sym (bufCoordMapInRange_transpose _ _)) (by body_lt)) using hB))
  | .async sym? task body, nxt, env, st, out, hR, hLt => by
    have hRBody : ∀ s?, EnvCoordMapInRange (match s? with | some s => env.set s (.task ⟨0⟩) | none => env) := fun s? => by
      cases s? with | none => exact hR | some s => exact envCoordMapInRange_set_nonBuf hR s (fun _ h => by cases h)
    constructor <;> (intro h; cases h with | async_seq hT hB =>
      exact .async_seq (by by_iff (implementCopiesAux_iff task nxt env st _ hR (by body_lt)) using hT)
        (by by_iff (implementCopiesAux_iff body _ _ _ _ (hRBody sym?) (by have := implementCopiesAux_nxt_ge task nxt; body_lt)) using hB))

theorem implementCopiesListAux_iff {rtEnv : RuntimeOpEnv} :
    ∀ (ss : List Stmt) (nxt : Nat) (env : Env) (st : RuntimeState) (out : EvalOutcome),
      EnvCoordMapInRange env → stmtListMaxVarId ss < nxt → (EvalStmts rtEnv env st (implementCopiesListAux ss nxt).1 out ↔ EvalStmts rtEnv env st ss out)
  | [], _, _, _, _, _, _ => Iff.rfl
  | s :: rest, nxt, env, st, out, hR, hLt => by
    have hSLt : stmtMaxVarId s < nxt := by unfold stmtListMaxVarId at hLt; omega
    have hRLt : stmtListMaxVarId rest < (implementCopiesAux s nxt).2 := by have := implementCopiesAux_nxt_ge s nxt; unfold stmtListMaxVarId at hLt; omega
    constructor <;> (intro h; cases h with
      | cons_ok h1 h2 => exact .cons_ok (by by_iff implementCopiesAux_iff s nxt env st _ hR hSLt using h1) (by by_iff implementCopiesListAux_iff rest _ env _ out hR hRLt using h2)
      | cons_fail h1 => exact .cons_fail (by by_iff implementCopiesAux_iff s nxt env st _ hR hSLt using h1))
end

/-- **Soundness of `implementCopies`**: any execution of `implementCopies s startVarId` is an exact execution of `s`. -/
theorem implementCopies_sound {rtEnv : RuntimeOpEnv} {env : Env} {st : RuntimeState} {s : Stmt} {startVarId : Nat} {out : EvalOutcome}
    (hEnv : EnvCoordMapInRange env) (hBnd : stmtMaxVarId s < startVarId) (hExec : EvalStmt rtEnv env st (implementCopies s startVarId) out) :
    EvalStmt rtEnv env st s out := (implementCopiesAux_iff s startVarId env st out hEnv hBnd).mp hExec

/-- **Completeness of `implementCopies`**: any execution of `s` is preserved identically by `implementCopies s startVarId`. -/
theorem implementCopies_complete {rtEnv : RuntimeOpEnv} {env : Env} {st : RuntimeState} {s : Stmt} {startVarId : Nat} {out : EvalOutcome}
    (hEnv : EnvCoordMapInRange env) (hBnd : stmtMaxVarId s < startVarId) (hExec : EvalStmt rtEnv env st s out) :
    EvalStmt rtEnv env st (implementCopies s startVarId) out := (implementCopiesAux_iff s startVarId env st out hEnv hBnd).mpr hExec

/-- Canonicality theorem: every `Stmt.copyStmt` remaining after `implementCopies` satisfies
    `IsPrimitiveCopyStmt` (whenever `CopyDstVarsDisjoint s` and `stmtMaxVarId s < startVarId`). -/
theorem lowerCopyStmt_primitive (copyOp : Option CopyOpId)
    (src : Var) (srcX : List Expr) (dst : Var) (dstX : List Var) (pad? : Option Var) (nxt : Nat)
    (hDisj : ∀ dv ∈ dstX, dv ≠ src ∧ dv ≠ dst ∧ pad? ≠ some dv) (hBnd : ∀ dv ∈ dstX, dv.id < nxt) :
    IsPrimitiveCopyStmt (lowerCopyStmt copyOp src srcX dst dstX pad? nxt).1 := by
  unfold lowerCopyStmt; split; assumption; split; simp [IsPrimitiveCopyStmt, isPrimitiveCopyStmt]
  rename_i d0 restX _; have hD0 := hDisj d0 List.mem_cons_self
  have hNotBad : (d0 == src || d0 == dst || pad? == some d0) = false := by simp [beq_false_of_ne hD0.1, beq_false_of_ne hD0.2.1, beq_false_of_ne hD0.2.2]
  simp only [hNotBad, Bool.false_eq_true, ↓reduceIte]
  have hRestDisj : ∀ (s1 d1 : Var) (p1? : Option Var), nxt ≤ s1.id → nxt ≤ d1.id → (∀ p, p1? = some p → nxt ≤ p.id) →
      ∀ dv ∈ restX, dv ≠ s1 ∧ dv ≠ d1 ∧ p1? ≠ some dv := fun _ _ _ _ _ hp dv hdv => by
    have hlt := hBnd dv (List.mem_cons_of_mem _ hdv); exact ⟨by var_omega, by var_omega, fun h => by have := hp dv h; omega⟩
  cases pad? with
  | none =>
    exact lowerCopyStmt_primitive copyOp ⟨nxt⟩ srcX ⟨nxt + 1⟩ restX none (nxt + 2)
      (hRestDisj ⟨nxt⟩ ⟨nxt + 1⟩ none (Nat.le_refl _) (by dsimp; omega) (by simp))
      (fun dv hdv => Nat.lt_trans (hBnd dv (List.mem_cons_of_mem _ hdv)) (by omega))
  | some _ =>
    exact lowerCopyStmt_primitive copyOp ⟨nxt⟩ srcX ⟨nxt + 1⟩ restX (some ⟨nxt + 3⟩) (nxt + 4)
      (hRestDisj ⟨nxt⟩ ⟨nxt + 1⟩ (some ⟨nxt + 3⟩) (Nat.le_refl _) (by dsimp; omega) (fun p hp => by cases hp; dsimp; omega))
      (fun dv hdv => Nat.lt_trans (hBnd dv (List.mem_cons_of_mem _ hdv)) (by omega))
termination_by dstX.length

mutual
theorem implementCopiesAux_primitive : ∀ (s : Stmt) (nxt : Nat), CopyDstVarsDisjoint s → stmtMaxVarId s < nxt → IsPrimitiveCopyStmt (implementCopiesAux s nxt).1
  | .nop, _, _, _ | .callStmt _ _ _ _ _, _, _, _ | .check _, _, _, _ => trivial
  | .copyStmt copyOp src srcX dst dstX pad?, nxt, hDisj, hLt => lowerCopyStmt_primitive copyOp src srcX dst dstX pad? nxt hDisj (copyStmt_var_bounds hLt).2.2.2.1
  | .letStmt _ body _ _ _, nxt, hDisj, hLt | .loop _ _ _ _ body, nxt, hDisj, hLt | .allocate _ _ _ _ body, nxt, hDisj, hLt
  | .makeBuffer _ _ _ _ body, nxt, hDisj, hLt | .sliceBuffer _ _ _ body, nxt, hDisj, hLt | .cloneBuffer _ _ body, nxt, hDisj, hLt
  | .cropBuffer _ _ _ body, nxt, hDisj, hLt | .cropDim _ _ _ _ body, nxt, hDisj, hLt | .sliceDim _ _ _ _ body, nxt, hDisj, hLt
  | .transpose _ _ _ body, nxt, hDisj, hLt => implementCopiesAux_primitive body nxt hDisj (by body_lt)
  | .block stmts, nxt, hDisj, hLt => implementCopiesListAux_primitive stmts nxt hDisj hLt
  | .async _ task body, nxt, hDisj, hLt =>
    ⟨implementCopiesAux_primitive task nxt hDisj.1 (by body_lt),
     implementCopiesAux_primitive body _ hDisj.2 (by have := implementCopiesAux_nxt_ge task nxt; body_lt)⟩

theorem implementCopiesListAux_primitive : ∀ (ss : List Stmt) (nxt : Nat), CopyDstVarsDisjointList ss → stmtListMaxVarId ss < nxt → IsPrimitiveCopyStmtList (implementCopiesListAux ss nxt).1
  | [], _, _, _ => trivial
  | s :: rest, nxt, hDisj, hLt =>
    ⟨implementCopiesAux_primitive s nxt hDisj.1 (by unfold stmtListMaxVarId at hLt; omega),
     implementCopiesListAux_primitive rest _ hDisj.2 (by have := implementCopiesAux_nxt_ge s nxt; unfold stmtListMaxVarId at hLt; omega)⟩
end

theorem implementCopies_primitive {s : Stmt} {startVarId : Nat} (hDisj : CopyDstVarsDisjoint s) (hBnd : stmtMaxVarId s < startVarId) :
    IsPrimitiveCopyStmt (implementCopies s startVarId) := implementCopiesAux_primitive s startVarId hDisj hBnd

end Slinky.Builder
