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
public import Slinky.Builder.Alias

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
  rcases a with ⟨amin, amax⟩; rcases b with ⟨bmin, bmax⟩
  simp only [intervalExprBeq, Bool.and_eq_true] at h
  rw [optExprBeq_eq_true_imp h.1, optExprBeq_eq_true_imp h.2]

theorem dimExprBeq_eq_true_imp {a b : DimExpr} (h : dimExprBeq a b = true) : a = b := by
  rcases a with ⟨ab, as, af⟩; rcases b with ⟨bb, bs, bf⟩
  simp only [dimExprBeq, Bool.and_eq_true] at h
  rw [intervalExprBeq_eq_true_imp h.1.1, optExprBeq_eq_true_imp h.1.2, optExprBeq_eq_true_imp h.2]

theorem dimExprListBeq_eq_true_imp : ∀ {a b : List DimExpr}, dimExprListBeq a b = true → a = b
  | [], [], _ => rfl
  | _ :: _, [], h => by simp [dimExprListBeq] at h
  | [], _ :: _, h => by simp [dimExprListBeq] at h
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
mutual

theorem evalExpr_env_congr_mentions (fnEnv : PureExprEnv) (taskDone : TaskId → Bool) :
    ∀ (e : Expr) (env₁ env₂ : Env) (st : RuntimeState),
      (∀ v, exprMentionsVar v e = true → env₁ v = env₂ v) →
      evalExpr fnEnv taskDone env₁ st e = evalExpr fnEnv taskDone env₂ st e
  | .var sym, env₁, env₂, st, hAg => by
    simp only [evalExpr, hAg sym (by simp [exprMentionsVar])]
  | .bufField sym field, env₁, env₂, st, hAg => by
    have hEq : env₁ sym = env₂ sym := hAg sym (by simp [exprMentionsVar])
    simp only [evalExpr, Env.lookupBuf, hEq]
  | .const _, _, _, _, _ => by simp only [evalExpr]
  | .constBuf _, _, _, _, _ => by simp only [evalExpr]
  | .letE lets body, env₁, env₂, st, hAg => by
    have hL := evalLetExprBindings_env_congr_mentions fnEnv taskDone lets env₁ env₂ st
      (fun v hv => hAg v (by simp [exprMentionsVar, hv]))
      (fun v => exprMentionsVar v body = true)
      (fun v hv => hAg v (by simp [exprMentionsVar, hv]))
    simp only [evalExpr]
    cases h1 : evalLetExprBindings fnEnv taskDone env₁ st lets with
    | error e1 =>
      cases h2 : evalLetExprBindings fnEnv taskDone env₂ st lets with
      | error e2 => simp only [h1, h2] at hL; rw [hL]
      | ok p2 => simp [h1, h2] at hL
    | ok p1 =>
      cases h2 : evalLetExprBindings fnEnv taskDone env₂ st lets with
      | error e2 => simp [h1, h2] at hL
      | ok p2 =>
        simp only [h1, h2] at hL
        rcases hL with ⟨hStEq, hEnvEq⟩
        simp only [bind, Except.bind, hStEq]
        exact evalExpr_env_congr_mentions fnEnv taskDone body p1.1 p2.1 p2.2
          (fun v hv => hEnvEq v (Or.inl hv))
  | .binOp op a b, env₁, env₂, st, hAg => by
    have hA := evalExpr_env_congr_mentions fnEnv taskDone a env₁ env₂ st
      (fun v hv => hAg v (by simp [exprMentionsVar, hv]))
    simp only [evalExpr, hA]
    cases evalExpr fnEnv taskDone env₂ st a with
    | error _ => rfl
    | ok p₁ =>
      simp only [bind, Except.bind,
        evalExpr_env_congr_mentions fnEnv taskDone b env₁ env₂ p₁.2
          (fun v hv => hAg v (by simp [exprMentionsVar, hv]))]
  | .not a, env₁, env₂, st, hAg => by
    simp only [evalExpr, evalExpr_env_congr_mentions fnEnv taskDone a env₁ env₂ st
      (fun v hv => hAg v (by simp [exprMentionsVar, hv]))]
  | .select c t f, env₁, env₂, st, hAg => by
    have hC := evalExpr_env_congr_mentions fnEnv taskDone c env₁ env₂ st
      (fun v hv => hAg v (by simp [exprMentionsVar, hv]))
    simp only [evalExpr, hC]
    cases evalExpr fnEnv taskDone env₂ st c with
    | error _ => rfl
    | ok p₁ =>
      simp only [bind, Except.bind]
      split
      · exact evalExpr_env_congr_mentions fnEnv taskDone t env₁ env₂ p₁.2
          (fun v hv => hAg v (by simp [exprMentionsVar, hv]))
      · exact evalExpr_env_congr_mentions fnEnv taskDone f env₁ env₂ p₁.2
          (fun v hv => hAg v (by simp [exprMentionsVar, hv]))
  | .call fnId args, env₁, env₂, st, hAg => by
    simp only [evalExpr, evalIntExprList_env_congr_mentions fnEnv taskDone args env₁ env₂ st
      (fun v hv => hAg v (by simpa [exprMentionsVar] using hv))]
  | .intrinsic fn args, env₁, env₂, st, hAg => by
    have hOptAg : ∀ v, exprMentionsVarOptList v args = true → env₁ v = env₂ v := fun v hv =>
      hAg v (by simpa [exprMentionsVar] using hv)
    cases fn with
    | abs =>
      cases args with
      | cons o rest =>
        cases o with
        | some e =>
          cases rest with
          | nil =>
            simp only [evalExpr, evalExpr_env_congr_mentions fnEnv taskDone e env₁ env₂ st
              (fun v hv => hOptAg v (by simp [exprMentionsVarOptList, hv]))]
          | cons _ _ => simp only [evalExpr]
        | none => simp only [evalExpr]
      | nil => simp only [evalExpr]
    | andThen =>
      simp only [evalExpr]
      exact evalShortCircuit_env_congr_mentions fnEnv taskDone args true env₁ env₂ st hOptAg
    | orElse =>
      simp only [evalExpr]
      exact evalShortCircuit_env_congr_mentions fnEnv taskDone args false env₁ env₂ st hOptAg
    | bufferAt =>
      cases args with
      | cons o rest =>
        cases o with
        | some e0 =>
          cases e0 with
          | var sym =>
            have hSym : env₁ sym = env₂ sym :=
              hOptAg sym (by simp [exprMentionsVarOptList, exprMentionsVar])
            have hRest : ∀ v, exprMentionsVarOptList v rest = true → env₁ v = env₂ v := fun v hv =>
              hOptAg v (by simp [exprMentionsVarOptList, hv])
            simp only [evalExpr, Env.lookupBuf, hSym,
              evalOptIntExprList_env_congr_mentions fnEnv taskDone rest env₁ env₂ st hRest]
          | _ => simp only [evalExpr]
        | none => simp only [evalExpr]
      | nil => simp only [evalExpr]
    | bufferSizeBytes =>
      cases args with
      | cons o rest =>
        cases o with
        | some e0 =>
          cases e0 with
          | var sym =>
            cases rest with
            | nil =>
              have hSym : env₁ sym = env₂ sym :=
                hOptAg sym (by simp [exprMentionsVarOptList, exprMentionsVar])
              simp only [evalExpr, Env.lookupBuf, hSym]
            | cons _ _ => simp only [evalExpr]
          | _ => simp only [evalExpr]
        | none => simp only [evalExpr]
      | nil => simp only [evalExpr]
    | validateBuffer =>
      cases args with
      | cons o rest =>
        cases o with
        | some e0 =>
          cases e0 with
          | var sym =>
            cases rest with
            | nil =>
              have hSym : env₁ sym = env₂ sym :=
                hOptAg sym (by simp [exprMentionsVarOptList, exprMentionsVar])
              simp only [evalExpr, Env.lookupBuf, hSym]
            | cons _ _ => simp only [evalExpr]
          | _ => simp only [evalExpr]
        | none => simp only [evalExpr]
      | nil => simp only [evalExpr]
    | free =>
      cases args with
      | cons o rest =>
        cases o with
        | some e0 =>
          cases e0 with
          | var sym =>
            cases rest with
            | nil =>
              have hSym : env₁ sym = env₂ sym :=
                hOptAg sym (by simp [exprMentionsVarOptList, exprMentionsVar])
              simp only [evalExpr, Env.lookupBuf, hSym]
            | cons _ _ => simp only [evalExpr]
          | _ => simp only [evalExpr]
        | none => simp only [evalExpr]
      | nil => simp only [evalExpr]
    | traceBegin =>
      cases args with
      | cons o rest =>
        cases o with
        | some e0 =>
          cases rest with
          | nil =>
            simp only [evalExpr, evalExpr_env_congr_mentions fnEnv taskDone e0 env₁ env₂ st
              (fun v hv => hOptAg v (by simp [exprMentionsVarOptList, hv]))]
          | cons _ _ => simp only [evalExpr]
        | none => simp only [evalExpr]
      | nil => simp only [evalExpr]
    | traceEnd =>
      cases args with
      | cons o rest =>
        cases o with
        | some e0 =>
          cases rest with
          | nil =>
            simp only [evalExpr, evalExpr_env_congr_mentions fnEnv taskDone e0 env₁ env₂ st
              (fun v hv => hOptAg v (by simp [exprMentionsVarOptList, hv]))]
          | cons _ _ => simp only [evalExpr]
        | none => simp only [evalExpr]
      | nil => simp only [evalExpr]
    | semaphoreInit =>
      cases args with
      | cons o1 rest1 =>
        cases o1 with
        | some semE =>
          cases rest1 with
          | cons o2 rest2 =>
            cases rest2 with
            | nil =>
              have hS := evalExpr_env_congr_mentions fnEnv taskDone semE env₁ env₂ st
                (fun v hv => hOptAg v (by simp [exprMentionsVarOptList, hv]))
              simp only [evalExpr, hS]
              cases evalExpr fnEnv taskDone env₂ st semE with
              | error _ => simp only [bind, Except.bind]
              | ok p₁ =>
                simp only [bind, Except.bind]
                cases p₁.1 with
                | ptr p? =>
                  cases p? with
                  | none => rfl
                  | some ptr =>
                    cases o2 with
                    | none => rfl
                    | some ce =>
                      simp only [evalExpr_env_congr_mentions fnEnv taskDone ce env₁ env₂ p₁.2
                          (fun v hv => hOptAg v (by simp [exprMentionsVarOptList, hv]))]
                | _ => rfl
            | cons _ _ => simp only [evalExpr]
          | nil => simp only [evalExpr]
        | none => simp only [evalExpr]
      | nil => simp only [evalExpr]
    | semaphoreSignal =>
      simp only [evalExpr, evalSemPairs_env_congr_mentions fnEnv taskDone .semaphoreSignal args env₁ env₂ st hOptAg]
    | semaphoreWait =>
      simp only [evalExpr, evalSemPairs_env_congr_mentions fnEnv taskDone .semaphoreWait args env₁ env₂ st hOptAg]
    | waitFor =>
      cases args with
      | nil => simp only [evalExpr]
      | cons a rest =>
        simp only [evalExpr, evalWaitForArgs_env_congr_mentions fnEnv taskDone (a :: rest) env₁ env₂ st hOptAg]

theorem evalLetExprBindings_env_congr_mentions (fnEnv : PureExprEnv) (taskDone : TaskId → Bool) :
    ∀ (lets : List (Var × Expr)) (env₁ env₂ : Env) (st : RuntimeState),
      (∀ v, exprMentionsVarLets v lets = true → env₁ v = env₂ v) →
      ∀ (P : Var → Prop),
        (∀ v, P v → env₁ v = env₂ v) →
        match evalLetExprBindings fnEnv taskDone env₁ st lets,
              evalLetExprBindings fnEnv taskDone env₂ st lets with
        | .ok (e1', s1'), .ok (e2', s2') =>
          s1' = s2' ∧ ∀ v, (P v ∨ v ∈ lets.map Prod.fst) → e1' v = e2' v
        | .error e1, .error e2 => e1 = e2
        | _, _ => False
  | [], env₁, env₂, st, _, P, hP => by
    simp only [evalLetExprBindings, List.map_nil, List.not_mem_nil, or_false]
    exact ⟨trivial, hP⟩
  | (w, e) :: rest, env₁, env₂, st, hAg, P, hP => by
    have hE := evalExpr_env_congr_mentions fnEnv taskDone e env₁ env₂ st
      (fun v hv => hAg v (by simp [exprMentionsVarLets, hv]))
    simp only [evalLetExprBindings, hE]
    cases hEv : evalExpr fnEnv taskDone env₂ st e with
    | error err => simp [bind, Except.bind]
    | ok p₁ =>
      simp only [bind, Except.bind]
      have hRest := evalLetExprBindings_env_congr_mentions fnEnv taskDone rest
        (env₁.set w p₁.1) (env₂.set w p₁.1) p₁.2
        (fun v hv => by
          by_cases hvw : v = w
          · subst hvw; simp [Env.set_same]
          · rw [Env.set_ne _ _ hvw, Env.set_ne _ _ hvw]
            exact hAg v (by simp [exprMentionsVarLets, hv]))
        (fun v => P v ∨ v = w)
        (fun v hv => by
          by_cases hvw : v = w
          · subst hvw; simp [Env.set_same]
          · rw [Env.set_ne _ _ hvw, Env.set_ne _ _ hvw]
            rcases hv with hPv | hEq
            · exact hP v hPv
            · exact absurd hEq hvw)
      cases h1 : evalLetExprBindings fnEnv taskDone (env₁.set w p₁.1) p₁.2 rest with
      | error e1 =>
        cases h2 : evalLetExprBindings fnEnv taskDone (env₂.set w p₁.1) p₁.2 rest with
        | error e2 => simp only [h1, h2] at hRest; exact hRest
        | ok p2 => simp [h1, h2] at hRest
      | ok q1 =>
        cases h2 : evalLetExprBindings fnEnv taskDone (env₂.set w p₁.1) p₁.2 rest with
        | error e2 => simp [h1, h2] at hRest
        | ok q2 =>
          simp only [h1, h2] at hRest
          refine ⟨hRest.1, fun v hv => hRest.2 v ?_⟩
          simp only [List.map_cons, List.mem_cons] at hv
          rcases hv with hPv | (rfl | hInR)
          · exact Or.inl (Or.inl hPv)
          · exact Or.inl (Or.inr rfl)
          · exact Or.inr hInR

theorem evalIntExprList_env_congr_mentions (fnEnv : PureExprEnv) (taskDone : TaskId → Bool) :
    ∀ (es : List Expr) (env₁ env₂ : Env) (st : RuntimeState),
      (∀ v, exprMentionsVarList v es = true → env₁ v = env₂ v) →
      evalIntExprList fnEnv taskDone env₁ st es = evalIntExprList fnEnv taskDone env₂ st es
  | [], _, _, _, _ => by simp only [evalIntExprList]
  | e :: rest, env₁, env₂, st, hAg => by
    have hE := evalExpr_env_congr_mentions fnEnv taskDone e env₁ env₂ st
      (fun v hv => hAg v (by simp [exprMentionsVarList, hv]))
    simp only [evalIntExprList, hE]
    cases evalExpr fnEnv taskDone env₂ st e with
    | error _ => simp only [bind, Except.bind]
    | ok p₁ =>
      simp only [bind, Except.bind]
      cases p₁.1 with
      | int x =>
        simp only [evalIntExprList_env_congr_mentions fnEnv taskDone rest env₁ env₂ p₁.2
            (fun v hv => hAg v (by simp [exprMentionsVarList, hv]))]
      | _ => rfl

theorem evalOptIntExprList_env_congr_mentions (fnEnv : PureExprEnv) (taskDone : TaskId → Bool) :
    ∀ (es : List (Option Expr)) (env₁ env₂ : Env) (st : RuntimeState),
      (∀ v, exprMentionsVarOptList v es = true → env₁ v = env₂ v) →
      evalOptIntExprList fnEnv taskDone env₁ st es = evalOptIntExprList fnEnv taskDone env₂ st es
  | [], _, _, _, _ => by simp only [evalOptIntExprList]
  | none :: rest, env₁, env₂, st, hAg => by
    simp only [evalOptIntExprList, bind, Except.bind,
      evalOptIntExprList_env_congr_mentions fnEnv taskDone rest env₁ env₂ st
        (fun v hv => hAg v (by simpa [exprMentionsVarOptList] using hv))]
  | some e :: rest, env₁, env₂, st, hAg => by
    have hE := evalExpr_env_congr_mentions fnEnv taskDone e env₁ env₂ st
      (fun v hv => hAg v (by simp [exprMentionsVarOptList, hv]))
    simp only [evalOptIntExprList, hE]
    cases evalExpr fnEnv taskDone env₂ st e with
    | error _ => simp only [bind, Except.bind]
    | ok p₁ =>
      simp only [bind, Except.bind]
      cases p₁.1 with
      | int x =>
        simp only [evalOptIntExprList_env_congr_mentions fnEnv taskDone rest env₁ env₂ p₁.2
            (fun v hv => hAg v (by simp [exprMentionsVarOptList, hv]))]
      | _ => rfl

theorem evalShortCircuit_env_congr_mentions (fnEnv : PureExprEnv) (taskDone : TaskId → Bool) :
    ∀ (es : List (Option Expr)) (isAnd : Bool) (env₁ env₂ : Env) (st : RuntimeState),
      (∀ v, exprMentionsVarOptList v es = true → env₁ v = env₂ v) →
      evalShortCircuit fnEnv taskDone env₁ st isAnd es = evalShortCircuit fnEnv taskDone env₂ st isAnd es
  | [], _, _, _, _, _ => by simp only [evalShortCircuit]
  | none :: _, _, _, _, _, _ => by simp only [evalShortCircuit]
  | some e :: rest, isAnd, env₁, env₂, st, hAg => by
    have hE := evalExpr_env_congr_mentions fnEnv taskDone e env₁ env₂ st
      (fun v hv => hAg v (by simp [exprMentionsVarOptList, hv]))
    simp only [evalShortCircuit, hE]
    cases evalExpr fnEnv taskDone env₂ st e with
    | error _ => simp only [bind, Except.bind]
    | ok p₁ =>
      simp only [bind, Except.bind]
      split
      · rfl
      · split
        · rfl
        · exact evalShortCircuit_env_congr_mentions fnEnv taskDone rest isAnd env₁ env₂ p₁.2
            (fun v hv => hAg v (by simp [exprMentionsVarOptList, hv]))

theorem evalSemPairs_env_congr_mentions (fnEnv : PureExprEnv) (taskDone : TaskId → Bool)
    (fn : Intrinsic) :
    ∀ (es : List (Option Expr)) (env₁ env₂ : Env) (st : RuntimeState),
      (∀ v, exprMentionsVarOptList v es = true → env₁ v = env₂ v) →
      evalSemPairs fnEnv taskDone env₁ st fn es = evalSemPairs fnEnv taskDone env₂ st fn es
  | [], _, _, _, _ => by simp only [evalSemPairs]
  | none :: _, _, _, _, _ => by simp only [evalSemPairs]
  | [some _], _, _, _, _ => by simp only [evalSemPairs]
  | some semE :: countE? :: rest, env₁, env₂, st, hAg => by
    have hS := evalExpr_env_congr_mentions fnEnv taskDone semE env₁ env₂ st
      (fun v hv => hAg v (by simp [exprMentionsVarOptList, hv]))
    simp only [evalSemPairs, hS]
    cases evalExpr fnEnv taskDone env₂ st semE with
    | error _ => simp only [bind, Except.bind]
    | ok p₁ =>
      simp only [bind, Except.bind]
      cases p₁.1 with
      | ptr p? =>
        cases p? with
        | none => rfl
        | some ptr =>
          cases countE? with
          | none =>
            simp only [evalSemPairs_env_congr_mentions fnEnv taskDone fn rest env₁ env₂ p₁.2
                (fun v hv => hAg v (by simp [exprMentionsVarOptList, hv]))]
          | some ce =>
            have hC := evalExpr_env_congr_mentions fnEnv taskDone ce env₁ env₂ p₁.2
              (fun v hv => hAg v (by simp [exprMentionsVarOptList, hv]))
            simp only [hC]
            cases evalExpr fnEnv taskDone env₂ p₁.2 ce with
            | error _ => rfl
            | ok p₂ =>
              rcases p₂ with ⟨v₂, s₂⟩
              cases v₂ with
              | int n =>
                simp only [evalSemPairs_env_congr_mentions fnEnv taskDone fn rest env₁ env₂ s₂
                    (fun v hv => hAg v (by simp [exprMentionsVarOptList, hv]))]
              | _ => rfl
      | _ => rfl

theorem evalWaitForArgs_env_congr_mentions (fnEnv : PureExprEnv) (taskDone : TaskId → Bool) :
    ∀ (es : List (Option Expr)) (env₁ env₂ : Env) (st : RuntimeState),
      (∀ v, exprMentionsVarOptList v es = true → env₁ v = env₂ v) →
      evalWaitForArgs fnEnv taskDone env₁ st es = evalWaitForArgs fnEnv taskDone env₂ st es
  | [], _, _, _, _ => by simp only [evalWaitForArgs]
  | none :: _, _, _, _, _ => by simp only [evalWaitForArgs]
  | some e :: rest, env₁, env₂, st, hAg => by
    have hE := evalExpr_env_congr_mentions fnEnv taskDone e env₁ env₂ st
      (fun v hv => hAg v (by simp [exprMentionsVarOptList, hv]))
    simp only [evalWaitForArgs, hE]
    cases evalExpr fnEnv taskDone env₂ st e with
    | error _ => simp only [bind, Except.bind]
    | ok p₁ =>
      simp only [bind, Except.bind]
      rcases p₁ with ⟨v₁, s₁⟩
      cases v₁ with
      | task tid =>
        by_cases hT : taskDone tid = true
        · simp only [hT, ↓reduceIte, evalWaitForArgs_env_congr_mentions fnEnv taskDone rest env₁ env₂ s₁
            (fun v hv => hAg v (by simp [exprMentionsVarOptList, hv]))]
        · simp only [hT, evalWaitForArgs_env_congr_mentions fnEnv taskDone rest env₁ env₂ s₁
            (fun v hv => hAg v (by simp [exprMentionsVarOptList, hv]))]
      | int n =>
        by_cases hn : n = 0
        · subst hn
          simp only [evalWaitForArgs_env_congr_mentions fnEnv taskDone rest env₁ env₂ s₁
              (fun v hv => hAg v (by simp [exprMentionsVarOptList, hv]))]
        · cases n with
          | ofNat m => cases m with | zero => exact absurd rfl hn | succ _ => rfl
          | negSucc _ => rfl
      | _ => rfl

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
  unfold lowerCopyStmt
  split
  · exact Nat.le_refl _
  · split
    · exact Nat.le_refl _
    · rename_i d0 restX _
      split
      · exact Nat.le_refl _
      · split
        · have hRec := lowerCopyStmt_nxt_ge copyOp ⟨nxt⟩ srcX ⟨nxt + 1⟩ restX none (nxt + 2)
          exact Nat.le_trans (by omega : nxt ≤ nxt + 2) hRec
        · have hRec := lowerCopyStmt_nxt_ge copyOp ⟨nxt⟩ srcX ⟨nxt + 1⟩ restX (some ⟨nxt + 3⟩) (nxt + 4)
          exact Nat.le_trans (by omega : nxt ≤ nxt + 4) hRec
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
  | .async _ task body, nxt =>
    Nat.le_trans (implementCopiesAux_nxt_ge task nxt) (implementCopiesAux_nxt_ge body _)

theorem implementCopiesListAux_nxt_ge : ∀ (ss : List Stmt) (nxt : Nat), nxt ≤ (implementCopiesListAux ss nxt).2
  | [], _ => Nat.le_refl _
  | s :: rest, nxt =>
    Nat.le_trans (implementCopiesAux_nxt_ge s nxt) (implementCopiesListAux_nxt_ge rest _)

end

/-- Every buffer stored in `env` has all `coordMap` axis terms strictly below its `rank`. -/
def BufCoordMapInRange (b : BufferVal) : Prop :=
  ∀ ae ∈ b.coordMap, ∀ p ∈ ae.terms, p.1 < b.rank

def EnvCoordMapInRange (env : Env) : Prop :=
  ∀ v b, env v = some (.buf b) → BufCoordMapInRange b

theorem bufCoordMapInRange_identity (rank : Nat) :
    ∀ ae ∈ CoordMap.identity rank, ∀ p ∈ ae.terms, p.1 < rank := by
  intro ae hae p hp
  simp only [CoordMap.identity, List.mem_map, List.mem_range] at hae
  rcases hae with ⟨d, hd, rfl⟩
  simp only [AxisExpr.var, List.mem_singleton] at hp
  subst hp; exact hd

theorem bufCoordMapInRange_ofConst (cb : ConstBuffer) :
    BufCoordMapInRange (BufferVal.ofConst cb) :=
  bufCoordMapInRange_identity cb.dims.length

theorem bufCoordMapInRange_alloc (h : Heap) (dims : List DimVal) (es : Int) (st : MemoryType) :
    BufCoordMapInRange (h.alloc dims es st).2.1 :=
  bufCoordMapInRange_identity dims.length

theorem bufCoordMapInRange_cropDim {b : BufferVal} (hb : BufCoordMapInRange b)
    (d : Nat) (lo hi : Int) : BufCoordMapInRange (b.cropDim d lo hi) := by
  intro ae hae p hp
  rw [BufferVal.cropDim_rank, BufferVal.cropDim_coordMap] at *
  exact hb ae hae p hp

theorem bufCoordMapInRange_cropBuffer {b : BufferVal} (hb : BufCoordMapInRange b)
    (bounds : List (Option Int × Option Int)) : BufCoordMapInRange (b.cropBuffer bounds) := by
  unfold BufferVal.cropBuffer
  suffices ∀ (xs : List ((Option Int × Option Int) × Nat)) (cur : BufferVal),
      BufCoordMapInRange cur →
      BufCoordMapInRange (xs.foldl (fun cur ((lo?, hi?), d) =>
        if lo?.isSome || hi?.isSome then
          let old := cur.dim d; cur.cropDim d (lo?.getD old.min) (hi?.getD old.max)
        else cur) cur) from this (bounds.zipIdx) b hb
  intro xs; induction xs with
  | nil => intro _ h; exact h
  | cons hd rest ih =>
    intro cur h
    simp only [List.foldl_cons]
    apply ih
    rcases hd with ⟨⟨lo?, hi?⟩, d⟩
    split
    · exact bufCoordMapInRange_cropDim h d _ _
    · exact h

theorem bufCoordMapInRange_sliceDim {b : BufferVal} (hb : BufCoordMapInRange b)
    (d : Nat) (atVal : Int) : BufCoordMapInRange (b.sliceDim d atVal) := by
  unfold BufferVal.sliceDim
  split
  · rename_i hd
    intro ae hae p hp
    simp only [CoordMap.sliceDim, List.mem_map] at hae
    rcases hae with ⟨ae0, hae0, rfl⟩
    -- Every term emitted by `AxisExpr.sliceDim` has index `< b.dims.length - 1`.
    have hTerms : ∀ (ts : List (Nat × Int)) (acc : AxisExpr),
        (∀ q ∈ acc.terms, q.1 < b.dims.length - 1) →
        (∀ q ∈ ts, q.1 < b.dims.length) →
        ∀ q ∈ (ts.foldl (fun acc (k, s) =>
          if k == d then { acc with offset := acc.offset + s * atVal }
          else if k > d then { acc with terms := acc.terms ++ [(k - 1, s)] }
          else { acc with terms := acc.terms ++ [(k, s)] }) acc).terms,
        q.1 < b.dims.length - 1 := by
      intro ts; induction ts with
      | nil => intro acc hAcc _ q hq; exact hAcc q hq
      | cons t tr ih =>
        intro acc hAcc hTs q hq
        rcases t with ⟨k, s⟩
        simp only [List.foldl_cons] at hq
        apply ih _ _ (fun x hx => hTs x (List.mem_cons_of_mem _ hx)) q hq
        have hkLt : k < b.dims.length := hTs (k, s) List.mem_cons_self
        by_cases hkd : k = d
        · subst hkd; simpa using hAcc
        · by_cases hgt : k > d
          · simp only [beq_false_of_ne hkd, Bool.false_eq_true, ↓reduceIte, hgt]
            intro x hx; rw [List.mem_append, List.mem_singleton] at hx
            rcases hx with h1 | rfl
            · exact hAcc x h1
            · dsimp only; omega
          · simp only [beq_false_of_ne hkd, Bool.false_eq_true, ↓reduceIte, hgt]
            intro x hx; rw [List.mem_append, List.mem_singleton] at hx
            rcases hx with h1 | rfl
            · exact hAcc x h1
            · dsimp only; omega
    have hLt := hTerms ae0.terms ⟨ae0.offset, []⟩ (by simp) (hb ae0 hae0) p hp
    show p.1 < (b.dims.eraseIdx d).length
    rw [List.length_eraseIdx_of_lt hd]; exact hLt
  · exact hb

theorem bufCoordMapInRange_sliceBuffer {b : BufferVal} (hb : BufCoordMapInRange b)
    (atCoords : List (Option Int)) : BufCoordMapInRange (b.sliceBuffer atCoords) := by
  unfold BufferVal.sliceBuffer
  suffices ∀ (xs : List (Option Int × Nat)) (cur : BufferVal),
      BufCoordMapInRange cur →
      BufCoordMapInRange (xs.foldl (fun cur (at?, d) =>
        match at? with | some v => cur.sliceDim d v | none => cur) cur) from
    this (atCoords.zipIdx).reverse b hb
  intro xs; induction xs with
  | nil => intro _ h; exact h
  | cons hd rest ih =>
    intro cur h
    simp only [List.foldl_cons]
    apply ih
    rcases hd with ⟨at?, d⟩
    cases at? with
    | none => exact h
    | some v => exact bufCoordMapInRange_sliceDim h d v

theorem bufCoordMapInRange_transpose (b : BufferVal) (perm : List (Option Nat)) :
    BufCoordMapInRange (b.transpose perm) := by
  unfold BufferVal.transpose
  intro ae hae p hp
  simp only [CoordMap.composeTranspose, List.mem_map] at hae
  rcases hae with ⟨ae0, _, rfl⟩
  let finalDims := dropTrailingBroadcasts (perm.map fun p => match p with | some idx => b.dim idx | none => DimVal.broadcast)
  let effPerm := perm.take finalDims.length
  let defC (k : Nat) : Int := let dk := b.dim k; if dk.stride == 0 || dk.foldFactor > 0 then 0 else dk.min
  have hTerms : ∀ (ts : List (Nat × Int)) (acc : AxisExpr),
      (∀ q ∈ acc.terms, q.1 < finalDims.length) →
      ∀ q ∈ (ts.foldl (fun acc (k, s) =>
        let matchingNew := (effPerm.zipIdx).filterMap fun (p, newIdx) =>
          if p == some k then some (newIdx, s) else none
        if matchingNew.isEmpty then { acc with offset := acc.offset + s * defC k }
        else { acc with terms := acc.terms ++ matchingNew }) acc).terms,
      q.1 < finalDims.length := by
    intro ts; induction ts with
    | nil => intro acc hAcc q hq; exact hAcc q hq
    | cons t tr ih =>
      intro acc hAcc q hq
      rcases t with ⟨k, s⟩
      simp only [List.foldl_cons] at hq
      apply ih _ _ q hq
      split
      · exact hAcc
      · intro x hx
        rw [List.mem_append] at hx
        rcases hx with h1 | h2
        · exact hAcc x h1
        · obtain ⟨⟨p?, newIdx⟩, hMemZip, hF⟩ := List.mem_filterMap.mp h2
          split at hF
          · simp only [Option.some.injEq] at hF; subst x
            obtain ⟨i, hi, hgi⟩ := List.getElem_of_mem hMemZip
            have hi' : i < effPerm.length := by simpa using hi
            rw [List.getElem_zipIdx, Prod.mk.injEq] at hgi
            have hIdxEq : newIdx = i := by simpa using hgi.2.symm
            have hEffLe : effPerm.length ≤ finalDims.length := List.length_take_le _ _
            dsimp only; omega
          · cases hF
  exact hTerms ae0.terms ⟨ae0.offset, []⟩ (by simp) p hp

theorem bufCoordMapInRange_makeBuffer {baseVal? : Option RuntimeVal} {es : Int}
    {dims : List DimVal} {buf : BufferVal}
    (h : buildMakeBufferVal baseVal? es dims = .ok buf) :
    BufCoordMapInRange buf := by
  unfold buildMakeBufferVal at h
  cases baseVal? with
  | none =>
    simp only [Except.ok.injEq] at h; subst buf
    exact bufCoordMapInRange_identity _
  | some bv =>
    cases bv with
    | int n =>
      by_cases hn : n = 0
      · subst hn; simp only [Except.ok.injEq] at h; subst buf; exact bufCoordMapInRange_identity _
      · simp [hn] at h
    | ptr p? =>
      cases p? with
      | none => simp only [Except.ok.injEq] at h; subst buf; exact bufCoordMapInRange_identity _
      | some ptr =>
        simp only [Except.ok.injEq] at h; subst buf
        intro ae hae p hp
        simp only [List.mem_map] at hae
        rcases hae with ⟨⟨off, d⟩, _, rfl⟩
        by_cases hd : d < (dropTrailingBroadcasts dims).length
        · simp only [hd, ↓reduceIte] at hp
          split at hp
          · simp [AxisExpr.const] at hp
          · split at hp
            · simp only [AxisExpr.var, List.mem_singleton] at hp; subst hp; exact hd
            · simp only [List.mem_singleton] at hp; subst hp; exact hd
        · simp [hd, AxisExpr.const] at hp
    | _ => simp at h

theorem envCoordMapInRange_set_nonBuf {env : Env} (h : EnvCoordMapInRange env)
    (v : Var) {rv : RuntimeVal} (hNotBuf : ∀ b, rv ≠ .buf b) :
    EnvCoordMapInRange (env.set v rv) := by
  intro w b hw
  by_cases hvw : w = v
  · subst hvw; rw [Env.set_same, Option.some.injEq] at hw; exact absurd hw (hNotBuf b)
  · rw [Env.set_ne _ _ hvw] at hw; exact h w b hw

theorem envCoordMapInRange_set_buf {env : Env} (h : EnvCoordMapInRange env)
    (v : Var) {b : BufferVal} (hb : BufCoordMapInRange b) :
    EnvCoordMapInRange (env.set v (.buf b)) := by
  intro w b' hw
  by_cases hvw : w = v
  · subst hvw; rw [Env.set_same, Option.some.injEq, RuntimeVal.buf.injEq] at hw; subst hw; exact hb
  · rw [Env.set_ne _ _ hvw] at hw; exact h w b' hw

theorem envCoordMapInRange_restrict {env : Env} (h : EnvCoordMapInRange env) (vars : List Var) :
    EnvCoordMapInRange (env.restrict vars) := by
  intro w b hw
  unfold Env.restrict at hw
  split at hw
  · exact h w b hw
  · cases hw

theorem envCoordMapInRange_lookupBuf {env : Env} (h : EnvCoordMapInRange env)
    {v : Var} {b : BufferVal} (hL : env.lookupBuf v = some b) :
    BufCoordMapInRange b := by
  unfold Env.lookupBuf at hL
  cases hv : env v with
  | none => simp [hv] at hL
  | some rv =>
    rw [hv, Option.bind_some] at hL
    cases rv with
    | buf b0 =>
      simp only [RuntimeVal.asBuf?, Option.some.injEq] at hL
      subst b0; exact h v b hv
    | _ => simp [RuntimeVal.asBuf?] at hL

mutual

theorem evalExpr_preserves_bufCoordMapInRange (fnEnv : PureExprEnv) (taskDone : TaskId → Bool) :
    ∀ (e : Expr) (env : Env) (st st' : RuntimeState) (rv : RuntimeVal),
      EnvCoordMapInRange env →
      evalExpr fnEnv taskDone env st e = .ok (rv, st') →
      ∀ b, rv = .buf b → BufCoordMapInRange b
  | .var sym, env, _, _, rv, hEnv, hEv, b, hEq => by
    subst hEq
    simp only [evalExpr] at hEv
    cases hv : env sym with
    | none => simp [hv] at hEv
    | some v =>
      simp only [hv, Except.ok.injEq, Prod.mk.injEq] at hEv
      rcases hEv with ⟨rfl, _⟩; exact hEnv sym b hv
  | .constBuf cb, _, _, _, rv, _, hEv, b, hEq => by
    subst hEq
    simp only [evalExpr, Except.ok.injEq, Prod.mk.injEq, RuntimeVal.buf.injEq] at hEv
    rw [← hEv.1]; exact bufCoordMapInRange_ofConst cb
  | .letE lets body, env, st, st', rv, hEnv, hEv, b, hEq => by
    simp only [evalExpr] at hEv
    cases hL : evalLetExprBindings fnEnv taskDone env st lets with
    | error _ => simp [hL, bind, Except.bind] at hEv
    | ok p =>
      simp only [hL, bind, Except.bind] at hEv
      have hEnv' := evalLetExprBindings_preserves_envCoordMapInRange fnEnv taskDone lets env st p.1 p.2 hEnv hL
      exact evalExpr_preserves_bufCoordMapInRange fnEnv taskDone body p.1 p.2 st' rv hEnv' hEv b hEq
  | .select c t f, env, st, st', rv, hEnv, hEv, b, hEq => by
    simp only [evalExpr] at hEv
    cases hc : evalExpr fnEnv taskDone env st c with
    | error _ => simp [hc, bind, Except.bind] at hEv
    | ok p =>
      simp only [hc, bind, Except.bind] at hEv
      split at hEv
      · exact evalExpr_preserves_bufCoordMapInRange fnEnv taskDone t env p.2 st' rv hEnv hEv b hEq
      · exact evalExpr_preserves_bufCoordMapInRange fnEnv taskDone f env p.2 st' rv hEnv hEv b hEq
  | .bufField _ _, _, _, _, _, _, hEv, _, hEq => by
    simp only [evalExpr] at hEv; split at hEv <;> simp [hEq] at hEv
  | .const _, _, _, _, _, _, hEv, _, hEq => by simp [evalExpr, hEq] at hEv
  | .binOp op x y, env, st, _, _, _, hEv, _, hEq => by
    simp only [evalExpr] at hEv
    cases hx : evalExpr fnEnv taskDone env st x with | error _ => simp [hx, bind, Except.bind] at hEv | ok p1 =>
    simp only [hx, bind, Except.bind] at hEv
    cases hy : evalExpr fnEnv taskDone env p1.2 y with | error _ => simp [hy] at hEv | ok p2 =>
    simp only [hy] at hEv
    cases hOp : evalBinOp op p1.1 p2.1 with
    | error _ => simp [hOp] at hEv
    | ok r =>
      simp only [hOp, Except.ok.injEq, Prod.mk.injEq] at hEv
      rcases hEv with ⟨rfl, _⟩
      rcases p1 with ⟨v1, s1⟩; rcases p2 with ⟨v2, s2⟩
      unfold evalBinOp at hOp
      cases op <;> cases v1 <;> cases v2 <;> simp [hEq] at hOp <;> (split at hOp <;> simp at hOp)
  | .not x, env, st, _, _, _, hEv, _, hEq => by
    simp only [evalExpr] at hEv
    cases hx : evalExpr fnEnv taskDone env st x with | error _ => simp [hx, bind, Except.bind] at hEv | ok p1 =>
    simp [hx, bind, Except.bind, hEq] at hEv
  | .call fnId args, env, st, _, _, _, hEv, _, hEq => by
    simp only [evalExpr] at hEv
    cases ha : evalIntExprList fnEnv taskDone env st args with
    | error _ => simp [ha, bind, Except.bind] at hEv
    | ok p1 =>
      simp only [ha, bind, Except.bind] at hEv
      cases hf : fnEnv fnId p1.1 <;> simp [hf, hEq] at hEv
  | .intrinsic fn args, env, st, _, _, _, hEv, _, hEq => by
    cases fn with
    | abs =>
      cases args with | nil => simp [evalExpr] at hEv | cons o r =>
      cases o with | none => simp [evalExpr] at hEv | some e =>
      cases r with | cons _ _ => simp [evalExpr] at hEv | nil =>
      simp only [evalExpr] at hEv
      cases he : evalExpr fnEnv taskDone env st e with | error _ => simp [he, bind, Except.bind] at hEv | ok p =>
      simp only [he, bind, Except.bind] at hEv
      rcases p with ⟨vp, sp⟩
      cases vp <;> simp [hEq] at hEv
    | andThen =>
      simp only [evalExpr] at hEv
      have := evalShortCircuit_returns_int fnEnv taskDone args true env st _ _ hEv; rw [hEq] at this; cases this.choose_spec
    | orElse =>
      simp only [evalExpr] at hEv
      have := evalShortCircuit_returns_int fnEnv taskDone args false env st _ _ hEv; rw [hEq] at this; cases this.choose_spec
    | bufferAt =>
      cases args with | nil => simp [evalExpr] at hEv | cons o r =>
      cases o with | none => simp [evalExpr] at hEv | some e =>
      cases e with
      | var sym =>
        simp only [evalExpr] at hEv
        cases hL : env.lookupBuf sym with
        | none => simp [hL] at hEv
        | some _ =>
          simp only [hL] at hEv
          cases ho : evalOptIntExprList fnEnv taskDone env st r with
          | error _ => simp [ho, bind, Except.bind] at hEv
          | ok p => simp [ho, bind, Except.bind, hEq] at hEv
      | _ => simp [evalExpr] at hEv
    | bufferSizeBytes | validateBuffer =>
      cases args with | nil => simp [evalExpr] at hEv | cons o r =>
      cases o with | none => simp [evalExpr] at hEv | some e =>
      cases e with
      | var sym =>
        cases r with | cons _ _ => simp [evalExpr] at hEv | nil =>
        simp only [evalExpr] at hEv
        split at hEv <;> simp [hEq] at hEv
      | _ => simp [evalExpr] at hEv
    | free =>
      cases args with | nil => simp [evalExpr] at hEv | cons o r =>
      cases o with | none => simp [evalExpr] at hEv | some e =>
      cases e with
      | var sym =>
        cases r with | cons _ _ => simp [evalExpr] at hEv | nil =>
        simp only [evalExpr] at hEv
        cases hL : env.lookupBuf sym with
        | none => simp [hL] at hEv
        | some b0 =>
          simp only [hL] at hEv
          cases hB : b0.backing with
          | alloc id =>
            simp only [hB] at hEv
            cases hf : st.heap.free id <;> simp [hf, hEq] at hEv
          | const _ => simp [hB] at hEv
          | none => simp [hB, hEq] at hEv
      | _ => simp [evalExpr] at hEv
    | traceBegin =>
      cases args with | nil => simp [evalExpr] at hEv | cons o r =>
      cases o with | none => simp [evalExpr] at hEv | some e =>
      cases r with | cons _ _ => simp [evalExpr] at hEv | nil =>
      simp only [evalExpr] at hEv
      cases he : evalExpr fnEnv taskDone env st e with | error _ => simp [he, bind, Except.bind] at hEv | ok p =>
      simp only [he, bind, Except.bind] at hEv
      rcases p with ⟨vp, sp⟩
      split at hEv <;> simp [hEq] at hEv
    | traceEnd =>
      cases args with | nil => simp [evalExpr] at hEv | cons o r =>
      cases o with | none => simp [evalExpr] at hEv | some e =>
      cases r with | cons _ _ => simp [evalExpr] at hEv | nil =>
      simp only [evalExpr] at hEv
      cases he : evalExpr fnEnv taskDone env st e with | error _ => simp [he, bind, Except.bind] at hEv | ok p =>
      simp only [he, bind, Except.bind] at hEv
      rcases p with ⟨vp, sp⟩
      cases vp <;> simp [hEq] at hEv
    | semaphoreInit =>
      cases args with | nil => simp [evalExpr] at hEv | cons o1 r1 =>
      cases o1 with | none => simp [evalExpr] at hEv | some e1 =>
      cases r1 with | nil => simp [evalExpr] at hEv | cons o2 r2 =>
      cases r2 with | cons _ _ => simp [evalExpr] at hEv | nil =>
      simp only [evalExpr] at hEv
      cases he1 : evalExpr fnEnv taskDone env st e1 with | error _ => simp [he1, bind, Except.bind] at hEv | ok p1 =>
      simp only [he1, bind, Except.bind] at hEv
      rcases p1 with ⟨v1, s1⟩
      cases v1 with
      | ptr pt =>
        cases pt with
        | none => simp at hEv
        | some ptr =>
          cases o2 with
          | none => simp [hEq] at hEv
          | some e2 =>
            cases he2 : evalExpr fnEnv taskDone env s1 e2 with
            | error _ => simp [he2] at hEv
            | ok p2 =>
              simp only [he2] at hEv
              rcases p2 with ⟨v2, s2⟩
              cases v2 <;> simp [hEq] at hEv
      | _ => simp at hEv
    | semaphoreSignal =>
      simp only [evalExpr] at hEv
      cases hs : evalSemPairs fnEnv taskDone env st .semaphoreSignal args <;> simp [hs, bind, Except.bind, hEq] at hEv
    | semaphoreWait =>
      simp only [evalExpr] at hEv
      cases hs : evalSemPairs fnEnv taskDone env st .semaphoreWait args with
      | error _ => simp [hs, bind, Except.bind] at hEv
      | ok p => simp only [hs, bind, Except.bind] at hEv; split at hEv <;> simp [hEq] at hEv
    | waitFor =>
      cases args with
      | nil => simp [evalExpr] at hEv
      | cons a rest =>
        simp only [evalExpr] at hEv
        cases hw : evalWaitForArgs fnEnv taskDone env st (a :: rest) <;> simp [hw, bind, Except.bind, hEq] at hEv

theorem evalLetExprBindings_preserves_envCoordMapInRange (fnEnv : PureExprEnv) (taskDone : TaskId → Bool) :
    ∀ (lets : List (Var × Expr)) (env : Env) (st : RuntimeState) (env' : Env) (st' : RuntimeState),
      EnvCoordMapInRange env →
      evalLetExprBindings fnEnv taskDone env st lets = .ok (env', st') →
      EnvCoordMapInRange env'
  | [], env, _, env', _, hEnv, hEv => by
    simp only [evalLetExprBindings, Except.ok.injEq, Prod.mk.injEq] at hEv; rw [← hEv.1]; exact hEnv
  | (v, e) :: rest, env, st, env', st', hEnv, hEv => by
    simp only [evalLetExprBindings] at hEv
    cases he : evalExpr fnEnv taskDone env st e with
    | error _ => simp [he, bind, Except.bind] at hEv
    | ok p =>
      simp only [he, bind, Except.bind] at hEv
      have hEnv1 : EnvCoordMapInRange (env.set v p.1) := by
        cases hv : p.1 with
        | buf b =>
          exact envCoordMapInRange_set_buf hEnv v
            (evalExpr_preserves_bufCoordMapInRange fnEnv taskDone e env st p.2 p.1 hEnv he b hv)
        | _ => exact envCoordMapInRange_set_nonBuf hEnv v (fun _ hc => by cases hc)
      exact evalLetExprBindings_preserves_envCoordMapInRange fnEnv taskDone rest _ p.2 env' st' hEnv1 hEv

theorem evalShortCircuit_returns_int (fnEnv : PureExprEnv) (taskDone : TaskId → Bool) :
    ∀ (es : List (Option Expr)) (isAnd : Bool) (env : Env) (st : RuntimeState)
      (rv : RuntimeVal) (st' : RuntimeState),
      evalShortCircuit fnEnv taskDone env st isAnd es = .ok (rv, st') →
      ∃ n : Int, rv = .int n
  | [], isAnd, _, _, _, _, hEv => by
    simp only [evalShortCircuit, Except.ok.injEq, Prod.mk.injEq] at hEv; exact ⟨_, hEv.1.symm⟩
  | none :: _, _, _, _, _, _, hEv => by simp [evalShortCircuit] at hEv
  | some e :: rest, isAnd, env, st, rv, st', hEv => by
    simp only [evalShortCircuit] at hEv
    cases he : evalExpr fnEnv taskDone env st e with
    | error _ => simp [he, bind, Except.bind] at hEv
    | ok p =>
      simp only [he, bind, Except.bind] at hEv
      split at hEv
      · simp only [Except.ok.injEq, Prod.mk.injEq] at hEv; exact ⟨0, hEv.1.symm⟩
      · split at hEv
        · simp only [Except.ok.injEq, Prod.mk.injEq] at hEv; exact ⟨1, hEv.1.symm⟩
        · exact evalShortCircuit_returns_int fnEnv taskDone rest isAnd env p.2 rv st' hEv

end

/-! #### Exact Dim-0 Slicing & `execCopyStmt` Peeling Lemmas -/

theorem axisExpr_sliceDim0_eval (ae : AxisExpr) (x : Int) (xs : Coord) :
    (ae.sliceDim 0 x).eval xs = ae.eval (x :: xs) := by
  unfold AxisExpr.sliceDim AxisExpr.eval
  suffices ∀ (ts : List (Nat × Int)) (acc : AxisExpr),
      let r := ts.foldl (fun acc (k, s) =>
        if k == 0 then { acc with offset := acc.offset + s * x }
        else if k > 0 then { acc with terms := acc.terms ++ [(k - 1, s)] }
        else { acc with terms := acc.terms ++ [(k, s)] }) acc
      r.offset + r.terms.foldl (fun a (d, s) => a + s * xs.getD d 0) 0 =
        acc.offset + acc.terms.foldl (fun a (d, s) => a + s * xs.getD d 0) 0 +
        ts.foldl (fun a (d, s) => a + s * (x :: xs).getD d 0) 0 by
    have h1 := this ae.terms ⟨ae.offset, []⟩
    simpa [Int.add_assoc] using h1
  intro ts
  have hFoldAdd : ∀ (l : List (Nat × Int)) (f : Nat × Int → Int) (z : Int),
      l.foldl (fun a p => a + f p) z = z + l.foldl (fun a p => a + f p) 0 := by
    intro l f; induction l with
    | nil => intro z; simp
    | cons hd tl ih =>
      intro z; simp only [List.foldl_cons, Int.zero_add]
      rw [ih (z + f hd), ih (f hd), Int.add_assoc]
  induction ts with
  | nil => intro acc; simp
  | cons hd tl ih =>
    intro acc
    rcases hd with ⟨k, s⟩
    simp only [List.foldl_cons]
    rw [ih]
    cases k with
    | zero =>
      simp only [beq_self_eq_true, ↓reduceIte, List.getD_eq_getElem?_getD,
        List.getElem?_cons_zero, Option.getD_some, Int.zero_add]
      rw [hFoldAdd tl (fun p => p.2 * (x :: xs)[p.1]?.getD 0) (s * x)]
      omega
    | succ k' =>
      have hne : (k' + 1 == 0) = false := beq_false_of_ne (Nat.succ_ne_zero k')
      have hgt : k' + 1 > 0 := Nat.succ_pos k'
      simp only [hne, Bool.false_eq_true, ↓reduceIte, hgt, Nat.add_sub_cancel,
        List.foldl_append, List.foldl_cons, List.foldl_nil,
        List.getD_eq_getElem?_getD, List.getElem?_cons_succ, Int.zero_add]
      rw [hFoldAdd tl (fun p => p.2 * (x :: xs)[p.1]?.getD 0) (s * xs[k']?.getD 0)]
      omega

theorem sliceDim0_toAllocCoord {b : BufferVal} (hRange : BufCoordMapInRange b) (x : Int) (xs : Coord) :
    (b.sliceDim 0 x).toAllocCoord xs = b.toAllocCoord (x :: xs) := by
  unfold BufferVal.sliceDim BufferVal.toAllocCoord
  split
  · simp only [CoordMap.eval, CoordMap.sliceDim, List.map_map]
    apply List.map_congr_left
    intro ae _
    exact axisExpr_sliceDim0_eval ae x xs
  · rename_i hNotLt
    have hRank0 : b.rank = 0 := by unfold BufferVal.rank; omega
    simp only [CoordMap.eval]
    apply List.map_congr_left
    intro ae hae
    have hTermsNil : ae.terms = [] := by
      cases ht : ae.terms with
      | nil => rfl
      | cons p _ =>
        have := hRange ae hae p (by rw [ht]; exact List.mem_cons_self)
        omega
    simp [AxisExpr.eval, hTermsNil]

theorem sliceDim0_containsCoord_and_backing {b : BufferVal} (x : Int) (xs : Coord) :
    (!(b.sliceDim 0 x).isNull && (b.sliceDim 0 x).containsCoord xs) =
      (!b.isNull && b.containsCoord (x :: xs)) := by
  unfold BufferVal.sliceDim BufferVal.isNull BufferVal.containsCoord
  cases hDims : b.dims with
  | nil =>
    simp [hDims]
  | cons d0 rest =>
    simp only [List.length_cons, Nat.zero_lt_succ, ↓reduceDIte, List.getElem_cons_zero,
      List.eraseIdx_cons_zero]
    -- Helper: `(rest.zipIdx 1).all (fun (d, i) => d.contains ((x :: xs)[i]?.getD 0)) = ...`
    have hTail : ∀ (k : Nat) (ds : List DimVal),
        (ds.zipIdx (k + 1)).all (fun p => p.1.contains ((x :: xs)[p.2]?.getD 0)) =
        (ds.zipIdx k).all (fun p => p.1.contains (xs[p.2]?.getD 0)) := by
      intro k ds; induction ds generalizing k with
      | nil => rfl
      | cons d dr ih =>
        simp only [List.zipIdx_cons, List.all_cons, List.getElem?_cons_succ]
        rw [ih (k + 1)]
    have hZ : ((d0 :: rest).zipIdx).all (fun p => p.1.contains ((x :: xs).getD p.2 0)) =
        (d0.contains x && (rest.zipIdx).all (fun p => p.1.contains (xs.getD p.2 0))) := by
      simp only [List.zipIdx_cons, List.all_cons, List.getD_eq_getElem?_getD,
        List.getElem?_cons_zero, Option.getD_some, Nat.zero_add]
      exact congrArg (d0.contains x && ·) (hTail 0 rest)
    rw [hZ]
    by_cases hC0 : d0.contains x = true
    · simp [hC0]
    · simp [hC0, BufBacking.isNone]

theorem sliceDim0_readBuf (h : Heap) {b : BufferVal} (hRange : BufCoordMapInRange b)
    (x : Int) (xs : Coord) :
    h.readBuf (b.sliceDim 0 x) xs = h.readBuf b (x :: xs) := by
  have hCB := sliceDim0_containsCoord_and_backing (b := b) x xs
  unfold Heap.readBuf
  by_cases hOk : (!b.isNull && b.containsCoord (x :: xs)) = true
  · rw [hOk] at hCB
    simp only [Bool.and_eq_true, Bool.not_eq_true'] at hOk hCB
    simp only [hCB.2, hOk.2, Bool.not_true, Bool.false_eq_true, ↓reduceIte,
      sliceDim0_toAllocCoord hRange x xs]
    -- `backing` of `b.sliceDim 0 x` equals `b.backing` since `!(b.sliceDim 0 x).isNull`.
    have hBackEq : (b.sliceDim 0 x).backing = b.backing := by
      unfold BufferVal.isNull at hCB
      unfold BufferVal.sliceDim at hCB ⊢
      split
      · rename_i hd
        by_cases hC0 : b.dims[0].contains x = true
        · simp [hC0]
        · exfalso; simp [hd, hC0, BufBacking.isNone] at hCB
      · rfl
    rw [hBackEq]
  · rw [Bool.not_eq_true] at hOk
    rw [hOk] at hCB
    cases hB1 : b.containsCoord (x :: xs) <;> cases hB2 : (b.sliceDim 0 x).containsCoord xs
    · simp
    · have hNull2 : (b.sliceDim 0 x).isNull = true := by
        cases h0 : (b.sliceDim 0 x).isNull <;> simp [h0, hB2] at hCB ⊢
      have hBack2 : (b.sliceDim 0 x).backing = .none := by
        unfold BufferVal.isNull BufBacking.isNone at hNull2
        cases h1 : (b.sliceDim 0 x).backing <;> simp [h1] at hNull2 ⊢
      simp [hBack2]
    · have hNull1 : b.isNull = true := by
        cases h0 : b.isNull <;> simp [h0, hB1] at hOk ⊢
      have hBack1 : b.backing = .none := by
        unfold BufferVal.isNull BufBacking.isNone at hNull1
        cases h1 : b.backing <;> simp [h1] at hNull1 ⊢
      simp [hBack1]
    · have hNull1 : b.isNull = true := by
        cases h0 : b.isNull <;> simp [h0, hB1] at hOk ⊢
      have hNull2 : (b.sliceDim 0 x).isNull = true := by
        cases h0 : (b.sliceDim 0 x).isNull <;> simp [h0, hB2] at hCB ⊢
      have hBack1 : b.backing = .none := by
        unfold BufferVal.isNull BufBacking.isNone at hNull1
        cases h1 : b.backing <;> simp [h1] at hNull1 ⊢
      have hBack2 : (b.sliceDim 0 x).backing = .none := by
        unfold BufferVal.isNull BufBacking.isNone at hNull2
        cases h1 : (b.sliceDim 0 x).backing <;> simp [h1] at hNull2 ⊢
      simp [hBack1, hBack2]

theorem sliceDim0_writeBuf (h : Heap) {b : BufferVal} (hRange : BufCoordMapInRange b)
    (x : Int) (xs : Coord) (v : Val) :
    h.writeBuf (b.sliceDim 0 x) xs v = h.writeBuf b (x :: xs) v := by
  have hCB := sliceDim0_containsCoord_and_backing (b := b) x xs
  unfold Heap.writeBuf
  by_cases hOk : (!b.isNull && b.containsCoord (x :: xs)) = true
  · rw [hOk] at hCB
    simp only [Bool.and_eq_true, Bool.not_eq_true'] at hOk hCB
    simp only [hCB.2, hOk.2, Bool.not_true, Bool.false_eq_true, ↓reduceIte,
      sliceDim0_toAllocCoord hRange x xs]
    have hBackEq : (b.sliceDim 0 x).backing = b.backing := by
      unfold BufferVal.isNull at hCB
      unfold BufferVal.sliceDim at hCB ⊢
      split
      · rename_i hd
        by_cases hC0 : b.dims[0].contains x = true
        · simp [hC0]
        · exfalso; simp [hd, hC0, BufBacking.isNone] at hCB
      · rfl
    rw [hBackEq]
  · rw [Bool.not_eq_true] at hOk
    rw [hOk] at hCB
    cases hB1 : b.containsCoord (x :: xs) <;> cases hB2 : (b.sliceDim 0 x).containsCoord xs
    · simp
    · have hNull2 : (b.sliceDim 0 x).isNull = true := by
        cases h0 : (b.sliceDim 0 x).isNull <;> simp [h0, hB2] at hCB ⊢
      have hBack2 : (b.sliceDim 0 x).backing = .none := by
        unfold BufferVal.isNull BufBacking.isNone at hNull2
        cases h1 : (b.sliceDim 0 x).backing <;> simp [h1] at hNull2 ⊢
      simp [hBack2]
    · have hNull1 : b.isNull = true := by
        cases h0 : b.isNull <;> simp [h0, hB1] at hOk ⊢
      have hBack1 : b.backing = .none := by
        unfold BufferVal.isNull BufBacking.isNone at hNull1
        cases h1 : b.backing <;> simp [h1] at hNull1 ⊢
      simp [hBack1]
    · have hNull1 : b.isNull = true := by
        cases h0 : b.isNull <;> simp [h0, hB1] at hOk ⊢
      have hNull2 : (b.sliceDim 0 x).isNull = true := by
        cases h0 : (b.sliceDim 0 x).isNull <;> simp [h0, hB2] at hCB ⊢
      have hBack1 : b.backing = .none := by
        unfold BufferVal.isNull BufBacking.isNone at hNull1
        cases h1 : b.backing <;> simp [h1] at hNull1 ⊢
      have hBack2 : (b.sliceDim 0 x).backing = .none := by
        unfold BufferVal.isNull BufBacking.isNone at hNull2
        cases h1 : (b.sliceDim 0 x).backing <;> simp [h1] at hNull2 ⊢
      simp [hBack1, hBack2]

theorem bindOutputCoords_cons_cons (env : Env) (d0 : Var) (restX : List Var) (x : Int) (xs : Coord) :
    bindOutputCoords env (d0 :: restX) (x :: xs) =
      bindOutputCoords (env.set d0 (.int x)) restX xs := by
  unfold bindOutputCoords
  simp only [List.zipIdx_cons, List.foldl_cons, List.getD_eq_getElem?_getD,
    List.getElem?_cons_zero, Option.getD_some, Nat.zero_add]
  suffices ∀ (k : Nat) (vs : List Var) (e : Env),
      (vs.zipIdx (k + 1)).foldl (fun acc (v, i) => acc.set v (.int ((x :: xs)[i]?.getD 0))) e =
      (vs.zipIdx k).foldl (fun acc (v, i) => acc.set v (.int (xs[i]?.getD 0))) e from
    this 0 restX (env.set d0 (.int x))
  intro k vs; induction vs generalizing k with
  | nil => intro _; rfl
  | cons v vr ih =>
    intro e
    simp only [List.zipIdx_cons, List.foldl_cons, List.getElem?_cons_succ]
    exact ih (k + 1) _

theorem bindOutputCoords_cons_nil (env : Env) (d0 : Var) (restX : List Var) :
    bindOutputCoords env (d0 :: restX) [] =
      bindOutputCoords (env.set d0 (.int 0)) restX [] := by
  unfold bindOutputCoords
  simp only [List.zipIdx_cons, List.foldl_cons, List.getD_eq_getElem?_getD,
    List.getElem?_nil, Option.getD_none, Nat.zero_add]
  suffices ∀ (k : Nat) (vs : List Var) (e : Env),
      (vs.zipIdx (k + 1)).foldl (fun acc (v, i) => acc.set v (.int (([] : Coord)[i]?.getD 0))) e =
      (vs.zipIdx k).foldl (fun acc (v, i) => acc.set v (.int (([] : Coord)[i]?.getD 0))) e from
    this 0 restX (env.set d0 (.int 0))
  intro k vs; induction vs generalizing k with
  | nil => intro _; rfl
  | cons v vr ih =>
    intro e
    simp only [List.zipIdx_cons, List.foldl_cons, List.getElem?_nil, Option.getD_none]
    exact ih (k + 1) _

theorem loopIters_step1_eq_elements (iv : Interval) :
    loopIters iv 1 = some iv.elements := by
  unfold loopIters Interval.elements
  simp only [beq_iff_eq, Int.one_ne_zero, ↓reduceIte, Int.zero_lt_one, Int.ediv_one, Int.mul_one]
  by_cases hle : iv.min ≤ iv.max
  · simp [hle]
  · simp [hle]

/-- Helper: `List.foldlM` on `xs.flatMap f` splits into nested `foldlM`s. -/
theorem foldlM_flatMap_except {α β σ ε : Type} (g : σ → β → Except ε σ) (f : α → List β) :
    ∀ (xs : List α) (s : σ),
      (xs.flatMap f).foldlM g s = xs.foldlM (fun cur a => (f a).foldlM g cur) s
  | [], s => by simp [pure, Except.pure]
  | a :: rest, s => by
    simp only [List.flatMap_cons, List.foldlM_append, List.foldlM_cons, bind, Except.bind]
    cases (f a).foldlM g s with
    | error _ => rfl
    | ok s1 => exact foldlM_flatMap_except g f rest s1

/-- Helper: `List.foldlM` on `xs.map f` equals `xs.foldlM (fun cur a => g cur (f a))`. -/
theorem foldlM_map_except {α β σ ε : Type} (g : σ → β → Except ε σ) (f : α → β) :
    ∀ (xs : List α) (s : σ),
      (xs.map f).foldlM g s = xs.foldlM (fun cur a => g cur (f a)) s
  | [], _ => rfl
  | a :: rest, s => by
    simp only [List.map_cons, List.foldlM_cons, bind, Except.bind]
    cases g s (f a) with
    | error _ => rfl
    | ok s1 => exact foldlM_map_except g f rest s1

/-- Congruence for `List.foldlM` on `Except`: pointwise equal step functions on list elements
    produce identical results. -/
theorem foldlM_congr_except {α σ ε : Type} {f g : σ → α → Except ε σ} :
    ∀ (xs : List α) (s : σ),
      (∀ a ∈ xs, ∀ cur, f cur a = g cur a) →
      xs.foldlM f s = xs.foldlM g s
  | [], _, _ => rfl
  | a :: rest, s, hEq => by
    simp only [List.foldlM_cons, bind, Except.bind]
    rw [hEq a List.mem_cons_self s]
    cases g s a with
    | error _ => rfl
    | ok s1 => exact foldlM_congr_except rest s1 (fun b hb => hEq b (List.mem_cons_of_mem _ hb))

/-- Helper: `EvalLoopIters` on a deterministic body that always returns `.ok` via a step function `stepF`
    holds iff `iters.foldlM stepF st = .ok st'`. -/
theorem evalLoopIters_of_step {rtEnv : RuntimeOpEnv} {env : Env} {sym : Var} {body : Stmt}
    {stepF : RuntimeState → Int → Except EvalError RuntimeState}
    (hBody : ∀ (i : Int) (curSt : RuntimeState) (out : EvalOutcome),
      EvalStmt rtEnv (env.set sym (.int i)) curSt body out ↔
      ∃ nextSt, stepF curSt i = .ok nextSt ∧ out = .ok nextSt) :
    ∀ (iters : List Int) (st : RuntimeState) (out : EvalOutcome),
      EvalLoopIters rtEnv env st sym body iters out ↔
      ∃ st', iters.foldlM stepF st = .ok st' ∧ out = .ok st'
  | [], st, out => by
    constructor
    · intro h; cases h; exact ⟨st, rfl, rfl⟩
    · rintro ⟨st', hFold, rfl⟩
      simp only [List.foldlM_nil, pure, Except.pure, Except.ok.injEq] at hFold
      subst hFold; exact EvalLoopIters.nil ..
  | i :: rest, st, out => by
    constructor
    · intro h
      cases h with
      | cons_ok h1 h2 =>
        obtain ⟨st1, hStep, hEq⟩ := (hBody i st _).mp h1
        injection hEq with hStEq
        rw [hStEq] at h2
        obtain ⟨st', hFold, hOut⟩ := (evalLoopIters_of_step hBody rest st1 out).mp h2
        exact ⟨st', by simp [List.foldlM_cons, bind, Except.bind, hStep, hFold], hOut⟩
      | cons_fail h1 =>
        obtain ⟨_, _, hEq⟩ := (hBody i st _).mp h1
        cases hEq
    · rintro ⟨st', hFold, rfl⟩
      simp only [List.foldlM_cons, bind, Except.bind] at hFold
      cases hS : stepF st i with
      | error _ => simp [hS] at hFold
      | ok st1 =>
        simp only [hS] at hFold
        exact EvalLoopIters.cons_ok ((hBody i st _).mpr ⟨st1, hS, rfl⟩)
          ((evalLoopIters_of_step hBody rest st1 (.ok st')).mpr ⟨st', hFold, rfl⟩)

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
    (env : Env) (st : RuntimeState)
    (src : BufferVal) (srcX : List Expr) (dst : BufferVal) (dstX : List Var)
    (pad? : Option BufferVal) :
    execCopyStmt fnEnv taskDone env st src srcX dst dstX pad? =
      if dst.isEmpty || dst.isNull then .ok st
      else (Box.allCoords dst.domain).foldlM
        (copyCoordStep fnEnv taskDone env src srcX dst dstX pad?) st := rfl

theorem bindOutputCoords_env_congr {env₁ env₂ : Env} {dstX : List Var} {c : Coord} {v : Var}
    (h : env₁ v = env₂ v) :
    bindOutputCoords env₁ dstX c v = bindOutputCoords env₂ dstX c v := by
  unfold bindOutputCoords
  suffices ∀ (ps : List (Var × Nat)) (e1 e2 : Env), e1 v = e2 v →
      ps.foldl (fun acc (w, i) => acc.set w (.int (c.getD i 0))) e1 v =
      ps.foldl (fun acc (w, i) => acc.set w (.int (c.getD i 0))) e2 v from
    this (dstX.zipIdx) env₁ env₂ h
  intro ps; induction ps with
  | nil => intro _ _ h0; exact h0
  | cons hd tl ih =>
    intro e1 e2 h0; rcases hd with ⟨w, i⟩; simp only [List.foldl_cons]
    apply ih; by_cases hvw : v = w
    · subst hvw; simp [Env.set_same]
    · rw [Env.set_ne _ _ hvw, Env.set_ne _ _ hvw]; exact h0

theorem execCopyStmt_env_congr (fnEnv : PureExprEnv) (taskDone : TaskId → Bool)
    {env₁ env₂ : Env} (st : RuntimeState)
    (src : BufferVal) (srcX : List Expr) (dst : BufferVal) (dstX : List Var)
    (pad? : Option BufferVal)
    (hAg : ∀ v, exprMentionsVarList v srcX = true → env₁ v = env₂ v) :
    execCopyStmt fnEnv taskDone env₁ st src srcX dst dstX pad? =
    execCopyStmt fnEnv taskDone env₂ st src srcX dst dstX pad? := by
  simp only [execCopyStmt_eq_copyCoordStep]
  split
  · rfl
  · apply foldlM_congr_except
    intro c _ curSt
    unfold copyCoordStep; dsimp only
    have hEv := evalIntExprList_env_congr_mentions fnEnv taskDone srcX
      (bindOutputCoords env₁ dstX c) (bindOutputCoords env₂ dstX c) curSt
      (fun v hv => bindOutputCoords_env_congr (hAg v hv))
    rw [hEv]

theorem copyCoordStep_sliceDim0 (fnEnv : PureExprEnv) (taskDone : TaskId → Bool)
    {env envLoop : Env} {srcBuf dstBuf : BufferVal} {srcX : List Expr}
    {d0 : Var} {restX : List Var} {padBuf? : Option BufferVal}
    (hDstR : BufCoordMapInRange dstBuf)
    (hPadR : ∀ pb, padBuf? = some pb → BufCoordMapInRange pb)
    (hEnvLoop : ∀ v, exprMentionsVarList v srcX = true → envLoop v = env v)
    (x : Int) (xs : Coord) (curSt : RuntimeState)
    (hRank0 : dstBuf.dims = [] → x = 0 ∧ xs = []) :
    copyCoordStep fnEnv taskDone (envLoop.set d0 (.int x))
      srcBuf srcX (dstBuf.sliceDim 0 x) restX (padBuf?.map (fun pb => pb.sliceDim 0 x)) curSt xs =
    copyCoordStep fnEnv taskDone env
      srcBuf srcX dstBuf (d0 :: restX) padBuf? curSt (if dstBuf.dims.isEmpty then [] else x :: xs) := by
  unfold copyCoordStep; dsimp only
  have hEnvC : ∀ v, exprMentionsVarList v srcX = true →
      bindOutputCoords (envLoop.set d0 (.int x)) restX xs v =
      bindOutputCoords env (d0 :: restX) (if dstBuf.dims.isEmpty then [] else x :: xs) v := by
    intro v hv
    cases hD : dstBuf.dims with
    | nil =>
      obtain ⟨rfl, rfl⟩ := hRank0 hD
      simp only [List.isEmpty_nil, ↓reduceIte, bindOutputCoords_cons_nil]
      apply bindOutputCoords_env_congr
      by_cases hvd : v = d0
      · subst hvd; simp [Env.set_same]
      · rw [Env.set_ne _ _ hvd, Env.set_ne _ _ hvd]; exact hEnvLoop v hv
    | cons _ _ =>
      simp only [List.isEmpty_cons, Bool.false_eq_true, ↓reduceIte, bindOutputCoords_cons_cons]
      apply bindOutputCoords_env_congr
      by_cases hvd : v = d0
      · subst hvd; simp [Env.set_same]
      · rw [Env.set_ne _ _ hvd, Env.set_ne _ _ hvd]; exact hEnvLoop v hv
  have hEvEq := evalIntExprList_env_congr_mentions fnEnv taskDone srcX
    (bindOutputCoords (envLoop.set d0 (.int x)) restX xs)
    (bindOutputCoords env (d0 :: restX) (if dstBuf.dims.isEmpty then [] else x :: xs)) curSt hEnvC
  rw [hEvEq]
  cases evalIntExprList fnEnv taskDone _ curSt srcX with
  | error _ => simp only [bind, Except.bind]
  | ok p₁ =>
    simp only [bind, Except.bind]
    have hWriteEq : ∀ v, p₁.2.heap.writeBuf (dstBuf.sliceDim 0 x) xs v =
        p₁.2.heap.writeBuf dstBuf (if dstBuf.dims.isEmpty then [] else x :: xs) v := by
      intro v
      cases hD : dstBuf.dims with
      | nil =>
        obtain ⟨rfl, rfl⟩ := hRank0 hD
        simp only [List.isEmpty_nil, ↓reduceIte]
        rw [sliceDim0_writeBuf p₁.2.heap hDstR 0 [] v]
        unfold Heap.writeBuf BufferVal.containsCoord BufferVal.toAllocCoord
        simp only [hD, List.zipIdx_nil, List.all_nil, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
        have hT : dstBuf.coordMap.eval [0] = dstBuf.coordMap.eval [] := by
          unfold CoordMap.eval; apply List.map_congr_left; intro ae hae
          have hNil : ae.terms = [] := by
            cases ht : ae.terms with | nil => rfl | cons q _ =>
            have := hDstR ae hae q (by rw [ht]; exact List.mem_cons_self)
            unfold BufferVal.rank at this; rw [hD] at this; simp at this
          simp [AxisExpr.eval, hNil]
        rw [hT]
      | cons _ _ =>
        simp only [List.isEmpty_cons, Bool.false_eq_true, ↓reduceIte]
        exact sliceDim0_writeBuf p₁.2.heap hDstR x xs v
    split
    · cases p₁.2.heap.readBuf srcBuf p₁.1 with
      | none => rfl
      | some v => simp only [hWriteEq v]
    · cases hP : padBuf? with
      | none => rfl
      | some pb =>
        simp only [Option.map_some]
        have hPbR := hPadR pb hP
        have hPadC0 : pb.containsCoord [0] = pb.containsCoord [] := by
          unfold BufferVal.containsCoord
          apply Bool.eq_iff_iff.mpr
          simp only [List.all_eq_true, Prod.forall]
          constructor <;> intro hall dm idx hmem
          · have h1 := hall dm idx hmem
            cases idx with
            | zero => simpa [List.getD_eq_getElem?_getD] using h1
            | succ _ => simpa [List.getD_eq_getElem?_getD] using h1
          · have h1 := hall dm idx hmem
            cases idx with
            | zero => simpa [List.getD_eq_getElem?_getD] using h1
            | succ _ => simpa [List.getD_eq_getElem?_getD] using h1
        have hPadCB : (!(pb.sliceDim 0 x).isNull && (pb.sliceDim 0 x).containsCoord xs) =
            (!pb.isNull && pb.containsCoord (if dstBuf.dims.isEmpty then [] else x :: xs)) := by
          rw [sliceDim0_containsCoord_and_backing x xs]
          cases hD : dstBuf.dims with
          | cons _ _ => simp
          | nil =>
            obtain ⟨rfl, rfl⟩ := hRank0 hD
            simp only [List.isEmpty_nil, ↓reduceIte, hPadC0]
        have hPadRead : p₁.2.heap.readBuf (pb.sliceDim 0 x) xs =
            p₁.2.heap.readBuf pb (if dstBuf.dims.isEmpty then [] else x :: xs) := by
          rw [sliceDim0_readBuf p₁.2.heap hPbR x xs]
          cases hD : dstBuf.dims with
          | cons _ _ => simp
          | nil =>
            obtain ⟨rfl, rfl⟩ := hRank0 hD
            simp only [List.isEmpty_nil, ↓reduceIte]
            unfold Heap.readBuf
            have hT : pb.toAllocCoord [0] = pb.toAllocCoord [] := by
              unfold BufferVal.toAllocCoord CoordMap.eval
              apply List.map_congr_left; intro ae _
              unfold AxisExpr.eval; congr 1
              suffices ∀ (ts : List (Nat × Int)) (a : Int),
                  ts.foldl (fun acc (d, s) => acc + s * ([0] : Coord).getD d 0) a =
                  ts.foldl (fun acc (d, s) => acc + s * ([] : Coord).getD d 0) a from this ae.terms 0
              intro ts; induction ts with
              | nil => intro _; rfl
              | cons q qr ih =>
                intro a; rcases q with ⟨di, si⟩; simp only [List.foldl_cons]
                cases di with
                | zero => simp only [List.getD_eq_getElem?_getD, List.getElem?_cons_zero, Option.getD_some, List.getElem?_nil, Option.getD_none]; exact ih _
                | succ _ => simp only [List.getD_eq_getElem?_getD, List.getElem?_cons_succ, List.getElem?_nil, Option.getD_none]; exact ih _
            rw [hPadC0, hT]
        rw [hPadCB]
        by_cases hIn : (!pb.isNull && pb.containsCoord (if dstBuf.dims.isEmpty then [] else x :: xs)) = true
        · simp only [hIn, ↓reduceIte, hPadRead]
          cases p₁.2.heap.readBuf pb (if dstBuf.dims.isEmpty then [] else x :: xs) with
          | none => rfl
          | some v => simp only [hWriteEq v]
        · simp only [hIn]
          rfl

theorem execCopyStmt_peelDim0 (fnEnv : PureExprEnv) (taskDone : TaskId → Bool)
    {env envLoop : Env} (st : RuntimeState)
    {srcBuf dstBuf : BufferVal} {srcX : List Expr}
    {d0 : Var} {restX : List Var} {padBuf? : Option BufferVal}
    (hDstR : BufCoordMapInRange dstBuf)
    (hPadR : ∀ pb, padBuf? = some pb → BufCoordMapInRange pb)
    (hEnvLoop : ∀ v, exprMentionsVarList v srcX = true → envLoop v = env v) :
    ((dstBuf.dim 0).bounds.elements.foldlM (fun curSt x =>
      execCopyStmt fnEnv taskDone (envLoop.set d0 (.int x)) curSt srcBuf srcX
        (dstBuf.sliceDim 0 x) restX (padBuf?.map (fun pb => pb.sliceDim 0 x))) st) =
    execCopyStmt fnEnv taskDone env st srcBuf srcX dstBuf (d0 :: restX) padBuf? := by
  cases hDims : dstBuf.dims with
  | nil =>
    have hDim0 : dstBuf.dim 0 = DimVal.broadcast := by simp [BufferVal.dim, hDims]
    have hEl0 : (dstBuf.dim 0).bounds.elements = [0] := by rw [hDim0]; decide
    have hSl0 : dstBuf.sliceDim 0 0 = dstBuf := by unfold BufferVal.sliceDim; simp [hDims]
    simp only [hEl0, List.foldlM_cons, List.foldlM_nil, execCopyStmt_eq_copyCoordStep, hSl0,
      bind, Except.bind, pure, Except.pure]
    by_cases hSkip : (dstBuf.isEmpty || dstBuf.isNull) = true
    · simp [hSkip]
    · simp only [hSkip, Bool.false_eq_true, ↓reduceIte]
      have hDom : dstBuf.domain = [] := by simp [BufferVal.domain, hDims]
      simp only [hDom, Box.allCoords, List.foldlM_cons, List.foldlM_nil, bind, Except.bind,
        pure, Except.pure]
      have hOne := copyCoordStep_sliceDim0 fnEnv taskDone (srcBuf := srcBuf) (dstBuf := dstBuf)
        (d0 := d0) (restX := restX) hDstR hPadR hEnvLoop 0 [] st (fun _ => ⟨rfl, rfl⟩)
      simp only [hSl0, hDims, List.isEmpty_nil, ↓reduceIte] at hOne
      rw [hOne]
      cases copyCoordStep fnEnv taskDone env srcBuf srcX dstBuf (d0 :: restX) padBuf? st [] <;> rfl
  | cons d0Val restDims =>
    have hDim0 : dstBuf.dim 0 = d0Val := by simp [BufferVal.dim, hDims]
    rw [hDim0]
    by_cases hSkip : (dstBuf.isEmpty || dstBuf.isNull) = true
    · have hOrig : execCopyStmt fnEnv taskDone env st srcBuf srcX dstBuf (d0 :: restX) padBuf? = .ok st := by
        simp [execCopyStmt_eq_copyCoordStep, hSkip]
      rw [hOrig]
      by_cases hD0Empty : d0Val.isEmpty = true
      · have hElNil : d0Val.bounds.elements = [] := by
          unfold DimVal.isEmpty at hD0Empty
          unfold Interval.elements DimVal.bounds
          have hNotLe : ¬ (d0Val.min ≤ d0Val.max) := by
            simp only [decide_eq_true_eq] at hD0Empty; omega
          simp [hNotLe]
        rw [hElNil]; rfl
      · have hEverySkip : ∀ x ∈ d0Val.bounds.elements,
            ((dstBuf.sliceDim 0 x).isEmpty || (dstBuf.sliceDim 0 x).isNull) = true := by
          intro x _
          simp only [Bool.or_eq_true] at hSkip ⊢
          rcases hSkip with hEmp | hNull
          · left
            unfold BufferVal.isEmpty at hEmp ⊢
            rw [hDims, List.any_cons, Bool.or_eq_true] at hEmp
            rcases hEmp with h0 | hR
            · exact absurd h0 hD0Empty
            · unfold BufferVal.sliceDim; simp [hDims, hR]
          · right
            unfold BufferVal.isNull at hNull ⊢
            unfold BufferVal.sliceDim
            simp only [hDims, List.length_cons, Nat.zero_lt_succ, ↓reduceDIte, List.getElem_cons_zero]
            split
            · exact hNull
            · rfl
        suffices ∀ (xs : List Int) (s : RuntimeState),
            (∀ x ∈ xs, ((dstBuf.sliceDim 0 x).isEmpty || (dstBuf.sliceDim 0 x).isNull) = true) →
            xs.foldlM (fun curSt x =>
              execCopyStmt fnEnv taskDone (envLoop.set d0 (.int x)) curSt srcBuf srcX
                (dstBuf.sliceDim 0 x) restX (padBuf?.map (fun pb => pb.sliceDim 0 x))) s = .ok s from
          this d0Val.bounds.elements st hEverySkip
        intro xs; induction xs with
        | nil => intro _ _; rfl
        | cons x xr ih =>
          intro s hAll
          simp only [List.foldlM_cons, bind, Except.bind]
          have h1 : execCopyStmt fnEnv taskDone (envLoop.set d0 (.int x)) s srcBuf srcX
              (dstBuf.sliceDim 0 x) restX (padBuf?.map (fun pb => pb.sliceDim 0 x)) = .ok s := by
            simp [execCopyStmt_eq_copyCoordStep, hAll x List.mem_cons_self]
          rw [h1]; exact ih s (fun y hy => hAll y (List.mem_cons_of_mem _ hy))
    · simp only [Bool.or_eq_true, not_or] at hSkip
      have hNotEmp : dstBuf.isEmpty = false := by cases h0 : dstBuf.isEmpty <;> simp [h0] at hSkip ⊢
      have hNotNull : dstBuf.isNull = false := by cases h0 : dstBuf.isNull <;> simp [h0] at hSkip ⊢
      have hDom : dstBuf.domain = d0Val.bounds :: restDims.map DimVal.bounds := by
        simp [BufferVal.domain, hDims]
      rw [execCopyStmt_eq_copyCoordStep]
      simp only [hNotEmp, hNotNull, Bool.or_self, Bool.false_eq_true, ↓reduceIte, hDom,
        Box.allCoords, foldlM_flatMap_except]
      apply foldlM_congr_except
      intro x hx curSt
      have hxIn : d0Val.bounds.Contains x := (Interval.mem_elements_iff _ _).mp hx
      have hxD0 : d0Val.contains x = true := by rw [DimVal.contains_iff]; exact Or.inr hxIn
      have hSlNotEmp : (dstBuf.sliceDim 0 x).isEmpty = false := by
        unfold BufferVal.isEmpty at hNotEmp ⊢
        rw [hDims, List.any_cons, Bool.or_eq_false_iff] at hNotEmp
        unfold BufferVal.sliceDim
        simp [hDims, hNotEmp.2]
      have hSlNotNull : (dstBuf.sliceDim 0 x).isNull = false := by
        unfold BufferVal.isNull at hNotNull ⊢
        unfold BufferVal.sliceDim
        simp only [hDims, List.length_cons, Nat.zero_lt_succ, ↓reduceDIte, List.getElem_cons_zero,
          hxD0, ↓reduceIte]
        exact hNotNull
      have hSlDom : (dstBuf.sliceDim 0 x).domain = restDims.map DimVal.bounds := by
        unfold BufferVal.domain BufferVal.sliceDim; simp [hDims]
      rw [execCopyStmt_eq_copyCoordStep, foldlM_map_except]
      simp only [hSlNotEmp, hSlNotNull, Bool.or_self, Bool.false_eq_true, ↓reduceIte, hSlDom]
      apply foldlM_congr_except
      intro c _ s0
      have h1 := copyCoordStep_sliceDim0 fnEnv taskDone (srcBuf := srcBuf) (dstBuf := dstBuf)
        (d0 := d0) (restX := restX) hDstR hPadR hEnvLoop x c s0
        (fun h => by rw [hDims] at h; cases h)
      simpa [hDims] using h1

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
  have hST := hFresh srcTmp (by simp)
  have hDT := hFresh dstTmp (by simp)
  have hPT := hFresh padTmp (by simp)
  have hPST := hFresh padSliceTmp (by simp)
  simp only [List.nodup_cons, List.mem_cons, List.not_mem_nil, or_false, not_or] at hFreshDistinct
  have hSTNeDT : srcTmp ≠ dstTmp := hFreshDistinct.1.1
  have hSTNePT : srcTmp ≠ padTmp := hFreshDistinct.1.2.1
  have hSTNePST : srcTmp ≠ padSliceTmp := hFreshDistinct.1.2.2
  have hDTNePT : dstTmp ≠ padTmp := hFreshDistinct.2.1.1
  have hDTNePST : dstTmp ≠ padSliceTmp := hFreshDistinct.2.1.2
  have hPTNePST : padTmp ≠ padSliceTmp := hFreshDistinct.2.2.1
  cases pad? with
  | none =>
    have hBodySpec : ∀ (srcBuf dstBuf : BufferVal) (i : Int) (curSt : RuntimeState) (o : EvalOutcome),
        env.lookupBuf dst = some dstBuf →
        (EvalStmt rtEnv ((env.set srcTmp (.buf srcBuf.clone)).set d0 (.int i)) curSt
          (.sliceDim dstTmp dst 0 (.var d0) (.copyStmt copyOp srcTmp srcX dstTmp restX none)) o ↔
         ∃ nextSt, execCopyStmt rtEnv.exprFns (fun _ => true)
          ((env.set srcTmp (.buf srcBuf.clone)).set d0 (.int i)) curSt
          srcBuf srcX (dstBuf.sliceDim 0 i) restX none = .ok nextSt ∧ o = .ok nextSt) := by
      intro srcBuf dstBuf i curSt o hDstOrig
      have hDstIn : ((env.set srcTmp (.buf srcBuf.clone)).set d0 (.int i)).lookupBuf dst = some dstBuf := by
        unfold Env.lookupBuf; rw [Env.set_ne _ _ (Ne.symm hD0Ne.2.1), Env.set_ne _ _ (Ne.symm hST.2.1)]; exact hDstOrig
      have hD0In : evalIntExpr rtEnv.exprFns (fun _ => true)
          ((env.set srcTmp (.buf srcBuf.clone)).set d0 (.int i)) curSt (.var d0) = .ok (i, curSt) := by
        simp [evalIntExpr, evalExpr, Env.set_same, bind, Except.bind]
      have hSrcIn : (((env.set srcTmp (.buf srcBuf.clone)).set d0 (.int i)).set dstTmp (.buf (dstBuf.sliceDim 0 i))).lookupBuf srcTmp = some srcBuf := by
        unfold Env.lookupBuf
        rw [Env.set_ne _ _ hSTNeDT, Env.set_ne _ _ hST.2.2.1, Env.set_same]; rfl
      have hDstTmpIn : (((env.set srcTmp (.buf srcBuf.clone)).set d0 (.int i)).set dstTmp (.buf (dstBuf.sliceDim 0 i))).lookupBuf dstTmp = some (dstBuf.sliceDim 0 i) := by
        unfold Env.lookupBuf; rw [Env.set_same]; rfl
      have hDropDT : execCopyStmt rtEnv.exprFns (fun _ => true)
          (((env.set srcTmp (.buf srcBuf.clone)).set d0 (.int i)).set dstTmp (.buf (dstBuf.sliceDim 0 i))) curSt
          srcBuf srcX (dstBuf.sliceDim 0 i) restX none =
        execCopyStmt rtEnv.exprFns (fun _ => true)
          ((env.set srcTmp (.buf srcBuf.clone)).set d0 (.int i)) curSt
          srcBuf srcX (dstBuf.sliceDim 0 i) restX none :=
        execCopyStmt_env_congr _ _ curSt _ _ _ _ _ fun v hv => by
          have hvNe : v ≠ dstTmp := fun hEq => by rw [hEq, hDT.2.2.2.2.2] at hv; cases hv
          exact Env.set_ne _ _ hvNe
      constructor
      · intro hS
        cases hS with
        | sliceDim hD hAt hC =>
          rw [hDstIn, Option.some.injEq] at hD; subst hD
          rw [hD0In, Except.ok.injEq, Prod.mk.injEq] at hAt; rcases hAt with ⟨rfl, rfl⟩
          cases hC with
          | copy_ok hS' hD' hP' hEx =>
            rw [hSrcIn, Option.some.injEq] at hS'; subst hS'
            rw [hDstTmpIn, Option.some.injEq] at hD'; subst hD'
            dsimp only at hP'; subst hP'
            rw [hDropDT] at hEx; exact ⟨_, hEx, rfl⟩
      · rintro ⟨nextSt, hEx, rfl⟩
        exact EvalStmt.sliceDim hDstIn hD0In
          (EvalStmt.copy_ok hSrcIn hDstTmpIn rfl (by rw [hDropDT]; exact hEx))
    constructor
    · intro hL
      cases hL with
      | cloneBuffer hSrc hLoop =>
        rename_i srcBuf
        cases hLoop with
        | loop hMw hBnd hStep hIt hIters =>
          simp only [evalIntExpr, evalExpr, Stmt.loopSerial, bind, Except.bind, Except.ok.injEq,
            Prod.mk.injEq] at hMw
          rcases hMw with ⟨rfl, rfl⟩
          simp only [evalIntervalExpr, evalIntExpr, evalExpr, bind, Except.bind] at hBnd
          cases hDst : (env.set srcTmp (.buf srcBuf.clone)).lookupBuf dst with
          | none => simp [hDst] at hBnd
          | some dstBuf =>
            have hDstOrig : env.lookupBuf dst = some dstBuf := by
              unfold Env.lookupBuf at hDst ⊢; rw [Env.set_ne _ _ (Ne.symm hST.2.1)] at hDst; exact hDst
            simp only [hDst, evalBufField, Except.ok.injEq, Prod.mk.injEq] at hBnd
            rcases hBnd with ⟨rfl, rfl⟩
            simp only [evalOptIntExpr, evalIntExpr, evalExpr, bind, Except.bind, Except.ok.injEq,
              Prod.mk.injEq] at hStep
            rcases hStep with ⟨rfl, rfl⟩
            rw [loopIters_step1_eq_elements, Option.some.injEq] at hIt; subst hIt
            have hDstR := envCoordMapInRange_lookupBuf hEnvRange hDstOrig
            obtain ⟨st', hFold, rfl⟩ :=
              (evalLoopIters_of_step (fun i curSt o => hBodySpec srcBuf dstBuf i curSt o hDstOrig) _ st out).mp hIters
            have hExEq := execCopyStmt_peelDim0 rtEnv.exprFns (fun _ => true) st
              (srcBuf := srcBuf) (dstBuf := dstBuf) (srcX := srcX) (d0 := d0) (restX := restX) (padBuf? := none)
              hDstR (by simp) (envLoop := env.set srcTmp (.buf srcBuf.clone)) fun v hv => by
                have hvNe : v ≠ srcTmp := fun hEq => by rw [hEq, hST.2.2.2.2.2] at hv; cases hv
                exact Env.set_ne _ _ hvNe
            simp only [Option.map_none] at hExEq
            change (dstBuf.dim 0).bounds.elements.foldlM _ st = Except.ok st' at hFold
            rw [hExEq] at hFold
            exact EvalStmt.copy_ok hSrc hDstOrig rfl hFold
    · intro hC
      cases hC with
      | copy_ok hSrc hDst hP hEx =>
        rename_i st' srcBuf dstBuf padBuf?
        dsimp only at hP; subst hP
        have hDstR := envCoordMapInRange_lookupBuf hEnvRange hDst
        have hDstIn0 : (env.set srcTmp (.buf srcBuf.clone)).lookupBuf dst = some dstBuf := by
          unfold Env.lookupBuf; rw [Env.set_ne _ _ (Ne.symm hST.2.1)]; exact hDst
        have hExEq := execCopyStmt_peelDim0 rtEnv.exprFns (fun _ => true) st
          (srcBuf := srcBuf) (dstBuf := dstBuf) (srcX := srcX) (d0 := d0) (restX := restX) (padBuf? := none)
          hDstR (by simp) (envLoop := env.set srcTmp (.buf srcBuf.clone)) fun v hv => by
            have hvNe : v ≠ srcTmp := fun hEq => by rw [hEq, hST.2.2.2.2.2] at hv; cases hv
            exact Env.set_ne _ _ hvNe
        simp only [Option.map_none] at hExEq
        rw [← hExEq] at hEx
        exact EvalStmt.cloneBuffer hSrc
          (EvalStmt.loop (st₁ := st) (st₂ := st) (st₃ := st) (mw := 1) (step := 1)
            (iv := (dstBuf.dim 0).bounds) (iters := (dstBuf.dim 0).bounds.elements)
            (by simp [evalIntExpr, evalExpr, Stmt.loopSerial, bind, Except.bind])
            (by simp [evalIntervalExpr, evalIntExpr, evalExpr, hDstIn0, evalBufField, DimVal.bounds, bind, Except.bind])
            (by simp [evalOptIntExpr, evalIntExpr, evalExpr, bind, Except.bind])
            (loopIters_step1_eq_elements _)
            ((evalLoopIters_of_step (fun i curSt o => hBodySpec srcBuf dstBuf i curSt o hDst) _ st _).mpr ⟨_, hEx, rfl⟩))
  | some pv =>
    have hSTNeP : srcTmp ≠ pv := fun hEq => hST.2.2.2.1 (congrArg some hEq.symm)
    have hPadBodySpec : ∀ (srcBuf dstBuf padBuf : BufferVal) (i : Int) (curSt : RuntimeState) (o : EvalOutcome),
        env.lookupBuf dst = some dstBuf →
        let env2 := (env.set srcTmp (.buf srcBuf.clone)).set padTmp (.buf padBuf.clone)
        (EvalStmt rtEnv (env2.set d0 (.int i)) curSt
          (.sliceDim dstTmp dst 0 (.var d0)
            (.sliceDim padSliceTmp padTmp 0 (.var d0)
              (.copyStmt copyOp srcTmp srcX dstTmp restX (some padSliceTmp)))) o ↔
         ∃ nextSt, execCopyStmt rtEnv.exprFns (fun _ => true)
          (env2.set d0 (.int i)) curSt
          srcBuf srcX (dstBuf.sliceDim 0 i) restX (some (padBuf.sliceDim 0 i)) = .ok nextSt ∧ o = .ok nextSt) := by
      intro srcBuf dstBuf padBuf i curSt o hDstOrig env2
      have hDstIn : (env2.set d0 (.int i)).lookupBuf dst = some dstBuf := by
        unfold Env.lookupBuf; dsimp only [env2]
        rw [Env.set_ne _ _ (Ne.symm hD0Ne.2.1), Env.set_ne _ _ (Ne.symm hPT.2.1), Env.set_ne _ _ (Ne.symm hST.2.1)]
        exact hDstOrig
      have hD0In1 : evalIntExpr rtEnv.exprFns (fun _ => true) (env2.set d0 (.int i)) curSt (.var d0) = .ok (i, curSt) := by
        simp [evalIntExpr, evalExpr, Env.set_same, bind, Except.bind]
      have hPadIn : ((env2.set d0 (.int i)).set dstTmp (.buf (dstBuf.sliceDim 0 i))).lookupBuf padTmp = some padBuf := by
        unfold Env.lookupBuf; dsimp only [env2]
        rw [Env.set_ne _ _ (Ne.symm hDTNePT), Env.set_ne _ _ hPT.2.2.1, Env.set_same]; rfl
      have hD0In2 : evalIntExpr rtEnv.exprFns (fun _ => true)
          ((env2.set d0 (.int i)).set dstTmp (.buf (dstBuf.sliceDim 0 i))) curSt (.var d0) = .ok (i, curSt) := by
        simp [evalIntExpr, evalExpr, Env.set_ne _ _ (Ne.symm hDT.2.2.1), Env.set_same, bind, Except.bind]
      let env4 := ((env2.set d0 (.int i)).set dstTmp (.buf (dstBuf.sliceDim 0 i))).set padSliceTmp (.buf (padBuf.sliceDim 0 i))
      have hSrcIn : env4.lookupBuf srcTmp = some srcBuf := by
        unfold Env.lookupBuf; dsimp only [env4, env2]
        rw [Env.set_ne _ _ hSTNePST, Env.set_ne _ _ hSTNeDT, Env.set_ne _ _ hST.2.2.1,
            Env.set_ne _ _ hSTNePT, Env.set_same]; rfl
      have hDstTmpIn : env4.lookupBuf dstTmp = some (dstBuf.sliceDim 0 i) := by
        unfold Env.lookupBuf; dsimp only [env4]
        rw [Env.set_ne _ _ hDTNePST, Env.set_same]; rfl
      have hPadSlIn : env4.lookupBuf padSliceTmp = some (padBuf.sliceDim 0 i) := by
        unfold Env.lookupBuf; dsimp only [env4]; rw [Env.set_same]; rfl
      have hDropTmp : execCopyStmt rtEnv.exprFns (fun _ => true) env4 curSt
          srcBuf srcX (dstBuf.sliceDim 0 i) restX (some (padBuf.sliceDim 0 i)) =
        execCopyStmt rtEnv.exprFns (fun _ => true) (env2.set d0 (.int i)) curSt
          srcBuf srcX (dstBuf.sliceDim 0 i) restX (some (padBuf.sliceDim 0 i)) :=
        execCopyStmt_env_congr _ _ curSt _ _ _ _ _ fun v hv => by
          have hvNeDT : v ≠ dstTmp := fun hEq => by rw [hEq, hDT.2.2.2.2.2] at hv; cases hv
          have hvNePST : v ≠ padSliceTmp := fun hEq => by rw [hEq, hPST.2.2.2.2.2] at hv; cases hv
          dsimp only [env4]
          rw [Env.set_ne _ _ hvNePST, Env.set_ne _ _ hvNeDT]
      constructor
      · intro hS
        cases hS with
        | sliceDim hD hAt1 hS2 =>
          rw [hDstIn, Option.some.injEq] at hD; subst hD
          rw [hD0In1, Except.ok.injEq, Prod.mk.injEq] at hAt1; rcases hAt1 with ⟨rfl, rfl⟩
          cases hS2 with
          | sliceDim hP' hAt2 hC =>
            rw [hPadIn, Option.some.injEq] at hP'; subst hP'
            rw [hD0In2, Except.ok.injEq, Prod.mk.injEq] at hAt2; rcases hAt2 with ⟨rfl, rfl⟩
            cases hC with
            | copy_ok hS' hD' hP'' hEx =>
              rw [hSrcIn, Option.some.injEq] at hS'; subst hS'
              rw [hDstTmpIn, Option.some.injEq] at hD'; subst hD'
              rcases hP'' with ⟨pb0, hPbL, rfl⟩
              rw [hPadSlIn, Option.some.injEq] at hPbL; subst pb0
              rw [hDropTmp] at hEx; exact ⟨_, hEx, rfl⟩
      · rintro ⟨nextSt, hEx, rfl⟩
        exact EvalStmt.sliceDim hDstIn hD0In1
          (EvalStmt.sliceDim hPadIn hD0In2
            (EvalStmt.copy_ok hSrcIn hDstTmpIn ⟨_, hPadSlIn, rfl⟩ (by rw [hDropTmp]; exact hEx)))
    constructor
    · intro hL
      cases hL with
      | cloneBuffer hSrc hClP =>
        rename_i srcBuf
        cases hClP with
        | cloneBuffer hPadL hLoop =>
          rename_i padBuf
          have hPadOrig : env.lookupBuf pv = some padBuf := by
            unfold Env.lookupBuf at hPadL ⊢; rw [Env.set_ne _ _ (Ne.symm hSTNeP)] at hPadL; exact hPadL
          cases hLoop with
          | loop hMw hBnd hStep hIt hIters =>
            simp only [evalIntExpr, evalExpr, Stmt.loopSerial, bind, Except.bind, Except.ok.injEq,
              Prod.mk.injEq] at hMw
            rcases hMw with ⟨rfl, rfl⟩
            simp only [evalIntervalExpr, evalIntExpr, evalExpr, bind, Except.bind] at hBnd
            cases hDst : ((env.set srcTmp (.buf srcBuf.clone)).set padTmp (.buf padBuf.clone)).lookupBuf dst with
            | none => simp [hDst] at hBnd
            | some dstBuf =>
              have hDstOrig : env.lookupBuf dst = some dstBuf := by
                unfold Env.lookupBuf at hDst ⊢
                rw [Env.set_ne _ _ (Ne.symm hPT.2.1), Env.set_ne _ _ (Ne.symm hST.2.1)] at hDst; exact hDst
              simp only [hDst, evalBufField, Except.ok.injEq, Prod.mk.injEq] at hBnd
              rcases hBnd with ⟨rfl, rfl⟩
              simp only [evalOptIntExpr, evalIntExpr, evalExpr, bind, Except.bind, Except.ok.injEq,
                Prod.mk.injEq] at hStep
              rcases hStep with ⟨rfl, rfl⟩
              rw [loopIters_step1_eq_elements, Option.some.injEq] at hIt; subst hIt
              have hDstR := envCoordMapInRange_lookupBuf hEnvRange hDstOrig
              have hPadR := envCoordMapInRange_lookupBuf hEnvRange hPadOrig
              obtain ⟨st', hFold, rfl⟩ :=
                (evalLoopIters_of_step (fun i curSt o => hPadBodySpec srcBuf dstBuf padBuf i curSt o hDstOrig) _ st out).mp hIters
              have hExEq := execCopyStmt_peelDim0 rtEnv.exprFns (fun _ => true) st
                (srcBuf := srcBuf) (dstBuf := dstBuf) (srcX := srcX) (d0 := d0) (restX := restX) (padBuf? := some padBuf)
                hDstR (fun pb hpb => by cases hpb; exact hPadR)
                (envLoop := (env.set srcTmp (.buf srcBuf.clone)).set padTmp (.buf padBuf.clone)) fun v hv => by
                  have hvNeST : v ≠ srcTmp := fun hEq => by rw [hEq, hST.2.2.2.2.2] at hv; cases hv
                  have hvNePT : v ≠ padTmp := fun hEq => by rw [hEq, hPT.2.2.2.2.2] at hv; cases hv
                  rw [Env.set_ne _ _ hvNePT, Env.set_ne _ _ hvNeST]
              simp only [Option.map_some] at hExEq
              change (dstBuf.dim 0).bounds.elements.foldlM _ st = Except.ok st' at hFold
              rw [hExEq] at hFold
              exact EvalStmt.copy_ok hSrc hDstOrig ⟨padBuf, hPadOrig, rfl⟩ hFold
    · intro hC
      cases hC with
      | copy_ok hSrc hDst hP hEx =>
        rename_i st' srcBuf dstBuf padBuf?
        rcases hP with ⟨padBuf, hPadOrig, rfl⟩
        have hDstR := envCoordMapInRange_lookupBuf hEnvRange hDst
        have hPadR := envCoordMapInRange_lookupBuf hEnvRange hPadOrig
        have hPadIn1 : (env.set srcTmp (.buf srcBuf.clone)).lookupBuf pv = some padBuf := by
          unfold Env.lookupBuf; rw [Env.set_ne _ _ (Ne.symm hSTNeP)]; exact hPadOrig
        have hDstIn2 : ((env.set srcTmp (.buf srcBuf.clone)).set padTmp (.buf padBuf.clone)).lookupBuf dst = some dstBuf := by
          unfold Env.lookupBuf; rw [Env.set_ne _ _ (Ne.symm hPT.2.1), Env.set_ne _ _ (Ne.symm hST.2.1)]; exact hDst
        have hExEq := execCopyStmt_peelDim0 rtEnv.exprFns (fun _ => true) st
          (srcBuf := srcBuf) (dstBuf := dstBuf) (srcX := srcX) (d0 := d0) (restX := restX) (padBuf? := some padBuf)
          hDstR (fun pb hpb => by cases hpb; exact hPadR)
          (envLoop := (env.set srcTmp (.buf srcBuf.clone)).set padTmp (.buf padBuf.clone)) fun v hv => by
            have hvNeST : v ≠ srcTmp := fun hEq => by rw [hEq, hST.2.2.2.2.2] at hv; cases hv
            have hvNePT : v ≠ padTmp := fun hEq => by rw [hEq, hPT.2.2.2.2.2] at hv; cases hv
            rw [Env.set_ne _ _ hvNePT, Env.set_ne _ _ hvNeST]
        simp only [Option.map_some] at hExEq
        rw [← hExEq] at hEx
        exact EvalStmt.cloneBuffer hSrc
          (EvalStmt.cloneBuffer hPadIn1
            (EvalStmt.loop (st₁ := st) (st₂ := st) (st₃ := st) (mw := 1) (step := 1)
              (iv := (dstBuf.dim 0).bounds) (iters := (dstBuf.dim 0).bounds.elements)
              (by simp [evalIntExpr, evalExpr, Stmt.loopSerial, bind, Except.bind])
              (by simp [evalIntervalExpr, evalIntExpr, evalExpr, hDstIn2, evalBufField, DimVal.bounds, bind, Except.bind])
              (by simp [evalOptIntExpr, evalIntExpr, evalExpr, bind, Except.bind])
              (loopIters_step1_eq_elements _)
              ((evalLoopIters_of_step (fun i curSt o => hPadBodySpec srcBuf dstBuf padBuf i curSt o hDst) _ st _).mpr ⟨_, hEx, rfl⟩)))

/-- Inductive proof that `lowerCopyStmt` is an exact bidirectional `EvalStmt` equivalence whenever
    `nxt` is strictly above all variable IDs in the `copyStmt`. -/
theorem lowerCopyStmt_iff {rtEnv : RuntimeOpEnv} (copyOp : Option CopyOpId)
    (src : Var) (srcX : List Expr) (dst : Var) (dstX : List Var) (pad? : Option Var) (nxt : Nat)
    (hBound : src.id < nxt ∧ dst.id < nxt ∧ (∀ p, pad? = some p → p.id < nxt) ∧
      (∀ v ∈ dstX, v.id < nxt) ∧ exprMaxVarIdList srcX < nxt)
    (env : Env) (st : RuntimeState) (out : EvalOutcome)
    (hEnvRange : EnvCoordMapInRange env) :
    EvalStmt rtEnv env st (lowerCopyStmt copyOp src srcX dst dstX pad? nxt).1 out ↔
    EvalStmt rtEnv env st (.copyStmt copyOp src srcX dst dstX pad?) out := by
  unfold lowerCopyStmt
  split
  · exact Iff.rfl
  · split
    · exact Iff.rfl
    · rename_i d0 restX _
      split
      · exact Iff.rfl
      · rename_i hD0Ok
        simp only [Bool.or_eq_true, beq_iff_eq, not_or] at hD0Ok
        have hD0Ne : d0 ≠ src ∧ d0 ≠ dst ∧ pad? ≠ some d0 :=
          ⟨hD0Ok.1.1, hD0Ok.1.2, hD0Ok.2⟩
        have hMentionsFalse : ∀ k : Nat, nxt ≤ k → exprMentionsVarList ⟨k⟩ srcX = false := by
          intro k hk
          cases h0 : exprMentionsVarList ⟨k⟩ srcX with
          | false => rfl
          | true =>
            have := exprMentionsVarList_le_maxVarId ⟨k⟩ srcX h0
            dsimp only at this; omega
        have hNotInRest : ∀ k : Nat, nxt ≤ k → (⟨k⟩ : Var) ∉ restX := by
          intro k hk hm
          have := hBound.2.2.2.1 ⟨k⟩ (List.mem_cons_of_mem _ hm)
          dsimp only at this; omega
        have hD0Lt : d0.id < nxt := hBound.2.2.2.1 d0 List.mem_cons_self
        have hFresh : ∀ w ∈ ([⟨nxt⟩, ⟨nxt + 1⟩, ⟨nxt + 2⟩, ⟨nxt + 3⟩] : List Var),
            w ≠ src ∧ w ≠ dst ∧ w ≠ d0 ∧ pad? ≠ some w ∧ w ∉ restX ∧ exprMentionsVarList w srcX = false := by
          intro w hw
          simp only [List.mem_cons, List.not_mem_nil, or_false] at hw
          rcases hw with rfl | rfl | rfl | rfl <;>
            refine ⟨by intro h; rw [← h] at hBound; dsimp at hBound; omega,
                    by intro h; rw [← h] at hBound; dsimp at hBound; omega,
                    by intro h; rw [← h] at hD0Lt; dsimp at hD0Lt; omega,
                    by intro h; have := hBound.2.2.1 _ h; dsimp at this; omega,
                    hNotInRest _ (by omega), hMentionsFalse _ (by omega)⟩
        have hNd : ([⟨nxt⟩, ⟨nxt + 1⟩, ⟨nxt + 2⟩, ⟨nxt + 3⟩] : List Var).Nodup := by
          simp only [List.nodup_cons, List.mem_cons, List.not_mem_nil, or_false, not_or, List.nodup_nil,
            and_true, not_false_eq_true, Var.mk.injEq]
          exact ⟨⟨by omega, by omega, by omega⟩, ⟨by omega, by omega⟩, by omega⟩
        cases pad? with
        | none =>
          have hPeel := peelCopyDim0_iff (rtEnv := rtEnv) (env := env) (st := st) (copyOp := copyOp)
            (src := src) (dst := dst) (d0 := d0) (srcX := srcX) (restX := restX) (pad? := none)
            (srcTmp := ⟨nxt⟩) (dstTmp := ⟨nxt + 1⟩) (padTmp := ⟨nxt + 2⟩) (padSliceTmp := ⟨nxt + 3⟩)
            hEnvRange hD0Ne hFresh hNd out
          dsimp only at hPeel
          rw [← hPeel]
          have hSubBnd : (⟨nxt⟩ : Var).id < nxt + 2 ∧ (⟨nxt + 1⟩ : Var).id < nxt + 2 ∧
              (∀ p, (none : Option Var) = some p → p.id < nxt + 2) ∧
              (∀ v ∈ restX, v.id < nxt + 2) ∧ exprMaxVarIdList srcX < nxt + 2 :=
            ⟨by simp, by simp, by simp,
             fun v hv => Nat.lt_trans (hBound.2.2.2.1 v (List.mem_cons_of_mem _ hv)) (by omega),
             by omega⟩
          have hInner : ∀ (env' : Env) (st' : RuntimeState) (o' : EvalOutcome),
              EnvCoordMapInRange env' →
              (EvalStmt rtEnv env' st' (lowerCopyStmt copyOp ⟨nxt⟩ srcX ⟨nxt + 1⟩ restX none (nxt + 2)).1 o' ↔
               EvalStmt rtEnv env' st' (.copyStmt copyOp ⟨nxt⟩ srcX ⟨nxt + 1⟩ restX none) o') :=
            fun env' st' o' hR' =>
              lowerCopyStmt_iff copyOp ⟨nxt⟩ srcX ⟨nxt + 1⟩ restX none (nxt + 2) hSubBnd env' st' o' hR'
          have hLoopIff : ∀ (env1 : Env) (hR1 : EnvCoordMapInRange env1) (iters : List Int) (s1 : RuntimeState) (o1 : EvalOutcome),
              EvalLoopIters rtEnv env1 s1 d0
                (.sliceDim ⟨nxt + 1⟩ dst 0 (.var d0) (lowerCopyStmt copyOp ⟨nxt⟩ srcX ⟨nxt + 1⟩ restX none (nxt + 2)).1) iters o1 ↔
              EvalLoopIters rtEnv env1 s1 d0
                (.sliceDim ⟨nxt + 1⟩ dst 0 (.var d0) (.copyStmt copyOp ⟨nxt⟩ srcX ⟨nxt + 1⟩ restX none)) iters o1 := by
            intro env1 hR1 iters
            have hSliceIff : ∀ (i : Int) (s0 : RuntimeState) (o0 : EvalOutcome),
                EvalStmt rtEnv (env1.set d0 (.int i)) s0
                  (.sliceDim ⟨nxt + 1⟩ dst 0 (.var d0) (lowerCopyStmt copyOp ⟨nxt⟩ srcX ⟨nxt + 1⟩ restX none (nxt + 2)).1) o0 ↔
                EvalStmt rtEnv (env1.set d0 (.int i)) s0
                  (.sliceDim ⟨nxt + 1⟩ dst 0 (.var d0) (.copyStmt copyOp ⟨nxt⟩ srcX ⟨nxt + 1⟩ restX none)) o0 := by
              intro i s0 o0
              have hR2 : EnvCoordMapInRange (env1.set d0 (.int i)) :=
                envCoordMapInRange_set_nonBuf hR1 d0 (fun _ h => by cases h)
              constructor
              · intro h; cases h with
                | sliceDim hD hAt hB =>
                  exact EvalStmt.sliceDim hD hAt ((hInner _ _ _
                    (envCoordMapInRange_set_buf hR2 _ (bufCoordMapInRange_sliceDim (envCoordMapInRange_lookupBuf hR2 hD) 0 _))).mp hB)
              · intro h; cases h with
                | sliceDim hD hAt hB =>
                  exact EvalStmt.sliceDim hD hAt ((hInner _ _ _
                    (envCoordMapInRange_set_buf hR2 _ (bufCoordMapInRange_sliceDim (envCoordMapInRange_lookupBuf hR2 hD) 0 _))).mpr hB)
            induction iters with
            | nil => intro s1 o1; constructor <;> (intro h; cases h; exact EvalLoopIters.nil ..)
            | cons i ir ihi =>
              intro s1 o1; constructor
              · intro h; cases h with
                | cons_ok h1 h2 => exact EvalLoopIters.cons_ok ((hSliceIff i s1 _).mp h1) ((ihi _ o1).mp h2)
                | cons_fail h1 => exact EvalLoopIters.cons_fail ((hSliceIff i s1 _).mp h1)
              · intro h; cases h with
                | cons_ok h1 h2 => exact EvalLoopIters.cons_ok ((hSliceIff i s1 _).mpr h1) ((ihi _ o1).mpr h2)
                | cons_fail h1 => exact EvalLoopIters.cons_fail ((hSliceIff i s1 _).mpr h1)
          constructor
          · intro h; cases h with
            | cloneBuffer hS hL =>
              have hR1 := envCoordMapInRange_set_buf hEnvRange ⟨nxt⟩ (by simpa [BufferVal.clone] using envCoordMapInRange_lookupBuf hEnvRange hS)
              cases hL with
              | loop h1 h2 h3 h4 h5 =>
                exact EvalStmt.cloneBuffer hS (EvalStmt.loop h1 h2 h3 h4 ((hLoopIff _ hR1 _ _ _).mp h5))
          · intro h; cases h with
            | cloneBuffer hS hL =>
              have hR1 := envCoordMapInRange_set_buf hEnvRange ⟨nxt⟩ (by simpa [BufferVal.clone] using envCoordMapInRange_lookupBuf hEnvRange hS)
              cases hL with
              | loop h1 h2 h3 h4 h5 =>
                exact EvalStmt.cloneBuffer hS (EvalStmt.loop h1 h2 h3 h4 ((hLoopIff _ hR1 _ _ _).mpr h5))
        | some pv =>
          have hPeel := peelCopyDim0_iff (rtEnv := rtEnv) (env := env) (st := st) (copyOp := copyOp)
            (src := src) (dst := dst) (d0 := d0) (srcX := srcX) (restX := restX) (pad? := some pv)
            (srcTmp := ⟨nxt⟩) (dstTmp := ⟨nxt + 1⟩) (padTmp := ⟨nxt + 2⟩) (padSliceTmp := ⟨nxt + 3⟩)
            hEnvRange hD0Ne hFresh hNd out
          dsimp only at hPeel
          rw [← hPeel]
          have hSubBnd : (⟨nxt⟩ : Var).id < nxt + 4 ∧ (⟨nxt + 1⟩ : Var).id < nxt + 4 ∧
              (∀ p, (some ⟨nxt + 3⟩ : Option Var) = some p → p.id < nxt + 4) ∧
              (∀ v ∈ restX, v.id < nxt + 4) ∧ exprMaxVarIdList srcX < nxt + 4 :=
            ⟨by simp, by simp, fun p hp => by cases hp; simp,
             fun v hv => Nat.lt_trans (hBound.2.2.2.1 v (List.mem_cons_of_mem _ hv)) (by omega),
             by omega⟩
          have hInner : ∀ (env' : Env) (st' : RuntimeState) (o' : EvalOutcome),
              EnvCoordMapInRange env' →
              (EvalStmt rtEnv env' st' (lowerCopyStmt copyOp ⟨nxt⟩ srcX ⟨nxt + 1⟩ restX (some ⟨nxt + 3⟩) (nxt + 4)).1 o' ↔
               EvalStmt rtEnv env' st' (.copyStmt copyOp ⟨nxt⟩ srcX ⟨nxt + 1⟩ restX (some ⟨nxt + 3⟩)) o') :=
            fun env' st' o' hR' =>
              lowerCopyStmt_iff copyOp ⟨nxt⟩ srcX ⟨nxt + 1⟩ restX (some ⟨nxt + 3⟩) (nxt + 4) hSubBnd env' st' o' hR'
          have hLoopIff : ∀ (env2 : Env) (hR2 : EnvCoordMapInRange env2) (iters : List Int) (s1 : RuntimeState) (o1 : EvalOutcome),
              EvalLoopIters rtEnv env2 s1 d0
                (.sliceDim ⟨nxt + 1⟩ dst 0 (.var d0)
                  (.sliceDim ⟨nxt + 3⟩ ⟨nxt + 2⟩ 0 (.var d0)
                    (lowerCopyStmt copyOp ⟨nxt⟩ srcX ⟨nxt + 1⟩ restX (some ⟨nxt + 3⟩) (nxt + 4)).1)) iters o1 ↔
              EvalLoopIters rtEnv env2 s1 d0
                (.sliceDim ⟨nxt + 1⟩ dst 0 (.var d0)
                  (.sliceDim ⟨nxt + 3⟩ ⟨nxt + 2⟩ 0 (.var d0)
                    (.copyStmt copyOp ⟨nxt⟩ srcX ⟨nxt + 1⟩ restX (some ⟨nxt + 3⟩)))) iters o1 := by
            intro env2 hR2 iters
            have hSliceIff : ∀ (i : Int) (s0 : RuntimeState) (o0 : EvalOutcome),
                EvalStmt rtEnv (env2.set d0 (.int i)) s0
                  (.sliceDim ⟨nxt + 1⟩ dst 0 (.var d0)
                    (.sliceDim ⟨nxt + 3⟩ ⟨nxt + 2⟩ 0 (.var d0)
                      (lowerCopyStmt copyOp ⟨nxt⟩ srcX ⟨nxt + 1⟩ restX (some ⟨nxt + 3⟩) (nxt + 4)).1)) o0 ↔
                EvalStmt rtEnv (env2.set d0 (.int i)) s0
                  (.sliceDim ⟨nxt + 1⟩ dst 0 (.var d0)
                    (.sliceDim ⟨nxt + 3⟩ ⟨nxt + 2⟩ 0 (.var d0)
                      (.copyStmt copyOp ⟨nxt⟩ srcX ⟨nxt + 1⟩ restX (some ⟨nxt + 3⟩)))) o0 := by
              intro i s0 o0
              have hR3 : EnvCoordMapInRange (env2.set d0 (.int i)) :=
                envCoordMapInRange_set_nonBuf hR2 d0 (fun _ h => by cases h)
              constructor
              · intro h; cases h with
                | sliceDim hD hAt1 hS2 =>
                  rename_i st₁ srcBuf atVal
                  have hR4 := envCoordMapInRange_set_buf hR3 ⟨nxt + 1⟩
                    (bufCoordMapInRange_sliceDim (envCoordMapInRange_lookupBuf hR3 hD) 0 atVal)
                  cases hS2 with
                  | sliceDim hP hAt2 hB =>
                    exact EvalStmt.sliceDim hD hAt1 (EvalStmt.sliceDim hP hAt2
                      ((hInner _ _ _ (envCoordMapInRange_set_buf hR4 _ (bufCoordMapInRange_sliceDim (envCoordMapInRange_lookupBuf hR4 hP) 0 _))).mp hB))
              · intro h; cases h with
                | sliceDim hD hAt1 hS2 =>
                  rename_i st₁ srcBuf atVal
                  have hR4 := envCoordMapInRange_set_buf hR3 ⟨nxt + 1⟩
                    (bufCoordMapInRange_sliceDim (envCoordMapInRange_lookupBuf hR3 hD) 0 atVal)
                  cases hS2 with
                  | sliceDim hP hAt2 hB =>
                    exact EvalStmt.sliceDim hD hAt1 (EvalStmt.sliceDim hP hAt2
                      ((hInner _ _ _ (envCoordMapInRange_set_buf hR4 _ (bufCoordMapInRange_sliceDim (envCoordMapInRange_lookupBuf hR4 hP) 0 _))).mpr hB))
            induction iters with
            | nil => intro s1 o1; constructor <;> (intro h; cases h; exact EvalLoopIters.nil ..)
            | cons i ir ihi =>
              intro s1 o1; constructor
              · intro h; cases h with
                | cons_ok h1 h2 => exact EvalLoopIters.cons_ok ((hSliceIff i s1 _).mp h1) ((ihi _ o1).mp h2)
                | cons_fail h1 => exact EvalLoopIters.cons_fail ((hSliceIff i s1 _).mp h1)
              · intro h; cases h with
                | cons_ok h1 h2 => exact EvalLoopIters.cons_ok ((hSliceIff i s1 _).mpr h1) ((ihi _ o1).mpr h2)
                | cons_fail h1 => exact EvalLoopIters.cons_fail ((hSliceIff i s1 _).mpr h1)
          constructor
          · intro h; cases h with
            | cloneBuffer hS hC2 =>
              have hR1 := envCoordMapInRange_set_buf hEnvRange ⟨nxt⟩ (by simpa [BufferVal.clone] using envCoordMapInRange_lookupBuf hEnvRange hS)
              cases hC2 with
              | cloneBuffer hP hL =>
                have hR2 := envCoordMapInRange_set_buf hR1 ⟨nxt + 2⟩ (by simpa [BufferVal.clone] using envCoordMapInRange_lookupBuf hR1 hP)
                cases hL with
                | loop h1 h2 h3 h4 h5 =>
                  exact EvalStmt.cloneBuffer hS (EvalStmt.cloneBuffer hP
                    (EvalStmt.loop h1 h2 h3 h4 ((hLoopIff _ hR2 _ _ _).mp h5)))
          · intro h; cases h with
            | cloneBuffer hS hC2 =>
              have hR1 := envCoordMapInRange_set_buf hEnvRange ⟨nxt⟩ (by simpa [BufferVal.clone] using envCoordMapInRange_lookupBuf hEnvRange hS)
              cases hC2 with
              | cloneBuffer hP hL =>
                have hR2 := envCoordMapInRange_set_buf hR1 ⟨nxt + 2⟩ (by simpa [BufferVal.clone] using envCoordMapInRange_lookupBuf hR1 hP)
                cases hL with
                | loop h1 h2 h3 h4 h5 =>
                  exact EvalStmt.cloneBuffer hS (EvalStmt.cloneBuffer hP
                    (EvalStmt.loop h1 h2 h3 h4 ((hLoopIff _ hR2 _ _ _).mpr h5)))
termination_by dstX.length

/- Structural induction lifting `lowerCopyStmt_iff` across all 16 `Stmt` constructors! -/
mutual

theorem implementCopiesAux_iff {rtEnv : RuntimeOpEnv} :
    ∀ (s : Stmt) (nxt : Nat) (env : Env) (st : RuntimeState) (out : EvalOutcome),
      EnvCoordMapInRange env →
      stmtMaxVarId s < nxt →
      (EvalStmt rtEnv env st (implementCopiesAux s nxt).1 out ↔ EvalStmt rtEnv env st s out)
  | .nop, _, _, _, _, _, _ => Iff.rfl
  | .callStmt _ _ _ _ _, _, _, _, _, _, _ => Iff.rfl
  | .check _, _, _, _, _, _, _ => Iff.rfl
  | .copyStmt copyOp src srcX dst dstX pad?, nxt, env, st, out, hR, hLt => by
    have hBnd : src.id < nxt ∧ dst.id < nxt ∧ (∀ p, pad? = some p → p.id < nxt) ∧
        (∀ v ∈ dstX, v.id < nxt) ∧ exprMaxVarIdList srcX < nxt := by
      unfold stmtMaxVarId at hLt; dsimp only at hLt
      have hFoldGe : ∀ (xs : List Var) (m0 : Nat), m0 ≤ xs.foldl (fun acc v => max acc v.id) m0 := by
        intro xs; induction xs with
        | nil => intro _; exact Nat.le_refl _
        | cons x xr ih => intro m0; exact Nat.le_trans (Nat.le_max_left _ _) (ih _)
      have hFoldMem : ∀ (xs : List Var) (m0 : Nat) (v : Var), v ∈ xs →
          v.id ≤ xs.foldl (fun acc w => max acc w.id) m0 := by
        intro xs; induction xs with
        | nil => intro _ _ h; simp at h
        | cons x xr ih =>
          intro m0 v hv; simp only [List.foldl_cons]
          rcases List.mem_cons.mp hv with rfl | hr
          · exact Nat.le_trans (Nat.le_max_right _ _) (hFoldGe xr _)
          · exact ih _ v hr
      have hM1 : max src.id dst.id ≤ dstX.foldl (fun acc v => max acc v.id) (max src.id dst.id) :=
        hFoldGe dstX _
      have hPadLe : ∀ (p? : Option Var) (m : Nat),
          m ≤ (match p? with | some p => max m p.id | none => m) := fun p? m => by
        cases p? <;> [exact Nat.le_refl _; exact Nat.le_max_left _ _]
      have hM2 := hPadLe pad? (dstX.foldl (fun acc v => max acc v.id) (max src.id dst.id))
      refine ⟨by omega, by omega, ?_, ?_, by omega⟩
      · intro p hp; subst hp; dsimp only at hLt; omega
      · intro v hv; have := hFoldMem dstX (max src.id dst.id) v hv; omega
    exact lowerCopyStmt_iff copyOp src srcX dst dstX pad? nxt hBnd env st out hR
  | .letStmt lets body isCl isCo maxS, nxt, env, st, out, hR, hLt => by
    have hBLt : stmtMaxVarId body < nxt := by unfold stmtMaxVarId at hLt; dsimp only at hLt; omega
    constructor
    · intro h; cases h with
      | let_stmt hL hB =>
        rename_i env₁ st₁
        have hR1 := evalLetExprBindings_preserves_envCoordMapInRange _ _ lets env st _ _ hR hL
        have hR2 : EnvCoordMapInRange (applyLetEnv lets env₁ isCl) := by
          unfold applyLetEnv; split
          · exact envCoordMapInRange_restrict hR1 _
          · exact hR1
        exact EvalStmt.let_stmt hL ((implementCopiesAux_iff body nxt _ _ out hR2 hBLt).mp hB)
    · intro h; cases h with
      | let_stmt hL hB =>
        rename_i env₁ st₁
        have hR1 := evalLetExprBindings_preserves_envCoordMapInRange _ _ lets env st _ _ hR hL
        have hR2 : EnvCoordMapInRange (applyLetEnv lets env₁ isCl) := by
          unfold applyLetEnv; split
          · exact envCoordMapInRange_restrict hR1 _
          · exact hR1
        exact EvalStmt.let_stmt hL ((implementCopiesAux_iff body nxt _ _ out hR2 hBLt).mpr hB)
  | .block stmts, nxt, env, st, out, hR, hLt => by
    have hBLt : stmtListMaxVarId stmts < nxt := hLt
    constructor
    · intro h; cases h with
      | block hBs => exact EvalStmt.block ((implementCopiesListAux_iff stmts nxt env st out hR hBLt).mp hBs)
    · intro h; cases h with
      | block hBs => exact EvalStmt.block ((implementCopiesListAux_iff stmts nxt env st out hR hBLt).mpr hBs)
  | .loop sym mw bounds step? body, nxt, env, st, out, hR, hLt => by
    have hBLt : stmtMaxVarId body < nxt := by unfold stmtMaxVarId at hLt; dsimp only at hLt; omega
    have hIters : ∀ iters s1 o1,
        EvalLoopIters rtEnv env s1 sym (implementCopiesAux body nxt).1 iters o1 ↔
        EvalLoopIters rtEnv env s1 sym body iters o1 := by
      intro iters; induction iters with
      | nil => intro _ _; constructor <;> (intro h; cases h; exact EvalLoopIters.nil ..)
      | cons i ir ihi =>
        intro s1 o1
        have hRi : EnvCoordMapInRange (env.set sym (.int i)) :=
          envCoordMapInRange_set_nonBuf hR sym (fun _ h => by cases h)
        constructor
        · intro h; cases h with
          | cons_ok h1 h2 => exact EvalLoopIters.cons_ok ((implementCopiesAux_iff body nxt _ s1 _ hRi hBLt).mp h1) ((ihi _ o1).mp h2)
          | cons_fail h1 => exact EvalLoopIters.cons_fail ((implementCopiesAux_iff body nxt _ s1 _ hRi hBLt).mp h1)
        · intro h; cases h with
          | cons_ok h1 h2 => exact EvalLoopIters.cons_ok ((implementCopiesAux_iff body nxt _ s1 _ hRi hBLt).mpr h1) ((ihi _ o1).mpr h2)
          | cons_fail h1 => exact EvalLoopIters.cons_fail ((implementCopiesAux_iff body nxt _ s1 _ hRi hBLt).mpr h1)
    constructor
    · intro h; cases h with
      | loop h1 h2 h3 h4 h5 => exact EvalStmt.loop h1 h2 h3 h4 ((hIters _ _ out).mp h5)
    · intro h; cases h with
      | loop h1 h2 h3 h4 h5 => exact EvalStmt.loop h1 h2 h3 h4 ((hIters _ _ out).mpr h5)
  | .allocate sym storage es dims body, nxt, env, st, out, hR, hLt => by
    have hBLt : stmtMaxVarId body < nxt := by unfold stmtMaxVarId at hLt; dsimp only at hLt; omega
    constructor
    · intro h; cases h with
      | allocate_ok h1 h2 h3 h4 h5 hB =>
        rename_i st₁ st₂ elemSize rawDims id buf hAlloc out0
        have hBR : BufCoordMapInRange buf := by
          have := bufCoordMapInRange_alloc st₂.heap (dropTrailingBroadcasts rawDims) elemSize storage
          rw [h5] at this; exact this
        exact EvalStmt.allocate_ok h1 h2 h3 h4 h5
          ((implementCopiesAux_iff body nxt _ _ _ (envCoordMapInRange_set_buf hR sym hBR) hBLt).mp hB)
      | allocate_fail h1 h2 h3 => exact EvalStmt.allocate_fail h1 h2 h3
    · intro h; cases h with
      | allocate_ok h1 h2 h3 h4 h5 hB =>
        rename_i st₁ st₂ elemSize rawDims id buf hAlloc out0
        have hBR : BufCoordMapInRange buf := by
          have := bufCoordMapInRange_alloc st₂.heap (dropTrailingBroadcasts rawDims) elemSize storage
          rw [h5] at this; exact this
        exact EvalStmt.allocate_ok h1 h2 h3 h4 h5
          ((implementCopiesAux_iff body nxt _ _ _ (envCoordMapInRange_set_buf hR sym hBR) hBLt).mpr hB)
      | allocate_fail h1 h2 h3 => exact EvalStmt.allocate_fail h1 h2 h3
  | .makeBuffer sym base? es? dims body, nxt, env, st, out, hR, hLt => by
    have hBLt : stmtMaxVarId body < nxt := by unfold stmtMaxVarId at hLt; dsimp only at hLt; omega
    constructor
    · intro h; cases h with
      | makeBuffer_ok h1 h2 h3 h4 h5 hB =>
        exact EvalStmt.makeBuffer_ok h1 h2 h3 h4 h5
          ((implementCopiesAux_iff body nxt _ _ _ (envCoordMapInRange_set_buf hR sym (bufCoordMapInRange_makeBuffer h4)) hBLt).mp hB)
      | makeBuffer_fail h1 h2 h3 h4 h5 => exact EvalStmt.makeBuffer_fail h1 h2 h3 h4 h5
    · intro h; cases h with
      | makeBuffer_ok h1 h2 h3 h4 h5 hB =>
        exact EvalStmt.makeBuffer_ok h1 h2 h3 h4 h5
          ((implementCopiesAux_iff body nxt _ _ _ (envCoordMapInRange_set_buf hR sym (bufCoordMapInRange_makeBuffer h4)) hBLt).mpr hB)
      | makeBuffer_fail h1 h2 h3 h4 h5 => exact EvalStmt.makeBuffer_fail h1 h2 h3 h4 h5
  | .cloneBuffer sym src body, nxt, env, st, out, hR, hLt => by
    have hBLt : stmtMaxVarId body < nxt := by unfold stmtMaxVarId at hLt; omega
    constructor
    · intro h; cases h with
      | cloneBuffer hS hB =>
        exact EvalStmt.cloneBuffer hS ((implementCopiesAux_iff body nxt _ _ _
          (envCoordMapInRange_set_buf hR sym (by simpa [BufferVal.clone] using envCoordMapInRange_lookupBuf hR hS)) hBLt).mp hB)
    · intro h; cases h with
      | cloneBuffer hS hB =>
        exact EvalStmt.cloneBuffer hS ((implementCopiesAux_iff body nxt _ _ _
          (envCoordMapInRange_set_buf hR sym (by simpa [BufferVal.clone] using envCoordMapInRange_lookupBuf hR hS)) hBLt).mpr hB)
  | .cropBuffer sym src bounds body, nxt, env, st, out, hR, hLt => by
    have hBLt : stmtMaxVarId body < nxt := by unfold stmtMaxVarId at hLt; omega
    constructor
    · intro h; cases h with
      | cropBuffer hS hEv hB =>
        exact EvalStmt.cropBuffer hS hEv ((implementCopiesAux_iff body nxt _ _ _
          (envCoordMapInRange_set_buf hR sym (bufCoordMapInRange_cropBuffer (envCoordMapInRange_lookupBuf hR hS) _)) hBLt).mp hB)
    · intro h; cases h with
      | cropBuffer hS hEv hB =>
        exact EvalStmt.cropBuffer hS hEv ((implementCopiesAux_iff body nxt _ _ _
          (envCoordMapInRange_set_buf hR sym (bufCoordMapInRange_cropBuffer (envCoordMapInRange_lookupBuf hR hS) _)) hBLt).mpr hB)
  | .cropDim sym src dim bounds body, nxt, env, st, out, hR, hLt => by
    have hBLt : stmtMaxVarId body < nxt := by unfold stmtMaxVarId at hLt; omega
    constructor
    · intro h; cases h with
      | cropDim hS hEv hB =>
        exact EvalStmt.cropDim hS hEv ((implementCopiesAux_iff body nxt _ _ _
          (envCoordMapInRange_set_buf hR sym (bufCoordMapInRange_cropDim (envCoordMapInRange_lookupBuf hR hS) _ _ _)) hBLt).mp hB)
    · intro h; cases h with
      | cropDim hS hEv hB =>
        exact EvalStmt.cropDim hS hEv ((implementCopiesAux_iff body nxt _ _ _
          (envCoordMapInRange_set_buf hR sym (bufCoordMapInRange_cropDim (envCoordMapInRange_lookupBuf hR hS) _ _ _)) hBLt).mpr hB)
  | .sliceBuffer sym src atCoords body, nxt, env, st, out, hR, hLt => by
    have hBLt : stmtMaxVarId body < nxt := by unfold stmtMaxVarId at hLt; dsimp only at hLt; omega
    constructor
    · intro h; cases h with
      | sliceBuffer hS hEv hB =>
        exact EvalStmt.sliceBuffer hS hEv ((implementCopiesAux_iff body nxt _ _ _
          (envCoordMapInRange_set_buf hR sym (bufCoordMapInRange_sliceBuffer (envCoordMapInRange_lookupBuf hR hS) _)) hBLt).mp hB)
    · intro h; cases h with
      | sliceBuffer hS hEv hB =>
        exact EvalStmt.sliceBuffer hS hEv ((implementCopiesAux_iff body nxt _ _ _
          (envCoordMapInRange_set_buf hR sym (bufCoordMapInRange_sliceBuffer (envCoordMapInRange_lookupBuf hR hS) _)) hBLt).mpr hB)
  | .sliceDim sym src dim atCoord body, nxt, env, st, out, hR, hLt => by
    have hBLt : stmtMaxVarId body < nxt := by unfold stmtMaxVarId at hLt; omega
    constructor
    · intro h; cases h with
      | sliceDim hS hEv hB =>
        exact EvalStmt.sliceDim hS hEv ((implementCopiesAux_iff body nxt _ _ _
          (envCoordMapInRange_set_buf hR sym (bufCoordMapInRange_sliceDim (envCoordMapInRange_lookupBuf hR hS) _ _)) hBLt).mp hB)
    · intro h; cases h with
      | sliceDim hS hEv hB =>
        exact EvalStmt.sliceDim hS hEv ((implementCopiesAux_iff body nxt _ _ _
          (envCoordMapInRange_set_buf hR sym (bufCoordMapInRange_sliceDim (envCoordMapInRange_lookupBuf hR hS) _ _)) hBLt).mpr hB)
  | .transpose sym src dims body, nxt, env, st, out, hR, hLt => by
    have hBLt : stmtMaxVarId body < nxt := by unfold stmtMaxVarId at hLt; omega
    constructor
    · intro h; cases h with
      | transpose hS hB =>
        exact EvalStmt.transpose hS ((implementCopiesAux_iff body nxt _ _ _
          (envCoordMapInRange_set_buf hR sym (bufCoordMapInRange_transpose _ _)) hBLt).mp hB)
    · intro h; cases h with
      | transpose hS hB =>
        exact EvalStmt.transpose hS ((implementCopiesAux_iff body nxt _ _ _
          (envCoordMapInRange_set_buf hR sym (bufCoordMapInRange_transpose _ _)) hBLt).mpr hB)
  | .async sym? task body, nxt, env, st, out, hR, hLt => by
    have hTLt : stmtMaxVarId task < nxt := by unfold stmtMaxVarId at hLt; dsimp only at hLt; omega
    have hBLt : stmtMaxVarId body < (implementCopiesAux task nxt).2 := by
      have := implementCopiesAux_nxt_ge task nxt
      unfold stmtMaxVarId at hLt; dsimp only at hLt; omega
    have hRBody : ∀ s? : Option Var,
        EnvCoordMapInRange (match s? with | some s => env.set s (.task ⟨0⟩) | none => env) := fun s? => by
      cases s? with
      | none => exact hR
      | some s => exact envCoordMapInRange_set_nonBuf hR s (fun _ h => by cases h)
    constructor
    · intro h; cases h with
      | async_seq hT hB =>
        exact EvalStmt.async_seq
          ((implementCopiesAux_iff task nxt env st _ hR hTLt).mp hT)
          ((implementCopiesAux_iff body _ _ _ _ (hRBody sym?) hBLt).mp hB)
    · intro h; cases h with
      | async_seq hT hB =>
        exact EvalStmt.async_seq
          ((implementCopiesAux_iff task nxt env st _ hR hTLt).mpr hT)
          ((implementCopiesAux_iff body _ _ _ _ (hRBody sym?) hBLt).mpr hB)

theorem implementCopiesListAux_iff {rtEnv : RuntimeOpEnv} :
    ∀ (ss : List Stmt) (nxt : Nat) (env : Env) (st : RuntimeState) (out : EvalOutcome),
      EnvCoordMapInRange env →
      stmtListMaxVarId ss < nxt →
      (EvalStmts rtEnv env st (implementCopiesListAux ss nxt).1 out ↔ EvalStmts rtEnv env st ss out)
  | [], _, _, _, _, _, _ => Iff.rfl
  | s :: rest, nxt, env, st, out, hR, hLt => by
    have hSLt : stmtMaxVarId s < nxt := by unfold stmtListMaxVarId at hLt; omega
    have hRLt : stmtListMaxVarId rest < (implementCopiesAux s nxt).2 := by
      have := implementCopiesAux_nxt_ge s nxt
      unfold stmtListMaxVarId at hLt; omega
    constructor
    · intro h; cases h with
      | cons_ok h1 h2 =>
        exact EvalStmts.cons_ok
          ((implementCopiesAux_iff s nxt env st _ hR hSLt).mp h1)
          ((implementCopiesListAux_iff rest _ env _ out hR hRLt).mp h2)
      | cons_fail h1 =>
        exact EvalStmts.cons_fail ((implementCopiesAux_iff s nxt env st _ hR hSLt).mp h1)
    · intro h; cases h with
      | cons_ok h1 h2 =>
        exact EvalStmts.cons_ok
          ((implementCopiesAux_iff s nxt env st _ hR hSLt).mpr h1)
          ((implementCopiesListAux_iff rest _ env _ out hR hRLt).mpr h2)
      | cons_fail h1 =>
        exact EvalStmts.cons_fail ((implementCopiesAux_iff s nxt env st _ hR hSLt).mpr h1)

end

/-- **Soundness of `implementCopies`**: any execution of `implementCopies s startVarId` is an
    exact execution of `s`. -/
theorem implementCopies_sound {rtEnv : RuntimeOpEnv} {env : Env} {st : RuntimeState}
    {s : Stmt} {startVarId : Nat} {out : EvalOutcome}
    (hEnv : EnvCoordMapInRange env) (hBnd : stmtMaxVarId s < startVarId)
    (hExec : EvalStmt rtEnv env st (implementCopies s startVarId) out) :
    EvalStmt rtEnv env st s out :=
  (implementCopiesAux_iff s startVarId env st out hEnv hBnd).mp hExec

/-- **Completeness of `implementCopies`**: any execution of `s` is preserved identically by
    `implementCopies s startVarId`. -/
theorem implementCopies_complete {rtEnv : RuntimeOpEnv} {env : Env} {st : RuntimeState}
    {s : Stmt} {startVarId : Nat} {out : EvalOutcome}
    (hEnv : EnvCoordMapInRange env) (hBnd : stmtMaxVarId s < startVarId)
    (hExec : EvalStmt rtEnv env st s out) :
    EvalStmt rtEnv env st (implementCopies s startVarId) out :=
  (implementCopiesAux_iff s startVarId env st out hEnv hBnd).mpr hExec

/-- Canonicality theorem: every `Stmt.copyStmt` remaining after `implementCopies` satisfies
    `IsPrimitiveCopyStmt` (whenever `CopyDstVarsDisjoint s` and `stmtMaxVarId s < startVarId`). -/
theorem lowerCopyStmt_primitive (copyOp : Option CopyOpId)
    (src : Var) (srcX : List Expr) (dst : Var) (dstX : List Var) (pad? : Option Var) (nxt : Nat)
    (hDisj : ∀ dv ∈ dstX, dv ≠ src ∧ dv ≠ dst ∧ pad? ≠ some dv)
    (hBnd : ∀ dv ∈ dstX, dv.id < nxt) :
    IsPrimitiveCopyStmt (lowerCopyStmt copyOp src srcX dst dstX pad? nxt).1 := by
  unfold lowerCopyStmt
  split
  · rename_i hPrim; exact hPrim
  · split
    · simp [IsPrimitiveCopyStmt, isPrimitiveCopyStmt]
    · rename_i d0 restX _
      have hD0 := hDisj d0 List.mem_cons_self
      have hNotBad : (d0 == src || d0 == dst || pad? == some d0) = false := by
        simp [beq_false_of_ne hD0.1, beq_false_of_ne hD0.2.1, beq_false_of_ne hD0.2.2]
      simp only [hNotBad, Bool.false_eq_true, ↓reduceIte]
      have hRestDisj : ∀ (s1 d1 : Var) (p1? : Option Var),
          nxt ≤ s1.id → nxt ≤ d1.id → (∀ p, p1? = some p → nxt ≤ p.id) →
          ∀ dv ∈ restX, dv ≠ s1 ∧ dv ≠ d1 ∧ p1? ≠ some dv := by
        intro s1 d1 p1? hs hd hp dv hdv
        have hlt := hBnd dv (List.mem_cons_of_mem _ hdv)
        exact ⟨by intro h; rw [h] at hlt; omega, by intro h; rw [h] at hlt; omega,
               by intro h; have := hp dv h; omega⟩
      cases pad? with
      | none =>
        exact lowerCopyStmt_primitive copyOp ⟨nxt⟩ srcX ⟨nxt + 1⟩ restX none (nxt + 2)
          (hRestDisj ⟨nxt⟩ ⟨nxt + 1⟩ none (Nat.le_refl _) (by dsimp; omega) (by simp))
          (fun dv hdv => Nat.lt_trans (hBnd dv (List.mem_cons_of_mem _ hdv)) (by omega))
      | some pv =>
        exact lowerCopyStmt_primitive copyOp ⟨nxt⟩ srcX ⟨nxt + 1⟩ restX (some ⟨nxt + 3⟩) (nxt + 4)
          (hRestDisj ⟨nxt⟩ ⟨nxt + 1⟩ (some ⟨nxt + 3⟩) (Nat.le_refl _) (by dsimp; omega)
            (fun p hp => by cases hp; dsimp; omega))
          (fun dv hdv => Nat.lt_trans (hBnd dv (List.mem_cons_of_mem _ hdv)) (by omega))
termination_by dstX.length

mutual

theorem implementCopiesAux_primitive : ∀ (s : Stmt) (nxt : Nat),
    CopyDstVarsDisjoint s → stmtMaxVarId s < nxt →
    IsPrimitiveCopyStmt (implementCopiesAux s nxt).1
  | .nop, _, _, _ | .callStmt _ _ _ _ _, _, _, _ | .check _, _, _, _ => trivial
  | .copyStmt copyOp src srcX dst dstX pad?, nxt, hDisj, hLt => by
    have hBnd : ∀ dv ∈ dstX, dv.id < nxt := by
      unfold stmtMaxVarId at hLt; dsimp only at hLt
      have hFoldGe : ∀ (xs : List Var) (m0 : Nat), m0 ≤ xs.foldl (fun acc v => max acc v.id) m0 := by
        intro xs; induction xs with | nil => intro _; exact Nat.le_refl _ | cons x xr ih => intro m0; exact Nat.le_trans (Nat.le_max_left _ _) (ih _)
      have hFoldMem : ∀ (xs : List Var) (m0 : Nat) (v : Var), v ∈ xs → v.id ≤ xs.foldl (fun acc w => max acc w.id) m0 := by
        intro xs; induction xs with
        | nil => intro _ _ h; simp at h
        | cons x xr ih =>
          intro m0 v hv; simp only [List.foldl_cons]
          rcases List.mem_cons.mp hv with rfl | hr
          · exact Nat.le_trans (Nat.le_max_right _ _) (hFoldGe xr _)
          · exact ih _ v hr
      have hPadLe : ∀ (p? : Option Var) (m : Nat),
          m ≤ (match p? with | some p => max m p.id | none => m) := fun p? m => by
        cases p? <;> [exact Nat.le_refl _; exact Nat.le_max_left _ _]
      have hM2 := hPadLe pad? (dstX.foldl (fun acc v => max acc v.id) (max src.id dst.id))
      intro dv hdv; have := hFoldMem dstX (max src.id dst.id) dv hdv; omega
    exact lowerCopyStmt_primitive copyOp src srcX dst dstX pad? nxt hDisj hBnd
  | .letStmt _ body _ _ _, nxt, hDisj, hLt | .loop _ _ _ _ body, nxt, hDisj, hLt
  | .allocate _ _ _ _ body, nxt, hDisj, hLt | .makeBuffer _ _ _ _ body, nxt, hDisj, hLt
  | .sliceBuffer _ _ _ body, nxt, hDisj, hLt =>
    implementCopiesAux_primitive body nxt hDisj (by unfold stmtMaxVarId at hLt; dsimp only at hLt; omega)
  | .cloneBuffer _ _ body, nxt, hDisj, hLt | .cropBuffer _ _ _ body, nxt, hDisj, hLt
  | .cropDim _ _ _ _ body, nxt, hDisj, hLt | .sliceDim _ _ _ _ body, nxt, hDisj, hLt
  | .transpose _ _ _ body, nxt, hDisj, hLt =>
    implementCopiesAux_primitive body nxt hDisj (by unfold stmtMaxVarId at hLt; omega)
  | .block stmts, nxt, hDisj, hLt => implementCopiesListAux_primitive stmts nxt hDisj hLt
  | .async _ task body, nxt, hDisj, hLt =>
    ⟨implementCopiesAux_primitive task nxt hDisj.1 (by unfold stmtMaxVarId at hLt; dsimp only at hLt; omega),
     implementCopiesAux_primitive body _ hDisj.2
       (by have := implementCopiesAux_nxt_ge task nxt; unfold stmtMaxVarId at hLt; dsimp only at hLt; omega)⟩

theorem implementCopiesListAux_primitive : ∀ (ss : List Stmt) (nxt : Nat),
    CopyDstVarsDisjointList ss → stmtListMaxVarId ss < nxt →
    IsPrimitiveCopyStmtList (implementCopiesListAux ss nxt).1
  | [], _, _, _ => trivial
  | s :: rest, nxt, hDisj, hLt =>
    ⟨implementCopiesAux_primitive s nxt hDisj.1 (by unfold stmtListMaxVarId at hLt; omega),
     implementCopiesListAux_primitive rest _ hDisj.2
       (by have := implementCopiesAux_nxt_ge s nxt; unfold stmtListMaxVarId at hLt; omega)⟩

end

theorem implementCopies_primitive {s : Stmt} {startVarId : Nat}
    (hDisj : CopyDstVarsDisjoint s) (hBnd : stmtMaxVarId s < startVarId) :
    IsPrimitiveCopyStmt (implementCopies s startVarId) :=
  implementCopiesAux_primitive s startVarId hDisj hBnd

end Slinky.Builder
