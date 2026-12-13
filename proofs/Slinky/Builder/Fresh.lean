/-
Variable freshness, pure-expression classification, and environment-agreement lemmas.
Foundation for proving that compiler-generated fresh variables (sanitized metadata symbols,
loop induction variables, `.uncropped` clones, copy view temporaries) cannot perturb user
expressions, and that pure expressions evaluate identically in `evalPureExpr` and `evalExpr`.
-/

module

public import Slinky.Core.Expr
public import Slinky.Semantics.ExprEval
public import Slinky.Input.IR

@[expose] public section

namespace Slinky.Builder

/-! ### Variable Occurrence & Maximum ID Tracking -/

mutual

def exprMentionsVar (v : Var) : Expr → Bool
  | .var sym => v == sym
  | .bufField sym _ => v == sym
  | .const _ => false
  | .constBuf _ => false
  | .letE lets body => exprMentionsVarLets v lets || exprMentionsVar v body
  | .binOp _ a b => exprMentionsVar v a || exprMentionsVar v b
  | .not a => exprMentionsVar v a
  | .select c t f => exprMentionsVar v c || exprMentionsVar v t || exprMentionsVar v f
  | .intrinsic _ args => exprMentionsVarOptList v args
  | .call _ args => exprMentionsVarList v args

def exprMentionsVarLets (v : Var) : List (Var × Expr) → Bool
  | [] => false
  | (_, e) :: rest => exprMentionsVar v e || exprMentionsVarLets v rest

def exprMentionsVarOptList (v : Var) : List (Option Expr) → Bool
  | [] => false
  | none :: rest => exprMentionsVarOptList v rest
  | some e :: rest => exprMentionsVar v e || exprMentionsVarOptList v rest

def exprMentionsVarList (v : Var) : List Expr → Bool
  | [] => false
  | e :: rest => exprMentionsVar v e || exprMentionsVarList v rest

end

mutual

def exprMaxVarId : Expr → Nat
  | .var sym => sym.id
  | .bufField sym _ => sym.id
  | .const _ => 0
  | .constBuf _ => 0
  | .letE lets body => max (exprMaxVarIdLets lets) (exprMaxVarId body)
  | .binOp _ a b => max (exprMaxVarId a) (exprMaxVarId b)
  | .not a => exprMaxVarId a
  | .select c t f => max (exprMaxVarId c) (max (exprMaxVarId t) (exprMaxVarId f))
  | .intrinsic _ args => exprMaxVarIdOptList args
  | .call _ args => exprMaxVarIdList args

def exprMaxVarIdLets : List (Var × Expr) → Nat
  | [] => 0
  | (sym, e) :: rest => max sym.id (max (exprMaxVarId e) (exprMaxVarIdLets rest))

def exprMaxVarIdOptList : List (Option Expr) → Nat
  | [] => 0
  | none :: rest => exprMaxVarIdOptList rest
  | some e :: rest => max (exprMaxVarId e) (exprMaxVarIdOptList rest)

def exprMaxVarIdList : List Expr → Nat
  | [] => 0
  | e :: rest => max (exprMaxVarId e) (exprMaxVarIdList rest)

end

def optExprMaxVarId : Option Expr → Nat
  | none => 0
  | some e => exprMaxVarId e

def intervalExprMaxVarId (iv : IntervalExpr) : Nat :=
  max (optExprMaxVarId iv.min) (optExprMaxVarId iv.max)

def boxExprMaxVarId (box : BoxExpr) : Nat :=
  box.foldl (fun acc iv => max acc (intervalExprMaxVarId iv)) 0

def dimExprMaxVarId (d : DimExpr) : Nat :=
  max (intervalExprMaxVarId d.bounds) (max (optExprMaxVarId d.stride) (optExprMaxVarId d.foldFactor))

def bufferExprMaxVarId (b : BufferExpr) : Nat :=
  let dMax := b.dims.foldl (fun acc d => max acc (dimExprMaxVarId d)) 0
  max b.sym.id (max (exprMaxVarId b.elemSize) dMax)

def funcInputMaxVarId (inp : FuncInput) : Nat :=
  let sMax := inp.outputSlice.foldl (fun acc s? => max acc (optExprMaxVarId s?)) 0
  max inp.buffer.id
    (max (boxExprMaxVarId inp.bounds)
      (max (boxExprMaxVarId inp.inputCrop)
        (max (boxExprMaxVarId inp.outputCrop) sMax)))

def funcOutputMaxVarId (o : FuncOutput) : Nat :=
  o.dims.foldl (fun acc v => max acc v.id) o.buffer.id

def funcMaxVarId (f : Func) : Nat :=
  let inMax := f.inputs.foldl (fun acc i => max acc (funcInputMaxVarId i)) 0
  let outMax := f.outputs.foldl (fun acc o => max acc (funcOutputMaxVarId o)) 0
  let kindMax := match f.kind with
    | .call _ scalars _ => exprMaxVarIdList scalars
    | .copy _ _ => 0
  max inMax (max outMax kindMax)

def loopNodeMaxVarId (n : LoopNode) : Nat :=
  let dMax := n.dims.foldl (fun acc od => max acc (max od.buf.id od.dim.id)) 0
  max dMax (max (exprMaxVarId n.step) (exprMaxVarId n.maxWorkers))

def loopNestMaxVarId (nest : LoopNest) : Nat :=
  let lMax := nest.loops.foldl (fun acc n => max acc (loopNodeMaxVarId n)) 0
  let pMax := nest.placements.foldl (fun acc (v, _) => max acc v.id) 0
  let sMax := nest.stores.foldl (fun acc (v, _) => max acc v.id) 0
  max lMax (max pMax sMax)

/-- Upper bound on all `Var.id` values appearing anywhere in `spec`.
    Every compiler-generated variable with `id > specMaxVarId spec` is guaranteed fresh. -/
def specMaxVarId (spec : PipelineSpec) : Nat :=
  let aMax := spec.args.foldl (fun acc v => max acc v.id) 0
  let iMax := spec.inputs.foldl (fun acc v => max acc v.id) 0
  let oMax := spec.outputs.foldl (fun acc v => max acc v.id) 0
  let bMax := spec.buffers.foldl (fun acc b => max acc (bufferExprMaxVarId b)) 0
  let fMax := spec.funcs.foldl (fun acc f => max acc (funcMaxVarId f)) 0
  let lMax := exprMaxVarIdLets spec.lets
  let nMax := loopNestMaxVarId spec.loops
  max aMax (max iMax (max oMax (max bMax (max fMax (max lMax nMax)))))

/-! ### `exprMentionsVar` vs. `exprMaxVarId` -/

mutual

theorem exprMentionsVar_le_maxVarId (v : Var) :
    ∀ e : Expr, exprMentionsVar v e = true → v.id ≤ exprMaxVarId e
  | .var sym, h => by
    simp only [exprMentionsVar, beq_iff_eq] at h
    subst h; simp [exprMaxVarId]
  | .bufField sym _, h => by
    simp only [exprMentionsVar, beq_iff_eq] at h
    subst h; simp [exprMaxVarId]
  | .const _, h => by simp [exprMentionsVar] at h
  | .constBuf _, h => by simp [exprMentionsVar] at h
  | .letE lets body, h => by
    simp only [exprMentionsVar, Bool.or_eq_true] at h
    simp only [exprMaxVarId]
    rcases h with hl | hb
    · exact Nat.le_trans (exprMentionsVarLets_le_maxVarId v lets hl) (Nat.le_max_left _ _)
    · exact Nat.le_trans (exprMentionsVar_le_maxVarId v body hb) (Nat.le_max_right _ _)
  | .binOp _ a b, h => by
    simp only [exprMentionsVar, Bool.or_eq_true] at h
    simp only [exprMaxVarId]
    rcases h with ha | hb
    · exact Nat.le_trans (exprMentionsVar_le_maxVarId v a ha) (Nat.le_max_left _ _)
    · exact Nat.le_trans (exprMentionsVar_le_maxVarId v b hb) (Nat.le_max_right _ _)
  | .not a, h => exprMentionsVar_le_maxVarId v a h
  | .select c t f, h => by
    simp only [exprMentionsVar, Bool.or_eq_true] at h
    simp only [exprMaxVarId]
    rcases h with (hc | ht) | hf
    · exact Nat.le_trans (exprMentionsVar_le_maxVarId v c hc) (Nat.le_max_left _ _)
    · exact Nat.le_trans (exprMentionsVar_le_maxVarId v t ht)
        (Nat.le_trans (Nat.le_max_left _ _) (Nat.le_max_right _ _))
    · exact Nat.le_trans (exprMentionsVar_le_maxVarId v f hf)
        (Nat.le_trans (Nat.le_max_right _ _) (Nat.le_max_right _ _))
  | .intrinsic _ args, h => exprMentionsVarOptList_le_maxVarId v args h
  | .call _ args, h => exprMentionsVarList_le_maxVarId v args h

theorem exprMentionsVarLets_le_maxVarId (v : Var) :
    ∀ lets : List (Var × Expr), exprMentionsVarLets v lets = true → v.id ≤ exprMaxVarIdLets lets
  | [], h => by simp [exprMentionsVarLets] at h
  | (_, e) :: rest, h => by
    simp only [exprMentionsVarLets, Bool.or_eq_true] at h
    simp only [exprMaxVarIdLets]
    rcases h with he | hr
    · exact Nat.le_trans (exprMentionsVar_le_maxVarId v e he)
        (Nat.le_trans (Nat.le_max_left _ _) (Nat.le_max_right _ _))
    · exact Nat.le_trans (exprMentionsVarLets_le_maxVarId v rest hr)
        (Nat.le_trans (Nat.le_max_right _ _) (Nat.le_max_right _ _))

theorem exprMentionsVarOptList_le_maxVarId (v : Var) :
    ∀ args : List (Option Expr), exprMentionsVarOptList v args = true → v.id ≤ exprMaxVarIdOptList args
  | [], h => by simp [exprMentionsVarOptList] at h
  | none :: rest, h => exprMentionsVarOptList_le_maxVarId v rest h
  | some e :: rest, h => by
    simp only [exprMentionsVarOptList, Bool.or_eq_true] at h
    simp only [exprMaxVarIdOptList]
    rcases h with he | hr
    · exact Nat.le_trans (exprMentionsVar_le_maxVarId v e he) (Nat.le_max_left _ _)
    · exact Nat.le_trans (exprMentionsVarOptList_le_maxVarId v rest hr) (Nat.le_max_right _ _)

theorem exprMentionsVarList_le_maxVarId (v : Var) :
    ∀ args : List Expr, exprMentionsVarList v args = true → v.id ≤ exprMaxVarIdList args
  | [], h => by simp [exprMentionsVarList] at h
  | e :: rest, h => by
    simp only [exprMentionsVarList, Bool.or_eq_true] at h
    simp only [exprMaxVarIdList]
    rcases h with he | hr
    · exact Nat.le_trans (exprMentionsVar_le_maxVarId v e he) (Nat.le_max_left _ _)
    · exact Nat.le_trans (exprMentionsVarList_le_maxVarId v rest hr) (Nat.le_max_right _ _)

end

theorem exprMentionsVar_false_of_gt {v : Var} {e : Expr} (hgt : exprMaxVarId e < v.id) :
    exprMentionsVar v e = false := by
  cases hm : exprMentionsVar v e with
  | false => rfl
  | true =>
    have hle := exprMentionsVar_le_maxVarId v e hm
    omega

/-! ### Pure Expression Classification & State-Independence -/

/-- Whether an `Intrinsic` is side-effect-free and independent of `RuntimeState` and `taskDone`. -/
def isPureIntrinsic : Intrinsic → Bool
  | .abs | .andThen | .orElse | .bufferAt | .bufferSizeBytes | .validateBuffer => true
  | .free | .traceBegin | .traceEnd | .semaphoreInit | .semaphoreSignal
  | .semaphoreWait | .waitFor => false

mutual

/-- Whether `e` performs no heap, semaphore, trace, or task-wait side effects. -/
def isPureExpr : Expr → Bool
  | .var _ | .bufField _ _ | .const _ | .constBuf _ => true
  | .letE lets body => isPureExprLets lets && isPureExpr body
  | .binOp _ a b => isPureExpr a && isPureExpr b
  | .not a => isPureExpr a
  | .select c t f => isPureExpr c && isPureExpr t && isPureExpr f
  | .intrinsic fn args => isPureIntrinsic fn && isPureExprOptList args
  | .call _ args => isPureExprList args

def isPureExprLets : List (Var × Expr) → Bool
  | [] => true
  | (_, e) :: rest => isPureExpr e && isPureExprLets rest

def isPureExprOptList : List (Option Expr) → Bool
  | [] => true
  | none :: rest => isPureExprOptList rest
  | some e :: rest => isPureExpr e && isPureExprOptList rest

def isPureExprList : List Expr → Bool
  | [] => true
  | e :: rest => isPureExpr e && isPureExprList rest

end

/-! ### Environment Agreement Theorems -/

mutual

theorem evalExpr_agreeOn (fnEnv : PureExprEnv) (td : TaskId → Bool)
    {e₁ e₂ : Env} (st : RuntimeState) :
    ∀ e : Expr,
      (∀ v, exprMentionsVar v e = true → e₁ v = e₂ v) →
      evalExpr fnEnv td e₁ st e = evalExpr fnEnv td e₂ st e
  | .var sym, hag => by
    simp only [evalExpr]
    rw [hag sym (by simp [exprMentionsVar])]
  | .bufField sym field, hag => by
    simp only [evalExpr, Env.lookupBuf]
    rw [hag sym (by simp [exprMentionsVar])]
  | .const _, _ => by simp [evalExpr]
  | .constBuf _, _ => by simp [evalExpr]
  | .letE lets body, hag => by
    simp only [evalExpr]
    exact evalLetExprBindings_agreeOn fnEnv td st lets body
      (fun v hv => hag v (by simp [exprMentionsVar, hv]))
      (fun v hv => hag v (by simp [exprMentionsVar, hv]))
  | .binOp op a b, hag => by
    simp only [evalExpr, bind, Except.bind]
    rw [evalExpr_agreeOn fnEnv td st a (fun v hv => hag v (by simp [exprMentionsVar, hv]))]
    cases evalExpr fnEnv td e₂ st a with
    | error err => rfl
    | ok p =>
      rcases p with ⟨va, st₁⟩
      simp only
      rw [evalExpr_agreeOn fnEnv td st₁ b (fun v hv => hag v (by simp [exprMentionsVar, hv]))]
  | .not a, hag => by
    simp only [evalExpr, bind, Except.bind]
    rw [evalExpr_agreeOn fnEnv td st a hag]
  | .select c t f, hag => by
    simp only [evalExpr, bind, Except.bind]
    rw [evalExpr_agreeOn fnEnv td st c (fun v hv => hag v (by simp [exprMentionsVar, hv]))]
    cases evalExpr fnEnv td e₂ st c with
    | error err => rfl
    | ok p =>
      rcases p with ⟨vc, st₁⟩
      simp only
      split
      · exact evalExpr_agreeOn fnEnv td st₁ t (fun v hv => hag v (by simp [exprMentionsVar, hv]))
      · exact evalExpr_agreeOn fnEnv td st₁ f (fun v hv => hag v (by simp [exprMentionsVar, hv]))
  | .call fnId args, hag => by
    simp only [evalExpr, bind, Except.bind]
    rw [evalIntExprList_agreeOn fnEnv td st args hag]
  | .intrinsic fn args, hag => by
    cases fn with
    | abs =>
      cases args with
      | nil => simp [evalExpr]
      | cons a? rest =>
        cases a? with
        | none => simp [evalExpr]
        | some a =>
          cases rest with
          | nil =>
            simp only [evalExpr, bind, Except.bind]
            rw [evalExpr_agreeOn fnEnv td st a
              (fun v hv => hag v (by simp [exprMentionsVar, exprMentionsVarOptList, hv]))]
          | cons _ _ => simp [evalExpr]
    | andThen =>
      simp only [evalExpr]
      exact evalShortCircuit_agreeOn fnEnv td st true args hag
    | orElse =>
      simp only [evalExpr]
      exact evalShortCircuit_agreeOn fnEnv td st false args hag
    | bufferAt =>
      cases args with
      | nil => simp [evalExpr]
      | cons a? rest =>
        cases a? with
        | none => simp [evalExpr]
        | some a =>
          cases a with
          | var sym =>
            simp only [evalExpr, Env.lookupBuf, bind, Except.bind]
            rw [hag sym (by simp [exprMentionsVar, exprMentionsVarOptList])]
            rw [evalOptIntExprList_agreeOn fnEnv td st rest
              (fun v hv => hag v (by simp [exprMentionsVar, exprMentionsVarOptList, hv]))]
          | _ => simp [evalExpr]
    | bufferSizeBytes =>
      cases args with
      | nil => simp [evalExpr]
      | cons a? rest =>
        cases a? with
        | none => simp [evalExpr]
        | some a =>
          cases a with
          | var sym =>
            cases rest with
            | nil =>
              simp only [evalExpr, Env.lookupBuf]
              rw [hag sym (by simp [exprMentionsVar, exprMentionsVarOptList])]
            | cons _ _ => simp [evalExpr]
          | _ => simp [evalExpr]
    | validateBuffer =>
      cases args with
      | nil => simp [evalExpr]
      | cons a? rest =>
        cases a? with
        | none => simp [evalExpr]
        | some a =>
          cases a with
          | var sym =>
            cases rest with
            | nil =>
              simp only [evalExpr, Env.lookupBuf]
              rw [hag sym (by simp [exprMentionsVar, exprMentionsVarOptList])]
            | cons _ _ => simp [evalExpr]
          | _ => simp [evalExpr]
    | free =>
      cases args with
      | nil => simp [evalExpr]
      | cons a? rest =>
        cases a? with
        | none => simp [evalExpr]
        | some a =>
          cases a with
          | var sym =>
            cases rest with
            | nil =>
              simp only [evalExpr, Env.lookupBuf]
              rw [hag sym (by simp [exprMentionsVar, exprMentionsVarOptList])]
            | cons _ _ => simp [evalExpr]
          | _ => simp [evalExpr]
    | traceBegin =>
      cases args with
      | nil => simp [evalExpr]
      | cons a? rest =>
        cases a? with
        | none => simp [evalExpr]
        | some a =>
          cases rest with
          | nil =>
            simp only [evalExpr, bind, Except.bind]
            rw [evalExpr_agreeOn fnEnv td st a
              (fun v hv => hag v (by simp [exprMentionsVar, exprMentionsVarOptList, hv]))]
          | cons _ _ => simp [evalExpr]
    | traceEnd =>
      cases args with
      | nil => simp [evalExpr]
      | cons a? rest =>
        cases a? with
        | none => simp [evalExpr]
        | some a =>
          cases rest with
          | nil =>
            simp only [evalExpr, bind, Except.bind]
            rw [evalExpr_agreeOn fnEnv td st a
              (fun v hv => hag v (by simp [exprMentionsVar, exprMentionsVarOptList, hv]))]
          | cons _ _ => simp [evalExpr]
    | semaphoreInit =>
      cases args with
      | nil => simp [evalExpr]
      | cons a? rest =>
        cases a? with
        | none => simp [evalExpr]
        | some semE =>
          cases rest with
          | nil => simp [evalExpr]
          | cons countE? tail =>
            cases tail with
            | nil =>
              simp only [evalExpr, bind, Except.bind]
              rw [evalExpr_agreeOn fnEnv td st semE
                (fun v hv => hag v (by simp [exprMentionsVar, exprMentionsVarOptList, hv]))]
              cases evalExpr fnEnv td e₂ st semE with
              | error err => rfl
              | ok p =>
                rcases p with ⟨sv, st₁⟩
                cases sv with
                | ptr op =>
                  cases op with
                  | none => rfl
                  | some ptr =>
                    cases countE? with
                    | none => rfl
                    | some ce =>
                      simp only
                      rw [evalExpr_agreeOn fnEnv td st₁ ce
                        (fun v hv => hag v (by simp [exprMentionsVar, exprMentionsVarOptList, hv]))]
                | _ => rfl
            | cons _ _ => simp [evalExpr]
    | semaphoreSignal =>
      simp only [evalExpr, bind, Except.bind]
      rw [evalSemPairs_agreeOn fnEnv td st .semaphoreSignal args hag]
    | semaphoreWait =>
      simp only [evalExpr, bind, Except.bind]
      rw [evalSemPairs_agreeOn fnEnv td st .semaphoreWait args hag]
    | waitFor =>
      cases args with
      | nil => simp [evalExpr]
      | cons a? rest =>
        simp only [evalExpr, bind, Except.bind]
        rw [evalWaitForArgs_agreeOn fnEnv td st (a? :: rest) hag]
termination_by e _ => sizeOf e

theorem evalLetExprBindings_agreeOn (fnEnv : PureExprEnv) (td : TaskId → Bool)
    {e₁ e₂ : Env} (st : RuntimeState) :
    ∀ (lets : List (Var × Expr)) (body : Expr),
      (∀ v, exprMentionsVarLets v lets = true → e₁ v = e₂ v) →
      (∀ v, exprMentionsVar v body = true → e₁ v = e₂ v) →
      (do let (env', st') ← evalLetExprBindings fnEnv td e₁ st lets; evalExpr fnEnv td env' st' body) =
      (do let (env', st') ← evalLetExprBindings fnEnv td e₂ st lets; evalExpr fnEnv td env' st' body)
  | [], body, _, hbody => by
    simp only [evalLetExprBindings, bind, Except.bind]
    exact evalExpr_agreeOn fnEnv td st body hbody
  | (sym, rhs) :: rest, body, hlets, hbody => by
    simp only [evalLetExprBindings, bind, Except.bind]
    rw [evalExpr_agreeOn fnEnv td st rhs
      (fun v hv => hlets v (by simp [exprMentionsVarLets, hv]))]
    cases evalExpr fnEnv td e₂ st rhs with
    | error err => rfl
    | ok p =>
      rcases p with ⟨val, st₁⟩
      have hlets' : ∀ v, exprMentionsVarLets v rest = true → (e₁.set sym val) v = (e₂.set sym val) v := by
        intro v hv
        by_cases hvs : v = sym
        · subst hvs; simp
        · rw [Env.set_ne _ _ hvs, Env.set_ne _ _ hvs]
          exact hlets v (by simp [exprMentionsVarLets, hv])
      have hbody' : ∀ v, exprMentionsVar v body = true → (e₁.set sym val) v = (e₂.set sym val) v := by
        intro v hv
        by_cases hvs : v = sym
        · subst hvs; simp
        · rw [Env.set_ne _ _ hvs, Env.set_ne _ _ hvs]
          exact hbody v hv
      exact evalLetExprBindings_agreeOn fnEnv td st₁ rest body hlets' hbody'
termination_by lets body _ _ => sizeOf lets + sizeOf body

theorem evalIntExprList_agreeOn (fnEnv : PureExprEnv) (td : TaskId → Bool)
    {e₁ e₂ : Env} (st : RuntimeState) :
    ∀ args : List Expr,
      (∀ v, exprMentionsVarList v args = true → e₁ v = e₂ v) →
      evalIntExprList fnEnv td e₁ st args = evalIntExprList fnEnv td e₂ st args
  | [], _ => by simp [evalIntExprList]
  | a :: rest, hag => by
    simp only [evalIntExprList, bind, Except.bind]
    rw [evalExpr_agreeOn fnEnv td st a (fun v hv => hag v (by simp [exprMentionsVarList, hv]))]
    cases evalExpr fnEnv td e₂ st a with
    | error err => rfl
    | ok p =>
      rcases p with ⟨v, st₁⟩
      simp only
      cases v with
      | int n =>
        rw [evalIntExprList_agreeOn fnEnv td st₁ rest
          (fun v hv => hag v (by simp [exprMentionsVarList, hv]))]
      | _ => rfl
termination_by args _ => sizeOf args

theorem evalOptIntExprList_agreeOn (fnEnv : PureExprEnv) (td : TaskId → Bool)
    {e₁ e₂ : Env} (st : RuntimeState) :
    ∀ args : List (Option Expr),
      (∀ v, exprMentionsVarOptList v args = true → e₁ v = e₂ v) →
      evalOptIntExprList fnEnv td e₁ st args = evalOptIntExprList fnEnv td e₂ st args
  | [], _ => by simp [evalOptIntExprList]
  | none :: rest, hag => by
    simp only [evalOptIntExprList, bind, Except.bind]
    rw [evalOptIntExprList_agreeOn fnEnv td st rest hag]
  | some a :: rest, hag => by
    simp only [evalOptIntExprList, bind, Except.bind]
    rw [evalExpr_agreeOn fnEnv td st a (fun v hv => hag v (by simp [exprMentionsVarOptList, hv]))]
    cases evalExpr fnEnv td e₂ st a with
    | error err => rfl
    | ok p =>
      rcases p with ⟨v, st₁⟩
      simp only
      cases v with
      | int n =>
        rw [evalOptIntExprList_agreeOn fnEnv td st₁ rest
          (fun v hv => hag v (by simp [exprMentionsVarOptList, hv]))]
      | _ => rfl
termination_by args _ => sizeOf args

theorem evalShortCircuit_agreeOn (fnEnv : PureExprEnv) (td : TaskId → Bool)
    {e₁ e₂ : Env} (st : RuntimeState) (isAnd : Bool) :
    ∀ args : List (Option Expr),
      (∀ v, exprMentionsVarOptList v args = true → e₁ v = e₂ v) →
      evalShortCircuit fnEnv td e₁ st isAnd args = evalShortCircuit fnEnv td e₂ st isAnd args
  | [], _ => by simp [evalShortCircuit]
  | none :: _, _ => by simp [evalShortCircuit]
  | some a :: rest, hag => by
    simp only [evalShortCircuit, bind, Except.bind]
    rw [evalExpr_agreeOn fnEnv td st a (fun v hv => hag v (by simp [exprMentionsVarOptList, hv]))]
    cases evalExpr fnEnv td e₂ st a with
    | error err => rfl
    | ok p =>
      rcases p with ⟨v, st₁⟩
      simp only
      split
      · rfl
      · split
        · rfl
        · exact evalShortCircuit_agreeOn fnEnv td st₁ isAnd rest
            (fun v hv => hag v (by simp [exprMentionsVarOptList, hv]))
termination_by args _ => sizeOf args

theorem evalSemPairs_agreeOn (fnEnv : PureExprEnv) (td : TaskId → Bool)
    {e₁ e₂ : Env} (st : RuntimeState) (fn : Intrinsic) :
    ∀ args : List (Option Expr),
      (∀ v, exprMentionsVarOptList v args = true → e₁ v = e₂ v) →
      evalSemPairs fnEnv td e₁ st fn args = evalSemPairs fnEnv td e₂ st fn args
  | [], _ => by simp [evalSemPairs]
  | none :: _, _ => by simp [evalSemPairs]
  | [some _], _ => by simp [evalSemPairs]
  | some semE :: countE? :: tail, hag => by
    simp only [evalSemPairs, bind, Except.bind]
    rw [evalExpr_agreeOn fnEnv td st semE
      (fun v hv => hag v (by simp [exprMentionsVarOptList, hv]))]
    cases evalExpr fnEnv td e₂ st semE with
    | error err => rfl
    | ok p =>
      rcases p with ⟨sv, st₁⟩
      simp only
      cases sv with
      | ptr op =>
        cases op with
        | none => rfl
        | some ptr =>
          cases countE? with
          | none =>
            simp only
            rw [evalSemPairs_agreeOn fnEnv td st₁ fn tail
              (fun v hv => hag v (by simp [exprMentionsVarOptList, hv]))]
          | some ce =>
            simp only
            rw [evalExpr_agreeOn fnEnv td st₁ ce
              (fun v hv => hag v (by simp [exprMentionsVarOptList, hv]))]
            cases evalExpr fnEnv td e₂ st₁ ce with
            | error err => rfl
            | ok q =>
              rcases q with ⟨cv, st₂⟩
              simp only
              cases cv with
              | int n =>
                rw [evalSemPairs_agreeOn fnEnv td st₂ fn tail
                  (fun v hv => hag v (by simp [exprMentionsVarOptList, hv]))]
              | _ => rfl
      | _ => rfl
termination_by args _ => sizeOf args

theorem evalWaitForArgs_agreeOn (fnEnv : PureExprEnv) (td : TaskId → Bool)
    {e₁ e₂ : Env} (st : RuntimeState) :
    ∀ args : List (Option Expr),
      (∀ v, exprMentionsVarOptList v args = true → e₁ v = e₂ v) →
      evalWaitForArgs fnEnv td e₁ st args = evalWaitForArgs fnEnv td e₂ st args
  | [], _ => by simp [evalWaitForArgs]
  | none :: _, _ => by simp [evalWaitForArgs]
  | some a :: rest, hag => by
    simp only [evalWaitForArgs, bind, Except.bind]
    rw [evalExpr_agreeOn fnEnv td st a (fun v hv => hag v (by simp [exprMentionsVarOptList, hv]))]
    cases evalExpr fnEnv td e₂ st a with
    | error err => rfl
    | ok p =>
      rcases p with ⟨v, st₁⟩
      simp only
      have hr := evalWaitForArgs_agreeOn fnEnv td st₁ rest
        (fun v hv => hag v (by simp [exprMentionsVarOptList, hv]))
      cases v with
      | task tid => simp [hr]
      | int n =>
        cases n with
        | ofNat k =>
          cases k with
          | zero => simp [hr]
          | succ _ => rfl
        | negSucc _ => rfl
      | _ => rfl
termination_by args _ => sizeOf args

end

theorem evalPureExpr_agreeOn (fnEnv : PureExprEnv) {e₁ e₂ : Env} (e : Expr)
    (hag : ∀ v, exprMentionsVar v e = true → e₁ v = e₂ v) :
    evalPureExpr fnEnv e₁ e = evalPureExpr fnEnv e₂ e := by
  unfold evalPureExpr
  rw [evalExpr_agreeOn fnEnv (fun _ => false) {} e hag]

theorem evalPureInt_agreeOn (fnEnv : PureExprEnv) {e₁ e₂ : Env} (e : Expr)
    (hag : ∀ v, exprMentionsVar v e = true → e₁ v = e₂ v) :
    evalPureInt fnEnv e₁ e = evalPureInt fnEnv e₂ e := by
  unfold evalPureInt
  rw [evalPureExpr_agreeOn fnEnv e hag]

theorem evalExpr_set_nonmention (fnEnv : PureExprEnv) (td : TaskId → Bool)
    (env : Env) (st : RuntimeState) {v : Var} (val : RuntimeVal) {e : Expr}
    (hnm : exprMentionsVar v e = false) :
    evalExpr fnEnv td (env.set v val) st e = evalExpr fnEnv td env st e := by
  apply evalExpr_agreeOn
  intro w hw
  have hne : w ≠ v := by
    intro heq; subst heq; simp [hw] at hnm
  exact Env.set_ne env val hne

theorem evalPureInt_set_nonmention (fnEnv : PureExprEnv) (env : Env)
    {v : Var} (val : RuntimeVal) {e : Expr} (hnm : exprMentionsVar v e = false) :
    evalPureInt fnEnv (env.set v val) e = evalPureInt fnEnv env e := by
  unfold evalPureInt evalPureExpr
  rw [evalExpr_set_nonmention fnEnv (fun _ => false) env {} val hnm]

/-! ### Pure Expression State-Independence (`evalPureExpr` ↔ `evalExpr`) -/

mutual

theorem evalExpr_of_isPure (fnEnv : PureExprEnv) (td₁ td₂ : TaskId → Bool)
    (env : Env) (st₁ st₂ : RuntimeState) :
    ∀ e : Expr, isPureExpr e = true →
      evalExpr fnEnv td₁ env st₁ e =
        (evalExpr fnEnv td₂ env st₂ e).map (fun (v, _) => (v, st₁))
  | .var sym, _ => by
    simp only [evalExpr]
    cases env sym <;> rfl
  | .bufField sym field, _ => by
    simp only [evalExpr]
    cases env.lookupBuf sym <;> rfl
  | .const _, _ => by simp [evalExpr, Except.map]
  | .constBuf _, _ => by simp [evalExpr, Except.map]
  | .letE lets body, hp => by
    simp only [isPureExpr, Bool.and_eq_true] at hp
    simp only [evalExpr, bind, Except.bind]
    rw [evalLetExprBindings_of_isPure fnEnv td₁ td₂ env st₁ st₂ lets hp.1]
    cases evalLetExprBindings fnEnv td₂ env st₂ lets with
    | error err => rfl
    | ok p =>
      rcases p with ⟨env', st₂'⟩
      simp only [Except.map]
      exact evalExpr_of_isPure fnEnv td₁ td₂ env' st₁ st₂' body hp.2
  | .binOp op a b, hp => by
    simp only [isPureExpr, Bool.and_eq_true] at hp
    simp only [evalExpr, bind, Except.bind]
    rw [evalExpr_of_isPure fnEnv td₁ td₂ env st₁ st₂ a hp.1]
    cases evalExpr fnEnv td₂ env st₂ a with
    | error err => rfl
    | ok pa =>
      rcases pa with ⟨va, sta⟩
      simp only [Except.map]
      rw [evalExpr_of_isPure fnEnv td₁ td₂ env st₁ sta b hp.2]
      cases evalExpr fnEnv td₂ env sta b with
      | error err => rfl
      | ok pb =>
        rcases pb with ⟨vb, stb⟩
        simp only [Except.map]
        cases evalBinOp op va vb <;> rfl
  | .not a, hp => by
    simp only [evalExpr, bind, Except.bind]
    rw [evalExpr_of_isPure fnEnv td₁ td₂ env st₁ st₂ a hp]
    cases evalExpr fnEnv td₂ env st₂ a <;> rfl
  | .select c t f, hp => by
    simp only [isPureExpr, Bool.and_eq_true] at hp
    simp only [evalExpr, bind, Except.bind]
    rw [evalExpr_of_isPure fnEnv td₁ td₂ env st₁ st₂ c hp.1.1]
    cases evalExpr fnEnv td₂ env st₂ c with
    | error err => rfl
    | ok pc =>
      rcases pc with ⟨vc, stc⟩
      simp only [Except.map]
      split
      · exact evalExpr_of_isPure fnEnv td₁ td₂ env st₁ stc t hp.1.2
      · exact evalExpr_of_isPure fnEnv td₁ td₂ env st₁ stc f hp.2
  | .call fnId args, hp => by
    simp only [evalExpr, bind, Except.bind]
    rw [evalIntExprList_of_isPure fnEnv td₁ td₂ env st₁ st₂ args hp]
    cases evalIntExprList fnEnv td₂ env st₂ args with
    | error err => rfl
    | ok p =>
      rcases p with ⟨vals, _⟩
      simp only [Except.map]
      cases fnEnv fnId vals <;> rfl
  | .intrinsic fn args, hp => by
    simp only [isPureExpr, Bool.and_eq_true] at hp
    cases fn with
    | abs =>
      cases args with
      | nil => simp [evalExpr, Except.map]
      | cons a? rest =>
        cases a? with
        | none => simp [evalExpr, Except.map]
        | some a =>
          cases rest with
          | nil =>
            simp only [isPureExprOptList, Bool.and_true] at hp
            simp only [evalExpr, bind, Except.bind]
            rw [evalExpr_of_isPure fnEnv td₁ td₂ env st₁ st₂ a hp.2]
            cases evalExpr fnEnv td₂ env st₂ a with
            | error err => rfl
            | ok p =>
              rcases p with ⟨v, _⟩
              cases v <;> rfl
          | cons _ _ => simp [evalExpr, Except.map]
    | andThen =>
      simp only [evalExpr]
      exact evalShortCircuit_of_isPure fnEnv td₁ td₂ env st₁ st₂ true args hp.2
    | orElse =>
      simp only [evalExpr]
      exact evalShortCircuit_of_isPure fnEnv td₁ td₂ env st₁ st₂ false args hp.2
    | bufferAt =>
      cases args with
      | nil => simp [evalExpr, Except.map]
      | cons a? rest =>
        cases a? with
        | none => simp [evalExpr, Except.map]
        | some a =>
          cases a with
          | var sym =>
            simp only [isPureExprOptList, isPureExpr, Bool.true_and] at hp
            simp only [evalExpr, bind, Except.bind]
            cases env.lookupBuf sym with
            | none => rfl
            | some b =>
              rw [evalOptIntExprList_of_isPure fnEnv td₁ td₂ env st₁ st₂ rest hp.2]
              cases evalOptIntExprList fnEnv td₂ env st₂ rest <;> rfl
          | _ => simp [evalExpr, Except.map]
    | bufferSizeBytes =>
      cases args with
      | nil => simp [evalExpr, Except.map]
      | cons a? rest =>
        cases a? with
        | none => simp [evalExpr, Except.map]
        | some a =>
          cases a with
          | var sym =>
            cases rest with
            | nil =>
              simp only [evalExpr]
              cases env.lookupBuf sym <;> rfl
            | cons _ _ => simp [evalExpr, Except.map]
          | _ => simp [evalExpr, Except.map]
    | validateBuffer =>
      cases args with
      | nil => simp [evalExpr, Except.map]
      | cons a? rest =>
        cases a? with
        | none => simp [evalExpr, Except.map]
        | some a =>
          cases a with
          | var sym =>
            cases rest with
            | nil =>
              simp only [evalExpr]
              cases env.lookupBuf sym <;> rfl
            | cons _ _ => simp [evalExpr, Except.map]
          | _ => simp [evalExpr, Except.map]
    | free | traceBegin | traceEnd | semaphoreInit | semaphoreSignal | semaphoreWait | waitFor =>
      simp [isPureIntrinsic] at hp

theorem evalLetExprBindings_of_isPure (fnEnv : PureExprEnv) (td₁ td₂ : TaskId → Bool)
    (env : Env) (st₁ st₂ : RuntimeState) :
    ∀ lets : List (Var × Expr), isPureExprLets lets = true →
      evalLetExprBindings fnEnv td₁ env st₁ lets =
        (evalLetExprBindings fnEnv td₂ env st₂ lets).map (fun (e', _) => (e', st₁))
  | [], _ => by simp [evalLetExprBindings, Except.map]
  | (sym, rhs) :: rest, hp => by
    simp only [isPureExprLets, Bool.and_eq_true] at hp
    simp only [evalLetExprBindings, bind, Except.bind]
    rw [evalExpr_of_isPure fnEnv td₁ td₂ env st₁ st₂ rhs hp.1]
    cases evalExpr fnEnv td₂ env st₂ rhs with
    | error err => rfl
    | ok p =>
      rcases p with ⟨val, st₂'⟩
      simp only [Except.map]
      exact evalLetExprBindings_of_isPure fnEnv td₁ td₂ (env.set sym val) st₁ st₂' rest hp.2

theorem evalIntExprList_of_isPure (fnEnv : PureExprEnv) (td₁ td₂ : TaskId → Bool)
    (env : Env) (st₁ st₂ : RuntimeState) :
    ∀ args : List Expr, isPureExprList args = true →
      evalIntExprList fnEnv td₁ env st₁ args =
        (evalIntExprList fnEnv td₂ env st₂ args).map (fun (ns, _) => (ns, st₁))
  | [], _ => by simp [evalIntExprList, Except.map]
  | a :: rest, hp => by
    simp only [isPureExprList, Bool.and_eq_true] at hp
    simp only [evalIntExprList, bind, Except.bind]
    rw [evalExpr_of_isPure fnEnv td₁ td₂ env st₁ st₂ a hp.1]
    cases evalExpr fnEnv td₂ env st₂ a with
    | error err => rfl
    | ok p =>
      rcases p with ⟨v, st₂'⟩
      simp only [Except.map]
      cases v with
      | int n =>
        rw [evalIntExprList_of_isPure fnEnv td₁ td₂ env st₁ st₂' rest hp.2]
        cases evalIntExprList fnEnv td₂ env st₂' rest <;> rfl
      | _ => rfl

theorem evalOptIntExprList_of_isPure (fnEnv : PureExprEnv) (td₁ td₂ : TaskId → Bool)
    (env : Env) (st₁ st₂ : RuntimeState) :
    ∀ args : List (Option Expr), isPureExprOptList args = true →
      evalOptIntExprList fnEnv td₁ env st₁ args =
        (evalOptIntExprList fnEnv td₂ env st₂ args).map (fun (ns, _) => (ns, st₁))
  | [], _ => by simp [evalOptIntExprList, Except.map]
  | none :: rest, hp => by
    simp only [evalOptIntExprList, bind, Except.bind]
    rw [evalOptIntExprList_of_isPure fnEnv td₁ td₂ env st₁ st₂ rest hp]
    cases evalOptIntExprList fnEnv td₂ env st₂ rest <;> rfl
  | some a :: rest, hp => by
    simp only [isPureExprOptList, Bool.and_eq_true] at hp
    simp only [evalOptIntExprList, bind, Except.bind]
    rw [evalExpr_of_isPure fnEnv td₁ td₂ env st₁ st₂ a hp.1]
    cases evalExpr fnEnv td₂ env st₂ a with
    | error err => rfl
    | ok p =>
      rcases p with ⟨v, st₂'⟩
      simp only [Except.map]
      cases v with
      | int n =>
        rw [evalOptIntExprList_of_isPure fnEnv td₁ td₂ env st₁ st₂' rest hp.2]
        cases evalOptIntExprList fnEnv td₂ env st₂' rest <;> rfl
      | _ => rfl

theorem evalShortCircuit_of_isPure (fnEnv : PureExprEnv) (td₁ td₂ : TaskId → Bool)
    (env : Env) (st₁ st₂ : RuntimeState) (isAnd : Bool) :
    ∀ args : List (Option Expr), isPureExprOptList args = true →
      evalShortCircuit fnEnv td₁ env st₁ isAnd args =
        (evalShortCircuit fnEnv td₂ env st₂ isAnd args).map (fun (v, _) => (v, st₁))
  | [], _ => by simp [evalShortCircuit, Except.map]
  | none :: _, _ => by simp [evalShortCircuit, Except.map]
  | some a :: rest, hp => by
    simp only [isPureExprOptList, Bool.and_eq_true] at hp
    simp only [evalShortCircuit, bind, Except.bind]
    rw [evalExpr_of_isPure fnEnv td₁ td₂ env st₁ st₂ a hp.1]
    cases evalExpr fnEnv td₂ env st₂ a with
    | error err => rfl
    | ok p =>
      rcases p with ⟨v, st₂'⟩
      simp only [Except.map]
      split
      · rfl
      · split
        · rfl
        · exact evalShortCircuit_of_isPure fnEnv td₁ td₂ env st₁ st₂' isAnd rest hp.2

end

/-- Bridge from `evalPureExpr` to `evalExpr` for pure expressions: evaluating `e` in any
    runtime state `st` returns the pure value and leaves `st` untouched. -/
theorem evalExpr_eq_evalPureExpr {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {env : Env} {st : RuntimeState} {e : Expr} (hp : isPureExpr e = true) :
    evalExpr fnEnv td env st e = (evalPureExpr fnEnv env e).map (·, st) := by
  unfold evalPureExpr
  rw [evalExpr_of_isPure fnEnv td (fun _ => false) env st {} e hp]
  cases evalExpr fnEnv (fun _ => false) env {} e <;> rfl

/-- Bridge from `evalPureInt` to `evalIntExpr` on `.ok` results for pure expressions. -/
theorem evalIntExpr_ok_iff_evalPureInt_ok {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {env : Env} {st st' : RuntimeState} {e : Expr} {n : Int} (hp : isPureExpr e = true) :
    evalIntExpr fnEnv td env st e = .ok (n, st') ↔
      evalPureInt fnEnv env e = .ok n ∧ st' = st := by
  unfold evalIntExpr evalPureInt
  rw [evalExpr_eq_evalPureExpr hp]
  cases evalPureExpr fnEnv env e with
  | error err => simp [Except.map, bind, Except.bind]
  | ok v =>
    cases v <;> simp [Except.map, bind, Except.bind, eq_comm]

end Slinky.Builder
