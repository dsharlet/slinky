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
  | .var sym | .bufField sym _ => v == sym
  | .const _ | .constBuf _ => false
  | .letE lets body => exprMentionsVarLets v lets || exprMentionsVar v body
  | .binOp _ a b => exprMentionsVar v a || exprMentionsVar v b
  | .not a => exprMentionsVar v a
  | .select c t f => exprMentionsVar v c || exprMentionsVar v t || exprMentionsVar v f
  | .intrinsic _ args => exprMentionsVarOptList v args
  | .call _ args => exprMentionsVarList v args

def exprMentionsVarLets (v : Var) : List (Var × Expr) → Bool
  | [] => false | (_, e) :: rest => exprMentionsVar v e || exprMentionsVarLets v rest

def exprMentionsVarOptList (v : Var) : List (Option Expr) → Bool
  | [] => false | none :: rest => exprMentionsVarOptList v rest
  | some e :: rest => exprMentionsVar v e || exprMentionsVarOptList v rest

def exprMentionsVarList (v : Var) : List Expr → Bool
  | [] => false | e :: rest => exprMentionsVar v e || exprMentionsVarList v rest
end

mutual
def exprMaxVarId : Expr → Nat
  | .var sym | .bufField sym _ => sym.id
  | .const _ | .constBuf _ => 0
  | .letE lets body => max (exprMaxVarIdLets lets) (exprMaxVarId body)
  | .binOp _ a b => max (exprMaxVarId a) (exprMaxVarId b)
  | .not a => exprMaxVarId a
  | .select c t f => max (exprMaxVarId c) (max (exprMaxVarId t) (exprMaxVarId f))
  | .intrinsic _ args => exprMaxVarIdOptList args
  | .call _ args => exprMaxVarIdList args

def exprMaxVarIdLets : List (Var × Expr) → Nat
  | [] => 0 | (sym, e) :: rest => max sym.id (max (exprMaxVarId e) (exprMaxVarIdLets rest))

def exprMaxVarIdOptList : List (Option Expr) → Nat
  | [] => 0 | none :: rest => exprMaxVarIdOptList rest
  | some e :: rest => max (exprMaxVarId e) (exprMaxVarIdOptList rest)

def exprMaxVarIdList : List Expr → Nat
  | [] => 0 | e :: rest => max (exprMaxVarId e) (exprMaxVarIdList rest)
end

def optExprMaxVarId : Option Expr → Nat | none => 0 | some e => exprMaxVarId e
def intervalExprMaxVarId (iv : IntervalExpr) : Nat := max (optExprMaxVarId iv.min) (optExprMaxVarId iv.max)
def boxExprMaxVarId (box : BoxExpr) : Nat := box.foldl (fun acc iv => max acc (intervalExprMaxVarId iv)) 0
def dimExprMaxVarId (d : DimExpr) : Nat :=
  max (intervalExprMaxVarId d.bounds) (max (optExprMaxVarId d.stride) (optExprMaxVarId d.foldFactor))
def bufferExprMaxVarId (b : BufferExpr) : Nat :=
  max b.sym.id (max (exprMaxVarId b.elemSize) (b.dims.foldl (fun acc d => max acc (dimExprMaxVarId d)) 0))
def funcInputMaxVarId (inp : FuncInput) : Nat :=
  let sMax := inp.outputSlice.foldl (fun acc s? => max acc (optExprMaxVarId s?)) 0
  max inp.buffer.id (max (boxExprMaxVarId inp.bounds)
    (max (boxExprMaxVarId inp.inputCrop) (max (boxExprMaxVarId inp.outputCrop) sMax)))
def funcOutputMaxVarId (o : FuncOutput) : Nat := o.dims.foldl (fun acc v => max acc v.id) o.buffer.id
def funcMaxVarId (f : Func) : Nat :=
  let inMax := f.inputs.foldl (fun acc i => max acc (funcInputMaxVarId i)) 0
  let outMax := f.outputs.foldl (fun acc o => max acc (funcOutputMaxVarId o)) 0
  let kindMax := match f.kind with | .call _ scalars _ => exprMaxVarIdList scalars | .copy _ _ => 0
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
  max aMax (max iMax (max oMax (max bMax (max fMax (max (exprMaxVarIdLets spec.lets) (loopNestMaxVarId spec.loops))))))

/-! ### `exprMentionsVar` vs. `exprMaxVarId` -/

private theorem le_max_of_or {a b : Bool} {x y z : Nat} (h : (a || b) = true)
    (ha : a = true → z ≤ x) (hb : b = true → z ≤ y) : z ≤ max x y := by
  cases a <;> [exact Nat.le_trans (hb h) (Nat.le_max_right _ _); exact Nat.le_trans (ha rfl) (Nat.le_max_left _ _)]

mutual
theorem exprMentionsVar_le_maxVarId (v : Var) :
    ∀ e : Expr, exprMentionsVar v e = true → v.id ≤ exprMaxVarId e
  | .var _, h | .bufField _ _, h => by simp only [exprMentionsVar, beq_iff_eq] at h; subst h; exact Nat.le_refl _
  | .const _, h | .constBuf _, h => by simp only [exprMentionsVar, Bool.false_eq_true] at h
  | .letE l b, h => le_max_of_or h (exprMentionsVarLets_le_maxVarId v l) (exprMentionsVar_le_maxVarId v b)
  | .binOp _ a b, h => le_max_of_or h (exprMentionsVar_le_maxVarId v a) (exprMentionsVar_le_maxVarId v b)
  | .not a, h => exprMentionsVar_le_maxVarId v a h
  | .select c t f, h =>
    le_max_of_or (Bool.or_assoc .. ▸ h) (exprMentionsVar_le_maxVarId v c)
      (fun h => le_max_of_or h (exprMentionsVar_le_maxVarId v t) (exprMentionsVar_le_maxVarId v f))
  | .intrinsic _ args, h => exprMentionsVarOptList_le_maxVarId v args h
  | .call _ args, h => exprMentionsVarList_le_maxVarId v args h

theorem exprMentionsVarLets_le_maxVarId (v : Var) :
    ∀ lets : List (Var × Expr), exprMentionsVarLets v lets = true → v.id ≤ exprMaxVarIdLets lets
  | [], h => by simp only [exprMentionsVarLets, Bool.false_eq_true] at h
  | (_, e) :: rest, h =>
    Nat.le_trans (le_max_of_or h (exprMentionsVar_le_maxVarId v e) (exprMentionsVarLets_le_maxVarId v rest))
      (Nat.le_max_right _ _)

theorem exprMentionsVarOptList_le_maxVarId (v : Var) :
    ∀ args : List (Option Expr), exprMentionsVarOptList v args = true → v.id ≤ exprMaxVarIdOptList args
  | [], h => by simp only [exprMentionsVarOptList, Bool.false_eq_true] at h
  | none :: rest, h => exprMentionsVarOptList_le_maxVarId v rest h
  | some e :: rest, h => le_max_of_or h (exprMentionsVar_le_maxVarId v e) (exprMentionsVarOptList_le_maxVarId v rest)

theorem exprMentionsVarList_le_maxVarId (v : Var) :
    ∀ args : List Expr, exprMentionsVarList v args = true → v.id ≤ exprMaxVarIdList args
  | [], h => by simp only [exprMentionsVarList, Bool.false_eq_true] at h
  | e :: rest, h => le_max_of_or h (exprMentionsVar_le_maxVarId v e) (exprMentionsVarList_le_maxVarId v rest)
end

theorem exprMentionsVar_false_of_gt {v : Var} {e : Expr} (hgt : exprMaxVarId e < v.id) :
    exprMentionsVar v e = false := by
  cases hm : exprMentionsVar v e with | false => rfl | true => have := exprMentionsVar_le_maxVarId v e hm; omega

/-! ### Pure Expression Classification & State-Independence -/

/-- Whether an `Intrinsic` is side-effect-free and independent of `RuntimeState` and `taskDone`. -/
def isPureIntrinsic : Intrinsic → Bool
  | .abs | .andThen | .orElse | .bufferAt | .bufferSizeBytes | .validateBuffer => true
  | .free | .traceBegin | .traceEnd | .semaphoreInit | .semaphoreSignal | .semaphoreWait | .waitFor => false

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
  | [] => true | (_, e) :: rest => isPureExpr e && isPureExprLets rest

def isPureExprOptList : List (Option Expr) → Bool
  | [] => true | none :: rest => isPureExprOptList rest | some e :: rest => isPureExpr e && isPureExprOptList rest

def isPureExprList : List Expr → Bool
  | [] => true | e :: rest => isPureExpr e && isPureExprList rest
end

/-! ### Monadic Congruence Helpers -/

private theorem except_bind_congr {ε α β : Type} {x y : Except ε α} {f g : α → Except ε β}
    (hxy : x = y) (hfg : ∀ a, f a = g a) : (x >>= f) = (y >>= g) := by
  subst hxy; cases x with | error _ => rfl | ok a => exact hfg a

private theorem except_bind_map_st {ε α β σ : Type} {st₁ : σ}
    {x₁ x₂ : Except ε (α × σ)} {f₁ f₂ : α × σ → Except ε (β × σ)}
    (hx : x₁ = x₂.map (fun (a, _) => (a, st₁)))
    (hf : ∀ a s₂, f₁ (a, st₁) = (f₂ (a, s₂)).map (fun (b, _) => (b, st₁))) :
    (x₁ >>= f₁) = (x₂ >>= f₂).map (fun (b, _) => (b, st₁)) := by
  subst hx; cases x₂ with | error _ => rfl | ok p => exact hf p.1 p.2

private theorem env_set_agree {e₁ e₂ : Env} {sym : Var} {val : RuntimeVal} {v : Var}
    (h : e₁ v = e₂ v) : (e₁.set sym val) v = (e₂.set sym val) v := by
  by_cases hvs : v = sym
  · subst hvs; simp only [Env.set_same]
  · simp only [Env.set_ne _ _ hvs, h]

local macro "ag!" h:ident : term =>
  `((fun v hv => $h v (by simp only [exprMentionsVar, exprMentionsVarLets, exprMentionsVarOptList,
    exprMentionsVarList, Bool.or_eq_true, hv, or_true, true_or])))

/-! ### Environment Agreement Theorems -/

section AgreeOn

variable (fnEnv : PureExprEnv) (td : TaskId → Bool)

mutual
theorem evalExpr_agreeOn {e₁ e₂ : Env} (st : RuntimeState) :
    ∀ e : Expr, (∀ v, exprMentionsVar v e = true → e₁ v = e₂ v) →
      evalExpr fnEnv td e₁ st e = evalExpr fnEnv td e₂ st e
  | .var sym, hag => by simp only [evalExpr, hag sym (by simp only [exprMentionsVar, beq_self_eq_true])]
  | .bufField sym _, hag => by simp only [evalExpr, Env.lookupBuf, hag sym (by simp only [exprMentionsVar, beq_self_eq_true])]
  | .const _, _ | .constBuf _, _ => by simp only [evalExpr]
  | .letE lets body, hag => by
    simp only [evalExpr]
    exact evalLetExprBindings_agreeOn_aux st lets (ag! hag) (evalExpr fnEnv td · · body)
      fun _ _ st' h => evalExpr_agreeOn st' body fun v hv => h v (hag v (by simp only [exprMentionsVar, hv, Bool.or_true]))
  | .binOp _ a b, hag => by
    simp only [evalExpr]
    exact except_bind_congr (evalExpr_agreeOn st a (ag! hag)) fun ⟨_, st₁⟩ =>
      except_bind_congr (evalExpr_agreeOn st₁ b (ag! hag)) fun _ => rfl
  | .not a, hag => by simp only [evalExpr, evalExpr_agreeOn st a hag]
  | .select c t f, hag => by
    simp only [evalExpr]
    refine except_bind_congr (evalExpr_agreeOn st c (ag! hag)) fun ⟨_, st₁⟩ => ?_
    split <;> [exact evalExpr_agreeOn st₁ t (ag! hag); exact evalExpr_agreeOn st₁ f (ag! hag)]
  | .call _ args, hag => by simp only [evalExpr, evalIntExprList_agreeOn st args hag]
  | .intrinsic fn args, hag => by
    cases fn
    case andThen | orElse => simp only [evalExpr]; exact evalShortCircuit_agreeOn st _ args hag
    case semaphoreSignal | semaphoreWait => simp only [evalExpr, evalSemPairs_agreeOn st _ args hag]
    case waitFor =>
      have h := evalWaitForArgs_agreeOn st args hag
      cases args with | nil => simp only [evalExpr] | cons _ _ => simp only [evalExpr, h]
    case bufferAt =>
      rcases args with _ | ⟨_ | a, rest⟩ <;> try simp only [evalExpr]
      cases a <;> simp only [evalExpr]; rename_i sym
      simp only [Env.lookupBuf, hag sym (by simp only [exprMentionsVar, exprMentionsVarOptList, beq_self_eq_true, Bool.true_or]),
        evalOptIntExprList_agreeOn st rest (ag! hag)]
    case semaphoreInit =>
      rcases args with _ | ⟨_ | semE, _ | ⟨countE?, _ | _⟩⟩ <;> try (simp only [evalExpr]; done)
      simp only [evalExpr]
      refine except_bind_congr (evalExpr_agreeOn st semE (ag! hag)) fun ⟨_, st₁⟩ => ?_
      dsimp only; split <;> simp only [bind, Except.bind]
      cases countE? with | none => rfl | some ce => simp only [evalExpr_agreeOn st₁ ce (ag! hag)]
    case abs | traceBegin | traceEnd =>
      rcases args with _ | ⟨_ | a, _ | _⟩ <;> try (simp only [evalExpr]; done)
      simp only [evalExpr, evalExpr_agreeOn st a (ag! hag)]
    all_goals
      rcases args with _ | ⟨_ | a, _ | _⟩ <;> try simp only [evalExpr]
      cases a <;> simp only [evalExpr]; rename_i sym
      simp only [Env.lookupBuf, hag sym (by simp only [exprMentionsVar, exprMentionsVarOptList, beq_self_eq_true, Bool.true_or])]

private theorem evalLetExprBindings_agreeOn_aux {e₁ e₂ : Env} (st : RuntimeState) :
    ∀ lets : List (Var × Expr), (∀ v, exprMentionsVarLets v lets = true → e₁ v = e₂ v) →
      ∀ {α} (k : Env → RuntimeState → Except EvalError α),
        (∀ env₁ env₂ st', (∀ v, e₁ v = e₂ v → env₁ v = env₂ v) → k env₁ st' = k env₂ st') →
        (evalLetExprBindings fnEnv td e₁ st lets >>= fun p => k p.1 p.2) =
        (evalLetExprBindings fnEnv td e₂ st lets >>= fun p => k p.1 p.2)
  | [], _, _, _, hk => by simp only [evalLetExprBindings, bind, Except.bind]; exact hk _ _ _ fun _ h => h
  | (_, rhs) :: rest, hlets, _, k, hk => by
    simp only [evalLetExprBindings, bind_assoc]
    exact except_bind_congr (evalExpr_agreeOn st rhs (ag! hlets)) fun ⟨_, st₁⟩ =>
      evalLetExprBindings_agreeOn_aux st₁ rest
        (fun v hv => env_set_agree (hlets v (by simp only [exprMentionsVarLets, hv, Bool.or_true])))
        k fun _ _ st' h => hk _ _ st' fun v hv => h v (env_set_agree hv)

theorem evalIntExprList_agreeOn {e₁ e₂ : Env} (st : RuntimeState) :
    ∀ args : List Expr, (∀ v, exprMentionsVarList v args = true → e₁ v = e₂ v) →
      evalIntExprList fnEnv td e₁ st args = evalIntExprList fnEnv td e₂ st args
  | [], _ => by simp only [evalIntExprList]
  | a :: rest, hag => by
    simp only [evalIntExprList]
    refine except_bind_congr (evalExpr_agreeOn st a (ag! hag)) fun ⟨v, st₁⟩ => ?_
    cases v with | int _ => simp only [evalIntExprList_agreeOn st₁ rest (ag! hag)] | _ => rfl

theorem evalOptIntExprList_agreeOn {e₁ e₂ : Env} (st : RuntimeState) :
    ∀ args : List (Option Expr), (∀ v, exprMentionsVarOptList v args = true → e₁ v = e₂ v) →
      evalOptIntExprList fnEnv td e₁ st args = evalOptIntExprList fnEnv td e₂ st args
  | [], _ => by simp only [evalOptIntExprList]
  | none :: rest, hag => by simp only [evalOptIntExprList, evalOptIntExprList_agreeOn st rest hag]
  | some a :: rest, hag => by
    simp only [evalOptIntExprList]
    refine except_bind_congr (evalExpr_agreeOn st a (ag! hag)) fun ⟨v, st₁⟩ => ?_
    cases v with | int _ => simp only [evalOptIntExprList_agreeOn st₁ rest (ag! hag)] | _ => rfl

theorem evalShortCircuit_agreeOn {e₁ e₂ : Env} (st : RuntimeState) (isAnd : Bool) :
    ∀ args : List (Option Expr), (∀ v, exprMentionsVarOptList v args = true → e₁ v = e₂ v) →
      evalShortCircuit fnEnv td e₁ st isAnd args = evalShortCircuit fnEnv td e₂ st isAnd args
  | [], _ | none :: _, _ => by simp only [evalShortCircuit]
  | some a :: rest, hag => by
    simp only [evalShortCircuit]
    refine except_bind_congr (evalExpr_agreeOn st a (ag! hag)) fun ⟨_, st₁⟩ => ?_
    split <;> [rfl; (split <;> [rfl; exact evalShortCircuit_agreeOn st₁ isAnd rest (ag! hag)])]

theorem evalSemPairs_agreeOn {e₁ e₂ : Env} (st : RuntimeState) (fn : Intrinsic) :
    ∀ args : List (Option Expr), (∀ v, exprMentionsVarOptList v args = true → e₁ v = e₂ v) →
      evalSemPairs fnEnv td e₁ st fn args = evalSemPairs fnEnv td e₂ st fn args
  | [], _ | none :: _, _ | [some _], _ => by simp only [evalSemPairs]
  | some semE :: countE? :: tail, hag => by
    simp only [evalSemPairs]
    refine except_bind_congr (evalExpr_agreeOn st semE (ag! hag)) fun ⟨_, st₁⟩ => ?_
    dsimp only; split <;> simp only [bind, Except.bind]
    cases countE? with
    | none => simp only [evalSemPairs_agreeOn st₁ fn tail (ag! hag)]
    | some ce =>
      refine except_bind_congr (evalExpr_agreeOn st₁ ce (ag! hag)) fun ⟨_, st₂⟩ => ?_
      dsimp only; split <;> first | rfl | simp only [evalSemPairs_agreeOn st₂ fn tail (ag! hag)]

theorem evalWaitForArgs_agreeOn {e₁ e₂ : Env} (st : RuntimeState) :
    ∀ args : List (Option Expr), (∀ v, exprMentionsVarOptList v args = true → e₁ v = e₂ v) →
      evalWaitForArgs fnEnv td e₁ st args = evalWaitForArgs fnEnv td e₂ st args
  | [], _ | none :: _, _ => by simp only [evalWaitForArgs]
  | some a :: rest, hag => by
    simp only [evalWaitForArgs]
    refine except_bind_congr (evalExpr_agreeOn st a (ag! hag)) fun ⟨_, st₁⟩ => ?_
    dsimp only; split <;> first | rfl | simp only [evalWaitForArgs_agreeOn st₁ rest (ag! hag)]
end

theorem evalLetExprBindings_agreeOn {e₁ e₂ : Env} (st : RuntimeState) :
    ∀ (lets : List (Var × Expr)) (body : Expr),
      (∀ v, exprMentionsVarLets v lets = true → e₁ v = e₂ v) →
      (∀ v, exprMentionsVar v body = true → e₁ v = e₂ v) →
      (do let (env', st') ← evalLetExprBindings fnEnv td e₁ st lets; evalExpr fnEnv td env' st' body) =
      (do let (env', st') ← evalLetExprBindings fnEnv td e₂ st lets; evalExpr fnEnv td env' st' body) :=
  fun lets body hlets hbody =>
    evalLetExprBindings_agreeOn_aux fnEnv td st lets hlets (evalExpr fnEnv td · · body)
      fun _ _ st' h => evalExpr_agreeOn fnEnv td st' body fun v hv => h v (hbody v hv)

theorem evalPureExpr_agreeOn {e₁ e₂ : Env} (e : Expr) (hag : ∀ v, exprMentionsVar v e = true → e₁ v = e₂ v) :
    evalPureExpr fnEnv e₁ e = evalPureExpr fnEnv e₂ e := by
  simp only [evalPureExpr, evalExpr_agreeOn fnEnv (fun _ => false) {} e hag]

theorem evalPureInt_agreeOn {e₁ e₂ : Env} (e : Expr) (hag : ∀ v, exprMentionsVar v e = true → e₁ v = e₂ v) :
    evalPureInt fnEnv e₁ e = evalPureInt fnEnv e₂ e := by
  simp only [evalPureInt, evalPureExpr_agreeOn fnEnv e hag]

theorem evalExpr_set_nonmention (env : Env) (st : RuntimeState) {v : Var} (val : RuntimeVal)
    {e : Expr} (hnm : exprMentionsVar v e = false) :
    evalExpr fnEnv td (env.set v val) st e = evalExpr fnEnv td env st e :=
  evalExpr_agreeOn fnEnv td st e fun _ hw => Env.set_ne env val fun h => by subst h; simp only [hw, Bool.true_eq_false] at hnm

theorem evalPureInt_set_nonmention (env : Env) {v : Var} (val : RuntimeVal)
    {e : Expr} (hnm : exprMentionsVar v e = false) :
    evalPureInt fnEnv (env.set v val) e = evalPureInt fnEnv env e := by
  simp only [evalPureInt, evalPureExpr, evalExpr_set_nonmention fnEnv (fun _ => false) env {} val hnm]

end AgreeOn

/-! ### Pure Expression State-Independence (`evalPureExpr` ↔ `evalExpr`) -/

section IsPure

variable (fnEnv : PureExprEnv) (td₁ td₂ : TaskId → Bool)

mutual
theorem evalExpr_of_isPure (env : Env) (st₁ st₂ : RuntimeState) :
    ∀ e : Expr, isPureExpr e = true →
      evalExpr fnEnv td₁ env st₁ e = (evalExpr fnEnv td₂ env st₂ e).map (fun (v, _) => (v, st₁))
  | .var sym, _ => by simp only [evalExpr]; cases env sym <;> rfl
  | .bufField sym _, _ => by simp only [evalExpr]; cases env.lookupBuf sym <;> rfl
  | .const _, _ | .constBuf _, _ => by simp only [evalExpr, Except.map]
  | .letE lets body, hp => by
    simp only [isPureExpr, Bool.and_eq_true] at hp; simp only [evalExpr]
    exact except_bind_map_st (evalLetExprBindings_of_isPure env st₁ st₂ lets hp.1)
      fun env' st₂' => evalExpr_of_isPure env' st₁ st₂' body hp.2
  | .binOp op a b, hp => by
    simp only [isPureExpr, Bool.and_eq_true] at hp; simp only [evalExpr]
    exact except_bind_map_st (evalExpr_of_isPure env st₁ st₂ a hp.1) fun va sta =>
      except_bind_map_st (evalExpr_of_isPure env st₁ sta b hp.2) fun vb _ => by cases evalBinOp op va vb <;> rfl
  | .not a, hp => by
    simp only [evalExpr]; exact except_bind_map_st (evalExpr_of_isPure env st₁ st₂ a hp) fun _ _ => rfl
  | .select c t f, hp => by
    simp only [isPureExpr, Bool.and_eq_true] at hp; simp only [evalExpr]
    refine except_bind_map_st (evalExpr_of_isPure env st₁ st₂ c hp.1.1) fun _ stc => ?_
    split <;> [exact evalExpr_of_isPure env st₁ stc t hp.1.2; exact evalExpr_of_isPure env st₁ stc f hp.2]
  | .call fnId args, hp => by
    simp only [evalExpr]
    exact except_bind_map_st (evalIntExprList_of_isPure env st₁ st₂ args hp) fun vals _ => by cases fnEnv fnId vals <;> rfl
  | .intrinsic fn args, hp => by
    cases fn <;> simp only [isPureExpr, isPureIntrinsic, Bool.false_and, Bool.false_eq_true, Bool.true_and] at hp
    case andThen | orElse => simp only [evalExpr]; exact evalShortCircuit_of_isPure env st₁ st₂ _ args hp
    case abs =>
      rcases args with _ | ⟨_ | a, _ | _⟩ <;> try (simp only [evalExpr, Except.map]; done)
      simp only [isPureExprOptList, Bool.and_true] at hp; simp only [evalExpr]
      exact except_bind_map_st (evalExpr_of_isPure env st₁ st₂ a hp) fun v _ => by cases v <;> rfl
    case bufferAt =>
      rcases args with _ | ⟨_ | a, rest⟩ <;> simp only [evalExpr, Except.map]
      cases a <;> simp only [evalExpr]; simp only [isPureExprOptList, isPureExpr, Bool.true_and] at hp
      cases env.lookupBuf _ with | none => rfl | some _ => exact except_bind_map_st (evalOptIntExprList_of_isPure env st₁ st₂ rest hp) fun _ _ => rfl
    all_goals
      rcases args with _ | ⟨_ | a, _ | _⟩ <;> simp only [evalExpr, Except.map]
      cases a <;> simp only [evalExpr]; cases env.lookupBuf _ <;> rfl

theorem evalLetExprBindings_of_isPure (env : Env) (st₁ st₂ : RuntimeState) :
    ∀ lets : List (Var × Expr), isPureExprLets lets = true →
      evalLetExprBindings fnEnv td₁ env st₁ lets =
        (evalLetExprBindings fnEnv td₂ env st₂ lets).map (fun (e', _) => (e', st₁))
  | [], _ => by simp only [evalLetExprBindings, Except.map]
  | (sym, rhs) :: rest, hp => by
    simp only [isPureExprLets, Bool.and_eq_true] at hp; simp only [evalLetExprBindings]
    exact except_bind_map_st (evalExpr_of_isPure env st₁ st₂ rhs hp.1) fun val st₂' =>
      evalLetExprBindings_of_isPure (env.set sym val) st₁ st₂' rest hp.2

theorem evalIntExprList_of_isPure (env : Env) (st₁ st₂ : RuntimeState) :
    ∀ args : List Expr, isPureExprList args = true →
      evalIntExprList fnEnv td₁ env st₁ args =
        (evalIntExprList fnEnv td₂ env st₂ args).map (fun (ns, _) => (ns, st₁))
  | [], _ => by simp only [evalIntExprList, Except.map]
  | a :: rest, hp => by
    simp only [isPureExprList, Bool.and_eq_true] at hp; simp only [evalIntExprList]
    refine except_bind_map_st (evalExpr_of_isPure env st₁ st₂ a hp.1) fun v st₂' => ?_
    cases v with | int _ => exact except_bind_map_st (evalIntExprList_of_isPure env st₁ st₂' rest hp.2) fun _ _ => rfl | _ => rfl

theorem evalOptIntExprList_of_isPure (env : Env) (st₁ st₂ : RuntimeState) :
    ∀ args : List (Option Expr), isPureExprOptList args = true →
      evalOptIntExprList fnEnv td₁ env st₁ args =
        (evalOptIntExprList fnEnv td₂ env st₂ args).map (fun (ns, _) => (ns, st₁))
  | [], _ => by simp only [evalOptIntExprList, Except.map]
  | none :: rest, hp => by
    simp only [evalOptIntExprList]
    exact except_bind_map_st (evalOptIntExprList_of_isPure env st₁ st₂ rest hp) fun _ _ => rfl
  | some a :: rest, hp => by
    simp only [isPureExprOptList, Bool.and_eq_true] at hp; simp only [evalOptIntExprList]
    refine except_bind_map_st (evalExpr_of_isPure env st₁ st₂ a hp.1) fun v st₂' => ?_
    cases v with | int _ => exact except_bind_map_st (evalOptIntExprList_of_isPure env st₁ st₂' rest hp.2) fun _ _ => rfl | _ => rfl

theorem evalShortCircuit_of_isPure (env : Env) (st₁ st₂ : RuntimeState) (isAnd : Bool) :
    ∀ args : List (Option Expr), isPureExprOptList args = true →
      evalShortCircuit fnEnv td₁ env st₁ isAnd args =
        (evalShortCircuit fnEnv td₂ env st₂ isAnd args).map (fun (v, _) => (v, st₁))
  | [], _ | none :: _, _ => by simp only [evalShortCircuit, Except.map]
  | some a :: rest, hp => by
    simp only [isPureExprOptList, Bool.and_eq_true] at hp; simp only [evalShortCircuit]
    refine except_bind_map_st (evalExpr_of_isPure env st₁ st₂ a hp.1) fun _ st₂' => ?_
    split <;> [rfl; (split <;> [rfl; exact evalShortCircuit_of_isPure env st₁ st₂' isAnd rest hp.2])]
end

end IsPure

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
    evalIntExpr fnEnv td env st e = .ok (n, st') ↔ evalPureInt fnEnv env e = .ok n ∧ st' = st := by
  simp only [evalIntExpr, evalPureInt, evalExpr_eq_evalPureExpr hp]
  cases evalPureExpr fnEnv env e with
  | error _ => simp only [Except.map, bind, Except.bind, reduceCtorEq, false_and]
  | ok v => cases v <;> simp only [Except.map, bind, Except.bind, reduceCtorEq, false_and,
      Except.ok.injEq, Prod.mk.injEq, eq_comm]

end Slinky.Builder
