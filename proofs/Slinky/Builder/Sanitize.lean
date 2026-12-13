/-
External buffer metadata sanitization (`sanitize_user_exprs` in `slinky/builder/pipeline.cc`).

Lifts every reference to external buffer metadata (`bufField`, `bufferAt`, `bufferSizeBytes`,
`validateBuffer`) in user expressions into fresh root `let` bindings strictly above
`specMaxVarId`, so subsequent `crop_dim` / `crop_buffer` / `slice_buffer` statements inside
loops can never alter the meaning of user bounds, steps, elemSizes, or scalar arguments.
-/

module

public import Slinky.Builder.Fresh
public import Slinky.Correctness

@[expose] public section

namespace Slinky.Builder

/-- Stateful sanitizer lifting external buffer metadata queries to fresh root variables. -/
structure Sanitizer where
  externalSyms : List Var
  initVarId    : Nat
  nextVarId    : Nat
  /-- Accumulated `(freshVar, sanitizedOrigExpr)` bindings in creation order. -/
  replacements : List (Var × Expr) := []
  deriving Repr

namespace Sanitizer

def init (externalSyms : List Var) (startVarId : Nat) : Sanitizer :=
  { externalSyms := externalSyms
    initVarId := startVarId
    nextVarId := startVarId
    replacements := [] }

/-- Allocate a fresh variable `⟨san.nextVarId⟩` bound to `rhs`. -/
def addReplacement (san : Sanitizer) (rhs : Expr) : Var × Sanitizer :=
  let gv : Var := ⟨san.nextVarId⟩
  (gv, { san with
    nextVarId := san.nextVarId + 1
    replacements := san.replacements ++ [(gv, rhs)] })

/-- Emit a `letStmt` binding all lifted external metadata replacements around `body`. -/
def defineReplacements (san : Sanitizer) (body : Stmt) : Stmt :=
  if san.replacements.isEmpty then body
  else .letStmt san.replacements body false false none

/-- Structural invariant on `Sanitizer`. -/
structure WellFormed (san : Sanitizer) : Prop where
  init_le : san.initVarId ≤ san.nextVarId
  ext_lt  : ∀ x ∈ san.externalSyms, x.id < san.initVarId
  repl_bounds : ∀ p ∈ san.replacements,
    san.initVarId ≤ p.1.id ∧ p.1.id < san.nextVarId ∧
    isPureExpr p.2 = true ∧
    ∀ v, exprMentionsVar v p.2 = true → v.id < p.1.id
  repl_sorted : (san.replacements.map (fun p => p.1.id)).Pairwise (· < ·)

theorem init_wellFormed {ext : List Var} {startId : Nat}
    (hext : ∀ x ∈ ext, x.id < startId) :
    (Sanitizer.init ext startId).WellFormed :=
  ⟨Nat.le_refl _, hext, by simp [init], by simp [init]⟩

theorem addReplacement_wellFormed {san : Sanitizer} (hwf : san.WellFormed)
    {rhs : Expr} (hp : isPureExpr rhs = true)
    (hvars : ∀ v, exprMentionsVar v rhs = true → v.id < san.nextVarId) :
    (san.addReplacement rhs).2.WellFormed := by
  have hInitLe := hwf.init_le
  refine ⟨by simp [addReplacement]; omega, hwf.ext_lt, ?_, ?_⟩
  · intro p hpMem
    simp only [addReplacement, List.mem_append, List.mem_singleton] at hpMem
    rcases hpMem with hold | rfl
    · obtain ⟨h1, h2, h3, h4⟩ := hwf.repl_bounds p hold
      exact ⟨h1, by simp [addReplacement]; omega, h3, h4⟩
    · exact ⟨hInitLe, by simp [addReplacement], hp, hvars⟩
  · simp only [addReplacement, List.map_append, List.map_cons, List.map_nil]
    rw [List.pairwise_append]
    refine ⟨hwf.repl_sorted, List.pairwise_singleton _ _, ?_⟩
    intro a ha b hb
    simp only [List.mem_singleton] at hb
    subst hb
    simp only [List.mem_map] at ha
    rcases ha with ⟨p, hpMem, rfl⟩
    exact (hwf.repl_bounds p hpMem).2.1

/-- Extension order on `Sanitizer`: `san'` preserves `externalSyms` and `initVarId`,
    advances `nextVarId`, and keeps all replacements from `san`. -/
structure Extends (san san' : Sanitizer) : Prop where
  ext_eq   : san'.externalSyms = san.externalSyms
  init_eq  : san'.initVarId = san.initVarId
  next_le  : san.nextVarId ≤ san'.nextVarId
  repl_sub : ∀ p ∈ san.replacements, p ∈ san'.replacements

theorem Extends.refl (san : Sanitizer) : san.Extends san :=
  ⟨rfl, rfl, Nat.le_refl _, fun _ h => h⟩

theorem Extends.trans {s₁ s₂ s₃ : Sanitizer}
    (h12 : s₁.Extends s₂) (h23 : s₂.Extends s₃) : s₁.Extends s₃ :=
  ⟨h23.ext_eq.trans h12.ext_eq, h23.init_eq.trans h12.init_eq,
   Nat.le_trans h12.next_le h23.next_le,
   fun p hp => h23.repl_sub p (h12.repl_sub p hp)⟩

theorem addReplacement_extends (san : Sanitizer) (rhs : Expr) :
    san.Extends (san.addReplacement rhs).2 :=
  ⟨rfl, rfl, Nat.le_succ _, fun _ hp => List.mem_append_left _ hp⟩

end Sanitizer

/-- Whether any variable in `locals` occurs in an optional-expression list. -/
def optListMentionsAny (locals : List Var) (args : List (Option Expr)) : Bool :=
  locals.any fun v => exprMentionsVarOptList v args

mutual

/-- Sanitize a pure user `Expr` under locally bound variables `locals` (such as `letE` binders
    or `FuncOutput.dims`), lifting external buffer metadata queries to fresh root variables. -/
def sanitizeExpr (san : Sanitizer) (locals : List Var) :
    Expr → Except BuildError (Expr × Sanitizer)
  | .var sym =>
    if sym ∈ san.externalSyms then
      .error (.invalidGraph "bare external buffer variable in scalar user expression")
    else
      .ok (.var sym, san)
  | .bufField sym field =>
    if sym ∈ san.externalSyms then
      let (gv, san') := san.addReplacement (.bufField sym field)
      .ok (.var gv, san')
    else
      .error (.invalidGraph "internal buffer metadata reference in user expression")
  | .const val => .ok (.const val, san)
  | .constBuf cb => .ok (.constBuf cb, san)
  | .letE lets body => do
    let (lets', locals', san₁) ← sanitizeLets san locals lets
    let (body', san₂) ← sanitizeExpr san₁ locals' body
    .ok (.letE lets' body', san₂)
  | .binOp op a b => do
    let (a', san₁) ← sanitizeExpr san locals a
    let (b', san₂) ← sanitizeExpr san₁ locals b
    .ok (.binOp op a' b', san₂)
  | .not a => do
    let (a', san₁) ← sanitizeExpr san locals a
    .ok (.not a', san₁)
  | .select c t f => do
    let (c', san₁) ← sanitizeExpr san locals c
    let (t', san₂) ← sanitizeExpr san₁ locals t
    let (f', san₃) ← sanitizeExpr san₂ locals f
    .ok (.select c' t' f', san₃)
  | .call fnId args => do
    let (args', san₁) ← sanitizeExprList san locals args
    .ok (.call fnId args', san₁)
  | .intrinsic .bufferAt (some (.var sym) :: coordArgs) =>
    if sym ∈ san.externalSyms then
      if optListMentionsAny locals coordArgs then
        .error (.unsupportedFeature "buffer_at in user expression depends on local variable")
      else do
        let (coordArgs', san₁) ← sanitizeOptExprList san locals coordArgs
        let (gv, san₂) := san₁.addReplacement (.intrinsic .bufferAt (some (.var sym) :: coordArgs'))
        .ok (.var gv, san₂)
    else
      .error (.invalidGraph "internal buffer_at in user expression")
  | .intrinsic .bufferSizeBytes [some (.var sym)] =>
    if sym ∈ san.externalSyms then
      let (gv, san') := san.addReplacement (.intrinsic .bufferSizeBytes [some (.var sym)])
      .ok (.var gv, san')
    else
      .error (.invalidGraph "internal buffer_size_bytes in user expression")
  | .intrinsic .validateBuffer [some (.var sym)] =>
    if sym ∈ san.externalSyms then
      let (gv, san') := san.addReplacement (.intrinsic .validateBuffer [some (.var sym)])
      .ok (.var gv, san')
    else
      .error (.invalidGraph "internal validate_buffer in user expression")
  | .intrinsic .bufferAt _ =>
    .error (.invalidGraph "malformed buffer_at in user expression")
  | .intrinsic .bufferSizeBytes _ =>
    .error (.invalidGraph "malformed buffer_size_bytes in user expression")
  | .intrinsic .validateBuffer _ =>
    .error (.invalidGraph "malformed validate_buffer in user expression")
  | .intrinsic fn args =>
    if isPureIntrinsic fn then do
      let (args', san₁) ← sanitizeOptExprList san locals args
      .ok (.intrinsic fn args', san₁)
    else
      .error (.invalidGraph "side-effecting intrinsic in user expression")

def sanitizeLets (san : Sanitizer) (locals : List Var) :
    List (Var × Expr) → Except BuildError (List (Var × Expr) × List Var × Sanitizer)
  | [] => .ok ([], locals, san)
  | (v, e) :: rest =>
    if v ∈ san.externalSyms then
      .error (.invalidGraph "let expression shadows external buffer symbol")
    else if v.id ≥ san.initVarId then
      .error (.invalidGraph "let expression binds variable outside user variable range")
    else do
      let (e', san₁) ← sanitizeExpr san locals e
      let (rest', locals', san₂) ← sanitizeLets san₁ (v :: locals) rest
      .ok ((v, e') :: rest', locals', san₂)

def sanitizeOptExprList (san : Sanitizer) (locals : List Var) :
    List (Option Expr) → Except BuildError (List (Option Expr) × Sanitizer)
  | [] => .ok ([], san)
  | none :: rest => do
    let (rest', san₁) ← sanitizeOptExprList san locals rest
    .ok (none :: rest', san₁)
  | some e :: rest => do
    let (e', san₁) ← sanitizeExpr san locals e
    let (rest', san₂) ← sanitizeOptExprList san₁ locals rest
    .ok (some e' :: rest', san₂)

def sanitizeExprList (san : Sanitizer) (locals : List Var) :
    List Expr → Except BuildError (List Expr × Sanitizer)
  | [] => .ok ([], san)
  | e :: rest => do
    let (e', san₁) ← sanitizeExpr san locals e
    let (rest', san₂) ← sanitizeExprList san₁ locals rest
    .ok (e' :: rest', san₂)

end

def sanitizeOptExpr (san : Sanitizer) (locals : List Var) :
    Option Expr → Except BuildError (Option Expr × Sanitizer)
  | none => .ok (none, san)
  | some e => do
    let (e', san') ← sanitizeExpr san locals e
    .ok (some e', san')

def sanitizeInterval (san : Sanitizer) (locals : List Var) (iv : IntervalExpr) :
    Except BuildError (IntervalExpr × Sanitizer) := do
  let (lo?, san₁) ← sanitizeOptExpr san locals iv.min
  let (hi?, san₂) ← sanitizeOptExpr san₁ locals iv.max
  .ok (⟨lo?, hi?⟩, san₂)

def sanitizeBox (san : Sanitizer) (locals : List Var) :
    BoxExpr → Except BuildError (BoxExpr × Sanitizer)
  | [] => .ok ([], san)
  | iv :: rest => do
    let (iv', san₁) ← sanitizeInterval san locals iv
    let (rest', san₂) ← sanitizeBox san₁ locals rest
    .ok (iv' :: rest', san₂)

/-! ### Helper Lemmas on `evalLetExprBindings` -/

theorem evalLetExprBindings_append (fnEnv : PureExprEnv) (td : TaskId → Bool)
    (env : Env) (st : RuntimeState) (l₁ l₂ : List (Var × Expr)) :
    evalLetExprBindings fnEnv td env st (l₁ ++ l₂) =
      (do
        let (env₁, st₁) ← evalLetExprBindings fnEnv td env st l₁
        evalLetExprBindings fnEnv td env₁ st₁ l₂) := by
  induction l₁ generalizing env st with
  | nil => simp [evalLetExprBindings, bind, Except.bind]
  | cons hd rest ih =>
    rcases hd with ⟨v, e⟩
    simp only [List.cons_append, evalLetExprBindings, bind, Except.bind]
    cases evalExpr fnEnv td env st e with
    | error err => rfl
    | ok p =>
      rcases p with ⟨val, st₁⟩
      exact ih (env.set v val) st₁

theorem evalLetExprBindings_preserves_not_mem (fnEnv : PureExprEnv) (td : TaskId → Bool)
    {env env' : Env} {st st' : RuntimeState} {lets : List (Var × Expr)}
    (h : evalLetExprBindings fnEnv td env st lets = .ok (env', st'))
    {v : Var} (hnot : ∀ p ∈ lets, p.1 ≠ v) :
    env' v = env v := by
  induction lets generalizing env st with
  | nil =>
    simp only [evalLetExprBindings, Except.ok.injEq, Prod.mk.injEq] at h
    rw [← h.1]
  | cons hd rest ih =>
    rcases hd with ⟨x, e⟩
    simp only [evalLetExprBindings, bind, Except.bind] at h
    cases he : evalExpr fnEnv td env st e with
    | error err => simp [he] at h
    | ok p =>
      rcases p with ⟨val, st₁⟩
      simp only [he] at h
      have hne : v ≠ x := Ne.symm (hnot (x, e) List.mem_cons_self)
      have hrest := ih h (fun q hq => hnot q (List.mem_cons_of_mem _ hq))
      rw [hrest, Env.set_ne env val hne]

/-- If `san.WellFormed` and `evalLetExprBindings` succeeds on `san.replacements` yielding `sanEnv`,
    then `st' = st`, `sanEnv` agrees with `rootEnv` on all `< initVarId`, and every replacement
    LHS holds its exact `evalPureExpr` in `sanEnv`. -/
theorem evalSanitizerReplacements_props {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {san : Sanitizer} (hwf : san.WellFormed)
    {rootEnv sanEnv : Env} {st st' : RuntimeState}
    (hEval : evalLetExprBindings fnEnv td rootEnv st san.replacements = .ok (sanEnv, st')) :
    st' = st ∧
    (∀ v : Var, v.id < san.initVarId → sanEnv v = rootEnv v) ∧
    (∀ p ∈ san.replacements, ∃ val, sanEnv p.1 = some val ∧ evalPureExpr fnEnv sanEnv p.2 = .ok val) := by
  have hPureAll : isPureExprLets san.replacements = true := by
    suffices ∀ l : List (Var × Expr), (∀ p ∈ l, isPureExpr p.2 = true) → isPureExprLets l = true from
      this san.replacements (fun p hp => (hwf.repl_bounds p hp).2.2.1)
    intro l hl
    induction l with
    | nil => rfl
    | cons hd rest ih =>
      simp only [isPureExprLets, Bool.and_eq_true]
      exact ⟨hl hd List.mem_cons_self, ih (fun q hq => hl q (List.mem_cons_of_mem _ hq))⟩
  have hStEq : st' = st := by
    have hPure := evalLetExprBindings_of_isPure fnEnv td (fun _ => false) rootEnv st {} san.replacements hPureAll
    rw [hPure] at hEval
    cases h0 : evalLetExprBindings fnEnv (fun _ => false) rootEnv {} san.replacements with
    | error err => simp [h0, Except.map] at hEval
    | ok p =>
      simp [h0, Except.map] at hEval
      exact hEval.2.symm
  refine ⟨hStEq, ?_, ?_⟩
  · intro v hv
    apply evalLetExprBindings_preserves_not_mem fnEnv td hEval
    intro p hp heq
    have hge := (hwf.repl_bounds p hp).1
    rw [heq] at hge; omega
  · intro p hpMem
    rcases p with ⟨pv, pe⟩
    obtain ⟨l₁, l₂, hsplit⟩ := List.append_of_mem hpMem
    have hEvalSplit := hEval
    rw [hsplit, evalLetExprBindings_append] at hEvalSplit
    simp only [bind, Except.bind] at hEvalSplit
    cases h1 : evalLetExprBindings fnEnv td rootEnv st l₁ with
    | error err => simp [h1] at hEvalSplit
    | ok q₁ =>
      rcases q₁ with ⟨env₁, st₁⟩
      simp only [h1, evalLetExprBindings, bind, Except.bind] at hEvalSplit
      cases h2 : evalExpr fnEnv td env₁ st₁ pe with
      | error err => simp [h2] at hEvalSplit
      | ok q₂ =>
        rcases q₂ with ⟨val, st₂⟩
        simp only [h2] at hEvalSplit
        have hSorted := hwf.repl_sorted
        rw [hsplit, List.map_append, List.map_cons, List.pairwise_append] at hSorted
        have hPairP : ∀ b ∈ l₂.map (fun q => q.1.id), pv.id < b :=
          (List.pairwise_cons.mp hSorted.2.1).1
        have hNotL₂ : ∀ q ∈ l₂, q.1 ≠ pv := by
          intro q hq heq
          have hlt := hPairP q.1.id (List.mem_map.mpr ⟨q, hq, rfl⟩)
          rw [heq] at hlt; omega
        have hSanP : sanEnv pv = some val := by
          rw [evalLetExprBindings_preserves_not_mem fnEnv td hEvalSplit hNotL₂]
          simp
        refine ⟨val, hSanP, ?_⟩
        have hAgree : ∀ v, exprMentionsVar v pe = true → sanEnv v = env₁ v := by
          intro v hv
          have hvLt : v.id < pv.id := (hwf.repl_bounds (pv, pe) hpMem).2.2.2 v hv
          have hNotL₂' : ∀ q ∈ l₂, q.1 ≠ v := by
            intro q hq heq
            have hlt := hPairP q.1.id (List.mem_map.mpr ⟨q, hq, rfl⟩)
            rw [heq] at hlt; omega
          have hStep := evalLetExprBindings_preserves_not_mem fnEnv td hEvalSplit hNotL₂'
          have hNe : v ≠ pv := by intro heq; rw [heq] at hvLt; omega
          rw [hStep, Env.set_ne env₁ val hNe]
        have hPureP : isPureExpr pe = true := (hwf.repl_bounds (pv, pe) hpMem).2.2.1
        rw [evalExpr_eq_evalPureExpr hPureP] at h2
        rw [evalPureExpr_agreeOn fnEnv pe hAgree]
        cases hpe : evalPureExpr fnEnv env₁ pe with
        | error err => simp [hpe, Except.map] at h2
        | ok val' =>
          simp only [hpe, Except.map, Except.ok.injEq, Prod.mk.injEq] at h2
          rw [h2.1]

/-! ### Structural Properties of `sanitizeExpr` -/

mutual

theorem sanitizeExpr_props {san san' : Sanitizer} {locals : List Var} :
    ∀ (e : Expr) {e' : Expr},
      san.WellFormed →
      (∀ v, exprMentionsVar v e = true → v.id < san.initVarId) →
      sanitizeExpr san locals e = .ok (e', san') →
      san'.WellFormed ∧
      san.Extends san' ∧
      isPureExpr e = true ∧
      isPureExpr e' = true ∧
      (∀ v, exprMentionsVar v e' = true →
        v.id < san'.nextVarId ∧ v ∉ san.externalSyms ∧
        ((v.id < san.initVarId ∧ exprMentionsVar v e = true) ∨
          ∃ rhs, (v, rhs) ∈ san'.replacements))
  | .var sym, e', hwf, heVars, h => by
    simp only [sanitizeExpr] at h
    split at h
    · simp at h
    · rename_i hnot
      simp only [Except.ok.injEq, Prod.mk.injEq] at h
      rcases h with ⟨rfl, rfl⟩
      refine ⟨hwf, Sanitizer.Extends.refl _, rfl, rfl, ?_⟩
      intro v hv
      simp only [exprMentionsVar, beq_iff_eq] at hv; subst hv
      have hlt := heVars v (by simp [exprMentionsVar])
      exact ⟨Nat.lt_of_lt_of_le hlt hwf.init_le, hnot, Or.inl ⟨hlt, by simp [exprMentionsVar]⟩⟩
  | .bufField sym field, e', hwf, heVars, h => by
    simp only [sanitizeExpr] at h
    split at h
    · simp only [Except.ok.injEq, Prod.mk.injEq] at h
      rcases h with ⟨rfl, rfl⟩
      have hsymLt := heVars sym (by simp [exprMentionsVar])
      have hwf' := Sanitizer.addReplacement_wellFormed (rhs := .bufField sym field) hwf rfl (by
        intro v hv; simp only [exprMentionsVar, beq_iff_eq] at hv; subst hv
        exact Nat.lt_of_lt_of_le hsymLt hwf.init_le)
      refine ⟨hwf', Sanitizer.addReplacement_extends _ _, rfl, rfl, ?_⟩
      intro v hv
      simp only [Sanitizer.addReplacement, exprMentionsVar, beq_iff_eq] at hv; subst hv
      refine ⟨by simp [Sanitizer.addReplacement], ?_,
        Or.inr ⟨.bufField sym field, by simp [Sanitizer.addReplacement]⟩⟩
      intro hExt
      have hlt := hwf.ext_lt _ hExt
      have := hwf.init_le; simp at hlt; omega
    · simp at h
  | .const val, e', hwf, _, h => by
    simp only [sanitizeExpr, Except.ok.injEq, Prod.mk.injEq] at h
    rcases h with ⟨rfl, rfl⟩
    exact ⟨hwf, Sanitizer.Extends.refl _, rfl, rfl, by simp [exprMentionsVar]⟩
  | .constBuf cb, e', hwf, _, h => by
    simp only [sanitizeExpr, Except.ok.injEq, Prod.mk.injEq] at h
    rcases h with ⟨rfl, rfl⟩
    exact ⟨hwf, Sanitizer.Extends.refl _, rfl, rfl, by simp [exprMentionsVar]⟩
  | .letE lets body, e', hwf, heVars, h => by
    simp only [sanitizeExpr, bind, Except.bind] at h
    cases h1 : sanitizeLets san locals lets with
    | error err => simp [h1] at h
    | ok p₁ =>
      rcases p₁ with ⟨lets', locals', san₁⟩
      simp only [h1] at h
      cases h2 : sanitizeExpr san₁ locals' body with
      | error err => simp [h2] at h
      | ok p₂ =>
        rcases p₂ with ⟨body', san₂⟩
        simp only [h2, Except.ok.injEq, Prod.mk.injEq] at h
        rcases h with ⟨rfl, rfl⟩
        obtain ⟨hwf₁, hext₁, hpL, hpL', hv₁⟩ :=
          sanitizeLets_props lets hwf (fun v hv => heVars v (by simp [exprMentionsVar, hv])) h1
        obtain ⟨hwf₂, hext₂, hpB, hpB', hv₂⟩ :=
          sanitizeExpr_props body hwf₁ (fun v hv => hext₁.init_eq ▸ heVars v (by simp [exprMentionsVar, hv])) h2
        refine ⟨hwf₂, hext₁.trans hext₂, by simp [isPureExpr, hpL, hpB], by simp [isPureExpr, hpL', hpB'], ?_⟩
        intro v hv
        simp only [exprMentionsVar, Bool.or_eq_true] at hv
        rcases hv with hl | hb
        · obtain ⟨hLt, hNe, hSrc⟩ := hv₁ v hl
          refine ⟨Nat.lt_of_lt_of_le hLt hext₂.next_le, hNe, ?_⟩
          rcases hSrc with ⟨h0, hm⟩ | ⟨r, hr⟩
          · exact Or.inl ⟨h0, by simp [exprMentionsVar, hm]⟩
          · exact Or.inr ⟨r, hext₂.repl_sub _ hr⟩
        · obtain ⟨hLt, hNe, hSrc⟩ := hv₂ v hb
          rw [hext₁.ext_eq] at hNe; rw [hext₁.init_eq] at hSrc
          refine ⟨hLt, hNe, ?_⟩
          rcases hSrc with ⟨h0, hm⟩ | ⟨r, hr⟩
          · exact Or.inl ⟨h0, by simp [exprMentionsVar, hm]⟩
          · exact Or.inr ⟨r, hr⟩
  | .binOp op a b, e', hwf, heVars, h => by
    simp only [sanitizeExpr, bind, Except.bind] at h
    cases h1 : sanitizeExpr san locals a with
    | error err => simp [h1] at h
    | ok p₁ =>
      rcases p₁ with ⟨a', san₁⟩
      simp only [h1] at h
      cases h2 : sanitizeExpr san₁ locals b with
      | error err => simp [h2] at h
      | ok p₂ =>
        rcases p₂ with ⟨b', san₂⟩
        simp only [h2, Except.ok.injEq, Prod.mk.injEq] at h
        rcases h with ⟨rfl, rfl⟩
        obtain ⟨hwf₁, hext₁, hpA, hpA', hv₁⟩ :=
          sanitizeExpr_props a hwf (fun v hv => heVars v (by simp [exprMentionsVar, hv])) h1
        obtain ⟨hwf₂, hext₂, hpB, hpB', hv₂⟩ :=
          sanitizeExpr_props b hwf₁ (fun v hv => hext₁.init_eq ▸ heVars v (by simp [exprMentionsVar, hv])) h2
        refine ⟨hwf₂, hext₁.trans hext₂, by simp [isPureExpr, hpA, hpB], by simp [isPureExpr, hpA', hpB'], ?_⟩
        intro v hv
        simp only [exprMentionsVar, Bool.or_eq_true] at hv
        rcases hv with ha | hb
        · obtain ⟨hLt, hNe, hSrc⟩ := hv₁ v ha
          refine ⟨Nat.lt_of_lt_of_le hLt hext₂.next_le, hNe, ?_⟩
          rcases hSrc with ⟨h0, hm⟩ | ⟨r, hr⟩
          · exact Or.inl ⟨h0, by simp [exprMentionsVar, hm]⟩
          · exact Or.inr ⟨r, hext₂.repl_sub _ hr⟩
        · obtain ⟨hLt, hNe, hSrc⟩ := hv₂ v hb
          rw [hext₁.ext_eq] at hNe; rw [hext₁.init_eq] at hSrc
          refine ⟨hLt, hNe, ?_⟩
          rcases hSrc with ⟨h0, hm⟩ | ⟨r, hr⟩
          · exact Or.inl ⟨h0, by simp [exprMentionsVar, hm]⟩
          · exact Or.inr ⟨r, hr⟩
  | .not a, e', hwf, heVars, h => by
    simp only [sanitizeExpr, bind, Except.bind] at h
    cases h1 : sanitizeExpr san locals a with
    | error err => simp [h1] at h
    | ok p₁ =>
      rcases p₁ with ⟨a', san₁⟩
      simp only [h1, Except.ok.injEq, Prod.mk.injEq] at h
      rcases h with ⟨rfl, rfl⟩
      obtain ⟨hwf₁, hext₁, hpA, hpA', hv₁⟩ := sanitizeExpr_props a hwf heVars h1
      exact ⟨hwf₁, hext₁, hpA, hpA', hv₁⟩
  | .select c t f, e', hwf, heVars, h => by
    simp only [sanitizeExpr, bind, Except.bind] at h
    cases h1 : sanitizeExpr san locals c with
    | error err => simp [h1] at h
    | ok p₁ =>
      rcases p₁ with ⟨c', san₁⟩
      simp only [h1] at h
      cases h2 : sanitizeExpr san₁ locals t with
      | error err => simp [h2] at h
      | ok p₂ =>
        rcases p₂ with ⟨t', san₂⟩
        simp only [h2] at h
        cases h3 : sanitizeExpr san₂ locals f with
        | error err => simp [h3] at h
        | ok p₃ =>
          rcases p₃ with ⟨f', san₃⟩
          simp only [h3, Except.ok.injEq, Prod.mk.injEq] at h
          rcases h with ⟨rfl, rfl⟩
          obtain ⟨hwf₁, hext₁, hpC, hpC', hv₁⟩ :=
            sanitizeExpr_props c hwf (fun v hv => heVars v (by simp [exprMentionsVar, hv])) h1
          obtain ⟨hwf₂, hext₂, hpT, hpT', hv₂⟩ :=
            sanitizeExpr_props t hwf₁ (fun v hv => hext₁.init_eq ▸ heVars v (by simp [exprMentionsVar, hv])) h2
          obtain ⟨hwf₃, hext₃, hpF, hpF', hv₃⟩ :=
            sanitizeExpr_props f hwf₂ (fun v hv => (hext₁.trans hext₂).init_eq ▸ heVars v (by simp [exprMentionsVar, hv])) h3
          refine ⟨hwf₃, (hext₁.trans hext₂).trans hext₃,
            by simp [isPureExpr, hpC, hpT, hpF], by simp [isPureExpr, hpC', hpT', hpF'], ?_⟩
          intro v hv
          simp only [exprMentionsVar, Bool.or_eq_true] at hv
          rcases hv with (hc | ht) | hf
          · obtain ⟨hLt, hNe, hSrc⟩ := hv₁ v hc
            refine ⟨Nat.lt_of_lt_of_le hLt (hext₂.trans hext₃).next_le, hNe, ?_⟩
            rcases hSrc with ⟨h0, hm⟩ | ⟨r, hr⟩
            · exact Or.inl ⟨h0, by simp [exprMentionsVar, hm]⟩
            · exact Or.inr ⟨r, (hext₂.trans hext₃).repl_sub _ hr⟩
          · obtain ⟨hLt, hNe, hSrc⟩ := hv₂ v ht
            rw [hext₁.ext_eq] at hNe; rw [hext₁.init_eq] at hSrc
            refine ⟨Nat.lt_of_lt_of_le hLt hext₃.next_le, hNe, ?_⟩
            rcases hSrc with ⟨h0, hm⟩ | ⟨r, hr⟩
            · exact Or.inl ⟨h0, by simp [exprMentionsVar, hm]⟩
            · exact Or.inr ⟨r, hext₃.repl_sub _ hr⟩
          · obtain ⟨hLt, hNe, hSrc⟩ := hv₃ v hf
            rw [(hext₁.trans hext₂).ext_eq] at hNe; rw [(hext₁.trans hext₂).init_eq] at hSrc
            refine ⟨hLt, hNe, ?_⟩
            rcases hSrc with ⟨h0, hm⟩ | ⟨r, hr⟩
            · exact Or.inl ⟨h0, by simp [exprMentionsVar, hm]⟩
            · exact Or.inr ⟨r, hr⟩
  | .call fnId args, e', hwf, heVars, h => by
    simp only [sanitizeExpr, bind, Except.bind] at h
    cases h1 : sanitizeExprList san locals args with
    | error err => simp [h1] at h
    | ok p₁ =>
      rcases p₁ with ⟨args', san₁⟩
      simp only [h1, Except.ok.injEq, Prod.mk.injEq] at h
      rcases h with ⟨rfl, rfl⟩
      obtain ⟨hwf₁, hext₁, hpA, hpA', hv₁⟩ := sanitizeExprList_props args hwf heVars h1
      exact ⟨hwf₁, hext₁, hpA, hpA', hv₁⟩
  | .intrinsic fn args, e', hwf, heVars, h => by
    cases fn with
    | bufferAt =>
      cases args with
      | nil => simp [sanitizeExpr] at h
      | cons hd rest =>
        cases hd with
        | none => simp [sanitizeExpr] at h
        | some a =>
          cases a with
          | var sym =>
            simp only [sanitizeExpr] at h
            split at h
            · split at h
              · simp at h
              · simp only [bind, Except.bind] at h
                cases h1 : sanitizeOptExprList san locals rest with
                | error err => simp [h1] at h
                | ok p₁ =>
                  rcases p₁ with ⟨coordArgs', san₁⟩
                  simp only [h1, Except.ok.injEq, Prod.mk.injEq] at h
                  rcases h with ⟨rfl, rfl⟩
                  obtain ⟨hwf₁, hext₁, hpR, hpR', hv₁⟩ :=
                    sanitizeOptExprList_props rest hwf
                      (fun v hv => heVars v (by simp [exprMentionsVar, exprMentionsVarOptList, hv])) h1
                  have hsymLt : sym.id < san₁.nextVarId :=
                    Nat.lt_of_lt_of_le (hext₁.init_eq ▸ heVars sym (by simp [exprMentionsVar, exprMentionsVarOptList])) hwf₁.init_le
                  have hRhsPure : isPureExpr (.intrinsic .bufferAt (some (.var sym) :: coordArgs')) = true := by
                    simp [isPureExpr, isPureIntrinsic, isPureExprOptList, hpR']
                  have hRhsVars : ∀ v, exprMentionsVar v (.intrinsic .bufferAt (some (.var sym) :: coordArgs')) = true → v.id < san₁.nextVarId := by
                    intro v hv
                    simp only [exprMentionsVar, exprMentionsVarOptList, Bool.or_eq_true, beq_iff_eq] at hv
                    rcases hv with rfl | hr
                    · exact hsymLt
                    · exact (hv₁ v hr).1
                  have hwf₂ := Sanitizer.addReplacement_wellFormed hwf₁ hRhsPure hRhsVars
                  refine ⟨hwf₂, hext₁.trans (Sanitizer.addReplacement_extends _ _),
                    by simp [isPureExpr, isPureIntrinsic, isPureExprOptList, hpR], rfl, ?_⟩
                  intro v hv
                  simp only [Sanitizer.addReplacement, exprMentionsVar, beq_iff_eq] at hv; subst hv
                  refine ⟨by simp [Sanitizer.addReplacement], ?_,
                    Or.inr ⟨.intrinsic .bufferAt (some (.var sym) :: coordArgs'), by simp [Sanitizer.addReplacement]⟩⟩
                  intro hExt
                  have hlt := hwf.ext_lt _ hExt
                  have := hwf.init_le; have := hext₁.next_le; simp at hlt; omega
            · simp at h
          | _ => simp [sanitizeExpr] at h
    | bufferSizeBytes =>
      cases args with
      | cons hd rest =>
        cases hd with
        | some a =>
          cases a with
          | var sym =>
            cases rest with
            | nil =>
              simp only [sanitizeExpr] at h
              split at h
              · simp only [Except.ok.injEq, Prod.mk.injEq] at h
                rcases h with ⟨rfl, rfl⟩
                have hsymLt := heVars sym (by simp [exprMentionsVar, exprMentionsVarOptList])
                have hwf' := Sanitizer.addReplacement_wellFormed
                  (rhs := .intrinsic .bufferSizeBytes [some (.var sym)]) hwf (by rfl) (by
                  intro v hv
                  simp only [exprMentionsVar, exprMentionsVarOptList, Bool.or_false, beq_iff_eq] at hv
                  subst hv; exact Nat.lt_of_lt_of_le hsymLt hwf.init_le)
                refine ⟨hwf', Sanitizer.addReplacement_extends _ _, by rfl, rfl, ?_⟩
                intro v hv
                simp only [Sanitizer.addReplacement, exprMentionsVar, beq_iff_eq] at hv; subst hv
                refine ⟨by simp [Sanitizer.addReplacement], ?_,
                  Or.inr ⟨.intrinsic .bufferSizeBytes [some (.var sym)], by simp [Sanitizer.addReplacement]⟩⟩
                intro hExt
                have hlt := hwf.ext_lt _ hExt; have := hwf.init_le; simp at hlt; omega
              · simp at h
            | cons _ _ => simp [sanitizeExpr] at h
          | _ => simp [sanitizeExpr] at h
        | none => simp [sanitizeExpr] at h
      | nil => simp [sanitizeExpr] at h
    | validateBuffer =>
      cases args with
      | cons hd rest =>
        cases hd with
        | some a =>
          cases a with
          | var sym =>
            cases rest with
            | nil =>
              simp only [sanitizeExpr] at h
              split at h
              · simp only [Except.ok.injEq, Prod.mk.injEq] at h
                rcases h with ⟨rfl, rfl⟩
                have hsymLt := heVars sym (by simp [exprMentionsVar, exprMentionsVarOptList])
                have hwf' := Sanitizer.addReplacement_wellFormed
                  (rhs := .intrinsic .validateBuffer [some (.var sym)]) hwf (by rfl) (by
                  intro v hv
                  simp only [exprMentionsVar, exprMentionsVarOptList, Bool.or_false, beq_iff_eq] at hv
                  subst hv; exact Nat.lt_of_lt_of_le hsymLt hwf.init_le)
                refine ⟨hwf', Sanitizer.addReplacement_extends _ _, by rfl, rfl, ?_⟩
                intro v hv
                simp only [Sanitizer.addReplacement, exprMentionsVar, beq_iff_eq] at hv; subst hv
                refine ⟨by simp [Sanitizer.addReplacement], ?_,
                  Or.inr ⟨.intrinsic .validateBuffer [some (.var sym)], by simp [Sanitizer.addReplacement]⟩⟩
                intro hExt
                have hlt := hwf.ext_lt _ hExt; have := hwf.init_le; simp at hlt; omega
              · simp at h
            | cons _ _ => simp [sanitizeExpr] at h
          | _ => simp [sanitizeExpr] at h
        | none => simp [sanitizeExpr] at h
      | nil => simp [sanitizeExpr] at h
    | abs | andThen | orElse =>
      simp only [sanitizeExpr, isPureIntrinsic, ↓reduceIte, bind, Except.bind] at h
      cases h1 : sanitizeOptExprList san locals args with
      | error err => simp [h1] at h
      | ok p₁ =>
        rcases p₁ with ⟨args', san₁⟩
        simp only [h1, Except.ok.injEq, Prod.mk.injEq] at h
        rcases h with ⟨rfl, rfl⟩
        obtain ⟨hwf₁, hext₁, hpA, hpA', hv₁⟩ := sanitizeOptExprList_props args hwf heVars h1
        exact ⟨hwf₁, hext₁, by simp [isPureExpr, isPureIntrinsic, hpA], by simp [isPureExpr, isPureIntrinsic, hpA'], hv₁⟩
    | free | traceBegin | traceEnd | semaphoreInit | semaphoreSignal | semaphoreWait | waitFor =>
      simp [sanitizeExpr, isPureIntrinsic] at h
termination_by e => sizeOf e

theorem sanitizeLets_props {san san' : Sanitizer} {locals locals' : List Var} :
    ∀ (lets : List (Var × Expr)) {lets' : List (Var × Expr)},
      san.WellFormed →
      (∀ v, exprMentionsVarLets v lets = true → v.id < san.initVarId) →
      sanitizeLets san locals lets = .ok (lets', locals', san') →
      san'.WellFormed ∧
      san.Extends san' ∧
      isPureExprLets lets = true ∧
      isPureExprLets lets' = true ∧
      (∀ v, exprMentionsVarLets v lets' = true →
        v.id < san'.nextVarId ∧ v ∉ san.externalSyms ∧
        ((v.id < san.initVarId ∧ exprMentionsVarLets v lets = true) ∨
          ∃ rhs, (v, rhs) ∈ san'.replacements))
  | [], lets', hwf, _, h => by
    simp only [sanitizeLets, Except.ok.injEq, Prod.mk.injEq] at h
    rcases h with ⟨rfl, rfl, rfl⟩
    exact ⟨hwf, Sanitizer.Extends.refl _, rfl, rfl, by simp [exprMentionsVarLets]⟩
  | (sym, rhs) :: rest, lets', hwf, heVars, h => by
    simp only [sanitizeLets] at h
    split at h
    · simp at h
    · split at h
      · simp at h
      · simp only [bind, Except.bind] at h
        cases h1 : sanitizeExpr san locals rhs with
        | error err => simp [h1] at h
        | ok p₁ =>
          rcases p₁ with ⟨rhs', san₁⟩
          simp only [h1] at h
          cases h2 : sanitizeLets san₁ (sym :: locals) rest with
          | error err => simp [h2] at h
          | ok p₂ =>
            rcases p₂ with ⟨rest', locals'', san₂⟩
            simp only [h2, Except.ok.injEq, Prod.mk.injEq] at h
            rcases h with ⟨rfl, rfl, rfl⟩
            obtain ⟨hwf₁, hext₁, hpR, hpR', hv₁⟩ :=
              sanitizeExpr_props rhs hwf (fun v hv => heVars v (by simp [exprMentionsVarLets, hv])) h1
            obtain ⟨hwf₂, hext₂, hpT, hpT', hv₂⟩ :=
              sanitizeLets_props rest hwf₁ (fun v hv => hext₁.init_eq ▸ heVars v (by simp [exprMentionsVarLets, hv])) h2
            refine ⟨hwf₂, hext₁.trans hext₂, by simp [isPureExprLets, hpR, hpT], by simp [isPureExprLets, hpR', hpT'], ?_⟩
            intro v hv
            simp only [exprMentionsVarLets, Bool.or_eq_true] at hv
            rcases hv with he | hr
            · obtain ⟨hLt, hNe, hSrc⟩ := hv₁ v he
              refine ⟨Nat.lt_of_lt_of_le hLt hext₂.next_le, hNe, ?_⟩
              rcases hSrc with ⟨h0, hm⟩ | ⟨r, hr'⟩
              · exact Or.inl ⟨h0, by simp [exprMentionsVarLets, hm]⟩
              · exact Or.inr ⟨r, hext₂.repl_sub _ hr'⟩
            · obtain ⟨hLt, hNe, hSrc⟩ := hv₂ v hr
              rw [hext₁.ext_eq] at hNe; rw [hext₁.init_eq] at hSrc
              refine ⟨hLt, hNe, ?_⟩
              rcases hSrc with ⟨h0, hm⟩ | ⟨r, hr'⟩
              · exact Or.inl ⟨h0, by simp [exprMentionsVarLets, hm]⟩
              · exact Or.inr ⟨r, hr'⟩
termination_by lets => sizeOf lets

theorem sanitizeOptExprList_props {san san' : Sanitizer} {locals : List Var} :
    ∀ (args : List (Option Expr)) {args' : List (Option Expr)},
      san.WellFormed →
      (∀ v, exprMentionsVarOptList v args = true → v.id < san.initVarId) →
      sanitizeOptExprList san locals args = .ok (args', san') →
      san'.WellFormed ∧
      san.Extends san' ∧
      isPureExprOptList args = true ∧
      isPureExprOptList args' = true ∧
      (∀ v, exprMentionsVarOptList v args' = true →
        v.id < san'.nextVarId ∧ v ∉ san.externalSyms ∧
        ((v.id < san.initVarId ∧ exprMentionsVarOptList v args = true) ∨
          ∃ rhs, (v, rhs) ∈ san'.replacements))
  | [], args', hwf, _, h => by
    simp only [sanitizeOptExprList, Except.ok.injEq, Prod.mk.injEq] at h
    rcases h with ⟨rfl, rfl⟩
    exact ⟨hwf, Sanitizer.Extends.refl _, rfl, rfl, by simp [exprMentionsVarOptList]⟩
  | none :: rest, args', hwf, heVars, h => by
    simp only [sanitizeOptExprList, bind, Except.bind] at h
    cases h1 : sanitizeOptExprList san locals rest with
    | error err => simp [h1] at h
    | ok p₁ =>
      rcases p₁ with ⟨rest', san₁⟩
      simp only [h1, Except.ok.injEq, Prod.mk.injEq] at h
      rcases h with ⟨rfl, rfl⟩
      obtain ⟨hwf₁, hext₁, hpR, hpR', hv₁⟩ := sanitizeOptExprList_props rest hwf heVars h1
      exact ⟨hwf₁, hext₁, hpR, hpR', hv₁⟩
  | some a :: rest, args', hwf, heVars, h => by
    simp only [sanitizeOptExprList, bind, Except.bind] at h
    cases h1 : sanitizeExpr san locals a with
    | error err => simp [h1] at h
    | ok p₁ =>
      rcases p₁ with ⟨a', san₁⟩
      simp only [h1] at h
      cases h2 : sanitizeOptExprList san₁ locals rest with
      | error err => simp [h2] at h
      | ok p₂ =>
        rcases p₂ with ⟨rest', san₂⟩
        simp only [h2, Except.ok.injEq, Prod.mk.injEq] at h
        rcases h with ⟨rfl, rfl⟩
        obtain ⟨hwf₁, hext₁, hpA, hpA', hv₁⟩ :=
          sanitizeExpr_props a hwf (fun v hv => heVars v (by simp [exprMentionsVarOptList, hv])) h1
        obtain ⟨hwf₂, hext₂, hpR, hpR', hv₂⟩ :=
          sanitizeOptExprList_props rest hwf₁ (fun v hv => hext₁.init_eq ▸ heVars v (by simp [exprMentionsVarOptList, hv])) h2
        refine ⟨hwf₂, hext₁.trans hext₂, by simp [isPureExprOptList, hpA, hpR], by simp [isPureExprOptList, hpA', hpR'], ?_⟩
        intro v hv
        simp only [exprMentionsVarOptList, Bool.or_eq_true] at hv
        rcases hv with ha | hr
        · obtain ⟨hLt, hNe, hSrc⟩ := hv₁ v ha
          refine ⟨Nat.lt_of_lt_of_le hLt hext₂.next_le, hNe, ?_⟩
          rcases hSrc with ⟨h0, hm⟩ | ⟨r, hr'⟩
          · exact Or.inl ⟨h0, by simp [exprMentionsVarOptList, hm]⟩
          · exact Or.inr ⟨r, hext₂.repl_sub _ hr'⟩
        · obtain ⟨hLt, hNe, hSrc⟩ := hv₂ v hr
          rw [hext₁.ext_eq] at hNe; rw [hext₁.init_eq] at hSrc
          refine ⟨hLt, hNe, ?_⟩
          rcases hSrc with ⟨h0, hm⟩ | ⟨r, hr'⟩
          · exact Or.inl ⟨h0, by simp [exprMentionsVarOptList, hm]⟩
          · exact Or.inr ⟨r, hr'⟩
termination_by args => sizeOf args

theorem sanitizeExprList_props {san san' : Sanitizer} {locals : List Var} :
    ∀ (args : List Expr) {args' : List Expr},
      san.WellFormed →
      (∀ v, exprMentionsVarList v args = true → v.id < san.initVarId) →
      sanitizeExprList san locals args = .ok (args', san') →
      san'.WellFormed ∧
      san.Extends san' ∧
      isPureExprList args = true ∧
      isPureExprList args' = true ∧
      (∀ v, exprMentionsVarList v args' = true →
        v.id < san'.nextVarId ∧ v ∉ san.externalSyms ∧
        ((v.id < san.initVarId ∧ exprMentionsVarList v args = true) ∨
          ∃ rhs, (v, rhs) ∈ san'.replacements))
  | [], args', hwf, _, h => by
    simp only [sanitizeExprList, Except.ok.injEq, Prod.mk.injEq] at h
    rcases h with ⟨rfl, rfl⟩
    exact ⟨hwf, Sanitizer.Extends.refl _, rfl, rfl, by simp [exprMentionsVarList]⟩
  | a :: rest, args', hwf, heVars, h => by
    simp only [sanitizeExprList, bind, Except.bind] at h
    cases h1 : sanitizeExpr san locals a with
    | error err => simp [h1] at h
    | ok p₁ =>
      rcases p₁ with ⟨a', san₁⟩
      simp only [h1] at h
      cases h2 : sanitizeExprList san₁ locals rest with
      | error err => simp [h2] at h
      | ok p₂ =>
        rcases p₂ with ⟨rest', san₂⟩
        simp only [h2, Except.ok.injEq, Prod.mk.injEq] at h
        rcases h with ⟨rfl, rfl⟩
        obtain ⟨hwf₁, hext₁, hpA, hpA', hv₁⟩ :=
          sanitizeExpr_props a hwf (fun v hv => heVars v (by simp [exprMentionsVarList, hv])) h1
        obtain ⟨hwf₂, hext₂, hpR, hpR', hv₂⟩ :=
          sanitizeExprList_props rest hwf₁ (fun v hv => hext₁.init_eq ▸ heVars v (by simp [exprMentionsVarList, hv])) h2
        refine ⟨hwf₂, hext₁.trans hext₂, by simp [isPureExprList, hpA, hpR], by simp [isPureExprList, hpA', hpR'], ?_⟩
        intro v hv
        simp only [exprMentionsVarList, Bool.or_eq_true] at hv
        rcases hv with ha | hr
        · obtain ⟨hLt, hNe, hSrc⟩ := hv₁ v ha
          refine ⟨Nat.lt_of_lt_of_le hLt hext₂.next_le, hNe, ?_⟩
          rcases hSrc with ⟨h0, hm⟩ | ⟨r, hr'⟩
          · exact Or.inl ⟨h0, by simp [exprMentionsVarList, hm]⟩
          · exact Or.inr ⟨r, hext₂.repl_sub _ hr'⟩
        · obtain ⟨hLt, hNe, hSrc⟩ := hv₂ v hr
          rw [hext₁.ext_eq] at hNe; rw [hext₁.init_eq] at hSrc
          refine ⟨hLt, hNe, ?_⟩
          rcases hSrc with ⟨h0, hm⟩ | ⟨r, hr'⟩
          · exact Or.inl ⟨h0, by simp [exprMentionsVarList, hm]⟩
          · exact Or.inr ⟨r, hr'⟩
termination_by args => sizeOf args

end

/-! ### Semantic Soundness of Sanitization -/

/-- Semantic agreement at local scope `locals` linking `rootEnv`, root-sanitized `sanEnv`,
    and an inner `curEnv` (which may have cropped/sliced external buffers and bound fresh vars). -/
def Sanitizer.EnvSoundAt (fnEnv : PureExprEnv) (san : Sanitizer)
    (locals : List Var) (rootEnv sanEnv curEnv : Env) : Prop :=
  san.WellFormed ∧
  (∀ x ∈ san.externalSyms, x ∉ locals) ∧
  (∀ v : Var, v.id < san.initVarId → v ∉ san.externalSyms → curEnv v = rootEnv v) ∧
  (∀ v : Var, v.id < san.initVarId → v ∉ locals → sanEnv v = rootEnv v) ∧
  (∀ p ∈ san.replacements, ∃ val, curEnv p.1 = some val ∧ sanEnv p.1 = some val ∧
    evalPureExpr fnEnv sanEnv p.2 = .ok val)

theorem Sanitizer.EnvSoundAt.of_eval {fnEnv : PureExprEnv} {san : Sanitizer}
    (hwf : san.WellFormed) {rootEnv sanEnv curEnv : Env} {st' : RuntimeState}
    (hEval : evalLetExprBindings fnEnv (fun _ => false) rootEnv {} san.replacements = .ok (sanEnv, st'))
    (hCurRoot : ∀ v : Var, v.id < san.initVarId → v ∉ san.externalSyms → curEnv v = rootEnv v)
    (hCurRepl : ∀ p ∈ san.replacements, curEnv p.1 = sanEnv p.1) :
    san.EnvSoundAt fnEnv [] rootEnv sanEnv curEnv := by
  obtain ⟨_, hSanRoot, hSanProps⟩ := evalSanitizerReplacements_props hwf hEval
  refine ⟨hwf, by simp, hCurRoot, fun v hv _ => hSanRoot v hv, ?_⟩
  intro p hp
  obtain ⟨val, hsp, hev⟩ := hSanProps p hp
  exact ⟨val, by rw [hCurRepl p hp]; exact hsp, hsp, hev⟩

theorem Sanitizer.EnvSoundAt.set_local {fnEnv : PureExprEnv} {san : Sanitizer}
    {locals : List Var} {rootEnv sanEnv curEnv : Env}
    (hs : san.EnvSoundAt fnEnv locals rootEnv sanEnv curEnv)
    {v : Var} (hvLt : v.id < san.initVarId) (hvNotExt : v ∉ san.externalSyms) (val : RuntimeVal) :
    san.EnvSoundAt fnEnv (v :: locals) (rootEnv.set v val) sanEnv (curEnv.set v val) := by
  obtain ⟨hwf, hExtLoc, hCurRoot, hSanRoot, hRepl⟩ := hs
  refine ⟨hwf, ?_, ?_, ?_, ?_⟩
  · intro x hx hmem
    simp only [List.mem_cons] at hmem
    rcases hmem with rfl | hloc
    · exact hvNotExt hx
    · exact hExtLoc x hx hloc
  · intro w hwLt hwNotExt
    by_cases hwv : w = v
    · subst hwv; simp
    · rw [Env.set_ne _ _ hwv, Env.set_ne _ _ hwv]
      exact hCurRoot w hwLt hwNotExt
  · intro w hwLt hwNotLoc
    have hwv : w ≠ v := fun heq => hwNotLoc (heq ▸ List.mem_cons_self)
    rw [Env.set_ne _ _ hwv]
    exact hSanRoot w hwLt (fun h => hwNotLoc (List.mem_cons_of_mem _ h))
  · intro p hp
    obtain ⟨pv, hcp, hsp, hev⟩ := hRepl p hp
    have hne : p.1 ≠ v := by
      have hge := (hwf.repl_bounds p hp).1
      intro heq; rw [heq] at hge; omega
    exact ⟨pv, by rw [Env.set_ne _ _ hne]; exact hcp, hsp, hev⟩

private theorem evalExpr_empty_of_pure {fnEnv : PureExprEnv} {e₁ e₂ : Env} {a b : Expr}
    (hpa : isPureExpr a = true) (hpb : isPureExpr b = true)
    (heq : evalPureExpr fnEnv e₁ a = evalPureExpr fnEnv e₂ b) :
    evalExpr fnEnv (fun _ => false) e₁ {} a = evalExpr fnEnv (fun _ => false) e₂ {} b := by
  rw [evalExpr_eq_evalPureExpr hpa, evalExpr_eq_evalPureExpr hpb, heq]

mutual

/-- **Main Sanitizer Semantic Soundness Theorem**:
    Under `sanFull.EnvSoundAt fnEnv locals rootEnv sanEnv curEnv`, evaluating a sanitized
    expression `e'` in `curEnv` produces the exact same result as evaluating `e` in `rootEnv`. -/
theorem sanitizeExpr_eval_eq {fnEnv : PureExprEnv} {san san' sanFull : Sanitizer}
    {locals : List Var} {rootEnv sanEnv curEnv : Env}
    (hwf : san.WellFormed)
    (hExt : san'.Extends sanFull)
    (hs : sanFull.EnvSoundAt fnEnv locals rootEnv sanEnv curEnv) :
    ∀ (e : Expr) {e' : Expr},
      (∀ v, exprMentionsVar v e = true → v.id < san.initVarId) →
      sanitizeExpr san locals e = .ok (e', san') →
      evalPureExpr fnEnv curEnv e' = evalPureExpr fnEnv rootEnv e
  | .var sym, e', heVars, h => by
    simp only [sanitizeExpr] at h
    split at h
    · simp at h
    · rename_i hnot
      simp only [Except.ok.injEq, Prod.mk.injEq] at h
      rcases h with ⟨rfl, rfl⟩
      have hLt : sym.id < sanFull.initVarId := hExt.init_eq ▸ heVars sym (by simp [exprMentionsVar])
      have hNotExt : sym ∉ sanFull.externalSyms := hExt.ext_eq ▸ hnot
      simp only [evalPureExpr, evalExpr, hs.2.2.1 sym hLt hNotExt]
  | .bufField sym field, e', heVars, h => by
    simp only [sanitizeExpr] at h
    split at h
    · rename_i hExtSym
      simp only [Except.ok.injEq, Prod.mk.injEq] at h
      rcases h with ⟨rfl, rfl⟩
      have hMem : (⟨san.nextVarId⟩, Expr.bufField sym field) ∈ sanFull.replacements :=
        hExt.repl_sub _ (by simp [Sanitizer.addReplacement])
      obtain ⟨val, hcv, _, hval⟩ := hs.2.2.2.2 _ hMem
      have hLt : sym.id < sanFull.initVarId :=
        hExt.init_eq ▸ heVars sym (by simp [exprMentionsVar])
      have hExtFull : sym ∈ sanFull.externalSyms := hExt.ext_eq ▸ hExtSym
      have hNotLoc : sym ∉ locals := hs.2.1 sym hExtFull
      have hSanRoot := hs.2.2.2.1 sym hLt hNotLoc
      simp only [Sanitizer.addReplacement, evalPureExpr, evalExpr, Env.lookupBuf] at hval ⊢
      rw [hcv, ← hSanRoot]
      exact hval.symm
    · simp at h
  | .const val, e', _, h => by
    simp only [sanitizeExpr, Except.ok.injEq, Prod.mk.injEq] at h
    rcases h with ⟨rfl, rfl⟩; simp [evalPureExpr, evalExpr]
  | .constBuf cb, e', _, h => by
    simp only [sanitizeExpr, Except.ok.injEq, Prod.mk.injEq] at h
    rcases h with ⟨rfl, rfl⟩; simp [evalPureExpr, evalExpr]
  | .letE lets body, e', heVars, h => by
    simp only [sanitizeExpr, bind, Except.bind] at h
    cases h1 : sanitizeLets san locals lets with
    | error err => simp [h1] at h
    | ok p₁ =>
      rcases p₁ with ⟨lets', locals', san₁⟩
      simp only [h1] at h
      cases h2 : sanitizeExpr san₁ locals' body with
      | error err => simp [h2] at h
      | ok p₂ =>
        rcases p₂ with ⟨body', san₂⟩
        simp only [h2, Except.ok.injEq, Prod.mk.injEq] at h
        rcases h with ⟨rfl, rfl⟩
        obtain ⟨hwf₁, hext₁, _, _, _⟩ :=
          sanitizeLets_props lets hwf (fun v hv => heVars v (by simp [exprMentionsVar, hv])) h1
        obtain ⟨_, hext₂, _, _, _⟩ :=
          sanitizeExpr_props body hwf₁ (fun v hv => hext₁.init_eq ▸ heVars v (by simp [exprMentionsVar, hv])) h2
        unfold evalPureExpr
        simp only [evalExpr, bind, Except.bind]
        exact sanitizeLets_eval_eq hwf (hext₂.trans hExt) hs lets body
          (fun v hv => heVars v (by simp [exprMentionsVar, hv]))
          (fun v hv => hext₁.init_eq ▸ heVars v (by simp [exprMentionsVar, hv]))
          h1 h2 hExt
  | .binOp op a b, e', heVars, h => by
    simp only [sanitizeExpr, bind, Except.bind] at h
    cases h1 : sanitizeExpr san locals a with
    | error err => simp [h1] at h
    | ok p₁ =>
      rcases p₁ with ⟨a', san₁⟩
      simp only [h1] at h
      cases h2 : sanitizeExpr san₁ locals b with
      | error err => simp [h2] at h
      | ok p₂ =>
        rcases p₂ with ⟨b', san₂⟩
        simp only [h2, Except.ok.injEq, Prod.mk.injEq] at h
        rcases h with ⟨rfl, rfl⟩
        obtain ⟨hwf₁, hext₁, hpA, hpA', _⟩ :=
          sanitizeExpr_props a hwf (fun v hv => heVars v (by simp [exprMentionsVar, hv])) h1
        obtain ⟨_, hext₂, hpB, hpB', _⟩ :=
          sanitizeExpr_props b hwf₁ (fun v hv => hext₁.init_eq ▸ heVars v (by simp [exprMentionsVar, hv])) h2
        have ha := sanitizeExpr_eval_eq hwf (hext₂.trans hExt) hs a
          (fun v hv => heVars v (by simp [exprMentionsVar, hv])) h1
        have hb := sanitizeExpr_eval_eq hwf₁ hExt hs b
          (fun v hv => hext₁.init_eq ▸ heVars v (by simp [exprMentionsVar, hv])) h2
        unfold evalPureExpr
        simp only [evalExpr, bind, Except.bind]
        rw [evalExpr_eq_evalPureExpr hpA', evalExpr_eq_evalPureExpr hpA, ha]
        cases evalPureExpr fnEnv rootEnv a with
        | error err => rfl
        | ok va =>
          simp only [Except.map]
          rw [evalExpr_eq_evalPureExpr hpB', evalExpr_eq_evalPureExpr hpB, hb]
  | .not a, e', heVars, h => by
    simp only [sanitizeExpr, bind, Except.bind] at h
    cases h1 : sanitizeExpr san locals a with
    | error err => simp [h1] at h
    | ok p₁ =>
      rcases p₁ with ⟨a', san₁⟩
      simp only [h1, Except.ok.injEq, Prod.mk.injEq] at h
      rcases h with ⟨rfl, rfl⟩
      obtain ⟨_, _, hpA, hpA', _⟩ := sanitizeExpr_props a hwf heVars h1
      have ha := sanitizeExpr_eval_eq hwf hExt hs a heVars h1
      unfold evalPureExpr
      simp only [evalExpr, bind, Except.bind]
      rw [evalExpr_eq_evalPureExpr hpA', evalExpr_eq_evalPureExpr hpA, ha]
  | .select c t f, e', heVars, h => by
    simp only [sanitizeExpr, bind, Except.bind] at h
    cases h1 : sanitizeExpr san locals c with
    | error err => simp [h1] at h
    | ok p₁ =>
      rcases p₁ with ⟨c', san₁⟩
      simp only [h1] at h
      cases h2 : sanitizeExpr san₁ locals t with
      | error err => simp [h2] at h
      | ok p₂ =>
        rcases p₂ with ⟨t', san₂⟩
        simp only [h2] at h
        cases h3 : sanitizeExpr san₂ locals f with
        | error err => simp [h3] at h
        | ok p₃ =>
          rcases p₃ with ⟨f', san₃⟩
          simp only [h3, Except.ok.injEq, Prod.mk.injEq] at h
          rcases h with ⟨rfl, rfl⟩
          obtain ⟨hwf₁, hext₁, hpC, hpC', _⟩ :=
            sanitizeExpr_props c hwf (fun v hv => heVars v (by simp [exprMentionsVar, hv])) h1
          obtain ⟨hwf₂, hext₂, hpT, hpT', _⟩ :=
            sanitizeExpr_props t hwf₁ (fun v hv => hext₁.init_eq ▸ heVars v (by simp [exprMentionsVar, hv])) h2
          obtain ⟨_, hext₃, hpF, hpF', _⟩ :=
            sanitizeExpr_props f hwf₂ (fun v hv => (hext₁.trans hext₂).init_eq ▸ heVars v (by simp [exprMentionsVar, hv])) h3
          have hc := sanitizeExpr_eval_eq hwf ((hext₂.trans hext₃).trans hExt) hs c
            (fun v hv => heVars v (by simp [exprMentionsVar, hv])) h1
          have ht := sanitizeExpr_eval_eq hwf₁ (hext₃.trans hExt) hs t
            (fun v hv => hext₁.init_eq ▸ heVars v (by simp [exprMentionsVar, hv])) h2
          have hf := sanitizeExpr_eval_eq hwf₂ hExt hs f
            (fun v hv => (hext₁.trans hext₂).init_eq ▸ heVars v (by simp [exprMentionsVar, hv])) h3
          unfold evalPureExpr
          simp only [evalExpr, bind, Except.bind]
          rw [evalExpr_eq_evalPureExpr hpC', evalExpr_eq_evalPureExpr hpC, hc]
          cases evalPureExpr fnEnv rootEnv c with
          | error err => rfl
          | ok vc =>
            simp only [Except.map]
            by_cases htr : vc.isTruthy = true
            · simp only [htr, ↓reduceIte]
              rw [evalExpr_eq_evalPureExpr hpT', evalExpr_eq_evalPureExpr hpT, ht]
            · simp only [htr, Bool.false_eq_true, ↓reduceIte]
              rw [evalExpr_eq_evalPureExpr hpF', evalExpr_eq_evalPureExpr hpF, hf]
  | .call fnId args, e', heVars, h => by
    simp only [sanitizeExpr, bind, Except.bind] at h
    cases h1 : sanitizeExprList san locals args with
    | error err => simp [h1] at h
    | ok p₁ =>
      rcases p₁ with ⟨args', san₁⟩
      simp only [h1, Except.ok.injEq, Prod.mk.injEq] at h
      rcases h with ⟨rfl, rfl⟩
      have hargs := sanitizeExprList_eval_eq hwf hExt hs args heVars h1
      unfold evalPureExpr
      simp only [evalExpr, bind, Except.bind]
      rw [hargs]
  | .intrinsic fn args, e', heVars, h => by
    cases fn with
    | bufferAt =>
      cases args with
      | nil => simp [sanitizeExpr] at h
      | cons hd rest =>
        cases hd with
        | none => simp [sanitizeExpr] at h
        | some a =>
          cases a with
          | var sym =>
            simp only [sanitizeExpr] at h
            split at h
            · rename_i hExtSym
              split at h
              · simp at h
              · rename_i hNoLoc
                simp only [bind, Except.bind] at h
                cases h1 : sanitizeOptExprList san locals rest with
                | error err => simp [h1] at h
                | ok p₁ =>
                  rcases p₁ with ⟨coordArgs', san₁⟩
                  simp only [h1, Except.ok.injEq, Prod.mk.injEq] at h
                  rcases h with ⟨rfl, rfl⟩
                  obtain ⟨hwf₁, hext₁, _, _, hv₁⟩ :=
                    sanitizeOptExprList_props rest hwf
                      (fun v hv => heVars v (by simp [exprMentionsVar, exprMentionsVarOptList, hv])) h1
                  have hMem : (⟨san₁.nextVarId⟩, Expr.intrinsic .bufferAt (some (.var sym) :: coordArgs')) ∈ sanFull.replacements :=
                    hExt.repl_sub _ (by simp [Sanitizer.addReplacement])
                  obtain ⟨val, hcv, _, hval⟩ := hs.2.2.2.2 _ hMem
                  have hCoordsCur : evalOptIntExprList fnEnv (fun _ => false) curEnv {} coordArgs' =
                      evalOptIntExprList fnEnv (fun _ => false) rootEnv {} rest :=
                    sanitizeOptExprList_eval_eq hwf ((Sanitizer.addReplacement_extends _ _).trans hExt) hs rest
                      (fun v hv => heVars v (by simp [exprMentionsVar, exprMentionsVarOptList, hv])) h1
                  have hCoordsSan : evalOptIntExprList fnEnv (fun _ => false) sanEnv {} coordArgs' =
                      evalOptIntExprList fnEnv (fun _ => false) curEnv {} coordArgs' := by
                    apply evalOptIntExprList_agreeOn
                    intro v hv
                    obtain ⟨_, hNotExt, hSrc⟩ := hv₁ v hv
                    have hNotExtFull : v ∉ sanFull.externalSyms :=
                      (hext₁.trans ((Sanitizer.addReplacement_extends _ _).trans hExt)).ext_eq ▸ hNotExt
                    rcases hSrc with ⟨hLt, hMentRest⟩ | ⟨r, hr⟩
                    · have hNotLocV : v ∉ locals := by
                        intro hLocV
                        have hAny : optListMentionsAny locals rest = true :=
                          List.any_eq_true.mpr ⟨v, hLocV, hMentRest⟩
                        simp [hAny] at hNoLoc
                      have hLtFull : v.id < sanFull.initVarId :=
                        (hext₁.trans ((Sanitizer.addReplacement_extends _ _).trans hExt)).init_eq ▸ hLt
                      rw [hs.2.2.2.1 v hLtFull hNotLocV, hs.2.2.1 v hLtFull hNotExtFull]
                    · have hMemR : (v, r) ∈ sanFull.replacements :=
                        ((Sanitizer.addReplacement_extends _ _).trans hExt).repl_sub _ hr
                      obtain ⟨rv, hcvR, hsvR, _⟩ := hs.2.2.2.2 _ hMemR
                      rw [hsvR, hcvR]
                  have hSymLt : sym.id < sanFull.initVarId :=
                    (hext₁.trans ((Sanitizer.addReplacement_extends _ _).trans hExt)).init_eq ▸
                      heVars sym (by simp [exprMentionsVar, exprMentionsVarOptList])
                  have hSymNotLoc : sym ∉ locals :=
                    hs.2.1 sym ((hext₁.trans ((Sanitizer.addReplacement_extends _ _).trans hExt)).ext_eq ▸ hExtSym)
                  have hSymEq : sanEnv sym = rootEnv sym := hs.2.2.2.1 sym hSymLt hSymNotLoc
                  simp only [Sanitizer.addReplacement, evalPureExpr, evalExpr, Env.lookupBuf] at hval ⊢
                  rw [hcv, ← hSymEq, ← hCoordsCur, ← hCoordsSan]
                  exact hval.symm
            · simp at h
          | _ => simp [sanitizeExpr] at h
    | bufferSizeBytes =>
      cases args with
      | cons hd rest =>
        cases hd with
        | some a =>
          cases a with
          | var sym =>
            cases rest with
            | nil =>
              simp only [sanitizeExpr] at h
              split at h
              · rename_i hExtSym
                simp only [Except.ok.injEq, Prod.mk.injEq] at h
                rcases h with ⟨rfl, rfl⟩
                have hMem : (⟨san.nextVarId⟩, Expr.intrinsic .bufferSizeBytes [some (.var sym)]) ∈ sanFull.replacements :=
                  hExt.repl_sub _ (by simp [Sanitizer.addReplacement])
                obtain ⟨val, hcv, _, hval⟩ := hs.2.2.2.2 _ hMem
                have hLt : sym.id < sanFull.initVarId :=
                  hExt.init_eq ▸ heVars sym (by simp [exprMentionsVar, exprMentionsVarOptList])
                have hNotLoc : sym ∉ locals := hs.2.1 sym (hExt.ext_eq ▸ hExtSym)
                have hSanRoot := hs.2.2.2.1 sym hLt hNotLoc
                simp only [Sanitizer.addReplacement, evalPureExpr, evalExpr, Env.lookupBuf] at hval ⊢
                rw [hcv, ← hSanRoot]
                exact hval.symm
              · simp at h
            | cons _ _ => simp [sanitizeExpr] at h
          | _ => simp [sanitizeExpr] at h
        | none => simp [sanitizeExpr] at h
      | nil => simp [sanitizeExpr] at h
    | validateBuffer =>
      cases args with
      | cons hd rest =>
        cases hd with
        | some a =>
          cases a with
          | var sym =>
            cases rest with
            | nil =>
              simp only [sanitizeExpr] at h
              split at h
              · rename_i hExtSym
                simp only [Except.ok.injEq, Prod.mk.injEq] at h
                rcases h with ⟨rfl, rfl⟩
                have hMem : (⟨san.nextVarId⟩, Expr.intrinsic .validateBuffer [some (.var sym)]) ∈ sanFull.replacements :=
                  hExt.repl_sub _ (by simp [Sanitizer.addReplacement])
                obtain ⟨val, hcv, _, hval⟩ := hs.2.2.2.2 _ hMem
                have hLt : sym.id < sanFull.initVarId :=
                  hExt.init_eq ▸ heVars sym (by simp [exprMentionsVar, exprMentionsVarOptList])
                have hNotLoc : sym ∉ locals := hs.2.1 sym (hExt.ext_eq ▸ hExtSym)
                have hSanRoot := hs.2.2.2.1 sym hLt hNotLoc
                simp only [Sanitizer.addReplacement, evalPureExpr, evalExpr, Env.lookupBuf] at hval ⊢
                rw [hcv, ← hSanRoot]
                exact hval.symm
              · simp at h
            | cons _ _ => simp [sanitizeExpr] at h
          | _ => simp [sanitizeExpr] at h
        | none => simp [sanitizeExpr] at h
      | nil => simp [sanitizeExpr] at h
    | abs =>
      simp only [sanitizeExpr, isPureIntrinsic, ↓reduceIte, bind, Except.bind] at h
      cases h1 : sanitizeOptExprList san locals args with
      | error err => simp [h1] at h
      | ok p₁ =>
        rcases p₁ with ⟨args', san₁⟩
        simp only [h1, Except.ok.injEq, Prod.mk.injEq] at h
        rcases h with ⟨rfl, rfl⟩
        cases args with
        | nil =>
          simp only [sanitizeOptExprList, Except.ok.injEq, Prod.mk.injEq] at h1
          rcases h1 with ⟨rfl, rfl⟩; simp [evalPureExpr, evalExpr]
        | cons a? rest =>
          cases a? with
          | none =>
            simp only [sanitizeOptExprList, bind, Except.bind] at h1
            cases h2 : sanitizeOptExprList san locals rest with
            | error err => simp [h2] at h1
            | ok p₂ =>
              rcases p₂ with ⟨r', s'⟩
              simp only [h2, Except.ok.injEq, Prod.mk.injEq] at h1
              rcases h1 with ⟨rfl, rfl⟩; simp [evalPureExpr, evalExpr]
          | some a =>
            simp only [sanitizeOptExprList, bind, Except.bind] at h1
            cases h2 : sanitizeExpr san locals a with
            | error err => simp [h2] at h1
            | ok p₂ =>
              rcases p₂ with ⟨a', sa⟩
              simp only [h2] at h1
              cases h3 : sanitizeOptExprList sa locals rest with
              | error err => simp [h3] at h1
              | ok p₃ =>
                rcases p₃ with ⟨r', sr⟩
                simp only [h3, Except.ok.injEq, Prod.mk.injEq] at h1
                rcases h1 with ⟨rfl, rfl⟩
                cases rest with
                | nil =>
                  simp only [sanitizeOptExprList, Except.ok.injEq, Prod.mk.injEq] at h3
                  rcases h3 with ⟨rfl, rfl⟩
                  obtain ⟨_, _, hpA, hpA', _⟩ :=
                    sanitizeExpr_props a hwf (fun v hv => heVars v (by simp [exprMentionsVar, exprMentionsVarOptList, hv])) h2
                  have ha := sanitizeExpr_eval_eq hwf hExt hs a
                    (fun v hv => heVars v (by simp [exprMentionsVar, exprMentionsVarOptList, hv])) h2
                  unfold evalPureExpr
                  simp only [evalExpr, bind, Except.bind]
                  rw [evalExpr_eq_evalPureExpr hpA', evalExpr_eq_evalPureExpr hpA, ha]
                | cons b? tail =>
                  cases h3' : r' with
                  | nil =>
                    cases b? with
                    | none =>
                      simp only [sanitizeOptExprList, bind, Except.bind] at h3
                      cases h4 : sanitizeOptExprList sa locals tail <;> simp [h4, h3'] at h3
                    | some b =>
                      simp only [sanitizeOptExprList, bind, Except.bind] at h3
                      cases h4 : sanitizeExpr sa locals b with
                      | error err => simp [h4] at h3
                      | ok p₄ =>
                        rcases p₄ with ⟨b', sb⟩
                        simp only [h4] at h3
                        cases h5 : sanitizeOptExprList sb locals tail <;> simp [h5, h3'] at h3
                  | cons _ _ => simp [evalPureExpr, evalExpr]
    | andThen =>
      simp only [sanitizeExpr, isPureIntrinsic, ↓reduceIte, bind, Except.bind] at h
      cases h1 : sanitizeOptExprList san locals args with
      | error err => simp [h1] at h
      | ok p₁ =>
        rcases p₁ with ⟨args', san₁⟩
        simp only [h1, Except.ok.injEq, Prod.mk.injEq] at h
        rcases h with ⟨rfl, rfl⟩
        unfold evalPureExpr
        simp only [evalExpr]
        rw [sanitizeShortCircuit_eval_eq hwf hExt hs true args heVars h1]
    | orElse =>
      simp only [sanitizeExpr, isPureIntrinsic, ↓reduceIte, bind, Except.bind] at h
      cases h1 : sanitizeOptExprList san locals args with
      | error err => simp [h1] at h
      | ok p₁ =>
        rcases p₁ with ⟨args', san₁⟩
        simp only [h1, Except.ok.injEq, Prod.mk.injEq] at h
        rcases h with ⟨rfl, rfl⟩
        unfold evalPureExpr
        simp only [evalExpr]
        rw [sanitizeShortCircuit_eval_eq hwf hExt hs false args heVars h1]
    | free | traceBegin | traceEnd | semaphoreInit | semaphoreSignal | semaphoreWait | waitFor =>
      simp [sanitizeExpr, isPureIntrinsic] at h
termination_by e => sizeOf e

theorem sanitizeLets_eval_eq {fnEnv : PureExprEnv} {san san₁ san₂ sanFull : Sanitizer}
    {locals locals' : List Var} {rootEnv sanEnv curEnv : Env}
    (hwf : san.WellFormed)
    (hExt : san₁.Extends sanFull)
    (hs : sanFull.EnvSoundAt fnEnv locals rootEnv sanEnv curEnv) :
    ∀ (lets : List (Var × Expr)) (body : Expr) {lets' : List (Var × Expr)} {body' : Expr},
      (∀ v, exprMentionsVarLets v lets = true → v.id < san.initVarId) →
      (∀ v, exprMentionsVar v body = true → v.id < san₁.initVarId) →
      sanitizeLets san locals lets = .ok (lets', locals', san₁) →
      sanitizeExpr san₁ locals' body = .ok (body', san₂) →
      san₂.Extends sanFull →
      ((do let (env', st') ← evalLetExprBindings fnEnv (fun _ => false) curEnv {} lets'
           evalExpr fnEnv (fun _ => false) env' st' body').map Prod.fst) =
      ((do let (env', st') ← evalLetExprBindings fnEnv (fun _ => false) rootEnv {} lets
           evalExpr fnEnv (fun _ => false) env' st' body).map Prod.fst)
  | [], body, lets', body', _, hbodyVars, h1, h2, hExt₂ => by
    simp only [sanitizeLets, Except.ok.injEq, Prod.mk.injEq] at h1
    rcases h1 with ⟨rfl, rfl, rfl⟩
    simp only [evalLetExprBindings, bind, Except.bind]
    exact sanitizeExpr_eval_eq hwf hExt₂ hs body hbodyVars h2
  | (sym, rhs) :: rest, body, lets', body', hletsVars, hbodyVars, h1, h2, hExt₂ => by
    simp only [sanitizeLets] at h1
    split at h1
    · simp at h1
    · rename_i hNotExt
      split at h1
      · simp at h1
      · rename_i hGe
        have hSymLt : sym.id < san.initVarId := Nat.lt_of_not_le hGe
        simp only [bind, Except.bind] at h1
        cases hr : sanitizeExpr san locals rhs with
        | error err => simp [hr] at h1
        | ok pr =>
          rcases pr with ⟨rhs', sanR⟩
          simp only [hr] at h1
          cases hrest : sanitizeLets sanR (sym :: locals) rest with
          | error err => simp [hrest] at h1
          | ok pt =>
            rcases pt with ⟨rest', locals'', sanT⟩
            simp only [hrest, Except.ok.injEq, Prod.mk.injEq] at h1
            rcases h1 with ⟨rfl, rfl, rfl⟩
            obtain ⟨hwfR, hextR, hpR, hpR', _⟩ :=
              sanitizeExpr_props rhs hwf (fun v hv => hletsVars v (by simp [exprMentionsVarLets, hv])) hr
            obtain ⟨_, hextT, _, _, _⟩ :=
              sanitizeLets_props rest hwfR (fun v hv => hextR.init_eq ▸ hletsVars v (by simp [exprMentionsVarLets, hv])) hrest
            have hrhsEq := sanitizeExpr_eval_eq hwf (hextT.trans hExt) hs rhs
              (fun v hv => hletsVars v (by simp [exprMentionsVarLets, hv])) hr
            simp only [evalLetExprBindings, bind, Except.bind]
            rw [evalExpr_eq_evalPureExpr hpR', evalExpr_eq_evalPureExpr hpR, hrhsEq]
            cases evalPureExpr fnEnv rootEnv rhs with
            | error err => rfl
            | ok val =>
              simp only [Except.map]
              have hSymLtFull : sym.id < sanFull.initVarId :=
                (hextR.trans (hextT.trans hExt)).init_eq ▸ hSymLt
              have hSymNotExtFull : sym ∉ sanFull.externalSyms :=
                (hextR.trans (hextT.trans hExt)).ext_eq ▸ hNotExt
              exact sanitizeLets_eval_eq hwfR hExt (hs.set_local hSymLtFull hSymNotExtFull val)
                rest body
                (fun v hv => hextR.init_eq ▸ hletsVars v (by simp [exprMentionsVarLets, hv]))
                hbodyVars hrest h2 hExt₂
termination_by lets body => sizeOf lets + sizeOf body

theorem sanitizeExprList_eval_eq {fnEnv : PureExprEnv} {san san' sanFull : Sanitizer}
    {locals : List Var} {rootEnv sanEnv curEnv : Env}
    (hwf : san.WellFormed)
    (hExt : san'.Extends sanFull)
    (hs : sanFull.EnvSoundAt fnEnv locals rootEnv sanEnv curEnv) :
    ∀ (args : List Expr) {args' : List Expr},
      (∀ v, exprMentionsVarList v args = true → v.id < san.initVarId) →
      sanitizeExprList san locals args = .ok (args', san') →
      evalIntExprList fnEnv (fun _ => false) curEnv {} args' =
        evalIntExprList fnEnv (fun _ => false) rootEnv {} args
  | [], args', _, h => by
    simp only [sanitizeExprList, Except.ok.injEq, Prod.mk.injEq] at h
    rcases h with ⟨rfl, rfl⟩; simp [evalIntExprList]
  | a :: rest, args', heVars, h => by
    simp only [sanitizeExprList, bind, Except.bind] at h
    cases h1 : sanitizeExpr san locals a with
    | error err => simp [h1] at h
    | ok p₁ =>
      rcases p₁ with ⟨a', san₁⟩
      simp only [h1] at h
      cases h2 : sanitizeExprList san₁ locals rest with
      | error err => simp [h2] at h
      | ok p₂ =>
        rcases p₂ with ⟨rest', san₂⟩
        simp only [h2, Except.ok.injEq, Prod.mk.injEq] at h
        rcases h with ⟨rfl, rfl⟩
        obtain ⟨hwf₁, hext₁, hpA, hpA', _⟩ :=
          sanitizeExpr_props a hwf (fun v hv => heVars v (by simp [exprMentionsVarList, hv])) h1
        obtain ⟨_, hext₂, _, _, _⟩ :=
          sanitizeExprList_props rest hwf₁ (fun v hv => hext₁.init_eq ▸ heVars v (by simp [exprMentionsVarList, hv])) h2
        have ha := sanitizeExpr_eval_eq hwf (hext₂.trans hExt) hs a
          (fun v hv => heVars v (by simp [exprMentionsVarList, hv])) h1
        have hrest := sanitizeExprList_eval_eq hwf₁ hExt hs rest
          (fun v hv => hext₁.init_eq ▸ heVars v (by simp [exprMentionsVarList, hv])) h2
        simp only [evalIntExprList, bind, Except.bind]
        rw [evalExpr_eq_evalPureExpr hpA', evalExpr_eq_evalPureExpr hpA, ha]
        cases evalPureExpr fnEnv rootEnv a with
        | error err => rfl
        | ok va =>
          simp only [Except.map]
          cases va with
          | int n => rw [hrest]
          | _ => rfl
termination_by args => sizeOf args

theorem sanitizeOptExprList_eval_eq {fnEnv : PureExprEnv} {san san' sanFull : Sanitizer}
    {locals : List Var} {rootEnv sanEnv curEnv : Env}
    (hwf : san.WellFormed)
    (hExt : san'.Extends sanFull)
    (hs : sanFull.EnvSoundAt fnEnv locals rootEnv sanEnv curEnv) :
    ∀ (args : List (Option Expr)) {args' : List (Option Expr)},
      (∀ v, exprMentionsVarOptList v args = true → v.id < san.initVarId) →
      sanitizeOptExprList san locals args = .ok (args', san') →
      evalOptIntExprList fnEnv (fun _ => false) curEnv {} args' =
        evalOptIntExprList fnEnv (fun _ => false) rootEnv {} args
  | [], args', _, h => by
    simp only [sanitizeOptExprList, Except.ok.injEq, Prod.mk.injEq] at h
    rcases h with ⟨rfl, rfl⟩; simp [evalOptIntExprList]
  | none :: rest, args', heVars, h => by
    simp only [sanitizeOptExprList, bind, Except.bind] at h
    cases h1 : sanitizeOptExprList san locals rest with
    | error err => simp [h1] at h
    | ok p₁ =>
      rcases p₁ with ⟨rest', san₁⟩
      simp only [h1, Except.ok.injEq, Prod.mk.injEq] at h
      rcases h with ⟨rfl, rfl⟩
      have hr := sanitizeOptExprList_eval_eq hwf hExt hs rest heVars h1
      simp only [evalOptIntExprList, bind, Except.bind, hr]
  | some a :: rest, args', heVars, h => by
    simp only [sanitizeOptExprList, bind, Except.bind] at h
    cases h1 : sanitizeExpr san locals a with
    | error err => simp [h1] at h
    | ok p₁ =>
      rcases p₁ with ⟨a', san₁⟩
      simp only [h1] at h
      cases h2 : sanitizeOptExprList san₁ locals rest with
      | error err => simp [h2] at h
      | ok p₂ =>
        rcases p₂ with ⟨rest', san₂⟩
        simp only [h2, Except.ok.injEq, Prod.mk.injEq] at h
        rcases h with ⟨rfl, rfl⟩
        obtain ⟨hwf₁, hext₁, hpA, hpA', _⟩ :=
          sanitizeExpr_props a hwf (fun v hv => heVars v (by simp [exprMentionsVarOptList, hv])) h1
        obtain ⟨_, hext₂, _, _, _⟩ :=
          sanitizeOptExprList_props rest hwf₁ (fun v hv => hext₁.init_eq ▸ heVars v (by simp [exprMentionsVarOptList, hv])) h2
        have ha := sanitizeExpr_eval_eq hwf (hext₂.trans hExt) hs a
          (fun v hv => heVars v (by simp [exprMentionsVarOptList, hv])) h1
        have hrest := sanitizeOptExprList_eval_eq hwf₁ hExt hs rest
          (fun v hv => hext₁.init_eq ▸ heVars v (by simp [exprMentionsVarOptList, hv])) h2
        simp only [evalOptIntExprList, bind, Except.bind]
        rw [evalExpr_eq_evalPureExpr hpA', evalExpr_eq_evalPureExpr hpA, ha]
        cases evalPureExpr fnEnv rootEnv a with
        | error err => rfl
        | ok va =>
          simp only [Except.map]
          cases va with
          | int n => rw [hrest]
          | _ => rfl
termination_by args => sizeOf args

theorem sanitizeShortCircuit_eval_eq {fnEnv : PureExprEnv} {san san' sanFull : Sanitizer}
    {locals : List Var} {rootEnv sanEnv curEnv : Env}
    (hwf : san.WellFormed)
    (hExt : san'.Extends sanFull)
    (hs : sanFull.EnvSoundAt fnEnv locals rootEnv sanEnv curEnv) (isAnd : Bool) :
    ∀ (args : List (Option Expr)) {args' : List (Option Expr)},
      (∀ v, exprMentionsVarOptList v args = true → v.id < san.initVarId) →
      sanitizeOptExprList san locals args = .ok (args', san') →
      evalShortCircuit fnEnv (fun _ => false) curEnv {} isAnd args' =
        evalShortCircuit fnEnv (fun _ => false) rootEnv {} isAnd args
  | [], args', _, h => by
    simp only [sanitizeOptExprList, Except.ok.injEq, Prod.mk.injEq] at h
    rcases h with ⟨rfl, rfl⟩; simp [evalShortCircuit]
  | none :: rest, args', _, h => by
    simp only [sanitizeOptExprList, bind, Except.bind] at h
    cases h1 : sanitizeOptExprList san locals rest with
    | error err => simp [h1] at h
    | ok p₁ =>
      rcases p₁ with ⟨rest', san₁⟩
      simp only [h1, Except.ok.injEq, Prod.mk.injEq] at h
      rcases h with ⟨rfl, rfl⟩; simp [evalShortCircuit]
  | some a :: rest, args', heVars, h => by
    simp only [sanitizeOptExprList, bind, Except.bind] at h
    cases h1 : sanitizeExpr san locals a with
    | error err => simp [h1] at h
    | ok p₁ =>
      rcases p₁ with ⟨a', san₁⟩
      simp only [h1] at h
      cases h2 : sanitizeOptExprList san₁ locals rest with
      | error err => simp [h2] at h
      | ok p₂ =>
        rcases p₂ with ⟨rest', san₂⟩
        simp only [h2, Except.ok.injEq, Prod.mk.injEq] at h
        rcases h with ⟨rfl, rfl⟩
        obtain ⟨hwf₁, hext₁, hpA, hpA', _⟩ :=
          sanitizeExpr_props a hwf (fun v hv => heVars v (by simp [exprMentionsVarOptList, hv])) h1
        obtain ⟨_, hext₂, _, _, _⟩ :=
          sanitizeOptExprList_props rest hwf₁ (fun v hv => hext₁.init_eq ▸ heVars v (by simp [exprMentionsVarOptList, hv])) h2
        have ha := sanitizeExpr_eval_eq hwf (hext₂.trans hExt) hs a
          (fun v hv => heVars v (by simp [exprMentionsVarOptList, hv])) h1
        have hrest := sanitizeShortCircuit_eval_eq hwf₁ hExt hs isAnd rest
          (fun v hv => hext₁.init_eq ▸ heVars v (by simp [exprMentionsVarOptList, hv])) h2
        simp only [evalShortCircuit, bind, Except.bind]
        rw [evalExpr_eq_evalPureExpr hpA', evalExpr_eq_evalPureExpr hpA, ha]
        cases evalPureExpr fnEnv rootEnv a with
        | error err => rfl
        | ok va =>
          simp only [Except.map]
          split
          · rfl
          · split
            · rfl
            · exact hrest
termination_by args => sizeOf args

end

theorem sanitizeExpr_evalPureInt_eq {fnEnv : PureExprEnv} {san san' sanFull : Sanitizer}
    {locals : List Var} {rootEnv sanEnv curEnv : Env}
    (hwf : san.WellFormed) (hExt : san'.Extends sanFull)
    (hs : sanFull.EnvSoundAt fnEnv locals rootEnv sanEnv curEnv)
    {e e' : Expr} (heVars : ∀ v, exprMentionsVar v e = true → v.id < san.initVarId)
    (h : sanitizeExpr san locals e = .ok (e', san')) :
    evalPureInt fnEnv curEnv e' = evalPureInt fnEnv rootEnv e := by
  unfold evalPureInt
  rw [sanitizeExpr_eval_eq hwf hExt hs e heVars h]

/-! ### Wrapper Lemmas for `sanitizeOptExpr`, `sanitizeInterval`, and `sanitizeBox` -/

theorem sanitizeOptExpr_props {san san' : Sanitizer} {locals : List Var}
    {o o' : Option Expr} (hwf : san.WellFormed)
    (hVars : ∀ e, o = some e → ∀ v, exprMentionsVar v e = true → v.id < san.initVarId)
    (h : sanitizeOptExpr san locals o = .ok (o', san')) :
    san'.WellFormed ∧ san.Extends san' ∧
    (∀ e', o' = some e' → isPureExpr e' = true ∧
      ∀ v, exprMentionsVar v e' = true → v.id < san'.nextVarId ∧ v ∉ san.externalSyms) := by
  cases o with
  | none =>
    simp only [sanitizeOptExpr, Except.ok.injEq, Prod.mk.injEq] at h
    rcases h with ⟨rfl, rfl⟩
    exact ⟨hwf, Sanitizer.Extends.refl _, by simp⟩
  | some e =>
    simp only [sanitizeOptExpr, bind, Except.bind] at h
    cases h1 : sanitizeExpr san locals e with
    | error err => simp [h1] at h
    | ok p =>
      rcases p with ⟨e', san₁⟩
      simp only [h1, Except.ok.injEq, Prod.mk.injEq] at h
      rcases h with ⟨rfl, rfl⟩
      obtain ⟨hwf₁, hext₁, _, hp', hv⟩ := sanitizeExpr_props e hwf (hVars e rfl) h1
      refine ⟨hwf₁, hext₁, ?_⟩
      intro x hx; simp only [Option.some.injEq] at hx; subst hx
      exact ⟨hp', fun v hvm => ⟨(hv v hvm).1, (hv v hvm).2.1⟩⟩

theorem sanitizeInterval_props {san san' : Sanitizer} {locals : List Var}
    {iv iv' : IntervalExpr} (hwf : san.WellFormed)
    (hMin : ∀ e, iv.min = some e → ∀ v, exprMentionsVar v e = true → v.id < san.initVarId)
    (hMax : ∀ e, iv.max = some e → ∀ v, exprMentionsVar v e = true → v.id < san.initVarId)
    (h : sanitizeInterval san locals iv = .ok (iv', san')) :
    san'.WellFormed ∧ san.Extends san' ∧
    (∀ e', iv'.min = some e' → isPureExpr e' = true ∧
      ∀ v, exprMentionsVar v e' = true → v.id < san'.nextVarId ∧ v ∉ san.externalSyms) ∧
    (∀ e', iv'.max = some e' → isPureExpr e' = true ∧
      ∀ v, exprMentionsVar v e' = true → v.id < san'.nextVarId ∧ v ∉ san.externalSyms) := by
  simp only [sanitizeInterval, bind, Except.bind] at h
  cases h1 : sanitizeOptExpr san locals iv.min with
  | error err => simp [h1] at h
  | ok p₁ =>
    rcases p₁ with ⟨lo?, san₁⟩
    simp only [h1] at h
    cases h2 : sanitizeOptExpr san₁ locals iv.max with
    | error err => simp [h2] at h
    | ok p₂ =>
      rcases p₂ with ⟨hi?, san₂⟩
      simp only [h2, Except.ok.injEq, Prod.mk.injEq] at h
      rcases h with ⟨rfl, rfl⟩
      obtain ⟨hwf₁, hext₁, hlo⟩ := sanitizeOptExpr_props hwf hMin h1
      obtain ⟨hwf₂, hext₂, hhi⟩ := sanitizeOptExpr_props hwf₁ (fun e he v hv => hext₁.init_eq ▸ hMax e he v hv) h2
      refine ⟨hwf₂, hext₁.trans hext₂, ?_, ?_⟩
      · intro e' he'
        obtain ⟨hp, hv⟩ := hlo e' he'
        exact ⟨hp, fun v hvm => ⟨Nat.lt_of_lt_of_le (hv v hvm).1 hext₂.next_le, (hv v hvm).2⟩⟩
      · intro e' he'
        obtain ⟨hp, hv⟩ := hhi e' he'
        exact ⟨hp, fun v hvm => ⟨(hv v hvm).1, hext₁.ext_eq ▸ (hv v hvm).2⟩⟩

theorem sanitizeInterval_evalPureInterval_eq {fnEnv : PureExprEnv}
    {san san' sanFull : Sanitizer} {locals : List Var} {rootEnv sanEnv curEnv : Env}
    (hwf : san.WellFormed) (hExt : san'.Extends sanFull)
    (hs : sanFull.EnvSoundAt fnEnv locals rootEnv sanEnv curEnv)
    {iv iv' : IntervalExpr}
    (hMin : ∀ e, iv.min = some e → ∀ v, exprMentionsVar v e = true → v.id < san.initVarId)
    (hMax : ∀ e, iv.max = some e → ∀ v, exprMentionsVar v e = true → v.id < san.initVarId)
    (h : sanitizeInterval san locals iv = .ok (iv', san')) :
    evalPureInterval fnEnv curEnv iv' = evalPureInterval fnEnv rootEnv iv := by
  simp only [sanitizeInterval, bind, Except.bind] at h
  cases h1 : sanitizeOptExpr san locals iv.min with
  | error err => simp [h1] at h
  | ok p₁ =>
    rcases p₁ with ⟨lo?, san₁⟩
    simp only [h1] at h
    cases h2 : sanitizeOptExpr san₁ locals iv.max with
    | error err => simp [h2] at h
    | ok p₂ =>
      rcases p₂ with ⟨hi?, san₂⟩
      simp only [h2, Except.ok.injEq, Prod.mk.injEq] at h
      rcases h with ⟨rfl, rfl⟩
      obtain ⟨hwf₁, hext₁, _⟩ := sanitizeOptExpr_props hwf hMin h1
      obtain ⟨_, hext₂, _⟩ := sanitizeOptExpr_props hwf₁ (fun e he v hv => hext₁.init_eq ▸ hMax e he v hv) h2
      rcases iv with ⟨mMin, mMax⟩
      simp only [evalPureInterval]
      cases mMin <;> cases mMax
      · simp only [sanitizeOptExpr, Except.ok.injEq, Prod.mk.injEq] at h1 h2
        rcases h1 with ⟨rfl, rfl⟩; rcases h2 with ⟨rfl, rfl⟩; rfl
      · rename_i eHi
        simp only [sanitizeOptExpr, Except.ok.injEq, Prod.mk.injEq] at h1
        rcases h1 with ⟨rfl, rfl⟩
        simp only [sanitizeOptExpr, bind, Except.bind] at h2
        cases h2' : sanitizeExpr san locals eHi with
        | error err => simp [h2'] at h2
        | ok q =>
          rcases q with ⟨eHi', s₂⟩
          simp only [h2', Except.ok.injEq, Prod.mk.injEq] at h2
          rcases h2 with ⟨rfl, rfl⟩
          have hEqHi := sanitizeExpr_evalPureInt_eq hwf hExt hs (hMax eHi rfl) h2'
          simp only [bind, Except.bind, hEqHi]
      · rename_i eLo
        simp only [sanitizeOptExpr, bind, Except.bind] at h1
        cases h1' : sanitizeExpr san locals eLo with
        | error err => simp [h1'] at h1
        | ok q =>
          rcases q with ⟨eLo', s₁⟩
          simp only [h1', Except.ok.injEq, Prod.mk.injEq] at h1
          rcases h1 with ⟨rfl, rfl⟩
          simp only [sanitizeOptExpr, Except.ok.injEq, Prod.mk.injEq] at h2
          rcases h2 with ⟨rfl, rfl⟩
          have hEqLo := sanitizeExpr_evalPureInt_eq hwf hExt hs (hMin eLo rfl) h1'
          simp only [bind, Except.bind, hEqLo]
      · rename_i eLo eHi
        simp only [sanitizeOptExpr, bind, Except.bind] at h1 h2
        cases h1' : sanitizeExpr san locals eLo with
        | error err => simp [h1'] at h1
        | ok q₁ =>
          rcases q₁ with ⟨eLo', s₁⟩
          simp only [h1', Except.ok.injEq, Prod.mk.injEq] at h1
          rcases h1 with ⟨rfl, rfl⟩
          cases h2' : sanitizeExpr s₁ locals eHi with
          | error err => simp [h2'] at h2
          | ok q₂ =>
            rcases q₂ with ⟨eHi', s₂⟩
            simp only [h2', Except.ok.injEq, Prod.mk.injEq] at h2
            rcases h2 with ⟨rfl, rfl⟩
            have hEqLo := sanitizeExpr_evalPureInt_eq hwf (hext₂.trans hExt) hs (hMin eLo rfl) h1'
            have hEqHi := sanitizeExpr_evalPureInt_eq hwf₁ hExt hs (fun v hv => hext₁.init_eq ▸ hMax eHi rfl v hv) h2'
            simp only [bind, Except.bind, hEqLo, hEqHi]

theorem sanitizeBox_props {san san' : Sanitizer} {locals : List Var} :
    ∀ {box box' : BoxExpr},
      san.WellFormed →
      (∀ iv ∈ box, (∀ e, iv.min = some e → ∀ v, exprMentionsVar v e = true → v.id < san.initVarId) ∧
                   (∀ e, iv.max = some e → ∀ v, exprMentionsVar v e = true → v.id < san.initVarId)) →
      sanitizeBox san locals box = .ok (box', san') →
      san'.WellFormed ∧ san.Extends san' ∧ box'.length = box.length ∧
      (∀ iv' ∈ box',
        (∀ e', iv'.min = some e' → isPureExpr e' = true ∧
          ∀ v, exprMentionsVar v e' = true → v.id < san'.nextVarId ∧ v ∉ san.externalSyms) ∧
        (∀ e', iv'.max = some e' → isPureExpr e' = true ∧
          ∀ v, exprMentionsVar v e' = true → v.id < san'.nextVarId ∧ v ∉ san.externalSyms))
  | [], box', hwf, _, h => by
    simp only [sanitizeBox, Except.ok.injEq, Prod.mk.injEq] at h
    rcases h with ⟨rfl, rfl⟩
    exact ⟨hwf, Sanitizer.Extends.refl _, rfl, by simp⟩
  | iv :: rest, box', hwf, hVars, h => by
    simp only [sanitizeBox, bind, Except.bind] at h
    cases h1 : sanitizeInterval san locals iv with
    | error err => simp [h1] at h
    | ok p₁ =>
      rcases p₁ with ⟨iv', san₁⟩
      simp only [h1] at h
      cases h2 : sanitizeBox san₁ locals rest with
      | error err => simp [h2] at h
      | ok p₂ =>
        rcases p₂ with ⟨rest', san₂⟩
        simp only [h2, Except.ok.injEq, Prod.mk.injEq] at h
        rcases h with ⟨rfl, rfl⟩
        obtain ⟨hMin, hMax⟩ := hVars iv List.mem_cons_self
        obtain ⟨hwf₁, hext₁, hlo₁, hhi₁⟩ := sanitizeInterval_props hwf hMin hMax h1
        obtain ⟨hwf₂, hext₂, hlen₂, hrest₂⟩ := sanitizeBox_props hwf₁ (fun j hj => by
          obtain ⟨jm, jM⟩ := hVars j (List.mem_cons_of_mem _ hj)
          exact ⟨fun e he v hv => hext₁.init_eq ▸ jm e he v hv,
                 fun e he v hv => hext₁.init_eq ▸ jM e he v hv⟩) h2
        refine ⟨hwf₂, hext₁.trans hext₂, by simp [hlen₂], ?_⟩
        intro j hj
        simp only [List.mem_cons] at hj
        rcases hj with rfl | hmem
        · exact ⟨fun e' he' => ⟨(hlo₁ e' he').1, fun v hv => ⟨Nat.lt_of_lt_of_le ((hlo₁ e' he').2 v hv).1 hext₂.next_le, ((hlo₁ e' he').2 v hv).2⟩⟩,
                 fun e' he' => ⟨(hhi₁ e' he').1, fun v hv => ⟨Nat.lt_of_lt_of_le ((hhi₁ e' he').2 v hv).1 hext₂.next_le, ((hhi₁ e' he').2 v hv).2⟩⟩⟩
        · obtain ⟨hlo, hhi⟩ := hrest₂ j hmem
          exact ⟨fun e' he' => ⟨(hlo e' he').1, fun v hv => ⟨((hlo e' he').2 v hv).1, hext₁.ext_eq ▸ ((hlo e' he').2 v hv).2⟩⟩,
                 fun e' he' => ⟨(hhi e' he').1, fun v hv => ⟨((hhi e' he').2 v hv).1, hext₁.ext_eq ▸ ((hhi e' he').2 v hv).2⟩⟩⟩

theorem sanitizeBox_evalPureBox_eq {fnEnv : PureExprEnv}
    {san san' sanFull : Sanitizer} {locals : List Var} {rootEnv sanEnv curEnv : Env}
    (hwf : san.WellFormed) (hExt : san'.Extends sanFull)
    (hs : sanFull.EnvSoundAt fnEnv locals rootEnv sanEnv curEnv) :
    ∀ {box box' : BoxExpr},
      (∀ iv ∈ box, (∀ e, iv.min = some e → ∀ v, exprMentionsVar v e = true → v.id < san.initVarId) ∧
                   (∀ e, iv.max = some e → ∀ v, exprMentionsVar v e = true → v.id < san.initVarId)) →
      sanitizeBox san locals box = .ok (box', san') →
      evalPureBox fnEnv curEnv box' = evalPureBox fnEnv rootEnv box
  | [], box', _, h => by
    simp only [sanitizeBox, Except.ok.injEq, Prod.mk.injEq] at h
    rcases h with ⟨rfl, rfl⟩; rfl
  | iv :: rest, box', hVars, h => by
    simp only [sanitizeBox, bind, Except.bind] at h
    cases h1 : sanitizeInterval san locals iv with
    | error err => simp [h1] at h
    | ok p₁ =>
      rcases p₁ with ⟨iv', san₁⟩
      simp only [h1] at h
      cases h2 : sanitizeBox san₁ locals rest with
      | error err => simp [h2] at h
      | ok p₂ =>
        rcases p₂ with ⟨rest', san₂⟩
        simp only [h2, Except.ok.injEq, Prod.mk.injEq] at h
        rcases h with ⟨rfl, rfl⟩
        obtain ⟨hMin, hMax⟩ := hVars iv List.mem_cons_self
        obtain ⟨hwf₁, hext₁, _, _⟩ := sanitizeInterval_props hwf hMin hMax h1
        obtain ⟨_, hext₂, _, _⟩ := sanitizeBox_props hwf₁ (fun j hj => by
          obtain ⟨jm, jM⟩ := hVars j (List.mem_cons_of_mem _ hj)
          exact ⟨fun e he v hv => hext₁.init_eq ▸ jm e he v hv,
                 fun e he v hv => hext₁.init_eq ▸ jM e he v hv⟩) h2
        have hivEq := sanitizeInterval_evalPureInterval_eq hwf (hext₂.trans hExt) hs hMin hMax h1
        have hrestEq := sanitizeBox_evalPureBox_eq hwf₁ hExt hs (fun j hj => by
          obtain ⟨jm, jM⟩ := hVars j (List.mem_cons_of_mem _ hj)
          exact ⟨fun e he v hv => hext₁.init_eq ▸ jm e he v hv,
                 fun e he v hv => hext₁.init_eq ▸ jM e he v hv⟩) h2
        simp only [evalPureBox, List.mapM_cons, bind, Except.bind, pure, Except.pure, hivEq]
        cases evalPureInterval fnEnv rootEnv iv with
        | error err => rfl
        | ok ivVal =>
          simp only [evalPureBox] at hrestEq
          rw [hrestEq]

end Slinky.Builder
