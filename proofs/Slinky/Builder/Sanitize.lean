/-
External buffer metadata sanitization (`sanitize_user_exprs` in `slinky/builder/pipeline.cc`).

Lifts every reference to external buffer metadata (`bufField`, `bufferAt`, `bufferSizeBytes`,
`validateBuffer`) in user expressions into fresh root `let` bindings strictly above
`specMaxVarId`, so subsequent `crop_dim` / `crop_buffer` / `slice_buffer` statements inside
loops can never alter the meaning of user bounds, steps, elemSizes, or scalar arguments.
-/

module

public import Slinky.Builder.Fresh
public import Slinky.Builder.Tactics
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
    (hext : ∀ x ∈ ext, x.id < startId) : (Sanitizer.init ext startId).WellFormed :=
  ⟨Nat.le_refl _, hext, by simp [init], by simp [init]⟩

theorem addReplacement_wellFormed {san : Sanitizer} (hwf : san.WellFormed)
    {rhs : Expr} (hp : isPureExpr rhs = true)
    (hvars : ∀ v, exprMentionsVar v rhs = true → v.id < san.nextVarId) :
    (san.addReplacement rhs).2.WellFormed := by
  refine ⟨by have := hwf.init_le; simp [addReplacement]; omega, hwf.ext_lt, fun p hpMem => ?_, ?_⟩
  · simp only [addReplacement, List.mem_append, List.mem_singleton] at hpMem
    rcases hpMem with hold | rfl
    · obtain ⟨h1, h2, h3, h4⟩ := hwf.repl_bounds p hold; exact ⟨h1, by simp [addReplacement]; omega, h3, h4⟩
    · exact ⟨hwf.init_le, by simp [addReplacement], hp, hvars⟩
  · simp only [addReplacement, List.map_append, List.map_cons, List.map_nil, List.pairwise_append, List.mem_map, List.mem_singleton]
    exact ⟨hwf.repl_sorted, List.pairwise_singleton _ _, fun _ ⟨p, hp, hpa⟩ _ hb => hpa ▸ hb ▸ (hwf.repl_bounds p hp).2.1⟩

/-- Extension order on `Sanitizer`: `san'` preserves `externalSyms` and `initVarId`,
    advances `nextVarId`, and keeps all replacements from `san`. -/
structure Extends (san san' : Sanitizer) : Prop where
  ext_eq   : san'.externalSyms = san.externalSyms
  init_eq  : san'.initVarId = san.initVarId
  next_le  : san.nextVarId ≤ san'.nextVarId
  repl_sub : ∀ p ∈ san.replacements, p ∈ san'.replacements

theorem Extends.refl (san : Sanitizer) : san.Extends san := ⟨rfl, rfl, Nat.le_refl _, fun _ h => h⟩

theorem Extends.trans {s₁ s₂ s₃ : Sanitizer} (h12 : s₁.Extends s₂) (h23 : s₂.Extends s₃) : s₁.Extends s₃ :=
  ⟨h23.ext_eq.trans h12.ext_eq, h23.init_eq.trans h12.init_eq,
   Nat.le_trans h12.next_le h23.next_le, fun p hp => h23.repl_sub p (h12.repl_sub p hp)⟩

theorem addReplacement_extends (san : Sanitizer) (rhs : Expr) : san.Extends (san.addReplacement rhs).2 :=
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
      (do let (env₁, st₁) ← evalLetExprBindings fnEnv td env st l₁
          evalLetExprBindings fnEnv td env₁ st₁ l₂) := by
  induction l₁ generalizing env st with
  | nil => simp [evalLetExprBindings, bind, Except.bind]
  | cons hd rest ih =>
    rcases hd with ⟨v, e⟩; simp only [List.cons_append, evalLetExprBindings, bind, Except.bind]
    cases evalExpr fnEnv td env st e with | error _ => rfl | ok p => exact ih (env.set v p.1) p.2

theorem evalLetExprBindings_preserves_not_mem (fnEnv : PureExprEnv) (td : TaskId → Bool)
    {env env' : Env} {st st' : RuntimeState} {lets : List (Var × Expr)}
    (h : evalLetExprBindings fnEnv td env st lets = .ok (env', st'))
    {v : Var} (hnot : ∀ p ∈ lets, p.1 ≠ v) : env' v = env v := by
  induction lets generalizing env st with
  | nil => simp only [evalLetExprBindings] at h; peel_monad at h; rw [← h.1]
  | cons hd rest ih =>
    rcases hd with ⟨x, e⟩; simp only [evalLetExprBindings] at h; peel_monad at h
    rcases h with ⟨⟨val, _⟩, _, hrest⟩
    rw [ih hrest (fun q hq => hnot q (.tail _ hq)), Env.set_ne env val (Ne.symm (hnot (x, e) List.mem_cons_self))]

/-- If `san.WellFormed` and `evalLetExprBindings` succeeds on `san.replacements` yielding `sanEnv`,
    then `st' = st`, `sanEnv` agrees with `rootEnv` on all `< initVarId`, and every replacement
    LHS holds its exact `evalPureExpr` in `sanEnv`. -/
theorem evalSanitizerReplacements_props {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {san : Sanitizer} (hwf : san.WellFormed)
    {rootEnv sanEnv : Env} {st st' : RuntimeState}
    (hEval : evalLetExprBindings fnEnv td rootEnv st san.replacements = .ok (sanEnv, st')) :
    st' = st ∧ (∀ v : Var, v.id < san.initVarId → sanEnv v = rootEnv v) ∧
    (∀ p ∈ san.replacements, ∃ val, sanEnv p.1 = some val ∧ evalPureExpr fnEnv sanEnv p.2 = .ok val) := by
  have hPureAll : isPureExprLets san.replacements = true := by
    suffices ∀ l, (∀ p ∈ l, isPureExpr p.2 = true) → isPureExprLets l = true from this _ fun p hp => (hwf.repl_bounds p hp).2.2.1
    intro l; induction l with
    | nil => intro _; rfl
    | cons hd _ ih => intro hl; simp [isPureExprLets, hl hd List.mem_cons_self, ih fun q hq => hl q (.tail _ hq)]
  refine ⟨by have h := hEval; rw [evalLetExprBindings_of_isPure fnEnv td (fun _ => false) rootEnv st {} san.replacements hPureAll] at h
             peel_monad at h; obtain ⟨_, _, _, h2⟩ := h; exact h2.symm,
    fun v hv => evalLetExprBindings_preserves_not_mem fnEnv td hEval fun p hp heq => by have := (hwf.repl_bounds p hp).1; var_omega,
    fun ⟨pv, pe⟩ hpMem => ?_⟩
  obtain ⟨l₁, l₂, hsplit⟩ := List.append_of_mem hpMem
  have hEvalSplit := hEval
  rw [hsplit, evalLetExprBindings_append] at hEvalSplit; simp only [evalLetExprBindings] at hEvalSplit
  peel_monad at hEvalSplit; rcases hEvalSplit with ⟨⟨env₁, _⟩, _, ⟨val, _⟩, h2, hEvalSplit⟩; dsimp only at *
  have hSorted := hwf.repl_sorted; rw [hsplit, List.map_append, List.map_cons, List.pairwise_append] at hSorted
  have hNotL₂ : ∀ w : Var, w.id ≤ pv.id → ∀ q ∈ l₂, q.1 ≠ w := fun w hw q hq heq => by
    have := (List.pairwise_cons.mp hSorted.2.1).1 _ (List.mem_map.mpr ⟨q, hq, rfl⟩); var_omega
  refine ⟨val, by rw [evalLetExprBindings_preserves_not_mem fnEnv td hEvalSplit (hNotL₂ pv (Nat.le_refl _))]; simp, ?_⟩
  obtain ⟨_, _, hPureP, hVarsP⟩ := hwf.repl_bounds (pv, pe) hpMem
  rw [evalExpr_eq_evalPureExpr hPureP] at h2; peel_monad at h2; obtain ⟨val', hpe, hveq, _⟩ := h2
  rw [evalPureExpr_agreeOn fnEnv pe fun v hv => by
    have hvLt := hVarsP v hv
    rw [evalLetExprBindings_preserves_not_mem fnEnv td hEvalSplit (hNotL₂ v (Nat.le_of_lt hvLt)),
        Env.set_ne env₁ val (by var_omega)], hpe, hveq]

/-! ### Private Combinators & Inversion Helpers -/

local macro "unfold_san " h:ident " => " pat:rcasesPat : tactic =>
  `(tactic| (
    simp only [sanitizeExpr, sanitizeLets, sanitizeOptExprList, sanitizeExprList,
      isPureIntrinsic, ↓reduceIte] at $h:ident
    peel_monad at $h:ident
    rcases $h:ident with $pat
    try dsimp only at *))

private theorem vars_or {n : Nat} {m₁ m₂ : Var → Bool} (h : ∀ v, (m₁ v || m₂ v) = true → v.id < n) :
    (∀ v, m₁ v = true → v.id < n) ∧ (∀ v, m₂ v = true → v.id < n) :=
  ⟨fun v hv => h v (by simp [hv]), fun v hv => h v (by simp [hv])⟩

private def SanStepProps (san san' : Sanitizer) (pOrig pSan : Bool) (mOrig mSan : Var → Bool) : Prop :=
  san'.WellFormed ∧ san.Extends san' ∧ pOrig = true ∧ pSan = true ∧
  (∀ v, mSan v = true → v.id < san'.nextVarId ∧ v ∉ san.externalSyms ∧
    ((v.id < san.initVarId ∧ mOrig v = true) ∨ ∃ rhs, (v, rhs) ∈ san'.replacements))

private theorem sanStepProps_seq {san san₁ san₂ : Sanitizer} {p₁ p₁' p₂ p₂' : Bool} {m₁ m₁' m₂ m₂' : Var → Bool}
    (h₁ : SanStepProps san san₁ p₁ p₁' m₁ m₁') (h₂ : SanStepProps san₁ san₂ p₂ p₂' m₂ m₂') :
    SanStepProps san san₂ (p₁ && p₂) (p₁' && p₂') (fun v => m₁ v || m₂ v) (fun v => m₁' v || m₂' v) := by
  obtain ⟨_, hext₁, hp₁, hp₁', hv₁⟩ := h₁; obtain ⟨hwf₂, hext₂, hp₂, hp₂', hv₂⟩ := h₂
  refine ⟨hwf₂, hext₁.trans hext₂, by simp [hp₁, hp₂], by simp [hp₁', hp₂'], fun v hv => ?_⟩
  simp_bool at hv
  rcases hv with h | h
  · obtain ⟨hlt, hne, hs⟩ := hv₁ v h
    exact ⟨Nat.lt_of_lt_of_le hlt hext₂.next_le, hne,
      hs.elim (fun ⟨h0, hm⟩ => Or.inl ⟨h0, by simp [hm]⟩) (fun ⟨r, hr⟩ => Or.inr ⟨r, hext₂.repl_sub _ hr⟩)⟩
  · obtain ⟨hlt, hne, hs⟩ := hv₂ v h
    exact ⟨hlt, hext₁.ext_eq ▸ hne, hs.elim (fun ⟨h0, hm⟩ => Or.inl ⟨hext₁.init_eq ▸ h0, by simp [hm]⟩) Or.inr⟩

private theorem sanStepProps_addRepl {san san₁ : Sanitizer} {e rhs : Expr}
    (hwf : san.WellFormed) (hwf₁ : san₁.WellFormed) (hext₁ : san.Extends san₁)
    (hpOrig : isPureExpr e = true) (hpRhs : isPureExpr rhs = true)
    (hRhsVars : ∀ v, exprMentionsVar v rhs = true → v.id < san₁.nextVarId) :
    SanStepProps san (san₁.addReplacement rhs).2 (isPureExpr e) (isPureExpr (.var (san₁.addReplacement rhs).1))
      (exprMentionsVar · e) (exprMentionsVar · (.var (san₁.addReplacement rhs).1)) := by
  refine ⟨Sanitizer.addReplacement_wellFormed hwf₁ hpRhs hRhsVars,
    hext₁.trans (Sanitizer.addReplacement_extends _ _), hpOrig, rfl, fun v hv => ?_⟩
  simp only [Sanitizer.addReplacement, exprMentionsVar, beq_iff_eq] at hv; subst hv
  refine ⟨by simp [Sanitizer.addReplacement], fun hExt => ?_, Or.inr ⟨rhs, by simp [Sanitizer.addReplacement]⟩⟩
  have h1 := hwf.ext_lt _ hExt; have := hwf.init_le; have := hext₁.next_le; dsimp at h1; omega

private theorem sanitizeExpr_bufferAt_inv {san san' : Sanitizer} {locals : List Var} {args : List (Option Expr)} {e' : Expr}
    (h : sanitizeExpr san locals (.intrinsic .bufferAt args) = .ok (e', san')) :
    ∃ sym rest cs san₁, args = some (.var sym) :: rest ∧ sym ∈ san.externalSyms ∧
      optListMentionsAny locals rest = false ∧ sanitizeOptExprList san locals rest = .ok (cs, san₁) ∧
      e' = .var (san₁.addReplacement (.intrinsic .bufferAt (some (.var sym) :: cs))).1 ∧
      san' = (san₁.addReplacement (.intrinsic .bufferAt (some (.var sym) :: cs))).2 := by
  rcases args with _ | ⟨_ | a, rest⟩ <;> first | (solve | simp [sanitizeExpr] at h) | cases a with
    | var sym =>
      simp only [sanitizeExpr] at h; split at h
      · split at h
        · simp at h
        · rename_i hE hL; peel_monad at h; rcases h with ⟨⟨cs, s₁⟩, h1, rfl, rfl⟩
          exact ⟨sym, rest, cs, s₁, rfl, hE, Bool.eq_false_iff.mpr hL, h1, rfl, rfl⟩
      · simp at h
    | _ => simp [sanitizeExpr] at h

private theorem sanitizeExpr_singleBuf_inv {san san' : Sanitizer} {locals : List Var}
    {fn : Intrinsic} (hfn : fn = .bufferSizeBytes ∨ fn = .validateBuffer)
    {args : List (Option Expr)} {e' : Expr} (h : sanitizeExpr san locals (.intrinsic fn args) = .ok (e', san')) :
    ∃ sym, args = [some (.var sym)] ∧ sym ∈ san.externalSyms ∧
      e' = .var (san.addReplacement (.intrinsic fn [some (.var sym)])).1 ∧
      san' = (san.addReplacement (.intrinsic fn [some (.var sym)])).2 := by
  rcases hfn with rfl | rfl <;> (
    rcases args with _ | ⟨_ | a, _ | _⟩ <;> first | (solve | simp [sanitizeExpr] at h) | cases a with
      | var sym =>
        simp only [sanitizeExpr] at h; split at h
        · rename_i hE; peel_monad at h; rcases h with ⟨rfl, rfl⟩; exact ⟨sym, rfl, hE, rfl, rfl⟩
        · simp at h
      | _ => simp [sanitizeExpr] at h)

/-! ### Structural Properties of `sanitizeExpr` -/

mutual

theorem sanitizeExpr_props {san san' : Sanitizer} {locals : List Var} :
    ∀ (e : Expr) {e' : Expr}, san.WellFormed →
      (∀ v, exprMentionsVar v e = true → v.id < san.initVarId) →
      sanitizeExpr san locals e = .ok (e', san') →
      san'.WellFormed ∧ san.Extends san' ∧ isPureExpr e = true ∧ isPureExpr e' = true ∧
      (∀ v, exprMentionsVar v e' = true → v.id < san'.nextVarId ∧ v ∉ san.externalSyms ∧
        ((v.id < san.initVarId ∧ exprMentionsVar v e = true) ∨ ∃ rhs, (v, rhs) ∈ san'.replacements))
  | .var sym, _, hwf, heVars, h => by
    simp only [sanitizeExpr] at h; split at h; · simp at h
    rename_i hnot; peel_monad at h; rcases h with ⟨rfl, rfl⟩
    refine ⟨hwf, .refl _, rfl, rfl, fun v hv => ?_⟩
    simp only [exprMentionsVar, beq_iff_eq] at hv; subst hv
    have hlt := heVars v (by simp [exprMentionsVar])
    exact ⟨Nat.lt_of_lt_of_le hlt hwf.init_le, hnot, Or.inl ⟨hlt, by simp [exprMentionsVar]⟩⟩
  | .bufField _ _, _, hwf, heVars, h => by
    simp only [sanitizeExpr] at h; split at h
    · peel_monad at h; rcases h with ⟨rfl, rfl⟩
      exact sanStepProps_addRepl hwf hwf (.refl _) rfl rfl fun v hv => by
        simp only [exprMentionsVar, beq_iff_eq] at hv; subst hv
        exact Nat.lt_of_lt_of_le (heVars _ (by simp [exprMentionsVar])) hwf.init_le
    · simp at h
  | .const _, _, hwf, _, h | .constBuf _, _, hwf, _, h => by
    unfold_san h => ⟨rfl, rfl⟩; exact ⟨hwf, .refl _, rfl, rfl, by simp [exprMentionsVar]⟩
  | .letE lets body, _, hwf, heVars, h => by
    unfold_san h => ⟨⟨_, _, _⟩, h1, ⟨_, _⟩, h2, rfl, rfl⟩
    obtain ⟨hvL, hvB⟩ := vars_or heVars; have hL := sanitizeLets_props lets hwf hvL h1
    exact sanStepProps_seq hL (sanitizeExpr_props body hL.1 (hL.2.1.init_eq ▸ hvB) h2)
  | .binOp _ a b, _, hwf, heVars, h => by
    unfold_san h => ⟨⟨_, _⟩, h1, ⟨_, _⟩, h2, rfl, rfl⟩
    obtain ⟨hvA, hvB⟩ := vars_or heVars; have hA := sanitizeExpr_props a hwf hvA h1
    exact sanStepProps_seq hA (sanitizeExpr_props b hA.1 (hA.2.1.init_eq ▸ hvB) h2)
  | .not a, _, hwf, heVars, h => by
    unfold_san h => ⟨⟨a', _⟩, h1, rfl, rfl⟩; exact sanitizeExpr_props a (e' := a') hwf heVars h1
  | .select c t f, _, hwf, heVars, h => by
    unfold_san h => ⟨⟨_, _⟩, h1, ⟨_, _⟩, h2, ⟨_, _⟩, h3, rfl, rfl⟩
    obtain ⟨hvCT, hvF⟩ := vars_or heVars; obtain ⟨hvC, hvT⟩ := vars_or hvCT
    have hC := sanitizeExpr_props c hwf hvC h1; have hT := sanitizeExpr_props t hC.1 (hC.2.1.init_eq ▸ hvT) h2
    exact sanStepProps_seq (sanStepProps_seq hC hT) (sanitizeExpr_props f hT.1 ((hC.2.1.trans hT.2.1).init_eq ▸ hvF) h3)
  | .call _ args, _, hwf, heVars, h => by
    unfold_san h => ⟨⟨args', _⟩, h1, rfl, rfl⟩; exact sanitizeExprList_props args (args' := args') hwf heVars h1
  | .intrinsic fn args, _, hwf, heVars, h => by
    cases fn with
    | bufferAt =>
      obtain ⟨sym, rest, coordArgs', san₁, rfl, _, _, h1, rfl, rfl⟩ := sanitizeExpr_bufferAt_inv h
      obtain ⟨hvS, hvR⟩ := vars_or heVars
      obtain ⟨hwf₁, hext₁, hpR, hpR', hv₁⟩ := sanitizeOptExprList_props rest hwf hvR h1
      refine sanStepProps_addRepl hwf hwf₁ hext₁
        (by simp [isPureExpr, isPureIntrinsic, isPureExprOptList, hpR])
        (by simp [isPureExpr, isPureIntrinsic, isPureExprOptList, hpR']) fun v hv => ?_
      simp only [exprMentionsVar, exprMentionsVarOptList, Bool.or_eq_true, beq_iff_eq] at hv
      rcases hv with rfl | hr
      · exact Nat.lt_of_lt_of_le (hext₁.init_eq ▸ hvS v (by simp [exprMentionsVar])) hwf₁.init_le
      · exact (hv₁ v hr).1
    | bufferSizeBytes | validateBuffer =>
      obtain ⟨sym, rfl, _, rfl, rfl⟩ := sanitizeExpr_singleBuf_inv (by simp) h
      exact sanStepProps_addRepl hwf hwf (.refl _) (by rfl) (by rfl) fun v hv => by
        simp only [exprMentionsVar, exprMentionsVarOptList, Bool.or_false, beq_iff_eq] at hv; subst hv
        exact Nat.lt_of_lt_of_le (heVars _ (by simp [exprMentionsVar, exprMentionsVarOptList])) hwf.init_le
    | abs | andThen | orElse =>
      unfold_san h => ⟨⟨_, _⟩, h1, rfl, rfl⟩
      obtain ⟨hwf₁, hext₁, hpA, hpA', hv₁⟩ := sanitizeOptExprList_props args hwf heVars h1
      exact ⟨hwf₁, hext₁, by simp [isPureExpr, isPureIntrinsic, hpA], by simp [isPureExpr, isPureIntrinsic, hpA'], hv₁⟩
    | free | traceBegin | traceEnd | semaphoreInit | semaphoreSignal | semaphoreWait | waitFor =>
      simp [sanitizeExpr, isPureIntrinsic] at h
termination_by e => sizeOf e

theorem sanitizeLets_props {san san' : Sanitizer} {locals locals' : List Var} :
    ∀ (lets : List (Var × Expr)) {lets' : List (Var × Expr)}, san.WellFormed →
      (∀ v, exprMentionsVarLets v lets = true → v.id < san.initVarId) →
      sanitizeLets san locals lets = .ok (lets', locals', san') →
      san'.WellFormed ∧ san.Extends san' ∧ isPureExprLets lets = true ∧ isPureExprLets lets' = true ∧
      (∀ v, exprMentionsVarLets v lets' = true → v.id < san'.nextVarId ∧ v ∉ san.externalSyms ∧
        ((v.id < san.initVarId ∧ exprMentionsVarLets v lets = true) ∨ ∃ rhs, (v, rhs) ∈ san'.replacements))
  | [], _, hwf, _, h => by unfold_san h => ⟨rfl, rfl, rfl⟩; exact ⟨hwf, .refl _, rfl, rfl, by simp [exprMentionsVarLets]⟩
  | (_, rhs) :: rest, _, hwf, heVars, h => by
    simp only [sanitizeLets] at h; split at h; · simp at h
    split at h; · simp at h
    peel_monad at h; rcases h with ⟨⟨_, _⟩, h1, ⟨_, _, _⟩, h2, rfl, rfl, rfl⟩; dsimp only at *
    obtain ⟨hvR, hvT⟩ := vars_or heVars; have hR := sanitizeExpr_props rhs hwf hvR h1
    exact sanStepProps_seq hR (sanitizeLets_props rest hR.1 (hR.2.1.init_eq ▸ hvT) h2)
termination_by lets => sizeOf lets

theorem sanitizeOptExprList_props {san san' : Sanitizer} {locals : List Var} :
    ∀ (args : List (Option Expr)) {args' : List (Option Expr)}, san.WellFormed →
      (∀ v, exprMentionsVarOptList v args = true → v.id < san.initVarId) →
      sanitizeOptExprList san locals args = .ok (args', san') →
      san'.WellFormed ∧ san.Extends san' ∧ isPureExprOptList args = true ∧ isPureExprOptList args' = true ∧
      (∀ v, exprMentionsVarOptList v args' = true → v.id < san'.nextVarId ∧ v ∉ san.externalSyms ∧
        ((v.id < san.initVarId ∧ exprMentionsVarOptList v args = true) ∨ ∃ rhs, (v, rhs) ∈ san'.replacements))
  | [], _, hwf, _, h => by unfold_san h => ⟨rfl, rfl⟩; exact ⟨hwf, .refl _, rfl, rfl, by simp [exprMentionsVarOptList]⟩
  | none :: rest, _, hwf, heVars, h => by
    unfold_san h => ⟨⟨rest', _⟩, h1, rfl, rfl⟩; exact sanitizeOptExprList_props rest (args' := rest') hwf heVars h1
  | some a :: rest, _, hwf, heVars, h => by
    unfold_san h => ⟨⟨_, _⟩, h1, ⟨_, _⟩, h2, rfl, rfl⟩
    obtain ⟨hvA, hvR⟩ := vars_or heVars; have hA := sanitizeExpr_props a hwf hvA h1
    exact sanStepProps_seq hA (sanitizeOptExprList_props rest hA.1 (hA.2.1.init_eq ▸ hvR) h2)
termination_by args => sizeOf args

theorem sanitizeExprList_props {san san' : Sanitizer} {locals : List Var} :
    ∀ (args : List Expr) {args' : List Expr}, san.WellFormed →
      (∀ v, exprMentionsVarList v args = true → v.id < san.initVarId) →
      sanitizeExprList san locals args = .ok (args', san') →
      san'.WellFormed ∧ san.Extends san' ∧ isPureExprList args = true ∧ isPureExprList args' = true ∧
      (∀ v, exprMentionsVarList v args' = true → v.id < san'.nextVarId ∧ v ∉ san.externalSyms ∧
        ((v.id < san.initVarId ∧ exprMentionsVarList v args = true) ∨ ∃ rhs, (v, rhs) ∈ san'.replacements))
  | [], _, hwf, _, h => by unfold_san h => ⟨rfl, rfl⟩; exact ⟨hwf, .refl _, rfl, rfl, by simp [exprMentionsVarList]⟩
  | a :: rest, _, hwf, heVars, h => by
    unfold_san h => ⟨⟨_, _⟩, h1, ⟨_, _⟩, h2, rfl, rfl⟩
    obtain ⟨hvA, hvR⟩ := vars_or heVars; have hA := sanitizeExpr_props a hwf hvA h1
    exact sanStepProps_seq hA (sanitizeExprList_props rest hA.1 (hA.2.1.init_eq ▸ hvR) h2)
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
  exact ⟨hwf, by simp, hCurRoot, fun v hv _ => hSanRoot v hv, fun p hp =>
    let ⟨val, hsp, hev⟩ := hSanProps p hp; ⟨val, hCurRepl p hp ▸ hsp, hsp, hev⟩⟩

theorem Sanitizer.EnvSoundAt.set_local {fnEnv : PureExprEnv} {san : Sanitizer}
    {locals : List Var} {rootEnv sanEnv curEnv : Env}
    (hs : san.EnvSoundAt fnEnv locals rootEnv sanEnv curEnv)
    {v : Var} (hvLt : v.id < san.initVarId) (hvNotExt : v ∉ san.externalSyms) (val : RuntimeVal) :
    san.EnvSoundAt fnEnv (v :: locals) (rootEnv.set v val) sanEnv (curEnv.set v val) := by
  obtain ⟨hwf, hExtLoc, hCurRoot, hSanRoot, hRepl⟩ := hs
  refine ⟨hwf,
    fun x hx hm => (List.mem_cons.mp hm).elim (fun h => hvNotExt (h ▸ hx)) (hExtLoc x hx),
    fun w hwLt hwNotExt => by by_cases h : w = v <;> [(subst h; simp); simp [Env.set_ne _ _ h, hCurRoot w hwLt hwNotExt]],
    fun w hwLt hwNotLoc => by
      rw [Env.set_ne _ _ (fun heq : w = v => hwNotLoc (heq ▸ List.mem_cons_self))]
      exact hSanRoot w hwLt fun h => hwNotLoc (.tail _ h),
    fun p hp => by
      obtain ⟨pv, hcp, hsp, hev⟩ := hRepl p hp; have := (hwf.repl_bounds p hp).1
      exact ⟨pv, by rw [Env.set_ne _ _ (by var_omega)]; exact hcp, hsp, hev⟩⟩

section
variable {fnEnv : PureExprEnv}

private theorem pure_bind_congr {α : Type} {e₁ e₂ : Env} {a' a : Expr}
    (hp' : isPureExpr a' = true) (hp : isPureExpr a = true)
    (heq : evalPureExpr fnEnv e₁ a' = evalPureExpr fnEnv e₂ a)
    {f₁ f₂ : RuntimeVal × RuntimeState → Except EvalError α} (hf : ∀ v, f₁ (v, {}) = f₂ (v, {})) :
    (evalExpr fnEnv (fun _ => false) e₁ {} a' >>= f₁) = (evalExpr fnEnv (fun _ => false) e₂ {} a >>= f₂) := by
  rw [evalExpr_eq_evalPureExpr hp', evalExpr_eq_evalPureExpr hp, heq]
  cases evalPureExpr fnEnv e₂ a <;> simp [Except.map, bind, Except.bind, hf]

private theorem eval_lifted_eq {sanFull : Sanitizer} {locals : List Var} {rootEnv sanEnv curEnv : Env}
    (hs : sanFull.EnvSoundAt fnEnv locals rootEnv sanEnv curEnv) {gv : Var} {rhs orig : Expr}
    (hMem : (gv, rhs) ∈ sanFull.replacements) (hEq : evalPureExpr fnEnv sanEnv rhs = evalPureExpr fnEnv rootEnv orig) :
    evalPureExpr fnEnv curEnv (.var gv) = evalPureExpr fnEnv rootEnv orig := by
  obtain ⟨val, hcv, _, hval⟩ := hs.2.2.2.2 _ hMem; rw [← hEq, hval]; simp [evalPureExpr, evalExpr, hcv, Except.map]

private theorem eval_lifted_extSym {san sanFull : Sanitizer} {locals : List Var} {rootEnv sanEnv curEnv : Env}
    {orig : Expr} (hExt : (san.addReplacement orig).2.Extends sanFull)
    (hs : sanFull.EnvSoundAt fnEnv locals rootEnv sanEnv curEnv) {sym : Var} (hExtSym : sym ∈ san.externalSyms)
    (hOnlySym : ∀ v, exprMentionsVar v orig = true → v = sym) (hSymLt : sym.id < san.initVarId) :
    evalPureExpr fnEnv curEnv (.var (san.addReplacement orig).1) = evalPureExpr fnEnv rootEnv orig :=
  eval_lifted_eq hs (hExt.repl_sub _ (by simp [Sanitizer.addReplacement]))
    (evalPureExpr_agreeOn fnEnv orig fun v hv => by
      have hvs := hOnlySym v hv; subst hvs; exact hs.2.2.2.1 v (hExt.init_eq ▸ hSymLt) (hs.2.1 v (hExt.ext_eq ▸ hExtSym)))

private theorem sanitizeOptExprList_eq_nil_iff {san san' : Sanitizer} {locals : List Var}
    {args args' : List (Option Expr)} (h : sanitizeOptExprList san locals args = .ok (args', san')) :
    args' = [] ↔ args = [] := by
  rcases args with _ | ⟨_ | _, _⟩ <;> simp only [sanitizeOptExprList] at h <;> peel_monad at h
  · simp [h.1]
  · rcases h with ⟨_, _, rfl, _⟩; simp
  · rcases h with ⟨_, _, _, _, rfl, _⟩; simp

end

mutual

/-- **Main Sanitizer Semantic Soundness Theorem**:
    Under `sanFull.EnvSoundAt fnEnv locals rootEnv sanEnv curEnv`, evaluating a sanitized
    expression `e'` in `curEnv` produces the exact same result as evaluating `e` in `rootEnv`. -/
theorem sanitizeExpr_eval_eq {fnEnv : PureExprEnv} {san san' sanFull : Sanitizer}
    {locals : List Var} {rootEnv sanEnv curEnv : Env}
    (hwf : san.WellFormed) (hExt : san'.Extends sanFull)
    (hs : sanFull.EnvSoundAt fnEnv locals rootEnv sanEnv curEnv) :
    ∀ (e : Expr) {e' : Expr}, (∀ v, exprMentionsVar v e = true → v.id < san.initVarId) →
      sanitizeExpr san locals e = .ok (e', san') → evalPureExpr fnEnv curEnv e' = evalPureExpr fnEnv rootEnv e
  | .var sym, _, heVars, h => by
    simp only [sanitizeExpr] at h; split at h; · simp at h
    rename_i hnot; peel_monad at h; rcases h with ⟨rfl, rfl⟩
    simp only [evalPureExpr, evalExpr, hs.2.2.1 sym (hExt.init_eq ▸ heVars sym (by simp [exprMentionsVar])) (hExt.ext_eq ▸ hnot)]
  | .bufField sym _, _, heVars, h => by
    simp only [sanitizeExpr] at h; split at h
    · rename_i hExtSym; peel_monad at h; rcases h with ⟨rfl, rfl⟩
      exact eval_lifted_extSym hExt hs hExtSym (fun v hv => by simp only [exprMentionsVar, beq_iff_eq] at hv; exact hv)
        (heVars sym (by simp [exprMentionsVar]))
    · simp at h
  | .const _, _, _, h | .constBuf _, _, _, h => by
    unfold_san h => ⟨rfl, rfl⟩; simp [evalPureExpr, evalExpr]
  | .letE lets body, _, heVars, h => by
    unfold_san h => ⟨⟨_, _, _⟩, h1, ⟨_, _⟩, h2, rfl, rfl⟩
    obtain ⟨hvL, hvB⟩ := vars_or heVars
    obtain ⟨hwf₁, hext₁, _, _, _⟩ := sanitizeLets_props lets hwf hvL h1
    obtain ⟨_, hext₂, _, _, _⟩ := sanitizeExpr_props body hwf₁ (hext₁.init_eq ▸ hvB) h2
    unfold evalPureExpr; simp only [evalExpr]
    exact sanitizeLets_eval_eq hwf (hext₂.trans hExt) hs lets body hvL (hext₁.init_eq ▸ hvB) h1 h2 hExt
  | .binOp _ a b, _, heVars, h => by
    unfold_san h => ⟨⟨_, _⟩, h1, ⟨_, _⟩, h2, rfl, rfl⟩
    obtain ⟨hvA, hvB⟩ := vars_or heVars
    obtain ⟨hwf₁, hext₁, hpA, hpA', _⟩ := sanitizeExpr_props a hwf hvA h1
    obtain ⟨_, hext₂, hpB, hpB', _⟩ := sanitizeExpr_props b hwf₁ (hext₁.init_eq ▸ hvB) h2
    unfold evalPureExpr; simp only [evalExpr]
    exact congrArg _ (pure_bind_congr hpA' hpA (sanitizeExpr_eval_eq hwf (hext₂.trans hExt) hs a hvA h1)
      fun _ => pure_bind_congr hpB' hpB (sanitizeExpr_eval_eq hwf₁ hExt hs b (hext₁.init_eq ▸ hvB) h2) fun _ => rfl)
  | .not a, _, heVars, h => by
    unfold_san h => ⟨⟨_, _⟩, h1, rfl, rfl⟩
    obtain ⟨_, _, hpA, hpA', _⟩ := sanitizeExpr_props a hwf heVars h1
    unfold evalPureExpr; simp only [evalExpr]
    exact congrArg _ (pure_bind_congr hpA' hpA (sanitizeExpr_eval_eq hwf hExt hs a heVars h1) fun _ => rfl)
  | .select c t f, _, heVars, h => by
    unfold_san h => ⟨⟨_, _⟩, h1, ⟨_, _⟩, h2, ⟨_, _⟩, h3, rfl, rfl⟩
    obtain ⟨hvCT, hvF⟩ := vars_or heVars; obtain ⟨hvC, hvT⟩ := vars_or hvCT
    obtain ⟨hwf₁, hext₁, hpC, hpC', _⟩ := sanitizeExpr_props c hwf hvC h1
    obtain ⟨hwf₂, hext₂, hpT, hpT', _⟩ := sanitizeExpr_props t hwf₁ (hext₁.init_eq ▸ hvT) h2
    obtain ⟨_, hext₃, hpF, hpF', _⟩ := sanitizeExpr_props f hwf₂ ((hext₁.trans hext₂).init_eq ▸ hvF) h3
    unfold evalPureExpr; simp only [evalExpr]
    exact congrArg _ (pure_bind_congr hpC' hpC
      (sanitizeExpr_eval_eq hwf ((hext₂.trans hext₃).trans hExt) hs c hvC h1) fun _ => by
        dsimp only; split
        · rw [evalExpr_eq_evalPureExpr hpT', evalExpr_eq_evalPureExpr hpT,
              sanitizeExpr_eval_eq hwf₁ (hext₃.trans hExt) hs t (hext₁.init_eq ▸ hvT) h2]
        · rw [evalExpr_eq_evalPureExpr hpF', evalExpr_eq_evalPureExpr hpF,
              sanitizeExpr_eval_eq hwf₂ hExt hs f ((hext₁.trans hext₂).init_eq ▸ hvF) h3])
  | .call _ args, _, heVars, h => by
    unfold_san h => ⟨⟨_, _⟩, h1, rfl, rfl⟩
    unfold evalPureExpr; simp only [evalExpr, sanitizeExprList_eval_eq hwf hExt hs args heVars h1]
  | .intrinsic fn args, _, heVars, h => by
    cases fn with
    | bufferAt =>
      obtain ⟨sym, rest, coordArgs', san₁, rfl, hExtSym, hNoLoc, h1, rfl, rfl⟩ := sanitizeExpr_bufferAt_inv h
      obtain ⟨hvS, hvR⟩ := vars_or heVars; obtain ⟨_, hext₁, _, _, hv₁⟩ := sanitizeOptExprList_props rest hwf hvR h1
      have hExtStep := (Sanitizer.addReplacement_extends san₁ (.intrinsic .bufferAt (some (.var sym) :: coordArgs'))).trans hExt
      have hextFull := hext₁.trans hExtStep
      refine eval_lifted_eq hs (rhs := .intrinsic .bufferAt (some (.var sym) :: coordArgs'))
        (hExt.repl_sub _ (by simp [Sanitizer.addReplacement])) ?_
      have hSymEq : sanEnv sym = rootEnv sym :=
        hs.2.2.2.1 sym (hextFull.init_eq ▸ hvS sym (by simp [exprMentionsVar])) (hs.2.1 sym (hextFull.ext_eq ▸ hExtSym))
      have hCoordsSan : evalOptIntExprList fnEnv (fun _ => false) sanEnv {} coordArgs' =
          evalOptIntExprList fnEnv (fun _ => false) curEnv {} coordArgs' :=
        evalOptIntExprList_agreeOn fnEnv (fun _ => false) {} coordArgs' fun v hv => by
          obtain ⟨_, hNotExt, ⟨hLt, hMent⟩ | ⟨r, hr⟩⟩ := hv₁ v hv
          · have hNotLocV : v ∉ locals := fun hLoc => by
              have : optListMentionsAny locals rest = true := List.any_eq_true.mpr ⟨v, hLoc, hMent⟩; simp [this] at hNoLoc
            rw [hs.2.2.2.1 v (hextFull.init_eq ▸ hLt) hNotLocV, hs.2.2.1 v (hextFull.init_eq ▸ hLt) (hextFull.ext_eq ▸ hNotExt)]
          · obtain ⟨_, hcv, hsv, _⟩ := hs.2.2.2.2 _ (hExtStep.repl_sub _ hr); rw [hsv, hcv]
      simp only [evalPureExpr, evalExpr, Env.lookupBuf, hSymEq, hCoordsSan,
        sanitizeOptExprList_eval_eq hwf hExtStep hs rest hvR h1]
    | bufferSizeBytes | validateBuffer =>
      obtain ⟨sym, rfl, hExtSym, rfl, rfl⟩ := sanitizeExpr_singleBuf_inv (by simp) h
      exact eval_lifted_extSym hExt hs hExtSym
        (fun v hv => by simp only [exprMentionsVar, exprMentionsVarOptList, Bool.or_false, beq_iff_eq] at hv; exact hv)
        (heVars sym (by simp [exprMentionsVar, exprMentionsVarOptList]))
    | abs =>
      unfold_san h => ⟨⟨_, _⟩, h1, rfl, rfl⟩
      match hargs : args with
      | [] => subst hargs; unfold_san h1 => ⟨rfl, rfl⟩; simp [evalPureExpr, evalExpr]
      | none :: _ => subst hargs; unfold_san h1 => ⟨_, _, rfl, rfl⟩; simp [evalPureExpr, evalExpr]
      | [some a] =>
        have : sizeOf a < sizeOf args := by rw [hargs]; simp; omega
        subst hargs; unfold_san h1 => ⟨⟨_, _⟩, h2, _, ⟨rfl, rfl⟩, rfl, rfl⟩
        obtain ⟨_, _, hpA, hpA', _⟩ := sanitizeExpr_props a hwf (vars_or heVars).1 h2
        unfold evalPureExpr; simp only [evalExpr]
        exact congrArg _ (pure_bind_congr hpA' hpA (sanitizeExpr_eval_eq hwf hExt hs a (vars_or heVars).1 h2) fun _ => rfl)
      | some _ :: _ :: _ =>
        subst hargs; unfold_san h1 => ⟨_, _, ⟨r', _⟩, h2, rfl, rfl⟩
        cases hr' : r' with
        | nil => exact absurd ((sanitizeOptExprList_eq_nil_iff h2).mp hr') (by simp)
        | cons _ _ => simp [evalPureExpr, evalExpr]
    | andThen | orElse =>
      unfold_san h => ⟨⟨_, _⟩, h1, rfl, rfl⟩
      unfold evalPureExpr; simp only [evalExpr, sanitizeShortCircuit_eval_eq hwf hExt hs _ args heVars h1]
    | free | traceBegin | traceEnd | semaphoreInit | semaphoreSignal | semaphoreWait | waitFor =>
      simp [sanitizeExpr, isPureIntrinsic] at h
termination_by e => sizeOf e

theorem sanitizeLets_eval_eq {fnEnv : PureExprEnv} {san san₁ san₂ sanFull : Sanitizer}
    {locals locals' : List Var} {rootEnv sanEnv curEnv : Env}
    (hwf : san.WellFormed) (hExt : san₁.Extends sanFull)
    (hs : sanFull.EnvSoundAt fnEnv locals rootEnv sanEnv curEnv) :
    ∀ (lets : List (Var × Expr)) (body : Expr) {lets' : List (Var × Expr)} {body' : Expr},
      (∀ v, exprMentionsVarLets v lets = true → v.id < san.initVarId) →
      (∀ v, exprMentionsVar v body = true → v.id < san₁.initVarId) →
      sanitizeLets san locals lets = .ok (lets', locals', san₁) →
      sanitizeExpr san₁ locals' body = .ok (body', san₂) → san₂.Extends sanFull →
      ((do let (env', st') ← evalLetExprBindings fnEnv (fun _ => false) curEnv {} lets'
           evalExpr fnEnv (fun _ => false) env' st' body').map Prod.fst) =
      ((do let (env', st') ← evalLetExprBindings fnEnv (fun _ => false) rootEnv {} lets
           evalExpr fnEnv (fun _ => false) env' st' body).map Prod.fst)
  | [], body, _, _, _, hbodyVars, h1, h2, hExt₂ => by
    unfold_san h1 => ⟨rfl, rfl, rfl⟩; simp only [evalLetExprBindings, bind, Except.bind]
    exact sanitizeExpr_eval_eq hwf hExt₂ hs body hbodyVars h2
  | (_, rhs) :: rest, body, _, _, hletsVars, hbodyVars, h1, h2, hExt₂ => by
    simp only [sanitizeLets] at h1; split at h1; · simp at h1
    rename_i hNotExt; split at h1; · simp at h1
    rename_i hGe; peel_monad at h1; rcases h1 with ⟨⟨_, _⟩, hr, ⟨_, _, _⟩, hrest, rfl, rfl, rfl⟩; dsimp only at *
    obtain ⟨hvR, hvT⟩ := vars_or hletsVars
    obtain ⟨hwfR, hextR, hpR, hpR', _⟩ := sanitizeExpr_props rhs hwf hvR hr
    obtain ⟨_, hextT, _, _, _⟩ := sanitizeLets_props rest hwfR (hextR.init_eq ▸ hvT) hrest
    simp only [evalLetExprBindings, bind, Except.bind]
    rw [evalExpr_eq_evalPureExpr hpR', evalExpr_eq_evalPureExpr hpR, sanitizeExpr_eval_eq hwf (hextT.trans hExt) hs rhs hvR hr]
    cases evalPureExpr fnEnv rootEnv rhs with
    | error _ => rfl
    | ok val =>
      simp only [Except.map]; have hFull := hextR.trans (hextT.trans hExt)
      exact sanitizeLets_eval_eq hwfR hExt (hs.set_local (hFull.init_eq ▸ Nat.lt_of_not_le hGe) (hFull.ext_eq ▸ hNotExt) val)
        rest body (hextR.init_eq ▸ hvT) hbodyVars hrest h2 hExt₂
termination_by lets body => sizeOf lets + sizeOf body

theorem sanitizeExprList_eval_eq {fnEnv : PureExprEnv} {san san' sanFull : Sanitizer}
    {locals : List Var} {rootEnv sanEnv curEnv : Env}
    (hwf : san.WellFormed) (hExt : san'.Extends sanFull)
    (hs : sanFull.EnvSoundAt fnEnv locals rootEnv sanEnv curEnv) :
    ∀ (args : List Expr) {args' : List Expr},
      (∀ v, exprMentionsVarList v args = true → v.id < san.initVarId) →
      sanitizeExprList san locals args = .ok (args', san') →
      evalIntExprList fnEnv (fun _ => false) curEnv {} args' = evalIntExprList fnEnv (fun _ => false) rootEnv {} args
  | [], _, _, h => by unfold_san h => ⟨rfl, rfl⟩; simp [evalIntExprList]
  | a :: rest, _, heVars, h => by
    unfold_san h => ⟨⟨_, _⟩, h1, ⟨_, _⟩, h2, rfl, rfl⟩; obtain ⟨hvA, hvR⟩ := vars_or heVars
    obtain ⟨hwf₁, hext₁, hpA, hpA', _⟩ := sanitizeExpr_props a hwf hvA h1
    obtain ⟨_, hext₂, _, _, _⟩ := sanitizeExprList_props rest hwf₁ (hext₁.init_eq ▸ hvR) h2
    simp only [evalIntExprList]
    exact pure_bind_congr hpA' hpA (sanitizeExpr_eval_eq hwf (hext₂.trans hExt) hs a hvA h1) fun va => by
      cases va <;> simp [sanitizeExprList_eval_eq hwf₁ hExt hs rest (hext₁.init_eq ▸ hvR) h2]
termination_by args => sizeOf args

theorem sanitizeOptExprList_eval_eq {fnEnv : PureExprEnv} {san san' sanFull : Sanitizer}
    {locals : List Var} {rootEnv sanEnv curEnv : Env}
    (hwf : san.WellFormed) (hExt : san'.Extends sanFull)
    (hs : sanFull.EnvSoundAt fnEnv locals rootEnv sanEnv curEnv) :
    ∀ (args : List (Option Expr)) {args' : List (Option Expr)},
      (∀ v, exprMentionsVarOptList v args = true → v.id < san.initVarId) →
      sanitizeOptExprList san locals args = .ok (args', san') →
      evalOptIntExprList fnEnv (fun _ => false) curEnv {} args' = evalOptIntExprList fnEnv (fun _ => false) rootEnv {} args
  | [], _, _, h => by unfold_san h => ⟨rfl, rfl⟩; simp [evalOptIntExprList]
  | none :: rest, _, heVars, h => by
    unfold_san h => ⟨⟨_, _⟩, h1, rfl, rfl⟩
    simp only [evalOptIntExprList, bind, Except.bind, sanitizeOptExprList_eval_eq hwf hExt hs rest heVars h1]
  | some a :: rest, _, heVars, h => by
    unfold_san h => ⟨⟨_, _⟩, h1, ⟨_, _⟩, h2, rfl, rfl⟩; obtain ⟨hvA, hvR⟩ := vars_or heVars
    obtain ⟨hwf₁, hext₁, hpA, hpA', _⟩ := sanitizeExpr_props a hwf hvA h1
    obtain ⟨_, hext₂, _, _, _⟩ := sanitizeOptExprList_props rest hwf₁ (hext₁.init_eq ▸ hvR) h2
    simp only [evalOptIntExprList]
    exact pure_bind_congr hpA' hpA (sanitizeExpr_eval_eq hwf (hext₂.trans hExt) hs a hvA h1) fun va => by
      cases va <;> simp [sanitizeOptExprList_eval_eq hwf₁ hExt hs rest (hext₁.init_eq ▸ hvR) h2]
termination_by args => sizeOf args

theorem sanitizeShortCircuit_eval_eq {fnEnv : PureExprEnv} {san san' sanFull : Sanitizer}
    {locals : List Var} {rootEnv sanEnv curEnv : Env}
    (hwf : san.WellFormed) (hExt : san'.Extends sanFull)
    (hs : sanFull.EnvSoundAt fnEnv locals rootEnv sanEnv curEnv) (isAnd : Bool) :
    ∀ (args : List (Option Expr)) {args' : List (Option Expr)},
      (∀ v, exprMentionsVarOptList v args = true → v.id < san.initVarId) →
      sanitizeOptExprList san locals args = .ok (args', san') →
      evalShortCircuit fnEnv (fun _ => false) curEnv {} isAnd args' =
        evalShortCircuit fnEnv (fun _ => false) rootEnv {} isAnd args
  | [], _, _, h => by unfold_san h => ⟨rfl, rfl⟩; simp [evalShortCircuit]
  | none :: _, _, _, h => by unfold_san h => ⟨_, _, rfl, rfl⟩; simp [evalShortCircuit]
  | some a :: rest, _, heVars, h => by
    unfold_san h => ⟨⟨_, _⟩, h1, ⟨_, _⟩, h2, rfl, rfl⟩; obtain ⟨hvA, hvR⟩ := vars_or heVars
    obtain ⟨hwf₁, hext₁, hpA, hpA', _⟩ := sanitizeExpr_props a hwf hvA h1
    obtain ⟨_, hext₂, _, _, _⟩ := sanitizeOptExprList_props rest hwf₁ (hext₁.init_eq ▸ hvR) h2
    simp only [evalShortCircuit]
    exact pure_bind_congr hpA' hpA (sanitizeExpr_eval_eq hwf (hext₂.trans hExt) hs a hvA h1) fun _ => by
      dsimp only; split <;> [rfl; (split <;> [rfl;
        exact sanitizeShortCircuit_eval_eq hwf₁ hExt hs isAnd rest (hext₁.init_eq ▸ hvR) h2])]
termination_by args => sizeOf args

end

/-! ### Wrapper Lemmas for `sanitizeOptExpr`, `sanitizeInterval`, and `sanitizeBox` -/

private theorem optSanProps_mono {san₁ san₂ san₃ san₄ : Sanitizer} {o : Option Expr}
    (hextL : san₁.Extends san₂) (hextR : san₃.Extends san₄)
    (h : ∀ e', o = some e' → isPureExpr e' = true ∧ ∀ v, exprMentionsVar v e' = true → v.id < san₃.nextVarId ∧ v ∉ san₂.externalSyms) :
    ∀ e', o = some e' → isPureExpr e' = true ∧ ∀ v, exprMentionsVar v e' = true → v.id < san₄.nextVarId ∧ v ∉ san₁.externalSyms :=
  fun e' he' => ⟨(h e' he').1, fun v hv => ⟨Nat.lt_of_lt_of_le ((h e' he').2 v hv).1 hextR.next_le, hextL.ext_eq ▸ ((h e' he').2 v hv).2⟩⟩

private theorem boxVars_tail {san san₁ : Sanitizer} {iv : IntervalExpr} {rest : BoxExpr} (hext : san.Extends san₁)
    (hVars : ∀ j ∈ iv :: rest, (∀ e, j.min = some e → ∀ v, exprMentionsVar v e = true → v.id < san.initVarId) ∧
                               (∀ e, j.max = some e → ∀ v, exprMentionsVar v e = true → v.id < san.initVarId)) :
    ∀ j ∈ rest, (∀ e, j.min = some e → ∀ v, exprMentionsVar v e = true → v.id < san₁.initVarId) ∧
                (∀ e, j.max = some e → ∀ v, exprMentionsVar v e = true → v.id < san₁.initVarId) :=
  fun j hj => ⟨fun e he v hv => hext.init_eq ▸ (hVars j (.tail _ hj)).1 e he v hv,
               fun e he v hv => hext.init_eq ▸ (hVars j (.tail _ hj)).2 e he v hv⟩

private def evalOptPureInt (fnEnv : PureExprEnv) (env : Env) : Option Expr → Except EvalError (Option Int)
  | some e => (evalPureInt fnEnv env e).map some
  | none => .ok none

private theorem evalPureInterval_eq (fnEnv : PureExprEnv) (env : Env) (iv : IntervalExpr) :
    evalPureInterval fnEnv env iv =
      (do let lo? ← evalOptPureInt fnEnv env iv.min; let hi? ← evalOptPureInt fnEnv env iv.max; .ok (lo?, hi?)) := by
  rcases iv with ⟨_ | _, _ | _⟩ <;> rfl

section
variable {san san' : Sanitizer} {locals : List Var}

theorem sanitizeOptExpr_props {o o' : Option Expr} (hwf : san.WellFormed)
    (hVars : ∀ e, o = some e → ∀ v, exprMentionsVar v e = true → v.id < san.initVarId)
    (h : sanitizeOptExpr san locals o = .ok (o', san')) :
    san'.WellFormed ∧ san.Extends san' ∧
    (∀ e', o' = some e' → isPureExpr e' = true ∧ ∀ v, exprMentionsVar v e' = true → v.id < san'.nextVarId ∧ v ∉ san.externalSyms) := by
  cases o with
  | none => simp only [sanitizeOptExpr] at h; peel_monad at h; rcases h with ⟨rfl, rfl⟩; exact ⟨hwf, .refl _, by simp⟩
  | some e =>
    simp only [sanitizeOptExpr] at h; peel_monad at h; rcases h with ⟨⟨_, _⟩, h1, rfl, rfl⟩; dsimp only at *
    obtain ⟨hwf₁, hext₁, _, hp', hv⟩ := sanitizeExpr_props e hwf (hVars e rfl) h1
    exact ⟨hwf₁, hext₁, fun _ hx => by cases hx; exact ⟨hp', fun v hvm => ⟨(hv v hvm).1, (hv v hvm).2.1⟩⟩⟩

theorem sanitizeInterval_props {iv iv' : IntervalExpr} (hwf : san.WellFormed)
    (hMin : ∀ e, iv.min = some e → ∀ v, exprMentionsVar v e = true → v.id < san.initVarId)
    (hMax : ∀ e, iv.max = some e → ∀ v, exprMentionsVar v e = true → v.id < san.initVarId)
    (h : sanitizeInterval san locals iv = .ok (iv', san')) :
    san'.WellFormed ∧ san.Extends san' ∧
    (∀ e', iv'.min = some e' → isPureExpr e' = true ∧ ∀ v, exprMentionsVar v e' = true → v.id < san'.nextVarId ∧ v ∉ san.externalSyms) ∧
    (∀ e', iv'.max = some e' → isPureExpr e' = true ∧ ∀ v, exprMentionsVar v e' = true → v.id < san'.nextVarId ∧ v ∉ san.externalSyms) := by
  simp only [sanitizeInterval] at h; peel_monad at h; rcases h with ⟨⟨_, _⟩, h1, ⟨_, _⟩, h2, rfl, rfl⟩; dsimp only at *
  obtain ⟨hwf₁, hext₁, hlo⟩ := sanitizeOptExpr_props hwf hMin h1
  obtain ⟨hwf₂, hext₂, hhi⟩ := sanitizeOptExpr_props hwf₁ (fun e he v hv => hext₁.init_eq ▸ hMax e he v hv) h2
  exact ⟨hwf₂, hext₁.trans hext₂, optSanProps_mono (.refl _) hext₂ hlo, optSanProps_mono hext₁ (.refl _) hhi⟩

end

section
variable {fnEnv : PureExprEnv} {san san' sanFull : Sanitizer} {locals : List Var}
  {rootEnv sanEnv curEnv : Env} (hwf : san.WellFormed) (hExt : san'.Extends sanFull)
  (hs : sanFull.EnvSoundAt fnEnv locals rootEnv sanEnv curEnv)
include hwf hExt hs

theorem sanitizeExpr_evalPureInt_eq {e e' : Expr} (heVars : ∀ v, exprMentionsVar v e = true → v.id < san.initVarId)
    (h : sanitizeExpr san locals e = .ok (e', san')) :
    evalPureInt fnEnv curEnv e' = evalPureInt fnEnv rootEnv e := by
  unfold evalPureInt; rw [sanitizeExpr_eval_eq hwf hExt hs e heVars h]

private theorem sanitizeOptExpr_eval {o o' : Option Expr}
    (hVars : ∀ e, o = some e → ∀ v, exprMentionsVar v e = true → v.id < san.initVarId)
    (h : sanitizeOptExpr san locals o = .ok (o', san')) :
    evalOptPureInt fnEnv curEnv o' = evalOptPureInt fnEnv rootEnv o := by
  cases o with
  | none => simp only [sanitizeOptExpr] at h; peel_monad at h; rcases h with ⟨rfl, rfl⟩; rfl
  | some e =>
    simp only [sanitizeOptExpr] at h; peel_monad at h; rcases h with ⟨⟨_, _⟩, h1, rfl, rfl⟩; dsimp only at *
    simp [evalOptPureInt, sanitizeExpr_evalPureInt_eq hwf hExt hs (hVars e rfl) h1]

theorem sanitizeInterval_evalPureInterval_eq {iv iv' : IntervalExpr}
    (hMin : ∀ e, iv.min = some e → ∀ v, exprMentionsVar v e = true → v.id < san.initVarId)
    (hMax : ∀ e, iv.max = some e → ∀ v, exprMentionsVar v e = true → v.id < san.initVarId)
    (h : sanitizeInterval san locals iv = .ok (iv', san')) :
    evalPureInterval fnEnv curEnv iv' = evalPureInterval fnEnv rootEnv iv := by
  simp only [sanitizeInterval] at h; peel_monad at h; rcases h with ⟨⟨_, _⟩, h1, ⟨_, _⟩, h2, rfl, rfl⟩; dsimp only at *
  obtain ⟨hwf₁, hext₁, _⟩ := sanitizeOptExpr_props hwf hMin h1
  obtain ⟨_, hext₂, _⟩ := sanitizeOptExpr_props hwf₁ (fun e he v hv => hext₁.init_eq ▸ hMax e he v hv) h2
  rw [evalPureInterval_eq, evalPureInterval_eq]
  simp only [sanitizeOptExpr_eval hwf (hext₂.trans hExt) hs hMin h1,
    sanitizeOptExpr_eval hwf₁ hExt hs (fun e he v hv => hext₁.init_eq ▸ hMax e he v hv) h2]

end

theorem sanitizeBox_props {san san' : Sanitizer} {locals : List Var} :
    ∀ {box box' : BoxExpr}, san.WellFormed →
      (∀ iv ∈ box, (∀ e, iv.min = some e → ∀ v, exprMentionsVar v e = true → v.id < san.initVarId) ∧
                   (∀ e, iv.max = some e → ∀ v, exprMentionsVar v e = true → v.id < san.initVarId)) →
      sanitizeBox san locals box = .ok (box', san') →
      san'.WellFormed ∧ san.Extends san' ∧ box'.length = box.length ∧
      (∀ iv' ∈ box',
        (∀ e', iv'.min = some e' → isPureExpr e' = true ∧ ∀ v, exprMentionsVar v e' = true → v.id < san'.nextVarId ∧ v ∉ san.externalSyms) ∧
        (∀ e', iv'.max = some e' → isPureExpr e' = true ∧ ∀ v, exprMentionsVar v e' = true → v.id < san'.nextVarId ∧ v ∉ san.externalSyms))
  | [], _, hwf, _, h => by simp only [sanitizeBox] at h; peel_monad at h; rcases h with ⟨rfl, rfl⟩; exact ⟨hwf, .refl _, rfl, by simp⟩
  | iv :: rest, _, hwf, hVars, h => by
    simp only [sanitizeBox] at h; peel_monad at h; rcases h with ⟨⟨_, _⟩, h1, ⟨_, _⟩, h2, rfl, rfl⟩; dsimp only at *
    obtain ⟨hMin, hMax⟩ := hVars iv List.mem_cons_self
    obtain ⟨hwf₁, hext₁, hlo₁, hhi₁⟩ := sanitizeInterval_props hwf hMin hMax h1
    obtain ⟨hwf₂, hext₂, hlen₂, hrest₂⟩ := sanitizeBox_props hwf₁ (boxVars_tail hext₁ hVars) h2
    refine ⟨hwf₂, hext₁.trans hext₂, by simp [hlen₂], fun j hj => ?_⟩
    rcases List.mem_cons.mp hj with rfl | hmem
    · exact ⟨optSanProps_mono (.refl _) hext₂ hlo₁, optSanProps_mono (.refl _) hext₂ hhi₁⟩
    · exact ⟨optSanProps_mono hext₁ (.refl _) (hrest₂ j hmem).1, optSanProps_mono hext₁ (.refl _) (hrest₂ j hmem).2⟩

theorem sanitizeBox_evalPureBox_eq {fnEnv : PureExprEnv}
    {san san' sanFull : Sanitizer} {locals : List Var} {rootEnv sanEnv curEnv : Env}
    (hwf : san.WellFormed) (hExt : san'.Extends sanFull)
    (hs : sanFull.EnvSoundAt fnEnv locals rootEnv sanEnv curEnv) :
    ∀ {box box' : BoxExpr},
      (∀ iv ∈ box, (∀ e, iv.min = some e → ∀ v, exprMentionsVar v e = true → v.id < san.initVarId) ∧
                   (∀ e, iv.max = some e → ∀ v, exprMentionsVar v e = true → v.id < san.initVarId)) →
      sanitizeBox san locals box = .ok (box', san') →
      evalPureBox fnEnv curEnv box' = evalPureBox fnEnv rootEnv box
  | [], _, _, h => by simp only [sanitizeBox] at h; peel_monad at h; rcases h with ⟨rfl, rfl⟩; rfl
  | iv :: rest, _, hVars, h => by
    simp only [sanitizeBox] at h; peel_monad at h; rcases h with ⟨⟨_, _⟩, h1, ⟨_, _⟩, h2, rfl, rfl⟩; dsimp only at *
    obtain ⟨hMin, hMax⟩ := hVars iv List.mem_cons_self
    obtain ⟨hwf₁, hext₁, _, _⟩ := sanitizeInterval_props hwf hMin hMax h1
    obtain ⟨_, hext₂, _, _⟩ := sanitizeBox_props hwf₁ (boxVars_tail hext₁ hVars) h2
    have hivEq := sanitizeInterval_evalPureInterval_eq hwf (hext₂.trans hExt) hs hMin hMax h1
    have hrestEq := sanitizeBox_evalPureBox_eq hwf₁ hExt hs (boxVars_tail hext₁ hVars) h2
    simp only [evalPureBox, List.mapM_cons, bind, Except.bind, pure, Except.pure, hivEq]
    cases evalPureInterval fnEnv rootEnv iv with
    | error _ => rfl
    | ok _ => simp only [evalPureBox] at hrestEq; rw [hrestEq]

end Slinky.Builder
