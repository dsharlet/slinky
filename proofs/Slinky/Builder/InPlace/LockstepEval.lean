/-
Lockstep EvalStmt soundness and EvalStmtValid completeness transport.
-/

module

public import Slinky.Builder.InPlace.LockstepHelpers

@[expose] public section

namespace Slinky.Builder

/-! #### Lockstep `EvalStmt` Soundness & `EvalStmtValid` Completeness -/

set_option quotPrecheck false in
local notation "trackView(" tr ", " src ", " sym ")" =>
  if varIn tr src then sym :: List.filter (· != sym) tr else List.filter (· != sym) tr
set_option quotPrecheck false in
local notation "StepPost(" n₀ ", " φ ", " φ' ", " mask ", " stOpt ", " stOrig ", " stOpt' ", " stOrig' ")" =>
  StateRel n₀ φ' mask stOpt' stOrig' ∧ PhiExt (RuntimeState.heap stOpt) (RuntimeState.heap stOrig) φ φ' ∧
  HeapMetaPreserved (RuntimeState.heap stOpt) (RuntimeState.heap stOpt') ∧ HeapMetaPreserved (RuntimeState.heap stOrig) (RuntimeState.heap stOrig')
set_option quotPrecheck false in
local notation "SoundRet(" opEnv ", " n₀ ", " φ ", " mask ", " envOrig ", " stOpt ", " stOrig ", " stOpt' ", " s ")" =>
  ∃ φ' stOrig', EvalStmt (rtEnvSpec opEnv) envOrig stOrig s (.ok stOrig') ∧ StepPost(n₀, φ, φ', mask, stOpt, stOrig, stOpt', stOrig')
set_option quotPrecheck false in
local notation "SoundBody(" opEnv ", " rtEnv ", " n₀ ", " φ ", " mask ", " tr ", " stOpt ", " stOrig ", " stOpt' ", " body ")" =>
  ∀ {envOpt' envOrig' : Env}, EnvRel n₀ φ mask tr (RuntimeState.heap stOpt) envOpt' envOrig' →
    EvalStmt rtEnv envOpt' stOpt body (.ok stOpt') → SoundRet(opEnv, n₀, φ, mask, envOrig', stOpt, stOrig, stOpt', body)
set_option quotPrecheck false in
local notation "CompleteRet(" opEnv ", " spec ", " rtEnv ", " n₀ ", " φ ", " mask ", " envOpt ", " stOpt ", " stOrig ", " stOrig' ", " s ")" =>
  ∃ φ' stOpt', EvalStmtValid opEnv spec rtEnv envOpt stOpt s (.ok stOpt') ∧ StepPost(n₀, φ, φ', mask, stOpt, stOrig, stOpt', stOrig')
set_option quotPrecheck false in
local notation "CompleteBody(" opEnv ", " spec ", " rtEnv ", " n₀ ", " φ ", " mask ", " tr ", " stOpt ", " stOrig ", " stOrig' ", " body ")" =>
  ∀ {envOpt' envOrig' : Env}, EnvRel n₀ φ mask tr (RuntimeState.heap stOpt) envOpt' envOrig' →
    EvalStmtValid opEnv spec rtEnv envOrig' stOrig body (.ok stOrig') → CompleteRet(opEnv, spec, rtEnv, n₀, φ, mask, envOpt', stOpt, stOrig, stOrig', body)
set_option quotPrecheck false in
local notation "BasePtrOk(" n₀ ", " mask ", " stOpt ", " baseOpt? ")" =>
  ∀ (p : BufPtr), baseOpt? = some (.ptr (some p)) →
    (∀ id, p.backing = .alloc id → ∀ k, mask id k) ∧
    (∀ id a, p.backing = .alloc id → id.id < n₀ → (RuntimeState.heap stOpt).get? id = some a → a.alive = true)
set_option quotPrecheck false in
local notation "PureSync(" x ", " y ", " stOpt ", " stOrig ")" =>
  (∀ {v st1}, x = .ok (v, st1) → stOpt = st1 ∧ y = .ok (v, stOrig)) ∧
  (∀ {v st1}, y = .ok (v, st1) → stOrig = st1 ∧ x = .ok (v, stOpt))
local macro "pure_sync" e1:term "," e2:term "using" h:term : tactic =>
  `(tactic| (have hRel := $h; cases h1 : $e1 with
    | error _ => cases h2 : $e2 with | error _ => exact ⟨by rintro _ _ ⟨⟩, by rintro _ _ ⟨⟩⟩ | ok _ => simp [h1, h2] at hRel
    | ok p1 => cases h2 : $e2 with | error _ => simp [h1, h2] at hRel | ok p2 =>
      simp only [h1, h2] at hRel; rcases p1 with ⟨_, _⟩; rcases p2 with ⟨_, _⟩
      obtain ⟨hV, hS1, hS2⟩ := hRel; cases hV; cases hS1; cases hS2
      exact ⟨by rintro _ _ ⟨⟩; exact ⟨rfl, rfl⟩, by rintro _ _ ⟨⟩; exact ⟨rfl, rfl⟩⟩))
local macro "except_sync" e1:term "," e2:term "using" h:term : tactic =>
  `(tactic| (have hRel := $h; cases h1 : $e1 with
    | error _ => cases h2 : $e2 with | error _ => exact ⟨by rintro _ ⟨⟩, by rintro _ ⟨⟩⟩ | ok _ => simp [h1, h2] at hRel
    | ok _ => cases h2 : $e2 with | error _ => simp [h1, h2] at hRel | ok _ =>
      simp only [h1, h2] at hRel; exact ⟨by rintro _ ⟨⟩; exact ⟨_, rfl, hRel⟩, by rintro _ ⟨⟩; exact ⟨_, rfl, hRel⟩⟩))

/-! ##### Shared Bidirectional Eval & Step Helpers -/

section Helpers

private theorem specFns {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv}
    (hRef : RefinesSound rtEnv opEnv spec) : rtEnv.exprFns = (rtEnvSpec opEnv).exprFns := hRef.exprFns_eq

private theorem evalLetExprBindings_eq_of_not_bound (fnEnv : PureExprEnv) (taskDone : TaskId → Bool) {v : Var} :
    ∀ {ls : List (Var × Expr)} {e e' : Env} {s s' : RuntimeState},
    ls.any (fun p => p.1 == v) = false → evalLetExprBindings fnEnv taskDone e s ls = .ok (e', s') → e' v = e v
  | [], _, _, _, _, _, h => by simp only [evalLetExprBindings, Except.ok.injEq, Prod.mk.injEq] at h; rw [h.1]
  | (w, ex) :: tl, e, e', s, s', hNB, h => by
    simp only [List.any_cons, Bool.or_eq_false_iff, beq_eq_false_iff_ne] at hNB; simp only [evalLetExprBindings] at h
    split_ok h : evalExpr fnEnv taskDone e s ex => ⟨val, s1⟩, hx
    rw [evalLetExprBindings_eq_of_not_bound fnEnv taskDone hNB.2 h, Env.set_ne _ _ (Ne.symm hNB.1)]

private theorem backing_sub_of_or {b src : BufferVal} (h : b.backing = src.backing ∨ b.backing = .none)
    (id : AllocId) (hBk : b.backing = .alloc id) : src.backing = .alloc id :=
  h.elim (·.symm.trans hBk) (fun h2 => by rw [h2] at hBk; cases hBk)

variable {n₀ : Nat} {φ φ₁ φ₂ : AllocId → Option AllocId}
  {mask : AllocId → Coord → Prop} {tracked : List Var} {hOpt : Heap}
  {fnEnv : PureExprEnv} {td : TaskId → Bool}
  {envOpt envOrig : Env} {stOpt stOrig stOpt₁ stOrig₁ stOpt₂ stOrig₂ : RuntimeState}

private theorem evalInt_sync (stOpt stOrig : RuntimeState) {e : Expr} (hP : isPureExpr e = true) (hE : EnvRel n₀ φ mask tracked hOpt envOpt envOrig) :
    PureSync(evalIntExpr fnEnv td envOpt stOpt e, evalIntExpr fnEnv td envOrig stOrig e, stOpt, stOrig) := by
  pure_sync evalIntExpr fnEnv td envOpt stOpt e, evalIntExpr fnEnv td envOrig stOrig e using
    evalIntExpr_rel fnEnv td (envOpt := envOpt) (envOrig := envOrig) (stOpt := stOpt) (stOrig := stOrig) hP hE.val_rel
private theorem evalOptInt_sync (stOpt stOrig : RuntimeState) {oe : Option Expr} {defVal : Int} (hP : isPureOptExpr oe = true) (hE : EnvRel n₀ φ mask tracked hOpt envOpt envOrig) :
    PureSync(evalOptIntExpr fnEnv td envOpt stOpt oe defVal, evalOptIntExpr fnEnv td envOrig stOrig oe defVal, stOpt, stOrig) := by
  pure_sync evalOptIntExpr fnEnv td envOpt stOpt oe defVal, evalOptIntExpr fnEnv td envOrig stOrig oe defVal using
    evalOptIntExpr_rel fnEnv td (envOpt := envOpt) (envOrig := envOrig) (stOpt := stOpt) (stOrig := stOrig) defVal hP hE.val_rel
private theorem evalInterval_sync (stOpt stOrig : RuntimeState) {iv : IntervalExpr} (hP : isPureIntervalExpr iv = true) (hE : EnvRel n₀ φ mask tracked hOpt envOpt envOrig) :
    PureSync(evalIntervalExpr fnEnv td envOpt stOpt iv, evalIntervalExpr fnEnv td envOrig stOrig iv, stOpt, stOrig) := by
  pure_sync evalIntervalExpr fnEnv td envOpt stOpt iv, evalIntervalExpr fnEnv td envOrig stOrig iv using
    evalIntervalExpr_rel fnEnv td (envOpt := envOpt) (envOrig := envOrig) (stOpt := stOpt) (stOrig := stOrig) hP hE.val_rel
private theorem evalIntervalDef_sync (stOpt stOrig : RuntimeState) {iv : IntervalExpr} (defIv : Interval) (hP : isPureIntervalExpr iv = true) (hE : EnvRel n₀ φ mask tracked hOpt envOpt envOrig) :
    PureSync(evalIntervalExprWithDefault fnEnv td envOpt stOpt iv defIv, evalIntervalExprWithDefault fnEnv td envOrig stOrig iv defIv, stOpt, stOrig) := by
  pure_sync evalIntervalExprWithDefault fnEnv td envOpt stOpt iv defIv, evalIntervalExprWithDefault fnEnv td envOrig stOrig iv defIv using
    evalIntervalExprWithDefault_rel fnEnv td (envOpt := envOpt) (envOrig := envOrig) (stOpt := stOpt) (stOrig := stOrig) defIv hP hE.val_rel
private theorem evalOptIntervalList_sync (stOpt stOrig : RuntimeState) {bs : BoxExpr} (hP : bs.all isPureIntervalExpr = true) (hE : EnvRel n₀ φ mask tracked hOpt envOpt envOrig) :
    PureSync(evalOptIntervalList fnEnv td envOpt stOpt bs, evalOptIntervalList fnEnv td envOrig stOrig bs, stOpt, stOrig) := by
  pure_sync evalOptIntervalList fnEnv td envOpt stOpt bs, evalOptIntervalList fnEnv td envOrig stOrig bs using
    evalOptIntervalList_rel fnEnv td (envOpt := envOpt) (envOrig := envOrig) (stOpt := stOpt) (stOrig := stOrig) hP hE.val_rel
private theorem evalOptIntList_sync (stOpt stOrig : RuntimeState) {es : List (Option Expr)} (hP : isPureExprOptList es = true) (hE : EnvRel n₀ φ mask tracked hOpt envOpt envOrig) :
    PureSync(evalOptIntExprList fnEnv td envOpt stOpt es, evalOptIntExprList fnEnv td envOrig stOrig es, stOpt, stOrig) := by
  pure_sync evalOptIntExprList fnEnv td envOpt stOpt es, evalOptIntExprList fnEnv td envOrig stOrig es using
    evalOptIntExprList_rel fnEnv td es envOpt envOrig stOpt stOrig hP hE.val_rel
private theorem evalIntList_sync (stOpt stOrig : RuntimeState) {es : List Expr} (hP : isPureExprList es = true) (hE : EnvRel n₀ φ mask tracked hOpt envOpt envOrig) :
    PureSync(evalIntExprList fnEnv td envOpt stOpt es, evalIntExprList fnEnv td envOrig stOrig es, stOpt, stOrig) := by
  pure_sync evalIntExprList fnEnv td envOpt stOpt es, evalIntExprList fnEnv td envOrig stOrig es using
    evalIntExprList_rel fnEnv td es envOpt envOrig stOpt stOrig hP hE.val_rel
private theorem evalDimExprs_sync (stOpt stOrig : RuntimeState) {dims : List DimExpr} (hP : dims.all isPureDimExpr = true) (hE : EnvRel n₀ φ mask tracked hOpt envOpt envOrig) :
    PureSync(evalDimExprs fnEnv td envOpt stOpt dims 1 DimVal.unfolded, evalDimExprs fnEnv td envOrig stOrig dims 1 DimVal.unfolded, stOpt, stOrig) := by
  pure_sync evalDimExprs fnEnv td envOpt stOpt dims 1 DimVal.unfolded, evalDimExprs fnEnv td envOrig stOrig dims 1 DimVal.unfolded using
    evalDimExprs_rel fnEnv td (envOpt := envOpt) (envOrig := envOrig) (stOpt := stOpt) (stOrig := stOrig) 1 DimVal.unfolded hP hE.val_rel
private theorem evalExpr_sync (stOpt stOrig : RuntimeState) {e : Expr} (hP : isPureExpr e = true) (hE : EnvRel n₀ φ mask tracked hOpt envOpt envOrig) :
    (∀ {v1 st1}, evalExpr fnEnv td envOpt stOpt e = .ok (v1, st1) → ∃ v2, evalExpr fnEnv td envOrig stOrig e = .ok (v2, stOrig) ∧ ValRel φ v1 v2 ∧ stOpt = st1) ∧
    (∀ {v2 st2}, evalExpr fnEnv td envOrig stOrig e = .ok (v2, st2) → ∃ v1, evalExpr fnEnv td envOpt stOpt e = .ok (v1, stOpt) ∧ ValRel φ v1 v2 ∧ stOrig = st2) := by
  have h := evalExpr_rel fnEnv td e envOpt envOrig stOpt stOrig hP hE.val_rel
  cases h1 : evalExpr fnEnv td envOpt stOpt e with
  | error _ => cases h2 : evalExpr fnEnv td envOrig stOrig e with | error _ => exact ⟨by rintro _ _ ⟨⟩, by rintro _ _ ⟨⟩⟩ | ok _ => simp [h1, h2] at h
  | ok p1 => cases h2 : evalExpr fnEnv td envOrig stOrig e with | error _ => simp [h1, h2] at h | ok p2 =>
    simp only [h1, h2] at h; rcases p1 with ⟨_, _⟩; rcases p2 with ⟨_, _⟩; rcases h with ⟨hV, rfl, rfl⟩; exact ⟨by rintro _ _ ⟨⟩; exact ⟨_, rfl, hV, rfl⟩, by rintro _ _ ⟨⟩; exact ⟨_, rfl, hV, rfl⟩⟩
private theorem evalLet_sync (stOpt stOrig : RuntimeState) {lets : List (Var × Expr)} (hP : isPureExprLets lets = true) (hE : EnvRel n₀ φ mask tracked hOpt envOpt envOrig) :
    (∀ {e1 st1}, evalLetExprBindings fnEnv td envOpt stOpt lets = .ok (e1, st1) → ∃ e2, stOpt = st1 ∧ evalLetExprBindings fnEnv td envOrig stOrig lets = .ok (e2, stOrig)) ∧
    (∀ {e2 st2}, evalLetExprBindings fnEnv td envOrig stOrig lets = .ok (e2, st2) → ∃ e1, stOrig = st2 ∧ evalLetExprBindings fnEnv td envOpt stOpt lets = .ok (e1, stOpt)) := by
  have h := evalLetExprBindings_rel fnEnv td lets envOpt envOrig stOpt stOrig hP hE.val_rel
  cases h1 : evalLetExprBindings fnEnv td envOpt stOpt lets with
  | error _ => cases h2 : evalLetExprBindings fnEnv td envOrig stOrig lets with | error _ => exact ⟨by rintro _ _ ⟨⟩, by rintro _ _ ⟨⟩⟩ | ok _ => simp [h1, h2] at h
  | ok p1 => cases h2 : evalLetExprBindings fnEnv td envOrig stOrig lets with | error _ => simp [h1, h2] at h | ok p2 =>
    simp only [h1, h2] at h; rcases p1 with ⟨_, _⟩; rcases p2 with ⟨_, _⟩; rcases h with ⟨_, rfl, rfl⟩; exact ⟨by rintro _ _ ⟨⟩; exact ⟨_, rfl, rfl⟩, by rintro _ _ ⟨⟩; exact ⟨_, rfl, rfl⟩⟩

private theorem lookupBuf_fwd (hE : EnvRel n₀ φ mask tracked hOpt envOpt envOrig) {v : Var} {b1 : BufferVal} (h1 : envOpt.lookupBuf v = some b1) :
    ∃ b2, envOrig.lookupBuf v = some b2 ∧ BufRel φ b1 b2 ∧ BufMaskOk mask hOpt b1 ∧ BufCoordMapInRange b1 ∧
      (∀ id a, b1.backing = .alloc id → id.id < n₀ → hOpt.get? id = some a → a.alive = true) := by
  have h := envRel_lookupBuf hE v; rw [h1] at h; cases h2 : envOrig.lookupBuf v with | none => simp [h2] at h | some b2 => rw [h2] at h; exact ⟨b2, rfl, h⟩
private theorem lookupBuf_bwd (hE : EnvRel n₀ φ mask tracked hOpt envOpt envOrig) {v : Var} {b2 : BufferVal} (h2 : envOrig.lookupBuf v = some b2) :
    ∃ b1, envOpt.lookupBuf v = some b1 ∧ BufRel φ b1 b2 ∧ BufMaskOk mask hOpt b1 ∧ BufCoordMapInRange b1 ∧
      (∀ id a, b1.backing = .alloc id → id.id < n₀ → hOpt.get? id = some a → a.alive = true) := by
  have h := envRel_lookupBuf hE v; rw [h2] at h; cases h1 : envOpt.lookupBuf v with | none => simp [h1] at h | some b1 => rw [h1] at h; exact ⟨b1, rfl, h⟩
private theorem lookupBuf_pair (hE : EnvRel n₀ φ mask tracked hOpt envOpt envOrig) {src : Var} {srcOpt srcOrig : BufferVal}
    (h1 : envOpt.lookupBuf src = some srcOpt) (h2 : envOrig.lookupBuf src = some srcOrig) :
    BufRel φ srcOpt srcOrig ∧ BufMaskOk mask hOpt srcOpt ∧ BufCoordMapInRange srcOpt ∧
    (∀ id a, srcOpt.backing = .alloc id → id.id < n₀ → hOpt.get? id = some a → a.alive = true) := by
  have h := envRel_lookupBuf hE src; rwa [h1, h2] at h
private theorem lookupBuffers_sync (hE : EnvRel n₀ φ mask tracked hOpt envOpt envOrig) (syms : List Var) :
    (∀ {bs1}, lookupBuffers envOpt syms = .ok bs1 → ∃ bs2, lookupBuffers envOrig syms = .ok bs2 ∧ bs1.length = bs2.length ∧
      ∀ (i : Nat) b1 b2, bs1[i]? = some b1 → bs2[i]? = some b2 → BufRel φ b1 b2 ∧ BufMaskOk mask hOpt b1 ∧ BufCoordMapInRange b1 ∧
        (∀ id a, b1.backing = .alloc id → id.id < n₀ → hOpt.get? id = some a → a.alive = true)) ∧
    (∀ {bs2}, lookupBuffers envOrig syms = .ok bs2 → ∃ bs1, lookupBuffers envOpt syms = .ok bs1 ∧ bs1.length = bs2.length ∧
      ∀ (i : Nat) b1 b2, bs1[i]? = some b1 → bs2[i]? = some b2 → BufRel φ b1 b2 ∧ BufMaskOk mask hOpt b1 ∧ BufCoordMapInRange b1 ∧
        (∀ id a, b1.backing = .alloc id → id.id < n₀ → hOpt.get? id = some a → a.alive = true)) := by
  except_sync lookupBuffers envOpt syms, lookupBuffers envOrig syms using envRel_lookupBuffers hE syms

private theorem post_refl (hSt : StateRel n₀ φ mask stOpt stOrig) : StepPost(n₀, φ, φ, mask, stOpt, stOrig, stOpt, stOrig) :=
  ⟨hSt, phiExt_refl _ _ _, heapMetaPreserved_refl _, heapMetaPreserved_refl _⟩
private theorem post_trans (h1 : StepPost(n₀, φ, φ₁, mask, stOpt, stOrig, stOpt₁, stOrig₁))
    (h2 : StepPost(n₀, φ₁, φ₂, mask, stOpt₁, stOrig₁, stOpt₂, stOrig₂)) : StepPost(n₀, φ, φ₂, mask, stOpt, stOrig, stOpt₂, stOrig₂) :=
  ⟨h2.1, phiExt_trans (heapMetaPreserved_length_le h1.2.2.1) (heapMetaPreserved_length_le h1.2.2.2) h1.2.1 h2.2.1,
    heapMetaPreserved_trans h1.2.2.1 h2.2.2.1, heapMetaPreserved_trans h1.2.2.2 h2.2.2.2⟩
private theorem outInitLive_of_rel {outBufsOpt outBufsOrig : List BufferVal} (hOutLen : outBufsOpt.length = outBufsOrig.length)
    (hOutRel : ∀ (j : Nat) b1 b2, outBufsOpt[j]? = some b1 → outBufsOrig[j]? = some b2 →
      BufRel φ b1 b2 ∧ BufMaskOk mask stOpt.heap b1 ∧ BufCoordMapInRange b1 ∧
      (∀ id a, b1.backing = .alloc id → id.id < n₀ → stOpt.heap.get? id = some a → a.alive = true)) :
    ∀ ob ∈ outBufsOpt, ∀ id a, ob.backing = .alloc id → id.id < n₀ → stOpt.heap.get? id = some a → a.alive = true := by
  intro ob hob id a hBk hLt hG; obtain ⟨j, hj, rfl⟩ := List.getElem_of_mem hob
  exact (hOutRel j _ _ (List.getElem?_eq_getElem hj) (List.getElem?_eq_getElem (hOutLen ▸ hj))).2.2.2 id a hBk hLt hG

private theorem alloc_step_enter (hSt : StateRel n₀ φ mask stOpt stOrig) (hE : EnvRel n₀ φ mask tracked stOpt.heap envOpt envOrig)
    (sym : Var) (dims : List DimVal) (es : Int) (storage : MemoryType) :
    let rOpt := stOpt.heap.alloc dims es storage; let rOrig := stOrig.heap.alloc dims es storage
    let φ₁ : AllocId → Option AllocId := fun id => if id == rOpt.1 then some rOrig.1 else φ id
    StateRel n₀ φ₁ mask { stOpt with heap := rOpt.2.2 } { stOrig with heap := rOrig.2.2 } ∧
    EnvRel n₀ φ₁ mask (tracked.filter (· != sym)) rOpt.2.2 (envOpt.set sym (.buf rOpt.2.1)) (envOrig.set sym (.buf rOrig.2.1)) ∧
    PhiExt stOpt.heap stOrig.heap φ φ₁ ∧ HeapMetaPreserved stOpt.heap rOpt.2.2 ∧ HeapMetaPreserved stOrig.heap rOrig.2.2 := by
  obtain ⟨hH, hExt, hM1, hM2, hBuf, hMask⟩ := heapRel_alloc_sync hSt.1 dims es storage
  refine ⟨⟨hH, hSt.2.1, hSt.2.2.1, hSt.2.2.2⟩,
    envRel_set_buf_unmasked (envRel_of_step hSt.1.n0_le_opt hSt.1.mask_fresh hExt hM1 hE) sym hBuf
      (fun id hBk k => by simp [Heap.alloc] at hBk; subst id; exact hMask k) (bufCoordMapInRange_alloc _ _ _ _)
      (fun id _ hBk hLt _ => by simp [Heap.alloc] at hBk; subst id; dsimp only at hLt; have := hSt.1.n0_le_opt; omega),
    hExt, hM1, hM2⟩
private theorem alloc_step_exit {idOpt idOrig : AllocId} {hOpt₁ hOrig₁ : Heap} {stBodyOpt stBodyOrig : RuntimeState} {φ' : AllocId → Option AllocId}
    (hGe : n₀ ≤ idOpt.id) (hId1 : stOpt.heap.allocs.length ≤ idOpt.id) (hId2 : stOrig.heap.allocs.length ≤ idOrig.id)
    (hφ1 : φ₁ idOpt = some idOrig) (hExtA : PhiExt stOpt.heap stOrig.heap φ φ₁)
    (hM1A : HeapMetaPreserved stOpt.heap hOpt₁) (hM2A : HeapMetaPreserved stOrig.heap hOrig₁)
    (hB : StepPost(n₀, φ₁, φ', mask, { stOpt with heap := hOpt₁ }, { stOrig with heap := hOrig₁ }, stBodyOpt, stBodyOrig)) :
    StepPost(n₀, φ, φ', mask, stOpt, stOrig,
      { stBodyOpt with heap := stBodyOpt.heap.freeIfAlive idOpt }, { stBodyOrig with heap := stBodyOrig.heap.freeIfAlive idOrig }) :=
  ⟨⟨heapRel_freeIfAlive_sync hB.1.1 (hB.2.1.1 _ _ hφ1) hGe, hB.1.2.1, hB.1.2.2.1, hB.1.2.2.2⟩,
    phiExt_trans (heapMetaPreserved_length_le hM1A) (heapMetaPreserved_length_le hM2A) hExtA hB.2.1,
    heapMetaPreserved_freeIfAlive_of_ge (heapMetaPreserved_trans hM1A hB.2.2.1) hId1,
    heapMetaPreserved_freeIfAlive_of_ge (heapMetaPreserved_trans hM2A hB.2.2.2) hId2⟩
private theorem envRel_makeBuffer_step (hE : EnvRel n₀ φ mask tracked stOpt.heap envOpt envOrig)
    {sym : Var} {baseOpt? : Option RuntimeVal} {es : Int} {dims : List DimVal} {bufOpt bufOrig : BufferVal}
    (hBuildOpt : buildMakeBufferVal baseOpt? es dims = .ok bufOpt) (hBufRel : BufRel φ bufOpt bufOrig) (hBaseProps : BasePtrOk(n₀, mask, stOpt, baseOpt?)) :
    EnvRel n₀ φ mask (tracked.filter (· != sym)) stOpt.heap (envOpt.set sym (.buf bufOpt)) (envOrig.set sym (.buf bufOrig)) :=
  envRel_set_buf_unmasked hE sym hBufRel
    (fun id hBk k => (backing_of_makeBuffer hBuildOpt).elim (fun h => by rw [h] at hBk; cases hBk) (fun ⟨p, hp, hEq⟩ => (hBaseProps p hp).1 id (hEq ▸ hBk) k))
    (bufCoordMapInRange_makeBuffer hBuildOpt)
    (fun id a hBk hLt hG => (backing_of_makeBuffer hBuildOpt).elim (fun h => by rw [h] at hBk; cases hBk) (fun ⟨p, hp, hEq⟩ => (hBaseProps p hp).2 id a (hEq ▸ hBk) hLt hG))
private theorem basePtr_props (fnEnv : PureExprEnv) (taskDone : TaskId → Bool)
    (hE : EnvRel n₀ φ mask tracked stOpt.heap envOpt envOrig) {be : Expr} {st2Opt : RuntimeState} {p : BufPtr}
    (hPure : isPureExpr be = true) (hNotMent : exprMentionsAny tracked be = false)
    (hBv : evalExpr fnEnv taskDone envOpt stOpt be = .ok (.ptr (some p), st2Opt)) :
    (∀ id, p.backing = .alloc id → ∀ k, mask id k) ∧
    (∀ id a, p.backing = .alloc id → id.id < n₀ → stOpt.heap.get? id = some a → a.alive = true) := by
  refine ⟨evalExpr_unmasked_of_not_mentions fnEnv taskDone hPure hE.tracked_ok hNotMent hBv, fun id a hBk hLt hG => ?_⟩
  by_contra hDead; have hDeadF := Bool.eq_false_iff.mpr hDead
  exact evalExpr_noAllocId fnEnv taskDone id be envOpt stOpt st2Opt (.ptr (some p)) hPure
    (fun v rv hv _ hId => by have := hE.init_live v rv id a hv hId hLt hG; simp [hDeadF] at this) hBv hBk

end Helpers

/-! ##### Public Environment & Option Pair Transport Helpers -/

section EnvHelpers
variable {n₀ : Nat} {φ : AllocId → Option AllocId} {mask : AllocId → Coord → Prop} {tracked : List Var}

theorem envRel_applyLetEnv {fnEnv : PureExprEnv} {taskDone : TaskId → Bool}
    {lets : List (Var × Expr)} {envOpt envOrig envOpt₁ envOrig₁ : Env}
    {stOpt stOrig stOpt₁ stOrig₁ : RuntimeState} (isCl : Bool)
    (hP : isPureExprLets lets = true) (hNotMent : exprLetsMentionsAny tracked lets = false)
    (hE : EnvRel n₀ φ mask tracked stOpt.heap envOpt envOrig)
    (hEvOpt : evalLetExprBindings fnEnv taskDone envOpt stOpt lets = .ok (envOpt₁, stOpt₁))
    (hEvOrig : evalLetExprBindings fnEnv taskDone envOrig stOrig lets = .ok (envOrig₁, stOrig₁)) :
    EnvRel n₀ φ mask (if isCl then [] else tracked.filter (fun v => !lets.any (fun p => p.1 == v)))
      stOpt.heap (applyLetEnv lets envOpt₁ isCl) (applyLetEnv lets envOrig₁ isCl) := by
  have hRel := evalLetExprBindings_rel fnEnv taskDone lets envOpt envOrig stOpt stOrig hP hE.val_rel
  rw [hEvOpt, hEvOrig] at hRel; rcases hRel with ⟨hVal₁, _, _⟩
  have hRange₁ := evalLetExprBindings_preserves_envCoordMapInRange fnEnv taskDone lets envOpt stOpt envOpt₁ stOpt₁ hE.range_ok hEvOpt
  have hUnm := evalLetExprBindings_unmasked_of_not_mentions fnEnv taskDone hP hE.tracked_ok hNotMent hEvOpt
  have hLive₁ : ∀ v rv id a, envOpt₁ v = some rv → ValHasAllocId id rv → id.id < n₀ → stOpt.heap.get? id = some a → a.alive = true := by
    intro v rv id a hv hHas hLt hG; by_contra hDead; have hDeadF := Bool.eq_false_iff.mpr hDead
    have hNoOld : ∀ u rvu, envOpt u = some rvu → exprMentionsVarLets u lets = true → ¬ ValHasAllocId id rvu :=
      fun u rvu hu _ hId => by have := hE.init_live u rvu id a hu hId hLt hG; simp [hDeadF] at this
    rcases evalLetExprBindings_noAllocId fnEnv taskDone id lets envOpt stOpt envOpt₁ stOpt₁ hP hNoOld hEvOpt v rv hv with hN | ⟨_, hOld⟩
    · exact hN hHas
    · have := hE.init_live v rv id a hOld hHas hLt hG; simp [hDeadF] at this
  have hMask₁ : ∀ v b, envOpt₁ v = some (.buf b) → BufMaskOk mask stOpt.heap b := fun v b hv => by
    by_cases hBound : lets.any (fun p => p.1 == v) = true
    · exact bufMaskOk_of_unmasked (fun id hBk k => hUnm v (.buf b) hv (Or.inr hBound) id hBk k)
    · rw [evalLetExprBindings_eq_of_not_bound fnEnv taskDone (Bool.eq_false_iff.mpr hBound) hEvOpt] at hv; exact hE.mask_ok v b hv
  cases isCl with
  | false =>
    simp only [applyLetEnv, Bool.false_eq_true, ↓reduceIte]
    refine ⟨hVal₁, hMask₁, fun v rv hv hNotTr id hId k => hUnm v rv hv ?_ id hId k, hRange₁, hLive₁⟩
    by_cases hMem : v ∈ tracked
    · right; by_contra hF; exact hNotTr (List.mem_filter.mpr ⟨hMem, by simp [Bool.eq_false_iff.mpr hF]⟩)
    · exact Or.inl hMem
  | true =>
    simp only [applyLetEnv, ↓reduceIte]
    refine ⟨fun v => (by by_cases h : v ∈ lets.map Prod.fst <;> simp [Env.restrict, h]; exact hVal₁ v),
      fun v b hv => (by by_cases h : v ∈ lets.map Prod.fst <;> simp [Env.restrict, h] at hv; exact hMask₁ v b hv),
      fun v rv hv _ id hId k => (by
        by_cases h : v ∈ lets.map Prod.fst <;> simp [Env.restrict, h] at hv
        rcases List.mem_map.mp h with ⟨p, hp, rfl⟩
        exact hUnm _ rv hv (Or.inr (List.any_eq_true.mpr ⟨p, hp, beq_self_eq_true _⟩)) id hId k),
      envCoordMapInRange_restrict hRange₁ _,
      fun v rv id a hv hHas hLt hG => (by by_cases h : v ∈ lets.map Prod.fst <;> simp [Env.restrict, h] at hv; exact hLive₁ v rv id a hv hHas hLt hG)⟩

theorem envRel_set_view_buf {hOpt : Heap} {envOpt envOrig : Env} {src sym : Var} {srcOpt srcOrig bOpt bOrig : BufferVal}
    (hE : EnvRel n₀ φ mask tracked hOpt envOpt envOrig)
    (hLOpt : envOpt.lookupBuf src = some srcOpt) (hLOrig : envOrig.lookupBuf src = some srcOrig)
    (hRel : BufRel φ bOpt bOrig) (hBkSub : ∀ id, bOpt.backing = .alloc id → srcOpt.backing = .alloc id)
    (hMask : BufMaskOk mask hOpt srcOpt → BufMaskOk mask hOpt bOpt) (hRange : BufCoordMapInRange srcOpt → BufCoordMapInRange bOpt) :
    EnvRel n₀ φ mask (trackView(tracked, src, sym)) hOpt (envOpt.set sym (.buf bOpt)) (envOrig.set sym (.buf bOrig)) := by
  obtain ⟨_, hM, hR, hIL⟩ := lookupBuf_pair hE hLOpt hLOrig
  have hIL' := fun id a hBk hLt hG => hIL id a (hBkSub id hBk) hLt hG
  by_cases hTr : varIn tracked src = true
  · simp only [hTr, ↓reduceIte]; exact envRel_set_buf_tracked hE sym hRel (hMask hM) (hRange hR) hIL'
  · have hTrF := Bool.eq_false_iff.mpr hTr; simp only [hTrF, Bool.false_eq_true, ↓reduceIte]
    exact envRel_set_buf_unmasked hE sym hRel
      (fun id hBk k => hE.tracked_ok src (.buf srcOpt) (env_eq_some_buf_of_lookupBuf hLOpt)
        (varIn_eq_false.mp hTrF) id (hBkSub id hBk) k) (hRange hR) hIL'

end EnvHelpers

def OptPadLookup (env : Env) : Option Var → Option BufferVal → Prop
  | none, pb? => pb? = none
  | some pv, pb? => ∃ pb, env.lookupBuf pv = some pb ∧ pb? = some pb

def OptPadRel (φ : AllocId → Option AllocId) (mask : AllocId → Coord → Prop) (hOpt : Heap) : Option BufferVal → Option BufferVal → Prop
  | none, none => True
  | some p1, some p2 => BufRel φ p1 p2 ∧ BufMaskOk mask hOpt p1
  | _, _ => False

def OptBaseEval (fnEnv : PureExprEnv) (taskDone : TaskId → Bool) (env : Env) (st st' : RuntimeState) : Option Expr → Option RuntimeVal → Prop
  | none, v? => v? = none ∧ st' = st
  | some be, v? => ∃ bv, evalExpr fnEnv taskDone env st be = .ok (bv, st') ∧ v? = some bv

def OptValRel (φ : AllocId → Option AllocId) : Option RuntimeVal → Option RuntimeVal → Prop
  | none, none => True
  | some v1, some v2 => ValRel φ v1 v2
  | _, _ => False

section PairHelpers
variable {n₀ : Nat} {φ : AllocId → Option AllocId} {mask : AllocId → Coord → Prop} {tracked : List Var}

theorem padPair_sound {hOpt : Heap} {envOpt envOrig : Env} (hE : EnvRel n₀ φ mask tracked hOpt envOpt envOrig)
    (pad? : Option Var) (padOpt? : Option BufferVal) (hPadOpt : OptPadLookup envOpt pad? padOpt?) :
    ∃ padOrig?, OptPadLookup envOrig pad? padOrig? ∧ OptPadRel φ mask hOpt padOpt? padOrig? := by
  cases pad? with
  | none => subst hPadOpt; exact ⟨none, rfl, trivial⟩
  | some pv => rcases hPadOpt with ⟨pb1, hPb1, rfl⟩; obtain ⟨pb2, hPb2, hR, hM, _⟩ := lookupBuf_fwd hE hPb1; exact ⟨some pb2, ⟨pb2, hPb2, rfl⟩, hR, hM⟩

theorem padPair_complete {hOpt : Heap} {envOpt envOrig : Env} (hE : EnvRel n₀ φ mask tracked hOpt envOpt envOrig)
    (pad? : Option Var) (padOrig? : Option BufferVal) (hPadOrig : OptPadLookup envOrig pad? padOrig?) :
    ∃ padOpt?, OptPadLookup envOpt pad? padOpt? ∧ OptPadRel φ mask hOpt padOpt? padOrig? := by
  cases pad? with
  | none => subst hPadOrig; exact ⟨none, rfl, trivial⟩
  | some pv => rcases hPadOrig with ⟨pb2, hPb2, rfl⟩; obtain ⟨pb1, hPb1, hR, hM, _⟩ := lookupBuf_bwd hE hPb2; exact ⟨some pb1, ⟨pb1, hPb1, rfl⟩, hR, hM⟩

theorem basePair_sound (fnEnv : PureExprEnv) (taskDone : TaskId → Bool) {envOpt envOrig : Env} {stOpt stOrig st2Opt : RuntimeState}
    (hE : EnvRel n₀ φ mask tracked stOpt.heap envOpt envOrig) (baseE? : Option Expr) (baseOpt? : Option RuntimeVal)
    (hPure : isPureOptExpr baseE? = true) (hNotMent : optExprMentionsAny tracked baseE? = false)
    (hBaseOpt : OptBaseEval fnEnv taskDone envOpt stOpt st2Opt baseE? baseOpt?) :
    ∃ baseOrig?, st2Opt = stOpt ∧ OptBaseEval fnEnv taskDone envOrig stOrig stOrig baseE? baseOrig? ∧
      OptValRel φ baseOpt? baseOrig? ∧ BasePtrOk(n₀, mask, stOpt, baseOpt?) := by
  cases baseE? with
  | none => rcases hBaseOpt with ⟨rfl, rfl⟩; exact ⟨none, rfl, ⟨rfl, rfl⟩, trivial, fun _ h => by cases h⟩
  | some be =>
    rcases hBaseOpt with ⟨bv1, hBv1, rfl⟩
    obtain ⟨bv2, hBv2, hValB, hS2⟩ := (evalExpr_sync stOpt stOrig hPure hE).1 hBv1
    exact ⟨some bv2, hS2.symm, ⟨bv2, hBv2, rfl⟩, hValB, fun p hp => basePtr_props fnEnv taskDone hE hPure hNotMent (Option.some.inj hp ▸ hBv1)⟩

theorem basePair_complete (fnEnv : PureExprEnv) (taskDone : TaskId → Bool) {envOpt envOrig : Env} {stOpt stOrig st2Orig : RuntimeState}
    (hE : EnvRel n₀ φ mask tracked stOpt.heap envOpt envOrig) (baseE? : Option Expr) (baseOrig? : Option RuntimeVal)
    (hPure : isPureOptExpr baseE? = true) (hNotMent : optExprMentionsAny tracked baseE? = false)
    (hBaseOrig : OptBaseEval fnEnv taskDone envOrig stOrig st2Orig baseE? baseOrig?) :
    ∃ baseOpt?, st2Orig = stOrig ∧ OptBaseEval fnEnv taskDone envOpt stOpt stOpt baseE? baseOpt? ∧
      OptValRel φ baseOpt? baseOrig? ∧ BasePtrOk(n₀, mask, stOpt, baseOpt?) := by
  cases baseE? with
  | none => rcases hBaseOrig with ⟨rfl, rfl⟩; exact ⟨none, rfl, ⟨rfl, rfl⟩, trivial, fun _ h => by cases h⟩
  | some be =>
    rcases hBaseOrig with ⟨bv2, hBv2, rfl⟩
    obtain ⟨bv1, hBv1, hValB, hT2⟩ := (evalExpr_sync stOpt stOrig hPure hE).2 hBv2
    exact ⟨some bv1, hT2.symm, ⟨bv1, hBv1, rfl⟩, hValB, fun p hp => basePtr_props fnEnv taskDone hE hPure hNotMent (Option.some.inj hp ▸ hBv1)⟩

end PairHelpers

/-! ##### Shared Private View-Step & Copy/MakeBuffer Transitions -/

section ViewSteps
variable {n₀ : Nat} {φ : AllocId → Option AllocId} {mask : AllocId → Coord → Prop} {tracked : List Var}
  {hOpt : Heap} {envOpt envOrig : Env} {sym src : Var} {srcOpt srcOrig : BufferVal}

private theorem envRel_clone_step (hE : EnvRel n₀ φ mask tracked hOpt envOpt envOrig)
    (h1 : envOpt.lookupBuf src = some srcOpt) (h2 : envOrig.lookupBuf src = some srcOrig) :
    EnvRel n₀ φ mask (trackView(tracked, src, sym)) hOpt (envOpt.set sym (.buf srcOpt.clone)) (envOrig.set sym (.buf srcOrig.clone)) :=
  envRel_set_view_buf hE h1 h2 (bufRel_clone (lookupBuf_pair hE h1 h2).1) (fun _ h => h) id id
private theorem envRel_cropBuffer_step (hE : EnvRel n₀ φ mask tracked hOpt envOpt envOrig)
    (h1 : envOpt.lookupBuf src = some srcOpt) (h2 : envOrig.lookupBuf src = some srcOrig) (bs : List (Option Int × Option Int)) :
    EnvRel n₀ φ mask (trackView(tracked, src, sym)) hOpt (envOpt.set sym (.buf (srcOpt.cropBuffer bs))) (envOrig.set sym (.buf (srcOrig.cropBuffer bs))) :=
  envRel_set_view_buf hE h1 h2 (bufRel_cropBuffer (lookupBuf_pair hE h1 h2).1 bs)
    (backing_sub_of_or (backing_of_cropBuffer _ _)) (fun h => bufMaskOk_cropBuffer h bs) (fun h => bufCoordMapInRange_cropBuffer h bs)
private theorem envRel_cropDim_step (hE : EnvRel n₀ φ mask tracked hOpt envOpt envOrig)
    (h1 : envOpt.lookupBuf src = some srcOpt) (h2 : envOrig.lookupBuf src = some srcOrig) (dim : Nat) (iv : Interval) :
    EnvRel n₀ φ mask (trackView(tracked, src, sym)) hOpt (envOpt.set sym (.buf (srcOpt.cropDim dim iv.min iv.max))) (envOrig.set sym (.buf (srcOrig.cropDim dim iv.min iv.max))) :=
  envRel_set_view_buf hE h1 h2 (bufRel_cropDim (lookupBuf_pair hE h1 h2).1 dim iv.min iv.max)
    (backing_sub_of_or (backing_of_cropDim _ _ _ _)) (fun h => bufMaskOk_cropDim h dim iv.min iv.max) (fun h => bufCoordMapInRange_cropDim h dim iv.min iv.max)
private theorem envRel_sliceBuffer_step (hE : EnvRel n₀ φ mask tracked hOpt envOpt envOrig)
    (h1 : envOpt.lookupBuf src = some srcOpt) (h2 : envOrig.lookupBuf src = some srcOrig) (vals : List (Option Int)) :
    EnvRel n₀ φ mask (trackView(tracked, src, sym)) hOpt (envOpt.set sym (.buf (srcOpt.sliceBuffer vals))) (envOrig.set sym (.buf (srcOrig.sliceBuffer vals))) :=
  let hLR := lookupBuf_pair hE h1 h2
  envRel_set_view_buf hE h1 h2 (bufRel_sliceBuffer hLR.1 vals)
    (backing_sub_of_or (backing_of_sliceBuffer _ _)) (fun h => bufMaskOk_sliceBuffer h hLR.2.2.1 vals) (fun h => bufCoordMapInRange_sliceBuffer h vals)
private theorem envRel_sliceDim_step (hE : EnvRel n₀ φ mask tracked hOpt envOpt envOrig)
    (h1 : envOpt.lookupBuf src = some srcOpt) (h2 : envOrig.lookupBuf src = some srcOrig) (dim : Nat) (atVal : Int) :
    EnvRel n₀ φ mask (trackView(tracked, src, sym)) hOpt (envOpt.set sym (.buf (srcOpt.sliceDim dim atVal))) (envOrig.set sym (.buf (srcOrig.sliceDim dim atVal))) :=
  let hLR := lookupBuf_pair hE h1 h2
  envRel_set_view_buf hE h1 h2 (bufRel_sliceDim hLR.1 dim atVal)
    (backing_sub_of_or (backing_of_sliceDim _ _ _)) (fun h => bufMaskOk_sliceDim h hLR.2.2.1 dim atVal) (fun h => bufCoordMapInRange_sliceDim h dim atVal)
private theorem envRel_transpose_step (hNotTr : varIn tracked src = false) (hE : EnvRel n₀ φ mask tracked hOpt envOpt envOrig)
    (h1 : envOpt.lookupBuf src = some srcOpt) (h2 : envOrig.lookupBuf src = some srcOrig) (perm : List (Option Nat)) :
    EnvRel n₀ φ mask (tracked.filter (· != sym)) hOpt (envOpt.set sym (.buf (srcOpt.transpose perm))) (envOrig.set sym (.buf (srcOrig.transpose perm))) :=
  let hLR := lookupBuf_pair hE h1 h2
  envRel_set_buf_unmasked hE sym (bufRel_transpose hLR.1 perm)
    (fun id hBk k => hE.tracked_ok src (.buf srcOpt) (env_eq_some_buf_of_lookupBuf h1) (varIn_eq_false.mp hNotTr) id hBk k)
    (bufCoordMapInRange_transpose srcOpt perm) hLR.2.2.2
private theorem execCopy_sync {stOpt stOrig : RuntimeState} {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {srcOpt srcOrig dstOpt dstOrig : BufferVal} {srcX : List Expr} {dstX : List Var} {padOpt? padOrig? : Option BufferVal}
    (hP : isPureExprList srcX = true) (hSt : StateRel n₀ φ mask stOpt stOrig) (hE : EnvRel n₀ φ mask tracked stOpt.heap envOpt envOrig)
    (hSrcB : BufRel φ srcOpt srcOrig) (hSrcM : BufMaskOk mask stOpt.heap srcOpt) (hDstB : BufRel φ dstOpt dstOrig) (hPad : OptPadRel φ mask stOpt.heap padOpt? padOrig?) :
    (∀ {s1}, execCopyStmt fnEnv td envOpt stOpt srcOpt srcX dstOpt dstX padOpt? = .ok s1 → ∃ s2, execCopyStmt fnEnv td envOrig stOrig srcOrig srcX dstOrig dstX padOrig? = .ok s2 ∧
      StateRel n₀ φ mask s1 s2 ∧ HeapMetaPreserved stOpt.heap s1.heap ∧ HeapMetaPreserved stOrig.heap s2.heap) ∧
    (∀ {s2}, execCopyStmt fnEnv td envOrig stOrig srcOrig srcX dstOrig dstX padOrig? = .ok s2 → ∃ s1, execCopyStmt fnEnv td envOpt stOpt srcOpt srcX dstOpt dstX padOpt? = .ok s1 ∧
      StateRel n₀ φ mask s1 s2 ∧ HeapMetaPreserved stOpt.heap s1.heap ∧ HeapMetaPreserved stOrig.heap s2.heap) := by
  except_sync execCopyStmt fnEnv td envOpt stOpt srcOpt srcX dstOpt dstX padOpt?, execCopyStmt fnEnv td envOrig stOrig srcOrig srcX dstOrig dstX padOrig? using
    execCopyStmt_rel (dstX := dstX) (padOpt? := padOpt?) (padOrig? := padOrig?) fnEnv td hP hSt hE hSrcB hSrcM hDstB (by cases padOpt? <;> cases padOrig? <;> exact hPad)
private theorem buildMakeBuffer_sync {baseOpt? baseOrig? : Option RuntimeVal} (es : Int) (dims : List DimVal) (hBase : OptValRel φ baseOpt? baseOrig?) :
    (∀ {b1}, buildMakeBufferVal baseOpt? es dims = .ok b1 → ∃ b2, buildMakeBufferVal baseOrig? es dims = .ok b2 ∧ BufRel φ b1 b2) ∧
    (∀ {b2}, buildMakeBufferVal baseOrig? es dims = .ok b2 → ∃ b1, buildMakeBufferVal baseOpt? es dims = .ok b1 ∧ BufRel φ b1 b2) := by
  except_sync buildMakeBufferVal baseOpt? es dims, buildMakeBufferVal baseOrig? es dims using
    buildMakeBufferVal_rel (φ := φ) (baseOpt? := baseOpt?) (baseOrig? := baseOrig?) es dims (by cases baseOpt? <;> cases baseOrig? <;> exact hBase)

end ViewSteps

/-! ##### Lockstep Soundness (`EvalStmt rtEnv → EvalStmt (rtEnvSpec opEnv)`) -/

section Sound
variable {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv}

section SoundStep
variable (hRef : RefinesSound rtEnv opEnv spec) {n₀ : Nat}
include hRef

theorem lockstep_sound_call {opId : OpId} {inSyms outSyms : List Var} {scalars : List Expr} {attrs : CallAttrs}
    {envOpt envOrig : Env} {stOpt stOrig stOpt' : RuntimeState} {φ : AllocId → Option AllocId} {mask : AllocId → Coord → Prop} {tracked : List Var}
    (hP : isPureExprList scalars = true) (hCalls : AllCallsInSpec spec (.callStmt opId inSyms outSyms scalars attrs))
    (hSt : StateRel n₀ φ mask stOpt stOrig) (hE : EnvRel n₀ φ mask tracked stOpt.heap envOpt envOrig)
    (hEv : EvalStmt rtEnv envOpt stOpt (.callStmt opId inSyms outSyms scalars attrs) (.ok stOpt')) :
    SoundRet(opEnv, n₀, φ, mask, envOrig, stOpt, stOrig, stOpt', .callStmt opId inSyms outSyms scalars attrs) := by
  cases hEv with | call_ok hInOpt hOutOpt hScOpt hRtOp hCbOpt =>
    rcases hCalls with ⟨f, hf, se, hKind⟩
    obtain ⟨opSpec, cb, hOpSpec, hRtOp2, hMatch, _, _⟩ := hRef.ops_refine f hf opId se attrs hKind
    cases Option.some.inj (hRtOp2.symm.trans hRtOp)
    obtain ⟨_, hInOrig, hInLen, hInRel⟩ := (lookupBuffers_sync hE inSyms).1 hInOpt
    obtain ⟨_, hOutOrig, hOutLen, hOutRel⟩ := (lookupBuffers_sync hE outSyms).1 hOutOpt
    obtain ⟨rfl, hScOrig⟩ := (evalIntList_sync stOpt stOrig hP hE).1 hScOpt
    obtain ⟨hOrig', hCbSpec, hH', hM1, hM2⟩ := cbSpec_step_of_rel hSt.1 hMatch hCbOpt
      hInLen (fun i b1 b2 h1 h2 => ⟨(hInRel i b1 b2 h1 h2).1, (hInRel i b1 b2 h1 h2).2.1⟩)
      hOutLen (fun j b1 b2 h1 h2 => (hOutRel j b1 b2 h1 h2).1) (outInitLive_of_rel hOutLen hOutRel)
      (fun id hid => ⟨(hSt.1.init_fixed id hid).1, (hSt.1.init_fixed id hid).2.1⟩) hSt.1.dom_lt hSt.1.inj hSt.1.mask_fresh
      (fun i1 i2 a1 a2 hφ hg1 hg2 => let h := hSt.1.alloc_rel i1 i2 a1 a2 hφ hg1 hg2; ⟨h.1, fun hAl k hk _ => h.2 hAl k hk⟩)
    exact ⟨φ, { stOrig with heap := hOrig' }, .call_ok hInOrig hOutOrig (specFns hRef ▸ hScOrig) (by simp [rtEnvSpec, hOpSpec]) hCbSpec,
      ⟨hH', hSt.2.1, hSt.2.2.1, hSt.2.2.2⟩, phiExt_refl _ _ _, hM1, hM2⟩

theorem lockstep_sound_copy {copyOp : Option CopyOpId} {src dst : Var} {srcX : List Expr} {dstX : List Var} {pad? : Option Var}
    {envOpt envOrig : Env} {stOpt stOrig stOpt' : RuntimeState} {φ : AllocId → Option AllocId} {mask : AllocId → Coord → Prop} {tracked : List Var}
    (hP : isPureExprList srcX = true) (hSt : StateRel n₀ φ mask stOpt stOrig) (hE : EnvRel n₀ φ mask tracked stOpt.heap envOpt envOrig)
    (hEv : EvalStmt rtEnv envOpt stOpt (.copyStmt copyOp src srcX dst dstX pad?) (.ok stOpt')) :
    SoundRet(opEnv, n₀, φ, mask, envOrig, stOpt, stOrig, stOpt', .copyStmt copyOp src srcX dst dstX pad?) := by
  cases hEv with | copy_ok hSrcOpt hDstOpt hPadOpt hExecOpt =>
    obtain ⟨_, hSrcOrig, hSrcB, hSrcM, _⟩ := lookupBuf_fwd hE hSrcOpt; obtain ⟨_, hDstOrig, hDstB, _⟩ := lookupBuf_fwd hE hDstOpt
    obtain ⟨_, hPadOrig, hPadRel⟩ := padPair_sound hE pad? _ (by cases pad? <;> exact hPadOpt)
    obtain ⟨stOrig', hExecOrig, hSt', hM1, hM2⟩ := (execCopy_sync hP hSt hE hSrcB hSrcM hDstB hPadRel).1 hExecOpt
    exact ⟨φ, stOrig', .copy_ok hSrcOrig hDstOrig (by cases pad? <;> exact hPadOrig) (specFns hRef ▸ hExecOrig), hSt', phiExt_refl _ _ _, hM1, hM2⟩

theorem lockstep_sound_allocate {sym : Var} {storage : MemoryType} {es : Expr} {dims : List DimExpr} {body : Stmt}
    {envOpt envOrig : Env} {stOpt stOrig stOpt' : RuntimeState} {φ : AllocId → Option AllocId} {mask : AllocId → Coord → Prop} {tracked : List Var}
    (hPEs : isPureExpr es = true) (hPDims : dims.all isPureDimExpr = true)
    (hSt : StateRel n₀ φ mask stOpt stOrig) (hE : EnvRel n₀ φ mask tracked stOpt.heap envOpt envOrig)
    (hEv : EvalStmt rtEnv envOpt stOpt (.allocate sym storage es dims body) (.ok stOpt'))
    (ihBody : ∀ {envOpt' envOrig' : Env} {stOpt₁ stOrig₁ stOpt₂ : RuntimeState} {φ₁ : AllocId → Option AllocId},
      StateRel n₀ φ₁ mask stOpt₁ stOrig₁ → EnvRel n₀ φ₁ mask (tracked.filter (· != sym)) stOpt₁.heap envOpt' envOrig' →
      EvalStmt rtEnv envOpt' stOpt₁ body (.ok stOpt₂) →
      ∃ φ' stOrig₂, EvalStmt (rtEnvSpec opEnv) envOrig' stOrig₁ body (.ok stOrig₂) ∧ StepPost(n₀, φ₁, φ', mask, stOpt₁, stOrig₁, stOpt₂, stOrig₂)) :
    SoundRet(opEnv, n₀, φ, mask, envOrig, stOpt, stOrig, stOpt', .allocate sym storage es dims body) := by
  generalize hOutEq : EvalOutcome.ok stOpt' = outAll at hEv
  cases hEv with
  | allocate_fail _ _ _ => cases hOutEq
  | allocate_ok hEs hDims hEsGe hDimsOk hAlloc hBody =>
    rename_i _ _ elemSize rawDims idOpt _ _ outBody
    cases outBody with
    | failed _ _ => simp [EvalOutcome.freeOnExit] at hOutEq
    | ok stBodyOpt =>
      simp only [EvalOutcome.freeOnExit, EvalOutcome.ok.injEq] at hOutEq; subst stOpt'
      obtain ⟨rfl, hEs'⟩ := (evalInt_sync stOpt stOrig hPEs hE).1 hEs; obtain ⟨rfl, hDims'⟩ := (evalDimExprs_sync stOpt stOrig hPDims hE).1 hDims
      have hEnt := alloc_step_enter hSt hE sym (dropTrailingBroadcasts rawDims) elemSize storage; rw [hAlloc] at hEnt
      obtain ⟨φ', stBodyOrig, hBodyOrig, hPostB⟩ := ihBody hEnt.1 hEnt.2.1 hBody
      have hId1 : idOpt.id = stOpt.heap.allocs.length := by unfold Heap.alloc at hAlloc; exact congrArg AllocId.id (Prod.mk.inj hAlloc).1.symm
      exact ⟨φ', _, .allocate_ok (specFns hRef ▸ hEs') (specFns hRef ▸ hDims') hEsGe hDimsOk rfl hBodyOrig,
        alloc_step_exit (hId1 ▸ hSt.1.n0_le_opt) (Nat.le_of_eq hId1.symm) (Nat.le_refl _) (by unfold Heap.alloc; simp)
          hEnt.2.2.1 hEnt.2.2.2.1 hEnt.2.2.2.2 hPostB⟩

theorem lockstep_sound_makeBuffer {sym : Var} {baseE? esE? : Option Expr} {dims : List DimExpr} {body : Stmt}
    {envOpt envOrig : Env} {stOpt stOrig stOpt' : RuntimeState} {φ : AllocId → Option AllocId} {mask : AllocId → Coord → Prop} {tracked : List Var}
    (hPBase : isPureOptExpr baseE? = true) (hPEs : isPureOptExpr esE? = true)
    (hPDims : dims.all isPureDimExpr = true) (hEscBase : optExprMentionsAny tracked baseE? = false)
    (_hSt : StateRel n₀ φ mask stOpt stOrig) (hE : EnvRel n₀ φ mask tracked stOpt.heap envOpt envOrig)
    (hEv : EvalStmt rtEnv envOpt stOpt (.makeBuffer sym baseE? esE? dims body) (.ok stOpt'))
    (ihBody : SoundBody(opEnv, rtEnv, n₀, φ, mask, tracked.filter (· != sym), stOpt, stOrig, stOpt', body)) :
    SoundRet(opEnv, n₀, φ, mask, envOrig, stOpt, stOrig, stOpt', .makeBuffer sym baseE? esE? dims body) := by
  cases hEv with | makeBuffer_ok hEs hBase hDims hBuild hVal hBody =>
    rename_i _ st2Opt _ _ _ _ _
    obtain ⟨rfl, hEs'⟩ := (evalOptInt_sync stOpt stOrig hPEs hE).1 hEs
    obtain ⟨_, hS2, hBaseOrig, hBaseRel, hBaseProps⟩ := basePair_sound (stOrig := stOrig) rtEnv.exprFns (fun _ => true) hE baseE? _ hPBase hEscBase (by cases baseE? <;> exact hBase)
    subst st2Opt; obtain ⟨rfl, hDims'⟩ := (evalDimExprs_sync stOpt stOrig hPDims hE).1 hDims
    obtain ⟨bufOrig, hBuild', hMR⟩ := (buildMakeBuffer_sync _ _ hBaseRel).1 hBuild
    have hVal' : bufOrig.validate = true := by unfold BufferVal.validate at hVal ⊢; rw [← hMR.1, ← hMR.2.1]; exact hVal
    obtain ⟨φ', stOrig', hBody', hPost⟩ := ihBody (envRel_makeBuffer_step hE hBuild hMR hBaseProps) hBody
    refine ⟨φ', stOrig', .makeBuffer_ok (specFns hRef ▸ hEs') ?_ (specFns hRef ▸ hDims') hBuild' hVal' hBody', hPost⟩
    cases baseE? with | none => exact hBaseOrig | some _ => rcases hBaseOrig with ⟨bv, hBv, hEq⟩; exact ⟨bv, specFns hRef ▸ hBv, hEq⟩

theorem lockstep_sound_let {lets : List (Var × Expr)} {body : Stmt} {isCl isCo : Bool} {maxS : Option Nat}
    {envOpt envOrig : Env} {stOpt stOrig stOpt' : RuntimeState} {φ : AllocId → Option AllocId} {mask : AllocId → Coord → Prop} {tracked : List Var}
    (hPLets : isPureExprLets lets = true) (hNotMent : exprLetsMentionsAny tracked lets = false)
    (hE : EnvRel n₀ φ mask tracked stOpt.heap envOpt envOrig)
    (hEv : EvalStmt rtEnv envOpt stOpt (.letStmt lets body isCl isCo maxS) (.ok stOpt'))
    (hBody : SoundBody(opEnv, rtEnv, n₀, φ, mask, if isCl then [] else tracked.filter (fun v => !lets.any (fun p => p.1 == v)), stOpt, stOrig, stOpt', body)) :
    SoundRet(opEnv, n₀, φ, mask, envOrig, stOpt, stOrig, stOpt', .letStmt lets body isCl isCo maxS) := by
  cases hEv with | let_stmt hLets hB =>
    obtain ⟨_, rfl, hLets'⟩ := (evalLet_sync stOpt stOrig hPLets hE).1 hLets
    obtain ⟨φ', stOrig', hB', hPost⟩ := hBody (envRel_applyLetEnv isCl hPLets hNotMent hE hLets hLets') hB
    exact ⟨φ', stOrig', .let_stmt (specFns hRef ▸ hLets') hB', hPost⟩

theorem lockstep_sound_loop {sym : Var} {mw : Expr} {bounds : IntervalExpr} {step? : Option Expr} {body : Stmt}
    {envOpt envOrig : Env} {stOpt stOrig stOpt' : RuntimeState} {φ : AllocId → Option AllocId} {mask : AllocId → Coord → Prop} {tracked : List Var}
    (hPMw : isPureExpr mw = true) (hPBnd : isPureIntervalExpr bounds = true) (hPStep : isPureOptExpr step? = true)
    (hE : EnvRel n₀ φ mask tracked stOpt.heap envOpt envOrig)
    (hEv : EvalStmt rtEnv envOpt stOpt (.loop sym mw bounds step? body) (.ok stOpt'))
    (hLoop : ∀ {iters : List Int}, EvalLoopIters rtEnv envOpt stOpt sym body iters (.ok stOpt') →
      ∃ φ' stOrig', EvalLoopIters (rtEnvSpec opEnv) envOrig stOrig sym body iters (.ok stOrig') ∧ StepPost(n₀, φ, φ', mask, stOpt, stOrig, stOpt', stOrig')) :
    SoundRet(opEnv, n₀, φ, mask, envOrig, stOpt, stOrig, stOpt', .loop sym mw bounds step? body) := by
  cases hEv with | loop hMw hBnd hStep hIters hL =>
    obtain ⟨rfl, hMw'⟩ := (evalInt_sync stOpt stOrig hPMw hE).1 hMw; obtain ⟨rfl, hBnd'⟩ := (evalInterval_sync stOpt stOrig hPBnd hE).1 hBnd
    obtain ⟨rfl, hStep'⟩ := (evalOptInt_sync stOpt stOrig hPStep hE).1 hStep; obtain ⟨φ', stOrig', hL', hPost⟩ := hLoop hL
    exact ⟨φ', stOrig', .loop (specFns hRef ▸ hMw') (specFns hRef ▸ hBnd') (specFns hRef ▸ hStep') hIters hL', hPost⟩

theorem lockstep_sound_cropBuffer {sym src : Var} {bounds : BoxExpr} {body : Stmt}
    {envOpt envOrig : Env} {stOpt stOrig stOpt' : RuntimeState} {φ : AllocId → Option AllocId} {mask : AllocId → Coord → Prop} {tracked : List Var}
    (hPBnd : bounds.all isPureIntervalExpr = true) (hE : EnvRel n₀ φ mask tracked stOpt.heap envOpt envOrig)
    (hEv : EvalStmt rtEnv envOpt stOpt (.cropBuffer sym src bounds body) (.ok stOpt'))
    (hBody : SoundBody(opEnv, rtEnv, n₀, φ, mask, trackView(tracked, src, sym), stOpt, stOrig, stOpt', body)) :
    SoundRet(opEnv, n₀, φ, mask, envOrig, stOpt, stOrig, stOpt', .cropBuffer sym src bounds body) := by
  cases hEv with | cropBuffer hL hBnd hB =>
    obtain ⟨_, hL', _⟩ := lookupBuf_fwd hE hL; obtain ⟨rfl, hBnd'⟩ := (evalOptIntervalList_sync stOpt stOrig hPBnd hE).1 hBnd
    obtain ⟨φ', stOrig', hB', hPost⟩ := hBody (envRel_cropBuffer_step hE hL hL' _) hB
    exact ⟨φ', stOrig', .cropBuffer hL' (specFns hRef ▸ hBnd') hB', hPost⟩

theorem lockstep_sound_cropDim {sym src : Var} {dim : Nat} {bounds : IntervalExpr} {body : Stmt}
    {envOpt envOrig : Env} {stOpt stOrig stOpt' : RuntimeState} {φ : AllocId → Option AllocId} {mask : AllocId → Coord → Prop} {tracked : List Var}
    (hPBnd : isPureIntervalExpr bounds = true) (hE : EnvRel n₀ φ mask tracked stOpt.heap envOpt envOrig)
    (hEv : EvalStmt rtEnv envOpt stOpt (.cropDim sym src dim bounds body) (.ok stOpt'))
    (hBody : SoundBody(opEnv, rtEnv, n₀, φ, mask, trackView(tracked, src, sym), stOpt, stOrig, stOpt', body)) :
    SoundRet(opEnv, n₀, φ, mask, envOrig, stOpt, stOrig, stOpt', .cropDim sym src dim bounds body) := by
  cases hEv with | cropDim hL hIv hB =>
    rename_i _ srcOpt _; obtain ⟨srcOrig, hL', hLR⟩ := lookupBuf_fwd hE hL
    have hDefEq : (srcOpt.dim dim).bounds = (srcOrig.dim dim).bounds := by simp [BufferVal.dim, hLR.1.2.1]
    rw [hDefEq] at hIv; obtain ⟨rfl, hIv'⟩ := (evalIntervalDef_sync stOpt stOrig (srcOrig.dim dim).bounds hPBnd hE).1 hIv
    obtain ⟨φ', stOrig', hB', hPost⟩ := hBody (envRel_cropDim_step hE hL hL' dim _) hB
    exact ⟨φ', stOrig', .cropDim hL' (specFns hRef ▸ hIv') hB', hPost⟩

theorem lockstep_sound_sliceBuffer {sym src : Var} {atCoords : List (Option Expr)} {body : Stmt}
    {envOpt envOrig : Env} {stOpt stOrig stOpt' : RuntimeState} {φ : AllocId → Option AllocId} {mask : AllocId → Coord → Prop} {tracked : List Var}
    (hPAt : isPureExprOptList atCoords = true) (hE : EnvRel n₀ φ mask tracked stOpt.heap envOpt envOrig)
    (hEv : EvalStmt rtEnv envOpt stOpt (.sliceBuffer sym src atCoords body) (.ok stOpt'))
    (hBody : SoundBody(opEnv, rtEnv, n₀, φ, mask, trackView(tracked, src, sym), stOpt, stOrig, stOpt', body)) :
    SoundRet(opEnv, n₀, φ, mask, envOrig, stOpt, stOrig, stOpt', .sliceBuffer sym src atCoords body) := by
  cases hEv with | sliceBuffer hL hAt hB =>
    obtain ⟨_, hL', _⟩ := lookupBuf_fwd hE hL; obtain ⟨rfl, hAt'⟩ := (evalOptIntList_sync stOpt stOrig hPAt hE).1 hAt
    obtain ⟨φ', stOrig', hB', hPost⟩ := hBody (envRel_sliceBuffer_step hE hL hL' _) hB
    exact ⟨φ', stOrig', .sliceBuffer hL' (specFns hRef ▸ hAt') hB', hPost⟩

theorem lockstep_sound_sliceDim {sym src : Var} {dim : Nat} {atCoord : Expr} {body : Stmt}
    {envOpt envOrig : Env} {stOpt stOrig stOpt' : RuntimeState} {φ : AllocId → Option AllocId} {mask : AllocId → Coord → Prop} {tracked : List Var}
    (hPAt : isPureExpr atCoord = true) (hE : EnvRel n₀ φ mask tracked stOpt.heap envOpt envOrig)
    (hEv : EvalStmt rtEnv envOpt stOpt (.sliceDim sym src dim atCoord body) (.ok stOpt'))
    (hBody : SoundBody(opEnv, rtEnv, n₀, φ, mask, trackView(tracked, src, sym), stOpt, stOrig, stOpt', body)) :
    SoundRet(opEnv, n₀, φ, mask, envOrig, stOpt, stOrig, stOpt', .sliceDim sym src dim atCoord body) := by
  cases hEv with | sliceDim hL hAt hB =>
    obtain ⟨_, hL', _⟩ := lookupBuf_fwd hE hL; obtain ⟨rfl, hAt'⟩ := (evalInt_sync stOpt stOrig hPAt hE).1 hAt
    obtain ⟨φ', stOrig', hB', hPost⟩ := hBody (envRel_sliceDim_step hE hL hL' dim _) hB
    exact ⟨φ', stOrig', .sliceDim hL' (specFns hRef ▸ hAt') hB', hPost⟩

omit hRef in
theorem lockstep_sound_transpose {sym src : Var} {perm : List (Option Nat)} {body : Stmt}
    {envOpt envOrig : Env} {stOpt stOrig stOpt' : RuntimeState} {φ : AllocId → Option AllocId} {mask : AllocId → Coord → Prop} {tracked : List Var}
    (hNotTr : varIn tracked src = false) (hE : EnvRel n₀ φ mask tracked stOpt.heap envOpt envOrig)
    (hEv : EvalStmt rtEnv envOpt stOpt (.transpose sym src perm body) (.ok stOpt'))
    (hBody : SoundBody(opEnv, rtEnv, n₀, φ, mask, tracked.filter (· != sym), stOpt, stOrig, stOpt', body)) :
    SoundRet(opEnv, n₀, φ, mask, envOrig, stOpt, stOrig, stOpt', .transpose sym src perm body) := by
  cases hEv with | transpose hL hB =>
    obtain ⟨_, hL', _⟩ := lookupBuf_fwd hE hL
    obtain ⟨φ', stOrig', hB', hPost⟩ := hBody (envRel_transpose_step hNotTr hE hL hL' perm) hB
    exact ⟨φ', stOrig', .transpose hL' hB', hPost⟩

end SoundStep

private theorem evalLoopIters_sound_aux {opEnv : OpEnv} {rtEnv : RuntimeOpEnv} {n₀ : Nat} {sym : Var} {body : Stmt}
    {mask : AllocId → Coord → Prop} {tracked : List Var}
    (ihBody : ∀ {envOpt envOrig : Env} {stOpt stOrig stOpt' : RuntimeState} {φ : AllocId → Option AllocId},
      StateRel n₀ φ mask stOpt stOrig → EnvRel n₀ φ mask (tracked.filter (· != sym)) stOpt.heap envOpt envOrig →
      EvalStmt rtEnv envOpt stOpt body (.ok stOpt') → SoundRet(opEnv, n₀, φ, mask, envOrig, stOpt, stOrig, stOpt', body)) :
    ∀ {iters : List Int} {envOpt envOrig : Env} {stOpt stOrig stOpt' : RuntimeState} {φ : AllocId → Option AllocId},
      StateRel n₀ φ mask stOpt stOrig → EnvRel n₀ φ mask tracked stOpt.heap envOpt envOrig →
      EvalLoopIters rtEnv envOpt stOpt sym body iters (.ok stOpt') →
      ∃ φ' stOrig', EvalLoopIters (rtEnvSpec opEnv) envOrig stOrig sym body iters (.ok stOrig') ∧ StepPost(n₀, φ, φ', mask, stOpt, stOrig, stOpt', stOrig')
  | [], _, envOrig, _, stOrig, _, φ, hSt, _, hEv => by cases hEv; exact ⟨φ, stOrig, .nil envOrig stOrig sym body, post_refl hSt⟩
  | i :: _, _, _, _, _, _, _, hSt, hE, hEv => by
    cases hEv with | cons_ok hIter hRest =>
      obtain ⟨φ₁, stOrig₁, hIter', hPost1⟩ := ihBody hSt (envRel_set_int hE sym i) hIter
      obtain ⟨φ₂, stOrig₂, hRest', hPost2⟩ := evalLoopIters_sound_aux ihBody hPost1.1 (envRel_of_step hSt.1.n0_le_opt hSt.1.mask_fresh hPost1.2.1 hPost1.2.2.1 hE) hRest
      exact ⟨φ₂, stOrig₂, .cons_ok hIter' hRest', post_trans hPost1 hPost2⟩

mutual

theorem evalStmt_lockstep_sound_to_spec (hRef : RefinesSound rtEnv opEnv spec) {n₀ : Nat} {s : Stmt}
    {envOpt envOrig : Env} {stOpt stOrig stOpt' : RuntimeState}
    {φ : AllocId → Option AllocId} {mask : AllocId → Coord → Prop} {tracked : List Var} :
    stmtIsPureSeq s = true → AllCallsInSpec spec s → stmtNoMaskEscape tracked s = true →
    StateRel n₀ φ mask stOpt stOrig → EnvRel n₀ φ mask tracked stOpt.heap envOpt envOrig →
    EvalStmt rtEnv envOpt stOpt s (.ok stOpt') → SoundRet(opEnv, n₀, φ, mask, envOrig, stOpt, stOrig, stOpt', s) := by
  intro hP hCalls hEsc hSt hE hEv
  match s with
  | .nop => cases hEv; exact ⟨φ, stOrig, .nop envOrig stOrig, post_refl hSt⟩
  | .callStmt .. => exact lockstep_sound_call hRef hP hCalls hSt hE hEv
  | .copyStmt .. => exact lockstep_sound_copy hRef hP hSt hE hEv
  | .letStmt .. =>
    rw [stmtIsPureSeq_let, Bool.and_eq_true] at hP; rw [allCallsInSpec_let] at hCalls; rw [stmtNoMaskEscape_let, Bool.and_eq_true, Bool.not_eq_true'] at hEsc
    exact lockstep_sound_let hRef hP.1 hEsc.1 hE hEv (evalStmt_lockstep_sound_to_spec hRef hP.2 hCalls hEsc.2 hSt)
  | .block .. =>
    rw [stmtIsPureSeq_block] at hP; rw [allCallsInSpec_block] at hCalls; rw [stmtNoMaskEscape_block] at hEsc
    cases hEv with | block hBs => obtain ⟨φ', stOrig', hBs', hPost⟩ := evalStmts_lockstep_sound_to_spec hRef hP hCalls hEsc hSt hE hBs; exact ⟨φ', stOrig', .block hBs', hPost⟩
  | .loop .. =>
    rw [stmtIsPureSeq_loop] at hP; rw [allCallsInSpec_loop] at hCalls; rw [stmtNoMaskEscape_loop] at hEsc; simp_bool at hP
    exact lockstep_sound_loop hRef hP.1.1.1 hP.1.1.2 hP.1.2 hE hEv (evalLoopIters_sound_aux (evalStmt_lockstep_sound_to_spec hRef hP.2 hCalls hEsc) hSt hE)
  | .allocate .. =>
    rw [stmtIsPureSeq_allocate] at hP; rw [allCallsInSpec_allocate] at hCalls; rw [stmtNoMaskEscape_allocate] at hEsc; simp_bool at hP
    exact lockstep_sound_allocate hRef hP.1.1 hP.1.2 hSt hE hEv (evalStmt_lockstep_sound_to_spec hRef hP.2 hCalls hEsc)
  | .makeBuffer .. =>
    rw [stmtIsPureSeq_makeBuffer] at hP; rw [allCallsInSpec_makeBuffer] at hCalls; rw [stmtNoMaskEscape_makeBuffer] at hEsc; simp_bool at hP hEsc
    exact lockstep_sound_makeBuffer hRef hP.1.1.1 hP.1.1.2 hP.1.2 hEsc.1 hSt hE hEv (evalStmt_lockstep_sound_to_spec hRef hP.2 hCalls hEsc.2 hSt)
  | .cloneBuffer _ _ _ =>
    rw [stmtIsPureSeq_cloneBuffer] at hP; rw [allCallsInSpec_cloneBuffer] at hCalls; rw [stmtNoMaskEscape_cloneBuffer] at hEsc
    cases hEv with | cloneBuffer hL hB =>
      obtain ⟨_, hL', _⟩ := lookupBuf_fwd hE hL; obtain ⟨φ', stOrig', hB', hPost⟩ := evalStmt_lockstep_sound_to_spec hRef hP hCalls hEsc hSt (envRel_clone_step hE hL hL') hB
      exact ⟨φ', stOrig', .cloneBuffer hL' hB', hPost⟩
  | .cropBuffer .. =>
    rw [stmtIsPureSeq_cropBuffer, Bool.and_eq_true] at hP; rw [allCallsInSpec_cropBuffer] at hCalls; rw [stmtNoMaskEscape_cropBuffer] at hEsc
    exact lockstep_sound_cropBuffer hRef hP.1 hE hEv (evalStmt_lockstep_sound_to_spec hRef hP.2 hCalls hEsc hSt)
  | .cropDim .. =>
    rw [stmtIsPureSeq_cropDim, Bool.and_eq_true] at hP; rw [allCallsInSpec_cropDim] at hCalls; rw [stmtNoMaskEscape_cropDim] at hEsc
    exact lockstep_sound_cropDim hRef hP.1 hE hEv (evalStmt_lockstep_sound_to_spec hRef hP.2 hCalls hEsc hSt)
  | .sliceBuffer .. =>
    rw [stmtIsPureSeq_sliceBuffer, Bool.and_eq_true] at hP; rw [allCallsInSpec_sliceBuffer] at hCalls; rw [stmtNoMaskEscape_sliceBuffer] at hEsc
    exact lockstep_sound_sliceBuffer hRef hP.1 hE hEv (evalStmt_lockstep_sound_to_spec hRef hP.2 hCalls hEsc hSt)
  | .sliceDim .. =>
    rw [stmtIsPureSeq_sliceDim, Bool.and_eq_true] at hP; rw [allCallsInSpec_sliceDim] at hCalls; rw [stmtNoMaskEscape_sliceDim] at hEsc
    exact lockstep_sound_sliceDim hRef hP.1 hE hEv (evalStmt_lockstep_sound_to_spec hRef hP.2 hCalls hEsc hSt)
  | .transpose .. =>
    rw [stmtIsPureSeq_transpose] at hP; rw [allCallsInSpec_transpose] at hCalls; rw [stmtNoMaskEscape_transpose, Bool.and_eq_true, Bool.not_eq_true'] at hEsc
    exact lockstep_sound_transpose hEsc.1 hE hEv (evalStmt_lockstep_sound_to_spec hRef hP hCalls hEsc.2 hSt)
  | .async .. => simp [stmtIsPureSeq] at hP
  | .check _ =>
    cases hEv with | check_pass hCond hTr =>
      obtain ⟨_, hCond', hVC, rfl⟩ := (evalExpr_sync stOpt stOrig hP hE).1 hCond
      exact ⟨φ, stOrig, .check_pass (specFns hRef ▸ hCond') (valRel_isTruthy hVC ▸ hTr), post_refl hSt⟩
termination_by structural s

theorem evalStmts_lockstep_sound_to_spec (hRef : RefinesSound rtEnv opEnv spec) {n₀ : Nat} {ss : List Stmt}
    {envOpt envOrig : Env} {stOpt stOrig stOpt' : RuntimeState} {φ : AllocId → Option AllocId} {mask : AllocId → Coord → Prop} {tracked : List Var} :
    stmtListIsPureSeq ss = true → AllCallsInSpecList spec ss → stmtListNoMaskEscape tracked ss = true →
    StateRel n₀ φ mask stOpt stOrig → EnvRel n₀ φ mask tracked stOpt.heap envOpt envOrig → EvalStmts rtEnv envOpt stOpt ss (.ok stOpt') →
    ∃ φ' stOrig', EvalStmts (rtEnvSpec opEnv) envOrig stOrig ss (.ok stOrig') ∧ StepPost(n₀, φ, φ', mask, stOpt, stOrig, stOpt', stOrig') := by
  intro hP hCalls hEsc hSt hE hEv
  match ss with
  | [] => cases hEv; exact ⟨φ, stOrig, .nil envOrig stOrig, post_refl hSt⟩
  | _ :: _ =>
    simp only [stmtListIsPureSeq, stmtListNoMaskEscape, Bool.and_eq_true] at hP hEsc
    cases hEv with | cons_ok hS hRest =>
      obtain ⟨φ₁, stOrig₁, hS', hPost1⟩ := evalStmt_lockstep_sound_to_spec hRef hP.1 hCalls.1 hEsc.1 hSt hE hS
      obtain ⟨φ₂, stOrig₂, hRest', hPost2⟩ := evalStmts_lockstep_sound_to_spec hRef hP.2 hCalls.2 hEsc.2 hPost1.1 (envRel_of_step hSt.1.n0_le_opt hSt.1.mask_fresh hPost1.2.1 hPost1.2.2.1 hE) hRest
      exact ⟨φ₂, stOrig₂, .cons_ok hS' hRest', post_trans hPost1 hPost2⟩
termination_by structural ss

end

theorem evalLoopIters_lockstep_sound_to_spec (hRef : RefinesSound rtEnv opEnv spec) {n₀ : Nat}
    {sym : Var} {body : Stmt} {iters : List Int} {envOpt envOrig : Env} {stOpt stOrig stOpt' : RuntimeState} {φ : AllocId → Option AllocId} {mask : AllocId → Coord → Prop} {tracked : List Var} :
    stmtIsPureSeq body = true → AllCallsInSpec spec body → stmtNoMaskEscape (tracked.filter (· != sym)) body = true →
    StateRel n₀ φ mask stOpt stOrig → EnvRel n₀ φ mask tracked stOpt.heap envOpt envOrig → EvalLoopIters rtEnv envOpt stOpt sym body iters (.ok stOpt') →
    ∃ φ' stOrig', EvalLoopIters (rtEnvSpec opEnv) envOrig stOrig sym body iters (.ok stOrig') ∧ StepPost(n₀, φ, φ', mask, stOpt, stOrig, stOpt', stOrig') :=
  fun hP hCalls hEsc hSt hE hEv => evalLoopIters_sound_aux (evalStmt_lockstep_sound_to_spec hRef hP hCalls hEsc) hSt hE hEv

end Sound

/-! ##### Lockstep Completeness (`EvalStmtValid rtEnv` on `orig` → `opt`) -/

section Complete
variable {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv}

theorem lockstep_complete_call (hRef : rtEnv.Refines opEnv spec) {n₀ : Nat}
    {opId : OpId} {inSyms outSyms : List Var} {scalars : List Expr} {attrs : CallAttrs}
    {envOpt envOrig : Env} {stOpt stOrig stOrig' : RuntimeState} {φ : AllocId → Option AllocId} {mask : AllocId → Coord → Prop} {tracked : List Var}
    (hP : isPureExprList scalars = true) (hSt : StateRel n₀ φ mask stOpt stOrig) (hE : EnvRel n₀ φ mask tracked stOpt.heap envOpt envOrig)
    (hEv : EvalStmtValid opEnv spec rtEnv envOrig stOrig (.callStmt opId inSyms outSyms scalars attrs) (.ok stOrig')) :
    CompleteRet(opEnv, spec, rtEnv, n₀, φ, mask, envOpt, stOpt, stOrig, stOrig', .callStmt opId inSyms outSyms scalars attrs) := by
  cases hEv with | call_ok hInOrig hOutOrig hScOrig hRtOp hCbOrig hValidPack =>
    rename_i _ inBufsOrig outBufsOrig _ _ _
    rcases hValidPack with ⟨f, hf, se, opSpec, hKind, hOpSpec, hValOrig, hDefOrig⟩
    obtain ⟨opSpec2, cb, hOpSpec2, hRtOp2, hMatch, hTotal, _, _⟩ := hRef.ops_refine f hf opId se attrs hKind
    cases Option.some.inj (hOpSpec2.symm.trans hOpSpec); cases Option.some.inj (hRtOp2.symm.trans hRtOp)
    obtain ⟨inBufsOpt, hInOpt, hInLen, hInRel⟩ := (lookupBuffers_sync hE inSyms).2 hInOrig
    obtain ⟨outBufsOpt, hOutOpt, hOutLen, hOutRel⟩ := (lookupBuffers_sync hE outSyms).2 hOutOrig
    obtain ⟨rfl, hScOpt⟩ := (evalIntList_sync stOpt stOrig hP hE).2 hScOrig
    have hInPlaceOk : ∀ (i j : Nat) (ib ob : BufferVal) (id : AllocId),
        inBufsOpt[i]? = some ib → outBufsOpt[j]? = some ob → ib.isEmpty = false → ob.isEmpty = false →
        ib.backing = .alloc id → ob.backing = .alloc id → attrs.allowsInPlace j i f.inputs.length = true := by
      intro i j ib ob id1 hi hj hNeI hNeO hBkI hBkO
      have hi' : i < inBufsOrig.length := hInLen ▸ (List.getElem?_eq_some_iff.mp hi).1; have hj' : j < outBufsOrig.length := hOutLen ▸ (List.getElem?_eq_some_iff.mp hj).1
      have hBI := (hInRel i _ _ hi (List.getElem?_eq_getElem hi')).1; have hBO := (hOutRel j _ _ hj (List.getElem?_eq_getElem hj')).1
      have hbrI := hBI.2.2.2; rw [hBkI] at hbrI; have hbrO := hBO.2.2.2; rw [hBkO] at hbrO
      cases hbI' : inBufsOrig[i].backing <;> simp [hbI', BackingRel] at hbrI
      cases hbO' : outBufsOrig[j].backing <;> simp [hbO', BackingRel] at hbrO
      cases Option.some.inj (hbrI.symm.trans hbrO)
      exact hValOrig.2.2.2.2.2.2 i j _ _ _ (List.getElem?_eq_getElem hi') (List.getElem?_eq_getElem hj') ((bufRel_isEmpty hBI).symm.trans hNeI) ((bufRel_isEmpty hBO).symm.trans hNeO) hbI' hbO'
    obtain ⟨hOpt', hCbOpt, hValOpt, hDefOpt, hH', hM1, hM2⟩ := cb_valid_step_of_rel hSt.1 hMatch hTotal hCbOrig hValOrig hDefOrig
      hInLen (fun i b1 b2 h1 h2 => ⟨(hInRel i b1 b2 h1 h2).1, (hInRel i b1 b2 h1 h2).2.1⟩)
      hOutLen (fun j b1 b2 h1 h2 => (hOutRel j b1 b2 h1 h2).1) hInPlaceOk (outInitLive_of_rel hOutLen hOutRel)
      (fun id hid => ⟨(hSt.1.init_fixed id hid).1, (hSt.1.init_fixed id hid).2.1⟩) hSt.1.dom_lt hSt.1.inj hSt.1.mask_fresh
      (fun i1 i2 a1 a2 hφ hg1 hg2 => let h := hSt.1.alloc_rel i1 i2 a1 a2 hφ hg1 hg2; ⟨h.1, fun hAl k hk _ => h.2 hAl k hk⟩)
    exact ⟨φ, { stOpt with heap := hOpt' }, .call_ok hInOpt hOutOpt hScOpt hRtOp hCbOpt ⟨f, hf, se, opSpec, hKind, hOpSpec, hValOpt, hDefOpt⟩,
      ⟨hH', hSt.2.1, hSt.2.2.1, hSt.2.2.2⟩, phiExt_refl _ _ _, hM1, hM2⟩

section NoRef
variable {n₀ : Nat}

theorem lockstep_complete_copy {copyOp : Option CopyOpId} {src dst : Var} {srcX : List Expr} {dstX : List Var} {pad? : Option Var}
    {envOpt envOrig : Env} {stOpt stOrig stOrig' : RuntimeState} {φ : AllocId → Option AllocId} {mask : AllocId → Coord → Prop} {tracked : List Var}
    (hP : isPureExprList srcX = true) (hSt : StateRel n₀ φ mask stOpt stOrig) (hE : EnvRel n₀ φ mask tracked stOpt.heap envOpt envOrig)
    (hEv : EvalStmtValid opEnv spec rtEnv envOrig stOrig (.copyStmt copyOp src srcX dst dstX pad?) (.ok stOrig')) :
    CompleteRet(opEnv, spec, rtEnv, n₀, φ, mask, envOpt, stOpt, stOrig, stOrig', .copyStmt copyOp src srcX dst dstX pad?) := by
  cases hEv with | copy_ok hSrcOrig hDstOrig hPadOrig hExecOrig =>
    obtain ⟨_, hSrcOpt, hSrcB, hSrcM, _⟩ := lookupBuf_bwd hE hSrcOrig; obtain ⟨_, hDstOpt, hDstB, _⟩ := lookupBuf_bwd hE hDstOrig
    obtain ⟨_, hPadOpt, hPadRel⟩ := padPair_complete hE pad? _ (by cases pad? <;> exact hPadOrig)
    obtain ⟨stOpt', hExecOpt, hSt', hM1, hM2⟩ := (execCopy_sync hP hSt hE hSrcB hSrcM hDstB hPadRel).2 hExecOrig
    exact ⟨φ, stOpt', .copy_ok hSrcOpt hDstOpt (by cases pad? <;> exact hPadOpt) hExecOpt, hSt', phiExt_refl _ _ _, hM1, hM2⟩

theorem lockstep_complete_allocate {sym : Var} {storage : MemoryType} {es : Expr} {dims : List DimExpr} {body : Stmt}
    {envOpt envOrig : Env} {stOpt stOrig stOrig' : RuntimeState} {φ : AllocId → Option AllocId} {mask : AllocId → Coord → Prop} {tracked : List Var}
    (hPEs : isPureExpr es = true) (hPDims : dims.all isPureDimExpr = true)
    (hSt : StateRel n₀ φ mask stOpt stOrig) (hE : EnvRel n₀ φ mask tracked stOpt.heap envOpt envOrig)
    (hEv : EvalStmtValid opEnv spec rtEnv envOrig stOrig (.allocate sym storage es dims body) (.ok stOrig'))
    (ihBody : ∀ {envOpt' envOrig' : Env} {stOpt₁ stOrig₁ stOrig₂ : RuntimeState} {φ₁ : AllocId → Option AllocId},
      StateRel n₀ φ₁ mask stOpt₁ stOrig₁ → EnvRel n₀ φ₁ mask (tracked.filter (· != sym)) stOpt₁.heap envOpt' envOrig' →
      EvalStmtValid opEnv spec rtEnv envOrig' stOrig₁ body (.ok stOrig₂) →
      ∃ φ' stOpt₂, EvalStmtValid opEnv spec rtEnv envOpt' stOpt₁ body (.ok stOpt₂) ∧ StepPost(n₀, φ₁, φ', mask, stOpt₁, stOrig₁, stOpt₂, stOrig₂)) :
    CompleteRet(opEnv, spec, rtEnv, n₀, φ, mask, envOpt, stOpt, stOrig, stOrig', .allocate sym storage es dims body) := by
  generalize hOutEq : EvalOutcome.ok stOrig' = outAll at hEv
  cases hEv with | allocate_ok hEs hDims hEsGe hDimsOk hAlloc hBody =>
    rename_i _ _ elemSize rawDims idOrig _ _ outBody
    cases outBody with
    | failed _ _ => simp [EvalOutcome.freeOnExit] at hOutEq
    | ok stBodyOrig =>
      simp only [EvalOutcome.freeOnExit, EvalOutcome.ok.injEq] at hOutEq; subst stOrig'
      obtain ⟨rfl, hEs'⟩ := (evalInt_sync stOpt stOrig hPEs hE).2 hEs; obtain ⟨rfl, hDims'⟩ := (evalDimExprs_sync stOpt stOrig hPDims hE).2 hDims
      have hEnt := alloc_step_enter hSt hE sym (dropTrailingBroadcasts rawDims) elemSize storage; rw [hAlloc] at hEnt
      obtain ⟨φ', stBodyOpt, hBodyOpt, hPostB⟩ := ihBody hEnt.1 hEnt.2.1 hBody
      have hId2 : idOrig.id = stOrig.heap.allocs.length := by unfold Heap.alloc at hAlloc; exact congrArg AllocId.id (Prod.mk.inj hAlloc).1.symm
      exact ⟨φ', _, .allocate_ok hEs' hDims' hEsGe hDimsOk rfl hBodyOpt,
        alloc_step_exit hSt.1.n0_le_opt (Nat.le_refl _) (Nat.le_of_eq hId2.symm) (by unfold Heap.alloc; simp)
          hEnt.2.2.1 hEnt.2.2.2.1 hEnt.2.2.2.2 hPostB⟩

theorem lockstep_complete_makeBuffer {sym : Var} {baseE? esE? : Option Expr} {dims : List DimExpr} {body : Stmt}
    {envOpt envOrig : Env} {stOpt stOrig stOrig' : RuntimeState} {φ : AllocId → Option AllocId} {mask : AllocId → Coord → Prop} {tracked : List Var}
    (hPBase : isPureOptExpr baseE? = true) (hPEs : isPureOptExpr esE? = true)
    (hPDims : dims.all isPureDimExpr = true) (hEscBase : optExprMentionsAny tracked baseE? = false)
    (_hSt : StateRel n₀ φ mask stOpt stOrig) (hE : EnvRel n₀ φ mask tracked stOpt.heap envOpt envOrig)
    (hEv : EvalStmtValid opEnv spec rtEnv envOrig stOrig (.makeBuffer sym baseE? esE? dims body) (.ok stOrig'))
    (ihBody : CompleteBody(opEnv, spec, rtEnv, n₀, φ, mask, tracked.filter (· != sym), stOpt, stOrig, stOrig', body)) :
    CompleteRet(opEnv, spec, rtEnv, n₀, φ, mask, envOpt, stOpt, stOrig, stOrig', .makeBuffer sym baseE? esE? dims body) := by
  cases hEv with | makeBuffer_ok hEs hBase hDims hBuild hVal hBody =>
    rename_i _ st2Orig _ _ _ _ _
    obtain ⟨rfl, hEs'⟩ := (evalOptInt_sync stOpt stOrig hPEs hE).2 hEs
    obtain ⟨_, hS2, hBaseOpt, hBaseRel, hBaseProps⟩ := basePair_complete rtEnv.exprFns (fun _ => true) hE baseE? _ hPBase hEscBase (by cases baseE? <;> exact hBase)
    subst st2Orig; obtain ⟨rfl, hDims'⟩ := (evalDimExprs_sync stOpt stOrig hPDims hE).2 hDims
    obtain ⟨bufOpt, hBuild', hMR⟩ := (buildMakeBuffer_sync _ _ hBaseRel).2 hBuild
    have hVal' : bufOpt.validate = true := by unfold BufferVal.validate at hVal ⊢; rw [hMR.1, hMR.2.1]; exact hVal
    obtain ⟨φ', stOpt', hBody', hPost⟩ := ihBody (envRel_makeBuffer_step hE hBuild' hMR hBaseProps) hBody
    exact ⟨φ', stOpt', .makeBuffer_ok hEs' (by cases baseE? <;> exact hBaseOpt) hDims' hBuild' hVal' hBody', hPost⟩

theorem lockstep_complete_let {lets : List (Var × Expr)} {body : Stmt} {isCl isCo : Bool} {maxS : Option Nat}
    {envOpt envOrig : Env} {stOpt stOrig stOrig' : RuntimeState} {φ : AllocId → Option AllocId} {mask : AllocId → Coord → Prop} {tracked : List Var}
    (hPLets : isPureExprLets lets = true) (hNotMent : exprLetsMentionsAny tracked lets = false)
    (hE : EnvRel n₀ φ mask tracked stOpt.heap envOpt envOrig)
    (hEv : EvalStmtValid opEnv spec rtEnv envOrig stOrig (.letStmt lets body isCl isCo maxS) (.ok stOrig'))
    (hBody : CompleteBody(opEnv, spec, rtEnv, n₀, φ, mask, if isCl then [] else tracked.filter (fun v => !lets.any (fun p => p.1 == v)), stOpt, stOrig, stOrig', body)) :
    CompleteRet(opEnv, spec, rtEnv, n₀, φ, mask, envOpt, stOpt, stOrig, stOrig', .letStmt lets body isCl isCo maxS) := by
  cases hEv with | let_stmt hLets hB =>
    obtain ⟨_, rfl, hLets'⟩ := (evalLet_sync stOpt stOrig hPLets hE).2 hLets
    obtain ⟨φ', stOpt', hB', hPost⟩ := hBody (envRel_applyLetEnv isCl hPLets hNotMent hE hLets' hLets) hB
    exact ⟨φ', stOpt', .let_stmt hLets' hB', hPost⟩

theorem lockstep_complete_loop {sym : Var} {mw : Expr} {bounds : IntervalExpr} {step? : Option Expr} {body : Stmt}
    {envOpt envOrig : Env} {stOpt stOrig stOrig' : RuntimeState} {φ : AllocId → Option AllocId} {mask : AllocId → Coord → Prop} {tracked : List Var}
    (hPMw : isPureExpr mw = true) (hPBnd : isPureIntervalExpr bounds = true) (hPStep : isPureOptExpr step? = true)
    (hE : EnvRel n₀ φ mask tracked stOpt.heap envOpt envOrig)
    (hEv : EvalStmtValid opEnv spec rtEnv envOrig stOrig (.loop sym mw bounds step? body) (.ok stOrig'))
    (hLoop : ∀ {iters : List Int}, EvalLoopItersValid opEnv spec rtEnv envOrig stOrig sym body iters (.ok stOrig') →
      ∃ φ' stOpt', EvalLoopItersValid opEnv spec rtEnv envOpt stOpt sym body iters (.ok stOpt') ∧ StepPost(n₀, φ, φ', mask, stOpt, stOrig, stOpt', stOrig')) :
    CompleteRet(opEnv, spec, rtEnv, n₀, φ, mask, envOpt, stOpt, stOrig, stOrig', .loop sym mw bounds step? body) := by
  cases hEv with | loop hMw hBnd hStep hIters hL =>
    obtain ⟨rfl, hMw'⟩ := (evalInt_sync stOpt stOrig hPMw hE).2 hMw; obtain ⟨rfl, hBnd'⟩ := (evalInterval_sync stOpt stOrig hPBnd hE).2 hBnd
    obtain ⟨rfl, hStep'⟩ := (evalOptInt_sync stOpt stOrig hPStep hE).2 hStep; obtain ⟨φ', stOpt', hL', hPost⟩ := hLoop hL
    exact ⟨φ', stOpt', .loop hMw' hBnd' hStep' hIters hL', hPost⟩

theorem lockstep_complete_cropBuffer {sym src : Var} {bounds : BoxExpr} {body : Stmt}
    {envOpt envOrig : Env} {stOpt stOrig stOrig' : RuntimeState} {φ : AllocId → Option AllocId} {mask : AllocId → Coord → Prop} {tracked : List Var}
    (hPBnd : bounds.all isPureIntervalExpr = true) (hE : EnvRel n₀ φ mask tracked stOpt.heap envOpt envOrig)
    (hEv : EvalStmtValid opEnv spec rtEnv envOrig stOrig (.cropBuffer sym src bounds body) (.ok stOrig'))
    (hBody : CompleteBody(opEnv, spec, rtEnv, n₀, φ, mask, trackView(tracked, src, sym), stOpt, stOrig, stOrig', body)) :
    CompleteRet(opEnv, spec, rtEnv, n₀, φ, mask, envOpt, stOpt, stOrig, stOrig', .cropBuffer sym src bounds body) := by
  cases hEv with | cropBuffer hL hBnd hB =>
    obtain ⟨_, hL', _⟩ := lookupBuf_bwd hE hL; obtain ⟨rfl, hBnd'⟩ := (evalOptIntervalList_sync stOpt stOrig hPBnd hE).2 hBnd
    obtain ⟨φ', stOpt', hB', hPost⟩ := hBody (envRel_cropBuffer_step hE hL' hL _) hB
    exact ⟨φ', stOpt', .cropBuffer hL' hBnd' hB', hPost⟩

theorem lockstep_complete_cropDim {sym src : Var} {dim : Nat} {bounds : IntervalExpr} {body : Stmt}
    {envOpt envOrig : Env} {stOpt stOrig stOrig' : RuntimeState} {φ : AllocId → Option AllocId} {mask : AllocId → Coord → Prop} {tracked : List Var}
    (hPBnd : isPureIntervalExpr bounds = true) (hE : EnvRel n₀ φ mask tracked stOpt.heap envOpt envOrig)
    (hEv : EvalStmtValid opEnv spec rtEnv envOrig stOrig (.cropDim sym src dim bounds body) (.ok stOrig'))
    (hBody : CompleteBody(opEnv, spec, rtEnv, n₀, φ, mask, trackView(tracked, src, sym), stOpt, stOrig, stOrig', body)) :
    CompleteRet(opEnv, spec, rtEnv, n₀, φ, mask, envOpt, stOpt, stOrig, stOrig', .cropDim sym src dim bounds body) := by
  cases hEv with | cropDim hL hIv hB =>
    rename_i _ srcOrig _; obtain ⟨srcOpt, hL', hLR⟩ := lookupBuf_bwd hE hL
    have hDefEq : (srcOpt.dim dim).bounds = (srcOrig.dim dim).bounds := by simp [BufferVal.dim, hLR.1.2.1]
    rw [← hDefEq] at hIv; obtain ⟨rfl, hIv'⟩ := (evalIntervalDef_sync stOpt stOrig (srcOpt.dim dim).bounds hPBnd hE).2 hIv
    obtain ⟨φ', stOpt', hB', hPost⟩ := hBody (envRel_cropDim_step hE hL' hL dim _) hB
    exact ⟨φ', stOpt', .cropDim hL' hIv' hB', hPost⟩

theorem lockstep_complete_sliceBuffer {sym src : Var} {atCoords : List (Option Expr)} {body : Stmt}
    {envOpt envOrig : Env} {stOpt stOrig stOrig' : RuntimeState} {φ : AllocId → Option AllocId} {mask : AllocId → Coord → Prop} {tracked : List Var}
    (hPAt : isPureExprOptList atCoords = true) (hE : EnvRel n₀ φ mask tracked stOpt.heap envOpt envOrig)
    (hEv : EvalStmtValid opEnv spec rtEnv envOrig stOrig (.sliceBuffer sym src atCoords body) (.ok stOrig'))
    (hBody : CompleteBody(opEnv, spec, rtEnv, n₀, φ, mask, trackView(tracked, src, sym), stOpt, stOrig, stOrig', body)) :
    CompleteRet(opEnv, spec, rtEnv, n₀, φ, mask, envOpt, stOpt, stOrig, stOrig', .sliceBuffer sym src atCoords body) := by
  cases hEv with | sliceBuffer hL hAt hB =>
    obtain ⟨_, hL', _⟩ := lookupBuf_bwd hE hL; obtain ⟨rfl, hAt'⟩ := (evalOptIntList_sync stOpt stOrig hPAt hE).2 hAt
    obtain ⟨φ', stOpt', hB', hPost⟩ := hBody (envRel_sliceBuffer_step hE hL' hL _) hB
    exact ⟨φ', stOpt', .sliceBuffer hL' hAt' hB', hPost⟩

theorem lockstep_complete_sliceDim {sym src : Var} {dim : Nat} {atCoord : Expr} {body : Stmt}
    {envOpt envOrig : Env} {stOpt stOrig stOrig' : RuntimeState} {φ : AllocId → Option AllocId} {mask : AllocId → Coord → Prop} {tracked : List Var}
    (hPAt : isPureExpr atCoord = true) (hE : EnvRel n₀ φ mask tracked stOpt.heap envOpt envOrig)
    (hEv : EvalStmtValid opEnv spec rtEnv envOrig stOrig (.sliceDim sym src dim atCoord body) (.ok stOrig'))
    (hBody : CompleteBody(opEnv, spec, rtEnv, n₀, φ, mask, trackView(tracked, src, sym), stOpt, stOrig, stOrig', body)) :
    CompleteRet(opEnv, spec, rtEnv, n₀, φ, mask, envOpt, stOpt, stOrig, stOrig', .sliceDim sym src dim atCoord body) := by
  cases hEv with | sliceDim hL hAt hB =>
    obtain ⟨_, hL', _⟩ := lookupBuf_bwd hE hL; obtain ⟨rfl, hAt'⟩ := (evalInt_sync stOpt stOrig hPAt hE).2 hAt
    obtain ⟨φ', stOpt', hB', hPost⟩ := hBody (envRel_sliceDim_step hE hL' hL dim _) hB
    exact ⟨φ', stOpt', .sliceDim hL' hAt' hB', hPost⟩

theorem lockstep_complete_transpose {sym src : Var} {perm : List (Option Nat)} {body : Stmt}
    {envOpt envOrig : Env} {stOpt stOrig stOrig' : RuntimeState} {φ : AllocId → Option AllocId} {mask : AllocId → Coord → Prop} {tracked : List Var}
    (hNotTr : varIn tracked src = false) (hE : EnvRel n₀ φ mask tracked stOpt.heap envOpt envOrig)
    (hEv : EvalStmtValid opEnv spec rtEnv envOrig stOrig (.transpose sym src perm body) (.ok stOrig'))
    (hBody : CompleteBody(opEnv, spec, rtEnv, n₀, φ, mask, tracked.filter (· != sym), stOpt, stOrig, stOrig', body)) :
    CompleteRet(opEnv, spec, rtEnv, n₀, φ, mask, envOpt, stOpt, stOrig, stOrig', .transpose sym src perm body) := by
  cases hEv with | transpose hL hB =>
    obtain ⟨_, hL', _⟩ := lookupBuf_bwd hE hL
    obtain ⟨φ', stOpt', hB', hPost⟩ := hBody (envRel_transpose_step hNotTr hE hL' hL perm) hB
    exact ⟨φ', stOpt', .transpose hL' hB', hPost⟩

end NoRef

private theorem evalLoopIters_complete_aux {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv} {n₀ : Nat}
    {sym : Var} {body : Stmt} {mask : AllocId → Coord → Prop} {tracked : List Var}
    (ihBody : ∀ {envOpt envOrig : Env} {stOpt stOrig stOrig' : RuntimeState} {φ : AllocId → Option AllocId},
      StateRel n₀ φ mask stOpt stOrig → EnvRel n₀ φ mask (tracked.filter (· != sym)) stOpt.heap envOpt envOrig →
      EvalStmtValid opEnv spec rtEnv envOrig stOrig body (.ok stOrig') →
      CompleteRet(opEnv, spec, rtEnv, n₀, φ, mask, envOpt, stOpt, stOrig, stOrig', body)) :
    ∀ {iters : List Int} {envOpt envOrig : Env} {stOpt stOrig stOrig' : RuntimeState} {φ : AllocId → Option AllocId},
      StateRel n₀ φ mask stOpt stOrig → EnvRel n₀ φ mask tracked stOpt.heap envOpt envOrig →
      EvalLoopItersValid opEnv spec rtEnv envOrig stOrig sym body iters (.ok stOrig') →
      ∃ φ' stOpt', EvalLoopItersValid opEnv spec rtEnv envOpt stOpt sym body iters (.ok stOpt') ∧ StepPost(n₀, φ, φ', mask, stOpt, stOrig, stOpt', stOrig')
  | [], envOpt, _, stOpt, _, _, φ, hSt, _, hEv => by cases hEv; exact ⟨φ, stOpt, .nil envOpt stOpt sym body, post_refl hSt⟩
  | i :: _, _, _, _, _, _, _, hSt, hE, hEv => by
    cases hEv with | cons_ok hIter hRest =>
      obtain ⟨φ₁, stOpt₁, hIter', hPost1⟩ := ihBody hSt (envRel_set_int hE sym i) hIter
      obtain ⟨φ₂, stOpt₂, hRest', hPost2⟩ := evalLoopIters_complete_aux ihBody hPost1.1 (envRel_of_step hSt.1.n0_le_opt hSt.1.mask_fresh hPost1.2.1 hPost1.2.2.1 hE) hRest
      exact ⟨φ₂, stOpt₂, .cons_ok hIter' hRest', post_trans hPost1 hPost2⟩

mutual

theorem evalStmtValid_lockstep_complete (hRef : rtEnv.Refines opEnv spec) {n₀ : Nat} {s : Stmt}
    {envOpt envOrig : Env} {stOpt stOrig stOrig' : RuntimeState}
    {φ : AllocId → Option AllocId} {mask : AllocId → Coord → Prop} {tracked : List Var} :
    stmtIsPureSeq s = true → stmtNoMaskEscape tracked s = true →
    StateRel n₀ φ mask stOpt stOrig → EnvRel n₀ φ mask tracked stOpt.heap envOpt envOrig →
    EvalStmtValid opEnv spec rtEnv envOrig stOrig s (.ok stOrig') → CompleteRet(opEnv, spec, rtEnv, n₀, φ, mask, envOpt, stOpt, stOrig, stOrig', s) := by
  intro hP hEsc hSt hE hEv
  match s with
  | .nop => cases hEv; exact ⟨φ, stOpt, .nop envOpt stOpt, post_refl hSt⟩
  | .callStmt .. => exact lockstep_complete_call hRef hP hSt hE hEv
  | .copyStmt .. => exact lockstep_complete_copy hP hSt hE hEv
  | .letStmt .. =>
    rw [stmtIsPureSeq_let, Bool.and_eq_true] at hP; rw [stmtNoMaskEscape_let, Bool.and_eq_true, Bool.not_eq_true'] at hEsc
    exact lockstep_complete_let hP.1 hEsc.1 hE hEv (evalStmtValid_lockstep_complete hRef hP.2 hEsc.2 hSt)
  | .block .. =>
    rw [stmtIsPureSeq_block] at hP; rw [stmtNoMaskEscape_block] at hEsc
    cases hEv with | block hBs => obtain ⟨φ', stOpt', hBs', hPost⟩ := evalStmtsValid_lockstep_complete hRef hP hEsc hSt hE hBs; exact ⟨φ', stOpt', .block hBs', hPost⟩
  | .loop .. =>
    rw [stmtIsPureSeq_loop] at hP; rw [stmtNoMaskEscape_loop] at hEsc; simp_bool at hP
    exact lockstep_complete_loop hP.1.1.1 hP.1.1.2 hP.1.2 hE hEv (evalLoopIters_complete_aux (evalStmtValid_lockstep_complete hRef hP.2 hEsc) hSt hE)
  | .allocate .. =>
    rw [stmtIsPureSeq_allocate] at hP; rw [stmtNoMaskEscape_allocate] at hEsc; simp_bool at hP
    exact lockstep_complete_allocate hP.1.1 hP.1.2 hSt hE hEv (evalStmtValid_lockstep_complete hRef hP.2 hEsc)
  | .makeBuffer .. =>
    rw [stmtIsPureSeq_makeBuffer] at hP; rw [stmtNoMaskEscape_makeBuffer] at hEsc; simp_bool at hP hEsc
    exact lockstep_complete_makeBuffer hP.1.1.1 hP.1.1.2 hP.1.2 hEsc.1 hSt hE hEv (evalStmtValid_lockstep_complete hRef hP.2 hEsc.2 hSt)
  | .cloneBuffer _ _ _ =>
    rw [stmtIsPureSeq_cloneBuffer] at hP; rw [stmtNoMaskEscape_cloneBuffer] at hEsc
    cases hEv with | cloneBuffer hL hB =>
      obtain ⟨_, hL', _⟩ := lookupBuf_bwd hE hL; obtain ⟨φ', stOpt', hB', hPost⟩ := evalStmtValid_lockstep_complete hRef hP hEsc hSt (envRel_clone_step hE hL' hL) hB
      exact ⟨φ', stOpt', .cloneBuffer hL' hB', hPost⟩
  | .cropBuffer .. =>
    rw [stmtIsPureSeq_cropBuffer, Bool.and_eq_true] at hP; rw [stmtNoMaskEscape_cropBuffer] at hEsc
    exact lockstep_complete_cropBuffer hP.1 hE hEv (evalStmtValid_lockstep_complete hRef hP.2 hEsc hSt)
  | .cropDim .. =>
    rw [stmtIsPureSeq_cropDim, Bool.and_eq_true] at hP; rw [stmtNoMaskEscape_cropDim] at hEsc
    exact lockstep_complete_cropDim hP.1 hE hEv (evalStmtValid_lockstep_complete hRef hP.2 hEsc hSt)
  | .sliceBuffer .. =>
    rw [stmtIsPureSeq_sliceBuffer, Bool.and_eq_true] at hP; rw [stmtNoMaskEscape_sliceBuffer] at hEsc
    exact lockstep_complete_sliceBuffer hP.1 hE hEv (evalStmtValid_lockstep_complete hRef hP.2 hEsc hSt)
  | .sliceDim .. =>
    rw [stmtIsPureSeq_sliceDim, Bool.and_eq_true] at hP; rw [stmtNoMaskEscape_sliceDim] at hEsc
    exact lockstep_complete_sliceDim hP.1 hE hEv (evalStmtValid_lockstep_complete hRef hP.2 hEsc hSt)
  | .transpose .. =>
    rw [stmtIsPureSeq_transpose] at hP; rw [stmtNoMaskEscape_transpose, Bool.and_eq_true, Bool.not_eq_true'] at hEsc
    exact lockstep_complete_transpose hEsc.1 hE hEv (evalStmtValid_lockstep_complete hRef hP hEsc.2 hSt)
  | .async .. => simp [stmtIsPureSeq] at hP
  | .check _ =>
    cases hEv with | check_ok hCond hTr =>
      obtain ⟨_, hCond', hVC, rfl⟩ := (evalExpr_sync stOpt stOrig hP hE).2 hCond
      exact ⟨φ, stOpt, .check_ok hCond' ((valRel_isTruthy hVC).symm ▸ hTr), post_refl hSt⟩
termination_by structural s

theorem evalStmtsValid_lockstep_complete (hRef : rtEnv.Refines opEnv spec) {n₀ : Nat} {ss : List Stmt}
    {envOpt envOrig : Env} {stOpt stOrig stOrig' : RuntimeState} {φ : AllocId → Option AllocId} {mask : AllocId → Coord → Prop} {tracked : List Var} :
    stmtListIsPureSeq ss = true → stmtListNoMaskEscape tracked ss = true →
    StateRel n₀ φ mask stOpt stOrig → EnvRel n₀ φ mask tracked stOpt.heap envOpt envOrig → EvalStmtsValid opEnv spec rtEnv envOrig stOrig ss (.ok stOrig') →
    ∃ φ' stOpt', EvalStmtsValid opEnv spec rtEnv envOpt stOpt ss (.ok stOpt') ∧ StepPost(n₀, φ, φ', mask, stOpt, stOrig, stOpt', stOrig') := by
  intro hP hEsc hSt hE hEv
  match ss with
  | [] => cases hEv; exact ⟨φ, stOpt, .nil envOpt stOpt, post_refl hSt⟩
  | _ :: _ =>
    simp only [stmtListIsPureSeq, stmtListNoMaskEscape, Bool.and_eq_true] at hP hEsc
    cases hEv with | cons_ok hS hRest =>
      obtain ⟨φ₁, stOpt₁, hS', hPost1⟩ := evalStmtValid_lockstep_complete hRef hP.1 hEsc.1 hSt hE hS
      obtain ⟨φ₂, stOpt₂, hRest', hPost2⟩ := evalStmtsValid_lockstep_complete hRef hP.2 hEsc.2 hPost1.1 (envRel_of_step hSt.1.n0_le_opt hSt.1.mask_fresh hPost1.2.1 hPost1.2.2.1 hE) hRest
      exact ⟨φ₂, stOpt₂, .cons_ok hS' hRest', post_trans hPost1 hPost2⟩
termination_by structural ss

end

theorem evalLoopItersValid_lockstep_complete (hRef : rtEnv.Refines opEnv spec) {n₀ : Nat}
    {sym : Var} {body : Stmt} {iters : List Int} {envOpt envOrig : Env} {stOpt stOrig stOrig' : RuntimeState} {φ : AllocId → Option AllocId} {mask : AllocId → Coord → Prop} {tracked : List Var} :
    stmtIsPureSeq body = true → stmtNoMaskEscape (tracked.filter (· != sym)) body = true →
    StateRel n₀ φ mask stOpt stOrig → EnvRel n₀ φ mask tracked stOpt.heap envOpt envOrig → EvalLoopItersValid opEnv spec rtEnv envOrig stOrig sym body iters (.ok stOrig') →
    ∃ φ' stOpt', EvalLoopItersValid opEnv spec rtEnv envOpt stOpt sym body iters (.ok stOpt') ∧ StepPost(n₀, φ, φ', mask, stOpt, stOrig, stOpt', stOrig') :=
  fun hP hEsc hSt hE hEv => evalLoopIters_complete_aux (evalStmtValid_lockstep_complete hRef hP hEsc) hSt hE hEv

end Complete

end Slinky.Builder
