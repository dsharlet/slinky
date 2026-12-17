/-
Top-level aliasInPlaceStep, aliasInPlaceLoop, aliasInPlace soundness & completeness.
-/

module

public import Slinky.Builder.InPlace.RedexTarget

@[expose] public section

namespace Slinky.Builder

/-! ### Section 5: Top-Level `aliasInPlaceStep`, `aliasInPlaceLoop`, and `aliasInPlace` Soundness & Completeness -/

theorem stmtNoMaskEscape_nil : ∀ {s : Stmt}, stmtIsPureSeq s = true → stmtNoMaskEscape [] s = true :=
  fun h => stmtNoMaskEscape_nil_of_pureSeq _ h

theorem stmtListNoMaskEscape_nil : ∀ {ss : List Stmt}, stmtListIsPureSeq ss = true → stmtListNoMaskEscape [] ss = true :=
  fun h => stmtListNoMaskEscape_nil_of_pureSeq _ h

/-- Helper: a fresh `idA` with `idA.id = stOpt.heap.allocs.length` cannot appear in any value
    of `envOpt` when `StateRel` and `EnvRel` hold on `stOpt`. -/
theorem envRel_fresh_id_absent {n₀ : Nat} {φ : AllocId → Option AllocId} {mask : AllocId → Coord → Prop}
    {tracked : List Var} {stOpt stOrig : RuntimeState} {envOpt envOrig : Env}
    (hSt : StateRel n₀ φ mask stOpt stOrig) (hE : EnvRel n₀ φ mask tracked stOpt.heap envOpt envOrig)
    {idA : AllocId} (hIdA : idA.id = stOpt.heap.allocs.length) :
    ∀ v rv, envOpt v = some rv → ¬ ValHasAllocId idA rv :=
  hSt.freshIdOpt_absent hE (Nat.le_of_eq hIdA.symm)

/-! #### Shared Bidirectional Top-Level Helpers -/

set_option quotPrecheck false in
local notation "TopPost(" n₀ ", " φ ", " φ' ", " stOpt ", " stOrig ", " stOpt' ", " stOrig' ")" =>
  StateRel n₀ φ' (fun _ _ => True) stOpt' stOrig' ∧ PhiExt (RuntimeState.heap stOpt) (RuntimeState.heap stOrig) φ φ' ∧
  HeapMetaPreserved (RuntimeState.heap stOpt) (RuntimeState.heap stOpt') ∧ HeapMetaPreserved (RuntimeState.heap stOrig) (RuntimeState.heap stOrig')
set_option quotPrecheck false in
local notation "TopStateRel(" n₀ ", " φ ", " stOpt ", " stOrig ")" => StateRel n₀ φ (fun _ _ => True) stOpt stOrig
set_option quotPrecheck false in
local notation "TopEnvRel(" n₀ ", " φ ", " h ", " envOpt ", " envOrig ")" => EnvRel n₀ φ (fun _ _ => True) [] h envOpt envOrig
set_option quotPrecheck false in
local notation "PureSync(" f ", " envOpt ", " envOrig ", " stOpt ", " stOrig ")" =>
  (∀ {v st1}, f envOpt stOpt = .ok (v, st1) → stOpt = st1 ∧ f envOrig stOrig = .ok (v, stOrig)) ∧
  (∀ {v st1}, f envOrig stOrig = .ok (v, st1) → stOrig = st1 ∧ f envOpt stOpt = .ok (v, stOpt))
set_option quotPrecheck false in
local notation "InitEq(" st₀ ", " st1 ", " st2 ")" =>
  (∀ id : AllocId, id.id < (RuntimeState.heap st₀).allocs.length → (RuntimeState.heap st1).get? id = (RuntimeState.heap st2).get? id) ∧
  RuntimeState.sems st1 = RuntimeState.sems st2 ∧ RuntimeState.trace st1 = RuntimeState.trace st2 ∧
  RuntimeState.nextTraceToken st1 = RuntimeState.nextTraceToken st2

local macro "pure_sync " h:term : tactic =>
  `(tactic| (
    dsimp only; have hRel := $h; split at hRel
    · rename_i h1 h2; rw [h1, h2]; obtain ⟨hV, hS1, hS2⟩ := hRel; cases hV; cases hS1; cases hS2
      exact ⟨by rintro _ _ ⟨⟩; exact ⟨rfl, rfl⟩, by rintro _ _ ⟨⟩; exact ⟨rfl, rfl⟩⟩
    · rename_i h1 h2; rw [h1, h2]; exact ⟨by rintro _ _ ⟨⟩, by rintro _ _ ⟨⟩⟩
    · cases hRel))

local macro "peel_step " hStep:ident " => " b':ident ", " hB:ident : tactic =>
  `(tactic| (
    unfold aliasInPlaceStep at $hStep:ident; rw [Option.map_eq_some_iff] at $hStep:ident
    rcases $hStep:term with ⟨$b':rcasesPat, $hB:rcasesPat, hEq__⟩; subst hEq__))

local macro "peel_alloc_ok " hEv:ident ", " st':ident " => "
    esV:ident ", " rawDims:ident ", " hEs:ident ", " hDims:ident ", "
    hGe:ident ", " hOk:ident ", " hAl:ident ", " hB:ident : tactic =>
  `(tactic| (
    generalize hOut__ : EvalOutcome.ok $st':ident = out__ at $hEv:ident
    cases $hEv:ident <;> (try cases hOut__)
    rename_i $esV:ident $rawDims:ident _ _ _ outB__ $hGe:ident $hOk:ident $hAl:ident $hEs:ident $hDims:ident $hB:ident _
    cases outB__ <;> simp [EvalOutcome.freeOnExit] at hOut__
    subst $st':ident))

section TopHelpers

private theorem specFns {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv}
    (hRef : RefinesSound rtEnv opEnv spec) : rtEnv.exprFns = (rtEnvSpec opEnv).exprFns := hRef.exprFns_eq

variable {n₀ : Nat} {φ φ₁ φ₂ : AllocId → Option AllocId} {fnEnv : PureExprEnv} {td : TaskId → Bool}
  {envOpt envOrig : Env} {stOpt stOrig stOpt₁ stOrig₁ stOpt₂ stOrig₂ : RuntimeState}

private theorem evalInt_sync (stOpt stOrig : RuntimeState) {e : Expr} (hP : isPureExpr e = true)
    (hE : TopEnvRel(n₀, φ, stOpt.heap, envOpt, envOrig)) :
    PureSync(fun env st => evalIntExpr fnEnv td env st e, envOpt, envOrig, stOpt, stOrig) := by
  pure_sync evalIntExpr_rel fnEnv td (stOpt := stOpt) (stOrig := stOrig) hP hE.val_rel
private theorem evalOptInt_sync (stOpt stOrig : RuntimeState) {oe : Option Expr} {defVal : Int} (hP : isPureOptExpr oe = true)
    (hE : TopEnvRel(n₀, φ, stOpt.heap, envOpt, envOrig)) :
    PureSync(fun env st => evalOptIntExpr fnEnv td env st oe defVal, envOpt, envOrig, stOpt, stOrig) := by
  pure_sync evalOptIntExpr_rel fnEnv td (stOpt := stOpt) (stOrig := stOrig) defVal hP hE.val_rel
private theorem evalInterval_sync (stOpt stOrig : RuntimeState) {iv : IntervalExpr} (hP : isPureIntervalExpr iv = true)
    (hE : TopEnvRel(n₀, φ, stOpt.heap, envOpt, envOrig)) :
    PureSync(fun env st => evalIntervalExpr fnEnv td env st iv, envOpt, envOrig, stOpt, stOrig) := by
  pure_sync evalIntervalExpr_rel fnEnv td (stOpt := stOpt) (stOrig := stOrig) hP hE.val_rel
private theorem evalIntervalDef_sync (stOpt stOrig : RuntimeState) {iv : IntervalExpr} (defIv : Interval)
    (hP : isPureIntervalExpr iv = true) (hE : TopEnvRel(n₀, φ, stOpt.heap, envOpt, envOrig)) :
    PureSync(fun env st => evalIntervalExprWithDefault fnEnv td env st iv defIv, envOpt, envOrig, stOpt, stOrig) := by
  pure_sync evalIntervalExprWithDefault_rel fnEnv td (stOpt := stOpt) (stOrig := stOrig) defIv hP hE.val_rel
private theorem evalOptIntervalList_sync (stOpt stOrig : RuntimeState) {bs : BoxExpr} (hP : bs.all isPureIntervalExpr = true)
    (hE : TopEnvRel(n₀, φ, stOpt.heap, envOpt, envOrig)) :
    PureSync(fun env st => evalOptIntervalList fnEnv td env st bs, envOpt, envOrig, stOpt, stOrig) := by
  pure_sync evalOptIntervalList_rel fnEnv td (stOpt := stOpt) (stOrig := stOrig) hP hE.val_rel
private theorem evalOptIntList_sync (stOpt stOrig : RuntimeState) {es : List (Option Expr)} (hP : isPureExprOptList es = true)
    (hE : TopEnvRel(n₀, φ, stOpt.heap, envOpt, envOrig)) :
    PureSync(fun env st => evalOptIntExprList fnEnv td env st es, envOpt, envOrig, stOpt, stOrig) := by
  pure_sync evalOptIntExprList_rel fnEnv td es envOpt envOrig stOpt stOrig hP hE.val_rel
private theorem evalDimExprs_sync (stOpt stOrig : RuntimeState) {dims : List DimExpr} (hP : dims.all isPureDimExpr = true)
    (hE : TopEnvRel(n₀, φ, stOpt.heap, envOpt, envOrig)) :
    PureSync(fun env st => evalDimExprs fnEnv td env st dims 1 DimVal.unfolded, envOpt, envOrig, stOpt, stOrig) := by
  pure_sync evalDimExprs_rel fnEnv td (stOpt := stOpt) (stOrig := stOrig) 1 DimVal.unfolded hP hE.val_rel

private theorem evalLet_sync (stOpt stOrig : RuntimeState) (isCl : Bool) {lets : List (Var × Expr)}
    (hP : isPureExprLets lets = true) (hE : TopEnvRel(n₀, φ, stOpt.heap, envOpt, envOrig)) :
    (∀ {e1 st1}, evalLetExprBindings fnEnv td envOpt stOpt lets = .ok (e1, st1) →
      ∃ e2, stOpt = st1 ∧ evalLetExprBindings fnEnv td envOrig stOrig lets = .ok (e2, stOrig) ∧
        TopEnvRel(n₀, φ, stOpt.heap, applyLetEnv lets e1 isCl, applyLetEnv lets e2 isCl)) ∧
    (∀ {e2 st2}, evalLetExprBindings fnEnv td envOrig stOrig lets = .ok (e2, st2) →
      ∃ e1, stOrig = st2 ∧ evalLetExprBindings fnEnv td envOpt stOpt lets = .ok (e1, stOpt) ∧
        TopEnvRel(n₀, φ, stOpt.heap, applyLetEnv lets e1 isCl, applyLetEnv lets e2 isCl)) := by
  have h := evalLetExprBindings_rel fnEnv td lets envOpt envOrig stOpt stOrig hP hE.val_rel
  cases h1 : evalLetExprBindings fnEnv td envOpt stOpt lets <;>
    cases h2 : evalLetExprBindings fnEnv td envOrig stOrig lets <;> simp only [h1, h2] at h
  · exact ⟨by rintro _ _ ⟨⟩, by rintro _ _ ⟨⟩⟩
  · rename_i p1 p2; rcases p1 with ⟨e1, s1⟩; rcases p2 with ⟨e2, s2⟩
    rcases h with ⟨_, hs1, hs2⟩; dsimp only at hs1 hs2; subst s1; subst s2
    have hE' : TopEnvRel(n₀, φ, stOpt.heap, applyLetEnv lets e1 isCl, applyLetEnv lets e2 isCl) := by
      have := envRel_applyLetEnv isCl hP (by rfl) hE h1 h2; cases isCl <;> simpa using this
    exact ⟨by rintro _ _ ⟨⟩; exact ⟨e2, rfl, rfl, hE'⟩, by rintro _ _ ⟨⟩; exact ⟨e1, rfl, rfl, hE'⟩⟩

private theorem makeBuffer_build_sync (hE : TopEnvRel(n₀, φ, stOpt.heap, envOpt, envOrig)) (sym : Var)
    {baseOpt? baseOrig? : Option RuntimeVal} (es : Int) (dims : List DimVal) (hBase : OptValRel φ baseOpt? baseOrig?)
    (hProps : ∀ p, baseOpt? = some (.ptr (some p)) → (∀ id, p.backing = .alloc id → ∀ (_ : Coord), True) ∧
      (∀ id a, p.backing = .alloc id → id.id < n₀ → stOpt.heap.get? id = some a → a.alive = true)) :
    (∀ {b1}, buildMakeBufferVal baseOpt? es dims = .ok b1 → b1.validate = true →
      ∃ b2, buildMakeBufferVal baseOrig? es dims = .ok b2 ∧ b2.validate = true ∧
        TopEnvRel(n₀, φ, stOpt.heap, envOpt.set sym (.buf b1), envOrig.set sym (.buf b2))) ∧
    (∀ {b2}, buildMakeBufferVal baseOrig? es dims = .ok b2 → b2.validate = true →
      ∃ b1, buildMakeBufferVal baseOpt? es dims = .ok b1 ∧ b1.validate = true ∧
        TopEnvRel(n₀, φ, stOpt.heap, envOpt.set sym (.buf b1), envOrig.set sym (.buf b2))) := by
  have hMR := buildMakeBufferVal_rel (φ := φ) (baseOpt? := baseOpt?) (baseOrig? := baseOrig?) es dims
    (by cases baseOpt? <;> cases baseOrig? <;> exact hBase)
  cases h1 : buildMakeBufferVal baseOpt? es dims <;>
    cases h2 : buildMakeBufferVal baseOrig? es dims <;> simp only [h1, h2] at hMR
  · exact ⟨fun h => (by cases h), fun h => (by cases h)⟩
  · rename_i b1 b2
    have hE' : TopEnvRel(n₀, φ, stOpt.heap, envOpt.set sym (.buf b1), envOrig.set sym (.buf b2)) :=
      envRel_set_buf_unmasked hE sym hMR (fun _ _ _ => trivial) (bufCoordMapInRange_makeBuffer h1) fun id a hBk hLt hG =>
        (backing_of_makeBuffer h1).elim (fun hN => by rw [hN] at hBk; cases hBk) fun ⟨p, hp, hEq⟩ => (hProps p hp).2 id a (hEq ▸ hBk) hLt hG
    exact ⟨fun h hV => by cases h; exact ⟨b2, rfl, by unfold BufferVal.validate at hV ⊢; rw [← hMR.1, ← hMR.2.1]; exact hV, hE'⟩,
      fun h hV => by cases h; exact ⟨b1, rfl, by unfold BufferVal.validate at hV ⊢; rw [hMR.1, hMR.2.1]; exact hV, hE'⟩⟩

private theorem lookupBuf_fwd (hE : TopEnvRel(n₀, φ, stOpt.heap, envOpt, envOrig)) {v : Var} {b1 : BufferVal}
    (h1 : envOpt.lookupBuf v = some b1) : ∃ b2, envOrig.lookupBuf v = some b2 ∧ BufRel φ b1 b2 ∧ BufCoordMapInRange b1 := by
  have h := envRel_lookupBuf hE v; rw [h1] at h; cases h2 : envOrig.lookupBuf v <;> rw [h2] at h; · cases h
  exact ⟨_, rfl, h.1, h.2.2.1⟩
private theorem lookupBuf_bwd (hE : TopEnvRel(n₀, φ, stOpt.heap, envOpt, envOrig)) {v : Var} {b2 : BufferVal}
    (h2 : envOrig.lookupBuf v = some b2) : ∃ b1, envOpt.lookupBuf v = some b1 ∧ BufRel φ b1 b2 ∧ BufCoordMapInRange b1 := by
  have h := envRel_lookupBuf hE v; rw [h2] at h; cases h1 : envOpt.lookupBuf v <;> rw [h1] at h; · cases h
  exact ⟨_, rfl, h.1, h.2.2.1⟩
private theorem envRel_set_view_nil (hE : TopEnvRel(n₀, φ, stOpt.heap, envOpt, envOrig)) (sym : Var)
    {src : Var} {srcOpt bOpt bOrig : BufferVal} (hLOpt : envOpt.lookupBuf src = some srcOpt) (hRel : BufRel φ bOpt bOrig)
    (hBk : bOpt.backing = srcOpt.backing ∨ bOpt.backing = .none) (hRng : BufCoordMapInRange bOpt) :
    TopEnvRel(n₀, φ, stOpt.heap, envOpt.set sym (.buf bOpt), envOrig.set sym (.buf bOrig)) :=
  envRel_set_buf_unmasked hE sym hRel (fun _ _ _ => trivial) hRng fun id a hB =>
    hE.init_live src (.buf srcOpt) id a (env_eq_some_buf_of_lookupBuf hLOpt) (hBk.elim (·.symm.trans hB) fun hN => by rw [hN] at hB; cases hB)

private theorem post_refl (hSt : TopStateRel(n₀, φ, stOpt, stOrig)) : TopPost(n₀, φ, φ, stOpt, stOrig, stOpt, stOrig) :=
  ⟨hSt, phiExt_refl _ _ _, heapMetaPreserved_refl _, heapMetaPreserved_refl _⟩
private theorem post_trans (h1 : TopPost(n₀, φ, φ₁, stOpt, stOrig, stOpt₁, stOrig₁))
    (h2 : TopPost(n₀, φ₁, φ₂, stOpt₁, stOrig₁, stOpt₂, stOrig₂)) : TopPost(n₀, φ, φ₂, stOpt, stOrig, stOpt₂, stOrig₂) :=
  ⟨h2.1, phiExt_trans (heapMetaPreserved_length_le h1.2.2.1) (heapMetaPreserved_length_le h1.2.2.2) h1.2.1 h2.2.1,
    heapMetaPreserved_trans h1.2.2.1 h2.2.2.1, heapMetaPreserved_trans h1.2.2.2 h2.2.2.2⟩
private theorem envRel_of_post (hSt : TopStateRel(n₀, φ, stOpt, stOrig)) (hP : TopPost(n₀, φ, φ₁, stOpt, stOrig, stOpt₁, stOrig₁))
    (hE : TopEnvRel(n₀, φ, stOpt.heap, envOpt, envOrig)) : TopEnvRel(n₀, φ₁, stOpt₁.heap, envOpt, envOrig) :=
  envRel_of_step hSt.1.n0_le_opt hSt.1.mask_fresh hP.2.1 hP.2.2.1 hE

private theorem alloc_step_enter (hSt : TopStateRel(n₀, φ, stOpt, stOrig)) (hE : TopEnvRel(n₀, φ, stOpt.heap, envOpt, envOrig))
    (sym : Var) (dims : List DimVal) (es : Int) (storage : MemoryType) :
    let rOpt := stOpt.heap.alloc dims es storage; let rOrig := stOrig.heap.alloc dims es storage
    let φ₁ : AllocId → Option AllocId := fun id => if id == rOpt.1 then some rOrig.1 else φ id
    TopStateRel(n₀, φ₁, { stOpt with heap := rOpt.2.2 }, { stOrig with heap := rOrig.2.2 }) ∧
    TopEnvRel(n₀, φ₁, rOpt.2.2, envOpt.set sym (.buf rOpt.2.1), envOrig.set sym (.buf rOrig.2.1)) ∧
    (∀ {φ' stBodyOpt stBodyOrig},
      TopPost(n₀, φ₁, φ', { stOpt with heap := rOpt.2.2 }, { stOrig with heap := rOrig.2.2 }, stBodyOpt, stBodyOrig) →
      TopPost(n₀, φ, φ', stOpt, stOrig,
        { stBodyOpt with heap := stBodyOpt.heap.freeIfAlive rOpt.1 },
        { stBodyOrig with heap := stBodyOrig.heap.freeIfAlive rOrig.1 })) := by
  obtain ⟨hH, hExt, hM1, hM2, hBuf, _⟩ := heapRel_alloc_sync hSt.1 dims es storage
  refine ⟨hSt.withHeaps hH, envRel_set_buf_unmasked (envRel_of_step hSt.1.n0_le_opt hSt.1.mask_fresh hExt hM1 hE) sym hBuf
    (fun _ _ _ => trivial) (bufCoordMapInRange_alloc _ _ _ _)
    (fun id _ hBk hLt _ => by simp [Heap.alloc] at hBk; subst id; dsimp only at hLt; have := hSt.1.n0_le_opt; omega),
    fun hB => ⟨hB.1.withHeaps (heapRel_freeIfAlive_sync hB.1.1 (hB.2.1.1 _ _ (by simp)) hSt.1.n0_le_opt),
      phiExt_trans (heapMetaPreserved_length_le hM1) (heapMetaPreserved_length_le hM2) hExt hB.2.1,
      heapMetaPreserved_freeIfAlive_of_ge (heapMetaPreserved_trans hM1 hB.2.2.1) (Nat.le_refl _),
      heapMetaPreserved_freeIfAlive_of_ge (heapMetaPreserved_trans hM2 hB.2.2.2) (Nat.le_refl _)⟩⟩

private theorem alloc_direct_enter {symA : Var} {storageA : MemoryType} {esA : Expr} {dimsA : List DimExpr}
    {esValA : Int} {rawDimsA : List DimVal}
    (hSt : TopStateRel(n₀, φ, stOpt, stOrig)) (hE : TopEnvRel(n₀, φ, stOpt.heap, envOpt, envOrig))
    (hPEs : isPureExpr esA = true) (hPDims : dimsA.all isPureDimExpr = true)
    (hEsOpt : evalIntExpr fnEnv (fun _ => true) envOpt stOpt esA = .ok (esValA, stOpt))
    (hEsOrig : evalIntExpr fnEnv (fun _ => true) envOrig stOrig esA = .ok (esValA, stOrig))
    (hDimsOpt : evalDimExprs fnEnv (fun _ => true) envOpt stOpt dimsA 1 DimVal.unfolded = .ok (rawDimsA, stOpt))
    (hDimsOrig : evalDimExprs fnEnv (fun _ => true) envOrig stOrig dimsA 1 DimVal.unfolded = .ok (rawDimsA, stOrig))
    (hEsGe : esValA ≥ 0) (hDimsOk : (dropTrailingBroadcasts rawDimsA).all (fun d => decide (d.allocExtent ≥ 0)) = true) :
    let rOpt := stOpt.heap.alloc (dropTrailingBroadcasts rawDimsA) esValA storageA
    let rOrig := stOrig.heap.alloc (dropTrailingBroadcasts rawDimsA) esValA storageA
    let φ₁ : AllocId → Option AllocId := fun id => if id == rOpt.1 then some rOrig.1 else φ id
    TryAliasInv fnEnv n₀ symA storageA esA dimsA rOpt.1 rOrig.1 rOpt.2.1 rOrig.2.1 esValA rawDimsA
      envOpt envOrig [symA] [symA] φ₁ { stOpt with heap := rOpt.2.2 } { stOrig with heap := rOrig.2.2 }
      (envOpt.set symA (.buf rOpt.2.1)) (envOrig.set symA (.buf rOrig.2.1)) ∧
    (∀ {φ' stBodyOpt stBodyOrig},
      TopStateRel(n₀, φ', stBodyOpt, stBodyOrig) → PhiExtExcept rOpt.1 rOpt.2.2 rOrig.2.2 φ₁ φ' →
      HeapMetaPreserved rOpt.2.2 stBodyOpt.heap → HeapMetaPreserved rOrig.2.2 stBodyOrig.heap →
      TopPost(n₀, φ, φ', stOpt, stOrig,
        { stBodyOpt with heap := stBodyOpt.heap.freeIfAlive rOpt.1 },
        { stBodyOrig with heap := stBodyOrig.heap.freeIfAlive rOrig.1 })) := by
  have hEnt := alloc_step_enter hSt hE symA (dropTrailingBroadcasts rawDimsA) esValA storageA
  obtain ⟨_, _, hM1, hM2, _, _⟩ := heapRel_alloc_sync hSt.1 (dropTrailingBroadcasts rawDimsA) esValA storageA
  refine ⟨{
    st_rel := hEnt.1, env_rel := hEnt.2.1, n0_le_idA := hSt.1.n0_le_opt, phi_idA := by simp
    symA_in_shadowed := List.mem_cons_self, bufA_opt_val := rfl, bufA_orig_val := rfl, esA_ge := hEsGe, dimsA_ok := hDimsOk
    allocA_live := ⟨Alloc.empty (dropTrailingBroadcasts rawDimsA) esValA storageA, by simp [Heap.alloc, Heap.get?], rfl, rfl, rfl, rfl⟩
    esA_eval_opt := fun _ => (evalIntExpr_ok_iff_evalPureInt_ok hPEs).mpr ⟨((evalIntExpr_ok_iff_evalPureInt_ok hPEs).mp hEsOpt).1, rfl⟩
    dimsA_eval_opt := fun _ => evalDimExprs_state_indep fnEnv (fun _ => true) hPDims hDimsOpt
    esA_eval_orig := fun _ => (evalIntExpr_ok_iff_evalPureInt_ok hPEs).mpr ⟨((evalIntExpr_ok_iff_evalPureInt_ok hPEs).mp hEsOrig).1, rfl⟩
    dimsA_eval_orig := fun _ => evalDimExprs_state_indep fnEnv (fun _ => true) hPDims hDimsOrig
    env_symA := ⟨Env.set_same _ _ _, Env.set_same _ _ _⟩
    unshadowed_eq := fun v hv => let hNe : v ≠ symA := fun h => hv (h ▸ List.mem_cons_self); ⟨Env.set_ne _ _ hNe, Env.set_ne _ _ hNe⟩
    idA_tracked := fun v rv hv hHas => if hvs : v = symA then hvs ▸ List.mem_cons_self else
      absurd hHas (hSt.freshIdOpt_absent hE (Nat.le_refl _) v rv (by rwa [Env.set_ne _ _ hvs] at hv))
  }, fun hStB hExtB hM1B hM2B =>
    let ⟨hStF, hExtF⟩ := stateRel_outer_alloc_drop (st1Opt := { stOpt with heap := _ })
      (st1Orig := { stOrig with heap := _ }) hSt hStB hExtB rfl rfl (by simp [Heap.alloc]) (by simp [Heap.alloc])
    ⟨hStF, hExtF, heapMetaPreserved_freeIfAlive_of_ge (heapMetaPreserved_trans hM1 hM1B) (Nat.le_refl _),
      heapMetaPreserved_freeIfAlive_of_ge (heapMetaPreserved_trans hM2 hM2B) (Nat.le_refl _)⟩⟩

private theorem step_loopIters_sound {opEnv : OpEnv} {rtEnv : RuntimeOpEnv} {sym : Var} {body body' : Stmt}
    (ihBody : ∀ {φ : AllocId → Option AllocId} {stOpt stOrig stOpt' : RuntimeState} {envOpt envOrig : Env},
      TopStateRel(n₀, φ, stOpt, stOrig) → TopEnvRel(n₀, φ, stOpt.heap, envOpt, envOrig) →
      EvalStmt rtEnv envOpt stOpt body' (.ok stOpt') →
      ∃ φ' stOrig', EvalStmt (rtEnvSpec opEnv) envOrig stOrig body (.ok stOrig') ∧ TopPost(n₀, φ, φ', stOpt, stOrig, stOpt', stOrig')) :
    ∀ {iters : List Int} {φ : AllocId → Option AllocId} {stOpt stOrig stOpt' : RuntimeState} {envOpt envOrig : Env},
      TopStateRel(n₀, φ, stOpt, stOrig) → TopEnvRel(n₀, φ, stOpt.heap, envOpt, envOrig) →
      EvalLoopIters rtEnv envOpt stOpt sym body' iters (.ok stOpt') →
      ∃ φ' stOrig', EvalLoopIters (rtEnvSpec opEnv) envOrig stOrig sym body iters (.ok stOrig') ∧ TopPost(n₀, φ, φ', stOpt, stOrig, stOpt', stOrig')
  | [], φ, _, stOrig, _, _, envOrig, hSt, _, hL => by cases hL; exact ⟨φ, stOrig, .nil envOrig stOrig sym body, post_refl hSt⟩
  | i :: _, _, _, _, _, _, _, hSt, hE, hL => by
    cases hL with | cons_ok hIter hRest =>
      obtain ⟨_, _, hIter', hP1⟩ := ihBody hSt (envRel_set_int hE sym i) hIter
      obtain ⟨_, _, hRest', hP2⟩ := step_loopIters_sound ihBody hP1.1 (envRel_of_post hSt hP1 hE) hRest
      exact ⟨_, _, .cons_ok hIter' hRest', post_trans hP1 hP2⟩

private theorem step_loopIters_complete {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv} {sym : Var} {body body' : Stmt}
    (ihBody : ∀ {φ : AllocId → Option AllocId} {stOpt stOrig stOrig' : RuntimeState} {envOpt envOrig : Env},
      TopStateRel(n₀, φ, stOpt, stOrig) → TopEnvRel(n₀, φ, stOpt.heap, envOpt, envOrig) →
      EvalStmtValid opEnv spec rtEnv envOrig stOrig body (.ok stOrig') →
      ∃ φ' stOpt', EvalStmtValid opEnv spec rtEnv envOpt stOpt body' (.ok stOpt') ∧ TopPost(n₀, φ, φ', stOpt, stOrig, stOpt', stOrig')) :
    ∀ {iters : List Int} {φ : AllocId → Option AllocId} {stOpt stOrig stOrig' : RuntimeState} {envOpt envOrig : Env},
      TopStateRel(n₀, φ, stOpt, stOrig) → TopEnvRel(n₀, φ, stOpt.heap, envOpt, envOrig) →
      EvalLoopItersValid opEnv spec rtEnv envOrig stOrig sym body iters (.ok stOrig') →
      ∃ φ' stOpt', EvalLoopItersValid opEnv spec rtEnv envOpt stOpt sym body' iters (.ok stOpt') ∧ TopPost(n₀, φ, φ', stOpt, stOrig, stOpt', stOrig')
  | [], φ, stOpt, _, _, envOpt, _, hSt, _, hL => by cases hL; exact ⟨φ, stOpt, .nil envOpt stOpt sym body', post_refl hSt⟩
  | i :: _, _, _, _, _, _, _, hSt, hE, hL => by
    cases hL with | cons_ok hIter hRest =>
      obtain ⟨_, _, hIter', hP1⟩ := ihBody hSt (envRel_set_int hE sym i) hIter
      obtain ⟨_, _, hRest', hP2⟩ := step_loopIters_complete ihBody hP1.1 (envRel_of_post hSt hP1 hE) hRest
      exact ⟨_, _, .cons_ok hIter' hRest', post_trans hP1 hP2⟩

end TopHelpers

/-! #### Direct-Hit `allocate`, `aliasInPlaceStep`, and `aliasInPlaceStepList` -/

section TopMain

variable {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv}

/-- Soundness for the direct hit of `aliasInPlaceStep` on `allocate symA storageA esA dimsA body`
    when `tryAliasTarget symA storageA esA dimsA [symA] [symA] body = some body'`. -/
theorem step_sound_alloc_direct (hRef : RefinesSound rtEnv opEnv spec) {n₀ : Nat}
    {symA : Var} {storageA : MemoryType} {esA : Expr} {dimsA : List DimExpr} {body body' : Stmt}
    {φ : AllocId → Option AllocId} {stOpt stOrig stOpt' : RuntimeState} {envOpt envOrig : Env}
    (hPEs : isPureExpr esA = true) (hPDims : dimsA.all isPureDimExpr = true)
    (hPBody : stmtIsPureSeq body = true) (hCalls : AllCallsInSpec spec body)
    (hTry : tryAliasTarget symA storageA esA dimsA [symA] [symA] body = some body')
    (hSt : TopStateRel(n₀, φ, stOpt, stOrig)) (hE : TopEnvRel(n₀, φ, stOpt.heap, envOpt, envOrig))
    (hEv : EvalStmt rtEnv envOpt stOpt (.allocate symA storageA esA dimsA body') (.ok stOpt')) :
    ∃ φ' stOrig', EvalStmt (rtEnvSpec opEnv) envOrig stOrig (.allocate symA storageA esA dimsA body) (.ok stOrig') ∧
      TopPost(n₀, φ, φ', stOpt, stOrig, stOpt', stOrig') := by
  peel_alloc_ok hEv, stOpt' => _esV, _rawDims, hEsOpt, hDimsOpt, hEsGe, hDimsOk, hAllocOpt, hBodyOpt
  obtain ⟨rfl, hEsOrig⟩ := (evalInt_sync stOpt stOrig hPEs hE).1 hEsOpt
  obtain ⟨rfl, hDOrig⟩ := (evalDimExprs_sync stOpt stOrig hPDims hE).1 hDimsOpt
  have hEnt := alloc_direct_enter (symA := symA) (storageA := storageA) hSt hE hPEs hPDims hEsOpt hEsOrig hDimsOpt hDOrig hEsGe hDimsOk
  rw [hAllocOpt] at hEnt; obtain ⟨hInv, hExit⟩ := hEnt
  obtain ⟨φ', _, hBodyOrig, hStB, hExtB, hM1B, hM2B⟩ := tryAliasTarget_sound_to_spec hRef hPBody hCalls hTry hInv hBodyOpt
  exact ⟨φ', _, .allocate_ok (specFns hRef ▸ hEsOrig) (specFns hRef ▸ hDOrig) hEsGe hDimsOk rfl hBodyOrig,
    hExit hStB hExtB hM1B hM2B⟩

/-- Completeness for the direct hit of `aliasInPlaceStep` on `allocate symA storageA esA dimsA body`
    when `tryAliasTarget symA storageA esA dimsA [symA] [symA] body = some body'`. -/
theorem step_complete_alloc_direct (hRef : rtEnv.Refines opEnv spec) {n₀ : Nat}
    {symA : Var} {storageA : MemoryType} {esA : Expr} {dimsA : List DimExpr} {body body' : Stmt}
    {φ : AllocId → Option AllocId} {stOpt stOrig stOrig' : RuntimeState} {envOpt envOrig : Env}
    (hPEs : isPureExpr esA = true) (hPDims : dimsA.all isPureDimExpr = true) (hPBody : stmtIsPureSeq body = true)
    (hTry : tryAliasTarget symA storageA esA dimsA [symA] [symA] body = some body')
    (hSt : TopStateRel(n₀, φ, stOpt, stOrig)) (hE : TopEnvRel(n₀, φ, stOpt.heap, envOpt, envOrig))
    (hEv : EvalStmtValid opEnv spec rtEnv envOrig stOrig (.allocate symA storageA esA dimsA body) (.ok stOrig')) :
    ∃ φ' stOpt', EvalStmtValid opEnv spec rtEnv envOpt stOpt (.allocate symA storageA esA dimsA body') (.ok stOpt') ∧
      TopPost(n₀, φ, φ', stOpt, stOrig, stOpt', stOrig') := by
  peel_alloc_ok hEv, stOrig' => _esV, _rawDims, hEsOrig, hDimsOrig, hEsGe, hDimsOk, hAllocOrig, hBodyOrig
  obtain ⟨rfl, hEsOpt⟩ := (evalInt_sync stOpt stOrig hPEs hE).2 hEsOrig
  obtain ⟨rfl, hDOpt⟩ := (evalDimExprs_sync stOpt stOrig hPDims hE).2 hDimsOrig
  have hEnt := alloc_direct_enter (symA := symA) (storageA := storageA) hSt hE hPEs hPDims hEsOpt hEsOrig hDOpt hDimsOrig hEsGe hDimsOk
  rw [hAllocOrig] at hEnt; obtain ⟨hInv, hExit⟩ := hEnt
  obtain ⟨φ', _, hBodyOpt, hStB, hExtB, hM1B, hM2B⟩ := tryAliasTarget_complete hRef hPBody hTry hInv hBodyOrig
  exact ⟨φ', _, .allocate_ok hEsOpt hDOpt hEsGe hDimsOk rfl hBodyOpt, hExit hStB hExtB hM1B hM2B⟩

mutual

theorem aliasInPlaceStep_sound_to_spec (hRef : RefinesSound rtEnv opEnv spec) {n₀ : Nat} {s s' : Stmt}
    {φ : AllocId → Option AllocId} {stOpt stOrig stOpt' : RuntimeState} {envOpt envOrig : Env} :
    stmtIsPureSeq s = true → AllCallsInSpec spec s → aliasInPlaceStep s = some s' →
    TopStateRel(n₀, φ, stOpt, stOrig) → TopEnvRel(n₀, φ, stOpt.heap, envOpt, envOrig) →
    EvalStmt rtEnv envOpt stOpt s' (.ok stOpt') →
    ∃ φ' stOrig', EvalStmt (rtEnvSpec opEnv) envOrig stOrig s (.ok stOrig') ∧ TopPost(n₀, φ, φ', stOpt, stOrig, stOpt', stOrig') := by
  intro hP hCalls hStep hSt hE hEv
  match s with
  | .allocate sym storage es dims body =>
    rw [stmtIsPureSeq_allocate] at hP; simp_bool at hP; unfold aliasInPlaceStep at hStep
    cases hTry : tryAliasTarget sym storage es dims [sym] [sym] body with
    | some body' =>
      rw [hTry, Option.some.injEq] at hStep; subst s'
      exact step_sound_alloc_direct hRef hP.1.1 hP.1.2 hP.2 hCalls hTry hSt hE hEv
    | none =>
      rw [hTry, Option.map_eq_some_iff] at hStep; rcases hStep with ⟨body', hStepB, rfl⟩
      peel_alloc_ok hEv, stOpt' => esV, rawDims, hEs, hDims, hEsGe, hDimsOk, hAlloc, hBody
      obtain ⟨rfl, hEs'⟩ := (evalInt_sync stOpt stOrig hP.1.1 hE).1 hEs
      obtain ⟨rfl, hDims'⟩ := (evalDimExprs_sync stOpt stOrig hP.1.2 hE).1 hDims
      have hEnt := alloc_step_enter hSt hE sym (dropTrailingBroadcasts rawDims) esV storage
      rw [hAlloc] at hEnt; obtain ⟨hSt1, hE1, hExit⟩ := hEnt
      obtain ⟨φ', _, hBody', hPostB⟩ := aliasInPlaceStep_sound_to_spec hRef hP.2 hCalls hStepB hSt1 hE1 hBody
      exact ⟨φ', _, .allocate_ok (specFns hRef ▸ hEs') (specFns hRef ▸ hDims') hEsGe hDimsOk rfl hBody', hExit hPostB⟩
  | .letStmt lets body isCl isCo maxS =>
    rw [stmtIsPureSeq_let, Bool.and_eq_true] at hP; peel_step hStep => body', hStepB
    cases hEv with | let_stmt hLets hB =>
      obtain ⟨_, rfl, hLets', hE'⟩ := (evalLet_sync stOpt stOrig isCl hP.1 hE).1 hLets
      obtain ⟨_, _, hB', hPost⟩ := aliasInPlaceStep_sound_to_spec hRef hP.2 hCalls hStepB hSt hE' hB
      exact ⟨_, _, .let_stmt (specFns hRef ▸ hLets') hB', hPost⟩
  | .block stmts =>
    rw [stmtIsPureSeq_block] at hP; peel_step hStep => stmts', hStepL
    cases hEv with | block hBs =>
      obtain ⟨_, _, hBs', hPost⟩ := aliasInPlaceStepList_sound_to_spec hRef hP hCalls hStepL hSt hE hBs
      exact ⟨_, _, .block hBs', hPost⟩
  | .loop sym mw bounds step? body =>
    rw [stmtIsPureSeq_loop] at hP; simp_bool at hP; peel_step hStep => body', hStepB
    cases hEv with | loop hMw hBnd hStp hIters hL =>
      obtain ⟨rfl, hMw'⟩ := (evalInt_sync stOpt stOrig hP.1.1.1 hE).1 hMw
      obtain ⟨rfl, hBnd'⟩ := (evalInterval_sync stOpt stOrig hP.1.1.2 hE).1 hBnd
      obtain ⟨rfl, hStp'⟩ := (evalOptInt_sync stOpt stOrig hP.1.2 hE).1 hStp
      obtain ⟨_, _, hL', hPost⟩ := step_loopIters_sound (aliasInPlaceStep_sound_to_spec hRef hP.2 hCalls hStepB) hSt hE hL
      exact ⟨_, _, .loop (specFns hRef ▸ hMw') (specFns hRef ▸ hBnd') (specFns hRef ▸ hStp') hIters hL', hPost⟩
  | .makeBuffer sym baseE? esE? dims body =>
    rw [stmtIsPureSeq_makeBuffer] at hP; simp_bool at hP; peel_step hStep => body', hStepB
    cases hEv with | makeBuffer_ok hEs hBase hDims hBuild hVal hB =>
      rename_i _ st2Opt _ _ _ _ _; obtain ⟨rfl, hEs'⟩ := (evalOptInt_sync stOpt stOrig hP.1.1.2 hE).1 hEs
      obtain ⟨_, hS2, hBaseOrig, hBaseRel, hBaseProps⟩ := basePair_sound (stOrig := stOrig)
        rtEnv.exprFns (fun _ => true) hE baseE? _ hP.1.1.1 (by cases baseE? <;> rfl) (by cases baseE? <;> exact hBase)
      subst st2Opt; obtain ⟨rfl, hDims'⟩ := (evalDimExprs_sync stOpt stOrig hP.1.2 hE).1 hDims
      obtain ⟨_, hBuild', hVal', hE'⟩ := (makeBuffer_build_sync hE sym _ _ hBaseRel hBaseProps).1 hBuild hVal
      obtain ⟨_, _, hB', hPost⟩ := aliasInPlaceStep_sound_to_spec hRef hP.2 hCalls hStepB hSt hE' hB
      refine ⟨_, _, .makeBuffer_ok (specFns hRef ▸ hEs') ?_ (specFns hRef ▸ hDims') hBuild' hVal' hB', hPost⟩
      cases baseE? with | none => exact hBaseOrig | some _ => rcases hBaseOrig with ⟨bv, hBv, hEq⟩; exact ⟨bv, specFns hRef ▸ hBv, hEq⟩
  | .cloneBuffer sym src body =>
    rw [stmtIsPureSeq_cloneBuffer] at hP; peel_step hStep => body', hStepB
    cases hEv with | cloneBuffer hL hB =>
      obtain ⟨_, hL', hRel, hRng⟩ := lookupBuf_fwd hE hL
      obtain ⟨_, _, hB', hPost⟩ := aliasInPlaceStep_sound_to_spec hRef hP hCalls hStepB hSt
        (envRel_set_view_nil hE sym hL (bufRel_clone hRel) (Or.inl rfl) hRng) hB
      exact ⟨_, _, .cloneBuffer hL' hB', hPost⟩
  | .cropBuffer sym src bounds body =>
    rw [stmtIsPureSeq_cropBuffer, Bool.and_eq_true] at hP; peel_step hStep => body', hStepB
    cases hEv with | cropBuffer hL hBnd hB =>
      obtain ⟨rfl, hBnd'⟩ := (evalOptIntervalList_sync stOpt stOrig hP.1 hE).1 hBnd; obtain ⟨_, hL', hRel, hRng⟩ := lookupBuf_fwd hE hL
      obtain ⟨_, _, hB', hPost⟩ := aliasInPlaceStep_sound_to_spec hRef hP.2 hCalls hStepB hSt
        (envRel_set_view_nil hE sym hL (bufRel_cropBuffer hRel _) (backing_of_cropBuffer _ _) (bufCoordMapInRange_cropBuffer hRng _)) hB
      exact ⟨_, _, .cropBuffer hL' (specFns hRef ▸ hBnd') hB', hPost⟩
  | .cropDim sym src dim bounds body =>
    rw [stmtIsPureSeq_cropDim, Bool.and_eq_true] at hP; peel_step hStep => body', hStepB
    cases hEv with | cropDim hL hIv hB =>
      rename_i _ srcOpt _; obtain ⟨srcOrig, hL', hRel, hRng⟩ := lookupBuf_fwd hE hL
      have hDefEq : (srcOpt.dim dim).bounds = (srcOrig.dim dim).bounds := by simp [BufferVal.dim, hRel.2.1]
      rw [hDefEq] at hIv; obtain ⟨rfl, hIv'⟩ := (evalIntervalDef_sync stOpt stOrig (srcOrig.dim dim).bounds hP.1 hE).1 hIv
      obtain ⟨_, _, hB', hPost⟩ := aliasInPlaceStep_sound_to_spec hRef hP.2 hCalls hStepB hSt
        (envRel_set_view_nil hE sym hL (bufRel_cropDim hRel dim _ _) (backing_of_cropDim _ _ _ _) (bufCoordMapInRange_cropDim hRng _ _ _)) hB
      exact ⟨_, _, .cropDim hL' (specFns hRef ▸ hIv') hB', hPost⟩
  | .sliceBuffer sym src atCoords body =>
    rw [stmtIsPureSeq_sliceBuffer, Bool.and_eq_true] at hP; peel_step hStep => body', hStepB
    cases hEv with | sliceBuffer hL hAt hB =>
      obtain ⟨rfl, hAt'⟩ := (evalOptIntList_sync stOpt stOrig hP.1 hE).1 hAt; obtain ⟨_, hL', hRel, hRng⟩ := lookupBuf_fwd hE hL
      obtain ⟨_, _, hB', hPost⟩ := aliasInPlaceStep_sound_to_spec hRef hP.2 hCalls hStepB hSt
        (envRel_set_view_nil hE sym hL (bufRel_sliceBuffer hRel _) (backing_of_sliceBuffer _ _) (bufCoordMapInRange_sliceBuffer hRng _)) hB
      exact ⟨_, _, .sliceBuffer hL' (specFns hRef ▸ hAt') hB', hPost⟩
  | .sliceDim sym src dim atCoord body =>
    rw [stmtIsPureSeq_sliceDim, Bool.and_eq_true] at hP; peel_step hStep => body', hStepB
    cases hEv with | sliceDim hL hAt hB =>
      obtain ⟨rfl, hAt'⟩ := (evalInt_sync stOpt stOrig hP.1 hE).1 hAt; obtain ⟨_, hL', hRel, hRng⟩ := lookupBuf_fwd hE hL
      obtain ⟨_, _, hB', hPost⟩ := aliasInPlaceStep_sound_to_spec hRef hP.2 hCalls hStepB hSt
        (envRel_set_view_nil hE sym hL (bufRel_sliceDim hRel dim _) (backing_of_sliceDim _ _ _) (bufCoordMapInRange_sliceDim hRng _ _)) hB
      exact ⟨_, _, .sliceDim hL' (specFns hRef ▸ hAt') hB', hPost⟩
  | .transpose sym src perm body =>
    rw [stmtIsPureSeq_transpose] at hP; peel_step hStep => body', hStepB
    cases hEv with | transpose hL hB =>
      obtain ⟨_, hL', hRel, _⟩ := lookupBuf_fwd hE hL
      obtain ⟨_, _, hB', hPost⟩ := aliasInPlaceStep_sound_to_spec hRef hP hCalls hStepB hSt
        (envRel_set_view_nil hE sym hL (bufRel_transpose hRel perm) (Or.inl rfl) (bufCoordMapInRange_transpose _ perm)) hB
      exact ⟨_, _, .transpose hL' hB', hPost⟩
  | .nop | .callStmt .. | .copyStmt .. | .async .. | .check _ => simp [aliasInPlaceStep] at hStep
termination_by structural s

theorem aliasInPlaceStepList_sound_to_spec (hRef : RefinesSound rtEnv opEnv spec) {n₀ : Nat} {ss ss' : List Stmt}
    {φ : AllocId → Option AllocId} {stOpt stOrig stOpt' : RuntimeState} {envOpt envOrig : Env} :
    stmtListIsPureSeq ss = true → AllCallsInSpecList spec ss → aliasInPlaceStepList ss = some ss' →
    TopStateRel(n₀, φ, stOpt, stOrig) → TopEnvRel(n₀, φ, stOpt.heap, envOpt, envOrig) →
    EvalStmts rtEnv envOpt stOpt ss' (.ok stOpt') →
    ∃ φ' stOrig', EvalStmts (rtEnvSpec opEnv) envOrig stOrig ss (.ok stOrig') ∧ TopPost(n₀, φ, φ', stOpt, stOrig, stOpt', stOrig') := by
  intro hP hCalls hStep hSt hE hEv
  match ss with
  | [] => cases hStep
  | s :: rest =>
    simp only [stmtListIsPureSeq, Bool.and_eq_true] at hP; unfold aliasInPlaceStepList at hStep
    cases hs : aliasInPlaceStep s with
    | some s' =>
      rw [hs, Option.some.injEq] at hStep; subst ss'; cases hEv with | cons_ok hS hRest =>
      obtain ⟨_, _, hS', hP1⟩ := aliasInPlaceStep_sound_to_spec hRef hP.1 hCalls.1 hs hSt hE hS
      obtain ⟨_, _, hRest', hP2⟩ := evalStmts_lockstep_sound_to_spec hRef hP.2 hCalls.2
        (stmtListNoMaskEscape_nil hP.2) hP1.1 (envRel_of_post hSt hP1 hE) hRest
      exact ⟨_, _, .cons_ok hS' hRest', post_trans hP1 hP2⟩
    | none =>
      rw [hs, Option.map_eq_some_iff] at hStep; rcases hStep with ⟨rest', hStepR, rfl⟩; cases hEv with | cons_ok hS hRest =>
      obtain ⟨_, _, hS', hP1⟩ := evalStmt_lockstep_sound_to_spec hRef hP.1 hCalls.1 (stmtNoMaskEscape_nil hP.1) hSt hE hS
      obtain ⟨_, _, hRest', hP2⟩ := aliasInPlaceStepList_sound_to_spec hRef hP.2 hCalls.2 hStepR hP1.1 (envRel_of_post hSt hP1 hE) hRest
      exact ⟨_, _, .cons_ok hS' hRest', post_trans hP1 hP2⟩
termination_by structural ss

end

mutual

theorem aliasInPlaceStep_complete (hRef : rtEnv.Refines opEnv spec) {n₀ : Nat} {s s' : Stmt}
    {φ : AllocId → Option AllocId} {stOpt stOrig stOrig' : RuntimeState} {envOpt envOrig : Env} :
    stmtIsPureSeq s = true → aliasInPlaceStep s = some s' →
    TopStateRel(n₀, φ, stOpt, stOrig) → TopEnvRel(n₀, φ, stOpt.heap, envOpt, envOrig) →
    EvalStmtValid opEnv spec rtEnv envOrig stOrig s (.ok stOrig') →
    ∃ φ' stOpt', EvalStmtValid opEnv spec rtEnv envOpt stOpt s' (.ok stOpt') ∧ TopPost(n₀, φ, φ', stOpt, stOrig, stOpt', stOrig') := by
  intro hP hStep hSt hE hEv
  match s with
  | .allocate sym storage es dims body =>
    rw [stmtIsPureSeq_allocate] at hP; simp_bool at hP; unfold aliasInPlaceStep at hStep
    cases hTry : tryAliasTarget sym storage es dims [sym] [sym] body with
    | some body' =>
      rw [hTry, Option.some.injEq] at hStep; subst s'
      exact step_complete_alloc_direct hRef hP.1.1 hP.1.2 hP.2 hTry hSt hE hEv
    | none =>
      rw [hTry, Option.map_eq_some_iff] at hStep; rcases hStep with ⟨body', hStepB, rfl⟩
      peel_alloc_ok hEv, stOrig' => esV, rawDims, hEs, hDims, hEsGe, hDimsOk, hAlloc, hBody
      obtain ⟨rfl, hEs'⟩ := (evalInt_sync stOpt stOrig hP.1.1 hE).2 hEs
      obtain ⟨rfl, hDims'⟩ := (evalDimExprs_sync stOpt stOrig hP.1.2 hE).2 hDims
      have hEnt := alloc_step_enter hSt hE sym (dropTrailingBroadcasts rawDims) esV storage
      rw [hAlloc] at hEnt; obtain ⟨hSt1, hE1, hExit⟩ := hEnt
      obtain ⟨φ', _, hBody', hPostB⟩ := aliasInPlaceStep_complete hRef hP.2 hStepB hSt1 hE1 hBody
      exact ⟨φ', _, .allocate_ok hEs' hDims' hEsGe hDimsOk rfl hBody', hExit hPostB⟩
  | .letStmt lets body isCl isCo maxS =>
    rw [stmtIsPureSeq_let, Bool.and_eq_true] at hP; peel_step hStep => body', hStepB
    cases hEv with | let_stmt hLets hB =>
      obtain ⟨_, rfl, hLets', hE'⟩ := (evalLet_sync stOpt stOrig isCl hP.1 hE).2 hLets
      obtain ⟨_, _, hB', hPost⟩ := aliasInPlaceStep_complete hRef hP.2 hStepB hSt hE' hB
      exact ⟨_, _, .let_stmt hLets' hB', hPost⟩
  | .block stmts =>
    rw [stmtIsPureSeq_block] at hP; peel_step hStep => stmts', hStepL
    cases hEv with | block hBs =>
      obtain ⟨_, _, hBs', hPost⟩ := aliasInPlaceStepList_complete hRef hP hStepL hSt hE hBs
      exact ⟨_, _, .block hBs', hPost⟩
  | .loop sym mw bounds step? body =>
    rw [stmtIsPureSeq_loop] at hP; simp_bool at hP; peel_step hStep => body', hStepB
    cases hEv with | loop hMw hBnd hStp hIters hL =>
      obtain ⟨rfl, hMw'⟩ := (evalInt_sync stOpt stOrig hP.1.1.1 hE).2 hMw
      obtain ⟨rfl, hBnd'⟩ := (evalInterval_sync stOpt stOrig hP.1.1.2 hE).2 hBnd
      obtain ⟨rfl, hStp'⟩ := (evalOptInt_sync stOpt stOrig hP.1.2 hE).2 hStp
      obtain ⟨_, _, hL', hPost⟩ := step_loopIters_complete (aliasInPlaceStep_complete hRef hP.2 hStepB) hSt hE hL
      exact ⟨_, _, .loop hMw' hBnd' hStp' hIters hL', hPost⟩
  | .makeBuffer sym baseE? esE? dims body =>
    rw [stmtIsPureSeq_makeBuffer] at hP; simp_bool at hP; peel_step hStep => body', hStepB
    cases hEv with | makeBuffer_ok hEs hBase hDims hBuild hVal hB =>
      rename_i _ st2Orig _ _ _ _ _; obtain ⟨rfl, hEs'⟩ := (evalOptInt_sync stOpt stOrig hP.1.1.2 hE).2 hEs
      obtain ⟨_, hS2, hBaseOpt, hBaseRel, hBaseProps⟩ := basePair_complete
        rtEnv.exprFns (fun _ => true) hE baseE? _ hP.1.1.1 (by cases baseE? <;> rfl) (by cases baseE? <;> exact hBase)
      subst st2Orig; obtain ⟨rfl, hDims'⟩ := (evalDimExprs_sync stOpt stOrig hP.1.2 hE).2 hDims
      obtain ⟨_, hBuild', hVal', hE'⟩ := (makeBuffer_build_sync hE sym _ _ hBaseRel hBaseProps).2 hBuild hVal
      obtain ⟨_, _, hB', hPost⟩ := aliasInPlaceStep_complete hRef hP.2 hStepB hSt hE' hB
      exact ⟨_, _, .makeBuffer_ok hEs' (by cases baseE? <;> exact hBaseOpt) hDims' hBuild' hVal' hB', hPost⟩
  | .cloneBuffer sym src body =>
    rw [stmtIsPureSeq_cloneBuffer] at hP; peel_step hStep => body', hStepB
    cases hEv with | cloneBuffer hL hB =>
      obtain ⟨_, hL', hRel, hRng⟩ := lookupBuf_bwd hE hL
      obtain ⟨_, _, hB', hPost⟩ := aliasInPlaceStep_complete hRef hP hStepB hSt
        (envRel_set_view_nil hE sym hL' (bufRel_clone hRel) (Or.inl rfl) hRng) hB
      exact ⟨_, _, .cloneBuffer hL' hB', hPost⟩
  | .cropBuffer sym src bounds body =>
    rw [stmtIsPureSeq_cropBuffer, Bool.and_eq_true] at hP; peel_step hStep => body', hStepB
    cases hEv with | cropBuffer hL hBnd hB =>
      obtain ⟨rfl, hBnd'⟩ := (evalOptIntervalList_sync stOpt stOrig hP.1 hE).2 hBnd; obtain ⟨_, hL', hRel, hRng⟩ := lookupBuf_bwd hE hL
      obtain ⟨_, _, hB', hPost⟩ := aliasInPlaceStep_complete hRef hP.2 hStepB hSt
        (envRel_set_view_nil hE sym hL' (bufRel_cropBuffer hRel _) (backing_of_cropBuffer _ _) (bufCoordMapInRange_cropBuffer hRng _)) hB
      exact ⟨_, _, .cropBuffer hL' hBnd' hB', hPost⟩
  | .cropDim sym src dim bounds body =>
    rw [stmtIsPureSeq_cropDim, Bool.and_eq_true] at hP; peel_step hStep => body', hStepB
    cases hEv with | cropDim hL hIv hB =>
      rename_i _ srcOrig _; obtain ⟨srcOpt, hL', hRel, hRng⟩ := lookupBuf_bwd hE hL
      have hDefEq : (srcOpt.dim dim).bounds = (srcOrig.dim dim).bounds := by simp [BufferVal.dim, hRel.2.1]
      rw [← hDefEq] at hIv; obtain ⟨rfl, hIv'⟩ := (evalIntervalDef_sync stOpt stOrig (srcOpt.dim dim).bounds hP.1 hE).2 hIv
      obtain ⟨_, _, hB', hPost⟩ := aliasInPlaceStep_complete hRef hP.2 hStepB hSt
        (envRel_set_view_nil hE sym hL' (bufRel_cropDim hRel dim _ _) (backing_of_cropDim _ _ _ _) (bufCoordMapInRange_cropDim hRng _ _ _)) hB
      exact ⟨_, _, .cropDim hL' hIv' hB', hPost⟩
  | .sliceBuffer sym src atCoords body =>
    rw [stmtIsPureSeq_sliceBuffer, Bool.and_eq_true] at hP; peel_step hStep => body', hStepB
    cases hEv with | sliceBuffer hL hAt hB =>
      obtain ⟨rfl, hAt'⟩ := (evalOptIntList_sync stOpt stOrig hP.1 hE).2 hAt; obtain ⟨_, hL', hRel, hRng⟩ := lookupBuf_bwd hE hL
      obtain ⟨_, _, hB', hPost⟩ := aliasInPlaceStep_complete hRef hP.2 hStepB hSt
        (envRel_set_view_nil hE sym hL' (bufRel_sliceBuffer hRel _) (backing_of_sliceBuffer _ _) (bufCoordMapInRange_sliceBuffer hRng _)) hB
      exact ⟨_, _, .sliceBuffer hL' hAt' hB', hPost⟩
  | .sliceDim sym src dim atCoord body =>
    rw [stmtIsPureSeq_sliceDim, Bool.and_eq_true] at hP; peel_step hStep => body', hStepB
    cases hEv with | sliceDim hL hAt hB =>
      obtain ⟨rfl, hAt'⟩ := (evalInt_sync stOpt stOrig hP.1 hE).2 hAt; obtain ⟨_, hL', hRel, hRng⟩ := lookupBuf_bwd hE hL
      obtain ⟨_, _, hB', hPost⟩ := aliasInPlaceStep_complete hRef hP.2 hStepB hSt
        (envRel_set_view_nil hE sym hL' (bufRel_sliceDim hRel dim _) (backing_of_sliceDim _ _ _) (bufCoordMapInRange_sliceDim hRng _ _)) hB
      exact ⟨_, _, .sliceDim hL' hAt' hB', hPost⟩
  | .transpose sym src perm body =>
    rw [stmtIsPureSeq_transpose] at hP; peel_step hStep => body', hStepB
    cases hEv with | transpose hL hB =>
      obtain ⟨_, hL', hRel, _⟩ := lookupBuf_bwd hE hL
      obtain ⟨_, _, hB', hPost⟩ := aliasInPlaceStep_complete hRef hP hStepB hSt
        (envRel_set_view_nil hE sym hL' (bufRel_transpose hRel perm) (Or.inl rfl) (bufCoordMapInRange_transpose _ perm)) hB
      exact ⟨_, _, .transpose hL' hB', hPost⟩
  | .nop | .callStmt .. | .copyStmt .. | .async .. | .check _ => simp [aliasInPlaceStep] at hStep
termination_by structural s

theorem aliasInPlaceStepList_complete (hRef : rtEnv.Refines opEnv spec) {n₀ : Nat} {ss ss' : List Stmt}
    {φ : AllocId → Option AllocId} {stOpt stOrig stOrig' : RuntimeState} {envOpt envOrig : Env} :
    stmtListIsPureSeq ss = true → aliasInPlaceStepList ss = some ss' →
    TopStateRel(n₀, φ, stOpt, stOrig) → TopEnvRel(n₀, φ, stOpt.heap, envOpt, envOrig) →
    EvalStmtsValid opEnv spec rtEnv envOrig stOrig ss (.ok stOrig') →
    ∃ φ' stOpt', EvalStmtsValid opEnv spec rtEnv envOpt stOpt ss' (.ok stOpt') ∧ TopPost(n₀, φ, φ', stOpt, stOrig, stOpt', stOrig') := by
  intro hP hStep hSt hE hEv
  match ss with
  | [] => cases hStep
  | s :: rest =>
    simp only [stmtListIsPureSeq, Bool.and_eq_true] at hP; unfold aliasInPlaceStepList at hStep
    cases hs : aliasInPlaceStep s with
    | some s' =>
      rw [hs, Option.some.injEq] at hStep; subst ss'; cases hEv with | cons_ok hS hRest =>
      obtain ⟨_, _, hS', hP1⟩ := aliasInPlaceStep_complete hRef hP.1 hs hSt hE hS
      obtain ⟨_, _, hRest', hP2⟩ := evalStmtsValid_lockstep_complete hRef hP.2
        (stmtListNoMaskEscape_nil hP.2) hP1.1 (envRel_of_post hSt hP1 hE) hRest
      exact ⟨_, _, .cons_ok hS' hRest', post_trans hP1 hP2⟩
    | none =>
      rw [hs, Option.map_eq_some_iff] at hStep; rcases hStep with ⟨rest', hStepR, rfl⟩; cases hEv with | cons_ok hS hRest =>
      obtain ⟨_, _, hS', hP1⟩ := evalStmtValid_lockstep_complete hRef hP.1 (stmtNoMaskEscape_nil hP.1) hSt hE hS
      obtain ⟨_, _, hRest', hP2⟩ := aliasInPlaceStepList_complete hRef hP.2 hStepR hP1.1 (envRel_of_post hSt hP1 hE) hRest
      exact ⟨_, _, .cons_ok hS' hRest', post_trans hP1 hP2⟩
termination_by structural ss

end

end TopMain

/-! #### Pipeline Entry (`EnvInitOk`), `aliasInPlaceLoop`, and `aliasInPlace` -/

/-- Well-formedness of the initial runtime environment at pipeline entry: every referenced
    heap allocation is currently live, and every buffer has an in-range `CoordMap`. -/
def EnvInitOk (h : Heap) (env : Env) : Prop :=
  ∀ v rv, env v = some rv →
    (∀ id, ValHasAllocId id rv → h.isLive id = true) ∧
    (∀ b, rv = .buf b → BufCoordMapInRange b)

theorem envRel_init {h : Heap} {env : Env} (hInit : EnvInitOk h env) :
    EnvRel h.allocs.length (fun id => if id.id < h.allocs.length then some id else none)
      (fun _ _ => True) [] h env env :=
  have hBkRel : ∀ {bk : BufBacking}, (∀ id, bk = .alloc id → h.isLive id = true) →
      BackingRel (fun id => if id.id < h.allocs.length then some id else none) bk bk := fun {bk} hLive => by
    cases bk with
    | none => trivial | const _ => rfl
    | alloc id =>
      have hL := hLive id rfl; unfold Heap.isLive at hL
      cases hG : h.get? id with | none => rw [hG] at hL; cases hL | some _ => simp [BackingRel, (List.getElem?_eq_some_iff.mp hG).1]
  { val_rel := fun v => by
      cases hv : env v with
      | none => trivial
      | some rv =>
        have hLive := (hInit v rv hv).1
        cases rv with
        | int _ | task _ => rfl
        | buf b => exact ⟨rfl, rfl, rfl, hBkRel fun id hbk => hLive id hbk⟩
        | ptr p => cases p with | none => trivial | some q => exact ⟨rfl, hBkRel fun id hbk => hLive id hbk⟩
    mask_ok := fun _ _ _ _ _ _ _ _ _ => trivial, tracked_ok := fun _ _ _ _ _ _ _ => trivial
    range_ok := fun v b hv => (hInit v (.buf b) hv).2 b rfl
    init_live := fun v rv id a hv hHas _ hG => by
      have hL := (hInit v rv hv).1 id hHas; unfold Heap.isLive at hL; rwa [hG] at hL }

private theorem initEq_of_stateRel {st₀ st1 st2 : RuntimeState} {φ : AllocId → Option AllocId}
    (hSt : TopStateRel(st₀.heap.allocs.length, φ, st1, st2)) : InitEq(st₀, st1, st2) :=
  ⟨fun id hid => (hSt.1.init_fixed id hid).2.2, hSt.2.1, hSt.2.2.1, hSt.2.2.2⟩
private theorem initEq_trans_stateRel {st₀ st1 stMid st2 : RuntimeState} {φ : AllocId → Option AllocId}
    (h1 : InitEq(st₀, st1, stMid)) (hSt : TopStateRel(st₀.heap.allocs.length, φ, stMid, st2)) : InitEq(st₀, st1, st2) :=
  ⟨fun id hid => (h1.1 id hid).trans (hSt.1.init_fixed id hid).2.2, h1.2.1.trans hSt.2.1, h1.2.2.1.trans hSt.2.2.1, h1.2.2.2.trans hSt.2.2.2⟩

section TopLoop

variable {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv}

theorem aliasInPlaceLoop_sound_to_spec (hRef : RefinesSound rtEnv opEnv spec) :
    ∀ (fuel : Nat) {s : Stmt} {env : Env} {st₀ stOpt' : RuntimeState},
      stmtIsPureSeq s = true → AllCallsInSpec spec s → EnvInitOk st₀.heap env →
      EvalStmt rtEnv env st₀ (aliasInPlaceLoop fuel s) (.ok stOpt') →
      ∃ stOrig', EvalStmt (rtEnvSpec opEnv) env st₀ s (.ok stOrig') ∧ InitEq(st₀, stOpt', stOrig') := by
  intro fuel s env st₀ stOpt' hP hCalls hInit hEv
  have hBase : EvalStmt rtEnv env st₀ s (.ok stOpt') →
      ∃ stOrig', EvalStmt (rtEnvSpec opEnv) env st₀ s (.ok stOrig') ∧ InitEq(st₀, stOpt', stOrig') := fun hEv' =>
    let ⟨_, stOrig', hOrig, hSt', _, _, _⟩ := evalStmt_lockstep_sound_to_spec hRef hP hCalls (stmtNoMaskEscape_nil hP)
      ⟨heapRel_init st₀.heap, rfl, rfl, rfl⟩ (envRel_init hInit) hEv'
    ⟨stOrig', hOrig, initEq_of_stateRel hSt'⟩
  cases fuel with
  | zero => exact hBase hEv
  | succ fuel =>
    unfold aliasInPlaceLoop at hEv
    cases hStep : aliasInPlaceStep s with
    | none => rw [hStep] at hEv; exact hBase hEv
    | some s' =>
      rw [hStep] at hEv; have hPres := aliasInPlaceStep_preserves spec s s' hStep
      obtain ⟨stMid', hMid, hEq1⟩ := aliasInPlaceLoop_sound_to_spec hRef fuel (hPres.2.1 hP) (hPres.2.2.2 hCalls) hInit hEv
      obtain ⟨_, stOrig', hOrig, hSt', _, _, _⟩ := aliasInPlaceStep_sound_to_spec (rtEnvSpec_refinesSound hRef) hP hCalls hStep
        ⟨heapRel_init st₀.heap, rfl, rfl, rfl⟩ (envRel_init hInit) hMid
      exact ⟨stOrig', hOrig, initEq_trans_stateRel hEq1 hSt'⟩

theorem aliasInPlaceLoop_complete (hRef : rtEnv.Refines opEnv spec) :
    ∀ (fuel : Nat) {s : Stmt} {env : Env} {st₀ stOrig' : RuntimeState},
      stmtIsPureSeq s = true → EnvInitOk st₀.heap env →
      EvalStmtValid opEnv spec rtEnv env st₀ s (.ok stOrig') →
      ∃ stOpt', EvalStmtValid opEnv spec rtEnv env st₀ (aliasInPlaceLoop fuel s) (.ok stOpt') ∧ InitEq(st₀, stOpt', stOrig')
  | 0, _, _, _, stOrig', _, _, hEv => ⟨stOrig', hEv, fun _ _ => rfl, rfl, rfl, rfl⟩
  | fuel + 1, s, env, st₀, stOrig', hP, hInit, hEv => by
    unfold aliasInPlaceLoop
    cases hStep : aliasInPlaceStep s with
    | none => exact ⟨stOrig', hEv, fun _ _ => rfl, rfl, rfl, rfl⟩
    | some s' =>
      have hPres := aliasInPlaceStep_preserves spec s s' hStep
      obtain ⟨_, stMid', hMid, hSt1, _, _, _⟩ := aliasInPlaceStep_complete hRef hP hStep
        ⟨heapRel_init st₀.heap, rfl, rfl, rfl⟩ (envRel_init hInit) hEv
      obtain ⟨stOpt', hOpt, hEq2⟩ := aliasInPlaceLoop_complete hRef fuel (hPres.2.1 hP) hInit hMid
      exact ⟨stOpt', hOpt, initEq_trans_stateRel hEq2 hSt1⟩

/-- Top-level soundness of `aliasInPlace`: every terminating execution of `aliasInPlace s` under
    any `rtEnv` satisfying `RefinesSound rtEnv opEnv spec` is simulated by an execution of `s`
    under `rtEnvSpec opEnv` that leaves all initial heap allocations (`id.id < st₀.heap.allocs.length`)
    and non-heap state identical. -/
theorem aliasInPlace_sound_to_spec (hRef : RefinesSound rtEnv opEnv spec) {s : Stmt} {env : Env} {st₀ stOpt' : RuntimeState}
    (hP : stmtIsPureSeq s = true) (hCalls : AllCallsInSpec spec s) (hInit : EnvInitOk st₀.heap env)
    (hEv : EvalStmt rtEnv env st₀ (aliasInPlace s) (.ok stOpt')) :
    ∃ stOrig', EvalStmt (rtEnvSpec opEnv) env st₀ s (.ok stOrig') ∧ InitEq(st₀, stOpt', stOrig') := by
  unfold aliasInPlace at hEv; simp only [hP, ↓reduceIte] at hEv
  exact aliasInPlaceLoop_sound_to_spec hRef (countAllocates s) hP hCalls hInit hEv

/-- Top-level completeness of `aliasInPlace`: every valid terminating execution of `s` under
    `rtEnv` (satisfying `rtEnv.Refines opEnv spec`) has a matching valid terminating execution of
    `aliasInPlace s` leaving all initial heap allocations and non-heap state identical. -/
theorem aliasInPlace_complete (hRef : rtEnv.Refines opEnv spec) {s : Stmt} {env : Env} {st₀ stOrig' : RuntimeState}
    (hP : stmtIsPureSeq s = true) (hInit : EnvInitOk st₀.heap env)
    (hEv : EvalStmtValid opEnv spec rtEnv env st₀ s (.ok stOrig')) :
    ∃ stOpt', EvalStmtValid opEnv spec rtEnv env st₀ (aliasInPlace s) (.ok stOpt') ∧ InitEq(st₀, stOpt', stOrig') := by
  unfold aliasInPlace; simp only [hP, ↓reduceIte]
  exact aliasInPlaceLoop_complete hRef (countAllocates s) hP hInit hEv

end TopLoop

/-- Bundled syntactic preservation properties of `aliasInPlace`. -/
theorem aliasInPlace_preserves (spec : PipelineSpec) (s : Stmt) :
    stmtMaxVarId (aliasInPlace s) ≤ stmtMaxVarId s ∧
    (stmtIsPureSeq s = true → stmtIsPureSeq (aliasInPlace s) = true) ∧
    (CopyDstVarsDisjoint s → CopyDstVarsDisjoint (aliasInPlace s)) ∧
    (AllCallsInSpec spec s → AllCallsInSpec spec (aliasInPlace s)) := by
  unfold aliasInPlace; split
  · exact aliasInPlaceLoop_preserves spec (countAllocates s) s
  · exact ⟨Nat.le_refl _, id, id, id⟩

end Slinky.Builder
