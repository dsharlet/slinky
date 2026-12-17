/-
Wrapper traversal verification (checkBodyBForInPlace soundness & completeness).
-/

module

public import Slinky.Builder.InPlace.RedexBasic

@[expose] public section

namespace Slinky.Builder

/-! #### 4.4 Wrapper Traversal (`checkBodyBForInPlace`) & Target Search (`tryAliasTarget`) -/

theorem eraseVars_set_of_not_mem {ws : List Var} {env : Env} {sym : Var} {rv : RuntimeVal}
    (h : sym ∉ ws) :
    eraseVars ws (env.set sym rv) = (eraseVars ws env).set sym rv := by
  funext v; unfold eraseVars
  by_cases hvs : v = sym
  · subst v; simp [varIn_eq_false.mpr h, Env.set_same]
  · simp [Env.set_ne _ _ hvs]

theorem eraseVars_set_of_mem_cons {ws : List Var} {env : Env} {sym : Var} {rv : RuntimeVal} :
    eraseVars (sym :: ws.filter (· != sym)) (env.set sym rv) = eraseVars (sym :: ws) env := by
  funext v; unfold eraseVars
  by_cases hvs : v = sym
  · subst v; simp [varIn_eq_true]
  · simp only [Env.set_ne _ _ hvs]
    have hEq : varIn (sym :: ws.filter (· != sym)) v = varIn (sym :: ws) v :=
      Bool.eq_iff_iff.mpr (by simp [varIn_eq_true, List.mem_filter, hvs])
    rw [hEq]

theorem envRel_erase_cons {n₀ : Nat} {φ : AllocId → Option AllocId}
    {mask : AllocId → Coord → Prop} {tracked : List Var} {hOpt : Heap}
    {envOpt envOrig : Env} {ws : List Var} (sym : Var)
    (hE : EnvRel n₀ φ mask tracked hOpt (eraseVars ws envOpt) (eraseVars ws envOrig)) :
    EnvRel n₀ φ mask tracked hOpt (eraseVars (sym :: ws) envOpt) (eraseVars (sym :: ws) envOrig) := by
  have hLift : ∀ {v rv}, eraseVars (sym :: ws) envOpt v = some rv → eraseVars ws envOpt v = some rv := by
    intro v rv hv
    by_cases hmem : v ∈ sym :: ws
    · rw [eraseVars_eq_none hmem] at hv; cases hv
    · rw [eraseVars_eq_self hmem] at hv
      rw [eraseVars_eq_self (fun h => hmem (List.mem_cons_of_mem _ h))]; exact hv
  refine ⟨fun v => ?_, fun v b hv => hE.mask_ok v b (hLift hv),
    fun v rv hv => hE.tracked_ok v rv (hLift hv), fun v b hv => hE.range_ok v b (hLift hv),
    fun v rv id a hv => hE.init_live v rv id a (hLift hv)⟩
  by_cases hmem : v ∈ sym :: ws
  · rw [eraseVars_eq_none hmem, eraseVars_eq_none hmem]; trivial
  · have hNot : v ∉ ws := fun h => hmem (List.mem_cons_of_mem _ h)
    rw [eraseVars_eq_self hmem, eraseVars_eq_self hmem]
    have hv := hE.val_rel v; rw [eraseVars_eq_self hNot, eraseVars_eq_self hNot] at hv; exact hv

private theorem any_false_contra {α : Type} {xs : List α} {p : α → Bool}
    (h : xs.any p = false) {x : α} (hx : x ∈ xs) (hp : p x = true) : False := by
  have : xs.any p = true := List.any_eq_true.mpr ⟨x, hx, hp⟩
  rw [this] at h; cases h

private theorem eraseVars_eq_of_not_any {ws : List Var} {p : Var → Bool}
    (h : ws.any p = false) (env : Env) {v : Var} (hv : p v = true) :
    env v = eraseVars ws env v :=
  (eraseVars_eq_self fun hm => any_false_contra h hm hv).symm

theorem evalLetExprBindings_eraseVars (fnEnv : PureExprEnv) (td : TaskId → Bool) (ws : List Var) :
    ∀ (lets : List (Var × Expr)) (env env' : Env) (st st' : RuntimeState),
      lets.any (fun p => varIn ws p.1) = false →
      exprLetsMentionsAny ws lets = false →
      evalLetExprBindings fnEnv td env st lets = .ok (env', st') →
      evalLetExprBindings fnEnv td (eraseVars ws env) st lets = .ok (eraseVars ws env', st')
  | [], _, _, _, _, _, _, h => by
    simp only [evalLetExprBindings, Except.ok.injEq, Prod.mk.injEq] at h
    rcases h with ⟨rfl, rfl⟩; simp [evalLetExprBindings]
  | (w, e) :: rest, env, env', st, st', hNoW, hNoM, h => by
    simp only [List.any_cons, Bool.or_eq_false_iff] at hNoW
    have hAgE : ∀ v, exprMentionsVar v e = true → env v = eraseVars ws env v :=
      fun _ hv => eraseVars_eq_of_not_any hNoM env (by simp [exprMentionsVarLets, hv])
    have hNoMRest : exprLetsMentionsAny ws rest = false :=
      List.any_eq_false.mpr fun u hu hm => List.any_eq_false.mp hNoM u hu (by simp [exprMentionsVarLets, hm])
    simp only [evalLetExprBindings] at h ⊢
    rw [evalExpr_env_congr_mentions fnEnv td e env (eraseVars ws env) st hAgE] at h
    split_ok h : evalExpr fnEnv td (eraseVars ws env) st e => ⟨val, st1⟩, he
    simp only [he, bind, Except.bind]
    rw [← eraseVars_set_of_not_mem (varIn_eq_false.mp hNoW.1)]
    exact evalLetExprBindings_eraseVars fnEnv td ws rest (env.set w val) env' st1 st' hNoW.2 hNoMRest h

theorem evalLetExprBindings_preserves_unmentioned (fnEnv : PureExprEnv) (td : TaskId → Bool) :
    ∀ (lets : List (Var × Expr)) (env env' : Env) (st st' : RuntimeState) (v : Var),
      lets.any (fun p => p.1 == v) = false →
      evalLetExprBindings fnEnv td env st lets = .ok (env', st') →
      env' v = env v
  | [], _, _, _, _, _, _, h => by
    simp only [evalLetExprBindings, Except.ok.injEq, Prod.mk.injEq] at h; rw [h.1]
  | (w, e) :: rest, env, env', st, st', v, hNB, h => by
    simp only [List.any_cons, Bool.or_eq_false_iff, beq_eq_false_iff_ne] at hNB
    simp only [evalLetExprBindings] at h
    split_ok h : evalExpr fnEnv td env st e => ⟨val, st1⟩, hEx
    rw [evalLetExprBindings_preserves_unmentioned fnEnv td rest (env.set w val) env' st1 st' v hNB.2 h,
        Env.set_ne _ _ (Ne.symm hNB.1)]

theorem lookupBuf_eq_env {env : Env} {v : Var} {b : BufferVal} (h : env.lookupBuf v = some b) :
    env v = some (.buf b) :=
  env_eq_some_buf_of_lookupBuf h

theorem phase1Inv_set_view {n₀ : Nat} {idA idAOrig idB : AllocId}
    {bufBOpt bufBOrig srcOpt srcOrig bOpt bOrig : BufferVal}
    {aliasesA aliasesB : List Var} {sym src : Var}
    {φ : AllocId → Option AllocId}
    {stOpt stOrig : RuntimeState} {envOpt envOrig : Env}
    (hInv : Phase1Inv n₀ idA idAOrig idB bufBOpt bufBOrig aliasesA aliasesB φ stOpt stOrig envOpt envOrig)
    (hSrcNotB : src ∉ aliasesB) (hSymNotB : sym ∉ aliasesB)
    (hLOpt : envOpt.lookupBuf src = some srcOpt)
    (hLOrig : envOrig.lookupBuf src = some srcOrig)
    (hRel : BufRel φ bOpt bOrig)
    (hBkOpt : ∀ id, bOpt.backing = .alloc id → srcOpt.backing = .alloc id)
    (hBkOrig : ∀ id, bOrig.backing = .alloc id → srcOrig.backing = .alloc id)
    (hRange : BufCoordMapInRange bOpt)
    (hAcond : varIn aliasesA src = false → sym ∉ aliasesA) :
    Phase1Inv n₀ idA idAOrig idB bufBOpt bufBOrig
      (if varIn aliasesA src then sym :: aliasesA.filter (· != sym) else aliasesA)
      aliasesB φ stOpt stOrig (envOpt.set sym (.buf bOpt)) (envOrig.set sym (.buf bOrig)) := by
  have _ := hAcond
  obtain ⟨_, _, _, _, hInit⟩ := hInv.lookupBuf_opt hSrcNotB hLOpt
  have hInit' : ∀ id a, bOpt.backing = .alloc id → id.id < n₀ →
      stOpt.heap.get? id = some a → a.alive = true := fun id a hBk => hInit id a (hBkOpt id hBk)
  have hNoB : bOrig.backing ≠ .alloc idB := fun hBk =>
    hSrcNotB (hInv.idB_absent src (.buf srcOrig) (lookupBuf_eq_env hLOrig) (hBkOrig idB hBk))
  split
  · exact hInv.setAliasA hSymNotB hRel hRange hInit' hNoB
  · rename_i hNotA
    have hNoA : bOpt.backing ≠ .alloc idA := fun hBk =>
      (hInv.idA_tracked src (.buf srcOpt) (lookupBuf_eq_env hLOpt) (hBkOpt idA hBk)).elim
        (varIn_eq_false.mp (Bool.eq_false_iff.mpr hNotA)) hSrcNotB
    exact hInv.setFreshBuf hSymNotB hRel hRange hInit' hNoA hNoB

theorem phase1Inv_cloneB {n₀ : Nat} {idA idAOrig idB : AllocId}
    {bufBOpt bufBOrig : BufferVal} {aliasesA aliasesB : List Var} {sym : Var}
    {φ : AllocId → Option AllocId}
    {stOpt stOrig : RuntimeState} {envOpt envOrig : Env}
    (hInv : Phase1Inv n₀ idA idAOrig idB bufBOpt bufBOrig aliasesA aliasesB φ stOpt stOrig envOpt envOrig)
    (hSymNotA : sym ∉ aliasesA) :
    Phase1Inv n₀ idA idAOrig idB bufBOpt bufBOrig aliasesA (sym :: aliasesB.filter (· != sym))
      φ stOpt stOrig (envOpt.set sym (.buf bufBOpt)) (envOrig.set sym (.buf bufBOrig)) :=
  hInv.setAliasB hSymNotA

theorem phase1Inv_alloc {n₀ : Nat} {idA idAOrig idB idNew idNewOrig : AllocId}
    {bufBOpt bufBOrig bNewOpt bNewOrig : BufferVal}
    {aliasesA aliasesB : List Var} {sym : Var}
    {φ : AllocId → Option AllocId}
    {stOpt stOrig : RuntimeState} {hNewOpt hNewOrig : Heap} {envOpt envOrig : Env}
    {dims : List DimVal} {esV : Int} {storage : MemoryType}
    (hInv : Phase1Inv n₀ idA idAOrig idB bufBOpt bufBOrig aliasesA aliasesB φ stOpt stOrig envOpt envOrig)
    (_hSymNotA : sym ∉ aliasesA) (hSymNotB : sym ∉ aliasesB)
    (hAllocOpt : stOpt.heap.alloc dims esV storage = (idNew, bNewOpt, hNewOpt))
    (hAllocOrig : stOrig.heap.alloc dims esV storage = (idNewOrig, bNewOrig, hNewOrig)) :
    let φ₁ : AllocId → Option AllocId := fun id => if id == idNew then some idNewOrig else φ id
    idNew ≠ idA ∧ idNewOrig ≠ idB ∧
    idNew.id = stOpt.heap.allocs.length ∧ idNewOrig.id = stOrig.heap.allocs.length ∧
    HeapMetaPreserved stOpt.heap hNewOpt ∧ HeapMetaPreserved stOrig.heap hNewOrig ∧
    Phase1Inv n₀ idA idAOrig idB bufBOpt bufBOrig aliasesA aliasesB φ₁
      { stOpt with heap := hNewOpt } { stOrig with heap := hNewOrig }
      (envOpt.set sym (.buf bNewOpt)) (envOrig.set sym (.buf bNewOrig)) := by
  have hAS := heapRel_alloc_sync hInv.st_rel.1 dims esV storage
  rw [hAllocOpt, hAllocOrig] at hAS
  rcases hAS with ⟨hHAlloc, hExtAlloc, hMetaOpt, hMetaOrig, hBufRel, _⟩
  have hRange : BufCoordMapInRange bNewOpt := by
    have h := bufCoordMapInRange_alloc stOpt.heap dims esV storage; rw [hAllocOpt] at h; exact h
  unfold Heap.alloc at hAllocOpt hAllocOrig; simp only [Prod.mk.injEq] at hAllocOpt hAllocOrig
  rcases hAllocOpt with ⟨hIdOpt, hBOpt, _⟩; rcases hAllocOrig with ⟨hIdOrig, hBOrig, _⟩
  have hIdALt := (hInv.st_rel.1.dom_lt idA idAOrig hInv.phi_idA).1
  have hIdBLt := hInv.idB_lt; have hN0Le := hInv.st_rel.1.n0_le_opt
  have hNeA : idNew ≠ idA := fun h => by rw [← hIdOpt, allocId_eq_iff] at h; dsimp only at h; omega
  have hNeB : idNewOrig ≠ idB := fun h => by rw [← hIdOrig, allocId_eq_iff] at h; dsimp only at h; omega
  refine ⟨hNeA, hNeB, by rw [← hIdOpt], by rw [← hIdOrig], hMetaOpt, hMetaOrig, ?_⟩
  refine (hInv.withState (hInv.st_rel.withHeaps hHAlloc) hExtAlloc hMetaOpt hMetaOrig).setFreshBuf
    hSymNotB hBufRel hRange
    (fun id _ hBk hLt _ => by rw [← hBOpt, BufBacking.alloc.injEq] at hBk; subst id; dsimp only at hLt; omega)
    (fun hBk => hNeA (by rw [← hBOpt, BufBacking.alloc.injEq] at hBk; rw [← hIdOpt, hBk]))
    (fun hBk => hNeB (by rw [← hBOrig, BufBacking.alloc.injEq] at hBk; rw [← hIdOrig, hBk]))

/-! ##### Bidirectional Transport & Shared Step Helpers for `checkBodyBForInPlace` -/

section Phase1Helpers

variable {n₀ : Nat} {idA idAOrig idB : AllocId} {bufBOpt bufBOrig : BufferVal}
  {aliasesA aliasesB : List Var} {φ : AllocId → Option AllocId}
  {stOpt stOrig : RuntimeState} {envOpt envOrig : Env}
  {fnEnv : PureExprEnv} {td : TaskId → Bool}

private abbrev EvalPair {α : Type} (ev : Env → RuntimeState → Except EvalError (α × RuntimeState))
    (stOpt stOrig : RuntimeState) (envOpt envOrig : Env) : Prop :=
  (∀ {v s}, ev envOpt stOpt = .ok (v, s) → s = stOpt ∧ ev envOrig stOrig = .ok (v, stOrig)) ∧
  (∀ {v s}, ev envOrig stOrig = .ok (v, s) → s = stOrig ∧ ev envOpt stOpt = .ok (v, stOpt))

private abbrev ViewAliases (aliasesA : List Var) (sym src : Var) : List Var :=
  if varIn aliasesA src then sym :: aliasesA.filter (· != sym) else aliasesA

private abbrev ViewBranch (aliasesA aliasesB : List Var) (sym src : Var) (body : Stmt) : Bool :=
  if varIn aliasesA src then
    !varIn aliasesB sym && checkBodyBForInPlace (sym :: aliasesA.filter (· != sym)) aliasesB body
  else
    !varIn aliasesA sym && !varIn aliasesB sym && checkBodyBForInPlace aliasesA aliasesB body

private theorem eraseVars_eq_of_not_list_any {α : Type} {ws : List Var} {xs : List α}
    {p : Var → α → Bool} (h : xs.any (fun x => ws.any (fun w => p w x)) = false)
    (env : Env) {v : Var} (hv : xs.any (p v) = true) : env v = eraseVars ws env v :=
  (eraseVars_eq_self fun hm => by
    obtain ⟨x, hx, hxv⟩ := List.any_eq_true.mp hv
    exact any_false_contra h hx ((List.any_eq_true (p := fun w => p w x)).mpr ⟨v, hm, hxv⟩)).symm

private theorem optBaseEval_eraseVars {env : Env} {st st' : RuntimeState}
    {baseE? : Option Expr} {baseVal? : Option RuntimeVal}
    (hBaseNB : optExprMentionsAny aliasesB baseE? = false) :
    OptBaseEval fnEnv td env st st' baseE? baseVal? ↔
      OptBaseEval fnEnv td (eraseVars aliasesB env) st st' baseE? baseVal? := by
  cases baseE? with
  | none => rfl
  | some be =>
    simp only [OptBaseEval]
    rw [evalExpr_env_congr_mentions fnEnv td be env (eraseVars aliasesB env) st
      (fun _ hv => eraseVars_eq_of_not_any hBaseNB env hv)]

private theorem makeBuffer_noAllocId {env : Env} {st : RuntimeState} {baseE? : Option Expr}
    {baseVal? : Option RuntimeVal} {esV : Int} {rawDims : List DimVal} {buf : BufferVal} {targetId : AllocId}
    (hPure : isPureOptExpr baseE? = true) (hBase : OptBaseEval fnEnv td env st st baseE? baseVal?)
    (hBuild : buildMakeBufferVal baseVal? esV rawDims = .ok buf)
    (hNo : ∀ be u rvu, baseE? = some be → env u = some rvu → exprMentionsVar u be = true →
      ¬ ValHasAllocId targetId rvu) : buf.backing ≠ .alloc targetId := by
  intro hHas
  rcases backing_of_makeBuffer hBuild with hN | ⟨p, hp, hEqB⟩
  · rw [hN] at hHas; cases hHas
  · cases baseE? with
    | none => rw [hBase.1] at hp; cases hp
    | some be =>
      rcases hBase with ⟨bv, hbv, hEq⟩; rw [hEq, Option.some.injEq] at hp; subst bv
      exact evalExpr_noAllocId fnEnv td targetId be env st st (.ptr (some p))
        hPure (fun u rvu hu hm => hNo be u rvu rfl hu hm) hbv (hEqB.symm.trans hHas)

local macro "mk_eval_pair" ev:term "," hCongr:term "," hRel:term : tactic =>
  `(tactic| (
    have hC : ∀ env st, $ev env st = $ev (eraseVars aliasesB env) st := $hCongr
    have hR := $hRel; unfold EvalPair; rw [hC envOpt stOpt, hC envOrig stOrig]
    cases h1 : $ev (eraseVars aliasesB envOpt) stOpt <;>
      cases h2 : $ev (eraseVars aliasesB envOrig) stOrig <;>
      (dsimp only at h1 h2; rw [h1, h2] at hR)
    · exact ⟨fun h => (by cases h), fun h => (by cases h)⟩
    · cases hR
    · cases hR
    · rename_i p1 p2; rcases p1 with ⟨v1, s1⟩; rcases p2 with ⟨v2, s2⟩
      dsimp only at hR; rcases hR with ⟨hV, hS1, hS2⟩; subst hV; subst hS1; subst hS2
      exact ⟨fun h => (by peel_monad at h; rcases h with ⟨hA, hB⟩; subst hA; subst hB; exact ⟨Eq.refl _, Eq.refl _⟩),
             fun h => (by peel_monad at h; rcases h with ⟨hA, hB⟩; subst hA; subst hB; exact ⟨Eq.refl _, Eq.refl _⟩)⟩))

section WithInv

variable (hInv : Phase1Inv n₀ idA idAOrig idB bufBOpt bufBOrig aliasesA aliasesB φ stOpt stOrig envOpt envOrig)
include hInv

private theorem phase1_view {sym src : Var} {body : Stmt} {srcOpt srcOrig : BufferVal}
    {f : BufferVal → BufferVal}
    (hSrcNB : varIn aliasesB src = false) (hBranch : ViewBranch aliasesA aliasesB sym src body = true)
    (hLOpt : envOpt.lookupBuf src = some srcOpt) (hLOrig : envOrig.lookupBuf src = some srcOrig)
    (hRel : BufRel φ (f srcOpt) (f srcOrig))
    (hBk : ∀ b, (f b).backing = b.backing ∨ (f b).backing = .none)
    (hRange : BufCoordMapInRange (f srcOpt)) :
    checkBodyBForInPlace (ViewAliases aliasesA sym src) aliasesB body = true ∧
    Phase1Inv n₀ idA idAOrig idB bufBOpt bufBOrig (ViewAliases aliasesA sym src) aliasesB φ stOpt stOrig
      (envOpt.set sym (.buf (f srcOpt))) (envOrig.set sym (.buf (f srcOrig))) := by
  have hDec : sym ∉ aliasesB ∧ (varIn aliasesA src = false → sym ∉ aliasesA) ∧
      checkBodyBForInPlace (ViewAliases aliasesA sym src) aliasesB body = true := by
    unfold ViewBranch at hBranch; split at hBranch <;> simp_bool at hBranch
    · rename_i hT
      exact ⟨varIn_eq_false.mp hBranch.1, fun hF => (by rw [hT] at hF; cases hF), by simp [ViewAliases, hT, hBranch.2]⟩
    · rename_i hF
      exact ⟨varIn_eq_false.mp hBranch.1.2, fun _ => varIn_eq_false.mp hBranch.1.1, by simp [ViewAliases, hF, hBranch.2]⟩
  exact ⟨hDec.2.2, phase1Inv_set_view hInv (varIn_eq_false.mp hSrcNB) hDec.1 hLOpt hLOrig hRel
    (fun _ h => (hBk srcOpt).elim (· ▸ h) (fun hN => by rw [hN] at h; cases h))
    (fun _ h => (hBk srcOrig).elim (· ▸ h) (fun hN => by rw [hN] at h; cases h)) hRange hDec.2.1⟩

private theorem phase1_evalIntExpr {e : Expr}
    (hP : isPureExpr e = true) (hNB : exprMentionsAnyVar aliasesB e = false) :
    EvalPair (fun env st => evalIntExpr fnEnv td env st e) stOpt stOrig envOpt envOrig := by
  mk_eval_pair (fun env st => evalIntExpr fnEnv td env st e),
    (fun env st => evalIntExpr_env_congr_mentions fnEnv td st (fun _ hv => eraseVars_eq_of_not_any hNB env hv)),
    (evalIntExpr_rel fnEnv td (stOpt := stOpt) (stOrig := stOrig) hP hInv.env_noB_rel.val_rel)

private theorem phase1_evalOptIntExpr {e? : Option Expr} {defVal : Int}
    (hP : isPureOptExpr e? = true) (hNB : optExprMentionsAny aliasesB e? = false) :
    EvalPair (fun env st => evalOptIntExpr fnEnv td env st e? defVal) stOpt stOrig envOpt envOrig := by
  mk_eval_pair (fun env st => evalOptIntExpr fnEnv td env st e? defVal),
    (fun env st => by cases e? with | none => rfl | some _ => exact evalIntExpr_env_congr_mentions fnEnv td st (fun _ hv => eraseVars_eq_of_not_any hNB env hv)),
    (evalOptIntExpr_rel fnEnv td (stOpt := stOpt) (stOrig := stOrig) defVal hP hInv.env_noB_rel.val_rel)

private theorem phase1_evalDimExprs {dims : List DimExpr} {ds df : Int}
    (hP : dims.all isPureDimExpr = true) (hNB : dims.any (dimExprMentionsAny aliasesB) = false) :
    EvalPair (fun env st => evalDimExprs fnEnv td env st dims ds df) stOpt stOrig envOpt envOrig := by
  mk_eval_pair (fun env st => evalDimExprs fnEnv td env st dims ds df),
    (fun env st => evalDimExprs_env_congr_mentions fnEnv td st ds df
      (fun _ hv => eraseVars_eq_of_not_list_any (p := dimExprMentionsVar) hNB env hv)),
    (evalDimExprs_rel fnEnv td (stOpt := stOpt) (stOrig := stOrig) ds df hP hInv.env_noB_rel.val_rel)

private theorem phase1_evalOptIntervalList {bounds : BoxExpr}
    (hP : bounds.all isPureIntervalExpr = true) (hNB : bounds.any (intervalMentionsAny aliasesB) = false) :
    EvalPair (fun env st => evalOptIntervalList fnEnv td env st bounds) stOpt stOrig envOpt envOrig := by
  mk_eval_pair (fun env st => evalOptIntervalList fnEnv td env st bounds),
    (fun env st => evalOptIntervalList_env_congr_mentions fnEnv td st
      (fun _ hv => eraseVars_eq_of_not_list_any (p := intervalMentionsVar) hNB env hv)),
    (evalOptIntervalList_rel fnEnv td (stOpt := stOpt) (stOrig := stOrig) hP hInv.env_noB_rel.val_rel)

private theorem phase1_evalIntervalWithDefault {bounds : IntervalExpr} {defIv : Interval}
    (hP : isPureIntervalExpr bounds = true) (hNB : intervalMentionsAny aliasesB bounds = false) :
    EvalPair (fun env st => evalIntervalExprWithDefault fnEnv td env st bounds defIv) stOpt stOrig envOpt envOrig := by
  mk_eval_pair (fun env st => evalIntervalExprWithDefault fnEnv td env st bounds defIv),
    (fun env st => evalIntervalExprWithDefault_env_congr_mentions fnEnv td st defIv
      (fun _ hv => eraseVars_eq_of_not_any hNB env hv)),
    (evalIntervalExprWithDefault_rel fnEnv td (stOpt := stOpt) (stOrig := stOrig) defIv hP hInv.env_noB_rel.val_rel)

private theorem phase1_evalOptIntExprList {atCoords : List (Option Expr)}
    (hP : isPureExprOptList atCoords = true) (hNB : exprOptListMentionsAny aliasesB atCoords = false) :
    EvalPair (fun env st => evalOptIntExprList fnEnv td env st atCoords) stOpt stOrig envOpt envOrig := by
  mk_eval_pair (fun env st => evalOptIntExprList fnEnv td env st atCoords),
    (fun env st => evalOptIntExprList_env_congr_mentions fnEnv td atCoords env (eraseVars aliasesB env) st
      (fun _ hv => eraseVars_eq_of_not_any hNB env hv)),
    (evalOptIntExprList_rel fnEnv td atCoords _ _ stOpt stOrig hP hInv.env_noB_rel.val_rel)

private theorem phase1_alloc_post {idNew idNewOrig : AllocId}
    {φ' : AllocId → Option AllocId} {mask' : AllocId → Coord → Prop}
    {stBodyOpt stBodyOrig : RuntimeState} {hNewOpt hNewOrig : Heap}
    (hNeA : idNew ≠ idA) (hIdNewEq : idNew.id = stOpt.heap.allocs.length)
    (hIdOrigEq : idNewOrig.id = stOrig.heap.allocs.length)
    (hM1Alloc : HeapMetaPreserved stOpt.heap hNewOpt) (hM2Alloc : HeapMetaPreserved stOrig.heap hNewOrig)
    (hStBody : StateRel n₀ φ' mask' stBodyOpt stBodyOrig)
    (hExtBody : PhiExt hNewOpt hNewOrig
      (fun id => if id == idA then some idB else if id == idNew then some idNewOrig else φ id) φ')
    (hM1Body : HeapMetaPreserved hNewOpt stBodyOpt.heap)
    (hM2Body : HeapMetaPreserved hNewOrig stBodyOrig.heap) :
    StateRel n₀ φ' mask'
      { stBodyOpt with heap := stBodyOpt.heap.freeIfAlive idNew }
      { stBodyOrig with heap := stBodyOrig.heap.freeIfAlive idNewOrig } ∧
    PhiExt stOpt.heap stOrig.heap (fun id => if id == idA then some idB else φ id) φ' ∧
    HeapMetaPreserved stOpt.heap (stBodyOpt.heap.freeIfAlive idNew) ∧
    HeapMetaPreserved stOrig.heap (stBodyOrig.heap.freeIfAlive idNewOrig) := by
  have hφNew : φ' idNew = some idNewOrig := hExtBody.1 idNew idNewOrig (by simp [beq_false_of_ne hNeA])
  refine ⟨hStBody.withHeaps (heapRel_freeIfAlive_sync hStBody.1 hφNew (by rw [hIdNewEq]; exact hInv.st_rel.1.n0_le_opt)),
    ⟨fun id1 id2 h1 => ?_, fun id1 id2 h2 => ?_⟩,
    heapMetaPreserved_freeIfAlive_of_ge (heapMetaPreserved_trans hM1Alloc hM1Body) (by rw [hIdNewEq]),
    heapMetaPreserved_freeIfAlive_of_ge (heapMetaPreserved_trans hM2Alloc hM2Body) (by rw [hIdOrigEq])⟩
  · by_cases hA : id1 = idA
    · subst id1; simp only [beq_self_eq_true, ↓reduceIte, Option.some.injEq] at h1; subst id2
      exact hExtBody.1 idA idB (by simp)
    · simp only [beq_false_of_ne hA, Bool.false_eq_true, ↓reduceIte] at h1
      have hLt := (hInv.st_rel.1.dom_lt id1 id2 h1).1
      have hNeNew : id1 ≠ idNew := fun h => by rw [h, hIdNewEq] at hLt; omega
      exact hExtBody.1 id1 id2 (by simp [beq_false_of_ne hA, beq_false_of_ne hNeNew, h1])
  · rcases hExtBody.2 id1 id2 h2 with hOld | ⟨hGe1, hGe2⟩
    · by_cases hA : id1 = idA
      · subst id1; exact Or.inl (by simpa using hOld)
      · simp only [beq_false_of_ne hA, Bool.false_eq_true, ↓reduceIte] at hOld
        by_cases hN : id1 = idNew
        · subst id1; simp only [beq_self_eq_true, ↓reduceIte, Option.some.injEq] at hOld; subst id2
          exact Or.inr ⟨by rw [hIdNewEq], by rw [hIdOrigEq]⟩
        · simp only [beq_false_of_ne hN, Bool.false_eq_true, ↓reduceIte] at hOld
          exact Or.inl (by simp [beq_false_of_ne hA, hOld])
    · exact Or.inr ⟨Nat.le_trans (heapMetaPreserved_length_le hM1Alloc) hGe1,
        Nat.le_trans (heapMetaPreserved_length_le hM2Alloc) hGe2⟩

private theorem phase1_makeBuffer_build {sym : Var} {baseE? : Option Expr} {esV : Int}
    {rawDims : List DimVal} {baseOpt? baseOrig? : Option RuntimeVal}
    (hSymNB : varIn aliasesB sym = false) (hPureBase : isPureOptExpr baseE? = true)
    (hBaseNA : optExprMentionsAny aliasesA baseE? = false) (hBaseNB : optExprMentionsAny aliasesB baseE? = false)
    (hBaseOpt : OptBaseEval fnEnv td envOpt stOpt stOpt baseE? baseOpt?)
    (hBaseOrig : OptBaseEval fnEnv td envOrig stOrig stOrig baseE? baseOrig?)
    (hBaseRel : OptValRel φ baseOpt? baseOrig?)
    (hBaseLive : ∀ p, baseOpt? = some (.ptr (some p)) →
      ∀ id a, p.backing = .alloc id → id.id < n₀ → stOpt.heap.get? id = some a → a.alive = true) :
    (∀ {bufOpt}, buildMakeBufferVal baseOpt? esV rawDims = .ok bufOpt → bufOpt.validate = true →
      ∃ bufOrig, buildMakeBufferVal baseOrig? esV rawDims = .ok bufOrig ∧ bufOrig.validate = true ∧
        Phase1Inv n₀ idA idAOrig idB bufBOpt bufBOrig aliasesA aliasesB φ stOpt stOrig
          (envOpt.set sym (.buf bufOpt)) (envOrig.set sym (.buf bufOrig))) ∧
    (∀ {bufOrig}, buildMakeBufferVal baseOrig? esV rawDims = .ok bufOrig → bufOrig.validate = true →
      ∃ bufOpt, buildMakeBufferVal baseOpt? esV rawDims = .ok bufOpt ∧ bufOpt.validate = true ∧
        Phase1Inv n₀ idA idAOrig idB bufBOpt bufBOrig aliasesA aliasesB φ stOpt stOrig
          (envOpt.set sym (.buf bufOpt)) (envOrig.set sym (.buf bufOrig))) := by
  have hMR := buildMakeBufferVal_rel (φ := φ) (baseOpt? := baseOpt?) (baseOrig? := baseOrig?)
    esV rawDims (by cases baseOpt? <;> cases baseOrig? <;> exact hBaseRel)
  cases h1 : buildMakeBufferVal baseOpt? esV rawDims <;>
    cases h2 : buildMakeBufferVal baseOrig? esV rawDims <;>
    rw [h1, h2] at hMR
  · exact ⟨fun h => (by cases h), fun h => (by cases h)⟩
  · cases hMR
  · cases hMR
  · rename_i bufOpt bufOrig
    have hInv1 := hInv.setFreshBuf (varIn_eq_false.mp hSymNB) hMR (bufCoordMapInRange_makeBuffer h1)
      (fun id a hBk hLt hG => by
        rcases backing_of_makeBuffer h1 with hN | ⟨p, hp, hEqB⟩
        · rw [hN] at hBk; cases hBk
        · exact hBaseLive p hp id a (hEqB ▸ hBk) hLt hG)
      (makeBuffer_noAllocId hPureBase hBaseOpt h1 fun be u rvu hEq hu hm hId => by
        subst hEq; exact (hInv.idA_tracked u rvu hu hId).elim (any_false_contra hBaseNA · hm) (any_false_contra hBaseNB · hm))
      (makeBuffer_noAllocId hPureBase hBaseOrig h2 fun be u rvu hEq hu hm hId => by
        subst hEq; exact any_false_contra hBaseNB (hInv.idB_absent u rvu hu hId) hm)
    exact ⟨fun h hV => by cases h; exact ⟨bufOrig, rfl, by unfold BufferVal.validate at hV ⊢; rw [← hMR.1, ← hMR.2.1]; exact hV, hInv1⟩,
           fun h hV => by cases h; exact ⟨bufOpt, rfl, by unfold BufferVal.validate at hV ⊢; rw [hMR.1, hMR.2.1]; exact hV, hInv1⟩⟩

private theorem phase1_makeBuffer_opt {sym : Var} {baseE? : Option Expr} {esV : Int}
    {rawDims : List DimVal} {st2Opt : RuntimeState} {baseOpt? : Option RuntimeVal} {bufOpt : BufferVal}
    (hSymNB : varIn aliasesB sym = false) (hPureBase : isPureOptExpr baseE? = true)
    (hBaseNA : optExprMentionsAny aliasesA baseE? = false) (hBaseNB : optExprMentionsAny aliasesB baseE? = false)
    (hBaseOpt : OptBaseEval fnEnv td envOpt stOpt st2Opt baseE? baseOpt?)
    (hBuildOpt : buildMakeBufferVal baseOpt? esV rawDims = .ok bufOpt) (hValOpt : bufOpt.validate = true) :
    st2Opt = stOpt ∧ ∃ baseOrig? bufOrig,
      OptBaseEval fnEnv td envOrig stOrig stOrig baseE? baseOrig? ∧
      buildMakeBufferVal baseOrig? esV rawDims = .ok bufOrig ∧ bufOrig.validate = true ∧
      Phase1Inv n₀ idA idAOrig idB bufBOpt bufBOrig aliasesA aliasesB φ stOpt stOrig
        (envOpt.set sym (.buf bufOpt)) (envOrig.set sym (.buf bufOrig)) := by
  obtain ⟨baseOrig?, rfl, hBaseOrigEr, hBaseRel, hProps⟩ :=
    basePair_sound (stOrig := stOrig) fnEnv td hInv.env_noB_rel baseE? baseOpt?
      hPureBase (by cases baseE? <;> rfl) ((optBaseEval_eraseVars hBaseNB).mp hBaseOpt)
  have hBaseOrig := (optBaseEval_eraseVars hBaseNB).mpr hBaseOrigEr
  obtain ⟨bufOrig, hBuildOrig, hValOrig, hInv1⟩ :=
    (phase1_makeBuffer_build hInv hSymNB hPureBase hBaseNA hBaseNB hBaseOpt hBaseOrig hBaseRel
      (fun p hp => (hProps p hp).2)).1 hBuildOpt hValOpt
  exact ⟨rfl, baseOrig?, bufOrig, hBaseOrig, hBuildOrig, hValOrig, hInv1⟩

private theorem phase1_makeBuffer_orig {sym : Var} {baseE? : Option Expr} {esV : Int}
    {rawDims : List DimVal} {st2Orig : RuntimeState} {baseOrig? : Option RuntimeVal} {bufOrig : BufferVal}
    (hSymNB : varIn aliasesB sym = false) (hPureBase : isPureOptExpr baseE? = true)
    (hBaseNA : optExprMentionsAny aliasesA baseE? = false) (hBaseNB : optExprMentionsAny aliasesB baseE? = false)
    (hBaseOrig : OptBaseEval fnEnv td envOrig stOrig st2Orig baseE? baseOrig?)
    (hBuildOrig : buildMakeBufferVal baseOrig? esV rawDims = .ok bufOrig) (hValOrig : bufOrig.validate = true) :
    st2Orig = stOrig ∧ ∃ baseOpt? bufOpt,
      OptBaseEval fnEnv td envOpt stOpt stOpt baseE? baseOpt? ∧
      buildMakeBufferVal baseOpt? esV rawDims = .ok bufOpt ∧ bufOpt.validate = true ∧
      Phase1Inv n₀ idA idAOrig idB bufBOpt bufBOrig aliasesA aliasesB φ stOpt stOrig
        (envOpt.set sym (.buf bufOpt)) (envOrig.set sym (.buf bufOrig)) := by
  obtain ⟨baseOpt?, rfl, hBaseOptEr, hBaseRel, hProps⟩ :=
    basePair_complete (stOrig := stOrig) fnEnv td hInv.env_noB_rel baseE? baseOrig?
      hPureBase (by cases baseE? <;> rfl) ((optBaseEval_eraseVars hBaseNB).mp hBaseOrig)
  have hBaseOpt := (optBaseEval_eraseVars hBaseNB).mpr hBaseOptEr
  obtain ⟨bufOpt, hBuildOpt, hValOpt, hInv1⟩ :=
    (phase1_makeBuffer_build hInv hSymNB hPureBase hBaseNA hBaseNB hBaseOpt hBaseOrig hBaseRel
      (fun p hp => (hProps p hp).2)).2 hBuildOrig hValOrig
  exact ⟨rfl, baseOpt?, bufOpt, hBaseOpt, hBuildOpt, hValOpt, hInv1⟩

private theorem phase1_let_step {lets : List (Var × Expr)}
    (hPureLets : isPureExprLets lets = true)
    (hNoBound : lets.any (fun (w, _) => varIn aliasesA w || varIn aliasesB w) = false)
    (hNoMA : exprLetsMentionsAny aliasesA lets = false)
    (hNoMB : exprLetsMentionsAny aliasesB lets = false) :
    (∀ {envOpt₁ st1Opt}, evalLetExprBindings fnEnv td envOpt stOpt lets = .ok (envOpt₁, st1Opt) →
      st1Opt = stOpt ∧ ∃ envOrig₁,
        evalLetExprBindings fnEnv td envOrig stOrig lets = .ok (envOrig₁, stOrig) ∧
        Phase1Inv n₀ idA idAOrig idB bufBOpt bufBOrig aliasesA aliasesB φ stOpt stOrig envOpt₁ envOrig₁) ∧
    (∀ {envOrig₁ st1Orig}, evalLetExprBindings fnEnv td envOrig stOrig lets = .ok (envOrig₁, st1Orig) →
      st1Orig = stOrig ∧ ∃ envOpt₁,
        evalLetExprBindings fnEnv td envOpt stOpt lets = .ok (envOpt₁, stOpt) ∧
        Phase1Inv n₀ idA idAOrig idB bufBOpt bufBOrig aliasesA aliasesB φ stOpt stOrig envOpt₁ envOrig₁) := by
  have hNoBoundB : lets.any (fun p => varIn aliasesB p.1) = false :=
    List.any_eq_false.mpr fun p hp hB => List.any_eq_false.mp hNoBound p hp (by simp [hB])
  have hLR := evalLetExprBindings_rel fnEnv td lets
    (eraseVars aliasesB envOpt) (eraseVars aliasesB envOrig) stOpt stOrig hPureLets hInv.env_noB_rel.val_rel
  have hAg : ∀ env v, exprMentionsVarLets v lets = true → eraseVars aliasesB env v = env v :=
    fun env _ hv => (eraseVars_eq_of_not_any hNoMB env hv).symm
  cases h1 : evalLetExprBindings fnEnv td (eraseVars aliasesB envOpt) stOpt lets <;>
    cases h2 : evalLetExprBindings fnEnv td (eraseVars aliasesB envOrig) stOrig lets <;>
    rw [h1, h2] at hLR
  · exact ⟨fun h => (by rw [evalLetExprBindings_eraseVars fnEnv td aliasesB lets _ _ _ _ hNoBoundB hNoMB h] at h1; cases h1),
           fun h => (by rw [evalLetExprBindings_eraseVars fnEnv td aliasesB lets _ _ _ _ hNoBoundB hNoMB h] at h2; cases h2)⟩
  · cases hLR
  · cases hLR
  · rename_i p1 p2; rcases p1 with ⟨envOptEr₁, s1⟩; rcases p2 with ⟨envOrigEr₁, s2⟩
    rcases hLR with ⟨_, hS1, hS2⟩; subst s1; subst s2
    obtain ⟨envOpt₁, hLetsOpt, _⟩ := evalLetExprBindings_env_congr_full fnEnv td lets _ envOpt stOpt stOpt envOptEr₁ (hAg envOpt) h1
    obtain ⟨envOrig₁, hLetsOrig, _⟩ := evalLetExprBindings_env_congr_full fnEnv td lets _ envOrig stOrig stOrig envOrigEr₁ (hAg envOrig) h2
    have hNotBoundB : ∀ v ∈ aliasesB, lets.any (fun p => p.1 == v) = false := fun v hv =>
      List.any_eq_false.mpr fun p hp hEq => List.any_eq_false.mp hNoBound p hp (by simp [varIn_eq_true.mpr (beq_iff_eq.mp hEq ▸ hv)])
    have hEnvNoB1 := envRel_applyLetEnv false hPureLets (by rfl) hInv.env_noB_rel
      (evalLetExprBindings_eraseVars fnEnv td aliasesB lets envOpt envOpt₁ stOpt stOpt hNoBoundB hNoMB hLetsOpt)
      (evalLetExprBindings_eraseVars fnEnv td aliasesB lets envOrig envOrig₁ stOrig stOrig hNoBoundB hNoMB hLetsOrig)
    simp only [applyLetEnv, Bool.false_eq_true, ↓reduceIte, List.filter_nil] at hEnvNoB1
    have hInv1 : Phase1Inv n₀ idA idAOrig idB bufBOpt bufBOrig aliasesA aliasesB φ stOpt stOrig envOpt₁ envOrig₁ :=
      hInv.withEnv
        (fun v hv => ⟨evalLetExprBindings_preserves_unmentioned fnEnv td lets envOpt envOpt₁ stOpt stOpt v (hNotBoundB v hv) hLetsOpt,
          evalLetExprBindings_preserves_unmentioned fnEnv td lets envOrig envOrig₁ stOrig stOrig v (hNotBoundB v hv) hLetsOrig⟩)
        hEnvNoB1
        (fun v rv hv hHas => by
          have hNo : ∀ u rvu, envOpt u = some rvu → exprMentionsVarLets u lets = true → ¬ ValHasAllocId idA rvu :=
            fun u rvu hu hm hId => (hInv.idA_tracked u rvu hu hId).elim (any_false_contra hNoMA · hm) (any_false_contra hNoMB · hm)
          exact (evalLetExprBindings_noAllocId fnEnv td idA lets envOpt stOpt envOpt₁ stOpt hPureLets hNo hLetsOpt v rv hv).elim
            (absurd hHas) (fun ⟨_, hOld⟩ => hInv.idA_tracked v rv hOld hHas))
        (fun v rv hv hHas => by
          have hNo : ∀ u rvu, envOrig u = some rvu → exprMentionsVarLets u lets = true → ¬ ValHasAllocId idB rvu :=
            fun u rvu hu hm hId => any_false_contra hNoMB (hInv.idB_absent u rvu hu hId) hm
          exact (evalLetExprBindings_noAllocId fnEnv td idB lets envOrig stOrig envOrig₁ stOrig hPureLets hNo hLetsOrig v rv hv).elim
            (absurd hHas) (fun ⟨_, hOld⟩ => hInv.idB_absent v rv hOld hHas))
    exact ⟨fun h => (by rw [hLetsOpt] at h; peel_monad at h; rcases h with ⟨rfl, rfl⟩; exact ⟨rfl, envOrig₁, hLetsOrig, hInv1⟩),
           fun h => (by rw [hLetsOrig] at h; peel_monad at h; rcases h with ⟨rfl, rfl⟩; exact ⟨rfl, envOpt₁, hLetsOpt, hInv1⟩)⟩

end WithInv
end Phase1Helpers

/-! ##### Wrapper Soundness & Completeness -/

theorem checkBodyBForInPlace_sound_to_spec {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv}
    (hRef : RefinesSound rtEnv opEnv spec) {n₀ : Nat}
    {idA idAOrig idB : AllocId} {bufBOpt bufBOrig : BufferVal} :
    ∀ {bodyB : Stmt} {aliasesA aliasesB : List Var} {φ : AllocId → Option AllocId}
      {stOpt stOrig stOpt' : RuntimeState} {envOpt envOrig : Env},
      stmtIsPureSeq bodyB = true →
      AllCallsInSpec spec bodyB →
      checkBodyBForInPlace aliasesA aliasesB bodyB = true →
      Phase1Inv n₀ idA idAOrig idB bufBOpt bufBOrig aliasesA aliasesB φ stOpt stOrig envOpt envOrig →
      EvalStmt rtEnv envOpt stOpt bodyB (.ok stOpt') →
      ∃ (φ' : AllocId → Option AllocId) (mask' : AllocId → Coord → Prop) (stOrig' : RuntimeState),
        EvalStmt (rtEnvSpec opEnv) envOrig stOrig bodyB (.ok stOrig') ∧
        StateRel n₀ φ' mask' stOpt' stOrig' ∧
        (∀ id, id ≠ idA → ∀ k, mask' id k) ∧
        PhiExt stOpt.heap stOrig.heap (fun id => if id == idA then some idB else φ id) φ' ∧
        HeapMetaPreserved stOpt.heap stOpt'.heap ∧
        HeapMetaPreserved stOrig.heap stOrig'.heap
  | .callStmt opId inSyms outSyms scalars attrs, aliasesA, aliasesB, φ, stOpt, stOrig, stOpt', envOpt, envOrig,
      hP, hCalls, hChk, hInv, hEv => by
    rw [stmtIsPureSeq_call] at hP; unfold checkBodyBForInPlace at hChk; simp_bool at hChk
    obtain ⟨maskOut, stOrig', hCallOrig, hSt', hMask', _, hM1, hM2⟩ :=
      phase1_call_sound hRef hInv hP hCalls hChk.1 hChk.2 hEv
    exact ⟨fun id => if id == idA then some idB else φ id, maskOut, stOrig', hCallOrig, hSt', hMask',
      phiExt_refl _ _ _, hM1, hM2⟩
  | .block stmts, _, _, _, _, _, _, _, _, hP, hCalls, hChk, hInv, hEv => by
    rw [stmtIsPureSeq_block] at hP; rw [allCallsInSpec_block] at hCalls; unfold checkBodyBForInPlace at hChk
    cases hEv with
    | block hEvS =>
      obtain ⟨φ', mask', stOrig', hOrig, hRest⟩ := checkStmtsForInPlace_sound_to_spec hRef hP hCalls hChk hInv hEvS
      exact ⟨φ', mask', stOrig', .block hOrig, hRest⟩
  | .allocate sym storage es dims body, _, _, _, stOpt, stOrig, stOpt', _, _, hP, hCalls, hChk, hInv, hEv => by
    rw [stmtIsPureSeq_allocate] at hP; rw [allCallsInSpec_allocate] at hCalls
    unfold checkBodyBForInPlace at hChk; simp_bool at hP hChk
    rcases hChk with ⟨⟨⟨⟨hSymNotA, hSymNotB⟩, hEsNB⟩, hDimsNB⟩, hChkBody⟩
    generalize hOutEq : EvalOutcome.ok stOpt' = outAll at hEv
    cases hEv with
    | allocate_fail => cases hOutEq
    | allocate_ok hEsOpt hDimsOpt hEsGe hDimsOk hAllocOpt hBodyOpt =>
      rename_i st1Opt st2Opt esV rawDims idNew bNewOpt hNewOpt outBody
      cases outBody with
      | failed => simp [EvalOutcome.freeOnExit] at hOutEq
      | ok stBodyOpt =>
        simp only [EvalOutcome.freeOnExit, EvalOutcome.ok.injEq] at hOutEq; subst stOpt'
        obtain ⟨rfl, hEsOrig⟩ := (phase1_evalIntExpr hInv hP.1.1 hEsNB).1 hEsOpt
        obtain ⟨rfl, hDOrig⟩ := (phase1_evalDimExprs hInv hP.1.2 hDimsNB).1 hDimsOpt
        rcases hAllocOrig : stOrig.heap.alloc (dropTrailingBroadcasts rawDims) esV storage with ⟨idNewOrig, bNewOrig, hNewOrig⟩
        obtain ⟨hNeA, _, hIdNewEq, hIdOrigEq, hM1Alloc, hM2Alloc, hInv1⟩ :=
          phase1Inv_alloc hInv (varIn_eq_false.mp hSymNotA) (varIn_eq_false.mp hSymNotB) hAllocOpt hAllocOrig
        obtain ⟨φ', mask', stBodyOrig, hBodyOrig, hStBody, hMask', hExtBody, hM1Body, hM2Body⟩ :=
          checkBodyBForInPlace_sound_to_spec hRef hP.2 hCalls hChkBody hInv1 hBodyOpt
        obtain ⟨hStFree, hExtAll, hM1All, hM2All⟩ :=
          phase1_alloc_post hInv hNeA hIdNewEq hIdOrigEq hM1Alloc hM2Alloc hStBody hExtBody hM1Body hM2Body
        rw [hRef.exprFns_eq] at hEsOrig hDOrig
        exact ⟨φ', mask', { stBodyOrig with heap := stBodyOrig.heap.freeIfAlive idNewOrig },
          .allocate_ok hEsOrig hDOrig hEsGe hDimsOk hAllocOrig hBodyOrig,
          hStFree, hMask', hExtAll, hM1All, hM2All⟩
  | .makeBuffer sym baseE? esE? dims body, _, _, _, _, _, _, _, _, hP, hCalls, hChk, hInv, hEv => by
    rw [stmtIsPureSeq_makeBuffer] at hP; rw [allCallsInSpec_makeBuffer] at hCalls
    unfold checkBodyBForInPlace at hChk; simp_bool at hP hChk
    rcases hChk with ⟨⟨⟨⟨⟨⟨_, hSymNB⟩, hBaseNB⟩, hEsNB⟩, hDimsNB⟩, hBaseNA⟩, hChkBody⟩
    cases hEv with
    | makeBuffer_ok hEsOpt hBaseOpt hDimsOpt hBuildOpt hValOpt hBodyOpt =>
      obtain ⟨rfl, hEsOrig⟩ := (phase1_evalOptIntExpr hInv hP.1.1.2 hEsNB).1 hEsOpt
      obtain ⟨rfl, baseOrig?, bufOrig, hBaseOrig, hBuildOrig, hValOrig, hInv1⟩ :=
        phase1_makeBuffer_opt (fnEnv := rtEnv.exprFns) (td := fun _ => true)
          hInv hSymNB hP.1.1.1 hBaseNA hBaseNB (by cases baseE? <;> exact hBaseOpt) hBuildOpt hValOpt
      obtain ⟨rfl, hDOrig⟩ := (phase1_evalDimExprs hInv hP.1.2 hDimsNB).1 hDimsOpt
      obtain ⟨φ', mask', stOrig', hBodyOrig, hRest⟩ :=
        checkBodyBForInPlace_sound_to_spec hRef hP.2 hCalls hChkBody hInv1 hBodyOpt
      rw [hRef.exprFns_eq] at hEsOrig hBaseOrig hDOrig
      exact ⟨φ', mask', stOrig',
        .makeBuffer_ok hEsOrig (by cases baseE? <;> exact hBaseOrig) hDOrig hBuildOrig hValOrig hBodyOrig, hRest⟩
  | .cloneBuffer sym src body, aliasesA, aliasesB, _, _, _, _, _, _, hP, hCalls, hChk, hInv, hEv => by
    rw [stmtIsPureSeq_cloneBuffer] at hP; rw [allCallsInSpec_cloneBuffer] at hCalls; unfold checkBodyBForInPlace at hChk
    cases hEv with
    | cloneBuffer hLOpt hBodyOpt =>
      by_cases hSrcB : varIn aliasesB src = true
      · have hSrcAF : varIn aliasesA src = false :=
          varIn_eq_false.mpr fun hA => hInv.disj_AB src hA (varIn_eq_true.mp hSrcB)
        simp only [hSrcAF, Bool.false_eq_true, ↓reduceIte, hSrcB] at hChk; simp_bool at hChk
        obtain ⟨hE1, hE2⟩ := hInv.aliasesB_eq src (varIn_eq_true.mp hSrcB)
        cases hLOpt.symm.trans (env_lookupBuf_eq_some_iff.mpr hE1)
        obtain ⟨φ', mask', stOrig', hBodyOrig, hRest⟩ :=
          checkBodyBForInPlace_sound_to_spec hRef hP hCalls hChk.2 (hInv.setAliasB (varIn_eq_false.mp hChk.1)) hBodyOpt
        exact ⟨φ', mask', stOrig', .cloneBuffer (env_lookupBuf_eq_some_iff.mpr hE2) hBodyOrig, hRest⟩
      · have hSrcBF : varIn aliasesB src = false := Bool.eq_false_iff.mpr hSrcB
        simp only [hSrcBF, Bool.false_eq_true, ↓reduceIte] at hChk
        obtain ⟨srcOrig, hLOrig, hRel, hRange, _⟩ := hInv.lookupBuf_opt (varIn_eq_false.mp hSrcBF) hLOpt
        obtain ⟨hChkBody, hInv1⟩ := phase1_view (f := BufferVal.clone) hInv hSrcBF hChk hLOpt hLOrig
          (bufRel_clone hRel) (fun _ => Or.inl rfl) hRange
        obtain ⟨φ', mask', stOrig', hBodyOrig, hRest⟩ :=
          checkBodyBForInPlace_sound_to_spec hRef hP hCalls hChkBody hInv1 hBodyOpt
        exact ⟨φ', mask', stOrig', .cloneBuffer hLOrig hBodyOrig, hRest⟩
  | .cropBuffer sym src bounds body, _, _, _, _, _, _, _, _, hP, hCalls, hChk, hInv, hEv => by
    rw [stmtIsPureSeq_cropBuffer] at hP; rw [allCallsInSpec_cropBuffer] at hCalls
    unfold checkBodyBForInPlace at hChk; simp_bool at hP hChk; rcases hChk with ⟨⟨hSrcNB, hBndNB⟩, hBranch⟩
    cases hEv with
    | cropBuffer hLOpt hBndOpt hBodyOpt =>
      obtain ⟨rfl, hBndOrig⟩ := (phase1_evalOptIntervalList hInv hP.1 hBndNB).1 hBndOpt
      obtain ⟨srcOrig, hLOrig, hRel, hRange, _⟩ := hInv.lookupBuf_opt (varIn_eq_false.mp hSrcNB) hLOpt
      obtain ⟨hChkBody, hInv1⟩ := phase1_view (f := (·.cropBuffer _)) hInv hSrcNB hBranch hLOpt hLOrig
        (bufRel_cropBuffer hRel _) (backing_of_cropBuffer · _) (bufCoordMapInRange_cropBuffer hRange _)
      obtain ⟨φ', mask', stOrig', hBodyOrig, hRest⟩ :=
        checkBodyBForInPlace_sound_to_spec hRef hP.2 hCalls hChkBody hInv1 hBodyOpt
      rw [hRef.exprFns_eq] at hBndOrig
      exact ⟨φ', mask', stOrig', .cropBuffer hLOrig hBndOrig hBodyOrig, hRest⟩
  | .cropDim sym src dim bounds body, _, _, _, _, _, _, _, _, hP, hCalls, hChk, hInv, hEv => by
    rw [stmtIsPureSeq_cropDim] at hP; rw [allCallsInSpec_cropDim] at hCalls
    unfold checkBodyBForInPlace at hChk; simp_bool at hP hChk; rcases hChk with ⟨⟨hSrcNB, hBndNB⟩, hBranch⟩
    cases hEv with
    | cropDim hLOpt hIvOpt hBodyOpt =>
      rename_i _ srcOpt _
      obtain ⟨srcOrig, hLOrig, hRel, hRange, _⟩ := hInv.lookupBuf_opt (varIn_eq_false.mp hSrcNB) hLOpt
      have hDimEq : srcOpt.dim dim = srcOrig.dim dim := by simp [BufferVal.dim, hRel.2.1]
      obtain ⟨rfl, hIvOrig⟩ := (phase1_evalIntervalWithDefault hInv hP.1 hBndNB).1 hIvOpt
      obtain ⟨hChkBody, hInv1⟩ := phase1_view (f := (·.cropDim dim _ _)) hInv hSrcNB hBranch hLOpt hLOrig
        (bufRel_cropDim hRel dim _ _) (backing_of_cropDim · dim _ _) (bufCoordMapInRange_cropDim hRange dim _ _)
      obtain ⟨φ', mask', stOrig', hBodyOrig, hRest⟩ :=
        checkBodyBForInPlace_sound_to_spec hRef hP.2 hCalls hChkBody hInv1 hBodyOpt
      rw [hRef.exprFns_eq, hDimEq] at hIvOrig
      exact ⟨φ', mask', stOrig', .cropDim hLOrig hIvOrig hBodyOrig, hRest⟩
  | .sliceBuffer sym src atCoords body, _, _, _, _, _, _, _, _, hP, hCalls, hChk, hInv, hEv => by
    rw [stmtIsPureSeq_sliceBuffer] at hP; rw [allCallsInSpec_sliceBuffer] at hCalls
    unfold checkBodyBForInPlace at hChk; simp_bool at hP hChk; rcases hChk with ⟨⟨hSrcNB, hAtNB⟩, hBranch⟩
    cases hEv with
    | sliceBuffer hLOpt hAtOpt hBodyOpt =>
      obtain ⟨rfl, hAtOrig⟩ := (phase1_evalOptIntExprList hInv hP.1 hAtNB).1 hAtOpt
      obtain ⟨srcOrig, hLOrig, hRel, hRange, _⟩ := hInv.lookupBuf_opt (varIn_eq_false.mp hSrcNB) hLOpt
      obtain ⟨hChkBody, hInv1⟩ := phase1_view (f := (·.sliceBuffer _)) hInv hSrcNB hBranch hLOpt hLOrig
        (bufRel_sliceBuffer hRel _) (backing_of_sliceBuffer · _) (bufCoordMapInRange_sliceBuffer hRange _)
      obtain ⟨φ', mask', stOrig', hBodyOrig, hRest⟩ :=
        checkBodyBForInPlace_sound_to_spec hRef hP.2 hCalls hChkBody hInv1 hBodyOpt
      rw [hRef.exprFns_eq] at hAtOrig
      exact ⟨φ', mask', stOrig', .sliceBuffer hLOrig hAtOrig hBodyOrig, hRest⟩
  | .sliceDim sym src dim atCoord body, _, _, _, _, _, _, _, _, hP, hCalls, hChk, hInv, hEv => by
    rw [stmtIsPureSeq_sliceDim] at hP; rw [allCallsInSpec_sliceDim] at hCalls
    unfold checkBodyBForInPlace at hChk; simp_bool at hP hChk; rcases hChk with ⟨⟨hSrcNB, hAtNB⟩, hBranch⟩
    cases hEv with
    | sliceDim hLOpt hAtOpt hBodyOpt =>
      obtain ⟨rfl, hAtOrig⟩ := (phase1_evalIntExpr hInv hP.1 hAtNB).1 hAtOpt
      obtain ⟨srcOrig, hLOrig, hRel, hRange, _⟩ := hInv.lookupBuf_opt (varIn_eq_false.mp hSrcNB) hLOpt
      obtain ⟨hChkBody, hInv1⟩ := phase1_view (f := (·.sliceDim dim _)) hInv hSrcNB hBranch hLOpt hLOrig
        (bufRel_sliceDim hRel dim _) (backing_of_sliceDim · dim _) (bufCoordMapInRange_sliceDim hRange dim _)
      obtain ⟨φ', mask', stOrig', hBodyOrig, hRest⟩ :=
        checkBodyBForInPlace_sound_to_spec hRef hP.2 hCalls hChkBody hInv1 hBodyOpt
      rw [hRef.exprFns_eq] at hAtOrig
      exact ⟨φ', mask', stOrig', .sliceDim hLOrig hAtOrig hBodyOrig, hRest⟩
  | .transpose sym src perm body, _, _, _, _, _, _, _, _, hP, hCalls, hChk, hInv, hEv => by
    rw [stmtIsPureSeq_transpose] at hP; rw [allCallsInSpec_transpose] at hCalls
    unfold checkBodyBForInPlace at hChk; simp_bool at hChk; rcases hChk with ⟨hSrcNB, hBranch⟩
    cases hEv with
    | transpose hLOpt hBodyOpt =>
      obtain ⟨srcOrig, hLOrig, hRel, _, _⟩ := hInv.lookupBuf_opt (varIn_eq_false.mp hSrcNB) hLOpt
      obtain ⟨hChkBody, hInv1⟩ := phase1_view (f := (·.transpose perm)) hInv hSrcNB hBranch hLOpt hLOrig
        (bufRel_transpose hRel perm) (fun _ => Or.inl rfl) (bufCoordMapInRange_transpose _ perm)
      obtain ⟨φ', mask', stOrig', hBodyOrig, hRest⟩ :=
        checkBodyBForInPlace_sound_to_spec hRef hP hCalls hChkBody hInv1 hBodyOpt
      exact ⟨φ', mask', stOrig', .transpose hLOrig hBodyOrig, hRest⟩
  | .letStmt lets body isCl isCo maxS, _, _, _, _, _, _, _, _, hP, hCalls, hChk, hInv, hEv => by
    rw [stmtIsPureSeq_let] at hP; rw [allCallsInSpec_let] at hCalls
    unfold checkBodyBForInPlace at hChk; simp_bool at hP hChk
    rcases hChk with ⟨⟨⟨⟨rfl, hNoBound⟩, hNoMA⟩, hNoMB⟩, hChkBody⟩
    cases hEv with
    | let_stmt hLetsOpt hBodyOpt =>
      simp only [applyLetEnv, Bool.false_eq_true, ↓reduceIte] at hBodyOpt
      obtain ⟨rfl, envOrig₁, hLetsOrig, hInv1⟩ := (phase1_let_step hInv hP.1 hNoBound hNoMA hNoMB).1 hLetsOpt
      obtain ⟨φ', mask', stOrig', hBodyOrig, hRest⟩ :=
        checkBodyBForInPlace_sound_to_spec hRef hP.2 hCalls hChkBody hInv1 hBodyOpt
      rw [hRef.exprFns_eq] at hLetsOrig
      exact ⟨φ', mask', stOrig', .let_stmt hLetsOrig (by simpa [applyLetEnv] using hBodyOrig), hRest⟩
  | .nop, _, _, _, _, _, _, _, _, _, _, hChk, _, _
  | .copyStmt _ _ _ _ _ _, _, _, _, _, _, _, _, _, _, _, hChk, _, _
  | .loop _ _ _ _ _, _, _, _, _, _, _, _, _, _, _, hChk, _, _
  | .async _ _ _, _, _, _, _, _, _, _, _, _, _, hChk, _, _
  | .check _, _, _, _, _, _, _, _, _, _, _, hChk, _, _ => by simp [checkBodyBForInPlace] at hChk

theorem checkBodyBForInPlace_complete {opEnv : OpEnv} {spec : PipelineSpec} {rtEnv : RuntimeOpEnv}
    (hRef : rtEnv.Refines opEnv spec) {n₀ : Nat}
    {idA idAOrig idB : AllocId} {bufBOpt bufBOrig : BufferVal} :
    ∀ {bodyB : Stmt} {aliasesA aliasesB : List Var} {φ : AllocId → Option AllocId}
      {stOpt stOrig stOrig' : RuntimeState} {envOpt envOrig : Env},
      stmtIsPureSeq bodyB = true →
      checkBodyBForInPlace aliasesA aliasesB bodyB = true →
      Phase1Inv n₀ idA idAOrig idB bufBOpt bufBOrig aliasesA aliasesB φ stOpt stOrig envOpt envOrig →
      EvalStmtValid opEnv spec rtEnv envOrig stOrig bodyB (.ok stOrig') →
      ∃ (φ' : AllocId → Option AllocId) (mask' : AllocId → Coord → Prop) (stOpt' : RuntimeState),
        EvalStmtValid opEnv spec rtEnv envOpt stOpt bodyB (.ok stOpt') ∧
        StateRel n₀ φ' mask' stOpt' stOrig' ∧
        (∀ id, id ≠ idA → ∀ k, mask' id k) ∧
        PhiExt stOpt.heap stOrig.heap (fun id => if id == idA then some idB else φ id) φ' ∧
        HeapMetaPreserved stOpt.heap stOpt'.heap ∧
        HeapMetaPreserved stOrig.heap stOrig'.heap
  | .callStmt opId inSyms outSyms scalars attrs, aliasesA, aliasesB, φ, stOpt, stOrig, stOrig', envOpt, envOrig,
      hP, hChk, hInv, hEv => by
    rw [stmtIsPureSeq_call] at hP; unfold checkBodyBForInPlace at hChk; simp_bool at hChk
    obtain ⟨maskOut, stOpt', hCallOpt, hSt', hMask', _, hM1, hM2⟩ :=
      phase1_call_complete hRef hInv hP hChk.1 hChk.2 hEv
    exact ⟨fun id => if id == idA then some idB else φ id, maskOut, stOpt', hCallOpt, hSt', hMask',
      phiExt_refl _ _ _, hM1, hM2⟩
  | .block stmts, _, _, _, _, _, _, _, _, hP, hChk, hInv, hEv => by
    rw [stmtIsPureSeq_block] at hP; unfold checkBodyBForInPlace at hChk
    cases hEv with
    | block hEvS =>
      obtain ⟨φ', mask', stOpt', hOpt, hRest⟩ := checkStmtsForInPlace_complete hRef hP hChk hInv hEvS
      exact ⟨φ', mask', stOpt', .block hOpt, hRest⟩
  | .allocate sym storage es dims body, _, _, _, stOpt, stOrig, stOrig', _, _, hP, hChk, hInv, hEv => by
    rw [stmtIsPureSeq_allocate] at hP; unfold checkBodyBForInPlace at hChk; simp_bool at hP hChk
    rcases hChk with ⟨⟨⟨⟨hSymNotA, hSymNotB⟩, hEsNB⟩, hDimsNB⟩, hChkBody⟩
    generalize hOutEq : EvalOutcome.ok stOrig' = outAll at hEv
    cases hEv with
    | allocate_ok hEsOrig hDimsOrig hEsGe hDimsOk hAllocOrig hBodyOrig =>
      rename_i st1Orig st2Orig esV rawDims idNewOrig bNewOrig hNewOrig outBody
      cases outBody with
      | failed => simp [EvalOutcome.freeOnExit] at hOutEq
      | ok stBodyOrig =>
        simp only [EvalOutcome.freeOnExit, EvalOutcome.ok.injEq] at hOutEq; subst stOrig'
        obtain ⟨rfl, hEsOpt⟩ := (phase1_evalIntExpr hInv hP.1.1 hEsNB).2 hEsOrig
        obtain ⟨rfl, hDOpt⟩ := (phase1_evalDimExprs hInv hP.1.2 hDimsNB).2 hDimsOrig
        rcases hAllocOpt : stOpt.heap.alloc (dropTrailingBroadcasts rawDims) esV storage with ⟨idNewOpt, bNewOpt, hNewOpt⟩
        obtain ⟨hNeA, _, hIdNewEq, hIdOrigEq, hM1Alloc, hM2Alloc, hInv1⟩ :=
          phase1Inv_alloc hInv (varIn_eq_false.mp hSymNotA) (varIn_eq_false.mp hSymNotB) hAllocOpt hAllocOrig
        obtain ⟨φ', mask', stBodyOpt, hBodyOpt, hStBody, hMask', hExtBody, hM1Body, hM2Body⟩ :=
          checkBodyBForInPlace_complete hRef hP.2 hChkBody hInv1 hBodyOrig
        obtain ⟨hStFree, hExtAll, hM1All, hM2All⟩ :=
          phase1_alloc_post hInv hNeA hIdNewEq hIdOrigEq hM1Alloc hM2Alloc hStBody hExtBody hM1Body hM2Body
        exact ⟨φ', mask', { stBodyOpt with heap := stBodyOpt.heap.freeIfAlive idNewOpt },
          .allocate_ok hEsOpt hDOpt hEsGe hDimsOk hAllocOpt hBodyOpt,
          hStFree, hMask', hExtAll, hM1All, hM2All⟩
  | .makeBuffer sym baseE? esE? dims body, _, _, _, _, _, _, _, _, hP, hChk, hInv, hEv => by
    rw [stmtIsPureSeq_makeBuffer] at hP; unfold checkBodyBForInPlace at hChk; simp_bool at hP hChk
    rcases hChk with ⟨⟨⟨⟨⟨⟨_, hSymNB⟩, hBaseNB⟩, hEsNB⟩, hDimsNB⟩, hBaseNA⟩, hChkBody⟩
    cases hEv with
    | makeBuffer_ok hEsOrig hBaseOrig hDimsOrig hBuildOrig hValOrig hBodyOrig =>
      obtain ⟨rfl, hEsOpt⟩ := (phase1_evalOptIntExpr hInv hP.1.1.2 hEsNB).2 hEsOrig
      obtain ⟨rfl, baseOpt?, bufOpt, hBaseOpt, hBuildOpt, hValOpt, hInv1⟩ :=
        phase1_makeBuffer_orig (fnEnv := rtEnv.exprFns) (td := fun _ => true)
          hInv hSymNB hP.1.1.1 hBaseNA hBaseNB (by cases baseE? <;> exact hBaseOrig) hBuildOrig hValOrig
      obtain ⟨rfl, hDOpt⟩ := (phase1_evalDimExprs hInv hP.1.2 hDimsNB).2 hDimsOrig
      obtain ⟨φ', mask', stOpt', hBodyOpt, hRest⟩ :=
        checkBodyBForInPlace_complete hRef hP.2 hChkBody hInv1 hBodyOrig
      exact ⟨φ', mask', stOpt',
        .makeBuffer_ok hEsOpt (by cases baseE? <;> exact hBaseOpt) hDOpt hBuildOpt hValOpt hBodyOpt, hRest⟩
  | .cloneBuffer sym src body, aliasesA, aliasesB, _, _, _, _, _, _, hP, hChk, hInv, hEv => by
    rw [stmtIsPureSeq_cloneBuffer] at hP; unfold checkBodyBForInPlace at hChk
    cases hEv with
    | cloneBuffer hLOrig hBodyOrig =>
      by_cases hSrcB : varIn aliasesB src = true
      · have hSrcAF : varIn aliasesA src = false :=
          varIn_eq_false.mpr fun hA => hInv.disj_AB src hA (varIn_eq_true.mp hSrcB)
        simp only [hSrcAF, Bool.false_eq_true, ↓reduceIte, hSrcB] at hChk; simp_bool at hChk
        obtain ⟨hE1, hE2⟩ := hInv.aliasesB_eq src (varIn_eq_true.mp hSrcB)
        cases hLOrig.symm.trans (env_lookupBuf_eq_some_iff.mpr hE2)
        obtain ⟨φ', mask', stOpt', hBodyOpt, hRest⟩ :=
          checkBodyBForInPlace_complete hRef hP hChk.2 (hInv.setAliasB (varIn_eq_false.mp hChk.1)) hBodyOrig
        exact ⟨φ', mask', stOpt', .cloneBuffer (env_lookupBuf_eq_some_iff.mpr hE1) hBodyOpt, hRest⟩
      · have hSrcBF : varIn aliasesB src = false := Bool.eq_false_iff.mpr hSrcB
        simp only [hSrcBF, Bool.false_eq_true, ↓reduceIte] at hChk
        obtain ⟨srcOpt, hLOpt, hRel, hRange, _⟩ := hInv.lookupBuf_orig (varIn_eq_false.mp hSrcBF) hLOrig
        obtain ⟨hChkBody, hInv1⟩ := phase1_view (f := BufferVal.clone) hInv hSrcBF hChk hLOpt hLOrig
          (bufRel_clone hRel) (fun _ => Or.inl rfl) hRange
        obtain ⟨φ', mask', stOpt', hBodyOpt, hRest⟩ :=
          checkBodyBForInPlace_complete hRef hP hChkBody hInv1 hBodyOrig
        exact ⟨φ', mask', stOpt', .cloneBuffer hLOpt hBodyOpt, hRest⟩
  | .cropBuffer sym src bounds body, _, _, _, _, _, _, _, _, hP, hChk, hInv, hEv => by
    rw [stmtIsPureSeq_cropBuffer] at hP; unfold checkBodyBForInPlace at hChk; simp_bool at hP hChk
    rcases hChk with ⟨⟨hSrcNB, hBndNB⟩, hBranch⟩
    cases hEv with
    | cropBuffer hLOrig hBndOrig hBodyOrig =>
      obtain ⟨rfl, hBndOpt⟩ := (phase1_evalOptIntervalList hInv hP.1 hBndNB).2 hBndOrig
      obtain ⟨srcOpt, hLOpt, hRel, hRange, _⟩ := hInv.lookupBuf_orig (varIn_eq_false.mp hSrcNB) hLOrig
      obtain ⟨hChkBody, hInv1⟩ := phase1_view (f := (·.cropBuffer _)) hInv hSrcNB hBranch hLOpt hLOrig
        (bufRel_cropBuffer hRel _) (backing_of_cropBuffer · _) (bufCoordMapInRange_cropBuffer hRange _)
      obtain ⟨φ', mask', stOpt', hBodyOpt, hRest⟩ :=
        checkBodyBForInPlace_complete hRef hP.2 hChkBody hInv1 hBodyOrig
      exact ⟨φ', mask', stOpt', .cropBuffer hLOpt hBndOpt hBodyOpt, hRest⟩
  | .cropDim sym src dim bounds body, _, _, _, _, _, _, _, _, hP, hChk, hInv, hEv => by
    rw [stmtIsPureSeq_cropDim] at hP; unfold checkBodyBForInPlace at hChk; simp_bool at hP hChk
    rcases hChk with ⟨⟨hSrcNB, hBndNB⟩, hBranch⟩
    cases hEv with
    | cropDim hLOrig hIvOrig hBodyOrig =>
      rename_i _ srcOrig _
      obtain ⟨srcOpt, hLOpt, hRel, hRange, _⟩ := hInv.lookupBuf_orig (varIn_eq_false.mp hSrcNB) hLOrig
      have hDimEq : srcOpt.dim dim = srcOrig.dim dim := by simp [BufferVal.dim, hRel.2.1]
      obtain ⟨rfl, hIvOpt⟩ := (phase1_evalIntervalWithDefault hInv hP.1 hBndNB).2 hIvOrig
      obtain ⟨hChkBody, hInv1⟩ := phase1_view (f := (·.cropDim dim _ _)) hInv hSrcNB hBranch hLOpt hLOrig
        (bufRel_cropDim hRel dim _ _) (backing_of_cropDim · dim _ _) (bufCoordMapInRange_cropDim hRange dim _ _)
      obtain ⟨φ', mask', stOpt', hBodyOpt, hRest⟩ :=
        checkBodyBForInPlace_complete hRef hP.2 hChkBody hInv1 hBodyOrig
      exact ⟨φ', mask', stOpt', .cropDim hLOpt (by rw [hDimEq]; exact hIvOpt) hBodyOpt, hRest⟩
  | .sliceBuffer sym src atCoords body, _, _, _, _, _, _, _, _, hP, hChk, hInv, hEv => by
    rw [stmtIsPureSeq_sliceBuffer] at hP; unfold checkBodyBForInPlace at hChk; simp_bool at hP hChk
    rcases hChk with ⟨⟨hSrcNB, hAtNB⟩, hBranch⟩
    cases hEv with
    | sliceBuffer hLOrig hAtOrig hBodyOrig =>
      obtain ⟨rfl, hAtOpt⟩ := (phase1_evalOptIntExprList hInv hP.1 hAtNB).2 hAtOrig
      obtain ⟨srcOpt, hLOpt, hRel, hRange, _⟩ := hInv.lookupBuf_orig (varIn_eq_false.mp hSrcNB) hLOrig
      obtain ⟨hChkBody, hInv1⟩ := phase1_view (f := (·.sliceBuffer _)) hInv hSrcNB hBranch hLOpt hLOrig
        (bufRel_sliceBuffer hRel _) (backing_of_sliceBuffer · _) (bufCoordMapInRange_sliceBuffer hRange _)
      obtain ⟨φ', mask', stOpt', hBodyOpt, hRest⟩ :=
        checkBodyBForInPlace_complete hRef hP.2 hChkBody hInv1 hBodyOrig
      exact ⟨φ', mask', stOpt', .sliceBuffer hLOpt hAtOpt hBodyOpt, hRest⟩
  | .sliceDim sym src dim atCoord body, _, _, _, _, _, _, _, _, hP, hChk, hInv, hEv => by
    rw [stmtIsPureSeq_sliceDim] at hP; unfold checkBodyBForInPlace at hChk; simp_bool at hP hChk
    rcases hChk with ⟨⟨hSrcNB, hAtNB⟩, hBranch⟩
    cases hEv with
    | sliceDim hLOrig hAtOrig hBodyOrig =>
      obtain ⟨rfl, hAtOpt⟩ := (phase1_evalIntExpr hInv hP.1 hAtNB).2 hAtOrig
      obtain ⟨srcOpt, hLOpt, hRel, hRange, _⟩ := hInv.lookupBuf_orig (varIn_eq_false.mp hSrcNB) hLOrig
      obtain ⟨hChkBody, hInv1⟩ := phase1_view (f := (·.sliceDim dim _)) hInv hSrcNB hBranch hLOpt hLOrig
        (bufRel_sliceDim hRel dim _) (backing_of_sliceDim · dim _) (bufCoordMapInRange_sliceDim hRange dim _)
      obtain ⟨φ', mask', stOpt', hBodyOpt, hRest⟩ :=
        checkBodyBForInPlace_complete hRef hP.2 hChkBody hInv1 hBodyOrig
      exact ⟨φ', mask', stOpt', .sliceDim hLOpt hAtOpt hBodyOpt, hRest⟩
  | .transpose sym src perm body, _, _, _, _, _, _, _, _, hP, hChk, hInv, hEv => by
    rw [stmtIsPureSeq_transpose] at hP; unfold checkBodyBForInPlace at hChk; simp_bool at hChk
    rcases hChk with ⟨hSrcNB, hBranch⟩
    cases hEv with
    | transpose hLOrig hBodyOrig =>
      obtain ⟨srcOpt, hLOpt, hRel, _, _⟩ := hInv.lookupBuf_orig (varIn_eq_false.mp hSrcNB) hLOrig
      obtain ⟨hChkBody, hInv1⟩ := phase1_view (f := (·.transpose perm)) hInv hSrcNB hBranch hLOpt hLOrig
        (bufRel_transpose hRel perm) (fun _ => Or.inl rfl) (bufCoordMapInRange_transpose _ perm)
      obtain ⟨φ', mask', stOpt', hBodyOpt, hRest⟩ :=
        checkBodyBForInPlace_complete hRef hP hChkBody hInv1 hBodyOrig
      exact ⟨φ', mask', stOpt', .transpose hLOpt hBodyOpt, hRest⟩
  | .letStmt lets body isCl isCo maxS, _, _, _, _, _, _, _, _, hP, hChk, hInv, hEv => by
    rw [stmtIsPureSeq_let] at hP; unfold checkBodyBForInPlace at hChk; simp_bool at hP hChk
    rcases hChk with ⟨⟨⟨⟨rfl, hNoBound⟩, hNoMA⟩, hNoMB⟩, hChkBody⟩
    cases hEv with
    | let_stmt hLetsOrig hBodyOrig =>
      simp only [applyLetEnv, Bool.false_eq_true, ↓reduceIte] at hBodyOrig
      obtain ⟨rfl, envOpt₁, hLetsOpt, hInv1⟩ := (phase1_let_step hInv hP.1 hNoBound hNoMA hNoMB).2 hLetsOrig
      obtain ⟨φ', mask', stOpt', hBodyOpt, hRest⟩ :=
        checkBodyBForInPlace_complete hRef hP.2 hChkBody hInv1 hBodyOrig
      exact ⟨φ', mask', stOpt', .let_stmt hLetsOpt (by simpa [applyLetEnv] using hBodyOpt), hRest⟩
  | .nop, _, _, _, _, _, _, _, _, _, hChk, _, _
  | .copyStmt _ _ _ _ _ _, _, _, _, _, _, _, _, _, _, hChk, _, _
  | .loop _ _ _ _ _, _, _, _, _, _, _, _, _, _, hChk, _, _
  | .async _ _ _, _, _, _, _, _, _, _, _, _, hChk, _, _
  | .check _, _, _, _, _, _, _, _, _, _, hChk, _, _ => by simp [checkBodyBForInPlace] at hChk

end Slinky.Builder
