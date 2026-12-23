/-
Unwinding `PrefixEval` for non-serial loop targets through `emitRawPipeline` and `preWrapPipe`,
yielding a `PrefixLoopMatch` linking any parallel or pipelined loop reached at runtime back to
its `makeLoop` scope `r ≥ 1`, `SimInv`, `ScopeConcValid`, `OuterAllocMap`, and (for pipelined
loops) `PipelinedLoopInfo` (including `SeqSemInv` and zero aliasing indirection).
-/

module

public import Slinky.Builder.Concurrency.PrefixAlias
public import Slinky.Builder.Concurrency.PrefixRaw

@[expose] public section

namespace Slinky.Builder

/-! ### Section 1: `PipelinedLoopInfo` and `PrefixLoopMatch` -/

/-- Named payload for a pipelined loop (`2 ≤ sci.syncStages`) matched in `preWrapPipe`. -/
structure PipelinedLoopInfo (ctx : SimCtx) (r : LoopRef) (sa : ScopeAnalysis)
    (sfi : ScopeFoldInfo) (sci : ScopeConcInfo) (live : LiveMap)
    (rawLoopBody s1Body : Stmt) (envPre loopEnvRaw : Env) (stPre stRaw : RuntimeState) : Type where
  semSym : Var
  initVar : Var
  semId : AllocId
  lbLo : Int
  lbHi : Int
  stepVal : Int
  hS2 : 2 ≤ sci.syncStages
  hSLe : sci.syncStages ≤ (ctx.ap.resolved.scopeItems r).length
  hSem : sci.semSym? = some semSym
  hInit : sci.semInitVar? = some initVar
  hNeVar : semSym ≠ initVar
  hS1EqRaw : s1Body = rawLoopBody
  hEnvEqRaw : envPre = loopEnvRaw
  hStEqRaw : stPre = stRaw
  hLenEq : semId.id + 1 = stRaw.heap.allocs.length
  hLB : evalPureInterval ctx.opEnv.exprFns loopEnvRaw sfi.loopBounds = .ok (some lbLo, some lbHi)
  hStp : evalPureInt ctx.opEnv.exprFns loopEnvRaw sa.step = .ok stepVal
  hPos : 0 < stepVal
  hLkSem : loopEnvRaw.lookupBuf semSym = some (mkSemBuf semId sci.syncStages (max (slinkyDiv (lbHi - lbLo) stepVal) (-1)))
  hSeq0 : SeqSemInv semId sci.syncStages (slinkyDiv (lbHi - lbLo) stepVal) 0 stRaw.sems
  hLiveLt : ∀ v info, live v = some info → ∀ id, info.rootBacking = .alloc id → id.id < semId.id

/-- Exact structural and semantic correspondence linking a parallel or pipelined loop reached
    during prefix execution of `preWrapPipe` back to a loop scope `r ≥ 1` of `makeLoop al`. -/
structure PrefixLoopMatch (ctx : SimCtx)
    (sym : Var) (mwE : Expr) (bounds : IntervalExpr) (stepE? : Option Expr)
    (bodyOpt : Stmt) (envPre : Env) (stPre : RuntimeState) : Type where
  r : LoopRef
  hr1 : 1 ≤ r
  hrLt : r < ctx.spec.loops.size
  fuel : Nat
  hFuel : ctx.spec.loops.size - r < fuel + 1
  sa : ScopeAnalysis
  sfi : ScopeFoldInfo
  sci : ScopeConcInfo
  hFind : ctx.ap.findScope? r = some sa
  hSfi : ctx.fp.findScopeFold? r = some sfi
  hSci : ctx.fp.findScopeConc? r = some sci
  hScCV : ScopeConcValid ctx.spec ctx.fp r sa sfi sci
  hSymEq : sym = sa.loopVar
  hMwEq : mwE = sci.effectiveMaxWorkers
  hBndEq : bounds = sfi.loopBounds
  hStpEq : stepE? = some sa.step
  rawLoopBody : Stmt
  s1Body : Stmt
  nxtBody : Nat
  hBodyOpt : bodyOpt = (implementCopiesAux s1Body nxtBody).1
  hNxtLt : stmtMaxVarId s1Body < nxtBody
  hInPlace : InPlaceBodySteps rawLoopBody s1Body
  hS1PureOrEq : s1Body = rawLoopBody ∨ stmtIsPureSeq s1Body = true
  hS1NoCl : stmtHasNoClosures s1Body = true
  hRawBodyEq : rawLoopBody =
    (ctx.ap.resolved.loopCrops r).foldr (fun (buf, dim) acc =>
      .cropDim buf buf dim ⟨some (.var sa.loopVar), some (.sub (.add (.var sa.loopVar) sa.step) (.const 1))⟩ acc)
    (emitLoopCrops ctx.al r
      ((sortNodesByAliasDepth ctx.al.forest (scopeOwnedNodes ctx.ap r)).foldr (emitBufferDecl ctx.al)
        (if 2 ≤ sci.syncStages then
          match sci.semSym? with
          | some semSym =>
            Stmt.mkBlock (((partitionSyncStages sci.syncStages ((ctx.ap.resolved.scopeItems r).map (scopeItemFn ctx.al fuel))).zipIdx).map
              fun (stgs, s) => emitSyncStage semSym sa.loopVar (sfi.loopBounds.min.getD (.const 0)) sa.step sci.syncStages s stgs)
          | none => Stmt.mkBlock ((ctx.ap.resolved.scopeItems r).map (scopeItemFn ctx.al fuel))
        else Stmt.mkBlock ((ctx.ap.resolved.scopeItems r).map (scopeItemFn ctx.al fuel)))))
  loopEnvRaw : Env
  live : LiveMap
  done : DonePred
  stRaw : RuntimeState
  hLCPar : LiveComplete ctx (ctx.spec.loops.parentOf r) live
  hStepPos : ∀ step, evalPureInt ctx.opEnv.exprFns loopEnvRaw sa.step = .ok step → 0 < step
  hInvLoopOfLB : ∀ iv : Interval, evalPureInterval ctx.opEnv.exprFns loopEnvRaw sfi.loopBounds = .ok (some iv.min, some iv.max) →
    SimInv ctx (ctx.spec.loops.parentOf r) loopEnvRaw live done stRaw ∧
    (∀ mv, sfi.origMinVar? = some mv → loopEnvRaw mv = some (.int iv.min))
  φ : AllocId → Option AllocId
  hOuterMap : OuterAllocMap (fun v => stmtMentionsVar v (.loop sym mwE bounds stepE? s1Body))
    φ stPre stRaw envPre loopEnvRaw
  hCoordRange : EnvCoordMapInRange envPre
  hIdsLt : EnvIdsLt stPre.heap.allocs.length envPre
  mode : (sci.dataParallel = true ∧ sci.syncStages = 0) ∨
    Nonempty (PipelinedLoopInfo ctx r sa sfi sci live rawLoopBody s1Body envPre loopEnvRaw stPre stRaw)

/-! ### Section 2: Unwinding `emitRawPipeline` -/

private theorem prefixEval_emitExtOutAliasClones_loop {spec : PipelineSpec} {al : AliasedPipeline}
    (hal : AliasedValid spec al) {rtEnv : RuntimeOpEnv}
    {outBufs : List BufferVal} {env3 : Env} {st₀ : RuntimeState} {s0 : Stmt}
    {sym : Var} {mwE : Expr} {bounds : IntervalExpr} {stepE? : Option Expr} {bodyT : Stmt}
    {envT : Env} {stT : RuntimeState}
    (hOutLen : outBufs.length = spec.outputs.length)
    (hExtOut3 : ∀ (j : Nat) (v : Var) (ob : BufferVal),
      spec.outputs[j]? = some v → outBufs[j]? = some ob → env3.lookupBuf v = some ob)
    (hPre : PrefixEval rtEnv (.loop sym mwE bounds stepE? bodyT) envT stT (emitExtOutAliasClones al s0) env3 st₀) :
    ∃ env0 : Env,
      (∀ v : Var, v.id < al.nextVarId + 3 → env0 v = env3 v) ∧
      (∀ (k : Nat) (v : Var) (ob0 : BufferVal),
        spec.outputs[k]? = some v → outBufs[k]? = some ob0 →
        al.forest.parentOf.any (fun (_, p, _) => p == v) = true →
        env0.lookupBuf ⟨al.nextVarId + 3 + k⟩ = some ob0) ∧
      PrefixEval rtEnv (.loop sym mwE bounds stepE? bodyT) envT stT s0 env0 st₀ := by
  have hf := hal.folded_valid; have ha := hf.base_valid; have hv := ha.resolved_valid
  let wrap (ps : List (Var × Nat)) : Stmt := ps.foldr (fun (outSym, k) acc =>
    if al.forest.parentOf.any (fun (_, q, _) => q == outSym) then .cloneBuffer ⟨al.nextVarId + 3 + k⟩ outSym acc else acc) s0
  have hAux : ∀ (ps : List (Var × Nat)) (env : Env), (ps.map Prod.snd).Nodup →
      (∀ p ∈ ps, ∃ ob, outBufs[p.2]? = some ob ∧ env.lookupBuf p.1 = some ob ∧ p.1.id < al.nextVarId + 3) →
      PrefixEval rtEnv (.loop sym mwE bounds stepE? bodyT) envT stT (wrap ps) env st₀ →
      ∃ env' : Env, (∀ v : Var, (∀ p ∈ ps, v ≠ ⟨al.nextVarId + 3 + p.2⟩) → env' v = env v) ∧
        (∀ p ∈ ps, ∀ ob0, outBufs[p.2]? = some ob0 → al.forest.parentOf.any (fun (_, q, _) => q == p.1) = true →
          env'.lookupBuf ⟨al.nextVarId + 3 + p.2⟩ = some ob0) ∧
        PrefixEval rtEnv (.loop sym mwE bounds stepE? bodyT) envT stT s0 env' st₀ := by
    intro ps; induction ps with
    | nil => intro env _ _ hP; exact ⟨env, fun _ _ => rfl, fun _ hm => by simp at hm, hP⟩
    | cons p rest ih =>
      rcases p with ⟨outSym, k⟩; intro env hNd hAll hP
      obtain ⟨hkNot, hNdR⟩ := List.nodup_cons.mp hNd
      obtain ⟨obK, hObK, hLkK, hIdK⟩ := hAll (outSym, k) List.mem_cons_self
      cases hHas : al.forest.parentOf.any (fun (_, q, _) => q == outSym) with
      | false =>
        simp only [wrap, List.foldr_cons, hHas, Bool.false_eq_true, ↓reduceIte] at hP
        obtain ⟨env', hPres, hCl, hSub⟩ := ih env hNdR (fun q hq => hAll q (List.mem_cons_of_mem _ hq)) hP
        exact ⟨env', fun v hv => hPres v (fun q hq => hv q (List.mem_cons_of_mem _ hq)),
          fun q hq ob0 hOb0 hPar0 => (List.mem_cons.mp hq).elim
            (fun h => by cases h; rw [hHas] at hPar0; cases hPar0) (fun h => hCl q h ob0 hOb0 hPar0), hSub⟩
      | true =>
        simp only [wrap, List.foldr_cons, hHas, ↓reduceIte] at hP
        cases hP with | cloneBuffer hLkP hSubP =>
          rw [hLkK, Option.some.injEq] at hLkP; subst hLkP
          have hAllR : ∀ q ∈ rest, ∃ ob, outBufs[q.2]? = some ob ∧
              (env.set ⟨al.nextVarId + 3 + k⟩ (.buf obK.clone)).lookupBuf q.1 = some ob ∧ q.1.id < al.nextVarId + 3 := by
            intro q hq; obtain ⟨ob, h1, h2, h3⟩ := hAll q (List.mem_cons_of_mem _ hq)
            have hNe : q.1 ≠ ⟨al.nextVarId + 3 + k⟩ := fun h => by rw [h] at h3; dsimp at h3; omega
            exact ⟨ob, h1, by simp only [Env.lookupBuf, Env.set_ne env _ hNe]; exact h2, h3⟩
          obtain ⟨env', hPres, hCl, hSub⟩ := ih _ hNdR hAllR hSubP
          refine ⟨env', fun v hv => (hPres v fun q hq => hv q (List.mem_cons_of_mem _ hq)).trans
              (Env.set_ne env _ (hv (outSym, k) List.mem_cons_self)), fun q hq ob0 hOb0 hPar0 => ?_, hSub⟩
          rcases List.mem_cons.mp hq with rfl | hR
          · rw [hObK, Option.some.injEq] at hOb0; subst ob0
            have hNeR : ∀ r ∈ rest, (⟨al.nextVarId + 3 + k⟩ : Var) ≠ ⟨al.nextVarId + 3 + r.2⟩ := fun r hr h =>
              hkNot (List.mem_map.mpr ⟨r, hr, by have := congrArg Var.id h; dsimp at this; omega⟩)
            simp [Env.lookupBuf, hPres _ hNeR, Env.set_same, BufferVal.clone, RuntimeVal.asBuf?]
          · exact hCl q hR ob0 hOb0 hPar0
  have hZipNd : (spec.outputs.zipIdx.map Prod.snd).Nodup := by
    have : spec.outputs.zipIdx.map Prod.snd = List.range spec.outputs.length := by
      refine List.ext_getElem (by simp) fun i h1 h2 => ?_; simp
    rw [this]; exact List.nodup_range
  have hAllZ : ∀ p ∈ spec.outputs.zipIdx, ∃ ob, outBufs[p.2]? = some ob ∧ env3.lookupBuf p.1 = some ob ∧ p.1.id < al.nextVarId + 3 := by
    intro p hp; obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hp
    simp only [List.getElem_zipIdx, Nat.zero_add] at hgk; rw [← hgk]; dsimp only
    have hkOut : k < spec.outputs.length := by simpa using hk
    have hkB : k < outBufs.length := hOutLen.symm ▸ hkOut
    obtain ⟨b, hfb, _⟩ := hv.outputs_valid _ (List.getElem_mem hkOut)
    have hbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
    have hLt := (mem_buffers_sym_lt_nextVarId hv hbM.1).2
    have := ha.san_init; have := ha.san_wf.init_le; have := ha.san_next_le; have := hf.nextVarId_ge; have := hal.nextVarId_ge
    exact ⟨outBufs[k], List.getElem?_eq_getElem hkB, hExtOut3 k _ _ (List.getElem?_eq_getElem hkOut) (List.getElem?_eq_getElem hkB), by rw [hbM.2] at hLt; omega⟩
  have hPreW : PrefixEval rtEnv (.loop sym mwE bounds stepE? bodyT) envT stT (wrap spec.outputs.zipIdx) env3 st₀ := by
    simpa [emitExtOutAliasClones, wrap, AliasedPipeline.spec, ha.spec_eq] using hPre
  obtain ⟨env0, hPres, hCl, hSub⟩ := hAux spec.outputs.zipIdx env3 hZipNd hAllZ hPreW
  exact ⟨env0, fun v hvLt => hPres v (fun p _ h => by rw [h] at hvLt; dsimp at hvLt; omega),
    fun k v ob0 hvk hob0 hPar => hCl (v, k) (by
      obtain ⟨hkLt, hgk⟩ := List.getElem?_eq_some_iff.mp hvk
      have := List.getElem_mem (show k < spec.outputs.zipIdx.length by simpa using hkLt)
      simpa [List.getElem_zipIdx, hgk] using this) ob0 hob0 hPar, hSub⟩

private structure RawEnvSetup (spec : PipelineSpec) (al : AliasedPipeline) (opEnv : OpEnv)
    (argVals : List Int) (inBufs outBufs : List BufferVal) (st₀ : RuntimeState)
    (sym : Var) (mwE : Expr) (bounds : IntervalExpr) (stepE? : Option Expr)
    (rawBody : Stmt) (envRaw : Env) (stRaw : RuntimeState) : Type where
  rootEnv : Env
  hRootEnv : buildSpecEnv opEnv.exprFns spec argVals inBufs outBufs = .ok rootEnv
  sanEnv : Env
  hSan : al.ap.sanitizer.EnvSoundAt opEnv.exprFns [] rootEnv sanEnv sanEnv
  hSanAgRoot : ∀ v : Var, v.id < al.ap.sanitizer.initVarId → sanEnv v = rootEnv v
  env4 : Env
  hEnv4AgSan : ∀ v : Var, v.id < al.ap.sanitizer.nextVarId → env4 v = sanEnv v
  hHoisted4 : ∀ p ∈ al.ap.hoistedScalars, ∃ val : Int, evalPureInt opEnv.exprFns sanEnv p.2 = .ok val ∧ env4 p.1 = some (.int val)
  env3 : Env
  hEnv3Pres : ∀ v, v ∉ al.ap.constants.map (·.sym) → env3 v = env4 v
  hConst3 : ∀ b ∈ spec.buffers, ∀ cb, b.constant = some cb → env3.lookupBuf b.sym = some (BufferVal.ofConst cb)
  hPre2 : PrefixEval (rtEnvSpec opEnv) (.loop sym mwE bounds stepE? rawBody) envRaw stRaw (rawS2 spec al) env3 st₀

private theorem prefixEval_rawEnvSetup {spec : PipelineSpec} {al : AliasedPipeline}
    (hal : AliasedValid spec al) {opEnv : OpEnv}
    {argVals : List Int} {inBufs outBufs : List BufferVal} {st₀ : RuntimeState}
    (hExt : ExternalInputsValid opEnv spec argVals inBufs outBufs st₀.heap)
    {sym : Var} {mwE : Expr} {bounds : IntervalExpr} {stepE? : Option Expr} {rawBody : Stmt}
    {envRaw : Env} {stRaw : RuntimeState}
    (hPre : PrefixEval (rtEnvSpec opEnv) (.loop sym mwE bounds stepE? rawBody) envRaw stRaw
      (emitRawPipeline al).body (setupPipelineEnv (emitRawPipeline al) argVals inBufs outBufs) st₀) :
    Nonempty (RawEnvSetup spec al opEnv argVals inBufs outBufs st₀ sym mwE bounds stepE? rawBody envRaw stRaw) := by
  have ha := hal.folded_valid.base_valid; have hv := ha.resolved_valid
  have ⟨_, _, _, _, _, _, _, _, _, _, _, rootEnv, hRootEnv, _, _⟩ := hExt
  rw [emitRawPipeline_body_eq ha.spec_eq] at hPre
  have hPre7 : PrefixEval (rtEnvSpec opEnv) (.loop sym mwE bounds stepE? rawBody) envRaw stRaw
      (defineSpecLets spec (rawS6 spec (al.ap.sanitizer.defineReplacements (defineHoistedScalars al.ap (defineConstants al.ap (rawS2 spec al))))))
      (setupPipelineEnv (emitRawPipeline al) argVals inBufs outBufs) st₀ := by
    unfold rawS8 at hPre; split at hPre; · exact hPre
    · exact (prefixEval_wrapChecks_loop (fun s hs => let ⟨v, _, hsV⟩ := List.mem_flatMap.mp hs; checkBufferStmts_pure spec v s hsV) hPre).2
  have hPre6 : PrefixEval (rtEnvSpec opEnv) (.loop sym mwE bounds stepE? rawBody) envRaw stRaw
      (rawS6 spec (al.ap.sanitizer.defineReplacements (defineHoistedScalars al.ap (defineConstants al.ap (rawS2 spec al)))))
      rootEnv st₀ := by
    have hFoldRoot : spec.lets.foldlM (fun e (v, ex) => do let rv ← evalPureExpr opEnv.exprFns e ex; .ok (e.set v rv))
        (setupPipelineEnv (emitRawPipeline al) argVals inBufs outBufs) = .ok rootEnv := by
      simpa [buildSpecEnv, setupPipelineEnv, emitRawPipeline, ha.spec_eq] using hRootEnv
    have hEvLets : evalLetExprBindings (rtEnvSpec opEnv).exprFns (fun _ => true)
        (setupPipelineEnv (emitRawPipeline al) argVals inBufs outBufs) st₀ spec.lets = .ok (rootEnv, st₀) :=
      (evalLetExprBindings_pure_iff hv.lets_pure).mpr ⟨hFoldRoot, rfl⟩
    unfold defineSpecLets at hPre7
    cases hEmp : spec.lets.isEmpty with
    | true =>
      simp only [List.isEmpty_iff.mp hEmp, evalLetExprBindings, Except.ok.injEq, Prod.mk.injEq] at hEvLets
      rw [← hEvLets.1]; simpa [hEmp] using hPre7
    | false =>
      simp only [hEmp, Bool.false_eq_true, ↓reduceIte] at hPre7
      cases hPre7 with | let_stmt hL hB =>
        rw [hEvLets, Except.ok.injEq, Prod.mk.injEq] at hL; rcases hL with ⟨rfl, rfl⟩
        simpa [applyLetEnv] using hB
  have hPre5 : PrefixEval (rtEnvSpec opEnv) (.loop sym mwE bounds stepE? rawBody) envRaw stRaw
      (al.ap.sanitizer.defineReplacements (defineHoistedScalars al.ap (defineConstants al.ap (rawS2 spec al)))) rootEnv st₀ := by
    unfold rawS6 at hPre6; split at hPre6; · exact hPre6
    · refine (prefixEval_wrapChecks_loop (fun s hs => ?_) hPre6).2
      rcases List.mem_append.mp hs with h1 | h2
      · obtain ⟨v, hvIn, hsV⟩ := List.mem_flatMap.mp h1; exact checkBufferConstraintStmts_pure hv (List.mem_append_left _ hvIn) false s hsV
      · obtain ⟨v, hvOut, hsV⟩ := List.mem_flatMap.mp h2; exact checkBufferConstraintStmts_pure hv (List.mem_append_right _ hvOut) true s hsV
  have hPeel5 : ∃ sanEnv : Env,
      al.ap.sanitizer.EnvSoundAt opEnv.exprFns [] rootEnv sanEnv sanEnv ∧
      (∀ v : Var, v.id < al.ap.sanitizer.initVarId → sanEnv v = rootEnv v) ∧
      PrefixEval (rtEnvSpec opEnv) (.loop sym mwE bounds stepE? rawBody) envRaw stRaw
        (defineHoistedScalars al.ap (defineConstants al.ap (rawS2 spec al))) sanEnv st₀ := by
    unfold Sanitizer.defineReplacements at hPre5
    cases hEmp : al.ap.sanitizer.replacements.isEmpty with
    | true =>
      simp only [hEmp, ↓reduceIte] at hPre5
      have hEv0 : evalLetExprBindings opEnv.exprFns (fun _ => false) rootEnv {} al.ap.sanitizer.replacements = .ok (rootEnv, {}) := by
        simp [List.isEmpty_iff.mp hEmp, evalLetExprBindings]
      exact ⟨rootEnv, Sanitizer.EnvSoundAt.of_eval ha.san_wf hEv0 (fun _ _ _ => rfl) (fun _ _ => rfl), fun _ _ => rfl, hPre5⟩
    | false =>
      simp only [hEmp, Bool.false_eq_true, ↓reduceIte] at hPre5
      cases hPre5 with | let_stmt hEvLets hB =>
        rename_i eLet st₁
        have hSt1 : st₁ = st₀ := (evalSanitizerReplacements_props ha.san_wf hEvLets).1; subst st₁
        have hPureAll : isPureExprLets al.ap.sanitizer.replacements = true := by
          have : ∀ ls : List (Var × Expr), (∀ p ∈ ls, isPureExpr p.2 = true) → isPureExprLets ls = true := by
            intro ls; induction ls with | nil => intro _; rfl | cons p r ih => intro h; simp [isPureExprLets, h p List.mem_cons_self, ih fun q hq => h q (List.mem_cons_of_mem _ hq)]
          exact this _ fun p hp => (ha.san_wf.repl_bounds p hp).2.2.1
        have hAgR := (evalSanitizerReplacements_props ha.san_wf hEvLets).2.1
        dsimp only [rtEnvSpec] at hEvLets
        rw [evalLetExprBindings_of_isPure opEnv.exprFns (fun _ => true) (fun _ => false) rootEnv st₀ {} _ hPureAll] at hEvLets
        split_ok hEvLets : evalLetExprBindings opEnv.exprFns (fun _ => false) rootEnv {} al.ap.sanitizer.replacements => ⟨e0, s0⟩, h0
        peel_monad at hEvLets; rcases hEvLets with ⟨rfl, _⟩
        have hs0 : s0 = {} := (evalSanitizerReplacements_props ha.san_wf h0).1; subst s0
        exact ⟨e0, Sanitizer.EnvSoundAt.of_eval ha.san_wf h0 (fun v hv _ => hAgR v hv) (fun _ _ => rfl), hAgR, by simpa [applyLetEnv] using hB⟩
  obtain ⟨sanEnv, hSan, hSanAgRoot, hPre4⟩ := hPeel5
  have hPeel4 : ∃ env4 : Env,
      (∀ v : Var, v.id < al.ap.sanitizer.nextVarId → env4 v = sanEnv v) ∧
      (∀ p ∈ al.ap.hoistedScalars, ∃ val : Int, evalPureInt opEnv.exprFns sanEnv p.2 = .ok val ∧ env4 p.1 = some (.int val)) ∧
      PrefixEval (rtEnvSpec opEnv) (.loop sym mwE bounds stepE? rawBody) envRaw stRaw
        (defineConstants al.ap (rawS2 spec al)) env4 st₀ := by
    unfold defineHoistedScalars at hPre4
    cases hEmp : al.ap.hoistedScalars.isEmpty with
    | true =>
      simp only [hEmp, ↓reduceIte] at hPre4
      exact ⟨sanEnv, fun _ _ => rfl, fun _ hm => by simp [List.isEmpty_iff.mp hEmp] at hm, hPre4⟩
    | false =>
      simp only [hEmp, Bool.false_eq_true, ↓reduceIte] at hPre4
      cases hPre4 with | let_stmt hEvLets hB =>
        obtain ⟨rfl, hPres, hProps⟩ := evalHoistedScalars_sound_aux ha al.ap.hoistedScalars
          (fun _ h => h) ha.hoisted_ids_nodup (fun _ _ => rfl) hEvLets
        exact ⟨_, fun v hvLt => hPres v (fun hm => by
          obtain ⟨p, hp, rfl⟩ := List.mem_map.mp hm
          have := (ha.hoisted_ids_range p hp).1
          dsimp only [AliasedPipeline.ap] at hvLt; omega),
          hProps, by simpa [applyLetEnv] using hB⟩
  obtain ⟨env4, hEnv4AgSan, hHoisted4, hPre3⟩ := hPeel4
  have hBindAux : ∀ (bs : List BufferExpr) (env : Env), (bs.map (·.sym)).Nodup →
      ∃ env', evalLetExprBindings (rtEnvSpec opEnv).exprFns (fun _ => true) env st₀
          (bs.filterMap fun b => b.constant.map fun cb => (b.sym, .constBuf cb)) = .ok (env', st₀) ∧
        (∀ v, v ∉ bs.map (·.sym) → env' v = env v) ∧
        (∀ b ∈ bs, ∀ cb, b.constant = some cb → env' b.sym = some (.buf (BufferVal.ofConst cb))) := by
    intro bs; induction bs with
    | nil => intro env _; exact ⟨env, by simp [evalLetExprBindings], fun _ _ => rfl, fun _ hm => by simp at hm⟩
    | cons b rest ih =>
      intro env hNd; obtain ⟨hbNot, hNdR⟩ := List.nodup_cons.mp hNd
      cases hcb : b.constant with
      | none =>
        obtain ⟨env', hEv, hPres, hSet⟩ := ih env hNdR
        exact ⟨env', by simpa [hcb] using hEv, fun v hv => hPres v (fun hm => hv (List.mem_cons_of_mem _ hm)),
          fun b' hb' cb' hcb' => (List.mem_cons.mp hb').elim (fun h => by subst h; simp [hcb] at hcb') (fun h => hSet b' h cb' hcb')⟩
      | some cb =>
        obtain ⟨env', hEvR, hPresR, hSetR⟩ := ih (env.set b.sym (.buf (BufferVal.ofConst cb))) hNdR
        exact ⟨env', by simp [hcb, evalLetExprBindings, evalExpr, bind, Except.bind, hEvR],
          fun v hv => by simp only [List.map_cons, List.mem_cons, not_or] at hv; exact (hPresR v hv.2).trans (Env.set_ne env _ hv.1),
          fun b' hb' cb' hcb' => (List.mem_cons.mp hb').elim (fun h => by subst h; simp only [hcb, Option.some.injEq] at hcb'; subst cb'; exact (hPresR b'.sym hbNot).trans (Env.set_same _ _ _)) (fun h => hSetR b' h cb' hcb')⟩
  obtain ⟨env3, hEvLets, hPres, hSet⟩ := hBindAux al.ap.constants env4
    (by rw [ha.constants_eq]; exact hv.buf_syms_nodup.sublist (List.filter_sublist.map _))
  have hConst3 : ∀ b ∈ spec.buffers, ∀ cb, b.constant = some cb → env3.lookupBuf b.sym = some (BufferVal.ofConst cb) := fun b hb cb hcb => by
    have hbC : b ∈ al.ap.constants := ha.constants_eq ▸ List.mem_filter.mpr ⟨hb, by simp [hcb]⟩
    simp [Env.lookupBuf, hSet b hbC cb hcb, RuntimeVal.asBuf?]
  unfold defineConstants at hPre3
  cases hEmp : (al.ap.constants.filterMap fun b => b.constant.map fun cb => (b.sym, Expr.constBuf cb)).isEmpty with
  | true =>
    simp only [hEmp, ↓reduceIte] at hPre3
    simp only [List.isEmpty_iff.mp hEmp, evalLetExprBindings, Except.ok.injEq, Prod.mk.injEq] at hEvLets
    rw [hEvLets.1] at hPre3
    exact ⟨⟨rootEnv, hRootEnv, sanEnv, hSan, hSanAgRoot, env4, hEnv4AgSan, hHoisted4, env3, hPres, hConst3, hPre3⟩⟩
  | false =>
    simp only [hEmp, Bool.false_eq_true, ↓reduceIte] at hPre3
    cases hPre3 with | let_stmt hL hB =>
      rw [hEvLets, Except.ok.injEq, Prod.mk.injEq] at hL; rcases hL with ⟨rfl, rfl⟩
      exact ⟨⟨rootEnv, hRootEnv, sanEnv, hSan, hSanAgRoot, env4, hEnv4AgSan, hHoisted4, env3, hPres, hConst3, by simpa [applyLetEnv] using hB⟩⟩

private theorem prefixEval_emitRawPipeline_parLoop {spec : PipelineSpec} {al : AliasedPipeline}
    (hal : AliasedValid spec al) {opEnv : OpEnv}
    (hRef : RefinesSound (rtEnvSpec opEnv) opEnv spec)
    {argVals : List Int} {inBufs outBufs : List BufferVal} {st₀ : RuntimeState}
    (hExt : ExternalInputsValid opEnv spec argVals inBufs outBufs st₀.heap)
    {sym : Var} {mwE : Expr} {bounds : IntervalExpr} {stepE? : Option Expr} {rawBody : Stmt}
    {envRaw : Env} {stRaw : RuntimeState}
    (hMwNe : mwE ≠ Stmt.loopSerial)
    (hPre : PrefixEval (rtEnvSpec opEnv) (.loop sym mwE bounds stepE? rawBody) envRaw stRaw
      (emitRawPipeline al).body (setupPipelineEnv (emitRawPipeline al) argVals inBufs outBufs) st₀) :
    ∃ ctx : SimCtx,
      ctx.spec = spec ∧ ctx.al = al ∧ ctx.opEnv = opEnv ∧ ctx.rtEnv = rtEnvSpec opEnv ∧
      ctx.argVals = argVals ∧ ctx.inBufs = inBufs ∧ ctx.outBufs = outBufs ∧ ctx.st₀ = st₀ ∧
      Nonempty (RawLoopMatch ctx sym mwE bounds stepE? rawBody envRaw stRaw) := by
  have ha := hal.folded_valid.base_valid; have hv := ha.resolved_valid
  have ⟨_, hInLen, hOutLen, _, _, _, _, _, _, _, _, _, _, _, _⟩ := hExt
  obtain ⟨hInRank, hOutRank, hOutNsa⟩ := ext_ranks_and_nsa hv hExt
  obtain ⟨s⟩ := prefixEval_rawEnvSetup hal hExt hPre
  have hBufEqRoot : ∀ v b, spec.findBuffer? v = some b → b.constant.isNone = true → s.env3 v = s.rootEnv v := fun v b hfb hCN => by
    have hbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
    have hNotC : v ∉ al.ap.constants.map (·.sym) := fun hm => by
      obtain ⟨b', hb'C, hb'Sym⟩ := List.mem_map.mp hm; rw [ha.constants_eq] at hb'C
      have hbEq : b' = b := Option.some.inj (((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨(List.mem_filter.mp hb'C).1, hb'Sym⟩).symm.trans hfb)
      have hIs := (List.mem_filter.mp hb'C).2; rw [hbEq] at hIs; cases hcb : b.constant <;> simp [hcb] at hCN hIs
    have hvLt : v.id < al.ap.sanitizer.initVarId := by have := (mem_buffers_sym_lt_nextVarId hv hbM.1).2; rw [hbM.2] at this; rw [ha.san_init]; exact this
    exact (s.hEnv3Pres v hNotC).trans ((s.hEnv4AgSan v (Nat.lt_of_lt_of_le hvLt ha.san_wf.init_le)).trans (s.hSanAgRoot v hvLt))
  have hAg0_3 : ∀ v, OkVarAtScope spec al.ap.resolved al.ap.sanitizer 0 v → s.env3 v = s.sanEnv v := fun v hv0 =>
    (s.hEnv3Pres v fun hm => by
      obtain ⟨b, hbC, hbSym⟩ := List.mem_map.mp hm; rw [ha.constants_eq] at hbC
      exact hv0.2.1 (List.mem_map.mpr ⟨b, (List.mem_filter.mp hbC).1, hbSym⟩)).trans (s.hEnv4AgSan v hv0.1)
  have hExtIn3 : ∀ (i : Nat) (v : Var) (ib : BufferVal), spec.inputs[i]? = some v → inBufs[i]? = some ib → s.env3.lookupBuf v = some ib :=
    fun i v ib hvi hib => by obtain ⟨b, hfb, hCN, _⟩ := hv.inputs_valid v (List.mem_of_getElem? hvi); simpa [Env.lookupBuf, hBufEqRoot v b hfb hCN] using buildSpecEnv_lookupBuf_in hv hInLen s.hRootEnv i v ib hvi hib
  have hExtOut3 : ∀ (j : Nat) (v : Var) (ob : BufferVal), spec.outputs[j]? = some v → outBufs[j]? = some ob → s.env3.lookupBuf v = some ob :=
    fun j v ob hvj hob => by obtain ⟨b, hfb, hCN, _⟩ := hv.outputs_valid v (List.mem_of_getElem? hvj); simpa [Env.lookupBuf, hBufEqRoot v b hfb hCN] using buildSpecEnv_lookupBuf_out hv hOutLen s.hRootEnv j v ob hvj hob
  have hPre2 := s.hPre2; unfold rawS2 at hPre2
  have hPre1 : PrefixEval (rtEnvSpec opEnv) (.loop sym mwE bounds stepE? rawBody) envRaw stRaw
      (emitExtCopyCoverChecks al.ap (emitAliasCropChecks al (emitExtOutAliasClones al (makeLoop al (spec.loops.size + 1) 0)))) s.env3 st₀ := by
    unfold addInputChecks at hPre2; split at hPre2; · exact hPre2
    · refine (prefixEval_wrapChecks_loop (fun st' hs => ?_) hPre2).2
      obtain ⟨v, hvIn, hsV⟩ := List.mem_flatMap.mp hs
      cases hRq : getBoxAssoc al.ap.rootReqBounds v with | none => simp [hRq] at hsV | some rqBox =>
      rw [hRq] at hsV; obtain ⟨⟨iv, d⟩, hmem, rfl⟩ := List.mem_map.mp hsV
      obtain ⟨b, hfb, _⟩ := hv.inputs_valid v (ha.spec_eq ▸ hvIn)
      have hbMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
      obtain ⟨rqBox', hRq', _, hSafe, _⟩ := ha.rootReqBounds_extOrConst b hbMem.1 (Or.inl (hbMem.2 ▸ ha.spec_eq ▸ hvIn))
      rw [hbMem.2, hRq, Option.some.injEq] at hRq'; subst rqBox'
      have hIvS := intervalSafe_true_of_scope (hSafe iv (mem_of_mem_zipIdx hmem))
      refine ⟨_, rfl, ?_⟩
      simp only [Expr.or, Expr.and, Expr.eq, Expr.bufStride, isPureExpr, Bool.and_eq_true, true_and]
      exact ⟨isPureExpr_intervalEmptyGuardExpr hIvS,
        by cases hm : iv.min with | none => rfl | some e => simp [Expr.le, Expr.bufMin, isPureExpr, (hIvS.1 e hm).1],
        by cases hm : iv.max with | none => rfl | some e => simp [Expr.le, Expr.bufMax, isPureExpr, (hIvS.2 e hm).1]⟩
  rw [emitExtCopyCoverChecks_eq] at hPre1
  obtain ⟨hCsExtCov, hPre0''⟩ := prefixEval_wrapChecks_loop (extCopyCoverChecks_pure ha) hPre1
  have hChecksRt : RootChecksOk al.ap (rtEnvSpec opEnv).exprFns s.sanEnv inBufs outBufs :=
    (emitExtCopyCoverChecks_sound ha s.hSan hAg0_3 hExtIn3
      (buildSpecEnv_lookupBuf_out hv hOutLen s.hRootEnv) hOutRank
      (by rw [emitExtCopyCoverChecks_eq]; exact evalStmt_wrapChecks_nop hCsExtCov)).1
  have hAliasPure : ∀ st' ∈ (al.forest.parentOf.flatMap fun (_, _, tr) =>
      match al.ap.findSanFunc? tr.copyFunc with
      | none => []
      | some sf => match sf.inputs[tr.inputIdx]? with
        | none => []
        | some sinp =>
          (if !tr.isForward && !tr.isPadded && !sinp.outputCrop.all isUnconstrainedInterval then [Stmt.check (boxEndpointsEvalCheckExpr sinp.outputCrop)] else []) ++
          (if tr.isPadded && !sinp.inputCrop.all isUnconstrainedInterval then [Stmt.check (boxEndpointsEvalCheckExpr sinp.inputCrop)] else [])),
      ∃ c, st' = Stmt.check c ∧ isPureExpr c = true := by
    intro st' hs
    obtain ⟨⟨_, _, tr⟩, _, hTr⟩ := List.mem_flatMap.mp hs; dsimp only at hTr
    cases hsf : al.ap.findSanFunc? tr.copyFunc <;> simp [hsf] at hTr; rename_i sf
    cases hsi : sf.inputs[tr.inputIdx]? <;> simp [hsi] at hTr; rename_i sinp
    have hSfP := ha.sanFuncs_props sf (List.mem_of_find?_eq_some hsf)
    have hkLt : tr.inputIdx < sf.orig.inputs.length := by have := (List.getElem?_eq_some_iff.mp hsi).1; have := hSfP.inputs_len; omega
    have hIP := hSfP.inputProps tr.inputIdx sinp sf.orig.inputs[tr.inputIdx] hsi (List.getElem?_eq_getElem hkLt)
    rcases hTr with ⟨_, rfl⟩ | ⟨_, rfl⟩
    · exact ⟨_, rfl, isPureExpr_boxEndpointsEvalCheck (boxSafe_true_of_scope hIP.outputCrop_safe)⟩
    · exact ⟨_, rfl, isPureExpr_boxEndpointsEvalCheck (boxSafe_true_of_scope hIP.inputCrop_safe)⟩
  unfold emitAliasCropChecks at hPre0''; dsimp only at hPre0''
  obtain ⟨hCsAlias, hPre0'⟩ := prefixEval_wrapChecks_loop hAliasPure hPre0''
  have hAliasCropChecks := (emitAliasCropChecks_sound hal hRef hAg0_3
    (by unfold emitAliasCropChecks; dsimp only; exact evalStmt_wrapChecks_nop hCsAlias)).1
  obtain ⟨env0, hEnv0Pres, hClones0, hPre0⟩ := prefixEval_emitExtOutAliasClones_loop hal hOutLen hExtOut3 hPre0'
  have hBufLt0 : ∀ b ∈ spec.buffers, b.sym.id < al.nextVarId + 3 := fun b hb => by
    have := (mem_buffers_sym_lt_nextVarId hv hb).2; have := ha.san_init; have := ha.san_wf.init_le; have := ha.san_next_le; have := hal.folded_valid.nextVarId_ge; have := hal.nextVarId_ge; omega
  have hEnv0Buf : ∀ {v b}, spec.findBuffer? v = some b → env0.lookupBuf v = s.env3.lookupBuf v := fun {v b} hfb => by
    have hbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb; simp [Env.lookupBuf, hEnv0Pres v (hbM.2 ▸ hBufLt0 b hbM.1)]
  have hAg0 : ∀ v, OkVarAtScope spec al.ap.resolved al.ap.sanitizer 0 v → env0 v = s.sanEnv v := fun v hv0 =>
    (hEnv0Pres v (by have h1 := hv0.1; dsimp only [AliasedPipeline.ap] at h1; have := ha.san_next_le; have := hal.folded_valid.nextVarId_ge; have := hal.nextVarId_ge; omega)).trans (hAg0_3 v hv0)
  have hHoist0 : ∀ p ∈ al.ap.hoistedScalars, ∃ val : Int, evalPureInt opEnv.exprFns s.sanEnv p.2 = .ok val ∧ env0 p.1 = some (.int val) := fun p hp => by
    obtain ⟨val, hEv, hP4⟩ := s.hHoisted4 p hp
    have hNotC : p.1 ∉ al.ap.constants.map (·.sym) := fun hm => by
      obtain ⟨b, hbC, hbSym⟩ := List.mem_map.mp hm; rw [ha.constants_eq] at hbC
      have := (mem_buffers_sym_lt_nextVarId hv (List.mem_filter.mp hbC).1).2; have := (ha.hoisted_ids_range p hp).1; have := ha.san_init; have := ha.san_wf.init_le; rw [hbSym] at *; omega
    exact ⟨val, hEv, (hEnv0Pres p.1 (by have := (ha.hoisted_ids_range p hp).2.1; have := hal.folded_valid.nextVarId_ge; have := hal.nextVarId_ge; omega)).trans ((s.hEnv3Pres p.1 hNotC).trans hP4)⟩
  have hExtIn0 : ∀ (i : Nat) (v : Var) (ib : BufferVal), spec.inputs[i]? = some v → inBufs[i]? = some ib → env0.lookupBuf v = some ib :=
    fun i v ib hvi hib => (hEnv0Buf (hv.inputs_valid v (List.mem_of_getElem? hvi)).choose_spec.1).trans (hExtIn3 i v ib hvi hib)
  have hExtOut0 : ∀ (j : Nat) (v : Var) (ob : BufferVal), spec.outputs[j]? = some v → outBufs[j]? = some ob → env0.lookupBuf v = some ob :=
    fun j v ob hvj hob => (hEnv0Buf (hv.outputs_valid v (List.mem_of_getElem? hvj)).choose_spec.1).trans (hExtOut3 j v ob hvj hob)
  have hConst0 : ∀ b ∈ spec.buffers, ∀ cb, b.constant = some cb → env0.lookupBuf b.sym = some (BufferVal.ofConst cb) :=
    fun b hb cb hcb => by simpa [Env.lookupBuf, hEnv0Pres b.sym (hBufLt0 b hb)] using s.hConst3 b hb cb hcb
  obtain ⟨hValMap, hWitnessDims⟩ := buildWitnessValMap_valid hv hRef hInLen fun f hfM opId scalarExprs attrs hKind => by
    obtain ⟨sf, hFindSf, hOrigEq⟩ := ha.sanFuncs_complete f hfM
    have hCallP := (ha.sanFuncs_props sf (List.mem_of_find?_eq_some hFindSf)).callProps opId scalarExprs attrs (hOrigEq.symm ▸ hKind)
    obtain ⟨vals, hVals⟩ := list_mapM_except_of_forall sf.scalars fun e he => by
      obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem he
      have hkSV : k < sf.scalarVars.length := by have := hCallP.scalars_len; have := hCallP.scalarVars_len; omega
      obtain ⟨val, hVal, _⟩ := s.hHoisted4 sf.scalarVars[k] (hCallP.scalarVars_mem _ (List.getElem_mem hkSV))
      exact ⟨val, (hCallP.scalarVars_expr k _ e (List.getElem?_eq_getElem hkSV) (by rw [List.getElem?_eq_getElem hk, hgk])) ▸ hVal⟩
    exact ⟨vals, (hCallP.eval_scalars s.hSan).symm.trans hVals⟩
  let ctx : SimCtx :=
    { spec, al, hal, opEnv, rtEnv := rtEnvSpec opEnv, hRef, argVals, inBufs, outBufs, st₀, hExt
      rootEnv := s.rootEnv, hRootEnv := s.hRootEnv, sanEnv := s.sanEnv, hSan := s.hSan
      hInRank, hOutRank, hOutNsa, hChecks := hChecksRt, hAliasCropChecks
      valMap := buildWitnessValMap opEnv spec al.ap.resolved s.rootEnv inBufs st₀.heap, hValMap
      hHoisted := fun p hp => let ⟨val, hEv, _⟩ := s.hHoisted4 p hp; ⟨val, hEv⟩
      hIntDom := Or.inl fun b _ _ _ hProd => by
        obtain ⟨f, hfProd⟩ := Option.isSome_iff_exists.mp hProd
        obtain ⟨hfM, o, ho, hoEq⟩ := (findProducer?_some_iff hv.all_out_bufs_nodup).mp hfProd
        obtain ⟨mb, hmb, hDimsNil⟩ := hWitnessDims f hfM o ho
        exact ⟨mb, hoEq ▸ hmb, fun _ _ _ hd => by simp [hDimsNil] at hd⟩ }
  obtain ⟨hInv0, hLBS0, hPre0Inv⟩ := init_simInv_root ctx hAg0 hHoist0 hExtIn0 hExtOut0 hConst0 hClones0
  have h0Lt : 0 < spec.loops.size := by unfold LoopNest.size; omega
  exact ⟨ctx, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl,
    prefixEval_makeLoop_parLoop (ctx := ctx) hMwNe (spec.loops.size + 1) 0 h0Lt
      (Nat.lt_succ_of_le (Nat.sub_le _ _)) hInv0 (fun _ => hLBS0) (fun h => absurd h (by decide)) hPre0Inv hPre0⟩

/-! ### Section 3: Unwinding `preWrapPipe` -/

/-- Top-level prefix-unwinding theorem for `preWrapPipe`: any non-serial loop reached during a
    zero-parallel-loop prefix of `preWrapPipe` yields a `SimCtx` and `PrefixLoopMatch`. -/
theorem prefixEval_preWrapPipe_parLoop {spec : PipelineSpec} {al : AliasedPipeline}
    (hal : AliasedValid spec al) {opEnv : OpEnv}
    (hRef : RefinesSound (rtEnvSpec opEnv) opEnv spec)
    {argVals : List Int} {inBufs outBufs : List BufferVal} {st₀ : RuntimeState}
    (hExt : ExternalInputsValid opEnv spec argVals inBufs outBufs st₀.heap)
    {sym : Var} {mwE : Expr} {bounds : IntervalExpr} {stepE? : Option Expr} {bodyOpt : Stmt}
    {envPre : Env} {stPre : RuntimeState}
    (hMwNe : mwE ≠ Stmt.loopSerial)
    (hPre :
      let rawBody := (emitRawPipeline al).body
      let s1 := if spec.options.noAliasBuffers then rawBody else aliasInPlace rawBody
      let nextId := max (al.nextVarId + 3 + spec.outputs.length) (stmtMaxVarId s1 + 1)
      PrefixEval (rtEnvSpec opEnv) (.loop sym mwE bounds stepE? bodyOpt) envPre stPre
        (implementCopies s1 nextId) (setupPipelineEnv (emitRawPipeline al) argVals inBufs outBufs) st₀) :
    ∃ ctx : SimCtx,
      ctx.spec = spec ∧ ctx.al = al ∧ ctx.opEnv = opEnv ∧ ctx.rtEnv = rtEnvSpec opEnv ∧
      ctx.argVals = argVals ∧ ctx.inBufs = inBufs ∧ ctx.outBufs = outBufs ∧ ctx.st₀ = st₀ ∧
      Nonempty (PrefixLoopMatch ctx sym mwE bounds stepE? bodyOpt envPre stPre) := by
  dsimp only at hPre
  set rawBody := (emitRawPipeline al).body
  set s1 := if spec.options.noAliasBuffers then rawBody else aliasInPlace rawBody
  set nextId := max (al.nextVarId + 3 + spec.outputs.length) (stmtMaxVarId s1 + 1)
  set initEnv := setupPipelineEnv (emitRawPipeline al) argVals inBufs outBufs
  obtain ⟨hInitOk, hInitRange⟩ := setupPipelineEnv_initOk hal hExt
  have hPWP := preWrapPipe_props hal
  have hPreRange : EnvCoordMapInRange envPre :=
    prefixEval_preserves_envCoordMapInRange hInitRange hPre
  have hPreIds : EnvIdsLt stPre.heap.allocs.length envPre :=
    (prefixEval_preserves_envIdsLt hPWP.syncWF (envIdsLt_of_envInitOk hInitOk) hPre).1
  obtain ⟨s1Body, nxtB, hBodyOpt, hNxtLt, hPreS1⟩ :=
    prefixEval_implementCopies_parLoop hMwNe hInitRange (Nat.lt_of_lt_of_le (Nat.lt_succ_self _) (Nat.le_max_right _ _)) hPre
  have hRawWf := emitRawPipeline_syncWellFormed hal
  have hRawCalls := emitRawPipeline_allCallsInSpec hal
  have hUnwindAlias :
      ∃ (rawLoopBody : Stmt) (envRaw : Env) (stRaw : RuntimeState) (φ : AllocId → Option AllocId),
        InPlaceBodySteps rawLoopBody s1Body ∧
        PrefixEval (rtEnvSpec opEnv) (.loop sym mwE bounds stepE? rawLoopBody) envRaw stRaw rawBody initEnv st₀ ∧
        OuterAllocMap (fun v => stmtMentionsVar v (.loop sym mwE bounds stepE? s1Body)) φ stPre stRaw envPre envRaw ∧
        (stmtIsPureSeq rawBody = false → rawLoopBody = s1Body ∧ envRaw = envPre ∧ stRaw = stPre) := by
    by_cases hNoAl : spec.options.noAliasBuffers = true
    · simp only [s1, hNoAl, ↓reduceIte] at hPreS1
      exact ⟨s1Body, envPre, stPre, _, .refl _, hPreS1, OuterAllocMap.refl hPreIds, fun _ => ⟨rfl, rfl, rfl⟩⟩
    · simp only [s1, Bool.eq_false_iff.mpr hNoAl, Bool.false_eq_true, ↓reduceIte] at hPreS1
      exact prefixEval_aliasInPlace_parLoop hRef hRawCalls hInitOk hRawWf hPreS1
  obtain ⟨rawLoopBody, envRaw, stRaw, φ, hInPlace, hPreRaw, hOuterMap, hNoAlias⟩ := hUnwindAlias
  have hS1PureOrEq : s1Body = rawLoopBody ∨ stmtIsPureSeq s1Body = true := by
    cases hPR : stmtIsPureSeq rawBody with
    | false => exact Or.inl (hNoAlias hPR).1.symm
    | true =>
      have hRawP : stmtIsPureSeq rawLoopBody = true := by
        have hLP := prefixEval_pureSeq_sub hPR hPreRaw
        rw [stmtIsPureSeq_loop] at hLP; simp_bool at hLP; exact hLP.2
      have hStepP : ∀ {a b}, InPlaceBodySteps a b → stmtIsPureSeq a = true → stmtIsPureSeq b = true := by
        intro a b hSt; induction hSt with
        | refl => exact id
        | step hS _ ih => intro hp; exact ih ((aliasInPlaceStep_preserves spec _ _ hS).2.1 hp)
      exact Or.inr (hStepP hInPlace hRawP)
  have hS1NoCl : stmtHasNoClosures s1Body = true := by
    have hNC1 : stmtHasNoClosures s1 = true := by
      dsimp only [s1]; split
      · exact emitRawPipeline_hasNoClosures al
      · exact aliasInPlace_hasNoClosures (emitRawPipeline_hasNoClosures al)
    have hSub : ∀ {t s eT stT e st}, stmtHasNoClosures s = true →
        PrefixEval (rtEnvSpec opEnv) t eT stT s e st → stmtHasNoClosures t = true := by
      intro t s eT stT e st hNC hP
      induction hP with
      | here => exact hNC
      | @block _ _ s₀ _ _ _ _ hEq _ _ ih =>
        subst hEq; simp only [stmtHasNoClosures] at hNC
        have hAll : ∀ {xs}, stmtListHasNoClosures xs = true → ∀ x ∈ xs, stmtHasNoClosures x = true := by
          intro xs; induction xs with
          | nil => intro _ _ hm; cases hm
          | cons _ _ ihL =>
            intro hL x hx; simp only [stmtListHasNoClosures, Bool.and_eq_true] at hL
            exact (List.mem_cons.mp hx).elim (fun h => h ▸ hL.1) (ihL hL.2 x)
        exact ih (hAll hNC s₀ (by simp))
      | let_stmt _ _ ih => simp only [stmtHasNoClosures, Bool.and_eq_true] at hNC; exact ih hNC.2
      | loop _ _ _ _ _ _ ih | allocate _ _ _ _ _ _ ih | makeBuffer _ _ _ _ _ _ ih
      | cloneBuffer _ _ ih | cropBuffer _ _ _ ih | cropDim _ _ _ ih
      | sliceBuffer _ _ _ ih | sliceDim _ _ _ ih | transpose _ _ ih => exact ih hNC
    simpa [stmtHasNoClosures] using hSub hNC1 hPreS1
  obtain ⟨ctx, rfl, rfl, rfl, hRtEq, rfl, rfl, rfl, rfl, ⟨rm⟩⟩ :=
    prefixEval_emitRawPipeline_parLoop hal hRef hExt hMwNe hPreRaw
  refine ⟨ctx, rfl, rfl, rfl, hRtEq, rfl, rfl, rfl, rfl, ⟨{
    r := rm.r, hr1 := rm.hr1, hrLt := rm.hrLt, fuel := rm.fuel, hFuel := rm.hFuel
    sa := rm.sa, sfi := rm.sfi, sci := rm.sci, hFind := rm.hFind, hSfi := rm.hSfi, hSci := rm.hSci
    hScCV := rm.hScCV, hSymEq := rm.hSymEq, hMwEq := rm.hMwEq, hBndEq := rm.hBndEq, hStpEq := rm.hStpEq
    rawLoopBody, s1Body, nxtBody := nxtB, hBodyOpt, hNxtLt, hInPlace, hS1PureOrEq, hS1NoCl, hRawBodyEq := rm.hRawBodyEq
    loopEnvRaw := envRaw, live := rm.live, done := rm.done, stRaw, hLCPar := rm.hLCPar
    hStepPos := rm.hStepPos, hInvLoopOfLB := rm.hInvLoopOfLB, φ, hOuterMap
    hCoordRange := hPreRange, hIdsLt := hPreIds
    mode := rm.mode.imp id fun ⟨pi⟩ => by
      have hNotPureLoop : stmtIsPureSeq (.loop sym mwE bounds stepE? rawLoopBody) = false := by
        have hF := stmtIsPureSeq_syncLoop_false (al := ctx.al) (fuel := rm.fuel) (r := rm.r)
          (sa := rm.sa) (sfi := rm.sfi) (sci := rm.sci) (semSym := pi.semSym) pi.hS2 pi.hSLe
        have hRB := rm.hRawBodyEq
        simp only [pi.hS2, ↓reduceIte, pi.hSem] at hRB
        rw [← hRB, ← rm.hSymEq, ← rm.hMwEq, ← rm.hBndEq, ← rm.hStpEq] at hF
        exact hF
      have hNotPureRaw : stmtIsPureSeq rawBody = false := by
        cases hPR : stmtIsPureSeq rawBody with
        | false => rfl
        | true =>
          have := prefixEval_pureSeq_sub hPR hPreRaw
          rw [this] at hNotPureLoop; cases hNotPureLoop
      obtain ⟨hEqB, hEqE, hEqS⟩ := hNoAlias hNotPureRaw
      exact ⟨{
        semSym := pi.semSym, initVar := pi.initVar, semId := pi.semId
        lbLo := pi.lbLo, lbHi := pi.lbHi, stepVal := pi.stepVal
        hS2 := pi.hS2, hSLe := pi.hSLe, hSem := pi.hSem, hInit := pi.hInit, hNeVar := pi.hNeVar
        hS1EqRaw := hEqB.symm, hEnvEqRaw := hEqE.symm, hStEqRaw := hEqS.symm
        hLenEq := pi.hLenEq, hLB := pi.hLB, hStp := pi.hStp, hPos := pi.hPos
        hLkSem := pi.hLkSem, hSeq0 := pi.hSeq0, hLiveLt := pi.hLiveLt }⟩ }⟩⟩

end Slinky.Builder
