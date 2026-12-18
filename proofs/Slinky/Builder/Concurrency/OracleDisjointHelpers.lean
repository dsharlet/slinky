/-
Disjointness context (`DisjCtx`), bounds evaluation and lifting helpers (`eval_rawBounds_of_curBounds`,
`cur_to_cur_at_rRoot`, `DisjCtx.eval_rawBounds_at_anc_le_par`, `DisjCtx.eval_rawBounds_at_rRoot`),
and alias-chain bounds propagation (`push_chain_to_storeAt`, `push_chain_to_rRoot`,
`push_fwd_chain_to_anc`) for the concurrent swap oracle.
-/

module

public import Slinky.Builder.Concurrency.OracleAccess

@[expose] public section

namespace Slinky.Builder

/-! ### Section 1: `DisjCtx` & Environment Alignment -/

/-- Fixed loop-level context for proving disjointness of outer accesses from distinct workers
    of a parallel or pipelined loop `oc.rRoot`. -/
structure DisjCtx (oc : OracleLoopCtx) where
  sciRoot : ScopeConcInfo
  hSciRoot : oc.ctx.fp.findScopeConc? oc.rRoot = some sciRoot
  hScCV : ScopeConcValid oc.ctx.spec oc.ctx.fp oc.rRoot oc.saRoot oc.sfiRoot sciRoot
  hNotSerial : oc.ctx.fp.isStaticSerialLoop oc.rRoot = false
  loopEnvRaw : Env
  done : DonePred
  stPre : RuntimeState
  iv : Interval
  step : Int
  iters : List Int
  hN0Eq : oc.N₀ = stPre.heap.allocs.length
  hSimPar : SimInv oc.ctx (oc.ctx.spec.loops.parentOf oc.rRoot) loopEnvRaw oc.live done oc.stRaw
  hLCPar : LiveComplete oc.ctx (oc.ctx.spec.loops.parentOf oc.rRoot) oc.live
  hOmvPar : ∀ mv, oc.sfiRoot.origMinVar? = some mv → loopEnvRaw mv = some (.int iv.min)
  hLB : evalPureInterval oc.ctx.opEnv.exprFns loopEnvRaw oc.sfiRoot.loopBounds = .ok (some iv.min, some iv.max)
  hStep : evalPureInt oc.ctx.opEnv.exprFns loopEnvRaw oc.saRoot.step = .ok step
  hStepPos : 0 < step
  hIters : loopIters iv step = some iters
  hAllocCompat : ∀ idOpt idRaw aOpt aRaw, oc.φ idOpt = some idRaw →
    stPre.heap.get? idOpt = some aOpt → oc.stRaw.heap.get? idRaw = some aRaw → AllocCompat aOpt aRaw
  hMode : (oc.pipe? = none ∧ sciRoot.dataParallel = true ∧ sciRoot.syncStages = 0 ∧ oc.sfiRoot.dataParallel = true) ∨
    (∃ ps, oc.pipe? = some ps ∧ sciRoot.dataParallel = false ∧ 2 ≤ sciRoot.syncStages ∧ ps.S = sciRoot.syncStages)

/-- Ghost raw environment at `oc.rRoot` for worker index `w`. -/
def DisjCtx.envRawRoot {oc : OracleLoopCtx} (D : DisjCtx oc) (w : Nat) : Env :=
  D.loopEnvRaw.set oc.saRoot.loopVar (.int (D.iters.getD w 0))

theorem DisjCtx.parLt {oc : OracleLoopCtx} (_ : DisjCtx oc) :
    oc.ctx.spec.loops.parentOf oc.rRoot < oc.rRoot :=
  LoopNest.parentOf_lt oc.ctx.ha.resolved_valid.tree_wf (Nat.ne_of_gt oc.hRoot1) oc.hRootLt

theorem DisjCtx.parStep {oc : OracleLoopCtx} (_ : DisjCtx oc) :
    oc.ctx.spec.loops.Ancestor (oc.ctx.spec.loops.parentOf oc.rRoot) oc.rRoot :=
  .step (Nat.ne_of_gt oc.hRoot1) (.refl _)

theorem DisjCtx.iter_eq {oc : OracleLoopCtx} (D : DisjCtx oc) {w : Nat} (hw : w < D.iters.length) :
    D.iters.getD w 0 = D.iv.min + (w : Int) * D.step := by
  have hSplit : D.iters = D.iters.take w ++ D.iters[w] :: D.iters.drop (w + 1) := by
    rw [← List.drop_eq_getElem_cons hw]; exact (List.take_append_drop w D.iters).symm
  have h1 := (loopIters_split_props D.hStepPos D.hIters hSplit).1
  rw [List.length_take_of_le (Nat.le_of_lt hw)] at h1
  rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hw, Option.getD_some]
  exact h1

theorem DisjCtx.envAt_eq_envRawRoot {oc : OracleLoopCtx} (D : DisjCtx oc) {w : Nat} (hw : w < D.iters.length) :
    ∀ v, (match oc.sfiRoot.origMinVar? with
      | some mv => (D.loopEnvRaw.set mv (.int D.iv.min)).set oc.saRoot.loopVar (.int (D.iv.min + (w : Int) * D.step))
      | none => D.loopEnvRaw.set oc.saRoot.loopVar (.int (D.iv.min + (w : Int) * D.step))) v =
      D.envRawRoot w v := by
  intro v; unfold DisjCtx.envRawRoot; rw [D.iter_eq hw]
  cases hOmv : oc.sfiRoot.origMinVar? with
  | none => rfl
  | some mv =>
    dsimp only
    by_cases hv : v = oc.saRoot.loopVar
    · subst hv; simp [Env.set_same]
    · rw [Env.set_ne _ _ hv, Env.set_ne _ _ hv]
      by_cases hmv : v = mv
      · subst hmv; rw [Env.set_same, D.hOmvPar v hOmv]
      · exact Env.set_ne _ _ hmv

theorem DisjCtx.envRawRoot_agree_par {oc : OracleLoopCtx} (D : DisjCtx oc) (w : Nat) :
    ∀ v, OkVarAtFoldScope oc.ctx.fp (oc.ctx.spec.loops.parentOf oc.rRoot) v →
      D.envRawRoot w v = D.loopEnvRaw v := by
  have hv := oc.ctx.ha.resolved_valid
  obtain ⟨_, _, hScV⟩ := oc.ctx.ha.scopeValid_of_find oc.hRoot1 oc.hRootLt oc.hSaRoot
  have hLvFr := resolved_loopVars_fresh hv oc.hRoot1 oc.hRootLt
  intro v hOk
  refine Env.set_ne D.loopEnvRaw _ fun hEq => ?_
  subst hEq; rw [hScV.loopVar_eq] at hOk
  rcases hOk with hBase | ⟨a, sfiA, mv, _, _, hFA, hOA, hEqV⟩
  · rcases hBase.2.2 with h1 | ⟨anc, _, haLt, haAnc, hEqL⟩ | h3
    · change (oc.ctx.ap.resolved.loopVar oc.rRoot).id < oc.ctx.ap.resolved.baseVarId at h1; omega
    · have hEqA := resolved_loopVars_inj hv oc.hRootLt (oc.ctx.ha.spec_eq ▸ haLt) hEqL
      subst hEqA
      have h1 := LoopNest.Ancestor_le hv.tree_wf (Nat.lt_trans D.parLt oc.hRootLt) (oc.ctx.ha.spec_eq ▸ haAnc)
      exact Nat.not_lt_of_le h1 D.parLt
    · change oc.ctx.ap.resolved.nextVarId ≤ (oc.ctx.ap.resolved.loopVar oc.rRoot).id at h3; omega
  · have hGe := (oc.ctx.hf.origMinVars_range sfiA (List.mem_of_find?_eq_some hFA) mv hOA).1
    change oc.ctx.ap.nextVarId ≤ mv.id at hGe
    have := oc.ctx.ha.san_init; have := oc.ctx.ha.san_wf.init_le; have := oc.ctx.ha.san_next_le
    rw [← hEqV] at hGe; omega

theorem DisjCtx.envRaw_agree_par {oc : OracleLoopCtx} (D : DisjCtx oc) {w : Nat}
    {idOpt : AllocId} {key : Coord} {hRef : Heap}
    (acc : OuterAccessSpec oc w (D.envRawRoot w) idOpt key hRef) :
    ∀ v, OkVarAtFoldScope oc.ctx.fp (oc.ctx.spec.loops.parentOf oc.rRoot) v →
      acc.envRaw v = D.loopEnvRaw v := fun v hv =>
  (acc.hAgRoot v (okVarAtFoldScope_mono oc.ctx.ha.spec_eq D.parStep hv)).trans (D.envRawRoot_agree_par w v hv)

theorem DisjCtx.foldIntEnv_at_rRoot {oc : OracleLoopCtx} (D : DisjCtx oc) {w : Nat}
    {idOpt : AllocId} {key : Coord} {hRef : Heap}
    (acc : OuterAccessSpec oc w (D.envRawRoot w) idOpt key hRef) :
    FoldIntEnv oc.ctx.fp oc.rRoot (D.envRawRoot w) := by
  have hv := oc.ctx.ha.resolved_valid
  have hF := foldIntEnv_of_anc oc.ctx.ha.spec_eq acc.hAncRoot acc.hFoldInt
  have hAg : ∀ v, OkVarAtFoldScope oc.ctx.fp oc.rRoot v → D.envRawRoot w v = acc.envRaw v :=
    fun v hv => (acc.hAgRoot v hv).symm
  have hScope0 : ∀ v, OkVarAtScope oc.ctx.spec oc.ctx.ap.resolved oc.ctx.ap.sanitizer 0 v →
      OkVarAtFoldScope oc.ctx.fp oc.rRoot v := fun v hv0 =>
    .inl (okVarAtScope_mono (oc.ctx.ha.spec_eq.symm ▸ loopNest_ancestor_zero hv.tree_wf oc.hRootLt) (oc.ctx.ha.spec_eq.symm ▸ hv0))
  refine ⟨fun v hvA hvNL => ?_, fun p hp => ?_, fun a ha1 haAnc => ?_, fun a sfi mv ha1 haAnc hFA hOmv => ?_⟩
  · have hvA' : v ∈ oc.ctx.spec.args := oc.ctx.ha.spec_eq ▸ hvA
    have h1 : v.id < oc.ctx.ap.resolved.baseVarId := by rw [hv.baseVarId_eq]; have := mem_args_le_specMaxVarId hvA'; omega
    have h2 : oc.ctx.ap.resolved.baseVarId ≤ oc.ctx.ap.resolved.nextVarId := by
      rw [hv.baseVarId_eq, hv.nextVarId_eq]; unfold LoopNest.size; omega
    have := oc.ctx.ha.san_init; have := oc.ctx.ha.san_wf.init_le
    have hOk : OkVarAtFoldScope oc.ctx.fp oc.rRoot v := hScope0 v ⟨by omega,
      fun hm => by obtain ⟨b, hb, rfl⟩ := List.mem_map.mp hm; exact (hv.buffers_disjoint_args_lets b hb).1 hvA', .inl h1⟩
    rw [hAg v hOk]; exact hF.1 v hvA hvNL
  · have hOk : OkVarAtFoldScope oc.ctx.fp oc.rRoot p.1 :=
      .inl (okVarAtScope_mono (oc.ctx.ha.spec_eq.symm ▸ loopNest_ancestor_zero hv.tree_wf oc.hRootLt)
        (okVarAtScope_of_sanitized oc.ctx.ha.san_wf oc.ctx.ha.san_init (oc.ctx.ha.san_wf.repl_bounds p hp).2.1
          (fun hm => by
            obtain ⟨b, hb, hEq⟩ := List.mem_map.mp hm
            have := (mem_buffers_sym_lt_nextVarId hv (oc.ctx.ha.spec_eq ▸ hb)).2
            have := oc.ctx.ha.san_init; have := (oc.ctx.ha.san_wf.repl_bounds p hp).1
            rw [← hEq] at this; omega) (.inr ⟨p.2, hp⟩)))
    rw [hAg p.1 hOk]; exact hF.2.1 p hp
  · have haLt := LoopNest.Ancestor_lt_size hv.tree_wf oc.hRootLt (oc.ctx.ha.spec_eq ▸ haAnc)
    have hLvFr := resolved_loopVars_fresh hv ha1 haLt
    have := oc.ctx.ha.san_init; have := oc.ctx.ha.san_wf.init_le
    have hOk : OkVarAtFoldScope oc.ctx.fp oc.rRoot (oc.ctx.ap.resolved.loopVar a) :=
      .inl ⟨by change (oc.ctx.ap.resolved.loopVar a).id < oc.ctx.ap.sanitizer.nextVarId; omega,
        fun hm => by
          obtain ⟨b, hb, hEq⟩ := List.mem_map.mp hm
          have := (mem_buffers_sym_lt_nextVarId hv (oc.ctx.ha.spec_eq ▸ hb)).1
          rw [hEq] at this; omega,
        .inr (.inl ⟨a, ha1, oc.ctx.ha.spec_eq.symm ▸ haLt, haAnc, rfl⟩)⟩
    rw [hAg _ hOk]; exact hF.2.2.1 a ha1 haAnc
  · rw [hAg mv (.inr ⟨a, sfi, mv, ha1, haAnc, hFA, hOmv, rfl⟩)]
    exact hF.2.2.2 a sfi mv ha1 haAnc hFA hOmv

theorem DisjCtx.ancLoopEnvOk_at_rRoot {oc : OracleLoopCtx} (D : DisjCtx oc) {w : Nat}
    {idOpt : AllocId} {key : Coord} {hRef : Heap}
    (acc : OuterAccessSpec oc w (D.envRawRoot w) idOpt key hRef) :
    AncLoopEnvOk oc.ctx.spec oc.ctx.fp oc.ctx.opEnv.exprFns oc.rRoot (D.envRawRoot w) := by
  have hv := oc.ctx.ha.resolved_valid
  have hA := ancLoopEnvOk_of_anc acc.hAncRoot acc.hAncLV
  have hAg : ∀ v, OkVarAtFoldScope oc.ctx.fp oc.rRoot v → D.envRawRoot w v = acc.envRaw v :=
    fun v hv => (acc.hAgRoot v hv).symm
  intro a ha1 haAnc
  have haLt := LoopNest.Ancestor_lt_size hv.tree_wf oc.hRootLt haAnc
  obtain ⟨hLv, hStp, hSfi⟩ := hA a ha1 haAnc
  have hLvFr := resolved_loopVars_fresh hv ha1 haLt
  have := oc.ctx.ha.san_init; have := oc.ctx.ha.san_wf.init_le
  have hOkLv : OkVarAtFoldScope oc.ctx.fp oc.rRoot (oc.ctx.ap.resolved.loopVar a) :=
    .inl ⟨by change (oc.ctx.ap.resolved.loopVar a).id < oc.ctx.ap.sanitizer.nextVarId; omega,
      fun hm => by
        obtain ⟨b, hb, hEq⟩ := List.mem_map.mp hm
        have := (mem_buffers_sym_lt_nextVarId hv (oc.ctx.ha.spec_eq ▸ hb)).1
        rw [hEq] at this; omega,
      .inr (.inl ⟨a, ha1, oc.ctx.ha.spec_eq.symm ▸ haLt, oc.ctx.ha.spec_eq.symm ▸ haAnc, rfl⟩)⟩
  refine ⟨by rw [hAg _ hOkLv]; exact hLv, fun sa hSa => ?_, fun sfi hSfiF => ?_⟩
  · obtain ⟨sv, hEvS, hPos⟩ := hStp sa hSa
    obtain ⟨_, _, hScV⟩ := oc.ctx.ha.scopeValid_of_find ha1 haLt hSa
    have hSafeS : ExprSafe (OkVarAtFoldScope oc.ctx.fp oc.rRoot) sa.step :=
      exprSafe_mono (fun _ hv0 => .inl (okVarAtScope_mono
        (oc.ctx.ha.spec_eq.symm ▸ loopNest_ancestor_zero hv.tree_wf oc.hRootLt) (oc.ctx.ha.spec_eq.symm ▸ hv0)))
        hScV.step_safe
    exact ⟨sv, (evalPureInt_agreeOn_foldScope hSafeS hAg).trans hEvS, hPos⟩
  · obtain ⟨lbLo, lbHi, hEvLB, hOmv⟩ := hSfi sfi hSfiF
    have hSfV := oc.ctx.hf.scopeFoldValid ha1 haLt hSfiF
    have hParAnc : oc.ctx.spec.loops.Ancestor (oc.ctx.spec.loops.parentOf a) oc.rRoot :=
      .trans (.step (Nat.ne_of_gt ha1) (.refl _)) haAnc
    have hSafeLB : IntervalSafe (OkVarAtFoldScope oc.ctx.fp oc.rRoot) sfi.loopBounds :=
      intervalSafe_mono (fun _ hw => okVarAtFoldScope_mono oc.ctx.ha.spec_eq hParAnc hw) hSfV.loopBounds_safe
    exact ⟨lbLo, lbHi, (evalPureInterval_agreeOn_foldScope hSafeLB hAg).trans hEvLB, fun mv hmv => by
      rw [hAg mv (.inr ⟨a, sfi, mv, ha1, oc.ctx.ha.spec_eq.symm ▸ haAnc, hSfiF, hmv, rfl⟩)]
      exact hOmv mv hmv⟩

/-! ### Section 2: `curBounds` ↔ `rawBounds` Conversion & Bounds Evaluation -/

/-- Any buffer slid at a strict ancestor `si.loopRef < r` whose producer runs inside `r` MUST
    escape `r` (so it has a consumer and is tiled in `loopCrops r`). -/
theorem loopCropped_of_slid_strict_anc {spec : PipelineSpec} {fp : FoldedPipeline}
    (hf : FoldedValid spec fp) {b : BufferExpr} (hb : b ∈ spec.buffers)
    {si : SlideInfo} (hSl : fp.slideInfoOf b.sym = some si)
    {r : LoopRef} (hr1 : 1 ≤ r) (hrLt : r < spec.loops.size)
    (hNe : si.loopRef ≠ r) (hSiAncR : spec.loops.Ancestor si.loopRef r)
    {prod : Func} (hProd : spec.findProducer? b.sym = some prod)
    (hCompAnc : spec.loops.Ancestor r (fp.base.resolved.computeAt prod.id)) :
    (∃ g ∈ spec.funcs, ∃ inp ∈ g.inputs, inp.buffer = b.sym) ∧
    ∃ dim, (b.sym, dim) ∈ fp.base.resolved.loopCrops r := by
  have hv := hf.base_valid.resolved_valid
  obtain ⟨hProdM, o, ho, hoEq⟩ := (findProducer?_some_iff hv.all_out_bufs_nodup).mp hProd
  have hCompLt := (hv.func_scopes_valid prod hProdM).2.1
  rcases (hf.slideInfoValid hb hSl).producer_or_consumer_sep prod hProd with hEq | ⟨c, hcDC, g, hg, hCons, hNotAncG⟩
  · exfalso
    have hLe1 := LoopNest.Ancestor_le hv.tree_wf hrLt hSiAncR
    have hLe2 := LoopNest.Ancestor_le hv.tree_wf hCompLt hCompAnc
    rw [hEq] at hLe2; exact hNe (Nat.le_antisymm hLe1 hLe2)
  · obtain ⟨hc0, hcLt, hParC, hcAncP⟩ := LoopNest.directChildOf_spec hv.tree_wf hCompLt hcDC
    obtain ⟨c', _, hc'0, _, hParC', hc'AncR⟩ := LoopNest.directChildOf_exists hv.tree_wf hrLt hNe hSiAncR
    have hCEq : c' = c := LoopNest.directChildOf_unique hv.tree_wf hCompLt hc'0 hParC' (.trans hc'AncR hCompAnc) hc0 hParC hcAncP
    subst c'
    have hNotG : ¬ spec.loops.Ancestor r (fp.base.resolved.computeAt g.id) := fun hRG =>
      hNotAncG (.trans hc'AncR hRG)
    obtain ⟨_, dim, hDim⟩ := hv.escaping_tiled r hr1 hrLt prod hProdM hCompAnc o ho
      (.inr ⟨g, hg, hoEq.symm ▸ hCons, hNotG⟩)
    exact ⟨⟨g, hg, hCons⟩, dim, hoEq ▸ hDim⟩

/-- Public copy of `evalPureBox_raw_of_cur_slid_here` for a buffer slid at scope `r`. -/
theorem evalPureBox_raw_of_cur_slid_here_pub {spec : PipelineSpec} {fp : FoldedPipeline}
    (hf : FoldedValid spec fp) {fnEnv : PureExprEnv} {curEnv : Env}
    {r : LoopRef} (hr1 : 1 ≤ r) (hr : r < spec.loops.size)
    {b : BufferExpr} (hb : b ∈ spec.buffers)
    (hFInt : FoldIntEnv fp r curEnv) (hAncLV : AncLoopEnvOk spec fp fnEnv r curEnv)
    {sa : ScopeAnalysis} {sfi : ScopeFoldInfo}
    (hSa : fp.base.findScope? r = some sa) (hSfi : fp.findScopeFold? r = some sfi)
    {rawB curBox : BoxExpr} (hRaw : fp.rawBoundsAt r b.sym = some rawB) (hCur : fp.curBoundsAt r b.sym = some curBox)
    (hRawSafe : BoxSafe (OkVarAtFoldScope fp r) rawB)
    {si : SlideInfo} (hSl : fp.slideInfoOf b.sym = some si) (hSiR : si.loopRef = r)
    {eCur : List (Option Int × Option Int)} (hEvCur : evalPureBox fnEnv curEnv curBox = .ok eCur) :
    ∃ eRaw, evalPureBox fnEnv curEnv rawB = .ok eRaw := by
  have hSlV := hf.slideInfoValid hb hSl
  have hOth := hSlV.otherDims_indep sa sfi rawB curBox (hSiR.symm ▸ hSa) (hSiR.symm ▸ hSfi) (hSiR.symm ▸ hRaw) (hSiR.symm ▸ hCur)
  obtain ⟨rawD, _, hRawD, _, hSlDim⟩ := hSlV.slideDim_valid sa sfi rawB curBox (hSiR.symm ▸ hSa) (hSiR.symm ▸ hSfi) (hSiR.symm ▸ hRaw) (hSiR.symm ▸ hCur)
  obtain ⟨⟨lvVal, hLv⟩, hStp, hSfiEv⟩ := hAncLV r hr1 (.refl r)
  obtain ⟨_, _, hsv⟩ := hf.base_valid.scopeValid_of_find hr1 hr hSa
  obtain ⟨stepVal, hEvStp, hStpPos⟩ := hStp sa hSa
  obtain ⟨lbLo, lbHi, hEvLB, hOmvBind⟩ := hSfiEv sfi hSfi
  obtain ⟨rLo, rHi, _, hEvRawDAt, _⟩ := hSlDim.eval_sub fnEnv curEnv stepVal lbLo lbHi
    (hSiR.symm ▸ foldIntEnv_of_anc hf.base_valid.spec_eq (.step (Nat.ne_of_gt hr1) (.refl _)) hFInt) hEvStp hStpPos hEvLB lvVal
  have hSet : ∀ (e : Env) (x : Var) (v : RuntimeVal) w, e x = some v → (e.set x v) w = e w := fun e x v w hx => by
    by_cases h : w = x <;> simp [Env.set, h, hx]
  have hEnvAtEq : ∀ w, (match sfi.origMinVar? with
      | some mv => (curEnv.set mv (.int lbLo)).set sa.loopVar (.int lvVal)
      | none => curEnv.set sa.loopVar (.int lvVal)) w = curEnv w := fun w => by
    cases hOmv : sfi.origMinVar? with
    | none => exact hSet _ _ _ w (hsv.loopVar_eq ▸ hLv)
    | some mv =>
      have h1 := fun u => hSet curEnv mv (.int lbLo) u (hOmvBind mv hOmv)
      exact (hSet _ _ _ w ((h1 _).trans (hsv.loopVar_eq ▸ hLv))).trans (h1 w)
  have hEvRawD : evalPureInterval fnEnv curEnv rawD = .ok (some rLo, some rHi) :=
    (evalPureInterval_agreeOn_all (intervalSafe_true_of_foldScope (hRawSafe rawD (List.mem_of_getElem? hRawD))) hEnvAtEq) ▸ hEvRawDAt
  obtain ⟨_, hMapCur⟩ := evalPureBox_getElem?_ok hEvCur
  apply evalPureBox_of_getElem?_ok; intro d iv hd
  by_cases hdd : d = si.dim
  · subst d; cases Option.some.inj (hRawD.symm.trans hd); exact ⟨(some rLo, some rHi), hEvRawD⟩
  · obtain ⟨oiC, _, hEvC⟩ := hMapCur d iv (hOth d hdd iv hd).2; exact ⟨oiC, hEvC⟩

/-- Evaluate `rawBoundsAt r b.sym` cleanly from `curBoundsAt r b.sym` (for any non-input buffer `b`
    produced inside `r`, handling unslid, slid-here, and slid-at-strict-ancestor uniformly). -/
theorem eval_rawBounds_of_curBounds {spec : PipelineSpec} {fp : FoldedPipeline}
    (hf : FoldedValid spec fp) {fnEnv : PureExprEnv} {curEnv : Env}
    {b : BufferExpr} (hb : b ∈ spec.buffers) (hni : b.sym ∉ spec.inputs)
    {prod : Func} (hProd : spec.findProducer? b.sym = some prod)
    {r : LoopRef} (hr : r < spec.loops.size)
    (hCompAnc : spec.loops.Ancestor r (fp.base.resolved.computeAt prod.id))
    (hFInt : FoldIntEnv fp r curEnv) (hAncLV : AncLoopEnvOk spec fp fnEnv r curEnv)
    {curBox : BoxExpr} {eCur : List (Option Int × Option Int)}
    (hCur : fp.curBoundsAt r b.sym = some curBox) (hEvCur : evalPureBox fnEnv curEnv curBox = .ok eCur) :
    ∃ rawB eRaw, fp.rawBoundsAt r b.sym = some rawB ∧ evalPureBox fnEnv curEnv rawB = .ok eRaw ∧
      ∀ c : Coord, MathBuf.CoordInOptBox eCur c → MathBuf.CoordInOptBox eRaw c := by
  have hv := hf.base_valid.resolved_valid
  obtain ⟨rawB, curB', hRaw, hCur', _, _, hRawSafe, _, _⟩ := hf.bounds_complete r hr b hb
  rw [hCur, Option.some.injEq] at hCur'; subst curB'
  have hCov : ∀ eRaw, evalPureBox fnEnv curEnv rawB = .ok eRaw →
      ∀ c, MathBuf.CoordInOptBox eCur c → MathBuf.CoordInOptBox eRaw c := fun eRaw hEvR => by
    by_cases hr0 : r = 0
    · subst hr0
      have hEq : curBox = rawB := Option.some.inj (hCur.symm.trans hRaw)
      subst hEq; rw [hEvCur, Except.ok.injEq] at hEvR; subst eRaw; exact fun _ h => h
    · have hr1 : 1 ≤ r := Nat.pos_of_ne_zero hr0
      have hParLt := Nat.lt_trans (LoopNest.parentOf_lt hv.tree_wf hr0 hr) hr
      obtain ⟨sfi, sa, hSfi, hSa, _⟩ := hf.scopeFolds_complete r hr1 hr
      obtain ⟨parRaw, parCur, hParRaw, hParCur, _⟩ := hf.bounds_complete _ hParLt b hb
      exact (hf.bounds_rel_parent r hr1 hr sa sfi hSa hSfi b hb parRaw parCur rawB curBox hParRaw hParCur hRaw hCur).cur_covers_raw
        hni fnEnv curEnv eCur eRaw hEvCur hEvR
  cases hSl : fp.slideInfoOf b.sym with
  | none =>
    have hEq := fp_curBoundsAt_eq_rawBoundsAt_of_not_slid_anc hf hr hb (by simp [hSl])
    have hB : curBox = rawB := Option.some.inj (hCur.symm.trans (hEq.trans hRaw))
    exact ⟨rawB, eCur, hRaw, hB ▸ hEvCur, fun _ hc => hc⟩
  | some si =>
    by_cases hAncSi : spec.loops.Ancestor si.loopRef r
    · by_cases hEqSi : si.loopRef = r
      · have hr1 : 1 ≤ r := hEqSi ▸ (hf.slideInfoValid hb hSl).loopRef_pos
        obtain ⟨sfi, sa, hSfi, hSa, _⟩ := hf.scopeFolds_complete r hr1 hr
        obtain ⟨eRaw, hEvR⟩ := evalPureBox_raw_of_cur_slid_here_pub hf hr1 hr hb hFInt hAncLV hSa hSfi hRaw hCur hRawSafe hSl hEqSi hEvCur
        exact ⟨rawB, eRaw, hRaw, hEvR, hCov eRaw hEvR⟩
      · have hr1 : 1 ≤ r := Nat.le_trans (hf.slideInfoValid hb hSl).loopRef_pos (LoopNest.Ancestor_le hv.tree_wf hr hAncSi)
        obtain ⟨hCons, _⟩ := loopCropped_of_slid_strict_anc hf hb hSl hr1 hr hEqSi hAncSi hProd hCompAnc
        obtain ⟨ancCur, eAncCur, hAncCur, hEvAncCur, _⟩ :=
          curBounds_to_anc hf hb hni hr hAncSi hFInt hAncLV (.inr (.inr hCons)) curBox eCur hCur hEvCur
        have hSiPos := (hf.slideInfoValid hb hSl).loopRef_pos
        have hSiLt := (hf.slideInfoValid hb hSl).loopRef_lt
        obtain ⟨sfiSi, saSi, hSfiSi, hSaSi, _⟩ := hf.scopeFolds_complete si.loopRef hSiPos hSiLt
        obtain ⟨rawSi, curSi', hRawSi, hCurSi', _, _, hRawSiSafe, _, _⟩ := hf.bounds_complete si.loopRef hSiLt b hb
        rw [hAncCur, Option.some.injEq] at hCurSi'; subst curSi'
        obtain ⟨eRawSi, hEvRawSi⟩ := evalPureBox_raw_of_cur_slid_here_pub hf hSiPos hSiLt hb
          (foldIntEnv_of_anc hf.base_valid.spec_eq hAncSi hFInt) (ancLoopEnvOk_of_anc hAncSi hAncLV)
          hSaSi hSfiSi hRawSi hAncCur hRawSiSafe hSl rfl hEvAncCur
        -- Induct down from `si.loopRef` to `r` along `loopCrops`!
        suffices ∀ s, spec.loops.Ancestor si.loopRef s → spec.loops.Ancestor s r →
            ∃ rawS eRawS, fp.rawBoundsAt s b.sym = some rawS ∧ evalPureBox fnEnv curEnv rawS = .ok eRawS by
          obtain ⟨rawB', eRaw, hRaw', hEvR⟩ := this r hAncSi (.refl r)
          rw [hRaw, Option.some.injEq] at hRaw'; subst rawB'
          exact ⟨rawB, eRaw, hRaw, hEvR, hCov eRaw hEvR⟩
        intro s; induction s using Nat.strong_induction_on with
        | ind s ih =>
          intro hSiS hSR
          by_cases hEqS : si.loopRef = s
          · subst hEqS; exact ⟨rawSi, eRawSi, hRawSi, hEvRawSi⟩
          · have hsLt := LoopNest.Ancestor_lt_size hv.tree_wf hr hSR
            have hs1 : 1 ≤ s := Nat.le_trans hSiPos (LoopNest.Ancestor_le hv.tree_wf hsLt hSiS)
            have hs0 : s ≠ 0 := Nat.ne_of_gt hs1
            have hParLtS := LoopNest.parentOf_lt hv.tree_wf hs0 hsLt
            have hParAncR : spec.loops.Ancestor (spec.loops.parentOf s) r := .trans (.step hs0 (.refl _)) hSR
            have hSiPar : spec.loops.Ancestor si.loopRef (spec.loops.parentOf s) :=
              (LoopNest.Ancestor_parentOf_of_ne hEqS hSiS).2
            obtain ⟨parRaw, eParRaw, hParRaw, hEvParRaw⟩ := ih _ hParLtS hSiPar hParAncR
            obtain ⟨_, dim, hDim⟩ := loopCropped_of_slid_strict_anc hf hb hSl hs1 hsLt hEqS hSiS hProd (.trans hSR hCompAnc)
            obtain ⟨sfiS, saS, hSfiS, hSaS, _⟩ := hf.scopeFolds_complete s hs1 hsLt
            obtain ⟨_, parCur, hParRaw', hParCur, _, _, _, _, _⟩ := hf.bounds_complete _ (Nat.lt_trans hParLtS hsLt) b hb
            rw [hParRaw, Option.some.injEq] at hParRaw'; subst parRaw
            obtain ⟨rawS, curS, hRawS, hCurS, _, _, _, _, _⟩ := hf.bounds_complete s hsLt b hb
            obtain ⟨pRawIv, _, hpRawIv, _, hRawEq, _⟩ :=
              (hf.bounds_rel_parent s hs1 hsLt saS sfiS hSaS hSfiS b hb _ parCur rawS curS hParRaw hParCur hRawS hCurS).tiled_eq dim hDim
            obtain ⟨⟨lvVal, hLv⟩, hStpS, _⟩ := hAncLV s hs1 hSR
            obtain ⟨_, _, hScVS⟩ := hf.base_valid.scopeValid_of_find hs1 hsLt hSaS
            obtain ⟨stepVal, hEvStp, _⟩ := hStpS saS hSaS
            have hEvLv : evalPureInt fnEnv curEnv (.var saS.loopVar) = .ok lvVal := by
              simp [evalPureInt, evalPureExpr, evalExpr, hScVS.loopVar_eq, hLv, Except.map, bind, Except.bind]
            have hEvMax : evalPureInt fnEnv curEnv (.sub (.add (.var saS.loopVar) saS.step) (.const 1)) =
                .ok (lvVal + stepVal - 1) := by
              have hAdd := evalPureInt_binOp (op := .add) hScVS.step_safe.1 hEvLv hEvStp
              simpa [Expr.sub, Expr.add, evalIntBinOp] using
                evalPureInt_binOp (op := .sub) rfl hAdd (evalPureInt_const_sync fnEnv curEnv 1)
            have hTileSafe : IntervalSafe (fun _ => True)
                ⟨some (.var saS.loopVar), some (.sub (.add (.var saS.loopVar) saS.step) (.const 1))⟩ :=
              ⟨fun _ h => by cases h; exact ⟨rfl, rfl, fun _ _ => trivial⟩,
               fun _ h => by cases h; exact ⟨by simp [Expr.sub, Expr.add, isPureExpr, hScVS.step_safe.1],
                 by simp [Expr.sub, Expr.add, exprHasNoBufField, hScVS.step_safe.2.1], fun _ _ => trivial⟩⟩
            have hEvTile : evalPureInterval fnEnv curEnv
                ⟨some (.var saS.loopVar), some (.sub (.add (.var saS.loopVar) saS.step) (.const 1))⟩ =
                .ok (some lvVal, some (lvVal + stepVal - 1)) := by
              rw [evalPureInterval_iff]; exact ⟨hEvLv, hEvMax⟩
            obtain ⟨_, hMapPar⟩ := evalPureBox_getElem?_ok hEvParRaw
            have hEvS : ∃ eRawS, evalPureBox fnEnv curEnv rawS = .ok eRawS := by
              rw [hRawEq]; apply evalPureBox_of_getElem?_ok; intro d iv hd
              by_cases hdd : d = dim
              · subst d
                have hDimLt := (List.getElem?_eq_some_iff.mp hpRawIv).1
                rw [List.getElem?_set_self hDimLt, Option.some.injEq] at hd; subst iv
                obtain ⟨oiP, _, hEvP⟩ := hMapPar dim pRawIv hpRawIv
                exact ⟨_, evalPureInterval_intersect hTileSafe hEvP hEvTile⟩
              · rw [List.getElem?_set_ne (Ne.symm hdd)] at hd
                obtain ⟨oiP, _, hEvP⟩ := hMapPar d iv hd
                exact ⟨oiP, hEvP⟩
            obtain ⟨eRawS, hEvRawS⟩ := hEvS
            exact ⟨rawS, eRawS, hRawS, hEvRawS⟩
    · have hEq := fp_curBoundsAt_eq_rawBoundsAt_of_not_slid_anc hf hr hb fun si' hSl' hA => by
        rw [hSl, Option.some.injEq] at hSl'; subst si'; exact hAncSi hA
      have hB : curBox = rawB := Option.some.inj (hCur.symm.trans (hEq.trans hRaw))
      exact ⟨rawB, eCur, hRaw, hB ▸ hEvCur, fun _ hc => hc⟩

/-- Lift `curBoundsAt acc.rCur acc.bufSym` up to `curBoundsAt oc.rRoot acc.bufSym` at `D.envRawRoot w`
    for any written `OuterAccessSpec`. -/
theorem DisjCtx.cur_to_cur_at_rRoot {oc : OracleLoopCtx} (D : DisjCtx oc) {w : Nat}
    {idOpt : AllocId} {key : Coord} {hRef : Heap}
    (acc : OuterAccessSpec oc w (D.envRawRoot w) idOpt key hRef) (hW : acc.isWrite = true) :
    ∃ curBoxR eCurR, oc.ctx.fp.curBoundsAt oc.rRoot acc.bufSym = some curBoxR ∧
      evalPureBox oc.ctx.opEnv.exprFns (D.envRawRoot w) curBoxR = .ok eCurR ∧
      MathBuf.CoordInOptBox eCurR acc.coord := by
  have hv := oc.ctx.ha.resolved_valid
  have hbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp acc.hFindBuf
  obtain ⟨⟨o, hoM, hoEq⟩, _, ⟨curBox, eCur, hCB, hEvC, hcC⟩⟩ := acc.hWriteProps hW
  have hSfP := oc.ctx.ha.sanFuncs_props acc.sf acc.hSfMem
  have hni : acc.bufExpr.sym ∉ oc.ctx.spec.inputs := fun hIn => by
    obtain ⟨_, _, _, hNP⟩ := hv.inputs_valid _ hIn
    exact hNP acc.sf.orig hSfP.orig_mem o hoM (hoEq.trans hbM.2.symm)
  have hnc : acc.bufExpr.constant.isNone = true := by
    cases hcb : acc.bufExpr.constant with
    | none => rfl
    | some _ => exact absurd (hoEq.trans hbM.2.symm) ((hv.buffers_disjoint_args_lets acc.bufExpr hbM.1).2.2 (by simp [hcb]) acc.sf.orig hSfP.orig_mem o hoM)
  obtain ⟨_, curBoxR, _, hCBR, _, _, _, hSafeR, _⟩ := oc.ctx.hf.bounds_complete oc.rRoot oc.hRootLt acc.bufExpr hbM.1
  have hLiftEnv : ∃ eCurR, evalPureBox oc.ctx.opEnv.exprFns acc.envRaw curBoxR = .ok eCurR ∧
      MathBuf.CoordInOptBox eCurR acc.coord := by
    by_cases hLive : acc.bufExpr.sym ∈ oc.ctx.spec.outputs ∨ acc.bufExpr.constant.isSome = true ∨
        ∃ g ∈ oc.ctx.spec.funcs, ∃ inp ∈ g.inputs, inp.buffer = acc.bufExpr.sym
    · obtain ⟨ancBox, eAnc, hAncB, hEvAnc, hSubAnc⟩ := curBounds_to_anc oc.ctx.hf hbM.1 hni acc.hrLt
        acc.hAncRoot acc.hFoldInt acc.hAncLV hLive curBox eCur (hbM.2.symm ▸ hCB) hEvC
      rw [hCBR, Option.some.injEq] at hAncB; subst ancBox
      exact ⟨eAnc, hEvAnc, hSubAnc acc.coord hcC⟩
    · push Not at hLive; obtain ⟨hno, _, hUncon⟩ := hLive
      have hEvAll := scopeBounds_unconsumed_eval oc.ctx.hf hbM.1 hni hno hnc hUncon acc.hrLt acc.hAncLV
      suffices ∀ s, oc.ctx.spec.loops.Ancestor oc.rRoot s → oc.ctx.spec.loops.Ancestor s acc.rCur →
          ∀ boxS eS, oc.ctx.fp.curBoundsAt s acc.bufExpr.sym = some boxS →
            evalPureBox oc.ctx.opEnv.exprFns acc.envRaw boxS = .ok eS →
            ∃ eR, evalPureBox oc.ctx.opEnv.exprFns acc.envRaw curBoxR = .ok eR ∧
              ∀ c, MathBuf.CoordInOptBox eS c → MathBuf.CoordInOptBox eR c by
        obtain ⟨eR, hEvR, hSub⟩ := this acc.rCur acc.hAncRoot (.refl _) curBox eCur (hbM.2.symm ▸ hCB) hEvC
        exact ⟨eR, hEvR, hSub acc.coord hcC⟩
      intro s; induction s using Nat.strong_induction_on with
      | ind s ih =>
        intro hRS hSC boxS eS hBoxS hEvS
        by_cases hEq : oc.rRoot = s
        · subst s; rw [hCBR, Option.some.injEq] at hBoxS; subst boxS; exact ⟨eS, hEvS, fun _ h => h⟩
        · obtain ⟨hs0, hAncP⟩ := LoopNest.Ancestor_parentOf_of_ne hEq hRS
          have hs1 : 1 ≤ s := Nat.pos_of_ne_zero hs0
          have hsLt := LoopNest.Ancestor_lt_size hv.tree_wf acc.hrLt hSC
          have hParLtS := LoopNest.parentOf_lt hv.tree_wf hs0 hsLt
          have hParAncC : oc.ctx.spec.loops.Ancestor (oc.ctx.spec.loops.parentOf s) acc.rCur := .trans (.step hs0 (.refl _)) hSC
          obtain ⟨sfiS, saS, hSfiS, hSaS, _⟩ := oc.ctx.hf.scopeFolds_complete s hs1 hsLt
          obtain ⟨parRaw, parCur, hParRaw, hParCur, _⟩ := oc.ctx.hf.bounds_complete _ (Nat.lt_trans hParLtS hsLt) acc.bufExpr hbM.1
          obtain ⟨rawS, curS', hRawS, hCurS', _⟩ := oc.ctx.hf.bounds_complete s hsLt acc.bufExpr hbM.1
          rw [hBoxS, Option.some.injEq] at hCurS'; subst curS'
          obtain ⟨_, ⟨ePar, hEvPar⟩⟩ := hEvAll _ hParAncC parRaw parCur hParRaw hParCur
          have hCov := (oc.ctx.hf.bounds_rel_parent s hs1 hsLt saS sfiS hSaS hSfiS acc.bufExpr hbM.1
            parRaw parCur rawS boxS hParRaw hParCur hRawS hBoxS).cur_covers_parent hni oc.ctx.opEnv.exprFns acc.envRaw eS ePar hEvS hEvPar
          obtain ⟨eR, hEvR, hSub⟩ := ih _ hParLtS hAncP hParAncC parCur ePar hParCur hEvPar
          exact ⟨eR, hEvR, fun c hc => hSub c (hCov c hc)⟩
  obtain ⟨eCurR, hEvRawR, hcR⟩ := hLiftEnv
  exact ⟨curBoxR, eCurR, hbM.2 ▸ hCBR,
    (evalPureBox_agreeOn_foldScope hSafeR fun v hv => (acc.hAgRoot v hv).symm).trans hEvRawR, hcR⟩

/-- Evaluate `rawBoundsAt (storeAt u) u` in `acc.envRaw` for any mutable declared buffer `u`
    (`storeAt u ≤ parentOf oc.rRoot` via `D.hSimPar`, or `oc.rRoot ≤ storeAt u` via `acc.hOwnedRaw`). -/
theorem DisjCtx.eval_rawBounds_at_storeAt {oc : OracleLoopCtx} (D : DisjCtx oc) {w : Nat}
    {idOpt : AllocId} {key : Coord} {hRef : Heap}
    (acc : OuterAccessSpec oc w (D.envRawRoot w) idOpt key hRef)
    {u : Var} {bExpr : BufferExpr}
    (hfb : oc.ctx.spec.findBuffer? u = some bExpr)
    (hDecl : isDeclaredBuf oc.ctx acc.rCur [] u)
    (hMut : IsMutableRoot oc.ctx u) :
    ∃ rawB eRaw, oc.ctx.fp.rawBoundsAt (oc.ctx.ap.resolved.storeAt u) u = some rawB ∧
      evalPureBox oc.ctx.opEnv.exprFns acc.envRaw rawB = .ok eRaw := by
  have hv := oc.ctx.ha.resolved_valid
  have hbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
  have hStAncC := isDeclaredBuf_storeAt_anc acc.hrLt hDecl
  by_cases hInRoot : oc.ctx.spec.loops.Ancestor oc.rRoot (oc.ctx.ap.resolved.storeAt u)
  · exact acc.hOwnedRaw u hDecl hInRoot hMut
  · -- `storeAt u` and `oc.rRoot` are both ancestors of `acc.rCur`, so `storeAt u ≤ parentOf oc.rRoot`!
    have hStAncPar : oc.ctx.spec.loops.Ancestor (oc.ctx.ap.resolved.storeAt u) (oc.ctx.spec.loops.parentOf oc.rRoot) := by
      have hStLe := LoopNest.Ancestor_le hv.tree_wf acc.hrLt hStAncC
      by_cases hLeR : oc.rRoot ≤ oc.ctx.ap.resolved.storeAt u
      · exact False.elim (hInRoot (LoopNest.Ancestor_of_common_desc hv.tree_wf acc.hrLt acc.hAncRoot hStAncC hLeR))
      · have hAncR := LoopNest.Ancestor_of_common_desc hv.tree_wf acc.hrLt hStAncC acc.hAncRoot (Nat.le_of_not_le hLeR)
        exact (LoopNest.Ancestor_parentOf_of_ne (fun h => hInRoot (by rw [h]; exact .refl _)) hAncR).2
    have hParLt := Nat.lt_trans D.parLt oc.hRootLt
    have hStLt := LoopNest.Ancestor_lt_size hv.tree_wf hParLt hStAncPar
    obtain ⟨rawB, _, hRawB, _, _, _, hRawSafe, _, _⟩ := oc.ctx.hf.bounds_complete (oc.ctx.ap.resolved.storeAt u) hStLt bExpr hbM.1
    have hAgSt : ∀ v, OkVarAtFoldScope oc.ctx.fp (oc.ctx.ap.resolved.storeAt u) v → acc.envRaw v = D.loopEnvRaw v :=
      fun v hv => D.envRaw_agree_par acc v (okVarAtFoldScope_mono oc.ctx.ha.spec_eq hStAncPar hv)
    rcases hDecl with hIn | hOut | ⟨b', hfb', hcb'⟩ | ⟨b', hfb', hInt, _, _⟩
    · -- `u ∈ inputs`: impossible since `IsMutableRoot` (wait: `u` itself is an input → `findRoot u = u`)
      exfalso
      have hR : oc.ctx.al.forest.findRoot u = u := findRoot_of_parentOf?_none (by
        cases hp : oc.ctx.al.forest.parentOf? u with | none => rfl | some pr =>
          obtain ⟨_, _, _, _, _, hChF, _, _, _, _, ep⟩ :=
            (oc.ctx.hal.edges_valid u pr.1 pr.2 ((parentOf?_eq_some_iff oc.ctx.hal.parentOf_nodup).mp hp)).unpack
          have := (findNode?_basic oc.ctx.hf hChF).isInput_eq
          rw [ep.child_notInput, decide_eq_true_eq.mpr hIn] at this; cases this)
      exact hMut.1 (hR.symm ▸ hIn)
    · -- `u ∈ outputs`: `storeAt u = 0`, `rootBounds_extOut`
      have hSt0 : oc.ctx.ap.resolved.storeAt u = 0 := hbM.2 ▸ hv.storeAt_ext_zero bExpr hbM.1 (.inr (.inl (hbM.2.symm ▸ hOut)))
      obtain ⟨j, hj, hgj⟩ := List.getElem_of_mem hOut
      have hjB : j < oc.ctx.outBufs.length := by have := oc.ctx.outBufs_len; omega
      obtain ⟨boxR, hBoxR, hEvR⟩ := oc.ctx.ha.rootBounds_extOut u hOut bExpr hfb
      obtain ⟨boxR', hBoxR', _, hSafe0, _⟩ := oc.ctx.ha.scopeBounds_complete 0 (by unfold LoopNest.size; omega) bExpr hbM.1
      rw [hbM.2, hBoxR, Option.some.injEq] at hBoxR'; subst boxR'
      have hEvLoop := (evalPureBox_agreeOn_scope hSafe0 D.hSimPar.hAg0).trans
        (hEvR oc.ctx.hSan (buildSpecEnv_lookupBuf_out hv oc.ctx.outBufs_len oc.ctx.hRootEnv j u oc.ctx.outBufs[j]
          (by rw [List.getElem?_eq_getElem hj, hgj]) (List.getElem?_eq_getElem hjB)))
      have hEqRaw : rawB = boxR := Option.some.inj (by rw [← hRawB, hSt0, hbM.2]; exact hBoxR)
      subst hEqRaw
      exact ⟨rawB, _, hbM.2 ▸ hRawB, (evalPureBox_agreeOn_foldScope hRawSafe hAgSt).trans hEvLoop⟩
    · -- `u` constant: impossible since `IsMutableRoot`
      exfalso
      have hR : oc.ctx.al.forest.findRoot u = u := findRoot_of_parentOf?_none (by
        cases hp : oc.ctx.al.forest.parentOf? u with | none => rfl | some pr =>
          obtain ⟨ch, _, _, _, _, hChF, _, _, _, _, ep⟩ :=
            (oc.ctx.hal.edges_valid u pr.1 pr.2 ((parentOf?_eq_some_iff oc.ctx.hal.parentOf_nodup).mp hp)).unpack
          have hB := findNode?_basic oc.ctx.hf hChF
          have hEq := Option.some.inj (((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hB.expr_mem, hB.expr_sym_eq⟩).symm.trans hfb')
          have := hB.isConstant_eq; rw [ep.child_notConst, hEq, hcb'] at this; cases this)
      have hN := hMut.2 b' (hR.symm ▸ hfb'); cases h0 : b'.constant <;> simp [h0] at hcb' hN
    · -- `u` internal with `storeAt u ≤ parentOf oc.rRoot`: live in `D.oc.live`!
      rw [hfb, Option.some.injEq] at hfb'; subst b'
      obtain ⟨info, hLv⟩ := Option.isSome_iff_exists.mp (D.hLCPar bExpr hInt (hbM.2.symm ▸ hStAncPar))
      have hLP := D.hSimPar.hLiveProps bExpr info (hbM.2 ▸ hfb) hLv
      have hM := hLP.hMutable (by rw [hLP.hRootSym, hbM.2]; exact hMut.1) (by rw [hLP.hRootSym, hbM.2]; exact hMut.2)
      obtain ⟨allocBox, eAlloc, hAllocB, hEvAlloc, _, _⟩ := hM.allocBox_ok
      rw [hbM.2] at hAllocB
      have hEqRaw : rawB = allocBox := Option.some.inj ((hbM.2 ▸ hRawB).symm.trans hAllocB)
      subst hEqRaw
      exact ⟨rawB, eAlloc, hAllocB, (evalPureBox_agreeOn_foldScope hRawSafe hAgSt).trans hEvAlloc⟩

/-- Evaluate `rawBoundsAt rAnc u` in `D.loopEnvRaw` for `rAnc ≤ parentOf oc.rRoot` when `u` is
    mutable and either `rAnc ≤ storeAt u` (via `eval_rawBounds_at_storeAt`) or `storeAt u ≤ parentOf rRoot`
    with `rRoot ≤ computeAt prod(u)` (via `D.hSimPar` `hCurDom`). -/
theorem DisjCtx.eval_rawBounds_at_anc_le_par {oc : OracleLoopCtx} (D : DisjCtx oc) {w : Nat}
    {idOpt : AllocId} {key : Coord} {hRef : Heap}
    (acc : OuterAccessSpec oc w (D.envRawRoot w) idOpt key hRef)
    {u : Var} {bExpr : BufferExpr} {prod : Func} {rAnc : LoopRef}
    (hfb : oc.ctx.spec.findBuffer? u = some bExpr)
    (hProd : oc.ctx.spec.findProducer? u = some prod)
    (hMut : IsMutableRoot oc.ctx u)
    (hAncPar : oc.ctx.spec.loops.Ancestor rAnc (oc.ctx.spec.loops.parentOf oc.rRoot))
    (hCase : (oc.ctx.spec.loops.Ancestor rAnc (oc.ctx.ap.resolved.storeAt u) ∧ isDeclaredBuf oc.ctx acc.rCur [] u) ∨
      (oc.ctx.spec.loops.Ancestor (oc.ctx.ap.resolved.storeAt u) (oc.ctx.spec.loops.parentOf oc.rRoot) ∧
        oc.ctx.spec.loops.Ancestor oc.rRoot (oc.ctx.ap.resolved.computeAt prod.id))) :
    ∃ rawB eRaw, oc.ctx.fp.rawBoundsAt rAnc u = some rawB ∧
      evalPureBox oc.ctx.opEnv.exprFns D.loopEnvRaw rawB = .ok eRaw := by
  have hv := oc.ctx.ha.resolved_valid
  have hbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
  have hni : bExpr.sym ∉ oc.ctx.spec.inputs := fun hIn => by
    obtain ⟨hfM, o, ho, hoEq⟩ := (findProducer?_some_iff hv.all_out_bufs_nodup).mp hProd
    obtain ⟨_, _, _, hNP⟩ := hv.inputs_valid _ hIn
    exact hNP prod hfM o ho (hoEq.trans hbM.2.symm)
  have hParLt := Nat.lt_trans D.parLt oc.hRootLt
  have hAncLt := LoopNest.Ancestor_lt_size hv.tree_wf hParLt hAncPar
  rcases hCase with ⟨hAncSt, hDecl⟩ | ⟨hStPar, hProdRoot⟩
  · obtain ⟨stBox, eSt, hStB, hEvSt⟩ := D.eval_rawBounds_at_storeAt acc hfb hDecl hMut
    have hStAncC := isDeclaredBuf_storeAt_anc acc.hrLt hDecl
    have hStLt := LoopNest.Ancestor_lt_size hv.tree_wf acc.hrLt hStAncC
    obtain ⟨ancBox, eAnc, hAncB, hEvAnc, _⟩ := rawBounds_to_anc_any oc.ctx.hf hbM.1 hni hStLt hAncSt
      (ancLoopEnvOk_of_anc hStAncC acc.hAncLV) (hbM.2.symm ▸ hStB) hEvSt
    obtain ⟨ancB', _, hAncB', _, _, _, hSafeA, _, _⟩ := oc.ctx.hf.bounds_complete rAnc hAncLt bExpr hbM.1
    rw [hAncB, Option.some.injEq] at hAncB'; subst ancB'
    have hAg : ∀ v, OkVarAtFoldScope oc.ctx.fp rAnc v → D.loopEnvRaw v = acc.envRaw v :=
      fun v hv => (D.envRaw_agree_par acc v (okVarAtFoldScope_mono oc.ctx.ha.spec_eq hAncPar hv)).symm
    exact ⟨ancBox, eAnc, hbM.2 ▸ hAncB, (evalPureBox_agreeOn_foldScope hSafeA hAg).trans hEvAnc⟩
  · have hProdPar : oc.ctx.spec.loops.Ancestor (oc.ctx.spec.loops.parentOf oc.rRoot) (oc.ctx.ap.resolved.computeAt prod.id) :=
      .trans D.parStep hProdRoot
    have hParCur : ∃ curBox eCur, oc.ctx.fp.curBoundsAt (oc.ctx.spec.loops.parentOf oc.rRoot) u = some curBox ∧
        evalPureBox oc.ctx.opEnv.exprFns D.loopEnvRaw curBox = .ok eCur := by
      by_cases hOut : u ∈ oc.ctx.spec.outputs
      · obtain ⟨j, hj, hgj⟩ := List.getElem_of_mem hOut
        have hjB : j < oc.ctx.outBufs.length := by have := oc.ctx.outBufs_len; omega
        obtain ⟨_, hEO⟩ := D.hSimPar.hExtOut j u oc.ctx.outBufs[j]
          (by rw [List.getElem?_eq_getElem hj, hgj]) (List.getElem?_eq_getElem hjB)
        obtain ⟨curBox, eCur, hCB, hEvC, _⟩ := hEO.curDom ⟨prod, hProd, hProdPar⟩
        exact ⟨curBox, eCur, hCB, hEvC⟩
      · have hnc : bExpr.constant.isNone = true := by
          obtain ⟨hfM, o, ho, hoEq⟩ := (findProducer?_some_iff hv.all_out_bufs_nodup).mp hProd
          cases hcb : bExpr.constant with
          | none => rfl
          | some _ => exact absurd (hoEq.trans hbM.2.symm) ((hv.buffers_disjoint_args_lets bExpr hbM.1).2.2 (by simp [hcb]) prod hfM o ho)
        have hInt : IsInternalBuf oc.ctx.spec bExpr := ⟨hbM.1, hni, hbM.2 ▸ hOut, hnc, by simp [hbM.2, hProd]⟩
        obtain ⟨info, hLv⟩ := Option.isSome_iff_exists.mp (D.hLCPar bExpr hInt (hbM.2.symm ▸ hStPar))
        have hLP := D.hSimPar.hLiveProps bExpr info (hbM.2 ▸ hfb) hLv
        obtain ⟨curBox, eCur, hCB, hEvC, _, _⟩ := hLP.hCurDom ⟨prod, hbM.2.symm ▸ hProd, hProdPar⟩
          (by rw [hLP.hRootSym, hbM.2]; exact hMut.1) (by rw [hLP.hRootSym, hbM.2]; exact hMut.2)
        exact ⟨curBox, eCur, hbM.2 ▸ hCB, hEvC⟩
    obtain ⟨curBox, eCur, hCB, hEvC⟩ := hParCur
    obtain ⟨parRaw, eParRaw, hParRaw, hEvParRaw, _⟩ := eval_rawBounds_of_curBounds oc.ctx.hf hbM.1 hni
      (hbM.2.symm ▸ hProd) hParLt hProdPar D.hSimPar.foldIntEnv D.hSimPar.hAncLV (hbM.2.symm ▸ hCB) hEvC
    obtain ⟨ancBox, eAnc, hAncB, hEvAnc, _⟩ := rawBounds_to_anc_any oc.ctx.hf hbM.1 hni hParLt hAncPar
      D.hSimPar.hAncLV hParRaw hEvParRaw
    exact ⟨ancBox, eAnc, hbM.2 ▸ hAncB, hEvAnc⟩

/-- Evaluate `rawBoundsAt oc.rRoot u` cleanly in `D.envRawRoot w` for any mutable declared buffer `u`
    whose producer runs inside `oc.rRoot`. -/
theorem DisjCtx.eval_rawBounds_at_rRoot {oc : OracleLoopCtx} (D : DisjCtx oc) {w : Nat}
    {idOpt : AllocId} {key : Coord} {hRef : Heap}
    (acc : OuterAccessSpec oc w (D.envRawRoot w) idOpt key hRef)
    {u : Var} {bExpr : BufferExpr} {prod : Func}
    (hfb : oc.ctx.spec.findBuffer? u = some bExpr)
    (hProd : oc.ctx.spec.findProducer? u = some prod)
    (hProdRoot : oc.ctx.spec.loops.Ancestor oc.rRoot (oc.ctx.ap.resolved.computeAt prod.id))
    (hDecl : isDeclaredBuf oc.ctx acc.rCur [] u)
    (hMut : IsMutableRoot oc.ctx u) :
    ∃ rawB eRaw, oc.ctx.fp.rawBoundsAt oc.rRoot u = some rawB ∧
      evalPureBox oc.ctx.opEnv.exprFns (D.envRawRoot w) rawB = .ok eRaw := by
  have hv := oc.ctx.ha.resolved_valid
  have hbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
  have hni : bExpr.sym ∉ oc.ctx.spec.inputs := fun hIn => by
    obtain ⟨hfM, o, ho, hoEq⟩ := (findProducer?_some_iff hv.all_out_bufs_nodup).mp hProd
    obtain ⟨_, _, _, hNP⟩ := hv.inputs_valid _ hIn
    exact hNP prod hfM o ho (hoEq.trans hbM.2.symm)
  have hStAncC := isDeclaredBuf_storeAt_anc acc.hrLt hDecl
  by_cases hInRoot : oc.ctx.spec.loops.Ancestor oc.rRoot (oc.ctx.ap.resolved.storeAt u)
  · obtain ⟨stBox, eSt, hStB, hEvSt⟩ := acc.hOwnedRaw u hDecl hInRoot hMut
    have hStLt := LoopNest.Ancestor_lt_size hv.tree_wf acc.hrLt hStAncC
    obtain ⟨rBox, eR, hRB, hEvR, _⟩ := rawBounds_to_anc_any oc.ctx.hf hbM.1 hni hStLt hInRoot
      (ancLoopEnvOk_of_anc hStAncC acc.hAncLV) (hbM.2.symm ▸ hStB) hEvSt
    obtain ⟨rB', _, hRB', _, _, _, hSafeR, _, _⟩ := oc.ctx.hf.bounds_complete oc.rRoot oc.hRootLt bExpr hbM.1
    rw [hRB, Option.some.injEq] at hRB'; subst rB'
    exact ⟨rBox, eR, hbM.2 ▸ hRB,
      (evalPureBox_agreeOn_foldScope hSafeR fun v hv => (acc.hAgRoot v hv).symm).trans hEvR⟩
  · have hStPar : oc.ctx.spec.loops.Ancestor (oc.ctx.ap.resolved.storeAt u) (oc.ctx.spec.loops.parentOf oc.rRoot) := by
      by_cases hLeR : oc.rRoot ≤ oc.ctx.ap.resolved.storeAt u
      · exact False.elim (hInRoot (LoopNest.Ancestor_of_common_desc hv.tree_wf acc.hrLt acc.hAncRoot hStAncC hLeR))
      · exact (LoopNest.Ancestor_parentOf_of_ne (fun h => hInRoot (by rw [h]; exact .refl _))
          (LoopNest.Ancestor_of_common_desc hv.tree_wf acc.hrLt hStAncC acc.hAncRoot (Nat.le_of_not_le hLeR))).2
    by_cases hTiled : ∃ dim, (u, dim) ∈ oc.ctx.ap.resolved.loopCrops oc.rRoot
    · obtain ⟨dim, hDim⟩ := hTiled
      obtain ⟨parRaw, eParRaw, hParRaw, hEvParRaw⟩ :=
        D.eval_rawBounds_at_anc_le_par acc hfb hProd hMut (.refl _) (.inr ⟨hStPar, hProdRoot⟩)
      have hParLt := Nat.lt_trans D.parLt oc.hRootLt
      obtain ⟨parRaw', parCur, hParRaw', hParCur, _, _, hParSafe, _, _⟩ := oc.ctx.hf.bounds_complete _ hParLt bExpr hbM.1
      rw [hbM.2, hParRaw, Option.some.injEq] at hParRaw'; subst parRaw'
      obtain ⟨rawB, curB, hRawB, hCurB, _, _, _, _, _⟩ := oc.ctx.hf.bounds_complete oc.rRoot oc.hRootLt bExpr hbM.1
      obtain ⟨pRawIv, _, hpRawIv, _, hRawEq, _⟩ :=
        (oc.ctx.hf.bounds_rel_parent oc.rRoot oc.hRoot1 oc.hRootLt oc.saRoot oc.sfiRoot oc.hSaRoot oc.hSfiRoot
          bExpr hbM.1 parRaw parCur rawB curB (hbM.2.symm ▸ hParRaw) hParCur hRawB hCurB).tiled_eq dim (hbM.2 ▸ hDim)
      have hEvParAtW : evalPureBox oc.ctx.opEnv.exprFns (D.envRawRoot w) parRaw = .ok eParRaw :=
        (evalPureBox_agreeOn_foldScope hParSafe (D.envRawRoot_agree_par w)).trans hEvParRaw
      obtain ⟨_, _, hScV⟩ := oc.ctx.ha.scopeValid_of_find oc.hRoot1 oc.hRootLt oc.hSaRoot
      have hEvLv : evalPureInt oc.ctx.opEnv.exprFns (D.envRawRoot w) (.var oc.saRoot.loopVar) = .ok (D.iters.getD w 0) := by
        simp [DisjCtx.envRawRoot, evalPureInt, evalPureExpr, evalExpr, Env.set_same, Except.map, bind, Except.bind]
      have hStepSafePar : ExprSafe (OkVarAtFoldScope oc.ctx.fp (oc.ctx.spec.loops.parentOf oc.rRoot)) oc.saRoot.step := by
        have hZ : oc.ctx.ap.spec.loops.Ancestor 0 (oc.ctx.spec.loops.parentOf oc.rRoot) := by
          rw [oc.ctx.ha.spec_eq]; exact loopNest_ancestor_zero hv.tree_wf hParLt
        exact exprSafe_mono (fun _ hv0 => .inl (okVarAtScope_mono hZ (oc.ctx.ha.spec_eq.symm ▸ hv0))) hScV.step_safe
      have hEvStp : evalPureInt oc.ctx.opEnv.exprFns (D.envRawRoot w) oc.saRoot.step = .ok D.step :=
        (evalPureInt_agreeOn_foldScope hStepSafePar (D.envRawRoot_agree_par w)).trans D.hStep
      have hEvMax : evalPureInt oc.ctx.opEnv.exprFns (D.envRawRoot w)
          (.sub (.add (.var oc.saRoot.loopVar) oc.saRoot.step) (.const 1)) = .ok (D.iters.getD w 0 + D.step - 1) := by
        have hAdd := evalPureInt_binOp (op := .add) hScV.step_safe.1 hEvLv hEvStp
        simpa [Expr.sub, Expr.add, evalIntBinOp] using
          evalPureInt_binOp (op := .sub) rfl hAdd (evalPureInt_const_sync oc.ctx.opEnv.exprFns (D.envRawRoot w) 1)
      have hTileSafe : IntervalSafe (fun _ => True)
          ⟨some (.var oc.saRoot.loopVar), some (.sub (.add (.var oc.saRoot.loopVar) oc.saRoot.step) (.const 1))⟩ :=
        ⟨fun _ h => by cases h; exact ⟨rfl, rfl, fun _ _ => trivial⟩,
         fun _ h => by cases h; exact ⟨by simp [Expr.sub, Expr.add, isPureExpr, hScV.step_safe.1],
           by simp [Expr.sub, Expr.add, exprHasNoBufField, hScV.step_safe.2.1], fun _ _ => trivial⟩⟩
      have hEvTile : evalPureInterval oc.ctx.opEnv.exprFns (D.envRawRoot w)
          ⟨some (.var oc.saRoot.loopVar), some (.sub (.add (.var oc.saRoot.loopVar) oc.saRoot.step) (.const 1))⟩ =
          .ok (some (D.iters.getD w 0), some (D.iters.getD w 0 + D.step - 1)) := by
        rw [evalPureInterval_iff]; exact ⟨hEvLv, hEvMax⟩
      obtain ⟨_, hMapPar⟩ := evalPureBox_getElem?_ok hEvParAtW
      have hEvR : ∃ eRaw, evalPureBox oc.ctx.opEnv.exprFns (D.envRawRoot w) rawB = .ok eRaw := by
        rw [hRawEq]; apply evalPureBox_of_getElem?_ok; intro d iv hd
        by_cases hdd : d = dim
        · subst d
          have hDimLt := (List.getElem?_eq_some_iff.mp hpRawIv).1
          rw [List.getElem?_set_self hDimLt, Option.some.injEq] at hd; subst iv
          obtain ⟨oiP, _, hEvP⟩ := hMapPar dim pRawIv hpRawIv
          exact ⟨_, evalPureInterval_intersect hTileSafe hEvP hEvTile⟩
        · rw [List.getElem?_set_ne (Ne.symm hdd)] at hd
          obtain ⟨oiP, _, hEvP⟩ := hMapPar d iv hd
          exact ⟨oiP, hEvP⟩
      obtain ⟨eRaw, hEvRaw⟩ := hEvR
      exact ⟨rawB, eRaw, hbM.2 ▸ hRawB, hEvRaw⟩
    · -- Not tiled at `oc.rRoot`: must be in `loopCropNodes oc.ctx.ap oc.rRoot`!
      have hNotOut : u ∉ oc.ctx.spec.outputs := fun hOut => by
        obtain ⟨hfM, o, ho, hoEq⟩ := (findProducer?_some_iff hv.all_out_bufs_nodup).mp hProd
        obtain ⟨_, dim, hDim⟩ := hv.escaping_tiled oc.rRoot oc.hRoot1 oc.hRootLt prod hfM hProdRoot o ho (.inl (hoEq ▸ hOut))
        exact hTiled ⟨dim, hoEq ▸ hDim⟩
      have hnc : bExpr.constant.isNone = true := by
        obtain ⟨hfM, o, ho, hoEq⟩ := (findProducer?_some_iff hv.all_out_bufs_nodup).mp hProd
        cases hcb : bExpr.constant with
        | none => rfl
        | some _ => exact absurd (hoEq.trans hbM.2.symm) ((hv.buffers_disjoint_args_lets bExpr hbM.1).2.2 (by simp [hcb]) prod hfM o ho)
      obtain ⟨bn, hbnF, hbnV⟩ := oc.ctx.ha.nodes_complete bExpr hbM.1
      have hParLt := Nat.lt_trans D.parLt oc.hRootLt
      have hCompLt := (hv.func_scopes_valid prod ((findProducer?_some_iff hv.all_out_bufs_nodup).mp hProd).1).2.1
      have hBnInCrop : bn ∈ loopCropNodes oc.ctx.ap oc.rRoot := by
        refine List.mem_filter.mpr ⟨((findNode?_eq_some_iff oc.ctx.ha.nodes_nodup).mp hbnF).1, ?_⟩
        have hNotAny : ((oc.ctx.ap.resolved.loopCrops oc.rRoot).any fun p => p.1 == u) = false :=
          List.any_eq_false.mpr fun p hp => by simp only [beq_iff_eq]; exact fun hEq => hTiled ⟨p.2, hEq ▸ hp⟩
        have hncB : bn.isConstant = false := by rw [hbnV.isConstant_eq]; cases h0 : bExpr.constant <;> simp [h0] at hnc ⊢
        simp only [oc.ctx.ha.spec_eq, hbnV.isInput_eq.trans (decide_eq_false hni),
          hbnV.isOutput_eq.trans (decide_eq_false (hbM.2 ▸ hNotOut)), hncB,
          hbnV.storeAt_eq, hbnV.sym_eq, hbM.2,
          (LoopNest.isAncestor_iff_Ancestor hv.tree_wf hParLt).mpr hStPar,
          hProd, (LoopNest.isAncestor_iff_Ancestor hv.tree_wf hCompLt).mpr hProdRoot,
          hNotAny, Bool.not_false, Bool.and_true]
      have hBnSym : bn.sym = u := hbnV.sym_eq.trans hbM.2
      obtain ⟨curBox, eCur, hCB, hEvC⟩ := acc.hRootCrops bn hBnInCrop (fun _ h => by cases h) (hBnSym.symm ▸ hMut)
      obtain ⟨rawB, eRaw, hRB, hEvR, _⟩ := eval_rawBounds_of_curBounds oc.ctx.hf hbM.1 hni
        (hbM.2.symm ▸ hProd) oc.hRootLt hProdRoot (D.foldIntEnv_at_rRoot acc) (D.ancLoopEnvOk_at_rRoot acc)
        (by rw [hbM.2, ← hBnSym]; exact hCB) hEvC
      exact ⟨rawB, eRaw, hbM.2 ▸ hRB, hEvR⟩

/-! ### Section 3: Single-Edge & Chain Bounds Propagation -/

private theorem list_mapM_congr_exc {α β ε : Type} {f g : α → Except ε β} :
    ∀ {xs : List α}, (∀ x ∈ xs, f x = g x) → xs.mapM f = xs.mapM g
  | [], _ => rfl
  | x :: rest, h => by
    rw [List.mapM_cons, List.mapM_cons, h x List.mem_cons_self,
      list_mapM_congr_exc (fun y hy => h y (List.mem_cons_of_mem _ hy))]

/-- Push coordinate containment across an alias edge `(c, p, tr)` at scope `r` using a proved
    `proveBoxSubset (mapChildBoxToParent tr rawC pRank) rawP = true`. -/
theorem edge_in_rawBounds_via_proveSubset {ctx : SimCtx} {r : LoopRef} {env : Env}
    {c p : Var} {tr : AliasTransform} {eF : Coord → Coord}
    {ch pa : BufferNode} {rawC rawP : BoxExpr} {eC eP : List (Option Int × Option Int)}
    (hrLt : r < ctx.spec.loops.size)
    (hAg0 : ∀ v, OkVarAtScope ctx.spec ctx.ap.resolved ctx.ap.sanitizer 0 v → env v = ctx.sanEnv v)
    (hE : EdgeMapRel ctx c p tr eF)
    (hChF : ctx.ap.findNode? c = some ch) (hPaF : ctx.ap.findNode? p = some pa)
    (hRawC : ctx.fp.rawBoundsAt r c = some rawC) (hRawP : ctx.fp.rawBoundsAt r p = some rawP)
    (hEvC : evalPureBox ctx.opEnv.exprFns env rawC = .ok eC)
    (hEvP : evalPureBox ctx.opEnv.exprFns env rawP = .ok eP)
    (hSub : proveBoxSubset (mapChildBoxToParent tr rawC pa.expr.dims.length) rawP = true)
    {coord : Coord} (hc : MathBuf.CoordInOptBox eC coord) :
    MathBuf.CoordInOptBox eP (eF coord) := by
  have hMem := (parentOf?_eq_some_iff ctx.hal.parentOf_nodup).mp hE.1
  obtain ⟨ch', pa', _, _, _, hChF', hPaF', _, _, _, ep⟩ := (ctx.hal.edges_valid c p tr hMem).unpack
  rw [hChF, Option.some.injEq] at hChF'; subst ch'
  rw [hPaF, Option.some.injEq] at hPaF'; subst pa'
  obtain ⟨pa'', offVals, sliceVals, hPaF'', hOffM, hSlM, hFEq⟩ := hE.2
  rw [hPaF, Option.some.injEq] at hPaF''; subst pa''
  have hChB := findNode?_basic ctx.hf hChF
  have hPaB := findNode?_basic ctx.hf hPaF
  obtain ⟨rawC', _, hRawC', _, hRawCLen, _, hRawCSafe, _, _⟩ := ctx.hf.bounds_complete r hrLt ch.expr hChB.expr_mem
  rw [hChB.expr_sym_eq, hRawC, Option.some.injEq] at hRawC'; subst rawC'
  obtain ⟨rawP', _, hRawP', _, _, _, hRawPSafe, _, _⟩ := ctx.hf.bounds_complete r hrLt pa.expr hPaB.expr_mem
  rw [hPaB.expr_sym_eq, hRawP, Option.some.injEq] at hRawP'; subst rawP'
  have hOffEnv := (list_mapM_congr_exc fun e he => evalPureInt_agreeOn_scope (ep.offsets_safe e he) hAg0).trans hOffM
  have hSlEnv : (tr.outputSlice.mapM fun s? => match s? with
      | none => (.ok none : Except EvalError (Option Int))
      | some e => (evalPureInt ctx.opEnv.exprFns env e).map some) = .ok sliceVals :=
    (list_mapM_congr_exc fun s? hs => by
      cases s? with
      | none => rfl
      | some e => dsimp only; rw [evalPureInt_agreeOn_scope (ep.outputSlice_safe _ hs e rfl) hAg0]).trans hSlM
  have hEkV := ep.emitKind_valid
  have hEkMap : match tr.emitKind with
      | .cropOnly _ => pa.expr.dims.length ≤ rawC.length
      | .sliceView sl => sl = tr.outputSlice ∧ sl.length ≤ pa.expr.dims.length ∧ pa.expr.dims.length ≤ rawC.length + sl.countP Option.isSome
      | .transposeView perm _ => ∀ pd < pa.expr.dims.length, ∀ cd, (perm.zipIdx).find? (fun (p?, _) => p? == some pd) = some (some pd, cd) → cd < rawC.length
      | .shiftedMakeBuffer offs _ => offs = tr.offsets ∧ pa.expr.dims.length ≤ rawC.length ∧
          pa.expr.dims.length ≤ tr.offsets.length ∧ ∀ off ∈ tr.offsets, isPureExpr off = true := by
    cases hEt : tr.emitKind with
    | cropOnly _ => simp only [AliasEdgeEmitKindValid, hEt] at hEkV; rw [hRawCLen, hEkV.rank_eq]
    | sliceView _ =>
      simp only [AliasEdgeEmitKindValid, hEt] at hEkV; have := hEkV.rank_add
      exact ⟨hEkV.slices_eq.trans (ep.bwd_outputSlice_eq hEkV.isBackward).symm, hEkV.slices_len_le, by rw [hRawCLen]; omega⟩
    | transposeView perm _ =>
      simp only [AliasEdgeEmitKindValid, hEt] at hEkV; intro _ _ cd hF
      obtain ⟨j, hj, hgj⟩ := List.getElem_of_mem (List.mem_of_find?_eq_some hF)
      have : j < perm.length := by simpa using hj
      rw [List.getElem_zipIdx, Prod.mk.injEq] at hgj
      have := (isBijectivePerm_props hEkV.bijective).1; rw [hRawCLen]; omega
    | shiftedMakeBuffer _ _ =>
      simp only [AliasEdgeEmitKindValid, hEt] at hEkV
      exact ⟨hEkV.offs_eq, by rw [hRawCLen, hEkV.rank_eq], by rw [ep.offsets_len, hEkV.rank_eq], fun off hoff => (ep.offsets_safe off hoff).1⟩
  have hGoOk : ∀ (k ci : Nat) (ss : List (Option Expr)),
      (∀ s? ∈ ss, ∀ e, s? = some e → ∃ v, evalPureInt ctx.opEnv.exprFns env e = .ok v) →
      ci + (k - ss.countP Option.isSome) ≤ rawC.length → ss.length ≤ k →
      ∀ iv ∈ mapChildBoxToParent.go rawC k ss ci, ∃ oi, evalPureInterval ctx.opEnv.exprFns env iv = .ok oi := by
    intro k; induction k with
    | zero => intro _ _ _ _ _ _ h; simp [mapChildBoxToParent.go] at h
    | succ m ih =>
      intro ci ss hSS hCi hLen iv hMemIv
      have hChild : ∀ j < rawC.length, ∃ oi, evalPureInterval ctx.opEnv.exprFns env (rawC.getD j IntervalExpr.all) = .ok oi := fun j hj => by
        obtain ⟨oi, _, hEv⟩ := (evalPureBox_getElem?_ok hEvC).2 j rawC[j] (List.getElem?_eq_getElem hj)
        exact ⟨oi, by simpa [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hj] using hEv⟩
      cases ss with
      | nil =>
        rcases List.mem_cons.mp hMemIv with rfl | h'
        · exact hChild ci (by simp at hCi; omega)
        · exact ih (ci + 1) [] (by simp) (by simp at hCi ⊢; omega) (by simp) iv h'
      | cons s? sr =>
        cases s? with
        | some se =>
          rcases List.mem_cons.mp hMemIv with rfl | h'
          · obtain ⟨v, hv⟩ := hSS _ List.mem_cons_self se rfl
            exact ⟨(some v, some v), by simp [IntervalExpr.point, evalPureInterval, hv, Except.map, bind, Except.bind]⟩
          · exact ih ci sr (fun x hx => hSS x (List.mem_cons_of_mem _ hx)) (by simp at hCi; omega) (by simp at hLen; omega) iv h'
        | none =>
          have := List.countP_le_length (p := Option.isSome) (l := sr)
          rcases List.mem_cons.mp hMemIv with rfl | h'
          · exact hChild ci (by simp at hCi hLen; omega)
          · exact ih (ci + 1) sr (fun x hx => hSS x (List.mem_cons_of_mem _ hx)) (by simp at hCi hLen; omega) (by simp at hLen; omega) iv h'
  obtain ⟨eMapped, hEvMap⟩ : ∃ eMapped, evalPureBox ctx.opEnv.exprFns env (mapChildBoxToParent tr rawC pa.expr.dims.length) = .ok eMapped := by
    cases hEt : tr.emitKind with
    | cropOnly _ | transposeView _ _ =>
      exact evalPureBox_mapChildBoxToParent_ok (fun _ h => by rw [hEt] at h; cases h) (by simpa [hEt] using hEkMap) hEvC hOffEnv
    | shiftedMakeBuffer _ _ =>
      exact evalPureBox_mapChildBoxToParent_ok (fun _ h => by rw [hEt] at h; cases h)
        (by simp only [hEt] at hEkMap ⊢; exact ⟨hEkMap.2.1, hEkMap.1, hEkMap.2.2⟩) hEvC hOffEnv
    | sliceView sl =>
      simp only [hEt] at hEkMap; unfold mapChildBoxToParent; simp only [hEt]
      apply evalPureBox_of_getElem?_ok; intro _ iv hd
      refine hGoOk pa.expr.dims.length 0 sl ?_ (by omega) hEkMap.2.1 iv (List.mem_of_getElem? hd)
      intro _ hs? e he; subst he; obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hs?
      obtain ⟨hLenSE, hAllSE⟩ := mapM_except_eq_ok_iff.mp hSlEnv
      have hkV : k < sliceVals.length := by rw [← hEkMap.1] at hLenSE; omega
      have hIt := hAllSE k (some e) sliceVals[k] (by rw [← hEkMap.1, List.getElem?_eq_getElem hk, hgk]) (List.getElem?_eq_getElem hkV)
      cases hEv : evalPureInt ctx.opEnv.exprFns env e with | error _ => simp [hEv, Except.map] at hIt | ok v => exact ⟨v, rfl⟩
  have hMapSafe : BoxSafe (fun _ => True) (mapChildBoxToParent tr rawC pa.expr.dims.length) :=
    mapChildBoxToParent_safe (boxSafe_true_of_foldScope hRawCSafe)
      (fun off hoff => exprSafe_mono (fun _ _ => trivial) (ep.offsets_safe off hoff))
      (fun s? hs? e he => exprSafe_mono (fun _ _ => trivial) (ep.outputSlice_safe s? hs? e he))
      (by cases hEt : tr.emitKind <;> simp only [hEt] at hEkMap ⊢ <;> exact hEkMap.1)
  rw [hFEq coord]
  exact proveBoxSubset_boxEvalCovers_any hMapSafe (boxSafe_true_of_foldScope hRawPSafe) hSub eMapped eP hEvMap hEvP _
    (mapChildBoxToParent_eval hEvC hEvMap hOffEnv hSlEnv hEkMap hc)

/-- Push coordinate containment across an unpadded forward alias edge `(c, p, tr)` at any scope `rAnc`
    enclosing both `tr.copyFunc` and `prod(p)`, via `input_in_scopeBounds_of_anc`. -/
theorem fwd_edge_in_rawBounds {ctx : SimCtx} {rAnc : LoopRef} {env : Env}
    {c p : Var} {tr : AliasTransform} {eF : Coord → Coord}
    {pExpr : BufferExpr} {prodP : Func}
    {rawC rawP : BoxExpr} {eC eP : List (Option Int × Option Int)}
    (hrAnc : rAnc < ctx.spec.loops.size)
    (hFInt : FoldIntEnv ctx.fp rAnc env)
    (hAncLV : AncLoopEnvOk ctx.spec ctx.fp ctx.opEnv.exprFns rAnc env)
    (hAg0 : ∀ v, OkVarAtScope ctx.spec ctx.ap.resolved ctx.ap.sanitizer 0 v → env v = ctx.sanEnv v)
    (hE : EdgeMapRel ctx c p tr eF)
    (hFwd : tr.isForward = true) (hUnp : tr.isPadded = false)
    (hAncCopy : ctx.spec.loops.Ancestor rAnc (ctx.ap.resolved.computeAt tr.copyFunc))
    (hfpP : ctx.spec.findBuffer? p = some pExpr)
    (hNotInP : pExpr.sym ∉ ctx.spec.inputs) (hNotConstP : pExpr.constant.isNone = true)
    (hProdP : ctx.spec.findProducer? p = some prodP)
    (hAncProdP : ctx.spec.loops.Ancestor rAnc (ctx.ap.resolved.computeAt prodP.id))
    (hRawC : ctx.fp.rawBoundsAt rAnc c = some rawC) (hRawP : ctx.fp.rawBoundsAt rAnc p = some rawP)
    (hEvC : evalPureBox ctx.opEnv.exprFns env rawC = .ok eC)
    (hEvP : evalPureBox ctx.opEnv.exprFns env rawP = .ok eP)
    {coord : Coord} (hc : MathBuf.CoordInOptBox eC coord) :
    MathBuf.CoordInOptBox eP (eF coord) := by
  have hv := ctx.ha.resolved_valid
  have hMem := (parentOf?_eq_some_iff ctx.hal.parentOf_nodup).mp hE.1
  obtain ⟨ch, pa, sf, sinp, o, hChF, hPaF, hSfF, hOuts, hSinpAt, ep⟩ := (ctx.hal.edges_valid c p tr hMem).unpack
  obtain ⟨pa', offVals, sliceVals, hPaF', hOffM, hSlM, hFEq⟩ := hE.2
  rw [hPaF, Option.some.injEq] at hPaF'; subst pa'
  have hSfM := List.mem_of_find?_eq_some hSfF
  have hSfP := ctx.ha.sanFuncs_props sf hSfM
  have hFidEq : sf.orig.id = tr.copyFunc := beq_iff_eq.mp (List.find?_some (p := fun s : SanitizedFunc => s.orig.id == tr.copyFunc) hSfF)
  have hChB := findNode?_basic ctx.hf hChF
  have hPaB := findNode?_basic ctx.hf hPaF
  have hNoSlC : ctx.fp.slideInfoOf ch.expr.sym = none := by
    have hNF := ep.child_noFoldOrSlide; unfold hasAnyFoldOrSlide at hNF
    unfold FoldedPipeline.slideInfoOf; cases h0 : ctx.fp.findBufFold? c with
    | none => simp [hChB.expr_sym_eq, h0]
    | some bf =>
      simp only [h0, Bool.or_eq_false_iff] at hNF
      simp only [hChB.expr_sym_eq, h0, Option.bind_some]
      exact Option.isNone_iff_eq_none.mp (Option.isSome_eq_false_iff.mp hNF.2)
  have hCurEqRawC : ctx.fp.curBoundsAt rAnc c = some rawC := by
    rw [← hChB.expr_sym_eq, fp_curBoundsAt_eq_rawBoundsAt_of_not_slid_anc ctx.hf hrAnc hChB.expr_mem
      (by simp [hNoSlC]), hChB.expr_sym_eq]; exact hRawC
  have hOBR : sf.orig.outputs.mapM (fun o' => ctx.fp.curBoundsAt rAnc o'.buffer) = some [rawC] := by
    simp [hOuts, ep.fwd_out_buf hFwd, hCurEqRawC, bind, Option.bind, pure]
  have hEvRSing : ∀ (k : Nat) (ob : BoxExpr) (eob : List (Option Int × Option Int)),
      ([rawC])[k]? = some ob → ([eC])[k]? = some eob → evalPureBox ctx.opEnv.exprFns env ob = .ok eob := by
    intro k _ _ h1 h2; cases k with | zero => simp at h1 h2; subst_vars; exact hEvC | succ _ => simp at h1
  have hOffEnv := (list_mapM_congr_exc fun e he => evalPureInt_agreeOn_scope (ep.offsets_safe e he) hAg0).trans hOffM
  have hSlEnv : (tr.outputSlice.mapM fun s? => match s? with
      | none => (.ok none : Except EvalError (Option Int))
      | some e => (evalPureInt ctx.opEnv.exprFns env e).map some) = .ok sliceVals :=
    (list_mapM_congr_exc fun s? hs => by
      cases s? with
      | none => rfl
      | some e => dsimp only; rw [evalPureInt_agreeOn_scope (ep.outputSlice_safe _ hs e rfl) hAg0]).trans hSlM
  have hDropC : dropSlicedCoords sinp.outputSlice coord = coord :=
    dropSlicedCoords_of_all_none (ep.fwd_noSlice hFwd) coord
  obtain ⟨copyOp, hKind⟩ := ep.kind_copy
  have hSanP : ∀ iv ∈ sinp.bounds, ∃ e, iv.min = some e ∧ iv.max = some e := fun iv hiv =>
    let ⟨e, h1, h2, _⟩ := (hSfP.copyProps copyOp tr.isPadded hKind).point_bounds sinp (List.mem_of_getElem? hSinpAt) iv hiv; ⟨e, h1, h2⟩
  have hBndMap : (sinp.bounds.map fun iv => iv.min.getD (.const 0)).mapM
      (evalPureInt ctx.opEnv.exprFns (bindOutputCoords env o.dims coord)) =
      .ok (evalEdgeMap tr pa.expr.dims.length offVals sliceVals coord) := by
    rw [list_mapM_map_except]
    refine (list_mapM_congr_exc fun iv hiv => ?_).trans (ep.coord_eq_fwd hFwd ctx.opEnv.exprFns env offVals sliceVals hOffEnv hSlEnv coord)
    obtain ⟨e, hm, _⟩ := hSanP iv hiv; simp [hm]
  have hEvReq : evalPureBox ctx.opEnv.exprFns (bindOutputCoords env o.dims (dropSlicedCoords sinp.outputSlice coord)) sinp.bounds =
      .ok ((evalEdgeMap tr pa.expr.dims.length offVals sliceVals coord).map fun v => (some v, some v)) := by
    rw [hDropC]; exact (pointBox_eval_iff_mapM hSanP).mpr hBndMap
  -- `inputCrop` is implied by `unpaddedInputCropSafe` + `fwd_unconstrainedCrop`!
  have hIdxO : tr.inputIdx < sf.orig.inputs.length := by
    have := (List.getElem?_eq_some_iff.mp hSinpAt).1; have := hSfP.inputs_len; omega
  have hInpP := hSfP.inputProps tr.inputIdx sinp sf.orig.inputs[tr.inputIdx] hSinpAt (List.getElem?_eq_getElem hIdxO)
  obtain ⟨_, _, hDimsNd, _⟩ := hv.funcs_outputs_valid sf.orig hSfP.orig_mem o (by simp [hOuts])
  have hOrigP : ∀ iv ∈ sinp.orig.bounds, ∃ e, iv.min = some e ∧ iv.max = some e :=
    (hv.copy_struct sf.orig hSfP.orig_mem copyOp tr.isPadded hKind).2.1 sinp.orig (hInpP.orig_eq ▸ List.getElem_mem hIdxO)
  have hEvSanBox : evalPureBox ctx.opEnv.exprFns
      (bindOutputCoords ctx.rootEnv o.dims (dropSlicedCoords sinp.orig.outputSlice coord)) sinp.orig.bounds =
      .ok ((evalEdgeMap tr pa.expr.dims.length offVals sliceVals coord).map fun v => (some v, some v)) := by
    rw [← dropSlicedCoords_eq_of_shape (s₁ := sinp.outputSlice) coord (fun d => hInpP.orig_eq ▸ hInpP.outputSlice_isSome d),
      ← evalPureBox_sanBounds_eq ctx.ha ctx.hSan hAg0 hSfM (List.mem_of_getElem? hSinpAt) (by simp [hOuts])]
    exact hEvReq
  have hEvOCSan : evalPureBox ctx.opEnv.exprFns ctx.sanEnv sinp.outputCrop = .ok (List.replicate sinp.outputCrop.length (none, none)) := by
    rw [evalPureBox_eq_ok_iff]; refine ⟨by simp, fun d iv eiv hiv heiv => ?_⟩
    have hU := List.all_eq_true.mp (ep.fwd_unconstrainedCrop hFwd) iv (List.mem_of_getElem? hiv)
    simp only [isUnconstrainedInterval, Bool.and_eq_true, Option.isNone_iff_eq_none] at hU
    simp only [List.getElem?_replicate] at heiv; split at heiv <;> simp_all [evalPureInterval]
    cases hm : iv.min <;> cases hM : iv.max <;> simp_all [bind, Except.bind]
  have hUnpS : edgeInputCropImplied o ((ctx.spec.findBuffer? o.buffer).map (·.dims.length) |>.getD 0) sinp.orig = true := by
    have h := ep.unpadded_inputCrop_safe hUnp; unfold unpaddedInputCropSafe at h; rw [hOuts, ctx.ha.spec_eq] at h; exact h
  obtain ⟨eIC, hEvICOrig, hcIC⟩ := edgeInputCropImplied_sound hUnpS hDimsNd
    (hInpP.orig_eq ▸ hInpP.orig_outputCrop_pure ctx.hSan)
    (by rw [hInpP.orig_eq, ← hInpP.eval_outputCrop ctx.hSan]; exact hEvOCSan)
    (fun d lo? hi? hd => by simp only [List.getElem?_replicate] at hd; split at hd <;> simp_all; rcases hd with ⟨rfl, rfl⟩; simp)
    (pointBox_optMapM_of_mapM (fun iv hiv => let ⟨e, h1, _⟩ := hOrigP iv hiv; ⟨e, h1⟩) ((pointBox_eval_iff_mapM hOrigP).mp hEvSanBox))
  have hEvICEnv : evalPureBox ctx.opEnv.exprFns env sinp.inputCrop = .ok eIC := by
    rw [evalPureBox_agreeOn_scope hInpP.inputCrop_safe hAg0, hInpP.eval_inputCrop ctx.hSan, ← hInpP.orig_eq]; exact hEvICOrig
  have hpM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfpP
  rw [hFEq coord]
  exact input_in_scopeBounds_of_anc ctx.hf hSfM hrAnc (hFidEq ▸ hAncCopy) hFInt hAncLV hOBR rfl hEvRSing
    (j := 0) (by simp [hOuts]) rfl hc (List.mem_of_getElem? hSinpAt) (by rw [ep.fwd_sinp_buf hFwd]; exact hfpP)
    hNotInP hNotConstP (hpM.2.symm ▸ hProdP) hEvReq hEvICEnv (pointBox_coordInOptBox _) hcIC
    rAnc (.refl _) hAncProdP rawP eP (hpM.2.symm ▸ hRawP) hEvP

/-- Helper: every internal buffer `u` on an alias chain from `acc.bufSym` is declared at `acc.rCur`. -/
theorem isDeclaredBuf_of_chain {oc : OracleLoopCtx} {w : Nat} {envRawRoot : Env}
    {idOpt : AllocId} {key : Coord} {hRef : Heap}
    (acc : OuterAccessSpec oc w envRawRoot idOpt key hRef) :
    ∀ {u v : Var} {g : Coord → Coord},
      ChainMapRel oc.ctx u v g → isDeclaredBuf oc.ctx acc.rCur [] u → isDeclaredBuf oc.ctx acc.rCur [] v
  | _, _, _, .refl _, hd => hd
  | u, _, _, .step (p := p) (tr := tr) hE hRest, hd => by
    have hv := oc.ctx.ha.resolved_valid
    have hMem := (parentOf?_eq_some_iff oc.ctx.hal.parentOf_nodup).mp hE.1
    obtain ⟨ch, pa, sfE, sinpE, oE, hChF, hPaF, hSfF, hOutsE, hSinpAtE, ep⟩ := (oc.ctx.hal.edges_valid u p tr hMem).unpack
    have hPaB := findNode?_basic oc.ctx.hf hPaF
    have hfbP : oc.ctx.spec.findBuffer? p = some pa.expr :=
      (findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hPaB.expr_mem, hPaB.expr_sym_eq⟩
    have hdP : isDeclaredBuf oc.ctx acc.rCur [] p := by
      by_cases hIn : p ∈ oc.ctx.spec.inputs
      · exact .inl hIn
      · by_cases hOut : p ∈ oc.ctx.spec.outputs
        · exact .inr (.inl hOut)
        · cases hcb : pa.expr.constant with
          | some _ => exact .inr (.inr (.inl ⟨pa.expr, hfbP, by simp [hcb]⟩))
          | none =>
            have hStAncU := isDeclaredBuf_storeAt_anc acc.hrLt hd
            have hStAncP : oc.ctx.spec.loops.Ancestor (oc.ctx.ap.resolved.storeAt p) acc.rCur := by
              have h1 := ep.storeAt_anc
              rw [(findNode?_basic oc.ctx.hf hChF).storeAt_eq, hPaB.storeAt_eq] at h1
              exact .trans h1 hStAncU
            have hProdP : (oc.ctx.spec.findProducer? pa.expr.sym).isSome = true := by
              have hSfP := oc.ctx.ha.sanFuncs_props sfE (List.mem_of_find?_eq_some hSfF)
              rw [hPaB.expr_sym_eq]
              cases hDir : tr.isForward with
              | true =>
                have hIdxLt : tr.inputIdx < sfE.orig.inputs.length := by
                  have := (List.getElem?_eq_some_iff.mp hSinpAtE).1; have := hSfP.inputs_len; omega
                have hOrigM := (hSfP.inputProps tr.inputIdx sinpE sfE.orig.inputs[tr.inputIdx] hSinpAtE (List.getElem?_eq_getElem hIdxLt)).orig_eq ▸ List.getElem_mem hIdxLt
                obtain ⟨b0, hfb0, _, _, _, _, hSrc⟩ := hv.funcs_inputs_valid sfE.orig hSfP.orig_mem sinpE.orig hOrigM
                rw [ep.fwd_sinp_buf hDir] at hfb0 hSrc
                rw [hfbP, Option.some.injEq] at hfb0; subst b0
                rcases hSrc with hI | hC | ⟨g, hgM, o', ho', hoEq⟩
                · exact absurd hI hIn
                · simp [hcb] at hC
                · rw [(findProducer?_some_iff hv.all_out_bufs_nodup).mpr ⟨hgM, o', ho', hoEq⟩]; rfl
              | false =>
                rw [(findProducer?_some_iff hv.all_out_bufs_nodup).mpr ⟨hSfP.orig_mem, oE, by simp [hOutsE], ep.bwd_out_buf hDir⟩]; rfl
            exact .inr (.inr (.inr ⟨pa.expr, hfbP, ⟨hPaB.expr_mem, hPaB.expr_sym_eq.symm ▸ hIn,
              hPaB.expr_sym_eq.symm ▸ hOut, by simp [hcb], hProdP⟩, hStAncP, fun _ h => by cases h⟩))
    exact isDeclaredBuf_of_chain acc hRest hdP

theorem isDeclaredBuf_of_acc {oc : OracleLoopCtx} {w : Nat} {envRawRoot : Env}
    {idOpt : AllocId} {key : Coord} {hRef : Heap}
    (acc : OuterAccessSpec oc w envRawRoot idOpt key hRef) :
    isDeclaredBuf oc.ctx acc.rCur [] acc.bufSym := by
  cases hW : acc.isWrite with
  | true =>
    obtain ⟨⟨o, hoM, hoEq⟩, _, _⟩ := acc.hWriteProps hW
    exact hoEq ▸ isDeclaredBuf_of_funcOutput acc.hSfMem acc.hComp hoM
  | false =>
    obtain ⟨⟨inp, hInM, hInEq⟩, _⟩ := acc.hReadProps hW
    exact hInEq ▸ isDeclaredBuf_of_funcInput acc.hSfMem acc.hComp hInM

theorem isMutableRoot_of_chain {ctx : SimCtx} :
    ∀ {u v : Var} {g : Coord → Coord}, ChainMapRel ctx u v g → (IsMutableRoot ctx u ↔ IsMutableRoot ctx v)
  | _, _, _, .refl _ => Iff.rfl
  | u, _, _, .step (p := p) (tr := tr) hE hRest => by
    have hR := (ctx.hal.acyclic u p tr ((parentOf?_eq_some_iff ctx.hal.parentOf_nodup).mp hE.1)).2
    have hStep : IsMutableRoot ctx u ↔ IsMutableRoot ctx p := by simp only [IsMutableRoot, hR]
    exact hStep.trans (isMutableRoot_of_chain hRest)

theorem parentOf?_isSome_of_chain {ctx : SimCtx} :
    ∀ {u v : Var} {g : Coord → Coord},
      ChainMapRel ctx u v g → (ctx.al.forest.parentOf? v).isSome = true →
      (ctx.al.forest.parentOf? u).isSome = true
  | _, _, _, .refl _, hv => hv
  | _, _, _, .step hE _, _ => by simp [hE.1]

/-- Helper: any `OuterAccessSpec` whose `bufSym` has `parentOf? bufSym = some _` (or is written)
    has `acc.coord` in `rawBoundsAt (storeAt acc.bufSym) acc.bufSym`. -/
theorem DisjCtx.acc_in_rawBounds_at_storeAt {oc : OracleLoopCtx} (D : DisjCtx oc) {w : Nat}
    {idOpt : AllocId} {key : Coord} {hRef : Heap}
    (acc : OuterAccessSpec oc w (D.envRawRoot w) idOpt key hRef)
    (hMut : IsMutableRoot oc.ctx acc.bufSym)
    (hHasProd : acc.isWrite = true ∨ (oc.ctx.al.forest.parentOf? acc.bufSym).isSome = true ∨
      (acc.bufSym ∉ oc.ctx.spec.inputs ∧ acc.bufExpr.constant.isNone = true ∧ (oc.ctx.spec.findProducer? acc.bufSym).isSome = true)) :
    ∃ rawB eRaw, oc.ctx.fp.rawBoundsAt (oc.ctx.ap.resolved.storeAt acc.bufSym) acc.bufSym = some rawB ∧
      evalPureBox oc.ctx.opEnv.exprFns acc.envRaw rawB = .ok eRaw ∧
      MathBuf.CoordInOptBox eRaw acc.coord := by
  have hv := oc.ctx.ha.resolved_valid
  have hDecl0 := isDeclaredBuf_of_acc acc
  have hStAnc := isDeclaredBuf_storeAt_anc acc.hrLt hDecl0
  have hbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp acc.hFindBuf
  cases hW : acc.isWrite with
  | true =>
    obtain ⟨⟨o, hoM, hoEq⟩, _, ⟨curBox, eCur, hCB, hEvC, hcC⟩⟩ := acc.hWriteProps hW
    have hSfP := oc.ctx.ha.sanFuncs_props acc.sf acc.hSfMem
    have hProd : oc.ctx.spec.findProducer? acc.bufSym = some acc.sf.orig :=
      (findProducer?_some_iff hv.all_out_bufs_nodup).mpr ⟨hSfP.orig_mem, o, hoM, hoEq⟩
    have hni : acc.bufExpr.sym ∉ oc.ctx.spec.inputs := fun hIn => by
      obtain ⟨_, _, _, hNP⟩ := hv.inputs_valid _ hIn
      exact hNP acc.sf.orig hSfP.orig_mem o hoM (hoEq.trans hbM.2.symm)
    obtain ⟨rawR, eRawR, hRawR, hEvRawR, hSubR⟩ := eval_rawBounds_of_curBounds oc.ctx.hf hbM.1 hni
      (hbM.2.symm ▸ hProd) acc.hrLt (acc.hComp ▸ .refl _) acc.hFoldInt acc.hAncLV (hbM.2.symm ▸ hCB) hEvC
    obtain ⟨ancB, eAnc, hAncB, hEvAnc, hSubAnc⟩ := rawBounds_to_anc_any oc.ctx.hf hbM.1 hni acc.hrLt hStAnc
      acc.hAncLV hRawR hEvRawR
    exact ⟨ancB, eAnc, hbM.2 ▸ hAncB, hEvAnc, hSubAnc acc.coord (hSubR acc.coord hcC)⟩
  | false =>
    obtain ⟨hNotIn, hNotConst, prod, hProd⟩ : acc.bufSym ∉ oc.ctx.spec.inputs ∧
        acc.bufExpr.constant.isNone = true ∧ ∃ prod, oc.ctx.spec.findProducer? acc.bufSym = some prod := by
      rcases hHasProd with hT | hPar | ⟨h1, h2, h3⟩
      · rw [hW] at hT; cases hT
      · obtain ⟨⟨p, tr⟩, hParEq⟩ := Option.isSome_iff_exists.mp hPar
        have hMem := (parentOf?_eq_some_iff oc.ctx.hal.parentOf_nodup).mp hParEq
        obtain ⟨ch, _, _, _, _, hChF, _, _, _, _, ep⟩ := (oc.ctx.hal.edges_valid acc.bufSym p tr hMem).unpack
        have hChB := findNode?_basic oc.ctx.hf hChF
        have hEqExpr : ch.expr = acc.bufExpr := Option.some.inj
          (((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hChB.expr_mem, hChB.expr_sym_eq⟩).symm.trans acc.hFindBuf)
        obtain ⟨prod, hProd⟩ := Option.isSome_iff_exists.mp ep.child_hasProducer
        refine ⟨(fun hIn => by have := hChB.isInput_eq; rw [ep.child_notInput, decide_eq_true_eq.mpr hIn] at this; cases this),
          (by have := hChB.isConstant_eq; rw [ep.child_notConst, hEqExpr] at this; cases h0 : acc.bufExpr.constant <;> simp [h0] at this ⊢),
          prod, hProd⟩
      · obtain ⟨prod, hProd⟩ := Option.isSome_iff_exists.mp h3
        exact ⟨h1, h2, prod, hProd⟩
    obtain ⟨rawB, eRaw, hRB, hEvR⟩ := D.eval_rawBounds_at_storeAt acc acc.hFindBuf hDecl0 hMut
    have hStAncP : oc.ctx.spec.loops.Ancestor (oc.ctx.ap.resolved.storeAt acc.bufSym) (oc.ctx.ap.resolved.computeAt prod.id) :=
      hbM.2 ▸ resolved_storeAt_encloses_computeAt hv hbM.1 (hbM.2.symm ▸ hProd)
    exact ⟨rawB, eRaw, hRB, hEvR, (acc.hReadProps hW).2 hMut hNotIn hNotConst prod hProd _ hStAnc hStAncP rawB eRaw hRB hEvR⟩

private theorem DisjCtx.push_chain_to_storeAt_aux {oc : OracleLoopCtx} (D : DisjCtx oc) {w : Nat}
    {idOpt : AllocId} {key : Coord} {hRef : Heap}
    (acc : OuterAccessSpec oc w (D.envRawRoot w) idOpt key hRef) :
    ∀ {v u : Var} {g : Coord → Coord} {cV : Coord},
      ChainMapRel oc.ctx v u g →
      (oc.ctx.al.forest.parentOf? u).isSome = true →
      isDeclaredBuf oc.ctx acc.rCur [] v →
      IsMutableRoot oc.ctx v →
      (∃ rawB eRaw, oc.ctx.fp.rawBoundsAt (oc.ctx.ap.resolved.storeAt v) v = some rawB ∧
        evalPureBox oc.ctx.opEnv.exprFns acc.envRaw rawB = .ok eRaw ∧
        MathBuf.CoordInOptBox eRaw cV) →
      ∃ rawB eRaw, oc.ctx.fp.rawBoundsAt (oc.ctx.ap.resolved.storeAt u) u = some rawB ∧
        evalPureBox oc.ctx.opEnv.exprFns acc.envRaw rawB = .ok eRaw ∧
        MathBuf.CoordInOptBox eRaw (g cV)
  | _, _, _, _, .refl _, _, _, _, hStart => hStart
  | v, u, _, cV, .step (p := p) (tr := tr) (eF := eF) hE hRest, hUPar, hDeclV, hMutV, ⟨rawV, eRawV, hRawV, hEvV, hcV⟩ => by
    have hv := oc.ctx.ha.resolved_valid
    have hMem := (parentOf?_eq_some_iff oc.ctx.hal.parentOf_nodup).mp hE.1
    obtain ⟨ch, pa, _, _, _, hChF, hPaF, _, _, _, ep⟩ := (oc.ctx.hal.edges_valid v p tr hMem).unpack
    have hChB := findNode?_basic oc.ctx.hf hChF
    have hPaB := findNode?_basic oc.ctx.hf hPaF
    have hDeclP := isDeclaredBuf_of_chain acc (.step hE (.refl p)) hDeclV
    have hMutP := (isMutableRoot_of_chain (.step hE (.refl p))).mp hMutV
    have hfbP : oc.ctx.spec.findBuffer? p = some pa.expr :=
      (findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hPaB.expr_mem, hPaB.expr_sym_eq⟩
    obtain ⟨rawP, eRawP, hRawP, hEvP⟩ := D.eval_rawBounds_at_storeAt acc hfbP hDeclP hMutP
    have hStAncV := isDeclaredBuf_storeAt_anc acc.hrLt hDeclV
    have hStVLt := LoopNest.Ancestor_lt_size hv.tree_wf acc.hrLt hStAncV
    have hAncPV : oc.ctx.spec.loops.Ancestor (oc.ctx.ap.resolved.storeAt p) (oc.ctx.ap.resolved.storeAt v) := by
      have := ep.storeAt_anc; rwa [hChB.storeAt_eq, hPaB.storeAt_eq] at this
    have hChNI : ch.expr.sym ∉ oc.ctx.spec.inputs := fun hIn => by
      have := hChB.isInput_eq; rw [ep.child_notInput, decide_eq_true_eq.mpr (hChB.expr_sym_eq ▸ hIn)] at this; cases this
    obtain ⟨rawVAtP, eVAtP, hRawVAtP, hEvVAtP, hSubAtP⟩ := rawBounds_to_anc_any oc.ctx.hf hChB.expr_mem hChNI
      hStVLt hAncPV (ancLoopEnvOk_of_anc hStAncV acc.hAncLV) (hChB.expr_sym_eq.symm ▸ hRawV) hEvV
    have hStPLt := LoopNest.Ancestor_lt_size hv.tree_wf hStVLt hAncPV
    obtain ⟨rb, rn, hfrb, hRnF, _, hrbSym, hRnI, hRnC⟩ := findRoot_has_node_conc oc.ctx (v := p) (by rw [hfbP]; rfl)
    have hRnNI : rn.isInput = false := hRnI.trans (decide_eq_false (hrbSym.symm ▸ hMutP.1))
    have hRnNC : rn.isConstant = false := by
      rw [hRnC]; have := hMutP.2 rb hfrb; cases h1 : rb.constant <;> simp [h1] at this ⊢
    have hPPar : (oc.ctx.al.forest.parentOf? p).isSome = true := parentOf?_isSome_of_chain hRest hUPar
    have hNotGrown : ¬ (tr.isForward = true ∧ tr.isPadded = true ∧ p ∈ oc.ctx.al.forest.wasGrown) := fun ⟨_, _, hG⟩ => by
      obtain ⟨_, _, _, gv⟩ := oc.ctx.hal.grown_valid p hG
      rw [gv.unaliased] at hPPar; cases hPPar
    have hSub := ((ep.mutRootProps rn hRnF hRnNI hRnNC).boundsProps rawVAtP rawP
      (by rw [hPaB.storeAt_eq, ← hChB.expr_sym_eq]; exact hRawVAtP)
      (by rw [hPaB.storeAt_eq]; exact hRawP)).notGrown_sub_orig hNotGrown
    have hcP : MathBuf.CoordInOptBox eRawP (eF cV) :=
      edge_in_rawBounds_via_proveSubset hStPLt acc.hAg0 hE hChF hPaF (hChB.expr_sym_eq ▸ hRawVAtP) hRawP
        hEvVAtP hEvP hSub (hSubAtP cV hcV)
    exact D.push_chain_to_storeAt_aux acc hRest hUPar hDeclP hMutP ⟨rawP, eRawP, hRawP, hEvP, hcP⟩

/-- Push ANY mutable `acc` along `ChainMapRel ctx acc.bufSym u g` (with `parentOf? u ≠ none`)
    to `rawBoundsAt (storeAt u) u`. -/
theorem DisjCtx.push_chain_to_storeAt {oc : OracleLoopCtx} (D : DisjCtx oc) {w : Nat}
    {idOpt : AllocId} {key : Coord} {hRef : Heap}
    (acc : OuterAccessSpec oc w (D.envRawRoot w) idOpt key hRef)
    (hMut : IsMutableRoot oc.ctx acc.bufSym)
    {u : Var} {g : Coord → Coord}
    (hCh : ChainMapRel oc.ctx acc.bufSym u g)
    (hUPar : (oc.ctx.al.forest.parentOf? u).isSome = true) :
    ∃ rawB eRaw, oc.ctx.fp.rawBoundsAt (oc.ctx.ap.resolved.storeAt u) u = some rawB ∧
      evalPureBox oc.ctx.opEnv.exprFns acc.envRaw rawB = .ok eRaw ∧
      MathBuf.CoordInOptBox eRaw (g acc.coord) :=
  D.push_chain_to_storeAt_aux acc hCh hUPar (isDeclaredBuf_of_acc acc) hMut
    (D.acc_in_rawBounds_at_storeAt acc hMut (.inr (.inl (parentOf?_isSome_of_chain hCh hUPar))))

/-- Every edge along a chain has its `copyFunc` and parent producer running inside `oc.rRoot`. -/
inductive ChainEdgesInRoot (oc : OracleLoopCtx) : {u v : Var} → {g : Coord → Coord} → ChainMapRel oc.ctx u v g → Prop where
  | refl (u : Var) : ChainEdgesInRoot oc (.refl u)
  | step {v p u : Var} {tr : AliasTransform} {eF rF : Coord → Coord}
      {hE : EdgeMapRel oc.ctx v p tr eF} {hRest : ChainMapRel oc.ctx p u rF} :
      oc.ctx.spec.loops.Ancestor oc.rRoot (oc.ctx.ap.resolved.computeAt tr.copyFunc) →
      (∃ prodP, oc.ctx.spec.findProducer? p = some prodP ∧
        oc.ctx.spec.loops.Ancestor oc.rRoot (oc.ctx.ap.resolved.computeAt prodP.id)) →
      ChainEdgesInRoot oc hRest →
      ChainEdgesInRoot oc (.step hE hRest)

private theorem DisjCtx.push_chain_to_rRoot_aux {oc : OracleLoopCtx} (D : DisjCtx oc) {w : Nat}
    {idOpt : AllocId} {key : Coord} {hRef : Heap}
    (acc : OuterAccessSpec oc w (D.envRawRoot w) idOpt key hRef) :
    ∀ {v u : Var} {g : Coord → Coord} {hCh : ChainMapRel oc.ctx v u g} {cV : Coord},
      ChainEdgesInRoot oc hCh →
      isDeclaredBuf oc.ctx acc.rCur [] v →
      IsMutableRoot oc.ctx v →
      oc.ctx.spec.loops.Ancestor (oc.ctx.ap.resolved.storeAt u) (oc.ctx.spec.loops.parentOf oc.rRoot) →
      ((oc.ctx.spec.loops.Ancestor oc.rRoot (oc.ctx.ap.resolved.storeAt v) ∧
          ∃ rawB eRaw, oc.ctx.fp.rawBoundsAt (oc.ctx.ap.resolved.storeAt v) v = some rawB ∧
            evalPureBox oc.ctx.opEnv.exprFns acc.envRaw rawB = .ok eRaw ∧
            MathBuf.CoordInOptBox eRaw cV) ∨
        (oc.ctx.spec.loops.Ancestor (oc.ctx.ap.resolved.storeAt v) (oc.ctx.spec.loops.parentOf oc.rRoot) ∧
          ∃ rawB eRaw, oc.ctx.fp.rawBoundsAt oc.rRoot v = some rawB ∧
            evalPureBox oc.ctx.opEnv.exprFns (D.envRawRoot w) rawB = .ok eRaw ∧
            MathBuf.CoordInOptBox eRaw cV)) →
      ∃ rawB eRaw, oc.ctx.fp.rawBoundsAt oc.rRoot u = some rawB ∧
        evalPureBox oc.ctx.opEnv.exprFns (D.envRawRoot w) rawB = .ok eRaw ∧
        MathBuf.CoordInOptBox eRaw (g cV)
  | _, _, _, _, _, .refl u, _, _, hStUPar, hState => by
    have hv := oc.ctx.ha.resolved_valid
    rcases hState with ⟨hInR, _⟩ | ⟨_, hAtR⟩
    · exfalso
      have h1 := LoopNest.Ancestor_le hv.tree_wf (Nat.lt_trans D.parLt oc.hRootLt) hStUPar
      have h2 := LoopNest.Ancestor_le hv.tree_wf (Nat.lt_trans (Nat.lt_of_le_of_lt h1 D.parLt) oc.hRootLt) hInR
      exact Nat.not_lt_of_le (Nat.le_trans h2 h1) D.parLt
    · exact hAtR
  | v, u, _, _, cV, .step (p := p) (tr := tr) (eF := eF) (hE := hE) (hRest := hRest) hCopyR ⟨prodP, hProdP, hProdPR⟩ hRestInR,
      hDeclV, hMutV, hStUPar, hState => by
    have hv := oc.ctx.ha.resolved_valid
    have hMem := (parentOf?_eq_some_iff oc.ctx.hal.parentOf_nodup).mp hE.1
    obtain ⟨ch, pa, sfE, _, _, hChF, hPaF, hSfF, _, _, ep⟩ := (oc.ctx.hal.edges_valid v p tr hMem).unpack
    have hChB := findNode?_basic oc.ctx.hf hChF
    have hPaB := findNode?_basic oc.ctx.hf hPaF
    have hDeclP := isDeclaredBuf_of_chain acc (.step hE (.refl p)) hDeclV
    have hMutP := (isMutableRoot_of_chain (.step hE (.refl p))).mp hMutV
    have hfbP : oc.ctx.spec.findBuffer? p = some pa.expr :=
      (findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hPaB.expr_mem, hPaB.expr_sym_eq⟩
    have hStAncV := isDeclaredBuf_storeAt_anc acc.hrLt hDeclV
    have hStAncP := isDeclaredBuf_storeAt_anc acc.hrLt hDeclP
    have hChNI : ch.expr.sym ∉ oc.ctx.spec.inputs := fun hIn => by
      have := hChB.isInput_eq; rw [ep.child_notInput, decide_eq_true_eq.mpr (hChB.expr_sym_eq ▸ hIn)] at this; cases this
    have hAncPV : oc.ctx.spec.loops.Ancestor (oc.ctx.ap.resolved.storeAt p) (oc.ctx.ap.resolved.storeAt v) := by
      have := ep.storeAt_anc; rwa [hChB.storeAt_eq, hPaB.storeAt_eq] at this
    obtain ⟨rb, rn, hfrb, hRnF, _, hrbSym, hRnI, hRnC⟩ := findRoot_has_node_conc oc.ctx (v := p) (by rw [hfbP]; rfl)
    have hRnNI : rn.isInput = false := hRnI.trans (decide_eq_false (hrbSym.symm ▸ hMutP.1))
    have hRnNC : rn.isConstant = false := by
      rw [hRnC]; have := hMutP.2 rb hfrb; cases h1 : rb.constant <;> simp [h1] at this ⊢
    by_cases hPInR : oc.ctx.spec.loops.Ancestor oc.rRoot (oc.ctx.ap.resolved.storeAt p)
    · have hPPar : (oc.ctx.al.forest.parentOf? p).isSome = true := by
        cases h0 : oc.ctx.al.forest.parentOf? p with
        | some _ => rfl
        | none =>
          exfalso
          have hPEqU : p = u := by cases hRest with | refl _ => rfl | step hE' _ => rw [hE'.1] at h0; cases h0
          subst hPEqU
          have h1 := LoopNest.Ancestor_le hv.tree_wf (Nat.lt_trans D.parLt oc.hRootLt) hStUPar
          have h2 := LoopNest.Ancestor_le hv.tree_wf (Nat.lt_trans (Nat.lt_of_le_of_lt h1 D.parLt) oc.hRootLt) hPInR
          exact Nat.not_lt_of_le (Nat.le_trans h2 h1) D.parLt
      have hVInR : oc.ctx.spec.loops.Ancestor oc.rRoot (oc.ctx.ap.resolved.storeAt v) := .trans hPInR hAncPV
      obtain ⟨rawV, eRawV, hRawV, hEvV, hcV⟩ : ∃ rawB eRaw, oc.ctx.fp.rawBoundsAt (oc.ctx.ap.resolved.storeAt v) v = some rawB ∧
          evalPureBox oc.ctx.opEnv.exprFns acc.envRaw rawB = .ok eRaw ∧ MathBuf.CoordInOptBox eRaw cV := by
        rcases hState with ⟨_, h⟩ | ⟨hVPar, _⟩
        · exact h
        · exfalso
          have h1 := LoopNest.Ancestor_le hv.tree_wf (Nat.lt_trans D.parLt oc.hRootLt) hVPar
          have h2 := LoopNest.Ancestor_le hv.tree_wf (Nat.lt_trans (Nat.lt_of_le_of_lt h1 D.parLt) oc.hRootLt) hVInR
          exact Nat.not_lt_of_le (Nat.le_trans h2 h1) D.parLt
      obtain ⟨rawP, eRawP, hRawP, hEvP⟩ := D.push_chain_to_storeAt_aux acc (.step hE (.refl p)) hPPar hDeclV hMutV ⟨rawV, eRawV, hRawV, hEvV, hcV⟩
      exact D.push_chain_to_rRoot_aux acc hRestInR hDeclP hMutP hStUPar (.inl ⟨hPInR, rawP, eRawP, hRawP, hEvP⟩)
    · have hPPar : oc.ctx.spec.loops.Ancestor (oc.ctx.ap.resolved.storeAt p) (oc.ctx.spec.loops.parentOf oc.rRoot) := by
        by_cases hLeR : oc.rRoot ≤ oc.ctx.ap.resolved.storeAt p
        · exact False.elim (hPInR (LoopNest.Ancestor_of_common_desc hv.tree_wf acc.hrLt acc.hAncRoot hStAncP hLeR))
        · exact (LoopNest.Ancestor_parentOf_of_ne (fun h => hPInR (by rw [h]; exact .refl _))
            (LoopNest.Ancestor_of_common_desc hv.tree_wf acc.hrLt hStAncP acc.hAncRoot (Nat.le_of_not_le hLeR))).2
      obtain ⟨rawVR, eRawVR, hRawVR, hEvVR, hcVR⟩ : ∃ rawB eRaw, oc.ctx.fp.rawBoundsAt oc.rRoot v = some rawB ∧
          evalPureBox oc.ctx.opEnv.exprFns (D.envRawRoot w) rawB = .ok eRaw ∧ MathBuf.CoordInOptBox eRaw cV := by
        rcases hState with ⟨hVInR, rawV, eRawV, hRawV, hEvV, hcV⟩ | ⟨_, hAtR⟩
        · have hStVLt := LoopNest.Ancestor_lt_size hv.tree_wf acc.hrLt hStAncV
          obtain ⟨rB, eR, hRB, hEvR, hSubR⟩ := rawBounds_to_anc_any oc.ctx.hf hChB.expr_mem hChNI
            hStVLt hVInR (ancLoopEnvOk_of_anc hStAncV acc.hAncLV) (hChB.expr_sym_eq.symm ▸ hRawV) hEvV
          obtain ⟨rB', _, hRB', _, _, _, hSafeR, _, _⟩ := oc.ctx.hf.bounds_complete oc.rRoot oc.hRootLt ch.expr hChB.expr_mem
          rw [hRB, Option.some.injEq] at hRB'; subst rB'
          exact ⟨rB, eR, hChB.expr_sym_eq ▸ hRB,
            (evalPureBox_agreeOn_foldScope hSafeR fun x hx => (acc.hAgRoot x hx).symm).trans hEvR, hSubR cV hcV⟩
        · exact hAtR
      obtain ⟨rawPR, eRawPR, hRawPR, hEvPR⟩ := D.eval_rawBounds_at_rRoot acc hfbP hProdP hProdPR hDeclP hMutP
      have hFidEq : sfE.orig.id = tr.copyFunc := beq_iff_eq.mp (List.find?_some (p := fun s : SanitizedFunc => s.orig.id == tr.copyFunc) hSfF)
      have hSub := ((ep.mutRootProps rn hRnF hRnNI hRnNC).parallel_loops_safe oc.rRoot oc.hRoot1
        (oc.ctx.ha.spec_eq.symm ▸ oc.hRootLt) (by rw [oc.ctx.ha.spec_eq, hPaB.storeAt_eq]; exact hPPar)
        (.inr (oc.ctx.ha.spec_eq.symm ▸ hFidEq ▸ hCopyR)) D.hNotSerial).2 rawVR rawPR hRawVR hRawPR
      have hZPar : oc.ctx.ap.spec.loops.Ancestor 0 (oc.ctx.spec.loops.parentOf oc.rRoot) := by
        rw [oc.ctx.ha.spec_eq]; exact loopNest_ancestor_zero hv.tree_wf (Nat.lt_trans D.parLt oc.hRootLt)
      have hAg0Root : ∀ x, OkVarAtScope oc.ctx.spec oc.ctx.ap.resolved oc.ctx.ap.sanitizer 0 x →
          D.envRawRoot w x = oc.ctx.sanEnv x := fun x hx =>
        (D.envRawRoot_agree_par w x (.inl (okVarAtScope_mono hZPar (oc.ctx.ha.spec_eq.symm ▸ hx)))).trans (D.hSimPar.hAg0 x hx)
      have hcPR := edge_in_rawBounds_via_proveSubset oc.hRootLt hAg0Root hE hChF hPaF hRawVR hRawPR hEvVR hEvPR hSub hcVR
      exact D.push_chain_to_rRoot_aux acc hRestInR hDeclP hMutP hStUPar (.inr ⟨hPPar, rawPR, eRawPR, hRawPR, hEvPR, hcPR⟩)

/-- Push `acc` (write or read) along a chain whose edges all run inside `oc.rRoot` to `rawBoundsAt oc.rRoot u`
    (for `storeAt u ≤ parentOf oc.rRoot`, with `rRoot ≤ computeAt prod(u)`). -/
theorem DisjCtx.push_chain_to_rRoot {oc : OracleLoopCtx} (D : DisjCtx oc) {w : Nat}
    {idOpt : AllocId} {key : Coord} {hRef : Heap}
    (acc : OuterAccessSpec oc w (D.envRawRoot w) idOpt key hRef)
    (hMut : IsMutableRoot oc.ctx acc.bufSym)
    {u : Var} {g : Coord → Coord}
    (hCh : ChainMapRel oc.ctx acc.bufSym u g)
    (hInR : ChainEdgesInRoot oc hCh)
    (hStUPar : oc.ctx.spec.loops.Ancestor (oc.ctx.ap.resolved.storeAt u) (oc.ctx.spec.loops.parentOf oc.rRoot))
    (hBaseProd : ∃ prod0, oc.ctx.spec.findProducer? acc.bufSym = some prod0 ∧
      oc.ctx.spec.loops.Ancestor oc.rRoot (oc.ctx.ap.resolved.computeAt prod0.id)) :
    ∃ rawB eRaw, oc.ctx.fp.rawBoundsAt oc.rRoot u = some rawB ∧
      evalPureBox oc.ctx.opEnv.exprFns (D.envRawRoot w) rawB = .ok eRaw ∧
      MathBuf.CoordInOptBox eRaw (g acc.coord) := by
  have hv := oc.ctx.ha.resolved_valid
  have hDecl0 := isDeclaredBuf_of_acc acc
  have hStAnc0 := isDeclaredBuf_storeAt_anc acc.hrLt hDecl0
  obtain ⟨prod0, hProd0, hProd0R⟩ := hBaseProd
  have hbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp acc.hFindBuf
  have hNotIn0 : acc.bufSym ∉ oc.ctx.spec.inputs := fun hIn => by
    obtain ⟨hfM, o, ho, hoEq⟩ := (findProducer?_some_iff hv.all_out_bufs_nodup).mp hProd0
    obtain ⟨_, _, _, hNP⟩ := hv.inputs_valid _ hIn
    exact hNP prod0 hfM o ho hoEq
  have hNotConst0 : acc.bufExpr.constant.isNone = true := by
    obtain ⟨hfM, o, ho, hoEq⟩ := (findProducer?_some_iff hv.all_out_bufs_nodup).mp hProd0
    cases hcb : acc.bufExpr.constant with
    | none => rfl
    | some _ => exact absurd (hoEq.trans hbM.2.symm) ((hv.buffers_disjoint_args_lets acc.bufExpr hbM.1).2.2 (by simp [hcb]) prod0 hfM o ho)
  refine D.push_chain_to_rRoot_aux acc hInR hDecl0 hMut hStUPar ?_
  by_cases h0InR : oc.ctx.spec.loops.Ancestor oc.rRoot (oc.ctx.ap.resolved.storeAt acc.bufSym)
  · exact .inl ⟨h0InR, D.acc_in_rawBounds_at_storeAt acc hMut (.inr (.inr ⟨hNotIn0, hNotConst0, by simp [hProd0]⟩))⟩
  · have h0Par : oc.ctx.spec.loops.Ancestor (oc.ctx.ap.resolved.storeAt acc.bufSym) (oc.ctx.spec.loops.parentOf oc.rRoot) := by
      by_cases hLeR : oc.rRoot ≤ oc.ctx.ap.resolved.storeAt acc.bufSym
      · exact False.elim (h0InR (LoopNest.Ancestor_of_common_desc hv.tree_wf acc.hrLt acc.hAncRoot hStAnc0 hLeR))
      · exact (LoopNest.Ancestor_parentOf_of_ne (fun h => h0InR (by rw [h]; exact .refl _))
          (LoopNest.Ancestor_of_common_desc hv.tree_wf acc.hrLt hStAnc0 acc.hAncRoot (Nat.le_of_not_le hLeR))).2
    right; refine ⟨h0Par, ?_⟩
    cases hW : acc.isWrite with
    | true =>
      obtain ⟨curBoxR, eCurR, hCBR, hEvCR, hcR⟩ := D.cur_to_cur_at_rRoot acc hW
      obtain ⟨rawB, eRaw, hRB, hEvR, hSubR⟩ := eval_rawBounds_of_curBounds oc.ctx.hf hbM.1 (hbM.2 ▸ hNotIn0)
        (hbM.2.symm ▸ hProd0) oc.hRootLt hProd0R (D.foldIntEnv_at_rRoot acc) (D.ancLoopEnvOk_at_rRoot acc)
        (hbM.2.symm ▸ hCBR) hEvCR
      exact ⟨rawB, eRaw, hbM.2 ▸ hRB, hEvR, hSubR acc.coord hcR⟩
    | false =>
      obtain ⟨rawB, eRaw, hRB, hEvR⟩ := D.eval_rawBounds_at_rRoot acc acc.hFindBuf hProd0 hProd0R hDecl0 hMut
      obtain ⟨rB', _, hRB', _, _, _, hSafeR, _, _⟩ := oc.ctx.hf.bounds_complete oc.rRoot oc.hRootLt acc.bufExpr hbM.1
      rw [hbM.2, hRB, Option.some.injEq] at hRB'; subst rB'
      have hEvAcc : evalPureBox oc.ctx.opEnv.exprFns acc.envRaw rawB = .ok eRaw :=
        (evalPureBox_agreeOn_foldScope hSafeR acc.hAgRoot).trans hEvR
      exact ⟨rawB, eRaw, hRB, hEvR, (acc.hReadProps hW).2 hMut hNotIn0 hNotConst0 prod0 hProd0 oc.rRoot acc.hAncRoot hProd0R rawB eRaw hRB hEvAcc⟩

/-- Every edge along an all-forward unpadded chain whose copy funcs and parent producers run inside `oc.rRoot`. -/
inductive ChainAllFwdUnpInRoot (oc : OracleLoopCtx) : {u v : Var} → {g : Coord → Coord} → ChainMapRel oc.ctx u v g → Prop where
  | refl (u : Var) : ChainAllFwdUnpInRoot oc (.refl u)
  | step {v p u : Var} {tr : AliasTransform} {eF rF : Coord → Coord}
      {hE : EdgeMapRel oc.ctx v p tr eF} {hRest : ChainMapRel oc.ctx p u rF} :
      tr.isForward = true → tr.isPadded = false →
      oc.ctx.spec.loops.Ancestor oc.rRoot (oc.ctx.ap.resolved.computeAt tr.copyFunc) →
      (∃ prodP, oc.ctx.spec.findProducer? p = some prodP ∧
        oc.ctx.spec.loops.Ancestor oc.rRoot (oc.ctx.ap.resolved.computeAt prodP.id)) →
      ChainAllFwdUnpInRoot oc hRest →
      ChainAllFwdUnpInRoot oc (.step hE hRest)

/-- Push a read `acc` along an all-forward unpadded chain to `rawBoundsAt rAnc u` at `D.loopEnvRaw`
    for any `rAnc ≤ parentOf oc.rRoot`. -/
theorem DisjCtx.push_fwd_chain_to_anc_le_par {oc : OracleLoopCtx} (D : DisjCtx oc) {w : Nat}
    {idOpt : AllocId} {key : Coord} {hRef : Heap}
    (acc : OuterAccessSpec oc w (D.envRawRoot w) idOpt key hRef)
    {rAnc : LoopRef} (hAncPar : oc.ctx.spec.loops.Ancestor rAnc (oc.ctx.spec.loops.parentOf oc.rRoot)) :
    ∀ {v u : Var} {g : Coord → Coord} {hCh : ChainMapRel oc.ctx v u g} {cV : Coord},
      ChainAllFwdUnpInRoot oc hCh →
      isDeclaredBuf oc.ctx acc.rCur [] v →
      IsMutableRoot oc.ctx v →
      (∃ rawB eRaw, oc.ctx.fp.rawBoundsAt rAnc v = some rawB ∧
        evalPureBox oc.ctx.opEnv.exprFns D.loopEnvRaw rawB = .ok eRaw ∧
        MathBuf.CoordInOptBox eRaw cV) →
      ∃ rawB eRaw, oc.ctx.fp.rawBoundsAt rAnc u = some rawB ∧
        evalPureBox oc.ctx.opEnv.exprFns D.loopEnvRaw rawB = .ok eRaw ∧
        MathBuf.CoordInOptBox eRaw (g cV)
  | _, _, _, _, _, .refl _, _, _, hStart => hStart
  | v, u, _, _, cV, .step (p := p) (tr := tr) (eF := eF) (hE := hE) (hRest := hRest) hFwd hUnp hCopyR ⟨prodP, hProdP, hProdPR⟩ hRestF,
      hDeclV, hMutV, ⟨rawV, eRawV, hRawV, hEvV, hcV⟩ => by
    have hv := oc.ctx.ha.resolved_valid
    have hMem := (parentOf?_eq_some_iff oc.ctx.hal.parentOf_nodup).mp hE.1
    obtain ⟨_, pa, _, _, _, _, hPaF, _, _, _, _⟩ := (oc.ctx.hal.edges_valid v p tr hMem).unpack
    have hPaB := findNode?_basic oc.ctx.hf hPaF
    have hDeclP := isDeclaredBuf_of_chain acc (.step hE (.refl p)) hDeclV
    have hMutP := (isMutableRoot_of_chain (.step hE (.refl p))).mp hMutV
    have hfbP : oc.ctx.spec.findBuffer? p = some pa.expr :=
      (findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hPaB.expr_mem, hPaB.expr_sym_eq⟩
    have hParLt := Nat.lt_trans D.parLt oc.hRootLt
    have hAncLt := LoopNest.Ancestor_lt_size hv.tree_wf hParLt hAncPar
    have hStAncP := isDeclaredBuf_storeAt_anc acc.hrLt hDeclP
    have hCaseP : (oc.ctx.spec.loops.Ancestor rAnc (oc.ctx.ap.resolved.storeAt p) ∧ isDeclaredBuf oc.ctx acc.rCur [] p) ∨
        (oc.ctx.spec.loops.Ancestor (oc.ctx.ap.resolved.storeAt p) (oc.ctx.spec.loops.parentOf oc.rRoot) ∧
          oc.ctx.spec.loops.Ancestor oc.rRoot (oc.ctx.ap.resolved.computeAt prodP.id)) := by
      have hAncRoot : oc.ctx.spec.loops.Ancestor rAnc acc.rCur := .trans (.trans hAncPar D.parStep) acc.hAncRoot
      by_cases hLe : rAnc ≤ oc.ctx.ap.resolved.storeAt p
      · exact .inl ⟨LoopNest.Ancestor_of_common_desc hv.tree_wf acc.hrLt hAncRoot hStAncP hLe, hDeclP⟩
      · exact .inr ⟨.trans (LoopNest.Ancestor_of_common_desc hv.tree_wf acc.hrLt hStAncP hAncRoot (Nat.le_of_not_le hLe)) hAncPar, hProdPR⟩
    obtain ⟨rawP, eRawP, hRawP, hEvP⟩ := D.eval_rawBounds_at_anc_le_par acc hfbP hProdP hMutP hAncPar hCaseP
    have hniP : pa.expr.sym ∉ oc.ctx.spec.inputs := fun hIn => by
      obtain ⟨hfM, o, ho, hoEq⟩ := (findProducer?_some_iff hv.all_out_bufs_nodup).mp hProdP
      obtain ⟨_, _, _, hNP⟩ := hv.inputs_valid _ hIn
      exact hNP prodP hfM o ho (hoEq.trans hPaB.expr_sym_eq.symm)
    have hncP : pa.expr.constant.isNone = true := by
      obtain ⟨hfM, o, ho, hoEq⟩ := (findProducer?_some_iff hv.all_out_bufs_nodup).mp hProdP
      cases hcb : pa.expr.constant with
      | none => rfl
      | some _ => exact absurd (hoEq.trans hPaB.expr_sym_eq.symm) ((hv.buffers_disjoint_args_lets pa.expr hPaB.expr_mem).2.2 (by simp [hcb]) prodP hfM o ho)
    have hAncR : oc.ctx.spec.loops.Ancestor rAnc oc.rRoot := .trans hAncPar D.parStep
    have hcP := fwd_edge_in_rawBounds hAncLt (foldIntEnv_of_anc oc.ctx.ha.spec_eq hAncPar D.hSimPar.foldIntEnv)
      (ancLoopEnvOk_of_anc hAncPar D.hSimPar.hAncLV) D.hSimPar.hAg0 hE hFwd hUnp
      (.trans hAncR hCopyR) hfbP hniP hncP hProdP (.trans hAncR hProdPR) hRawV hRawP hEvV hEvP hcV
    exact D.push_fwd_chain_to_anc_le_par acc hAncPar hRestF hDeclP hMutP ⟨rawP, eRawP, hRawP, hEvP, hcP⟩

end Slinky.Builder
