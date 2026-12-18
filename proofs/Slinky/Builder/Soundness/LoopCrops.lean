/-
EnterLoopInv, loopCrops, and emitLoopCrops soundness and completeness.
-/

module

public import Slinky.Builder.Soundness.CopyEdgeHelpers
public import Slinky.Builder.Soundness.ScopeDone

@[expose] public section

namespace Slinky.Builder

/-! #### Section 5c: Loop Entry (`loopCrops` + `emitLoopCrops`) & `makeLoop` Soundness/Completeness -/

private theorem CompleteCtx.mono_args {ctx : SimCtx} (cctx : CompleteCtx ctx) :
    (∀ b' ∈ ctx.spec.buffers, b'.constant.isNone = true →
      ∀ bx, getBoxAssoc ctx.ap.rootBounds b'.sym = some bx → BoxDimSub ctx.opEnv.exprFns ctx.sanEnv bx (cctx.reqBox b'.sym)) ∧
    (∀ a, 1 ≤ a → a < ctx.spec.loops.size → ∀ node, ctx.spec.loops.get? a = some node →
      ∃ s : Int, evalPureInt ctx.opEnv.exprFns ctx.rootEnv node.step = .ok s) :=
  ⟨(analyze_mono_reqBox ctx.ha.resolved_valid cctx.hRun ctx.hSan (fun v hvOut => by
    obtain ⟨j, hj, hgj⟩ := List.getElem_of_mem hvOut; have hjB : j < ctx.outBufs.length := by have := ctx.outBufs_len; omega
    exact ⟨ctx.outBufs[j], buildSpecEnv_lookupBuf_out ctx.ha.resolved_valid ctx.outBufs_len ctx.hRootEnv j v _
      (by rw [List.getElem?_eq_getElem hj, hgj]) (List.getElem?_eq_getElem hjB)⟩) cctx.hReq).1,
   fun a ha1 _ node hget => by rw [loopNest_get?_eq ha1] at hget; obtain ⟨⟨s, hs, _⟩, _⟩ := cctx.hLoopsPure node (List.mem_of_getElem? hget); exact ⟨s, hs⟩⟩

/-- In `CompleteCtx`, evaluate Stage 3a `curBoundsAt r b.sym` cleanly under `env` matching `sanEnv` on scope 0 with `FoldIntEnv`. -/
theorem CompleteCtx.evalCurBounds_ok_env {ctx : SimCtx} (cctx : CompleteCtx ctx) {r : LoopRef} {env : Env}
    (hr : r < ctx.spec.loops.size) (hAg0 : ∀ v, OkVarAtScope ctx.spec ctx.ap.resolved ctx.ap.sanitizer 0 v → env v = ctx.sanEnv v)
    (hFI : FoldIntEnv ctx.fp r env) {b : BufferExpr} (hb : b ∈ ctx.spec.buffers) (hnc : b.constant.isNone = true)
    {box : BoxExpr} (hbox : ctx.fp.curBoundsAt r b.sym = some box) :
    ∃ eBox, evalPureBox ctx.opEnv.exprFns env box = .ok eBox := by
  obtain ⟨hRSub, hSteps⟩ := cctx.mono_args
  have hSub := ((slideAndFold_mono_reqBox ctx.ha ctx.hSan hRSub cctx.hReq hSteps cctx.hSlide).1 r hr env hAg0 hFI b hb hnc).2 box hbox
  apply evalPureBox_of_getElem?_ok; intro d iv hd
  obtain ⟨_, box', _, hbox', _, _, _⟩ := ctx.hf.bounds_complete r hr b hb; rw [hbox, Option.some.injEq] at hbox'; subst box'
  have hdLt : d < (cctx.reqBox b.sym).length := by have := (List.getElem?_eq_some_iff.mp hd).1; have := cctx.hReq.ranks b hb; omega
  obtain ⟨oi, hEv, _⟩ := hSub.2 d iv (cctx.reqBox b.sym)[d] hd (List.getElem?_eq_getElem hdLt); exact ⟨oi, hEv⟩

/-- In `CompleteCtx`, evaluate Stage 3a `sfi.loopBounds` cleanly under `parEnv` at `parentOf r`. -/
theorem CompleteCtx.evalLoopBounds_ok {ctx : SimCtx} (cctx : CompleteCtx ctx)
    {r : LoopRef} {parEnv : Env} {parLive : LiveMap} {done : DonePred} {st : RuntimeState}
    (hr1 : 1 ≤ r) (hrLt : r < ctx.spec.loops.size) {sfi : ScopeFoldInfo} (hFind : ctx.fp.findScopeFold? r = some sfi)
    (hInvPar : SimInv ctx (ctx.spec.loops.parentOf r) parEnv parLive done st) :
    ∃ lo hi, evalPureInterval ctx.opEnv.exprFns parEnv sfi.loopBounds = .ok (some lo, some hi) :=
  (slideAndFold_mono_reqBox ctx.ha ctx.hSan cctx.mono_args.1 cctx.hReq cctx.mono_args.2 cctx.hSlide).2 r hr1 hrLt sfi hFind parEnv hInvPar.hAg0 hInvPar.foldIntEnv

/-- Evaluate the loop tile interval `[loopVar, loopVar + step - 1]` cleanly. -/
theorem evalTileInterval_ok {fnEnv : PureExprEnv} {td : TaskId → Bool} {env : Env} {st : RuntimeState}
    {lv : Var} {stepE : Expr} {i step : Int} (hpStep : isPureExpr stepE = true)
    (hLV : env lv = some (.int i)) (hStep : evalPureInt fnEnv env stepE = .ok step) :
    let tile : IntervalExpr := ⟨some (.var lv), some (.sub (.add (.var lv) stepE) (.const 1))⟩
    (∀ defIv, evalIntervalExprWithDefault fnEnv td env st tile defIv = .ok (⟨i, i + step - 1⟩, st)) ∧
    evalPureInterval fnEnv env tile = .ok (some i, some (i + step - 1)) := by
  have hLv : evalPureInt fnEnv env (.var lv) = .ok i := by simp [evalPureInt, evalPureExpr, evalExpr, hLV, Except.map, bind, Except.bind]
  have hSub : evalPureInt fnEnv env (.sub (.add (.var lv) stepE) (.const 1)) = .ok (i + step - 1) := by
    simpa [Expr.sub, evalIntBinOp] using evalPureInt_binOp (op := .sub) rfl
      (by simpa [Expr.add, evalIntBinOp] using evalPureInt_binOp (op := .add) hpStep hLv hStep)
      (show evalPureInt fnEnv env (.const 1) = .ok 1 by simp [evalPureInt, evalPureExpr, evalExpr, Except.map, bind, Except.bind])
  have hEvLo := (evalIntExpr_ok_iff_evalPureInt_ok (td := td) (st := st) rfl).mpr ⟨hLv, rfl⟩
  have hEvHi := (evalIntExpr_ok_iff_evalPureInt_ok (td := td) (st := st) (by simp [Expr.sub, Expr.add, isPureExpr, hpStep])).mpr ⟨hSub, rfl⟩
  exact ⟨fun _ => by simp [evalIntervalExprWithDefault, evalOptIntExpr, hEvLo, hEvHi, bind, Except.bind],
         by simp [evalPureInterval, hLv, hSub, bind, Except.bind, Except.map]⟩

private theorem evalPureBox_replace_dim {fnEnv : PureExprEnv} {env : Env} {box₁ box₂ : BoxExpr}
    {eBox₁ : List (Option Int × Option Int)} {dim : Nat} {iv₂ : IntervalExpr} {eiv₂ : Option Int × Option Int}
    (hEv₁ : evalPureBox fnEnv env box₁ = .ok eBox₁) (hLen : box₂.length = box₁.length)
    (hAt : box₂[dim]? = some iv₂) (hEvAt : evalPureInterval fnEnv env iv₂ = .ok eiv₂)
    (hOther : ∀ k ≠ dim, ∀ iv, box₂[k]? = some iv → box₁[k]? = some iv) :
    evalPureBox fnEnv env box₂ = .ok (eBox₁.set dim eiv₂) := by
  obtain ⟨hLenE, hEvD⟩ := evalPureBox_eq_ok_iff.mp hEv₁
  refine evalPureBox_eq_ok_iff.mpr ⟨by simp [hLenE, hLen], fun k iv eiv hk hev => ?_⟩
  by_cases hkd : k = dim
  · subst k; rw [hAt] at hk; rw [List.getElem?_set_self (by have := (List.getElem?_eq_some_iff.mp hAt).1; omega)] at hev
    peel_monad at hk hev; subst iv eiv; exact hEvAt
  · rw [List.getElem?_set_ne (Ne.symm hkd)] at hev; exact hEvD k iv eiv (hOther k hkd iv hk) hev

private theorem evalPureInterval_bounded {fnEnv : PureExprEnv} {env : Env} {iv : IntervalExpr} {oi : Option Int × Option Int}
    (hBnd : isBoundedInterval iv = true) (hEv : evalPureInterval fnEnv env iv = .ok oi) : ∃ lo hi, oi = (some lo, some hi) := by
  rcases iv with ⟨_ | _, _ | _⟩ <;> try (simp [isBoundedInterval] at hBnd; done)
  rcases oi with ⟨_ | lo, _ | hi⟩ <;> [simp [evalPureInterval_iff, OptEndpointEval] at hEv; simp [evalPureInterval_iff, OptEndpointEval] at hEv; simp [evalPureInterval_iff, OptEndpointEval] at hEv; exact ⟨lo, hi, rfl⟩]

/-- `evalPureBox` on `parBox.set dim (IntervalExpr.intersect piv tile)` and its coordinate characterization. -/
theorem evalPureBox_set_intersect {fnEnv : PureExprEnv} {env : Env} {parBox : BoxExpr}
    {eParBox : List (Option Int × Option Int)} {dim : Nat} {piv tile : IntervalExpr} {pLo pHi lo hi : Int}
    (hEvPar : evalPureBox fnEnv env parBox = .ok eParBox) (hPiv : parBox[dim]? = some piv)
    (hEvPiv : eParBox[dim]? = some (some pLo, some pHi)) (hTileSafe : IntervalSafe (fun _ => True) tile)
    (hEvTile : evalPureInterval fnEnv env tile = .ok (some lo, some hi)) :
    let eCurBox := eParBox.set dim (some (max pLo lo), some (min pHi hi))
    evalPureBox fnEnv env (parBox.set dim (IntervalExpr.intersect piv tile)) = .ok eCurBox ∧
    ∀ c : Coord, MathBuf.CoordInOptBox eCurBox c ↔ MathBuf.CoordInOptBox eParBox c ∧ lo ≤ c.getD dim 0 ∧ c.getD dim 0 ≤ hi := by
  obtain ⟨hLenE, hEvD⟩ := evalPureBox_eq_ok_iff.mp hEvPar
  have hdimLtP : dim < parBox.length := (List.getElem?_eq_some_iff.mp hPiv).1
  have hEvInt : evalPureInterval fnEnv env (IntervalExpr.intersect piv tile) = .ok (some (max pLo lo), some (min pHi hi)) := by
    simpa [optIntervalIntersect] using evalPureInterval_intersect hTileSafe (hEvD dim piv _ hPiv hEvPiv) hEvTile
  refine ⟨evalPureBox_replace_dim hEvPar (List.length_set ..) (List.getElem?_set_self hdimLtP) hEvInt
      (fun k hkd iv hk => by simpa [List.getElem?_set_ne (Ne.symm hkd)] using hk),
    fun c => ⟨fun hc => ?_, fun ⟨hc, hLo, hHi⟩ d lo? hi? hd => ?_⟩⟩
  · have hAt := hc dim _ _ (List.getElem?_set_self (by omega)); have := hAt.1 _ rfl; have := hAt.2 _ rfl
    refine ⟨fun d lo? hi? hd => ?_, by omega, by omega⟩
    by_cases hdd : d = dim
    · subst d; rw [hEvPiv] at hd; peel_monad at hd; rcases hd with ⟨rfl, rfl⟩; exact ⟨fun _ h => by cases h; omega, fun _ h => by cases h; omega⟩
    · exact hc d lo? hi? (by rwa [List.getElem?_set_ne (Ne.symm hdd)])
  · by_cases hdd : d = dim
    · subst d; rw [List.getElem?_set_self (by omega)] at hd; peel_monad at hd; rcases hd with ⟨rfl, rfl⟩
      have hOld := hc dim _ _ hEvPiv; have := hOld.1 pLo rfl; have := hOld.2 pHi rfl
      exact ⟨fun _ h => by cases h; omega, fun _ h => by cases h; omega⟩
    · rw [List.getElem?_set_ne (Ne.symm hdd)] at hd; exact hc d lo? hi? hd

/-- Any Stage 3b `sharedSym` is strictly above `ap.nextVarId`. -/
theorem sharedSym_ge_ap_nextVarId {ctx : SimCtx} {v shSym : Var} (hSh : ctx.al.forest.sharedSym? v = some shSym) :
    ctx.ap.nextVarId ≤ shSym.id := by
  obtain ⟨p, hpF, hpEq⟩ := Option.map_eq_some_iff.mp hSh
  exact Nat.le_trans ctx.hf.nextVarId_ge (ctx.hal.fresh_syms_range shSym (List.mem_append_left _ (List.mem_map.mpr ⟨p, List.mem_of_find?_eq_some hpF, hpEq⟩))).1

/-- Any live internal buffer's alias root has a `BufferExpr` in `ctx.spec.buffers`. -/
theorem liveRoot_findBuffer?_isSome {ctx : SimCtx} {live : LiveMap} {env : Env} {st : RuntimeState}
    {b : BufferExpr} {info : LiveBufInfo} (hRoot : LiveRootValid ctx live env st b info) :
    (ctx.spec.findBuffer? info.rootSym).isSome = true := by
  cases hRoot with
  | internal _ _ _ h | constBuf _ _ h => simp [h.findBuffer]
  | extOut _ _ h => obtain ⟨_, hf, _⟩ := ctx.ha.resolved_valid.outputs_valid _ (List.mem_of_getElem? h.output_at); simp [hf]
  | extIn _ _ h => obtain ⟨_, hf, _⟩ := ctx.ha.resolved_valid.inputs_valid _ (List.mem_of_getElem? h.input_at); simp [hf]

/-- Intermediate simulation invariant during entry into loop `r ≥ 1` (`par := parentOf r`),
    after binding `sa.loopVar ↦ iterVal` (`stepVal > 0`) and cropping `cropped`. -/
structure EnterLoopInv (ctx : SimCtx) (r : LoopRef) (iterVal stepVal : Int) (parEnv env : Env)
    (parLive live : LiveMap) (done : DonePred) (st : RuntimeState) (cropped : List Var) : Prop where
  hr1 : 1 ≤ r
  hrLt : r < ctx.spec.loops.size
  hInvPar : SimInv ctx (ctx.spec.loops.parentOf r) parEnv parLive done st
  hLCPar : LiveComplete ctx (ctx.spec.loops.parentOf r) parLive
  hAgR : ∀ v, OkVarAtFoldScope ctx.fp r v → v ≠ ctx.ap.resolved.loopVar r → env v = parEnv v
  hAgFoldFresh : ∀ v : Var, ctx.ap.nextVarId ≤ v.id → v.id < ctx.fp.nextVarId → env v = parEnv v
  hLV : env (ctx.ap.resolved.loopVar r) = some (.int iterVal)
  hStep : ∀ sa, ctx.ap.findScope? r = some sa → evalPureInt ctx.opEnv.exprFns env sa.step = .ok stepVal ∧ 0 < stepVal
  hLB : ∀ sfi, ctx.fp.findScopeFold? r = some sfi →
    ∃ lbLo lbHi, evalPureInterval ctx.opEnv.exprFns env sfi.loopBounds = .ok (some lbLo, some lbHi) ∧
      ∀ mv, sfi.origMinVar? = some mv → env mv = some (.int lbLo)
  hHoist : ∀ p ∈ ctx.ap.hoistedScalars, ∃ val : Int, evalPureInt ctx.opEnv.exprFns ctx.sanEnv p.2 = .ok val ∧ env p.1 = some (.int val)
  hExtIn : ∀ (i : Nat) (v : Var) (ib : BufferVal), ctx.spec.inputs[i]? = some v → ctx.inBufs[i]? = some ib → env.lookupBuf v = some ib
  hConst : ∀ b ∈ ctx.spec.buffers, ∀ cb, b.constant = some cb → env.lookupBuf b.sym = some (BufferVal.ofConst cb)
  hExtOutClones : ∀ (k : Nat) (v : Var) (ob0 : BufferVal), ctx.spec.outputs[k]? = some v → ctx.outBufs[k]? = some ob0 →
    ctx.al.forest.parentOf.any (fun (_, p, _) => p == v) = true → env.lookupBuf ⟨ctx.al.nextVarId + 3 + k⟩ = some ob0
  hLiveDom : ∀ v, (live v).isSome = (parLive v).isSome
  hLiveSameBase : ∀ v info0 info1, parLive v = some info0 → live v = some info1 →
    info1.rootSym = info0.rootSym ∧ info1.rootBacking = info0.rootBacking ∧ info1.allocDims = info0.allocDims ∧
    info1.rootBuf = info0.rootBuf ∧ info1.toRoot = info0.toRoot ∧ info1.diagOffs? = info0.diagOffs? ∧
    info1.elemSize = info0.elemSize ∧ info1.storage = info0.storage ∧ info1.sharedBuf = info0.sharedBuf ∧
    info1.fullBuf = info0.fullBuf ∧ (∀ c : Coord, info1.curBuf.ContainsCoord c → info0.curBuf.ContainsCoord c) ∧
    ((info0.rootSym ∈ ctx.spec.inputs ∨ ∃ rb, ctx.spec.findBuffer? info0.rootSym = some rb ∧ rb.constant.isSome = true) → info1.curBuf = info0.curBuf)
  hExtOut : ∀ (j : Nat) (v : Var) (ob0 : BufferVal), ctx.spec.outputs[j]? = some v → ctx.outBufs[j]? = some ob0 →
    ∃ curOb : BufferVal, env.lookupBuf v = some curOb ∧ curOb.rank = ob0.rank ∧ (curOb.backing = ob0.backing ∨ curOb.backing = .none) ∧
      (∀ c : Coord, curOb.ContainsCoord c → curOb.backing = ob0.backing ∧ ob0.ContainsCoord c ∧ curOb.toAllocCoord c = ob0.toAllocCoord c) ∧
      NonBroadcast curOb ∧ NonSelfAliased curOb ∧ CoordMapInRange curOb ∧
      (∀ id a, ob0.backing = .alloc id → ctx.st₀.heap.get? id = some a → InjectiveStorage curOb a.dims) ∧
      ((∃ f, ctx.spec.findProducer? v = some f ∧ ctx.spec.loops.Ancestor r (ctx.ap.resolved.computeAt f.id)) →
        ∃ box eBox, ctx.fp.curBoundsAt (if v ∈ cropped then r else ctx.spec.loops.parentOf r) v = some box ∧
          evalPureBox ctx.opEnv.exprFns env box = .ok eBox ∧ ∀ c : Coord, curOb.ContainsCoord c ↔ MathBuf.CoordInOptBox eBox c)
  hLiveProps : ∀ b info, ctx.spec.findBuffer? b.sym = some b → live b.sym = some info →
    env.lookupBuf b.sym = some info.curBuf ∧ env.lookupBuf (inputSymForUse ctx.ap b.sym) = some info.fullBuf ∧
    (∀ n u, ctx.ap.findNode? b.sym = some n → n.uncroppedSym = some u → env.lookupBuf u = some info.fullBuf) ∧
    (b.sym = info.rootSym → b.sym ∈ ctx.al.forest.wasGrown → ∀ shSym, ctx.al.forest.sharedSym? b.sym = some shSym → env.lookupBuf shSym = some info.sharedBuf) ∧
    (info.curBuf.backing = info.rootBacking ∨ info.curBuf.backing = .none) ∧ CoordMapInRange info.curBuf ∧
    (∀ c : Coord, info.curBuf.ContainsCoord c → info.curBuf.backing = info.rootBacking ∧ info.fullBuf.ContainsCoord c ∧ info.curBuf.toAllocCoord c = info.fullBuf.toAllocCoord c) ∧
    (info.rootSym ∉ ctx.spec.inputs → (∀ rb, ctx.spec.findBuffer? info.rootSym = some rb → rb.constant.isNone = true) →
      info.curBuf.rank = b.dims.length ∧ NonBroadcast info.curBuf ∧
      (info.rootSym ∉ ctx.spec.outputs → ∀ (d : Nat) (dv : DimVal), info.curBuf.dims[d]? = some dv →
        dv.foldFactor = ((ctx.al.effectiveDimFoldAt b.sym d).map (·.factor)).getD DimVal.unfolded) ∧
      (∀ (d : Nat) (dv : DimVal) (fi : DimFoldInfo), info.curBuf.dims[d]? = some dv → ctx.fp.dimFoldAt b.sym d = some fi →
        ctx.spec.loops.Ancestor fi.loopRef (if b.sym ∈ cropped then r else ctx.spec.loops.parentOf r) → dv.extent ≤ fi.factor) ∧
      (ctx.al.forest.findRoot b.sym ∈ ctx.spec.outputs → NonSelfAliased info.curBuf) ∧
      (b.sym = info.rootSym → info.curBuf.coordMap = CoordMap.identity b.dims.length) ∧
      ((∃ f, ctx.spec.findProducer? b.sym = some f ∧ ctx.spec.loops.Ancestor r (ctx.ap.resolved.computeAt f.id)) →
        ∃ box eBox, ctx.fp.curBoundsAt (if b.sym ∈ cropped then r else ctx.spec.loops.parentOf r) b.sym = some box ∧
          evalPureBox ctx.opEnv.exprFns env box = .ok eBox ∧
          (∀ c : Coord, info.curBuf.ContainsCoord c ↔ MathBuf.CoordInOptBox eBox c) ∧ DimBoundedByBox info.curBuf eBox))

theorem EnterLoopInv.hAgPar {ctx : SimCtx} {r : LoopRef} {iterVal stepVal : Int} {parEnv env : Env}
    {parLive live : LiveMap} {done : DonePred} {st : RuntimeState} {cropped : List Var}
    (h : EnterLoopInv ctx r iterVal stepVal parEnv env parLive live done st cropped) :
    ∀ v, OkVarAtFoldScope ctx.fp (ctx.spec.loops.parentOf r) v → env v = parEnv v :=
  fun v hvPar => h.hAgR v (okVarAtFoldScope_mono ctx.ha.spec_eq (LoopNest.Ancestor.step (Nat.ne_of_gt h.hr1) (LoopNest.Ancestor.refl _)) hvPar)
    (loopVar_ne_of_okVarAtFoldScope_par ctx.hf h.hr1 h.hrLt hvPar)

theorem EnterLoopInv.hAg0 {ctx : SimCtx} {r : LoopRef} {iterVal stepVal : Int} {parEnv env : Env}
    {parLive live : LiveMap} {done : DonePred} {st : RuntimeState} {cropped : List Var}
    (h : EnterLoopInv ctx r iterVal stepVal parEnv env parLive live done st cropped) :
    ∀ v, OkVarAtScope ctx.spec ctx.ap.resolved ctx.ap.sanitizer 0 v → env v = ctx.sanEnv v :=
  fun v hv0 => (h.hAgPar v (okVarAtFoldScope_mono ctx.ha.spec_eq
    (LoopNest.root_ancestor ctx.ha.resolved_valid.tree_wf (Nat.lt_trans (LoopNest.parentOf_lt ctx.ha.resolved_valid.tree_wf (Nat.ne_of_gt h.hr1) h.hrLt) h.hrLt))
    ((okVarAtFoldScope_zero_iff ctx.hf).mpr hv0))).trans (h.hInvPar.hAg0 v hv0)

theorem EnterLoopInv.hAncLV {ctx : SimCtx} {r : LoopRef} {iterVal stepVal : Int} {parEnv env : Env}
    {parLive live : LiveMap} {done : DonePred} {st : RuntimeState} {cropped : List Var}
    (h : EnterLoopInv ctx r iterVal stepVal parEnv env parLive live done st cropped) :
    AncLoopEnvOk ctx.spec ctx.fp ctx.opEnv.exprFns r env := by
  have hv := ctx.ha.resolved_valid; have hSpec := ctx.ha.spec_eq; intro a ha1 haAnc
  by_cases haR : a = r
  · subst a; exact ⟨⟨iterVal, h.hLV⟩, fun sa hF => ⟨stepVal, h.hStep sa hF⟩, fun sfi hF => h.hLB sfi hF⟩
  · have haAncPar := (LoopNest.Ancestor_parentOf_of_ne haR haAnc).2; have haLt := LoopNest.Ancestor_lt_size hv.tree_wf h.hrLt haAnc
    obtain ⟨⟨v, hvE⟩, hStp, hSfi⟩ := h.hInvPar.hAncLV a ha1 haAncPar
    refine ⟨⟨v, (h.hAgPar _ (Or.inl (hSpec.symm ▸ okVarAtScope_mono haAncPar (okVarAtScope_loopVar hv ctx.ha.san_wf ctx.ha.san_init ha1 haLt)))).trans hvE⟩,
      fun sa hFind => ?_, fun sfi hFind => ?_⟩
    · obtain ⟨_, _, hSaV⟩ := ctx.ha.scopeValid_of_find ha1 haLt hFind; obtain ⟨stp, hEv, hPos⟩ := hStp sa hFind
      exact ⟨stp, (evalPureInt_agreeOn_scope hSaV.step_safe fun w hw0 => (h.hAg0 w hw0).trans (h.hInvPar.hAg0 w hw0).symm).trans hEv, hPos⟩
    · obtain ⟨lo, hi, hEvLB, hBind⟩ := hSfi sfi hFind
      exact ⟨lo, hi, (evalPureInterval_agreeOn_foldScope (ctx.hf.scopeFoldValid ha1 haLt hFind).loopBounds_safe
          fun w hw => h.hAgPar w (okVarAtFoldScope_mono hSpec (LoopNest.Ancestor.trans (LoopNest.Ancestor.step (Nat.ne_of_gt ha1) (LoopNest.Ancestor.refl _)) haAncPar) hw)).trans hEvLB,
        fun mv hOmv => (h.hAgPar mv (Or.inr ⟨a, sfi, mv, ha1, hSpec.symm ▸ haAncPar, hFind, hOmv, rfl⟩)).trans (hBind mv hOmv)⟩

theorem EnterLoopInv.foldIntEnv {ctx : SimCtx} {r : LoopRef} {iterVal stepVal : Int} {parEnv env : Env}
    {parLive live : LiveMap} {done : DonePred} {st : RuntimeState} {cropped : List Var}
    (h : EnterLoopInv ctx r iterVal stepVal parEnv env parLive live done st cropped) :
    FoldIntEnv ctx.fp r env := by
  have hv := ctx.ha.resolved_valid; have hSpec := ctx.ha.spec_eq
  refine ⟨fun v hvA hNotLet => ?_, fun p hp => ?_, fun a ha1 haAnc => (h.hAncLV a ha1 (hSpec ▸ haAnc)).1,
    fun a sfi mv ha1 haAnc hFind hOmv => let ⟨lbLo, _, _, hBind⟩ := (h.hAncLV a ha1 (hSpec ▸ haAnc)).2.2 sfi hFind; ⟨lbLo, hBind mv hOmv⟩⟩
  · have hvA' : v ∈ ctx.spec.args := hSpec ▸ hvA
    obtain ⟨val, hRootV⟩ := buildSpecEnv_args_int hv ctx.argVals_len ctx.hRootEnv hvA' (hSpec ▸ hNotLet)
    have hLt := mem_args_le_specMaxVarId hvA'; have hBase := hv.baseVarId_eq; have hNext := hv.nextVarId_eq; have := ctx.ha.san_init; have := ctx.ha.san_wf.init_le
    have hOk0 : OkVarAtScope ctx.spec ctx.ap.resolved ctx.ap.sanitizer 0 v := ⟨by unfold LoopNest.size at hNext; omega,
      fun hm => by obtain ⟨b, hb, rfl⟩ := List.mem_map.mp hm; exact (hv.buffers_disjoint_args_lets b hb).1 hvA', Or.inl (by omega)⟩
    exact ⟨val, by rw [h.hAg0 v hOk0, ctx.hSan.2.2.2.1 v (by dsimp only [SimCtx.ap, SimCtx.fp, AliasedPipeline.ap] at *; unfold LoopNest.size at hNext; omega) (by simp), hRootV]⟩
  · obtain ⟨rv, _, hSanP, hEvP⟩ := ctx.hSan.2.2.2.2 p hp; obtain ⟨n, rfl⟩ := evalPureExpr_isTotalSanReplacement_int (ctx.ha.san_total p hp) hEvP
    have hBnd := ctx.ha.san_wf.repl_bounds p hp; have := hv.nextVarId_eq; have := ctx.ha.san_init
    exact ⟨n, by rw [h.hAg0 p.1 (okVarAtScope_of_sanitized ctx.ha.san_wf ctx.ha.san_init hBnd.2.1
      (fun hm => by obtain ⟨b, hb, hbEq⟩ := List.mem_map.mp hm; have := (mem_buffers_sym_lt_nextVarId hv hb).2; rw [hbEq] at this; omega) (Or.inr ⟨p.2, hp⟩)), hSanP]⟩

/-! #### Shared Freshness, Lookup, and Re-evaluation Helpers -/

private theorem fresh_above_resolved {ctx : SimCtx} {x : Var} (hx : x.id < ctx.ap.resolved.nextVarId) :
    (∀ p ∈ ctx.ap.hoistedScalars, p.1 ≠ x) ∧ (∀ m ∈ ctx.ap.nodes, ∀ u, m.uncroppedSym = some u → u ≠ x) ∧
    (∀ v shSym, ctx.al.forest.sharedSym? v = some shSym → shSym ≠ x) ∧ (∀ k : Nat, (⟨ctx.al.nextVarId + 3 + k⟩ : Var) ≠ x) ∧
    (∀ sfi0 ∈ ctx.fp.scopeFolds, ∀ mv, sfi0.origMinVar? = some mv → mv ≠ x) := by
  have := ctx.ha.san_init; have := ctx.ha.san_wf.init_le; have := ctx.ha.san_next_le
  have := ctx.hf.nextVarId_ge; have := ctx.hal.nextVarId_ge
  refine ⟨fun p hp => by have := (ctx.ha.hoisted_ids_range p hp).1; dsimp only [SimCtx.ap, SimCtx.fp, AliasedPipeline.ap] at *; var_omega,
    fun m hm u hu => by have := (ctx.ha.uncropped_disjoint_hoisted m hm u hu).1; dsimp only [SimCtx.ap, SimCtx.fp, AliasedPipeline.ap] at *; var_omega,
    fun v sh hSh => by have := sharedSym_ge_ap_nextVarId hSh; dsimp only [SimCtx.ap, SimCtx.fp, AliasedPipeline.ap] at *; var_omega,
    fun k => by dsimp only [SimCtx.ap, SimCtx.fp, AliasedPipeline.ap] at *; var_omega,
    fun sfi0 hs mv hm => by have := (ctx.hf.origMinVars_range sfi0 hs mv hm).1; dsimp only [SimCtx.ap, SimCtx.fp, AliasedPipeline.ap] at *; var_omega⟩

private theorem lookupBuf_inputSymForUse_set_ne {ctx : SimCtx} {env : Env} {sym v : Var} {val : RuntimeVal} {b : BufferVal}
    (hOld : env.lookupBuf (inputSymForUse ctx.ap v) = some b) (hNeV : v ≠ sym)
    (hNeUnc : ∀ n ∈ ctx.ap.nodes, ∀ u, n.uncroppedSym = some u → u ≠ sym) :
    (env.set sym val).lookupBuf (inputSymForUse ctx.ap v) = some b := by
  have hNe : inputSymForUse ctx.ap v ≠ sym := by
    unfold inputSymForUse; cases hfn : ctx.ap.findNode? v with
    | none => exact hNeV
    | some n => cases hNd : n.needsUncropped with
      | false => simpa [hNd] using hNeV
      | true => cases hu : n.uncroppedSym with
        | none => simpa [hNd, hu] using hNeV
        | some u => simpa [hNd, hu] using hNeUnc n ((findNode?_eq_some_iff ctx.ha.nodes_nodup).mp hfn).1 u hu
  rw [env_lookupBuf_set_ne _ _ hNe]; exact hOld

private theorem curBounds_eval_agree {ctx : SimCtx} {s : LoopRef} {e₁ e₂ : Env} {b : BufferExpr} {box : BoxExpr}
    {eBox : List (Option Int × Option Int)} (hs : s < ctx.spec.loops.size) (hb : b ∈ ctx.spec.buffers)
    (hBox : ctx.fp.curBoundsAt s b.sym = some box) (hAg : ∀ w, OkVarAtFoldScope ctx.fp s w → e₂ w = e₁ w)
    (hEv : evalPureBox ctx.opEnv.exprFns e₁ box = .ok eBox) : evalPureBox ctx.opEnv.exprFns e₂ box = .ok eBox := by
  obtain ⟨_, box', _, hbox', _, _, _, hSafe, _⟩ := ctx.hf.bounds_complete s hs b hb
  rw [hBox, Option.some.injEq] at hbox'; subst box'; exact (evalPureBox_agreeOn_foldScope hSafe hAg).trans hEv

private theorem liveRoot_sharedSym_lookup {ctx : SimCtx} {live : LiveMap} {env : Env} {st : RuntimeState}
    {b : BufferExpr} {info : LiveBufInfo} (hfb : ctx.spec.findBuffer? b.sym = some b)
    (hRoot : LiveRootValid ctx live env st b info) (hSelf : b.sym = info.rootSym)
    (hG : b.sym ∈ ctx.al.forest.wasGrown) {shSym : Var} (hSh : ctx.al.forest.sharedSym? b.sym = some shSym) :
    env.lookupBuf shSym = some info.sharedBuf := by
  cases hRoot with
  | internal _ _ _ hR =>
    obtain ⟨sh', _, _, hSh', hLk, _⟩ := hR.self_grown hSelf hG; rw [hSh, Option.some.injEq] at hSh'; exact hSh' ▸ hLk
  | extOut _ _ hR =>
    obtain ⟨_, _, _, hGV⟩ := ctx.hal.grown_valid b.sym hG; have hO := (findNode?_basic ctx.hf hGV.findNode).isOutput_eq
    rw [hGV.notOutput, decide_eq_true_eq.mpr (hSelf ▸ List.mem_of_getElem? hR.output_at)] at hO; cases hO
  | extIn _ _ hR =>
    obtain ⟨_, _, _, hGV⟩ := ctx.hal.grown_valid b.sym hG; have hI := (findNode?_basic ctx.hf hGV.findNode).isInput_eq
    rw [hGV.notInput, decide_eq_true_eq.mpr (hSelf ▸ List.mem_of_getElem? hR.input_at)] at hI; cases hI
  | constBuf rb _ hR =>
    obtain ⟨_, _, _, hGV⟩ := ctx.hal.grown_valid b.sym hG; have hB := findNode?_basic ctx.hf hGV.findNode
    have hfrb := hR.findBuffer; rw [← hSelf, hfb, Option.some.injEq] at hfrb; subst rb
    have hEq := Option.some.inj (((findBuffer?_eq_some_iff ctx.ha.resolved_valid.buf_syms_nodup).mpr ⟨hB.expr_mem, hB.expr_sym_eq⟩).symm.trans hfb)
    have hC := hB.isConstant_eq; rw [hGV.notConst, hEq, hR.constant_eq] at hC; simp at hC

/-- Initialize `EnterLoopInv` on entering loop `r ≥ 1` with iteration value `i` and step `step > 0`. -/
theorem EnterLoopInv.init {ctx : SimCtx} {r : LoopRef} {parEnv : Env} {parLive : LiveMap} {done : DonePred} {st : RuntimeState}
    (hr1 : 1 ≤ r) (hrLt : r < ctx.spec.loops.size) {sa : ScopeAnalysis} (hFind : ctx.ap.findScope? r = some sa)
    (hInvPar : SimInv ctx (ctx.spec.loops.parentOf r) parEnv parLive done st)
    (hLCPar : LiveComplete ctx (ctx.spec.loops.parentOf r) parLive) (i : Int) {step : Int}
    (hStepPar : evalPureInt ctx.opEnv.exprFns parEnv sa.step = .ok step) (hStepPos : 0 < step)
    (hLBPar : ∀ sfi, ctx.fp.findScopeFold? r = some sfi →
      ∃ lbLo lbHi, evalPureInterval ctx.opEnv.exprFns parEnv sfi.loopBounds = .ok (some lbLo, some lbHi) ∧
        ∀ mv, sfi.origMinVar? = some mv → parEnv mv = some (.int lbLo)) :
    EnterLoopInv ctx r i step parEnv (parEnv.set sa.loopVar (.int i)) parLive parLive done st [] := by
  have hv := ctx.ha.resolved_valid; obtain ⟨_, _, hSaV⟩ := ctx.ha.scopeValid_of_find hr1 hrLt hFind; have hLvEq := hSaV.loopVar_eq
  have hFr := resolved_loopVars_fresh hv hr1 hrLt; obtain ⟨hNotHoist, hNotUnc, hNotSh, hNotClone, hNotOMV⟩ := fresh_above_resolved (hLvEq.symm ▸ hFr.2)
  have hNotBuf : ∀ b ∈ ctx.spec.buffers, b.sym ≠ sa.loopVar := fun b hb => by have := (mem_buffers_sym_lt_nextVarId hv hb).1; rw [hLvEq]; var_omega
  have hParLt := Nat.lt_trans (LoopNest.parentOf_lt hv.tree_wf (Nat.ne_of_gt hr1) hrLt) hrLt
  have hAncPar : ∀ {s}, ctx.spec.loops.Ancestor r s → ctx.spec.loops.Ancestor (ctx.spec.loops.parentOf r) s :=
    LoopNest.Ancestor.trans (LoopNest.Ancestor.step (Nat.ne_of_gt hr1) (LoopNest.Ancestor.refl _))
  have hAgPar : ∀ v, OkVarAtFoldScope ctx.fp (ctx.spec.loops.parentOf r) v → (parEnv.set sa.loopVar (.int i)) v = parEnv v :=
    fun v hvPar => Env.set_ne parEnv _ (hLvEq.symm ▸ loopVar_ne_of_okVarAtFoldScope_par ctx.hf hr1 hrLt hvPar)
  refine ⟨hr1, hrLt, hInvPar, hLCPar, fun v _ hne => Env.set_ne parEnv _ (hLvEq.symm ▸ hne),
    fun v hGe _ => Env.set_ne parEnv _ (by have := hFr.2; have := ctx.ha.san_init; have := ctx.ha.san_wf.init_le; have := ctx.ha.san_next_le; dsimp only [SimCtx.ap] at *; rw [hLvEq]; var_omega),
    by rw [← hLvEq]; exact env_set_same ..,
    fun sa'' hF'' => by rw [hFind, Option.some.injEq] at hF''; subst sa''; exact ⟨(evalPureInt_agreeOn_scope hSaV.step_safe
      fun v hv0 => hAgPar v (okVarAtFoldScope_mono ctx.ha.spec_eq (LoopNest.root_ancestor hv.tree_wf hParLt) ((okVarAtFoldScope_zero_iff ctx.hf).mpr hv0))).trans hStepPar, hStepPos⟩,
    fun sfi hSfi => let ⟨lbLo, lbHi, hEvLB, hBind⟩ := hLBPar sfi hSfi
      ⟨lbLo, lbHi, (evalPureInterval_agreeOn_foldScope (ctx.hf.scopeFoldValid hr1 hrLt hSfi).loopBounds_safe hAgPar).trans hEvLB,
       fun mv hOmv => (Env.set_ne parEnv _ (hNotOMV sfi (findScopeFold?_getElem? ctx.hf hr1 hrLt hSfi).2 mv hOmv)).trans (hBind mv hOmv)⟩,
    fun p hp => let ⟨val, hEv, hP⟩ := hInvPar.hHoist p hp; ⟨val, hEv, (Env.set_ne parEnv _ (hNotHoist p hp)).trans hP⟩,
    fun k v ib hvk hib => by
      obtain ⟨bi, hfbi, _⟩ := hv.inputs_valid v (List.mem_of_getElem? hvk); have hbiM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbi
      rw [env_lookupBuf_set_ne _ _ (hbiM.2 ▸ hNotBuf bi hbiM.1)]; exact hInvPar.hExtIn k v ib hvk hib,
    fun b hb cb hcb => by rw [env_lookupBuf_set_ne _ _ (hNotBuf b hb)]; exact hInvPar.hConst b hb cb hcb,
    fun k v ob0 hvk hob0 hAny => by rw [env_lookupBuf_set_ne _ _ (hNotClone k)]; exact hInvPar.hExtOutClones k v ob0 hvk hob0 hAny,
    fun _ => rfl, fun _ _ _ h1 h2 => by rw [h1, Option.some.injEq] at h2; subst h2; exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, fun _ hc => hc, fun _ => rfl⟩,
    fun j v ob0 hj hob0 => by
      obtain ⟨bo, hfbo, _⟩ := hv.outputs_valid v (List.mem_of_getElem? hj); have hboM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbo
      obtain ⟨curOb, hEO⟩ := hInvPar.hExtOut j v ob0 hj hob0
      exact ⟨curOb, by rw [env_lookupBuf_set_ne _ _ (hboM.2 ▸ hNotBuf bo hboM.1)]; exact hEO.env_lookup,
        hEO.rank_eq, hEO.backing_ok, hEO.toBase, hEO.nonBroadcast, hEO.nonSelfAliased, hEO.coordMapInRange, hEO.injective,
        fun ⟨f, hProd, hAncR⟩ => let ⟨parBox, eParBox, hParB, hEvParB, hIff⟩ := hEO.curDom ⟨f, hProd, hAncPar hAncR⟩
          ⟨parBox, eParBox, hParB, curBounds_eval_agree hParLt hboM.1 (hboM.2.symm ▸ hParB) hAgPar hEvParB, hIff⟩⟩,
    fun b info hfb hLv => by
      have hbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb; have hLP := hInvPar.hLiveProps b info hfb hLv
      exact ⟨by rw [env_lookupBuf_set_ne _ _ (hNotBuf b hbM.1)]; exact hLP.hEnvCur,
        lookupBuf_inputSymForUse_set_ne hLP.hEnvFull (hNotBuf b hbM.1) hNotUnc,
        fun nB uB hfnB huB => by rw [env_lookupBuf_set_ne _ _ (hNotUnc nB ((findNode?_eq_some_iff ctx.ha.nodes_nodup).mp hfnB).1 uB huB)]; exact hLP.hEnvUnc nB uB hfnB huB,
        fun hS hG shSym hSh => by rw [env_lookupBuf_set_ne _ _ (hNotSh b.sym shSym hSh)]; exact liveRoot_sharedSym_lookup hfb hLP.hRoot hS hG hSh,
        hLP.hCurBacking, hLP.hCurCM, hLP.hCurToFull, fun hNI hNC => let hMut := hLP.hMutable hNI hNC
        ⟨hMut.cur_rank, hMut.cur_nonBroadcast, hMut.cur_foldFactor, hMut.cur_extent_le_fold,
         fun hO => (hMut.extOut_nsa hO).2, fun hS => (hMut.self_root hS).2.1,
         fun ⟨f, hProd, hAncR⟩ => let ⟨parBox, eParBox, hParB, hEvParB, hIff, hDim⟩ := hLP.hCurDom ⟨f, hProd, hAncPar hAncR⟩ hNI hNC
           ⟨parBox, eParBox, hParB, curBounds_eval_agree hParLt hbM.1 hParB hAgPar hEvParB, hIff, hDim⟩⟩⟩⟩

/-- For any internal buffer `b` stored at an ancestor of `parentOf r` (`r ≥ 1`) and produced at/inside `r`,
    `inputSymForUse ctx.ap b.sym ≠ b.sym`. -/
theorem inputSymForUse_ne_self_of_loopCrop {ctx : SimCtx} {r : LoopRef} (hr1 : 1 ≤ r) (hrLt : r < ctx.spec.loops.size)
    {b : BufferExpr} (hInt : IsInternalBuf ctx.spec b) {f : Func} (hProd : ctx.spec.findProducer? b.sym = some f)
    (hAncR : ctx.spec.loops.Ancestor r (ctx.ap.resolved.computeAt f.id))
    (hStPar : ctx.spec.loops.Ancestor (ctx.ap.resolved.storeAt b.sym) (ctx.spec.loops.parentOf r)) :
    inputSymForUse ctx.ap b.sym ≠ b.sym := by
  have hv := ctx.ha.resolved_valid; obtain ⟨n, hfn, hnv⟩ := ctx.ha.nodes_complete b hInt.mem
  have hParLtR := LoopNest.parentOf_lt hv.tree_wf (Nat.ne_of_gt hr1) hrLt
  have hStLe := LoopNest.Ancestor_le hv.tree_wf (Nat.lt_trans hParLtR hrLt) hStPar
  have hRLe := LoopNest.Ancestor_le hv.tree_wf (hv.func_scopes_valid f ((findProducer?_some_iff hv.all_out_bufs_nodup).mp hProd).1).2.1 hAncR
  have hNeed : n.needsUncropped = true := hnv.needsUncropped_iff.mpr ⟨hInt.notInput, hInt.notOutput, hInt.notConst, f, hProd,
    by rw [hnv.storeAt_eq]; exact Nat.ne_of_gt (Nat.lt_of_le_of_lt hStLe (Nat.lt_of_lt_of_le hParLtR hRLe))⟩
  have hUncIs := hnv.uncroppedSym_isSome; rw [hNeed] at hUncIs; obtain ⟨u, hu⟩ := Option.isSome_iff_exists.mp hUncIs
  rw [show inputSymForUse ctx.ap b.sym = u by simp [inputSymForUse, hfn, hNeed, hu]]
  exact (fresh_above_resolved (mem_buffers_sym_lt_nextVarId hv hInt.mem).2).2.1 n ((findNode?_eq_some_iff ctx.ha.nodes_nodup).mp hfn).1 u hu

/-! #### Private Framing, Box Evaluation, and Cropping Helpers -/

section EnterLoopHelpers

variable {ctx : SimCtx} {r : LoopRef} {i step : Int} {parEnv env : Env}
  {parLive live live1 : LiveMap} {done : DonePred} {st : RuntimeState} {cropped : List Var}

private theorem EnterLoopInv.parLive_some (h : EnterLoopInv ctx r i step parEnv env parLive live done st cropped)
    {v : Var} {info : LiveBufInfo} (hLv : live v = some info) : ∃ info0, parLive v = some info0 :=
  Option.isSome_iff_exists.mp (by rw [← h.hLiveDom, hLv]; rfl)

private theorem EnterLoopInv.live_some (h : EnterLoopInv ctx r i step parEnv env parLive live done st cropped)
    {v : Var} {info0 : LiveBufInfo} (hPL : parLive v = some info0) : ∃ info, live v = some info :=
  Option.isSome_iff_exists.mp (by rw [h.hLiveDom, hPL]; rfl)

private abbrev EnterExtOutAt (ctx : SimCtx) (r : LoopRef) (env : Env) (cropped : List Var) (v : Var) (ob0 : BufferVal) : Prop :=
  ∃ curOb : BufferVal, env.lookupBuf v = some curOb ∧ curOb.rank = ob0.rank ∧ (curOb.backing = ob0.backing ∨ curOb.backing = .none) ∧
    (∀ c : Coord, curOb.ContainsCoord c → curOb.backing = ob0.backing ∧ ob0.ContainsCoord c ∧ curOb.toAllocCoord c = ob0.toAllocCoord c) ∧
    NonBroadcast curOb ∧ NonSelfAliased curOb ∧ CoordMapInRange curOb ∧
    (∀ id a, ob0.backing = .alloc id → ctx.st₀.heap.get? id = some a → InjectiveStorage curOb a.dims) ∧
    ((∃ f, ctx.spec.findProducer? v = some f ∧ ctx.spec.loops.Ancestor r (ctx.ap.resolved.computeAt f.id)) →
      ∃ box eBox, ctx.fp.curBoundsAt (if v ∈ cropped then r else ctx.spec.loops.parentOf r) v = some box ∧
        evalPureBox ctx.opEnv.exprFns env box = .ok eBox ∧ ∀ c : Coord, curOb.ContainsCoord c ↔ MathBuf.CoordInOptBox eBox c)

private abbrev EnterLivePropsAt (ctx : SimCtx) (r : LoopRef) (env : Env) (cropped : List Var) (b : BufferExpr) (info : LiveBufInfo) : Prop :=
  env.lookupBuf b.sym = some info.curBuf ∧ env.lookupBuf (inputSymForUse ctx.ap b.sym) = some info.fullBuf ∧
  (∀ n u, ctx.ap.findNode? b.sym = some n → n.uncroppedSym = some u → env.lookupBuf u = some info.fullBuf) ∧
  (b.sym = info.rootSym → b.sym ∈ ctx.al.forest.wasGrown → ∀ shSym, ctx.al.forest.sharedSym? b.sym = some shSym → env.lookupBuf shSym = some info.sharedBuf) ∧
  (info.curBuf.backing = info.rootBacking ∨ info.curBuf.backing = .none) ∧ CoordMapInRange info.curBuf ∧
  (∀ c : Coord, info.curBuf.ContainsCoord c → info.curBuf.backing = info.rootBacking ∧ info.fullBuf.ContainsCoord c ∧ info.curBuf.toAllocCoord c = info.fullBuf.toAllocCoord c) ∧
  (info.rootSym ∉ ctx.spec.inputs → (∀ rb, ctx.spec.findBuffer? info.rootSym = some rb → rb.constant.isNone = true) →
    info.curBuf.rank = b.dims.length ∧ NonBroadcast info.curBuf ∧
    (info.rootSym ∉ ctx.spec.outputs → ∀ (d : Nat) (dv : DimVal), info.curBuf.dims[d]? = some dv →
      dv.foldFactor = ((ctx.al.effectiveDimFoldAt b.sym d).map (·.factor)).getD DimVal.unfolded) ∧
    (∀ (d : Nat) (dv : DimVal) (fi : DimFoldInfo), info.curBuf.dims[d]? = some dv → ctx.fp.dimFoldAt b.sym d = some fi →
      ctx.spec.loops.Ancestor fi.loopRef (if b.sym ∈ cropped then r else ctx.spec.loops.parentOf r) → dv.extent ≤ fi.factor) ∧
    (ctx.al.forest.findRoot b.sym ∈ ctx.spec.outputs → NonSelfAliased info.curBuf) ∧
    (b.sym = info.rootSym → info.curBuf.coordMap = CoordMap.identity b.dims.length) ∧
    ((∃ f, ctx.spec.findProducer? b.sym = some f ∧ ctx.spec.loops.Ancestor r (ctx.ap.resolved.computeAt f.id)) →
      ∃ box eBox, ctx.fp.curBoundsAt (if b.sym ∈ cropped then r else ctx.spec.loops.parentOf r) b.sym = some box ∧
        evalPureBox ctx.opEnv.exprFns env box = .ok eBox ∧
        (∀ c : Coord, info.curBuf.ContainsCoord c ↔ MathBuf.CoordInOptBox eBox c) ∧ DimBoundedByBox info.curBuf eBox))

/-- Generic frame combinator updating a single non-input, non-constant buffer `b` in `env` and `live` while adding `b.sym` to `cropped`. -/
private theorem EnterLoopInv.setBuf {b : BufferExpr} {newBuf : BufferVal}
    (h : EnterLoopInv ctx r i step parEnv env parLive live done st cropped)
    (hb : b ∈ ctx.spec.buffers) (hNotIn : b.sym ∉ ctx.spec.inputs) (hNotConst : b.constant.isNone = true)
    (hLiveUpd : live1 = live ∨ ∃ info0, live b.sym = some info0 ∧ (∀ c, newBuf.ContainsCoord c → info0.curBuf.ContainsCoord c) ∧
      info0.rootSym ∉ ctx.spec.inputs ∧ (∀ rb, ctx.spec.findBuffer? info0.rootSym = some rb → rb.constant.isNone = true) ∧
      live1 = fun v => if v == b.sym then some { info0 with curBuf := newBuf } else live v)
    (hExtOutSelf : ∀ (j : Nat) (ob0 : BufferVal), ctx.spec.outputs[j]? = some b.sym → ctx.outBufs[j]? = some ob0 →
      EnterExtOutAt ctx r (env.set b.sym (.buf newBuf)) (b.sym :: cropped) b.sym ob0)
    (hLivePropsSelf : ∀ info, live1 b.sym = some info → EnterLivePropsAt ctx r (env.set b.sym (.buf newBuf)) (b.sym :: cropped) b info) :
    EnterLoopInv ctx r i step parEnv (env.set b.sym (.buf newBuf)) parLive live1 done st (b.sym :: cropped) := by
  have hv := ctx.ha.resolved_valid; have hParLt := Nat.lt_trans (LoopNest.parentOf_lt hv.tree_wf (Nat.ne_of_gt h.hr1) h.hrLt) h.hrLt
  obtain ⟨hNotHoist, hNotUnc, hNotSh, hNotClone, hNotOMV⟩ := fresh_above_resolved (mem_buffers_sym_lt_nextVarId hv hb).2
  have hAg1 : ∀ a < ctx.spec.loops.size, ∀ v, OkVarAtFoldScope ctx.fp a v → (env.set b.sym (.buf newBuf)) v = env v :=
    fun a ha v hvOk => Env.set_ne env _ (buf_ne_of_okVarAtFoldScope ctx.hf ha hb hvOk)
  have hLiveNe : ∀ v ≠ b.sym, live1 v = live v := fun v hne =>
    hLiveUpd.elim (fun hEq => hEq ▸ rfl) fun ⟨_, _, _, _, _, hEq⟩ => by simp [hEq, hne]
  have hbEq : ∀ {b'}, b' ∈ ctx.spec.buffers → b'.sym = b.sym → b' = b := fun hb' hEq =>
    Option.some.inj (((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hb', hEq⟩).symm.trans ((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hb, rfl⟩))
  have hScopeLt : ∀ {v}, (if v ∈ cropped then r else ctx.spec.loops.parentOf r) < ctx.spec.loops.size := fun {v} => by split <;> [exact h.hrLt; exact hParLt]
  refine ⟨h.hr1, h.hrLt, h.hInvPar, h.hLCPar, fun v hvOk hne => (hAg1 r h.hrLt v hvOk).trans (h.hAgR v hvOk hne),
    fun v hGe hLt => (Env.set_ne env _ (by have := (mem_buffers_sym_lt_nextVarId hv hb).2; have := ctx.ha.san_init; have := ctx.ha.san_wf.init_le; have := ctx.ha.san_next_le; dsimp only [SimCtx.ap] at *; var_omega)).trans (h.hAgFoldFresh v hGe hLt),
    (Env.set_ne env _ (by have := resolved_loopVars_fresh hv h.hr1 h.hrLt; have := (mem_buffers_sym_lt_nextVarId hv hb).1; var_omega)).trans h.hLV,
    fun sa'' hF'' => by
      obtain ⟨_, _, hSaV⟩ := ctx.ha.scopeValid_of_find h.hr1 h.hrLt hF''; obtain ⟨hS, hP⟩ := h.hStep sa'' hF''
      exact ⟨(evalPureInt_agreeOn_scope hSaV.step_safe fun v hv0 => hAg1 0 (Nat.zero_lt_of_lt h.hrLt) v ((okVarAtFoldScope_zero_iff ctx.hf).mpr hv0)).trans hS, hP⟩,
    fun sfi'' hF'' => let ⟨lbLo, lbHi, hEvLB, hBind⟩ := h.hLB sfi'' hF''
      ⟨lbLo, lbHi, (evalPureInterval_agreeOn_foldScope (ctx.hf.scopeFoldValid h.hr1 h.hrLt hF'').loopBounds_safe (hAg1 _ hParLt)).trans hEvLB,
       fun mv hOmv => (Env.set_ne env _ (hNotOMV sfi'' (findScopeFold?_getElem? ctx.hf h.hr1 h.hrLt hF'').2 mv hOmv)).trans (hBind mv hOmv)⟩,
    fun p hp => let ⟨val, hEv, hP⟩ := h.hHoist p hp; ⟨val, hEv, (Env.set_ne env _ (hNotHoist p hp)).trans hP⟩,
    fun k v ib hvk hib => by rw [env_lookupBuf_set_ne _ _ (fun hEq : v = b.sym => hNotIn (hEq ▸ List.mem_of_getElem? hvk))]; exact h.hExtIn k v ib hvk hib,
    fun b' hb' cb hcb => by rw [env_lookupBuf_set_ne _ _ (fun hEq => by have := hbEq hb' hEq; subst b'; simp [hcb] at hNotConst)]; exact h.hConst b' hb' cb hcb,
    fun k v ob0 hvk hob0 hAny => by rw [env_lookupBuf_set_ne _ _ (hNotClone k)]; exact h.hExtOutClones k v ob0 hvk hob0 hAny,
    fun v => by
      rcases hLiveUpd with rfl | ⟨_, hLv0, _, _, _, rfl⟩
      · exact h.hLiveDom _
      · by_cases hvb : v = b.sym <;> [subst v; simp [hvb, h.hLiveDom v]]; obtain ⟨_, hPL0⟩ := h.parLive_some hLv0; simp [hPL0],
    fun v ia ib' hpa hlb => by
      rcases hLiveUpd with rfl | ⟨info0, hLv0, hSub, hNI0, hNC0, rfl⟩
      · exact h.hLiveSameBase _ ia ib' hpa hlb
      · by_cases hvb : v = b.sym
        · subst v; simp only [beq_self_eq_true, ↓reduceIte, Option.some.injEq] at hlb; subst ib'
          obtain ⟨p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, _⟩ := h.hLiveSameBase b.sym ia info0 hpa hLv0
          exact ⟨p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, fun c hc => p11 c (hSub c hc), fun hRo => False.elim <| hRo.elim
            (fun hIn => hNI0 (p1.symm ▸ hIn)) fun ⟨rb, hfrb, hcs⟩ => by have := hNC0 rb (p1.symm ▸ hfrb); cases hcb : rb.constant <;> simp [hcb] at this hcs⟩
        · simp only [beq_false_of_ne hvb, Bool.false_eq_true, ↓reduceIte] at hlb; exact h.hLiveSameBase v ia ib' hpa hlb,
    fun j v ob0 hj hob0 => by
      by_cases hvB : v = b.sym
      · subst v; exact hExtOutSelf j ob0 hj hob0
      · obtain ⟨curOb, hLk, hRk, hBkC, hContP, hNb, hNsa, hCM, hInj, hDom⟩ := h.hExtOut j v ob0 hj hob0
        obtain ⟨bo, hfbo, _⟩ := hv.outputs_valid v (List.mem_of_getElem? hj); have hboM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbo
        exact ⟨curOb, by rw [env_lookupBuf_set_ne _ _ hvB]; exact hLk, hRk, hBkC, hContP, hNb, hNsa, hCM, hInj, fun hEx =>
          let ⟨box, eBox, hBox, hEvBox, hIff⟩ := hDom hEx
          ⟨box, eBox, by simpa [hvB] using hBox, curBounds_eval_agree hScopeLt hboM.1 (hboM.2.symm ▸ hBox) (hAg1 _ hScopeLt) hEvBox, hIff⟩⟩,
    fun b' info hfb' hLv1 => by
      by_cases hEq : b'.sym = b.sym
      · have := hbEq ((findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb').1 hEq; subst b'; exact hLivePropsSelf info hLv1
      · rw [hLiveNe b'.sym hEq] at hLv1; have hb'M := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb'; have hLP := h.hLiveProps b' info hfb' hLv1
        exact ⟨by rw [env_lookupBuf_set_ne _ _ hEq]; exact hLP.1, lookupBuf_inputSymForUse_set_ne hLP.2.1 hEq hNotUnc,
          fun nB uB hfnB huB => by rw [env_lookupBuf_set_ne _ _ (hNotUnc nB ((findNode?_eq_some_iff ctx.ha.nodes_nodup).mp hfnB).1 uB huB)]; exact hLP.2.2.1 nB uB hfnB huB,
          fun hS hG shSym hSh => by rw [env_lookupBuf_set_ne _ _ (hNotSh b'.sym shSym hSh)]; exact hLP.2.2.2.1 hS hG shSym hSh,
          hLP.2.2.2.2.1, hLP.2.2.2.2.2.1, hLP.2.2.2.2.2.2.1, fun hNI hNC => let ⟨p1, p2, p3, p4, p5, p6, p7⟩ := hLP.2.2.2.2.2.2.2 hNI hNC
          ⟨p1, p2, p3, fun d dv fi hdv hDF hAnc => p4 d dv fi hdv hDF (by simpa [hEq] using hAnc), p5, p6, fun hEx =>
            let ⟨box, eBox, hBox, hEvBox, hIff, hDim⟩ := p7 hEx
            ⟨box, eBox, by simpa [hEq] using hBox, curBounds_eval_agree hScopeLt hb'M.1 hBox (hAg1 _ hScopeLt) hEvBox, hIff, hDim⟩⟩⟩⟩

private theorem EnterLoopInv.eval_tiled_curBox {sa : ScopeAnalysis} {b : BufferExpr} {dim : Nat}
    {parBox : BoxExpr} {eParBox : List (Option Int × Option Int)}
    (h : EnterLoopInv ctx r i step parEnv env parLive live done st cropped)
    (hFind : ctx.ap.findScope? r = some sa) (hb : b ∈ ctx.spec.buffers) (hNotIn : b.sym ∉ ctx.spec.inputs)
    (hCropMem : (b.sym, dim) ∈ ctx.ap.resolved.loopCrops r)
    (hParB : ctx.fp.curBoundsAt (ctx.spec.loops.parentOf r) b.sym = some parBox)
    (hEvParB : evalPureBox ctx.opEnv.exprFns env parBox = .ok eParBox) :
    ∃ curBox pLo pHi, ctx.fp.curBoundsAt r b.sym = some curBox ∧ eParBox[dim]? = some (some pLo, some pHi) ∧
      let eCurBox := eParBox.set dim (some (max pLo i), some (min pHi (i + step - 1)))
      evalPureBox ctx.opEnv.exprFns env curBox = .ok eCurBox ∧
      ∀ c : Coord, MathBuf.CoordInOptBox eCurBox c ↔ MathBuf.CoordInOptBox eParBox c ∧ i ≤ c.getD dim 0 ∧ c.getD dim 0 ≤ i + step - 1 := by
  have hv := ctx.ha.resolved_valid; have hParLt := Nat.lt_trans (LoopNest.parentOf_lt hv.tree_wf (Nat.ne_of_gt h.hr1) h.hrLt) h.hrLt
  obtain ⟨_, _, hSaV⟩ := ctx.ha.scopeValid_of_find h.hr1 h.hrLt hFind; obtain ⟨sfi, _, hSfi, _, _⟩ := ctx.hf.scopeFolds_complete r h.hr1 h.hrLt
  obtain ⟨rawBox, curBox, hRawB, hCurB, _⟩ := ctx.hf.bounds_complete r h.hrLt b hb
  obtain ⟨parRaw, parBox', hParRaw, hParB', _, _, _, _, hParBnd⟩ := ctx.hf.bounds_complete (ctx.spec.loops.parentOf r) hParLt b hb
  rw [hParB, Option.some.injEq] at hParB'; subst parBox'
  obtain ⟨_, piv, _, hpiv, _, hCurEq⟩ := (ctx.hf.bounds_rel_parent r h.hr1 h.hrLt sa sfi hFind hSfi b hb parRaw parBox rawBox curBox hParRaw hParB hRawB hCurB).tiled_eq dim hCropMem
  obtain ⟨oiP, hGetE, hEvPiv⟩ := (evalPureBox_getElem?_ok hEvParB).2 dim piv hpiv
  obtain ⟨pLo, pHi, rfl⟩ := evalPureInterval_bounded (List.all_eq_true.mp (hParBnd hNotIn).2 piv (List.mem_of_getElem? hpiv)) hEvPiv
  have hTileSafe : IntervalSafe (fun _ => True) ⟨some (.var sa.loopVar), some (.sub (.add (.var sa.loopVar) sa.step) (.const 1))⟩ :=
    ⟨fun _ he => by simp at he; subst he; exact ⟨rfl, rfl, fun _ _ => trivial⟩,
     fun _ he => by simp at he; subst he; exact ⟨by simp [Expr.sub, Expr.add, isPureExpr, hSaV.step_safe.1], by simp [Expr.sub, Expr.add, exprHasNoBufField, hSaV.step_safe.2.1], fun _ _ => trivial⟩⟩
  obtain ⟨hEvCur, hIffCur⟩ := evalPureBox_set_intersect hEvParB hpiv hGetE hTileSafe
    (evalTileInterval_ok (td := fun _ => true) (st := st) hSaV.step_safe.1 (hSaV.loopVar_eq.symm ▸ h.hLV) (h.hStep sa hFind).1).2
  exact ⟨curBox, pLo, pHi, hCurB, hGetE, hCurEq.symm ▸ hEvCur, hIffCur⟩

private theorem EnterLoopInv.eval_rawBox_of_slideHere {sa : ScopeAnalysis} {sfi : ScopeFoldInfo}
    {b : BufferExpr} {si : SlideInfo} {rawBox curBox : BoxExpr} {eCurBox : List (Option Int × Option Int)}
    (h : EnterLoopInv ctx r i step parEnv env parLive live done st cropped)
    (hFind : ctx.ap.findScope? r = some sa) (hSfi : ctx.fp.findScopeFold? r = some sfi) (hb : b ∈ ctx.spec.buffers)
    (hSl : ctx.fp.slideInfoOf b.sym = some si) (hSiR : si.loopRef = r)
    (hRawB : ctx.fp.rawBoundsAt r b.sym = some rawBox) (hCurB : ctx.fp.curBoundsAt r b.sym = some curBox)
    (hEvCurB : evalPureBox ctx.opEnv.exprFns env curBox = .ok eCurBox) :
    ∃ rLo rHi sLo, rLo ≤ sLo ∧ eCurBox[si.dim]? = some (some sLo, some rHi) ∧
      evalPureBox ctx.opEnv.exprFns env rawBox = .ok (eCurBox.set si.dim (some rLo, some rHi)) := by
  obtain ⟨_, _, hSaV⟩ := ctx.ha.scopeValid_of_find h.hr1 h.hrLt hFind
  obtain ⟨rawBox', curBox', hRawB', hCurB', hRawLen, hCurLen, hRawSafe, hCurSafe, _⟩ := ctx.hf.bounds_complete r h.hrLt b hb
  rw [hRawB, Option.some.injEq] at hRawB'; subst rawBox'; rw [hCurB, Option.some.injEq] at hCurB'; subst curBox'
  have hSlInfo := ctx.hf.slideInfoValid hb hSl
  have hOther := hSlInfo.otherDims_indep sa sfi rawBox curBox (hSiR.symm ▸ hFind) (hSiR.symm ▸ hSfi) (hSiR.symm ▸ hRawB) (hSiR.symm ▸ hCurB)
  obtain ⟨rawD, curD, hRawD, hCurD, hSlideSem⟩ := hSlInfo.slideDim_valid sa sfi rawBox curBox (hSiR.symm ▸ hFind) (hSiR.symm ▸ hSfi) (hSiR.symm ▸ hRawB) (hSiR.symm ▸ hCurB)
  obtain ⟨hStepEv, hStepPos⟩ := h.hStep sa hFind; obtain ⟨lbLo, lbHi, hEvLB, hBindOMV⟩ := h.hLB sfi hSfi
  obtain ⟨rLo, rHi, sLo, hEvRawDI', hEvCurDI', hLe⟩ := hSlideSem.eval_sub ctx.opEnv.exprFns env step lbLo lbHi
    (hSiR.symm ▸ foldIntEnv_of_anc ctx.ha.spec_eq (LoopNest.Ancestor.step (Nat.ne_of_gt h.hr1) (LoopNest.Ancestor.refl _)) h.foldIntEnv) hStepEv hStepPos hEvLB i
  have hEnvAtI : ∀ w, (match sfi.origMinVar? with | some mv => (env.set mv (.int lbLo)).set sa.loopVar (.int i) | none => env.set sa.loopVar (.int i)) w = env w := fun w => by
    cases hM : sfi.origMinVar? with
    | none => by_cases h1 : w = sa.loopVar <;> [subst w; exact Env.set_ne env _ h1]; simp [Env.set, hSaV.loopVar_eq ▸ h.hLV]
    | some mv =>
      dsimp only; by_cases h1 : w = sa.loopVar
      · subst w; simp [Env.set, hSaV.loopVar_eq ▸ h.hLV]
      · rw [Env.set_ne _ _ h1]; by_cases h2 : w = mv <;> [subst w; exact Env.set_ne env _ h2]; simp [Env.set, hBindOMV mv hM]
  have hEvRawDI : evalPureInterval ctx.opEnv.exprFns env rawD = .ok (some rLo, some rHi) :=
    (evalPureInterval_agreeOn_all (intervalSafe_true_of_foldScope (hRawSafe rawD (List.mem_of_getElem? hRawD))) hEnvAtI).symm.trans hEvRawDI'
  obtain ⟨oi, hGetEC, hEvK⟩ := (evalPureBox_getElem?_ok hEvCurB).2 si.dim curD hCurD
  rw [(evalPureInterval_agreeOn_all (intervalSafe_true_of_foldScope (hCurSafe curD (List.mem_of_getElem? hCurD))) hEnvAtI).symm.trans hEvCurDI', Except.ok.injEq] at hEvK; subst oi
  exact ⟨rLo, rHi, sLo, hLe, hGetEC, evalPureBox_replace_dim hEvCurB (hRawLen.trans hCurLen.symm) hRawD hEvRawDI (fun k hkd iv hk => (hOther k hkd iv hk).2)⟩

private theorem EnterLoopInv.cropped_extent_le_fold {sa : ScopeAnalysis} {b : BufferExpr}
    {info0 : LiveBufInfo} {newCur : BufferVal} {curBox : BoxExpr} {eCurBox : List (Option Int × Option Int)}
    (h : EnterLoopInv ctx r i step parEnv env parLive live done st cropped) (hFind : ctx.ap.findScope? r = some sa)
    (hb : b ∈ ctx.spec.buffers) (hNotIn : b.sym ∉ ctx.spec.inputs) (hNotCropped : b.sym ∉ cropped) (hCurRk0 : info0.curBuf.rank = b.dims.length)
    (hSlot11_0 : ∀ (d : Nat) (dv : DimVal) (fi : DimFoldInfo), info0.curBuf.dims[d]? = some dv → ctx.fp.dimFoldAt b.sym d = some fi →
      ctx.spec.loops.Ancestor fi.loopRef (if b.sym ∈ cropped then r else ctx.spec.loops.parentOf r) → dv.extent ≤ fi.factor)
    (hCurB : ctx.fp.curBoundsAt r b.sym = some curBox) (hEvCurB : evalPureBox ctx.opEnv.exprFns env curBox = .ok eCurBox)
    (hRank : newCur.rank = info0.curBuf.rank) (hDimNew : DimBoundedByBox newCur eCurBox)
    (hExtMono : ∀ (d' : Nat) (dv dv' : DimVal), info0.curBuf.dims[d']? = some dv → newCur.dims[d']? = some dv' → dv'.extent ≤ dv.extent) :
    ∀ (d' : Nat) (dv' : DimVal) (fi : DimFoldInfo), newCur.dims[d']? = some dv' → ctx.fp.dimFoldAt b.sym d' = some fi →
      ctx.spec.loops.Ancestor fi.loopRef r → dv'.extent ≤ fi.factor := by
  have hv := ctx.ha.resolved_valid
  obtain ⟨rawBox, curBox', hRawB, hCurB', _, hCurLen, _, _, hBndR⟩ := ctx.hf.bounds_complete r h.hrLt b hb
  rw [hCurB, Option.some.injEq] at hCurB'; subst curBox'; obtain ⟨sfi, _, hSfi, _, _⟩ := ctx.hf.scopeFolds_complete r h.hr1 h.hrLt
  intro d' dv' fi hdv' hDF hAncFi
  have hd'Lt : d' < info0.curBuf.dims.length := by have := (List.getElem?_eq_some_iff.mp hdv').1; unfold BufferVal.rank at hRank; omega
  by_cases hFiR : fi.loopRef = r
  · obtain ⟨bf, hFindBf, hFV⟩ := ctx.hf.dimFoldValid hb hDF; obtain ⟨hLenEC, hMapEC⟩ := evalPureBox_getElem?_ok hEvCurB
    have hd'B : d' < curBox.length := by unfold BufferVal.rank at hCurRk0; omega
    have hCurDimBnd : ∀ k < curBox.length, ∃ lo hi, eCurBox[k]? = some (some lo, some hi) := fun k hk => by
      obtain ⟨oiK, hGetK, hEvK⟩ := hMapEC k curBox[k] (List.getElem?_eq_getElem hk)
      obtain ⟨lo, hi, rfl⟩ := evalPureInterval_bounded (List.all_eq_true.mp (hBndR hNotIn).2 _ (List.getElem_mem hk)) hEvK; exact ⟨lo, hi, hGetK⟩
    have ⟨eRaw, rLo, rHi, cLo, hEvRaw, hGetER, hGetEC, hLe⟩ :
        ∃ eRaw rLo rHi cLo, evalPureBox ctx.opEnv.exprFns env rawBox = .ok eRaw ∧
          eRaw[d']? = some (some rLo, some rHi) ∧ eCurBox[d']? = some (some cLo, some rHi) ∧ rLo ≤ cLo := by
      by_cases hSlHere : ∃ si, ctx.fp.slideInfoOf b.sym = some si ∧ si.loopRef = r
      · obtain ⟨si, hSl, hSiR⟩ := hSlHere; have hSiDimLt := (ctx.hf.slideInfoValid hb hSl).dim_lt
        obtain ⟨rLo, rHi, sLo, hLe, hGetSi, hEvRaw⟩ := h.eval_rawBox_of_slideHere hFind hSfi hb hSl hSiR hRawB hCurB hEvCurB
        by_cases hEqSi : d' = si.dim
        · subst d'; exact ⟨_, rLo, rHi, sLo, hEvRaw, List.getElem?_set_self (by omega), hGetSi, hLe⟩
        · obtain ⟨cLo, cHi, hGetEC⟩ := hCurDimBnd d' hd'B
          exact ⟨_, cLo, cHi, cLo, hEvRaw, by simpa [List.getElem?_set_ne (Ne.symm hEqSi)] using hGetEC, hGetEC, Int.le_refl _⟩
      · have hEqB : rawBox = curBox := Option.some.inj (hRawB.symm.trans ((fp_curBoundsAt_eq_rawBoundsAt_of_not_slid_anc ctx.hf h.hrLt hb
          fun si hSl hAncSi => hSlHere ⟨si, hSl, Nat.le_antisymm (LoopNest.Ancestor_le hv.tree_wf h.hrLt hAncSi)
            (LoopNest.Ancestor_le hv.tree_wf (ctx.hf.slideInfoValid hb hSl).loopRef_lt (hFiR ▸ hFV.anc_slide si (by unfold FoldedPipeline.slideInfoOf at hSl; rw [hFindBf] at hSl; exact hSl)))⟩).symm.trans hCurB))
        obtain ⟨cLo, cHi, hGetEC⟩ := hCurDimBnd d' hd'B; exact ⟨eCurBox, cLo, cHi, cLo, hEqB ▸ hEvCurB, hGetEC, hGetEC, Int.le_refl _⟩
    have := hFV.extent_le rawBox (hFiR ▸ hRawB) ctx.opEnv.exprFns env eRaw (hFiR ▸ h.foldIntEnv) (fun sa0 _ hSa0 => ⟨step, (h.hStep sa0 (hFiR ▸ hSa0)).1⟩) hEvRaw rLo rHi hGetER
    obtain ⟨hLoLe, hHiLe⟩ := hDimNew d' dv' (some cLo) (some rHi) hdv' hGetEC; have := hLoLe cLo rfl; have := hHiLe rHi rfl; have := hFV.factor_pos; unfold DimVal.extent; split <;> omega
  · have := hExtMono d' info0.curBuf.dims[d'] dv' (List.getElem?_eq_getElem hd'Lt) hdv'
    have := hSlot11_0 d' info0.curBuf.dims[d'] fi (List.getElem?_eq_getElem hd'Lt) hDF (by simp [hNotCropped, (LoopNest.Ancestor_parentOf_of_ne hFiR hAncFi).2]); omega

private theorem EnterLoopInv.cropInternalBuf {sa : ScopeAnalysis} {b : BufferExpr} {f : Func}
    {infoPar0 info0 : LiveBufInfo} {newCur : BufferVal} {curBox : BoxExpr} {eCurBox : List (Option Int × Option Int)}
    (h : EnterLoopInv ctx r i step parEnv env parLive live done st cropped)
    (hFind : ctx.ap.findScope? r = some sa) (hInt : IsInternalBuf ctx.spec b) (hfb : ctx.spec.findBuffer? b.sym = some b)
    (hProd : ctx.spec.findProducer? b.sym = some f) (hAncR : ctx.spec.loops.Ancestor r (ctx.ap.resolved.computeAt f.id))
    (hStPar : ctx.spec.loops.Ancestor (ctx.ap.resolved.storeAt b.sym) (ctx.spec.loops.parentOf r))
    (hNotCropped : b.sym ∉ cropped) (hMut : IsMutableRoot ctx b.sym)
    (hPLv0 : parLive b.sym = some infoPar0) (hLv0 : live b.sym = some info0)
    (hCurB : ctx.fp.curBoundsAt r b.sym = some curBox) (hEvCurB : evalPureBox ctx.opEnv.exprFns env curBox = .ok eCurBox)
    (hRank : newCur.rank = info0.curBuf.rank) (hNb : NonBroadcast newCur) (hCM : CoordMapInRange newCur)
    (hBack : newCur.backing = info0.curBuf.backing ∨ newCur.backing = .none) (hCMap : newCur.coordMap = info0.curBuf.coordMap)
    (hNsa : NonSelfAliased info0.curBuf → NonSelfAliased newCur)
    (hContSub : ∀ c, newCur.ContainsCoord c → info0.curBuf.ContainsCoord c ∧ newCur.backing = info0.curBuf.backing)
    (hFold : ∀ (d' : Nat), newCur.dims[d']?.map (·.foldFactor) = info0.curBuf.dims[d']?.map (·.foldFactor))
    (hExtMono : ∀ (d' : Nat) (dv dv' : DimVal), info0.curBuf.dims[d']? = some dv → newCur.dims[d']? = some dv' → dv'.extent ≤ dv.extent)
    (hDimNew : DimBoundedByBox newCur eCurBox) (hContIff : ∀ c, newCur.ContainsCoord c ↔ MathBuf.CoordInOptBox eCurBox c) :
    ∃ live' : LiveMap, EnterLoopInv ctx r i step parEnv (env.set b.sym (.buf newCur)) parLive live' done st (b.sym :: cropped) := by
  have hLP0 := h.hLiveProps b info0 hfb hLv0
  have hRS0 : info0.rootSym = ctx.al.forest.findRoot b.sym :=
    (h.hLiveSameBase b.sym infoPar0 info0 hPLv0 hLv0).1.trans (h.hInvPar.hLiveProps b infoPar0 hfb hPLv0).hRootSym
  have hNI0 := hRS0 ▸ hMut.1; have hNC0 := hRS0 ▸ hMut.2
  obtain ⟨hCurRk0, _, hCurFold0, hSlot11_0, hOutNsa0, hSelfCM0, _⟩ := hLP0.2.2.2.2.2.2.2 hNI0 hNC0
  obtain ⟨_, hNotUnc, hNotSh, _, _⟩ := fresh_above_resolved (mem_buffers_sym_lt_nextVarId ctx.ha.resolved_valid hInt.mem).2
  refine ⟨fun v => if v == b.sym then some { info0 with curBuf := newCur } else live v,
    h.setBuf hInt.mem hInt.notInput hInt.notConst (Or.inr ⟨info0, hLv0, fun c hc => (hContSub c hc).1, hNI0, hNC0, rfl⟩)
      (fun j _ hj _ => absurd (List.mem_of_getElem? hj) hInt.notOutput) ?_⟩
  intro info hLv1; simp only [beq_self_eq_true, ↓reduceIte, Option.some.injEq] at hLv1; subst info
  refine ⟨env_lookupBuf_set_same ..,
    by rw [env_lookupBuf_set_ne _ _ (inputSymForUse_ne_self_of_loopCrop h.hr1 h.hrLt hInt hProd hAncR hStPar)]; exact hLP0.2.1,
    fun nB uB hfnB huB => by rw [env_lookupBuf_set_ne _ _ (hNotUnc nB ((findNode?_eq_some_iff ctx.ha.nodes_nodup).mp hfnB).1 uB huB)]; exact hLP0.2.2.1 nB uB hfnB huB,
    fun hS hG shSym hSh => by rw [env_lookupBuf_set_ne _ _ (hNotSh b.sym shSym hSh)]; exact hLP0.2.2.2.1 hS hG shSym hSh,
    hBack.elim (fun h1 => h1 ▸ hLP0.2.2.2.2.1) Or.inr, hCM,
    fun c hc => let ⟨hO, hBkC⟩ := hContSub c hc; let ⟨hBkE, hcF, hME⟩ := hLP0.2.2.2.2.2.2.1 c hO
      ⟨hBkC.trans hBkE, hcF, by unfold BufferVal.toAllocCoord; rw [hCMap]; exact hME⟩,
    fun _ _ => ⟨hRank.trans hCurRk0, hNb,
      fun hNO d' dv' hdv' => by
        dsimp only at hdv'; have hd'Lt : d' < info0.curBuf.dims.length := by have := (List.getElem?_eq_some_iff.mp hdv').1; unfold BufferVal.rank at hRank; omega
        have hF := hFold d'; rw [hdv', List.getElem?_eq_getElem hd'Lt, Option.map_some, Option.map_some, Option.some.injEq] at hF
        exact hF.trans (hCurFold0 hNO d' info0.curBuf.dims[d'] (List.getElem?_eq_getElem hd'Lt)),
      fun d' dv' fi hdv' hDF hAnc => h.cropped_extent_le_fold hFind hInt.mem hInt.notInput hNotCropped hCurRk0 hSlot11_0 hCurB hEvCurB hRank hDimNew hExtMono d' dv' fi hdv' hDF (by simpa using hAnc),
      fun hO => hNsa (hOutNsa0 hO), fun hS => hCMap.trans (hSelfCM0 hS),
      fun _ => ⟨curBox, eCurBox, by simp [hCurB], curBounds_eval_agree h.hrLt hInt.mem hCurB (fun w hw => Env.set_ne env _ (buf_ne_of_okVarAtFoldScope ctx.hf h.hrLt hInt.mem hw)) hEvCurB, hContIff, hDimNew⟩⟩⟩

private theorem EnterLoopInv.cropDimStep_extOut {sa : ScopeAnalysis} {b : BufferExpr} {dim : Nat}
    (h : EnterLoopInv ctx r i step parEnv env parLive live done st cropped)
    (hFind : ctx.ap.findScope? r = some sa) (hb : b ∈ ctx.spec.buffers) (hfb : ctx.spec.findBuffer? b.sym = some b)
    (hDimLt : dim < b.dims.length) (hNotIn : b.sym ∉ ctx.spec.inputs) (hNotConst : b.constant.isNone = true)
    (hCropMem : (b.sym, dim) ∈ ctx.ap.resolved.loopCrops r) (hNotCropped : b.sym ∉ cropped) (hExtO : b.sym ∈ ctx.spec.outputs) :
    ∃ (srcBuf : BufferVal) (live' : LiveMap), env.lookupBuf b.sym = some srcBuf ∧
      EnterLoopInv ctx r i step parEnv (env.set b.sym (.buf (srcBuf.cropDim dim i (i + step - 1)))) parLive live' done st (b.sym :: cropped) := by
  have hv := ctx.ha.resolved_valid; obtain ⟨j0, hj0, hgj0⟩ := List.getElem_of_mem hExtO
  have hj0B : j0 < ctx.outBufs.length := by have := ctx.outBufs_len; omega
  obtain ⟨curOb0, hLk0, hRk0, hBkC0, hContP0, hNb0, hNsa0, hCM0, hInj0, hDom0⟩ :=
    h.hExtOut j0 b.sym ctx.outBufs[j0] (by rw [List.getElem?_eq_getElem hj0, hgj0]) (List.getElem?_eq_getElem hj0B)
  have hDimLtOb : dim < curOb0.dims.length := by
    have := ctx.hOutRank j0 b.sym b ctx.outBufs[j0] (by rw [List.getElem?_eq_getElem hj0, hgj0]) hfb (List.getElem?_eq_getElem hj0B); unfold BufferVal.rank at *; omega
  have hStr0 : curOb0.dims[dim].stride ≠ 0 := hNb0 _ (List.getElem_mem hDimLtOb)
  refine ⟨curOb0, live, hLk0, h.setBuf hb hNotIn hNotConst (Or.inl rfl) ?_ ?_⟩
  · intro j ob0 hj hob0
    have hjj : j = j0 := nodup_getElem?_inj (List.nodup_append.mp hv.ext_nodup).2.1 hj (by rw [List.getElem?_eq_getElem hj0, hgj0])
    subst j; rw [List.getElem?_eq_getElem hj0B, Option.some.injEq] at hob0; subst ob0
    refine ⟨_, env_lookupBuf_set_same .., (BufferVal.cropDim_rank ..).trans hRk0, (cropDim_backing_cases curOb0 dim i (i + step - 1)).elim (fun h1 => h1 ▸ hBkC0) Or.inr,
      fun c hc => let ⟨hBkE, hc0, hMapE⟩ := hContP0 c ((cropDim_containsCoord_iff hDimLtOb hStr0 i (i + step - 1) c).mp hc).1
        ⟨(cropDim_backing_eq_of_contains hDimLtOb hStr0 i (i + step - 1) hc).trans hBkE, hc0, by unfold BufferVal.toAllocCoord; rw [BufferVal.cropDim_coordMap]; exact hMapE⟩,
      cropDim_nonBroadcast hNb0 dim i (i + step - 1), cropDim_nonSelfAliased hNsa0 dim i (i + step - 1), coordMapInRange_cropDim hCM0 dim i (i + step - 1),
      fun id a hbk hg => injectiveStorage_cropDim (hInj0 id a hbk hg) hNb0 dim i (i + step - 1), fun hEx => ?_⟩
    obtain ⟨parBox, eParBox, hParB, hEvParB, hIffPar⟩ := by simpa only [hNotCropped, ↓reduceIte] using hDom0 hEx
    obtain ⟨curBox, pLo, pHi, hCurB, _, hEvCurB, hIffCur⟩ := h.eval_tiled_curBox hFind hb hNotIn hCropMem hParB hEvParB
    exact ⟨curBox, _, by simp [hCurB], curBounds_eval_agree h.hrLt hb hCurB (fun w hw => Env.set_ne env _ (buf_ne_of_okVarAtFoldScope ctx.hf h.hrLt hb hw)) hEvCurB,
      fun c => by rw [cropDim_containsCoord_iff hDimLtOb hStr0 i (i + step - 1) c, hIffPar c, hIffCur c]⟩
  · intro info hLv; obtain ⟨info0, hPL⟩ := h.parLive_some hLv; obtain ⟨_, hfb0, hInt0, _⟩ := h.hInvPar.hLiveSound b.sym info0 hPL
    exact False.elim (hInt0.notOutput (((findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb0).2.symm ▸ hExtO))

private theorem EnterLoopInv.cropDimStep_internal {sa : ScopeAnalysis} {b : BufferExpr} {f : Func} {dim : Nat}
    (h : EnterLoopInv ctx r i step parEnv env parLive live done st cropped)
    (hFind : ctx.ap.findScope? r = some sa) (hb : b ∈ ctx.spec.buffers) (hfb : ctx.spec.findBuffer? b.sym = some b)
    (hProd : ctx.spec.findProducer? b.sym = some f) (hDimLt : dim < b.dims.length)
    (hAncR : ctx.spec.loops.Ancestor r (ctx.ap.resolved.computeAt f.id))
    (hStPar : ctx.spec.loops.Ancestor (ctx.ap.resolved.storeAt b.sym) (ctx.spec.loops.parentOf r))
    (hNotIn : b.sym ∉ ctx.spec.inputs) (hNotConst : b.constant.isNone = true)
    (hCropMem : (b.sym, dim) ∈ ctx.ap.resolved.loopCrops r) (hNotCropped : b.sym ∉ cropped) (hNotOut : b.sym ∉ ctx.spec.outputs) :
    ∃ (srcBuf : BufferVal) (live' : LiveMap), env.lookupBuf b.sym = some srcBuf ∧
      EnterLoopInv ctx r i step parEnv (env.set b.sym (.buf (srcBuf.cropDim dim i (i + step - 1)))) parLive live' done st (b.sym :: cropped) := by
  have hInt : IsInternalBuf ctx.spec b := ⟨hb, hNotIn, hNotOut, hNotConst, by simp [hProd]⟩
  obtain ⟨infoPar0, hPLv0⟩ := Option.isSome_iff_exists.mp (h.hLCPar b hInt hStPar); obtain ⟨info0, hLv0⟩ := h.live_some hPLv0
  have hLP0 := h.hLiveProps b info0 hfb hLv0; have hMut := ctx.isMutableRoot_of_loopCrop h.hr1 h.hrLt hCropMem
  have hRS0 : info0.rootSym = ctx.al.forest.findRoot b.sym := (h.hLiveSameBase b.sym infoPar0 info0 hPLv0 hLv0).1.trans (h.hInvPar.hLiveProps b infoPar0 hfb hPLv0).hRootSym
  obtain ⟨hCurRk0, hCurNb0, _, _, _, _, hDomAll0⟩ := hLP0.2.2.2.2.2.2.2 (hRS0 ▸ hMut.1) (hRS0 ▸ hMut.2)
  have hDimLtCur : dim < info0.curBuf.dims.length := by unfold BufferVal.rank at hCurRk0; omega
  have hStr0 : info0.curBuf.dims[dim].stride ≠ 0 := hCurNb0 _ (List.getElem_mem hDimLtCur)
  obtain ⟨parBox, eParBox, hParB, hEvParB, hIffPar, hDimPar⟩ := by simpa only [hNotCropped, ↓reduceIte] using hDomAll0 ⟨f, hProd, hAncR⟩
  obtain ⟨curBox, pLo, pHi, hCurB, hGetEPar, hEvCurB, hIffCur⟩ := h.eval_tiled_curBox hFind hb hNotIn hCropMem hParB hEvParB
  have hDimNew : DimBoundedByBox (info0.curBuf.cropDim dim i (i + step - 1))
      (eParBox.set dim (some (max pLo i), some (min pHi (i + step - 1)))) := fun d' dv' lo? hi? hdv' hoi => by
    have hd'Lt : d' < info0.curBuf.dims.length := by have := (List.getElem?_eq_some_iff.mp hdv').1; have : (info0.curBuf.cropDim dim i (i + step - 1)).dims.length = info0.curBuf.dims.length := BufferVal.cropDim_rank ..; omega
    obtain ⟨_, _, hMono, hAtDim⟩ := cropDim_dim_props info0.curBuf dim i (i + step - 1) d'
    obtain ⟨hMinLe, hMaxLe, _⟩ := hMono info0.curBuf.dims[d'] dv' (List.getElem?_eq_getElem hd'Lt) hdv'
    by_cases hEqD : d' = dim
    · subst d'; rw [List.getElem?_set_self (List.getElem?_eq_some_iff.mp hGetEPar).1] at hoi; peel_monad at hoi; rcases hoi with ⟨rfl, rfl⟩
      obtain ⟨hPLo, hPHi⟩ := hDimPar dim info0.curBuf.dims[dim] (some pLo) (some pHi) (List.getElem?_eq_getElem hd'Lt) hGetEPar
      obtain ⟨hILo, hIHi⟩ := hAtDim rfl dv' hdv'; exact ⟨fun _ h => by cases h; have := hPLo pLo rfl; omega, fun _ h => by cases h; have := hPHi pHi rfl; omega⟩
    · obtain ⟨hPLo, hPHi⟩ := hDimPar d' info0.curBuf.dims[d'] lo? hi? (List.getElem?_eq_getElem hd'Lt) (by simpa [List.getElem?_set_ne (Ne.symm hEqD)] using hoi)
      exact ⟨fun lo hlo => Int.le_trans (hPLo lo hlo) hMinLe, fun hi hhi => Int.le_trans hMaxLe (hPHi hi hhi)⟩
  obtain ⟨live1, hEnt1⟩ := h.cropInternalBuf hFind hInt hfb hProd hAncR hStPar hNotCropped hMut hPLv0 hLv0 hCurB hEvCurB
    (BufferVal.cropDim_rank ..) (cropDim_nonBroadcast hCurNb0 dim i (i + step - 1)) (coordMapInRange_cropDim hLP0.2.2.2.2.2.1 dim i (i + step - 1))
    (cropDim_backing_cases info0.curBuf dim i (i + step - 1)) (BufferVal.cropDim_coordMap ..) (fun hO => cropDim_nonSelfAliased hO dim i (i + step - 1))
    (fun c hc => ⟨((cropDim_containsCoord_iff hDimLtCur hStr0 i (i + step - 1) c).mp hc).1, cropDim_backing_eq_of_contains hDimLtCur hStr0 i (i + step - 1) hc⟩)
    (fun d' => (cropDim_dim_props info0.curBuf dim i (i + step - 1) d').2.1)
    (fun d' dv dv' h1 h2 => ((cropDim_dim_props info0.curBuf dim i (i + step - 1) d').2.2.1 dv dv' h1 h2).2.2)
    hDimNew (fun c => by rw [cropDim_containsCoord_iff hDimLtCur hStr0 i (i + step - 1) c, hIffPar c, hIffCur c])
  exact ⟨info0.curBuf, live1, hLP0.1, hEnt1⟩

end EnterLoopHelpers

/-- Advance `EnterLoopInv` across one `.cropDim buf buf dim tile` step for `(buf, dim) ∈ loopCrops r`. -/
theorem EnterLoopInv.cropDimStep {ctx : SimCtx} {r : LoopRef} {i step : Int} {parEnv env : Env}
    {parLive live : LiveMap} {done : DonePred} {st : RuntimeState} {cropped : List Var}
    (h : EnterLoopInv ctx r i step parEnv env parLive live done st cropped)
    {sa : ScopeAnalysis} (hFind : ctx.ap.findScope? r = some sa)
    {buf : Var} {dim : Nat} (hCropMem : (buf, dim) ∈ ctx.ap.resolved.loopCrops r) (hNotCropped : buf ∉ cropped) :
    ∃ (srcBuf : BufferVal) (live' : LiveMap), env.lookupBuf buf = some srcBuf ∧
      EnterLoopInv ctx r i step parEnv (env.set buf (.buf (srcBuf.cropDim dim i (i + step - 1)))) parLive live' done st (buf :: cropped) := by
  have hv := ctx.ha.resolved_valid; obtain ⟨f, b, hProd, hfb, hDimLt, hAncR, hStPar, _⟩ := (hv.loopCrops_valid r h.hr1 h.hrLt).2.2 buf dim hCropMem
  rcases (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb with ⟨hbMem, rfl⟩
  obtain ⟨hfM, o, ho, hoEq⟩ := (findProducer?_some_iff hv.all_out_bufs_nodup).mp hProd
  have hNotIn : b.sym ∉ ctx.spec.inputs := fun hin => by obtain ⟨_, _, _, hNoP⟩ := hv.inputs_valid b.sym hin; exact hNoP f hfM o ho hoEq
  have hNotConst : b.constant.isNone = true := by cases hcb : b.constant <;> [rfl; exact absurd hoEq ((hv.buffers_disjoint_args_lets b hbMem).2.2 (by simp [hcb]) f hfM o ho)]
  by_cases hExtO : b.sym ∈ ctx.spec.outputs
  · exact h.cropDimStep_extOut hFind hbMem hfb hDimLt hNotIn hNotConst hCropMem hNotCropped hExtO
  · exact h.cropDimStep_internal hFind hbMem hfb hProd hDimLt hAncR hStPar hNotIn hNotConst hCropMem hNotCropped hExtO

/-- Advance `EnterLoopInv` across one `.cropBuffer n.sym n.sym curBox` step for mutable-rooted `n ∈ loopCropNodes ap r`. -/
theorem EnterLoopInv.cropBufStep {ctx : SimCtx} {r : LoopRef} {iterVal stepVal : Int} {parEnv env : Env}
    {parLive live : LiveMap} {done : DonePred} {st : RuntimeState} {cropped : List Var}
    (h : EnterLoopInv ctx r iterVal stepVal parEnv env parLive live done st cropped)
    {sa : ScopeAnalysis} (hFind : ctx.ap.findScope? r = some sa) {n : BufferNode} (hn : n ∈ loopCropNodes ctx.ap r)
    (hNotRo : ctx.al.isExtReadOnlyRoot n.sym = false) (hNotCropped : n.sym ∉ cropped)
    {curBox : BoxExpr} {eCurBox : List (Option Int × Option Int)} (hCurB : ctx.fp.curBoundsAt r n.sym = some curBox)
    (hEvCurB : evalPureBox ctx.opEnv.exprFns env curBox = .ok eCurBox) :
    ∃ (srcBuf : BufferVal) (live' : LiveMap), env.lookupBuf n.sym = some srcBuf ∧
      EnterLoopInv ctx r iterVal stepVal parEnv (env.set n.sym (.buf (srcBuf.cropBuffer eCurBox))) parLive live' done st (n.sym :: cropped) := by
  have hv := ctx.ha.resolved_valid; simp only [loopCropNodes, List.mem_filter, Bool.and_eq_true, Bool.not_eq_true'] at hn
  obtain ⟨hnMem, ⟨⟨⟨⟨⟨hni, hno⟩, hnc⟩, _⟩, hStParB⟩, hProdAncB⟩⟩ := hn; obtain ⟨hbMem, hbSym, hfn⟩ := mem_nodes_spec_buf ctx.ha hnMem
  have hnv := ctx.ha.nodeValid hbMem (hbSym.symm ▸ hfn); have hNotIn : n.expr.sym ∉ ctx.spec.inputs := fun hin => by have := hnv.isInput_eq; simp_all
  have hNotOut : n.expr.sym ∉ ctx.spec.outputs := fun hout => by have := hnv.isOutput_eq; simp_all
  have hConstNone : n.expr.constant.isNone = true := by have := hnv.isConstant_eq; cases hcb : n.expr.constant <;> simp_all
  cases hProd : ctx.spec.findProducer? n.sym with
  | none => rw [ctx.ha.spec_eq, hProd] at hProdAncB; simp at hProdAncB
  | some f =>
    rw [ctx.ha.spec_eq, hProd] at hProdAncB; have hParLt := Nat.lt_trans (LoopNest.parentOf_lt hv.tree_wf (Nat.ne_of_gt h.hr1) h.hrLt) h.hrLt
    have hAncR : ctx.spec.loops.Ancestor r (ctx.ap.resolved.computeAt f.id) :=
      (LoopNest.isAncestor_iff_Ancestor hv.tree_wf (hv.func_scopes_valid f ((findProducer?_some_iff hv.all_out_bufs_nodup).mp hProd).1).2.1).mp (by simpa [ctx.ha.spec_eq] using hProdAncB)
    have hStPar : ctx.spec.loops.Ancestor (ctx.ap.resolved.storeAt n.expr.sym) (ctx.spec.loops.parentOf r) :=
      hnv.storeAt_eq ▸ (LoopNest.isAncestor_iff_Ancestor hv.tree_wf hParLt).mp (by simpa [ctx.ha.spec_eq] using hStParB)
    have hInt : IsInternalBuf ctx.spec n.expr := ⟨hbMem, hNotIn, hNotOut, hConstNone, by simp [hbSym, hProd]⟩
    obtain ⟨infoPar0, hPLv0⟩ := Option.isSome_iff_exists.mp (h.hLCPar n.expr hInt hStPar); obtain ⟨info0, hLv0⟩ := h.live_some hPLv0
    have hfb := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hbMem, rfl⟩; have hLP0 := h.hLiveProps n.expr info0 hfb hLv0
    have hLPPar0 := h.hInvPar.hLiveProps n.expr infoPar0 hfb hPLv0; have hSame0 := h.hLiveSameBase n.expr.sym infoPar0 info0 hPLv0 hLv0
    have hRS0 : info0.rootSym = ctx.al.forest.findRoot n.sym := hSame0.1.trans (hbSym ▸ hLPPar0.hRootSym)
    have hMutN : IsMutableRoot ctx n.sym := (ctx.isExtReadOnlyRoot_false_iff (by rw [← hRS0, hSame0.1]; exact liveRoot_findBuffer?_isSome hLPPar0.hRoot)).mp hNotRo
    obtain ⟨hCurRk0, hCurNb0, _, _, _, _, hDomAll0⟩ := hLP0.2.2.2.2.2.2.2 (hRS0 ▸ hMutN.1) (hRS0 ▸ hMutN.2)
    obtain ⟨rawBox, curBox', hRawB, hCurB', _, hCurLen, _⟩ := ctx.hf.bounds_complete r h.hrLt n.expr hbMem
    rw [hbSym, hCurB, Option.some.injEq] at hCurB'; subst curBox'; obtain ⟨sfi, _, hSfi, _, _⟩ := ctx.hf.scopeFolds_complete r h.hr1 h.hrLt
    have hLenECur : eCurBox.length ≤ info0.curBuf.rank := by have := (evalPureBox_getElem?_ok hEvCurB).1; omega
    obtain ⟨hCBCont, hCBBack⟩ := cropBuffer_containsCoord_and_backing hLenECur fun d _ _ hd _ => by
      have hdLt : d < info0.curBuf.dims.length := Nat.lt_of_lt_of_le (List.getElem?_eq_some_iff.mp hd).1 hLenECur
      simpa [BufferVal.dim, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hdLt] using hCurNb0 _ (List.getElem_mem hdLt)
    obtain ⟨parBox, eParBox, hParB, hEvParB, hIffPar, _⟩ := by simpa only [hbSym, hNotCropped, ↓reduceIte] using hDomAll0 ⟨f, hbSym.symm ▸ hProd, hAncR⟩
    obtain ⟨parRaw, parBox', hParRaw, hParB', _⟩ := ctx.hf.bounds_complete (ctx.spec.loops.parentOf r) hParLt n.expr hbMem
    rw [hbSym, hParB, Option.some.injEq] at hParB'; subst parBox'
    have hCov := (ctx.hf.bounds_rel_parent r h.hr1 h.hrLt sa sfi hFind hSfi n.expr hbMem parRaw parBox rawBox curBox
      hParRaw (hbSym.symm ▸ hParB) hRawB (hbSym.symm ▸ hCurB)).cur_covers_parent hNotIn ctx.opEnv.exprFns env eCurBox eParBox hEvCurB hEvParB
    obtain ⟨live1, hEntNew⟩ := h.cropInternalBuf hFind hInt hfb (hbSym.symm ▸ hProd) hAncR hStPar (hbSym.symm ▸ hNotCropped) (hbSym.symm ▸ hMutN)
      hPLv0 hLv0 (hbSym.symm ▸ hCurB) hEvCurB (cropBuffer_rank ..) (cropBuffer_nonBroadcast hCurNb0 eCurBox)
      (coordMapInRange_cropBuffer hLP0.2.2.2.2.2.1 eCurBox) (cropBuffer_backing_cases info0.curBuf eCurBox) (cropBuffer_coordMap ..)
      (fun hO => cropBuffer_nonSelfAliased hO eCurBox) (fun c hc => ⟨((hCBCont c).mp hc).1, hCBBack c hc⟩)
      (fun d' => (cropBuffer_dim_props info0.curBuf eCurBox d').2.1)
      (fun d' dv dv' h1 h2 => ((cropBuffer_dim_props info0.curBuf eCurBox d').2.2.1 dv dv' h1 h2).2.2)
      (fun d' dv' lo? hi? hdv' hoi => (cropBuffer_dim_props info0.curBuf eCurBox d').2.2.2 lo? hi? dv' hoi hdv')
      (fun c => by rw [hCBCont c, hIffPar c]; exact ⟨fun p => p.2, fun hc => ⟨hCov c hc, hc⟩⟩)
    exact ⟨info0.curBuf, live1, hbSym ▸ hLP0.1, hbSym ▸ hEntNew⟩

/-- Skipping a read-only external-input / constant-rooted `n ∈ loopCropNodes` preserves `EnterLoopInv`. -/
theorem EnterLoopInv.skipExtReadOnlyStep {ctx : SimCtx} {r : LoopRef} {iterVal stepVal : Int} {parEnv env : Env}
    {parLive live : LiveMap} {done : DonePred} {st : RuntimeState} {cropped : List Var}
    (h : EnterLoopInv ctx r iterVal stepVal parEnv env parLive live done st cropped)
    {n : BufferNode} (hn : n ∈ loopCropNodes ctx.ap r) (hRo : ctx.al.isExtReadOnlyRoot n.sym = true) :
    EnterLoopInv ctx r iterVal stepVal parEnv env parLive live done st (n.sym :: cropped) := by
  simp only [loopCropNodes, List.mem_filter, Bool.and_eq_true, Bool.not_eq_true'] at hn
  have hNotOut : n.sym ∉ ctx.spec.outputs := fun hout => by have := (findNode?_basic ctx.hf (mem_nodes_spec_buf ctx.ha hn.1).2.2).isOutput_eq; simp_all
  refine ⟨h.hr1, h.hrLt, h.hInvPar, h.hLCPar, h.hAgR, h.hAgFoldFresh, h.hLV, h.hStep, h.hLB, h.hHoist, h.hExtIn, h.hConst,
    h.hExtOutClones, h.hLiveDom, h.hLiveSameBase,
    fun j v ob0 hj hob0 => let ⟨cOb, p1, p2, p3, p4, p5, p6, p7, p8, hD⟩ := h.hExtOut j v ob0 hj hob0
      ⟨cOb, p1, p2, p3, p4, p5, p6, p7, p8, fun hEx => by simpa [show v ≠ n.sym from fun hEq => hNotOut (hEq ▸ List.mem_of_getElem? hj)] using hD hEx⟩,
    fun b info hfb hLv => let ⟨p1, p2, p3, p4, p5, p6, p7, pMut⟩ := h.hLiveProps b info hfb hLv
      ⟨p1, p2, p3, p4, p5, p6, p7, fun hNI hNC => by
        by_cases hEq : b.sym = n.sym
        · obtain ⟨info0, hPL⟩ := h.parLive_some hLv; have hSame := h.hLiveSameBase _ _ _ hPL hLv; have hLP0 := h.hInvPar.hLiveProps _ _ hfb hPL
          have hRS : info.rootSym = ctx.al.forest.findRoot n.sym := hSame.1.trans (hEq ▸ hLP0.hRootSym)
          exact absurd ((ctx.isExtReadOnlyRoot_false_iff (by rw [← hRS, hSame.1]; exact liveRoot_findBuffer?_isSome hLP0.hRoot)).mpr ⟨hRS ▸ hNI, hRS ▸ hNC⟩) (by simp [hRo])
        · obtain ⟨q1, q2, q3, q4, q5, q6, q7⟩ := pMut hNI hNC
          exact ⟨q1, q2, q3, fun d dv fi hdv hDF hAnc => q4 d dv fi hdv hDF (by simpa [hEq] using hAnc), q5, q6, fun hEx => by simpa [hEq] using q7 hEx⟩⟩⟩

/-- Reindex `EnterLoopInv` along any list with identical membership. -/
theorem EnterLoopInv.congr_cropped {ctx : SimCtx} {r : LoopRef} {iterVal stepVal : Int} {parEnv env : Env}
    {parLive live : LiveMap} {done : DonePred} {st : RuntimeState} {c₁ c₂ : List Var}
    (h : EnterLoopInv ctx r iterVal stepVal parEnv env parLive live done st c₁) (hIff : ∀ v, v ∈ c₂ ↔ v ∈ c₁) :
    EnterLoopInv ctx r iterVal stepVal parEnv env parLive live done st c₂ :=
  ⟨h.hr1, h.hrLt, h.hInvPar, h.hLCPar, h.hAgR, h.hAgFoldFresh, h.hLV, h.hStep, h.hLB, h.hHoist, h.hExtIn, h.hConst,
    h.hExtOutClones, h.hLiveDom, h.hLiveSameBase,
    fun j v ob0 hj hob0 => let ⟨cOb, p1, p2, p3, p4, p5, p6, p7, p8, hD⟩ := h.hExtOut j v ob0 hj hob0
      ⟨cOb, p1, p2, p3, p4, p5, p6, p7, p8, fun hEx => by simpa only [hIff v] using hD hEx⟩,
    fun b info hfb hLv => let ⟨p1, p2, p3, p4, p5, p6, p7, pMut⟩ := h.hLiveProps b info hfb hLv
      ⟨p1, p2, p3, p4, p5, p6, p7, fun hNI hNC => let ⟨q1, q2, q3, q4, q5, q6, q7⟩ := pMut hNI hNC
        ⟨q1, q2, q3, fun d dv fi hdv hDF hAnc => q4 d dv fi hdv hDF (by simpa only [hIff b.sym] using hAnc),
         q5, q6, fun hEx => by simpa only [hIff b.sym] using q7 hEx⟩⟩⟩

/-! #### Promotion from `EnterLoopInv` to `SimInv` -/

section EnterLoopPromote

variable {ctx : SimCtx} {r : LoopRef} {iterVal stepVal : Int} {parEnv env : Env}
  {parLive live : LiveMap} {done : DonePred} {st : RuntimeState} {cropped : List Var}

private theorem EnterLoopInv.to_liveRootValid {b : BufferExpr} {info0 info : LiveBufInfo}
    (h : EnterLoopInv ctx r iterVal stepVal parEnv env parLive live done st cropped)
    (hfb : ctx.spec.findBuffer? b.sym = some b) (hPL : parLive b.sym = some info0) (hLv : live b.sym = some info) :
    LiveRootValid ctx live env st b info := by
  obtain ⟨hRS, hRB, hDims, hRBuf, hTR, _, _, _, hSh, hFull, _, hRoCur⟩ := h.hLiveSameBase b.sym info0 info hPL hLv
  have hLPPar := h.hInvPar.hLiveProps b info0 hfb hPL; have hLPEnt := h.hLiveProps b info hfb hLv
  obtain ⟨_, _, _, hStAncPar⟩ := h.hInvPar.hLiveSound b.sym info0 hPL
  cases hLPPar.hRoot with
  | internal rb rInfo0 id hR =>
    obtain ⟨rInfo1, hLvR1⟩ := h.live_some hR.live_root
    obtain ⟨_, hR1RB, hR1Dims, _, _, _, hR1El, hR1Sg, hR1Sh, _, _, _⟩ := h.hLiveSameBase info0.rootSym rInfo0 rInfo1 hR.live_root hLvR1
    refine .internal rb rInfo1 id
      ⟨hRS ▸ hR.findBuffer, hR.isInternal, hRS ▸ hLvR1, hRB.trans hR.rootBacking_eq, hR1RB.trans hR.rInfo_rootBacking_eq,
       hDims.trans (hR.allocDims_eq.trans hR1Dims.symm), hRBuf.trans (hR.rootBuf_eq.trans hR1Sh.symm), hR.id_ge, hR.id_lt,
       let ⟨a, hg, hal, had, hel, hsg⟩ := hR.alloc_alive; ⟨a, hg, hal, had.trans hDims.symm, hel.trans hR1El.symm, hsg.trans hR1Sg.symm⟩,
       hR1Sh ▸ hR.sharedBuf_backing, hR1Sh ▸ hDims ▸ hR.sharedBuf_dims, hR1Sh ▸ hR.sharedBuf_rank,
       hR1Sh ▸ hR.sharedBuf_coordMap, hR1Sh ▸ hR.sharedBuf_nonBroadcast, hDims ▸ hR.allocDims_props,
       fun hSelf => Option.some.inj (by rw [← hLvR1, ← hSelf.trans hRS, hLv]),
       fun hSelf hG => by
         obtain ⟨shSym, pBox, ePBox, hShSym, _, hPB, hEvPB0, hShIff, hShDim⟩ := hR.self_grown (hSelf.trans hRS) hG
         obtain ⟨_, pBox', _, hGV⟩ := ctx.hal.grown_valid b.sym hG; have hPB' := hGV.physBounds; rw [hPB, Option.some.injEq] at hPB'; subst pBox'
         exact ⟨shSym, pBox, ePBox, hShSym, hLPEnt.2.2.2.1 hSelf hG shSym hShSym, hPB,
           (evalPureBox_agreeOn_foldScope ((findNode?_basic ctx.hf hGV.findNode).storeAt_eq ▸ hGV.boxSafe)
             fun v hvA => h.hAgPar v (okVarAtFoldScope_mono ctx.ha.spec_eq hStAncPar hvA)).trans hEvPB0, hSh ▸ hShIff, hSh ▸ hShDim⟩,
       fun hSelf hNG => hSh.trans ((hR.self_notGrown (hSelf.trans hRS) hNG).trans hFull.symm)⟩
  | extOut j ob0 hR => exact .extOut j ob0 ⟨hRS ▸ hR.output_at, hR.outBuf_at, hRB.trans hR.rootBacking_eq, hRBuf.trans hR.rootBuf_eq, hDims ▸ hR.allocDims_eq⟩
  | extIn i ib hR => exact .extIn i ib ⟨hRS ▸ hR.input_at, hR.inBuf_at, hRB.trans hR.rootBacking_eq, hRBuf.trans hR.rootBuf_eq, hFull.trans hR.fullBuf_eq,
      (hRoCur (Or.inl (List.mem_of_getElem? hR.input_at))).trans hR.curBuf_eq, hTR ▸ hR.toRoot_eq, hFull ▸ hR.full_rank⟩
  | constBuf rb cb hR => exact .constBuf rb cb ⟨hRS ▸ hR.findBuffer, hR.constant_eq, hR.dims_le, hRB.trans hR.rootBacking_eq, hRBuf.trans hR.rootBuf_eq,
      (hRoCur (Or.inr ⟨rb, hR.findBuffer, by simp [hR.constant_eq]⟩)).trans (hR.curBuf_eq.trans hFull.symm),
      hFull ▸ hR.fullBuf_backing, hTR ▸ hR.toRoot_len, hFull ▸ hTR ▸ hR.full_contains_iff,
      hFull ▸ hTR ▸ hR.full_toAllocCoord, hFull ▸ hR.full_rank, hFull ▸ hR.full_nonBroadcast⟩

private theorem EnterLoopInv.to_mutableBufValid {b : BufferExpr} {info0 info : LiveBufInfo}
    (h : EnterLoopInv ctx r iterVal stepVal parEnv env parLive live done st cropped)
    (hbCropped : (∃ f, ctx.spec.findProducer? b.sym = some f ∧ ctx.spec.loops.Ancestor r (ctx.ap.resolved.computeAt f.id)) → b.sym ∈ cropped)
    (hfb : ctx.spec.findBuffer? b.sym = some b) (hPL : parLive b.sym = some info0) (hLv : live b.sym = some info)
    (hNI : info.rootSym ∉ ctx.spec.inputs) (hNC : ∀ rb, ctx.spec.findBuffer? info.rootSym = some rb → rb.constant.isNone = true) :
    MutableBufValid ctx r env b info := by
  have hv := ctx.ha.resolved_valid; have hbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
  have hParLt := Nat.lt_trans (LoopNest.parentOf_lt hv.tree_wf (Nat.ne_of_gt h.hr1) h.hrLt) h.hrLt
  obtain ⟨hRS, _, _, hRBuf, hTR, hDO, _, _, _, hFull, _, _⟩ := h.hLiveSameBase b.sym info0 info hPL hLv
  obtain ⟨b', hfb', hInt', hStAncPar⟩ := h.hInvPar.hLiveSound b.sym info0 hPL
  have hInt : IsInternalBuf ctx.spec b := Option.some.inj (hfb'.symm.trans hfb) ▸ hInt'
  have hMutPar := (h.hInvPar.hLiveProps b info0 hfb hPL).hMutable (hRS ▸ hNI) (hRS ▸ hNC)
  obtain ⟨allocBox, eAllocB, hAlBox, hEvAlPar, hAlIff, hAlDim⟩ := hMutPar.allocBox_ok
  obtain ⟨hCurRk, hCurNb, hCurFold, hSlot11Ent, hOutNsaCur, hSelfCMCur, _⟩ := (h.hLiveProps b info hfb hLv).2.2.2.2.2.2.2 hNI hNC
  exact ⟨hFull ▸ hMutPar.full_rank, hCurRk, hFull ▸ hMutPar.full_nonBroadcast, hCurNb,
    hTR ▸ hRBuf ▸ hMutPar.toRoot_len, hTR ▸ hMutPar.toRoot_congr, hTR ▸ hMutPar.toRoot_inj,
    ⟨allocBox, eAllocB, hAlBox, by
      obtain ⟨box', _, hbox', _, _, _, hSafe, _⟩ := ctx.hf.bounds_complete _ (LoopNest.Ancestor_lt_size hv.tree_wf hParLt hStAncPar) b hbM.1
      rw [hAlBox, Option.some.injEq] at hbox'; subst box'
      exact (evalPureBox_agreeOn_foldScope hSafe fun v hvA => h.hAgPar v (okVarAtFoldScope_mono ctx.ha.spec_eq hStAncPar hvA)).trans hEvAlPar,
      hFull ▸ hAlIff, hFull ▸ hAlDim⟩, hRS ▸ hFull ▸ hMutPar.full_foldFactor, hCurFold,
    fun d dv fi hdv hDF hAncFi => by
      by_cases hFiR : fi.loopRef = r
      · obtain ⟨prod, hProd⟩ := Option.isSome_iff_exists.mp hInt.hasProducer; obtain ⟨_, _, hFV⟩ := ctx.hf.dimFoldValid hbM.1 hDF
        exact hSlot11Ent d dv fi hdv hDF (by simpa [hbCropped ⟨prod, hProd, hFiR ▸ hFV.anc_computeAt prod hProd⟩] using hAncFi)
      · by_cases hbC : b.sym ∈ cropped <;> exact hSlot11Ent d dv fi hdv hDF (by simp [hbC, hAncFi, (LoopNest.Ancestor_parentOf_of_ne hFiR hAncFi).2]),
    fun hO => ⟨hFull ▸ (hMutPar.extOut_nsa hO).1, hOutNsaCur hO⟩, hRS ▸ hDO ▸ hFull ▸ hMutPar.diag_valid,
    fun hS => ⟨hFull ▸ (hMutPar.self_root (hS.trans hRS)).1, hSelfCMCur hS, hTR ▸ (hMutPar.self_root (hS.trans hRS)).2.2⟩⟩

private theorem EnterLoopInv.to_liveBufValid {b : BufferExpr} {info : LiveBufInfo}
    (h : EnterLoopInv ctx r iterVal stepVal parEnv env parLive live done st cropped)
    (hAllInt : ∀ b, IsInternalBuf ctx.spec b → (parLive b.sym).isSome = true →
      (∃ f, ctx.spec.findProducer? b.sym = some f ∧ ctx.spec.loops.Ancestor r (ctx.ap.resolved.computeAt f.id)) → b.sym ∈ cropped)
    (hfb : ctx.spec.findBuffer? b.sym = some b) (hLv : live b.sym = some info) :
    LiveBufValid ctx r env live done st b info := by
  obtain ⟨info0, hPL⟩ := h.parLive_some hLv; obtain ⟨hRS, hRB, _, hRBuf, hTR, _, _, _, _, hFull, _, _⟩ := h.hLiveSameBase b.sym info0 info hPL hLv
  have hLPPar := h.hInvPar.hLiveProps b info0 hfb hPL; have hLPEnt := h.hLiveProps b info hfb hLv
  obtain ⟨_, hfb', hInt', _⟩ := h.hInvPar.hLiveSound b.sym info0 hPL; have hbCropped := hAllInt b (Option.some.inj (hfb'.symm.trans hfb) ▸ hInt') (by simp [hPL])
  exact ⟨hRS.trans hLPPar.hRootSym, h.to_liveRootValid hfb hPL hLv, hLPEnt.1, hLPEnt.2.1, hLPEnt.2.2.1,
    hFull ▸ hRB ▸ hLPPar.hFullBacking, hLPEnt.2.2.2.2.1, hFull ▸ hLPPar.hFullCM, hLPEnt.2.2.2.2.2.1,
    hFull ▸ hRB ▸ hRBuf ▸ hTR ▸ hLPPar.hFullToRoot,
    fun rInfo hLvR hNotFP c hc => let ⟨rInfo0, hPLR⟩ := h.parLive_some hLvR
      by rw [(h.hLiveSameBase info.rootSym rInfo0 rInfo hPLR hLvR).2.2.2.2.2.2.2.2.2.1, hTR]; exact hLPPar.hInRootOrig rInfo0 (hRS ▸ hPLR) hNotFP c (hFull ▸ hc),
    hLPEnt.2.2.2.2.2.2.1, fun hNI hNC => h.to_mutableBufValid hbCropped hfb hPL hLv hNI hNC,
    fun hEx hNI hNC => by simpa [hbCropped hEx] using (hLPEnt.2.2.2.2.2.2.2 hNI hNC).2.2.2.2.2.2 hEx,
    fun p tr hPO => let hEM := hLPPar.hEdgeMap p tr hPO
      ⟨hEM.pNode_exists, hEM.offsets_eval, hEM.slice_eval, fun hPF hOff hSl =>
        (hEM.toRoot_eq hPF hOff hSl).elim
          (fun ⟨pInfo0, hLvP0, hTR0⟩ => let ⟨pInfo1, hLvP1⟩ := h.live_some hLvP0
            Or.inl ⟨pInfo1, hLvP1, fun c => by rw [hTR, (h.hLiveSameBase p pInfo0 pInfo1 hLvP0 hLvP1).2.2.2.2.1]; exact hTR0 c⟩)
          (fun ⟨hLvP0, hPR, hTR0⟩ => Or.inr ⟨by cases h1 : live p <;> [rfl; (have := h.hLiveDom p; simp [h1, hLvP0] at this)],
            hPR.trans hRS.symm, fun c => by rw [hTR]; exact hTR0 c⟩)⟩,
    fun mb mbRoot hmb hmbR => let hTV := hLPPar.hTreeVal mb mbRoot hmb (hRS ▸ hmbR)
      ⟨hRS ▸ hFull ▸ hTR ▸ hTV.mut_notFwdPad, hRS ▸ hFull ▸ hTV.extRo_all, hRS ▸ hFull ▸ hTV.extRo_box0,
       fun p tr hPO hFwd hPad => let ⟨rInfo0, hLvR0, hEq0⟩ := hTV.fwdPad p tr hPO hFwd hPad; let ⟨rInfo1, hLvR1⟩ := h.live_some hLvR0
         ⟨rInfo1, hRS ▸ hLvR1, fun c hcF hcR => by rw [hTR]; exact hEq0 c (hFull ▸ hcF) ((h.hLiveSameBase info0.rootSym rInfo0 rInfo1 hLvR0 hLvR1).2.2.2.2.2.2.2.2.2.1 ▸ hTR ▸ hcR)⟩⟩,
    fun mb hmb => let hVD := hLPPar.hValDone mb hmb; ⟨hRS ▸ hFull ▸ hVD.unfolded_cell, hFull ▸ hVD.done_cell⟩⟩

end EnterLoopPromote

/-- Promote a finished `EnterLoopInv` to a full `SimInv ctx r env live done st` + `LiveBeforeScope ctx r live`. -/
theorem EnterLoopInv.to_simInv {ctx : SimCtx} {r : LoopRef} {iterVal stepVal : Int} {parEnv env : Env}
    {parLive live : LiveMap} {done : DonePred} {st : RuntimeState} {cropped : List Var}
    (h : EnterLoopInv ctx r iterVal stepVal parEnv env parLive live done st cropped)
    (hAllCropped :
      (∀ v ∈ ctx.spec.outputs, (∃ f, ctx.spec.findProducer? v = some f ∧ ctx.spec.loops.Ancestor r (ctx.ap.resolved.computeAt f.id)) → v ∈ cropped) ∧
      (∀ b, IsInternalBuf ctx.spec b → (parLive b.sym).isSome = true →
        (∃ f, ctx.spec.findProducer? b.sym = some f ∧ ctx.spec.loops.Ancestor r (ctx.ap.resolved.computeAt f.id)) → b.sym ∈ cropped)) :
    SimInv ctx r env live done st ∧ LiveBeforeScope ctx r live := by
  have hLBS_par := liveBeforeScope_of_parent h.hr1 h.hrLt h.hInvPar h.hLCPar
  refine ⟨⟨h.hrLt, h.hInvPar.hHeapLen, h.hInvPar.hFrame, h.hAg0, h.hAncLV, h.hHoist, h.hExtIn, h.hConst, h.hExtOutClones,
    fun j v ob0 hj hob0 =>
      let ⟨curOb, hLk, hRk, hBkC, hContP, hNb, hNsa, hCM, hInj, hDom⟩ := h.hExtOut j v ob0 hj hob0
      let ⟨_, hEOPar⟩ := h.hInvPar.hExtOut j v ob0 hj hob0
      ⟨curOb, ⟨hLk, hRk, hBkC, hContP, hNb, hNsa, hCM, hInj, fun hEx => by simpa [hAllCropped.1 v (List.mem_of_getElem? hj) hEx] using hDom hEx, hEOPar.done_ok⟩⟩,
    fun v info hLv => let ⟨info0, hPL⟩ := h.parLive_some hLv; let ⟨b, hfb, hInt, hStAnc⟩ := h.hInvPar.hLiveSound v info0 hPL
      ⟨b, hfb, hInt, LoopNest.Ancestor.step (Nat.ne_of_gt h.hr1) hStAnc⟩,
    fun b info hfb hLv => h.to_liveBufValid hAllCropped.2 hfb hLv,
    fun v₁ v₂ i₁ i₂ hRootNe hNotBothIn h1 h2 => by
      obtain ⟨j1, hp1⟩ := h.parLive_some h1; obtain ⟨j2, hp2⟩ := h.parLive_some h2
      rw [(h.hLiveSameBase v₁ j1 i₁ hp1 h1).2.1, (h.hLiveSameBase v₂ j2 i₂ hp2 h2).2.1]
      exact h.hInvPar.hLiveDisj v₁ v₂ j1 j2 hRootNe hNotBothIn hp1 hp2⟩,
    ⟨fun b hb hne hAnc => by rw [h.hLiveDom]; exact hLBS_par.1 b hb hne hAnc,
     fun b hStEq => by cases hLv : live b.sym <;> [rfl; (have := h.hLiveDom b.sym; simp [hLv, hLBS_par.2 b hStEq] at this)]⟩⟩

/-! #### Unified `StmtSpec` Combinators for `loopCrops` and `emitLoopCrops` -/

/-- Unified `StmtSpec` for a single `.cropDim buf buf dim tile body` step under `EnterLoopInv`. -/
theorem cropDim_enter_spec {ctx : SimCtx} {r : LoopRef} {i step : Int} {sa : ScopeAnalysis}
    {parEnv env : Env} {parLive live : LiveMap} {done : DonePred} {st : RuntimeState} {cropped : List Var}
    {buf : Var} {dim : Nat} {body : Stmt} {Post : RuntimeState → Prop}
    (hFind : ctx.ap.findScope? r = some sa) (hCropMem : (buf, dim) ∈ ctx.ap.resolved.loopCrops r) (hNotCropped : buf ∉ cropped)
    (hEnt : EnterLoopInv ctx r i step parEnv env parLive live done st cropped)
    (hBody : ∀ env' live', EnterLoopInv ctx r i step parEnv env' parLive live' done st (buf :: cropped) → StmtSpec ctx env' st body Post) :
    StmtSpec ctx env st (.cropDim buf buf dim ⟨some (.var sa.loopVar), some (.sub (.add (.var sa.loopVar) sa.step) (.const 1))⟩ body) Post := by
  obtain ⟨_, _, hScV⟩ := ctx.ha.scopeValid_of_find hEnt.hr1 hEnt.hrLt hFind
  obtain ⟨_, live1, hLk, hEnt1⟩ := hEnt.cropDimStep hFind hCropMem hNotCropped
  have hTileEv : ∀ defIv, evalIntervalExprWithDefault ctx.rtEnv.exprFns (fun _ => true) env st
      ⟨some (.var sa.loopVar), some (.sub (.add (.var sa.loopVar) sa.step) (.const 1))⟩ defIv = .ok (⟨i, i + step - 1⟩, st) := by
    rw [ctx.hRef.exprFns_eq]; exact (evalTileInterval_ok hScV.step_safe.1 (hScV.loopVar_eq.symm ▸ hEnt.hLV) (hEnt.hStep sa hFind).1).1
  exact ⟨fun st' hEv => by cases hEv with | cropDim hLk' hEvIv hB =>
      rw [hLk] at hLk'; rw [hTileEv _] at hEvIv; peel_monad at hLk' hEvIv; rcases hEvIv with ⟨rfl, rfl⟩; subst hLk'; exact (hBody _ live1 hEnt1).sound st' hB,
    fun cctx => let ⟨st', hvB⟩ := (hBody _ live1 hEnt1).complete cctx; ⟨st', EvalStmtValid.cropDim hLk (hTileEv _) hvB⟩⟩

/-- Unified `StmtSpec` for folding `.cropDim` over any `crops` subset of `ctx.ap.resolved.loopCrops r`. -/
theorem loopCrops_enter_spec {ctx : SimCtx} {r : LoopRef} {i step : Int} {sa : ScopeAnalysis} {body : Stmt} {Post : RuntimeState → Prop}
    (hFind : ctx.ap.findScope? r = some sa) :
    ∀ (crops : List (Var × Nat)) {parEnv env : Env} {parLive live : LiveMap} {done : DonePred} {st : RuntimeState} {cropped : List Var},
      (∀ p ∈ crops, p ∈ ctx.ap.resolved.loopCrops r) → (crops.map Prod.fst).Nodup → (∀ p ∈ crops, p.1 ∉ cropped) →
      EnterLoopInv ctx r i step parEnv env parLive live done st cropped →
      (∀ env' live', EnterLoopInv ctx r i step parEnv env' parLive live' done st (crops.map Prod.fst ++ cropped) → StmtSpec ctx env' st body Post) →
      StmtSpec ctx env st (crops.foldr (fun (buf, dim) acc =>
        .cropDim buf buf dim ⟨some (.var sa.loopVar), some (.sub (.add (.var sa.loopVar) sa.step) (.const 1))⟩ acc) body) Post
  | [], _, env, _, live, _, _, _, _, _, _, hEnt, hBody => hBody env live (by simpa using hEnt)
  | (_, _) :: rest, _, _, _, _, _, _, _, hSub, hNd, hNotIn, hEnt, hBody => by
    obtain ⟨hNotInR, hNdR⟩ := List.nodup_cons.mp hNd
    exact cropDim_enter_spec hFind (hSub _ List.mem_cons_self) (hNotIn _ List.mem_cons_self) hEnt fun _ _ hEnt1 =>
      loopCrops_enter_spec hFind rest (fun p hp => hSub p (List.mem_cons_of_mem _ hp)) hNdR
        (fun p hp => by simp only [List.mem_cons, not_or]; exact ⟨fun hEq => hNotInR (List.mem_map.mpr ⟨p, hp, hEq⟩), hNotIn p (List.mem_cons_of_mem _ hp)⟩)
        hEnt1 fun env' live' hEnt' => hBody env' live' (hEnt'.congr_cropped fun _ => by simp [or_left_comm])

/-- Unified `StmtSpec` for a single `n ∈ loopCropNodes ctx.ap r` step of `emitLoopCrops`. -/
theorem emitLoopCrops_node_spec {ctx : SimCtx} {r : LoopRef} {iterVal stepVal : Int} {sa : ScopeAnalysis}
    {parEnv env : Env} {parLive live : LiveMap} {done : DonePred} {st : RuntimeState} {cropped : List Var}
    {n : BufferNode} {body : Stmt} {Post : RuntimeState → Prop}
    (hFind : ctx.ap.findScope? r = some sa) (hn : n ∈ loopCropNodes ctx.ap r) (hNotCropped : n.sym ∉ cropped)
    (hEnt : EnterLoopInv ctx r iterVal stepVal parEnv env parLive live done st cropped)
    (hBody : ∀ env' live', EnterLoopInv ctx r iterVal stepVal parEnv env' parLive live' done st (n.sym :: cropped) → StmtSpec ctx env' st body Post) :
    StmtSpec ctx env st (if ctx.al.isExtReadOnlyRoot n.sym then body
      else match ctx.fp.curBoundsAt r n.sym with | some curBox => .cropBuffer n.sym n.sym curBox body | none => body) Post := by
  obtain ⟨hbMem, hbSym, hfn⟩ := mem_nodes_spec_buf ctx.ha (List.mem_filter.mp hn).1
  cases hRo : ctx.al.isExtReadOnlyRoot n.sym with
  | true => simpa [hRo] using hBody env live (hEnt.skipExtReadOnlyStep hn hRo)
  | false =>
    obtain ⟨_, curBox, _, hCurB, _, _, _, hCurSafe, _⟩ := ctx.hf.bounds_complete r hEnt.hrLt n.expr hbMem
    simp only [Bool.false_eq_true, ↓reduceIte, hbSym ▸ hCurB]
    refine ⟨fun st' hEv => by cases hEv with | cropBuffer hLk hEvList hB =>
        obtain ⟨hEvPure, rfl⟩ := (evalOptIntervalList_of_pure_ok_iff (boxSafe_true_of_foldScope hCurSafe)).mp hEvList
        obtain ⟨_, live1, hLk1, hEnt1⟩ := hEnt.cropBufStep hFind hn hRo hNotCropped (hbSym ▸ hCurB) (ctx.hRef.exprFns_eq ▸ hEvPure)
        rw [hLk1, Option.some.injEq] at hLk; subst hLk; exact (hBody _ live1 hEnt1).sound st' hB,
      fun cctx => by
        have hnc : n.expr.constant.isNone = true := by
          have hF := (List.mem_filter.mp hn).2; simp_bool at hF; have hC := (ctx.ha.nodeValid hbMem (hbSym ▸ hfn)).isConstant_eq
          rw [hF.1.1.1.2] at hC; cases hcb : n.expr.constant <;> simp [hcb] at hC ⊢
        obtain ⟨eCurBox, hEvCurB⟩ := cctx.evalCurBounds_ok_env hEnt.hrLt hEnt.hAg0 hEnt.foldIntEnv hbMem hnc hCurB
        obtain ⟨_, live1, hLk1, hEnt1⟩ := hEnt.cropBufStep hFind hn hRo hNotCropped (hbSym ▸ hCurB) hEvCurB
        exact let ⟨st', hvB⟩ := (hBody _ live1 hEnt1).complete cctx
          ⟨st', EvalStmtValid.cropBuffer hLk1 (by rw [ctx.hRef.exprFns_eq]; exact (evalOptIntervalList_of_pure_ok_iff (boxSafe_true_of_foldScope hCurSafe)).mpr ⟨hEvCurB, rfl⟩) hvB⟩⟩

/-- Unified `StmtSpec` for the `emitLoopCrops` fold over any `nodes` subset of `loopCropNodes ctx.ap r`. -/
theorem emitLoopCrops_fold_spec {ctx : SimCtx} {r : LoopRef} {iterVal stepVal : Int} {sa : ScopeAnalysis} {body : Stmt} {Post : RuntimeState → Prop}
    (hFind : ctx.ap.findScope? r = some sa) :
    ∀ (nodes : List BufferNode) {parEnv env : Env} {parLive live : LiveMap} {done : DonePred} {st : RuntimeState} {cropped : List Var},
      (∀ n ∈ nodes, n ∈ loopCropNodes ctx.ap r) → (nodes.map (·.sym)).Nodup → (∀ n ∈ nodes, n.sym ∉ cropped) →
      EnterLoopInv ctx r iterVal stepVal parEnv env parLive live done st cropped →
      (∀ env' live', EnterLoopInv ctx r iterVal stepVal parEnv env' parLive live' done st (nodes.map (·.sym) ++ cropped) → StmtSpec ctx env' st body Post) →
      StmtSpec ctx env st (nodes.foldr (fun n acc =>
        if ctx.al.isExtReadOnlyRoot n.sym then acc
        else match ctx.fp.curBoundsAt r n.sym with | some curBox => .cropBuffer n.sym n.sym curBox acc | none => acc) body) Post
  | [], _, env, _, live, _, _, _, _, _, _, hEnt, hBody => hBody env live (by simpa using hEnt)
  | _ :: rest, _, _, _, _, _, _, _, hSub, hNd, hNotIn, hEnt, hBody => by
    obtain ⟨hNotInR, hNdR⟩ := List.nodup_cons.mp hNd
    exact emitLoopCrops_node_spec hFind (hSub _ List.mem_cons_self) (hNotIn _ List.mem_cons_self) hEnt fun _ _ hEnt1 =>
      emitLoopCrops_fold_spec hFind rest (fun m hm => hSub m (List.mem_cons_of_mem _ hm)) hNdR
        (fun m hm => by simp only [List.mem_cons, not_or]; exact ⟨fun hEq => hNotInR (List.mem_map.mpr ⟨m, hm, hEq⟩), hNotIn m (List.mem_cons_of_mem _ hm)⟩)
        hEnt1 fun env' live' hEnt' => hBody env' live' (hEnt'.congr_cropped fun _ => by simp [or_left_comm])

/-- Unified `StmtSpec` for `emitLoopCrops ctx.al r body` under `EnterLoopInv`. -/
theorem emitLoopCrops_spec {ctx : SimCtx} {r : LoopRef} {iterVal stepVal : Int} {sa : ScopeAnalysis}
    {parEnv env : Env} {parLive live : LiveMap} {done : DonePred} {st : RuntimeState} {cropped : List Var}
    {body : Stmt} {Post : RuntimeState → Prop}
    (hFind : ctx.ap.findScope? r = some sa) (hDisj : ∀ n ∈ loopCropNodes ctx.ap r, n.sym ∉ cropped)
    (hEnt : EnterLoopInv ctx r iterVal stepVal parEnv env parLive live done st cropped)
    (hBody : ∀ env' live', EnterLoopInv ctx r iterVal stepVal parEnv env' parLive live' done st ((loopCropNodes ctx.ap r).map (·.sym) ++ cropped) →
      StmtSpec ctx env' st body Post) :
    StmtSpec ctx env st (emitLoopCrops ctx.al r body) Post :=
  emitLoopCrops_fold_spec hFind (loopCropNodes ctx.ap r) (fun _ h => h)
    (ctx.ha.nodes_nodup.sublist (List.Sublist.map _ List.filter_sublist)) hDisj hEnt hBody

end Slinky.Builder
