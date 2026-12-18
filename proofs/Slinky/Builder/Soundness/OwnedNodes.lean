/-
CPS emitBufferDecl / scopeOwnedNodes unified soundness and completeness (`StmtSpec`).
-/

module

public import Slinky.Builder.Soundness.ExtendAlias

namespace Slinky.Builder

/-! ### Private Pure Evaluation & Framing Helpers -/

private theorem isPureExprOptList_of_forall :
    ∀ (xs : List (Option Expr)), (∀ s? ∈ xs, ∀ e, s? = some e → isPureExpr e = true) → isPureExprOptList xs = true
  | [], _ => rfl
  | none :: xr, h => isPureExprOptList_of_forall xr fun s? hs => h s? (List.mem_cons_of_mem _ hs)
  | some _ :: xr, h => by simp [isPureExprOptList, h _ List.mem_cons_self _ rfl, isPureExprOptList_of_forall xr fun s? hs => h s? (List.mem_cons_of_mem _ hs)]
private theorem mapM_evalPureInt_agreeOn_scope {ctx : SimCtx} {env : Env}
    (hAg0 : ∀ v, OkVarAtScope ctx.spec ctx.ap.resolved ctx.ap.sanitizer 0 v → env v = ctx.sanEnv v) :
    ∀ {es : List Expr}, (∀ e ∈ es, ExprSafe (OkVarAtScope ctx.spec ctx.ap.resolved ctx.ap.sanitizer 0) e) →
      es.mapM (evalPureInt ctx.opEnv.exprFns env) = es.mapM (evalPureInt ctx.opEnv.exprFns ctx.sanEnv)
  | [], _ => rfl
  | e :: _, hs => by simp [List.mapM_cons, evalPureInt_agreeOn_scope (hs e List.mem_cons_self) hAg0,
      mapM_evalPureInt_agreeOn_scope hAg0 fun e' he' => hs e' (List.mem_cons_of_mem _ he')]
private theorem evalPureBox_set_fresh {ctx : SimCtx} {r : LoopRef} {env : Env} {box : BoxExpr}
    {sym : Var} {val : RuntimeVal} (hSafe : BoxSafe (OkVarAtFoldScope ctx.fp r) box)
    (hFresh : ∀ v, OkVarAtFoldScope ctx.fp r v → v ≠ sym) :
    evalPureBox ctx.opEnv.exprFns (env.set sym val) box = evalPureBox ctx.opEnv.exprFns env box :=
  evalPureBox_agreeOn_foldScope hSafe fun v hv => Env.set_ne env val (hFresh v hv)
private theorem evalOptIntExprList_slice_iff {ctx : SimCtx} {env : Env}
    (hAg0 : ∀ v, OkVarAtScope ctx.spec ctx.ap.resolved ctx.ap.sanitizer 0 v → env v = ctx.sanEnv v)
    {slices : List (Option Expr)} {sliceVals : List (Option Int)}
    (hSafe : ∀ s? ∈ slices, ∀ e, s? = some e → ExprSafe (OkVarAtScope ctx.spec ctx.ap.resolved ctx.ap.sanitizer 0) e) :
    evalOptIntExprList ctx.opEnv.exprFns (fun _ => false) env {} slices = .ok (sliceVals, {}) ↔
      (slices.mapM fun s? => match s? with | none => (.ok none : Except EvalError (Option Int)) | some e => (evalPureInt ctx.opEnv.exprFns ctx.sanEnv e).map some) = .ok sliceVals := by
  rw [evalOptIntExprList_getElem_iff (isPureExprOptList_of_forall slices fun s? hs e he => (hSafe s? hs e he).1), mapM_except_eq_ok_iff]
  refine ⟨fun ⟨hL, hG⟩ => ⟨hL.symm, fun d oe ov h1 h2 => ?_⟩, fun ⟨hL, hG⟩ => ⟨hL.symm, fun d oe ov h1 h2 => ?_⟩⟩
  · have hD := hG d oe ov h1 h2; cases oe with
    | none => cases ov <;> [rfl; cases hD]
    | some e => cases ov with | none => cases hD | some _ => dsimp only; rw [← evalPureInt_agreeOn_scope (hSafe _ (List.mem_of_getElem? h1) e rfl) hAg0, hD]; rfl
  · have hD := hG d oe ov h1 h2; cases oe with
    | none => simp only [Except.ok.injEq] at hD; subst ov; trivial
    | some e => dsimp only at hD; split_ok hD : evalPureInt ctx.opEnv.exprFns ctx.sanEnv e => v, h0; simp only [Except.ok.injEq] at hD; subst ov; exact (evalPureInt_agreeOn_scope (hSafe _ (List.mem_of_getElem? h1) e rfl) hAg0).trans h0
private theorem buildDimExprs_of_evalPureBox {ctx : SimCtx} {r : LoopRef} {env : Env} {st : RuntimeState}
    {box : BoxExpr} {eBox : List (Option Int × Option Int)} {ff : Nat → Option Int}
    (hBSafe : BoxSafe (OkVarAtFoldScope ctx.fp r) box) (hBBnd : isBoundedBox box = true)
    (hFFPos : ∀ d k, ff d = some k → 0 < k) (hEvB : evalPureBox ctx.opEnv.exprFns env box = .ok eBox) :
    let rawDims : List DimVal := (eBox.zipIdx).map fun (p, d) => { min := p.1.getD 0, max := p.2.getD 0, stride := 1, foldFactor := (ff d).getD DimVal.unfolded }
    evalDimExprs ctx.rtEnv.exprFns (fun _ => true) env st
      ((box.zipIdx).map fun (iv, d) => { bounds := iv, stride := none, foldFactor := (ff d).map Expr.const }) 1 DimVal.unfolded = .ok (rawDims, st) ∧
    dropTrailingBroadcasts rawDims = rawDims ∧ (dropTrailingBroadcasts rawDims).all (fun d => d.allocExtent ≥ 0) = true ∧
    (∀ d dv, rawDims[d]? = some dv → dv.stride = 1 ∧ dv.foldFactor = (ff d).getD DimVal.unfolded) ∧ rawDims.length = box.length ∧
    (∀ (d : Nat) (dv : DimVal) oi, rawDims[d]? = some dv → eBox[d]? = some oi → oi = (some dv.min, some dv.max)) ∧
    (∀ c, (∀ (i : Nat) (d : DimVal), rawDims[i]? = some d → d.Contains (c.getD i 0)) ↔ MathBuf.CoordInOptBox eBox c) := by
  set rawDims : List DimVal := (eBox.zipIdx).map fun (p, d) => { min := p.1.getD 0, max := p.2.getD 0, stride := 1, foldFactor := (ff d).getD DimVal.unfolded }
  have hEvDims : evalDimExprs ctx.rtEnv.exprFns (fun _ => true) env st
      ((box.zipIdx).map fun (iv, d) => { bounds := iv, stride := none, foldFactor := (ff d).map Expr.const }) 1 DimVal.unfolded = .ok (rawDims, st) := by
    rw [ctx.hRef.exprFns_eq]
    refine (evalDimExprs_alloc_iff (td := fun _ => true) (st := st) (foldFactors := ff) (boxSafe_true_of_foldScope hBSafe) hBBnd).mpr ⟨rfl, eBox, hEvB, by simp [rawDims], fun d dv oi hdR hdE => ?_⟩
    obtain ⟨hLenE, hMapE⟩ := evalPureBox_getElem?_ok hEvB; have hdE' : d < eBox.length := (List.getElem?_eq_some_iff.mp hdE).1; have hdB : d < box.length := by omega
    obtain ⟨oi', hoi', hEvD⟩ := hMapE d box[d] (List.getElem?_eq_getElem hdB); rw [hdE, Option.some.injEq] at hoi'; subst oi'
    have hIv := List.all_eq_true.mp hBBnd box[d] (List.getElem_mem hdB); simp only [isBoundedInterval, Bool.and_eq_true, Option.isSome_iff_exists] at hIv
    obtain ⟨⟨_, hL⟩, ⟨_, hH⟩⟩ := hIv; obtain ⟨hLo, hHi⟩ := (evalPureInterval_iff ..).mp hEvD; rw [hL] at hLo; rw [hH] at hHi
    rcases oi with ⟨lo?, hi?⟩; cases lo? with | none => simp [OptEndpointEval] at hLo | some lo => cases hi? with | none => simp [OptEndpointEval] at hHi | some hi =>
    rw [List.getElem?_eq_getElem (by simp [rawDims, hdE'])] at hdR
    simp only [rawDims, List.getElem_map, List.getElem_zipIdx, Nat.zero_add, Option.some.inj (by rw [← List.getElem?_eq_getElem hdE', hdE] : some eBox[d] = some (some lo, some hi)), Option.some.injEq] at hdR; subst dv; exact ⟨rfl, rfl, rfl⟩
  obtain ⟨_, hDrop, hExtNN, hAllD, eBox', hEvB', hLenR, hDimEq, hCont⟩ := evalDimExprs_alloc_props (boxSafe_true_of_foldScope hBSafe) hBBnd hFFPos (ctx.hRef.exprFns_eq ▸ hEvDims)
  rw [hEvB, Except.ok.injEq] at hEvB'; subst eBox'; exact ⟨hEvDims, hDrop, hDrop.symm ▸ hExtNN, hAllD, hLenR, hDimEq, hCont⟩

/-! ### Public `CompleteCtx` Evaluation Helpers -/

@[expose] public section

/-- Helper: in `CompleteCtx`, any bounded Stage 3a `rawBoundsAt r b.sym` evaluates cleanly under `env`
    when `SimInv ctx r env live done st` holds. -/
theorem CompleteCtx.evalRawBounds_ok {ctx : SimCtx} (cctx : CompleteCtx ctx)
    {r : LoopRef} {env : Env} {live : LiveMap} {done : DonePred} {st : RuntimeState}
    (hInv : SimInv ctx r env live done st)
    {b : BufferExpr} (hb : b ∈ ctx.spec.buffers) (hnc : b.constant.isNone = true)
    {box : BoxExpr} (hbox : ctx.fp.rawBoundsAt r b.sym = some box) :
    ∃ eBox, evalPureBox ctx.opEnv.exprFns env box = .ok eBox := by
  have hv := ctx.ha.resolved_valid
  have hExtOutBufs : ∀ v ∈ ctx.spec.outputs, ∃ ob, ctx.rootEnv.lookupBuf v = some ob := fun v hvOut => by
    obtain ⟨j, hj, hgj⟩ := List.getElem_of_mem hvOut; have hjB : j < ctx.outBufs.length := by have := ctx.outBufs_len; omega
    exact ⟨ctx.outBufs[j], buildSpecEnv_lookupBuf_out hv ctx.outBufs_len ctx.hRootEnv j v ctx.outBufs[j] (by rw [List.getElem?_eq_getElem hj, hgj]) (List.getElem?_eq_getElem hjB)⟩
  have hSteps : ∀ a, 1 ≤ a → a < ctx.spec.loops.size → ∀ node, ctx.spec.loops.get? a = some node →
      ∃ s : Int, evalPureInt ctx.opEnv.exprFns ctx.rootEnv node.step = .ok s := fun a ha1 _ node hget => by
    rw [loopNest_get?_eq ha1] at hget; obtain ⟨⟨s, hs, _⟩, _⟩ := cctx.hLoopsPure node (List.mem_of_getElem? hget); exact ⟨s, hs⟩
  have hSub := ((slideAndFold_mono_reqBox ctx.ha ctx.hSan (analyze_mono_reqBox hv cctx.hRun ctx.hSan hExtOutBufs cctx.hReq).1
    cctx.hReq hSteps cctx.hSlide).1 r hInv.hr env hInv.hAg0 hInv.foldIntEnv b hb hnc).1 box hbox
  apply evalPureBox_of_getElem?_ok; intro d iv hd
  obtain ⟨box', _, hbox', _, hLenBox, _⟩ := ctx.hf.bounds_complete r hInv.hr b hb; rw [hbox, Option.some.injEq] at hbox'; subst box'
  have hdLt : d < (cctx.reqBox b.sym).length := by have := (List.getElem?_eq_some_iff.mp hd).1; have := cctx.hReq.ranks b hb; omega
  obtain ⟨oi, hEv, _⟩ := hSub.2 d iv (cctx.reqBox b.sym)[d] hd (List.getElem?_eq_getElem hdLt); exact ⟨oi, hEv⟩

/-- Helper: in `CompleteCtx`, every alias edge's `tr.offsets` evaluates cleanly in `sanEnv`. -/
theorem CompleteCtx.evalAliasOffsets_ok {ctx : SimCtx} (cctx : CompleteCtx ctx)
    {c p : Var} {tr : AliasTransform} (hEdge : (c, p, tr) ∈ ctx.al.forest.parentOf) :
    ∃ offVals, tr.offsets.mapM (evalPureInt ctx.opEnv.exprFns ctx.sanEnv) = .ok offVals := by
  have hv := ctx.ha.resolved_valid
  obtain ⟨_, _, sf, sinp, o, _, _, hSfF, hOuts, hSinpAt⟩ := (ctx.hal.edges_valid c p tr hEdge).exists_witnesses
  have hSfP := ctx.ha.sanFuncs_props sf (List.mem_of_find?_eq_some hSfF)
  have hIdxOLt : tr.inputIdx < sf.orig.inputs.length := by have := (List.getElem?_eq_some_iff.mp hSinpAt).1; have := hSfP.inputs_len; omega
  have hIP := hSfP.inputProps tr.inputIdx sinp sf.orig.inputs[tr.inputIdx] hSinpAt (List.getElem?_eq_getElem hIdxOLt); have hOrigS := hIP.orig_eq
  obtain ⟨inOptBox, hEvOrig, _⟩ := cctx.hReq.backward_closed sf.orig hSfP.orig_mem sinp.orig (hOrigS ▸ List.getElem_mem hIdxOLt)
  rw [show sf.orig.outputs.map (fun o' => cctx.reqBox o'.buffer) = [cctx.reqBox o.buffer] by simp [hOuts]] at hEvOrig
  exact ctx.hal.edges_offsets_eval_ok c p tr hEdge sf sinp o hSfF hOuts hSinpAt ctx.opEnv.exprFns ctx.sanEnv (cctx.reqBox o.buffer) inOptBox
    (fun ob hfb => by have hbm := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb; rw [← hbm.2]; exact cctx.hReq.ranks ob hbm.1)
    (evalFuncInputBounds_sanitized_eq hv ctx.ha.san_ext ctx.ha.san_init ctx.hSan hSfP.orig_mem (hOrigS ▸ hIP.bounds_len)
      (hOrigS ▸ hIP.inputCrop_len) (hOrigS ▸ hIP.outputSlice_len) (fun d => hOrigS ▸ hIP.outputSlice_isSome d)
      (fun d icS icO h1 h2 => hIP.eval_inputCrop_dim ctx.hSan d icS icO h1 (hOrigS.symm ▸ h2))
      (fun hSndDB hDB d ivS ivO h1 h2 => hIP.eval_intervalBounds hSndDB hDB d ivS ivO h1 (hOrigS.symm ▸ h2)) hEvOrig)

/-- Helper: in `CompleteCtx`, every alias edge's `tr.outputSlice` evaluates cleanly in `sanEnv`. -/
theorem CompleteCtx.evalAliasSlices_ok {ctx : SimCtx} (cctx : CompleteCtx ctx)
    {c p : Var} {tr : AliasTransform} (hEdge : (c, p, tr) ∈ ctx.al.forest.parentOf) :
    ∃ sliceVals, (tr.outputSlice.mapM fun s? => match s? with
      | none => (.ok none : Except EvalError (Option Int))
      | some e => (evalPureInt ctx.opEnv.exprFns ctx.sanEnv e).map some) = .ok sliceVals := by
  cases hFwd : tr.isForward with
  | true => rw [ctx.hal.forward_outputSlice_nil c p tr hEdge hFwd]; exact ⟨[], rfl⟩
  | false =>
    obtain ⟨_, _, sf, sinp, _, _, _, hSfF, _, hSinpAt, ep⟩ := (ctx.hal.edges_valid c p tr hEdge).unpack
    obtain ⟨copyOp, hKind⟩ := ep.kind_copy; have hSfP := ctx.ha.sanFuncs_props sf (List.mem_of_find?_eq_some hSfF)
    have hIdxOLt : tr.inputIdx < sf.orig.inputs.length := by have := (List.getElem?_eq_some_iff.mp hSinpAt).1; have := hSfP.inputs_len; omega
    have hIP := hSfP.inputProps tr.inputIdx sinp sf.orig.inputs[tr.inputIdx] hSinpAt (List.getElem?_eq_getElem hIdxOLt); have hOrigS := hIP.orig_eq
    have hSlPure := ((cctx.hCopyPure sf.orig hSfP.orig_mem copyOp tr.isPadded hKind).1 sinp.orig (hOrigS ▸ List.getElem_mem hIdxOLt)).2.2.1
    obtain ⟨sv, hSvOrig⟩ := evalOptIntExprList_of_all_ok (hIP.orig_outputSlice_pure ctx.hSan) (fun s? hs? e he => hSlPure s? (hOrigS ▸ hs?) e he)
    obtain ⟨hLenSv, hGetSv⟩ := (evalOptIntExprList_getElem_iff hIP.outputSlice_safe.1).mp ((hIP.eval_outputSlice ctx.hSan).trans hSvOrig)
    rw [ep.bwd_outputSlice_eq hFwd]; refine ⟨sv, mapM_except_eq_ok_iff.mpr ⟨hLenSv.symm, fun d oe ov h1 h2 => ?_⟩⟩
    have hG := hGetSv d oe ov h1 h2
    cases oe with | none => cases ov <;> [rfl; exact False.elim hG] | some _ => cases ov with | none => exact False.elim hG | some _ => simp [hG, Except.map]

/-- Helper: in `CompleteCtx`, any grown root's `physBoundsOf?` evaluates cleanly in `env`. -/
theorem CompleteCtx.evalPhysBounds_ok {ctx : SimCtx} (cctx : CompleteCtx ctx)
    {r : LoopRef} {env : Env} {live : LiveMap} {done : DonePred} {st : RuntimeState}
    (hInv : SimInv ctx r env live done st)
    {v : Var} (hGrown : v ∈ ctx.al.forest.wasGrown)
    {n : BufferNode} (hfn : ctx.ap.findNode? v = some n) (hStR : n.storeAt = r)
    {pBox : BoxExpr} (hPB : ctx.al.forest.physBoundsOf? v = some pBox) :
    ∃ ePBox, evalPureBox ctx.opEnv.exprFns env pBox = .ok ePBox := by
  obtain ⟨n', pBox', origBox, cSym, tr, cBox, hfn', hPB', hOrigB, hEdge, hCBox, hEvalFn⟩ := ctx.hal.grown_eval_ok v hGrown
  rw [hfn, Option.some.injEq] at hfn'; subst n'; rw [hPB, Option.some.injEq] at hPB'; subst pBox'
  have hB := findNode?_basic ctx.hf hfn; obtain ⟨ch, _, _, _, _, hChF, _, _, _, _, ep⟩ := (ctx.hal.edges_valid cSym v tr hEdge).unpack; have hChB := findNode?_basic ctx.hf hChF
  have hNC : ∀ (nd : BufferNode), nd.isConstant = false → nd.isConstant = nd.expr.constant.isSome → nd.expr.constant.isNone = true := fun nd h1 h2 => by cases hcb : nd.expr.constant <;> simp_all
  obtain ⟨eOrig, hEvOrig⟩ := cctx.evalRawBounds_ok hInv hB.expr_mem (hNC n (ctx.hal.grownValid hGrown hfn hPB hOrigB).notConst hB.isConstant_eq) (by rw [hB.expr_sym_eq, ← hStR]; exact hOrigB)
  obtain ⟨eChild, hEvChild⟩ := cctx.evalRawBounds_ok hInv hChB.expr_mem (hNC ch ep.child_notConst hChB.isConstant_eq) (by rw [hChB.expr_sym_eq, ← hStR]; exact hCBox)
  obtain ⟨offVals, hOffSan⟩ := cctx.evalAliasOffsets_ok hEdge
  exact hEvalFn ctx.opEnv.exprFns env eOrig eChild offVals hEvOrig hEvChild ((mapM_evalPureInt_agreeOn_scope hInv.hAg0 ep.offsets_safe).trans hOffSan)

/-! ### Buffer-Declaration Entry Path (`DeclPath`) -/

/-- Big-step entry path stepping strictly through buffer-declaration wrappers
    (`allocate`, `makeBuffer`, `cloneBuffer`, `cropBuffer`, `sliceBuffer`, `transpose`)
    down to an inner statement `target` at `(envIn, stIn)`. -/
inductive DeclPath (rtEnv : RuntimeOpEnv) (target : Stmt) (envIn : Env) (stIn : RuntimeState) :
    Stmt → Env → RuntimeState → Prop where
  | here : DeclPath rtEnv target envIn stIn target envIn stIn
  | allocate {sym : Var} {storage : MemoryType} {esE : Expr} {dimExprs : List DimExpr} {body : Stmt}
      {env : Env} {st st₁ st₂ : RuntimeState} {elemSize : Int} {rawDims : List DimVal}
      {id : AllocId} {buf : BufferVal} {hAlloc : Heap} :
      evalIntExpr rtEnv.exprFns (fun _ => true) env st esE = .ok (elemSize, st₁) →
      evalDimExprs rtEnv.exprFns (fun _ => true) env st₁ dimExprs = .ok (rawDims, st₂) →
      elemSize ≥ 0 →
      (dropTrailingBroadcasts rawDims).all (fun d => d.allocExtent ≥ 0) = true →
      st₂.heap.alloc (dropTrailingBroadcasts rawDims) elemSize storage = (id, buf, hAlloc) →
      DeclPath rtEnv target envIn stIn body (env.set sym (.buf buf)) { st₂ with heap := hAlloc } →
      DeclPath rtEnv target envIn stIn (.allocate sym storage esE dimExprs body) env st
  | makeBuffer {sym : Var} {baseE? esE? : Option Expr} {dimExprs : List DimExpr} {body : Stmt}
      {env : Env} {st st₁ st₂ st₃ : RuntimeState} {elemSize : Int}
      {baseVal? : Option RuntimeVal} {rawDims : List DimVal} {buf : BufferVal} :
      evalOptIntExpr rtEnv.exprFns (fun _ => true) env st esE? 0 = .ok (elemSize, st₁) →
      (match baseE? with
        | none => baseVal? = none ∧ st₂ = st₁
        | some be => ∃ bv, evalExpr rtEnv.exprFns (fun _ => true) env st₁ be = .ok (bv, st₂) ∧ baseVal? = some bv) →
      evalDimExprs rtEnv.exprFns (fun _ => true) env st₂ dimExprs = .ok (rawDims, st₃) →
      buildMakeBufferVal baseVal? elemSize rawDims = .ok buf →
      buf.validate = true →
      DeclPath rtEnv target envIn stIn body (env.set sym (.buf buf)) st₃ →
      DeclPath rtEnv target envIn stIn (.makeBuffer sym baseE? esE? dimExprs body) env st
  | cloneBuffer {sym src : Var} {body : Stmt} {env : Env} {st : RuntimeState} {srcBuf : BufferVal} :
      env.lookupBuf src = some srcBuf →
      DeclPath rtEnv target envIn stIn body (env.set sym (.buf srcBuf.clone)) st →
      DeclPath rtEnv target envIn stIn (.cloneBuffer sym src body) env st
  | cropBuffer {sym src : Var} {bounds : BoxExpr} {body : Stmt}
      {env : Env} {st st₁ : RuntimeState} {srcBuf : BufferVal} {evalBounds : List (Option Int × Option Int)} :
      env.lookupBuf src = some srcBuf →
      evalOptIntervalList rtEnv.exprFns (fun _ => true) env st bounds = .ok (evalBounds, st₁) →
      DeclPath rtEnv target envIn stIn body (env.set sym (.buf (srcBuf.cropBuffer evalBounds))) st₁ →
      DeclPath rtEnv target envIn stIn (.cropBuffer sym src bounds body) env st
  | sliceBuffer {sym src : Var} {atCoords : List (Option Expr)} {body : Stmt}
      {env : Env} {st st₁ : RuntimeState} {srcBuf : BufferVal} {vals : List (Option Int)} :
      env.lookupBuf src = some srcBuf →
      evalOptIntExprList rtEnv.exprFns (fun _ => true) env st atCoords = .ok (vals, st₁) →
      DeclPath rtEnv target envIn stIn body (env.set sym (.buf (srcBuf.sliceBuffer vals))) st₁ →
      DeclPath rtEnv target envIn stIn (.sliceBuffer sym src atCoords body) env st
  | transpose {sym src : Var} {dims : List (Option Nat)} {body : Stmt}
      {env : Env} {st : RuntimeState} {srcBuf : BufferVal} :
      env.lookupBuf src = some srcBuf →
      DeclPath rtEnv target envIn stIn body (env.set sym (.buf (srcBuf.transpose dims))) st →
      DeclPath rtEnv target envIn stIn (.transpose sym src dims body) env st

theorem DeclPath.sizeOf_le {rtEnv : RuntimeOpEnv} {target : Stmt} {envIn : Env} {stIn : RuntimeState}
    {s : Stmt} {env : Env} {st : RuntimeState} (h : DeclPath rtEnv target envIn stIn s env st) :
    sizeOf target ≤ sizeOf s := by
  induction h with
  | here => exact Nat.le_refl _
  | allocate _ _ _ _ _ _ ih | makeBuffer _ _ _ _ _ _ ih | cloneBuffer _ _ ih
  | cropBuffer _ _ _ ih | sliceBuffer _ _ _ ih | transpose _ _ ih => simp; omega

theorem DeclPath.here_inv {rtEnv : RuntimeOpEnv} {target : Stmt} {envIn env : Env} {stIn st : RuntimeState}
    (h : DeclPath rtEnv target envIn stIn target env st) : envIn = env ∧ stIn = st := by
  cases h with
  | here => exact ⟨rfl, rfl⟩
  | allocate _ _ _ _ _ hB | makeBuffer _ _ _ _ _ hB | cloneBuffer _ hB
  | cropBuffer _ _ hB | sliceBuffer _ _ hB | transpose _ hB =>
    have := hB.sizeOf_le; simp at this

end

/-! ### Private `OwnedSpec` Combinators & Unified CPS Infrastructure -/

/-- Gated Hoare triple unifying `StmtSpec` (`S = True, C = True`), pure soundness (`C = False`),
    pure completeness (`S = False`), and declaration-prefix entry (`E = True`). -/
private structure OwnedSpec (S C E : Prop) (target : Stmt) (Q : Env → RuntimeState → Prop) (ctx : SimCtx)
    (env : Env) (st : RuntimeState) (stmt : Stmt) (Post : RuntimeState → Prop) : Prop where
  sound : S → ∀ st', EvalStmt ctx.rtEnv env st stmt (.ok st') → Post st'
  complete : C → CompleteCtx ctx → ∃ st', EvalStmtValid ctx.opEnv ctx.spec ctx.rtEnv env st stmt (.ok st')
  enter : E → ∀ {envIn stIn}, DeclPath ctx.rtEnv target envIn stIn stmt env st → Q envIn stIn

private abbrev ScopeOwnedPost (ctx : SimCtx) (r : LoopRef) (env : Env) (live : LiveMap) (done : DonePred)
    (st : RuntimeState) (PostSems : Semaphores → Prop) (st' : RuntimeState) : Prop :=
  ∃ done', SimInv ctx r env live done' st' ∧ ScopePostDone ctx r live env done done' ∧
    st.heap.allocs.length ≤ st'.heap.allocs.length ∧ PostSems st'.sems
private abbrev withUncroppedStmt (n : BufferNode) (inner : Stmt) : Stmt := match n.uncroppedSym with | some u => .cloneBuffer u n.sym inner | none => inner
private abbrev withUncroppedEnv (n : BufferNode) (envBase : Env) (curBuf : BufferVal) : Env := match n.uncroppedSym with | some u => envBase.set u (.buf curBuf) | none => envBase
private abbrev shiftedAtCoords (box : BoxExpr) (offs : List Expr) (inh : List Bool) : List (Option Expr) :=
  (box.zipIdx).map fun (iv, d) => if inh.getD d false then none else some (simpAddOff (iv.min.getD (.const 0)) (offs.getD d (.const 0)))
private theorem sizeOf_le_withUncroppedStmt (n : BufferNode) (s : Stmt) : sizeOf s ≤ sizeOf (withUncroppedStmt n s) := by
  unfold withUncroppedStmt
  cases n.uncroppedSym with
  | none => exact Nat.le_refl _
  | some _ => simp only [Stmt.cloneBuffer.sizeOf_spec]; omega
private theorem sizeOf_le_emitBufferDecl (al : AliasedPipeline) (n : BufferNode) (s : Stmt) :
    sizeOf s ≤ sizeOf (emitBufferDecl al n s) := by
  unfold emitBufferDecl; dsimp only
  cases al.forest.parentOf? n.sym with
  | none =>
    cases al.forest.sharedSym? n.sym <;> cases n.uncroppedSym <;>
      (simp only [Stmt.allocate.sizeOf_spec, Stmt.cropBuffer.sizeOf_spec, Stmt.cloneBuffer.sizeOf_spec]; omega)
  | some p =>
    rcases p with ⟨parent, tr⟩
    cases hEk : tr.emitKind with
    | cropOnly nc =>
      cases nc <;> cases n.uncroppedSym <;>
        (simp only [hEk, ↓reduceIte, Bool.false_eq_true, Stmt.cloneBuffer.sizeOf_spec, Stmt.cropBuffer.sizeOf_spec]; omega)
    | sliceView _ =>
      cases al.forest.viewTmpSym? n.sym <;> cases n.uncroppedSym <;>
        (simp only [hEk, Stmt.sliceBuffer.sizeOf_spec, Stmt.cropBuffer.sizeOf_spec, Stmt.cloneBuffer.sizeOf_spec]; omega)
    | transposeView _ nc => cases nc with
      | true => cases n.uncroppedSym <;> (simp only [hEk, ↓reduceIte, Stmt.transpose.sizeOf_spec, Stmt.cloneBuffer.sizeOf_spec]; omega)
      | false =>
        cases al.forest.viewTmpSym? n.sym <;> cases n.uncroppedSym <;>
          (simp only [hEk, Bool.false_eq_true, ↓reduceIte, Stmt.transpose.sizeOf_spec, Stmt.cropBuffer.sizeOf_spec, Stmt.cloneBuffer.sizeOf_spec]; omega)
    | shiftedMakeBuffer _ _ =>
      cases n.uncroppedSym <;> (simp only [hEk, Stmt.makeBuffer.sizeOf_spec, Stmt.cloneBuffer.sizeOf_spec]; omega)
private theorem sizeOf_le_foldr_emitBufferDecl (al : AliasedPipeline) :
    ∀ (ns : List BufferNode) (s : Stmt), sizeOf s ≤ sizeOf (ns.foldr (emitBufferDecl al) s)
  | [], _ => Nat.le_refl _
  | n :: rest, s => Nat.le_trans (sizeOf_le_foldr_emitBufferDecl al rest s) (sizeOf_le_emitBufferDecl al n _)
private structure OwnedPre (ctx : SimCtx) (r : LoopRef) (stBaseLen : Nat) (nodes : List BufferNode)
    (env : Env) (live : LiveMap) (done : DonePred) (st : RuntimeState) : Prop where
  hSub : ∀ n ∈ nodes, n ∈ scopeOwnedNodes ctx.ap r
  hNd : (nodes.map (·.sym)).Nodup
  hNone : ∀ n ∈ nodes, live n.sym = none
  hOrd : ∀ l₁ l₂ ch pa tr, nodes = l₁ ++ ch :: l₂ → pa ∈ l₂ → (ch.sym, pa.sym, tr) ∈ ctx.al.forest.parentOf → False
  hParAvail : ∀ m ∈ nodes, ∀ p tr, (m.sym, p, tr) ∈ ctx.al.forest.parentOf → ∀ pb, IsInternalBuf ctx.spec pb → pb.sym = p → (live p).isSome = true ∨ p ∈ nodes.map (·.sym)
  hBaseLe : stBaseLen ≤ st.heap.allocs.length
  hNewEmpty : ∀ id : AllocId, stBaseLen ≤ id.id → ∀ a, st.heap.get? id = some a → ∀ key, a.cells key = none
  hOwnedNew : ∀ v, (∃ n0, ctx.ap.findNode? v = some n0 ∧ n0.storeAt = r) → ∀ info, live v = some info → ∀ id, info.rootBacking = .alloc id → ctx.al.forest.parentOf? v = none → stBaseLen ≤ id.id
  hInv : SimInv ctx r env live done st
  hPre : ScopePreDone ctx r env done []
  hSlide : SlideCarryInv ctx r env done []
private abbrev OwnedBodyHyp (S C E : Prop) (Q : Env → RuntimeState → Prop) (ctx : SimCtx) (r : LoopRef) (body : Stmt) (nodes : List BufferNode)
    (env : Env) (live : LiveMap) (done : DonePred) (st : RuntimeState) (PostSems : Semaphores → Prop) : Prop :=
  ∀ env_f live_f done_in st_in, SimInv ctx r env_f live_f done_in st_in → ScopePreDone ctx r env_f done_in [] → SlideCarryInv ctx r env_f done_in [] →
    (∀ v, OkVarAtFoldScope ctx.fp r v → env_f v = env v) →
    (∀ v : Var, ctx.ap.nextVarId ≤ v.id → v.id < ctx.fp.nextVarId → env_f v = env v) →
    (∀ v, v ∉ nodes.map (·.sym) → live_f v = live v) →
    (∀ n ∈ nodes, (live_f n.sym).isSome = true) → (∀ v c, v ∉ nodes.map (·.sym) → (done_in v c ↔ done v c)) →
    st.heap.allocs.length ≤ st_in.heap.allocs.length → st_in.sems = st.sems →
    OwnedSpec S C E body Q ctx env_f st_in body (ScopeOwnedPost ctx r env_f live_f done_in st_in PostSems)
private abbrev OwnedRec (S C E : Prop) (Q : Env → RuntimeState → Prop) (ctx : SimCtx) (r : LoopRef) (body : Stmt) (stBaseLen : Nat) (rest : List BufferNode)
    (PostSems : Semaphores → Prop) : Prop :=
  ∀ {env1 live1 done1 st1}, OwnedPre ctx r stBaseLen rest env1 live1 done1 st1 → OwnedBodyHyp S C E Q ctx r body rest env1 live1 done1 st1 PostSems →
    OwnedSpec S C E body Q ctx env1 st1 (rest.foldr (emitBufferDecl ctx.al) body) (ScopeOwnedPost ctx r env1 live1 done1 st1 PostSems)
private abbrev AliasFinish (S C E : Prop) (Q : Env → RuntimeState → Prop) (ctx : SimCtx) (r : LoopRef) (body : Stmt) (n : BufferNode) (rest : List BufferNode)
    (env : Env) (live : LiveMap) (done : DonePred) (st : RuntimeState) (PostSems : Semaphores → Prop) : Prop :=
  ∀ {viewBuf : BufferVal} {envBase : Env} {info : LiveBufInfo}, envBase.lookupBuf n.sym = some viewBuf →
    SimInv ctx r (withUncroppedEnv n envBase viewBuf) (fun v => if v == n.sym then some info else live v) (fun v c => if v = n.sym then False else done v c) st →
    (∀ v, OkVarAtFoldScope ctx.fp r v → withUncroppedEnv n envBase viewBuf v = env v) →
    (∀ v : Var, ctx.ap.nextVarId ≤ v.id → v.id < ctx.fp.nextVarId → withUncroppedEnv n envBase viewBuf v = env v) →
    OwnedSpec S C E body Q ctx envBase st (withUncroppedStmt n (rest.foldr (emitBufferDecl ctx.al) body)) (ScopeOwnedPost ctx r env live done st PostSems)
private structure OwnedHead (ctx : SimCtx) (r : LoopRef) (n : BufferNode) where
  hnMem : n ∈ ctx.ap.nodes
  hInt : IsInternalBuf ctx.spec n.expr
  hbSym : n.expr.sym = n.sym
  hStEq : ctx.ap.resolved.storeAt n.sym = r
  hNotEsc : ¬ EscapesScope ctx r n.sym
  hfn : ctx.ap.findNode? n.sym = some n
  hNV : BufferNodeValid ctx.spec ctx.ap n.expr n
  origBox : BoxExpr
  hOrigBox' : ctx.fp.rawBoundsAt r n.expr.sym = some origBox
  hOrigLen : origBox.length = n.expr.dims.length
  hOrigSafe : BoxSafe (OkVarAtFoldScope ctx.fp r) origBox
  hOrigBnd : isBoundedBox origBox = true

section OwnedCombinators

variable {S C E : Prop} {target : Stmt} {Q : Env → RuntimeState → Prop} {ctx : SimCtx} {r : LoopRef} {env : Env} {st : RuntimeState} {body : Stmt} {Post : RuntimeState → Prop}

private theorem OwnedSpec.conseq {stmt : Stmt} {P QPost : RuntimeState → Prop} (h : OwnedSpec S C E target Q ctx env st stmt P) (hImp : ∀ st', P st' → QPost st') :
    OwnedSpec S C E target Q ctx env st stmt QPost := ⟨fun hS st' hEv => hImp st' (h.sound hS st' hEv), h.complete, h.enter⟩
private theorem OwnedSpec.cloneBuffer {dst src : Var} {srcBuf : BufferVal} (hLe : sizeOf target ≤ sizeOf body) (hLk : env.lookupBuf src = some srcBuf)
    (hBody : OwnedSpec S C E target Q ctx (env.set dst (.buf srcBuf)) st body Post) : OwnedSpec S C E target Q ctx env st (.cloneBuffer dst src body) Post :=
  ⟨fun hS st' hEv => by cases hEv with | cloneBuffer hLk' hB => rw [hLk, Option.some.injEq] at hLk'; subst hLk'; rw [BufferVal.clone_eq] at hB; exact hBody.sound hS st' hB,
   fun hC cctx => let ⟨st', hv⟩ := hBody.complete hC cctx; ⟨st', EvalStmtValid.cloneBuffer hLk (by rwa [BufferVal.clone_eq])⟩,
   fun hE {_ _} hP => by cases hP with | here => simp at hLe | cloneBuffer hLk' hB => rw [hLk, Option.some.injEq] at hLk'; subst hLk'; rw [BufferVal.clone_eq] at hB; exact hBody.enter hE hB⟩
private theorem OwnedSpec.withUncropped {n : BufferNode} {curBuf : BufferVal} (hLe : sizeOf target ≤ sizeOf body) (hLk : env.lookupBuf n.sym = some curBuf)
    (hBody : OwnedSpec S C E target Q ctx (withUncroppedEnv n env curBuf) st body Post) : OwnedSpec S C E target Q ctx env st (withUncroppedStmt n body) Post := by
  cases hu : n.uncroppedSym with
  | none => simpa [withUncroppedStmt, withUncroppedEnv, hu] using hBody
  | some _ => unfold withUncroppedStmt; simp only [hu]; exact OwnedSpec.cloneBuffer hLe hLk (by simpa [withUncroppedEnv, hu] using hBody)
private theorem OwnedSpec.cropBuffer {dst src : Var} {srcBuf : BufferVal} {box : BoxExpr} (hLe : sizeOf target ≤ sizeOf body) (hLk : env.lookupBuf src = some srcBuf)
    (hSafe : BoxSafe (OkVarAtFoldScope ctx.fp r) box)
    (hBody : ∀ eBox, evalPureBox ctx.opEnv.exprFns env box = .ok eBox → OwnedSpec S C E target Q ctx (env.set dst (.buf (srcBuf.cropBuffer eBox))) st body Post)
    (hComp : C → CompleteCtx ctx → ∃ eBox, evalPureBox ctx.opEnv.exprFns env box = .ok eBox) : OwnedSpec S C E target Q ctx env st (.cropBuffer dst src box body) Post :=
  ⟨fun hS st' hEv => by cases hEv with | cropBuffer hLk' hEvB hB => rw [hLk, Option.some.injEq] at hLk'; subst hLk'; obtain ⟨hP, rfl⟩ := (evalOptIntervalList_of_pure_ok_iff (boxSafe_true_of_foldScope hSafe)).mp hEvB; exact (hBody _ (ctx.hRef.exprFns_eq ▸ hP)).sound hS st' hB,
   fun hC cctx => let ⟨eBox, hP⟩ := hComp hC cctx; let ⟨st', hv⟩ := (hBody eBox hP).complete hC cctx
     ⟨st', EvalStmtValid.cropBuffer hLk (by rw [ctx.hRef.exprFns_eq]; exact (evalOptIntervalList_of_pure_ok_iff (boxSafe_true_of_foldScope hSafe)).mpr ⟨hP, rfl⟩) hv⟩,
   fun hE {_ _} hP => by cases hP with | here => simp at hLe | cropBuffer hLk' hEvB hB => rw [hLk, Option.some.injEq] at hLk'; subst hLk'; obtain ⟨hEvP, rfl⟩ := (evalOptIntervalList_of_pure_ok_iff (boxSafe_true_of_foldScope hSafe)).mp hEvB; exact (hBody _ (ctx.hRef.exprFns_eq ▸ hEvP)).enter hE hB⟩
private theorem OwnedSpec.transpose {dst src : Var} {srcBuf : BufferVal} {perm : List (Option Nat)} (hLe : sizeOf target ≤ sizeOf body) (hLk : env.lookupBuf src = some srcBuf)
    (hBody : OwnedSpec S C E target Q ctx (env.set dst (.buf (srcBuf.transpose perm))) st body Post) : OwnedSpec S C E target Q ctx env st (.transpose dst src perm body) Post :=
  ⟨fun hS st' hEv => by cases hEv with | transpose hLk' hB => rw [hLk, Option.some.injEq] at hLk'; subst hLk'; exact hBody.sound hS st' hB,
   fun hC cctx => let ⟨st', hv⟩ := hBody.complete hC cctx; ⟨st', EvalStmtValid.transpose hLk hv⟩,
   fun hE {_ _} hP => by cases hP with | here => simp at hLe | transpose hLk' hB => rw [hLk, Option.some.injEq] at hLk'; subst hLk'; exact hBody.enter hE hB⟩
private theorem OwnedSpec.sliceBuffer {dst src : Var} {srcBuf : BufferVal} {slices : List (Option Expr)} (hLe : sizeOf target ≤ sizeOf body) (hLk : env.lookupBuf src = some srcBuf)
    (hpSl : isPureExprOptList slices = true)
    (hBody : ∀ sv, evalOptIntExprList ctx.opEnv.exprFns (fun _ => false) env {} slices = .ok (sv, {}) → OwnedSpec S C E target Q ctx (env.set dst (.buf (srcBuf.sliceBuffer sv))) st body Post)
    (hComp : C → CompleteCtx ctx → ∃ sv, evalOptIntExprList ctx.opEnv.exprFns (fun _ => false) env {} slices = .ok (sv, {})) : OwnedSpec S C E target Q ctx env st (.sliceBuffer dst src slices body) Post :=
  ⟨fun hS st' hEv => by cases hEv with | sliceBuffer hLk' hEvS hB => rw [hLk, Option.some.injEq] at hLk'; subst hLk'; rw [ctx.hRef.exprFns_eq] at hEvS; obtain ⟨hP, rfl⟩ := (evalOptIntExprList_of_pure_ok_iff hpSl).mp hEvS; exact (hBody _ hP).sound hS st' hB,
   fun hC cctx => let ⟨sv, hP⟩ := hComp hC cctx; let ⟨st', hv⟩ := (hBody sv hP).complete hC cctx
     ⟨st', EvalStmtValid.sliceBuffer hLk (by rw [ctx.hRef.exprFns_eq]; exact (evalOptIntExprList_of_pure_ok_iff hpSl).mpr ⟨hP, rfl⟩) hv⟩,
   fun hE {_ _} hP => by cases hP with | here => simp at hLe | sliceBuffer hLk' hEvS hB => rw [hLk, Option.some.injEq] at hLk'; subst hLk'; rw [ctx.hRef.exprFns_eq] at hEvS; obtain ⟨hEvP, rfl⟩ := (evalOptIntExprList_of_pure_ok_iff hpSl).mp hEvS; exact (hBody _ hEvP).enter hE hB⟩
private theorem OwnedSpec.allocate {dst : Var} {storage : MemoryType} {elemSzE : Expr} {physBox : BoxExpr} {ff : Nat → Option Int} (hLe : sizeOf target ≤ sizeOf body)
    (hpEl : isPureExpr elemSzE = true) (hPhysSafe : BoxSafe (OkVarAtFoldScope ctx.fp r) physBox) (hPhysBnd : isBoundedBox physBox = true) (hFoldPos : ∀ d k, ff d = some k → 0 < k)
    (hElComp : C → CompleteCtx ctx → ∃ es, evalPureInt ctx.opEnv.exprFns env elemSzE = .ok es ∧ es ≥ 0)
    (hPhysComp : C → CompleteCtx ctx → ∃ eP, evalPureBox ctx.opEnv.exprFns env physBox = .ok eP)
    (hBody : ∀ (elemSize : Int) (rawDims : List DimVal) (ePhysBox : List (Option Int × Option Int)),
      (∀ d dv, rawDims[d]? = some dv → dv.stride = 1 ∧ dv.foldFactor = (ff d).getD DimVal.unfolded) →
      evalPureBox ctx.opEnv.exprFns env physBox = .ok ePhysBox → rawDims.length = physBox.length →
      (∀ (d : Nat) (dv : DimVal) oi, rawDims[d]? = some dv → ePhysBox[d]? = some oi → oi = (some dv.min, some dv.max)) →
      (∀ c, (∀ (i : Nat) (d : DimVal), rawDims[i]? = some d → d.Contains (c.getD i 0)) ↔ MathBuf.CoordInOptBox ePhysBox c) →
      OwnedSpec S C E target Q ctx (env.set dst (.buf { backing := .alloc ⟨st.heap.allocs.length⟩, elemSize := elemSize, dims := rawDims, coordMap := CoordMap.identity rawDims.length }))
        { st with heap := ⟨st.heap.allocs ++ [Alloc.empty rawDims elemSize storage]⟩ } body (fun st_out => Post { st_out with heap := st_out.heap.freeIfAlive ⟨st.heap.allocs.length⟩ })) :
    OwnedSpec S C E target Q ctx env st (.allocate dst storage elemSzE ((physBox.zipIdx).map fun (iv, d) => { bounds := iv, stride := none, foldFactor := (ff d).map Expr.const }) body) Post where
  sound hS st' hEv := by
    generalize hOutEq : EvalOutcome.ok st' = outFinal at hEv; cases hEv with
    | allocate_fail _ _ _ => simp at hOutEq
    | @allocate_ok _ _ st₁ st₂ _ _ _ _ _ elemSize rawDims id shBuf hAlloc out hEvEl hEvDims _ _ hAllocEqS hB =>
      cases out with | failed _ _ => simp [EvalOutcome.freeOnExit] at hOutEq | ok st_out =>
        simp only [EvalOutcome.freeOnExit, EvalOutcome.ok.injEq] at hOutEq; subst st'
        have hSt1 : st₁ = st := ((evalIntExpr_ok_iff_evalPureInt_ok (td := fun _ => true) (st := st) hpEl).mp hEvEl).2; subst st₁
        obtain ⟨hst2, hDrop, _, hAllD, ePhysBox, hEvPhys, hLenRaw, hDimEq, hContIff⟩ := evalDimExprs_alloc_props (boxSafe_true_of_foldScope hPhysSafe) hPhysBnd hFoldPos hEvDims
        subst st₂; rw [hDrop] at hAllocEqS; unfold Heap.alloc at hAllocEqS; simp only [Prod.mk.injEq] at hAllocEqS; rcases hAllocEqS with ⟨rfl, rfl, rfl⟩
        exact (hBody elemSize rawDims ePhysBox hAllD (ctx.hRef.exprFns_eq ▸ hEvPhys) hLenRaw hDimEq hContIff).sound hS st_out hB
  complete hC cctx := by
    obtain ⟨elemSize, hElPure, hElNN⟩ := hElComp hC cctx; obtain ⟨ePhysBox, hEvPhys⟩ := hPhysComp hC cctx
    obtain ⟨hEvDims, hDrop, hExtNN, hAllD, hLenRaw, hDimEq, hContIff⟩ := buildDimExprs_of_evalPureBox hPhysSafe hPhysBnd hFoldPos hEvPhys
    obtain ⟨st_out, hvB⟩ := (hBody elemSize _ ePhysBox hAllD hEvPhys hLenRaw hDimEq hContIff).complete hC cctx
    exact ⟨{ st_out with heap := st_out.heap.freeIfAlive ⟨st.heap.allocs.length⟩ }, EvalStmtValid.allocate_ok
      (by rw [ctx.hRef.exprFns_eq]; exact (evalIntExpr_ok_iff_evalPureInt_ok (td := fun _ => true) (st := st) hpEl).mpr ⟨hElPure, rfl⟩) hEvDims hElNN hExtNN (by rw [hDrop]; rfl) hvB⟩
  enter hE {_ _} hP := by
    cases hP with
    | here => simp at hLe
    | @allocate _ _ _ _ _ _ _ st₁ st₂ elemSize rawDims id shBuf hAlloc hEvEl hEvDims _ _ hAllocEqS hB =>
      have hSt1 : st₁ = st := ((evalIntExpr_ok_iff_evalPureInt_ok (td := fun _ => true) (st := st) hpEl).mp hEvEl).2; subst st₁
      obtain ⟨hst2, hDrop, _, hAllD, ePhysBox, hEvPhys, hLenRaw, hDimEq, hContIff⟩ := evalDimExprs_alloc_props (boxSafe_true_of_foldScope hPhysSafe) hPhysBnd hFoldPos hEvDims
      subst st₂; rw [hDrop] at hAllocEqS; unfold Heap.alloc at hAllocEqS; simp only [Prod.mk.injEq] at hAllocEqS; rcases hAllocEqS with ⟨rfl, rfl, rfl⟩
      exact (hBody elemSize rawDims ePhysBox hAllD (ctx.hRef.exprFns_eq ▸ hEvPhys) hLenRaw hDimEq hContIff).enter hE hB

end OwnedCombinators

/-! ### Per-Node Step & Branch `OwnedSpec` Proofs -/

section EmitBufferDeclSpec

variable {S C E : Prop} {target : Stmt} {Q : Env → RuntimeState → Prop} {ctx : SimCtx} {r : LoopRef} {body : Stmt} {stBaseLen : Nat}
  {n : BufferNode} {rest : List BufferNode} {env : Env} {live : LiveMap} {done : DonePred} {st : RuntimeState}

private theorem OwnedHead.stNodeR (hd : OwnedHead ctx r n) : n.storeAt = r := hd.hNV.storeAt_eq.trans (hd.hbSym ▸ hd.hStEq)
private theorem OwnedHead.origBoxAt (hd : OwnedHead ctx r n) : ctx.fp.rawBoundsAt r n.sym = some hd.origBox := hd.hbSym ▸ hd.hOrigBox'
private theorem OwnedPre.head (hp : OwnedPre ctx r stBaseLen (n :: rest) env live done st) : Nonempty (OwnedHead ctx r n) := by
  obtain ⟨hnMem, hInt, hbSym, hStEq, hNotEsc⟩ := mem_scopeOwnedNodes_props hp.hInv.hr (hp.hSub n List.mem_cons_self)
  have hfn : ctx.ap.findNode? n.sym = some n := (findNode?_eq_some_iff ctx.ha.nodes_nodup).mpr ⟨hnMem, rfl⟩
  obtain ⟨origBox, _, hOrigBox', _, hOrigLen, _, hOrigSafe, _, hOrigBnd⟩ := ctx.hf.bounds_complete r hp.hInv.hr n.expr hInt.mem
  exact ⟨⟨hnMem, hInt, hbSym, hStEq, hNotEsc, hfn, ctx.ha.nodeValid hInt.mem (hbSym ▸ hfn), origBox, hOrigBox', hOrigLen, hOrigSafe, (hOrigBnd hInt.notInput).1⟩⟩
private theorem cropOrigFresh (hd : OwnedHead ctx r n) (hInv : SimInv ctx r env live done st)
    {st1 : RuntimeState} {sym : Var} {srcBuf : BufferVal} {inner : Stmt} {Post : RuntimeState → Prop}
    (hLe : sizeOf target ≤ sizeOf inner)
    (hFresh : ∀ v, OkVarAtFoldScope ctx.fp r v → v ≠ sym)
    (hBody : ∀ eOrig, evalPureBox ctx.opEnv.exprFns env hd.origBox = .ok eOrig →
      OwnedSpec S C E target Q ctx ((env.set sym (.buf srcBuf)).set n.sym (.buf (srcBuf.cropBuffer eOrig))) st1 inner Post) :
    OwnedSpec S C E target Q ctx (env.set sym (.buf srcBuf)) st1 (.cropBuffer n.sym sym hd.origBox inner) Post :=
  OwnedSpec.cropBuffer (srcBuf := srcBuf) hLe (by simp [env_lookupBuf_set_same]) hd.hOrigSafe
    (fun eOrig hEv => hBody eOrig (by rwa [evalPureBox_set_fresh hd.hOrigSafe hFresh] at hEv))
    (fun _ cctx => by rw [evalPureBox_set_fresh hd.hOrigSafe hFresh]; exact cctx.evalRawBounds_ok hInv hd.hInt.mem hd.hInt.notConst hd.hOrigBox')
private theorem liftScopePostDone (hd : OwnedHead ctx r n) (hInv : SimInv ctx r env live done st) (hNoneN : live n.sym = none)
    {env1 : Env} {info : LiveBufInfo} {done_out : DonePred} (hAgR : ∀ v, OkVarAtFoldScope ctx.fp r v → env1 v = env v)
    (hPostOut : ScopePostDone ctx r (fun v => if v == n.sym then some info else live v) env1 (fun v c => if v = n.sym then False else done v c) done_out) :
    ScopePostDone ctx r live env done (fun v c => if v = n.sym then done v c else done_out v c) := by
  have hv := ctx.ha.resolved_valid; have hNeL : ∀ {v info0}, live v = some info0 → v ≠ n.sym := fun hLv hEq => by rw [hEq, hNoneN] at hLv; cases hLv
  refine ⟨⟨fun v c hLvNone hD => if hEq : v = n.sym then by subst v; simp [hD] else by simp only [hEq, ↓reduceIte]; exact hPostOut.1.nonLive v c (by simp [hEq, hLvNone]) (by simp [hEq, hD]),
    fun b info0 hfb hLv0 hNP c hD => by have hNe := hNeL hLv0; simp only [hNe, ↓reduceIte]; exact hPostOut.1.unfoldedOrOutside b info0 hfb (by simp [hNe, hLv0]) hNP c (by simp [hNe, hD]),
    fun b info0 hfb hLv0 hRt c hD hDj => by have hNe := hNeL hLv0; simp only [hNe, ↓reduceIte]; exact hPostOut.1.rootDisjointSlot b info0 hfb (by simp [hNe, hLv0]) hRt c (by simp [hNe, hD]) hDj⟩, ?_, ?_⟩
  · intro f hf hAf o ho hMutO hEsc
    obtain ⟨ob, eob, hOb, hEvOb, hDOut⟩ := hPostOut.2.1 f hf hAf o ho hMutO hEsc
    obtain ⟨bo, hfbo, _⟩ := hv.funcs_outputs_valid f hf o ho; have hboMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbo
    obtain ⟨_, ob', _, hOb', _, _, _, hSafe, _⟩ := ctx.hf.bounds_complete r hInv.hr bo hboMem.1; rw [hboMem.2, hOb, Option.some.injEq] at hOb'; subst ob'
    exact ⟨ob, eob, hOb, (evalPureBox_agreeOn_foldScope hSafe hAgR).symm.trans hEvOb, fun x hx => by simp [show o.buffer ≠ n.sym from fun hEq => hd.hNotEsc (hEq ▸ hEsc), hDOut x hx]⟩
  · intro b hb si hSl hSiR
    have hNeB : b.sym ≠ n.sym := fun hEq => by
      have hSlV := ctx.hf.slideInfoValid hb hSl; have hStAnc := hSlV.storeAt_anc_parent; rw [hSiR, hEq, hd.hStEq] at hStAnc
      have hParLt := LoopNest.parentOf_lt hv.tree_wf (Nat.ne_of_gt (hSiR ▸ hSlV.loopRef_pos)) hInv.hr
      exact Nat.not_le.mpr hParLt (LoopNest.Ancestor_le hv.tree_wf (Nat.lt_trans hParLt hInv.hr) hStAnc)
    obtain ⟨rawB, eRaw, hRaw, hEvRaw, hDOut⟩ := hPostOut.2.2 b hb si hSl hSiR
    obtain ⟨rawB', _, hRaw', _, _, _, hSafe, _, _⟩ := ctx.hf.bounds_complete r hInv.hr b hb; rw [hRaw, Option.some.injEq] at hRaw'; subst rawB'
    exact ⟨rawB, eRaw, hRaw, (evalPureBox_agreeOn_foldScope hSafe hAgR).symm.trans hEvRaw, fun x hx => by simp [hNeB, hDOut x hx]⟩

private theorem OwnedPre.step (hp : OwnedPre ctx r stBaseLen (n :: rest) env live done st) (hd : OwnedHead ctx r n)
    {env1 : Env} {info : LiveBufInfo} {st1 : RuntimeState}
    (hInv1 : SimInv ctx r env1 (fun v => if v == n.sym then some info else live v) (fun v c => if v = n.sym then False else done v c) st1)
    (hAgR : ∀ v, OkVarAtFoldScope ctx.fp r v → env1 v = env v) (hLenLe : st.heap.allocs.length ≤ st1.heap.allocs.length)
    (hNewEmpty1 : ∀ id : AllocId, stBaseLen ≤ id.id → ∀ a, st1.heap.get? id = some a → ∀ key, a.cells key = none)
    (hOwnedNewN : ctx.al.forest.parentOf? n.sym = none → ∀ id, info.rootBacking = .alloc id → stBaseLen ≤ id.id) :
    OwnedPre ctx r stBaseLen rest env1 (fun v => if v == n.sym then some info else live v) (fun v c => if v = n.sym then False else done v c) st1 := by
  obtain ⟨hnNotInR, hNdR⟩ := List.nodup_cons.mp hp.hNd
  refine ⟨fun m hm => hp.hSub m (List.mem_cons_of_mem _ hm), hNdR,
    fun m hm => by simp [beq_false_of_ne (show m.sym ≠ n.sym from fun h => hnNotInR (List.mem_map.mpr ⟨m, hm, h⟩)), hp.hNone m (List.mem_cons_of_mem _ hm)],
    fun l₁ l₂ ch pa tr hSp => hp.hOrd (n :: l₁) l₂ ch pa tr (by rw [List.cons_append, hSp]),
    fun m hm p tr hE pb hIntP hpEq => (hp.hParAvail m (List.mem_cons_of_mem _ hm) p tr hE pb hIntP hpEq).elim
      (fun hLvS => Or.inl (by by_cases hpN : p = n.sym <;> simp [hpN, hLvS]))
      (fun hInM => (List.mem_cons.mp (List.map_cons ▸ hInM)).elim (fun h => by subst h; exact Or.inl (by simp)) Or.inr),
    Nat.le_trans hp.hBaseLe hLenLe, hNewEmpty1,
    fun v hn0 info' hLv1 id' hBk hUnal' => by
      by_cases hvN : v = n.sym
      · subst v; simp only [beq_self_eq_true, ↓reduceIte, Option.some.injEq] at hLv1; subst info'; exact hOwnedNewN hUnal' id' hBk
      · simp only [beq_false_of_ne hvN, Bool.false_eq_true, ↓reduceIte] at hLv1; exact hp.hOwnedNew v hn0 info' hLv1 id' hBk hUnal',
    hInv1,
    by have hRst := hp.hPre.reset_owned_nil hp.hInv.hr hd.hInt (hd.hbSym ▸ hd.hStEq); rw [hd.hbSym] at hRst; exact hRst.env_congr hp.hInv.hr hAgR,
    by have hRst := hp.hSlide.reset_owned_nil hp.hInv.hr (hd.hbSym ▸ hd.hStEq); rw [hd.hbSym] at hRst; exact hRst.env_congr hp.hInv.hr hAgR⟩

private theorem OwnedBodyHyp.step {PostSems : Semaphores → Prop} (hNd : ((n :: rest).map (·.sym)).Nodup)
    (hBody : OwnedBodyHyp S C E Q ctx r body (n :: rest) env live done st PostSems)
    {env1 : Env} {info : LiveBufInfo} {st1 : RuntimeState} (hAgR : ∀ v, OkVarAtFoldScope ctx.fp r v → env1 v = env v)
    (hAgFF1 : ∀ v : Var, ctx.ap.nextVarId ≤ v.id → v.id < ctx.fp.nextVarId → env1 v = env v)
    (hLenLe : st.heap.allocs.length ≤ st1.heap.allocs.length) (hSems1 : st1.sems = st.sems) :
    OwnedBodyHyp S C E Q ctx r body rest env1 (fun v => if v == n.sym then some info else live v) (fun v c => if v = n.sym then False else done v c) st1 PostSems :=
  fun env_f live_f done_in st_in hInvF hPreF hSlideF hAgF hAgFFF hLvOut hLvIn hDoneIn hLenIn hSemsIn =>
    hBody env_f live_f done_in st_in hInvF hPreF hSlideF (fun v hvOk => (hAgF v hvOk).trans (hAgR v hvOk))
      (fun v hGe hLt => (hAgFFF v hGe hLt).trans (hAgFF1 v hGe hLt))
      (fun v hvNot => by simp only [List.map_cons, List.mem_cons, not_or] at hvNot; rw [hLvOut v hvNot.2]; simp [beq_false_of_ne hvNot.1])
      (fun m hm => (List.mem_cons.mp hm).elim (fun hmEq => hmEq ▸ by rw [hLvOut n.sym (List.nodup_cons.mp hNd).1]; simp) (hLvIn m))
      (fun v c hvNot => by simp only [List.map_cons, List.mem_cons, not_or] at hvNot; exact (hDoneIn v c hvNot.2).trans (by simp [hvNot.1]))
      (Nat.le_trans hLenLe hLenIn) (hSemsIn.trans hSems1)

private theorem agFoldFresh_withUncropped (hd : OwnedHead ctx r n) {envBase : Env} {bVal : BufferVal}
    (hBase : ∀ v : Var, ctx.ap.nextVarId ≤ v.id → v.id < ctx.fp.nextVarId → envBase v = env v) :
    ∀ v : Var, ctx.ap.nextVarId ≤ v.id → v.id < ctx.fp.nextVarId → withUncroppedEnv n envBase bVal v = env v := fun v hGe hLt => by
  unfold withUncroppedEnv; cases hu : n.uncroppedSym with
  | none => exact hBase v hGe hLt
  | some u =>
    have hULt : u.id < ctx.ap.nextVarId := (ctx.ha.uncropped_disjoint_hoisted n hd.hnMem u hu).2.1
    exact (Env.set_ne envBase _ (by var_omega)).trans (hBase v hGe hLt)

private theorem agFoldFresh_set_node (hd : OwnedHead ctx r n) {env0 : Env} {val : RuntimeVal}
    (h0 : ∀ v : Var, ctx.ap.nextVarId ≤ v.id → v.id < ctx.fp.nextVarId → env0 v = env v) :
    ∀ v : Var, ctx.ap.nextVarId ≤ v.id → v.id < ctx.fp.nextVarId → (env0.set n.sym val) v = env v := fun v hGe hLt => by
  have := (mem_buffers_sym_lt_nextVarId ctx.ha.resolved_valid hd.hInt.mem).2
  have := ctx.ha.san_init; have := ctx.ha.san_wf.init_le; have := ctx.ha.san_next_le
  exact (Env.set_ne env0 _ (by dsimp only [SimCtx.ap] at *; rw [← hd.hbSym]; var_omega)).trans (h0 v hGe hLt)

private theorem agFoldFresh_set_aliasFresh {sym : Var} (hGeFp : ctx.fp.nextVarId ≤ sym.id) {val : RuntimeVal} :
    ∀ v : Var, ctx.ap.nextVarId ≤ v.id → v.id < ctx.fp.nextVarId → (env.set sym val) v = env v := fun v _ hLt =>
  Env.set_ne env _ (by var_omega)

private theorem CompleteCtx.evalElemSize_ok (cctx : CompleteCtx ctx) (hd : OwnedHead ctx r n) (hInv : SimInv ctx r env live done st) :
    ∃ elemSize, evalPureInt ctx.opEnv.exprFns env n.elemSize = .ok elemSize ∧ elemSize ≥ 0 := by
  obtain ⟨es, hElRoot, hElNN⟩ := cctx.hIntElemSz n.expr hd.hInt.mem hd.hInt.notInput hd.hInt.notOutput hd.hInt.notConst
  exact ⟨es, by rw [evalPureInt_agreeOn_scope (hd.hNV.elemSize_safe hd.hInt.notInput hd.hInt.notOutput) hInv.hAg0,
    hd.hNV.eval_elemSize hd.hInt.notInput hd.hInt.notOutput hd.hInt.notConst ctx.hSan]; exact hElRoot, hElNN⟩

private theorem emptyFwdPad (hp : OwnedPre ctx r stBaseLen (n :: rest) env live done st) (hd : OwnedHead ctx r n)
    {parentSym : Var} {tr : AliasTransform} (hEdge : (n.sym, parentSym, tr) ∈ ctx.al.forest.parentOf)
    (pi : AliasParentInfo ctx env live st parentSym) (vBuf : BufferVal)
    (hBk : vBuf.backing = pi.baseBuf.backing ∨ vBuf.backing = .none) (hFwd : tr.isForward = true) (hPad : tr.isPadded = true) (c : Coord) :
    st.heap.readBuf vBuf c = none := by
  have hv := ctx.ha.resolved_valid
  obtain ⟨ch, pa, _, _, _, hChF, hPaF', _, _, _, ep⟩ := (ctx.hal.edges_valid n.sym parentSym tr hEdge).unpack
  rw [hd.hfn, Option.some.injEq] at hChF; subst ch; rw [pi.hPaF, Option.some.injEq] at hPaF'; subst pa
  have hPadP := ep.paddedProps hPad; have hPaUnal := hPadP.fwd_parentUnaliased hFwd; have hPaB := findNode?_basic ctx.hf pi.hPaF
  have hNotOut : ∀ j, ctx.spec.outputs[j]? = some parentSym → False := fun j hj => by have := hPaB.isOutput_eq; rw [hPadP.fwd_parent_notOutput hFwd, decide_eq_true_eq.mpr (List.mem_of_getElem? hj)] at this; cases this
  have hNotIn : ∀ i, ctx.spec.inputs[i]? = some parentSym → False := fun i hi => by have := hPaB.isInput_eq; rw [hPadP.fwd_parent_notInput hFwd, decide_eq_true_eq.mpr (List.mem_of_getElem? hi)] at this; cases this
  have hNotC : ∀ pb cb, ctx.spec.findBuffer? parentSym = some pb → pb.constant = some cb → False := fun pb cb hfpb hcb => by
    have hpbEq : pb = pi.parentNode.expr := Option.some.inj (hfpb.symm.trans ((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hPaB.expr_mem, hPaB.expr_sym_eq⟩))
    subst pb; have hCT : pi.parentNode.isConstant = true := by rw [hPaB.isConstant_eq, hcb]; rfl
    rw [hPadP.fwd_parent_notConst hFwd] at hCT; cases hCT
  unfold Heap.readBuf; split
  · rfl
  · by_cases hNone : vBuf.backing = .none; · simp [hNone]
    have hBaseEq : pi.baseBuf.backing = vBuf.backing := (hBk.resolve_right hNone).symm
    have hRootEq : pi.rootBacking = vBuf.backing := (pi.hBaseBacking.resolve_right (hBaseEq ▸ hNone)).symm.trans hBaseEq
    rcases pi.hCase with ⟨pInfo, hLvP, _, hRB, _⟩ | ⟨j, _, hj, _⟩ | ⟨i, _, hi, _⟩ | ⟨pb, cb, hfpb, hcb, _⟩
    · obtain ⟨pb, hfpb, _, _⟩ := hp.hInv.hLiveSound parentSym pInfo hLvP; have hpbSym := ((findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfpb).2
      have hLPP := hp.hInv.hLiveProps pb pInfo (hpbSym ▸ hfpb) (hpbSym.symm ▸ hLvP)
      have hPR : pb.sym = pInfo.rootSym := by rw [hLPP.hRootSym, hpbSym, findRoot_of_parentOf?_none hPaUnal]
      cases hLPP.hRoot with
      | extOut j _ hOR => exact (hNotOut j (by rw [← hpbSym, hPR]; exact hOR.output_at)).elim
      | extIn i _ hInR => exact (hNotIn i (by rw [← hpbSym, hPR]; exact hInR.input_at)).elim
      | constBuf rb cb hCR => exact (hNotC rb cb (by rw [← hpbSym, hPR]; exact hCR.findBuffer) hCR.constant_eq).elim
      | internal _ _ id0 hIR =>
        rw [hRootEq.symm.trans (hRB.symm.trans hIR.rootBacking_eq)]; dsimp only
        have hGeBase := hp.hOwnedNew parentSym ⟨pi.parentNode, pi.hPaF, (hPadP.fwd_storeAt_eq hFwd).trans hd.stNodeR⟩ pInfo hLvP id0 hIR.rootBacking_eq hPaUnal
        cases hg : st.heap.get? id0 with | none => rfl | some a => dsimp only; split <;> [exact hp.hNewEmpty id0 hGeBase a hg _; rfl]
    · exact (hNotOut j hj).elim
    · exact (hNotIn i hi).elim
    · exact (hNotC pb cb hfpb hcb).elim

/-- **Branch 1 (`parentOf? n.sym = none`)**: unified `OwnedSpec` for an unaliased internal root
    (`.allocate` + optional `sharedSym` `.cropBuffer` + optional `uncroppedSym` `.cloneBuffer` + exit free). -/
private theorem emitBufferDecl_alloc_spec {PostSems : Semaphores → Prop}
    (hp : OwnedPre ctx r stBaseLen (n :: rest) env live done st) (hd : OwnedHead ctx r n)
    (hBody : OwnedBodyHyp S C E Q ctx r body (n :: rest) env live done st PostSems) (hRec : OwnedRec S C E Q ctx r body stBaseLen rest PostSems)
    (hParOf : ctx.al.forest.parentOf? n.sym = none) :
    OwnedSpec S C E body Q ctx env st (emitBufferDecl ctx.al n (rest.foldr (emitBufferDecl ctx.al) body)) (ScopeOwnedPost ctx r env live done st PostSems) := by
  have hFoldPos : ∀ (d : Nat) (k : Int), (ctx.fp.dimFoldAt n.sym d).map (·.factor) = some k → 0 < k := fun d k hk => by
    cases hDF : ctx.fp.dimFoldAt n.sym d with | none => simp [hDF] at hk | some _ =>
      simp only [hDF, Option.map_some, Option.some.injEq] at hk; subst k; obtain ⟨_, _, hDFV⟩ := ctx.hf.dimFoldValid hd.hInt.mem (hd.hbSym.symm ▸ hDF); exact hDFV.factor_pos
  set physBox := ctx.al.physBoundsAtStore n.sym
  have hPhysProps : BoxSafe (OkVarAtFoldScope ctx.fp r) physBox ∧ isBoundedBox physBox = true ∧ physBox.length = n.expr.dims.length ∧
      (n.sym ∈ ctx.al.forest.wasGrown → ctx.al.forest.physBoundsOf? n.sym = some physBox ∧ BoxEvalCovers ctx.opEnv.exprFns env hd.origBox physBox) ∧
      (n.sym ∉ ctx.al.forest.wasGrown → physBox = hd.origBox) := by
    by_cases hG : n.sym ∈ ctx.al.forest.wasGrown
    · obtain ⟨nG, pBox, oBox, gv⟩ := ctx.hal.grown_valid n.sym hG
      have hFnG := gv.findNode; rw [hd.hfn, Option.some.injEq] at hFnG; subst nG; have hOBG := gv.origBounds; rw [hd.stNodeR, hd.origBoxAt, Option.some.injEq] at hOBG; subst oBox
      rw [show physBox = pBox by unfold physBox AliasedPipeline.physBoundsAtStore; rw [gv.physBounds]]
      refine ⟨hd.stNodeR ▸ gv.boxSafe, gv.bounded, gv.rank_eq, fun _ => ⟨gv.physBounds, fun eO eP hO hP c hc => ?_⟩, fun hNG => absurd hG hNG⟩
      obtain ⟨eO', hO', hSub⟩ := gv.covers_orig ctx.opEnv.exprFns env eP hP; rw [hO, Except.ok.injEq] at hO'; subst eO'; exact hSub c hc
    · have hPBNone : ctx.al.forest.physBoundsOf? n.sym = none := by cases h0 : ctx.al.forest.physBoundsOf? n.sym with | none => rfl | some _ => exact absurd (ctx.hal.physBounds_only_grown n.sym (by simp [h0])) hG
      rw [show physBox = hd.origBox by unfold physBox AliasedPipeline.physBoundsAtStore; rw [hPBNone, hd.hfn]; dsimp only; rw [hd.stNodeR, hd.origBoxAt]; rfl]
      exact ⟨hd.hOrigSafe, hd.hOrigBnd, hd.hOrigLen, fun hG' => absurd hG' hG, fun _ => rfl⟩
  have hPhysComp : C → CompleteCtx ctx → ∃ eP, evalPureBox ctx.opEnv.exprFns env physBox = .ok eP := fun _ cctx =>
    if hG : n.sym ∈ ctx.al.forest.wasGrown then cctx.evalPhysBounds_ok hp.hInv hG hd.hfn hd.stNodeR (hPhysProps.2.2.2.1 hG).1
    else by rw [hPhysProps.2.2.2.2 hG]; exact cctx.evalRawBounds_ok hp.hInv hd.hInt.mem hd.hInt.notConst hd.hOrigBox'
  have hDimsExprEq : (physBox.zipIdx.map fun (iv, d) => { bounds := iv, stride := none, foldFactor := (ctx.fp.dimFoldAt n.sym d).map (fun (fi : DimFoldInfo) => Expr.const fi.factor) : DimExpr }) =
      (physBox.zipIdx.map fun (iv, d) => { bounds := iv, stride := none, foldFactor := ((ctx.fp.dimFoldAt n.sym d).map DimFoldInfo.factor).map Expr.const : DimExpr }) :=
    List.map_congr_left fun ⟨_, d⟩ _ => by dsimp only; cases ctx.fp.dimFoldAt n.sym d <;> simp
  have hFinishRoot : ∀ (elemSize : Int) {rawDims : List DimVal} {ePhysBox eOrigBox : List (Option Int × Option Int)},
      (∀ d dv, rawDims[d]? = some dv → dv.stride = 1 ∧ dv.foldFactor = ((ctx.fp.dimFoldAt n.sym d).map (·.factor)).getD DimVal.unfolded) →
      evalPureBox ctx.opEnv.exprFns env hd.origBox = .ok eOrigBox → evalPureBox ctx.opEnv.exprFns env physBox = .ok ePhysBox →
      (n.sym ∉ ctx.al.forest.wasGrown → physBox = hd.origBox ∧ ePhysBox = eOrigBox) →
      (∀ c, MathBuf.CoordInOptBox eOrigBox c → MathBuf.CoordInOptBox ePhysBox c) → rawDims.length = physBox.length →
      (∀ (d : Nat) (dv : DimVal) oi, rawDims[d]? = some dv → ePhysBox[d]? = some oi → oi = (some dv.min, some dv.max)) →
      (∀ c, (∀ (i : Nat) (d : DimVal), rawDims[i]? = some d → d.Contains (c.getD i 0)) ↔ MathBuf.CoordInOptBox ePhysBox c) →
      let shBuf : BufferVal := { backing := .alloc ⟨st.heap.allocs.length⟩, elemSize := elemSize, dims := rawDims, coordMap := CoordMap.identity rawDims.length }
      let fullBuf := match ctx.al.forest.sharedSym? n.sym with | some _ => shBuf.cropBuffer eOrigBox | none => shBuf
      let envBase := match ctx.al.forest.sharedSym? n.sym with | some shSym => (env.set shSym (.buf shBuf)).set n.sym (.buf fullBuf) | none => env.set n.sym (.buf fullBuf)
      OwnedSpec S C E body Q ctx envBase { st with heap := ⟨st.heap.allocs ++ [Alloc.empty rawDims elemSize n.expr.storage]⟩ }
        (withUncroppedStmt n (rest.foldr (emitBufferDecl ctx.al) body)) (fun st_out => ScopeOwnedPost ctx r env live done st PostSems { st_out with heap := st_out.heap.freeIfAlive ⟨st.heap.allocs.length⟩ }) := by
    intro elemSize rawDims ePhysBox eOrigBox hAllD hEvOrig hEvPhys hPU hOSub hLenRaw hDimEq hContIff shBuf fullBuf envBase
    have hAR := hp.hInv.afterRootAlloc (elemSize := elemSize) hd.hnMem hd.hInt hd.hStEq hParOf (hp.hNone n List.mem_cons_self)
      hAllD hd.origBoxAt hEvOrig hEvPhys hPhysProps.1 (fun hG => (hPhysProps.2.2.2.1 hG).1) hPU hOSub (hLenRaw.trans hPhysProps.2.2.1) hDimEq hContIff
    dsimp only [Heap.alloc] at hAR; rcases hAR with ⟨hIdEq, _, hInv1, hAgR⟩
    have hLenLe : st.heap.allocs.length ≤ ({ st with heap := ⟨st.heap.allocs ++ [Alloc.empty rawDims elemSize n.expr.storage]⟩ } : RuntimeState).heap.allocs.length := by simp
    have hNewEmpty1 : ∀ id' : AllocId, stBaseLen ≤ id'.id → ∀ a, (⟨st.heap.allocs ++ [Alloc.empty rawDims elemSize n.expr.storage]⟩ : Heap).get? id' = some a → ∀ key, a.cells key = none := fun id' hGe a hg key => by
      by_cases hLt : id'.id < st.heap.allocs.length
      · simp only [Heap.get?, List.getElem?_append_left hLt] at hg; exact hp.hNewEmpty id' hGe a hg key
      · have hEqId : id'.id = st.heap.allocs.length := by have := (List.getElem?_eq_some_iff.mp hg).1; simp at this; omega
        simp only [Heap.get?, hEqId, List.getElem?_append_right (Nat.le_refl _), Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hg; subst a; rfl
    have hAgFFBase : ∀ v : Var, ctx.ap.nextVarId ≤ v.id → v.id < ctx.fp.nextVarId → envBase v = env v := by
      dsimp only [envBase]; cases hSh' : ctx.al.forest.sharedSym? n.sym with
      | none => exact agFoldFresh_set_node hd (fun _ _ _ => rfl)
      | some shSym =>
        obtain ⟨p, hpF, hpEq⟩ := Option.map_eq_some_iff.mp hSh'
        have hShGe : ctx.fp.nextVarId ≤ shSym.id := (ctx.hal.fresh_syms_range shSym (List.mem_append_left _ (List.mem_map.mpr ⟨p, List.mem_of_find?_eq_some hpF, hpEq⟩))).1
        exact agFoldFresh_set_node hd (agFoldFresh_set_aliasFresh hShGe)
    have hLkBase : envBase.lookupBuf n.sym = some fullBuf := by dsimp only [envBase]; cases ctx.al.forest.sharedSym? n.sym <;> simp [env_lookupBuf_set_same]
    refine (OwnedSpec.withUncropped (sizeOf_le_foldr_emitBufferDecl ctx.al rest body) hLkBase (hRec (hp.step hd hInv1 hAgR hLenLe hNewEmpty1 fun _ _ h => by cases h; exact hp.hBaseLe) (hBody.step hp.hNd hAgR (agFoldFresh_withUncropped hd hAgFFBase) hLenLe rfl))).conseq ?_
    rintro st_out ⟨done_out, hInvOut, hPostOut, hLenOut, hSemsOut⟩
    obtain ⟨hInvExit, hLenExit⟩ := hp.hInv.afterFree hd.hInt hd.hbSym (hp.hNone n List.mem_cons_self) rfl hIdEq (by simp only [List.length_append, List.length_singleton] at hLenOut; omega) hInvOut
    exact ⟨_, hInvExit, liftScopePostDone hd hp.hInv (hp.hNone n List.mem_cons_self) hAgR hPostOut, hLenExit, hSemsOut⟩
  have hAlloc := fun {dst bdy} (hLeB : sizeOf body ≤ sizeOf bdy) => OwnedSpec.allocate (S := S) (C := C) (E := E) (target := body) (Q := Q) (st := st) (Post := ScopeOwnedPost ctx r env live done st PostSems) (dst := dst) (storage := n.expr.storage) (body := bdy) hLeB
    (hd.hNV.elemSize_safe hd.hInt.notInput hd.hInt.notOutput).1 hPhysProps.1 hPhysProps.2.1 hFoldPos (fun _ cctx => cctx.evalElemSize_ok hd hp.hInv) hPhysComp
  simp only [emitBufferDecl, hParOf]; rw [hDimsExprEq]
  have hRestLe : sizeOf body ≤ sizeOf (rest.foldr (emitBufferDecl ctx.al) body) := sizeOf_le_foldr_emitBufferDecl ctx.al rest body
  have hUncLe : sizeOf body ≤ sizeOf (withUncroppedStmt n (rest.foldr (emitBufferDecl ctx.al) body)) := Nat.le_trans hRestLe (sizeOf_le_withUncroppedStmt n _)
  cases hSh : ctx.al.forest.sharedSym? n.sym with
  | none =>
    have hNG : n.sym ∉ ctx.al.forest.wasGrown := fun hG => by have := (ctx.hal.sharedSyms_complete n.sym).mp hG; simp [hSh] at this
    refine hAlloc hUncLe fun elemSize rawDims ePhysBox hAllD hEvPhys hLenRaw hDimEq hContIff => ?_
    have hEqO := hPhysProps.2.2.2.2 hNG; have hF := hFinishRoot elemSize hAllD (hEqO ▸ hEvPhys) hEvPhys (fun _ => ⟨hEqO, rfl⟩) (fun _ h => h) hLenRaw hDimEq hContIff; simp only [hSh, withUncroppedStmt] at hF; exact hF
  | some shSym =>
    simp only [hd.stNodeR, hd.origBoxAt, Option.getD_some]; have hG : n.sym ∈ ctx.al.forest.wasGrown := (ctx.hal.sharedSyms_complete n.sym).mpr (by simp [hSh])
    obtain ⟨_, _, _, _, _, _, _, _, _, _, _, hShFresh, _⟩ := emitBufferDecl_vars_fresh hp.hInv.hr hd.hnMem
    refine hAlloc (by cases n.uncroppedSym <;> simp <;> omega) fun elemSize rawDims ePhysBox hAllD hEvPhys hLenRaw hDimEq hContIff => cropOrigFresh hd hp.hInv hUncLe (hShFresh shSym hSh).1 fun eOrigBox hEvOrig => ?_
    have hF := hFinishRoot elemSize hAllD hEvOrig hEvPhys (fun hNG => absurd hG hNG) ((hPhysProps.2.2.2.1 hG).2 eOrigBox ePhysBox hEvOrig hEvPhys) hLenRaw hDimEq hContIff; simp only [hSh, withUncroppedStmt] at hF; exact hF

/-- Helper for the `shiftedMakeBuffer` arm: purity of `shiftedAtCoords` and sound/complete `atVals ↔ offVals` bridges. -/
private theorem shiftedAtCoords_pure (hd : OwnedHead ctx r n) {offs : List Expr} (inh : List Bool)
    (hOffsSafe : ∀ e ∈ offs, ExprSafe (OkVarAtScope ctx.spec ctx.ap.resolved ctx.ap.sanitizer 0) e) :
    isPureExprOptList (shiftedAtCoords hd.origBox offs inh) = true :=
  isPureExprOptList_of_forall _ fun s? hs? e he => by
    obtain ⟨⟨iv, d⟩, hmem, hEq⟩ := List.mem_map.mp hs?; cases hInhD : inh.getD d false with
    | true => simp only [hInhD, ↓reduceIte] at hEq; rw [← hEq] at he; cases he
    | false =>
      simp only [hInhD, Bool.false_eq_true, ↓reduceIte] at hEq; rw [← hEq, Option.some.injEq] at he; subst e
      obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hmem; have hkL : k < hd.origBox.length := by simpa using hk
      rw [List.getElem_zipIdx] at hgk; simp only [Nat.zero_add, Prod.mk.injEq] at hgk; rcases hgk with ⟨h1, rfl⟩
      have hpLo : isPureExpr (iv.min.getD (.const 0)) = true := by cases hm : iv.min with | none => rfl | some eL => exact ((hd.hOrigSafe iv (h1 ▸ List.getElem_mem hkL)).1 eL hm).1
      have hpOff : isPureExpr (offs.getD k (.const 0)) = true := if hkO : k < offs.length then by
        simp only [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hkO, Option.getD_some]; exact (hOffsSafe offs[k] (List.getElem_mem hkO)).1
        else by simp [List.getD_eq_getElem?_getD, List.getElem?_eq_none (Nat.le_of_not_lt hkO), isPureExpr]
      unfold simpAddOff; split <;> [exact hpOff; (split <;> [exact hpLo; simp only [Expr.add, isPureExpr, hpLo, hpOff, Bool.and_self]])]
private theorem shiftedOrigLo_eval (hd : OwnedHead ctx r n) {eChild : List (Option Int × Option Int)} {rawDims : List DimVal} {d : Nat}
    (hdC : d < hd.origBox.length) (hdR : d < rawDims.length) (hEvC : evalPureBox ctx.opEnv.exprFns env hd.origBox = .ok eChild)
    (hDimEq : ∀ (d' : Nat) (dv : DimVal) oi, rawDims[d']? = some dv → eChild[d']? = some oi → oi = (some dv.min, some dv.max)) :
    ∃ eL, hd.origBox[d].min = some eL ∧ evalPureInt ctx.opEnv.exprFns env eL = .ok rawDims[d].min ∧ isPureExpr eL = true := by
  have hBndD := List.all_eq_true.mp hd.hOrigBnd hd.origBox[d] (List.getElem_mem hdC); simp only [isBoundedInterval, Bool.and_eq_true, Option.isSome_iff_exists] at hBndD
  obtain ⟨⟨eL, hL⟩, _⟩ := hBndD; obtain ⟨oi, hGetE, hEvIv⟩ := (evalPureBox_getElem?_ok hEvC).2 d hd.origBox[d] (List.getElem?_eq_getElem hdC)
  rw [hDimEq d rawDims[d] oi (List.getElem?_eq_getElem hdR) hGetE] at hEvIv
  exact ⟨eL, hL, by have h0 := ((evalPureInterval_iff ..).mp hEvIv).1; rw [hL] at h0; exact h0, ((hd.hOrigSafe hd.origBox[d] (List.getElem_mem hdC)).1 eL hL).1⟩
private theorem shiftedAtCoords_extract_offs (hd : OwnedHead ctx r n) (hAg0 : ∀ v, OkVarAtScope ctx.spec ctx.ap.resolved ctx.ap.sanitizer 0 v → env v = ctx.sanEnv v)
    {offs : List Expr} {inh : List Bool} {eChild : List (Option Int × Option Int)} {rawDims : List DimVal} {atVals : List (Option Int)}
    (hOffsLen : offs.length = hd.origBox.length) (hOffsSafe : ∀ e ∈ offs, ExprSafe (OkVarAtScope ctx.spec ctx.ap.resolved ctx.ap.sanitizer 0) e)
    (hInhZ : ∀ d < hd.origBox.length, inh.getD d false = true → isConstZero (offs.getD d (.const 0)) = true)
    (hEvChild : evalPureBox ctx.opEnv.exprFns env hd.origBox = .ok eChild) (hLenRaw : rawDims.length = hd.origBox.length)
    (hDimEq : ∀ (d : Nat) (dv : DimVal) oi, rawDims[d]? = some dv → eChild[d]? = some oi → oi = (some dv.min, some dv.max))
    (hEvAtPure : evalOptIntExprList ctx.opEnv.exprFns (fun _ => false) env {} (shiftedAtCoords hd.origBox offs inh) = .ok (atVals, {})) :
    atVals.length = n.expr.dims.length ∧ ∃ offVals, offs.mapM (evalPureInt ctx.opEnv.exprFns ctx.sanEnv) = .ok offVals ∧
      ∀ d dv, rawDims[d]? = some dv → (inh.getD d false = true → atVals[d]? = some none) ∧ (inh.getD d false = false → atVals[d]? = some (some (dv.min + offVals.getD d 0))) := by
  obtain ⟨hAtLen0, hAtGet⟩ := (evalOptIntExprList_getElem_iff (shiftedAtCoords_pure hd inh hOffsSafe)).mp hEvAtPure
  have hAtLen : atVals.length = n.expr.dims.length := by rw [hAtLen0]; simp [shiftedAtCoords, hd.hOrigLen]
  have hOffExists : ∀ (d : Nat) (hdO : d < offs.length), ∃ v : Int, evalPureInt ctx.opEnv.exprFns env (offs[d]'hdO) = .ok v ∧
      (inh.getD d false = true → v = 0 ∧ atVals[d]? = some none) ∧ (inh.getD d false = false → ∀ dv, rawDims[d]? = some dv → atVals[d]? = some (some (dv.min + v))) := fun d hdO => by
    have hdC : d < hd.origBox.length := hOffsLen ▸ hdO; have hdAt : d < atVals.length := by have := hd.hOrigLen; omega
    have hAtD := hAtGet d (if inh.getD d false then none else some (simpAddOff (hd.origBox[d].min.getD (.const 0)) offs[d])) (atVals[d]'hdAt)
      (by dsimp only [shiftedAtCoords]; rw [List.getElem?_map, List.getElem?_zipIdx, List.getElem?_eq_getElem hdC]; simp [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hdO]) (List.getElem?_eq_getElem hdAt)
    cases hInh : inh.getD d false with
    | true =>
      simp only [hInh, ↓reduceIte] at hAtD; have hZ := hInhZ d hdC hInh
      rw [show offs.getD d (.const 0) = offs[d] by simp [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hdO]] at hZ
      have hAtN : atVals[d] = none := by cases h0 : atVals[d] <;> [rfl; (rw [h0] at hAtD; cases hAtD)]
      exact ⟨0, isConstZero_evalPureInt hZ, fun _ => ⟨rfl, by rw [List.getElem?_eq_getElem hdAt, hAtN]⟩, fun h => by cases h⟩
    | false =>
      simp only [hInh, Bool.false_eq_true, ↓reduceIte] at hAtD
      cases hAtV : atVals[d]'hdAt with | none => rw [hAtV] at hAtD; cases hAtD | some vAt =>
        rw [hAtV] at hAtD; have hRawD : d < rawDims.length := by omega
        obtain ⟨eL, hL, hEvLo, hpLo⟩ := shiftedOrigLo_eval hd hdC hRawD hEvChild hDimEq
        rw [hL, Option.getD_some] at hAtD; obtain ⟨vb, hEvOff, hSumEq⟩ := simpAddOff_inv_pure hpLo hEvLo hAtD
        refine ⟨vb, hEvOff, (fun h => by cases h), fun _ dv hdv => ?_⟩; rw [List.getElem?_eq_getElem hRawD, Option.some.injEq] at hdv; subst dv; rw [List.getElem?_eq_getElem hdAt, hAtV, hSumEq]
  let offVals : List Int := (List.range offs.length).map fun d => if hd0 : d < offs.length then (hOffExists d hd0).choose else 0
  refine ⟨hAtLen, offVals, ?_, fun d dv hdv => ?_⟩
  · rw [← mapM_evalPureInt_agreeOn_scope hAg0 hOffsSafe]; refine mapM_except_eq_ok_iff.mpr ⟨by simp [offVals], fun d oe ov h1 h2 => ?_⟩
    have hd0 : d < offs.length := (List.getElem?_eq_some_iff.mp h1).1; rw [List.getElem?_eq_getElem hd0, Option.some.injEq] at h1; subst oe
    simp only [offVals, List.getElem?_map, List.getElem?_range hd0, Option.map_some, Option.some.injEq, hd0, ↓reduceDIte] at h2; subst ov; exact (hOffExists d hd0).choose_spec.1
  · have hdO : d < offs.length := by have := (List.getElem?_eq_some_iff.mp hdv).1; omega
    exact ⟨fun hT => ((hOffExists d hdO).choose_spec.2.1 hT).2,
      fun hF => (show offVals.getD d 0 = (hOffExists d hdO).choose by simp [offVals, List.getD_eq_getElem?_getD, hdO]).symm ▸ (hOffExists d hdO).choose_spec.2.2 hF dv hdv⟩
private theorem shiftedAtCoords_build (hd : OwnedHead ctx r n) (hAg0 : ∀ v, OkVarAtScope ctx.spec ctx.ap.resolved ctx.ap.sanitizer 0 v → env v = ctx.sanEnv v)
    {offs : List Expr} (inh : List Bool) {eOrigBox : List (Option Int × Option Int)} {rawDims : List DimVal} {offVals : List Int}
    (hOffsLen : offs.length = hd.origBox.length) (hOffsSafe : ∀ e ∈ offs, ExprSafe (OkVarAtScope ctx.spec ctx.ap.resolved ctx.ap.sanitizer 0) e)
    (hEvOrig : evalPureBox ctx.opEnv.exprFns env hd.origBox = .ok eOrigBox) (hLenRaw : rawDims.length = hd.origBox.length)
    (hDimEq : ∀ (d : Nat) (dv : DimVal) oi, rawDims[d]? = some dv → eOrigBox[d]? = some oi → oi = (some dv.min, some dv.max))
    (hOffSan : offs.mapM (evalPureInt ctx.opEnv.exprFns ctx.sanEnv) = .ok offVals) :
    evalOptIntExprList ctx.opEnv.exprFns (fun _ => false) env {} (shiftedAtCoords hd.origBox offs inh) =
      .ok ((rawDims.zipIdx).map (fun (dv, d) => if inh.getD d false then none else some (dv.min + offVals.getD d 0)), {}) := by
  refine (evalOptIntExprList_getElem_iff (shiftedAtCoords_pure hd inh hOffsSafe)).mpr ⟨by simp [shiftedAtCoords, hLenRaw], fun d oe ov h1 h2 => ?_⟩
  have hdL : d < hd.origBox.length := by have := (List.getElem?_eq_some_iff.mp h1).1; simpa [shiftedAtCoords] using this
  have hdR : d < rawDims.length := hLenRaw.symm ▸ hdL; have hdO : d < offs.length := hOffsLen.symm ▸ hdL
  simp only [shiftedAtCoords, List.getElem?_map, List.getElem?_zipIdx, List.getElem?_eq_getElem hdL, Option.map_some, Nat.zero_add, Option.some.injEq] at h1; subst oe
  simp only [List.getElem?_map, List.getElem?_zipIdx, List.getElem?_eq_getElem hdR, Option.map_some, Nat.zero_add, Option.some.injEq] at h2; subst ov
  cases hInh : inh.getD d false with
  | true => simp
  | false =>
    simp only [Bool.false_eq_true, ↓reduceIte]; obtain ⟨eL, hL, hEvLo, _⟩ := shiftedOrigLo_eval hd hdL hdR hEvOrig hDimEq
    have hOffValLen : offVals.length = offs.length := (mapM_except_eq_ok_iff.mp hOffSan).1.symm
    have hEvOffEnv := (evalPureInt_agreeOn_scope (hOffsSafe offs[d] (List.getElem_mem hdO)) hAg0).trans
      ((mapM_except_eq_ok_iff.mp hOffSan).2 d offs[d] (offVals[d]'(by omega)) (List.getElem?_eq_getElem hdO) (List.getElem?_eq_getElem (by omega)))
    rw [hL, Option.getD_some, show offs.getD d (.const 0) = offs[d] by simp [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hdO],
      show offVals.getD d 0 = offVals[d]'(by omega) by simp [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem (show d < offVals.length by omega)]]
    exact evalPureInt_simpAddOff (hOffsSafe offs[d] (List.getElem_mem hdO)).1 hEvLo hEvOffEnv

/-- Helper for the `shiftedMakeBuffer` arm of `emitBufferDecl_alias_spec`. -/
private theorem emitBufferDecl_shiftedMakeBuffer_spec {PostSems : Semaphores → Prop}
    (hp : OwnedPre ctx r stBaseLen (n :: rest) env live done st) (hd : OwnedHead ctx r n)
    {parentSym : Var} {tr : AliasTransform} (hEdge : (n.sym, parentSym, tr) ∈ ctx.al.forest.parentOf)
    (pi : AliasParentInfo ctx env live st parentSym) {offs : List Expr} {inh : List Bool}
    (hEk : tr.emitKind = .shiftedMakeBuffer offs inh) (hFinishAlias : AliasFinish S C E Q ctx r body n rest env live done st PostSems) :
    OwnedSpec S C E body Q ctx env st
      (.makeBuffer n.sym (some (.bufferAt (emitBackingSymForAlias ctx.al parentSym) (shiftedAtCoords hd.origBox offs inh))) (some n.elemSize)
        ((hd.origBox.zipIdx).map fun (iv, d) => { bounds := iv, stride := none, foldFactor := if inh.getD d false then (ctx.al.effectiveDimFoldAt n.sym d).map (fun fi => Expr.const fi.factor) else none })
        (withUncroppedStmt n (rest.foldr (emitBufferDecl ctx.al) body))) (ScopeOwnedPost ctx r env live done st PostSems) := by
  obtain ⟨ch, pa, _, _, _, hChF, hPaF', _, _, _, ep⟩ := (ctx.hal.edges_valid n.sym parentSym tr hEdge).unpack
  rw [hd.hfn, Option.some.injEq] at hChF; subst ch; rw [pi.hPaF, Option.some.injEq] at hPaF'; subst pa
  have hEkV := ep.emitKind_valid; simp only [AliasEdgeEmitKindValid, hEk] at hEkV
  have hOffsLen : offs.length = hd.origBox.length := by rw [hEkV.offs_eq, ep.offsets_len, hd.hOrigLen]
  have hOffsSafe : ∀ e ∈ offs, ExprSafe (OkVarAtScope ctx.spec ctx.ap.resolved ctx.ap.sanitizer 0) e := fun e he => ep.offsets_safe e (hEkV.offs_eq ▸ he)
  set ffShift : Nat → Option Int := fun d => (if inh.getD d false then ctx.al.effectiveDimFoldAt n.sym d else none).map (·.factor)
  have hpAt : isPureExprOptList (shiftedAtCoords hd.origBox offs inh) = true := shiftedAtCoords_pure hd inh hOffsSafe
  have hFoldPosShift : ∀ d k, ffShift d = some k → 0 < k := fun d k hk => by
    dsimp only [ffShift] at hk; split at hk
    · cases hDF : ctx.al.effectiveDimFoldAt n.sym d with | none => simp [hDF] at hk | some _ => simp only [hDF, Option.map_some, Option.some.injEq] at hk; subst k; exact effectiveDimFoldAt_factor_pos ctx.hal hDF
    · simp at hk
  have hMbDimsEq : ((hd.origBox.zipIdx).map fun (iv, d) => { bounds := iv, stride := none, foldFactor := if inh.getD d false then (ctx.al.effectiveDimFoldAt n.sym d).map (fun fi => Expr.const fi.factor) else none : DimExpr }) =
      ((hd.origBox.zipIdx).map fun (iv, d) => { bounds := iv, stride := none, foldFactor := (ffShift d).map Expr.const : DimExpr }) :=
    List.map_congr_left fun ⟨_, d⟩ _ => by dsimp only [ffShift]; split <;> [cases ctx.al.effectiveDimFoldAt n.sym d <;> simp; rfl]
  have hFinish : ∀ {elemSize : Int} {rawDims : List DimVal} {eChild : List (Option Int × Option Int)} {atVals : List (Option Int)} {offVals : List Int},
      elemSize ≥ 0 → evalPureBox ctx.opEnv.exprFns env hd.origBox = .ok eChild → tr.offsets.mapM (evalPureInt ctx.opEnv.exprFns ctx.sanEnv) = .ok offVals →
      rawDims.length = hd.origBox.length → atVals.length = n.expr.dims.length →
      (∀ d dv, rawDims[d]? = some dv → dv.stride = 1 ∧ dv.allocExtent ≥ 0 ∧ dv.foldFactor = (ffShift d).getD DimVal.unfolded ∧
        (inh.getD d false = true → atVals[d]? = some none) ∧ (inh.getD d false = false → atVals[d]? = some (some (dv.min + offVals.getD d 0)))) →
      (∀ (d : Nat) (dv : DimVal) oi, rawDims[d]? = some dv → eChild[d]? = some oi → oi = (some dv.min, some dv.max)) →
      (∀ c, (∀ (i : Nat) (d : DimVal), rawDims[i]? = some d → d.Contains (c.getD i 0)) ↔ MathBuf.CoordInOptBox eChild c) →
      ∃ viewBuf, buildMakeBufferVal (some (.ptr (pi.baseBuf.bufferAt atVals))) elemSize rawDims = .ok viewBuf ∧ viewBuf.validate = true ∧
        OwnedSpec S C E body Q ctx (env.set n.sym (.buf viewBuf)) st (withUncroppedStmt n (rest.foldr (emitBufferDecl ctx.al) body)) (ScopeOwnedPost ctx r env live done st PostSems) := by
    intro elemSize rawDims eChild atVals offVals hElNN hEvChild hOffSan hLenRaw hAtLen hRawAllD' hDimEq hContRaw
    obtain ⟨viewBuf, hBuild, hVal, _, _, _, _, hBk0⟩ := shiftedMakeBuffer_any_props hElNN
      (fun d hdM => by obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hdM; have := (hRawAllD' k d (by rw [List.getElem?_eq_getElem hk, hgk])).1; omega)
      (fun d hdM => by obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hdM; exact (hRawAllD' k d (by rw [List.getElem?_eq_getElem hk, hgk])).2.1)
    obtain ⟨hInv1, hAgR⟩ := hp.hInv.extendAlias_shiftedMakeBuffer hd.hnMem hd.hInt hd.hbSym hd.hStEq (hp.hNone n List.mem_cons_self)
      hEdge hEk pi hOffSan hd.origBoxAt hEvChild hElNN (hLenRaw.trans hd.hOrigLen) hAtLen hRawAllD' hDimEq hContRaw hBuild (emptyFwdPad hp hd hEdge pi viewBuf hBk0)
    exact ⟨viewBuf, hBuild, hVal, hFinishAlias (by simp [env_lookupBuf_set_same]) hInv1 hAgR (agFoldFresh_withUncropped hd (agFoldFresh_set_node hd (fun _ _ _ => rfl)))⟩
  have hUncLe : sizeOf body ≤ sizeOf (withUncroppedStmt n (rest.foldr (emitBufferDecl ctx.al) body)) :=
    Nat.le_trans (sizeOf_le_foldr_emitBufferDecl ctx.al rest body) (sizeOf_le_withUncroppedStmt n _)
  refine ⟨fun hS st' hEv => ?_, fun hC cctx => ?_, fun hE {_ _} hPath => ?_⟩
  · cases hEv with
    | @makeBuffer_ok _ _ st₁ st₂ st₃ _ _ _ _ _ elemSize baseVal? rawDims viewBuf _ hEvEl hBaseEv hEvDims hBuild hVal hWithClone =>
      have hSt1 : st₁ = st := ((evalIntExpr_ok_iff_evalPureInt_ok (td := fun _ => true) (st := st) (hd.hNV.elemSize_safe hd.hInt.notInput hd.hInt.notOutput).1).mp hEvEl).2; subst st₁
      obtain ⟨bv, hEvBase, rfl⟩ := hBaseEv; simp only [Expr.bufferAt, evalExpr, pi.hLkBase, bind, Except.bind] at hEvBase
      split_ok hEvBase : evalOptIntExprList ctx.rtEnv.exprFns (fun _ => true) env st (shiftedAtCoords hd.origBox offs inh) => ⟨atVals, st2'⟩, hEvAt
      simp only [Except.ok.injEq, Prod.mk.injEq] at hEvBase; rcases hEvBase with ⟨rfl, rfl⟩
      rw [ctx.hRef.exprFns_eq] at hEvAt; obtain ⟨hEvAtPure, rfl⟩ := (evalOptIntExprList_of_pure_ok_iff hpAt).mp hEvAt
      rw [hMbDimsEq] at hEvDims; obtain ⟨hst3, _, hExtNN, hAllD, eChild, hEvChild, hLenRaw, hDimEq, hContRaw⟩ := evalDimExprs_alloc_props (boxSafe_true_of_foldScope hd.hOrigSafe) hd.hOrigBnd hFoldPosShift hEvDims; subst st₃
      have hElNN : elemSize ≥ 0 := by unfold BufferVal.validate at hVal; simp only [Bool.and_eq_true, decide_eq_true_eq] at hVal; unfold buildMakeBufferVal at hBuild; cases hPtr : pi.baseBuf.bufferAt atVals <;> (simp [hPtr] at hBuild; subst hBuild; exact hVal.1)
      obtain ⟨hAtLen, offVals, hOffSan0, hAtRel⟩ := shiftedAtCoords_extract_offs hd hp.hInv.hAg0 hOffsLen hOffsSafe (fun d hdC => hEkV.inh_zero_off d (hd.hOrigLen ▸ hdC)) (ctx.hRef.exprFns_eq ▸ hEvChild) hLenRaw hDimEq hEvAtPure
      obtain ⟨vb0, hB0, _, hSpec⟩ := hFinish hElNN (ctx.hRef.exprFns_eq ▸ hEvChild) (hEkV.offs_eq ▸ hOffSan0) hLenRaw hAtLen
        (fun d dv hdv => let hA := hAllD d dv hdv; let hR := hAtRel d dv hdv; ⟨hA.1, decide_eq_true_eq.mp (List.all_eq_true.mp hExtNN dv (List.mem_of_getElem? hdv)), hA.2, hR.1, hR.2⟩) hDimEq hContRaw
      rw [hBuild, Except.ok.injEq] at hB0; subst vb0; exact hSpec.sound hS st' hWithClone
  · obtain ⟨elemSize, hElPure, hElNN⟩ := cctx.evalElemSize_ok hd hp.hInv; obtain ⟨eOrigBox, hEvOrig⟩ := cctx.evalRawBounds_ok hp.hInv hd.hInt.mem hd.hInt.notConst hd.hOrigBox'
    obtain ⟨offVals, hOffSan⟩ := cctx.evalAliasOffsets_ok hEdge
    obtain ⟨hEvDims0, hDrop, hExtNN, hAllD, hLenRaw, hDimEq, hContRaw⟩ := buildDimExprs_of_evalPureBox hd.hOrigSafe hd.hOrigBnd hFoldPosShift hEvOrig
    rw [← hMbDimsEq] at hEvDims0
    set rawDims : List DimVal := (eOrigBox.zipIdx).map fun (p, d) => { min := p.1.getD 0, max := p.2.getD 0, stride := 1, foldFactor := (ffShift d).getD DimVal.unfolded }
    set atVals : List (Option Int) := (rawDims.zipIdx).map fun (dv, d) => if inh.getD d false then none else some (dv.min + offVals.getD d 0)
    have hEvAtPure := shiftedAtCoords_build hd hp.hInv.hAg0 inh hOffsLen hOffsSafe hEvOrig hLenRaw hDimEq (hEkV.offs_eq.symm ▸ hOffSan)
    obtain ⟨viewBuf, hBuild, hVal, hSpec⟩ := hFinish (atVals := atVals) hElNN hEvOrig hOffSan hLenRaw (by simp [atVals, hLenRaw, hd.hOrigLen]) (fun d dv hdv => by
      have hA := hAllD d dv hdv; rw [hDrop] at hExtNN
      have hAtAt : atVals[d]? = some (if inh.getD d false then none else some (dv.min + offVals.getD d 0)) := by simp [atVals, List.getElem?_map, List.getElem?_zipIdx, hdv]
      exact ⟨hA.1, decide_eq_true_eq.mp (List.all_eq_true.mp hExtNN dv (List.mem_of_getElem? hdv)), hA.2, fun hT => by rw [hAtAt, hT]; rfl, fun hF => by rw [hAtAt, hF]; rfl⟩) hDimEq hContRaw
    obtain ⟨st_out, hv⟩ := hSpec.complete hC cctx
    exact ⟨st_out, EvalStmtValid.makeBuffer_ok (baseVal? := some (.ptr (pi.baseBuf.bufferAt atVals)))
      (by rw [ctx.hRef.exprFns_eq]; exact (evalIntExpr_ok_iff_evalPureInt_ok (td := fun _ => true) (st := st) (hd.hNV.elemSize_safe hd.hInt.notInput hd.hInt.notOutput).1).mpr ⟨hElPure, rfl⟩)
      ⟨.ptr (pi.baseBuf.bufferAt atVals), by simp only [Expr.bufferAt, evalExpr, pi.hLkBase, bind, Except.bind]; rw [ctx.hRef.exprFns_eq, (evalOptIntExprList_of_pure_ok_iff hpAt).mpr ⟨hEvAtPure, rfl⟩], rfl⟩ hEvDims0 hBuild hVal hv⟩
  · generalize hSEq : Stmt.makeBuffer n.sym (some (.bufferAt (emitBackingSymForAlias ctx.al parentSym) (shiftedAtCoords hd.origBox offs inh))) (some n.elemSize)
      ((hd.origBox.zipIdx).map fun (iv, d) => { bounds := iv, stride := none, foldFactor := if inh.getD d false then (ctx.al.effectiveDimFoldAt n.sym d).map (fun fi => Expr.const fi.factor) else none })
      (withUncroppedStmt n (rest.foldr (emitBufferDecl ctx.al) body)) = sOuter at hPath
    cases hPath with
    | here => have hSz := congrArg sizeOf hSEq; simp only [Stmt.makeBuffer.sizeOf_spec] at hSz; omega
    | allocate | cloneBuffer | cropBuffer | sliceBuffer | transpose => cases hSEq
    | @makeBuffer _ _ _ _ _ _ _ st₁ st₂ st₃ elemSize baseVal? rawDims viewBuf hEvEl hBaseEv hEvDims hBuild hVal hWithClone =>
      cases hSEq
      have hSt1 : st₁ = st := ((evalIntExpr_ok_iff_evalPureInt_ok (td := fun _ => true) (st := st) (hd.hNV.elemSize_safe hd.hInt.notInput hd.hInt.notOutput).1).mp hEvEl).2; subst st₁
      obtain ⟨bv, hEvBase, rfl⟩ := hBaseEv; simp only [Expr.bufferAt, evalExpr, pi.hLkBase, bind, Except.bind] at hEvBase
      split_ok hEvBase : evalOptIntExprList ctx.rtEnv.exprFns (fun _ => true) env st (shiftedAtCoords hd.origBox offs inh) => ⟨atVals, st2'⟩, hEvAt
      simp only [Except.ok.injEq, Prod.mk.injEq] at hEvBase; rcases hEvBase with ⟨rfl, rfl⟩
      rw [ctx.hRef.exprFns_eq] at hEvAt; obtain ⟨hEvAtPure, rfl⟩ := (evalOptIntExprList_of_pure_ok_iff hpAt).mp hEvAt
      rw [hMbDimsEq] at hEvDims; obtain ⟨hst3, _, hExtNN, hAllD, eChild, hEvChild, hLenRaw, hDimEq, hContRaw⟩ := evalDimExprs_alloc_props (boxSafe_true_of_foldScope hd.hOrigSafe) hd.hOrigBnd hFoldPosShift hEvDims; subst st₃
      have hElNN : elemSize ≥ 0 := by unfold BufferVal.validate at hVal; simp only [Bool.and_eq_true, decide_eq_true_eq] at hVal; unfold buildMakeBufferVal at hBuild; cases hPtr : pi.baseBuf.bufferAt atVals <;> (simp [hPtr] at hBuild; subst hBuild; exact hVal.1)
      obtain ⟨hAtLen, offVals, hOffSan0, hAtRel⟩ := shiftedAtCoords_extract_offs hd hp.hInv.hAg0 hOffsLen hOffsSafe (fun d hdC => hEkV.inh_zero_off d (hd.hOrigLen ▸ hdC)) (ctx.hRef.exprFns_eq ▸ hEvChild) hLenRaw hDimEq hEvAtPure
      obtain ⟨vb0, hB0, _, hSpec⟩ := hFinish hElNN (ctx.hRef.exprFns_eq ▸ hEvChild) (hEkV.offs_eq ▸ hOffSan0) hLenRaw hAtLen
        (fun d dv hdv => let hA := hAllD d dv hdv; let hR := hAtRel d dv hdv; ⟨hA.1, decide_eq_true_eq.mp (List.all_eq_true.mp hExtNN dv (List.mem_of_getElem? hdv)), hA.2, hR.1, hR.2⟩) hDimEq hContRaw
      rw [hBuild, Except.ok.injEq] at hB0; subst vb0; exact hSpec.enter hE hWithClone

/-- **Branch 2 (`parentOf? n.sym = some (parentSym, tr)`)**: unified `OwnedSpec` for an aliased child
    (`cropOnly`, `sliceView`, `transposeView`, `shiftedMakeBuffer` + optional `uncroppedSym` `.cloneBuffer` + exit drop). -/
private theorem emitBufferDecl_alias_spec {PostSems : Semaphores → Prop}
    (hp : OwnedPre ctx r stBaseLen (n :: rest) env live done st) (hd : OwnedHead ctx r n)
    (hBody : OwnedBodyHyp S C E Q ctx r body (n :: rest) env live done st PostSems) (hRec : OwnedRec S C E Q ctx r body stBaseLen rest PostSems)
    {parentSym : Var} {tr : AliasTransform} (hParOf : ctx.al.forest.parentOf? n.sym = some (parentSym, tr)) :
    OwnedSpec S C E body Q ctx env st (emitBufferDecl ctx.al n (rest.foldr (emitBufferDecl ctx.al) body)) (ScopeOwnedPost ctx r env live done st PostSems) := by
  have hEdge : (n.sym, parentSym, tr) ∈ ctx.al.forest.parentOf := (parentOf?_eq_some_iff ctx.hal.parentOf_nodup).mp hParOf
  have hParentLive : ∀ pb, IsInternalBuf ctx.spec pb → pb.sym = parentSym → (live parentSym).isSome = true := fun pb hIntP hpEq =>
    (hp.hParAvail n List.mem_cons_self parentSym tr hEdge pb hIntP hpEq).elim id fun hInM =>
      (List.mem_cons.mp (List.map_cons ▸ hInM)).elim (fun hEqS => False.elim (Nat.lt_irrefl _ (hEqS ▸ (ctx.hal.acyclic n.sym parentSym tr hEdge).1)))
        (fun hInR => let ⟨pa, hpaM, hpaSym⟩ := List.mem_map.mp hInR; False.elim (hp.hOrd [] rest n pa tr rfl hpaM (hpaSym ▸ hEdge)))
  obtain ⟨pi⟩ := hp.hInv.lookupAliasParent hEdge hParentLive
  have hRestLe : sizeOf body ≤ sizeOf (rest.foldr (emitBufferDecl ctx.al) body) := sizeOf_le_foldr_emitBufferDecl ctx.al rest body
  have hUncLe : sizeOf body ≤ sizeOf (withUncroppedStmt n (rest.foldr (emitBufferDecl ctx.al) body)) := Nat.le_trans hRestLe (sizeOf_le_withUncroppedStmt n _)
  have hFinishAlias : AliasFinish S C E Q ctx r body n rest env live done st PostSems := fun hLkBase hInv1 hAgR hAgFF => by
    refine (OwnedSpec.withUncropped hRestLe hLkBase
      (hRec (hp.step hd hInv1 hAgR (Nat.le_refl _) hp.hNewEmpty fun h => by rw [hParOf] at h; cases h) (hBody.step hp.hNd hAgR hAgFF (Nat.le_refl _) rfl))).conseq ?_
    rintro st' ⟨done_out, hInvOut, hPostOut, hLenOut, hSemsOut⟩
    obtain ⟨hInvExit, hLenExit⟩ := hp.hInv.dropAliasView hd.hInt hd.hbSym (hp.hNone n List.mem_cons_self) hLenOut hInvOut
    exact ⟨_, hInvExit, liftScopePostDone hd hp.hInv (hp.hNone n List.mem_cons_self) hAgR hPostOut, hLenExit, hSemsOut⟩
  have hPad := emptyFwdPad hp hd hEdge pi
  obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, hTmpFresh⟩ := emitBufferDecl_vars_fresh hp.hInv.hr hd.hnMem
  have hTmpGe : ∀ tmpSym, ctx.al.forest.viewTmpSym? n.sym = some tmpSym → ctx.fp.nextVarId ≤ tmpSym.id := fun tmpSym hTmp => by
    obtain ⟨p, hpF, hpEq⟩ := Option.map_eq_some_iff.mp hTmp
    exact (ctx.hal.fresh_syms_range tmpSym (List.mem_append_right _ (List.mem_map.mpr ⟨p, List.mem_of_find?_eq_some hpF, hpEq⟩))).1
  simp only [emitBufferDecl, hParOf, hd.stNodeR, hd.origBoxAt, Option.getD_some]
  cases hEk : tr.emitKind with
  | cropOnly nc => cases nc with
    | true =>
      obtain ⟨hInv1, hAgR⟩ := hp.hInv.extendAlias_cropOnly hd.hnMem hd.hInt hd.hbSym hd.hStEq (hp.hNone n List.mem_cons_self) hEdge hEk pi hd.origBoxAt (Or.inl ⟨rfl, rfl⟩) (hPad pi.baseBuf (Or.inl rfl))
      exact OwnedSpec.cloneBuffer hUncLe pi.hLkBase (hFinishAlias (by simp [env_lookupBuf_set_same]) hInv1 hAgR (agFoldFresh_withUncropped hd (agFoldFresh_set_node hd (fun _ _ _ => rfl))))
    | false =>
      refine OwnedSpec.cropBuffer hUncLe pi.hLkBase hd.hOrigSafe (fun eChild hEv => ?_) (fun _ cctx => cctx.evalRawBounds_ok hp.hInv hd.hInt.mem hd.hInt.notConst hd.hOrigBox')
      obtain ⟨hInv1, hAgR⟩ := hp.hInv.extendAlias_cropOnly hd.hnMem hd.hInt hd.hbSym hd.hStEq (hp.hNone n List.mem_cons_self) hEdge hEk pi hd.origBoxAt (Or.inr ⟨rfl, eChild, hEv, rfl⟩) (hPad _ (cropBuffer_backing_cases pi.baseBuf eChild))
      exact hFinishAlias (by simp [env_lookupBuf_set_same]) hInv1 hAgR (agFoldFresh_withUncropped hd (agFoldFresh_set_node hd (fun _ _ _ => rfl)))
  | sliceView slices =>
    obtain ⟨tmpSym, hTmp⟩ := Option.isSome_iff_exists.mp (ctx.hal.viewTmpSyms_complete n.sym parentSym tr hEdge (by simp [hEk]))
    simp only [hTmp]; obtain ⟨_, _, _, _, _, _, _, _, _, _, ep⟩ := (ctx.hal.edges_valid n.sym parentSym tr hEdge).unpack
    have hEkV := ep.emitKind_valid; simp only [AliasEdgeEmitKindValid, hEk] at hEkV
    have hTrSl : tr.outputSlice = slices := (ep.bwd_outputSlice_eq hEkV.isBackward).trans hEkV.slices_eq.symm
    have hSlSafe : ∀ s? ∈ slices, ∀ e, s? = some e → ExprSafe (OkVarAtScope ctx.spec ctx.ap.resolved ctx.ap.sanitizer 0) e := fun s? hs e he => ep.outputSlice_safe s? (hTrSl.symm ▸ hs) e he
    refine OwnedSpec.sliceBuffer (by cases n.uncroppedSym <;> simp <;> omega) pi.hLkBase (isPureExprOptList_of_forall slices fun s? hs e he => (hSlSafe s? hs e he).1)
      (fun sv hEvSl => cropOrigFresh hd hp.hInv hUncLe (hTmpFresh tmpSym hTmp).1 fun eChild hEvC => by
        obtain ⟨hInv1, hAgR⟩ := hp.hInv.extendAlias_sliceView hd.hnMem hd.hInt hd.hbSym hd.hStEq (hp.hNone n List.mem_cons_self) hEdge hEk pi hTmp
          (hTrSl.symm ▸ (evalOptIntExprList_slice_iff hp.hInv.hAg0 hSlSafe).mp hEvSl) hd.origBoxAt hEvC (fun hFwd => by rw [hEkV.isBackward] at hFwd; cases hFwd)
        exact hFinishAlias (by simp [env_lookupBuf_set_same]) hInv1 hAgR (agFoldFresh_withUncropped hd (agFoldFresh_set_node hd (agFoldFresh_set_aliasFresh (hTmpGe tmpSym hTmp)))))
      (fun _ cctx => let ⟨sv, hSlM⟩ := cctx.evalAliasSlices_ok hEdge; ⟨sv, (evalOptIntExprList_slice_iff hp.hInv.hAg0 hSlSafe).mpr (hTrSl ▸ hSlM)⟩)
  | transposeView perm nc => cases nc with
    | true =>
      obtain ⟨hInv1, hAgR⟩ := hp.hInv.extendAlias_transposeView hd.hnMem hd.hInt hd.hbSym hd.hStEq (hp.hNone n List.mem_cons_self) hEdge hEk pi hd.origBoxAt (Or.inl ⟨rfl, rfl, rfl⟩) (hPad _ (Or.inl rfl))
      exact OwnedSpec.transpose hUncLe pi.hLkBase (hFinishAlias (by simp [env_lookupBuf_set_same]) hInv1 hAgR (agFoldFresh_withUncropped hd (agFoldFresh_set_node hd (fun _ _ _ => rfl))))
    | false =>
      obtain ⟨tmpSym, hTmp⟩ := Option.isSome_iff_exists.mp (ctx.hal.viewTmpSyms_complete n.sym parentSym tr hEdge (by simp [hEk]))
      simp only [hTmp]; refine OwnedSpec.transpose (by cases n.uncroppedSym <;> simp <;> omega) pi.hLkBase (cropOrigFresh hd hp.hInv hUncLe (hTmpFresh tmpSym hTmp).1 fun eChild hEvC => by
        obtain ⟨hInv1, hAgR⟩ := hp.hInv.extendAlias_transposeView hd.hnMem hd.hInt hd.hbSym hd.hStEq (hp.hNone n List.mem_cons_self) hEdge hEk pi hd.origBoxAt
          (Or.inr ⟨rfl, tmpSym, eChild, hTmp, hEvC, rfl, rfl⟩) (hPad _ ((cropBuffer_backing_cases _ eChild).elim Or.inl Or.inr))
        exact hFinishAlias (by simp [env_lookupBuf_set_same]) hInv1 hAgR (agFoldFresh_withUncropped hd (agFoldFresh_set_node hd (agFoldFresh_set_aliasFresh (hTmpGe tmpSym hTmp)))))
  | shiftedMakeBuffer offs inh => exact emitBufferDecl_shiftedMakeBuffer_spec hp hd hEdge pi hEk hFinishAlias

private theorem scopeOwnedNodes_core {S C E : Prop} {Q : Env → RuntimeState → Prop} {ctx : SimCtx} {r : LoopRef} {body : Stmt} {stBaseLen : Nat} {PostSems : Semaphores → Prop} :
    ∀ (nodes : List BufferNode) {env : Env} {live : LiveMap} {done : DonePred} {st : RuntimeState},
      OwnedPre ctx r stBaseLen nodes env live done st → OwnedBodyHyp S C E Q ctx r body nodes env live done st PostSems →
      OwnedSpec S C E body Q ctx env st (nodes.foldr (emitBufferDecl ctx.al) body) (ScopeOwnedPost ctx r env live done st PostSems)
  | [], _, _, _, _, hp, hBody => hBody _ _ _ _ hp.hInv hp.hPre hp.hSlide (fun _ _ => rfl) (fun _ _ _ => rfl) (fun _ _ => rfl) (fun _ h => by simp at h) (fun _ _ _ => Iff.rfl) (Nat.le_refl _) rfl
  | n :: rest, _, _, _, _, hp, hBody => by
    obtain ⟨hd⟩ := hp.head; simp only [List.foldr_cons]
    cases hParOf : ctx.al.forest.parentOf? n.sym with
    | none => exact emitBufferDecl_alloc_spec hp hd hBody (scopeOwnedNodes_core rest) hParOf
    | some _ => exact emitBufferDecl_alias_spec hp hd hBody (scopeOwnedNodes_core rest) hParOf

end EmitBufferDeclSpec

/-! ### Public `scopeOwnedNodes` Unified Specification & Projections -/

@[expose] public section

/-- **Semaphore-aware unified soundness and completeness of `nodes.foldr (emitBufferDecl ctx.al) body`**
    (CPS-style over alias-depth-sorted `nodes`, threading `PostSems` and fold-fresh env agreement). -/
theorem scopeOwnedNodes_spec_sems {ctx : SimCtx} {r : LoopRef} {body : Stmt} {stBaseLen : Nat}
    {PostSems : Semaphores → Prop}
    (nodes : List BufferNode) {env : Env} {live : LiveMap} {done : DonePred} {st : RuntimeState}
    (hSub : ∀ n ∈ nodes, n ∈ scopeOwnedNodes ctx.ap r) (hNd : (nodes.map (·.sym)).Nodup) (hNone : ∀ n ∈ nodes, live n.sym = none)
    (hOrd : ∀ l₁ l₂ ch pa tr, nodes = l₁ ++ ch :: l₂ → pa ∈ l₂ → (ch.sym, pa.sym, tr) ∈ ctx.al.forest.parentOf → False)
    (hParAvail : ∀ m ∈ nodes, ∀ p tr, (m.sym, p, tr) ∈ ctx.al.forest.parentOf →
      ∀ pb, IsInternalBuf ctx.spec pb → pb.sym = p → (live p).isSome = true ∨ p ∈ nodes.map (·.sym))
    (hBaseLe : stBaseLen ≤ st.heap.allocs.length)
    (hNewEmpty : ∀ id : AllocId, stBaseLen ≤ id.id → ∀ a, st.heap.get? id = some a → ∀ key, a.cells key = none)
    (hOwnedNew : ∀ v, (∃ n0, ctx.ap.findNode? v = some n0 ∧ n0.storeAt = r) →
      ∀ info, live v = some info → ∀ id, info.rootBacking = .alloc id → ctx.al.forest.parentOf? v = none → stBaseLen ≤ id.id)
    (hInv : SimInv ctx r env live done st) (hPre : ScopePreDone ctx r env done []) (hSlide : SlideCarryInv ctx r env done [])
    (hBody : ∀ env_f live_f done_in st_in, SimInv ctx r env_f live_f done_in st_in → ScopePreDone ctx r env_f done_in [] → SlideCarryInv ctx r env_f done_in [] →
      (∀ v, OkVarAtFoldScope ctx.fp r v → env_f v = env v) →
      (∀ v : Var, ctx.ap.nextVarId ≤ v.id → v.id < ctx.fp.nextVarId → env_f v = env v) →
      (∀ v, v ∉ nodes.map (·.sym) → live_f v = live v) →
      (∀ n ∈ nodes, (live_f n.sym).isSome = true) → (∀ v c, v ∉ nodes.map (·.sym) → (done_in v c ↔ done v c)) →
      st.heap.allocs.length ≤ st_in.heap.allocs.length → st_in.sems = st.sems →
      StmtSpec ctx env_f st_in body (fun st_out => ∃ done_out, SimInv ctx r env_f live_f done_out st_out ∧
        ScopePostDone ctx r live_f env_f done_in done_out ∧ st_in.heap.allocs.length ≤ st_out.heap.allocs.length ∧ PostSems st_out.sems)) :
    StmtSpec ctx env st (nodes.foldr (emitBufferDecl ctx.al) body)
      (fun st' => ∃ done', SimInv ctx r env live done' st' ∧ ScopePostDone ctx r live env done done' ∧
        st.heap.allocs.length ≤ st'.heap.allocs.length ∧ PostSems st'.sems) := by
  have h := scopeOwnedNodes_core (S := True) (C := True) (E := False) (Q := fun _ _ => True) (PostSems := PostSems) nodes
    ⟨hSub, hNd, hNone, hOrd, hParAvail, hBaseLe, hNewEmpty, hOwnedNew, hInv, hPre, hSlide⟩
    (fun env_f live_f done_in st_in h1 h2 h3 h4 h5 h6 h7 h8 h9 h10 =>
      let hs := hBody env_f live_f done_in st_in h1 h2 h3 h4 h5 h6 h7 h8 h9 h10; ⟨fun _ => hs.sound, fun _ => hs.complete, fun h => h.elim⟩)
  exact ⟨h.sound trivial, h.complete trivial⟩

/-- **Prefix-entry soundness of `nodes.foldr (emitBufferDecl ctx.al) body`**:
    any `DeclPath` stepping through all scope-owned declarations down to `body` at `(envIn, stIn)`
    produces a valid `SimInv`, `ScopePreDone`, `SlideCarryInv`, and live-map extension at `(envIn, stIn)`. -/
theorem scopeOwnedNodes_enter_declPath {ctx : SimCtx} {r : LoopRef} {body : Stmt} {stBaseLen : Nat}
    (nodes : List BufferNode) {env envIn : Env} {live : LiveMap} {done : DonePred} {st stIn : RuntimeState}
    (hSub : ∀ n ∈ nodes, n ∈ scopeOwnedNodes ctx.ap r) (hNd : (nodes.map (·.sym)).Nodup) (hNone : ∀ n ∈ nodes, live n.sym = none)
    (hOrd : ∀ l₁ l₂ ch pa tr, nodes = l₁ ++ ch :: l₂ → pa ∈ l₂ → (ch.sym, pa.sym, tr) ∈ ctx.al.forest.parentOf → False)
    (hParAvail : ∀ m ∈ nodes, ∀ p tr, (m.sym, p, tr) ∈ ctx.al.forest.parentOf →
      ∀ pb, IsInternalBuf ctx.spec pb → pb.sym = p → (live p).isSome = true ∨ p ∈ nodes.map (·.sym))
    (hBaseLe : stBaseLen ≤ st.heap.allocs.length)
    (hNewEmpty : ∀ id : AllocId, stBaseLen ≤ id.id → ∀ a, st.heap.get? id = some a → ∀ key, a.cells key = none)
    (hOwnedNew : ∀ v, (∃ n0, ctx.ap.findNode? v = some n0 ∧ n0.storeAt = r) →
      ∀ info, live v = some info → ∀ id, info.rootBacking = .alloc id → ctx.al.forest.parentOf? v = none → stBaseLen ≤ id.id)
    (hInv : SimInv ctx r env live done st) (hPre : ScopePreDone ctx r env done []) (hSlide : SlideCarryInv ctx r env done [])
    (hPath : DeclPath ctx.rtEnv body envIn stIn (nodes.foldr (emitBufferDecl ctx.al) body) env st) :
    ∃ live_f done_in,
      SimInv ctx r envIn live_f done_in stIn ∧ ScopePreDone ctx r envIn done_in [] ∧ SlideCarryInv ctx r envIn done_in [] ∧
      (∀ v, OkVarAtFoldScope ctx.fp r v → envIn v = env v) ∧
      (∀ v : Var, ctx.ap.nextVarId ≤ v.id → v.id < ctx.fp.nextVarId → envIn v = env v) ∧
      (∀ v, v ∉ nodes.map (·.sym) → live_f v = live v) ∧
      (∀ n ∈ nodes, (live_f n.sym).isSome = true) ∧
      (∀ v c, v ∉ nodes.map (·.sym) → (done_in v c ↔ done v c)) ∧
      st.heap.allocs.length ≤ stIn.heap.allocs.length ∧ stIn.sems = st.sems := by
  let Q : Env → RuntimeState → Prop := fun eI sI =>
    ∃ live_f done_in,
      SimInv ctx r eI live_f done_in sI ∧ ScopePreDone ctx r eI done_in [] ∧ SlideCarryInv ctx r eI done_in [] ∧
      (∀ v, OkVarAtFoldScope ctx.fp r v → eI v = env v) ∧
      (∀ v : Var, ctx.ap.nextVarId ≤ v.id → v.id < ctx.fp.nextVarId → eI v = env v) ∧
      (∀ v, v ∉ nodes.map (·.sym) → live_f v = live v) ∧
      (∀ n ∈ nodes, (live_f n.sym).isSome = true) ∧
      (∀ v c, v ∉ nodes.map (·.sym) → (done_in v c ↔ done v c)) ∧
      st.heap.allocs.length ≤ sI.heap.allocs.length ∧ sI.sems = st.sems
  exact (scopeOwnedNodes_core (S := False) (C := False) (E := True) (Q := Q) (PostSems := fun _ => True) nodes
    ⟨hSub, hNd, hNone, hOrd, hParAvail, hBaseLe, hNewEmpty, hOwnedNew, hInv, hPre, hSlide⟩
    fun env_f live_f done_in st_in h1 h2 h3 h4 h5 h6 h7 h8 h9 h10 =>
      ⟨fun h => h.elim, fun h => h.elim, fun _ {_ _} hP => by
        obtain ⟨rfl, rfl⟩ := hP.here_inv
        exact ⟨live_f, done_in, h1, h2, h3, h4, h5, h6, h7, h8, h9, h10⟩⟩).enter trivial hPath

/-- **Unified soundness and completeness of `nodes.foldr (emitBufferDecl ctx.al) body`**
    (CPS-style over alias-depth-sorted `nodes`, packaged as `StmtSpec`). -/
theorem scopeOwnedNodes_spec {ctx : SimCtx} {r : LoopRef} {body : Stmt} {stBaseLen : Nat}
    (nodes : List BufferNode) {env : Env} {live : LiveMap} {done : DonePred} {st : RuntimeState}
    (hSub : ∀ n ∈ nodes, n ∈ scopeOwnedNodes ctx.ap r) (hNd : (nodes.map (·.sym)).Nodup) (hNone : ∀ n ∈ nodes, live n.sym = none)
    (hOrd : ∀ l₁ l₂ ch pa tr, nodes = l₁ ++ ch :: l₂ → pa ∈ l₂ → (ch.sym, pa.sym, tr) ∈ ctx.al.forest.parentOf → False)
    (hParAvail : ∀ m ∈ nodes, ∀ p tr, (m.sym, p, tr) ∈ ctx.al.forest.parentOf →
      ∀ pb, IsInternalBuf ctx.spec pb → pb.sym = p → (live p).isSome = true ∨ p ∈ nodes.map (·.sym))
    (hBaseLe : stBaseLen ≤ st.heap.allocs.length)
    (hNewEmpty : ∀ id : AllocId, stBaseLen ≤ id.id → ∀ a, st.heap.get? id = some a → ∀ key, a.cells key = none)
    (hOwnedNew : ∀ v, (∃ n0, ctx.ap.findNode? v = some n0 ∧ n0.storeAt = r) →
      ∀ info, live v = some info → ∀ id, info.rootBacking = .alloc id → ctx.al.forest.parentOf? v = none → stBaseLen ≤ id.id)
    (hInv : SimInv ctx r env live done st) (hPre : ScopePreDone ctx r env done []) (hSlide : SlideCarryInv ctx r env done [])
    (hBody : ∀ env_f live_f done_in st_in, SimInv ctx r env_f live_f done_in st_in → ScopePreDone ctx r env_f done_in [] → SlideCarryInv ctx r env_f done_in [] →
      (∀ v, OkVarAtFoldScope ctx.fp r v → env_f v = env v) → (∀ v, v ∉ nodes.map (·.sym) → live_f v = live v) →
      (∀ n ∈ nodes, (live_f n.sym).isSome = true) → (∀ v c, v ∉ nodes.map (·.sym) → (done_in v c ↔ done v c)) → st.heap.allocs.length ≤ st_in.heap.allocs.length →
      StmtSpec ctx env_f st_in body (fun st_out => ∃ done_out, SimInv ctx r env_f live_f done_out st_out ∧ ScopePostDone ctx r live_f env_f done_in done_out ∧ st_in.heap.allocs.length ≤ st_out.heap.allocs.length)) :
    StmtSpec ctx env st (nodes.foldr (emitBufferDecl ctx.al) body)
      (fun st' => ∃ done', SimInv ctx r env live done' st' ∧ ScopePostDone ctx r live env done done' ∧ st.heap.allocs.length ≤ st'.heap.allocs.length) :=
  (scopeOwnedNodes_spec_sems (PostSems := fun _ => True) nodes hSub hNd hNone hOrd hParAvail hBaseLe hNewEmpty hOwnedNew hInv hPre hSlide
    fun env_f live_f done_in st_in h1 h2 h3 h4 _ h5 h6 h7 h8 _ =>
      (hBody env_f live_f done_in st_in h1 h2 h3 h4 h5 h6 h7 h8).conseq fun _ ⟨d, hI, hP, hL⟩ => ⟨d, hI, hP, hL, trivial⟩).conseq
    fun _ ⟨d, hI, hP, hL, _⟩ => ⟨d, hI, hP, hL⟩

/-- **Soundness of `nodes.foldr (emitBufferDecl ctx.al) body`** (CPS-style over alias-depth-sorted `nodes`). -/
theorem scopeOwnedNodes_sound {ctx : SimCtx} {r : LoopRef} {body : Stmt} {stBaseLen : Nat} :
    ∀ (nodes : List BufferNode) {env : Env} {live : LiveMap} {done : DonePred} {st st' : RuntimeState},
      (∀ n ∈ nodes, n ∈ scopeOwnedNodes ctx.ap r) →
      (nodes.map (·.sym)).Nodup →
      (∀ n ∈ nodes, live n.sym = none) →
      (∀ l₁ l₂ ch pa tr, nodes = l₁ ++ ch :: l₂ → pa ∈ l₂ → (ch.sym, pa.sym, tr) ∈ ctx.al.forest.parentOf → False) →
      (∀ m ∈ nodes, ∀ p tr, (m.sym, p, tr) ∈ ctx.al.forest.parentOf →
        ∀ pb, IsInternalBuf ctx.spec pb → pb.sym = p → (live p).isSome = true ∨ p ∈ nodes.map (·.sym)) →
      stBaseLen ≤ st.heap.allocs.length →
      (∀ id : AllocId, stBaseLen ≤ id.id → ∀ a, st.heap.get? id = some a → ∀ key, a.cells key = none) →
      (∀ v, (∃ n0, ctx.ap.findNode? v = some n0 ∧ n0.storeAt = r) →
        ∀ info, live v = some info → ∀ id, info.rootBacking = .alloc id →
        ctx.al.forest.parentOf? v = none → stBaseLen ≤ id.id) →
      SimInv ctx r env live done st →
      ScopePreDone ctx r env done [] →
      SlideCarryInv ctx r env done [] →
      (∀ env_f live_f done_in st_in st_out,
        SimInv ctx r env_f live_f done_in st_in →
        ScopePreDone ctx r env_f done_in [] →
        SlideCarryInv ctx r env_f done_in [] →
        (∀ v, OkVarAtFoldScope ctx.fp r v → env_f v = env v) →
        (∀ v, v ∉ nodes.map (·.sym) → live_f v = live v) →
        (∀ n ∈ nodes, (live_f n.sym).isSome = true) →
        (∀ v c, v ∉ nodes.map (·.sym) → (done_in v c ↔ done v c)) →
        st.heap.allocs.length ≤ st_in.heap.allocs.length →
        EvalStmt ctx.rtEnv env_f st_in body (.ok st_out) →
        ∃ done_out,
          SimInv ctx r env_f live_f done_out st_out ∧
          ScopePostDone ctx r live_f env_f done_in done_out ∧
          st_in.heap.allocs.length ≤ st_out.heap.allocs.length) →
      EvalStmt ctx.rtEnv env st (nodes.foldr (emitBufferDecl ctx.al) body) (.ok st') →
      ∃ done',
        SimInv ctx r env live done' st' ∧
        ScopePostDone ctx r live env done done' ∧
        st.heap.allocs.length ≤ st'.heap.allocs.length := by
  intro nodes env live done st st' hSub hNd hNone hOrd hParAvail hBaseLe hNewEmpty hOwnedNew hInv hPre hSlide hBody hEv
  obtain ⟨done', hI, hP, hL, _⟩ := (scopeOwnedNodes_core (S := True) (C := False) (E := False) (Q := fun _ _ => True) (PostSems := fun _ => True) nodes
    ⟨hSub, hNd, hNone, hOrd, hParAvail, hBaseLe, hNewEmpty, hOwnedNew, hInv, hPre, hSlide⟩
    fun env_f live_f done_in st_in h1 h2 h3 h4 _ h5 h6 h7 h8 _ =>
      ⟨fun _ st_out hEvB => let ⟨d, hi, hp, hl⟩ := hBody env_f live_f done_in st_in st_out h1 h2 h3 h4 h5 h6 h7 h8 hEvB; ⟨d, hi, hp, hl, trivial⟩,
       fun h => h.elim, fun h => h.elim⟩).sound trivial st' hEv
  exact ⟨done', hI, hP, hL⟩

/-- **Completeness / Progress of `nodes.foldr (emitBufferDecl ctx.al) body`** (CPS-style,
    returning `EvalStmtValid` for `aliasInPlace_complete`). -/
theorem scopeOwnedNodes_complete {ctx : SimCtx} (cctx : CompleteCtx ctx) {r : LoopRef} {body : Stmt}
    {stBaseLen : Nat} :
    ∀ (nodes : List BufferNode) {env : Env} {live : LiveMap} {done : DonePred} {st : RuntimeState},
      (∀ n ∈ nodes, n ∈ scopeOwnedNodes ctx.ap r) →
      (nodes.map (·.sym)).Nodup →
      (∀ n ∈ nodes, live n.sym = none) →
      (∀ l₁ l₂ ch pa tr, nodes = l₁ ++ ch :: l₂ → pa ∈ l₂ → (ch.sym, pa.sym, tr) ∈ ctx.al.forest.parentOf → False) →
      (∀ m ∈ nodes, ∀ p tr, (m.sym, p, tr) ∈ ctx.al.forest.parentOf →
        ∀ pb, IsInternalBuf ctx.spec pb → pb.sym = p → (live p).isSome = true ∨ p ∈ nodes.map (·.sym)) →
      stBaseLen ≤ st.heap.allocs.length →
      (∀ id : AllocId, stBaseLen ≤ id.id → ∀ a, st.heap.get? id = some a → ∀ key, a.cells key = none) →
      (∀ v, (∃ n0, ctx.ap.findNode? v = some n0 ∧ n0.storeAt = r) →
        ∀ info, live v = some info → ∀ id, info.rootBacking = .alloc id →
        ctx.al.forest.parentOf? v = none → stBaseLen ≤ id.id) →
      SimInv ctx r env live done st →
      ScopePreDone ctx r env done [] →
      SlideCarryInv ctx r env done [] →
      (∀ env_f live_f done_in st_in,
        SimInv ctx r env_f live_f done_in st_in →
        ScopePreDone ctx r env_f done_in [] →
        SlideCarryInv ctx r env_f done_in [] →
        (∀ v, OkVarAtFoldScope ctx.fp r v → env_f v = env v) →
        (∀ v, v ∉ nodes.map (·.sym) → live_f v = live v) →
        (∀ n ∈ nodes, (live_f n.sym).isSome = true) →
        (∀ v c, v ∉ nodes.map (·.sym) → (done_in v c ↔ done v c)) →
        st.heap.allocs.length ≤ st_in.heap.allocs.length →
        ∃ st_out, EvalStmtValid ctx.opEnv ctx.spec ctx.rtEnv env_f st_in body (.ok st_out)) →
      ∃ st', EvalStmtValid ctx.opEnv ctx.spec ctx.rtEnv env st (nodes.foldr (emitBufferDecl ctx.al) body) (.ok st') := by
  intro nodes env live done st hSub hNd hNone hOrd hParAvail hBaseLe hNewEmpty hOwnedNew hInv hPre hSlide hBody
  exact (scopeOwnedNodes_core (S := False) (C := True) (E := False) (Q := fun _ _ => True) (PostSems := fun _ => True) nodes
    ⟨hSub, hNd, hNone, hOrd, hParAvail, hBaseLe, hNewEmpty, hOwnedNew, hInv, hPre, hSlide⟩
    fun env_f live_f done_in st_in h1 h2 h3 h4 _ h5 h6 h7 h8 _ => ⟨fun h => h.elim, fun _ _ => hBody env_f live_f done_in st_in h1 h2 h3 h4 h5 h6 h7 h8, fun h => h.elim⟩).complete trivial cctx

end

end Slinky.Builder
