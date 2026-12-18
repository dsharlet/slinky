/-
SimCtx, CompleteCtx, LiveBufValid, SimInv, and alias-tree structural helpers.
-/

module

public import Slinky.Builder.Soundness.RootChecks

@[expose] public section

namespace Slinky.Builder

/-! ### Section 4: Simulation Invariant & `emitFunc` Soundness / Completeness -/

/-- Per-buffer cell completion predicate tracked across execution. -/
abbrev DonePred := Var → Coord → Prop

/-- Runtime state for a live internal buffer (allocation root or Stage 3b alias view). -/
structure LiveBufInfo where
  rootSym     : Var
  rootBacking : BufBacking
  allocDims   : List DimVal
  rootBuf     : BufferVal
  toRoot      : Coord → Coord
  diagOffs?   : Option (List Int)
  elemSize    : Int
  storage     : MemoryType
  sharedBuf   : BufferVal
  fullBuf     : BufferVal
  curBuf      : BufferVal

/-- Partial map tracking currently live internal buffers by symbol. -/
abbrev LiveMap := Var → Option LiveBufInfo

/-- Predicate characterizing an allocated internal buffer in `spec`. -/
structure IsInternalBuf (spec : PipelineSpec) (b : BufferExpr) : Prop where
  mem : b ∈ spec.buffers
  notInput : b.sym ∉ spec.inputs
  notOutput : b.sym ∉ spec.outputs
  notConst : b.constant.isNone = true
  hasProducer : (spec.findProducer? b.sym).isSome = true

/-- Immutable simulation context fixed after top-level checks & setup (before `makeLoop 0`). -/
structure SimCtx where
  spec      : PipelineSpec
  al        : AliasedPipeline
  hal       : AliasedValid spec al
  opEnv     : OpEnv
  rtEnv     : RuntimeOpEnv
  hRef      : RefinesSound rtEnv opEnv spec
  argVals   : List Int
  inBufs    : List BufferVal
  outBufs   : List BufferVal
  st₀       : RuntimeState
  hExt      : ExternalInputsValid opEnv spec argVals inBufs outBufs st₀.heap
  rootEnv   : Env
  hRootEnv  : buildSpecEnv opEnv.exprFns spec argVals inBufs outBufs = .ok rootEnv
  sanEnv    : Env
  hSan      : al.ap.sanitizer.EnvSoundAt opEnv.exprFns [] rootEnv sanEnv sanEnv
  hInRank   : ∀ (i : Nat) (v : Var) (b : BufferExpr) (ib : BufferVal),
    spec.inputs[i]? = some v → spec.findBuffer? v = some b → inBufs[i]? = some ib → ib.rank = b.dims.length
  hOutRank  : ∀ (j : Nat) (v : Var) (b : BufferExpr) (ob : BufferVal),
    spec.outputs[j]? = some v → spec.findBuffer? v = some b → outBufs[j]? = some ob → ob.rank = b.dims.length
  hOutNsa   : ∀ ob ∈ outBufs, NonSelfAliased ob
  hChecks   : RootChecksOk al.ap opEnv.exprFns sanEnv inBufs outBufs
  hAliasCropChecks : ∀ c p tr, (c, p, tr) ∈ al.forest.parentOf →
    ∀ sf sinp, al.ap.findSanFunc? tr.copyFunc = some sf → sf.inputs[tr.inputIdx]? = some sinp →
      (tr.isForward = false → tr.isPadded = false → ∃ eOC, evalPureBox opEnv.exprFns sanEnv sinp.outputCrop = .ok eOC) ∧
      (tr.isPadded = true → ∃ eIC, evalPureBox opEnv.exprFns sanEnv sinp.inputCrop = .ok eIC)
  valMap    : Var → Option MathBuf
  hValMap   : ValMapValid opEnv spec rootEnv inBufs st₀.heap valMap
  hIntDom   :
    (∀ b ∈ spec.buffers, b.sym ∉ spec.inputs → b.constant.isNone = true →
      (spec.findProducer? b.sym).isSome = true → ∃ mb, valMap b.sym = some mb ∧ ∀ c : Coord, mb.ContainsCoord c) ∨
    (∀ b ∈ spec.buffers, b.sym ∉ spec.inputs → b.constant.isNone = true →
      (spec.findProducer? b.sym).isSome = true → ∃ mb, valMap b.sym = some mb ∧
        ∃ box0 eBox0, al.ap.scopeBoundsAt 0 b.sym = some box0 ∧ evalPureBox opEnv.exprFns sanEnv box0 = .ok eBox0 ∧
          ∀ c : Coord, MathBuf.CoordInOptBox eBox0 c → mb.ContainsCoord c)
  hHoisted  : ∀ p ∈ al.ap.hoistedScalars, ∃ val : Int, evalPureInt opEnv.exprFns sanEnv p.2 = .ok val

abbrev SimCtx.fp (ctx : SimCtx) : FoldedPipeline := ctx.al.folded
abbrev SimCtx.hf (ctx : SimCtx) : FoldedValid ctx.spec ctx.fp := ctx.hal.folded_valid
abbrev SimCtx.ap (ctx : SimCtx) : AnalyzedPipeline := ctx.fp.base
abbrev SimCtx.ha (ctx : SimCtx) : AnalyzedValid ctx.spec ctx.ap := ctx.hf.base_valid

@[slinky_frame] theorem SimCtx.argVals_len (ctx : SimCtx) : ctx.argVals.length = ctx.spec.args.length := ctx.hExt.1
@[slinky_frame] theorem SimCtx.inBufs_len (ctx : SimCtx) : ctx.inBufs.length = ctx.spec.inputs.length := ctx.hExt.2.1
@[slinky_frame] theorem SimCtx.outBufs_len (ctx : SimCtx) : ctx.outBufs.length = ctx.spec.outputs.length := ctx.hExt.2.2.1
theorem SimCtx.inBuf_isLive₀ (ctx : SimCtx) : ∀ b ∈ ctx.inBufs, ∀ id, b.backing = .alloc id → ctx.st₀.heap.isLive id = true := ctx.hExt.2.2.2.1
theorem SimCtx.outBuf_isLive₀ (ctx : SimCtx) : ∀ b ∈ ctx.outBufs, ∀ id, b.backing = .alloc id → ctx.st₀.heap.isLive id = true := ctx.hExt.2.2.2.2.1
theorem SimCtx.outBuf_hasAlloc (ctx : SimCtx) : ∀ ob ∈ ctx.outBufs, ob.isEmpty = false → ∃ id, ob.backing = .alloc id := ctx.hExt.2.2.2.2.2.1
theorem SimCtx.outBuf_nonBroadcast (ctx : SimCtx) : ∀ ob ∈ ctx.outBufs, NonBroadcast ob := ctx.hExt.2.2.2.2.2.2.1
theorem SimCtx.extBuf_coordMapInRange (ctx : SimCtx) : ∀ b ∈ ctx.inBufs ++ ctx.outBufs, CoordMapInRange b := ctx.hExt.2.2.2.2.2.2.2.1
theorem SimCtx.outBuf_injective (ctx : SimCtx) :
    ∀ ob ∈ ctx.outBufs, ∀ id a, ob.backing = .alloc id → ctx.st₀.heap.get? id = some a → InjectiveStorage ob a.dims := ctx.hExt.2.2.2.2.2.2.2.2.1
theorem SimCtx.inOut_disjoint (ctx : SimCtx) :
    ∀ ib ∈ ctx.inBufs, ∀ ob ∈ ctx.outBufs, ∀ id, ib.backing = .alloc id → ob.backing ≠ .alloc id := ctx.hExt.2.2.2.2.2.2.2.2.2.1
theorem SimCtx.outOut_disjoint (ctx : SimCtx) :
    ∀ (j₁ j₂ : Nat) (o₁ o₂ : BufferVal) (id : AllocId), j₁ ≠ j₂ →
      ctx.outBufs[j₁]? = some o₁ → ctx.outBufs[j₂]? = some o₂ →
      o₁.backing = .alloc id → o₂.backing ≠ .alloc id := ctx.hExt.2.2.2.2.2.2.2.2.2.2.1

theorem SimCtx.hProdDom_at (ctx : SimCtx) (b : BufferExpr) (hb : b ∈ ctx.spec.buffers) (hNI : b.sym ∉ ctx.spec.inputs)
    (hNC : b.constant.isNone = true) (hProd : (ctx.spec.findProducer? b.sym).isSome = true) :
    ∃ mb, ctx.valMap b.sym = some mb ∧ ((∀ c : Coord, mb.ContainsCoord c) ∨
       ∃ box0 eBox0, ctx.ap.scopeBoundsAt 0 b.sym = some box0 ∧ evalPureBox ctx.opEnv.exprFns ctx.sanEnv box0 = .ok eBox0 ∧
         ∀ c : Coord, MathBuf.CoordInOptBox eBox0 c → mb.ContainsCoord c) :=
  ctx.hIntDom.elim (fun h => let ⟨mb, h1, h2⟩ := h b hb hNI hNC hProd; ⟨mb, h1, .inl h2⟩)
    (fun h => let ⟨mb, h1, h2⟩ := h b hb hNI hNC hProd; ⟨mb, h1, .inr h2⟩)

theorem SimCtx.hIntDom_at (ctx : SimCtx) (b : BufferExpr) (hInt : IsInternalBuf ctx.spec b) :
    ∃ mb, ctx.valMap b.sym = some mb ∧ ((∀ c : Coord, mb.ContainsCoord c) ∨
       ∃ box0 eBox0, ctx.ap.scopeBoundsAt 0 b.sym = some box0 ∧ evalPureBox ctx.opEnv.exprFns ctx.sanEnv box0 = .ok eBox0 ∧
         ∀ c : Coord, MathBuf.CoordInOptBox eBox0 c → mb.ContainsCoord c) :=
  ctx.hProdDom_at b hInt.mem hInt.notInput hInt.notConst hInt.hasProducer

private theorem mem_allocIds_iff {bs : List BufferVal} {id : AllocId} :
    id ∈ bs.filterMap BufferVal.allocId? ↔ ∃ b ∈ bs, b.backing = .alloc id := by
  simp only [List.mem_filterMap, BufferVal.allocId?, BufBacking.allocId?]
  exact ⟨fun ⟨b, hb, h⟩ => by cases hbk : b.backing <;> simp [hbk] at h; exact ⟨b, hb, h ▸ hbk⟩,
         fun ⟨b, hb, h⟩ => ⟨b, hb, by simp [h]⟩⟩

private theorem SimCtx.inBuf_not_in_outAllocIds (ctx : SimCtx) {ib : BufferVal} (hib : ib ∈ ctx.inBufs)
    {id : AllocId} (hbk : ib.backing = .alloc id) : id ∉ ctx.outBufs.filterMap BufferVal.allocId? :=
  fun hm => let ⟨ob, hob, hbkO⟩ := mem_allocIds_iff.mp hm; ctx.inOut_disjoint ib hib ob hob id hbk hbkO

theorem SimCtx.outBuf_isLive (ctx : SimCtx) {h : Heap} (hFrame : HeapFrame ctx.outBufs ctx.st₀.heap h)
    {ob : BufferVal} (hob : ob ∈ ctx.outBufs) {id : AllocId} (hbk : ob.backing = .alloc id) : h.isLive id = true := by
  have hL0 := ctx.outBuf_isLive₀ ob hob id hbk; unfold Heap.isLive at hL0 ⊢
  cases hg0 : ctx.st₀.heap.get? id with
  | none => simp [hg0] at hL0
  | some a0 => obtain ⟨_, hg1, _, _, _, hAl, _⟩ := hFrame.2 ob id a0 hob hbk hg0; simp [hg0] at hL0; simp [hg1, hAl, hL0]

theorem SimCtx.inBuf_isLive (ctx : SimCtx) {h : Heap} (hFrame : HeapFrame ctx.outBufs ctx.st₀.heap h)
    {ib : BufferVal} (hib : ib ∈ ctx.inBufs) {id : AllocId} (hbk : ib.backing = .alloc id) : h.isLive id = true :=
  heap_isLive_of_sameOutside hFrame.1 (ctx.inBuf_not_in_outAllocIds hib hbk) (ctx.inBuf_isLive₀ ib hib id hbk)

theorem SimCtx.inBuf_read_eq (ctx : SimCtx) {h : Heap} (hFrame : HeapFrame ctx.outBufs ctx.st₀.heap h)
    {ib : BufferVal} (hib : ib ∈ ctx.inBufs) : readMathBuf h ib = readMathBuf ctx.st₀.heap ib := by
  refine readMathBuf_sameOutside hFrame.1 fun id hbk => ⟨ctx.inBuf_not_in_outAllocIds hib hbk, ?_⟩
  have hL := ctx.inBuf_isLive₀ ib hib id hbk; unfold Heap.isLive at hL
  cases hg : ctx.st₀.heap.get? id <;> simp [hg] at hL ⊢

/-- Additional completeness hypotheses unpacked from `FunctionalInputsSufficient`. -/
structure CompleteCtx (ctx : SimCtx) where
  hRefFull    : ctx.rtEnv.Refines ctx.opEnv ctx.spec
  hRun        : analyzePipeline ctx.spec ctx.ap.resolved = .ok ctx.ap
  hSlide      : slideAndFold ctx.ap = .ok ctx.fp
  outMathBufs : List MathBuf
  reqBox      : Var → Box
  hOutMBLen   : outMathBufs.length = ctx.spec.outputs.length
  hOutAgree   : ∀ (j : Nat) (v : Var) (ob : BufferVal) (om : MathBuf),
    ctx.spec.outputs[j]? = some v → ctx.outBufs[j]? = some ob → outMathBufs[j]? = some om →
    ∃ mb, ctx.valMap v = some mb ∧ MathBuf.AgreeOnDomain ob.dims mb om
  hReq        : ReqBoxValid ctx.opEnv.exprFns ctx.spec ctx.rootEnv reqBox
  hInCov      : ∀ (i : Nat) (v : Var) (ib : BufferVal), ctx.spec.inputs[i]? = some v → ctx.inBufs[i]? = some ib →
    ∀ (d : Nat) (iv : Interval), (reqBox v)[d]? = some iv → BufferCoversOptInterval ib d (some iv.min, some iv.max)
  hConstCov   : ∀ (bExpr : BufferExpr) (cb : ConstBuffer), bExpr ∈ ctx.spec.buffers → bExpr.constant = some cb →
    ∀ (d : Nat) (iv : Interval), (reqBox bExpr.sym)[d]? = some iv →
      BufferCoversOptInterval (BufferVal.ofConst cb) d (some iv.min, some iv.max)
  hDef        : ∀ bExpr ∈ ctx.spec.buffers, ∃ mb, ctx.valMap bExpr.sym = some mb ∧
    ∀ c : Coord, Box.ContainsCoord (reqBox bExpr.sym) c → mb.ContainsCoord c ∧ (mb.data c).isSome
  hOutDef     : ∀ (j : Nat) (ob : BufferVal) (om : MathBuf), ctx.outBufs[j]? = some ob → outMathBufs[j]? = some om →
    ∀ c : Coord, ob.ContainsCoord c → (om.data c).isSome
  hIntElemSz  : ∀ bExpr ∈ ctx.spec.buffers, bExpr.sym ∉ ctx.spec.inputs → bExpr.sym ∉ ctx.spec.outputs →
    bExpr.constant.isNone → ∃ sz : Int, evalPureInt ctx.opEnv.exprFns ctx.rootEnv bExpr.elemSize = .ok sz ∧ sz ≥ 0
  hLoopsPure  : ∀ node ∈ ctx.spec.loops.loops,
    (∃ s : Int, evalPureInt ctx.opEnv.exprFns ctx.rootEnv node.step = .ok s ∧ s > 0) ∧
    (∃ mw : Int, evalPureInt ctx.opEnv.exprFns ctx.rootEnv node.maxWorkers = .ok mw)
  hCopyPure   : ∀ f ∈ ctx.spec.funcs, ∀ copyOp isPadded, f.kind = .copy copyOp isPadded →
    (∀ inp ∈ f.inputs,
      (∃ b, evalPureBox ctx.opEnv.exprFns ctx.rootEnv inp.inputCrop = .ok b) ∧
      (∃ b, evalPureBox ctx.opEnv.exprFns ctx.rootEnv inp.outputCrop = .ok b) ∧
      (∀ s? ∈ inp.outputSlice, ∀ e, s? = some e → ∃ v, evalPureInt ctx.opEnv.exprFns ctx.rootEnv e = .ok v) ∧
      (∀ o ∈ f.outputs, ∀ c : Coord, Box.ContainsCoord (reqBox o.buffer) c → ∀ iv ∈ inp.bounds, ∀ e, iv.min = some e →
        ∃ v : Int, evalPureInt ctx.opEnv.exprFns (bindOutputCoords ctx.rootEnv o.dims (dropSlicedCoords inp.outputSlice c)) e = .ok v)) ∧
    (isPadded = true → ∀ o ∈ f.outputs, ∀ padInp, f.inputs[1]? = some padInp →
      ∀ (d : Nat) (ivO ivP : Interval), (reqBox o.buffer)[d]? = some ivO → (reqBox padInp.buffer)[d]? = some ivP →
        OptIntervalSubset (some ivO.min, some ivO.max) (some ivP.min, some ivP.max))

/-- Slot-level preservation of `done` across execution inside scope `r` with live map `live`. -/
structure DonePreserved (ctx : SimCtx) (r : LoopRef) (live : LiveMap) (done done' : DonePred) : Prop where
  nonLive : ∀ v c, live v = none → done v c → done' v c
  unfoldedOrOutside : ∀ b info, ctx.spec.findBuffer? b.sym = some b → live b.sym = some info →
    (hasAnyFold ctx.fp info.rootSym = false ∨
      ∀ prodR, ctx.spec.findProducer? info.rootSym = some prodR → ¬ ctx.spec.loops.Ancestor r (ctx.ap.resolved.computeAt prodR.id)) →
    ∀ c, done b.sym c → done' b.sym c
  rootDisjointSlot : ∀ b info, ctx.spec.findBuffer? b.sym = some b → live b.sym = some info → b.sym = info.rootSym →
    ∀ c, done b.sym c → (∀ cW, info.curBuf.ContainsCoord cW → foldCoord info.allocDims c ≠ foldCoord info.allocDims cW) →
      done' b.sym c

@[slinky_frame]
theorem DonePreserved.refl (ctx : SimCtx) (r : LoopRef) (live : LiveMap) (done : DonePred) :
    DonePreserved ctx r live done done := ⟨fun _ _ _ h => h, fun _ _ _ _ _ _ h => h, fun _ _ _ _ _ _ h _ => h⟩

theorem DonePreserved.trans {ctx : SimCtx} {r : LoopRef} {live : LiveMap} {d₁ d₂ d₃ : DonePred}
    (h12 : DonePreserved ctx r live d₁ d₂) (h23 : DonePreserved ctx r live d₂ d₃) : DonePreserved ctx r live d₁ d₃ :=
  ⟨fun v c hl h => h23.nonLive v c hl (h12.nonLive v c hl h),
   fun b i hfb hl hnp c h => h23.unfoldedOrOutside b i hfb hl hnp c (h12.unfoldedOrOutside b i hfb hl hnp c h),
   fun b i hfb hl hrt c h hd => h23.rootDisjointSlot b i hfb hl hrt c (h12.rootDisjointSlot b i hfb hl hrt c h hd) hd⟩

theorem DonePreserved.lift_parent {ctx : SimCtx} {a r : LoopRef} {liveA liveR : LiveMap} {done done' : DonePred}
    (hAnc : ctx.spec.loops.Ancestor a r) (hDom : ∀ v, (liveR v).isSome = (liveA v).isSome)
    (hSub : ∀ v iA iR, liveA v = some iA → liveR v = some iR →
      iR.rootSym = iA.rootSym ∧ iR.allocDims = iA.allocDims ∧ ∀ c, iR.curBuf.ContainsCoord c → iA.curBuf.ContainsCoord c)
    (hPres : DonePreserved ctx r liveR done done') : DonePreserved ctx a liveA done done' := by
  have hNone : ∀ v, liveA v = none → liveR v = none := fun v h => by have := hDom v; cases h0 : liveR v <;> simp [h0, h] at this ⊢
  have hSome : ∀ v iA, liveA v = some iA → ∃ iR, liveR v = some iR := fun v iA h => by have := hDom v; cases h0 : liveR v <;> simp [h0, h] at this ⊢
  refine ⟨fun v c hlA => hPres.nonLive v c (hNone v hlA), fun b iA hfb hlA hnpA c h => ?_, fun b iA hfb hlA hrtA c h hd => ?_⟩
  · obtain ⟨iR, hlR⟩ := hSome b.sym iA hlA; obtain ⟨hR, _⟩ := hSub b.sym iA iR hlA hlR
    exact hPres.unfoldedOrOutside b iR hfb hlR (hR ▸ hnpA.imp id fun hP prod hp hA => hP prod hp (hAnc.trans hA)) c h
  · obtain ⟨iR, hlR⟩ := hSome b.sym iA hlA; obtain ⟨hR, hD, hS⟩ := hSub b.sym iA iR hlA hlR
    exact hPres.rootDisjointSlot b iR hfb hlR (hrtA.trans hR.symm) c h (fun cW hcW => hD ▸ hd cW (hS cW hcW))

/-- Bounds region established as `done` for buffer `v` within scope `r`. -/
def scopeDoneBoundsAt (fp : FoldedPipeline) (r : LoopRef) (v : Var) : Option BoxExpr :=
  match fp.slideInfoOf v with
  | some si => if si.loopRef != r && fp.base.spec.loops.isAncestor si.loopRef r then fp.curBoundsAt r v else fp.rawBoundsAt r v
  | none => fp.rawBoundsAt r v

theorem scopeDoneBoundsAt_eq_raw_of_not_strict {spec : PipelineSpec} {fp : FoldedPipeline}
    (hf : FoldedValid spec fp) {r : LoopRef} (hr : r < spec.loops.size) {v : Var}
    (h : ∀ si, fp.slideInfoOf v = some si → ¬ (si.loopRef ≠ r ∧ spec.loops.Ancestor si.loopRef r)) :
    scopeDoneBoundsAt fp r v = fp.rawBoundsAt r v := by
  unfold scopeDoneBoundsAt
  cases hSl : fp.slideInfoOf v with | none => rfl | some si =>
  cases hC : (si.loopRef != r && fp.base.spec.loops.isAncestor si.loopRef r) with | false => simp [hC] | true =>
  simp_bool at hC
  exact absurd ⟨hC.1, (LoopNest.isAncestor_iff_Ancestor hf.base_valid.resolved_valid.tree_wf hr).mp (hf.base_valid.spec_eq ▸ hC.2)⟩ (h si hSl)

theorem scopeDoneBoundsAt_eq_cur_of_not_slid_here {spec : PipelineSpec} {fp : FoldedPipeline}
    (hf : FoldedValid spec fp) {r : LoopRef} (hr : r < spec.loops.size) {b : BufferExpr} (hb : b ∈ spec.buffers)
    (h : ∀ si, fp.slideInfoOf b.sym = some si → si.loopRef ≠ r) :
    scopeDoneBoundsAt fp r b.sym = fp.curBoundsAt r b.sym := by
  unfold scopeDoneBoundsAt
  cases hSl : fp.slideInfoOf b.sym with
  | none => exact (fp_curBoundsAt_eq_rawBoundsAt_of_not_slid_anc hf hr hb (by simp [hSl])).symm
  | some si =>
    cases hAnc : fp.base.spec.loops.isAncestor si.loopRef r with
    | true => simp [hAnc, bne_iff_ne.mpr (h si hSl)]
    | false =>
      simp only [hAnc, Bool.and_false, Bool.false_eq_true, ↓reduceIte]
      refine (fp_curBoundsAt_eq_rawBoundsAt_of_not_slid_anc hf hr hb fun si' h0 hA => ?_).symm
      rw [hSl, Option.some.injEq] at h0; subst si'
      have := (LoopNest.isAncestor_iff_Ancestor hf.base_valid.resolved_valid.tree_wf hr).mpr hA
      rw [← hf.base_valid.spec_eq, hAnc] at this; cases this

/-- Cell-level heap transition frame. -/
structure HeapWrittenFrame (outBufs : List BufferVal) (h₀ h₁ : Heap) : Prop where
  allocs_le : h₀.allocs.length ≤ h₁.allocs.length
  sameOutside : Heap.SameOutside (outBufs.filterMap BufferVal.allocId?) h₀ h₁
  alloc_upd : ∀ ob id a, ob ∈ outBufs → ob.backing = .alloc id → h₀.get? id = some a →
    ∃ a', h₁.get? id = some a' ∧ a'.dims = a.dims ∧ a'.elemSize = a.elemSize ∧ a'.storage = a.storage ∧
      a'.alive = a.alive ∧ ∀ key, ¬ CellInWrittenRegion outBufs id a.dims key → a'.cells key = a.cells key

@[slinky_frame]
theorem HeapWrittenFrame.refl (outBufs : List BufferVal) (h : Heap) : HeapWrittenFrame outBufs h h :=
  ⟨Nat.le_refl _, fun _ _ _ hg => hg, fun _ _ a _ _ hg => ⟨a, hg, rfl, rfl, rfl, rfl, fun _ _ => rfl⟩⟩

theorem HeapWrittenFrame.trans {outBufs : List BufferVal} {h₀ h₁ h₂ : Heap}
    (h01 : HeapWrittenFrame outBufs h₀ h₁) (h12 : HeapWrittenFrame outBufs h₁ h₂) : HeapWrittenFrame outBufs h₀ h₂ :=
  ⟨Nat.le_trans h01.allocs_le h12.allocs_le,
   fun id a hNot hg => h12.sameOutside id a hNot (h01.sameOutside id a hNot hg),
   fun ob id a hob hbk hg0 =>
     let ⟨a₁, hg₁, hd₁, he₁, hs₁, ha₁, hc₁⟩ := h01.alloc_upd ob id a hob hbk hg0
     let ⟨a₂, hg₂, hd₂, he₂, hs₂, ha₂, hc₂⟩ := h12.alloc_upd ob id a₁ hob hbk hg₁
     ⟨a₂, hg₂, hd₂.trans hd₁, he₂.trans he₁, hs₂.trans hs₁, ha₂.trans ha₁, fun key hNot => (hc₂ key (hd₁ ▸ hNot)).trans (hc₁ key hNot)⟩⟩

theorem HeapWrittenFrame.mono {outBufs₁ outBufs₂ : List BufferVal} {h₀ h₁ : Heap}
    (hSub : ∀ ob ∈ outBufs₁, ob ∈ outBufs₂) (hf : HeapWrittenFrame outBufs₁ h₀ h₁) : HeapWrittenFrame outBufs₂ h₀ h₁ where
  allocs_le := hf.allocs_le
  sameOutside := fun id a hNot => hf.sameOutside id a fun hm =>
    let ⟨ob, hob, hbk⟩ := mem_allocIds_iff.mp hm; hNot (mem_allocIds_iff.mpr ⟨ob, hSub ob hob, hbk⟩)
  alloc_upd := fun _ id a _ _ hg0 => by
    by_cases hMem : id ∈ outBufs₁.filterMap BufferVal.allocId?
    · obtain ⟨ob₁, hob₁, hbk₁⟩ := mem_allocIds_iff.mp hMem
      obtain ⟨a', hg', hd, he, hs, ha, hc⟩ := hf.alloc_upd ob₁ id a hob₁ hbk₁ hg0
      exact ⟨a', hg', hd, he, hs, ha, fun key hNot => hc key fun ⟨obW, hobW, hR⟩ => hNot ⟨obW, hSub obW hobW, hR⟩⟩
    · exact ⟨a, hf.sameOutside id a hMem hg0, rfl, rfl, rfl, rfl, fun _ _ => rfl⟩

/-- Case 1 of `LiveRootValid`: internal heap-allocated root buffer. -/
structure LiveRootInternal (ctx : SimCtx) (live : LiveMap) (env : Env) (st : RuntimeState)
    (b : BufferExpr) (info : LiveBufInfo) (rb : BufferExpr) (rInfo : LiveBufInfo) (id : AllocId) : Prop where
  findBuffer : ctx.spec.findBuffer? info.rootSym = some rb
  isInternal : IsInternalBuf ctx.spec rb
  live_root : live info.rootSym = some rInfo
  rootBacking_eq : info.rootBacking = .alloc id
  rInfo_rootBacking_eq : rInfo.rootBacking = .alloc id
  allocDims_eq : info.allocDims = rInfo.allocDims
  rootBuf_eq : info.rootBuf = rInfo.sharedBuf
  id_ge : ctx.st₀.heap.allocs.length ≤ id.id
  id_lt : id.id < st.heap.allocs.length
  alloc_alive : ∃ a, st.heap.get? id = some a ∧ a.alive = true ∧
    a.dims = info.allocDims ∧ a.elemSize = rInfo.elemSize ∧ a.storage = rInfo.storage
  sharedBuf_backing : rInfo.sharedBuf.backing = .alloc id
  sharedBuf_dims : rInfo.sharedBuf.dims = info.allocDims
  sharedBuf_rank : rInfo.sharedBuf.rank = rb.dims.length
  sharedBuf_coordMap : rInfo.sharedBuf.coordMap = CoordMap.identity rb.dims.length
  sharedBuf_nonBroadcast : NonBroadcast rInfo.sharedBuf
  allocDims_props : ∀ d dv, info.allocDims[d]? = some dv →
    dv.stride = 1 ∧ dv.foldFactor = ((ctx.fp.dimFoldAt rb.sym d).map (·.factor)).getD DimVal.unfolded
  self_rInfo_eq : b.sym = info.rootSym → rInfo = info
  self_grown : b.sym = info.rootSym → b.sym ∈ ctx.al.forest.wasGrown →
    ∃ shSym pBox ePBox, ctx.al.forest.sharedSym? b.sym = some shSym ∧ env.lookupBuf shSym = some info.sharedBuf ∧
      ctx.al.forest.physBoundsOf? b.sym = some pBox ∧ evalPureBox ctx.opEnv.exprFns env pBox = .ok ePBox ∧
      (∀ c, info.sharedBuf.ContainsCoord c ↔ MathBuf.CoordInOptBox ePBox c) ∧ DimBoundedByBox info.sharedBuf ePBox
  self_notGrown : b.sym = info.rootSym → b.sym ∉ ctx.al.forest.wasGrown → info.sharedBuf = info.fullBuf

/-- Case 2 of `LiveRootValid`: external output root buffer (`spec.outputs[j]`). -/
structure LiveRootExtOut (ctx : SimCtx) (info : LiveBufInfo) (j : Nat) (ob0 : BufferVal) : Prop where
  output_at : ctx.spec.outputs[j]? = some info.rootSym
  outBuf_at : ctx.outBufs[j]? = some ob0
  rootBacking_eq : info.rootBacking = ob0.backing
  rootBuf_eq : info.rootBuf = ob0
  allocDims_eq : ∀ id a0, ob0.backing = .alloc id → ctx.st₀.heap.get? id = some a0 → info.allocDims = a0.dims

/-- Case 3 of `LiveRootValid`: external input root buffer (`spec.inputs[i]`). -/
structure LiveRootExtIn (ctx : SimCtx) (b : BufferExpr) (info : LiveBufInfo) (i : Nat) (ib : BufferVal) : Prop where
  input_at : ctx.spec.inputs[i]? = some info.rootSym
  inBuf_at : ctx.inBufs[i]? = some ib
  rootBacking_eq : info.rootBacking = ib.backing
  rootBuf_eq : info.rootBuf = ib
  fullBuf_eq : info.fullBuf = ib
  curBuf_eq : info.curBuf = ib
  toRoot_eq : ∀ c, info.toRoot c = canonCoord ib.rank c
  full_rank : info.fullBuf.rank = b.dims.length

/-- Case 4 of `LiveRootValid`: constant buffer root (`rb.constant = some cb`). -/
structure LiveRootConst (ctx : SimCtx) (b : BufferExpr) (info : LiveBufInfo) (rb : BufferExpr) (cb : ConstBuffer) : Prop where
  findBuffer : ctx.spec.findBuffer? info.rootSym = some rb
  constant_eq : rb.constant = some cb
  dims_le : cb.dims.length ≤ rb.dims.length
  rootBacking_eq : info.rootBacking = .const cb
  rootBuf_eq : info.rootBuf = BufferVal.ofConst cb
  curBuf_eq : info.curBuf = info.fullBuf
  fullBuf_backing : info.fullBuf.backing = .const cb
  toRoot_len : ∀ c, (info.toRoot c).length = rb.dims.length
  full_contains_iff : ∀ c, info.fullBuf.ContainsCoord c ↔ (BufferVal.ofConst cb).ContainsCoord (info.toRoot c)
  full_toAllocCoord : ∀ c, info.fullBuf.toAllocCoord c = (BufferVal.ofConst cb).toAllocCoord (info.toRoot c)
  full_rank : info.fullBuf.rank = b.dims.length
  full_nonBroadcast : NonBroadcast (BufferVal.ofConst cb) → NonBroadcast info.fullBuf

/-- Classification of the root of an alias tree containing live internal buffer `b`. -/
inductive LiveRootValid (ctx : SimCtx) (live : LiveMap) (env : Env) (st : RuntimeState) (b : BufferExpr) (info : LiveBufInfo) : Prop where
  | internal (rb : BufferExpr) (rInfo : LiveBufInfo) (id : AllocId) (h : LiveRootInternal ctx live env st b info rb rInfo id)
  | extOut (j : Nat) (ob0 : BufferVal) (h : LiveRootExtOut ctx info j ob0)
  | extIn (i : Nat) (ib : BufferVal) (h : LiveRootExtIn ctx b info i ib)
  | constBuf (rb : BufferExpr) (cb : ConstBuffer) (h : LiveRootConst ctx b info rb cb)

/-- Invariant bundle for a live internal buffer whose alias-tree root is mutable. -/
structure MutableBufValid (ctx : SimCtx) (r : LoopRef) (env : Env) (b : BufferExpr) (info : LiveBufInfo) : Prop where
  full_rank : info.fullBuf.rank = b.dims.length
  cur_rank : info.curBuf.rank = b.dims.length
  full_nonBroadcast : NonBroadcast info.fullBuf
  cur_nonBroadcast : NonBroadcast info.curBuf
  toRoot_len : ∀ c, (info.toRoot c).length = info.rootBuf.rank
  toRoot_congr : ∀ c₁ c₂, (∀ d < b.dims.length, c₁.getD d 0 = c₂.getD d 0) → info.toRoot c₁ = info.toRoot c₂
  toRoot_inj : ∀ c₁ c₂, info.toRoot c₁ = info.toRoot c₂ → ∀ d < b.dims.length, c₁.getD d 0 = c₂.getD d 0
  allocBox_ok : ∃ allocBox eAllocBox,
    ctx.fp.rawBoundsAt (ctx.ap.resolved.storeAt b.sym) b.sym = some allocBox ∧
    evalPureBox ctx.opEnv.exprFns env allocBox = .ok eAllocBox ∧
    (∀ c : Coord, info.fullBuf.ContainsCoord c ↔ MathBuf.CoordInOptBox eAllocBox c) ∧ DimBoundedByBox info.fullBuf eAllocBox
  full_foldFactor : info.rootSym ∉ ctx.spec.outputs → ∀ (d : Nat) (dv : DimVal), info.fullBuf.dims[d]? = some dv →
    dv.foldFactor = ((ctx.al.effectiveDimFoldAt b.sym d).map (·.factor)).getD DimVal.unfolded
  cur_foldFactor : info.rootSym ∉ ctx.spec.outputs → ∀ (d : Nat) (dv : DimVal), info.curBuf.dims[d]? = some dv →
    dv.foldFactor = ((ctx.al.effectiveDimFoldAt b.sym d).map (·.factor)).getD DimVal.unfolded
  cur_extent_le_fold : ∀ (d : Nat) (dv : DimVal) fi, info.curBuf.dims[d]? = some dv →
    ctx.fp.dimFoldAt b.sym d = some fi → ctx.spec.loops.Ancestor fi.loopRef r → dv.extent ≤ fi.factor
  extOut_nsa : ctx.al.forest.findRoot b.sym ∈ ctx.spec.outputs → NonSelfAliased info.fullBuf ∧ NonSelfAliased info.curBuf
  diag_valid : info.rootSym ∉ ctx.spec.outputs → ctx.al.forest.chainIsDiagonal b.sym = true →
    ∃ offs, info.diagOffs? = some offs ∧ (info.fullBuf.isEmpty = false → DiagonalCoordMap info.fullBuf offs) ∧
      (∀ (d : Nat) (dv : DimVal), info.fullBuf.dims[d]? = some dv → dv.stride = 1)
  self_root : b.sym = info.rootSym →
    info.fullBuf.coordMap = CoordMap.identity b.dims.length ∧
    info.curBuf.coordMap = CoordMap.identity b.dims.length ∧ (∀ c, info.toRoot c = canonCoord b.dims.length c)

/-- Alias-edge coordinate correspondence between a live child buffer and its parent. -/
structure LiveEdgeMapValid (ctx : SimCtx) (live : LiveMap) (info : LiveBufInfo) (p : Var) (tr : AliasTransform) : Prop where
  pNode_exists : ∃ pNode, ctx.ap.findNode? p = some pNode
  offsets_eval : ∃ offVals, tr.offsets.mapM (evalPureInt ctx.opEnv.exprFns ctx.sanEnv) = .ok offVals
  slice_eval : ∃ sliceVals, (tr.outputSlice.mapM (fun s? => match s? with
      | none => (.ok none : Except EvalError (Option Int)) | some e => (evalPureInt ctx.opEnv.exprFns ctx.sanEnv e).map some)) = .ok sliceVals
  toRoot_eq : ∀ {pNode offVals sliceVals}, ctx.ap.findNode? p = some pNode →
    tr.offsets.mapM (evalPureInt ctx.opEnv.exprFns ctx.sanEnv) = .ok offVals →
    (tr.outputSlice.mapM (fun s? => match s? with
      | none => (.ok none : Except EvalError (Option Int)) | some e => (evalPureInt ctx.opEnv.exprFns ctx.sanEnv e).map some)) = .ok sliceVals →
    ((∃ pInfo, live p = some pInfo ∧ ∀ c, info.toRoot c = pInfo.toRoot (evalEdgeMap tr pNode.expr.dims.length offVals sliceVals c)) ∨
     (live p = none ∧ p = info.rootSym ∧ ∀ c, info.toRoot c = evalEdgeMap tr pNode.expr.dims.length offVals sliceVals c))

theorem LiveEdgeMapValid.ofWitnesses {ctx : SimCtx} {live : LiveMap} {info : LiveBufInfo} {p : Var} {tr : AliasTransform}
    {pNode : BufferNode} {offVals : List Int} {sliceVals : List (Option Int)}
    (hPNode : ctx.ap.findNode? p = some pNode) (hOff : tr.offsets.mapM (evalPureInt ctx.opEnv.exprFns ctx.sanEnv) = .ok offVals)
    (hSl : (tr.outputSlice.mapM (fun s? => match s? with
      | none => (.ok none : Except EvalError (Option Int)) | some e => (evalPureInt ctx.opEnv.exprFns ctx.sanEnv e).map some)) = .ok sliceVals)
    (hEq : (∃ pInfo, live p = some pInfo ∧ ∀ c, info.toRoot c = pInfo.toRoot (evalEdgeMap tr pNode.expr.dims.length offVals sliceVals c)) ∨
      (live p = none ∧ p = info.rootSym ∧ ∀ c, info.toRoot c = evalEdgeMap tr pNode.expr.dims.length offVals sliceVals c)) :
    LiveEdgeMapValid ctx live info p tr :=
  ⟨⟨pNode, hPNode⟩, ⟨offVals, hOff⟩, ⟨sliceVals, hSl⟩, fun h1 h2 h3 => by
    cases Option.some.inj (hPNode.symm.trans h1); cases Except.ok.inj (hOff.symm.trans h2)
    cases Except.ok.inj (hSl.symm.trans h3); exact hEq⟩

theorem LiveEdgeMapValid.unpack {ctx : SimCtx} {live : LiveMap} {info : LiveBufInfo}
    {p : Var} {tr : AliasTransform} (h : LiveEdgeMapValid ctx live info p tr) :
    ∃ pNode offVals sliceVals, ctx.ap.findNode? p = some pNode ∧
      tr.offsets.mapM (evalPureInt ctx.opEnv.exprFns ctx.sanEnv) = .ok offVals ∧
      (tr.outputSlice.mapM (fun s? => match s? with
        | none => (.ok none : Except EvalError (Option Int)) | some e => (evalPureInt ctx.opEnv.exprFns ctx.sanEnv e).map some)) = .ok sliceVals ∧
      ((∃ pInfo, live p = some pInfo ∧ ∀ c, info.toRoot c = pInfo.toRoot (evalEdgeMap tr pNode.expr.dims.length offVals sliceVals c)) ∨
       (live p = none ∧ p = info.rootSym ∧ ∀ c, info.toRoot c = evalEdgeMap tr pNode.expr.dims.length offVals sliceVals c)) :=
  let ⟨pN, hPN⟩ := h.pNode_exists; let ⟨oV, hO⟩ := h.offsets_eval; let ⟨sV, hS⟩ := h.slice_eval
  ⟨pN, oV, sV, hPN, hO, hS, h.toRoot_eq hPN hO hS⟩

/-- Functional value agreement between a live internal buffer and its alias-tree root. -/
structure LiveTreeValValid (ctx : SimCtx) (live : LiveMap) (st : RuntimeState)
    (b : BufferExpr) (info : LiveBufInfo) (mb mbRoot : MathBuf) : Prop where
  mut_notFwdPad :
    (∀ p tr, ctx.al.forest.parentOf? b.sym = some (p, tr) → ¬ (tr.isForward = true ∧ tr.isPadded = true)) →
    info.rootSym ∉ ctx.spec.inputs → (∀ rb, ctx.spec.findBuffer? info.rootSym = some rb → rb.constant.isNone = true) →
    ∀ c, info.fullBuf.ContainsCoord c → mb.data (canonCoord b.dims.length c) = mbRoot.data (info.toRoot c)
  extRo_all :
    (∀ p tr, ctx.al.forest.parentOf? b.sym = some (p, tr) → ¬ (tr.isForward = true ∧ tr.isPadded = true)) →
    (info.rootSym ∈ ctx.spec.inputs ∨ ∃ rb, ctx.spec.findBuffer? info.rootSym = some rb ∧ rb.constant.isSome = true) →
    (∀ b' ∈ ctx.spec.buffers, b'.sym ∉ ctx.spec.inputs → b'.constant.isNone = true →
      (ctx.spec.findProducer? b'.sym).isSome = true → ∃ mb', ctx.valMap b'.sym = some mb' ∧ ∀ c, mb'.ContainsCoord c) →
    ∀ c, st.heap.readBuf info.fullBuf c = mb.data c
  extRo_box0 :
    (∀ p tr, ctx.al.forest.parentOf? b.sym = some (p, tr) → ¬ (tr.isForward = true ∧ tr.isPadded = true)) →
    (info.rootSym ∈ ctx.spec.inputs ∨ ∃ rb, ctx.spec.findBuffer? info.rootSym = some rb ∧ rb.constant.isSome = true) →
    ∀ box0 eBox0, ctx.ap.scopeBoundsAt 0 b.sym = some box0 → evalPureBox ctx.opEnv.exprFns ctx.sanEnv box0 = .ok eBox0 →
      ∀ c, MathBuf.CoordInOptBox eBox0 c → st.heap.readBuf info.fullBuf c = mb.data c
  fwdPad :
    ∀ p tr, ctx.al.forest.parentOf? b.sym = some (p, tr) → tr.isForward = true → tr.isPadded = true →
    ∃ rInfo, live info.rootSym = some rInfo ∧
      ∀ c, info.fullBuf.ContainsCoord c → rInfo.fullBuf.ContainsCoord (info.toRoot c) →
        mb.data (canonCoord b.dims.length c) = mbRoot.data (info.toRoot c)

/-- Cell-level value invariant for a live internal buffer. -/
structure LiveValDoneValid (ctx : SimCtx) (done : DonePred) (st : RuntimeState)
    (b : BufferExpr) (info : LiveBufInfo) (mb : MathBuf) : Prop where
  unfolded_cell :
    (∀ d fi, ctx.fp.dimFoldAt info.rootSym d = some fi → fi.loopRef = ctx.ap.resolved.storeAt info.rootSym) →
    info.rootSym ∉ ctx.spec.inputs → info.rootSym ∉ ctx.spec.outputs →
    (∀ rb, ctx.spec.findBuffer? info.rootSym = some rb → rb.constant.isNone = true) →
    ∀ c : Coord, info.fullBuf.ContainsCoord c →
      st.heap.readBuf info.fullBuf c = none ∨ st.heap.readBuf info.fullBuf c = mb.data (canonCoord b.dims.length c)
  done_cell : ∀ c : Coord, info.fullBuf.ContainsCoord c → done b.sym c →
    st.heap.readBuf info.fullBuf c = mb.data c ∧ mb.data c = mb.data (canonCoord b.dims.length c)

/-- Named invariant bundle for each live internal buffer `b` (`live b.sym = some info`). -/
structure LiveBufValid (ctx : SimCtx) (r : LoopRef) (env : Env) (live : LiveMap)
    (done : DonePred) (st : RuntimeState) (b : BufferExpr) (info : LiveBufInfo) : Prop where
  hRootSym     : info.rootSym = ctx.al.forest.findRoot b.sym
  hRoot        : LiveRootValid ctx live env st b info
  hEnvCur      : env.lookupBuf b.sym = some info.curBuf
  hEnvFull     : env.lookupBuf (inputSymForUse ctx.ap b.sym) = some info.fullBuf
  hEnvUnc      : ∀ n u, ctx.ap.findNode? b.sym = some n → n.uncroppedSym = some u → env.lookupBuf u = some info.fullBuf
  hFullBacking : info.fullBuf.backing = info.rootBacking ∨ info.fullBuf.backing = .none
  hCurBacking  : info.curBuf.backing = info.rootBacking ∨ info.curBuf.backing = .none
  hFullCM      : CoordMapInRange info.fullBuf
  hCurCM       : CoordMapInRange info.curBuf
  hFullToRoot  : ∀ c : Coord, info.fullBuf.ContainsCoord c →
    info.fullBuf.backing = info.rootBacking ∧ info.rootBuf.ContainsCoord (info.toRoot c) ∧
    info.fullBuf.toAllocCoord c = info.rootBuf.toAllocCoord (info.toRoot c)
  hInRootOrig  : ∀ rInfo, live info.rootSym = some rInfo →
    (∀ p tr, ctx.al.forest.parentOf? b.sym = some (p, tr) → ¬ (tr.isForward = true ∧ tr.isPadded = true)) →
    ∀ c : Coord, info.fullBuf.ContainsCoord c → rInfo.fullBuf.ContainsCoord (info.toRoot c)
  hCurToFull   : ∀ c : Coord, info.curBuf.ContainsCoord c →
    info.curBuf.backing = info.rootBacking ∧ info.fullBuf.ContainsCoord c ∧
    info.curBuf.toAllocCoord c = info.fullBuf.toAllocCoord c
  hMutable     : info.rootSym ∉ ctx.spec.inputs →
    (∀ rb, ctx.spec.findBuffer? info.rootSym = some rb → rb.constant.isNone = true) → MutableBufValid ctx r env b info
  hCurDom      : (∃ f, ctx.spec.findProducer? b.sym = some f ∧ ctx.spec.loops.Ancestor r (ctx.ap.resolved.computeAt f.id)) →
    info.rootSym ∉ ctx.spec.inputs → (∀ rb, ctx.spec.findBuffer? info.rootSym = some rb → rb.constant.isNone = true) →
    ∃ curBox eCurBox, ctx.fp.curBoundsAt r b.sym = some curBox ∧ evalPureBox ctx.opEnv.exprFns env curBox = .ok eCurBox ∧
      (∀ c : Coord, info.curBuf.ContainsCoord c ↔ MathBuf.CoordInOptBox eCurBox c) ∧ DimBoundedByBox info.curBuf eCurBox
  hEdgeMap     : ∀ p tr, ctx.al.forest.parentOf? b.sym = some (p, tr) → LiveEdgeMapValid ctx live info p tr
  hTreeVal     : ∀ mb mbRoot, ctx.valMap b.sym = some mb → ctx.valMap info.rootSym = some mbRoot →
    LiveTreeValValid ctx live st b info mb mbRoot
  hValDone     : ∀ mb, ctx.valMap b.sym = some mb → LiveValDoneValid ctx done st b info mb

theorem LiveBufValid.readExtRo {ctx : SimCtx} {r : LoopRef} {env : Env} {live : LiveMap}
    {done : DonePred} {st : RuntimeState} {b : BufferExpr} {info : LiveBufInfo}
    (hLP : LiveBufValid ctx r env live done st b info) (hInt : IsInternalBuf ctx.spec b)
    {mb mbRoot : MathBuf} (hmb : ctx.valMap b.sym = some mb) (hmbRoot : ctx.valMap info.rootSym = some mbRoot)
    (hNotFP : ∀ p tr, ctx.al.forest.parentOf? b.sym = some (p, tr) → ¬ (tr.isForward = true ∧ tr.isPadded = true))
    (hExtRo : info.rootSym ∈ ctx.spec.inputs ∨ ∃ rb, ctx.spec.findBuffer? info.rootSym = some rb ∧ rb.constant.isSome = true) :
    (∀ c, st.heap.readBuf info.fullBuf c = mb.data c) ∨
    (∃ box0 eBox0, ctx.ap.scopeBoundsAt 0 b.sym = some box0 ∧ evalPureBox ctx.opEnv.exprFns ctx.sanEnv box0 = .ok eBox0 ∧
      ∀ c, MathBuf.CoordInOptBox eBox0 c → st.heap.readBuf info.fullBuf c = mb.data c) :=
  let hT := hLP.hTreeVal mb mbRoot hmb hmbRoot
  ctx.hIntDom.elim (fun hAll => .inl (hT.extRo_all hNotFP hExtRo hAll)) fun hBox =>
    let ⟨_, _, box0, eBox0, hB0, hEvB0, _⟩ := hBox b hInt.mem hInt.notInput hInt.notConst hInt.hasProducer
    .inr ⟨box0, eBox0, hB0, hEvB0, hT.extRo_box0 hNotFP hExtRo box0 eBox0 hB0 hEvB0⟩

/-- Invariant bundle for an external output buffer `v = spec.outputs[j]` with base `ob0 = outBufs[j]` and current view `curOb`. -/
structure ExtOutValid (ctx : SimCtx) (r : LoopRef) (env : Env)
    (done : DonePred) (st : RuntimeState) (v : Var) (ob0 curOb : BufferVal) : Prop where
  env_lookup : env.lookupBuf v = some curOb
  rank_eq : curOb.rank = ob0.rank
  backing_ok : curOb.backing = ob0.backing ∨ curOb.backing = .none
  toBase : ∀ c : Coord, curOb.ContainsCoord c →
    curOb.backing = ob0.backing ∧ ob0.ContainsCoord c ∧ curOb.toAllocCoord c = ob0.toAllocCoord c
  nonBroadcast : NonBroadcast curOb
  nonSelfAliased : NonSelfAliased curOb
  coordMapInRange : CoordMapInRange curOb
  injective : ∀ id a, ob0.backing = .alloc id → ctx.st₀.heap.get? id = some a → InjectiveStorage curOb a.dims
  curDom : (∃ f, ctx.spec.findProducer? v = some f ∧ ctx.spec.loops.Ancestor r (ctx.ap.resolved.computeAt f.id)) →
    ∃ curBox eCurBox, ctx.fp.curBoundsAt r v = some curBox ∧ evalPureBox ctx.opEnv.exprFns env curBox = .ok eCurBox ∧
      ∀ c : Coord, curOb.ContainsCoord c ↔ MathBuf.CoordInOptBox eCurBox c
  done_ok : ∀ mb, ctx.valMap v = some mb → ∀ c : Coord, ob0.ContainsCoord c → done v c →
    st.heap.readBuf ob0 c = mb.data c ∧ mb.data c = mb.data (canonCoord ob0.rank c)

/-- Core simulation invariant maintained at scope `r`. -/
structure SimInv (ctx : SimCtx) (r : LoopRef) (env : Env) (live : LiveMap) (done : DonePred) (st : RuntimeState) : Prop where
  hr : r < ctx.spec.loops.size
  hHeapLen : ctx.st₀.heap.allocs.length ≤ st.heap.allocs.length
  hFrame : HeapFrame ctx.outBufs ctx.st₀.heap st.heap
  hAg0 : ∀ v, OkVarAtScope ctx.spec ctx.ap.resolved ctx.ap.sanitizer 0 v → env v = ctx.sanEnv v
  hAncLV : AncLoopEnvOk ctx.spec ctx.fp ctx.opEnv.exprFns r env
  hHoist : ∀ p ∈ ctx.ap.hoistedScalars,
    ∃ val : Int, evalPureInt ctx.opEnv.exprFns ctx.sanEnv p.2 = .ok val ∧ env p.1 = some (.int val)
  hExtIn : ∀ (i : Nat) (v : Var) (ib : BufferVal),
    ctx.spec.inputs[i]? = some v → ctx.inBufs[i]? = some ib → env.lookupBuf v = some ib
  hConst : ∀ b ∈ ctx.spec.buffers, ∀ cb, b.constant = some cb → env.lookupBuf b.sym = some (BufferVal.ofConst cb)
  hExtOutClones : ∀ (k : Nat) (v : Var) (ob0 : BufferVal),
    ctx.spec.outputs[k]? = some v → ctx.outBufs[k]? = some ob0 →
    ctx.al.forest.parentOf.any (fun (_, p, _) => p == v) = true → env.lookupBuf ⟨ctx.al.nextVarId + 3 + k⟩ = some ob0
  hExtOut : ∀ (j : Nat) (v : Var) (ob0 : BufferVal),
    ctx.spec.outputs[j]? = some v → ctx.outBufs[j]? = some ob0 → ∃ curOb : BufferVal, ExtOutValid ctx r env done st v ob0 curOb
  hLiveSound : ∀ v info, live v = some info →
    ∃ b, ctx.spec.findBuffer? v = some b ∧ IsInternalBuf ctx.spec b ∧ ctx.spec.loops.Ancestor (ctx.ap.resolved.storeAt v) r
  hLiveProps : ∀ b info, ctx.spec.findBuffer? b.sym = some b → live b.sym = some info → LiveBufValid ctx r env live done st b info
  hLiveDisj : ∀ v₁ v₂ info₁ info₂, ctx.al.forest.findRoot v₁ ≠ ctx.al.forest.findRoot v₂ →
    (ctx.al.forest.findRoot v₁ ∉ ctx.spec.inputs ∨ ctx.al.forest.findRoot v₂ ∉ ctx.spec.inputs) →
    live v₁ = some info₁ → live v₂ = some info₂ → ∀ id, info₁.rootBacking = .alloc id → info₂.rootBacking ≠ .alloc id

/-- Whether buffer `v`'s alias-tree root is mutable (neither an external input nor a constant). -/
def IsMutableRoot (ctx : SimCtx) (v : Var) : Prop :=
  ctx.al.forest.findRoot v ∉ ctx.spec.inputs ∧
  ∀ rb, ctx.spec.findBuffer? (ctx.al.forest.findRoot v) = some rb → rb.constant.isNone = true

section MutRootHelpers
private theorem SimCtx.parentOf?_none_of_ext (ctx : SimCtx) {v : Var}
    (h : v ∈ ctx.spec.inputs ∨ v ∈ ctx.spec.outputs) : ctx.al.forest.parentOf? v = none := by
  cases hP : ctx.al.forest.parentOf? v with | none => rfl | some pr =>
  obtain ⟨_, _, _, _, _, hChF, _, _, _, _, ep⟩ :=
    (ctx.hal.edges_valid v pr.1 pr.2 ((parentOf?_eq_some_iff ctx.hal.parentOf_nodup).mp hP)).unpack
  have hB := findNode?_basic ctx.hf hChF
  rcases h with hIn | hOut
  · have := hB.isInput_eq; rw [ep.child_notInput, decide_eq_true_eq.mpr hIn] at this; cases this
  · have := hB.isOutput_eq; rw [ep.child_notOutput, decide_eq_true_eq.mpr hOut] at this; cases this

private theorem SimCtx.isMutableRoot_of_no_extNode (ctx : SimCtx) {v : Var}
    (hNo : ∀ rn, ctx.ap.findNode? (ctx.al.forest.findRoot v) = some rn →
      rn.isInput = true ∨ rn.isConstant = true → False) : IsMutableRoot ctx v := by
  have hv := ctx.ha.resolved_valid
  refine ⟨fun hIn => ?_, fun rb hfrb => ?_⟩
  · obtain ⟨rb, hfrb, _⟩ := hv.inputs_valid _ hIn
    have hrbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfrb
    obtain ⟨rn, hfn, hRnV⟩ := ctx.ha.nodes_complete rb hrbM.1
    exact hNo rn (hrbM.2 ▸ hfn) (.inl (hRnV.isInput_eq.trans (decide_eq_true_eq.mpr (hrbM.2.symm ▸ hIn))))
  · cases hcb : rb.constant with | none => rfl | some _ =>
    have hrbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfrb
    obtain ⟨rn, hfn, hRnV⟩ := ctx.ha.nodes_complete rb hrbM.1
    exact absurd (.inr (by rw [hRnV.isConstant_eq, hcb]; rfl)) (hNo rn (hrbM.2 ▸ hfn))
end MutRootHelpers

theorem SimCtx.isMutableRoot_of_extOut (ctx : SimCtx) {v : Var} (hvOut : v ∈ ctx.spec.outputs) : IsMutableRoot ctx v := by
  have hv := ctx.ha.resolved_valid
  rw [IsMutableRoot, findRoot_of_parentOf?_none (ctx.parentOf?_none_of_ext (.inr hvOut))]
  refine ⟨fun hIn => (List.nodup_append.mp hv.ext_nodup).2.2 v (List.mem_append_right _ hIn) v hvOut rfl, fun rb hfrb => ?_⟩
  obtain ⟨b, hfb, hConstN, _⟩ := hv.outputs_valid v hvOut; rw [hfrb, Option.some.injEq] at hfb; subst b; exact hConstN

theorem SimCtx.isMutableRoot_of_loopCrop (ctx : SimCtx) {r : LoopRef} {v : Var} {d : Nat}
    (hr1 : 1 ≤ r) (hrLt : r < ctx.spec.loops.size) (hMem : (v, d) ∈ ctx.ap.resolved.loopCrops r) : IsMutableRoot ctx v := by
  have hv := ctx.ha.resolved_valid
  obtain ⟨f, b, hProd, hfb, _⟩ := (hv.loopCrops_valid r hr1 hrLt).2.2 v d hMem
  have hbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
  obtain ⟨hfM, o, ho, hoEq⟩ := (findProducer?_some_iff hv.all_out_bufs_nodup).mp hProd
  cases hP : ctx.al.forest.parentOf? v with
  | none =>
    rw [IsMutableRoot, findRoot_of_parentOf?_none hP]
    refine ⟨fun hIn => let ⟨_, _, _, hNoOut⟩ := hv.inputs_valid v hIn; hNoOut f hfM o ho hoEq, fun rb hfrb => ?_⟩
    rw [hfb, Option.some.injEq] at hfrb; subst rb
    cases hcb : b.constant with
    | none => rfl
    | some _ => exact absurd (hoEq.trans hbM.2.symm) ((hv.buffers_disjoint_args_lets b hbM.1).2.2 (by simp [hcb]) f hfM o ho)
  | some pr =>
    have hMemE := (parentOf?_eq_some_iff ctx.hal.parentOf_nodup).mp hP
    have hSameR : ctx.al.forest.findRoot v = ctx.al.forest.findRoot pr.1 := (ctx.hal.acyclic v pr.1 pr.2 hMemE).2
    have hLcTrue : isLoopCroppedAnywhere ctx.ap v = true := by
      unfold isLoopCroppedAnywhere; rw [ctx.ha.spec_eq]
      exact List.any_eq_true.mpr ⟨r - 1, List.mem_range.mpr (Nat.sub_lt_sub_right hr1 hrLt),
        by rw [Nat.sub_add_cancel hr1]; exact List.any_eq_true.mpr ⟨(v, d), hMem, by simp⟩⟩
    exact ctx.isMutableRoot_of_no_extNode fun rn hfn hExt => by
      have hF := ((ctx.hal.edges_valid v pr.1 pr.2 hMemE).extRootProps rn (hSameR ▸ hfn) hExt).notLoopCropped
      simp [hLcTrue] at hF

theorem SimCtx.isMutableRoot_of_slide (ctx : SimCtx) {b : BufferExpr} {si : SlideInfo}
    (hb : b ∈ ctx.spec.buffers) (hSl : ctx.fp.slideInfoOf b.sym = some si) : IsMutableRoot ctx b.sym := by
  obtain ⟨bf, hbf, hBfV⟩ := ctx.hf.bufFolds_valid b hb
  have hBfSl : bf.slideInfo? = some si := by unfold FoldedPipeline.slideInfoOf at hSl; rwa [hbf] at hSl
  have hUnal : ctx.al.forest.parentOf? b.sym = none := by
    cases hP : ctx.al.forest.parentOf? b.sym with | none => rfl | some pr =>
    have := (ctx.hal.edges_valid b.sym pr.1 pr.2 ((parentOf?_eq_some_iff ctx.hal.parentOf_nodup).mp hP)).child_noFoldOrSlide
    unfold hasAnyFoldOrSlide at this; simp [hbf, hBfSl] at this
  rw [IsMutableRoot, findRoot_of_parentOf?_none hUnal]
  refine ⟨fun hIn => by have := hBfV.extOrConst_noSlide (.inl hIn); simp [hBfSl] at this, fun rb hfrb => ?_⟩
  cases Option.some.inj (hfrb.symm.trans ((findBuffer?_eq_some_iff ctx.ha.resolved_valid.buf_syms_nodup).mpr ⟨hb, rfl⟩))
  cases hcb : b.constant with
  | none => rfl
  | some _ => have := hBfV.extOrConst_noSlide (.inr (.inr (by simp [hcb]))); simp [hBfSl] at this

theorem SimCtx.isExtReadOnlyRoot_false_iff (ctx : SimCtx) {v : Var}
    (hvBuf : (ctx.spec.findBuffer? (ctx.al.forest.findRoot v)).isSome = true) :
    ctx.al.isExtReadOnlyRoot v = false ↔ IsMutableRoot ctx v := by
  obtain ⟨rb, hfrb⟩ := Option.isSome_iff_exists.mp hvBuf
  have hrbM := (findBuffer?_eq_some_iff ctx.ha.resolved_valid.buf_syms_nodup).mp hfrb
  obtain ⟨rn, hRnF, hRnV⟩ := ctx.ha.nodes_complete rb hrbM.1
  have hRnF' : ctx.ap.findNode? (ctx.al.forest.findRoot v) = some rn := hrbM.2 ▸ hRnF
  unfold AliasedPipeline.isExtReadOnlyRoot; rw [hRnF']
  constructor
  · intro hF; simp_bool at hF
    refine ⟨fun hIn => by have := hRnV.isInput_eq.trans (decide_eq_true_eq.mpr (hrbM.2.symm ▸ hIn)); simp [hF.1] at this,
      fun rb' hfrb' => ?_⟩
    rw [hfrb, Option.some.injEq] at hfrb'; subst rb'
    cases hcb : rb.constant with | none => rfl | some _ => rw [hRnV.isConstant_eq, hcb] at hF; simp at hF
  · intro ⟨hNI, hNC⟩
    have h1 : rn.isInput = false := hRnV.isInput_eq.trans (decide_eq_false (hrbM.2.symm ▸ hNI))
    have h2 : rn.isConstant = false := by rw [hRnV.isConstant_eq]; have := hNC rb hfrb; cases hcb : rb.constant <;> simp [hcb] at this ⊢
    simp [h1, h2]

/-- Precondition on `done` needed to execute `emitFunc al sf` at scope `r`. -/
def PreFuncInputsDone (ctx : SimCtx) (r : LoopRef) (env : Env) (done : DonePred) (f : Func) : Prop :=
  ∀ inp ∈ f.inputs, ∀ inBuf prod, ctx.spec.findBuffer? inp.buffer = some inBuf →
    IsInternalBuf ctx.spec inBuf → ctx.spec.findProducer? inBuf.sym = some prod → IsMutableRoot ctx inBuf.sym →
    ∃ r_anc inBox eIn, ctx.spec.loops.Ancestor r_anc r ∧
      ctx.spec.loops.Ancestor r_anc (ctx.ap.resolved.computeAt prod.id) ∧
      ctx.fp.rawBoundsAt r_anc inBuf.sym = some inBox ∧ evalPureBox ctx.opEnv.exprFns env inBox = .ok eIn ∧
      ∀ c : Coord, MathBuf.CoordInOptBox eIn c → done inBuf.sym c

/-- Postcondition on `done'` after executing `emitFunc al sf` at scope `r`. -/
structure FuncPostDone (ctx : SimCtx) (r : LoopRef) (live : LiveMap) (env : Env) (f : Func) (done done' : DonePred) : Prop where
  preserved : DonePreserved ctx r live done done'
  untouched : ∀ v c, (∀ o ∈ f.outputs, o.buffer ≠ v ∧
    (ctx.al.forest.findRoot v = ctx.al.forest.findRoot o.buffer →
      hasAnyFold ctx.fp (ctx.al.forest.findRoot o.buffer) = false ∨ ctx.al.isEliminatedProducer o.buffer = true)) →
    done v c → done' v c
  outputs_done : ∀ o ∈ f.outputs, IsMutableRoot ctx o.buffer →
    ∃ ob eob, ctx.fp.curBoundsAt r o.buffer = some ob ∧ evalPureBox ctx.opEnv.exprFns env ob = .ok eob ∧
      ∀ c : Coord, MathBuf.CoordInOptBox eob c → done' o.buffer c

theorem evalPureExpr_isTotalSanReplacement_int {fnEnv : PureExprEnv} {ρ : Env}
    {extSyms : List Var} {e : Expr} {rv : RuntimeVal}
    (hTot : isTotalSanReplacement extSyms e = true) (hEv : evalPureExpr fnEnv ρ e = .ok rv) :
    ∃ n : Int, rv = .int n := by
  unfold isTotalSanReplacement at hTot; split at hTot
  · rename_i s _; unfold evalPureExpr evalExpr at hEv; cases h : ρ.lookupBuf s <;> simp [h, Except.map] at hEv; exact ⟨_, hEv.symm⟩
  · rename_i s; unfold evalPureExpr evalExpr at hEv; cases h : ρ.lookupBuf s <;> simp [h, Except.map] at hEv <;> exact ⟨_, hEv.symm⟩
  · rename_i s; unfold evalPureExpr evalExpr at hEv; cases h : ρ.lookupBuf s <;> simp [h, Except.map] at hEv <;> exact ⟨_, hEv.symm⟩
  · cases hTot

section BuildSpecEnvHelpers
private theorem foldlM_lets_pres {fnEnv : PureExprEnv} {v : Var} :
    ∀ (ls : List (Var × Expr)) {e0 e1 : Env}, (∀ p ∈ ls, p.1 ≠ v) →
      ls.foldlM (fun e (w, ex) => do let rv ← evalPureExpr fnEnv e ex; .ok (e.set w rv)) e0 = .ok e1 → e1 v = e0 v
  | [], _, _, _, h => by simp [List.foldlM_nil, pure, Except.pure] at h; subst h; rfl
  | p :: rest, e0, _, hne, h => by
    simp only [List.foldlM_cons] at h; split_ok h : evalPureExpr fnEnv e0 p.2 => rv, he
    rw [foldlM_lets_pres rest (fun q hq => hne q (.tail _ hq)) h, Env.set_ne _ _ (hne p (.head _)).symm]

private theorem foldl_zip_set_not_mem {α : Type} (f : α → RuntimeVal) (v : Var) :
    ∀ (vs : List Var) (xs : List α) (e : Env), v ∉ vs →
      ((vs.zip xs).foldl (fun e' (u, x) => e'.set u (f x)) e) v = e v
  | [], _, _, _ | _ :: _, [], _, _ => rfl
  | u :: ur, _ :: yr, e, hnv => by
    simp only [List.zip_cons_cons, List.foldl_cons]
    rw [foldl_zip_set_not_mem f v ur yr _ (fun h => hnv (.tail _ h)), Env.set_ne _ _ (fun h => hnv (by rw [h]; exact .head _))]

private theorem foldl_zip_set_getElem? {α : Type} (f : α → RuntimeVal) (v : Var) (x : α) :
    ∀ (vs : List Var) (xs : List α) (e : Env), vs.Nodup → xs.length = vs.length →
      ∀ (k : Nat), vs[k]? = some v → xs[k]? = some x →
        ((vs.zip xs).foldl (fun e' (u, y) => e'.set u (f y)) e) v = some (f x)
  | [], _, _, _, _, _, hk, _ => by simp at hk
  | _ :: _, [], _, _, hlen, _, _, _ => by simp at hlen
  | w :: wr, _ :: yr, _, hnd, _, 0, hk, hxk => by
    obtain ⟨hw, _⟩ := List.nodup_cons.mp hnd
    simp only [List.getElem?_cons_zero, Option.some.injEq] at hk hxk; subst hk hxk
    simp [List.zip_cons_cons, List.foldl_cons, foldl_zip_set_not_mem f w wr yr _ hw, Env.set_same]
  | _ :: wr, _ :: yr, _, hnd, hlen, k + 1, hk, hxk =>
    foldl_zip_set_getElem? f v x wr yr _ (List.nodup_cons.mp hnd).2 (by simpa using hlen) k hk hxk
end BuildSpecEnvHelpers

theorem buildSpecEnv_args_int {fnEnv : PureExprEnv} {spec : PipelineSpec} {sched : ResolvedSchedule}
    (hv : ResolvedValid spec sched) {argVals : List Int} {inBufs outBufs : List BufferVal} {ρ : Env}
    (hLenA : argVals.length = spec.args.length) (hRoot : buildSpecEnv fnEnv spec argVals inBufs outBufs = .ok ρ)
    {v : Var} (hvA : v ∈ spec.args) (hNotLet : v ∉ spec.lets.map Prod.fst) : ∃ val : Int, ρ v = some (.int val) := by
  unfold buildSpecEnv at hRoot
  have hExt := List.nodup_append.mp hv.ext_nodup; have hAI := List.nodup_append.mp hExt.1
  obtain ⟨k, hk, rfl⟩ := List.getElem_of_mem hvA
  refine ⟨argVals[k]'(hLenA ▸ hk), ?_⟩
  rw [foldlM_lets_pres spec.lets (fun p hp heq => hNotLet (List.mem_map.mpr ⟨p, hp, heq⟩)) hRoot,
    foldl_zip_set_not_mem .buf _ spec.outputs outBufs _ (fun hO => hExt.2.2 _ (List.mem_append_left _ hvA) _ hO rfl),
    foldl_zip_set_not_mem .buf _ spec.inputs inBufs _ (fun hI => hAI.2.2 _ hvA _ hI rfl)]
  exact foldl_zip_set_getElem? .int _ _ spec.args argVals Env.empty hAI.1 hLenA k
    (List.getElem?_eq_getElem hk) (List.getElem?_eq_getElem (hLenA ▸ hk))

theorem buildSpecEnv_lookupBuf_out {fnEnv : PureExprEnv} {spec : PipelineSpec} {sched : ResolvedSchedule}
    (hv : ResolvedValid spec sched) {argVals : List Int} {inBufs outBufs : List BufferVal} {ρ : Env}
    (hLenO : outBufs.length = spec.outputs.length) (hRoot : buildSpecEnv fnEnv spec argVals inBufs outBufs = .ok ρ)
    (j : Nat) (v : Var) (ob : BufferVal) (hvj : spec.outputs[j]? = some v) (hobj : outBufs[j]? = some ob) :
    ρ.lookupBuf v = some ob := by
  unfold buildSpecEnv at hRoot; unfold Env.lookupBuf
  have hNoLet : ∀ p ∈ spec.lets, p.1 ≠ v := fun p hp heq => by
    obtain ⟨b, hfb, _⟩ := hv.outputs_valid v (List.mem_of_getElem? hvj)
    have hbm := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
    exact (hv.buffers_disjoint_args_lets b hbm.1).2.1 (hbm.2 ▸ heq ▸ List.mem_map.mpr ⟨p, hp, rfl⟩)
  rw [foldlM_lets_pres spec.lets hNoLet hRoot,
    foldl_zip_set_getElem? .buf v ob spec.outputs outBufs _ (List.nodup_append.mp hv.ext_nodup).2.1 hLenO j hvj hobj]; rfl

/-! #### Stage 3b Alias-Tree Structural Helpers on `SimCtx` and `SimInv` -/

theorem SimCtx.not_elim_of_call (ctx : SimCtx) {f : Func} (hf : f ∈ ctx.spec.funcs)
    {opId : OpId} {scalars : List Expr} {attrs : CallAttrs} (hk : f.kind = .call opId scalars attrs)
    {o : FuncOutput} (ho : o ∈ f.outputs) : ctx.al.isEliminatedProducer o.buffer = false := by
  unfold AliasedPipeline.isEliminatedProducer AliasedPipeline.spec
  rw [ctx.ha.spec_eq, (findProducer?_some_iff ctx.ha.resolved_valid.all_out_bufs_nodup).mpr ⟨hf, o, ho, rfl⟩]
  simp [AliasedPipeline.isEliminatedCopyFunc, hk]

theorem SimCtx.isEliminatedProducer_of_fwd_unpadded (ctx : SimCtx) {child parent : Var} {tr : AliasTransform}
    (hEdge : ctx.al.forest.parentOf? child = some (parent, tr))
    (hFwd : tr.isForward = true) (hPadF : tr.isPadded = false) : ctx.al.isEliminatedProducer child = true := by
  obtain ⟨_, _, sf, _, o, _, _, hSfF, hOuts, hInpAt, ep⟩ :=
    (ctx.hal.edges_valid child parent tr ((parentOf?_eq_some_iff ctx.hal.parentOf_nodup).mp hEdge)).unpack
  have hSfP := ctx.ha.sanFuncs_props sf (List.mem_of_find?_eq_some hSfF)
  obtain ⟨_, hKind⟩ := ep.kind_copy
  have hMultiEq := ep.unpadded_isMulti hPadF; rw [ep.fwd_notMulti hFwd] at hMultiEq
  have hIdxLt := (List.getElem?_eq_some_iff.mp hInpAt).1; have hInLen := hSfP.inputs_len
  have hNotGt : ¬ (sf.inputs.length > 1) := fun h => by simp [decide_eq_true_eq.mpr h] at hMultiEq
  have hSfId : tr.copyFunc = sf.orig.id :=
    (beq_iff_eq.mp (List.find?_some (p := fun (x : SanitizedFunc) => x.orig.id == tr.copyFunc) hSfF)).symm
  have hProd : ctx.spec.findProducer? child = some sf.orig :=
    (findProducer?_some_iff ctx.ha.resolved_valid.all_out_bufs_nodup).mpr ⟨hSfP.orig_mem, o, by simp [hOuts], ep.fwd_out_buf hFwd⟩
  unfold AliasedPipeline.isEliminatedProducer AliasedPipeline.spec AliasedPipeline.isEliminatedCopyFunc AliasForest.isEliminatedEdge
  rw [ctx.ha.spec_eq, hProd]
  simp only [hKind, hPadF, show sf.orig.inputs.length = 1 by omega, List.range_one, List.all_cons, List.all_nil, Bool.and_true]
  exact List.any_eq_true.mpr ⟨(tr.copyFunc, tr.inputIdx), ep.unpadded_eliminated hPadF, by simp [hSfId, show tr.inputIdx = 0 by omega]⟩

theorem SimCtx.root_mutable_of_not_elim (ctx : SimCtx) {b : BufferExpr} (hInt : IsInternalBuf ctx.spec b)
    (hNotElim : ctx.al.isEliminatedProducer b.sym = false) :
    ctx.al.forest.findRoot b.sym ∉ ctx.spec.inputs ∧
    ∀ rb, ctx.spec.findBuffer? (ctx.al.forest.findRoot b.sym) = some rb → rb.constant.isNone = true := by
  cases hPar : ctx.al.forest.parentOf? b.sym with
  | none =>
    rw [findRoot_of_parentOf?_none hPar]
    refine ⟨hInt.notInput, fun rb hfb => ?_⟩
    cases Option.some.inj (hfb.symm.trans ((findBuffer?_eq_some_iff ctx.ha.resolved_valid.buf_syms_nodup).mpr ⟨hInt.mem, rfl⟩))
    exact hInt.notConst
  | some pr =>
    have hMem := (parentOf?_eq_some_iff ctx.hal.parentOf_nodup).mp hPar
    have hSameR : ctx.al.forest.findRoot b.sym = ctx.al.forest.findRoot pr.1 := (ctx.hal.acyclic b.sym pr.1 pr.2 hMem).2
    exact ctx.isMutableRoot_of_no_extNode fun rn hfn hExt => by
      have hEP := (ctx.hal.edges_valid b.sym pr.1 pr.2 hMem).extRootProps rn (hSameR ▸ hfn) hExt
      have hEl := ctx.isEliminatedProducer_of_fwd_unpadded hPar hEP.isForward hEP.unpadded
      simp [hNotElim] at hEl

theorem SimCtx.root_unfolded_of_aliased_not_elim (ctx : SimCtx) {b : BufferExpr} (hInt : IsInternalBuf ctx.spec b)
    {p : Var} {tr : AliasTransform} (hPar : ctx.al.forest.parentOf? b.sym = some (p, tr))
    (hNotElim : ctx.al.isEliminatedProducer b.sym = false) :
    hasAnyFold ctx.fp (ctx.al.forest.findRoot b.sym) = false := by
  obtain ⟨hNotIn, hNotConst⟩ := ctx.root_mutable_of_not_elim hInt hNotElim
  have hMem := (parentOf?_eq_some_iff ctx.hal.parentOf_nodup).mp hPar
  have hSameR : ctx.al.forest.findRoot b.sym = ctx.al.forest.findRoot p := (ctx.hal.acyclic b.sym p tr hMem).2
  obtain ⟨_, _, _, _, _, _, _, _, _, _, ep⟩ := (ctx.hal.edges_valid b.sym p tr hMem).unpack
  cases hF : hasAnyFold ctx.fp (ctx.al.forest.findRoot b.sym) with | false => rfl | true =>
  unfold hasAnyFold at hF
  cases hBF : ctx.fp.findBufFold? (ctx.al.forest.findRoot b.sym) with | none => simp [hBF] at hF | some bf =>
  simp only [hBF] at hF
  have hSymEq : bf.sym = ctx.al.forest.findRoot b.sym :=
    beq_iff_eq.mp (List.find?_some (p := fun (x : BufferFoldInfo) => x.sym == ctx.al.forest.findRoot b.sym) hBF)
  obtain ⟨rb, hrbM, hrbS⟩ := List.mem_map.mp (ctx.hf.bufFolds_map ▸ List.mem_map.mpr ⟨bf, List.mem_of_find?_eq_some hBF, hSymEq⟩)
  obtain ⟨rn, hfn, hRnV⟩ := ctx.ha.nodes_complete rb hrbM
  have hfrb : ctx.spec.findBuffer? (ctx.al.forest.findRoot b.sym) = some rb :=
    (findBuffer?_eq_some_iff ctx.ha.resolved_valid.buf_syms_nodup).mpr ⟨hrbM, hrbS⟩
  have hNI : rn.isInput = false := hRnV.isInput_eq.trans (decide_eq_false (hrbS.symm ▸ hNotIn))
  have hNC : rn.isConstant = false := by rw [hRnV.isConstant_eq]; have := hNotConst rb hfrb; cases h0 : rb.constant <;> simp [h0] at this ⊢
  have hFS : hasAnyFoldOrSlide ctx.fp (ctx.al.forest.findRoot p) = true := by rw [← hSameR]; unfold hasAnyFoldOrSlide; simp [hBF, hF]
  have hMutP := ep.mutRootProps rn (hSameR ▸ hrbS ▸ hfn) hNI hNC
  have hEl := ctx.isEliminatedProducer_of_fwd_unpadded hPar (hMutP.foldOrSlide_forward (.inl hFS)) (hMutP.foldOrSlide_unpadded (.inl hFS))
  simp [hNotElim] at hEl

theorem AliasedPipeline.effectiveDimFoldAt_root (al : AliasedPipeline) {v : Var} (d : Nat)
    (hNone : al.forest.parentOf? v = none) : al.effectiveDimFoldAt v d = al.folded.dimFoldAt v d := by
  unfold AliasedPipeline.effectiveDimFoldAt AliasedPipeline.effectiveDimFoldFuel; simp [hNone]

theorem dimFoldAt_none_of_hasAnyFold_false {fp : FoldedPipeline} {v : Var}
    (h : hasAnyFold fp v = false) (d : Nat) : fp.dimFoldAt v d = none := by
  unfold hasAnyFold at h; unfold FoldedPipeline.dimFoldAt
  cases hBF : fp.findBufFold? v with | none => rfl | some bf =>
  simp only [hBF, Option.bind_some] at h ⊢
  cases hG : bf.foldFactors[d]? with | none => rfl | some x =>
  cases x with | none => rfl | some fi =>
  have : bf.foldFactors.any Option.isSome = true := List.any_eq_true.mpr ⟨some fi, List.mem_of_getElem? hG, rfl⟩
  simp [this] at h

theorem AliasedPipeline.effectiveDimFoldAt_none_of_unfolded {spec : PipelineSpec} {al : AliasedPipeline}
    (hal : AliasedValid spec al) {v : Var} (d : Nat)
    (hUnf : hasAnyFold al.folded (al.forest.findRoot v) = false) : al.effectiveDimFoldAt v d = none := by
  suffices ∀ (fuel : Nat) (u : Var) (k : Nat),
      hasAnyFold al.folded (al.forest.findRoot u) = false → al.effectiveDimFoldFuel fuel u k = none from
    this (al.forest.parentOf.length + 1) v d hUnf
  intro fuel; induction fuel with
  | zero => intros; rfl
  | succ _ ih =>
    intro u k hU; unfold AliasedPipeline.effectiveDimFoldFuel
    cases hP : al.forest.parentOf? u with
    | none => exact dimFoldAt_none_of_hasAnyFold_false (findRoot_of_parentOf?_none hP ▸ hU) k
    | some pr =>
      have hSame := (hal.acyclic u pr.1 pr.2 ((parentOf?_eq_some_iff hal.parentOf_nodup).mp hP)).2
      dsimp only; split
      · cases pr.2.permutation[k]? with | none => rfl | some pd? => cases pd? with | none => rfl | some pd => exact ih pr.1 pd (hSame ▸ hU)
      · rfl

theorem SimInv.internal_root_disj_ext {ctx : SimCtx} {id : AllocId} (hGe : ctx.st₀.heap.allocs.length ≤ id.id) :
    (∀ ib ∈ ctx.inBufs, ib.backing ≠ .alloc id) ∧ (∀ ob ∈ ctx.outBufs, ob.backing ≠ .alloc id) := by
  have hNL : ctx.st₀.heap.isLive id ≠ true := by
    unfold Heap.isLive Heap.get?; cases hg : ctx.st₀.heap.allocs[id.id]? with
    | none => simp | some _ => have := (List.getElem?_eq_some_iff.mp hg).1; omega
  exact ⟨fun ib hib hbk => hNL (ctx.inBuf_isLive₀ ib hib id hbk), fun ob hob hbk => hNL (ctx.outBuf_isLive₀ ob hob id hbk)⟩

section InjHelpers
variable {ctx : SimCtx} {r : LoopRef} {env : Env} {live : LiveMap} {done : DonePred} {st : RuntimeState}
  {b : BufferExpr} {info : LiveBufInfo}

private theorem LiveRootValid.as_internal (hRoot : LiveRootValid ctx live env st b info)
    (hfb : ctx.spec.findBuffer? b.sym = some b) (hInt : IsInternalBuf ctx.spec b) (hEq : b.sym = info.rootSym) :
    ∃ id, LiveRootInternal ctx live env st b info b info id := by
  cases hRoot with
  | internal rb _ id hIR =>
    have hfr := hIR.findBuffer; rw [← hEq, hfb, Option.some.injEq] at hfr; subst rb
    cases hIR.self_rInfo_eq hEq; exact ⟨id, hIR⟩
  | extOut _ _ h => exact absurd (List.mem_of_getElem? (hEq ▸ h.output_at)) hInt.notOutput
  | extIn _ _ h => exact absurd (List.mem_of_getElem? (hEq ▸ h.input_at)) hInt.notInput
  | constBuf rb _ h =>
    have hfr := h.findBuffer; rw [← hEq, hfb, Option.some.injEq] at hfr; subst rb; have := hInt.notConst; simp [h.constant_eq] at this

private theorem allocDims_nonBroadcast {rb : BufferExpr} {rInfo : LiveBufInfo} {id : AllocId}
    (hIR : LiveRootInternal ctx live env st b info rb rInfo id) : ∀ da ∈ info.allocDims, da.stride ≠ 0 := fun da hda => by
  obtain ⟨d, hd, rfl⟩ := List.getElem_of_mem hda; rw [(hIR.allocDims_props d _ (List.getElem?_eq_getElem hd)).1]; omega

private theorem dimFoldAt_some_getElem? {fp : FoldedPipeline} {v : Var} {bf : BufferFoldInfo} {d : Nat} {fi : DimFoldInfo}
    (hFind : fp.findBufFold? v = some bf) (hDF : fp.dimFoldAt v d = some fi) : bf.foldFactors[d]? = some (some fi) := by
  unfold FoldedPipeline.dimFoldAt at hDF; rw [hFind] at hDF; simp only [Option.bind_some] at hDF
  cases h0 : bf.foldFactors[d]? with | none => simp [h0] at hDF | some x => cases x <;> simp_all

private theorem injectiveStorage_of_toRoot {buf : BufferVal} (hMut : MutableBufValid ctx r env b info)
    (hRank : buf.rank = b.dims.length) (hRootInj : InjectiveStorage info.rootBuf info.allocDims)
    (hMap : ∀ c, buf.ContainsCoord c →
      info.rootBuf.ContainsCoord (info.toRoot c) ∧ buf.toAllocCoord c = info.rootBuf.toAllocCoord (info.toRoot c)) :
    InjectiveStorage buf info.allocDims := by
  intro c₁ c₂ hc₁ hc₂ hFold d hd
  obtain ⟨hcR1, hM1⟩ := hMap c₁ hc₁; obtain ⟨hcR2, hM2⟩ := hMap c₂ hc₂
  have hEqR := hRootInj _ _ hcR1 hcR2 (by rwa [hM1, hM2] at hFold)
  refine hMut.toRoot_inj c₁ c₂ (List.ext_getElem (by rw [hMut.toRoot_len, hMut.toRoot_len]) fun i hi1 hi2 => ?_) d (hRank ▸ hd)
  simpa [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hi1, List.getElem?_eq_getElem hi2] using hEqR i (hMut.toRoot_len c₁ ▸ hi1)

private theorem SimInv.live_internal (hInv : SimInv ctx r env live done st)
    (hfb : ctx.spec.findBuffer? b.sym = some b) (hLv : live b.sym = some info) :
    IsInternalBuf ctx.spec b ∧ ctx.spec.loops.Ancestor (ctx.ap.resolved.storeAt b.sym) r := by
  obtain ⟨b', hfb', hInt, hAnc⟩ := hInv.hLiveSound b.sym info hLv
  rw [hfb, Option.some.injEq] at hfb'; subst b'; exact ⟨hInt, hAnc⟩
end InjHelpers

section SimInvCore
variable {ctx : SimCtx} {r : LoopRef} {env : Env} {live : LiveMap} {done : DonePred} {st : RuntimeState}

theorem SimInv.extOutValid (hInv : SimInv ctx r env live done st) {j : Nat} {v : Var} {ob0 curOb : BufferVal}
    (hj : ctx.spec.outputs[j]? = some v) (hob0 : ctx.outBufs[j]? = some ob0) (hLk : env.lookupBuf v = some curOb) :
    ExtOutValid ctx r env done st v ob0 curOb := by
  obtain ⟨curOb', hEO⟩ := hInv.hExtOut j v ob0 hj hob0; cases Option.some.inj (hEO.env_lookup.symm.trans hLk); exact hEO

theorem SimInv.foldIntEnv (hInv : SimInv ctx r env live done st) : FoldIntEnv ctx.fp r env := by
  have hv := ctx.ha.resolved_valid; have hSpec := ctx.ha.spec_eq
  have hBase := hv.baseVarId_eq; have hNext := hv.nextVarId_eq; have hSanInit := ctx.ha.san_init; have hSanLe := ctx.ha.san_wf.init_le
  refine ⟨fun v hvA hNotLet => ?_, fun p hp => ?_, fun a ha1 haAnc => (hInv.hAncLV a ha1 (hSpec ▸ haAnc)).1,
    fun a sfi mv ha1 haAnc hFind hOmv => let ⟨lbLo, _, _, hBind⟩ := (hInv.hAncLV a ha1 (hSpec ▸ haAnc)).2.2 sfi hFind; ⟨lbLo, hBind mv hOmv⟩⟩
  · have hvA' : v ∈ ctx.spec.args := hSpec ▸ hvA
    obtain ⟨val, hRootV⟩ := buildSpecEnv_args_int hv ctx.argVals_len ctx.hRootEnv hvA' (hSpec ▸ hNotLet)
    have hLt := mem_args_le_specMaxVarId hvA'
    have hNotBuf : v ∉ ctx.spec.buffers.map (·.sym) := fun hm => let ⟨b, hb, hEq⟩ := List.mem_map.mp hm; (hv.buffers_disjoint_args_lets b hb).1 (hEq ▸ hvA')
    have hOk0 : OkVarAtScope ctx.spec ctx.ap.resolved ctx.ap.sanitizer 0 v := ⟨by unfold LoopNest.size at hNext; omega, hNotBuf, .inl (by omega)⟩
    have hSanEq := ctx.hSan.2.2.2.1 v (by dsimp only [SimCtx.ap, SimCtx.fp, AliasedPipeline.ap] at *; unfold LoopNest.size at hNext; omega) (by simp)
    exact ⟨val, by rw [hInv.hAg0 v hOk0, hSanEq, hRootV]⟩
  · obtain ⟨rv, _, hSanP, hEvP⟩ := ctx.hSan.2.2.2.2 p hp
    obtain ⟨n, rfl⟩ := evalPureExpr_isTotalSanReplacement_int (ctx.ha.san_total p hp) hEvP
    have hBnd := ctx.ha.san_wf.repl_bounds p hp
    have hNotBuf : p.1 ∉ ctx.spec.buffers.map (·.sym) := fun hm => by
      obtain ⟨b, hb, hEq⟩ := List.mem_map.mp hm; have := (mem_buffers_sym_lt_nextVarId hv hb).2; rw [hEq] at this; omega
    exact ⟨n, by rw [hInv.hAg0 p.1 (okVarAtScope_of_sanitized ctx.ha.san_wf hSanInit hBnd.2.1 hNotBuf (.inr ⟨p.2, hp⟩)), hSanP]⟩

theorem SimInv.live_alloc_isLive (hInv : SimInv ctx r env live done st) {b : BufferExpr} {info : LiveBufInfo}
    (hfb : ctx.spec.findBuffer? b.sym = some b) (hLv : live b.sym = some info)
    {id : AllocId} (hBk : info.rootBacking = .alloc id) : st.heap.isLive id = true := by
  cases (hInv.hLiveProps b info hfb hLv).hRoot with
  | internal _ _ id' hIR =>
    have hRB := hIR.rootBacking_eq; rw [hBk, BufBacking.alloc.injEq] at hRB; subst id'
    obtain ⟨_, hg, hal, _⟩ := hIR.alloc_alive; simp [Heap.isLive, hg, hal]
  | extOut _ _ hOR => exact ctx.outBuf_isLive hInv.hFrame (List.mem_of_getElem? hOR.outBuf_at) (hOR.rootBacking_eq.symm.trans hBk)
  | extIn _ _ hInR => exact ctx.inBuf_isLive hInv.hFrame (List.mem_of_getElem? hInR.inBuf_at) (hInR.rootBacking_eq.symm.trans hBk)
  | constBuf _ _ hCR => have := hCR.rootBacking_eq; rw [hBk] at this; cases this

theorem SimInv.alloc_disj_of_root_ne (hInv : SimInv ctx r env live done st)
    {v₁ v₂ : Var} {bk₁ bk₂ : BufBacking} {id : AllocId}
    (hNe : ctx.al.forest.findRoot v₁ ≠ ctx.al.forest.findRoot v₂)
    (hNotBothIn : ctx.al.forest.findRoot v₁ ∉ ctx.spec.inputs ∨ ctx.al.forest.findRoot v₂ ∉ ctx.spec.inputs)
    (hCls₁ :
      (∃ (i : Nat) (ib : BufferVal), ctx.spec.inputs[i]? = some v₁ ∧ ctx.inBufs[i]? = some ib ∧ bk₁ = ib.backing) ∨
      (∃ (j : Nat) (ob0 : BufferVal), ctx.spec.outputs[j]? = some v₁ ∧ ctx.outBufs[j]? = some ob0 ∧ bk₁ = ob0.backing) ∨
      (∃ b₁ info₁, ctx.spec.findBuffer? v₁ = some b₁ ∧ live b₁.sym = some info₁ ∧ bk₁ = info₁.rootBacking))
    (hCls₂ :
      (∃ (i : Nat) (ib : BufferVal), ctx.spec.inputs[i]? = some v₂ ∧ ctx.inBufs[i]? = some ib ∧ bk₂ = ib.backing) ∨
      (∃ (j : Nat) (ob0 : BufferVal), ctx.spec.outputs[j]? = some v₂ ∧ ctx.outBufs[j]? = some ob0 ∧ bk₂ = ob0.backing) ∨
      (∃ b₂ info₂, ctx.spec.findBuffer? v₂ = some b₂ ∧ live b₂.sym = some info₂ ∧ bk₂ = info₂.rootBacking))
    (h1 : bk₁ = .alloc id) (h2 : bk₂ = .alloc id) : False := by
  have hv := ctx.ha.resolved_valid
  have hToRoot : ∀ {v : Var} {bk : BufBacking},
      ((∃ (i : Nat) (ib : BufferVal), ctx.spec.inputs[i]? = some v ∧ ctx.inBufs[i]? = some ib ∧ bk = ib.backing) ∨
       (∃ (j : Nat) (ob0 : BufferVal), ctx.spec.outputs[j]? = some v ∧ ctx.outBufs[j]? = some ob0 ∧ bk = ob0.backing) ∨
       (∃ b info, ctx.spec.findBuffer? v = some b ∧ live b.sym = some info ∧ bk = info.rootBacking)) → bk = .alloc id →
      (∃ (i : Nat) (ib : BufferVal), ctx.spec.inputs[i]? = some (ctx.al.forest.findRoot v) ∧ ctx.inBufs[i]? = some ib ∧ ib.backing = .alloc id) ∨
      (∃ (j : Nat) (ob0 : BufferVal), ctx.spec.outputs[j]? = some (ctx.al.forest.findRoot v) ∧ ctx.outBufs[j]? = some ob0 ∧ ob0.backing = .alloc id) ∨
      (∃ b info, ctx.spec.findBuffer? v = some b ∧ live b.sym = some info ∧ info.rootBacking = .alloc id ∧ ctx.st₀.heap.allocs.length ≤ id.id) := by
    rintro v bk (⟨i, ib, hvi, hib, rfl⟩ | ⟨j, ob0, hvj, hob0, rfl⟩ | ⟨b, info, hfb, hLv, rfl⟩) hBk
    · exact .inl ⟨i, ib, by rw [findRoot_of_parentOf?_none (ctx.parentOf?_none_of_ext (.inl (List.mem_of_getElem? hvi)))]; exact hvi, hib, hBk⟩
    · exact .inr (.inl ⟨j, ob0, by rw [findRoot_of_parentOf?_none (ctx.parentOf?_none_of_ext (.inr (List.mem_of_getElem? hvj)))]; exact hvj, hob0, hBk⟩)
    · have hbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb; have hLP := hInv.hLiveProps b info (hbM.2 ▸ hfb) hLv
      cases hLP.hRoot with
      | internal _ _ id' hIR =>
        have hRB := hIR.rootBacking_eq; rw [hBk, BufBacking.alloc.injEq] at hRB; subst id'
        exact .inr (.inr ⟨b, info, hfb, hLv, hBk, hIR.id_ge⟩)
      | extOut j ob0 hOR => exact .inr (.inl ⟨j, ob0, hbM.2 ▸ hLP.hRootSym ▸ hOR.output_at, hOR.outBuf_at, hOR.rootBacking_eq.symm.trans hBk⟩)
      | extIn i ib hInR => exact .inl ⟨i, ib, hbM.2 ▸ hLP.hRootSym ▸ hInR.input_at, hInR.inBuf_at, hInR.rootBacking_eq.symm.trans hBk⟩
      | constBuf _ _ hCR => have := hCR.rootBacking_eq; rw [hBk] at this; cases this
  rcases hToRoot hCls₁ h1 with ⟨_, ib₁, hi₁, hib₁, hBk₁⟩ | ⟨j₁, ob₁, hj₁, hob₁, hBk₁⟩ | ⟨b₁, info₁, hfb₁, hLv₁, hBk₁, hGe₁⟩ <;>
  rcases hToRoot hCls₂ h2 with ⟨_, ib₂, hi₂, hib₂, hBk₂⟩ | ⟨j₂, ob₂, hj₂, hob₂, hBk₂⟩ | ⟨b₂, info₂, hfb₂, hLv₂, hBk₂, hGe₂⟩
  · exact hNotBothIn.elim (· (List.mem_of_getElem? hi₁)) (· (List.mem_of_getElem? hi₂))
  · exact ctx.inOut_disjoint ib₁ (List.mem_of_getElem? hib₁) ob₂ (List.mem_of_getElem? hob₂) id hBk₁ hBk₂
  · exact (SimInv.internal_root_disj_ext hGe₂).1 ib₁ (List.mem_of_getElem? hib₁) hBk₁
  · exact ctx.inOut_disjoint ib₂ (List.mem_of_getElem? hib₂) ob₁ (List.mem_of_getElem? hob₁) id hBk₂ hBk₁
  · exact ctx.outOut_disjoint j₁ j₂ ob₁ ob₂ id (fun h => hNe (by rw [h] at hj₁; exact Option.some.inj (hj₁.symm.trans hj₂))) hob₁ hob₂ hBk₁ hBk₂
  · exact (SimInv.internal_root_disj_ext hGe₂).2 ob₁ (List.mem_of_getElem? hob₁) hBk₁
  · exact (SimInv.internal_root_disj_ext hGe₁).1 ib₂ (List.mem_of_getElem? hib₂) hBk₂
  · exact (SimInv.internal_root_disj_ext hGe₁).2 ob₂ (List.mem_of_getElem? hob₂) hBk₂
  · have h1M := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb₁; have h2M := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb₂
    exact hInv.hLiveDisj b₁.sym b₂.sym info₁ info₂ (h1M.2 ▸ h2M.2 ▸ hNe) (h1M.2 ▸ h2M.2 ▸ hNotBothIn) hLv₁ hLv₂ id hBk₁ hBk₂

theorem SimInv.rootBuf_inj_of_storeAt_folds (hInv : SimInv ctx r env live done st)
    {b : BufferExpr} {info : LiveBufInfo} (hfb : ctx.spec.findBuffer? b.sym = some b) (hLv : live b.sym = some info)
    (hNotIn : info.rootSym ∉ ctx.spec.inputs)
    (hNotConst : ∀ rb, ctx.spec.findBuffer? info.rootSym = some rb → rb.constant.isNone = true)
    (hStoreFolds : ∀ d fi, ctx.fp.dimFoldAt info.rootSym d = some fi → fi.loopRef = ctx.ap.resolved.storeAt info.rootSym) :
    InjectiveStorage info.rootBuf info.allocDims := by
  have hv := ctx.ha.resolved_valid; have hSpec := ctx.ha.spec_eq; have hLP := hInv.hLiveProps b info hfb hLv
  cases hLP.hRoot with
  | internal rb rInfo _ hIR =>
    rw [hIR.rootBuf_eq]
    have hfrb := hIR.findBuffer; have hIntR := hIR.isInternal; have hrbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfrb
    have hLPR := hInv.hLiveProps rb rInfo (hrbM.2 ▸ hfrb) (hrbM.2.symm ▸ hIR.live_root)
    obtain ⟨_, _, _, hStAncR⟩ := hInv.hLiveSound rb.sym rInfo (hrbM.2.symm ▸ hIR.live_root)
    refine injectiveStorage_folded_of_extent_le (hCM := hIR.sharedBuf_rank ▸ hIR.sharedBuf_coordMap)
      (hLen := by unfold BufferVal.rank; rw [hIR.sharedBuf_dims]) (hNbA := allocDims_nonBroadcast hIR)
      (hNbB := hIR.sharedBuf_nonBroadcast) fun d dv da hdv hda hFPos => ?_
    rw [hIR.sharedBuf_dims] at hdv; cases Option.some.inj (hdv.symm.trans hda)
    have hFldEq := (hIR.allocDims_props d dv hdv).2
    cases hDF : ctx.fp.dimFoldAt rb.sym d with
    | none => rw [hFldEq, hDF] at hFPos; simp [DimVal.unfolded] at hFPos
    | some fi =>
      obtain ⟨bf, hFindBf, hBfV⟩ := ctx.hf.bufFolds_valid rb hrbM.1; have hGetFi := dimFoldAt_some_getElem? hFindBf hDF
      have hNotGrown : rb.sym ∉ ctx.al.forest.wasGrown := fun hm => by
        obtain ⟨_, _, _, gv⟩ := ctx.hal.grown_valid rb.sym hm; have hNF := gv.noFoldOrSlide
        unfold hasAnyFoldOrSlide at hNF; simp [hFindBf] at hNF; have := hNF.1 (some fi) (List.mem_of_getElem? hGetFi); simp at this
      have hSelfR : rb.sym = rInfo.rootSym := by rw [hLPR.hRootSym, hrbM.2, findRoot_of_parentOf?_none (hLP.hRootSym ▸ ctx.hal.root_unaliased b.sym)]
      have hShEqFull := (hLPR.hRoot.as_internal (hrbM.2 ▸ hfrb) hIntR hSelfR).choose_spec.self_notGrown hSelfR hNotGrown
      obtain ⟨allocBox, eAllocBox, hAllocB, hEvAlloc, _, hDimBnd⟩ :=
        (hLPR.hMutable (hSelfR ▸ hrbM.2 ▸ hNotIn) (hSelfR ▸ hrbM.2 ▸ hNotConst)).allocBox_ok
      obtain ⟨allocBox', _, hAllocB', _, hLenAllocB, _, _, _, hBndAlloc⟩ :=
        ctx.hf.bounds_complete (ctx.ap.resolved.storeAt rb.sym) (LoopNest.Ancestor_lt_size hv.tree_wf hInv.hr hStAncR) rb hrbM.1
      rw [hAllocB, Option.some.injEq] at hAllocB'; subst allocBox'
      have hFiSt : fi.loopRef = ctx.ap.resolved.storeAt rb.sym := hrbM.2 ▸ hStoreFolds d fi (hrbM.2 ▸ hDF)
      have hFV := hBfV.dimFold d fi hGetFi
      have hdLt : d < allocBox.length := by have := (List.getElem?_eq_some_iff.mp hdv).1; have : info.allocDims.length = rb.dims.length := hIR.sharedBuf_dims ▸ hIR.sharedBuf_rank; omega
      obtain ⟨⟨lo?, hi?⟩, hGetE, hEvD⟩ := (evalPureBox_getElem?_ok hEvAlloc).2 d allocBox[d] (List.getElem?_eq_getElem hdLt)
      have hIvB := List.all_eq_true.mp (hBndAlloc hIntR.notInput).1 allocBox[d] (List.getElem_mem hdLt)
      simp only [isBoundedInterval, Bool.and_eq_true, Option.isSome_iff_exists] at hIvB
      rcases hIvB with ⟨⟨_, hL⟩, ⟨_, hH⟩⟩; obtain ⟨hLo, hHi⟩ := (evalPureInterval_iff ..).mp hEvD; rw [hL] at hLo; rw [hH] at hHi
      cases lo? with | none => simp [OptEndpointEval] at hLo | some lo =>
      cases hi? with | none => simp [OptEndpointEval] at hHi | some hi =>
      have hExtLe := hFV.extent_le allocBox (hFiSt.symm ▸ hAllocB) ctx.opEnv.exprFns env eAllocBox
        (foldIntEnv_of_anc hSpec (hFiSt.symm ▸ hStAncR) hInv.foldIntEnv)
        (fun sa h1 hSa => let ⟨stp, hEvS, _⟩ := (hInv.hAncLV fi.loopRef h1 (hFiSt.symm ▸ hStAncR)).2.1 sa hSa; ⟨stp, hEvS⟩) hEvAlloc lo hi hGetE
      obtain ⟨hMinLe, hMaxLe⟩ := hDimBnd d dv (some lo) (some hi) (by rw [← hShEqFull, hIR.sharedBuf_dims]; exact hdv) hGetE
      have := hMinLe lo rfl; have := hMaxLe hi rfl; have := hFV.factor_pos
      rw [hFldEq, hDF]; simp only [Option.map_some, Option.getD_some]; unfold DimVal.extent; split <;> omega
  | extOut _ ob0 hOR =>
    rw [hOR.rootBuf_eq]; intro c₁ c₂ hc₁ hc₂ hFold
    have hObMem := List.mem_of_getElem? hOR.outBuf_at
    have hNE0 : ob0.isEmpty = false := by cases hE : ob0.isEmpty with | false => rfl | true => exact False.elim ((isEmpty_iff_no_coord (ctx.outBuf_nonBroadcast ob0 hObMem)).mp hE c₁ hc₁)
    obtain ⟨id0, hId0⟩ := ctx.outBuf_hasAlloc ob0 hObMem hNE0; have hL0 := ctx.outBuf_isLive₀ ob0 hObMem id0 hId0
    cases hg0 : ctx.st₀.heap.get? id0 with
    | none => simp [Heap.isLive, hg0] at hL0
    | some a0 => exact ctx.outBuf_injective ob0 hObMem id0 a0 hId0 hg0 c₁ c₂ hc₁ hc₂ (hOR.allocDims_eq id0 a0 hId0 hg0 ▸ hFold)
  | extIn _ _ hInR => exact absurd (List.mem_of_getElem? hInR.input_at) hNotIn
  | constBuf rb _ hCR => have := hNotConst rb hCR.findBuffer; simp [hCR.constant_eq] at this

private theorem SimInv.curBuf_inj_of_root (hInv : SimInv ctx r env live done st)
    {b : BufferExpr} {info : LiveBufInfo} (hfb : ctx.spec.findBuffer? b.sym = some b) (hLv : live b.sym = some info)
    (hNI : info.rootSym ∉ ctx.spec.inputs) (hNC : ∀ rb, ctx.spec.findBuffer? info.rootSym = some rb → rb.constant.isNone = true)
    (hIsRoot : b.sym = info.rootSym) (hAnc : ∀ d fi, ctx.fp.dimFoldAt b.sym d = some fi → ctx.spec.loops.Ancestor fi.loopRef r) :
    InjectiveStorage info.curBuf info.allocDims := by
  have hLP := hInv.hLiveProps b info hfb hLv; have hMut := hLP.hMutable hNI hNC
  obtain ⟨_, hIR⟩ := hLP.hRoot.as_internal hfb (hInv.live_internal hfb hLv).1 hIsRoot
  have hAllocLen : info.allocDims.length = b.dims.length := hIR.sharedBuf_dims ▸ hIR.sharedBuf_rank
  refine injectiveStorage_folded_of_extent_le (hCM := hMut.cur_rank ▸ (hMut.self_root hIsRoot).2.1)
    (hLen := hMut.cur_rank.trans hAllocLen.symm) (hNbA := allocDims_nonBroadcast hIR) (hNbB := hMut.cur_nonBroadcast)
    fun d dv da hdv hda hFPos => ?_
  have hFld := (hIR.allocDims_props d da hda).2
  cases hDF : ctx.fp.dimFoldAt b.sym d with
  | none => rw [hFld, hDF] at hFPos; simp [DimVal.unfolded] at hFPos
  | some fi => rw [hFld, hDF]; exact hMut.cur_extent_le_fold d dv fi hdv hDF (hAnc d fi hDF)

private theorem SimInv.curBuf_inj_of_unfolded (hInv : SimInv ctx r env live done st)
    {b : BufferExpr} {info : LiveBufInfo} (hfb : ctx.spec.findBuffer? b.sym = some b) (hLv : live b.sym = some info)
    (hNI : info.rootSym ∉ ctx.spec.inputs) (hNC : ∀ rb, ctx.spec.findBuffer? info.rootSym = some rb → rb.constant.isNone = true)
    (hUnf : hasAnyFold ctx.fp info.rootSym = false) : InjectiveStorage info.curBuf info.allocDims :=
  let hLP := hInv.hLiveProps b info hfb hLv; let hMut := hLP.hMutable hNI hNC
  injectiveStorage_of_toRoot hMut hMut.cur_rank
    (hInv.rootBuf_inj_of_storeAt_folds hfb hLv hNI hNC fun d _ hDF => by rw [dimFoldAt_none_of_hasAnyFold_false hUnf d] at hDF; cases hDF)
    fun c hc => let ⟨_, hcF, hM1⟩ := hLP.hCurToFull c hc; let ⟨_, hcR, hM2⟩ := hLP.hFullToRoot c hcF; ⟨hcR, hM1.trans hM2⟩

theorem SimInv.live_curBuf_nsa_and_inj (hInv : SimInv ctx r env live done st)
    {b : BufferExpr} {info : LiveBufInfo} (hfb : ctx.spec.findBuffer? b.sym = some b) (hLv : live b.sym = some info)
    {prod : Func} (hProd : ctx.spec.findProducer? b.sym = some prod) (hComp : ctx.ap.resolved.computeAt prod.id = r)
    (hNotElim : ctx.al.isEliminatedProducer b.sym = false) :
    NonSelfAliased info.curBuf ∧ InjectiveStorage info.curBuf info.allocDims := by
  have hbM := (findBuffer?_eq_some_iff ctx.ha.resolved_valid.buf_syms_nodup).mp hfb
  obtain ⟨hInt, _⟩ := hInv.live_internal hfb hLv; have hLP := hInv.hLiveProps b info hfb hLv
  obtain ⟨hRootNotIn, hRootNotConst⟩ := ctx.root_mutable_of_not_elim hInt hNotElim
  rw [← hLP.hRootSym] at hRootNotIn hRootNotConst; have hMut := hLP.hMutable hRootNotIn hRootNotConst
  by_cases hIsRoot : b.sym = info.rootSym
  · obtain ⟨bf, hFindBf, hBfV⟩ := ctx.hf.bufFolds_valid b hbM.1
    have hAnc : ∀ d fi, ctx.fp.dimFoldAt b.sym d = some fi → ctx.spec.loops.Ancestor fi.loopRef r :=
      fun d fi hDF => hComp ▸ (hBfV.dimFold d fi (dimFoldAt_some_getElem? hFindBf hDF)).anc_computeAt prod hProd
    refine ⟨nonSelfAliased_of_fold_ge_extent fun d dv hdv => .inr ?_,
      hInv.curBuf_inj_of_root hfb hLv hRootNotIn hRootNotConst hIsRoot hAnc⟩
    have hFldEq := hMut.cur_foldFactor (hIsRoot ▸ hInt.notOutput) d dv hdv
    rw [ctx.al.effectiveDimFoldAt_root d (hIsRoot ▸ hLP.hRootSym ▸ ctx.hal.root_unaliased b.sym)] at hFldEq
    cases hDF : ctx.fp.dimFoldAt b.sym d with
    | none => left; rw [hFldEq, hDF]; decide
    | some fi => right; rw [hFldEq, hDF]; exact hMut.cur_extent_le_fold d dv fi hdv hDF (hAnc d fi hDF)
  · cases hP : ctx.al.forest.parentOf? b.sym with
    | none => exact absurd (hLP.hRootSym.trans (findRoot_of_parentOf?_none hP)).symm hIsRoot
    | some pr =>
      have hUnf : hasAnyFold ctx.fp info.rootSym = false := hLP.hRootSym ▸ ctx.root_unfolded_of_aliased_not_elim hInt hP hNotElim
      refine ⟨?_, hInv.curBuf_inj_of_unfolded hfb hLv hRootNotIn hRootNotConst hUnf⟩
      by_cases hOutR : ctx.al.forest.findRoot b.sym ∈ ctx.spec.outputs
      · exact (hMut.extOut_nsa hOutR).2
      · refine nonSelfAliased_of_fold_ge_extent fun d dv hdv => .inr (.inl ?_)
        rw [hMut.cur_foldFactor (hLP.hRootSym ▸ hOutR) d dv hdv,
          ctx.al.effectiveDimFoldAt_none_of_unfolded ctx.hal d (hLP.hRootSym ▸ hUnf)]; decide

theorem SimInv.live_curBuf_inj_of_escapes (_hr1 : 1 ≤ r) (_hrLt : r < ctx.spec.loops.size)
    (hInv : SimInv ctx (ctx.spec.loops.parentOf r) env live done st)
    {b : BufferExpr} {info : LiveBufInfo} (hfb : ctx.spec.findBuffer? b.sym = some b) (hLv : live b.sym = some info)
    {prod : Func} (hProd : ctx.spec.findProducer? b.sym = some prod)
    (hAncRF : ctx.spec.loops.Ancestor r (ctx.ap.resolved.computeAt prod.id))
    {g : Func} (hg : g ∈ ctx.spec.funcs) (hCons : ∃ inp ∈ g.inputs, inp.buffer = b.sym)
    (hNotAncG : ¬ ctx.spec.loops.Ancestor r (ctx.ap.resolved.computeAt g.id))
    (hMut : IsMutableRoot ctx b.sym) (hUnfOrRoot : b.sym = info.rootSym ∨ hasAnyFold ctx.fp info.rootSym = false) :
    InjectiveStorage info.curBuf info.allocDims := by
  have hv := ctx.ha.resolved_valid; have hbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
  obtain ⟨_, hStAncPar⟩ := hInv.live_internal hfb hLv; have hLP := hInv.hLiveProps b info hfb hLv
  obtain ⟨hRootNotIn, hRootNotConst⟩ := hMut; rw [← hLP.hRootSym] at hRootNotIn hRootNotConst
  by_cases hIsRoot : b.sym = info.rootSym
  · obtain ⟨bf, hFindBf, hBfV⟩ := ctx.hf.bufFolds_valid b hbM.1
    have hCompPLt := (hv.func_scopes_valid prod ((findProducer?_some_iff hv.all_out_bufs_nodup).mp hProd).1).2.1
    refine hInv.curBuf_inj_of_root hfb hLv hRootNotIn hRootNotConst hIsRoot fun d fi hDF => ?_
    have hFV := hBfV.dimFold d fi (dimFoldAt_some_getElem? hFindBf hDF)
    by_cases hEqSt : fi.loopRef = ctx.ap.resolved.storeAt b.sym
    · exact hEqSt ▸ hStAncPar
    · have hAncP := hFV.anc_computeAt prod hProd; have hAncG := hFV.strict_consumers_in_loop hEqSt g hg hCons
      have hLeR : fi.loopRef ≤ r := by
        by_contra hgt; exact hNotAncG ((LoopNest.Ancestor_of_common_desc hv.tree_wf hCompPLt hAncRF hAncP (Nat.le_of_not_ge hgt)).trans hAncG)
      exact (LoopNest.Ancestor_parentOf_of_ne (fun hEq => hNotAncG (by rw [← hEq]; exact hAncG))
        (LoopNest.Ancestor_of_common_desc hv.tree_wf hCompPLt hAncP hAncRF hLeR)).2
  · exact hInv.curBuf_inj_of_unfolded hfb hLv hRootNotIn hRootNotConst (hUnfOrRoot.resolve_left hIsRoot)

theorem SimInv.live_fullBuf_inj_of_storeAt_folds (hInv : SimInv ctx r env live done st)
    {b : BufferExpr} {info : LiveBufInfo} (hfb : ctx.spec.findBuffer? b.sym = some b) (hLv : live b.sym = some info)
    (hNotIn : info.rootSym ∉ ctx.spec.inputs)
    (hNotConst : ∀ rb, ctx.spec.findBuffer? info.rootSym = some rb → rb.constant.isNone = true)
    (hStoreFolds : ∀ d fi, ctx.fp.dimFoldAt info.rootSym d = some fi → fi.loopRef = ctx.ap.resolved.storeAt info.rootSym) :
    InjectiveStorage info.fullBuf info.allocDims :=
  let hLP := hInv.hLiveProps b info hfb hLv; let hMut := hLP.hMutable hNotIn hNotConst
  injectiveStorage_of_toRoot hMut hMut.full_rank (hInv.rootBuf_inj_of_storeAt_folds hfb hLv hNotIn hNotConst hStoreFolds)
    fun c hc => let ⟨_, hcR, hM⟩ := hLP.hFullToRoot c hc; ⟨hcR, hM⟩
end SimInvCore

/-! #### Composable `LiveBufValid` & `SimInv` Frame Combinators -/

section FrameCombinators
variable {ctx : SimCtx} {r : LoopRef}

private theorem LiveRootValid.mapInternal {live live' : LiveMap} {env env' : Env}
    {st st' : RuntimeState} {b : BufferExpr} {info : LiveBufInfo} (h : LiveRootValid ctx live env st b info)
    (f : ∀ rb rInfo id, LiveRootInternal ctx live env st b info rb rInfo id →
      LiveRootInternal ctx live' env' st' b info rb rInfo id) : LiveRootValid ctx live' env' st' b info := by
  cases h with
  | internal rb rInfo id hIR => exact .internal rb rInfo id (f rb rInfo id hIR)
  | extOut j ob0 hOR => exact .extOut j ob0 hOR
  | extIn i ib hInR => exact .extIn i ib hInR
  | constBuf rb cb hCR => exact .constBuf rb cb hCR

theorem LiveBufValid.mapEnv {env env' : Env} {live : LiveMap} {done : DonePred} {st : RuntimeState}
    {b : BufferExpr} {info : LiveBufInfo}
    (hr : r < ctx.spec.loops.size) (hb : b ∈ ctx.spec.buffers)
    (hStAnc : ctx.spec.loops.Ancestor (ctx.ap.resolved.storeAt b.sym) r)
    (hLP : LiveBufValid ctx r env live done st b info)
    (hAgFold : ∀ w, OkVarAtFoldScope ctx.fp r w → env' w = env w)
    (hCur : env'.lookupBuf b.sym = some info.curBuf) (hFull : env'.lookupBuf (inputSymForUse ctx.ap b.sym) = some info.fullBuf)
    (hUnc : ∀ n u, ctx.ap.findNode? b.sym = some n → n.uncroppedSym = some u → env'.lookupBuf u = some info.fullBuf)
    (hSh : b.sym = info.rootSym → b.sym ∈ ctx.al.forest.wasGrown →
      ∀ shSym, ctx.al.forest.sharedSym? b.sym = some shSym → env'.lookupBuf shSym = some info.sharedBuf) :
    LiveBufValid ctx r env' live done st b info := by
  have hStLt := LoopNest.Ancestor_lt_size ctx.ha.resolved_valid.tree_wf hr hStAnc
  have hAgSt : ∀ w, OkVarAtFoldScope ctx.fp (ctx.ap.resolved.storeAt b.sym) w → env' w = env w :=
    fun w hw => hAgFold w (okVarAtFoldScope_mono ctx.ha.spec_eq hStAnc hw)
  exact
    { hLP with
      hRoot := hLP.hRoot.mapInternal fun _ _ _ hIR => { hIR with
        self_grown := fun hEq hWG => by
          obtain ⟨shSym, pBox, ePBox, hShSym, _, hPhys, hEvP, hPIff, hPDim⟩ := hIR.self_grown hEq hWG
          obtain ⟨_, pBox', _, gv⟩ := ctx.hal.grown_valid b.sym hWG
          cases Option.some.inj (hPhys.symm.trans gv.physBounds)
          exact ⟨shSym, pBox, ePBox, hShSym, hSh hEq hWG shSym hShSym, hPhys,
            (evalPureBox_agreeOn_foldScope ((findNode?_basic ctx.hf gv.findNode).storeAt_eq ▸ gv.boxSafe) hAgSt).trans hEvP, hPIff, hPDim⟩ }
      hEnvCur := hCur, hEnvFull := hFull, hEnvUnc := hUnc
      hMutable := fun hNI hNC => by
        have hMut := hLP.hMutable hNI hNC
        obtain ⟨allocBox, eAllocBox, hAlB, hEvAl, hAlIff, hAlDim⟩ := hMut.allocBox_ok
        obtain ⟨_, _, hAlB', _, _, _, hAlSafe, _, _⟩ := ctx.hf.bounds_complete (ctx.ap.resolved.storeAt b.sym) hStLt b hb
        cases Option.some.inj (hAlB.symm.trans hAlB')
        exact { hMut with allocBox_ok := ⟨allocBox, eAllocBox, hAlB, (evalPureBox_agreeOn_foldScope hAlSafe hAgSt).trans hEvAl, hAlIff, hAlDim⟩ }
      hCurDom := fun hEx hNI hNC => by
        obtain ⟨curBox, eCurBox, hCurB, hEv, hIff, hDim⟩ := hLP.hCurDom hEx hNI hNC
        obtain ⟨_, _, _, hCurB', _, _, _, hSafe, _⟩ := ctx.hf.bounds_complete r hr b hb
        cases Option.some.inj (hCurB.symm.trans hCurB')
        exact ⟨curBox, eCurBox, hCurB, (evalPureBox_agreeOn_foldScope hSafe hAgFold).trans hEv, hIff, hDim⟩ }

theorem LiveBufValid.withLiveExt {env : Env} {live live' : LiveMap} {done : DonePred} {st : RuntimeState}
    {b : BufferExpr} {info : LiveBufInfo} (hLP : LiveBufValid ctx r env live done st b info)
    (hRootLive : live' info.rootSym = live info.rootSym)
    (hParLive : ∀ p tr, ctx.al.forest.parentOf? b.sym = some (p, tr) → live' p = live p) :
    LiveBufValid ctx r env live' done st b info :=
  { hLP with
    hRoot := hLP.hRoot.mapInternal fun _ _ _ hIR => { hIR with live_root := hRootLive.trans hIR.live_root }
    hInRootOrig := fun rInfo hLvR' => hLP.hInRootOrig rInfo (hRootLive ▸ hLvR')
    hEdgeMap := fun p tr hPar => let hEM := hLP.hEdgeMap p tr hPar
      ⟨hEM.pNode_exists, hEM.offsets_eval, hEM.slice_eval, fun hPN hOff hSl =>
        (hEM.toRoot_eq hPN hOff hSl).elim (fun ⟨pInfo, hLvP, hEq⟩ => .inl ⟨pInfo, (hParLive p tr hPar).trans hLvP, hEq⟩)
          (fun ⟨hLvNone, hPR, hEq⟩ => .inr ⟨(hParLive p tr hPar).trans hLvNone, hPR, hEq⟩)⟩
    hTreeVal := fun mb mbRoot hmb hmbR => let hTV := hLP.hTreeVal mb mbRoot hmb hmbR
      { hTV with fwdPad := fun p tr hPar hFwd hPad => let ⟨rInfo, hLvR, hEq⟩ := hTV.fwdPad p tr hPar hFwd hPad; ⟨rInfo, hRootLive.trans hLvR, hEq⟩ } }

theorem LiveBufValid.withHeapUnchanged {env : Env} {live : LiveMap} {done done' : DonePred} {st st' : RuntimeState}
    {b : BufferExpr} {info : LiveBufInfo} (hLP : LiveBufValid ctx r env live done st b info)
    (hHeapLen : st.heap.allocs.length ≤ st'.heap.allocs.length)
    (hAllocPres : ∀ id a, info.rootBacking = .alloc id → ctx.st₀.heap.allocs.length ≤ id.id → st.heap.get? id = some a →
      ∃ a', st'.heap.get? id = some a' ∧ a'.alive = a.alive ∧ a'.dims = a.dims ∧ a'.elemSize = a.elemSize ∧ a'.storage = a.storage)
    (hReadEq : ∀ c, st'.heap.readBuf info.fullBuf c = st.heap.readBuf info.fullBuf c)
    (hDoneBack : ∀ c, info.fullBuf.ContainsCoord c → done' b.sym c → done b.sym c) :
    LiveBufValid ctx r env live done' st' b info :=
  { hLP with
    hRoot := hLP.hRoot.mapInternal fun _ _ id hIR =>
      let ⟨a, hg, hal, hd, he, hs⟩ := hIR.alloc_alive
      let ⟨a', hg', hal', hd', he', hs'⟩ := hAllocPres id a hIR.rootBacking_eq hIR.id_ge hg
      { hIR with id_lt := Nat.lt_of_lt_of_le hIR.id_lt hHeapLen
                 alloc_alive := ⟨a', hg', hal'.trans hal, hd'.trans hd, he'.trans he, hs'.trans hs⟩ }
    hTreeVal := fun mb mbRoot hmb hmbR => let hTV := hLP.hTreeVal mb mbRoot hmb hmbR
      { hTV with
        extRo_all := fun hNFP hExt hAll c => (hReadEq c).trans (hTV.extRo_all hNFP hExt hAll c)
        extRo_box0 := fun hNFP hExt b0 e0 hB0 hEv0 c hc => (hReadEq c).trans (hTV.extRo_box0 hNFP hExt b0 e0 hB0 hEv0 c hc) }
    hValDone := fun mb hmb => let hVD := hLP.hValDone mb hmb
      { unfolded_cell := fun hF hNI hNO hNC c hc => hReadEq c ▸ hVD.unfolded_cell hF hNI hNO hNC c hc
        done_cell := fun c hc hd' => hReadEq c ▸ hVD.done_cell c hc (hDoneBack c hc hd') } }

private theorem lookupBuf_inputSymForUse_eq {ap : AnalyzedPipeline} {env env' : Env} {v : Var}
    (hBuf : env'.lookupBuf v = env.lookupBuf v)
    (hUnc : ∀ n ∈ ap.nodes, ∀ u, n.uncroppedSym = some u → env'.lookupBuf u = env.lookupBuf u) :
    env'.lookupBuf (inputSymForUse ap v) = env.lookupBuf (inputSymForUse ap v) := by
  unfold inputSymForUse
  cases hfn : ap.findNode? v with | none => exact hBuf | some n =>
  dsimp only; split
  · cases hu : n.uncroppedSym with | none => exact hBuf | some u => exact hUnc n (List.mem_of_find?_eq_some hfn) u hu
  · exact hBuf

private theorem SimInv.transportCore {env env' : Env} {live live' : LiveMap} {done : DonePred} {st st' : RuntimeState}
    (hInv : SimInv ctx r env live done st)
    (hHeapLen' : ctx.st₀.heap.allocs.length ≤ st'.heap.allocs.length) (hFrame' : HeapFrame ctx.outBufs ctx.st₀.heap st'.heap)
    (hAgFold : ∀ w, OkVarAtFoldScope ctx.fp r w → env' w = env w) (hAgHoist : ∀ p ∈ ctx.ap.hoistedScalars, env' p.1 = env p.1)
    (hAgExtBuf : ∀ b ∈ ctx.spec.buffers, (b.sym ∈ ctx.spec.inputs ∨ b.sym ∈ ctx.spec.outputs ∨ b.constant.isSome = true) → env'.lookupBuf b.sym = env.lookupBuf b.sym)
    (hAgCl : ∀ k < ctx.spec.outputs.length, env'.lookupBuf ⟨ctx.al.nextVarId + 3 + k⟩ = env.lookupBuf ⟨ctx.al.nextVarId + 3 + k⟩)
    (hExtOutRead' : ∀ (j : Nat) (v : Var) (ob0 : BufferVal), ctx.spec.outputs[j]? = some v → ctx.outBufs[j]? = some ob0 →
      ∀ c, ob0.ContainsCoord c → st'.heap.readBuf ob0 c = st.heap.readBuf ob0 c)
    (hLiveSound' : ∀ v info, live' v = some info →
      ∃ b, ctx.spec.findBuffer? v = some b ∧ IsInternalBuf ctx.spec b ∧ ctx.spec.loops.Ancestor (ctx.ap.resolved.storeAt v) r)
    (hLiveProps' : ∀ b info, ctx.spec.findBuffer? b.sym = some b → live' b.sym = some info → LiveBufValid ctx r env' live' done st' b info)
    (hLiveDisj' : ∀ v₁ v₂ info₁ info₂, ctx.al.forest.findRoot v₁ ≠ ctx.al.forest.findRoot v₂ →
      (ctx.al.forest.findRoot v₁ ∉ ctx.spec.inputs ∨ ctx.al.forest.findRoot v₂ ∉ ctx.spec.inputs) →
      live' v₁ = some info₁ → live' v₂ = some info₂ → ∀ id, info₁.rootBacking = .alloc id → info₂.rootBacking ≠ .alloc id) :
    SimInv ctx r env' live' done st' := by
  have hv := ctx.ha.resolved_valid; have hSpec := ctx.ha.spec_eq
  have hAg0 : ∀ w, OkVarAtScope ctx.spec ctx.ap.resolved ctx.ap.sanitizer 0 w → env' w = ctx.sanEnv w := fun w hw0 =>
    (hAgFold w (okVarAtFoldScope_mono hSpec (LoopNest.root_ancestor hv.tree_wf hInv.hr) ((okVarAtFoldScope_zero_iff ctx.hf).mpr hw0))).trans (hInv.hAg0 w hw0)
  refine
    { hr := hInv.hr, hHeapLen := hHeapLen', hFrame := hFrame', hAg0 := hAg0, hAncLV := fun a ha1 haAnc => ?_
      hHoist := fun p hp => let ⟨val, hEv, hP⟩ := hInv.hHoist p hp; ⟨val, hEv, (hAgHoist p hp).trans hP⟩
      hExtIn := fun i vIn ib hvi hib => by
        obtain ⟨bi, hfbi, _⟩ := hv.inputs_valid vIn (List.mem_of_getElem? hvi); have hbiM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbi
        exact (hbiM.2 ▸ hAgExtBuf bi hbiM.1 (.inl (hbiM.2.symm ▸ List.mem_of_getElem? hvi))).trans (hInv.hExtIn i vIn ib hvi hib)
      hConst := fun b hb cb hcb => (hAgExtBuf b hb (.inr (.inr (by simp [hcb])))).trans (hInv.hConst b hb cb hcb)
      hExtOutClones := fun k vOut ob0 hk hob0 hAny => (hAgCl k (List.getElem?_eq_some_iff.mp hk).1).trans (hInv.hExtOutClones k vOut ob0 hk hob0 hAny)
      hExtOut := fun j vOut ob0 hj hob0 => ?_, hLiveSound := hLiveSound', hLiveProps := hLiveProps', hLiveDisj := hLiveDisj' }
  · have haLt := LoopNest.Ancestor_lt_size hv.tree_wf hInv.hr haAnc; obtain ⟨⟨lvV, hLv⟩, hStp, hSfiEv⟩ := hInv.hAncLV a ha1 haAnc
    have hLvOk : OkVarAtFoldScope ctx.fp r (ctx.ap.resolved.loopVar a) := by
      have := resolved_loopVars_fresh hv ha1 haLt; have := ctx.ha.san_init; have := ctx.ha.san_wf.init_le
      have hNotBuf : ctx.ap.resolved.loopVar a ∉ ctx.spec.buffers.map (·.sym) := fun hm => by
        obtain ⟨b, hb, hEq⟩ := List.mem_map.mp hm; have := (mem_buffers_sym_lt_nextVarId hv hb).1; rw [hEq] at this; omega
      exact .inl ⟨by dsimp only [SimCtx.ap, SimCtx.fp] at *; omega, hSpec.symm ▸ hNotBuf, .inr (.inl ⟨a, ha1, hSpec.symm ▸ haLt, hSpec.symm ▸ haAnc, rfl⟩)⟩
    refine ⟨⟨lvV, (hAgFold _ hLvOk).trans hLv⟩, fun sa hSa => ?_, fun sfiA hSfiA => ?_⟩
    · obtain ⟨_, _, hScV⟩ := ctx.ha.scopeValid_of_find ha1 haLt hSa; obtain ⟨stp, hEvS, hPos⟩ := hStp sa hSa
      exact ⟨stp, (evalPureInt_agreeOn_scope hScV.step_safe fun w hw => (hAg0 w hw).trans (hInv.hAg0 w hw).symm).trans hEvS, hPos⟩
    · have hSFV := ctx.hf.scopeFoldValid ha1 haLt hSfiA; obtain ⟨lo, hi, hEvLB, hBind⟩ := hSfiEv sfiA hSfiA
      have hParA := LoopNest.Ancestor.trans (.step (Nat.ne_of_gt ha1) (.refl _)) haAnc
      exact ⟨lo, hi, (evalPureInterval_agreeOn_foldScope hSFV.loopBounds_safe
        fun w hw => hAgFold w (okVarAtFoldScope_mono hSpec hParA hw)).trans hEvLB, fun mvA hOmvA =>
        (hAgFold mvA (.inr ⟨a, sfiA, mvA, ha1, hSpec.symm ▸ haAnc, hSfiA, hOmvA, rfl⟩)).trans (hBind mvA hOmvA)⟩
  · obtain ⟨bo, hfbo, _⟩ := hv.outputs_valid vOut (List.mem_of_getElem? hj); have hboM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbo
    obtain ⟨curOb, hEO⟩ := hInv.hExtOut j vOut ob0 hj hob0
    refine ⟨curOb, { hEO with
      env_lookup := (hboM.2 ▸ hAgExtBuf bo hboM.1 (.inr (.inl (hboM.2.symm ▸ List.mem_of_getElem? hj)))).trans hEO.env_lookup
      curDom := fun hEx => by
        obtain ⟨curBox, eCurBox, hCur, hEv, hIff⟩ := hEO.curDom hEx
        obtain ⟨_, _, _, hCur', _, _, _, hSafe, _⟩ := ctx.hf.bounds_complete r hInv.hr bo hboM.1
        cases Option.some.inj (hCur.symm.trans (hboM.2 ▸ hCur'))
        exact ⟨curBox, eCurBox, hCur, (evalPureBox_agreeOn_foldScope hSafe hAgFold).trans hEv, hIff⟩
      done_ok := fun mb hmb c hc hd => hExtOutRead' j vOut ob0 hj hob0 c hc ▸ hEO.done_ok mb hmb c hc hd }⟩

theorem SimInv.mapEnv {env env' : Env} {live : LiveMap} {done : DonePred} {st : RuntimeState}
    (hInv : SimInv ctx r env live done st)
    (hAgFold : ∀ w, OkVarAtFoldScope ctx.fp r w → env' w = env w)
    (hAgHoist : ∀ p ∈ ctx.ap.hoistedScalars, env' p.1 = env p.1)
    (hAgBuf : ∀ b ∈ ctx.spec.buffers, env'.lookupBuf b.sym = env.lookupBuf b.sym)
    (hAgUnc : ∀ n ∈ ctx.ap.nodes, ∀ u, n.uncroppedSym = some u → env'.lookupBuf u = env.lookupBuf u)
    (hAgSh : ∀ sym shSym, ctx.al.forest.sharedSym? sym = some shSym → env'.lookupBuf shSym = env.lookupBuf shSym)
    (hAgCl : ∀ k < ctx.spec.outputs.length,
      env'.lookupBuf ⟨ctx.al.nextVarId + 3 + k⟩ = env.lookupBuf ⟨ctx.al.nextVarId + 3 + k⟩) :
    SimInv ctx r env' live done st :=
  hInv.transportCore hInv.hHeapLen hInv.hFrame hAgFold hAgHoist (fun b hb _ => hAgBuf b hb) hAgCl
    (fun _ _ _ _ _ _ _ => rfl) hInv.hLiveSound (fun b info hfb hLv => by
      have hbM := (findBuffer?_eq_some_iff ctx.ha.resolved_valid.buf_syms_nodup).mp hfb
      have hLP := hInv.hLiveProps b info hfb hLv; obtain ⟨hInt, hStAnc⟩ := hInv.live_internal hfb hLv
      exact hLP.mapEnv hInv.hr hbM.1 hStAnc hAgFold ((hAgBuf b hbM.1).trans hLP.hEnvCur)
        ((lookupBuf_inputSymForUse_eq (hAgBuf b hbM.1) hAgUnc).trans hLP.hEnvFull)
        (fun nB u hfnB hu => (hAgUnc nB (List.mem_of_find?_eq_some hfnB) u hu).trans (hLP.hEnvUnc nB u hfnB hu))
        fun hEq hWG shSym hSh => by
          obtain ⟨sh', _, _, hSh', hLkSh, _⟩ := (hLP.hRoot.as_internal hfb hInt hEq).choose_spec.self_grown hEq hWG
          cases Option.some.inj (hSh.symm.trans hSh'); exact (hAgSh b.sym shSym hSh).trans hLkSh) hInv.hLiveDisj

theorem SimInv.withHeapFrame {env : Env} {live : LiveMap} {done done' : DonePred} {st : RuntimeState} {h' : Heap}
    (hInv : SimInv ctx r env live done st)
    (hHeapLen' : ctx.st₀.heap.allocs.length ≤ h'.allocs.length) (hFrame' : HeapFrame ctx.outBufs ctx.st₀.heap h')
    (hExtOutDone' : ∀ (j : Nat) (v : Var) (ob0 curOb : BufferVal),
      ctx.spec.outputs[j]? = some v → ctx.outBufs[j]? = some ob0 → ExtOutValid ctx r env done st v ob0 curOb →
      ∀ mb, ctx.valMap v = some mb → ∀ c : Coord, ob0.ContainsCoord c → done' v c →
        h'.readBuf ob0 c = mb.data c ∧ mb.data c = mb.data (canonCoord ob0.rank c))
    (hLiveProps' : ∀ b info, ctx.spec.findBuffer? b.sym = some b → live b.sym = some info →
      LiveBufValid ctx r env live done' { st with heap := h' } b info) :
    SimInv ctx r env live done' { st with heap := h' } :=
  { hInv with
    hHeapLen := hHeapLen', hFrame := hFrame'
    hExtOut := fun j v ob0 hj hob0 => let ⟨curOb, hEO⟩ := hInv.hExtOut j v ob0 hj hob0
      ⟨curOb, { hEO with done_ok := hExtOutDone' j v ob0 curOb hj hob0 hEO }⟩
    hLiveProps := hLiveProps' }

theorem SimInv.dropLive {env : Env} {live : LiveMap} {done : DonePred} {st st' : RuntimeState} {vDrop : Var}
    (hInv : SimInv ctx r env live done st)
    (hHeapLen' : ctx.st₀.heap.allocs.length ≤ st'.heap.allocs.length) (hFrame' : HeapFrame ctx.outBufs ctx.st₀.heap st'.heap)
    (hExtOutRead' : ∀ (j : Nat) (v : Var) (ob0 : BufferVal), ctx.spec.outputs[j]? = some v → ctx.outBufs[j]? = some ob0 →
      ∀ c, ob0.ContainsCoord c → st'.heap.readBuf ob0 c = st.heap.readBuf ob0 c)
    (hLiveSt' : ∀ b info, ctx.spec.findBuffer? b.sym = some b → live b.sym = some info → b.sym ≠ vDrop →
      LiveBufValid ctx r env (fun v => if v == vDrop then none else live v) done st' b info) :
    SimInv ctx r env (fun v => if v == vDrop then none else live v) done st' :=
  { hInv with
    hHeapLen := hHeapLen', hFrame := hFrame'
    hExtOut := fun j v ob0 hj hob0 => let ⟨curOb, hEO⟩ := hInv.hExtOut j v ob0 hj hob0
      ⟨curOb, { hEO with done_ok := fun mb hmb c hc hd => hExtOutRead' j v ob0 hj hob0 c hc ▸ hEO.done_ok mb hmb c hc hd }⟩
    hLiveSound := fun v info hLv' => by split at hLv' <;> [cases hLv'; exact hInv.hLiveSound v info hLv']
    hLiveProps := fun b info hfb hLv' => by
      split at hLv' <;> [cases hLv'; (rename_i hNe; exact hLiveSt' b info hfb hLv' (by simpa [beq_iff_eq] using hNe))]
    hLiveDisj := fun v₁ v₂ i₁ i₂ hNe hNB h1 h2 => by
      split at h1 <;> [cases h1; (split at h2 <;> [cases h2; exact hInv.hLiveDisj v₁ v₂ i₁ i₂ hNe hNB h1 h2])] }

theorem SimInv.pushLive {env env' : Env} {live : LiveMap} {done : DonePred} {st st' : RuntimeState}
    {bNew : BufferExpr} {infoNew : LiveBufInfo} (hInv : SimInv ctx r env live done st)
    (hfbNew : ctx.spec.findBuffer? bNew.sym = some bNew) (hIntNew : IsInternalBuf ctx.spec bNew)
    (hStAncNew : ctx.spec.loops.Ancestor (ctx.ap.resolved.storeAt bNew.sym) r)
    (hHeapLen' : ctx.st₀.heap.allocs.length ≤ st'.heap.allocs.length) (hFrame' : HeapFrame ctx.outBufs ctx.st₀.heap st'.heap)
    (hAgFold : ∀ w, OkVarAtFoldScope ctx.fp r w → env' w = env w) (hAgHoist : ∀ p ∈ ctx.ap.hoistedScalars, env' p.1 = env p.1)
    (hAgBufNe : ∀ b ∈ ctx.spec.buffers, b.sym ≠ bNew.sym → env'.lookupBuf b.sym = env.lookupBuf b.sym)
    (hAgCl : ∀ k < ctx.spec.outputs.length,
      env'.lookupBuf ⟨ctx.al.nextVarId + 3 + k⟩ = env.lookupBuf ⟨ctx.al.nextVarId + 3 + k⟩)
    (hExtOutRead' : ∀ (j : Nat) (v : Var) (ob0 : BufferVal), ctx.spec.outputs[j]? = some v → ctx.outBufs[j]? = some ob0 →
      ∀ c, ob0.ContainsCoord c → st'.heap.readBuf ob0 c = st.heap.readBuf ob0 c)
    (hLiveNew : LiveBufValid ctx r env' (fun v => if v == bNew.sym then some infoNew else live v) done st' bNew infoNew)
    (hLiveOld : ∀ b info, ctx.spec.findBuffer? b.sym = some b → live b.sym = some info → b.sym ≠ bNew.sym →
      LiveBufValid ctx r env' (fun v => if v == bNew.sym then some infoNew else live v) done st' b info)
    (hDisjNew : ∀ vOld infoOld, live vOld = some infoOld → vOld ≠ bNew.sym →
      ctx.al.forest.findRoot bNew.sym ≠ ctx.al.forest.findRoot vOld →
      (ctx.al.forest.findRoot bNew.sym ∉ ctx.spec.inputs ∨ ctx.al.forest.findRoot vOld ∉ ctx.spec.inputs) →
      ∀ id, infoNew.rootBacking = .alloc id → infoOld.rootBacking ≠ .alloc id) :
    SimInv ctx r env' (fun v => if v == bNew.sym then some infoNew else live v) done st' :=
  hInv.transportCore hHeapLen' hFrame' hAgFold hAgHoist
    (fun b hb hExt => hAgBufNe b hb fun hEq => by
      have hfbB := (findBuffer?_eq_some_iff ctx.ha.resolved_valid.buf_syms_nodup).mpr ⟨hb, rfl⟩
      rw [hEq, hfbNew, Option.some.injEq] at hfbB; subst b
      exact hExt.elim hIntNew.notInput fun h => h.elim hIntNew.notOutput fun h => by
        have := hIntNew.notConst; cases hc : bNew.constant <;> simp [hc] at h this)
    hAgCl hExtOutRead'
    (fun v info hLv' => by by_cases hEq : v = bNew.sym <;> [ (subst v; exact ⟨bNew, hfbNew, hIntNew, hStAncNew⟩);
      (simp [beq_iff_eq.not.mpr hEq] at hLv'; exact hInv.hLiveSound v info hLv') ])
    (fun b info hfb hLv' => by by_cases hEq : b.sym = bNew.sym <;>
      [ (simp [hEq] at hLv'; subst info; rw [hEq, hfbNew, Option.some.injEq] at hfb; subst b; exact hLiveNew);
        (simp [beq_iff_eq.not.mpr hEq] at hLv'; exact hLiveOld b info hfb hLv' hEq) ])
    (fun v₁ v₂ info₁ info₂ hNe hNotBoth h1 h2 id hBk1 hBk2 => by
      by_cases h1Eq : v₁ = bNew.sym <;> by_cases h2Eq : v₂ = bNew.sym
      · exact hNe (by rw [h1Eq, h2Eq])
      · subst v₁; simp [beq_iff_eq.not.mpr h2Eq] at h1 h2; subst info₁; exact hDisjNew v₂ info₂ h2 h2Eq hNe hNotBoth id hBk1 hBk2
      · subst v₂; simp [beq_iff_eq.not.mpr h1Eq] at h1 h2; subst info₂; exact hDisjNew v₁ info₁ h1 h1Eq hNe.symm hNotBoth.symm id hBk2 hBk1
      · simp [beq_iff_eq.not.mpr h1Eq, beq_iff_eq.not.mpr h2Eq] at h1 h2; exact hInv.hLiveDisj v₁ v₂ info₁ info₂ hNe hNotBoth h1 h2 id hBk1 hBk2)

private theorem SimInv.mapEnv_origMinVar {sfi : ScopeFoldInfo} {mv : Var}
    {env₁ env₂ : Env} {live : LiveMap} {done : DonePred} {st : RuntimeState}
    (hr1 : 1 ≤ r) (hrLt : r < ctx.spec.loops.size) (hSfi : ctx.fp.findScopeFold? r = some sfi) (hOmv : sfi.origMinVar? = some mv)
    (hEq : ∀ w, w ≠ mv → env₂ w = env₁ w) (hInv : SimInv ctx (ctx.spec.loops.parentOf r) env₁ live done st) :
    SimInv ctx (ctx.spec.loops.parentOf r) env₂ live done st := by
  have hv := ctx.ha.resolved_valid
  have hParLtR := LoopNest.parentOf_lt hv.tree_wf (Nat.ne_of_gt hr1) hrLt; have hParLt := Nat.lt_trans hParLtR hrLt
  have hNotAncPar : ¬ ctx.spec.loops.Ancestor r (ctx.spec.loops.parentOf r) := fun hA =>
    Nat.not_le.mpr hParLtR (LoopNest.Ancestor_le hv.tree_wf hParLt hA)
  have ⟨hMvGe, hMvLt⟩ := ctx.hf.origMinVars_range sfi (findScopeFold?_getElem? ctx.hf hr1 hrLt hSfi).2 mv hOmv
  have hLk : ∀ w, w ≠ mv → env₂.lookupBuf w = env₁.lookupBuf w := fun w hw => by simp [Env.lookupBuf, hEq w hw]
  exact hInv.mapEnv
    (fun w hw => hEq w (origMinVar_ne_of_okVarAtFoldScope_not_anc ctx.hf hr1 hrLt hParLt hNotAncPar hSfi hOmv hw))
    (fun p hp => hEq p.1 fun h => by have := (ctx.ha.hoisted_ids_range p hp).2.1; dsimp only [SimCtx.ap] at *; rw [h] at this; omega)
    (fun b hb => hLk b.sym fun h => by have := (mem_buffers_sym_lt_nextVarId hv hb).2; have := ctx.ha.san_init; have := ctx.ha.san_wf.init_le; have := ctx.ha.san_next_le; dsimp only [SimCtx.ap] at *; rw [h] at *; omega)
    (fun n hn u hu => hLk u fun h => by have := (ctx.ha.uncropped_disjoint_hoisted n hn u hu).2.1; dsimp only [SimCtx.ap] at *; rw [h] at this; omega)
    (fun _ shSym hSh => hLk shSym fun h => by
      unfold AliasForest.sharedSym? at hSh; obtain ⟨⟨_, s'⟩, hF, hS⟩ := Option.map_eq_some_iff.mp hSh; dsimp only at hS; subst s'
      have := (ctx.hal.fresh_syms_range shSym (List.mem_append_left _ (List.mem_map.mpr ⟨_, List.mem_of_find?_eq_some hF, rfl⟩))).1
      dsimp only [SimCtx.fp] at hMvLt; rw [h] at this; omega)
    (fun _ _ => hLk _ fun h => by have := ctx.hal.nextVarId_ge; dsimp only [SimCtx.fp] at hMvLt; var_omega)

theorem SimInv.set_origMinVar {sfi : ScopeFoldInfo} {mv : Var} {env : Env} {live : LiveMap} {done : DonePred} {st : RuntimeState}
    (hr1 : 1 ≤ r) (hrLt : r < ctx.spec.loops.size) (hSfi : ctx.fp.findScopeFold? r = some sfi) (hOmv : sfi.origMinVar? = some mv)
    (hInv : SimInv ctx (ctx.spec.loops.parentOf r) env live done st) (v : Int) :
    SimInv ctx (ctx.spec.loops.parentOf r) (env.set mv (.int v)) live done st :=
  hInv.mapEnv_origMinVar hr1 hrLt hSfi hOmv (fun _ => Env.set_ne _ _)

theorem SimInv.drop_origMinVar {sfi : ScopeFoldInfo} {mv : Var} {env : Env} {live : LiveMap} {done : DonePred} {st : RuntimeState} {v : Int}
    (hr1 : 1 ≤ r) (hrLt : r < ctx.spec.loops.size) (hSfi : ctx.fp.findScopeFold? r = some sfi) (hOmv : sfi.origMinVar? = some mv)
    (hInv : SimInv ctx (ctx.spec.loops.parentOf r) (env.set mv (.int v)) live done st) :
    SimInv ctx (ctx.spec.loops.parentOf r) env live done st :=
  hInv.mapEnv_origMinVar hr1 hrLt hSfi hOmv (fun _ h => (Env.set_ne _ _ h).symm)
end FrameCombinators

theorem inputSymForUse_eq_self_of_extOrConst {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap) {b : BufferExpr} (hb : b ∈ spec.buffers)
    (h : b.sym ∈ spec.inputs ∨ b.sym ∈ spec.outputs ∨ b.constant.isSome = true) :
    inputSymForUse ap b.sym = b.sym := by
  unfold inputSymForUse; obtain ⟨n, hfn, hNV⟩ := ha.nodes_complete b hb; rw [hfn]
  cases hn : n.needsUncropped with | false => simp [hn] | true =>
  obtain ⟨hni, hno, hnc, _⟩ := hNV.needsUncropped_iff.mp hn
  exact absurd h (by rintro (h1 | h2 | h3); exact hni h1; exact hno h2; cases hcb : b.constant <;> simp [hcb] at hnc h3)

theorem readBuf_ofConst_eq (h : Heap) (cb : ConstBuffer) {c : Coord}
    (hc : (BufferVal.ofConst cb).ContainsCoord c) : h.readBuf (BufferVal.ofConst cb) c = (MathBuf.ofConst cb).data c := by
  have hToA : (BufferVal.ofConst cb).toAllocCoord c = canonCoord cb.dims.length c :=
    List.ext_getElem (by simp [BufferVal.toAllocCoord, BufferVal.ofConst, CoordMap.identity, CoordMap.eval, canonCoord])
      (fun _ _ _ => by simp [BufferVal.toAllocCoord, BufferVal.ofConst, CoordMap.identity, CoordMap.eval, AxisExpr.eval, AxisExpr.var, canonCoord])
  have hFoldEq : foldCoord cb.dims (canonCoord cb.dims.length c) = foldCoord cb.dims c :=
    List.map_congr_left fun p hp => by
      obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hp
      rw [List.getElem_zipIdx] at hgk; rw [← hgk]; simp only [Nat.zero_add]; rw [canonCoord_getD (by simpa using hk)]
  unfold Heap.readBuf; rw [(containsCoord_iff _ _).mpr hc, hToA]; simp [BufferVal.ofConst, MathBuf.ofConst, ConstBuffer.read, hFoldEq]

theorem readBuf_view_eq (h : Heap) {curBuf baseBuf : BufferVal} {c : Coord}
    (hc : curBuf.ContainsCoord c) (hBack : curBuf.backing = baseBuf.backing)
    (hBaseC : baseBuf.ContainsCoord c) (hMap : curBuf.toAllocCoord c = baseBuf.toAllocCoord c) :
    h.readBuf curBuf c = h.readBuf baseBuf c := by
  unfold Heap.readBuf; rw [(containsCoord_iff curBuf c).mpr hc, (containsCoord_iff baseBuf c).mpr hBaseC, hBack, hMap]

end Slinky.Builder
