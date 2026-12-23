/-
Stage 3a specifications (OkVarAtFoldScope, FoldIntEnv, FoldedValid) and foundational tree/list helpers.
-/

module

public import Slinky.Builder.SlideFold.Defs

@[expose] public section

namespace Slinky.Builder

/-! ### Stage 3a Correctness Specifications (`OkVarAtFoldScope`, `FoldIntEnv`, `FoldedValid`) -/

/-- Variables permitted in symbolic bounds at scope `r` of a `FoldedPipeline`:
    all Stage 2 `OkVarAtScope` variables plus ancestor `origMinVar`s allocated by Stage 3a. -/
def OkVarAtFoldScope (fp : FoldedPipeline) (r : LoopRef) (v : Var) : Prop :=
  OkVarAtScope fp.base.spec fp.base.resolved fp.base.sanitizer r v ∨
  ∃ a sfi mv, 1 ≤ a ∧ fp.base.spec.loops.Ancestor a r ∧
    fp.findScopeFold? a = some sfi ∧ sfi.origMinVar? = some mv ∧ v = mv

/-- Environment predicate witnessing that every `isAlwaysIntVar` variable at scope `r` is bound
    to an `.int` value in `env`. Holds in every `SimInv` state. -/
def FoldIntEnv (fp : FoldedPipeline) (r : LoopRef) (env : Env) : Prop :=
  (∀ v ∈ fp.base.spec.args, v ∉ fp.base.spec.lets.map Prod.fst → ∃ val : Int, env v = some (.int val)) ∧
  (∀ p ∈ fp.base.sanitizer.replacements, ∃ val : Int, env p.1 = some (.int val)) ∧
  (∀ a, 1 ≤ a → fp.base.spec.loops.Ancestor a r →
    ∃ val : Int, env (fp.base.resolved.loopVar a) = some (.int val)) ∧
  (∀ a sfi mv, 1 ≤ a → fp.base.spec.loops.Ancestor a r →
    fp.findScopeFold? a = some sfi → sfi.origMinVar? = some mv →
    ∃ val : Int, env mv = some (.int val))

/-- Parameterized version of `OkVarAtFoldScope` / `FoldIntEnv` over an explicit list of
    ancestor `(loopRef, origMinVar)` pairs (used inductively during `slideAndFoldAllLoops`). -/
def OkVarWithOMV (ap : AnalyzedPipeline) (r : LoopRef) (omvs : List (LoopRef × Var)) (v : Var) : Prop :=
  OkVarAtScope ap.spec ap.resolved ap.sanitizer r v ∨
  ∃ a mv, (a, mv) ∈ omvs ∧ ap.spec.loops.Ancestor a r ∧ v = mv

def IntEnvWithOMV (ap : AnalyzedPipeline) (r : LoopRef) (omvs : List (LoopRef × Var)) (env : Env) : Prop :=
  (∀ v ∈ ap.spec.args, v ∉ ap.spec.lets.map Prod.fst → ∃ val : Int, env v = some (.int val)) ∧
  (∀ p ∈ ap.sanitizer.replacements, ∃ val : Int, env p.1 = some (.int val)) ∧
  (∀ a, 1 ≤ a → ap.spec.loops.Ancestor a r →
    ∃ val : Int, env (ap.resolved.loopVar a) = some (.int val)) ∧
  (∀ a mv, (a, mv) ∈ omvs → ap.spec.loops.Ancestor a r →
    ∃ val : Int, env mv = some (.int val))

/-- Strong consumer coverage of `sub` and `parRaw` by `rawB`:
    given only `evalPureBox fnEnv env rawB = .ok eRaw`, guarantees `parRaw` also evaluates cleanly
    to `ePar`, and on every dimension `d`, some `stripEmptyGuardReqAux k sub[d]` (`k ≤ 16`)
    evaluates cleanly to `oiSub` such that `oiSub ∩ ePar[d] ⊆ eRaw[d]`. -/
def BoxCoversSubAndPar (fnEnv : PureExprEnv) (env : Env) (sub parRaw rawB : BoxExpr) : Prop :=
  ∀ eRaw, evalPureBox fnEnv env rawB = .ok eRaw →
    ∃ ePar, evalPureBox fnEnv env parRaw = .ok ePar ∧
      ∀ (d : Nat) (iv : IntervalExpr), sub[d]? = some iv →
        ∃ k ≤ 16, ∃ oiSub,
          evalPureInterval fnEnv env (stripEmptyGuardReqAux k iv) = .ok oiSub ∧
          ∀ oiP oiR, ePar[d]? = some oiP → eRaw[d]? = some oiR →
            ∀ x : Int, OptIntervalContains oiSub x → OptIntervalContains oiP x →
              OptIntervalContains oiR x

/-- Per-scope invariants for each `ScopeFoldInfo` in `FoldedValid`. -/
structure ScopeFoldValid (spec : PipelineSpec) (fp : FoldedPipeline)
    (r : LoopRef) (sfi : ScopeFoldInfo) : Prop where
  ref_eq : sfi.ref = r
  origLoopBounds_safe : IntervalSafe (OkVarAtFoldScope fp (spec.loops.parentOf r)) sfi.origLoopBounds
  origLoopBounds_bounded : isBoundedInterval sfi.origLoopBounds = true
  loopBounds_safe : IntervalSafe (OkVarAtFoldScope fp (spec.loops.parentOf r)) sfi.loopBounds
  loopBounds_bounded : isBoundedInterval sfi.loopBounds = true
  loopBounds_of_orig : ∀ fnEnv env oLo oHi,
    evalPureInterval fnEnv env sfi.origLoopBounds = .ok (some oLo, some oHi) →
    ∃ lLo, evalPureInterval fnEnv env sfi.loopBounds = .ok (some lLo, some oHi) ∧ lLo ≤ oLo
  orig_of_loopBounds : ∀ fnEnv env lLo lHi,
    evalPureInterval fnEnv env sfi.loopBounds = .ok (some lLo, some lHi) →
    ∃ oLo, evalPureInterval fnEnv env sfi.origLoopBounds = .ok (some oLo, some lHi) ∧ lLo ≤ oLo
  covers_crops : ∀ buf dim, (buf, dim) ∈ fp.base.resolved.loopCrops r →
    ∀ parCur piv, fp.curBoundsAt (spec.loops.parentOf r) buf = some parCur →
      parCur[dim]? = some piv →
      ∀ fnEnv env lbLo lbHi,
        evalPureInterval fnEnv env sfi.loopBounds = .ok (some lbLo, some lbHi) →
        ∃ pLo pHi, evalPureInterval fnEnv env piv = .ok (some pLo, some pHi) ∧
          OptIntervalSubset (some pLo, some pHi) (some lbLo, some lbHi)

/-- Exact parent-child relationship of `rawBoundsAt` and `curBoundsAt` at loop `r` for buffer `b`. -/
structure ScopeBoundsFoldRel (spec : PipelineSpec) (fp : FoldedPipeline)
    (r : LoopRef) (sa : ScopeAnalysis) (b : BufferExpr)
    (parRaw parCur rawB curB : BoxExpr) : Prop where
  raw_covers_parent : b.sym ∉ spec.inputs → ∀ fnEnv env, BoxEvalCovers fnEnv env rawB parRaw
  cur_covers_raw : b.sym ∉ spec.inputs → ∀ fnEnv env, BoxEvalCovers fnEnv env curB rawB
  cur_covers_parent : b.sym ∉ spec.inputs → ∀ fnEnv env, BoxEvalCovers fnEnv env curB parCur
  tiled_eq : ∀ dim, (b.sym, dim) ∈ fp.base.resolved.loopCrops r →
    ∃ pRawIv pCurIv, parRaw[dim]? = some pRawIv ∧ parCur[dim]? = some pCurIv ∧
      let tile : IntervalExpr :=
        ⟨some (.var sa.loopVar), some (.sub (.add (.var sa.loopVar) sa.step) (.const 1))⟩
      rawB = parRaw.set dim (IntervalExpr.intersect pRawIv tile) ∧
      curB = parCur.set dim (IntervalExpr.intersect pCurIv tile)
  untiled_outside_eq : (∀ dim, (b.sym, dim) ∉ fp.base.resolved.loopCrops r) →
    (b.sym ∈ spec.outputs ∨
      ∀ f, spec.findProducer? b.sym = some f → ¬ spec.loops.Ancestor r (fp.base.resolved.computeAt f.id)) →
    rawB = parRaw ∧ curB = parCur
  untiled_unconsumed : (∀ dim, (b.sym, dim) ∉ fp.base.resolved.loopCrops r) →
    b.sym ∉ spec.outputs → b.constant.isNone = true →
    (∀ g ∈ spec.funcs, ∀ inp ∈ g.inputs, inp.buffer ≠ b.sym) →
    (rawB = parRaw ∨ rawB = List.replicate b.dims.length emptyIntervalExpr) ∧
    (curB = parCur ∨ curB = List.replicate b.dims.length emptyIntervalExpr ∨
      curB = boxIntersect (List.replicate b.dims.length emptyIntervalExpr) parCur)
  untiled_consumer_input : b.sym ∉ spec.inputs → b.sym ∉ spec.outputs → b.constant.isNone = true →
    (∀ dim, (b.sym, dim) ∉ fp.base.resolved.loopCrops r) →
    ∀ f, spec.findProducer? b.sym = some f → spec.loops.Ancestor r (fp.base.resolved.computeAt f.id) →
      ∀ sg ∈ fp.base.sanFuncs, sg.orig.id ∈ fp.base.resolved.loopFuncs r →
        ∀ outBoxes, sg.orig.outputs.mapM (fun o => fp.curBoundsAt r o.buffer) = some outBoxes →
          ∀ sinp ∈ sg.inputs, sinp.orig.buffer = b.sym →
            let rawIn := computeInputBounds sg.toFunc sinp.toFuncInput outBoxes
            rawIn.length = b.dims.length ∧ isBoundedBox rawIn = true ∧
            ∀ fnEnv env, BoxCoversSubAndPar fnEnv env rawIn parRaw rawB
  untiled_consumer_pad : b.sym ∉ spec.inputs → b.sym ∉ spec.outputs → b.constant.isNone = true →
    (∀ dim, (b.sym, dim) ∉ fp.base.resolved.loopCrops r) →
    ∀ f, spec.findProducer? b.sym = some f → spec.loops.Ancestor r (fp.base.resolved.computeAt f.id) →
      ∀ sg ∈ fp.base.sanFuncs, sg.orig.id ∈ fp.base.resolved.loopFuncs r →
        ∀ outBoxes, sg.orig.outputs.mapM (fun o => fp.curBoundsAt r o.buffer) = some outBoxes →
          ∀ copyOp o ob padInp,
            sg.orig.kind = .copy copyOp true → sg.orig.outputs = [o] → outBoxes = [ob] →
            sg.inputs[1]? = some padInp → padInp.orig.buffer = b.sym →
            ∀ fnEnv env, BoxCoversSubAndPar fnEnv env (ob.take b.dims.length) parRaw rawB
  not_slid_eq : (∀ si, fp.slideInfoOf b.sym = some si → ¬ spec.loops.Ancestor si.loopRef r) → curB = rawB
  slid_strict_desc_iff : b.sym ∉ spec.inputs →
    ∀ si, fp.slideInfoOf b.sym = some si → si.loopRef ≠ r → spec.loops.Ancestor si.loopRef r →
      ∀ fnEnv env eRaw eParCur eCur,
        evalPureBox fnEnv env rawB = .ok eRaw →
        evalPureBox fnEnv env parCur = .ok eParCur →
        evalPureBox fnEnv env curB = .ok eCur →
        ∀ c : Coord, MathBuf.CoordInOptBox eCur c ↔
          MathBuf.CoordInOptBox eRaw c ∧ MathBuf.CoordInOptBox eParCur c

/-- Per-folded-dimension soundness, nesting, non-escape, and extent bound invariants. -/
structure DimFoldValid (spec : PipelineSpec) (fp : FoldedPipeline)
    (b : BufferExpr) (bf : BufferFoldInfo) (d : Nat) (fi : DimFoldInfo) : Prop where
  factor_pos : fi.factor > 0
  loopRef_lt : fi.loopRef < spec.loops.size
  storeAt_anc : spec.loops.Ancestor (fp.base.resolved.storeAt b.sym) fi.loopRef
  anc_computeAt : ∀ prod, spec.findProducer? b.sym = some prod →
    spec.loops.Ancestor fi.loopRef (fp.base.resolved.computeAt prod.id)
  strict_loopRef_pos : fi.loopRef ≠ fp.base.resolved.storeAt b.sym → 1 ≤ fi.loopRef
  strict_storeAt_anc_parent : fi.loopRef ≠ fp.base.resolved.storeAt b.sym →
    spec.loops.Ancestor (fp.base.resolved.storeAt b.sym) (spec.loops.parentOf fi.loopRef)
  strict_consumers_in_loop : fi.loopRef ≠ fp.base.resolved.storeAt b.sym →
    ∀ g ∈ spec.funcs, (∃ inp ∈ g.inputs, inp.buffer = b.sym) →
      spec.loops.Ancestor fi.loopRef (fp.base.resolved.computeAt g.id)
  strict_not_unpadded_copy : fi.loopRef ≠ fp.base.resolved.storeAt b.sym →
    ∀ prod copyOp, spec.findProducer? b.sym = some prod → prod.kind ≠ .copy copyOp false
  anc_slide : ∀ si, bf.slideInfo? = some si → spec.loops.Ancestor fi.loopRef si.loopRef
  extent_le : ∀ rawB, fp.rawBoundsAt fi.loopRef b.sym = some rawB →
    ∀ fnEnv env eRaw,
      FoldIntEnv fp fi.loopRef env →
      (∀ sa, 1 ≤ fi.loopRef → fp.base.findScope? fi.loopRef = some sa →
        ∃ s : Int, evalPureInt fnEnv env sa.step = .ok s) →
      evalPureBox fnEnv env rawB = .ok eRaw →
      ∀ lo hi, eRaw[d]? = some (some lo, some hi) → hi - lo + 1 ≤ fi.factor

/-- Sliding-dimension monotonicity, base coverage, and inductive step invariants. -/
structure SlideDimValid (spec : PipelineSpec) (fp : FoldedPipeline)
    (sa : ScopeAnalysis) (sfi : ScopeFoldInfo) (si : SlideInfo)
    (rawD curD : IntervalExpr) : Prop where
  eval_sub : ∀ fnEnv parEnv stepVal lbLo lbHi,
    FoldIntEnv fp (spec.loops.parentOf si.loopRef) parEnv →
    evalPureInt fnEnv parEnv sa.step = .ok stepVal → 0 < stepVal →
    evalPureInterval fnEnv parEnv sfi.loopBounds = .ok (some lbLo, some lbHi) →
    let envAt : Int → Env := fun x =>
      match sfi.origMinVar? with
      | some mv => (parEnv.set mv (.int lbLo)).set sa.loopVar (.int x)
      | none => parEnv.set sa.loopVar (.int x)
    ∀ x : Int, ∃ rLo rHi sLo,
      evalPureInterval fnEnv (envAt x) rawD = .ok (some rLo, some rHi) ∧
      evalPureInterval fnEnv (envAt x) curD = .ok (some sLo, some rHi) ∧
      rLo ≤ sLo
  raw_mono : ∀ fnEnv parEnv stepVal lbLo lbHi,
    FoldIntEnv fp (spec.loops.parentOf si.loopRef) parEnv →
    evalPureInt fnEnv parEnv sa.step = .ok stepVal → 0 < stepVal →
    evalPureInterval fnEnv parEnv sfi.loopBounds = .ok (some lbLo, some lbHi) →
    let envAt : Int → Env := fun x =>
      match sfi.origMinVar? with
      | some mv => (parEnv.set mv (.int lbLo)).set sa.loopVar (.int x)
      | none => parEnv.set sa.loopVar (.int x)
    ∀ x₁ x₂ rLo₁ rHi₁ rLo₂ rHi₂, x₁ ≤ x₂ →
      evalPureInterval fnEnv (envAt x₁) rawD = .ok (some rLo₁, some rHi₁) →
      evalPureInterval fnEnv (envAt x₂) rawD = .ok (some rLo₂, some rHi₂) →
      rLo₁ ≤ rLo₂ ∧ rHi₁ ≤ rHi₂
  base_cover : ∀ fnEnv parEnv stepVal lbLo lbHi,
    FoldIntEnv fp (spec.loops.parentOf si.loopRef) parEnv →
    evalPureInt fnEnv parEnv sa.step = .ok stepVal → 0 < stepVal →
    evalPureInterval fnEnv parEnv sfi.loopBounds = .ok (some lbLo, some lbHi) →
    let envAt : Int → Env := fun x =>
      match sfi.origMinVar? with
      | some mv => (parEnv.set mv (.int lbLo)).set sa.loopVar (.int x)
      | none => parEnv.set sa.loopVar (.int x)
    ∀ rLo rHi sLo,
      evalPureInterval fnEnv (envAt lbLo) rawD = .ok (some rLo, some rHi) →
      evalPureInterval fnEnv (envAt lbLo) curD = .ok (some sLo, some rHi) →
      sLo ≤ rLo
  step_cover : ∀ fnEnv parEnv stepVal lbLo lbHi,
    FoldIntEnv fp (spec.loops.parentOf si.loopRef) parEnv →
    evalPureInt fnEnv parEnv sa.step = .ok stepVal → 0 < stepVal →
    evalPureInterval fnEnv parEnv sfi.loopBounds = .ok (some lbLo, some lbHi) →
    let envAt : Int → Env := fun x =>
      match sfi.origMinVar? with
      | some mv => (parEnv.set mv (.int lbLo)).set sa.loopVar (.int x)
      | none => parEnv.set sa.loopVar (.int x)
    ∀ x pLo pHi rLo rHi sLo, lbLo < x →
      evalPureInterval fnEnv (envAt (x - stepVal)) rawD = .ok (some pLo, some pHi) →
      evalPureInterval fnEnv (envAt x) rawD = .ok (some rLo, some rHi) →
      evalPureInterval fnEnv (envAt x) curD = .ok (some sLo, some rHi) →
      sLo = max rLo (pHi + 1)

/-- Per-slid-buffer soundness, other-dimension independence, monotonicity, and coverage invariants. -/
structure SlideInfoValid (spec : PipelineSpec) (fp : FoldedPipeline)
    (b : BufferExpr) (si : SlideInfo) : Prop where
  loopRef_pos : 1 ≤ si.loopRef
  loopRef_lt : si.loopRef < spec.loops.size
  storeAt_anc_parent : spec.loops.Ancestor (fp.base.resolved.storeAt b.sym) (spec.loops.parentOf si.loopRef)
  producer_anc : ∀ prod, spec.findProducer? b.sym = some prod →
    spec.loops.Ancestor si.loopRef (fp.base.resolved.computeAt prod.id)
  producer_or_consumer_sep : ∀ prod, spec.findProducer? b.sym = some prod →
    fp.base.resolved.computeAt prod.id = si.loopRef ∨
      ∃ c, spec.loops.directChildOf si.loopRef (fp.base.resolved.computeAt prod.id) = some c ∧
        ∃ g ∈ spec.funcs, (∃ inp ∈ g.inputs, inp.buffer = b.sym) ∧
          ¬ spec.loops.Ancestor c (fp.base.resolved.computeAt g.id)
  dim_lt : si.dim < b.dims.length
  not_loopCropped : ∀ d, (b.sym, d) ∉ fp.base.resolved.loopCrops si.loopRef
  otherDims_indep : ∀ sa sfi rawB curB,
    fp.base.findScope? si.loopRef = some sa →
    fp.findScopeFold? si.loopRef = some sfi →
    fp.rawBoundsAt si.loopRef b.sym = some rawB →
    fp.curBoundsAt si.loopRef b.sym = some curB →
    ∀ d', d' ≠ si.dim → ∀ iv, rawB[d']? = some iv →
      intervalMentionsVar sa.loopVar iv = false ∧ curB[d']? = some iv
  slideDim_valid : ∀ sa sfi rawB curB,
    fp.base.findScope? si.loopRef = some sa →
    fp.findScopeFold? si.loopRef = some sfi →
    fp.rawBoundsAt si.loopRef b.sym = some rawB →
    fp.curBoundsAt si.loopRef b.sym = some curB →
    ∃ rawD curD, rawB[si.dim]? = some rawD ∧ curB[si.dim]? = some curD ∧
      SlideDimValid spec fp sa sfi si rawD curD

/-- Per-buffer folding & sliding invariant bundle in `FoldedValid`. -/
structure BufFoldValid (spec : PipelineSpec) (fp : FoldedPipeline)
    (b : BufferExpr) (bf : BufferFoldInfo) : Prop where
  sym_eq : bf.sym = b.sym
  foldFactors_len : bf.foldFactors.length = b.dims.length
  extOrConst_noFold : (b.sym ∈ spec.inputs ∨ b.sym ∈ spec.outputs ∨ b.constant.isSome = true) →
    ∀ (d : Nat) (fi : DimFoldInfo), bf.foldFactors[d]? = some (some fi) → False
  extOrConst_noSlide : (b.sym ∈ spec.inputs ∨ b.sym ∈ spec.outputs ∨ b.constant.isSome = true) →
    bf.slideInfo? = none
  noProducer_noSlide : (spec.findProducer? b.sym).isNone = true → bf.slideInfo? = none
  dimFold : ∀ (d : Nat) (fi : DimFoldInfo), bf.foldFactors[d]? = some (some fi) →
    DimFoldValid spec fp b bf d fi
  slideInfo : ∀ si, bf.slideInfo? = some si → SlideInfoValid spec fp b si

/-- Per-loop concurrency safety & ring-buffer separation invariants certified for `scheduleConcurrency`. -/
structure ScopeConcValid (spec : PipelineSpec) (fp : FoldedPipeline)
    (r : LoopRef) (sa : ScopeAnalysis) (sfi : ScopeFoldInfo) (sci : ScopeConcInfo) : Prop where
  ref_eq : sci.ref = r
  effectiveMaxWorkers_safe : ExprSafe (OkVarAtScope spec fp.base.resolved fp.base.sanitizer 0) sci.effectiveMaxWorkers
  effectiveMaxWorkers_eval : ∀ fnEnv env mw,
    evalPureInt fnEnv env sa.maxWorkers = .ok mw →
    ∃ mw', evalPureInt fnEnv env sci.effectiveMaxWorkers = .ok mw'
  mode_trichotomy :
    (sci.dataParallel = false ∧ sci.syncStages = 0 ∧ sci.effectiveMaxWorkers = .const 1 ∧
      sci.semSym? = none ∧ sci.semInitVar? = none) ∨
    (sci.dataParallel = true ∧ sci.syncStages = 0 ∧ sci.effectiveMaxWorkers = sa.maxWorkers ∧
      sci.semSym? = none ∧ sci.semInitVar? = none ∧ sfi.dataParallel = true) ∨
    (sci.dataParallel = false ∧ 2 ≤ sci.syncStages ∧
      sci.syncStages ≤ (fp.base.resolved.scopeItems r).length ∧
      sci.effectiveMaxWorkers = .const sci.syncStages ∧
      ∃ semSym initVar, sci.semSym? = some semSym ∧ sci.semInitVar? = some initVar ∧ semSym ≠ initVar)
  crops_noFold : isStaticSerial sci.effectiveMaxWorkers = false →
    ∀ buf dim, (buf, dim) ∈ fp.base.resolved.loopCrops r →
      ∀ d fi, fp.dimFoldAt buf d = some fi → ¬ spec.loops.Ancestor r fi.loopRef
  cropNodes_noDescFold : isStaticSerial sci.effectiveMaxWorkers = false →
    ∀ n ∈ loopCropNodes fp.base r, ∀ d fi, fp.dimFoldAt n.sym d = some fi →
      (sci.dataParallel = true → ¬ spec.loops.Ancestor r fi.loopRef) ∧
      (sci.dataParallel = false → fi.loopRef = r ∨ ¬ spec.loops.Ancestor r fi.loopRef)
  cropNodes_disjoint : isStaticSerial sci.effectiveMaxWorkers = false →
    ∀ n ∈ loopCropNodes fp.base r,
      (2 ≤ sci.syncStages ∧ ∃ si, fp.slideInfoOf n.sym = some si ∧ si.loopRef = r) ∨
      (∃ (rawB : BoxExpr) (d : Nat) (rawD : IntervalExpr), fp.rawBoundsAt r n.sym = some rawB ∧ rawB[d]? = some rawD ∧
        ∀ fnEnv parEnv stepVal lbLo lbHi,
          FoldIntEnv fp (spec.loops.parentOf r) parEnv →
          evalPureInt fnEnv parEnv sa.step = .ok stepVal → 0 < stepVal →
          evalPureInterval fnEnv parEnv sfi.loopBounds = .ok (some lbLo, some lbHi) →
          let envAt : Int → Env := fun x =>
            match sfi.origMinVar? with
            | some mv => (parEnv.set mv (.int lbLo)).set sa.loopVar (.int x)
            | none => parEnv.set sa.loopVar (.int x)
          ∀ x₁ x₂ rLo₁ rHi₁ rLo₂ rHi₂, x₁ + stepVal ≤ x₂ →
            evalPureInterval fnEnv (envAt x₁) rawD = .ok (some rLo₁, some rHi₁) →
            evalPureInterval fnEnv (envAt x₂) rawD = .ok (some rLo₂, some rHi₂) →
            rHi₁ < rLo₂)
  folded_ring_sep : 2 ≤ sci.syncStages →
    ∀ n ∈ loopCropNodes fp.base r, ∀ d fi, fp.dimFoldAt n.sym d = some fi → fi.loopRef = r →
      ∀ rawB curB, fp.rawBoundsAt r n.sym = some rawB → fp.curBoundsAt r n.sym = some curB →
        ∀ fnEnv parEnv stepVal lbLo lbHi,
          FoldIntEnv fp (spec.loops.parentOf r) parEnv →
          evalPureInt fnEnv parEnv sa.step = .ok stepVal → 0 < stepVal →
          evalPureInterval fnEnv parEnv sfi.loopBounds = .ok (some lbLo, some lbHi) →
          let envAt : Int → Env := fun x =>
            match sfi.origMinVar? with
            | some mv => (parEnv.set mv (.int lbLo)).set sa.loopVar (.int x)
            | none => parEnv.set sa.loopVar (.int x)
          ∀ (k₁ k₂ : Nat) eRaw₁ eCur₂ rLo₁ rHi₁ cLo₂ cHi₂,
            k₁ < k₂ → k₂ - k₁ < sci.syncStages →
            evalPureBox fnEnv (envAt (lbLo + (k₁ : Int) * stepVal)) rawB = .ok eRaw₁ →
            evalPureBox fnEnv (envAt (lbLo + (k₂ : Int) * stepVal)) curB = .ok eCur₂ →
            eRaw₁[d]? = some (some rLo₁, some rHi₁) →
            eCur₂[d]? = some (some cLo₂, some cHi₂) →
            ∀ x y : Int, rLo₁ ≤ x → x ≤ rHi₁ → cLo₂ ≤ y → y ≤ cHi₂ →
              x < y ∧ y - x < fi.factor ∧ slinkyMod x fi.factor ≠ slinkyMod y fi.factor

/-- Semantic invariant bundle certified for `slideAndFold`. -/
structure FoldedValid (spec : PipelineSpec) (fp : FoldedPipeline) : Prop where
  base_valid : AnalyzedValid spec fp.base
  nextVarId_ge : fp.base.nextVarId ≤ fp.nextVarId
  scopeFolds_len : fp.scopeFolds.length = spec.loops.size - 1
  scopeFolds_refs : ∀ k < fp.scopeFolds.length, ∃ sfi, fp.scopeFolds[k]? = some sfi ∧ sfi.ref = k + 1
  origMinVars_nodup : (fp.scopeFolds.filterMap (·.origMinVar?)).Nodup
  origMinVars_range : ∀ sfi ∈ fp.scopeFolds, ∀ mv, sfi.origMinVar? = some mv →
    fp.base.nextVarId ≤ mv.id ∧ mv.id < fp.nextVarId
  scopeFolds_complete : ∀ r, 1 ≤ r → r < spec.loops.size →
    ∃ sfi sa, fp.findScopeFold? r = some sfi ∧ fp.base.findScope? r = some sa ∧
      ScopeFoldValid spec fp r sfi
  scopeConcs_len : fp.scopeConcs.length = spec.loops.size - 1
  scopeConcs_refs : ∀ k < fp.scopeConcs.length, ∃ sci, fp.scopeConcs[k]? = some sci ∧ sci.ref = k + 1
  scopeConcs_complete : ∀ r, 1 ≤ r → r < spec.loops.size →
    ∃ sa sfi sci, fp.base.findScope? r = some sa ∧ fp.findScopeFold? r = some sfi ∧
      fp.findScopeConc? r = some sci ∧ ScopeConcValid spec fp r sa sfi sci
  semVars_nodup : (fp.scopeConcs.flatMap fun sc => sc.semSym?.toList ++ sc.semInitVar?.toList).Nodup
  semVars_range : ∀ sc ∈ fp.scopeConcs, ∀ v ∈ sc.semSym?.toList ++ sc.semInitVar?.toList,
    fp.base.nextVarId ≤ v.id ∧ v.id < fp.nextVarId
  semVars_disjoint_origMinVars : ∀ sc ∈ fp.scopeConcs, ∀ v ∈ sc.semSym?.toList ++ sc.semInitVar?.toList,
    ∀ sfi ∈ fp.scopeFolds, ∀ mv, sfi.origMinVar? = some mv → mv.id < v.id
  bounds_complete : ∀ r < spec.loops.size, ∀ b ∈ spec.buffers,
    ∃ rawB curB, fp.rawBoundsAt r b.sym = some rawB ∧ fp.curBoundsAt r b.sym = some curB ∧
      rawB.length = b.dims.length ∧ curB.length = b.dims.length ∧
      BoxSafe (OkVarAtFoldScope fp r) rawB ∧ BoxSafe (OkVarAtFoldScope fp r) curB ∧
      (b.sym ∉ spec.inputs → isBoundedBox rawB = true ∧ isBoundedBox curB = true)
  bounds_rel_parent : ∀ r, 1 ≤ r → r < spec.loops.size →
    ∀ sa sfi, fp.base.findScope? r = some sa → fp.findScopeFold? r = some sfi →
      ∀ b ∈ spec.buffers, ∀ parRaw parCur rawB curB,
        fp.rawBoundsAt (spec.loops.parentOf r) b.sym = some parRaw →
        fp.curBoundsAt (spec.loops.parentOf r) b.sym = some parCur →
        fp.rawBoundsAt r b.sym = some rawB →
        fp.curBoundsAt r b.sym = some curB →
        ScopeBoundsFoldRel spec fp r sa b parRaw parCur rawB curB
  bufFolds_map : fp.bufFolds.map (·.sym) = spec.buffers.map (·.sym)
  bufFolds_valid : ∀ b ∈ spec.buffers, ∃ bf, fp.findBufFold? b.sym = some bf ∧
    BufFoldValid spec fp b bf

/-- Direct `ScopeConcValid` lookup when `fp.findScopeConc? r = some sci` is already known. -/
theorem FoldedValid.scopeConcValid {spec : PipelineSpec} {fp : FoldedPipeline}
    (hf : FoldedValid spec fp) {r : LoopRef} (hr1 : 1 ≤ r) (hrLt : r < spec.loops.size)
    {sa : ScopeAnalysis} {sfi : ScopeFoldInfo} {sci : ScopeConcInfo}
    (hsa : fp.base.findScope? r = some sa) (hsfi : fp.findScopeFold? r = some sfi)
    (hsci : fp.findScopeConc? r = some sci) :
    ScopeConcValid spec fp r sa sfi sci := by
  obtain ⟨sa', sfi', sci', hsa', hsfi', hsci', hscv⟩ := hf.scopeConcs_complete r hr1 hrLt
  rw [hsa'] at hsa; cases hsa; rw [hsfi'] at hsfi; cases hsfi; rw [hsci'] at hsci; cases hsci; exact hscv

/-- Any semaphore variable allocated by `scheduleConcurrency` is strictly outside `OkVarAtFoldScope fp r`. -/
theorem FoldedValid.semVar_not_okVarAtFoldScope {spec : PipelineSpec} {fp : FoldedPipeline}
    (hf : FoldedValid spec fp) {sc : ScopeConcInfo} (hsc : sc ∈ fp.scopeConcs)
    {v : Var} (hvMem : v ∈ sc.semSym?.toList ++ sc.semInitVar?.toList) {r : LoopRef} :
    ¬ OkVarAtFoldScope fp r v := by
  intro hOk
  obtain ⟨hGeBase, _⟩ := hf.semVars_range sc hsc v hvMem
  rcases hOk with hScope | ⟨a, sfi, mv, _, _, hFind, hOmv, rfl⟩
  · have hLt := hScope.1
    have hLe := hf.base_valid.san_next_le
    omega
  · have hLt := hf.semVars_disjoint_origMinVars sc hsc v hvMem sfi (List.mem_of_find?_eq_some hFind) v hOmv
    omega

/-- Direct `ScopeFoldValid` lookup when `fp.findScopeFold? r = some sfi` is already known. -/
theorem FoldedValid.scopeFoldValid {spec : PipelineSpec} {fp : FoldedPipeline}
    (hf : FoldedValid spec fp) {r : LoopRef} (hr1 : 1 ≤ r) (hrLt : r < spec.loops.size)
    {sfi : ScopeFoldInfo} (hsfi : fp.findScopeFold? r = some sfi) :
    ScopeFoldValid spec fp r sfi := by
  obtain ⟨sfi', _, hsfi', _, hsfv⟩ := hf.scopeFolds_complete r hr1 hrLt
  rw [hsfi'] at hsfi; cases hsfi; exact hsfv

/-- Direct `BufFoldValid` lookup when `fp.findBufFold? b.sym = some bf` is already known. -/
theorem FoldedValid.bufFoldValid {spec : PipelineSpec} {fp : FoldedPipeline}
    (hf : FoldedValid spec fp) {b : BufferExpr} (hb : b ∈ spec.buffers)
    {bf : BufferFoldInfo} (hbf : fp.findBufFold? b.sym = some bf) :
    BufFoldValid spec fp b bf := by
  obtain ⟨bf', hbf', hbfv⟩ := hf.bufFolds_valid b hb
  rw [hbf'] at hbf; cases hbf; exact hbfv

/-- Direct `SlideInfoValid` lookup from `fp.slideInfoOf b.sym = some si`. -/
theorem FoldedValid.slideInfoValid {spec : PipelineSpec} {fp : FoldedPipeline}
    (hf : FoldedValid spec fp) {b : BufferExpr} (hb : b ∈ spec.buffers)
    {si : SlideInfo} (hsi : fp.slideInfoOf b.sym = some si) :
    SlideInfoValid spec fp b si := by
  obtain ⟨bf, hbf, hbfv⟩ := hf.bufFolds_valid b hb
  unfold FoldedPipeline.slideInfoOf at hsi
  rw [hbf] at hsi
  exact hbfv.slideInfo si hsi

/-- Direct `DimFoldValid` lookup from `fp.dimFoldAt b.sym d = some fi`. -/
theorem FoldedValid.dimFoldValid {spec : PipelineSpec} {fp : FoldedPipeline}
    (hf : FoldedValid spec fp) {b : BufferExpr} (hb : b ∈ spec.buffers)
    {d : Nat} {fi : DimFoldInfo} (hfi : fp.dimFoldAt b.sym d = some fi) :
    ∃ bf, fp.findBufFold? b.sym = some bf ∧ DimFoldValid spec fp b bf d fi := by
  obtain ⟨bf, hbf, hbfv⟩ := hf.bufFolds_valid b hb
  unfold FoldedPipeline.dimFoldAt at hfi
  rw [hbf] at hfi
  cases hget : bf.foldFactors[d]? with
  | none => simp [hget] at hfi
  | some opt =>
    cases opt with
    | none => simp [hget] at hfi
    | some fi' =>
      simp only [hget, Option.bind_some, id_eq, Option.some.injEq] at hfi
      subst hfi
      exact ⟨bf, hbf, hbfv.dimFold d fi' hget⟩

/-! ### Foundational Helper Lemmas for Stage 3a Proofs -/

/-- Tree comparability: two ancestors `a ≤ b` of the same node `x` satisfy `Ancestor a b`. -/
theorem LoopNest.Ancestor_of_common_desc {nest : LoopNest} (hwf : nest.TreeWellFormed) :
    ∀ {x a b : LoopRef}, x < nest.size →
      nest.Ancestor a x → nest.Ancestor b x → a ≤ b → nest.Ancestor a b := by
  intro x
  induction x using Nat.strongRecOn with
  | ind x ih =>
    intro a b hx ha hb hle
    by_cases hbx : b = x
    · subst hbx; exact ha
    · have hax : a ≠ x := by
        intro hEq; subst hEq
        have hblt := LoopNest.Ancestor_le hwf hx hb
        exact hbx (Nat.le_antisymm hblt hle)
      have hx0 : x ≠ 0 := by
        intro hx0; subst hx0
        have := LoopNest.Ancestor_le hwf hx hb
        exact hbx (Nat.le_zero.mp this)
      have hParLt : nest.parentOf x < x := LoopNest.parentOf_lt hwf hx0 hx
      have haP := (LoopNest.Ancestor_parentOf_of_ne hax ha).2
      have hbP := (LoopNest.Ancestor_parentOf_of_ne hbx hb).2
      exact ih (nest.parentOf x) hParLt (Nat.lt_trans hParLt hx) haP hbP hle

@[slinky_safe]
theorem okVarAtFoldScope_mono {spec : PipelineSpec} {fp : FoldedPipeline}
    (hspec : fp.base.spec = spec) {a b : LoopRef} (hab : spec.loops.Ancestor a b)
    {v : Var} (hv : OkVarAtFoldScope fp a v) : OkVarAtFoldScope fp b v := by
  rcases hv with hBase | ⟨r, sfi, mv, hr1, hra, hFind, hOmv, hEq⟩
  · exact Or.inl (okVarAtScope_mono (hspec ▸ hab) hBase)
  · exact Or.inr ⟨r, sfi, mv, hr1, LoopNest.Ancestor.trans hra (hspec ▸ hab), hFind, hOmv, hEq⟩

theorem okVarWithOMV_mono {ap : AnalyzedPipeline} {a b : LoopRef}
    (hab : ap.spec.loops.Ancestor a b) {omvs₁ omvs₂ : List (LoopRef × Var)}
    (hSub : ∀ p ∈ omvs₁, p ∈ omvs₂) {v : Var}
    (hv : OkVarWithOMV ap a omvs₁ v) : OkVarWithOMV ap b omvs₂ v := by
  rcases hv with hBase | ⟨r, mv, hMem, hra, hEq⟩
  · exact Or.inl (okVarAtScope_mono hab hBase)
  · exact Or.inr ⟨r, mv, hSub _ hMem, LoopNest.Ancestor.trans hra hab, hEq⟩

theorem exprAlwaysInt_imp {ap : AnalyzedPipeline} {r : LoopRef}
    {omvs : List (LoopRef × Var)} {e : Expr}
    (hnb : exprHasNoBufField e = true) (hAI : exprAlwaysInt ap r omvs e = true)
    {v : Var} (hm : exprMentionsVar v e = true) :
    isAlwaysIntVar ap r omvs v = true := by
  by_contra hFalse
  have hF : isAlwaysIntVar ap r omvs v = false := by
    cases h : isAlwaysIntVar ap r omvs v <;> simp_all
  have hUses := exprMentionsVar_imp_usesVarPred (p := fun w => !isAlwaysIntVar ap r omvs w)
    (by simp [hF]) e hnb hm
  simp [exprAlwaysInt, hUses] at hAI

theorem isAlwaysIntVar_imp_okVar {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap) {r : LoopRef} (hr : r < spec.loops.size)
    {omvs : List (LoopRef × Var)} {v : Var}
    (hAI : isAlwaysIntVar ap r omvs v = true) :
    OkVarWithOMV ap r omvs v := by
  have hv := ha.resolved_valid
  have hspec := ha.spec_eq
  unfold isAlwaysIntVar at hAI
  simp only [Bool.or_eq_true, decide_eq_true_eq, List.any_eq_true, Bool.and_eq_true, beq_iff_eq] at hAI
  rcases hAI with ((⟨hArg, _⟩ | ⟨p, hp, hpEq⟩) | ⟨i, hi, hAncB, hLvEq⟩) | ⟨⟨a, mv⟩, hMem, hAncB, hMvEq⟩
  · subst hspec
    left
    have hLt := mem_args_le_specMaxVarId hArg
    have hBase := hv.baseVarId_eq
    have hNext := hv.nextVarId_eq
    have hSanInit := ha.san_init
    have hSanLe := ha.san_wf.init_le
    have hNotBuf : v ∉ ap.spec.buffers.map (·.sym) := by
      intro hm
      obtain ⟨b, hb, hbEq⟩ := List.mem_map.mp hm
      exact (hv.buffers_disjoint_args_lets b hb).1 (hbEq ▸ hArg)
    exact ⟨by unfold LoopNest.size at hNext; omega, hNotBuf, Or.inl (by omega)⟩
  · subst hpEq
    subst hspec
    left
    have hBounds := ha.san_wf.repl_bounds p hp
    have hNext := hv.nextVarId_eq
    have hSanInit := ha.san_init
    have hNotBuf : p.1 ∉ ap.spec.buffers.map (·.sym) := by
      intro hm
      obtain ⟨b, hb, hbEq⟩ := List.mem_map.mp hm
      have hbLe : b.sym.id ≤ specMaxVarId ap.spec := by
        have h1 := mem_buffers_le_specMaxVarId hb
        unfold bufferExprMaxVarId at h1
        omega
      rw [hbEq] at hbLe
      have hSzPos : 0 < ap.spec.loops.size := Nat.succ_pos _
      omega
    exact okVarAtScope_of_sanitized ha.san_wf ha.san_init hBounds.2.1 hNotBuf (Or.inr ⟨p.2, hp⟩)
  · subst hLvEq
    subst hspec
    left
    rw [List.mem_range] at hi
    have hAnc : ap.spec.loops.Ancestor (i + 1) r :=
      (LoopNest.isAncestor_iff_Ancestor hv.tree_wf hr).mp hAncB
    have hLt : i + 1 < ap.spec.loops.size := by
      have hSz : ap.spec.loops.size = ap.spec.loops.loops.length + 1 := rfl
      omega
    exact okVarAtScope_mono hAnc (okVarAtScope_loopVar hv ha.san_wf ha.san_init (Nat.succ_pos i) hLt)
  · subst hMvEq
    right
    have hAnc : ap.spec.loops.Ancestor a r :=
      (LoopNest.isAncestor_iff_Ancestor (hspec ▸ hv.tree_wf) (hspec ▸ hr)).mp hAncB
    exact ⟨a, mv, hMem, hAnc, rfl⟩

theorem isAlwaysIntVar_imp_intEnv {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap) {r : LoopRef} (hr : r < spec.loops.size)
    {omvs : List (LoopRef × Var)} {env : Env} (hEnv : IntEnvWithOMV ap r omvs env)
    {v : Var} (hAI : isAlwaysIntVar ap r omvs v = true) :
    ∃ val : Int, env v = some (.int val) := by
  have hv := ha.resolved_valid
  have hspec := ha.spec_eq
  unfold isAlwaysIntVar at hAI
  simp only [Bool.or_eq_true, decide_eq_true_eq, List.any_eq_true, Bool.and_eq_true, beq_iff_eq,
    Bool.not_eq_true', List.any_eq_false] at hAI
  rcases hAI with ((⟨hArg, hNotLet⟩ | ⟨p, hp, hpEq⟩) | ⟨i, hi, hAncB, hLvEq⟩) | ⟨⟨a, mv⟩, hMem, hAncB, hMvEq⟩
  · refine hEnv.1 v hArg fun hm => ?_
    obtain ⟨p, hp, hpEq⟩ := List.mem_map.mp hm
    exact hNotLet p hp hpEq
  · exact hpEq ▸ hEnv.2.1 p hp
  · subst hLvEq
    have hAnc : ap.spec.loops.Ancestor (i + 1) r :=
      (LoopNest.isAncestor_iff_Ancestor (hspec ▸ hv.tree_wf) (hspec ▸ hr)).mp hAncB
    exact hEnv.2.2.1 (i + 1) (Nat.succ_pos i) hAnc
  · subst hMvEq
    have hAnc : ap.spec.loops.Ancestor a r :=
      (LoopNest.isAncestor_iff_Ancestor (hspec ▸ hv.tree_wf) (hspec ▸ hr)).mp hAncB
    exact hEnv.2.2.2 a mv hMem hAnc

theorem evalPureInt_total_of_alwaysInt {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap) {r : LoopRef} (hr : r < spec.loops.size)
    {omvs : List (LoopRef × Var)} {fnEnv : PureExprEnv} {env : Env}
    (hEnv : IntEnvWithOMV ap r omvs env) {e : Expr}
    (hT : isTotalArithExpr e = true) (hAI : exprAlwaysInt ap r omvs e = true) :
    ∃ val : Int, evalPureInt fnEnv env e = .ok val :=
  evalPureInt_total_of_intEnv hT fun _ hm =>
    isAlwaysIntVar_imp_intEnv ha hr hEnv (exprAlwaysInt_imp (isTotalArithExpr_noBufField hT) hAI hm)

theorem evalPureInterval_total_of_alwaysInt {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap) {r : LoopRef} (hr : r < spec.loops.size)
    {omvs : List (LoopRef × Var)} {fnEnv : PureExprEnv} {env : Env}
    (hEnv : IntEnvWithOMV ap r omvs env) {iv : IntervalExpr}
    (hT : isTotalArithInterval iv = true) (hAI : intervalAlwaysInt ap r omvs iv = true) :
    ∃ lo hi : Int, evalPureInterval fnEnv env iv = .ok (some lo, some hi) := by
  cases hMin : iv.min with
  | none => simp [isTotalArithInterval, hMin] at hT
  | some loE =>
    cases hMax : iv.max with
    | none => simp [isTotalArithInterval, hMin, hMax] at hT
    | some hiE =>
      simp only [isTotalArithInterval, hMin, hMax, Bool.and_eq_true] at hT
      simp only [intervalAlwaysInt, hMin, hMax, Bool.and_eq_true] at hAI
      obtain ⟨lo, hlo⟩ := evalPureInt_total_of_alwaysInt (fnEnv := fnEnv) ha hr hEnv hT.1 hAI.1
      obtain ⟨hi, hhi⟩ := evalPureInt_total_of_alwaysInt (fnEnv := fnEnv) ha hr hEnv hT.2 hAI.2
      exact ⟨lo, hi, by simp [evalPureInterval, hMin, hMax, hlo, hhi, Except.map, bind, Except.bind]⟩

theorem exprSafe_of_total_alwaysInt {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap) {r : LoopRef} (hr : r < spec.loops.size)
    {omvs : List (LoopRef × Var)} {e : Expr}
    (hT : isTotalArithExpr e = true) (hAI : exprAlwaysInt ap r omvs e = true) :
    ExprSafe (OkVarWithOMV ap r omvs) e :=
  ⟨isTotalArithExpr_isPure hT, isTotalArithExpr_noBufField hT,
   fun _ hm => isAlwaysIntVar_imp_okVar ha hr (exprAlwaysInt_imp (isTotalArithExpr_noBufField hT) hAI hm)⟩

/-! ### `BufferFoldInfo` List Helpers -/

theorem updateBufFold_map_sym (bfs : List BufferFoldInfo) (sym : Var)
    (upd : BufferFoldInfo → BufferFoldInfo) (hPres : ∀ bf, (upd bf).sym = bf.sym) :
    (updateBufFold bfs sym upd).map (·.sym) = bfs.map (·.sym) := by
  induction bfs with
  | nil => rfl
  | cons bf rest ih =>
    simp only [updateBufFold, List.map_cons] at ih ⊢
    congr 1
    split <;> [exact hPres bf; rfl]

theorem findBufFoldList?_eq_some_iff {bfs : List BufferFoldInfo}
    (hnd : (bfs.map (·.sym)).Nodup) {sym : Var} {bf : BufferFoldInfo} :
    findBufFoldList? bfs sym = some bf ↔ bf ∈ bfs ∧ bf.sym = sym :=
  list_find?_eq_some_of_nodup_key (key := BufferFoldInfo.sym) hnd

@[slinky_frame]
theorem findBufFoldList?_update_self {bfs : List BufferFoldInfo}
    (hnd : (bfs.map (·.sym)).Nodup) {sym : Var} {bf : BufferFoldInfo}
    (hFind : findBufFoldList? bfs sym = some bf)
    (upd : BufferFoldInfo → BufferFoldInfo) (hPres : ∀ x, (upd x).sym = x.sym) :
    findBufFoldList? (updateBufFold bfs sym upd) sym = some (upd bf) := by
  have hnd' : ((updateBufFold bfs sym upd).map (·.sym)).Nodup := by
    rw [updateBufFold_map_sym bfs sym upd hPres]; exact hnd
  rw [findBufFoldList?_eq_some_iff hnd']
  obtain ⟨hMem, hSym⟩ := (findBufFoldList?_eq_some_iff hnd).mp hFind
  refine ⟨List.mem_map.mpr ⟨bf, hMem, by simp [hSym]⟩, (hPres bf).trans hSym⟩

@[slinky_frame, grind =]
theorem findBufFoldList?_update_ne {bfs : List BufferFoldInfo}
    (hnd : (bfs.map (·.sym)).Nodup) {sym sym' : Var} (hne : sym' ≠ sym)
    (upd : BufferFoldInfo → BufferFoldInfo) (hPres : ∀ x, (upd x).sym = x.sym) :
    findBufFoldList? (updateBufFold bfs sym upd) sym' = findBufFoldList? bfs sym' := by
  induction bfs with
  | nil => rfl
  | cons x rest ih =>
    simp only [List.map_cons, List.nodup_cons] at hnd
    simp only [updateBufFold, List.map_cons, findBufFoldList?, List.find?_cons]
    by_cases hx : x.sym = sym
    · rw [beq_iff_eq.mpr hx]; simp only [↓reduceIte, hPres x, beq_false_of_ne (hx ▸ hne.symm)]
      exact ih hnd.2
    · rw [beq_false_of_ne hx]; simp only [Bool.false_eq_true, ↓reduceIte]
      by_cases hx' : x.sym = sym'
      · simp [hx']
      · simp only [beq_false_of_ne hx']; exact ih hnd.2

theorem setDimFoldList_map_sym (bfs : List BufferFoldInfo) (sym : Var) (d : Nat) (fi : DimFoldInfo) :
    (setDimFoldList bfs sym d fi).map (·.sym) = bfs.map (·.sym) :=
  updateBufFold_map_sym bfs sym _ (fun _ => rfl)

@[slinky_frame]
theorem setDimFoldList_find_self {bfs : List BufferFoldInfo} (hnd : (bfs.map (·.sym)).Nodup)
    {sym : Var} {bf : BufferFoldInfo} (hFind : findBufFoldList? bfs sym = some bf)
    (d : Nat) (fi : DimFoldInfo) :
    findBufFoldList? (setDimFoldList bfs sym d fi) sym =
      some { bf with foldFactors := bf.foldFactors.set d (some fi) } :=
  findBufFoldList?_update_self hnd hFind _ (fun _ => rfl)

@[slinky_frame, grind =]
theorem setDimFoldList_find_ne {bfs : List BufferFoldInfo} (hnd : (bfs.map (·.sym)).Nodup)
    {sym sym' : Var} (hne : sym' ≠ sym) (d : Nat) (fi : DimFoldInfo) :
    findBufFoldList? (setDimFoldList bfs sym d fi) sym' = findBufFoldList? bfs sym' :=
  findBufFoldList?_update_ne hnd hne _ (fun _ => rfl)

theorem setSlideInfoList_map_sym (bfs : List BufferFoldInfo) (sym : Var) (si : SlideInfo) :
    (setSlideInfoList bfs sym si).map (·.sym) = bfs.map (·.sym) :=
  updateBufFold_map_sym bfs sym _ (fun _ => rfl)

@[slinky_frame]
theorem setSlideInfoList_find_self {bfs : List BufferFoldInfo} (hnd : (bfs.map (·.sym)).Nodup)
    {sym : Var} {bf : BufferFoldInfo} (hFind : findBufFoldList? bfs sym = some bf)
    (si : SlideInfo) :
    findBufFoldList? (setSlideInfoList bfs sym si) sym =
      some { bf with slideInfo? := some si } :=
  findBufFoldList?_update_self hnd hFind _ (fun _ => rfl)

@[slinky_frame, grind =]
theorem setSlideInfoList_find_ne {bfs : List BufferFoldInfo} (hnd : (bfs.map (·.sym)).Nodup)
    {sym sym' : Var} (hne : sym' ≠ sym) (si : SlideInfo) :
    findBufFoldList? (setSlideInfoList bfs sym si) sym' = findBufFoldList? bfs sym' :=
  findBufFoldList?_update_ne hnd hne _ (fun _ => rfl)

end Slinky.Builder
