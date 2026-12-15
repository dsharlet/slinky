/-
Stage 3a of verified DAG-based `build_pipeline`: sliding-window bounds tightening and
ring-buffer storage folding (`slideAndFold : AnalyzedPipeline → Except BuildError FoldedPipeline`).

Mirrors the sliding-window and storage-folding analysis in `analyze_loop` of
`slinky/builder/pipeline.cc`, producing `FoldedPipeline` with verified `FoldedValid` invariants
for Stage 4 (`Emit`) and `Soundness`.
-/

module

public import Slinky.Core.Var
public import Slinky.Core.Expr
public import Slinky.Core.Arithmetic
public import Slinky.Input.IR
public import Slinky.Correctness
public import Slinky.Builder.Fresh
public import Slinky.Builder.Bounds
public import Slinky.Builder.Resolve
public import Slinky.Builder.Analyze
public import Slinky.Builder.Affine

@[expose] public section

namespace Slinky.Builder

/-! ### Stage 3a Data Structures -/

/-- Per-dimension folding decision produced by Stage 3a (`SlideFold`). -/
structure DimFoldInfo where
  /-- Positive constant fold factor (`factor > 0`). -/
  factor  : Int
  /-- Overlap extent across consecutive iterations (used by Layer 5 pipelined worker scaling). -/
  overlap : Int
  /-- Scope where this dimension's extent is bounded by `factor` (`storeAt` for static user
      folds, or a loop `r ≥ 1` strictly inside `storeAt` where all consumers execute inside `r`). -/
  loopRef : LoopRef
  deriving Repr, DecidableEq

/-- Per-buffer sliding decision produced by Stage 3a (`SlideFold`). -/
structure SlideInfo where
  /-- Loop `r ≥ 1` where this buffer is slid. -/
  loopRef : LoopRef
  /-- Dimension index along which this buffer is slid. -/
  dim     : Nat
  deriving Repr, DecidableEq

/-- Per-loop sliding/folding overlay on top of Stage 2 `ScopeAnalysis`. -/
structure ScopeFoldInfo where
  ref            : LoopRef
  origLoopBounds : IntervalExpr
  /-- Possibly warmup-shifted loop bounds (`loopBounds.min ≤ origLoopBounds.min`, `max` unchanged). -/
  loopBounds     : IntervalExpr
  /-- Fresh `let` variable binding `loopBounds.min` outside the loop when fallback sliding is used. -/
  origMinVar?    : Option Var
  /-- `false` if any buffer slid in this loop (used by Layer 5 concurrency). -/
  dataParallel   : Bool
  /-- Un-slid consumer-demand bounds inside `ref` (clamped to parent `rawBounds`). -/
  rawBounds      : List (Var × BoxExpr)
  /-- Slid production bounds inside `ref` (used by `emitLoopCrops` and downstream propagation). -/
  curBounds      : List (Var × BoxExpr)
  deriving Repr

/-- Per-buffer folding & sliding overlay on top of Stage 2 `BufferNode`. -/
structure BufferFoldInfo where
  sym         : Var
  foldFactors : List (Option DimFoldInfo)
  slideInfo?  : Option SlideInfo
  deriving Repr

/-- Complete Stage 3a output passed to Stage 4 (`Emit`). -/
structure FoldedPipeline where
  base       : AnalyzedPipeline
  scopeFolds : List ScopeFoldInfo
  bufFolds   : List BufferFoldInfo
  nextVarId  : Nat

namespace FoldedPipeline

def findScopeFold? (fp : FoldedPipeline) (r : LoopRef) : Option ScopeFoldInfo :=
  fp.scopeFolds.find? (fun sf => sf.ref == r)

def findBufFold? (fp : FoldedPipeline) (sym : Var) : Option BufferFoldInfo :=
  fp.bufFolds.find? (fun bf => bf.sym == sym)

/-- Un-slid consumer-demand bounds of buffer `sym` at scope `r` (`0` = root). -/
def rawBoundsAt (fp : FoldedPipeline) (r : LoopRef) (sym : Var) : Option BoxExpr :=
  if r == 0 then getBoxAssoc fp.base.rootBounds sym
  else (fp.findScopeFold? r).bind (fun sf => getBoxAssoc sf.rawBounds sym)

/-- Slid production bounds of buffer `sym` at scope `r` (`0` = root). -/
def curBoundsAt (fp : FoldedPipeline) (r : LoopRef) (sym : Var) : Option BoxExpr :=
  if r == 0 then getBoxAssoc fp.base.rootBounds sym
  else (fp.findScopeFold? r).bind (fun sf => getBoxAssoc sf.curBounds sym)

/-- Possibly warmup-shifted loop bounds for loop `r ≥ 1`. -/
def loopBoundsAt (fp : FoldedPipeline) (r : LoopRef) : Option IntervalExpr :=
  (fp.findScopeFold? r).map (·.loopBounds)

/-- Optional `origMinVar` bound outside loop `r ≥ 1`. -/
def origMinVarAt (fp : FoldedPipeline) (r : LoopRef) : Option Var :=
  (fp.findScopeFold? r).bind (·.origMinVar?)

/-- Fold info for dimension `d` of buffer `sym`, if folded. -/
def dimFoldAt (fp : FoldedPipeline) (sym : Var) (d : Nat) : Option DimFoldInfo :=
  (fp.findBufFold? sym).bind fun bf => (bf.foldFactors[d]?).bind id

/-- Slide info for buffer `sym`, if slid. -/
def slideInfoOf (fp : FoldedPipeline) (sym : Var) : Option SlideInfo :=
  (fp.findBufFold? sym).bind (·.slideInfo?)

end FoldedPipeline

/-! ### Helper Predicates & Association Utilities -/

def isZeroConst : Expr → Bool
  | .const 0 => true
  | _ => false

def isStaticSerial : Expr → Bool
  | .const 1 => true
  | _ => false

def intervalMentionsVar (v : Var) (iv : IntervalExpr) : Bool :=
  (iv.min.map (exprMentionsVar v)).getD false ||
  (iv.max.map (exprMentionsVar v)).getD false

def boxMentionsVar (v : Var) (box : BoxExpr) : Bool :=
  box.any (intervalMentionsVar v)

def boxMentionsVarExcept (v : Var) (skipDim : Nat) (box : BoxExpr) : Bool :=
  (box.zipIdx).any fun (iv, d) => d != skipDim && intervalMentionsVar v iv

/-- Decidable check that variable `v` is guaranteed to be bound to a `.int` value in every
    simulation state at scope `r` (either in `spec.args`, in `sanitizer.replacements`, an
    ancestor loop variable, or an ancestor `origMinVar`). -/
def isAlwaysIntVar (ap : AnalyzedPipeline) (r : LoopRef) (origMinVars : List (LoopRef × Var))
    (v : Var) : Bool :=
  (v ∈ ap.spec.args && !(ap.spec.lets.any fun p => p.1 == v)) ||
  ap.sanitizer.replacements.any (fun p => p.1 == v) ||
  (List.range (ap.spec.loops.size - 1)).any (fun i =>
    let a : LoopRef := i + 1
    ap.spec.loops.isAncestor a r && ap.resolved.loopVar a == v) ||
  origMinVars.any (fun (a, mv) => ap.spec.loops.isAncestor a r && mv == v)

/-- Check that every variable mentioned in `e` satisfies `isAlwaysIntVar ap r origMinVars`. -/
def exprAlwaysInt (ap : AnalyzedPipeline) (r : LoopRef) (origMinVars : List (LoopRef × Var))
    (e : Expr) : Bool :=
  !exprUsesVarPred (fun v => !isAlwaysIntVar ap r origMinVars v) e

def intervalAlwaysInt (ap : AnalyzedPipeline) (r : LoopRef) (origMinVars : List (LoopRef × Var))
    (iv : IntervalExpr) : Bool :=
  (match iv.min with | some e => exprAlwaysInt ap r origMinVars e | none => true) &&
  (match iv.max with | some e => exprAlwaysInt ap r origMinVars e | none => true)

/-- Check whether every consumer of `sym` in `spec.funcs` executes inside loop `r`. -/
def allConsumersInLoop (ap : AnalyzedPipeline) (r : LoopRef) (sym : Var) : Bool :=
  !(sym ∈ ap.spec.outputs) &&
  ap.spec.funcs.all fun g =>
    !(g.inputs.any (fun inp => inp.buffer == sym)) ||
    ap.spec.loops.isAncestor r (ap.resolved.computeAt g.id)

/-- Update `BufferFoldInfo` for `sym` in `bufFolds`. -/
def updateBufFold (bufFolds : List BufferFoldInfo) (sym : Var)
    (upd : BufferFoldInfo → BufferFoldInfo) : List BufferFoldInfo :=
  bufFolds.map fun bf => if bf.sym == sym then upd bf else bf

def findBufFoldList? (bufFolds : List BufferFoldInfo) (sym : Var) : Option BufferFoldInfo :=
  bufFolds.find? (fun bf => bf.sym == sym)

def setDimFoldList (bufFolds : List BufferFoldInfo) (sym : Var) (d : Nat)
    (fi : DimFoldInfo) : List BufferFoldInfo :=
  updateBufFold bufFolds sym fun bf =>
    { bf with foldFactors := bf.foldFactors.set d (some fi) }

def setSlideInfoList (bufFolds : List BufferFoldInfo) (sym : Var)
    (si : SlideInfo) : List BufferFoldInfo :=
  updateBufFold bufFolds sym fun bf =>
    { bf with slideInfo? := some si }

/-- Extract a user-specified constant positive `foldFactor` on `de`, if any. -/
def userConstFoldFactor? (sym : Var) (d : Nat) (de : DimExpr) : Option Int :=
  if isDefaultDimFold sym d de.foldFactor then none
  else
    match de.foldFactor with
    | some (.const k) => if k > 0 then some k else none
    | _ => none

/-! ### Stage 3a Algorithm: Top-Down Sliding & Storage Folding -/

/-- Mutable fold state threaded across `sched.loopFuncs r` inside a single loop `r ≥ 1`. -/
structure LoopFoldState where
  rawMap        : List (Var × BoxExpr)
  curMap        : List (Var × BoxExpr)
  reqInL        : List (Var × BoxExpr)
  bufFolds      : List BufferFoldInfo
  curShift      : Int
  origMinVar?   : Option Var
  nextVarId     : Nat
  dataParallel  : Bool
  deferredFolds : List (Var × Nat × Int)

/-- Whether `sym`'s producer is an unpadded copy (`.copy _ false`), which may leave
    uncovered coordinates unwritten and therefore cannot safely reuse ring-buffer slots
    across loop iterations before `undef` relational semantics are introduced. -/
def isUnpaddedCopyProducer (ap : AnalyzedPipeline) (sym : Var) : Bool :=
  match ap.spec.findProducer? sym with
  | some f => match f.kind with | .copy _ false => true | _ => false
  | none => false

/-- Whether buffer `sym` is eligible for sliding or folding at loop `r` (strictly inside
    its `storeAt`, non-zero `elemSize`, internal, not produced by an unpadded copy, and not
    already slid at a strict ancestor). -/
def isSlideFoldCandidate (ap : AnalyzedPipeline) (r : LoopRef) (bufFolds : List BufferFoldInfo)
    (sym : Var) : Bool :=
  let par := ap.spec.loops.parentOf r
  match ap.findNode? sym with
  | some n =>
    !n.isInput && !n.isOutput && !n.isConstant &&
    !isZeroConst n.elemSize &&
    !isUnpaddedCopyProducer ap sym &&
    ap.spec.loops.isAncestor n.storeAt par &&
    match findBufFoldList? bufFolds sym with
    | some bf => bf.slideInfo?.isNone
    | none => false
  | none => false

/-- Check `can_slide` soundness guard for sliding `sym` (produced by `f`) along dim `d` in `lv`:
    no other dim of `sym` and no dim of any sibling output of `f` may depend on `lv`. -/
def canSlideOutput (f : Func) (lv : Var) (sym : Var) (d : Nat) (rawMap : List (Var × BoxExpr))
    (rawB : BoxExpr) : Bool :=
  !boxMentionsVarExcept lv d rawB &&
  f.outputs.all fun sib =>
    if sib.buffer == sym then true
    else
      match getBoxAssoc rawMap sib.buffer with
      | some sibRaw => !boxMentionsVar lv sibRaw
      | none => false

/-- Guard ensuring that sliding `sym` at loop `r` is backed by unconditional computation of
    `curBoundsAt r sym` on every iteration of `r`: either `f` executes directly at `r`, or
    `sym` escapes `f`'s direct child loop `c` inside `r` (so `c` tiles `sym` and covers all
    of `curBoundsAt r sym`). -/
def producerComputesFullCurAt (ap : AnalyzedPipeline) (r : LoopRef) (f : Func) (sym : Var) : Bool :=
  (ap.resolved.computeAt f.id == r) ||
  match ap.spec.loops.directChildOf r (ap.resolved.computeAt f.id) with
  | some c =>
    ap.spec.funcs.any fun g =>
      (g.inputs.any fun inp => inp.buffer == sym) &&
      !ap.spec.loops.isAncestor c (ap.resolved.computeAt g.id)
  | none => false

/-- Strip empty-guard wrappers on each dimension of `req` where stripping yields a total
    always-int interval, then intersect with `parRaw`. -/
def stripAndIntersectReq (ap : AnalyzedPipeline) (r : LoopRef)
    (origMinVars : List (LoopRef × Var)) (req parRaw : BoxExpr) : BoxExpr :=
  let n := max req.length parRaw.length
  (List.range n).map fun d =>
    match req[d]?, parRaw[d]? with
    | some rIv, some pIv =>
      let stripped := stripEmptyGuardReq rIv
      let chosen :=
        if isTotalArithInterval stripped && intervalAlwaysInt ap r origMinVars stripped then
          stripped
        else rIv
      IntervalExpr.intersect chosen pIv
    | some rIv, none => rIv
    | none, some pIv => pIv
    | none, none => IntervalExpr.all

/-- Choose warmup-shifted sliding vs `origMinVar` fallback for a monotonic sliding dimension. -/
def computeSlideChoice (sa : ScopeAnalysis) (origLMin? : Option Expr)
    (stD : LoopFoldState) (rawD : IntervalExpr) (rawLo newMin : Expr) :
    LoopFoldState × Expr :=
  let lv := sa.loopVar
  match origLMin?.bind (fun origMin =>
    if !exprMentionsVar lv origMin then
      findWarmupShift lv sa.step origMin stD.curShift rawD
    else none) with
  | some newShift =>
    ({ stD with curShift := newShift, dataParallel := false }, newMin)
  | none =>
    let (mv, omv', nxt') :=
      match stD.origMinVar? with
      | some mv => (mv, some mv, stD.nextVarId)
      | none => (⟨stD.nextVarId⟩, some ⟨stD.nextVarId⟩, stD.nextVarId + 1)
    let slidLoExpr := Expr.select (.le (.var lv) (.var mv)) rawLo newMin
    ({ stD with origMinVar? := omv', nextVarId := nxt', dataParallel := false }, slidLoExpr)

/-- Single-dimension step inside Step 2 of `slideLoopFunc`: try disjoint folding or monotonic
    sliding on dimension `d` (with raw interval `rawD`) of candidate output `sym`. -/
def slideDimStep (ap : AnalyzedPipeline) (sa : ScopeAnalysis) (origLMin? : Option Expr)
    (ancOrigMinVars : List (LoopRef × Var)) (f : Func) (sym : Var) (rawB : BoxExpr)
    (allCons isTiledHere stepTotalOk : Bool)
    (acc : LoopFoldState × BoxExpr) (item : IntervalExpr × Nat) : LoopFoldState × BoxExpr :=
  let (stD, curB) := acc
  let (rawD, d) := item
  let r := sa.ref
  let lv := sa.loopVar
  let curOMV := match stD.origMinVar? with | some mv => (r, mv) :: ancOrigMinVars | none => ancOrigMinVars
  let alreadyFolded :=
    match findBufFoldList? stD.bufFolds sym with
    | some bf => ((bf.foldFactors[d]?).bind id).isSome
    | none => true
  let alreadySlid :=
    match findBufFoldList? stD.bufFolds sym with
    | some bf => bf.slideInfo?.isSome
    | none => true
  if alreadyFolded || !intervalMentionsVar lv rawD then
    (stD, curB)
  else if !(isTotalArithInterval rawD && intervalAlwaysInt ap r curOMV rawD) then
    (stD, curB)
  else if proveDisjoint lv sa.step rawD then
    -- Disjoint across iterations: fold if all consumers are inside `r` and loop is serial (or deferred).
    if allCons then
      match constExtentUpperBound lv sa.step rawD with
      | some ff =>
        if isStaticSerial sa.maxWorkers || !stD.dataParallel then
          ({ stD with bufFolds := setDimFoldList stD.bufFolds sym d ⟨ff, ff, r⟩ }, curB)
        else
          ({ stD with deferredFolds := stD.deferredFolds ++ [(sym, d, ff)] }, curB)
      | none => (stD, curB)
    else (stD, curB)
  else if !isTiledHere && !alreadySlid && stepTotalOk &&
          producerComputesFullCurAt ap r f sym &&
          canSlideOutput f lv sym d stD.rawMap rawB then
    match rawD.min, rawD.max with
    | some rawLo, some rawHi =>
      if isMonoNonDec lv rawLo && isMonoNonDec lv rawHi then
        let prevHi := substVar lv (.sub (.var lv) sa.step) rawHi
        let newMin := Expr.max rawLo (.add prevHi (.const 1))
        let (stSlide, slidLo) := computeSlideChoice sa origLMin? stD rawD rawLo newMin
        let bf1 := setSlideInfoList stSlide.bufFolds sym ⟨r, d⟩
        let bf2 :=
          if allCons then
            match constExtentUpperBound lv sa.step rawD with
            | some ff =>
              let ov := match constExtentUpperBound lv sa.step ⟨some newMin, some rawHi⟩ with
                | some o => min ff o
                | none => ff
              setDimFoldList bf1 sym d ⟨ff, ov, r⟩
            | none => bf1
          else bf1
        let curB' := curB.set d ⟨some slidLo, some rawHi⟩
        ({ stSlide with bufFolds := bf2 }, curB')
      else (stD, curB)
    | _, _ => (stD, curB)
  else (stD, curB)

/-- Single-output step inside Step 2 of `slideLoopFunc`. -/
def slideFuncOutputStep (ap : AnalyzedPipeline) (sa : ScopeAnalysis) (origLMin? : Option Expr)
    (crops : List (Var × Nat)) (ancOrigMinVars : List (LoopRef × Var)) (f : Func)
    (stepTotalOk : Bool) (st : LoopFoldState) (o : FuncOutput) : LoopFoldState :=
  let r := sa.ref
  let sym := o.buffer
  if !isSlideFoldCandidate ap r st.bufFolds sym then st
  else
    match getBoxAssoc st.rawMap sym, getBoxAssoc st.curMap sym with
    | some rawB, some curB0 =>
      let allCons := allConsumersInLoop ap r sym
      let isTiledHere := crops.any (fun p => p.1 == sym)
      let (stAfterDims, curBFinal) :=
        (rawB.zipIdx).foldl
          (slideDimStep ap sa origLMin? ancOrigMinVars f sym rawB allCons isTiledHere stepTotalOk)
          (st, curB0)
      { stAfterDims with curMap := setBoxAssoc stAfterDims.curMap sym curBFinal }
    | _, _ => st

/-- Process a single `FuncId` inside loop `r` (consumer-first order `sched.loopFuncs r`):
    1. Finalize `rawMap` and `curMap` for untiled internal outputs of `f`.
    2. Attempt disjoint folding and monotonic sliding on candidate internal outputs of `f`.
    3. Propagate `f`'s (possibly slid) `curMap` output bounds to `reqInL` for `f`'s inputs. -/
def slideLoopFunc (ap : AnalyzedPipeline) (sa : ScopeAnalysis) (origLoopBounds : IntervalExpr)
    (crops : List (Var × Nat))
    (parRaw parCur : List (Var × BoxExpr)) (ancOrigMinVars : List (LoopRef × Var))
    (st0 : LoopFoldState) (fid : FuncId) : Except BuildError LoopFoldState := do
  let r := sa.ref
  let sf ← match ap.findSanFunc? fid with
    | some sf => .ok sf
    | none => .error (.invalidGraph s!"missing sanitized func {fid.id}")
  let curOrigMinVars :=
    match st0.origMinVar? with
    | some mv => (r, mv) :: ancOrigMinVars
    | none => ancOrigMinVars
  -- Step 1: Finalize `rawMap` and `curMap` for untiled internal outputs of `f`.
  let (rawMap1, curMap1) ← sf.orig.outputs.foldlM (fun (rm, cm) o => do
    let isTiledHere := crops.any (fun p => p.1 == o.buffer)
    if (o.buffer ∈ ap.spec.outputs) || isTiledHere then .ok (rm, cm)
    else
      let bExpr ← match ap.spec.findBuffer? o.buffer with
        | some b => .ok b
        | none => .error (.invalidGraph s!"missing buffer {o.buffer.id}")
      let pRaw ← match getBoxAssoc parRaw o.buffer with
        | some b => .ok b
        | none => .error (.invalidGraph s!"missing parent raw bounds for buffer {o.buffer.id}")
      let pCur ← match getBoxAssoc parCur o.buffer with
        | some b => .ok b
        | none => .error (.invalidGraph s!"missing parent cur bounds for buffer {o.buffer.id}")
      let isCand := isSlideFoldCandidate ap r st0.bufFolds o.buffer
      let rawBox :=
        match getBoxAssoc st0.reqInL o.buffer with
        | some rb =>
          if isCand then stripAndIntersectReq ap r curOrigMinVars rb pRaw
          else boxIntersect rb pRaw
        | none => List.replicate bExpr.dims.length emptyIntervalExpr
      let curBox :=
        match findBufFoldList? st0.bufFolds o.buffer with
        | some bf =>
          if bf.slideInfo?.isSome then boxIntersect rawBox pCur else rawBox
        | none => rawBox
      if rawBox.length != bExpr.dims.length || !isBoundedBox rawBox ||
         curBox.length != bExpr.dims.length || !isBoundedBox curBox then
        .error (.unsupportedFeature s!"unbounded internal buffer {o.buffer.id} inside loop {r}")
      else
        .ok (setBoxAssoc rm o.buffer rawBox, setBoxAssoc cm o.buffer curBox)) (st0.rawMap, st0.curMap)

  -- Step 2: Try disjoint folding and monotonic sliding on candidate internal outputs of `f`.
  let stepTotalOk := isTotalArithExpr sa.step && exprAlwaysInt ap 0 [] sa.step
  let origLMin? := origLoopBounds.min
  let st2 := sf.orig.outputs.foldl
    (slideFuncOutputStep ap sa origLMin? crops ancOrigMinVars sf.orig stepTotalOk)
    { st0 with rawMap := rawMap1, curMap := curMap1 }

  -- Step 3: Propagate `f`'s (possibly slid) `curMap` output bounds to `reqInL` for `f`'s inputs.
  let outBoxes ← sf.orig.outputs.mapM fun o =>
    match getBoxAssoc st2.curMap o.buffer with
    | some ob => .ok ob
    | none => .error (.invalidGraph s!"missing loop cur bounds for output {o.buffer.id}")
  let fSan := sf.toFunc
  let reqInL1 ← sf.inputs.foldlM (fun rq sinp => do
    let inBuf ← match ap.spec.findBuffer? sinp.orig.buffer with
      | some b => .ok b
      | none => .error (.invalidGraph s!"missing input buffer {sinp.orig.buffer.id}")
    if !(inBuf.sym ∈ ap.spec.inputs) && inBuf.constant.isNone then
      let rawIn := computeInputBounds fSan sinp.toFuncInput outBoxes
      if rawIn.length != inBuf.dims.length || !isBoundedBox rawIn then
        .error (.unsupportedFeature s!"unbounded internal buffer {inBuf.sym.id} inside loop {r}")
      else
        .ok (unionBoxAssoc rq inBuf.sym rawIn)
    else
      .ok rq) st2.reqInL
  let reqInL2 ← match sf.orig.kind, sf.inputs, outBoxes with
    | .copy _ true, [_, padInp], [ob] => do
      let padBuf ← match ap.spec.findBuffer? padInp.orig.buffer with
        | some b => .ok b
        | none => .error (.invalidGraph s!"missing pad buffer {padInp.orig.buffer.id}")
      if !(padBuf.sym ∈ ap.spec.inputs) && padBuf.constant.isNone then
        let padDemand := ob.take padBuf.dims.length
        if padDemand.length != padBuf.dims.length || !isBoundedBox padDemand then
          .error (.unsupportedFeature s!"unbounded pad buffer demand {padBuf.sym.id} inside loop {r}")
        else
          .ok (unionBoxAssoc reqInL1 padBuf.sym padDemand)
      else .ok reqInL1
    | _, _, _ => .ok reqInL1
  .ok { st2 with reqInL := reqInL2 }

/-- Analyze sliding and folding for a single non-root loop `r ≥ 1`. -/
def slideAndFoldOneLoop (ap : AnalyzedPipeline) (sa : ScopeAnalysis)
    (parRaw parCur : List (Var × BoxExpr)) (ancOrigMinVars : List (LoopRef × Var))
    (bufFolds0 : List BufferFoldInfo) (nextVarId0 : Nat) :
    Except BuildError (ScopeFoldInfo × List BufferFoldInfo × Nat) := do
  let r := sa.ref
  let crops := ap.resolved.loopCrops r
  -- Recompute `origLoopBounds` from `parCur` so nested loops under a slid parent cover `parCur`.
  let lBounds? ← crops.foldlM (fun acc? (buf, dim) => do
    let pb ← match getBoxAssoc parCur buf with
      | some b => .ok b
      | none => .error (.invalidGraph s!"missing parent bounds for tiled buffer {buf.id}")
    let piv ← match pb[dim]? with
      | some iv => .ok iv
      | none => .error (.invalidSchedule s!"tiled dim {dim} out of range for buffer {buf.id}")
    if !isBoundedInterval piv then
      .error (.unsupportedFeature s!"unbounded loop dimension on buffer {buf.id}")
    else
      .ok (match acc? with
        | none => some piv
        | some acc => some (emptyAwareIntervalUnion acc piv))) none
  let origLoopBounds ← match lBounds? with
    | some lb => .ok lb
    | none => .error (.invalidSchedule "empty loopCrops for non-root loop")
  let tile : IntervalExpr :=
    ⟨some (.var sa.loopVar), some (.sub (.add (.var sa.loopVar) sa.step) (.const 1))⟩
  -- Intersect `loopCrops r` dims with `tile` in both `parRaw` and `parCur`.
  let initCrop := fun (base : List (Var × BoxExpr)) =>
    crops.foldlM (fun cb (buf, dim) => do
      let pb ← match getBoxAssoc cb buf with
        | some b => .ok b
        | none => .error (.invalidGraph s!"missing parent bounds for tiled buffer {buf.id}")
      let piv ← match pb[dim]? with
        | some iv => .ok iv
        | none => .error (.invalidSchedule s!"tiled dim {dim} out of range for buffer {buf.id}")
      .ok (setBoxAssoc cb buf (pb.set dim (IntervalExpr.intersect piv tile)))) base
  let rawMap0 ← initCrop parRaw
  let curMap0 ← initCrop parCur
  let st0 : LoopFoldState :=
    { rawMap := rawMap0
      curMap := curMap0
      reqInL := []
      bufFolds := bufFolds0
      curShift := 0
      origMinVar? := none
      nextVarId := nextVarId0
      dataParallel := true
      deferredFolds := [] }
  let st1 ← (ap.resolved.loopFuncs r).foldlM
    (slideLoopFunc ap sa origLoopBounds crops parRaw parCur ancOrigMinVars) st0
  -- Flush deferred disjoint folds if loop became non-data-parallel.
  let bufFoldsFinal :=
    if !st1.dataParallel then
      st1.deferredFolds.foldl (fun bfs (sym, d, ff) =>
        match findBufFoldList? bfs sym with
        | some bf =>
          if ((bf.foldFactors[d]?).bind id).isNone && bf.slideInfo?.isNone then
            setDimFoldList bfs sym d ⟨ff, ff, r⟩
          else bfs
        | none => bfs) st1.bufFolds
    else st1.bufFolds
  let finalLoopBounds : IntervalExpr :=
    if st1.curShift > 0 then
      ⟨origLoopBounds.min.map (fun m => .sub m (.const st1.curShift)), origLoopBounds.max⟩
    else origLoopBounds
  let sfi : ScopeFoldInfo :=
    { ref := r
      origLoopBounds := origLoopBounds
      loopBounds := finalLoopBounds
      origMinVar? := st1.origMinVar?
      dataParallel := st1.dataParallel
      rawBounds := st1.rawMap
      curBounds := st1.curMap }
  .ok (sfi, bufFoldsFinal, st1.nextVarId)

/-- Analyze all non-root loops `r = 1 .. loops.length` in parent-before-child order. -/
def slideAndFoldAllLoops (ap : AnalyzedPipeline)
    (bufFolds0 : List BufferFoldInfo) (nextVarId0 : Nat) :
    Except BuildError (List ScopeFoldInfo × List BufferFoldInfo × Nat) :=
  (List.range (ap.spec.loops.size - 1)).foldlM (fun (sfs, bfs, nxt) i => do
    let r : LoopRef := i + 1
    let sa ← match ap.findScope? r with
      | some sa => .ok sa
      | none => .error (.invalidSchedule s!"missing Stage 2 scope analysis for loop {r}")
    let par := ap.spec.loops.parentOf r
    let (parRaw, parCur) ←
      if par == 0 then .ok (ap.rootBounds, ap.rootBounds)
      else
        match sfs.find? (fun s => s.ref == par) with
        | some psf => .ok (psf.rawBounds, psf.curBounds)
        | none => .error (.invalidSchedule s!"parent loop {par} not analyzed before child {r}")
    let ancOMV : List (LoopRef × Var) :=
      sfs.filterMap fun s =>
        if ap.spec.loops.isAncestor s.ref par then s.origMinVar?.map (s.ref, ·) else none
    let (sfi, bfs', nxt') ← slideAndFoldOneLoop ap sa parRaw parCur ancOMV bfs nxt
    .ok (sfs ++ [sfi], bfs', nxt')) ([], bufFolds0, nextVarId0)

/-- Validate and apply user-specified constant positive `foldFactor`s on internal buffers:
    - If dim `d` was already folded by `SlideFold` with `fi.factor ≤ k`, widen to `k`.
    - Otherwise, if `allocBounds[d]` itself has a static constant upper bound `ext ≤ k`,
      record a static fold at `n.storeAt` (`loopRef := n.storeAt`, `factor := k`).
    - Otherwise reject with `.unsupportedFeature`. -/
def applyUserFoldFactors (ap : AnalyzedPipeline) (sfs : List ScopeFoldInfo)
    (bufFolds : List BufferFoldInfo) (dummyVar : Var) :
    Except BuildError (List BufferFoldInfo) :=
  ap.nodes.foldlM (fun bfs n => do
    if n.isInput || n.isOutput || n.isConstant then .ok bfs
    else if n.storeAt ≥ ap.spec.loops.size then
      .error (.invalidSchedule s!"storeAt {n.storeAt} out of range for buffer {n.sym.id}")
    else
      let allocBox :=
        if n.storeAt == 0 then (getBoxAssoc ap.rootBounds n.sym).getD n.allocBounds
        else ((sfs.find? (fun s => s.ref == n.storeAt)).bind
          (fun s => getBoxAssoc s.rawBounds n.sym)).getD n.allocBounds
      let ancOMV : List (LoopRef × Var) :=
        sfs.filterMap fun s =>
          if ap.spec.loops.isAncestor s.ref n.storeAt then s.origMinVar?.map (s.ref, ·) else none
      (n.expr.dims.zipIdx).foldlM (fun bfs' (de, d) => do
        match userConstFoldFactor? n.sym d de with
        | none => .ok bfs'
        | some k =>
          match (findBufFoldList? bfs' n.sym).bind (fun bf => (bf.foldFactors[d]?).bind id) with
          | some fi =>
            if fi.factor ≤ k then
              .ok (setDimFoldList bfs' n.sym d { fi with factor := k })
            else
              .error (.unsupportedFeature s!"user foldFactor {k} on buffer {n.sym.id} dim {d} is smaller than required live extent {fi.factor}")
          | none =>
            match allocBox[d]? with
            | some allocD =>
              if isTotalArithInterval allocD && intervalAlwaysInt ap n.storeAt ancOMV allocD then
                match constExtentUpperBound dummyVar (.const 1) allocD with
                | some ext =>
                  if ext ≤ k then
                    .ok (setDimFoldList bfs' n.sym d ⟨k, k, n.storeAt⟩)
                  else
                    .error (.unsupportedFeature s!"user foldFactor {k} on buffer {n.sym.id} dim {d} is smaller than allocation extent {ext}")
                | none =>
                  .error (.unsupportedFeature s!"user foldFactor {k} on buffer {n.sym.id} dim {d} cannot be statically verified")
              else
                .error (.unsupportedFeature s!"user foldFactor {k} on buffer {n.sym.id} dim {d} cannot be statically verified")
            | none => .error (.invalidGraph s!"dim {d} out of range for buffer {n.sym.id}")) bfs) bufFolds

/-- Full Stage 3a entry point: run sliding-window & storage-folding analysis on `ap`. -/
def slideAndFold (ap : AnalyzedPipeline) : Except BuildError FoldedPipeline := do
  let initBufFolds : List BufferFoldInfo :=
    ap.nodes.map fun n =>
      { sym := n.sym
        foldFactors := List.replicate n.expr.dims.length none
        slideInfo? := none }
  let (sfs, bfs1, nxt1) ← slideAndFoldAllLoops ap initBufFolds ap.nextVarId
  let bfs2 ← applyUserFoldFactors ap sfs bfs1 ⟨nxt1⟩
  .ok {
    base := ap
    scopeFolds := sfs
    bufFolds := bfs2
    nextVarId := nxt1
  }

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
      sfi.ref = r ∧
      IntervalSafe (OkVarAtFoldScope fp (spec.loops.parentOf r)) sfi.origLoopBounds ∧
      isBoundedInterval sfi.origLoopBounds = true ∧
      IntervalSafe (OkVarAtFoldScope fp (spec.loops.parentOf r)) sfi.loopBounds ∧
      isBoundedInterval sfi.loopBounds = true ∧
      -- `loopBounds` covers `origLoopBounds` (with exact bidirectional evaluation).
      (∀ fnEnv env oLo oHi,
        evalPureInterval fnEnv env sfi.origLoopBounds = .ok (some oLo, some oHi) →
        ∃ lLo, evalPureInterval fnEnv env sfi.loopBounds = .ok (some lLo, some oHi) ∧ lLo ≤ oLo) ∧
      (∀ fnEnv env lLo lHi,
        evalPureInterval fnEnv env sfi.loopBounds = .ok (some lLo, some lHi) →
        ∃ oLo, evalPureInterval fnEnv env sfi.origLoopBounds = .ok (some oLo, some lHi) ∧ lLo ≤ oLo) ∧
      -- `origLoopBounds` covers every cropped buffer dim's `parCur`!
      (∀ buf dim, (buf, dim) ∈ fp.base.resolved.loopCrops r →
        ∀ parCur piv, fp.curBoundsAt (spec.loops.parentOf r) buf = some parCur →
          parCur[dim]? = some piv →
          ∀ fnEnv env lbLo lbHi,
            evalPureInterval fnEnv env sfi.loopBounds = .ok (some lbLo, some lbHi) →
            ∃ pLo pHi, evalPureInterval fnEnv env piv = .ok (some pLo, some pHi) ∧
              OptIntervalSubset (some pLo, some pHi) (some lbLo, some lbHi))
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
        -- (1) Monotone nesting: `curB ⊆ rawB ⊆ parRaw` and `curB ⊆ parCur`.
        (b.sym ∉ spec.inputs → ∀ fnEnv env,
          BoxEvalCovers fnEnv env rawB parRaw ∧
          BoxEvalCovers fnEnv env curB rawB ∧
          BoxEvalCovers fnEnv env curB parCur) ∧
        -- (2) Tiled buffers at `r`: exact `intersect` with `tile`.
        (∀ dim, (b.sym, dim) ∈ fp.base.resolved.loopCrops r →
          ∃ pRawIv pCurIv, parRaw[dim]? = some pRawIv ∧ parCur[dim]? = some pCurIv ∧
            let tile : IntervalExpr :=
              ⟨some (.var sa.loopVar), some (.sub (.add (.var sa.loopVar) sa.step) (.const 1))⟩
            rawB = parRaw.set dim (IntervalExpr.intersect pRawIv tile) ∧
            curB = parCur.set dim (IntervalExpr.intersect pCurIv tile)) ∧
        -- (3) Untiled & not produced inside `r` (or untiled external output): unchanged from parent;
        --     untiled unconsumed internal buffer: unchanged, empty replicate, or empty ∩ parent.
        ((∀ dim, (b.sym, dim) ∉ fp.base.resolved.loopCrops r) →
          ((b.sym ∈ spec.outputs ∨
            ∀ f, spec.findProducer? b.sym = some f → ¬ spec.loops.Ancestor r (fp.base.resolved.computeAt f.id)) →
            rawB = parRaw ∧ curB = parCur) ∧
          (b.sym ∉ spec.outputs → b.constant.isNone = true →
            (∀ g ∈ spec.funcs, ∀ inp ∈ g.inputs, inp.buffer ≠ b.sym) →
            (rawB = parRaw ∨ rawB = List.replicate b.dims.length emptyIntervalExpr) ∧
            (curB = parCur ∨ curB = List.replicate b.dims.length emptyIntervalExpr ∨
              curB = boxIntersect (List.replicate b.dims.length emptyIntervalExpr) parCur))) ∧
        -- (4) Consumer coverage inside `r`: `rawB` covers every consumer's demand (using `curBoundsAt r`).
        (b.sym ∉ spec.inputs → b.sym ∉ spec.outputs → b.constant.isNone = true →
          (∀ dim, (b.sym, dim) ∉ fp.base.resolved.loopCrops r) →
          ∀ f, spec.findProducer? b.sym = some f → spec.loops.Ancestor r (fp.base.resolved.computeAt f.id) →
            ∀ sg ∈ fp.base.sanFuncs, sg.orig.id ∈ fp.base.resolved.loopFuncs r →
              ∀ outBoxes, sg.orig.outputs.mapM (fun o => fp.curBoundsAt r o.buffer) = some outBoxes →
                (∀ sinp ∈ sg.inputs, sinp.orig.buffer = b.sym →
                  let rawIn := computeInputBounds sg.toFunc sinp.toFuncInput outBoxes
                  rawIn.length = b.dims.length ∧ isBoundedBox rawIn = true ∧
                  ∀ fnEnv env, BoxCoversSubAndPar fnEnv env rawIn parRaw rawB) ∧
                (∀ copyOp o ob padInp,
                  sg.orig.kind = .copy copyOp true → sg.orig.outputs = [o] → outBoxes = [ob] →
                  sg.inputs[1]? = some padInp → padInp.orig.buffer = b.sym →
                  ∀ fnEnv env, BoxCoversSubAndPar fnEnv env (ob.take b.dims.length) parRaw rawB)) ∧
        -- (5) Non-slid exactness: if `b` is not slid at any ancestor of `r`, `curB = rawB`.
        ((∀ si, fp.slideInfoOf b.sym = some si → ¬ spec.loops.Ancestor si.loopRef r) → curB = rawB) ∧
        -- (6) Strict descendant of slid loop: `curB` is exact intersection of `rawB` and `parCur`!
        (b.sym ∉ spec.inputs →
          ∀ si, fp.slideInfoOf b.sym = some si → si.loopRef ≠ r → spec.loops.Ancestor si.loopRef r →
            ∀ fnEnv env eRaw eParCur eCur,
              evalPureBox fnEnv env rawB = .ok eRaw →
              evalPureBox fnEnv env parCur = .ok eParCur →
              evalPureBox fnEnv env curB = .ok eCur →
              ∀ c : Coord, MathBuf.CoordInOptBox eCur c ↔
                MathBuf.CoordInOptBox eRaw c ∧ MathBuf.CoordInOptBox eParCur c)
  bufFolds_map : fp.bufFolds.map (·.sym) = spec.buffers.map (·.sym)
  bufFolds_valid : ∀ b ∈ spec.buffers, ∃ bf, fp.findBufFold? b.sym = some bf ∧
    bf.sym = b.sym ∧
    bf.foldFactors.length = b.dims.length ∧
    -- Only internal buffers have fold factors; only produced internal buffers have slide info.
    ((b.sym ∈ spec.inputs ∨ b.sym ∈ spec.outputs ∨ b.constant.isSome = true) →
      (∀ (d : Nat) (fi : DimFoldInfo), bf.foldFactors[d]? = some (some fi) → False) ∧ bf.slideInfo? = none) ∧
    ((spec.findProducer? b.sym).isNone = true → bf.slideInfo? = none) ∧
    -- Every folded dimension satisfies soundness, nesting, non-escape, and extent bound.
    (∀ (d : Nat) (fi : DimFoldInfo), bf.foldFactors[d]? = some (some fi) →
      fi.factor > 0 ∧
      fi.loopRef < spec.loops.size ∧
      spec.loops.Ancestor (fp.base.resolved.storeAt b.sym) fi.loopRef ∧
      (∀ prod, spec.findProducer? b.sym = some prod →
        spec.loops.Ancestor fi.loopRef (fp.base.resolved.computeAt prod.id)) ∧
      (fi.loopRef ≠ fp.base.resolved.storeAt b.sym →
        1 ≤ fi.loopRef ∧
        spec.loops.Ancestor (fp.base.resolved.storeAt b.sym) (spec.loops.parentOf fi.loopRef) ∧
        (∀ g ∈ spec.funcs, (∃ inp ∈ g.inputs, inp.buffer = b.sym) →
          spec.loops.Ancestor fi.loopRef (fp.base.resolved.computeAt g.id)) ∧
        (∀ prod copyOp, spec.findProducer? b.sym = some prod → prod.kind ≠ .copy copyOp false)) ∧
      (∀ si, bf.slideInfo? = some si → spec.loops.Ancestor fi.loopRef si.loopRef) ∧
      (∀ rawB, fp.rawBoundsAt fi.loopRef b.sym = some rawB →
        ∀ fnEnv env eRaw,
          FoldIntEnv fp fi.loopRef env →
          (∀ sa, 1 ≤ fi.loopRef → fp.base.findScope? fi.loopRef = some sa →
            ∃ s : Int, evalPureInt fnEnv env sa.step = .ok s) →
          evalPureBox fnEnv env rawB = .ok eRaw →
          ∀ lo hi, eRaw[d]? = some (some lo, some hi) → hi - lo + 1 ≤ fi.factor)) ∧
    -- Every slid buffer satisfies soundness, other-dim independence, monotonicity, and coverage.
    (∀ si, bf.slideInfo? = some si →
      1 ≤ si.loopRef ∧ si.loopRef < spec.loops.size ∧
      spec.loops.Ancestor (fp.base.resolved.storeAt b.sym) (spec.loops.parentOf si.loopRef) ∧
      (∀ prod, spec.findProducer? b.sym = some prod →
        spec.loops.Ancestor si.loopRef (fp.base.resolved.computeAt prod.id) ∧
        (fp.base.resolved.computeAt prod.id = si.loopRef ∨
          ∃ c, spec.loops.directChildOf si.loopRef (fp.base.resolved.computeAt prod.id) = some c ∧
            ∃ g ∈ spec.funcs, (∃ inp ∈ g.inputs, inp.buffer = b.sym) ∧
              ¬ spec.loops.Ancestor c (fp.base.resolved.computeAt g.id))) ∧
      si.dim < b.dims.length ∧
      (∀ d, (b.sym, d) ∉ fp.base.resolved.loopCrops si.loopRef) ∧
      ∀ sa sfi rawB curB,
        fp.base.findScope? si.loopRef = some sa →
        fp.findScopeFold? si.loopRef = some sfi →
        fp.rawBoundsAt si.loopRef b.sym = some rawB →
        fp.curBoundsAt si.loopRef b.sym = some curB →
        -- Other dimensions don't depend on `sa.loopVar` and match `curB`.
        (∀ d', d' ≠ si.dim → ∀ iv, rawB[d']? = some iv →
          intervalMentionsVar sa.loopVar iv = false ∧ curB[d']? = some iv) ∧
        -- Sliding dim `si.dim`: monotonicity, base coverage, and inductive step!
        ∃ rawD curD, rawB[si.dim]? = some rawD ∧ curB[si.dim]? = some curD ∧
          ∀ fnEnv parEnv stepVal lbLo lbHi,
            FoldIntEnv fp (spec.loops.parentOf si.loopRef) parEnv →
            evalPureInt fnEnv parEnv sa.step = .ok stepVal → 0 < stepVal →
            evalPureInterval fnEnv parEnv sfi.loopBounds = .ok (some lbLo, some lbHi) →
            let envAt : Int → Env := fun x =>
              match sfi.origMinVar? with
              | some mv => (parEnv.set mv (.int lbLo)).set sa.loopVar (.int x)
              | none => parEnv.set sa.loopVar (.int x)
            (∀ x : Int, ∃ rLo rHi sLo,
              evalPureInterval fnEnv (envAt x) rawD = .ok (some rLo, some rHi) ∧
              evalPureInterval fnEnv (envAt x) curD = .ok (some sLo, some rHi) ∧
              rLo ≤ sLo) ∧
            (∀ x₁ x₂ rLo₁ rHi₁ rLo₂ rHi₂, x₁ ≤ x₂ →
              evalPureInterval fnEnv (envAt x₁) rawD = .ok (some rLo₁, some rHi₁) →
              evalPureInterval fnEnv (envAt x₂) rawD = .ok (some rLo₂, some rHi₂) →
              rLo₁ ≤ rLo₂ ∧ rHi₁ ≤ rHi₂) ∧
            (∀ rLo rHi sLo,
              evalPureInterval fnEnv (envAt lbLo) rawD = .ok (some rLo, some rHi) →
              evalPureInterval fnEnv (envAt lbLo) curD = .ok (some sLo, some rHi) →
              sLo ≤ rLo) ∧
            (∀ x pLo pHi rLo rHi sLo, lbLo < x →
              evalPureInterval fnEnv (envAt (x - stepVal)) rawD = .ok (some pLo, some pHi) →
              evalPureInterval fnEnv (envAt x) rawD = .ok (some rLo, some rHi) →
              evalPureInterval fnEnv (envAt x) curD = .ok (some sLo, some rHi) →
              sLo ≤ max rLo (pHi + 1)))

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
        dsimp only at h1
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
    findBufFoldList? bfs sym = some bf ↔ bf ∈ bfs ∧ bf.sym = sym := by
  unfold findBufFoldList?
  induction bfs with
  | nil => simp
  | cons x rest ih =>
    simp only [List.map_cons, List.nodup_cons] at hnd
    simp only [List.find?_cons]
    by_cases hx : x.sym = sym
    · subst hx
      simp only [beq_self_eq_true, Option.some.injEq, List.mem_cons]
      constructor
      · intro h; subst h; exact ⟨Or.inl rfl, rfl⟩
      · rintro ⟨rfl | hm, hEq⟩
        · rfl
        · exact absurd (List.mem_map.mpr ⟨bf, hm, hEq⟩) hnd.1
    · simp only [beq_false_of_ne hx, List.mem_cons]
      rw [ih hnd.2]
      exact ⟨fun ⟨hm, hEq⟩ => ⟨Or.inr hm, hEq⟩,
             fun ⟨hm, hEq⟩ => ⟨hm.resolve_left (fun h => hx (h ▸ hEq)), hEq⟩⟩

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

theorem setDimFoldList_find_self {bfs : List BufferFoldInfo} (hnd : (bfs.map (·.sym)).Nodup)
    {sym : Var} {bf : BufferFoldInfo} (hFind : findBufFoldList? bfs sym = some bf)
    (d : Nat) (fi : DimFoldInfo) :
    findBufFoldList? (setDimFoldList bfs sym d fi) sym =
      some { bf with foldFactors := bf.foldFactors.set d (some fi) } :=
  findBufFoldList?_update_self hnd hFind _ (fun _ => rfl)

theorem setDimFoldList_find_ne {bfs : List BufferFoldInfo} (hnd : (bfs.map (·.sym)).Nodup)
    {sym sym' : Var} (hne : sym' ≠ sym) (d : Nat) (fi : DimFoldInfo) :
    findBufFoldList? (setDimFoldList bfs sym d fi) sym' = findBufFoldList? bfs sym' :=
  findBufFoldList?_update_ne hnd hne _ (fun _ => rfl)

theorem setSlideInfoList_map_sym (bfs : List BufferFoldInfo) (sym : Var) (si : SlideInfo) :
    (setSlideInfoList bfs sym si).map (·.sym) = bfs.map (·.sym) :=
  updateBufFold_map_sym bfs sym _ (fun _ => rfl)

theorem setSlideInfoList_find_self {bfs : List BufferFoldInfo} (hnd : (bfs.map (·.sym)).Nodup)
    {sym : Var} {bf : BufferFoldInfo} (hFind : findBufFoldList? bfs sym = some bf)
    (si : SlideInfo) :
    findBufFoldList? (setSlideInfoList bfs sym si) sym =
      some { bf with slideInfo? := some si } :=
  findBufFoldList?_update_self hnd hFind _ (fun _ => rfl)

theorem setSlideInfoList_find_ne {bfs : List BufferFoldInfo} (hnd : (bfs.map (·.sym)).Nodup)
    {sym sym' : Var} (hne : sym' ≠ sym) (si : SlideInfo) :
    findBufFoldList? (setSlideInfoList bfs sym si) sym' = findBufFoldList? bfs sym' :=
  findBufFoldList?_update_ne hnd hne _ (fun _ => rfl)

/-! ### `stripAndIntersectReq` Correctness Lemmas -/

theorem stripAndIntersectReq_length (ap : AnalyzedPipeline) (r : LoopRef)
    (omvs : List (LoopRef × Var)) (req parRaw : BoxExpr) :
    (stripAndIntersectReq ap r omvs req parRaw).length = max req.length parRaw.length := by
  simp [stripAndIntersectReq]

theorem stripAndIntersectReq_bounded {ap : AnalyzedPipeline} {r : LoopRef}
    {omvs : List (LoopRef × Var)} {req parRaw : BoxExpr}
    (hReq : isBoundedBox req = true) (hPar : isBoundedBox parRaw = true) :
    isBoundedBox (stripAndIntersectReq ap r omvs req parRaw) = true := by
  unfold isBoundedBox at hReq hPar ⊢
  rw [List.all_eq_true] at hReq hPar ⊢
  intro iv hiv
  simp only [stripAndIntersectReq, List.mem_map, List.mem_range] at hiv
  rcases hiv with ⟨d, hd, rfl⟩
  cases h1 : req[d]? with
  | none =>
    cases h2 : parRaw[d]? with
    | none =>
      have := List.getElem?_eq_none_iff.mp h1; have := List.getElem?_eq_none_iff.mp h2; omega
    | some pIv => exact hPar pIv (List.mem_of_getElem? h2)
  | some rIv =>
    cases h2 : parRaw[d]? with
    | none => exact hReq rIv (List.mem_of_getElem? h1)
    | some pIv =>
      apply isBoundedInterval_intersect _ (hPar pIv (List.mem_of_getElem? h2))
      split
      · exact isBoundedInterval_stripEmptyGuardReq rIv (hReq rIv (List.mem_of_getElem? h1))
      · exact hReq rIv (List.mem_of_getElem? h1)

theorem stripAndIntersectReq_safe {P : Var → Prop} {ap : AnalyzedPipeline} {r : LoopRef}
    {omvs : List (LoopRef × Var)} {req parRaw : BoxExpr}
    (hReq : BoxSafe P req) (hPar : BoxSafe P parRaw) :
    BoxSafe P (stripAndIntersectReq ap r omvs req parRaw) := by
  intro iv hiv
  simp only [stripAndIntersectReq, List.mem_map, List.mem_range] at hiv
  rcases hiv with ⟨d, hd, rfl⟩
  cases h1 : req[d]? with
  | none =>
    cases h2 : parRaw[d]? with
    | none =>
      have := List.getElem?_eq_none_iff.mp h1; have := List.getElem?_eq_none_iff.mp h2; omega
    | some pIv => exact hPar pIv (List.mem_of_getElem? h2)
  | some rIv =>
    cases h2 : parRaw[d]? with
    | none => exact hReq rIv (List.mem_of_getElem? h1)
    | some pIv =>
      have hR := hReq rIv (List.mem_of_getElem? h1)
      have hP := hPar pIv (List.mem_of_getElem? h2)
      have hCh : IntervalSafe P (if isTotalArithInterval (stripEmptyGuardReq rIv) &&
          intervalAlwaysInt ap r omvs (stripEmptyGuardReq rIv) then stripEmptyGuardReq rIv else rIv) := by
        split
        · exact intervalSafe_stripEmptyGuardReq rIv hR
        · exact hR
      exact intervalSafe_intersect hCh hP

theorem stripAndIntersectReq_covers_par {ap : AnalyzedPipeline} {r : LoopRef}
    {omvs : List (LoopRef × Var)} {req parRaw : BoxExpr}
    (hLen : req.length = parRaw.length)
    (hReqB : isBoundedBox req = true) (hParB : isBoundedBox parRaw = true)
    (hReqS : BoxSafe (fun _ => True) req) (hParS : BoxSafe (fun _ => True) parRaw)
    (fnEnv : PureExprEnv) (env : Env) :
    BoxEvalCovers fnEnv env (stripAndIntersectReq ap r omvs req parRaw) parRaw := by
  intro eOut ePar hEvOut hEvPar c hcOut d loP? hiP? hGetP
  obtain ⟨_, hMapOut⟩ := evalPureBox_getElem?_ok hEvOut
  obtain ⟨hLenPar, hMapPar⟩ := evalPureBox_getElem?_ok hEvPar
  have hd : d < parRaw.length := by
    have := (List.getElem?_eq_some_iff.mp hGetP).1; omega
  have hdR : d < req.length := by omega
  have hrD : req[d]? = some req[d] := List.getElem?_eq_getElem hdR
  have hpD : parRaw[d]? = some parRaw[d] := List.getElem?_eq_getElem hd
  set chosen := if isTotalArithInterval (stripEmptyGuardReq req[d]) &&
      intervalAlwaysInt ap r omvs (stripEmptyGuardReq req[d]) then stripEmptyGuardReq req[d] else req[d]
  have hGet : (stripAndIntersectReq ap r omvs req parRaw)[d]? = some (IntervalExpr.intersect chosen parRaw[d]) := by
    simp [stripAndIntersectReq, List.getElem?_range (show d < max req.length parRaw.length by omega), hrD, hpD, chosen]
  obtain ⟨oi, hoi, hEvI⟩ := hMapOut d _ hGet
  have hChB : isBoundedInterval chosen = true := by
    dsimp only [chosen]; split
    · exact isBoundedInterval_stripEmptyGuardReq _ (List.all_eq_true.mp hReqB _ (List.mem_of_getElem? hrD))
    · exact List.all_eq_true.mp hReqB _ (List.mem_of_getElem? hrD)
  have hChS : IntervalSafe (fun _ => True) chosen := by
    dsimp only [chosen]; split
    · exact intervalSafe_stripEmptyGuardReq _ (hReqS _ (List.mem_of_getElem? hrD))
    · exact hReqS _ (List.mem_of_getElem? hrD)
  have hPB := List.all_eq_true.mp hParB _ (List.mem_of_getElem? hpD)
  have hPS := hParS _ (List.mem_of_getElem? hpD)
  obtain ⟨loA, hiA, loP, hiP, _, hEvP, hEqOi⟩ := evalPureInterval_intersect_inv hChB hPB hChS hPS hEvI
  obtain ⟨oiP, hGetP2, hEvP2⟩ := hMapPar d parRaw[d] hpD
  rw [hGetP, Option.some.injEq] at hGetP2; subst oiP
  rw [hEvP, Except.ok.injEq] at hEvP2
  simp only [Prod.mk.injEq] at hEvP2; rcases hEvP2 with ⟨rfl, rfl⟩
  have hIn := hcOut d _ _ (hEqOi ▸ hoi)
  exact ⟨fun lo hlo => by simp at hlo; subst lo; have := hIn.1 (max loA loP) rfl; omega,
         fun hi hhi => by simp at hhi; subst hi; have := hIn.2 (min hiA hiP) rfl; omega⟩

theorem stripAndIntersectReq_covers_req_and_par {ap : AnalyzedPipeline} {r : LoopRef}
    {omvs : List (LoopRef × Var)} {req parRaw : BoxExpr}
    (hLen : req.length = parRaw.length)
    (hReqB : isBoundedBox req = true) (hParB : isBoundedBox parRaw = true)
    (hReqS : BoxSafe (fun _ => True) req) (hParS : BoxSafe (fun _ => True) parRaw)
    {fnEnv : PureExprEnv} {env : Env}
    {eOut eReq ePar : List (Option Int × Option Int)}
    (hEvOut : evalPureBox fnEnv env (stripAndIntersectReq ap r omvs req parRaw) = .ok eOut)
    (hEvReq : evalPureBox fnEnv env req = .ok eReq)
    (hEvPar : evalPureBox fnEnv env parRaw = .ok ePar)
    {c : Coord} (hcReq : MathBuf.CoordInOptBox eReq c) (hcPar : MathBuf.CoordInOptBox ePar c) :
    MathBuf.CoordInOptBox eOut c := by
  intro d lo? hi? hGetO
  obtain ⟨hLenO, hMapO⟩ := evalPureBox_getElem?_ok hEvOut
  have hLenStrip := stripAndIntersectReq_length ap r omvs req parRaw
  have hd : d < parRaw.length := by
    have := (List.getElem?_eq_some_iff.mp hGetO).1; omega
  have hdR : d < req.length := by omega
  have hrD : req[d]? = some req[d] := List.getElem?_eq_getElem hdR
  have hpD : parRaw[d]? = some parRaw[d] := List.getElem?_eq_getElem hd
  set chosen := if isTotalArithInterval (stripEmptyGuardReq req[d]) &&
      intervalAlwaysInt ap r omvs (stripEmptyGuardReq req[d]) then stripEmptyGuardReq req[d] else req[d]
  have hGetS : (stripAndIntersectReq ap r omvs req parRaw)[d]? = some (IntervalExpr.intersect chosen parRaw[d]) := by
    simp [stripAndIntersectReq, List.getElem?_range (show d < max req.length parRaw.length by omega), hrD, hpD, chosen]
  obtain ⟨oiO, hGetO2, hEvI⟩ := hMapO d _ hGetS
  rw [hGetO, Option.some.injEq] at hGetO2; subst oiO
  have hChB : isBoundedInterval chosen = true := by
    dsimp only [chosen]; split
    · exact isBoundedInterval_stripEmptyGuardReq _ (List.all_eq_true.mp hReqB _ (List.mem_of_getElem? hrD))
    · exact List.all_eq_true.mp hReqB _ (List.mem_of_getElem? hrD)
  have hChS : IntervalSafe (fun _ => True) chosen := by
    dsimp only [chosen]; split
    · exact intervalSafe_stripEmptyGuardReq _ (hReqS _ (List.mem_of_getElem? hrD))
    · exact hReqS _ (List.mem_of_getElem? hrD)
  have hPB := List.all_eq_true.mp hParB _ (List.mem_of_getElem? hpD)
  have hPS := hParS _ (List.mem_of_getElem? hpD)
  obtain ⟨loA, hiA, loP, hiP, hEvCh, hEvP, hEqOi⟩ := evalPureInterval_intersect_inv hChB hPB hChS hPS hEvI
  obtain ⟨oiR, hGetR, hEvR⟩ := (evalPureBox_getElem?_ok hEvReq).2 d req[d] hrD
  obtain ⟨oiP, hGetP, hEvP2⟩ := (evalPureBox_getElem?_ok hEvPar).2 d parRaw[d] hpD
  rw [hEvP, Except.ok.injEq] at hEvP2; subst oiP
  have hSubCh : OptIntervalSubset oiR (some loA, some hiA) := by
    dsimp only [chosen] at hEvCh
    split at hEvCh
    · exact stripEmptyGuardReq_superset req[d] (hReqS _ (List.mem_of_getElem? hrD)) hEvR hEvCh
    · rw [hEvR, Except.ok.injEq] at hEvCh; subst oiR; exact optIntervalSubset_refl _
  have hcInR : OptIntervalContains oiR (c.getD d 0) := hcReq d oiR.1 oiR.2 hGetR
  have hcInA : OptIntervalContains (some loA, some hiA) (c.getD d 0) := optIntervalSubset_contains hSubCh hcInR
  have hcInP : OptIntervalContains (some loP, some hiP) (c.getD d 0) := hcPar d (some loP) (some hiP) hGetP
  simp only [optIntervalIntersect, Prod.mk.injEq] at hEqOi
  rcases hEqOi with ⟨rfl, rfl⟩
  exact ⟨fun lo hlo => by simp at hlo; subst lo; have := hcInA.1 loA rfl; have := hcInP.1 loP rfl; omega,
         fun hi hhi => by simp at hhi; subst hi; have := hcInA.2 hiA rfl; have := hcInP.2 hiP rfl; omega⟩

/-- Per-dimension interval containment that survives both direct evaluation AND `stripEmptyGuardReqAux`. -/
def IvStripSub (fnEnv : PureExprEnv) (env : Env) (sub sup : IntervalExpr) : Prop :=
  (∀ vSup, evalPureInterval fnEnv env sup = .ok vSup →
    ∃ vSub, evalPureInterval fnEnv env sub = .ok vSub ∧ OptIntervalSubset vSub vSup) ∧
  (∀ fuel vStr,
    evalPureInterval fnEnv env (stripEmptyGuardReqAux fuel sup) = .ok vStr →
    ∃ k ≤ fuel, ∃ vSub,
      evalPureInterval fnEnv env (stripEmptyGuardReqAux k sub) = .ok vSub ∧
      OptIntervalSubset vSub vStr)

/-- Per-box `IvStripSub`: used for loop-local demand `reqInL` so consumer coverage holds across
    both stripped and unstripped dimensions of `stripAndIntersectReq`. -/
def BoxStripSub (fnEnv : PureExprEnv) (env : Env) (sub sup : BoxExpr) : Prop :=
  sub.length = sup.length ∧
  ∀ (d : Nat) (a b : IntervalExpr), sub[d]? = some a → sup[d]? = some b → IvStripSub fnEnv env a b

theorem ivStripSub_refl {fnEnv : PureExprEnv} {env : Env} {iv : IntervalExpr}
    (_hSafe : IntervalSafe (fun _ => True) iv) :
    IvStripSub fnEnv env iv iv :=
  ⟨fun v h => ⟨v, h, optIntervalSubset_refl _⟩,
   fun fuel vStr hStr => ⟨fuel, le_refl _, vStr, hStr, optIntervalSubset_refl _⟩⟩

theorem boxStripSub_refl {fnEnv : PureExprEnv} {env : Env} {box : BoxExpr}
    (hSafe : BoxSafe (fun _ => True) box) :
    BoxStripSub fnEnv env box box :=
  ⟨rfl, fun _ a b ha hb => by
    rw [ha, Option.some.injEq] at hb; subst hb
    exact ivStripSub_refl (hSafe a (List.mem_of_getElem? ha))⟩

/-- Helper: `OptIntervalSubset v (some 1, some 0)` implies `v` is empty, so it is a subset of any interval. -/
private theorem optIntervalSubset_of_sub_empty {v w : Option Int × Option Int}
    (h : OptIntervalSubset v (some 1, some 0)) : OptIntervalSubset v w := by
  rcases h with ⟨lo, hi, h1, h2, hlt⟩ | ⟨hMin, hMax⟩
  · exact Or.inl ⟨lo, hi, h1, h2, hlt⟩
  · obtain ⟨lo, hlo, h1⟩ := hMin 1 rfl
    obtain ⟨hi, hhi, h2⟩ := hMax 0 rfl
    exact Or.inl ⟨lo, hi, hlo, hhi, by omega⟩

/-- Helper: `evalPureInterval` on `IntervalExpr.union` of two bounded safe intervals. -/
private theorem evalPureInterval_union_inv {fnEnv : PureExprEnv} {env : Env} {a b : IntervalExpr}
    (hBA : isBoundedInterval a = true) (hBB : isBoundedInterval b = true)
    (hSA : IntervalSafe (fun _ => True) a) (hSB : IntervalSafe (fun _ => True) b)
    {v : Option Int × Option Int}
    (hEv : evalPureInterval fnEnv env (IntervalExpr.union a b) = .ok v) :
    ∃ la ha lb hb : Int,
      evalPureInterval fnEnv env a = .ok (some la, some ha) ∧
      evalPureInterval fnEnv env b = .ok (some lb, some hb) ∧
      v = (some (min la lb), some (max ha hb)) := by
  rcases a with ⟨la?, ha?⟩; rcases b with ⟨lb?, hb?⟩
  simp only [isBoundedInterval, Bool.and_eq_true, Option.isSome_iff_exists] at hBA hBB
  rcases hBA with ⟨⟨la, rfl⟩, ⟨ha, rfl⟩⟩; rcases hBB with ⟨⟨lb, rfl⟩, ⟨hb, rfl⟩⟩
  simp only [IntervalExpr.union] at hEv
  rw [evalPureInterval_iff] at hEv
  rcases v with ⟨lo?, hi?⟩
  dsimp only [OptEndpointEval] at hEv
  rcases lo? with _ | vMin <;> rcases hi? with _ | vMax
  · exact False.elim hEv.1
  · exact False.elim hEv.1
  · exact False.elim hEv.2
  · rcases hEv with ⟨hMin, hMax⟩
    have hPb : isPureExpr lb = true := (hSB.1 lb rfl).1
    have hPhb : isPureExpr hb = true := (hSB.2 hb rfl).1
    obtain ⟨x1, x2, hx1, hx2, hxEq⟩ := evalPureInt_binOp_inv (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl rfl)))))) hPb hMin
    obtain ⟨y1, y2, hy1, hy2, hyEq⟩ := evalPureInt_binOp_inv (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr rfl)))))) hPhb hMax
    refine ⟨x1, y1, x2, y2, ?_, ?_, by simp [hxEq, hyEq, evalIntBinOp]⟩
    · rw [evalPureInterval_iff]; exact ⟨hx1, hy1⟩
    · rw [evalPureInterval_iff]; exact ⟨hx2, hy2⟩

theorem ivStripSub_emptyAwareUnion_left {fnEnv : PureExprEnv} {env : Env} {x a b : IntervalExpr}
    (hBA : isBoundedInterval a = true) (hBB : isBoundedInterval b = true)
    (hSA : IntervalSafe (fun _ => True) a) (hSB : IntervalSafe (fun _ => True) b)
    (hSub : IvStripSub fnEnv env x a) :
    IvStripSub fnEnv env x (emptyAwareIntervalUnion a b) := by
  have hPart1 : ∀ vU, evalPureInterval fnEnv env (emptyAwareIntervalUnion a b) = .ok vU →
      ∃ vX, evalPureInterval fnEnv env x = .ok vX ∧ OptIntervalSubset vX vU := by
    intro vU hEvU
    obtain ⟨la, ha, lb, hb, hEvA, _, hEqU⟩ := evalPureInterval_emptyAwareIntervalUnion_inv hBA hBB hSA hSB hEvU
    obtain ⟨vX, hEvX, hSubA⟩ := hSub.1 _ hEvA
    refine ⟨vX, hEvX, optIntervalSubset_trans hSubA ?_⟩
    rw [hEqU]; unfold optIntervalEmptyAwareUnion
    by_cases h1 : ha < la
    · exact Or.inl ⟨la, ha, rfl, rfl, h1⟩
    · simp only [h1, ↓reduceIte]
      by_cases h2 : hb < lb
      · simp only [h2, ↓reduceIte]; exact optIntervalSubset_refl _
      · simp only [h2, ↓reduceIte]; exact Or.inr ⟨by simp, by simp⟩
  refine ⟨hPart1, fun fuel vStr hEvStr => ?_⟩
  cases fuel with
  | zero =>
    obtain ⟨vX', hEvX', hSubU⟩ := hPart1 vStr hEvStr
    exact ⟨0, le_refl _, vX', hEvX', hSubU⟩
  | succ f =>
    unfold stripEmptyGuardReqAux at hEvStr
    cases hm : stripEmptyGuardMatch (emptyAwareIntervalUnion a b) with
    | none =>
      simp only [hm] at hEvStr
      obtain ⟨vX', hEvX', hSubU⟩ := hPart1 vStr hEvStr
      exact ⟨0, Nat.zero_le _, vX', hEvX', hSubU⟩
    | some s =>
      simp only [hm] at hEvStr
      rcases a with ⟨la?, ha?⟩; rcases b with ⟨lb?, hb?⟩
      simp only [isBoundedInterval, Bool.and_eq_true, Option.isSome_iff_exists] at hBA hBB
      rcases hBA with ⟨⟨la, rfl⟩, ⟨ha, rfl⟩⟩; rcases hBB with ⟨⟨lb, rfl⟩, ⟨hb, rfl⟩⟩
      cases s with
      | inl p =>
        rcases p with ⟨c, lo, hi⟩
        have hEq := stripEmptyGuardMatch_spec.1 c lo hi hm
        simp only [emptyAwareIntervalUnion, IntervalExpr.mk.injEq, Option.some.injEq, Expr.select.injEq] at hEq
        rcases hEq with ⟨⟨_, rfl, rfl⟩, ⟨_, rfl, rfl⟩⟩
        by_cases hLaEmpty : la = .const 1 ∧ ha = .const 0
        · rcases hLaEmpty with ⟨rfl, rfl⟩
          have hEvA : evalPureInterval fnEnv env ⟨some (.const 1), some (.const 0)⟩ = .ok (some 1, some 0) := by
            rw [evalPureInterval_iff]; exact ⟨evalPureInt_const .., evalPureInt_const ..⟩
          obtain ⟨vX', hEvX', hSubA⟩ := hSub.1 _ hEvA
          exact ⟨0, Nat.zero_le _, vX', hEvX', optIntervalSubset_of_sub_empty hSubA⟩
        · have hMatchNone : stripEmptyGuardMatch
              ⟨some (.select (.lt (.const 0) (.const 1)) la (.min la (.const 1))),
               some (.select (.lt (.const 0) (.const 1)) ha (.max ha (.const 0)))⟩ = none := by
            have hG : matchGuardEmpty?
                ⟨some (.select (.lt (.const 0) (.const 1)) la (.min la (.const 1))),
                 some (.select (.lt (.const 0) (.const 1)) ha (.max ha (.const 0)))⟩ = none := by
              unfold matchGuardEmpty?; dsimp only
              split
              · rename_i c1 lo1 c2 hi1 hEq1 hEq2
                simp only [Option.some.injEq, Expr.select.injEq] at hEq1 hEq2
                exact absurd ⟨hEq1.2.1, hEq2.2.1⟩ hLaEmpty
              · rfl
            have hU : matchEmptyAwareUnion?
                ⟨some (.select (.lt (.const 0) (.const 1)) la (.min la (.const 1))),
                 some (.select (.lt (.const 0) (.const 1)) ha (.max ha (.const 0)))⟩ = none := by
              rfl
            simp [stripEmptyGuardMatch, hG, hU]
          have hFix : stripEmptyGuardReqAux f
              ⟨some (.select (.lt (.const 0) (.const 1)) la (.min la (.const 1))),
               some (.select (.lt (.const 0) (.const 1)) ha (.max ha (.const 0)))⟩ =
              ⟨some (.select (.lt (.const 0) (.const 1)) la (.min la (.const 1))),
               some (.select (.lt (.const 0) (.const 1)) ha (.max ha (.const 0)))⟩ := by
            cases f with
            | zero => rfl
            | succ _ => unfold stripEmptyGuardReqAux; rw [hMatchNone]
          dsimp only at hEvStr
          rw [hFix] at hEvStr
          have hCondEv : evalPureInt fnEnv env (.lt (.const 0) (.const 1)) = .ok 1 := by
            unfold Expr.lt
            rw [evalPureInt_binOp rfl (evalPureInt_const fnEnv env 0) (evalPureInt_const fnEnv env 1)]
            rfl
          have hLaP : isPureExpr la = true := (hSA.1 la rfl).1
          have hHaP : isPureExpr ha = true := (hSA.2 ha rfl).1
          have hEvLo : evalPureInt fnEnv env (.select (.lt (.const 0) (.const 1)) la (.min la (.const 1))) =
              evalPureInt fnEnv env la := by
            rw [evalPureInt_select hLaP (by simp [Expr.min, isPureExpr, hLaP]) hCondEv]; rfl
          have hEvHi : evalPureInt fnEnv env (.select (.lt (.const 0) (.const 1)) ha (.max ha (.const 0))) =
              evalPureInt fnEnv env ha := by
            rw [evalPureInt_select hHaP (by simp [Expr.max, isPureExpr, hHaP]) hCondEv]; rfl
          have hEvA : evalPureInterval fnEnv env ⟨some la, some ha⟩ = .ok vStr := by
            simpa [evalPureInterval, hEvLo, hEvHi] using hEvStr
          obtain ⟨vX', hEvX', hSubA⟩ := hSub.1 vStr hEvA
          exact ⟨0, Nat.zero_le _, vX', hEvX', hSubA⟩
      | inr p =>
        rcases p with ⟨la', ha', lb', hb'⟩
        have hEq := stripEmptyGuardMatch_spec.2 la' ha' lb' hb' hm
        simp only [emptyAwareIntervalUnion, IntervalExpr.mk.injEq, Option.some.injEq, Expr.select.injEq] at hEq
        rcases hEq with ⟨⟨_, rfl, _, rfl, _⟩, ⟨_, rfl, _, rfl, _⟩⟩
        obtain ⟨loA, hiA, loB, hiB, hEvA', _, hEqU⟩ := evalPureInterval_union_inv
          (isBoundedInterval_stripEmptyGuardReqAux f _ rfl) (isBoundedInterval_stripEmptyGuardReqAux f _ rfl)
          (intervalSafe_stripEmptyGuardReqAux f _ hSA) (intervalSafe_stripEmptyGuardReqAux f _ hSB) hEvStr
        obtain ⟨k, hk, vX, hEvX, hSubA⟩ := hSub.2 f _ hEvA'
        rw [hEqU]
        exact ⟨k, Nat.le_succ_of_le hk, vX, hEvX, optIntervalSubset_trans hSubA (Or.inr ⟨by simp, by simp⟩)⟩

theorem ivStripSub_emptyAwareUnion_right {fnEnv : PureExprEnv} {env : Env} {x a b : IntervalExpr}
    (hBA : isBoundedInterval a = true) (hBB : isBoundedInterval b = true)
    (hSA : IntervalSafe (fun _ => True) a) (hSB : IntervalSafe (fun _ => True) b)
    (hSub : IvStripSub fnEnv env x b) :
    IvStripSub fnEnv env x (emptyAwareIntervalUnion a b) := by
  have hPart1 : ∀ vU, evalPureInterval fnEnv env (emptyAwareIntervalUnion a b) = .ok vU →
      ∃ vX, evalPureInterval fnEnv env x = .ok vX ∧ OptIntervalSubset vX vU := by
    intro vU hEvU
    obtain ⟨la, ha, lb, hb, _, hEvB, hEqU⟩ := evalPureInterval_emptyAwareIntervalUnion_inv hBA hBB hSA hSB hEvU
    obtain ⟨vX, hEvX, hSubB⟩ := hSub.1 _ hEvB
    refine ⟨vX, hEvX, optIntervalSubset_trans hSubB ?_⟩
    rw [hEqU]; unfold optIntervalEmptyAwareUnion
    by_cases h1 : ha < la
    · simp only [h1, ↓reduceIte]; exact optIntervalSubset_refl _
    · simp only [h1, ↓reduceIte]
      by_cases h2 : hb < lb
      · exact Or.inl ⟨lb, hb, rfl, rfl, h2⟩
      · simp only [h2, ↓reduceIte]; exact Or.inr ⟨by simp, by simp⟩
  refine ⟨hPart1, fun fuel vStr hEvStr => ?_⟩
  cases fuel with
  | zero =>
    obtain ⟨vX', hEvX', hSubU⟩ := hPart1 vStr hEvStr
    exact ⟨0, le_refl _, vX', hEvX', hSubU⟩
  | succ f =>
    unfold stripEmptyGuardReqAux at hEvStr
    cases hm : stripEmptyGuardMatch (emptyAwareIntervalUnion a b) with
    | none =>
      simp only [hm] at hEvStr
      obtain ⟨vX', hEvX', hSubU⟩ := hPart1 vStr hEvStr
      exact ⟨0, Nat.zero_le _, vX', hEvX', hSubU⟩
    | some s =>
      simp only [hm] at hEvStr
      rcases a with ⟨la?, ha?⟩; rcases b with ⟨lb?, hb?⟩
      simp only [isBoundedInterval, Bool.and_eq_true, Option.isSome_iff_exists] at hBA hBB
      rcases hBA with ⟨⟨la, rfl⟩, ⟨ha, rfl⟩⟩; rcases hBB with ⟨⟨lb, rfl⟩, ⟨hb, rfl⟩⟩
      cases s with
      | inl p =>
        rcases p with ⟨c, lo, hi⟩
        have hEq := stripEmptyGuardMatch_spec.1 c lo hi hm
        simp only [emptyAwareIntervalUnion, IntervalExpr.mk.injEq, Option.some.injEq, Expr.select.injEq] at hEq
        rcases hEq with ⟨⟨_, rfl, _⟩, ⟨_, rfl, _⟩⟩
        have hEvB : evalPureInterval fnEnv env ⟨some (.const 1), some (.const 0)⟩ = .ok (some 1, some 0) := by
          rw [evalPureInterval_iff]; exact ⟨evalPureInt_const .., evalPureInt_const ..⟩
        obtain ⟨vX', hEvX', hSubB⟩ := hSub.1 _ hEvB
        exact ⟨0, Nat.zero_le _, vX', hEvX', optIntervalSubset_of_sub_empty hSubB⟩
      | inr p =>
        rcases p with ⟨la', ha', lb', hb'⟩
        have hEq := stripEmptyGuardMatch_spec.2 la' ha' lb' hb' hm
        simp only [emptyAwareIntervalUnion, IntervalExpr.mk.injEq, Option.some.injEq, Expr.select.injEq] at hEq
        rcases hEq with ⟨⟨_, rfl, _, rfl, _⟩, ⟨_, rfl, _, rfl, _⟩⟩
        obtain ⟨loA, hiA, loB, hiB, _, hEvB', hEqU⟩ := evalPureInterval_union_inv
          (isBoundedInterval_stripEmptyGuardReqAux f _ rfl) (isBoundedInterval_stripEmptyGuardReqAux f _ rfl)
          (intervalSafe_stripEmptyGuardReqAux f _ hSA) (intervalSafe_stripEmptyGuardReqAux f _ hSB) hEvStr
        obtain ⟨k, hk, vX, hEvX, hSubB⟩ := hSub.2 f _ hEvB'
        rw [hEqU]
        exact ⟨k, Nat.le_succ_of_le hk, vX, hEvX, optIntervalSubset_trans hSubB (Or.inr ⟨by simp, by simp⟩)⟩

theorem boxStripSub_boxUnion_left {fnEnv : PureExprEnv} {env : Env} {x a b : BoxExpr}
    (hLen : a.length = b.length)
    (hBA : isBoundedBox a = true) (hBB : isBoundedBox b = true)
    (hSA : BoxSafe (fun _ => True) a) (hSB : BoxSafe (fun _ => True) b)
    (hSub : BoxStripSub fnEnv env x a) :
    BoxStripSub fnEnv env x (boxUnion a b) := by
  refine ⟨by rw [hSub.1, boxUnion_length, hLen, max_self], fun d xi ui hxi hui => ?_⟩
  have hd : d < a.length := by have := (List.getElem?_eq_some_iff.mp hxi).1; have := hSub.1; omega
  have hdB : d < b.length := by omega
  have haD : a[d]? = some a[d] := List.getElem?_eq_getElem hd
  have hbD : b[d]? = some b[d] := List.getElem?_eq_getElem hdB
  have hGetU : (boxUnion a b)[d]? = some (emptyAwareIntervalUnion a[d] b[d]) := by
    simp [boxUnion, List.getElem?_range (show d < max a.length b.length by omega), haD, hbD]
  rw [hGetU, Option.some.injEq] at hui; subst ui
  exact ivStripSub_emptyAwareUnion_left
    (List.all_eq_true.mp hBA _ (List.mem_of_getElem? haD))
    (List.all_eq_true.mp hBB _ (List.mem_of_getElem? hbD))
    (hSA _ (List.mem_of_getElem? haD)) (hSB _ (List.mem_of_getElem? hbD))
    (hSub.2 d xi a[d] hxi haD)

theorem boxStripSub_boxUnion_right {fnEnv : PureExprEnv} {env : Env} {x a b : BoxExpr}
    (hLen : a.length = b.length)
    (hBA : isBoundedBox a = true) (hBB : isBoundedBox b = true)
    (hSA : BoxSafe (fun _ => True) a) (hSB : BoxSafe (fun _ => True) b)
    (hSub : BoxStripSub fnEnv env x b) :
    BoxStripSub fnEnv env x (boxUnion a b) := by
  refine ⟨by rw [hSub.1, boxUnion_length, hLen, max_self], fun d xi ui hxi hui => ?_⟩
  have hd : d < b.length := by have := (List.getElem?_eq_some_iff.mp hxi).1; have := hSub.1; omega
  have hdA : d < a.length := by omega
  have haD : a[d]? = some a[d] := List.getElem?_eq_getElem hdA
  have hbD : b[d]? = some b[d] := List.getElem?_eq_getElem hd
  have hGetU : (boxUnion a b)[d]? = some (emptyAwareIntervalUnion a[d] b[d]) := by
    simp [boxUnion, List.getElem?_range (show d < max a.length b.length by omega), haD, hbD]
  rw [hGetU, Option.some.injEq] at hui; subst ui
  exact ivStripSub_emptyAwareUnion_right
    (List.all_eq_true.mp hBA _ (List.mem_of_getElem? haD))
    (List.all_eq_true.mp hBB _ (List.mem_of_getElem? hbD))
    (hSA _ (List.mem_of_getElem? haD)) (hSB _ (List.mem_of_getElem? hbD))
    (hSub.2 d xi b[d] hxi hbD)

/-- Strong consumer coverage through `stripAndIntersectReq` given `BoxStripSub fnEnv env sub req`
    (requires only `evalPureBox fnEnv env (stripAndIntersectReq ...) = .ok eOut`!). -/
theorem stripAndIntersectReq_covers_sub_and_par {ap : AnalyzedPipeline} {r : LoopRef}
    {omvs : List (LoopRef × Var)} {sub req parRaw : BoxExpr}
    (hLen : req.length = parRaw.length)
    (hReqB : isBoundedBox req = true) (hParB : isBoundedBox parRaw = true)
    (hReqS : BoxSafe (fun _ => True) req) (hParS : BoxSafe (fun _ => True) parRaw)
    {fnEnv : PureExprEnv} {env : Env}
    (hSub : BoxStripSub fnEnv env sub req) :
    BoxCoversSubAndPar fnEnv env sub parRaw (stripAndIntersectReq ap r omvs req parRaw) := by
  intro eOut hEvOut
  obtain ⟨_, hMapO⟩ := evalPureBox_getElem?_ok hEvOut
  have hDimData : ∀ (d : Nat) (hd : d < parRaw.length),
      ∃ loA hiA loP hiP : Int,
        let chosen := if isTotalArithInterval (stripEmptyGuardReq (req[d]'(by omega))) &&
            intervalAlwaysInt ap r omvs (stripEmptyGuardReq (req[d]'(by omega)))
          then stripEmptyGuardReq (req[d]'(by omega)) else req[d]'(by omega)
        evalPureInterval fnEnv env chosen = .ok (some loA, some hiA) ∧
        evalPureInterval fnEnv env (parRaw[d]'hd) = .ok (some loP, some hiP) ∧
        eOut[d]? = some (some (max loA loP), some (min hiA hiP)) := by
    intro d hd
    have hdR : d < req.length := by omega
    have hrD : req[d]? = some req[d] := List.getElem?_eq_getElem hdR
    have hpD : parRaw[d]? = some parRaw[d] := List.getElem?_eq_getElem hd
    set chosen := if isTotalArithInterval (stripEmptyGuardReq req[d]) &&
        intervalAlwaysInt ap r omvs (stripEmptyGuardReq req[d]) then stripEmptyGuardReq req[d] else req[d]
    have hGetS : (stripAndIntersectReq ap r omvs req parRaw)[d]? = some (IntervalExpr.intersect chosen parRaw[d]) := by
      simp [stripAndIntersectReq, List.getElem?_range (show d < max req.length parRaw.length by omega), hrD, hpD, chosen]
    obtain ⟨oiO, hGetO, hEvI⟩ := hMapO d _ hGetS
    have hChB : isBoundedInterval chosen = true := by
      dsimp only [chosen]; split
      · exact isBoundedInterval_stripEmptyGuardReq _ (List.all_eq_true.mp hReqB _ (List.mem_of_getElem? hrD))
      · exact List.all_eq_true.mp hReqB _ (List.mem_of_getElem? hrD)
    have hChS : IntervalSafe (fun _ => True) chosen := by
      dsimp only [chosen]; split
      · exact intervalSafe_stripEmptyGuardReq _ (hReqS _ (List.mem_of_getElem? hrD))
      · exact hReqS _ (List.mem_of_getElem? hrD)
    have hPB := List.all_eq_true.mp hParB _ (List.mem_of_getElem? hpD)
    have hPS := hParS _ (List.mem_of_getElem? hpD)
    obtain ⟨loA, hiA, loP, hiP, hEvCh, hEvP, hEqOi⟩ := evalPureInterval_intersect_inv hChB hPB hChS hPS hEvI
    exact ⟨loA, hiA, loP, hiP, hEvCh, hEvP, by rw [hGetO, hEqOi]; rfl⟩
  have hParOk : ∃ ePar, evalPureBox fnEnv env parRaw = .ok ePar :=
    evalPureBox_of_getElem?_ok parRaw fun d iv hd => by
      have hdLt : d < parRaw.length := (List.getElem?_eq_some_iff.mp hd).1
      have hivEq : parRaw[d] = iv := Option.some.inj (by rw [← List.getElem?_eq_getElem hdLt, hd])
      obtain ⟨_, _, loP, hiP, _, hEvP, _⟩ := hDimData d hdLt
      exact ⟨(some loP, some hiP), hivEq ▸ hEvP⟩
  obtain ⟨ePar, hEvPar⟩ := hParOk
  refine ⟨ePar, hEvPar, fun d iv hsD => ?_⟩
  have hdS : d < sub.length := (List.getElem?_eq_some_iff.mp hsD).1
  have hdR : d < req.length := by have := hSub.1; omega
  have hd : d < parRaw.length := by omega
  have hrD : req[d]? = some req[d] := List.getElem?_eq_getElem hdR
  have hpD : parRaw[d]? = some parRaw[d] := List.getElem?_eq_getElem hd
  obtain ⟨loA, hiA, loP, hiP, hEvCh, hEvP, hGetO⟩ := hDimData d hd
  have hIvSub := hSub.2 d iv req[d] hsD hrD
  have ⟨k, hk, oiSub, hEvSub, hSubCh⟩ :
      ∃ k ≤ 16, ∃ oiSub, evalPureInterval fnEnv env (stripEmptyGuardReqAux k iv) = .ok oiSub ∧
        OptIntervalSubset oiSub (some loA, some hiA) := by
    split at hEvCh
    · exact hIvSub.2 16 _ hEvCh
    · obtain ⟨oiS, hEvS, hSS⟩ := hIvSub.1 _ hEvCh
      exact ⟨0, Nat.zero_le 16, oiS, hEvS, hSS⟩
  refine ⟨k, hk, oiSub, hEvSub, fun oiP oiR hGetP hGetR x hxSub hxP => ?_⟩
  obtain ⟨oiP', hGetP', hEvP'⟩ := (evalPureBox_getElem?_ok hEvPar).2 d parRaw[d] hpD
  rw [hGetP, Option.some.injEq] at hGetP'; subst oiP'
  rw [hEvP, Except.ok.injEq] at hEvP'; subst oiP
  rw [hGetO, Option.some.injEq] at hGetR; subst oiR
  have hxA := optIntervalSubset_contains hSubCh hxSub
  exact ⟨fun lo hlo => by simp at hlo; subst lo; have := hxA.1 loA rfl; have := hxP.1 loP rfl; omega,
         fun hi hhi => by simp at hhi; subst hi; have := hxA.2 hiA rfl; have := hxP.2 hiP rfl; omega⟩

/-- Strong consumer coverage through `boxIntersect` given `BoxStripSub fnEnv env sub req`. -/
theorem boxIntersect_covers_sub_and_par {sub req parRaw : BoxExpr}
    (hLen : req.length = parRaw.length)
    (hReqB : isBoundedBox req = true) (hParB : isBoundedBox parRaw = true)
    (hReqS : BoxSafe (fun _ => True) req) (hParS : BoxSafe (fun _ => True) parRaw)
    {fnEnv : PureExprEnv} {env : Env}
    (hSub : BoxStripSub fnEnv env sub req) :
    BoxCoversSubAndPar fnEnv env sub parRaw (boxIntersect req parRaw) := by
  intro eOut hEvOut
  obtain ⟨eReq, ePar, hEvReq, hEvPar, _⟩ := evalPureBox_boxIntersect_inv hLen hReqB hParB hReqS hParS hEvOut
  refine ⟨ePar, hEvPar, fun d iv hsD => ?_⟩
  have hdS : d < sub.length := (List.getElem?_eq_some_iff.mp hsD).1
  have hdR : d < req.length := by have := hSub.1; omega
  have hd : d < parRaw.length := by omega
  have hrD : req[d]? = some req[d] := List.getElem?_eq_getElem hdR
  have hpD : parRaw[d]? = some parRaw[d] := List.getElem?_eq_getElem hd
  obtain ⟨oiR, hGetReq, hEvR⟩ := (evalPureBox_getElem?_ok hEvReq).2 d req[d] hrD
  obtain ⟨oiP, hGetPar, hEvP⟩ := (evalPureBox_getElem?_ok hEvPar).2 d parRaw[d] hpD
  obtain ⟨oiSub, hEvSub, hSubI⟩ := (hSub.2 d iv req[d] hsD hrD).1 _ hEvR
  refine ⟨0, Nat.zero_le 16, oiSub, hEvSub, fun oiP' oiO' hGP hGO x hxSub hxP => ?_⟩
  rw [hGetPar, Option.some.injEq] at hGP; subst oiP'
  have hGetB : (boxIntersect req parRaw)[d]? = some (IntervalExpr.intersect req[d] parRaw[d]) := by
    simp [boxIntersect, List.getElem?_range (show d < max req.length parRaw.length by omega), hrD, hpD]
  obtain ⟨oiO2, hGO2, hEvO2⟩ := (evalPureBox_getElem?_ok hEvOut).2 d _ hGetB
  rw [hGO, Option.some.injEq] at hGO2; subst oiO2
  obtain ⟨loA, hiA, loP, hiP, hEvA2, hEvP2, hEqO⟩ := evalPureInterval_intersect_inv
    (List.all_eq_true.mp hReqB _ (List.mem_of_getElem? hrD))
    (List.all_eq_true.mp hParB _ (List.mem_of_getElem? hpD))
    (hReqS _ (List.mem_of_getElem? hrD)) (hParS _ (List.mem_of_getElem? hpD)) hEvO2
  rw [hEvR, Except.ok.injEq] at hEvA2; subst oiR
  rw [hEvP, Except.ok.injEq] at hEvP2; subst oiP
  rw [hEqO]
  have hxA := optIntervalSubset_contains hSubI hxSub
  exact ⟨fun lo hlo => by simp [optIntervalIntersect] at hlo; subst lo; have := hxA.1 loA rfl; have := hxP.1 loP rfl; omega,
         fun hi hhi => by simp [optIntervalIntersect] at hhi; subst hi; have := hxA.2 hiA rfl; have := hxP.2 hiP rfl; omega⟩

theorem slideOutputDims_emptyReplicate (ap : AnalyzedPipeline) (sa : ScopeAnalysis)
    (origLMin? : Option Expr) (ancOMV : List (LoopRef × Var)) (f : Func) (sym : Var)
    (n : Nat) (allCons isTiled stepTotalOk : Bool) (st : LoopFoldState) (curB : BoxExpr) :
    ((List.replicate n emptyIntervalExpr).zipIdx).foldl
      (slideDimStep ap sa origLMin? ancOMV f sym (List.replicate n emptyIntervalExpr) allCons isTiled stepTotalOk)
      (st, curB) = (st, curB) := by
  suffices ∀ (items : List (IntervalExpr × Nat)) (acc : LoopFoldState × BoxExpr),
      (∀ p ∈ items, p.1 = emptyIntervalExpr) →
      items.foldl (slideDimStep ap sa origLMin? ancOMV f sym (List.replicate n emptyIntervalExpr) allCons isTiled stepTotalOk) acc = acc by
    refine this _ (st, curB) fun p hp => ?_
    obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hp
    rw [List.getElem_zipIdx] at hgk
    have h1 := congrArg Prod.fst hgk
    dsimp only at h1; rw [← h1]; exact List.getElem_replicate _
  intro items
  induction items with
  | nil => intro acc _; rfl
  | cons p rest ih =>
    intro acc hall
    rw [List.foldl_cons]
    have hp1 : p.1 = emptyIntervalExpr := hall p List.mem_cons_self
    have hStep : slideDimStep ap sa origLMin? ancOMV f sym (List.replicate n emptyIntervalExpr) allCons isTiled stepTotalOk acc p = acc := by
      rcases acc with ⟨s, cb⟩; rcases p with ⟨iv, d⟩
      dsimp only at hp1; subst iv
      have hNm : intervalMentionsVar sa.loopVar emptyIntervalExpr = false := by
        simp [intervalMentionsVar, emptyIntervalExpr, exprMentionsVar]
      simp [slideDimStep, hNm]
    rw [hStep]
    exact ih acc fun q hq => hall q (List.mem_cons_of_mem _ hq)

/-! ### Auxiliary Lemmas for Sliding & Folding Certification -/

theorem intervalMentionsVar_eq_false_iff {v : Var} {iv : IntervalExpr} :
    intervalMentionsVar v iv = false ↔
      (∀ e, iv.min = some e → exprMentionsVar v e = false) ∧
      (∀ e, iv.max = some e → exprMentionsVar v e = false) := by
  unfold intervalMentionsVar
  cases hMin : iv.min <;> cases hMax : iv.max <;> simp

theorem evalPureInterval_set_nonmention {fnEnv : PureExprEnv} {env : Env}
    {v : Var} {val : RuntimeVal} {iv : IntervalExpr}
    (hnm : intervalMentionsVar v iv = false) :
    evalPureInterval fnEnv (env.set v val) iv = evalPureInterval fnEnv env iv := by
  obtain ⟨hMin, hMax⟩ := intervalMentionsVar_eq_false_iff.mp hnm
  unfold evalPureInterval
  cases h1 : iv.min with
  | none =>
    cases h2 : iv.max with
    | none => rfl
    | some e2 => simp only [evalPureInt_set_nonmention fnEnv env val (hMax e2 h2)]
  | some e1 =>
    cases h2 : iv.max with
    | none => simp only [evalPureInt_set_nonmention fnEnv env val (hMin e1 h1)]
    | some e2 =>
      simp only [evalPureInt_set_nonmention fnEnv env val (hMin e1 h1),
                 evalPureInt_set_nonmention fnEnv env val (hMax e2 h2)]

theorem boxMentionsVarExcept_eq_false_imp {v : Var} {skip : Nat} {box : BoxExpr}
    (hF : boxMentionsVarExcept v skip box = false) {d : Nat} (hne : d ≠ skip)
    {iv : IntervalExpr} (hGet : box[d]? = some iv) :
    intervalMentionsVar v iv = false := by
  unfold boxMentionsVarExcept at hF
  have hd : d < box.length := (List.getElem?_eq_some_iff.mp hGet).1
  have hMem : (iv, d) ∈ box.zipIdx := by
    have hZ : (box.zipIdx)[d]? = some (iv, d) := by
      simp [List.getElem?_zipIdx, hGet]
    exact List.mem_of_getElem? hZ
  have hAll := Bool.eq_false_iff.mp hF
  cases hM : intervalMentionsVar v iv with
  | false => rfl
  | true =>
    exfalso
    apply hAll
    rw [List.any_eq_true]
    exact ⟨(iv, d), hMem, by simp [bne_iff_ne.mpr hne, hM]⟩

theorem isAlwaysIntVar_mono {ap : AnalyzedPipeline} {a b : LoopRef}
    (hwf : ap.spec.loops.TreeWellFormed) (hb : b < ap.spec.loops.size)
    (hab : ap.spec.loops.Ancestor a b) {omvs₁ omvs₂ : List (LoopRef × Var)}
    (hSub : ∀ p ∈ omvs₁, p ∈ omvs₂) {v : Var}
    (h : isAlwaysIntVar ap a omvs₁ v = true) :
    isAlwaysIntVar ap b omvs₂ v = true := by
  have ha : a < ap.spec.loops.size := Nat.lt_of_le_of_lt (LoopNest.Ancestor_le hwf hb hab) hb
  unfold isAlwaysIntVar at h ⊢
  simp only [Bool.or_eq_true, decide_eq_true_eq, List.any_eq_true, Bool.and_eq_true, beq_iff_eq] at h ⊢
  rcases h with ((h1 | h2) | ⟨i, hi, hAnc, hEq⟩) | ⟨⟨r', mv⟩, hMem, hAnc, hEq⟩
  · exact Or.inl (Or.inl (Or.inl h1))
  · exact Or.inl (Or.inl (Or.inr h2))
  · left; right
    refine ⟨i, hi, ?_, hEq⟩
    exact (LoopNest.isAncestor_iff_Ancestor hwf hb).mpr
      (LoopNest.Ancestor.trans ((LoopNest.isAncestor_iff_Ancestor hwf ha).mp hAnc) hab)
  · right
    refine ⟨(r', mv), hSub _ hMem, ?_, hEq⟩
    exact (LoopNest.isAncestor_iff_Ancestor hwf hb).mpr
      (LoopNest.Ancestor.trans ((LoopNest.isAncestor_iff_Ancestor hwf ha).mp hAnc) hab)

theorem exprAlwaysInt_mono {ap : AnalyzedPipeline} {a b : LoopRef}
    (hwf : ap.spec.loops.TreeWellFormed) (hb : b < ap.spec.loops.size)
    (hab : ap.spec.loops.Ancestor a b) {omvs₁ omvs₂ : List (LoopRef × Var)}
    (hSub : ∀ p ∈ omvs₁, p ∈ omvs₂) {e : Expr}
    (hnb : exprHasNoBufField e = true)
    (h : exprAlwaysInt ap a omvs₁ e = true) :
    exprAlwaysInt ap b omvs₂ e = true := by
  unfold exprAlwaysInt at h ⊢
  simp only [Bool.not_eq_true'] at h ⊢
  cases hu : exprUsesVarPred (fun v => !isAlwaysIntVar ap b omvs₂ v) e with
  | false => rfl
  | true =>
    exfalso
    obtain ⟨v, hvP, hvm⟩ := exprUsesVarPred_imp_mentionsVar e hu
    simp only [Bool.not_eq_true'] at hvP
    have h1 := exprAlwaysInt_imp hnb (by unfold exprAlwaysInt; rw [h]; rfl) hvm
    have h2 := isAlwaysIntVar_mono hwf hb hab hSub h1
    rw [h2] at hvP; simp at hvP

theorem intervalAlwaysInt_mono {ap : AnalyzedPipeline} {a b : LoopRef}
    (hwf : ap.spec.loops.TreeWellFormed) (hb : b < ap.spec.loops.size)
    (hab : ap.spec.loops.Ancestor a b) {omvs₁ omvs₂ : List (LoopRef × Var)}
    (hSub : ∀ p ∈ omvs₁, p ∈ omvs₂) {iv : IntervalExpr}
    (hT : isTotalArithInterval iv = true)
    (h : intervalAlwaysInt ap a omvs₁ iv = true) :
    intervalAlwaysInt ap b omvs₂ iv = true := by
  cases h1 : iv.min with
  | none => simp [isTotalArithInterval, h1] at hT
  | some loE =>
    cases h2 : iv.max with
    | none => simp [isTotalArithInterval, h1, h2] at hT
    | some hiE =>
      simp only [isTotalArithInterval, h1, h2, Bool.and_eq_true] at hT
      simp only [intervalAlwaysInt, h1, h2, Bool.and_eq_true] at h ⊢
      exact ⟨exprAlwaysInt_mono hwf hb hab hSub (isTotalArithExpr_noBufField hT.1) h.1,
             exprAlwaysInt_mono hwf hb hab hSub (isTotalArithExpr_noBufField hT.2) h.2⟩

theorem intEnvWithOMV_mono {ap : AnalyzedPipeline} {a b : LoopRef}
    (hab : ap.spec.loops.Ancestor a b) {omvs₁ omvs₂ : List (LoopRef × Var)}
    (hSub : ∀ p ∈ omvs₁, p ∈ omvs₂) {env : Env}
    (h : IntEnvWithOMV ap b omvs₂ env) :
    IntEnvWithOMV ap a omvs₁ env :=
  ⟨h.1, h.2.1,
   fun r' hr1 hrAnc => h.2.2.1 r' hr1 (LoopNest.Ancestor.trans hrAnc hab),
   fun r' mv hMem hrAnc => h.2.2.2 r' mv (hSub _ hMem) (LoopNest.Ancestor.trans hrAnc hab)⟩

theorem intEnvWithOMV_set_nonmem {ap : AnalyzedPipeline} {r : LoopRef}
    (ha : AnalyzedValid ap.spec ap) (hr : r < ap.spec.loops.size)
    {omvs : List (LoopRef × Var)} {env : Env}
    (hEnv : IntEnvWithOMV ap r omvs env) {v : Var} {val : RuntimeVal}
    (hFresh : ap.nextVarId ≤ v.id)
    (hNotOmv : ∀ p ∈ omvs, p.2 ≠ v) :
    IntEnvWithOMV ap r omvs (env.set v val) := by
  have hv := ha.resolved_valid
  have hSanLe : ap.sanitizer.nextVarId ≤ ap.nextVarId := ha.san_next_le
  have hInitLe : ap.sanitizer.initVarId ≤ ap.sanitizer.nextVarId := ha.san_wf.init_le
  have hNextEq := hv.nextVarId_eq
  have hSanInit := ha.san_init
  refine ⟨fun w hw => ?_, fun p hp => ?_, fun a ha1 hAnc => ?_, fun a mv hMem hAnc => ?_⟩
  · have hne : w ≠ v := by
      intro hEq; subst hEq
      have := mem_args_le_specMaxVarId hw
      have hSzPos : 0 < ap.spec.loops.size := Nat.succ_pos _
      omega
    rw [Env.set_ne env val hne]; exact hEnv.1 w hw
  · have hne : p.1 ≠ v := by
      intro hEq; subst hEq
      have := (ha.san_wf.repl_bounds p hp).2.1
      omega
    rw [Env.set_ne env val hne]; exact hEnv.2.1 p hp
  · have haLt : a < ap.spec.loops.size := Nat.lt_of_le_of_lt (LoopNest.Ancestor_le hv.tree_wf hr hAnc) hr
    have hne : ap.resolved.loopVar a ≠ v := by
      intro hEq
      have hfr := resolved_loopVars_fresh hv ha1 haLt
      rw [hEq] at hfr; omega
    rw [Env.set_ne env val hne]; exact hEnv.2.2.1 a ha1 hAnc
  · have hne : mv ≠ v := hNotOmv (a, mv) hMem
    rw [Env.set_ne env val hne]; exact hEnv.2.2.2 a mv hMem hAnc

theorem intEnvWithOMV_set_loopVar {ap : AnalyzedPipeline} {r : LoopRef}
    (ha : AnalyzedValid ap.spec ap) (hr1 : 1 ≤ r) (hr : r < ap.spec.loops.size)
    {omvs : List (LoopRef × Var)} {parEnv : Env}
    (hPar : IntEnvWithOMV ap (ap.spec.loops.parentOf r) omvs parEnv)
    (hOmvsFresh : ∀ p ∈ omvs, ap.nextVarId ≤ p.2.id)
    (hOmvsNeR : ∀ p ∈ omvs, p.1 ≠ r)
    (x : Int) :
    IntEnvWithOMV ap r omvs (parEnv.set (ap.resolved.loopVar r) (.int x)) := by
  have hv := ha.resolved_valid
  have hfr := resolved_loopVars_fresh hv hr1 hr
  have hSanLe : ap.sanitizer.nextVarId ≤ ap.nextVarId := ha.san_next_le
  have hInitLe : ap.sanitizer.initVarId ≤ ap.sanitizer.nextVarId := ha.san_wf.init_le
  have hSanInit := ha.san_init
  have hBaseEq := hv.baseVarId_eq
  refine ⟨fun w hw => ?_, fun p hp => ?_, fun a ha1 hAnc => ?_, fun a mv hMem hAnc => ?_⟩
  · have hne : w ≠ ap.resolved.loopVar r := by
      intro hEq; rw [hEq] at hw
      have := mem_args_le_specMaxVarId hw; omega
    rw [Env.set_ne parEnv (.int x) hne]; exact hPar.1 w hw
  · have hne : p.1 ≠ ap.resolved.loopVar r := by
      intro hEq; have := (ha.san_wf.repl_bounds p hp).1; rw [hEq] at this; omega
    rw [Env.set_ne parEnv (.int x) hne]; exact hPar.2.1 p hp
  · by_cases har : a = r
    · subst har; exact ⟨x, by simp [Env.set]⟩
    · have hAncP := (LoopNest.Ancestor_parentOf_of_ne har hAnc).2
      have haLt : a < ap.spec.loops.size := Nat.lt_of_le_of_lt (LoopNest.Ancestor_le hv.tree_wf hr hAnc) hr
      have hne : ap.resolved.loopVar a ≠ ap.resolved.loopVar r := by
        intro hEq
        rw [hv.loopVar_eq a haLt, hv.loopVar_eq r hr] at hEq
        have hid := congrArg Var.id hEq; dsimp at hid
        exact har (by dsimp [LoopRef] at *; omega)
      rw [Env.set_ne parEnv (.int x) hne]; exact hPar.2.2.1 a ha1 hAncP
  · have hne : mv ≠ ap.resolved.loopVar r := by
      intro hEq; have hF := hOmvsFresh (a, mv) hMem; dsimp at hF; rw [hEq] at hF; omega
    have har : a ≠ r := hOmvsNeR (a, mv) hMem
    have hAncP := (LoopNest.Ancestor_parentOf_of_ne har hAnc).2
    rw [Env.set_ne parEnv (.int x) hne]; exact hPar.2.2.2 a mv hMem hAncP

theorem intEnvWithOMV_set_omv_loopVar {ap : AnalyzedPipeline} {r : LoopRef}
    (ha : AnalyzedValid ap.spec ap) (hr1 : 1 ≤ r) (hr : r < ap.spec.loops.size)
    {omvs : List (LoopRef × Var)} {parEnv : Env}
    (hPar : IntEnvWithOMV ap (ap.spec.loops.parentOf r) omvs parEnv)
    (hOmvsFresh : ∀ p ∈ omvs, ap.nextVarId ≤ p.2.id)
    (hOmvsNeR : ∀ p ∈ omvs, p.1 ≠ r)
    {mv : Var} (hMvFresh : ap.nextVarId ≤ mv.id) (hMvNotOmv : ∀ p ∈ omvs, p.2 ≠ mv)
    (lbLo x : Int) :
    IntEnvWithOMV ap r ((r, mv) :: omvs) ((parEnv.set mv (.int lbLo)).set (ap.resolved.loopVar r) (.int x)) := by
  have hv := ha.resolved_valid
  have hParLt : ap.spec.loops.parentOf r < ap.spec.loops.size :=
    Nat.lt_trans (LoopNest.parentOf_lt hv.tree_wf (Nat.ne_of_gt hr1) hr) hr
  have hPar1 : IntEnvWithOMV ap (ap.spec.loops.parentOf r) omvs (parEnv.set mv (.int lbLo)) :=
    intEnvWithOMV_set_nonmem ha hParLt hPar hMvFresh hMvNotOmv
  have hBase := intEnvWithOMV_set_loopVar ha hr1 hr hPar1 hOmvsFresh hOmvsNeR x
  have hMvNeLv : mv ≠ ap.resolved.loopVar r := by
    have hfr := resolved_loopVars_fresh hv hr1 hr
    have hSanLe : ap.sanitizer.nextVarId ≤ ap.nextVarId := ha.san_next_le
    have hInitLe : ap.sanitizer.initVarId ≤ ap.sanitizer.nextVarId := ha.san_wf.init_le
    have hSanInit := ha.san_init
    intro hEq; rw [hEq] at hMvFresh; omega
  refine ⟨hBase.1, hBase.2.1, hBase.2.2.1, fun a mv' hMem hAnc => ?_⟩
  rcases List.mem_cons.mp hMem with hEq | hOld
  · simp only [Prod.mk.injEq] at hEq; rcases hEq with ⟨_, rfl⟩
    exact ⟨lbLo, by rw [Env.set_ne (parEnv.set mv' (.int lbLo)) (.int x) hMvNeLv]; simp [Env.set]⟩
  · exact hBase.2.2.2 a mv' hOld hAnc

theorem allConsumersInLoop_imp {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap) {r : LoopRef} (hr : r < spec.loops.size) {sym : Var}
    (hAll : allConsumersInLoop ap r sym = true) :
    sym ∉ spec.outputs ∧
    ∀ g ∈ spec.funcs, (∃ inp ∈ g.inputs, inp.buffer = sym) →
      spec.loops.Ancestor r (ap.resolved.computeAt g.id) := by
  have hspec := ha.spec_eq
  have hv := ha.resolved_valid
  subst hspec
  unfold allConsumersInLoop at hAll
  simp only [Bool.and_eq_true, Bool.not_eq_true', decide_eq_false_iff_not, List.all_eq_true] at hAll
  refine ⟨hAll.1, fun g hg ⟨inp, hinp, hEq⟩ => ?_⟩
  have hG := hAll.2 g hg
  simp only [Bool.or_eq_true, Bool.not_eq_true'] at hG
  rcases hG with hNoIn | hAncB
  · exfalso
    have : g.inputs.any (fun i => i.buffer == sym) = true :=
      List.any_eq_true.mpr ⟨inp, hinp, beq_iff_eq.mpr hEq⟩
    rw [this] at hNoIn; simp at hNoIn
  · have hCompLt : ap.resolved.computeAt g.id < ap.spec.loops.size :=
      (hv.func_scopes_valid g hg).2.1
    exact (LoopNest.isAncestor_iff_Ancestor hv.tree_wf hCompLt).mp hAncB

theorem isSlideFoldCandidate_imp {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap) {r : LoopRef} (hr1 : 1 ≤ r) (hr : r < spec.loops.size)
    {bfs : List BufferFoldInfo} {sym : Var}
    (hCand : isSlideFoldCandidate ap r bfs sym = true) :
    ∃ n bf, ap.findNode? sym = some n ∧
      findBufFoldList? bfs sym = some bf ∧
      n.isInput = false ∧ n.isOutput = false ∧ n.isConstant = false ∧
      spec.loops.Ancestor n.storeAt (spec.loops.parentOf r) ∧
      bf.slideInfo? = none ∧
      (∀ prod copyOp, spec.findProducer? sym = some prod → prod.kind ≠ .copy copyOp false) := by
  have hspec := ha.spec_eq
  have hv := ha.resolved_valid
  subst hspec
  unfold isSlideFoldCandidate at hCand
  cases hn : ap.findNode? sym with
  | none => simp [hn] at hCand
  | some n =>
    simp only [hn] at hCand
    cases hbf : findBufFoldList? bfs sym with
    | none => simp [hbf] at hCand
    | some bf =>
      simp only [hbf, Bool.and_eq_true, Bool.not_eq_true', Option.isNone_iff_eq_none] at hCand
      have hParLt : ap.spec.loops.parentOf r < ap.spec.loops.size :=
        Nat.lt_trans (LoopNest.parentOf_lt hv.tree_wf (Nat.ne_of_gt hr1) hr) hr
      refine ⟨n, bf, rfl, rfl, hCand.1.1.1.1.1.1, hCand.1.1.1.1.1.2, hCand.1.1.1.1.2,
        (LoopNest.isAncestor_iff_Ancestor hv.tree_wf hParLt).mp hCand.1.2, hCand.2, ?_⟩
      intro prod copyOp hP hK
      have hU := hCand.1.1.2
      unfold isUnpaddedCopyProducer at hU
      simp [hP, hK] at hU

/-- Helper: `prevHi = substVar lv (lv - step) rawHi` is total, always-int, and evaluates to
    `rawHi` at `lv := x - stepVal`. -/
theorem evalPureInt_prevHi_spec {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap) {r : LoopRef} (hr1 : 1 ≤ r) (hr : r < spec.loops.size)
    {omvs : List (LoopRef × Var)} {step rawHi : Expr}
    (hStepT : isTotalArithExpr step = true) (hStepAI : exprAlwaysInt ap 0 [] step = true)
    (hHiT : isTotalArithExpr rawHi = true) (hHiAI : exprAlwaysInt ap r omvs rawHi = true) :
    let lv := ap.resolved.loopVar r
    let prevHi := substVar lv (.sub (.var lv) step) rawHi
    isTotalArithExpr prevHi = true ∧
    exprAlwaysInt ap r omvs prevHi = true ∧
    exprMentionsVar lv step = false ∧
    ∀ (fnEnv : PureExprEnv) (baseEnv : Env) (x stepVal : Int),
      (∀ v, isAlwaysIntVar ap r omvs v = true → v ≠ lv → ∃ val : Int, baseEnv v = some (.int val)) →
      evalPureInt fnEnv baseEnv step = .ok stepVal →
      evalPureInt fnEnv (baseEnv.set lv (.int x)) prevHi =
        evalPureInt fnEnv (baseEnv.set lv (.int (x - stepVal))) rawHi := by
  have hspec := ha.spec_eq; have hv := ha.resolved_valid; subst hspec
  intro lv prevHi
  have hStepNoLv : exprMentionsVar lv step = false := by
    cases hm : exprMentionsVar lv step with
    | false => rfl
    | true =>
      exfalso
      have hAI0 := exprAlwaysInt_imp (isTotalArithExpr_noBufField hStepT) hStepAI hm
      have hOk0 := isAlwaysIntVar_imp_okVar ha (Nat.succ_pos _) hAI0
      rcases hOk0 with hBase | ⟨_, _, hMem, _, _⟩
      · have hfr := resolved_loopVars_fresh hv hr1 hr
        dsimp only [lv] at hBase
        rcases hBase.2.2 with h1 | ⟨anc, ha1, _, hAnc0, _⟩ | h3
        · omega
        · have hLe := LoopNest.Ancestor_le hv.tree_wf (Nat.succ_pos _) hAnc0
          dsimp [LoopRef] at hLe ha1; omega
        · omega
      · simp at hMem
  have hSubT : isTotalArithExpr (.sub (.var lv) step) = true := by
    simp [Expr.sub, isTotalArithExpr, hStepT]
  have hPrevT : isTotalArithExpr prevHi = true :=
    isTotalArithExpr_substVar hSubT hHiT
  have hLvAI : isAlwaysIntVar ap r omvs lv = true := by
    unfold isAlwaysIntVar
    simp only [Bool.or_eq_true, List.any_eq_true, Bool.and_eq_true, beq_iff_eq]
    left; right
    refine ⟨r - 1, ?_, ?_, by rw [Nat.sub_add_cancel hr1]⟩
    · rw [List.mem_range]; dsimp [LoopRef] at hr1 hr; omega
    · rw [Nat.sub_add_cancel hr1]
      exact (LoopNest.isAncestor_iff_Ancestor hv.tree_wf hr).mpr (LoopNest.Ancestor.refl r)
  have hStepAIr : exprAlwaysInt ap r omvs step = true :=
    exprAlwaysInt_mono hv.tree_wf hr (LoopNest.root_ancestor hv.tree_wf hr) (by simp)
      (isTotalArithExpr_noBufField hStepT) hStepAI
  have hPrevAI : exprAlwaysInt ap r omvs prevHi = true := by
    unfold exprAlwaysInt; simp only [Bool.not_eq_true']
    cases hu : exprUsesVarPred (fun v => !isAlwaysIntVar ap r omvs v) prevHi with
    | false => rfl
    | true =>
      exfalso
      obtain ⟨v, hvP, hvm⟩ := exprUsesVarPred_imp_mentionsVar prevHi hu
      simp only [Bool.not_eq_true'] at hvP
      rcases exprMentionsVar_substVar rawHi hHiT hvm with ⟨hmHi, _⟩ | ⟨_, hmRep⟩
      · have := exprAlwaysInt_imp (isTotalArithExpr_noBufField hHiT) hHiAI hmHi
        rw [this] at hvP; simp at hvP
      · simp only [Expr.sub, exprMentionsVar, Bool.or_eq_true, beq_iff_eq] at hmRep
        rcases hmRep with rfl | hmSt
        · rw [hLvAI] at hvP; simp at hvP
        · have := exprAlwaysInt_imp (isTotalArithExpr_noBufField hStepT) hStepAIr hmSt
          rw [this] at hvP; simp at hvP
  refine ⟨hPrevT, hPrevAI, hStepNoLv, fun fnEnv baseEnv x stepVal _ hEvStep => ?_⟩
  have hEvSt2 : evalPureInt fnEnv (baseEnv.set lv (.int x)) step = .ok stepVal := by
    rw [evalPureInt_set_nonmention _ _ _ hStepNoLv]; exact hEvStep
  have hEvLv : evalPureInt fnEnv (baseEnv.set lv (.int x)) (.var lv) = .ok x :=
    evalPureInt_var_ok (by simp [Env.set])
  have hEvRep : evalPureInt fnEnv (baseEnv.set lv (.int x)) (.sub (.var lv) step) = .ok (x - stepVal) := by
    unfold Expr.sub
    exact evalPureInt_binOp (isTotalArithExpr_isPure hStepT) hEvLv hEvSt2
  rw [evalPureInt_substVar hSubT hEvRep hHiT]
  congr 1
  funext w
  by_cases hw : w = lv
  · subst hw; simp [Env.set]
  · simp [Env.set, beq_false_of_ne hw]

/-! ### Modular Invariant Predicates for `slideAndFold` Certification -/

/-- Validated per-dimension fold entry relative to a lookup of `rawBounds` and `origMinVars`. -/
def DimFoldValidAt (ap : AnalyzedPipeline)
    (rawAt : LoopRef → Var → Option BoxExpr)
    (omvsAt : LoopRef → List (LoopRef × Var))
    (b : BufferExpr) (d : Nat) (fi : DimFoldInfo) : Prop :=
  fi.factor > 0 ∧
  fi.loopRef < ap.spec.loops.size ∧
  ap.spec.loops.Ancestor (ap.resolved.storeAt b.sym) fi.loopRef ∧
  (∀ prod, ap.spec.findProducer? b.sym = some prod →
    ap.spec.loops.Ancestor fi.loopRef (ap.resolved.computeAt prod.id)) ∧
  (fi.loopRef ≠ ap.resolved.storeAt b.sym →
    1 ≤ fi.loopRef ∧
    ap.spec.loops.Ancestor (ap.resolved.storeAt b.sym) (ap.spec.loops.parentOf fi.loopRef) ∧
    (∀ g ∈ ap.spec.funcs, (∃ inp ∈ g.inputs, inp.buffer = b.sym) →
      ap.spec.loops.Ancestor fi.loopRef (ap.resolved.computeAt g.id)) ∧
    (∀ prod copyOp, ap.spec.findProducer? b.sym = some prod → prod.kind ≠ .copy copyOp false)) ∧
  (∀ rawB, rawAt fi.loopRef b.sym = some rawB →
    ∀ fnEnv env eRaw,
      IntEnvWithOMV ap fi.loopRef (omvsAt fi.loopRef) env →
      (∀ sa, 1 ≤ fi.loopRef → ap.findScope? fi.loopRef = some sa →
        ∃ s : Int, evalPureInt fnEnv env sa.step = .ok s) →
      evalPureBox fnEnv env rawB = .ok eRaw →
      ∀ lo hi, eRaw[d]? = some (some lo, some hi) → hi - lo + 1 ≤ fi.factor)

/-- Validated per-buffer slide entry for a finalized loop `si.loopRef`. -/
def SlideValidAt (ap : AnalyzedPipeline)
    (sfiAt : LoopRef → Option ScopeFoldInfo)
    (omvsAt : LoopRef → List (LoopRef × Var))
    (b : BufferExpr) (si : SlideInfo) : Prop :=
  1 ≤ si.loopRef ∧ si.loopRef < ap.spec.loops.size ∧
  ap.spec.loops.Ancestor (ap.resolved.storeAt b.sym) (ap.spec.loops.parentOf si.loopRef) ∧
  (∀ prod, ap.spec.findProducer? b.sym = some prod →
    ap.spec.loops.Ancestor si.loopRef (ap.resolved.computeAt prod.id) ∧
    (ap.resolved.computeAt prod.id = si.loopRef ∨
      ∃ c, ap.spec.loops.directChildOf si.loopRef (ap.resolved.computeAt prod.id) = some c ∧
        ∃ g ∈ ap.spec.funcs, (∃ inp ∈ g.inputs, inp.buffer = b.sym) ∧
          ¬ ap.spec.loops.Ancestor c (ap.resolved.computeAt g.id))) ∧
  si.dim < b.dims.length ∧
  (∀ d, (b.sym, d) ∉ ap.resolved.loopCrops si.loopRef) ∧
  ∀ sa sfi rawB curB,
    ap.findScope? si.loopRef = some sa →
    sfiAt si.loopRef = some sfi →
    getBoxAssoc sfi.rawBounds b.sym = some rawB →
    getBoxAssoc sfi.curBounds b.sym = some curB →
    (∀ d', d' ≠ si.dim → ∀ iv, rawB[d']? = some iv →
      intervalMentionsVar sa.loopVar iv = false ∧ curB[d']? = some iv) ∧
    ∃ rawD curD, rawB[si.dim]? = some rawD ∧ curB[si.dim]? = some curD ∧
      ∀ fnEnv parEnv stepVal lbLo lbHi,
        IntEnvWithOMV ap (ap.spec.loops.parentOf si.loopRef) (omvsAt (ap.spec.loops.parentOf si.loopRef)) parEnv →
        evalPureInt fnEnv parEnv sa.step = .ok stepVal → 0 < stepVal →
        evalPureInterval fnEnv parEnv sfi.loopBounds = .ok (some lbLo, some lbHi) →
        let envAt : Int → Env := fun x =>
          match sfi.origMinVar? with
          | some mv => (parEnv.set mv (.int lbLo)).set sa.loopVar (.int x)
          | none => parEnv.set sa.loopVar (.int x)
        (∀ x : Int, ∃ rLo rHi sLo,
          evalPureInterval fnEnv (envAt x) rawD = .ok (some rLo, some rHi) ∧
          evalPureInterval fnEnv (envAt x) curD = .ok (some sLo, some rHi) ∧
          rLo ≤ sLo) ∧
        (∀ x₁ x₂ rLo₁ rHi₁ rLo₂ rHi₂, x₁ ≤ x₂ →
          evalPureInterval fnEnv (envAt x₁) rawD = .ok (some rLo₁, some rHi₁) →
          evalPureInterval fnEnv (envAt x₂) rawD = .ok (some rLo₂, some rHi₂) →
          rLo₁ ≤ rLo₂ ∧ rHi₁ ≤ rHi₂) ∧
        (∀ rLo rHi sLo,
          evalPureInterval fnEnv (envAt lbLo) rawD = .ok (some rLo, some rHi) →
          evalPureInterval fnEnv (envAt lbLo) curD = .ok (some sLo, some rHi) →
          sLo ≤ rLo) ∧
        (∀ x pLo pHi rLo rHi sLo, lbLo < x →
          evalPureInterval fnEnv (envAt (x - stepVal)) rawD = .ok (some pLo, some pHi) →
          evalPureInterval fnEnv (envAt x) rawD = .ok (some rLo, some rHi) →
          evalPureInterval fnEnv (envAt x) curD = .ok (some sLo, some rHi) →
          sLo ≤ max rLo (pHi + 1))

/-- Intermediate sliding certificate for a buffer slid in the active loop `sa.ref` while
    `curShift` and `origMinVar?` may still grow from later outputs in the same loop. -/
def SlidePendingInLoop (ap : AnalyzedPipeline) (sa : ScopeAnalysis)
    (origLoopBounds : IntervalExpr) (ancOMV : List (LoopRef × Var))
    (rawMap curMap : List (Var × BoxExpr))
    (curShift : Int) (origMinVar? : Option Var) (b : BufferExpr) (d : Nat) : Prop :=
  let r := sa.ref
  let lv := sa.loopVar
  let curOMV := match origMinVar? with | some mv => (r, mv) :: ancOMV | none => ancOMV
  ap.spec.loops.Ancestor (ap.resolved.storeAt b.sym) (ap.spec.loops.parentOf r) ∧
  (∀ prod, ap.spec.findProducer? b.sym = some prod →
    ap.spec.loops.Ancestor r (ap.resolved.computeAt prod.id) ∧
    (ap.resolved.computeAt prod.id = r ∨
      ∃ c, ap.spec.loops.directChildOf r (ap.resolved.computeAt prod.id) = some c ∧
        ∃ g ∈ ap.spec.funcs, (∃ inp ∈ g.inputs, inp.buffer = b.sym) ∧
          ¬ ap.spec.loops.Ancestor c (ap.resolved.computeAt g.id))) ∧
  d < b.dims.length ∧
  (∀ d', (b.sym, d') ∉ ap.resolved.loopCrops r) ∧
  ∀ rawB curB,
    getBoxAssoc rawMap b.sym = some rawB →
    getBoxAssoc curMap b.sym = some curB →
    (∀ d', d' ≠ d → ∀ iv, rawB[d']? = some iv →
      intervalMentionsVar lv iv = false ∧ curB[d']? = some iv) ∧
    ∃ rawLo rawHi curLo,
      rawB[d]? = some ⟨some rawLo, some rawHi⟩ ∧
      curB[d]? = some ⟨some curLo, some rawHi⟩ ∧
      isTotalArithExpr rawLo = true ∧ isTotalArithExpr rawHi = true ∧
      isTotalArithExpr sa.step = true ∧ exprAlwaysInt ap 0 [] sa.step = true ∧
      exprAlwaysInt ap r curOMV rawLo = true ∧ exprAlwaysInt ap r curOMV rawHi = true ∧
      isMonoNonDec lv rawLo = true ∧ isMonoNonDec lv rawHi = true ∧
      let prevHi := substVar lv (.sub (.var lv) sa.step) rawHi
      let newMin := Expr.max rawLo (.add prevHi (.const 1))
      ((curLo = newMin ∧
        ∃ origMin sh₀ sh,
          origLoopBounds.min = some origMin ∧
          exprMentionsVar lv origMin = false ∧
          0 ≤ sh ∧ sh ≤ curShift ∧
          findWarmupShift lv sa.step origMin sh₀ ⟨some rawLo, some rawHi⟩ = some sh) ∨
       (∃ mv, origMinVar? = some mv ∧
          curLo = Expr.select (.le (.var lv) (.var mv)) rawLo newMin))

def slideBaseEnv (origMinVar? : Option Var) (parEnv : Env) (lbLo : Int) : Env :=
  match origMinVar? with
  | some mv => parEnv.set mv (.int lbLo)
  | none => parEnv

/-- Convert a finished `SlidePendingInLoop` certificate at loop `sa.ref` into the 4-clause
    sliding validity predicate on `sfi.loopBounds` and `sfi.origMinVar?`. -/
theorem slidePending_to_valid_clauses {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap) {sa : ScopeAnalysis}
    (hr1 : 1 ≤ sa.ref) (hrLt : sa.ref < spec.loops.size) (hLvEq : sa.loopVar = ap.resolved.loopVar sa.ref)
    {origLoopBounds : IntervalExpr}
    {ancOMV : List (LoopRef × Var)}
    (hAncFresh : ∀ p ∈ ancOMV, ap.nextVarId ≤ p.2.id)
    (hAncNeR : ∀ p ∈ ancOMV, p.1 ≠ sa.ref)
    {rawMap curMap : List (Var × BoxExpr)} {curShift : Int} {origMinVar? : Option Var}
    (hShiftNN : 0 ≤ curShift)
    (hMvFresh : ∀ mv, origMinVar? = some mv → ap.nextVarId ≤ mv.id ∧ ∀ p ∈ ancOMV, p.2 ≠ mv)
    (hOrigSafe : IntervalSafe (OkVarWithOMV ap (ap.spec.loops.parentOf sa.ref) ancOMV) origLoopBounds)
    (hAncLtNext : ∀ mv, origMinVar? = some mv → ∀ p ∈ ancOMV, p.2.id < mv.id)
    {b : BufferExpr} {d : Nat}
    (hPend : SlidePendingInLoop ap sa origLoopBounds ancOMV rawMap curMap curShift origMinVar? b d) :
    let finalLB : IntervalExpr :=
      if curShift > 0 then ⟨origLoopBounds.min.map (fun m => .sub m (.const curShift)), origLoopBounds.max⟩
      else origLoopBounds
    ∀ rawB curB,
      getBoxAssoc rawMap b.sym = some rawB →
      getBoxAssoc curMap b.sym = some curB →
      (∀ d', d' ≠ d → ∀ iv, rawB[d']? = some iv →
        intervalMentionsVar sa.loopVar iv = false ∧ curB[d']? = some iv) ∧
      ∃ rawD curD, rawB[d]? = some rawD ∧ curB[d]? = some curD ∧
        ∀ fnEnv parEnv stepVal lbLo lbHi,
          IntEnvWithOMV ap (ap.spec.loops.parentOf sa.ref) ancOMV parEnv →
          evalPureInt fnEnv parEnv sa.step = .ok stepVal → 0 < stepVal →
          evalPureInterval fnEnv parEnv finalLB = .ok (some lbLo, some lbHi) →
          let envAt : Int → Env := fun x => (slideBaseEnv origMinVar? parEnv lbLo).set sa.loopVar (.int x)
          (∀ x : Int, ∃ rLo rHi sLo,
            evalPureInterval fnEnv (envAt x) rawD = .ok (some rLo, some rHi) ∧
            evalPureInterval fnEnv (envAt x) curD = .ok (some sLo, some rHi) ∧
            rLo ≤ sLo) ∧
          (∀ x₁ x₂ rLo₁ rHi₁ rLo₂ rHi₂, x₁ ≤ x₂ →
            evalPureInterval fnEnv (envAt x₁) rawD = .ok (some rLo₁, some rHi₁) →
            evalPureInterval fnEnv (envAt x₂) rawD = .ok (some rLo₂, some rHi₂) →
            rLo₁ ≤ rLo₂ ∧ rHi₁ ≤ rHi₂) ∧
          (∀ rLo rHi sLo,
            evalPureInterval fnEnv (envAt lbLo) rawD = .ok (some rLo, some rHi) →
            evalPureInterval fnEnv (envAt lbLo) curD = .ok (some sLo, some rHi) →
            sLo ≤ rLo) ∧
          (∀ x pLo pHi rLo rHi sLo, lbLo < x →
            evalPureInterval fnEnv (envAt (x - stepVal)) rawD = .ok (some pLo, some pHi) →
            evalPureInterval fnEnv (envAt x) rawD = .ok (some rLo, some rHi) →
            evalPureInterval fnEnv (envAt x) curD = .ok (some sLo, some rHi) →
            sLo ≤ max rLo (pHi + 1)) := by
  have hspec := ha.spec_eq; have hv := ha.resolved_valid; subst hspec
  intro finalLB rawB curB hRaw hCur
  rcases hPend with ⟨_, _, _, _, hBody⟩
  obtain ⟨hOther, rawLo, rawHi, curLo, hGetR, hGetC, hLoT, hHiT, hStT, hStAI, hLoAI, hHiAI, hMonoLo, hMonoHi, hKind⟩ :=
    hBody rawB curB hRaw hCur
  refine ⟨hOther, ⟨some rawLo, some rawHi⟩, ⟨some curLo, some rawHi⟩, hGetR, hGetC, ?_⟩
  intro fnEnv parEnv stepVal lbLo lbHi hParEnv hEvStep _ hEvLB
  let curOMV := match origMinVar? with | some mv => (sa.ref, mv) :: ancOMV | none => ancOMV
  let baseEnv : Env := slideBaseEnv origMinVar? parEnv lbLo
  let envAt : Int → Env := fun x => baseEnv.set sa.loopVar (.int x)
  have hIntAt' : ∀ x, IntEnvWithOMV ap sa.ref curOMV (envAt x) := by
    intro x
    have hGen : ∀ (o : Option Var), (∀ mv, o = some mv → ap.nextVarId ≤ mv.id ∧ ∀ p ∈ ancOMV, p.2 ≠ mv) →
        IntEnvWithOMV ap sa.ref (match o with | some mv => (sa.ref, mv) :: ancOMV | none => ancOMV)
          ((slideBaseEnv o parEnv lbLo).set sa.loopVar (.int x)) := by
      intro o ho
      cases o with
      | none => rw [hLvEq]; exact intEnvWithOMV_set_loopVar ha hr1 hrLt hParEnv hAncFresh hAncNeR x
      | some mv =>
        obtain ⟨hMvF, hMvN⟩ := ho mv rfl
        rw [hLvEq]; exact intEnvWithOMV_set_omv_loopVar ha hr1 hrLt hParEnv hAncFresh hAncNeR hMvF hMvN lbLo x
    exact hGen origMinVar? hMvFresh
  have hBaseInt : ∀ v, isAlwaysIntVar ap sa.ref curOMV v = true → v ≠ sa.loopVar →
      ∃ val : Int, baseEnv v = some (.int val) := by
    intro v hAI hne
    obtain ⟨val, hvEq⟩ := isAlwaysIntVar_imp_intEnv ha hrLt (hIntAt' 0) hAI
    exact ⟨val, by dsimp only [envAt] at hvEq; rw [Env.set_ne baseEnv (.int 0) hne] at hvEq; exact hvEq⟩
  have hBaseStep : evalPureInt fnEnv baseEnv sa.step = .ok stepVal := by
    have hBS : ∀ (o : Option Var), (∀ mv, o = some mv → ap.nextVarId ≤ mv.id) →
        evalPureInt fnEnv (slideBaseEnv o parEnv lbLo) sa.step = .ok stepVal := by
      intro o ho
      cases o with
      | none => exact hEvStep
      | some mv =>
        have hNm : exprMentionsVar mv sa.step = false := by
          cases hm : exprMentionsVar mv sa.step with
          | false => rfl
          | true =>
            exfalso
            have hAI0 := exprAlwaysInt_imp (isTotalArithExpr_noBufField hStT) hStAI hm
            have hOk0 := isAlwaysIntVar_imp_okVar ha (Nat.succ_pos _) hAI0
            have hMvF := ho mv rfl
            have hSanLe := ha.san_next_le
            rcases hOk0 with hB | ⟨_, _, hM, _, _⟩
            · have := hB.1; omega
            · simp at hM
        dsimp only [slideBaseEnv]; rw [evalPureInt_set_nonmention _ _ _ hNm]; exact hEvStep
    exact hBS origMinVar? (fun mv hm => (hMvFresh mv hm).1)
  obtain ⟨hPrevT, _, _, hEvalPrev⟩ := evalPureInt_prevHi_spec ha hr1 hrLt hStT hStAI hHiT hHiAI
  rw [← hLvEq] at hPrevT hEvalPrev
  set prevHi := substVar sa.loopVar (.sub (.var sa.loopVar) sa.step) rawHi
  set newMin := Expr.max rawLo (.add prevHi (.const 1))
  have hNewMinP : isPureExpr newMin = true := by
    simp [newMin, Expr.max, Expr.add, isPureExpr, isTotalArithExpr_isPure hLoT, isTotalArithExpr_isPure hPrevT]
  have hEvalRaw : ∀ x, ∃ rLo rHi, evalPureInt fnEnv (envAt x) rawLo = .ok rLo ∧
      evalPureInt fnEnv (envAt x) rawHi = .ok rHi := fun x => by
    obtain ⟨rLo, h1⟩ := evalPureInt_total_of_alwaysInt (fnEnv := fnEnv) ha hrLt (hIntAt' x) hLoT hLoAI
    obtain ⟨rHi, h2⟩ := evalPureInt_total_of_alwaysInt (fnEnv := fnEnv) ha hrLt (hIntAt' x) hHiT hHiAI
    exact ⟨rLo, rHi, h1, h2⟩
  have hEvalNewMin : ∀ x rLo pHi,
      evalPureInt fnEnv (envAt x) rawLo = .ok rLo →
      evalPureInt fnEnv (envAt (x - stepVal)) rawHi = .ok pHi →
      evalPureInt fnEnv (envAt x) newMin = .ok (max rLo (pHi + 1)) := by
    intro x rLo pHi hRlo hPhi
    have hP : evalPureInt fnEnv (envAt x) prevHi = .ok pHi := by
      rw [hEvalPrev fnEnv baseEnv x stepVal hBaseInt hBaseStep]; exact hPhi
    have hAdd : evalPureInt fnEnv (envAt x) (.add prevHi (.const 1)) = .ok (pHi + 1) :=
      evalPureInt_binOp (op := .add) rfl hP (evalPureInt_const fnEnv (envAt x) 1)
    have hAddP : isPureExpr (.add prevHi (.const 1)) = true := by
      simp [Expr.add, isPureExpr, isTotalArithExpr_isPure hPrevT]
    exact evalPureInt_binOp (op := .max) hAddP hRlo hAdd
  -- Clause 2: monotonicity of `rawD`
  have hMonoRaw : ∀ x₁ x₂ rLo₁ rHi₁ rLo₂ rHi₂, x₁ ≤ x₂ →
      evalPureInterval fnEnv (envAt x₁) ⟨some rawLo, some rawHi⟩ = .ok (some rLo₁, some rHi₁) →
      evalPureInterval fnEnv (envAt x₂) ⟨some rawLo, some rawHi⟩ = .ok (some rLo₂, some rHi₂) →
      rLo₁ ≤ rLo₂ ∧ rHi₁ ≤ rHi₂ := by
    intro x₁ x₂ rLo₁ rHi₁ rLo₂ rHi₂ hle h1 h2
    obtain ⟨h1L, h1H⟩ := (evalPureInterval_iff fnEnv (envAt x₁) ⟨some rawLo, some rawHi⟩ (some rLo₁) (some rHi₁)).mp h1
    obtain ⟨h2L, h2H⟩ := (evalPureInterval_iff fnEnv (envAt x₂) ⟨some rawLo, some rawHi⟩ (some rLo₂) (some rHi₂)).mp h2
    have hBndLo : ∀ v, exprMentionsVar v rawLo = true → v ≠ sa.loopVar → ∃ val : Int, baseEnv v = some (.int val) :=
      fun v hm hne => hBaseInt v (exprAlwaysInt_imp (isTotalArithExpr_noBufField hLoT) hLoAI hm) hne
    have hBndHi : ∀ v, exprMentionsVar v rawHi = true → v ≠ sa.loopVar → ∃ val : Int, baseEnv v = some (.int val) :=
      fun v hm hne => hBaseInt v (exprAlwaysInt_imp (isTotalArithExpr_noBufField hHiT) hHiAI hm) hne
    exact ⟨(evalPureInt_isMono hle rawLo hLoT hBndLo rLo₁ rLo₂ h1L h2L).1 hMonoLo,
           (evalPureInt_isMono hle rawHi hHiT hBndHi rHi₁ rHi₂ h1H h2H).1 hMonoHi⟩
  -- Split on warmup vs `origMinVar` branch
  rcases hKind with ⟨hCurEq, origMin, sh₀, sh, hOrigMin, hOrigNoLv, hShNN, hShLe, hWS⟩ | ⟨mv, hOmvSome, hCurEq⟩
  · subst hCurEq
    obtain ⟨_, _, s, hStepEq, _, hWSSound⟩ := findWarmupShift_sound hWS
    have hsValEq : stepVal = s := by
      rw [hStepEq, evalPureInt_const] at hEvStep; exact (Except.ok.inj hEvStep).symm
    subst hsValEq
    -- Relate `lbLo` to `origLMinVal`
    have hOrigEval : ∃ origLMinVal, evalPureInt fnEnv parEnv origMin = .ok origLMinVal ∧ lbLo ≤ origLMinVal - sh := by
      by_cases hPos : curShift > 0
      · simp only [finalLB, hPos, ↓reduceIte, hOrigMin, Option.map_some] at hEvLB
        obtain ⟨hSubEv, _⟩ := (evalPureInterval_iff fnEnv parEnv _ (some lbLo) (some lbHi)).mp hEvLB
        dsimp only [OptEndpointEval] at hSubEv
        obtain ⟨oVal, cVal, hEvO, hEvC, hEqSub⟩ :=
          evalPureInt_binOp_inv (op := .sub) (Or.inr (Or.inl rfl)) rfl hSubEv
        rw [evalPureInt_const, Except.ok.injEq] at hEvC; subst cVal
        simp only [evalIntBinOp] at hEqSub
        exact ⟨oVal, hEvO, by omega⟩
      · simp only [finalLB, hPos, ↓reduceIte] at hEvLB
        have hSh0 : sh = 0 := by omega
        obtain ⟨hEvM, _⟩ := (evalPureInterval_iff fnEnv parEnv origLoopBounds (some lbLo) (some lbHi)).mp hEvLB
        rw [hOrigMin] at hEvM
        exact ⟨lbLo, hEvM, by omega⟩
    obtain ⟨origLMinVal, hEvOrigPar, hLbLe⟩ := hOrigEval
    have hEvOrigBase : evalPureInt fnEnv baseEnv origMin = .ok origLMinVal := by
      have hOB : ∀ (o : Option Var), (∀ mv, o = some mv → ap.nextVarId ≤ mv.id ∧ ∀ p ∈ ancOMV, p.2.id < mv.id) →
          evalPureInt fnEnv (slideBaseEnv o parEnv lbLo) origMin = .ok origLMinVal := by
        intro o ho
        cases o with
        | none => exact hEvOrigPar
        | some mv =>
          have hNm : exprMentionsVar mv origMin = false := by
            cases hm : exprMentionsVar mv origMin with
            | false => rfl
            | true =>
              exfalso
              have hOkO := (hOrigSafe.1 origMin hOrigMin).2.2 mv hm
              obtain ⟨hMvF, hAncLt⟩ := ho mv rfl
              have hSanLe := ha.san_next_le
              rcases hOkO with hB | ⟨a', mv', hMem', _, hEq'⟩
              · have := hB.1; omega
              · have hlt := hAncLt (a', mv') hMem'; dsimp at hlt; rw [← hEq'] at hlt; omega
          dsimp only [slideBaseEnv]; rw [evalPureInt_set_nonmention _ _ _ hNm]; exact hEvOrigPar
      exact hOB origMinVar? (fun mv hm => ⟨(hMvFresh mv hm).1, hAncLtNext mv hm⟩)
    refine ⟨fun x => ?_, hMonoRaw, ?_, ?_⟩
    · obtain ⟨rLo, rHi, h1, h2⟩ := hEvalRaw x
      obtain ⟨_, pHi, _, hP⟩ := hEvalRaw (x - stepVal)
      have hNM := hEvalNewMin x rLo pHi h1 hP
      exact ⟨rLo, rHi, max rLo (pHi + 1),
        (evalPureInterval_iff fnEnv (envAt x) ⟨some rawLo, some rawHi⟩ (some rLo) (some rHi)).mpr ⟨h1, h2⟩,
        (evalPureInterval_iff fnEnv (envAt x) ⟨some newMin, some rawHi⟩ (some (max rLo (pHi + 1))) (some rHi)).mpr ⟨hNM, h2⟩,
        le_max_left _ _⟩
    · intro rLo rHi sLo hEvR hEvC
      obtain ⟨hRlo, _⟩ := (evalPureInterval_iff fnEnv (envAt lbLo) ⟨some rawLo, some rawHi⟩ (some rLo) (some rHi)).mp hEvR
      obtain ⟨hClo, _⟩ := (evalPureInterval_iff fnEnv (envAt lbLo) ⟨some newMin, some rawHi⟩ (some sLo) (some rHi)).mp hEvC
      dsimp only [OptEndpointEval] at hRlo hClo
      obtain ⟨_, pHi, _, hP⟩ := hEvalRaw (lbLo - stepVal)
      have hNM := hEvalNewMin lbLo rLo pHi hRlo hP
      rw [hNM, Except.ok.injEq] at hClo; subst sLo
      have hPrevLe : pHi + 1 ≤ rLo :=
        hWSSound fnEnv baseEnv origLMinVal lbLo pHi rLo
          (by simp [isTotalArithInterval, hLoT, hHiT]) hOrigNoLv hEvOrigBase hLbLe
          (fun e he v hv hne => by
            simp at he; subst he
            exact hBaseInt v (exprAlwaysInt_imp (isTotalArithExpr_noBufField hLoT) hLoAI hv) hne)
          (fun e he v hv hne => by
            simp at he; subst he
            exact hBaseInt v (exprAlwaysInt_imp (isTotalArithExpr_noBufField hHiT) hHiAI hv) hne)
          (fun e he => by simp at he; subst he; exact hP)
          (fun e he => by simp at he; subst he; exact hRlo)
      omega
    · intro x pLo pHi rLo rHi sLo _ hEvP hEvR hEvC
      obtain ⟨_, hPhi⟩ := (evalPureInterval_iff fnEnv (envAt (x - stepVal)) ⟨some rawLo, some rawHi⟩ (some pLo) (some pHi)).mp hEvP
      obtain ⟨hRlo, _⟩ := (evalPureInterval_iff fnEnv (envAt x) ⟨some rawLo, some rawHi⟩ (some rLo) (some rHi)).mp hEvR
      obtain ⟨hClo, _⟩ := (evalPureInterval_iff fnEnv (envAt x) ⟨some newMin, some rawHi⟩ (some sLo) (some rHi)).mp hEvC
      dsimp only [OptEndpointEval] at hPhi hRlo hClo
      have hNM := hEvalNewMin x rLo pHi hRlo hPhi
      rw [hNM, Except.ok.injEq] at hClo; subst sLo; exact le_rfl
  · -- `origMinVar` fallback branch
    subst hCurEq
    have hMvNeLv : mv ≠ sa.loopVar := by
      obtain ⟨hMvF, _⟩ := hMvFresh mv hOmvSome
      have hfr := resolved_loopVars_fresh hv hr1 hrLt
      have hSanLe := ha.san_next_le
      have hInitLe := ha.san_wf.init_le
      have hSanInit := ha.san_init
      rw [hLvEq]; intro hEq; rw [hEq] at hMvF; omega
    have hBaseEqSome : baseEnv = parEnv.set mv (.int lbLo) := by simp [baseEnv, slideBaseEnv, hOmvSome]
    have hEnvAtMv : ∀ x, envAt x mv = some (.int lbLo) := fun x => by
      dsimp only [envAt]; rw [hBaseEqSome, Env.set_ne (parEnv.set mv (.int lbLo)) (.int x) hMvNeLv]; simp [Env.set]
    have hEvalSel : ∀ x rLo pHi,
        evalPureInt fnEnv (envAt x) rawLo = .ok rLo →
        evalPureInt fnEnv (envAt (x - stepVal)) rawHi = .ok pHi →
        evalPureInt fnEnv (envAt x) (Expr.select (.le (.var sa.loopVar) (.var mv)) rawLo newMin) =
          .ok (if x ≤ lbLo then rLo else max rLo (pHi + 1)) := by
      intro x rLo pHi hRlo hPhi
      have hNM := hEvalNewMin x rLo pHi hRlo hPhi
      have hLvOk : evalPureInt fnEnv (envAt x) (.var sa.loopVar) = .ok x :=
        evalPureInt_var_ok (by simp [envAt])
      have hMvOk : evalPureInt fnEnv (envAt x) (.var mv) = .ok lbLo :=
        evalPureInt_var_ok (hEnvAtMv x)
      have hCond : evalPureInt fnEnv (envAt x) (.le (.var sa.loopVar) (.var mv)) =
          .ok (if x ≤ lbLo then 1 else 0) := by
        unfold Expr.le
        have h := evalPureInt_binOp (op := .le) rfl hLvOk hMvOk
        simpa [evalIntBinOp, ofBool, decide_eq_true_eq] using h
      rw [evalPureInt_select (isTotalArithExpr_isPure hLoT) hNewMinP hCond]
      by_cases hle : x ≤ lbLo
      · simp [hle, hRlo]
      · simp [hle, hNM]
    refine ⟨fun x => ?_, hMonoRaw, ?_, ?_⟩
    · obtain ⟨rLo, rHi, h1, h2⟩ := hEvalRaw x
      obtain ⟨_, pHi, _, hP⟩ := hEvalRaw (x - stepVal)
      have hSel := hEvalSel x rLo pHi h1 hP
      refine ⟨rLo, rHi, if x ≤ lbLo then rLo else max rLo (pHi + 1),
        (evalPureInterval_iff fnEnv (envAt x) ⟨some rawLo, some rawHi⟩ (some rLo) (some rHi)).mpr ⟨h1, h2⟩,
        (evalPureInterval_iff fnEnv (envAt x) _ (some (if x ≤ lbLo then rLo else max rLo (pHi + 1))) (some rHi)).mpr ⟨hSel, h2⟩, ?_⟩
      split <;> [exact le_rfl; exact le_max_left _ _]
    · intro rLo rHi sLo hEvR hEvC
      obtain ⟨hRlo, _⟩ := (evalPureInterval_iff fnEnv (envAt lbLo) ⟨some rawLo, some rawHi⟩ (some rLo) (some rHi)).mp hEvR
      obtain ⟨hClo, _⟩ := (evalPureInterval_iff fnEnv (envAt lbLo) _ (some sLo) (some rHi)).mp hEvC
      dsimp only [OptEndpointEval] at hRlo hClo
      obtain ⟨_, pHi, _, hP⟩ := hEvalRaw (lbLo - stepVal)
      have hSel := hEvalSel lbLo rLo pHi hRlo hP
      change evalPureInt fnEnv (envAt lbLo) (Expr.select (.le (.var sa.loopVar) (.var mv)) rawLo newMin) = .ok sLo at hClo
      rw [hSel, Except.ok.injEq] at hClo; simp at hClo; omega
    · intro x pLo pHi rLo rHi sLo hGt hEvP hEvR hEvC
      obtain ⟨_, hPhi⟩ := (evalPureInterval_iff fnEnv (envAt (x - stepVal)) ⟨some rawLo, some rawHi⟩ (some pLo) (some pHi)).mp hEvP
      obtain ⟨hRlo, _⟩ := (evalPureInterval_iff fnEnv (envAt x) ⟨some rawLo, some rawHi⟩ (some rLo) (some rHi)).mp hEvR
      obtain ⟨hClo, _⟩ := (evalPureInterval_iff fnEnv (envAt x) _ (some sLo) (some rHi)).mp hEvC
      dsimp only [OptEndpointEval] at hPhi hRlo hClo
      have hSel := hEvalSel x rLo pHi hRlo hPhi
      change evalPureInt fnEnv (envAt x) (Expr.select (.le (.var sa.loopVar) (.var mv)) rawLo newMin) = .ok sLo at hClo
      have hNotLe : ¬ (x ≤ lbLo) := by omega
      rw [hSel, Except.ok.injEq] at hClo; simp [hNotLe] at hClo; omega

/-! ### `BoxEvalCovers` and Step-2 Sliding/Folding Lemmas -/

theorem boxEvalCovers_trans {fnEnv : PureExprEnv} {env : Env} {a b c : BoxExpr}
    (hab : BoxEvalCovers fnEnv env a b) (hbc : BoxEvalCovers fnEnv env b c)
    (hEvalB : ∀ eA, evalPureBox fnEnv env a = .ok eA → ∃ eB, evalPureBox fnEnv env b = .ok eB) :
    BoxEvalCovers fnEnv env a c := by
  intro eA eC hA hC x hx
  obtain ⟨eB, hB⟩ := hEvalB eA hA
  exact hbc eB eC hB hC x (hab eA eB hA hB x hx)

theorem boxEvalCovers_boxIntersect_left {fnEnv : PureExprEnv} {env : Env} {a b : BoxExpr}
    (hLen : a.length = b.length)
    (hAB : isBoundedBox a = true) (hBB : isBoundedBox b = true)
    (hAS : BoxSafe (fun _ => True) a) (hBS : BoxSafe (fun _ => True) b) :
    BoxEvalCovers fnEnv env (boxIntersect a b) a := by
  intro eI eA hI hA c hc
  obtain ⟨eA', eB', hA', _, hSub⟩ := evalPureBox_boxIntersect_inv hLen hAB hBB hAS hBS hI
  rw [hA, Except.ok.injEq] at hA'; subst eA'
  exact (hSub c).mp hc |>.1

theorem boxEvalCovers_boxIntersect_right {fnEnv : PureExprEnv} {env : Env} {a b : BoxExpr}
    (hLen : a.length = b.length)
    (hAB : isBoundedBox a = true) (hBB : isBoundedBox b = true)
    (hAS : BoxSafe (fun _ => True) a) (hBS : BoxSafe (fun _ => True) b) :
    BoxEvalCovers fnEnv env (boxIntersect a b) b := by
  intro eI eB hI hB c hc
  obtain ⟨_, eB', _, hB', hSub⟩ := evalPureBox_boxIntersect_inv hLen hAB hBB hAS hBS hI
  rw [hB, Except.ok.injEq] at hB'; subst eB'
  exact (hSub c).mp hc |>.2

theorem evalPureBox_set_slidLo_imp_raw {fnEnv : PureExprEnv} {env : Env}
    {rawB : BoxExpr} {d : Nat} {rawLo rawHi slidLo : Expr}
    (hGet : rawB[d]? = some ⟨some rawLo, some rawHi⟩)
    (hSlidGe : ∀ sLo, evalPureInt fnEnv env slidLo = .ok sLo →
      ∃ rLo, evalPureInt fnEnv env rawLo = .ok rLo ∧ rLo ≤ sLo)
    {eC : List (Option Int × Option Int)}
    (hC : evalPureBox fnEnv env (rawB.set d ⟨some slidLo, some rawHi⟩) = .ok eC) :
    ∃ eR, evalPureBox fnEnv env rawB = .ok eR := by
  obtain ⟨_, hMapC⟩ := evalPureBox_getElem?_ok hC
  have hdLt : d < rawB.length := (List.getElem?_eq_some_iff.mp hGet).1
  refine evalPureBox_of_getElem?_ok rawB fun dim iv hDim => ?_
  by_cases hdeq : dim = d
  · subst hdeq
    rw [hGet, Option.some.injEq] at hDim; subst iv
    have hSet : (rawB.set dim ⟨some slidLo, some rawHi⟩)[dim]? = some ⟨some slidLo, some rawHi⟩ := by simp [hdLt]
    obtain ⟨oiC, _, hEvC⟩ := hMapC dim _ hSet
    rcases oiC with ⟨cLo?, cHi?⟩
    obtain ⟨hCL, hCH⟩ := (evalPureInterval_iff fnEnv env ⟨some slidLo, some rawHi⟩ cLo? cHi?).mp hEvC
    cases cLo? with
    | none => simp [OptEndpointEval] at hCL
    | some sLo =>
      cases cHi? with
      | none => simp [OptEndpointEval] at hCH
      | some sHi =>
        dsimp only [OptEndpointEval] at hCL hCH
        obtain ⟨rLo, hRLo, _⟩ := hSlidGe sLo hCL
        exact ⟨(some rLo, some sHi), (evalPureInterval_iff fnEnv env ⟨some rawLo, some rawHi⟩ (some rLo) (some sHi)).mpr ⟨hRLo, hCH⟩⟩
  · have hSet : (rawB.set d ⟨some slidLo, some rawHi⟩)[dim]? = some iv := by
      rw [List.getElem?_set_ne (Ne.symm hdeq), hDim]
    obtain ⟨oi, _, hEv⟩ := hMapC dim iv hSet
    exact ⟨oi, hEv⟩

theorem boxEvalCovers_set_slidLo {fnEnv : PureExprEnv} {env : Env}
    {rawB : BoxExpr} {d : Nat} {rawLo rawHi slidLo : Expr}
    (hGet : rawB[d]? = some ⟨some rawLo, some rawHi⟩)
    (hSlidGe : ∀ sLo, evalPureInt fnEnv env slidLo = .ok sLo →
      ∃ rLo, evalPureInt fnEnv env rawLo = .ok rLo ∧ rLo ≤ sLo) :
    BoxEvalCovers fnEnv env (rawB.set d ⟨some slidLo, some rawHi⟩) rawB := by
  intro eC eR hC hR c hc dim lo? hi? hGetR
  obtain ⟨hLenC, hMapC⟩ := evalPureBox_getElem?_ok hC
  obtain ⟨hLenR, hMapR⟩ := evalPureBox_getElem?_ok hR
  have hDimLt : dim < rawB.length := by have := (List.getElem?_eq_some_iff.mp hGetR).1; omega
  have hdLt : d < rawB.length := (List.getElem?_eq_some_iff.mp hGet).1
  by_cases hdeq : dim = d
  · subst hdeq
    have hSet : (rawB.set dim ⟨some slidLo, some rawHi⟩)[dim]? = some ⟨some slidLo, some rawHi⟩ := by
      simp [hdLt]
    obtain ⟨oiC, hGetC, hEvC⟩ := hMapC dim _ hSet
    obtain ⟨oiR, hGetR2, hEvR⟩ := hMapR dim _ hGet
    rw [hGetR, Option.some.injEq] at hGetR2; subst oiR
    rcases oiC with ⟨cLo?, cHi?⟩
    obtain ⟨hCL, hCH⟩ := (evalPureInterval_iff fnEnv env ⟨some slidLo, some rawHi⟩ cLo? cHi?).mp hEvC
    cases cLo? with
    | none => simp [OptEndpointEval] at hCL
    | some sLo =>
      cases cHi? with
      | none => simp [OptEndpointEval] at hCH
      | some sHi =>
        dsimp only [OptEndpointEval] at hCL hCH
        obtain ⟨rLo, hEvRLo, hLe⟩ := hSlidGe sLo hCL
        have hEvR' : evalPureInterval fnEnv env ⟨some rawLo, some rawHi⟩ = .ok (some rLo, some sHi) :=
          (evalPureInterval_iff fnEnv env ⟨some rawLo, some rawHi⟩ (some rLo) (some sHi)).mpr ⟨hEvRLo, hCH⟩
        rw [hEvR', Except.ok.injEq] at hEvR
        rcases Prod.mk.inj hEvR with ⟨rfl, rfl⟩
        have hInC := hc dim (some sLo) (some sHi) hGetC
        exact ⟨fun lo hlo => by simp at hlo; subst lo; have := hInC.1 sLo rfl; omega,
               fun hi hhi => by simp at hhi; subst hi; exact hInC.2 sHi rfl⟩
  · have hSet : (rawB.set d ⟨some slidLo, some rawHi⟩)[dim]? = some rawB[dim] := by
      rw [List.getElem?_set_ne (Ne.symm hdeq), List.getElem?_eq_getElem hDimLt]
    obtain ⟨oiC, hGetC, hEvC⟩ := hMapC dim _ hSet
    obtain ⟨oiR, hGetR2, hEvR⟩ := hMapR dim _ (List.getElem?_eq_getElem hDimLt)
    rw [hGetR, Option.some.injEq] at hGetR2; subst oiR
    rw [hEvC, Except.ok.injEq] at hEvR; subst hEvR
    exact hc dim lo? hi? hGetC

theorem evalPureInt_slidLo_ge_rawLo {fnEnv : PureExprEnv} {env : Env}
    {rawLo rhs : Expr} (hRawP : isPureExpr rawLo = true) (hRhsP : isPureExpr rhs = true) :
    (∀ sLo, evalPureInt fnEnv env (Expr.max rawLo rhs) = .ok sLo →
      ∃ rLo, evalPureInt fnEnv env rawLo = .ok rLo ∧ rLo ≤ sLo) ∧
    (∀ cond sLo, evalPureInt fnEnv env (Expr.select cond rawLo (Expr.max rawLo rhs)) = .ok sLo →
      ∃ rLo, evalPureInt fnEnv env rawLo = .ok rLo ∧ rLo ≤ sLo) := by
  have hMax : ∀ sLo, evalPureInt fnEnv env (Expr.max rawLo rhs) = .ok sLo →
      ∃ rLo, evalPureInt fnEnv env rawLo = .ok rLo ∧ rLo ≤ sLo := by
    intro sLo hEv
    obtain ⟨a, b, hA, _, hEq⟩ := evalPureInt_binOp_inv (op := .max) (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr rfl)))))) hRhsP hEv
    simp only [evalIntBinOp] at hEq
    exact ⟨a, hA, hEq ▸ le_max_left a b⟩
  refine ⟨hMax, fun cond sLo hEv => ?_⟩
  have hMaxP : isPureExpr (Expr.max rawLo rhs) = true := by simp [Expr.max, isPureExpr, hRawP, hRhsP]
  rcases evalPureInt_select_inv hRawP hMaxP hEv with hT | hF
  · exact ⟨sLo, hT, le_rfl⟩
  · exact hMax sLo hF

theorem boxEvalCovers_set_intersect_cur {fnEnv : PureExprEnv} {env : Env}
    {parRaw parCur : BoxExpr} {dim : Nat} {pRawIv pCurIv tile : IntervalExpr}
    (hLen : parRaw.length = parCur.length)
    (hGetR : parRaw[dim]? = some pRawIv) (hGetC : parCur[dim]? = some pCurIv)
    (hParCov : BoxEvalCovers fnEnv env parCur parRaw)
    (hPRB : isBoundedInterval pRawIv = true) (hPCB : isBoundedInterval pCurIv = true)
    (hTB : isBoundedInterval tile = true)
    (hPRS : IntervalSafe (fun _ => True) pRawIv) (hPCS : IntervalSafe (fun _ => True) pCurIv)
    (hTS : IntervalSafe (fun _ => True) tile) :
    (∀ eR ePC eC,
      evalPureBox fnEnv env (parRaw.set dim (IntervalExpr.intersect pRawIv tile)) = .ok eR →
      evalPureBox fnEnv env parCur = .ok ePC →
      evalPureBox fnEnv env (parCur.set dim (IntervalExpr.intersect pCurIv tile)) = .ok eC →
      ∀ c : Coord, MathBuf.CoordInOptBox eC c ↔
        MathBuf.CoordInOptBox eR c ∧ MathBuf.CoordInOptBox ePC c) ∧
    (BoxEvalCovers fnEnv env (parCur.set dim (IntervalExpr.intersect pCurIv tile))
      (parRaw.set dim (IntervalExpr.intersect pRawIv tile))) := by
  have hdLtR : dim < parRaw.length := (List.getElem?_eq_some_iff.mp hGetR).1
  have hdLtC : dim < parCur.length := (List.getElem?_eq_some_iff.mp hGetC).1
  have hAux : ∀ eR ePC eC,
      evalPureBox fnEnv env (parRaw.set dim (IntervalExpr.intersect pRawIv tile)) = .ok eR →
      evalPureBox fnEnv env parCur = .ok ePC →
      evalPureBox fnEnv env (parCur.set dim (IntervalExpr.intersect pCurIv tile)) = .ok eC →
      ∀ c : Coord, MathBuf.CoordInOptBox eC c ↔
        MathBuf.CoordInOptBox eR c ∧ MathBuf.CoordInOptBox ePC c := by
    intro eR ePC eC hR hPC hC c
    obtain ⟨hLenR, hMapR⟩ := evalPureBox_getElem?_ok hR
    obtain ⟨hLenPC, hMapPC⟩ := evalPureBox_getElem?_ok hPC
    obtain ⟨hLenC, hMapC⟩ := evalPureBox_getElem?_ok hC
    -- Extract tile evaluation from `hR` and `hC`
    have hSetR : (parRaw.set dim (IntervalExpr.intersect pRawIv tile))[dim]? = some (IntervalExpr.intersect pRawIv tile) := by
      simp [hdLtR]
    have hSetC : (parCur.set dim (IntervalExpr.intersect pCurIv tile))[dim]? = some (IntervalExpr.intersect pCurIv tile) := by
      simp [hdLtC]
    obtain ⟨oiR, hGetER, hEvIR⟩ := hMapR dim _ hSetR
    obtain ⟨oiC, hGetEC, hEvIC⟩ := hMapC dim _ hSetC
    obtain ⟨loPR, hiPR, loT, hiT, hEvPR, hEvT, hEqR⟩ := evalPureInterval_intersect_inv hPRB hTB hPRS hTS hEvIR
    obtain ⟨loPC, hiPC, loT2, hiT2, hEvPC, hEvT2, hEqC⟩ := evalPureInterval_intersect_inv hPCB hTB hPCS hTS hEvIC
    rw [hEvT, Except.ok.injEq] at hEvT2; rcases Prod.mk.inj hEvT2 with ⟨h1, h2⟩
    simp only [Option.some.injEq] at h1 h2; subst loT2; subst hiT2
    -- Also reconstruct `ePR` for `parRaw` from `hR` + `hEvPR`
    have hPRBox : ∃ ePR, evalPureBox fnEnv env parRaw = .ok ePR := by
      refine evalPureBox_of_getElem?_ok parRaw fun d iv hd => ?_
      by_cases hdeq : d = dim
      · subst hdeq; rw [hGetR, Option.some.injEq] at hd; subst iv; exact ⟨(some loPR, some hiPR), hEvPR⟩
      · have hSet : (parRaw.set dim (IntervalExpr.intersect pRawIv tile))[d]? = some iv := by
          rw [List.getElem?_set_ne (Ne.symm hdeq), hd]
        obtain ⟨oi, _, hEv⟩ := hMapR d iv hSet
        exact ⟨oi, hEv⟩
    obtain ⟨ePR, hPR⟩ := hPRBox
    obtain ⟨_, hMapPR⟩ := evalPureBox_getElem?_ok hPR
    constructor
    · intro hcC
      have hcPC : MathBuf.CoordInOptBox ePC c :=
        boxEvalCovers_set_intersect hGetC hPCB hTB hPCS hTS eC ePC hC hPC c hcC
      have hcPR : MathBuf.CoordInOptBox ePR c := hParCov ePC ePR hPC hPR c hcPC
      refine ⟨?_, hcPC⟩
      intro d lo? hi? hGetERd
      have hdLt : d < parRaw.length := by have := (List.getElem?_eq_some_iff.mp hGetERd).1; simp at hLenR; omega
      by_cases hdeq : d = dim
      · subst hdeq
        rw [hGetER, Option.some.injEq] at hGetERd
        obtain ⟨oiPR, hGetPRd, hEvPR2⟩ := hMapPR d _ hGetR
        rw [hEvPR, Except.ok.injEq] at hEvPR2; subst oiPR
        have hInPR := hcPR d (some loPR) (some hiPR) hGetPRd
        have hInIC : OptIntervalContains oiC (c.getD d 0) := by
          rcases oiC with ⟨lC, hC'⟩; exact hcC d lC hC' hGetEC
        rw [hEqC] at hInIC
        have hInT := ((optIntervalIntersect_contains_iff ..).mp hInIC).2
        change OptIntervalContains (lo?, hi?) (c.getD d 0)
        rw [← hGetERd, hEqR]
        exact (optIntervalIntersect_contains_iff ..).mpr ⟨hInPR, hInT⟩
      · have hSet : (parRaw.set dim (IntervalExpr.intersect pRawIv tile))[d]? = some parRaw[d] := by
          rw [List.getElem?_set_ne (Ne.symm hdeq), List.getElem?_eq_getElem hdLt]
        obtain ⟨oi1, hG1, hE1⟩ := hMapR d _ hSet
        obtain ⟨oi2, hG2, hE2⟩ := hMapPR d _ (List.getElem?_eq_getElem hdLt)
        rw [hGetERd, Option.some.injEq] at hG1; subst oi1
        rw [hE1, Except.ok.injEq] at hE2; subst oi2
        exact hcPR d lo? hi? hG2
    · rintro ⟨hcR, hcPC⟩ d lo? hi? hGetECd
      have hdLt : d < parCur.length := by have := (List.getElem?_eq_some_iff.mp hGetECd).1; simp at hLenC; omega
      by_cases hdeq : d = dim
      · subst hdeq
        rw [hGetEC, Option.some.injEq] at hGetECd
        obtain ⟨oiPC, hGetPCd, hEvPC2⟩ := hMapPC d _ hGetC
        rw [hEvPC, Except.ok.injEq] at hEvPC2; subst oiPC
        have hInPC := hcPC d (some loPC) (some hiPC) hGetPCd
        have hInIR : OptIntervalContains oiR (c.getD d 0) := by
          rcases oiR with ⟨lR, hR'⟩; exact hcR d lR hR' hGetER
        rw [hEqR] at hInIR
        have hInT := ((optIntervalIntersect_contains_iff ..).mp hInIR).2
        change OptIntervalContains (lo?, hi?) (c.getD d 0)
        rw [← hGetECd, hEqC]
        exact (optIntervalIntersect_contains_iff ..).mpr ⟨hInPC, hInT⟩
      · have hSet : (parCur.set dim (IntervalExpr.intersect pCurIv tile))[d]? = some parCur[d] := by
          rw [List.getElem?_set_ne (Ne.symm hdeq), List.getElem?_eq_getElem hdLt]
        obtain ⟨oi1, hG1, hE1⟩ := hMapC d _ hSet
        obtain ⟨oi2, hG2, hE2⟩ := hMapPC d _ (List.getElem?_eq_getElem hdLt)
        rw [hGetECd, Option.some.injEq] at hG1; subst oi1
        rw [hE1, Except.ok.injEq] at hE2; subst oi2
        exact hcPC d lo? hi? hG2
  refine ⟨hAux, fun eC eR hC hR c hcC => ?_⟩
  -- Reconstruct `ePC` for `parCur` from `hC`
  obtain ⟨_, hMapC⟩ := evalPureBox_getElem?_ok hC
  have hSetC : (parCur.set dim (IntervalExpr.intersect pCurIv tile))[dim]? = some (IntervalExpr.intersect pCurIv tile) := by
    simp [hdLtC]
  obtain ⟨_, _, hEvIC⟩ := hMapC dim _ hSetC
  obtain ⟨loPC, hiPC, _, _, hEvPC, _, _⟩ := evalPureInterval_intersect_inv hPCB hTB hPCS hTS hEvIC
  have hPCBox : ∃ ePC, evalPureBox fnEnv env parCur = .ok ePC := by
    refine evalPureBox_of_getElem?_ok parCur fun d iv hd => ?_
    by_cases hdeq : d = dim
    · subst hdeq; rw [hGetC, Option.some.injEq] at hd; subst iv; exact ⟨(some loPC, some hiPC), hEvPC⟩
    · have hSet : (parCur.set dim (IntervalExpr.intersect pCurIv tile))[d]? = some iv := by
        rw [List.getElem?_set_ne (Ne.symm hdeq), hd]
      obtain ⟨oi, _, hEv⟩ := hMapC d iv hSet
      exact ⟨oi, hEv⟩
  obtain ⟨ePC, hPC⟩ := hPCBox
  exact (hAux eR ePC eC hR hPC hC c).mp hcC |>.1

/-- Invariant for a deferred disjoint fold `(sym, d, ff)` queued inside loop `sa.ref`. -/
def DeferredFoldValid (ap : AnalyzedPipeline) (sa : ScopeAnalysis)
    (ancOMV : List (LoopRef × Var)) (origMinVar? : Option Var)
    (rawMap : List (Var × BoxExpr)) (sym : Var) (d : Nat) (ff : Int) : Prop :=
  ∃ b ∈ ap.spec.buffers, b.sym = sym ∧
    b.sym ∉ ap.spec.inputs ∧ b.sym ∉ ap.spec.outputs ∧ b.constant.isNone = true ∧
    d < b.dims.length ∧
    ap.spec.loops.Ancestor (ap.resolved.storeAt b.sym) (ap.spec.loops.parentOf sa.ref) ∧
    (∀ prod, ap.spec.findProducer? b.sym = some prod →
      ap.spec.loops.Ancestor sa.ref (ap.resolved.computeAt prod.id)) ∧
    (∀ g ∈ ap.spec.funcs, (∃ inp ∈ g.inputs, inp.buffer = b.sym) →
      ap.spec.loops.Ancestor sa.ref (ap.resolved.computeAt g.id)) ∧
    (∀ prod copyOp, ap.spec.findProducer? b.sym = some prod → prod.kind ≠ .copy copyOp false) ∧
    ff > 0 ∧
    ∃ rawB rawD, getBoxAssoc rawMap sym = some rawB ∧ rawB[d]? = some rawD ∧
      isTotalArithInterval rawD = true ∧
      intervalAlwaysInt ap sa.ref
        (match origMinVar? with | some mv => (sa.ref, mv) :: ancOMV | none => ancOMV) rawD = true ∧
      constExtentUpperBound sa.loopVar sa.step rawD = some ff

/-- Helper: turning `constExtentUpperBound sa.loopVar sa.step rawD = some ff` into `DimFoldValidAt` at `sa.ref`. -/
theorem dimFoldValidAt_of_constExtent {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap) {sa : ScopeAnalysis}
    (hr1 : 1 ≤ sa.ref) (hrLt : sa.ref < spec.loops.size)
    (hFindSa : ap.findScope? sa.ref = some sa)
    (hLvEq : sa.loopVar = ap.resolved.loopVar sa.ref)
    {omvs : List (LoopRef × Var)} {rawAt : LoopRef → Var → Option BoxExpr}
    {omvsAt : LoopRef → List (LoopRef × Var)}
    {b : BufferExpr} (hb : b ∈ spec.buffers) {d : Nat} {rawB : BoxExpr} {rawD : IntervalExpr} {ff : Int}
    (hStorePar : spec.loops.Ancestor (ap.resolved.storeAt b.sym) (spec.loops.parentOf sa.ref))
    (hProdAnc : ∀ prod, spec.findProducer? b.sym = some prod →
      spec.loops.Ancestor sa.ref (ap.resolved.computeAt prod.id))
    (hAllCons : ∀ g ∈ spec.funcs, (∃ inp ∈ g.inputs, inp.buffer = b.sym) →
      spec.loops.Ancestor sa.ref (ap.resolved.computeAt g.id))
    (hNoUnpad : ∀ prod copyOp, spec.findProducer? b.sym = some prod → prod.kind ≠ .copy copyOp false)
    (hRawAt : rawAt sa.ref b.sym = some rawB)
    (hOmvsAt : ∀ p ∈ omvs, p ∈ omvsAt sa.ref)
    (hGetD : rawB[d]? = some rawD)
    (hT : isTotalArithInterval rawD = true)
    (hAI : intervalAlwaysInt ap sa.ref omvs rawD = true)
    (hExt : constExtentUpperBound sa.loopVar sa.step rawD = some ff)
    (ov : Int) :
    DimFoldValidAt ap rawAt omvsAt b d ⟨ff, ov, sa.ref⟩ := by
  have hspec := ha.spec_eq; have hv := ha.resolved_valid; subst hspec
  obtain ⟨hFfPos, hSound⟩ := constExtentUpperBound_sound hExt
  have hParAnc : ap.spec.loops.Ancestor (ap.spec.loops.parentOf sa.ref) sa.ref :=
    LoopNest.Ancestor.step (Nat.ne_of_gt hr1) (LoopNest.Ancestor.refl _)
  refine ⟨hFfPos, hrLt, LoopNest.Ancestor.trans hStorePar hParAnc, hProdAnc,
    fun _ => ⟨hr1, hStorePar, hAllCons, hNoUnpad⟩, ?_⟩
  intro rawB' hRaw' fnEnv env eRaw hIntEnv hStepEv hEvBox lo hi hGetE
  rw [hRawAt, Option.some.injEq] at hRaw'; subst rawB'
  obtain ⟨lvVal, hLv⟩ := hIntEnv.2.2.1 sa.ref hr1 (LoopNest.Ancestor.refl _)
  rw [← hLvEq] at hLv
  obtain ⟨stepVal, hStep⟩ := hStepEv sa hr1 hFindSa
  obtain ⟨oi, hGetE2, hEvD⟩ := (evalPureBox_getElem?_ok hEvBox).2 d rawD hGetD
  rw [hGetE, Option.some.injEq] at hGetE2; subst oi
  have hIntSub : IntEnvWithOMV ap sa.ref omvs env :=
    intEnvWithOMV_mono (LoopNest.Ancestor.refl _) hOmvsAt hIntEnv
  have hLoEnv : ∀ e, rawD.min = some e → ∀ v, exprMentionsVar v e = true → ∃ val : Int, env v = some (.int val) := by
    intro e he v hvm
    cases hMax : rawD.max with
    | none => simp [isTotalArithInterval, he, hMax] at hT
    | some _ =>
      simp only [isTotalArithInterval, he, hMax, Bool.and_eq_true] at hT
      simp only [intervalAlwaysInt, he, hMax, Bool.and_eq_true] at hAI
      exact isAlwaysIntVar_imp_intEnv ha hrLt hIntSub (exprAlwaysInt_imp (isTotalArithExpr_noBufField hT.1) hAI.1 hvm)
  have hHiEnv : ∀ e, rawD.max = some e → ∀ v, exprMentionsVar v e = true → ∃ val : Int, env v = some (.int val) := by
    intro e he v hvm
    cases hMin : rawD.min with
    | none => simp [isTotalArithInterval, hMin, he] at hT
    | some _ =>
      simp only [isTotalArithInterval, hMin, he, Bool.and_eq_true] at hT
      simp only [intervalAlwaysInt, hMin, he, Bool.and_eq_true] at hAI
      exact isAlwaysIntVar_imp_intEnv ha hrLt hIntSub (exprAlwaysInt_imp (isTotalArithExpr_noBufField hT.2) hAI.2 hvm)
  exact hSound fnEnv env lvVal stepVal lo hi hT hLv hStep hLoEnv hHiEnv hEvD

theorem list_foldl_inv {α β : Type} (P : β → Prop) (f : β → α → β) :
    ∀ (xs : List α) (init : β), P init → (∀ acc x, x ∈ xs → P acc → P (f acc x)) → P (xs.foldl f init)
  | [], _, h0, _ => h0
  | x :: rest, init, h0, hStep =>
    list_foldl_inv P f rest (f init x)
      (hStep init x List.mem_cons_self h0)
      (fun acc y hy => hStep acc y (List.mem_cons_of_mem x hy))

/-- Unified invariant on `bufFolds` while analyzing loop `sa.ref`, given previously finalized
    loops `prevSfiAt` / `prevRawAt` / `prevOmvsAt` (for `1 ≤ r' < sa.ref`). -/
def LoopBufFoldsInv (ap : AnalyzedPipeline) (sa : ScopeAnalysis)
    (origLoopBounds : IntervalExpr) (ancOMV : List (LoopRef × Var))
    (prevSfiAt : LoopRef → Option ScopeFoldInfo)
    (prevRawAt : LoopRef → Var → Option BoxExpr)
    (prevOmvsAt : LoopRef → List (LoopRef × Var))
    (rawMap curMap : List (Var × BoxExpr))
    (curShift : Int) (origMinVar? : Option Var)
    (finalizedSyms : Var → Prop)
    (bfs : List BufferFoldInfo) : Prop :=
  let r := sa.ref
  let curOMV := match origMinVar? with | some mv => (r, mv) :: ancOMV | none => ancOMV
  bfs.map (·.sym) = ap.spec.buffers.map (·.sym) ∧
  ∀ b ∈ ap.spec.buffers, ∃ bf, findBufFoldList? bfs b.sym = some bf ∧
    bf.sym = b.sym ∧
    bf.foldFactors.length = b.dims.length ∧
    ((b.sym ∈ ap.spec.inputs ∨ b.sym ∈ ap.spec.outputs ∨ b.constant.isSome = true) →
      (∀ (d : Nat) (fi : DimFoldInfo), bf.foldFactors[d]? = some (some fi) → False) ∧
      bf.slideInfo? = none) ∧
    ((ap.spec.findProducer? b.sym).isNone = true → bf.slideInfo? = none) ∧
    (∀ (d : Nat) (fi : DimFoldInfo), bf.foldFactors[d]? = some (some fi) →
      1 ≤ fi.loopRef ∧ fi.loopRef ≤ r ∧
      (fi.loopRef < r → DimFoldValidAt ap prevRawAt prevOmvsAt b d fi) ∧
      (fi.loopRef = r →
        finalizedSyms b.sym ∧
        DimFoldValidAt ap (fun _ v => getBoxAssoc rawMap v) (fun _ => curOMV) b d fi) ∧
      (∀ si, bf.slideInfo? = some si → ap.spec.loops.Ancestor fi.loopRef si.loopRef)) ∧
    (∀ si, bf.slideInfo? = some si →
      1 ≤ si.loopRef ∧ si.loopRef ≤ r ∧
      (si.loopRef < r → SlideValidAt ap prevSfiAt prevOmvsAt b si) ∧
      (si.loopRef = r →
        finalizedSyms b.sym ∧
        SlidePendingInLoop ap sa origLoopBounds ancOMV rawMap curMap curShift origMinVar? b si.dim))

/-- Helper: weakening `LoopBufFoldsInv` when `curShift` increases, `origMinVar?` transitions
    `none → some mv`, `finalizedSyms` grows, and `rawMap`/`curMap` agree on `finalizedSyms`. -/
theorem loopBufFoldsInv_mono {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap) {sa : ScopeAnalysis} (hrLt : sa.ref < spec.loops.size)
    {origLoopBounds : IntervalExpr} {ancOMV : List (LoopRef × Var)}
    {prevSfiAt prevRawAt prevOmvsAt}
    {rawMap₁ curMap₁ rawMap₂ curMap₂ : List (Var × BoxExpr)}
    {sh₁ sh₂ : Int} {omv₁ omv₂ : Option Var}
    {fin₁ fin₂ : Var → Prop} {bfs : List BufferFoldInfo}
    (hInv : LoopBufFoldsInv ap sa origLoopBounds ancOMV prevSfiAt prevRawAt prevOmvsAt
      rawMap₁ curMap₁ sh₁ omv₁ fin₁ bfs)
    (hSh : sh₁ ≤ sh₂)
    (hOmv : ∀ mv, omv₁ = some mv → omv₂ = some mv)
    (hFin : ∀ v, fin₁ v → fin₂ v)
    (hRawAgree : ∀ v, fin₁ v → getBoxAssoc rawMap₂ v = getBoxAssoc rawMap₁ v)
    (hCurAgree : ∀ v, fin₁ v → getBoxAssoc curMap₂ v = getBoxAssoc curMap₁ v) :
    LoopBufFoldsInv ap sa origLoopBounds ancOMV prevSfiAt prevRawAt prevOmvsAt
      rawMap₂ curMap₂ sh₂ omv₂ fin₂ bfs := by
  have hspec := ha.spec_eq; have hv := ha.resolved_valid; subst hspec
  have hSubOMV : ∀ p ∈ (match omv₁ with | some mv => (sa.ref, mv) :: ancOMV | none => ancOMV),
      p ∈ (match omv₂ with | some mv => (sa.ref, mv) :: ancOMV | none => ancOMV) := by
    intro p hp
    cases h1 : omv₁ with
    | none =>
      simp only [h1] at hp
      cases omv₂ with | none => exact hp | some _ => exact List.mem_cons_of_mem _ hp
    | some mv =>
      rw [hOmv mv h1]; simp only [h1] at hp; exact hp
  refine ⟨hInv.1, fun b hb => ?_⟩
  obtain ⟨bf, hFind, hSym, hLen, hExt, hNoProd, hFolds, hSlide⟩ := hInv.2 b hb
  refine ⟨bf, hFind, hSym, hLen, hExt, hNoProd, fun d fi hFi => ?_, fun si hSi => ?_⟩
  · obtain ⟨h1, h2, hLt, hEq, hAncSi⟩ := hFolds d fi hFi
    refine ⟨h1, h2, hLt, fun hEqR => ?_, hAncSi⟩
    obtain ⟨hFinB, hDF⟩ := hEq hEqR
    refine ⟨hFin b.sym hFinB, hDF.1, hDF.2.1, hDF.2.2.1, hDF.2.2.2.1, hDF.2.2.2.2.1, ?_⟩
    intro rawB hRaw2 fnEnv env eRaw hInt2 hSt hEv lo hi hGet
    dsimp only at hRaw2 hInt2
    rw [hRawAgree b.sym hFinB] at hRaw2
    exact hDF.2.2.2.2.2 rawB hRaw2 fnEnv env eRaw
      (intEnvWithOMV_mono (LoopNest.Ancestor.refl _) hSubOMV hInt2) hSt hEv lo hi hGet
  · obtain ⟨h1, h2, hLt, hEq⟩ := hSlide si hSi
    refine ⟨h1, h2, hLt, fun hEqR => ?_⟩
    obtain ⟨hFinB, hPend⟩ := hEq hEqR
    refine ⟨hFin b.sym hFinB, hPend.1, hPend.2.1, hPend.2.2.1, hPend.2.2.2.1, ?_⟩
    intro rawB curB hRaw2 hCur2
    rw [hRawAgree b.sym hFinB] at hRaw2
    rw [hCurAgree b.sym hFinB] at hCur2
    obtain ⟨hOther, rawLo, rawHi, curLo, hGR, hGC, hLoT, hHiT, hStT, hStAI, hLoAI, hHiAI, hMLo, hMHi, hKind⟩ :=
      hPend.2.2.2.2 rawB curB hRaw2 hCur2
    refine ⟨hOther, rawLo, rawHi, curLo, hGR, hGC, hLoT, hHiT, hStT, hStAI,
      exprAlwaysInt_mono hv.tree_wf hrLt (LoopNest.Ancestor.refl _) hSubOMV (isTotalArithExpr_noBufField hLoT) hLoAI,
      exprAlwaysInt_mono hv.tree_wf hrLt (LoopNest.Ancestor.refl _) hSubOMV (isTotalArithExpr_noBufField hHiT) hHiAI,
      hMLo, hMHi, ?_⟩
    rcases hKind with ⟨hCEq, origMin, sh₀, sh, hOM, hNm, hNN, hLe, hWS⟩ | ⟨mv, hOmv1, hCEq⟩
    · exact Or.inl ⟨hCEq, origMin, sh₀, sh, hOM, hNm, hNN, le_trans hLe hSh, hWS⟩
    · exact Or.inr ⟨mv, hOmv mv hOmv1, hCEq⟩

/-- Certify flushing `st1.deferredFolds` at the end of `slideAndFoldOneLoop`. -/
theorem flushDeferredFolds_props {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap) {sa : ScopeAnalysis}
    (hr1 : 1 ≤ sa.ref) (hrLt : sa.ref < spec.loops.size)
    (hFindSa : ap.findScope? sa.ref = some sa)
    (hLvEq : sa.loopVar = ap.resolved.loopVar sa.ref)
    {origLoopBounds : IntervalExpr} {ancOMV : List (LoopRef × Var)}
    {prevSfiAt prevRawAt prevOmvsAt}
    {rawMap curMap : List (Var × BoxExpr)}
    {curShift : Int} {origMinVar? : Option Var}
    {finalizedSyms : Var → Prop}
    {bfs0 : List BufferFoldInfo} {defs : List (Var × Nat × Int)}
    (hInv0 : LoopBufFoldsInv ap sa origLoopBounds ancOMV prevSfiAt prevRawAt prevOmvsAt
      rawMap curMap curShift origMinVar? finalizedSyms bfs0)
    (hDefs : ∀ t ∈ defs, finalizedSyms t.1 ∧
      DeferredFoldValid ap sa ancOMV origMinVar? rawMap t.1 t.2.1 t.2.2) :
    LoopBufFoldsInv ap sa origLoopBounds ancOMV prevSfiAt prevRawAt prevOmvsAt
      rawMap curMap curShift origMinVar? finalizedSyms
      (defs.foldl (fun bfs (sym, d, ff) =>
        match findBufFoldList? bfs sym with
        | some bf =>
          if ((bf.foldFactors[d]?).bind id).isNone && bf.slideInfo?.isNone then
            setDimFoldList bfs sym d ⟨ff, ff, sa.ref⟩
          else bfs
        | none => bfs) bfs0) := by
  have hspec := ha.spec_eq; have hv := ha.resolved_valid; subst hspec
  refine list_foldl_inv
    (LoopBufFoldsInv ap sa origLoopBounds ancOMV prevSfiAt prevRawAt prevOmvsAt
      rawMap curMap curShift origMinVar? finalizedSyms)
    _ defs bfs0 hInv0 fun bfs t ht hInv => ?_
  rcases t with ⟨sym, d, ff⟩
  obtain ⟨hFinSym, b, hb, hbSym, hNotIn, hNotOut, hNotConst, hdLt, hStorePar, hProdAnc, hAllCons, hNoUnpad, _, rawB, rawD, hGetR, hGetD, hT, hAI, hExt⟩ :=
    hDefs (sym, d, ff) ht
  have hnd : (bfs.map (·.sym)).Nodup := by rw [hInv.1]; exact hv.buf_syms_nodup
  dsimp only
  cases hFind : findBufFoldList? bfs sym with
  | none => exact hInv
  | some bf =>
    dsimp only
    split
    · rename_i hCond
      simp only [Bool.and_eq_true, Option.isNone_iff_eq_none] at hCond
      obtain ⟨_, hNoSlide⟩ := hCond
      have hMapSym : (setDimFoldList bfs sym d ⟨ff, ff, sa.ref⟩).map (·.sym) = ap.spec.buffers.map (·.sym) :=
        (setDimFoldList_map_sym bfs sym d ⟨ff, ff, sa.ref⟩).trans hInv.1
      refine ⟨hMapSym, fun b' hb' => ?_⟩
      by_cases hEqSym : b'.sym = sym
      · have hbEq : b' = b := by
          have h1 := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hb', hEqSym⟩
          have h2 := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hb, hbSym⟩
          exact Option.some.inj (h1.symm.trans h2)
        subst hbEq; subst hbSym
        obtain ⟨bf0, hFind0, hSym0, hLen0, hExt0, hNoProd0, hFolds0, hSlide0⟩ := hInv.2 b' hb'
        rw [hFind, Option.some.injEq] at hFind0; subst bf0
        have hFindNew : findBufFoldList? (setDimFoldList bfs b'.sym d ⟨ff, ff, sa.ref⟩) b'.sym =
            some { bf with foldFactors := bf.foldFactors.set d (some ⟨ff, ff, sa.ref⟩) } :=
          setDimFoldList_find_self hnd hFind d ⟨ff, ff, sa.ref⟩
        refine ⟨_, hFindNew, hSym0, by simp [hLen0], ?_, ?_, ?_, ?_⟩
        · intro hBad; rcases hBad with h1 | h2 | h3
          · exact absurd h1 hNotIn
          · exact absurd h2 hNotOut
          · cases hC : b'.constant <;> simp [hC] at hNotConst h3
        · intro _; exact hNoSlide
        · intro d' fi' hGet'
          by_cases hdeq : d' = d
          · subst hdeq
            have hlt : d' < bf.foldFactors.length := by rw [hLen0]; exact hdLt
            rw [List.getElem?_set_self hlt] at hGet'
            simp only [Option.some.injEq] at hGet'; subst fi'
            refine ⟨hr1, le_rfl, fun hlt => by dsimp [LoopRef] at hlt; omega,
              fun _ => ⟨hFinSym, ?_⟩, fun si hSi => by rw [hNoSlide] at hSi; simp at hSi⟩
            exact dimFoldValidAt_of_constExtent ha hr1 hrLt hFindSa hLvEq hb' hStorePar hProdAnc hAllCons hNoUnpad
              hGetR (fun _ h => h) hGetD hT hAI hExt ff
          · rw [List.getElem?_set_ne (Ne.symm hdeq)] at hGet'
            exact hFolds0 d' fi' hGet'
        · intro si hSi; rw [hNoSlide] at hSi; simp at hSi
      · obtain ⟨bf0, hFind0, hRest⟩ := hInv.2 b' hb'
        have hFindNew : findBufFoldList? (setDimFoldList bfs sym d ⟨ff, ff, sa.ref⟩) b'.sym = some bf0 :=
          (setDimFoldList_find_ne hnd hEqSym d ⟨ff, ff, sa.ref⟩).trans hFind0
        exact ⟨bf0, hFindNew, hRest⟩
    · exact hInv

/-- Flushing deferred disjoint folds never alters any buffer's `slideInfo?`. -/
theorem flushDeferredFolds_slideInfo {bfs0 : List BufferFoldInfo} (hnd0 : (bfs0.map (·.sym)).Nodup)
    (r : LoopRef) (defs : List (Var × Nat × Int)) :
    let bfsF := defs.foldl (fun bfs (sym, d, ff) =>
      match findBufFoldList? bfs sym with
      | some bf =>
        if ((bf.foldFactors[d]?).bind id).isNone && bf.slideInfo?.isNone then
          setDimFoldList bfs sym d ⟨ff, ff, r⟩
        else bfs
      | none => bfs) bfs0
    bfsF.map (·.sym) = bfs0.map (·.sym) ∧
    ∀ v, (findBufFoldList? bfsF v).bind (·.slideInfo?) = (findBufFoldList? bfs0 v).bind (·.slideInfo?) := by
  refine list_foldl_inv (fun bfs => bfs.map (·.sym) = bfs0.map (·.sym) ∧
      ∀ v, (findBufFoldList? bfs v).bind (·.slideInfo?) = (findBufFoldList? bfs0 v).bind (·.slideInfo?))
    _ defs bfs0 ⟨rfl, fun _ => rfl⟩ ?_
  intro bfs ⟨sym, d, ff⟩ _ ⟨hMap, hSl⟩
  have hnd : (bfs.map (·.sym)).Nodup := hMap ▸ hnd0
  dsimp only
  cases hF : findBufFoldList? bfs sym with
  | none => exact ⟨hMap, hSl⟩
  | some bf =>
    dsimp only
    split
    · refine ⟨(setDimFoldList_map_sym bfs sym d ⟨ff, ff, r⟩).trans hMap, fun v => ?_⟩
      by_cases hv : v = sym
      · subst hv; rw [setDimFoldList_find_self hnd hF, ← hSl v, hF]; rfl
      · rw [setDimFoldList_find_ne hnd hv, hSl v]
    · exact ⟨hMap, hSl⟩

/-- Certify `computeSlideChoice`: monotonicity of `curShift`/`nextVarId`/`origMinVar?`,
    safety of `slidLo`, `slidLo ≥ rawLo`, and warmup vs `origMinVar` branch tag. -/
theorem computeSlideChoice_props {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap) {sa : ScopeAnalysis}
    (hr1 : 1 ≤ sa.ref) (hrLt : sa.ref < spec.loops.size)
    (hLvEq : sa.loopVar = ap.resolved.loopVar sa.ref)
    {origLoopBounds : IntervalExpr} {ancOMV : List (LoopRef × Var)}
    {stD : LoopFoldState} {rawLo rawHi : Expr}
    (hLoT : isTotalArithExpr rawLo = true) (hHiT : isTotalArithExpr rawHi = true)
    (hStT : isTotalArithExpr sa.step = true) (hStAI : exprAlwaysInt ap 0 [] sa.step = true)
    (hLoAI : exprAlwaysInt ap sa.ref
      (match stD.origMinVar? with | some mv => (sa.ref, mv) :: ancOMV | none => ancOMV) rawLo = true)
    (hHiAI : exprAlwaysInt ap sa.ref
      (match stD.origMinVar? with | some mv => (sa.ref, mv) :: ancOMV | none => ancOMV) rawHi = true)
    {nextVarId0 : Nat} (hNxtGe : nextVarId0 ≤ stD.nextVarId)
    (hOmvRng : ∀ mv, stD.origMinVar? = some mv → nextVarId0 ≤ mv.id ∧ mv.id < stD.nextVarId) :
    let prevHi := substVar sa.loopVar (.sub (.var sa.loopVar) sa.step) rawHi
    let newMin := Expr.max rawLo (.add prevHi (.const 1))
    let res := computeSlideChoice sa origLoopBounds.min stD ⟨some rawLo, some rawHi⟩ rawLo newMin
    let stSlide := res.1
    let slidLo := res.2
    stSlide.rawMap = stD.rawMap ∧
    stSlide.curMap = stD.curMap ∧
    stSlide.reqInL = stD.reqInL ∧
    stSlide.bufFolds = stD.bufFolds ∧
    stSlide.deferredFolds = stD.deferredFolds ∧
    stD.curShift ≤ stSlide.curShift ∧
    stD.nextVarId ≤ stSlide.nextVarId ∧
    (∀ mv, stD.origMinVar? = some mv → stSlide.origMinVar? = some mv) ∧
    (∀ mv, stSlide.origMinVar? = some mv → nextVarId0 ≤ mv.id ∧ mv.id < stSlide.nextVarId) ∧
    ExprSafe (OkVarWithOMV ap sa.ref
      (match stSlide.origMinVar? with | some mv => (sa.ref, mv) :: ancOMV | none => ancOMV)) slidLo ∧
    (∀ fnEnv env sLo, evalPureInt fnEnv env slidLo = .ok sLo →
      ∃ rLo, evalPureInt fnEnv env rawLo = .ok rLo ∧ rLo ≤ sLo) ∧
    ((slidLo = newMin ∧
      ∃ origMin sh₀ sh, origLoopBounds.min = some origMin ∧
        exprMentionsVar sa.loopVar origMin = false ∧
        0 ≤ sh ∧ sh ≤ stSlide.curShift ∧
        findWarmupShift sa.loopVar sa.step origMin sh₀ ⟨some rawLo, some rawHi⟩ = some sh) ∨
     (∃ mv, stSlide.origMinVar? = some mv ∧
        slidLo = Expr.select (.le (.var sa.loopVar) (.var mv)) rawLo newMin)) := by
  have hspec := ha.spec_eq; have hv := ha.resolved_valid; subst hspec
  obtain ⟨hPrevT, hPrevAI, _, _⟩ := evalPureInt_prevHi_spec ha hr1 hrLt hStT hStAI hHiT hHiAI
  rw [← hLvEq] at hPrevT hPrevAI
  set prevHi := substVar sa.loopVar (.sub (.var sa.loopVar) sa.step) rawHi
  set newMin := Expr.max rawLo (.add prevHi (.const 1))
  have hAddT : isTotalArithExpr (.add prevHi (.const 1)) = true := by
    simp [Expr.add, isTotalArithExpr, hPrevT]
  have hNewMinT : isTotalArithExpr newMin = true := by
    simp [newMin, Expr.max, isTotalArithExpr, hLoT, hAddT]
  have hNewMinSafe0 : ExprSafe (OkVarWithOMV ap sa.ref
      (match stD.origMinVar? with | some mv => (sa.ref, mv) :: ancOMV | none => ancOMV)) newMin := by
    have hLoS := exprSafe_of_total_alwaysInt ha hrLt hLoT hLoAI
    have hPrevS := exprSafe_of_total_alwaysInt ha hrLt hPrevT hPrevAI
    refine ⟨isTotalArithExpr_isPure hNewMinT, isTotalArithExpr_noBufField hNewMinT, fun v hvm => ?_⟩
    simp only [newMin, Expr.max, Expr.add, exprMentionsVar, Bool.or_eq_true, Bool.or_false] at hvm
    rcases hvm with h1 | h2
    · exact hLoS.2.2 v h1
    · exact hPrevS.2.2 v h2
  dsimp only [computeSlideChoice]
  cases hWS : origLoopBounds.min.bind (fun origMin =>
      if !exprMentionsVar sa.loopVar origMin then
        findWarmupShift sa.loopVar sa.step origMin stD.curShift ⟨some rawLo, some rawHi⟩
      else none) with
  | some newShift =>
    cases hOM : origLoopBounds.min with
    | none => simp [hOM] at hWS
    | some origMin =>
      simp only [hOM, Option.bind_some] at hWS
      split at hWS
      · rename_i hNmB
        have hNm : exprMentionsVar sa.loopVar origMin = false := by
          cases h0 : exprMentionsVar sa.loopVar origMin <;> simp_all
        obtain ⟨hShLe, hShNN, _⟩ := findWarmupShift_sound hWS
        refine ⟨rfl, rfl, rfl, rfl, rfl, hShLe, le_rfl, fun _ h => h, hOmvRng, hNewMinSafe0,
          fun fnEnv env => (evalPureInt_slidLo_ge_rawLo (isTotalArithExpr_isPure hLoT) (isTotalArithExpr_isPure hAddT)).1,
          Or.inl ⟨rfl, origMin, stD.curShift, newShift, rfl, hNm, hShNN, le_rfl, hWS⟩⟩
      · simp at hWS
  | none =>
    cases hO : stD.origMinVar? with
    | some mv =>
      dsimp only
      have hMvOk : OkVarWithOMV ap sa.ref ((sa.ref, mv) :: ancOMV) mv :=
        Or.inr ⟨sa.ref, mv, List.mem_cons_self, LoopNest.Ancestor.refl _, rfl⟩
      have hLvOk : OkVarWithOMV ap sa.ref ((sa.ref, mv) :: ancOMV) sa.loopVar :=
        Or.inl (hLvEq ▸ okVarAtScope_loopVar hv ha.san_wf ha.san_init hr1 hrLt)
      have hLoS := exprSafe_of_total_alwaysInt ha hrLt hLoT (by simpa [hO] using hLoAI)
      have hNewS : ExprSafe (OkVarWithOMV ap sa.ref ((sa.ref, mv) :: ancOMV)) newMin := by
        simpa [hO] using hNewMinSafe0
      have hSelSafe : ExprSafe (OkVarWithOMV ap sa.ref ((sa.ref, mv) :: ancOMV))
          (Expr.select (.le (.var sa.loopVar) (.var mv)) rawLo newMin) := by
        refine ⟨by simp [Expr.le, isPureExpr, hLoS.1, hNewS.1],
                by simp [Expr.le, exprHasNoBufField, hLoS.2.1, hNewS.2.1], fun v hvm => ?_⟩
        simp only [Expr.le, exprMentionsVar, Bool.or_eq_true, beq_iff_eq] at hvm
        rcases hvm with ((rfl | rfl) | h1) | h2
        · exact hLvOk
        · exact hMvOk
        · exact hLoS.2.2 v h1
        · exact hNewS.2.2 v h2
      refine ⟨rfl, rfl, rfl, rfl, rfl, le_rfl, le_rfl, fun _ h => h,
        fun mv' hm => by simp at hm; subst mv'; exact hOmvRng mv hO, hSelSafe,
        fun fnEnv env sLo => (evalPureInt_slidLo_ge_rawLo (isTotalArithExpr_isPure hLoT) (isTotalArithExpr_isPure hAddT)).2 _ sLo,
        Or.inr ⟨mv, rfl, rfl⟩⟩
    | none =>
      dsimp only
      set mv : Var := ⟨stD.nextVarId⟩
      have hMvOk : OkVarWithOMV ap sa.ref ((sa.ref, mv) :: ancOMV) mv :=
        Or.inr ⟨sa.ref, mv, List.mem_cons_self, LoopNest.Ancestor.refl _, rfl⟩
      have hLvOk : OkVarWithOMV ap sa.ref ((sa.ref, mv) :: ancOMV) sa.loopVar :=
        Or.inl (hLvEq ▸ okVarAtScope_loopVar hv ha.san_wf ha.san_init hr1 hrLt)
      have hLoS : ExprSafe (OkVarWithOMV ap sa.ref ((sa.ref, mv) :: ancOMV)) rawLo :=
        exprSafe_mono (fun _ => okVarWithOMV_mono (LoopNest.Ancestor.refl _) (fun p (h : p ∈ ancOMV) => List.mem_cons_of_mem (sa.ref, mv) h))
          (exprSafe_of_total_alwaysInt ha hrLt hLoT (by simpa [hO] using hLoAI))
      have hNewS : ExprSafe (OkVarWithOMV ap sa.ref ((sa.ref, mv) :: ancOMV)) newMin :=
        exprSafe_mono (fun _ => okVarWithOMV_mono (LoopNest.Ancestor.refl _) (fun p (h : p ∈ ancOMV) => List.mem_cons_of_mem (sa.ref, mv) h))
          (by simpa [hO] using hNewMinSafe0)
      have hSelSafe : ExprSafe (OkVarWithOMV ap sa.ref ((sa.ref, mv) :: ancOMV))
          (Expr.select (.le (.var sa.loopVar) (.var mv)) rawLo newMin) := by
        refine ⟨by simp [Expr.le, isPureExpr, hLoS.1, hNewS.1],
                by simp [Expr.le, exprHasNoBufField, hLoS.2.1, hNewS.2.1], fun v hvm => ?_⟩
        simp only [Expr.le, exprMentionsVar, Bool.or_eq_true, beq_iff_eq] at hvm
        rcases hvm with ((rfl | rfl) | h1) | h2
        · exact hLvOk
        · exact hMvOk
        · exact hLoS.2.2 v h1
        · exact hNewS.2.2 v h2
      refine ⟨rfl, rfl, rfl, rfl, rfl, le_rfl, Nat.le_succ _,
        fun _ h => by simp at h,
        fun mv' hm => by simp at hm; subst mv'; exact ⟨by omega, by simp [mv]⟩,
        hSelSafe,
        fun fnEnv env sLo => (evalPureInt_slidLo_ge_rawLo (isTotalArithExpr_isPure hLoT) (isTotalArithExpr_isPure hAddT)).2 _ sLo,
        Or.inr ⟨mv, rfl, rfl⟩⟩

/-- Certify the inner per-dimension sliding & folding `foldl` in Step 2 of `slideLoopFunc`
    for a single candidate internal output `sym` of `sf.orig`. -/
theorem slideOutputDims_props {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap) {sa : ScopeAnalysis}
    (hr1 : 1 ≤ sa.ref) (hrLt : sa.ref < spec.loops.size)
    (hFindSa : ap.findScope? sa.ref = some sa)
    (hLvEq : sa.loopVar = ap.resolved.loopVar sa.ref)
    {origLoopBounds : IntervalExpr} {ancOMV : List (LoopRef × Var)}
    {prevSfiAt prevRawAt prevOmvsAt}
    {sf : SanitizedFunc} (hsfMem : sf ∈ ap.sanFuncs)
    (hSfInLF : sf.orig.id ∈ ap.resolved.loopFuncs sa.ref)
    {b : BufferExpr} (hb : b ∈ spec.buffers)
    (hProd : spec.findProducer? b.sym = some sf.orig)
    {st : LoopFoldState} {rawB : BoxExpr}
    (hRawGet : getBoxAssoc st.rawMap b.sym = some rawB)
    (hCurGet : getBoxAssoc st.curMap b.sym = some rawB)
    (hRawLen : rawB.length = b.dims.length)
    (hRawBnd : isBoundedBox rawB = true)
    (hRawSafe : BoxSafe (OkVarWithOMV ap sa.ref
      (match st.origMinVar? with | some mv => (sa.ref, mv) :: ancOMV | none => ancOMV)) rawB)
    (hCand : isSlideFoldCandidate ap sa.ref st.bufFolds b.sym = true)
    {nextVarId0 : Nat} (hNxtGe : nextVarId0 ≤ st.nextVarId)
    (hOmvRange : ∀ mv, st.origMinVar? = some mv → nextVarId0 ≤ mv.id ∧ mv.id < st.nextVarId)
    {finalizedSyms : Var → Prop}
    (hFinSym : finalizedSyms b.sym)
    (hBufInv : LoopBufFoldsInv ap sa origLoopBounds ancOMV prevSfiAt prevRawAt prevOmvsAt
      st.rawMap st.curMap st.curShift st.origMinVar? finalizedSyms st.bufFolds)
    (hDefsInv : ∀ t ∈ st.deferredFolds, finalizedSyms t.1 ∧
      DeferredFoldValid ap sa ancOMV st.origMinVar? st.rawMap t.1 t.2.1 t.2.2)
    (hNoPriorSlideAtR : ∀ bf, findBufFoldList? st.bufFolds b.sym = some bf → bf.slideInfo? = none) :
    let r := sa.ref
    let crops := ap.resolved.loopCrops r
    let stepTotalOk := isTotalArithExpr sa.step && exprAlwaysInt ap 0 [] sa.step
    let allCons := allConsumersInLoop ap r b.sym
    let isTiledHere := crops.any (fun p => p.1 == b.sym)
    let res := (rawB.zipIdx).foldl
      (slideDimStep ap sa origLoopBounds.min ancOMV sf.orig b.sym rawB allCons isTiledHere stepTotalOk)
      (st, rawB)
    let stF := res.1
    let curBF := res.2
    let curMapF := setBoxAssoc stF.curMap b.sym curBF
    stF.rawMap = st.rawMap ∧
    stF.curMap = st.curMap ∧
    stF.reqInL = st.reqInL ∧
    st.curShift ≤ stF.curShift ∧
    st.nextVarId ≤ stF.nextVarId ∧
    (∀ mv, st.origMinVar? = some mv → stF.origMinVar? = some mv) ∧
    (∀ mv, stF.origMinVar? = some mv → nextVarId0 ≤ mv.id ∧ mv.id < stF.nextVarId) ∧
    curBF.length = b.dims.length ∧
    isBoundedBox curBF = true ∧
    BoxSafe (OkVarWithOMV ap r (match stF.origMinVar? with | some mv => (r, mv) :: ancOMV | none => ancOMV)) curBF ∧
    (∀ fnEnv env, BoxEvalCovers fnEnv env curBF rawB ∧
      ∀ eC, evalPureBox fnEnv env curBF = .ok eC → ∃ eR, evalPureBox fnEnv env rawB = .ok eR) ∧
    (∀ bf, findBufFoldList? stF.bufFolds b.sym = some bf → bf.slideInfo? = none → curBF = rawB) ∧
    (∀ bf si, findBufFoldList? stF.bufFolds b.sym = some bf → bf.slideInfo? = some si → si.loopRef = r) ∧
    (∀ v, v ≠ b.sym → findBufFoldList? stF.bufFolds v = findBufFoldList? st.bufFolds v) ∧
    LoopBufFoldsInv ap sa origLoopBounds ancOMV prevSfiAt prevRawAt prevOmvsAt
      stF.rawMap curMapF stF.curShift stF.origMinVar? finalizedSyms stF.bufFolds ∧
    (∀ t ∈ stF.deferredFolds, finalizedSyms t.1 ∧
      DeferredFoldValid ap sa ancOMV stF.origMinVar? stF.rawMap t.1 t.2.1 t.2.2) := by
  have hspec := ha.spec_eq; have hv := ha.resolved_valid; subst hspec
  obtain ⟨node, _, hNodeFind, _, hNotInN, hNotOutN, hNotConstN, hStorePar, _, hNoUnpad⟩ :=
    isSlideFoldCandidate_imp ha hr1 hrLt hCand
  obtain ⟨node', hNodeFind', _, _, hNotInEq, hNotOutEq, hNotConstEq, hStoreEq, _⟩ := ha.nodes_complete b hb
  rw [hNodeFind, Option.some.injEq] at hNodeFind'; subst node'
  have hNotIn : b.sym ∉ ap.spec.inputs := by
    rw [hNotInN] at hNotInEq; simpa using hNotInEq.symm
  have hNotOut : b.sym ∉ ap.spec.outputs := by
    rw [hNotOutN] at hNotOutEq; simpa using hNotOutEq.symm
  have hNotConst : b.constant.isNone = true := by
    cases hC : b.constant with | none => rfl | some _ => rw [hC, hNotConstN] at hNotConstEq; simp at hNotConstEq
  have hStorePar' : ap.spec.loops.Ancestor (ap.resolved.storeAt b.sym) (ap.spec.loops.parentOf sa.ref) :=
    hStoreEq ▸ hStorePar
  have hSfMemSpec : sf.orig ∈ ap.spec.funcs := (ha.sanFuncs_props sf hsfMem).1
  have hProdAnc : ∀ prod, ap.spec.findProducer? b.sym = some prod →
      ap.spec.loops.Ancestor sa.ref (ap.resolved.computeAt prod.id) := by
    intro prod hP
    rw [hProd, Option.some.injEq] at hP; subst prod
    rw [hv.loopFuncs_eq sa.ref hrLt, List.mem_filter] at hSfInLF
    exact (LoopNest.isAncestor_iff_Ancestor hv.tree_wf (hv.func_scopes_valid sf.orig hSfMemSpec).2.1).mp hSfInLF.2
  let PDim : LoopFoldState × BoxExpr → Prop := fun (stD, curB) =>
    let curMapD := setBoxAssoc stD.curMap b.sym curB
    stD.rawMap = st.rawMap ∧
    stD.curMap = st.curMap ∧
    stD.reqInL = st.reqInL ∧
    st.curShift ≤ stD.curShift ∧
    st.nextVarId ≤ stD.nextVarId ∧
    (∀ mv, st.origMinVar? = some mv → stD.origMinVar? = some mv) ∧
    (∀ mv, stD.origMinVar? = some mv → nextVarId0 ≤ mv.id ∧ mv.id < stD.nextVarId) ∧
    curB.length = b.dims.length ∧
    isBoundedBox curB = true ∧
    BoxSafe (OkVarWithOMV ap sa.ref (match stD.origMinVar? with | some mv => (sa.ref, mv) :: ancOMV | none => ancOMV)) curB ∧
    (∀ fnEnv env, BoxEvalCovers fnEnv env curB rawB ∧
      ∀ eC, evalPureBox fnEnv env curB = .ok eC → ∃ eR, evalPureBox fnEnv env rawB = .ok eR) ∧
    (∀ bf, findBufFoldList? stD.bufFolds b.sym = some bf → bf.slideInfo? = none → curB = rawB) ∧
    (∀ bf si, findBufFoldList? stD.bufFolds b.sym = some bf → bf.slideInfo? = some si → si.loopRef = sa.ref) ∧
    (∀ v, v ≠ b.sym → findBufFoldList? stD.bufFolds v = findBufFoldList? st.bufFolds v) ∧
    LoopBufFoldsInv ap sa origLoopBounds ancOMV prevSfiAt prevRawAt prevOmvsAt
      stD.rawMap curMapD stD.curShift stD.origMinVar? finalizedSyms stD.bufFolds ∧
    (∀ t ∈ stD.deferredFolds, finalizedSyms t.1 ∧
      DeferredFoldValid ap sa ancOMV stD.origMinVar? stD.rawMap t.1 t.2.1 t.2.2)
  have hInit : PDim (st, rawB) := by
    refine ⟨rfl, rfl, rfl, le_rfl, le_rfl, fun _ h => h, hOmvRange, hRawLen, hRawBnd, hRawSafe,
      fun fnEnv env => ⟨boxEvalCovers_refl fnEnv env rawB, fun eC h => ⟨eC, h⟩⟩, fun _ _ _ => rfl,
      fun bf si hF hS => by rw [hNoPriorSlideAtR bf hF] at hS; simp at hS,
      fun _ _ => rfl, ?_, hDefsInv⟩
    refine loopBufFoldsInv_mono ha hrLt hBufInv le_rfl (fun _ h => h) (fun _ h => h) (fun _ _ => rfl) ?_
    intro v _
    by_cases hvEq : v = b.sym
    · subst hvEq; rw [getBoxAssoc_set_self, hCurGet]
    · rw [getBoxAssoc_set_ne _ _ hvEq]
  set stepFn := slideDimStep ap sa origLoopBounds.min ancOMV sf.orig b.sym rawB
    (allConsumersInLoop ap sa.ref b.sym) ((ap.resolved.loopCrops sa.ref).any (fun p => p.1 == b.sym))
    (isTotalArithExpr sa.step && exprAlwaysInt ap 0 [] sa.step)
  suffices hFinalPDim : PDim (rawB.zipIdx.foldl stepFn (st, rawB)) by
    exact hFinalPDim
  refine list_foldl_inv PDim stepFn rawB.zipIdx (st, rawB) hInit ?_
  intro ⟨stD, curB⟩ ⟨rawD, d⟩ hMemZip hPD
  have hPD0 : PDim (stD, curB) := hPD
  obtain ⟨hRawEq, hCurEq, hReqEq, hShGe, hNxtDGe, hOmvMono, hOmvRng, hLenC, hBndC, hSafeC, hCovC, hNoSlEq, hSlAtR, hOtherBf, hBufD, hDefsD⟩ := hPD
  have hGetRawD : rawB[d]? = some rawD := by
    obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hMemZip
    have hkLt : k < rawB.length := by simpa using hk
    have hZ : (rawB.zipIdx)[k]? = some (rawB[k], k) := by simp [List.getElem?_zipIdx, List.getElem?_eq_getElem hkLt]
    rw [List.getElem?_eq_getElem hk, hgk, Option.some.injEq, Prod.mk.injEq] at hZ
    rcases hZ with ⟨h1, h2⟩; subst h2; rw [h1]; exact List.getElem?_eq_getElem hkLt
  have hdLt : d < b.dims.length := by have := (List.getElem?_eq_some_iff.mp hGetRawD).1; omega
  have hndD : (stD.bufFolds.map (·.sym)).Nodup := by rw [hBufD.1]; exact hv.buf_syms_nodup
  obtain ⟨bfCur, hBfCurFind, hBfCurSym, hBfCurLen, _, _, hBfCurFolds, hBfCurSlide⟩ := hBufD.2 b hb
  -- Keep `PDim` opaque while unfolding `slideDimStep`, and use explicit `by_cases` on each `if`!
  show PDim (stepFn (stD, curB) (rawD, d))
  unfold stepFn slideDimStep
  dsimp only
  simp only [hBfCurFind]
  by_cases hSkip1 : (((bfCur.foldFactors[d]?).bind id).isSome || !intervalMentionsVar sa.loopVar rawD) = true
  · simp only [hSkip1, ↓reduceIte]; exact hPD0
  · simp only [hSkip1, Bool.false_eq_true, ↓reduceIte]
    by_cases hNotTotAI : (!(isTotalArithInterval rawD &&
        intervalAlwaysInt ap sa.ref (match stD.origMinVar? with | some mv => (sa.ref, mv) :: ancOMV | none => ancOMV) rawD)) = true
    · simp only [hNotTotAI, ↓reduceIte]; exact hPD0
    · simp only [hNotTotAI, Bool.false_eq_true, ↓reduceIte]
      have hTotAI' : isTotalArithInterval rawD = true ∧
          intervalAlwaysInt ap sa.ref (match stD.origMinVar? with | some mv => (sa.ref, mv) :: ancOMV | none => ancOMV) rawD = true := by
        cases h1 : isTotalArithInterval rawD <;> cases h2 : intervalAlwaysInt ap sa.ref _ rawD <;> simp_all
      by_cases hDisj : proveDisjoint sa.loopVar sa.step rawD = true
      · simp only [hDisj, ↓reduceIte]
        by_cases hAllConsB : allConsumersInLoop ap sa.ref b.sym = true
        · simp only [hAllConsB, ↓reduceIte]
          obtain ⟨_, hAllCons⟩ := allConsumersInLoop_imp ha hrLt hAllConsB
          cases hExt : constExtentUpperBound sa.loopVar sa.step rawD with
          | none => exact hPD0
          | some ff =>
            dsimp only
            by_cases hSer : (isStaticSerial sa.maxWorkers || !stD.dataParallel) = true
            · simp only [hSer, ↓reduceIte]; dsimp only [PDim]
              have hMapSym : (setDimFoldList stD.bufFolds b.sym d ⟨ff, ff, sa.ref⟩).map (·.sym) = ap.spec.buffers.map (·.sym) :=
                (setDimFoldList_map_sym stD.bufFolds b.sym d ⟨ff, ff, sa.ref⟩).trans hBufD.1
              have hBfNewFind : findBufFoldList? (setDimFoldList stD.bufFolds b.sym d ⟨ff, ff, sa.ref⟩) b.sym =
                  some { bfCur with foldFactors := bfCur.foldFactors.set d (some ⟨ff, ff, sa.ref⟩) } :=
                setDimFoldList_find_self hndD hBfCurFind d ⟨ff, ff, sa.ref⟩
              refine ⟨hRawEq, hCurEq, hReqEq, hShGe, hNxtDGe, hOmvMono, hOmvRng, hLenC, hBndC, hSafeC, hCovC, ?_, ?_, ?_, ?_, hDefsD⟩
              · intro bf' hF' hNS'
                rw [hBfNewFind, Option.some.injEq] at hF'; subst bf'
                exact hNoSlEq bfCur hBfCurFind hNS'
              · intro bf' si' hF' hS'
                rw [hBfNewFind, Option.some.injEq] at hF'; subst bf'
                exact hSlAtR bfCur si' hBfCurFind hS'
              · intro v hne; exact (setDimFoldList_find_ne hndD hne d ⟨ff, ff, sa.ref⟩).trans (hOtherBf v hne)
              · refine ⟨hMapSym, fun b' hb' => ?_⟩
                by_cases hEqSym : b'.sym = b.sym
                · have hbEq : b' = b := Option.some.inj
                    (((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hb', hEqSym⟩).symm.trans
                     ((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hb, rfl⟩))
                  subst hbEq
                  refine ⟨_, hBfNewFind, hBfCurSym, by simp [hBfCurLen], ?_, ?_, ?_, hBfCurSlide⟩
                  · intro hBad; rcases hBad with h1 | h2 | h3
                    · exact absurd h1 hNotIn
                    · exact absurd h2 hNotOut
                    · cases hC : b'.constant <;> simp [hC] at hNotConst h3
                  · intro hNp; rw [hProd] at hNp; simp at hNp
                  · intro d' fi' hGet'
                    by_cases hdeq : d' = d
                    · subst hdeq
                      have hlt : d' < bfCur.foldFactors.length := by rw [hBfCurLen]; exact hdLt
                      rw [List.getElem?_set_self hlt] at hGet'
                      simp only [Option.some.injEq] at hGet'; subst fi'
                      refine ⟨hr1, le_rfl, fun hlt => by dsimp [LoopRef] at hlt; omega, fun _ => ⟨hFinSym, ?_⟩, ?_⟩
                      · exact dimFoldValidAt_of_constExtent ha hr1 hrLt hFindSa hLvEq hb hStorePar' hProdAnc hAllCons hNoUnpad
                          (hRawEq ▸ hRawGet) (fun _ h => h) hGetRawD hTotAI'.1 hTotAI'.2 hExt ff
                      · intro si hSi
                        rw [hSlAtR bfCur si hBfCurFind hSi]; exact LoopNest.Ancestor.refl _
                    · rw [List.getElem?_set_ne (Ne.symm hdeq)] at hGet'
                      exact hBfCurFolds d' fi' hGet'
                · obtain ⟨bf0, hFind0, hRest⟩ := hBufD.2 b' hb'
                  refine ⟨bf0, (setDimFoldList_find_ne hndD hEqSym d ⟨ff, ff, sa.ref⟩).trans hFind0, hRest⟩
            · simp only [hSer, Bool.false_eq_true, ↓reduceIte]; dsimp only [PDim]
              obtain ⟨hFfPos, _⟩ := constExtentUpperBound_sound hExt
              refine ⟨hRawEq, hCurEq, hReqEq, hShGe, hNxtDGe, hOmvMono, hOmvRng, hLenC, hBndC, hSafeC, hCovC, hNoSlEq, hSlAtR, hOtherBf, hBufD, ?_⟩
              intro t ht
              rcases List.mem_append.mp ht with hOld | hNew
              · exact hDefsD t hOld
              · simp only [List.mem_singleton] at hNew; subst t
                exact ⟨hFinSym, b, hb, rfl, hNotIn, hNotOut, hNotConst, hdLt, hStorePar', hProdAnc, hAllCons, hNoUnpad,
                  hFfPos, rawB, rawD, hRawEq ▸ hRawGet, hGetRawD, hTotAI'.1, hTotAI'.2, hExt⟩
        · simp only [hAllConsB, Bool.false_eq_true, ↓reduceIte]; exact hPD0
      · simp only [hDisj, Bool.false_eq_true, ↓reduceIte]
        by_cases hSlideGuard : (!(ap.resolved.loopCrops sa.ref).any (fun p => p.1 == b.sym) &&
            !bfCur.slideInfo?.isSome &&
            (isTotalArithExpr sa.step && exprAlwaysInt ap 0 [] sa.step) &&
            producerComputesFullCurAt ap sa.ref sf.orig b.sym &&
            canSlideOutput sf.orig sa.loopVar b.sym d stD.rawMap rawB) = true
        · simp only [hSlideGuard, ↓reduceIte]
          simp only [Bool.and_eq_true, Bool.not_eq_true'] at hSlideGuard
          obtain ⟨⟨⟨⟨hNotTiledB, hNotAlreadySlidB⟩, ⟨hStT, hStAI⟩⟩, hFullCurB⟩, hCanSlideB⟩ := hSlideGuard
          have hProdFullCur : ∀ prod, ap.spec.findProducer? b.sym = some prod →
              ap.spec.loops.Ancestor sa.ref (ap.resolved.computeAt prod.id) ∧
              (ap.resolved.computeAt prod.id = sa.ref ∨
                ∃ c, ap.spec.loops.directChildOf sa.ref (ap.resolved.computeAt prod.id) = some c ∧
                  ∃ g ∈ ap.spec.funcs, (∃ inp ∈ g.inputs, inp.buffer = b.sym) ∧
                    ¬ ap.spec.loops.Ancestor c (ap.resolved.computeAt g.id)) := by
            intro prod hProd'
            refine ⟨hProdAnc prod hProd', ?_⟩
            have hProdEq : prod = sf.orig := Option.some.inj (hProd'.symm.trans hProd)
            subst hProdEq
            unfold producerComputesFullCurAt at hFullCurB
            rcases Bool.or_eq_true .. |>.mp hFullCurB with hEq | hCh
            · exact Or.inl (beq_iff_eq.mp hEq)
            · cases hDC : ap.spec.loops.directChildOf sa.ref (ap.resolved.computeAt sf.orig.id) with
              | none => simp [hDC] at hCh
              | some c =>
                rw [hDC] at hCh
                obtain ⟨g, hgMem, hgProp⟩ := List.any_eq_true.mp hCh
                simp only [Bool.and_eq_true, Bool.not_eq_true', List.any_eq_true, beq_iff_eq] at hgProp
                obtain ⟨⟨inp, hinp, hBufEq⟩, hNotAncB⟩ := hgProp
                refine Or.inr ⟨c, rfl, g, hgMem, ⟨inp, hinp, hBufEq⟩, fun hAncG => ?_⟩
                have hAncB := (LoopNest.isAncestor_iff_Ancestor hv.tree_wf (hv.func_scopes_valid g hgMem).2.1).mpr hAncG
                rw [hAncB] at hNotAncB; simp at hNotAncB
          have hNotTiled : ∀ d', (b.sym, d') ∉ ap.resolved.loopCrops sa.ref := by
            intro d' hm
            have : (ap.resolved.loopCrops sa.ref).any (fun p => p.1 == b.sym) = true :=
              List.any_eq_true.mpr ⟨(b.sym, d'), hm, beq_self_eq_true _⟩
            rw [this] at hNotTiledB; simp at hNotTiledB
          have hBfNoSlide : bfCur.slideInfo? = none := by
            cases hS : bfCur.slideInfo? with | none => rfl | some _ => simp [hS] at hNotAlreadySlidB
          have hCurEqRaw : curB = rawB := hNoSlEq bfCur hBfCurFind hBfNoSlide
          unfold canSlideOutput at hCanSlideB
          simp only [Bool.and_eq_true, Bool.not_eq_true'] at hCanSlideB
          have hNoMentOther : boxMentionsVarExcept sa.loopVar d rawB = false := hCanSlideB.1
          cases hMin : rawD.min with
          | none => simp [isTotalArithInterval, hMin] at hTotAI'
          | some rawLo =>
            cases hMax : rawD.max with
            | none => simp [isTotalArithInterval, hMin, hMax] at hTotAI'
            | some rawHi =>
              dsimp only
              by_cases hMonoB : (isMonoNonDec sa.loopVar rawLo && isMonoNonDec sa.loopVar rawHi) = true
              · simp only [hMonoB, ↓reduceIte]
                simp only [Bool.and_eq_true] at hMonoB
                obtain ⟨hMonoLo, hMonoHi⟩ := hMonoB
                have hRawDEq : rawD = ⟨some rawLo, some rawHi⟩ := by cases rawD; simp_all
                simp only [isTotalArithInterval, hMin, hMax, Bool.and_eq_true] at hTotAI'
                simp only [intervalAlwaysInt, hMin, hMax, Bool.and_eq_true] at hTotAI'
                obtain ⟨⟨hLoT, hHiT⟩, ⟨hLoAI, hHiAI⟩⟩ := hTotAI'
                set prevHi := substVar sa.loopVar (.sub (.var sa.loopVar) sa.step) rawHi
                set newMin := Expr.max rawLo (.add prevHi (.const 1))
                have hChoice := computeSlideChoice_props ha hr1 hrLt hLvEq (origLoopBounds := origLoopBounds)
                  hLoT hHiT hStT hStAI hLoAI hHiAI (le_trans hNxtGe hNxtDGe) hOmvRng
                rw [hRawDEq]
                rcases hPair : computeSlideChoice sa origLoopBounds.min stD ⟨some rawLo, some rawHi⟩ rawLo newMin with ⟨stSlide, slidLo⟩
                dsimp only at hChoice
                rw [hPair] at hChoice
                obtain ⟨hSlRaw, hSlCur, hSlReq, hSlBf, hSlDef, hSlSh, hSlNxt, hSlOmvMono, hSlOmvRng, hSlSafe, hSlGe, hSlKind⟩ := hChoice
                dsimp only [PDim]
                have hSubOMV' : ∀ p ∈ (match stD.origMinVar? with | some mv => (sa.ref, mv) :: ancOMV | none => ancOMV),
                    p ∈ (match stSlide.origMinVar? with | some mv => (sa.ref, mv) :: ancOMV | none => ancOMV) := by
                  intro p hp
                  cases h1 : stD.origMinVar? with
                  | none => simp only [h1] at hp; cases stSlide.origMinVar? with | none => exact hp | some _ => exact List.mem_cons_of_mem _ hp
                  | some mv => rw [hSlOmvMono mv h1]; simp only [h1] at hp; exact hp
                set bf1 := setSlideInfoList stSlide.bufFolds b.sym ⟨sa.ref, d⟩
                set bf2 := if allConsumersInLoop ap sa.ref b.sym then
                  match constExtentUpperBound sa.loopVar sa.step ⟨some rawLo, some rawHi⟩ with
                  | some ff =>
                    let ov := match constExtentUpperBound sa.loopVar sa.step ⟨some newMin, some rawHi⟩ with
                      | some o => min ff o
                      | none => ff
                    setDimFoldList bf1 b.sym d ⟨ff, ov, sa.ref⟩
                  | none => bf1
                  else bf1
                set curB' := curB.set d ⟨some slidLo, some rawHi⟩
                have hCurB'Eq : curB' = rawB.set d ⟨some slidLo, some rawHi⟩ := by simp [curB', hCurEqRaw]
                have hHiSafe' : ExprSafe (OkVarWithOMV ap sa.ref
                    (match stSlide.origMinVar? with | some mv => (sa.ref, mv) :: ancOMV | none => ancOMV)) rawHi :=
                  exprSafe_mono (fun _ => okVarWithOMV_mono (LoopNest.Ancestor.refl _) hSubOMV')
                    (exprSafe_of_total_alwaysInt ha hrLt hHiT hHiAI)
                have hCurB'Safe : BoxSafe (OkVarWithOMV ap sa.ref
                    (match stSlide.origMinVar? with | some mv => (sa.ref, mv) :: ancOMV | none => ancOMV)) curB' := by
                  intro iv hiv
                  obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hiv
                  by_cases hkd : k = d
                  · subst hkd
                    have hlt : k < curB.length := by simp [curB'] at hk; omega
                    simp only [curB', List.getElem_set_self] at hgk; subst iv
                    exact ⟨fun e he => by simp at he; subst he; exact hSlSafe,
                           fun e he => by simp at he; subst he; exact hHiSafe'⟩
                  · have hlt : k < curB.length := by simp [curB'] at hk; omega
                    simp only [curB', List.getElem_set_ne (Ne.symm hkd)] at hgk; subst iv
                    have hIv := hSafeC curB[k] (List.getElem_mem hlt)
                    exact ⟨fun e he => exprSafe_mono (fun _ => okVarWithOMV_mono (LoopNest.Ancestor.refl _) hSubOMV') (hIv.1 e he),
                           fun e he => exprSafe_mono (fun _ => okVarWithOMV_mono (LoopNest.Ancestor.refl _) hSubOMV') (hIv.2 e he)⟩
                have hCurB'Bnd : isBoundedBox curB' = true := by
                  unfold isBoundedBox; rw [List.all_eq_true]; intro iv hiv
                  obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hiv
                  by_cases hkd : k = d
                  · subst hkd
                    have hlt : k < curB.length := by simp [curB'] at hk; omega
                    simp only [curB', List.getElem_set_self] at hgk; subst iv; rfl
                  · have hlt : k < curB.length := by simp [curB'] at hk; omega
                    simp only [curB', List.getElem_set_ne (Ne.symm hkd)] at hgk; subst iv
                    exact List.all_eq_true.mp hBndC curB[k] (List.getElem_mem hlt)
                have hCurB'Cov : ∀ fnEnv env, BoxEvalCovers fnEnv env curB' rawB ∧
                    ∀ eC, evalPureBox fnEnv env curB' = .ok eC → ∃ eR, evalPureBox fnEnv env rawB = .ok eR :=
                  fun fnEnv env => by
                    rw [hCurB'Eq]
                    exact ⟨boxEvalCovers_set_slidLo (hRawDEq ▸ hGetRawD) (hSlGe fnEnv env),
                           fun eC hEC => evalPureBox_set_slidLo_imp_raw (hRawDEq ▸ hGetRawD) (hSlGe fnEnv env) hEC⟩
                have hBf1Map : bf1.map (·.sym) = ap.spec.buffers.map (·.sym) :=
                  (setSlideInfoList_map_sym stSlide.bufFolds b.sym ⟨sa.ref, d⟩).trans (hSlBf ▸ hBufD.1)
                have hnd1 : (bf1.map (·.sym)).Nodup := by rw [hBf1Map]; exact hv.buf_syms_nodup
                have hBf1Self : findBufFoldList? bf1 b.sym = some { bfCur with slideInfo? := some ⟨sa.ref, d⟩ } :=
                  setSlideInfoList_find_self (hSlBf ▸ hndD) (hSlBf ▸ hBfCurFind) ⟨sa.ref, d⟩
                have hBf1Ne : ∀ v, v ≠ b.sym → findBufFoldList? bf1 v = findBufFoldList? stD.bufFolds v := fun v hne => by
                  dsimp only [bf1]; rw [setSlideInfoList_find_ne (hSlBf ▸ hndD) hne, hSlBf]
                have hPendNew : SlidePendingInLoop ap sa origLoopBounds ancOMV
                    stSlide.rawMap (setBoxAssoc stSlide.curMap b.sym curB')
                    stSlide.curShift stSlide.origMinVar? b d := by
                  refine ⟨hStorePar', hProdFullCur, hdLt, hNotTiled, fun rawB' curB'' hR' hC' => ?_⟩
                  rw [hSlRaw, hRawEq, hRawGet, Option.some.injEq] at hR'; subst rawB'
                  rw [getBoxAssoc_set_self, Option.some.injEq] at hC'; subst curB''
                  refine ⟨fun d' hne iv hGetIv => ?_, rawLo, rawHi, slidLo, hRawDEq ▸ hGetRawD, ?_,
                    hLoT, hHiT, hStT, hStAI,
                    exprAlwaysInt_mono hv.tree_wf hrLt (LoopNest.Ancestor.refl _) hSubOMV' (isTotalArithExpr_noBufField hLoT) hLoAI,
                    exprAlwaysInt_mono hv.tree_wf hrLt (LoopNest.Ancestor.refl _) hSubOMV' (isTotalArithExpr_noBufField hHiT) hHiAI,
                    hMonoLo, hMonoHi, hSlKind⟩
                  · refine ⟨boxMentionsVarExcept_eq_false_imp hNoMentOther hne hGetIv, ?_⟩
                    rw [hCurB'Eq, List.getElem?_set_ne (Ne.symm hne), hGetIv]
                  · rw [hCurB'Eq, List.getElem?_set_self (by omega)]
                have hBf2Props :
                    (∀ bf, findBufFoldList? bf2 b.sym = some bf → bf.slideInfo? = none → curB' = rawB) ∧
                    (∀ bf si, findBufFoldList? bf2 b.sym = some bf → bf.slideInfo? = some si → si.loopRef = sa.ref) ∧
                    (∀ v, v ≠ b.sym → findBufFoldList? bf2 v = findBufFoldList? st.bufFolds v) ∧
                    LoopBufFoldsInv ap sa origLoopBounds ancOMV prevSfiAt prevRawAt prevOmvsAt
                      stSlide.rawMap (setBoxAssoc stSlide.curMap b.sym curB')
                      stSlide.curShift stSlide.origMinVar? finalizedSyms bf2 := by
                  have hInv1 : LoopBufFoldsInv ap sa origLoopBounds ancOMV prevSfiAt prevRawAt prevOmvsAt
                      stSlide.rawMap (setBoxAssoc stSlide.curMap b.sym curB')
                      stSlide.curShift stSlide.origMinVar? finalizedSyms bf1 := by
                    refine ⟨hBf1Map, fun b' hb' => ?_⟩
                    by_cases hEqSym : b'.sym = b.sym
                    · have hbEq : b' = b := Option.some.inj
                        (((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hb', hEqSym⟩).symm.trans
                         ((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hb, rfl⟩))
                      subst hbEq
                      refine ⟨_, hBf1Self, hBfCurSym, hBfCurLen, ?_, ?_, ?_, ?_⟩
                      · intro hBad; rcases hBad with h1 | h2 | h3
                        · exact absurd h1 hNotIn
                        · exact absurd h2 hNotOut
                        · cases hC : b'.constant <;> simp [hC] at hNotConst h3
                      · intro hNp; rw [hProd] at hNp; simp at hNp
                      · intro d' fi' hGet'
                        obtain ⟨h1, h2, hLt, hEqR, _⟩ := hBfCurFolds d' fi' hGet'
                        refine ⟨h1, h2, hLt, fun hR => ?_, fun si' hSi' => ?_⟩
                        · obtain ⟨hFinB, hDF⟩ := hEqR hR
                          refine ⟨hFinB, hDF.1, hDF.2.1, hDF.2.2.1, hDF.2.2.2.1, hDF.2.2.2.2.1, ?_⟩
                          intro rawB' hR' fnEnv env eRaw hInt' hSt hEv lo hi hGet
                          dsimp only at hR' hInt'
                          rw [hSlRaw] at hR'
                          exact hDF.2.2.2.2.2 rawB' hR' fnEnv env eRaw
                            (intEnvWithOMV_mono (LoopNest.Ancestor.refl _) hSubOMV' hInt') hSt hEv lo hi hGet
                        · simp only [Option.some.injEq] at hSi'; subst si'
                          have hAncFi : ap.spec.loops.Ancestor fi'.loopRef (ap.resolved.computeAt sf.orig.id) := by
                            by_cases hlt : fi'.loopRef < sa.ref
                            · exact (hLt hlt).2.2.2.1 sf.orig hProd
                            · have hEq : fi'.loopRef = sa.ref := by dsimp [LoopRef] at *; omega
                              exact hEq ▸ hProdAnc sf.orig hProd
                          exact LoopNest.Ancestor_of_common_desc hv.tree_wf
                            (hv.func_scopes_valid sf.orig hSfMemSpec).2.1 hAncFi (hProdAnc sf.orig hProd) h2
                      · intro si' hSi'; simp only [Option.some.injEq] at hSi'; subst si'
                        exact ⟨hr1, le_rfl, fun hlt => by dsimp [LoopRef] at hlt; omega, fun _ => ⟨hFinSym, hPendNew⟩⟩
                    · obtain ⟨bf0, hFind0, hSym0, hLen0, hExt0, hNoProd0, hFolds0, hSlide0⟩ := hBufD.2 b' hb'
                      have hFind1 : findBufFoldList? bf1 b'.sym = some bf0 := (hBf1Ne b'.sym hEqSym).trans hFind0
                      refine ⟨bf0, hFind1, hSym0, hLen0, hExt0, hNoProd0, fun d' fi' hFi' => ?_, fun si' hSi' => ?_⟩
                      · obtain ⟨h1, h2, hLt, hEqR, hAncSi⟩ := hFolds0 d' fi' hFi'
                        refine ⟨h1, h2, hLt, fun hR => ?_, hAncSi⟩
                        obtain ⟨hFinB, hDF⟩ := hEqR hR
                        refine ⟨hFinB, hDF.1, hDF.2.1, hDF.2.2.1, hDF.2.2.2.1, hDF.2.2.2.2.1, ?_⟩
                        intro rawB' hR' fnEnv env eRaw hInt' hSt hEv lo hi hGet
                        dsimp only at hR' hInt'
                        rw [hSlRaw] at hR'
                        exact hDF.2.2.2.2.2 rawB' hR' fnEnv env eRaw
                          (intEnvWithOMV_mono (LoopNest.Ancestor.refl _) hSubOMV' hInt') hSt hEv lo hi hGet
                      · obtain ⟨h1, h2, hLt, hEqR⟩ := hSlide0 si' hSi'
                        refine ⟨h1, h2, hLt, fun hR => ?_⟩
                        obtain ⟨hFinB, hP0⟩ := hEqR hR
                        refine ⟨hFinB, hP0.1, hP0.2.1, hP0.2.2.1, hP0.2.2.2.1, ?_⟩
                        intro rawB' curB'' hR' hC'
                        rw [hSlRaw] at hR'
                        rw [getBoxAssoc_set_ne _ _ hEqSym, hSlCur] at hC'
                        have hC0 : getBoxAssoc (setBoxAssoc stD.curMap b.sym curB) b'.sym = some curB'' := by
                          rw [getBoxAssoc_set_ne _ _ hEqSym]; exact hC'
                        obtain ⟨hO, rL, rH, cL, hGR, hGC, hLT, hHT, hST, hSAI, hLAI, hHAI, hML, hMH, hK⟩ :=
                          hP0.2.2.2.2 rawB' curB'' hR' hC0
                        refine ⟨hO, rL, rH, cL, hGR, hGC, hLT, hHT, hST, hSAI,
                          exprAlwaysInt_mono hv.tree_wf hrLt (LoopNest.Ancestor.refl _) hSubOMV' (isTotalArithExpr_noBufField hLT) hLAI,
                          exprAlwaysInt_mono hv.tree_wf hrLt (LoopNest.Ancestor.refl _) hSubOMV' (isTotalArithExpr_noBufField hHT) hHAI,
                          hML, hMH, ?_⟩
                        rcases hK with ⟨hCE, oM, s0, sh, hOM, hNm, hNN, hLe, hWS⟩ | ⟨mv, hOmv1, hCE⟩
                        · exact Or.inl ⟨hCE, oM, s0, sh, hOM, hNm, hNN, le_trans hLe hSlSh, hWS⟩
                        · exact Or.inr ⟨mv, hSlOmvMono mv hOmv1, hCE⟩
                  dsimp only [bf2]
                  by_cases hAllConsB : allConsumersInLoop ap sa.ref b.sym = true
                  · simp only [hAllConsB, ↓reduceIte]
                    obtain ⟨_, hAllCons⟩ := allConsumersInLoop_imp ha hrLt hAllConsB
                    cases hExt : constExtentUpperBound sa.loopVar sa.step ⟨some rawLo, some rawHi⟩ with
                    | none =>
                      refine ⟨fun bf hF hNS => by rw [hBf1Self, Option.some.injEq] at hF; subst bf; simp at hNS,
                        fun bf si hF hS => by rw [hBf1Self, Option.some.injEq] at hF; subst bf; simp at hS; subst si; rfl,
                        fun v hne => (hBf1Ne v hne).trans (hOtherBf v hne), hInv1⟩
                    | some ff =>
                      dsimp only
                      set ov := match constExtentUpperBound sa.loopVar sa.step ⟨some newMin, some rawHi⟩ with
                        | some o => min ff o
                        | none => ff
                      have hBf2Map : (setDimFoldList bf1 b.sym d ⟨ff, ov, sa.ref⟩).map (·.sym) = ap.spec.buffers.map (·.sym) :=
                        (setDimFoldList_map_sym bf1 b.sym d ⟨ff, ov, sa.ref⟩).trans hBf1Map
                      have hBf2Self : findBufFoldList? (setDimFoldList bf1 b.sym d ⟨ff, ov, sa.ref⟩) b.sym =
                          some { bfCur with foldFactors := bfCur.foldFactors.set d (some ⟨ff, ov, sa.ref⟩),
                                            slideInfo? := some ⟨sa.ref, d⟩ } :=
                        setDimFoldList_find_self hnd1 hBf1Self d ⟨ff, ov, sa.ref⟩
                      refine ⟨fun bf hF hNS => by rw [hBf2Self, Option.some.injEq] at hF; subst bf; simp at hNS,
                        fun bf si hF hS => by rw [hBf2Self, Option.some.injEq] at hF; subst bf; simp at hS; subst si; rfl,
                        fun v hne => (setDimFoldList_find_ne hnd1 hne d ⟨ff, ov, sa.ref⟩).trans ((hBf1Ne v hne).trans (hOtherBf v hne)),
                        ⟨hBf2Map, fun b' hb' => ?_⟩⟩
                      by_cases hEqSym : b'.sym = b.sym
                      · have hbEq : b' = b := Option.some.inj
                          (((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hb', hEqSym⟩).symm.trans
                           ((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hb, rfl⟩))
                        subst hbEq
                        obtain ⟨bf1Self, hF1, hS1, hL1, _, hNP1, hFolds1, hSlide1⟩ := hInv1.2 b' hb'
                        rw [hBf1Self, Option.some.injEq] at hF1; subst bf1Self
                        refine ⟨_, hBf2Self, hS1, by simp [hL1], ?_, hNP1, fun d' fi' hGet' => ?_, hSlide1⟩
                        · intro hBad; rcases hBad with h1 | h2 | h3
                          · exact absurd h1 hNotIn
                          · exact absurd h2 hNotOut
                          · cases hC : b'.constant <;> simp [hC] at hNotConst h3
                        · by_cases hdeq : d' = d
                          · subst hdeq
                            have hlt : d' < bfCur.foldFactors.length := by rw [hBfCurLen]; exact hdLt
                            rw [List.getElem?_set_self hlt] at hGet'
                            simp only [Option.some.injEq] at hGet'; subst fi'
                            refine ⟨hr1, le_rfl, fun hlt => by dsimp [LoopRef] at hlt; omega, fun _ => ⟨hFinSym, ?_⟩, fun si' hSi' => ?_⟩
                            · exact dimFoldValidAt_of_constExtent ha hr1 hrLt hFindSa hLvEq hb' hStorePar' hProdAnc hAllCons hNoUnpad
                                (by rw [hSlRaw, hRawEq, hRawGet]) (fun _ h => h) (hRawDEq ▸ hGetRawD)
                                (by simp [isTotalArithInterval, hLoT, hHiT])
                                (intervalAlwaysInt_mono hv.tree_wf hrLt (LoopNest.Ancestor.refl _) hSubOMV'
                                  (by simp [isTotalArithInterval, hLoT, hHiT])
                                  (by simp [intervalAlwaysInt, hLoAI, hHiAI])) hExt ov
                            · simp only [Option.some.injEq] at hSi'; subst si'; exact LoopNest.Ancestor.refl _
                          · rw [List.getElem?_set_ne (Ne.symm hdeq)] at hGet'
                            exact hFolds1 d' fi' hGet'
                      · obtain ⟨bf0, hFind0, hRest⟩ := hInv1.2 b' hb'
                        refine ⟨bf0, (setDimFoldList_find_ne hnd1 hEqSym d ⟨ff, ov, sa.ref⟩).trans hFind0, hRest⟩
                  · simp only [hAllConsB, Bool.false_eq_true, ↓reduceIte]
                    refine ⟨fun bf hF hNS => by rw [hBf1Self, Option.some.injEq] at hF; subst bf; simp at hNS,
                      fun bf si hF hS => by rw [hBf1Self, Option.some.injEq] at hF; subst bf; simp at hS; subst si; rfl,
                      fun v hne => (hBf1Ne v hne).trans (hOtherBf v hne), hInv1⟩
                have hDefsNew : ∀ t ∈ stSlide.deferredFolds, finalizedSyms t.1 ∧
                    DeferredFoldValid ap sa ancOMV stSlide.origMinVar? stSlide.rawMap t.1 t.2.1 t.2.2 := by
                  intro t ht
                  rw [hSlDef] at ht
                  obtain ⟨hFT, bT, hbT, hSymT, hInT, hOutT, hCT, hdT, hSPT, hPAT, hACT, hNUT, hPosT, rBT, rDT, hGRT, hGDT, hTT, hAIT, hExtT⟩ :=
                    hDefsD t ht
                  exact ⟨hFT, bT, hbT, hSymT, hInT, hOutT, hCT, hdT, hSPT, hPAT, hACT, hNUT, hPosT, rBT, rDT,
                    hSlRaw ▸ hGRT, hGDT, hTT,
                    intervalAlwaysInt_mono hv.tree_wf hrLt (LoopNest.Ancestor.refl _) hSubOMV' hTT hAIT, hExtT⟩
                exact ⟨hSlRaw.trans hRawEq, hSlCur.trans hCurEq, hSlReq.trans hReqEq,
                  le_trans hShGe hSlSh, le_trans hNxtDGe hSlNxt,
                  fun mv hm => hSlOmvMono mv (hOmvMono mv hm), hSlOmvRng,
                  by simp [curB', hLenC], hCurB'Bnd, hCurB'Safe, hCurB'Cov,
                  hBf2Props.1, hBf2Props.2.1, hBf2Props.2.2.1, hBf2Props.2.2.2, hDefsNew⟩
              · simp only [hMonoB, Bool.false_eq_true, ↓reduceIte]; exact hPD0
        · simp only [hSlideGuard, Bool.false_eq_true, ↓reduceIte]; exact hPD0

/-! ### Stage 3a Single-Loop & All-Loops Certification (`slideAndFold_valid`) -/

/-- `SanFuncsReady` reconstructed from `AnalyzedValid`. -/
theorem analyzedValid_sanFuncsReady {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap) :
    SanFuncsReady spec ap.resolved ap.sanitizer ap.sanFuncs :=
  { nodup := ha.sanFuncs_nodup
    complete := ha.sanFuncs_complete
    mem_spec := fun sf hsf => (ha.sanFuncs_props sf hsf).1
    inputs_len := fun sf hsf => (ha.sanFuncs_props sf hsf).2.1
    inputs_safe := fun sf hsf i sinp inp hgi hgo => by
      obtain ⟨p1, p2, p3, _, p5, p6, p7, _, _, p10, _⟩ := (ha.sanFuncs_props sf hsf).2.2.1 i sinp inp hgi hgo
      exact ⟨p1, p2, p3, p5, p6, p7, p10⟩ }

theorem computeInputBounds_safe_withOMV {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap) {r : LoopRef} (hr : r < spec.loops.size)
    {omvs : List (LoopRef × Var)} {sf : SanitizedFunc} (hsf : sf ∈ ap.sanFuncs)
    {sinp : SanitizedFuncInput} (hsinp : sinp ∈ sf.inputs)
    {outBoxes : List BoxExpr}
    (hBoxes : ∀ ob ∈ outBoxes, BoxSafe (OkVarWithOMV ap r omvs) ob) :
    BoxSafe (OkVarWithOMV ap r omvs) (computeInputBounds sf.toFunc sinp.toFuncInput outBoxes) := by
  have hspec := ha.spec_eq; have hv := ha.resolved_valid; subst hspec
  have hsfr := analyzedValid_sanFuncsReady ha
  have hAnc : ap.spec.loops.Ancestor 0 r := LoopNest.root_ancestor hv.tree_wf hr
  obtain ⟨_, hICSafe, hBSafe⟩ := sanFunc_input_safe hsfr hsf hsinp
  have hICr : BoxSafe (OkVarWithOMV ap r omvs) sinp.toFuncInput.inputCrop :=
    fun iv hiv =>
      let ⟨h1, h2⟩ := hICSafe iv hiv
      ⟨fun e he => exprSafe_mono (fun _ h => Or.inl (okVarAtScope_mono hAnc h)) (h1 e he),
       fun e he => exprSafe_mono (fun _ h => Or.inl (okVarAtScope_mono hAnc h)) (h2 e he)⟩
  apply computeInputBounds_safe hBoxes _ hICr
  intro iv hiv
  obtain ⟨h1, h2⟩ := hBSafe iv hiv
  exact ⟨fun e he =>
      let ⟨hp, hnb, hvs⟩ := h1 e he
      ⟨hp, hnb, fun v hvm _ => Or.inl (okVarAtScope_mono hAnc (hvs v hvm))⟩,
    fun e he =>
      let ⟨hp, hnb, hvs⟩ := h2 e he
      ⟨hp, hnb, fun v hvm _ => Or.inl (okVarAtScope_mono hAnc (hvs v hvm))⟩⟩

/-- Finalized `bufFolds` invariant across completed loops `1 .. maxRef`. -/
def PrevBufFoldsInv (ap : AnalyzedPipeline) (maxRef : LoopRef)
    (sfiAt : LoopRef → Option ScopeFoldInfo)
    (rawAt : LoopRef → Var → Option BoxExpr)
    (omvsAt : LoopRef → List (LoopRef × Var))
    (bfs : List BufferFoldInfo) : Prop :=
  bfs.map (·.sym) = ap.spec.buffers.map (·.sym) ∧
  ∀ b ∈ ap.spec.buffers, ∃ bf, findBufFoldList? bfs b.sym = some bf ∧
    bf.sym = b.sym ∧
    bf.foldFactors.length = b.dims.length ∧
    ((b.sym ∈ ap.spec.inputs ∨ b.sym ∈ ap.spec.outputs ∨ b.constant.isSome = true) →
      (∀ (d : Nat) (fi : DimFoldInfo), bf.foldFactors[d]? = some (some fi) → False) ∧
      bf.slideInfo? = none) ∧
    ((ap.spec.findProducer? b.sym).isNone = true → bf.slideInfo? = none) ∧
    (∀ (d : Nat) (fi : DimFoldInfo), bf.foldFactors[d]? = some (some fi) →
      1 ≤ fi.loopRef ∧ fi.loopRef ≤ maxRef ∧
      DimFoldValidAt ap rawAt omvsAt b d fi ∧
      ∀ si, bf.slideInfo? = some si → ap.spec.loops.Ancestor fi.loopRef si.loopRef) ∧
    (∀ si, bf.slideInfo? = some si →
      1 ≤ si.loopRef ∧ si.loopRef ≤ maxRef ∧
      SlideValidAt ap sfiAt omvsAt b si)

/-- Certify `slideAndFoldOneLoop` for a single non-root loop `r = sa.ref` (`1 ≤ r < loops.size`). -/
theorem slideAndFoldOneLoop_props {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap) {sa : ScopeAnalysis}
    (hr1 : 1 ≤ sa.ref) (hrLt : sa.ref < spec.loops.size)
    (hFindSa : ap.findScope? sa.ref = some sa)
    {parRaw parCur : List (Var × BoxExpr)}
    {ancOMV : List (LoopRef × Var)}
    {prevSfiAt : LoopRef → Option ScopeFoldInfo}
    {prevRawAt : LoopRef → Var → Option BoxExpr}
    {prevOmvsAt : LoopRef → List (LoopRef × Var)}
    {bufFolds0 : List BufferFoldInfo} {nextVarId0 : Nat}
    {sfi : ScopeFoldInfo} {bufFoldsFinal : List BufferFoldInfo} {nextVarIdFinal : Nat}
    (hNxt0Ge : ap.nextVarId ≤ nextVarId0)
    (hAncRange : ∀ p ∈ ancOMV, ap.nextVarId ≤ p.2.id ∧ p.2.id < nextVarId0)
    (hAncLtR : ∀ p ∈ ancOMV, p.1 < sa.ref)
    (hAncAnc : ∀ p ∈ ancOMV, spec.loops.Ancestor p.1 (spec.loops.parentOf sa.ref))
    (hParComplete : ∀ b ∈ spec.buffers,
      ∃ pRaw pCur, getBoxAssoc parRaw b.sym = some pRaw ∧ getBoxAssoc parCur b.sym = some pCur ∧
        pRaw.length = b.dims.length ∧ pCur.length = b.dims.length ∧
        BoxSafe (OkVarWithOMV ap (spec.loops.parentOf sa.ref) ancOMV) pRaw ∧
        BoxSafe (OkVarWithOMV ap (spec.loops.parentOf sa.ref) ancOMV) pCur ∧
        (b.sym ∉ spec.inputs → isBoundedBox pRaw = true ∧ isBoundedBox pCur = true ∧
          ∀ fnEnv env, BoxEvalCovers fnEnv env pCur pRaw))
    (hParNoSlideEq : ∀ b ∈ spec.buffers,
      (∀ bf si, findBufFoldList? bufFolds0 b.sym = some bf → bf.slideInfo? = some si →
        ¬ spec.loops.Ancestor si.loopRef (spec.loops.parentOf sa.ref)) →
      getBoxAssoc parCur b.sym = getBoxAssoc parRaw b.sym)
    (hPrevBufs : PrevBufFoldsInv ap (sa.ref - 1) prevSfiAt prevRawAt prevOmvsAt bufFolds0)
    (hRun : slideAndFoldOneLoop ap sa parRaw parCur ancOMV bufFolds0 nextVarId0 =
      .ok (sfi, bufFoldsFinal, nextVarIdFinal)) :
    let r := sa.ref
    let par := spec.loops.parentOf r
    let curOMV := match sfi.origMinVar? with | some mv => (r, mv) :: ancOMV | none => ancOMV
    let sfiAt' : LoopRef → Option ScopeFoldInfo := fun k => if k == r then some sfi else prevSfiAt k
    let rawAt' : LoopRef → Var → Option BoxExpr := fun k v => if k == r then getBoxAssoc sfi.rawBounds v else prevRawAt k v
    let omvsAt' : LoopRef → List (LoopRef × Var) := fun k => if k == r then curOMV else if k == par then ancOMV else prevOmvsAt k
    sfi.ref = r ∧
    nextVarId0 ≤ nextVarIdFinal ∧
    (∀ mv, sfi.origMinVar? = some mv → nextVarId0 ≤ mv.id ∧ mv.id < nextVarIdFinal) ∧
    -- `origLoopBounds` & `loopBounds` properties
    IntervalSafe (OkVarWithOMV ap par ancOMV) sfi.origLoopBounds ∧
    isBoundedInterval sfi.origLoopBounds = true ∧
    IntervalSafe (OkVarWithOMV ap par ancOMV) sfi.loopBounds ∧
    isBoundedInterval sfi.loopBounds = true ∧
    (∀ fnEnv env oLo oHi,
      evalPureInterval fnEnv env sfi.origLoopBounds = .ok (some oLo, some oHi) →
      ∃ lLo, evalPureInterval fnEnv env sfi.loopBounds = .ok (some lLo, some oHi) ∧ lLo ≤ oLo) ∧
    (∀ fnEnv env lLo lHi,
      evalPureInterval fnEnv env sfi.loopBounds = .ok (some lLo, some lHi) →
      ∃ oLo, evalPureInterval fnEnv env sfi.origLoopBounds = .ok (some oLo, some lHi) ∧ lLo ≤ oLo) ∧
    (∀ buf dim, (buf, dim) ∈ ap.resolved.loopCrops r →
      ∀ pCur piv, getBoxAssoc parCur buf = some pCur → pCur[dim]? = some piv →
        ∀ fnEnv env lbLo lbHi,
          evalPureInterval fnEnv env sfi.loopBounds = .ok (some lbLo, some lbHi) →
          ∃ pLo pHi, evalPureInterval fnEnv env piv = .ok (some pLo, some pHi) ∧
            OptIntervalSubset (some pLo, some pHi) (some lbLo, some lbHi)) ∧
    -- `rawBounds` & `curBounds` completeness and relation to parent
    (∀ b ∈ spec.buffers,
      ∃ rawB curB, getBoxAssoc sfi.rawBounds b.sym = some rawB ∧ getBoxAssoc sfi.curBounds b.sym = some curB ∧
        rawB.length = b.dims.length ∧ curB.length = b.dims.length ∧
        BoxSafe (OkVarWithOMV ap r curOMV) rawB ∧ BoxSafe (OkVarWithOMV ap r curOMV) curB ∧
        (b.sym ∉ spec.inputs → isBoundedBox rawB = true ∧ isBoundedBox curB = true)) ∧
    (∀ b ∈ spec.buffers, ∀ pRaw pCur rawB curB,
      getBoxAssoc parRaw b.sym = some pRaw → getBoxAssoc parCur b.sym = some pCur →
      getBoxAssoc sfi.rawBounds b.sym = some rawB → getBoxAssoc sfi.curBounds b.sym = some curB →
      (b.sym ∉ spec.inputs → ∀ fnEnv env,
        BoxEvalCovers fnEnv env rawB pRaw ∧
        BoxEvalCovers fnEnv env curB rawB ∧
        BoxEvalCovers fnEnv env curB pCur) ∧
      (∀ dim, (b.sym, dim) ∈ ap.resolved.loopCrops r →
        ∃ pRawIv pCurIv, pRaw[dim]? = some pRawIv ∧ pCur[dim]? = some pCurIv ∧
          let tile : IntervalExpr :=
            ⟨some (.var sa.loopVar), some (.sub (.add (.var sa.loopVar) sa.step) (.const 1))⟩
          rawB = pRaw.set dim (IntervalExpr.intersect pRawIv tile) ∧
          curB = pCur.set dim (IntervalExpr.intersect pCurIv tile)) ∧
      ((∀ dim, (b.sym, dim) ∉ ap.resolved.loopCrops r) →
        ((b.sym ∈ spec.outputs ∨
          ∀ f, spec.findProducer? b.sym = some f → ¬ spec.loops.Ancestor r (ap.resolved.computeAt f.id)) →
          rawB = pRaw ∧ curB = pCur) ∧
        (b.sym ∉ spec.outputs → b.constant.isNone = true →
          (∀ g ∈ spec.funcs, ∀ inp ∈ g.inputs, inp.buffer ≠ b.sym) →
          (rawB = pRaw ∨ rawB = List.replicate b.dims.length emptyIntervalExpr) ∧
          (curB = pCur ∨ curB = List.replicate b.dims.length emptyIntervalExpr ∨
            curB = boxIntersect (List.replicate b.dims.length emptyIntervalExpr) pCur))) ∧
      (b.sym ∉ spec.inputs → b.sym ∉ spec.outputs → b.constant.isNone = true →
        (∀ dim, (b.sym, dim) ∉ ap.resolved.loopCrops r) →
        ∀ f, spec.findProducer? b.sym = some f → spec.loops.Ancestor r (ap.resolved.computeAt f.id) →
          ∀ sg ∈ ap.sanFuncs, sg.orig.id ∈ ap.resolved.loopFuncs r →
            ∀ outBoxes, sg.orig.outputs.mapM (fun o => getBoxAssoc sfi.curBounds o.buffer) = some outBoxes →
              (∀ sinp ∈ sg.inputs, sinp.orig.buffer = b.sym →
                let rawIn := computeInputBounds sg.toFunc sinp.toFuncInput outBoxes
                rawIn.length = b.dims.length ∧ isBoundedBox rawIn = true ∧
                ∀ fnEnv env, BoxCoversSubAndPar fnEnv env rawIn pRaw rawB) ∧
              (∀ copyOp o ob padInp,
                sg.orig.kind = .copy copyOp true → sg.orig.outputs = [o] → outBoxes = [ob] →
                sg.inputs[1]? = some padInp → padInp.orig.buffer = b.sym →
                ∀ fnEnv env, BoxCoversSubAndPar fnEnv env (ob.take b.dims.length) pRaw rawB)) ∧
      ((∀ bf si, findBufFoldList? bufFoldsFinal b.sym = some bf → bf.slideInfo? = some si →
          ¬ spec.loops.Ancestor si.loopRef r) → curB = rawB) ∧
      (b.sym ∉ spec.inputs →
        ∀ bf si, findBufFoldList? bufFolds0 b.sym = some bf → bf.slideInfo? = some si →
          spec.loops.Ancestor si.loopRef r →
          ∀ fnEnv env eRaw eParCur eCur,
            evalPureBox fnEnv env rawB = .ok eRaw →
            evalPureBox fnEnv env pCur = .ok eParCur →
            evalPureBox fnEnv env curB = .ok eCur →
            ∀ c : Coord, MathBuf.CoordInOptBox eCur c ↔
              MathBuf.CoordInOptBox eRaw c ∧ MathBuf.CoordInOptBox eParCur c)) ∧
    -- `bufFoldsFinal` monotonicity on `slideInfo?` and updated `PrevBufFoldsInv`
    (∀ v bf0 si, findBufFoldList? bufFolds0 v = some bf0 → bf0.slideInfo? = some si →
      ∃ bf1, findBufFoldList? bufFoldsFinal v = some bf1 ∧ bf1.slideInfo? = some si) ∧
    (∀ v bf1 si, findBufFoldList? bufFoldsFinal v = some bf1 → bf1.slideInfo? = some si →
      (∃ bf0, findBufFoldList? bufFolds0 v = some bf0 ∧ bf0.slideInfo? = some si) ∨ si.loopRef = r) ∧
    ((∀ k, k < r → k = par → prevOmvsAt k = ancOMV) →
      PrevBufFoldsInv ap r sfiAt' rawAt' omvsAt' bufFoldsFinal) := by
  have hspec := ha.spec_eq; have hv := ha.resolved_valid; subst hspec
  have hsfr := analyzedValid_sanFuncsReady ha
  obtain ⟨sa', _, hFindSa', _, hSaRef, hLvEq, hStepSafe, _, _, _, _⟩ := ha.scopes_complete sa.ref hr1 hrLt
  rw [hFindSa, Option.some.injEq] at hFindSa'; subst sa'
  have hrNe0 : sa.ref ≠ 0 := Nat.ne_of_gt hr1
  have hParAnc : ap.spec.loops.Ancestor (ap.spec.loops.parentOf sa.ref) sa.ref :=
    LoopNest.Ancestor.step hrNe0 (LoopNest.Ancestor.refl _)
  have hParLt : ap.spec.loops.parentOf sa.ref < sa.ref :=
    LoopNest.parentOf_lt hv.tree_wf hrNe0 hrLt
  have hRootAnc : ap.spec.loops.Ancestor 0 sa.ref := LoopNest.root_ancestor hv.tree_wf hrLt
  obtain ⟨hCropsNe, hCropsNodup, hCropsValid⟩ := hv.loopCrops_valid sa.ref hr1 hrLt
  have hLFEq : ap.resolved.loopFuncs sa.ref =
      ap.resolved.order.filter (fun fid => ap.spec.loops.isAncestor sa.ref (ap.resolved.computeAt fid)) :=
    hv.loopFuncs_eq sa.ref hrLt
  have hLFNodup : (ap.resolved.loopFuncs sa.ref).Nodup := by rw [hLFEq]; exact hv.order_nodup.filter _
  set r := sa.ref
  set par := ap.spec.loops.parentOf r
  set tile : IntervalExpr := ⟨some (.var sa.loopVar), some (.sub (.add (.var sa.loopVar) sa.step) (.const 1))⟩
  have hTileBnd : isBoundedInterval tile = true := rfl
  have hLvOk0 : OkVarAtScope ap.spec ap.resolved ap.sanitizer r sa.loopVar :=
    hLvEq ▸ okVarAtScope_loopVar hv ha.san_wf ha.san_init hr1 hrLt
  have hStepR : ExprSafe (OkVarAtScope ap.spec ap.resolved ap.sanitizer r) sa.step :=
    exprSafe_mono (fun _ => okVarAtScope_mono hRootAnc) hStepSafe
  have hTileSafe0 : IntervalSafe (OkVarWithOMV ap r ancOMV) tile := by
    refine ⟨fun e he => ?_, fun e he => ?_⟩
    · simp only [tile, Option.some.injEq] at he; subst he
      exact ⟨rfl, rfl, fun v hvm => by simp [exprMentionsVar] at hvm; subst hvm; exact Or.inl hLvOk0⟩
    · simp only [tile, Option.some.injEq] at he; subst he
      refine ⟨by simp [Expr.sub, Expr.add, isPureExpr, hStepR.1],
              by simp [Expr.sub, Expr.add, exprHasNoBufField, hStepR.2.1], fun v hvm => ?_⟩
      simp only [Expr.sub, Expr.add, exprMentionsVar, Bool.or_eq_true, beq_iff_eq, Bool.or_false] at hvm
      rcases hvm with rfl | hms
      · exact Or.inl hLvOk0
      · exact Or.inl (hStepR.2.2 v hms)
  -- Helper: `crops.any (fun p => p.1 == v) = true ↔ ∃ d, (v, d) ∈ crops`
  have hAnyTiled : ∀ v, (ap.resolved.loopCrops r).any (fun p => p.1 == v) = true ↔
      ∃ d, (v, d) ∈ ap.resolved.loopCrops r := fun v => by
    rw [List.any_eq_true]
    exact ⟨fun ⟨⟨w, d⟩, hm, heq⟩ => ⟨d, beq_iff_eq.mp heq ▸ hm⟩,
           fun ⟨d, hm⟩ => ⟨(v, d), hm, beq_self_eq_true v⟩⟩
  -- Unpack `slideAndFoldOneLoop`
  unfold slideAndFoldOneLoop at hRun
  simp only [bind, Except.bind] at hRun
  split at hRun; · cases hRun
  rename_i lBounds? hFoldLB
  cases lBounds? with
  | none => cases hRun
  | some origLB =>
    dsimp only at hRun
    split at hRun; · cases hRun
    rename_i rawMap0 hRaw0
    split at hRun; · cases hRun
    rename_i curMap0 hCur0
    set st0 : LoopFoldState :=
      { rawMap := rawMap0, curMap := curMap0, reqInL := [], bufFolds := bufFolds0,
        curShift := 0, origMinVar? := none, nextVarId := nextVarId0,
        dataParallel := true, deferredFolds := [] }
    split at hRun; · cases hRun
    rename_i st1 hFoldLF
    simp only [Except.ok.injEq, Prod.mk.injEq] at hRun
    obtain ⟨rfl, rfl, rfl⟩ := hRun
    -- 1. Certify `origLB` from `hFoldLB`
    let PLB (done : List (Var × Nat)) (acc? : Option IntervalExpr) : Prop :=
      (done = [] → acc? = none) ∧
      (done ≠ [] → ∃ acc, acc? = some acc ∧
        IntervalSafe (OkVarWithOMV ap par ancOMV) acc ∧
        isBoundedInterval acc = true ∧
        ∀ buf dim, (buf, dim) ∈ done →
          ∀ pCur piv, getBoxAssoc parCur buf = some pCur → pCur[dim]? = some piv →
            ∀ fnEnv env lbLo lbHi,
              evalPureInterval fnEnv env acc = .ok (some lbLo, some lbHi) →
              ∃ pLo pHi, evalPureInterval fnEnv env piv = .ok (some pLo, some pHi) ∧
                OptIntervalSubset (some pLo, some pHi) (some lbLo, some lbHi))
    have hLBInv : PLB (ap.resolved.loopCrops r) (some origLB) := by
      refine foldlM_except_inv (P := PLB) (ap.resolved.loopCrops r) none (some origLB) ?_ ?_ hFoldLB
      · exact ⟨fun _ => rfl, fun h => absurd rfl h⟩
      · intro done p rem acc? acc?' hSplit ⟨hNil, hNe⟩ hStep
        rcases p with ⟨buf, dim⟩
        have hpMem : (buf, dim) ∈ ap.resolved.loopCrops r := by rw [hSplit]; simp
        obtain ⟨_, b, _, hfb, _, _, _, _⟩ := hCropsValid buf dim hpMem
        have hbMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
        dsimp only at hStep
        cases hpb : getBoxAssoc parCur buf with | none => simp [hpb] at hStep | some pb =>
        simp only [hpb] at hStep
        cases hpiv : pb[dim]? with | none => simp [hpiv] at hStep | some piv =>
        simp only [hpiv] at hStep
        by_cases hBad : isBoundedInterval piv = false
        · simp [hBad] at hStep
        · have hPivBnd : isBoundedInterval piv = true := by
            cases h0 : isBoundedInterval piv with | true => rfl | false => exact absurd h0 hBad
          simp only [hPivBnd, Bool.not_true, Bool.false_eq_true, ↓reduceIte, Except.ok.injEq] at hStep; subst hStep
          obtain ⟨_, pb', _, hpb', _, _, _, hPbSafe, _⟩ := hParComplete b hbMem.1
          have hpbB : getBoxAssoc parCur b.sym = some pb := hbMem.2 ▸ hpb
          rw [hpbB, Option.some.injEq] at hpb'; subst hpb'
          have hPivSafe : IntervalSafe (OkVarWithOMV ap par ancOMV) piv :=
            hPbSafe piv (List.mem_of_getElem? hpiv)
          refine ⟨fun h => by simp at h, fun _ => ?_⟩
          cases hAcc : acc? with
          | none =>
            have hDoneNil : done = [] := by
              by_contra hne; obtain ⟨a, ha, _⟩ := hNe hne; rw [hAcc] at ha; simp at ha
            subst hDoneNil
            refine ⟨piv, rfl, hPivSafe, hPivBnd, fun buf' dim' hmem pCur' piv' hpb2 hpiv2 fnEnv env lbLo lbHi hEv => ?_⟩
            simp only [List.nil_append, List.mem_singleton, Prod.mk.injEq] at hmem
            rcases hmem with ⟨rfl, rfl⟩
            rw [hpb, Option.some.injEq] at hpb2; subst hpb2
            rw [hpiv, Option.some.injEq] at hpiv2; subst hpiv2
            exact ⟨lbLo, lbHi, hEv, optIntervalSubset_refl _⟩
          | some acc =>
            have hDoneNe : done ≠ [] := by intro h; rw [hNil h] at hAcc; simp at hAcc
            obtain ⟨acc0, hAcc0, hAccSafe, hAccBnd, hAccCov⟩ := hNe hDoneNe
            rw [hAcc, Option.some.injEq] at hAcc0; subst hAcc0
            refine ⟨emptyAwareIntervalUnion acc piv, rfl,
              intervalSafe_emptyAwareIntervalUnion hAccSafe hPivSafe,
              isBoundedInterval_emptyAwareIntervalUnion hAccBnd hPivBnd, ?_⟩
            intro buf' dim' hmem pCur' piv' hpb2 hpiv2 fnEnv env lbLo lbHi hEv
            have hAccSafeT : IntervalSafe (fun _ => True) acc :=
              ⟨fun e he => exprSafe_mono (fun _ _ => trivial) (hAccSafe.1 e he),
               fun e he => exprSafe_mono (fun _ _ => trivial) (hAccSafe.2 e he)⟩
            have hPivSafeT : IntervalSafe (fun _ => True) piv :=
              ⟨fun e he => exprSafe_mono (fun _ _ => trivial) (hPivSafe.1 e he),
               fun e he => exprSafe_mono (fun _ _ => trivial) (hPivSafe.2 e he)⟩
            obtain ⟨loA, hiA, loB, hiB, hEvA, hEvB, hEqU⟩ :=
              evalPureInterval_emptyAwareIntervalUnion_inv hAccBnd hPivBnd hAccSafeT hPivSafeT hEv
            have hSubA : OptIntervalSubset (some loA, some hiA) (some lbLo, some lbHi) := by
              rw [hEqU]; unfold optIntervalEmptyAwareUnion
              by_cases h1 : hiA < loA
              · exact Or.inl ⟨loA, hiA, rfl, rfl, h1⟩
              · simp only [h1, ↓reduceIte]
                by_cases h2 : hiB < loB
                · simp only [h2, ↓reduceIte]; exact optIntervalSubset_refl _
                · simp only [h2, ↓reduceIte]; exact Or.inr ⟨by simp, by simp⟩
            have hSubB : OptIntervalSubset (some loB, some hiB) (some lbLo, some lbHi) := by
              rw [hEqU]; unfold optIntervalEmptyAwareUnion
              by_cases h1 : hiA < loA
              · simp only [h1, ↓reduceIte]; exact optIntervalSubset_refl _
              · simp only [h1, ↓reduceIte]
                by_cases h2 : hiB < loB
                · exact Or.inl ⟨loB, hiB, rfl, rfl, h2⟩
                · simp only [h2, ↓reduceIte]; exact Or.inr ⟨by simp, by simp⟩
            rcases List.mem_append.mp hmem with hInD | hEqP
            · obtain ⟨pLo, pHi, hEvP, hSubP⟩ := hAccCov buf' dim' hInD pCur' piv' hpb2 hpiv2 fnEnv env loA hiA hEvA
              exact ⟨pLo, pHi, hEvP, optIntervalSubset_trans hSubP hSubA⟩
            · simp only [List.mem_singleton, Prod.mk.injEq] at hEqP
              rcases hEqP with ⟨rfl, rfl⟩
              rw [hpb, Option.some.injEq] at hpb2; subst hpb2
              rw [hpiv, Option.some.injEq] at hpiv2; subst hpiv2
              exact ⟨loB, hiB, hEvB, hSubB⟩
    obtain ⟨origLB', hOrigEq, hOrigSafe, hOrigBnd, hOrigCov⟩ := hLBInv.2 hCropsNe
    simp only [Option.some.injEq] at hOrigEq; subst origLB'
    -- 2. Certify `initCrop` on any parent map `base`
    have hInitCrop : ∀ (base out : List (Var × BoxExpr)),
        (∀ b ∈ ap.spec.buffers, ∃ box, getBoxAssoc base b.sym = some box ∧
          box.length = b.dims.length ∧ BoxSafe (OkVarWithOMV ap par ancOMV) box ∧
          (b.sym ∉ ap.spec.inputs → isBoundedBox box = true)) →
        (ap.resolved.loopCrops r).foldlM (m := Except BuildError) (fun cb x =>
          match getBoxAssoc cb x.1 with
          | some b =>
            match b[x.2]? with
            | some iv => Except.ok (setBoxAssoc cb x.1 (b.set x.2 (IntervalExpr.intersect iv tile)))
            | none => Except.error (.invalidSchedule (toString "tiled dim " ++ x.2.repr ++ toString " out of range for buffer " ++ x.1.id.repr))
          | none => Except.error (.invalidGraph (toString "missing parent bounds for tiled buffer " ++ x.1.id.repr))) base = .ok out →
        (∀ b ∈ ap.spec.buffers, ∃ box, getBoxAssoc out b.sym = some box ∧
          box.length = b.dims.length ∧ BoxSafe (OkVarWithOMV ap r ancOMV) box ∧
          (b.sym ∉ ap.spec.inputs → isBoundedBox box = true)) ∧
        (∀ v, (∀ dim, (v, dim) ∉ ap.resolved.loopCrops r) → getBoxAssoc out v = getBoxAssoc base v) ∧
        (∀ buf dim, (buf, dim) ∈ ap.resolved.loopCrops r →
          ∃ parBox piv, getBoxAssoc base buf = some parBox ∧ parBox[dim]? = some piv ∧
            getBoxAssoc out buf = some (parBox.set dim (IntervalExpr.intersect piv tile))) := by
      intro base out hBaseC hIC
      let PCB (done : List (Var × Nat)) (cb : List (Var × BoxExpr)) : Prop :=
        (∀ b ∈ ap.spec.buffers, ∃ box, getBoxAssoc cb b.sym = some box ∧
          box.length = b.dims.length ∧ BoxSafe (OkVarWithOMV ap r ancOMV) box ∧
          (b.sym ∉ ap.spec.inputs → isBoundedBox box = true)) ∧
        (∀ v, (∀ dim, (v, dim) ∉ done) → getBoxAssoc cb v = getBoxAssoc base v) ∧
        (∀ buf dim, (buf, dim) ∈ done →
          ∃ parBox piv, getBoxAssoc base buf = some parBox ∧ parBox[dim]? = some piv ∧
            getBoxAssoc cb buf = some (parBox.set dim (IntervalExpr.intersect piv tile)))
      refine foldlM_except_inv (P := PCB) (ap.resolved.loopCrops r) base out ?_ ?_ hIC
      · refine ⟨fun b hb => ?_, fun _ _ => rfl, by simp⟩
        obtain ⟨box, hbox, hlen, hsf, hbnd⟩ := hBaseC b hb
        exact ⟨box, hbox, hlen, fun iv hiv =>
          let ⟨a, c⟩ := hsf iv hiv
          ⟨fun e he => exprSafe_mono (fun _ => okVarWithOMV_mono hParAnc (fun _ h => h)) (a e he),
           fun e he => exprSafe_mono (fun _ => okVarWithOMV_mono hParAnc (fun _ h => h)) (c e he)⟩, hbnd⟩
      · intro done p rem cbA cbB hSplit ⟨hCompA, hPresA, hDoneA⟩ hStep
        rcases p with ⟨buf, dim⟩
        have hpMem : (buf, dim) ∈ ap.resolved.loopCrops r := by rw [hSplit]; simp
        have hBufNotDone : ∀ d', (buf, d') ∉ done := by
          intro d' hmem
          have hnd := hCropsNodup
          rw [hSplit, List.map_append, List.map_cons, List.nodup_append] at hnd
          exact hnd.2.2 buf (List.mem_map.mpr ⟨(buf, d'), hmem, rfl⟩) buf List.mem_cons_self rfl
        obtain ⟨fP, bP, hProdP, hfbP, _, _, _, _⟩ := hCropsValid buf dim hpMem
        have hbPMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbP
        have hNotInP : bP.sym ∉ ap.spec.inputs := fun hi => by
          obtain ⟨hfP, oP, hoP, hoEq⟩ := (findProducer?_some_iff hv.all_out_bufs_nodup).mp hProdP
          obtain ⟨_, _, _, hNoP⟩ := hv.inputs_valid bP.sym hi
          exact hNoP fP hfP oP hoP (hoEq.trans hbPMem.2.symm)
        cases hpb : getBoxAssoc cbA buf with | none => simp [hpb] at hStep | some pb =>
        simp only [hpb] at hStep
        cases hpiv : pb[dim]? with | none => simp [hpiv] at hStep | some piv =>
        simp only [hpiv, Except.ok.injEq] at hStep; subst hStep
        have hPbEqPar : getBoxAssoc base buf = some pb := by rw [← hPresA buf hBufNotDone, hpb]
        obtain ⟨pb', hpb', hPbLen, hPbSafe, hPbBnd⟩ := hCompA bP hbPMem.1
        have hpbB : getBoxAssoc cbA bP.sym = some pb := hbPMem.2 ▸ hpb
        rw [hpbB, Option.some.injEq] at hpb'; subst hpb'
        have hPivSafe : IntervalSafe (OkVarWithOMV ap r ancOMV) piv := hPbSafe piv (List.mem_of_getElem? hpiv)
        have hPivBnd : isBoundedInterval piv = true := List.all_eq_true.mp (hPbBnd hNotInP) piv (List.mem_of_getElem? hpiv)
        have hSetSafe : BoxSafe (OkVarWithOMV ap r ancOMV) (pb.set dim (IntervalExpr.intersect piv tile)) := by
          intro iv hiv
          obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hiv
          by_cases hkd : k = dim
          · subst hkd; simp only [List.getElem_set_self] at hgk; subst iv
            exact intervalSafe_intersect hPivSafe hTileSafe0
          · have hlt : k < pb.length := by simp at hk; omega
            simp only [List.getElem_set_ne (Ne.symm hkd)] at hgk; subst iv
            exact hPbSafe pb[k] (List.getElem_mem hlt)
        have hSetBnd : isBoundedBox (pb.set dim (IntervalExpr.intersect piv tile)) = true := by
          unfold isBoundedBox; rw [List.all_eq_true]; intro iv hiv
          obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hiv
          by_cases hkd : k = dim
          · subst hkd; simp only [List.getElem_set_self] at hgk; subst iv
            exact isBoundedInterval_intersect hPivBnd hTileBnd
          · have hlt : k < pb.length := by simp at hk; omega
            simp only [List.getElem_set_ne (Ne.symm hkd)] at hgk; subst iv
            exact List.all_eq_true.mp (hPbBnd hNotInP) pb[k] (List.getElem_mem hlt)
        refine ⟨fun b hb => ?_, fun v hv' => ?_, fun buf' dim' hmem => ?_⟩
        · by_cases hbe : b.sym = buf
          · subst hbe
            have hbEq : b = bP := Option.some.inj
              (((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hb, rfl⟩).symm.trans hfbP)
            subst hbEq
            exact ⟨_, getBoxAssoc_set_self .., by simp [hPbLen], hSetSafe, fun _ => hSetBnd⟩
          · rw [getBoxAssoc_set_ne _ _ hbe]; exact hCompA b hb
        · have hne : v ≠ buf := fun heq => hv' dim (heq ▸ List.mem_append_right _ List.mem_cons_self)
          rw [getBoxAssoc_set_ne _ _ hne]
          exact hPresA v fun d' hm => hv' d' (List.mem_append_left _ hm)
        · rcases List.mem_append.mp hmem with hInD | hEqP
          · have hne : buf' ≠ buf := fun heq => hBufNotDone dim' (heq ▸ hInD)
            obtain ⟨parBox', piv', h1, h2, h3⟩ := hDoneA buf' dim' hInD
            exact ⟨parBox', piv', h1, h2, by rw [getBoxAssoc_set_ne _ _ hne, h3]⟩
          · simp only [List.mem_singleton, Prod.mk.injEq] at hEqP
            rcases hEqP with ⟨rfl, rfl⟩
            exact ⟨pb, piv, hPbEqPar, hpiv, getBoxAssoc_set_self ..⟩
    obtain ⟨hRaw0C, hRaw0Pres, hRaw0Tiled⟩ := hInitCrop parRaw rawMap0
      (fun b hb => let ⟨pR, _, h1, _, h3, _, h5, _, h7⟩ := hParComplete b hb; ⟨pR, h1, h3, h5, fun h => (h7 h).1⟩) hRaw0
    obtain ⟨hCur0C, hCur0Pres, hCur0Tiled⟩ := hInitCrop parCur curMap0
      (fun b hb => let ⟨_, pC, _, h2, _, h4, _, h6, h7⟩ := hParComplete b hb; ⟨pC, h2, h4, h6, fun h => (h7 h).2.1⟩) hCur0
    -- 3. Certify `hFoldLF` over `ap.resolved.loopFuncs r`!
    let finPred (done : List FuncId) (v : Var) : Prop :=
      ∃ fid' ∈ done, ∃ sf', ap.findSanFunc? fid' = some sf' ∧ ∃ o ∈ sf'.orig.outputs, o.buffer = v
    let PLF (done : List FuncId) (st : LoopFoldState) : Prop :=
      let curOMV := match st.origMinVar? with | some mv => (r, mv) :: ancOMV | none => ancOMV
      0 ≤ st.curShift ∧
      nextVarId0 ≤ st.nextVarId ∧
      (∀ mv, st.origMinVar? = some mv → nextVarId0 ≤ mv.id ∧ mv.id < st.nextVarId) ∧
      -- Completeness, safety, boundedness of `rawMap` and `curMap`
      (∀ b ∈ ap.spec.buffers, ∃ rawB curB,
        getBoxAssoc st.rawMap b.sym = some rawB ∧ getBoxAssoc st.curMap b.sym = some curB ∧
        rawB.length = b.dims.length ∧ curB.length = b.dims.length ∧
        BoxSafe (OkVarWithOMV ap r curOMV) rawB ∧ BoxSafe (OkVarWithOMV ap r curOMV) curB ∧
        (b.sym ∉ ap.spec.inputs → isBoundedBox rawB = true ∧ isBoundedBox curB = true)) ∧
      -- Exactness on tiled buffers, outputs, and untouched buffers
      (∀ v, (v ∈ ap.spec.outputs ∨ (∃ d, (v, d) ∈ ap.resolved.loopCrops r) ∨ ¬ finPred done v) →
        getBoxAssoc st.rawMap v = getBoxAssoc rawMap0 v) ∧
      (∀ v, (v ∈ ap.spec.outputs ∨ (∃ d, (v, d) ∈ ap.resolved.loopCrops r) ∨ ¬ finPred done v) →
        getBoxAssoc st.curMap v = getBoxAssoc curMap0 v) ∧
      -- Monotone nesting: `curB ⊆ rawB ⊆ parRaw` and `curB ⊆ parCur`
      (∀ b ∈ ap.spec.buffers, b.sym ∉ ap.spec.inputs → ∀ pRaw pCur rawB curB,
        getBoxAssoc parRaw b.sym = some pRaw → getBoxAssoc parCur b.sym = some pCur →
        getBoxAssoc st.rawMap b.sym = some rawB → getBoxAssoc st.curMap b.sym = some curB →
        ∀ fnEnv env, BoxEvalCovers fnEnv env rawB pRaw ∧ BoxEvalCovers fnEnv env curB rawB ∧
          BoxEvalCovers fnEnv env curB pCur) ∧
      -- Non-slid exactness
      (∀ b ∈ ap.spec.buffers,
        (∀ bf si, findBufFoldList? st.bufFolds b.sym = some bf → bf.slideInfo? = some si →
          ¬ ap.spec.loops.Ancestor si.loopRef r) →
        getBoxAssoc st.curMap b.sym = getBoxAssoc st.rawMap b.sym) ∧
      -- Strict descendant of slid loop: exact intersection
      (∀ b ∈ ap.spec.buffers, b.sym ∉ ap.spec.inputs →
        ∀ bf si, findBufFoldList? bufFolds0 b.sym = some bf → bf.slideInfo? = some si →
          ap.spec.loops.Ancestor si.loopRef r →
          ∀ pCur rawB curB, getBoxAssoc parCur b.sym = some pCur →
            getBoxAssoc st.rawMap b.sym = some rawB → getBoxAssoc st.curMap b.sym = some curB →
            ∀ fnEnv env eRaw eParCur eCur,
              evalPureBox fnEnv env rawB = .ok eRaw → evalPureBox fnEnv env pCur = .ok eParCur →
              evalPureBox fnEnv env curB = .ok eCur →
              ∀ c : Coord, MathBuf.CoordInOptBox eCur c ↔
                MathBuf.CoordInOptBox eRaw c ∧ MathBuf.CoordInOptBox eParCur c) ∧
      -- `reqInL` safety and consumer coverage
      (∀ b ∈ ap.spec.buffers, ∀ box, getBoxAssoc st.reqInL b.sym = some box →
        b.sym ∉ ap.spec.inputs ∧ b.constant.isNone = true ∧
        (∃ g ∈ ap.spec.funcs, ∃ inp ∈ g.inputs, inp.buffer = b.sym) ∧
        box.length = b.dims.length ∧ BoxSafe (OkVarWithOMV ap r curOMV) box ∧ isBoundedBox box = true) ∧
      (∀ fid' ∈ done, ∀ sg, ap.findSanFunc? fid' = some sg →
        ∀ outBoxes, sg.orig.outputs.mapM (fun o => getBoxAssoc st.curMap o.buffer) = some outBoxes →
          (∀ sinp ∈ sg.inputs, ∀ inBuf, ap.spec.findBuffer? sinp.orig.buffer = some inBuf →
            inBuf.sym ∉ ap.spec.inputs → inBuf.constant.isNone = true →
            let rawIn := computeInputBounds sg.toFunc sinp.toFuncInput outBoxes
            rawIn.length = inBuf.dims.length ∧ isBoundedBox rawIn = true ∧
            ∃ rqBox, getBoxAssoc st.reqInL inBuf.sym = some rqBox ∧
              ∀ fnEnv env, BoxStripSub fnEnv env rawIn rqBox) ∧
          (∀ copyOp o ob padInp padBuf,
            sg.orig.kind = .copy copyOp true → sg.orig.outputs = [o] → outBoxes = [ob] →
            sg.inputs[1]? = some padInp → ap.spec.findBuffer? padInp.orig.buffer = some padBuf →
            padBuf.sym ∉ ap.spec.inputs → padBuf.constant.isNone = true →
            ∃ rqPad, getBoxAssoc st.reqInL padBuf.sym = some rqPad ∧
              ∀ fnEnv env, BoxStripSub fnEnv env (ob.take padBuf.dims.length) rqPad)) ∧
      -- Finalized untiled internal outputs cover their consumers in `done`
      (∀ fid' ∈ done, ∀ sf', ap.findSanFunc? fid' = some sf' →
        ∀ o ∈ sf'.orig.outputs, o.buffer ∉ ap.spec.outputs →
          (∀ dim, (o.buffer, dim) ∉ ap.resolved.loopCrops r) →
          ∀ b pRaw rawB, ap.spec.findBuffer? o.buffer = some b →
            getBoxAssoc parRaw o.buffer = some pRaw → getBoxAssoc st.rawMap o.buffer = some rawB →
            ∀ fidG ∈ done, ∀ sg, ap.findSanFunc? fidG = some sg →
              ∀ outBoxes, sg.orig.outputs.mapM (fun o' => getBoxAssoc st.curMap o'.buffer) = some outBoxes →
                (∀ sinp ∈ sg.inputs, sinp.orig.buffer = b.sym →
                  let rawIn := computeInputBounds sg.toFunc sinp.toFuncInput outBoxes
                  rawIn.length = b.dims.length ∧ isBoundedBox rawIn = true ∧
                  ∀ fnEnv env, BoxCoversSubAndPar fnEnv env rawIn pRaw rawB) ∧
                (∀ copyOp oG ob padInp,
                  sg.orig.kind = .copy copyOp true → sg.orig.outputs = [oG] → outBoxes = [ob] →
                  sg.inputs[1]? = some padInp → padInp.orig.buffer = b.sym →
                  ∀ fnEnv env, BoxCoversSubAndPar fnEnv env (ob.take b.dims.length) pRaw rawB)) ∧
      -- Untiled unconsumed internal buffer shape
      (∀ b ∈ ap.spec.buffers, b.sym ∉ ap.spec.outputs → b.constant.isNone = true →
        (∀ dim, (b.sym, dim) ∉ ap.resolved.loopCrops r) →
        (∀ g ∈ ap.spec.funcs, ∀ inp ∈ g.inputs, inp.buffer ≠ b.sym) →
        ∀ pRaw pCur rawB curB,
          getBoxAssoc parRaw b.sym = some pRaw → getBoxAssoc parCur b.sym = some pCur →
          getBoxAssoc st.rawMap b.sym = some rawB → getBoxAssoc st.curMap b.sym = some curB →
          (rawB = pRaw ∨ rawB = List.replicate b.dims.length emptyIntervalExpr) ∧
          (curB = pCur ∨ curB = List.replicate b.dims.length emptyIntervalExpr ∨
            curB = boxIntersect (List.replicate b.dims.length emptyIntervalExpr) pCur)) ∧
      -- `bufFolds` and `deferredFolds` invariants + `slideInfo?` monotonicity
      LoopBufFoldsInv ap sa origLB ancOMV prevSfiAt prevRawAt prevOmvsAt
        st.rawMap st.curMap st.curShift st.origMinVar? (finPred done) st.bufFolds ∧
      (∀ t ∈ st.deferredFolds, finPred done t.1 ∧
        DeferredFoldValid ap sa ancOMV st.origMinVar? st.rawMap t.1 t.2.1 t.2.2) ∧
      (∀ v bf0 si, findBufFoldList? bufFolds0 v = some bf0 → bf0.slideInfo? = some si →
        ∃ bf1, findBufFoldList? st.bufFolds v = some bf1 ∧ bf1.slideInfo? = some si) ∧
      (∀ v bf1 si, findBufFoldList? st.bufFolds v = some bf1 → bf1.slideInfo? = some si →
        (∃ bf0, findBufFoldList? bufFolds0 v = some bf0 ∧ bf0.slideInfo? = some si) ∨ si.loopRef = r)
    -- Helper: `unionBoxAssoc` preservation
    have hUnionPresL : ∀ (omv : Option Var) (rq : List (Var × BoxExpr)) (inBuf : BufferExpr) (addBox : BoxExpr),
        inBuf ∈ ap.spec.buffers → inBuf.sym ∉ ap.spec.inputs → inBuf.constant.isNone = true →
        (∃ g ∈ ap.spec.funcs, ∃ inp ∈ g.inputs, inp.buffer = inBuf.sym) →
        (∀ b ∈ ap.spec.buffers, ∀ box, getBoxAssoc rq b.sym = some box →
          b.sym ∉ ap.spec.inputs ∧ b.constant.isNone = true ∧
          (∃ g ∈ ap.spec.funcs, ∃ inp ∈ g.inputs, inp.buffer = b.sym) ∧
          box.length = b.dims.length ∧
          BoxSafe (OkVarWithOMV ap r (match omv with | some mv => (r, mv) :: ancOMV | none => ancOMV)) box ∧
          isBoundedBox box = true) →
        addBox.length = inBuf.dims.length →
        BoxSafe (OkVarWithOMV ap r (match omv with | some mv => (r, mv) :: ancOMV | none => ancOMV)) addBox →
        isBoundedBox addBox = true →
        (∀ b ∈ ap.spec.buffers, ∀ box, getBoxAssoc (unionBoxAssoc rq inBuf.sym addBox) b.sym = some box →
          b.sym ∉ ap.spec.inputs ∧ b.constant.isNone = true ∧
          (∃ g ∈ ap.spec.funcs, ∃ inp ∈ g.inputs, inp.buffer = b.sym) ∧
          box.length = b.dims.length ∧
          BoxSafe (OkVarWithOMV ap r (match omv with | some mv => (r, mv) :: ancOMV | none => ancOMV)) box ∧
          isBoundedBox box = true) ∧
        (∀ b ∈ ap.spec.buffers, ∀ prevBox, getBoxAssoc rq b.sym = some prevBox →
          ∃ newBox, getBoxAssoc (unionBoxAssoc rq inBuf.sym addBox) b.sym = some newBox ∧
            ∀ fnEnv env x, BoxStripSub fnEnv env x prevBox → BoxStripSub fnEnv env x newBox) ∧
        (∃ newBox, getBoxAssoc (unionBoxAssoc rq inBuf.sym addBox) inBuf.sym = some newBox ∧
          ∀ fnEnv env, BoxStripSub fnEnv env addBox newBox) := by
      intro omv rq inBuf addBox hInBufMem hni hnc hHasCons hSafeA hAddLen hAddSafe hAddBnd
      refine ⟨fun b hb box hbox => ?_, fun b hb prevBox hprev => ?_, ?_⟩
      · by_cases hbs : b.sym = inBuf.sym
        · have hbEq : b = inBuf := Option.some.inj
            (((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hb, hbs⟩).symm.trans
             ((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hInBufMem, rfl⟩))
          subst hbEq
          rw [getBoxAssoc_union_self] at hbox
          cases hprev : getBoxAssoc rq b.sym with
          | none => simp only [hprev, Option.some.injEq] at hbox; subst hbox; exact ⟨hni, hnc, hHasCons, hAddLen, hAddSafe, hAddBnd⟩
          | some prev =>
            simp only [hprev, Option.some.injEq] at hbox; subst hbox
            obtain ⟨_, _, _, hPLen, hPSafe, hPBnd⟩ := hSafeA b hb prev hprev
            exact ⟨hni, hnc, hHasCons, by rw [boxUnion_length, hPLen, hAddLen, max_self],
              boxUnion_safe hPSafe hAddSafe, isBoundedBox_boxUnion hPBnd hAddBnd⟩
        · rw [getBoxAssoc_union_ne _ _ hbs] at hbox; exact hSafeA b hb box hbox
      · by_cases hbs : b.sym = inBuf.sym
        · have hbEq : b = inBuf := Option.some.inj
            (((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hb, hbs⟩).symm.trans
             ((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hInBufMem, rfl⟩))
          subst hbEq
          obtain ⟨_, _, _, hPLen, hPSafe, hPBnd⟩ := hSafeA b hb prevBox hprev
          exact ⟨boxUnion prevBox addBox, by rw [getBoxAssoc_union_self, hprev],
            fun fnEnv env x hx => boxStripSub_boxUnion_left (hPLen.trans hAddLen.symm)
              hPBnd hAddBnd (boxSafe_true_of_okVar hPSafe) (boxSafe_true_of_okVar hAddSafe) hx⟩
        · exact ⟨prevBox, by rw [getBoxAssoc_union_ne _ _ hbs]; exact hprev,
            fun _ _ _ hx => hx⟩
      · rw [getBoxAssoc_union_self]
        cases hprev : getBoxAssoc rq inBuf.sym with
        | none => exact ⟨addBox, rfl, fun fnEnv env => boxStripSub_refl (boxSafe_true_of_okVar hAddSafe)⟩
        | some prev =>
          obtain ⟨_, _, _, hPLen, hPSafe, hPBnd⟩ := hSafeA inBuf hInBufMem prev hprev
          exact ⟨boxUnion prev addBox, rfl, fun fnEnv env =>
            boxStripSub_boxUnion_right (hPLen.trans hAddLen.symm)
              hPBnd hAddBnd (boxSafe_true_of_okVar hPSafe) (boxSafe_true_of_okVar hAddSafe)
              (boxStripSub_refl (boxSafe_true_of_okVar hAddSafe))⟩
    -- Verify base case `PLF [] st0`
    have hPLF0 : PLF [] st0 := by
      refine ⟨le_rfl, le_rfl, by simp [st0], ?_, fun _ _ => rfl, fun _ _ => rfl, ?_, ?_, ?_,
        by simp [st0, getBoxAssoc], by simp, by simp, ?_, ?_, by simp [st0],
        fun _ bf0 si hF hS => ⟨bf0, hF, hS⟩, fun _ bf1 si hF hS => Or.inl ⟨bf1, hF, hS⟩⟩
      · intro b hb
        obtain ⟨rB, hrB, hRL, hRS, hRB⟩ := hRaw0C b hb
        obtain ⟨cB, hcB, hCL, hCS, hCB⟩ := hCur0C b hb
        exact ⟨rB, cB, hrB, hcB, hRL, hCL, hRS, hCS, fun hni => ⟨hRB hni, hCB hni⟩⟩
      · intro b hb hni pRaw pCur rawB curB hpR hpC hR0 hC0 fnEnv env
        obtain ⟨pR', pC', hpR', hpC', hPRL, hPCL, hPRS, hPCS, hPND⟩ := hParComplete b hb
        rw [hpR, Option.some.injEq] at hpR'; subst pR'
        rw [hpC, Option.some.injEq] at hpC'; subst pC'
        obtain ⟨hPRB, hPCB, hParCov⟩ := hPND hni
        by_cases hTiled : ∃ d, (b.sym, d) ∈ ap.resolved.loopCrops r
        · obtain ⟨d, hd⟩ := hTiled
          obtain ⟨pR2, pRIv, hpR2, hGetR, hR0Eq⟩ := hRaw0Tiled b.sym d hd
          obtain ⟨pC2, pCIv, hpC2, hGetC, hC0Eq⟩ := hCur0Tiled b.sym d hd
          rw [hpR, Option.some.injEq] at hpR2; subst pR2
          rw [hpC, Option.some.injEq] at hpC2; subst pC2
          rw [hR0, Option.some.injEq] at hR0Eq; subst rawB
          rw [hC0, Option.some.injEq] at hC0Eq; subst curB
          have hPRIvB := List.all_eq_true.mp hPRB pRIv (List.mem_of_getElem? hGetR)
          have hPCIvB := List.all_eq_true.mp hPCB pCIv (List.mem_of_getElem? hGetC)
          have hPRIvS : IntervalSafe (fun _ => True) pRIv :=
            boxSafe_true_of_okVar hPRS pRIv (List.mem_of_getElem? hGetR)
          have hPCIvS : IntervalSafe (fun _ => True) pCIv :=
            boxSafe_true_of_okVar hPCS pCIv (List.mem_of_getElem? hGetC)
          have hTileS : IntervalSafe (fun _ => True) tile :=
            ⟨fun e he => exprSafe_mono (fun _ _ => trivial) (hTileSafe0.1 e he),
             fun e he => exprSafe_mono (fun _ _ => trivial) (hTileSafe0.2 e he)⟩
          exact ⟨boxEvalCovers_set_intersect hGetR hPRIvB hTileBnd hPRIvS hTileS,
            (boxEvalCovers_set_intersect_cur (hPRL.trans hPCL.symm) hGetR hGetC (hParCov fnEnv env)
              hPRIvB hPCIvB hTileBnd hPRIvS hPCIvS hTileS).2,
            boxEvalCovers_set_intersect hGetC hPCIvB hTileBnd hPCIvS hTileS⟩
        · have hNotT : ∀ d, (b.sym, d) ∉ ap.resolved.loopCrops r := fun d hd => hTiled ⟨d, hd⟩
          rw [hRaw0Pres b.sym hNotT, hpR, Option.some.injEq] at hR0; subst rawB
          rw [hCur0Pres b.sym hNotT, hpC, Option.some.injEq] at hC0; subst curB
          exact ⟨boxEvalCovers_refl fnEnv env pRaw, hParCov fnEnv env, boxEvalCovers_refl fnEnv env pCur⟩
      · intro b hb hNoSl
        have hParEq : getBoxAssoc parCur b.sym = getBoxAssoc parRaw b.sym :=
          hParNoSlideEq b hb fun bf si hF hS hAncP =>
            hNoSl bf si hF hS (LoopNest.Ancestor.trans hAncP hParAnc)
        by_cases hTiled : ∃ d, (b.sym, d) ∈ ap.resolved.loopCrops r
        · obtain ⟨d, hd⟩ := hTiled
          obtain ⟨pR, pRIv, hpR, hGetR, hR0Eq⟩ := hRaw0Tiled b.sym d hd
          obtain ⟨pC, pCIv, hpC, hGetC, hC0Eq⟩ := hCur0Tiled b.sym d hd
          rw [hParEq, hpR, Option.some.injEq] at hpC; subst pC
          rw [hGetR, Option.some.injEq] at hGetC; subst pCIv
          simp only [st0, hR0Eq, hC0Eq]
        · have hNotT : ∀ d, (b.sym, d) ∉ ap.resolved.loopCrops r := fun d hd => hTiled ⟨d, hd⟩
          simp only [st0, hRaw0Pres b.sym hNotT, hCur0Pres b.sym hNotT, hParEq]
      · intro b hb hni bf si hF hS hAncR pCur rawB curB hpC hR0 hC0 fnEnv env eRaw eParCur eCur hEvR hEvPC hEvC c
        obtain ⟨pRaw, pC', hpR, hpC', hPRL, hPCL, hPRS, hPCS, hPND⟩ := hParComplete b hb
        rw [hpC, Option.some.injEq] at hpC'; subst pC'
        obtain ⟨hPRB, hPCB, hParCov⟩ := hPND hni
        by_cases hTiled : ∃ d, (b.sym, d) ∈ ap.resolved.loopCrops r
        · obtain ⟨d, hd⟩ := hTiled
          obtain ⟨pR2, pRIv, hpR2, hGetR, hR0Eq⟩ := hRaw0Tiled b.sym d hd
          obtain ⟨pC2, pCIv, hpC2, hGetC, hC0Eq⟩ := hCur0Tiled b.sym d hd
          rw [hpR, Option.some.injEq] at hpR2; subst pR2
          rw [hpC, Option.some.injEq] at hpC2; subst pC2
          rw [hR0, Option.some.injEq] at hR0Eq; subst rawB
          rw [hC0, Option.some.injEq] at hC0Eq; subst curB
          have hPRIvB := List.all_eq_true.mp hPRB pRIv (List.mem_of_getElem? hGetR)
          have hPCIvB := List.all_eq_true.mp hPCB pCIv (List.mem_of_getElem? hGetC)
          have hPRIvS : IntervalSafe (fun _ => True) pRIv :=
            boxSafe_true_of_okVar hPRS pRIv (List.mem_of_getElem? hGetR)
          have hPCIvS : IntervalSafe (fun _ => True) pCIv :=
            boxSafe_true_of_okVar hPCS pCIv (List.mem_of_getElem? hGetC)
          have hTileS : IntervalSafe (fun _ => True) tile :=
            ⟨fun e he => exprSafe_mono (fun _ _ => trivial) (hTileSafe0.1 e he),
             fun e he => exprSafe_mono (fun _ _ => trivial) (hTileSafe0.2 e he)⟩
          exact (boxEvalCovers_set_intersect_cur (hPRL.trans hPCL.symm) hGetR hGetC (hParCov fnEnv env)
            hPRIvB hPCIvB hTileBnd hPRIvS hPCIvS hTileS).1 eRaw eParCur eCur hEvR hEvPC hEvC c
        · have hNotT : ∀ d, (b.sym, d) ∉ ap.resolved.loopCrops r := fun d hd => hTiled ⟨d, hd⟩
          rw [hRaw0Pres b.sym hNotT, hpR, Option.some.injEq] at hR0; subst rawB
          rw [hCur0Pres b.sym hNotT, hpC, Option.some.injEq] at hC0; subst curB
          rw [hEvPC, Except.ok.injEq] at hEvC; subst eCur
          exact ⟨fun hc => ⟨hParCov fnEnv env eParCur eRaw hEvPC hEvR c hc, hc⟩, fun h => h.2⟩
      · intro b _ _ _ hNotT _ pRaw pCur rawB curB hpR hpC hR0 hC0
        rw [hRaw0Pres b.sym hNotT, hpR, Option.some.injEq] at hR0; subst rawB
        rw [hCur0Pres b.sym hNotT, hpC, Option.some.injEq] at hC0; subst curB
        exact ⟨Or.inl rfl, Or.inl rfl⟩
      · refine ⟨hPrevBufs.1, fun b hb => ?_⟩
        obtain ⟨bf, hF, hS, hL, hE, hNP, hFolds, hSlide⟩ := hPrevBufs.2 b hb
        refine ⟨bf, hF, hS, hL, hE, hNP, fun d fi hFi => ?_, fun si hSi => ?_⟩
        · obtain ⟨h1, h2, hDF, hAncSi⟩ := hFolds d fi hFi
          have hLtR : fi.loopRef < r := by dsimp [LoopRef] at *; omega
          exact ⟨h1, Nat.le_of_lt hLtR, fun _ => hDF, fun hEq => by dsimp [LoopRef] at *; omega, hAncSi⟩
        · obtain ⟨h1, h2, hSV⟩ := hSlide si hSi
          have hLtR : si.loopRef < r := by dsimp [LoopRef] at *; omega
          exact ⟨h1, Nat.le_of_lt hLtR, fun _ => hSV, fun hEq => by dsimp [LoopRef] at *; omega⟩
    -- Run `foldlM_except_inv` over `ap.resolved.loopFuncs r`
    have hPLFFin : PLF (ap.resolved.loopFuncs r) st1 := by
      refine foldlM_except_inv (P := PLF) (ap.resolved.loopFuncs r) st0 st1 hPLF0 ?_ hFoldLF
      intro done fid rem stA stB hSplit hPA hStep
      obtain ⟨hShA, hNxtA, hOmvRngA, hCompA, hPresRawA, hPresCurA, hCovA, hNoSlA, hDescSlA,
              hRqSafeA, hRqCovA, hOutCovA, hUnconsA, hBufA, hDefA, hSlMonoA, hSlSrcA⟩ := hPA
      have hFidInLF : fid ∈ ap.resolved.loopFuncs r := by rw [hSplit]; simp
      have hFidNotInDone : fid ∉ done := by
        intro hm; have hnd := hLFNodup; rw [hSplit, List.nodup_append] at hnd
        exact hnd.2.2 fid hm fid List.mem_cons_self rfl
      -- Unpack `slideLoopFunc`
      unfold slideLoopFunc at hStep
      simp only [bind, Except.bind] at hStep
      cases hFindSf : ap.findSanFunc? fid with | none => simp [hFindSf] at hStep | some sf =>
      simp only [hFindSf] at hStep
      have hsfMem : sf ∈ ap.sanFuncs := List.mem_of_find?_eq_some hFindSf
      have hsfId : sf.orig.id = fid := beq_iff_eq.mp (List.find?_some (p := fun (s : SanitizedFunc) => s.orig.id == fid) hFindSf)
      have hfMem : sf.orig ∈ ap.spec.funcs := (ha.sanFuncs_props sf hsfMem).1
      have hOutNodup : (sf.orig.outputs.map (·.buffer)).Nodup := by
        have hnd := hv.all_out_bufs_nodup
        obtain ⟨pre, suf, hSplitF⟩ := List.append_of_mem hfMem
        rw [hSplitF, List.flatMap_append, List.flatMap_cons] at hnd
        exact (List.nodup_append.mp (List.nodup_append.mp hnd).2.1).1
      have hOutDisjDone : ∀ o ∈ sf.orig.outputs, ¬ finPred done o.buffer := by
        intro o ho ⟨fid', hfid', sf', hfsf', o', ho', heq⟩
        have hsf'Mem := List.mem_of_find?_eq_some hfsf'
        have hsf'Id : sf'.orig.id = fid' := beq_iff_eq.mp (List.find?_some (p := fun (s : SanitizedFunc) => s.orig.id == fid') hfsf')
        have hf'Eq : sf'.orig = sf.orig := Option.some.inj
          (((findProducer?_some_iff hv.all_out_bufs_nodup).mpr ⟨(ha.sanFuncs_props sf' hsf'Mem).1, o', ho', heq⟩).symm.trans
           ((findProducer?_some_iff hv.all_out_bufs_nodup).mpr ⟨hfMem, o, ho, rfl⟩))
        have : fid' = fid := by rw [← hsf'Id, hf'Eq, hsfId]
        exact hFidNotInDone (this ▸ hfid')
      have hInputNotDoneOrSelf : ∀ sinp ∈ sf.inputs, ¬ finPred (done ++ [fid]) sinp.orig.buffer := by
        intro sinp hsinp ⟨fid', hfid', sf', hfsf', o', ho', heq⟩
        have hsf'Mem := List.mem_of_find?_eq_some hfsf'
        have hsf'Id : sf'.orig.id = fid' := beq_iff_eq.mp (List.find?_some (p := fun (s : SanitizedFunc) => s.orig.id == fid') hfsf')
        have hf'Mem := (ha.sanFuncs_props sf' hsf'Mem).1
        have hOrigIn := (sanFunc_input_safe hsfr hsfMem hsinp).1
        have hProd : ap.spec.findProducer? sinp.orig.buffer = some sf'.orig :=
          (findProducer?_some_iff hv.all_out_bufs_nodup).mpr ⟨hf'Mem, o', ho', heq⟩
        obtain ⟨i2, i1, hi2, hi1, hlt⟩ := hv.order_dep sf'.orig hf'Mem sf.orig hfMem ⟨sinp.orig, hOrigIn, hProd⟩
        rw [hsfId] at hi2; rw [hsf'Id] at hi1
        have hFid'InLF : fid' ∈ ap.resolved.loopFuncs r := by
          rw [hSplit]; rcases List.mem_append.mp hfid' with hd | h1
          · exact List.mem_append_left _ hd
          · simp at h1; subst h1; exact List.mem_append_right _ List.mem_cons_self
        have hpa : ap.spec.loops.isAncestor r (ap.resolved.computeAt fid) = true := by
          rw [hLFEq, List.mem_filter] at hFidInLF; exact hFidInLF.2
        have hpb : ap.spec.loops.isAncestor r (ap.resolved.computeAt fid') = true := by
          rw [hLFEq, List.mem_filter] at hFid'InLF; exact hFid'InLF.2
        obtain ⟨j2, j1, hj2, hj1, hjlt⟩ := idxOf?_filter_lt
          (p := fun x => ap.spec.loops.isAncestor r (ap.resolved.computeAt x)) hv.order_nodup hi2 hi1 hlt hpa hpb
        rw [← hLFEq] at hj2 hj1
        have hj2Eq : j2 = done.length := by
          have hget : (ap.resolved.loopFuncs r)[done.length]? = some fid := by rw [hSplit]; simp
          have := idxOf?_eq_some_of_nodup hLFNodup hget
          rw [hj2] at this; exact Option.some.inj this
        have hj1Le : j1 ≤ done.length := by
          rcases List.mem_append.mp hfid' with hInD | hEqF
          · obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hInD
            have hget : (ap.resolved.loopFuncs r)[k]? = some fid' := by
              rw [hSplit, List.getElem?_append_left hk, List.getElem?_eq_getElem hk, hgk]
            have := idxOf?_eq_some_of_nodup hLFNodup hget
            rw [hj1] at this; have := Option.some.inj this; omega
          · simp only [List.mem_singleton] at hEqF; subst hEqF
            rw [hj2] at hj1; have := Option.some.inj hj1; omega
        omega
      -- Unpack Steps 1, 2, 3 of `slideLoopFunc`
      set curOMVA := match stA.origMinVar? with | some mv => (r, mv) :: ancOMV | none => ancOMV
      split at hStep; · cases hStep
      rename_i p1 hStep1
      rcases p1 with ⟨rawMap1, curMap1⟩
      dsimp only at hStep
      set st1Mid : LoopFoldState := { stA with rawMap := rawMap1, curMap := curMap1 }
      set stepTotalOk := isTotalArithExpr sa.step && exprAlwaysInt ap 0 [] sa.step
      set st2 := sf.orig.outputs.foldl
        (slideFuncOutputStep ap sa origLB.min (ap.resolved.loopCrops r) ancOMV sf.orig stepTotalOk) st1Mid
      split at hStep; · cases hStep
      rename_i outBoxes hOutB
      split at hStep; · cases hStep
      rename_i rq1 hRq1
      -- Certify Step 1 (`hStep1`)
      let P1 (doneO : List FuncOutput) (rm cm : List (Var × BoxExpr)) : Prop :=
        (∀ b ∈ ap.spec.buffers, ∃ rB cB, getBoxAssoc rm b.sym = some rB ∧ getBoxAssoc cm b.sym = some cB ∧
          rB.length = b.dims.length ∧ cB.length = b.dims.length ∧
          BoxSafe (OkVarWithOMV ap r curOMVA) rB ∧ BoxSafe (OkVarWithOMV ap r curOMVA) cB ∧
          (b.sym ∉ ap.spec.inputs → isBoundedBox rB = true ∧ isBoundedBox cB = true)) ∧
        (∀ v, (v ∈ ap.spec.outputs ∨ (∃ d, (v, d) ∈ ap.resolved.loopCrops r) ∨ ∀ o ∈ doneO, o.buffer ≠ v) →
          getBoxAssoc rm v = getBoxAssoc stA.rawMap v ∧ getBoxAssoc cm v = getBoxAssoc stA.curMap v) ∧
        (∀ b ∈ ap.spec.buffers, b.sym ∉ ap.spec.inputs → ∀ pRaw pCur rB cB,
          getBoxAssoc parRaw b.sym = some pRaw → getBoxAssoc parCur b.sym = some pCur →
          getBoxAssoc rm b.sym = some rB → getBoxAssoc cm b.sym = some cB →
          ∀ fnEnv env, BoxEvalCovers fnEnv env rB pRaw ∧ BoxEvalCovers fnEnv env cB rB ∧
            BoxEvalCovers fnEnv env cB pCur) ∧
        (∀ b ∈ ap.spec.buffers,
          (∀ bf si, findBufFoldList? stA.bufFolds b.sym = some bf → bf.slideInfo? = some si →
            ¬ ap.spec.loops.Ancestor si.loopRef r) →
          getBoxAssoc cm b.sym = getBoxAssoc rm b.sym) ∧
        (∀ b ∈ ap.spec.buffers, b.sym ∉ ap.spec.inputs →
          ∀ bf si, findBufFoldList? bufFolds0 b.sym = some bf → bf.slideInfo? = some si →
            ap.spec.loops.Ancestor si.loopRef r →
            ∀ pCur rB cB, getBoxAssoc parCur b.sym = some pCur →
              getBoxAssoc rm b.sym = some rB → getBoxAssoc cm b.sym = some cB →
              ∀ fnEnv env eRaw eParCur eCur,
                evalPureBox fnEnv env rB = .ok eRaw → evalPureBox fnEnv env pCur = .ok eParCur →
                evalPureBox fnEnv env cB = .ok eCur →
                ∀ c : Coord, MathBuf.CoordInOptBox eCur c ↔
                  MathBuf.CoordInOptBox eRaw c ∧ MathBuf.CoordInOptBox eParCur c) ∧
        (∀ o ∈ doneO, o.buffer ∉ ap.spec.outputs → (∀ d, (o.buffer, d) ∉ ap.resolved.loopCrops r) →
          ∀ b pRaw rB, ap.spec.findBuffer? o.buffer = some b →
            getBoxAssoc parRaw o.buffer = some pRaw → getBoxAssoc rm o.buffer = some rB →
            ∀ rqB sub, getBoxAssoc stA.reqInL o.buffer = some rqB →
              ∀ fnEnv env, BoxStripSub fnEnv env sub rqB →
                BoxCoversSubAndPar fnEnv env sub pRaw rB) ∧
        (∀ b ∈ ap.spec.buffers, b.sym ∉ ap.spec.outputs → b.constant.isNone = true →
          (∀ dim, (b.sym, dim) ∉ ap.resolved.loopCrops r) →
          (∀ g ∈ ap.spec.funcs, ∀ inp ∈ g.inputs, inp.buffer ≠ b.sym) →
          ∀ pRaw pCur rawB curB,
            getBoxAssoc parRaw b.sym = some pRaw → getBoxAssoc parCur b.sym = some pCur →
            getBoxAssoc rm b.sym = some rawB → getBoxAssoc cm b.sym = some curB →
            (rawB = pRaw ∨ rawB = List.replicate b.dims.length emptyIntervalExpr) ∧
            (curB = pCur ∨ curB = List.replicate b.dims.length emptyIntervalExpr ∨
              curB = boxIntersect (List.replicate b.dims.length emptyIntervalExpr) pCur)) ∧
        (∀ o ∈ doneO, o.buffer ∉ ap.spec.outputs → (∀ d, (o.buffer, d) ∉ ap.resolved.loopCrops r) →
          ∀ b, ap.spec.findBuffer? o.buffer = some b →
            (∀ g ∈ ap.spec.funcs, ∀ inp ∈ g.inputs, inp.buffer ≠ b.sym) →
            getBoxAssoc rm o.buffer = some (List.replicate b.dims.length emptyIntervalExpr))
      have hP1 : P1 sf.orig.outputs rawMap1 curMap1 := by
        refine foldlM_except_inv (P := fun doneO p => P1 doneO p.1 p.2)
          sf.orig.outputs (stA.rawMap, stA.curMap) (rawMap1, curMap1)
          ⟨hCompA, fun _ _ => ⟨rfl, rfl⟩, hCovA, hNoSlA, hDescSlA, by simp, hUnconsA, by simp⟩ ?_ hStep1
        intro doneO o remO ⟨rmA, cmA⟩ ⟨rmB, cmB⟩ hSplitO ⟨hC1, hP1Pres, hCov1, hNS1, hDS1, hReq1, hUnc1, hUncOut1⟩ hStO
        have hoMem : o ∈ sf.orig.outputs := by rw [hSplitO]; simp
        have hoNotDone : ∀ o' ∈ doneO, o'.buffer ≠ o.buffer := by
          intro o' ho' heq; have hnd := hOutNodup
          rw [hSplitO, List.map_append, List.map_cons, List.nodup_append] at hnd
          exact hnd.2.2 o'.buffer (List.mem_map.mpr ⟨o', ho', rfl⟩) o.buffer List.mem_cons_self heq
        by_cases hSkip : (decide (o.buffer ∈ ap.spec.outputs) || (ap.resolved.loopCrops r).any (fun p => p.1 == o.buffer)) = true
        · simp only [r, hSkip, ↓reduceIte, Except.ok.injEq, Prod.mk.injEq] at hStO
          rcases hStO with ⟨rfl, rfl⟩
          refine ⟨hC1, fun v hv' => hP1Pres v (by
              rcases hv' with h1 | h2 | h3
              · exact Or.inl h1
              · exact Or.inr (Or.inl h2)
              · exact Or.inr (Or.inr fun x hx => h3 x (List.mem_append_left _ hx))),
            hCov1, hNS1, hDS1, fun x hx hno hnt b pR rB hfb hpR hrm rqB sub hrq fnEnv env hSub => ?_,
            hUnc1, fun x hx hno hnt b hfb hUncons => ?_⟩
          · rcases List.mem_append.mp hx with hxd | hx1
            · exact hReq1 x hxd hno hnt b pR rB hfb hpR hrm rqB sub hrq fnEnv env hSub
            · simp only [List.mem_singleton] at hx1; subst hx1
              simp only [Bool.or_eq_true, decide_eq_true_eq] at hSkip
              rcases hSkip with h1 | h2
              · exact absurd h1 hno
              · obtain ⟨d, hd⟩ := (hAnyTiled x.buffer).mp h2; exact absurd hd (hnt d)
          · rcases List.mem_append.mp hx with hxd | hx1
            · exact hUncOut1 x hxd hno hnt b hfb hUncons
            · simp only [List.mem_singleton] at hx1; subst hx1
              simp only [Bool.or_eq_true, decide_eq_true_eq] at hSkip
              rcases hSkip with h1 | h2
              · exact absurd h1 hno
              · obtain ⟨d, hd⟩ := (hAnyTiled x.buffer).mp h2; exact absurd hd (hnt d)
        · simp only [r, hSkip, Bool.false_eq_true, ↓reduceIte] at hStO
          have hoNotOut : o.buffer ∉ ap.spec.outputs := fun hm => by simp [hm] at hSkip
          have hoNotTiled : ∀ d, (o.buffer, d) ∉ ap.resolved.loopCrops r := fun d hd => by
            have := (hAnyTiled o.buffer).mpr ⟨d, hd⟩; simp [this] at hSkip
          cases hfb : ap.spec.findBuffer? o.buffer with | none => simp [hfb] at hStO | some bExpr =>
          simp only [hfb] at hStO
          cases hpR : getBoxAssoc parRaw o.buffer with | none => simp [hpR] at hStO | some pRaw =>
          simp only [hpR] at hStO
          cases hpC : getBoxAssoc parCur o.buffer with | none => simp [hpC] at hStO | some pCur =>
          simp only [hpC] at hStO
          have hbMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
          have hNotInB : bExpr.sym ∉ ap.spec.inputs := fun hi =>
            let ⟨_, _, _, hNoP⟩ := hv.inputs_valid bExpr.sym hi
            hNoP sf.orig hfMem o hoMem hbMem.2.symm
          obtain ⟨pR', pC', hpR', hpC', hPRL, hPCL, hPRS, hPCS, hPND⟩ := hParComplete bExpr hbMem.1
          rw [hbMem.2] at hpR' hpC'
          rw [hpR, Option.some.injEq] at hpR'; subst pR'
          rw [hpC, Option.some.injEq] at hpC'; subst pC'
          obtain ⟨hPRB, hPCB, hParCov⟩ := hPND hNotInB
          have hSubAnc : ∀ p ∈ ancOMV, p ∈ curOMVA := fun p hp => by
            dsimp only [curOMVA]; cases stA.origMinVar? <;> [exact hp; exact List.mem_cons_of_mem _ hp]
          have hPRSR : BoxSafe (OkVarWithOMV ap r curOMVA) pRaw := fun iv hiv =>
            let ⟨a, c⟩ := hPRS iv hiv
            ⟨fun e he => exprSafe_mono (fun _ => okVarWithOMV_mono hParAnc hSubAnc) (a e he),
             fun e he => exprSafe_mono (fun _ => okVarWithOMV_mono hParAnc hSubAnc) (c e he)⟩
          have hPCSR : BoxSafe (OkVarWithOMV ap r curOMVA) pCur := fun iv hiv =>
            let ⟨a, c⟩ := hPCS iv hiv
            ⟨fun e he => exprSafe_mono (fun _ => okVarWithOMV_mono hParAnc hSubAnc) (a e he),
             fun e he => exprSafe_mono (fun _ => okVarWithOMV_mono hParAnc hSubAnc) (c e he)⟩
          set rawBox := match getBoxAssoc stA.reqInL o.buffer with
            | some rb => if isSlideFoldCandidate ap r stA.bufFolds o.buffer then
                stripAndIntersectReq ap r curOMVA rb pRaw else boxIntersect rb pRaw
            | none => List.replicate bExpr.dims.length emptyIntervalExpr
          set curBox := match findBufFoldList? stA.bufFolds o.buffer with
            | some bf => if bf.slideInfo?.isSome then boxIntersect rawBox pCur else rawBox
            | none => rawBox
          by_cases hBad : (rawBox.length != bExpr.dims.length || !isBoundedBox rawBox ||
              curBox.length != bExpr.dims.length || !isBoundedBox curBox) = true
          · simp [rawBox, curBox, hBad] at hStO
          · simp only [rawBox, curBox, hBad, Bool.false_eq_true, ↓reduceIte, Except.ok.injEq, Prod.mk.injEq] at hStO
            obtain ⟨rfl, rfl⟩ := hStO
            have hRawLen : rawBox.length = bExpr.dims.length := by
              cases h0 : (rawBox.length != bExpr.dims.length) with | true => simp [h0] at hBad | false => exact bne_eq_false_iff_eq.mp h0
            have hRawBnd : isBoundedBox rawBox = true := by
              cases h0 : isBoundedBox rawBox with | true => rfl | false => simp [h0] at hBad
            have hCurLen : curBox.length = bExpr.dims.length := by
              cases h0 : (curBox.length != bExpr.dims.length) with | true => simp [h0] at hBad | false => exact bne_eq_false_iff_eq.mp h0
            have hCurBnd : isBoundedBox curBox = true := by
              cases h0 : isBoundedBox curBox with | true => rfl | false => simp [h0] at hBad
            -- Safety and `rawBox ⊆ pRaw` and `sub ∩ pRaw ⊆ rawBox` for `BoxStripSub sub reqInL`
            have hRawProps : BoxSafe (OkVarWithOMV ap r curOMVA) rawBox ∧
                (∀ fnEnv env, BoxEvalCovers fnEnv env rawBox pRaw) ∧
                (∀ rqB sub, getBoxAssoc stA.reqInL o.buffer = some rqB →
                  ∀ fnEnv env, BoxStripSub fnEnv env sub rqB →
                    BoxCoversSubAndPar fnEnv env sub pRaw rawBox) := by
              dsimp only [rawBox]
              cases hrq : getBoxAssoc stA.reqInL o.buffer with
              | none =>
                refine ⟨fun iv hiv => by
                    have hEq := List.eq_of_mem_replicate hiv; subst iv
                    exact ⟨fun e he => by simp [emptyIntervalExpr] at he; subst he; exact ⟨rfl, rfl, by simp [exprMentionsVar]⟩,
                           fun e he => by simp [emptyIntervalExpr] at he; subst he; exact ⟨rfl, rfl, by simp [exprMentionsVar]⟩⟩,
                  fun fnEnv env => hPRL ▸ boxEvalCovers_emptyReplicate, fun _ _ h => by simp at h⟩
              | some rb =>
                obtain ⟨_, _, _, hRbLen, hRbSafe, hRbBnd⟩ := hRqSafeA bExpr hbMem.1 rb (hbMem.2 ▸ hrq)
                by_cases hCnd : isSlideFoldCandidate ap r stA.bufFolds o.buffer = true
                · simp only [hCnd, ↓reduceIte]
                  refine ⟨stripAndIntersectReq_safe hRbSafe hPRSR,
                    fun fnEnv env => stripAndIntersectReq_covers_par (hRbLen.trans hPRL.symm) hRbBnd hPRB
                      (boxSafe_true_of_okVar hRbSafe) (boxSafe_true_of_okVar hPRSR) fnEnv env,
                    fun rqB sub hrqB fnEnv env hSub => by
                      rw [Option.some.injEq] at hrqB; subst rqB
                      exact stripAndIntersectReq_covers_sub_and_par (hRbLen.trans hPRL.symm) hRbBnd hPRB
                        (boxSafe_true_of_okVar hRbSafe) (boxSafe_true_of_okVar hPRSR) hSub⟩
                · simp only [hCnd, Bool.false_eq_true, ↓reduceIte]
                  refine ⟨boxIntersect_safe hRbSafe hPRSR,
                    fun fnEnv env => boxEvalCovers_boxIntersect_right (hRbLen.trans hPRL.symm) hRbBnd hPRB
                      (boxSafe_true_of_okVar hRbSafe) (boxSafe_true_of_okVar hPRSR),
                    fun rqB sub hrqB fnEnv env hSub => by
                      rw [Option.some.injEq] at hrqB; subst rqB
                      exact boxIntersect_covers_sub_and_par (hRbLen.trans hPRL.symm) hRbBnd hPRB
                        (boxSafe_true_of_okVar hRbSafe) (boxSafe_true_of_okVar hPRSR) hSub⟩
            obtain ⟨hRawSafe, hRawCovPar, hRawCovReq⟩ := hRawProps
            obtain ⟨bfA, hBfAFind, _, _, _, _, _, hBfASlide⟩ := hBufA.2 bExpr hbMem.1
            have hBfAFindO : findBufFoldList? stA.bufFolds o.buffer = some bfA := hbMem.2 ▸ hBfAFind
            -- Safety, nesting, and slid/unslid properties of `curBox`
            have hCurProps : BoxSafe (OkVarWithOMV ap r curOMVA) curBox ∧
                (∀ fnEnv env, BoxEvalCovers fnEnv env curBox rawBox ∧ BoxEvalCovers fnEnv env curBox pCur) ∧
                ((∀ bf si, findBufFoldList? stA.bufFolds bExpr.sym = some bf → bf.slideInfo? = some si →
                    ¬ ap.spec.loops.Ancestor si.loopRef r) → curBox = rawBox) ∧
                (∀ bf si, findBufFoldList? bufFolds0 bExpr.sym = some bf → bf.slideInfo? = some si →
                  ap.spec.loops.Ancestor si.loopRef r →
                  ∀ fnEnv env eRaw eParCur eCur,
                    evalPureBox fnEnv env rawBox = .ok eRaw → evalPureBox fnEnv env pCur = .ok eParCur →
                    evalPureBox fnEnv env curBox = .ok eCur →
                    ∀ c : Coord, MathBuf.CoordInOptBox eCur c ↔
                      MathBuf.CoordInOptBox eRaw c ∧ MathBuf.CoordInOptBox eParCur c) := by
              dsimp only [curBox]; rw [hBfAFindO]
              cases hSl : bfA.slideInfo? with
              | none =>
                simp only [hSl, Option.isSome_none, Bool.false_eq_true, ↓reduceIte]
                have hParEq : pCur = pRaw := by
                  have hEq := hParNoSlideEq bExpr hbMem.1 fun bf0 si0 hF0 hS0 _ => by
                    obtain ⟨bf1, hF1, hS1⟩ := hSlMonoA bExpr.sym bf0 si0 hF0 hS0
                    rw [hBfAFind, Option.some.injEq] at hF1; subst bf1; rw [hSl] at hS1; simp at hS1
                  rw [hbMem.2, hpC, hpR, Option.some.injEq] at hEq; exact hEq
                refine ⟨hRawSafe, fun fnEnv env => ⟨boxEvalCovers_refl fnEnv env rawBox, hParEq ▸ hRawCovPar fnEnv env⟩,
                  fun _ => trivial, fun bf0 si0 hF0 hS0 _ => by
                    obtain ⟨bf1, hF1, hS1⟩ := hSlMonoA bExpr.sym bf0 si0 hF0 hS0
                    rw [hBfAFind, Option.some.injEq] at hF1; subst bf1; rw [hSl] at hS1; simp at hS1⟩
              | some si =>
                simp only [hSl, Option.isSome_some, ↓reduceIte]
                refine ⟨boxIntersect_safe hRawSafe hPCSR,
                  fun fnEnv env =>
                    ⟨boxEvalCovers_boxIntersect_left (hRawLen.trans hPCL.symm) hRawBnd hPCB
                       (boxSafe_true_of_okVar hRawSafe) (boxSafe_true_of_okVar hPCSR),
                     boxEvalCovers_boxIntersect_right (hRawLen.trans hPCL.symm) hRawBnd hPCB
                       (boxSafe_true_of_okVar hRawSafe) (boxSafe_true_of_okVar hPCSR)⟩,
                  fun hNoSl => by
                    exfalso
                    -- `si.loopRef ≤ r` and both `si.loopRef` and `r` are ancestors of `computeAt sf.orig.id`!
                    obtain ⟨_, hSiLe, hSiLt, hSiEq⟩ := hBfASlide si hSl
                    have hProdB : ap.spec.findProducer? bExpr.sym = some sf.orig :=
                      (findProducer?_some_iff hv.all_out_bufs_nodup).mpr ⟨hfMem, o, hoMem, hbMem.2.symm⟩
                    have hAncRP : ap.spec.loops.Ancestor r (ap.resolved.computeAt sf.orig.id) := by
                      rw [hLFEq, List.mem_filter] at hFidInLF
                      exact (LoopNest.isAncestor_iff_Ancestor hv.tree_wf (hv.func_scopes_valid sf.orig hfMem).2.1).mp (hsfId ▸ hFidInLF.2)
                    have hAncSiP : ap.spec.loops.Ancestor si.loopRef (ap.resolved.computeAt sf.orig.id) := by
                      by_cases hlt : si.loopRef < r
                      · exact ((hSiLt hlt).2.2.2.1 sf.orig hProdB).1
                      · have hEq : si.loopRef = r := by dsimp [LoopRef] at *; omega
                        rw [hEq]; exact hAncRP
                    have hAncSiR := LoopNest.Ancestor_of_common_desc hv.tree_wf
                      (hv.func_scopes_valid sf.orig hfMem).2.1 hAncSiP hAncRP hSiLe
                    exact hNoSl bfA si hBfAFind hSl hAncSiR,
                  fun _ _ _ _ _ fnEnv env eR ePC eC hER hEPC hEC c => by
                    obtain ⟨eR', ePC', hR', hPC', hIff⟩ := evalPureBox_boxIntersect_inv (hRawLen.trans hPCL.symm)
                      hRawBnd hPCB (boxSafe_true_of_okVar hRawSafe) (boxSafe_true_of_okVar hPCSR) hEC
                    rw [hER, Except.ok.injEq] at hR'; subst eR'
                    rw [hEPC, Except.ok.injEq] at hPC'; subst ePC'
                    exact hIff c⟩
            obtain ⟨hCurSafe, hCurCov, hCurNoSl, hCurDescSl⟩ := hCurProps
            refine ⟨fun b hb => ?_, fun v hv' => ?_, fun b hb hni pR1 pC1 rB cB hp1 hp2 hr1' hc1' fnEnv env => ?_,
              fun b hb hNoSl => ?_, fun b hb hni bf0 si0 hF0 hS0 hAncR pC1 rB cB hp2 hr1' hc1' fnEnv env eR ePC eC hER hEPC hEC c => ?_,
              fun x hx hno hnt b pR1 rB hfb1 hp1 hr1' rqB sub hrq fnEnv env hSub => ?_,
              fun b hb hno hnc hnt hUnc pR1 pC1 rB cB hp1 hp2 hr1' hc1' => ?_,
              fun x hx hno hnt b hfb1 hUnc => ?_⟩
            · by_cases hEq : b.sym = o.buffer
              · have hbEq : b = bExpr := Option.some.inj
                  (((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hb, hEq⟩).symm.trans hfb)
                subst hbEq; rw [hbMem.2]
                exact ⟨rawBox, curBox, getBoxAssoc_set_self .., getBoxAssoc_set_self ..,
                  hRawLen, hCurLen, hRawSafe, hCurSafe, fun _ => ⟨hRawBnd, hCurBnd⟩⟩
              · rw [getBoxAssoc_set_ne _ _ hEq, getBoxAssoc_set_ne _ _ hEq]; exact hC1 b hb
            · have hne : v ≠ o.buffer := by
                rcases hv' with h1 | ⟨d, hd⟩ | h3
                · intro heq; exact hoNotOut (heq ▸ h1)
                · intro heq; exact hoNotTiled d (heq ▸ hd)
                · exact Ne.symm (h3 o (List.mem_append_right _ List.mem_cons_self))
              rw [getBoxAssoc_set_ne _ _ hne, getBoxAssoc_set_ne _ _ hne]
              exact hP1Pres v (by
                rcases hv' with h1 | h2 | h3
                · exact Or.inl h1
                · exact Or.inr (Or.inl h2)
                · exact Or.inr (Or.inr fun x hx => h3 x (List.mem_append_left _ hx)))
            · by_cases hEq : b.sym = o.buffer
              · have hbEq : b = bExpr := Option.some.inj
                  (((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hb, hEq⟩).symm.trans hfb)
                subst hbEq
                rw [hbMem.2, hpR, Option.some.injEq] at hp1; subst pR1
                rw [hbMem.2, hpC, Option.some.injEq] at hp2; subst pC1
                rw [hbMem.2, getBoxAssoc_set_self, Option.some.injEq] at hr1'; subst rB
                rw [hbMem.2, getBoxAssoc_set_self, Option.some.injEq] at hc1'; subst cB
                exact ⟨hRawCovPar fnEnv env, (hCurCov fnEnv env).1, (hCurCov fnEnv env).2⟩
              · rw [getBoxAssoc_set_ne _ _ hEq] at hr1' hc1'
                exact hCov1 b hb hni pR1 pC1 rB cB hp1 hp2 hr1' hc1' fnEnv env
            · by_cases hEq : b.sym = o.buffer
              · have hbEq : b = bExpr := Option.some.inj
                  (((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hb, hEq⟩).symm.trans hfb)
                subst hbEq
                have hNoSl' : ∀ bf si, findBufFoldList? stA.bufFolds b.sym = some bf → bf.slideInfo? = some si →
                    ¬ ap.spec.loops.Ancestor si.loopRef r := hNoSl
                rw [hbMem.2, getBoxAssoc_set_self, getBoxAssoc_set_self]
                exact congrArg some (hCurNoSl hNoSl')
              · rw [getBoxAssoc_set_ne _ _ hEq, getBoxAssoc_set_ne _ _ hEq]; exact hNS1 b hb hNoSl
            · by_cases hEq : b.sym = o.buffer
              · have hbEq : b = bExpr := Option.some.inj
                  (((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hb, hEq⟩).symm.trans hfb)
                subst hbEq
                rw [hbMem.2, hpC, Option.some.injEq] at hp2; subst pC1
                rw [hbMem.2, getBoxAssoc_set_self, Option.some.injEq] at hr1'; subst rB
                rw [hbMem.2, getBoxAssoc_set_self, Option.some.injEq] at hc1'; subst cB
                exact hCurDescSl bf0 si0 hF0 hS0 hAncR fnEnv env eR ePC eC hER hEPC hEC c
              · rw [getBoxAssoc_set_ne _ _ hEq] at hr1' hc1'
                exact hDS1 b hb hni bf0 si0 hF0 hS0 hAncR pC1 rB cB hp2 hr1' hc1' fnEnv env eR ePC eC hER hEPC hEC c
            · rcases List.mem_append.mp hx with hxd | hx1
              · have hne : x.buffer ≠ o.buffer := hoNotDone x hxd
                rw [getBoxAssoc_set_ne _ _ hne] at hr1'
                exact hReq1 x hxd hno hnt b pR1 rB hfb1 hp1 hr1' rqB sub hrq fnEnv env hSub
              · simp only [List.mem_singleton] at hx1; subst hx1
                rw [hpR, Option.some.injEq] at hp1; subst pR1
                rw [getBoxAssoc_set_self, Option.some.injEq] at hr1'; subst rB
                exact hRawCovReq rqB sub hrq fnEnv env hSub
            · by_cases hEq : b.sym = o.buffer
              · have hbEq : b = bExpr := Option.some.inj
                  (((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hb, hEq⟩).symm.trans hfb)
                subst hbEq
                rw [hbMem.2, hpC, Option.some.injEq] at hp2; subst pC1
                rw [hbMem.2, getBoxAssoc_set_self, Option.some.injEq] at hr1'; subst rB
                rw [hbMem.2, getBoxAssoc_set_self, Option.some.injEq] at hc1'; subst cB
                have hRqNone : getBoxAssoc stA.reqInL o.buffer = none := by
                  cases hq : getBoxAssoc stA.reqInL o.buffer with
                  | none => rfl
                  | some box =>
                    exfalso
                    obtain ⟨_, _, ⟨g, hg, inp, hinp, hEqB⟩, _⟩ := hRqSafeA b hb box (hbMem.2 ▸ hq)
                    exact hUnc g hg inp hinp hEqB
                have hRawEq : rawBox = List.replicate b.dims.length emptyIntervalExpr := by
                  dsimp only [rawBox]; rw [hRqNone]
                refine ⟨Or.inr hRawEq, ?_⟩
                simp only [hRqNone]
                cases findBufFoldList? stA.bufFolds o.buffer with
                | none => exact Or.inr (Or.inl rfl)
                | some bf => cases hSl' : bf.slideInfo? <;> simp [hSl']
              · rw [getBoxAssoc_set_ne _ _ hEq] at hr1' hc1'
                exact hUnc1 b hb hno hnc hnt hUnc pR1 pC1 rB cB hp1 hp2 hr1' hc1'
            · rcases List.mem_append.mp hx with hxd | hx1
              · have hne : x.buffer ≠ o.buffer := hoNotDone x hxd
                rw [getBoxAssoc_set_ne _ _ hne]
                exact hUncOut1 x hxd hno hnt b hfb1 hUnc
              · simp only [List.mem_singleton] at hx1; subst hx1
                rw [hfb, Option.some.injEq] at hfb1; subst b
                have hRqNone : getBoxAssoc stA.reqInL x.buffer = none := by
                  cases hq : getBoxAssoc stA.reqInL x.buffer with
                  | none => rfl
                  | some box =>
                    exfalso
                    obtain ⟨_, _, ⟨g, hg, inp, hinp, hEqB⟩, _⟩ := hRqSafeA bExpr hbMem.1 box (hbMem.2 ▸ hq)
                    exact hUnc g hg inp hinp hEqB
                rw [getBoxAssoc_set_self, hRqNone]
      obtain ⟨hC1Fin, hP1PresFin, hCov1Fin, hNS1Fin, hDS1Fin, hReq1Fin, hUnc1Fin, hUncOut1Fin⟩ := hP1
      -- Certify Step 2 (`st2 = sf.orig.outputs.foldl (slideFuncOutputStep ...) st1Mid`)
      let P2 (doneO : List FuncOutput) (stD : LoopFoldState) : Prop :=
        let curOMVD := match stD.origMinVar? with | some mv => (r, mv) :: ancOMV | none => ancOMV
        stD.rawMap = rawMap1 ∧
        stD.reqInL = stA.reqInL ∧
        stA.curShift ≤ stD.curShift ∧
        stA.nextVarId ≤ stD.nextVarId ∧
        (∀ mv, stA.origMinVar? = some mv → stD.origMinVar? = some mv) ∧
        (∀ mv, stD.origMinVar? = some mv → nextVarId0 ≤ mv.id ∧ mv.id < stD.nextVarId) ∧
        (∀ b ∈ ap.spec.buffers, ∃ rB cB, getBoxAssoc stD.rawMap b.sym = some rB ∧ getBoxAssoc stD.curMap b.sym = some cB ∧
          rB.length = b.dims.length ∧ cB.length = b.dims.length ∧
          BoxSafe (OkVarWithOMV ap r curOMVD) rB ∧ BoxSafe (OkVarWithOMV ap r curOMVD) cB ∧
          (b.sym ∉ ap.spec.inputs → isBoundedBox rB = true ∧ isBoundedBox cB = true)) ∧
        (∀ v, (∀ o ∈ doneO, o.buffer ≠ v) → getBoxAssoc stD.curMap v = getBoxAssoc curMap1 v ∧
          findBufFoldList? stD.bufFolds v = findBufFoldList? stA.bufFolds v) ∧
        (∀ v, (v ∈ ap.spec.outputs ∨ (∃ d, (v, d) ∈ ap.resolved.loopCrops r) ∨ ¬ finPred (done ++ [fid]) v) →
          getBoxAssoc stD.curMap v = getBoxAssoc curMap0 v) ∧
        (∀ b ∈ ap.spec.buffers, b.sym ∉ ap.spec.inputs → ∀ pRaw pCur rB cB,
          getBoxAssoc parRaw b.sym = some pRaw → getBoxAssoc parCur b.sym = some pCur →
          getBoxAssoc stD.rawMap b.sym = some rB → getBoxAssoc stD.curMap b.sym = some cB →
          ∀ fnEnv env, BoxEvalCovers fnEnv env rB pRaw ∧ BoxEvalCovers fnEnv env cB rB ∧
            BoxEvalCovers fnEnv env cB pCur) ∧
        (∀ b ∈ ap.spec.buffers,
          (∀ bf si, findBufFoldList? stD.bufFolds b.sym = some bf → bf.slideInfo? = some si →
            ¬ ap.spec.loops.Ancestor si.loopRef r) →
          getBoxAssoc stD.curMap b.sym = getBoxAssoc stD.rawMap b.sym) ∧
        (∀ b ∈ ap.spec.buffers, b.sym ∉ ap.spec.inputs →
          ∀ bf si, findBufFoldList? bufFolds0 b.sym = some bf → bf.slideInfo? = some si →
            ap.spec.loops.Ancestor si.loopRef r →
            ∀ pCur rB cB, getBoxAssoc parCur b.sym = some pCur →
              getBoxAssoc stD.rawMap b.sym = some rB → getBoxAssoc stD.curMap b.sym = some cB →
              ∀ fnEnv env eRaw eParCur eCur,
                evalPureBox fnEnv env rB = .ok eRaw → evalPureBox fnEnv env pCur = .ok eParCur →
                evalPureBox fnEnv env cB = .ok eCur →
                ∀ c : Coord, MathBuf.CoordInOptBox eCur c ↔
                  MathBuf.CoordInOptBox eRaw c ∧ MathBuf.CoordInOptBox eParCur c) ∧
        (∀ b ∈ ap.spec.buffers, b.sym ∉ ap.spec.outputs → b.constant.isNone = true →
          (∀ dim, (b.sym, dim) ∉ ap.resolved.loopCrops r) →
          (∀ g ∈ ap.spec.funcs, ∀ inp ∈ g.inputs, inp.buffer ≠ b.sym) →
          ∀ pRaw pCur rawB curB,
            getBoxAssoc parRaw b.sym = some pRaw → getBoxAssoc parCur b.sym = some pCur →
            getBoxAssoc stD.rawMap b.sym = some rawB → getBoxAssoc stD.curMap b.sym = some curB →
            (rawB = pRaw ∨ rawB = List.replicate b.dims.length emptyIntervalExpr) ∧
            (curB = pCur ∨ curB = List.replicate b.dims.length emptyIntervalExpr ∨
              curB = boxIntersect (List.replicate b.dims.length emptyIntervalExpr) pCur)) ∧
        LoopBufFoldsInv ap sa origLB ancOMV prevSfiAt prevRawAt prevOmvsAt
          stD.rawMap stD.curMap stD.curShift stD.origMinVar? (finPred (done ++ [fid])) stD.bufFolds ∧
        (∀ t ∈ stD.deferredFolds, finPred (done ++ [fid]) t.1 ∧
          DeferredFoldValid ap sa ancOMV stD.origMinVar? stD.rawMap t.1 t.2.1 t.2.2) ∧
        (∀ v bf0 si, findBufFoldList? bufFolds0 v = some bf0 → bf0.slideInfo? = some si →
          ∃ bf1, findBufFoldList? stD.bufFolds v = some bf1 ∧ bf1.slideInfo? = some si) ∧
        (∀ v bf1 si, findBufFoldList? stD.bufFolds v = some bf1 → bf1.slideInfo? = some si →
          (∃ bf0, findBufFoldList? bufFolds0 v = some bf0 ∧ bf0.slideInfo? = some si) ∨ si.loopRef = r)
      -- Wait: let's prove `P2` by `foldl` induction on `sf.orig.outputs` using a helper tracking `doneO`!
      have hP2Init : P2 [] st1Mid := by
        have hFinMono : ∀ v, finPred done v → finPred (done ++ [fid]) v :=
          fun v ⟨f', hf', sf', hfs, o', ho, heq⟩ => ⟨f', List.mem_append_left _ hf', sf', hfs, o', ho, heq⟩
        have hAgreeDone : ∀ v, finPred done v → getBoxAssoc rawMap1 v = getBoxAssoc stA.rawMap v ∧
            getBoxAssoc curMap1 v = getBoxAssoc stA.curMap v := by
          intro v hvFin
          exact hP1PresFin v (Or.inr (Or.inr fun o ho heq => hOutDisjDone o ho (heq ▸ hvFin)))
        refine ⟨rfl, rfl, le_rfl, le_rfl, fun _ h => h, hOmvRngA, hC1Fin, fun _ _ => ⟨rfl, rfl⟩, ?_,
          hCov1Fin, hNS1Fin, hDS1Fin, hUnc1Fin, ?_, ?_, hSlMonoA, hSlSrcA⟩
        · intro v hv'
          have hCond : v ∈ ap.spec.outputs ∨ (∃ d, (v, d) ∈ ap.resolved.loopCrops r) ∨ ∀ o ∈ sf.orig.outputs, o.buffer ≠ v := by
            rcases hv' with h1 | h2 | h3
            · exact Or.inl h1
            · exact Or.inr (Or.inl h2)
            · exact Or.inr (Or.inr fun o ho heq => h3 ⟨fid, List.mem_append_right _ List.mem_cons_self, sf, hFindSf, o, ho, heq⟩)
          rw [(hP1PresFin v hCond).2]
          exact hPresCurA v (by
            rcases hv' with h1 | h2 | h3
            · exact Or.inl h1
            · exact Or.inr (Or.inl h2)
            · exact Or.inr (Or.inr fun h => h3 (hFinMono v h)))
        · exact loopBufFoldsInv_mono ha hrLt hBufA le_rfl (fun _ h => h) hFinMono
            (fun v hv => (hAgreeDone v hv).1) (fun v hv => (hAgreeDone v hv).2)
        · intro t ht
          obtain ⟨hFT, bT, hbT, hSymT, hInT, hOutT, hCT, hdT, hSPT, hPAT, hACT, hNUT, hPosT, rBT, rDT, hGRT, hGDT, hTT, hAIT, hExtT⟩ :=
            hDefA t ht
          exact ⟨hFinMono t.1 hFT, bT, hbT, hSymT, hInT, hOutT, hCT, hdT, hSPT, hPAT, hACT, hNUT, hPosT, rBT, rDT,
            by dsimp only [st1Mid]; rw [(hAgreeDone t.1 hFT).1, hGRT], hGDT, hTT, hAIT, hExtT⟩
      -- Helper for `foldl` with prefix `doneO`
      have hFoldlPref : ∀ {α β : Type} (Q : List α → β → Prop) (g : β → α → β)
          (xs : List α) (init : β),
          Q [] init →
          (∀ pre x suf acc, xs = pre ++ x :: suf → Q pre acc → Q (pre ++ [x]) (g acc x)) →
          Q xs (xs.foldl g init) := by
        intro α β Q g xs
        suffices ∀ (pre suf : List α) (acc : β), Q pre acc →
            (∀ p x s a, pre ++ suf = p ++ x :: s → Q p a → Q (p ++ [x]) (g a x)) →
            Q (pre ++ suf) (suf.foldl g acc) by
          intro init h0 hSt; simpa using this [] xs init h0 (fun p x s a h => hSt p x s a (by simpa using h))
        intro pre suf
        induction suf generalizing pre with
        | nil => intro acc hQ _; simpa using hQ
        | cons x rest ih =>
          intro acc hQ hSt
          have h1 : Q (pre ++ [x]) (g acc x) := hSt pre x rest acc rfl hQ
          have h2 := ih (pre ++ [x]) (g acc x) h1 (fun p y s a h => hSt p y s a (by simpa [List.append_assoc] using h))
          simpa [List.append_assoc] using h2
      have hP2Fin : P2 sf.orig.outputs st2 := by
        refine hFoldlPref P2
          (slideFuncOutputStep ap sa origLB.min (ap.resolved.loopCrops r) ancOMV sf.orig stepTotalOk)
          sf.orig.outputs st1Mid hP2Init ?_
        intro doneO o remO stD hSplitO hPD
        have hoMem : o ∈ sf.orig.outputs := by rw [hSplitO]; simp
        have hoNotDone : ∀ o' ∈ doneO, o'.buffer ≠ o.buffer := by
          intro o' ho' heq; have hnd := hOutNodup
          rw [hSplitO, List.map_append, List.map_cons, List.nodup_append] at hnd
          exact hnd.2.2 o'.buffer (List.mem_map.mpr ⟨o', ho', rfl⟩) o.buffer List.mem_cons_self heq
        obtain ⟨hRawD, hReqD, hShD, hNxtD, hOmvMD, hOmvRD, hCompD, hPresD, hPres0D, hCovD, hNSD, hDSD, hUncD, hBufD, hDefD, hSlMD, hSlSD⟩ := hPD
        show P2 (doneO ++ [o]) (slideFuncOutputStep ap sa origLB.min (ap.resolved.loopCrops r) ancOMV sf.orig stepTotalOk stD o)
        unfold slideFuncOutputStep; dsimp only
        by_cases hCand : isSlideFoldCandidate ap r stD.bufFolds o.buffer = true
        · simp only [r, hCand, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
          obtain ⟨nodeO, bfO, hNodeO, hBfO, hNotInO, hNotOutO, hNotConstO, hStoreO, hNoSlideO, _⟩ :=
            isSlideFoldCandidate_imp ha hr1 hrLt hCand
          obtain ⟨bO, hfbO⟩ : ∃ bO, ap.spec.findBuffer? o.buffer = some bO := by
            have hMemO : o.buffer ∈ ap.nodes.map (·.sym) :=
              List.mem_map.mpr ⟨nodeO, List.mem_of_find?_eq_some hNodeO,
                beq_iff_eq.mp (List.find?_some (p := fun (x : BufferNode) => x.sym == o.buffer) hNodeO)⟩
            rw [ha.nodes_map] at hMemO
            obtain ⟨bO, hbO, hbOSym⟩ := List.mem_map.mp hMemO
            exact ⟨bO, (findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hbO, hbOSym⟩⟩
          have hbOMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbO
          have hProdO : ap.spec.findProducer? bO.sym = some sf.orig :=
            (findProducer?_some_iff hv.all_out_bufs_nodup).mpr ⟨hfMem, o, hoMem, hbOMem.2.symm⟩
          obtain ⟨rawB, curB0, hGetR, hGetC, hRLen, _, hRSafe, _, hRBnd⟩ := hCompD bO hbOMem.1
          have hNotInBO : bO.sym ∉ ap.spec.inputs := fun hi =>
            let ⟨_, _, _, hNoP⟩ := hv.inputs_valid bO.sym hi
            hNoP sf.orig hfMem o hoMem hbOMem.2.symm
          have hCurEqRaw : curB0 = rawB := by
            have hEq := hNSD bO hbOMem.1 fun bf' si' hF' hS' _ => by
              rw [hbOMem.2, hBfO, Option.some.injEq] at hF'; subst bf'; rw [hNoSlideO] at hS'; simp at hS'
            rw [hGetC, hGetR, Option.some.injEq] at hEq; exact hEq
          subst curB0
          have hGetRO : getBoxAssoc stD.rawMap o.buffer = some rawB := hbOMem.2 ▸ hGetR
          have hGetCO : getBoxAssoc stD.curMap o.buffer = some rawB := hbOMem.2 ▸ hGetC
          rw [hGetRO, hGetCO]; dsimp only
          have hFinBO : finPred (done ++ [fid]) bO.sym :=
            ⟨fid, List.mem_append_right _ List.mem_cons_self, sf, hFindSf, o, hoMem, hbOMem.2.symm⟩
          have hDims := slideOutputDims_props ha hr1 hrLt hFindSa hLvEq hsfMem (hsfId.symm ▸ hFidInLF) hbOMem.1 hProdO
            hGetR hGetC hRLen (hRBnd hNotInBO).1 hRSafe (hbOMem.2.symm ▸ hCand) (le_trans hNxtA hNxtD) hOmvRD hFinBO hBufD hDefD
            (fun bf hF => by rw [hbOMem.2, hBfO, Option.some.injEq] at hF; subst bf; exact hNoSlideO)
          -- Unpack `hDims`
          set resD := rawB.zipIdx.foldl
            (slideDimStep ap sa origLB.min ancOMV sf.orig bO.sym rawB
              (allConsumersInLoop ap r bO.sym) ((ap.resolved.loopCrops r).any (fun p => p.1 == bO.sym)) stepTotalOk)
            (stD, rawB)
          have hDims' := hDims
          dsimp only at hDims'
          obtain ⟨hFRaw, hFCur, hFReq, hFSh, hFNxt, hFOmvM, hFOmvR, hFLen, hFBnd, hFSafe, hFCov, hFNoSl, hFSlR, hFOthBf, hFBuf, hFDef⟩ := hDims'
          rw [← hbOMem.2]
          dsimp only [P2]
          have hSubOMVD : ∀ p ∈ (match stD.origMinVar? with | some mv => (r, mv) :: ancOMV | none => ancOMV),
              p ∈ (match resD.1.origMinVar? with | some mv => (r, mv) :: ancOMV | none => ancOMV) := by
            intro p hp
            cases h1 : stD.origMinVar? with
            | none => simp only [h1] at hp; cases resD.1.origMinVar? with | none => exact hp | some _ => exact List.mem_cons_of_mem _ hp
            | some mv => rw [hFOmvM mv h1]; simp only [h1] at hp; exact hp
          have hNoSlOfOld : ∀ bf0 si0, findBufFoldList? bufFolds0 bO.sym = some bf0 → bf0.slideInfo? = some si0 → False := by
            intro bf0 si0 hF0 hS0
            obtain ⟨bf1, hF1, hS1⟩ := hSlMD bO.sym bf0 si0 hF0 hS0
            rw [hbOMem.2, hBfO, Option.some.injEq] at hF1; subst bf1; rw [hNoSlideO] at hS1; simp at hS1
          -- If `bO` is tiled at `r`, `slideOutputDims_props` NEVER slides `bO`, so `resD.2 = rawB`.
          have hTiledUnchanged : (∃ d, (bO.sym, d) ∈ ap.resolved.loopCrops r) → resD.2 = rawB := by
            intro ⟨d, hd⟩
            obtain ⟨bfF, hFF, _, _, _, _, _, hSlF⟩ := hFBuf.2 bO hbOMem.1
            cases hS : bfF.slideInfo? with
            | none => exact hFNoSl bfF hFF hS
            | some si =>
              exfalso
              have hEqR : si.loopRef = r := hFSlR bfF si hFF hS
              exact ((hSlF si hS).2.2.2 hEqR).2.2.2.2.1 d hd
          refine ⟨hFRaw.trans hRawD, hFReq.trans hReqD, le_trans hShD hFSh, le_trans hNxtD hFNxt,
            fun mv hm => hFOmvM mv (hOmvMD mv hm), hFOmvR, ?_, ?_, ?_, ?_, ?_, ?_, ?_, hFBuf, hFDef, ?_, ?_⟩
          · intro b hb
            by_cases hEq : b.sym = bO.sym
            · have hbEq : b = bO := Option.some.inj
                (((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hb, hEq⟩).symm.trans
                 ((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hbOMem.1, rfl⟩))
              subst hbEq
              exact ⟨rawB, resD.2, hFRaw ▸ hGetR, getBoxAssoc_set_self .., hRLen, hFLen,
                fun iv hiv => let ⟨a, c⟩ := hRSafe iv hiv
                  ⟨fun e he => exprSafe_mono (fun _ => okVarWithOMV_mono (LoopNest.Ancestor.refl _) hSubOMVD) (a e he),
                   fun e he => exprSafe_mono (fun _ => okVarWithOMV_mono (LoopNest.Ancestor.refl _) hSubOMVD) (c e he)⟩,
                hFSafe, fun _ => ⟨(hRBnd hNotInBO).1, hFBnd⟩⟩
            · obtain ⟨rB, cB, hR, hC, h1, h2, h3, h4, h5⟩ := hCompD b hb
              rw [hFRaw, hFCur, getBoxAssoc_set_ne _ _ hEq]
              exact ⟨rB, cB, hR, hC, h1, h2,
                fun iv hiv => let ⟨a, c⟩ := h3 iv hiv
                  ⟨fun e he => exprSafe_mono (fun _ => okVarWithOMV_mono (LoopNest.Ancestor.refl _) hSubOMVD) (a e he),
                   fun e he => exprSafe_mono (fun _ => okVarWithOMV_mono (LoopNest.Ancestor.refl _) hSubOMVD) (c e he)⟩,
                fun iv hiv => let ⟨a, c⟩ := h4 iv hiv
                  ⟨fun e he => exprSafe_mono (fun _ => okVarWithOMV_mono (LoopNest.Ancestor.refl _) hSubOMVD) (a e he),
                   fun e he => exprSafe_mono (fun _ => okVarWithOMV_mono (LoopNest.Ancestor.refl _) hSubOMVD) (c e he)⟩, h5⟩
          · intro v hv'
            have hne : v ≠ bO.sym := hbOMem.2 ▸ Ne.symm (hv' o (List.mem_append_right _ List.mem_cons_self))
            rw [getBoxAssoc_set_ne _ _ hne, hFCur, hFOthBf v hne]
            exact hPresD v fun x hx => hv' x (List.mem_append_left _ hx)
          · intro v hv'
            by_cases hEq : v = bO.sym
            · subst hEq
              rcases hv' with hOut | hTld | hNF
              · obtain ⟨n', hn', _, _, _, hOutEq', _⟩ := ha.nodes_complete bO hbOMem.1
                rw [hbOMem.2, hNodeO, Option.some.injEq] at hn'; subst n'
                rw [hNotOutO] at hOutEq'; exact absurd hOut (by simpa using hOutEq'.symm)
              · rw [getBoxAssoc_set_self, hTiledUnchanged hTld, ← hGetC]
                exact hPres0D bO.sym (Or.inr (Or.inl hTld))
              · exact absurd hFinBO hNF
            · rw [getBoxAssoc_set_ne _ _ hEq, hFCur]; exact hPres0D v hv'
          · intro b hb hni pR1 pC1 rB cB hp1 hp2 hr1' hc1' fnEnv env
            by_cases hEq : b.sym = bO.sym
            · have hbEq : b = bO := Option.some.inj
                (((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hb, hEq⟩).symm.trans
                 ((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hbOMem.1, rfl⟩))
              subst hbEq
              rw [hFRaw, hGetR, Option.some.injEq] at hr1'; subst rB
              rw [getBoxAssoc_set_self, Option.some.injEq] at hc1'; subst cB
              have hCov0 := hCovD b hb hni pR1 pC1 rawB rawB hp1 hp2 hGetR hGetC fnEnv env
              exact ⟨hCov0.1, (hFCov fnEnv env).1,
                boxEvalCovers_trans (hFCov fnEnv env).1 hCov0.2.2 (hFCov fnEnv env).2⟩
            · rw [hFRaw] at hr1'; rw [getBoxAssoc_set_ne _ _ hEq, hFCur] at hc1'
              exact hCovD b hb hni pR1 pC1 rB cB hp1 hp2 hr1' hc1' fnEnv env
          · intro b hb hNoSl
            by_cases hEq : b.sym = bO.sym
            · have hbEq : b = bO := Option.some.inj
                (((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hb, hEq⟩).symm.trans
                 ((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hbOMem.1, rfl⟩))
              subst hbEq
              obtain ⟨bfF, hFF, _, _, _, _, _, hSlF⟩ := hFBuf.2 b hb
              have hNS : bfF.slideInfo? = none := by
                cases hS : bfF.slideInfo? with
                | none => rfl
                | some si =>
                  exfalso
                  have hEqR : si.loopRef = r := hFSlR bfF si hFF hS
                  exact hNoSl bfF si hFF hS (hEqR ▸ LoopNest.Ancestor.refl _)
              rw [getBoxAssoc_set_self, hFRaw, hGetR, hFNoSl bfF hFF hNS]
            · rw [getBoxAssoc_set_ne _ _ hEq, hFCur, hFRaw]
              exact hNSD b hb fun bf si hF hS => hNoSl bf si ((hFOthBf b.sym hEq).trans hF) hS
          · intro b hb hni bf0 si0 hF0 hS0 hAncR pC1 rB cB hp2 hr1' hc1' fnEnv env eR ePC eC hER hEPC hEC c
            by_cases hEq : b.sym = bO.sym
            · rw [hEq] at hF0; exact absurd hS0 (fun h => hNoSlOfOld bf0 si0 hF0 h)
            · rw [hFRaw] at hr1'; rw [getBoxAssoc_set_ne _ _ hEq, hFCur] at hc1'
              exact hDSD b hb hni bf0 si0 hF0 hS0 hAncR pC1 rB cB hp2 hr1' hc1' fnEnv env eR ePC eC hER hEPC hEC c
          · intro b hb hno hnc hnt hUnc pR1 pC1 rB cB hp1 hp2 hr1' hc1'
            by_cases hEq : b.sym = bO.sym
            · have hbEq : b = bO := Option.some.inj
                (((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hb, hEq⟩).symm.trans
                 ((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hbOMem.1, rfl⟩))
              subst hbEq
              have hRawEmpty : rawB = List.replicate b.dims.length emptyIntervalExpr := by
                have h1 := hUncOut1Fin o hoMem (hbOMem.2 ▸ hno) (fun d => hbOMem.2 ▸ hnt d) b hfbO hUnc
                rw [hRawD, hbOMem.2, h1, Option.some.injEq] at hGetR; exact hGetR.symm
              have hResEq : resD = (stD, rawB) := by
                dsimp only [resD]; rw [hRawEmpty]
                exact slideOutputDims_emptyReplicate ..
              rw [hFRaw, hGetR, Option.some.injEq] at hr1'; subst rB
              rw [getBoxAssoc_set_self] at hc1'
              change some resD.2 = some cB at hc1'
              rw [hResEq, Option.some.injEq] at hc1'; subst cB
              exact ⟨Or.inr hRawEmpty, Or.inr (Or.inl hRawEmpty)⟩
            · rw [hFRaw] at hr1'; rw [getBoxAssoc_set_ne _ _ hEq, hFCur] at hc1'
              exact hUncD b hb hno hnc hnt hUnc pR1 pC1 rB cB hp1 hp2 hr1' hc1'
          · intro v bf0 si hF0 hS0
            by_cases hEq : v = bO.sym
            · subst hEq; exact absurd hS0 (fun h => hNoSlOfOld bf0 si hF0 h)
            · obtain ⟨bf1, hF1, hS1⟩ := hSlMD v bf0 si hF0 hS0
              exact ⟨bf1, (hFOthBf v hEq).trans hF1, hS1⟩
          · intro v bf1 si hF1 hS1
            by_cases hEq : v = bO.sym
            · subst hEq; exact Or.inr (hFSlR bf1 si hF1 hS1)
            · rw [hFOthBf v hEq] at hF1; exact hSlSD v bf1 si hF1 hS1
        · simp only [r, hCand, Bool.not_false, ↓reduceIte]
          refine ⟨hRawD, hReqD, hShD, hNxtD, hOmvMD, hOmvRD, hCompD, ?_, hPres0D, hCovD, hNSD, hDSD, hUncD, hBufD, hDefD, hSlMD, hSlSD⟩
          intro v hv'
          have hne : v ≠ o.buffer := Ne.symm (hv' o (List.mem_append_right _ List.mem_cons_self))
          exact hPresD v fun x hx => hv' x (List.mem_append_left _ hx)
      obtain ⟨h2Raw, h2Req, h2Sh, h2Nxt, h2OmvM, h2OmvR, h2Comp, h2Pres, h2Pres0, h2Cov, h2NS, h2DS, h2Unc, h2Buf, h2Def, h2SlM, h2SlS⟩ := hP2Fin
      set curOMV2 := match st2.origMinVar? with | some mv => (r, mv) :: ancOMV | none => ancOMV
      have hSubOMV2 : ∀ p ∈ curOMVA, p ∈ curOMV2 := by
        intro p hp
        dsimp only [curOMVA, curOMV2] at hp ⊢
        cases h1 : stA.origMinVar? with
        | none => simp only [h1] at hp; cases st2.origMinVar? with | none => exact hp | some _ => exact List.mem_cons_of_mem _ hp
        | some mv => rw [h2OmvM mv h1]; simp only [h1] at hp; exact hp
      have hRqSafe2Init : ∀ b ∈ ap.spec.buffers, ∀ box, getBoxAssoc st2.reqInL b.sym = some box →
          b.sym ∉ ap.spec.inputs ∧ b.constant.isNone = true ∧
          (∃ g ∈ ap.spec.funcs, ∃ inp ∈ g.inputs, inp.buffer = b.sym) ∧
          box.length = b.dims.length ∧ BoxSafe (OkVarWithOMV ap r curOMV2) box ∧ isBoundedBox box = true := by
        intro b hb box hbox
        rw [h2Req] at hbox
        obtain ⟨h1, h2, hCons, h3, h4, h5⟩ := hRqSafeA b hb box hbox
        exact ⟨h1, h2, hCons, h3, fun iv hiv =>
          let ⟨a, c⟩ := h4 iv hiv
          ⟨fun e he => exprSafe_mono (fun _ => okVarWithOMV_mono (LoopNest.Ancestor.refl _) hSubOMV2) (a e he),
           fun e he => exprSafe_mono (fun _ => okVarWithOMV_mono (LoopNest.Ancestor.refl _) hSubOMV2) (c e he)⟩, h5⟩
      -- Extract `outBoxes` option map and safety
      have hOutBoxesOpt : sf.orig.outputs.mapM (fun o => getBoxAssoc st2.curMap o.buffer) = some outBoxes ∧
          ∀ ob ∈ outBoxes, BoxSafe (OkVarWithOMV ap r curOMV2) ob := by
        suffices ∀ (os : List FuncOutput) (obs : List BoxExpr),
            (∀ o ∈ os, ∃ b ∈ ap.spec.buffers, b.sym = o.buffer) →
            os.mapM (m := Except BuildError) (fun o => match getBoxAssoc st2.curMap o.buffer with
              | some ob => Except.ok ob
              | none => Except.error (BuildError.invalidGraph (toString "missing loop cur bounds for output " ++ o.buffer.id.repr))) = Except.ok obs →
            os.mapM (fun o => getBoxAssoc st2.curMap o.buffer) = some obs ∧
            ∀ ob ∈ obs, BoxSafe (OkVarWithOMV ap r curOMV2) ob by
          exact this sf.orig.outputs outBoxes (fun o ho => by
            obtain ⟨b, hfb, _⟩ := hv.funcs_outputs_valid sf.orig hfMem o ho
            exact ⟨b, (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb⟩) hOutB
        intro os
        induction os with
        | nil =>
          intro obs _ hM
          simp only [List.mapM_nil, pure, Except.pure, Except.ok.injEq] at hM; subst obs
          exact ⟨rfl, by simp⟩
        | cons o rest ih =>
          intro obs hMemOs hM
          simp only [List.mapM_cons, bind, Except.bind, pure, Except.pure] at hM
          cases hg : getBoxAssoc st2.curMap o.buffer with
          | none => simp [hg] at hM
          | some ob0 =>
            simp only [hg] at hM
            split at hM; · cases hM
            rename_i restObs hRest
            simp only [Except.ok.injEq] at hM; subst obs
            obtain ⟨hOptR, hSafeR⟩ := ih restObs (fun x hx => hMemOs x (List.mem_cons_of_mem _ hx)) hRest
            obtain ⟨b0, hb0, hb0s⟩ := hMemOs o List.mem_cons_self
            obtain ⟨_, ob0', _, hob0', _, _, _, hOb0Safe, _⟩ := h2Comp b0 hb0
            rw [hb0s, hg, Option.some.injEq] at hob0'; subst ob0'
            refine ⟨by simp [List.mapM_cons, hg, hOptR, bind, Option.bind, pure], fun x hx => ?_⟩
            rcases List.mem_cons.mp hx with rfl | hxR
            · exact hOb0Safe
            · exact hSafeR x hxR
      obtain ⟨hOutBoxesMap, hOutBoxesSafe⟩ := hOutBoxesOpt
      -- Certify Step 3a (`hRq1`)
      let PInL (doneI : List SanitizedFuncInput) (rq : List (Var × BoxExpr)) : Prop :=
        (∀ b ∈ ap.spec.buffers, ∀ box, getBoxAssoc rq b.sym = some box →
          b.sym ∉ ap.spec.inputs ∧ b.constant.isNone = true ∧
          (∃ g ∈ ap.spec.funcs, ∃ inp ∈ g.inputs, inp.buffer = b.sym) ∧
          box.length = b.dims.length ∧ BoxSafe (OkVarWithOMV ap r curOMV2) box ∧ isBoundedBox box = true) ∧
        (∀ b ∈ ap.spec.buffers, ∀ prevBox, getBoxAssoc st2.reqInL b.sym = some prevBox →
          ∃ newBox, getBoxAssoc rq b.sym = some newBox ∧
            ∀ fnEnv env x, BoxStripSub fnEnv env x prevBox → BoxStripSub fnEnv env x newBox) ∧
        (∀ sinp ∈ doneI, ∀ inBuf, ap.spec.findBuffer? sinp.orig.buffer = some inBuf →
          inBuf.sym ∉ ap.spec.inputs → inBuf.constant.isNone = true →
          let rawIn := computeInputBounds sf.toFunc sinp.toFuncInput outBoxes
          rawIn.length = inBuf.dims.length ∧ isBoundedBox rawIn = true ∧
          ∃ rqBox, getBoxAssoc rq inBuf.sym = some rqBox ∧
            ∀ fnEnv env, BoxStripSub fnEnv env rawIn rqBox)
      have hRq1Inv : PInL sf.inputs rq1 := by
        refine foldlM_except_inv (P := PInL) sf.inputs st2.reqInL rq1
          ⟨hRqSafe2Init, fun _ _ pb hp => ⟨pb, hp, fun _ _ _ hx => hx⟩, by simp⟩ ?_ hRq1
        intro doneI sinp remI rqA rqB hSplitI ⟨hSafeI, hMonoI, hDoneI⟩ hStI
        have hsinpMem : sinp ∈ sf.inputs := by rw [hSplitI]; simp
        cases hfb : ap.spec.findBuffer? sinp.orig.buffer with | none => simp [hfb] at hStI | some inBuf =>
        simp only [hfb] at hStI
        have hInBufMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
        by_cases hInt : (!(inBuf.sym ∈ ap.spec.inputs) && inBuf.constant.isNone) = true
        · simp only [hInt, ↓reduceIte] at hStI
          have hni : inBuf.sym ∉ ap.spec.inputs := by
            simp only [Bool.and_eq_true, Bool.not_eq_true', decide_eq_false_iff_not] at hInt; exact hInt.1
          have hnc : inBuf.constant.isNone = true := (Bool.and_eq_true .. |>.mp hInt).2
          set rawIn := computeInputBounds sf.toFunc sinp.toFuncInput outBoxes
          by_cases hBad : (rawIn.length != inBuf.dims.length || !isBoundedBox rawIn) = true
          · simp [hBad] at hStI
          · simp only [hBad, Bool.false_eq_true, ↓reduceIte, Except.ok.injEq] at hStI; subst hStI
            have hRawLen : rawIn.length = inBuf.dims.length := by
              cases h0 : (rawIn.length != inBuf.dims.length) with | true => simp [h0] at hBad | false => exact bne_eq_false_iff_eq.mp h0
            have hRawBnd : isBoundedBox rawIn = true := by
              cases h0 : isBoundedBox rawIn with | true => rfl | false => simp [h0] at hBad
            have hRawSafe : BoxSafe (OkVarWithOMV ap r curOMV2) rawIn :=
              computeInputBounds_safe_withOMV ha hrLt hsfMem hsinpMem hOutBoxesSafe
            obtain ⟨hSafeB, hMonoStep, hNewRaw⟩ :=
              hUnionPresL st2.origMinVar? rqA inBuf rawIn hInBufMem.1 hni hnc
                ⟨sf.orig, hfMem, sinp.orig, (sanFunc_input_safe hsfr hsfMem hsinpMem).1, hInBufMem.2.symm⟩
                hSafeI hRawLen hRawSafe hRawBnd
            refine ⟨hSafeB, ?_, ?_⟩
            · intro b hb pb hpb
              obtain ⟨midB, hmid, hSub1⟩ := hMonoI b hb pb hpb
              obtain ⟨newB, hnew, hSub2⟩ := hMonoStep b hb midB hmid
              exact ⟨newB, hnew, fun fnEnv env x hx => hSub2 fnEnv env x (hSub1 fnEnv env x hx)⟩
            · intro x hx inB hinB hniX hncX
              rcases List.mem_append.mp hx with hxd | hx1
              · obtain ⟨hl, hb, midB, hmid, hSub1⟩ := hDoneI x hxd inB hinB hniX hncX
                have hinBMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hinB
                obtain ⟨newB, hnew, hSub2⟩ := hMonoStep inB hinBMem.1 midB hmid
                exact ⟨hl, hb, newB, hnew, fun fnEnv env => hSub2 fnEnv env _ (hSub1 fnEnv env)⟩
              · simp only [List.mem_singleton] at hx1; subst hx1
                rw [hfb, Option.some.injEq] at hinB; subst hinB
                obtain ⟨newB, hnew, hSub⟩ := hNewRaw
                exact ⟨hRawLen, hRawBnd, newB, hnew, hSub⟩
        · simp only [hInt, Bool.false_eq_true, ↓reduceIte, Except.ok.injEq] at hStI; subst hStI
          have hNotInt : ¬ (inBuf.sym ∉ ap.spec.inputs ∧ inBuf.constant.isNone = true) := by
            rintro ⟨hni, hnc⟩; simp [hni, hnc] at hInt
          refine ⟨hSafeI, hMonoI, fun x hx inB hinB hniX hncX => ?_⟩
          rcases List.mem_append.mp hx with hxd | hx1
          · exact hDoneI x hxd inB hinB hniX hncX
          · simp only [List.mem_singleton] at hx1; subst hx1
            rw [hfb, Option.some.injEq] at hinB; subst hinB
            exact absurd ⟨hniX, hncX⟩ hNotInt
      obtain ⟨hRq1Safe, hRq1Mono, hRq1Done⟩ := hRq1Inv
      -- Certify Step 3b (padded copy `reqInL2` in `hStep`)
      have hPadLift :
          stB.rawMap = st2.rawMap ∧ stB.curMap = st2.curMap ∧ stB.bufFolds = st2.bufFolds ∧
          stB.curShift = st2.curShift ∧ stB.origMinVar? = st2.origMinVar? ∧
          stB.nextVarId = st2.nextVarId ∧ stB.deferredFolds = st2.deferredFolds ∧
          (∀ b ∈ ap.spec.buffers, ∀ box, getBoxAssoc stB.reqInL b.sym = some box →
            b.sym ∉ ap.spec.inputs ∧ b.constant.isNone = true ∧
            (∃ g ∈ ap.spec.funcs, ∃ inp ∈ g.inputs, inp.buffer = b.sym) ∧
            box.length = b.dims.length ∧ BoxSafe (OkVarWithOMV ap r curOMV2) box ∧ isBoundedBox box = true) ∧
          (∀ b ∈ ap.spec.buffers, ∀ prevBox, getBoxAssoc rq1 b.sym = some prevBox →
            ∃ newBox, getBoxAssoc stB.reqInL b.sym = some newBox ∧
              ∀ fnEnv env x, BoxStripSub fnEnv env x prevBox → BoxStripSub fnEnv env x newBox) ∧
          (∀ copyOp o ob padInp padBuf,
            sf.orig.kind = .copy copyOp true → sf.orig.outputs = [o] → outBoxes = [ob] →
            sf.inputs[1]? = some padInp → ap.spec.findBuffer? padInp.orig.buffer = some padBuf →
            padBuf.sym ∉ ap.spec.inputs → padBuf.constant.isNone = true →
            ∃ rqPad, getBoxAssoc stB.reqInL padBuf.sym = some rqPad ∧
              ∀ fnEnv env, BoxStripSub fnEnv env (ob.take padBuf.dims.length) rqPad) := by
        cases hk : sf.orig.kind with
        | call _ _ _ =>
          simp only [hk, Except.ok.injEq] at hStep; subst stB
          exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, hRq1Safe,
            fun _ _ pb hp => ⟨pb, hp, fun _ _ _ hx => hx⟩, fun _ _ _ _ _ hck => by simp at hck⟩
        | copy copyOp isPadded =>
          cases isPadded with
          | false =>
            simp only [hk, Except.ok.injEq] at hStep; subst stB
            exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, hRq1Safe,
              fun _ _ pb hp => ⟨pb, hp, fun _ _ _ hx => hx⟩, fun _ _ _ _ _ hck => by simp at hck⟩
          | true =>
            cases hsi : sf.inputs with
            | nil =>
              simp only [hk, hsi, Except.ok.injEq] at hStep; subst stB
              exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, hRq1Safe,
                fun _ _ pb hp => ⟨pb, hp, fun _ _ _ hx => hx⟩, fun _ _ _ _ _ _ _ _ hget => by simp at hget⟩
            | cons s0 r0 =>
              cases r0 with
              | nil =>
                simp only [hk, hsi, Except.ok.injEq] at hStep; subst stB
                exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, hRq1Safe,
                  fun _ _ pb hp => ⟨pb, hp, fun _ _ _ hx => hx⟩, fun _ _ _ _ _ _ _ _ hget => by simp at hget⟩
              | cons padInp r1 =>
                cases r1 with
                | cons _ _ =>
                  simp only [hk, hsi, Except.ok.injEq] at hStep; subst stB
                  exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, hRq1Safe,
                    fun _ _ pb hp => ⟨pb, hp, fun _ _ _ hx => hx⟩, fun _ _ _ _ _ _ _ _ _ _ _ _ => by
                      have ⟨_, _, hPadS, _⟩ := hv.copy_struct sf.orig hfMem copyOp true hk
                      obtain ⟨_, _, _, _, _, hInLen, _⟩ := hPadS rfl
                      have hlen := hsfr.inputs_len sf hsfMem
                      rw [hsi, hInLen] at hlen; simp at hlen⟩
                | nil =>
                  cases hobL : outBoxes with
                  | nil =>
                    simp only [hk, hsi, hobL, Except.ok.injEq] at hStep; subst stB
                    exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, hRq1Safe,
                      fun _ _ pb hp => ⟨pb, hp, fun _ _ _ hx => hx⟩, fun _ _ _ _ _ _ _ h => by simp at h⟩
                  | cons ob rOB =>
                    cases rOB with
                    | cons _ _ =>
                      simp only [hk, hsi, hobL, Except.ok.injEq] at hStep; subst stB
                      exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, hRq1Safe,
                        fun _ _ pb hp => ⟨pb, hp, fun _ _ _ hx => hx⟩, fun _ _ _ _ _ _ _ h => by simp at h⟩
                    | nil =>
                      simp only [hk, hsi, hobL] at hStep
                      cases hfbP : ap.spec.findBuffer? padInp.orig.buffer with | none => simp [hfbP] at hStep | some padBuf =>
                      simp only [hfbP] at hStep
                      have hPadBufMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbP
                      by_cases hIntP : (!(padBuf.sym ∈ ap.spec.inputs) && padBuf.constant.isNone) = true
                      · simp only [hIntP, ↓reduceIte] at hStep
                        have hniP : padBuf.sym ∉ ap.spec.inputs := by
                          simp only [Bool.and_eq_true, Bool.not_eq_true', decide_eq_false_iff_not] at hIntP; exact hIntP.1
                        have hncP : padBuf.constant.isNone = true := (Bool.and_eq_true .. |>.mp hIntP).2
                        set padDemand := ob.take padBuf.dims.length
                        by_cases hBadP : (padDemand.length != padBuf.dims.length || !isBoundedBox padDemand) = true
                        · simp [hBadP] at hStep
                        · simp only [hBadP, Bool.false_eq_true, ↓reduceIte, Except.ok.injEq] at hStep; subst stB
                          have hPadLen : padDemand.length = padBuf.dims.length := by
                            cases h0 : (padDemand.length != padBuf.dims.length) with
                            | true => simp [h0] at hBadP | false => exact bne_eq_false_iff_eq.mp h0
                          have hPadBnd : isBoundedBox padDemand = true := by
                            cases h0 : isBoundedBox padDemand with | true => rfl | false => simp [h0] at hBadP
                          have hPadSafe : BoxSafe (OkVarWithOMV ap r curOMV2) padDemand :=
                            boxSafe_take (hOutBoxesSafe ob (by rw [hobL]; exact List.mem_cons_self)) _
                          obtain ⟨hSafe2, hMono2, hNew2⟩ :=
                            hUnionPresL st2.origMinVar? rq1 padBuf padDemand hPadBufMem.1 hniP hncP
                              ⟨sf.orig, hfMem, padInp.orig, (sanFunc_input_safe hsfr hsfMem (by rw [hsi]; simp)).1, hPadBufMem.2.symm⟩
                              hRq1Safe hPadLen hPadSafe hPadBnd
                          refine ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, hSafe2, hMono2, ?_⟩
                          intro _ _ ob' padInp' padBuf' _ _ hob' hgetP hfbP' _ _
                          simp only [List.cons.injEq, and_true] at hob'; subst hob'
                          simp only [List.getElem?_cons_succ, List.getElem?_cons_zero, Option.some.injEq] at hgetP
                          subst hgetP; rw [hfbP, Option.some.injEq] at hfbP'; subst hfbP'
                          exact hNew2
                      · simp only [hIntP, Bool.false_eq_true, ↓reduceIte, Except.ok.injEq] at hStep; subst stB
                        refine ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, hRq1Safe,
                          fun _ _ pb hp => ⟨pb, hp, fun _ _ _ hx => hx⟩, ?_⟩
                        intro _ _ _ padInp' padBuf' _ _ _ hgetP hfbP' hniP' hncP'
                        simp only [List.getElem?_cons_succ, List.getElem?_cons_zero, Option.some.injEq] at hgetP
                        subst hgetP; rw [hfbP, Option.some.injEq] at hfbP'; subst hfbP'
                        simp [hniP', hncP'] at hIntP
      obtain ⟨hBRaw, hBCur, hBBuf, hBSh, hBOmv, hBNxt, hBDef, hBRqSafe, hBRqMono, hBPadNew⟩ := hPadLift
      -- Helper: `st2.rawMap` / `st2.curMap` agree with `stA` on every buffer with `finPred done`
      have hAgreeDone2 : ∀ v, finPred done v →
          getBoxAssoc stB.rawMap v = getBoxAssoc stA.rawMap v ∧
          getBoxAssoc stB.curMap v = getBoxAssoc stA.curMap v := by
        intro v hvFin
        have hNotSf : ∀ o ∈ sf.orig.outputs, o.buffer ≠ v := fun o ho heq => hOutDisjDone o ho (heq ▸ hvFin)
        have h1 := hP1PresFin v (Or.inr (Or.inr hNotSf))
        have h2 := h2Pres v hNotSf
        exact ⟨by rw [hBRaw, h2Raw, h1.1], by rw [hBCur, h2.1, h1.2]⟩
      -- Assemble `PLF (done ++ [fid]) stB`
      dsimp only [PLF]
      rw [hBSh, hBNxt, hBOmv, hBRaw, hBCur, hBBuf, hBDef]
      refine ⟨le_trans hShA h2Sh, le_trans hNxtA h2Nxt, h2OmvR, h2Comp, ?_, h2Pres0, h2Cov, h2NS, h2DS,
        hBRqSafe, ?_, ?_, h2Unc, h2Buf, h2Def, h2SlM, h2SlS⟩
      · intro v hv'
        rw [h2Raw]
        have hCond : v ∈ ap.spec.outputs ∨ (∃ d, (v, d) ∈ ap.resolved.loopCrops r) ∨ ∀ o ∈ sf.orig.outputs, o.buffer ≠ v := by
          rcases hv' with h1 | h2 | h3
          · exact Or.inl h1
          · exact Or.inr (Or.inl h2)
          · exact Or.inr (Or.inr fun o ho heq => h3 ⟨fid, List.mem_append_right _ List.mem_cons_self, sf, hFindSf, o, ho, heq⟩)
        rw [(hP1PresFin v hCond).1]
        exact hPresRawA v (by
          rcases hv' with h1 | h2 | h3
          · exact Or.inl h1
          · exact Or.inr (Or.inl h2)
          · exact Or.inr (Or.inr fun h => h3 (let ⟨f', hf', sf', hfs, o', ho, he⟩ := h
              ⟨f', List.mem_append_left _ hf', sf', hfs, o', ho, he⟩)))
      · intro fid' hfid' sg hfs obs hobs
        rcases List.mem_append.mp hfid' with hInDone | hEqFid
        · have hMapEq : sg.orig.outputs.mapM (fun o => getBoxAssoc st2.curMap o.buffer) =
              sg.orig.outputs.mapM (fun o => getBoxAssoc stA.curMap o.buffer) :=
            mapM_option_congr fun o ho => by
              have hFinO : finPred done o.buffer := ⟨fid', hInDone, sg, hfs, o, ho, rfl⟩
              have := (hAgreeDone2 o.buffer hFinO).2; rw [hBCur] at this; exact this
          rw [hMapEq] at hobs
          obtain ⟨hInD, hPadD⟩ := hRqCovA fid' hInDone sg hfs obs hobs
          refine ⟨fun sinp hsinp inBuf hinBuf hni hnc => ?_,
            fun copyOp o ob padInp padBuf hk ho hob hgetP hfbP hniP hncP => ?_⟩
          · obtain ⟨hl, hb, rq0B, hrq0B, hSub0⟩ := hInD sinp hsinp inBuf hinBuf hni hnc
            have hInMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hinBuf
            obtain ⟨rq1B, hrq1B, hSub1⟩ := hRq1Mono inBuf hInMem.1 rq0B (h2Req ▸ hrq0B)
            obtain ⟨rq2B, hrq2B, hSub2⟩ := hBRqMono inBuf hInMem.1 rq1B hrq1B
            exact ⟨hl, hb, rq2B, hrq2B, fun fnEnv env => hSub2 fnEnv env _ (hSub1 fnEnv env _ (hSub0 fnEnv env))⟩
          · obtain ⟨rq0P, hrq0P, hSub0⟩ := hPadD copyOp o ob padInp padBuf hk ho hob hgetP hfbP hniP hncP
            have hPMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbP
            obtain ⟨rq1P, hrq1P, hSub1⟩ := hRq1Mono padBuf hPMem.1 rq0P (h2Req ▸ hrq0P)
            obtain ⟨rq2P, hrq2P, hSub2⟩ := hBRqMono padBuf hPMem.1 rq1P hrq1P
            exact ⟨rq2P, hrq2P, fun fnEnv env => hSub2 fnEnv env _ (hSub1 fnEnv env _ (hSub0 fnEnv env))⟩
        · simp only [List.mem_singleton] at hEqFid; subst hEqFid
          rw [hFindSf, Option.some.injEq] at hfs; subst hfs
          rw [hOutBoxesMap, Option.some.injEq] at hobs; subst hobs
          refine ⟨fun sinp hsinp inBuf hinBuf hni hnc => ?_, hBPadNew⟩
          obtain ⟨hl, hb, rq1B, hrq1B, hSub1⟩ := hRq1Done sinp hsinp inBuf hinBuf hni hnc
          have hInMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hinBuf
          obtain ⟨rq2B, hrq2B, hSub2⟩ := hBRqMono inBuf hInMem.1 rq1B hrq1B
          exact ⟨hl, hb, rq2B, hrq2B, fun fnEnv env => hSub2 fnEnv env _ (hSub1 fnEnv env)⟩
      · intro fid' hfid' sf' hfsf' o' ho' hno hnt b' pRaw rawB hfb' hpRaw hrawB fidG hfidG sg hfsG obs hobs
        have hFinB' : finPred (done ++ [fid]) b'.sym :=
          ⟨fid', hfid', sf', hfsf', o', ho', ((findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb').2.symm⟩
        rcases List.mem_append.mp hfidG with hGInDone | hGEqFid
        · have hMapEq : sg.orig.outputs.mapM (fun o => getBoxAssoc st2.curMap o.buffer) =
              sg.orig.outputs.mapM (fun o => getBoxAssoc stA.curMap o.buffer) :=
            mapM_option_congr fun o ho => by
              have hFinO : finPred done o.buffer := ⟨fidG, hGInDone, sg, hfsG, o, ho, rfl⟩
              have := (hAgreeDone2 o.buffer hFinO).2; rw [hBCur] at this; exact this
          rw [hMapEq] at hobs
          rcases List.mem_append.mp hfid' with hFInDone | hFEqFid
          · have hRawEqA : getBoxAssoc st2.rawMap o'.buffer = getBoxAssoc stA.rawMap o'.buffer := by
              have := (hAgreeDone2 o'.buffer ⟨fid', hFInDone, sf', hfsf', o', ho', rfl⟩).1
              rw [hBRaw] at this; exact this
            rw [hRawEqA] at hrawB
            exact hOutCovA fid' hFInDone sf' hfsf' o' ho' hno hnt b' pRaw rawB hfb' hpRaw hrawB fidG hGInDone sg hfsG obs hobs
          · simp only [List.mem_singleton] at hFEqFid; subst hFEqFid
            rw [hFindSf, Option.some.injEq] at hfsf'; subst hfsf'
            rw [h2Raw] at hrawB
            have hb'Mem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb'
            have hNotInB' : b'.sym ∉ ap.spec.inputs := fun hi =>
              let ⟨_, _, _, hNoP⟩ := hv.inputs_valid b'.sym hi
              hNoP sf.orig hfMem o' ho' hb'Mem.2.symm
            have hNotConstB' : b'.constant.isNone = true := by
              cases hC : b'.constant with
              | none => rfl
              | some _ =>
                exact absurd hb'Mem.2.symm
                  ((hv.buffers_disjoint_args_lets b' hb'Mem.1).2.2 (by simp [hC]) sf.orig hfMem o' ho')
            obtain ⟨hInG, hPadG⟩ := hRqCovA fidG hGInDone sg hfsG obs hobs
            refine ⟨fun sinp hsinp hEqSym => ?_, fun copyOp oG ob padInp hk hoG hob hgetP hEqSym fnEnv env => ?_⟩
            · have hfbIn : ap.spec.findBuffer? sinp.orig.buffer = some b' := by rw [hEqSym, hb'Mem.2]; exact hfb'
              obtain ⟨hLenIn, hBndIn, rqB, hrqB, hStrip⟩ := hInG sinp hsinp b' hfbIn hNotInB' hNotConstB'
              refine ⟨hLenIn, hBndIn, fun fnEnv env => ?_⟩
              exact hReq1Fin o' ho' hno hnt b' pRaw rawB hfb' hpRaw hrawB rqB _ (hb'Mem.2 ▸ hrqB)
                fnEnv env (hStrip fnEnv env)
            · have hfbPad : ap.spec.findBuffer? padInp.orig.buffer = some b' := by rw [hEqSym, hb'Mem.2]; exact hfb'
              obtain ⟨rqP, hrqP, hStrip⟩ := hPadG copyOp oG ob padInp b' hk hoG hob hgetP hfbPad hNotInB' hNotConstB'
              exact hReq1Fin o' ho' hno hnt b' pRaw rawB hfb' hpRaw hrawB rqP _ (hb'Mem.2 ▸ hrqP)
                fnEnv env (hStrip fnEnv env)
        · simp only [List.mem_singleton] at hGEqFid; subst hGEqFid
          rw [hFindSf, Option.some.injEq] at hfsG; subst hfsG
          refine ⟨fun sinp hsinp hEqSym => absurd (hEqSym ▸ hFinB') (hInputNotDoneOrSelf sinp hsinp),
            fun _ _ _ padInp _ _ _ hgetP hEqSym =>
              absurd (hEqSym ▸ hFinB') (hInputNotDoneOrSelf padInp (List.mem_of_getElem? hgetP))⟩
    -- 4. Wrap up: flush deferred folds, certify `finalLoopBounds`, and build `PrevBufFoldsInv`!
    obtain ⟨hShFin, hNxtFin, hOmvRngFin, hCompFin, hPresRawFin, hPresCurFin, hCovFin, hNoSlFin, hDescSlFin,
            _, _, hOutCovFin, hUnconsFin, hBufFin, hDefFin, hSlMonoFin, hSlSrcFin⟩ := hPLFFin
    set bufFoldsFinal :=
      if !st1.dataParallel then
        st1.deferredFolds.foldl (fun bfs (sym, d, ff) =>
          match findBufFoldList? bfs sym with
          | some bf =>
            if ((bf.foldFactors[d]?).bind id).isNone && bf.slideInfo?.isNone then
              setDimFoldList bfs sym d ⟨ff, ff, r⟩
            else bfs
          | none => bfs) st1.bufFolds
      else st1.bufFolds
    set finalLB : IntervalExpr :=
      if st1.curShift > 0 then
        ⟨origLB.min.map (fun m => .sub m (.const st1.curShift)), origLB.max⟩
      else origLB
    set sfi : ScopeFoldInfo :=
      { ref := r, origLoopBounds := origLB, loopBounds := finalLB, origMinVar? := st1.origMinVar?,
        dataParallel := st1.dataParallel, rawBounds := st1.rawMap, curBounds := st1.curMap }
    have hBufFinal : LoopBufFoldsInv ap sa origLB ancOMV prevSfiAt prevRawAt prevOmvsAt
        st1.rawMap st1.curMap st1.curShift st1.origMinVar? (finPred (ap.resolved.loopFuncs r)) bufFoldsFinal := by
      dsimp only [bufFoldsFinal]
      split
      · exact flushDeferredFolds_props ha hr1 hrLt hFindSa hLvEq hBufFin hDefFin
      · exact hBufFin
    have hFlushSl : ∀ v, (findBufFoldList? bufFoldsFinal v).bind (·.slideInfo?) =
        (findBufFoldList? st1.bufFolds v).bind (·.slideInfo?) := by
      dsimp only [bufFoldsFinal]
      split
      · exact (flushDeferredFolds_slideInfo (hBufFin.1 ▸ hv.buf_syms_nodup) r st1.deferredFolds).2
      · intro _; rfl
    have hSlMonoFinal : ∀ v bf0 si, findBufFoldList? bufFolds0 v = some bf0 → bf0.slideInfo? = some si →
        ∃ bf1, findBufFoldList? bufFoldsFinal v = some bf1 ∧ bf1.slideInfo? = some si := by
      intro v bf0 si hF0 hS0
      obtain ⟨bf1, hF1, hS1⟩ := hSlMonoFin v bf0 si hF0 hS0
      have hEq := hFlushSl v
      rw [hF1, Option.bind_some, hS1] at hEq
      cases hFF : findBufFoldList? bufFoldsFinal v with
      | none => simp [hFF] at hEq
      | some bfF => rw [hFF, Option.bind_some] at hEq; exact ⟨bfF, rfl, hEq⟩
    have hSlSrcFinal : ∀ v bf1 si, findBufFoldList? bufFoldsFinal v = some bf1 → bf1.slideInfo? = some si →
        (∃ bf0, findBufFoldList? bufFolds0 v = some bf0 ∧ bf0.slideInfo? = some si) ∨ si.loopRef = r := by
      intro v bf1 si hF1 hS1
      have hEq := hFlushSl v
      rw [hF1, Option.bind_some, hS1] at hEq
      cases hFS : findBufFoldList? st1.bufFolds v with
      | none => simp [hFS] at hEq
      | some bfS => rw [hFS, Option.bind_some] at hEq; exact hSlSrcFin v bfS si hFS hEq.symm
    -- Certify `finalLB`
    have hOrigEndpoints : ∃ oMin oMax, origLB = ⟨some oMin, some oMax⟩ := by
      rcases origLB with ⟨m?, M?⟩
      simp only [isBoundedInterval, Bool.and_eq_true, Option.isSome_iff_exists] at hOrigBnd
      rcases hOrigBnd with ⟨⟨oMin, rfl⟩, ⟨oMax, rfl⟩⟩; exact ⟨oMin, oMax, rfl⟩
    obtain ⟨oMin, oMax, hOrigEqLB⟩ := hOrigEndpoints
    have hFinalLBSafe : IntervalSafe (OkVarWithOMV ap par ancOMV) finalLB := by
      dsimp only [finalLB]; split
      · rw [hOrigEqLB] at hOrigSafe ⊢
        refine ⟨fun e he => ?_, hOrigSafe.2⟩
        simp only [Option.map_some, Option.some.injEq] at he; subst he
        have hMS := hOrigSafe.1 oMin rfl
        exact ⟨by simp [Expr.sub, isPureExpr, hMS.1],
               by simp [Expr.sub, exprHasNoBufField, hMS.2.1],
               fun v hvm => by simp [Expr.sub, exprMentionsVar] at hvm; exact hMS.2.2 v hvm⟩
      · exact hOrigSafe
    have hFinalLBBnd : isBoundedInterval finalLB = true := by
      dsimp only [finalLB]; split
      · rw [hOrigEqLB]; rfl
      · exact hOrigBnd
    have hOrigToFinal : ∀ fnEnv env oLo oHi,
        evalPureInterval fnEnv env origLB = .ok (some oLo, some oHi) →
        ∃ lLo, evalPureInterval fnEnv env finalLB = .ok (some lLo, some oHi) ∧ lLo ≤ oLo := by
      intro fnEnv env oLo oHi hEvO
      dsimp only [finalLB]; split
      · rw [hOrigEqLB] at hEvO ⊢
        rw [evalPureInterval_iff] at hEvO
        dsimp only [OptEndpointEval] at hEvO
        obtain ⟨hEv1, hEv2⟩ := hEvO
        refine ⟨oLo - st1.curShift, ?_, by omega⟩
        rw [evalPureInterval_iff]; dsimp only [OptEndpointEval]
        refine ⟨?_, hEv2⟩
        simp only [Option.map_some, Expr.sub]
        rw [evalPureInt_binOp rfl hEv1 (evalPureInt_const fnEnv env st1.curShift)]; rfl
      · exact ⟨oLo, hEvO, le_rfl⟩
    have hFinalToOrig : ∀ fnEnv env lLo lHi,
        evalPureInterval fnEnv env finalLB = .ok (some lLo, some lHi) →
        ∃ oLo, evalPureInterval fnEnv env origLB = .ok (some oLo, some lHi) ∧ lLo ≤ oLo := by
      intro fnEnv env lLo lHi hEvF
      dsimp only [finalLB] at hEvF; split at hEvF
      · rw [hOrigEqLB] at hEvF ⊢
        rw [evalPureInterval_iff] at hEvF
        dsimp only [OptEndpointEval] at hEvF
        obtain ⟨hEv1, hEv2⟩ := hEvF
        obtain ⟨oLo, k, hEvO1, hEvK, hEqSub⟩ := evalPureInt_binOp_inv (Or.inr (Or.inl rfl)) rfl hEv1
        rw [evalPureInt_const, Except.ok.injEq] at hEvK; subst k
        simp only [evalIntBinOp] at hEqSub
        refine ⟨oLo, ?_, by omega⟩
        rw [evalPureInterval_iff]; exact ⟨hEvO1, hEv2⟩
      · exact ⟨lLo, hEvF, le_rfl⟩
    -- Assemble all conclusions of `slideAndFoldOneLoop_props`
    refine ⟨rfl, hNxtFin, hOmvRngFin, hOrigSafe, hOrigBnd, hFinalLBSafe, hFinalLBBnd,
      hOrigToFinal, hFinalToOrig, ?_, hCompFin, ?_, hSlMonoFinal, hSlSrcFinal, ?_⟩
    · intro buf dim hCrop pCur piv hpCur hpiv fnEnv env lbLo lbHi hEvLB
      obtain ⟨oLo, hEvO, hLe⟩ := hFinalToOrig fnEnv env lbLo lbHi hEvLB
      obtain ⟨pLo, pHi, hEvP, hSub⟩ := hOrigCov buf dim hCrop pCur piv hpCur hpiv fnEnv env oLo lbHi hEvO
      exact ⟨pLo, pHi, hEvP, optIntervalSubset_trans hSub (Or.inr ⟨by simp [hLe], by simp⟩)⟩
    · intro b hb pRaw pCur rawB curB hpR hpC hRawB hCurB
      refine ⟨fun hni fnEnv env => hCovFin b hb hni pRaw pCur rawB curB hpR hpC hRawB hCurB fnEnv env,
        ?_, ?_, ?_, ?_, ?_⟩
      · intro dim hdim
        obtain ⟨pR', pRIv, hpR', hGetR, hR0Eq⟩ := hRaw0Tiled b.sym dim hdim
        obtain ⟨pC', pCIv, hpC', hGetC, hC0Eq⟩ := hCur0Tiled b.sym dim hdim
        rw [hpR, Option.some.injEq] at hpR'; subst pR'
        rw [hpC, Option.some.injEq] at hpC'; subst pC'
        have hKeepR := hPresRawFin b.sym (Or.inr (Or.inl ⟨dim, hdim⟩))
        have hKeepC := hPresCurFin b.sym (Or.inr (Or.inl ⟨dim, hdim⟩))
        rw [hKeepR, hR0Eq, Option.some.injEq] at hRawB; subst rawB
        rw [hKeepC, hC0Eq, Option.some.injEq] at hCurB; subst curB
        exact ⟨pRIv, pCIv, hGetR, hGetC, rfl, rfl⟩
      · intro hNotTiled
        refine ⟨fun hCond => ?_, fun hNotOut hNotConst hUnc =>
          hUnconsFin b hb hNotOut hNotConst hNotTiled hUnc pRaw pCur rawB curB hpR hpC hRawB hCurB⟩
        have hDisj : b.sym ∈ ap.spec.outputs ∨ (∃ d, (b.sym, d) ∈ ap.resolved.loopCrops r) ∨
            ¬ finPred (ap.resolved.loopFuncs r) b.sym := by
          rcases hCond with hOut | hNoProd
          · exact Or.inl hOut
          · refine Or.inr (Or.inr fun ⟨fid, hfid, sf, hfsf, o, ho, heq⟩ => ?_)
            have hsfMem := List.mem_of_find?_eq_some hfsf
            have hsfId : sf.orig.id = fid := beq_iff_eq.mp (List.find?_some (p := fun (s : SanitizedFunc) => s.orig.id == fid) hfsf)
            have hfMem := (ha.sanFuncs_props sf hsfMem).1
            have hProd : ap.spec.findProducer? b.sym = some sf.orig :=
              (findProducer?_some_iff hv.all_out_bufs_nodup).mpr ⟨hfMem, o, ho, heq⟩
            rw [hLFEq, List.mem_filter] at hfid
            exact hNoProd sf.orig hProd
              ((LoopNest.isAncestor_iff_Ancestor hv.tree_wf (hv.func_scopes_valid sf.orig hfMem).2.1).mp (hsfId ▸ hfid.2))
        rw [hPresRawFin b.sym hDisj, hRaw0Pres b.sym hNotTiled, hpR, Option.some.injEq] at hRawB
        rw [hPresCurFin b.sym hDisj, hCur0Pres b.sym hNotTiled, hpC, Option.some.injEq] at hCurB
        exact ⟨hRawB.symm, hCurB.symm⟩
      · intro _ hNotOut _ hNotTiled f hProd hAncF sg hsgMem hsgInLF outBoxes hOutM
        obtain ⟨hfMem, o, ho, hoEq⟩ := (findProducer?_some_iff hv.all_out_bufs_nodup).mp hProd
        have hfInLF : f.id ∈ ap.resolved.loopFuncs r := by
          rw [hLFEq, List.mem_filter]
          exact ⟨hv.order_mem f hfMem,
            (LoopNest.isAncestor_iff_Ancestor hv.tree_wf (hv.func_scopes_valid f hfMem).2.1).mpr hAncF⟩
        obtain ⟨sf', hFindSf', hsf'Orig⟩ := ha.sanFuncs_complete f hfMem
        have hFindSg : ap.findSanFunc? sg.orig.id = some sg := by
          unfold AnalyzedPipeline.findSanFunc?
          refine (List.find?_eq_some_iff_append (p := fun (s : SanitizedFunc) => s.orig.id == sg.orig.id)).mpr
            ⟨beq_self_eq_true _, ?_⟩
          obtain ⟨pre, suf, hSp⟩ := List.append_of_mem hsgMem
          refine ⟨pre, suf, hSp, fun y hy => ?_⟩
          have hnd := ha.sanFuncs_nodup
          rw [hSp, List.map_append, List.map_cons, List.nodup_append] at hnd
          have hne : y.orig.id ≠ sg.orig.id := fun he =>
            hnd.2.2 y.orig.id (List.mem_map.mpr ⟨y, hy, rfl⟩) sg.orig.id List.mem_cons_self he
          simp [beq_false_of_ne hne]
        have hfb : ap.spec.findBuffer? o.buffer = some b :=
          (findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hb, hoEq.symm⟩
        exact hOutCovFin f.id hfInLF sf' hFindSf' o (hsf'Orig ▸ ho) (hoEq ▸ hNotOut)
          (fun d => hoEq ▸ hNotTiled d) b pRaw rawB hfb (hoEq ▸ hpR) (hoEq ▸ hRawB)
          sg.orig.id hsgInLF sg hFindSg outBoxes hOutM
      · intro hNoSl
        have hNoSlSt1 : ∀ bf si, findBufFoldList? st1.bufFolds b.sym = some bf → bf.slideInfo? = some si →
            ¬ ap.spec.loops.Ancestor si.loopRef r := by
          intro bf si hF hS
          have hEq := hFlushSl b.sym
          rw [hF, Option.bind_some, hS] at hEq
          cases hFF : findBufFoldList? bufFoldsFinal b.sym with
          | none => simp [hFF] at hEq
          | some bfF => rw [hFF, Option.bind_some] at hEq; exact hNoSl bfF si hFF hEq
        have hEq := hNoSlFin b hb hNoSlSt1
        rw [hCurB, hRawB, Option.some.injEq] at hEq; exact hEq
      · intro hni bf0 si0 hF0 hS0 hAncR fnEnv env eR ePC eC hER hEPC hEC c
        exact hDescSlFin b hb hni bf0 si0 hF0 hS0 hAncR pCur rawB curB hpC hRawB hCurB fnEnv env eR ePC eC hER hEPC hEC c
    · intro hPrevOmvPar
      set curOMV := match st1.origMinVar? with | some mv => (r, mv) :: ancOMV | none => ancOMV
      set sfiAt' : LoopRef → Option ScopeFoldInfo := fun k => if k == r then some sfi else prevSfiAt k
      set rawAt' : LoopRef → Var → Option BoxExpr := fun k v => if k == r then getBoxAssoc sfi.rawBounds v else prevRawAt k v
      set omvsAt' : LoopRef → List (LoopRef × Var) := fun k => if k == r then curOMV else if k == par then ancOMV else prevOmvsAt k
      have hOmvsLt : ∀ k, k < r → omvsAt' k = prevOmvsAt k := by
        intro k hlt
        have hne : (k == r) = false := beq_false_of_ne (Nat.ne_of_lt hlt)
        dsimp only [omvsAt']; rw [hne]; simp only [Bool.false_eq_true, ↓reduceIte]
        by_cases hkp : (k == par) = true
        · simp only [hkp, ↓reduceIte]; exact (hPrevOmvPar k hlt (beq_iff_eq.mp hkp)).symm
        · simp only [hkp, Bool.false_eq_true, ↓reduceIte]
      have hRawLt : ∀ k v, k < r → rawAt' k v = prevRawAt k v := by
        intro k v hlt; dsimp only [rawAt']; rw [beq_false_of_ne (Nat.ne_of_lt hlt)]; rfl
      have hSfiLt : ∀ k, k < r → sfiAt' k = prevSfiAt k := by
        intro k hlt; dsimp only [sfiAt']; rw [beq_false_of_ne (Nat.ne_of_lt hlt)]; rfl
      refine ⟨hBufFinal.1, fun b hb => ?_⟩
      obtain ⟨bf, hF, hSym, hLen, hExt, hNoProd, hFolds, hSlide⟩ := hBufFinal.2 b hb
      refine ⟨bf, hF, hSym, hLen, hExt, hNoProd, fun d fi hFi => ?_, fun si hSi => ?_⟩
      · obtain ⟨h1, h2, hDFlt, hDFeq, hAncSi⟩ := hFolds d fi hFi
        refine ⟨h1, h2, ?_, hAncSi⟩
        by_cases hlt : fi.loopRef < r
        · have hDF := hDFlt hlt
          unfold DimFoldValidAt at hDF ⊢
          rw [hRawLt fi.loopRef b.sym hlt, hOmvsLt fi.loopRef hlt]
          exact hDF
        · have hEqR : fi.loopRef = r := by dsimp [LoopRef] at *; omega
          have hDF := (hDFeq hEqR).2
          unfold DimFoldValidAt at hDF ⊢
          rw [hEqR] at hDF ⊢; dsimp only [rawAt', omvsAt']
          simp only [beq_self_eq_true, ↓reduceIte]; exact hDF
      · obtain ⟨h1, h2, hSVlt, hSVeq⟩ := hSlide si hSi
        refine ⟨h1, h2, ?_⟩
        by_cases hlt : si.loopRef < r
        · have hSV := hSVlt hlt
          have hSiNe0 : si.loopRef ≠ 0 := Nat.ne_of_gt h1
          have hParSiLt : ap.spec.loops.parentOf si.loopRef < r :=
            Nat.lt_trans (LoopNest.parentOf_lt hv.tree_wf hSiNe0 (Nat.lt_trans hlt hrLt)) hlt
          unfold SlideValidAt at hSV ⊢
          rw [hSfiLt si.loopRef hlt, hOmvsLt (ap.spec.loops.parentOf si.loopRef) hParSiLt]
          exact hSV
        · have hEqR : si.loopRef = r := by dsimp [LoopRef] at *; omega
          have hPend := (hSVeq hEqR).2
          unfold SlideValidAt
          rw [hEqR]
          have hParNeR : (par == r) = false := beq_false_of_ne (Nat.ne_of_lt hParLt)
          dsimp only [sfiAt', omvsAt']
          simp only [beq_self_eq_true, ↓reduceIte]
          have hAncFresh : ∀ p ∈ ancOMV, ap.nextVarId ≤ p.2.id := fun p hp => (hAncRange p hp).1
          have hAncNeR : ∀ p ∈ ancOMV, p.1 ≠ r := fun p hp => Nat.ne_of_lt (hAncLtR p hp)
          have hMvFresh : ∀ mv, st1.origMinVar? = some mv → ap.nextVarId ≤ mv.id ∧ ∀ p ∈ ancOMV, p.2 ≠ mv := by
            intro mv hmv
            have hR := hOmvRngFin mv hmv
            refine ⟨le_trans hNxt0Ge hR.1, fun p hp heq => ?_⟩
            have hPR := hAncRange p hp
            rw [heq] at hPR; omega
          have hAncLtNext : ∀ mv, st1.origMinVar? = some mv → ∀ p ∈ ancOMV, p.2.id < mv.id := by
            intro mv hmv p hp
            have hR := hOmvRngFin mv hmv
            have hPR := hAncRange p hp
            omega
          have hClauses := slidePending_to_valid_clauses ha hr1 hrLt hLvEq hAncFresh hAncNeR hShFin
            hMvFresh hOrigSafe hAncLtNext hPend
          refine ⟨hr1, hrLt, hPend.1, hPend.2.1, hPend.2.2.1, hPend.2.2.2.1, ?_⟩
          intro sa' sfi' rawB curB hSa' hSfi' hRaw hCur
          rw [hFindSa, Option.some.injEq] at hSa'; subst sa'
          simp only [Option.some.injEq] at hSfi'; subst sfi'
          obtain ⟨hOth, rawD, curD, hGD1, hGD2, hMain⟩ := hClauses rawB curB hRaw hCur
          refine ⟨hOth, rawD, curD, hGD1, hGD2, ?_⟩
          intro fnEnv parEnv stepVal lbLo lbHi hParEnv hEvSt hStPos hEvLB
          have hParEnv' : IntEnvWithOMV ap par ancOMV parEnv := by
            simpa only [par, hParNeR, beq_self_eq_true, Bool.false_eq_true, ↓reduceIte] using hParEnv
          have hM := hMain fnEnv parEnv stepVal lbLo lbHi hParEnv' hEvSt hStPos hEvLB
          dsimp only [slideBaseEnv, sfi] at hM ⊢
          cases hO : st1.origMinVar? <;> rw [hO] at hM <;> exact hM

/-! ### All-Loops & User Fold-Factor Certification (`slideAndFold_valid`) -/

/-- Ancestor `origMinVar` list computed from a `ScopeFoldInfo` list at scope `k`. -/
def omvsOf (ap : AnalyzedPipeline) (sfs : List ScopeFoldInfo) (k : LoopRef) : List (LoopRef × Var) :=
  sfs.filterMap fun s =>
    if ap.spec.loops.isAncestor s.ref k then s.origMinVar?.map (s.ref, ·) else none

theorem okVarWithOMV_of_mem_sub {ap : AnalyzedPipeline} {r : LoopRef} {omvs₁ omvs₂ : List (LoopRef × Var)}
    (hSub : ∀ p, p ∈ omvs₁ → p ∈ omvs₂) {v : Var} :
    OkVarWithOMV ap r omvs₁ v → OkVarWithOMV ap r omvs₂ v :=
  okVarWithOMV_mono (LoopNest.Ancestor.refl _) hSub

theorem intEnvWithOMV_of_mem_sub {ap : AnalyzedPipeline} {r : LoopRef} {omvs₁ omvs₂ : List (LoopRef × Var)}
    (hSub : ∀ p, p ∈ omvs₂ → p ∈ omvs₁) {env : Env} :
    IntEnvWithOMV ap r omvs₁ env → IntEnvWithOMV ap r omvs₂ env := by
  intro ⟨h1, h2, h3, h4⟩
  exact ⟨h1, h2, h3, fun a mv hm hAnc => h4 a mv (hSub (a, mv) hm) hAnc⟩

theorem range_split_eq {n : Nat} {done rem : List Nat} {i : Nat}
    (h : List.range n = done ++ i :: rem) :
    i = done.length ∧ i < n := by
  have hLen := congrArg List.length h
  simp only [List.length_range, List.length_append, List.length_cons] at hLen
  have hlt : done.length < n := by omega
  have hGet := congrArg (fun l => l[done.length]?) h
  rw [List.getElem?_range hlt] at hGet
  simp only [List.getElem?_append_right le_rfl, Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hGet
  exact ⟨hGet.symm, hGet.symm ▸ hlt⟩

private theorem nodup_getElem_eq {α : Type} :
    ∀ {xs : List α}, xs.Nodup →
      ∀ {i j : Nat} (hi : i < xs.length) (hj : j < xs.length), xs[i] = xs[j] → i = j
  | [], _, _, _, hi, _, _ => by simp at hi
  | x :: rest, hnd, 0, 0, _, _, _ => rfl
  | x :: rest, hnd, 0, j + 1, _, hj, heq => by
    simp only [List.nodup_cons] at hnd
    simp only [List.getElem_cons_zero, List.getElem_cons_succ] at heq
    exact absurd (heq ▸ List.getElem_mem (Nat.lt_of_succ_lt_succ hj)) hnd.1
  | x :: rest, hnd, i + 1, 0, hi, _, heq => by
    simp only [List.nodup_cons] at hnd
    simp only [List.getElem_cons_zero, List.getElem_cons_succ] at heq
    exact absurd (heq.symm ▸ List.getElem_mem (Nat.lt_of_succ_lt_succ hi)) hnd.1
  | _ :: rest, hnd, i + 1, j + 1, hi, hj, heq => by
    simp only [List.nodup_cons] at hnd
    simp only [List.getElem_cons_succ] at heq
    exact congrArg Nat.succ (nodup_getElem_eq hnd.2 (Nat.lt_of_succ_lt_succ hi) (Nat.lt_of_succ_lt_succ hj) heq)

theorem sfs_find?_of_refs {sfs : List ScopeFoldInfo}
    (hRefs : ∀ k < sfs.length, ∃ sfi, sfs[k]? = some sfi ∧ sfi.ref = k + 1) :
    (∀ k < sfs.length, ∀ sfi, sfs[k]? = some sfi → sfs.find? (fun s => s.ref == k + 1) = some sfi) ∧
    (∀ r, r = 0 ∨ sfs.length < r → sfs.find? (fun s => s.ref == r) = none) := by
  have hNodup : (sfs.map (·.ref)).Nodup := by
    rw [List.nodup_iff_pairwise_ne, List.pairwise_iff_getElem]
    intro i j hi hj hij heq
    simp only [List.length_map] at hi hj
    simp only [List.getElem_map] at heq
    obtain ⟨si, hsi, hri⟩ := hRefs i hi
    obtain ⟨sj, hsj, hrj⟩ := hRefs j hj
    rw [List.getElem?_eq_getElem hi, Option.some.injEq] at hsi; subst si
    rw [List.getElem?_eq_getElem hj, Option.some.injEq] at hsj; subst sj
    dsimp [LoopRef] at hri hrj heq; omega
  constructor
  · intro k hk sfi hget
    obtain ⟨sfi', hget', hRef⟩ := hRefs k hk
    rw [hget, Option.some.injEq] at hget'; subst sfi'
    refine (List.find?_eq_some_iff_append (p := fun (s : ScopeFoldInfo) => s.ref == k + 1)).mpr ⟨by simp [hRef], ?_⟩
    have hSplit : sfs = sfs.take k ++ sfi :: sfs.drop (k + 1) := by
      have h1 := (List.take_append_drop k sfs).symm
      rw [List.drop_eq_getElem_cons hk] at h1
      rw [List.getElem?_eq_getElem hk, Option.some.injEq] at hget
      rw [hget] at h1; exact h1
    refine ⟨sfs.take k, sfs.drop (k + 1), hSplit, fun y hy => ?_⟩
    rw [hSplit, List.map_append, List.map_cons, List.nodup_append] at hNodup
    have hne : y.ref ≠ sfi.ref := fun he =>
      hNodup.2.2 y.ref (List.mem_map.mpr ⟨y, hy, rfl⟩) sfi.ref List.mem_cons_self he
    rw [hRef] at hne; simp [beq_false_of_ne hne]
  · intro r hr
    rw [List.find?_eq_none]
    intro s hs
    obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hs
    obtain ⟨s', hget', hRef'⟩ := hRefs k hk
    rw [List.getElem?_eq_getElem hk, hgk, Option.some.injEq] at hget'; subst s'
    have hne : s.ref ≠ r := by dsimp [LoopRef] at *; rcases hr with rfl | hgt <;> omega
    simp [beq_false_of_ne hne]

theorem mem_omvsOf_iff {ap : AnalyzedPipeline} {sfs : List ScopeFoldInfo} {k : LoopRef} {p : LoopRef × Var} :
    p ∈ omvsOf ap sfs k ↔
      ∃ s ∈ sfs, ap.spec.loops.isAncestor s.ref k = true ∧ s.origMinVar? = some p.2 ∧ p.1 = s.ref := by
  unfold omvsOf
  rw [List.mem_filterMap]
  constructor
  · rintro ⟨s, hs, hEq⟩
    by_cases hA : ap.spec.loops.isAncestor s.ref k = true
    · simp only [hA, ↓reduceIte] at hEq
      cases ho : s.origMinVar? with
      | none => simp [ho] at hEq
      | some mv =>
        simp only [ho, Option.map_some, Option.some.injEq] at hEq
        subst p; exact ⟨s, hs, hA, ho, rfl⟩
    · simp [hA] at hEq
  · rintro ⟨s, hs, hA, ho, h1⟩
    refine ⟨s, hs, ?_⟩
    simp only [hA, ↓reduceIte, ho, Option.map_some, Option.some.injEq]
    rcases p with ⟨a, mv⟩; dsimp only at h1; subst h1; rfl

theorem isAlwaysIntVar_lt_next {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap) {r : LoopRef} {omvs : List (LoopRef × Var)} {nxt : Nat}
    (hNxtGe : ap.nextVarId ≤ nxt)
    (hOmvLt : ∀ p ∈ omvs, p.2.id < nxt)
    {v : Var} (hvAI : isAlwaysIntVar ap r omvs v = true) :
    v.id < nxt := by
  have hspec := ha.spec_eq; have hv := ha.resolved_valid; subst hspec
  unfold isAlwaysIntVar at hvAI
  simp only [Bool.or_eq_true, decide_eq_true_eq, List.any_eq_true, List.mem_range, Bool.and_eq_true, beq_iff_eq] at hvAI
  have hResLe : ap.resolved.nextVarId ≤ ap.nextVarId :=
    le_trans (ha.san_init ▸ ha.san_wf.init_le) ha.san_next_le
  rcases hvAI with ((⟨hArg, _⟩ | ⟨p, hp, hpEq⟩) | ⟨i, hi, _, hLv⟩) | ⟨p, hp, _, hpEq⟩
  · have := mem_args_le_specMaxVarId hArg
    have hSz : 1 ≤ ap.spec.loops.size := by unfold LoopNest.size; omega
    have := hv.nextVarId_eq; omega
  · subst hpEq
    have := (ha.san_wf.repl_bounds p hp).2
    have := ha.san_next_le; omega
  · subst hLv
    have hlt : i + 1 < ap.spec.loops.size := by unfold LoopNest.size at *; omega
    rw [hv.loopVar_eq (i + 1) hlt]
    have := hv.nextVarId_eq; dsimp only; omega
  · subst hpEq; exact hOmvLt p hp

/-- Certify `slideAndFoldAllLoops` across all non-root loops `1 .. spec.loops.size - 1`. -/
theorem slideAndFoldAllLoops_props {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap)
    {bufFolds0 : List BufferFoldInfo} {nextVarId0 : Nat}
    {sfs : List ScopeFoldInfo} {bufFoldsFinal : List BufferFoldInfo} {nextVarIdFinal : Nat}
    (hNxt0Ge : ap.nextVarId ≤ nextVarId0)
    (hInitBufs : PrevBufFoldsInv ap 0 (fun _ => none) (fun _ _ => none) (fun _ => []) bufFolds0)
    (hRun : slideAndFoldAllLoops ap bufFolds0 nextVarId0 = .ok (sfs, bufFoldsFinal, nextVarIdFinal)) :
    let sfiAt (k : LoopRef) : Option ScopeFoldInfo := sfs.find? (fun s => s.ref == k)
    let rawAt (k : LoopRef) (v : Var) : Option BoxExpr :=
      if k == 0 then getBoxAssoc ap.rootBounds v else (sfiAt k).bind (fun s => getBoxAssoc s.rawBounds v)
    let curAt (k : LoopRef) (v : Var) : Option BoxExpr :=
      if k == 0 then getBoxAssoc ap.rootBounds v else (sfiAt k).bind (fun s => getBoxAssoc s.curBounds v)
    nextVarId0 ≤ nextVarIdFinal ∧
    sfs.length = spec.loops.size - 1 ∧
    (∀ k < sfs.length, ∃ sfi, sfs[k]? = some sfi ∧ sfi.ref = k + 1) ∧
    (sfs.filterMap (·.origMinVar?)).Nodup ∧
    (∀ sfi ∈ sfs, ∀ mv, sfi.origMinVar? = some mv → nextVarId0 ≤ mv.id ∧ mv.id < nextVarIdFinal) ∧
    (∀ r, 1 ≤ r → r < spec.loops.size →
      ∃ sfi sa, sfiAt r = some sfi ∧ ap.findScope? r = some sa ∧ sfi.ref = r ∧
        IntervalSafe (OkVarWithOMV ap (spec.loops.parentOf r) (omvsOf ap sfs (spec.loops.parentOf r))) sfi.origLoopBounds ∧
        isBoundedInterval sfi.origLoopBounds = true ∧
        IntervalSafe (OkVarWithOMV ap (spec.loops.parentOf r) (omvsOf ap sfs (spec.loops.parentOf r))) sfi.loopBounds ∧
        isBoundedInterval sfi.loopBounds = true ∧
        (∀ fnEnv env oLo oHi,
          evalPureInterval fnEnv env sfi.origLoopBounds = .ok (some oLo, some oHi) →
          ∃ lLo, evalPureInterval fnEnv env sfi.loopBounds = .ok (some lLo, some oHi) ∧ lLo ≤ oLo) ∧
        (∀ fnEnv env lLo lHi,
          evalPureInterval fnEnv env sfi.loopBounds = .ok (some lLo, some lHi) →
          ∃ oLo, evalPureInterval fnEnv env sfi.origLoopBounds = .ok (some oLo, some lHi) ∧ lLo ≤ oLo) ∧
        (∀ buf dim, (buf, dim) ∈ ap.resolved.loopCrops r →
          ∀ parCur piv, curAt (spec.loops.parentOf r) buf = some parCur → parCur[dim]? = some piv →
            ∀ fnEnv env lbLo lbHi,
              evalPureInterval fnEnv env sfi.loopBounds = .ok (some lbLo, some lbHi) →
              ∃ pLo pHi, evalPureInterval fnEnv env piv = .ok (some pLo, some pHi) ∧
                OptIntervalSubset (some pLo, some pHi) (some lbLo, some lbHi))) ∧
    (∀ r < spec.loops.size, ∀ b ∈ spec.buffers,
      ∃ rawB curB, rawAt r b.sym = some rawB ∧ curAt r b.sym = some curB ∧
        rawB.length = b.dims.length ∧ curB.length = b.dims.length ∧
        BoxSafe (OkVarWithOMV ap r (omvsOf ap sfs r)) rawB ∧
        BoxSafe (OkVarWithOMV ap r (omvsOf ap sfs r)) curB ∧
        (b.sym ∉ spec.inputs → isBoundedBox rawB = true ∧ isBoundedBox curB = true)) ∧
    (∀ r, 1 ≤ r → r < spec.loops.size → ∀ sa sfi, ap.findScope? r = some sa → sfiAt r = some sfi →
      ∀ b ∈ spec.buffers, ∀ parRaw parCur rawB curB,
        rawAt (spec.loops.parentOf r) b.sym = some parRaw →
        curAt (spec.loops.parentOf r) b.sym = some parCur →
        rawAt r b.sym = some rawB → curAt r b.sym = some curB →
        (b.sym ∉ spec.inputs → ∀ fnEnv env,
          BoxEvalCovers fnEnv env rawB parRaw ∧ BoxEvalCovers fnEnv env curB rawB ∧ BoxEvalCovers fnEnv env curB parCur) ∧
        (∀ dim, (b.sym, dim) ∈ ap.resolved.loopCrops r →
          ∃ pRawIv pCurIv, parRaw[dim]? = some pRawIv ∧ parCur[dim]? = some pCurIv ∧
            let tile : IntervalExpr :=
              ⟨some (.var sa.loopVar), some (.sub (.add (.var sa.loopVar) sa.step) (.const 1))⟩
            rawB = parRaw.set dim (IntervalExpr.intersect pRawIv tile) ∧
            curB = parCur.set dim (IntervalExpr.intersect pCurIv tile)) ∧
        ((∀ dim, (b.sym, dim) ∉ ap.resolved.loopCrops r) →
          ((b.sym ∈ spec.outputs ∨
            ∀ f, spec.findProducer? b.sym = some f → ¬ spec.loops.Ancestor r (ap.resolved.computeAt f.id)) →
            rawB = parRaw ∧ curB = parCur) ∧
          (b.sym ∉ spec.outputs → b.constant.isNone = true →
            (∀ g ∈ spec.funcs, ∀ inp ∈ g.inputs, inp.buffer ≠ b.sym) →
            (rawB = parRaw ∨ rawB = List.replicate b.dims.length emptyIntervalExpr) ∧
            (curB = parCur ∨ curB = List.replicate b.dims.length emptyIntervalExpr ∨
              curB = boxIntersect (List.replicate b.dims.length emptyIntervalExpr) parCur))) ∧
        (b.sym ∉ spec.inputs → b.sym ∉ spec.outputs → b.constant.isNone = true →
          (∀ dim, (b.sym, dim) ∉ ap.resolved.loopCrops r) →
          ∀ f, spec.findProducer? b.sym = some f → spec.loops.Ancestor r (ap.resolved.computeAt f.id) →
            ∀ sg ∈ ap.sanFuncs, sg.orig.id ∈ ap.resolved.loopFuncs r →
              ∀ outBoxes, sg.orig.outputs.mapM (fun o => curAt r o.buffer) = some outBoxes →
                (∀ sinp ∈ sg.inputs, sinp.orig.buffer = b.sym →
                  let rawIn := computeInputBounds sg.toFunc sinp.toFuncInput outBoxes
                  rawIn.length = b.dims.length ∧ isBoundedBox rawIn = true ∧
                  ∀ fnEnv env, BoxCoversSubAndPar fnEnv env rawIn parRaw rawB) ∧
                (∀ copyOp o ob padInp,
                  sg.orig.kind = .copy copyOp true → sg.orig.outputs = [o] → outBoxes = [ob] →
                  sg.inputs[1]? = some padInp → padInp.orig.buffer = b.sym →
                  ∀ fnEnv env, BoxCoversSubAndPar fnEnv env (ob.take b.dims.length) parRaw rawB)) ∧
        ((∀ bf si, findBufFoldList? bufFoldsFinal b.sym = some bf → bf.slideInfo? = some si →
            ¬ spec.loops.Ancestor si.loopRef r) → curB = rawB) ∧
        (b.sym ∉ spec.inputs →
          ∀ bf si, findBufFoldList? bufFoldsFinal b.sym = some bf → bf.slideInfo? = some si →
            si.loopRef ≠ r → spec.loops.Ancestor si.loopRef r →
            ∀ fnEnv env eRaw eParCur eCur,
              evalPureBox fnEnv env rawB = .ok eRaw → evalPureBox fnEnv env parCur = .ok eParCur →
              evalPureBox fnEnv env curB = .ok eCur →
              ∀ c : Coord, MathBuf.CoordInOptBox eCur c ↔
                MathBuf.CoordInOptBox eRaw c ∧ MathBuf.CoordInOptBox eParCur c)) ∧
    PrevBufFoldsInv ap (spec.loops.size - 1) sfiAt rawAt (omvsOf ap sfs) bufFoldsFinal := by
  have hspec := ha.spec_eq; have hv := ha.resolved_valid; subst hspec
  let sfiOf (l : List ScopeFoldInfo) (k : LoopRef) : Option ScopeFoldInfo := l.find? (fun s => s.ref == k)
  let rawOf (l : List ScopeFoldInfo) (k : LoopRef) (v : Var) : Option BoxExpr :=
    if k == 0 then getBoxAssoc ap.rootBounds v else (sfiOf l k).bind (fun s => getBoxAssoc s.rawBounds v)
  let curOf (l : List ScopeFoldInfo) (k : LoopRef) (v : Var) : Option BoxExpr :=
    if k == 0 then getBoxAssoc ap.rootBounds v else (sfiOf l k).bind (fun s => getBoxAssoc s.curBounds v)
  let PAll (done : List Nat) (acc : List ScopeFoldInfo × List BufferFoldInfo × Nat) : Prop :=
    let l := acc.1
    let bfs := acc.2.1
    let nxt := acc.2.2
    let m := done.length
    nextVarId0 ≤ nxt ∧
    l.length = m ∧
    (∀ k < l.length, ∃ sfi, l[k]? = some sfi ∧ sfi.ref = k + 1) ∧
    (l.filterMap (·.origMinVar?)).Nodup ∧
    (∀ sfi ∈ l, ∀ mv, sfi.origMinVar? = some mv → nextVarId0 ≤ mv.id ∧ mv.id < nxt) ∧
    (∀ r, 1 ≤ r → r ≤ m →
      ∃ sfi sa, sfiOf l r = some sfi ∧ ap.findScope? r = some sa ∧ sfi.ref = r ∧
        IntervalSafe (OkVarWithOMV ap (ap.spec.loops.parentOf r) (omvsOf ap l (ap.spec.loops.parentOf r))) sfi.origLoopBounds ∧
        isBoundedInterval sfi.origLoopBounds = true ∧
        IntervalSafe (OkVarWithOMV ap (ap.spec.loops.parentOf r) (omvsOf ap l (ap.spec.loops.parentOf r))) sfi.loopBounds ∧
        isBoundedInterval sfi.loopBounds = true ∧
        (∀ fnEnv env oLo oHi,
          evalPureInterval fnEnv env sfi.origLoopBounds = .ok (some oLo, some oHi) →
          ∃ lLo, evalPureInterval fnEnv env sfi.loopBounds = .ok (some lLo, some oHi) ∧ lLo ≤ oLo) ∧
        (∀ fnEnv env lLo lHi,
          evalPureInterval fnEnv env sfi.loopBounds = .ok (some lLo, some lHi) →
          ∃ oLo, evalPureInterval fnEnv env sfi.origLoopBounds = .ok (some oLo, some lHi) ∧ lLo ≤ oLo) ∧
        (∀ buf dim, (buf, dim) ∈ ap.resolved.loopCrops r →
          ∀ parCur piv, curOf l (ap.spec.loops.parentOf r) buf = some parCur → parCur[dim]? = some piv →
            ∀ fnEnv env lbLo lbHi,
              evalPureInterval fnEnv env sfi.loopBounds = .ok (some lbLo, some lbHi) →
              ∃ pLo pHi, evalPureInterval fnEnv env piv = .ok (some pLo, some pHi) ∧
                OptIntervalSubset (some pLo, some pHi) (some lbLo, some lbHi))) ∧
    (∀ r, r ≤ m → ∀ b ∈ ap.spec.buffers,
      ∃ rawB curB, rawOf l r b.sym = some rawB ∧ curOf l r b.sym = some curB ∧
        rawB.length = b.dims.length ∧ curB.length = b.dims.length ∧
        BoxSafe (OkVarWithOMV ap r (omvsOf ap l r)) rawB ∧
        BoxSafe (OkVarWithOMV ap r (omvsOf ap l r)) curB ∧
        (b.sym ∉ ap.spec.inputs → isBoundedBox rawB = true ∧ isBoundedBox curB = true)) ∧
    (∀ r, 1 ≤ r → r ≤ m → ∀ sa sfi, ap.findScope? r = some sa → sfiOf l r = some sfi →
      ∀ b ∈ ap.spec.buffers, ∀ parRaw parCur rawB curB,
        rawOf l (ap.spec.loops.parentOf r) b.sym = some parRaw →
        curOf l (ap.spec.loops.parentOf r) b.sym = some parCur →
        rawOf l r b.sym = some rawB → curOf l r b.sym = some curB →
        (b.sym ∉ ap.spec.inputs → ∀ fnEnv env,
          BoxEvalCovers fnEnv env rawB parRaw ∧ BoxEvalCovers fnEnv env curB rawB ∧ BoxEvalCovers fnEnv env curB parCur) ∧
        (∀ dim, (b.sym, dim) ∈ ap.resolved.loopCrops r →
          ∃ pRawIv pCurIv, parRaw[dim]? = some pRawIv ∧ parCur[dim]? = some pCurIv ∧
            let tile : IntervalExpr :=
              ⟨some (.var sa.loopVar), some (.sub (.add (.var sa.loopVar) sa.step) (.const 1))⟩
            rawB = parRaw.set dim (IntervalExpr.intersect pRawIv tile) ∧
            curB = parCur.set dim (IntervalExpr.intersect pCurIv tile)) ∧
        ((∀ dim, (b.sym, dim) ∉ ap.resolved.loopCrops r) →
          ((b.sym ∈ ap.spec.outputs ∨
            ∀ f, ap.spec.findProducer? b.sym = some f → ¬ ap.spec.loops.Ancestor r (ap.resolved.computeAt f.id)) →
            rawB = parRaw ∧ curB = parCur) ∧
          (b.sym ∉ ap.spec.outputs → b.constant.isNone = true →
            (∀ g ∈ ap.spec.funcs, ∀ inp ∈ g.inputs, inp.buffer ≠ b.sym) →
            (rawB = parRaw ∨ rawB = List.replicate b.dims.length emptyIntervalExpr) ∧
            (curB = parCur ∨ curB = List.replicate b.dims.length emptyIntervalExpr ∨
              curB = boxIntersect (List.replicate b.dims.length emptyIntervalExpr) parCur))) ∧
        (b.sym ∉ ap.spec.inputs → b.sym ∉ ap.spec.outputs → b.constant.isNone = true →
          (∀ dim, (b.sym, dim) ∉ ap.resolved.loopCrops r) →
          ∀ f, ap.spec.findProducer? b.sym = some f → ap.spec.loops.Ancestor r (ap.resolved.computeAt f.id) →
            ∀ sg ∈ ap.sanFuncs, sg.orig.id ∈ ap.resolved.loopFuncs r →
              ∀ outBoxes, sg.orig.outputs.mapM (fun o => curOf l r o.buffer) = some outBoxes →
                (∀ sinp ∈ sg.inputs, sinp.orig.buffer = b.sym →
                  let rawIn := computeInputBounds sg.toFunc sinp.toFuncInput outBoxes
                  rawIn.length = b.dims.length ∧ isBoundedBox rawIn = true ∧
                  ∀ fnEnv env, BoxCoversSubAndPar fnEnv env rawIn parRaw rawB) ∧
                (∀ copyOp o ob padInp,
                  sg.orig.kind = .copy copyOp true → sg.orig.outputs = [o] → outBoxes = [ob] →
                  sg.inputs[1]? = some padInp → padInp.orig.buffer = b.sym →
                  ∀ fnEnv env, BoxCoversSubAndPar fnEnv env (ob.take b.dims.length) parRaw rawB)) ∧
        ((∀ bf si, findBufFoldList? bfs b.sym = some bf → bf.slideInfo? = some si →
            ¬ ap.spec.loops.Ancestor si.loopRef r) → curB = rawB) ∧
        (b.sym ∉ ap.spec.inputs →
          ∀ bf si, findBufFoldList? bfs b.sym = some bf → bf.slideInfo? = some si →
            si.loopRef ≠ r → ap.spec.loops.Ancestor si.loopRef r →
            ∀ fnEnv env eRaw eParCur eCur,
              evalPureBox fnEnv env rawB = .ok eRaw → evalPureBox fnEnv env parCur = .ok eParCur →
              evalPureBox fnEnv env curB = .ok eCur →
              ∀ c : Coord, MathBuf.CoordInOptBox eCur c ↔
                MathBuf.CoordInOptBox eRaw c ∧ MathBuf.CoordInOptBox eParCur c)) ∧
    PrevBufFoldsInv ap m (sfiOf l) (rawOf l) (omvsOf ap l) bfs
  have hBase : PAll [] ([], bufFolds0, nextVarId0) := by
    refine ⟨le_rfl, rfl, by simp, by simp, by simp,
      fun r hr1 hr0 => by simp at hr0; omega, ?_,
      fun r hr1 hr0 => by simp at hr0; omega, ?_⟩
    · intro r hr0 b hb
      simp only [List.length_nil, Nat.le_zero] at hr0; subst hr0
      have h0Lt : 0 < ap.spec.loops.size := by unfold LoopNest.size; omega
      obtain ⟨box, hbox, hLen, hSafe, hBnd⟩ := ha.scopeBounds_complete 0 h0Lt b hb
      have hbox' : getBoxAssoc ap.rootBounds b.sym = some box := by simpa [AnalyzedPipeline.scopeBoundsAt] using hbox
      refine ⟨box, box, by simpa [rawOf] using hbox', by simpa [curOf] using hbox', hLen, hLen, ?_, ?_, fun hni => ⟨hBnd hni, hBnd hni⟩⟩
      · exact fun iv hiv => let ⟨a, c⟩ := hSafe iv hiv
          ⟨fun e he => exprSafe_mono (fun _ => Or.inl) (a e he),
           fun e he => exprSafe_mono (fun _ => Or.inl) (c e he)⟩
      · exact fun iv hiv => let ⟨a, c⟩ := hSafe iv hiv
          ⟨fun e he => exprSafe_mono (fun _ => Or.inl) (a e he),
           fun e he => exprSafe_mono (fun _ => Or.inl) (c e he)⟩
    · refine ⟨hInitBufs.1, fun b hb => ?_⟩
      obtain ⟨bf, hF, hS, hL, hE, hNP, hFolds, hSl⟩ := hInitBufs.2 b hb
      exact ⟨bf, hF, hS, hL, hE, hNP,
        fun d fi hFi => let ⟨h1, h2, _⟩ := hFolds d fi hFi; by dsimp [LoopRef] at *; omega,
        fun si hSi => let ⟨h1, h2, _⟩ := hSl si hSi; by dsimp [LoopRef] at *; omega⟩
  have hInv : PAll (List.range (ap.spec.loops.size - 1)) (sfs, bufFoldsFinal, nextVarIdFinal) := by
    unfold slideAndFoldAllLoops at hRun
    refine foldlM_except_inv (P := PAll) (List.range (ap.spec.loops.size - 1))
      ([], bufFolds0, nextVarId0) (sfs, bufFoldsFinal, nextVarIdFinal) hBase ?_ hRun
    intro done i rem ⟨l, bfs, nxt⟩ ⟨l', bfs', nxt'⟩ hSplit hP hStep
    obtain ⟨hNxtLe, hLLen, hLRefs, hOmvNd, hOmvRng, hScP, hBndP, hRelP, hPrevP⟩ := hP
    obtain ⟨hiEq, hiLt⟩ := range_split_eq hSplit
    set r : LoopRef := i + 1
    have hr1 : 1 ≤ r := Nat.succ_pos i
    have hrLt : r < ap.spec.loops.size := by dsimp [LoopRef, r]; unfold LoopNest.size at hiLt ⊢; omega
    set par : LoopRef := ap.spec.loops.parentOf r
    have hParLt : par < r := LoopNest.parentOf_lt hv.tree_wf (Nat.ne_of_gt hr1) hrLt
    have hParLeM : par ≤ done.length := by dsimp [LoopRef, r, par] at *; omega
    have hParLtSz : par < ap.spec.loops.size := Nat.lt_trans hParLt hrLt
    simp only [bind, Except.bind] at hStep
    cases hFindSa : ap.findScope? r with | none => simp [r, hFindSa] at hStep | some sa =>
    simp only [r, hFindSa] at hStep
    obtain ⟨sa', _, hFindSa', _, hSaRef, _, _, _, _, _, _⟩ := ha.scopes_complete r hr1 hrLt
    rw [hFindSa, Option.some.injEq] at hFindSa'; subst sa'
    have hParBranch : ∃ parRaw parCur,
        (∀ v, getBoxAssoc parRaw v = rawOf l par v) ∧
        (∀ v, getBoxAssoc parCur v = curOf l par v) ∧
        ∃ sfi bfs1 nxt1,
          slideAndFoldOneLoop ap sa parRaw parCur (omvsOf ap l par) bfs nxt = .ok (sfi, bfs1, nxt1) ∧
          l' = l ++ [sfi] ∧ bfs' = bfs1 ∧ nxt' = nxt1 := by
      by_cases hp0 : par = 0
      · have hp0' : ap.spec.loops.parentOf (i + 1) = 0 := hp0
        simp only [hp0', beq_self_eq_true, ↓reduceIte] at hStep
        have hOmvEq : omvsOf ap l par =
            l.filterMap (fun s => if ap.spec.loops.isAncestor s.ref 0 = true then Option.map (fun x => (s.ref, x)) s.origMinVar? else none) := by
          simp [omvsOf, par, r, hp0']
        rw [hOmvEq]
        refine ⟨ap.rootBounds, ap.rootBounds,
          fun v => by simp [rawOf, par, r, hp0'],
          fun v => by simp [curOf, par, r, hp0'], ?_⟩
        split at hStep
        · cases hStep
        · rename_i res1 hOne
          rcases res1 with ⟨sfi, bfs1, nxt1⟩
          simp only [Except.ok.injEq, Prod.mk.injEq] at hStep
          exact ⟨sfi, bfs1, nxt1, hOne, hStep.1.symm, hStep.2.1.symm, hStep.2.2.symm⟩
      · have hp1 : 1 ≤ par := Nat.pos_of_ne_zero hp0
        obtain ⟨psf, _, hPsfFind, _⟩ := hScP par hp1 hParLeM
        have hne : (ap.spec.loops.parentOf (i + 1) == 0) = false := beq_false_of_ne hp0
        have hPsfFind' : l.find? (fun s => s.ref == ap.spec.loops.parentOf (i + 1)) = some psf := hPsfFind
        simp only [hne, Bool.false_eq_true, ↓reduceIte, hPsfFind'] at hStep
        have hOmvEq : omvsOf ap l par =
            l.filterMap (fun s => if ap.spec.loops.isAncestor s.ref (ap.spec.loops.parentOf (i + 1)) = true then Option.map (fun x => (s.ref, x)) s.origMinVar? else none) := by
          simp [omvsOf, par, r]
        rw [hOmvEq]
        refine ⟨psf.rawBounds, psf.curBounds,
          fun v => by dsimp only [rawOf, sfiOf, par, r]; rw [hne, hPsfFind']; rfl,
          fun v => by dsimp only [curOf, sfiOf, par, r]; rw [hne, hPsfFind']; rfl, ?_⟩
        split at hStep
        · cases hStep
        · rename_i res1 hOne
          rcases res1 with ⟨sfi, bfs1, nxt1⟩
          simp only [Except.ok.injEq, Prod.mk.injEq] at hStep
          exact ⟨sfi, bfs1, nxt1, hOne, hStep.1.symm, hStep.2.1.symm, hStep.2.2.symm⟩
    obtain ⟨parRaw, parCur, hParRawEq, hParCurEq, sfi, bfs1, nxt1, hOne, rfl, rfl, rfl⟩ := hParBranch
    · set ancOMV := omvsOf ap l par
      have hLLenI : l.length = i := hLLen.trans hiEq.symm
      -- Prepare hypotheses for `slideAndFoldOneLoop_props`
      have hAncRange : ∀ p ∈ ancOMV, ap.nextVarId ≤ p.2.id ∧ p.2.id < nxt := by
        intro p hp
        obtain ⟨s, hs, _, hmo, _⟩ := mem_omvsOf_iff.mp hp
        obtain ⟨h1, h2⟩ := hOmvRng s hs p.2 hmo
        exact ⟨le_trans hNxt0Ge h1, h2⟩
      have hAncLtR : ∀ p ∈ ancOMV, p.1 < sa.ref := by
        intro p hp
        obtain ⟨s, hs, _, _, h1⟩ := mem_omvsOf_iff.mp hp
        obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hs
        obtain ⟨s', hs', hRef'⟩ := hLRefs k hk
        rw [List.getElem?_eq_getElem hk, hgk, Option.some.injEq] at hs'; subst s'
        rw [h1, hRef', hSaRef]; rw [hLLenI] at hk; exact Nat.succ_lt_succ hk
      have hAncAnc : ∀ p ∈ ancOMV, ap.spec.loops.Ancestor p.1 (ap.spec.loops.parentOf sa.ref) := by
        intro p hp
        obtain ⟨s, hs, hA, _, h1⟩ := mem_omvsOf_iff.mp hp
        rw [h1, hSaRef]
        exact (LoopNest.isAncestor_iff_Ancestor hv.tree_wf hParLtSz).mp hA
      have hParComplete : ∀ b ∈ ap.spec.buffers,
          ∃ pRaw pCur, getBoxAssoc parRaw b.sym = some pRaw ∧ getBoxAssoc parCur b.sym = some pCur ∧
            pRaw.length = b.dims.length ∧ pCur.length = b.dims.length ∧
            BoxSafe (OkVarWithOMV ap (ap.spec.loops.parentOf sa.ref) ancOMV) pRaw ∧
            BoxSafe (OkVarWithOMV ap (ap.spec.loops.parentOf sa.ref) ancOMV) pCur ∧
            (b.sym ∉ ap.spec.inputs → isBoundedBox pRaw = true ∧ isBoundedBox pCur = true ∧
              ∀ fnEnv env, BoxEvalCovers fnEnv env pCur pRaw) := by
        intro b hb
        obtain ⟨pR, pC, hpR, hpC, hRL, hCL, hRS, hCS, hBnd⟩ := hBndP par hParLeM b hb
        refine ⟨pR, pC, (hParRawEq b.sym).trans hpR, (hParCurEq b.sym).trans hpC, hRL, hCL,
          hSaRef ▸ hRS, hSaRef ▸ hCS, fun hni => ⟨(hBnd hni).1, (hBnd hni).2, fun fnEnv env => ?_⟩⟩
        by_cases hp0 : par = 0
        · simp only [rawOf, curOf, hp0, beq_self_eq_true, ↓reduceIte] at hpR hpC
          rw [hpR, Option.some.injEq] at hpC; subst pC; exact boxEvalCovers_refl fnEnv env pR
        · have hp1 : 1 ≤ par := Nat.pos_of_ne_zero hp0
          obtain ⟨psf, psa, hPsf, hPsa, _⟩ := hScP par hp1 hParLeM
          have hPParLe : ap.spec.loops.parentOf par ≤ done.length := by
            have := LoopNest.parentOf_lt hv.tree_wf hp0 hParLtSz; dsimp [LoopRef] at *; omega
          obtain ⟨ppR, ppC, hppR, hppC, _⟩ := hBndP (ap.spec.loops.parentOf par) hPParLe b hb
          exact ((hRelP par hp1 hParLeM psa psf hPsa hPsf b hb ppR ppC pR pC hppR hppC hpR hpC).1 hni fnEnv env).2.1
      have hParNoSlideEq : ∀ b ∈ ap.spec.buffers,
          (∀ bf si, findBufFoldList? bfs b.sym = some bf → bf.slideInfo? = some si →
            ¬ ap.spec.loops.Ancestor si.loopRef (ap.spec.loops.parentOf sa.ref)) →
          getBoxAssoc parCur b.sym = getBoxAssoc parRaw b.sym := by
        intro b hb hNoSl
        rw [hParCurEq b.sym, hParRawEq b.sym]
        by_cases hp0 : par = 0
        · simp [rawOf, curOf, hp0]
        · have hp1 : 1 ≤ par := Nat.pos_of_ne_zero hp0
          obtain ⟨psf, psa, hPsf, hPsa, _⟩ := hScP par hp1 hParLeM
          have hPParLe : ap.spec.loops.parentOf par ≤ done.length := by
            have := LoopNest.parentOf_lt hv.tree_wf hp0 hParLtSz; dsimp [LoopRef] at *; omega
          obtain ⟨ppR, ppC, hppR, hppC, _⟩ := hBndP (ap.spec.loops.parentOf par) hPParLe b hb
          obtain ⟨pR, pC, hpR, hpC, _⟩ := hBndP par hParLeM b hb
          have hEq := (hRelP par hp1 hParLeM psa psf hPsa hPsf b hb ppR ppC pR pC hppR hppC hpR hpC).2.2.2.2.1
            (fun bf si hF hS hAnc => hNoSl bf si hF hS (hSaRef.symm ▸ hAnc))
          rw [hpC, hpR, hEq]
      have hPrevSub : PrevBufFoldsInv ap (sa.ref - 1) (sfiOf l) (rawOf l) (omvsOf ap l) bfs := by
        have : sa.ref - 1 = done.length := by rw [hSaRef]; dsimp [LoopRef, r]; omega
        rw [this]; exact hPrevP
      have hOneProps := slideAndFoldOneLoop_props ha (hSaRef ▸ hr1) (hSaRef ▸ hrLt) (hSaRef ▸ hFindSa)
        (le_trans hNxt0Ge hNxtLe) hAncRange hAncLtR hAncAnc hParComplete hParNoSlideEq hPrevSub hOne
      obtain ⟨hSfiRef, hNxt1Ge, hSfiOmvRng, hOrigS, hOrigB, hFinS, hFinB, hO2F, hF2O, hFinCov,
              hOneComp, hOneRel, hSlMono1, hSlSrc1, hPrev1⟩ := hOneProps
      have hSfiRefR : sfi.ref = r := hSfiRef.trans hSaRef
      -- List `l ++ [sfi]` structural properties
      have hNewLen : (l ++ [sfi]).length = (done ++ [i]).length := by simp [hLLen]
      have hNewRefs : ∀ k < (l ++ [sfi]).length, ∃ s, (l ++ [sfi])[k]? = some s ∧ s.ref = k + 1 := by
        intro k hk
        by_cases hlt : k < l.length
        · rw [List.getElem?_append_left hlt]; exact hLRefs k hlt
        · have hEqK : k = l.length := by simp at hk; omega
          subst hEqK; rw [List.getElem?_append_right le_rfl]; simp [hSfiRefR, r, hLLen, hiEq]
      have hSfiFindNew := sfs_find?_of_refs hNewRefs
      have hSfiFindOld := sfs_find?_of_refs hLRefs
      have hSfiAtLt : ∀ k, k < r → sfiOf (l ++ [sfi]) k = sfiOf l k := by
        intro k hlt
        by_cases hk0 : k = 0
        · subst hk0; dsimp only [sfiOf]; rw [hSfiFindNew.2 0 (Or.inl rfl), hSfiFindOld.2 0 (Or.inl rfl)]
        · have hk1 : k - 1 < l.length := by
            rw [hLLenI]
            exact Nat.sub_lt_left_of_lt_add (Nat.pos_of_ne_zero hk0) (by simpa [r, Nat.add_comm] using hlt)
          obtain ⟨s, hs, _⟩ := hLRefs (k - 1) hk1
          have hEqK : k - 1 + 1 = k := by dsimp [LoopRef] at hk0 ⊢; omega
          have h1 := hSfiFindNew.1 (k - 1) (by rw [List.length_append, List.length_singleton]; exact Nat.lt_succ_of_lt hk1) s (by rw [List.getElem?_append_left hk1]; exact hs)
          have h2 := hSfiFindOld.1 (k - 1) hk1 s hs
          dsimp only [sfiOf]; rw [← hEqK, h1, h2]
      have hSfiAtR : sfiOf (l ++ [sfi]) r = some sfi := by
        have hGet : (l ++ [sfi])[l.length]? = some sfi := by rw [List.getElem?_append_right le_rfl]; simp
        have h1 := hSfiFindNew.1 l.length (by simp) sfi hGet
        have hEq : l.length + 1 = r := by rw [hLLenI]
        dsimp only [sfiOf]; rwa [hEq] at h1
      have hRawAtLt : ∀ k v, k < r → rawOf (l ++ [sfi]) k v = rawOf l k v := by
        intro k v hlt; dsimp only [rawOf]; rw [hSfiAtLt k hlt]
      have hCurAtLt : ∀ k v, k < r → curOf (l ++ [sfi]) k v = curOf l k v := by
        intro k v hlt; dsimp only [curOf]; rw [hSfiAtLt k hlt]
      have hRawAtR : ∀ v, rawOf (l ++ [sfi]) r v = getBoxAssoc sfi.rawBounds v := by
        intro v; dsimp only [rawOf]; rw [beq_false_of_ne (Nat.ne_of_gt hr1), hSfiAtR]; rfl
      have hCurAtR : ∀ v, curOf (l ++ [sfi]) r v = getBoxAssoc sfi.curBounds v := by
        intro v; dsimp only [curOf]; rw [beq_false_of_ne (Nat.ne_of_gt hr1), hSfiAtR]; rfl
      -- `omvsOf ap (l ++ [sfi]) k` agrees with `omvsOf ap l k` for `k < r`, and matches `curOMV` at `r`!
      have hOmvsLt : ∀ k, k < r → omvsOf ap (l ++ [sfi]) k = omvsOf ap l k := by
        intro k hlt
        unfold omvsOf
        rw [List.filterMap_append, List.filterMap_cons, List.filterMap_nil]
        have hNotAnc : ap.spec.loops.isAncestor sfi.ref k = false := by
          cases hA : ap.spec.loops.isAncestor sfi.ref k with
          | false => rfl
          | true =>
            have hAnc := (LoopNest.isAncestor_iff_Ancestor hv.tree_wf (Nat.lt_trans hlt hrLt)).mp hA
            have hLe := LoopNest.Ancestor_le hv.tree_wf (Nat.lt_trans hlt hrLt) hAnc
            rw [hSfiRefR] at hLe; dsimp [LoopRef] at *; omega
        simp [hNotAnc]
      set curOMV := match sfi.origMinVar? with | some mv => (sa.ref, mv) :: ancOMV | none => ancOMV
      have hOmvsRIff : ∀ p, p ∈ omvsOf ap (l ++ [sfi]) r ↔ p ∈ curOMV := by
        intro p
        rw [mem_omvsOf_iff]
        constructor
        · rintro ⟨s, hs, hA, hmo, h1⟩
          rcases List.mem_append.mp hs with hInL | hEqS
          · have hne : s.ref ≠ r := by
              obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hInL
              obtain ⟨s', hs', hRef'⟩ := hLRefs k hk
              rw [List.getElem?_eq_getElem hk, hgk, Option.some.injEq] at hs'; subst s'
              rw [hRef']; rw [hLLenI] at hk; dsimp [LoopRef, r]; omega
            have hAncR := (LoopNest.isAncestor_iff_Ancestor hv.tree_wf hrLt).mp hA
            have hAncP := (LoopNest.Ancestor_parentOf_of_ne hne hAncR).2
            have hAP := (LoopNest.isAncestor_iff_Ancestor hv.tree_wf hParLtSz).mpr hAncP
            have hInAnc : p ∈ ancOMV := mem_omvsOf_iff.mpr ⟨s, hInL, hAP, hmo, h1⟩
            dsimp only [curOMV]; cases sfi.origMinVar? <;> [exact hInAnc; exact List.mem_cons_of_mem _ hInAnc]
          · simp only [List.mem_singleton] at hEqS; subst s
            rcases p with ⟨a, mv⟩; dsimp only at h1 hmo
            dsimp only [curOMV]; rw [hmo]
            exact List.mem_cons.mpr (Or.inl (by rw [h1, hSfiRefR, hSaRef]))
        · intro hp
          dsimp only [curOMV] at hp
          cases hO : sfi.origMinVar? with
          | none =>
            rw [hO] at hp
            obtain ⟨s, hs, hAP, hmo, h1⟩ := mem_omvsOf_iff.mp hp
            have hAncR := LoopNest.Ancestor.trans
              ((LoopNest.isAncestor_iff_Ancestor hv.tree_wf hParLtSz).mp hAP)
              (LoopNest.Ancestor.step (Nat.ne_of_gt hr1) (LoopNest.Ancestor.refl _))
            exact ⟨s, List.mem_append_left _ hs, (LoopNest.isAncestor_iff_Ancestor hv.tree_wf hrLt).mpr hAncR, hmo, h1⟩
          | some mv =>
            rw [hO] at hp
            rcases List.mem_cons.mp hp with rfl | hInAnc
            · exact ⟨sfi, List.mem_append_right _ List.mem_cons_self,
                (LoopNest.isAncestor_iff_Ancestor hv.tree_wf hrLt).mpr (hSfiRefR ▸ LoopNest.Ancestor.refl _), hO, hSfiRef.symm⟩
            · obtain ⟨s, hs, hAP, hmo, h1⟩ := mem_omvsOf_iff.mp hInAnc
              have hAncR := LoopNest.Ancestor.trans
                ((LoopNest.isAncestor_iff_Ancestor hv.tree_wf hParLtSz).mp hAP)
                (LoopNest.Ancestor.step (Nat.ne_of_gt hr1) (LoopNest.Ancestor.refl _))
              exact ⟨s, List.mem_append_left _ hs, (LoopNest.isAncestor_iff_Ancestor hv.tree_wf hrLt).mpr hAncR, hmo, h1⟩
      -- `origMinVar?` nodup and range
      have hNewOmvNd : ((l ++ [sfi]).filterMap (·.origMinVar?)).Nodup := by
        rw [List.filterMap_append, List.filterMap_cons, List.filterMap_nil]
        cases hO : sfi.origMinVar? with
        | none => simpa using hOmvNd
        | some mv =>
          rw [List.nodup_append]
          refine ⟨hOmvNd, List.nodup_cons.mpr ⟨List.not_mem_nil, List.nodup_nil⟩, fun x hx y hy heq => ?_⟩
          simp only [List.mem_singleton] at hy
          rw [hy] at heq; subst x
          obtain ⟨s, hs, hsm⟩ := List.mem_filterMap.mp hx
          have h1 := (hOmvRng s hs mv hsm).2
          have h2 := (hSfiOmvRng mv hO).1
          omega
      have hNewOmvRng : ∀ s ∈ l ++ [sfi], ∀ mv, s.origMinVar? = some mv → nextVarId0 ≤ mv.id ∧ mv.id < nxt' := by
        intro s hs mv hmv
        rcases List.mem_append.mp hs with hInL | hEqS
        · obtain ⟨h1, h2⟩ := hOmvRng s hInL mv hmv; exact ⟨h1, Nat.lt_of_lt_of_le h2 hNxt1Ge⟩
        · simp only [List.mem_singleton] at hEqS; subst s
          obtain ⟨h1, h2⟩ := hSfiOmvRng mv hmv; exact ⟨le_trans hNxtLe h1, h2⟩
      -- Assemble `PAll (done ++ [i]) (l ++ [sfi], bfs1, nxt1)`
      refine ⟨le_trans hNxtLe hNxt1Ge, hNewLen, hNewRefs, hNewOmvNd, hNewOmvRng, ?_, ?_, ?_, ?_⟩
      · -- Scope folds complete for `1 ≤ k ≤ (done ++ [i]).length`
        intro k hk1 hkLe
        have hkLeR : k ≤ r := by simp only [List.length_append, List.length_singleton] at hkLe; dsimp [LoopRef, r]; omega
        by_cases hlt : k < r
        · have hkLeD : k ≤ done.length := by dsimp [LoopRef, r] at *; omega
          obtain ⟨sfk, sak, h1, h2, h3, h4, h5, h6, h7, h8, h9, h10⟩ := hScP k hk1 hkLeD
          have hParKLt : ap.spec.loops.parentOf k < r :=
            Nat.lt_trans (LoopNest.parentOf_lt hv.tree_wf (Nat.ne_of_gt hk1) (Nat.lt_trans hlt hrLt)) hlt
          refine ⟨sfk, sak, (hSfiAtLt k hlt).trans h1, h2, h3, ?_, h5, ?_, h7, h8, h9, ?_⟩
          · rw [hOmvsLt _ hParKLt]; exact h4
          · rw [hOmvsLt _ hParKLt]; exact h6
          · intro buf dim hCrop pC piv hpC hpiv fnEnv env lbLo lbHi hEvLB
            rw [hCurAtLt _ buf hParKLt] at hpC
            exact h10 buf dim hCrop pC piv hpC hpiv fnEnv env lbLo lbHi hEvLB
        · have hEqR : k = r := by dsimp [LoopRef] at *; omega
          subst hEqR
          refine ⟨sfi, sa, hSfiAtR, hFindSa, hSfiRefR, ?_, hOrigB, ?_, hFinB, hO2F, hF2O, ?_⟩
          · rw [hOmvsLt par hParLt]; exact hSaRef ▸ hOrigS
          · rw [hOmvsLt par hParLt]; exact hSaRef ▸ hFinS
          · intro buf dim hCrop pC piv hpC hpiv fnEnv env lbLo lbHi hEvLB
            rw [hCurAtLt par buf hParLt, ← hParCurEq buf] at hpC
            exact hFinCov buf dim (hSaRef ▸ hCrop) pC piv hpC hpiv fnEnv env lbLo lbHi hEvLB
      · -- Bounds complete for `k ≤ (done ++ [i]).length`
        intro k hkLe b hb
        have hkLeR : k ≤ r := by simp only [List.length_append, List.length_singleton] at hkLe; dsimp [LoopRef, r]; omega
        by_cases hlt : k < r
        · have hkLeD : k ≤ done.length := by dsimp [LoopRef, r] at *; omega
          obtain ⟨rB, cB, h1, h2, h3, h4, h5, h6, h7⟩ := hBndP k hkLeD b hb
          rw [hRawAtLt k b.sym hlt, hCurAtLt k b.sym hlt, hOmvsLt k hlt]
          exact ⟨rB, cB, h1, h2, h3, h4, h5, h6, h7⟩
        · have hEqR : k = r := by dsimp [LoopRef] at *; omega
          subst hEqR
          obtain ⟨rB, cB, h1, h2, h3, h4, h5, h6, h7⟩ := hOneComp b hb
          rw [hRawAtR b.sym, hCurAtR b.sym]
          refine ⟨rB, cB, h1, h2, h3, h4, ?_, ?_, h7⟩
          · exact fun iv hiv => let ⟨a, c⟩ := (hSaRef ▸ h5) iv hiv
              ⟨fun e he => exprSafe_mono (fun _ => okVarWithOMV_of_mem_sub (fun p hp => (hOmvsRIff p).mpr hp)) (a e he),
               fun e he => exprSafe_mono (fun _ => okVarWithOMV_of_mem_sub (fun p hp => (hOmvsRIff p).mpr hp)) (c e he)⟩
          · exact fun iv hiv => let ⟨a, c⟩ := (hSaRef ▸ h6) iv hiv
              ⟨fun e he => exprSafe_mono (fun _ => okVarWithOMV_of_mem_sub (fun p hp => (hOmvsRIff p).mpr hp)) (a e he),
               fun e he => exprSafe_mono (fun _ => okVarWithOMV_of_mem_sub (fun p hp => (hOmvsRIff p).mpr hp)) (c e he)⟩
      · -- `bounds_rel_parent` for `1 ≤ k ≤ (done ++ [i]).length`
        intro k hk1 hkLe sak sfk hSak hSfk b hb pR pC rB cB hpR hpC hrB hcB
        have hkLeR : k ≤ r := by simp only [List.length_append, List.length_singleton] at hkLe; dsimp [LoopRef, r]; omega
        by_cases hlt : k < r
        · have hkLeD : k ≤ done.length := by dsimp [LoopRef, r] at *; omega
          have hParKLt : ap.spec.loops.parentOf k < r :=
            Nat.lt_trans (LoopNest.parentOf_lt hv.tree_wf (Nat.ne_of_gt hk1) (Nat.lt_trans hlt hrLt)) hlt
          rw [hSfiAtLt k hlt] at hSfk
          rw [hRawAtLt _ b.sym hParKLt] at hpR; rw [hCurAtLt _ b.sym hParKLt] at hpC
          rw [hRawAtLt k b.sym hlt] at hrB; rw [hCurAtLt k b.sym hlt] at hcB
          obtain ⟨c1, c2, c3, c4, c5, c6⟩ := hRelP k hk1 hkLeD sak sfk hSak hSfk b hb pR pC rB cB hpR hpC hrB hcB
          refine ⟨c1, c2, c3, ?_, ?_, ?_⟩
          · intro hni hno hnc hnt f hP hAncF sg hsg hsgLF obs hObs
            have hObs' : sg.orig.outputs.mapM (fun o => curOf l k o.buffer) = some obs := by
              rw [← mapM_option_congr (fun o _ => hCurAtLt k o.buffer hlt)]; exact hObs
            exact c4 hni hno hnc hnt f hP hAncF sg hsg hsgLF obs hObs'
          · intro hNoSl
            exact c5 fun bf0 si hF0 hS0 =>
              let ⟨bf1, hF1, hS1⟩ := hSlMono1 b.sym bf0 si hF0 hS0; hNoSl bf1 si hF1 hS1
          · intro hni bf1 si hF1 hS1 hne hAncK
            rcases hSlSrc1 b.sym bf1 si hF1 hS1 with ⟨bf0, hF0, hS0⟩ | hEqR
            · exact c6 hni bf0 si hF0 hS0 hne hAncK
            · exfalso
              have hLe := LoopNest.Ancestor_le hv.tree_wf (Nat.lt_trans hlt hrLt) hAncK
              rw [hEqR, hSaRef] at hLe; dsimp [LoopRef] at *; omega
        · have hEqR : k = r := by dsimp [LoopRef] at *; omega
          subst hEqR
          rw [hFindSa, Option.some.injEq] at hSak; subst sak
          rw [hSfiAtR, Option.some.injEq] at hSfk; subst sfk
          rw [hRawAtLt par b.sym hParLt, ← hParRawEq b.sym] at hpR
          rw [hCurAtLt par b.sym hParLt, ← hParCurEq b.sym] at hpC
          rw [hRawAtR b.sym] at hrB; rw [hCurAtR b.sym] at hcB
          obtain ⟨c1, c2, c3, c4, c5, c6⟩ := hOneRel b hb pR pC rB cB hpR hpC hrB hcB
          refine ⟨c1, hSaRef ▸ c2, hSaRef ▸ c3, ?_, hSaRef ▸ c5, ?_⟩
          · intro hni hno hnc hnt f hP hAncF sg hsg hsgLF obs hObs
            have hObs' : sg.orig.outputs.mapM (fun o => getBoxAssoc sfi.curBounds o.buffer) = some obs := by
              rw [← mapM_option_congr (fun o _ => hCurAtR o.buffer)]; exact hObs
            exact (hSaRef ▸ c4) hni hno hnc hnt f hP hAncF sg hsg hsgLF obs hObs'
          · intro hni bf1 si hF1 hS1 hne hAncR
            rcases hSlSrc1 b.sym bf1 si hF1 hS1 with ⟨bf0, hF0, hS0⟩ | hEqR
            · exact c6 hni bf0 si hF0 hS0 (hSaRef ▸ hAncR)
            · exact absurd (hEqR.trans hSaRef) hne
      · -- `PrevBufFoldsInv` at `m + 1 = r`
        have hPrev1' := hPrev1 (fun k _ hEq => by rw [hEq, hSaRef])
        have hParNeR : ap.spec.loops.parentOf r ≠ r := Nat.ne_of_lt hParLt
        have hLenEq : (done ++ [i]).length = r := by simp [r, hiEq]
        rw [hLenEq]
        refine ⟨hPrev1'.1, fun b hb => ?_⟩
        obtain ⟨bf, hF, hS, hL, hE, hNP, hFolds, hSl⟩ := hPrev1'.2 b hb
        refine ⟨bf, hF, hS, hL, hE, hNP, fun d fi hFi => ?_, fun si hSi => ?_⟩
        · obtain ⟨h1, h2, hDF, hAncSi⟩ := hFolds d fi hFi
          refine ⟨h1, hSaRef ▸ h2, ?_, hAncSi⟩
          unfold DimFoldValidAt at hDF ⊢
          obtain ⟨p1, p2, p3, p4, p5, p6⟩ := hDF
          refine ⟨p1, p2, p3, p4, p5, fun rawB hRaw fnEnv env eRaw hInt hStep hEv lo hi hGet => ?_⟩
          by_cases hlt : fi.loopRef < r
          · have hne : (fi.loopRef == sa.ref) = false := beq_false_of_ne (by rw [hSaRef]; exact Nat.ne_of_lt hlt)
            rw [hRawAtLt fi.loopRef b.sym hlt] at hRaw
            rw [hOmvsLt fi.loopRef hlt] at hInt
            refine p6 rawB (by simpa [hne] using hRaw) fnEnv env eRaw ?_ hStep hEv lo hi hGet
            by_cases hEqP : fi.loopRef = ap.spec.loops.parentOf sa.ref
            · rw [hSaRef] at hEqP; simpa [hne, hEqP, hSaRef, hParNeR, ancOMV, par] using hInt
            · simpa [hne, beq_false_of_ne hEqP] using hInt
          · have hEqR : fi.loopRef = r := by rw [hSaRef] at h2; dsimp [LoopRef] at *; omega
            rw [hEqR, hRawAtR b.sym] at hRaw
            have hInt' : IntEnvWithOMV ap r curOMV env :=
              intEnvWithOMV_of_mem_sub (fun p hp => (hOmvsRIff p).mpr hp) (hEqR ▸ hInt)
            refine p6 rawB (by simpa [hEqR, hSaRef] using hRaw) fnEnv env eRaw ?_ hStep hEv lo hi hGet
            simpa [hEqR, hSaRef] using hInt'
        · obtain ⟨h1, h2, hSV⟩ := hSl si hSi
          refine ⟨h1, hSaRef ▸ h2, ?_⟩
          unfold SlideValidAt at hSV ⊢
          obtain ⟨q1, q2, q3, q4, q5, q6, q7⟩ := hSV
          refine ⟨q1, q2, q3, q4, q5, q6, fun sak sfk rawB curB hSak hSfk hRaw hCur => ?_⟩
          have hParSiLt : ap.spec.loops.parentOf si.loopRef < r := by
            have h1' := LoopNest.parentOf_lt hv.tree_wf (Nat.ne_of_gt q1) q2
            rw [hSaRef] at h2; dsimp [LoopRef] at *; omega
          have hParSiNe : (ap.spec.loops.parentOf si.loopRef == sa.ref) = false :=
            beq_false_of_ne (by rw [hSaRef]; exact Nat.ne_of_lt hParSiLt)
          by_cases hlt : si.loopRef < r
          · have hne : (si.loopRef == sa.ref) = false := beq_false_of_ne (by rw [hSaRef]; exact Nat.ne_of_lt hlt)
            rw [hSfiAtLt si.loopRef hlt] at hSfk
            obtain ⟨hOth, rD, cD, hGD1, hGD2, hMain⟩ := q7 sak sfk rawB curB hSak (by simpa [hne] using hSfk) hRaw hCur
            refine ⟨hOth, rD, cD, hGD1, hGD2, fun fnEnv parEnv stepVal lbLo lbHi hParEnv hEvSt hStPos hEvLB => ?_⟩
            rw [hOmvsLt _ hParSiLt] at hParEnv
            refine hMain fnEnv parEnv stepVal lbLo lbHi ?_ hEvSt hStPos hEvLB
            by_cases hEqP : ap.spec.loops.parentOf si.loopRef = ap.spec.loops.parentOf sa.ref
            · rw [hSaRef] at hEqP; simpa [hParSiNe, hEqP, hSaRef, hParNeR, ancOMV, par] using hParEnv
            · simpa [hParSiNe, beq_false_of_ne hEqP] using hParEnv
          · have hEqR : si.loopRef = r := by rw [hSaRef] at h2; dsimp [LoopRef] at *; omega
            rw [hEqR, hSfiAtR] at hSfk
            obtain ⟨hOth, rD, cD, hGD1, hGD2, hMain⟩ := q7 sak sfk rawB curB hSak (by simpa [hEqR, hSaRef] using hSfk) hRaw hCur
            refine ⟨hOth, rD, cD, hGD1, hGD2, fun fnEnv parEnv stepVal lbLo lbHi hParEnv hEvSt hStPos hEvLB => ?_⟩
            rw [hOmvsLt _ hParSiLt] at hParEnv
            refine hMain fnEnv parEnv stepVal lbLo lbHi ?_ hEvSt hStPos hEvLB
            simpa [hEqR, hSaRef, hParSiNe, hParNeR, ancOMV, par] using hParEnv
  -- Unpack `hInv` at `m = ap.spec.loops.size - 1`
  obtain ⟨h1, h2, h3, h4, h5, h6, h7, h8, h9⟩ := hInv
  have hMLen : (List.range (ap.spec.loops.size - 1)).length = ap.spec.loops.size - 1 := List.length_range
  rw [hMLen] at h2 h6 h7 h8 h9
  have hLeIff : ∀ r, r < ap.spec.loops.size → r ≤ ap.spec.loops.size - 1 := fun r hr => by omega
  exact ⟨h1, h2, h3, h4, h5,
    fun r hr1 hrLt => h6 r hr1 (hLeIff r hrLt),
    fun r hrLt b hb => h7 r (hLeIff r hrLt) b hb,
    fun r hr1 hrLt => h8 r hr1 (hLeIff r hrLt), h9⟩

/-- Certify `applyUserFoldFactors`: preserves `slideInfo?` and validates widened or static user folds. -/
theorem applyUserFoldFactors_props {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap)
    {sfs : List ScopeFoldInfo} {bfs1 bfs2 : List BufferFoldInfo} {nxt1 : Nat}
    (hNxtGe : ap.nextVarId ≤ nxt1)
    (hSfsLen : sfs.length = spec.loops.size - 1)
    (_hSfsRefs : ∀ k < sfs.length, ∃ sfi, sfs[k]? = some sfi ∧ sfi.ref = k + 1)
    (hOmvRng : ∀ sfi ∈ sfs, ∀ mv, sfi.origMinVar? = some mv → ap.nextVarId ≤ mv.id ∧ mv.id < nxt1)
    (hPrev1 : PrevBufFoldsInv ap (spec.loops.size - 1)
      (fun k => sfs.find? (fun s => s.ref == k))
      (fun k v => if k == 0 then getBoxAssoc ap.rootBounds v else (sfs.find? (fun s => s.ref == k)).bind (fun s => getBoxAssoc s.rawBounds v))
      (omvsOf ap sfs) bfs1)
    (hRawComp : ∀ r < spec.loops.size, ∀ b ∈ spec.buffers,
      ∃ rawB, (if r == 0 then getBoxAssoc ap.rootBounds b.sym else (sfs.find? (fun s => s.ref == r)).bind (fun s => getBoxAssoc s.rawBounds b.sym)) = some rawB ∧
        rawB.length = b.dims.length)
    (hRun : applyUserFoldFactors ap sfs bfs1 ⟨nxt1⟩ = .ok bfs2) :
    let sfiAt (k : LoopRef) : Option ScopeFoldInfo := sfs.find? (fun s => s.ref == k)
    let rawAt (k : LoopRef) (v : Var) : Option BoxExpr :=
      if k == 0 then getBoxAssoc ap.rootBounds v else (sfiAt k).bind (fun s => getBoxAssoc s.rawBounds v)
    bfs2.map (·.sym) = spec.buffers.map (·.sym) ∧
    (∀ v, (findBufFoldList? bfs2 v).bind (·.slideInfo?) = (findBufFoldList? bfs1 v).bind (·.slideInfo?)) ∧
    ∀ b ∈ spec.buffers, ∃ bf, findBufFoldList? bfs2 b.sym = some bf ∧
      bf.sym = b.sym ∧
      bf.foldFactors.length = b.dims.length ∧
      ((b.sym ∈ spec.inputs ∨ b.sym ∈ spec.outputs ∨ b.constant.isSome = true) →
        (∀ (d : Nat) (fi : DimFoldInfo), bf.foldFactors[d]? = some (some fi) → False) ∧ bf.slideInfo? = none) ∧
      ((spec.findProducer? b.sym).isNone = true → bf.slideInfo? = none) ∧
      (∀ (d : Nat) (fi : DimFoldInfo), bf.foldFactors[d]? = some (some fi) →
        DimFoldValidAt ap rawAt (omvsOf ap sfs) b d fi ∧
        ∀ si, bf.slideInfo? = some si → spec.loops.Ancestor fi.loopRef si.loopRef) ∧
      (∀ si, bf.slideInfo? = some si →
        1 ≤ si.loopRef ∧ si.loopRef < spec.loops.size ∧
        SlideValidAt ap sfiAt (omvsOf ap sfs) b si) := by
  have hspec := ha.spec_eq; have hv := ha.resolved_valid; subst hspec
  let sfiAt (k : LoopRef) : Option ScopeFoldInfo := sfs.find? (fun s => s.ref == k)
  let rawAt (k : LoopRef) (v : Var) : Option BoxExpr :=
    if k == 0 then getBoxAssoc ap.rootBounds v else (sfiAt k).bind (fun s => getBoxAssoc s.rawBounds v)
  let PUser (bfs : List BufferFoldInfo) : Prop :=
    bfs.map (·.sym) = ap.spec.buffers.map (·.sym) ∧
    (∀ v, (findBufFoldList? bfs v).bind (·.slideInfo?) = (findBufFoldList? bfs1 v).bind (·.slideInfo?)) ∧
    ∀ b ∈ ap.spec.buffers, ∃ bf, findBufFoldList? bfs b.sym = some bf ∧
      bf.sym = b.sym ∧
      bf.foldFactors.length = b.dims.length ∧
      ((b.sym ∈ ap.spec.inputs ∨ b.sym ∈ ap.spec.outputs ∨ b.constant.isSome = true) →
        (∀ (d : Nat) (fi : DimFoldInfo), bf.foldFactors[d]? = some (some fi) → False) ∧ bf.slideInfo? = none) ∧
      ((ap.spec.findProducer? b.sym).isNone = true → bf.slideInfo? = none) ∧
      (∀ (d : Nat) (fi : DimFoldInfo), bf.foldFactors[d]? = some (some fi) →
        DimFoldValidAt ap rawAt (omvsOf ap sfs) b d fi ∧
        ∀ si, bf.slideInfo? = some si → ap.spec.loops.Ancestor fi.loopRef si.loopRef) ∧
      (∀ si, bf.slideInfo? = some si →
        1 ≤ si.loopRef ∧ si.loopRef < ap.spec.loops.size ∧
        SlideValidAt ap sfiAt (omvsOf ap sfs) b si)
  have hInit : PUser bfs1 := by
    refine ⟨hPrev1.1, fun _ => rfl, fun b hb => ?_⟩
    obtain ⟨bf, hF, hS, hL, hE, hNP, hFolds, hSl⟩ := hPrev1.2 b hb
    exact ⟨bf, hF, hS, hL, hE, hNP,
      fun d fi hFi => let ⟨_, _, hDF, hAncSi⟩ := hFolds d fi hFi; ⟨hDF, hAncSi⟩,
      fun si hSi => let ⟨h1, h2, hSV⟩ := hSl si hSi; ⟨h1, by unfold LoopNest.size at *; dsimp [LoopRef] at *; omega, hSV⟩⟩
  unfold applyUserFoldFactors at hRun
  refine foldlM_except_inv (P := fun _ bfs => PUser bfs) ap.nodes bfs1 bfs2 hInit ?_ hRun
  intro doneN n remN bfsA bfsB hSplitN hPA hStepN
  have hnMem : n ∈ ap.nodes := by rw [hSplitN]; simp
  by_cases hExt : (n.isInput || n.isOutput || n.isConstant) = true
  · simp only [hExt, ↓reduceIte, Except.ok.injEq] at hStepN; subst bfsB; exact hPA
  · simp only [hExt, Bool.false_eq_true, ↓reduceIte] at hStepN
    have hStoreLt : n.storeAt < ap.spec.loops.size := by
      by_cases hBadSt : n.storeAt ≥ ap.spec.loops.size
      · simp [hBadSt] at hStepN
      · dsimp [LoopRef] at *; omega
    have hNotBadSt : ¬ n.storeAt ≥ ap.spec.loops.size := by dsimp [LoopRef] at *; omega
    simp only [hNotBadSt, ↓reduceIte] at hStepN
    have hNodeSymMem : n.sym ∈ ap.spec.buffers.map (·.sym) := by
      rw [← ha.nodes_map]; exact List.mem_map.mpr ⟨n, hnMem, rfl⟩
    obtain ⟨bN, hbNMem, hbNSym⟩ := List.mem_map.mp hNodeSymMem
    obtain ⟨n', hn'Find, _, hn'Expr, hInEq, hOutEq, hConstEq, hStoreEq, _⟩ := ha.nodes_complete bN hbNMem
    have hNodesNodup : (ap.nodes.map (·.sym)).Nodup := by rw [ha.nodes_map]; exact hv.buf_syms_nodup
    have hnEq : n' = n := by
      have hMem' := List.mem_of_find?_eq_some hn'Find
      have hSym' : n'.sym = bN.sym := beq_iff_eq.mp (List.find?_some (p := fun (x : BufferNode) => x.sym == bN.sym) hn'Find)
      obtain ⟨i1, hi1, hg1⟩ := List.getElem_of_mem hMem'
      obtain ⟨i2, hi2, hg2⟩ := List.getElem_of_mem hnMem
      have hEqIdx := nodup_getElem_eq hNodesNodup (by simpa using hi1) (by simpa using hi2)
        (by simp [hg1, hg2, hSym', hbNSym])
      subst hEqIdx; rw [← hg1, ← hg2]
    subst n'
    have hNotIn : bN.sym ∉ ap.spec.inputs := by
      have : n.isInput = false := by cases h0 : n.isInput <;> simp [h0] at hExt ⊢
      rw [this] at hInEq; simpa using hInEq.symm
    have hNotOut : bN.sym ∉ ap.spec.outputs := by
      have : n.isOutput = false := by cases h0 : n.isOutput <;> simp [h0] at hExt ⊢
      rw [this] at hOutEq; simpa using hOutEq.symm
    have hNotConst : bN.constant.isNone = true := by
      have : n.isConstant = false := by cases h0 : n.isConstant <;> simp [h0] at hExt ⊢
      cases hC : bN.constant with | none => rfl | some _ => rw [hC, this] at hConstEq; simp at hConstEq
    obtain ⟨rawBN, hRawBN, hRawBNLen⟩ := hRawComp n.storeAt hStoreLt bN hbNMem
    have hAllocEqRaw : (if n.storeAt == 0 then (getBoxAssoc ap.rootBounds n.sym).getD n.allocBounds
        else ((sfs.find? (fun s => s.ref == n.storeAt)).bind (fun s => getBoxAssoc s.rawBounds n.sym)).getD n.allocBounds) = rawBN := by
      rw [← hbNSym]
      by_cases h0 : n.storeAt = 0
      · simp only [h0, beq_self_eq_true, ↓reduceIte] at hRawBN ⊢; rw [hRawBN]; rfl
      · have hne : (n.storeAt == 0) = false := beq_false_of_ne h0
        simp only [hne, Bool.false_eq_true, ↓reduceIte] at hRawBN ⊢; rw [hRawBN]; rfl
    refine foldlM_except_inv (P := fun _ bfs => PUser bfs) (n.expr.dims.zipIdx) bfsA bfsB hPA ?_ hStepN
    intro doneD item remD bfs1' bfs2' hSplitD ⟨hMap1, hSl1, hBufs1⟩ hStD
    rcases item with ⟨de, d⟩
    have hItemMem : (de, d) ∈ n.expr.dims.zipIdx := by rw [hSplitD]; simp
    have hdLt : d < bN.dims.length := by
      obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hItemMem
      simp only [List.length_zipIdx] at hk
      rw [List.getElem_zipIdx] at hgk
      simp only [Nat.zero_add, Prod.mk.injEq] at hgk
      rw [← hgk.2, ← hn'Expr]; exact hk
    have hnd1 : (bfs1'.map (·.sym)).Nodup := by rw [hMap1]; exact hv.buf_syms_nodup
    dsimp only at hStD
    cases hUF : userConstFoldFactor? n.sym d de with
    | none => simp only [hUF, Except.ok.injEq] at hStD; subst bfs2'; exact ⟨hMap1, hSl1, hBufs1⟩
    | some k =>
      simp only [hUF] at hStD
      have hkPos : k > 0 := by
        unfold userConstFoldFactor? at hUF
        split at hUF; · simp at hUF
        · split at hUF
          · split at hUF
            · simp only [Option.some.injEq] at hUF; subst k; assumption
            · simp at hUF
          · simp at hUF
      obtain ⟨bfN, hFindN, hSymN, hLenN, hExtN, hNoProdN, hFoldsN, hSlideN⟩ := hBufs1 bN hbNMem
      have hFindNN : findBufFoldList? bfs1' n.sym = some bfN := hbNSym ▸ hFindN
      simp only [hFindNN, Option.bind_some] at hStD
      cases hCurFi : (bfN.foldFactors[d]?).bind id with
      | some fi =>
        simp only [hCurFi] at hStD
        by_cases hLe : fi.factor ≤ k
        · simp only [hLe, ↓reduceIte, Except.ok.injEq] at hStD; subst bfs2'
          have hGetFi : bfN.foldFactors[d]? = some (some fi) := by
            cases h0 : bfN.foldFactors[d]? with
            | none => simp [h0] at hCurFi
            | some x => cases x with | none => simp [h0] at hCurFi | some fi' => simp [h0] at hCurFi; subst fi'; rfl
          obtain ⟨hDF, hAncSi⟩ := hFoldsN d fi hGetFi
          refine ⟨(setDimFoldList_map_sym ..).trans hMap1, fun v => ?_, fun b hb => ?_⟩
          · by_cases hvEq : v = n.sym
            · subst hvEq; rw [setDimFoldList_find_self hnd1 hFindNN, ← hSl1 n.sym, hFindNN]; rfl
            · rw [setDimFoldList_find_ne hnd1 hvEq, hSl1 v]
          · by_cases hbEq : b.sym = n.sym
            · have hEqB : b = bN := Option.some.inj
                (((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hb, hbEq⟩).symm.trans
                 ((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hbNMem, hbNSym⟩))
              subst hEqB
              rw [← hbNSym]
              refine ⟨_, setDimFoldList_find_self hnd1 hFindN d { fi with factor := k }, hSymN, by simp [hLenN],
                fun hBad => by
                  rcases hBad with h1 | h2 | h3
                  · exact absurd h1 hNotIn
                  · exact absurd h2 hNotOut
                  · cases hC : b.constant <;> simp [hC] at hNotConst h3,
                hNoProdN, fun d' fi' hGet' => ?_, hSlideN⟩
              by_cases hdeq : d' = d
              · subst hdeq
                rw [List.getElem?_set_self (by omega)] at hGet'
                simp only [Option.some.injEq] at hGet'; subst fi'
                obtain ⟨q1, q2, q3, q4, q5, q6⟩ := hDF
                refine ⟨⟨hkPos, q2, q3, q4, q5, fun rawB hR fnEnv env eRaw hInt hSt hEv lo hi hG =>
                  le_trans (q6 rawB hR fnEnv env eRaw hInt hSt hEv lo hi hG) hLe⟩, hAncSi⟩
              · rw [List.getElem?_set_ne (Ne.symm hdeq)] at hGet'; exact hFoldsN d' fi' hGet'
            · obtain ⟨bf0, hF0, hRest⟩ := hBufs1 b hb
              exact ⟨bf0, (setDimFoldList_find_ne hnd1 hbEq ..).trans hF0, hRest⟩
        · simp [hLe] at hStD
      | none =>
        simp only [hCurFi, hAllocEqRaw] at hStD
        cases hGetD : rawBN[d]? with | none => simp [hGetD] at hStD | some allocD =>
        simp only [hGetD] at hStD
        by_cases hTAI : isTotalArithInterval allocD = true ∧ intervalAlwaysInt ap n.storeAt (omvsOf ap sfs n.storeAt) allocD = true
        · have hTAI' : isTotalArithInterval allocD = true ∧
              intervalAlwaysInt ap n.storeAt (sfs.filterMap fun s =>
                if ap.spec.loops.isAncestor s.ref n.storeAt then s.origMinVar?.map (s.ref, ·) else none) allocD = true := hTAI
          simp only [hTAI'.1, hTAI'.2, Bool.and_self, ↓reduceIte] at hStD
          cases hExtUB : constExtentUpperBound ⟨nxt1⟩ (.const 1) allocD with
          | none => simp [hExtUB] at hStD
          | some ext =>
            simp only [hExtUB] at hStD
            by_cases hExtLe : ext ≤ k
            · simp only [hExtLe, ↓reduceIte, Except.ok.injEq] at hStD; subst bfs2'
              obtain ⟨hT, hAI⟩ := hTAI
              have hOmvLt : ∀ p ∈ omvsOf ap sfs n.storeAt, p.2.id < nxt1 := by
                intro p hp
                obtain ⟨s, hs, _, hmo, _⟩ := mem_omvsOf_iff.mp hp
                exact (hOmvRng s hs p.2 hmo).2
              have hDummyNotMent : intervalMentionsVar ⟨nxt1⟩ allocD = false := by
                rw [intervalMentionsVar_eq_false_iff]
                rcases allocD with ⟨lo?, hi?⟩
                cases lo? with
                | none => simp [isTotalArithInterval] at hT
                | some loE =>
                  cases hi? with
                  | none => simp [isTotalArithInterval] at hT
                  | some hiE =>
                    simp only [isTotalArithInterval, Bool.and_eq_true] at hT
                    simp only [intervalAlwaysInt, Bool.and_eq_true] at hAI
                    constructor
                    · intro e he; simp only [Option.some.injEq] at he; subst e
                      cases hM : exprMentionsVar ⟨nxt1⟩ loE with
                      | false => rfl
                      | true =>
                        have hlt := isAlwaysIntVar_lt_next ha hNxtGe hOmvLt
                          (exprAlwaysInt_imp (isTotalArithExpr_noBufField hT.1) hAI.1 hM)
                        dsimp only at hlt; omega
                    · intro e he; simp only [Option.some.injEq] at he; subst e
                      cases hM : exprMentionsVar ⟨nxt1⟩ hiE with
                      | false => rfl
                      | true =>
                        have hlt := isAlwaysIntVar_lt_next ha hNxtGe hOmvLt
                          (exprAlwaysInt_imp (isTotalArithExpr_noBufField hT.2) hAI.2 hM)
                        dsimp only at hlt; omega
              have hDFNew : DimFoldValidAt ap rawAt (omvsOf ap sfs) bN d ⟨k, k, n.storeAt⟩ := by
                refine ⟨hkPos, hStoreLt, hStoreEq ▸ LoopNest.Ancestor.refl _, ?_, fun hne => absurd hStoreEq hne, ?_⟩
                · intro prod hProd
                  exact hStoreEq ▸ resolved_storeAt_encloses_computeAt hv hbNMem hProd
                · intro rawB hRaw fnEnv env eRaw hInt _ hEv lo hi hGetE
                  have hRawEq : rawB = rawBN := Option.some.inj (hRaw.symm.trans hRawBN)
                  subst rawB
                  obtain ⟨oi, hGetE2, hEvD⟩ := (evalPureBox_getElem?_ok hEv).2 d allocD hGetD
                  rw [hGetE, Option.some.injEq] at hGetE2; subst oi
                  have hEvD' : evalPureInterval fnEnv (env.set ⟨nxt1⟩ (.int 0)) allocD = .ok (some lo, some hi) := by
                    rw [evalPureInterval_set_nonmention hDummyNotMent]; exact hEvD
                  have hSound := (constExtentUpperBound_sound hExtUB).2 fnEnv (env.set ⟨nxt1⟩ (.int 0)) 0 1 lo hi hT
                    (by simp [Env.set]) (evalPureInt_const ..) ?_ ?_ hEvD'
                  · dsimp only; omega
                  · intro e he v hvm
                    rcases allocD with ⟨lo?, hi?⟩; dsimp only at he; rw [he] at hT hAI
                    cases hi? with | none => simp [isTotalArithInterval] at hT | some hiE =>
                    simp only [isTotalArithInterval, Bool.and_eq_true] at hT
                    simp only [intervalAlwaysInt, Bool.and_eq_true] at hAI
                    have hvAI := exprAlwaysInt_imp (isTotalArithExpr_noBufField hT.1) hAI.1 hvm
                    have hne : v ≠ ⟨nxt1⟩ := fun heq => by
                      have hlt := isAlwaysIntVar_lt_next ha hNxtGe hOmvLt hvAI; rw [heq] at hlt; dsimp only at hlt; omega
                    rw [Env.set_ne env (.int 0) hne]
                    exact isAlwaysIntVar_imp_intEnv ha hStoreLt hInt hvAI
                  · intro e he v hvm
                    rcases allocD with ⟨lo?, hi?⟩; dsimp only at he; rw [he] at hT hAI
                    cases lo? with | none => simp [isTotalArithInterval] at hT | some loE =>
                    simp only [isTotalArithInterval, Bool.and_eq_true] at hT
                    simp only [intervalAlwaysInt, Bool.and_eq_true] at hAI
                    have hvAI := exprAlwaysInt_imp (isTotalArithExpr_noBufField hT.2) hAI.2 hvm
                    have hne : v ≠ ⟨nxt1⟩ := fun heq => by
                      have hlt := isAlwaysIntVar_lt_next ha hNxtGe hOmvLt hvAI; rw [heq] at hlt; dsimp only at hlt; omega
                    rw [Env.set_ne env (.int 0) hne]
                    exact isAlwaysIntVar_imp_intEnv ha hStoreLt hInt hvAI
              refine ⟨(setDimFoldList_map_sym ..).trans hMap1, fun v => ?_, fun b hb => ?_⟩
              · by_cases hvEq : v = n.sym
                · subst hvEq; rw [setDimFoldList_find_self hnd1 hFindNN, ← hSl1 n.sym, hFindNN]; rfl
                · rw [setDimFoldList_find_ne hnd1 hvEq, hSl1 v]
              · by_cases hbEq : b.sym = n.sym
                · have hEqB : b = bN := Option.some.inj
                    (((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hb, hbEq⟩).symm.trans
                     ((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hbNMem, hbNSym⟩))
                  subst hEqB
                  rw [← hbNSym]
                  refine ⟨_, setDimFoldList_find_self hnd1 hFindN d ⟨k, k, n.storeAt⟩, hSymN, by simp [hLenN],
                    fun hBad => by
                      rcases hBad with h1 | h2 | h3
                      · exact absurd h1 hNotIn
                      · exact absurd h2 hNotOut
                      · cases hC : b.constant <;> simp [hC] at hNotConst h3,
                    hNoProdN, fun d' fi' hGet' => ?_, hSlideN⟩
                  by_cases hdeq : d' = d
                  · subst hdeq
                    rw [List.getElem?_set_self (by omega)] at hGet'
                    simp only [Option.some.injEq] at hGet'; subst fi'
                    refine ⟨hDFNew, fun si hSi => ?_⟩
                    obtain ⟨h1, _, hSV⟩ := hSlideN si hSi
                    exact hStoreEq ▸ LoopNest.Ancestor.trans hSV.2.2.1
                      (LoopNest.Ancestor.step (Nat.ne_of_gt h1) (LoopNest.Ancestor.refl _))
                  · rw [List.getElem?_set_ne (Ne.symm hdeq)] at hGet'; exact hFoldsN d' fi' hGet'
                · obtain ⟨bf0, hF0, hRest⟩ := hBufs1 b hb
                  exact ⟨bf0, (setDimFoldList_find_ne hnd1 hbEq ..).trans hF0, hRest⟩
            · simp [hExtLe] at hStD
        · have hNotTAI' : ¬ (isTotalArithInterval allocD = true ∧
              intervalAlwaysInt ap n.storeAt (sfs.filterMap fun s =>
                if ap.spec.loops.isAncestor s.ref n.storeAt then s.origMinVar?.map (s.ref, ·) else none) allocD = true) := hTAI
          simp [hNotTAI'] at hStD

/-- Main Stage 3a soundness theorem: every `FoldedPipeline` produced by `slideAndFold` satisfies `FoldedValid`. -/
theorem slideAndFold_valid {spec : PipelineSpec} {ap : AnalyzedPipeline} {fp : FoldedPipeline}
    (ha : AnalyzedValid spec ap) (hRun : slideAndFold ap = .ok fp) :
    FoldedValid spec fp := by
  have hspec := ha.spec_eq; have hv := ha.resolved_valid; subst hspec
  unfold slideAndFold at hRun
  simp only [bind, Except.bind] at hRun
  set initBufFolds : List BufferFoldInfo :=
    ap.nodes.map fun n => { sym := n.sym, foldFactors := List.replicate n.expr.dims.length none, slideInfo? := none }
  split at hRun; · cases hRun
  rename_i resAll hAll
  rcases resAll with ⟨sfs, bfs1, nxt1⟩
  dsimp only at hRun
  split at hRun; · cases hRun
  rename_i bfs2 hUser
  simp only [Except.ok.injEq] at hRun; subst fp
  have hInitMap : initBufFolds.map (·.sym) = ap.spec.buffers.map (·.sym) := by
    simp only [initBufFolds, List.map_map]; exact ha.nodes_map
  have hInitBufs : PrevBufFoldsInv ap 0 (fun _ => none) (fun _ _ => none) (fun _ => []) initBufFolds := by
    refine ⟨hInitMap, fun b hb => ?_⟩
    obtain ⟨n, hnFind, _, hnExpr, _⟩ := ha.nodes_complete b hb
    have hNodesNd : (ap.nodes.map (·.sym)).Nodup := by rw [ha.nodes_map]; exact hv.buf_syms_nodup
    have hBfMem : ({ sym := n.sym, foldFactors := List.replicate n.expr.dims.length none, slideInfo? := none } : BufferFoldInfo) ∈ initBufFolds :=
      List.mem_map.mpr ⟨n, List.mem_of_find?_eq_some hnFind, rfl⟩
    have hnSym : n.sym = b.sym := beq_iff_eq.mp (List.find?_some (p := fun (x : BufferNode) => x.sym == b.sym) hnFind)
    have hFindBf : findBufFoldList? initBufFolds b.sym =
        some { sym := n.sym, foldFactors := List.replicate n.expr.dims.length none, slideInfo? := none } := by
      unfold findBufFoldList?
      refine (List.find?_eq_some_iff_append (p := fun (bf : BufferFoldInfo) => bf.sym == b.sym)).mpr
        ⟨by simp [hnSym], ?_⟩
      obtain ⟨pre, suf, hSp⟩ := List.append_of_mem hBfMem
      refine ⟨pre, suf, hSp, fun y hy => ?_⟩
      have hNdBf : (initBufFolds.map (·.sym)).Nodup := by rw [hInitMap]; exact hv.buf_syms_nodup
      rw [hSp, List.map_append, List.map_cons, List.nodup_append] at hNdBf
      have hne : y.sym ≠ n.sym := fun he =>
        hNdBf.2.2 y.sym (List.mem_map.mpr ⟨y, hy, rfl⟩) n.sym List.mem_cons_self he
      rw [hnSym] at hne; simp [beq_false_of_ne hne]
    refine ⟨_, hFindBf, hnSym, by simp [hnExpr],
      fun _ => ⟨fun d fi h => by simp [List.getElem?_replicate] at h, rfl⟩,
      fun _ => rfl,
      fun d fi h => by simp [List.getElem?_replicate] at h,
      fun si h => by simp at h⟩
  obtain ⟨hNxt1Ge, hSfsLen, hSfsRefs, hOmvNd, hOmvRng, hScP, hBndP, hRelP, hPrev1⟩ :=
    slideAndFoldAllLoops_props ha le_rfl hInitBufs hAll
  have hRawComp : ∀ r < ap.spec.loops.size, ∀ b ∈ ap.spec.buffers,
      ∃ rawB, (if r == 0 then getBoxAssoc ap.rootBounds b.sym else (sfs.find? (fun s => s.ref == r)).bind (fun s => getBoxAssoc s.rawBounds b.sym)) = some rawB ∧
        rawB.length = b.dims.length := by
    intro r hr b hb
    obtain ⟨rawB, _, hR, _, hRL, _⟩ := hBndP r hr b hb
    exact ⟨rawB, hR, hRL⟩
  obtain ⟨hMap2, hSl2Eq, hBufs2⟩ :=
    applyUserFoldFactors_props ha hNxt1Ge hSfsLen hSfsRefs hOmvRng hPrev1 hRawComp hUser
  -- Conversion helpers between `OkVarWithOMV` / `IntEnvWithOMV` and `OkVarAtFoldScope` / `FoldIntEnv`
  let fp : FoldedPipeline := { base := ap, scopeFolds := sfs, bufFolds := bfs2, nextVarId := nxt1 }
  have hSfsFind := sfs_find?_of_refs hSfsRefs
  have hOkConv : ∀ r < ap.spec.loops.size, ∀ v,
      OkVarWithOMV ap r (omvsOf ap sfs r) v → OkVarAtFoldScope fp r v := by
    intro r hr v hvOk
    rcases hvOk with hBase | ⟨a, mv, hMem, hAnc, hEqV⟩
    · exact Or.inl hBase
    · obtain ⟨s, hs, _, hmo, hEqA⟩ := mem_omvsOf_iff.mp hMem
      obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hs
      obtain ⟨s', hs', hRef'⟩ := hSfsRefs k hk
      rw [List.getElem?_eq_getElem hk, hgk, Option.some.injEq] at hs'; subst s'
      have hFindS : fp.findScopeFold? s.ref = some s := by
        dsimp only [fp, FoldedPipeline.findScopeFold?]; rw [hRef']
        exact hSfsFind.1 k hk s (by rw [List.getElem?_eq_getElem hk, hgk])
      refine Or.inr ⟨s.ref, s, mv, by rw [hRef']; exact Nat.succ_pos k, hEqA ▸ hAnc, hFindS, hmo, hEqV⟩
  have hEnvConv : ∀ r < ap.spec.loops.size, ∀ env,
      FoldIntEnv fp r env → IntEnvWithOMV ap r (omvsOf ap sfs r) env := by
    intro r hr env ⟨h1, h2, h3, h4⟩
    refine ⟨h1, h2, h3, fun a mv hMem hAnc => ?_⟩
    obtain ⟨s, hs, _, hmo, hEqA⟩ := mem_omvsOf_iff.mp hMem
    obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hs
    obtain ⟨s', hs', hRef'⟩ := hSfsRefs k hk
    rw [List.getElem?_eq_getElem hk, hgk, Option.some.injEq] at hs'; subst s'
    have hFindS : fp.findScopeFold? s.ref = some s := by
      dsimp only [fp, FoldedPipeline.findScopeFold?]; rw [hRef']
      exact hSfsFind.1 k hk s (by rw [List.getElem?_eq_getElem hk, hgk])
    exact h4 s.ref s mv (by rw [hRef']; exact Nat.succ_pos k) (hEqA ▸ hAnc) hFindS hmo
  have hSlEqAt : ∀ sym si, fp.slideInfoOf sym = some si ↔ ∃ bf, findBufFoldList? bfs1 sym = some bf ∧ bf.slideInfo? = some si := by
    intro sym si
    dsimp only [fp, FoldedPipeline.slideInfoOf, FoldedPipeline.findBufFold?]
    change (findBufFoldList? bfs2 sym).bind (·.slideInfo?) = some si ↔ _
    rw [hSl2Eq sym]
    cases hF : findBufFoldList? bfs1 sym with
    | none => simp
    | some bf => simp
  refine {
    base_valid := ha
    nextVarId_ge := hNxt1Ge
    scopeFolds_len := hSfsLen
    scopeFolds_refs := hSfsRefs
    origMinVars_nodup := hOmvNd
    origMinVars_range := hOmvRng
    scopeFolds_complete := fun r hr1 hrLt => by
      obtain ⟨sfi, sa, h1, h2, h3, h4, h5, h6, h7, h8, h9, h10⟩ := hScP r hr1 hrLt
      have hParLt : ap.spec.loops.parentOf r < ap.spec.loops.size :=
        Nat.lt_trans (LoopNest.parentOf_lt hv.tree_wf (Nat.ne_of_gt hr1) hrLt) hrLt
      refine ⟨sfi, sa, h1, h2, h3,
        ⟨fun e he => exprSafe_mono (hOkConv _ hParLt) (h4.1 e he),
         fun e he => exprSafe_mono (hOkConv _ hParLt) (h4.2 e he)⟩, h5,
        ⟨fun e he => exprSafe_mono (hOkConv _ hParLt) (h6.1 e he),
         fun e he => exprSafe_mono (hOkConv _ hParLt) (h6.2 e he)⟩, h7, h8, h9, h10⟩
    bounds_complete := fun r hrLt b hb => by
      obtain ⟨rB, cB, h1, h2, h3, h4, h5, h6, h7⟩ := hBndP r hrLt b hb
      refine ⟨rB, cB, h1, h2, h3, h4,
        fun iv hiv => let ⟨a, c⟩ := h5 iv hiv
          ⟨fun e he => exprSafe_mono (hOkConv r hrLt) (a e he),
           fun e he => exprSafe_mono (hOkConv r hrLt) (c e he)⟩,
        fun iv hiv => let ⟨a, c⟩ := h6 iv hiv
          ⟨fun e he => exprSafe_mono (hOkConv r hrLt) (a e he),
           fun e he => exprSafe_mono (hOkConv r hrLt) (c e he)⟩, h7⟩
    bounds_rel_parent := fun r hr1 hrLt sa sfi hSa hSfi b hb pR pC rB cB hpR hpC hrB hcB => by
      obtain ⟨c1, c2, c3, c4, c5, c6⟩ := hRelP r hr1 hrLt sa sfi hSa hSfi b hb pR pC rB cB hpR hpC hrB hcB
      refine ⟨c1, c2, c3, c4,
        fun hNoSl => c5 fun bf si hF hS => hNoSl si ((hSlEqAt b.sym si).mpr ⟨bf, hF, hS⟩),
        fun hni si hSl hne hAnc =>
          let ⟨bf, hF, hS⟩ := (hSlEqAt b.sym si).mp hSl; c6 hni bf si hF hS hne hAnc⟩
    bufFolds_map := hMap2
    bufFolds_valid := fun b hb => by
      obtain ⟨bf, hF, hS, hL, hE, hNP, hFolds, hSl⟩ := hBufs2 b hb
      refine ⟨bf, hF, hS, hL, hE, hNP, fun d fi hFi => ?_, fun si hSi => ?_⟩
      · obtain ⟨⟨q1, q2, q3, q4, q5, q6⟩, hAncSi⟩ := hFolds d fi hFi
        refine ⟨q1, q2, q3, q4, q5, hAncSi, fun rawB hR fnEnv env eRaw hInt hSt hEv lo hi hGet =>
          q6 rawB hR fnEnv env eRaw (hEnvConv fi.loopRef q2 env hInt) hSt hEv lo hi hGet⟩
      · obtain ⟨_, _, ⟨q1, q2, q3, q4, q5, q6, q7⟩⟩ := hSl si hSi
        have hParLt : ap.spec.loops.parentOf si.loopRef < ap.spec.loops.size :=
          Nat.lt_trans (LoopNest.parentOf_lt hv.tree_wf (Nat.ne_of_gt q1) q2) q2
        refine ⟨q1, q2, q3, q4, q5, q6, fun sa sfi rawB curB hSa hSfi hRaw hCur => ?_⟩
        have hNe0 : (si.loopRef == 0) = false := beq_false_of_ne (Nat.ne_of_gt q1)
        have hSfi' : sfs.find? (fun s => s.ref == si.loopRef) = some sfi := hSfi
        have hRaw' : getBoxAssoc sfi.rawBounds b.sym = some rawB := by
          simpa [fp, FoldedPipeline.rawBoundsAt, FoldedPipeline.findScopeFold?, hNe0, hSfi'] using hRaw
        have hCur' : getBoxAssoc sfi.curBounds b.sym = some curB := by
          simpa [fp, FoldedPipeline.curBoundsAt, FoldedPipeline.findScopeFold?, hNe0, hSfi'] using hCur
        obtain ⟨hOth, rD, cD, hG1, hG2, hMain⟩ := q7 sa sfi rawB curB hSa hSfi' hRaw' hCur'
        exact ⟨hOth, rD, cD, hG1, hG2, fun fnEnv parEnv stepVal lbLo lbHi hParEnv hEvSt hStPos hEvLB =>
          hMain fnEnv parEnv stepVal lbLo lbHi (hEnvConv _ hParLt parEnv hParEnv) hEvSt hStPos hEvLB⟩
  }

/-! ### Stage 3a Completeness Monotonicity (`slideAndFold_mono_reqBox`) -/

/-- Reconstruct `SanFuncsEvalEq` directly from `AnalyzedValid` + `EnvSoundAt`. -/
theorem analyzedValid_sanFuncsEvalEq {spec : PipelineSpec} {ap : AnalyzedPipeline}
    {fnEnv : PureExprEnv} {rootEnv sanEnv : Env}
    (ha : AnalyzedValid spec ap)
    (hSound : ap.sanitizer.EnvSoundAt fnEnv [] rootEnv sanEnv sanEnv) :
    SanFuncsEvalEq fnEnv ap.sanitizer rootEnv sanEnv ap.sanFuncs :=
  { inputCrop_eq := fun sf hsf i sinp inp hgi hgo d icS icO hdS hdO =>
      let ⟨_, _, _, _, _, _, _, _, _, _, _, h2, _⟩ := (ha.sanFuncs_props sf hsf).2.2.1 i sinp inp hgi hgo
      (h2 hSound).2.2.2.1 d icS icO hdS hdO
    bounds_eq := fun sf hsf i sinp inp hgi hgo {dimBounds} hSoundOut hDL d ivS ivO hdS hdO =>
      let ⟨_, _, _, _, _, _, _, _, _, _, _, _, h3⟩ := (ha.sanFuncs_props sf hsf).2.2.1 i sinp inp hgi hgo
      h3 (dimBounds := dimBounds) hSoundOut hDL d ivS ivO hdS hdO }

/-- Every interval in `box` evaluates cleanly to a bounded integer interval `(some lo, some hi)`. -/
def BoxEvalOk (fnEnv : PureExprEnv) (env : Env) (box : BoxExpr) : Prop :=
  ∀ iv ∈ box, ∃ lo hi : Int, evalPureInterval fnEnv env iv = .ok (some lo, some hi)

theorem boxEvalOk_of_boxDimSub {fnEnv : PureExprEnv} {env : Env} {box : BoxExpr} {conc : Box}
    (hBnd : isBoundedBox box = true) (hSub : BoxDimSub fnEnv env box conc) :
    BoxEvalOk fnEnv env box := by
  intro iv hiv
  obtain ⟨d, hd, hgd⟩ := List.getElem_of_mem hiv
  have hdC : d < conc.length := by rw [← hSub.1]; exact hd
  obtain ⟨lo, hi, hEv, _⟩ := boxDimSub_bounded_eval hBnd hSub d iv conc[d]
    (by rw [List.getElem?_eq_getElem hd, hgd]) (List.getElem?_eq_getElem hdC)
  exact ⟨lo, hi, hEv⟩

theorem boxEvalOk_boxUnion {fnEnv : PureExprEnv} {env : Env} {a b : BoxExpr}
    (hLen : a.length = b.length)
    (haS : BoxSafe (fun _ => True) a) (hbS : BoxSafe (fun _ => True) b)
    (ha : BoxEvalOk fnEnv env a) (hb : BoxEvalOk fnEnv env b) :
    BoxEvalOk fnEnv env (boxUnion a b) := by
  intro iv hiv
  simp only [boxUnion, List.mem_map, List.mem_range] at hiv
  rcases hiv with ⟨d, hd, rfl⟩
  have hdA : d < a.length := by omega
  have hdB : d < b.length := by omega
  simp only [List.getElem?_eq_getElem hdA, List.getElem?_eq_getElem hdB]
  obtain ⟨la, haV, hEvA⟩ := ha a[d] (List.getElem_mem hdA)
  obtain ⟨lb, hbV, hEvB⟩ := hb b[d] (List.getElem_mem hdB)
  have hEvU := evalPureInterval_emptyAwareIntervalUnion (haS _ (List.getElem_mem hdA)) (hbS _ (List.getElem_mem hdB)) hEvA hEvB
  by_cases h1 : haV < la
  · exact ⟨lb, hbV, by simpa [optIntervalEmptyAwareUnion, h1] using hEvU⟩
  · by_cases h2 : hbV < lb
    · exact ⟨la, haV, by simpa [optIntervalEmptyAwareUnion, h1, h2] using hEvU⟩
    · exact ⟨min la lb, max haV hbV, by simpa [optIntervalEmptyAwareUnion, h1, h2] using hEvU⟩

theorem optIntervalSubset_intersect_right (la ha lb hb : Int) :
    OptIntervalSubset (optIntervalIntersect (some la, some ha) (some lb, some hb)) (some lb, some hb) := by
  simp only [optIntervalIntersect]
  right
  refine ⟨?_, ?_⟩
  · intro l hl; simp only [Option.some.injEq] at hl; subst l; exact ⟨max la lb, rfl, le_max_right la lb⟩
  · intro u hu; simp only [Option.some.injEq] at hu; subst u; exact ⟨min ha hb, rfl, min_le_right ha hb⟩

theorem boxDimSub_stripAndIntersectReq {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap) {r : LoopRef} (hrLt : r < spec.loops.size)
    {omvs : List (LoopRef × Var)} {fnEnv : PureExprEnv} {env : Env}
    (hInt : IntEnvWithOMV ap r omvs env)
    {reqB parB : BoxExpr} {conc : Box}
    (hLen : reqB.length = parB.length)
    (hParS : BoxSafe (fun _ => True) parB)
    (hParBnd : isBoundedBox parB = true)
    (hReqEv : BoxEvalOk fnEnv env reqB)
    (hParSub : BoxDimSub fnEnv env parB conc) :
    BoxDimSub fnEnv env (stripAndIntersectReq ap r omvs reqB parB) conc := by
  have hspec := ha.spec_eq; subst hspec
  have hSLen : (stripAndIntersectReq ap r omvs reqB parB).length = parB.length := by
    rw [stripAndIntersectReq_length, hLen, Nat.max_self]
  refine ⟨hSLen.trans hParSub.1, fun d siv civ hsiv hciv => ?_⟩
  have hdP : d < parB.length := by
    have := (List.getElem?_eq_some_iff.mp hsiv).1; omega
  have hdR : d < reqB.length := by omega
  have hGetP : parB[d]? = some parB[d] := List.getElem?_eq_getElem hdP
  have hGetR : reqB[d]? = some reqB[d] := List.getElem?_eq_getElem hdR
  have hsiv' : (stripAndIntersectReq ap r omvs reqB parB)[d]? = some siv := hsiv
  unfold stripAndIntersectReq at hsiv'
  rw [List.getElem?_map, List.getElem?_range (by omega)] at hsiv'
  simp only [Option.map_some, Option.some.injEq, hGetR, hGetP] at hsiv'
  subst siv
  obtain ⟨pLo, pHi, hEvP, hSubP⟩ := boxDimSub_bounded_eval hParBnd hParSub d parB[d] civ hGetP hciv
  have ⟨aLo, aHi, hEvA⟩ : ∃ aLo aHi : Int,
      evalPureInterval fnEnv env
        (if (isTotalArithInterval (stripEmptyGuardReq reqB[d]) && intervalAlwaysInt ap r omvs (stripEmptyGuardReq reqB[d])) = true
         then stripEmptyGuardReq reqB[d] else reqB[d]) = .ok (some aLo, some aHi) := by
    split
    · rename_i hTAI
      simp only [Bool.and_eq_true] at hTAI
      exact evalPureInterval_total_of_alwaysInt ha hrLt hInt hTAI.1 hTAI.2
    · exact hReqEv reqB[d] (List.getElem_mem hdR)
  have hEvI := evalPureInterval_intersect (hParS parB[d] (List.getElem_mem hdP)) hEvA hEvP
  exact ⟨optIntervalIntersect (some aLo, some aHi) (some pLo, some pHi), hEvI,
    optIntervalSubset_trans (optIntervalSubset_intersect_right aLo aHi pLo pHi) hSubP⟩

theorem boxDimSub_set_slidLo {fnEnv : PureExprEnv} {env : Env}
    {rawB : BoxExpr} {conc : Box} {d : Nat} {rawLo rawHi slidLo : Expr} {sLo : Int}
    (hSub : BoxDimSub fnEnv env rawB conc)
    (hBnd : isBoundedBox rawB = true)
    (hGet : rawB[d]? = some ⟨some rawLo, some rawHi⟩)
    (hEvS : evalPureInt fnEnv env slidLo = .ok sLo)
    (hGe : ∀ rLo, evalPureInt fnEnv env rawLo = .ok rLo → rLo ≤ sLo) :
    BoxDimSub fnEnv env (rawB.set d ⟨some slidLo, some rawHi⟩) conc := by
  refine ⟨by simp [hSub.1], fun dim siv civ hsiv hciv => ?_⟩
  by_cases hdeq : dim = d
  · subst hdeq
    have hdLt : dim < rawB.length := (List.getElem?_eq_some_iff.mp hGet).1
    rw [List.getElem?_set_self hdLt, Option.some.injEq] at hsiv; subst siv
    obtain ⟨rLo, rHi, hEvR, hSubR⟩ := boxDimSub_bounded_eval hBnd hSub dim _ civ hGet hciv
    obtain ⟨hRLo, hRHi⟩ := (evalPureInterval_iff fnEnv env ⟨some rawLo, some rawHi⟩ (some rLo) (some rHi)).mp hEvR
    dsimp only [OptEndpointEval] at hRLo hRHi
    have hLe := hGe rLo hRLo
    have hEvNew : evalPureInterval fnEnv env ⟨some slidLo, some rawHi⟩ = .ok (some sLo, some rHi) :=
      (evalPureInterval_iff fnEnv env ⟨some slidLo, some rawHi⟩ (some sLo) (some rHi)).mpr ⟨hEvS, hRHi⟩
    have hSubNew : OptIntervalSubset (some sLo, some rHi) (some rLo, some rHi) :=
      Or.inr ⟨fun l hl => by simp at hl; subst l; exact ⟨sLo, rfl, hLe⟩,
              fun u hu => by simp at hu; subst u; exact ⟨rHi, rfl, le_rfl⟩⟩
    exact ⟨(some sLo, some rHi), hEvNew, optIntervalSubset_trans hSubNew hSubR⟩
  · rw [List.getElem?_set_ne (Ne.symm hdeq)] at hsiv
    exact hSub.2 dim siv civ hsiv hciv

theorem foldl_inv_rem {α β : Type} {P : List α → β → Prop} {f : β → α → β} :
    ∀ (xs : List α) (init : β),
      P [] init →
      (∀ done x rem acc, xs = done ++ x :: rem → acc = done.foldl f init →
        P done acc → P (done ++ [x]) (f acc x)) →
      P xs (xs.foldl f init) := by
  intro xs init h0 hStep
  suffices ∀ (pref suff : List α) (acc : β),
      xs = pref ++ suff → acc = pref.foldl f init → P pref acc → P (pref ++ suff) (suff.foldl f acc) by
    simpa using this [] xs init rfl rfl h0
  intro pref suff
  induction suff generalizing pref with
  | nil => intro acc _ _ hP; simpa using hP
  | cons x rest ih =>
    intro acc hEq hAcc hP
    have hNext := hStep pref x rest acc hEq hAcc hP
    have hEq' : xs = (pref ++ [x]) ++ rest := by simpa [List.append_assoc] using hEq
    have hAcc' : f acc x = (pref ++ [x]).foldl f init := by simp [List.foldl_append, hAcc]
    simpa [List.foldl_cons, List.append_assoc] using ih (pref ++ [x]) (f acc x) hEq' hAcc' hNext

theorem foldlM_except_inv_rem {α β ε : Type} {P : List α → β → Prop} {f : β → α → Except ε β} :
    ∀ (xs : List α) (init fin : β),
      P [] init →
      (∀ done x rem a b, xs = done ++ x :: rem → P done a → f a x = .ok b →
        rem.foldlM f b = .ok fin → P (done ++ [x]) b) →
      xs.foldlM f init = .ok fin → P xs fin := by
  intro xs init fin h0 hStep hRun
  suffices ∀ (pref suff : List α) (acc : β),
      xs = pref ++ suff → P pref acc → suff.foldlM f acc = .ok fin → P (pref ++ suff) fin by
    simpa using this [] xs init rfl h0 hRun
  intro pref suff
  induction suff generalizing pref with
  | nil =>
    intro acc _ hP hF
    simp only [List.foldlM_nil, pure, Except.pure, Except.ok.injEq] at hF
    subst fin; simpa using hP
  | cons x rest ih =>
    intro acc hEq hP hF
    simp only [List.foldlM_cons, bind, Except.bind] at hF
    cases h1 : f acc x with
    | error _ => simp [h1] at hF
    | ok b =>
      simp only [h1] at hF
      have hNext := hStep pref x rest acc b hEq hP h1 hF
      have hEq' : xs = (pref ++ [x]) ++ rest := by simpa [List.append_assoc] using hEq
      simpa [List.append_assoc] using ih (pref ++ [x]) b hEq' hNext hF

theorem boxDimSub_boxIntersect_right {fnEnv : PureExprEnv} {env : Env} {a b : BoxExpr} {conc : Box}
    (hLen : a.length = b.length)
    (hbS : BoxSafe (fun _ => True) b)
    (hbBnd : isBoundedBox b = true)
    (haEv : BoxEvalOk fnEnv env a)
    (hbSub : BoxDimSub fnEnv env b conc) :
    BoxDimSub fnEnv env (boxIntersect a b) conc := by
  have hILen : (boxIntersect a b).length = b.length := by rw [boxIntersect_length, hLen, Nat.max_self]
  refine ⟨hILen.trans hbSub.1, fun d siv civ hsiv hciv => ?_⟩
  have hdB : d < b.length := by have := (List.getElem?_eq_some_iff.mp hsiv).1; omega
  have hdA : d < a.length := by omega
  have hsiv' : (boxIntersect a b)[d]? = some siv := hsiv
  unfold boxIntersect at hsiv'
  rw [List.getElem?_map, List.getElem?_range (by omega)] at hsiv'
  simp only [Option.map_some, Option.some.injEq, List.getElem?_eq_getElem hdA, List.getElem?_eq_getElem hdB] at hsiv'
  subst siv
  obtain ⟨aLo, aHi, hEvA⟩ := haEv a[d] (List.getElem_mem hdA)
  obtain ⟨bLo, bHi, hEvB, hSubB⟩ := boxDimSub_bounded_eval hbBnd hbSub d b[d] civ (List.getElem?_eq_getElem hdB) hciv
  have hEvI := evalPureInterval_intersect (hbS b[d] (List.getElem_mem hdB)) hEvA hEvB
  exact ⟨optIntervalIntersect (some aLo, some aHi) (some bLo, some bHi), hEvI,
    optIntervalSubset_trans (optIntervalSubset_intersect_right aLo aHi bLo bHi) hSubB⟩

theorem boxDimSub_set_slidLo_on {fnEnv : PureExprEnv} {env : Env}
    {rawB curB : BoxExpr} {conc : Box} {d : Nat} {rawLo rawHi slidLo : Expr} {sLo : Int}
    (hRawSub : BoxDimSub fnEnv env rawB conc)
    (hCurSub : BoxDimSub fnEnv env curB conc)
    (hRawBnd : isBoundedBox rawB = true)
    (hGet : rawB[d]? = some ⟨some rawLo, some rawHi⟩)
    (hEvS : evalPureInt fnEnv env slidLo = .ok sLo)
    (hGe : ∀ rLo, evalPureInt fnEnv env rawLo = .ok rLo → rLo ≤ sLo) :
    BoxDimSub fnEnv env (curB.set d ⟨some slidLo, some rawHi⟩) conc := by
  refine ⟨by simp [hCurSub.1], fun dim siv civ hsiv hciv => ?_⟩
  by_cases hdeq : dim = d
  · subst hdeq
    have hdLt : dim < curB.length := by
      have h1 := (List.getElem?_eq_some_iff.mp hGet).1
      have h2 := hRawSub.1; have h3 := hCurSub.1; omega
    rw [List.getElem?_set_self hdLt, Option.some.injEq] at hsiv; subst siv
    obtain ⟨rLo, rHi, hEvR, hSubR⟩ := boxDimSub_bounded_eval hRawBnd hRawSub dim _ civ hGet hciv
    obtain ⟨hRLo, hRHi⟩ := (evalPureInterval_iff fnEnv env ⟨some rawLo, some rawHi⟩ (some rLo) (some rHi)).mp hEvR
    dsimp only [OptEndpointEval] at hRLo hRHi
    have hLe := hGe rLo hRLo
    have hEvNew : evalPureInterval fnEnv env ⟨some slidLo, some rawHi⟩ = .ok (some sLo, some rHi) :=
      (evalPureInterval_iff fnEnv env ⟨some slidLo, some rawHi⟩ (some sLo) (some rHi)).mpr ⟨hEvS, hRHi⟩
    have hSubNew : OptIntervalSubset (some sLo, some rHi) (some rLo, some rHi) :=
      Or.inr ⟨fun l hl => by simp at hl; subst l; exact ⟨sLo, rfl, hLe⟩,
              fun u hu => by simp at hu; subst u; exact ⟨rHi, rfl, le_rfl⟩⟩
    exact ⟨(some sLo, some rHi), hEvNew, optIntervalSubset_trans hSubNew hSubR⟩
  · rw [List.getElem?_set_ne (Ne.symm hdeq)] at hsiv
    exact hCurSub.2 dim siv civ hsiv hciv

/-! #### `origMinVar?` Monotonicity Helpers -/

theorem computeSlideChoice_origMinVar_mono (sa : ScopeAnalysis) (origLMin? : Option Expr)
    (stD : LoopFoldState) (rawD : IntervalExpr) (rawLo newMin : Expr) :
    ∀ mv, stD.origMinVar? = some mv →
      (computeSlideChoice sa origLMin? stD rawD rawLo newMin).1.origMinVar? = some mv := by
  intro mv hmv
  unfold computeSlideChoice; dsimp only
  cases origLMin?.bind (fun origMin =>
      if !exprMentionsVar sa.loopVar origMin then findWarmupShift sa.loopVar sa.step origMin stD.curShift rawD else none) with
  | some _ => exact hmv
  | none => simp [hmv]

theorem slideDimStep_origMinVar_mono (ap : AnalyzedPipeline) (sa : ScopeAnalysis)
    (origLMin? : Option Expr) (ancOMV : List (LoopRef × Var)) (f : Func) (bufSym : Var)
    (rawB : BoxExpr) (allCons isTiled stepTotalOk : Bool)
    (acc : LoopFoldState × BoxExpr) (item : IntervalExpr × Nat) :
    ∀ mv, acc.1.origMinVar? = some mv →
      (slideDimStep ap sa origLMin? ancOMV f bufSym rawB allCons isTiled stepTotalOk acc item).1.origMinVar? = some mv := by
  intro mv hmv
  rcases acc with ⟨st, curB⟩; rcases item with ⟨iv, d⟩
  unfold slideDimStep; dsimp only
  by_cases h1 : ((match findBufFoldList? st.bufFolds bufSym with | some bf => (bf.foldFactors[d]?.bind id).isSome | none => true) || !intervalMentionsVar sa.loopVar iv) = true
  · simp only [h1, ↓reduceIte]; exact hmv
  · simp only [h1, Bool.false_eq_true, ↓reduceIte]
    by_cases h2 : (!(isTotalArithInterval iv && intervalAlwaysInt ap sa.ref (match st.origMinVar? with | some mv => (sa.ref, mv) :: ancOMV | none => ancOMV) iv)) = true
    · simp only [h2, ↓reduceIte]; exact hmv
    · simp only [h2, Bool.false_eq_true, ↓reduceIte]
      by_cases h3 : proveDisjoint sa.loopVar sa.step iv = true
      · simp only [h3, ↓reduceIte]
        cases allCons
        · exact hmv
        · cases constExtentUpperBound sa.loopVar sa.step iv with
          | none => exact hmv
          | some _ => split_ifs <;> exact hmv
      · simp only [h3, Bool.false_eq_true, ↓reduceIte]
        by_cases h4 : (!isTiled && !(match findBufFoldList? st.bufFolds bufSym with | some bf => bf.slideInfo?.isSome | none => true) && stepTotalOk && producerComputesFullCurAt ap sa.ref f bufSym && canSlideOutput f sa.loopVar bufSym d st.rawMap rawB) = true
        · simp only [h4, ↓reduceIte]
          cases iv.min with
          | none => exact hmv
          | some rawLo =>
            cases iv.max with
            | none => exact hmv
            | some rawHi =>
              dsimp only
              by_cases h5 : (isMonoNonDec sa.loopVar rawLo && isMonoNonDec sa.loopVar rawHi) = true
              · simp only [h5, ↓reduceIte]
                exact computeSlideChoice_origMinVar_mono sa origLMin? st iv rawLo _ mv hmv
              · simp only [h5, Bool.false_eq_true, ↓reduceIte]; exact hmv
        · simp only [h4, Bool.false_eq_true, ↓reduceIte]; exact hmv

theorem slideOutputDims_origMinVar_mono (ap : AnalyzedPipeline) (sa : ScopeAnalysis)
    (origLMin? : Option Expr) (ancOMV : List (LoopRef × Var)) (f : Func) (bufSym : Var)
    (rawB : BoxExpr) (allCons isTiled stepTotalOk : Bool)
    (items : List (IntervalExpr × Nat)) (acc : LoopFoldState × BoxExpr) :
    ∀ mv, acc.1.origMinVar? = some mv →
      (items.foldl (slideDimStep ap sa origLMin? ancOMV f bufSym rawB allCons isTiled stepTotalOk) acc).1.origMinVar? = some mv := by
  induction items generalizing acc with
  | nil => intro mv hmv; exact hmv
  | cons x rest ih =>
    intro mv hmv
    exact ih _ mv (slideDimStep_origMinVar_mono ap sa origLMin? ancOMV f bufSym rawB allCons isTiled stepTotalOk acc x mv hmv)

theorem slideFuncOutputStep_origMinVar_mono (ap : AnalyzedPipeline) (sa : ScopeAnalysis)
    (origLMin? : Option Expr) (crops : List (Var × Nat)) (ancOMV : List (LoopRef × Var))
    (f : Func) (stepTotalOk : Bool) (st : LoopFoldState) (o : FuncOutput) :
    ∀ mv, st.origMinVar? = some mv →
      (slideFuncOutputStep ap sa origLMin? crops ancOMV f stepTotalOk st o).origMinVar? = some mv := by
  intro mv hmv
  unfold slideFuncOutputStep
  dsimp only
  split
  · exact hmv
  · split
    · exact slideOutputDims_origMinVar_mono ap sa origLMin? ancOMV f o.buffer _ _ _ stepTotalOk _ (st, _) mv hmv
    · exact hmv

theorem slideFuncOutputStep_foldl_origMinVar_mono (ap : AnalyzedPipeline) (sa : ScopeAnalysis)
    (origLMin? : Option Expr) (crops : List (Var × Nat)) (ancOMV : List (LoopRef × Var))
    (f : Func) (stepTotalOk : Bool) (os : List FuncOutput) (st : LoopFoldState) :
    ∀ mv, st.origMinVar? = some mv →
      (os.foldl (slideFuncOutputStep ap sa origLMin? crops ancOMV f stepTotalOk) st).origMinVar? = some mv := by
  induction os generalizing st with
  | nil => intro mv hmv; exact hmv
  | cons o rest ih =>
    intro mv hmv
    exact ih _ mv (slideFuncOutputStep_origMinVar_mono ap sa origLMin? crops ancOMV f stepTotalOk st o mv hmv)

theorem slideLoopFunc_origMinVar_mono (ap : AnalyzedPipeline) (sa : ScopeAnalysis)
    (origLB : IntervalExpr) (crops : List (Var × Nat))
    (parRaw parCur : List (Var × BoxExpr)) (ancOMV : List (LoopRef × Var))
    (st st' : LoopFoldState) (fid : FuncId)
    (hRun : slideLoopFunc ap sa origLB crops parRaw parCur ancOMV st fid = .ok st') :
    ∀ mv, st.origMinVar? = some mv → st'.origMinVar? = some mv := by
  intro mv hmv
  unfold slideLoopFunc at hRun
  simp only [bind, Except.bind] at hRun
  cases hFind : ap.findSanFunc? fid with
  | none => simp [hFind] at hRun
  | some sf =>
    simp only [hFind] at hRun
    split at hRun; · cases hRun
    rename_i rawCur1 _
    set st1Mid : LoopFoldState := { st with rawMap := rawCur1.1, curMap := rawCur1.2 }
    set stepTotalOk := isTotalArithExpr sa.step && exprAlwaysInt ap 0 [] sa.step
    set st2 := sf.orig.outputs.foldl (slideFuncOutputStep ap sa origLB.min crops ancOMV sf.orig stepTotalOk) st1Mid
    have hSt2Omv : st2.origMinVar? = some mv :=
      slideFuncOutputStep_foldl_origMinVar_mono ap sa origLB.min crops ancOMV sf.orig stepTotalOk sf.orig.outputs st1Mid mv hmv
    split at hRun; · cases hRun
    split at hRun; · cases hRun
    split at hRun
    · split at hRun
      · split at hRun
        · split at hRun
          · cases hRun
          · simp only [Except.ok.injEq] at hRun; subst st'; exact hSt2Omv
        · simp only [Except.ok.injEq] at hRun; subst st'; exact hSt2Omv
      · cases hRun
    · simp only [Except.ok.injEq] at hRun; subst st'; exact hSt2Omv

theorem slideLoopFunc_foldlM_origMinVar_mono (ap : AnalyzedPipeline) (sa : ScopeAnalysis)
    (origLB : IntervalExpr) (crops : List (Var × Nat))
    (parRaw parCur : List (Var × BoxExpr)) (ancOMV : List (LoopRef × Var))
    (fids : List FuncId) (st st' : LoopFoldState)
    (hRun : fids.foldlM (slideLoopFunc ap sa origLB crops parRaw parCur ancOMV) st = .ok st') :
    ∀ mv, st.origMinVar? = some mv → st'.origMinVar? = some mv := by
  induction fids generalizing st with
  | nil =>
    simp only [List.foldlM_nil, pure, Except.pure, Except.ok.injEq] at hRun
    subst st'; intro _ h; exact h
  | cons fid rest ih =>
    simp only [List.foldlM_cons, bind, Except.bind] at hRun
    cases h1 : slideLoopFunc ap sa origLB crops parRaw parCur ancOMV st fid with
    | error _ => simp [h1] at hRun
    | ok stMid =>
      simp only [h1] at hRun
      intro mv hmv
      exact ih stMid hRun mv (slideLoopFunc_origMinVar_mono ap sa origLB crops parRaw parCur ancOMV st stMid fid h1 mv hmv)

/-- Monotonicity of `slideDimStep` fold over `rawB.zipIdx`: preserves `BoxSafe (fun _ => True)`,
    `isBoundedBox`, and `BoxDimSub` against `reqBox`. -/
theorem slideOutputDims_mono {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap) {sa : ScopeAnalysis}
    (hr1 : 1 ≤ sa.ref) (hrLt : sa.ref < spec.loops.size)
    (hLvEq : sa.loopVar = ap.resolved.loopVar sa.ref)
    {origLMin? : Option Expr} {ancOMV : List (LoopRef × Var)}
    {f : Func} {bO : BufferExpr} {rawB curB0 : BoxExpr}
    {allCons isTiled stepTotalOk : Bool}
    {stD : LoopFoldState} {finalOmv? : Option Var}
    {fnEnv : PureExprEnv} {curEnv : Env} {reqBox : Var → Box}
    (hStepT : stepTotalOk = true → isTotalArithExpr sa.step = true ∧ exprAlwaysInt ap 0 [] sa.step = true)
    (_hRawSafe : BoxSafe (fun _ => True) rawB) (hRawBnd : isBoundedBox rawB = true)
    (hRawSub : BoxDimSub fnEnv curEnv rawB (reqBox bO.sym))
    (hCurSafe : BoxSafe (fun _ => True) curB0) (hCurBnd : isBoundedBox curB0 = true)
    (hCurSub : BoxDimSub fnEnv curEnv curB0 (reqBox bO.sym))
    (hIntFinal : IntEnvWithOMV ap sa.ref
      (match finalOmv? with | some mv => (sa.ref, mv) :: ancOMV | none => ancOMV) curEnv)
    (hOmvReach : ∀ mv,
      (rawB.zipIdx.foldl (slideDimStep ap sa origLMin? ancOMV f bO.sym rawB allCons isTiled stepTotalOk) (stD, curB0)).1.origMinVar? = some mv →
      finalOmv? = some mv) :
    let res := rawB.zipIdx.foldl (slideDimStep ap sa origLMin? ancOMV f bO.sym rawB allCons isTiled stepTotalOk) (stD, curB0)
    BoxSafe (fun _ => True) res.2 ∧
    isBoundedBox res.2 = true ∧
    BoxDimSub fnEnv curEnv res.2 (reqBox bO.sym) := by
  have hspec := ha.spec_eq; have hv := ha.resolved_valid; subst hspec
  set finalOMV := match finalOmv? with | some mv => (sa.ref, mv) :: ancOMV | none => ancOMV
  let PD (_ : List (IntervalExpr × Nat)) (acc : LoopFoldState × BoxExpr) : Prop :=
    BoxSafe (fun _ => True) acc.2 ∧ isBoundedBox acc.2 = true ∧ BoxDimSub fnEnv curEnv acc.2 (reqBox bO.sym)
  suffices hPD : PD rawB.zipIdx (rawB.zipIdx.foldl (slideDimStep ap sa origLMin? ancOMV f bO.sym rawB allCons isTiled stepTotalOk) (stD, curB0)) from hPD
  refine foldl_inv_rem rawB.zipIdx (stD, curB0) ⟨hCurSafe, hCurBnd, hCurSub⟩ ?_
  intro done item rem acc hSplit hAccEq ⟨hCS, hCB, hCSub⟩
  rcases acc with ⟨st, curB⟩; rcases item with ⟨rawD, d⟩
  have hItemMem : (rawD, d) ∈ rawB.zipIdx := by rw [hSplit]; simp
  have hGetRawD : rawB[d]? = some rawD := by
    obtain ⟨k, hk, hgk⟩ := List.getElem_of_mem hItemMem
    have hk' : k < rawB.length := by simpa using hk
    rw [List.getElem_zipIdx, Prod.mk.injEq] at hgk
    rcases hgk with ⟨rfl, rfl⟩; simp [hk']
  have hOmvStToFinal : ∀ mv, st.origMinVar? = some mv → finalOmv? = some mv := by
    intro mv hmv
    apply hOmvReach mv
    have hEq : rawB.zipIdx.foldl (slideDimStep ap sa origLMin? ancOMV f bO.sym rawB allCons isTiled stepTotalOk) (stD, curB0) =
        ((rawD, d) :: rem).foldl (slideDimStep ap sa origLMin? ancOMV f bO.sym rawB allCons isTiled stepTotalOk) (st, curB) := by
      rw [hSplit, List.foldl_append, ← hAccEq]
    rw [hEq]
    exact slideOutputDims_origMinVar_mono ap sa origLMin? ancOMV f bO.sym rawB allCons isTiled stepTotalOk ((rawD, d) :: rem) (st, curB) mv hmv
  unfold slideDimStep
  dsimp only
  by_cases hSkip : ((match findBufFoldList? st.bufFolds bO.sym with | some bf => (bf.foldFactors[d]?.bind id).isSome | none => true) || !intervalMentionsVar sa.loopVar rawD) = true
  · simp only [hSkip, ↓reduceIte]; exact ⟨hCS, hCB, hCSub⟩
  · simp only [hSkip, Bool.false_eq_true, ↓reduceIte]
    by_cases hNotTAI : (!(isTotalArithInterval rawD && intervalAlwaysInt ap sa.ref (match st.origMinVar? with | some mv => (sa.ref, mv) :: ancOMV | none => ancOMV) rawD)) = true
    · simp only [hNotTAI, ↓reduceIte]; exact ⟨hCS, hCB, hCSub⟩
    · simp only [hNotTAI, Bool.false_eq_true, ↓reduceIte]
      by_cases hDisj : proveDisjoint sa.loopVar sa.step rawD = true
      · simp only [hDisj, ↓reduceIte]
        cases allCons
        · exact ⟨hCS, hCB, hCSub⟩
        · cases constExtentUpperBound sa.loopVar sa.step rawD with
          | none => exact ⟨hCS, hCB, hCSub⟩
          | some _ => split_ifs <;> exact ⟨hCS, hCB, hCSub⟩
      · simp only [hDisj, Bool.false_eq_true, ↓reduceIte]
        by_cases hSlideGuard : (!isTiled && !(match findBufFoldList? st.bufFolds bO.sym with | some bf => bf.slideInfo?.isSome | none => true) && stepTotalOk && producerComputesFullCurAt ap sa.ref f bO.sym && canSlideOutput f sa.loopVar bO.sym d st.rawMap rawB) = true
        · simp only [hSlideGuard, ↓reduceIte]
          have hTAI : isTotalArithInterval rawD = true ∧
              intervalAlwaysInt ap sa.ref (match st.origMinVar? with | some mv => (sa.ref, mv) :: ancOMV | none => ancOMV) rawD = true := by
            simpa [Bool.and_eq_true] using hNotTAI
          have hStepOk : stepTotalOk = true := by
            have h1 := hSlideGuard; simp only [Bool.and_eq_true] at h1; exact h1.1.1.2
          obtain ⟨hStT, hStAI⟩ := hStepT hStepOk
          cases hMin : rawD.min with
          | none => exact ⟨hCS, hCB, hCSub⟩
          | some rawLo =>
            cases hMax : rawD.max with
            | none => exact ⟨hCS, hCB, hCSub⟩
            | some rawHi =>
              dsimp only
              by_cases hMono : (isMonoNonDec sa.loopVar rawLo && isMonoNonDec sa.loopVar rawHi) = true
              · simp only [hMono, ↓reduceIte]
                have hSubStToFinal : ∀ p ∈ (match st.origMinVar? with | some mv => (sa.ref, mv) :: ancOMV | none => ancOMV),
                    p ∈ finalOMV := by
                  intro p hp
                  cases hO : st.origMinVar? with
                  | none =>
                    simp only [hO] at hp; dsimp only [finalOMV]
                    cases finalOmv? with | none => exact hp | some _ => exact List.mem_cons_of_mem _ hp
                  | some mv =>
                    rw [hO] at hp; dsimp only [finalOMV]; rw [hOmvStToFinal mv hO]; exact hp
                have hLoT : isTotalArithExpr rawLo = true := by
                  have h1 := hTAI.1; simp [isTotalArithInterval, hMin, hMax] at h1; exact h1.1
                have hHiT : isTotalArithExpr rawHi = true := by
                  have h1 := hTAI.1; simp [isTotalArithInterval, hMin, hMax] at h1; exact h1.2
                have hLoAI : exprAlwaysInt ap sa.ref finalOMV rawLo = true := by
                  have h1 := hTAI.2; simp [intervalAlwaysInt, hMin, hMax] at h1
                  exact exprAlwaysInt_mono hv.tree_wf hrLt (LoopNest.Ancestor.refl _) hSubStToFinal (isTotalArithExpr_noBufField hLoT) h1.1
                have hHiAI : exprAlwaysInt ap sa.ref finalOMV rawHi = true := by
                  have h1 := hTAI.2; simp [intervalAlwaysInt, hMin, hMax] at h1
                  exact exprAlwaysInt_mono hv.tree_wf hrLt (LoopNest.Ancestor.refl _) hSubStToFinal (isTotalArithExpr_noBufField hHiT) h1.2
                obtain ⟨hPrevT, hPrevAI, _, _⟩ := evalPureInt_prevHi_spec ha hr1 hrLt hStT hStAI hHiT hHiAI
                rw [← hLvEq] at hPrevT hPrevAI
                set prevHi := substVar sa.loopVar (.sub (.var sa.loopVar) sa.step) rawHi
                set newMin := Expr.max rawLo (.add prevHi (.const 1))
                have hAddT : isTotalArithExpr (.add prevHi (.const 1)) = true := by simp [Expr.add, isTotalArithExpr, hPrevT]
                have hNewMinT : isTotalArithExpr newMin = true := by simp [newMin, Expr.max, isTotalArithExpr, hLoT, hAddT]
                have hNewMinAI : exprAlwaysInt ap sa.ref finalOMV newMin = true := by
                  unfold exprAlwaysInt; simp only [Bool.not_eq_true']
                  cases hu : exprUsesVarPred (fun v => !isAlwaysIntVar ap sa.ref finalOMV v) newMin with
                  | false => rfl
                  | true =>
                    exfalso
                    obtain ⟨v, hvP, hvm⟩ := exprUsesVarPred_imp_mentionsVar newMin hu
                    simp only [newMin, Expr.max, Expr.add, exprMentionsVar, Bool.or_eq_true, Bool.or_false] at hvm
                    rcases hvm with h1 | h2
                    · have := exprAlwaysInt_imp (isTotalArithExpr_noBufField hLoT) hLoAI h1; simp [this] at hvP
                    · have := exprAlwaysInt_imp (isTotalArithExpr_noBufField hPrevT) hPrevAI h2; simp [this] at hvP
                obtain ⟨rLoVal, hEvRLo⟩ := evalPureInt_total_of_alwaysInt (fnEnv := fnEnv) ha hrLt hIntFinal hLoT hLoAI
                obtain ⟨nmVal, hEvNM⟩ := evalPureInt_total_of_alwaysInt (fnEnv := fnEnv) ha hrLt hIntFinal hNewMinT hNewMinAI
                set sc := computeSlideChoice sa origLMin? st rawD rawLo newMin
                have hScOmvToFinal : ∀ mv, sc.1.origMinVar? = some mv → finalOmv? = some mv := by
                  intro mv hmv
                  apply hOmvReach mv
                  have hEq : rawB.zipIdx.foldl (slideDimStep ap sa origLMin? ancOMV f bO.sym rawB allCons isTiled stepTotalOk) (stD, curB0) =
                      rem.foldl (slideDimStep ap sa origLMin? ancOMV f bO.sym rawB allCons isTiled stepTotalOk)
                        (slideDimStep ap sa origLMin? ancOMV f bO.sym rawB allCons isTiled stepTotalOk (st, curB) (rawD, d)) := by
                    rw [hSplit, List.foldl_append, List.foldl_cons, ← hAccEq]
                  rw [hEq]
                  apply slideOutputDims_origMinVar_mono ap sa origLMin? ancOMV f bO.sym rawB allCons isTiled stepTotalOk rem
                  have hEqSt : (slideDimStep ap sa origLMin? ancOMV f bO.sym rawB allCons isTiled stepTotalOk (st, curB) (rawD, d)).1.origMinVar? =
                      sc.1.origMinVar? := by
                    unfold slideDimStep; dsimp only
                    simp only [hSkip, hNotTAI, hDisj, hSlideGuard, Bool.false_eq_true, ↓reduceIte, hMin, hMax, hMono]
                    rfl
                  rw [hEqSt]; exact hmv
                have hSlidProps : ExprSafe (fun _ => True) sc.2 ∧
                    ∃ sLo, evalPureInt fnEnv curEnv sc.2 = .ok sLo ∧
                      ∀ rLo, evalPureInt fnEnv curEnv rawLo = .ok rLo → rLo ≤ sLo := by
                  dsimp only [sc, computeSlideChoice]
                  cases hBndW : origLMin?.bind (fun origMin =>
                      if !exprMentionsVar sa.loopVar origMin then findWarmupShift sa.loopVar sa.step origMin st.curShift rawD else none) with
                  | some _ =>
                    refine ⟨⟨isTotalArithExpr_isPure hNewMinT, isTotalArithExpr_noBufField hNewMinT, fun _ _ => trivial⟩,
                      nmVal, hEvNM, fun rLo hRLo => ?_⟩
                    obtain ⟨rLo', hRLo', hLe⟩ := (evalPureInt_slidLo_ge_rawLo (isTotalArithExpr_isPure hLoT) (isTotalArithExpr_isPure hAddT)).1 nmVal hEvNM
                    rw [hRLo, Except.ok.injEq] at hRLo'; subst rLo'; exact hLe
                  | none =>
                    set mv : Var := match st.origMinVar? with | some mv => mv | none => ⟨st.nextVarId⟩
                    have hScOmv : sc.1.origMinVar? = some mv := by
                      dsimp only [sc, computeSlideChoice]; rw [hBndW]
                      cases hO : st.origMinVar? <;> simp [mv, hO]
                    have hFinMv : finalOmv? = some mv := hScOmvToFinal mv hScOmv
                    have hMvIn : (sa.ref, mv) ∈ finalOMV := by dsimp only [finalOMV]; rw [hFinMv]; exact List.mem_cons_self
                    obtain ⟨mvVal, hEvMv⟩ := hIntFinal.2.2.2 sa.ref mv hMvIn (LoopNest.Ancestor.refl _)
                    obtain ⟨lvVal, hEvLv⟩ := hIntFinal.2.2.1 sa.ref hr1 (LoopNest.Ancestor.refl _)
                    rw [← hLvEq] at hEvLv
                    have hEvLe : evalPureInt fnEnv curEnv (.le (.var sa.loopVar) (.var mv)) =
                        .ok (ofBool (decide (lvVal ≤ mvVal))) :=
                      evalPureInt_binOp (op := .le) rfl (evalPureInt_var_ok hEvLv) (evalPureInt_var_ok hEvMv)
                    have hEvSel : evalPureInt fnEnv curEnv (Expr.select (.le (.var sa.loopVar) (.var mv)) rawLo newMin) =
                        .ok (if lvVal ≤ mvVal then rLoVal else nmVal) := by
                      have h1 := evalPureInt_select (isTotalArithExpr_isPure hLoT) (isTotalArithExpr_isPure hNewMinT) hEvLe
                      rw [hEvRLo, hEvNM] at h1
                      by_cases hLe : lvVal ≤ mvVal <;> simpa [hLe, ofBool] using h1
                    have hSelSafe : ExprSafe (fun _ => True) (Expr.select (.le (.var sa.loopVar) (.var mv)) rawLo newMin) :=
                      ⟨by simp [Expr.le, isPureExpr, isTotalArithExpr_isPure hLoT, isTotalArithExpr_isPure hNewMinT],
                       by simp [Expr.le, exprHasNoBufField, isTotalArithExpr_noBufField hLoT, isTotalArithExpr_noBufField hNewMinT],
                       fun _ _ => trivial⟩
                    refine ⟨by cases hO : st.origMinVar? <;> simpa [mv, hO] using hSelSafe,
                      if lvVal ≤ mvVal then rLoVal else nmVal,
                      by cases hO : st.origMinVar? <;> simpa [mv, hO] using hEvSel,
                      fun rLo hRLo => ?_⟩
                    obtain ⟨rLo', hRLo', hLe⟩ := (evalPureInt_slidLo_ge_rawLo (isTotalArithExpr_isPure hLoT) (isTotalArithExpr_isPure hAddT)).2 (.le (.var sa.loopVar) (.var mv)) _
                      (by cases hO : st.origMinVar? <;> simpa [mv, hO] using hEvSel)
                    rw [hRLo, Except.ok.injEq] at hRLo'; subst rLo'; exact hLe
                obtain ⟨hSlidSafe, sLo, hEvS, hGeS⟩ := hSlidProps
                have hRawHiSafe : ExprSafe (fun _ => True) rawHi :=
                  ⟨isTotalArithExpr_isPure hHiT, isTotalArithExpr_noBufField hHiT, fun _ _ => trivial⟩
                have hNewIvSafe : IntervalSafe (fun _ => True) ⟨some sc.2, some rawHi⟩ :=
                  ⟨fun e he => by simp at he; subst e; exact hSlidSafe,
                   fun e he => by simp at he; subst e; exact hRawHiSafe⟩
                have hRawDEq : rawD = ⟨some rawLo, some rawHi⟩ := by rcases rawD with ⟨a, b⟩; simp at hMin hMax; rw [hMin, hMax]
                refine ⟨fun iv hiv => ?_, ?_, ?_⟩
                · rcases mem_list_set_imp hiv with hOld | rfl
                  · exact hCS iv hOld
                  · exact hNewIvSafe
                · unfold isBoundedBox; rw [List.all_eq_true]
                  intro iv hiv
                  rcases mem_list_set_imp hiv with hOld | rfl
                  · exact List.all_eq_true.mp hCB iv hOld
                  · rfl
                · exact boxDimSub_set_slidLo_on hRawSub hCSub hRawBnd (hRawDEq ▸ hGetRawD) hEvS hGeS
              · simp only [hMono, Bool.false_eq_true, ↓reduceIte]; exact ⟨hCS, hCB, hCSub⟩
        · simp only [hSlideGuard, Bool.false_eq_true, ↓reduceIte]; exact ⟨hCS, hCB, hCSub⟩

/-- Single-loop `loopBounds` evaluation under `parEnv` whenever parent `parCur` bounds satisfy `BoxDimSub`. -/
theorem slideAndFoldOneLoop_loopBounds_eval {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap) {sa : ScopeAnalysis}
    (hr1 : 1 ≤ sa.ref) (hrLt : sa.ref < spec.loops.size)
    {parRaw parCur : List (Var × BoxExpr)} {ancOMV : List (LoopRef × Var)}
    {bfs0 bfs1 : List BufferFoldInfo} {nxt0 nxt1 : Nat} {sfi : ScopeFoldInfo}
    {fnEnv : PureExprEnv} {parEnv : Env} {reqBox : Var → Box}
    (hParComplete : ∀ b ∈ spec.buffers, ∃ pCur, getBoxAssoc parCur b.sym = some pCur ∧
      pCur.length = b.dims.length ∧ BoxSafe (fun _ => True) pCur ∧
      (b.sym ∉ spec.inputs → isBoundedBox pCur = true))
    (hParSubCur : ∀ b ∈ spec.buffers, b.constant.isNone = true →
      ∀ box, getBoxAssoc parCur b.sym = some box → BoxDimSub fnEnv parEnv box (reqBox b.sym))
    (hRun : slideAndFoldOneLoop ap sa parRaw parCur ancOMV bfs0 nxt0 = .ok (sfi, bfs1, nxt1)) :
    ∃ lo hi : Int, evalPureInterval fnEnv parEnv sfi.loopBounds = .ok (some lo, some hi) := by
  have hspec := ha.spec_eq; have hv := ha.resolved_valid; subst hspec
  obtain ⟨hCropsNe, _, hCropsValid⟩ := hv.loopCrops_valid sa.ref hr1 hrLt
  unfold slideAndFoldOneLoop at hRun
  simp only [bind, Except.bind] at hRun
  split at hRun; · cases hRun
  rename_i lBounds? hFoldLB
  split at hRun
  · rename_i origLB
    split at hRun; · cases hRun
    split at hRun; · cases hRun
    split at hRun; · cases hRun
    rename_i st1 _
    simp only [Except.ok.injEq, Prod.mk.injEq] at hRun
    obtain ⟨rfl, _, _⟩ := hRun
    -- Certify `origLB` evaluates to `(some oLo, some oHi)`.
    let PE (done : List (Var × Nat)) (acc? : Option IntervalExpr) : Prop :=
      (done = [] → acc? = none) ∧
      (done ≠ [] → ∃ acc lo hi, acc? = some acc ∧
        IntervalSafe (fun _ => True) acc ∧
        evalPureInterval fnEnv parEnv acc = .ok (some lo, some hi))
    have hPE : PE (ap.resolved.loopCrops sa.ref) (some origLB) := by
      refine foldlM_except_inv (P := PE) (ap.resolved.loopCrops sa.ref) none (some origLB)
        ⟨fun _ => rfl, fun h => absurd rfl h⟩ ?_ hFoldLB
      intro done p rem acc? acc?' hSplit ⟨hNil, hNe⟩ hStep
      rcases p with ⟨buf, dim⟩
      have hpMem : (buf, dim) ∈ ap.resolved.loopCrops sa.ref := by rw [hSplit]; simp
      obtain ⟨fP, b, hProd, hfb, hdLt, _, _, _⟩ := hCropsValid buf dim hpMem
      have hbMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
      obtain ⟨hfP, oP, hoP, hoEq⟩ := (findProducer?_some_iff hv.all_out_bufs_nodup).mp hProd
      have hNotIn : b.sym ∉ ap.spec.inputs := fun hi =>
        let ⟨_, _, _, hNoP⟩ := hv.inputs_valid b.sym hi
        hNoP fP hfP oP hoP (hoEq.trans hbMem.2.symm)
      have hNotConst : b.constant.isNone = true := by
        cases hc : b.constant with | none => rfl | some _ =>
        exact absurd (hoEq.trans hbMem.2.symm) ((hv.buffers_disjoint_args_lets b hbMem.1).2.2 (by simp [hc]) fP hfP oP hoP)
      cases hpb : getBoxAssoc parCur buf with | none => simp [hpb] at hStep | some pb =>
      simp only [hpb] at hStep
      cases hpiv : pb[dim]? with | none => simp [hpiv] at hStep | some piv =>
      simp only [hpiv] at hStep
      by_cases hBad : (!isBoundedInterval piv) = true
      · simp [hBad] at hStep
      · simp only [hBad, Bool.false_eq_true, ↓reduceIte, Except.ok.injEq] at hStep; subst acc?'
        obtain ⟨pb', hpb', hPbLen, hPbSafe, hPbBnd⟩ := hParComplete b hbMem.1
        have hpbB : getBoxAssoc parCur b.sym = some pb := hbMem.2 ▸ hpb
        rw [hpbB, Option.some.injEq] at hpb'; subst pb'
        have hSubPb := hParSubCur b hbMem.1 hNotConst pb hpbB
        have hdLtReq : dim < (reqBox b.sym).length := by rw [← hSubPb.1, hPbLen]; exact hdLt
        obtain ⟨pLo, pHi, hEvPiv, _⟩ :=
          boxDimSub_bounded_eval (hPbBnd hNotIn) hSubPb dim piv (reqBox b.sym)[dim] hpiv (List.getElem?_eq_getElem hdLtReq)
        refine ⟨fun h => by simp at h, fun _ => ?_⟩
        cases hAcc : acc? with
        | none => exact ⟨piv, pLo, pHi, rfl, hPbSafe piv (List.mem_of_getElem? hpiv), hEvPiv⟩
        | some acc =>
          have hDoneNe : done ≠ [] := by intro h; rw [hNil h] at hAcc; simp at hAcc
          obtain ⟨acc0, loA, hiA, hAcc0, hAccSafeT, hEvA⟩ := hNe hDoneNe
          rw [hAcc, Option.some.injEq] at hAcc0; subst acc0
          have hEvU := evalPureInterval_emptyAwareIntervalUnion hAccSafeT (hPbSafe piv (List.mem_of_getElem? hpiv)) hEvA hEvPiv
          by_cases h1 : hiA < loA
          · exact ⟨emptyAwareIntervalUnion acc piv, pLo, pHi, rfl,
              intervalSafe_emptyAwareIntervalUnion hAccSafeT (hPbSafe piv (List.mem_of_getElem? hpiv)),
              by simpa [optIntervalEmptyAwareUnion, h1] using hEvU⟩
          · by_cases h2 : pHi < pLo
            · exact ⟨emptyAwareIntervalUnion acc piv, loA, hiA, rfl,
                intervalSafe_emptyAwareIntervalUnion hAccSafeT (hPbSafe piv (List.mem_of_getElem? hpiv)),
                by simpa [optIntervalEmptyAwareUnion, h1, h2] using hEvU⟩
            · exact ⟨emptyAwareIntervalUnion acc piv, min loA pLo, max hiA pHi, rfl,
                intervalSafe_emptyAwareIntervalUnion hAccSafeT (hPbSafe piv (List.mem_of_getElem? hpiv)),
                by simpa [optIntervalEmptyAwareUnion, h1, h2] using hEvU⟩
    obtain ⟨lb0, oLo, oHi, hEq, _, hEvO⟩ := hPE.2 hCropsNe
    simp only [Option.some.injEq] at hEq; subst lb0
    dsimp only
    by_cases hSh : st1.curShift > 0
    · simp only [hSh, ↓reduceIte]
      rcases origLB with ⟨lo?, hi?⟩
      obtain ⟨hL, hH⟩ := (evalPureInterval_iff fnEnv parEnv ⟨lo?, hi?⟩ (some oLo) (some oHi)).mp hEvO
      cases lo? with
      | none => simp [OptEndpointEval] at hL
      | some loE =>
        dsimp only [OptEndpointEval] at hL
        have hSub : evalPureInt fnEnv parEnv (.sub loE (.const st1.curShift)) = .ok (oLo - st1.curShift) :=
          evalPureInt_binOp (op := .sub) rfl hL (evalPureInt_const fnEnv parEnv st1.curShift)
        exact ⟨oLo - st1.curShift, oHi, (evalPureInterval_iff ..).mpr ⟨hSub, hH⟩⟩
    · simp only [hSh, ↓reduceIte]; exact ⟨oLo, oHi, hEvO⟩
  · cases hRun

/-- Single-loop bounds monotonicity: inside loop `sa.ref`, both `sfi.rawBounds` and `sfi.curBounds`
    satisfy `BoxDimSub fnEnv curEnv _ (reqBox b.sym)` for all non-constant buffers `b`. -/
theorem slideAndFoldOneLoop_bounds_mono {spec : PipelineSpec} {ap : AnalyzedPipeline}
    (ha : AnalyzedValid spec ap) {sa : ScopeAnalysis}
    (hr1 : 1 ≤ sa.ref) (hrLt : sa.ref < spec.loops.size)
    (hFindSa : ap.findScope? sa.ref = some sa)
    {parRaw parCur : List (Var × BoxExpr)} {ancOMV : List (LoopRef × Var)}
    {bfs0 bfs1 : List BufferFoldInfo} {nxt0 nxt1 : Nat} {sfi : ScopeFoldInfo}
    {fnEnv : PureExprEnv} {rootEnv sanEnv curEnv : Env} {reqBox : Var → Box}
    (hSound : ap.sanitizer.EnvSoundAt fnEnv [] rootEnv sanEnv sanEnv)
    (hAgree0 : ∀ v, OkVarAtScope spec ap.resolved ap.sanitizer 0 v → curEnv v = sanEnv v)
    (hReq : ReqBoxValid fnEnv spec rootEnv reqBox)
    (hStepEval : ∃ sVal : Int, evalPureInt fnEnv sanEnv sa.step = .ok sVal)
    (hIntCur : IntEnvWithOMV ap sa.ref
      (match sfi.origMinVar? with | some mv => (sa.ref, mv) :: ancOMV | none => ancOMV) curEnv)
    (hParComplete : ∀ b ∈ spec.buffers,
      ∃ pRaw pCur, getBoxAssoc parRaw b.sym = some pRaw ∧ getBoxAssoc parCur b.sym = some pCur ∧
        pRaw.length = b.dims.length ∧ pCur.length = b.dims.length ∧
        BoxSafe (fun _ => True) pRaw ∧ BoxSafe (fun _ => True) pCur ∧
        (b.sym ∉ spec.inputs → isBoundedBox pRaw = true ∧ isBoundedBox pCur = true))
    (hParSub : ∀ b ∈ spec.buffers, b.constant.isNone = true →
      (∀ pRaw, getBoxAssoc parRaw b.sym = some pRaw → BoxDimSub fnEnv curEnv pRaw (reqBox b.sym)) ∧
      (∀ pCur, getBoxAssoc parCur b.sym = some pCur → BoxDimSub fnEnv curEnv pCur (reqBox b.sym)))
    (hRun : slideAndFoldOneLoop ap sa parRaw parCur ancOMV bfs0 nxt0 = .ok (sfi, bfs1, nxt1)) :
    ∀ b ∈ spec.buffers, b.constant.isNone = true →
      (∀ rawB, getBoxAssoc sfi.rawBounds b.sym = some rawB → BoxDimSub fnEnv curEnv rawB (reqBox b.sym)) ∧
      (∀ curB, getBoxAssoc sfi.curBounds b.sym = some curB → BoxDimSub fnEnv curEnv curB (reqBox b.sym)) := by
  have hspec := ha.spec_eq; have hv := ha.resolved_valid; subst hspec
  have hsfr := analyzedValid_sanFuncsReady ha
  have hEv := analyzedValid_sanFuncsEvalEq ha hSound
  obtain ⟨sa', _, hFindSa', _, _, hLvEq, hStepSafe, _, _, _, _⟩ := ha.scopes_complete sa.ref hr1 hrLt
  rw [hFindSa, Option.some.injEq] at hFindSa'; subst sa'
  obtain ⟨_, _, hCropsValid⟩ := hv.loopCrops_valid sa.ref hr1 hrLt
  obtain ⟨lvVal, hLv⟩ := hIntCur.2.2.1 sa.ref hr1 (LoopNest.Ancestor.refl _)
  rw [← hLvEq] at hLv
  obtain ⟨sVal, hStepSan⟩ := hStepEval
  have hStepCur : evalPureInt fnEnv curEnv sa.step = .ok sVal := by
    rw [evalPureInt_agreeOn fnEnv sa.step (fun v hvm => hAgree0 v (hStepSafe.2.2 v hvm))]
    exact hStepSan
  set r := sa.ref
  set tile : IntervalExpr := ⟨some (.var sa.loopVar), some (.sub (.add (.var sa.loopVar) sa.step) (.const 1))⟩
  have hTileSafe : IntervalSafe (fun _ => True) tile :=
    ⟨fun e he => by simp [tile] at he; subst e; exact ⟨rfl, rfl, fun _ _ => trivial⟩,
     fun e he => by simp [tile] at he; subst e; exact ⟨by simp [Expr.sub, Expr.add, isPureExpr, hStepSafe.1],
       by simp [Expr.sub, Expr.add, exprHasNoBufField, hStepSafe.2.1], fun _ _ => trivial⟩⟩
  have hTileBnd : isBoundedInterval tile = true := rfl
  have hTileEval : evalPureInterval fnEnv curEnv tile = .ok (some lvVal, some (lvVal + sVal - 1)) := by
    have hEvLv : evalPureInt fnEnv curEnv (.var sa.loopVar) = .ok lvVal := evalPureInt_var_ok hLv
    have hEvAdd : evalPureInt fnEnv curEnv (.add (.var sa.loopVar) sa.step) = .ok (lvVal + sVal) :=
      evalPureInt_binOp (op := .add) hStepSafe.1 hEvLv hStepCur
    have hEvSub : evalPureInt fnEnv curEnv (.sub (.add (.var sa.loopVar) sa.step) (.const 1)) = .ok (lvVal + sVal - 1) :=
      evalPureInt_binOp (op := .sub) rfl hEvAdd (evalPureInt_const fnEnv curEnv 1)
    exact (evalPureInterval_iff ..).mpr ⟨hEvLv, hEvSub⟩
  unfold slideAndFoldOneLoop at hRun
  simp only [bind, Except.bind] at hRun
  split at hRun; · cases hRun
  split at hRun
  · rename_i origLB _
    split at hRun; · cases hRun
    rename_i rawMap0 hRaw0
    split at hRun; · cases hRun
    rename_i curMap0 hCur0
    split at hRun; · cases hRun
    rename_i st1 hFoldLF
    simp only [Except.ok.injEq, Prod.mk.injEq] at hRun
    obtain ⟨rfl, _, _⟩ := hRun
    -- Helper: `initCrop` preserves `BoxSafe (fun _ => True)`, `isBoundedBox`, `length`, and `BoxDimSub`.
    have hInitCrop : ∀ (base out : List (Var × BoxExpr)),
        (∀ b ∈ ap.spec.buffers, ∃ bx, getBoxAssoc base b.sym = some bx ∧ bx.length = b.dims.length ∧
          BoxSafe (fun _ => True) bx ∧ (b.sym ∉ ap.spec.inputs → isBoundedBox bx = true)) →
        (∀ b ∈ ap.spec.buffers, b.constant.isNone = true →
          ∀ bx, getBoxAssoc base b.sym = some bx → BoxDimSub fnEnv curEnv bx (reqBox b.sym)) →
        (ap.resolved.loopCrops r).foldlM (fun cb (buf, dim) => do
          let pb ← match getBoxAssoc cb buf with
            | some b => Except.ok b
            | none => Except.error (BuildError.invalidGraph s!"missing parent bounds for tiled buffer {buf.id}")
          let piv ← match pb[dim]? with
            | some iv => Except.ok iv
            | none => Except.error (BuildError.invalidSchedule s!"tiled dim {dim} out of range for buffer {buf.id}")
          Except.ok (setBoxAssoc cb buf (pb.set dim (IntervalExpr.intersect piv tile)))) base = .ok out →
        (∀ b ∈ ap.spec.buffers, ∃ bx, getBoxAssoc out b.sym = some bx ∧ bx.length = b.dims.length ∧
          BoxSafe (fun _ => True) bx ∧ (b.sym ∉ ap.spec.inputs → isBoundedBox bx = true)) ∧
        (∀ b ∈ ap.spec.buffers, b.constant.isNone = true →
          ∀ bx, getBoxAssoc out b.sym = some bx → BoxDimSub fnEnv curEnv bx (reqBox b.sym)) := by
      intro base out hBaseComp hBaseSub hIC
      let PIC (_ : List (Var × Nat)) (cb : List (Var × BoxExpr)) : Prop :=
        (∀ b ∈ ap.spec.buffers, ∃ bx, getBoxAssoc cb b.sym = some bx ∧ bx.length = b.dims.length ∧
          BoxSafe (fun _ => True) bx ∧ (b.sym ∉ ap.spec.inputs → isBoundedBox bx = true)) ∧
        (∀ b ∈ ap.spec.buffers, b.constant.isNone = true →
          ∀ bx, getBoxAssoc cb b.sym = some bx → BoxDimSub fnEnv curEnv bx (reqBox b.sym))
      refine foldlM_except_inv (P := PIC) (ap.resolved.loopCrops r) base out ⟨hBaseComp, hBaseSub⟩ ?_ hIC
      intro done p rem cbA cbB hSplit ⟨hCompA, hSubA⟩ hStep
      rcases p with ⟨buf, dim⟩
      have hpMem : (buf, dim) ∈ ap.resolved.loopCrops r := by rw [hSplit]; simp
      obtain ⟨fP, bP, hProdP, hfbP, hdLt, _, _, _⟩ := hCropsValid buf dim hpMem
      have hbPMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbP
      obtain ⟨hfP, oP, hoP, hoEq⟩ := (findProducer?_some_iff hv.all_out_bufs_nodup).mp hProdP
      have hNotInP : bP.sym ∉ ap.spec.inputs := fun hi =>
        let ⟨_, _, _, hNoP⟩ := hv.inputs_valid bP.sym hi; hNoP fP hfP oP hoP (hoEq.trans hbPMem.2.symm)
      simp only [bind, Except.bind] at hStep
      cases hpb : getBoxAssoc cbA buf with | none => simp [hpb] at hStep | some pb =>
      simp only [hpb] at hStep
      cases hpiv : pb[dim]? with | none => simp [hpiv] at hStep | some piv =>
      simp only [hpiv, Except.ok.injEq] at hStep; subst cbB
      obtain ⟨pb', hpb', hPbLen, hPbSafe, hPbBnd⟩ := hCompA bP hbPMem.1
      have hpbB : getBoxAssoc cbA bP.sym = some pb := hbPMem.2 ▸ hpb
      rw [hpbB, Option.some.injEq] at hpb'; subst pb'
      have hCropSafe : IntervalSafe (fun _ => True) (IntervalExpr.intersect piv tile) :=
        intervalSafe_intersect (hPbSafe piv (List.mem_of_getElem? hpiv)) hTileSafe
      have hCropBnd : isBoundedInterval (IntervalExpr.intersect piv tile) = true := by
        have h1 := List.all_eq_true.mp (hPbBnd hNotInP) piv (List.mem_of_getElem? hpiv)
        simp only [isBoundedInterval, Bool.and_eq_true, Option.isSome_iff_exists] at h1
        rcases h1 with ⟨⟨la, hla⟩, ⟨haE, hha⟩⟩
        simp [IntervalExpr.intersect, tile, hla, hha, isBoundedInterval]
      refine ⟨fun b hb => ?_, fun b hb hnc bx hget => ?_⟩
      · by_cases hbs : b.sym = buf
        · have hbEq : b = bP := Option.some.inj
            (((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hb, rfl⟩).symm.trans
             ((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hbPMem.1, hbPMem.2.trans hbs.symm⟩))
          subst hbEq
          refine ⟨pb.set dim (IntervalExpr.intersect piv tile), by rw [hbs, getBoxAssoc_set_self], by simp [hPbLen], ?_, fun _ => ?_⟩
          · intro iv hiv; rcases mem_list_set_imp hiv with hOld | rfl <;> [exact hPbSafe iv hOld; exact hCropSafe]
          · unfold isBoundedBox; rw [List.all_eq_true]
            intro iv hiv; rcases mem_list_set_imp hiv with hOld | rfl <;> [exact List.all_eq_true.mp (hPbBnd hNotInP) iv hOld; exact hCropBnd]
        · rw [getBoxAssoc_set_ne _ _ hbs]; exact hCompA b hb
      · by_cases hbs : b.sym = buf
        · have hbEq : b = bP := Option.some.inj
            (((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hb, rfl⟩).symm.trans
             ((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hbPMem.1, hbPMem.2.trans hbs.symm⟩))
          subst hbEq
          rw [hbs, getBoxAssoc_set_self, Option.some.injEq] at hget; subst bx
          have hSubPb := hSubA b hb hnc pb hpbB
          refine ⟨by simp [hSubPb.1], fun d' siv civ hsiv hciv => ?_⟩
          by_cases hdEq : d' = dim
          · subst hdEq
            rw [List.getElem?_set_self (by omega), Option.some.injEq] at hsiv; subst siv
            obtain ⟨pLo, pHi, hEvPiv, hSubPiv⟩ := boxDimSub_bounded_eval (hPbBnd hNotInP) hSubPb d' piv civ hpiv hciv
            have hEvI := evalPureInterval_intersect hTileSafe hEvPiv hTileEval
            refine ⟨optIntervalIntersect (some pLo, some pHi) (some lvVal, some (lvVal + sVal - 1)), hEvI, ?_⟩
            have hSubLeft : OptIntervalSubset (optIntervalIntersect (some pLo, some pHi) (some lvVal, some (lvVal + sVal - 1))) (some pLo, some pHi) := by
              simp only [optIntervalIntersect]
              right; exact ⟨fun l hl => by simp at hl; subst l; exact ⟨max pLo lvVal, rfl, le_max_left _ _⟩,
                            fun u hu => by simp at hu; subst u; exact ⟨min pHi (lvVal + sVal - 1), rfl, min_le_left _ _⟩⟩
            exact optIntervalSubset_trans hSubLeft hSubPiv
          · rw [List.getElem?_set_ne (Ne.symm hdEq)] at hsiv
            exact hSubPb.2 d' siv civ hsiv hciv
        · rw [getBoxAssoc_set_ne _ _ hbs] at hget; exact hSubA b hb hnc bx hget
    obtain ⟨hRaw0Comp, hRaw0Sub⟩ := hInitCrop parRaw rawMap0
      (fun b hb => let ⟨pR, _, h1, _, h3, _, h5, _, h7⟩ := hParComplete b hb; ⟨pR, h1, h3, h5, fun h => (h7 h).1⟩)
      (fun b hb hnc => (hParSub b hb hnc).1) hRaw0
    obtain ⟨hCur0Comp, hCur0Sub⟩ := hInitCrop parCur curMap0
      (fun b hb => let ⟨_, pC, _, h2, _, h4, _, h6, h7⟩ := hParComplete b hb; ⟨pC, h2, h4, h6, fun h => (h7 h).2⟩)
      (fun b hb hnc => (hParSub b hb hnc).2) hCur0
    -- Main invariant over `(ap.resolved.loopFuncs r).foldlM`
    set finalOMV := match st1.origMinVar? with | some mv => (r, mv) :: ancOMV | none => ancOMV
    let PM (_ : List FuncId) (st : LoopFoldState) : Prop :=
      (∀ b ∈ ap.spec.buffers,
        ∃ rawB curB, getBoxAssoc st.rawMap b.sym = some rawB ∧ getBoxAssoc st.curMap b.sym = some curB ∧
          rawB.length = b.dims.length ∧ curB.length = b.dims.length ∧
          BoxSafe (fun _ => True) rawB ∧ BoxSafe (fun _ => True) curB ∧
          (b.sym ∉ ap.spec.inputs → isBoundedBox rawB = true ∧ isBoundedBox curB = true)) ∧
      (∀ b ∈ ap.spec.buffers, b.constant.isNone = true →
        (∀ rawB, getBoxAssoc st.rawMap b.sym = some rawB → BoxDimSub fnEnv curEnv rawB (reqBox b.sym)) ∧
        (∀ curB, getBoxAssoc st.curMap b.sym = some curB → BoxDimSub fnEnv curEnv curB (reqBox b.sym))) ∧
      (∀ b ∈ ap.spec.buffers, ∀ rqB, getBoxAssoc st.reqInL b.sym = some rqB →
        rqB.length = b.dims.length ∧ BoxSafe (fun _ => True) rqB ∧ isBoundedBox rqB = true ∧
        BoxEvalOk fnEnv curEnv rqB)
    have hPM : PM (ap.resolved.loopFuncs r) st1 := by
      refine foldlM_except_inv_rem (ap.resolved.loopFuncs r) _ st1 ?_ ?_ hFoldLF
      · refine ⟨fun b hb => ?_, fun b hb hnc => ⟨hRaw0Sub b hb hnc, hCur0Sub b hb hnc⟩, fun _ _ _ h => by simp [getBoxAssoc] at h⟩
        obtain ⟨rB, h1, h3, h5, h7⟩ := hRaw0Comp b hb
        obtain ⟨cB, h2, h4, h6, h8⟩ := hCur0Comp b hb
        exact ⟨rB, cB, h1, h2, h3, h4, h5, h6, fun hni => ⟨h7 hni, h8 hni⟩⟩
      · intro done fid rem stA stB hSplit ⟨hCompA, hSubA, hRqA⟩ hStep hRem
        have hOmvBToFinal : ∀ mv, stB.origMinVar? = some mv → st1.origMinVar? = some mv :=
          slideLoopFunc_foldlM_origMinVar_mono ap sa origLB (ap.resolved.loopCrops r) parRaw parCur ancOMV rem stB st1 hRem
        have hOmvAToFinal : ∀ mv, stA.origMinVar? = some mv → st1.origMinVar? = some mv :=
          fun mv hm => hOmvBToFinal mv (slideLoopFunc_origMinVar_mono ap sa origLB (ap.resolved.loopCrops r) parRaw parCur ancOMV stA stB fid hStep mv hm)
        unfold slideLoopFunc at hStep
        simp only [bind, Except.bind] at hStep
        cases hFindSf : ap.findSanFunc? fid with | none => simp [hFindSf] at hStep | some sf =>
        simp only [hFindSf] at hStep
        have hsfMem : sf ∈ ap.sanFuncs := List.mem_of_find?_eq_some hFindSf
        have hfMem : sf.orig ∈ ap.spec.funcs := (ha.sanFuncs_props sf hsfMem).1
        split at hStep; · cases hStep
        rename_i rawCur1 hStep1
        -- Step 1: `rawCur1` preserves `hComp`, `hSub`.
        let P1 (_ : List FuncOutput) (p : List (Var × BoxExpr) × List (Var × BoxExpr)) : Prop :=
          (∀ b ∈ ap.spec.buffers,
            ∃ rawB curB, getBoxAssoc p.1 b.sym = some rawB ∧ getBoxAssoc p.2 b.sym = some curB ∧
              rawB.length = b.dims.length ∧ curB.length = b.dims.length ∧
              BoxSafe (fun _ => True) rawB ∧ BoxSafe (fun _ => True) curB ∧
              (b.sym ∉ ap.spec.inputs → isBoundedBox rawB = true ∧ isBoundedBox curB = true)) ∧
          (∀ b ∈ ap.spec.buffers, b.constant.isNone = true →
            (∀ rawB, getBoxAssoc p.1 b.sym = some rawB → BoxDimSub fnEnv curEnv rawB (reqBox b.sym)) ∧
            (∀ curB, getBoxAssoc p.2 b.sym = some curB → BoxDimSub fnEnv curEnv curB (reqBox b.sym)))
        have hP1 : P1 sf.orig.outputs rawCur1 := by
          refine foldlM_except_inv (P := P1) sf.orig.outputs (stA.rawMap, stA.curMap) rawCur1 ⟨hCompA, hSubA⟩ ?_ hStep1
          intro doneO o remO ⟨rmA, cmA⟩ ⟨rmB, cmB⟩ hSplitO ⟨hC1, hS1⟩ hStO
          have hoMem : o ∈ sf.orig.outputs := by rw [hSplitO]; simp
          by_cases hSkip : (decide (o.buffer ∈ ap.spec.outputs) || (ap.resolved.loopCrops sa.ref).any (fun p => p.1 == o.buffer)) = true
          · simp only [hSkip, ↓reduceIte, Except.ok.injEq, Prod.mk.injEq] at hStO
            obtain ⟨rfl, rfl⟩ := hStO; exact ⟨hC1, hS1⟩
          · simp only [hSkip, Bool.false_eq_true, ↓reduceIte] at hStO
            cases hfb : ap.spec.findBuffer? o.buffer with | none => simp [hfb] at hStO | some bExpr =>
            simp only [hfb] at hStO
            cases hpR : getBoxAssoc parRaw o.buffer with | none => simp [hpR] at hStO | some pRaw =>
            simp only [hpR] at hStO
            cases hpC : getBoxAssoc parCur o.buffer with | none => simp [hpC] at hStO | some pCur =>
            simp only [hpC] at hStO
            have hbMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
            have hNotInB : bExpr.sym ∉ ap.spec.inputs := fun hi =>
              let ⟨_, _, _, hNoP⟩ := hv.inputs_valid bExpr.sym hi; hNoP sf.orig hfMem o hoMem hbMem.2.symm
            have hNotConstB : bExpr.constant.isNone = true := by
              cases hc : bExpr.constant with | none => rfl | some _ =>
              exact absurd hbMem.2.symm ((hv.buffers_disjoint_args_lets bExpr hbMem.1).2.2 (by simp [hc]) sf.orig hfMem o hoMem)
            obtain ⟨pR', pC', hpR', hpC', hPRL, hPCL, hPRS, hPCS, hPND⟩ := hParComplete bExpr hbMem.1
            rw [hbMem.2] at hpR' hpC'
            rw [hpR, Option.some.injEq] at hpR'; subst pR'
            rw [hpC, Option.some.injEq] at hpC'; subst pC'
            obtain ⟨hPRB, hPCB⟩ := hPND hNotInB
            have hPRSub := (hParSub bExpr hbMem.1 hNotConstB).1 pRaw (hbMem.2 ▸ hpR)
            have hPCSub := (hParSub bExpr hbMem.1 hNotConstB).2 pCur (hbMem.2 ▸ hpC)
            set curOMVA := match stA.origMinVar? with | some mv => (r, mv) :: ancOMV | none => ancOMV
            have hIntA : IntEnvWithOMV ap r curOMVA curEnv := by
              refine intEnvWithOMV_of_mem_sub (fun p hp => ?_) hIntCur
              cases hO : stA.origMinVar? with
              | none =>
                simp only [curOMVA, hO] at hp; dsimp only [finalOMV]
                cases st1.origMinVar? with | none => exact hp | some _ => exact List.mem_cons_of_mem _ hp
              | some mv =>
                simp only [curOMVA, hO] at hp; dsimp only [finalOMV]; rw [hOmvAToFinal mv hO]; exact hp
            set rawBox : BoxExpr := match getBoxAssoc stA.reqInL o.buffer with
              | some rb =>
                if isSlideFoldCandidate ap r stA.bufFolds o.buffer then stripAndIntersectReq ap r curOMVA rb pRaw
                else boxIntersect rb pRaw
              | none => List.replicate bExpr.dims.length emptyIntervalExpr
            set curBox : BoxExpr := match findBufFoldList? stA.bufFolds o.buffer with
              | some bf => if bf.slideInfo?.isSome then boxIntersect rawBox pCur else rawBox
              | none => rawBox
            by_cases hBad : (rawBox.length != bExpr.dims.length || !isBoundedBox rawBox || curBox.length != bExpr.dims.length || !isBoundedBox curBox) = true
            · simp [rawBox, curBox, curOMVA, hBad] at hStO
            · simp only [rawBox, curBox, curOMVA, hBad, Bool.false_eq_true, ↓reduceIte, Except.ok.injEq, Prod.mk.injEq] at hStO
              obtain ⟨rfl, rfl⟩ := hStO
              have hRawLen : rawBox.length = bExpr.dims.length := by
                cases h : (rawBox.length != bExpr.dims.length) with | true => simp [h] at hBad | false => exact bne_eq_false_iff_eq.mp h
              have hRawBnd : isBoundedBox rawBox = true := by
                cases h : isBoundedBox rawBox with | false => simp [h] at hBad | true => rfl
              have hCurLen : curBox.length = bExpr.dims.length := by
                cases h : (curBox.length != bExpr.dims.length) with | true => simp [h] at hBad | false => exact bne_eq_false_iff_eq.mp h
              have hCurBnd : isBoundedBox curBox = true := by
                cases h : isBoundedBox curBox with | false => simp [h] at hBad | true => rfl
              have ⟨hRawSafe, hRawSub⟩ : BoxSafe (fun _ => True) rawBox ∧ BoxDimSub fnEnv curEnv rawBox (reqBox bExpr.sym) := by
                dsimp only [rawBox]
                cases hrq : getBoxAssoc stA.reqInL o.buffer with
                | none =>
                  refine ⟨fun iv hiv => by rw [List.mem_replicate] at hiv; rcases hiv with ⟨_, rfl⟩; exact ⟨fun _ h => by simp [emptyIntervalExpr] at h; subst h; exact ⟨rfl, rfl, fun _ _ => trivial⟩, fun _ h => by simp [emptyIntervalExpr] at h; subst h; exact ⟨rfl, rfl, fun _ _ => trivial⟩⟩,
                    by rw [← hReq.ranks bExpr hbMem.1]; exact boxDimSub_emptyReplicate fnEnv curEnv (reqBox bExpr.sym)⟩
                | some rb =>
                  obtain ⟨hRbLen, hRbSafe, _, hRbEv⟩ := hRqA bExpr hbMem.1 rb (hbMem.2 ▸ hrq)
                  by_cases hCand : isSlideFoldCandidate ap r stA.bufFolds o.buffer = true
                  · simp only [hCand, ↓reduceIte]
                    exact ⟨stripAndIntersectReq_safe hRbSafe hPRS,
                      boxDimSub_stripAndIntersectReq ha hrLt hIntA (hRbLen.trans hPRL.symm) hPRS hPRB hRbEv hPRSub⟩
                  · simp only [hCand, Bool.false_eq_true, ↓reduceIte]
                    exact ⟨boxIntersect_safe hRbSafe hPRS,
                      boxDimSub_boxIntersect_right (hRbLen.trans hPRL.symm) hPRS hPRB hRbEv hPRSub⟩
              have ⟨hCurSafe, hCurSub⟩ : BoxSafe (fun _ => True) curBox ∧ BoxDimSub fnEnv curEnv curBox (reqBox bExpr.sym) := by
                dsimp only [curBox]
                cases findBufFoldList? stA.bufFolds o.buffer with
                | none => exact ⟨hRawSafe, hRawSub⟩
                | some bf =>
                  dsimp only; split_ifs
                  · exact ⟨boxIntersect_safe hRawSafe hPCS,
                      boxDimSub_boxIntersect hPCS hRawSub hPCSub⟩
                  · exact ⟨hRawSafe, hRawSub⟩
              refine ⟨fun b hb => ?_, fun b hb hnc => ?_⟩
              · by_cases hEq : b.sym = o.buffer
                · have hbEq : b = bExpr := Option.some.inj
                    (((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hb, rfl⟩).symm.trans
                     ((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hbMem.1, hbMem.2.trans hEq.symm⟩))
                  subst hbEq
                  exact ⟨rawBox, curBox, by rw [hEq, getBoxAssoc_set_self], by rw [hEq, getBoxAssoc_set_self],
                    hRawLen, hCurLen, hRawSafe, hCurSafe, fun _ => ⟨hRawBnd, hCurBnd⟩⟩
                · rw [getBoxAssoc_set_ne _ _ hEq, getBoxAssoc_set_ne _ _ hEq]; exact hC1 b hb
              · by_cases hEq : b.sym = o.buffer
                · have hbEq : b = bExpr := Option.some.inj
                    (((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hb, rfl⟩).symm.trans
                     ((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hbMem.1, hbMem.2.trans hEq.symm⟩))
                  subst hbEq
                  exact ⟨fun rB hrB => by rw [hEq, getBoxAssoc_set_self, Option.some.injEq] at hrB; subst rB; exact hRawSub,
                         fun cB hcB => by rw [hEq, getBoxAssoc_set_self, Option.some.injEq] at hcB; subst cB; exact hCurSub⟩
                · rw [getBoxAssoc_set_ne _ _ hEq, getBoxAssoc_set_ne _ _ hEq]; exact hS1 b hb hnc
        -- Step 2: `st2` preserves `hComp`, `hSub`, and `reqInL`!
        set st1Mid : LoopFoldState := { stA with rawMap := rawCur1.1, curMap := rawCur1.2 }
        set stepTotalOk := isTotalArithExpr sa.step && exprAlwaysInt ap 0 [] sa.step
        set st2 := sf.orig.outputs.foldl
          (slideFuncOutputStep ap sa origLB.min (ap.resolved.loopCrops r) ancOMV sf.orig stepTotalOk) st1Mid
        have hSt2OmvToFinal : ∀ mv, st2.origMinVar? = some mv → st1.origMinVar? = some mv := by
          intro mv hm
          apply hOmvBToFinal mv
          split at hStep; · cases hStep
          split at hStep; · cases hStep
          split at hStep
          · split at hStep
            · split at hStep
              · split at hStep
                · cases hStep
                · simp only [Except.ok.injEq] at hStep; subst stB; exact hm
              · simp only [Except.ok.injEq] at hStep; subst stB; exact hm
            · cases hStep
          · simp only [Except.ok.injEq] at hStep; subst stB; exact hm
        let P2 (_ : List FuncOutput) (stD : LoopFoldState) : Prop :=
          stD.rawMap = rawCur1.1 ∧ stD.reqInL = stA.reqInL ∧
          (∀ b ∈ ap.spec.buffers,
            ∃ rawB curB, getBoxAssoc stD.rawMap b.sym = some rawB ∧ getBoxAssoc stD.curMap b.sym = some curB ∧
              rawB.length = b.dims.length ∧ curB.length = b.dims.length ∧
              BoxSafe (fun _ => True) rawB ∧ BoxSafe (fun _ => True) curB ∧
              (b.sym ∉ ap.spec.inputs → isBoundedBox rawB = true ∧ isBoundedBox curB = true)) ∧
          (∀ b ∈ ap.spec.buffers, b.constant.isNone = true →
            (∀ rawB, getBoxAssoc stD.rawMap b.sym = some rawB → BoxDimSub fnEnv curEnv rawB (reqBox b.sym)) ∧
            (∀ curB, getBoxAssoc stD.curMap b.sym = some curB → BoxDimSub fnEnv curEnv curB (reqBox b.sym)))
        have hP2 : P2 sf.orig.outputs st2 := by
          refine foldl_inv_rem sf.orig.outputs st1Mid ⟨rfl, rfl, hP1.1, hP1.2⟩ ?_
          intro doneO o remO stD hSplitO hStDEq ⟨hRawD, hReqD, hCompD, hSubD⟩
          have hoMem : o ∈ sf.orig.outputs := by rw [hSplitO]; simp
          unfold slideFuncOutputStep; dsimp only
          by_cases hCand : isSlideFoldCandidate ap sa.ref stD.bufFolds o.buffer = true
          · simp only [hCand, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
            cases hGR : getBoxAssoc stD.rawMap o.buffer with
            | none => exact ⟨hRawD, hReqD, hCompD, hSubD⟩
            | some rawB =>
              cases hGC : getBoxAssoc stD.curMap o.buffer with
              | none => exact ⟨hRawD, hReqD, hCompD, hSubD⟩
              | some curB0 =>
                dsimp only
                obtain ⟨bO, hfbO, _⟩ := hv.funcs_outputs_valid sf.orig hfMem o hoMem
                have hbOMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbO
                have hNotInBO : bO.sym ∉ ap.spec.inputs := fun hi =>
                  let ⟨_, _, _, hNoP⟩ := hv.inputs_valid bO.sym hi; hNoP sf.orig hfMem o hoMem hbOMem.2.symm
                have hNotConstBO : bO.constant.isNone = true := by
                  cases hc : bO.constant with | none => rfl | some _ =>
                  exact absurd hbOMem.2.symm ((hv.buffers_disjoint_args_lets bO hbOMem.1).2.2 (by simp [hc]) sf.orig hfMem o hoMem)
                obtain ⟨rB', cB', hR', hC', hRL, hCL, hRS, hCS, hRB⟩ := hCompD bO hbOMem.1
                rw [hbOMem.2, hGR, Option.some.injEq] at hR'; subst rB'
                rw [hbOMem.2, hGC, Option.some.injEq] at hC'; subst cB'
                have hRawSub := (hSubD bO hbOMem.1 hNotConstBO).1 rawB (hbOMem.2 ▸ hGR)
                have hCurSub := (hSubD bO hbOMem.1 hNotConstBO).2 curB0 (hbOMem.2 ▸ hGC)
                set resD := rawB.zipIdx.foldl
                  (slideDimStep ap sa origLB.min ancOMV sf.orig o.buffer rawB
                    (allConsumersInLoop ap r o.buffer) ((ap.resolved.loopCrops r).any (fun p => p.1 == o.buffer)) stepTotalOk)
                  (stD, curB0)
                have hResOmvToFinal : ∀ mv, resD.1.origMinVar? = some mv → st1.origMinVar? = some mv := by
                  intro mv hmv
                  apply hSt2OmvToFinal mv
                  have hEq : st2 = remO.foldl (slideFuncOutputStep ap sa origLB.min (ap.resolved.loopCrops r) ancOMV sf.orig stepTotalOk)
                      (slideFuncOutputStep ap sa origLB.min (ap.resolved.loopCrops r) ancOMV sf.orig stepTotalOk stD o) := by
                    dsimp only [st2]; rw [hSplitO, List.foldl_append, List.foldl_cons, ← hStDEq]
                  rw [hEq]
                  apply slideFuncOutputStep_foldl_origMinVar_mono ap sa origLB.min (ap.resolved.loopCrops r) ancOMV sf.orig stepTotalOk remO
                  unfold slideFuncOutputStep; dsimp only
                  simp only [hCand, Bool.not_true, Bool.false_eq_true, ↓reduceIte, hGR, hGC]
                  exact hmv
                have hResOmvB : ∀ mv, (rawB.zipIdx.foldl
                    (slideDimStep ap sa origLB.min ancOMV sf.orig bO.sym rawB
                      (allConsumersInLoop ap r bO.sym) ((ap.resolved.loopCrops r).any (fun p => p.1 == bO.sym)) stepTotalOk)
                    (stD, curB0)).1.origMinVar? = some mv → st1.origMinVar? = some mv := by
                  intro mv hmv; apply hResOmvToFinal mv; dsimp only [resD]; rwa [← hbOMem.2]
                have hDims := slideOutputDims_mono ha hr1 hrLt hLvEq (f := sf.orig) (bO := bO)
                  (allCons := allConsumersInLoop ap r bO.sym)
                  (isTiled := (ap.resolved.loopCrops r).any (fun p => p.1 == bO.sym))
                  (stepTotalOk := stepTotalOk) (stD := stD) (finalOmv? := st1.origMinVar?)
                  (fun h => Bool.and_eq_true .. |>.mp h) hRS (hRB hNotInBO).1 hRawSub
                  hCS (hRB hNotInBO).2 hCurSub hIntCur hResOmvB
                have ⟨hResRaw, hResReq, hResCur⟩ :
                    resD.1.rawMap = stD.rawMap ∧ resD.1.reqInL = stD.reqInL ∧ resD.1.curMap = stD.curMap := by
                  suffices ∀ (items : List (IntervalExpr × Nat)) (acc : LoopFoldState × BoxExpr),
                      let out := items.foldl (slideDimStep ap sa origLB.min ancOMV sf.orig o.buffer rawB
                        (allConsumersInLoop ap r o.buffer) ((ap.resolved.loopCrops r).any (fun p => p.1 == o.buffer)) stepTotalOk) acc
                      out.1.rawMap = acc.1.rawMap ∧ out.1.reqInL = acc.1.reqInL ∧ out.1.curMap = acc.1.curMap from
                    this rawB.zipIdx (stD, curB0)
                  intro items; induction items with
                  | nil => intro acc; exact ⟨rfl, rfl, rfl⟩
                  | cons x rest ih =>
                    intro acc
                    dsimp only
                    rw [List.foldl_cons]
                    obtain ⟨hA, hB, hC⟩ := ih (slideDimStep ap sa origLB.min ancOMV sf.orig o.buffer rawB
                      (allConsumersInLoop ap r o.buffer) ((ap.resolved.loopCrops r).any (fun p => p.1 == o.buffer)) stepTotalOk acc x)
                    have hStepEq :
                        let s1 := (slideDimStep ap sa origLB.min ancOMV sf.orig o.buffer rawB
                          (allConsumersInLoop ap r o.buffer) ((ap.resolved.loopCrops r).any (fun p => p.1 == o.buffer)) stepTotalOk acc x).1
                        s1.rawMap = acc.1.rawMap ∧ s1.reqInL = acc.1.reqInL ∧ s1.curMap = acc.1.curMap := by
                      rcases acc with ⟨s, cb⟩; rcases x with ⟨iv, d⟩
                      unfold slideDimStep; dsimp only
                      by_cases h1 : ((match findBufFoldList? s.bufFolds o.buffer with | some bf => (bf.foldFactors[d]?.bind id).isSome | none => true) || !intervalMentionsVar sa.loopVar iv) = true
                      · simp only [h1, ↓reduceIte]; simp
                      · simp only [h1, Bool.false_eq_true, ↓reduceIte]
                        by_cases h2 : (!(isTotalArithInterval iv && intervalAlwaysInt ap sa.ref (match s.origMinVar? with | some mv => (sa.ref, mv) :: ancOMV | none => ancOMV) iv)) = true
                        · simp only [h2, ↓reduceIte]; simp
                        · simp only [h2, Bool.false_eq_true, ↓reduceIte]
                          by_cases h3 : proveDisjoint sa.loopVar sa.step iv = true
                          · simp only [h3, ↓reduceIte]
                            cases allConsumersInLoop ap r o.buffer
                            · exact ⟨rfl, rfl, rfl⟩
                            · cases constExtentUpperBound sa.loopVar sa.step iv with
                              | none => exact ⟨rfl, rfl, rfl⟩
                              | some _ => split_ifs <;> exact ⟨rfl, rfl, rfl⟩
                          · simp only [h3, Bool.false_eq_true, ↓reduceIte]
                            by_cases h4 : (!((ap.resolved.loopCrops r).any (fun p => p.1 == o.buffer)) && !(match findBufFoldList? s.bufFolds o.buffer with | some bf => bf.slideInfo?.isSome | none => true) && stepTotalOk && producerComputesFullCurAt ap sa.ref sf.orig o.buffer && canSlideOutput sf.orig sa.loopVar o.buffer d s.rawMap rawB) = true
                            · simp only [h4, ↓reduceIte]
                              cases iv.min with
                              | none => exact ⟨rfl, rfl, rfl⟩
                              | some rawLo =>
                                cases iv.max with
                                | none => exact ⟨rfl, rfl, rfl⟩
                                | some rawHi =>
                                  dsimp only
                                  by_cases h5 : (isMonoNonDec sa.loopVar rawLo && isMonoNonDec sa.loopVar rawHi) = true
                                  · simp only [h5, ↓reduceIte]
                                    unfold computeSlideChoice; dsimp only
                                    cases origLB.min.bind (fun origMin => if !exprMentionsVar sa.loopVar origMin then findWarmupShift sa.loopVar sa.step origMin s.curShift iv else none) with
                                    | some _ => exact ⟨rfl, rfl, rfl⟩
                                    | none => cases s.origMinVar? <;> exact ⟨rfl, rfl, rfl⟩
                                  · simp only [h5, Bool.false_eq_true, ↓reduceIte]; simp
                            · simp only [h4, Bool.false_eq_true, ↓reduceIte]; simp
                    exact ⟨hA.trans hStepEq.1, hB.trans hStepEq.2.1, hC.trans hStepEq.2.2⟩
                have hDims' : BoxSafe (fun _ => True) resD.2 ∧ isBoundedBox resD.2 = true ∧ BoxDimSub fnEnv curEnv resD.2 (reqBox bO.sym) := by
                  simpa only [resD, hbOMem.2] using hDims
                have hResLen : resD.2.length = bO.dims.length := by rw [hDims'.2.2.1, hReq.ranks bO hbOMem.1]
                refine ⟨hResRaw.trans hRawD, hResReq.trans hReqD, fun b hb => ?_, fun b hb hnc => ?_⟩
                · by_cases hEq : b.sym = o.buffer
                  · have hbEq : b = bO := Option.some.inj
                      (((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hb, rfl⟩).symm.trans
                       ((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hbOMem.1, hbOMem.2.trans hEq.symm⟩))
                    subst hbEq
                    exact ⟨rawB, resD.2, by rw [hResRaw, hEq]; exact hGR, by rw [hEq, getBoxAssoc_set_self],
                      hRL, hResLen, hRS, hDims'.1, fun _ => ⟨(hRB hNotInBO).1, hDims'.2.1⟩⟩
                  · rw [hResRaw, getBoxAssoc_set_ne _ _ hEq, hResCur]; exact hCompD b hb
                · by_cases hEq : b.sym = o.buffer
                  · have hbEq : b = bO := Option.some.inj
                      (((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hb, rfl⟩).symm.trans
                       ((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hbOMem.1, hbOMem.2.trans hEq.symm⟩))
                    subst hbEq
                    exact ⟨fun rB hrB => by rw [hResRaw] at hrB; exact (hSubD b hb hnc).1 rB hrB,
                           fun cB hcB => by rw [hEq, getBoxAssoc_set_self, Option.some.injEq] at hcB; subst cB; exact hDims'.2.2⟩
                  · rw [hResRaw, getBoxAssoc_set_ne _ _ hEq, hResCur]; exact hSubD b hb hnc
          · have hCandF : isSlideFoldCandidate ap sa.ref stD.bufFolds o.buffer = false := Bool.eq_false_iff.mpr hCand
            simp only [hCandF, Bool.not_false, ↓reduceIte]; exact ⟨hRawD, hReqD, hCompD, hSubD⟩
        -- Step 3: `reqInL1`, `reqInL2` preserve `hRq` (`BoxEvalOk`!).
        obtain ⟨_, hSt2Req, hSt2Comp, hSt2Sub⟩ := hP2
        split at hStep; · cases hStep
        rename_i outBoxes hOutBoxes
        split at hStep; · cases hStep
        rename_i reqInL1 hReqIn1
        have hOutBoxesOpt : sf.orig.outputs.mapM (fun o => getBoxAssoc st2.curMap o.buffer) = some outBoxes :=
          mapM_option_of_except (fun o ob ho => by
            cases h0 : getBoxAssoc st2.curMap o.buffer with
            | none => simp [h0] at ho | some b => simp only [h0, Except.ok.injEq] at ho; subst b; rfl) hOutBoxes
        obtain ⟨hLenOB, hMapOB⟩ := mapM_option_getElem hOutBoxesOpt
        have hOBProps : ∀ (j : Nat) (o : FuncOutput) (ob : BoxExpr),
            sf.orig.outputs[j]? = some o → outBoxes[j]? = some ob →
            BoxSafe (fun _ => True) ob ∧ isBoundedBox ob = true ∧ BoxDimSub fnEnv curEnv ob (reqBox o.buffer) := by
          intro j o ob hgo hgob
          obtain ⟨ob', hob', hget⟩ := hMapOB j o hgo
          rw [hgob, Option.some.injEq] at hob'; subst ob'
          have hoMem := List.mem_of_getElem? hgo
          obtain ⟨bO, hfbO, _⟩ := hv.funcs_outputs_valid sf.orig hfMem o hoMem
          have hbOMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbO
          have hNotInBO : bO.sym ∉ ap.spec.inputs := fun hi =>
            let ⟨_, _, _, hNoP⟩ := hv.inputs_valid bO.sym hi; hNoP sf.orig hfMem o hoMem hbOMem.2.symm
          have hNotConstBO : bO.constant.isNone = true := by
            cases hc : bO.constant with | none => rfl | some _ =>
            exact absurd hbOMem.2.symm ((hv.buffers_disjoint_args_lets bO hbOMem.1).2.2 (by simp [hc]) sf.orig hfMem o hoMem)
          obtain ⟨_, cB, _, hC, _, _, _, hCS, hBnd⟩ := hSt2Comp bO hbOMem.1
          rw [hbOMem.2, hget, Option.some.injEq] at hC; subst cB
          exact ⟨hCS, (hBnd hNotInBO).2, hbOMem.2 ▸ (hSt2Sub bO hbOMem.1 hNotConstBO).2 ob (hbOMem.2 ▸ hget)⟩
        have hUnionOk : ∀ (rqA : List (Var × BoxExpr)) (inBuf : BufferExpr) (addB : BoxExpr),
            inBuf ∈ ap.spec.buffers →
            (∀ b ∈ ap.spec.buffers, ∀ rqB, getBoxAssoc rqA b.sym = some rqB →
              rqB.length = b.dims.length ∧ BoxSafe (fun _ => True) rqB ∧ isBoundedBox rqB = true ∧ BoxEvalOk fnEnv curEnv rqB) →
            addB.length = inBuf.dims.length → BoxSafe (fun _ => True) addB → isBoundedBox addB = true → BoxEvalOk fnEnv curEnv addB →
            ∀ b ∈ ap.spec.buffers, ∀ rqB, getBoxAssoc (unionBoxAssoc rqA inBuf.sym addB) b.sym = some rqB →
              rqB.length = b.dims.length ∧ BoxSafe (fun _ => True) rqB ∧ isBoundedBox rqB = true ∧ BoxEvalOk fnEnv curEnv rqB := by
          intro rqA inBuf addB hInMem hRqOk hALen hASafe hABnd hAEv b hb rqB hget
          by_cases hEq : b.sym = inBuf.sym
          · have hbEq : b = inBuf := Option.some.inj
              (((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hb, rfl⟩).symm.trans
               ((findBuffer?_eq_some_iff hv.buf_syms_nodup).mpr ⟨hInMem, hEq.symm⟩))
            subst hbEq
            rw [getBoxAssoc_union_self] at hget
            cases hPrev : getBoxAssoc rqA b.sym with
            | none => simp only [hPrev, Option.some.injEq] at hget; subst rqB; exact ⟨hALen, hASafe, hABnd, hAEv⟩
            | some prev =>
              simp only [hPrev, Option.some.injEq] at hget; subst rqB
              obtain ⟨hPLen, hPSafe, hPBnd, hPEv⟩ := hRqOk b hb prev hPrev
              exact ⟨by rw [boxUnion_length, hPLen, hALen, Nat.max_self],
                boxUnion_safe hPSafe hASafe, isBoundedBox_boxUnion hPBnd hABnd,
                boxEvalOk_boxUnion (hPLen.trans hALen.symm) hPSafe hASafe hPEv hAEv⟩
          · rw [getBoxAssoc_union_ne _ _ hEq] at hget; exact hRqOk b hb rqB hget
        -- Step 3a: `reqInL1`
        let P3a (_ : List SanitizedFuncInput) (rq : List (Var × BoxExpr)) : Prop :=
          ∀ b ∈ ap.spec.buffers, ∀ rqB, getBoxAssoc rq b.sym = some rqB →
            rqB.length = b.dims.length ∧ BoxSafe (fun _ => True) rqB ∧ isBoundedBox rqB = true ∧ BoxEvalOk fnEnv curEnv rqB
        have hP3a : P3a sf.inputs reqInL1 := by
          refine foldlM_except_inv (P := P3a) sf.inputs st2.reqInL reqInL1 (hSt2Req ▸ hRqA) ?_ hReqIn1
          intro doneI sinp remI rqA rqB hSplitI hOkA hStI
          have hsinpMem : sinp ∈ sf.inputs := by rw [hSplitI]; simp
          cases hfb : ap.spec.findBuffer? sinp.orig.buffer with | none => simp [hfb] at hStI | some inBuf =>
          simp only [hfb] at hStI
          have hInMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
          by_cases hInt : (!(inBuf.sym ∈ ap.spec.inputs) && inBuf.constant.isNone) = true
          · simp only [hInt, ↓reduceIte] at hStI
            set rawIn := computeInputBounds sf.toFunc sinp.toFuncInput outBoxes
            by_cases hBad : (rawIn.length != inBuf.dims.length || !isBoundedBox rawIn) = true
            · simp [rawIn, hBad] at hStI
            · simp only [rawIn, hBad, Bool.false_eq_true, ↓reduceIte, Except.ok.injEq] at hStI; subst rqB
              have hRLen : rawIn.length = inBuf.dims.length := by
                cases h : (rawIn.length != inBuf.dims.length) with | true => simp [h] at hBad | false => exact bne_eq_false_iff_eq.mp h
              have hRBnd : isBoundedBox rawIn = true := by
                cases h : isBoundedBox rawIn with | false => simp [h] at hBad | true => rfl
              have hOBSafe : ∀ ob ∈ outBoxes, BoxSafe (fun _ => True) ob := by
                intro ob hob
                obtain ⟨j, hj, hgj⟩ := List.getElem_of_mem hob
                have hjO : j < sf.orig.outputs.length := by omega
                exact (hOBProps j sf.orig.outputs[j] ob (List.getElem?_eq_getElem hjO) (by rw [List.getElem?_eq_getElem hj, hgj])).1
              have hRSafe : BoxSafe (fun _ => True) rawIn := by
                obtain ⟨_, hICSafe, hBSafe⟩ := sanFunc_input_safe hsfr hsfMem hsinpMem
                exact computeInputBounds_safe hOBSafe
                  (fun iv hiv => let ⟨a, c⟩ := hBSafe iv hiv
                    ⟨fun e he => ⟨(a e he).1, (a e he).2.1, fun _ _ _ => trivial⟩,
                     fun e he => ⟨(c e he).1, (c e he).2.1, fun _ _ _ => trivial⟩⟩)
                  (boxSafe_true_of_okVar hICSafe)
              have hSubIn := computeInputBounds_dimSub_reqBox hv hsfr hEv ha.san_ext ha.san_init hSound hAgree0 hReq hsfMem hLenOB hOBProps hsinpMem
              have hRawInSub : BoxDimSub fnEnv curEnv rawIn (reqBox inBuf.sym) :=
                ⟨by rw [hRLen, hReq.ranks inBuf hInMem.1], fun d siv civ hsiv hciv =>
                  hSubIn d siv civ hsiv (hInMem.2.symm ▸ hciv)⟩
              exact hUnionOk rqA inBuf rawIn hInMem.1 hOkA hRLen hRSafe hRBnd (boxEvalOk_of_boxDimSub hRBnd hRawInSub)
          · simp only [hInt, Bool.false_eq_true, ↓reduceIte, Except.ok.injEq] at hStI; subst rqB; exact hOkA
        -- Step 3b: `reqInL2` and final `stB`
        have hStBFin : ∃ reqInL2, stB = { st2 with reqInL := reqInL2 } ∧ P3a sf.inputs reqInL2 := by
          cases hk : sf.orig.kind with
          | call _ _ _ => simp [hk] at hStep; subst stB; exact ⟨reqInL1, rfl, hP3a⟩
          | copy copyOp isPadded =>
            cases isPadded with
            | false => simp [hk] at hStep; subst stB; exact ⟨reqInL1, rfl, hP3a⟩
            | true =>
              cases hInps : sf.inputs with
              | nil => simp [hk, hInps] at hStep; subst stB; exact ⟨reqInL1, rfl, hP3a⟩
              | cons srcInp restI =>
                cases restI with
                | nil => simp [hk, hInps] at hStep; subst stB; exact ⟨reqInL1, rfl, hP3a⟩
                | cons padInp restI2 =>
                  cases restI2 with
                  | cons _ _ => simp [hk, hInps] at hStep; subst stB; exact ⟨reqInL1, rfl, hP3a⟩
                  | nil =>
                    cases hOBs : outBoxes with
                    | nil => simp [hk, hInps, hOBs] at hStep; subst stB; exact ⟨reqInL1, rfl, hP3a⟩
                    | cons ob restOB =>
                      cases restOB with
                      | cons _ _ => simp [hk, hInps, hOBs] at hStep; subst stB; exact ⟨reqInL1, rfl, hP3a⟩
                      | nil =>
                        simp only [hk, hInps, hOBs] at hStep
                        cases hfbP : ap.spec.findBuffer? padInp.orig.buffer with
                        | none => simp [hfbP] at hStep
                        | some padBuf =>
                          simp only [hfbP] at hStep
                          have hPMem := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbP
                          by_cases hIntP : (!(padBuf.sym ∈ ap.spec.inputs) && padBuf.constant.isNone) = true
                          · simp only [hIntP, ↓reduceIte] at hStep
                            set padDemand := ob.take padBuf.dims.length
                            by_cases hBadP : (padDemand.length != padBuf.dims.length || !isBoundedBox padDemand) = true
                            · simp only [hBadP, ↓reduceIte] at hStep
                              cases hStep
                            · simp only [padDemand, hBadP, Bool.false_eq_true, ↓reduceIte, Except.ok.injEq] at hStep
                              subst stB
                              have hPLen : padDemand.length = padBuf.dims.length := by
                                cases h : (padDemand.length != padBuf.dims.length) with | true => simp [h] at hBadP | false => exact bne_eq_false_iff_eq.mp h
                              have hPBnd : isBoundedBox padDemand = true := by
                                cases h : isBoundedBox padDemand with | false => simp [h] at hBadP | true => rfl
                              cases hOuts : sf.orig.outputs with
                              | nil => rw [hOuts, hOBs] at hLenOB; simp at hLenOB
                              | cons o0 restO =>
                                obtain ⟨hObSafe, hObBnd, hObSub⟩ := hOBProps 0 o0 ob (by simp [hOuts]) (by simp [hOBs])
                                have hObEv : BoxEvalOk fnEnv curEnv ob := boxEvalOk_of_boxDimSub hObBnd hObSub
                                exact ⟨unionBoxAssoc reqInL1 padBuf.sym padDemand, rfl,
                                  hUnionOk reqInL1 padBuf padDemand hPMem.1 hP3a hPLen
                                    (fun iv hiv => hObSafe iv (List.mem_of_mem_take hiv))
                                    hPBnd (fun iv hiv => hObEv iv (List.mem_of_mem_take hiv))⟩
                          · simp only [hIntP, Bool.false_eq_true, ↓reduceIte, Except.ok.injEq] at hStep
                            subst stB; exact ⟨reqInL1, rfl, hP3a⟩
        obtain ⟨reqInL2, rfl, hP3b⟩ := hStBFin
        exact ⟨hSt2Comp, hSt2Sub, hP3b⟩
    exact hPM.2.1
  · cases hRun

/-- **Top-Level Stage 3a Monotonicity (`slideAndFold_mono_reqBox`)**:
    given a concrete `ReqBoxValid` witness, root monotonicity, and step evaluability,
    every `rawBoundsAt r` and `curBoundsAt r` satisfies `BoxDimSub` against `reqBox`
    under any runtime environment agreeing on scope 0 and satisfying `FoldIntEnv fp r curEnv`,
    and every `sfi.loopBounds` evaluates cleanly under `parEnv` satisfying `FoldIntEnv fp (parentOf r) parEnv`. -/
theorem slideAndFold_mono_reqBox {spec : PipelineSpec} {ap : AnalyzedPipeline} {fp : FoldedPipeline}
    {fnEnv : PureExprEnv} {rootEnv sanEnv : Env} {reqBox : Var → Box}
    (ha : AnalyzedValid spec ap)
    (hSound : ap.sanitizer.EnvSoundAt fnEnv [] rootEnv sanEnv sanEnv)
    (hRSub : ∀ b ∈ spec.buffers, b.constant.isNone = true →
      ∀ box, getBoxAssoc ap.rootBounds b.sym = some box → BoxDimSub fnEnv sanEnv box (reqBox b.sym))
    (hReq : ReqBoxValid fnEnv spec rootEnv reqBox)
    (hSteps : ∀ r, 1 ≤ r → r < spec.loops.size → ∀ node, spec.loops.get? r = some node →
      ∃ s : Int, evalPureInt fnEnv rootEnv node.step = .ok s)
    (hRun : slideAndFold ap = .ok fp) :
    (∀ r < spec.loops.size, ∀ curEnv : Env,
      (∀ v, OkVarAtScope spec ap.resolved ap.sanitizer 0 v → curEnv v = sanEnv v) →
      FoldIntEnv fp r curEnv →
      ∀ b ∈ spec.buffers, b.constant.isNone = true →
        (∀ rawB, fp.rawBoundsAt r b.sym = some rawB → BoxDimSub fnEnv curEnv rawB (reqBox b.sym)) ∧
        (∀ curB, fp.curBoundsAt r b.sym = some curB → BoxDimSub fnEnv curEnv curB (reqBox b.sym))) ∧
    (∀ r, 1 ≤ r → r < spec.loops.size → ∀ sfi, fp.findScopeFold? r = some sfi →
      ∀ parEnv : Env,
      (∀ v, OkVarAtScope spec ap.resolved ap.sanitizer 0 v → parEnv v = sanEnv v) →
      FoldIntEnv fp (spec.loops.parentOf r) parEnv →
      ∃ lo hi : Int, evalPureInterval fnEnv parEnv sfi.loopBounds = .ok (some lo, some hi)) := by
  have hspec := ha.spec_eq; have hv := ha.resolved_valid; subst hspec
  have hf := slideAndFold_valid ha hRun
  -- Unpack `slideAndFold` into `hAll : slideAndFoldAllLoops ... = .ok (sfs, bfs1, nxt1)`
  have hUnpack := hRun
  unfold slideAndFold at hUnpack
  simp only [bind, Except.bind] at hUnpack
  set initBufFolds : List BufferFoldInfo :=
    ap.nodes.map fun n => { sym := n.sym, foldFactors := List.replicate n.expr.dims.length none, slideInfo? := none }
  split at hUnpack; · cases hUnpack
  rename_i resAll hAll
  rcases resAll with ⟨sfs, bfsFin, nxtFin⟩
  dsimp only at hUnpack
  split at hUnpack; · cases hUnpack
  rename_i bfs2 _
  simp only [Except.ok.injEq] at hUnpack; subst fp
  set fp : FoldedPipeline := { base := ap, scopeFolds := sfs, bufFolds := bfs2, nextVarId := nxtFin }
  have hSfsLen := hf.scopeFolds_len
  have hSfsRefs := hf.scopeFolds_refs
  have hSfsFind := sfs_find?_of_refs hSfsRefs
  -- Generic append-prefix lemma for `foldlM` on `(List α × β)`.
  have hFoldPrefix : ∀ {α β γ ε : Type} (f : List α × β → γ → Except ε (List α × β)),
      (∀ l b x l' b', f (l, b) x = .ok (l', b') → ∃ a, l' = l ++ [a]) →
      ∀ (xs : List γ) (l0 : List α) (b0 : β) (lF : List α) (bF : β),
        xs.foldlM f (l0, b0) = .ok (lF, bF) → ∃ tail, lF = l0 ++ tail := by
    intro α β γ ε f hApp xs
    induction xs with
    | nil =>
      intro l0 b0 lF bF h
      simp only [List.foldlM_nil, pure, Except.pure, Except.ok.injEq, Prod.mk.injEq] at h
      exact ⟨[], by simp [h.1]⟩
    | cons x rest ih =>
      intro l0 b0 lF bF h
      simp only [List.foldlM_cons, bind, Except.bind] at h
      cases h1 : f (l0, b0) x with
      | error _ => simp [h1] at h
      | ok mid =>
        rcases mid with ⟨l1, b1⟩
        simp only [h1] at h
        obtain ⟨a, rfl⟩ := hApp l0 b0 x l1 b1 h1
        obtain ⟨tail, hEq⟩ := ih (l0 ++ [a]) b1 lF bF h
        exact ⟨a :: tail, by simpa [List.append_assoc] using hEq⟩
  -- Unified parametric induction over `List.range (ap.spec.loops.size - 1)` for any `(targetR, curEnv)`.
  have hCore : ∀ (targetR : LoopRef), targetR < ap.spec.loops.size →
      ∀ (curEnv : Env),
        (∀ v, OkVarAtScope ap.spec ap.resolved ap.sanitizer 0 v → curEnv v = sanEnv v) →
        FoldIntEnv fp targetR curEnv →
        (∀ k < ap.spec.loops.size, ap.spec.loops.Ancestor k targetR →
          ∀ b ∈ ap.spec.buffers, b.constant.isNone = true →
            (∀ rawB, fp.rawBoundsAt k b.sym = some rawB → BoxDimSub fnEnv curEnv rawB (reqBox b.sym)) ∧
            (∀ curB, fp.curBoundsAt k b.sym = some curB → BoxDimSub fnEnv curEnv curB (reqBox b.sym))) ∧
        (∀ k, 1 ≤ k → k < ap.spec.loops.size → ap.spec.loops.Ancestor (ap.spec.loops.parentOf k) targetR →
          ∀ sfi, fp.findScopeFold? k = some sfi →
            ∃ lo hi : Int, evalPureInterval fnEnv curEnv sfi.loopBounds = .ok (some lo, some hi)) := by
    intro targetR hTgtLt curEnv hAg0 hFoldInt
    -- Helper: `FoldIntEnv fp targetR curEnv` restricts to `IntEnvWithOMV ap k (omvsOf ap l k) curEnv`
    -- whenever `k` is an ancestor of `targetR` and `l` is a prefix of `sfs`!
    have hIntOfPrefix : ∀ (l : List ScopeFoldInfo) (k : LoopRef),
        (∀ s ∈ l, s ∈ sfs) → k < ap.spec.loops.size → ap.spec.loops.Ancestor k targetR →
        IntEnvWithOMV ap k (omvsOf ap l k) curEnv := by
      intro l k hSubL hkLt hAncK
      refine ⟨hFoldInt.1, hFoldInt.2.1,
        fun a ha1 hAncAK => hFoldInt.2.2.1 a ha1 (LoopNest.Ancestor.trans hAncAK hAncK),
        fun a mv hMem hAncAK => ?_⟩
      obtain ⟨s, hsL, _, hmo, hEqA⟩ := mem_omvsOf_iff.mp hMem
      have hsSfs := hSubL s hsL
      obtain ⟨idx, hIdx, hgi⟩ := List.getElem_of_mem hsSfs
      obtain ⟨s', hs', hRef'⟩ := hSfsRefs idx hIdx
      rw [List.getElem?_eq_getElem hIdx, hgi, Option.some.injEq] at hs'; subst s'
      have hFindS : fp.findScopeFold? s.ref = some s := by
        dsimp only [fp, FoldedPipeline.findScopeFold?]; rw [hRef']
        exact hSfsFind.1 idx hIdx s (by rw [List.getElem?_eq_getElem hIdx, hgi])
      exact hFoldInt.2.2.2 s.ref s mv (by rw [hRef']; exact Nat.succ_pos idx)
        (LoopNest.Ancestor.trans (hEqA ▸ hAncAK) hAncK) hFindS hmo
    -- Prefix witness: for any `done` with `List.range ... = done ++ rem`, the intermediate list `l`
    -- satisfies `l.length = done.length` and agrees elementwise with `sfs`!
    let PMono (done : List Nat) (acc : List ScopeFoldInfo × List BufferFoldInfo × Nat) : Prop :=
      let l := acc.1
      l.length = done.length ∧
      (∀ idx < l.length, l[idx]? = sfs[idx]?) ∧
      (∀ k ≤ done.length, ap.spec.loops.Ancestor k targetR →
        ∀ b ∈ ap.spec.buffers, b.constant.isNone = true →
          (∀ rawB, fp.rawBoundsAt k b.sym = some rawB → BoxDimSub fnEnv curEnv rawB (reqBox b.sym)) ∧
          (∀ curB, fp.curBoundsAt k b.sym = some curB → BoxDimSub fnEnv curEnv curB (reqBox b.sym))) ∧
      (∀ k, 1 ≤ k → k ≤ done.length → ap.spec.loops.Ancestor (ap.spec.loops.parentOf k) targetR →
        ∀ sfi, fp.findScopeFold? k = some sfi →
          ∃ lo hi : Int, evalPureInterval fnEnv curEnv sfi.loopBounds = .ok (some lo, some hi))
    have hPMono : PMono (List.range (ap.spec.loops.size - 1)) (sfs, bfsFin, nxtFin) := by
      unfold slideAndFoldAllLoops at hAll
      refine foldlM_except_inv_rem (List.range (ap.spec.loops.size - 1)) ([], initBufFolds, ap.nextVarId) (sfs, bfsFin, nxtFin) ?_ ?_ hAll
      · refine ⟨rfl, fun _ h => by simp at h, fun k hk _ b hb hnc => ?_, fun k hk1 hk0 => by simp at hk0; omega⟩
        have hk0 : k = 0 := by simp at hk; exact hk
        subst hk0
        obtain ⟨bx, hbx, _, hSf, _⟩ := ha.scopeBounds_complete 0 (by unfold LoopNest.size; omega) b hb
        have hRootEq : ∀ rawB, fp.rawBoundsAt 0 b.sym = some rawB → rawB = bx := fun rawB h => by
          have h1 : getBoxAssoc ap.rootBounds b.sym = some rawB := by simpa [fp, FoldedPipeline.rawBoundsAt] using h
          have h2 : getBoxAssoc ap.rootBounds b.sym = some bx := by simpa [AnalyzedPipeline.scopeBoundsAt] using hbx
          exact Option.some.inj (h1.symm.trans h2)
        have hCurEq : ∀ curB, fp.curBoundsAt 0 b.sym = some curB → curB = bx := fun curB h => by
          have h1 : getBoxAssoc ap.rootBounds b.sym = some curB := by simpa [fp, FoldedPipeline.curBoundsAt] using h
          have h2 : getBoxAssoc ap.rootBounds b.sym = some bx := by simpa [AnalyzedPipeline.scopeBoundsAt] using hbx
          exact Option.some.inj (h1.symm.trans h2)
        have hSub0 : BoxDimSub fnEnv curEnv bx (reqBox b.sym) :=
          boxDimSub_agreeOn hSf (fun v hv0 => (hAg0 v hv0).symm) (hRSub b hb hnc bx (by simpa [AnalyzedPipeline.scopeBoundsAt] using hbx))
        exact ⟨fun rawB h => hRootEq rawB h ▸ hSub0, fun curB h => hCurEq curB h ▸ hSub0⟩
      · intro done i rem ⟨l, bfs, nxt⟩ ⟨l', bfs', nxt'⟩ hSplit ⟨hLLen, hLAgree, hBndD, hLBD⟩ hStep hRem
        obtain ⟨hiEq, hiLt⟩ := range_split_eq hSplit
        set r : LoopRef := i + 1
        have hr1 : 1 ≤ r := Nat.succ_pos i
        have hrLt : r < ap.spec.loops.size := by dsimp [LoopRef, r]; unfold LoopNest.size at hiLt ⊢; omega
        set par : LoopRef := ap.spec.loops.parentOf r
        have hParLt : par < r := LoopNest.parentOf_lt hv.tree_wf (Nat.ne_of_gt hr1) hrLt
        have hParLeD : par ≤ done.length := by dsimp [LoopRef, r, par] at *; omega
        have hParLtSz : par < ap.spec.loops.size := Nat.lt_trans hParLt hrLt
        have hLLenI : l.length = i := hLLen.trans hiEq.symm
        -- Extract `sa`, `parRaw`, `parCur`, `sfi` from `hStep`
        simp only [bind, Except.bind] at hStep
        cases hFindSa : ap.findScope? r with | none => simp [r, hFindSa] at hStep | some sa =>
        simp only [r, hFindSa] at hStep
        obtain ⟨sa', node, hFindSa', hNode, hSaRef, _, _, _, _, _, hStepEq⟩ := ha.scopes_complete r hr1 hrLt
        rw [hFindSa, Option.some.injEq] at hFindSa'; subst sa'
        -- Lookup in `l` agrees with `fp.findScopeFold?` for `1 ≤ k ≤ done.length`
        have hLFind : ∀ k, 1 ≤ k → k ≤ done.length → l.find? (fun s => s.ref == k) = fp.findScopeFold? k := by
          intro k hk1 hkLe
          have hkIdx : k - 1 < l.length := by dsimp [LoopRef] at *; omega
          have hkIdxS : k - 1 < sfs.length := by rw [hSfsLen]; dsimp [LoopRef] at *; omega
          obtain ⟨sk, hsk, hRefK⟩ := hSfsRefs (k - 1) hkIdxS
          have hLGet : l[k - 1]? = some sk := (hLAgree (k - 1) hkIdx).trans hsk
          have hLRefs : ∀ j < l.length, ∃ s, l[j]? = some s ∧ s.ref = j + 1 := fun j hj => by
            have hjS : j < sfs.length := by rw [hSfsLen]; omega
            obtain ⟨sj, hsj, hRefJ⟩ := hSfsRefs j hjS
            exact ⟨sj, (hLAgree j hj).trans hsj, hRefJ⟩
          have h1 := (sfs_find?_of_refs hLRefs).1 (k - 1) hkIdx sk hLGet
          have h2 := hSfsFind.1 (k - 1) hkIdxS sk hsk
          rw [Nat.sub_add_cancel hk1] at h1 h2
          dsimp only [fp, FoldedPipeline.findScopeFold?]; rw [h1, h2]
        have hParBranch : ∃ parRaw parCur,
            (∀ v, getBoxAssoc parRaw v = fp.rawBoundsAt par v) ∧
            (∀ v, getBoxAssoc parCur v = fp.curBoundsAt par v) ∧
            ∃ sfi bfs1 nxt1,
              slideAndFoldOneLoop ap sa parRaw parCur (omvsOf ap l par) bfs nxt = .ok (sfi, bfs1, nxt1) ∧
              l' = l ++ [sfi] ∧ bfs' = bfs1 ∧ nxt' = nxt1 := by
          by_cases hp0 : par = 0
          · have hp0' : ap.spec.loops.parentOf (i + 1) = 0 := hp0
            simp only [hp0', beq_self_eq_true, ↓reduceIte] at hStep
            have hOmvEq : omvsOf ap l par =
                l.filterMap (fun s => if ap.spec.loops.isAncestor s.ref 0 = true then Option.map (fun x => (s.ref, x)) s.origMinVar? else none) := by
              simp [omvsOf, par, r, hp0']
            rw [hOmvEq]
            refine ⟨ap.rootBounds, ap.rootBounds,
              fun v => by simp [fp, FoldedPipeline.rawBoundsAt, par, r, hp0'],
              fun v => by simp [fp, FoldedPipeline.curBoundsAt, par, r, hp0'], ?_⟩
            split at hStep; · cases hStep
            rename_i res1 hOne; rcases res1 with ⟨sfi, bfs1, nxt1⟩
            simp only [Except.ok.injEq, Prod.mk.injEq] at hStep
            exact ⟨sfi, bfs1, nxt1, hOne, hStep.1.symm, hStep.2.1.symm, hStep.2.2.symm⟩
          · have hp1 : 1 ≤ par := Nat.pos_of_ne_zero hp0
            obtain ⟨psf, _, hPsfFind, _⟩ := hf.scopeFolds_complete par hp1 hParLtSz
            have hne : (ap.spec.loops.parentOf (i + 1) == 0) = false := beq_false_of_ne hp0
            have hLPsf : l.find? (fun s => s.ref == ap.spec.loops.parentOf (i + 1)) = some psf :=
              (hLFind par hp1 hParLeD).trans hPsfFind
            simp only [hne, Bool.false_eq_true, ↓reduceIte, hLPsf] at hStep
            have hOmvEq : omvsOf ap l par =
                l.filterMap (fun s => if ap.spec.loops.isAncestor s.ref (ap.spec.loops.parentOf (i + 1)) = true then Option.map (fun x => (s.ref, x)) s.origMinVar? else none) := by
              simp [omvsOf, par, r]
            rw [hOmvEq]
            refine ⟨psf.rawBounds, psf.curBounds,
              fun v => by dsimp only [fp, FoldedPipeline.rawBoundsAt]; rw [beq_false_of_ne hp0, hPsfFind]; rfl,
              fun v => by dsimp only [fp, FoldedPipeline.curBoundsAt]; rw [beq_false_of_ne hp0, hPsfFind]; rfl, ?_⟩
            split at hStep; · cases hStep
            rename_i res1 hOne; rcases res1 with ⟨sfi, bfs1, nxt1⟩
            simp only [Except.ok.injEq, Prod.mk.injEq] at hStep
            exact ⟨sfi, bfs1, nxt1, hOne, hStep.1.symm, hStep.2.1.symm, hStep.2.2.symm⟩
        obtain ⟨parRaw, parCur, hParRawEq, hParCurEq, sfi, bfs1, nxt1, hOne, rfl, rfl, rfl⟩ := hParBranch
        obtain ⟨tail, hSfsEq⟩ := hFoldPrefix _ (fun l0 b0 x l1 b1 hSt => by
          rcases b0 with ⟨bf0, nx0⟩
          dsimp only at hSt; simp only [bind, Except.bind] at hSt
          cases hF : ap.findScope? (x + 1) with | none => simp [hF] at hSt | some saX =>
          simp only [hF] at hSt
          by_cases hp0 : ap.spec.loops.parentOf (x + 1) = 0
          · simp only [hp0, beq_self_eq_true, ↓reduceIte] at hSt
            split at hSt; · cases hSt
            rename_i resX _; rcases resX with ⟨sfiX, _, _⟩
            simp only [Except.ok.injEq, Prod.mk.injEq] at hSt
            exact ⟨sfiX, hSt.1.symm⟩
          · have hne : (ap.spec.loops.parentOf (x + 1) == 0) = false := beq_false_of_ne hp0
            simp only [hne, Bool.false_eq_true, ↓reduceIte] at hSt
            cases hFp : l0.find? (fun s => s.ref == ap.spec.loops.parentOf (x + 1)) with
            | none => simp [hFp] at hSt
            | some psf =>
              simp only [hFp] at hSt
              split at hSt; · cases hSt
              rename_i resX _; rcases resX with ⟨sfiX, _, _⟩
              simp only [Except.ok.injEq, Prod.mk.injEq] at hSt
              exact ⟨sfiX, hSt.1.symm⟩) rem (l ++ [sfi]) (bfs', nxt') sfs (bfsFin, nxtFin) hRem
        have hNewLen : (l ++ [sfi]).length = (done ++ [i]).length := by simp [hLLen]
        have hNewAgree : ∀ idx < (l ++ [sfi]).length, (l ++ [sfi])[idx]? = sfs[idx]? := by
          intro idx hidx
          rw [hSfsEq, List.getElem?_append_left hidx]
        have hSfiInSfs : sfs[i]? = some sfi := by
          have h1 := hNewAgree i (by simp [hLLenI])
          rw [List.getElem?_append_right (by omega)] at h1
          simp [hLLenI] at h1; exact h1.symm
        have hSfiFind : fp.findScopeFold? r = some sfi := by
          dsimp only [fp, FoldedPipeline.findScopeFold?]
          exact hSfsFind.1 i (by rw [hSfsLen]; unfold LoopNest.size at hrLt; omega) sfi hSfiInSfs
        have hParCompAll : ∀ b ∈ ap.spec.buffers,
            ∃ pRaw pCur, getBoxAssoc parRaw b.sym = some pRaw ∧ getBoxAssoc parCur b.sym = some pCur ∧
              pRaw.length = b.dims.length ∧ pCur.length = b.dims.length ∧
              BoxSafe (fun _ => True) pRaw ∧ BoxSafe (fun _ => True) pCur ∧
              (b.sym ∉ ap.spec.inputs → isBoundedBox pRaw = true ∧ isBoundedBox pCur = true) := by
          intro b hb
          obtain ⟨pR, pC, hR, hC, hRL, hCL, hRS, hCS, hBnd⟩ := hf.bounds_complete par hParLtSz b hb
          exact ⟨pR, pC, (hParRawEq b.sym).trans hR, (hParCurEq b.sym).trans hC, hRL, hCL,
            fun iv hiv => let ⟨a, c⟩ := hRS iv hiv; ⟨fun e he => exprSafe_mono (fun _ _ => trivial) (a e he), fun e he => exprSafe_mono (fun _ _ => trivial) (c e he)⟩,
            fun iv hiv => let ⟨a, c⟩ := hCS iv hiv; ⟨fun e he => exprSafe_mono (fun _ _ => trivial) (a e he), fun e he => exprSafe_mono (fun _ _ => trivial) (c e he)⟩,
            hBnd⟩
        refine ⟨hNewLen, hNewAgree, ?_, ?_⟩
        · intro k hkLe hAncK b hb hnc
          have hkLeR : k ≤ r := by simp only [List.length_append, List.length_singleton] at hkLe; dsimp [LoopRef, r]; omega
          by_cases hlt : k < r
          · exact hBndD k (by dsimp [LoopRef, r] at *; omega) hAncK b hb hnc
          · have hEqR : k = r := by dsimp [LoopRef] at *; omega
            subst hEqR
            have hAncPar : ap.spec.loops.Ancestor par targetR :=
              LoopNest.Ancestor.trans (LoopNest.Ancestor.step (Nat.ne_of_gt hr1) (LoopNest.Ancestor.refl _)) hAncK
            have hParSub : ∀ b' ∈ ap.spec.buffers, b'.constant.isNone = true →
                (∀ pRaw, getBoxAssoc parRaw b'.sym = some pRaw → BoxDimSub fnEnv curEnv pRaw (reqBox b'.sym)) ∧
                (∀ pCur, getBoxAssoc parCur b'.sym = some pCur → BoxDimSub fnEnv curEnv pCur (reqBox b'.sym)) := by
              intro b' hb' hnc'
              obtain ⟨h1, h2⟩ := hBndD par hParLeD hAncPar b' hb' hnc'
              exact ⟨fun pR hpR => h1 pR ((hParRawEq b'.sym).symm.trans hpR),
                     fun pC hpC => h2 pC ((hParCurEq b'.sym).symm.trans hpC)⟩
            have hStepEv : ∃ sVal : Int, evalPureInt fnEnv sanEnv sa.step = .ok sVal := by
              obtain ⟨sVal, hS⟩ := hSteps r hr1 hrLt node hNode
              exact ⟨sVal, (hStepEq hSound).1.trans hS⟩
            have hLSubSfs : ∀ s ∈ l, s ∈ sfs := fun s hs => by
              obtain ⟨j, hj, hgj⟩ := List.getElem_of_mem hs
              have hEq := hLAgree j hj
              rw [List.getElem?_eq_getElem hj, hgj] at hEq
              exact List.mem_of_getElem? hEq.symm
            have hIntR : IntEnvWithOMV ap sa.ref
                (match sfi.origMinVar? with | some mv => (sa.ref, mv) :: omvsOf ap l par | none => omvsOf ap l par) curEnv := by
              have hBase := hIntOfPrefix l r hLSubSfs hrLt hAncK
              refine ⟨hBase.1, hBase.2.1, hSaRef ▸ hBase.2.2.1, fun a mv hMem _ => ?_⟩
              cases hO : sfi.origMinVar? with
              | none =>
                rw [hO] at hMem
                obtain ⟨s, hsL, hAP, hmo, hEqA⟩ := mem_omvsOf_iff.mp hMem
                dsimp only at hEqA; subst hEqA
                have hAncA := LoopNest.Ancestor.trans ((LoopNest.isAncestor_iff_Ancestor hv.tree_wf hParLtSz).mp hAP)
                  (LoopNest.Ancestor.step (Nat.ne_of_gt hr1) (LoopNest.Ancestor.refl _))
                exact hBase.2.2.2 s.ref mv (mem_omvsOf_iff.mpr ⟨s, hsL, (LoopNest.isAncestor_iff_Ancestor hv.tree_wf hrLt).mpr hAncA, hmo, rfl⟩) hAncA
              | some mv0 =>
                rw [hO] at hMem
                rcases List.mem_cons.mp hMem with hEqP | hInPar
                · rcases Prod.mk.inj hEqP with ⟨rfl, rfl⟩
                  exact hFoldInt.2.2.2 r sfi mv hr1 hAncK hSfiFind hO
                · obtain ⟨s, hsL, hAP, hmo, hEqA⟩ := mem_omvsOf_iff.mp hInPar
                  dsimp only at hEqA; subst hEqA
                  have hAncA := LoopNest.Ancestor.trans ((LoopNest.isAncestor_iff_Ancestor hv.tree_wf hParLtSz).mp hAP)
                    (LoopNest.Ancestor.step (Nat.ne_of_gt hr1) (LoopNest.Ancestor.refl _))
                  exact hBase.2.2.2 s.ref mv (mem_omvsOf_iff.mpr ⟨s, hsL, (LoopNest.isAncestor_iff_Ancestor hv.tree_wf hrLt).mpr hAncA, hmo, rfl⟩) hAncA
            obtain ⟨hRawSub, hCurSub⟩ := slideAndFoldOneLoop_bounds_mono ha (hSaRef ▸ hr1) (hSaRef ▸ hrLt) (hSaRef ▸ hFindSa)
              hSound hAg0 hReq hStepEv hIntR hParCompAll hParSub hOne b hb hnc
            refine ⟨fun rawB hRaw => hRawSub rawB ?_, fun curB hCur => hCurSub curB ?_⟩
            · simpa [fp, FoldedPipeline.rawBoundsAt, beq_false_of_ne (Nat.ne_of_gt hr1), hSfiFind] using hRaw
            · simpa [fp, FoldedPipeline.curBoundsAt, beq_false_of_ne (Nat.ne_of_gt hr1), hSfiFind] using hCur
        · intro k hk1 hkLe hAncParK sfiK hFindK
          have hkLeR : k ≤ r := by simp only [List.length_append, List.length_singleton] at hkLe; dsimp [LoopRef, r]; omega
          by_cases hlt : k < r
          · exact hLBD k hk1 (by dsimp [LoopRef, r] at *; omega) hAncParK sfiK hFindK
          · have hEqR : k = r := by dsimp [LoopRef] at *; omega
            subst hEqR
            rw [hSfiFind, Option.some.injEq] at hFindK; subst sfiK
            exact slideAndFoldOneLoop_loopBounds_eval ha (hSaRef ▸ hr1) (hSaRef ▸ hrLt)
              (fun b hb => let ⟨_, pC, _, h2, _, h4, _, h6, h7⟩ := hParCompAll b hb; ⟨pC, h2, h4, h6, fun h => (h7 h).2⟩)
              (fun b hb hnc bx hbx => (hBndD par hParLeD hAncParK b hb hnc).2 bx ((hParCurEq b.sym).symm.trans hbx)) hOne
    have hMLen : (List.range (ap.spec.loops.size - 1)).length = ap.spec.loops.size - 1 := List.length_range
    have hLeIff : ∀ k, k < ap.spec.loops.size → k ≤ (List.range (ap.spec.loops.size - 1)).length := by
      intro k hk; rw [hMLen]; omega
    exact ⟨fun k hkLt hAncK => hPMono.2.2.1 k (hLeIff k hkLt) hAncK,
           fun k hk1 hkLt hAncP => hPMono.2.2.2 k hk1 (hLeIff k hkLt) hAncP⟩
  exact ⟨fun r hr curEnv hAg0 hFI => (hCore r hr curEnv hAg0 hFI).1 r hr (LoopNest.Ancestor.refl r),
         fun r hr1 hrLt sfi hFind parEnv hAg0 hFI =>
           have hParLt : ap.spec.loops.parentOf r < ap.spec.loops.size :=
             Nat.lt_trans (LoopNest.parentOf_lt hv.tree_wf (Nat.ne_of_gt hr1) hrLt) hrLt
           (hCore _ hParLt parEnv hAg0 hFI).2 r hr1 hrLt (LoopNest.Ancestor.refl _) sfi hFind⟩

end Slinky.Builder
