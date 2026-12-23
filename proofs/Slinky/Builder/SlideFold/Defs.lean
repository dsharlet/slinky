/-
Stage 3a data structures and top-down sliding-window / storage-folding algorithm (slideAndFold).
-/

module

public import Slinky.Core.Var
public import Slinky.Core.Expr
public import Slinky.Core.Arithmetic
public import Slinky.Input.IR
public import Slinky.Correctness
public import Slinky.Builder.Fresh
public import Slinky.Builder.Bounds.Defs
public import Slinky.Builder.Resolve
public import Slinky.Builder.Analyze.Valid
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

/-- Per-loop concurrency scheduling decision produced by Stage 3a (`scheduleConcurrency`). -/
structure ScopeConcInfo where
  ref                 : LoopRef
  /-- `true` if iterations of `ref` are proven data-parallel (independent); `false` if serial or pipelined. -/
  dataParallel        : Bool
  /-- Effective `maxWorkers` expression emitted on `.loop`:
      - `sa.maxWorkers` when data-parallel,
      - `.const syncStages` when semaphore-pipelined (`syncStages ≥ 2`),
      - `.const 1` when falling back to serial execution. -/
  effectiveMaxWorkers : Expr
  /-- Number of pipelined synchronization stages (`0` for serial/data-parallel; `≥ 2` for pipelined). -/
  syncStages          : Nat
  /-- Fresh 2D semaphore buffer symbol allocated outside loop `ref` iff `syncStages ≥ 2`. -/
  semSym?             : Option Var
  /-- Fresh loop variable for the serial semaphore zero-initialization loop iff `syncStages ≥ 2`. -/
  semInitVar?         : Option Var
  deriving Repr

/-- Complete Stage 3a output passed to Stage 4 (`Emit`). -/
structure FoldedPipeline where
  base       : AnalyzedPipeline
  scopeFolds : List ScopeFoldInfo
  scopeConcs : List ScopeConcInfo := []
  bufFolds   : List BufferFoldInfo
  nextVarId  : Nat

namespace FoldedPipeline

def findScopeFold? (fp : FoldedPipeline) (r : LoopRef) : Option ScopeFoldInfo :=
  fp.scopeFolds.find? (fun sf => sf.ref == r)

def findScopeConc? (fp : FoldedPipeline) (r : LoopRef) : Option ScopeConcInfo :=
  fp.scopeConcs.find? (fun sc => sc.ref == r)

def findBufFold? (fp : FoldedPipeline) (sym : Var) : Option BufferFoldInfo :=
  fp.bufFolds.find? (fun bf => bf.sym == sym)

/-- Effective `maxWorkers` expression emitted for loop `r ≥ 1` (defaults to serial `.const 1`). -/
def effectiveMaxWorkersAt (fp : FoldedPipeline) (r : LoopRef) : Expr :=
  match fp.findScopeConc? r with
  | some sc => sc.effectiveMaxWorkers
  | none => .const 1

/-- Whether loop `r ≥ 1` is statically scheduled as serial (`.const 1`). -/
def isStaticSerialLoop (fp : FoldedPipeline) (r : LoopRef) : Bool :=
  match fp.effectiveMaxWorkersAt r with
  | .const 1 => true
  | _ => false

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

/-- Ancestor `origMinVar` list computed from a `ScopeFoldInfo` list at scope `k`. -/
def omvsOf (ap : AnalyzedPipeline) (sfs : List ScopeFoldInfo) (k : LoopRef) : List (LoopRef × Var) :=
  sfs.filterMap fun s =>
    if ap.spec.loops.isAncestor s.ref k then s.origMinVar?.map (s.ref, ·) else none

/-- Internal buffers produced at/inside non-root loop `r`, stored strictly outside `r`,
    and not already tiled by `loopCrops r`: cropped via `cropBuffer` to `curBoundsAt r`. -/
def loopCropNodes (ap : AnalyzedPipeline) (r : LoopRef) : List BufferNode :=
  let crops := ap.resolved.loopCrops r
  let par := ap.spec.loops.parentOf r
  ap.nodes.filter fun n =>
    !n.isInput && !n.isOutput && !n.isConstant &&
    !(crops.any fun p => p.1 == n.sym) &&
    ap.spec.loops.isAncestor n.storeAt par &&
    match ap.spec.findProducer? n.sym with
    | some f => ap.spec.loops.isAncestor r (ap.resolved.computeAt f.id)
    | none => false

/-- Whether `maxWorkers` is statically non-parallel (`.const k` with `k ≤ 1`). -/
def isStaticNonParallel : Expr → Bool
  | .const k => k ≤ 1
  | _ => false

/-- Extract a static integer constant `≥ 2` from `maxWorkers`, if any. -/
def staticMaxWorkers? : Expr → Option Nat
  | .const k => if k ≥ 2 then some k.toNat else none
  | _ => none

/-- Check that buffer `sym` has no fold at a strict descendant of loop `r`. -/
def noDescendantFoldAt (ap : AnalyzedPipeline) (bfs : List BufferFoldInfo)
    (r : LoopRef) (sym : Var) : Bool :=
  match findBufFoldList? bfs sym with
  | some bf =>
    bf.foldFactors.all fun fi? =>
      match fi? with
      | none => true
      | some fi => fi.loopRef == r || !ap.spec.loops.isAncestor r fi.loopRef
  | none => true

/-- Check that buffer `sym` has no fold at or below loop `r`. -/
def noFoldAtOrBelow (ap : AnalyzedPipeline) (bfs : List BufferFoldInfo)
    (r : LoopRef) (sym : Var) : Bool :=
  match findBufFoldList? bfs sym with
  | some bf =>
    bf.foldFactors.all fun fi? =>
      match fi? with
      | none => true
      | some fi => !ap.spec.loops.isAncestor r fi.loopRef
  | none => true

/-- Check that interval `iv` is total, always-int at `(r, omvs)`, strictly disjoint across
    consecutive iterations of `lv` (`proveDisjoint`), and monotonically non-decreasing in `lv`. -/
def isMonoDisjointDim (ap : AnalyzedPipeline) (r : LoopRef) (omvs : List (LoopRef × Var))
    (lv : Var) (step : Expr) (iv : IntervalExpr) : Bool :=
  isTotalArithInterval iv && intervalAlwaysInt ap r omvs iv &&
  proveDisjoint lv step iv &&
  match iv.min, iv.max with
  | some lo, some hi => isMonoNonDec lv lo && isMonoNonDec lv hi
  | _, _ => false

/-- Check and scale all dimension fold factors at loop `r` on `loopCropNodes ap r` for a
    pipelined loop with `syncStages = S ≥ 2`. Returns `some bfs'` with every `fi.loopRef == r`
    widened to `fi.factor + (S - 1) * adv`, or `none` if any buffer fails concurrency guards. -/
def scaleBufFoldsAtLoop (ap : AnalyzedPipeline) (sa : ScopeAnalysis) (sfi : ScopeFoldInfo)
    (omvs : List (LoopRef × Var)) (syncStages : Nat) (bfs0 : List BufferFoldInfo) :
    Option (List BufferFoldInfo) :=
  let r := sa.ref
  let lv := sa.loopVar
  let step := sa.step
  let stepTotalOk := isTotalArithExpr step && exprAlwaysInt ap 0 [] step
  (loopCropNodes ap r).foldlM (fun bfs n => do
    if !noDescendantFoldAt ap bfs r n.sym then none
    else
      let bf ← findBufFoldList? bfs n.sym
      let rawB ← getBoxAssoc sfi.rawBounds n.sym
      let isSlidHere := match bf.slideInfo? with | some si => si.loopRef == r | none => false
      let hasMonoDisj := rawB.any (isMonoDisjointDim ap r omvs lv step)
      if !isSlidHere && !hasMonoDisj then none
      else
        (bf.foldFactors.zipIdx).foldlM (fun bfs' (fi?, d) =>
          match fi? with
          | none => some bfs'
          | some fi =>
            if fi.loopRef != r then some bfs'
            else if !stepTotalOk then none
            else
              match rawB[d]? with
              | none => none
              | some rawD =>
                let isSlidDim := match bf.slideInfo? with
                  | some si => si.loopRef == r && si.dim == d
                  | none => false
                let dimOk :=
                  isTotalArithInterval rawD && intervalAlwaysInt ap r omvs rawD &&
                  (isSlidDim || isMonoDisjointDim ap r omvs lv step rawD)
                if !dimOk then none
                else
                  match rawD.max with
                  | none => none
                  | some rawHi =>
                    match exprAdvanceUpperBound lv step rawHi with
                    | none => none
                    | some adv =>
                      let scaled := fi.factor + ((syncStages - 1 : Nat) : Int) * adv
                      some (setDimFoldList bfs' n.sym d { fi with factor := scaled })) bfs) bfs0

/-- Decide concurrency schedule for a single loop `r = sa.ref`:
    1. Serial fallback (`.const 1`, `syncStages := 0`) if statically non-parallel or guards fail.
    2. Data-parallel (`sa.maxWorkers`, `dataParallel := true`, `syncStages := 0`) if `sfi.dataParallel`
       and all `loopCrops` & `loopCropNodes` are iteration-independent and unfolded at/below `r`.
    3. Semaphore-pipelined (`.const S`, `dataParallel := false`, `syncStages := S ≥ 2`,
       fresh `semSym` & `semInitVar`) if `!sfi.dataParallel`, `sa.maxWorkers` is a static constant
       `≥ 2`, `scopeItems.length ≥ 2`, and `scaleBufFoldsAtLoop` succeeds. -/
def scheduleConcOneLoop (ap : AnalyzedPipeline) (sa : ScopeAnalysis) (sfi : ScopeFoldInfo)
    (omvs : List (LoopRef × Var)) (bfs : List BufferFoldInfo) (nxt : Nat) :
    ScopeConcInfo × List BufferFoldInfo × Nat :=
  let r := sa.ref
  let serial : ScopeConcInfo :=
    { ref := r, dataParallel := false, effectiveMaxWorkers := .const 1,
      syncStages := 0, semSym? := none, semInitVar? := none }
  if isStaticNonParallel sa.maxWorkers then
    (serial, bfs, nxt)
  else
    let cropsNoFold := (ap.resolved.loopCrops r).all fun (buf, _) => noFoldAtOrBelow ap bfs r buf
    if sfi.dataParallel then
      let cropNodesOk := (loopCropNodes ap r).all fun n =>
        noFoldAtOrBelow ap bfs r n.sym &&
        match getBoxAssoc sfi.rawBounds n.sym with
        | some rawB => rawB.any (isMonoDisjointDim ap r omvs sa.loopVar sa.step)
        | none => false
      if cropsNoFold && cropNodesOk then
        ({ ref := r, dataParallel := true, effectiveMaxWorkers := sa.maxWorkers,
           syncStages := 0, semSym? := none, semInitVar? := none }, bfs, nxt)
      else
        (serial, bfs, nxt)
    else
      let numItems := (ap.resolved.scopeItems r).length
      match staticMaxWorkers? sa.maxWorkers with
      | some maxCap =>
        let S := min numItems maxCap
        if S ≥ 2 && cropsNoFold then
          match scaleBufFoldsAtLoop ap sa sfi omvs S bfs with
          | some bfs' =>
            ({ ref := r, dataParallel := false, effectiveMaxWorkers := .const S,
               syncStages := S, semSym? := some ⟨nxt⟩, semInitVar? := some ⟨nxt + 1⟩ },
             bfs', nxt + 2)
          | none => (serial, bfs, nxt)
        else
          (serial, bfs, nxt)
      | none => (serial, bfs, nxt)

/-- Stage 3a post-pass: assign concurrency schedules (`ScopeConcInfo`), scale ring-buffer fold
    factors for pipelined semaphore loops, and allocate fresh `(semSym, semInitVar)` pairs. -/
def scheduleConcurrency (ap : AnalyzedPipeline) (sfs : List ScopeFoldInfo)
    (bfs0 : List BufferFoldInfo) (nxt0 : Nat) :
    List ScopeConcInfo × List BufferFoldInfo × Nat :=
  (List.range (ap.spec.loops.size - 1)).foldl (fun (scs, bfs, nxt) i =>
    let r : LoopRef := i + 1
    match ap.findScope? r, sfs.find? (fun s => s.ref == r) with
    | some sa, some sfi =>
      let omvs := omvsOf ap sfs r
      let (sci, bfs', nxt') := scheduleConcOneLoop ap sa sfi omvs bfs nxt
      (scs ++ [sci], bfs', nxt')
    | _, _ =>
      let serial : ScopeConcInfo :=
        { ref := r, dataParallel := false, effectiveMaxWorkers := .const 1,
          syncStages := 0, semSym? := none, semInitVar? := none }
      (scs ++ [serial], bfs, nxt)) ([], bfs0, nxt0)

/-- Full Stage 3a entry point: run sliding-window, storage-folding, and concurrency scheduling on `ap`. -/
def slideAndFold (ap : AnalyzedPipeline) : Except BuildError FoldedPipeline := do
  let initBufFolds : List BufferFoldInfo :=
    ap.nodes.map fun n =>
      { sym := n.sym
        foldFactors := List.replicate n.expr.dims.length none
        slideInfo? := none }
  let (sfs, bfs1, nxt1) ← slideAndFoldAllLoops ap initBufFolds ap.nextVarId
  let (scs, bfs2, nxt2) := scheduleConcurrency ap sfs bfs1 nxt1
  let bfs3 ← applyUserFoldFactors ap sfs bfs2 ⟨nxt2⟩
  .ok {
    base := ap
    scopeFolds := sfs
    scopeConcs := scs
    bufFolds := bfs3
    nextVarId := nxt2
  }

end Slinky.Builder
