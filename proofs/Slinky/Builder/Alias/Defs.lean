/-
Stage 3b data structures (AliasTransform, AliasForest, AliasedPipeline) and aliasCopies algorithm.
-/

module

public import Slinky.Builder.Alias.Arith

@[expose] public section

namespace Slinky.Builder

/-! ### Section 2: Stage 3b Data Structures (`AliasTransform`, `AliasForest`, `AliasedPipeline`) -/

/-- Concrete view-statement recipe emitted for an aliased child buffer `child` of `parent`. -/
inductive AliasEmitKind where
  /-- Identity coordinate view (`cloneBuffer` or `cropBuffer` to `physBounds`). -/
  | cropOnly (noCrop : Bool := false)
  /-- Sliced view of `parent` (`sliceBuffer` at `slices`, then optional `cropBuffer`). -/
  | sliceView (slices : List (Option Expr))
  /-- Permuted view of `parent` (`transpose` with bijective/injective `perm`, then optional `cropBuffer`). -/
  | transposeView (perm : List (Option Nat)) (noCrop : Bool := false)
  /-- Affine shifted/folded `makeBuffer` view of an internal-rooted diagonal-`CoordMap` `parent`. -/
  | shiftedMakeBuffer (offsets : List Expr) (inheritFold : List Bool)
  deriving Repr

/-- Per-edge affine copy-aliasing transform linking `child` to `parent`. -/
structure AliasTransform where
  copyFunc     : FuncId
  inputIdx     : Nat
  isForward    : Bool
  isPadded     : Bool
  isMultiInput : Bool
  emitKind     : AliasEmitKind
  /-- Maps child dim `d` to parent dim `some pd`. Always injective with no `none` entries. -/
  permutation  : List (Option Nat)
  /-- Per child dim scale (`1` for all unit-stride affine aliases). -/
  scales       : List Int
  /-- Per child dim offset: `parent_coord[perm[d]] = child_coord[d] + offsets[d]`. -/
  offsets      : List Expr
  /-- For backward `makeStack` aliases: sliced dimensions of `parent`. -/
  outputSlice  : List (Option Expr)
  /-- Whether child dim `d` inherits `parent`'s ring-buffer fold factor. -/
  inheritFold  : List Bool
  deriving Repr

/-- DAG-level alias forest produced by Stage 3b (`aliasCopies`). -/
structure AliasForest where
  /-- Association list `(child, parent, tr)` for every aliased internal buffer. -/
  parentOf        : List (Var × Var × AliasTransform) := []
  /-- Physical allocation bounds at `storeAt` (may be grown beyond `rawBoundsAt storeAt`). -/
  physBounds      : List (Var × BoxExpr) := []
  /-- Internal roots whose physical bounds were grown beyond `origBounds`. -/
  wasGrown        : List Var := []
  /-- Fresh `.shared` backing symbol allocated for each `wasGrown` buffer. -/
  sharedSyms      : List (Var × Var) := []
  /-- Fresh intermediate view symbol for each `.sliceView`/`.transposeView` child that crops. -/
  viewTmpSyms     : List (Var × Var) := []
  /-- Copy edges `(copyFunc.id, inputIdx)` completely eliminated by aliasing. -/
  eliminatedEdges : List (FuncId × Nat) := []
  deriving Repr

/-- Complete Stage 3b output passed to Stage 4 (`Emit`). -/
structure AliasedPipeline where
  folded    : FoldedPipeline
  forest    : AliasForest
  nextVarId : Nat

namespace AliasForest

def empty : AliasForest := {}

def parentOf? (af : AliasForest) (v : Var) : Option (Var × AliasTransform) :=
  (af.parentOf.find? (fun p => p.1 == v)).map Prod.snd

def isAliased (af : AliasForest) (v : Var) : Bool :=
  (af.parentOf? v).isSome

def findRootFuel (af : AliasForest) : Nat → Var → Var
  | 0, v => v
  | fuel + 1, v =>
    match af.parentOf? v with
    | some (p, _) => af.findRootFuel fuel p
    | none => v

def findRoot (af : AliasForest) (v : Var) : Var :=
  af.findRootFuel (af.parentOf.length + 1) v

def aliasDepthFuel (af : AliasForest) : Nat → Var → Nat
  | 0, _ => 0
  | fuel + 1, v =>
    match af.parentOf? v with
    | some (p, _) => 1 + af.aliasDepthFuel fuel p
    | none => 0

def aliasDepth (af : AliasForest) (v : Var) : Nat :=
  af.aliasDepthFuel (af.parentOf.length + 1) v

def isGrown (af : AliasForest) (v : Var) : Bool :=
  v ∈ af.wasGrown

def sharedSym? (af : AliasForest) (v : Var) : Option Var :=
  (af.sharedSyms.find? (fun p => p.1 == v)).map Prod.snd

def viewTmpSym? (af : AliasForest) (v : Var) : Option Var :=
  (af.viewTmpSyms.find? (fun p => p.1 == v)).map Prod.snd

def isEliminatedEdge (af : AliasForest) (fid : FuncId) (idx : Nat) : Bool :=
  af.eliminatedEdges.any (fun p => p.1 == fid && p.2 == idx)

def physBoundsOf? (af : AliasForest) (v : Var) : Option BoxExpr :=
  getBoxAssoc af.physBounds v

/-- Check whether every edge from `v` up to its alias root uses only `.cropOnly` or
    `.shiftedMakeBuffer` (preserving diagonal `CoordMap` on internal roots). -/
def chainIsDiagonalFuel (af : AliasForest) : Nat → Var → Bool
  | 0, _ => false
  | fuel + 1, v =>
    match af.parentOf? v with
    | none => true
    | some (p, tr) =>
      match tr.emitKind with
      | .cropOnly _ | .shiftedMakeBuffer _ _ => af.chainIsDiagonalFuel fuel p
      | .sliceView _ | .transposeView _ _ => false

def chainIsDiagonal (af : AliasForest) (v : Var) : Bool :=
  af.chainIsDiagonalFuel (af.parentOf.length + 1) v

end AliasForest

namespace AliasedPipeline

abbrev ap (al : AliasedPipeline) : AnalyzedPipeline := al.folded.base
abbrev spec (al : AliasedPipeline) : PipelineSpec := al.folded.base.spec

/-- Physical allocation bounds for `sym` at its `storeAt` scope. -/
def physBoundsAtStore (al : AliasedPipeline) (sym : Var) : BoxExpr :=
  match al.forest.physBoundsOf? sym with
  | some bx => bx
  | none =>
    match al.ap.findNode? sym with
    | some n => (al.folded.rawBoundsAt n.storeAt sym).getD n.allocBounds
    | none => []

/-- Backing symbol of `sym` to use when creating an alias child of `sym`:
    `sharedSym` if grown, else `uncroppedSym` if cropped inside a loop, else `sym`. -/
def backingSymForAlias (al : AliasedPipeline) (sym : Var) : Var :=
  match al.forest.sharedSym? sym with
  | some s => s
  | none =>
    match al.ap.findNode? sym with
    | some n => if n.needsUncropped then n.uncroppedSym.getD sym else sym
    | none => sym

/-- Whether `f` is an unpadded copy whose edges were ALL eliminated by aliasing. -/
def isEliminatedCopyFunc (al : AliasedPipeline) (f : Func) : Bool :=
  match f.kind with
  | .copy _ false =>
    (List.range f.inputs.length).all (fun i => al.forest.isEliminatedEdge f.id i)
  | _ => false

/-- Whether `sym`'s producer in `spec.funcs` is a completely eliminated unpadded copy. -/
def isEliminatedProducer (al : AliasedPipeline) (sym : Var) : Bool :=
  match al.spec.findProducer? sym with
  | some f => al.isEliminatedCopyFunc f
  | none => false

/-- Whether `sym`'s alias-tree root is a read-only external input or constant buffer. -/
def isExtReadOnlyRoot (al : AliasedPipeline) (sym : Var) : Bool :=
  match al.ap.findNode? (al.forest.findRoot sym) with
  | some rn => rn.isInput || rn.isConstant
  | none => false

/-- Effective ring-buffer fold factor of buffer `sym` on dim `d`:
    - Unaliased roots keep Stage 3a's `folded.dimFoldAt sym d`.
    - Aliased children inherit fold factor only when `tr.inheritFold[d] = true`
      (and recursively from their parent); otherwise unfolded (`none`). -/
def effectiveDimFoldFuel (al : AliasedPipeline) : Nat → Var → Nat → Option DimFoldInfo
  | 0, _, _ => none
  | fuel + 1, sym, d =>
    match al.forest.parentOf? sym with
    | none => al.folded.dimFoldAt sym d
    | some (p, tr) =>
      if tr.inheritFold.getD d false then
        match tr.permutation[d]? with
        | some (some pd) => al.effectiveDimFoldFuel fuel p pd
        | _ => none
      else none

def effectiveDimFoldAt (al : AliasedPipeline) (sym : Var) (d : Nat) : Option DimFoldInfo :=
  al.effectiveDimFoldFuel (al.forest.parentOf.length + 1) sym d

end AliasedPipeline

/-! ### Section 3: Coordinate Transform Semantics & Box Mapping -/

/-- Pure coordinate mapping induced by a single `AliasTransform` edge (from child logical
    coordinates `c` to parent logical coordinates), given evaluated offsets and slice values.
    Always returns a `Coord` of length `parentRank`. -/
def evalEdgeMap (tr : AliasTransform) (parentRank : Nat)
    (offVals : List Int) (sliceVals : List (Option Int)) (c : Coord) : Coord :=
  match tr.emitKind with
  | .cropOnly _ => (List.range parentRank).map fun d => c.getD d 0
  | .sliceView _ =>
    let rec ins : Nat → List (Option Int) → Nat → Coord
      | 0, _, _ => []
      | n + 1, [], ci => c.getD ci 0 :: ins n [] (ci + 1)
      | n + 1, some v :: sRest, ci => v :: ins n sRest ci
      | n + 1, none :: sRest, ci => c.getD ci 0 :: ins n sRest (ci + 1)
    ins parentRank sliceVals 0
  | .transposeView perm _ =>
    (List.range parentRank).map fun pd =>
      match (perm.zipIdx).find? (fun (p?, _) => p? == some pd) with
      | some (_, cd) => c.getD cd 0
      | none => 0
  | .shiftedMakeBuffer _ _ =>
    (List.range parentRank).map fun pd => c.getD pd 0 + offVals.getD pd 0

/-- Map a symbolic child box `childBox` into `parent`'s coordinate space via `tr`. -/
def mapChildBoxToParent (tr : AliasTransform) (childBox : BoxExpr) (parentRank : Nat) : BoxExpr :=
  match tr.emitKind with
  | .cropOnly _ => childBox.take parentRank
  | .sliceView slices =>
    let rec go : Nat → List (Option Expr) → Nat → BoxExpr
      | 0, _, _ => []
      | n + 1, [], ci =>
        childBox.getD ci IntervalExpr.all :: go n [] (ci + 1)
      | n + 1, some se :: sRest, ci =>
        IntervalExpr.point se :: go n sRest ci
      | n + 1, none :: sRest, ci =>
        childBox.getD ci IntervalExpr.all :: go n sRest (ci + 1)
    go parentRank slices 0
  | .transposeView perm _ =>
    (List.range parentRank).map fun pd =>
      match (perm.zipIdx).find? (fun (p?, _) => p? == some pd) with
      | some (_, cd) => childBox.getD cd IntervalExpr.all
      | none => IntervalExpr.point (.const 0)
  | .shiftedMakeBuffer offsets _ =>
    (List.range parentRank).map fun pd =>
      shiftIntervalExpr (childBox.getD pd IntervalExpr.all) (offsets.getD pd (.const 0))

/-! ### Section 4: Affine Copy-Edge Analysis (`buildForwardTransform`, `buildBackwardTransform`) -/

/-- Whether a buffer has any Stage 3a fold factor on any dimension. -/
def hasAnyFold (fp : FoldedPipeline) (sym : Var) : Bool :=
  match fp.findBufFold? sym with
  | some bf => bf.foldFactors.any Option.isSome
  | none => false

/-- Whether a buffer has any Stage 3a fold factor OR sliding decision. -/
def hasAnyFoldOrSlide (fp : FoldedPipeline) (sym : Var) : Bool :=
  match fp.findBufFold? sym with
  | some bf => bf.foldFactors.any Option.isSome || bf.slideInfo?.isSome
  | none => false

/-- Whether `sym` is used as the primary `src` (`inputs[0]`) of any padded copy in `spec.funcs`. -/
def isSrcOfAnyPaddedCopy (spec : PipelineSpec) (sym : Var) : Bool :=
  spec.funcs.any fun f =>
    match f.kind, f.inputs with
    | .copy _ true, srcInp :: _ => srcInp.buffer == sym
    | _, _ => false

/-- Whether `sym` is used by any copy that is unsafe when `sym` aliases an external input
    or constant buffer:
    - primary `src` (`inputs[0]`) of a padded copy (OOB external input would write `pad` instead of aborting),
    - input of an unpadded copy writing directly to an external output (OOB external input would skip),
    - input of an unpadded copy with non-implied `inputCrop` (`.cropBuffer` cannot crop broadcast dims). -/
def isSrcOfUnsafeCopyForExtRoot (spec : PipelineSpec) (sym : Var) : Bool :=
  spec.funcs.any fun f =>
    match f.kind, f.outputs with
    | .copy _ true, _ =>
      match f.inputs with
      | srcInp :: _ => srcInp.buffer == sym
      | _ => false
    | .copy _ false, [o] =>
      let dstRank := (spec.findBuffer? o.buffer).map (·.dims.length) |>.getD 0
      f.inputs.any fun inp =>
        inp.buffer == sym && (spec.outputs.contains o.buffer || !edgeInputCropImplied o dstRank inp)
    | _, _ => false

/-- Check whether `perm` is a bijection on `0 .. rank - 1` (all `some k`, `k < rank`, `Nodup`,
    length = `rank`). -/
def isBijectivePerm (rank : Nat) (perm : List (Option Nat)) : Bool :=
  perm.length == rank &&
  let idxs := perm.filterMap id
  idxs.length == rank &&
  idxs.all (fun k => k < rank) &&
  idxs.eraseDups.length == rank

/-- Check whether `perm` is the identity permutation `[some 0, some 1, ..., some (rank - 1)]`. -/
def isIdentityPerm (rank : Nat) (perm : List (Option Nat)) : Bool :=
  perm == (List.range rank).map some

/-- Analyze `sinp.bounds` against `o.dims` to extract `(src_d, offset)` for each `dst_d`:
    every `src_x[src_d]` must have the form `o.dims[dst_d] + offset` for a unique `dst_d`,
    and every `dst_d` must map to a unique `src_d < srcRank` (`srcRank = sinp.bounds.length`). -/
def analyzeAffineCopyAxes (srcRank : Nat) (dstDims : List Var) (srcBounds : BoxExpr) :
    Option (List (Nat × Expr)) :=
  if srcBounds.length != srcRank then none
  else
    -- Each `dst_d` finds the unique `src_d` whose bound mentions `dstDims[dst_d]` and is a unit shift.
    let pairs? : Option (List (Nat × Expr)) := (dstDims.zipIdx).mapM fun (dv, _) =>
      let hits := (srcBounds.zipIdx).filterMap fun (iv, sd) =>
        match iv.min, iv.max with
        | some lo, some hi =>
          if exprBeq lo hi && exprMentionsVar dv lo then
            (extractUnitShift? dv dstDims lo).map (fun off => (sd, off))
          else none
        | _, _ => none
      match hits with
      | [(sd, off)] => if sd < srcRank then some (sd, off) else none
      | _ => none
    match pairs? with
    | none => none
    | some pairs =>
      let srcDims := pairs.map Prod.fst
      if srcDims.eraseDups.length == pairs.length && pairs.length == srcRank then
        some pairs
      else none

/-- Analyze a forward copy-aliasing candidate (`dst` aliasing `src`) for copy edge `(sf, inputIdx)`. -/
def buildForwardTransform (fp : FoldedPipeline) (af : AliasForest)
    (sf : SanitizedFunc) (inputIdx : Nat) : Option AliasTransform :=
  let ap := fp.base
  match sf.orig.kind, sf.orig.outputs, sf.inputs[inputIdx]? with
  | .copy _ isPadded, [o], some sinp =>
    let isMulti := !isPadded && sf.inputs.length > 1
    if isMulti then none
    else if sinp.outputSlice.any Option.isSome then none
    else if !sinp.outputCrop.all isUnconstrainedInterval then none
    else
      match ap.findNode? sinp.orig.buffer, ap.findNode? o.buffer with
      | some srcNode, some dstNode =>
        let srcRank := srcNode.expr.dims.length
        let dstRank := dstNode.expr.dims.length
        if o.dims.length != dstRank || srcRank != dstRank then none
        else
          match analyzeAffineCopyAxes srcRank o.dims sinp.bounds with
          | none => none
          | some pairs =>
            let perm : List (Option Nat) := pairs.map (fun p => some p.1)
            let offs : List Expr := pairs.map Prod.snd
            let allZero := offs.all isConstZero
            let isId := isIdentityPerm dstRank perm
            let rootSym := af.findRoot srcNode.sym
            let rootIsExtReadOnly :=
              match ap.findNode? rootSym with
              | some rn => rn.isInput || rn.isConstant
              | none => true
            let rootIsInternal :=
              match ap.findNode? rootSym with
              | some rn => !rn.isInput && !rn.isOutput && !rn.isConstant
              | none => false
            let srcFolded := hasAnyFold fp srcNode.sym
            let inheritFold : List Bool := (List.range dstRank).map fun d =>
              (fp.dimFoldAt srcNode.sym d).isSome
            let emitKind? : Option AliasEmitKind :=
              if isId && allZero && !srcFolded then
                some (.cropOnly rootIsExtReadOnly)
              else if !isId && allZero && !isPadded && !srcFolded && isBijectivePerm dstRank perm then
                some (.transposeView perm rootIsExtReadOnly)
              else if isId && rootIsInternal && af.chainIsDiagonal srcNode.sym then
                -- For folded parents, only allow zero offset on folded dims.
                let foldOffOk := (List.range dstRank).all fun d =>
                  !(inheritFold.getD d false) || isConstZero (offs.getD d (.const 0))
                if foldOffOk then
                  if allZero && !srcFolded then some (.cropOnly false)
                  else some (.shiftedMakeBuffer offs inheritFold)
                else none
              else none
            emitKind?.map fun ek =>
              { copyFunc := sf.orig.id
                inputIdx := inputIdx
                isForward := true
                isPadded := isPadded
                isMultiInput := false
                emitKind := ek
                permutation := perm
                scales := List.replicate dstRank 1
                offsets := offs
                outputSlice := []
                inheritFold := inheritFold }
      | _, _ => none
  | _, _, _ => none

/-- Analyze a backward copy-aliasing candidate (`src` aliasing `dst`) for copy edge `(sf, inputIdx)`.
    Supports `makeCopy`, `makePaddedCopy`, `makeConcat`, and `makeStack`. -/
def buildBackwardTransform (fp : FoldedPipeline) (af : AliasForest)
    (sf : SanitizedFunc) (inputIdx : Nat) : Option AliasTransform :=
  let ap := fp.base
  match sf.orig.kind, sf.orig.outputs, sf.inputs[inputIdx]? with
  | .copy _ isPadded, [o], some sinp =>
    let isMulti := !isPadded && sf.inputs.length > 1
    match ap.findNode? sinp.orig.buffer, ap.findNode? o.buffer with
    | some srcNode, some dstNode =>
      let srcRank := srcNode.expr.dims.length
      let dstRank := dstNode.expr.dims.length
      let hasSlice := sinp.outputSlice.any Option.isSome
      let numSliced := sinp.outputSlice.countP Option.isSome
      if o.dims.length != srcRank then none
      else if hasSlice && (srcRank + numSliced != dstRank || isPadded) then none
      else if !hasSlice && srcRank != dstRank then none
      else
        match analyzeAffineCopyAxes srcRank o.dims sinp.bounds with
        | none => none
        | some pairs =>
          -- `pairs[dst_d] = (src_d, off)` means `src_coord[src_d] = dst_unsliced[dst_d] + off`,
          -- hence `dst_coord[unslicedDim outputSlice dst_d] = src_coord[src_d] + (-off)`.
          let invPairs? : Option (List (Nat × Expr)) := (List.range srcRank).mapM fun sd =>
            match (pairs.zipIdx).find? (fun ((s, _), _) => s == sd) with
            | some ((_, off), dst_d) =>
              let od := unslicedDim sinp.outputSlice dst_d
              if od < dstRank then some (od, simpNegOff off) else none
            | none => none
          match invPairs? with
          | none => none
          | some invPairs =>
            let perm : List (Option Nat) := invPairs.map (fun p => some p.1)
            let offs : List Expr := invPairs.map Prod.snd
            let allZero := offs.all isConstZero
            let rootSym := af.findRoot dstNode.sym
            let rootIsInternal :=
              match ap.findNode? rootSym with
              | some rn => !rn.isInput && !rn.isOutput && !rn.isConstant
              | none => false
            let emitKind? : Option AliasEmitKind :=
              if hasSlice then
                -- `makeStack` style: require identity on unsliced dims & zero offsets.
                let sliceIdentity := (List.range srcRank).all fun d =>
                  perm[d]? == some (some (unslicedDim sinp.outputSlice d))
                if sliceIdentity && allZero && sinp.outputSlice.length ≤ dstRank then
                  some (.sliceView sinp.outputSlice)
                else none
              else
                let isId := isIdentityPerm dstRank perm
                if isId && allZero then
                  some (.cropOnly false)
                else if !isId && allZero && !isPadded && isBijectivePerm dstRank perm then
                  some (.transposeView perm false)
                else if isId && rootIsInternal && af.chainIsDiagonal dstNode.sym then
                  some (.shiftedMakeBuffer offs (List.replicate srcRank false))
                else none
            emitKind?.map fun ek =>
              { copyFunc := sf.orig.id
                inputIdx := inputIdx
                isForward := false
                isPadded := isPadded
                isMultiInput := isMulti
                emitKind := ek
                permutation := perm
                scales := List.replicate srcRank 1
                offsets := offs
                outputSlice := sinp.outputSlice
                inheritFold := List.replicate srcRank false }
    | _, _ => none
  | _, _, _ => none

/-! ### Section 5: Safety Checks & Commit (`tryCommitAlias`) -/

/-- Check that merging `childRoot`'s alias tree into `parentRoot`'s alias tree never puts
    two distinct outputs of a `.call` func in the same tree, never puts an input and an
    output of the same `.call` func in the same tree, never puts a padded copy's `pad`
    buffer in the same tree as its `dst`, and never puts a padded copy's `src` and `dst`
    in the same tree unless that padded copy itself is committed as an alias edge. -/
def callAndPadTreesDisjoint (spec : PipelineSpec) (af : AliasForest)
    (childRoot parentRoot : Var) (newPaddedCopy? : Option FuncId := none) : Bool :=
  let inC (v : Var) : Bool := af.findRoot v == childRoot
  let inP (v : Var) : Bool := af.findRoot v == parentRoot
  let cross (u v : Var) : Bool := (inC u && inP v) || (inP u && inC v)
  spec.funcs.all fun f =>
    match f.kind with
    | .call _ _ _ =>
      let outs := f.outputs.map (·.buffer)
      let ins := f.inputs.map (·.buffer)
      -- No two distinct outputs of `f` merge into one tree.
      (outs.zipIdx).all (fun (o1, j1) =>
        (outs.zipIdx).all (fun (o2, j2) => j1 == j2 || !cross o1 o2)) &&
      -- No input and output of `f` merge into one tree.
      ins.all (fun inp => outs.all (fun out => !cross inp out))
    | .copy _ true =>
      match f.inputs, f.outputs with
      | [srcInp, padInp], [o] =>
        let isAliasedPad := newPaddedCopy? == some f.id ||
          af.parentOf.any (fun (_, _, tr) => tr.copyFunc == f.id && tr.isPadded)
        !cross padInp.buffer o.buffer && (isAliasedPad || !cross srcInp.buffer o.buffer)
      | _, _ => true
    | .copy _ false =>
      -- Prevent two distinct un-eliminated inputs of a non-eliminated copy from conflicting
      -- with `dst` in ways not justified by their own edge: actually an un-eliminated edge
      -- `src → dst` must not have `src` and `dst` in the same tree!
      match f.outputs with
      | [o] =>
        (f.inputs.zipIdx).all fun (inp, i) =>
          af.isEliminatedEdge f.id i || !cross inp.buffer o.buffer
      | _ => true

/-- Check whether two input edges `i ≠ j` of a multi-input copy `sf` write provably disjoint
    regions of output `o` (either via distinct `outputSlice` values at some dim, or disjoint
    `outputCrop` intervals at some dim). -/
def copyEdgesDisjoint (sinpI sinpJ : SanitizedFuncInput) (dstRank : Nat) : Bool :=
  (List.range dstRank).any fun d =>
    -- Disjoint via `outputSlice`: both slice dim `d` at provably unequal expressions.
    let sliceDisj :=
      match sinpI.outputSlice[d]?, sinpJ.outputSlice[d]? with
      | some (some e1), some (some e2) => proveNe e1 e2
      | _, _ => false
    -- Disjoint via `outputCrop`: both crop dim `d` to provably disjoint intervals.
    let cropDisj :=
      match sinpI.outputCrop[d]?, sinpJ.outputCrop[d]? with
      | some iv1, some iv2 => proveIntervalDisjoint iv1 iv2
      | _, _ => false
    sliceDisj || cropDisj

/-- Check whether `child`'s mapped bounds fit inside `sinp.outputCrop` and `sinp.outputSlice`
    and whether `sinp` is provably disjoint from every other input edge of `sf`. -/
def multiInputSliceSafe (sf : SanitizedFunc) (inputIdx : Nat) (dstRank : Nat)
    (mappedInParent parentOrigBounds : BoxExpr) : Bool :=
  match sf.inputs[inputIdx]? with
  | none => false
  | some sinp =>
    let allDisj := (sf.inputs.zipIdx).all fun (other, j) =>
      j == inputIdx || copyEdgesDisjoint sinp other dstRank
    let fitsOutCrop :=
      if sinp.outputCrop.isEmpty then true
      else proveBoxSubset mappedInParent sinp.outputCrop
    let fitsParentOrig := proveBoxSubset mappedInParent parentOrigBounds
    allDisj && fitsOutCrop && fitsParentOrig

/-- Current physical bounds of `sym` in `(fp, af)`. -/
def curPhysBounds (fp : FoldedPipeline) (af : AliasForest) (sym : Var) : BoxExpr :=
  match af.physBoundsOf? sym with
  | some bx => bx
  | none =>
    match fp.base.findNode? sym with
    | some n => (fp.rawBoundsAt n.storeAt sym).getD n.allocBounds
    | none => []

/-- Check whether `child`'s `origBounds` at `parent.storeAt` fits inside `sinp.inputCrop`
    (required for padded copies so border writes never clobber `src` interior). -/
def paddedInputCropSafe (fp : FoldedPipeline) (sinp : SanitizedFuncInput) (srcNode : BufferNode) : Bool :=
  if sinp.inputCrop.all isUnconstrainedInterval then true
  else
    let srcOrig := (fp.rawBoundsAt srcNode.storeAt srcNode.sym).getD srcNode.allocBounds
    proveBoxSubset srcOrig sinp.inputCrop

/-- Check whether `sf`'s `inputCrop` is implied for an unpadded copy edge. -/
def unpaddedInputCropSafe (ap : AnalyzedPipeline) (sf : SanitizedFunc) (sinp : SanitizedFuncInput) : Bool :=
  match sf.orig.outputs with
  | [o] =>
    let dstRank := (ap.spec.findBuffer? o.buffer).map (·.dims.length) |>.getD 0
    edgeInputCropImplied o dstRank sinp.orig
  | _ => false

/-- Check whether any node in `rootSym`'s alias tree is a padded alias child. -/
def treeHasNoPaddedChild (af : AliasForest) (rootSym : Var) : Bool :=
  af.parentOf.all fun (_, p, tr) =>
    !(af.findRoot p == rootSym && tr.isPadded)

/-- Check whether any node in `rootSym`'s alias tree uses `.shiftedMakeBuffer`. -/
def treeHasShiftedMakeBuffer (af : AliasForest) (rootSym : Var) : Bool :=
  af.parentOf.any fun (_, p, tr) =>
    af.findRoot p == rootSym &&
    match tr.emitKind with
    | .shiftedMakeBuffer _ _ => true
    | _ => false

/-- Check whether `v` is itself a forward padded alias child (kept strictly as a leaf). -/
def isForwardPaddedChild (af : AliasForest) (v : Var) : Bool :=
  match af.parentOf? v with
  | some (_, tr) => tr.isForward && tr.isPadded
  | none => false

/-- Check whether `sym` has any existing alias child in `af`. -/
def hasAliasChild (af : AliasForest) (sym : Var) : Bool :=
  af.parentOf.any (fun (_, p, _) => p == sym)

/-- Check whether `sym` is in `resolved.loopCrops` for some loop `r`. -/
def isLoopCroppedAnywhere (ap : AnalyzedPipeline) (sym : Var) : Bool :=
  (List.range (ap.spec.loops.size - 1)).any fun i =>
    let r : LoopRef := i + 1
    (ap.resolved.loopCrops r).any (fun p => p.1 == sym)

/-- Check whether every buffer currently in `treeRoot`'s alias tree has a total producer
    (`.call` or padded `.copy`, never an unpadded `.copy` that could leave unwritten cells
    exposing pre-existing caller data when aliased into an external output buffer). -/
def treeProducersTotalForExtOut (spec : PipelineSpec) (af : AliasForest) (treeRoot : Var) : Bool :=
  spec.buffers.all fun b =>
    if af.findRoot b.sym == treeRoot then
      match spec.findProducer? b.sym with
      | some f =>
        match f.kind with
        | .copy _ false => false
        | _ => true
      | none => false
    else true

/-- Check that aliasing `child` onto mutable-rooted `parent` via copy `sf` and transform `tr`
    is safe across every non-static-serial loop `r` strictly inside `parent.storeAt` where either
    `child` is stored or `sf` executes:
    - forbids padded alias copies writing into outer-stored roots inside parallel loops, and
    - requires `mapChildBoxToParent tr (rawBoundsAt r child) parentRank ⊆ rawBoundsAt r parent`. -/
def aliasSafeAcrossParallelLoops (fp : FoldedPipeline) (sf : SanitizedFunc)
    (child parent : BufferNode) (tr : AliasTransform) : Bool :=
  let ap := fp.base
  let loops := ap.spec.loops
  (List.range (loops.size - 1)).all fun i =>
    let r : LoopRef := i + 1
    if loops.isAncestor parent.storeAt (loops.parentOf r) &&
       (loops.isAncestor r child.storeAt || loops.isAncestor r (ap.resolved.computeAt sf.orig.id)) &&
       !fp.isStaticSerialLoop r then
      !tr.isPadded &&
      match fp.rawBoundsAt r child.sym, fp.rawBoundsAt r parent.sym with
      | some rC, some rP => proveBoxSubset (mapChildBoxToParent tr rC parent.expr.dims.length) rP
      | _, _ => false
    else true

/-- Try to commit `childSym` aliasing `parentSym` via `tr`, returning updated `AliasForest`
    if every soundness check passes. -/
def tryCommitAlias (fp : FoldedPipeline) (af : AliasForest)
    (sf : SanitizedFunc) (childSym parentSym : Var) (tr : AliasTransform) :
    Option AliasForest :=
  let ap := fp.base
  let spec := ap.spec
  match ap.findNode? childSym, ap.findNode? parentSym, sf.inputs[tr.inputIdx]? with
  | some child, some parent, some sinp =>
    -- 1. Basic structural & acyclicity checks.
    if child.isInput || child.isOutput || child.isConstant then none
    else if (spec.findProducer? childSym).isNone then none
    else if af.isAliased childSym then none
    else
      let childRoot := af.findRoot childSym
      let parentRoot := af.findRoot parentSym
      if childRoot == parentRoot then none
      else if isForwardPaddedChild af parentSym then none
      else if !spec.loops.isAncestor parent.storeAt child.storeAt then none
      else if !exprBeq child.elemSize parent.elemSize then none
      else
        match ap.findNode? parentRoot with
        | none => none
        | some rootNode =>
          -- 2. Call-argument and padded-copy tree disjointness (preserves `ValidCallArgs`!).
          -- Note: for unpadded edges, `sf`'s own `(sf.id, tr.inputIdx)` edge will be eliminated,
          -- so check disjointness with that edge already marked eliminated if `!tr.isPadded`.
          let afPre := if tr.isPadded then af
            else { af with eliminatedEdges := (sf.orig.id, tr.inputIdx) :: af.eliminatedEdges }
          if !callAndPadTreesDisjoint spec afPre childRoot parentRoot
              (if tr.isPadded then some sf.orig.id else none) then none
          -- 3. Input crop safety.
          else if !tr.isPadded && !unpaddedInputCropSafe ap sf sinp then none
          else if tr.isPadded && !paddedInputCropSafe fp sinp (if tr.isForward then parent else child) then none
          -- 4. External input / constant root restrictions (read-only forward aliases only!).
          else if rootNode.isInput || rootNode.isConstant then
            -- External inputs/constants may be broadcast or read-only: only unpadded forward
            -- aliases without existing children or unsafe downstream copy uses are allowed.
            if !tr.isForward || tr.isPadded || hasAliasChild af childSym ||
               isSrcOfUnsafeCopyForExtRoot spec childSym || isLoopCroppedAnywhere ap childSym ||
               hasAnyFoldOrSlide fp childSym then none
            else
              -- Emit without crop (`noCrop = true`) so broadcast dims never get emptied.
              -- External inputs may carry arbitrary broadcast/coordMap descriptors, so only
              -- `.cropOnly true` is allowed on them; constant roots allow `.transposeView _ true`
              -- when the `ConstBuffer` is non-broadcast with matching rank.
              let noCropOk := match tr.emitKind with
                | .cropOnly true =>
                  match rootNode.expr.constant with
                  | some cb => cb.dims.length ≤ rootNode.expr.dims.length
                  | none => true
                | .transposeView _ true =>
                  !rootNode.isInput &&
                  match rootNode.expr.constant with
                  | some cb => cb.dims.length == rootNode.expr.dims.length && cb.dims.all (fun d => d.stride != 0)
                  | none => false
                | _ => false
              if !noCropOk then none
              else
                some { af with
                  parentOf := (childSym, parentSym, tr) :: af.parentOf
                  eliminatedEdges := (sf.orig.id, tr.inputIdx) :: af.eliminatedEdges }
          -- 4b. External output root: every buffer in `childRoot`'s tree must have a total producer.
          else if rootNode.isOutput && !treeProducersTotalForExtOut spec af childRoot then
            none
          -- 4c. Parallel-loop safety for mutable-rooted aliases.
          else if !aliasSafeAcrossParallelLoops fp sf child parent tr then
            none
          -- 5. Folding & sliding compatibility.
          else if hasAnyFoldOrSlide fp childSym then
            -- Conservatively forbid aliasing a buffer that Stage 3a folded or slid.
            none
          else if hasAnyFoldOrSlide fp parentRoot || hasAnyFoldOrSlide fp parentSym then
            -- Parent/root is folded or slid: only allow read-only unpadded forward alias
            -- whose consumers all stay inside every fold loop of `parent` and without growth!
            if !tr.isForward || tr.isPadded || hasAliasChild af childSym ||
               af.isAliased parentSym || isLoopCroppedAnywhere ap childSym then none
            else
              let foldLoopsOk := match fp.findBufFold? parentSym with
                | some bf =>
                  bf.foldFactors.all (fun fi? =>
                    match fi? with
                    | none => true
                    | some fi => allConsumersInLoop ap fi.loopRef childSym) &&
                  (match bf.slideInfo? with
                   | none => true
                   | some si => allConsumersInLoop ap si.loopRef childSym)
                | none => false
              let childAtParent := (fp.rawBoundsAt parent.storeAt childSym).getD child.allocBounds
              let parentOrig := (fp.rawBoundsAt parent.storeAt parentSym).getD parent.allocBounds
              let mapped := mapChildBoxToParent tr childAtParent parent.expr.dims.length
              if foldLoopsOk && proveBoxSubset mapped parentOrig then
                some { af with
                  parentOf := (childSym, parentSym, tr) :: af.parentOf
                  eliminatedEdges := (sf.orig.id, tr.inputIdx) :: af.eliminatedEdges }
              else none
          -- 6. Unfolded, non-broadcast parent (internal or external output).
          else
            -- If `child` was already grown by an inner padded copy, do not re-alias `child`
            -- onto another buffer (keeps growth strictly at tree roots).
            if af.isGrown childSym then none
            else if tr.isPadded then
              if !treeHasNoPaddedChild af parentRoot || !treeHasNoPaddedChild af childRoot then none
              else if tr.isForward then
                -- Forward padded copy (`dst` aliases `src` with optional root growth):
                -- `parent` must be an unaliased, ungrown internal root at the same `storeAt`,
                -- with no existing children (so border writes cannot collide with anything!).
                if rootNode.isOutput || af.isAliased parentSym || af.isGrown parentSym ||
                   hasAliasChild af parentSym || hasAliasChild af childSym ||
                   parent.storeAt != child.storeAt then none
                else
                  let childOrig := (fp.rawBoundsAt child.storeAt childSym).getD child.allocBounds
                  let parentOrig := (fp.rawBoundsAt parent.storeAt parentSym).getD parent.allocBounds
                  let mapped := mapChildBoxToParent tr childOrig parent.expr.dims.length
                  let fitsNoGrow := proveBoxSubset mapped parentOrig
                  if fitsNoGrow then
                    some { af with
                      parentOf := (childSym, parentSym, tr) :: af.parentOf }
                  else
                    -- Grow internal root `parent` to `boxUnion parentOrig mapped`!
                    let grown := boxUnion parentOrig mapped
                    some { af with
                      parentOf := (childSym, parentSym, tr) :: af.parentOf
                      physBounds := setBoxAssoc af.physBounds parentSym grown
                      wasGrown := parentSym :: af.wasGrown }
              else
                -- Backward padded copy (`src` aliases `dst`): no growth, `src` fits inside `dst.origBounds`.
                if af.isGrown parentSym || hasAliasChild af childSym then none
                else
                  let childAtParent := (fp.rawBoundsAt parent.storeAt childSym).getD child.allocBounds
                  let parentOrig := (fp.rawBoundsAt parent.storeAt parentSym).getD parent.allocBounds
                  let mapped := mapChildBoxToParent tr childAtParent parent.expr.dims.length
                  if proveBoxSubset mapped parentOrig then
                    some { af with
                      parentOf := (childSym, parentSym, tr) :: af.parentOf }
                  else none
            else
              -- Unpadded copy onto unfolded non-broadcast parent (internal or external output).
              -- If `parent` was grown (for a forward padded copy), only allow if `child` stays
              -- strictly inside `parent.origBounds`.
              let childAtParent := (fp.rawBoundsAt parent.storeAt childSym).getD child.allocBounds
              let parentOrig := (fp.rawBoundsAt parent.storeAt parentSym).getD parent.allocBounds
              let mapped := mapChildBoxToParent tr childAtParent parent.expr.dims.length
              if tr.isMultiInput then
                -- Multi-input (`makeConcat` / `makeStack`): backward alias only, must stay inside
                -- `parentOrig` AND `outputCrop` AND be pairwise disjoint from all sibling inputs!
                if tr.isForward || af.isGrown parentSym || hasAliasChild af childSym then none
                else if multiInputSliceSafe sf tr.inputIdx parent.expr.dims.length mapped parentOrig then
                  some { af with
                    parentOf := (childSym, parentSym, tr) :: af.parentOf
                    eliminatedEdges := (sf.orig.id, tr.inputIdx) :: af.eliminatedEdges }
                else none
              else
                -- Single-input unpadded copy (forward or backward): `child` fits in `parentOrig`.
                -- If `child` already has children (chained aliasing), require `child.storeAt == parent.storeAt`,
                -- no padded descendants, and diagonal preservation if any descendant uses `.shiftedMakeBuffer`.
                let chainOk := !hasAliasChild af childSym ||
                  (child.storeAt == parent.storeAt && treeHasNoPaddedChild af childSym)
                let subtreeDiagOk := !treeHasShiftedMakeBuffer af childSym ||
                  (!rootNode.isInput && !rootNode.isOutput && !rootNode.isConstant &&
                   af.chainIsDiagonal parentSym &&
                   match tr.emitKind with | .cropOnly _ | .shiftedMakeBuffer _ _ => true | _ => false)
                let outCropOk := tr.isForward || sinp.outputCrop.isEmpty ||
                  proveBoxSubset mapped sinp.outputCrop
                if !chainOk || !subtreeDiagOk || !outCropOk then none
                else if proveBoxSubset mapped parentOrig then
                  some { af with
                    parentOf := (childSym, parentSym, tr) :: af.parentOf
                    eliminatedEdges := (sf.orig.id, tr.inputIdx) :: af.eliminatedEdges }
                else none
  | _, _, _ => none

/-! ### Section 6: Top-Level Stage 3b Driver (`aliasCopies`) -/

structure CopyEdgeCandidate where
  sf           : SanitizedFunc
  inputIdx     : Nat
  src          : Var
  dst          : Var
  isPadded     : Bool
  isMultiInput : Bool
  maxDepth     : Nat

def collectCopyEdges (fp : FoldedPipeline) : List CopyEdgeCandidate :=
  let ap := fp.base
  ap.sanFuncs.flatMap fun sf =>
    match sf.orig.kind, sf.orig.outputs with
    | .copy _ isPadded, [o] =>
      let numInputs := if isPadded then min 1 sf.inputs.length else sf.inputs.length
      let isMulti := !isPadded && numInputs > 1
      let dstDepth := match ap.findNode? o.buffer with
        | some n => ap.spec.loops.depth n.storeAt
        | none => 0
      (List.range numInputs).filterMap fun i =>
        (sf.inputs[i]?).map fun sinp =>
          let srcDepth := match ap.findNode? sinp.orig.buffer with
            | some n => ap.spec.loops.depth n.storeAt
            | none => 0
          { sf := sf
            inputIdx := i
            src := sinp.orig.buffer
            dst := o.buffer
            isPadded := isPadded
            isMultiInput := isMulti
            maxDepth := max srcDepth dstDepth }
    | _, _ => []

def tryEdge (fp : FoldedPipeline) (af : AliasForest) (e : CopyEdgeCandidate)
    (onlyToExternal : Bool) : AliasForest × Bool :=
  let ap := fp.base
  let sRoot := af.findRoot e.src
  let dRoot := af.findRoot e.dst
  let isExt (v : Var) : Bool :=
    match ap.findNode? v with
    | some n => n.isInput || n.isOutput || n.isConstant
    | none => false
  let sExt := isExt sRoot
  let dExt := isExt dRoot
  if onlyToExternal && !sExt && !dExt then (af, false)
  else
    let tryFwd : Option AliasForest :=
      (buildForwardTransform fp af e.sf e.inputIdx).bind fun tr =>
        tryCommitAlias fp af e.sf e.dst e.src tr
    let tryBwd : Option AliasForest :=
      (buildBackwardTransform fp af e.sf e.inputIdx).bind fun tr =>
        tryCommitAlias fp af e.sf e.src e.dst tr
    let res? : Option AliasForest :=
      if onlyToExternal then
        if sExt then tryFwd.orElse (fun _ => if dExt then tryBwd else none)
        else if dExt then tryBwd
        else none
      else if e.isMultiInput then
        tryBwd
      else
        let preferBwd := (dExt && !sExt) || e.isPadded
        if preferBwd then tryBwd.orElse (fun _ => tryFwd)
        else tryFwd.orElse (fun _ => tryBwd)
    match res? with
    | some af' => (af', true)
    | none => (af, false)

def runEdgesPass (fp : FoldedPipeline) (edges : List CopyEdgeCandidate)
    (onlyToExternal : Bool) (af : AliasForest) : AliasForest × Bool :=
  edges.foldl (fun (cur, chg) e =>
    let (cur', ok) := tryEdge fp cur e onlyToExternal
    (cur', chg || ok)) (af, false)

def runEdgesFixpoint (fp : FoldedPipeline) (edges : List CopyEdgeCandidate)
    (onlyToExternal : Bool) : Nat → AliasForest → AliasForest
  | 0, af => af
  | fuel + 1, af =>
    let (af', changed) := runEdgesPass fp edges onlyToExternal af
    if changed then runEdgesFixpoint fp edges onlyToExternal fuel af' else af'

/-- Assign fresh `.shared` symbols for every `wasGrown` buffer and fresh intermediate view
    symbols for every `.sliceView` / `.transposeView` child that crops. -/
def assignAliasFreshSyms (af : AliasForest) (startId : Nat) : AliasForest × Nat :=
  let (shSyms, nxt1) := af.wasGrown.foldl (fun (acc, nxt) v =>
    (acc ++ [(v, ⟨nxt⟩)], nxt + 1)) ([], startId)
  let (vtSyms, nxt2) := af.parentOf.foldl (fun (acc, nxt) (child, _, tr) =>
    match tr.emitKind with
    | .sliceView _ => (acc ++ [(child, ⟨nxt⟩)], nxt + 1)
    | .transposeView _ false => (acc ++ [(child, ⟨nxt⟩)], nxt + 1)
    | _ => (acc, nxt)) ([], nxt1)
  ({ af with sharedSyms := shSyms, viewTmpSyms := vtSyms }, nxt2)

/-- Top-level Stage 3b entry point (`alias_copies_dag`). -/
def aliasCopies (fp : FoldedPipeline) : Except BuildError AliasedPipeline :=
  if fp.base.spec.options.noAliasBuffers then
    .ok { folded := fp, forest := AliasForest.empty, nextVarId := fp.nextVarId }
  else
    let edges := collectCopyEdges fp
    let maxDepth := edges.foldl (fun acc e => max acc e.maxDepth) 0
    let depths := (List.range (maxDepth + 1)).reverse
    let fuel := edges.length + 1
    let af0 := depths.foldl (fun af depth =>
      let dUnpad := edges.filter (fun e => e.maxDepth == depth && !e.isPadded)
      let dPad := edges.filter (fun e => e.maxDepth == depth && e.isPadded)
      let af1 := runEdgesFixpoint fp dUnpad true fuel af
      let af2 := runEdgesFixpoint fp dUnpad false fuel af1
      (runEdgesPass fp dPad false af2).1) AliasForest.empty
    let (afFin, nxtFin) := assignAliasFreshSyms af0 fp.nextVarId
    .ok { folded := fp, forest := afFin, nextVarId := nxtFin }

end Slinky.Builder
