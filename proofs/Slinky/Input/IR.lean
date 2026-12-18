/-
Functional Input IR: symbolic buffers, computation funcs, and detached `loop_nest` schedules.
1-to-1 C++ AST parity with `slinky/builder/pipeline.h` (targeting the modern `loop_nest` API;
the deprecated per-`func` scheduling directives `loops`/`compute_at`/`store_at` are omitted).
-/

module

public import Slinky.Core.Var
public import Slinky.Core.Arithmetic
public import Slinky.Core.Interval
public import Slinky.Core.Buffer
public import Slinky.Core.Expr

@[expose] public section

namespace Slinky

/-- Symbolic buffer node in the Input IR DAG (`slinky::buffer_expr`). -/
structure BufferExpr where
  sym      : Var
  elemSize : Expr
  dims     : List DimExpr
  constant : Option ConstBuffer := none
  storage  : MemoryType := .automatic
  deriving Repr, Inhabited

namespace BufferExpr

def rank (b : BufferExpr) : Nat := b.dims.length

def bounds (b : BufferExpr) : BoxExpr := b.dims.map (·.bounds)

/-- Mirrors `buffer_expr::make(sym, rank, elem_size)`. -/
def make (sym : Var) (rank : Nat) (elemSize : Expr) : BufferExpr :=
  { sym := sym
    elemSize := elemSize
    dims := (List.range rank).map (DimExpr.ofBuffer sym) }

/-- Mirrors `buffer_expr::make_constant(sym, cb)`. -/
def makeConstant (sym : Var) (cb : ConstBuffer) : BufferExpr :=
  let dims := cb.dims.map fun d =>
    { bounds := IntervalExpr.bounds (.const d.min) (.const d.max)
      stride := some (.const d.stride)
      foldFactor := some (.const d.foldFactor) }
  { sym := sym
    elemSize := .const cb.elemSize
    dims := dims
    constant := some cb }

/-- Mirrors `buffer_expr::make_scalar(sym, value)`. -/
def makeScalar (sym : Var) (elemSize : Int) (v : Val) : BufferExpr :=
  makeConstant sym (ConstBuffer.scalar elemSize v)

end BufferExpr

/-- Call attributes (`slinky::call_stmt::attributes` in `slinky/runtime/stmt.h`). -/
structure CallAttrs where
  /-- Bitmask where bit `o * numInputs + i` indicates input `i` may be computed
      in-place with output `o`. -/
  allowInPlace : Nat := 0
  /-- Dimensions `≥ minRank` are assumed shift-invariant so extent-1 dims may be sliced off.
      `none` corresponds to `std::numeric_limits<int>::max()`. -/
  minRank      : Option Nat := none
  /-- Optional diagnostic name (`"memcpy"` has special aliasing semantics in Slinky). -/
  name         : String := ""
  deriving DecidableEq, Repr, Inhabited

namespace CallAttrs

def allowsInPlace (attrs : CallAttrs) (outIdx inIdx numInputs : Nat) : Bool :=
  ((attrs.allowInPlace >>> (outIdx * numInputs + inIdx)) &&& 1) == 1

end CallAttrs

/-- An input edge to a `Func` (`slinky::func::input`). -/
structure FuncInput where
  buffer      : Var
  /-- Required input box as a function of the output dimension variables. -/
  bounds      : BoxExpr
  /-- Optional crop applied to input while consuming (used by copies). -/
  inputCrop   : BoxExpr := []
  /-- Optional crop applied to output while consuming (used by copies). -/
  outputCrop  : BoxExpr := []
  /-- Optional slices applied to output while consuming (used by copies/stack). -/
  outputSlice : List (Option Expr) := []
  deriving Repr, Inhabited

/-- An output edge produced by a `Func` (`slinky::func::output`). -/
structure FuncOutput where
  buffer : Var
  dims   : List Var
  deriving DecidableEq, Repr, Inhabited

/-- Distinguishes opaque callable `func`s from copy `func`s (`make_copy`, `make_concat`,
    `make_stack`, padded copies). -/
inductive FuncKind where
  | call (opId : OpId) (scalars : List Expr := []) (attrs : CallAttrs := {})
  | copy (copyOpId : Option CopyOpId := none) (isPadded : Bool := false)
  deriving Repr

/-- A purely functional computation node in the Input IR DAG (`slinky::func`). -/
structure Func where
  id      : FuncId
  kind    : FuncKind
  inputs  : List FuncInput
  outputs : List FuncOutput
  deriving Repr

namespace Func

def isCopy (f : Func) : Bool :=
  match f.kind with
  | .copy _ _ => true
  | .call _ _ _ => false

def isPaddedCopy (f : Func) : Bool :=
  match f.kind with
  | .copy _ true => true
  | _ => false

/-- Mirrors `func::make_copy(src, dst, impl)`. -/
def makeCopy (id : FuncId) (src : FuncInput) (dst : FuncOutput)
    (copyOpId : Option CopyOpId := none) : Func :=
  { id := id, kind := .copy copyOpId false, inputs := [src], outputs := [dst] }

/-- Mirrors `func::make_copy(src, dst, pad, impl)`. -/
def makePaddedCopy (id : FuncId) (src : FuncInput) (dst : FuncOutput) (pad : FuncInput)
    (copyOpId : Option CopyOpId := none) : Func :=
  { id := id, kind := .copy copyOpId true, inputs := [src, pad], outputs := [dst] }

/-- Mirrors `func::make_copy(srcs, dst, impl)` (multi-input unpadded copy). -/
def makeMultiCopy (id : FuncId) (srcs : List FuncInput) (dst : FuncOutput)
    (copyOpId : Option CopyOpId := none) : Func :=
  { id := id, kind := .copy copyOpId false, inputs := srcs, outputs := [dst] }

/-- Mirrors `func::make_concat` in `slinky/builder/pipeline.cc` lines 274–305. -/
def makeConcat (id : FuncId) (srcs : List Var) (dst : FuncOutput)
    (dim : Nat) (splitBounds : List Expr) (copyOpId : Option CopyOpId := none) : Func :=
  let rank := dst.dims.length
  let inputs := (srcs.zipIdx).map fun (srcSym, i) =>
    let lo := splitBounds.getD i (.const 0)
    let hi := splitBounds.getD (i + 1) (.const 0)
    let baseBounds : BoxExpr := (List.range rank).map fun d =>
      let v := Expr.var (dst.dims.getD d ⟨0⟩)
      if d == dim then IntervalExpr.point (.sub v lo)
      else IntervalExpr.point v
    let inCrop : BoxExpr :=
      (List.replicate dim IntervalExpr.all) ++ [IntervalExpr.range (.const 0) (.sub hi lo)]
    let outCrop : BoxExpr :=
      (List.replicate dim IntervalExpr.all) ++ [IntervalExpr.range lo hi]
    { buffer := srcSym
      bounds := baseBounds
      inputCrop := inCrop
      outputCrop := outCrop
      outputSlice := [] : FuncInput }
  makeMultiCopy id inputs dst copyOpId

/-- Mirrors `func::make_stack` in `slinky/builder/pipeline.cc` lines 307–337. -/
def makeStack (id : FuncId) (srcs : List (Var × Nat)) (dst : FuncOutput)
    (dim : Nat) (copyOpId : Option CopyOpId := none) : Func :=
  let rank := dst.dims.length
  let d := if rank == 0 then 0 else min (rank - 1) dim
  let inputs := (srcs.zipIdx).map fun ((srcSym, srcRank), i) =>
    let fullBounds : BoxExpr := dst.dims.map fun v => IntervalExpr.point (.var v)
    let slicedBounds := (fullBounds.eraseIdx d).take srcRank
    let outSlice : List (Option Expr) :=
      (List.replicate d none) ++ [some (.const (i : Int))]
    { buffer := srcSym
      bounds := slicedBounds
      inputCrop := []
      outputCrop := []
      outputSlice := outSlice : FuncInput }
  let dstSliced : FuncOutput := { dst with dims := dst.dims.eraseIdx d }
  makeMultiCopy id inputs dstSliced copyOpId

end Func

/-- Handle referencing a scope in `LoopNest` (`slinky::loop_ref`).
    `0` is `root()`, and `1 .. loops.length` index real loop nodes. -/
abbrev LoopRef := Nat

/-- Pairs a produced buffer with one of its symbolic output dimension variables
    (`slinky::loop_nest::output_dim`). -/
structure OutputDim where
  buf : Var
  dim : Var
  deriving DecidableEq, Repr, Inhabited

/-- A single loop node in a `LoopNest` (`slinky::loop_nest::loop`). -/
structure LoopNode where
  parent     : LoopRef := 0
  dims       : List OutputDim
  step       : Expr := .const 1
  maxWorkers : Expr := .const 1
  deriving Repr, Inhabited

/-- Detached hierarchical loop schedule (`slinky::loop_nest` in `pipeline.h`).
    `0` is the root sentinel; `loops[i]` has `LoopRef = i + 1`. -/
structure LoopNest where
  loops      : List LoopNode := []
  placements : List (Var × LoopRef) := []
  stores     : List (Var × LoopRef) := []
  deriving Repr, Inhabited

namespace LoopNest

def root : LoopRef := 0

def isRoot (r : LoopRef) : Bool := r == 0

def size (nest : LoopNest) : Nat := nest.loops.length + 1

def get? (nest : LoopNest) (r : LoopRef) : Option LoopNode :=
  if r == 0 then none else nest.loops[r - 1]?

def parentOf (nest : LoopNest) (r : LoopRef) : LoopRef :=
  match nest.get? r with
  | some node => node.parent
  | none => 0

def addLoop (nest : LoopNest) (parent : LoopRef) (dims : List OutputDim)
    (step : Expr := .const 1) (maxWorkers : Expr := .const 1) : LoopRef × LoopNest :=
  let idx := nest.size
  (idx, { nest with loops := nest.loops ++ [⟨parent, dims, step, maxWorkers⟩] })

def place (nest : LoopNest) (buf : Var) (atLoop : LoopRef) : LoopNest :=
  { nest with placements := (buf, atLoop) :: nest.placements.filter (fun (v, _) => v != buf) }

def store (nest : LoopNest) (buf : Var) (atLoop : LoopRef) : LoopNest :=
  { nest with stores := (buf, atLoop) :: nest.stores.filter (fun (v, _) => v != buf) }

def placedAt (nest : LoopNest) (buf : Var) : Option LoopRef :=
  (nest.placements.find? (fun (v, _) => v == buf)).map Prod.snd

def storedAt (nest : LoopNest) (buf : Var) : Option LoopRef :=
  (nest.stores.find? (fun (v, _) => v == buf)).map Prod.snd

/-- Walk up at most `fuel` steps to check whether `anc` is an ancestor of `desc`. -/
def isAncestorFuel (nest : LoopNest) : Nat → LoopRef → LoopRef → Bool
  | 0, anc, desc => anc == desc
  | fuel + 1, anc, desc =>
    if anc == desc then true
    else if desc == 0 then false
    else isAncestorFuel nest fuel anc (nest.parentOf desc)

def isAncestor (nest : LoopNest) (anc desc : LoopRef) : Bool :=
  nest.isAncestorFuel nest.size anc desc

def depthFuel (nest : LoopNest) : Nat → LoopRef → Nat
  | 0, _ => 0
  | fuel + 1, r =>
    if r == 0 then 0 else 1 + nest.depthFuel fuel (nest.parentOf r)

def depth (nest : LoopNest) (r : LoopRef) : Nat :=
  nest.depthFuel nest.size r

def climb (nest : LoopNest) : Nat → LoopRef → LoopRef
  | 0, r => r
  | n + 1, r => nest.climb n (nest.parentOf r)

def lcaFuel (nest : LoopNest) : Nat → LoopRef → LoopRef → LoopRef
  | 0, _, _ => 0
  | fuel + 1, a, b =>
    if a == b then a
    else nest.lcaFuel fuel (nest.parentOf a) (nest.parentOf b)

def lca (nest : LoopNest) (a b : LoopRef) : LoopRef :=
  let da := nest.depth a
  let db := nest.depth b
  let a' := if da > db then nest.climb (da - db) a else a
  let b' := if db > da then nest.climb (db - da) b else b
  nest.lcaFuel nest.size a' b'

end LoopNest

/-- Pipeline lowering options (`slinky::build_options`). -/
structure BuildOptions where
  noChecks       : Bool := false
  noAliasBuffers : Bool := false
  trace          : Bool := false
  deriving DecidableEq, Repr, Inhabited

/-- Complete functional Input IR passed to `build_pipeline`, consisting of the functional
    buffer/func DAG together with its detached `LoopNest` schedule. -/
structure PipelineSpec where
  args    : List Var := []
  inputs  : List Var
  outputs : List Var
  buffers : List BufferExpr
  funcs   : List Func
  lets    : List (Var × Expr) := []
  loops   : LoopNest := {}
  options : BuildOptions := {}
  deriving Repr

namespace PipelineSpec

def findBuffer? (spec : PipelineSpec) (sym : Var) : Option BufferExpr :=
  spec.buffers.find? (fun b => b.sym == sym)

def findFunc? (spec : PipelineSpec) (fid : FuncId) : Option Func :=
  spec.funcs.find? (fun f => f.id == fid)

def findProducer? (spec : PipelineSpec) (sym : Var) : Option Func :=
  spec.funcs.find? (fun f => f.outputs.any (fun o => o.buffer == sym))

def isExternalInput (spec : PipelineSpec) (sym : Var) : Bool :=
  sym ∈ spec.inputs

def isExternalOutput (spec : PipelineSpec) (sym : Var) : Bool :=
  sym ∈ spec.outputs

def hasExternalOutput (spec : PipelineSpec) (f : Func) : Bool :=
  f.outputs.any (fun o => spec.isExternalOutput o.buffer)

end PipelineSpec

end Slinky
