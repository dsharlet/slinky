/-
Logical coordinate-space buffer descriptors, constant buffers, and view transformations.
Mirrors `slinky::dim`, `slinky::raw_buffer`, `slinky::memory_type`, and the buffer
operations in `slinky/runtime/buffer.h` and `slinky/runtime/evaluate.cc`.
-/

module

public import Slinky.Core.Var
public import Slinky.Core.Arithmetic
public import Slinky.Core.Interval

@[expose] public section

namespace Slinky

/-- Allocation storage location hint (`slinky::memory_type`). -/
inductive MemoryType where
  | automatic
  | stack
  | heap
  deriving DecidableEq, Repr, Inhabited

/-- Concrete evaluated buffer dimension metadata (`slinky::dim`).
    - `stride = 0` indicates a broadcast dimension (contains all coordinates).
    - `foldFactor ≤ 0` indicates an unfolded dimension (`unfolded = -1`).
    - `foldFactor > 0` indicates a ring-buffered folded dimension modulo `foldFactor`. -/
structure DimVal where
  min        : Int := 0
  max        : Int := -1
  stride     : Int := 0
  foldFactor : Int := -1
  deriving DecidableEq, Repr, Inhabited

namespace DimVal

def unfolded : Int := -1

/-- Canonical trailing broadcast dimension (`slinky::dim::broadcast_`). -/
def broadcast : DimVal := ⟨0, 0, 0, 0⟩

def bounds (d : DimVal) : Interval := ⟨d.min, d.max⟩

def extent (d : DimVal) : Int :=
  if d.max ≥ d.min then d.max - d.min + 1 else 0

def isEmpty (d : DimVal) : Bool :=
  d.max < d.min

/-- Exact match to `slinky::dim::is_broadcast()`. -/
def isBroadcast (d : DimVal) : Bool :=
  d.min == 0 && d.max == 0 && d.stride == 0

/-- Exact match to `slinky::dim::contains(x)`: broadcast dims contain every integer. -/
def contains (d : DimVal) (x : Int) : Bool :=
  d.stride == 0 || (d.min ≤ x && x ≤ d.max)

def Contains (d : DimVal) (x : Int) : Prop :=
  d.stride = 0 ∨ (d.min ≤ x ∧ x ≤ d.max)

/-- Exact match to `alloc_extent` in `slinky/runtime/buffer.cc`. -/
def allocExtent (d : DimVal) : Int :=
  if d.foldFactor > 0 then d.foldFactor else d.extent

/-- Exact match to `slinky::dim::is_folded(lo, hi)`. -/
def isFoldedBetween (d : DimVal) (lo hi : Int) : Bool :=
  if d.stride == 0 || d.foldFactor ≤ 0 then false
  else slinkyDiv lo d.foldFactor != slinkyDiv hi d.foldFactor

def isFolded (d : DimVal) : Bool :=
  d.isFoldedBetween d.min d.max

/-- Logical storage slot coordinate for a single dimension, matching `dim::flat_offset_bytes`:
    - broadcast (`stride = 0`): slot `0`
    - folded (`foldFactor > 0`): `slinkyMod x d.foldFactor`
    - unfolded (`foldFactor ≤ 0`): logical coordinate `x` -/
def slotCoord (d : DimVal) (x : Int) : Int :=
  if d.stride == 0 then 0
  else if d.foldFactor > 0 then slinkyMod x d.foldFactor
  else x

theorem contains_iff (d : DimVal) (x : Int) :
    d.contains x = true ↔ d.Contains x := by
  simp [contains, Contains, Bool.or_eq_true, Bool.and_eq_true, decide_eq_true_eq]

theorem broadcast_contains (x : Int) : DimVal.broadcast.Contains x := by
  left; rfl

end DimVal

/-- Fold a logical allocation coordinate according to the allocation's dimensions. -/
def foldCoord (allocDims : List DimVal) (c : Coord) : Coord :=
  (allocDims.zipIdx).map fun (d, i) => d.slotCoord (c.getD i 0)

/-- Drop trailing broadcast dimensions, matching `allocate`, `make_buffer`, and `transpose`
    in `slinky/runtime/evaluate.cc`. -/
def dropTrailingBroadcasts (dims : List DimVal) : List DimVal :=
  (dims.reverse.dropWhile DimVal.isBroadcast).reverse

/-- Affine expression mapping a view coordinate `c : Coord` to one backing allocation axis:
    `offset + ∑ (d, scale) ∈ terms, scale * c[d]`. -/
structure AxisExpr where
  offset : Int
  terms  : List (Nat × Int)
  deriving DecidableEq, Repr, Inhabited

namespace AxisExpr

def const (k : Int) : AxisExpr := ⟨k, []⟩

def var (d : Nat) : AxisExpr := ⟨0, [(d, 1)]⟩

def eval (e : AxisExpr) (c : Coord) : Int :=
  e.offset + e.terms.foldl (fun acc (d, s) => acc + s * c.getD d 0) 0

/-- Substitute view dimension `d` with constant `atVal`, shifting dimensions `> d` down by 1. -/
def sliceDim (e : AxisExpr) (d : Nat) (atVal : Int) : AxisExpr :=
  e.terms.foldl (fun acc (k, s) =>
    if k == d then { acc with offset := acc.offset + s * atVal }
    else if k > d then { acc with terms := acc.terms ++ [(k - 1, s)] }
    else { acc with terms := acc.terms ++ [(k, s)] }
  ) ⟨e.offset, []⟩

/-- Re-index view coordinates across a `transpose` selecting old dimensions `perm`.
    If old dim `k` is selected at new dim(s) `i` (i.e., `perm[i] = some k`), substitute
    `c_old[k]` with the sum of `c_new[i]`; if `k` is dropped, substitute `defaultCoord k`. -/
def composeTranspose (e : AxisExpr) (perm : List (Option Nat))
    (defaultCoord : Nat → Int) : AxisExpr :=
  e.terms.foldl (fun acc (k, s) =>
    let matchingNew := (perm.zipIdx).filterMap fun (p, newIdx) =>
      if p == some k then some (newIdx, s) else none
    if matchingNew.isEmpty then
      { acc with offset := acc.offset + s * defaultCoord k }
    else
      { acc with terms := acc.terms ++ matchingNew }
  ) ⟨e.offset, []⟩

/-- Shift an affine coordinate expression by a constant offset. -/
def shift (e : AxisExpr) (delta : Int) : AxisExpr :=
  { e with offset := e.offset + delta }

@[simp]
theorem eval_const (k : Int) (c : Coord) : (AxisExpr.const k).eval c = k := by
  simp [const, eval]

@[simp]
theorem eval_var (d : Nat) (c : Coord) : (AxisExpr.var d).eval c = c.getD d 0 := by
  simp [var, eval]

end AxisExpr

/-- Coordinate view transform: one `AxisExpr` per backing allocation axis. -/
abbrev CoordMap := List AxisExpr

namespace CoordMap

def identity (rank : Nat) : CoordMap :=
  (List.range rank).map AxisExpr.var

def eval (cm : CoordMap) (c : Coord) : Coord :=
  cm.map (·.eval c)

def sliceDim (cm : CoordMap) (d : Nat) (atVal : Int) : CoordMap :=
  cm.map (·.sliceDim d atVal)

def composeTranspose (cm : CoordMap) (perm : List (Option Nat))
    (defaultCoord : Nat → Int) : CoordMap :=
  cm.map (·.composeTranspose perm defaultCoord)

end CoordMap

/-- Constant buffer value (`slinky::constant_buffer` / `const_raw_buffer_ptr`).
    Stores finite entries (or a scalar/broadcast value when `dims = []` or `stride = 0`). -/
structure ConstBuffer where
  elemSize   : Int
  dims       : List DimVal
  entries    : List (Coord × Val)
  defaultVal : Option Val := none
  deriving DecidableEq, Repr, Inhabited

namespace ConstBuffer

def rank (cb : ConstBuffer) : Nat := cb.dims.length

def dim (cb : ConstBuffer) (d : Nat) : DimVal :=
  cb.dims.getD d DimVal.broadcast

def scalar (elemSize : Int) (v : Val) : ConstBuffer :=
  { elemSize := elemSize, dims := [], entries := [([], v)], defaultVal := some v }

def read (cb : ConstBuffer) (c : Coord) : Option Val :=
  let key := foldCoord cb.dims c
  match cb.entries.find? (fun (k, _) => k == key) with
  | some (_, v) => some v
  | none => cb.defaultVal

end ConstBuffer

/-- Backing storage of a `BufferVal`.
    - `none`: null base pointer (empty crop, out-of-bounds slice, or metadata-only `make_buffer`).
    - `alloc id`: mutable heap allocation `id`.
    - `const cb`: immutable constant buffer `cb`. -/
inductive BufBacking where
  | none
  | alloc (id : AllocId)
  | const (cb : ConstBuffer)
  deriving DecidableEq, Repr, Inhabited

namespace BufBacking

def isNone : BufBacking → Bool
  | .none => true
  | _ => false

def allocId? : BufBacking → Option AllocId
  | .alloc id => some id
  | _ => Option.none

end BufBacking

/-- Concrete address of a single element or semaphore cell returned by `buffer_at`. -/
structure BufPtr where
  backing : BufBacking
  coord   : Coord
  deriving DecidableEq, Repr, Inhabited

/-- Runtime buffer descriptor (`slinky::raw_buffer`) in the logical coordinate-space model.
    - `backing = .none` represents a null base pointer.
    - `dims` has length `rank`; dimensions `d ≥ rank` are implicitly `DimVal.broadcast`.
    - `coordMap` maps logical view coordinates to backing storage logical coordinates. -/
structure BufferVal where
  backing  : BufBacking
  elemSize : Int
  dims     : List DimVal
  coordMap : CoordMap
  deriving DecidableEq, Repr, Inhabited

namespace BufferVal

def rank (b : BufferVal) : Nat := b.dims.length

def dim (b : BufferVal) (d : Nat) : DimVal :=
  b.dims.getD d DimVal.broadcast

def domain (b : BufferVal) : Box :=
  b.dims.map DimVal.bounds

def isNull (b : BufferVal) : Bool :=
  b.backing.isNone

def allocId? (b : BufferVal) : Option AllocId :=
  b.backing.allocId?

def isEmpty (b : BufferVal) : Bool :=
  b.dims.any DimVal.isEmpty

def elemCount (b : BufferVal) : Int :=
  b.dims.foldl (fun acc d => acc * d.extent) 1

def sizeBytes (b : BufferVal) : Int :=
  if b.dims.any (fun d => d.allocExtent == 0) then 0
  else b.dims.foldl (fun acc d => acc * (if d.stride == 0 then 1 else d.allocExtent)) b.elemSize

def containsCoord (b : BufferVal) (c : Coord) : Bool :=
  (b.dims.zipIdx).all fun (d, i) => d.contains (c.getD i 0)

def ContainsCoord (b : BufferVal) (c : Coord) : Prop :=
  ∀ (i : Nat) (d : DimVal), b.dims[i]? = some d → d.Contains (c.getD i 0)

/-- Construct a read-only `BufferVal` directly from a `ConstBuffer`. -/
def ofConst (cb : ConstBuffer) : BufferVal :=
  { backing := .const cb
    elemSize := cb.elemSize
    dims := cb.dims
    coordMap := CoordMap.identity cb.dims.length }

/-- Map a view coordinate to the backing allocation's logical coordinate. -/
def toAllocCoord (b : BufferVal) (c : Coord) : Coord :=
  b.coordMap.eval c

/-- Compute element pointer (`buffer_at(buf, coords...)`), returning `none` if null or out of bounds.
    Omitted coordinate slots (`none`) contribute offset 0 (i.e., `min` for unfolded dims, `0` for
    folded/broadcast dims), matching `eval_buffer_at` in `slinky/runtime/evaluate.cc`. -/
def bufferAt (b : BufferVal) (coords : List (Option Int)) : Option BufPtr :=
  if b.backing.isNone then none
  else
    let check (i : Nat) (at? : Option Int) : Bool :=
      match at? with
      | some v => (b.dim i).contains v
      | none => true
    let inBounds := (coords.zipIdx).all fun (at?, i) => check i at?
    if !inBounds then none
    else
      let fullCoord : Coord := (List.range b.rank).map fun i =>
        match coords.getD i none with
        | some v => v
        | none =>
          let di := b.dim i
          if di.stride == 0 || di.foldFactor > 0 then 0 else di.min
      some ⟨b.backing, b.toAllocCoord fullCoord⟩

/-- Clone buffer descriptor, sharing backing allocation and coordinate map (`clone_buffer`). -/
def clone (b : BufferVal) : BufferVal := b

/-- Crop a single dimension `d` to `[lo, hi]`, clamping to existing bounds (`raw_buffer::crop`).
    Sets `backing := .none` if the resulting interval is empty. No-op for `d ≥ rank`. -/
def cropDim (b : BufferVal) (d : Nat) (lo hi : Int) : BufferVal :=
  if h : d < b.dims.length then
    let old := b.dims[d]
    let newMin := max lo old.min
    let newMax := min hi old.max
    let newDim := { old with min := newMin, max := newMax }
    let newBacking := if newMax < newMin then .none else b.backing
    { b with backing := newBacking, dims := b.dims.set d newDim }
  else
    b

/-- Crop multiple dimensions according to optional interval bounds (`crop_buffer`). -/
def cropBuffer (b : BufferVal) (bounds : List (Option Int × Option Int)) : BufferVal :=
  (bounds.zipIdx).foldl (fun cur ((lo?, hi?), d) =>
    if lo?.isSome || hi?.isSome then
      let old := cur.dim d
      cur.cropDim d (lo?.getD old.min) (hi?.getD old.max)
    else
      cur
  ) b

/-- Slice a single dimension `d` at coordinate `atVal` (`raw_buffer::slice(d, at)`).
    No-op for `d ≥ rank`; sets `backing := .none` if `atVal` is out of bounds. -/
def sliceDim (b : BufferVal) (d : Nat) (atVal : Int) : BufferVal :=
  if h : d < b.dims.length then
    let dimD := b.dims[d]
    let newBacking := if dimD.contains atVal then b.backing else .none
    let newDims := b.dims.eraseIdx d
    let newMap := b.coordMap.sliceDim d atVal
    { b with backing := newBacking, dims := newDims, coordMap := newMap }
  else
    b

/-- Slice multiple dimensions simultaneously (`slice_buffer`).
    Processes sliced dimensions from highest index to lowest so earlier indices stay aligned. -/
def sliceBuffer (b : BufferVal) (atCoords : List (Option Int)) : BufferVal :=
  let indexed := (atCoords.zipIdx).reverse
  indexed.foldl (fun cur (at?, d) =>
    match at? with
    | some v => cur.sliceDim d v
    | none => cur
  ) b

/-- Permute / select dimensions via `perm` (`transpose`), where `none` stands for
    `transpose::new_dim` (inserting a broadcast dimension). Drops trailing broadcasts
    to match `evaluate.cc`. -/
def transpose (b : BufferVal) (perm : List (Option Nat)) : BufferVal :=
  let rawDims := perm.map fun p =>
    match p with
    | some idx => b.dim idx
    | none => DimVal.broadcast
  let finalDims := dropTrailingBroadcasts rawDims
  let effPerm := perm.take finalDims.length
  let defaultCoord (k : Nat) : Int :=
    let dk := b.dim k
    if dk.stride == 0 || dk.foldFactor > 0 then 0 else dk.min
  { b with
    dims := finalDims
    coordMap := b.coordMap.composeTranspose effPerm defaultCoord }

/-- Well-formedness check matching `validate_buffer` (non-negative elem_size and valid dims). -/
def validate (b : BufferVal) : Bool :=
  b.elemSize ≥ 0 && b.dims.all (fun d => d.allocExtent ≥ 0)

theorem cropDim_rank (b : BufferVal) (d : Nat) (lo hi : Int) :
    (b.cropDim d lo hi).rank = b.rank := by
  unfold cropDim rank
  split <;> simp

theorem cropDim_coordMap (b : BufferVal) (d : Nat) (lo hi : Int) :
    (b.cropDim d lo hi).coordMap = b.coordMap := by
  unfold cropDim
  split <;> rfl

theorem cropDim_bounds_eq {b : BufferVal} {d : Nat} (hd : d < b.dims.length) (lo hi : Int) :
    (b.cropDim d lo hi).dim d =
      { b.dims[d] with min := max lo b.dims[d].min, max := min hi b.dims[d].max } := by
  unfold cropDim dim
  simp [hd]

theorem cropDim_twice_bounds {b : BufferVal} {d : Nat} (hd : d < b.dims.length)
    (lo₁ hi₁ lo₂ hi₂ : Int) :
    ((b.cropDim d lo₁ hi₁).cropDim d lo₂ hi₂).dim d =
      (b.cropDim d (max lo₁ lo₂) (min hi₁ hi₂)).dim d := by
  have hlen : (b.cropDim d lo₁ hi₁).dims.length = b.dims.length := cropDim_rank b d lo₁ hi₁
  have hd' : d < (b.cropDim d lo₁ hi₁).dims.length := hlen ▸ hd
  rw [cropDim_bounds_eq hd' lo₂ hi₂, cropDim_bounds_eq hd (max lo₁ lo₂) (min hi₁ hi₂)]
  have h1 : (b.cropDim d lo₁ hi₁).dims[d] =
      { b.dims[d] with min := max lo₁ b.dims[d].min, max := min hi₁ b.dims[d].max } := by
    simpa [dim, hd'] using cropDim_bounds_eq hd lo₁ hi₁
  rw [h1]
  simp only [DimVal.mk.injEq, and_true]
  constructor <;> omega

end BufferVal

end Slinky
