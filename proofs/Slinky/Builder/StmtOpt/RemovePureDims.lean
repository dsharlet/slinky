/-
Verified pure unit-dimension removal pass (`removePureDims`).

Mirrors C++ `pure_dims_remover` (`slinky/builder/optimizations.cc`): tracks buffer dimensions
provably cropped or allocated to a point interval (`[e, e]` with pure `e`) and wraps each
`.callStmt` whose `attrs.minRank = some mr` in `.sliceDim o o d (.bufField o (.min d))` for
every provably unit output dimension `d ≥ mr` (in descending dimension order so slicing higher
dimensions does not shift lower dimension indices).

Proves structural preservation (`removePureDims_hasNoClosures`, `removePureDims_allCallsInSpec`)
here below `Emit.lean`; semantic soundness (`RemovePureDimsConc.lean`) and completeness
(`RemovePureDimsProof.lean`) live above `Emit.lean` so they reuse `ViewLemmas.Basic` and
`InPlace.Refines`.
-/

module

public import Slinky.Builder.StmtOpt.FuseSiblings

@[expose] public section

namespace Slinky.Builder

/-! ### Section 1: Static Unit-Dimension Environment (`UnitDimsEnv`) -/

/-- Maps each buffer variable in scope to dimension indices known to be unit-extent (or null). -/
abbrev UnitDimsEnv := Var → List Nat

def UnitDimsEnv.empty : UnitDimsEnv := fun _ => []

def UnitDimsEnv.clear (uenv : UnitDimsEnv) (v : Var) : UnitDimsEnv :=
  fun w => if w == v then [] else uenv w

def UnitDimsEnv.set (uenv : UnitDimsEnv) (v : Var) (ds : List Nat) : UnitDimsEnv :=
  fun w => if w == v then ds else uenv w

def UnitDimsEnv.clearList (uenv : UnitDimsEnv) (vs : List Var) : UnitDimsEnv :=
  vs.foldl UnitDimsEnv.clear uenv

def UnitDimsEnv.clearOpt (uenv : UnitDimsEnv) : Option Var → UnitDimsEnv
  | none => uenv
  | some v => uenv.clear v

/-- Tracks buffer variables whose dimensions are all provably non-broadcast (`stride ≠ 0`). -/
abbrev NonBroadcastEnv := Var → Bool

def NonBroadcastEnv.empty : NonBroadcastEnv := fun _ => false

def NonBroadcastEnv.ofVars (vs : List Var) : NonBroadcastEnv := fun w => w ∈ vs

def NonBroadcastEnv.set (nb : NonBroadcastEnv) (v : Var) (flag : Bool) : NonBroadcastEnv :=
  fun w => if w == v then flag else nb w

def NonBroadcastEnv.clear (nb : NonBroadcastEnv) (v : Var) : NonBroadcastEnv :=
  nb.set v false

def NonBroadcastEnv.clearList (nb : NonBroadcastEnv) (vs : List Var) : NonBroadcastEnv :=
  vs.foldl NonBroadcastEnv.clear nb

def NonBroadcastEnv.clearOpt (nb : NonBroadcastEnv) : Option Var → NonBroadcastEnv
  | none => nb
  | some v => nb.clear v

/-- Decidable check that `iv` is a syntactic point interval `[e, e]` with pure expression `e`. -/
def intervalIsPoint (iv : IntervalExpr) : Bool :=
  match iv.min, iv.max with
  | some lo, some hi => exprEq lo hi && isPureExpr lo
  | _, _ => false

/-- Decidable check that a `DimExpr` evaluates to a non-broadcast dimension (`stride ≠ 0`). -/
def dimHasNonZeroStride (d : DimExpr) : Bool :=
  match d.stride with
  | none => true
  | some (.const k) => k != 0
  | some _ => false

/-- Indices of `DimExpr`s whose bounds are provably point intervals with non-zero stride. -/
def pointDimIndices (dims : List DimExpr) : List Nat :=
  (dims.zipIdx).filterMap fun (d, i) =>
    if intervalIsPoint d.bounds && dimHasNonZeroStride d then some i else none

/-- Indices of `BoxExpr` intervals that are provably point intervals. -/
def pointBoxIndices (bounds : BoxExpr) : List Nat :=
  (bounds.zipIdx).filterMap fun (iv, i) => if intervalIsPoint iv then some i else none

/-! ### Section 2: Call-Site Pure-Dimension Wrapping & `removePureDims` Pass -/

/-- Sort and deduplicate candidate unit dimensions `≥ mr` in strictly ascending order,
    so `foldl` wraps higher dimensions outermost (sliced first at runtime). -/
def sliceableDims (uenv : UnitDimsEnv) (mr : Nat) (o : Var) : List Nat :=
  ((uenv o).filter (· ≥ mr)).eraseDups.mergeSort (· ≤ ·)

/-- Wrap `body` with `.sliceDim o o d (.bufField o (.min d))` for each `d ∈ ds`
    (elements later in `ds` are wrapped outermost and execute first). -/
def wrapSliceDims (o : Var) (ds : List Nat) (body : Stmt) : Stmt :=
  ds.foldl (fun acc d => .sliceDim o o d (.bufField o (.min d)) acc) body

/-- Whether output symbol `o` at a call site may safely be sliced in place before calling `opId`:
    `o` is not an input, occurs exactly once in `outSyms`, and is not referenced in `scalarExprs`. -/
def canSliceCallOut (inSyms outSyms : List Var) (scalarExprs : List Expr) (o : Var) : Bool :=
  !(o ∈ inSyms) && (outSyms.count o == 1) && !exprListHasVar o scalarExprs

/-- Collect the `(outSym, ascendingDims)` slices to wrap around a call statement. -/
def callPureSlices (uenv : UnitDimsEnv) (inSyms outSyms : List Var)
    (scalarExprs : List Expr) (attrs : CallAttrs) : List (Var × List Nat) :=
  match attrs.minRank with
  | none => []
  | some mr =>
    outSyms.filterMap fun o =>
      if canSliceCallOut inSyms outSyms scalarExprs o then
        let ds := sliceableDims uenv mr o
        if ds.isEmpty then none else some (o, ds)
      else none

/-- Wrap a call statement with all selected pure-dimension slices. -/
def wrapCallSlices (slices : List (Var × List Nat)) (call : Stmt) : Stmt :=
  slices.foldr (fun (o, ds) acc => wrapSliceDims o ds acc) call

mutual

/-- Post-emission pure unit-dimension removal pass. -/
def removePureDimsAux (uenv : UnitDimsEnv) (nb : NonBroadcastEnv) : Stmt → Stmt
  | .nop => .nop
  | .callStmt opId ins outs sc attrs =>
    wrapCallSlices (callPureSlices uenv ins outs sc attrs) (.callStmt opId ins outs sc attrs)
  | .copyStmt cid src srcX dst dstX pad? => .copyStmt cid src srcX dst dstX pad?
  | .letStmt lets body isCl isCo maxS =>
    if isCl then .letStmt lets body true isCo maxS
    else
      let vs := lets.map Prod.fst
      .letStmt lets (removePureDimsAux (uenv.clearList vs) (nb.clearList vs) body) false isCo maxS
  | .block ss => .block (removePureDimsList uenv nb ss)
  | .loop sym mw bounds step? body =>
    .loop sym mw bounds step? (removePureDimsAux (uenv.clear sym) (nb.clear sym) body)
  | .allocate sym storage es dims body =>
    .allocate sym storage es dims
      (removePureDimsAux (uenv.set sym (pointDimIndices dims)) (nb.set sym (dims.all dimHasNonZeroStride)) body)
  | .makeBuffer sym base? es? dims body =>
    .makeBuffer sym base? es? dims
      (removePureDimsAux (uenv.set sym (pointDimIndices dims)) (nb.set sym (dims.all dimHasNonZeroStride)) body)
  | .cloneBuffer sym src body =>
    .cloneBuffer sym src (removePureDimsAux (uenv.set sym (uenv src)) (nb.set sym (nb src)) body)
  | .cropBuffer sym src bounds body =>
    let ds := if nb src then pointBoxIndices bounds ++ uenv src else uenv src
    .cropBuffer sym src bounds (removePureDimsAux (uenv.set sym ds) (nb.set sym (nb src)) body)
  | .cropDim sym src dim bounds body =>
    let ds := if intervalIsPoint bounds && nb src then dim :: uenv src else uenv src
    .cropDim sym src dim bounds (removePureDimsAux (uenv.set sym ds) (nb.set sym (nb src)) body)
  | .sliceBuffer sym src atCoords body =>
    .sliceBuffer sym src atCoords (removePureDimsAux (uenv.clear sym) (nb.set sym (nb src)) body)
  | .sliceDim sym src dim atCoord body =>
    .sliceDim sym src dim atCoord
      (removePureDimsAux (uenv.set sym ((uenv src).filter (· < dim))) (nb.set sym (nb src)) body)
  | .transpose sym src dims body =>
    .transpose sym src dims (removePureDimsAux (uenv.clear sym) (nb.clear sym) body)
  | .async sym? task body =>
    .async sym? (removePureDimsAux uenv nb task)
      (removePureDimsAux (uenv.clearOpt sym?) (nb.clearOpt sym?) body)
  | .check cond => .check cond

def removePureDimsList (uenv : UnitDimsEnv) (nb : NonBroadcastEnv) : List Stmt → List Stmt
  | [] => []
  | s :: rest => removePureDimsAux uenv nb s :: removePureDimsList uenv nb rest

end

/-- Top-level `removePureDims` entry point, seeded with buffer variables known to have
    non-broadcast dimensions (e.g., `pipe.outputs`). -/
def removePureDims (nonBroadcastVars : List Var := []) (s : Stmt) : Stmt :=
  removePureDimsAux UnitDimsEnv.empty (NonBroadcastEnv.ofVars nonBroadcastVars) s

/-! ### Section 3: Structural Preservation (`hasNoClosures`, `AllCallsInSpec`) -/

theorem wrapSliceDims_hasNoClosures (o : Var) (ds : List Nat) (body : Stmt) :
    stmtHasNoClosures (wrapSliceDims o ds body) = stmtHasNoClosures body := by
  unfold wrapSliceDims
  induction ds generalizing body with
  | nil => rfl
  | cons d rest ih => simpa [List.foldl_cons, stmtHasNoClosures] using ih (.sliceDim o o d (.bufField o (.min d)) body)

theorem wrapCallSlices_hasNoClosures (slices : List (Var × List Nat)) (call : Stmt) :
    stmtHasNoClosures (wrapCallSlices slices call) = stmtHasNoClosures call := by
  unfold wrapCallSlices
  induction slices with
  | nil => rfl
  | cons p rest ih => simp [List.foldr_cons, wrapSliceDims_hasNoClosures, ih]

theorem wrapSliceDims_allCallsInSpec (spec : PipelineSpec) (o : Var) (ds : List Nat) (body : Stmt) :
    AllCallsInSpec spec (wrapSliceDims o ds body) ↔ AllCallsInSpec spec body := by
  unfold wrapSliceDims
  induction ds generalizing body with
  | nil => exact Iff.rfl
  | cons d rest ih => simpa [List.foldl_cons, AllCallsInSpec] using ih (.sliceDim o o d (.bufField o (.min d)) body)

theorem wrapCallSlices_allCallsInSpec (spec : PipelineSpec) (slices : List (Var × List Nat)) (call : Stmt) :
    AllCallsInSpec spec (wrapCallSlices slices call) ↔ AllCallsInSpec spec call := by
  unfold wrapCallSlices
  induction slices with
  | nil => exact Iff.rfl
  | cons p rest ih => simp [List.foldr_cons, wrapSliceDims_allCallsInSpec, ih]

theorem removePureDimsAux_props_all (spec : PipelineSpec) :
    (∀ (s : Stmt) (uenv : UnitDimsEnv) (nb : NonBroadcastEnv),
      (stmtHasNoClosures s = true → stmtHasNoClosures (removePureDimsAux uenv nb s) = true) ∧
      (AllCallsInSpec spec (removePureDimsAux uenv nb s) ↔ AllCallsInSpec spec s)) ∧
    (∀ (ss : List Stmt) (uenv : UnitDimsEnv) (nb : NonBroadcastEnv),
      (stmtListHasNoClosures ss = true → stmtListHasNoClosures (removePureDimsList uenv nb ss) = true) ∧
      (AllCallsInSpecList spec (removePureDimsList uenv nb ss) ↔ AllCallsInSpecList spec ss)) := by
  suffices h : ∀ n : Nat,
      (∀ (s : Stmt), sizeOf s ≤ n → ∀ uenv nb,
        (stmtHasNoClosures s = true → stmtHasNoClosures (removePureDimsAux uenv nb s) = true) ∧
        (AllCallsInSpec spec (removePureDimsAux uenv nb s) ↔ AllCallsInSpec spec s)) ∧
      (∀ (ss : List Stmt), sizeOf ss ≤ n → ∀ uenv nb,
        (stmtListHasNoClosures ss = true → stmtListHasNoClosures (removePureDimsList uenv nb ss) = true) ∧
        (AllCallsInSpecList spec (removePureDimsList uenv nb ss) ↔ AllCallsInSpecList spec ss)) by
    exact ⟨fun s => (h (sizeOf s)).1 s le_rfl, fun ss => (h (sizeOf ss)).2 ss le_rfl⟩
  intro n; induction n using Nat.strong_induction_on with
  | ind n ih =>
    constructor
    · intro s hle uenv nb; cases s with
      | nop | copyStmt _ _ _ _ _ _ | check _ => exact ⟨fun h => h, Iff.rfl⟩
      | callStmt _ _ _ _ _ =>
        exact ⟨fun h => by simpa [removePureDimsAux, wrapCallSlices_hasNoClosures] using h,
          by simpa [removePureDimsAux] using wrapCallSlices_allCallsInSpec spec _ _⟩
      | letStmt lets body isCl _ _ =>
        cases isCl with
        | true => exact ⟨fun h => h, Iff.rfl⟩
        | false =>
          have hB := (ih _ (by simp at hle; omega)).1 body le_rfl
            (uenv.clearList (lets.map Prod.fst)) (nb.clearList (lets.map Prod.fst))
          exact ⟨fun h => by simpa [removePureDimsAux, stmtHasNoClosures] using hB.1 (by simpa [stmtHasNoClosures] using h),
            by simpa [removePureDimsAux, AllCallsInSpec] using hB.2⟩
      | block ss => exact (ih _ (by simp at hle; omega)).2 ss le_rfl uenv nb
      | loop _ _ _ _ body | allocate _ _ _ _ body | makeBuffer _ _ _ _ body
      | cloneBuffer _ _ body | cropBuffer _ _ _ body | cropDim _ _ _ _ body
      | sliceBuffer _ _ _ body | sliceDim _ _ _ _ body | transpose _ _ _ body =>
        exact (ih _ (by simp at hle; omega)).1 body le_rfl _ _
      | async sym? task body =>
        have hT := (ih _ (by simp at hle; omega)).1 task le_rfl uenv nb
        have hB := (ih _ (by simp at hle; omega)).1 body le_rfl (uenv.clearOpt sym?) (nb.clearOpt sym?)
        exact ⟨fun h => by simp only [removePureDimsAux, stmtHasNoClosures, Bool.and_eq_true] at h ⊢; exact ⟨hT.1 h.1, hB.1 h.2⟩,
          and_congr hT.2 hB.2⟩
    · intro ss hle uenv nb; cases ss with
      | nil => exact ⟨fun h => h, Iff.rfl⟩
      | cons s rest =>
        have h1 := (ih _ (by simp at hle; omega)).1 s le_rfl uenv nb
        have h2 := (ih _ (by simp at hle; omega)).2 rest le_rfl uenv nb
        exact ⟨fun h => by simp only [removePureDimsList, stmtListHasNoClosures, Bool.and_eq_true] at h ⊢; exact ⟨h1.1 h.1, h2.1 h.2⟩,
          and_congr h1.2 h2.2⟩

theorem removePureDims_hasNoClosures {nbVars : List Var} {s : Stmt} (h : stmtHasNoClosures s = true) :
    stmtHasNoClosures (removePureDims nbVars s) = true :=
  ((removePureDimsAux_props_all { inputs := [], outputs := [], buffers := [], funcs := [] }).1 s _ _).1 h

theorem removePureDims_allCallsInSpec {spec : PipelineSpec} {nbVars : List Var} {s : Stmt} :
    AllCallsInSpec spec (removePureDims nbVars s) ↔ AllCallsInSpec spec s :=
  ((removePureDimsAux_props_all spec).1 s _ _).2

end Slinky.Builder
